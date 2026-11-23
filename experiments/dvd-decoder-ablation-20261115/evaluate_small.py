"""Paired48-image diagnostic; frozen DiT forward shared by all three arms."""
import json
import os
from pathlib import Path
import sys
import time
import traceback
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P))
from experiment import make_model,FeatureDecoder
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from omegaconf import OmegaConf


def main():
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format=False
    torch.npu.set_per_process_memory_fraction(.30)
    O=P/'small_evaluation'
    O.mkdir(exist_ok=True)
    checkpoint=O/'trainer.pt'
    if not checkpoint.exists():os.link(P/'training/last.pt',checkpoint)
    state=torch.load(str(checkpoint),map_location='cpu',weights_only=False,mmap=True)
    step=int(state['step'])
    registry=json.loads(Path('/mnt/sfs_turbo/t00845730/data/dvd_eval_full_20261115/registry.json').read_text())
    samples={}
    for dataset in ['KITTI','NYUv2','DIODE']:
        spec=registry[dataset];ids=(Path(spec['root'])/'.index.txt').read_text().splitlines()
        def evenly(items,n):return [items[i] for i in np.linspace(0,len(items)-1,n).round().astype(int)]
        if dataset=='DIODE':
            indoor=[k for k in ids if 'indoors' in k.split('/')]
            outdoor=[k for k in ids if 'outdoor' in k.split('/') or 'outdoors' in k.split('/')]
            assert len(indoor)>=8 and len(outdoor)>=8,(len(indoor),len(outdoor))
            samples[dataset]=evenly(indoor,8)+evenly(outdoor,8)
        else:samples[dataset]=evenly(ids,16)
        assert len(set(samples[dataset]))==16
    (O/'protocol.json').write_text(json.dumps(dict(step=step,checkpoint=str(checkpoint),
        full=False,samples=samples,selection='evenly spaced index; DIODE8indoor8outdoor; no quality filtering',
        alignment='identical full benchmark affine inverse-depth alignment and masks'),indent=2))
    model=make_model('npu:0')
    arms={}
    for name in ['decoder','blocks']:
        arm=FeatureDecoder(model.pipe.vae,name=='blocks').to(device='npu:0',dtype=torch.bfloat16)
        arm.vae.model.decoder.float();arm.adapters.float()
        expected={n for n,p in arm.named_parameters() if p.requires_grad}
        assert set(state['arms'][name])==expected
        missing,unexpected=arm.load_state_dict(state['arms'][name],strict=False)
        assert not unexpected and not(expected&set(missing))
        arms[name]=arm.eval().requires_grad_(False)
    del state
    hidden={}
    for index in [9,19,29]:
        def capture(module,inputs,output,index=index):hidden[index]=output.detach()
        model.pipe.dit.blocks[index].register_forward_hook(capture)
    original_decode=model.pipe.vae.decode
    predictions={}
    def decode_all(latent,device,tiled=False,**kwargs):
        assert not tiled
        b,c,t,h,w=latent.shape
        features=[]
        for index in [9,19,29]:
            value=hidden[index]
            assert value.shape==(b,t*(h//2)*(w//2),1536)
            features.append(value.reshape(b,t,h//2,w//2,1536).permute(0,4,1,2,3).contiguous())
        baseline=original_decode(latent,device=device,tiled=False)
        predictions['published_dvd']=(baseline.float()+1)/2
        with torch.autocast('npu',dtype=torch.bfloat16):
            for name,arm in arms.items():predictions[name]=arm(latent,features).clamp(0,1)
        return baseline
    model.pipe.vae.decode=decode_all
    cfg=OmegaConf.load('/mnt/sfs_turbo/DVD/ckpt/model_config.yaml')
    records=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for dataset,ids in samples.items():
        spec=registry[dataset];root=Path(spec['root']);H,W=spec['input_size'];maximum=spec['max_depth']
        for i,key in enumerate(ids):
            with Image.open(root/key/'image.jpg') as im:rgb=np.array(im.convert('RGB'))
            with Image.open(root/key/'depth.png') as im:
                raw=np.array(im);q=(raw.astype('float32')-1)/65533
                gt=float(im.info['near'])**(1-q)*float(im.info['far'])**q
                gt*=float(im.info.get('unit',1))
            h,w=rgb.shape[:2]
            valid=(raw>0)&(raw<65535)&np.isfinite(gt)&(gt>.001)&(gt<maximum)
            assert valid.any()
            inp=F.interpolate(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float()/255,
                              size=(H,W),mode='bilinear',align_corners=False)[:,None].to('npu:0')
            predictions.clear();hidden.clear()
            with torch.inference_mode():
                model.pipe(prompt=[''],negative_prompt=[''],mode=cfg.mode,height=H,width=W,
                           num_frames=1,batch_size=1,input_image=inp[:,0],extra_images=inp,
                           extra_image_frame_index=torch.ones((1,1),device='npu:0'),input_video=inp,
                           denoise_step=cfg.denoise_step,cfg_scale=1,seed=0,tiled=False)
            views={}
            for name,prediction in predictions.items():
                disp=prediction[0,:,0].mean(0).float().cpu()[None,None]
                disp=F.interpolate(disp,size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy()
                assert np.isfinite(disp).all()
                fit=valid&(disp>0)
                a,b=np.linalg.lstsq(np.column_stack([disp[fit],np.ones(fit.sum())]),1/gt[fit],rcond=None)[0]
                aligned=np.maximum(a*disp+b,.001);depth=np.clip(1/aligned,.001,maximum)
                row=dict(dataset=dataset,index=i,sample=key,arm=name,step=0 if name=='published_dvd' else step,
                         absrel=float(np.mean(np.abs(depth[valid]-gt[valid])/gt[valid])),
                         delta1=float(np.mean(np.maximum(depth[valid]/gt[valid],gt[valid]/depth[valid])<1.25)),
                         rmse=float(np.sqrt(np.mean((depth[valid]-gt[valid])**2))))
                records.append(row);views[name]=aligned
            (O/'results.json').write_text(json.dumps(records,indent=2))
            (O/'status.json').write_text(json.dumps(dict(status='evaluating',step=step,dataset=dataset,
                      completed=len(records)//3,total=48),indent=2))
            if i<4:
                inverse=np.where(valid,1/gt,np.nan);lo,hi=np.nanpercentile(inverse,[2,98])
                fig,axes=plt.subplots(1,5,figsize=(18,3))
                axes[0].imshow(rgb);axes[0].set_title('RGB')
                for axis,name,value in zip(axes[1:],['GT']+list(views),[inverse]+list(views.values())):
                    axis.imshow(np.ma.masked_where(~valid,value),cmap='magma',vmin=lo,vmax=hi)
                    axis.set_title(name)
                for axis in axes:axis.axis('off')
                fig.tight_layout();fig.savefig(O/f'{dataset}_{i:02d}.jpg',dpi=120);plt.close(fig)
            print(dataset,i+1,'/16',flush=True)
    summary={d:{name:{k:float(np.mean([r[k] for r in records if r['dataset']==d and r['arm']==name]))
                    for k in ['absrel','delta1','rmse']} for name in ['published_dvd','decoder','blocks']}
             for d in samples}
    (O/'summary.json').write_text(json.dumps(dict(step=step,full=False,summary=summary),indent=2))
    (O/'status.json').write_text(json.dumps(dict(status='complete',step=step,full=False,samples=48),indent=2))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    try:main()
    except Exception:
        (P/'small_evaluation').mkdir(exist_ok=True)
        (P/'small_evaluation/error.json').write_text(json.dumps(dict(error=traceback.format_exc()),indent=2))
        raise
