"""Fixed full-image depth benchmark; GT alignment is diagnostic, not metric inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path('/mnt/sfs_turbo/DVD')
sys.path.insert(0, str(ROOT))
ap = argparse.ArgumentParser()
ap.add_argument('--model', choices=['dino', 'dvd11', 'da3', 'decoder', 'blocks'], required=True)
ap.add_argument('--checkpoint')
ap.add_argument('--step', type=int, default=0)
ap.add_argument('--dataset', choices=['KITTI', 'NYUv2', 'DIODE'], required=True)
ap.add_argument('--output', required=True)
ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
P = Path(a.output)
P.mkdir(parents=True, exist_ok=True)

def save(name, value):
    dest = P / name
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(dest)

try:
    import numpy as np
    from PIL import Image
    import torch
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
    import torch.nn.functional as F
    torch.set_num_threads(4)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = False
    torch.npu.set_per_process_memory_fraction(.30)
    registry = json.loads(Path('/mnt/sfs_turbo/t00845730/data/dvd_eval_full_20261115/registry.json').read_text())
    spec = registry[a.dataset]
    data = Path(spec['root'])
    ids = (data / '.index.txt').read_text().splitlines()
    assert len(ids) == len(set(ids)) == spec['count']
    if a.limit:
        ids = ids[:a.limit]
    H, W = spec['input_size']
    maximum = spec['max_depth']
    protocol = dict(version='dvd-full-image-v1', dataset=a.dataset, count=len(ids), full_count=spec['count'], index_sha256=spec['index_sha256'], input_size=[H,W], max_depth=maximum, min_depth=.001, frames=1, alignment='per-image least-squares affine in inverse depth; GT used only for evaluation alignment', mask='finite sensor GT; logPNG raw>0 and raw<65535; .001<depth<dataset max; no additional Eigen/Garg crop', encoding=spec['depth_encoding'], source=spec['repo'], revision=spec['revision'], aggregation='arithmetic mean of per-image scores', model=a.model, checkpoint=a.checkpoint, step=a.step, report_only=True, note='Processed public evaluation split; not a claim of reproducing DVD paper protocol')
    common = {k:v for k,v in protocol.items() if k not in ['model','checkpoint','step']}
    protocol['evaluation_protocol_sha256'] = hashlib.sha256(json.dumps(common,sort_keys=True).encode()).hexdigest()
    save('protocol.json', protocol)
    save('status.json', dict(status='loading',pid=os.getpid(),model=a.model,dataset=a.dataset,step=a.step))
    if a.model == 'da3':
        sys.path[:0] = ['/mnt/sfs_turbo/t00845730/data/dl3dv_da3_jobs/deps', '/mnt/sfs_turbo/t00845730/zhangyiheng/Depth-Anything-3/src']
        from depth_anything_3.api import DepthAnything3
        da3 = DepthAnything3.from_pretrained('/mnt/sfs_turbo/t00845730/zhangyiheng/data/UAV-MOT-training-assets-20261009/checkpoints/DA3-GIANT').to('npu:0').eval()
    else:
        from types import SimpleNamespace
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
        from diffsynth.pipelines.wan_video_new_determine import ModelConfig
        from examples.wanvideo.model_training.WanTrainingModule import WanTrainingModule
        from transformers import Dinov2Model
        from torch import nn
        native = ModelConfig.download_if_necessary
        def local_only(self, *args, **kwargs):
            if self.path is None and self.origin_file_pattern == 'google/*':
                self.path = str(ROOT)
                return
            return native(self,*args,**kwargs)
        ModelConfig.download_if_necessary = local_only
        cfg = OmegaConf.load(ROOT/'ckpt/model_config.yaml')
        base = Path('/mnt/sfs_turbo/t00845730/wan21/Wan-AI/Wan2.1-T2V-1.3B')
        model = WanTrainingModule(args=cfg,accelerator=SimpleNamespace(print=print),model_paths=json.dumps([str(base/'diffusion_pytorch_model.safetensors'),str(base/'Wan2.1_VAE.pth')]),trainable_models=None,lora_rank=cfg.lora_rank,lora_base_model=cfg.lora_base_model,use_gradient_checkpointing=False)
        sd = load_file(str(ROOT/'ckpt/dvd_1.1.safetensors'),device='cpu')
        sd = {k.removeprefix('pipe.dit.'):v for k,v in sd.items() if k.startswith('pipe.dit.')}
        model.pipe.dit.load_state_dict(sd,strict=True)
        del sd
        ctx = None
        if a.model == 'dino':
            assert a.checkpoint
            adapters = nn.ModuleList([nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU(),nn.Linear(128,1536)) for _ in range(3)])
            model.pipe.dit.add_module('dino_adapters',adapters)
            state = torch.load(str(a.checkpoint),map_location='cpu',weights_only=False,mmap=True)
            assert state['step'] == a.step
            trained = state['trainable']
            expected = {n for n,_ in model.named_parameters() if 'lora_' in n or 'dino_adapters' in n}
            assert set(trained) == expected
            missing,unexpected = model.load_state_dict(trained,strict=False)
            assert not unexpected and not(expected & set(missing))
            del trained,state
        model.merge_lora_layer()
        model.to('npu:0').eval().requires_grad_(False)
        if a.model in ['decoder','blocks']:
            sys.path.insert(0,str(Path(__file__).resolve().parent))
            from experiment import FeatureDecoder
            decoder=FeatureDecoder(model.pipe.vae,a.model=='blocks').to(device='npu:0',dtype=torch.bfloat16)
            decoder.vae.model.decoder.float();decoder.adapters.float()
            state=torch.load(str(a.checkpoint),map_location='cpu',weights_only=False,mmap=True)
            assert state['step']==a.step,(state['step'],a.step)
            expected={n for n,p in decoder.named_parameters() if p.requires_grad}
            weights=state['arms'][a.model]
            assert set(weights)==expected,(set(weights)-expected,expected-set(weights))
            missing,unexpected=decoder.load_state_dict(weights,strict=False)
            assert not unexpected and not(expected & set(missing))
            del weights,state
            decoder.eval().requires_grad_(False)
            hidden={}
            for block_index in [9,19,29]:
                def capture(module,inputs,output,block_index=block_index):
                    hidden[block_index]=output.detach()
                model.pipe.dit.blocks[block_index].register_forward_hook(capture)
            def conditioned_decode(latent,device,tiled=False,**kwargs):
                assert not tiled,'Tiled decode needs separately aligned feature windows'
                b,c,t,h,w=latent.shape
                features=[]
                for index in [9,19,29]:
                    value=hidden[index]
                    assert value.shape==(b,t*(h//2)*(w//2),1536),value.shape
                    features.append(value.reshape(b,t,h//2,w//2,1536).permute(0,4,1,2,3).contiguous())
                with torch.autocast('npu',dtype=torch.bfloat16):
                    prediction=decoder(latent,features)
                return prediction.clamp(0,1)*2-1
            model.pipe.vae.decode=conditioned_decode
        if a.model == 'dino':
            dino = Dinov2Model.from_pretrained(ROOT/'experiments/dino_v11_resume_20261113/dino_weights',local_files_only=True).to('npu:0',dtype=torch.bfloat16).eval().requires_grad_(False)
            adapters.to('npu:0',dtype=torch.bfloat16)
            for i,block in enumerate([9,19,29]):
                def hook(module,inputs,output,index=i):
                    return output+adapters[index](ctx)
                model.pipe.dit.blocks[block].register_forward_hook(hook)
        @torch.no_grad()
        def set_context(inp):
            global ctx
            if a.model != 'dino':
                return
            rgb = inp[:,0]
            h,w = rgb.shape[-2:]
            ph,pw = (-h)%14,(-w)%14
            rgb = F.pad(rgb,(0,pw,0,ph),mode='replicate')
            mean = torch.tensor([.485,.456,.406],device='npu:0')[None,:,None,None]
            std = torch.tensor([.229,.224,.225],device='npu:0')[None,:,None,None]
            f = dino(((rgb-mean)/std).to(torch.bfloat16)).last_hidden_state[:,1:]
            f = f.reshape(1,(h+ph)//14,(w+pw)//14,1024).permute(0,3,1,2)
            ctx = F.interpolate(f.float(),size=(h//16,w//16),mode='bilinear',align_corners=False).flatten(2).transpose(1,2).to(torch.bfloat16)
    rows = []
    for i,key in enumerate(ids):
        src = data/key
        with Image.open(src/'image.jpg') as im:
            rgb = np.array(im.convert('RGB'))
        with Image.open(src/'depth.png') as im:
            raw = np.array(im)
            t = (raw.astype('float32')-1)/65533
            gt = float(im.info['near'])**(1-t)*float(im.info['far'])**t
            gt *= float(im.info.get('unit',1))
        h,w = rgb.shape[:2]
        assert gt.shape == (h,w)
        valid = (raw>0)&(raw<65535)&np.isfinite(gt)&(gt>.001)&(gt<maximum)
        assert valid.any(),key
        inp = F.interpolate(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float()/255,size=(H,W),mode='bilinear',align_corners=False)[:,None].to('npu:0')
        torch.npu.synchronize()
        start = time.time()
        with torch.inference_mode():
            if a.model == 'da3':
                ph,pw = (-H)%14,(-W)%14
                padded = F.pad(inp[:,0],(0,pw,0,ph),mode='replicate')[0].permute(1,2,0).cpu().numpy()
                prediction = da3.inference([(padded*255).round().clip(0,255).astype('uint8')],process_res=max(H+ph,W+pw))
                dp = np.asarray(prediction.depth)[0]
                assert dp.shape == (H+ph,W+pw),dp.shape
                disp = 1/np.maximum(dp[:H,:W],1e-6)
            else:
                set_context(inp)
                output = model.pipe(prompt=[''],negative_prompt=[''],mode=cfg.mode,height=H,width=W,num_frames=1,batch_size=1,input_image=inp[:,0],extra_images=inp,extra_image_frame_index=torch.ones((1,1),device='npu:0'),input_video=inp,denoise_step=cfg.denoise_step,cfg_scale=1,seed=0,tiled=False)
                disp = np.asarray(output['depth'])[0,0].mean(-1)
        torch.npu.synchronize()
        seconds = time.time()-start
        disp = F.interpolate(torch.from_numpy(disp.copy())[None,None].float(),size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy()
        assert np.isfinite(disp).all(),key
        fitmask = valid&(disp>0)
        assert fitmask.sum()>=2
        matrix = np.column_stack([disp[fitmask],np.ones(fitmask.sum())])
        scale,shift = np.linalg.lstsq(matrix,1/gt[fitmask],rcond=None)[0]
        aligned = np.maximum(disp*scale+shift,.001)
        depth = np.clip(1/aligned,.001,maximum)
        domain = ('indoor' if '/indoors/' in key else 'outdoor') if a.dataset=='DIODE' else a.dataset
        row = dict(index=i,sample=key,domain=domain,absrel=float(np.mean(np.abs(depth[valid]-gt[valid])/gt[valid])),delta1=float(np.mean(np.maximum(depth[valid]/gt[valid],gt[valid]/depth[valid])<1.25)),rmse=float(np.sqrt(np.mean((depth[valid]-gt[valid])**2))),seconds=seconds,scale=float(scale),shift=float(shift),valid_fraction=float(valid.mean()))
        rows.append(row)
        folder = P/('sample_'+str(i).zfill(4))
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/'depth.npz',predicted_disparity=disp,aligned_depth=depth,valid=valid)
        # Fixed sparse previews; all per-image metrics and depth predictions are retained.
        if i<12 or i%50==0:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            v = np.where(valid,1/gt,np.nan)
            lo,hi = np.nanpercentile(v,[2,98])
            fig,axs = plt.subplots(1,3,figsize=(12,3))
            for ax in axs: ax.axis('off')
            axs[0].imshow(rgb)
            axs[1].imshow(np.ma.masked_where(~valid,v),cmap='magma',vmin=lo,vmax=hi)
            axs[2].imshow(np.ma.masked_where(~valid,aligned),cmap='magma',vmin=lo,vmax=hi)
            axs[0].set_title('RGB');axs[1].set_title('GT inverse depth');axs[2].set_title(a.model+' AbsRel %.4f'%row['absrel'])
            fig.tight_layout();fig.savefig(folder/'comparison.jpg',dpi=100);plt.close(fig)
        if (i+1)%10==0 or i+1==len(ids):save('results.json',dict(samples=rows))
        save('status.json',dict(status='evaluating',pid=os.getpid(),dataset=a.dataset,model=a.model,step=a.step,completed=len(rows),total=len(ids),last=row))
        print(json.dumps(row),flush=True)
    assert len(rows)==len(ids) and {r['sample'] for r in rows}==set(ids)
    domains = ['all','indoor','outdoor'] if a.dataset=='DIODE' else ['all']
    summary = {d:{k:float(np.mean([r[k] for r in rows if d=='all' or r['domain']==d])) for k in ['absrel','delta1','rmse','seconds']} for d in domains}
    save('summary.json',summary)
    save('status.json',dict(status='complete',dataset=a.dataset,model=a.model,step=a.step,samples=len(rows),full=a.limit==0,evaluation_protocol_sha256=protocol['evaluation_protocol_sha256'],summary=summary))
except Exception:
    save('status.json',dict(status='failed',pid=os.getpid(),error=traceback.format_exc()))
    raise
