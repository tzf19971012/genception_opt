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
EXPERIMENT=Path(__file__).resolve().parent
sys.path.insert(0,str(EXPERIMENT/'runtime'))
sys.path.insert(0,str(EXPERIMENT))
ap = argparse.ArgumentParser()
ap.add_argument('--model', choices=['baseline','dino'], required=True)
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
    torch.npu.set_per_process_memory_fraction(float(os.environ.get('DVD_EVAL_MEMORY_FRACTION','.95')))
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
    from model import DepthModel
    plan_file=Path(a.checkpoint).resolve().parents[2]/'plan.json'
    if not plan_file.exists():plan_file=EXPERIMENT/'plan.json'
    plan=json.loads(plan_file.read_text())
    model=DepthModel(plan,'npu:0',dino=a.model=='dino')
    assert a.checkpoint
    state=torch.load(str(a.checkpoint),map_location='cpu',weights_only=False,mmap=True)
    assert state['step']==a.step and state['arm']==a.model
    assert state['plan_sha256']==hashlib.sha256(plan_file.read_bytes()).hexdigest()
    model.load_trainable(state['trainable']);del state
    model.eval().requires_grad_(False)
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
            z,clip=model.encode_rgb(inp)
            predicted=model.predict(z,clip,checkpointing=False)
            decoded=model.vae.decode(predicted,device='npu:0')
            disp=((decoded.float().clamp(-1,1)+1)/2).mean(1)[0,0].cpu().numpy()
            del z,clip,predicted,decoded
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
