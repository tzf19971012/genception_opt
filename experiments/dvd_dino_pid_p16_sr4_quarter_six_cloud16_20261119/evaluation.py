import json,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torch.distributed as dist
from resolution import pad_rgb,pad_rgb16,quarter_rgb
from depth_core import depth_loss
REGISTRY=Path('/mnt/sfs_turbo/t00845730/data/dvd_eval_full_20261115/registry.json')
def aligned_metrics(inverse,gt,valid,maximum):
 matrix=np.column_stack([inverse[valid],np.ones(valid.sum())]);scale,shift=np.linalg.lstsq(matrix,1/gt[valid],rcond=None)[0]
 fitted=(inverse*scale+shift).clip(.001,None);depth=(1/fitted).clip(.001,maximum)
 return dict(absrel=float(np.mean(abs(depth[valid]-gt[valid])/gt[valid])),delta1=float(np.mean(np.maximum(depth[valid]/gt[valid],gt[valid]/depth[valid])<1.25)),rmse=float(np.sqrt(np.mean((depth[valid]-gt[valid])**2)))),depth

def metrics(inv,gt,valid,maximum):
 d,_=aligned_metrics(inv,gt,valid,maximum)
 loss=depth_loss(torch.from_numpy((inv*2-1).astype(np.float32))[None,None],torch.from_numpy(gt.astype(np.float32))[None,None],torch.from_numpy(valid)[None,None])
 d.update({k:float(v) for k,v in loss.items()});return d

@torch.no_grad()
def evaluate(model,prior,text,text_mask,output,step,rank=0,world=1,limit=0):
 output=Path(output);output.mkdir(parents=True,exist_ok=True);registry=json.loads(REGISTRY.read_text());device=next(model.parameters()).device
 previous=model.training;model.eval();report={}
 try:
  for dataset in ['KITTI','NYUv2','DIODE']:
   spec=registry[dataset];root=Path(spec['root']);index=root/'.index.txt';ids=index.read_text().splitlines()
   assert len(ids)==spec['count'] and hashlib.sha256(index.read_bytes()).hexdigest()==spec['index_sha256']
   if limit:ids=ids[:limit]
   rows=[];maximum=spec['max_depth']
   for i in range(rank,len(ids),world):
    key=ids[i];src=root/key
    with Image.open(src/'image.jpg') as im:rgb=np.array(im.convert('RGB'))
    with Image.open(src/'depth.png') as im:
     raw=np.array(im);q=(raw.astype(np.float32)-1)/65533;gt=float(im.info['near'])**(1-q)*float(im.info['far'])**q*float(im.info.get('unit',1))
    valid=(raw>0)&(raw<65535)&np.isfinite(gt)&(gt>.001)&(gt<maximum)
    assert gt.shape==rgb.shape[:2] and valid.sum()>2
    h,w=gt.shape;t=time.time();native=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float().to(device)/255
    high=pad_rgb(native);low=quarter_rgb(high);latent,coarse,low_inverse=prior(low,decode=True,return_inverse=True)
    with torch.autocast('npu',dtype=torch.bfloat16):score=model(high,latent,text,text_mask,coarse)
    pid_inverse=((score[0,0,:h,:w].float()+1)*.5).cpu().numpy()
    quarter=F.interpolate(low_inverse.float(),size=high.shape[-2:],mode='bilinear',align_corners=False)[0,0,:h,:w].cpu().numpy()
    # Independent full-resolution baseline prevents claiming gains only over a weakened quarter prior.
    _,_,full_inverse=prior(pad_rgb16(native),decode=True,return_inverse=True)
    full=full_inverse[0,0,:h,:w].float().cpu().numpy()
    ph,pw=high.shape[-2]-h,high.shape[-1]-w
    gt_pad=F.pad(torch.from_numpy(gt)[None,None],(0,pw,0,ph));valid_pad=F.pad(torch.from_numpy(valid.astype(np.float32))[None,None],(0,pw,0,ph))
    gt_low=F.interpolate(gt_pad,size=low.shape[-2:],mode='nearest')[0,0].numpy();valid_low=F.interpolate(valid_pad,size=low.shape[-2:],mode='nearest')[0,0].bool().numpy()
    lo=low_inverse[0,0].float().cpu().numpy()
    row=dict(index=i,sample=key,pid=metrics(pid_inverse,gt,valid,maximum),quarter_dvd_at_target=metrics(quarter,gt,valid,maximum),full_resolution_dvd=metrics(full,gt,valid,maximum),quarter_dvd_at_low_gt=metrics(lo,gt_low,valid_low,maximum),prior_rgb_hw=list(low.shape[-2:]),pid_rgb_hw=list(high.shape[-2:]),seconds=time.time()-t)
    rows.append(row)
    if i<3:
     dest=output/dataset/'previews';dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/f'{i:04d}.npz',pid_inverse=pid_inverse,quarter_inverse=quarter,full_inverse=full,gt=gt,valid=valid)
   collected=[None]*world
   if world>1:dist.all_gather_object(collected,rows)
   else:collected=[rows]
   allrows=sorted([x for part in collected for x in part],key=lambda x:x['index']);assert len(allrows)==len(ids) and {x['index'] for x in allrows}==set(range(len(ids)))
   result={label:{k:float(np.mean([x[label][k] for x in allrows])) for k in ['absrel','delta1','rmse','l1','gradient','total']} for label in ['pid','quarter_dvd_at_target','full_resolution_dvd','quarter_dvd_at_low_gt']}
   report[dataset]=dict(count=len(ids),full=not bool(limit),**result)
   if rank==0:
    dest=output/dataset;dest.mkdir(exist_ok=True);(dest/'results.json').write_text(json.dumps(allrows));(dest/'summary.json').write_text(json.dumps(report[dataset],indent=2))
    print('FULL_EVALUATION_DATASET',step,dataset,json.dumps(report[dataset]),flush=True)
  if rank==0:
   summary=dict(step=step,full=not bool(limit),patch_size=16,sr_scale=4,prior_rgb_scale=.25,network_timestep=500.,text_tokens=300,results=report,protocol='full native benchmark RGB pad64; quarter prior area resized; same inverse-affine alignment; low prior also scored against nearest-resized low GT; no test selection')
   (output/'summary.json').write_text(json.dumps(summary,indent=2));print('FULL_EVALUATION_SUMMARY',json.dumps(summary),flush=True)
  return report
 finally:model.train(previous)
