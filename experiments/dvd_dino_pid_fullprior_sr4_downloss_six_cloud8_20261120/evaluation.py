from pathlib import Path
import json,hashlib,time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torch.distributed as dist
from depth_core import depth_loss
REGISTRY=Path('/mnt/sfs_turbo/t00845730/data/dvd_eval_full_20261115/registry.json')
def metrics(score,gt,valid,maximum):
 assert score.shape==gt.shape and valid.sum()>2 and np.isfinite(score).all()
 a,b=np.linalg.lstsq(np.column_stack([score[valid],np.ones(valid.sum())]),1/gt[valid],rcond=None)[0];depth=np.clip(1/np.maximum(score*a+b,.001),.001,maximum)
 loss=depth_loss(torch.from_numpy((score*2-1).astype(np.float32))[None,None],torch.from_numpy(gt.astype(np.float32))[None,None],torch.from_numpy(valid)[None,None])
 return dict(absrel=float(np.mean(abs(depth[valid]-gt[valid])/gt[valid])),delta1=float(np.mean(np.maximum(depth[valid]/gt[valid],gt[valid]/depth[valid])<1.25)),rmse=float(np.sqrt(np.mean((depth[valid]-gt[valid])**2))),**{k:float(v) for k,v in loss.items()})
@torch.no_grad()
def evaluate(model,prior,text,text_mask,output,step,rank,world,limit=0):
 output=Path(output);output.mkdir(parents=True,exist_ok=True);registry=json.loads(REGISTRY.read_text());device=next(model.parameters()).device;previous=model.training;model.eval();report={}
 try:
  for dataset in ['KITTI','NYUv2','DIODE']:
   spec=registry[dataset];root=Path(spec['root']);idx=root/'.index.txt';ids=idx.read_text().splitlines();assert len(ids)==spec['count'] and hashlib.sha256(idx.read_bytes()).hexdigest()==spec['index_sha256']
   if limit:ids=ids[:limit]
   rows=[]
   for i in range(rank,len(ids),world):
    key=ids[i];p=root/key;t=time.time()
    with Image.open(p/'image.jpg') as im:rgb=np.array(im.convert('RGB'))
    with Image.open(p/'depth.png') as im:
     raw=np.array(im);q=(raw.astype(np.float32)-1)/65533;gt=float(im.info['near'])**(1-q)*float(im.info['far'])**q*float(im.info.get('unit',1))
    valid=(raw>0)&(raw<65535)&np.isfinite(gt)&(gt>.001)&(gt<spec['max_depth']);assert rgb.shape[:2]==gt.shape
    original=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float().to(device)/255
    inp=F.interpolate(original,size=(384,672),mode='bilinear',align_corners=False);latent,coarse,baseline=prior(inp,decode=True,return_inverse=True)
    enlarged=F.interpolate(inp,size=(1536,2688),mode='bicubic',align_corners=False).clamp(0,1)
    with torch.autocast('npu',dtype=torch.bfloat16):high=model(enlarged,latent,text,text_mask,coarse)
    small=F.interpolate(high.float(),size=(384,672),mode='area');assert high.shape==(1,1,1536,2688)
    # Both arms use the same fixed384x672 RGB and are compared against the original native benchmark GT.
    pid=F.interpolate((small+1)*.5,size=gt.shape,mode='bilinear',align_corners=False)[0,0].cpu().numpy()
    dvd=F.interpolate(baseline.float(),size=gt.shape,mode='bilinear',align_corners=False)[0,0].cpu().numpy()
    row=dict(index=i,sample=key,pid=metrics(pid,gt,valid,spec['max_depth']),dvd_same_input_baseline=metrics(dvd,gt,valid,spec['max_depth']),seconds=time.time()-t);rows.append(row)
    if i<2:
     d=output/dataset/'previews';d.mkdir(parents=True,exist_ok=True);np.savez_compressed(d/f'{i:04d}.npz',inverse=pid,baseline=dvd,gt=gt,valid=valid)
   gathered=[None]*world;dist.all_gather_object(gathered,rows);allrows=sorted([x for part in gathered for x in part],key=lambda x:x['index']);assert [x['index'] for x in allrows]==list(range(len(ids)))
   report[dataset]=dict(count=len(ids),full=not bool(limit),**{arm:{k:float(np.mean([x[arm][k] for x in allrows])) for k in ['absrel','delta1','rmse','l1','gradient','total']} for arm in ['pid','dvd_same_input_baseline']})
   if rank==0:
    d=output/dataset;d.mkdir(exist_ok=True);(d/'results.json').write_text(json.dumps(allrows));(d/'summary.json').write_text(json.dumps(report[dataset],indent=2));print('THIRD_SCHEME_FULL_DATASET',step,dataset,json.dumps(report[dataset]),flush=True)
  summary=dict(step=step,full=not bool(limit),results=report,protocol='input RGB resized384x672 to DVD; PiD input+output1536x2688; area downsample predicted score384x672; both baseline and PiD bilinear resized to native GT for fullbenchmark metrics; same inverse affine alignment; not the native-input quarter-prior protocol')
  if rank==0:(output/'summary.json').write_text(json.dumps(summary,indent=2));print('THIRD_SCHEME_FULL_SUMMARY',json.dumps(summary),flush=True)
  return report
 finally:model.train(previous)
