from pathlib import Path
import json,time,hashlib
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torch.distributed as dist
from resolution import pad_rgb,quarter_rgb
REGISTRY=Path('/mnt/sfs_turbo/t00845730/data/dvd_eval_full_20261115/registry.json')
REFERENCE=Path(__file__).resolve().parent/'source_baseline'
@torch.no_grad()
def evaluate(model,output,step,rank,world,limit=0):
 output=Path(output);output.mkdir(parents=True,exist_ok=True);registry=json.loads(REGISTRY.read_text());device=model.device;previous=model.training;model.eval();report={}
 try:
  for dataset in ['KITTI','NYUv2','DIODE']:
   spec=registry[dataset];root=Path(spec['root']);index=root/'.index.txt';ids=index.read_text().splitlines();assert len(ids)==spec['count'] and hashlib.sha256(index.read_bytes()).hexdigest()==spec['index_sha256']
   if limit:ids=ids[:limit]
   rows=[];maximum=spec['max_depth']
   for i in range(rank,len(ids),world):
    key=ids[i];src=root/key
    with Image.open(src/'image.jpg') as im:rgb=np.array(im.convert('RGB'))
    with Image.open(src/'depth.png') as im:
     raw=np.array(im);q=(raw.astype(np.float32)-1)/65533;gt=float(im.info['near'])**(1-q)*float(im.info['far'])**q*float(im.info.get('unit',1))
    valid=(raw>0)&(raw<65535)&np.isfinite(gt)&(gt>.001)&(gt<maximum);assert gt.shape==rgb.shape[:2]
    h,w=gt.shape;t=time.time();high=pad_rgb(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float().to(device)/255);low=quarter_rgb(high)
    score=model.inverse_depth(low)[0,0].float().cpu().numpy();ph,pw=high.shape[-2]-h,high.shape[-1]-w
    depth=F.interpolate(F.pad(torch.from_numpy(gt)[None,None],(0,pw,0,ph)),size=low.shape[-2:],mode='nearest')[0,0].numpy()
    mask=F.interpolate(F.pad(torch.from_numpy(valid.astype(np.float32))[None,None],(0,pw,0,ph)),size=low.shape[-2:],mode='nearest')[0,0].bool().numpy();assert mask.sum()>2 and score.shape==depth.shape and np.isfinite(score).all()
    a,b=np.linalg.lstsq(np.column_stack([score[mask],np.ones(mask.sum())]),1/depth[mask],rcond=None)[0];pred=np.clip(1/np.maximum(score*a+b,.001),.001,maximum)
    row=dict(index=i,sample=key,absrel=float(np.mean(abs(pred[mask]-depth[mask])/depth[mask])),delta1=float(np.mean(np.maximum(pred[mask]/depth[mask],depth[mask]/pred[mask])<1.25)),rmse=float(np.sqrt(np.mean((pred[mask]-depth[mask])**2))),input_hw=list(low.shape[-2:]),seconds=time.time()-t);rows.append(row)
    if i<2:
     d=output/dataset/'previews';d.mkdir(parents=True,exist_ok=True);np.savez_compressed(d/f'{i:04d}.npz',inverse=score,gt=depth,valid=mask)
   collected=[None]*world;dist.all_gather_object(collected,rows);allrows=sorted([x for part in collected for x in part],key=lambda x:x['index']);assert [x['index'] for x in allrows]==list(range(len(ids)))
   result=dict(count=len(ids),full=not bool(limit),**{k:float(np.mean([x[k] for x in allrows])) for k in ['absrel','delta1','rmse']})
   old=REFERENCE/dataset/'summary.json'
   if old.exists():result['previous_merged_source_low_gt_baseline']=json.loads(old.read_text())['quarter_dvd_at_low_gt']
   report[dataset]=result
   if rank==0:
    d=output/dataset;d.mkdir(exist_ok=True);(d/'results.json').write_text(json.dumps(allrows));(d/'summary.json').write_text(json.dumps(result,indent=2));print('LOW_RES_FULL_EVALUATION_DATASET',step,dataset,json.dumps(result),flush=True)
  summary=dict(step=step,full=not bool(limit),results=report,protocol='RGB native pad64 then area quarter; decode low-resolution latent at low resolution; GT and validity nearest quarter; per-image inverse-affine; no prediction upsampling; report-only')
  if rank==0:(output/'summary.json').write_text(json.dumps(summary,indent=2))
  return summary
 finally:model.train(previous)
