from pathlib import Path
import json,hashlib
import numpy as np,torch,cv2
from PIL import Image
import torch.distributed as dist
REGISTRY=Path('/mnt/sfs_turbo/t00845730/data/dvd_eval_full_20261115/registry.json')
@torch.no_grad()
def evaluate(predict,output,step,device,rank,world):
 registry=json.loads(REGISTRY.read_text());output=Path(output);output.mkdir(parents=True,exist_ok=True);report={}
 for dataset,spec in registry.items():
  if dataset not in ['KITTI','NYUv2','DIODE']:continue
  root=Path(spec['root']);index=root/'.index.txt';ids=index.read_text().splitlines();assert len(ids)==spec['count'] and hashlib.sha256(index.read_bytes()).hexdigest()==spec['index_sha256'];h,w=spec['input_size'];maximum=spec['max_depth'];rows=[]
  for i in range(rank,len(ids),world):
   p=root/ids[i]
   with Image.open(p/'image.jpg') as im:rgb=np.array(im.convert('RGB'))
   with Image.open(p/'depth.png') as im:
    raw=np.array(im);weight=(raw.astype(np.float32)-1)/65533;gt=float(im.info['near'])**(1-weight)*float(im.info['far'])**weight*float(im.info.get('unit',1))
   valid=(raw>0)&(raw<65535)&np.isfinite(gt)&(gt>.001)&(gt<maximum)
   inp=torch.from_numpy(cv2.resize(rgb,(w,h)).copy()).permute(2,0,1)[None,None].float().to(device)/255
   score=predict(inp).float().cpu().numpy();assert score.ndim==2 and np.isfinite(score).all();score=cv2.resize(score,(gt.shape[1],gt.shape[0]))
   # Two affine parameters in log-depth, matching this experiment's target.
   matrix=np.column_stack([score[valid],np.ones(valid.sum())]);a,b=np.linalg.lstsq(matrix,np.log(gt[valid]),rcond=None)[0]
   depth=np.exp(np.clip(score*a+b,np.log(.001),np.log(maximum)))
   metrics=dict(absrel=float(np.mean(abs(depth[valid]-gt[valid])/gt[valid])),delta1=float(np.mean(np.maximum(depth[valid]/gt[valid],gt[valid]/depth[valid])<1.25)),rmse=float(np.sqrt(np.mean((depth[valid]-gt[valid])**2))))
   rows.append(dict(index=i,sample=ids[i],**metrics))
  gathered=[None]*world;dist.all_gather_object(gathered,rows);allrows=sorted([r for group in gathered for r in group],key=lambda r:r['index']);assert [r['index'] for r in allrows]==list(range(len(ids)))
  summary=dict(count=len(ids),full=True,**{k:float(np.mean([r[k] for r in allrows])) for k in ['absrel','delta1','rmse']});report[dataset]=summary
  if rank==0:
   q=output/dataset;q.mkdir(exist_ok=True);(q/'summary.json').write_text(json.dumps(summary,indent=2));(q/'results.json').write_text(json.dumps(allrows))
 if rank==0:(output/'summary.json').write_text(json.dumps(dict(step=step,representation='log(max(depth,1e-4))',alignment='per-image two-parameter least-squares affine in log-depth, then exponentiation; not inverse-affine protocol',test_selects_training=False,results=report),indent=2))
 return report
