from pathlib import Path
import os,sys,json,time,numpy as np
P=Path(__file__).resolve().parent
sys.path[:0]=['/mnt/sfs_turbo/t00845730/data/dl3dv_da3_jobs/deps','/mnt/sfs_turbo/t00845730/zhangyiheng/Depth-Anything-3/src']
import torch,torch_npu
from torch_npu.contrib import transfer_to_npu
from depth_anything_3.api import DepthAnything3
from PIL import Image
import torch.nn.functional as F
torch.npu.set_device('npu:0');torch.set_num_threads(4);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
out=P/'da3_giant/gso_preprocess_probe';out.mkdir(exist_ok=True)
records=json.loads((P/'dvd11/GSO/manifest.json').read_text())['records'];indices=np.linspace(0,len(records)-1,100,dtype=int).tolist();assert len(set(indices))==100
model=DepthAnything3.from_pretrained('/mnt/sfs_turbo/t00845730/zhangyiheng/data/UAV-MOT-training-assets-20261009/checkpoints/DA3-GIANT').to('npu:0').eval()
rows={504:[],672:[]}
for i in indices:
 r=records[i];rgb=np.array(Image.open(r['rgb']).convert('RGB'))
 with Image.open(r['depth']) as im:
  raw=np.array(im);t=(raw.astype('float32')-1)/65533;gt=float(im.info['near'])**(1-t)*float(im.info['far'])**t*float(im.info.get('unit',1))
 valid=(raw>0)&(raw<65535)&np.isfinite(gt)&(gt>.001)&(gt<1000)
 for res in [504,672]:
  with torch.inference_mode():pred=model.inference([rgb],process_res=res,process_res_method='upper_bound_resize')
  d=np.asarray(pred.depth)[0];score=1/np.maximum(d,1e-6);score=F.interpolate(torch.from_numpy(score.copy())[None,None],size=gt.shape,mode='bilinear',align_corners=False)[0,0].numpy()
  a,b=np.linalg.lstsq(np.column_stack([score[valid],np.ones(valid.sum())]),1/gt[valid],rcond=None)[0];aligned=np.clip(1/np.maximum(score*a+b,1e-6),1e-6,1000);ratio=np.maximum(aligned[valid]/gt[valid],gt[valid]/aligned[valid])
  rows[res].append(dict(index=i,id=r['id'],absrel=float(np.mean(abs(aligned[valid]-gt[valid])/gt[valid])),delta1=float(np.mean(ratio<1.25)),rmse=float(np.sqrt(np.mean((aligned[valid]-gt[valid])**2)))))
 (out/'status.json').write_text(json.dumps(dict(status='evaluating',completed=len(rows[504]),total=100)))
summary=dict(scope='fixed100 uniformly sampled GSO images; diagnostic only, not full1030; GT used only for inverse-affine evaluation; processing variants change aspect ratio and pixel count',indices=indices,variants={})
for arm in ['dvd11','dino2500','joint2500','da3_giant']:
 full=json.loads((P/arm/'GSO/results.json').read_text());selected=[full[i] for i in indices];summary['variants'][arm+'_common384x672']={k:float(np.mean([r[k] for r in selected])) for k in ['absrel','delta1','rmse']}
for res,rs in rows.items():
 summary['variants']['da3_giant_native_AR_'+str(res)]={k:float(np.mean([r[k] for r in rs])) for k in ['absrel','delta1','rmse']}
 (out/f'results_native_AR_{res}.json').write_text(json.dumps(rs))
(out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'status.json').write_text(json.dumps(dict(status='complete',completed=100)));print(json.dumps(summary),flush=True)
