import os,sys,json,time,traceback
from pathlib import Path
ROOT=Path('/mnt/sfs_turbo/DVD');sys.path.insert(0,'/mnt/sfs_turbo/t00845730/zhangyiheng/Depth-Anything-3/src');import argparse
ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['Hypersim'],required=True);ap.add_argument('--output',required=True);cli=ap.parse_args();P=Path(cli.output);P.mkdir(parents=True,exist_ok=True)
import torch,torch_npu
from torch_npu.contrib import transfer_to_npu
import numpy as np
from PIL import Image
import torch.nn.functional as F
from omegaconf import OmegaConf
from accelerate import Accelerator
from safetensors.torch import load_file
from depth_anything_3.api import DepthAnything3


def save(name,x):
 p=P/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
try:
 torch.set_num_threads(4);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False;torch.npu.set_per_process_memory_fraction(.7)
 save('status.json',dict(status='loading',pid=os.getpid(),checkpoint='DA3-GIANT local checkpoint'))
 weights=Path('/mnt/sfs_turbo/t00845730/zhangyiheng/data/UAV-MOT-training-assets-20261009/checkpoints/DA3-GIANT')
 model=DepthAnything3.from_pretrained(str(weights)).to('npu:0').eval().requires_grad_(False)
 result='official DepthAnything3.from_pretrained local config and safetensors'
 manifest={'samples':json.loads((Path(__file__).parent/'selected200.json').read_text()),'source_count':7690}
 samples=manifest['samples'];lookup={str(i):x for i,x in enumerate(samples)};selected=list(lookup);max_depth=80
 save('protocol.json',dict(model='DA3-GIANT',dataset=cli.dataset,source_count=manifest['source_count'],samples=selected,input_size=[480,640],padding='replicate bottom10 right4; crop predicted depth',max_depth=max_depth,alignment='per image least squares affine disparity; same valid pixels and prediction clipping as DVD comparison',scope='full available index subset, MoGe processed sensor GT; no additional Eigen crop; not paper benchmark protocol reproduction'))
 rows=[]
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 for i,key in enumerate(selected):
  src=lookup[key];rgb=np.array(Image.open(src['rgb']).convert('RGB'));h,w=rgb.shape[:2]
  raw=np.array(Image.open(src['depth']));gt=raw.astype('float32')/1000;valid=(raw>0)&np.isfinite(gt)&(gt>.001)&(gt<max_depth)
  inp=F.interpolate(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float()/255,size=(480,640),mode='bilinear',align_corners=False)[:,None].to('npu:0')
  torch.npu.synchronize();start=time.time()
  with torch.inference_mode():
   padded=F.pad(inp.flatten(0,1),(0,4,0,10),mode='replicate').reshape(1,1,3,490,644)
   mean=torch.tensor([.485,.456,.406],device='npu:0').view(1,1,3,1,1);std=torch.tensor([.229,.224,.225],device='npu:0').view(1,1,3,1,1)
   output=model((padded-mean)/std,export_feat_layers=[])
   raw_depth=output['depth'][0,0].float()[:480,:640]
   assert raw_depth.shape==(480,640) and torch.isfinite(raw_depth).all() and (raw_depth>0).all()
  torch.npu.synchronize();seconds=time.time()-start
  disp=(1/raw_depth).cpu();disp=F.interpolate(disp[None,None],size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy();assert np.isfinite(disp).all()
  mask=valid&(disp>0);a=np.column_stack([disp[mask],np.ones(mask.sum())]);scale,shift=np.linalg.lstsq(a,1/gt[mask],rcond=None)[0];aligned=np.maximum(disp*scale+shift,.001);depth=np.clip(1/aligned,.001,max_depth)
  row=dict(index=i,sample=key,domain=cli.dataset,absrel=float(np.mean(np.abs(depth[valid]-gt[valid])/gt[valid])),delta1=float(np.mean(np.maximum(depth[valid]/gt[valid],gt[valid]/depth[valid])<1.25)),seconds=seconds,scale=float(scale),shift=float(shift),valid_fraction=float(valid.mean()),peak_allocated_gib=torch.npu.max_memory_allocated()/2**30)
  rows.append(row);folder=P/('sample_'+str(i).zfill(2));folder.mkdir(exist_ok=True);np.savez_compressed(folder/'depth.npz',predicted_disparity=disp,aligned_depth=depth,gt_depth=gt,valid=valid)
  gtvis=np.where(valid,1/gt,np.nan);lo,hi=np.nanpercentile(gtvis,[2,98]);fig,axs=plt.subplots(1,3,figsize=(15,4))
  axs[0].imshow(rgb);axs[0].set_title('RGB');axs[1].imshow(np.ma.masked_where(~valid,gtvis),cmap='magma',vmin=lo,vmax=hi);axs[1].set_title('GT inverse depth');axs[2].imshow(np.ma.masked_where(~valid,aligned),cmap='magma',vmin=lo,vmax=hi);axs[2].set_title('DA3-GIANT | AbsRel %.3f'%row['absrel'])
  for ax in axs:ax.axis('off')
  fig.tight_layout();fig.savefig(folder/'comparison.jpg',dpi=120);plt.close(fig)
  save('results.json',dict(samples=rows));save('status.json',dict(status='evaluating',completed=len(rows),total=len(selected),last=row));print(json.dumps(row),flush=True)
 summary={domain:{k:float(np.mean([r[k] for r in rows if domain=='all' or r['domain']==domain])) for k in ['absrel','delta1','seconds']} for domain in ['all']}
 save('summary.json',summary)
 html='<html><meta charset="utf-8"><body><h1>DA3-GIANT — KITTI/NYUv2 full available index evaluation</h1><p>Full available index subset, MoGe processed validation; per-image disparity affine alignment. Not paper benchmark reproduction.</p><pre>'+json.dumps(summary,indent=2)+'</pre>'
 for r in rows:html+='<p>'+r['sample']+'</p><img width="100%" src="sample_'+str(r['index']).zfill(2)+'/comparison.jpg">'
 (P/'report.html').write_text(html+'</body></html>');save('status.json',dict(status='complete',samples=len(rows),summary=summary))
except Exception:
 save('status.json',dict(status='failed',error=traceback.format_exc()));raise
