"""Fixed RGB-only depth and diagnostic point-cloud comparison. GT used only after inference."""
from pathlib import Path
import os,sys,json,time,hashlib,argparse,traceback
ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['dvd11','dino2500','joint2500'],required=True);a=ap.parse_args()
P=Path(__file__).resolve().parent;OUT=P/a.arm;OUT.mkdir(exist_ok=True)
BASE=Path('/mnt/sfs_turbo/DVD/experiments/dvd_dino_joint_decoder_dit_lr1e6_six_cloud4_20261121')
sys.path[:0]=[str(BASE),'/mnt/sfs_turbo/DVD']
def atomic(f,d):
 q=f.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(f)
def status(**kw):atomic(OUT/'status.json',dict(time=time.time(),pid=os.getpid(),arm=a.arm,**kw))
try:
 import numpy as np,torch,torch_npu
 from torch_npu.contrib import transfer_to_npu
 import torch.nn.functional as F
 from PIL import Image
 import cv2
 cv2.setNumThreads(1);torch.set_num_threads(4);torch.npu.set_device('npu:0');torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
 from dvd_prior import FrozenDVDPrior
 from joint_prior import FrozenDVDPrior as JointPrior
 from model import DecoderOnly
 status(status='loading')
 source='/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/frozen_prior_step2500.pt'
 prior=FrozenDVDPrior(source,'npu:0');model=DecoderOnly(prior).to('npu:0');model.joint_prior=JointPrior(source,'npu:0')
 if a.arm=='dvd11':
  from safetensors.torch import load_file
  sd=load_file('/mnt/sfs_turbo/DVD/ckpt/dvd_1.1.safetensors',device='cpu');sd={k.removeprefix('pipe.dit.'):v for k,v in sd.items() if k.startswith('pipe.dit.')}
  missing,unexpected=model.joint_prior.model.pipe.dit.load_state_dict(sd,strict=False);assert not unexpected and all('dino_adapters' in k for k in missing)
  for module in model.joint_prior.model.pipe.dit.dino_adapters:torch.nn.init.zeros_(module[-1].weight);torch.nn.init.zeros_(module[-1].bias)
  del sd
 elif a.arm=='joint2500':
  st=torch.load(str(BASE/'resume_trainer.pt'),map_location='cpu',weights_only=False,mmap=True);assert st['optimizer_step']==2500
  model.decoder.load_state_dict(st['decoder'],strict=True);named=dict(model.joint_prior.model.pipe.dit.named_parameters());assert set(st['dit_trainable'])=={n for n,v in named.items() if v.requires_grad}
  with torch.no_grad():
   for n,v in st['dit_trainable'].items():named[n].copy_(v)
  del st
 model.eval().requires_grad_(False)
 protocol=dict(arm=a.arm,input='RGB only; fixed384x672; camera supplied only to backprojection',depth_score='original rawchannel clamp[-1,1] then mean; (score+1)/2',alignment='per-image least-squares inverse-depth affine, GT-assisted diagnostic only',clouds='raw relative inverse median depth normalized1 withoutGT; separate GT-aligned cloud explicitly labelled',baseline_source=source,joint_checkpoint=str(BASE/'resume_trainer.pt') if a.arm=='joint2500' else None,training_overlap='own DINO base: VKITTI,TartanAir,Hypersim,RE10K; joint additionally6domain VKITTI,TartanAir,Hypersim,Spring,MVS-Synth,UnrealStereo4K; no own BlendedMVS/GSO/iBims fine-tuning; upstream DVD pretraining overlap not certified',point_metrics='after GT inverse-affine: normalized symmetric NN distance and normal angular error, not metric-scale recovery',test_selects_training=False)
 atomic(OUT/'protocol.json',protocol)
 def backproject(d,K):
  h,w=d.shape;y,x=np.mgrid[:h,:w];rays=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T;return rays*d[...,None]
 def ply(f,xyz,rgb,mask):
  sel=np.zeros(mask.shape,bool);sel[::3,::3]=True;sel&=mask&np.isfinite(xyz).all(-1)
  v=np.empty(int(sel.sum()),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
  for i,k in enumerate(['x','y','z']):v[k]=xyz[...,i][sel]
  for i,k in enumerate(['red','green','blue']):v[k]=rgb[...,i][sel]
  with f.open('wb') as o:o.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'%len(v)).encode());v.tofile(o)
 def load(r):
  rgb=np.array(Image.open(r['rgb']).convert('RGB'));h,w=rgb.shape[:2]
  if r['encoding']=='logpng':
   with Image.open(r['depth']) as im:
    raw=np.array(im);t=(raw.astype(np.float32)-1)/65533;gt=float(im.info['near'])**(1-t)*float(im.info['far'])**t*float(im.info.get('unit',1))
   valid=(raw>0)&(raw<65535)&np.isfinite(gt)&(gt>.001)&(gt<r['max_depth'])
  else:
   import OpenEXR
   with OpenEXR.File(r['depth']) as exr:gt=exr.channels()['Y'].pixels.astype(np.float32).copy()
   if gt.ndim==3:gt=gt[...,0]
   valid=np.isfinite(gt)&(gt>1e-6)
  assert gt.shape==(h,w) and valid.sum()>20
  return rgb,gt,valid
 def run_dataset(name,records,full):
  dest=OUT/name;dest.mkdir(exist_ok=True);rows=[]
  atomic(dest/'manifest.json',dict(full=full,count=len(records),records=records,sha256=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()))
  for i,r in enumerate(records):
   f=dest/r['id'];f.mkdir(exist_ok=True)
   if (f/'metrics.json').exists():rows.append(json.loads((f/'metrics.json').read_text()));continue
   rgb,gt,valid=load(r);h,w=gt.shape;start=time.time()
   inp=F.interpolate(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float().to('npu:0')/255,size=(384,672),mode='bilinear',align_corners=False)
   with torch.inference_mode():
    score=(model(inp,rgb_input=True,clamp=True)+1)*.5
    score=F.interpolate(score.float(),size=(h,w),mode='bilinear',align_corners=False)[0,0].cpu().numpy()
   assert np.isfinite(score).all()
   scale,shift=np.linalg.lstsq(np.column_stack([score[valid],np.ones(valid.sum())]),1/gt[valid],rcond=None)[0]
   upper=r.get('max_depth') or float(np.max(gt[valid]));depth=np.clip(1/np.maximum(scale*score+shift,1e-6),1e-6,upper)
   ratio=np.maximum(depth[valid]/gt[valid],gt[valid]/depth[valid])
   row=dict(index=i,id=r['id'],absrel=float(np.mean(abs(depth[valid]-gt[valid])/gt[valid])),delta1=float(np.mean(ratio<1.25)),rmse=float(np.sqrt(np.mean((depth[valid]-gt[valid])**2))),inverse_scale=float(scale),inverse_shift=float(shift),seconds=time.time()-start)
   np.savez_compressed(f/'prediction.npz',score=score,aligned_depth=depth,valid=valid)
   if 'K' in r and r.get('visualize'):
    K=np.array(r['K'],float);xyz=backproject(depth,K);gxyz=backproject(gt,K)
    norm=float(np.median(gt[valid]));y,x=np.mgrid[:h,:w];mask=valid&(y%4==0)&(x%4==0)
    from scipy.spatial import cKDTree
    pc=xyz[mask]/norm;gc=gxyz[mask]/norm;d1=cKDTree(gc).query(pc)[0];d2=cKDTree(pc).query(gc)[0]
    row['aligned_symmetric_nn_median_depth_units']=float((d1.mean()+d2.mean())/2)
    def normals(x):return np.cross(x[1:-1,2:]-x[1:-1,:-2],x[2:,1:-1]-x[:-2,1:-1])
    n=normals(xyz);gn=normals(gxyz);nm=valid[1:-1,1:-1]&valid[1:-1,2:]&valid[1:-1,:-2]&valid[2:,1:-1]&valid[:-2,1:-1]
    den=np.linalg.norm(n,axis=-1)*np.linalg.norm(gn,axis=-1);nm&=den>1e-10
    angles=np.degrees(np.arccos(np.clip(abs((n*gn).sum(-1))/np.maximum(den,1e-10),0,1)));row['normal_angle_mean_deg']=float(angles[nm].mean())
    ply(f/'aligned_diagnostic.ply',xyz,rgb,valid);ply(f/'gt.ply',gxyz,rgb,valid)
    relative=1/np.maximum(score,1e-3);relative/=np.median(relative[np.isfinite(relative)])
    ply(f/'raw_relative_no_gt.ply',backproject(relative,K),rgb,np.isfinite(relative))
    np.savez_compressed(f/'geometry.npz',rgb=rgb,gt=gt,K=K,**({'c2w':np.array(r['c2w'])} if 'c2w' in r else {}))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,4,figsize=(16,4));axs[0].imshow(rgb);axs[0].set_title(name+' RGB');lo,hi=np.percentile(1/gt[valid],[2,98]);axs[1].imshow(np.where(valid,1/gt,np.nan),cmap='magma',vmin=lo,vmax=hi);axs[1].set_title('GT inverse');axs[2].imshow(np.where(valid,score*scale+shift,np.nan),cmap='magma',vmin=lo,vmax=hi);axs[2].set_title(a.arm+' aligned %.4f'%row['absrel'])
    for pts,label,c in [(gc,'GT','black'),(pc,a.arm,'tab:red')]:axs[3].scatter(pts[::5,0],pts[::5,2],s=.1,c=c,label=label)
    limits=np.percentile(gc[:,[0,2]],[1,99],axis=0);axs[3].set_xlim(limits[:,0]);axs[3].set_ylim(limits[:,1]);axs[3].set_aspect('equal');axs[3].legend();axs[3].set_title('Side view, GT-aligned')
    for ax in axs[:3]:ax.axis('off')
    fig.tight_layout();fig.savefig(f/'comparison.png',dpi=120);plt.close(fig)
   atomic(f/'metrics.json',row);rows.append(row);status(status='evaluating',dataset=name,completed=len(rows),total=len(records),last=row)
   if len(rows)%10==0:atomic(dest/'results.json',rows)
  summary=dict(dataset=name,count=len(rows),full=full,arm=a.arm,metrics={k:float(np.mean([r[k] for r in rows])) for k in ['absrel','delta1','rmse']},alignment=protocol['alignment'])
  atomic(dest/'results.json',rows);atomic(dest/'summary.json',summary);print('SUMMARY',json.dumps(summary),flush=True)
 # Fixed existing benchmark scenes for colored point-cloud inspection.
 reg=json.loads(Path('/mnt/sfs_turbo/t00845730/data/dvd_eval_full_20261115/registry.json').read_text())
 for name in ['NYUv2','KITTI']:
  root=Path(reg[name]['root']);ids=(root/'.index.txt').read_text().splitlines();records=[]
  for i in [0,len(ids)//3,2*len(ids)//3,len(ids)-1]:
   q=root/ids[i];im=Image.open(q/'image.jpg');w,h=im.size;meta=json.loads((q/'meta.json').read_text());K=np.array(meta['intrinsics']);K[0]*=w;K[1]*=h
   records.append(dict(id=f'{i:05d}',rgb=str(q/'image.jpg'),depth=str(q/'depth.png'),encoding='logpng',max_depth=reg[name]['max_depth'],K=K.tolist(),visualize=True))
  run_dataset(name,records,False)
 # Scene-balanced, pre-fixed BlendedMVS screen: 4 views in each of all50 held-out scenes.
 b=Path('/mnt/sfs_turbo/t00845730/data/blendedmvs');test=[json.loads(l) for l in (b/'manifest_test.jsonl').read_text().splitlines()];train={json.loads(l)['scene_id'] for l in (b/'manifest_train.jsonl').read_text().splitlines()};assert not(train&{r['scene_id'] for r in test})
 records=[]
 for si,scene in enumerate(test):
  vs=scene['views']
  for vi in np.linspace(0,len(vs)-1,4,dtype=int):
   v=vs[vi];records.append(dict(id=scene['scene_id']+'_'+v['view_id'],scene=scene['scene_id'],rgb=str(b/'extracted'/v['rgb_path']),depth=str(b/'extracted'/v['depth_path']),encoding='exr',K=v['K'],c2w=v['c2w'],visualize=si<3))
 run_dataset('BlendedMVS_test50_screen200',records,False)
 extra=Path('/mnt/sfs_turbo/t00845730/data/dvd_eval_extra_20261121')
 while not (extra/'download_complete.json').exists():status(status='waiting_for_extra_download');time.sleep(15)
 for name in ['iBims-1','GSO']:
  indexes=list(extra.glob(name+'/**/.index.txt'));assert len(indexes)==1,indexes
  root=indexes[0].parent;ids=indexes[0].read_text().splitlines();assert len(ids)=={'iBims-1':100,'GSO':1030}[name]
  records=[]
  for i,key in enumerate(ids):
   q=root/key;w,h=Image.open(q/'image.jpg').size;K=np.array(json.loads((q/'meta.json').read_text())['intrinsics']);K[0]*=w;K[1]*=h
   records.append(dict(id=f'{i:05d}',rgb=str(q/'image.jpg'),depth=str(q/'depth.png'),encoding='logpng',max_depth=1000.,K=K.tolist(),visualize=i<4))
  run_dataset(name,records,True)
 status(status='complete')
except Exception:
 status(status='failed',error=traceback.format_exc());raise
