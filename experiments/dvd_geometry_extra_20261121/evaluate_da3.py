"""Fixed RGB-only depth and diagnostic point-cloud comparison. GT used only after inference."""
from pathlib import Path
import os,sys,json,time,hashlib,argparse,traceback
ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['da3_giant'],required=True);ap.add_argument('--dataset',required=True);ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1);a=ap.parse_args()
P=Path(__file__).resolve().parent;OUT=P/a.arm;OUT.mkdir(exist_ok=True)
PART=OUT/'shards'/a.dataset/f'part_{a.shard}';PART.mkdir(parents=True,exist_ok=True)
BASE=Path('/mnt/sfs_turbo/DVD/experiments/dvd_dino_joint_decoder_dit_lr1e6_six_cloud4_20261121')
sys.path[:0]=[str(BASE),'/mnt/sfs_turbo/DVD']
def atomic(f,d):
 q=f.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(f)
def status(**kw):atomic(PART/'status.json',dict(time=time.time(),pid=os.getpid(),arm=a.arm,shard=a.shard,shards=a.shards,**kw))
try:
 import numpy as np,torch,torch_npu
 from torch_npu.contrib import transfer_to_npu
 import torch.nn.functional as F
 from PIL import Image
 import cv2
 cv2.setNumThreads(1);torch.set_num_threads(4);torch.npu.set_device('npu:0');torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
 sys.path[:0]=['/mnt/sfs_turbo/t00845730/data/dl3dv_da3_jobs/deps','/mnt/sfs_turbo/t00845730/zhangyiheng/Depth-Anything-3/src']
 from depth_anything_3.api import DepthAnything3
 status(status='loading')
 checkpoint='/mnt/sfs_turbo/t00845730/zhangyiheng/data/UAV-MOT-training-assets-20261009/checkpoints/DA3-GIANT'
 model=DepthAnything3.from_pretrained(checkpoint).to('npu:0').eval()
 protocol=dict(arm=a.arm,checkpoint=checkpoint,input='single RGB only, bilinear384x672 then roundeduint8, bottomreplicatepad8 to392x672 for14patchDA3; API upper_bound_resize process_res672, crop384x672 afterdepthprediction',camera_input=False,confidence_filter=False,alignment='per-image least-squares inverse-depth affine, GT-assisted diagnostic only',point_metrics='same GTmask,K and geometry code as DVD3arms',clouds='raw relative median1 withoutGTscale fit; separate GT-inverse-affine diagnostic',test_selects_training=False)
 atomic(PART/'protocol.json',protocol)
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
  atomic(PART/'manifest.json',dict(full=full,count=len(records),records=records,sha256=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()))
  for i,r in enumerate(records):
   if i%a.shards!=a.shard:continue
   f=dest/r['id'];f.mkdir(exist_ok=True)
   if (f/'metrics.json').exists():rows.append(json.loads((f/'metrics.json').read_text()));continue
   rgb,gt,valid=load(r);h,w=gt.shape;start=time.time()
   inp=F.interpolate(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float().to('npu:0')/255,size=(384,672),mode='bilinear',align_corners=False)
   with torch.inference_mode():
    ph,pw=(-384)%14,(-672)%14
    padded=F.pad(inp,(0,pw,0,ph),mode='replicate')[0].permute(1,2,0).cpu().numpy()
    prediction=model.inference([(padded*255).round().clip(0,255).astype('uint8')],process_res=672,process_res_method='upper_bound_resize')
    dp=np.asarray(prediction.depth)[0];assert dp.shape==(384+ph,672+pw),dp.shape
    assert np.isfinite(dp).all() and (dp>0).all()
    score=torch.from_numpy((1/np.maximum(dp[:384,:672],1e-6)).copy())[None,None]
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
   if len(rows)%10==0:atomic(PART/'results.json',rows)
  summary=dict(dataset=name,count=len(rows),full=full and a.shards==1,cohort_count=len(records),shard=a.shard,shards=a.shards,arm=a.arm,metrics={k:float(np.mean([r[k] for r in rows])) for k in ['absrel','delta1','rmse']},alignment=protocol['alignment'])
  atomic(PART/'results.json',rows);atomic(PART/'summary.json',summary);print('SUMMARY',json.dumps(summary),flush=True)
 manifest=json.loads((P/'dvd11'/a.dataset/'manifest.json').read_text())
 assert manifest['count']=={'BlendedMVS_test50_screen200':200,'iBims-1':100,'GSO':1030}[a.dataset]
 run_dataset(a.dataset,manifest['records'],manifest['full'])
 status(status='complete',dataset=a.dataset)
except Exception:
 status(status='failed',error=traceback.format_exc());raise
