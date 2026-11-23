from pathlib import Path
import json,numpy as np
from scipy.spatial import cKDTree
P=Path(__file__).resolve().parent
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
reports=[]
def xyz(depth,K,c2w):
 h,w=depth.shape;y,x=np.mgrid[:h,:w];rays=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T;cam=rays*depth[...,None];return cam@c2w[:3,:3].T+c2w[:3,3]
def ply(f,xyz,rgb):
 v=np.empty(len(xyz),dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')])
 for i,k in enumerate(['x','y','z']):v[k]=xyz[:,i]
 for i,k in enumerate(['red','green','blue']):v[k]=rgb[:,i]
 with f.open('wb') as o:o.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'%len(v)).encode());v.tofile(o)
for arm in ['dvd11','dino2500','joint2500']:
 root=P/arm/'BlendedMVS_test50_screen200';groups={}
 for f in sorted(root.glob('*/geometry.npz')):groups.setdefault(f.parent.name.rsplit('_',1)[0],[]).append(f)
 for scene,fs in groups.items():
  if len(fs)!=4:continue
  data=[]
  for f in fs:
   g=dict(np.load(f));g.update(dict(np.load(f.parent/'prediction.npz')));data.append(g)
  xs=np.concatenate([d['score'][d['valid']][::8] for d in data]);ys=np.concatenate([1/d['gt'][d['valid']][::8] for d in data]);a,b=np.linalg.lstsq(np.column_stack([xs,np.ones(len(xs))]),ys,rcond=None)[0]
  gtpcs=[];pcs=[];colors=[];reproj=[]
  for d in data:
   h,w=d['gt'].shape;y,x=np.mgrid[:h,:w];mask=d['valid']&(y%5==0)&(x%5==0)
   gtpc=xyz(d['gt'],d['K'],d['c2w'])[mask];depth=np.clip(1/np.maximum(d['score']*a+b,1e-6),1e-6,float(np.max(d['gt'][d['valid']])));pc=xyz(depth,d['K'],d['c2w'])[mask]
   gtpcs.append(gtpc);pcs.append(pc);colors.append(d['rgb'][mask])
   for e in data:
    if e is d:continue
    cam=(gtpc-e['c2w'][:3,3])@e['c2w'][:3,:3];uv=cam@e['K'].T;zz=cam[:,2];uv=uv[:,:2]/np.maximum(zz[:,None],1e-8);ij=np.round(uv).astype(int);hh,ww=e['gt'].shape;m=(zz>0)&(ij[:,0]>=0)&(ij[:,0]<ww)&(ij[:,1]>=0)&(ij[:,1]<hh);ii=np.flatnonzero(m);u=ij[ii,0];v=ij[ii,1];other=e['gt'][v,u];ok=e['valid'][v,u]&(zz[ii]<=other*1.03);ii=ii[ok];other=other[ok]
    if len(ii):reproj.extend((abs(zz[ii]-other)/other).tolist())
  gtpc=np.concatenate(gtpcs);pc=np.concatenate(pcs);color=np.concatenate(colors);norm=float(np.median(np.concatenate([d['gt'][d['valid']] for d in data])));center=np.median(gtpc,axis=0)
  out=P/'multiview_diagnostics'/arm/scene;out.mkdir(parents=True,exist_ok=True);ply(out/'gt_world.ply',gtpc,color);ply(out/'shared_inverse_affine_world.ply',pc,color)
  audit=dict(gt_reprojection_samples=len(reproj),gt_reprojection_median_relative_error=float(np.median(reproj)) if reproj else None);audit['camera_check_pass']=len(reproj)>=100 and audit['gt_reprojection_median_relative_error']<.05
  row=dict(arm=arm,scene=scene,views=4,calibration='one inverse-affine fit shared by all4 views, usingGT; no per-frame scale adjustment',camera_audit=audit)
  if audit['camera_check_pass']:
   g=(gtpc-center)/norm;q=(pc-center)/norm;row['shared_calibrated_symmetric_nn_median_depth_units']=float((cKDTree(g).query(q)[0].mean()+cKDTree(q).query(g)[0].mean())/2)
  (out/'summary.json').write_text(json.dumps(row,indent=2));reports.append(row)
  fig=plt.figure(figsize=(12,5));limits=np.percentile((gtpc-center)/norm,[1,99],axis=0)
  for i,(pts,title) in enumerate([(gtpc,'GT fused4views'),(pc,arm+' shared GT inverse-affine')]):
   pts=(pts-center)/norm;ax=fig.add_subplot(1,2,i+1,projection='3d');ax.scatter(pts[::3,0],pts[::3,2],-pts[::3,1],c=color[::3]/255,s=.3,depthshade=False);ax.set_xlim(limits[:,0]);ax.set_ylim(limits[:,2]);ax.set_zlim(-limits[::-1,1]);ax.view_init(20,-65);ax.set_title(title)
  fig.savefig(out/'fusion.png',dpi=120,bbox_inches='tight');plt.close(fig)
(P/'multiview_geometry_summary.json').write_text(json.dumps(reports,indent=2));print(json.dumps(reports,indent=2))
