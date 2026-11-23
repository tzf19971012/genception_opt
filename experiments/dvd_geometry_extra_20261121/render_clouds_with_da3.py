from pathlib import Path
import numpy as np,time
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
for arm in ['dvd11','dino2500','joint2500','da3_giant','da3_native504']:
 for f in (P/arm/'iBims-1').glob('*/geometry.npz'):
  d=f.parent;out=d/'pointcloud_3d.png'
  if out.exists():continue
  g=np.load(f);pred=np.load(d/'prediction.npz');gt=g['gt'];mask=pred['valid'];rgb=g['rgb'];K=g['K'];h,w=gt.shape;y,x=np.mgrid[:h,:w];rays=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T
  norm=np.median(gt[mask]);raw=1/np.maximum(pred['score'],1e-3);raw/=np.median(raw)
  zs=[gt/norm,pred['aligned_depth']/norm,raw];labels=['GT / median GT depth',arm+' GT-affine diagnostic','Raw relative, no GT alignment']
  sel=mask&(x%4==0)&(y%4==0);gxyz=rays[sel]*zs[0][sel,None];lims=np.percentile(gxyz,[1,99],axis=0)
  fig=plt.figure(figsize=(15,5))
  for j,(z,label) in enumerate(zip(zs,labels)):
   xyz=rays[sel]*z[sel,None];ax=fig.add_subplot(1,3,j+1,projection='3d');ax.scatter(xyz[:,0],xyz[:,2],-xyz[:,1],c=rgb[sel]/255,s=.8,depthshade=False);ax.set_xlim(lims[:,0]);ax.set_ylim(lims[:,2]);ax.set_zlim(-lims[::-1,1]);ax.view_init(elev=18,azim=-65);ax.set_box_aspect((1,1,.75));ax.set_title(label);ax.set_xlabel('x');ax.set_ylabel('z');ax.set_zlabel('-y')
  fig.tight_layout();fig.savefig(out,dpi=120,bbox_inches='tight',pad_inches=.2);plt.close(fig)
print('Rendered colored3D point clouds')
