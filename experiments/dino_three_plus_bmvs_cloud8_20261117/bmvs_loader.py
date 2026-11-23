import os
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
def read_depth(path):
 import OpenEXR,numpy as np
 with OpenEXR.File(path) as f:
  channels=f.channels();assert 'Y' in channels,(path,list(channels));d=channels['Y'].pixels.astype(np.float32).copy()
 assert d.ndim==2,(path,d.shape)
 return d

def load_bmvs_image(item,H,W,DEVICE):
 import cv2,numpy as np,torch
 d=read_depth(item['depth']);rgb=cv2.imread(item['rgb']);assert rgb is not None and rgb.shape[:2]==d.shape,item
 rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB);m=np.isfinite(d)&(d>1e-6)
 h,w=d.shape;scale=max(H/h,W/w);rh,rw=round(h*scale),round(w*scale);top,left=(rh-H)//2,(rw-W)//2
 rgb=cv2.resize(rgb,(rw,rh))[top:top+H,left:left+W];d=cv2.resize(d,(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+H,left:left+W];m=cv2.resize(m.astype(np.uint8),(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+H,left:left+W].astype(bool)
 assert m.mean()>=.01,item
 inv=np.zeros_like(d);inv[m]=1/d[m];lo,hi=np.quantile(inv[m],[.02,.98]);assert np.isfinite(hi) and hi-lo>1e-8,item
 target=np.clip((inv-lo)/(hi-lo),0,1);target[~m]=0
 rgb=torch.from_numpy(rgb.copy()).permute(2,0,1)[None,None].float()/255;target=torch.from_numpy(target.copy())[None,None,None].repeat(1,1,3,1,1)
 return rgb.to(DEVICE),target.to(DEVICE,torch.bfloat16),d[None],m[None],dict(video=item['id'],scene=item['scene'],domain='bmvs',frames=1,start=0)
