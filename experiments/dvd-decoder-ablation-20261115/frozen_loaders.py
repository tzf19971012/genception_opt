import torch,numpy as np,cv2,random
from pathlib import Path
H,W,T,DEVICE=384,672,1,"npu:0"
def load_vkitti_clip(item,start=None):
 depth=np.load(item['depth'],mmap_mode='r');mask=np.load(item['mask'],mmap_mode='r');n=len(depth);start=random.randint(0,n-T) if start is None else start;assert 0<=start<=n-T
 cap=cv2.VideoCapture(item['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,start);rgbs=[];ds=[];ms=[]
 for i in range(T):
  ok,bgr=cap.read();assert ok,(item['id'],start,i)
  rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2];d=np.array(depth[start+i,:h,:w],copy=True);m=np.array(mask[start+i,:h,:w],copy=True)&np.isfinite(d)&(d>0)
  scale=max(H/h,W/w);rh,rw=round(h*scale),round(w*scale);top,left=(rh-H)//2,(rw-W)//2
  rgbs.append(cv2.resize(rgb,(rw,rh))[top:top+H,left:left+W]);ds.append(cv2.resize(d,(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+H,left:left+W]);ms.append(cv2.resize(m.astype('uint8'),(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+H,left:left+W].astype(bool))
 cap.release();rgb=torch.from_numpy(np.stack(rgbs)).permute(0,3,1,2).float()[None]/255;d=np.stack(ds);m=np.stack(ms);inv=np.where(m,1/np.maximum(d,1e-4),0);lo,hi=np.quantile(inv[m],[.02,.98]);target=np.clip((inv-lo)/max(hi-lo,1e-5),0,1);target[~m]=0
 return rgb.to(DEVICE),torch.from_numpy(target.copy())[None,:,None].repeat(1,1,3,1,1).to(DEVICE,torch.bfloat16),d,m,dict(video=item['id'],scene=item['scene'],start=start,frames=T)
def load_tartanair_clip(item,start,H,W,T,DEVICE):
 from pathlib import Path
 import numpy as np,cv2,torch,random
 n=item["frames"];start=random.randint(0,n-T) if start is None else start
 assert 0<=start<=n-T,(item["id"],start,n)
 rgbs=[];ds=[];ms=[];side=item["side"]
 for idx in range(start,start+T):
  fid=item["frame_ids"][idx];rgb=cv2.imread(str(Path(item["rgb_dir"])/(fid+"_"+side+".png")));assert rgb is not None
  rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB);d=np.load(Path(item["depth_dir"])/(fid+"_"+side+"_depth.npy"));assert d.shape==rgb.shape[:2]
  m=np.isfinite(d)&(d>1e-3)&(d<80);d=np.where(m,d,0).astype(np.float32);h,w=rgb.shape[:2];scale=max(H/h,W/w);rh,rw=round(h*scale),round(w*scale);top,left=(rh-H)//2,(rw-W)//2
  rgbs.append(cv2.resize(rgb,(rw,rh))[top:top+H,left:left+W]);ds.append(cv2.resize(d,(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+H,left:left+W]);ms.append(cv2.resize(m.astype(np.uint8),(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+H,left:left+W].astype(bool))
 rgb=torch.from_numpy(np.stack(rgbs)).permute(0,3,1,2).float()[None]/255;d=np.stack(ds);m=np.stack(ms);assert m.any();inv=np.where(m,1/np.maximum(d,1e-4),0);lo,hi=np.quantile(inv[m],[.02,.98]);target=np.clip((inv-lo)/max(hi-lo,1e-5),0,1);target[~m]=0
 return rgb.to(DEVICE),torch.from_numpy(target.copy())[None,:,None].repeat(1,1,3,1,1).to(DEVICE,torch.bfloat16),d,m,dict(video=item["id"],scene=item["scene"],domain="tartanair",start=start,frames=T)

def load_hypersim_image(item,H,W,DEVICE):
 import cv2,numpy as np,torch
 rgb=cv2.imread(item["rgb"]);raw=cv2.imread(item["depth"],cv2.IMREAD_UNCHANGED);assert rgb is not None and raw is not None and raw.dtype==np.uint16
 rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB);assert rgb.shape[:2]==raw.shape;d=raw.astype(np.float32)/1000.;m=(raw>0)&np.isfinite(d)&(d>1e-3)&(d<80)
 h,w=d.shape;scale=max(H/h,W/w);rh,rw=round(h*scale),round(w*scale);top,left=(rh-H)//2,(rw-W)//2
 rgb=cv2.resize(rgb,(rw,rh))[top:top+H,left:left+W];d=cv2.resize(d,(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+H,left:left+W];m=cv2.resize(m.astype(np.uint8),(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+H,left:left+W].astype(bool)
 if not m.any():raise ValueError("Hypersim contains no valid depth after crop: "+item["depth"])
 inv=np.where(m,1/np.maximum(d,1e-4),0);lo,hi=np.quantile(inv[m],[.02,.98]);target=np.clip((inv-lo)/max(hi-lo,1e-5),0,1);target[~m]=0
 rgb=torch.from_numpy(rgb.copy()).permute(2,0,1)[None,None].float()/255;target=torch.from_numpy(target.copy())[None,None,None].repeat(1,1,3,1,1)
 return rgb.to(DEVICE),target.to(DEVICE,torch.bfloat16),d[None],m[None],dict(video=item["id"],scene=item["scene"],domain="hypersim",start=0,frames=1)
