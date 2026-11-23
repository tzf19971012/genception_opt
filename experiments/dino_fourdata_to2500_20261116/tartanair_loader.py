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
