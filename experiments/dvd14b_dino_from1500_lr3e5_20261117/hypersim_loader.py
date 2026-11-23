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
