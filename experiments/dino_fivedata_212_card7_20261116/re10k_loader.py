import random
from pathlib import Path
import numpy as np,cv2,torch

def load_re10k_clip(item,start=None,H=384,W=672,T=9,device='cpu'):
 views=item['views'];start=random.randint(0,len(views)-T) if start is None else start
 assert 0<=start<=len(views)-T
 rgbs=[];depths=[];masks=[]
 for v in views[start:start+T]:
  bgr=cv2.imread(v['rgb']);assert bgr is not None,v['rgb']
  rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
  with np.load(v['depth']) as f:d=f['depth'].astype(np.float32)
  h,w=rgb.shape[:2];assert d.shape==(h,w),(v['depth'],d.shape,(h,w))
  m=np.isfinite(d)&(d>1e-3)
  scale=max(H/h,W/w);rh,rw=round(h*scale),round(w*scale);top,left=(rh-H)//2,(rw-W)//2
  rgbs.append(cv2.resize(rgb,(rw,rh))[top:top+H,left:left+W])
  depths.append(cv2.resize(np.where(m,d,0),(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+H,left:left+W])
  masks.append(cv2.resize(m.astype('uint8'),(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+H,left:left+W].astype(bool))
 d=np.stack(depths);m=np.stack(masks);assert m.mean()>.5
 inv=np.where(m,1/np.maximum(d,1e-4),0);lo,hi=np.quantile(inv[m],[.02,.98])
 target=np.clip((inv-lo)/max(hi-lo,1e-5),0,1);target[~m]=0
 rgb=torch.from_numpy(np.stack(rgbs)).permute(0,3,1,2).float()[None]/255
 return rgb.to(device),torch.from_numpy(target.copy())[None,:,None].repeat(1,1,3,1,1).to(device,torch.bfloat16),d,m,dict(video=item['id'],scene=item['scene'],domain='re10k',start=start,frames=T,view_ids=[v['view_id'] for v in views[start:start+T]])
