import json,os
from pathlib import Path
import numpy as np,torch
DATA=Path(os.environ.get('DVD_NEW_DATA_ROOT','/mnt/sfs_turbo/DVD/experiments/six_domain_data_20261118'))
DOMAINS=['vkitti','tartanair','hypersim','spring','mvs','unreal']
def manifest(domain):return json.loads((DATA/(domain+'_manifest.json')).read_text())
def represented(result,kind='inverse'):
 rgb,_,d,m,info=result;m=m.astype(bool)&np.isfinite(d)&(d>0)
 if m.sum()<3:raise ValueError('empty target')
 value=np.zeros_like(d,dtype=np.float32)
 value[m]=1/np.maximum(d[m],1e-4) if kind=='inverse' else np.log(np.maximum(d[m],1e-4))
 lo,hi=np.quantile(value[m],[.02,.98]);q=np.clip((value-lo)/max(hi-lo,1e-5),0,1);q[~m]=0
 target=torch.from_numpy(q.copy())[None,:,None].repeat(1,1,3,1,1).to(rgb.device,torch.bfloat16)
 return rgb,target,d,m,info

def load_new_image(item,h,w,device,kind='inverse'):
 with np.load(item['cache'],allow_pickle=False) as a:rgb=a['rgb'];d=a['depth'];m=a['valid']
 if rgb.shape!=(h,w,3) or d.shape!=(h,w):raise ValueError('cache dimensions changed')
 inp=torch.from_numpy(rgb.copy()).permute(2,0,1)[None,None].float().to(device)/255
 return represented((inp,None,d[None],m[None],dict(domain=item['domain'],scene=item['scene'],video=item['id'],frames=1,start=0)),kind)
