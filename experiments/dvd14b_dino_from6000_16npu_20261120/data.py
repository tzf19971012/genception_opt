import json,random
from pathlib import Path
import cv2,numpy as np,torch
from tartanair_loader import load_tartanair_clip
from hypersim_loader import load_hypersim_image
from new_loader import manifest,load_new_image,DOMAINS

class TrainingData:
    def __init__(self,root,h,w,t,seed):
        root=Path(root);self.h=h;self.w=w;self.t=t;self.rng=random.Random(seed)
        self.vk=[x for x in json.loads((root/'vkitti_videos.json').read_text()) if x['split']=='train']
        self.ta=json.loads((root/'tartanair_manifest.json').read_text())
        self.hy=json.loads((root/'hypersim_manifest.json').read_text())
        assert self.vk and self.ta and self.hy
        assert {x['scene'] for x in self.vk}=={'Scene01','Scene02','Scene06'}
        self.extra={k:manifest(k) for k in ['spring','mvs','unreal']}
        assert all(self.extra.values())
        self.val=json.loads((root/'validation_manifest.json').read_text())

    def state_dict(self):return self.rng.getstate()
    def load_state_dict(self,state):self.rng.setstate(state)

    def vkitti(self,item,start,device):
        depth=np.load(item['depth'],mmap_mode='r');mask=np.load(item['mask'],mmap_mode='r')
        cap=cv2.VideoCapture(item['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,start)
        rgbs=[];ds=[];ms=[]
        for i in range(self.t):
            ok,bgr=cap.read();assert ok,(item['id'],start,i)
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2]
            d=np.array(depth[start+i,:h,:w],copy=True);m=np.array(mask[start+i,:h,:w],copy=True)&np.isfinite(d)&(d>0)
            scale=max(self.h/h,self.w/w);rh,rw=round(h*scale),round(w*scale);top,left=(rh-self.h)//2,(rw-self.w)//2
            rgbs.append(cv2.resize(rgb,(rw,rh))[top:top+self.h,left:left+self.w])
            ds.append(cv2.resize(d,(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+self.h,left:left+self.w])
            ms.append(cv2.resize(m.astype('uint8'),(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+self.h,left:left+self.w].astype(bool))
        cap.release();depth=np.stack(ds);mask=np.stack(ms);assert mask.any()
        inv=np.where(mask,1/np.maximum(depth,1e-4),0);lo,hi=np.quantile(inv[mask],[.02,.98])
        target=np.clip((inv-lo)/max(hi-lo,1e-5),0,1);target[~mask]=0
        rgb=torch.from_numpy(np.stack(rgbs)).permute(0,3,1,2).float()[None]/255
        target=torch.from_numpy(target.copy())[None,:,None].repeat(1,1,3,1,1)
        return rgb.to(device),target.to(device,torch.bfloat16),depth,mask,dict(domain='vkitti',video=item['id'],scene=item['scene'],start=start,frames=self.t)

    def sample(self,step,device):
        domain=step%6
        if domain>=3:return load_new_image(self.rng.choice(self.extra[DOMAINS[domain]]),self.h,self.w,device,'inverse')
        if domain==2:return load_hypersim_image(self.rng.choice(self.hy),self.h,self.w,device)
        if domain==1:
            item=self.rng.choice(self.ta);start=self.rng.randint(0,item['frames']-self.t)
            return load_tartanair_clip(item,start,self.h,self.w,self.t,device)
        item=self.rng.choice(self.vk);n=len(np.load(item['depth'],mmap_mode='r'));start=self.rng.randint(0,n-self.t)
        return self.vkitti(item,start,device)
