from pathlib import Path
from datetime import timedelta
import os,json,time,random,hashlib,traceback
import numpy as np
import torch,torch_npu
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from joint_prior import FrozenDVDPrior
from model import DecoderOnly
from training_data import load
from augmentation import augment_sample
from depth_core import depth_loss
from evaluation import REGISTRY,metrics
from PIL import Image
P=Path(__file__).resolve().parent
BASE=Path('/mnt/sfs_turbo/DVD/experiments/dvd_dino_joint_decoder_dit_lr1e6_six_cloud4_20261121')
R=int(os.environ['RANK']);W=int(os.environ['WORLD_SIZE']);L=int(os.environ['LOCAL_RANK']);D=torch.device('npu',L)
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def block(a,b):return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(8,b),nn.SiLU())
class Refiner(nn.Module):
 def __init__(self):
  super().__init__();self.a=block(4,32);self.b=block(32,64);self.c=block(64,128);self.d=block(192,64);self.e=block(96,32);self.head=nn.Conv2d(32,1,3,padding=1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
 def forward(self,rgb,coarse):
  a=self.a(torch.cat([rgb*2-1,coarse],1));b=self.b(F.avg_pool2d(a,2));c=self.c(F.avg_pool2d(b,2));d=self.d(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1));e=self.e(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1));return coarse+self.head(e).float()
@torch.no_grad()
def evaluate(step):
 ref.eval();report={}
 for name,spec in json.loads(REGISTRY.read_text()).items():
  if name not in ['KITTI','NYUv2','DIODE']:continue
  root=Path(spec['root']);idx=root/'.index.txt';ids=idx.read_text().splitlines();assert len(ids)==spec['count'] and hashlib.sha256(idx.read_bytes()).hexdigest()==spec['index_sha256'];rows=[];out=P/'evaluation'/f'{step:06d}'/name;out.mkdir(parents=True,exist_ok=True)
  with (out/f'rank{R}.jsonl').open('w') as stream:
   for i in range(R,len(ids),W):
    q=root/ids[i]
    with Image.open(q/'image.jpg') as im:rgb=np.array(im.convert('RGB'))
    with Image.open(q/'depth.png') as im:
     raw=np.array(im);t=(raw.astype(np.float32)-1)/65533;gt=float(im.info['near'])**(1-t)*float(im.info['far'])**t*float(im.info.get('unit',1))
    valid=(raw>0)&(raw<65535)&np.isfinite(gt)&(gt>.001)&(gt<spec['max_depth'])
    x=F.interpolate(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float().to(D)/255,size=(384,672),mode='bilinear',align_corners=False)
    coarse=base(x,rgb_input=True,clamp=True);pred=ref(x,coarse);row=dict(index=i,sample=ids[i])
    for arm,value in [('baseline',coarse),('residual',pred)]:
     score=F.interpolate((value.float()+1)/2,size=gt.shape,mode='bilinear',align_corners=False)[0,0].cpu().numpy();row[arm]=metrics(score,gt,valid,spec['max_depth'])
    rows.append(row);stream.write(json.dumps(row)+'\n');stream.flush()
    if len(rows)%20==0:write(P/f'rank{R}_status.json',dict(status='evaluating',step=step,dataset=name,completed=len(rows),time=time.time()))
  parts=[None]*W;dist.all_gather_object(parts,rows);allrows=sorted(sum(parts,[]),key=lambda r:r['index']);assert [r['index'] for r in allrows]==list(range(len(ids)))
  report[name]=dict(count=len(ids),**{arm:{k:float(np.mean([r[arm][k] for r in allrows])) for k in allrows[0][arm]} for arm in ['baseline','residual']})
  if R==0:write(out/'results.json',allrows);write(out/'summary.json',report[name]);print('FULL_EVAL',step,name,json.dumps(report[name]),flush=True)
 if R==0:write(P/'evaluation'/f'{step:06d}'/'summary.json',dict(step=step,full=True,results=report))
 ref.train()
step=0
try:
 import cv2
 cv2.setNumThreads(1);torch.set_num_threads(4);torch.npu.set_device(D);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False;dist.init_process_group('hccl',timeout=timedelta(minutes=60))
 from torch_npu.contrib import transfer_to_npu
 torch.manual_seed(42);random.seed(42);np.random.seed(42)
 write(P/f'rank{R}_status.json',dict(status='loading',time=time.time()))
 prior=FrozenDVDPrior('/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/frozen_prior_step2500.pt',D);base=DecoderOnly(prior).to(D);base.joint_prior=prior
 st=torch.load(str(P/'frozen_joint7000.pt'),map_location='cpu',weights_only=False,mmap=True);assert st['optimizer_step']==7000;base.decoder.load_state_dict(st['decoder'],strict=True);named=dict(prior.model.pipe.dit.named_parameters());assert set(st['dit_trainable'])=={n for n,p in named.items() if p.requires_grad}
 with torch.no_grad():
  for n,v in st['dit_trainable'].items():named[n].copy_(v)
 del st;base.eval().requires_grad_(False)
 ref=Refiner().to(D);wrapped=DDP(ref,device_ids=[L],broadcast_buffers=False);opt=torch.optim.AdamW(ref.parameters(),lr=1e-4,weight_decay=.01,foreach=False)
 records=[json.loads(l) for l in (BASE/'training_manifest.jsonl').read_text().splitlines()];groups={}
 for r in records:groups.setdefault(r['domain'],[]).append(r)
 domains=sorted(groups);assert len(domains)==6 and W==2;rng=random.Random(43+10007*R);aug=random.Random(61+10007*R)
 if R==0:write(P/'config.json',dict(source_step=7000,source=str(P/'frozen_joint7000.pt'),parameters=sum(p.numel() for p in ref.parameters()),steps=2000,world=W,microbatch=2,accumulation=4,global_batch=16,lr=1e-4,warmup=100,domains={k:len(v) for k,v in groups.items()},loss='inverse p2/p98 L1+2 gradient',baseline='frozen joint7000 raw3channel clamp then mean',residual='RGB and coarse score; zero initialized output head; no final clamp',evaluation='paired full KITTI652 NYU654 DIODE771 every500; same affine inverse alignment',manifest_sha256=hashlib.sha256((BASE/'training_manifest.jsonl').read_bytes()).hexdigest()))
 initial=ref.head.weight.detach().clone()
 for s in range(2000):
  start=time.time();opt.zero_grad(set_to_none=True);values=[]
  for acc in range(4):
   data=[augment_sample(load(rng.choice(groups[domains[(s*16+(acc*W+R)*2+j)%6]]),rng,384,672),aug) for j in range(2)]
   rgb=torch.stack([x['rgb'] for x in data]).to(D);gt=torch.stack([x['depth'] for x in data]).to(D);valid=torch.stack([x['valid'] for x in data]).to(D)
   with torch.no_grad():coarse=base(rgb,rgb_input=True,clamp=True)
   pred=wrapped(rgb,coarse)
   if s==0 and acc==0:assert torch.equal(pred,coarse)
   losses=depth_loss(pred,gt,valid);(losses['total']/4).backward();values.append(torch.stack([losses[k].detach() for k in ['total','l1','gradient']]))
  norm=torch.nn.utils.clip_grad_norm_(ref.parameters(),1.,foreach=False);assert torch.isfinite(norm)
  for g in opt.param_groups:g['lr']=1e-4*min((s+1)/100,1)
  opt.step();step=s+1;torch.npu.synchronize();assert all(p.grad is None and not p.requires_grad for p in base.parameters())
  v=torch.stack(values).mean(0);dist.all_reduce(v);v/=W;row=dict(status='training',step=step,losses=dict(zip(['total','l1','gradient'],v.cpu().tolist())),grad_norm=float(norm),seconds=time.time()-start,time=time.time(),rank=R)
  if step==1:
   change=float((ref.head.weight-initial).abs().max());assert change>0
   heads=[torch.empty_like(ref.head.weight) for _ in range(W)];dist.all_gather(heads,ref.head.weight.detach());assert all(torch.equal(heads[0],h) for h in heads)
   write(P/f'acceptance_rank{R}.json',dict(identity_initialization=True,head_max_change=change,frozen_base_no_grad=True,ddp_equal=True,first_update=row))
  write(P/f'rank{R}_status.json',row)
  if R==0:
   print('TRAIN',json.dumps(row),flush=True)
   with (P/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  if step%500==0:
   states=[None]*W;dist.all_gather_object(states,dict(samples=rng.getstate(),augmentation=aug.getstate(),torch=torch.get_rng_state(),npu=torch.npu.get_rng_state()))
   if R==0:
    dst=P/f'checkpoint_{step:06d}.pt';tmp=dst.with_suffix('.tmp');torch.save(dict(step=step,refiner=ref.state_dict(),optimizer=opt.state_dict(),rng=states,source=str(P/'frozen_joint7000.pt')),tmp);tmp.replace(dst)
   dist.barrier();evaluate(step)
 if R==0:write(P/'completed.json',dict(step=step,time=time.time()))
except BaseException:
 write(P/f'rank{R}_error.json',dict(step=step,traceback=traceback.format_exc()));raise
finally:
 if dist.is_initialized():dist.destroy_process_group()
