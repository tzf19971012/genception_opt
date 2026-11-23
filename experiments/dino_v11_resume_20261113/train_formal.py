import os,sys,json,time,random,traceback,signal,hashlib
from pathlib import Path
P=Path(__file__).parent;ROOT=Path('/mnt/sfs_turbo/DVD');sys.path.insert(0,str(ROOT))
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['dino','baseline'],default='dino');cli=ap.parse_args()
import torch,torch_npu
from torch_npu.contrib import transfer_to_npu
import torch.nn.functional as F
from torch import nn
import numpy as np,cv2
from transformers import Dinov2Model
from accelerate import Accelerator
from omegaconf import OmegaConf
from safetensors.torch import load_file
from diffsynth.pipelines.wan_video_new_determine import ModelConfig
from examples.wanvideo.model_training.WanTrainingModule import WanTrainingModule
from examples.wanvideo.model_training.training_loss import GradientLoss3DSeparate
OUT=P/('formal_vkitti_'+cli.arm);OUT.mkdir(exist_ok=True);stop=False
H,W,T,ACC,MAX=384,672,9,4,10000

def atomic(path,d):
 path=Path(path);q=path.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(path)
def status(**d):atomic(OUT/'status.json',dict(pid=os.getpid(),arm=cli.arm,**d))
def halt(*a):
 global stop
 stop=True
signal.signal(signal.SIGTERM,halt)

def load_clip(item,start=None):
 depth=np.load(item['depth'],mmap_mode='r');mask=np.load(item['mask'],mmap_mode='r');n=len(depth);start=random.randint(0,n-T) if start is None else start;assert 0<=start<=n-T
 cap=cv2.VideoCapture(item['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,start);rgbs=[];ds=[];ms=[]
 for i in range(T):
  ok,bgr=cap.read();assert ok,(item['id'],start,i)
  rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2];d=np.array(depth[start+i,:h,:w],copy=True);m=np.array(mask[start+i,:h,:w],copy=True)&np.isfinite(d)&(d>0)
  scale=max(H/h,W/w);rh,rw=round(h*scale),round(w*scale);top,left=(rh-H)//2,(rw-W)//2
  rgbs.append(cv2.resize(rgb,(rw,rh))[top:top+H,left:left+W]);ds.append(cv2.resize(d,(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+H,left:left+W]);ms.append(cv2.resize(m.astype('uint8'),(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+H,left:left+W].astype(bool))
 cap.release();rgb=torch.from_numpy(np.stack(rgbs)).permute(0,3,1,2).float()[None]/255;d=np.stack(ds);m=np.stack(ms);inv=np.where(m,1/np.maximum(d,1e-4),0);lo,hi=np.quantile(inv[m],[.02,.98]);target=np.clip((inv-lo)/max(hi-lo,1e-5),0,1);target[~m]=0
 return rgb.to('npu:0'),torch.from_numpy(target.copy())[None,:,None].repeat(1,1,3,1,1).to('npu:0',torch.bfloat16),d,m,dict(video=item['id'],scene=item['scene'],start=start,frames=T)

try:
 torch.manual_seed(42);random.seed(42);np.random.seed(42);torch.set_num_threads(4);cv2.setNumThreads(1);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False;torch.npu.set_per_process_memory_fraction(.52)
 data=json.loads(Path('/mnt/sfs_turbo/t00845730/rgbd_video_gen_gae/reports/decoder_re10k_vkitti_nocamera_20261113/vkitti_videos.json').read_text());train=[d for d in data if d['split']=='train'];val_all=[d for d in data if d['split']=='val'];val=[val_all[i] for i in np.linspace(0,len(val_all)-1,8).round().astype(int)];assert {d['scene'] for d in train}=={'Scene01','Scene02','Scene06'} and {d['scene'] for d in val}=={'Scene18'}
 protocol=dict(arm=cli.arm,initialization='DVD v1.1 published weights; optimizer freshly initialized',checkpoint=str(ROOT/'ckpt/dvd_1.1.safetensors'),training_domain='VKITTI available-data phase only, not full three-dataset mixture',training_videos=len(train),train_scenes=['Scene01','Scene02','Scene06'],validation_scene='Scene18',test_scene='Scene20 not used for training or selection',held_out='DIODE test only; not selection',frames=T,resolution=[H,W],microbatch_clips=1,accumulation=ACC,effective_batch_clips=ACC,lr=1e-5,steps=MAX,validation_every=250,checkpoint_every=100,seed=42,loss='DVD latent x-MSE + .5 temporal/spatial latent L1 gradient losses; valid-depth2/98percentile disparity normalization shared per clip; invalid target pixels filled0 before frozen VAE',dino='facebook/dinov2-large frozen last patch layer, no CLS, replicate-pad14, spatially resize to DiT patch grid',temporal_alignment='first RGB frame for latent0; mean corresponding four-frame DINO groups for subsequent temporal latents; approximate receptive-field support',injection_blocks=[9,19,29],adapter='LayerNorm1024 Linear1024to128 GELU zeroLinear128to1536 residual',lora_rank=512,vae_frozen=True)
 atomic(OUT/'protocol.json',protocol);atomic(OUT/'validation_manifest.json',val);status(status='loading')
 native=ModelConfig.download_if_necessary
 def local(self,*a,**kw):
  if self.path is None and self.origin_file_pattern=='google/*':self.path=str(ROOT);return
  return native(self,*a,**kw)
 ModelConfig.download_if_necessary=local
 args=OmegaConf.load(ROOT/'ckpt/model_config.yaml');args.train_all=False;base=Path('/mnt/sfs_turbo/t00845730/wan21/Wan-AI/Wan2.1-T2V-1.3B')
 model=WanTrainingModule(args=args,accelerator=Accelerator(),model_paths=json.dumps([str(base/'diffusion_pytorch_model.safetensors'),str(base/'Wan2.1_VAE.pth')]),trainable_models=None,lora_rank=args.lora_rank,lora_base_model='dit',use_gradient_checkpointing=True)
 sd=load_file(ROOT/'ckpt/dvd_1.1.safetensors');sd={k.removeprefix('pipe.dit.'):v for k,v in sd.items() if k.startswith('pipe.dit.')};matched=str(model.pipe.dit.load_state_dict(sd,strict=True));del sd;model.to('npu:0');model.eval();model.set_training_param()
 dino=None;adapters=None;ctx=None
 if cli.arm=='dino':
  dino=Dinov2Model.from_pretrained(P/'dino_weights',local_files_only=True).to('npu:0',dtype=torch.bfloat16).eval().requires_grad_(False)
  adapters=nn.ModuleList([nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU(),nn.Linear(128,1536)) for _ in range(3)]).to('npu:0',dtype=torch.bfloat16)
  for module in adapters:nn.init.zeros_(module[-1].weight);nn.init.zeros_(module[-1].bias)
  model.pipe.dit.add_module('dino_adapters',adapters)
  for param in adapters.parameters():param.requires_grad_(True)
  for i,block in enumerate([9,19,29]):
   def hook(module,inputs,output,index=i):
    return output if ctx is None else output+adapters[index](ctx)
   model.pipe.dit.blocks[block].register_forward_hook(hook)
 params=[p for p in model.parameters() if p.requires_grad];names={n for n,p in model.named_parameters() if p.requires_grad};assert all('lora_' in n or 'dino_adapters' in n for n in names);opt=torch.optim.AdamW(params,lr=1e-5);gradloss=GradientLoss3DSeparate()
 def set_context(rgb,z):
  global ctx
  if dino is None:return
  b,t,c,h,w=rgb.shape;flat=rgb.reshape(b*t,c,h,w);ph,pw=(-h)%14,(-w)%14;means=torch.tensor([.485,.456,.406],device='npu:0').view(1,3,1,1);stds=torch.tensor([.229,.224,.225],device='npu:0').view(1,3,1,1);fs=[]
  with torch.no_grad():
   for j in range(len(flat)):
    x=F.pad(flat[j:j+1],(0,pw,0,ph),mode='replicate');f=dino(((x-means)/stds).to(torch.bfloat16)).last_hidden_state[:,1:];f=f.reshape(1,(h+ph)//14,(w+pw)//14,1024).permute(0,3,1,2);fs.append(F.interpolate(f.float(),size=(z.shape[-2]//2,z.shape[-1]//2),mode='bilinear',align_corners=False).to(torch.bfloat16))
   f=torch.cat(fs).reshape(b,t,1024,z.shape[-2]//2,z.shape[-1]//2);pooled=torch.stack([f[:,0]]+[f[:,j:j+4].mean(1) for j in range(1,t,4)],dim=1);assert pooled.shape[1]==z.shape[2];ctx=pooled.permute(0,1,3,4,2).reshape(b,-1,1024).detach()
 def encode(rgb,target):
  with torch.no_grad():
   z=model.pipe.vae.encode((rgb.permute(0,2,1,3,4)*2-1).to(torch.bfloat16),device='npu:0');gt=model.pipe.vae.encode((target.permute(0,2,1,3,4)*2-1),device='npu:0')
  set_context(rgb,z);return z,gt
 def predict(z):return model.pipe.model_fn(dit=model.pipe.dit,latents=z,context=torch.zeros((1,512,4096),device='npu:0',dtype=torch.bfloat16),timestep=torch.full((1,),500,device='npu:0',dtype=torch.bfloat16),use_gradient_checkpointing=True)
 step=0;best=float('inf');last=OUT/'last.pt'
 if last.exists():
  st=torch.load(last,map_location='cpu',weights_only=False);missing,unexpected=model.load_state_dict(st['trainable'],strict=False);assert not unexpected and all(n not in missing for n in names);opt.load_state_dict(st['optimizer']);step=st['step'];best=st['best'];random.setstate(st['random']);torch.set_rng_state(st['torch_rng']);torch.npu.set_rng_state(st['npu_rng']);del st
 else:
  rgb,target,_,_,sample=load_clip(train[0],0);z,gt=encode(rgb,target)
  with torch.no_grad():
   augmented=predict(z);held=ctx;ctx=None;reference=predict(z);ctx=held;error=float((augmented-reference).abs().max().cpu());assert error==0
  atomic(OUT/'initialization.json',dict(strict_load=matched,video_frames=T,latent_frames=z.shape[2],spatial_tokens=z.shape[-2]*z.shape[-1]//4,zero_adapter_max_error=error,seed=42,checkpoint='dvd_1.1.safetensors',trainable_parameters=sum(p.numel() for p in params)));del rgb,target,z,gt,augmented,reference
 def save_checkpoint(path,full=True):
  state=dict(step=step,best=best,protocol=protocol,trainable={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad})
  if full:state.update(optimizer=opt.state_dict(),random=random.getstate(),torch_rng=torch.get_rng_state(),npu_rng=torch.npu.get_rng_state())
  tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)
 @torch.no_grad()
 def evaluate():
  model.eval();rows=[]
  for item in val:
   rgb,target,depth,mask,sample=load_clip(item, (77-T)//2);z,gt=encode(rgb,target);pred=predict(z);l=float(F.mse_loss(pred.float(),gt.float()).cpu());decoded=model.pipe.vae.decode(pred,device='npu:0');disp=((decoded.float().clamp(-1,1)+1)/2).mean(1)[0].cpu().numpy();assert disp.shape==depth.shape
   m=mask&np.isfinite(depth)&(depth>1e-4);a=np.column_stack([disp[m],np.ones(m.sum())]);scale,shift=np.linalg.lstsq(a,1/depth[m],rcond=None)[0];d=np.clip(1/np.maximum(disp*scale+shift,.001),.001,80);rows.append(dict(**sample,latent_mse=l,absrel=float(np.mean(np.abs(d[m]-depth[m])/depth[m])),delta1=float(np.mean(np.maximum(d[m]/depth[m],depth[m]/d[m])<1.25))))
  score=float(np.mean([r['absrel'] for r in rows]));atomic(OUT/('validation_step'+str(step)+'.json'),dict(step=step,group_aligned_absrel=score,per_clip=rows));return score
 started=time.time();base_step=step
 while step<MAX:
  opt.zero_grad(set_to_none=True);losses=[];samples=[]
  for micro in range(ACC):
   rgb,target,_,_,sample=load_clip(random.choice(train));z,gt=encode(rgb,target);pred=predict(z);mse=F.mse_loss(pred.float(),gt.float());gl=gradloss(pred.float(),gt.float());loss=mse+.5*sum(gl);assert torch.isfinite(loss);(loss/ACC).backward();losses.append(float(loss.detach().cpu()));samples.append(sample);del rgb,target,z,gt,pred,mse,gl,loss
  assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None);norm=torch.nn.utils.clip_grad_norm_(params,1);opt.step();step+=1
  if step<=3 or step%10==0:
   row=dict(status='training',step=step,loss=float(np.mean(losses)),grad_norm=float(norm.cpu()),seconds=time.time()-started,session_steps=step-base_step,peak_allocated_gib=torch.npu.max_memory_allocated()/2**30,samples=samples);status(**row)
   with (OUT/'train.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   print(json.dumps(row),flush=True)
  if step<=3:
   assert dino is None or all(p.grad is None for p in dino.parameters());atomic(OUT/'acceptance.json',dict(passed=True,optimizer_step=step,loss=float(np.mean(losses)),frozen_dino=True,vae_frozen=not any(p.requires_grad for p in model.pipe.vae.parameters()),finite_gradients=True,source='real chronological9frame VKITTI clips'))
  if step in [3,20] or step%100==0 or stop:save_checkpoint(last)
  if stop:status(status='paused',step=step);sys.exit(0)
  if step%250==0:
   score=evaluate()
   if score<best:best=score;save_checkpoint(OUT/'best.pt',False)
   save_checkpoint(last)
 status(status='complete',step=step,best_validation_absrel=best)
except Exception:
 status(status='failed',error=traceback.format_exc());raise
