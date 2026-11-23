import os,sys,json,time,random,traceback,signal,hashlib,shutil
from pathlib import Path
P=Path(__file__).parent;ROOT=Path('/mnt/sfs_turbo/DVD');sys.path.insert(0,str(ROOT))
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--arm',choices=['dino'],default='dino');ap.add_argument('--representation',choices=['inverse','log'],required=True);cli=ap.parse_args()
import torch,torch_npu
import torch.distributed as dist
from datetime import timedelta
from types import SimpleNamespace
RANK=int(os.environ.get('RANK','0'));WORLD=int(os.environ.get('WORLD_SIZE','1'));LOCAL=int(os.environ.get('LOCAL_RANK','0'));DEVICE=f'npu:{LOCAL}'
torch.npu.set_device(DEVICE)
dist.init_process_group('hccl',timeout=timedelta(minutes=45))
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
OUT=Path(os.environ.get('DVD_OUTPUT_DIR',str(P/'training')));OUT.mkdir(parents=True,exist_ok=True);stop=False
IS_PROBE=bool(int(os.environ.get('DVD_PROBE_UPDATES','0')))
H,W,T,ACC,MAX=384,672,9,int(os.environ.get("DVD_ACCUMULATION","1")),2500
MICRO=int(os.environ.get('DVD_MICRO_BATCH','4'));assert MICRO>=2 and MICRO%2==0

def _atomic(path,d):
 path=Path(path);q=path.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(path)
def atomic(path,d):
 if RANK==0:_atomic(path,d)
def status(**d):
 d.setdefault('run_id',os.environ.get('DVD_RUN_ID','legacy'))
 d=dict(pid=os.getpid(),arm=cli.arm,rank=RANK,world_size=WORLD,microbatch_clips=MICRO,effective_clips=MICRO*WORLD*ACC,**d);_atomic(OUT/f'rank_status_{RANK}.json',d)
 if RANK==0:_atomic(OUT/'status.json',d)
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
 return rgb.to(DEVICE),torch.from_numpy(target.copy())[None,:,None].repeat(1,1,3,1,1).to(DEVICE,torch.bfloat16),d,m,dict(video=item['id'],scene=item['scene'],start=start,frames=T)

_load_vkitti_clip=load_clip
from tartanair_loader import load_tartanair_clip
from representation import encode_depth, align_prediction
from re10k_loader import load_re10k_clip
def load_clip(item,start=None):
 if item.get("domain")=="tartanair":return load_tartanair_clip(item,start,H,W,T,DEVICE)
 result=_load_vkitti_clip(item,start);return (*result[:4],dict(**result[4],domain="vkitti"))

_raw_clip=load_clip
def represented(result):
 rgb,_,d,m,info=result
 q=encode_depth(d,m,cli.representation)
 target=torch.from_numpy(q.copy())[None,:,None].repeat(1,1,3,1,1).to(DEVICE,torch.bfloat16)
 return rgb,target,d,m,info
def load_clip(item,start=None):return represented(_raw_clip(item,start))

try:
 torch.manual_seed(42);random.seed(42);np.random.seed(42);torch.set_num_threads(4);cv2.setNumThreads(1);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False;torch.npu.set_per_process_memory_fraction(.85)
 data=json.loads((P/"vkitti_videos.json").read_text());train=[d for d in data if d['split']=='train'];val_all=[d for d in data if d['split']=='val'];val=json.loads((OUT/"validation_manifest.json").read_text());assert {d['scene'] for d in train}=={'Scene01','Scene02','Scene06'} and {d['scene'] for d in val}=={'Scene18'}
 protocol=dict(arm=cli.arm,initialization='DVD v1.1 published weights; optimizer freshly initialized',checkpoint=str(ROOT/'ckpt/dvd_1.1.safetensors'),training_domain='VKITTI available-data phase only, not full three-dataset mixture',training_videos=len(train),train_scenes=['Scene01','Scene02','Scene06'],validation_scene='Scene18',test_scene='Scene20 not used for training or selection',held_out='DIODE test only; not selection',frames=T,resolution=[H,W],microbatch_clips=MICRO,world_size=WORLD,accumulation=ACC,effective_batch_clips=ACC*MICRO*WORLD,lr=1e-5,steps=MAX,validation_every=250,checkpoint_every=100,seed=42,loss='DVD latent x-MSE + .5 temporal/spatial latent L1 gradient losses; valid-depth2/98percentile disparity normalization shared per clip; invalid target pixels filled0 before frozen VAE',dino='facebook/dinov2-large frozen last patch layer, no CLS, replicate-pad14, spatially resize to DiT patch grid',temporal_alignment='first RGB frame for latent0; mean corresponding four-frame DINO groups for subsequent temporal latents; approximate receptive-field support',injection_blocks=[9,19,29],adapter='LayerNorm1024 Linear1024to128 GELU zeroLinear128to1536 residual',lora_rank=512,vae_frozen=True)
 tartan=json.loads((P/"tartanair_manifest.json").read_text());assert tartan and MICRO>=2
 from hypersim_loader import load_hypersim_image as _raw_hypersim
 def load_hypersim_image(*args):return represented(_raw_hypersim(*args))
 hypersim=json.loads((P/"hypersim_manifest.json").read_text());assert hypersim

 re10k=json.loads((P/'re10k_manifest.json').read_text())
 protocol.update(experiment_id='dvd11_dino_representation_20261118',representation=cli.representation,initialization='public DVD1.1 inverse-pretrained model; zero-init DINO adapters; fresh AdamW',training_domain='VKITTI + TartanAir + Hypersim + RE10K',sampling='four-update cycle: mixedVKITTI/TartanAir twice, Hypersim once, RE10K once; equal domain sample counts',normalization='valid p2/p98 shared per clip; floor span1e-5; inverse=1/max(depth,1e-4) or log=log1p(depth)',steps=MAX,validation_every=None,checkpoint_every=500,global_batch=MICRO*WORLD*ACC,loss='latent x-MSE +0.5 spatial/temporal latent L1; no extra pixel loss',evaluation='representation-aware two-parameter GT fit followed by common metric-depth errors; separately labelled inverse/log alignment',data_scope='audited available four-domain manifests, not full public datasets')
 atomic(OUT/'protocol.json',protocol);atomic(OUT/'validation_manifest.json',val);status(status='loading')
 native=ModelConfig.download_if_necessary
 def local(self,*a,**kw):
  if self.path is None and self.origin_file_pattern=='google/*':self.path=str(ROOT);return
  return native(self,*a,**kw)
 ModelConfig.download_if_necessary=local
 args=OmegaConf.load(ROOT/'ckpt/model_config.yaml');args.train_all=False;base=Path('/mnt/sfs_turbo/t00845730/wan21/Wan-AI/Wan2.1-T2V-1.3B')
 model=WanTrainingModule(args=args,accelerator=SimpleNamespace(print=(print if RANK==0 else lambda *a,**kw:None),device=torch.device(DEVICE)),model_paths=json.dumps([str(base/'diffusion_pytorch_model.safetensors'),str(base/'Wan2.1_VAE.pth')]),trainable_models=None,lora_rank=args.lora_rank,lora_base_model='dit',use_gradient_checkpointing=True)
 sd=load_file(ROOT/'ckpt/dvd_1.1.safetensors');sd={k.removeprefix('pipe.dit.'):v for k,v in sd.items() if k.startswith('pipe.dit.')};matched=str(model.pipe.dit.load_state_dict(sd,strict=True));del sd;model.to(DEVICE);model.eval();model.set_training_param()
 dino=None;adapters=None;ctx=None
 if cli.arm=='dino':
  dino=Dinov2Model.from_pretrained(P/'dino_weights',local_files_only=True).to(DEVICE,dtype=torch.bfloat16).eval().requires_grad_(False)
  adapters=nn.ModuleList([nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU(),nn.Linear(128,1536)) for _ in range(3)]).to(DEVICE,dtype=torch.bfloat16)
  for module in adapters:nn.init.zeros_(module[-1].weight);nn.init.zeros_(module[-1].bias)
  model.pipe.dit.add_module('dino_adapters',adapters)
  for param in adapters.parameters():param.requires_grad_(True)
  for i,block in enumerate([9,19,29]):
   def hook(module,inputs,output,index=i):
    return output if ctx is None else output+adapters[index](ctx)
   model.pipe.dit.blocks[block].register_forward_hook(hook)
 params=[p for p in model.parameters() if p.requires_grad];names={n for n,p in model.named_parameters() if p.requires_grad};assert cli.arm=='dino' and dino is not None;assert names and all('lora_' in n or 'dino_adapters' in n for n in names);assert not any(p.requires_grad for p in model.pipe.vae.parameters());opt=torch.optim.AdamW(params,lr=1e-5);gradloss=GradientLoss3DSeparate()
 def set_context(rgb,z):
  global ctx
  if dino is None:return
  b,t,c,h,w=rgb.shape;flat=rgb.reshape(b*t,c,h,w);ph,pw=(-h)%14,(-w)%14;means=torch.tensor([.485,.456,.406],device=DEVICE).view(1,3,1,1);stds=torch.tensor([.229,.224,.225],device=DEVICE).view(1,3,1,1);fs=[]
  with torch.no_grad():
   for j in range(len(flat)):
    x=F.pad(flat[j:j+1],(0,pw,0,ph),mode='replicate');f=dino(((x-means)/stds).to(torch.bfloat16)).last_hidden_state[:,1:];f=f.reshape(1,(h+ph)//14,(w+pw)//14,1024).permute(0,3,1,2);fs.append(F.interpolate(f.float(),size=(z.shape[-2]//2,z.shape[-1]//2),mode='bilinear',align_corners=False).to(torch.bfloat16))
   f=torch.cat(fs).reshape(b,t,1024,z.shape[-2]//2,z.shape[-1]//2);pooled=torch.stack([f[:,0]]+[f[:,j:j+4].mean(1) for j in range(1,t,4)],dim=1);assert pooled.shape[1]==z.shape[2];ctx=pooled.permute(0,1,3,4,2).reshape(b,-1,1024).detach()
 def encode(rgb,target):
  with torch.no_grad():
   z=model.pipe.vae.encode((rgb.permute(0,2,1,3,4)*2-1).to(torch.bfloat16),device=DEVICE);gt=model.pipe.vae.encode((target.permute(0,2,1,3,4)*2-1),device=DEVICE)
  set_context(rgb,z);return z,gt
 def predict(z):return model.pipe.model_fn(dit=model.pipe.dit,latents=z,context=torch.zeros((z.shape[0],512,4096),device=DEVICE,dtype=torch.bfloat16),timestep=torch.full((1,),500,device=DEVICE,dtype=torch.bfloat16),use_gradient_checkpointing=True)
 step=0;best=float('inf');last=OUT/'last.pt'
 if last.exists():
  st=torch.load(str(last),map_location='cpu',weights_only=False)
  assert st['protocol']['arm']=='dino' and st['protocol']['experiment_id']==protocol['experiment_id'] and st['protocol']['representation']==cli.representation
  missing,unexpected=model.load_state_dict(st['trainable'],strict=False)
  assert not unexpected and all(n not in missing for n in names)
  opt.load_state_dict(st['optimizer']);step=st['step'];best=st['best']
  rngfile=OUT/f'rng_step{step}_rank{RANK}.pt'
  assert rngfile.exists()
  rng=torch.load(str(rngfile),weights_only=False,map_location='cpu')
  random.setstate(rng['random']);torch.set_rng_state(rng['torch_rng']);torch.npu.set_rng_state(rng['npu_rng'])
  resumed=True
 else:
  random.seed(42+RANK*1009);torch.manual_seed(42+RANK*1009)
  resumed=False
 atomic(OUT/'initialization.json',dict(initialization='published DVD1.1 weights + zero-init DINO adapters, new AdamW at experiment step0',own_checkpoint_resumed=resumed,step=step,world_size=WORLD,global_batch=MICRO*WORLD*ACC))
 if IS_PROBE:MAX=step+int(os.environ['DVD_PROBE_UPDATES'])
 def save_checkpoint(path,full=True):
  global last_checkpoint_at
  if IS_PROBE:return
  if full:
   rng=dict(random=random.getstate(),sampler=sampler_rng.getstate(),torch_rng=torch.get_rng_state(),npu_rng=torch.npu.get_rng_state());rp=OUT/f'rng_step{step}_rank{RANK}.pt';rt=rp.with_suffix('.tmp');torch.save(rng,rt);rt.replace(rp)
  dist.barrier()
  if RANK==0:
   state=dict(step=step,best=best,protocol=protocol,world_size=WORLD,trainable={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad})
   if full:state.update(optimizer=opt.state_dict())
   tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)
  dist.barrier()
  if full:last_checkpoint_at=time.monotonic()
 def synchronize_gradients():
  assert all(p.grad is not None for p in params),'Missing gradient on trainable parameter'
  for dtype in [torch.float32,torch.bfloat16,torch.float16]:
   chunk=[];size=0
   def flush(chunk):
    if not chunk:return
    flat=torch.cat([p.grad.reshape(-1) for p in chunk]);dist.all_reduce(flat);flat.div_(WORLD);offset=0
    for p in chunk:p.grad.copy_(flat[offset:offset+p.numel()].view_as(p));offset+=p.numel()
   for p in params:
    if p.grad.dtype!=dtype:continue
    chunk.append(p);size+=p.numel()*p.element_size()
    if size>=64*1024*1024:flush(chunk);chunk=[];size=0
   flush(chunk)
 @torch.no_grad()
 def full_evaluate(limit=0):
  from PIL import Image
  registry=json.loads(Path('/mnt/sfs_turbo/t00845730/data/dvd_eval_full_20261115/registry.json').read_text());report={}
  for dataset,spec in registry.items():
   root=Path(spec['root']);index=root/'.index.txt';ids=index.read_text().splitlines()
   assert len(ids)==spec['count'] and hashlib.sha256(index.read_bytes()).hexdigest()==spec['index_sha256']
   if limit:ids=ids[:limit]
   rows=[];eh,ew=spec['input_size'];maximum=spec['max_depth']
   for i in range(RANK,len(ids),WORLD):
    src=root/ids[i]
    with Image.open(src/'image.jpg') as im:imrgb=np.array(im.convert('RGB'))
    with Image.open(src/'depth.png') as im:
     raw=np.array(im);w=(raw.astype(np.float32)-1)/65533;depth=float(im.info['near'])**(1-w)*float(im.info['far'])**w*float(im.info.get('unit',1))
    valid=(raw>0)&(raw<65535)&np.isfinite(depth)&(depth>.001)&(depth<maximum)
    inp=F.interpolate(torch.from_numpy(imrgb.copy()).permute(2,0,1)[None].float()/255,size=(eh,ew),mode='bilinear',align_corners=False).to(DEVICE)[:,None]
    z=model.pipe.vae.encode((inp.permute(0,2,1,3,4)*2-1).to(torch.bfloat16),device=DEVICE);set_context(inp,z);pred=predict(z);decoded=model.pipe.vae.decode(pred,device=DEVICE)
    score=((decoded.float().clamp(-1,1)+1)*.5).mean(1)[:,0:1];score=F.interpolate(score,size=depth.shape,mode='bilinear',align_corners=False)[0,0].cpu().numpy()
    estimate,scale,shift=align_prediction(score,depth,valid,cli.representation,maximum)
    rows.append(dict(index=i,sample=ids[i],absrel=float(np.mean(abs(estimate[valid]-depth[valid])/depth[valid])),delta1=float(np.mean(np.maximum(estimate[valid]/depth[valid],depth[valid]/estimate[valid])<1.25)),rmse=float(np.sqrt(np.mean((estimate[valid]-depth[valid])**2)))))
    del inp,z,pred,decoded,score
   collected=[None]*WORLD;dist.all_gather_object(collected,rows);rows=sorted([x for group in collected for x in group],key=lambda r:r['index']);assert len(rows)==len(ids)
   summary={k:float(np.mean([r[k] for r in rows])) for k in ['absrel','delta1','rmse']};summary.update(count=len(rows),full=not bool(limit),representation=cli.representation,alignment='affine in inverse depth' if cli.representation=='inverse' else 'affine in log1p depth',test_only=True);report[dataset]=summary
   if RANK==0:
    dest=OUT/('evaluation_smoke' if limit else 'full_evaluation')/str(step)/dataset;dest.mkdir(parents=True,exist_ok=True);atomic(dest/'summary.json',summary);atomic(dest/'results.json',rows)
   dist.barrier()
  return report
 sampler_rng=random.Random(42+RANK*1009)
 if resumed:
  sampler_rng.setstate(rng.get('sampler',rng['random']))
 started=time.time();base_step=step;last_checkpoint_at=time.monotonic();previous_frame_count=None
 while step<MAX:
  model.pipe.vae.clear_cache() if hasattr(model.pipe.vae,'clear_cache') else None
  torch.npu.empty_cache()
  opt.zero_grad(set_to_none=True);losses=[];samples=[]
  for micro in range(ACC):
   model_rng=random.getstate();random.setstate(sampler_rng.getstate())
   loaded=([load_hypersim_image(random.choice(hypersim),H,W,DEVICE) for _ in range(MICRO)] if step%4==2 else ([represented(load_re10k_clip(random.choice(re10k),None,H,W,T,DEVICE)) for _ in range(MICRO)] if step%4==3 else [load_clip(random.choice(train if sample_index<MICRO//2 else tartan)) for sample_index in range(MICRO)]))
   sampler_rng.setstate(random.getstate());random.setstate(model_rng)
   rgb=torch.cat([x[0] for x in loaded]);target=torch.cat([x[1] for x in loaded]);sample=[x[4] for x in loaded];del loaded
   if previous_frame_count!=rgb.shape[1]:torch.npu.empty_cache()
   previous_frame_count=rgb.shape[1];z,gt=encode(rgb,target);pred=predict(z);mse=F.mse_loss(pred.float(),gt.float());gl=gradloss(pred.float(),gt.float());loss=mse+.5*sum(gl);assert torch.isfinite(loss);(loss/ACC).backward();losses.append(float(loss.detach().cpu()));samples.append(sample);del rgb,target,z,gt,pred,mse,gl,loss
  assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None);synchronize_gradients();norm=torch.nn.utils.clip_grad_norm_(params,1);opt.step();step+=1
  if step-base_step<=3:
   checks=torch.stack([p.detach().float().mean() for p in params]);allchecks=[torch.empty_like(checks) for _ in range(WORLD)];dist.all_gather(allchecks,checks);assert all(torch.equal(allchecks[0],x) for x in allchecks[1:]),'Ranks diverged';atomic(OUT/'rank_sync_verified.json',dict(step=step,world_size=WORLD,checks='all trainable tensor means equal across ranks after optimizer update'))
  stop=stop or (OUT/'STOP').exists()
  flag=torch.tensor(int(stop),device=DEVICE);dist.all_reduce(flag,op=dist.ReduceOp.MAX);stop=bool(flag.item());global_loss=torch.tensor(float(np.mean(losses)),device=DEVICE);dist.all_reduce(global_loss);global_loss=float(global_loss.cpu())/WORLD
  status(status='training',step=step,loss=global_loss,grad_norm=float(norm.cpu()),seconds=time.time()-started,session_steps=step-base_step,peak_allocated_gib=torch.npu.max_memory_allocated()/2**30,peak_reserved_gib=torch.npu.max_memory_reserved()/2**30)
  if step-base_step<=3 or step%10==0:
   row=dict(status='training',step=step,loss=global_loss,grad_norm=float(norm.cpu()),seconds=time.time()-started,session_steps=step-base_step,peak_allocated_gib=torch.npu.max_memory_allocated()/2**30,peak_reserved_gib=torch.npu.max_memory_reserved()/2**30,samples=samples);status(**row)
   with (OUT/f'train_rank{RANK}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   print(json.dumps(row),flush=True)
  if step-base_step<=3:
   validation_sync=torch.tensor(1.25 if RANK==0 else 0.,device=DEVICE);dist.all_reduce(validation_sync,op=dist.ReduceOp.SUM);assert float(validation_sync.cpu())==1.25
   atomic(OUT/'validation_sync_acceptance.json',dict(step=step,world_size=WORLD,value=1.25,passed=True,operation='rank0 score plus zero peer scores summed with HCCL all_reduce'))
   assert dino is None or all(p.grad is None for p in dino.parameters());atomic(OUT/'acceptance.json',dict(passed=True,optimizer_step=step,loss=global_loss,frozen_dino=True,vae_frozen=not any(p.requires_grad for p in model.pipe.vae.parameters()),finite_gradients=True,source='real chronological9frame VKITTI clips'))
  checkpoint_due=torch.tensor(int(time.monotonic()-last_checkpoint_at>=900),device=DEVICE);dist.all_reduce(checkpoint_due,op=dist.ReduceOp.MAX)
  if step-base_step in [3,20] or step%500==0 or bool(checkpoint_due.item()) or stop:save_checkpoint(last)
  if stop:status(status='paused',step=step);sys.exit(0)
  if not IS_PROBE and step%500==0:
   if RANK==0:
    folder=OUT/('checkpoint-step-'+str(step));folder.mkdir(exist_ok=True)
    if not (folder/'trainer.pt').exists():os.link(last,folder/'trainer.pt')
    for rank in range(WORLD):shutil.copy2(OUT/f'rng_step{step}_rank{rank}.pt',folder/f'rng_step{step}_rank{rank}.pt')
    atomic(folder/'protocol.json',protocol)
    atomic(folder/'ready.json',dict(step=step,checkpoint=str(folder/'trainer.pt'),world_size=WORLD,optimizer_included=True,rank_rng_states_included=True,checkpoint_scope='full trainable LoRA+adapter,optimizer,rank RNG; frozen weights referenced in protocol',evaluation='KITTI652 NYUv2654 DIODE771 full report-only; no checkpoint selection'))
   dist.barrier()
   if RANK==0:
    for old in sorted(OUT.glob('checkpoint-step-*'),key=lambda q:int(q.name.rsplit('-',1)[-1]))[:-2]:
     if (old/'ready.json').exists():shutil.rmtree(old)
  if not IS_PROBE and step==1:full_evaluate(limit=16)
  if not IS_PROBE and step%500==0:full_evaluate()
 if IS_PROBE:_atomic(OUT/f'probe_peak_rank{RANK}.json',dict(peak_allocated_gib=torch.npu.max_memory_allocated()/2**30,peak_reserved_gib=torch.npu.max_memory_reserved()/2**30,total_gib=torch.npu.get_device_properties(LOCAL).total_memory/2**30))
 status(status='complete',step=step,best_validation_absrel=best);dist.destroy_process_group()
except Exception:
 status(status='failed',error=traceback.format_exc());raise
