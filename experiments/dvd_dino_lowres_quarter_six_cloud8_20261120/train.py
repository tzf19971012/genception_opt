import os,json,time,random,hashlib,traceback,signal,shutil
from pathlib import Path
from datetime import timedelta
import numpy as np
import torch,torch_npu
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from training_data import load
from resolution import quarter_rgb
from model import LowResolutionDVD,SOURCE
P=Path(__file__).resolve().parent;OUT=P/'training';OUT.mkdir(exist_ok=True)
RANK=int(os.environ['RANK']);WORLD=int(os.environ['WORLD_SIZE']);LOCAL=int(os.environ['LOCAL_RANK']);DEVICE=torch.device('npu',LOCAL)
assert WORLD==8
def atomic(path,value):
 path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)
def state(**kw):
 r=dict(rank=RANK,world=WORLD,pid=os.getpid(),**kw);atomic(OUT/f'rank_{RANK}_status.json',r)
 if RANK==0:atomic(OUT/'status.json',r)
stop=False
def halt(*args):
 global stop
 stop=True
signal.signal(signal.SIGTERM,halt)

def low_sample(record,rng):
 d=load(record,rng,384,672);rgb=quarter_rgb(d['rgb'][None])[0];size=rgb.shape[-2:]
 gt=F.interpolate(d['depth'][None],size=size,mode='nearest')[0,0];valid=F.interpolate(d['valid'][None].float(),size=size,mode='nearest')[0,0].bool()
 valid=valid&torch.isfinite(gt)&(gt>.001);assert valid.sum()>3
 inv=1/gt[valid];lo,hi=np.quantile(inv.numpy(),[.02,.98]);q=((1/gt.clamp_min(.0001)-float(lo))/max(float(hi-lo),1e-5)).clamp(0,1);q[~valid]=0
 return rgb,q*2-1,d['info']

step=0
try:
 import cv2
 cv2.setNumThreads(1);torch.set_num_threads(4);torch.npu.set_device(DEVICE);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
 dist.init_process_group('hccl',timeout=timedelta(minutes=60))
 from torch_npu.contrib import transfer_to_npu
 from examples.wanvideo.model_training.training_loss import GradientLoss3DSeparate
 torch.manual_seed(42);np.random.seed(42);random.seed(42)
 assert not (OUT/'resolved_config.json').exists(),'existing run: use separate explicit recovery entry'
 rows=[json.loads(l) for l in (P/'training_manifest.jsonl').read_text().splitlines()];groups={}
 for r in rows:groups.setdefault(r['domain'],[]).append(r)
 domains=sorted(groups);assert len(domains)==6
 config=dict(source_checkpoint=str(SOURCE),source_step=2500,optimizer_initialization='fresh AdamW for low-resolution adaptation',steps=30000,lr=1e-5,world_size=WORLD,microbatch=2,accumulation=1,global_batch=16,train_rgb_hw=[96,176],train_depth_gt_hw=[96,176],latent_hw=[12,22],domains={k:len(v) for k,v in groups.items()},trainable='original rank512 LoRA and learned DINO injection adapters; source unmerged',frozen='Wan VAE, DINOv2-large backbone, base DiT weights',loss='original DVD latent MSE +0.5*(latent horizontal+vertical gradient L1); T1 temporal term0; inverse-depth valid p2/98 normalization',augmentation='none; isolate low-resolution adaptation',single_image=True,normalization='per-image valid low-GT p2/98 inverse depth; invalid0 in [0,1] before VAE',full_evaluation_every=500,evaluation='KITTI652 NYUv2654 DIODE771; native RGB pad64 area quarter; compare decoded low depth directly to nearest-resized low GT; inverse-affine; report-only',seed=42,manifest_sha256=hashlib.sha256((P/'training_manifest.jsonl').read_bytes()).hexdigest())
 if RANK==0:atomic(OUT/'resolved_config.json',config)
 state(status='loading',optimizer_step=0)
 model=LowResolutionDVD(DEVICE);model.train();params=[p for p in model.parameters() if p.requires_grad]
 assert params and all(not p.requires_grad for p in model.dino.parameters()) and all(not p.requires_grad for p in model.model.pipe.vae.parameters())
 wrapped=DDP(model,device_ids=[LOCAL],broadcast_buffers=False,bucket_cap_mb=25,gradient_as_bucket_view=True)
 from evaluation import evaluate
 state(status='evaluating_initial_low_baseline',optimizer_step=0)
 evaluate(model,OUT/'evaluations/step_00000000',0,RANK,WORLD)
 dist.barrier();model.train()
 opt=torch.optim.AdamW(params,lr=1e-5,foreach=False);gradient=GradientLoss3DSeparate();rng=random.Random(43+RANK*10007);initial={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad and 'dino_adapters' in n and n.endswith('3.weight')}
 assert len(initial)==3
 def save():
  payload=dict(samples=rng.getstate(),torch=torch.get_rng_state(),npu=torch.npu.get_rng_state(),random=random.getstate(),numpy=np.random.get_state());allrng=[None]*WORLD;dist.all_gather_object(allrng,payload)
  if RANK==0:
   if shutil.disk_usage(OUT).free<64*1024**3:raise OSError('checkpoint requires64GiB free')
   d=OUT/f'checkpoint-step-{step:06d}';d.mkdir(exist_ok=True)
   torch.save(dict(step=step,optimizer_step=step,trainable=model.trainable_state(),optimizer=opt.state_dict(),rng=allrng,config=config),d/'trainer.tmp');(d/'trainer.tmp').replace(d/'trainer.pt')
   atomic(d/'ready.json',dict(step=step,world_size=WORLD,optimizer_included=True,rng_ranks=WORLD,trainable_only=True));atomic(OUT/'latest.json',dict(step=step,checkpoint=str(d/'trainer.pt')))
  dist.barrier()
 while step<config['steps']:
  start=time.time();opt.zero_grad(set_to_none=True);batch=[]
  for j in range(2):
   domain=domains[(step*16+RANK*2+j)%6];batch.append(low_sample(rng.choice(groups[domain]),rng))
  rgb=torch.stack([x[0] for x in batch]).to(DEVICE);target=torch.stack([x[1] for x in batch]).to(DEVICE);gt=model.encode_target(target);pred=wrapped(rgb)
  assert rgb.shape==(2,3,96,176) and pred.shape==gt.shape==(2,16,1,12,22)
  mse=F.mse_loss(pred.float(),gt.float());parts=gradient(pred.float(),gt.float());gl=sum(parts);loss=mse+.5*gl
  if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
  loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.,foreach=False)
  if not torch.isfinite(norm):raise FloatingPointError('nonfinite gradients')
  opt.step();step+=1;torch.npu.synchronize()
  if any(p.grad is not None or p.requires_grad for p in model.dino.parameters()) or any(p.grad is not None or p.requires_grad for p in model.model.pipe.vae.parameters()):raise AssertionError('frozen backbone violated')
  values=torch.stack([loss.detach(),mse.detach(),gl.detach()]);dist.all_reduce(values);values/=WORLD
  result=dict(optimizer_step=step,losses=dict(zip(['total','latent_mse','latent_gradient'],values.cpu().tolist())),grad_norm=float(norm),seconds=time.time()-start,peak_allocated_gb=torch.npu.max_memory_allocated()/1024**3)
  if step<=3:
   signature=torch.cat([p.detach().reshape(-1)[:16].float() for p in params]);copies=[torch.empty_like(signature) for _ in range(WORLD)];dist.all_gather(copies,signature);difference=max(float((x-copies[0]).abs().max()) for x in copies);assert difference==0
   delta=max(float((dict(model.named_parameters())[n].detach()-v).abs().max()) for n,v in initial.items());assert delta>0
   if RANK==0:atomic(OUT/'acceptance.json',dict(passed=True,optimizer_step=step,world_size=WORLD,global_batch=16,source_step=2500,rgb_shape=list(rgb.shape),target_latent_shape=list(gt.shape),finite_loss=True,finite_gradients=True,adapter_weight_delta=delta,parameter_sample_max_difference=difference,vae_frozen=True,dino_backbone_frozen=True,trainable_parameter_count=sum(p.numel() for p in params)))
  state(status='training',samples=[x[2] for x in batch],**result)
  if RANK==0:
   with (OUT/'train.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
   print(json.dumps(result),flush=True)
  flag=torch.tensor(int(stop or (OUT/'STOP').exists()),device=DEVICE);dist.all_reduce(flag,op=dist.ReduceOp.MAX)
  stopping=bool(flag.item())
  if step==3 or step%500==0 or stopping:save()
  if stopping:state(status='paused',optimizer_step=step);break
  if step%500==0:
   opt.zero_grad(set_to_none=True);torch.npu.empty_cache();state(status='evaluating',optimizer_step=step)
   evaluate(model,OUT/'evaluations'/f'step_{step:08d}',step,RANK,WORLD);dist.barrier()
   if RANK==0:
    folders=sorted(OUT.glob('checkpoint-step-*'))
    for old in folders[:-2]:
     if (old/'ready.json').exists():
      try:shutil.rmtree(old)
      except OSError as e:
       if e.errno not in (2,16,39):raise
       print('CHECKPOINT_CLEANUP_DEFERRED',str(old),flush=True)
 if not stopping:state(status='complete',optimizer_step=step)
except Exception as e:
 state(status='failed',optimizer_step=step,error=repr(e));raise
finally:
 if dist.is_initialized():dist.destroy_process_group()
