from pathlib import Path
from datetime import timedelta
import os,json,time,random,hashlib,statistics,shutil
import numpy as np
import torch,torch_npu
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from dvd_prior import FrozenDVDPrior
from joint_prior import FrozenDVDPrior as JointPrior
from model import DecoderOnly
from training_data import load
from augmentation import augment_sample,AUGMENTATION_CONFIG
from depth_core import depth_loss
P=Path(__file__).resolve().parent;OUT=P/'training';OUT.mkdir(exist_ok=True);RANK=int(os.environ['RANK']);WORLD=int(os.environ['WORLD_SIZE']);LOCAL=int(os.environ['LOCAL_RANK']);DEVICE=torch.device('npu',LOCAL);assert WORLD==4
SOURCE='/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/frozen_prior_step2500.pt'
def atomic(p,r):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2));tmp.replace(p)
def status(**r):
 r=dict(rank=RANK,world_size=WORLD,pid=os.getpid(),**r);atomic(OUT/f'rank_{RANK}_status.json',r)
 if RANK==0:atomic(OUT/'status.json',r)
step=0
try:
 import cv2
 cv2.setNumThreads(1);torch.set_num_threads(4);torch.npu.set_device(DEVICE);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
 dist.init_process_group('hccl',timeout=timedelta(minutes=60))
 from torch_npu.contrib import transfer_to_npu
 assert not (OUT/'config.json').exists(),'run already exists; require explicit recovery'
 random.seed(42);np.random.seed(42);torch.manual_seed(42)
 records=[json.loads(l) for l in (P/'training_manifest.jsonl').read_text().splitlines()];groups={}
 for r in records:groups.setdefault(r['domain'],[]).append(r)
 domains=sorted(groups);assert len(domains)==6
 config=dict(source_checkpoint=SOURCE,source_step=2500,resume_checkpoint=str(P/'resume12000.pt'),resume_step=12000,source_dvd_frozen=False,steps=30000,world_size=4,microbatch=2,accumulation=2,global_batch=16,lr=1e-6,optimizer='fresh AdamW FP32 master, weight_decay0.01',trainable='Wan VAE decoder plus DiT LoRA; initialized from original decoder and DVD+DINO2500; fresh optimizer',frozen='DiT base weights; DINO adapters and backbone; VAE encoder and postquant',loss='pixel only: masked inverse-depth p2/p98 L1+2 multiscale gradient; no latent loss; no training clamp',evaluation_clamp='original per-channel [-1,1] clamp then channelmean; baseline exact original Wan VAE',resolution=[384,672],domains={k:len(v) for k,v in groups.items()},augmentation=AUGMENTATION_CONFIG,manifest_sha256=hashlib.sha256((P/'training_manifest.jsonl').read_bytes()).hexdigest(),evaluation_every=500,checkpoint_retention='latest one full decoder+optimizer+8rank RNG checkpoint',comparison='frozen original2500 DVD+DINO; train only decoder. Earlier pixel runs jointly trained LoRA+DINO adapters+decoder at1e-5, and had3/4 trainingdomains.')
 if RANK==0:atomic(OUT/'config.json',config)
 status(status='loading',optimizer_step=step)
 prior=FrozenDVDPrior(SOURCE,DEVICE);assert prior.source_step==2500
 d=load(groups[domains[0]][0],random.Random(42),384,672);parity_rgb=d['rgb'][None].to(DEVICE)
 with torch.no_grad():parity_latent,_,original_baseline=prior(parity_rgb,decode=True,return_inverse=True)
 model=DecoderOnly(prior).to(DEVICE).train();model.joint_prior=JointPrior(SOURCE,DEVICE);params=[v for v in model.parameters() if v.requires_grad];dit_params=[v for n,v in model.joint_prior.model.pipe.dit.named_parameters() if v.requires_grad];assert dit_params;assert all(p.requires_grad and p.dtype==torch.float32 for p in params)
 wrapped=DDP(model,device_ids=[LOCAL],broadcast_buffers=False,bucket_cap_mb=25,gradient_as_bucket_view=True,find_unused_parameters=True)
 opt=torch.optim.AdamW(params,lr=1e-6,weight_decay=.01,foreach=False);rng=random.Random(43+10007*RANK);aug=random.Random(61+10007*RANK)
 # Numerical acceptance of custom local-cache T1 path against original baseline decoding.
 with torch.no_grad():
  fresh=(model(parity_latent,baseline=True,clamp=True)+1)*.5;difference=float((fresh-original_baseline).abs().max());assert difference<1e-5,difference
 del parity_rgb,parity_latent,original_baseline,fresh
 if RANK==0:atomic(OUT/'baseline_parity.json',dict(passed=True,max_abs_difference=difference,original_forward='FrozenDVDPrior decode',custom_forward='original T1 decoder with local causal cache',same_frozen_latent=True))
 initial=model.decoder.head[-1].weight.detach().clone();dit_initial=[v.detach().clone() for v in dit_params]
 resume=json.loads((P/'resume.json').read_text());st=torch.load(resume['checkpoint'],map_location='cpu',weights_only=False)
 model.decoder.load_state_dict(st['decoder'])
 named=dict(model.joint_prior.model.pipe.dit.named_parameters())
 with torch.no_grad():
  for n,v in st['dit_trainable'].items():named[n].copy_(v)
 opt.load_state_dict(st['optimizer']);step=int(st['optimizer_step'])
 state=st['rng'][RANK];rng.setstate(state['samples']);aug.setstate(state['augmentations']);torch.set_rng_state(state['torch']);torch.npu.set_rng_state(state['npu'])
 assert all(g['lr']==1e-6 for g in opt.param_groups)
 if RANK==0:atomic(OUT/'resume_acceptance.json',dict(source=resume['checkpoint'],step=step,optimizer_restored=True,old_world=4,new_world=4,global_batch=16,accumulation=2,rng='all4 original rank RNG restored; unchanged globalbatch and domain sampling'))
 assert step==12000 and len(st['rng'])==4
 del st
 initial=model.decoder.head[-1].weight.detach().clone();dit_initial=[v.detach().clone() for v in dit_params]
 for step0 in range(step,30000):
  start=time.time();opt.zero_grad(set_to_none=True);loss_values=[]
  for acc in range(2):
   data=[]
   for j in range(2):
    domain=domains[(step0*16+(acc*WORLD+RANK)*2+j)%6];data.append(augment_sample(load(rng.choice(groups[domain]),rng,384,672),aug))
   rgb=torch.stack([x['rgb'] for x in data]).to(DEVICE);gt=torch.stack([x['depth'] for x in data]).to(DEVICE);valid=torch.stack([x['valid'] for x in data]).to(DEVICE)
   with torch.autocast('npu',dtype=torch.bfloat16):pred=wrapped(rgb,rgb_input=True)
   latent_shape=[rgb.shape[0],16,48,84];assert pred.shape==gt.shape==(2,1,384,672)
   losses=depth_loss(pred,gt,valid);(losses['total']/2).backward()
   loss_values.append(torch.stack([losses[k].detach() for k in ['total','l1','gradient']]))
  norm=torch.nn.utils.clip_grad_norm_(params,1.,foreach=False)
  if not torch.isfinite(norm):raise FloatingPointError('nonfinite gradients')
  opt.step();step=step0+1;torch.npu.synchronize();prior.model.pipe.vae.model.clear_cache()
  for frozen in [prior.model.pipe.dit,prior.dino,prior.model.pipe.vae.model.encoder,prior.model.pipe.vae.model.conv1,prior.model.pipe.vae.model.conv2]:
   if any(p.requires_grad or p.grad is not None for p in frozen.parameters()):raise AssertionError('frozen module has gradient')
  values=torch.stack(loss_values).mean(0);dist.all_reduce(values);values/=WORLD
  row=dict(optimizer_step=step,losses=dict(zip(['total','l1','gradient'],values.cpu().tolist())),grad_norm=float(norm),seconds=time.time()-start,peak_allocated_gb=torch.npu.max_memory_allocated()/1024**3)
  if step<=12003:
   signature=torch.cat([p.detach().flatten()[:16] for p in params]);allchecks=[torch.empty_like(signature) for _ in range(WORLD)];dist.all_gather(allchecks,signature);delta=max(float((x-allchecks[0]).abs().max()) for x in allchecks);assert delta==0
   change=float((model.decoder.head[-1].weight-initial).abs().max());assert change>0
   dit_change=max(float((v-init).abs().max()) for v,init in zip(dit_params,dit_initial));assert dit_change>0
   if RANK==0:atomic(OUT/'acceptance.json',dict(passed=True,optimizer_step=step,world_size=4,global_batch=16,lr=1e-6,decoder_trainable_parameters=sum(p.numel() for p in params),tensors_with_gradient=sum(p.grad is not None for p in params),trainable_tensor_count=len(params),parameter_sample_max_difference=delta,decoder_weight_delta=change,dit_lora_weight_delta=dit_change,dvd_dino_encoder_postquant_frozen=True,pixel_loss_only=True,rgb_shape=list(rgb.shape),latent_shape=latent_shape,prediction_shape=list(pred.shape),finite_gradients=True))
  status(status='training',**row)
  if RANK==0:
   with (OUT/'train.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   print(json.dumps(row),flush=True)
  flag=torch.tensor(int((OUT/'STOP').exists()),device=DEVICE);dist.all_reduce(flag,op=dist.ReduceOp.MAX);stopping=bool(flag.item())
  if step==12003 or step%500==0 or stopping:
   payload=dict(samples=rng.getstate(),augmentations=aug.getstate(),torch=torch.get_rng_state(),npu=torch.npu.get_rng_state());rngs=[None]*WORLD;dist.all_gather_object(rngs,payload)
   if RANK==0:
    if shutil.disk_usage(OUT).free<16*1024**3:raise OSError('decoder checkpoint disk guard16GiB')
    q=OUT/f'checkpoint-step-{step:06d}';q.mkdir(exist_ok=True);torch.save(dict(optimizer_step=step,decoder={k:v.detach().cpu() for k,v in model.decoder.state_dict().items()},dit_trainable={n:v.detach().cpu() for n,v in model.joint_prior.model.pipe.dit.named_parameters() if v.requires_grad},optimizer=opt.state_dict(),rng=rngs,config=config),q/'trainer.tmp');(q/'trainer.tmp').replace(q/'trainer.pt');atomic(q/'ready.json',dict(step=step,optimizer_included=True,rng_ranks=4,scope='full decoder; frozen DVD and encoder referenced'));atomic(OUT/'latest.json',dict(step=step,checkpoint=str(q/'trainer.pt')))
   dist.barrier()
   if RANK==0:
    for q in sorted(OUT.glob('checkpoint-step-*'))[:-1]:
     if (q/'ready.json').exists():
      try:shutil.rmtree(q)
      except OSError as e:
       if e.errno not in (2,16,39):raise
       print('CHECKPOINT_CLEANUP_DEFERRED',str(q),flush=True)
  if stopping:status(status='paused',optimizer_step=step);break
  if step==1 or step%500==0:
   opt.zero_grad(set_to_none=True);torch.npu.empty_cache();status(status='evaluating',optimizer_step=step)
   from evaluation import evaluate
   evaluate(model,prior,OUT/('evaluation_smoke' if step==1 else 'evaluations')/f'step_{step:08d}',step,RANK,WORLD,limit=8 if step==1 else 0);dist.barrier()
 else:status(status='complete',optimizer_step=step)
except Exception as e:
 status(status='failed',optimizer_step=step,error=repr(e));raise
finally:
 if dist.is_initialized():dist.destroy_process_group()
