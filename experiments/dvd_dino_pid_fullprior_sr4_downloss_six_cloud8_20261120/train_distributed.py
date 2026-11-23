"""Matched 8-NPU depth-vs-residual ablation. Single-image, full PiD finetuning."""
import argparse,hashlib,json,os,random,time,traceback,zipfile
REP=os.environ.get("PID_REPRESENTATION","inverse")
assert REP in ("inverse","log1p")
from contextlib import nullcontext,contextmanager
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from depth_core import depth_loss

from augmentation import augment_sample, AUGMENTATION_CONFIG
from pid_depth import build_pretrained, NORMALIZED_TIMESTEP, TIMESTEP_SCALE, NETWORK_TIMESTEP
from training_data import load as load_sample



def atomic(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)



@contextmanager
def evaluation_memory(optimizer):
    # Release gradients and temporarily move Adam moments off NPU for native-resolution evaluation.
    optimizer.zero_grad(set_to_none=True)
    moved=[]
    for state in optimizer.state.values():
        for key,value in list(state.items()):
            if isinstance(value,torch.Tensor) and value.device.type=='npu':
                moved.append((state,key,value.device));state[key]=value.cpu()
    torch.npu.synchronize();torch.npu.empty_cache()
    try:yield
    finally:
        for state,key,device in moved:state[key]=state[key].to(device)
        torch.npu.synchronize();torch.npu.empty_cache()



def verify_replicas(model):
    signature=torch.cat([p.detach().reshape(-1)[:32].float() for p in model.parameters() if p.requires_grad])
    gathered=[torch.empty_like(signature) for _ in range(dist.get_world_size())];dist.all_gather(gathered,signature)
    maximum=max(float((x-gathered[0]).abs().max()) for x in gathered)
    if maximum>1e-7:raise ValueError('replica weights differ: '+str(maximum))
    return maximum


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['depth','residual'],required=True)
    ap.add_argument('--manifest',required=True);ap.add_argument('--text-cache',required=True)
    ap.add_argument('--source-checkpoint',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--steps',type=int,default=2500);ap.add_argument('--accumulation',type=int,default=1);ap.add_argument('--microbatch',type=int,default=8)
    ap.add_argument('--height',type=int,default=384);ap.add_argument('--width',type=int,default=672)
    ap.add_argument('--eval-every',type=int,default=500);ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--lr',type=float,default=3e-5);ap.add_argument('--resume');ap.add_argument('--warm-start');ap.add_argument('--resize-resume');ap.add_argument('--probe-updates',type=int,default=0)
    a=ap.parse_args()
    assert a.mode=="depth" and a.microbatch==1 and a.height==384 and a.width==672
    import torch_npu
    import cv2
    cv2.setNumThreads(1);torch.set_num_threads(4)
    torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
    rank=int(os.environ.get('RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'));local=int(os.environ.get('LOCAL_RANK','0'))
    device=torch.device('npu',local);torch.npu.set_device(device)
    torch.npu.set_per_process_memory_fraction(float(os.environ.get('PID_MEMORY_FRACTION','.48')),device)
    if world>1:dist.init_process_group('hccl',timeout=timedelta(minutes=60))
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    def log_status(**kw):atomic(out/f'rank_{rank}_status.json',dict(rank=rank,world=world,pid=os.getpid(),mode=a.mode,**kw))
    def gather(value):
        if world==1:return [value]
        result=[None]*world;dist.all_gather_object(result,value);return result
    def barrier():
        if world>1:dist.barrier()
    step=0
    try:
        if (out/'resolved_config.json').exists() and not a.resume:raise ValueError('run exists; use explicit resume')
        records=[json.loads(line) for line in Path(a.manifest).read_text().splitlines() if line.strip()]
        if not records or len({r['id'] for r in records})!=len(records):raise ValueError('empty/duplicate manifest')
        groups={}
        for record in records:groups.setdefault(record['domain'],[]).append(record)
        domains=sorted(groups)
        text_cache=torch.load(a.text_cache,map_location='cpu',weights_only=True)
        if not text_cache.get('prompt'):raise ValueError('actual fixed prompt required')
        text=text_cache['embedding'].to(device,dtype=torch.bfloat16).expand(a.microbatch,-1,-1);text_mask=text_cache['mask'].to(device).expand(a.microbatch,-1)
        config=dict(vars(a),communication_backend="hccl_ddp_fp32_gradient_mean",text_protocol="official_CHI_BOS_plus_last299_fixed300",augmentation=AUGMENTATION_CONFIG,augmentation_seed=a.seed+19,world_size=world,microbatch_per_rank=a.microbatch,global_batch=world*a.accumulation*a.microbatch,
            manifest_sha256=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
            text_cache_sha256=hashlib.sha256(Path(a.text_cache).read_bytes()).hexdigest(),
            domains={k:len(v) for k,v in groups.items()},first_stage_frozen=True,
            loss_weights=dict(l1=1,gradient=2,virtual_normal=0),fm_loss=0,latent_loss=0,
            patch_size=16,sr_scale=4,prior_rgb_scale=1.0,prediction_space=REP+' depth p2/p98 normalized [-1,1]',fixed_timestep=NORMALIZED_TIMESTEP,timestep_scale=TIMESTEP_SCALE,network_timestep=NETWORK_TIMESTEP,timestep_dtype="float32",
            fine_tune='full PiD+CPM',normalization='valid GT only; no GT used for latent/conditioning/baseline',
            baseline='same384x672 RGB to frozen DVD VAE decoder, same GT and inverse-affine alignment',
            evaluation='full KITTI652 NYUv2654 DIODE771 every500; fixedRGB384x672; PID output1536x2688 area down to384x672; both scores resized to native GT for evaluation; same inverse-affine; no selection',
            paper='third scheme: full RGB frozen DVD; strict pretrained patch16 sr4 PiD; loss after area downsample',
            resolution_policy='six-domain384x672 RGB+GT; DVD full384x672 ->latent48x84; RGB bicubic4x to1536x2688 for PiD; raw predicted score area-downsampled to384x672 before loss; no high-resolution GT',
            init_seed=a.seed,sample_seed=a.seed+1,checkpoint_retention='last two full trainer checkpoints; evaluation metrics retained',
            residual_zero_head=False)
        random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
        log_status(status='loading_pid')
        model=build_pretrained(a.mode).to(device).train()
        if rank==0:atomic(out/'patch_transfer_audit.json',model.patch_transfer_audit)
        if world>1:
            wrapped=DDP(model,device_ids=[local],broadcast_buffers=False,bucket_cap_mb=25,gradient_as_bucket_view=True)
        else:wrapped=model
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.lr,foreach=False)
        sample_rng=random.Random(a.seed+1+rank*10007);augmentation_rng=random.Random(a.seed+19+rank*10007);geometry_rng=torch.Generator().manual_seed(a.seed+7+rank*10007)
        # Instantiate all frozen priors before entering DDP forward to avoid rank-specific delays.
        from dvd_prior import FrozenDVDPrior
        log_status(status='loading_frozen_prior')
        prior=FrozenDVDPrior(a.source_checkpoint,device)
        if prior.source_step!=2500:raise ValueError('expected source step2500')
        if a.warm_start and a.resume:raise ValueError('choose warm-start or same-target resume')
        if a.warm_start:
            saved=torch.load(a.warm_start,map_location='cpu',weights_only=False,mmap=True)
            for time_key in ('fixed_timestep','timestep_scale','network_timestep','timestep_dtype'):
                if saved['config'].get(time_key)!=config[time_key]:raise ValueError('warm-start time convention differs: '+time_key+'; old t0.5 checkpoint needs a separately declared migration')
            for key in ('mode','manifest_sha256','text_cache_sha256','source_checkpoint','world_size','accumulation','microbatch','seed','lr','text_protocol','augmentation','augmentation_seed','resolution_policy'):
                if saved['config'][key]!=config[key]:raise ValueError('warm-start configuration differs: '+key)
            model.load_state_dict(saved['model'],strict=True)
            step=saved['optimizer_step'];rng=saved['rng'][rank]
            sample_rng.setstate(rng['samples']);augmentation_rng.setstate(rng['augmentations']);geometry_rng.set_state(rng['geometry'])
            torch.set_rng_state(rng['torch']);torch.npu.set_rng_state(rng['npu'])
            if rank==0:atomic(out/'migration.json',dict(source=a.warm_start,source_step=step,old_representation=saved['config']['prediction_space'],new_representation=config['prediction_space'],optimizer_reset=True,rng_restored=True,weight_transform='none',total_step_target=a.steps))
            del saved
        if a.resume:
            saved=torch.load(a.resume,map_location='cpu',weights_only=False,mmap=True)
            for time_key in ('fixed_timestep','timestep_scale','network_timestep','timestep_dtype'):
                if saved['config'].get(time_key)!=config[time_key]:raise ValueError('resume time convention differs: '+time_key+'; old t0.5 checkpoint needs a separately declared migration')
            for key in ('mode','manifest_sha256','text_cache_sha256','source_checkpoint','world_size','accumulation','microbatch','seed','lr','prediction_space','patch_size','sr_scale','prior_rgb_scale','text_protocol','augmentation','augmentation_seed','resolution_policy'):
                if saved['config'][key]!=config[key]:raise ValueError('resume config differs: '+key)
            model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
            step=saved['optimizer_step'];rng=saved['rng'][rank]
            sample_rng.setstate(rng['samples']);augmentation_rng.setstate(rng['augmentations']);geometry_rng.set_state(rng['geometry'])
            torch.set_rng_state(rng['torch']);torch.npu.set_rng_state(rng['npu']);del saved
        if a.resize_resume:
            if a.resume or a.warm_start:raise ValueError('resize-resume is exclusive')
            saved=torch.load(a.resize_resume,map_location='cpu',weights_only=False,mmap=zipfile.is_zipfile(a.resize_resume))
            old=saved['config']
            assert old['world_size']==2 and old['accumulation']==8 and old['microbatch']==1
            assert world==16 and a.accumulation==1 and config['global_batch']==old['global_batch']==16
            for key in ('mode','manifest_sha256','text_cache_sha256','source_checkpoint','microbatch','seed','lr','prediction_space','patch_size','sr_scale','prior_rgb_scale','text_protocol','augmentation','augmentation_seed','height','width','eval_every','network_timestep','timestep_scale','fixed_timestep','timestep_dtype'):
                if old[key]!=config[key]:raise ValueError('resize resume config differs: '+key)
            assert saved['optimizer']['state'] and len(saved['rng'])==2
            model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
            step=saved['optimizer_step']
            if rank<2:
                rng=saved['rng'][rank];sample_rng.setstate(rng['samples']);augmentation_rng.setstate(rng['augmentations']);geometry_rng.set_state(rng['geometry']);torch.set_rng_state(rng['torch']);torch.npu.set_rng_state(rng['npu'])
            else:
                migration_seed=a.seed+step*1000003+rank*10007
                sample_rng.seed(migration_seed+1);augmentation_rng.seed(migration_seed+19);geometry_rng.manual_seed(migration_seed+7);torch.manual_seed(migration_seed)
            if rank==0:
                atomic(out/'migration.json',dict(source=a.resize_resume,source_step=step,source_world_size=2,world_size=world,source_accumulation=8,accumulation=1,global_batch=16,model_and_optimizer_restored=True,rng_policy='old ranks0,1 restored; additional ranks2..15 independently seeded from source step and rank; trajectory changes at declared world-size migration',training_semantics='same losses LR augmentation frozen prior geometry eval interval; no model adaptation',target_steps=a.steps))
            del saved
        if rank==0:atomic(out/'resolved_config.json',config)
        barrier();log_status(status='ready',optimizer_step=step)
        initial_step=step
        maximum=min(a.steps,step+a.probe_updates) if a.probe_updates else a.steps
        while step<maximum:
            optimizer.zero_grad(set_to_none=True);totals={};samples=[];start=time.time()
            for micro in range(a.accumulation):
                batch=[]
                for sample_index in range(a.microbatch):
                    domain=domains[(step+micro*world*a.microbatch+rank*a.microbatch+sample_index)%len(domains)]
                    record=sample_rng.choice(groups[domain])
                    data=load_sample(record,sample_rng,a.height,a.width);data=augment_sample(data,augmentation_rng);samples.append(data['info']);batch.append(data)
                rgb=torch.stack([x['rgb'] for x in batch]).to(device)
                depth=torch.stack([x['depth'] for x in batch]).to(device)
                valid=torch.stack([x['valid'] for x in batch]).to(device)
                low_rgb=rgb
                latent,coarse=prior(rgb,decode=False)
                high_rgb=F.interpolate(rgb,size=(1536,2688),mode="bicubic",align_corners=False).clamp(0,1)
                syncing=wrapped.no_sync() if world>1 and micro<a.accumulation-1 else nullcontext()
                with syncing:
                    with torch.autocast('npu',dtype=torch.bfloat16):prediction_high=wrapped(high_rgb,latent,text,text_mask,coarse)
                    prediction=F.interpolate(prediction_high.float(),size=rgb.shape[-2:],mode='area')
                    assert prediction_high.shape==(a.microbatch,1,1536,2688) and prediction.shape==(a.microbatch,1,384,672)
                    losses=depth_loss(prediction,depth,valid)
                    (losses['total']/a.accumulation).backward()
                for key,v in losses.items():totals[key]=totals.get(key,0)+v.detach().item()/a.accumulation
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False)
            if not torch.isfinite(norm):raise FloatingPointError('nonfinite gradient norm')
            optimizer.step();step+=1;torch.npu.synchronize()
            if world>1 and step==initial_step+1:
                parity=verify_replicas(model)
                if rank==0:atomic(out/"replica_sync_acceptance.json",dict(passed=True,optimizer_step=step,world_size=world,max_parameter_sample_difference=parity,backend="hccl_ddp_fp32_gradient_mean"))
            if any(p.grad is not None or p.requires_grad for p in prior.parameters()):raise AssertionError('first-stage freeze violated')
            values=torch.tensor([totals[key] for key in ('total','l1','gradient')],device=device)
            if world>1:dist.all_reduce(values);values/=world
            result=dict(optimizer_step=step,losses=dict(zip(('total','l1','gradient'),values.cpu().tolist())),grad_norm=float(norm),seconds=time.time()-start,peak_allocated_gb=torch.npu.max_memory_allocated()/1024**3)
            log_status(status='training',samples=samples,**result)
            if rank==0:
                with (out/'train.jsonl').open('a') as stream:stream.write(json.dumps(result)+'\n')
                atomic(out/'status.json',dict(status='training',mode=a.mode,world_size=world,**result));print(json.dumps(result),flush=True)
                if step==initial_step+1:atomic(out/'acceptance.json',dict(passed=True,optimizer_step=step,actual_world_size=world,global_batch=world*a.accumulation*a.microbatch,real_data=True,frozen_prior=True,finite_gradients=True,prior_rgb_scale=1.0,prior_rgb_shape=list(low_rgb.shape),pid_rgb_shape=list(high_rgb.shape),pid_prediction_shape=list(prediction_high.shape),loss_prediction_shape=list(prediction.shape),target_gt_shape=list(depth.shape),downsample_loss=True,latent_shape=list(latent.shape),patch_size=16,sr_scale=4,network_timestep=500.0,text_tokens=model.last_text_tokens,text_protocol=config['text_protocol'],training_augmentation=config['augmentation'],mode=a.mode,loss=result['losses']))
            if step==initial_step+1 and not a.probe_updates:
                from evaluation import evaluate
                with evaluation_memory(optimizer):
                    evaluate(model,prior,text[:1],text_mask[:1],out/'evaluation_smoke'/f'step_{step:08d}',step,rank,world,limit=8)
                barrier()
            stop_flag=torch.tensor(int((out/'STOP').exists()),device=device)
            if world>1:dist.all_reduce(stop_flag,op=dist.ReduceOp.MAX)
            stopping=bool(stop_flag.item())
            if (step%a.eval_every==0 or step==maximum or stopping) and not a.probe_updates:
                rng=gather(dict(samples=sample_rng.getstate(),augmentations=augmentation_rng.getstate(),geometry=geometry_rng.get_state(),torch=torch.get_rng_state(),npu=torch.npu.get_rng_state()))
                if rank==0:
                    if os.statvfs(out).f_bavail*os.statvfs(out).f_frsize<64*1024**3:raise OSError('less than64GiB free checkpoint disk guard')
                    ckpt=out/f'checkpoint-step-{step:06d}';ckpt.mkdir(exist_ok=True)
                    torch.save(dict(config=config,optimizer_step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng),ckpt/'trainer.tmp')
                    (ckpt/'trainer.tmp').replace(ckpt/'trainer.pt');atomic(ckpt/'ready.json',dict(step=step,mode=a.mode))
                    atomic(out/'latest.json',dict(step=step,checkpoint=str(ckpt/'trainer.pt')))
                barrier()
                if stopping:
                    log_status(status='paused',optimizer_step=step)
                    if rank==0:atomic(out/'status.json',dict(status='paused',optimizer_step=step,mode=a.mode))
                    return
                if not a.probe_updates:
                    log_status(status='evaluating',optimizer_step=step)
                    from evaluation import evaluate
                    with evaluation_memory(optimizer):
                        evaluate(model,prior,text[:1],text_mask[:1],out/'evaluations'/f'step_{step:08d}',step,rank,world)
                barrier()
                if rank==0:
                    # Remove only older checkpoints created inside THIS run; keep latest2.
                    import shutil
                    candidates=sorted(out.glob('checkpoint-step-*'))
                    for old in candidates[:-2]:
                        if old.is_dir() and (old/'ready.json').exists():
                            if a.resume and old.resolve()==Path(a.resume).parent.resolve():continue
                            try:shutil.rmtree(old)
                            except OSError as cleanup_error:
                                if cleanup_error.errno not in (2,16,39):raise
                                print('CHECKPOINT_CLEANUP_DEFERRED',str(old),flush=True)
        log_status(status='complete',optimizer_step=step)
        if rank==0:atomic(out/'status.json',dict(status='probe_complete' if a.probe_updates else 'complete',optimizer_step=step,mode=a.mode))
    except Exception as error:
        log_status(status='failed',optimizer_step=step,error=repr(error));raise
    finally:
        if dist.is_initialized():dist.destroy_process_group()
if __name__=='__main__':main()
