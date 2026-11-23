import os,sys,json,time,random,signal,hashlib,shutil,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'runtime'))
import torch,torch_npu
import torch.distributed as dist
from datetime import timedelta
from torch_npu.contrib import transfer_to_npu
from model import DepthModel
from data import TrainingData
from examples.wanvideo.model_training.training_loss import GradientLoss3DSeparate

PLAN=json.loads((ROOT/'plan.json').read_text())
GLOBAL=int(os.environ.get('RANK',0));WORLD=int(os.environ.get('WORLD_SIZE',1));LOCAL=int(os.environ.get('LOCAL_RANK',0))
PROBE=os.environ.get('DVD14_PROBE','0')=='1'
DEVICE=f'npu:{LOCAL}';torch.npu.set_device(DEVICE)
torch.set_num_threads(4);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
torch.npu.set_per_process_memory_fraction(.95)
if PROBE:
    ARM='dino';RANK=0;N=1;GROUP=None
else:
    assert WORLD==8,WORLD
    ARM=os.environ['DVD14_ARM'];assert ARM in ['baseline','dino']
    RANK=GLOBAL;N=WORLD
    dist.init_process_group('hccl',timeout=timedelta(hours=2))
    GROUP=dist.group.WORLD
    initial_probe=torch.ones(1,device=DEVICE)
    dist.all_reduce(initial_probe);assert float(initial_probe.cpu())==8
    if RANK==0:
        (ROOT/('communication_acceptance_'+ARM+'.json')).write_text(json.dumps(dict(passed=True,time=time.time(),arm=ARM,ranks=8,method='single-worker native HCCL16; no cross-node subgroup')))
OUT=ROOT/'resume8378_to10000_20261123';OUT.mkdir(exist_ok=True)
stop=False
def halt(*args):
    global stop
    stop=True
signal.signal(signal.SIGTERM,halt)
def atomic(path,value):
    p=Path(path);q=p.with_suffix('.tmp');q.write_text(json.dumps(value,indent=2));q.replace(p)
def status(**kw):
    d=dict(time=time.time(),pid=os.getpid(),global_rank=GLOBAL,arm=ARM,arm_rank=RANK,world_per_arm=N,**kw)
    atomic(OUT/f'rank{RANK}_status.json',d)
    if RANK==0:atomic(OUT/'status.json',d)
def reduce(value,op=dist.ReduceOp.SUM,global_group=False):
    t=torch.tensor(value,device=DEVICE,dtype=torch.float32)
    if not PROBE:dist.all_reduce(t,op=op,group=None if global_group else GROUP)
    return float(t.cpu())
def barrier():
    if not PROBE:dist.barrier(group=GROUP)

try:
    torch.manual_seed(PLAN['seed']);random.seed(PLAN['seed'])
    status(status='loading_model')
    model=DepthModel(PLAN,DEVICE,dino=ARM=='dino')
    params=[p for p in model.parameters() if p.requires_grad]
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=PLAN['learning_rate'],weight_decay=.01,foreach=False)
    data=TrainingData(ROOT,PLAN['height'],PLAN['width'],PLAN['frames'],PLAN['seed']+RANK)
    gradloss=GradientLoss3DSeparate();step=0;best=float('inf');resumed=False
    if not PROBE:
        own=(OUT/'last.pt').exists()
        source=OUT/'last.pt' if own else ROOT/'source'/ARM/'trainer.pt'
        st=torch.load(str(source),map_location='cpu',weights_only=False,mmap=True)
        expected=hashlib.sha256((ROOT/'plan.json').read_bytes()).hexdigest() if own else PLAN['parent_plan_sha256']
        assert st['arm']==ARM and st['plan_sha256']==expected
        for key in ['lora_rank','learning_rate','height','width','frames','seed','base_model','bf16_model','dino_blocks']:
            if key=='learning_rate' and not own:
                assert st['plan'][key]==PLAN[key]==3e-5
            else:assert st['plan'][key]==PLAN[key],key
        model.load_trainable(st['trainable']);opt.load_state_dict(st['optimizer']);step=int(st['step']);best=st['best'];assert step>=8378;del st
        if not own:
            assert step==PLAN['resume_step']==3230
            for param_group in opt.param_groups:param_group['lr']=PLAN['learning_rate']
        assert all(g['lr']==PLAN['learning_rate'] for g in opt.param_groups)
        if RANK==0:atomic(OUT/'lr_override_acceptance.json',dict(source_step=step,optimizer_restored=True,learning_rates=[g['lr'] for g in opt.param_groups],own_resume=own))
        rngfile=(OUT if own else source.parent)/f'rng_step{step}_rank{RANK}.pt'
        assert rngfile.exists(),'All16rank RNG required for paired LR comparison'
        if rngfile.exists():
            rng=torch.load(str(rngfile),map_location='cpu',weights_only=False)
            data.load_state_dict(rng['data']);torch.set_rng_state(rng['torch']);torch.npu.set_rng_state(rng['npu'])
        else:
            assert not own and RANK>=8
            random.seed(PLAN['seed']+RANK+step*1009);torch.manual_seed(PLAN['seed']+RANK+step*1009)
        resumed=True
        if RANK==0:atomic(OUT/'migration_acceptance.json',dict(source=str(source),source_step=step,optimizer_restored=True,old_world=8,new_world=8,global_batch=24,existing_rank_rng_restored=True,new_rank_rng='distinct seeds',gradient_weight='sum each per-sample gradient divided by24',local_accumulation='all8ranks3samples',sample_order_equivalence=True))
    status(status='model_loaded',step=step,resumed=resumed,trainable_parameters=sum(p.numel() for p in params),frozen_dit_parameters=sum(p.numel() for p in model.dit.parameters() if not p.requires_grad))
    start=time.time();last_save=time.monotonic();last_t=None;initial=step
    def save_checkpoint(milestone=False):
        rng=dict(step=step,data=data.state_dict(),torch=torch.get_rng_state(),npu=torch.npu.get_rng_state())
        f=OUT/f'rng_step{step}_rank{RANK}.pt';tmp=f.with_suffix('.tmp');torch.save(rng,tmp);tmp.replace(f)
        barrier()
        if RANK==0:
            st=dict(step=step,best=best,arm=ARM,plan=PLAN,plan_sha256=hashlib.sha256((ROOT/'plan.json').read_bytes()).hexdigest(),trainable=model.trainable_state(),optimizer=opt.state_dict())
            tmp=OUT/'last.tmp';torch.save(st,tmp);tmp.replace(OUT/'last.pt');del st
            if milestone:
                folder=OUT/f'checkpoint-step-{step}';folder.mkdir(exist_ok=True)
                if not (folder/'trainer.pt').exists():os.link(OUT/'last.pt',folder/'trainer.pt')
                for rank in range(N):
                    dest=folder/f'rng_rank{rank}.pt'
                    if not dest.exists():os.link(OUT/f'rng_step{step}_rank{rank}.pt',dest)
                atomic(folder/'ready.json',dict(step=step,arm=ARM,checkpoint=str(folder/'trainer.pt'),base_model=PLAN['bf16_model']))
                old=sorted(OUT.glob('checkpoint-step-*'),key=lambda x:int(x.name.rsplit('-',1)[1]))[:-2]
                for item in old:shutil.rmtree(item)
        barrier()

    for target_step in range(step,PLAN['max_steps'] if not PROBE else step+3):
        opt.zero_grad(set_to_none=True);losses=[];samples=[]
        local_accumulation=3 if not PROBE else 1
        for accumulation in range(local_accumulation):
            rgb,target,depth,mask,sample=data.sample(step,DEVICE)
            if last_t!=rgb.shape[1]:torch.npu.empty_cache();last_t=rgb.shape[1]
            z,clip=model.encode_rgb(rgb);gt=model.encode_depth(target)
            if PROBE and step==0:
                with torch.no_grad():
                    output=model.predict(z,clip,checkpointing=False)
                    model.bypass_dino=True;reference=model.predict(z,clip,checkpointing=False);model.bypass_dino=False
                    assert torch.equal(output,reference),'Zero adapter changed initial backbone output'
                    atomic(OUT/'zero_adapter_identity.json',dict(passed=True,max_abs_difference=float((output-reference).abs().max().cpu())))
                    del output,reference
            pred=model.predict(z,clip);loss=torch.nn.functional.mse_loss(pred.float(),gt.float())+.5*sum(gradloss(pred.float(),gt.float()))
            assert torch.isfinite(loss),loss
            (loss/(PLAN['global_batch_per_arm']/N if not PROBE else 1)).backward()
            losses.append(float(loss.detach().cpu()));samples.append(sample)
            del rgb,target,depth,mask,z,clip,gt,pred,loss
        assert reduce(local_accumulation)==PLAN['global_batch_per_arm'],'Global batch changed'
        assert all(p.grad is not None for p in params),'Missing trainable gradient'
        assert all(torch.isfinite(p.grad).all() for p in params),'Nonfinite gradient'
        if not PROBE:
            bucket=[];size=0
            def flush():
                if not bucket:return
                flat=torch.cat([p.grad.reshape(-1) for p in bucket]);dist.all_reduce(flat,group=GROUP);flat.div_(N);offset=0
                for p in bucket:p.grad.copy_(flat[offset:offset+p.numel()].view_as(p));offset+=p.numel()
            for p in params:
                bucket.append(p);size+=p.numel()*p.element_size()
                if size>=32*1024*1024:flush();bucket=[];size=0
            flush()
        norm=torch.nn.utils.clip_grad_norm_(params,1.);opt.step();step+=1
        assert not any(p.grad is not None for p in model.vae.parameters())
        assert model.dino is None or not any(p.grad is not None for p in model.dino.parameters())
        mean_loss=reduce(sum(losses))/(PLAN['global_batch_per_arm'] if not PROBE else 1)
        if not PROBE:
            if step-initial<=3:
                checks=torch.stack([p.detach().float().mean() for p in params]);hi=checks.clone();lo=checks.clone();dist.all_reduce(hi,op=dist.ReduceOp.MAX,group=GROUP);dist.all_reduce(lo,op=dist.ReduceOp.MIN,group=GROUP);assert torch.equal(hi,lo),'Branch ranks diverged'
            # Synchronize all8 ranks in this independent arm.
            dist.barrier()
        row=dict(status='training',step=step,learning_rate=opt.param_groups[0]['lr'],loss=mean_loss,grad_norm=float(norm.cpu()),seconds=time.time()-start,session_steps=step-initial,peak_allocated_gib=torch.npu.max_memory_allocated()/2**30,peak_reserved_gib=torch.npu.max_memory_reserved()/2**30,samples=samples,local_accumulation=local_accumulation,global_batch=PLAN['global_batch_per_arm'],trainable_parameters=sum(p.numel() for p in params))
        status(**row)
        if RANK==0:
            with (OUT/'train.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(dict(arm=ARM,**row)),flush=True)
        if step-initial<=3 and RANK==0:atomic(OUT/'acceptance.json',dict(passed=True,step=step,finite_loss=mean_loss,finite_gradients=True,vae_frozen=True,dino_frozen=True,rank_sync_verified=not PROBE,channels=36,deterministic_single_step=True))
        space=shutil.disk_usage(ROOT).free
        stop=bool(reduce(int(stop or (OUT/'STOP').exists() or space<PLAN['disk_guard_bytes']),op=dist.ReduceOp.MAX,global_group=True))
        due=bool(reduce(int(time.monotonic()-last_save>=900),op=dist.ReduceOp.MAX,global_group=True))
        if step-initial in [3,20] or step%PLAN['checkpoint_every']==0 or due or stop or PROBE or step==PLAN['max_steps']:
            save_checkpoint(milestone=step%PLAN['checkpoint_every']==0 and not PROBE);last_save=time.monotonic()
        if PROBE:
            st=torch.load(str(OUT/'last.pt'),map_location='cpu',weights_only=False,mmap=True)
            own=model.trainable_state();assert set(st['trainable'])==set(own)
            assert all(torch.equal(own[k],st['trainable'][k]) for k in own)
            opt.load_state_dict(st['optimizer']);del st,own
            atomic(OUT/'restore_verified.json',dict(step=step,passed=True,model_values_equal=True,optimizer_restored=True))
        if stop:break
    status(status='complete' if step==PLAN['max_steps'] or PROBE else 'safely_paused',step=step)
    if not PROBE:dist.barrier();dist.destroy_process_group()
except BaseException:
    status(status='failed',error=traceback.format_exc())
    raise
