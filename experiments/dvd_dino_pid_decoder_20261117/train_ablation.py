"""Run one matched ablation arm; shared samples/seed/supervision and fresh AdamW.

Manifest: JSONL records {id, domain, sample: path/to/sample.npz}.
NPZ: rgb float32 [3,H,W] in [0,1], depth [1,H,W] in camera-z units,
valid bool [1,H,W], K [3,3] at exactly the same image grid.
Optional predicted_latent [16,h,w] and coarse_log_proxy [1,H,W] must be
cached from the SAME frozen DVD checkpoint. Otherwise use live frozen DVD.
Text cache: torch weights-only dict {embedding:[1,L,2304], mask:[1,L], prompt:str}.
"""
import argparse,hashlib,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from depth_core import depth_loss
from pid_depth import build_pretrained

def atomic(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['depth','residual'],required=True)
    ap.add_argument('--manifest',required=True);ap.add_argument('--text-cache',required=True)
    ap.add_argument('--source-checkpoint',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--steps',type=int,default=2500);ap.add_argument('--accumulation',type=int,default=16)
    ap.add_argument('--save-every',type=int,default=500);ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--lr',type=float,default=3e-5);ap.add_argument('--device',default='npu:0')
    ap.add_argument('--resume');a=ap.parse_args()
    import torch_npu
    torch.set_num_threads(4);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
    torch.npu.set_device(a.device);device=torch.device(a.device)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'resolved_config.json').exists() and not a.resume:raise ValueError('existing run requires explicit --resume')
    source=Path(a.source_checkpoint)
    records=[json.loads(line) for line in Path(a.manifest).read_text().splitlines() if line.strip()]
    if not records or len({r['id'] for r in records})!=len(records):raise ValueError('empty/duplicate samples')
    grouped={}
    for r in records:grouped.setdefault(r['domain'],[]).append(r)
    domains=sorted(grouped)
    text=torch.load(a.text_cache,map_location='cpu',weights_only=True)
    if not text.get('prompt') or 'embedding' not in text or 'mask' not in text:
        raise ValueError('real fixed prompt cache with provenance required')
    text_embedding=text['embedding'].to(device,dtype=torch.bfloat16);text_mask=text['mask'].to(device)
    manifest_sha=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()
    config=dict(vars(a),manifest_sha256=manifest_sha,domains={k:len(v) for k,v in grouped.items()},
        prediction='normalized_log1p_depth' if a.mode=='depth' else 'normalized_log1p_depth_residual_added_to_gt_free_coarse_log_proxy',
        latent_source=str(source),first_stage_frozen=True,loss_weights=dict(l1=1,gradient=2,virtual_normal=.5),
        timestep=.5,finetune='full_PiD_plus_CPM',single_image=True,global_batch=a.accumulation,
        text_prompt=text['prompt'],text_cache_sha256=hashlib.sha256(Path(a.text_cache).read_bytes()).hexdigest(),
        baseline_rule='log1p(reciprocal(clamp(DVD_inverse_score,min=.001))), normalized per image p2/p98; no GT',
        fairness='same backbone/init, sample order, loss, RNG seed, optimizer and budget; only output interpretation differs')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    model=build_pretrained(a.mode).to(device).train()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.lr,foreach=False)
    prior=None;step=0
    geometry_rng=torch.Generator().manual_seed(a.seed+7)
    sample_rng=random.Random(a.seed+1)
    if a.resume:
        saved=torch.load(a.resume,map_location='cpu',weights_only=False,mmap=True)
        for key in ('mode','manifest_sha256','source_checkpoint','text_cache_sha256','accumulation','seed','lr'):
            if saved['config'][key]!=config[key]:raise ValueError('resume config differs: '+key)
        model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
        step=saved['optimizer_step'];sample_rng.setstate(saved['sample_rng']);geometry_rng.set_state(saved['geometry_rng'])
        torch.set_rng_state(saved['torch_rng']);torch.npu.set_rng_state(saved['npu_rng']);del saved
    atomic(out/'resolved_config.json',config)
    def get_batch(record):
        nonlocal prior
        with np.load(record['sample'],allow_pickle=False) as f:
            def tensor(key):return torch.from_numpy(np.array(f[key],copy=True))[None].to(device)
            rgb=tensor('rgb').float();depth=tensor('depth').float();valid=tensor('valid').bool();k=tensor('K').float()
            if rgb.ndim!=4 or rgb.shape[1]!=3 or not torch.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>1:
                raise ValueError('RGB must be finite [0,1]')
            if depth.shape!=(1,1,*rgb.shape[-2:]) or valid.shape!=depth.shape:raise ValueError('unaligned depth/mask')
            if 'predicted_latent' in f:
                if str(f['source_checkpoint'].item())!=str(source):raise ValueError('cached latent source differs')
                latent=tensor('predicted_latent').to(torch.bfloat16).detach()
                coarse=tensor('coarse_log_proxy').float().detach()
            else:
                if prior is None:
                    from dvd_prior import FrozenDVDPrior
                    prior=FrozenDVDPrior(source,device)
                # Decode in BOTH arms for equal training work and shared baseline diagnostics.
                latent,coarse=prior(rgb,decode=True)
        return rgb,depth,valid,k,latent,coarse
    try:
        while step<a.steps:
            optimizer.zero_grad(set_to_none=True);totals={};ids=[];start=time.time()
            for micro in range(a.accumulation):
                domain=domains[(step*a.accumulation+micro)%len(domains)]
                record=sample_rng.choice(grouped[domain]);ids.append(record['id'])
                rgb,depth,valid,k,latent,coarse=get_batch(record)
                with torch.autocast('npu',dtype=torch.bfloat16):
                    pred=model(rgb,latent,text_embedding,text_mask,coarse)
                losses=depth_loss(pred,depth,valid,k,geometry_rng)
                (losses['total']/a.accumulation).backward()
                for key,value in losses.items():totals[key]=totals.get(key,0)+value.detach().item()/a.accumulation
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False)
            if not torch.isfinite(norm):raise FloatingPointError('nonfinite gradients')
            optimizer.step();step+=1;torch.npu.synchronize()
            if prior is not None and any(p.grad is not None for p in prior.parameters()):raise AssertionError('frozen first-stage gradients')
            row=dict(optimizer_step=step,mode=a.mode,losses=totals,grad_norm=float(norm),seconds=time.time()-start,samples=ids,
                peak_allocated_gb=torch.npu.max_memory_allocated()/1024**3)
            with (out/'train.jsonl').open('a') as log:log.write(json.dumps(row)+'\n')
            atomic(out/'status.json',dict(status='training',**row));print(json.dumps(row),flush=True)
            if step%a.save_every==0 or step==a.steps:
                if os.statvfs(out).f_bavail*os.statvfs(out).f_frsize<64*1024**3:raise OSError('checkpoint disk guard: less than64GiB free')
                ckpt=out/f'checkpoint-step-{step:06d}';ckpt.mkdir(exist_ok=True)
                payload=dict(config=config,optimizer_step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),
                    sample_rng=sample_rng.getstate(),geometry_rng=geometry_rng.get_state(),torch_rng=torch.get_rng_state(),npu_rng=torch.npu.get_rng_state())
                torch.save(payload,ckpt/'trainer.tmp');(ckpt/'trainer.tmp').replace(ckpt/'trainer.pt')
                atomic(ckpt/'ready.json',dict(step=step,mode=a.mode,manifest_sha256=manifest_sha))
                # Full eval watcher can consume only ready checkpoints; test scores never select updates.
                atomic(out/'latest.json',dict(step=step,checkpoint=str(ckpt/'trainer.pt')))
        atomic(out/'status.json',dict(status='complete',optimizer_step=step,mode=a.mode))
    except Exception as error:
        atomic(out/'status.json',dict(status='failed',optimizer_step=step,error=repr(error)));raise
if __name__=='__main__':main()
