"""Paired frozen-DVD decoder ablation. No DINO, no DiT/LoRA updates."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

ROOT = Path('/mnt/sfs_turbo/DVD')
P = Path(__file__).resolve().parent
sys.path[:0] = [str(P), str(ROOT)]
import numpy as np
import torch
import torch_npu
import torch.distributed as dist
from torch_npu.contrib import transfer_to_npu
from torch import nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from safetensors.torch import load_file
from diffsynth.pipelines.wan_video_new_determine import ModelConfig
from examples.wanvideo.model_training.WanTrainingModule import WanTrainingModule
RANK = int(os.environ.get('RANK', '0'))
WORLD = int(os.environ.get('WORLD_SIZE', '1'))


def atomic(path, value):
    if RANK != 0:
        return
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


class FeatureDecoder(nn.Module):
    def __init__(self, vae, conditioned):
        super().__init__()
        self.vae = copy.deepcopy(vae)
        self.vae.requires_grad_(False)
        self.vae.model.decoder.requires_grad_(True)
        # The causal decoder skips temporal upsample convolutions on T=1.
        for name, parameter in self.vae.model.decoder.named_parameters():
            if 'time_conv' in name:
                parameter.requires_grad_(False)
        self.conditioned = conditioned
        self.features = None
        self.chunk = -1
        self.injected = []
        decoder = self.vae.model.decoder
        # Explicit stage entry points: latent grid, x2 spatial, x4 spatial.
        points = [decoder.middle[-1], decoder.upsamples[4], decoder.upsamples[8]]
        channels = [point.out_dim for point in points]
        self.adapters = nn.ModuleList()
        if conditioned:
            for channels_out in channels:
                adapter = nn.Sequential(nn.GroupNorm(1, 1536),
                                        nn.Conv3d(1536, 64, 1), nn.SiLU(),
                                        nn.Conv3d(64, channels_out, 1))
                nn.init.zeros_(adapter[-1].weight)
                nn.init.zeros_(adapter[-1].bias)
                self.adapters.append(adapter)
            decoder.register_forward_pre_hook(self._start_chunk)
            for index, point in enumerate(points):
                point.register_forward_hook(self._make_injection(index))

    def _start_chunk(self, module, args):
        self.chunk += 1

    def _make_injection(self, index):
        def inject(module, args, output):
            feature = self.features[index][:, :, self.chunk:self.chunk + 1]
            assert feature.shape[2] == 1
            # Project on the small token grid before spatial/temporal expansion.
            residual = self.adapters[index](feature.to(output.dtype))
            residual = F.interpolate(residual, size=output.shape[-3:],
                                     mode='trilinear', align_corners=False)
            assert residual.shape == output.shape
            self.injected.append(dict(stage=index, chunk=self.chunk,
                                      output=list(output.shape)))
            return output + residual
        return inject

    def forward(self, latent, features):
        self.features = features
        self.chunk = -1
        self.injected = []
        # Use the original causal/chunked decode, including scale inversion.
        raw = self.vae.model.decode(latent, self.vae.scale)
        if self.conditioned:
            assert len(self.injected) == 3 * latent.shape[2]
        self.features = None
        return (raw.float() + 1) / 2  # Do not clamp away training gradients.

    def trainable_state(self):
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {n: p.detach().cpu() for n, p in self.named_parameters() if n in names}


def make_model(device):
    original = ModelConfig.download_if_necessary
    def local_only(self, *args, **kwargs):
        if self.path is None and self.origin_file_pattern == 'google/*':
            self.path = str(ROOT)
            return
        return original(self, *args, **kwargs)
    ModelConfig.download_if_necessary = local_only
    cfg = OmegaConf.load(ROOT / 'ckpt/model_config.yaml')
    cfg.train_all = False
    base = Path('/mnt/sfs_turbo/t00845730/wan21/Wan-AI/Wan2.1-T2V-1.3B')
    model = WanTrainingModule(
        args=cfg, accelerator=SimpleNamespace(print=print, device=torch.device(device)),
        model_paths=json.dumps([str(base / 'diffusion_pytorch_model.safetensors'),
                                str(base / 'Wan2.1_VAE.pth')]),
        trainable_models=None, lora_rank=cfg.lora_rank,
        lora_base_model=cfg.lora_base_model, use_gradient_checkpointing=False)
    state = load_file(str(ROOT / 'ckpt/dvd_1.1.safetensors'))
    state = {k.removeprefix('pipe.dit.'): v for k, v in state.items()
             if k.startswith('pipe.dit.')}
    model.pipe.dit.load_state_dict(state, strict=True)
    model.merge_lora_layer()
    model.to(device).eval().requires_grad_(False)
    assert not any('dino' in n for n, _ in model.named_modules())
    return model


def loss_fn(pred, target, valid):
    assert pred.shape == target.shape, (pred.shape, target.shape)
    mask = valid[:, None].expand_as(pred)
    l1 = (pred - target).abs()[mask].mean()
    gradient = pred.new_zeros(())
    for axis in [-1, -2]:
        a = [slice(None)] * 5
        b = a.copy()
        a[axis] = slice(1, None)
        b[axis] = slice(None, -1)
        a, b = tuple(a), tuple(b)
        neighbors = mask[a] & mask[b]
        if neighbors.any():
            gradient = gradient + ((pred[a] - pred[b]) -
                                   (target[a] - target[b])).abs()[neighbors].mean()
    return l1 + .5 * gradient, dict(l1=float(l1.detach()), gradient=float(gradient.detach()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--accumulation', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(4)
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    torch.npu.set_device(local_rank)
    if WORLD > 1:
        from datetime import timedelta
        dist.init_process_group('hccl', timeout=timedelta(minutes=30))
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = False
    torch.npu.set_per_process_memory_fraction(.45)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    device = f'npu:{local_rank}'
    out = P / ('smoke' if args.smoke else 'training')
    out.mkdir(exist_ok=True)
    plan = json.loads((P / 'plan.json').read_text())
    for path, sha in plan['source_hashes'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha, path
    model = make_model(device)
    captured = {}
    handles = []
    for index in [9, 19, 29]:
        def hook(module, inputs, output, index=index):
            captured[index] = output.detach()
        handles.append(model.pipe.dit.blocks[index].register_forward_hook(hook))
    arms = {name: FeatureDecoder(model.pipe.vae, name == 'blocks').to(
        device=device, dtype=torch.bfloat16)
        for name in ['decoder', 'blocks']}
    for arm in arms.values():
        arm.vae.model.decoder.float()
        arm.adapters.float()
    opts = {name: torch.optim.AdamW(
        [dict(params=[p for p in arm.vae.model.decoder.parameters() if p.requires_grad], lr=1e-5)] +
        ([dict(params=arm.adapters.parameters(), lr=1e-4)] if name == 'blocks' else []),
        weight_decay=.01) for name, arm in arms.items()}
    start = 0
    checkpoint = out / 'last.pt'
    if args.resume and checkpoint.exists():
        state = torch.load(str(checkpoint), map_location='cpu', weights_only=False)
        assert state['plan_sha256'] == hashlib.sha256((P/'plan.json').read_bytes()).hexdigest()
        for name in arms:
            result = arms[name].load_state_dict(state['arms'][name], strict=False)
            expected = {n for n,p in arms[name].named_parameters() if p.requires_grad}
            assert not result.unexpected_keys and not (expected & set(result.missing_keys))
            opts[name].load_state_dict(state['optimizers'][name])
        start = state['step']
    from data import Loader
    loader = Loader(device)
    def predict(rgb):
        with torch.no_grad():
            z = model.pipe.vae.encode(rgb.permute(0, 2, 1, 3, 4).to(torch.bfloat16)*2-1,
                                      device=device)
            captured.clear()
            prediction = model.pipe.model_fn(
                dit=model.pipe.dit, latents=z,
                context=torch.zeros((rgb.shape[0],512,4096),device=device,dtype=torch.bfloat16),
                timestep=torch.full((1,),500,device=device,dtype=torch.bfloat16),
                use_gradient_checkpointing=False)
            assert set(captured) == {9,19,29}
            b,c,t,h,w = prediction.shape
            features = []
            for index in [9,19,29]:
                x = captured[index]
                assert x.shape == (b,t*(h//2)*(w//2),1536), x.shape
                features.append(x.reshape(b,t,h//2,w//2,1536).permute(0,4,1,2,3).contiguous())
            return prediction.detach(), features
    rgb, target, valid, metadata = loader.sample(0)
    latent, features = predict(rgb)
    with torch.no_grad(), torch.autocast('npu', dtype=torch.bfloat16):
        reference = (model.pipe.vae.decode(latent,device=device).float()+1)/2
        equality = {}
        control = arms['decoder'](latent, features)
        for name, arm in arms.items():
            decoded = arm(latent, features)
            error = float((decoded-control).abs().max())
            assert error <= 1e-5, (name,error)
            equality[name] = error
        reference_error = float((control.clamp(0,1)-reference).abs().max())
        assert reference_error < .03, reference_error
    atomic(out/'initial_acceptance.json',dict(
        zero_initialization_max_error=equality, original_decoder_mixed_precision_max_error=reference_error,
        feature_shapes=[list(f.shape) for f in features],
        injection_stages=arms['blocks'].injected, dino=False,dit_trainable=False,
        decoder_parameters=sum(p.numel() for p in arms['decoder'].parameters() if p.requires_grad),
        block_adapter_parameters=sum(p.numel() for p in arms['blocks'].adapters.parameters())))
    frozen_before = [(id(p),p._version) for p in model.parameters()]
    def validate(step):
        records=[]
        with torch.no_grad(),torch.autocast('npu',dtype=torch.bfloat16):
            for index,(rgb,target,valid,depth,metadata) in enumerate(loader.validation()):
                latent,features=predict(rgb)
                baseline=(model.pipe.vae.decode(latent,device=device).float()+1)/2
                outputs={'published_dvd':baseline}
                outputs.update({name:arm(latent,features) for name,arm in arms.items()})
                for name,prediction in outputs.items():
                    loss,_=loss_fn(prediction,target,valid)
                    predicted=prediction[0,:,0].mean(0).clamp(0,1).cpu().numpy()
                    mask=valid[0,0].cpu().numpy().astype(bool)
                    ground=depth[0]
                    a,b=np.linalg.lstsq(np.column_stack([predicted[mask],np.ones(mask.sum())]),
                                       1/ground[mask],rcond=None)[0]
                    aligned=np.clip(1/np.maximum(a*predicted+b,.001),.001,80)
                    absrel=float(np.mean(np.abs(aligned[mask]-ground[mask])/ground[mask]))
                    records.append(dict(arm=name,clip=index,loss=float(loss),aligned_absrel=absrel,metadata=metadata))
                if index<3:
                    from PIL import Image,ImageDraw
                    images=[target]+list(outputs.values())
                    sheet=Image.new('RGB',(336*4,215),'black')
                    draw=ImageDraw.Draw(sheet)
                    for col,(label,prediction) in enumerate(zip(['GT']+list(outputs),images)):
                        img=(prediction[0,:,0].permute(1,2,0).float().cpu().numpy()*255).clip(0,255).astype('uint8')
                        sheet.paste(Image.fromarray(img).resize((336,189)),(col*336,26))
                        draw.text((col*336+4,4),f'{label} step{step}',fill='white')
                    directory=out/'validation'/f'step{step}';directory.mkdir(parents=True,exist_ok=True)
                    sheet.save(directory/f'sample{index}.jpg',quality=95)
        summary={name:{key:float(np.mean([r[key] for r in records if r['arm']==name]))
                       for key in ['loss','aligned_absrel']} for name in ['published_dvd','decoder','blocks']}
        atomic(out/f'validation_step{step}.json',dict(step=step,summary=summary,records=records,
               split='held-out VKITTI Scene18 eight fixed single frames; not full external test'))
        print('VALIDATION',step,json.dumps(summary),flush=True)
    if not args.smoke:
        if RANK==0:validate(start)
        if WORLD>1:dist.barrier()
    steps = start + 2 if args.smoke else args.steps
    accumulation = 1 if args.smoke else args.accumulation
    for step in range(start+1,steps+1):
        begun = time.time()
        for opt in opts.values(): opt.zero_grad(set_to_none=True)
        totals = {name:0. for name in arms}
        samples = []
        for micro in range(accumulation):
            # Same draw and frozen prediction are consumed by both arms.
            rgb,target,valid,metadata=loader.sample(((step-1)*accumulation+micro)*WORLD+RANK)
            samples.append(metadata)
            latent,features=predict(rgb)
            for name,arm in arms.items():
                with torch.autocast('npu', dtype=torch.bfloat16):
                    pred=arm(latent,features)
                loss,detail=loss_fn(pred,target,valid)
                assert torch.isfinite(loss), (name,step)
                (loss/accumulation).backward()
                totals[name]+=float(loss.detach())/accumulation
                del pred,loss
            del latent,features
        gradient_proof={}
        for name,arm in arms.items():
            trainable=[p for p in arm.parameters() if p.requires_grad]
            missing=[n for n,p in arm.named_parameters() if p.requires_grad and p.grad is None]
            bad=[n for n,p in arm.named_parameters() if p.requires_grad and p.grad is not None and not bool(torch.isfinite(p.grad).all())]
            assert not missing and not bad, dict(arm=name,missing=missing,nonfinite=bad)
            if WORLD > 1:
                bucket=[]
                size=0
                def synchronize(bucket):
                    flat=torch.cat([p.grad.reshape(-1) for p in bucket])
                    dist.all_reduce(flat)
                    flat.div_(WORLD)
                    offset=0
                    for p in bucket:
                        p.grad.copy_(flat[offset:offset+p.numel()].view_as(p))
                        offset+=p.numel()
                for parameter in trainable:
                    bucket.append(parameter)
                    size+=parameter.numel()
                    if size>=4_000_000:
                        synchronize(bucket)
                        bucket=[]
                        size=0
                if bucket:synchronize(bucket)
            gradient_proof[name]=float(torch.nn.utils.clip_grad_norm_(trainable,1.))
            assert gradient_proof[name]>0
            if name=='blocks':
                assert any(p.grad is not None and bool((p.grad!=0).any()) for p in arm.adapters.parameters())
            opts[name].step()
        if WORLD>1 and step<=3:
            parameters=[p for arm in arms.values() for p in arm.parameters() if p.requires_grad]
            checks=torch.stack([p.detach().reshape(-1)[0].float() for p in parameters])
            peers=[torch.empty_like(checks) for _ in range(WORLD)]
            dist.all_gather(peers,checks)
            assert all(torch.equal(peers[0],p) for p in peers), 'Rank updates diverged'
            atomic(out/'distributed_acceptance.json',dict(step=step,world_size=WORLD,
                   synchronized=True,checked='first element of every trainable tensor after averaged-gradient update'))
        assert all(p.grad is None for p in model.parameters())
        assert frozen_before==[(id(p),p._version) for p in model.parameters()]
        row=dict(step=step,loss=totals,gradient_norm=gradient_proof,samples=samples,
                 seconds=time.time()-begun,peak_gib=torch.npu.max_memory_allocated()/2**30,
                 frozen_dit_verified=True,mode='single_frame_decoder_ablation',world_size=WORLD,rank=RANK,
                 effective_batch=WORLD*accumulation)
        if WORLD > 1:
            values=torch.tensor([totals[n] for n in arms],device=device)
            dist.all_reduce(values)
            values.div_(WORLD)
            row['loss']={n:float(values[i]) for i,n in enumerate(arms)}
        atomic(out/'status.json',dict(status='training',**row))
        with (out/f'train_rank{RANK}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if RANK==0:print(json.dumps(row),flush=True)
        if step%50==0 or step==steps or (out/'STOP').exists():
            if WORLD>1:dist.barrier()
            if RANK==0:
                if not args.smoke:validate(step)
                state=dict(step=step,plan_sha256=hashlib.sha256((P/'plan.json').read_bytes()).hexdigest(),
                           arms={n:a.trainable_state() for n,a in arms.items()},
                           optimizers={n:o.state_dict() for n,o in opts.items()},world_size=WORLD)
                tmp=checkpoint.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(checkpoint)
                if step%500==0:os.link(checkpoint,out/f'checkpoint-step-{step}.pt')
            if WORLD>1:dist.barrier()
        if (out/'STOP').exists():break
    atomic(out/'complete.json',dict(step=step,smoke=args.smoke,passed=True))
    if WORLD>1:dist.destroy_process_group()


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        atomic(P/'last_error.json',dict(time=time.time(),error=traceback.format_exc()))
        raise
