import argparse,json,time
from pathlib import Path
import numpy as np
import torch,torch_npu
from pid_depth import build_pretrained
from depth_core import depth_loss
r=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--mode',required=True,choices=['depth','residual']);ap.add_argument('--microbatch',type=int,default=1);ap.add_argument('--reserve-gb',type=int,default=0);a=ap.parse_args()
torch.set_num_threads(4);torch.manual_seed(42);torch.npu.set_device(0);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
model=build_pretrained(a.mode).to('npu:0').train()
cached=torch.load(r/'fixed_depth_prompt.pt',map_location='cpu',weights_only=True)
text=cached['embedding'].to('npu:0',dtype=torch.bfloat16).expand(a.microbatch,-1,-1);mask=cached['mask'].to('npu:0').expand(a.microbatch,-1)
with np.load(r/'real_batch_probe.npz') as f:
 def tensor(name):return torch.from_numpy(np.array(f[name],copy=True))[None].repeat(a.microbatch,*([1]*f[name].ndim)).to('npu:0')
 rgb=tensor('rgb');depth=tensor('depth');valid=tensor('valid');k=tensor('K');latent=tensor('predicted_latent').to(torch.bfloat16);coarse=tensor('coarse_log_proxy')
reservation=torch.empty(a.reserve_gb*1024**3,dtype=torch.uint8,device='npu:0') if a.reserve_gb else None
opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-5,foreach=False)
before=model.net.final_layer.linear.weight.detach().clone();start=time.time()
with torch.autocast('npu',dtype=torch.bfloat16):prediction=model(rgb,latent,text,mask,coarse)
losses=depth_loss(prediction,depth,valid,k,torch.Generator().manual_seed(9));losses['total'].backward()
finite=all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters());assert finite
norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False);assert torch.isfinite(norm)
opt.step();torch.npu.synchronize();update=float((model.net.final_layer.linear.weight-before).abs().max());assert update>0
# Cached-padding invariance: padded text must not alter image output.
model.eval()
with torch.no_grad(),torch.autocast('npu',dtype=torch.bfloat16):
 output=model(rgb,latent,text,mask,coarse)
 padded=torch.cat([text,torch.randn(a.microbatch,3,2304,device='npu:0',dtype=torch.bfloat16)],dim=1)
 pmask=torch.cat([mask,torch.zeros(a.microbatch,3,device='npu:0',dtype=mask.dtype)],dim=1)
 output2=model(rgb,latent,padded,pmask,coarse)
error=float((output-output2).abs().max());assert error<1e-5
report=dict(status='passed',mode=a.mode,real_training_sample='tartanair first-stage acceptance sample',resolution=[384,672],source_step=2500,optimizer_step=1,losses={k:float(v.detach()) for k,v in losses.items()},finite_gradients=True,head_update_max=update,padding_invariance_max_error=error,seconds=time.time()-start,peak_allocated_gb=torch.npu.max_memory_allocated()/1024**3,formal_ablation_training=False,microbatch=a.microbatch,reserved_gb_for_frozen_prior_and_DDP=a.reserve_gb)
(r/(f'real_probe_{a.mode}.json' if a.microbatch==1 else f'batch_probe_{a.microbatch}.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
