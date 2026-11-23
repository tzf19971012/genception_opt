import sys,json,random,time
from pathlib import Path
import torch
import torch_npu
from dvd_prior import FrozenDVDPrior
from training_data import load,BASE,manifest
from depth_core import encode_depth

torch.set_num_threads(4);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False;torch.npu.set_device(0)
root=Path(__file__).resolve().parent
prior=FrozenDVDPrior(root/'frozen_prior_step2500.pt')
record=dict(id='tartanair/'+manifest(str(BASE/'tartanair_manifest.json'))[0]['id'],domain='tartanair',source_manifest=str(BASE/'tartanair_manifest.json'),source_index=0)
data=load(record,random.Random(42),384,672)
rgb=data['rgb'][None].to('npu:0');start=time.time()
latent,coarse,inverse=prior(rgb,decode=True,return_inverse=True)
assert latent.shape==(1,16,48,84),latent.shape
assert coarse.shape==(1,1,384,672)
assert all(torch.isfinite(t).all() for t in (latent,coarse,inverse))
assert all(not p.requires_grad and p.grad is None for p in prior.parameters())
np=__import__('numpy')
np.savez_compressed(root/'real_batch_probe.npz',rgb=data['rgb'].numpy(),depth=data['depth'].numpy(),valid=data['valid'].numpy(),K=data['K'].numpy(),predicted_latent=latent[0].float().cpu().numpy(),coarse_log_proxy=coarse[0].cpu().numpy(),source_checkpoint=str(root/'frozen_prior_step2500.pt'))
result=dict(status='passed',source_step=prior.source_step,dataset='tartanair',sample=data['info'],resolution=[384,672],latent_shape=list(latent.shape),frozen_first_stage=True,finite=True,seconds=time.time()-start)
(root/'prior_acceptance.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
