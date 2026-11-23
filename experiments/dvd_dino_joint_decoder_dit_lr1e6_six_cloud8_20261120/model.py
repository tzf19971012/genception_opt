import copy
import torch
from torch import nn
class DecoderOnly(nn.Module):
 def __init__(self,prior):
  super().__init__()
  from diffsynth.models.wan_video_vae import count_conv3d
  vae=prior.model.pipe.vae
  self.baseline_decoder=copy.deepcopy(vae.model.decoder).eval().requires_grad_(False)
  self.decoder=vae.model.decoder.float().requires_grad_(True)
  object.__setattr__(self,'_post_quant',vae.model.conv2)
  self.register_buffer('latent_mean',vae.scale[0].detach().clone().to(prior.device));self.register_buffer('latent_inv_std',vae.scale[1].detach().clone().to(prior.device))
  self.cache_slots=count_conv3d(self.decoder)
 def train(self,mode=True):
  super().train(mode)
  if hasattr(self,'baseline_decoder'):self.baseline_decoder.eval()
  return self
 def forward(self,latent,baseline=False,clamp=False,rgb_input=False):
  if rgb_input:latent,_=self.joint_prior(latent,decode=False)
  # Exact original T1 VAE decode, with a fresh local causal cache and no persistent graph references.
  assert latent.ndim==4 and latent.shape[1]==16
  with torch.set_grad_enabled(torch.is_grad_enabled() and latent.requires_grad):
   z=latent[:,:,None].to(torch.bfloat16);z=z/self.latent_inv_std.to(z).view(1,16,1,1,1)+self.latent_mean.to(z).view(1,16,1,1,1);x=self._post_quant(z)
  decoder=self.baseline_decoder if baseline else self.decoder
  cache=[None]*self.cache_slots
  with torch.autocast('npu',dtype=torch.bfloat16,enabled=not baseline):raw=decoder(x,feat_cache=cache,feat_idx=[0])
  assert raw.shape[2]==1
  if clamp:raw=raw.float().clamp(-1,1)
  score=raw.float().mean(1)[:,0:1]
  return score
