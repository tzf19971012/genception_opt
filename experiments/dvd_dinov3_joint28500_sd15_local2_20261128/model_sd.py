import torch
from torch import nn
from diffusers import UNet2DConditionModel,AutoencoderKL
from transformers import CLIPTokenizer,CLIPTextModel
PRE='/mnt/sfs_turbo/DVD/pretrained/sd15_image_refiner'
class Refiner(nn.Module):
 def __init__(self,device):
  super().__init__()
  self.vae=AutoencoderKL.from_pretrained(PRE,subfolder='vae',variant='fp16',torch_dtype=torch.bfloat16,local_files_only=True).to(device).eval().requires_grad_(False)
  self.unet=UNet2DConditionModel.from_pretrained(PRE,subfolder='unet',variant='fp16',torch_dtype=torch.float32,local_files_only=True)
  original=self.unet.conv_in
  replacement=nn.Conv2d(8,original.out_channels,original.kernel_size,padding=original.padding)
  with torch.no_grad():
   replacement.weight.zero_();replacement.weight[:,:4].copy_(original.weight);replacement.bias.copy_(original.bias)
  self.unet.conv_in=replacement;self.unet.register_to_config(in_channels=8)
  assert self.unet.conv_out.weight.abs().max()>0
  nn.init.zeros_(self.unet.conv_out.weight);nn.init.zeros_(self.unet.conv_out.bias)
  self.unet.enable_gradient_checkpointing();self.unet.to(device)
  tok=CLIPTokenizer.from_pretrained(PRE,subfolder='tokenizer',local_files_only=True)
  text=CLIPTextModel.from_pretrained(PRE,subfolder='text_encoder',variant='fp16',torch_dtype=torch.bfloat16,local_files_only=True).to(device).eval().requires_grad_(False)
  with torch.no_grad():emb=text(tok('',padding='max_length',max_length=tok.model_max_length,return_tensors='pt').input_ids.to(device))[0]
  self.register_buffer('empty_text',emb);del text
  self.head=self.unet.conv_out
  import os
  self.use_dino=os.environ.get('SD_ARM')=='dino'
  self.dino_projection=nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,768)) if self.use_dino else None
  if self.dino_projection is not None:self.dino_projection.to(device)
 def train(self,mode=True):
  super().train(mode);self.vae.eval();return self
 def forward(self,rgb,coarse,dino_features=None):
  with torch.autocast('npu',dtype=torch.bfloat16):
   with torch.no_grad():
    zrgb=self.vae.encode((rgb*2-1).to(torch.bfloat16)).latent_dist.mode()*self.vae.config.scaling_factor
    z=self.vae.encode(coarse.expand(-1,3,-1,-1).to(torch.bfloat16)).latent_dist.mode()*self.vae.config.scaling_factor
    reference=self.vae.decode(z/self.vae.config.scaling_factor).sample.float().mean(1,keepdim=True)
   context=self.empty_text.expand(rgb.shape[0],-1,-1)
   if self.use_dino:
    assert dino_features is not None and dino_features.shape[1:]==(448,1024)
    context=torch.cat([context,self.dino_projection(dino_features.detach()).to(context.dtype)],1)
   delta=self.unet(torch.cat([z,zrgb],1),torch.tensor(500,device=rgb.device),encoder_hidden_states=context).sample
   decoded=self.vae.decode((z+delta)/self.vae.config.scaling_factor).sample.float().mean(1,keepdim=True)
  return coarse+(decoded-reference)
