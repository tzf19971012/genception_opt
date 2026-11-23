"""DVD+DINO single-image low-resolution adaptation; original LoRA and latent objective."""
import sys,json,zipfile
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path('/mnt/sfs_turbo/DVD')
SOURCE=ROOT/'experiments/dvd_dino_pid_decoder_20261117/frozen_prior_step2500.pt'
class LowResolutionDVD(nn.Module):
 def __init__(self,device):
  super().__init__();self.device=torch.device(device);sys.path.insert(0,str(ROOT))
  from omegaconf import OmegaConf
  from safetensors.torch import load_file
  from diffsynth.pipelines.wan_video_new_determine import ModelConfig
  from examples.wanvideo.model_training.WanTrainingModule import WanTrainingModule
  from transformers import Dinov2Model
  original=ModelConfig.download_if_necessary
  def local_only(instance,*args,**kwargs):
   if instance.path is None and instance.origin_file_pattern=='google/*':instance.path=str(ROOT);return
   return original(instance,*args,**kwargs)
  ModelConfig.download_if_necessary=local_only
  cfg=OmegaConf.load(ROOT/'ckpt/model_config.yaml');base=Path('/mnt/sfs_turbo/t00845730/wan21/Wan-AI/Wan2.1-T2V-1.3B')
  try:
   model=WanTrainingModule(args=cfg,accelerator=SimpleNamespace(print=lambda *a,**k:None),model_paths=json.dumps([str(base/'diffusion_pytorch_model.safetensors'),str(base/'Wan2.1_VAE.pth')]),trainable_models=None,lora_rank=cfg.lora_rank,lora_base_model=cfg.lora_base_model,use_gradient_checkpointing=True)
  finally:ModelConfig.download_if_necessary=original
  sd=load_file(str(ROOT/'ckpt/dvd_1.1.safetensors'),device='cpu');model.pipe.dit.load_state_dict({k.removeprefix('pipe.dit.'):v for k,v in sd.items() if k.startswith('pipe.dit.')},strict=True);del sd
  adapters=nn.ModuleList([nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU(),nn.Linear(128,1536)) for _ in range(3)]);model.pipe.dit.add_module('dino_adapters',adapters)
  payload=torch.load(SOURCE,map_location='cpu',weights_only=False,mmap=zipfile.is_zipfile(SOURCE));expected={n for n,_ in model.named_parameters() if 'lora_' in n or 'dino_adapters' in n};assert set(payload['trainable'])==expected
  missing,unexpected=model.load_state_dict(payload['trainable'],strict=False);assert not unexpected and not expected.intersection(missing);assert payload['step']==2500
  self.source_step=payload['step'];del payload
  # Keep LoRA unmerged so the original rank512 parameters remain trainable.
  self.model=model.to(device,dtype=torch.bfloat16).requires_grad_(False)
  for n,p in self.model.named_parameters():
   if n in expected:p.requires_grad_(True)
  self.trainable_names=sorted(expected)
  self.dino=Dinov2Model.from_pretrained(ROOT/'experiments/dino_fourdata_cloud8_20261114/dino_weights',local_files_only=True).to(device,dtype=torch.bfloat16).eval().requires_grad_(False)
  self.context=None;self.handles=[]
  for i,block in enumerate((9,19,29)):
   def inject(module,inputs,output,index=i):return output+adapters[index](self.context)
   self.handles.append(model.pipe.dit.blocks[block].register_forward_hook(inject))
  self.train()
 def train(self,mode=True):
  super().train(mode)
  if hasattr(self,'dino'):self.dino.eval()
  if hasattr(self,'model'):self.model.pipe.vae.eval()
  return self
 @torch.no_grad()
 def encode_target(self,score):
  target=score[:,None,None].repeat(1,3,1,1,1).to(torch.bfloat16)
  return self.model.pipe.vae.encode(target,device=self.device)
 def forward(self,rgb):
  b,c,h,w=rgb.shape;assert c==3 and h%16==0 and w%16==0
  with torch.no_grad():
   z=self.model.pipe.vae.encode((rgb[:,:,None]*2-1).to(torch.bfloat16),device=self.device)
   ph,pw=(-h)%14,(-w)%14;x=F.pad(rgb,(0,pw,0,ph),mode='replicate');mean=rgb.new_tensor([.485,.456,.406])[None,:,None,None];std=rgb.new_tensor([.229,.224,.225])[None,:,None,None]
   features=self.dino(((x-mean)/std).to(torch.bfloat16)).last_hidden_state[:,1:];features=features.reshape(b,(h+ph)//14,(w+pw)//14,1024).permute(0,3,1,2)
   self.context=F.interpolate(features.float(),size=(z.shape[-2]//2,z.shape[-1]//2),mode='bilinear',align_corners=False).flatten(2).transpose(1,2).to(torch.bfloat16)
  # Retain detached context through backward: checkpoint recomputation needs it.
  prediction=self.model.pipe.model_fn(dit=self.model.pipe.dit,latents=z,context=torch.zeros(b,512,4096,device=self.device,dtype=torch.bfloat16),timestep=torch.full((1,),500,device=self.device,dtype=torch.bfloat16),use_gradient_checkpointing=self.training)
  return prediction
 @torch.no_grad()
 def inverse_depth(self,rgb):
  prediction=self(rgb);decoded=self.model.pipe.vae.decode(prediction,device=self.device)
  return ((decoded.float().clamp(-1,1)+1)*.5).mean(1)[:,0:1]
 def trainable_state(self):return {n:p.detach().cpu() for n,p in self.model.named_parameters() if p.requires_grad}
 def load_trainable(self,state):
  assert set(state)==set(self.trainable_names);missing,unexpected=self.model.load_state_dict(state,strict=False);assert not unexpected and not set(self.trainable_names).intersection(missing)
