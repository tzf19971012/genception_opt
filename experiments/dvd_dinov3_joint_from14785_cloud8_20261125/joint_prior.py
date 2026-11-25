"""Frozen DVD+DINO first stage, with direct predicted latent and optional decoded prior."""
import json,sys
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path('/mnt/sfs_turbo/DVD')
DEFAULT_SOURCE=ROOT/'experiments/dino_fourdata_to2500_20261116/training/checkpoint-step-2500/trainer.pt'

class FrozenDVDPrior(nn.Module):
    def __init__(self,checkpoint=DEFAULT_SOURCE,device='npu:0'):
        super().__init__();self.device=torch.device(device);self.context=None
        sys.path.insert(0,str(ROOT))
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
        from diffsynth.pipelines.wan_video_new_determine import ModelConfig
        from examples.wanvideo.model_training.WanTrainingModule import WanTrainingModule
        from transformers import DINOv3ViTModel
        native=ModelConfig.download_if_necessary
        def local_only(instance,*args,**kwargs):
            if instance.path is None and instance.origin_file_pattern=='google/*':
                instance.path=str(ROOT);return
            return native(instance,*args,**kwargs)
        ModelConfig.download_if_necessary=local_only
        cfg=OmegaConf.load(ROOT/'ckpt/model_config.yaml')
        base=Path('/mnt/sfs_turbo/t00845730/wan21/Wan-AI/Wan2.1-T2V-1.3B')
        try:
            model=WanTrainingModule(args=cfg,accelerator=SimpleNamespace(print=lambda *a,**k:None),
                model_paths=json.dumps([str(base/'diffusion_pytorch_model.safetensors'),str(base/'Wan2.1_VAE.pth')]),
                trainable_models=None,lora_rank=cfg.lora_rank,lora_base_model=cfg.lora_base_model,
                use_gradient_checkpointing=False)
        finally:
            ModelConfig.download_if_necessary=native
        state=load_file(str(ROOT/'ckpt/dvd_1.1.safetensors'),device='cpu')
        model.pipe.dit.load_state_dict({k.removeprefix('pipe.dit.'):v for k,v in state.items() if k.startswith('pipe.dit.')},strict=True)
        del state
        adapters=nn.ModuleList([nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU(),nn.Linear(128,1536)) for _ in range(3)])
        model.pipe.dit.add_module('dino_adapters',adapters)
        # Prefer portable trainable-only export; never deserialize optimizer just to infer.
        payload=torch.load(str(checkpoint),map_location='cpu',weights_only=False,mmap=True)
        state=payload['trainable']
        expected={n for n,_ in model.named_parameters() if 'lora_' in n or 'dino_adapters' in n}
        if set(state)!=expected:raise ValueError('source checkpoint trainable coverage mismatch')
        missing,unexpected=model.load_state_dict(state,strict=False)
        if unexpected or expected.intersection(missing):raise ValueError('source checkpoint load mismatch')
        self.source_step=payload['step'];del state,payload
        self.model=model.to(device,dtype=torch.bfloat16).eval().requires_grad_(False)
        self.dino=DINOv3ViTModel.from_pretrained(ROOT/'pretrained/dinov3_vitl16_lvd1689m',local_files_only=True,attn_implementation='eager').to(device,dtype=torch.bfloat16).eval().requires_grad_(False)
        self.handles=[]
        for i,block in enumerate((9,19,29)):
            def inject(module,inputs,output,index=i):
                return output+adapters[index](self.context)
            self.handles.append(model.pipe.dit.blocks[block].register_forward_hook(inject))
        self.eval().requires_grad_(False)
        for n,v in self.model.pipe.dit.named_parameters():
            if "lora_" in n:v.data=v.data.float();v.requires_grad_(True)
    def train(self,mode=True):
        # Calling parent.train() must never unfreeze/dropout-enable the prior.
        super().train(False);return self
    def forward(self,rgb,decode=False,return_inverse=False):
        from depth_core import coarse_inverse_proxy
        b,c,h,w=rgb.shape
        if c!=3 or h%16 or w%16:raise ValueError('expected RGB B,3,H,W divisible by 16')
        inp=(rgb[:,:,None]*2-1).to(torch.bfloat16)
        z=self.model.pipe.vae.encode(inp,device=self.device)
        ph,pw=(-h)%16,(-w)%16
        x=F.pad(rgb,(0,pw,0,ph),mode='replicate')
        mean=rgb.new_tensor([.485,.456,.406])[None,:,None,None]
        std=rgb.new_tensor([.229,.224,.225])[None,:,None,None]
        features=self.dino(((x-mean)/std).to(torch.bfloat16)).last_hidden_state[:,5:]
        features=features.reshape(b,(h+ph)//16,(w+pw)//16,1024).permute(0,3,1,2)
        self.context=F.interpolate(features.float(),size=(z.shape[-2]//2,z.shape[-1]//2),mode='bilinear',align_corners=False).flatten(2).transpose(1,2).to(torch.bfloat16)
        try:
            predicted=self.model.pipe.model_fn(dit=self.model.pipe.dit,latents=z,
                context=torch.zeros(b,512,4096,device=self.device,dtype=torch.bfloat16),
                timestep=torch.full((1,),500,device=self.device,dtype=torch.bfloat16),
                use_gradient_checkpointing=torch.is_grad_enabled())
        finally:
            if not torch.is_grad_enabled():self.context=None
        if predicted.shape[2]!=1:raise ValueError('phase-two currently supports single images')
        baseline=None
        if decode:
            decoded=self.model.pipe.vae.decode(predicted,device=self.device)
            inverse=((decoded.float().clamp(-1,1)+1)*.5).mean(1)[:,0:1]
            baseline=coarse_inverse_proxy(inverse)
        if return_inverse:
            if not decode:raise ValueError("return_inverse requires decode")
            return predicted[:,:,0],baseline,inverse
        return predicted[:,:,0],baseline
