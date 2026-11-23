"""Wan2.1 I2V-14B adapted to DVD-style deterministic RGB-to-depth regression."""
import json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from peft import LoraConfig, inject_adapter_in_model
from diffsynth.models.model_manager import ModelManager
from diffsynth.pipelines.wan_video_new_determine import model_fn_wan_video

ROOT = Path(__file__).resolve().parent

class DepthModel(nn.Module):
    def __init__(self, plan, device, dino=False):
        super().__init__()
        self.plan=plan; self.device=device; self.with_dino=dino
        base=Path(plan['bf16_model'])
        index=json.loads((base/'diffusion_pytorch_model.safetensors.index.json').read_text())
        manager=ModelManager()
        manager.load_model([str(base/x) for x in sorted(set(index['weight_map'].values()))],device='cpu',torch_dtype=torch.bfloat16)
        self.dit=manager.fetch_model('wan_video_dit')
        assert self.dit is not None and self.dit.has_image_input
        assert self.dit.patch_embedding.in_channels==36 and self.dit.dim==5120
        manager.load_model(str(Path(plan['base_model'])/'Wan2.1_VAE.pth'),device='cpu',torch_dtype=torch.bfloat16)
        self.vae=manager.fetch_model('wan_video_vae')
        manager.load_model(str(Path(plan['base_model'])/'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth'),device='cpu',torch_dtype=torch.bfloat16)
        self.clip=manager.fetch_model('wan_video_image_encoder')
        assert self.vae is not None and self.clip is not None
        self.requires_grad_(False)
        torch.manual_seed(plan['seed'])
        self.dit=inject_adapter_in_model(LoraConfig(r=plan['lora_rank'],lora_alpha=plan['lora_rank'],target_modules=['q','k','v','o','ffn.0','ffn.2'],init_lora_weights=True),self.dit)
        self.dino=None; self.context=None; self.bypass_dino=False
        if dino:
            from transformers import Dinov2Model
            self.dino=Dinov2Model.from_pretrained(plan['dino_weights'],local_files_only=True).to(dtype=torch.bfloat16).eval().requires_grad_(False)
            self.adapters=nn.ModuleList([nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU(),nn.Linear(128,5120)) for _ in plan['dino_blocks']]).to(dtype=torch.bfloat16)
            for a in self.adapters:
                nn.init.zeros_(a[-1].weight);nn.init.zeros_(a[-1].bias)
            for i,block in enumerate(plan['dino_blocks']):
                def hook(module,args,output,index=i):
                    if self.bypass_dino:return output
                    assert self.context is not None
                    assert output.shape[:2]==self.context.shape[:2]
                    return output+self.adapters[index](self.context)
                self.dit.blocks[block].register_forward_hook(hook)
        self.to(device=device,dtype=torch.bfloat16);self.eval()
        for name,p in self.named_parameters():
            assert not p.requires_grad or 'lora_' in name or name.startswith('adapters.'),name

    @torch.no_grad()
    def encode_rgb(self,rgb):
        z=self.vae.encode((rgb.permute(0,2,1,3,4)*2-1).to(torch.bfloat16),device=self.device)
        clip=self.clip.encode_image([(rgb[:,0]*2-1).to(torch.bfloat16)]).detach()
        if self.dino is not None:
            b,t,_,h,w=rgb.shape
            mean=torch.tensor([.485,.456,.406],device=self.device).view(1,3,1,1)
            std=torch.tensor([.229,.224,.225],device=self.device).view(1,3,1,1)
            fs=[]
            for frame in rgb.reshape(b*t,3,h,w).split(4):
                x=F.pad(frame,(0,(-w)%14,0,(-h)%14),mode='replicate')
                f=self.dino(((x-mean)/std).to(torch.bfloat16)).last_hidden_state[:,1:]
                f=f.transpose(1,2).reshape(len(frame),1024,x.shape[-2]//14,x.shape[-1]//14)
                fs.append(F.interpolate(f.float(),size=(z.shape[-2]//2,z.shape[-1]//2),mode='bilinear',align_corners=False).to(torch.bfloat16))
            f=torch.cat(fs).reshape(b,t,1024,z.shape[-2]//2,z.shape[-1]//2)
            temporal=torch.stack([f[:,0]]+[f[:,j:j+4].mean(1) for j in range(1,t,4)],dim=1)
            assert temporal.shape[1]==z.shape[2]
            self.context=temporal.permute(0,1,3,4,2).reshape(b,-1,1024).detach()
        return z.detach(),clip

    @torch.no_grad()
    def encode_depth(self,target):
        return self.vae.encode((target.permute(0,2,1,3,4)*2-1).to(torch.bfloat16),device=self.device).detach()

    def predict(self,z,clip,checkpointing=True):
        # Known RGB is the regression input and the I2V observed-video condition.
        # All RGB views are observed; the target depth is NEVER part of y/CLIP/DINO.
        mask=torch.ones((z.shape[0],4,*z.shape[2:]),device=z.device,dtype=z.dtype)
        y=torch.cat([mask,z],dim=1)
        return model_fn_wan_video(dit=self.dit,latents=z,y=y,clip_feature=clip,
            context=torch.zeros((z.shape[0],512,4096),device=z.device,dtype=z.dtype),
            timestep=torch.full((z.shape[0],),500,device=z.device,dtype=z.dtype),
            use_gradient_checkpointing=checkpointing)

    def trainable_state(self):
        return {n:p.detach().cpu() for n,p in self.named_parameters() if p.requires_grad}

    def load_trainable(self,state):
        names={n for n,p in self.named_parameters() if p.requires_grad}
        assert set(state)==names,(names-set(state),set(state)-names)
        own=dict(self.named_parameters())
        with torch.no_grad():
            for name,value in state.items():own[name].copy_(value)
