import os,sys,time,json,traceback
from pathlib import Path
P=Path(__file__).parent;ROOT=Path('/mnt/sfs_turbo/DVD');sys.path.insert(0,str(ROOT))
while not (P/'dino_download_status.json').exists() or json.loads((P/'dino_download_status.json').read_text()).get('status')!='complete':time.sleep(10)
import torch,torch_npu
from torch_npu.contrib import transfer_to_npu
import torch.nn.functional as F
from torch import nn
import numpy as np
from transformers import Dinov2Model
from accelerate import Accelerator
from omegaconf import OmegaConf
from safetensors.torch import load_file
from diffsynth.pipelines.wan_video_new_determine import ModelConfig
from examples.wanvideo.model_training.WanTrainingModule import WanTrainingModule

def save(d):
 p=P/'preflight_status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
try:
 save(dict(status='loading',pid=os.getpid()));torch.set_num_threads(4);torch.manual_seed(42);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False;torch.npu.set_per_process_memory_fraction(.45)
 native=ModelConfig.download_if_necessary
 def local(self,*a,**kw):
  if self.path is None and self.origin_file_pattern=='google/*':self.path=str(ROOT);return
  return native(self,*a,**kw)
 ModelConfig.download_if_necessary=local
 args=OmegaConf.load(ROOT/'ckpt/model_config.yaml');args.train_all=False;base=Path('/mnt/sfs_turbo/t00845730/wan21/Wan-AI/Wan2.1-T2V-1.3B')
 model=WanTrainingModule(args=args,accelerator=Accelerator(),model_paths=json.dumps([str(base/'diffusion_pytorch_model.safetensors'),str(base/'Wan2.1_VAE.pth')]),trainable_models=None,lora_rank=args.lora_rank,lora_base_model='dit',use_gradient_checkpointing=True)
 sd=load_file(ROOT/'ckpt/dvd_1.1.safetensors');sd={k.removeprefix('pipe.dit.'):v for k,v in sd.items() if k.startswith('pipe.dit.')};matched=str(model.pipe.dit.load_state_dict(sd,strict=True));del sd
 model.to('npu:0');model.eval();model.requires_grad_(False)
 dino=Dinov2Model.from_pretrained(P/'dino_weights',local_files_only=True).to('npu:0',dtype=torch.bfloat16).eval().requires_grad_(False)
 manifest=Path('/mnt/sfs_turbo/t00845730/rgbd_video_gen_gae/reports/decoder_pure_vae_re10k_vkitti_20261113/vkitti_groups.json');g=json.loads(manifest.read_text())['train'][0]
 with np.load(g['files'][0]) as cache:rgb=torch.from_numpy(cache['rgb'].copy()).permute(2,0,1)[None].float()/255;depth=torch.from_numpy(cache['depth'].copy())[None,None].float()
 rgb=F.interpolate(rgb,(192,320),mode='bilinear',align_corners=False).to('npu:0');depth=F.interpolate(depth,(192,320),mode='nearest').to('npu:0');valid=depth>0;disp=torch.where(valid,1/depth.clamp_min(1e-4),0);lo=torch.quantile(disp[valid].float(),.02);hi=torch.quantile(disp[valid].float(),.98);target=((disp-lo)/(hi-lo).clamp_min(1e-6)).clamp(0,1).repeat(1,3,1,1)
 with torch.no_grad():
  z=model.pipe.vae.encode((rgb*2-1)[:,:,None].to(torch.bfloat16),device='npu:0');gt=model.pipe.vae.encode((target*2-1)[:,:,None].to(torch.bfloat16),device='npu:0')
  padded=F.pad(rgb,(0,2,0,4),mode='replicate');mean=torch.tensor([.485,.456,.406],device='npu:0')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='npu:0')[None,:,None,None];feat=dino(((padded-mean)/std).to(torch.bfloat16)).last_hidden_state[:,1:];feat=feat.reshape(1,14,23,1024).permute(0,3,1,2);feat=F.interpolate(feat.float(),size=(12,20),mode='bilinear',align_corners=False).flatten(2).transpose(1,2).to(torch.bfloat16).detach()
 def forward():return model.pipe.model_fn(dit=model.pipe.dit,latents=z,context=torch.zeros((1,512,4096),device='npu:0',dtype=torch.bfloat16),timestep=torch.full((1,),500,device='npu:0',dtype=torch.bfloat16),use_gradient_checkpointing=True)
 with torch.no_grad():reference=forward().detach().clone()
 adapters=nn.ModuleList([nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU(),nn.Linear(128,1536)) for _ in range(3)]).to('npu:0',dtype=torch.bfloat16)
 for m in adapters:nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias)
 model.pipe.dit.add_module('dino_adapters',adapters)
 handles=[]
 for i,block in enumerate([9,19,29]):
  def hook(module,inputs,output,index=i):return output+adapters[index](feat)
  handles.append(model.pipe.dit.blocks[block].register_forward_hook(hook))
 with torch.no_grad():zero=forward();zero_error=float((reference-zero).abs().max().cpu());assert zero_error==0,zero_error
 model.set_training_param()
 for param in adapters.parameters():param.requires_grad_(True)
 assert all(p.requires_grad for p in adapters.parameters()) and not any(p.requires_grad for p in dino.parameters()) and not any(p.requires_grad for p in model.pipe.vae.parameters())
 opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5);pred=forward();loss=F.mse_loss(pred.float(),gt.float());assert torch.isfinite(loss);loss.backward()
 ag=sum(float(m[-1].weight.grad.float().norm().cpu()) for m in adapters);lg=sum(float(p.grad.float().norm().cpu()) for n,p in model.named_parameters() if 'lora_' in n and p.grad is not None);assert ag>0 and lg>0;assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None);assert all(p.grad is None for p in dino.parameters());torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1);opt.step()
 save(dict(status='passed',pid=os.getpid(),checkpoint='dvd_1.1.safetensors',strict_load=matched,zero_initialization_max_error=zero_error,loss=float(loss.detach().cpu()),adapter_output_grad_norm=ag,lora_grad_norm=lg,frozen_dino_no_grad=True,vae_frozen=True,merged_lora=False,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),peak_allocated_gib=torch.npu.max_memory_allocated()/2**30,scope='one image192x320 VKITTI supervised latent-MSE optimizer-step smoke test; not full training and not a DINO benefit test; video temporal alignment still pending'))
except Exception:
 save(dict(status='failed',error=traceback.format_exc()));raise
