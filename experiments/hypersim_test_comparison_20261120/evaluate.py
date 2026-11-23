import os,sys,json,time,traceback
from pathlib import Path
ROOT=Path('/mnt/sfs_turbo/DVD');sys.path.insert(0,str(ROOT))
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',default='');ap.add_argument('--original',action='store_true');ap.add_argument('--dataset',choices=['Hypersim'],required=True);ap.add_argument('--step',type=int,required=True);ap.add_argument('--output',required=True);ap.add_argument('--limit',type=int,default=0);cli=ap.parse_args();P=Path(cli.output);P.mkdir(parents=True,exist_ok=True)
EXP=ROOT/'experiments/dino_v11_resume_20261113'
import torch,torch_npu
from torch_npu.contrib import transfer_to_npu
import numpy as np
from PIL import Image
import torch.nn.functional as F
from omegaconf import OmegaConf
from types import SimpleNamespace
from transformers import Dinov2Model
from torch import nn
from safetensors.torch import load_file
from diffsynth.pipelines.wan_video_new_determine import ModelConfig
from examples.wanvideo.model_training.WanTrainingModule import WanTrainingModule

def save(name,x):
 p=P/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
try:
 torch.set_num_threads(4);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False;torch.npu.set_per_process_memory_fraction(.7)
 # Text encoder/tokenizer are unused by official DVD: it supplies zero context.
 native=ModelConfig.download_if_necessary
 def local_only(self,*args,**kwargs):
  if self.path is None and self.origin_file_pattern=='google/*':self.path=str(ROOT);return
  return native(self,*args,**kwargs)
 ModelConfig.download_if_necessary=local_only
 args=OmegaConf.load(ROOT/'ckpt/model_config.yaml');base=Path('/mnt/sfs_turbo/t00845730/wan21/Wan-AI/Wan2.1-T2V-1.3B')
 save('status.json',dict(status='loading',pid=os.getpid(),checkpoint='dvd_1.1.safetensors'))
 model=WanTrainingModule(args=args,accelerator=SimpleNamespace(print=print),model_paths=json.dumps([str(base/'diffusion_pytorch_model.safetensors'),str(base/'Wan2.1_VAE.pth')]),trainable_models=None,lora_rank=args.lora_rank,lora_base_model=args.lora_base_model,use_gradient_checkpointing=False)
 sd=load_file(ROOT/'ckpt/dvd_1.1.safetensors',device='cpu');sd={k.replace('pipe.dit.',''):v for k,v in sd.items() if k.startswith('pipe.dit.')};result=model.pipe.dit.load_state_dict(sd,strict=True);del sd
 if not cli.original:
  adapters=nn.ModuleList([nn.Sequential(nn.LayerNorm(1024),nn.Linear(1024,128),nn.GELU(),nn.Linear(128,1536)) for _ in range(3)])
  model.pipe.dit.add_module('dino_adapters',adapters)
  state=torch.load(cli.checkpoint,map_location='cpu',weights_only=False,mmap=True);assert state['step']==cli.step
  trained=state['trainable'];expected={n for n,p in model.named_parameters() if 'lora_' in n or 'dino_adapters' in n};assert set(trained)==expected
  missing,unexpected=model.load_state_dict(trained,strict=False);assert not unexpected and not(expected&set(missing));del trained,state
  model.merge_lora_layer();model.to('npu:0');model.eval();model.requires_grad_(False)
  dino=Dinov2Model.from_pretrained(EXP/'dino_weights',local_files_only=True).to('npu:0',dtype=torch.bfloat16).eval().requires_grad_(False);adapters.to('npu:0',dtype=torch.bfloat16);ctx=None
  for i,block in enumerate([9,19,29]):
   def hook(module,inputs,output,index=i):return output+adapters[index](ctx)
   model.pipe.dit.blocks[block].register_forward_hook(hook)
 else:
  model.merge_lora_layer();model.to('npu:0');model.eval();model.requires_grad_(False)
 @torch.no_grad()
 def set_context(inp):
  global ctx
  rgb=inp[:,0];h,w=rgb.shape[-2:];ph,pw=(-h)%14,(-w)%14;rgb=F.pad(rgb,(0,pw,0,ph),mode='replicate');mean=torch.tensor([.485,.456,.406],device='npu:0')[None,:,None,None];std=torch.tensor([.229,.224,.225],device='npu:0')[None,:,None,None]
  f=dino(((rgb-mean)/std).to(torch.bfloat16)).last_hidden_state[:,1:];f=f.reshape(1,(h+ph)//14,(w+pw)//14,1024).permute(0,3,1,2);ctx=F.interpolate(f.float(),size=(h//16,w//16),mode='bilinear',align_corners=False).flatten(2).transpose(1,2).to(torch.bfloat16)
 manifest={'samples':json.loads((Path(__file__).parent/'selected200.json').read_text()),'source_count':7690}
 samples=manifest['samples'];lookup={str(i):x for i,x in enumerate(samples)};selected=list(lookup);max_depth=80
 save('protocol.json',dict(dataset=cli.dataset,sample_count=len(selected),source_count=manifest['source_count'],seed=42,variant='original_dvd11' if cli.original else 'dvd11_dino',step=cli.step,checkpoint=cli.checkpoint,input_size=[480,640],frames=1,max_depth=max_depth,alignment='per-image least-squares affine disparity; same for every model',data='MoGe processed RGB/sensor depth; full available index sample subset; not paper protocol reproduction',selection='test report only; not used to choose checkpoints'))
 rows=[]
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 for i,key in enumerate(selected):
  src=lookup[key];rgb=np.array(Image.open(src['rgb']).convert('RGB'));h,w=rgb.shape[:2]
  raw=np.array(Image.open(src['depth']));gt=raw.astype('float32')/1000;valid=(raw>0)&np.isfinite(gt)&(gt>.001)&(gt<max_depth)
  inp=F.interpolate(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float()/255,size=(480,640),mode='bilinear',align_corners=False)[:,None].to('npu:0')
  torch.npu.synchronize();start=time.time()
  with torch.inference_mode():
   if not cli.original:set_context(inp)
   output=model.pipe(prompt=[''],negative_prompt=[''],mode=args.mode,height=480,width=640,num_frames=1,batch_size=1,input_image=inp[:,0],extra_images=inp,extra_image_frame_index=torch.ones((1,1),device='npu:0'),input_video=inp,denoise_step=args.denoise_step,cfg_scale=1,seed=0,tiled=False)
  torch.npu.synchronize();seconds=time.time()-start
  disp=np.asarray(output['depth'])[0,0].mean(-1);disp=F.interpolate(torch.from_numpy(disp)[None,None].float(),size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy();assert np.isfinite(disp).all()
  mask=valid&(disp>0);a=np.column_stack([disp[mask],np.ones(mask.sum())]);scale,shift=np.linalg.lstsq(a,1/gt[mask],rcond=None)[0];aligned=np.maximum(disp*scale+shift,.001);depth=np.clip(1/aligned,.001,max_depth)
  row=dict(index=i,sample=key,domain=cli.dataset,absrel=float(np.mean(np.abs(depth[valid]-gt[valid])/gt[valid])),delta1=float(np.mean(np.maximum(depth[valid]/gt[valid],gt[valid]/depth[valid])<1.25)),seconds=seconds,scale=float(scale),shift=float(shift),valid_fraction=float(valid.mean()),peak_allocated_gib=torch.npu.max_memory_allocated()/2**30)
  rows.append(row);folder=P/('sample_'+str(i).zfill(2));folder.mkdir(exist_ok=True);np.savez_compressed(folder/'depth.npz',predicted_disparity=disp,aligned_depth=depth,gt_depth=gt,valid=valid)
  gtvis=np.where(valid,1/gt,np.nan);lo,hi=np.nanpercentile(gtvis,[2,98]);fig,axs=plt.subplots(1,3,figsize=(15,4))
  axs[0].imshow(rgb);axs[0].set_title('RGB');axs[1].imshow(np.ma.masked_where(~valid,gtvis),cmap='magma',vmin=lo,vmax=hi);axs[1].set_title('GT inverse depth');axs[2].imshow(np.ma.masked_where(~valid,aligned),cmap='magma',vmin=lo,vmax=hi);axs[2].set_title('DVD v1.1 + DINO | AbsRel %.3f'%row['absrel'])
  for ax in axs:ax.axis('off')
  fig.tight_layout();fig.savefig(folder/'comparison.jpg',dpi=120);plt.close(fig)
  save('results.json',dict(samples=rows));save('status.json',dict(status='evaluating',completed=len(rows),total=len(selected),last=row));print(json.dumps(row),flush=True)
 summary={domain:{k:float(np.mean([r[k] for r in rows if domain=='all' or r['domain']==domain])) for k in ['absrel','delta1','seconds']} for domain in ['all']}
 save('summary.json',summary)
 html='<html><meta charset="utf-8"><body><h1>DVD v1.1 + DINO — KITTI/NYUv2 fixed subset</h1><p>Full available index samples, MoGe processed validation; per-image disparity affine alignment. Not paper benchmark reproduction.</p><pre>'+json.dumps(summary,indent=2)+'</pre>'
 for r in rows:html+='<p>'+r['sample']+'</p><img width="100%" src="sample_'+str(r['index']).zfill(2)+'/comparison.jpg">'
 (P/'report.html').write_text(html+'</body></html>');assert len(rows)==len(selected);save('status.json',dict(status='complete',step=cli.step,samples=len(rows),summary=summary))
except Exception:
 save('status.json',dict(status='failed',error=traceback.format_exc()));raise
