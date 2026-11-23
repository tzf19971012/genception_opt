from pathlib import Path
import os,sys,json,time,math,gc
ROOT=Path('/mnt/sfs_turbo/DVD/experiments/pid_vae_compatibility_20261118');ROOT.mkdir(exist_ok=True)
def save(name,obj):
 p=ROOT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2));t.replace(p)
def status(stage,**kw):save('status.json',dict(stage=stage,pid=os.getpid(),time=time.time(),**kw));print(stage,kw,flush=True)
import torch,torch_npu
import torch.nn.functional as F
from PIL import Image,ImageOps
import numpy as np
torch.set_num_threads(4);torch.npu.set_device(0);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
device=torch.device('npu:0')
OFF=Path('/mnt/sfs_turbo/t00845730/PiD');DVD=Path('/mnt/sfs_turbo/DVD')
sys.path[:0]=[str(OFF),str(DVD),str(DVD/'experiments/dvd_dino_pid_halfprior_native_20261118')]
# Load the official pure-torch 2D architecture without its unused training-framework imports.
import ast,types
from einops import rearrange
source=OFF/'pid/_src/tokenizers/qwenimage_vae.py'
tree=ast.parse(source.read_text(),filename=str(source))
selected=[]
classes={'RMS_norm','Upsample','Resample','ResidualBlock','AttentionBlock','Encoder2d','Decoder2d','WanVAE2d_'}
for node in tree.body:
 if isinstance(node,ast.ClassDef) and node.name in classes:selected.append(node)
 if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('_LATENTS_MEAN','_LATENTS_STD') for t in node.targets):selected.append(node)
ns=dict(torch=torch,nn=torch.nn,F=F,rearrange=rearrange)
exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec'),ns)
WanVAE2d_=ns['WanVAE2d_'];_LATENTS_MEAN=ns['_LATENTS_MEAN'];_LATENTS_STD=ns['_LATENTS_STD']
from diffsynth.models.wan_video_vae import WanVideoVAE
status('auditing_weights')
q=torch.load(OFF/'checkpoints/QwenImage_VAE_2d.pth',map_location='cpu',weights_only=False,mmap=True)
w=torch.load('/mnt/sfs_turbo/t00845730/wan21/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth',map_location='cpu',weights_only=False,mmap=True)
audit=[]
for key,v in q.items():
 z=w[key]
 if z.ndim==5:z=z[:,:,-1]
 elif z.ndim==4 and v.ndim==3:z=z.squeeze(1)
 assert z.shape==v.shape,(key,z.shape,v.shape)
 audit.append(dict(key=key,exact_equal=torch.equal(v,z),max_abs=float((v.float()-z.float()).abs().max())))
wa=WanVideoVAE()
assert wa.mean.tolist()==torch.tensor(_LATENTS_MEAN).tolist() and wa.std.tolist()==torch.tensor(_LATENTS_STD).tolist()
wa.load_state_dict({'model.'+k:v for k,v in w.items()},strict=True)
with torch.device('meta'):qa=WanVAE2d_(dim=96,z_dim=16,dim_mult=[1,2,4,4],num_res_blocks=2,attn_scales=[],temperal_downsample=[False,True,True])
qa.load_state_dict(q,strict=True,assign=True)
weight_report=dict(qwen_tensor_count=len(q),wan_tensor_count=len(w),exact_equal_count=sum(r['exact_equal'] for r in audit),compared=len(audit),max_abs=max(r['max_abs'] for r in audit),normalization_exact_equal=True,temporal_rule='T=1 causal convolution uses last temporal kernel slice; unused temporal resamplers excluded',details=audit,unused_wan_keys=sorted(set(w)-set(q)))
save('weight_audit.json',weight_report);status('weight_audit_complete',exact_equal=weight_report['exact_equal_count'],compared=len(audit),max_abs=weight_report['max_abs'])
del q,w;gc.collect()
registry=json.loads(Path('/mnt/sfs_turbo/t00845730/data/dvd_eval_full_20261115/registry.json').read_text())
rows=[];latents={}
with torch.no_grad():
 wa=wa.to(device,dtype=torch.bfloat16).eval();qa=qa.to(device,dtype=torch.bfloat16).eval()
 for ds in ('KITTI','NYUv2','DIODE'):
  status('testing_encoders',dataset=ds)
  src=Path(registry[ds]['root']);key=(src/'.index.txt').read_text().splitlines()[0]
  image=Image.open(src/key/'image.jpg').convert('RGB')
  # Identical deterministic RGB preprocessing in both encoder paths.
  image=ImageOps.fit(image,(512,384),method=Image.Resampling.LANCZOS)
  image.save(ROOT/(ds+'_input.png'))
  x=torch.from_numpy(np.array(image).copy()).permute(2,0,1)[None].to(device,dtype=torch.bfloat16)/127.5-1
  sc=[v.to(device,dtype=x.dtype) for v in wa.scale]
  zw=wa.encode(x[:,:,None],device=device)[:,:,0]
  zq=qa.encode(x,sc)
  rw=wa.decode(zw[:,:,None],device=device)[:,:,0]
  rq=qa.decode(zq,sc).clamp(-1,1)
  cross=qa.decode(zw,sc).clamp(-1,1)
  def diff(a,b):
   d=(a.float()-b.float());return dict(mae=float(d.abs().mean()),rmse=float(d.square().mean().sqrt()),max_abs=float(d.abs().max()),cosine=float(F.cosine_similarity(a.float().flatten()[None],b.float().flatten()[None]).item()))
  def psnr(a,b):return float(-10*torch.log10((((a.float()-b.float())/2).square().mean()).clamp_min(1e-12)))
  row=dict(dataset=ds,key=key,input_shape=list(x.shape),latent_shape=list(zw.shape),latent_difference=diff(zw,zq),native_decoder_difference=diff(rw,rq),wan_vs_qwen_cross_decoder_difference=diff(rw,cross),vae_psnr=dict(wan=psnr(rw,x),qwen=psnr(rq,x),qwen_decode_wan=psnr(cross,x)))
  rows.append(row);latents[ds]=dict(wan=zw.cpu(),qwen=zq.cpu())
  for label,recon in (('wan_vae',rw),('qwen_vae',rq),('qwen_decode_wan',cross)):
   pixels=((recon[0].float().clamp(-1,1).cpu().permute(1,2,0).numpy()+1)*127.5).round().astype('uint8');Image.fromarray(pixels).save(ROOT/(ds+'_'+label+'.png'))
  save('encoder_tests.json',rows)
 torch.save(latents,ROOT/'encoded_latents.pt')
del wa,qa,x,zw,zq,rw,rq,cross;gc.collect();torch.npu.empty_cache()
status('encoding_captions')
from transformers import AutoModelForCausalLM,AutoTokenizer
textroot=DVD/'experiments/dvd_dino_pid_decoder_20261117/text_encoder'
tokenizer=AutoTokenizer.from_pretrained(textroot,local_files_only=True,use_fast=False)
prompt='A photograph of an indoor room with furniture.'
tok=tokenizer([prompt],return_tensors='pt').to(device)
encoder=AutoModelForCausalLM.from_pretrained(textroot,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').get_decoder().to(device).eval().requires_grad_(False)
with torch.no_grad():text=encoder(input_ids=tok['input_ids'],attention_mask=tok['attention_mask'],use_cache=False)[0].detach()
del encoder;gc.collect();torch.npu.empty_cache()
status('loading_original_pid')
from pid_depth import NETWORK,PRETRAINED
from pid._src.networks.pid_net import PidNet
config=dict(NETWORK);config['sr_scale']=4
with torch.device('meta'):net=PidNet(**config)
sd=torch.load(PRETRAINED,map_location='cpu',weights_only=True,mmap=True);sd={k.removeprefix('net.'):v for k,v in sd.items()};net.load_state_dict(sd,strict=True,assign=True)
net=net.to(device,dtype=torch.bfloat16).eval().requires_grad_(False);del sd;gc.collect()
from pid._src.modules.dpmsolver import DPMS
results={}
with torch.no_grad():
 # A single original indoor latent, with 4x pixel output, both encoder variants.
 # Official teacher uses iterative flow sampling; no depth head transform or CPM.
 z=latents['NYUv2']['wan'];h,w=z.shape[-2]*8*4,z.shape[-1]*8*4
 for variant in ('wan','qwen'):
  status('sampling_original_pid',encoder=variant,target_hw=[h,w])
  latent=latents['NYUv2'][variant].to(device,dtype=torch.bfloat16)
  times=[]
  def forward(x,t,y,**kw):
   if not times:times.append(float(t[0]));print('FIRST_NETWORK_TIMESTEP',times[-1],flush=True)
   return net(x.to(torch.bfloat16),t.to(torch.bfloat16),y.squeeze(1).to(torch.bfloat16),mask=None,lq_latent=latent,degrade_sigma=torch.zeros(1,device=device))
  cond=text[:,None]
  solver=DPMS(forward,condition=cond,uncondition=cond,cfg_scale=1.,model_type='flow',guidance_type='classifier-free',model_kwargs={},schedule='FLOW',interval_guidance=[0,1])
  torch.manual_seed(42);noise=torch.randn(1,3,h,w,device=device)
  start=time.time()
  out=solver.sample(noise,steps=25,order=2,skip_type='time_uniform_flow',method='multistep',flow_shift=6.0).float().clamp(-1,1)
  torch.npu.synchronize();seconds=time.time()-start
  pixels=((out[0].cpu().permute(1,2,0).numpy()+1)*127.5).round().astype('uint8');Image.fromarray(pixels).save(ROOT/('NYUv2_pid_'+variant+'.png'))
  torch.save(out.cpu(),ROOT/('pid_'+variant+'.pt'))
  results[variant]=dict(seconds=seconds,output_shape=list(out.shape),finite=bool(torch.isfinite(out).all()),first_network_timestep=times[0],steps=25,cfg=1.,shift=6.,raw_official_weights=True)
  save('pid_tests.json',results)
 a=torch.load(ROOT/'pid_wan.pt',weights_only=True);b=torch.load(ROOT/'pid_qwen.pt',weights_only=True)
 results['paired_output_difference']=dict(mae=float((a-b).abs().mean()),rmse=float((a-b).square().mean().sqrt()),psnr=float(-10*torch.log10((((a-b)/2).square().mean()).clamp_min(1e-12))))
 save('pid_tests.json',results)
status('complete',weight_exact_equal=weight_report['exact_equal_count'],weight_compared=len(audit))
