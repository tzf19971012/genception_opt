from pathlib import Path
import sys,json,time,ast,gc,math,os
import torch,torch_npu
import torch.nn.functional as F
from PIL import Image
import numpy as np
P=Path('/mnt/sfs_turbo/DVD/experiments/pid_vae_compatibility_20261118');O=P/'sr1_rgb_recheck_20261119';O.mkdir(exist_ok=True)
OFF=Path('/mnt/sfs_turbo/t00845730/PiD');DVD=Path('/mnt/sfs_turbo/DVD')
sys.path[:0]=[str(OFF),str(DVD/'experiments/pid_generalization_diag_step10000_20261119')]
def save(name,d):(O/name).write_text(json.dumps(d,indent=2))
def status(stage,**kw):save('status.json',dict(stage=stage,time=time.time(),**kw));print(stage,kw,flush=True)
torch.set_num_threads(4);torch.npu.set_device(0);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
device='npu:0'
from transformers import AutoModelForCausalLM,AutoTokenizer
source=OFF/'pid/_src/configs/pid/experiment_2kto4k_v1pt5/shared_config.py'
chi=next(ast.literal_eval(n.value) for n in ast.parse(source.read_text()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_CHI_PROMPT' for t in n.targets));chi='\n'.join(chi)
textroot=DVD/'experiments/dvd_dino_pid_decoder_20261117/text_encoder'
status('encoding_official_text')
tok=AutoTokenizer.from_pretrained(textroot,local_files_only=True,use_fast=False);tok.padding_side='right'
enc=AutoModelForCausalLM.from_pretrained(textroot,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').get_decoder().to(device).eval().requires_grad_(False)
caption='A photograph of a small office kitchenette with white cabinets, a sink, a black microwave, blue chairs, a fire extinguisher and a tiled ceiling.'
maxlen=len(tok.encode(chi))+300-2
texts=[]
with torch.no_grad():
 for prompt in ('',caption):
  inp=tok([chi+prompt],max_length=maxlen,padding='max_length',truncation=True,return_tensors='pt').to(device)
  embs=enc(inp['input_ids'],attention_mask=inp['attention_mask'],use_cache=False)[0]
  texts.append(embs[:,[0]+list(range(-299,0))].detach())
del enc;gc.collect();torch.npu.empty_cache()
from pid_depth import NETWORK,PRETRAINED,adapt_patch16_to8
from pid._src.networks.pid_net import PidNet
from pid._src.modules.dpmsolver import DPMS
config=dict(NETWORK);config['sr_scale']=1;config['lq_latent_unpatchify_factor']=1
status('loading_original_net_float32')
with torch.device('meta'):net=PidNet(**config)
sd=torch.load(PRETRAINED,map_location='cpu',weights_only=True,mmap=True);sd,audit=adapt_patch16_to8({k.removeprefix('net.'):v for k,v in sd.items()},net.state_dict());net.load_state_dict(sd,strict=True,assign=True);del sd;save('patch_adaptation.json',audit)
net=net.to(device,dtype=torch.float32).eval().requires_grad_(False)
latent=torch.load(P/'encoded_latents.pt',weights_only=True)['NYUv2']['wan'].to(device,dtype=torch.float32)
results={}
with torch.no_grad():
 for cfg in (1.,):
  status('sampling',cfg=cfg)
  def fn(x,t,y,**kw):
   # Match original code: float32 parameter storage, bf16 autocast, full text length.
   if x.shape[0]==1:return net(x,t.float(),y.squeeze(1),mask=None,lq_latent=latent,degrade_sigma=torch.zeros(1,device=device))
   outs=[]
   for i in range(len(x)):outs.append(net(x[i:i+1],t[i:i+1].float(),y[i:i+1].squeeze(1),mask=None,lq_latent=latent,degrade_sigma=torch.zeros(1,device=device)))
   return torch.cat(outs)
  dpm=DPMS(fn,condition=texts[1][:,None],uncondition=texts[0][:,None],cfg_scale=cfg,model_type='flow',guidance_type='classifier-free',model_kwargs={},schedule='FLOW',interval_guidance=[0,1])
  torch.manual_seed(42);noise=torch.randn(1,3,384,512,device=device)
  start=time.time()
  with torch.autocast('npu',dtype=torch.bfloat16):out=dpm.sample(noise,steps=50,order=2,skip_type='time_uniform_flow',method='multistep',flow_shift=6.).float().clamp(-1,1)
  torch.npu.synchronize()
  pixels=((out[0].cpu().permute(1,2,0).numpy()+1)*127.5).round().astype('uint8');Image.fromarray(pixels).save(O/f'pid_cfg{int(cfg)}.png');Image.fromarray(pixels).resize((512,384)).save(O/f'pid_cfg{int(cfg)}_preview.png')
  original=torch.from_numpy(np.array(Image.open(P/'NYUv2_input.png')).copy()).permute(2,0,1)[None].to(device).float()/127.5-1
  low=F.interpolate(out,size=original.shape[-2:],mode='area')
  results[str(cfg)]=dict(sr_scale=1,lq_latent_unpatchify_factor=1,strict_pretrained_load=True,input_size=[384,512],output_size=list(out.shape[-2:]),patch_size=config['patch_size'],seconds=time.time()-start,steps=50,cfg=cfg,shift=6.,downsampled_psnr=float(-10*torch.log10((((low-original)/2).square().mean()).clamp_min(1e-12))),text_length=300,chi_prompt=True,param_storage='float32',autocast='bf16',timestep='float32; native0..1000')
  save('results.json',results)
from PIL import ImageDraw
left=Image.open(P/'NYUv2_input.png').convert('RGB');right=Image.open(O/'pid_cfg1.png').convert('RGB')
assert left.size==right.size==(512,384)
comparison=Image.new('RGB',(1024,420),'white');comparison.paste(left,(0,36));comparison.paste(right,(512,36))
draw=ImageDraw.Draw(comparison);draw.text((12,10),'Input RGB: 512 x 384',fill='black');draw.text((524,10),'PiD: patch8, sr_scale=1, 50 steps',fill='black')
comparison.save(O/'input_vs_pid_sr1.png')
status('complete')
