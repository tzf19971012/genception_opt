from pathlib import Path
import sys,json,time,ast,gc,math,os
import torch,torch_npu
import torch.nn.functional as F
from PIL import Image
import numpy as np
P=Path('/mnt/sfs_turbo/DVD/experiments/pid_vae_compatibility_20261118');O=P/'sr2_rgb_recheck_20261119';O.mkdir(exist_ok=True)
OFF=Path('/mnt/sfs_turbo/t00845730/PiD');DVD=Path('/mnt/sfs_turbo/DVD')
sys.path[:0]=[str(OFF),str(DVD/'experiments/dvd_dino_pid_halfprior_native_20261118')]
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
from pid_depth import NETWORK,PRETRAINED
from pid._src.networks.pid_net import PidNet
from pid._src.modules.dpmsolver import DPMS
config=dict(NETWORK);config['sr_scale']=2
status('loading_original_net_float32')
with torch.device('meta'):net=PidNet(**config)
sd=torch.load(PRETRAINED,map_location='cpu',weights_only=True,mmap=True);net.load_state_dict({k.removeprefix('net.'):v for k,v in sd.items()},strict=True,assign=True);del sd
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
  torch.manual_seed(42);noise=torch.randn(1,3,768,1024,device=device)
  start=time.time()
  with torch.autocast('npu',dtype=torch.bfloat16):out=dpm.sample(noise,steps=50,order=2,skip_type='time_uniform_flow',method='multistep',flow_shift=6.).float().clamp(-1,1)
  torch.npu.synchronize()
  pixels=((out[0].cpu().permute(1,2,0).numpy()+1)*127.5).round().astype('uint8');Image.fromarray(pixels).save(O/f'pid_cfg{int(cfg)}.png');Image.fromarray(pixels).resize((512,384)).save(O/f'pid_cfg{int(cfg)}_preview.png')
  original=torch.from_numpy(np.array(Image.open(P/'NYUv2_input.png')).copy()).permute(2,0,1)[None].to(device).float()/127.5-1
  low=F.interpolate(out,size=original.shape[-2:],mode='area')
  results[str(cfg)]=dict(sr_scale=2,patch_size=config['patch_size'],strict_pretrained_load=True,input_size=[384,512],output_size=list(out.shape[-2:]),seconds=time.time()-start,steps=50,cfg=cfg,shift=6.,downsampled_psnr=float(-10*torch.log10((((low-original)/2).square().mean()).clamp_min(1e-12))),text_length=300,chi_prompt=True,param_storage='float32',autocast='bf16',timestep='float32; native0..1000')
  save('results.json',results)
from PIL import ImageDraw
sources=[('Input RGB',P/'NYUv2_input.png'),('Official P16, sr=4 (downsampled)',P/'official_recheck/pid_cfg1.png'),('P16, sr=2 (downsampled)',O/'pid_cfg1.png'),('Adapted P8, sr=1',P/'sr1_rgb_recheck_20261119/pid_cfg1.png')]
comparison=Image.new('RGB',(1024,840),'white');draw=ImageDraw.Draw(comparison)
for i,(label,path) in enumerate(sources):
 im=Image.open(path).convert('RGB').resize((512,384),Image.Resampling.BOX);x=(i%2)*512;y=(i//2)*420;comparison.paste(im,(x,y+36));draw.text((x+10,y+10),label,fill='black')
comparison.save(O/'rgb_configuration_comparison.png')
status('complete')
