"""Two isolated diagnostics: latent interventions and tiny fixed-set fitting."""
import os,sys,json,time,random,gc,hashlib
from pathlib import Path
import numpy as np
import torch,torch.nn.functional as F
P=Path('/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_halfprior_native_20261118');OUT=Path('/mnt/sfs_turbo/DVD/experiments/pid_diagnostics_native500_20261118');sys.path.insert(0,str(P))
from training_data import load
from resolution import half_rgb
from depth_core import depth_loss,encode_depth
from pid_depth import build_pretrained
from dvd_prior import FrozenDVDPrior
import torch_npu,cv2
cv2.setNumThreads(1);torch.set_num_threads(4);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False;torch.npu.set_device('npu:0');DEVICE='npu:0'
random.seed(20261118);np.random.seed(20261118);torch.manual_seed(20261118)
OUT.mkdir(exist_ok=True)
def atomic(name,value):
 f=OUT/name;q=f.with_suffix('.tmp');q.write_text(json.dumps(value,indent=2));q.replace(f)
def status(**kw):atomic('status.json',dict(time=time.time(),**kw));print(json.dumps(kw),flush=True)
def metric(score,data):
 h,w=data['info']['native_hw'];s=score[0,0,:h,:w].detach().float().cpu().numpy();gt=data['depth'][0,0,:h,:w].numpy();m=data['valid'][0,0,:h,:w].numpy().astype(bool)
 inv=(s+1)*.5;matrix=np.column_stack([inv[m],np.ones(m.sum())]);a,b=np.linalg.lstsq(matrix,1/gt[m],rcond=None)[0]
 maximum=max(80.,float(gt[m].max())*1.1);fitted=np.maximum(inv*a+b,1/maximum);depth=np.clip(1/fitted,.0001,maximum)
 return dict(absrel=float(np.mean(abs(depth[m]-gt[m])/gt[m])),delta1=float(np.mean(np.maximum(depth[m]/gt[m],gt[m]/depth[m])<1.25)),rmse=float(np.sqrt(np.mean((depth[m]-gt[m])**2))))
def aggregate(rows):
 return {split:{k:float(np.mean([r[k] for r in rows if r['split']==split])) for k in ['loss','l1','gradient','absrel','delta1','rmse']} for split in ['fit','control']}
try:
 status(status='loading_frozen_prior')
 config=json.loads((P/'training/resolved_config.json').read_text());prior=FrozenDVDPrior(config['source_checkpoint'],DEVICE)
 records=[json.loads(x) for x in Path(config['manifest']).read_text().splitlines()];groups={}
 for r in records:groups.setdefault(r['domain'],[]).append(r)
 samples=[];rng=random.Random(20261118)
 for domain in sorted(groups):
  candidates=groups[domain].copy();rng.shuffle(candidates);picked=[];shape=None;scenes=set()
  for record in candidates:
   scene=record['id'].rsplit('/',1)[0]
   if domain=='vkitti':
    if len(picked)<2 and scene in scenes:continue
    if len(picked)>=2 and scene in scenes:continue
   elif scene in scenes:continue
   data=load(record,rng,0,0)
   if shape is not None and data['rgb'].shape!=shape:continue
   shape=data['rgb'].shape
   if domain!='vkitti' or len(picked)<2:scenes.add(scene)
   data={k:(v[None] if torch.is_tensor(v) else v) for k,v in data.items()};data['split']='fit' if len(picked)<2 else 'control';data['record']=record
   rgb=data['rgb'].to(DEVICE);low=half_rgb(rgb,data['info']['native_hw'])
   with torch.no_grad():latent,_,inv=prior(low,decode=True,return_inverse=True)
   h,w=data['info']['native_hw'];low_h,low_w=max(1,h//2),max(1,w//2)
   coarse=(F.interpolate(inv[:,:,:low_h,:low_w].float(),size=(h,w),mode='bilinear',align_corners=False)*2-1)
   coarse=F.pad(coarse,(0,data['rgb'].shape[-1]-w,0,data['rgb'].shape[-2]-h),mode='replicate').cpu()
   data['latent']=latent.cpu();data['coarse']=coarse;data['index']=len(samples);samples.append(data);picked.append(data)
   if len(picked)==4:break
  assert len(picked)==4,(domain,len(picked))
  for a,b in [(picked[0],picked[1]),(picked[2],picked[3])]:
   assert a['latent'].shape==b['latent'].shape
   a['wrong_index']=b['index'];b['wrong_index']=a['index']
  status(status='caching_fixed_images',domain=domain,cached=len(samples))
 del prior,latent,inv,rgb,low;gc.collect();torch.npu.empty_cache()
 torch.save(samples,OUT/'fixed_data.pt')
 manifest=[{k:d[k] for k in ['index','split','record','info','wrong_index']}|dict(rgb_shape=list(d['rgb'].shape),latent_shape=list(d['latent'].shape)) for d in samples];atomic('fixed_manifest.json',manifest)
 status(status='loading_pid_checkpoint')
 model=build_pretrained('depth').to(DEVICE)
 saved=torch.load(str(OUT/'source_trainer.pt'),map_location='cpu',weights_only=False,mmap=True);assert saved['optimizer_step']==500 and saved['config']['prediction_space']==config['prediction_space'];model.load_state_dict(saved['model'],strict=True);del saved;gc.collect()
 text_cache=torch.load(config['text_cache'],map_location='cpu',weights_only=True);text=text_cache['embedding'].to(DEVICE,dtype=torch.bfloat16);mask=text_cache['mask'].to(DEVICE)
 baseline=[];oracle=[]
 for d in samples:
  depth=d['depth'].to(DEVICE);valid=d['valid'].to(DEVICE)
  for name,score,rows in [('baseline',d['coarse'].to(DEVICE),baseline),('oracle',encode_depth(depth,valid)[0],oracle)]:
   with torch.no_grad():losses=depth_loss(score,depth,valid)
   rows.append(dict(index=d['index'],split=d['split'],loss=float(losses['total']),l1=float(losses['l1']),gradient=float(losses['gradient']),**metric(score,d)))
  del depth,valid
 atomic('baseline.json',dict(rows=baseline,aggregate=aggregate(baseline),oracle_rows=oracle,oracle_aggregate=aggregate(oracle),metric_protocol='training valid pixels; per-image inverse-affine fit; max depth=max(80,1.1*GTmax); diagnostic only'))
 @torch.no_grad()
 def evaluate(step,interventions=False):
  model.eval();rows=[];allrows={k:[] for k in ['correct','shuffled','zero']} if interventions else {'correct':[]}
  for d in samples:
   rgb=d['rgb'].to(DEVICE);depth=d['depth'].to(DEVICE);valid=d['valid'].to(DEVICE);correct=None
   for variant in allrows:
    z=d['latent'] if variant=='correct' else samples[d['wrong_index']]['latent'] if variant=='shuffled' else torch.zeros_like(d['latent'])
    with torch.autocast('npu',dtype=torch.bfloat16):score=model(rgb,z.to(DEVICE),text,mask,None)
    losses=depth_loss(score,depth,valid)
    if correct is None:correct=score.float().clone()
    delta=float(((score.float()-correct).abs()*valid).sum()/valid.sum())
    allrows[variant].append(dict(index=d['index'],split=d['split'],domain=d['info']['domain'],loss=float(losses['total']),l1=float(losses['l1']),gradient=float(losses['gradient']),output_l1_change=delta,**metric(score,d)))
   del rgb,depth,valid,score,correct,z
  result=dict(diagnostic_updates=step,aggregate={k:aggregate(v) for k,v in allrows.items()},rows=allrows)
  atomic(f'evaluation_{step:04d}.json',result);print(json.dumps(dict(event='EVAL',step=step,aggregate=result['aggregate'])),flush=True)
  return result
 before=evaluate(0,True);atomic('ablation_before.json',before)
 optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-5,foreach=False)
 fit=[d for d in samples if d['split']=='fit'];order=list(range(len(fit)));history=[];successes=0;started=time.time();last=before
 for step in range(1,401):
  if (step-1)%len(fit)==0:rng.shuffle(order)
  d=fit[order[(step-1)%len(fit)]];model.train();optimizer.zero_grad(set_to_none=True)
  rgb=d['rgb'].to(DEVICE);depth=d['depth'].to(DEVICE);valid=d['valid'].to(DEVICE);z=d['latent'].to(DEVICE)
  with torch.autocast('npu',dtype=torch.bfloat16):score=model(rgb,z,text,mask,None)
  losses=depth_loss(score,depth,valid);losses['total'].backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False);assert torch.isfinite(norm);optimizer.step();torch.npu.synchronize()
  row=dict(update=step,index=d['index'],loss=float(losses['total'].detach()),grad_norm=float(norm),elapsed=time.time()-started);history.append(row)
  with (OUT/'train.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  del rgb,depth,valid,z,score,losses
  if step%10==0:status(status='tiny_set_fitting',**row)
  if step%25==0:
   last=evaluate(step);a=last['aggregate']['correct']['fit'];base=aggregate(baseline)['fit'];initial=before['aggregate']['correct']['fit']
   good=a['loss']<initial['loss']*.5 and a['absrel']<base['absrel']*.8
   successes=successes+1 if good else 0
   if successes>=2:break
 after=evaluate(step,True);atomic('ablation_after.json',after)
 torch.save(dict(model=model.state_dict(),diagnostic_updates=step,source_step=500),OUT/'fitted_model.pt')
 result=dict(status='complete',source_checkpoint_step=500,train_images=len(fit),control_images=len(samples)-len(fit),diagnostic_updates=step,optimizer='fresh AdamW lr3e-5, clip1; original PiD model500 weights',baseline=aggregate(baseline),target_oracle=aggregate(oracle),before=before['aggregate'],after=after['aggregate'],training_only_diagnostic=True,controls='control images are excluded from tiny fitting, all images are drawn from the original training manifests; no benchmark test images used',original_training_modified=False,peak_gib=torch.npu.max_memory_allocated()/2**30)
 atomic('result.json',result);status(status='complete',diagnostic_updates=step,result=str(OUT/'result.json'))
except Exception as e:
 import traceback
 status(status='failed',error=traceback.format_exc());raise
