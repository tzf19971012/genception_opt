from pathlib import Path
import os,json,time,hashlib,argparse,random,traceback
os.environ['PID_REPRESENTATION']='inverse'
import numpy as np
import torch
import torch.nn.functional as F
import torch_npu
from PIL import Image
from pid_depth import build_pretrained
from dvd_prior import FrozenDVDPrior
from depth_core import encode_depth,gradient_matching
from training_data import load as load_sample
from evaluation import aligned_metrics
from resolution import pad_rgb
P=Path(__file__).resolve().parent

def atomic(p,d):
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2));tmp.replace(p)

class FixedFrame:
 def __init__(self,n):self.n=n
 def randrange(self,bound):
  assert self.n is not None and 0<=self.n<bound
  return self.n


def load_input(item):
 if 'benchmark' not in item:
  data=load_sample(item['record'],FixedFrame(item['frame_index']),0,0)
  h,w=data['info']['native_hw']
  return data['rgb'][None],data['depth'][None,:,:h,:w],data['valid'][None,:,:h,:w],(h,w),80.,data['info']
 src=Path(item['root'])/item['key']
 with Image.open(src/'image.jpg') as im:rgb=np.array(im.convert('RGB'))
 with Image.open(src/'depth.png') as im:
  raw=np.array(im);weight=(raw.astype(np.float32)-1)/65533
  gt=float(im.info['near'])**(1-weight)*float(im.info['far'])**weight*float(im.info.get('unit',1))
 valid=(raw>0)&(raw<65535)&np.isfinite(gt)&(gt>.001)&(gt<item['maximum'])
 inp=pad_rgb(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float()/255)
 return inp,torch.from_numpy(gt.astype(np.float32))[None,None],torch.from_numpy(valid)[None,None],rgb.shape[:2],item['maximum'],dict(sample=item['key'],native_hw=list(rgb.shape[:2]))


def training_errors(score,target,mask):
 l1=((score-target).abs()*mask).sum()/mask.sum().clamp_min(1)
 gradient=gradient_matching(score,target,mask)
 return dict(l1=float(l1),gradient=float(gradient),total=float(l1+2*gradient))


def score_metrics(score,gt,mask,maximum,target,encoding):
 inverse=(score.numpy()[0,0]+1)*.5;depth=gt.numpy()[0,0];valid=mask.numpy()[0,0]
 abs_metrics,aligned=aligned_metrics(inverse,depth,valid,maximum)
 errors=training_errors(score,target,mask)
 # Remove scale/shift as in AbsRel, then express in the same GT normalization.
 aligned_inverse=torch.from_numpy(np.reciprocal(aligned.astype(np.float32)))[None,None]
 aligned_score=((aligned_inverse-encoding.low[:,None,None,None])/encoding.span[:,None,None,None]).clamp(0,1)*2-1
 aligned_errors=training_errors(aligned_score,target,mask)
 abs_metrics.update(training_objective=errors,aligned_normalized_inverse=aligned_errors,metric_depth_l1=float(np.mean(abs(aligned[valid]-depth[valid]))))
 return abs_metrics,aligned


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--rank',type=int,required=True);ap.add_argument('--world',type=int,default=4);a=ap.parse_args()
 out=P/'results';out.mkdir(exist_ok=True);status=out/f'rank_{a.rank}_status.json';rows_path=out/f'rank_{a.rank}.jsonl'
 torch.set_num_threads(4);import cv2;cv2.setNumThreads(1)
 torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
 torch.manual_seed(42);random.seed(42);np.random.seed(42)
 device=torch.device('npu',a.rank);torch.npu.set_device(device)
 selection=json.loads((P/'selection.json').read_text());audit=json.loads((P/'selection_audit.json').read_text());assert hashlib.sha256((P/'selection.json').read_bytes()).hexdigest()==audit['selection_sha256']
 prep=json.loads((P/'preparation.json').read_text())
 for n,h in prep['code_hashes'].items():assert hashlib.sha256((P/n).read_bytes()).hexdigest()==h,n
 payload=torch.load(P/'fixed_step10000.pt',map_location='cpu',weights_only=False,mmap=True);cfg=payload['config']
 assert payload['optimizer_step']==10000 and cfg['network_timestep']==500 and cfg['patch_size']==8
 atomic(status,dict(status='loading',rank=a.rank))
 model=build_pretrained(gradient_checkpointing=False);model.load_state_dict(payload['model'],strict=True);model=model.to(device).eval().requires_grad_(False)
 text_cache=torch.load(cfg['text_cache'],map_location='cpu',weights_only=True);assert hashlib.sha256(Path(cfg['text_cache']).read_bytes()).hexdigest()==cfg['text_cache_sha256']
 text=text_cache['embedding'].to(device,dtype=torch.bfloat16);text_mask=text_cache['mask'].to(device)
 source=cfg['source_checkpoint'];del payload
 prior=FrozenDVDPrior(source,device)
 completed=set()
 if rows_path.exists():
  for l in rows_path.read_text().splitlines():completed.add(json.loads(l)['diagnostic_index'])
 assigned=[x for x in selection if x['diagnostic_index']%a.world==a.rank]
 # Start each worker with a benchmark image to check parity with prior full evaluation.
 first_test=next((x['diagnostic_index'] for x in assigned if 'benchmark' in x),None)
 assigned.sort(key=lambda x:(0 if x['diagnostic_index']==first_test else 1,x['diagnostic_index']))
 refs={};begin=time.time();done=0
 try:
  with rows_path.open('a',buffering=1) as f,torch.no_grad():
   for item in assigned:
    if item['diagnostic_index'] in completed:continue
    t=time.time();rgb,gt,valid,native,maximum,info=load_input(item)
    assert valid.sum()>2 and torch.isfinite(gt[valid]).all()
    inp=rgb.to(device);latent,coarse,inv=prior(inp,decode=True,return_inverse=True)
    with torch.autocast('npu',dtype=torch.bfloat16):score=model(inp,latent,text,text_mask,coarse)
    h,w=native;score=F.interpolate(score[:,:,:h,:w].float(),size=gt.shape[-2:],mode='bilinear',align_corners=False).cpu()
    baseline_inv=F.interpolate(inv[:,:,:h,:w].float(),size=gt.shape[-2:],mode='bilinear',align_corners=False).cpu();base_score=2*baseline_inv-1
    assert score.shape==base_score.shape==gt.shape and torch.isfinite(score).all()
    target,mask,encoding=encode_depth(gt,valid)
    baseline,bd=score_metrics(base_score,gt,mask,maximum,target,encoding)
    pid,pd=score_metrics(score,gt,mask,maximum,target,encoding)
    row=dict(diagnostic_index=item['diagnostic_index'],group=item['group'],cohort=item['cohort'],sample=info,baseline=baseline,pid=pid,seconds=time.time()-t,same_latent=True,pid_additional_rgb=True)
    if 'benchmark' in item:
     domain=item['benchmark']
     if domain not in refs:
      q=Path(prep['source_run'])/'training/evaluations/step_00010000'/domain/'results.json';refs[domain]={x['sample']:x for x in json.loads(q.read_text())}
     ref=refs[domain][item['key']]
     row['reference_absrel_diff']=dict(pid=pid['absrel']-ref['metrics']['absrel'],baseline=baseline['absrel']-ref['dvd_dino_sameres_baseline']['absrel'])
     if item['diagnostic_index']==first_test:
      assert abs(row['reference_absrel_diff']['pid'])<.001,('benchmark replay parity failed',row['reference_absrel_diff'])
      assert abs(row['reference_absrel_diff']['baseline'])<.001,('baseline parity failed',row['reference_absrel_diff'])
      print('BENCHMARK_PARITY_PASSED',a.rank,json.dumps(row['reference_absrel_diff']),flush=True)
    f.write(json.dumps(row,ensure_ascii=False)+'\n');completed.add(item['diagnostic_index']);done+=1
    if done<=3 or done%20==0:
     atomic(status,dict(status='evaluating',rank=a.rank,done=len(completed),assigned=len(assigned),last_group=item['group'],last_seconds=row['seconds'],session_seconds=time.time()-begin,last_metrics=dict(baseline=baseline,pid=pid)))
     print('DIAGNOSTIC_PROGRESS',a.rank,len(completed),len(assigned),item['group'],round(row['seconds'],3),flush=True)
    del inp,latent,coarse,inv,score,baseline_inv
  atomic(status,dict(status='complete',rank=a.rank,done=len(completed),assigned=len(assigned),session_seconds=time.time()-begin))
 except Exception as e:
  atomic(status,dict(status='failed',rank=a.rank,done=len(completed),error=repr(e),traceback=traceback.format_exc()));raise

if __name__=='__main__':main()
