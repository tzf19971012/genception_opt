from pathlib import Path
import os,json,time,subprocess,traceback
P=Path(__file__).parent;BASE=P.parent
pairs=[(BASE/'dino_v11_resume_20261113',BASE/'dino_threedata_cloud4_20261114'),(BASE/'dino_re10k_expansion_20261114',P)]
def save(name,x):
 x.update(time=time.time());q=P/(name+'.tmp');q.write_text(json.dumps(x,indent=2));q.replace(P/name)
try:
 save('handoff_212_status.json',dict(status='waiting_cloud_batch_probe'))
 while not (P/'handoff_requested.json').exists():time.sleep(10)
 request=json.loads((P/'handoff_requested.json').read_text());assert json.loads((P/'cloud_hardware_verified.json').read_text())['passed']
 assert request['microbatch']>=2
 for old,new in pairs:
  run=old/'formal_vkitti_dino_2npu_bs4';s=json.loads((run/'status.json').read_text())
  assert s['status'] in ['training','paused','complete'],(str(old),s)
  if s['status']=='training':(run/'STOP').write_text('User requested exact checkpoint handoff to paired cloud4+4 training after batch-capacity validation.')
 save('handoff_212_status.json',dict(status='waiting_safe_pause',microbatch=request['microbatch']))
 deadline=time.time()+1200
 while True:
  states=[json.loads((old/'formal_vkitti_dino_2npu_bs4/status.json').read_text()) for old,new in pairs]
  if all(s['status'] in ['paused','complete'] for s in states):break
  assert not any(s['status']=='failed' for s in states),states
  assert time.time()<deadline,'212 safe pause timeout'
  time.sleep(5)
 import torch
 receipts=[]
 for old,new in pairs:
  src=old/'formal_vkitti_dino_2npu_bs4';dst=new/'training';tmp=dst/'handoff_pin.tmp'
  if tmp.exists():tmp.unlink()
  os.link(src/'last.pt',tmp)
  state=torch.load(str(tmp),map_location='cpu',weights_only=False,mmap=True);assert 'optimizer' in state;step=int(state['step']);world=int(state.get('world_size',1));del state
  tmp.replace(dst/'last.pt');(dst/'last.pt').chmod(0o644)
  for rank in range(world):
   f=src/f'rng_step{step}_rank{rank}.pt'
   if f.exists():
    out=dst/f.name
    if not out.exists():os.link(f,out)
    out.chmod(0o644)
  plan=json.loads((new/'plan.json').read_text());plan.update(source_step=step,source_checkpoint=str(src/'last.pt'),microbatch=request['microbatch'],global_batch=request['microbatch']*4,world_size=4,optimizer_preserved=True,learning_rate=1e-5,old_world_size=world,old_global_batch=8,new_rng='restore existing ranks; additional ranks receive distinct deterministic seeds')
  (new/'plan.json').write_text(json.dumps(plan,indent=2));(new/'plan.json').chmod(0o644);receipts.append(plan)
  env=os.environ.copy();env['OMP_NUM_THREADS']='4'
  log=(new/'monitoring/watcher.log').open('a')
  subprocess.Popen(['/data/l00580360/miniconda3/envs/wan14b/bin/python','-u',str(new/'monitoring/watch.py')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 save('handoff_ready.json',dict(status='ready',branches=receipts,local_three_cards_safe_pause=True))
 (P/'handoff_ready.json').chmod(0o644)
 save('handoff_212_status.json',dict(status='complete',branches=receipts))
except Exception:
 save('handoff_212_status.json',dict(status='failed',error=traceback.format_exc()));raise
