from pathlib import Path
import json,time,os,fcntl
P=Path(__file__).parent
lock=(P/'collector.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
B=P.parent;seen=set()
f=P/'per_step_losses.jsonl'
if f.exists():
 for line in f.read_text().splitlines():
  v=json.loads(line);seen.add((v['branch'],v['run_id'],v['step']))
while True:
 for arm,name in [('three','dino_threedata_cloud4_20261114'),('four','dino_fourdata_cloud8_20261114')]:
  try:
   s=json.loads((B/name/'training/status.json').read_text())
   if s.get('status')!='training':continue
   key=(arm,s.get('run_id','legacy'),s['step'])
   if key in seen:continue
   domain=('hypersim' if s['step']%3==0 else 'vkitti+tartanair') if arm=='three' else ('re10k' if s['step']%4==0 else 'hypersim' if s['step']%4==3 else 'vkitti+tartanair')
   row={k:s.get(k) for k in ['run_id','step','loss','grad_norm','microbatch_clips','effective_clips','seconds','session_steps']};row.update(branch=arm,domain=domain,collected_at=time.time(),domain_source='verified training cycle using post-update step')
   with f.open('a') as h:h.write(json.dumps(row)+'\n')
   seen.add(key)
  except (FileNotFoundError,json.JSONDecodeError):pass
 (P/'collector_status.json').write_text(json.dumps(dict(pid=os.getpid(),updated_at=time.time(),unique_steps=len(seen))))
 time.sleep(1)
