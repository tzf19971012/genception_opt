from pathlib import Path
import json,time,fcntl
R=Path(__file__).parent;QUEUE=Path('/mnt/sfs_turbo/DVD/experiments/dvd14b_i2v_pair_20261116/evaluation/manual_checkpoints.json')
while True:
 try:
  candidates=[]
  for arm in ['baseline','dino']:
   for f in (R/arm).glob('checkpoint-step-*/ready.json'):
    v=json.loads(f.read_text())
    if v['step']%1000==0:candidates.append({k:v[k] for k in ['arm','step','checkpoint']})
  with QUEUE.with_suffix('.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);items=json.loads(QUEUE.read_text()) if QUEUE.exists() else [];added=[]
   for v in candidates:
    if not any(x['arm']==v['arm'] and x['step']==v['step'] for x in items):items.append(v);added.append(v)
   if added:
    q=QUEUE.with_suffix('.tmp');q.write_text(json.dumps(items,indent=2));q.replace(QUEUE)
  f=R/'evaluation_publish_status.json';q=f.with_suffix('.tmp');q.write_text(json.dumps(dict(time=time.time(),registered=len(candidates),queue=str(QUEUE))));q.replace(f)
 except Exception as e:(R/'evaluation_publish_error.json').write_text(json.dumps(dict(time=time.time(),error=str(e))))
 time.sleep(20)
