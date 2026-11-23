from pathlib import Path
import os,time,json,subprocess,fcntl
P=Path(__file__).resolve().parent
lock=(P/'continue20k.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
state=P/'continue20k_status.json'
def update(**kw):state.write_text(json.dumps(dict(time=time.time(),pid=os.getpid(),**kw),indent=2))
update(status='waiting_for_1000_evaluation',target_step=20000)
while True:
 active=[]
 for pid in [180110,180589,180590]:
  f=Path('/proc')/str(pid)/'cmdline'
  if f.exists() and b'dvd13b_dino_fm_sixdata_20261120/train.py' in f.read_bytes():active.append(pid)
 if not active:break
 time.sleep(15)
s=json.loads((P/'training/status.json').read_text())
if s.get('status')!='complete' or s.get('step')!=1000:
 update(status='blocked_previous_run_not_complete',previous=s);raise SystemExit(1)
update(status='launching_resume',source_step=1000,target_step=20000)
with (P/'console20k.log').open('a') as log:
 child=subprocess.Popen(['bash',str(P/'run_fm.sh')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 update(status='resume_launched',launcher_pid=child.pid,source_step=1000,target_step=20000)
 code=child.wait()
update(status='launcher_exited',exit_code=code,target_step=20000)
