from pathlib import Path
import os,json,time,subprocess,re,fcntl
P=Path(__file__).resolve().parent;lock=(P/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assign={'joint2500':2,'dino2500':6,'dvd11':7};children={};state={};attempts={a:0 for a in assign}
class Adopted:
 def __init__(self,pid):self.pid=pid
 def poll(self):
  f=Path('/proc')/str(self.pid)/'cmdline'
  return None if f.exists() and str(P/'evaluate.py').encode() in f.read_bytes() else 1
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:args=(proc/'cmdline').read_bytes().split(b'\0')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 if str(P/'evaluate.py').encode() not in args or b'--arm' not in args:continue
 arm=args[args.index(b'--arm')+1].decode()
 assert arm not in children
 children[arm]=Adopted(int(proc.name));state[arm]=dict(status='adopted',pid=int(proc.name),card=assign[arm]);attempts[arm]=1

script='''#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES="$1" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="/mnt/sfs_turbo/DVD/experiments/dvd_dino_joint_decoder_dit_lr1e6_six_cloud4_20261121:/mnt/sfs_turbo/DVD:/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/deps:${PYTHONPATH:-}"
exec /data/l00580360/miniconda3/envs/wan14b/bin/python -u /mnt/sfs_turbo/DVD/experiments/dvd_geometry_extra_20261121/evaluate.py --arm "$2"
'''
(P/'worker.sh').write_text(script)
while True:
 text=subprocess.check_output(['npu-smi','info'],text=True,timeout=30);card=None;free={}
 for line in text.splitlines():
  m=re.match(r'\|\s*(\d+)\s+910',line)
  if m:card=int(m[1]);continue
  pairs=re.findall(r'(\d+)\s*/\s*(\d+)',line)
  if pairs and int(pairs[-1][1])>=32000:
   used,total=map(int,pairs[-1]);free[card]=total-used
 for arm,card in assign.items():
  if arm in children:
   code=children[arm].poll()
   if code is not None:
    f=P/arm/'status.json';done=f.exists() and json.loads(f.read_text()).get('status')=='complete'
    state[arm].update(status='complete' if done else 'exited',exit_code=code)
    if not done and attempts[arm]<3:del children[arm]
  elif attempts[arm]<3 and free.get(card,0)>55000:
   with (P/(arm+'.log')).open('a') as log:c=subprocess.Popen(['bash',str(P/'worker.sh'),str(card),arm],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   attempts[arm]+=1;children[arm]=c;state[arm]=dict(status='launched',pid=c.pid,card=card)
  else:state[arm]=dict(status='waiting_for_free_card',card=card)
 q=P/'supervisor.tmp';q.write_text(json.dumps(dict(time=time.time(),pid=os.getpid(),jobs=state),indent=2));q.replace(P/'supervisor_status.json')
 if all(state.get(a,{}).get('status')=='complete' or attempts[a]>=3 and a in children and children[a].poll() is not None for a in assign):break
 time.sleep(15)
