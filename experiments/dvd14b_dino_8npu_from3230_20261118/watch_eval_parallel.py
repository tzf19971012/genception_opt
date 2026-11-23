"""Three independent full-dataset evaluation workers, preserving live legacy jobs."""
import os,json,time,csv,fcntl,subprocess,traceback,re
from pathlib import Path
R=Path(__file__).resolve().parent;OUT=R/'evaluation';OUT.mkdir(exist_ok=True)
lock=(OUT/'watch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
CARDS=[3,4,5];jobs={};children={}
def atomic(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def completed(j):
 p=Path(j['output'])/'status.json'
 if not p.exists():return False
 s=json.loads(p.read_text());return s.get('status')=='complete' and s.get('full') is True and s.get('samples')=={'KITTI':652,'NYUv2':654,'DIODE':771}[j['dataset']]
def memory():
 text=subprocess.check_output(['npu-smi','info'],text=True,timeout=20);card=None;result={}
 for line in text.splitlines():
  m=re.match(r'\|\s*(\d+)\s+910',line)
  if m:card=int(m[1]);continue
  pairs=re.findall(r'(\d+)\s*/\s*(\d+)',line)
  if pairs and int(pairs[-1][1])>=32000:
   used,total=map(int,pairs[-1]);result[card]=(total-used)/1024
 return result
class Adopted:
 def __init__(self,pid,j):self.pid=pid;self.j=j
 def poll(self):
  p=Path('/proc')/str(self.pid)/'cmdline'
  if p.exists() and p.read_bytes():return None
  return 0 if completed(self.j) else 1
old=OUT/'status.json'
if old.exists():jobs=json.loads(old.read_text()).get('jobs',{})
# Recover children even if the old monitor exited between launch and status write.
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:
  raw=(proc/'cmdline').read_bytes();args=raw.split(b'\0')
  if str(R/'evaluate.py').encode() not in args:continue
  ppid=int(next(x for x in (proc/'status').read_text().splitlines() if x.startswith('PPid:')).split()[1]);parent=Path('/proc')/str(ppid)/'cmdline'
  if parent.exists() and str(R/'evaluate.py').encode() in parent.read_bytes().split(b'\0'):continue
  cmd=raw.replace(b'\0',b' ').decode()
  for key,j in jobs.items():
   if j['output']+' ' in cmd or cmd.endswith(j['output']):
    assert key not in children
    env=(proc/'environ').read_bytes().split(b'\0');value=next(x for x in env if x.startswith(b'ASCEND_RT_VISIBLE_DEVICES=')).split(b'=',1)[1];card=int(value)
    children[key]=(Adopted(int(proc.name),j),card);j.update(status='evaluating',pid=int(proc.name),card=card)
 except (FileNotFoundError,ProcessLookupError,PermissionError):continue
for key,j in jobs.items():
 if completed(j):j['status']='complete'
 elif key not in children and j['status']=='evaluating':j['status']='pending'
atomic(OUT/'parallel_launch.json',dict(pid=os.getpid(),cards=CARDS,adopted=[dict(key=k,pid=v[0].pid,card=v[1]) for k,v in children.items()],time=time.time(),priority_step=500))
while True:
 try:
  checkpoints=[]
  for arm in ['dino']:
   for f in list((R/arm).glob('checkpoint-step-*/ready.json'))+list((R/'resume5901_to10000_20261120').glob('checkpoint-step-*/ready.json'))+list((R/'resume8378_to10000_20261123').glob('checkpoint-step-*/ready.json')):
    c=json.loads(f.read_text())
    if int(c['step'])%500==0:checkpoints.append(c)
  f=OUT/'manual_checkpoints.json'
  if f.exists():checkpoints+=json.loads(f.read_text())
  for c in checkpoints:
   arm=c['arm'];step=int(c['step'])
   for dataset in ['KITTI','NYUv2','DIODE']:
    key=f'{arm}:{step}:{dataset}'
    if key not in jobs:
     dest=OUT/arm/f'step{step}'/dataset;j=dict(arm=arm,step=step,dataset=dataset,checkpoint=c['checkpoint'],output=str(dest),status='pending',attempts=0);j['status']='complete' if completed(j) else 'pending';jobs[key]=j
  for key,(child,card) in list(children.items()):
   if child.poll() is not None:
    j=jobs[key];j['status']='complete' if completed(j) else 'failed';del children[key]
  free=memory();occupied={v[1] for v in children.values()}
  for card in CARDS:
   if card in occupied or free.get(card,0)<48:continue
   pending=[(k,j) for k,j in jobs.items() if j['status']=='pending' or j['status']=='failed' and j['attempts']<2]
   if not pending:break
   key,j=min(pending,key=lambda x:(0 if x[1]['step']==500 else 1,x[1]['step'],x[1]['dataset'],x[1]['arm']))
   dest=Path(j['output']);dest.mkdir(parents=True,exist_ok=True);env=os.environ.copy();env.update(ASCEND_RT_VISIBLE_DEVICES=str(card),OMP_NUM_THREADS='4',DVD_EVAL_MEMORY_FRACTION='.7')
   for k in ['RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT']:env.pop(k,None)
   with (dest/'console.log').open('a') as log:child=subprocess.Popen(['/data/l00580360/miniconda3/envs/wan14b/bin/python','-u',str(R/'evaluate.py'),'--model',j['arm'],'--checkpoint',j['checkpoint'],'--step',str(j['step']),'--dataset',j['dataset'],'--output',str(dest)],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
   j.update(status='evaluating',pid=child.pid,card=card,attempts=j['attempts']+1);children[key]=(child,card);occupied.add(card)
  rows=[]
  for j in jobs.values():
   row={k:j[k] for k in ['arm','step','dataset','status']};f=Path(j['output'])/'summary.json'
   if j['status']=='complete' and f.exists():row.update(json.loads(f.read_text())['all'])
   rows.append(row)
  atomic(OUT/'status.json',dict(time=time.time(),pid=os.getpid(),cards=CARDS,every=500,priority_step=500,jobs=jobs))
  atomic(OUT/'summary.json',dict(rows=rows))
  with (OUT/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=['arm','step','dataset','status','absrel','delta1','rmse','seconds']);w.writeheader();w.writerows(rows)
 except Exception:atomic(OUT/'parallel_error.json',dict(time=time.time(),traceback=traceback.format_exc()))
 time.sleep(15)
