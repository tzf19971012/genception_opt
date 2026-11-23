from pathlib import Path
import json,os,subprocess,time,fcntl,csv,re,traceback
P=Path(__file__).parent;E=P/'full_evaluation';E.mkdir(exist_ok=True)
lock=(E/'watch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
PY='/data/l00580360/miniconda3/envs/wan14b/bin/python';jobs={};child=None;active=None

def save(path,value):
 q=path.with_suffix('.tmp');q.write_text(json.dumps(value,indent=2));q.replace(path)
def free(card):
 raw=subprocess.check_output(['npu-smi','info'],text=True,timeout=20);current=None
 for line in raw.splitlines():
  m=re.match(r'\|\s*(\d+)\s+910',line)
  if m:current=m[1]
  values=re.findall(r'(\d+)\s*/\s*(\d+)',line)
  if current==str(card) and values and int(values[-1][1])>=32000:
   used,total=map(int,values[-1]);return (total-used)/1024
 return 0

def external_live(job):
 try:
  state=json.loads((Path(job['output'])/'status.json').read_text())
  if state.get('status') not in ['loading','evaluating']:return False
  proc=Path('/proc')/str(state['pid'])/'cmdline'
  return proc.exists() and str(job['output']).encode() in proc.read_bytes()
 except (FileNotFoundError,KeyError,json.JSONDecodeError):return False

while True:
 try:
  candidates=[]
  for f in (P/'training').glob('checkpoint-step-*/trainer.pt'):
   step=int(f.parent.name.rsplit('-',1)[1])
   if (step-2500)%500==0 and (f.parent/'ready.json').exists():candidates.append((step,f))
  for step,f in candidates:
   for dataset in ['KITTI','NYUv2','DIODE']:
    key=f'{step}:{dataset}'
    if key not in jobs:
     out=E/f'step{step}'/dataset;out.mkdir(parents=True,exist_ok=True)
     jobs[key]=dict(step=step,dataset=dataset,checkpoint=str(f),output=str(out),attempts=0,status='pending')
    job=jobs[key];marker=Path(job['output'])/'status.json'
    if marker.exists():
     st=json.loads(marker.read_text())
     if st.get('status')=='complete' and st.get('full') is True:job['status']='complete'
  if child is not None and child.poll() is not None:
   job=jobs[active]
   if job['status']!='complete':job['status']='failed' if job['attempts']>=2 else 'pending'
   child=None;active=None
  if child is None and not any(external_live(j) for j in jobs.values()):
   pending=[(k,j) for k,j in jobs.items() if j['status']=='pending']
   if pending and free(0)>22:
    active,job=pending[0];job['attempts']+=1;job['status']='evaluating'
    env=os.environ.copy();env.update(ASCEND_RT_VISIBLE_DEVICES='0',OMP_NUM_THREADS='4',HCCL_WHITELIST_DISABLE='1')
    cmd=[PY,str(P/'evaluate_pixel.py'),'--model','dino','--checkpoint',job['checkpoint'],'--step',str(job['step']),'--dataset',job['dataset'],'--output',job['output']]
    with (E/f'{active.replace(":","_")}.log').open('a') as log:child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
    job['pid']=child.pid
  rows=[]
  for j in jobs.values():
   r={k:j[k] for k in ['step','dataset','status']};out=Path(j['output']);st=out/'status.json'
   if st.exists():
    v=json.loads(st.read_text());r['completed']=v.get('completed',v.get('samples',0))
   if j['status']=='complete':r.update(json.loads((out/'summary.json').read_text())['all'])
   rows.append(r)
  save(E/'status.json',dict(pid=os.getpid(),updated_at=time.time(),status='watching',frequency=500,offset=2500,card=0,jobs=jobs))
  save(E/'summary.json',dict(rows=rows,alignment='per-image inverse-depth affine GT alignment',report_only=True))
  with (E/'summary.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=['step','dataset','status','completed','absrel','delta1','rmse','seconds']);w.writeheader();w.writerows(rows)
 except Exception:save(E/'watch_error.json',dict(time=time.time(),error=traceback.format_exc()))
 time.sleep(30)
