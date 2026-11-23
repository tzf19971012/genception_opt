from pathlib import Path
import os,json,subprocess,time,fcntl,traceback,re
P=Path(__file__).parent;E=P/'full_evaluation';E.mkdir(exist_ok=True)
lock=(E/'watch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
PY='/data/l00580360/miniconda3/envs/wan14b/bin/python'
def atomic(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def free(card):
 raw=subprocess.check_output(['npu-smi','info'],text=True,timeout=20);current=None
 for line in raw.splitlines():
  m=re.match(r'\|\s*(\d+)\s+910',line)
  if m:current=m[1]
  v=re.findall(r'(\d+)\s*/\s*(\d+)',line)
  if current==str(card) and v and int(v[-1][1])>=32000:return (int(v[-1][1])-int(v[-1][0]))/1024
 return 0
while True:
 try:
  for ready in sorted((P/'training').glob('checkpoint-step-*/ready.json'),key=lambda p:int(p.parent.name.rsplit('-',1)[1])):
   step=int(ready.parent.name.rsplit('-',1)[1]);ckpt=ready.parent/'trainer.pt'
   for dataset in ['KITTI','NYUv2','DIODE']:
    out=E/str(step)/dataset
    if (out/'summary.json').exists():continue
    gate=open('/mnt/sfs_turbo/DVD/experiments/bmvs_full_eval_20261117.lock','a')
    try:fcntl.flock(gate,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:gate.close();continue
    card=next((c for c in [7,1,2,6,0,3,4,5] if free(c)>26),None)
    if card is None:gate.close();continue
    out.mkdir(parents=True,exist_ok=True);env=os.environ.copy();env.update(ASCEND_RT_VISIBLE_DEVICES=str(card),DVD_MEMORY_FRACTION='.35',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4')
    atomic(E/'status.json',dict(status='evaluating',step=step,dataset=dataset,card=card,pid=os.getpid(),updated=time.time()))
    with (out/'console.log').open('a') as log:
     ret=subprocess.run([PY,str(P/'evaluate_five.py'),'--model','dino','--checkpoint',str(ckpt),'--step',str(step),'--dataset',dataset,'--output',str(out)],env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    gate.close()
    if ret:raise RuntimeError(f'eval failed step={step} dataset={dataset}; see console.log')
  rows=[]
  for f in E.glob('*/*/summary.json'):
   d=json.loads(f.read_text());rows.append(dict(step=int(f.parent.parent.name),dataset=f.parent.name,metrics=d.get('all',d)))
  atomic(E/'summary.json',dict(results=rows,protocol='dvd-full-image-v1',report_only=True));atomic(E/'status.json',dict(status='watching',pid=os.getpid(),updated=time.time(),interval_steps=500))
 except Exception:atomic(E/'error.json',dict(updated=time.time(),error=traceback.format_exc()))
 time.sleep(30)
