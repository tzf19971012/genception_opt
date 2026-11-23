"""Dedicated 14B benchmark queue; full public splits every1000 optimizer updates."""
import os,json,time,csv,fcntl,subprocess,traceback,re
from pathlib import Path
R=Path(__file__).resolve().parent;OUT=R/'evaluation';OUT.mkdir(exist_ok=True)
lock=(OUT/'watch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
jobs={};child=None;current=None
def atomic(p,d):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def free_gib(card):
    text=subprocess.run(['npu-smi','info'],capture_output=True,text=True,timeout=15).stdout;active=None
    for line in text.splitlines():
        m=re.match(r'\|\s*(\d+)\s+910',line)
        if m:active=int(m[1]);continue
        if active==card:
            values=re.findall(r'(\d+)\s*/\s*(\d+)',line)
            if values and int(values[-1][1])>=32000:
                used,total=map(int,values[-1]);return (total-used)/1024
    return 0
env=os.environ.copy();env['ASCEND_RT_VISIBLE_DEVICES']='7';env['OMP_NUM_THREADS']='4'
for k in ['RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT']:env.pop(k,None)
while True:
    try:
        for arm in ['baseline','dino']:
            for f in (R/arm).glob('checkpoint-step-*/ready.json'):
                ckpt=json.loads(f.read_text());step=int(ckpt['step'])
                if step%1000:continue
                for dataset in ['KITTI','NYUv2','DIODE']:
                    key=f'{arm}:{step}:{dataset}';dest=OUT/arm/f'step{step}'/dataset
                    if key not in jobs:
                        s=dest/'status.json';complete=s.exists() and json.loads(s.read_text()).get('status')=='complete'
                        jobs[key]=dict(arm=arm,step=step,dataset=dataset,checkpoint=ckpt['checkpoint'],output=str(dest),status='complete' if complete else 'pending',attempts=0)
        manual=OUT/'manual_checkpoints.json'
        for ckpt in (json.loads(manual.read_text()) if manual.exists() else []):
            arm=ckpt['arm'];step=int(ckpt['step'])
            for dataset in ['KITTI','NYUv2','DIODE']:
                key=f'{arm}:{step}:{dataset}';dest=OUT/arm/f'step{step}'/dataset
                if key not in jobs:
                    s=dest/'status.json';complete=s.exists() and json.loads(s.read_text()).get('status')=='complete'
                    jobs[key]=dict(arm=arm,step=step,dataset=dataset,checkpoint=ckpt['checkpoint'],output=str(dest),status='complete' if complete else 'pending',attempts=0)
        if child is not None and child.poll() is not None:
            j=jobs[current];p=Path(j['output'])/'status.json';s=json.loads(p.read_text()) if p.exists() else {}
            j['status']='complete' if child.returncode==0 and s.get('full') and s.get('status')=='complete' else 'failed'
            child=None;current=None
        if child is None and (R/'probe/restore_verified.json').exists() and free_gib(7)>48:
            pending=[(k,v) for k,v in jobs.items() if v['status']=='pending' or(v['status']=='failed' and v['attempts']<2)]
            if pending:
                current,j=min(pending,key=lambda kv:(kv[1]['step'],kv[1]['dataset'],kv[1]['arm']))
                dest=Path(j['output']);dest.mkdir(parents=True,exist_ok=True)
                with (dest/'console.log').open('a') as log:
                    child=subprocess.Popen(['/data/l00580360/miniconda3/envs/wan14b/bin/python','-u',str(R/'evaluate.py'),'--model',j['arm'],'--checkpoint',j['checkpoint'],'--step',str(j['step']),'--dataset',j['dataset'],'--output',str(dest)],env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                j.update(status='evaluating',pid=child.pid,attempts=j['attempts']+1)
        rows=[]
        for key,j in jobs.items():
            p=Path(j['output'])/'summary.json';row={k:j[k] for k in ['arm','step','dataset','status']}
            if j['status']=='complete' and p.exists():row.update(json.loads(p.read_text())['all'])
            rows.append(row)
        atomic(OUT/'status.json',dict(time=time.time(),pid=os.getpid(),card=7,every=1000,jobs=jobs))
        atomic(OUT/'summary.json',dict(rows=rows))
        keys=['arm','step','dataset','status','absrel','delta1','rmse','seconds']
        with (OUT/'summary.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    except Exception:atomic(OUT/'error.json',dict(time=time.time(),traceback=traceback.format_exc()))
    time.sleep(20)
