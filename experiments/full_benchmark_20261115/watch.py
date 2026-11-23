"""One shared queue for both training arms; full benchmarks every500 updates."""
from pathlib import Path
import csv
import fcntl
import hashlib
import html
import json
import os
import subprocess
import time
import traceback

P = Path(__file__).parent
BASE = P.parent
PY = '/data/l00580360/miniconda3/envs/wan14b/bin/python'
DATASETS = ['KITTI','NYUv2','DIODE']
CARDS = ['1','4']
ARMS = {
    'three': ['dino_threedata_cloud4_20261114/training','dino_v11_resume_20261113/formal_vkitti_dino_2npu_bs4'],
    'four': ['dino_fourdata_cloud8_20261114/training','dino_re10k_expansion_20261114/formal_vkitti_dino_2npu_bs4'],
}
P.mkdir(exist_ok=True)
for n in ['logs','baselines','evaluations']:(P/n).mkdir(exist_ok=True)
lock = (P/'watch.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
jobs = {}
children = {}

def save(name,value):
    f=P/name;q=f.with_suffix('.tmp');q.write_text(json.dumps(value,indent=2));q.replace(f)

_snapshot_seen = {}
def snapshot_latest(run):
    # Training atomically replaces last.pt. Pin its inode before inspecting it.
    source = BASE/run/'last.pt'
    if not source.exists(): return
    st = source.stat(); identity = (st.st_ino, st.st_mtime_ns, st.st_size)
    if _snapshot_seen.get(str(source)) == identity: return
    import torch
    candidate = P/('candidate_'+str(os.getpid())+'.pt')
    try:
        os.link(source,candidate)
        state=torch.load(str(candidate),map_location='cpu',weights_only=False,mmap=True)
        step=int(state['step'])
        if step>0 and step%500==0:
            folder=source.parent/('checkpoint-step-'+str(step));folder.mkdir(exist_ok=True)
            if os.geteuid()==0:
                owner=candidate.stat();os.chown(folder,owner.st_uid,owner.st_gid);folder.chmod(0o755)
            target=folder/'trainer.pt'
            if not target.exists():os.link(candidate,target)
            if not (folder/'ready.json').exists():
                q=folder/'ready.tmp';q.write_text(json.dumps(dict(step=step,checkpoint=str(target),source='atomic last.pt inode snapshot by full evaluation watcher',evaluation_only=True),indent=2));q.replace(folder/'ready.json')
        del state
        _snapshot_seen[str(source)]=identity
    finally:
        candidate.unlink(missing_ok=True)

def add(key,*,model,arm,step,dataset,checkpoint=None):
    if key in jobs:return
    out=P/('baselines' if model!='dino' else 'evaluations')/arm/('step'+str(step))/dataset
    status=out/'status.json'
    completed=status.exists() and json.loads(status.read_text()).get('status')=='complete' and json.loads(status.read_text()).get('full') is True
    jobs[key]=dict(key=key,model=model,arm=arm,step=step,dataset=dataset,checkpoint=checkpoint,output=str(out),status='complete' if completed else 'pending',attempts=0)

def report():
    rows=[]
    for job in jobs.values():
        row={k:job.get(k) for k in ['arm','model','step','dataset','status','output']}
        out=Path(job['output']);status=out/'status.json'
        if status.exists():
            value=json.loads(status.read_text())
            row['progress']=str(value.get('completed',value.get('samples',0)))+'/'+str(value.get('total',{'KITTI':652,'NYUv2':654,'DIODE':771}[job['dataset']]))
        summary=out/'summary.json'
        if job['status']=='complete' and summary.exists():row.update(json.loads(summary.read_text())['all'])
        rows.append(row)
    rows.sort(key=lambda r:(r['dataset'],r['step'],r['arm']))
    save('summary.json',dict(updated_at=time.time(),frequency=500,full_counts={'KITTI':652,'NYUv2':654,'DIODE':771},rows=rows))
    page='<html><meta charset="utf-8"><h1>DVD+DINO full benchmark</h1><p>Every500 optimizer steps; all processed KITTI652, NYUv2654 and DIODE771. GT affine inverse-depth alignment. Evaluation only; no test-driven model selection. Two212 NPU evaluation workers. DA3 and published DVD1.1 references use identical samples and masks.</p><table border="1" cellspacing="0" cellpadding="6"><tr><th>Dataset</th><th>Arm</th><th>Step</th><th>Status</th><th>Progress</th><th>AbsRel</th><th>delta1</th><th>RMSE</th></tr>'
    for row in rows:
        page+='<tr>'+''.join('<td>'+html.escape(str(row.get(k,'')))+'</td>' for k in ['dataset','arm','step','status','progress','absrel','delta1','rmse'])+'</tr>'
    (P/'report.html').write_text(page+'</table></html>')
    if rows:
        fields=['dataset','arm','model','step','status','progress','absrel','delta1','rmse','seconds','output']
        with (P/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    save('status.json',dict(status='watching',pid=os.getpid(),frequency=500,cards=CARDS,updated_at=time.time(),jobs=jobs))

# Preserve already running evaluations across watcher restarts.
class AdoptedEvaluation:
    def __init__(self,pid,output): self.pid=pid; self.output=Path(output); self.returncode=None
    def poll(self):
        proc=Path('/proc')/str(self.pid)/'cmdline'
        if proc.exists() and proc.read_bytes():return None
        status=self.output/'status.json'
        complete=status.exists() and json.loads(status.read_text()).get('status')=='complete'
        self.returncode=0 if complete else 1
        return self.returncode
old_status=P/'status.json'
if old_status.exists():
    for key,job in json.loads(old_status.read_text()).get('jobs',{}).items():
        jobs[key]=job
        if job.get('status')=='evaluating':
            proc=Path('/proc')/str(job.get('pid',0))/'cmdline'
            if proc.exists() and str(P/'evaluate.py').encode() in proc.read_bytes() and job['output'].encode() in proc.read_bytes():
                children[key]=(AdoptedEvaluation(job['pid'],job['output']),job['card'])
            else:job['status']='pending'

save('launch.json',dict(pid=os.getpid(),frequency=500,arms=ARMS,cards=CARDS,datasets=DATASETS,full_counts={'KITTI':652,'NYUv2':654,'DIODE':771}))
while True:
    try:
        for model in ['dvd11','da3']:
            for ds in DATASETS:add(model+':'+ds,model=model,arm=model,step=0,dataset=ds)
        for arm,runs in ARMS.items():
            for run in runs: snapshot_latest(run)
            found={}
            for run in reversed(runs):
                for f in (BASE/run).glob('checkpoint-step-*/ready.json'):
                    receipt=json.loads(f.read_text());step=int(receipt['step'])
                    if step%500==0:found[step]=receipt['checkpoint']
            for step,checkpoint in sorted(found.items()):
                for ds in DATASETS:add(arm+':'+str(step)+':'+ds,model='dino',arm=arm,step=step,dataset=ds,checkpoint=checkpoint)
        manual=P/'manual_checkpoints.json'
        for entry in (json.loads(manual.read_text()) if manual.exists() else []):
            for ds in DATASETS:add(entry['arm']+':'+str(entry['step'])+':'+ds,model='dino',arm=entry['arm'],step=int(entry['step']),dataset=ds,checkpoint=entry['checkpoint'])
        for key,(child,card) in list(children.items()):
            if child.poll() is None:continue
            job=jobs[key];status=Path(job['output'])/'status.json'
            value=json.loads(status.read_text()) if status.exists() else {}
            job.update(status='complete' if child.returncode==0 and value.get('status')=='complete' and value.get('full') else 'failed',returncode=child.returncode)
            del children[key]
        used={card for child,card in children.values()}
        for card in CARDS:
            if card in used:continue
            candidates=[j for j in jobs.values() if j['status']=='pending' or (j['status']=='failed' and j['attempts']<2)]
            if not candidates:break
            job=min(candidates,key=lambda j:(0 if j['model']=='dino' and j['step']==1500 else 1 if j['arm']=='four' and j['step']==1512 else 2,0 if j['model']=='dvd11' else 1 if j['model']=='dino' else 2,j['step'],DATASETS.index(j['dataset']),j['arm']))
            out=Path(job['output']);out.mkdir(parents=True,exist_ok=True)
            env=os.environ.copy();env.update(ASCEND_RT_VISIBLE_DEVICES=card,OMP_NUM_THREADS='4')
            for k in ['RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT']:env.pop(k,None)
            argv=[PY,'-u',str(P/'evaluate.py'),'--model',job['model'],'--step',str(job['step']),'--dataset',job['dataset'],'--output',str(out)]
            if job['checkpoint']:argv+=['--checkpoint',job['checkpoint']]
            with (P/'logs'/(job['key'].replace(':','_')+'.log')).open('a') as log:
                child=subprocess.Popen(argv,env=env,cwd='/mnt/sfs_turbo/DVD',stdout=log,stderr=subprocess.STDOUT)
            job.update(status='evaluating',pid=child.pid,card=card,attempts=job['attempts']+1)
            children[job['key']]=(child,card)
        report()
    except Exception:save('error.json',dict(time=time.time(),error=traceback.format_exc()))
    time.sleep(20)
