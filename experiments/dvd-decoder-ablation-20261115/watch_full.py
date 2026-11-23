"""Full external benchmarks for paired decoder ablation, every1000 updates."""
from pathlib import Path
import csv
import fcntl
import html
import json
import os
import re
import subprocess
import time
import traceback

P=Path(__file__).resolve().parent
E=P/'full_evaluation'
E.mkdir(exist_ok=True)
lock=(E/'watch.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
PY='/data/l00580360/miniconda3/envs/wan14b/bin/python'
DATASETS=['KITTI','NYUv2','DIODE']
CARDS=['1','4']
jobs={}
children={}


def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2))
    tmp.replace(path)


def free_gib(card):
    raw=subprocess.check_output(['npu-smi','info'],text=True,timeout=15)
    current=None
    for line in raw.splitlines():
        match=re.match(r'\|\s*(\d+)\s+910',line)
        if match:current=match[1]
        values=re.findall(r'(\d+)\s*/\s*(\d+)',line)
        if current==card and values and int(values[-1][1])>=32000:
            used,total=map(int,values[-1])
            return (total-used)/1024
    return 0.


def scan():
    for checkpoint in sorted((P/'training').glob('checkpoint-step-*.pt')):
        step=int(checkpoint.stem.rsplit('-',1)[1])
        if step%1000:continue
        for arm in ['decoder','blocks']:
            for dataset in DATASETS:
                key=f'{arm}:{step}:{dataset}'
                if key in jobs:continue
                out=E/arm/f'step{step}'/dataset
                out.mkdir(parents=True,exist_ok=True)
                marker=out/'status.json'
                complete=marker.exists() and json.loads(marker.read_text()).get('full') is True
                jobs[key]=dict(arm=arm,step=step,dataset=dataset,checkpoint=str(checkpoint),
                               output=str(out),status='complete' if complete else 'pending',attempts=0)


def report():
    rows=[]
    for dataset in DATASETS:
        source=P.parent/'full_benchmark_20261115/baselines/dvd11/step0'/dataset
        status=json.loads((source/'status.json').read_text())
        assert status.get('full') is True and status['status']=='complete'
        summary=json.loads((source/'summary.json').read_text())['all']
        rows.append(dict(arm='published_dvd',step=0,dataset=dataset,status='complete',
                         progress=f"{status['samples']}/{status['samples']}",**summary))
    for job in jobs.values():
        row={k:job[k] for k in ['arm','step','dataset','status','output']}
        marker=Path(job['output'])/'status.json'
        if marker.exists():
            status=json.loads(marker.read_text())
            row['progress']=f"{status.get('completed',status.get('samples',0))}/{status.get('total',{'KITTI':652,'NYUv2':654,'DIODE':771}[job['dataset']])}"
            if status.get('full') is True and status['status']=='complete':
                row.update(json.loads((marker.parent/'summary.json').read_text())['all'])
        rows.append(row)
    save(E/'status.json',dict(pid=os.getpid(),updated_at=time.time(),frequency=1000,
                             cards=CARDS,jobs=jobs))
    save(E/'summary.json',dict(updated_at=time.time(),rows=rows,frequency=1000))
    with (E/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['arm','step','dataset','status','progress','absrel','delta1','rmse','seconds','output'])
        writer.writeheader();writer.writerows(rows)
    page=['<!doctype html><meta charset="utf-8"><h1>DVD decoder ablation: full benchmarks</h1>',
          '<p>No DINO; frozen original DVD DiT; decoder only vs DiT block features + decoder. KITTI652 / NYUv2654 / DIODE771 every1000 optimizer updates. Identical processed evaluation split, masks, inverse-depth scale/shift alignment. Published DVD baseline reused from identical full evaluation. These datasets are not training inputs.</p>',
          '<table border="1"><tr>'+''.join('<th>'+k+'</th>' for k in ['Dataset','Arm','Step','Status','Progress','AbsRel','delta1','RMSE'])+'</tr>']
    for row in sorted(rows,key=lambda x:(x['dataset'],x['step'],x['arm'])):
        page.append('<tr>'+''.join('<td>'+html.escape(str(row.get(k,'')))+'</td>' for k in ['dataset','arm','step','status','progress','absrel','delta1','rmse'])+'</tr>')
    (E/'report.html').write_text(''.join(page)+'</table>')


class Adopted:
    def __init__(self,pid,output):
        self.pid=pid;self.output=Path(output);self.returncode=None
    def poll(self):
        proc=Path('/proc')/str(self.pid)/'cmdline'
        if proc.exists() and proc.read_bytes():return None
        marker=self.output/'status.json'
        value=json.loads(marker.read_text()) if marker.exists() else {}
        self.returncode=0 if value.get('full') is True and value.get('status')=='complete' else 1
        return self.returncode


if (E/'status.json').exists():
    for key,job in json.loads((E/'status.json').read_text()).get('jobs',{}).items():
        if job['step']%1000:continue
        jobs[key]=job
        if job['status']=='evaluating':
            proc=Path('/proc')/str(job.get('pid',0))/'cmdline'
            if proc.exists() and str(P/'evaluate_full.py').encode() in proc.read_bytes() and job['output'].encode() in proc.read_bytes():
                children[key]=(Adopted(job['pid'],job['output']),job['card'])
            else:job['status']='pending'


while True:
    try:
        scan()
        for key,(child,card) in list(children.items()):
            if child.poll() is None:continue
            job=jobs[key]
            marker=Path(job['output'])/'status.json'
            result=json.loads(marker.read_text()) if marker.exists() else {}
            job['status']='complete' if child.returncode==0 and result.get('full') is True else 'failed'
            job['returncode']=child.returncode
            del children[key]
        used={card for child,card in children.values()}
        for card in CARDS:
            if card in used or free_gib(card)<14:continue
            pending=[(key,j) for key,j in jobs.items() if j['status']=='pending' or (j['status']=='failed' and j['attempts']<2)]
            if not pending:continue
            key,job=min(pending,key=lambda x:(x[1]['step'],DATASETS.index(x[1]['dataset']),x[1]['arm']))
            env=os.environ.copy();env.update(ASCEND_RT_VISIBLE_DEVICES=card,OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1')
            for k in ['RANK','LOCAL_RANK','WORLD_SIZE','MASTER_ADDR','MASTER_PORT']:env.pop(k,None)
            command=[PY,'-u',str(P/'evaluate_full.py'),'--model',job['arm'],'--checkpoint',job['checkpoint'],
                     '--step',str(job['step']),'--dataset',job['dataset'],'--output',job['output']]
            with (E/(key.replace(':','_')+'.log')).open('ab') as f:
                child=subprocess.Popen(command,cwd='/mnt/sfs_turbo/DVD',env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            job.update(status='evaluating',pid=child.pid,card=card,attempts=job['attempts']+1)
            children[key]=(child,card)
        report()
    except Exception:save(E/'error.json',dict(time=time.time(),error=traceback.format_exc()))
    time.sleep(20)
