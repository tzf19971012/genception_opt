from pathlib import Path
import json,time,fcntl,os,statistics
P=Path('/mnt/sfs_turbo/DVD/experiments/dino_fourdata_to2500_20261116/full_evaluation');P.mkdir(exist_ok=True);lock=(P/'domain_analysis.lock').open('a')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:raise SystemExit(0)
def save(name,value):
 p=P/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2));t.replace(p)
for _ in range(5760):
 ready=True
 for dataset,count in [('KITTI',652),('NYUv2',654),('DIODE',771)]:
  f=P/'step2500'/dataset/'status.json'
  if not f.exists() or json.loads(f.read_text()).get('status')!='complete':ready=False;break
 if not ready:
  save('domain_analysis_status.json',dict(status='waiting_for_full_step2500_evaluation',pid=os.getpid(),updated_at=time.time()));time.sleep(30);continue
 comparison={}
 for label,root in [('four2500',P/'step2500/DIODE'),('three2500',Path('/mnt/sfs_turbo/DVD/experiments/full_benchmark_20261115/evaluations/three/step2500/DIODE')),('four2000',Path('/mnt/sfs_turbo/DVD/experiments/full_benchmark_20261115/evaluations/four/step2000/DIODE'))]:
  rows=json.loads((root/'results.json').read_text())['samples'];assert len(rows)==771
  comparison[label]={}
  for domain in ['all','indoor','outdoor']:
   rs=[r for r in rows if domain=='all' or r['domain']==domain];comparison[label][domain]=dict(n=len(rs),absrel=statistics.mean(r['absrel'] for r in rs),delta1=statistics.mean(r['delta1'] for r in rs),median_absrel=statistics.median(r['absrel'] for r in rs))
 save('diode_domain_step2500.json',dict(status='complete',comparisons=comparison,scope='same evaluation only; no training selection'))
 save('domain_analysis_status.json',dict(status='complete',pid=os.getpid(),updated_at=time.time(),result=str(P/'diode_domain_step2500.json')));break
