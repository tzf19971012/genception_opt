from pathlib import Path
import json,subprocess,time,re,fcntl,os,numpy as np
P=Path(__file__).resolve().parent;R=P/'da3_native504';lock=(R/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
jobs=[('BlendedMVS_test50_screen200',0,1,2),('iBims-1',0,1,3)]+[('GSO',i,4,i+4) for i in range(4)];children={};states={};merged=set()
def atomic(f,r):q=f.with_suffix('.tmp');q.write_text(json.dumps(r,indent=2));q.replace(f)
def free_cards():
 text=subprocess.check_output(['npu-smi','info'],text=True,timeout=30);card=None;free={}
 for line in text.splitlines():
  m=re.match(r'\|\s*(\d+)\s+910',line)
  if m:card=int(m[1]);continue
  pairs=re.findall(r'(\d+)\s*/\s*(\d+)',line)
  if pairs and int(pairs[-1][1])>=32000:
   used,total=map(int,pairs[-1]);free[card]=total-used
 return free
while True:
 free=free_cards()
 for ds,shard,shards,card in jobs:
  key=ds+':'+str(shard)
  if key not in children and free.get(card,0)>55000:
   part=R/'shards'/ds/f'part_{shard}';part.mkdir(parents=True,exist_ok=True)
   # The single-sample probe used another shard count; archive its metadata, keeping its identical cached prediction.
   for name in ['status.json','summary.json','results.json','manifest.json','protocol.json']:
    f=part/name
    if f.exists():f.rename(part/(name+'.probe'))
   with (part/'console.log').open('a') as log:c=subprocess.Popen(['bash',str(P/'worker_da3_native504.sh'),str(card),ds,str(shard),str(shards)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   children[key]=c;states[key]=dict(status='launched',pid=c.pid,card=card)
  elif key not in children:states[key]=dict(status='waiting_for_free_card',card=card)
  else:
   code=children[key].poll()
   if code is not None:states[key].update(status='complete' if code==0 else 'failed',exit_code=code)
 for ds,shards,expected in [('BlendedMVS_test50_screen200',1,200),('iBims-1',1,100),('GSO',4,1030)]:
  if ds in merged:continue
  if not all(states.get(ds+':'+str(i),{}).get('status')=='complete' for i in range(shards)):continue
  base=json.loads((P/'dvd11'/ds/'manifest.json').read_text());rows=[]
  for shard in range(shards):
   part=R/'shards'/ds/f'part_{shard}';m=json.loads((part/'manifest.json').read_text());assert m['sha256']==base['sha256'];rows+=json.loads((part/'results.json').read_text())
  rows.sort(key=lambda r:r['index']);assert len(rows)==expected and [r['index'] for r in rows]==list(range(expected));assert [r['id'] for r in rows]==[r['id'] for r in base['records']]
  for r in rows:
   for k in ['absrel','delta1','rmse']:assert np.isfinite(r[k]) and r[k]>=0
  dest=R/ds;atomic(dest/'manifest.json',base);atomic(dest/'results.json',rows)
  summary=dict(dataset=ds,arm='da3_native504',count=expected,full=base['full'],metrics={k:float(np.mean([r[k] for r in rows])) for k in ['absrel','delta1','rmse']},alignment='per-image least-squares inverse-depth affine, GT-assisted diagnostic only',matched_manifest_sha256=base['sha256'],completed_shards=shards)
  atomic(dest/'summary.json',summary);merged.add(ds);print('MERGED',json.dumps(summary),flush=True)
  if not (R/'protocol.json').exists():atomic(R/'protocol.json',json.loads((R/'shards'/ds/'part_0/protocol.json').read_text()))
 atomic(R/'campaign_status.json',dict(time=time.time(),pid=os.getpid(),jobs=states,merged=sorted(merged)))
 if len(merged)==3:
  atomic(R/'status.json',dict(status='complete',time=time.time(),datasets={'BlendedMVS_test50_screen200':200,'iBims-1':100,'GSO':1030},total_predictions=1330));break
 if any(s.get('status')=='failed' for s in states.values()):
  atomic(R/'status.json',dict(status='failed',time=time.time(),jobs=states));raise SystemExit(1)
 time.sleep(10)
