from pathlib import Path
import os,sys,json,time,subprocess,traceback,shutil
P=Path(__file__).parent;BASE=P.parent;PY=sys.executable
THREE=BASE/'dino_threedata_cloud4_20261114'
def save(name,x):
 x.update(time=time.time());q=P/(name+'.tmp');q.write_text(json.dumps(x,indent=2));q.replace(P/name)
def command(root):return [PY,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=4',str(root/'train_distributed.py'),'--arm','dino']
def probe(batch):
 out=P/'probes'/('batch'+str(batch));out.mkdir(parents=True,exist_ok=True)
 src=P/'formal_vkitti_dino_2npu_bs4/last.pt'
 env=os.environ.copy();env.update(ASCEND_RT_VISIBLE_DEVICES='0,1,2,3',DVD_MICRO_BATCH=str(batch),DVD_PROBE_UPDATES='4',DVD_OUTPUT_DIR=str(out),DVD_INITIAL_CHECKPOINT=str(src))
 shutil.copyfile(P/'training/validation_manifest.json',out/'validation_manifest.json')
 save('cloud_status.json',dict(status='batch_probe',microbatch=batch,output=str(out)))
 with (out/'console.log').open('w') as log:r=subprocess.run(command(P),env=env,cwd=str(P),stdout=log,stderr=subprocess.STDOUT)
 status=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
 if r.returncode or status.get('status')!='complete':
  log=(out/'console.log').read_text(errors='replace')
  if any(k in log.lower() for k in ['out of memory','alloc failed','memory allocation error','err01000']):
   save('probe_batch'+str(batch)+'.json',dict(passed=False,reason='OOM',output=str(out)));return False
  raise RuntimeError('batch probe failed for non-OOM reason; inspect '+str(out/'console.log'))
 rows=[json.loads(l) for l in (out/'train_rank0.jsonl').read_text().splitlines()]
 # Last recorded update is3;4th RE10K update statuscomplete has no metrics.
 # Also inspect per-rank peak recorded; terminal peak saved by probe extension.
 peaks=[]
 for f in out.glob('probe_peak_rank*.json'):peaks.append(json.loads(f.read_text()))
 assert len(peaks)==4
 limit=min(x['total_gib'] for x in peaks)-5
 peak=max(x['peak_reserved_gib'] for x in peaks);good=peak<=limit
 save('probe_batch'+str(batch)+'.json',dict(passed=good,reason='within5GiBmargin' if good else 'reserve_margin',peak_reserved_gib=peak,budget_gib=limit,rank_peaks=peaks,output=str(out)))
 return good
try:
 import torch,torch_npu
 assert torch.npu.is_available() and torch.npu.device_count()==8
 save('cloud_hardware_verified.json',dict(passed=True,npus=8,host=os.uname().nodename,python=PY,torch=torch.__version__,torch_npu=torch_npu.__version__))
 low=0;high=None;candidate=4
 while high is None:
  if probe(candidate):low=candidate;candidate*=2
  else:high=candidate
  assert candidate<=512,'unexpected capacity; review probe scaling'
 while high-low>2:
  mid=((high+low)//4)*2
  if mid<=low:break
  if probe(mid):low=mid
  else:high=mid
 assert low>=2,'even minimum video microbatch cannot fit'
 save('batch_selection.json',dict(microbatch=low,world_size_per_experiment=4,effective_batch_per_experiment=low*4,learning_rate=1e-5,margin_gib=5,selection='largest even tested4-update microbatch passing all4ranks'))
 save('handoff_requested.json',dict(microbatch=low,world_size_per_experiment=4,request='pause both212 branches at safe checkpoint; preserve optimizer and rank RNG; pin latest exact checkpoints'))
 save('cloud_status.json',dict(status='waiting_latest212_checkpoints',microbatch=low))
 while not (P/'handoff_ready.json').exists():time.sleep(5)
 handoff=json.loads((P/'handoff_ready.json').read_text());assert handoff['status']=='ready'
 children=[]
 for label,root,cards in [('three',THREE,'0,1,2,3'),('four',P,'4,5,6,7')]:
  env=os.environ.copy();env.update(ASCEND_RT_VISIBLE_DEVICES=cards,DVD_MICRO_BATCH=str(low),DVD_PROBE_UPDATES='0');env.pop('DVD_INITIAL_CHECKPOINT',None);env.pop('DVD_OUTPUT_DIR',None)
  log=(root/'training_console.log').open('a');child=subprocess.Popen(command(root),env=env,cwd=str(root),stdout=log,stderr=subprocess.STDOUT)
  children.append((label,root,child));print('LAUNCHED',label,child.pid,flush=True)
 save('cloud_status.json',dict(status='training_processes_launched',microbatch=low,effective_batch=low*4,children={label:child.pid for label,root,child in children},handoff=handoff))
 results={}
 for label,root,child in children:results[label]=child.wait()
 save('cloud_status.json',dict(status='complete' if all(x==0 for x in results.values()) else 'failed',returncodes=results))
 assert all(x==0 for x in results.values())
except Exception:
 save('cloud_status.json',dict(status='failed',error=traceback.format_exc()));raise
