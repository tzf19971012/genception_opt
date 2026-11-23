from pathlib import Path
import os,json,time,subprocess
P=Path(__file__).parent;receipt=P/'two_npu_launch.json'
if receipt.exists():
 d=json.loads(receipt.read_text())
 try:os.kill(d['pid'],0);print('ALREADY_RUNNING',d['pid']);raise SystemExit(0)
 except ProcessLookupError:pass
while True:
 s=json.loads((P/'formal_vkitti_dino/status.json').read_text());b=json.loads((P/'formal_vkitti_baseline/status.json').read_text())
 if s['status']=='paused' and b['status']=='paused':
  alive=False
  for pid in [s['pid'],b['pid']]:
   try:os.kill(pid,0);alive=True
   except ProcessLookupError:pass
  if not alive:break
 time.sleep(3)
with (P/'logs/formal_dino_2npu_bs4.log').open('ab') as log:child=subprocess.Popen(['/usr/bin/bash',str(P/'run_formal_dino_2npu_bs4.sh')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
d=dict(pid=child.pid,cards=[1,4],world_size=2,microbatch_clips_per_rank=4,accumulation=1,effective_batch_clips=8,resume_step=s['step'],baseline_paused_step=b['step'],checkpoint=str(P/'formal_vkitti_dino/last.pt'),learning_rate=1e-5,launcher=str(P/'run_formal_dino_2npu_bs4.sh'));receipt.write_text(json.dumps(d,indent=2));print(json.dumps(d),flush=True)
