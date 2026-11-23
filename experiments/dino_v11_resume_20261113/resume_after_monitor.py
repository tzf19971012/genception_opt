from pathlib import Path
import json,time,os,subprocess
P=Path(__file__).parent;R=P/'formal_vkitti_dino_2npu_bs4'
while True:
 states=[json.loads((R/f'rank_status_{i}.json').read_text()) for i in range(2)]
 if all(s['status']=='paused' for s in states):
  alive=False
  for s in states:
   try:os.kill(s['pid'],0);alive=True
   except ProcessLookupError:pass
  if not alive:break
 time.sleep(3)
assert states[0]['step']==states[1]['step']
with (P/'logs/formal_dino_2npu_bs4.log').open('ab') as log:child=subprocess.Popen(['/usr/bin/bash',str(P/'run_formal_dino_2npu_bs4.sh')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(P/'monitor_upgrade_resume.json').write_text(json.dumps(dict(pid=child.pid,resume_step=states[0]['step'],world_size=2,cards=[1,4],microbatch_clips=4,effective_clips=8,checkpoint_every=1000,diode_evaluation='full771 every1000 steps',source_checkpoint=str(R/'last.pt')),indent=2))
