from pathlib import Path
import os,json,time,subprocess,re
P=Path(__file__).parent;evaldir=Path('/mnt/sfs_turbo/t00845730/rgbd_video_gen_gae/reports/gae_projection_convergence_test10_20261113')
state=P/'baseline_queue_status.json'
while True:
 s=json.loads((evaldir/'status.json').read_text())
 text=subprocess.run(['npu-smi','info'],capture_output=True,text=True).stdout;card=None;free=0
 for line in text.splitlines():
  m=re.match(r'\|\s*(\d+)\s+910',line)
  if m:card=int(m[1]);continue
  if card==4:
   pairs=re.findall(r'(\d+)\s*/\s*(\d+)',line)
   if pairs and int(pairs[-1][1])>32000:used,total=map(int,pairs[-1]);free=(total-used)/1024
 if s['status']=='complete' and free>40:break
 state.write_text(json.dumps(dict(status='waiting_for_card4_after_camera_evaluation',pid=os.getpid(),camera_status=s['status'],free_gib=free),indent=2));time.sleep(20)
env=os.environ.copy();env['ASCEND_RT_VISIBLE_DEVICES']='4'
with (P/'logs/formal_baseline.log').open('ab') as log:child=subprocess.Popen(['/data/l00580360/miniconda3/envs/wan14b/bin/python','-u',str(P/'train_formal.py'),'--arm','baseline'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
state.write_text(json.dumps(dict(status='launched',pid=child.pid,card=4),indent=2))
