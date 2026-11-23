import os,json,signal,subprocess,time
from pathlib import Path
import torch
P=Path('/mnt/sfs_turbo/DVD/experiments/dino_fivedata_212_card7_20261116')
out=P/'training/early_eval_snapshot';out.mkdir(exist_ok=True)
snapshot=out/'trainer.pt'
if not snapshot.exists():os.link(P/'training/last.pt',snapshot)
state=torch.load(snapshot,map_location='cpu',weights_only=False,mmap=True)
step=int(state['step']);del state
assert 240<=step<=260,step
folder=P/'training'/f'checkpoint-step-{step}';folder.mkdir(exist_ok=True)
if not (folder/'trainer.pt').exists():os.link(snapshot,folder/'trainer.pt')
(folder/'ready.json').write_text(json.dumps(dict(step=step,requested_step=250,reason='250 already passed; closest saved checkpoint',checkpoint=str(folder/'trainer.pt'))))
watch=P/'watch_full.py';src=watch.read_text();old="if step%500==0 and (f.parent/'ready.json').exists():"
new=f"if (step%500==0 or step=={step}) and (f.parent/'ready.json').exists():"
assert old in src or new in src
status=json.loads((P/'full_evaluation/status.json').read_text());pid=status['pid']
assert not any(j.get('status')=='evaluating' for j in status['jobs'].values())
assert str(watch).encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
env=dict(x.split('=',1) for x in Path(f'/proc/{pid}/environ').read_bytes().decode().split('\0') if '=' in x)
watch.with_suffix('.before_early_eval.py').write_text(src)
watch.write_text(src.replace(old,new))
os.kill(pid,signal.SIGTERM)
for _ in range(50):
 if not Path(f'/proc/{pid}').exists():break
 time.sleep(.1)
log=open(P/'watch_full.py.log','a')
child=subprocess.Popen(['/data/l00580360/miniconda3/envs/wan14b/bin/python',str(watch)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
receipt=dict(actual_step=step,requested_step=250,watcher_pid=child.pid,checkpoint=str(folder/'trainer.pt'),datasets={'KITTI':652,'NYUv2':654,'DIODE':771},subsequent_frequency=500,time=time.time())
(P/'early_full_evaluation_request.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
