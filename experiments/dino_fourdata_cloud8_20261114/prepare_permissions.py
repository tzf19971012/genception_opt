from pathlib import Path
import subprocess,json,time
from concurrent.futures import ThreadPoolExecutor,as_completed
P=Path(__file__).parent
targets=[Path('/mnt/sfs_turbo/DVD')/n for n in ['diffsynth','examples','ckpt','experiments/dino_v11_resume_20261113/dino_weights']]
targets += [Path('/mnt/sfs_turbo/t00845730/data/Hypersim-Processed/train'),Path('/mnt/sfs_turbo/t00845730/data/vkitti/data')]
targets += [x for x in Path('/mnt/sfs_turbo/t00845730/data/tartanair').iterdir() if x.is_dir()]
done=[]
with ThreadPoolExecutor(max_workers=4) as ex:
 jobs={ex.submit(subprocess.run,['chmod','-R','a+rX',str(t)],capture_output=True,text=True):t for t in targets}
 for future in as_completed(jobs):
  target=jobs[future];r=future.result();assert r.returncode==0,(str(target),r.stderr[:500])
  done.append(str(target));(P/'permissions_progress.json').write_text(json.dumps(dict(completed=len(done),total=len(targets),targets=done,time=time.time()),indent=2));print('DONE',str(target),flush=True)
(P/'permissions_ready.json').write_text(json.dumps(dict(ready=True,targets=done,time=time.time()),indent=2));(P/'permissions_ready.json').chmod(0o644)
print('PERMISSIONS_READY',flush=True)
