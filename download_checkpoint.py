from pathlib import Path
import os,json,time,traceback
os.environ['HF_ENDPOINT']='https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT']='120'
from huggingface_hub import HfApi,snapshot_download
root=Path('/mnt/sfs_turbo/DVD');out=root/'ckpt';state=root/'download_status';state.mkdir(exist_ok=True)
def save(d):
 p=state/'status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
for attempt in range(1,21):
 try:
  info=HfApi(endpoint=os.environ['HF_ENDPOINT']).model_info('FayeHongfeiZhang/DVD',files_metadata=True)
  files=[dict(path=f.rfilename,size=f.size) for f in info.siblings]
  (state/'inventory.json').write_text(json.dumps(dict(repository='FayeHongfeiZhang/DVD',revision=info.sha,files=files,total_bytes=sum(f['size'] or 0 for f in files)),indent=2))
  save(dict(status='downloading',pid=os.getpid(),attempt=attempt,revision=info.sha,total_bytes=sum(f['size'] or 0 for f in files),output=str(out)))
  snapshot_download('FayeHongfeiZhang/DVD',revision=info.sha,local_dir=out,endpoint=os.environ['HF_ENDPOINT'],max_workers=2)
  assert all((out/f['path']).is_file() and (out/f['path']).stat().st_size==f['size'] for f in files)
  save(dict(status='complete',pid=os.getpid(),revision=info.sha,total_bytes=sum(f['size'] or 0 for f in files),files=files,output=str(out)));break
 except Exception:
  save(dict(status='retry_wait',pid=os.getpid(),attempt=attempt,error=traceback.format_exc()));print(traceback.format_exc(),flush=True)
  if attempt==20:raise
  time.sleep(30)
