import os,signal,json,ssl,urllib.request,hashlib,time,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import certifi
ROOT=Path('/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117');TARGET=ROOT/'text_encoder'
# Stop only our previous serial downloader before reusing its partial file.
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:args=(p/'cmdline').read_bytes().split(b'\0')
 except OSError:continue
 if len(args)>1 and args[1]==str(ROOT/'download_text_encoder.py').encode():os.kill(int(p.name),signal.SIGTERM)
time.sleep(.2)
meta=json.loads((ROOT/'text_encoder_manifest.json').read_text());rows=[r for r in meta['files'] if r['rfilename'].startswith('model-') and r['rfilename'].endswith('.safetensors')]
ctx=ssl.create_default_context(cafile=certifi.where());lock=threading.Lock();complete=0;total=sum(r['size'] for r in rows);start=time.time()
def status(**kw):
 p=ROOT/'text_download_status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(dict(status='downloading_ranges',bytes=complete,total_bytes=total,seconds=time.time()-start,**kw),indent=2));q.replace(p)
def url(name):return 'https://hf-mirror.com/'+meta['repo']+'/resolve/'+meta['revision']+'/'+name+'?download=true'
def fetch(req):return urllib.request.urlopen(req,context=ctx,timeout=45)
def one_range(name,fd,lo,hi):
 global complete
 for attempt in range(4):
  try:
   req=urllib.request.Request(url(name),headers={'Range':f'bytes={lo}-{hi}'})
   with fetch(req) as src:
    if src.status!=206 or not src.headers.get('Content-Range','').startswith(f'bytes {lo}-'):raise ValueError('range not honored')
    offset=lo
    while True:
     block=src.read(1024**2)
     if not block:break
     if offset+len(block)>hi+1:raise ValueError('range overflow')
     os.pwrite(fd,block,offset);offset+=len(block)
    if offset!=hi+1:raise ValueError('short range')
   with lock:complete+=hi-lo+1;status(current=name)
   return
  except Exception:
   if attempt==3:raise
   time.sleep(1)
try:
 for row in sorted(rows,key=lambda r:r['size']):
  name=row['rfilename'];dest=TARGET/name;expected=row.get('lfs',{}).get('sha256')
  if dest.exists() and dest.stat().st_size==row['size']:
   if expected:
    digest=hashlib.sha256()
    with dest.open('rb') as stream:
     for b in iter(lambda:stream.read(16*1024**2),b''):digest.update(b)
    if digest.hexdigest()!=expected:raise ValueError('existing hash mismatch')
   complete+=row['size'];continue
  if row['size']<64*1024**2:
   for attempt in range(4):
    try:
     with fetch(url(name)) as src:body=src.read()
     if len(body)!=row['size']:raise ValueError('small file length')
     dest.write_bytes(body);complete+=len(body);status(current=name);break
    except Exception:
     if attempt==3:raise
   continue
  partial=dest.with_suffix(dest.suffix+'.incomplete');offset=partial.stat().st_size if partial.exists() else 0
  if offset>row['size']:raise ValueError('oversized partial')
  fd=os.open(partial,os.O_CREAT|os.O_RDWR,0o644);os.ftruncate(fd,row['size']);complete+=offset
  try:
   ranges=[(lo,min(lo+32*1024**2-1,row['size']-1)) for lo in range(offset,row['size'],32*1024**2)]
   with ThreadPoolExecutor(max_workers=16) as pool:
    for f in as_completed([pool.submit(one_range,name,fd,lo,hi) for lo,hi in ranges]):f.result()
   os.fsync(fd)
  finally:os.close(fd)
  digest=hashlib.sha256()
  with partial.open('rb') as stream:
   for b in iter(lambda:stream.read(16*1024**2),b''):digest.update(b)
  if expected and digest.hexdigest()!=expected:raise ValueError('completed hash mismatch')
  partial.replace(dest)
 with lock:status(status_override='complete')
 p=ROOT/'text_download_status.json';p.write_text(json.dumps(dict(status='complete',repo=meta['repo'],revision=meta['revision'],files=[r['rfilename'] for r in rows],sha256_verified=True,seconds=time.time()-start),indent=2))
except Exception as e:
 with lock:status(status_override='failed',error_type=type(e).__name__)
 raise
