import urllib.request,ssl,certifi,concurrent.futures,os,tarfile,json,hashlib
from pathlib import Path
r=Path(__file__).resolve().parent;url='https://download.europe.naverlabs.com/virtual_kitti_2.0.3/vkitti_2.0.3_textgt.tar.gz'
ctx=ssl.create_default_context(cafile=certifi.where())
req=urllib.request.Request(url,headers={'Range':'bytes=0-0'})
with urllib.request.urlopen(req,context=ctx,timeout=30) as src:
 if src.status!=206:raise ValueError('server does not support ranges')
 size=int(src.headers['Content-Range'].split('/')[-1]);src.read()
target=r/'vkitti_calibration_complete.tar.gz';fd=os.open(target,os.O_CREAT|os.O_RDWR,0o644);os.ftruncate(fd,size)
def one(lo):
 hi=min(size-1,lo+1024**2-1)
 for attempt in range(3):
  try:
   req=urllib.request.Request(url,headers={'Range':f'bytes={lo}-{hi}'})
   with urllib.request.urlopen(req,context=ctx,timeout=45) as src:
    if src.status!=206 or not src.headers.get('Content-Range','').startswith(f'bytes {lo}-'):raise ValueError('wrong range')
    content=src.read()
   if len(content)!=hi-lo+1:raise ValueError('wrong chunk length')
   os.pwrite(fd,content,lo);return
  except Exception:
   if attempt==2:raise
try:
 with concurrent.futures.ThreadPoolExecutor(12) as pool:list(pool.map(one,range(0,size,1024**2)))
 os.fsync(fd)
finally:os.close(fd)
calibration={}
with tarfile.open(target) as stream:
 for member in stream.getmembers():
  if member.name.endswith('intrinsic.txt'):
   rows=stream.extractfile(member).read().decode().splitlines()[1:]
   unique=set(tuple(float(x) for x in row.split()[2:]) for row in rows if row.strip())
   if len(unique)!=1:raise ValueError('frame-varying intrinsics require per-frame calibration')
   calibration[member.name]=list(unique.pop())
if len(calibration)!=50:raise ValueError('incomplete calibration archive')
(r/'vkitti_intrinsics.json').write_text(json.dumps(calibration,indent=2))
(r/'vkitti_calibration_provenance.json').write_text(json.dumps(dict(source=url,archive_bytes=size,archive_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),calibrations=len(calibration),all_frames_cameras_constant_per_variation=True),indent=2))
print('VKITTI_CALIBRATION_READY',len(calibration),flush=True)
