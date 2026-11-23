from pathlib import Path
import json,time,shutil,hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed
import cv2,numpy as np
P=Path(__file__).parent
cv2.setNumThreads(1)
source=P/'hypersim_manifest.before_valid_depth_20261115.json'
if not source.exists():shutil.copyfile(P/'hypersim_manifest.json',source)
rows=json.loads(source.read_text())
def check(pair):
 i,item=pair;raw=cv2.imread(item['depth'],cv2.IMREAD_UNCHANGED)
 if raw is None or raw.dtype!=np.uint16:return i,False,dict(**item,reason='unreadable_or_invalid_dtype')
 h,w=raw.shape;scale=max(384/h,672/w);rh,rw=round(h*scale),round(w*scale);top,left=(rh-384)//2,(rw-672)//2
 mask=(raw>1);crop=cv2.resize(mask.astype(np.uint8),(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+384,left:left+672]
 if not crop.any():return i,False,dict(**item,reason='empty_valid_mask_after_training_crop',whole_image_valid_pixels=int(mask.sum()),sha256=hashlib.sha256(Path(item['depth']).read_bytes()).hexdigest())
 return i,True,None
valid=[];bad=[];started=time.time()
with ThreadPoolExecutor(max_workers=8) as ex:
 futures=[ex.submit(check,x) for x in enumerate(rows)]
 for n,future in enumerate(as_completed(futures),1):
  i,ok,detail=future.result()
  if ok:valid.append(i)
  else:bad.append(detail)
  if n%500==0 or n==len(rows):
   state=dict(status='auditing',completed=n,total=len(rows),invalid=len(bad),elapsed_seconds=time.time()-started)
   (P/'hypersim_audit_status.json').write_text(json.dumps(state,indent=2));print(json.dumps(state),flush=True)
keep=[rows[i] for i in sorted(valid)];assert keep
receipt=dict(status='complete',original_images=len(rows),valid_images=len(keep),excluded_images=len(bad),train_scenes=len({r['scene'] for r in keep}),resolution=[384,672],depth_definition='uint16 plane depth /1000; valid .001<d<80; same aspect resize and center crop as training',all_train_depths_decoded=True,excluded=bad,elapsed_seconds=time.time()-started)
for root in [P,P.parent/'dino_threedata_cloud4_20261114']:
 f=root/'hypersim_manifest.json'
 backup=root/'hypersim_manifest.before_valid_depth_20261115.json'
 if not backup.exists():shutil.copyfile(f,backup)
 tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(keep));tmp.replace(f);f.chmod(0o644)
 (root/'hypersim_valid_depth_audit.json').write_text(json.dumps(receipt,indent=2));(root/'hypersim_valid_depth_audit.json').chmod(0o644)
receipt['manifest_sha256']=hashlib.sha256((P/'hypersim_manifest.json').read_bytes()).hexdigest()
(P/'hypersim_audit_status.json').write_text(json.dumps(receipt,indent=2));(P/'hypersim_audit_status.json').chmod(0o644)
print('AUDIT_COMPLETE',json.dumps({k:v for k,v in receipt.items() if k!='excluded'}),flush=True)
