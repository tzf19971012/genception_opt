from pathlib import Path
import json,hashlib,time,os
from concurrent.futures import ProcessPoolExecutor
from bmvs_loader import read_depth
import cv2,numpy as np
P=Path(__file__).parent;D=Path('/mnt/sfs_turbo/t00845730/data/blendedmvs');R=D/'extracted'
cv2.setNumThreads(1);started=time.time();rows=[];scenes=set();test=set()
for line in (D/'manifest_test.jsonl').open():test.add(json.loads(line)['scene_id'])
for line in (D/'manifest_train.jsonl').open():
 r=json.loads(line);scene=r['scene_id'];assert scene not in test;scenes.add(scene)
 for v in r['views']:rows.append(dict(id=scene+'/'+v['view_id'],scene=scene,rgb=str(R/v['rgb_path']),depth=str(R/v['depth_path'])))
assert len({x['id'] for x in rows})==len(rows)
def audit(item):
 try:
  d=read_depth(item['depth']);rgb=cv2.imread(item['rgb']);assert rgb is not None and rgb.shape[:2]==d.shape
  h,w=d.shape;scale=max(384/h,672/w);rh,rw=round(h*scale),round(w*scale);top,left=(rh-384)//2,(rw-672)//2
  d=cv2.resize(d,(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+384,left:left+672];m=np.isfinite(d)&(d>1e-6);assert m.mean()>=.01,'less1percent valid after crop'
  inv=1/d[m];lo,hi=np.quantile(inv,[.02,.98]);assert np.isfinite(hi) and hi-lo>1e-8,'degenerate inverse-depth range'
  return item,None
 except Exception as e:return None,dict(id=item['id'],error=repr(e))
valid=[];bad=[]
with ProcessPoolExecutor(max_workers=8) as ex:
 for i,(item,error) in enumerate(ex.map(audit,rows,chunksize=16),1):
  (valid if item else bad).append(item or error)
  if i%1000==0:
   (P/'audit_progress.json').write_text(json.dumps(dict(completed=i,total=len(rows),valid=len(valid),bad=len(bad),seconds=time.time()-started)));print(i,len(valid),len(bad),flush=True)
(P/'bmvs_train.json').write_text(json.dumps(valid));(P/'bmvs_rejected.json').write_text(json.dumps(bad))
a=dict(status='complete',source_manifest=str(D/'manifest_train.jsonl'),source_sha256=hashlib.sha256((D/'manifest_train.jsonl').read_bytes()).hexdigest(),source_train_scenes=len(scenes),heldout_scenes=len(test),train_images=len(valid),train_scenes=len({x['scene'] for x in valid}),rejected=len(bad),policy='existing scene train447/test50 split; test scenes excluded; validate every RGB and EXR Y depth at actual training crop; at least1percent finite positive depth; nondegenerate inverse2/98 percentiles',seconds=time.time()-started)
(P/'bmvs_audit.json').write_text(json.dumps(a,indent=2));print(a,flush=True)
