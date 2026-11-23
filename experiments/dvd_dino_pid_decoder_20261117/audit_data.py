import json,random,hashlib
from pathlib import Path
from collections import Counter
from training_data import prepare_manifest,load,hypersim_cameras,manifest,BASE
from depth_core import encode_depth
r=Path(__file__).resolve().parent
records=prepare_manifest(r/'training_manifest.jsonl');counts=Counter(row['domain'] for row in records)
cameras=hypersim_cameras();needed={row['scene'] for row in manifest(str(BASE/'hypersim_manifest.json'))}
if needed-set(cameras):raise ValueError('missing Hypersim cameras')
calibration=manifest(str(r/'vkitti_intrinsics.json'))
for row in manifest(str(BASE/'vkitti_videos.json')):
 if row['split']!='train':continue
 variation=row['id'].split('_Camera_')[0].removeprefix(row['scene']+'_')
 key=row['scene']+'/'+variation+'/intrinsic.txt'
 if len([p for p in calibration if p.endswith(key)])!=1:raise ValueError('missing VKITTI calibration')
results=[]
for domain in sorted(counts):
 rows=[x for x in records if x['domain']==domain]
 for index in (0,len(rows)//2,len(rows)-1):
  data=load(rows[index],random.Random(42+index),384,672)
  target,valid,encoding=encode_depth(data['depth'][None],data['valid'][None])
  k=data['K']
  if k[0,0]<=0 or k[1,1]<=0:raise ValueError('bad focal')
  results.append(dict(sample=data['info'],shape=list(data['rgb'].shape),valid_fraction=float(valid.float().mean()),K=k.tolist(),normalizer_low=encoding.low.tolist(),normalizer_high=encoding.high.tolist()))
report=dict(status='passed',domains=counts,calibrated_hypersim_scenes=len(needed),vkitti_calibrations=len(calibration),examples=results,manifest_sha256=hashlib.sha256((r/'training_manifest.jsonl').read_bytes()).hexdigest(),note='Reuses audited available-data train manifests; 12 calibrated crop/normalization probes; not a new full raw-data audit')
(r/'data_acceptance.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='examples'}),flush=True)
