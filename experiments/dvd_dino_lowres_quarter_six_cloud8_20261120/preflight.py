from pathlib import Path
import os,json,hashlib,collections,random,torch,torch_npu
from training_data import load
from resolution import quarter_rgb
p=Path(__file__).resolve().parent;plan=json.loads((p/'plan.json').read_text())
for name,h in plan['files_sha256'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h,name
assert os.environ['MA_NUM_HOSTS']=='1' and os.environ['MA_NUM_GPUS']=='8' and torch.npu.device_count()==8
rows=[json.loads(l) for l in (p/'training_manifest.jsonl').read_text().splitlines()];groups=collections.defaultdict(list)
for r in rows:groups[r['domain']].append(r)
assert set(groups)==set(plan['domains'])
import torch.nn.functional as F
for domain,records in groups.items():
 d=load(records[0],random.Random(42),384,672);rgb=quarter_rgb(d['rgb'][None]);gt=F.interpolate(d['depth'][None],size=rgb.shape[-2:],mode='nearest');valid=F.interpolate(d['valid'][None].float(),size=rgb.shape[-2:],mode='nearest').bool()
 assert rgb.shape==(1,3,96,176) and gt.shape==(1,1,96,176) and valid.sum()>3 and not valid[:,:,:,-8:].any()
 print('LOW_RGB_GT_DOMAIN_VERIFIED',domain,len(records),list(rgb.shape),int(valid.sum()),flush=True)
audit=dict(passed=True,world_size=8,global_batch=16,source_step=2500,low_rgb_hw=[96,176],low_depth_gt_hw=[96,176],same6domain_manifest=True,loss='original inverse-depth latent MSE+.5 latent gradient',new_stage='low-resolution adaptation; no PiD training')
(p/'preflight_acceptance.json').write_text(json.dumps(audit,indent=2));print('LOW_RES_DVD_PREFLIGHT_PASSED',json.dumps(audit),flush=True)
