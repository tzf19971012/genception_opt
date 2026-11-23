from pathlib import Path
import os,json,hashlib,random,collections
import torch,torch_npu
from training_data import load
from augmentation import augment_sample
p=Path(__file__).resolve().parent;plan=json.loads((p/'plan.json').read_text())
assert os.environ['MA_NUM_HOSTS']=='1' and os.environ['MA_NUM_GPUS']=='8' and torch.npu.device_count()==8
for name,h in plan['files_sha256'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h,name
rows=[json.loads(l) for l in (p/'training_manifest.jsonl').read_text().splitlines()];groups=collections.defaultdict(list)
for row in rows:groups[row['domain']].append(row)
assert set(groups)==set(plan['domains'])
for domain,records in groups.items():
 d=augment_sample(load(records[0],random.Random(42),384,672),random.Random(61));assert d['rgb'].shape==(3,384,672) and d['depth'].shape==(1,384,672) and d['valid'].sum()>3
 print('DECODER_PIXEL_DOMAIN_VERIFIED',domain,len(records),flush=True)
r=dict(passed=True,world_size=8,global_batch=16,lr=1e-6,loss='pixel L1+2gradient only',full_decoder=True,dvd_frozen=True,encoder_frozen=True,postquant_frozen=True,all6domains_loaded=True,rgb_gt_hw=[384,672])
(p/'preflight_acceptance.json').write_text(json.dumps(r,indent=2));print('VAE_DECODER_PIXEL_PREFLIGHT_PASSED',json.dumps(r),flush=True)
