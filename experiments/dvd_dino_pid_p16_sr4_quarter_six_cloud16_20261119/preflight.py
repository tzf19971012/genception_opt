from pathlib import Path
import torch,torch_npu,os,json,hashlib,random,collections,zipfile
from training_data import load
from resolution import quarter_rgb
from pid_depth import NETWORK
p=Path(__file__).resolve().parent;plan=json.loads((p/'plan.json').read_text())
for name,h in plan['files_sha256'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h,name
assert torch.npu.device_count()==16 and os.environ['MA_NUM_GPUS']=='16' and os.environ['MA_NUM_HOSTS']=='1'
assert NETWORK['patch_size']==16 and NETWORK['sr_scale']==4
s=torch.load(plan['resume_checkpoint'],map_location='cpu',weights_only=False,mmap=zipfile.is_zipfile(plan['resume_checkpoint']))
assert s['optimizer_step']==775 and s['optimizer']['state'] and len(s['rng'])==2
assert s['config']['world_size']==2 and s['config']['global_batch']==16
for field in ['training_manifest.jsonl','fixed_depth_prompt_chi300.pt']:
 k={'training_manifest.jsonl':'manifest_sha256','fixed_depth_prompt_chi300.pt':'text_cache_sha256'}[field];assert s['config'][k]==hashlib.sha256((p/field).read_bytes()).hexdigest()
rows=[json.loads(l) for l in (p/'training_manifest.jsonl').read_text().splitlines()];groups=collections.defaultdict(list)
for r in rows:groups[r['domain']].append(r)
assert set(groups)==set(plan['domains'])
for name,rs in groups.items():
 d=load(rs[0],random.Random(42),384,672);high=d['rgb'][None];low=quarter_rgb(high);assert high.shape==(1,3,384,704) and low.shape==(1,3,96,176) and d['valid'].sum()>3
assert torch.load(p/'fixed_depth_prompt_chi300.pt',map_location='cpu',weights_only=True)['embedding'].shape==(1,300,2304)
r=dict(passed=True,actual_devices=16,source_step=775,source_world=2,new_world=16,global_batch=16,optimizer_restored=True,patch=16,sr_scale=4,training_hw=[384,704],prior_hw=[96,176],domains={k:len(v) for k,v in groups.items()})
(p/'preflight_acceptance.json').write_text(json.dumps(r,indent=2));print('CLOUD16_RESUME_PREFLIGHT_PASSED',json.dumps(r),flush=True)
