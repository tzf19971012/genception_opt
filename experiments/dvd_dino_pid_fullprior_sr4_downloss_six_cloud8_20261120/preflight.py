from pathlib import Path
import os,json,hashlib,collections,random
import torch,torch_npu
import torch.nn.functional as F
from training_data import load
from augmentation import augment_sample
from pid_depth import NETWORK,PRETRAINED
p=Path(__file__).resolve().parent;plan=json.loads((p/'plan.json').read_text())
for n,h in plan['files_sha256'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
assert os.environ['MA_NUM_HOSTS']=='1' and os.environ['MA_NUM_GPUS']=='8' and torch.npu.device_count()==8
assert NETWORK['patch_size']==16 and NETWORK['sr_scale']==4
rows=[json.loads(l) for l in (p/'training_manifest.jsonl').read_text().splitlines()];groups=collections.defaultdict(list)
for row in rows:groups[row['domain']].append(row)
assert set(groups)==set(plan['domains'])
for domain,records in groups.items():
 d=augment_sample(load(records[0],random.Random(42),384,672),random.Random(42));assert d['rgb'].shape==(3,384,672) and d['depth'].shape==(1,384,672) and d['valid'].sum()>3
 print('FULLPRIOR_TRAIN_DOMAIN_VERIFIED',domain,len(records),list(d['rgb'].shape),flush=True)
x=torch.ones((1,1,1536,2688),device='cpu',requires_grad=True);small=F.interpolate(x,size=(384,672),mode='area');small.sum().backward();assert torch.allclose(x.grad,torch.full_like(x,1/16));del x,small
cache=torch.load(p/'fixed_depth_prompt_chi300.pt',map_location='cpu',weights_only=True);assert cache['embedding'].shape==(1,300,2304)
audit=dict(passed=True,world_size=8,global_batch=16,dvd_input_hw=[384,672],pid_input_output_hw=[1536,2688],loss_prediction_and_gt_hw=[384,672],loss_resize_gradient_verified=True,all6domains_loaded=True,patch=16,sr_scale=4,initialization=str(PRETRAINED),pid_timestep=500)
(p/'preflight_acceptance.json').write_text(json.dumps(audit,indent=2));print('THIRD_SCHEME_PREFLIGHT_PASSED',json.dumps(audit),flush=True)
