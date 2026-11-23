#!/usr/bin/env bash
set -Eeo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_p16_sr4_quarter_six_local2_20261119
exec 9>"$P/training.lock"
flock -n 9 || exit 2
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=2,6
export HCCL_IF_BASE_PORT=49152 HCCL_WHITELIST_DISABLE=1
export PYTHONPATH="$P:/mnt/sfs_turbo/t00845730/PiD:/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PID_MEMORY_FRACTION=.64
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
"$PY" - <<'CHECK'
from pathlib import Path
import json,hashlib,random,collections,torch,torch_npu
p=Path('/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_p16_sr4_quarter_six_local2_20261119');plan=json.loads((p/'plan.json').read_text())
for n,h in plan['files_sha256'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
assert torch.npu.device_count()==2
for i in range(2):
 torch.npu.set_device(i);free,total=torch.npu.mem_get_info();assert free>35*1024**3,(i,free,total)
from training_data import load
from resolution import quarter_rgb
from pid_depth import NETWORK,PRETRAINED
assert NETWORK['patch_size']==16 and NETWORK['sr_scale']==4
rows=[json.loads(l) for l in (p/'training_manifest.jsonl').read_text().splitlines()];groups=collections.defaultdict(list)
for r in rows:groups[r['domain']].append(r)
assert sorted(groups)==sorted(plan['domains'])
for name,rs in groups.items():
 x=load(rs[0],random.Random(42),384,672);rgb=x['rgb'][None];low=quarter_rgb(rgb)
 assert rgb.shape==(1,3,384,704) and low.shape==(1,3,96,176) and x['valid'].sum()>3
 assert not x['valid'][:,:,-32:].any()
 print('DOMAIN_GEOMETRY_VERIFIED',name,len(rs),list(rgb.shape),list(low.shape),flush=True)
text=torch.load(p/'fixed_depth_prompt_chi300.pt',map_location='cpu',weights_only=True);assert text['embedding'].shape==(1,300,2304)
from pid._src.networks.pid_net import PidNet
with torch.device('meta'):net=PidNet(**NETWORK)
s=torch.load(PRETRAINED,map_location='cpu',weights_only=True,mmap=True);s={k.removeprefix('net.'):v for k,v in s.items()};assert set(s)==set(net.state_dict())
assert all(s[k].shape==v.shape for k,v in net.state_dict().items())
audit=dict(passed=True,world_size=2,all6domains_loaded=True,strict_pretrained_tensor_shapes=True,patch_size=16,sr_scale=4,high_hw=[384,704],low_hw=[96,176],text_tokens=300,per_process_memory_fraction=.64)
(p/'preflight.json').write_text(json.dumps(audit,indent=2));print('SR4_LOCAL_PREFLIGHT_PASSED',json.dumps(audit),flush=True)
CHECK
cd "$P"
exec "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=2 --master_port=29819 \
 "$P/train_distributed.py" --mode depth --manifest "$P/training_manifest.jsonl" \
 --text-cache "$P/fixed_depth_prompt_chi300.pt" \
 --source-checkpoint /mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/frozen_prior_step2500.pt \
 --output "$P/training" --steps 30000 --microbatch 1 --accumulation 8 --height 384 --width 672 --eval-every 500 --seed 42 --lr 3e-5
