#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_p16_t500_sixdata_20261118
S=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117
[[ "${MA_NUM_HOSTS:-0}" == 1 && "${MA_NUM_GPUS:-0}" == 8 ]]
exec > >(tee -a "$P/cloud_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$P:$S/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
"$PY" - "$P" <<'CHECK'
import sys,json,hashlib,torch,torch_npu
from pathlib import Path
p=Path(sys.argv[1]);d=json.loads((p/'plan.json').read_text())
for name,h in d['files_sha256'].items():assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h,name
for path,h in d['inputs_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
assert d['network_timestep']==500 and d['timestep_dtype']=='float32' and d['patch_size']==16
assert torch.npu.is_available() and torch.npu.device_count()==8
print('P16_T500_PLAN_AND_CLOUD8_VERIFIED',flush=True)
CHECK
cd "$P"
exec "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=8 --master_port=29753 \
 "$P/train_distributed.py" --mode depth --manifest "$P/training_manifest.jsonl" \
 --text-cache "$S/fixed_depth_prompt.pt" --source-checkpoint "$S/frozen_prior_step2500.pt" \
 --output "$P/training" --steps 30000 --microbatch 8 --accumulation 1 --height 384 --width 672 --eval-every 500 --seed 42 --lr 3e-5
