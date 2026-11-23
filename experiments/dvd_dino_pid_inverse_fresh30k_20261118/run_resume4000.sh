#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_inverse_fresh30k_20261118
S=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117
ARM=${1:?depth or residual}
[[ "$ARM" == depth || "$ARM" == residual ]]
[[ "${MA_NUM_HOSTS:-0}" == 1 && "${MA_NUM_GPUS:-0}" == 8 ]]
exec > >(tee -a "$P/$ARM/resume4000_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$S/deps:$P:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
"$PY" - "$P" "$S" <<'CHECK'
import sys,json,hashlib
from pathlib import Path
p,s=map(Path,sys.argv[1:]);proof=json.loads((p/'inverse_plan.json').read_text())
for n,h in proof['files_sha256'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
old=json.loads((s/'preflight_acceptance.json').read_text())
for n,h in old['files_sha256'].items():assert hashlib.sha256((s/n).read_bytes()).hexdigest()==h,n
print('INVERSE_PLAN_AND_ORIGINAL_INPUTS_VERIFIED',flush=True)
CHECK
"$PY" -c 'import torch,torch_npu; assert torch.npu.is_available() and torch.npu.device_count()==8; print("CLOUD8_HARDWARE_VERIFIED")'
cd "$P"
exec "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=8 --master_port=29731 \
 "$P/train_distributed.py" --mode "$ARM" --manifest "$S/training_manifest.jsonl" \
 --text-cache "$S/fixed_depth_prompt.pt" --source-checkpoint "$S/frozen_prior_step2500.pt" \
 --output "$P/$ARM/resume4000" --resume "$P/$ARM/training/checkpoint-step-004000/trainer.pt" \
 --steps 30000 --microbatch 8 --accumulation 1 --height 384 --width 672 --eval-every 500 --seed 42 --lr 3e-5
