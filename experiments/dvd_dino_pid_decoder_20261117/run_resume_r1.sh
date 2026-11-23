#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117
ARM=${1:?depth or residual}
[[ "$ARM" == depth || "$ARM" == residual ]]
[[ "${MA_NUM_HOSTS:-0}" == 1 && "${MA_NUM_GPUS:-0}" == 8 ]]
mkdir -p "$P/$ARM"
exec > >(tee -a "$P/$ARM/resume_r1_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$P/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
[[ -x "$PY" && -f "$P/preflight_acceptance.json" ]]
"$PY" - "$P" <<'CHECK'
import sys,json,hashlib
from pathlib import Path
p=Path(sys.argv[1]);proof=json.loads((p/'preflight_acceptance.json').read_text())
assert proof['status']=='passed' and proof['batch_probe']['microbatch']==8
for name,expected in proof['files_sha256'].items():
 assert hashlib.sha256((p/name).read_bytes()).hexdigest()==expected, 'preflight code/input changed: '+name
print('FROZEN_PLAN_VERIFIED',flush=True)
CHECK
"$PY" -c 'import torch,torch_npu; assert torch.npu.is_available() and torch.npu.device_count()==8; print("CLOUD8_HARDWARE_VERIFIED",torch.__version__,torch_npu.__version__)'
exec "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=8 --master_port=29731 \
 "$P/train_resume_r1.py" --mode "$ARM" --manifest "$P/training_manifest.jsonl" \
 --text-cache "$P/fixed_depth_prompt.pt" --source-checkpoint "$P/frozen_prior_step2500.pt" \
 --output "$P/$ARM/resume_r1" --resume "$P/$ARM/training/checkpoint-step-000500/trainer.pt" --steps 2500 --microbatch 8 --accumulation 1 --height 384 --width 672 --eval-every 500 --seed 42 --lr 3e-5
