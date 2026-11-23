#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd11_dino_representation_20261118
REP=${1:?inverse or log}
[[ "$REP" == inverse || "$REP" == log ]]
[[ "${MA_NUM_HOSTS:-0}" == 1 && "${MA_NUM_GPUS:-0}" == 8 ]]
exec > >(tee -a "$P/$REP/paired_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export DVD_OUTPUT_DIR="$P/$REP/paired_training" DVD_MICRO_BATCH=2 DVD_RUN_ID="dvd-representation-$REP-20261118"
export PYTHONPATH="$P:/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
"$PY" - "$P" <<'CHECK'
import sys,json,hashlib,torch,torch_npu
from pathlib import Path
p=Path(sys.argv[1]);plan=json.loads((p/'plan.json').read_text())
for n,h in plan['files_sha256'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
assert torch.npu.device_count()==8 and torch.npu.is_available()
print('PLAN_AND_8NPU_VERIFIED',flush=True)
CHECK
cd "$P"
exec "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=8 --master_port=29737 "$P/train_pair.py" --arm dino --representation "$REP"
