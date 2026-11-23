#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd13b_inverse_dino_sixdata_fresh_20261118
[[ "${MA_NUM_HOSTS:-0}" == 1 && "${MA_NUM_GPUS:-0}" == 8 ]]
exec > >(tee -a "$P/cloud_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$P:$P/cloud_deps:${PYTHONPATH:-}" OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1
export DVD_OUTPUT_DIR="$P/training" DVD_MICRO_BATCH=2 DVD_RUN_ID=dvd13b-inverse-dino-sixdata-20261118
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
"$PY" - "$P" <<'CHECK'
from pathlib import Path
import sys,json,hashlib,torch,torch_npu
p=Path(sys.argv[1]);plan=json.loads((p/'plan.json').read_text());data=Path(plan['new_data']);assert json.loads((data/'acceptance.json').read_text())['status']=='complete'
assert not (p/'training/last.pt').exists(), 'fresh initialization required'
for n,h in plan['files_sha256'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
assert torch.npu.device_count()==8 and torch.npu.is_available();print('FROZEN_LOG_SIXDATA_PLAN_8NPU_VERIFIED',flush=True)
CHECK
cd "$P"
exec "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=8 --master_port=29753 "$P/train.py" --arm dino
