#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dino_three_plus_bmvs_cloud8_20261117
cd "$P"
exec > >(tee -a "$P/cloud_console.log") 2>&1
exec 9>cloud_train.lock
flock -n 9 || exit 0
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export DVD_MICRO_BATCH=4 DVD_ACCUMULATION=1 DVD_PROBE_UPDATES=0 DVD_RUN_ID=three-plus-bmvs-cloud8-20261117
export DVD_MEMORY_FRACTION=.9 DVD_OUTPUT_DIR="$P/training" PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$P/cloud_deps${PYTHONPATH:+:$PYTHONPATH}"
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
"$PY" - <<'PY'
import torch,torch_npu,OpenEXR,json,shutil,socket
from pathlib import Path
assert torch.npu.is_available() and torch.npu.device_count()==8
assert shutil.disk_usage('.').free>64*2**30
assert Path('training/last.pt').is_file()
print('[BMVS_CLOUD_PREFLIGHT]',json.dumps(dict(npus=8,hostname=socket.gethostname(),microbatch=4,accumulation=1,global_batch=32,source_step=3)),flush=True)
PY
exec "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 "$P/train_bmvs.py" --arm dino
