#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dino_three_plus_bmvs_20261117
cd "$P"
exec 9>train.lock
flock -n 9 || exit 0
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export ASCEND_RT_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export DVD_MICRO_BATCH=2 DVD_ACCUMULATION=8 DVD_PROBE_UPDATES=0 DVD_RUN_ID=three-plus-bmvs-20261117
export DVD_MEMORY_FRACTION=.9 DVD_OUTPUT_DIR="$P/training" PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
PY=/data/l00580360/miniconda3/envs/wan14b/bin/python
while [ ! -f "$P/bmvs_audit.json" ]; do sleep 15; done
"$PY" - <<'PY'
import torch,torch_npu,json,shutil
from pathlib import Path
assert torch.npu.is_available() and torch.npu.device_count()==1
assert torch.npu.mem_get_info(0)[0]>50*2**30,'card7 no longer free'
assert shutil.disk_usage('.').free>64*2**30
assert json.loads(Path('bmvs_audit.json').read_text())['status']=='complete'
print('[BMVS_PREFLIGHT]',json.dumps(dict(card=7,world=1,micro=2,accumulation=8,global_batch=16,initialization='DVD1.1 fresh',steps=2500)),flush=True)
PY
exec "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 "$P/train_bmvs.py" --arm dino
