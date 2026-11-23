#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dino_fivedata_fresh_20261116
exec > >(tee -a "$P/cloud_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export DVD_MICRO_BATCH=2 DVD_PROBE_UPDATES=0 DVD_RUN_ID=five-fresh-20261116
export DVD_OUTPUT_DIR="$P/training" PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
cd "$P"
"$PY" - <<'PY'
import torch,torch_npu,json,shutil
from pathlib import Path
assert torch.npu.is_available() and torch.npu.device_count()==8
assert shutil.disk_usage('.').free>64*2**30
a=json.loads(Path('data_audit.json').read_text());assert a['status']=='complete' and a['scenes']==989
print('[FIVE_PREFLIGHT]',json.dumps(dict(npus=8,microbatch=2,global_batch=16,initialization='original DVD1.1; fresh adapters and optimizer',vae_frozen=True,loss='latent MSE + spatial temporal gradients')))
PY
exec "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 "$P/train_five.py" --arm dino
