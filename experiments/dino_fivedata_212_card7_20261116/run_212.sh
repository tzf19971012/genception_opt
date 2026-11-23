#!/usr/bin/env bash
set -Eeuo pipefail
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export ASCEND_RT_VISIBLE_DEVICES=1,2,6,7 OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export DVD_MICRO_BATCH=2 DVD_ACCUMULATION=2 DVD_PROBE_UPDATES=0 DVD_RUN_ID=five-212-fourcard-20261116 DVD_MEMORY_FRACTION=.40
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
P=/mnt/sfs_turbo/DVD/experiments/dino_fivedata_212_card7_20261116
export DVD_OUTPUT_DIR="$P/training"
cd "$P"
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
exec "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=4 "$P/train_five.py" --arm dino
