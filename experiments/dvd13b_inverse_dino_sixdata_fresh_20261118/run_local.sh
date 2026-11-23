#!/bin/bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
P=/mnt/sfs_turbo/DVD/experiments/dvd13b_inverse_dino_sixdata_fresh_20261118
export ASCEND_RT_VISIBLE_DEVICES=3,4
export HCCL_IF_BASE_PORT=58000
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_NPU_SOCKET_PORT_RANGE=auto
export PYTHONPATH="$P:$P/cloud_deps:${PYTHONPATH:-}"
export DVD_OUTPUT_DIR="$P/training" DVD_MICRO_BATCH=2 DVD_ACCUMULATION=4 DVD_MEMORY_FRACTION=.40
export DVD_RUN_ID=dvd13b-inverse-dino-sixdata-local2-20261118 OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
cd "$P"
exec /mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python -u -m torch.distributed.run --standalone --nproc_per_node=2 --master_port=29917 "$P/train.py" --arm dino
