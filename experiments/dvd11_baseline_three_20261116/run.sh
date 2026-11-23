#!/bin/bash
set -eo pipefail
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export ASCEND_RT_VISIBLE_DEVICES=3,4,5
export HCCL_WHITELIST_DISABLE=1
export OMP_NUM_THREADS=4
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export DVD_MICRO_BATCH=8
export DVD_RUN_ID=dvd11_baseline_three_20261116
cd /mnt/sfs_turbo/DVD/experiments/dvd11_baseline_three_20261116
exec /mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python -u -m torch.distributed.run --standalone --nproc_per_node=3 train.py --arm baseline
