#!/usr/bin/env bash
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=4
export HCCL_WHITELIST_DISABLE=1
cd /mnt/sfs_turbo/DVD/experiments/dino_re10k_expansion_20261114
exec /data/l00580360/miniconda3/envs/wan14b/bin/python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 train_distributed.py --arm dino
