#!/bin/bash
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
P=/mnt/sfs_turbo/DVD/experiments/dvd_joint7000_rgb_coarse_residual_20261122
B=/mnt/sfs_turbo/DVD/experiments/dvd_dino_joint_decoder_dit_lr1e6_six_cloud4_20261121
export ASCEND_RT_VISIBLE_DEVICES=2,3
export PYTHONPATH="$P:$B:/mnt/sfs_turbo/DVD:/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1
cd "$P"
exec /data/l00580360/miniconda3/envs/wan14b/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 --master_port=29923 "$P/train.py"
