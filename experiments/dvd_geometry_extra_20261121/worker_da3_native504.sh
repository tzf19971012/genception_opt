#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES="$1" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 OPENCV_IO_ENABLE_OPENEXR=1
export PYTHONPATH="/mnt/sfs_turbo/DVD/experiments/dvd_dino_joint_decoder_dit_lr1e6_six_cloud4_20261121:/mnt/sfs_turbo/DVD:/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/deps:${PYTHONPATH:-}"
exec /data/l00580360/miniconda3/envs/wan14b/bin/python -u /mnt/sfs_turbo/DVD/experiments/dvd_geometry_extra_20261121/evaluate_da3_native504.py --arm da3_native504 --dataset "$2" --shard "$3" --shards "$4"
