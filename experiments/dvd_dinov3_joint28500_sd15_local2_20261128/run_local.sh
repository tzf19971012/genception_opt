#!/bin/bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=3,4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SD_ARM=plain TOKENIZERS_PARALLELISM=false HCCL_WHITELIST_DISABLE=1
export PYTHONPATH=/mnt/sfs_turbo/DVD/experiments/dvd_dinov3_joint28500_sd15_local2_20261128:/mnt/sfs_turbo/DVD/experiments/dvd_dinov3_joint_from14785_cloud8_20261125:/mnt/sfs_turbo/DVD:/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/deps
cd /mnt/sfs_turbo/DVD/experiments/dvd_dinov3_joint28500_sd15_local2_20261128
exec /mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python -u -m torch.distributed.run --standalone --nproc_per_node=2 --master_port=29859 train.py
