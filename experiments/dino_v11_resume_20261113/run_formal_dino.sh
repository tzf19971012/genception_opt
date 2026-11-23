#!/usr/bin/env bash
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-1}
export OMP_NUM_THREADS=4
cd /mnt/sfs_turbo/DVD/experiments/dino_v11_resume_20261113
exec /data/l00580360/miniconda3/envs/wan14b/bin/python -u train_formal.py --arm dino
