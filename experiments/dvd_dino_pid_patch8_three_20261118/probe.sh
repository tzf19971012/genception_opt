#!/bin/bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_patch8_three_20261118
S=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$P:$S/deps:${PYTHONPATH:-}" OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PID_REPRESENTATION=inverse ASCEND_RT_VISIBLE_DEVICES=7
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
cd "$P"
exec "$PY" -u train_distributed.py --mode depth --manifest "$P/training_manifest.jsonl" --text-cache "$S/fixed_depth_prompt.pt" --source-checkpoint "$S/frozen_prior_step2500.pt" --output "$P/preflight_inverse" --steps 50000 --microbatch 1 --accumulation 1 --height 0 --width 0 --eval-every 500 --seed 42 --lr 3e-5 --probe-updates 3
