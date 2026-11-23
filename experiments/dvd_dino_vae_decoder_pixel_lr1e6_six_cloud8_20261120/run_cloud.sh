#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd_dino_vae_decoder_pixel_lr1e6_six_cloud8_20261120
[[ "${MA_NUM_HOSTS:-0}" == 1 && "${MA_NUM_GPUS:-0}" == 8 ]]
exec > >(tee -a "$P/cloud_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$P:/mnt/sfs_turbo/DVD:/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
"$PY" "$P/preflight.py"
cd "$P"
exec "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=8 --master_port=29839 "$P/train.py"
