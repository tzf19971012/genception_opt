#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd13b_dinov3_latent_six_cloud16_20261124
[[ "${MA_NUM_HOSTS:-0}" == 1 && "${MA_NUM_GPUS:-0}" == 16 ]]
exec > >(tee -a "$P/cloud_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$P:$P/cloud_deps:${PYTHONPATH:-}" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export DVD_OUTPUT_DIR="$P/training" DVD_MICRO_BATCH=1 DVD_ACCUMULATION=1 DVD_RUN_ID=dvd13b-dinov3-latent-six-16npu-20261124
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
"$PY" "$P/preflight.py"
cd "$P"
exec "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=16 --master_port=29877 "$P/train.py" --arm dino
