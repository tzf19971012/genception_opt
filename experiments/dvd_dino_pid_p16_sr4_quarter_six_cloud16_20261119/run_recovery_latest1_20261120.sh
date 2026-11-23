#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_p16_sr4_quarter_six_cloud16_20261119
[[ "${MA_NUM_HOSTS:-0}" == 1 && "${MA_NUM_GPUS:-0}" == 16 ]]
exec > >(tee -a "$P/cloud_recovery_latest1_20261120.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$P:/mnt/sfs_turbo/t00845730/PiD:/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PID_REPRESENTATION=inverse PID_MEMORY_FRACTION=.95
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
"$PY" "$P/preflight.py"
cd "$P"
exec "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=16 --master_port=29827 \
 "$P/train_recovery_latest1_20261120.py" --mode depth --manifest "$P/training_manifest.jsonl" \
 --text-cache "$P/fixed_depth_prompt_chi300.pt" \
 --source-checkpoint /mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/frozen_prior_step2500.pt \
 --resume "/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_p16_sr4_quarter_six_cloud16_20261119/training/checkpoint-step-008000/trainer.pt" \
 --output "$P/training" --steps 30000 --microbatch 1 --accumulation 1 --height 384 --width 672 --eval-every 500 --seed 42 --lr 3e-5
