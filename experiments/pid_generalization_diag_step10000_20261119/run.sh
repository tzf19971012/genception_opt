#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/pid_generalization_diag_step10000_20261119
exec 9>"$P/diagnostic.lock"
flock -n 9 || exit 2
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$P:/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/deps:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=0,2,6,7
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
mkdir -p "$P/results"
"$PY" - <<'CHECK'
import torch,torch_npu
assert torch.npu.device_count()==4
for i in range(4):
 torch.npu.set_device(i)
 free,total=torch.npu.mem_get_info()
 assert free>40*1024**3,(i,free,total)
print('FOUR_IDLE_NPU_MEMORY_CHECK_PASSED',flush=True)
CHECK
pids=()
trap 'for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done' EXIT
for rank in 0 1 2 3; do
 "$PY" -u "$P/evaluate_diagnostic.py" --rank "$rank" --world 4 > "$P/results/rank_${rank}.log" 2>&1 &
 pids+=("$!")
done
printf '%s\n' "${pids[@]}" > "$P/worker_pids.txt"
for pid in "${pids[@]}"; do wait "$pid"; done
"$PY" "$P/summarize.py"
trap - EXIT
