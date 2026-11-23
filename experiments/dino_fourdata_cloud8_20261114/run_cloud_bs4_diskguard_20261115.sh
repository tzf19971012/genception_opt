#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dino_fourdata_cloud8_20261114
exec > >(tee -a "$P/cloud_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
for i in $(seq 1 120); do
 if [[ -f "$P/environment_ready.json" && -f "$P/permissions_ready.json" ]]; then break; fi
 echo "[DVD] Waiting for isolated environment and data permissions: $i"
 sleep 5
done
[[ -f "$P/environment_ready.json" && -f "$P/permissions_ready.json" ]]
cd "$P"
for i in $(seq 1 180); do
 [[ -f "$P/diskguard_resume_ready_20261115.json" ]] && break
 echo "[DVD] waiting for verified safe-pause receipt"
 sleep 5
done
[[ -f "$P/diskguard_resume_ready_20261115.json" ]]
"$PY" -u - <<'CHECK'
import torch,torch_npu,json
assert torch.npu.is_available() and torch.npu.device_count()==8
print('[DVD_CLOUD_PREFLIGHT]',json.dumps(dict(torch=torch.__version__,torch_npu=torch_npu.__version__,npus=torch.npu.device_count(),world_size_per_experiment=4,microbatch=4,accumulation=1,global_batch_per_experiment=16,datasets=['vkitti','tartanair','hypersim','re10k'],resume='latest saved model, optimizer and all-rank RNG')),flush=True)
CHECK
exec "$PY" -u "$P/resume_pair_bs4_diskguard_20261115.py"
