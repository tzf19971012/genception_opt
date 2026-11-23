#!/usr/bin/env bash
set -Eeuo pipefail
id
P=/mnt/sfs_turbo/DVD/experiments/dino_fivedata_cloud8_resume631_20261116
exec > >(tee -a "$P/cloud_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
[[ "${MA_NUM_HOSTS:?}" == 1 && "${MA_NUM_GPUS:?}" == 8 ]]
export OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export DVD_MICRO_BATCH=2 DVD_ACCUMULATION=1 DVD_PROBE_UPDATES=0 DVD_RUN_ID=five-cloud8-resume631-20261116 DVD_MEMORY_FRACTION=.90
export DVD_OUTPUT_DIR="$P/training" PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
cd "$P"
while [[ ! -f "$P/data_access_cloud_gid100_verified.json" ]]; do echo Waiting_for_DL3DV_access_verification; sleep 5; done
"$PY" - <<'CHECK'
import torch,torch_npu,json
assert torch.npu.device_count()==8
s=torch.load('training/last.pt',map_location='cpu',mmap=True,weights_only=False);assert s['step']>=631 and 'optimizer' in s
print(json.dumps(dict(stage='preflight',npus=8,source_step=s['step'],global_batch=16)))
CHECK
exec "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 "$P/train_five.py" --arm dino
