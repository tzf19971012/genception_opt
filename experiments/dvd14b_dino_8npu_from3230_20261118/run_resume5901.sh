#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd14b_dino_8npu_from3230_20261118
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export DVD14_ARM=dino
export OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$P/runtime:$P:${PYTHONPATH:-}"
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
[[ "${MA_NUM_HOSTS:?}" == 1 ]]
[[ "${MA_NUM_GPUS:?}" == 8 ]]
[[ -f "$P/plan.json" ]]
export HCCL_CONNECT_TIMEOUT=120
cd "$P"
[[ "${DVD14_ARM:?}" == baseline || "$DVD14_ARM" == dino ]]
exec > >(tee -a "$P/resume5901_console.log") 2>&1
"$PY" - <<'CHECK'
import os,json,glob,torch,torch_npu,torch.distributed as dist
from pathlib import Path
info=dict(torch=torch.__version__,torch_npu=torch_npu.__version__,npus=torch.npu.device_count(),gloo=dist.is_gloo_available(),device_files=glob.glob('/dev/davinci[0-9]*'),visibility={k:os.environ.get(k) for k in ['ASCEND_RT_VISIBLE_DEVICES','ASCEND_VISIBLE_DEVICES','NPU_VISIBLE_DEVICES','MA_NUM_GPUS']})
Path('/mnt/sfs_turbo/DVD/experiments/dvd14b_dino_8npu_from3230_20261118/hardware_'+os.environ['DVD14_ARM']+'.json').write_text(json.dumps(info,indent=2))
print('Hardware verified:',json.dumps(info),flush=True)
assert info['npus']==8 and info['gloo']
CHECK
exec "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 "$P/train_resume5901.py"
