#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dino_pixel_decoder_20261116
exec > >(tee -a "$P/cloud_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export DVD_MICRO_BATCH=1 DVD_ACCUMULATION=2
export DVD_INITIAL_CHECKPOINT="$P/training/last.pt"
export DVD_RUN_ID=dino-pixel-decoder-20261116
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
cd "$P"
"$PY" - <<'PY'
import torch,torch_npu,json,shutil
assert torch.npu.device_count()==8
assert shutil.disk_usage('.').free>64*2**30
state=torch.load('training/last.pt',map_location='cpu',mmap=True,weights_only=False)
assert state['step']>=2834 and 'optimizer' in state
print(json.dumps(dict(stage='preflight',npus=8,source_step=state['step'],global_batch=16)))
PY
export DVD_OUTPUT_DIR="$P/probe_r2" DVD_PROBE_UPDATES=6
"$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 "$P/train_pixel.py" --arm dino
"$PY" - <<'PY'
import json
from pathlib import Path
p=Path('probe_r2');a=json.loads((p/'acceptance.json').read_text());assert a['passed'] and a['decoder_trainable'] and a['encoder_frozen']
peaks=[json.loads((p/f'probe_peak_rank{i}.json').read_text()) for i in range(8)]
assert all(x['peak_allocated_gib']<x['total_gib']*.9 for x in peaks)
Path('probe_accepted.json').write_text(json.dumps(dict(acceptance=a,peaks=peaks),indent=2))
print('PIXEL_DECODER_PROBE_ACCEPTED',flush=True)
PY
export DVD_OUTPUT_DIR="$P/training" DVD_PROBE_UPDATES=0
exec "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 "$P/train_pixel.py" --arm dino
