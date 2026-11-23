#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dino_fourdata_pixel_from2500_20261116
exec > >(tee -a "$P/cloud_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
[[ "${MA_NUM_HOSTS:?}" == 1 && "${MA_NUM_GPUS:?}" == 8 ]]
export OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export DVD_MICRO_BATCH=1 DVD_ACCUMULATION=2 DVD_RUN_ID=fourdata-pixel2500-20261116
export DVD_INITIAL_CHECKPOINT="$P/source/trainer.pt"
if [[ -f "$P/training/last.pt" ]]; then export DVD_INITIAL_CHECKPOINT="$P/training/last.pt"; fi
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
cd "$P"
export DVD_OUTPUT_DIR="$P/probe" DVD_PROBE_UPDATES=4
"$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 "$P/train_pixel.py" --arm dino
"$PY" - <<'CHECK'
from pathlib import Path
import json
p=Path('probe');a=json.loads((p/'acceptance.json').read_text());assert a['passed'] and a['decoder_trainable'] and a['encoder_frozen']
assert all(g['norm']>0 for g in a['gradient_groups'].values())
peaks=[json.loads((p/f'probe_peak_rank{i}.json').read_text()) for i in range(8)];assert all(v['peak_allocated_gib']<v['total_gib']*.95 for v in peaks)
Path('probe_accepted.json').write_text(json.dumps(dict(acceptance=a,peaks=peaks),indent=2))
CHECK
export DVD_OUTPUT_DIR="$P/training" DVD_PROBE_UPDATES=0
exec "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 "$P/train_pixel.py" --arm dino
