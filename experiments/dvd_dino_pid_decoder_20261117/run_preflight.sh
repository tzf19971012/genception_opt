#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export ASCEND_RT_VISIBLE_DEVICES=3 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONPATH="$P/deps:${PYTHONPATH:-}"
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
for i in $(seq 1 300); do
 [[ -f "$P/fixed_depth_prompt.pt" && -f "$P/data_acceptance.json" ]] && break
 sleep 2
done
[[ -f "$P/fixed_depth_prompt.pt" && -f "$P/data_acceptance.json" ]]
"$PY" -u "$P/probe_real.py" --mode depth
"$PY" -u "$P/probe_real.py" --mode residual
"$PY" - "$P" <<'PY'
import sys,json,hashlib
from pathlib import Path
r=Path(sys.argv[1]);names=['prior_acceptance.json','data_acceptance.json','text_cache_acceptance.json','real_probe_depth.json','real_probe_residual.json']
checks={name:json.loads((r/name).read_text()) for name in names}
assert all(v['status']=='passed' for v in checks.values())
files=['depth_core.py','pid_depth.py','dvd_prior.py','training_data.py','train_distributed.py','evaluation.py','run_cloud.sh','fixed_depth_prompt.pt','training_manifest.jsonl']
payload=dict(status='passed',checks=checks,files_sha256={name:hashlib.sha256((r/name).read_bytes()).hexdigest() for name in files},note='real full-resolution optimizer probes in shared cloud Python; cloud container/world8 still requires verification')
(r/'preflight_acceptance.json').write_text(json.dumps(payload,indent=2))
print('PREFLIGHT_READY',flush=True)
PY
