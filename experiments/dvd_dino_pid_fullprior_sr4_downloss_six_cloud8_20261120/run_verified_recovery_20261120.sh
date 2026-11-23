#!/usr/bin/env bash
set -Eeo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_fullprior_sr4_downloss_six_cloud8_20261120
source /usr/local/Ascend/ascend-toolkit/set_env.sh
/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python - "$P" <<'VERIFY'
import sys,json,hashlib
from pathlib import Path
p=Path(sys.argv[1]);a=json.loads((p/'recovery_latest1_20261120.json').read_text())
assert hashlib.sha256((p/'train_recovery_latest1_20261120.py').read_bytes()).hexdigest()==a['recovery_sha256']
assert hashlib.sha256((p/'run_recovery_latest1_20261120.sh').read_bytes()).hexdigest()==a['entry_sha256']
assert Path(a['checkpoint']).exists()
print('DISK_RECOVERY_VERIFIED',json.dumps(a),flush=True)
VERIFY
exec bash "$P/run_recovery_latest1_20261120.sh"
