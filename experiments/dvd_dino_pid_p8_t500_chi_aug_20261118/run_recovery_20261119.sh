#!/usr/bin/env bash
set -Eeuo pipefail
P=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_p8_t500_chi_aug_20261118
S=/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117
R=inverse
[[ "${MA_NUM_HOSTS:-0}" == 1 && "${MA_NUM_GPUS:-0}" == 8 ]]
exec > >(tee -a "$P/cloud_recovery_20261119_console.log") 2>&1
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PYTHONPATH="$P:$S/deps:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 HCCL_WHITELIST_DISABLE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PID_REPRESENTATION="$R"
PY=/mnt/sfs_turbo/t00845730/zhangyiheng/envs/dvd_dino_cloud_20261114/bin/python
"$PY" - "$P" "$R" <<'CHECK'
import sys,json,hashlib,torch,torch_npu
from pathlib import Path
p=Path(sys.argv[1]);r=sys.argv[2];plan=json.loads((p/'plan.json').read_text())
for n,h in plan['files_sha256'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
assert plan['sr_scale']==1
assert plan['network_timestep']==500.0 and plan['timestep_scale']==1000.0
assert plan['timestep_dtype']=='float32'
assert plan['patch_size']==8 and plan['global_batch']==16
assert plan['text_protocol']=='official_CHI_BOS_plus_last299_fixed300'
cache=torch.load(p/'fixed_depth_prompt_chi300.pt',map_location='cpu',weights_only=True)
assert cache['embedding'].shape==(1,300,2304) and cache['protocol']==plan['text_protocol']
assert json.loads((p/'protocol_acceptance.json').read_text())['passed']
assert torch.npu.device_count()==8 and torch.npu.is_available()
print('CHI300_AUG_SAME_RES_PATCH8_T500_AND_8NPU_VERIFIED',flush=True)
CHECK
cd "$P"
exec "$PY" -u -m torch.distributed.run --standalone --nproc_per_node=8 --master_port=29757 \
 "$P/train_distributed_recovery_20261119.py" --mode depth --manifest "$P/training_manifest.jsonl" \
 --text-cache "$P/fixed_depth_prompt_chi300.pt" --source-checkpoint "$S/frozen_prior_step2500.pt" \
 --output "$P/training" --steps 30000 --resume "/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_p8_t500_chi_aug_20261118/training/checkpoint-step-001000/trainer.pt" --microbatch 1 --accumulation 2 --height 0 --width 0 --eval-every 500 --seed 42 --lr 3e-5
