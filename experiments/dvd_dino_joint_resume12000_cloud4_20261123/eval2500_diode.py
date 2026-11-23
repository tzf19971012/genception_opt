from pathlib import Path
import os,sys,json,time
P=Path('/mnt/sfs_turbo/DVD/experiments/dvd_dino_joint_decoder_dit_lr1e6_six_cloud4_20261121')
sys.path.insert(0,str(P))
import torch,torch_npu,torch.distributed as dist
from datetime import timedelta
from torch_npu.contrib import transfer_to_npu
from dvd_prior import FrozenDVDPrior
from joint_prior import FrozenDVDPrior as JointPrior
from model import DecoderOnly
rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE']);local=int(os.environ['LOCAL_RANK']);device=torch.device('npu',local)
torch.npu.set_device(device);torch.set_num_threads(4);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
import cv2
cv2.setNumThreads(1)
dist.init_process_group('hccl',timeout=timedelta(minutes=60))
OUT=P/'evaluation_2500_diode_repair';OUT.mkdir(exist_ok=True)
def status(**kw):
 f=OUT/f'rank{rank}_status.json';q=f.with_suffix('.tmp');q.write_text(json.dumps(dict(time=time.time(),rank=rank,**kw),indent=2));q.replace(f)
try:
 status(status='loading')
 source='/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117/frozen_prior_step2500.pt'
 prior=FrozenDVDPrior(source,device)
 model=DecoderOnly(prior).to(device);model.joint_prior=JointPrior(source,device)
 checkpoint=P/'resume_trainer.pt';st=torch.load(str(checkpoint),map_location='cpu',weights_only=False,mmap=True);assert st['optimizer_step']==2500
 model.decoder.load_state_dict(st['decoder'],strict=True)
 names=dict(model.joint_prior.model.pipe.dit.named_parameters());expected={n for n,v in names.items() if v.requires_grad};assert expected==set(st['dit_trainable'])
 with torch.no_grad():
  for n,v in st['dit_trainable'].items():names[n].copy_(v)
 del st
 model.eval();model.requires_grad_(False)
 # Same evaluator, restricted to the missing DIODE dataset; no metric/protocol changes.
 code=(P/'evaluation.py').read_text().replace("for dataset in ['KITTI','NYUv2','DIODE']:","for dataset in ['DIODE']:")
 ns={};exec(compile(code,str(P/'evaluation.py'),'exec'),ns)
 status(status='evaluating',step=2500,total=771)
 report=ns['evaluate'](model,prior,OUT,2500,rank,world,limit=0)
 status(status='complete',step=2500,total=771)
finally:
 dist.destroy_process_group()
