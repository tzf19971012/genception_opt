from pathlib import Path
import os,json,time,subprocess,hashlib
import torch
p=Path(__file__).parent;r=p/"formal_vkitti_dino_2npu_bs4"
for _ in range(120):
 s=json.loads((r/"status.json").read_text())
 if s["status"]=="paused" and not Path("/proc/2284387").exists():break
 if s["status"]=="failed":raise RuntimeError(s)
 time.sleep(2)
else:raise RuntimeError("Training did not checkpoint and pause")
state=torch.load(str(r/"last.pt"),map_location="cpu",weights_only=False,mmap=True);step=state["step"];assert step==s["step"] and "optimizer" in state and state["world_size"]==2;del state
backup=r/("before_hypersim_step"+str(step)+".pt")
if not backup.exists():os.link(r/"last.pt",backup)
for rank in range(2):assert (r/f"rng_step{step}_rank{rank}.pt").exists()
(r/"STOP").unlink()
receipt=dict(stage="launching",source_step=step,source_checkpoint=str(backup),model_optimizer_preserved=True,learning_rate=1e-5,world_size=2,microbatch=4,effective_clips=8,sample_ratio="VKITTI:TartanAir:Hypersim=1:1:1 across3 updates",manifest=str(p/"hypersim_manifest.json"),manifest_sha256=hashlib.sha256((p/"hypersim_manifest.json").read_bytes()).hexdigest(),datasets="VKITTI320 videos + TartanAir738 trajectory-sides + Hypersim59543 train images; no val/test images",validation="unchanged8 VKITTI clips",diode="full771 report-only for each saved checkpoint",time=time.time())
f=open(p/"logs/resume_hypersim_20261114.log","a");proc=subprocess.Popen(["bash",str(p/"run_formal_dino_2npu_bs4.sh")],cwd=p,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);receipt.update(stage="launched",pid=proc.pid);(p/"hypersim_transition.json").write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
