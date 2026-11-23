import os,sys,json,time,ast,traceback
from pathlib import Path
P=Path(__file__).parent;ROOT=Path("/mnt/sfs_turbo/DVD");sys.path.insert(0,str(ROOT));OUT=P/"original_dvd_same8";OUT.mkdir(exist_ok=True)
import torch,torch_npu
from torch_npu.contrib import transfer_to_npu
import torch.nn.functional as F
import numpy as np,cv2
from types import SimpleNamespace
from omegaconf import OmegaConf
from safetensors.torch import load_file
from diffsynth.pipelines.wan_video_new_determine import ModelConfig
from examples.wanvideo.model_training.WanTrainingModule import WanTrainingModule
DEVICE="npu:0";H,W,T=384,672,9

def atomic(path,d):
 tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(d,indent=2));tmp.replace(path)
def status(stage,**kw):atomic(OUT/"status.json",dict(stage=stage,pid=os.getpid(),time=time.time(),**kw));print(stage,kw,flush=True)
try:
 torch.manual_seed(42);torch.set_num_threads(2);cv2.setNumThreads(1);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
 status("loading")
 val=json.loads((P/"formal_vkitti_dino_2npu_bs4/validation_manifest.json").read_text());atomic(OUT/"validation_manifest.json",val)
 native=ModelConfig.download_if_necessary
 def local(self,*a,**kw):
  if self.path is None and self.origin_file_pattern=="google/*":self.path=str(ROOT);return
  return native(self,*a,**kw)
 ModelConfig.download_if_necessary=local
 args=OmegaConf.load(ROOT/"ckpt/model_config.yaml");args.train_all=False;base=Path("/mnt/sfs_turbo/t00845730/wan21/Wan-AI/Wan2.1-T2V-1.3B")
 model=WanTrainingModule(args=args,accelerator=SimpleNamespace(print=print,device=torch.device(DEVICE)),model_paths=json.dumps([str(base/"diffusion_pytorch_model.safetensors"),str(base/"Wan2.1_VAE.pth")]),trainable_models=None,lora_rank=args.lora_rank,lora_base_model="dit",use_gradient_checkpointing=True)
 sd=load_file(ROOT/"ckpt/dvd_1.1.safetensors");sd={k.removeprefix("pipe.dit."):v for k,v in sd.items() if k.startswith("pipe.dit.")};strict=str(model.pipe.dit.load_state_dict(sd,strict=True));del sd
 model.to(DEVICE).eval().requires_grad_(False)
 # Execute the exact current preprocessing and evaluator, with no DINO context.
 tree=ast.parse((P/"train_distributed.py").read_text());namespace=globals();namespace["set_context"]=lambda rgb,z:None
 for name in ["load_clip","encode","predict","evaluate"]:
  node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name);exec(compile(ast.Module(body=[node],type_ignores=[]),str(P/"train_distributed.py"),"exec"),namespace)
 step=0;status("evaluating",clips=len(val))
 with torch.inference_mode():score=evaluate()
 original=json.loads((OUT/"validation_step0.json").read_text());dino=json.loads((P/"formal_vkitti_dino_2npu_bs4/validation_step250.json").read_text())
 assert [(x["video"],x["start"],x["frames"]) for x in original["per_clip"]]==[(x["video"],x["start"],x["frames"]) for x in dino["per_clip"]]
 result=dict(original_dvd_absrel=score,dvd_dino_step250_absrel=dino["group_aligned_absrel"],relative_reduction=1-dino["group_aligned_absrel"]/score,clips=8,frames=72,strict_load=strict,alignment="per clip global affine fit in inverse depth using GT; depth clipped to .001..80 meters",scope="baseline uses published DVD1.1; DINO model also received250 VKITTI updates, so this does not isolate DINO contribution",same_inputs_verified=True,original_per_clip=original["per_clip"],dino_per_clip=dino["per_clip"])
 atomic(OUT/"result.json",result);status("complete",original_absrel=score,dino_absrel=dino["group_aligned_absrel"])
except Exception as e:status("failed",error=traceback.format_exc());raise
