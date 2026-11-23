import os,torch,torch_npu,torch.distributed as d
from datetime import timedelta
r=int(os.environ["LOCAL_RANK"]);torch.npu.set_device(r);d.init_process_group("hccl",timeout=timedelta(seconds=90));x=torch.tensor([r+1.],device=f"npu:{r}");d.all_reduce(x);assert x.item()==3;print("COMM_PASS",r,flush=True);d.destroy_process_group()
