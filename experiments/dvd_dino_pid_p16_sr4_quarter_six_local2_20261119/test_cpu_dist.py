import os,torch,torch_npu
import cpu_dist as dist
rank=int(os.environ['RANK']);dist.init_process_group()
# Simulate accelerator API monkey-patching used by the DVD stack.
import torch_npu.contrib.transfer_to_npu
x=torch.tensor([rank+1.],device='cpu');dist.all_reduce(x);assert x.item()==3
out=[None,None];dist.all_gather_object(out,dict(rank=rank,values=[1,2,3]));assert sorted(z['rank'] for z in out)==[0,1]
dist.barrier();print('DIRECT_CPU_GLOO_SMOKE_PASSED',rank,flush=True);dist.destroy_process_group()
