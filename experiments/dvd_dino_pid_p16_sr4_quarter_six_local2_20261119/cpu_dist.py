"""Direct CPU Gloo group, isolated from process-wide accelerator backend remapping."""
import os,pickle
from datetime import timedelta
import torch
import torch.distributed as native
ReduceOp=native.ReduceOp
_GROUP=None
_STORE=None
_WORLD=1

def init_process_group(backend=None,timeout=timedelta(minutes=60)):
 global _GROUP,_STORE,_WORLD
 _WORLD=int(os.environ['WORLD_SIZE']);rank=int(os.environ['RANK'])
 _STORE=native.TCPStore(os.environ['MASTER_ADDR'],int(os.environ['MASTER_PORT']),is_master=False,timeout=timeout)
 prefix=native.PrefixStore('pid_sr4_cpu_only_v1',_STORE)
 _GROUP=native.ProcessGroupGloo(prefix,rank,_WORLD,timeout)

def get_world_size():return _WORLD

def all_reduce(tensor,op=ReduceOp.SUM):
 assert tensor.device.type=='cpu'
 options=native.AllreduceOptions();options.reduceOp=op
 _GROUP.allreduce([tensor],options).wait()

def all_gather(outputs,tensor):
 assert tensor.device.type=='cpu'
 _GROUP.allgather([outputs],[tensor]).wait()

def all_gather_object(outputs,obj):
 data=pickle.dumps(obj,protocol=pickle.HIGHEST_PROTOCOL)
 length=torch.tensor([len(data)],dtype=torch.int64,device='cpu');lengths=[torch.empty_like(length) for _ in range(_WORLD)];all_gather(lengths,length)
 width=max(int(t.item()) for t in lengths);buffer=torch.zeros(width,dtype=torch.uint8,device='cpu');buffer[:len(data)]=torch.tensor(list(data),dtype=torch.uint8,device='cpu')
 collected=[torch.empty_like(buffer) for _ in range(_WORLD)];all_gather(collected,buffer)
 for i,(buf,n) in enumerate(zip(collected,lengths)):outputs[i]=pickle.loads(bytes(buf[:int(n.item())].tolist()))

def barrier():_GROUP.barrier().wait()
def is_initialized():return _GROUP is not None

def destroy_process_group():
 global _GROUP,_STORE
 _GROUP=None;_STORE=None
