"""Two local NPU replicas with explicit FP32 CPU/Gloo gradient averaging."""
import torch
import cpu_dist as dist

def average_gradients(model,max_elements=16*1024*1024):
 world=dist.get_world_size();pending=[];count=0
 def flush():
  if not pending:return
  host=torch.cat([p.grad.detach().reshape(-1) for p in pending]).cpu()
  dist.all_reduce(host,op=dist.ReduceOp.SUM);host.div_(world)
  offset=0
  for p in pending:
   n=p.numel();p.grad.copy_(host[offset:offset+n].view_as(p.grad).to(p.grad.device));offset+=n
 for p in model.parameters():
  if p.requires_grad and p.grad is not None:
   if pending and count+p.numel()>max_elements:flush();pending=[];count=0
   pending.append(p);count+=p.numel()
 flush()

def verify_replicas(model):
 signature=torch.cat([p.detach().reshape(-1)[:32].float().cpu() for p in model.parameters() if p.requires_grad])
 gathered=[torch.empty_like(signature) for _ in range(dist.get_world_size())];dist.all_gather(gathered,signature)
 maximum=max(float((x-gathered[0]).abs().max()) for x in gathered)
 if maximum>1e-7:raise ValueError('replica weights differ after synchronized AdamW: '+str(maximum))
 return maximum
