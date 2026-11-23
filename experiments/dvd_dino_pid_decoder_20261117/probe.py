"""Synthetic wiring/optimizer probe. NOT training evidence on depth datasets."""
import argparse,json,time
from pathlib import Path
import torch
from pid_depth import build_pretrained
from depth_core import depth_loss,coarse_log_proxy

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['depth','residual'],required=True);ap.add_argument('--device',default='npu:0');ap.add_argument('--output',required=True);a=ap.parse_args()
    import torch_npu
    torch.set_num_threads(4);torch.manual_seed(42)
    torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
    device=torch.device(a.device);torch.npu.set_device(device)
    model=build_pretrained(a.mode).to(device).train()
    rgb=torch.rand(1,3,32,48,device=device)
    latent=torch.randn(1,16,4,6,device=device,dtype=torch.bfloat16)
    # Only smoke tests use zero text. Real runs REQUIRE actual cached embeddings.
    text=torch.zeros(1,8,2304,device=device,dtype=torch.bfloat16)
    mask=torch.ones(1,8,device=device,dtype=torch.long)
    coarse=coarse_log_proxy(torch.rand(1,1,32,48,device=device))
    metric=torch.rand(1,1,32,48,device=device)*5+1;valid=torch.ones_like(metric,dtype=torch.bool)
    k=torch.tensor([[[50.,0,24],[0,50,16],[0,0,1]]],device=device)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-5,foreach=False)
    before=model.net.final_layer.linear.weight.detach().clone()
    start=time.time()
    with torch.autocast('npu',dtype=torch.bfloat16):
        predicted=model(rgb,latent,text,mask,coarse)
    # Geometry in FP32 outside autocast.
    losses=depth_loss(predicted,metric,valid,k,torch.Generator().manual_seed(9))
    losses['total'].backward()
    finite=all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    assert finite
    assert model.net.lq_proj.latent_proj[0].weight.grad is not None
    grads=[name for name,p in model.named_parameters() if p.requires_grad and p.grad is None]
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,foreach=False)
    opt.step();torch.npu.synchronize()
    changed=(model.net.final_layer.linear.weight-before).abs().max().item()
    assert changed>0
    result=dict(status='passed_synthetic_optimizer_probe',mode=a.mode,seconds=time.time()-start,
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                output_shape=list(predicted.shape),finite_gradients=finite,head_update_max=changed,
                peak_allocated_gb=torch.npu.max_memory_allocated()/1024**3,
                missing_gradients=grads,losses={k:v.item() for k,v in losses.items()},
                synthetic=True,real_dataset_training=False,zero_text_smoke_only=True)
    Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
