"""Meaningful invariants: pretrained readout preserved; residual equivalence; masked geometry."""
import json
import torch
from torch import nn
from depth_core import *

def main():
    torch.set_num_threads(4);torch.manual_seed(1337)
    original=nn.Module();original.norm=nn.LayerNorm(4);original.linear=nn.Linear(4,3)
    head=ContinuityReadout(original,patch_size=4,channels=4)
    head.grid=(2,2,3)
    tokens=torch.randn(12,16,4,requires_grad=True)
    expected=original.linear(original.norm(tokens))
    actual=head(tokens)
    identity_error=(actual-expected).abs().max().item()
    assert torch.allclose(actual,expected,atol=1e-6,rtol=1e-5),identity_error
    actual.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    base=coarse_log_proxy(torch.rand(2,1,32,48))
    assert not base.requires_grad and torch.isfinite(base).all()
    d=torch.rand(2,1,32,48)*5+1
    mask=torch.ones_like(d,dtype=torch.bool);mask[:,:,0:3]=False
    d[~mask]=float('nan')
    target,_,encoding=encode_depth(d,mask)
    raw=torch.randn(2,3,32,48,requires_grad=True)
    assert torch.allclose(assemble_prediction(raw,base,'residual')-base,assemble_prediction(raw,base,'depth'),atol=1e-6)
    k=torch.tensor([[50.,0,24],[0,50.,16],[0,0,1]]).repeat(2,1,1)
    losses=depth_loss(assemble_prediction(raw,base,'residual'),d,mask,k,torch.Generator().manual_seed(1))
    assert all(torch.isfinite(v) for v in losses.values()),losses
    losses['total'].backward()
    assert torch.isfinite(raw.grad).all() and raw.grad.abs().sum()>0
    # An exact score target should produce zero L1/gradient. Quantile clipping
    # intentionally changes extreme metric depths, so VNL need not be zero there.
    assert gradient_matching(target,target,mask)==0
    report=dict(status='passed',cpm_identity_max_error=identity_error,finite_masked_backward=True,
                residual_equals_raw_plus_frozen_base=True,losses={k:float(v.detach()) for k,v in losses.items()})
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
