import json,torch,numpy as np
from depth_core import encode_depth,depth_loss,assemble_prediction,coarse_inverse_proxy
from evaluation import aligned_metrics

def main():
 torch.set_num_threads(2);torch.manual_seed(42)
 d=torch.rand(2,1,32,48)*5+1;mask=torch.ones_like(d,dtype=torch.bool);mask[:,:,:2]=False;d[~mask]=float('nan')
 target,m,enc=encode_depth(d,mask)
 for i in range(2):
  inv=1/d[i][m[i]].numpy();lo,hi=np.quantile(inv,[.02,.98]);expected=np.clip((inv-lo)/max(hi-lo,1e-5),0,1)*2-1
  assert np.allclose(target[i][m[i]].numpy(),expected,atol=2e-6)
  interior=m[i]&(target[i]>-.99)&(target[i]<.99)
  assert torch.allclose(enc.decode(target)[i][interior],d[i][interior],atol=2e-5)
 constant=torch.full_like(d,4.);t,_,e=encode_depth(constant,mask);assert torch.isfinite(t).all();assert torch.allclose(e.decode(t)[mask],constant[mask])
 K=torch.tensor([[50.,0,24],[0,50,16],[0,0,1]]).repeat(2,1,1)
 for mode in ['depth','residual']:
  raw=torch.randn(2,3,32,48,requires_grad=True)*.1;raw.retain_grad();base=coarse_inverse_proxy(torch.rand_like(d));pred=assemble_prediction(raw,base,mode)
  loss=depth_loss(pred,d,mask,K,torch.Generator().manual_seed(1));assert set(loss)=={'total','l1','gradient'};assert torch.allclose(loss['total'],loss['l1']+2*loss['gradient']);assert all(torch.isfinite(v) for v in loss.values());loss['total'].backward();assert raw.grad is not None and torch.isfinite(raw.grad).all() and raw.grad.abs().sum()>0
  flat=depth_loss(pred.detach().requires_grad_(),constant,mask,K,torch.Generator().manual_seed(1));assert all(torch.isfinite(v) for v in flat.values());flat['total'].backward()
 # Perfect direct/residual predictions must be identical, including VNL RNG.
 base=coarse_inverse_proxy(torch.rand_like(d));raw=(target-base).repeat(1,3,1,1);reconstructed=assemble_prediction(raw,base,'residual');assert torch.allclose(reconstructed,target,atol=1e-6)
 l=depth_loss(reconstructed,d,mask,K,torch.Generator().manual_seed(5));assert l['l1']<1e-6 and l['gradient']<1e-6
 # A score affine in inverse depth must recover metric depth in benchmark scoring.
 gt=np.linspace(1,10,32*48).reshape(32,48);score=2*(.7/gt+.1)-1;v=np.ones_like(gt,dtype=bool)
 metrics,_=aligned_metrics((score+1)/2,gt,v,80);assert metrics['absrel']<1e-10
 print(json.dumps(dict(status='passed',first_stage_target_equivalence=True,constant_depth_finite=True,finite_backward_both_modes=True,residual_final_prediction_equivalence=True,inverse_affine_exact_recovery=True,no_virtual_normal_loss=True)))
if __name__=='__main__':main()
