"""Inverse-depth depth/residual targets and masked pixel supervision."""
from dataclasses import dataclass
import torch
import os
REP=os.environ.get("PID_REPRESENTATION","inverse")
from torch import nn
import torch.nn.functional as F

@dataclass
class InverseDepthEncoding:
    low: torch.Tensor
    span: torch.Tensor
    def decode(self, score):
        shape=(-1,)+(1,)*(score.ndim-1)
        inverse=(score+1)*.5*self.span.view(shape)+self.low.view(shape)
        return inverse.clamp_min(1e-6).reciprocal()


def encode_depth(depth, valid):
    """Same valid inverse-depth p2/p98 and denominator floor as stage one.

    Stage one uses q in [0,1] before VAE preprocessing; PiD predicts 2*q-1.
    Constant-depth images remain valid: span is floored, never divided by zero.
    """
    if depth.ndim!=4 or depth.shape[1]!=1 or valid.shape!=depth.shape:
        raise ValueError('depth and valid must be B,1,H,W')
    valid=valid.bool() & torch.isfinite(depth) & (depth>0)
    value=depth.clamp_min(1e-4).reciprocal() if REP=="inverse" else torch.log1p(depth.clamp_min(0))
    inverse=torch.where(valid,value,torch.zeros_like(depth))
    lows,spans=[],[]
    for i in range(len(depth)):
        values=inverse[i][valid[i]].detach().float().cpu()
        if values.numel()<3:raise ValueError('insufficient valid depth')
        lo,hi=torch.quantile(values,torch.tensor([.02,.98])).tolist()
        lows.append(lo);spans.append(max(hi-lo,1e-5))
    low=depth.new_tensor(lows);span=depth.new_tensor(spans)
    q=((inverse-low[:,None,None,None])/span[:,None,None,None]).clamp(0,1)
    score=torch.where(valid,2*q-1,torch.zeros_like(q))
    return score,valid,InverseDepthEncoding(low,span)


@torch.no_grad()
def coarse_inverse_proxy(decoded_inverse):
    """Keep DVD's own normalized inverse score; no reciprocal/log/requantile."""
    if decoded_inverse.ndim!=4 or decoded_inverse.shape[1]!=1 or not torch.isfinite(decoded_inverse).all():
        raise ValueError('invalid frozen inverse score')
    return 2*decoded_inverse.float()-1


def assemble_prediction(raw, coarse, mode):
    if raw.ndim != 4 or raw.shape[1] != 3:
        raise ValueError('PiD output must be B,3,H,W')
    predicted = raw.float().mean(1, keepdim=True)
    if mode == 'depth':
        return predicted
    if mode == 'residual':
        if coarse.shape != predicted.shape or coarse.requires_grad:
            raise ValueError('residual baseline must be frozen B,1,H,W')
        return predicted + coarse
    raise ValueError(mode)


def gradient_matching(pred, target, mask):
    total = pred.sum()*0
    for stride in (1,2,4,8):
        p,t,m = pred[...,::stride,::stride],target[...,::stride,::stride],mask[...,::stride,::stride]
        dx = ((p[...,1:]-p[...,:-1])-(t[...,1:]-t[...,:-1])).abs()
        dy = ((p[...,1:,:]-p[...,:-1,:])-(t[...,1:,:]-t[...,:-1,:])).abs()
        mx = m[...,1:] & m[...,:-1]; my = m[...,1:,:] & m[...,:-1,:]
        total = total + (dx*mx).sum()/mx.sum().clamp_min(1) + (dy*my).sum()/my.sum().clamp_min(1)
    return total/4


def depth_loss(prediction, metric_depth, valid, intrinsics=None, generator=None):
    # Intrinsics/generator are accepted for compatibility but never used.
    # No metric decoding, 3D point construction, or virtual-normal supervision.
    target,mask,_ = encode_depth(metric_depth.float(), valid)
    if prediction.shape != target.shape or not torch.isfinite(prediction).all():
        raise ValueError('nonfinite/mismatched prediction')
    l1=((prediction-target).abs()*mask).sum()/mask.sum().clamp_min(1)
    grad=gradient_matching(prediction,target,mask)
    return dict(total=l1+2*grad,l1=l1,gradient=grad)


class IdentityConvGELUConv(nn.Module):
    """Exact identity via GELU(x)-GELU(-x)=x; no approximate identity claim."""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels,2*channels,3,padding=1)
        self.conv2 = nn.Conv2d(2*channels,channels,3,padding=1)
        with torch.no_grad():
            for p in self.parameters(): p.zero_()
            idx = torch.arange(channels)
            self.conv1.weight[idx,idx,1,1] = 1
            self.conv1.weight[channels+idx,idx,1,1] = -1
            self.conv2.weight[idx,idx,1,1] = 1
            self.conv2.weight[idx,channels+idx,1,1] = -1
    def forward(self,x):
        return self.conv2(F.gelu(self.conv1(x)))


class ContinuityReadout(nn.Module):
    """Normalize -> four 2x unpatchifications + conv mixing -> original linear.

    Single-device image-grid execution only (DDP replicas work; CP slices don't).
    No mutable global image-size state: model calls bind a grid per forward.
    """
    def __init__(self, original, patch_size=16, channels=16):
        super().__init__()
        if patch_size & (patch_size-1): raise ValueError('power-of-two patch required')
        self.norm = original.norm
        self.linear = original.linear
        self.patch_size = patch_size
        self.channels = channels
        r=patch_size; blocks=[]
        while r>1:
            r//=2; blocks.append(IdentityConvGELUConv(channels*r*r))
        self.mixers = nn.ModuleList(blocks)
        self.grid = None
    def forward(self, tokens):
        if self.grid is None: raise RuntimeError('image grid not bound')
        b,hp,wp = self.grid; p=self.patch_size; c=self.channels
        if tokens.shape != (b*hp*wp,p*p,c): raise ValueError('unexpected pixel token shape')
        features = self.norm(tokens).reshape(b,hp,wp,p,p,c)
        r=p; hg,wg=hp,wp
        for block in self.mixers:
            r2=r//2
            features=features.reshape(b,hg,wg,2,r2,2,r2,c).permute(0,1,3,2,5,4,6,7).reshape(b,hg*2,wg*2,r2,r2,c)
            hg*=2;wg*=2;r=r2
            packed=features.permute(0,3,4,5,1,2).reshape(b,r*r*c,hg,wg)
            packed=block(packed)
            features=packed.reshape(b,r,r,c,hg,wg).permute(0,4,5,1,2,3)
        features=features.reshape(b,hp,p,wp,p,c).permute(0,1,3,2,4,5).reshape(b*hp*wp,p*p,c)
        return self.linear(features)
