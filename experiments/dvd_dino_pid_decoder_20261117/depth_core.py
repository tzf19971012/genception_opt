"""Shared EagleDepth-style depth/residual targets and masked pixel supervision."""
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F

@dataclass
class LogDepthEncoding:
    low: torch.Tensor
    high: torch.Tensor
    def decode(self, score):
        shape = (-1,) + (1,) * (score.ndim - 1)
        logd = (score + 1) * .5 * (self.high-self.low).view(shape) + self.low.view(shape)
        return torch.expm1(logd.clamp(0, 12)).clamp_min(1e-4)


def encode_depth(depth, valid):
    """Return per-image log1p depth, valid mask, and TRAIN-only metric decoder."""
    if depth.ndim != 4 or depth.shape[1] != 1 or valid.shape != depth.shape:
        raise ValueError('depth and valid must be B,1,H,W')
    valid = valid.bool() & torch.isfinite(depth) & (depth > 0)
    logs = torch.log1p(torch.where(valid, depth, torch.zeros_like(depth)))
    lows, highs = [], []
    # CPU quantiles avoid unsupported NPU quantile/double operations; GT has no grad.
    for b in range(len(depth)):
        values = logs[b][valid[b]].detach().float().cpu()
        if values.numel() < 3:
            raise ValueError('insufficient valid depth')
        lo, hi = torch.quantile(values, torch.tensor([.02, .98])).tolist()
        if hi-lo < 1e-5:
            raise ValueError('degenerate log-depth range')
        lows.append(lo); highs.append(hi)
    low = depth.new_tensor(lows); high = depth.new_tensor(highs)
    score = (2*(logs-low[:,None,None,None])/(high-low)[:,None,None,None]-1).clamp(-1, 1)
    return torch.where(valid, score, torch.zeros_like(score)), valid, LogDepthEncoding(low, high)


@torch.no_grad()
def coarse_log_proxy(decoded_inverse):
    """Deterministic GT-free baseline in log-score coordinates, NOT metric depth.

    DVD's decoded inverse-depth score has unknown affine calibration. Interpret its
    positive score as relative inverse depth, log-transform its reciprocal, and
    percentile-normalize. Both ablations receive identical latent conditions.
    """
    q = decoded_inverse.float()
    if q.ndim != 4 or q.shape[1] != 1 or not torch.isfinite(q).all():
        raise ValueError('coarse inverse depth must be finite B,1,H,W')
    relative = q.clamp_min(1e-3).reciprocal()
    logs = torch.log1p(relative)
    result = []
    for b in range(len(q)):
        lo, hi = torch.quantile(logs[b].flatten().cpu(), torch.tensor([.02, .98])).tolist()
        if hi-lo < 1e-5:
            result.append(torch.zeros_like(q[b]))
        else:
            result.append((2*(logs[b]-lo)/(hi-lo)-1).clamp(-1,1))
    return torch.stack(result)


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


def virtual_normal_loss(pred_metric, gt_metric, mask, intrinsics, generator=None, triplets=2048):
    """Random nonlocal point triples; actual resized/cropped intrinsics required."""
    b,_,h,w = pred_metric.shape
    if intrinsics is None or intrinsics.shape != (b,3,3):
        raise ValueError('virtual normal loss requires actual camera K [B,3,3]')
    if not torch.isfinite(intrinsics).all() or (intrinsics[:,[0,1],[0,1]] <= 0).any():
        raise ValueError('invalid focal lengths')
    losses = []
    for i in range(b):
        # Sampling on CPU permits identical RNG on NPU and CPU, independent of mode.
        ids = torch.nonzero(mask[i,0].flatten().detach().cpu(),as_tuple=False).flatten()
        if len(ids)<3:
            raise ValueError('insufficient valid samples for VNL')
        selection = ids[torch.randint(len(ids),(triplets,3),generator=generator)].to(pred_metric.device)
        y = torch.div(selection,w,rounding_mode='floor').float(); x = (selection%w).float()
        # Exclude duplicate/local triples and nearly collinear GT 3D triples.
        sep = torch.stack([((x[:,a]-x[:,c])/w).square()+((y[:,a]-y[:,c])/h).square() for a,c in ((0,1),(0,2),(1,2))],-1).amin(-1)>.03**2
        pixels = torch.stack([x,y,torch.ones_like(x)],-1)
        rays = pixels @ torch.linalg.inv(intrinsics[i].float()).T
        def points(d):
            return rays*d[i,0].flatten()[selection][...,None]
        p,g = points(pred_metric),points(gt_metric)
        ga,gb = g[:,1]-g[:,0],g[:,2]-g[:,0]
        gn = torch.linalg.cross(ga,gb,dim=-1)
        geometric = gn.norm(dim=-1) > .01*(ga.norm(dim=-1)*gb.norm(dim=-1)).clamp_min(1e-8)
        pn = torch.linalg.cross(p[:,1]-p[:,0],p[:,2]-p[:,0],dim=-1)
        keep = sep & geometric & (pn.norm(dim=-1)>1e-10)
        err = (F.normalize(pn,dim=-1,eps=1e-8)-F.normalize(gn,dim=-1,eps=1e-8)).abs().sum(-1)
        losses.append((err*keep).sum()/keep.sum().clamp_min(1))
    return torch.stack(losses).mean()


def depth_loss(prediction, metric_depth, valid, intrinsics, generator=None):
    target,mask,encoding = encode_depth(metric_depth.float(), valid)
    if prediction.shape != target.shape or not torch.isfinite(prediction).all():
        raise ValueError('nonfinite/mismatched prediction')
    l1 = ((prediction-target).abs()*mask).sum()/mask.sum().clamp_min(1)
    grad = gradient_matching(prediction,target,mask)
    vn = virtual_normal_loss(encoding.decode(prediction),metric_depth.float(),mask,intrinsics,generator)
    return dict(total=l1+2*grad+.5*vn,l1=l1,gradient=grad,virtual_normal=vn)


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
