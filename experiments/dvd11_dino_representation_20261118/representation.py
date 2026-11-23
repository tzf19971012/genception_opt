"""Clip-shared target normalization and representation-aware benchmark alignment."""
import numpy as np

def encode_depth(depth, valid, representation):
    d=np.asarray(depth,dtype=np.float32);m=np.asarray(valid,dtype=bool)&np.isfinite(d)&(d>0)
    if m.sum()<3:raise ValueError('insufficient valid depth')
    safe=np.where(m,d,1)
    if representation=='inverse':v=1/np.maximum(safe,1e-4)
    elif representation=='log':v=np.log1p(safe)
    else:raise ValueError(representation)
    lo,hi=np.quantile(v[m],[.02,.98]);span=max(float(hi-lo),1e-5)
    q=np.clip((v-lo)/span,0,1).astype(np.float32);q[~m]=0
    return q

def align_prediction(score,gt,valid,representation,maximum):
    # Same two GT-fit parameters, but the correct target coordinate for each arm.
    # No claim these are the same prediction-to-depth calibration family.
    x=np.asarray(score,dtype=np.float64);g=np.asarray(gt,dtype=np.float64);m=np.asarray(valid,dtype=bool)
    target=1/g[m] if representation=='inverse' else np.log1p(g[m])
    matrix=np.column_stack([x[m],np.ones(m.sum())]);scale,shift=np.linalg.lstsq(matrix,target,rcond=None)[0]
    y=x*scale+shift
    if representation=='inverse':d=1/np.maximum(y,1/maximum)
    elif representation=='log':d=np.expm1(np.clip(y,0,np.log1p(maximum)))
    else:raise ValueError(representation)
    return d.clip(.001,maximum),float(scale),float(shift)
