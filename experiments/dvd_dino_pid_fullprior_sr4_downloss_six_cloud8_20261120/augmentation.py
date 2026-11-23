"""Paired geometry and RGB photometric augmentation, before frozen-prior inference."""
import torch
import torch.nn.functional as F
AUGMENTATION_CONFIG=dict(horizontal_flip_probability=.5,gamma_probability=.5,gamma_range=[.8,1.2],scope='training_only; full384x672 paired RGB+GT; DVD original RGB; PiD bicubic4x RGB; loss after area downsample')

def augment_sample(data,rng,flip_probability=.5,gamma_probability=.5,gamma_range=(.8,1.2)):
    rgb0,depth0,valid0=data['rgb'],data['depth'],data['valid']
    h,w=map(int,data['info'].get('native_hw',rgb0.shape[-2:]))
    ph,pw=rgb0.shape[-2]-h,rgb0.shape[-1]-w
    assert ph>=0 and pw>=0
    rgb=rgb0[:,:h,:w];depth=depth0[:,:h,:w];valid=valid0[:,:h,:w]
    flipped=rng.random()<flip_probability
    applied_gamma=rng.random()<gamma_probability
    gamma=rng.uniform(*gamma_range) if applied_gamma else 1.
    k=data.get('K')
    if flipped:
        rgb=rgb.flip(-1);depth=depth.flip(-1);valid=valid.flip(-1)
        if k is not None:
            affine=torch.eye(3,dtype=k.dtype,device=k.device)
            affine[0,0]=-1;affine[0,2]=w-1
            k=affine@k
    if applied_gamma:rgb=rgb.clamp(0,1).pow(gamma)
    rgb=F.pad(rgb,(0,pw,0,ph),mode='replicate')
    depth=F.pad(depth,(0,pw,0,ph),mode='constant',value=0)
    valid=F.pad(valid,(0,pw,0,ph),mode='constant',value=False)
    info=dict(data['info'],augmentation=dict(horizontal_flip=flipped,gamma_applied=applied_gamma,gamma=gamma))
    return dict(data,rgb=rgb.contiguous(),depth=depth.contiguous(),valid=valid.contiguous(),K=k,info=info)
