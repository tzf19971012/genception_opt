import torch.nn.functional as F


def pad_rgb(rgb):
    h,w=rgb.shape[-2:]
    return F.pad(rgb,(0,(-w)%16,0,(-h)%16),mode='replicate')


def half_rgb(rgb,native_hw):
    h,w=map(int,native_hw)
    original=rgb[:,:,:h,:w]
    # Area filtering prevents aliasing; padding follows downsampling.
    return pad_rgb(F.interpolate(original,size=(max(1,h//2),max(1,w//2)),mode='area'))
