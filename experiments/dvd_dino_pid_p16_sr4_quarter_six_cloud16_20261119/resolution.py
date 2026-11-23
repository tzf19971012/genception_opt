import torch.nn.functional as F

def pad_rgb(rgb):
 h,w=rgb.shape[-2:]
 return F.pad(rgb,(0,(-w)%64,0,(-h)%64),mode='replicate')

def pad_rgb16(rgb):
 h,w=rgb.shape[-2:]
 return F.pad(rgb,(0,(-w)%16,0,(-h)%16),mode='replicate')

def quarter_rgb(rgb):
 h,w=rgb.shape[-2:]
 assert h%64==w%64==0
 return F.interpolate(rgb,size=(h//4,w//4),mode='area')
