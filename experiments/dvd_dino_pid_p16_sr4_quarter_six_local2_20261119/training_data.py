from training_data_base import *
from training_data_base import load as original_load
import torch.nn.functional as F

def load(record,rng,height,width):
 data=original_load(record,rng,height,width)
 h,w=data['rgb'].shape[-2:];ph,pw=(-h)%64,(-w)%64
 data['rgb']=F.pad(data['rgb'],(0,pw,0,ph),mode='replicate')
 data['depth']=F.pad(data['depth'],(0,pw,0,ph),value=0)
 data['valid']=F.pad(data['valid'],(0,pw,0,ph),value=False)
 data['info']=dict(data['info'],native_hw=[h,w],unpadded_training_hw=[h,w])
 return data
