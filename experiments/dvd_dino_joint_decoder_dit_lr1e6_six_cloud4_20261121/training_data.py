from training_data_base import *
from training_data_base import load as original_load
def load(record,rng,height,width):
 data=original_load(record,rng,height,width)
 h,w=data['rgb'].shape[-2:];assert (h,w)==(384,672)
 data['info']=dict(data['info'],native_hw=[h,w],unpadded_training_hw=[h,w])
 return data
