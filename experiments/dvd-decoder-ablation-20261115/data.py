import json
import random
from pathlib import Path
import cv2
import numpy as np
import torch
from frozen_loaders import load_vkitti_clip, load_tartanair_clip, load_hypersim_image

P = Path(__file__).resolve().parent


class Loader:
    def __init__(self, device):
        self.device = device
        self.vkitti = [x for x in json.loads((P/'vkitti_videos.json').read_text()) if x['split']=='train']
        self.val = json.loads((P/'validation_manifest.json').read_text())
        self.tartan = json.loads((P/'tartanair_manifest.json').read_text())
        self.hypersim = json.loads((P/'hypersim_manifest.json').read_text())
        assert {x['scene'] for x in self.vkitti} == {'Scene01','Scene02','Scene06'}
        assert {x['scene'] for x in self.val} == {'Scene18'}
        assert self.tartan and self.hypersim
        cv2.setNumThreads(1)

    def sample(self, index):
        random.seed(42 + index * 1009)
        import frozen_loaders as f
        f.DEVICE = self.device
        domain = index % 3
        if domain == 0:
            result = load_vkitti_clip(random.choice(self.vkitti))
        elif domain == 1:
            result = load_tartanair_clip(random.choice(self.tartan), None, 384,672,1,self.device)
        else:
            result = load_hypersim_image(random.choice(self.hypersim),384,672,self.device)
        rgb, target, depth, valid, meta = result
        return rgb, target.permute(0,2,1,3,4).float(), torch.from_numpy(valid)[None].to(self.device), meta

    def validation(self):
        import frozen_loaders as f
        f.DEVICE = self.device
        for item in self.val:
            rgb,target,depth,valid,meta=load_vkitti_clip(item,start=int(item.get('start',0)))
            yield rgb,target.permute(0,2,1,3,4).float(),torch.from_numpy(valid)[None].to(self.device),depth,meta
