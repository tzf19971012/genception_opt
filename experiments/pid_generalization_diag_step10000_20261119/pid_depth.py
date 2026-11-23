"""Pretrained PiD adapted to depth or residual prediction; one shared backbone."""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from depth_core import ContinuityReadout, assemble_prediction

OFFICIAL = Path('/mnt/sfs_turbo/t00845730/PiD')
PRETRAINED = OFFICIAL/'checkpoints/PiD_v1pt5_res2kto4k_sr4x_official_qwenimage_undistilled/model_ema_bf16.pth'
NORMALIZED_TIMESTEP = 0.5
TIMESTEP_SCALE = 1000.0
NETWORK_TIMESTEP = NORMALIZED_TIMESTEP * TIMESTEP_SCALE

NETWORK = dict(in_channels=3,num_groups=24,hidden_size=1536,pixel_hidden_size=16,
 pixel_attn_hidden_size=1152,pixel_num_groups=16,patch_depth=14,pixel_depth=2,
 patch_size=8,txt_embed_dim=2304,txt_max_length=300,use_text_rope=True,
 text_rope_theta=10000.,repa_encoder_index=6,lq_inject_mode='controlnet',
 lq_in_channels=0,lq_latent_channels=16,lq_hidden_dim=1024,
 lq_latent_unpatchify_factor=1,lq_conv_padding_mode='replicate',lq_aux_rgb_head=False,
 lq_aux_rgb_head_latent_block_idx=-1,lq_gate_type='sigma_aware_per_token',
 lq_interval=2,zero_init_lq=True,train_lq_proj_only=False,sr_scale=1,
 pit_lq_inject=True,lq_num_res_blocks=4,rope_mode='ntk_aware',rope_ref_h=2048,rope_ref_w=2048)


def enable_gradient_checkpointing(net):
    # Wrap only blocks; preserve module state_dict keys and return structures.
    for block in list(net.patch_blocks)+list(net.pixel_blocks):
        native=block.forward
        def forward(*args,_native=native,**kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_native,*args,use_reentrant=False,**kwargs)
            return _native(*args,**kwargs)
        block.forward=forward


class PiDDepth(nn.Module):
    def __init__(self,net,mode='depth',cpm=True,negate_head=True):
        super().__init__()
        if mode not in ('depth','residual'):raise ValueError(mode)
        self.net=net;self.mode=mode
        # Apply exactly once to the pretrained velocity model, never on resume.
        if negate_head:
            with torch.no_grad():
                net.final_layer.linear.weight.neg_()
                if net.final_layer.linear.bias is not None:net.final_layer.linear.bias.neg_()
        if cpm:net.final_layer=ContinuityReadout(net.final_layer,net.patch_size,net.pixel_hidden_size)
        # Auxiliary RGB alignment branch is not used for depth supervision.
        for name,param in net.named_parameters():
            if 'aux_rgb' in name:param.requires_grad_(False)
    def forward(self,rgb,latent,text,text_mask,coarse=None):
        b,channels,h,w=rgb.shape
        if channels!=3 or h%self.net.patch_size or w%self.net.patch_size:raise ValueError('RGB must be B,3,H,W; H/W divisible by patch size')
        if latent.ndim!=4 or latent.shape[:2]!=(b,16) or latent.requires_grad:
            raise ValueError('expected detached predicted depth latent B,16,h,w')
        if latent.shape[-2:]!=(h//8,w//8):raise ValueError('same-resolution Wan latent must be H/8,W/8')
        if text is None or text.ndim!=3 or text.shape[0]!=b or text.shape[-1]!=2304:
            raise ValueError('cached Gemma2 text embedding [B,L,2304] required; no silent zero prompt')
        if text_mask is None or text_mask.shape!=text.shape[:2] or not text_mask.bool().any(-1).all():
            raise ValueError('valid text mask [B,L] required')
        # PiD upstream forwards the text mask into PiT spatial attention as well.
        # This experiment uses one fixed prompt: strip padding once and pass no
        # spatial mask. This prevents both inverted SDPA semantics and shape leaks.
        if not (text_mask.bool()==text_mask[0:1].bool()).all():
            raise ValueError('use a shared fixed prompt mask across the batch')
        keep=text_mask[0].bool()
        text=text[:,keep,:]
        if text.shape[1]>self.net.txt_max_length:raise ValueError('prompt exceeds model text length')
        if isinstance(self.net.final_layer,ContinuityReadout):
            if self.net._cp_group is not None:raise ValueError('CPM requires whole-grid execution; use data parallel')
            self.net.final_layer.grid=(b,h//self.net.patch_size,w//self.net.patch_size)
        raw=self.net(rgb*2-1,torch.full((b,),NETWORK_TIMESTEP,device=rgb.device,dtype=torch.float32),text,
                     mask=None,lq_latent=latent,degrade_sigma=torch.zeros(b,device=rgb.device))
        return assemble_prediction(raw,coarse,self.mode)


def build_pretrained(mode='depth',path=PRETRAINED,gradient_checkpointing=True):
    sys.path.insert(0,str(OFFICIAL))
    from pid._src.networks.pid_net import PidNet
    # Shape-check and load every pretrained tensor before adding new CPM weights.
    with torch.device('meta'):
        net=PidNet(**NETWORK)
    state=torch.load(str(path),map_location='cpu',weights_only=True,mmap=True)
    if not all(k.startswith('net.') for k in state):raise ValueError('unexpected checkpoint format')
    state={k.removeprefix('net.'):v for k,v in state.items()}
    state,audit=adapt_patch16_to8(state,net.state_dict())
    report=net.load_state_dict(state,strict=True,assign=True)
    del state
    # Clone mapped tensors: the two ablations must never mutate the shared file.
    net.to(dtype=torch.float32)
    model=PiDDepth(net,mode)
    model.patch_transfer_audit=audit
    if gradient_checkpointing:enable_gradient_checkpointing(net)
    model.pretrained_tensor_count=len(net.state_dict())-len(model.net.final_layer.mixers.state_dict())
    return model


def adapt_patch16_to8(source,target):
    """Area-average spatial weights; sum for input maps, mean for output maps.

    This is a documented initialization heuristic, not function equivalence.
    All shape-compatible tensors are reused; all other keys must be listed here.
    """
    import torch.nn.functional as F
    converted={};changes=[]
    if set(source)!=set(target):raise ValueError('pretrained key set differs')
    for key,v in source.items():
        shape=target[key].shape
        if v.shape==shape:converted[key]=v;continue
        old=list(v.shape)
        if key=='s_embedder.proj.weight':
            # PatchEmbedder input unfold: [RGB, y, x].
            z=v.float().reshape(v.shape[0]*3,1,16,16)
            z=F.avg_pool2d(z,2)*4
            z=z.reshape(shape)
        elif '.compress_to_attn.weight' in key and key.startswith('pixel_blocks.'):
            z=v.float().reshape(v.shape[0],16,16,16).permute(0,3,1,2)
            z=(F.avg_pool2d(z,2)*4).permute(0,2,3,1).reshape(shape)
        elif key.startswith('pixel_blocks.') and ('.expand_from_attn.' in key or '.adaLN_modulation.0.' in key):
            # Row order [y,x,pixel channel] or [y,x,6*pixel channel].
            channels=96 if '.adaLN_modulation.' in key else 16
            trailing=v.shape[1:];tail=1 if not trailing else trailing[0]
            z=v.float().reshape(16,16,channels,tail).permute(2,3,0,1).reshape(channels*tail,1,16,16)
            z=F.avg_pool2d(z,2).reshape(channels,tail,8,8).permute(2,3,0,1).reshape(shape)
        else:raise ValueError('unhandled patch-dependent tensor '+key+' '+str(old)+' -> '+str(list(shape)))
        converted[key]=z.to(v.dtype).contiguous()
        changes.append(dict(key=key,old_shape=old,new_shape=list(shape)))
    audit=dict(source_patch=16,target_patch=8,changed=changes,unchanged_count=len(source)-len(changes),
        method='2x2 area pooling; input projections sum, output/modulation maps average; strict load, no dropped tensors',
        cpm='new identity-initialized 3-stage CPM; pretrained has no CPM')
    return converted,audit
