"""Reuse audited four-data manifests; camera-calibrated single-image supervision."""
import csv,json
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
BASE=Path('/mnt/sfs_turbo/DVD/experiments/dino_fourdata_cloud8_20261114')

@lru_cache(None)
def manifest(path):return json.loads(Path(path).read_text())
@lru_cache(None)
def hypersim_cameras():
    cameras={}
    with (HERE/'hypersim_camera_parameters.csv').open() as f:
        for row in csv.DictReader(f):
            h,w=float(row['settings_output_img_height']),float(row['settings_output_img_width'])
            m=np.array([[float(row[f'M_cam_from_uv_{i}{j}']) for j in range(3)] for i in range(3)])
            # Hypersim rays use OpenGL coordinates and pixel-centre NDC.
            ndc=np.array([[2/w,0,1/w-1],[0,-2/h,1-1/h],[0,0,1]])
            ray_from_pixel=np.diag([1,-1,-1])@m@ndc
            k=np.linalg.inv(ray_from_pixel);k/=k[2,2]
            cameras[row['scene_name']]=(k,(int(h),int(w)))
    return cameras


def transform(rgb,depth,valid,k,height,width):
    h,w=rgb.shape[:2]
    if depth.shape!=(h,w) or valid.shape!=(h,w):raise ValueError('unaligned raw supervision')
    scale=max(height/h,width/w);rh,rw=round(h*scale),round(w*scale)
    top,left=(rh-height)//2,(rw-width)//2
    rgb=cv2.resize(rgb,(rw,rh))[top:top+height,left:left+width]
    depth=cv2.resize(depth.astype(np.float32),(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+height,left:left+width]
    valid=cv2.resize(valid.astype(np.uint8),(rw,rh),interpolation=cv2.INTER_NEAREST)[top:top+height,left:left+width].astype(bool)
    sx,sy=rw/w,rh/h
    affine=np.array([[sx,0,(sx-1)*.5-left],[0,sy,(sy-1)*.5-top],[0,0,1]])
    k=affine@k
    if valid.sum()<3:raise ValueError('empty calibrated crop')
    return dict(rgb=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255,
                depth=torch.from_numpy(np.where(valid,depth,0).copy())[None],
                valid=torch.from_numpy(valid.copy())[None],K=torch.from_numpy(k.astype(np.float32)))


def load(record,rng,height,width):
    if record.get('kind')=='audited_sixdata_cache':
        with np.load(record['cache'],allow_pickle=False) as data:
            rgb=data['rgb'];depth=data['depth'].astype(np.float32);valid=data['valid'].astype(bool)
        if rgb.shape!=(height,width,3) or depth.shape!=(height,width) or valid.shape!=depth.shape:
            raise ValueError('audited cache resolution mismatch: '+record['id'])
        if rgb.dtype!=np.uint8:raise ValueError('expected cached uint8 RGB')
        valid &= np.isfinite(depth)&(depth>0)
        if valid.sum()<3:raise ValueError('empty audited cache: '+record['id'])
        return dict(rgb=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255,
            depth=torch.from_numpy(np.where(valid,depth,0).copy())[None],valid=torch.from_numpy(valid.copy())[None],
            K=None,info=dict(id=record['id'],domain=record['domain'],scene=record['scene'],source='audited384x672_cache'))
    item=manifest(record['source_manifest'])[record['source_index']]
    domain=record['domain'];info=dict(id=record['id'],domain=domain)
    if domain=='hypersim':
        bgr=cv2.imread(item['rgb']);raw=cv2.imread(item['depth'],cv2.IMREAD_UNCHANGED)
        if bgr is None or raw is None:raise OSError(item['id'])
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);depth=raw.astype(np.float32)/1000
        valid=(raw>0)&np.isfinite(depth)&(depth>.001)&(depth<80)
        k,shape=hypersim_cameras()[item['scene']]
        if rgb.shape[:2]!=shape:raise ValueError('Hypersim calibration grid mismatch')
    elif domain=='tartanair':
        index=rng.randrange(len(item['frame_ids']));fid=item['frame_ids'][index];side=item['side']
        bgr=cv2.imread(str(Path(item['rgb_dir'])/(fid+'_'+side+'.png')))
        if bgr is None:raise OSError(item['id'])
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        depth=np.load(Path(item['depth_dir'])/(fid+'_'+side+'_depth.npy'))
        if rgb.shape[:2]!=(480,640):raise ValueError('TartanAir V1 camera grid mismatch')
        k=np.array([[320.,0,320.],[0,320.,240.],[0,0,1.]])
        valid=np.isfinite(depth)&(depth>.001)&(depth<80);info['frame']=fid
    elif domain=='re10k':
        view=rng.choice(item['views']);bgr=cv2.imread(view['rgb'])
        if bgr is None:raise OSError(item['id'])
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        with np.load(view['depth']) as f:depth=f['depth'];k=f['intrinsics']
        valid=np.isfinite(depth)&(depth>.001);info['frame']=view['view_id']
    elif domain=='vkitti':
        depth_array=np.load(item['depth'],mmap_mode='r');mask_array=np.load(item['mask'],mmap_mode='r')
        index=rng.randrange(len(depth_array));cap=cv2.VideoCapture(item['video']);cap.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok,bgr=cap.read();cap.release()
        if not ok:raise OSError(item['id'])
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2]
        # OpenCV/FFmpeg yuv420 encoding drops the last row of odd-height375
        # source frames. The existing DVD loader already takes GT[:374,:1242].
        # This is a bottom crop, not a resize; original K stays unchanged.
        if (h,w) not in ((375,1242),(374,1242)) or depth_array.shape[-2:]!=(375,1242):
            raise ValueError('unexpected VKITTI processed geometry; calibration needs conversion')
        info['codec_bottom_crop_rows']=375-h
        depth=np.array(depth_array[index,:h,:w],copy=True);valid=np.array(mask_array[index,:h,:w],copy=True).astype(bool)
        valid &=np.isfinite(depth)&(depth>.001)
        # Official textgt calibration, never an assumed canonical camera.
        calibration=manifest(str(HERE/'vkitti_intrinsics.json'))
        variation=item['id'].split('_Camera_')[0].removeprefix(item['scene']+'_')
        key=item['scene']+'/'+variation+'/intrinsic.txt'
        matches=[v for n,v in calibration.items() if n.endswith(key)]
        if len(matches)!=1:raise ValueError('missing exact VKITTI variation calibration: '+key)
        fx,fy,cx,cy=matches[0];k=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
        info['frame']=index
    else:raise ValueError(domain)
    batch=transform(rgb,depth,valid,k,height,width);batch['info']=info;return batch


def prepare_manifest(output):
    files=dict(vkitti='vkitti_videos.json',tartanair='tartanair_manifest.json',hypersim='hypersim_manifest.json',re10k='re10k_manifest.json')
    records=[]
    for domain,name in files.items():
        source=BASE/name
        for i,item in enumerate(manifest(str(source))):
            if domain=='vkitti' and item['split']!='train':continue
            if domain=='hypersim' and item['split']!='train':raise ValueError('unexpected Hypersim split')
            records.append(dict(id=domain+'/'+item.get('scene','')+'/'+item['id'],domain=domain,kind='audited_fourdata',source_manifest=str(source),source_index=i))
    if len({r['id'] for r in records})!=len(records):raise ValueError('duplicate training sample IDs')
    Path(output).write_text(''.join(json.dumps(r)+'\n' for r in records))
    return records
