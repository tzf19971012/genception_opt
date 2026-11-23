from pathlib import Path
from collections import defaultdict,Counter
import json,random,hashlib,sys
import numpy as np
import torch
P=Path('/mnt/sfs_turbo/DVD/experiments/pid_generalization_diag_step10000_20261119');sys.path.insert(0,str(P))
from training_data import manifest,hypersim_cameras
records=[json.loads(l) for l in (P/'training_manifest.jsonl').read_text().splitlines()];groups=defaultdict(list)
for r in records:groups[r['domain']].append(r)
domains=sorted(groups);saved=torch.load(P/'fixed_step10000.pt',map_location='cpu',weights_only=False,mmap=True)
assert saved['optimizer_step']==10000
cfg=saved['config'];assert cfg['seed']==42 and cfg['world_size']==8 and cfg['accumulation']==2 and cfg['microbatch']==1
assert cfg['height']==cfg['width']==0 and 'augmentation' not in cfg
assert cfg['manifest_sha256']==hashlib.sha256((P/'training_manifest.jsonl').read_bytes()).hexdigest()
counts={r['id']:len(np.load(manifest(r['source_manifest'])[r['source_index']]['depth'],mmap_mode='r')) for r in groups['vkitti']}
seen=defaultdict(dict);tartan_seen=defaultdict(set)
for rank in range(8):
 rng=random.Random(43+rank*10007)
 for step in range(10000):
  for micro in range(2):
   domain=domains[(step+micro*8+rank)%3];r=rng.choice(groups[domain]);item=manifest(r['source_manifest'])[r['source_index']]
   if domain=='vkitti':frame=rng.randrange(counts[r['id']])
   elif domain=='tartanair':
    frame=rng.randrange(len(item['frame_ids']));fid=int(item['frame_ids'][frame]);tartan_seen[(item['scene'],item['difficulty'],item['trajectory'])].add(fid)
   else:frame=None
   key=(r['id'],frame);seen[domain][key]=dict(record=r,frame_index=frame)
 assert rng.getstate()==saved['rng'][rank]['samples'],('RNG replay mismatch',rank)
print('ALL8RANK_SAMPLE_RNG_REPLAY_EXACT',flush=True)
rng=random.Random(20261119);chosen=[]
def spread(items,scene_fn,n):
 by=defaultdict(list)
 for x in items:by[scene_fn(x)].append(x)
 keys=sorted(by);rng.shuffle(keys)
 for x in by.values():rng.shuffle(x)
 out=[]
 while len(out)<n:
  added=False
  for k in keys:
   if by[k]:out.append(by[k].pop());added=True
   if len(out)==n:break
  if not added:break
 assert len(out)==n
 return out
for domain in domains:
 train=spread(list(seen[domain].values()),lambda x:manifest(x['record']['source_manifest'])[x['record']['source_index']]['scene'],64)
 for x in train:chosen.append(dict(group='train_sampled_'+domain,cohort='actually_sampled_by_PiD',**x))
base=Path('/mnt/sfs_turbo/DVD/experiments/dino_fourdata_cloud8_20261114');src=base/'vkitti_videos.json';items=manifest(str(src));val=[]
train_scenes={manifest(r['source_manifest'])[r['source_index']]['scene'] for r in groups['vkitti']}
for i,item in enumerate(items):
 if item.get('split')!='val':continue
 assert item['scene'] not in train_scenes
 n=len(np.load(item['depth'],mmap_mode='r'));r=dict(id='vkitti/'+item['scene']+'/'+item['id'],domain='vkitti',source_manifest=str(src),source_index=i)
 for idx in sorted({n//4,3*n//4}):val.append(dict(record=r,frame_index=idx))
assert len(val)>=64
for x in spread(val,lambda x:manifest(x['record']['source_manifest'])[x['record']['source_index']]['scene'],64):chosen.append(dict(group='heldout_scene_vkitti',cohort='PiD_scene_disjoint_official_val',**x))
train_scenes={manifest(r['source_manifest'])[r['source_index']]['scene'] for r in groups['hypersim']}
root=Path('/mnt/sfs_turbo/t00845730/data/Hypersim-Processed/val');hy=[]
for scene in sorted(root.iterdir()):
 if not scene.is_dir():continue
 assert scene.name not in train_scenes
 for f in sorted(scene.glob('rgb_*.png')):
  depth=f.with_name(f.name.replace('rgb_','depth_plane_',1))
  if depth.exists():hy.append(dict(id=f.stem,scene=scene.name,rgb=str(f),depth=str(depth),domain='hypersim',split='val'))
source=P/'hypersim_val_manifest.json';source.write_text(json.dumps(hy))
val=[]
for i,item in enumerate(hy):
 assert item['scene'] in hypersim_cameras(),item['scene']
 val.append(dict(record=dict(id='hypersim/'+item['scene']+'/'+item['id'],domain='hypersim',source_manifest=str(source),source_index=i),frame_index=None))
for x in spread(val,lambda x:hy[x['record']['source_index']]['scene'],64):chosen.append(dict(group='heldout_scene_hypersim',cohort='PiD_scene_disjoint_official_val',**x))
# TartanAir has no scene-disjoint holdout in the current audited training inventory.
# Select frames never drawn by any rank, with a +/-10-frame exclusion across both cameras.
candidates=list(groups['tartanair']);rng.shuffle(candidates);val=[];used_trajectories=set()
for r in candidates:
 item=manifest(r['source_manifest'])[r['source_index']];trajectory=(item['scene'],item['difficulty'],item['trajectory'])
 if trajectory in used_trajectories:continue
 ids=list(range(len(item['frame_ids'])));rng.shuffle(ids)
 for idx in ids:
  fid=int(item['frame_ids'][idx])
  if all(fid+off not in tartan_seen[trajectory] for off in range(-10,11)):
   val.append(dict(record=r,frame_index=idx));used_trajectories.add(trajectory);break
for x in spread(val,lambda x:manifest(x['record']['source_manifest'])[x['record']['source_index']]['scene'],64):chosen.append(dict(group='unseen_frame_tartanair',cohort='PiD_unsampled_frame_same_training_scenes_exclude_10neighbors_both_cameras',**x))
registry=Path('/mnt/sfs_turbo/t00845730/data/dvd_eval_full_20261115/registry.json');specs=json.loads(registry.read_text())
for domain in ['KITTI','NYUv2','DIODE']:
 spec=specs[domain];root=Path(spec['root']);index=root/'.index.txt';ids=index.read_text().splitlines();assert len(ids)==spec['count'];assert hashlib.sha256(index.read_bytes()).hexdigest()==spec['index_sha256']
 for key in ids:chosen.append(dict(group='test_'+domain,cohort='full_real_test',benchmark=domain,key=key,root=str(root),maximum=spec['max_depth']))
for i,x in enumerate(chosen):x['diagnostic_index']=i
selection=P/'selection.json';selection.write_text(json.dumps(chosen,indent=2))
audit=dict(fixed_step=10000,sample_rng_replay_matches_all8_ranks=True,training_manifest_sha256=cfg['manifest_sha256'],seed=20261119,selection_sha256=hashlib.sha256(selection.read_bytes()).hexdigest(),groups=dict(Counter(x['group'] for x in chosen)),actual_sampled_unique={k:len(v) for k,v in seen.items()},tartanair_holdout_limitation='same scenes and trajectories as training; individual frames and 10 temporal neighbors absent from all PiD draws up to step10000; first-stage pretrained exposure not ruled out',holdout_scope='relative to PiD adaptation only; source generative/pretrained DVD training exposure is not asserted',test_registry_sha256=hashlib.sha256(registry.read_bytes()).hexdigest(),sampling_rule='scene-balanced round-robin, fixed seed; no metric-based selection')
(P/'selection_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit),flush=True)
