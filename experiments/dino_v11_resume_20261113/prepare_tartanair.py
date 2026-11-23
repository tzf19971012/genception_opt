from pathlib import Path
import json,numpy as np,cv2,time
P=Path(__file__).parent;root=Path("/mnt/sfs_turbo/t00845730/data/tartanair");rows=[];bad=[]
for env in sorted(root.iterdir()):
 if not env.is_dir() or env.name.startswith("."):continue
 for difficulty in ["Easy","Hard"]:
  base=env/difficulty
  if not base.is_dir():continue
  for trajectory in sorted(base.glob("P*")):
   for side in ["left","right"]:
    rgbdir=trajectory/("image_"+side);ddir=trajectory/("depth_"+side)
    if not rgbdir.exists() or not ddir.exists():bad.append(str(trajectory)+"/"+side);continue
    rgbs=sorted(rgbdir.glob("*.png"));depths={x.name for x in ddir.glob("*.npy")}
    ids=[f.name.split("_")[0] for f in rgbs]
    assert all(i+"_"+side+"_depth.npy" in depths for i in ids),str(trajectory)
    if len(ids)<9:continue
    # Test endpoints, midpoint and all future windows use matched same-index image/depth.
    for i in sorted({0,len(ids)//2,len(ids)-1}):
     rgb=cv2.imread(str(rgbs[i]));d=np.load(ddir/(ids[i]+"_"+side+"_depth.npy"),mmap_mode="r");assert rgb is not None and rgb.shape[:2]==d.shape and d.dtype==np.float32
     assert np.any(np.isfinite(d)&(d>0)&(d<80))
    rows.append(dict(id="tartan_"+env.name+"_"+difficulty+"_"+trajectory.name+"_"+side,domain="tartanair",scene=env.name,difficulty=difficulty,trajectory=trajectory.name,side=side,rgb_dir=str(rgbdir),depth_dir=str(ddir),frame_ids=ids,frames=len(ids),split="train"))
assert len(rows)>0 and not bad,bad
(P/"tartanair_manifest.json").write_text(json.dumps(rows));(P/"tartanair_acceptance.json").write_text(json.dumps(dict(trajectories_sides=len(rows),unique_environments=len({r["scene"] for r in rows}),frames=sum(r["frames"] for r in rows),matching_rgb_depth_checked=True,sampled_arrays_checked=True,missing_pairs=bad),indent=2));print((P/"tartanair_acceptance.json").read_text())
