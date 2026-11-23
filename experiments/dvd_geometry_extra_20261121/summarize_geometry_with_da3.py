from pathlib import Path
import json,numpy as np
P=Path(__file__).resolve().parent;rows=[]
for arm in ['dvd11','dino2500','joint2500','da3_giant','da3_native504']:
 for name in ['NYUv2','KITTI','BlendedMVS_test50_screen200','iBims-1','GSO']:
  fs=sorted((P/arm/name).glob('*/metrics.json'));rs=[json.loads(f.read_text()) for f in fs];rs=[r for r in rs if 'aligned_symmetric_nn_median_depth_units' in r]
  if rs:
   rows.append(dict(arm=arm,dataset=name,diagnostic_samples=len(rs),sample_ids=[r['id'] for r in rs],aligned_symmetric_nn_median_depth_units=float(np.mean([r['aligned_symmetric_nn_median_depth_units'] for r in rs])),normal_angle_mean_deg=float(np.mean([r['normal_angle_mean_deg'] for r in rs])),protocol='GT inverse-affine diagnostic; normals from centered image XYZ differences; symmetric nearest-neighbor sampled4px; scene medianGT depth normalization; no claim of metric-scale inference'))
(P/'geometry_summary_with_da3.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(rows,indent=2))
