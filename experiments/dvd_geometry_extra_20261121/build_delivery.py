from pathlib import Path
import json,html,time,zipfile
P=Path(__file__).resolve().parent;arms=['dvd11','dino2500','joint2500'];names={'dvd11':'Original DVD1.1','dino2500':'DVD+DINO stage1 step2500','joint2500':'Decoder+DiT joint step2500'};datasets=['NYUv2','KITTI','BlendedMVS_test50_screen200','iBims-1','GSO'];rows=[]
for arm in arms:
 for ds in datasets:
  f=P/arm/ds/'summary.json'
  if f.exists():rows.append(json.loads(f.read_text()))
states={a:json.loads((P/a/'status.json').read_text()) for a in arms}
geo=json.loads((P/'geometry_summary.json').read_text());multi=json.loads((P/'multiview_geometry_summary.json').read_text())
report=dict(time=time.time(),states=states,rows=rows,geometry_diagnostics=geo,multiview_diagnostics=multi,notes=['All three model inputs RGB only fixed384x672. Intrinsics only used after depth prediction.','Inverse affine GT alignment is diagnostic; metric-scale recovery is not established.','iBims100/GSO1030 are full processed splits. BlendedMVS200 is a fixed4views x50held-out-scenes screen, not full13186views. NYUv2/KITTI4each are geometry examples, not new fullbenchmark results.','Own DINO base training VKITTI,TartanAir,Hypersim,RE10K; joint6domain VKITTI,TartanAir,Hypersim,Spring,MVS-Synth,UnrealStereo4K. Upstream DVD pretraining overlap uncertified.','All3 new model arms use the same unmerged LoRA inference and bf16 autocast decoder path. Historical merged frozen-baseline numerical output differs slightly; compare within this new3arm protocol.',
'Single-image normal errors include valid centered-neighbor pixels. Symmetric NN distances use4pixel sampling and scene medianGT depth normalization. Multi-view calibration uses one GT inverse-affine fit shared across4views, followed by knownC2W fusion.','Multi-view metrics only reported after GT cross-view reprojection check passes; lack of overlapping points is not evidence of a bad camera.'])
(P/'report.json').write_text(json.dumps(report,indent=2))
s='''<!doctype html><html><meta charset="utf-8"><title>DVD depth and point clouds</title><style>body{font:16px system-ui;max-width:1400px;margin:35px auto;padding:0 20px;background:#fafafa;color:#17212d}table{border-collapse:collapse;width:100%;background:white;margin:20px 0}th,td{padding:10px;border:1px solid #ddd;text-align:left}img{max-width:100%;background:white}details{margin:20px 0}h2{margin-top:35px}code{word-break:break-all}a{color:#0759bd}.note{padding:15px;background:#eaf1ff}</style><h1>DVD depth and point-cloud comparison</h1><p>2026-11-21 · originalDVD1.1 / stage1DVD+DINO2500 / decoder+DiTjoint2500</p><div class="note">RGB-only at384x672. GT-assisted inverse-affine alignment is a diagnostic, not proof of metric-scale reconstruction. BlendedMVS is a200-view screen; iBims andGSO are full processed splits.</div><h2>Additional datasets</h2><table><tr><th>Dataset</th><th>Model</th><th>Samples</th><th>Full</th><th>AbsRel ↓</th><th>δ1 ↑</th><th>RMSE ↓</th></tr>'''
for ds in datasets[2:]:
 for arm in arms:
  for r in rows:
   if r['dataset']==ds and r['arm']==arm:s+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [ds,names[arm],r['count'],r['full'],*[round(r['metrics'][k],6) for k in ['absrel','delta1','rmse']]])+'</tr>'
s+='</table><h2>Colored point clouds</h2><p><a href="nyu00000_pointcloud_comparison.zip">Download one fixed scene: all3 models, raw/GT-alignedPLY, GT, deptharrays and previews</a></p>'
for arm in arms:
 f=P/arm/'NYUv2/00000/pointcloud_3d.png';s+='<h3>'+names[arm]+'</h3><img src="'+str(f.relative_to(P))+'">'
s+='<h2>Depth and side-view comparisons</h2>'
for f in sorted((P/'comparisons').glob('*/*.jpg')):s+='<details><summary>'+html.escape(str(f.relative_to(P)))+'</summary><img loading="lazy" src="'+str(f.relative_to(P))+'"></details>'
s+='<h2>Shared calibration across4 views</h2><p>Known cameras; a single inverse-affine calibration shared across4frames. GT is used for this calibration. Two scenes passed the GT reprojection check; another lacked overlap and is excluded from quantitative geometry conclusions.</p><table><tr><th>Model</th><th>Scene</th><th>GT reprojection relative median</th><th>Normalized symmetricNN ↓</th></tr>'
for r in multi:
 if r['camera_audit']['camera_check_pass']:s+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [names[r['arm']],r['scene'],round(r['camera_audit']['gt_reprojection_median_relative_error'],6),round(r['shared_calibrated_symmetric_nn_median_depth_units'],6)])+'</tr>'
s+='</table>'
for f in sorted((P/'multiview_diagnostics').glob('*/*/fusion.png')):s+='<details><summary>'+html.escape(str(f.relative_to(P)))+'</summary><img loading="lazy" src="'+str(f.relative_to(P))+'"></details>'
s+='<h2>Protocol and provenance</h2><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in report['notes'])+'</ul><p><a href="report.json">All resultsJSON</a> · <a href="extra_data_audit.json">Extra data file/hash audit</a> · <a href="geometry_summary.json">Single-image geometry diagnostics</a> · <a href="multiview_geometry_summary.json">Multi-view camera checks</a></p></html>'
(P/'report.html').write_text(s)
with zipfile.ZipFile(P/'dvd_geometry_results_20261121.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in ['report.html','report.json','extra_data_audit.json','geometry_summary.json','multiview_geometry_summary.json','nyu00000_pointcloud_comparison.zip','acceptance.json','historical_path_comparison.json']:
  f=P/name
  if f.exists():z.write(f,name)
 for pattern in ['comparisons/*/*.jpg','*/NYUv2/00000/pointcloud_3d.png','multiview_diagnostics/*/*/fusion.png']:
  for f in P.glob(pattern):z.write(f,str(f.relative_to(P)))
 for arm in arms:
  for ds in datasets[2:]:
   for name in ['summary.json','results.json','manifest.json']:
    f=P/arm/ds/name
    if f.exists():z.write(f,str(f.relative_to(P)))
print('REPORT_READY',P/'report.html')
