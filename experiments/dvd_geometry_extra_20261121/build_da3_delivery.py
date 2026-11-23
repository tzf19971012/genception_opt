from pathlib import Path
import json,time,html,zipfile,hashlib,numpy as np
from PIL import Image
P=Path(__file__).resolve().parent;arms=['dvd11','dino2500','joint2500','da3_giant','da3_native504'];names={'dvd11':'Original DVD1.1','dino2500':'DVD+DINO2500','joint2500':'Joint decoder+DiT2500','da3_giant':'DA3-Giant common384x672','da3_native504':'DA3-Giant nativeAR504'};datasets=[('BlendedMVS_test50_screen200',200),('iBims-1',100),('GSO',1030)];rows=[];checks=[]
for ds,count in datasets:
 hashes=[];ids=[]
 for arm in arms:
  root=P/arm/ds;m=json.loads((root/'manifest.json').read_text());rs=json.loads((root/'results.json').read_text());summary=json.loads((root/'summary.json').read_text());assert len(rs)==count==summary['count']
  assert [r['index'] for r in rs]==list(range(count));assert [r['id'] for r in rs]==[r['id'] for r in m['records']]
  for k in ['absrel','delta1','rmse']:
   x=np.array([r[k] for r in rs]);assert np.isfinite(x).all() and (x>=0).all();assert abs(x.mean()-summary['metrics'][k])<1e-10
  hashes.append(m['sha256']);ids.append([r['id'] for r in rs]);rows.append(summary)
 assert len(set(hashes))==1 and all(x==ids[0] for x in ids)
 checks.append(dict(dataset=ds,count_per_model=count,sample_ids_identical=True,manifest_sha256=hashes[0],finite_metrics=True,means_recomputed=True))
probe=json.loads((P/'da3_giant/gso_preprocess_probe/summary.json').read_text())
geo=json.loads((P/'geometry_summary_with_da3.json').read_text());multi=json.loads((P/'multiview_geometry_summary_da3.json').read_text())
accept=dict(passed=True,checks=checks,da3_new_predictions=2660,comparison_predictions=6650,da3_camera_input=False,da3_confidence_filter=False)
(P/'acceptance_with_da3.json').write_text(json.dumps(accept,indent=2))
report=dict(time=time.time(),rows=rows,acceptance=accept,gso_preprocess_probe=probe,point_geometry_diagnostics=geo,da3_multiview_diagnostics=multi,notes=['Original common4-arm protocol uses single RGB resized384x672. DA3-native504 is a separate preprocessing baseline using original RGB and official aspect-preserving process_res504; identical sample IDs,GTmask and alignment. DA3 additionally roundsuint8 and pads8bottompixels to392x672 for14-pixel patches, then crops back before nativeGT resizing. No GT cameras are input to DA3.','The same frozen manifests, GTvalid masks and per-image inverse-affine alignment are used. No DA3 confidence threshold is applied. Extra logPNG GT validity0.001..1000; predictions clipped1e-6..1000. BlendedMVS predictions use maxvalidGT per-image clip, identically across models.','iBims100/GSO1030 full processed splits. BlendedMVS200 fixed4views x50testscenes screen, not full13186views.','GSO preprocessing probe uses a separately fixed100-image uniform subset. Native_AR504/672 and common384x672 differ in aspect ratio, processing resolution and interpolation. These variants diagnose preprocessing sensitivity, not an isolated causal ablation.','Single-image normal angles use abs dot, ignoring orientation. Nearest-neighbor distances are normalized by scene medianGT depth; custom diagnostics, not official benchmark geometry scores.','Multiview fusion uses independently predicted single images and knownGT cameras after prediction. One GT inverse-affine calibration is shared across4views; original clip/mask rules retained. GT-aligned clouds do not establish metric-scale inference.','DA3 model checkpoint localDA3-GIANT; upstream pretraining overlap for DA3 andDVD is uncertified. These are controlled comparisons, not claims of reproducing either paper protocol.'])
(P/'report_with_da3.json').write_text(json.dumps(report,indent=2))
for ds,_ in datasets:
 for sample in (P/'da3_giant'/ds).iterdir():
  if not sample.is_dir() or not (sample/'comparison.png').exists():continue
  fs=[P/arm/ds/sample.name/'comparison.png' for arm in arms];assert all(f.exists() for f in fs)
  imgs=[Image.open(f).convert('RGB') for f in fs];canvas=Image.new('RGB',(max(i.width for i in imgs),sum(i.height for i in imgs)),(255,255,255));y=0
  for im in imgs:canvas.paste(im,(0,y));y+=im.height
  out=P/'comparisons_with_da3'/ds/(sample.name+'.jpg');out.parent.mkdir(parents=True,exist_ok=True);canvas.save(out,quality=92)
s='''<!doctype html><html><meta charset="utf-8"><title>DVD and DA3-Giant comparison</title><style>body{font:16px system-ui;max-width:1400px;margin:30px auto;padding:0 20px;color:#17212d;background:#fafafa}table{border-collapse:collapse;width:100%;background:white;margin:20px 0}td,th{border:1px solid #ddd;padding:10px}img{max-width:100%}details{margin:20px 0}a{color:#0759bd}</style><h1>DVD / DA3-Giant depth and point-cloud comparison</h1><p>2026-11-21. RGB-only single-image inference; matched frozen sample sets.</p><h2>Matched sample comparison; preprocessing explicitly labelled in model names</h2><table><tr><th>Dataset</th><th>Model</th><th>Count</th><th>Full</th><th>AbsRel ↓</th><th>δ1 ↑</th><th>RMSE ↓</th></tr>'''
for ds,count in datasets:
 for arm in arms:
  r=next(r for r in rows if r['dataset']==ds and r['arm']==arm);s+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [ds,names[arm],count,r['full'],*[round(r['metrics'][k],6) for k in ['absrel','delta1','rmse']]])+'</tr>'
s+='</table><h2>GSO preprocessing sensitivity: fixed100-image subset</h2><p>This table is not the full1030-image result. The same100sample IDs are used for all variants; seeJSON for selection. Native_AR variants retain the original aspect ratio. Different aspect ratio, pixel count and interpolation may affect rank.</p><table><tr><th>Variant</th><th>AbsRel ↓</th><th>δ1 ↑</th><th>RMSE ↓</th></tr>'
for v,m in probe['variants'].items():s+='<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in [v,*[round(m[k],6) for k in ['absrel','delta1','rmse']]])+'</tr>'
s+='</table><h2>Colored point clouds: same iBims example</h2>'
for arm in arms:
 f=P/arm/'iBims-1/00000/pointcloud_3d.png';assert f.exists();s+='<h3>'+names[arm]+'</h3><img src="'+str(f.relative_to(P))+'">'
s+='<h2>Matched visual examples</h2>'
for f in sorted((P/'comparisons_with_da3').glob('*/*.jpg')):s+='<details><summary>'+html.escape(str(f.relative_to(P)))+'</summary><img loading="lazy" src="'+str(f.relative_to(P))+'"></details>'
s+='<h2>DA3 shared-calibration multiview diagnostics</h2><p>GT-assisted diagnostic only. Quantitative distances are reported only for scenes with verifiedGT view overlap.</p>'
for f in sorted((P/'multiview_diagnostics/da3_giant').glob('*/fusion.png')):s+='<details><summary>'+html.escape(str(f.relative_to(P)))+'</summary><img src="'+str(f.relative_to(P))+'"></details>'
s+='<h2>Protocol notes</h2><ul>'+''.join('<li>'+html.escape(n)+'</li>' for n in report['notes'])+'</ul><p><a href="report_with_da3.json">All resultsJSON</a> · <a href="acceptance_with_da3.json">Validation</a></p></html>'
(P/'report_with_da3.html').write_text(s)
with zipfile.ZipFile(P/'dvd_da3_comparison_20261121.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in ['report_with_da3.html','report_with_da3.json','acceptance_with_da3.json','evaluate_da3.py','evaluate_da3_native504.py','da3_campaign.py','da3_campaign_native504.py','gso_preprocess_probe.py','geometry_summary_with_da3.json','multiview_geometry_summary_da3.json','extra_data_audit.json','joint_training_step3000.json']:z.write(P/f,f)
 for arm in arms:
  for ds,count in datasets:
   for name in ['manifest.json','results.json','summary.json']:
    f=P/arm/ds/name;z.write(f,str(f.relative_to(P)))
  f=P/arm/'iBims-1/00000/pointcloud_3d.png';z.write(f,str(f.relative_to(P)))
 for f in (P/'da3_giant/gso_preprocess_probe').glob('*.json'):z.write(f,str(f.relative_to(P)))
 z.write(P/'da3_giant/protocol.json','da3_giant/protocol.json')
 z.write(P/'da3_native504/protocol.json','da3_native504/protocol.json')
 if (P/'multiview_geometry_summary_da3_native504.json').exists():z.write(P/'multiview_geometry_summary_da3_native504.json','multiview_geometry_summary_da3_native504.json')
 for pattern in ['comparisons_with_da3/*/*.jpg','da3_giant/*/*/*.ply','da3_native504/*/*/*.ply','multiview_diagnostics/da3_giant/*/*','multiview_diagnostics/da3_native504/*/*']:
  for f in P.glob(pattern):
   if f.is_file():z.write(f,str(f.relative_to(P)))
print('DA3_DELIVERY_COMPLETE',json.dumps(accept))
