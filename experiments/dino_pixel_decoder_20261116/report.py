from pathlib import Path
import json,time,html,csv
P=Path(__file__).parent;E=P/'full_evaluation'
while True:
 try:
  summary=json.loads((E/'summary.json').read_text());rows=summary['rows']
  bases=list(csv.DictReader((P.parent/'full_benchmark_20261115/summary.csv').open()))
  comparisons=[];table=[]
  for r in rows:
   item=dict(r,new_steps=r['step']-2834)
   if r['status']=='complete':
    b=next(x for x in bases if x['arm']=='dvd11' and x['dataset']==r['dataset'])
    item['absrel_reduction_vs_dvd_percent']=(float(b['absrel'])-r['absrel'])/float(b['absrel'])*100
    start=next((x for x in rows if x['step']==2834 and x['dataset']==r['dataset'] and x['status']=='complete'),None)
    if start:item['absrel_reduction_vs_source_percent']=(start['absrel']-r['absrel'])/start['absrel']*100
   comparisons.append(item)
  fields=['dataset','step','new_steps','status','completed','absrel','delta1','rmse','absrel_reduction_vs_dvd_percent','absrel_reduction_vs_source_percent']
  page='<!doctype html><meta charset="utf-8"><h1>DVD + DINO + trainable Wan VAE decoder</h1><p>Continue three-data step2834. Pixel inverse-depth L1 + spatial/temporal gradient; no FM or latent loss. Full KITTI652 / DIODE771 / NYUv2654 every500 NEW steps. Per-image GT affine inverse-depth alignment; report only.</p><table border="1" cellpadding="6"><tr>'+''.join('<th>'+f+'</th>' for f in fields)+'</tr>'
  for r in comparisons:
   page+='<tr>'+''.join('<td>'+html.escape(f'{r[f]:.6f}' if isinstance(r.get(f),float) else str(r.get(f,'')))+'</td>' for f in fields)+'</tr>'
  (E/'report.html').write_text(page+'</table>')
  q=E/'comparisons.tmp';q.write_text(json.dumps(dict(updated_at=time.time(),rows=comparisons),indent=2));q.replace(E/'comparisons.json')
 except FileNotFoundError:pass
 except Exception as e:(E/'report_error.json').write_text(json.dumps(dict(error=str(e),time=time.time())))
 time.sleep(60)
