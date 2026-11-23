from pathlib import Path
import json,csv,time,html
R=Path(__file__).parent;E=R/'evaluation'
while True:
 try:
  refs=list(csv.DictReader((R.parent/'full_benchmark_20261115/summary.csv').open()));rows=[];paired=[]
  for dataset in ['KITTI','NYUv2','DIODE']:
   for arm,label in [('da3','DA3-GIANT'),('dvd11','DVD1.1')]:
    r=next(x for x in refs if x['dataset']==dataset and x['arm']==arm);rows.append(dict(dataset=dataset,model=label,step=0,status='complete',**{k:float(r[k]) for k in ['absrel','delta1','rmse']}))
   for arm,label in [('baseline','Wan I2V14B + LoRA'),('dino','Wan I2V14B + LoRA + DINO')]:
    out=E/arm/'step500'/dataset;s=out/'status.json';v=json.loads(s.read_text()) if s.exists() else {};r=dict(dataset=dataset,model=label,arm=arm,step=500,status=v.get('status','queued'))
    if v.get('status')=='complete' and v.get('full') is True:
     count={'KITTI':652,'NYUv2':654,'DIODE':771}[dataset];assert v['samples']==count
     r.update({k:json.loads((out/'summary.json').read_text())['all'][k] for k in ['absrel','delta1','rmse']})
    elif v.get('status')=='complete':r['status']='incomplete_evaluation'
    r['completed']=v.get('completed',v.get('samples',0));rows.append(r)
   a=next(x for x in rows if x['dataset']==dataset and x.get('arm')=='baseline');b=next(x for x in rows if x['dataset']==dataset and x.get('arm')=='dino')
   if all('absrel' in x for x in [a,b]):paired.append(dict(dataset=dataset,absrel_reduction_percent=(a['absrel']-b['absrel'])/a['absrel']*100,delta1_difference=b['delta1']-a['delta1'],rmse_reduction_percent=(a['rmse']-b['rmse'])/a['rmse']*100))
  complete=all(r['status']=='complete' for r in rows);d=dict(updated_at=time.time(),complete=complete,rows=rows,dino_vs_matched_baseline=paired)
  f=E/'step500_comparison.json';q=f.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(f)
  fields=['dataset','model','step','status','completed','absrel','delta1','rmse']
  with (E/'step500_comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
  md=['# 14B深度估计：500步全量对比','','状态：'+('全部完成' if complete else '评估队列运行中，未完成指标留空'),'','KITTI652、NYUv2654、DIODE771；逐图GT逆深度scale+shift对齐；测试集只用于报告。14B两组同源预训练、数据、LoRA初始化和训练预算，区别是DINO注入；DVD1.1与14B的初始化和预训练来源不同，不能把差异完全归因于模型规模。','','| 数据集 | 模型 | AbsRel ↓ | δ1 ↑ | RMSE ↓ | 状态 |','|---|---|---:|---:|---:|---|']
  for r in rows:md.append('| '+r['dataset']+' | '+r['model']+' | '+' | '.join(f'{r[k]:.6f}' if k in r else '—' for k in ['absrel','delta1','rmse'])+' | '+r['status']+' |')
  for v in paired:md+=['',f"{v['dataset']}：DINO相对同起点14B对照的AbsRel下降{v['absrel_reduction_percent']:.2f}%，δ1差值{v['delta1_difference']:+.6f}，RMSE下降{v['rmse_reduction_percent']:.2f}%。"]
  (E/'step500_comparison.md').write_text('\n'.join(md)+'\n')
  page='<meta charset="utf-8"><h1>14B step500 full evaluation</h1><p>Same full processed test splits, inverse-depth GT affine alignment; report only. '+('Complete' if complete else 'Pending / evaluating')+'</p><table border="1" cellpadding="6"><tr>'+''.join('<th>'+f+'</th>' for f in fields)+'</tr>'
  for r in rows:page+='<tr>'+''.join('<td>'+html.escape(f'{r[f]:.6f}' if isinstance(r.get(f),float) else str(r.get(f,'')))+'</td>' for f in fields)+'</tr>'
  (E/'step500_comparison.html').write_text(page+'</table>')
 except Exception as e:(E/'step500_report_error.json').write_text(json.dumps(dict(error=str(e),time=time.time())))
 time.sleep(30)
