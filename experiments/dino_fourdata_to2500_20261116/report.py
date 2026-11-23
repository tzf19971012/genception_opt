from pathlib import Path
import csv,json,time,html
P=Path(__file__).parent;E=P/'full_evaluation'
while True:
 try:
  refs=list(csv.DictReader((P.parent/'full_benchmark_20261115/summary.csv').open()));new=json.loads((E/'summary.json').read_text())['rows'];rows=[]
  for dataset in ['KITTI','NYUv2','DIODE']:
   da3=next(x for x in refs if x['dataset']==dataset and x['arm']=='da3')
   dvd=next(x for x in refs if x['dataset']==dataset and x['arm']=='dvd11')
   for arm,step,label in [('da3','0','DA3-GIANT'),('dvd11','0','DVD1.1'),('three','2500','DVD+DINO three-data2500'),('four','2000','DVD+DINO four-data2000')]:
    r=next(x for x in refs if x['dataset']==dataset and x['arm']==arm and x['step']==step)
    rows.append(dict(dataset=dataset,model=label,step=step,status='complete',**{k:float(r[k]) for k in ['absrel','delta1','rmse']}))
   r=next((x for x in new if x['dataset']==dataset and x['step']==2500),{})
   row=dict(dataset=dataset,model='DVD+DINO four-data2500',step=2500,status=r.get('status','waiting_for_checkpoint'))
   if r.get('status')=='complete':row.update({k:r[k] for k in ['absrel','delta1','rmse']})
   rows.append(row)
  for r in rows:
   if r['status']=='complete':
    base=next(x for x in rows if x['dataset']==r['dataset'] and x['model']=='DVD1.1');teacher=next(x for x in rows if x['dataset']==r['dataset'] and x['model']=='DA3-GIANT')
    r['absrel_improvement_vs_dvd_percent']=(base['absrel']-r['absrel'])/base['absrel']*100;r['absrel_gap_vs_da3_percent']=(r['absrel']-teacher['absrel'])/teacher['absrel']*100
  complete=all(r['status']=='complete' for r in rows)
  d=dict(updated_at=time.time(),complete=complete,samples=dict(KITTI=652,NYUv2=654,DIODE=771),rows=rows)
  f=E/'comparison.json';q=f.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(f)
  fields=['dataset','model','step','status','absrel','delta1','rmse','absrel_improvement_vs_dvd_percent','absrel_gap_vs_da3_percent']
  with (E/'comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
  md=['# 原版DVD、DA3与DVD+DINO全量对比','',f'状态：'+('2500步全量评估已完成。' if complete else '四数据集2500步仍在训练或评估；未完成项不填指标。'),'', '全部使用相同公开处理后测试集、有效深度mask、逐图GT逆深度scale+shift对齐；不是未对齐米制深度。三数据集2500和四数据集2000为历史结果；四数据集从2406步恢复到2500步，world4→1、micro4×accum4，global16不变，不保证逐样本等价。DA3同时为RE10K伪标签教师，结果不代表超越教师。','', '| 数据集 | 模型 | AbsRel ↓ | δ1 ↑ | RMSE ↓ |','|---|---|---:|---:|---:|']
  for r in rows:md.append('| '+r['dataset']+' | '+r['model']+' | '+' | '.join(f'{r[k]:.6f}' if k in r else '待完成' for k in ['absrel','delta1','rmse'])+' |')
  md+=['','AbsRel对比采用相对变化；δ1用绝对数值展示。所有测试集只用于报告，不用于训练或选择best。','', '结果完成后，重点比较四数据集2000→2500是否跨域改善，以及四数据集2500相对三数据集2500和原版DVD的差距；DINO独立贡献仍缺少同数据、同预算无DINO对照。']
  (E/'comparison.md').write_text('\n'.join(md)+'\n')
  page='<meta charset="utf-8"><h1>DVD / DA3 / DVD+DINO full benchmark</h1><p>GT affine inverse-depth alignment; report-only. '+('Complete' if complete else 'Waiting for four-data2500')+'</p><table border="1" cellpadding="6"><tr>'+''.join('<th>'+f+'</th>' for f in fields)+'</tr>'
  for r in rows:page+='<tr>'+''.join('<td>'+html.escape(f'{r[f]:.6f}' if isinstance(r.get(f),float) else str(r.get(f,'')))+'</td>' for f in fields)+'</tr>'
  (E/'comparison.html').write_text(page+'</table>')
 except FileNotFoundError:pass
 except Exception as e:(P/'report_error.json').write_text(json.dumps(dict(error=str(e),time=time.time())))
 time.sleep(30)
