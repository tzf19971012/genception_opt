from pathlib import Path
from collections import defaultdict
import argparse,json,hashlib
import numpy as np
P=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');a=ap.parse_args()
rows=[]
for p in sorted((P/'results').glob('rank_*.jsonl')):
 for l in p.read_text().splitlines():
  try:rows.append(json.loads(l))
  except ValueError:
   if not a.partial:raise
unique={r['diagnostic_index']:r for r in rows};assert len(unique)==len(rows),'duplicate outputs'
selection=json.loads((P/'selection.json').read_text());expected={x['diagnostic_index'] for x in selection}
if not a.partial:assert set(unique)==expected,('incomplete',len(rows),len(expected))
groups=defaultdict(list)
for r in rows:groups[r['group']].append(r)
metrics={'absrel':lambda r:r['absrel'],'l1':lambda r:r['training_objective']['l1'],'gradient':lambda r:r['training_objective']['gradient'],'training_total':lambda r:r['training_objective']['total'],'aligned_l1':lambda r:r['aligned_normalized_inverse']['l1'],'aligned_gradient':lambda r:r['aligned_normalized_inverse']['gradient']}
rng=np.random.default_rng(20261119);summary={}
for group,rs in sorted(groups.items()):
 means={side:{k:float(np.mean([fn(r[side]) for r in rs])) for k,fn in metrics.items()} for side in ['baseline','pid']}
 delta=np.array([r['pid']['absrel']-r['baseline']['absrel'] for r in rs]);lossdelta=np.array([r['pid']['training_objective']['total']-r['baseline']['training_objective']['total'] for r in rs]);boot=np.mean(rng.choice(delta,size=(2000,len(delta)),replace=True),axis=1)
 summary[group]=dict(count=len(rs),cohort=rs[0]['cohort'],**means,absrel_relative_improvement_pct=100*(1-means['pid']['absrel']/means['baseline']['absrel']),absrel_win_fraction=float(np.mean(delta<0)),paired_delta_absrel_ci95=np.quantile(boot,[.025,.975]).tolist(),loss_win_fraction=float(np.mean(lossdelta<0)),loss_improves_but_absrel_worsens_fraction=float(np.mean((lossdelta<0)&(delta>0))),both_improve_fraction=float(np.mean((lossdelta<0)&(delta<0))),delta_loss_absrel_correlation=float(np.corrcoef(lossdelta,delta)[0,1]) if np.std(delta)>0 and np.std(lossdelta)>0 else None,worst_absrel_regressions=[dict(sample=r['sample'],baseline=r['baseline']['absrel'],pid=r['pid']['absrel']) for r in sorted(rs,key=lambda r:r['pid']['absrel']-r['baseline']['absrel'],reverse=True)[:5]])
report=dict(complete=set(unique)==expected,count=len(rows),expected=len(selection),fixed_step=10000,checkpoint=str(P/'fixed_step10000.pt'),selection_audit=json.loads((P/'selection_audit.json').read_text()),metrics_protocol=dict(absrel='per-image least-squares inverse-depth affine alignment independently for both outputs; identical to existing full benchmark',l1_gradient='un-aligned normalized inverse-depth p2/p98 target in [-1,1], same multi-scale masked gradient formula as training; total=L1+2*gradient',aligned_auxiliary='inverse-affine fitted metric depth re-encoded using GT low/span and clipped [-1,1]; separately labelled auxiliary errors',decoder_comparison='exact same predicted latent; frozen Wan VAE decoder vs trained PiD with additional original RGB',no_test_selection=True),groups=summary)
name='partial_summary.json' if a.partial else 'diagnostic_summary.json';(P/name).write_text(json.dumps(report,ensure_ascii=False,indent=2))
lines=['# 固定10000步 PiD 与 Wan VAE decoder 诊断','',f"完成：{len(rows)}/{len(selection)} 张。",'', '同一个 DVD＋DINO 预测 latent：第一阶段使用冻结 Wan VAE decoder；PiD 额外使用 RGB。不是相同输入/计算量的解码器结构消融。','', 'AbsRel 使用原协议逐图逆深度仿射对齐；L1、梯度误差使用训练同款 GT p2/p98 归一化逆深度，不进行预测对齐。','', '| 数据组 | 数量 | Wan AbsRel | PiD AbsRel | AbsRel改善% | Wan L1 | PiD L1 | Wan梯度 | PiD梯度 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for g,s in summary.items():
 b=s['baseline'];p=s['pid'];lines.append(f"| {g} | {s['count']} | {b['absrel']:.5f} | {p['absrel']:.5f} | {s['absrel_relative_improvement_pct']:+.2f}% | {b['l1']:.5f} | {p['l1']:.5f} | {b['gradient']:.5f} | {p['gradient']:.5f} |")
lines+=['','训练诊断样本确实被PiD采样过（8 rank随机状态重放匹配）。VKITTI与Hypersim留出样本来自场景不重叠的原验证划分。TartanAir为从未被PiD采样、并排除两相机已采样帧前后10帧的帧级留出；场景/轨迹仍与训练重叠，不能当作独立场景验证。所有“未见”判断仅针对本次PiD微调，未断言生成基模或第一阶段预训练从未见过这些数据。','', '每个合成域64张，诊断样本量有限；真实测试集为全量。']
(P/('partial_report.md' if a.partial else 'diagnostic_report.md')).write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(complete=report['complete'],count=len(rows),expected=len(selection),groups={g:{'count':v['count'],'baseline_absrel':v['baseline']['absrel'],'pid_absrel':v['pid']['absrel'],'baseline_loss':v['baseline']['training_total'],'pid_loss':v['pid']['training_total']} for g,v in summary.items()}),ensure_ascii=False))
