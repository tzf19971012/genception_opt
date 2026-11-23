"""Readable live comparisons and frozen portable reports for completed milestones."""
from pathlib import Path
import fcntl
import hashlib
import html
import json
import time
import traceback
import zipfile

P=Path(__file__).parent
lock=(P/'reporter.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
LABELS={'three':'三数据集','four':'三数据集＋RE10K','dvd11':'原版 DVD 1.1','da3':'DA3-GIANT'}
DATASETS=['KITTI','NYUv2','DIODE']
last_plot_hash=None

def render():
    global last_plot_hash
    source=json.loads((P/'summary.json').read_text())
    rows=source['rows']
    done=[r for r in rows if r['status']=='complete' and 'absrel' in r]
    lookup={(r['arm'],r['step'],r['dataset']):r for r in done}
    metric_hash=hashlib.sha256(json.dumps(done,sort_keys=True).encode()).hexdigest()
    if done and metric_hash!=last_plot_hash:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for dataset in DATASETS:
            fig,ax=plt.subplots(figsize=(7,4))
            for arm,label in [('three','Three datasets'),('four','Three + RE10K')]:
                points=sorted((r for r in done if r['arm']==arm and r['dataset']==dataset),key=lambda r:r['step'])
                if points:ax.plot([r['step'] for r in points],[r['absrel'] for r in points],marker='o',label=label)
            for model,label in [('dvd11','Published DVD1.1'),('da3','DA3-GIANT')]:
                baseline=lookup.get((model,0,dataset))
                if baseline:ax.axhline(baseline['absrel'],linestyle='--',label=label)
            ax.set(xlabel='Optimizer step',ylabel='AbsRel (lower is better)',title=dataset+' full processed evaluation')
            if ax.lines:ax.legend()
            ax.grid(alpha=.2);fig.tight_layout();fig.savefig(P/(dataset+'_trend.png'),dpi=140);plt.close(fig)
        last_plot_hash=metric_hash
    comparisons=[]
    for r in done:
        if r['model']!='dino':continue
        row={k:r[k] for k in ['arm','step','dataset','absrel','delta1','rmse']}
        baseline=lookup.get(('dvd11',0,r['dataset']))
        other=lookup.get(('three',r['step'],r['dataset']))
        if baseline:row['absrel_reduction_vs_dvd11']=1-r['absrel']/baseline['absrel']
        if r['arm']=='four' and other:row['absrel_difference_vs_three']=r['absrel']-other['absrel']
        comparisons.append(row)
    (P/'comparisons.json').write_text(json.dumps(dict(updated_at=time.time(),rows=comparisons),indent=2))
    page='<html><meta charset="utf-8"><style>body{max-width:1200px;margin:24px auto;font:16px sans-serif}table{border-collapse:collapse}th,td{border:1px solid #ccc;padding:8px}img{max-width:100%}</style><h1>DVD＋DINO：全量评测对比</h1>'
    page+='<p>三数据集＝VKITTI＋TartanAir＋Hypersim；扩数据组额外加入 RE10K。每500步评测 KITTI652、NYUv2654、DIODE771。数值仅在整套评测完成后展示。</p>'
    page+='<p>协议：单图输入，逐图逆深度尺度＋平移对齐（使用真值仅用于评测），同样本、同有效掩码。AbsRel、RMSE 越低越好，δ₁越高越好。公开处理版评测包，不直接等同于论文表格；和原版的差异同时包含额外训练，不能单独归因于DINO。</p>'
    page+='<table><tr><th>数据集</th><th>模型／实验</th><th>Step</th><th>状态／进度</th><th>AbsRel↓</th><th>δ₁↑</th><th>RMSE↓</th><th>相对原版AbsRel下降</th></tr>'
    for r in rows:
        values=[]
        for key in ['absrel','delta1','rmse']:
            values.append('%.5f'%r[key] if r['status']=='complete' and key in r else '—')
        base=lookup.get(('dvd11',0,r['dataset']))
        gain='%.2f%%'%((1-r['absrel']/base['absrel'])*100) if base and r.get('absrel') is not None and r['model']=='dino' else '—'
        status=('已完成' if r['status']=='complete' else '评测中' if r['status']=='evaluating' else '排队' if r['status']=='pending' else '失败')+' '+r.get('progress','')
        page+='<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in [r['dataset'],LABELS[r['arm']],r['step'],status,*values,gain])+'</tr>'
    page+='</table><h2>训练步数趋势</h2>'
    for dataset in DATASETS:
        if (P/(dataset+'_trend.png')).exists():page+='<img width="700" src="'+dataset+'_trend.png">'
    page+='<h2>同一批图像的深度对照</h2><p>每张图：RGB／真值逆深度／预测逆深度；均按该图真值统一色标。完整逐图指标在results.json，预测在各sample目录。</p>'
    latest=max((r['step'] for r in done if r['model']=='dino'),default=0)
    preview_files=[]
    for dataset in DATASETS:
        page+='<h3>'+dataset+'</h3>'
        for arm,step in [('dvd11',0),('da3',0),('three',latest),('four',latest)]:
            row=lookup.get((arm,step,dataset))
            if not row:continue
            page+='<h4>'+LABELS[arm]+' / step '+str(step)+'</h4>'
            for i in [0,1,2,3]:
                f=Path(row['output'])/('sample_'+str(i).zfill(4))/'comparison.jpg'
                if f.exists():
                    rel=str(f.relative_to(P));page+='<img width="950" src="'+rel+'">';preview_files.append(f)
    page+='<h2>可下载的完整检查点报告</h2>'
    for f in sorted(P.glob('complete_step*_report.zip')):page+='<p><a href="'+f.name+'">'+f.name+'</a></p>'
    (P/'comparison.html').write_text(page+'</html>')
    steps=sorted({r['step'] for r in done if r['model']=='dino'})
    for step in steps:
        required=[(arm,step,ds) for arm in ['three','four'] for ds in DATASETS]+[(arm,0,ds) for arm in ['dvd11','da3'] for ds in DATASETS]
        if not all(key in lookup for key in required):continue
        dest=P/('complete_step'+str(step)+'_report.zip')
        if dest.exists():continue
        selected=[lookup[key] for key in required]
        # All compared scores must use precisely the same dataset protocol.
        for ds in DATASETS:
            hashes={json.loads((Path(r['output'])/'protocol.json').read_text())['evaluation_protocol_sha256'] for r in selected if r['dataset']==ds}
            assert len(hashes)==1,(ds,hashes)
        evidence=P/('step'+str(step)+'_comparison.json')
        evidence.write_text(json.dumps(dict(step=step,complete=True,full_counts=source['full_counts'],rows=selected,comparisons=[r for r in comparisons if r['step']==step]),indent=2))
        frozen='<html><meta charset="utf-8"><h1>Step '+str(step)+'：两组实验全量评测</h1><p>KITTI652、NYUv2654、DIODE771；仅包含全部完成的结果。逐图逆深度尺度＋平移对齐，详情见protocol.json。</p><table border="1" cellpadding="6"><tr><th>数据集</th><th>模型</th><th>Step</th><th>AbsRel↓</th><th>δ₁↑</th><th>RMSE↓</th></tr>'
        for r in selected:
            frozen+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['dataset'],LABELS[r['arm']],r['step'],'%.5f'%r['absrel'],'%.5f'%r['delta1'],'%.5f'%r['rmse']])+'</tr>'
        frozen+='</table><h2>RGB／真值／预测对照</h2>'
        for r in selected:
            frozen+='<h3>'+r['dataset']+' '+LABELS[r['arm']]+'</h3>'
            for i in [0,1,2,3]:
                f=Path(r['output'])/('sample_'+str(i).zfill(4))/'comparison.jpg'
                if f.exists():frozen+='<img width="1000" src="'+str(f.relative_to(P))+'">'
        frozen+='</html>'
        with zipfile.ZipFile(dest.with_suffix('.tmp'), 'w',compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr('comparison.html',frozen)
            for f in [P/'summary.csv',P/'comparisons.json',P/'protocol.json',evidence,*P.glob('*_trend.png')]:
                if f.exists():z.write(f,str(f.relative_to(P)))
            for r in selected:
                out=Path(r['output'])
                for n in ['summary.json','protocol.json','status.json','results.json']:
                    f=out/n
                    if f.exists():z.write(f,str(f.relative_to(P)))
                for i in [0,1,2,3]:
                    f=out/('sample_'+str(i).zfill(4))/'comparison.jpg'
                    if f.exists():z.write(f,str(f.relative_to(P)))
        dest.with_suffix('.tmp').replace(dest)
    (P/'reporter_status.json').write_text(json.dumps(dict(status='watching',pid=__import__('os').getpid(),updated_at=time.time(),completed_evaluations=len(done),completed_step_reports=[f.name for f in P.glob('complete_step*_report.zip')]),indent=2))

while True:
    try:
        if (P/'summary.json').exists():render()
    except Exception:(P/'reporter_error.json').write_text(json.dumps(dict(time=time.time(),error=traceback.format_exc()),indent=2))
    time.sleep(30)
