from pathlib import Path
import json,time,shutil
P=Path(__file__).resolve().parent
src=P/'evaluation_2500_diode_repair';dst=P.with_name('dvd_dino_joint_decoder_dit_lr1e6_six_cloud8_20261120')/'training/evaluations/step_00002500'
while not (src/'summary.json').exists():time.sleep(15)
s=json.loads((src/'summary.json').read_text());assert s['step']==2500 and s['full'] and s['results']['DIODE']['count']==771
for f in ['summary.json','results.json']:
 (dst/'DIODE').mkdir(exist_ok=True);shutil.copy2(src/'DIODE'/f,dst/'DIODE'/f)
s['results']={k:json.loads((dst/k/'summary.json').read_text()) for k in ['KITTI','NYUv2','DIODE']}
s['completion_note']='DIODE supplemented from exact2500 checkpoint on2 local NPUs; same evaluator and inverse affine protocol'
q=dst/'summary.tmp';q.write_text(json.dumps(s,indent=2));q.replace(dst/'summary.json')
(P/'evaluation_2500_diode_repair/merged.json').write_text(json.dumps(dict(status='complete',combined_summary=str(dst/'summary.json'))))
