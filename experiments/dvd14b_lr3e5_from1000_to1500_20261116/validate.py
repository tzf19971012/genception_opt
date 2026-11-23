from pathlib import Path
import json,hashlib,torch
r=Path('/mnt/sfs_turbo/DVD/experiments/dvd14b_lr3e5_from1000_to1500_20261116');plan=json.loads((r/'plan.json').read_text());rows=[]
for arm in ['baseline','dino']:
 p=r/'source'/arm;st=torch.load(p/'trainer.pt',map_location='cpu',weights_only=False,mmap=True)
 assert st['step']==1000 and st['arm']==arm and st['plan_sha256']==plan['parent_plan_sha256']
 assert all(g['lr']==1e-5 for g in st['optimizer']['param_groups'])
 for rank in range(16):
  rng=torch.load(p/f'rng_step1000_rank{rank}.pt',map_location='cpu',weights_only=False)
  assert rng['step']==1000
 row=dict(arm=arm,source_step=st['step'],optimizer_lr=[g['lr'] for g in st['optimizer']['param_groups']],all16rank_rng_verified=True,trainable_tensors=len(st['trainable']))
 rows.append(row);del st
receipt=dict(passed=True,branches=rows,override_lr=plan['learning_rate'],target_step=plan['max_steps'],plan_sha256=hashlib.sha256((r/'plan.json').read_bytes()).hexdigest())
(r/'restore_preflight.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
