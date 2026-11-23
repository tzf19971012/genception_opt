from pathlib import Path
SOURCE=Path('/mnt/sfs_turbo/DVD/experiments/pid_diagnostics_native500_20261118')
# Import only helper definitions, never the original diagnostic's training loop.
s=(SOURCE/'diagnose.py').read_text();exec(compile(s.split("try:\n status(status='loading_frozen_prior')")[0],str(SOURCE/'diagnose.py'),'exec'))
OUT=SOURCE/'batch8';OUT.mkdir(exist_ok=True)
try:
 samples=torch.load(str(SOURCE/'fixed_data.pt'),map_location='cpu',weights_only=False);fit=[d for d in samples if d['split']=='fit'];assert len(fit)==8
 config=json.loads((P/'training/resolved_config.json').read_text());status(status='loading_pid')
 model=build_pretrained('depth').to(DEVICE);saved=torch.load(str(SOURCE/'source_trainer.pt'),map_location='cpu',weights_only=False,mmap=True);model.load_state_dict(saved['model'],strict=True);del saved;gc.collect()
 text_cache=torch.load(config['text_cache'],map_location='cpu',weights_only=True);text=text_cache['embedding'].to(DEVICE,dtype=torch.bfloat16);mask=text_cache['mask'].to(DEVICE)
 baseline=json.loads((SOURCE/'baseline.json').read_text())['aggregate'];optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,foreach=False)
 @torch.no_grad()
 def evaluate(step):
  model.eval();rows=[]
  for d in samples:
   rgb=d['rgb'].to(DEVICE);depth=d['depth'].to(DEVICE);valid=d['valid'].to(DEVICE)
   with torch.autocast('npu',dtype=torch.bfloat16):score=model(rgb,d['latent'].to(DEVICE),text,mask,None)
   losses=depth_loss(score,depth,valid)
   rows.append(dict(index=d['index'],split=d['split'],loss=float(losses['total']),l1=float(losses['l1']),gradient=float(losses['gradient']),**metric(score,d)))
  a=aggregate(rows);atomic(f'evaluation_{step:04d}.json',dict(update=step,aggregate=a,rows=rows));print(json.dumps(dict(event='eval',step=step,aggregate=a)),flush=True);return a
 before=evaluate(0);started=time.time();wins=0
 for step in range(1,151):
  model.train();optimizer.zero_grad(set_to_none=True);total=0.
  for d in fit:
   rgb=d['rgb'].to(DEVICE);depth=d['depth'].to(DEVICE);valid=d['valid'].to(DEVICE)
   with torch.autocast('npu',dtype=torch.bfloat16):score=model(rgb,d['latent'].to(DEVICE),text,mask,None)
   losses=depth_loss(score,depth,valid);(losses['total']/len(fit)).backward();total+=float(losses['total'].detach())/len(fit)
   del rgb,depth,valid,score,losses
  norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False);assert torch.isfinite(norm);optimizer.step();torch.npu.synchronize()
  status(status='full_fixed_batch_fitting',update=step,mean_loss=total,grad_norm=float(norm),elapsed=time.time()-started)
  if step%10==0:
   after=evaluate(step);a=after['fit'];good=a['loss']<before['fit']['loss']*.5 and a['absrel']<baseline['fit']['absrel']*.8;wins=wins+1 if good else 0
   if wins>=2:break
 after=evaluate(step);result=dict(status='complete',updates=step,global_batch=8,lr=1e-5,baseline=baseline,before=before,after=after,purpose='Repeat tiny-set diagnostic with full8-image mean gradient and reduced LR; original batch1 lr3e-5 trial is retained separately',train_images=8,control_images=8,source_step=500)
 atomic('result.json',result);status(status='complete',updates=step)
except Exception:
 import traceback
 status(status='failed',error=traceback.format_exc());raise
