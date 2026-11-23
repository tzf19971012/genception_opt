"""User-authorized stopping rule for the existing 1.3B joint pixel-decoder run only."""
import json,time,fcntl,traceback
from pathlib import Path
R=Path('/mnt/sfs_turbo/DVD/experiments/dino_pixel_decoder_20261116')
OUT=R/'stop_after3834';OUT.mkdir(exist_ok=True)
lock=(OUT/'monitor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
COUNTS={'KITTI':652,'NYUv2':654,'DIODE':771}
def atomic(name,d):
    p=OUT/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def metrics(step):
    result={}
    for dataset,count in COUNTS.items():
        p=R/'full_evaluation'/f'step{step}'/dataset/'status.json'
        if not p.exists():return None
        d=json.loads(p.read_text())
        if d.get('status')!='complete' or d.get('full') is not True or d.get('samples')!=count:return None
        assert int(d['step'])==step and d['dataset']==dataset
        result[dataset]=dict(absrel=d['summary']['all']['absrel'],protocol=d['evaluation_protocol_sha256'])
    return result
def main():
    atomic('policy.json',dict(user_authorized=True,job_id='99270297-b570-4e71-b56f-e645cdadcccf',scope=str(R),reference_step=2834,evaluation_step=3834,rule='Stop only after all3 FULL evaluations finish and each dataset relative AbsRel improvement versus step2834 is less than1percent. Otherwise leave training running for review.',action='Create existing training/STOP sentinel; native trainer saves model, optimizer and all-rank RNG at next optimizer boundary then exits. Other jobs untouched.'))
    while True:
        try:
            base,current=metrics(2834),metrics(3834)
            if base is None or current is None:
                atomic('status.json',dict(status='waiting_for_all3_full_evaluations',time=time.time(),target_step=3834));time.sleep(30);continue
            for ds in COUNTS:assert base[ds]['protocol']==current[ds]['protocol'],ds
            gains={ds:100*(base[ds]['absrel']-current[ds]['absrel'])/base[ds]['absrel'] for ds in COUNTS}
            stop=all(g<1.0 for g in gains.values())
            decision=dict(time=time.time(),reference=base,current=current,improvement_percent=gains,threshold_percent=1.0,stop=stop)
            atomic('decision.json',decision)
            if not stop:
                atomic('status.json',dict(status='not_stopped_gain_threshold_exceeded',**decision));return
            requested=time.time()
            (R/'training/STOP').write_text('User-authorized safe stop: all three full benchmarks at step3834 show less than1percent AbsRel improvement versus source2834. See stop_after3834/decision.json.\n')
            atomic('status.json',dict(status='safe_stop_requested',requested_at=requested,**decision))
            while True:
                files=[R/'training'/f'rank_status_{rank}.json' for rank in range(8)]
                states=[json.loads(p.read_text()) for p in files if p.exists()]
                last=R/'training/last.pt'
                if len(states)==8 and all(x.get('status') in ['paused','complete'] for x in states) and last.exists() and last.stat().st_mtime>=requested:
                    import torch
                    state=torch.load(str(last),map_location='cpu',mmap=True,weights_only=False)
                    assert state['step']>=3834 and 'optimizer' in state and 'trainable' in state
                    names=state['trainable']
                    assert any('lora_' in n for n in names) and any('vae.model.decoder.' in n for n in names)
                    assert all((last.parent/f"rng_step{state['step']}_rank{rank}.pt").exists() for rank in range(8))
                    atomic('status.json',dict(status='safely_stopped_checkpoint_verified',time=time.time(),final_step=state['step'],checkpoint=str(last),optimizer_saved=True,all_rank_rng_saved=True,decision=decision));return
                time.sleep(20)
        except Exception:
            atomic('error.json',dict(time=time.time(),error=traceback.format_exc()));time.sleep(30)
if __name__=='__main__':main()
