"""Resume both cloud arms and supervise each independently."""
from pathlib import Path
import gc
import shutil
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import uuid

P=Path(__file__).parent
THREE=P.parent/'dino_threedata_cloud4_20261114'
PY=sys.executable
branches={}

def save(name,value):
    value['time']=time.time()
    f=P/name;q=f.with_suffix('.tmp');q.write_text(json.dumps(value,indent=2));q.replace(f)

def launch(label,root,cards,batch,attempt):
    run=root/'training'
    (run/'STOP').unlink(missing_ok=True)
    run_id=label+'-'+uuid.uuid4().hex
    env=os.environ.copy()
    env.update(ASCEND_RT_VISIBLE_DEVICES=cards,DVD_MICRO_BATCH=str(batch),DVD_PROBE_UPDATES='0',DVD_RUN_ID=run_id)
    env.pop('DVD_INITIAL_CHECKPOINT',None)
    env.pop('DVD_OUTPUT_DIR',None)
    cmd=[PY,'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=4',str(root/'train_distributed.py'),'--arm','dino']
    with (root/'training_console.log').open('a') as log:
        log.write('\nRECOVERY_LAUNCH '+json.dumps(dict(label=label,attempt=attempt,run_id=run_id,time=time.time()))+'\n');log.flush()
        child=subprocess.Popen(cmd,env=env,cwd=root,stdout=log,stderr=subprocess.STDOUT)
    return dict(label=label,root=str(root),cards=cards,batch=batch,attempt=attempt,run_id=run_id,pid=child.pid,started_at=time.time(),child=child,status='loading')

def visible(row):
    result={k:v for k,v in row.items() if k!='child'}
    statuses=[]
    for f in (Path(row['root'])/'training').glob('rank_status_*.json'):
        value=json.loads(f.read_text())
        if value.get('run_id')==row['run_id']:
            statuses.append({k:value[k] for k in ['rank','status','step','loss','error'] if k in value})
    result['ranks']=statuses
    if statuses and all(x.get('status')=='training' for x in statuses) and len(statuses)==4:
        result['status']='training'
        result['minimum_verified_step']=min(x['step'] for x in statuses)
    return result

try:
    import torch
    import torch_npu
    assert torch.npu.is_available() and torch.npu.device_count()==8
    selection=json.loads((P/'batch_selection_bs4_20261115.json').read_text())
    batch=int(selection['microbatch'])
    assert batch==4 and selection['world_size_per_experiment']==4
    audit=json.loads((P/'hypersim_audit_status.json').read_text())
    assert audit['status']=='complete' and audit['all_train_depths_decoded']
    assert shutil.disk_usage(P).free>=32*2**30,'Less than32GiB shared space; do not resume'
    resume=[]
    for label,root,cards in [('three',THREE,'0,1,2,3'),('four',P,'4,5,6,7')]:
        assert hashlib.sha256((root/'hypersim_manifest.json').read_bytes()).hexdigest()==audit['manifest_sha256']
        run=root/'training';source=run/'last.pt'
        state=torch.load(str(source),map_location='cpu',mmap=True,weights_only=False)
        assert 'optimizer' in state and state['world_size']==4
        step=int(state['step']);assert state['trainable']
        del state;gc.collect()
        for rank in range(4):assert (run/f'rng_step{step}_rank{rank}.pt').exists()
        pin=run/f'before_recovery_step{step}.pt'
        if not pin.exists():os.link(source,pin)
        record=dict(arm=label,source_checkpoint=str(pin),source_step=step,world_size=4,microbatch=batch,effective_batch=4*batch,optimizer_preserved=True,all_rank_rng_preserved=True,learning_rate=1e-5,hypersim_valid_images=audit['valid_images'],hypersim_excluded_images=audit['excluded_images'],source_hashes={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['train_distributed.py','hypersim_loader.py','hypersim_manifest.json']})
        (root/'recovery_bs4_20261115.json').write_text(json.dumps(record,indent=2))
        resume.append(record)
        branches[label]=launch(label,root,cards,batch,1)
    save('recovery_launch_bs4_20261115.json',dict(status='launched',branches=resume))
    while True:
        free_gib=shutil.disk_usage(P).free/2**30
        if free_gib<32:
            for row in branches.values():
                if row['child'].poll() is None:(Path(row['root'])/'training/STOP').write_text('Shared storage below32GiB: save and pause safely')
            save('storage_guard.json',dict(status='safe_pause_requested',free_gib=free_gib,threshold_gib=32))
        fatal=None
        for label,row in list(branches.items()):
            code=row['child'].poll()
            if code is None:continue
            if row['status'] in ['complete','paused']:continue
            f=Path(row['root'])/'training/status.json'
            state=json.loads(f.read_text()) if f.exists() else {}
            if code==0 and state.get('status') in ['complete','paused']:
                row.update(status=state['status'],returncode=code)
                continue
            if row['attempt']<3:
                save('cloud_status.json',dict(status='restarting_failed_branch',failed_branch=label,returncode=code,attempt=row['attempt'],branches={k:visible(v) for k,v in branches.items()}))
                time.sleep(5)
                branches[label]=launch(label,Path(row['root']),row['cards'],batch,row['attempt']+1)
            else:
                row.update(status='failed',returncode=code)
                fatal=label
        if fatal:
            for label,row in branches.items():
                if row['child'].poll() is None:(Path(row['root'])/'training/STOP').write_text('Peer repeatedly failed; save safely before failing cloud job.')
            save('cloud_status.json',dict(status='failed_waiting_safe_peer_pause',failed_branch=fatal,branches={k:visible(v) for k,v in branches.items()}))
            for row in branches.values():
                if row['child'].poll() is None:
                    try:row['child'].wait(timeout=1200)
                    except subprocess.TimeoutExpired:row['child'].terminate()
            raise RuntimeError('A training branch failed after3 attempts: '+fatal)
        views={k:visible(v) for k,v in branches.items()}
        terminal=all(row['child'].poll() is not None for row in branches.values())
        status=('complete' if all(r['status']=='complete' for r in branches.values()) else 'paused') if terminal else 'running'
        save('cloud_status.json',dict(status=status,microbatch=batch,effective_batch=batch*4,checkpoint_wall_seconds=900,branches=views,recovery=resume))
        if terminal:break
        time.sleep(10)
except Exception:
    save('cloud_status.json',dict(status='failed',error=traceback.format_exc(),branches={k:visible(v) for k,v in branches.items()}))
    raise
