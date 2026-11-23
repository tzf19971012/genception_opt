"""Distributed full-image benchmarks with identical GT inverse-affine alignment.
PiD predicts normalized inverse depth; (score+1)/2 is the affine inverse score.
This conversion is specified before seeing test results, not fit from test GT.
"""
import hashlib,json,time,os
REP=os.environ.get("PID_REPRESENTATION","inverse")
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn.functional as F
from resolution import pad_rgb
REGISTRY=Path('/mnt/sfs_turbo/t00845730/data/dvd_eval_full_20261115/registry.json')


def aligned_metrics(inverse,gt,valid,maximum):
    matrix=np.column_stack([inverse[valid],np.ones(valid.sum())])
    scale,shift=np.linalg.lstsq(matrix,1/gt[valid],rcond=None)[0]
    fitted=(inverse*scale+shift).clip(.001,None)
    depth=(1/fitted).clip(.001,maximum)
    score=dict(absrel=float(np.mean(abs(depth[valid]-gt[valid])/gt[valid])),
        delta1=float(np.mean(np.maximum(depth[valid]/gt[valid],gt[valid]/depth[valid])<1.25)),
        rmse=float(np.sqrt(np.mean((depth[valid]-gt[valid])**2))))
    return score,depth



def log_aligned_metrics(score,gt,valid,maximum):
    matrix=np.column_stack([score[valid],np.ones(valid.sum())])
    scale,shift=np.linalg.lstsq(matrix,np.log1p(gt[valid]),rcond=None)[0]
    depth=np.expm1(np.clip(score*scale+shift,np.log1p(.001),np.log1p(maximum)))
    return dict(absrel=float(np.mean(abs(depth[valid]-gt[valid])/gt[valid])),
        delta1=float(np.mean(np.maximum(depth[valid]/gt[valid],gt[valid]/depth[valid])<1.25)),
        rmse=float(np.sqrt(np.mean((depth[valid]-gt[valid])**2)))),depth

@torch.no_grad()
def evaluate(model,prior,text,text_mask,output,step,rank=0,world=1,limit=0):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    registry=json.loads(REGISTRY.read_text());device=next(model.parameters()).device
    previous=model.training;model.eval();report={}
    try:
        for dataset in ('KITTI','NYUv2','DIODE'):
            spec=registry[dataset];root=Path(spec['root']);ids=(root/'.index.txt').read_text().splitlines()
            if len(ids)!=spec['count'] or len(set(ids))!=len(ids):raise ValueError('evaluation index mismatch')
            if hashlib.sha256((root/'.index.txt').read_bytes()).hexdigest()!=spec['index_sha256']:
                raise ValueError('evaluation index hash changed')
            if limit:ids=ids[:limit]
            h,w=spec['input_size'];maximum=spec['max_depth'];rows=[]
            for index in range(rank,len(ids),world):
                key=ids[index];src=root/key
                with Image.open(src/'image.jpg') as im:rgb=np.array(im.convert('RGB'))
                with Image.open(src/'depth.png') as im:
                    raw=np.array(im);weight=(raw.astype(np.float32)-1)/65533
                    gt=float(im.info['near'])**(1-weight)*float(im.info['far'])**weight*float(im.info.get('unit',1))
                valid=(raw>0)&(raw<65535)&np.isfinite(gt)&(gt>.001)&(gt<maximum)
                if valid.sum()<2:raise ValueError('empty benchmark GT')
                native_hw=rgb.shape[:2]
                inp=pad_rgb(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float().to(device)/255)
                torch.npu.synchronize();start=time.time()
                latent,coarse,original_inverse=prior(inp,decode=True,return_inverse=True)
                with torch.autocast('npu',dtype=torch.bfloat16):score=model(inp,latent,text,text_mask,coarse)
                torch.npu.synchronize()
                score=score[:,:,:native_hw[0],:native_hw[1]]
                score=F.interpolate(score.float(),size=gt.shape,mode='bilinear',align_corners=False)[0,0]
                inverse=((score+1)*.5).cpu().numpy()
                original_inverse=original_inverse[:,:,:native_hw[0],:native_hw[1]]
                baseline=F.interpolate(original_inverse.float(),size=gt.shape,mode='bilinear',align_corners=False)[0,0].cpu().numpy()
                if not np.isfinite(inverse).all() or not np.isfinite(baseline).all():raise ValueError('nonfinite benchmark output')
                common_inverse_metrics,depth=aligned_metrics(inverse if REP=="inverse" else np.exp(-score.cpu().numpy()),gt,valid,maximum)
                metrics,depth=(common_inverse_metrics,depth) if REP=="inverse" else log_aligned_metrics(score.cpu().numpy(),gt,valid,maximum)
                baseline_metrics,_=aligned_metrics(baseline,gt,valid,maximum)
                row=dict(index=index,sample=key,metrics=metrics,common_inverse_affine=common_inverse_metrics,dvd_dino_sameres_baseline=baseline_metrics,seconds=time.time()-start)
                rows.append(row)
                if index<6:
                    folder=output/dataset/'previews';folder.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(folder/f'{index:04d}.npz',normalized_inverse_score=score.cpu().numpy(),predicted_disparity=inverse,aligned_depth=depth,valid=valid)
            collected=[None]*world
            if world>1:dist.all_gather_object(collected,rows)
            else:collected=[rows]
            allrows=sorted([row for part in collected for row in part],key=lambda row:row['index'])
            if len(allrows)!=len(ids) or {r['index'] for r in allrows}!=set(range(len(ids))):raise ValueError('incomplete eval aggregation')
            summary={label:{metric:float(np.mean([r[label][metric] for r in allrows])) for metric in ('absrel','delta1','rmse')} for label in ('metrics','common_inverse_affine','dvd_dino_sameres_baseline')}
            report[dataset]=dict(count=len(allrows),full=not bool(limit),**summary)
            if rank==0:
                dest=output/dataset;dest.mkdir(exist_ok=True)
                (dest/'results.json').write_text(json.dumps(allrows))
                (dest/'summary.json').write_text(json.dumps(report[dataset],indent=2))
        if rank==0:
            protocol=dict(text_protocol="official_CHI_BOS_plus_last299_fixed300",augmentation="none during evaluation",normalized_timestep=0.5,timestep_scale=1000.0,network_timestep=500.0,timestep_dtype="float32",step=step,mode=model.mode,full=not bool(limit),results=report,
                patch_size=8,prediction_representation=REP+' p2/p98 score in [-1,1]',inverse_proxy='(score+1)/2; unclipped before affine alignment',
                alignment='per-image least-squares '+REP+'-depth affine; baseline always inverse-affine; common_inverse_affine is a separately labelled diagnostic',
                resolution_policy='both stages use identical original RGB tensor padded16; baseline is same-resolution frozen prior VAE decode',
                registry_sha256=hashlib.sha256(REGISTRY.read_bytes()).hexdigest(),test_scores_select_training=False)
            (output/'summary.json').write_text(json.dumps(protocol,indent=2))
        return report
    finally:model.train(previous)
