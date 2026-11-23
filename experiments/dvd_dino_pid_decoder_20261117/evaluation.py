"""Distributed full-image benchmarks with identical GT inverse-affine alignment.
PiD predicts normalized log-depth: exp(-score) is the fixed GT-free inverse proxy.
This conversion is specified before seeing test results, not fit from test GT.
"""
import hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn.functional as F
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
    # Separate diagnostic protocol: normalized log-depth has unknown per-image
    # affine log scale. Do NOT silently treat exp(-score) as calibrated disparity.
    matrix=np.column_stack([score[valid],np.ones(valid.sum())])
    scale,shift=np.linalg.lstsq(matrix,np.log1p(gt[valid]),rcond=None)[0]
    depth=np.expm1(np.clip(score*scale+shift,0,np.log1p(maximum))).clip(.001,maximum)
    return dict(absrel=float(np.mean(abs(depth[valid]-gt[valid])/gt[valid])),
                delta1=float(np.mean(np.maximum(depth[valid]/gt[valid],gt[valid]/depth[valid])<1.25)),
                rmse=float(np.sqrt(np.mean((depth[valid]-gt[valid])**2))))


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
                inp=F.interpolate(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float()/255,size=(h,w),mode='bilinear',align_corners=False).to(device)
                torch.npu.synchronize();start=time.time()
                latent,coarse,original_inverse=prior(inp,decode=True,return_inverse=True)
                with torch.autocast('npu',dtype=torch.bfloat16):score=model(inp,latent,text,text_mask,coarse)
                torch.npu.synchronize()
                score=F.interpolate(score.float(),size=gt.shape,mode='bilinear',align_corners=False)[0,0]
                inverse=torch.exp(-score.clamp(-10,10)).cpu().numpy()
                baseline=F.interpolate(original_inverse.float(),size=gt.shape,mode='bilinear',align_corners=False)[0,0].cpu().numpy()
                if not np.isfinite(inverse).all() or not np.isfinite(baseline).all():raise ValueError('nonfinite benchmark output')
                metrics,depth=aligned_metrics(inverse,gt,valid,maximum)
                baseline_metrics,_=aligned_metrics(baseline,gt,valid,maximum)
                coarse_score=F.interpolate(coarse.float(),size=gt.shape,mode='bilinear',align_corners=False)[0,0].cpu().numpy()
                log_metrics=log_aligned_metrics(score.cpu().numpy(),gt,valid,maximum)
                log_baseline=log_aligned_metrics(coarse_score,gt,valid,maximum)
                row=dict(index=index,sample=key,metrics=metrics,dvd_dino_baseline=baseline_metrics,
                         log_affine_metrics=log_metrics,log_affine_coarse_baseline=log_baseline,seconds=time.time()-start)
                rows.append(row)
                if index<6:
                    folder=output/dataset/'previews';folder.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(folder/f'{index:04d}.npz',normalized_log_depth=score.cpu().numpy(),inverse_proxy=inverse,aligned_depth=depth,valid=valid)
            collected=[None]*world
            if world>1:dist.all_gather_object(collected,rows)
            else:collected=[rows]
            allrows=sorted([row for part in collected for row in part],key=lambda row:row['index'])
            if len(allrows)!=len(ids) or {r['index'] for r in allrows}!=set(range(len(ids))):raise ValueError('incomplete eval aggregation')
            summary={label:{metric:float(np.mean([r[label][metric] for r in allrows])) for metric in ('absrel','delta1','rmse')} for label in ('metrics','dvd_dino_baseline','log_affine_metrics','log_affine_coarse_baseline')}
            report[dataset]=dict(count=len(allrows),full=not bool(limit),**summary)
            if rank==0:
                dest=output/dataset;dest.mkdir(exist_ok=True)
                (dest/'results.json').write_text(json.dumps(allrows))
                (dest/'summary.json').write_text(json.dumps(report[dataset],indent=2))
        if rank==0:
            protocol=dict(step=step,mode=model.mode,full=not bool(limit),results=report,
                prediction_representation='normalized log1p depth',inverse_proxy='exp(-score.clamp(-10,10))',
                alignment='metrics: per-image inverse-affine; log_affine_metrics: affine in log1p depth; never mix protocols in one comparison',
                registry_sha256=hashlib.sha256(REGISTRY.read_bytes()).hexdigest(),test_scores_select_training=False)
            (output/'summary.json').write_text(json.dumps(protocol,indent=2))
        return report
    finally:model.train(previous)
