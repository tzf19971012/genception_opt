"""Single-image GenCeption benchmark using existing DVD evaluation data/masks."""
import argparse,ast,json,hashlib,os,time,traceback,sys
from pathlib import Path
ROOT=Path('/mnt/sfs_turbo/t00845730/representations4d');HERE=ROOT/'npu_eval'
sys.path.insert(0,str(HERE))
ap=argparse.ArgumentParser();ap.add_argument('--size',choices=['1.3b','14b'],required=True);ap.add_argument('--dataset',choices=['Hypersim'],required=True);ap.add_argument('--limit',type=int,default=0);ap.add_argument('--shard',type=int,default=0);ap.add_argument('--shards',type=int,default=1);ap.add_argument('--output',required=True);ap.add_argument('--frames',type=int,choices=[1,81],default=1);ap.add_argument('--native-size',action='store_true');ap.add_argument('--uniform-count',type=int,default=0);a=ap.parse_args()
P=Path(a.output);P.mkdir(exist_ok=True,parents=True)
def save(name,data):
 p=P/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(data,indent=2));q.replace(p)
try:
 import numpy as np
 from PIL import Image
 import torch,torch_npu
 from torch_npu.contrib import transfer_to_npu
 import torch.nn.functional as F
 from safetensors.torch import load_file
 from diffusers import AutoencoderKLWan
 from torch_genception import TorchGenCeption
 from vae_compat import match_official_jax_vae
 torch.set_num_threads(4);torch.npu.set_compile_mode(jit_compile=False);torch.npu.config.allow_internal_format=False
 torch.npu.set_per_process_memory_fraction(float(os.environ.get('GENCEPTION_MEMORY_FRACTION','.65')))
 assert json.loads((HERE/'port_validation.json').read_text())['passed'],'Transformer parity gate not passed'
 assert json.loads((HERE/'vae_validation.json').read_text())['passed'],'VAE parity gate not passed'
 assert json.loads((HERE/'npu_validation.json').read_text())['passed'],'NPU parity gate not passed'
 if a.frames>1:assert json.loads((HERE/'vae_temporal_validation.json').read_text())['passed'],'Temporal VAE parity gate not passed'
 ckpt=ROOT/'checkpoints';c=json.loads((ckpt/f'genception_{a.size}_config.json').read_text())
 samples=json.loads((Path(__file__).parent/'selected200.json').read_text());all_ids=[str(i) for i in range(len(samples))];spec=dict(count=len(samples),input_size=[480,640],max_depth=80,index_sha256=hashlib.sha256(json.dumps(samples,sort_keys=True).encode()).hexdigest(),depth_encoding='uint16 millimeters plane depth',repo='local Hypersim-Processed/test',revision='local');ids=all_ids[:a.limit] if a.limit else all_ids;ids=ids[a.shard::a.shards];H,W=spec['input_size'];maximum=80
 if a.uniform_count:ids=[all_ids[i] for i in np.linspace(0,len(all_ids)-1,a.uniform_count,dtype=int)];assert len(set(ids))==a.uniform_count
 # Same fixed100 samples, spread the first50 across the complete test range
 # so a deadline snapshot also has broad coverage. Individual predictions are
 # deterministic and independent; only execution order changes, never data.
 spread_first=(a.size=='14b' and a.frames==81 and a.uniform_count==100)
 if spread_first:
  priority=np.linspace(0,99,50,dtype=int).tolist();order=priority+[i for i in range(100) if i not in priority];ids=[ids[i] for i in order]
 if a.native_size:H,W=480,832
 protocol=dict(version='dvd-full-image-v1',dataset=a.dataset,count=spec['count'] if not a.limit else a.limit,full_count=spec['count'],index_sha256=spec['index_sha256'],input_size=[H,W],max_depth=maximum,min_depth=.001,frames=1,alignment='per-image least-squares affine in inverse depth; GT used only for evaluation alignment',mask='finite sensor GT; logPNG raw>0 and raw<65535; .001<depth<dataset max; no additional Eigen/Garg crop',encoding=spec['depth_encoding'],source=spec['repo'],revision=spec['revision'],aggregation='arithmetic mean of per-image scores',report_only=True,note='Processed public evaluation split; not a claim of reproducing DVD paper protocol')
 common=protocol.copy();protocol['evaluation_protocol_sha256']=hashlib.sha256(json.dumps(common,sort_keys=True).encode()).hexdigest()
 if a.frames>1 or a.uniform_count or a.native_size:
  complete_native=(not a.uniform_count and not a.limit and a.shards==1)
  protocol.update(version='genception-native81-full-v1' if complete_native else 'genception-native81-uniform-v1',frames=a.frames,count=len(ids),selection='all entries of complete fixed index' if complete_native else 'uniform integer linspace over complete fixed index',selected_indices=[all_ids.index(key) for key in ids],temporal_aggregation='mean float decoded color over repeated identical frames, before banana/log inverse',note='Native spatial resolution and repeated-image 81-frame inference; original full-resolution GT masks; full processed dataset, not original paper video protocol' if complete_native else 'Native spatial resolution and repeated-image 81-frame inference; original full-resolution GT masks; uniform subset, not full dataset or paper protocol reproduction')
  protocol['evaluation_protocol_sha256']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
  protocol['execution_order']='First50 spread evenly across fixed100, then remaining50; same final sample set as1.3B' if spread_first else 'ascending fixed indices'
 protocol.update(model='GenCeption '+a.size,shard=a.shard,shards=a.shards,assigned_count=len(ids),official_code_commit=os.environ.get('GENCEPTION_COMMIT'),inference='single RGB frame; raw unnormalized VAE posterior mode; official depth prompt; t=0; negative transformer head output; float RGB banana inverse + exp(x/.4)-1; invert relative depth for DVD inverse-affine alignment',adaptation='PyTorch/NPU port; keypoint-only branches omitted under official one-way attention mask; actual video sequence length replaces fixed 32760 token count; single-frame protocol differs from official 81-frame video evaluation')
 if a.frames>1:
  protocol.update(inference='One unique RGB repeated 81 times; official native spatial size; raw VAE posterior mode, no latent normalization; t=0 one forward; official float-color temporal mean before banana/log inverse',adaptation='NPU video-output branch, official grouped attention and JAX VAE spatial/temporal behavior validated; original-image GT masks and per-image inverse affine scores differ from original paper video protocol')
 save('protocol.json',protocol);save('status.json',dict(status='loading',pid=os.getpid(),dataset=a.dataset,size=a.size,total=len(ids)))
 for f in [ckpt/f'genception_{a.size}_transformer.npz',ckpt/'vae/diffusion_pytorch_model.safetensors']:
  assert Path(str(f)+'.verified.json').exists(),str(f)+' missing verified download'
 weights=load_file(str(ckpt/f'genception_{a.size}_torch.safetensors'));model=TorchGenCeption(weights,c);del weights
 vae=AutoencoderKLWan.from_pretrained(str(ckpt/'vae'),torch_dtype=torch.bfloat16,local_files_only=True).eval().requires_grad_(False).to('npu:0')
 match_official_jax_vae(vae,temporal=a.frames>1)
 prompt_np=np.load(ckpt/'prompt_embeddings/depth.npy');assert prompt_np.shape[-1]==4096
 if prompt_np.dtype.kind=='V':prompt=torch.from_numpy(prompt_np.view(np.uint16).copy()).view(torch.bfloat16)
 else:prompt=torch.from_numpy(prompt_np.astype('float32')).to(torch.bfloat16)
 if prompt.ndim==2:prompt=prompt[None]
 prompt=prompt.to('npu:0')
 # Execute official NumPy-only depth decoding functions without importing JAX.
 tree=ast.parse((ROOT/'representations4d/genception/utils.py').read_text());nodes=[]
 for n in tree.body:
  if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ['_BANANA_COLORS','_NUM_SEGMENTS'] for t in n.targets):nodes.append(n)
  if isinstance(n,ast.FunctionDef) and n.name in ['rgb_to_depth_robust','colored_depth_to_relative_depth']:nodes.append(n)
 ns={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),'official_depth_decoding','exec'),ns);decode_depth=ns['colored_depth_to_relative_depth']
 rows=[]
 for i,key in enumerate(ids):
  original_index=all_ids.index(key);folder=P/f'sample_{original_index:04d}';folder.mkdir(exist_ok=True)
  if (folder/'metrics.json').exists() and (folder/'depth.npz').exists():
   cached=json.loads((folder/'metrics.json').read_text());assert cached['sample']==key and cached['index']==original_index;rows.append(cached);continue
  src=samples[int(key)];rgb=np.array(Image.open(src['rgb']).convert('RGB'));raw=np.array(Image.open(src['depth']));gt=raw.astype('float32')/1000;h,w=rgb.shape[:2];valid=(raw>0)&np.isfinite(gt)&(gt>.001)&(gt<maximum);assert valid.any()
  inp=(F.interpolate(torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float()/255,size=(H,W),mode='bilinear',align_corners=False)[:,:,None]*2-1).to('npu:0',dtype=torch.bfloat16)
  if a.frames>1:inp=inp.repeat(1,1,a.frames,1,1)
  torch.npu.synchronize();start=time.time()
  with torch.inference_mode():
   z=vae.encode(inp).latent_dist.mode();prediction=model(z,prompt,timestep=0);decoded=vae.decode(prediction).sample
   color=((decoded.float().clamp(-1,1)+1)/2)
   color=(color.mean(2)[0] if a.frames>1 else color[0,:,0]).permute(1,2,0).cpu().numpy();relative_depth=decode_depth(color[None],depth_scaling_factor=.4)[0]
   disp=1/np.maximum(relative_depth,1e-6)
   del z,prediction,decoded
  torch.npu.synchronize();seconds=time.time()-start
  disp=F.interpolate(torch.from_numpy(disp.copy())[None,None].float(),size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy();assert np.isfinite(disp).all()
  fitmask=valid&(disp>0);matrix=np.column_stack([disp[fitmask],np.ones(fitmask.sum())]);scale,shift=np.linalg.lstsq(matrix,1/gt[fitmask],rcond=None)[0];aligned=np.maximum(disp*scale+shift,.001);depth=np.clip(1/aligned,.001,maximum)
  domain=('indoor' if '/indoors/' in key else 'outdoor') if a.dataset=='DIODE' else a.dataset
  row=dict(index=original_index,sample=key,domain=domain,absrel=float(np.mean(abs(depth[valid]-gt[valid])/gt[valid])),delta1=float(np.mean(np.maximum(depth[valid]/gt[valid],gt[valid]/depth[valid])<1.25)),rmse=float(np.sqrt(np.mean((depth[valid]-gt[valid])**2))),seconds=seconds,scale=float(scale),shift=float(shift),valid_fraction=float(valid.mean()))
  if a.frames>1:
   native_depth=F.interpolate(torch.from_numpy(relative_depth.copy())[None,None],size=(h,w),mode='bilinear',align_corners=False)[0,0].numpy();p=native_depth[valid];g=gt[valid];pm=np.median(p);gm=np.median(g);ms=np.median((g-gm+1e-6)/(p-pm+1e-6));mb=np.median(g-ms*p);aligned_native_depth=native_depth*ms+mb
   row.update(native_depth_median_absrel=float(np.mean(abs(aligned_native_depth[valid]-g)/g)),native_depth_median_delta1=float(np.mean(np.maximum(np.maximum(aligned_native_depth[valid],0),g)/(np.minimum(np.maximum(aligned_native_depth[valid],0),g)+1e-6)<1.25)),extreme_inverse_fraction=float((disp[valid]>1e4).mean()))
  (folder/'metrics.json').write_text(json.dumps(row,indent=2));rows.append(row)
  extra={'native_relative_depth':native_depth,'median_aligned_depth':aligned_native_depth} if a.frames>1 else {}
  np.savez_compressed(folder/'depth.npz',predicted_disparity=disp,aligned_depth=depth,valid=valid,**extra)
  if original_index<12 or original_index%50==0 or (a.frames>1 and i<6):
   import matplotlib;matplotlib.use('Agg')
   import matplotlib.pyplot as plt
   v=np.where(valid,1/gt,np.nan);lo,hi=np.nanpercentile(v,[2,98]);fig,axs=plt.subplots(1,4,figsize=(16,3))
   for ax in axs:ax.axis('off')
   axs[0].imshow(rgb);axs[1].imshow(np.ma.masked_where(~valid,v),cmap='magma',vmin=lo,vmax=hi);axs[2].imshow(np.ma.masked_where(~valid,aligned),cmap='magma',vmin=lo,vmax=hi);axs[3].imshow(color)
   for ax,title in zip(axs,['RGB','GT inverse depth',f'GenCeption {a.size} AbsRel {row["absrel"]:.4f}','Raw banana output']):ax.set_title(title)
   fig.tight_layout();fig.savefig(folder/'comparison.jpg',dpi=100);plt.close(fig)
  save('status.json',dict(status='evaluating',pid=os.getpid(),dataset=a.dataset,size=a.size,completed=len(rows),total=len(ids),last=row));print(json.dumps(row),flush=True)
  if len(rows)%10==0:save('results.json',dict(samples=rows))
 save('results.json',dict(samples=rows));domains=['all','indoor','outdoor'] if a.dataset=='DIODE' else ['all'];summary={}
 for d in domains:
  subset=[r for r in rows if d=='all' or r['domain']==d]
  if subset:summary[d]={k:float(np.mean([r[k] for r in subset])) for k in ['absrel','delta1','rmse','seconds']+(['native_depth_median_absrel','native_depth_median_delta1'] if a.frames>1 else [])}
 save('summary.json',summary);save('status.json',dict(status='complete',dataset=a.dataset,size=a.size,samples=len(rows),full=(not a.limit and not a.uniform_count and a.shards==1),shard_complete=True,frames=a.frames,evaluation_protocol_sha256=protocol['evaluation_protocol_sha256'],summary=summary))
except Exception:
 save('status.json',dict(status='failed',pid=os.getpid(),error=traceback.format_exc()));raise
