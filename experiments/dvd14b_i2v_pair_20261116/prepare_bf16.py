import os,json,hashlib,struct,time
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
root=Path(__file__).resolve().parent;plan=json.loads((root/'plan.json').read_text())
src=Path(plan['base_model']);out=Path(plan['bf16_model']);out.mkdir(parents=True,exist_ok=True)
idx=json.loads((src/'diffusion_pytorch_model.safetensors.index.json').read_text())
checks=[]
for name in sorted(set(idx['weight_map'].values())):
    dest=out/name
    if not dest.exists():
        sd=load_file(str(src/name),device='cpu');sd={k:v.to(torch.bfloat16) for k,v in sd.items()}
        tmp=dest.with_suffix('.tmp');save_file(sd,str(tmp));tmp.replace(dest);del sd
    with dest.open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0];head=json.loads(f.read(size))
    assert all(v['dtype']=='BF16' for k,v in head.items() if k!='__metadata__')
    assert dest.stat().st_size==8+size+max(v['data_offsets'][1] for k,v in head.items() if k!='__metadata__')
    checks.append(dict(file=name,bytes=dest.stat().st_size))
    print(json.dumps(dict(status='converted',**checks[-1])),flush=True)
idx['metadata']['total_size']=sum(v['bytes'] for v in checks)
(out/'diffusion_pytorch_model.safetensors.index.json').write_text(json.dumps(idx,indent=2))
(out/'config.json').write_text((src/'config.json').read_text())
(root/'bf16_ready.json').write_text(json.dumps(dict(status='complete',time=time.time(),conversion='FP32 pretrained tensors cast to BF16; no fine-tuning or architectural changes',files=checks),indent=2))
