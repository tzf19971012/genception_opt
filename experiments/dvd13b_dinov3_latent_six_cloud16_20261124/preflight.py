from pathlib import Path
import json,hashlib,torch,torch_npu
from transformers import DINOv3ViTModel
p=Path(__file__).resolve().parent;plan=json.loads((p/'plan.json').read_text());torch.set_num_threads(4)
for n,h in plan['files_sha256'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
assert torch.npu.device_count()==16
assert json.loads((Path(plan['new_data'])/'acceptance.json').read_text())['status']=='complete'
w=Path(plan['dino_weights']);h=hashlib.sha256()
with (w/'model.safetensors').open('rb') as f:
 for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
assert h.hexdigest()==plan['dino_weight_sha256']
m,info=DINOv3ViTModel.from_pretrained(w,local_files_only=True,attn_implementation='eager',output_loading_info=True)
assert not any(info.values()),info
assert m.config.patch_size==16 and m.config.hidden_size==1024 and m.config.num_register_tokens==4
with torch.no_grad():y=m(torch.zeros(1,3,32,64)).last_hidden_state[:,5:]
assert y.shape==(1,8,1024) and torch.isfinite(y).all()
(p/'preflight_acceptance.json').write_text(json.dumps(dict(passed=True,npus=16,dino_loading=info,patch_shape=list(y.shape),global_batch=16,pixel_loss=False,frozen_dino=True,frozen_vae=True),indent=2))
print('DINOv3_16NPU_PREFLIGHT_PASSED',flush=True)
