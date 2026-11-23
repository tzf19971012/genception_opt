from pathlib import Path
import ast,hashlib,json,types,sys,time,os
import torch,torch_npu
from transformers import AutoModelForCausalLM,AutoTokenizer
P=Path('/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_p8_t500_chi_aug_20261118')
S=Path('/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117')
OFF=Path('/mnt/sfs_turbo/t00845730/PiD')
def status(phase,**kw):
 (P/'text_preparation_status.json').write_text(json.dumps(dict(phase=phase,pid=os.getpid(),**kw),indent=2));print(phase,kw,flush=True)
torch.set_num_threads(4);torch.npu.set_device(0);torch.npu.set_compile_mode(jit_compile=False)
status('loading_local_gemma')
old=torch.load(S/'fixed_depth_prompt.pt',map_location='cpu',weights_only=True);prompt=old['prompt']
assert prompt=='A depth map of the scene.'
tok=AutoTokenizer.from_pretrained(S/'text_encoder',local_files_only=True,use_fast=False);tok.padding_side='right'
encoder=AutoModelForCausalLM.from_pretrained(S/'text_encoder',local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').get_decoder().to('npu:0').eval().requires_grad_(False)
config_source=OFF/'pid/_src/configs/pid/experiment_2kto4k_v1pt5/shared_config.py'
chi=next(ast.literal_eval(node.value) for node in ast.parse(config_source.read_text()).body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_CHI_PROMPT' for t in node.targets))
chi='\n'.join(chi)
model_source=OFF/'pid/_src/models/pixeldit_model.py'
module_ast=ast.parse(model_source.read_text())
klass=next(node for node in module_ast.body if isinstance(node,ast.ClassDef) and node.name=='PixelDiTModel')
method=next(node for node in klass.body if isinstance(node,ast.FunctionDef) and node.name=='_encode_text_raw')
# Execute the official implementation. Only its device literal is ported to NPU.
class DevicePort(ast.NodeTransformer):
 def visit_Constant(self,node):return ast.copy_location(ast.Constant('npu:0'),node) if node.value=='cuda' else node
method=DevicePort().visit(method);ast.fix_missing_locations(method)
namespace={'torch':torch,'Tensor':torch.Tensor}
exec(compile(ast.Module(body=[method],type_ignores=[]),str(model_source),'exec'),namespace)
proxy=types.SimpleNamespace(tokenizer=tok,text_encoder=encoder,config=types.SimpleNamespace(model_max_length=300),_chi_prompt_str=chi,_num_chi_tokens=len(tok.encode(chi)))
encode=types.MethodType(namespace['_encode_text_raw'],proxy)
status('encoding_fixed_prompt')
with torch.no_grad():embedding,mask=encode([prompt])
embedding=embedding.cpu();mask=mask.cpu()
assert embedding.shape==(1,300,2304) and mask.shape==(1,300) and torch.isfinite(embedding).all() and mask.bool().any()
payload=dict(embedding=embedding,mask=mask,prompt=prompt,encoder_revision=old['encoder_revision'],protocol='official_CHI_BOS_plus_last299_fixed300',chi_prompt=chi,pixeldit_model_source_sha256=hashlib.sha256(model_source.read_bytes()).hexdigest(),chi_config_source_sha256=hashlib.sha256(config_source.read_bytes()).hexdigest(),device_only_port='cuda -> npu:0; no changes to official text preprocessing')
q=P/'fixed_depth_prompt_chi300.tmp';torch.save(payload,q);q.replace(P/'fixed_depth_prompt_chi300.pt')
proof=dict(passed=True,prompt=prompt,prompt_unchanged=True,shape=list(embedding.shape),mask_shape=list(mask.shape),valid_tokens=int(mask.sum()),preserve_all300_features_for_PiD=True,old_embedding_shape=list(old['embedding'].shape),finite=True,official_method_source=str(model_source),official_method_sha256=payload['pixeldit_model_source_sha256'],cache_sha256=hashlib.sha256((P/'fixed_depth_prompt_chi300.pt').read_bytes()).hexdigest())
(P/'text_cache_acceptance.json').write_text(json.dumps(proof,indent=2));status('complete',**proof)
