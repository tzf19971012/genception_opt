"""Cache one actual fixed Gemma2 prompt; tokenizer via public ModelScope mirror."""
import json,ssl,urllib.request,hashlib,concurrent.futures
from pathlib import Path
import certifi
ROOT=Path(__file__).resolve().parent;TARGET=ROOT/'text_encoder'
ctx=ssl.create_default_context(cafile=certifi.where())
base='https://modelscope.cn/models/LLM-Research/gemma-2-2b-it/resolve/master/'
files=['config.json','tokenizer.model','tokenizer_config.json','special_tokens_map.json']
def fetch(name):
    dest=TARGET/name
    if not dest.exists():
        for attempt in range(3):
            try:
                with urllib.request.urlopen(base+name,context=ctx,timeout=30) as f:body=f.read()
                dest.write_bytes(body);break
            except Exception:
                if attempt==2:raise
    return dict(file=name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),bytes=dest.stat().st_size)
with concurrent.futures.ThreadPoolExecutor(4) as pool:receipts=list(pool.map(fetch,files))
config=json.loads((TARGET/'config.json').read_text())
for k,v in dict(hidden_size=2304,intermediate_size=9216,num_hidden_layers=26,num_attention_heads=8,num_key_value_heads=4,head_dim=256,vocab_size=256000).items():
    if config[k]!=v:raise ValueError('encoder mirror config differs: '+k)
(ROOT/'text_tokenizer_provenance.json').write_text(json.dumps(dict(source=base,files=receipts,config_architecture_verified=True),indent=2))
import time
for attempt in range(600):
    if (TARGET/"model-00001-of-00002.safetensors").exists():break
    time.sleep(2)
else:raise TimeoutError("encoder weights still incomplete")
import torch,torch_npu
from transformers import AutoModelForCausalLM,AutoTokenizer
from safetensors import safe_open
weight_map={}
for p in sorted(TARGET.glob('model-*.safetensors')):
    with safe_open(p,framework='pt',device='cpu') as stream:
        for key in stream.keys():
            if key in weight_map:raise ValueError('duplicate checkpoint tensor')
            weight_map[key]=p.name
if not any(name.endswith('00001-of-00002.safetensors') for name in weight_map.values()):raise ValueError('encoder download unfinished')
(TARGET/'model.safetensors.index.json').write_text(json.dumps(dict(metadata={},weight_map=weight_map)))
torch.set_num_threads(4);torch.npu.set_device(0);torch.npu.set_compile_mode(jit_compile=False)
tokenizer=AutoTokenizer.from_pretrained(TARGET,local_files_only=True,use_fast=False);tokenizer.padding_side='right'
prompt='A depth map of the scene.'
tokens=tokenizer([prompt],return_tensors='pt',truncation=True,max_length=300).to('npu:0')
encoder=AutoModelForCausalLM.from_pretrained(TARGET,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager').get_decoder().to('npu:0').eval().requires_grad_(False)
with torch.no_grad():embedding=encoder(input_ids=tokens['input_ids'],attention_mask=tokens['attention_mask'],use_cache=False)[0].cpu()
if embedding.shape[-1]!=2304 or not torch.isfinite(embedding).all():raise ValueError('bad prompt encoding')
payload=dict(embedding=embedding,mask=tokens['attention_mask'].cpu(),prompt=prompt,encoder_revision='569d9809d0c8b6722d4d31b5a77a2ec7a400650a',tokenizer_provenance=str(ROOT/'text_tokenizer_provenance.json'))
torch.save(payload,ROOT/'fixed_depth_prompt.pt')
(ROOT/'text_cache_acceptance.json').write_text(json.dumps(dict(status='passed',prompt=prompt,shape=list(embedding.shape),finite=True),indent=2));print('FIXED_PROMPT_READY',embedding.shape,flush=True)
