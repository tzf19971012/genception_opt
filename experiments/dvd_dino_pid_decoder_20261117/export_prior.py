import argparse,json
from pathlib import Path
import torch
ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
p=torch.load(a.source,map_location='cpu',weights_only=False,mmap=True)
state={k:v.detach().cpu().contiguous() for k,v in p['trainable'].items()}
target=Path(a.output);tmp=target.with_suffix('.tmp')
torch.save(dict(step=p['step'],trainable=state,original_source=a.source),tmp);tmp.replace(target)
print(json.dumps(dict(step=p['step'],tensors=len(state),bytes=target.stat().st_size)),flush=True)
