"""Pinned public encoder used by official PiD; no credentials are printed."""
import hashlib,json,ssl,time,urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import certifi
ROOT=Path('/mnt/sfs_turbo/DVD/experiments/dvd_dino_pid_decoder_20261117')
TARGET=ROOT/'text_encoder';TARGET.mkdir(exist_ok=True)
REPO='Efficient-Large-Model/gemma-2-2b-it'
ctx=ssl.create_default_context(cafile=certifi.where())
def read(url):
    return urllib.request.urlopen(url,context=ctx,timeout=90)
def save_status(value):
    p=ROOT/'text_download_status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(value,indent=2));q.replace(p)
try:
    with read('https://hf-mirror.com/api/models/'+REPO+'?blobs=true') as f:metadata=json.load(f)
    rev=metadata['sha'];rows=[]
    for row in metadata['siblings']:
        name=row['rfilename']
        if name.endswith('.safetensors') or name in ('config.json','generation_config.json','tokenizer.json','tokenizer.model','tokenizer_config.json','special_tokens_map.json','model.safetensors.index.json','added_tokens.json'):
            rows.append(row)
    if not rows or not any(r['rfilename'].endswith('.safetensors') for r in rows):raise ValueError('missing encoder weights')
    (ROOT/'text_encoder_manifest.json').write_text(json.dumps(dict(repo=REPO,revision=rev,files=rows),indent=2))
    save_status(dict(status='downloading',repo=REPO,revision=rev,files=len(rows)))
    def download(row):
        name=row['rfilename'];dest=TARGET/name;dest.parent.mkdir(parents=True,exist_ok=True)
        expected=row.get('lfs',{}).get('sha256')
        for attempt in range(4):
            try:
                if not dest.exists():
                    part=dest.with_suffix(dest.suffix+'.incomplete')
                    with read('https://hf-mirror.com/'+REPO+'/resolve/'+rev+'/'+name) as src,part.open('wb') as out:
                        while True:
                            block=src.read(8*1024**2)
                            if not block:break
                            out.write(block)
                    part.replace(dest)
                if expected:
                    digest=hashlib.sha256()
                    with dest.open('rb') as stream:
                        for block in iter(lambda:stream.read(16*1024**2),b''):digest.update(block)
                    if digest.hexdigest()!=expected:raise ValueError('SHA256 mismatch: '+name)
                return dict(file=name,bytes=dest.stat().st_size,sha256_verified=bool(expected))
            except Exception:
                if attempt==3:raise
                time.sleep(3)
    with ThreadPoolExecutor(max_workers=4) as pool:receipt=list(pool.map(download,rows))
    save_status(dict(status='complete',repo=REPO,revision=rev,files=receipt))
except Exception as error:
    save_status(dict(status='failed',error_type=type(error).__name__));raise
