"""Download only frozen safetensors and configuration; never duplicate pickle weights."""
import os,sys,json,hashlib,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from specdecode_lab.runner import MODELS
from huggingface_hub import snapshot_download
expected=['ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c','29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270']
results=[]
for (name,rev),sha in zip(MODELS,expected):
    started=time.perf_counter()
    path=Path(snapshot_download(name,revision=rev,allow_patterns=['model.safetensors','config.json','generation_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json'],max_workers=2))
    h=hashlib.sha256()
    with (path/'model.safetensors').open('rb') as f:
        while block:=f.read(8*1024*1024):h.update(block)
    if h.hexdigest()!=sha:raise RuntimeError(f'weight SHA mismatch {name}')
    results.append({'model':name,'revision':rev,'path':str(path),'weight_sha256':sha,'bytes':(path/'model.safetensors').stat().st_size,'download_and_verify_seconds':time.perf_counter()-started})
    (root/'evidence/runtime/model-verification.json').write_text(json.dumps(results,indent=2))
    print('verified',name,flush=True)
