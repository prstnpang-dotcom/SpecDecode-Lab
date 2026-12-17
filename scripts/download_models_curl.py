"""Bounded, observable official-HTTP range recovery after hub transports stalled."""
import concurrent.futures,subprocess,json,hashlib,time,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from specdecode_lab.runner import MODELS
from huggingface_hub import snapshot_download
specs=[(2930002184,'ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c'),(374998696,'29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270')]
results=[]
for (model,revision),(size,expected) in zip(MODELS,specs):
    url=f'https://huggingface.co/{model}/resolve/{revision}/model.safetensors'
    parts=root/'.cache/model-parts'/model.split('/')[-1];parts.mkdir(parents=True,exist_ok=True)
    def download(i):
        start=size*i//8;end=size*(i+1)//8-1;p=parts/f'{i}.part'
        for attempt in range(2):
            offset=p.stat().st_size if p.exists() else 0
            if offset==end-start+1:return p
            tail=parts/f'{i}-{attempt}.tail';headers=parts/f'{i}-{attempt}.headers';log=parts/f'{i}-{attempt}.log'
            with log.open('w') as f:
                result=subprocess.run(['curl.exe','-L','--fail','--range',f'{start+offset}-{end}','--connect-timeout','30','--speed-time','60','--speed-limit','1024','--max-time','3600','-D',str(headers),'-o',str(tail),url],stdout=f,stderr=f)
            if f'content-range: bytes {start+offset}-{end}/{size}' not in headers.read_text().lower():raise RuntimeError(f'bad HTTP range {i}')
            with p.open('ab') as out,tail.open('rb') as incoming:
                while block:=incoming.read(8*1024*1024):out.write(block)
            if result.returncode==0 and p.stat().st_size==end-start+1:return p
            print('partial retained',model,i,attempt,p.stat().st_size,flush=True)
        raise RuntimeError(f'two attempts exhausted {model} part {i}')
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:pieces=list(executor.map(download,range(8)))
    snapshot=Path(snapshot_download(model,revision=revision,allow_patterns=['config.json','generation_config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json'],max_workers=2))
    dest=snapshot/'model.safetensors'
    if dest.exists():raise FileExistsError('refuse replacing existing weights')
    h=hashlib.sha256()
    with dest.open('wb') as out:
        for p in pieces:
            with p.open('rb') as f:
                while block:=f.read(8*1024*1024):h.update(block);out.write(block)
    if h.hexdigest()!=expected:raise RuntimeError('official model weight SHA mismatch')
    results.append({'model':model,'revision':revision,'path':str(snapshot),'weight_sha256':expected,'bytes':dest.stat().st_size,'transport':'official HF resolve HTTP206 ranges after hub transport stalls'})
    (root/'evidence/runtime/model-verification.json').write_text(json.dumps(results,indent=2));print('verified',model,flush=True)
