from pathlib import Path
import concurrent.futures,urllib.request,hashlib,re,json,time,subprocess
root=Path(__file__).resolve().parents[1]
url='https://download-r2.pytorch.org/whl/cu126/torch-2.9.1%2Bcu126-cp312-cp312-win_amd64.whl'
size=2584508946
expected='f2f1c68c7957ed8b6b56fc450482eb3fa53947fb74838b03834a1760451cf60f'
parts=root/'.cache/wheels/torch-parts';parts.mkdir(exist_ok=True)
def download(i):
    start=size*i//8;end=size*(i+1)//8-1;p=parts/str(i)
    for retry in range(3):
        offset=p.stat().st_size if p.exists() else 0
        if offset==end-start+1:return p
        try:
            tail=parts/f'{i}.tail'
            headers=parts/f'{i}.headers';log=parts/f'{i}.log'
            with log.open('w') as stream:
                result=subprocess.run(['curl.exe','--fail','-L','--range',f'{start+offset}-{end}','--connect-timeout','30','--max-time','3600','-D',str(headers),'-o',str(tail),url],stdout=stream,stderr=stream)
            if f'content-range: bytes {start+offset}-{end}/{size}' not in headers.read_text().lower():raise RuntimeError('range response mismatch')
            with p.open('ab') as dest,tail.open('rb') as source:
                while data:=source.read(1024*1024):dest.write(data)
            if result.returncode:raise RuntimeError(f'curl failed {result.returncode}; retained partial')
            if p.stat().st_size!=end-start+1:raise RuntimeError('short part')
            print('part complete',i,flush=True);return p
        except Exception:
            if retry==2:raise
            time.sleep(1)
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:pieces=list(pool.map(download,range(8)))
output=root/'.cache/wheels/torch-2.9.1+cu126-cp312-cp312-win_amd64.whl'
h=hashlib.sha256()
with output.open('wb') as f:
    for p in pieces:
        with p.open('rb') as source:
            while data:=source.read(1024*1024):h.update(data);f.write(data)
actual=h.hexdigest()
(root/'logs/setup/torch-wheel-verification.json').write_text(json.dumps({'url':url,'official_sha256':expected,'actual_sha256':actual,'bytes':output.stat().st_size,'matches':actual==expected},indent=2))
if actual!=expected:raise RuntimeError('SHA mismatch')
print('verified',actual,flush=True)
