"""Copy a complete local wheel distribution with RECORD verification, without old launchers."""
import csv,hashlib,base64,json,shutil,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
source=Path(r'C:\Users\LOCAL_USER\AppData\Local\uv\cache\archive-v0\zw_VK3aixIrCZl6N')
destination=root/'.venv/Lib/site-packages'
names=['functorch','torch','torchgen','torch-2.8.0+cu126.dist-info']
for name in names:
    if (destination/name).exists():raise FileExistsError(f'refuse overwrite {name}')
record=source/'torch-2.8.0+cu126.dist-info/RECORD'
rows=list(csv.reader(record.open(encoding='utf-8')));verified=[]
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(8*1024*1024):h.update(block)
    return h.digest()
for relative,encoded,size in rows:
    path=(source/relative).resolve();path.relative_to(source.resolve())
    before=digest(path)
    if encoded:
        algorithm,expected=encoded.split('=',1)
        if algorithm!='sha256' or base64.urlsafe_b64encode(before).decode().rstrip('=')!=expected or path.stat().st_size!=int(size):raise RuntimeError(f'source RECORD mismatch {relative}')
    target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    if digest(target)!=before:raise RuntimeError(f'copy mismatch {relative}')
    verified.append({'path':relative,'bytes':target.stat().st_size,'sha256':before.hex(),'record_verified':bool(encoded)})
result={'source':str(source),'destination':str(destination),'files':verified,'files_count':len(verified),'bytes':sum(x['bytes'] for x in verified),'scope':'verified local RECORD/copy integrity, not independent upstream authenticity; torchrun launchers not generated'}
(root/'evidence/runtime/torch-local-copy-manifest.json').write_text(json.dumps(result,indent=2))
print('verified',result['files_count'],result['bytes'],flush=True)
