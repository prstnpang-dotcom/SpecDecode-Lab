"""One-time explicit recovery, preserves every old transport artifact."""
from pathlib import Path
import hashlib,json,shutil
root=Path(__file__).resolve().parents[1]
prefix=root/'.cache/huggingface/hub/models--EleutherAI--pythia-1.4b/blobs/ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c.5a1801d3.incomplete'
size=prefix.stat().st_size
with prefix.open('rb') as f:
    first=f.read(1048576);f.seek(size-1048576);last=f.read(1048576)
assert first==(root/'.cache/tmp/model-range-test.bin').read_bytes(),'prefix head mismatch'
assert last==(root/'.cache/tmp/model-prefix-tail.bin').read_bytes(),'prefix tail mismatch'
parts=root/'.cache/model-parts/pythia-1.4b';archive=parts/'recovery-01';archive.mkdir()
reused=[]
for i in range(8):
    tail=parts/f'{i}-0.tail';header=(parts/f'{i}-0.headers').read_text().lower();start=2930002184*i//8;end=2930002184*(i+1)//8-1
    assert f'content-range: bytes {start}-{end}/2930002184' in header
    dest=parts/f'{i}.part'
    if dest.exists():raise FileExistsError('existing merged part')
    source=prefix if i==0 else tail
    shutil.copy2(source,dest);reused.append({'part':i,'bytes':dest.stat().st_size,'source':str(source),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
    for suffix in ('tail','headers','log'):
        source=parts/f'{i}-0.{suffix}';target=archive/source.name
        source.resolve().relative_to(root);target.resolve().relative_to(root);shutil.move(source,target)
record={'http_prefix_bytes':size,'first_and_last_1MiB_range_checks':True,'assumption':'HF HTTP sequential write at frozen revision; complete file SHA remains required','xet_21033_byte_fragment_reused':False,'parts':reused}
(root/'evidence/runtime/model-partial-recovery.json').write_text(json.dumps(record,indent=2));print('recovered',sum(x['bytes'] for x in reused))
