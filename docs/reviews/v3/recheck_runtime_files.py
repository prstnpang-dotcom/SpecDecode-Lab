"""Independent C read-only installed-file audit; never imports torch or uses GPU."""
import base64, csv, hashlib, json, time
from pathlib import Path

root = Path(__file__).resolve().parents[3]
destination = root / '.venv/Lib/site-packages'
record = destination / 'torch-2.8.0+cu126.dist-info/RECORD'
author = json.loads((root/'evidence/runtime/torch-local-copy-manifest.json').read_text())
author_index = {r['path']: r for r in author['files']}
start = time.perf_counter()
issues, entries = [], []
for name, digest, size in csv.reader(record.open(newline='', encoding='utf-8')):
    target = (destination/name).resolve()
    if not target.is_relative_to(destination.resolve()):
        issues.append([name, 'outside destination']); continue
    if not target.is_file():
        issues.append([name, 'missing']); continue
    sha = hashlib.sha256()
    with target.open('rb') as stream:
        while chunk := stream.read(1024*1024): sha.update(chunk)
    actual = sha.hexdigest()
    actual_size = target.stat().st_size
    if digest:
        algorithm, expected = digest.split('=', 1)
        encoded = base64.urlsafe_b64encode(sha.digest()).decode().rstrip('=')
        if algorithm != 'sha256' or encoded != expected or actual_size != int(size):
            issues.append([name, 'RECORD mismatch'])
    saved = author_index.get(name)
    if not saved or saved['sha256'] != actual or saved['bytes'] != actual_size:
        issues.append([name, 'author manifest mismatch'])
    entries.append({'path': name, 'sha256': actual, 'bytes': actual_size})
result = {'scope': 'C independent CPU file audit; no torch import or GPU',
          'records_checked': len(entries), 'issues': issues,
          'seconds': time.perf_counter()-start, 'passed': not issues,
          'record_sha256': hashlib.sha256(record.read_bytes()).hexdigest(),
          'author_manifest_sha256': hashlib.sha256((root/'evidence/runtime/torch-local-copy-manifest.json').read_bytes()).hexdigest(),
          'files': entries}
(root/'docs/reviews/v3/runtime-files-independent.json').write_text(json.dumps(result, indent=2))
print(json.dumps({k:v for k,v in result.items() if k != 'files'}))
raise SystemExit(0 if result['passed'] else 1)
