"""C independent CPU audit of retained real-model smoke, code freeze, and weight hashes."""
from pathlib import Path
import json, hashlib
root=Path(__file__).resolve().parents[3]
attempt=root/'evidence/runtime/setup-20261129T130541846589Z'
report=json.loads((attempt/'smoke/smoke.json').read_text())
config=json.loads((attempt/'smoke/config.json').read_text())
snapshot=json.loads((attempt/'pre-gate2-snapshot.json').read_text())
issues=[]
for entry in snapshot:
    if hashlib.sha256((root/entry['path']).read_bytes()).hexdigest()!=entry['sha256']:
        issues.append('changed snapshot: '+entry['path'])
code=hashlib.sha256()
for path in sorted((root/'src/specdecode_lab').glob('*.py')):code.update(path.name.encode()+path.read_bytes())
assert code.hexdigest()==config['code_hash']
assert report['config']==config
checks={}
rows=report['rows'];one=report['one_token'];eos=report['forced_eos']
checks['8_token_ids_equal']=all(not r['error'] and r['output_ids']==rows[0]['output_ids'] and r['output_tokens']==8 for r in rows)
checks['1_token_ids_equal']=all(not r['error'] and r['output_ids']==one[0]['output_ids'] and r['output_tokens']==1 for r in one)
checks['forced_eos_exact']=all(not r['error'] and r['output_ids']==[0] for r in eos)
checks['failure_retained']='missing or invalid policy' in report['failure']['error']
checks['post_failure_recovery']=not report['recovery']['error'] and report['recovery']['output_ids']==rows[0]['output_ids']
checks['fixed_config']=rows[1]['assistant_config_after']['num_assistant_tokens']==4 and rows[1]['assistant_config_after']['assistant_confidence_threshold']==0
checks['dynamic_config']=rows[2]['assistant_config_after']['num_assistant_tokens']==20 and rows[2]['assistant_config_after']['assistant_confidence_threshold']==.4
weights=[]
for entry in json.loads((root/'evidence/runtime/model-verification.json').read_text()):
    path=Path(entry['path'])/'model.safetensors';digest=hashlib.sha256()
    with path.open('rb') as stream:
        while chunk:=stream.read(8*1024*1024):digest.update(chunk)
    actual=digest.hexdigest()
    assert actual==entry['weight_sha256'] and path.stat().st_size==entry['bytes']
    weights.append({'model':entry['model'],'revision':entry['revision'],'sha256':actual,'bytes':path.stat().st_size})
checks['frozen_snapshot_unchanged']=not issues
checks['two_weights_independently_hashed']=len(weights)==2
output={'scope':'C CPU evidence audit; no GPU execution or speed conclusion','checks':checks,'issues':issues,
        'actual_8_token_ids':rows[0]['output_ids'],'actual_1_token_ids':one[0]['output_ids'],
        'code_hash':code.hexdigest(),'config_fingerprint':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
        'manifest_sha256':hashlib.sha256((root/'data/manifest.json').read_bytes()).hexdigest(),
        'peak_request_allocated':max(r['peak_allocated'] for r in rows+one+eos+[report['recovery']]),'weights':weights,
        'source_smoke_sha256':hashlib.sha256((attempt/'smoke/smoke.json').read_bytes()).hexdigest(),'passed':all(checks.values())}
dest=root/'docs/reviews/v3/independent-real-smoke-audit-20261129.json'
if dest.exists():raise FileExistsError('preserve prior evidence')
dest.write_text(json.dumps(output,indent=2))
print(json.dumps(output))
