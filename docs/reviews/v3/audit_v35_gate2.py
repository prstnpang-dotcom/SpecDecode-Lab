"""C read-only CPU audit of final v3.5 evidence; no GPU or benchmark."""
import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[3]
read=lambda p:json.loads((root/p).read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256((root/p).read_bytes()).hexdigest()
full_path='evidence/verification/repaired-model-20261129T155445911864Z/result.json'
smoke_path='evidence/verification/cli-v35-smoke-20261129/smoke.json'
full=read(full_path);smoke=read(smoke_path)
freeze=Path((root/'evidence/runtime/latest-pilot-freeze.txt').read_text().strip())
snapshot=json.loads((freeze/'manifest.json').read_text())
checks={}
checks['frozen_files_unchanged']=all(sha(x['path'])==x['sha256'] for x in snapshot['files'])
checks['full_source_snapshot_unchanged']=all(sha(x['path'])==x['sha256'] for x in read('evidence/verification/repaired-model-20261129T155445911864Z/code-snapshot.json'))
h=hashlib.sha256()
for p in sorted((root/'src/specdecode_lab').glob('*.py')):h.update(p.name.encode()+p.read_bytes())
checks['config_binding']=full['config']==smoke['config']==json.loads((freeze/'config.json').read_text()) and h.hexdigest()==full['config']['code_hash']
checks['initial_logits_finite']=all(x['finite']==x['total'] and x['total']>0 for p in full['prompts'] for x in p['initial_logits'])
rows=[r for p in full['prompts'] for r in p['rows']]
checks['five_methods_exact_actual_16']=all(len(p['rows'])==5 and all(r['output_tokens']==len(r['output_ids'])==16 and r['output_ids']==p['rows'][0]['output_ids'] and not r['error'] for r in p['rows']) for p in full['prompts'])
checks['finite_and_mask_all_rows']=all(r['raw_logits_all_finite'] is True and r['binary_attention_mask_valid'] is True for r in rows)
checks['real_cached_q1_all_rows']=all(any(c['q_len']==1 and c['past_length']>0 for c in r['cache_trace']) for r in rows)
steps=[s for r in rows for s in r['acceptance']]
checks['acceptance_and_rejection']=any(s['accepted']>0 for s in steps) and any(s['accepted']<s['proposed'] for s in steps)
checks['same_path_failure_recovery']=all(not i['baseline']['error'] and i['bad']['error'] and i['bad']['raw_logits_all_finite'] is False and not i['recovery']['error'] and i['baseline']['method']==i['bad']['method']==i['recovery']['method'] and i['baseline']['output_ids']==i['recovery']['output_ids'] and i['baseline']['forward_counts']==i['recovery']['forward_counts'] for i in full['injections'])
checks['smoke_actual8_min0']=all(not r['error'] and r['output_tokens']==len(r['output_ids'])==8 and r['min_new_tokens']==0 and r['output_ids']==smoke['rows'][0]['output_ids'] for r in smoke['rows'])
checks['smoke_actual1']=all(not r['error'] and len(r['output_ids'])==r['output_tokens']==1 and r['output_ids']==smoke['one_token'][0]['output_ids'] for r in smoke['one_token'])
checks['smoke_forced_eos']=all(not r['error'] and r['output_ids']==[0] for r in smoke['forced_eos'])
checks['smoke_recovery']=bool(smoke['failure']['error']) and not smoke['recovery']['error'] and smoke['recovery']['output_ids']==smoke['rows'][0]['output_ids']
checks['smoke_flags']=all(r['raw_logits_all_finite'] is True and r['binary_attention_mask_valid'] is True for r in smoke['rows']+smoke['one_token']+smoke['forced_eos']+[smoke['recovery']])
checks['cpu_actual_pass']=read('evidence/verification/cpu-v35/result.json')['all_passed'] and all(x['actual_exit']==x['expected_exit'] for x in read('evidence/verification/cpu-v35/result.json')['checks'])
seconds=sum(r['seconds'] for r in read('evidence/runtime/gpu-budget.json'))
checks['budget_remaining']=seconds<2700
evidence=[full_path,smoke_path,'evidence/verification/repaired-model-20261129T155445911864Z/code-snapshot.json','evidence/verification/fp32-operator-20261129T155417977953Z/result.json','evidence/verification/cpu-v35/result.json','evidence/verification/analysis-guards-v35.json','scripts/verify_repaired_model.py','scripts/verify_fp32_attention.py','.agents/skills/verify-specdecode-lab/SKILL.md']
report={'scope':'C independent CPU raw-evidence audit; no GPU rerun; not performance','checks':checks,'passed':all(checks.values()),'code_hash':h.hexdigest(),'freeze':str(freeze),'freeze_manifest_sha256':hashlib.sha256((freeze/'manifest.json').read_bytes()).hexdigest(),'frozen_files':snapshot['files'],'evidence':[{'path':p,'sha256':sha(p)} for p in evidence],'gpu_seconds_so_far':seconds,'gpu_seconds_remaining':2700-seconds}
out=root/'docs/reviews/v3/gate2-v35-independent-audit.json'
if out.exists():raise FileExistsError(out)
out.write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({'checks':checks,'passed':report['passed'],'code_hash':h.hexdigest(),'gpu_seconds_remaining':2700-seconds},indent=2))
assert report['passed']
