"""C audit of stopped observation: no performance summary or GPU."""
import json,hashlib,sys,random
from pathlib import Path
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root/'scripts'))
from validate_pilot import load_verified_pilot
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
obs=root/'results/pilot-v35-observation-01';cal=root/'results/pilot-v35-calibration-01'
out=root/'docs/reviews/v3/observation-failure-audit';out.mkdir(exist_ok=False)
try:load_verified_pilot(cal,obs,out)
except ValueError as error:rejection=str(error)
else:raise AssertionError('stopped observation incorrectly accepted')
rows=[json.loads(line) for line in (obs/'runs.jsonl').read_text().splitlines()]
baseline=next(r for r in rows if r['method']=='AR');differences={}
for row in rows:
    differences[row['method']]={'first_mismatch_1_based':next((i+1 for i,(a,b) in enumerate(zip(baseline['output_ids'],row['output_ids'])) if a!=b),None),'output_ids':row['output_ids'],'raw_finite':row['raw_logits_all_finite'],'mask_valid':row['binary_attention_mask_valid'],'error':row['error']}
freeze=read(root/'evidence/freezes/pilot-20261129T155707527008Z/manifest.json')
rng=random.Random(1730);order=['AR','FIXED_K4','HF_DYNAMIC','GLOBAL','BUCKET'];rng.shuffle(order)
checks={'exact_first_block':len(rows)==5 and all(r['source_id']=='O-S-P1' and r['repeat']==0 for r in rows),'order_frozen':[r['method'] for r in rows]==order,'failure_raw_matches':read(obs/'failure.json')['rows']==rows,'no_completion':not (obs/'completion.json').exists(),'config_equal':read(obs/'config.json')==read(cal/'config.json'),'freeze_unchanged':all(sha(root/f['path'])==f['sha256'] for f in freeze['files']),'strict_audit_rejected':bool(rejection),'no_plots':not list(out.glob('*.png')) and not list(out.glob('*.pdf'))}
report={'scope':'stopped observation correctness audit; no speed estimates','checks':checks,'passed_audit':all(checks.values()),'strict_rejection':rejection,'outputs':differences,'recorded_row_exceptions':sum(bool(r['error']) for r in rows),'paired_blocks_checked':1,'paired_blocks_failed':1,'unexecuted_planned_requests':75,'hashes':{p.name:sha(p) for p in obs.iterdir() if p.is_file()}}
(out/'independent-findings.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2));assert all(checks.values())
