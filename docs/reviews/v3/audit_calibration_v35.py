"""C independent CPU checkpoint before observation; no tuning or GPU."""
import json,hashlib,sys,random,math
from pathlib import Path
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root/'scripts'))
from validate_pilot import validate_rows,audit_run
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
cal=root/'results/pilot-v35-calibration-01';freeze=root/'evidence/freezes/pilot-20261129T155707527008Z'
manifest=read(root/'data/manifest.json');prompts={p['id']:p for p in manifest if p['role']=='calibration'}
config=read(cal/'config.json');policy=read(cal/'policy.json');meta=read(cal/'metadata.json')
rows,audit=audit_run(cal,16);checks={}
checks['complete_no_failures']=len(rows)==16 and not audit['failure_files'] and not audit['parse_errors'] and audit['recorded_failed_requests']==0 and read(cal/'completion.json')=={'ended_utc':'2026-11-29T15:59:45.168166+00:00','status':'complete','row_count':16}
checks['freeze_unchanged']=all(sha(root/f['path'])==f['sha256'] for f in read(freeze/'manifest.json')['files'])
checks['config_exact']=config==read(freeze/'config.json')==meta['config']
checks['data_exact']=policy['data_hash']==meta['data_hash']==sha(root/'data/manifest.json')
validate_rows(rows,prompts,('AR','FIXED_K4'),policy,config,policy['data_hash']);checks['strict_rows_pass']=True
rng=random.Random(1729);expected=[]
for sid in prompts:
    for repeat in (0,1):
        order=['AR','FIXED_K4'];rng.shuffle(order)
        expected.extend((sid,repeat,m,i) for i,m in enumerate(order))
checks['randomized_order_exact']=[(r['source_id'],r['repeat'],r['method'],r['order_index']) for r in rows]==expected
checks['run_ids_exact']=policy['calibration_run_ids']==[f"{r['source_id']}:{r['repeat']}:{r['method']}" for r in rows]
independent={}
for name,selected in [('GLOBAL',rows),('short',[r for r in rows if r['input_tokens']==32]),('long',[r for r in rows if r['input_tokens']==96])]:
    sources=sorted({r['source_id'] for r in selected});idx={(r['source_id'],r['repeat'],r['method']):r for r in selected}
    costs=[]
    for repeat in (0,1,None):
        costs.append({m:sum(r['seconds'] for r in selected if r['method']==m and (repeat is None or r['repeat']==repeat))/sum(r['output_tokens'] for r in selected if r['method']==m and (repeat is None or r['repeat']==repeat)) for m in ('AR','FIXED_K4')})
    diff={s:[idx[s,t,'AR']['seconds']-idx[s,t,'FIXED_K4']['seconds'] for t in (0,1)] for s in sources}
    sign=lambda n:(n>0)-(n<0)
    reversals={s:sign(d[0])!=sign(d[1]) for s,d in diff.items()};reversal=any(reversals.values())
    confident=not reversal and all(c['FIXED_K4']<=.95*c['AR'] for c in costs)
    actual=policy['GLOBAL'] if name=='GLOBAL' else policy['BUCKET'][name]
    checks['policy_'+name]=actual['selected']==('FIXED_K4' if confident else 'AR') and actual['uncertain']==(not confident) and actual['rank_reversal']==reversal and actual['costs_by_repeat_and_pooled']==costs and actual['source_ids']==sources
    independent[name]={'selected':actual['selected'],'uncertain':actual['uncertain'],'source_repeat_difference_seconds':diff,'rank_reversals':reversals,'costs':costs}
cost=policy['cost'];fits=policy['fit_seconds'];serial=read(cal/'serialization.json')['seconds']
checks['cost_valid']=all(math.isfinite(x) and x>=0 for x in list(cost.values())+list(fits.values())+[serial]) and cost['total_fit_seconds']>=sum(fits.values()) and cost['acquisition_seconds']==meta['acquisition_seconds']>=sum(r['seconds'] for r in rows) and cost['warmup_seconds']==meta['warmup_seconds'] and math.isclose(cost['inclusive_seconds_before_serialization'],cost['acquisition_seconds']+cost['warmup_seconds']+cost['total_fit_seconds'],abs_tol=1e-12)
checks['metadata_count_mode']=meta['row_count']==16 and meta['mode']=='calibrate'
warm=read(cal/'warmup.json');checks['warmup_correct']=all(not r['error'] and r['raw_logits_all_finite'] is True and r['binary_attention_mask_valid'] is True and r['output_ids']==warm[0]['output_ids'] for r in warm)
remaining=2700-sum(r['seconds'] for r in read(root/'evidence/runtime/gpu-budget.json'));checks['budget_remaining']=remaining>0
report={'scope':'C independent post-calibration checkpoint; no observation seen/no tuning','checks':checks,'passed':all(checks.values()),'policies_recomputed':independent,'hashes':{f:sha(cal/f) for f in ('runs.jsonl','policy.json','config.json','metadata.json','serialization.json','completion.json')},'gpu_budget_remaining_seconds':remaining,'raw_timed_seconds':sum(r['seconds'] for r in rows),'acquisition_seconds':cost['acquisition_seconds'],'inclusive_seconds_with_serialization':cost['inclusive_seconds_before_serialization']+serial}
dest=root/'docs/reviews/v3/calibration-v35-independent-audit.json'
if dest.exists():raise FileExistsError(dest)
dest.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2));assert report['passed']
