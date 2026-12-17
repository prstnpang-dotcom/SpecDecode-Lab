"""Independent C CPU calculations from actual pilot raw rows, no GPU or new charts."""
import json,hashlib,statistics,math,sys
from pathlib import Path
root=Path(__file__).resolve().parents[3]
cal=root/'results/pilot-v35-calibration-01';obs=root/'results/pilot-v35-observation-01'
analysis=root/sys.argv[1]
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=lambda p:[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]
cr=rows(cal/'runs.jsonl');rr=rows(obs/'runs.jsonl');policy=read(cal/'policy.json');summary=read(analysis/'summary.json')
manifest=read(root/'data/manifest.json');methods=['AR','FIXED_K4','HF_DYNAMIC','GLOBAL','BUCKET']
sources=[x['id'] for x in manifest if x['role']=='observation']
config=read(cal/'config.json');finger=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
checks={};checks['16_and80']=len(cr)==16 and len(rr)==80
checks['all_finite_mask_success']=all(not r['error'] and r['raw_logits_all_finite'] is True and r['binary_attention_mask_valid'] is True and math.isfinite(r['seconds']) and r['seconds']>0 for r in cr+rr)
checks['hashes']=all(r['config_hash']==finger(config) and r['data_hash']==sha(root/'data/manifest.json') for r in cr+rr)
checks['config_correct']=config==read(obs/'config.json') and config['code_hash']=='d1e5a48f402d954f00633e60d5d9ff1522fdfd9d918c7cd4173766d833986908'
checks['all_outputs_match']=all(len({tuple(r['output_ids']) for r in rr if r['source_id']==s})==1 for s in sources)
checks['all_output_counts']=all(len(r['output_ids'])==r['output_tokens']>0 and r['max_new_tokens']==32 and r['min_new_tokens']==0 for r in cr+rr)
idx={(r['source_id'],r['repeat'],r['method']):r for r in rr}
checks['membership']=set(idx)=={(s,t,m) for s in sources for t in (0,1) for m in methods}
metrics={};med={m:{s:sum(idx[s,t,m]['seconds'] for t in (0,1))/2 for s in sources} for m in methods}
for m in methods:
    chosen=[r for r in rr if r['method']==m]
    vals={'mean_source_median_seconds':sum(med[m].values())/8,'aggregate_generated_tokens_per_second':sum(r['output_tokens'] for r in chosen)/sum(r['seconds'] for r in chosen),'slower_than_AR_sources':sum(med[m][s]>med['AR'][s] for s in sources),'max_repeat_relative_range':max(abs(idx[s,0,m]['seconds']-idx[s,1,m]['seconds'])/med[m][s] for s in sources)}
    checks['summary_'+m]=all(math.isclose(value,summary['methods'][m][key],rel_tol=1e-12,abs_tol=1e-12) for key,value in vals.items())
    vals['routes']={route:sum(r['selected']==route for r in chosen) for route in ('AR','FIXED_K4','HF_DYNAMIC')};metrics[m]=vals
primary=sum(med['GLOBAL'].values())/sum(med['BUCKET'].values())
checks['primary_ratio']=math.isclose(primary,summary['paired_comparisons']['BUCKET_vs_GLOBAL']['ratio_mean_source_latencies_baseline_over_method'],rel_tol=1e-12)
reversals={s:(idx[s,0,'GLOBAL']['seconds']>idx[s,0,'BUCKET']['seconds']) != (idx[s,1,'GLOBAL']['seconds']>idx[s,1,'BUCKET']['seconds']) for s in sources}
payback={}
shared=policy['cost']['total_fit_seconds']-sum(policy['fit_seconds'].values())
for m in ('GLOBAL','BUCKET'):
    upfront=policy['cost']['acquisition_seconds']+max(0,shared)+policy['fit_seconds'][m]
    for base in ('AR','FIXED_K4','HF_DYNAMIC'):
        saving=sum(med[base][s]-med[m][s] for s in sources)/8
        key=m+'_vs_'+base;actual=summary['payback'][key]
        checks['payback_'+key]=math.isclose(saving,actual['paired_mean_saving_seconds_per_request'],abs_tol=1e-12) and math.isclose(upfront,actual['primary_upfront_seconds'],abs_tol=1e-12) and ((saving<=0 and actual['descriptive_requests'] is None) or (saving>0 and math.isclose(upfront/saving,actual['descriptive_requests'],rel_tol=1e-12)))
        payback[key]={'saving_seconds':saving,'primary_cost':upfront,'descriptive_requests':upfront/saving if saving>0 else None}
result={'scope':'C independently recomputed actual raw results; descriptive only','checks':checks,'passed':all(checks.values()),'methods':metrics,'primary_GLOBAL_over_BUCKET_latency_ratio':primary,'primary_repeat_reversals':reversals,'payback':payback,'raw_hashes':{'calibration':sha(cal/'runs.jsonl'),'observation':sha(obs/'runs.jsonl'),'summary':sha(analysis/'summary.json')},'output_token_counts':{s:idx[s,0,'AR']['output_tokens'] for s in sources},'policy':policy}
dest=root/'docs/reviews/v3/gate3-independent-recalculation.json'
if dest.exists():raise FileExistsError(dest)
dest.write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({'passed':result['passed'],'methods':metrics,'primary_ratio':primary,'reversals':reversals,'payback':payback},indent=2))
assert result['passed']
