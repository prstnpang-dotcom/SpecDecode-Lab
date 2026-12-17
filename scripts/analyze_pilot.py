"""Describe a completed exploratory pilot. No p-values or inferential intervals."""
import argparse,json,hashlib,statistics,math
from pathlib import Path
from collections import defaultdict
from validate_pilot import load_verified_pilot
ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--calibration',required=True);p.add_argument('--observation',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    cal=ROOT/a.calibration;obs=ROOT/a.observation;out=ROOT/a.out
    if out.exists():raise FileExistsError('new analysis directory required')
    out.mkdir(parents=True)
    raw=obs/'runs.jsonl'
    rows,policy,meta,manifest=load_verified_pilot(cal,obs,out)
    sources=[x['id'] for x in manifest if x['role']=='observation'];methods=['AR','FIXED_K4','HF_DYNAMIC','GLOBAL','BUCKET']
    if not (obs/'completion.json').exists() or len(rows)!=80:raise ValueError('incomplete observation: retain logs, do not report performance')
    idx={(r['source_id'],r['repeat'],r['method']):r for r in rows}
    if len(idx)!=80:raise ValueError('duplicate observations')
    for sid in sources:
        expected=None
        for repeat in (0,1):
            for method in methods:
                r=idx[sid,repeat,method]
                if r['error'] or r['output_tokens']<=0 or not math.isfinite(r['seconds']) or r['seconds']<=0:raise ValueError('invalid observation')
                if expected is None:expected=r['output_ids']
                if r['output_ids']!=expected:raise ValueError('token mismatch across method/repeat')
                if r['config_hash']!=policy['config_hash'] or r['data_hash']!=policy['data_hash']:raise ValueError('configuration mismatch')
    medians={m:{s:statistics.median(idx[s,r,m]['seconds'] for r in (0,1)) for s in sources} for m in methods}
    result={'scope':'exploratory pilot; eight distinct synthetic sources, two technical repeats each; no random-sampling independence or confirmatory inference assumed','timing_scope':'warm generation plus selector; excludes input transfer, configuration reset and output conversion; not end-to-end service latency','sources':sources,'methods':{},'source_median_seconds':medians,'calibration_policy':policy,'artifacts':{'raw_sha256':sha(raw),'calibration_raw_sha256':sha(cal/'runs.jsonl'),'manifest_sha256':sha(ROOT/'data/manifest.json'),'config_hash':policy['config_hash'],'analysis_script_sha256':sha(Path(__file__)),'validation_script_sha256':sha(ROOT/'scripts/validate_pilot.py')}}
    for m in methods:
        vals=[r for r in rows if r['method']==m]
        relative_ranges=[abs(idx[s,0,m]['seconds']-idx[s,1,m]['seconds'])/medians[m][s] for s in sources]
        source_ratios=[medians['AR'][s]/medians[m][s] for s in sources]
        result['methods'][m]={'mean_source_median_seconds':statistics.mean(medians[m].values()),'aggregate_generated_tokens_per_second':sum(r['output_tokens'] for r in vals)/sum(r['seconds'] for r in vals),'source_speedup_vs_AR':source_ratios,'ratio_mean_source_latencies_AR_over_method':statistics.mean(medians['AR'].values())/statistics.mean(medians[m].values()),'slower_than_AR_sources':sum(medians[m][s]>medians['AR'][s] for s in sources),'source_count':8,'failed_requests':sum(bool(r['error']) for r in vals),'request_count':len(vals),'technical_repeat_relative_range':relative_ranges,'max_repeat_relative_range':max(relative_ranges),'uncertain_request_count':sum(bool(r['uncertain']) for r in vals),'selected_counts':{x:sum(r['selected']==x for r in vals) for x in ('AR','FIXED_K4','HF_DYNAMIC')}}
        result['methods'][m]['worst_source_latency_increase_vs_AR']=max(medians[m][s]/medians['AR'][s]-1 for s in sources)
    result['paired_comparisons']={}
    for method,baseline in [('BUCKET','GLOBAL'),('GLOBAL','AR'),('BUCKET','AR'),('GLOBAL','HF_DYNAMIC'),('BUCKET','HF_DYNAMIC'),('FIXED_K4','AR'),('HF_DYNAMIC','AR')]:
        differences={source:[idx[source,repeat,baseline]['seconds']-idx[source,repeat,method]['seconds'] for repeat in (0,1)] for source in sources}
        signs={source:[(value>0)-(value<0) for value in values] for source,values in differences.items()}
        result['paired_comparisons'][f'{method}_vs_{baseline}']={'difference_direction':'baseline seconds minus method seconds; positive favors method','per_source_repeat_difference_seconds':differences,'per_source_repeat_signs':signs,'source_repeat_rank_reversal':{source:values[0]!=values[1] for source,values in signs.items()},'ratio_mean_source_latencies_baseline_over_method':statistics.mean(medians[baseline].values())/statistics.mean(medians[method].values()),'source_median_latency_ratios':{source:medians[baseline][source]/medians[method][source] for source in sources}}
    serial=read(cal/'serialization.json')['seconds'];cost=policy['cost'];result['payback']={}
    shared_fit=max(0,cost['total_fit_seconds']-sum(policy['fit_seconds'].values()))
    result['shared_fit_bookkeeping_seconds']=shared_fit
    for m in ('GLOBAL','BUCKET'):
        primary=cost['acquisition_seconds']+shared_fit+policy['fit_seconds'][m]
        inclusive=primary+cost['warmup_seconds']+serial
        for base in ('AR','FIXED_K4','HF_DYNAMIC'):
            saving=statistics.mean(medians[base][s]-medians[m][s] for s in sources)
            result['payback'][f'{m}_vs_{base}']={'paired_mean_saving_seconds_per_request':saving,'primary_upfront_seconds':primary,'inclusive_upfront_seconds':inclusive,'descriptive_requests':primary/saving if saving>0 else None,'inclusive_descriptive_requests':inclusive/saving if saving>0 else None,'status':'uncertain point estimate; no established finite upper bound' if saving>0 else 'no observed amortization benefit','source_positive_savings':sum(medians[base][s]>medians[m][s] for s in sources)}
    saving=statistics.mean(medians['GLOBAL'][s]-medians['BUCKET'][s] for s in sources);increment=policy['fit_seconds']['BUCKET']-policy['fit_seconds']['GLOBAL']
    result['payback']['BUCKET_vs_GLOBAL']={'paired_mean_saving_seconds_per_request':saving,'incremental_fit_seconds':increment,'descriptive_requests':max(0,increment)/saving if saving>0 else None,'status':'no observed amortization benefit' if saving<=0 else ('lower upfront cost; no positive threshold; observed savings uncertain' if increment<=0 else 'uncertain point estimate; no established finite upper bound')}
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5))
    for m in methods:ax.plot(range(8),[medians[m][s] for s in sources],marker='o',label=m)
    ax.set_xticks(range(8),sources,rotation=35,ha='right');ax.set_ylabel('Median warm generation + selection (s; lower is better)');ax.set_title('Figure 1. Exploratory pilot: 8 sources, 2 technical repeats per method');ax.legend(ncol=3);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'figure-1-latency.png',dpi=180);fig.savefig(out/'figure-1-latency.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    for i,m in enumerate(methods[1:]):
        ratios=result['methods'][m]['source_speedup_vs_AR'];ax.scatter([i]*8,ratios,alpha=.7)
    ax.axhline(1,color='black',linestyle='--');ax.set_xticks(range(4),methods[1:]);ax.set_ylabel('AR latency / method latency (>1 favors method)');ax.set_title('Figure 2. Source-level ratios; points are sources, not repeated timings');fig.tight_layout();fig.savefig(out/'figure-2-ratios.png',dpi=180);fig.savefig(out/'figure-2-ratios.pdf');plt.close(fig)
    print(json.dumps(result['methods'],indent=2))
if __name__=='__main__':main()
