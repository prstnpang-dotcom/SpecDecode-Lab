"""Post-exposure diagnostic ONLY for first failed observation; no performance use."""
import sys,json,time,datetime,hashlib,traceback
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from specdecode_lab.runner import Runner
import torch
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out=root/'evidence/verification'/('pilot-mismatch-'+stamp);out.mkdir(parents=True)
ledger=root/'evidence/runtime/gpu-budget.json';entries=json.loads(ledger.read_text());started=time.perf_counter()
if sum(r['seconds'] for r in entries)>=2700:raise RuntimeError('budget exhausted')
report={'scope':'post-observation diagnostic of O-S-P1 only; frozen runtime unchanged; no performance interpretation','runs':[]}
handles=[];calls=[];history=[];pending={};saved={};method=''
try:
    runner=Runner();report['config']=runner.config
    # Read only already exposed source via the first raw row and its manifest match.
    first=json.loads((root/'results/pilot-v35-observation-01/runs.jsonl').read_text().splitlines()[0])
    manifest=json.loads((root/'data/manifest.json').read_text())
    prompts=manifest
    prompt=next(p for p in prompts if p['id']==first['source_id'])
    report['source_id']=prompt['id'];report['input_ids']=prompt['input_ids']
    def pre(module,args,kwargs):
        global history,pending
        ids=kwargs.get('input_ids',args[0] if args else None);ids=ids[0].tolist()
        cache=kwargs.get('cache',kwargs.get('past_key_values'));past=int(cache.get_seq_length()) if cache is not None else 0
        history=history[:past]+ids
        pending={'past_length':past,'q_len':len(ids),'input_ids':ids,'full_prefix':history.copy(),'position_ids':kwargs['position_ids'].tolist() if kwargs.get('position_ids') is not None else None,'attention_mask':kwargs['attention_mask'].tolist() if kwargs.get('attention_mask') is not None else None,'logits_to_keep':str(kwargs.get('logits_to_keep'))}
    def attention_pre(module,args,kwargs):
        mask=kwargs.get('attention_mask')
        if mask is not None:
            pending['layer0_mask']={'shape':list(mask.shape),'values':torch.unique(mask).tolist(),'visible_counts':(mask==0).sum(-1).tolist()}
    def post(module,args,kwargs,value):
        logits=value.logits[0].float();length=len(pending['full_prefix']);offset=length-logits.shape[0]
        vals,ids=logits.topk(5,dim=-1)
        pending['logits']=[{'absolute_position':offset+i,'top5_ids':ids[i].tolist(),'top5_values':vals[i].tolist(),'top2_margin':float(vals[i,0]-vals[i,1])} for i in range(logits.shape[0])]
        pending['all_finite']=bool(torch.isfinite(logits).all())
        for i in range(logits.shape[0]):
            if offset+i==42:saved[method+'-position42']=logits[i].detach().cpu()
        calls.append(pending.copy())
    target=runner.models[0]
    handles.append(target.register_forward_pre_hook(pre,with_kwargs=True))
    handles.append(target.gpt_neox.layers[0].attention.register_forward_pre_hook(attention_pre,with_kwargs=True))
    handles.append(target.register_forward_hook(post,with_kwargs=True))
    for method in ('AR','FIXED_K4'):
        calls=[];history=[]
        row=runner.run(prompt,method,new_tokens=32)
        report['runs'].append({'method':method,'row':row,'target_calls':calls})
    a,b=[run['row']['output_ids'] for run in report['runs']]
    report['first_output_difference_zero_based']=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
    pairs=[]
    for run in report['runs']:
        for call in run['target_calls']:
            for entry in call['logits']:
                if entry['absolute_position']==42:pairs.append({'method':run['method'],'prefix_through_position42':call['full_prefix'][:43],'past_length':call['past_length'],'q_len':call['q_len'],'prediction':entry,'layer0_mask':call.get('layer0_mask')})
    report['divergence_comparison']=pairs
    report['same_prefix_at_divergence']=len(pairs)==2 and pairs[0]['prefix_through_position42']==pairs[1]['prefix_through_position42']
    if len(saved)==2:report['max_abs_logit_difference_position42']=float((saved['AR-position42']-saved['FIXED_K4-position42']).abs().max())
    if pairs:
        method='FRESH_NO_CACHE';calls=[];history=[]
        with torch.inference_mode():target(input_ids=torch.tensor([pairs[0]['prefix_through_position42']],device='cuda'),use_cache=False)
        report['fresh_full_prefix_no_cache']=calls
    torch.save(saved,out/'position42-logits.pt')
except Exception as exc:
    report.update(error=repr(exc),traceback=traceback.format_exc());raise
finally:
    for handle in handles:handle.remove()
    report['diagnostic_script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'result.json').write_text(json.dumps(report,indent=2));print(str(out))
    entries.append({'argv':sys.argv,'seconds':time.perf_counter()-started,'scope':'exposed first-observation correctness diagnostic only','ended_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()});ledger.write_text(json.dumps(entries,indent=2))
