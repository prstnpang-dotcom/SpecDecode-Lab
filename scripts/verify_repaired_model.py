"""Non-pilot full-production-runner v3.4 correctness, cache and injected-failure checks."""
import sys,json,time,copy,datetime,hashlib,traceback
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from specdecode_lab.runner import Runner
from specdecode_lab.policy import fingerprint
import torch
from transformers.generation.candidate_generator import AssistedCandidateGenerator
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out=root/'evidence/verification'/('repaired-model-'+stamp);out.mkdir(parents=True)
ledger=root/'evidence/runtime/gpu-budget.json';entries=json.loads(ledger.read_text());started=time.perf_counter()
if sum(row['seconds'] for row in entries)>=2700:raise RuntimeError('GPU budget exhausted')
cache_trace=[];acceptance=[];handles=[]
old_get=AssistedCandidateGenerator.get_candidates;old_update=AssistedCandidateGenerator.update_candidate_strategy
def get(self,input_ids,**kwargs):
    result=old_get(self,input_ids,**kwargs);self._diag_count=result[0].shape[-1]-input_ids.shape[-1];return result
def update(self,input_ids,scores,num_matches):
    acceptance.append({'proposed':self._diag_count,'accepted':int(num_matches)});return old_update(self,input_ids,scores,num_matches)
def prehook(name):
    def observe(module,args,kwargs):
        ids=kwargs.get('input_ids',args[0] if args else None);past=kwargs.get('cache',kwargs.get('past_key_values'))
        cache_trace.append({'model':name,'q_len':ids.shape[-1] if ids is not None else None,'past_length':int(past.get_seq_length()) if past is not None else 0})
    return observe
report={'scope':'non-pilot correctness only, controlled min_new_tokens16; no performance use of diagnostic durations','prompts':[]}
try:
    runner=Runner();report['config']=runner.config
    for name,model in zip(('target','draft'),runner.models):handles.append(model.register_forward_pre_hook(prehook(name),with_kwargs=True))
    AssistedCandidateGenerator.get_candidates=get;AssistedCandidateGenerator.update_candidate_strategy=update
    policy={'schema':1,'config_hash':fingerprint(runner.config),'data_hash':'diagnostic-only','GLOBAL':{'selected':'FIXED_K4','uncertain':False},'BUCKET':{'short':{'selected':'AR','uncertain':True},'long':{'selected':'FIXED_K4','uncertain':False}}}
    texts=['The capital of France is','def fibonacci(n):\n    if n <= 1:\n        return n\n    return']
    for index,text in enumerate(texts):
        prompt={'id':f'nonpilot-{index}','input_ids':runner.tokenizer.encode(text)};rows=[]
        initial=[]
        for name,model in zip(('target','draft'),runner.models):
            with torch.inference_mode():logits=model(torch.tensor([prompt['input_ids']],device='cuda')).logits
            initial.append({'model':name,'finite':int(torch.isfinite(logits).sum()),'total':logits.numel(),'top5_ids':logits[0,-1].topk(5).indices.tolist()})
        for method in ('AR','FIXED_K4','HF_DYNAMIC','GLOBAL','BUCKET'):
            cache_trace.clear();acceptance.clear()
            row=runner.run(prompt,method,policy=policy,data_hash='diagnostic-only',new_tokens=16,min_new_tokens=16)
            row.update(cache_trace=copy.deepcopy(cache_trace),acceptance=copy.deepcopy(acceptance));rows.append(row)
        report['prompts'].append({'text':text,'initial_logits':initial,'rows':rows,'exact_ids_equal':all(not row['error'] and row['output_ids']==rows[0]['output_ids'] and row['output_tokens']==16 and row['raw_logits_all_finite'] for row in rows)})
        (out/'result.json').write_text(json.dumps(report,indent=2))
    prompt={'id':'guard-injection-nonpilot','input_ids':runner.tokenizer.encode(texts[0])};injections=[]
    for model_index,method in ((0,'AR'),(1,'FIXED_K4')):
        baseline=runner.run(prompt,method,new_tokens=16,min_new_tokens=16)
        injection=runner.models[model_index].get_output_embeddings().register_forward_hook(lambda module,args,value:torch.full_like(value,float('nan')))
        try:bad=runner.run(prompt,method,new_tokens=16,min_new_tokens=16)
        finally:injection.remove()
        recovery=runner.run(prompt,method,new_tokens=16,min_new_tokens=16)
        injections.append({'injected_model':model_index,'baseline':baseline,'bad':bad,'recovery':recovery,'rejected':not baseline['error'] and baseline.get('raw_logits_all_finite') is True and bool(bad['error']) and bad.get('raw_logits_all_finite') is False,'recovered':not baseline['error'] and not recovery['error'] and recovery['raw_logits_all_finite'] and recovery['output_ids']==baseline['output_ids'] and recovery['forward_counts']==baseline['forward_counts']})
    report['injections']=injections
    all_rows=[row for prompt in report['prompts'] for row in prompt['rows']]
    report['checks']={'initial_logits_finite':all(row['finite']==row['total'] for prompt in report['prompts'] for row in prompt['initial_logits']),'real_16_token_exact_ids':all(prompt['exact_ids_equal'] for prompt in report['prompts']),'actual_cached_q1':all(any(call['q_len']==1 and call['past_length']>0 for call in row['cache_trace']) for row in all_rows),'some_acceptance':any(step['accepted']>0 for row in all_rows for step in row['acceptance']),'some_rejection':any(step['accepted']<step['proposed'] for row in all_rows for step in row['acceptance']),'injected_target_and_draft_rejected':all(row['rejected'] for row in injections),'recovery_and_flag_reset':all(row['recovered'] for row in injections),'config_reset':all(model.generation_config.to_dict()==base.to_dict() for model,base in zip(runner.models,runner.base)),'flag_cleared':runner.guard.flag is None}
    report['passed']=all(report['checks'].values())
    (out/'result.json').write_text(json.dumps(report,indent=2));(out/'code-snapshot.json').write_text(json.dumps([{'path':str(path.relative_to(root)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for path in (root/'src/specdecode_lab').glob('*.py')],indent=2));print(str(out));print(json.dumps(report['checks']));raise SystemExit(0 if report['passed'] else 2)
except Exception as error:
    report.update(error=repr(error),traceback=traceback.format_exc(),passed=False)
    (out/'result.json').write_text(json.dumps(report,indent=2));raise
finally:
    for handle in handles:handle.remove()
    AssistedCandidateGenerator.get_candidates=old_get;AssistedCandidateGenerator.update_candidate_strategy=old_update
    entries.append({'argv':sys.argv,'seconds':time.perf_counter()-started,'scope':'non-pilot repaired model correctness','ended_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()});ledger.write_text(json.dumps(entries,indent=2))
