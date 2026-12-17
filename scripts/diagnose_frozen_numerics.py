"""Non-pilot numerical and controlled multi-token correctness diagnostics, never benchmark data."""
import sys,json,time,copy,math,datetime
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from specdecode_lab.runner import Runner
import torch
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out=root/'evidence/verification'/('frozen-numerics-'+stamp);out.mkdir(parents=True)
ledger=root/'evidence/runtime/gpu-budget.json';entries=json.loads(ledger.read_text());started=time.perf_counter()
if sum(row['seconds'] for row in entries)>=2700:raise RuntimeError('GPU budget exhausted')
def tensor_summary(value):
    finite=torch.isfinite(value)
    kept=value[finite]
    return {'shape':list(value.shape),'dtype':str(value.dtype),'finite':int(finite.sum()),'total':value.numel(),'all_finite':bool(finite.all()),'finite_min':float(kept.min()) if kept.numel() else None,'finite_max':float(kept.max()) if kept.numel() else None}
def safe_number(value):
    number=float(value);return number if math.isfinite(number) else repr(number)
report={'scope':'non-pilot fixed prompts; logits finite and min_new_tokens=16 controlled diagnostic only; no timings for performance','prompts':[],'controlled_generation':[]}
try:
    runner=Runner();report['config']=runner.config
    texts=['The capital of France is','def fibonacci(n):\n    if n <= 1:\n        return n\n    return']
    for text in texts:
        ids=runner.tokenizer.encode(text);tensor=torch.tensor([ids],device='cuda');records=[]
        for name,model in zip(('target','draft'),runner.models):
            with torch.inference_mode():logits=model(tensor).logits
            summary=tensor_summary(logits);values,indices=logits[0,-1].topk(5)
            summary.update(model=name,top5=[{'id':int(i),'logit':safe_number(v)} for i,v in zip(indices,values)])
            records.append(summary)
        report['prompts'].append({'text':text,'input_ids':ids,'models':records})
    report['all_initial_logits_finite']=all(row['all_finite'] for prompt in report['prompts'] for row in prompt['models'])
    if report['all_initial_logits_finite']:
        for prompt in report['prompts']:
            rows=[];tensor=torch.tensor([prompt['input_ids']],device='cuda')
            for method in ('AR','FIXED_K4','HF_DYNAMIC'):
                for model,base in zip(runner.models,runner.base):model.generation_config=copy.deepcopy(base)
                kwargs=dict(max_new_tokens=16,min_new_tokens=16,do_sample=False,pad_token_id=0,eos_token_id=0,use_cache=True)
                if method!='AR':
                    draft=runner.models[1];draft.generation_config.num_assistant_tokens=4 if method=='FIXED_K4' else 20
                    draft.generation_config.num_assistant_tokens_schedule='constant';draft.generation_config.assistant_confidence_threshold=0.0 if method=='FIXED_K4' else .4;kwargs['assistant_model']=draft
                with torch.inference_mode():tokens=runner.models[0].generate(tensor,**kwargs)
                continuation=tokens[0,tensor.shape[-1]:].tolist()
                with torch.inference_mode():full_logits=runner.models[0](tokens).logits
                rows.append({'method':method,'output_ids':continuation,'output_tokens':len(continuation),'all_generated_sequence_logits_finite':bool(torch.isfinite(full_logits).all())})
            report['controlled_generation'].append({'text':prompt['text'],'rows':rows,'correct':all(row['output_ids']==rows[0]['output_ids'] and row['output_tokens']==16 and row['all_generated_sequence_logits_finite'] for row in rows)})
    else:
        report['first_nonfinite_modules']=[]
        model=runner.models[0];hooks=[];seen=[]
        def hook(name):
            def capture(module,args,value):
                tensor=value[0] if isinstance(value,tuple) else value
                if isinstance(tensor,torch.Tensor) and not torch.isfinite(tensor).all() and len(seen)<8:seen.append({'module':name,**tensor_summary(tensor)})
            return capture
        for name,module in model.named_modules():
            if name.endswith(('embed_in','input_layernorm','query_key_value','attention','post_attention_layernorm','mlp','final_layer_norm','embed_out')):hooks.append(module.register_forward_hook(hook(name)))
        with torch.inference_mode():model(torch.tensor([report['prompts'][0]['input_ids']],device='cuda'))
        for handle in hooks:handle.remove()
        report['first_nonfinite_modules']=seen
        report['rotary_buffers']={name:tensor_summary(value) for name,value in model.named_buffers() if 'inv_freq' in name}
    report['passed']=report['all_initial_logits_finite'] and all(row['correct'] for row in report['controlled_generation'])
    (out/'result.json').write_text(json.dumps(report,indent=2));print(str(out));print('passed',report['passed'])
    raise SystemExit(0 if report['passed'] else 2)
except Exception as error:
    report['error']=repr(error);(out/'result.json').write_text(json.dumps(report,indent=2));raise
finally:
    entries.append({'argv':sys.argv,'seconds':time.perf_counter()-started,'ended_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'non-pilot numerical diagnostic'})
    ledger.write_text(json.dumps(entries,indent=2))
