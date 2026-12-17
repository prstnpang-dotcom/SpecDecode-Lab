"""Same real Q/K operator checks; original model output is unchanged in this diagnostic."""
import sys,json,time,datetime
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from specdecode_lab.runner import Runner
from specdecode_lab.attention import scaled_qk,fused_eager_attention
import torch
import transformers.models.gpt_neox.modeling_gpt_neox as neox
out=root/'evidence/verification'/('fused-operator-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True)
ledger=root/'evidence/runtime/gpu-budget.json';entries=json.loads(ledger.read_text());started=time.perf_counter()
if sum(row['seconds'] for row in entries)>=2700:raise RuntimeError('GPU budget exhausted')
original=neox.eager_attention_forward;cases=[];context={}
def instrument(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
    raw=query@key.transpose(2,3)
    valid=bool(torch.isfinite(query).all() and torch.isfinite(key).all())
    if valid and (module.layer_idx==0 or not torch.isfinite(raw).all()):
        for label,q in [('prefill',query),('single-query',query[:,:,-1:,:])]:
            fused=scaled_qk(q,key,scaling);reference=(q.float()@key.float().transpose(2,3))*scaling
            delta=(fused.float()-reference).abs()
            mask=attention_mask if label=='prefill' or attention_mask is None else attention_mask[:,:,-1:,:]
            output,weights=fused_eager_attention(module,q,key,value,mask,scaling,dropout,**kwargs)
            cases.append({**context,'layer':module.layer_idx,'case':label,'query_shape':list(q.shape),'key_shape':list(key.shape),'raw_prefill_nonfinite':int((~torch.isfinite(raw)).sum()),'fused_finite':bool(torch.isfinite(fused).all()),'probabilities_finite':bool(torch.isfinite(weights).all()),'output_finite':bool(torch.isfinite(output).all()),'max_absolute_score_error':float(delta.max()),'relative_l2_score_error':float(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(reference)),'allclose_rtol_0_002_atol_0_03':bool(torch.allclose(fused.float(),reference,rtol=.002,atol=.03))})
    return original(module,query,key,value,attention_mask,scaling,dropout,**kwargs)
try:
    runner=Runner();neox.eager_attention_forward=instrument
    for text in ['The capital of France is','def fibonacci(n):\n    if n <= 1:\n        return n\n    return']:
        for name,model in zip(('target','draft'),runner.models):
            context={'model':name,'prompt':text}
            with torch.inference_mode():model(torch.tensor([runner.tokenizer.encode(text)],device='cuda'))
    passed=bool(cases) and all(c['fused_finite'] and c['probabilities_finite'] and c['output_finite'] and c['allclose_rtol_0_002_atol_0_03'] for c in cases)
    (out/'result.json').write_text(json.dumps({'scope':'real Q/K same-input operator correctness, not model repair or performance; fixed engineering tolerance','cases':cases,'passed':passed},indent=2));print(str(out));print('cases',len(cases),'passed',passed)
    raise SystemExit(0 if passed else 2)
finally:
    neox.eager_attention_forward=original
    entries.append({'argv':sys.argv,'seconds':time.perf_counter()-started,'scope':'non-pilot fused operator correctness','ended_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()});ledger.write_text(json.dumps(entries,indent=2))
