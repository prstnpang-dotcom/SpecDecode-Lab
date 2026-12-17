"""Instrument the frozen eager function without changing its returned results. Non-pilot only."""
import sys,json,time,hashlib,datetime
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from specdecode_lab.runner import Runner
import torch
import transformers.models.gpt_neox.modeling_gpt_neox as neox
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out=root/'evidence/verification'/('attention-diagnostic-'+stamp);out.mkdir(parents=True)
ledger=root/'evidence/runtime/gpu-budget.json';entries=json.loads(ledger.read_text());started=time.perf_counter()
if sum(row['seconds'] for row in entries)>=2700:raise RuntimeError('GPU budget exhausted')
def stats(tensor):
    finite=torch.isfinite(tensor);good=tensor[finite]
    return {'shape':list(tensor.shape),'dtype':str(tensor.dtype),'finite':int(finite.sum()),'total':tensor.numel(),'nan':int(torch.isnan(tensor).sum()),'posinf':int(torch.isposinf(tensor).sum()),'neginf':int(torch.isneginf(tensor).sum()),'min':float(good.min()) if good.numel() else None,'max':float(good.max()) if good.numel() else None}
original=neox.eager_attention_forward;trace=[]
def instrument(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
    raw=query@key.transpose(2,3);scaled=raw*scaling;masked=scaled if attention_mask is None else scaled+attention_mask
    fp32scaled=(query.float()@key.float().transpose(2,3))*scaling
    result=original(module,query,key,value,attention_mask,scaling,dropout,**kwargs)
    trace.append({'layer':module.layer_idx,'query':stats(query),'key':stats(key),'value':stats(value),'raw_qk':stats(raw),'scaled_qk':stats(scaled),'mask_added':stats(masked),'reference_fp32_qk_scaled':stats(fp32scaled),'attention_output':stats(result[0]),'attention_probabilities':stats(result[1]),'note':'negative infinity in a causal mask is expected; positive infinity or NaN is not'})
    return result
report={'scope':'instrumentation plus FP32 intermediate reference only; unchanged FP16 model/eager returned output; no benchmark','runs':[]}
try:
    runner=Runner();report['config']=runner.config;report['installed_neox_source_sha256']=hashlib.sha256(Path(neox.__file__).read_bytes()).hexdigest()
    neox.eager_attention_forward=instrument
    for text in ['The capital of France is','def fibonacci(n):\n    if n <= 1:\n        return n\n    return']:
        ids=runner.tokenizer.encode(text)
        for name,model in zip(('target','draft'),runner.models):
            trace.clear()
            with torch.inference_mode():logits=model(torch.tensor([ids],device='cuda')).logits
            report['runs'].append({'text':text,'model':name,'logits':stats(logits),'layers':list(trace),'rotary_buffers':{key:stats(value) for key,value in model.named_buffers() if 'inv_freq' in key}})
    (out/'result.json').write_text(json.dumps(report,indent=2));print(str(out))
    for run in report['runs']:
        bad=next((row for row in run['layers'] if row['raw_qk']['posinf'] or row['raw_qk']['neginf'] or row['raw_qk']['nan']),None)
        print(run['model'],len(run['layers']),'first invalid raw qk layer',bad['layer'] if bad else None,flush=True)
finally:
    neox.eager_attention_forward=original
    entries.append({'argv':sys.argv,'seconds':time.perf_counter()-started,'scope':'non-pilot attention instrumentation','ended_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()});ledger.write_text(json.dumps(entries,indent=2))
