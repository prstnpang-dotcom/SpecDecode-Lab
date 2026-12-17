"""Instrument the frozen eager function without changing its returned results. Non-pilot only."""
import sys,json,time,hashlib,datetime
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from specdecode_lab.runner import Runner
from specdecode_lab.attention import scaled_qk,fused_eager_attention
import torch
import transformers.models.gpt_neox.modeling_gpt_neox as neox
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out=root/'evidence/verification'/('repaired-attention-diagnostic-'+stamp);out.mkdir(parents=True)
ledger=root/'evidence/runtime/gpu-budget.json';entries=json.loads(ledger.read_text());started=time.perf_counter()
if sum(row['seconds'] for row in entries)>=2700:raise RuntimeError('GPU budget exhausted')
def stats(tensor):
    finite=torch.isfinite(tensor);good=tensor[finite]
    return {'shape':list(tensor.shape),'dtype':str(tensor.dtype),'finite':int(finite.sum()),'total':tensor.numel(),'nan':int(torch.isnan(tensor).sum()),'posinf':int(torch.isposinf(tensor).sum()),'neginf':int(torch.isneginf(tensor).sum()),'min':float(good.min()) if good.numel() else None,'max':float(good.max()) if good.numel() else None}
original=fused_eager_attention;trace=[];saved=set()
def instrument(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
    raw=query@key.transpose(2,3);scaled=raw*scaling;fused=scaled_qk(query,key,scaling);masked=fused if attention_mask is None else fused+attention_mask
    fp32scaled=(query.float()@key.float().transpose(2,3))*scaling
    result=original(module,query,key,value,attention_mask,scaling,dropout,**kwargs)
    trace.append({'layer':module.layer_idx,'query':stats(query),'key':stats(key),'value':stats(value),'raw_qk':stats(raw),'scaled_qk':stats(scaled),'fused_scaled_qk':stats(fused),'mask_added':stats(masked),'reference_fp32_qk_scaled':stats(fp32scaled),'attention_output':stats(result[0]),'attention_probabilities':stats(result[1]),'note':'negative infinity in a causal mask is expected; raw_qk is diagnostic, fused_scaled_qk is the actual path'})
    index=len(report['runs'])
    if not torch.isfinite(result[0]).all() and index not in saved:
        saved.add(index)
        torch.save({'query':query.detach().cpu(),'key':key.detach().cpu(),'value':value.detach().cpu(),'mask':attention_mask.detach().cpu() if attention_mask is not None else None,'scaling':scaling},out/f'first-failure-{index}-layer-{module.layer_idx}.pt')
    return result
report={'scope':'repaired fused eager actual output, original raw-QK diagnostic and FP32 intermediate reference; no benchmark','runs':[]}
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
        bad=next((row for row in run['layers'] if row['attention_output']['nan'] or row['attention_output']['posinf'] or row['attention_output']['neginf']),None)
        print(run['model'],len(run['layers']),'first invalid repaired output layer',bad['layer'] if bad else None,flush=True)
finally:
    neox.eager_attention_forward=original
    entries.append({'argv':sys.argv,'seconds':time.perf_counter()-started,'scope':'non-pilot attention instrumentation','ended_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()});ledger.write_text(json.dumps(entries,indent=2))
