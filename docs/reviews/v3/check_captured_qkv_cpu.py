"""Independent CPU FP64 analysis of captured failing QKV; no model/GPU/performance."""
from pathlib import Path
import sys,json,hashlib
root=Path(__file__).resolve().parents[3]
import torch
torch.set_num_threads(1)
folder=root/'evidence/verification/repaired-attention-diagnostic-20261129T154920016024Z'
records=[]
for path in sorted(folder.glob('first-failure-*.pt')):
    sample=torch.load(path,map_location='cpu',weights_only=True)
    q,k,v,mask,scale=[sample[x] for x in ('query','key','value','mask','scaling')]
    scores=(q.double()@k.double().transpose(-1,-2))*scale
    assert all(torch.isfinite(x).all() for x in (q,k,v,scores))
    assert mask is not None
    values=mask.unique().tolist();minimum=torch.finfo(mask.dtype).min
    assert all(x in (0,minimum,float('-inf')) for x in values)
    blocked=mask.ne(0)
    expected=torch.ones_like(blocked,dtype=torch.bool).triu(diagonal=1)
    assert torch.equal(blocked,expected),'saved full-prefill mask is not strict causal'
    probabilities=torch.softmax(scores.masked_fill(blocked,float('-inf')),dim=-1)
    output=probabilities@v.double()
    assert torch.isfinite(probabilities).all() and torch.isfinite(output).all()
    legacy_probabilities=torch.softmax(scores+mask.double(),dim=-1)
    blocked_full=blocked.expand_as(probabilities)
    records.append({'file':str(path.relative_to(root)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'query_shape':list(q.shape),'mask_shape':list(mask.shape),'mask_dtype':str(mask.dtype),'mask_values':values,
        'strict_causal_positions_confirmed':True,'fp64_scaled_min':scores.min().item(),'fp64_scaled_max':scores.max().item(),
        'scaled_values_outside_fp16':int((scores.abs()>torch.finfo(torch.float16).max).sum()),
        'reference_probabilities_finite':bool(torch.isfinite(probabilities).all()),'reference_output_finite':bool(torch.isfinite(output).all()),
        'fp64_legacy_finite_sentinel_max_masked_probability':legacy_probabilities[blocked_full].max().item(),
        'fp64_true_causal_max_masked_probability':probabilities[blocked_full].max().item()})
result={'scope':'C independent CPU FP64 reference on captured failed QKV; no performance/GPU',
        'records':records,'passed':True}
dest=root/'docs/reviews/v3/captured-qkv-fp64-audit.json'
if dest.exists():raise FileExistsError('preserve prior evidence')
dest.write_text(json.dumps(result,indent=2));print(json.dumps(result))
