"""C independent CPU operator/mask reference checks; no model/GPU/performance."""
from pathlib import Path
from types import SimpleNamespace
import sys,json,hashlib
root=Path(__file__).resolve().parents[3];sys.path.insert(0,str(root/'src'))
import torch
from specdecode_lab.attention_fp32 import fp32_scores,fp32_eager_attention,normalized_mask
torch.set_num_threads(1)
source=root/'src/specdecode_lab/attention_fp32.py';before=hashlib.sha256(source.read_bytes()).hexdigest()
folder=root/'evidence/verification/repaired-attention-diagnostic-20261129T154920016024Z'
cases=[]
for path in sorted(folder.glob('first-failure-*.pt')):
    d=torch.load(path,map_location='cpu',weights_only=True)
    for mode in ('prefill','last-query-slice'):
        q=d['query'] if mode=='prefill' else d['query'][:,:,-1:,:]
        mask=d['mask'] if mode=='prefill' else d['mask'][:,:,-1:,:]
        k,v,scale=d['key'],d['value'],d['scaling']
        blocked=mask!=0
        reference_score=(q.double()@k.double().transpose(-1,-2))*scale
        reference_prob=torch.softmax(reference_score.masked_fill(blocked,float('-inf')),dim=-1)
        reference_out=(reference_prob@v.double()).transpose(1,2).contiguous()
        actual_score=fp32_scores(q,k,scale)
        actual_out,actual_prob=fp32_eager_attention(SimpleNamespace(training=False),q,k,v,mask,scale)
        checks={'score_close':torch.allclose(actual_score.double(),reference_score,rtol=5e-6,atol=.05),
          'probability_error':(actual_prob.double()-reference_prob).abs().max().item(),
          'output_close':torch.allclose(actual_out.double(),reference_out,rtol=.01,atol=.01),
          'masked_probability_zero':bool((actual_prob[blocked.expand_as(actual_prob)]==0).all()) if blocked.any() else True,
          'all_finite':bool(torch.isfinite(actual_prob).all() and torch.isfinite(actual_out).all())}
        assert checks['score_close'] and checks['probability_error']<=.01 and checks['output_close'] and checks['masked_probability_zero'] and checks['all_finite']
        cases.append({'file':path.name,'mode':mode,'checks':checks})
binary=torch.tensor([[[[True,False,True]]]])
assert torch.equal(normalized_mask(binary),torch.tensor([[[[0.,float('-inf'),0.]]]]))
try:
    normalized_mask(torch.tensor([[[[0.,-.5]]]]))
    raise AssertionError('unsupported additive bias accepted')
except ValueError: pass
for mask in (torch.zeros(1,1,1,3,dtype=torch.bool),torch.full((1,1,1,3),torch.finfo(torch.float16).min,dtype=torch.float16)):
    try:
        normalized_mask(mask)
        raise AssertionError('fully masked row accepted')
    except ValueError:pass
after=hashlib.sha256(source.read_bytes()).hexdigest();assert before==after
result={'scope':'C independent CPU FP64 same-QKV and mask tests; not CUDA or full-model equivalence',
  'source_sha256':before,'cases':cases,'boolean_true_visible':True,'unsupported_bias_rejected':True,'fully_masked_rejected':True,'passed':True}
output=root/'docs/reviews/v3/independent-fp32-operator-cpu-v2.json'
if output.exists():raise FileExistsError('preserve earlier evidence')
output.write_text(json.dumps(result,indent=2));print(json.dumps(result))
