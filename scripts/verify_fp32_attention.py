"""Captured-QKV mixed attention against independent CPU FP64 references; no benchmark."""
import sys,json,time,datetime,types,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from specdecode_lab.attention_fp32 import fp32_scores,fp32_eager_attention,normalized_mask
from specdecode_lab.numerics import FiniteLogitGuard
import torch
torch.backends.cuda.matmul.allow_tf32=False
ledger=root/'evidence/runtime/gpu-budget.json';entries=json.loads(ledger.read_text());started=time.perf_counter()
if sum(row['seconds'] for row in entries)>=2700:raise RuntimeError('GPU budget exhausted')
out=root/'evidence/verification'/('fp32-operator-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True)
cases=[]
try:
    source=root/'evidence/verification/repaired-attention-diagnostic-20261129T154920016024Z'
    for path in sorted(source.glob('first-failure-*.pt')):
        data=torch.load(path,map_location='cpu',weights_only=True)
        for shape in ('prefill','single-query'):
            q=data['query'] if shape=='prefill' else data['query'][:,:,-1:,:]
            k,v=data['key'],data['value'];mask=data['mask'] if shape=='prefill' else data['mask'][:,:,-1:,:]
            ref=(q.double()@k.double().transpose(2,3))*data['scaling']
            blocked=(mask==torch.finfo(mask.dtype).min)|torch.isneginf(mask)
            refmasked=ref.masked_fill(blocked,float('-inf'));refprob=refmasked.softmax(-1);refout=(refprob@v.double()).transpose(1,2)
            qg,kg,vg,mg=[value.cuda() for value in (q,k,v,mask)]
            actual_scores=fp32_scores(qg,kg,data['scaling'])
            actual_out,actual_prob=fp32_eager_attention(types.SimpleNamespace(training=False),qg,kg,vg,mg,data['scaling'])
            scores=actual_scores.cpu().double();prob=actual_prob.cpu().double();output=actual_out.cpu().double()
            checks={'scores_close':bool(torch.allclose(scores,ref,rtol=5e-6,atol=.05)),'prob_max_error_le_0_01':float((prob-refprob).abs().max())<=.01,'output_close':bool(torch.allclose(output,refout,rtol=.01,atol=.01)),'finite':bool(torch.isfinite(scores).all() and torch.isfinite(prob).all() and torch.isfinite(output).all()),'masked_exact_zero':bool((prob.masked_select(blocked.expand_as(prob))==0).all())}
            if shape=='prefill':
                changed_key=kg.clone();changed_value=vg.clone();changed_key[:,:,-1,:]*=100;changed_value[:,:,-1,:]=changed_value[:,:,-1,:]*100+10
                changed_out,_=fp32_eager_attention(types.SimpleNamespace(training=False),qg,changed_key,changed_value,mg,data['scaling'])
                checks['causal_future_perturbation_invariance']=torch.equal(actual_out[:,:-1],changed_out[:,:-1])
            cases.append({'source':str(path.relative_to(root)),'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'shape':shape,'query_shape':list(q.shape),'key_shape':list(k.shape),'score_fp64_min':float(ref.min()),'score_fp64_max':float(ref.max()),'max_score_abs_error':float((scores-ref).abs().max()),'max_prob_abs_error':float((prob-refprob).abs().max()),'max_output_abs_error':float((output-refout).abs().max()),'checks':checks})
    rejected=False
    try:normalized_mask(torch.tensor([[[[0.,-3.]]]],device='cuda'))
    except ValueError:rejected=True
    all_masked_rejected=False
    try:normalized_mask(torch.full((1,1,1,2),float('-inf'),device='cuda'))
    except ValueError:all_masked_rejected=True
    guard=FiniteLogitGuard([]);guard.start();normalized_mask(torch.tensor([[[[0.,-3.]]]],device='cuda'),guard);deferred_rejected=not guard.mask_valid();guard.stop();guard.start();normalized_mask(torch.tensor([[[[0.,float('-inf')]]]],device='cuda'),guard);reset=guard.mask_valid();guard.stop()
    report={'scope':'captured same-QKV CPU FP64 reference; not full-model FP64 equivalence or timing','cases':cases,'unsupported_mask_immediate_rejection':rejected,'all_masked_rejected':all_masked_rejected,'unsupported_mask_deferred_flag':deferred_rejected,'mask_flag_reset':reset,'passed':len(cases)==4 and all(all(case['checks'].values()) for case in cases) and rejected and all_masked_rejected and deferred_rejected and reset}
    (out/'result.json').write_text(json.dumps(report,indent=2));print(str(out));print('passed',report['passed']);raise SystemExit(0 if report['passed'] else 2)
finally:
    entries.append({'argv':sys.argv,'seconds':time.perf_counter()-started,'scope':'mixed attention operator correctness','ended_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()});ledger.write_text(json.dumps(entries,indent=2))
