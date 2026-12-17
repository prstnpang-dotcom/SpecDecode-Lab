"""Real CUDA/FP16/device-map/Runner smoke using tiny local random weights, not Pythia evidence."""
import sys,json,time,copy,tempfile,datetime
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src'))
from specdecode_lab.runner import Runner
import torch
from transformers import GPTNeoXConfig,GPTNeoXForCausalLM
ledger=root/'evidence/runtime/gpu-budget.json';entries=json.loads(ledger.read_text()) if ledger.exists() else []
if sum(x['seconds'] for x in entries)>=2700:raise RuntimeError('GPU budget exhausted')
started=time.perf_counter()
try:
    torch.manual_seed(1729)
    config=GPTNeoXConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,max_position_embeddings=128,bos_token_id=1,eos_token_id=0,pad_token_id=0)
    with tempfile.TemporaryDirectory(dir=root/'.cache/tmp') as folder:
        model=GPTNeoXForCausalLM(config).eval();model.save_pretrained(folder);del model
        model=GPTNeoXForCausalLM.from_pretrained(folder,device_map={'':'cuda:0'},dtype=torch.float16,attn_implementation='eager').eval()
        runner=Runner.__new__(Runner);runner.torch=torch;runner.models=[model,copy.deepcopy(model)];runner.base=[copy.deepcopy(m.generation_config) for m in runner.models];runner.config={'scope':'tiny diagnostic only'}
        prompt={'id':'tiny-gpu-not-pilot','input_ids':[1,3,5,7]}
        rows=[runner.run(prompt,m,new_tokens=8) for m in ('AR','FIXED_K4','HF_DYNAMIC','AR')]
        failure=runner.run(prompt,'GLOBAL',policy=None,new_tokens=8);recovery=runner.run(prompt,'AR',new_tokens=8)
        checks={'same_ids':all(not r['error'] and r['output_ids']==rows[0]['output_ids'] for r in rows),'expected_failure':bool(failure['error']),'recovery':not recovery['error'] and recovery['output_ids']==rows[0]['output_ids'],'placement':all(p.device.type=='cuda' and p.dtype==torch.float16 for m in runner.models for p in m.parameters()),'reset':all(m.generation_config.to_dict()==c.to_dict() for m,c in zip(runner.models,runner.base))}
        report={'scope':'tiny local random GPTNeoX CUDA+FP16 loader/Runner verification, not frozen model correctness/capacity/performance','code_hash':Runner.code_hash(),'rows':rows,'failure':failure,'recovery':recovery,'checks':checks,'passed':all(checks.values())}
        out=root/'evidence/verification/tiny-gpu-01';out.mkdir(parents=True,exist_ok=True)
        if (out/'result.json').exists():raise FileExistsError('preserve prior evidence')
        (out/'result.json').write_text(json.dumps(report,indent=2));print(json.dumps(checks));raise SystemExit(0 if report['passed'] else 1)
finally:
    entries.append({'argv':sys.argv,'seconds':time.perf_counter()-started,'ended_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'tiny GPU correctness'})
    ledger.write_text(json.dumps(entries,indent=2))
