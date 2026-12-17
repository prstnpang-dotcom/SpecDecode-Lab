"""C CPU-only recomputation of saved first-divergence logit vectors."""
import json,hashlib
from pathlib import Path
import torch
root=Path(__file__).resolve().parents[3];folder=root/'evidence/verification/pilot-mismatch-20261129T160409386910Z'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
d=read(folder/'result.json');t=torch.load(folder/'position42-logits.pt',map_location='cpu',weights_only=True)
vectors={k:{'shape':list(v.shape),'all_finite':bool(torch.isfinite(v).all()),'argmax':int(v.argmax()),'token1469':float(v[1469]),'token7016':float(v[7016]),'top2_margin':float(v.topk(2).values[0]-v.topk(2).values[1])} for k,v in t.items()}
a,b=d['divergence_comparison'];prefix=a['prefix_through_position42'];checks={}
checks['same_43_prefix']=len(prefix)==43 and prefix==b['prefix_through_position42']==d['input_ids']+d['runs'][0]['row']['output_ids'][:11]
checks['native_and_instrumented_outputs_equal']=all(run['row']['output_ids']==next(json.loads(line)['output_ids'] for line in (root/'results/pilot-v35-observation-01/runs.jsonl').read_text().splitlines() if json.loads(line)['method']==run['method']) for run in d['runs'])
checks['prefix_positions']=a['past_length']==42 and a['q_len']==1 and b['past_length']==41 and b['q_len']==5
checks['visible_at42']=a['layer0_mask']['visible_counts'][0][0][0]==43 and b['layer0_mask']['visible_counts'][0][0][1]==43
checks['raw_argmax_matches_outputs']=all(vectors[run['method']+'-position42']['argmax']==run['row']['output_ids'][11] for run in d['runs'])
checks['all_vectors_finite']=all(v['all_finite'] for v in vectors.values())
checks['max_difference']=float((t['AR-position42']-t['FIXED_K4-position42']).abs().max())==d['max_abs_logit_difference_position42']==0.078125
checks['fresh_reference_same_prefix']=d['fresh_full_prefix_no_cache'][0]['input_ids']==prefix
checks['script_hash']=sha(root/'scripts/diagnose_pilot_mismatch.py')==d['diagnostic_script_sha256']
report={'scope':'independent CPU vector recomputation; no GPU; finite-precision path association, not uniquely localized kernel causation','checks':checks,'passed':all(checks.values()),'vectors':vectors,'max_AR_vs_k4_logit_abs_difference':float((t['AR-position42']-t['FIXED_K4-position42']).abs().max()),'hashes':{p.name:sha(p) for p in folder.iterdir()},'limits':['Different query lengths and cache histories co-vary; no identical-KV controlled shape intervention.','Layer0 mask counts and positions are checked, not every layer cache tensor equality.','Raw target logits retained; processed logits and internal candidate submission trace not separately captured.','Single exposed source; no universal equality or failure frequency inference.']}
dest=root/'docs/reviews/v3/mismatch-logits-independent-audit.json'
if dest.exists():raise FileExistsError(dest)
dest.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2));assert report['passed']
