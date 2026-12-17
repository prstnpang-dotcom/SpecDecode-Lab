"""v3.6 candidate feasibility: whole-model FP32 (both models, all methods) on the
exposed O-S-P1 source only. Not a correctness proof, not a performance result.
Records AR/FIXED_K4/HF_DYNAMIC outputs, position-42 FP32 margin, peak memory.
"""
import sys, json, time, datetime, hashlib, traceback
from pathlib import Path
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / 'src'))
from specdecode_lab.runner import Runner
import torch

stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out = root / 'evidence/verification' / ('v36-fp32-feasibility-' + stamp); out.mkdir(parents=True)
ledger = root / 'evidence/runtime/gpu-budget.json'; entries = json.loads(ledger.read_text())
used = sum(r['seconds'] for r in entries)
if used >= 2700: raise RuntimeError('budget exhausted')
started = time.perf_counter()
report = {'scope': 'v3.6 FP32 feasibility on exposed O-S-P1 only; no performance or generalisation claim',
          'gpu_seconds_before': used}
try:
    runner = Runner()
    for m in runner.models: m.float()
    torch.cuda.synchronize()
    report['dtypes'] = [str(next(m.parameters()).dtype) for m in runner.models]
    report['tf32'] = torch.backends.cuda.matmul.allow_tf32
    report['memory_after_cast'] = torch.cuda.memory_allocated()
    first = json.loads((root / 'results/pilot-v35-observation-01/runs.jsonl').read_text().splitlines()[0])
    prompt = next(p for p in json.loads((root / 'data/manifest.json').read_text()) if p['id'] == first['source_id'])
    rows = {}
    for method in ('AR', 'FIXED_K4', 'HF_DYNAMIC', 'AR'):
        r = runner.run(prompt, method, new_tokens=32)
        rows.setdefault(method, []).append({k: r.get(k) for k in ('output_ids', 'error', 'raw_logits_all_finite', 'peak_allocated', 'forward_counts', 'seconds')})
    report['rows'] = rows
    ar = rows['AR'][0]['output_ids']
    report['ar_repeat_identical'] = rows['AR'][0]['output_ids'] == rows['AR'][1]['output_ids']
    report['identical_to_AR'] = {m: v[0]['output_ids'] == ar for m, v in rows.items()}
    report['fp16_frozen_first_row'] = {'method': first['method'], 'selected': first.get('selected'), 'output_ids': first['output_ids']}
    prefix = prompt['input_ids'] + ar[:11]
    with torch.inference_mode():
        lg = runner.models[0](input_ids=torch.tensor([prefix], device='cuda'), use_cache=False).logits[0, 42].float()
    top = lg.topk(3)
    report['fp32_fresh_position42'] = {'top3_ids': top.indices.tolist(), 'top3_values': top.values.tolist(),
                                       'margin': float(top.values[0] - top.values[1]),
                                       'logit_1469': float(lg[1469]), 'logit_7016': float(lg[7016])}
except Exception as exc:
    report.update(error=repr(exc), traceback=traceback.format_exc()); raise
finally:
    report['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out / 'result.json').write_text(json.dumps(report, indent=2)); print(str(out))
    entries.append({'argv': sys.argv, 'seconds': time.perf_counter() - started,
                    'scope': 'v3.6 FP32 feasibility (exposed O-S-P1 only)',
                    'ended_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    ledger.write_text(json.dumps(entries, indent=2))
