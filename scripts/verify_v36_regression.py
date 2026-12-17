"""v3.6 regression on the exposed O-S-P1 counterexample, using production loading.
Pass: both models FP32 and AR/FIXED_K4/HF_DYNAMIC/AR-repeat identical, finite, error-free.
Exit 0 pass, 1 fail. Exposed source only; not a generalisation or performance result.
Usage: verify_v36_regression.py <fresh evidence dir>
"""
import sys, json, time, datetime, hashlib
from pathlib import Path
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / 'src'))
out = root / sys.argv[1]
if out.exists(): raise FileExistsError('fresh evidence directory required')
out.mkdir(parents=True)
from specdecode_lab.runner import Runner
import torch
ledger = root / 'evidence/runtime/gpu-budget.json'; entries = json.loads(ledger.read_text())
if sum(r['seconds'] for r in entries) >= 2700: raise RuntimeError('budget exhausted')
started = time.perf_counter(); report = {'scope': 'v3.6 regression, exposed O-S-P1 only', 'passed': False}
try:
    runner = Runner(); report['config'] = runner.config
    first = json.loads((root / 'results/pilot-v35-observation-01/runs.jsonl').read_text().splitlines()[0])
    prompt = next(p for p in json.loads((root / 'data/manifest.json').read_text()) if p['id'] == first['source_id'])
    rows = [runner.run(prompt, m, new_tokens=32) for m in ('AR', 'FIXED_K4', 'HF_DYNAMIC', 'AR')]
    report['rows'] = [{k: r.get(k) for k in ('method', 'output_ids', 'error', 'raw_logits_all_finite', 'binary_attention_mask_valid', 'forward_counts')} for r in rows]
    dtypes = {str(p.dtype) for m in runner.models for p in m.parameters()}
    report['checks'] = {
        'all_parameters_float32': dtypes == {'torch.float32'},
        'config_dtype_float32': runner.config.get('dtype') == 'float32',
        'no_errors': all(r['error'] is None for r in rows),
        'finite_and_mask_valid': all(r.get('raw_logits_all_finite') and r.get('binary_attention_mask_valid') for r in rows),
        'identical_ids': all(r['output_ids'] == rows[0]['output_ids'] for r in rows) and len(rows[0]['output_ids']) == 32,
    }
    report['passed'] = all(report['checks'].values())
except Exception as exc:
    report['error'] = repr(exc)
finally:
    report['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['code_hash'] = Runner.code_hash()
    (out / 'result.json').write_text(json.dumps(report, indent=2))
    entries.append({'argv': sys.argv, 'seconds': time.perf_counter() - started, 'scope': 'v3.6 regression (exposed O-S-P1 only)',
                    'ended_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    ledger.write_text(json.dumps(entries, indent=2))
    print(json.dumps(report.get('checks'), indent=1), 'passed', report['passed'])
raise SystemExit(0 if report['passed'] else 1)
