"""v3.6 pre-protocol diagnostic: isolate query shape vs KV-cache history at the
first exposed mismatch (O-S-P1, absolute position 42). Exposed source only;
frozen runtime unchanged; no performance interpretation.

Replays the exact target-call sequences recorded in the original diagnostic
(past_length crop + input_ids), verifies the replay reproduces the recorded
position-42 logits bit-for-bit, then runs single-variable interventions.
"""
import sys, json, time, datetime, hashlib, traceback
from pathlib import Path
root = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(root / 'src'))
from specdecode_lab.runner import Runner
import torch

SRC = root / 'evidence/verification/pilot-mismatch-20261129T160409386910Z/result.json'
POS, T_AR, T_K4 = 42, 1469, 7016
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out = root / 'evidence/verification' / ('v36-shape-cache-' + stamp); out.mkdir(parents=True)
ledger = root / 'evidence/runtime/gpu-budget.json'; entries = json.loads(ledger.read_text())
used = sum(r['seconds'] for r in entries)
if used >= 2700: raise RuntimeError('budget exhausted')
started = time.perf_counter()
report = {'scope': 'v3.6 pre-protocol shape-vs-cache diagnostic; exposed O-S-P1 only; no performance use',
          'source_result_sha256': hashlib.sha256(SRC.read_bytes()).hexdigest(), 'gpu_seconds_before': used}
saved = {}


def summarize(name, logits_row, extra=None):
    v = logits_row.float()
    top = v.topk(3)
    rec = {'name': name, 'logit_1469': float(v[T_AR]), 'logit_7016': float(v[T_K4]),
           'argmax': int(v.argmax()), 'top3_ids': top.indices.tolist(), 'top3_values': top.values.tolist(),
           'dtype': str(logits_row.dtype)}
    if extra: rec.update(extra)
    saved[name] = logits_row.detach().float().cpu()
    return rec


try:
    from transformers import DynamicCache
    runner = Runner(); report['config'] = runner.config
    target = runner.models[0]
    src = json.loads(SRC.read_text())
    calls = {r['method']: r['target_calls'] for r in src['runs']}
    report['recorded'] = {m: next((e['top5_ids'][:2], e['top5_values'][:2]) for c in calls[m] for e in c['logits'] if e['absolute_position'] == POS) for m in calls}

    def fwd(cache, ids, hidden=False):
        past = cache.get_seq_length()
        ids_t = torch.tensor([ids], device='cuda')
        pos = torch.arange(past, past + len(ids), device='cuda')[None]
        mask = torch.ones((1, past + len(ids)), dtype=torch.long, device='cuda')
        with torch.inference_mode():
            o = target(input_ids=ids_t, cache=cache, position_ids=pos, attention_mask=mask,
                       use_cache=True, output_hidden_states=hidden)
        return o

    def replay(method, stop_past):
        """Replay recorded calls; return cache cropped to stop_past, built from calls fully before it."""
        cache = DynamicCache(config=target.config)
        for c in calls[method]:
            if c['past_length'] >= stop_past: break
            if cache.get_seq_length() > c['past_length']: cache.crop(-(cache.get_seq_length() - c['past_length']))
            fwd(cache, c['input_ids'])
        if cache.get_seq_length() > stop_past: cache.crop(-(cache.get_seq_length() - stop_past))
        assert cache.get_seq_length() == stop_past
        return cache

    def at42(o, past):
        return o.logits[0, POS - past]

    res = []
    k4_ids = next(c['input_ids'] for c in calls['FIXED_K4'] if c['past_length'] == 41)
    # 1. reproduce AR: AR history to 42, q1
    c = replay('AR', 42); o = fwd(c, [1353], hidden=True); res.append(summarize('R1_AR_hist42_q1', at42(o, 42)))
    h_ar = [h[0, -1].clone() for h in o.hidden_states]
    # 1b. determinism repeat
    c = replay('AR', 42); o = fwd(c, [1353]); res.append(summarize('R1b_AR_hist42_q1_repeat', at42(o, 42)))
    # 2. reproduce K4: K4 history to 41, q5
    c = replay('FIXED_K4', 41); o = fwd(c, k4_ids, hidden=True); res.append(summarize('R2_K4_hist41_q5', at42(o, 41)))
    h_k4 = [h[0, 1].clone() for h in o.hidden_states]
    # 3. shape only: AR history to 41, then q5 with the same verify block
    c = replay('AR', 41); o = fwd(c, k4_ids, hidden=True); res.append(summarize('S1_AR_hist41_q5', at42(o, 41)))
    h_ar_q5 = [h[0, 1].clone() for h in o.hidden_states]
    hid_q5_rows = o.hidden_states[-1][0].clone()
    # 4. shape q2 with AR history
    c = replay('AR', 41); o = fwd(c, [42, 1353]); res.append(summarize('S2_AR_hist41_q2', at42(o, 41)))
    # 5. history only: K4 history to 41, then q1,q1
    c = replay('FIXED_K4', 41); fwd(c, [42]); o = fwd(c, [1353]); res.append(summarize('H1_K4_hist41_q1q1', at42(o, 42)))
    # 6. AR history to 41, q1 then q1 (should equal R1)
    c = replay('AR', 41); fwd(c, [42]); o = fwd(c, [1353]); res.append(summarize('H0_AR_hist41_q1q1', at42(o, 42)))
    report['conditions'] = res

    # KV comparison AR vs K4 histories at past 41 (positions 0..40)
    ca, ck = replay('AR', 41), replay('FIXED_K4', 41)
    kv = []
    for li in range(len(ca.layers)):
        ka, va = ca.layers[li].keys, ca.layers[li].values
        kk, vk = ck.layers[li].keys, ck.layers[li].values
        dk = (ka.float() - kk.float()).abs(); dv = (va.float() - vk.float()).abs()
        kv.append({'layer': li, 'key_max_abs': float(dk.max()), 'value_max_abs': float(dv.max()),
                   'key_bitwise_equal': bool(torch.equal(ka, kk)), 'value_bitwise_equal': bool(torch.equal(va, vk)),
                   'first_diff_position': (int((dk.amax(dim=(0, 1, 3)) > 0).nonzero()[0]) if dk.max() > 0 else None)})
    report['kv_ar_vs_k4_at_past41'] = kv

    # per-layer hidden-state divergence at position 42
    def hd(a, b): return [float((x.float() - y.float()).abs().max()) for x, y in zip(a, b)]
    report['hidden_maxabs_R1_vs_S1_shape_only'] = hd(h_ar, h_ar_q5)
    report['hidden_maxabs_R1_vs_R2_original_pair'] = hd(h_ar, h_k4)

    # lm_head isolation: identical final hidden vector, M=1 vs inside M=5 GEMM
    head = target.get_output_embeddings()
    with torch.inference_mode():
        h = h_ar[-1][None, None]  # final normed hidden of AR path (1,1,H)
        l1 = head(h)[0, 0]
        block = hid_q5_rows[None].clone(); block[0, 1] = h_ar[-1]
        l5 = head(block)[0, 1]
        l1_fp32 = (h.float() @ head.weight.float().T)[0, 0]
    report['lm_head_isolation'] = [summarize('L1_head_M1_ARhidden', l1), summarize('L5_head_M5_ARhidden', l5),
                                   summarize('L32_head_fp32_ARhidden', l1_fp32,
                                             {'note': 'fp32 GEMM of the fp16 final hidden; reference only'})]
    report['lm_head_M1_vs_M5_bitwise_equal'] = bool(torch.equal(l1, l5))
    report['lm_head_M1_vs_M5_maxabs'] = float((l1.float() - l5.float()).abs().max())
    torch.save(saved, out / 'logits.pt')
except Exception as exc:
    report.update(error=repr(exc), traceback=traceback.format_exc()); raise
finally:
    report['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out / 'result.json').write_text(json.dumps(report, indent=2)); print(str(out))
    entries.append({'argv': sys.argv, 'seconds': time.perf_counter() - started,
                    'scope': 'v3.6 pre-protocol shape-vs-cache diagnostic (exposed O-S-P1 only)',
                    'ended_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    ledger.write_text(json.dumps(entries, indent=2))
