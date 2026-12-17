r"""CPU/stdlib-only audit of retained pilot evidence; never imports model code.

Run: .venv\Scripts\python.exe -I scripts\recompute_paper_math_20261206.py
This recomputes descriptive estimands, not experiments, CIs, or significance tests.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics as st
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/paper-math-20261206"
CAL = "results/pilot-v36-calibration-01"
OBS = "results/pilot-v36-observation-01"
SUMMARY = "results/pilot-v36-analysis-01/summary.json"
SHAPE = "evidence/verification/v36-shape-cache-20261129T163022304419Z/result.json"
FP32 = "evidence/verification/v36-fp32-feasibility-20261129T163132096599Z/result.json"
ORIGINAL = "evidence/verification/pilot-mismatch-20261129T160409386910Z/result.json"
METHODS = ("AR", "FIXED_K4", "HF_DYNAMIC", "GLOBAL", "BUCKET")
inputs: dict[str, str] = {}
checks: list[str] = []


def track(relative: str) -> bytes:
    data = (ROOT / relative).read_bytes()
    inputs[relative] = hashlib.sha256(data).hexdigest()
    return data


def read(relative: str):
    return json.loads(track(relative).decode("utf-8-sig"))


def rows(relative: str):
    return [json.loads(line) for line in track(relative).decode("utf-8-sig").splitlines() if line.strip()]


def close(a, b, label: str):
    assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (label, a, b)


def same(a, b, label: str):
    if isinstance(a, dict):
        assert set(a) == set(b), (label, set(a), set(b))
        for key in a:
            same(a[key], b[key], f"{label}.{key}")
    elif isinstance(a, list):
        assert len(a) == len(b), label
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{label}[{i}]")
    elif isinstance(a, float):
        close(a, b, label)
    else:
        assert a == b, (label, a, b)


def sign(x):
    return (x > 0) - (x < 0)


def fit_pool(raw, source_ids):
    """Independent transcription of the frozen engineering decision rule."""
    selected = [r for r in raw if r["source_id"] in source_ids]
    index = {(r["source_id"], r["repeat"], r["method"]): r for r in selected}
    costs = []
    for rep in (0, 1, None):
        costs.append({m: sum(r["seconds"] for r in selected if r["method"] == m and (rep is None or r["repeat"] == rep)) /
                      sum(r["output_tokens"] for r in selected if r["method"] == m and (rep is None or r["repeat"] == rep))
                      for m in ("AR", "FIXED_K4")})
    reversals = {s: sign(index[s, 0, "AR"]["seconds"] - index[s, 0, "FIXED_K4"]["seconds"]) !=
                   sign(index[s, 1, "AR"]["seconds"] - index[s, 1, "FIXED_K4"]["seconds"]) for s in source_ids}
    confident = not any(reversals.values()) and all(c["FIXED_K4"] <= 0.95 * c["AR"] for c in costs)
    fitted = {"selected": "FIXED_K4" if confident else "AR", "uncertain": not confident,
              "rank_reversal": any(reversals.values()), "costs_by_repeat_and_pooled": costs,
              "source_ids": sorted(source_ids)}
    return fitted, reversals


def main():
    old = read(SUMMARY)
    raw = rows(f"{OBS}/runs.jsonl")
    cal = rows(f"{CAL}/runs.jsonl")
    policy = read(f"{CAL}/policy.json")
    serialization = read(f"{CAL}/serialization.json")["seconds"]
    metadata = read(f"{CAL}/metadata.json")
    config = read(f"{OBS}/config.json")
    manifest = read("data/manifest.json")
    shape = read(SHAPE)
    fp32 = read(FP32)
    original = read(ORIGINAL)
    for relative in ("scripts/analyze_pilot.py", "scripts/validate_pilot.py", "scripts/diagnose_v36_shape_cache.py",
                     "scripts/diagnose_v36_fp32_feasibility.py", "evidence/upstream/generation_utils.py",
                     "evidence/upstream/candidate_generator.py", "requirements-lock.txt"):
        track(relative)
    code_hash = hashlib.sha256()
    for path in sorted((ROOT / "src/specdecode_lab").glob("*.py")):
        data = track(path.relative_to(ROOT).as_posix())
        code_hash.update(path.name.encode() + data)
    assert code_hash.hexdigest() == config["code_hash"]
    assert config["dtype"] == "float32" and config["do_sample"] is False
    assert config["cuda_matmul_allow_tf32"] is False
    assert inputs[f"{OBS}/runs.jsonl"] == old["artifacts"]["raw_sha256"]
    assert inputs[f"{CAL}/runs.jsonl"] == old["artifacts"]["calibration_raw_sha256"]
    assert inputs["data/manifest.json"] == old["artifacts"]["manifest_sha256"]
    sources = [p["id"] for p in manifest if p["role"] == "observation"]
    cal_sources = [p["id"] for p in manifest if p["role"] == "calibration"]
    assert sources == old["sources"] and len(sources) == 8 and len(cal_sources) == 4
    assert not set(sources) & set(cal_sources)
    for batch, ids, methods, expected in ((raw, sources, METHODS, 80), (cal, cal_sources, METHODS[:2], 16)):
        assert len(batch) == expected
        index = {(r["source_id"], r["repeat"], r["method"]): r for r in batch}
        assert len(index) == expected
        for s in ids:
            reference = index[s, 0, "AR"]["output_ids"]
            for rep in (0, 1):
                for m in methods:
                    r = index[s, rep, m]
                    assert r["error"] is None and r["raw_logits_all_finite"] and r["binary_attention_mask_valid"]
                    assert r["output_ids"] == reference and r["output_tokens"] == len(reference) == 32
                    assert math.isfinite(r["seconds"]) and r["seconds"] > 0
                    assert r["config_hash"] == policy["config_hash"] and r["data_hash"] == policy["data_hash"]
    checks.append("Input hashes, current frozen code hash, complete 16/80 unique rows, FP32/TF32 settings, exact output IDs and guards checked.")
    idx = {(r["source_id"], r["repeat"], r["method"]): r for r in raw}
    med = {m: {s: st.median(idx[s, rep, m]["seconds"] for rep in (0, 1)) for s in sources} for m in METHODS}
    same(med, old["source_median_seconds"], "source medians")
    methods = {}
    for m in METHODS:
        vals = [r for r in raw if r["method"] == m]
        ratio = {s: med["AR"][s] / med[m][s] for s in sources}
        weights = {s: med[m][s] / sum(med[m].values()) for s in sources}
        ranges = [abs(idx[s, 0, m]["seconds"] - idx[s, 1, m]["seconds"]) / med[m][s] for s in sources]
        source_ratio_mean = st.mean(ratio.values())
        ratio_means = st.mean(med["AR"].values()) / st.mean(med[m].values())
        covariance = st.mean((med[m][s] - st.mean(med[m].values())) * (ratio[s] - source_ratio_mean) for s in sources)
        weighted = sum(weights[s] * ratio[s] for s in sources)
        close(weighted, ratio_means, f"{m}: weighted-mean identity")
        close(source_ratio_mean + covariance / st.mean(med[m].values()), ratio_means, f"{m}: covariance identity")
        core = {"mean_source_median_seconds": st.mean(med[m].values()),
                "aggregate_generated_tokens_per_second": sum(r["output_tokens"] for r in vals) / sum(r["seconds"] for r in vals),
                "source_speedup_vs_AR": list(ratio.values()), "ratio_mean_source_latencies_AR_over_method": ratio_means,
                "slower_than_AR_sources": sum(med[m][s] > med["AR"][s] for s in sources),
                "source_count": len(sources), "failed_requests": sum(bool(r["error"]) for r in vals),
                "request_count": len(vals), "technical_repeat_relative_range": ranges,
                "max_repeat_relative_range": max(ranges), "uncertain_request_count": sum(bool(r["uncertain"]) for r in vals),
                "selected_counts": {x: sum(r["selected"] == x for r in vals) for x in METHODS[:3]},
                "worst_source_latency_increase_vs_AR": max(med[m][s] / med["AR"][s] - 1 for s in sources)}
        same(core, old["methods"][m], f"legacy methods.{m}")
        methods[m] = {**core, "mean_source_speedup_vs_AR": source_ratio_mean, "method_time_weights": weights,
                      "weighted_source_speedup": weighted, "population_covariance_method_latency_source_speedup": covariance,
                      "total_output_tokens": sum(r["output_tokens"] for r in vals), "total_request_seconds": sum(r["seconds"] for r in vals),
                      "mean_request_tokens_per_second": st.mean(r["output_tokens"] / r["seconds"] for r in vals),
                      "slower_source_fraction": core["slower_than_AR_sources"] / len(sources),
                      "without_exposed_O_S_P1_ratio_of_means": st.mean(med["AR"][s] for s in sources if s != "O-S-P1") /
                                                                  st.mean(med[m][s] for s in sources if s != "O-S-P1")}
    for m in METHODS:
        close(methods[m]["aggregate_generated_tokens_per_second"] / methods["AR"]["aggregate_generated_tokens_per_second"],
              methods[m]["ratio_mean_source_latencies_AR_over_method"], f"{m}: throughput ratio identity for equal 32-token balanced repeats")
    checks.append("Every original method-summary field independently reproduced; ratio weights/covariance identities and balanced-token throughput equality verified.")
    paired = {}
    for key, previous in old["paired_comparisons"].items():
        method, baseline = key.split("_vs_")
        differences = {s: [idx[s, r, baseline]["seconds"] - idx[s, r, method]["seconds"] for r in (0, 1)] for s in sources}
        signs = {s: [sign(x) for x in ds] for s, ds in differences.items()}
        new = {"difference_direction": "baseline seconds minus method seconds; positive favors method",
               "per_source_repeat_difference_seconds": differences, "per_source_repeat_signs": signs,
               "source_repeat_rank_reversal": {s: ss[0] != ss[1] for s, ss in signs.items()},
               "ratio_mean_source_latencies_baseline_over_method": st.mean(med[baseline].values()) / st.mean(med[method].values()),
               "source_median_latency_ratios": {s: med[baseline][s] / med[method][s] for s in sources}}
        same(new, previous, f"paired.{key}")
        paired[key] = {**new, "rank_reversal_count": sum(new["source_repeat_rank_reversal"].values())}
    pools = {}
    for name, ids, expected in (("GLOBAL", cal_sources, policy["GLOBAL"]),
                               ("BUCKET_short", [s for s in cal_sources if s.startswith("C-S-")], policy["BUCKET"]["short"]),
                               ("BUCKET_long", [s for s in cal_sources if s.startswith("C-L-")], policy["BUCKET"]["long"])):
        fitted, reversals = fit_pool(cal, ids)
        same(fitted, expected, name)
        pools[name] = {**fitted, "rank_reversal_sources": [s for s, r in reversals.items() if r],
                       "pooled_seconds_by_method": {m: sum(r["seconds"] for r in cal if r["source_id"] in ids and r["method"] == m) for m in METHODS[:2]},
                       "pooled_output_tokens_by_method": {m: sum(r["output_tokens"] for r in cal if r["source_id"] in ids and r["method"] == m) for m in METHODS[:2]}}
    cost = policy["cost"]
    assert cost["acquisition_seconds"] == metadata["acquisition_seconds"]
    shared_fit = max(0, cost["total_fit_seconds"] - sum(policy["fit_seconds"].values()))
    close(shared_fit, old["shared_fit_bookkeeping_seconds"], "shared fitting bookkeeping")
    payback = {}
    for m in ("GLOBAL", "BUCKET"):
        primary = cost["acquisition_seconds"] + shared_fit + policy["fit_seconds"][m]
        inclusive = primary + cost["warmup_seconds"] + serialization
        for baseline in METHODS[:3]:
            saving = st.mean(med[baseline][s] - med[m][s] for s in sources)
            record = {"paired_mean_saving_seconds_per_request": saving, "primary_upfront_seconds": primary,
                      "inclusive_upfront_seconds": inclusive, "descriptive_requests": primary / saving if saving > 0 else None,
                      "inclusive_descriptive_requests": inclusive / saving if saving > 0 else None,
                      "status": "uncertain point estimate; no established finite upper bound" if saving > 0 else "no observed amortization benefit",
                      "source_positive_savings": sum(med[baseline][s] > med[m][s] for s in sources)}
            key = f"{m}_vs_{baseline}"
            same(record, old["payback"][key], key)
            payback[key] = {**record, "integer_request_threshold_if_point_estimate_were_fixed": math.ceil(primary / saving) if saving > 0 else None}
    saving = st.mean(med["GLOBAL"][s] - med["BUCKET"][s] for s in sources)
    increment = policy["fit_seconds"]["BUCKET"] - policy["fit_seconds"]["GLOBAL"]
    pair = {"paired_mean_saving_seconds_per_request": saving, "incremental_fit_seconds": increment,
            "descriptive_requests": max(0, increment) / saving if saving > 0 else None,
            "status": "no observed amortization benefit" if saving <= 0 else ("lower upfront cost; no positive threshold; observed savings uncertain" if increment <= 0 else "uncertain point estimate; no established finite upper bound")}
    same(pair, old["payback"]["BUCKET_vs_GLOBAL"], "BUCKET_vs_GLOBAL payback")
    payback["BUCKET_vs_GLOBAL"] = pair
    checks.append("All paired comparisons, three calibration decisions/cost pools, and original payback fields independently reproduced.")
    head = next(x for x in shape["lm_head_isolation"] if x["name"] == "L32_head_fp32_ARhidden")
    gap_head = head["logit_7016"] - head["logit_1469"]
    round16 = lambda x: struct.unpack("e", struct.pack("e", x))[0]
    assert round16(head["logit_1469"]) == round16(head["logit_7016"]) == 13.9921875
    ulp16 = 2.0 ** (3 - (11 - 1))
    ulp32 = 2.0 ** (3 - (24 - 1))
    whole = fp32["fp32_fresh_position42"]
    close(whole["logit_7016"] - whole["logit_1469"], whole["margin"], "whole-model FP32 margin")
    assert whole["margin"] / ulp32 == 67
    conditions = {x["name"]: x for x in shape["conditions"]}
    replay_map = {"AR": "R1_AR_hist42_q1", "FIXED_K4": "R2_K4_hist41_q5"}
    for run in original["runs"]:
        if run["method"] not in replay_map:
            continue
        entry = next(e for call in run["target_calls"] for e in call["logits"] if e["absolute_position"] == 42)
        top = dict(zip(entry["top5_ids"], entry["top5_values"]))
        reproduced = conditions[replay_map[run["method"]]]
        for token in (1469, 7016):
            assert top[token] == reproduced[f"logit_{token}"]
    assert fp32["fp16_frozen_first_row"]["output_ids"][11] == 1469
    assert idx["O-S-P1", 0, "AR"]["output_ids"][11] == 7016
    diagnostics = {"binary16_precision_bits": 11, "binary32_precision_bits": 24, "binade": "[8,16)",
                   "binary16_spacing_near_14": ulp16, "binary16_half_spacing": ulp16 / 2,
                   "binary32_spacing_near_14": ulp32, "spacing_ratio": ulp16 / ulp32,
                   "fp16_hidden_fp32_head_logits": {str(t): head[f"logit_{t}"] for t in (1469, 7016)},
                   "fp16_hidden_fp32_head_margin": gap_head, "head_margin_over_half_binary16_spacing": gap_head / (ulp16 / 2),
                   "both_head_logits_round_to_binary16": round16(head["logit_1469"]),
                   "whole_model_fp32_fresh_margin": whole["margin"], "whole_model_fp32_margin_in_local_ulps": whole["margin"] / ulp32,
                   "conditional_strict_argmax_bound_epsilon_less_than": whole["margin"] / 2,
                   "path_error_bound_was_measured": False, "conditions": list(conditions.values()),
                   "fp16_AR_twelfth_output_token": 1469, "fp32_AR_twelfth_output_token": 7016,
                   "retained_candidate_replay_values_checked": True}
    checks.append("Diagnostic arithmetic and CPU binary16 rounding checked; two retained candidate logits match original replay values. No model replay executed.")
    source_table = {s: {m: {"repeat_seconds": [idx[s, r, m]["seconds"] for r in (0, 1)],
                             "median_seconds": med[m][s], "AR_over_method": med["AR"][s] / med[m][s],
                             "target_forward_counts": [idx[s, r, m]["forward_counts"]["target"] for r in (0, 1)],
                             "draft_forward_counts": [idx[s, r, m]["forward_counts"]["draft"] for r in (0, 1)],
                             "output_tokens_per_target_forward": [idx[s, r, m]["output_tokens"] / idx[s, r, m]["forward_counts"]["target"] for r in (0, 1)]}
                        for m in METHODS} for s in sources}
    assert "torch" not in sys.modules and "transformers" not in sys.modules
    result = {"audit_date": "2026-12-06", "status": "passed", "scope": "CPU/stdlib arithmetic and retained-evidence audit only; no GPU/model experiment rerun",
              "tested_code_hash": code_hash.hexdigest(), "runtime_config": config, "checks": checks,
              "input_sha256": inputs, "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "sources": sources, "source_median_seconds": med, "source_detail": source_table,
              "methods": methods, "paired_comparisons": paired, "calibration_pools": pools,
              "calibration_accounting": {"measured_acquisition_seconds": cost["acquisition_seconds"],
                 "sum_timed_generation_seconds": sum(r["seconds"] for r in cal),
                 "acquisition_minus_timed_generation_seconds": cost["acquisition_seconds"] - sum(r["seconds"] for r in cal),
                 "shared_fit_bookkeeping_seconds": shared_fit, "total_fit_seconds": cost["total_fit_seconds"],
                 "fit_seconds": policy["fit_seconds"], "measured_warmup_seconds": cost["warmup_seconds"],
                 "serialization_seconds": serialization, "both_policies_inclusive_before_serialization_seconds": cost["inclusive_seconds_before_serialization"],
                 "both_policies_inclusive_seconds": cost["inclusive_seconds_before_serialization"] + serialization},
              "payback": payback, "numerics": diagnostics,
              "not_computed": ["confidence intervals", "p-values or significance tests", "population treatment effects", "per-round acceptance rate", "draft/verification cost decomposition", "full-path floating-point error bounds"],
              "unexecuted": ["GPU experiments", "model loading or generation", "new holdout evaluation"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "recomputed-metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_audit(result)
    print(json.dumps({"status": "passed", "output": str(OUT), "input_count": len(inputs), "check_groups": len(checks),
                      "torch_imported": "torch" in sys.modules, "transformers_imported": "transformers" in sys.modules}, indent=2))


def write_audit(r):
    lines = ["# Paper mathematics audit, 2026-12-06", "", "Status: **passed**. Existing evidence only; no model loading or GPU experiments.", "",
             "Command: `.venv\\Scripts\\python.exe -I scripts\\recompute_paper_math_20261206.py`.", "",
             "Expected: all retained-summary arithmetic and input hashes agree; no torch/transformers import. Actual: all assertions passed.", "",
             "This audit follows the existing `.agents/skills/verify-specdecode-lab/SKILL.md` evidence rules for the changed arithmetic-only scope. It does not repeat or extend model-correctness verification.", "",
             "Frozen engine code hash: `" + r["tested_code_hash"] + "`. All read input hashes and this audit script hash are retained in `recomputed-metrics.json`.", "",
             "## 1. Timing, units and estimands", "",
             "Let t[s,m,r] be the logged synchronized warm-request seconds for source s, method m and technical repeat r; n[s,m,r] counts committed output IDs (including EOS if present). Let L[s,m]=median_r t[s,m,r], Lbar[m]=mean_s L[s,m], and R[s,m]=L[s,AR]/L[s,m]. There are eight source units, five methods, two repeats and 32 committed tokens per observation. With exactly two repeats the usual median is their arithmetic average; it has no special outlier robustness here.", "",
             "The primary ratio is S[m]=Lbar[AR]/Lbar[m]. The equal-source relative-speed estimand is M[m]=mean_s R[s,m]. Exactly S[m]=sum_s w[s,m] R[s,m], where w[s,m]=L[s,m]/sum_j L[j,m]. Equivalently S-M=Cov_s(L,R)/mean_s L, using population (1/n) covariance. Thus differing directions are a weighting/estimand fact, not evidence of timing noise. S compares total time for one equal-source request mix; M averages relative speed ratios equally across source IDs.", "",
             "Aggregate throughput is Q[m]=sum n / sum t, not mean(n/t). Since all methods have the same 32-token outputs and balanced two-repeat observations, Q[m]=32/Lbar[m] and Q[m]/Q[AR]=S[m] here. This identity need not hold with varying output lengths, missing repeats or other median conventions.", "",
             "The runner starts its timer after the initial CUDA synchronization, before guard.start and choose; the interval includes request selection, prefill, drafting/target generation, cache/framework work, numerical guards, final synchronization and reading guard flags. It excludes model loading, tokenization, input transfer, configuration reset, before/after nvidia-smi and output tolist. It is not end-to-end service latency, and the guard instrumentation is included in all reported request paths.", "",
             "| Method | Mean source median (s) | Aggregate tok/s | Ratio of means | Mean source ratio | Slower sources | Maximum repeat range |", "|---|---:|---:|---:|---:|---:|---:|"]
    for m, d in r["methods"].items():
        lines.append(f'| {m} | {d["mean_source_median_seconds"]:.9f} | {d["aggregate_generated_tokens_per_second"]:.6f} | {d["ratio_mean_source_latencies_AR_over_method"]:.9f} | {d["mean_source_speedup_vs_AR"]:.9f} | {d["slower_than_AR_sources"]}/8 | {100*d["max_repeat_relative_range"]:.4f}% |')
    lines += ["", "Actual arithmetic example: AR produces 512 output tokens over " + f'{r["methods"]["AR"]["total_request_seconds"]:.12f} s; Q=34.709270507 tokens/s. FIXED_K4 produces 512 over {r["methods"]["FIXED_K4"]["total_request_seconds"]:.12f} s; Q=35.102558501 tokens/s. Their ratio is 1.011330921.', "",
              "For HF_DYNAMIC, O-L-P1 has a median of 1.727233250 s and source speed ratio 0.535526079; its primary-ratio weight is " + f'{r["methods"]["HF_DYNAMIC"]["method_time_weights"]["O-L-P1"]:.6%}' + ", versus 12.5% in the mean of source ratios. O-S-F1 has median 0.536860050 s and ratio 1.695739607; its primary-ratio weight is " + f'{r["methods"]["HF_DYNAMIC"]["method_time_weights"]["O-S-F1"]:.6%}' + ". This explains how 0.989942805 and 1.119145857 can coexist without any measurement noise assumption.", "",
              "## 2. Degradation, repeat variation and source heterogeneity", "",
              "Slower-source fraction D[m]=(1/8) sum_s 1{L[s,m]>L[s,AR]}; strict ties are not degradation. Worst increase W[m]=max_s (L[s,m]/L[s,AR]-1). Within-source technical-repeat relative range is V[s,m]=abs(t[s,m,0]-t[s,m,1])/L[s,m]. This is an observed range, not a standard error or confidence interval.", "",
              "FIXED_K4 and HF_DYNAMIC each slow 3/8 sources (37.5%). Worst increases are " + f'{100*r["methods"]["FIXED_K4"]["worst_source_latency_increase_vs_AR"]:.6f}% and {100*r["methods"]["HF_DYNAMIC"]["worst_source_latency_increase_vs_AR"]:.6f}%.' + " Slower-source fractions count IDs equally and do not describe the fraction of total runtime lost.", "",
              "The repeated timings are observations on the same frozen input, not new sampled sources. Source-level medians/ratios describe workload heterogeneity; repeat ranges and within-source paired sign changes directly describe observed measurement variation. GLOBAL/BUCKET always routed to AR, so their small timing differences do not demonstrate successful speculative selection or equivalence. AR-versus-AR differences contain timing variation plus selector/framework work; the logs do not isolate a causal selector-overhead estimate.", "",
              "Worked repeat example, FIXED_K4 on O-L-P1: (1.244132500025444 + 1.141723099979572)/2 = 1.192927800002508 s; relative range = (1.244132500025444 - 1.141723099979572)/1.192927800002508 = 0.085847106628 (8.5847%). The AR source median is 0.924978449998889 s, so the source speed ratio is 0.775385107126. The repeat range and the method-vs-AR difference answer different questions.", "",
              "| Pair | Sources with a repeat sign reversal |", "|---|---:|"]
    for key, d in r["paired_comparisons"].items():
        lines.append(f'| {key} | {d["rank_reversal_count"]}/8 |')
    lines += ["", "## 3. Calibration and payback", "",
              "For a pool G, c[m,r]=sum_(s in G)t[s,m,r]/sum_(s in G)n[s,m,r], in seconds/token; c[m,pooled] includes both repeats. FIXED_K4 is chosen iff every repeat and pooled c[k4] <=0.95 c[AR], and no source in the pool changes the sign of t[AR]-t[k4] across repeats. Otherwise AR is selected and uncertain=true. The flag is exactly the complement of this engineering rule; it is not a test or probabilistic confidence statement.", "",
              "| Pool | Pooled AR s/token | Pooled k4 s/token | Reversal sources | Choice |", "|---|---:|---:|---|---|"]
    for name, d in r["calibration_pools"].items():
        c = d["costs_by_repeat_and_pooled"][2]
        lines.append(f'| {name} | {c["AR"]:.12f} | {c["FIXED_K4"]:.12f} | {", ".join(d["rank_reversal_sources"]) or "none"} | {d["selected"]}, uncertain |')
    acc = r["calibration_accounting"]
    lines += ["", f'All 16 timed calibration generations sum to {acc["sum_timed_generation_seconds"]:.12f} s. The measured outer acquisition cost is {acc["measured_acquisition_seconds"]:.12f} s. The difference ({acc["acquisition_minus_timed_generation_seconds"]:.12f} s) includes harness work: telemetry, setup/reset, output conversion, logging, checks and iteration; it is not draft cost.', "",
              "Let C_acq be that measured acquisition cost; F_all total fitting wall time; F_G and F_B the individual fitting measurements; H=max(0,F_all-F_G-F_B) shared fitting bookkeeping. For policy m, primary upfront cost C_m=C_acq+H+F_m; inclusive upfront C_m^+=C_m+W+J adds measured warmup W and serialization J. This matches the original accounting; loading/tokenization and any unmeasured deployment costs are excluded. The measured warmup includes AR, k4 and HF_DYNAMIC benchmark warmups, so the inclusive number is a recorded experiment-accounting scenario, not a minimal production setup cost.", "",
              "For baseline b and policy m, delta[b,m]=mean_s(L[s,b]-L[s,m]). Over N requests of the same fixed mix, modeled total saving is N delta-C. If delta>0, the continuous threshold is N*=C/delta and the integer threshold ceil(C/delta); if delta<=0 no positive-cost break-even follows. Stationary workload and costs are assumptions. A small positive noisy delta does not establish a finite reliable threshold.", "",
              "| Pair | Mean saving (s/request) | Primary C (s) | Descriptive C/delta |", "|---|---:|---:|---:|"]
    for key, d in r["payback"].items():
        if "primary_upfront_seconds" in d:
            threshold = "no positive observed saving" if d["descriptive_requests"] is None else f'{d["descriptive_requests"]:.6f}'
            lines.append(f'| {key} | {d["paired_mean_saving_seconds_per_request"]:.12f} | {d["primary_upfront_seconds"]:.12f} | {threshold} |')
    lines += ["", "GLOBAL vs AR is a useful arithmetic warning: the observed saving is only 0.000958631237 s/request, so 17.174574 s / 0.000958631237 s is approximately 17,915.73 requests (17,916 after ceiling). This is a descriptive division, not validated amortization: GLOBAL used AR for every request, paired differences reverse sign for 4/8 sources, and no finite upper confidence bound was established. Both selectors have negative observed savings relative to FIXED_K4. BUCKET versus GLOBAL uses only differential fitting cost because acquisition was shared; it has negative observed per-request savings, so the marginal cost comparison does not support deployment savings.", "",
              "## 4. Logit margin and floating-point spacing", "",
              "For a reference logit vector z with unique winner a, define delta=z[a]-max_(j!=a)z[j]. If another path has max_j|z'[j]-z[j]|<=epsilon, then z'[a]-z'[j]>=delta-2epsilon, so delta>2epsilon is sufficient for the same unique argmax. This is conditional; the project has not measured a rigorous full-path epsilon bound. A tie has delta=0 and requires a tie rule; the retained Torch argmax chose the first/smaller-index maximum (1469), while topk ordering itself is not evidence of that rule.", "",
              "For a normalized binary format with precision p and binade [2^e,2^(e+1)), spacing is 2^(e-p+1). Around 14, e=3: binary16 p=11 gives 0.0078125; binary32 p=24 gives 0.00000095367431640625. Their spacing ratio is 8192=2^13. Half a spacing bounds a single correctly rounded nearest-format conversion within this binade; it does not bound accumulated matrix/attention/cache error.", "",
              f'The retained FP16 hidden state evaluated with an FP32 lm_head gives z[1469]={r["numerics"]["fp16_hidden_fp32_head_logits"]["1469"]:.15f}, z[7016]={r["numerics"]["fp16_hidden_fp32_head_logits"]["7016"]:.15f}, a gap {r["numerics"]["fp16_hidden_fp32_head_margin"]:.15f}. Both round to binary16 13.9921875 (verified using CPU struct format e); the gap is below half the binary16 spacing 0.00390625. This restricted head calculation is not exact real-arithmetic ground truth and not a whole-model FP32 result.', "",
              "The separate whole-model FP32 fresh no-cache diagnostic has margin 0.00006389617919921875 = 67 local FP32 spacings. It would imply argmax stability only under an independently justified perturbation bound epsilon<0.000031948089599609375. No such full-path bound was established. The old approximate 1e-5 discussion scale is not a proven universal error bound or flip threshold.", "",
              "Replay: AR history/q1 and AR history/q5 both tie at 13.9921875 and select 1469; k4 history/q1,q1 ties at 14.0 and selects 1469; k4 history/q5 yields 13.9921875 versus 14.0 and selects 7016. This supports shape/history-sensitive rounding at a near tie, without isolating a single kernel fault. The two candidate values were checked against the retained original top5 records in this audit; no fresh model replay was run.", "",
              "The FP32 observation agrees exactly across methods/repeats on these eight sources relative to FP32 AR. It does not prove arbitrary-input equivalence or FP16 equivalence: O-S-P1 output token 12 is 7016 in FP32 versus 1469 in the old FP16 AR record.", "",
              "## 5. Mechanism evidence and limits", "",
              "The frozen HF greedy branch takes target argmax logits, retains the matching draft prefix, appends the first target mismatch or all-accepted bonus, then truncates at remaining budget/EOS and crops the cache. Random-sampling speculative acceptance min(1,p/q) and residual [p-q]+ normalization are different mechanisms; they were not experimentally tested here (do_sample=false). N_matches is recomputed as committed_tokens-1 after terminal truncation in this fixed HF implementation.", "",
              "Forward call counts can support the measured effective output-per-target-call n/F_target, and show that fewer target calls alone are not sufficient for faster wall time. They do not supply round-level proposed/accepted token counts, per-round costs, or an unbiased acceptance-rate estimate. No alpha, draft-cost/verification-cost fit or optimal-k claim is reconstructed from those counts.", "",
              "Actual mechanism examples: on O-S-F1, FIXED_K4 makes 8 target and 28 draft calls in each repeat, commits 32 tokens, and takes median 0.635613500 s versus AR 0.910374850 s; effective committed output per target call is 32/8=4. On O-L-P1, it still reduces target calls from 32 to 14 but adds 49 draft calls; its median 1.192927800 s is slower than AR 0.924978450 s. HF_DYNAMIC on that same source uses 16 target plus 84 draft calls and median 1.727233250 s. These are measured counts and wall times, not isolated per-call cost estimates.", "",
              "No CI, bootstrap, p-value, equivalence/noninferiority test, or significance result was computed in this revision. Eight purposively constructed synthetic sources are not a random sample of deployment requests; two technical repeats do not repair this. A future source-cluster paired bootstrap would resample source IDs with all methods/repeats/conditions together and recompute the chosen estimand, but even such an interval would not alone establish external validity. O-S-P1 was already exposed in debugging; omitting it is a sensitivity analysis, not a new holdout. Fixed k4 was not tuned against k=1,2,8. The evidence supports no established stable general benefit, not a proof that speculation has no benefit.", "",
              "## 6. Checks and unexecuted work", ""]
    lines += ["- " + x for x in r["checks"]]
    lines += ["", "Unexecuted: GPU/model runs, new data collection, fresh holdout testing, inferential statistics and full-path floating-point error bounding.", ""]
    (OUT / "audit.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
