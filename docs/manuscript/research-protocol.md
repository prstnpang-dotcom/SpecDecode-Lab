# Request-level speculative decoding on a consumer GPU: an exploratory protocol

Status: protocol and verified infrastructure only. No frozen-Pythia latency result is available at this revision. This document is not a completed empirical paper.

## Research questions

1. For a frozen small target/draft pair and short requests on an RTX4060 Laptop GPU, when does fixed-k4 or the native Hugging Face dynamic baseline improve measured generation latency over autoregressive decoding?
2. Does a length-bucketed request-level AR/k4 selector add observable value over a single globally calibrated selector trained on exactly the same calibration runs?
3. How sensitive are route rankings and estimated calibration amortization to technical timing variation?

Each question permits a negative answer. The study does not prespecify an acceleration target and does not claim to invent cost-aware control, dynamic draft lengths, table lookup, or disabling speculation.

## Frozen scope

Pythia1.4b target and160m draft at the revisions recorded in runner.py; FP16, eager attention, batch1, greedy decoding, input lengths32/96 and output budget32. Runtime is PyTorch2.8.0+cu126 under protocol amendmentv3.2, Transformers5.24.1 and accelerate1.16.0. Both models remain resident for every measured method. Local safetensors must match the frozen complete SHA256 before production initialization.

The pilot has four calibration and eight distinct AI-authored synthetic observation sources. Repeated timing does not create additional sources; distinct texts do not establish an independent random sample from a deployment population. Observation sources cannot change policy settings. No final holdout is defined or run in this pilot.

## Methods and attribution

AR uses the target alone for generation while preserving the common two-model residency. FIXED_K4 uses a constant four-token proposal cap and zero confidence threshold. HF_DYNAMIC uses the unchanged native class at the fixed HF revision, starting at20 tokens and confidence0.4; its internal ROC-based update is preserved. Request configurations are reset so previous requests and other baselines do not supply hidden calibration.

GLOBAL and BUCKET select AR or FIXED_K4 once per request. They share all calibration acquisition. GLOBAL uses all four sources; BUCKET uses two sources in each predeclared length bucket. k4 is selected only when the predeclared5% engineering condition holds in each repeat and pooled costs and individual-source signs remain consistent. Otherwise the route is AR with an uncertain flag. Invalid data stop fitting. This heuristic is not a statistical confidence guarantee.

The proposed contribution is a carefully scoped measurement and provenance implementation, plus any empirical boundary or calibration-cost finding that survives independent review. A positive bucket gain or speedup is not guaranteed. Upstream mechanisms and overlap are documented in the evidence-and-overlap table; available code is not described as reproduced unless it was actually run.

## Timing and accounting

The primary timed region is synchronized warm generation plus request-level selection. It starts before selector execution and ends after the final CUDA synchronization. Input tensor transfer, configuration reset, tokenization, loading, output conversion and telemetry are outside this request timer; therefore it is not end-to-end service latency. Calibration acquisition wall time additionally includes request dispatch, telemetry and raw-log writes. Common loading/warmup are reported separately; calibration-only warmup and serialization enter an inclusive cost sensitivity.

Per-source medians over two technical repeats are the descriptive unit. Methods are interleaved in seeded randomized order within each source/repeat. All executed baselines, failures and negative outcomes are retained. Calibration decisions must be exactly reconstructable from the raw16 calibration rows. Eighty planned observation rows must match source/config/model fingerprints and exact output IDs before performance figures can be generated.

The main bucket-increment comparison is BUCKET versus GLOBAL; comparisons against AR, FIXED_K4 and HF_DYNAMIC contextualize usefulness. Report source and repeat signs, rank reversals, worst latency degradation, generated-token throughput and measurement ranges. Fixedk4 is not a development-selected best fixedk baseline; the latter is absent and must be acknowledged.

## Amortization and limitations

For a comparator, descriptive savings equal the equal-source mean difference between its source-median latency and the selected policy latency. Nonpositive savings give no observed amortization benefit. With positive savings, acquisition plus policy-specific fit divided by savings is only a descriptive point estimate. The small synthetic pilot establishes neither a reliable confidence interval nor a finite upper bound on payback. BUCKET versus GLOBAL shares acquisition and uses only incremental fit cost; a negative incremental cost never yields a negative break-even request count.

Potential limitations include synthetic workload selection, eight observation sources, two repeats, thermal/power state, tiny target relative to modern serving systems, no concurrency, no strong development-selected fixedk baseline, no formal holdout, no mechanism ablation, and common two-model residency differing from an AR-only deployment's resource footprint. Output agreement is required under the actual frozen implementation; unexplained differences stop performance conclusions.

## Validation and result gates

Actual completed infrastructure evidence currently includes project-local distribution integrity, CUDA matrix execution, CPU policy tests, controlled tiny-model HF semantics, and an independent tiny CUDA loader plus production run-path check. The tiny GPU test bypasses production Runner initialization; it is not frozen-Pythia correctness, capacity or performance evidence. A missing-weight production CLI attempt intentionally fails and retains its traceback.

C independently audits design, implementation, then results. The automatic correctness watcher can only run CPU checks, doctor and frozen-model smoke after full model-file verification. It cannot execute calibration or observations. A completed protocol, a populated directory or a passed tiny test does not release a performance gate.

## Empirical sections reserved for real evidence

No abstract performance claim, numerical result table, acceleration figure or deployment conclusion is populated yet. After genuine pilot runs and C review, the empirical report will link every number to raw JSONL, code/config/data hashes and the analysis script. If loading or correctness fails, the report will instead describe that failure and its scope. Learning validation and personal-versus-AI contributions remain a separate ledger.
