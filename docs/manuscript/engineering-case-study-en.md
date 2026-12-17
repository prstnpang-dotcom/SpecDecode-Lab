# Correctness restored, speed not demonstrated: a speculative-decoding pilot on a laptop GPU

Exploratory engineering case study | SpecDecode-Lab | v3.6 | 30 November 2026

## Abstract

We studied request-level choice between autoregressive decoding (AR) and speculative decoding on an RTX 4060 Laptop GPU with Pythia-1.4b as target and Pythia-160m as draft (batch 1, greedy). Five methods were compared: AR, fixed k4, the native Hugging Face dynamic assistant (HF dynamic), a calibrated global selector (GLOBAL) and an input-length selector (BUCKET). An earlier FP16 protocol (v3.5) stopped after 5 of 80 observation requests because fixed k4 emitted a different token from AR. A controlled replay of that one exposed case showed the disagreement arises at a genuine near-tie: in FP32 the two candidates differ by 6.4e-05 logits, below FP16 resolution. Neither execution path is wrong; different but legitimate FP16 computation orders round differently. Protocol v3.6 runs both models and all methods in FP32 and changes nothing else. Under v3.6 all 16 calibration and 80 observation requests produced identical token IDs across all five methods and both repeats, and the strict analyzer accepted the run. Speed, however, was not demonstrated: the ratio of mean AR latency to mean method latency was 1.011 for fixed k4 and 0.990 for HF dynamic, per-source ratios ranged from 0.74 to 1.43 for fixed k4, and the two summaries disagree in direction for HF dynamic. GLOBAL and BUCKET fell back to AR on every request. This is a correctness and measurement case study, not a throughput result.

## 1. Question and design

Could a shared calibration budget justify speculative decoding for short requests, and could length buckets improve on a global choice? The design uses four synthetic calibration sources and eight synthetic observation sources (AI-authored text, not deployment traffic), inputs of 32 or 96 tokens, at most 32 generated tokens, and two technical repeats per source. Repeats are not independent samples. GLOBAL and BUCKET share 16 calibration calls; k4 is chosen only if pooled and repeat-wise improvements reach 5% with consistent per-source signs, otherwise the selector falls back to AR and flags the choice as uncertain. Fixed k4 is not a development-selected best fixed k.

Every observation block requires exact token-ID equality across all methods and repeats; any mismatch stops the run and forbids performance output. This gate was never relaxed.

# From a stopped FP16 run to a controlled diagnosis

## 2. The v3.5 counterexample

v3.5 kept FP16 weights and KV cache, with FP32 attention scores and softmax added after stock FP16 eager attention overflowed. Its first observation source, O-S-P1, failed: fixed k4 chose token 7016 at the twelfth generated token where AR chose 1469, with finite logits on both paths. The run stopped with 75 requests unexecuted; that stopped run is retained unchanged.

![Figure 1](../../results/pilot-v35-failure-report/figure-1-logit-diagnostic.png)

Figure 1 (v3.5 diagnostic, unchanged). Same 43-token prefix; AR scores both candidates 13.9921875 and takes the first index, fixed-k4 verification scores 7016 one FP16 step higher.

## 3. Separating query shape from cache history

The v3.5 diagnostic could not tell whether the query shape (q=1 vs a q=5 verification block) or the cache history (KV written by different call shapes) mattered, because both changed together. We replayed the recorded target-call sequences of both methods, cropping the cache exactly as assisted generation did, and reproduced the recorded values of both candidate logits (the original record stores top-5 values only). We then changed one factor at a time. Only the exposed source was used.

| Condition | Cache history | Query | logit 1469 | logit 7016 | argmax |
|---|---|---|---|---|---|
| Original AR record, replayed | AR | q=1 | 13.9921875 | 13.9921875 | 1469 |
| Original fixed-k4 record, replayed | k4 blocks | q=5 | 13.9921875 | 14.0000000 | 7016 |
| Shape only | AR | q=5 | 13.9921875 | 13.9921875 | 1469 |
| Shape only | AR | q=2 | 14.0000000 | 14.0000000 | 1469 |
| History only | k4 blocks | q=1, q=1 | 14.0000000 | 14.0000000 | 1469 |

Changing only the shape, or only the history, still selects 1469 (sometimes through an exact 14.0 tie). Only the combination reproduces 7016. The two caches differ from position 0 at layer 1 and above; attributing this to the different prefill lengths (36 vs 32 tokens) is an inference, not separately isolated. Applying the language-model head in FP32 to the AR path's own FP16 hidden state ranks 7016 first by 0.00125, which is below half an FP16 step at this magnitude (0.0039); a full FP32 forward gives a margin of 6.4e-05. Hence the FP16 AR answer 1469 was itself a tie resolved by index order.

Bounded interpretation: two legitimate FP16 execution orders accumulate different rounding, which flips the greedy decision at a genuine near-tie. We do not claim a single faulty kernel or a cache bug, and FP32 does not guarantee bitwise equality on arbitrary inputs: it lowers the rounding scale by roughly 2^13, so ties below about 1e-5 could still flip. The O-S-P1 margin is only about six times that scale.

# v3.6 protocol and result

## 4. Single change, new freeze

v3.6 was written before any v3.6 calibration or observation. It changes one thing: both models, for all five methods, run with FP32 weights, KV cache and activations, TF32 disabled; the attention backend is unchanged and is now FP32 throughout. Models, inputs, k=4, HF dynamic settings, selector rules, thresholds, seeds, token limits, exact-ID gate, finite/mask guards and stop rules are unchanged. A regression check on O-S-P1 failed under the frozen v3.5 code (exit 1) and passed under v3.6 (exit 0). CPU checks and a non-pilot smoke test (8-token and 1-token equality, controlled EOS, expected failure, recovery, configuration reset) passed. The freeze was recorded before calibration. Peak GPU memory was about 5.9 GB of 8 GB. O-S-P1 had been exposed and is reported both included and excluded.

## 5. Correctness and timing

Calibration completed 16/16 calls with exact agreement; GLOBAL and both BUCKET groups selected AR with uncertain flags (calibration acquisition 17.17 s). Observation completed 80/80 requests with no errors, finite logits and valid masks on every row, and identical token IDs across five methods and two repeats for all eight sources. Under FP32 the reference output for O-S-P1 now has 7016 at the twelfth token. Exact agreement on these eight sources is evidence, not a general proof of equivalence.

| Method | Ratio of mean latencies | Mean of source ratios | Range over sources | Slower sources | Excl. O-S-P1 (two ways) |
|---|---|---|---|---|---|
| FIXED_K4 | 1.011 | 1.076 | 0.74–1.43 | 3/8 | 0.990 / 1.060 |
| HF_DYNAMIC | 0.990 | 1.119 | 0.54–1.70 | 3/8 | 0.984 / 1.131 |
| GLOBAL | 1.001 | 1.001 | 0.99–1.02 | 5/8 | 1.001 / 1.001 |
| BUCKET | 0.997 | 0.997 | 0.99–1.01 | 7/8 | 0.996 / 0.996 |

Table 2. Latency is synchronized warm generation plus selector time (excluding loading and tokenization), median of two repeats per source; ratios above 1 favor the method. GLOBAL and BUCKET ran AR on every request, so their ratios are AR-versus-AR noise, not evidence of selector parity.

![Figure 2](../../results/pilot-v36-report/figure-2-source-ratios.png)

Figure 2. Points are sources, not repeated timings. Median target forward calls per source for fixed k4 (AR uses 32): O-S-P1 9, O-S-C1 13, O-S-F1 8, O-S-P2 11, O-L-P1 14, O-L-C1 8, O-L-F1 8, O-L-P2 15. Sources with fewer verification calls, meaning more accepted draft tokens, tend to favor speculation.

## 6. What the evidence supports

Supported: in this setting the AR/speculative disagreement was a precision effect at a near-tie, and a uniform FP32 protocol produced exact agreement on all 96 pilot requests. Not supported: a speed-up. Fixed k4 is roughly at parity on average, with large source-to-source spread that tracks how many draft tokens were accepted; HF dynamic is slightly slower by the ratio of means and faster by the mean of ratios, so no direction is claimed. The calibrated selectors never chose speculation, so no length-bucket benefit or finite payback count exists. FP32 doubles weight and KV traffic relative to FP16 and changes the speed trade-off, so these timings do not transfer to FP16/BF16 deployments, other GPUs, batching or other model pairs.

Contribution: a reproducible local pipeline with exact-ID gating, a documented numerical root-cause analysis with single-factor interventions, and a protocol revision that restored correctness without relaxing acceptance. Speculative decoding, dynamic speculation, fallback to AR and higher-precision attention are upstream ideas, not inventions here.

# Ownership, limits and reproduction

## 7. Review and ownership

An AI agent implemented and executed v3.6; a separate AI reviewer, using CPU only, recomputed hashes, freeze order, all 96 raw rows and the latency ratios, and returned a conditional pass with only minor wording issues, which are corrected here. The user set the research aims, constraints and review rules. Code, synthetic inputs, execution and writing were AI-assisted; the user has not yet completed the hand calculation, parameter modification or raw-log recomputation, so personal mastery is unassessed.

Process record: the first diagnostic attempt failed on a cache-crop API misuse and its evidence folder was deleted (log and budget entry retained); one smoke attempt was aborted by the PowerShell wrapper and its GPU time was added as an estimated 20 s upper bound. Cumulative GPU time is about 455 s of a 2700 s budget. No paid cloud, publication or external contact.

## 8. Limitations and next steps

Eight synthetic sources with two repeats each; no confidence intervals; no formal holdout; no development-selected best fixed k; one GPU, batch 1, one model pair; O-S-P1 exposed. Next steps (not done): measure per-step FP32 margins to quantify how often near-ties occur; compare a best fixed k selected on calibration data; test new disclosed data; and evaluate whether exact-gated speculative decoding can be faster in FP16 with batch-invariant computation.

## 9. Evidence map

Protocol: docs/plans/2026-11-30-protocol-v3.6-fp32.md. Diagnostics: evidence/verification/v36-shape-cache-20261129T163022304419Z, v36-fp32-feasibility-20261129T163132096599Z. Regression: v36-regression-red-01, v36-regression-green-01. Smoke: smoke-v36-02. Freeze: evidence/freezes/pilot-20261129T163442483778Z. Runs: results/pilot-v36-calibration-01, pilot-v36-observation-01, pilot-v36-analysis-01. Review: docs/reviews/v3/gate-v36-review.md. v3.5 materials: results/pilot-v35-*, docs/history/manuscript-v35.

Sources: Leviathan et al., Fast Inference from Transformers via Speculative Decoding, ICML 2023 (https://proceedings.mlr.press/v202/leviathan23a.html). PyTorch 2.8 numerical accuracy notes (https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html): batched or sliced floating-point computations need not be bitwise identical. Hugging Face Transformers assisted generation at the pinned version.
