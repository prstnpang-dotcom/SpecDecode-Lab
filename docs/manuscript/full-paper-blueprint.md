# Blueprint for the consolidated paper

## Paper positioning

Type: new setting / empirical systems case study. The paper does not propose a new speculative-decoding algorithm. It studies whether existing fixed, dynamic and calibrated request-level choices pay on a constrained laptop GPU under short requests and an exact-output gate.

## Logic chain

| Stage | Content |
|---|---|
| Research background | Speculative decoding can reduce serial target-model calls, but its benefit depends on draft cost, verification shape, acceptance and hardware. Published gains on larger accelerators do not answer whether it pays on an 8 GB laptop GPU for short requests. |
| Limitation 1 | Existing algorithms already adapt draft length or disable speculation; a new lookup or fallback rule alone is not a defensible novelty claim. |
| Limitation 2 | Throughput summaries can conceal source-level regressions and aggregation reversals, especially with few technical repeats. |
| Limitation 3 | Lossless algorithmic reasoning does not by itself guarantee identical greedy tokens across different finite-precision execution shapes. |
| Goal | Characterise correctness, latency heterogeneity, calibration decisions and amortisation boundaries for AR, fixed k4, HF dynamic, GLOBAL and length BUCKET under one frozen consumer-GPU setting. |
| Challenge 1 | Preserve a fair resource state and include selector overhead while comparing different generation paths. |
| Challenge 2 | Prevent invalid speed claims when outputs differ or when selector actions collapse to AR. |
| Challenge 3 | Diagnose a real FP16 mismatch without overclaiming a unique faulty kernel or silently weakening the exact-output gate. |
| Method module A | Versioned doctor/calibrate/run pipeline, shared calibration, interleaved method order, raw JSONL and hash-bound configuration. |
| Method module B | Exact-ID, finite-logit and binary-mask guards; strict analyzer that withholds summaries after correctness failure. |
| Method module C | Same-prefix replay, query-shape/cache-history interventions and a one-change FP32 protocol with a new freeze. |
| Contribution 1 | A reproducible bounded evaluation protocol and engineering pipeline (Sections 3-4). |
| Contribution 2 | A retained failure and controlled numerical diagnosis (Section 5). |
| Contribution 3 | An exploratory latency, heterogeneity and payback analysis that has not established stable aggregate benefit (Section 6); this is not a proof that benefits are absent. |

## Consistency checks

- Limitations to goal: pass.
- Goal to challenges: pass.
- Challenges to methodology: pass.
- Methodology to contributions: pass.

## Section plan

1. Introduction: consumer-GPU short-request setting, gap, questions and bounded contributions.
2. Background and related work: speculative decoding, adaptive configuration, hardware awareness and numerical reproducibility.
3. Research questions and system design: five methods, policy rules, software contract.
4. Experimental protocol: hardware/models, sources, timing, pairing, correctness and stopping rules.
5. Numerical correctness case study: v3.5 failure, interventions, FP32 revision.
6. Results: calibration, correctness, latency, heterogeneity, mechanism counters and payback.
7. Discussion: why fewer target calls do not guarantee end-to-end gains; implications for engineering practice.
8. Limitations, reproducibility and contribution boundaries.
9. Contribution and authorship boundary.
10. Conclusion.

## Mathematical revision, 6 December 2026

The explanatory chain is embedded in the main paper: question and mechanism (Section 2.2, equations 1-4); engineering calibration rule (Section 3.2, equation 5); measured quantities, aggregation weights and repeat variation (Sections 4.3-4.4, equations 6-9); conditional numerical stability and local spacing (Section 5.3, equations 10-11); real arithmetic examples and cost recovery (Section 6, equation 12); bounded interpretation (Section 7). The Chinese handoff follows the same chain in prose with worked calculations.

No new GPU/model experiment, hyperparameter selection, source selection or statistical inference is introduced. Existing four figures and three data tables are preserved. Old Markdown, manually formatted TeX, nine-page PDF and verification manifest remain in `docs/history/paper-pre-math-20261206/`. The table-preserving build script prevents a Pandoc rebuild from silently replacing the reviewed manual table layout.

