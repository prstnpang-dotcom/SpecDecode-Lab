# Paper mathematics audit, 2026-12-06

Status: **passed**. Existing evidence only; no model loading or GPU experiments.

Command: `.venv\Scripts\python.exe -I scripts\recompute_paper_math_20261206.py`.

Expected: all retained-summary arithmetic and input hashes agree; no torch/transformers import. Actual: all assertions passed.

This audit follows the existing `.agents/skills/verify-specdecode-lab/SKILL.md` evidence rules for the changed arithmetic-only scope. It does not repeat or extend model-correctness verification.

Frozen engine code hash: `2b65c52ed061e9b0fe801cfae13a8a3eb4dbc27767f5ff8b3336ccd68eb42703`. All read input hashes and this audit script hash are retained in `recomputed-metrics.json`.

## 1. Timing, units and estimands

Let t[s,m,r] be the logged synchronized warm-request seconds for source s, method m and technical repeat r; n[s,m,r] counts committed output IDs (including EOS if present). Let L[s,m]=median_r t[s,m,r], Lbar[m]=mean_s L[s,m], and R[s,m]=L[s,AR]/L[s,m]. There are eight source units, five methods, two repeats and 32 committed tokens per observation. With exactly two repeats the usual median is their arithmetic average; it has no special outlier robustness here.

The primary ratio is S[m]=Lbar[AR]/Lbar[m]. The equal-source relative-speed estimand is M[m]=mean_s R[s,m]. Exactly S[m]=sum_s w[s,m] R[s,m], where w[s,m]=L[s,m]/sum_j L[j,m]. Equivalently S-M=Cov_s(L,R)/mean_s L, using population (1/n) covariance. Thus differing directions are a weighting/estimand fact, not evidence of timing noise. S compares total time for one equal-source request mix; M averages relative speed ratios equally across source IDs.

Aggregate throughput is Q[m]=sum n / sum t, not mean(n/t). Since all methods have the same 32-token outputs and balanced two-repeat observations, Q[m]=32/Lbar[m] and Q[m]/Q[AR]=S[m] here. This identity need not hold with varying output lengths, missing repeats or other median conventions.

The runner starts its timer after the initial CUDA synchronization, before guard.start and choose; the interval includes request selection, prefill, drafting/target generation, cache/framework work, numerical guards, final synchronization and reading guard flags. It excludes model loading, tokenization, input transfer, configuration reset, before/after nvidia-smi and output tolist. It is not end-to-end service latency, and the guard instrumentation is included in all reported request paths.

| Method | Mean source median (s) | Aggregate tok/s | Ratio of means | Mean source ratio | Slower sources | Maximum repeat range |
|---|---:|---:|---:|---:|---:|---:|
| AR | 0.921943894 | 34.709271 | 1.000000000 | 1.000000000 | 0/8 | 2.9008% |
| FIXED_K4 | 0.911614462 | 35.102559 | 1.011330921 | 1.076141224 | 3/8 | 8.5847% |
| HF_DYNAMIC | 0.931310263 | 34.360193 | 0.989942805 | 1.119145857 | 3/8 | 12.1763% |
| GLOBAL | 0.920985262 | 34.745399 | 1.001040876 | 1.001029725 | 5/8 | 1.9476% |
| BUCKET | 0.924939344 | 34.596863 | 0.996761463 | 0.996774122 | 7/8 | 1.6342% |

Actual arithmetic example: AR produces 512 output tokens over 14.751102299779 s; Q=34.709270507 tokens/s. FIXED_K4 produces 512 over 14.585831399891 s; Q=35.102558501 tokens/s. Their ratio is 1.011330921.

For HF_DYNAMIC, O-L-P1 has a median of 1.727233250 s and source speed ratio 0.535526079; its primary-ratio weight is 23.182839%, versus 12.5% in the mean of source ratios. O-S-F1 has median 0.536860050 s and ratio 1.695739607; its primary-ratio weight is 7.205709%. This explains how 0.989942805 and 1.119145857 can coexist without any measurement noise assumption.

## 2. Degradation, repeat variation and source heterogeneity

Slower-source fraction D[m]=(1/8) sum_s 1{L[s,m]>L[s,AR]}; strict ties are not degradation. Worst increase W[m]=max_s (L[s,m]/L[s,AR]-1). Within-source technical-repeat relative range is V[s,m]=abs(t[s,m,0]-t[s,m,1])/L[s,m]. This is an observed range, not a standard error or confidence interval.

FIXED_K4 and HF_DYNAMIC each slow 3/8 sources (37.5%). Worst increases are 34.618202% and 86.732269%. Slower-source fractions count IDs equally and do not describe the fraction of total runtime lost.

The repeated timings are observations on the same frozen input, not new sampled sources. Source-level medians/ratios describe workload heterogeneity; repeat ranges and within-source paired sign changes directly describe observed measurement variation. GLOBAL/BUCKET always routed to AR, so their small timing differences do not demonstrate successful speculative selection or equivalence. AR-versus-AR differences contain timing variation plus selector/framework work; the logs do not isolate a causal selector-overhead estimate.

Worked repeat example, FIXED_K4 on O-L-P1: (1.244132500025444 + 1.141723099979572)/2 = 1.192927800002508 s; relative range = (1.244132500025444 - 1.141723099979572)/1.192927800002508 = 0.085847106628 (8.5847%). The AR source median is 0.924978449998889 s, so the source speed ratio is 0.775385107126. The repeat range and the method-vs-AR difference answer different questions.

| Pair | Sources with a repeat sign reversal |
|---|---:|
| BUCKET_vs_GLOBAL | 6/8 |
| GLOBAL_vs_AR | 4/8 |
| BUCKET_vs_AR | 5/8 |
| GLOBAL_vs_HF_DYNAMIC | 0/8 |
| BUCKET_vs_HF_DYNAMIC | 1/8 |
| FIXED_K4_vs_AR | 0/8 |
| HF_DYNAMIC_vs_AR | 1/8 |

## 3. Calibration and payback

For a pool G, c[m,r]=sum_(s in G)t[s,m,r]/sum_(s in G)n[s,m,r], in seconds/token; c[m,pooled] includes both repeats. FIXED_K4 is chosen iff every repeat and pooled c[k4] <=0.95 c[AR], and no source in the pool changes the sign of t[AR]-t[k4] across repeats. Otherwise AR is selected and uncertain=true. The flag is exactly the complement of this engineering rule; it is not a test or probabilistic confidence statement.

| Pool | Pooled AR s/token | Pooled k4 s/token | Reversal sources | Choice |
|---|---:|---:|---|---|
| GLOBAL | 0.028650135937 | 0.031918699609 | C-L-P1 | AR, uncertain |
| BUCKET_short | 0.028358557031 | 0.032208121093 | none | AR, uncertain |
| BUCKET_long | 0.028941714843 | 0.031629278125 | C-L-P1 | AR, uncertain |

All 16 timed calibration generations sum to 15.505621899851 s. The measured outer acquisition cost is 17.174483499955 s. The difference (1.668861600105 s) includes harness work: telemetry, setup/reset, output conversion, logging, checks and iteration; it is not draft cost.

Let C_acq be that measured acquisition cost; F_all total fitting wall time; F_G and F_B the individual fitting measurements; H=max(0,F_all-F_G-F_B) shared fitting bookkeeping. For policy m, primary upfront cost C_m=C_acq+H+F_m; inclusive upfront C_m^+=C_m+W+J adds measured warmup W and serialization J. This matches the original accounting; loading/tokenization and any unmeasured deployment costs are excluded. The measured warmup includes AR, k4 and HF_DYNAMIC benchmark warmups, so the inclusive number is a recorded experiment-accounting scenario, not a minimal production setup cost.

For baseline b and policy m, delta[b,m]=mean_s(L[s,b]-L[s,m]). Over N requests of the same fixed mix, modeled total saving is N delta-C. If delta>0, the continuous threshold is N*=C/delta and the integer threshold ceil(C/delta); if delta<=0 no positive-cost break-even follows. Stationary workload and costs are assumptions. A small positive noisy delta does not establish a finite reliable threshold.

| Pair | Mean saving (s/request) | Primary C (s) | Descriptive C/delta |
|---|---:|---:|---:|
| GLOBAL_vs_AR | 0.000958631237 | 17.174573999946 | 17915.725395 |
| GLOBAL_vs_FIXED_K4 | -0.009370800006 | 17.174573999946 | no positive observed saving |
| GLOBAL_vs_HF_DYNAMIC | 0.010325000032 | 17.174573999946 | 1663.396992 |
| BUCKET_vs_AR | -0.002995449984 | 17.174562699860 | no positive observed saving |
| BUCKET_vs_FIXED_K4 | -0.013324881227 | 17.174562699860 | no positive observed saving |
| BUCKET_vs_HF_DYNAMIC | 0.006370918811 | 17.174562699860 | 2695.774850 |

GLOBAL vs AR is a useful arithmetic warning: the observed saving is only 0.000958631237 s/request, so 17.174574 s / 0.000958631237 s is approximately 17,915.73 requests (17,916 after ceiling). This is a descriptive division, not validated amortization: GLOBAL used AR for every request, paired differences reverse sign for 4/8 sources, and no finite upper confidence bound was established. Both selectors have negative observed savings relative to FIXED_K4. BUCKET versus GLOBAL uses only differential fitting cost because acquisition was shared; it has negative observed per-request savings, so the marginal cost comparison does not support deployment savings.

## 4. Logit margin and floating-point spacing

For a reference logit vector z with unique winner a, define delta=z[a]-max_(j!=a)z[j]. If another path has max_j|z'[j]-z[j]|<=epsilon, then z'[a]-z'[j]>=delta-2epsilon, so delta>2epsilon is sufficient for the same unique argmax. This is conditional; the project has not measured a rigorous full-path epsilon bound. A tie has delta=0 and requires a tie rule; the retained Torch argmax chose the first/smaller-index maximum (1469), while topk ordering itself is not evidence of that rule.

For a normalized binary format with precision p and binade [2^e,2^(e+1)), spacing is 2^(e-p+1). Around 14, e=3: binary16 p=11 gives 0.0078125; binary32 p=24 gives 0.00000095367431640625. Their spacing ratio is 8192=2^13. Half a spacing bounds a single correctly rounded nearest-format conversion within this binade; it does not bound accumulated matrix/attention/cache error.

The retained FP16 hidden state evaluated with an FP32 lm_head gives z[1469]=13.993067741394043, z[7016]=13.994316101074219, a gap 0.001248359680176. Both round to binary16 13.9921875 (verified using CPU struct format e); the gap is below half the binary16 spacing 0.00390625. This restricted head calculation is not exact real-arithmetic ground truth and not a whole-model FP32 result.

The separate whole-model FP32 fresh no-cache diagnostic has margin 0.00006389617919921875 = 67 local FP32 spacings. It would imply argmax stability only under an independently justified perturbation bound epsilon<0.000031948089599609375. No such full-path bound was established. The old approximate 1e-5 discussion scale is not a proven universal error bound or flip threshold.

Replay: AR history/q1 and AR history/q5 both tie at 13.9921875 and select 1469; k4 history/q1,q1 ties at 14.0 and selects 1469; k4 history/q5 yields 13.9921875 versus 14.0 and selects 7016. This supports shape/history-sensitive rounding at a near tie, without isolating a single kernel fault. The two candidate values were checked against the retained original top5 records in this audit; no fresh model replay was run.

The FP32 observation agrees exactly across methods/repeats on these eight sources relative to FP32 AR. It does not prove arbitrary-input equivalence or FP16 equivalence: O-S-P1 output token 12 is 7016 in FP32 versus 1469 in the old FP16 AR record.

## 5. Mechanism evidence and limits

The frozen HF greedy branch takes target argmax logits, retains the matching draft prefix, appends the first target mismatch or all-accepted bonus, then truncates at remaining budget/EOS and crops the cache. Random-sampling speculative acceptance min(1,p/q) and residual [p-q]+ normalization are different mechanisms; they were not experimentally tested here (do_sample=false). N_matches is recomputed as committed_tokens-1 after terminal truncation in this fixed HF implementation.

Forward call counts can support the measured effective output-per-target-call n/F_target, and show that fewer target calls alone are not sufficient for faster wall time. They do not supply round-level proposed/accepted token counts, per-round costs, or an unbiased acceptance-rate estimate. No alpha, draft-cost/verification-cost fit or optimal-k claim is reconstructed from those counts.

Actual mechanism examples: on O-S-F1, FIXED_K4 makes 8 target and 28 draft calls in each repeat, commits 32 tokens, and takes median 0.635613500 s versus AR 0.910374850 s; effective committed output per target call is 32/8=4. On O-L-P1, it still reduces target calls from 32 to 14 but adds 49 draft calls; its median 1.192927800 s is slower than AR 0.924978450 s. HF_DYNAMIC on that same source uses 16 target plus 84 draft calls and median 1.727233250 s. These are measured counts and wall times, not isolated per-call cost estimates.

No CI, bootstrap, p-value, equivalence/noninferiority test, or significance result was computed in this revision. Eight purposively constructed synthetic sources are not a random sample of deployment requests; two technical repeats do not repair this. A future source-cluster paired bootstrap would resample source IDs with all methods/repeats/conditions together and recompute the chosen estimand, but even such an interval would not alone establish external validity. O-S-P1 was already exposed in debugging; omitting it is a sensitivity analysis, not a new holdout. Fixed k4 was not tuned against k=1,2,8. The evidence supports no established stable general benefit, not a proof that speculation has no benefit.

## 6. Checks and unexecuted work

- Input hashes, current frozen code hash, complete 16/80 unique rows, FP32/TF32 settings, exact output IDs and guards checked.
- Every original method-summary field independently reproduced; ratio weights/covariance identities and balanced-token throughput equality verified.
- All paired comparisons, three calibration decisions/cost pools, and original payback fields independently reproduced.
- Diagnostic arithmetic and CPU binary16 rounding checked; two retained candidate logits match original replay values. No model replay executed.

Unexecuted: GPU/model runs, new data collection, fresh holdout testing, inferential statistics and full-path floating-point error bounding.

## 7. Final bilingual manuscript review, 2026-12-06

Status: **passed within the mathematics and retained-evidence scope**. The independent arithmetic auditor read both current Markdown manuscripts against the retained recomputation and inspected the final corrections without editing either manuscript. No model or GPU experiment was run.

Reviewed snapshots (SHA256):

- `docs/manuscript/specdecode-full-paper-en.md`: `35d74668167f2ce8ec35bfc79ade17f3d2a568225af4c4fcfafc7a8997e05648`
- `docs/application/consultant-research-report-zh-20261130.md`: `15f4e65d28624ae0a1377f1b5249966ce43911ccc91e336b3e3c26ff7f709a63`

Review coverage: random-sampling acceptance/residual identity versus the actually tested greedy rule; the conditional constant-acceptance cost approximation; recorded timing boundaries including numerical guards; raw aggregate throughput and its special equivalence to source medians for two balanced repeats with 32-token outputs; both latency estimands and weights; technical-repeat range and paired sign changes; calibration costs and the repeat/pooled 5% rule; uncertainty-flag semantics; degradation and worst-case increases; acquisition versus timed generation; primary and inclusive payback arithmetic and its unvalidated uncertainty; the conditional argmax stability inequality; binary16/binary32 spacing and 67-ULP calculation; FP32-relative exactness and the changed twelfth output token; and explicit uncomputed-inference/holdout limitations.

Three review findings were resolved before this pass: the Chinese report now states the calibration cost formula and complete conservative selection rule; both manuscripts identify FP32 AR as the correctness reference and distinguish its token 7016 from the earlier FP16 token 1469; and throughput is explicitly defined from all logged requests with the two-repeat equivalence qualified. The Chinese all-AR table also distinguishes timing variation from control-path work rather than attributing the entire difference to noise.

No unresolved arithmetic error or unsupported mathematical guarantee was found in this scope. This pass does not certify PDF rendering, bibliography verification, model behavior on new inputs, inferential coverage or independent user mastery. This section is a post-generation review record; rerunning the recomputation script regenerates the preceding audit and requires preserving or renewing this snapshot-specific review.
