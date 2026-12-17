---
title: "When Speculation Does Not Pay: Correctness, Calibration, and Latency Heterogeneity on a Laptop GPU"
author: "SpecDecode-Lab"
date: "Technical Report - Mathematical revision, 6 December 2026"
documentclass: article
fontsize: 10pt
geometry: margin=0.82in
---

## Abstract

Speculative decoding can reduce serial target-model evaluations, but its wall-clock benefit depends on the draft model, verification shape, acceptance pattern, hardware, request length, and controller overhead. This paper reports a bounded engineering study of short-request speculative decoding on an NVIDIA RTX 4060 Laptop GPU. We compare ordinary autoregressive decoding (AR), fixed-length speculation with four draft tokens (fixed k4), the native Hugging Face dynamic assistant, a globally calibrated request-level selector (GLOBAL), and a selector conditioned only on input-length buckets (BUCKET). The target and draft models are Pythia-1.4B and Pythia-160M; decoding is greedy, batch size is one, inputs contain 32 or 96 tokens, and generation is capped at 32 tokens.

An FP16 protocol stopped after 5 of 80 planned observation requests because fixed k4 emitted a different twelfth token from AR. Controlled same-prefix replay showed that the disputed candidates formed a genuine near-tie: their margin in a fresh FP32 forward pass was 6.39e-5, far below the FP16 spacing near logits of magnitude 14. Shape-only and cache-history-only interventions did not reproduce the flip; their combination did. We therefore froze a one-change FP32 protocol without relaxing the exact-ID gate. All 16 calibration and 80 observation rows then produced identical token IDs across their required comparisons.

Correctness on the tested requests did not translate into stable acceleration. The ratio of mean AR latency to mean method latency was 1.011 for fixed k4 and 0.990 for the dynamic assistant. Per-source ratios ranged from 0.743 to 1.432 and from 0.536 to 1.696, respectively. The mean of source ratios gave 1.076 and 1.119, illustrating how aggregation choice can change the summary. GLOBAL and BUCKET selected AR for every observation request, so neither a bucket benefit nor a finite calibration payback was established. The contribution is a reproducible correctness-first evaluation and numerical case study, not a new speculative-decoding algorithm or a throughput claim.

## 1. Introduction

Autoregressive language-model generation commits tokens sequentially, so each additional token ordinarily requires another target-model evaluation. Speculative decoding uses a faster approximation model to draft candidate tokens and asks the target model to verify several positions together. Correct implementations preserve the target distribution while potentially reducing the number of expensive serial target calls [1, 2]. Whether this potential becomes a wall-clock gain is an empirical systems question: drafting, verification, cache operations, synchronization, and controller logic all consume time, and the useful balance can change with models, prompts, output length, precision, and hardware.

Existing work already adapts candidate length, uses confidence thresholds, selects configurations online, or optimizes tree shapes for particular devices [3-8]. Consequently, choosing a draft length from measured costs or disabling speculation is not by itself a new algorithmic contribution. We likewise treat our simple input-length lookup as an engineering heuristic, not a novel method. The unresolved question for this project is narrower and practical: under a consumer 8 GB laptop GPU, short inputs, short outputs, and a small target/draft pair, is there enough benefit to justify speculation and a calibration stage? If results vary across inputs, does an input-length bucket improve on a single global decision under the same calibration budget?

This question has a second constraint. Greedy assisted decoding should return the same token sequence as greedy AR when the target model supplies the same conditional argmax at every committed prefix. However, mathematically equivalent floating-point computations are not guaranteed to be bitwise identical when operation shapes or reduction orders differ [9]. Verification blocks and token-at-a-time decoding use different query shapes and cache histories. A latency result is therefore invalid for this study if those paths emit different token IDs, even when both outputs are finite and linguistically plausible.

We address three research questions. RQ1 asks whether fixed k4 or the native Hugging Face dynamic assistant reduces synchronized warm-generation latency relative to AR in this frozen FP32 setting. RQ2 asks whether a length-conditioned BUCKET policy provides any incremental benefit over GLOBAL when both reuse the same calibration calls. RQ3 asks what a real greedy-output disagreement reveals about finite-precision correctness and the design of performance gates. The study is exploratory: its statistical units are eight synthetic source prompts, not the two timing repeats, and it performs no confirmatory inference.

The study makes four bounded contributions. First, it implements a local doctor/calibrate/run pipeline with frozen model revisions, raw JSONL, configuration and data hashes, shared calibration, selector serialization, failure records, and strict analysis guards. Second, it compares AR, a prespecified fixed k4 baseline, the native dynamic assistant, GLOBAL, and BUCKET while keeping both models resident and charging request-level selection overhead. Third, it retains and diagnoses an FP16 exact-ID failure through same-prefix replay and single-factor shape/cache interventions, then evaluates a one-change FP32 protocol. Fourth, it reports source-level latency heterogeneity, two aggregation estimands, target-call counts, calibration cost, and payback boundaries without converting a negative result into a speed claim.

![The study preserved the stopped FP16 run, used its first mismatch only for diagnosis, froze a one-change FP32 protocol, and completed a new pilot. The result is correctness on the tested FP32 requests without stable evidence of acceleration.](../../results/full-paper-assets/figure-1-protocol-timeline.pdf)

## 2. Background and Related Work

### 2.1 Draft-and-verify decoding

Leviathan, Kalman, and Matias formalized speculative decoding as a draft-and-verify procedure that can preserve the output distribution of a target autoregressive model while exploiting parallel verification [1]. Chen et al. independently described speculative sampling with an adjusted rejection step [2]. These results establish the algorithmic basis for lossless acceleration, but they do not guarantee that two different finite-precision target-model execution shapes will produce bitwise-identical logits or the same greedy argmax on a particular GPU.

The practical speed condition is a cost balance. Drafting must be sufficiently cheap, enough candidates must be accepted, and the target must verify them efficiently enough to offset draft and coordination overhead. For short outputs, there are fewer rounds over which to amortize setup and policy costs. This motivates measuring complete synchronized request latency rather than treating accepted length as a sufficient performance proxy.

### 2.2 Verification rules and the acceptance-cost trade-off

The following formulas make explicit what verification guarantees and what the cost model assumes. Let $h$ be a committed token prefix, $V$ the vocabulary, $p_i(v)=p(v\mid h,x_{<i})$ the target distribution, and $q_i(v)$ the draft distribution at candidate position $i$. For random sampling, a proposed $x_i\sim q_i$ is accepted with probability [1, 2]

$$
a_i(x_i)=\min\{1,p_i(x_i)/q_i(x_i)\},\qquad
r_i(v)=\frac{[p_i(v)-q_i(v)]_+}{\sum_{u\in V}[p_i(u)-q_i(u)]_+}. \tag{1}
$$

Here $[b]_+=\max(b,0)$ and $r_i$ is used only after rejection; the denominator is positive whenever rejection has positive probability. The accepted probability mass for token $v$ is $\min(p_i(v),q_i(v))$. Rejection has total probability $Z_i=\sum_v[p_i(v)-q_i(v)]_+$, so correction contributes $Z_i r_i(v)=[p_i(v)-q_i(v)]_+$. Their sum is $p_i(v)$. This establishes the one-position distribution identity; applying it at successive committed prefixes yields the algorithmic guarantee. It does not require the same sampled sequence under the same random seed, nor does it guarantee equality between numerically different realizations of $p_i$.

Our experiments use greedy decoding, not the random test in (1). With a fixed tie rule, define $g_i=\arg\max_{v\in V}p_i(v)$ and

$$
J=\min\bigl(\{i\in\{1,\ldots,k\}:x_i\ne g_i\}\cup\{k+1\}\bigr),
\qquad A=J-1. \tag{2}
$$

The first $A$ draft tokens are committed. If $J\le k$, the target correction $g_J$ is committed and the remaining draft suffix is discarded; if $J=k+1$, an extra target token is committed. Thus a round emits $A+1$ tokens before EOS or the remaining output budget truncates it. As a teaching example, a draft `A B C` against target continuation `A B X Y` commits `A B X`; `C` is rejected and `Y` still needs the next committed-prefix evaluation. This example is illustrative, not an experimental row or a completed user learning assessment. Identical target argmax values at every committed prefix imply greedy sequence equality by induction, even if draft quality is poor.

To connect acceptance to cost, suppose the conditional probability that the next candidate is accepted, given that all earlier candidates were accepted, is a constant $\alpha$. For a fixed $k$, no EOS, and enough remaining output budget, the tail-sum identity gives [1, Section 3]

$$
E[A+1]=\sum_{j=0}^{k}P(A\ge j)=\sum_{j=0}^{k}\alpha^j
=\begin{cases}(1-\alpha^{k+1})/(1-\alpha),&\alpha<1,\\k+1,&\alpha=1.\end{cases} \tag{3}
$$

Let $d$ be seconds per draft step, $v(k)$ seconds per target verification block, $o(k)$ the other per-round overhead, and $t$ seconds per ordinary target decoding step. Under stationary round costs and long enough outputs, the approximate throughput ratio is

$$
S_{\mathrm{cost}}(k)\approx\frac{tE[A+1]}{kd+v(k)+o(k)},\qquad
S_{\mathrm{cost}}(k)>1\iff tE[A+1]>kd+v(k)+o(k). \tag{4}
$$

With $v(k)=t$, $o(k)=0$, and $c=d/t$, (4) reduces to the idealized $E[A+1]/(1+kc)$ model in [1]. Increasing $k$ increases possible accepted work but also adds draft work and can increase verification cost. For $k=4$, the numerator in (4) contains $1+\alpha+\alpha^2+\alpha^3+\alpha^4$; high acceptance alone cannot offset arbitrarily large costs. The pilot does not estimate a constant $\alpha$, $d$, or $v(k)$, and its 32-token cap violates a long-output approximation near termination. We therefore use (3)-(4) to explain the trade-off, not to predict this GPU's speed or infer an optimal $k$ from target-call counts.

### 2.3 Existing adaptive policies

Hugging Face introduced confidence-based dynamic speculation in assisted generation: drafting can stop before a configured maximum when assistant confidence falls below a threshold [3]. SpecDec++ formulates candidate-length choice as a decision problem and adds an acceptance-prediction head [4]. BanditSpec treats speculative configuration as an online bandit action and includes ordinary decoding in the action space [5]. Nightjar studies dynamic serving decisions, including turning speculation off and accounting for the cost of restarting the draft path [6]. Learning to Draft directly optimizes cycle throughput with co-adaptive policies rather than relying only on acceptance proxies [7]. Sequoia includes hardware-aware optimization of speculative tree shape [8].

These systems differ materially from our chain-drafting, batch-one, request-level pilot. We do not reproduce their training procedures, serving schedulers, tree construction, or theoretical guarantees. Their relevance is instead a novelty boundary: dynamic length, cost awareness, disabling speculation, and hardware-conditioned lookup already exist. Our contribution is the controlled evaluation and engineering evidence for one constrained setting.

### 2.4 Numerical reproducibility as a performance prerequisite

PyTorch documents that floating-point computations that are mathematically identical need not be bitwise identical, and that batched or sliced computation can differ from element-wise execution [9]. In assisted generation, the target verifies several candidate positions in one call, whereas AR typically advances one token at a time. The target distribution is an algorithmic object; the realized logits are produced by finite-precision kernels, cache states, and operation shapes. We therefore make exact token-ID equality an acceptance gate for performance analysis rather than assuming that finite logits or identical text semantics are sufficient.

## 3. System Design

### 3.1 Compared methods

Table 1 defines the five methods. AR runs the target without an assistant. Fixed k4 uses a constant four-token draft budget and disables the confidence early-stop threshold. HF dynamic uses the pinned Transformers assisted-generation path and its configured confidence behavior. GLOBAL and BUCKET are request-level selectors between AR and fixed k4; they do not alter draft length inside a request. GLOBAL uses all four calibration sources. BUCKET uses separate short and long groups, but reuses the same calibration model calls.

Table 1. Compared decoding methods and their interpretation.

| Method | Runtime action | Role in the study |
|---|---|---|
| AR | Target-only greedy decoding | Correctness and latency reference |
| Fixed k4 | Constant four-token draft blocks with target verification | Prespecified fixed baseline, not a development-selected best k |
| HF dynamic | Native assisted generation with confidence-controlled drafting | Strong existing dynamic baseline |
| GLOBAL | Select AR or fixed k4 once per request from pooled calibration | Tests whether calibration justifies speculation at all |
| BUCKET | Select AR or fixed k4 once per request using the 32/96-token bucket | Tests the incremental value of a length feature over GLOBAL |

### 3.2 Conservative calibration rule

GLOBAL and BUCKET use cost per generated token from calibration. Fixed k4 is selected only if the pooled and repeat-specific comparisons clear a prespecified 5% improvement rule with consistent source signs. Ranking reversal or insufficient evidence marks the policy uncertain and defaults to AR. The 5% value is an engineering safeguard, not a confidence level or statistical-significance threshold. Observation data are not used to change the rule, bucket boundary, or fixed k.

For calibration group $G$, method $m$, repeat $r$, measured generation time $t_{imr}$ and output count $n_{imr}$, define

$$
c_{Gmr}=\frac{\sum_{i\in G}t_{imr}}{\sum_{i\in G}n_{imr}},\qquad
c_{Gm,\mathrm{pool}}=\frac{\sum_{r,i\in G}t_{imr}}{\sum_{r,i\in G}n_{imr}}. \tag{5}
$$

The cost has units seconds/token. GLOBAL uses all four sources; BUCKET uses two per length group. The implementation checks $c_{G,k4,r}\le0.95c_{G,AR,r}$ for both repeats and for the pool, and rejects confidence if any source reverses the sign of its AR-minus-k4 token cost across repeats. Failure of this joint engineering rule selects AR with `uncertain=true`. This label encodes the rule outcome, not a posterior probability or a confidence interval. Missing or invalid data fail validation before policy fitting.

The acquisition cost is retained separately from model loading and warmup. For a baseline with an estimated per-request saving delta, descriptive payback divides the applicable upfront cost by delta; Section 6.5 distinguishes acquisition, fitting and inclusive accounting. When delta is non-positive, payback does not exist in the observed data. When savings are unstable or their uncertainty includes zero, a finite upper payback bound is not established.

### 3.3 Correctness and failure contract

Each observation source is executed as a block containing all five methods and two technical repeats in interleaved order. A block is accepted only if every row has finite raw logits, a valid binary attention mask, no runtime error, and identical output token IDs. Any mismatch stops the run and prevents the analyzer from producing a performance ranking or performance plot. Configuration load errors, missing rows, duplicate keys, changed input lengths, non-finite costs, corrupted JSONL, invalid guards, and unreconstructable policies are also rejected by the analysis guard suite.

## 4. Experimental Protocol

### 4.1 Hardware, software, and models

Experiments ran locally on an NVIDIA GeForce RTX 4060 Laptop GPU with 8,188 MiB reported memory and compute capability 8.9. The frozen environment used driver 572.16, PyTorch 2.8.0+cu126, Transformers 5.24.1, and Accelerate 1.16.0. Pythia-1.4B at revision `fedc38a16eea3bd36a96b906d78d11d2ce18ed79` was the target; Pythia-160M at revision `50f5173d932e8e61f858120bcb800b97af589f46` was the draft. Weight files, tokenizer vocabulary, code, protocol, and input manifest were hash-bound in the freeze.

Protocol v3.6 used FP32 weights, KV cache, attention, and activations for both models and all methods, with TF32 disabled. Batch size was one and decoding was greedy. Inputs contained 32 or 96 tokens, and generation used at most 32 new tokens. Peak allocated GPU memory during the bounded FP32 feasibility check was approximately 5.93 GiB.

### 4.2 Data and experimental units

The calibration set contained four AI-authored synthetic sources: two short and two long. The observation set contained eight different synthetic sources: four short and four long. They were not deployment traffic and were not sampled from a defined population. Each source was run twice per method. The source is the descriptive statistical unit; the two runs measure timing repeatability and are not treated as independent texts. No formal confidence interval or hypothesis test is reported.

O-S-P1, the first short observation source, was exposed by the v3.5 failure. It remained in the prespecified v3.6 observation set for protocol comparability, but it is not a fresh holdout. The paper therefore reports core fixed-k4 and HF summaries both with all eight sources and with O-S-P1 excluded.

### 4.3 Timing and aggregation

The primary latency is synchronized warm generation plus request-level selector time. It includes prefill within generation, runtime numerical guards, and the final CUDA synchronization. It excludes model loading, tokenization, input transfer, configuration reset, external telemetry calls, and output conversion, so it is not end-to-end service latency or an uninstrumented kernel benchmark. Both target and draft models remain resident for all methods. Within each source and method, the two repeats are summarized by their median.

Two descriptive aggregations are reported. The ratio of mean source latencies is the mean AR source latency divided by the mean method source latency. The mean of source ratios first computes AR latency divided by method latency for each source and then averages those eight ratios. These estimands answer different questions and need not agree because latency ratios are nonlinear.

For source $i=1,\ldots,n$ ($n=8$), method $m$, and repeat $r=1,2$, let $L_{imr}$ be recorded warm-generation seconds plus selector seconds, $\ell_{im}=\operatorname{median}_{r}L_{imr}$, and $N_{imr}$ the output token count (32 throughout this observation run). With two repeats this median equals their arithmetic mean; it has no outlier robustness beyond averaging two measurements. CUDA synchronization brackets generation to avoid measuring only asynchronous launch time [10]. The implemented estimators are

$$
\bar L_m=\frac1n\sum_i\ell_{im},\quad
Q_m=\frac{\sum_{i,r} N_{imr}}{\sum_{i,r}L_{imr}},\quad
s_{im}=\frac{\ell_{i,AR}}{\ell_{im}},\quad
R_m=\frac{\bar L_{AR}}{\bar L_m},\quad
M_m=\frac1n\sum_i s_{im}. \tag{6}
$$

$Q_m$ is total generated tokens divided by total timed seconds, not concurrent serving throughput or the arithmetic mean of per-request throughput. Here, balanced two-repeat measurements and constant output lengths imply $Q_m=(n\times32)/\sum_i\ell_{im}=32/\bar L_m$, hence $Q_m/Q_{AR}=R_m$. This source-median equivalence need not hold with more repeats, missing rows or different output lengths. A speed ratio $s$ corresponds to fractional latency saving $1-1/s$, not $s-1$. Two further descriptive measures are the source degradation fraction $D_m$ and worst latency increase $W_m$:

$$
D_m=\frac1n\sum_i\mathbf1\{s_{im}<1\},\qquad
W_m=\max_i\left(\frac1{s_{im}}-1\right). \tag{7}
$$

The runtime failure fraction is executed rows with an error divided by all executed rows; correctness mismatches are reported separately and stop performance analysis. Unexecuted rows after a stop are not successes or additional failure trials.

To understand the weighting exactly, rewrite (6) as

$$
R_m=\sum_i w_{im}s_{im},\qquad
w_{im}=\frac{\ell_{im}}{\sum_j\ell_{jm}},\qquad\sum_iw_{im}=1. \tag{8}
$$

$R_m$ describes the elapsed-time ratio for completing one representative request from each source. As a weighted mean of relative effects, it assigns greater weight to sources that take longer under method $m$. $M_m$ instead gives every source ratio weight $1/n$. Under hypothetical random source sampling these target a ratio of expected latencies and an expected latency ratio, respectively; here they summarize only the fixed eight-source workload. Equation (8) holds without stochastic noise. Opposite directions are therefore not, by themselves, evidence of measurement noise.

### 4.4 Replication, variability, and inference

The source prompt is the unit for describing workload diversity; all methods share that source and its target continuation. Repeating its timing does not add a new input. Method comparisons are paired within source, while the two technical repeats probe execution variability. Blocking/interleaving helps control nuisance drift [11], but neither it nor a larger row count converts synthetic convenience prompts into a representative deployment sample. Benchmarking methodology likewise distinguishes repetition at different levels of execution [12]. We did not replicate independent sessions or devices.

For direct repeatability evidence we compute

$$
V_{im}=\frac{\max_rL_{imr}-\min_rL_{imr}}{\ell_{im}},\qquad
d_{ir}^{(b,m)}=L_{ibr}-L_{imr},\qquad
\widehat\delta_{b,m}=\frac1n\sum_i\frac12\sum_{r=1}^{2}d_{ir}^{(b,m)}. \tag{9}
$$

$V_{im}$ is a relative two-run range, not a coefficient of variation or confidence interval. Positive $d$ favors method $m$ against baseline $b$. A within-source sign reversal across repeats is evidence of an unstable measured comparison on that source. Variation in $s_{im}$ across different prompts is source-level heterogeneity, which may contain measurement variation but cannot be decomposed causally with this design. A useful policy must predict advantageous actions from permissible calibration information and save time after selection overhead; neither heterogeneity nor noise alone establishes that ability.

No confidence interval, significance test, equivalence test, or bootstrap interval is calculated in this revision. Small $n$ does not make every interval mathematically impossible, but the selected synthetic sources, only two repeats, absent independent sessions, and exposed diagnostic source do not support a population-level coverage claim. A source bootstrap would resample these eight particular sources, not repair representativeness or exposure. Such calculations would require an explicitly stated inferential target and assumptions; they are deferred rather than presented as completed verification.

## 5. Numerical Correctness Case Study

### 5.1 The stopped FP16 run

The initial v3.5 protocol kept model weights and KV cache in FP16 while computing attention scores and softmax in FP32 after stock eager FP16 attention produced non-finite behavior. Calibration completed, but the first observation block failed. AR, GLOBAL, BUCKET, and HF dynamic produced the same 32-token continuation for O-S-P1; fixed k4 differed at the twelfth generated token, choosing token 7016 where AR chose 1469. Both paths had finite logits. The run stopped after five executed rows, leaving 75 planned rows unexecuted.

The analyzer retained the failure and refused to create a speed ranking. This distinction matters: identical EOS tokens can arise from a shared numerical failure, while finite logits can still lead to a different argmax. Neither condition substitutes for an exact output comparison.

### 5.2 Same-prefix diagnosis

At the disputed 43-token prefix, the recorded FP16 AR path assigned 13.9921875 to both candidates and selected the lower index, 1469. The fixed-k4 verification path assigned 14.0000000 to token 7016 and 13.9921875 to token 1469, a difference of one FP16 spacing at that magnitude. Replaying the recorded target-call sequences reproduced the candidate values stored in the original top-five records.

We then changed query shape and cache history separately. An AR cache followed by a five-position verification-shaped query still selected 1469. A fixed-k4 cache history followed by one-token queries also selected 1469. Only the original combination of verification shape and cache history selected 7016. Cache tensors differed from position 0 at layer 1 and above, but the experiment did not separately isolate prefill length or identify a unique faulty kernel. Applying an FP32 language-model head to the AR path's FP16 hidden state ranked 7016 first by 0.00125, already below half an FP16 step near 14.

![The FP16 fixed-k4 path moved token 7016 one representable FP16 step above token 1469. Shape-only and history-only interventions returned ties resolved as token 1469. A fresh full FP32 forward selected 7016 by only 6.39e-5.](../../results/full-paper-assets/figure-2-near-tie-diagnostic.pdf)

### 5.3 One-change FP32 protocol

Let $z\in\mathbb R^{|V|}$ be a reference logit vector, $v^*=\arg\max_v z_v$ its unique winner, $\Delta=z_{v^*}-\max_{v\ne v^*}z_v$ its top-two margin, and $\widetilde z=z+e$ another computation with $\|e\|_\infty\le\epsilon$. For every competitor,

$$
\widetilde z_{v^*}-\widetilde z_v
\ge z_{v^*}-z_v-2\epsilon\ge\Delta-2\epsilon.
\quad \Delta>2\epsilon\ \Longrightarrow\ \arg\max\widetilde z=v^*. \tag{10}
$$

This is a sufficient stability condition, derived from the triangle inequality, not a fitted error bound. At equality a tie is possible; failure of the condition does not imply a flip. In particular, no uniform $\epsilon$ bound for this network was established.

For positive normal binary numbers in the binade $[2^e,2^{e+1})$ with precision $b$ including the implicit leading bit, the adjacent-number spacing is $\operatorname{ulp}_b(z)=2^{e-(b-1)}$. Binary16 has $b=11$ and binary32 $b=24$ [13, 14]. Near 14, $e=3$, hence

$$
\operatorname{ulp}_{16}=2^{-7}=0.0078125,\qquad
\operatorname{ulp}_{32}=2^{-20}=9.5367431640625\times10^{-7}. \tag{11}
$$

One correctly rounded, round-to-nearest conversion within this binade has at most half an ulp of rounding error; an entire network does not. The observed fresh FP32 margin, $6.389617919921875\times10^{-5}$, equals 67 local FP32 ulps and only $67/8192\approx0.00818$ FP16 ulps. Figure 2's FP16 jump is exactly one local FP16 ulp. This scale comparison explains sensitivity, but treating the FP32 forward as an exact-real oracle or substituting half an ulp for the network error $\epsilon$ in (10) would be unjustified.

A fresh full FP32 forward on the exposed prefix gave logits 14.0185671 and 14.0185032 for tokens 7016 and 1469, a margin of 6.39e-5. Together with the replay, this is consistent with path-dependent finite-precision effects near a small margin. The observed shape/history dependence does not isolate the responsible arithmetic operations, establish a cache bug or a single defective kernel, or guarantee general bitwise equivalence in FP32.

Protocol v3.6 changed one factor: both models and all methods used FP32 weights, KV cache, attention, and activations. Model revisions, inputs, methods, fixed k, dynamic settings, selector rules, thresholds, seeds, token budgets, guards, and stop rules remained fixed. A regression test failed under the frozen v3.5 code and passed under v3.6. The new freeze was recorded before calibration or observation.

## 6. Results

### 6.1 Calibration selected AR everywhere

All 16 calibration calls completed with exact output agreement. The pooled GLOBAL costs were approximately 0.02865 seconds per generated token for AR and 0.03192 for fixed k4. The short bucket gave 0.02836 versus 0.03221; the long bucket gave 0.02894 versus 0.03163. GLOBAL and both BUCKET groups therefore selected AR and were marked uncertain. The retained calibration acquisition cost was 17.174 seconds; warmup plus acquisition and fitting was 19.809 seconds before serialization.

For a concrete application of (5), the pooled k4 cost is $0.03191870$ s/token, while the rule requires at most $0.95\times0.02865014=0.02721763$ s/token. The candidate misses this criterion before any claim about statistical significance. Both policies reuse the same 16 calibration calls, so their acquisition costs must not be counted twice when comparing BUCKET with GLOBAL.

### 6.2 Tested-request correctness

All 80 observation rows completed without runtime errors. Every row recorded finite raw logits and a valid binary attention mask. For each of the eight sources, all five methods and both repeats emitted the same token-ID sequence. Together with the 16 calibration rows, v3.6 produced exact agreement on all 96 required requests. This is evidence for the tested conditions, not a proof of general equivalence.

The reference is FP32 AR: O-S-P1's twelfth generated token is 7016, whereas the earlier FP16 AR emitted 1469. The gate therefore establishes agreement within the tested FP32 protocol, not agreement across precisions or with exact-real arithmetic.

### 6.3 Latency summaries

Table 2 reports the primary latency summaries. Fixed k4 had a ratio of mean latencies of 1.011, a 1.1% descriptive advantage, while the mean of source ratios was 1.076. HF dynamic had a ratio of means of 0.990, a 1.0% descriptive disadvantage, while its mean of source ratios was 1.119. The opposite directions for HF dynamic are not a contradiction: source latencies receive different implicit weights under the two estimands. They are evidence that one headline ratio is fragile in this small heterogeneous pilot.

Table 2. FP32 observation latency. Ratios above one favor the method. Ranges are across eight source medians; repeats are not independent samples.

| Method | Ratio of mean latencies | Mean of source ratios | Source range | Sources slower than AR | Selector action |
|---|---:|---:|---:|---:|---|
| Fixed k4 | 1.011 | 1.076 | 0.743-1.432 | 3/8 | Fixed k4 |
| HF dynamic | 0.990 | 1.119 | 0.536-1.696 | 3/8 | Native dynamic |
| GLOBAL | 1.001 | 1.001 | 0.992-1.016 | 5/8 | AR on 16/16 rows; uncertain |
| BUCKET | 0.997 | 0.997 | 0.988-1.010 | 7/8 | AR on 16/16 rows; uncertain |

Excluding exposed O-S-P1 did not create a stable overall direction. Fixed k4 had a ratio of means of 0.990 and a mean of source ratios of 1.060. HF dynamic had 0.984 and 1.131. GLOBAL and BUCKET are AR executions selected by different lookup paths. Their near-one ratios contain measured timing variation and control-path work, which this design does not isolate causally; they do not demonstrate speculative-decoding effectiveness or equivalence to AR.

![Source-level latency effects were heterogeneous. Fixed k4 and HF dynamic both helped some sources and hurt others; three of eight sources were slower than AR for each speculative baseline.](../../results/full-paper-assets/figure-3-source-latency-ratios.pdf)

The mean representative AR latency is $0.92194389$ s and fixed k4 latency $0.91161446$ s. Equation (6) gives $R_{k4}=0.92194389/0.91161446=1.01133092$, $Q_{AR}=32/0.92194389=34.7093$ tokens/s, and $Q_{k4}=35.1026$ tokens/s. The exact relative latency reduction is $1-1/R_{k4}=1.1204\%$. For HF dynamic, $\bar L=0.93131026$ s and $Q=34.3602$ tokens/s. These are warm single-request workload summaries, not a new service throughput experiment.

On O-S-F1, $\ell_{AR}=0.91037485$ s and $\ell_{HF}=0.53686005$ s: $s=1.69573961$, a $41.03\%$ latency reduction. On O-L-P1, the corresponding times are $0.92497845$ and $1.72723325$ s: $s=0.53552608$, an $86.73\%$ increase. The latter source receives approximately $23.18\%$ weight in $R_{HF}$, but only $12.5\%$ in $M_{HF}$. This concrete weighting explains how $R_{HF}=0.98994281$ and $M_{HF}=1.11914586$ can coexist. Both speculative baselines have $D=3/8=37.5\%$; their worst increases are $34.62\%$ (fixed k4) and $86.73\%$ (HF).

The maximum within-source two-repeat range in (9) is $2.90\%$ for AR, $8.58\%$ for fixed k4, and $12.18\%$ for HF dynamic. For HF versus AR on O-S-C1, paired savings change from $+0.00291030$ s to $-0.05488880$ s. These observations provide direct repeatability evidence independently of the aggregation difference. All 80 executed observation rows have zero runtime errors; this observed failure fraction is not a reliability guarantee.

### 6.4 Target calls and mechanism evidence

Table 3 links latency ratios to the median number of target forward calls. AR uses 32 target calls for a 32-token continuation. Fixed k4 used between 8 and 15; HF dynamic used between 4 and 16. Fewer target calls generally coincided with larger gains, but this relationship was not sufficient: total latency also included draft calls, variable verification shapes, and runtime overhead.

Table 3. Source-level latency ratios and target forward calls. A ratio above one favors speculation.

| Source | Fixed k4 ratio | Fixed target calls | HF ratio | HF target calls |
|---|---:|---:|---:|---:|
| O-S-P1 | 1.190 | 9 | 1.033 | 10 |
| O-S-C1 | 0.802 | 13 | 0.972 | 14 |
| O-S-F1 | 1.432 | 8 | 1.696 | 4 |
| O-S-P2 | 1.036 | 11 | 1.248 | 10 |
| O-L-P1 | 0.775 | 14 | 0.536 | 16 |
| O-L-C1 | 1.277 | 8 | 1.115 | 6 |
| O-L-F1 | 1.354 | 8 | 1.579 | 4 |
| O-L-P2 | 0.743 | 15 | 0.775 | 15 |

![Fewer target forward calls were associated with better latency ratios, but target-call reduction alone did not determine wall-clock benefit. Drafting and verification overhead remained material.](../../results/full-paper-assets/figure-4-target-calls-vs-speed.pdf)

### 6.5 Calibration payback

Let $C_{b,m}$ be extra upfront seconds required to deploy policy $m$ rather than baseline $b$, including only costs not already shared. For $N$ future requests and constant mean saving $\delta_{b,m}$, the assumed net time saving and continuous break-even count are

$$
B(N)=N\delta_{b,m}-C_{b,m},\qquad
N^*=\frac{C_{b,m}}{\delta_{b,m}}\quad(\delta_{b,m}>0). \tag{12}
$$

The smallest integer count with nonnegative saving is $\lceil N^*\rceil$. With positive cost and $\delta\le0$, no finite count breaks even. This derivation assumes the future workload mix and runtime costs remain comparable; calibration does not guarantee either assumption. If a valid saving interval were $[a,b]$ with $a>0$, fixed-cost payback would lie in $[C/b,C/a]$; if the interval reached zero, no finite upper bound would follow. This is a conditional uncertainty rule only: no such interval was computed here.

Because GLOBAL and BUCKET selected AR on every observation row, this pilot contains no demonstrated speculative-selector gain to amortize. GLOBAL versus AR showed a positive paired point estimate of only 0.000959 seconds per request, which would imply approximately 17,916 requests to repay acquisition plus policy fitting/bookkeeping or 20,664 under the inclusive cost. Only three of eight sources had positive savings, and no finite uncertainty bound was established. BUCKET versus AR had negative mean savings and therefore no observed payback. These numbers combine measured timing variation, control-path overhead and calibration accounting under an all-AR policy; they are not evidence that calibration pays.

The saved analyzer uses $C_{AR,GLOBAL}=17.174573999946$ s for acquisition plus policy fitting/bookkeeping, slightly above acquisition alone ($17.174483499955$ s). Substituting $\widehat\delta=0.000958631237$ s/request into (12) yields $17915.725$ requests, rounded upward to 17,916. Including warmup and recorded deployment bookkeeping gives $C=19.809069499956$ s and 20,664 requests. BUCKET has $\widehat\delta=-0.002995449984$ s/request. BUCKET versus GLOBAL has mean saving $-0.003954081221$ s/request, with shared acquisition cancelled. These point calculations have no validated payback interval; the tiny positive GLOBAL estimate cannot establish an all-AR controller benefit.

Acquisition is an outer wall-clock measurement: the 16 timed generations sum to $15.505621900$ s, while acquisition is $17.174483500$ s. The $1.668861600$ s difference includes telemetry, setup, checking and logging; it is not an estimate of draft-model cost. Inclusive cost also includes the recorded benchmark warmups, including HF dynamic, and serialization. It is an experiment-accounting scenario, not a measured minimum production setup cost; model loading and tokenization are excluded.

## 7. Discussion

### 7.1 Correctness is part of performance engineering

The v3.5 failure shows why lossless decoding must be verified at the realized numerical level. Algorithmic verification can be correct while distinct finite-precision target executions choose different greedy tokens at a near-tie. Relaxing the equality criterion after observing the mismatch would have changed the research question. Retaining the stopped run and freezing a one-change protocol made the later performance comparison interpretable.

The FP32 revision restored exact agreement on the tested requests, but it also changed the system being benchmarked. FP32 doubles bytes per stored weight or KV-cache element relative to FP16 and can shift the balance between drafting and verification; actual memory traffic was not profiled. The v3.6 latency results therefore cannot be used as a proxy for a correct FP16 implementation. The repair prioritised a trustworthy pilot over the most deployment-relevant precision.

### 7.2 Acceptance and target-call counts are necessary but insufficient

Sources with four to eight target calls generally favored speculation, while sources with fourteen to sixteen often did not. This is consistent with the basic mechanism: accepted drafts reduce serial target evaluations. Yet the scatter is not a deterministic curve. The draft model still runs autoregressively, the target verifies variable blocks, and cache manipulation and framework bookkeeping consume time. A controller optimized only for accepted length can therefore choose a configuration that reduces target calls without minimizing the complete request latency.

### 7.3 Why the calibrated selectors did nothing

The calibration sources made fixed k4 more expensive than AR in pooled, short, and long summaries, so the conservative rule returned AR. This is a valid negative result rather than a failed controller execution. BUCKET had no opportunity to improve over GLOBAL because both selected the same action. Creating a difference by changing the bucket boundary or threshold after observing results would confound exploration with evaluation.

### 7.4 Aggregation choice is a substantive decision

The ratio of means estimates performance for an average source latency under equal source weighting before taking the ratio. The mean of ratios treats each source's relative effect equally, regardless of its absolute latency. When effects vary widely, these summaries can disagree. Reporting both, together with all source points, prevents a single headline speedup from hiding regressions or overweighting favorable cases.

Three questions must remain separate. Equation (8) explains aggregation algebra even with noiseless timings. Equation (9) measures repeat instability, illustrated by the O-S-C1 sign reversal. Policy value requires a calibrated rule to choose useful actions on unseen requests and amortize its own costs. The present policies chose only AR, and no independent final holdout was collected. Consequently, this pilot has not established stable deployable gains; it has not proved that speculative decoding, input-length features, or calibration can never help.

## 8. Limitations and Reproducibility

The experiment contains eight AI-authored observation sources, two technical repeats per method, one target/draft pair, one laptop GPU, batch size one, greedy decoding, and a maximum of 32 new tokens. It has no formal holdout after O-S-P1 exposure, no random sample from a deployment population, no confidence intervals, no p99 analysis, no concurrency, and no real service traffic. Fixed k4 was prespecified for the overnight pilot; it was not the best k selected from a development grid. The study therefore cannot establish a general consumer-GPU boundary or compare against the strongest tuned fixed-k baseline.

The FP16 diagnosis isolates the joint importance of query shape and cache history for one prefix, but it does not identify a single kernel, prove that prefill length is the cause, or show how often such near-ties occur. FP32 exact agreement across the tested requests does not guarantee bitwise agreement for arbitrary inputs. The independent acceptance audit also found that invoking the PowerShell wrapper through `powershell.exe -File` mis-parses `--out`, although the documented direct PowerShell invocation works. This launcher portability issue remains open.

Reproduction evidence includes frozen code/config/data hashes, exact model revisions and weight hashes, raw calibration and observation JSONL, completion records, a strict run audit, analysis-guard fixtures, regression tests, smoke evidence, generated-figure scripts, and independent review reports. The project is not yet packaged as an open-source release: it lacks a Git history, license, installation metadata, and a final global manifest for the post-report directory.

## 9. Contribution and Authorship Boundary

Speculative decoding, confidence-based dynamic drafting, cost-aware configuration, and fallback to AR are prior ideas [1, 3-8]. Our use of FP32 execution is an implementation repair and is not claimed as novel. This project contributes a bounded local implementation, a correctness-first protocol, a retained numerical counterexample, controlled diagnostic evidence, and an exploratory negative performance result. It does not contribute a new decoding algorithm, a CUDA kernel, a proven upstream bug, or a general acceleration result.

The user set the research objective, hardware and time constraints, comparison framework, truthfulness requirements, and independent-review rules. AI agents assisted with code, synthetic inputs, experiment execution, evidence retrieval, review, analysis, and writing. The user has not yet completed the required hand calculation, parameter-change explanation, or raw-log recomputation; personal mastery is therefore not treated as verified authorship of the full implementation.

The 6 December revision adds formulas and recomputes existing logs without new model runs. Paper-writing and PDF workflows supported editing; the experimental-design workflow from Scientific Agent Skills [15] informed the replication and inference checks. Workflow use is assistance, not evidence of experimental validity. Archived originals and the revision manifest retain the distinction between this explanatory revision and the frozen v3.6 experiment.

## 10. Conclusion

On this RTX 4060 Laptop GPU, Pythia model pair, FP32 runtime, batch-one greedy setting, and small synthetic pilot, speculative decoding did not show a stable aggregate latency advantage. Fixed k4 was approximately at parity by one summary and favorable by another; the native dynamic assistant changed direction across the same summaries; both methods showed large source-level gains and regressions. GLOBAL and BUCKET correctly defaulted to AR, leaving no evidence of bucket value or calibration payback.

The stronger result was methodological. An exact-ID gate exposed a real FP16 near-tie disagreement that finite-logit checks would have missed. Controlled replay narrowed the mechanism to the combination of query shape and cache history, and a one-change FP32 protocol restored equality on all tested requests without relaxing the gate. For small-system inference studies, negative speed results, numerical counterexamples, and explicit aggregation choices can be more informative than a single optimized throughput number.

## References

[1] Y. Leviathan, M. Kalman, and Y. Matias, “Fast Inference from Transformers via Speculative Decoding,” in Proceedings of the 40th International Conference on Machine Learning, PMLR 202, pp. 19274-19286, 2023. <https://proceedings.mlr.press/v202/leviathan23a.html>

[2] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper, “Accelerating Large Language Model Decoding with Speculative Sampling,” arXiv:2302.01318, 2023. <https://arxiv.org/abs/2302.01318>

[3] Hugging Face, “Faster Assisted Generation with Dynamic Speculation,” official engineering article, 8 October 2024, accessed 30 November 2026. <https://huggingface.co/blog/dynamic_speculation_lookahead>

[4] K. Huang, X. Guo, and M. Wang, “SpecDec++: Boosting Speculative Decoding via Adaptive Candidate Lengths,” arXiv:2405.19715, 2024; later published at COLM 2025. <https://arxiv.org/abs/2405.19715>

[5] Y. Hou et al., “BanditSpec: Adaptive Speculative Decoding via Bandit Algorithms,” in Proceedings of the 42nd International Conference on Machine Learning, PMLR 267, 2025. <https://proceedings.mlr.press/v267/hou25h.html>

[6] R. Li, Z. Zhang, L. Zhang, H. Wang, X. Fu, and Z. Lai, “Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving,” Journal of Systems Architecture, article 103889, 2026. <https://doi.org/10.1016/j.sysarc.2026.103889>

[7] J. Zhang et al., “Learning to Draft: Adaptive Speculative Decoding with Reinforcement Learning,” International Conference on Learning Representations, 2026. <https://arxiv.org/abs/2603.01639>

[8] Z. Chen et al., “Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding,” arXiv:2402.12374, 2024. <https://arxiv.org/abs/2402.12374>

[9] PyTorch, “Numerical Accuracy,” PyTorch 2.8 documentation, accessed 30 November 2026. <https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html>

[10] PyTorch, “CUDA Semantics: Asynchronous Execution,” PyTorch 2.8 documentation, accessed 6 December 2026. <https://docs.pytorch.org/docs/2.8/notes/cuda.html#asynchronous-execution>

[11] NIST/SEMATECH, “Randomized Block Designs,” e-Handbook of Statistical Methods, Section 5.3.3.2, accessed 6 December 2026. <https://www.itl.nist.gov/div898/handbook/pri/section3/pri332.htm>

[12] T. Kalibera and R. Jones, “Rigorous Benchmarking in Reasonable Time,” Proceedings of ISMM 2013, pp. 63-74, 2013. <https://doi.org/10.1145/2491894.2464160>

[13] NVIDIA, “Floating Point and IEEE 754,” CUDA 12.6 documentation, accessed 6 December 2026. <https://docs.nvidia.com/cuda/archive/12.6.0/floating-point/index.html>

[14] NVIDIA, “__half,” CUDA Math API archived documentation, accessed 6 December 2026. <https://docs.nvidia.com/cuda/archive/12.5.1/cuda-math-api/struct____half.html>

[15] T. Kassis, V. Agarwal, Y. He, D. Patel, and A. M. Brueckner, “Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents,” arXiv:2609.00065, 2026. <https://doi.org/10.48550/arXiv.2609.00065>

