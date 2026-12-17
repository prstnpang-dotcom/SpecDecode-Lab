"""Generate the v3.6 bilingual case report (md + PDF) from retained evidence.
All numbers are read from raw/derived evidence files; v3.5 versions are archived in
docs/history/manuscript-v35 and output/pdf/archive-v35."""
from pathlib import Path
import json, hashlib, html, statistics
R = Path(__file__).resolve().parents[1]
O = R / 'output/pdf'; D = R / 'docs/manuscript'; F = R / 'results/pilot-v36-report'; F.mkdir(parents=True, exist_ok=True)
SC = R / 'evidence/verification/v36-shape-cache-20261129T163022304419Z/result.json'
FP = R / 'evidence/verification/v36-fp32-feasibility-20261129T163132096599Z/result.json'
SUM = R / 'results/pilot-v36-analysis-01/summary.json'
OBS = R / 'results/pilot-v36-observation-01/runs.jsonl'
CAL = R / 'results/pilot-v36-calibration-01/policy.json'
FIG1 = R / 'results/pilot-v35-failure-report/figure-1-logit-diagnostic.png'
sc = json.loads(SC.read_text()); fp = json.loads(FP.read_text()); sm = json.loads(SUM.read_text()); pol = json.loads(CAL.read_text())
rows = [json.loads(l) for l in OBS.read_text().splitlines()]
ledger = sum(r['seconds'] for r in json.loads((R / 'evidence/runtime/gpu-budget.json').read_text()))

# ---- derived numbers -------------------------------------------------------
cond = {c['name']: c for c in sc['conditions']}
src = sm['sources']; med = sm['source_median_seconds']
def ratio_of_means(m, s): return statistics.mean(med['AR'][x] for x in s) / statistics.mean(med[m][x] for x in s)
def mean_of_ratios(m, s): return statistics.mean(med['AR'][x] / med[m][x] for x in s)
excl = [x for x in src if x != 'O-S-P1']
tcalls = {m: {x: statistics.median(r['forward_counts']['target'] for r in rows if r['source_id'] == x and r['method'] == m) for x in src} for m in ('FIXED_K4', 'HF_DYNAMIC')}
perf = {m: dict(rom=ratio_of_means(m, src), mor=mean_of_ratios(m, src), rom7=ratio_of_means(m, excl), mor7=mean_of_ratios(m, excl),
               lo=min(med['AR'][x] / med[m][x] for x in src), hi=max(med['AR'][x] / med[m][x] for x in src),
               slower=sum(med[m][x] > med['AR'][x] for x in src)) for m in ('FIXED_K4', 'HF_DYNAMIC', 'GLOBAL', 'BUCKET')}
all_exact = all(len({tuple(r['output_ids']) for r in rows if r['source_id'] == x}) == 1 for x in src)
assert all_exact and len(rows) == 80 and not any(r['error'] for r in rows)
f = lambda v, d=3: f'{v:.{d}f}'
P = perf

# ---- figure 2: per-source ratios ----------------------------------------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8.2, 3.6))
colors = {'FIXED_K4': '#2a78d6', 'HF_DYNAMIC': '#eb6834'}
markers = {'FIXED_K4': 'o', 'HF_DYNAMIC': 's'}
for k, m in enumerate(('FIXED_K4', 'HF_DYNAMIC')):
    xs = [i + (-0.12 if k == 0 else 0.12) for i in range(len(src))]
    ys = [med['AR'][x] / med[m][x] for x in src]
    ax.scatter(xs, ys, s=46, marker=markers[m], color=colors[m], edgecolor='white', linewidth=1.2, zorder=3,
               label={'FIXED_K4': 'Fixed k4', 'HF_DYNAMIC': 'HF dynamic'}[m])
ax.axhline(1, color='#6b6b66', linewidth=1, linestyle='--', zorder=1)
ax.text(len(src) - 0.45, 1.02, 'parity with AR', fontsize=7.5, color='#55554f', ha='right')
ax.set_xticks(range(len(src)), src, fontsize=8)
ax.set_ylabel('AR median / method median\n(>1 favors method)', fontsize=8.5)
ax.set_title('Figure 2. v3.6 FP32 pilot: per-source latency ratios (8 sources, median of 2 repeats)', fontsize=10)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.grid(axis='y', alpha=.18); ax.legend(fontsize=8, frameon=False, loc='upper right', ncol=2)
ax.set_ylim(0.45, 1.85); fig.tight_layout()
fig.savefig(F / 'figure-2-source-ratios.png', dpi=180); fig.savefig(F / 'figure-2-source-ratios.pdf'); plt.close(fig)

# ---- tables ----------------------------------------------------------------------
diag_rows = [
    ('Original AR record, replayed', 'AR', 'q=1', 'R1_AR_hist42_q1'),
    ('Original fixed-k4 record, replayed', 'k4 blocks', 'q=5', 'R2_K4_hist41_q5'),
    ('Shape only', 'AR', 'q=5', 'S1_AR_hist41_q5'),
    ('Shape only', 'AR', 'q=2', 'S2_AR_hist41_q2'),
    ('History only', 'k4 blocks', 'q=1, q=1', 'H1_K4_hist41_q1q1'),
]
diag_table = [['Condition', 'Cache history', 'Query', 'logit 1469', 'logit 7016', 'argmax']] + [
    [a, b, c, f"{cond[k]['logit_1469']:.7f}", f"{cond[k]['logit_7016']:.7f}", str(cond[k]['argmax'])] for a, b, c, k in diag_rows]
diag_table_zh = [['条件', 'cache历史', 'query', 'logit 1469', 'logit 7016', 'argmax']] + [
    [{'Original AR record, replayed': '重放原AR', 'Original fixed-k4 record, replayed': '重放原k4', 'Shape only': '只改形状', 'History only': '只改历史'}[a],
     {'AR': 'AR逐步', 'k4 blocks': 'k4分块'}[b], c, r[3], r[4], r[5]] for (a, b, c, k), r in zip(diag_rows, diag_table[1:])]
perf_table = [['Method', 'Ratio of mean latencies', 'Mean of source ratios', 'Range over sources', 'Slower sources', 'Excl. O-S-P1 (two ways)']] + [
    [m, f(P[m]['rom']), f(P[m]['mor']), f"{f(P[m]['lo'],2)}–{f(P[m]['hi'],2)}", f"{P[m]['slower']}/8", f"{f(P[m]['rom7'])} / {f(P[m]['mor7'])}"] for m in ('FIXED_K4', 'HF_DYNAMIC', 'GLOBAL', 'BUCKET')]
perf_table_zh = [['方法', '平均延迟之比', '逐来源比值均值', '来源范围', '慢于AR', '不含O-S-P1（两种）']] + perf_table[1:]
fp_margin = fp['fp32_fresh_position42']['margin']
head = {x['name']: x for x in sc['lm_head_isolation']}
h32 = head['L32_head_fp32_ARhidden']; gap32 = h32['logit_7016'] - h32['logit_1469']
k4calls = ', '.join(f"{x} {tcalls['FIXED_K4'][x]:g}" for x in src)

en = [
('Correctness restored, speed not demonstrated: a speculative-decoding pilot on a laptop GPU', [
('Exploratory engineering case study | SpecDecode-Lab | v3.6 | 30 November 2026', 'subtitle'),
('Abstract', 'heading'),
(f'We studied request-level choice between autoregressive decoding (AR) and speculative decoding on an RTX 4060 Laptop GPU with Pythia-1.4b as target and Pythia-160m as draft (batch 1, greedy). Five methods were compared: AR, fixed k4, the native Hugging Face dynamic assistant (HF dynamic), a calibrated global selector (GLOBAL) and an input-length selector (BUCKET). An earlier FP16 protocol (v3.5) stopped after 5 of 80 observation requests because fixed k4 emitted a different token from AR. A controlled replay of that one exposed case showed the disagreement arises at a genuine near-tie: in FP32 the two candidates differ by {fp_margin:.1e} logits, below FP16 resolution. Neither execution path is wrong; different but legitimate FP16 computation orders round differently. Protocol v3.6 runs both models and all methods in FP32 and changes nothing else. Under v3.6 all 16 calibration and 80 observation requests produced identical token IDs across all five methods and both repeats, and the strict analyzer accepted the run. Speed, however, was not demonstrated: the ratio of mean AR latency to mean method latency was {f(P["FIXED_K4"]["rom"])} for fixed k4 and {f(P["HF_DYNAMIC"]["rom"])} for HF dynamic, per-source ratios ranged from {f(P["FIXED_K4"]["lo"],2)} to {f(P["FIXED_K4"]["hi"],2)} for fixed k4, and the two summaries disagree in direction for HF dynamic. GLOBAL and BUCKET fell back to AR on every request. This is a correctness and measurement case study, not a throughput result.', 'body'),
('1. Question and design', 'heading'),
('Could a shared calibration budget justify speculative decoding for short requests, and could length buckets improve on a global choice? The design uses four synthetic calibration sources and eight synthetic observation sources (AI-authored text, not deployment traffic), inputs of 32 or 96 tokens, at most 32 generated tokens, and two technical repeats per source. Repeats are not independent samples. GLOBAL and BUCKET share 16 calibration calls; k4 is chosen only if pooled and repeat-wise improvements reach 5% with consistent per-source signs, otherwise the selector falls back to AR and flags the choice as uncertain. Fixed k4 is not a development-selected best fixed k.', 'body'),
('Every observation block requires exact token-ID equality across all methods and repeats; any mismatch stops the run and forbids performance output. This gate was never relaxed.', 'body')]),
('From a stopped FP16 run to a controlled diagnosis', [
('2. The v3.5 counterexample', 'heading'),
('v3.5 kept FP16 weights and KV cache, with FP32 attention scores and softmax added after stock FP16 eager attention overflowed. Its first observation source, O-S-P1, failed: fixed k4 chose token 7016 at the twelfth generated token where AR chose 1469, with finite logits on both paths. The run stopped with 75 requests unexecuted; that stopped run is retained unchanged.', 'body'),
('FIGURE1', 'figure'),
('Figure 1 (v3.5 diagnostic, unchanged). Same 43-token prefix; AR scores both candidates 13.9921875 and takes the first index, fixed-k4 verification scores 7016 one FP16 step higher.', 'caption'),
('3. Separating query shape from cache history', 'heading'),
('The v3.5 diagnostic could not tell whether the query shape (q=1 vs a q=5 verification block) or the cache history (KV written by different call shapes) mattered, because both changed together. We replayed the recorded target-call sequences of both methods, cropping the cache exactly as assisted generation did, and reproduced the recorded values of both candidate logits (the original record stores top-5 values only). We then changed one factor at a time. Only the exposed source was used.', 'body'),
('TABLE_DIAG', 'table'),
(f'Changing only the shape, or only the history, still selects 1469 (sometimes through an exact 14.0 tie). Only the combination reproduces 7016. The two caches differ from position 0 at layer 1 and above; attributing this to the different prefill lengths (36 vs 32 tokens) is an inference, not separately isolated. Applying the language-model head in FP32 to the AR path\'s own FP16 hidden state ranks 7016 first by {gap32:.5f}, which is below half an FP16 step at this magnitude (0.0039); a full FP32 forward gives a margin of {fp_margin:.1e}. Hence the FP16 AR answer 1469 was itself a tie resolved by index order.', 'body'),
('Bounded interpretation: two legitimate FP16 execution orders accumulate different rounding, which flips the greedy decision at a genuine near-tie. We do not claim a single faulty kernel or a cache bug, and FP32 does not guarantee bitwise equality on arbitrary inputs: it lowers the rounding scale by roughly 2^13, so ties below about 1e-5 could still flip. The O-S-P1 margin is only about six times that scale.', 'body')]),
('v3.6 protocol and result', [
('4. Single change, new freeze', 'heading'),
(f'v3.6 was written before any v3.6 calibration or observation. It changes one thing: both models, for all five methods, run with FP32 weights, KV cache and activations, TF32 disabled; the attention backend is unchanged and is now FP32 throughout. Models, inputs, k=4, HF dynamic settings, selector rules, thresholds, seeds, token limits, exact-ID gate, finite/mask guards and stop rules are unchanged. A regression check on O-S-P1 failed under the frozen v3.5 code (exit 1) and passed under v3.6 (exit 0). CPU checks and a non-pilot smoke test (8-token and 1-token equality, controlled EOS, expected failure, recovery, configuration reset) passed. The freeze was recorded before calibration. Peak GPU memory was about 5.9 GB of 8 GB. O-S-P1 had been exposed and is reported both included and excluded.', 'body'),
('5. Correctness and timing', 'heading'),
(f'Calibration completed 16/16 calls with exact agreement; GLOBAL and both BUCKET groups selected AR with uncertain flags (calibration acquisition {pol["cost"]["acquisition_seconds"]:.2f} s). Observation completed 80/80 requests with no errors, finite logits and valid masks on every row, and identical token IDs across five methods and two repeats for all eight sources. Under FP32 the reference output for O-S-P1 now has 7016 at the twelfth token. Exact agreement on these eight sources is evidence, not a general proof of equivalence.', 'body'),
('TABLE_PERF', 'table'),
('Table 2. Latency is synchronized warm generation plus selector time (excluding loading and tokenization), median of two repeats per source; ratios above 1 favor the method. GLOBAL and BUCKET ran AR on every request, so their ratios are AR-versus-AR noise, not evidence of selector parity.', 'caption'),
('FIGURE2', 'figure2'),
(f'Figure 2. Points are sources, not repeated timings. Median target forward calls per source for fixed k4 (AR uses 32): {k4calls}. Sources with fewer verification calls, meaning more accepted draft tokens, tend to favor speculation.', 'caption'),
('6. What the evidence supports', 'heading'),
('Supported: in this setting the AR/speculative disagreement was a precision effect at a near-tie, and a uniform FP32 protocol produced exact agreement on all 96 pilot requests. Not supported: a speed-up. Fixed k4 is roughly at parity on average, with large source-to-source spread that tracks how many draft tokens were accepted; HF dynamic is slightly slower by the ratio of means and faster by the mean of ratios, so no direction is claimed. The calibrated selectors never chose speculation, so no length-bucket benefit or finite payback count exists. FP32 doubles weight and KV traffic relative to FP16 and changes the speed trade-off, so these timings do not transfer to FP16/BF16 deployments, other GPUs, batching or other model pairs.', 'body'),
('Contribution: a reproducible local pipeline with exact-ID gating, a documented numerical root-cause analysis with single-factor interventions, and a protocol revision that restored correctness without relaxing acceptance. Speculative decoding, dynamic speculation, fallback to AR and higher-precision attention are upstream ideas, not inventions here.', 'body')]),
('Ownership, limits and reproduction', [
('7. Review and ownership', 'heading'),
('An AI agent implemented and executed v3.6; a separate AI reviewer, using CPU only, recomputed hashes, freeze order, all 96 raw rows and the latency ratios, and returned a conditional pass with only minor wording issues, which are corrected here. The user set the research aims, constraints and review rules. Code, synthetic inputs, execution and writing were AI-assisted; the user has not yet completed the hand calculation, parameter modification or raw-log recomputation, so personal mastery is unassessed.', 'body'),
('Process record: the first diagnostic attempt failed on a cache-crop API misuse and its evidence folder was deleted (log and budget entry retained); one smoke attempt was aborted by the PowerShell wrapper and its GPU time was added as an estimated 20 s upper bound. Cumulative GPU time is about ' + f'{ledger:.0f}' + ' s of a 2700 s budget. No paid cloud, publication or external contact.', 'body'),
('8. Limitations and next steps', 'heading'),
('Eight synthetic sources with two repeats each; no confidence intervals; no formal holdout; no development-selected best fixed k; one GPU, batch 1, one model pair; O-S-P1 exposed. Next steps (not done): measure per-step FP32 margins to quantify how often near-ties occur; compare a best fixed k selected on calibration data; test new disclosed data; and evaluate whether exact-gated speculative decoding can be faster in FP16 with batch-invariant computation.', 'body'),
('9. Evidence map', 'heading'),
('Protocol: docs/plans/2026-11-30-protocol-v3.6-fp32.md. Diagnostics: evidence/verification/v36-shape-cache-20261129T163022304419Z, v36-fp32-feasibility-20261129T163132096599Z. Regression: v36-regression-red-01, v36-regression-green-01. Smoke: smoke-v36-02. Freeze: evidence/freezes/pilot-20261129T163442483778Z. Runs: results/pilot-v36-calibration-01, pilot-v36-observation-01, pilot-v36-analysis-01. Review: docs/reviews/v3/gate-v36-review.md. v3.5 materials: results/pilot-v35-*, docs/history/manuscript-v35.', 'body'),
('Sources: Leviathan et al., Fast Inference from Transformers via Speculative Decoding, ICML 2023 (https://proceedings.mlr.press/v202/leviathan23a.html). PyTorch 2.8 numerical accuracy notes (https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html): batched or sliced floating-point computations need not be bitwise identical. Hugging Face Transformers assisted generation at the pinned version.', 'body')])]

zh = [
('正确性已恢复，速度未得到证明：笔记本GPU上的投机解码pilot', [
('中文解释 | SpecDecode-Lab | v3.6 | 2026年11月30日 | 探索性工程个案', 'subtitle'),
('一句话结论', 'heading'),
(f'v3.5 的不一致不是谁算错了：在 FP32 下两个候选只差 {fp_margin:.1e}，低于 FP16 能分辨的刻度，两条合法但计算顺序不同的 FP16 路径各自舍入，结果在平局处翻转。v3.6 让两个模型、全部方法统一用 FP32，其他什么都不改；16 行校准和 80 行观察全部逐 token 一致，严格分析通过。但没有得到加速证据：固定 k4 的平均延迟比为 {f(P["FIXED_K4"]["rom"])}，HF 动态为 {f(P["HF_DYNAMIC"]["rom"])}，各来源差异很大，GLOBAL/BUCKET 全部回退 AR。', 'body'),
('实验设计（不变）', 'heading'),
('4 条校准源、8 条观察源，都是 AI 写的合成文本；输入 32 或 96 token，最多生成 32 token，每源 2 次技术重复（重复不是独立样本）。五种方法：AR、固定 k4、HF 原生动态、GLOBAL、BUCKET。每个观察块要求所有方法和重复的 token ID 完全相同，任何不一致都停止并禁止出性能图；这个关口始终没有放宽。', 'body')]),
('诊断：形状还是 cache 历史？', [
('v3.5 的反例', 'heading'),
('O-S-P1 第 12 个新 token：固定 k4 选 7016，AR 选 1469，两边 logit 都有限。v3.5 当时停止，75 个请求没跑；那次记录原样保留。', 'body'),
('FIGURE1', 'figure'),
('图1（v3.5 诊断，未改）：相同 43 token 前缀，AR 给两个候选都是 13.9921875，按最小下标选 1469；k4 验证块把 7016 算高了一个 FP16 刻度。', 'caption'),
('单变量干预', 'heading'),
('按记录重放两种方法的目标模型调用顺序（包括 cache 裁剪），复现了原记录中两个候选的值，然后一次只改一个因素。只用了已暴露的这一个来源。', 'body'),
('TABLE_DIAG', 'table'),
(f'只改形状或只改历史，结果仍是 1469（有时是 14.0 的精确平局）；两者同时变化才出现 7016。两种 cache 从第 1 层起、从位置 0 就不同；把它归因于预填充长度 36 与 32 不同是推断，没有单独隔离。用 FP32 计算 AR 自己的 FP16 隐状态的输出层，7016 领先 {gap32:.5f}，小于 FP16 在 14 附近的半刻度 0.0039；整模型 FP32 的 margin 为 {fp_margin:.1e}。所以 FP16 下 AR 的 1469 本身也是平局靠下标决出的。', 'body'),
('边界：不能说是某个 kernel 出错或 cache bug；FP32 也不保证任意输入逐位一致，只是把舍入尺度缩小约 2^13 倍，低于约 1e-5 的平局仍可能翻转。O-S-P1 的 margin 只是这个尺度的约 6 倍。', 'body')]),
('v3.6 的做法与结果', [
('唯一改动与验证顺序', 'heading'),
('协议在任何 v3.6 校准/观察之前写好。唯一改动：两个模型、五种方法统一 FP32 权重、KV 和激活，TF32 关闭。回归检查在冻结的 v3.5 代码下失败（exit 1），在 v3.6 下通过（exit 0）；CPU 检查和非 pilot smoke 全部通过；冻结在校准之前。显存峰值约 5.9 GB。O-S-P1 已暴露，所以结果同时给出含它和不含它两种。', 'body'),
('正确性', 'heading'),
('校准 16/16 逐 ID 一致，GLOBAL 和两个 BUCKET 都选 AR（uncertain）。观察 80/80 无错误，每行 logit 有限、mask 有效，8 个来源的五方法×两次重复全部逐 ID 一致。FP32 下 O-S-P1 第 12 个 token 的参照答案变成 7016。这 8 个来源一致是证据，不是一般等价性证明。', 'body'),
('TABLE_PERF', 'table'),
('表2：延迟为同步后的热生成加选择器时间（不含加载与分词），每源取两次重复的中位数；大于 1 表示该方法更快。GLOBAL/BUCKET 每次都跑 AR，它们约 1.00 的比值只是 AR 对 AR 的噪声。', 'caption'),
('FIGURE2', 'figure2'),
(f'图2：每个点是一个来源，不是重复计时。固定 k4 每源目标模型调用次数中位数（AR 为 32）：{k4calls}。验证调用越少（接受的草稿越多），越有利于投机解码。', 'caption'),
('能说什么、不能说什么', 'heading'),
('能说：在这个设置下，AR/投机不一致是近平局处的精度效应；统一 FP32 后 96 个 pilot 请求全部逐 token 一致。不能说：有加速。固定 k4 平均大致持平，来源间差异大且跟接受率有关；HF 动态按两种汇总方式方向相反，不下结论；选择器从未选投机，没有分桶收益，也没有回本请求数。FP32 的权重和 KV 流量是 FP16 的两倍，速度权衡因此改变，结论不能外推到 FP16/BF16、其他 GPU、批处理或其他模型对。', 'body')]),
('本人掌握、记录与下一步', [
('审查与 AI 协作', 'heading'),
('AI 执行 v3.6；另一个只读、只用 CPU 的 AI 审查者复核了 hash、冻结顺序、96 行原始数据和延迟比值，结论为有条件通过，指出的措辞问题已在本文修正。研究目标、约束和审查规则由你提出；代码、合成输入、运行和文稿由 AI 协助。你还没有完成手算、改参数解释和原始日志复算，本人掌握尚未验收。', 'body'),
(f'过程记录：第一次诊断因 cache.crop 用法错误失败，其证据目录被删除（日志和账本保留）；一次 smoke 被 PowerShell 包装脚本中止，GPU 时间按 20 秒上限补记。GPU 累计约 {ledger:.0f} 秒 / 2700 秒。没有云端付费、发布或对外联系。', 'body'),
('适合亲手做的练习（尚未验收）', 'heading'),
(f'1. 复算：14.0 − 13.9921875 = 0.0078125 是 FP16 在 14 附近的一个刻度；为什么 FP32 的 margin {fp_margin:.1e} 在 FP16 下会变成平局？', 'body'),
('2. 用 results/pilot-v36-observation-01/runs.jsonl 亲手算一个来源的 AR/k4 中位延迟比，并解释为什么“比值的均值”和“均值的比值”会不同。', 'body'),
('3. 解释为什么 FP32 下逐 token 一致仍不是一般正确性证明。', 'body'),
('下一步（未执行）', 'heading'),
('统计每一步的 FP32 margin，看近平局有多常见；在校准数据上选最佳固定 k 再比较；准备新的、声明过接触情况的数据；研究 FP16 下用批不变计算能否让带 exact 关口的投机解码更快。证据路径见英文稿第 9 节。', 'body')])]

def write_md(sections, path, zh_mode=False):
    out = []
    for title, items in sections:
        out.append('# ' + title)
        for text, kind in items:
            if kind == 'figure': out.append('![Figure 1](../../results/pilot-v35-failure-report/figure-1-logit-diagnostic.png)')
            elif kind == 'figure2': out.append('![Figure 2](../../results/pilot-v36-report/figure-2-source-ratios.png)')
            elif kind == 'table':
                t = (diag_table_zh if zh_mode else diag_table) if text == 'TABLE_DIAG' else (perf_table_zh if zh_mode else perf_table)
                out.append('\n'.join(['| ' + ' | '.join(r) + ' |' for r in t[:1]] + ['|' + '---|' * len(t[0])] + ['| ' + ' | '.join(r) + ' |' for r in t[1:]]))
            elif kind == 'heading': out.append('## ' + text)
            else: out.append(text)
    path.write_text('\n\n'.join(out) + '\n', encoding='utf-8')
write_md(en, D / 'engineering-case-study-en.md'); write_md(zh, D / 'engineering-case-study-zh.md', True)

from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, PageBreak, Table, TableStyle, Spacer
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
pdfmetrics.registerFont(TTFont('YaHei', r'C:\Windows\Fonts\msyh.ttc', subfontIndex=0))
pdfmetrics.registerFont(TTFont('YaHeiBold', r'C:\Windows\Fonts\msyhbd.ttc', subfontIndex=0))
def pdf(sections, path, chinese=False):
    font = 'YaHei' if chinese else 'Helvetica'; bold = 'YaHeiBold' if chinese else 'Helvetica-Bold'
    st = {'title': ParagraphStyle('t', fontName=bold, fontSize=16, leading=22, textColor=HexColor('#163b54'), spaceAfter=14),
          'heading': ParagraphStyle('h', fontName=bold, fontSize=11, leading=16, spaceBefore=8, spaceAfter=6, keepWithNext=1),
          'section': ParagraphStyle('sec', fontName=bold, fontSize=13.5, leading=19, textColor=HexColor('#163b54'), spaceAfter=8, keepWithNext=1),
          'body': ParagraphStyle('b', fontName=font, fontSize=10 if not chinese else 10.5, leading=15 if not chinese else 17.5, spaceAfter=8, wordWrap='CJK' if chinese else None),
          'caption': ParagraphStyle('c', fontName=font, fontSize=8, leading=11, spaceAfter=9, textColor=HexColor('#405461'), wordWrap='CJK' if chinese else None),
          'subtitle': ParagraphStyle('s', fontName=font, fontSize=9, leading=13, spaceAfter=12, textColor=HexColor('#536675')),
          'cell': ParagraphStyle('x', fontName=font, fontSize=7.8, leading=10, wordWrap='CJK' if chinese else None),
          'cellb': ParagraphStyle('y', fontName=bold, fontSize=7.8, leading=10, wordWrap='CJK' if chinese else None)}
    story = []
    for i, (title, items) in enumerate(sections):
        if i: story.append(PageBreak() if chinese else Spacer(1, 10))
        story.append(Paragraph(html.escape(title), st['title' if i == 0 else 'section']))
        for text, kind in items:
            if kind == 'figure': story.append(Image(str(FIG1), width=470, height=206))
            elif kind == 'figure2': story.append(Image(str(F / 'figure-2-source-ratios.png'), width=480, height=211))
            elif kind == 'table':
                t = (diag_table_zh if chinese else diag_table) if text == 'TABLE_DIAG' else (perf_table_zh if chinese else perf_table)
                data = [[Paragraph(html.escape(c), st['cellb' if r == 0 else 'cell']) for c in row] for r, row in enumerate(t)]
                tb = Table(data, repeatRows=1, hAlign='LEFT')
                tb.setStyle(TableStyle([('LINEBELOW', (0, 0), (-1, 0), 0.8, HexColor('#7d8b94')), ('LINEBELOW', (0, -1), (-1, -1), 0.5, HexColor('#cad5dc')),
                                        ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('BOTTOMPADDING', (0, 0), (-1, -1), 4), ('TOPPADDING', (0, 0), (-1, -1), 3)]))
                story += [tb, Spacer(1, 8)]
            else: story.append(Paragraph(html.escape(text), st[kind]))
    def footer(c, doc):
        c.setStrokeColor(HexColor('#cad5dc')); c.line(48, 38, 547, 38); c.setFont('Helvetica', 8); c.setFillColor(HexColor('#536675'))
        c.drawString(48, 25, 'SpecDecode-Lab v3.6 | Exploratory pilot | Correctness restored; no speed-up established'); c.drawRightString(547, 25, str(doc.page))
    SimpleDocTemplate(str(path), pagesize=(595, 842), leftMargin=48, rightMargin=48, topMargin=45, bottomMargin=52, title=sections[0][0],
                      author='SpecDecode-Lab; AI-assisted engineering report').build(story, onFirstPage=footer, onLaterPages=footer)
pdf(en, O / 'specdecode-engineering-case-study-en.pdf'); pdf(zh, O / 'specdecode-engineering-case-study-zh.pdf', True)
manifest = {'scope': 'v3.6 report; numbers read from evidence', 'inputs': {str(p.relative_to(R)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (SC, FP, SUM, OBS, CAL, FIG1)},
            'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'artifacts': []}
for p in [D / 'engineering-case-study-en.md', D / 'engineering-case-study-zh.md', *O.glob('specdecode-engineering-case-study-*.pdf'), F / 'figure-2-source-ratios.png']:
    manifest['artifacts'].append({'path': str(p.relative_to(R)), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()})
(F / 'artifact-manifest.json').write_text(json.dumps(manifest, indent=2)); print(json.dumps({m: {k: round(v, 3) for k, v in P[m].items()} for m in P}))
