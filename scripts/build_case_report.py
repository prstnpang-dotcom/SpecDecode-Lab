"""Generate bilingual stopped-pilot report and diagnostic-only figure from real evidence."""
from pathlib import Path
import json,hashlib,html
R=Path(__file__).resolve().parents[1]
O=R/'output/pdf';O.mkdir(parents=True,exist_ok=True)
D=R/'docs/manuscript';D.mkdir(parents=True,exist_ok=True)
F=R/'results/pilot-v35-failure-report';F.mkdir(parents=True,exist_ok=True)
diag=R/'evidence/verification/pilot-mismatch-20261129T160409386910Z/result.json'
data=json.loads(diag.read_text());policy=json.loads((R/'results/pilot-v35-calibration-01/policy.json').read_text())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
preds=[c['prediction'] for c in data['divergence_comparison']]+[data['fresh_full_prefix_no_cache'][-1]['logits'][-1]]
vals={t:[p['top5_values'][p['top5_ids'].index(t)] for p in preds] for t in (1469,7016)}
fig,ax=plt.subplots(figsize=(8,3.5))
for token,shift,color in [(1469,-.035,'#195f83'),(7016,.035,'#ac4c32')]:
    x=[i+shift for i in range(3)];ax.scatter(x,vals[token],s=65,label=f'Token ID {token}',color=color)
    for xx,y in zip(x,vals[token]):ax.annotate(f'{y:.7f}',(xx,y),xytext=(5,10 if token==1469 else -14),textcoords='offset points',fontsize=8,color=color)
ax.set_xticks(range(3),['AR: q=1, past=42','Fixed k4: q=5, past=41','Fresh prefix: no cache'])
ax.set_ylabel('Raw target logit (larger is preferred)');ax.set_ylim(13.985,14.017);ax.set_xlim(-.2,2.45)
ax.set_title('Figure 1. Same 43-token prefix: finite logits, different greedy decisions',fontsize=11)
ax.grid(axis='y',alpha=.2);ax.legend(loc='upper left',fontsize=8);fig.tight_layout()
fig.savefig(F/'figure-1-logit-diagnostic.png',dpi=180);fig.savefig(F/'figure-1-logit-diagnostic.pdf');plt.close(fig)

en=[
('Correctness before speed: a stopped speculative-decoding pilot',[
('Exploratory engineering case study | SpecDecode-Lab | 30 November 2026', 'subtitle'),
('Abstract','heading'),
('We investigated request-level AR/fixed-k4 selection on an RTX 4060 Laptop GPU. The intended comparison comprised ordinary autoregressive decoding (AR), fixed k4, the native Hugging Face dynamic assistant policy, a global calibrated selector (GLOBAL), and an input-length selector (BUCKET). Before performance comparison, the frozen FP16 eager implementation produced non-finite values. An attributed mixed-attention integration resolved the tested non-finite cases and passed finite-scope generation checks. However, the first observation block subsequently failed exact token equality: fixed k4 chose token 7016 where AR chose 1469 at the twelfth generated token. Both paths had finite logits. The experiment stopped after 5 of 80 planned observation requests; the remaining 75 were not executed. This report presents diagnostic and engineering evidence, not a throughput improvement, a completed benchmark or a novel decoding algorithm.','body'),
('1. Question and intended experiment','heading'),
('Could a shared calibration budget justify speculative decoding for short requests, and could length buckets improve on a global choice? The frozen exploratory design used four distinct synthetic calibration sources and eight distinct synthetic observation sources, two technical repeats per source, input lengths 32 or 96 tokens, at most 32 generated tokens, batch 1 and greedy decoding. Sources were AI-authored, not a random sample of deployment traffic. Technical repeats do not create additional independent text samples.','body'),
('GLOBAL and BUCKET share the same 16 calibration calls (four sources x two repeats x AR/k4). GLOBAL pools four sources; BUCKET pools two per length group. k4 is selected only if predefined pooled and repeat-wise cost improvements reach 5% and per-source signs agree across repeats; otherwise the selector falls back to AR with an uncertain flag. Five percent is an engineering threshold, not a confidence guarantee. Observations do not tune the policy. Fixed k4 is not a development-selected best fixed-k baseline.','body'),
('The planned timing boundary included synchronized warm generation, selector work and the shared numerical guard. It excluded loading, tokenization, input transfer, configuration reset, output conversion and telemetry. Thus even a successful run would not measure service end-to-end latency.','body')]),
('Implementation and numerical investigation',[
('2. Reproducible engineering scope','heading'),
('The project provides doctor, smoke, calibrate and run commands; configuration persistence and fingerprint checks; raw JSONL; explicit failure records; source-level token checks; a strict analysis validator; and a project verification workflow. All environments, model weights, caches, temporary files and logs reside in the project on D:. No paid cloud, publication or external issue submission was used.','body'),
('Runtime: Python 3.12, PyTorch 2.8.0+cu126, Transformers 5.24.1, accelerate 1.16.0, NVIDIA driver 572.16. The model pair is Pythia-1.4b / Pythia-160m, with frozen revisions and verified safetensors SHA256 values. Both models remain resident for all methods. The native HF candidate generator is preserved: fixed k4 uses constant/4/confidence0, dynamic uses constant/20/confidence0.4; both model generation configurations reset between requests. A separate controlled tiny-model test exercised the native threshold-update branch; short requests are not required to update it.','body'),
('3. A numerical repair with a limited claim','heading'),
('The original eager path formed QK products in FP16 before scaling. On retained local diagnostic inputs, finite Q/K/V entered layers whose raw products overflowed; logits later became non-finite. All methods returning an identical EOS token initially concealed the shared failure. Output equality alone was therefore inadequate.','body'),
('A first candidate used the existing baddbmm alpha parameter to fuse scaling, an approach with historical GPTNeoX precedent. Local operator checks passed, but a full-model draft layer still had scaled scores outside the FP16 range. A captured reference range was approximately [-110889.8, 72667.4]. This failed candidate and the original failure were retained.','body'),
('Version 3.5 keeps weights/KV in FP16, computes attention scores and softmax in FP32, and casts probabilities back to the value dtype. It preserves the supplied cache-aware binary causal mask and rejects unsupported additive bias or fully masked rows. The exact original-dtype masked sentinel is mapped to negative infinity. Actual captured examples did not demonstrate mask leakage; the mask contract is a preventive correctness constraint. This is an integration of existing numerical patterns, not a new kernel or pure-FP16 attention.','body'),
('Shared GPU flags check raw-logit finiteness and supported masks, with initialization, updates and final reads inside the request timer. Operator references used saved Q/K/V and independent CPU FP64 arithmetic under predeclared tolerances; they do not establish full-model FP64 equivalence. Two non-pilot prompts passed five-method, actual 16-token equality, cache, acceptance/rejection and injected-error recovery checks. Natural CLI eight-token, one-token and EOS cases also passed. These are finite test cases, not a universal correctness guarantee.','body')]),
('The observation counterexample',[
('4. What actually ran','heading'),
('Calibration completed all 16 calls. GLOBAL and both BUCKET groups selected AR with uncertain/rank-reversal flags. Consequently, the selectors had no action difference on this calibration; no length-bucket benefit can be inferred. Calibration acquisition was 19.3353181 seconds, shared fitting took 0.0001559 seconds, and calibration warmup took 2.8573761 seconds. These are accounting records, not an amortization result. Serialization and decomposition remain in the raw policy files.','body'),
('The observation order for the first source O-S-P1, repeat 0, was GLOBAL, BUCKET, AR, HF_DYNAMIC, FIXED_K4. All five requests returned 32 tokens with finite-logit and valid-mask flags. AR/GLOBAL/BUCKET/HF_DYNAMIC agreed, but fixed k4 diverged at output index 11 (the twelfth token): 7016 instead of 1469. The first eleven outputs matched. The CLI wrote the failure and stopped. There were five completed request calls, zero per-call runtime exceptions, one failed equality block out of one examined block, and 75 unexecuted planned requests. It would be false to report an overall failure rate of zero.','body'),
('A post-exposure diagnostic used only this failed source. The causal prefix through absolute position 42 was identical (43 tokens). AR used q=1 with past length42; fixed verification used q=5 with past length41. AR raw logits for IDs1469 and7016 tied at13.9921875; fixed verification assigned14.0 to7016 and13.9921875 to1469. The maximum absolute difference over the saved 50,304-dimensional logit vectors was0.078125. Fresh full-prefix/no-cache evaluation preferred1469 (14.0078125 versus14.0). C independently reloaded the saved vectors and checked these values and argmax decisions.','body'),
('FIGURE','figure'),
('Figure 1. Diagnostic only, not a performance chart. Larger logits are preferred; equal maxima are resolved by argmax first-index behavior. The same causal token prefix is compared, but query shape and cache history change together. One retained diagnostic per path is shown; no confidence interval or population claim is implied.','caption')]),
('Interpretation, boundaries and contribution',[
('5. What the evidence supports','heading'),
('The first disagreement is already present in target-model raw predictions; it is not merely a final-output string comparison. The finite near-tie and execution-path difference support numerical sensitivity as a working explanation. They do not isolate one GEMM kernel, prove a cache bug, or prove that shape alone caused the discrepancy. A same-KV controlled intervention, full-layer mask comparison and independently captured processed-score/commit trace were not performed. No further seven observation sources were run to find a convenient matching subset.','body'),
('The strict analysis tool rejected the incomplete, incorrect observation and wrote only a run audit. It generated no performance summary, latency ranking or performance plots. Calibration cost exists, but the independent valid per-request saving needed for a payback denominator does not. No finite payback count, speedup, tokens-per-second result, length-bucket advantage or mechanism ablation is claimed. The stopped run is immutable evidence; any future repair must disclose the exposed source, revise the protocol, freeze a new version and receive independent review.','body'),
('The engineering contribution is a maintainable local experiment pipeline, reproducible numerical-failure evidence, an attributed scoped repair, and a correctness gate that prevented an invalid speed claim. Request-level cost lookup, dynamic speculation, fallback to AR, high-precision attention intermediates and guards are not claimed as first inventions. The project has not established algorithmic novelty, broad benefit boundaries, upstream acceptance, publication readiness or correctness on arbitrary prompts.','body'),
('6. Independent review and ownership','heading'),
('Agent A implemented and executed the work; B checked original papers, fixed source and relevant documentation; C independently reviewed design, source, raw logs, hashes, CPU reference calculations and analysis. C did not run a second concurrent GPU workload. Gate1 and the final Gate2 were scoped/conditional; the observed counterexample activated the stop rule. Gate3 requires modifications for any future performance study; the final failure report receives its own documentary review.','body'),
('The user specified the research aims, practical constraints and review requirements. Code, synthetic inputs, execution, tests and writing were AI-assisted. The user has not yet demonstrated the requested hand calculation, personal parameter modification or raw-log metric reconstruction; personal understanding is unassessed. No first-person claim of independent implementation or mastery is justified by this artifact. CP-FL background is not used as evidence for these inference experiments.','body'),
('Future work, not completed results: isolate cache history from query shape; evaluate a numerically justified consistency strategy without weakening exact-ID acceptance post hoc; prepare genuinely new/disclosed data and a new freeze; then compare stronger fixed-k baselines and cross-session variability. A one-night complete research or performance-success claim is not supported.','body')]),
('Reproduction and sources',[
('7. Evidence map and commands','heading'),
('Frozen experiment: evidence/freezes/pilot-20261129T155707527008Z. Source aggregate SHA256: d1e5a48f402d954f00633e60d5d9ff1522fdfd9d918c7cd4173766d833986908. Full model revisions, hashes, input manifest and dependency lock are in the freeze and project evidence index.','body'),
('Calibration: results/pilot-v35-calibration-01. Stopped observation: results/pilot-v35-observation-01. Strict failure audit: results/pilot-v35-analysis-01/run-audit.json. Final finite-case checks: evidence/verification/repaired-model-20261129T155445911864Z and cli-v35-smoke-20261129. Post-exposure diagnostic: evidence/verification/pilot-mismatch-20261129T160409386910Z.','body'),
('CPU revalidation: .venv/Scripts/python.exe scripts/verify_cpu.py ; .venv/Scripts/python.exe scripts/verify_analysis_guards.py . Strict analysis uses scripts/analyze_pilot.py with --calibration and --observation pointing to the above runs and --out pointing to a fresh directory; expected outcome is rejection plus audit, not a performance figure. Existing run folders must never be overwritten. GPU diagnostics require the single-owner budget protocol; do not automatically resume the stopped pilot.','body'),
('Selected primary sources and attribution','heading'),
('Leviathan et al., Fast Inference from Transformers via Speculative Decoding, ICML2023: https://proceedings.mlr.press/v202/leviathan23a.html . Speculative verification is upstream work, not invented here.','body'),
('HF fixed source, commit e68083bdf4035ba6d75976a3b7ce15c98a61f278: generation/candidate_generator.py, generation/utils.py and models/gpt_neox/modeling_gpt_neox.py under https://github.com/huggingface/transformers/tree/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers . B checked relevant code; this is not a reproduction of every cited paper.','body'),
('Existing upcast pattern: HF GPT2 _upcast_and_reordered_attn at the same commit. Historical scaled baddbmm: HF v4.44.2 GPTNeoX _attn. PyTorch2.8 numerical accuracy notes: https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html . Different batched/sliced floating-point computations need not be bitwise identical; this supports caution, not unique causation in this case.','body'),
('B evidence tables: docs/research/v3-evidence/evidence-and-overlap.md, gpt-neox-eos-numerics-check.md, greedy-assisted-equivalence-check-2026-11-30.md. C reports: docs/reviews/v3/gate2-v35-final-review.md, calibration-v35-checkpoint.md and gate3-stopped-observation-review.md (see directory for subsequent report review).','body')])]

zh=[
('先验证正确性，再谈速度：一次主动停止的投机解码实验',[
('中文解释 | SpecDecode-Lab | 2026年11月30日 | 探索性工程个案，不是性能成功报告','subtitle'),
('实际完成了什么','heading'),
('我们把项目真正运行在你的RTX4060笔记本上：冻结Pythia1.4b/160m模型对，建立doctor、smoke、calibrate、run、配置校验、原始JSONL、失败日志和独立审查。16次校准运行完成；原计划80次观察只完成第一来源的5次请求，就发现逐token不一致，按照事先规则停止。其余75次没有执行，没有生成性能图，没有声称1000token/s、加速或回本。','body'),
('为什么需要这些方法','heading'),
('AR是目标模型逐个生成token。固定k4让小模型先猜最多4个，再由大模型验证；HF_DYNAMIC保留上游原生置信度与动态策略。GLOBAL从同一批校准里决定整个工作负载选AR还是k4；BUCKET再按输入长度分组。分桶不是天然更好：必须证明它比GLOBAL多用了长度信息，并且值得支付额外开销。','body'),
('本轮4条校准源、8条观察源，输入32或96token，最多生成32token；每源两个技术重复。输入是AI原创合成文本，不代表真实用户流量。重复计时不是新的独立样本。5%是保守工程规则，不是统计显著性。校准、观察先分开，观察不能反过来改阈值或挑选快样本。','body'),
('校准的真实结果','heading'),
('GLOBAL和BUCKET的两个桶全部回退AR，标记uncertain；部分来源重复间排名反转。两种选择器本次没有动作差异。校准采集耗时19.3353181秒、拟合0.0001559秒、专属预热2.8573761秒，序列化另有原始记录。成本已经产生，但没有合格观察节省量，因此不能除出一个“多少请求回本”的可信数字。','body')]),
('数值失败、修复和第二个反例',[
('第一层问题：相同输出也可能一起错','heading'),
('原始FP16 eager attention在一些实际输入上先计算QK再缩放，中间溢出，最后logits出现NaN。三个方法都输出同一个EOS，看似“答案一致”，其实是共同数值失败。我们撤销了这次smoke的正确性结论，保留失败记录，并增加原始logit有限性检查。','body'),
('仅把缩放融合到既有baddbmm算子，局部测试通过，但完整草稿模型仍失败：缩放后的真实score本身超出FP16范围。之后v3.5保留FP16权重和KV，把attention score与softmax改为FP32，概率再转回FP16计算value；这是已有工程模式的集成，不是发明新算子。二值因果mask严格保留cache位置，不支持的bias直接拒绝。实际样本未观察到mask泄漏，不把可能风险写成已发生事实。','body'),
('v3.5确实通过了两个非pilot提示的五方法16token一致、真实cache、接受/拒绝、注入NaN拒绝与同路径恢复；自然8token、1token和EOS的CLI也通过。但这些只证明这些用例，不能推出所有提示都正确。','body'),
('第二层问题：所有数有限，选择仍可能不同','heading'),
('第一观察来源O-S-P1中，AR、GLOBAL、BUCKET、HF_DYNAMIC一致；固定k4在第12个新token选择7016，其他方法选择1469。五条请求均正常返回32token、finite和mask标记为真，但唯一已检查配对块失败。正确口径是：5次请求完成、0条单请求运行异常、1/1配对块正确性失败、75次未运行；不能说失败率0%。','body'),
('FIGURE','figure'),
('图1与英文稿Figure1相同。只展示真实诊断logit，不是速度图。数越大越容易被greedy选中；两者一样时argmax采用首个最大索引。三条路径使用相同43token因果前缀，但query形状和cache历史同时变化。','caption')]),
('如何解释，以及不能怎么写',[
('已确认的诊断事实','heading'),
('只对已经暴露的失败来源做诊断，没有拿其他七条观察继续试。AR在共同前缀上逐步计算，两个候选logit均为13.9921875；固定k4的目标验证块把7016算成14.0，1469仍为13.9921875。差距只有0.0078125，却足以改变argmax和后续整段文本。fresh完整前缀无cache计算则选择1469。保存的50304维向量最大绝对差0.078125，C独立CPU读取复算。','body'),
('这支持“不同执行路径和cache历史下的有限精度敏感性”解释，不能唯一归咎于shape、某个GEMM或cache bug。我们没有做固定同一KV的受控干预，没有逐层隔离，也没有独立保存处理后score/提交trace。不能为得到漂亮速度结果，事后把逐token一致要求改成“大致相似”。','body'),
('项目现在有价值的贡献','heading'),
('可维护的实验入口、版本指纹、共享校准、状态重置、失败审计和真实运行证据；定位本机NaN与局部修复不足，集成有归因的混合attention；发现有限性仍不足以保证exact greedy，并在无效性能结论形成前停止。这是探索性工程贡献与负结果证据，不是首次提出动态长度、成本感知、关闭投机、查表路由或新CUDA kernel。','body'),
('目前没有成立的结论','heading'),
('没有完整80行观察，没有分桶收益，没有吞吐优势，没有稳定回本，没有开发集挑出的最强固定k，没有正式holdout，没有真实服务负载验证，没有上游合并或已发表论文。旧失败不能删，旧pilot不能续写成“未接触测试”。以后修复必须声明已见O-S-P1，另修协议、新冻结、重新审查。','body'),
('本人掌握和AI协作','heading'),
('你提出研究目标、4060约束、对申请与工程学习的期待及审查规则。AI协助写代码、合成输入、测试、运行、资料核查和文稿；C独立审查。你尚未亲自完成手算、参数修改解释或原始日志复算，因此本人理解未验收。不能由AI把演示答案写完后替你勾“已掌握”。CP-FL只可作为背景，不能充当本次推理实验结果。','body')]),
('证据与下一步学习',[
('可以逐项复查的文件','heading'),
('STATUS.md和docs/conclusion-ledger.md记录当前结论；results/pilot-v35-calibration-01保留16行校准与policy；results/pilot-v35-observation-01保留5行观察及失败；results/pilot-v35-analysis-01/run-audit.json记录严格分析拒绝。docs/reviews/v3保留C三关口报告，docs/research/v3-evidence保留B的文献和源码归因。英文稿最后一页给出更详细路径及一手来源。','body'),
('三个适合亲手完成的小练习（尚未验收）','heading'),
('1. 手算接受与拒绝：目标继续A B X Y，草稿A B C。AI示范为接受A、B，拒绝C，由目标给出X，后续重新继续。请以后自己解释为什么不能保留C后的草稿。','body'),
('2. 在单独练习配置里改一个参数并解释机制。不要修改已经冻结或已暴露观察结果的配置，更不能用它冒充原pilot的结果。','body'),
('3. 从保存logit向量复算一个可验证事实：14.0 - 13.9921875 = 0.0078125，并区分“数值差很小”和“argmax决策相同”。吞吐练习须等待以后正确且完整的运行，不能用本次失败样本计算速度优势。','body'),
('后续研究路线（尚未执行）','heading'),
('先把cache历史与query形状拆开做受控正确性诊断，明确修复范围和成本；再准备声明数据接触情况的新协议/新冻结，由C审查后运行新的pilot。只有完整且正确的比较才进入延迟、吞吐、校准回本与强固定基线。当前先保留可审计的真实失败材料，不把一晚完成科研创新当成验收指标。','body')])]

def write_md(sections,path):
    chunks=[]
    for title,items in sections:
        chunks.append('# '+title)
        for text,kind in items:
            if kind=='figure':chunks.append('![Figure 1](../../results/pilot-v35-failure-report/figure-1-logit-diagnostic.png)')
            elif kind=='heading':chunks.append('## '+text)
            else:chunks.append(text)
    path.write_text('\n\n'.join(chunks)+'\n',encoding='utf-8')
write_md(en,D/'engineering-case-study-en.md');write_md(zh,D/'engineering-case-study-zh.md')

from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_LEFT
pdfmetrics.registerFont(TTFont('YaHei',r'C:\Windows\Fonts\msyh.ttc',subfontIndex=0))
pdfmetrics.registerFont(TTFont('YaHeiBold',r'C:\Windows\Fonts\msyhbd.ttc',subfontIndex=0))
def pdf(sections,path,chinese=False):
    font='YaHei' if chinese else 'Helvetica';bold='YaHeiBold' if chinese else 'Helvetica-Bold'
    styles={'title':ParagraphStyle('t',fontName=bold,fontSize=17,leading=23,textColor=HexColor('#163b54'),spaceAfter=16),
    'heading':ParagraphStyle('h',fontName=bold,fontSize=11,leading=16,spaceBefore=8,spaceAfter=7),
    'body':ParagraphStyle('b',fontName=font,fontSize=10.5 if not chinese else 11,leading=15.5 if not chinese else 18,spaceAfter=9,wordWrap='CJK' if chinese else None),
    'caption':ParagraphStyle('c',fontName=font,fontSize=8,leading=11,spaceAfter=9,textColor=HexColor('#405461')),
    'subtitle':ParagraphStyle('s',fontName=font,fontSize=9,leading=13,spaceAfter=15,textColor=HexColor('#536675'))}
    story=[]
    for i,(title,items) in enumerate(sections):
        if i:story.append(PageBreak())
        story.append(Paragraph(html.escape(title),styles['title']))
        for text,kind in items:
            if kind=='figure':story.append(Image(str(F/'figure-1-logit-diagnostic.png'),width=475,height=208))
            else:story.append(Paragraph(html.escape(text),styles[kind]))
    def footer(c,doc):
        c.setStrokeColor(HexColor('#cad5dc'));c.line(48,38,547,38);c.setFont('Helvetica',8);c.setFillColor(HexColor('#536675'));c.drawString(48,25,'SpecDecode-Lab | Stopped exploratory pilot | No performance claim');c.drawRightString(547,25,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=(595,842),leftMargin=48,rightMargin=48,topMargin=45,bottomMargin=52,title=sections[0][0],author='SpecDecode-Lab; AI-assisted engineering report').build(story,onFirstPage=footer,onLaterPages=footer)
pdf(en,O/'specdecode-engineering-case-study-en.pdf');pdf(zh,O/'specdecode-engineering-case-study-zh.pdf',True)
manifest={'scope':'real stopped-pilot report; diagnostic figure only','diagnostic_sha256':hashlib.sha256(diag.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'artifacts':[]}
for path in [D/'engineering-case-study-en.md',D/'engineering-case-study-zh.md',*O.glob('specdecode-engineering-case-study-*.pdf'),F/'figure-1-logit-diagnostic.png']:
    manifest['artifacts'].append({'path':str(path.relative_to(R)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
(F/'artifact-manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
