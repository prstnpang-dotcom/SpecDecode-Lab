"""Build truthful documentation from the stopped v3.5 pilot; no performance estimates."""
import json,hashlib,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads((R/p).read_text(encoding='utf-8'))
def put(p,s):
    path=R/p;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(s,encoding='utf-8')
diag='evidence/verification/pilot-mismatch-20261129T160409386910Z'
d=read(diag+'/result.json');policy=read('results/pilot-v35-calibration-01/policy.json')
budget=sum(row['seconds'] for row in read('evidence/runtime/gpu-budget.json'))
status=f'''# 当前状态：探索性 pilot 因正确性失败停止

更新：2026-11-30（Asia/Shanghai）。实际完成档位：真实 GPU 环境和最小研究管线已运行，16/16 校准完成；观察只运行第一来源第一重复的 5/80 请求，即触发逐 token 不一致停止。其余 75 请求未运行，其他 7 个观察来源未用于模型诊断。没有完整性能比较、速度优势或回本结论。

- 冻结：evidence/freezes/pilot-20261129T155707527008Z；src hash d1e5a48f402d954f00633e60d5d9ff1522fdfd9d918c7cd4173766d833986908。生产代码、阈值、输入、模型未在观察后改变。
- 环境：本项目 .venv，Python3.12 / torch2.8.0+cu126 / Transformers5.24.1 / accelerate1.16.0；所有模型、缓存、日志在 D 盘项目内。两模型权重完整 SHA 核验；没有云端费用或对外发布。
- v3.5：同一 FP16 权重/KV，FP32 attention scores/softmax，FP16 probability/value product；两个模型与全部方法共享 raw-logit/mask guard。不能称 stock HF eager 或新 CUDA kernel。
- 独立关口2：C 对有限非pilot/CLI用例“有条件通过”，报告 docs/reviews/v3/gate2-v35-final-review.md；这不是所有输入正确性证明。校准 checkpoint 14 项独立核查通过。观察失败使后续性能比较门关闭；关口3另审停止结果。
- 校准：results/pilot-v35-calibration-01，16行、4来源、2技术重复、AR/k4。GLOBAL和BUCKET两桶全部AR/uncertain，保留排名反转；没有动作差异，不调参制造差异。
- 观察：results/pilot-v35-observation-01，O-S-P1 repeat0。AR/GLOBAL/BUCKET/HF_DYNAMIC输出相同；FIXED_K4第12输出ID7016，对照1469。5行均finite/masktrue、单请求error为空；块级正确性失败1次，不能写失败率0%。其余75请求未执行。
- 严格分析：results/pilot-v35-analysis-01/run-audit.json；分析器真实exit1拒绝，未产生summary或性能图。这是正确的失败保护行为。
- 暴露后仅第一失败来源诊断：{diag}。共同43token前缀相同；AR q1/past42两候选logit13.9921875平局，k4 q5/past41候选7016为14.0、1469为13.9921875；fresh无cache为1469。证明目标预测已经不同，不证明某个kernel是唯一原因。未放宽exact验收。
- 真实历史：stock eager raw-QK溢出导致NaN；融合缩放FP16仍因scaled score超half失败；v3.5修复已测有限性/局部参考/非pilot多token，但新的观察反例说明有限性不保证跨路径argmax相同。旧失败均保留。
- 验证：CPU政策、异常/配置、fresh-process，19分析防错fixtures、真实CUDA doctor、tiny语义、真实双模型cache/注入恢复、自然8token/1token/EOS均有原始证据；这些通过仅限各自用例。CPU旧scope模板文字是当时限制，不覆盖后来的GPU事实。
- GPU累计账本 {budget:.3f}s /2700s；当前无A管理的运行任务。停止原因是正确性，不是显存、预算或网络不足。
- 用户独立手算、修改参数、原始日志复算：本人理解未验收。代码/输入/测试/文稿由AI协助，用户研究取舍单列。

后续若修复必须声明已接触第一观察来源，另建v3.6或更新协议、新冻结与C复审；本次停止run永远保留，不续写、不删慢轮、不换样本冒充原pilot完成。正式holdout和最佳固定k对照未执行。
'''
old=(R/'STATUS.md').read_text(encoding='utf-8')
archive=R/'docs/history/status-before-observation-20261130.md';archive.parent.mkdir(exist_ok=True)
if not archive.exists():archive.write_text(old,encoding='utf-8')
put('STATUS.md',status+'\n历史状态保留于 docs/history/status-before-observation-20261130.md。\n')
put('docs/conclusion-ledger.md','''# 结论账本：停止后的实际证据

| 主张 | 验收状态 | 证据/边界 |
|---|---|---|
| 本机可以加载冻结Pythia模型对并执行生成 | 已实际验证 | RTX4060 Laptop/8GB，双模型CUDA FP16；不能推出所有输入正确 |
| doctor/calibrate/run、策略持久化、版本校验、失败日志存在且运行 | 有实际工程证据 | 校准16行；观察5行正确触发停止；CPU与CLI验证保留 |
| stock eager及融合FP16候选数值正确 | 被反例否定 | NaN/溢出证据保留 |
| v3.5局部算子和非pilot/CLI用例正确 | 限定用例通过 | CPU FP64局部参考、真实cache/注入恢复/多token；不能推广 |
| v3.5所有方法在观察上逐token等价 | 被本轮反例否定 | O-S-P1第12token，FIXED7016 vs AR1469，有限logits仍不同 |
| GLOBAL与BUCKET有动作增量 | 本轮没有 | 共享校准全部AR/uncertain |
| 分桶加速/任何方法性能优越/1000token每秒 | 未建立，不报告 | 观察不完整且正确性失败，禁止计算优势 |
| 校准有限请求数回本 | 未建立 | 已记录校准成本，无有效独立观察节省量 |
| 原创算法/新kernel/上游确认bug | 不作声明 | 已有算子/上游模式，未对外报告或合并 |
| 特定kernel导致最终argmax差异 | 当前证据不足 | 同前缀不同query/cache形状logits不同；没有逐层因果隔离 |
| 论文/申请可用材料 | 可交探索性工程失败报告 | 不是完成的科研创新或已发表研究 |
| 用户独立实现与掌握 | 本人理解未验收 | 研究目标由用户提出，代码及运行AI协助 |

学术新颖性、工程正确性、性能收益和本人掌握分别验收。关口3独立结论仅由C写入docs/reviews/v3；本表不是自评通过。
''')
readme=(R/'README.md').read_text(encoding='utf-8')
a=readme.index('**当前');b=readme.index('\n## 当前协议',a)
readme=readme[:a]+'''**当前：校准完成，观察因正确性失败停止。** 16行校准通过，GLOBAL/BUCKET全回退AR；第一观察来源5行中fixed k4第12token与AR不同，严格分析拒绝产生性能图。其余75请求未运行。v3.5有限性修复与非pilot验证通过不等于全部输入等价。没有速度提升或回本结论。详见[状态](STATUS.md)、[结论账本](docs/conclusion-ledger.md)。
'''+readme[b:]
readme=readme.replace('FP16、eager、batch1、greedy','FP16权重/KV、FP32 scores/softmax的项目混合attention、batch1、greedy')
readme=readme.replace('doctor已经真实运行通过；冻结Pythia smoke须等待权重完整SHA验证。下列性能命令仅在C关口2放行后运行','doctor和冻结模型有限用例smoke已真实通过，但观察发现新的exact-ID反例，当前性能门关闭。下列命令仅展示接口，新的性能运行须修订/冻结/独立审查后放行')
put('README.md',readme)
put('.agents/skills/verify-specdecode-lab/features/README.md','''# Feature map

| Feature | Actual evidence and limits |
|---|---|
| [Doctor](doctor.md) | Real CUDA/CLI passed; project environment |
| [Policy](policy.md) | CPU7 groups, CLI errors, fresh-process reload passed |
| [Model smoke](smoke.md) | v3.5 natural8/1/EOS and controlled16/cached/injection checks passed on finite test cases; observation later falsified universal equivalence |
| [Experiment](experiment.md) | Calibration16 complete; observation5/80 stopped on exact-ID mismatch; strict analyzer rejected and emitted audit only |

Current outcome is a stopped exploratory pilot, not performance readiness. See STATUS and C reports.
''')
for name,text in [('experiment','Actual:16 calibration rows completed; observation stopped after first five-row block due exact-token mismatch,75 requests unrun. failure.json/failure-status and strict run-audit preserved. Do not resume this frozen run. Formal holdout requires new review. No performance plots or payback estimates for this run.'),('smoke','Actual v3.5 CLI natural8-token/remaining1/EOS and nonpilot controlled16-token/cache/injection tests passed. The later O-S-P1 observation fails fixed-k4 versus AR exact IDs, despite finite logits. Smoke success is scoped, not universal correctness; performance gate now closed.')]:
    p=R/f'.agents/skills/verify-specdecode-lab/features/{name}.md';s=p.read_text();s=s[:s.index('## Gotchas')]+'## Gotchas\n'+text+'\n';p.write_text(s,encoding='utf-8')
print('Updated status, ledger, README and verification map; frozen implementation unchanged.')
