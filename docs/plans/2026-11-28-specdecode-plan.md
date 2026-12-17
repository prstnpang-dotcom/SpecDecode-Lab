> **v3 当前入口（2026-11-28）**：用户要求强化学术与工程贡献，现以[贡献与执行计划v3](2026-11-28-contribution-plan-v3.md)为准。下文v2为历史设计；旧独立审核不覆盖v3。新增GLOBAL对照、噪声规则与校准回本。尚未执行新GPU实验。

# SpecDecode-Lab Implementation Plan

> **For agentic workers:** 实施时使用 superpowers:subagent-driven-development 或 superpowers:executing-plans 逐任务推进；本文件当前交付的是计划，不是已实现代码。复用项目本地 verification workflow。每项以证据验收，不以勾完清单代替运行。

**Goal:** 在一张 RTX 4060 Laptop 上交付可替换的投机长度控制功能、正确性验证和可重复实验，回答短请求中自适应控制的代价是否值得。

**Architecture:** 以固定版本 Transformers 的 assisted generation 为正确性基础，用组合包装 candidate generator，并保留目标验证与缓存维护主循环。通过局部、可撤销的集成入口选择策略；性能主测量只在完整请求边界同步，诊断细计时与主跑分分离。

**Tech Stack:** Windows 原生 Python 3.12、PyTorch CUDA 12.6 wheel、Transformers v5.24.1、pytest、NumPy、scikit-learn；不使用 torch.compile、FlashAttention、Triton 或 WSL 作为首版前提。

版本：v2（回应独立审查R1–R5，待复审）。日期：2026-11-28，Asia/Shanghai。**用户已将当前时间目标改为一晚上，当前执行范围以[今晚计划](2026-11-28-tonight-plan.md)为准。** 本文件保留完整研究路线：基础阶段约24–33小时，完整范围约45–60小时；“两周/四周”是原始排期标签，不是现在的交付承诺。环境障碍和学习均消耗这些工时。技术审计中的备选dtype/输入/torch版本不自动替换此处唯一配置。

## 1. 这项研究值得做什么

最初的“按真实成本调整草稿长度”已有直接先例，不能继续作为新算法卖点：BanditSpec（ICML 2025）已用在线学习选择投机配置；Learning to Draft（ICLR 2026）直接优化 draft/verify 吞吐；Nightjar 已处理关闭投机与切换成本。具体比较见 [文献审计](../research/literature-audit.md)。

项目定位为 **复现与受限场景扩展的工程研究**。我们希望得到三个可否证结论：

- RQ1：在单请求、有限显存、短输出条件下，已有自适应策略是否优于在开发集选择的固定长度？收益是否被探索、控制和运行时开销抵消？
- RQ2：简单的、离线实测校准的上下文长度查表策略，能否达到在线策略相近或更好的请求延迟？复杂控制是否必要？
- RQ3：细粒度测量本身是否改变策略排名？哪些退化来自算法，哪些来自同步、CPU 开销和缓存实现？

H1/H2 都可能被否证。若固定长度或普通解码更好，应保留这一结论，而不是反复改测试集寻找加速。只有发现可重复的真实工程瓶颈、实现修复并隔离其效果，才能进一步提出性能贡献。

质量分三层：E1 可用工程与机制理解；E2 可信复现、强基线与边界分析；E3 新方法/可发表贡献。四周目标是 E1+E2，E3 目前没有证据。与 Columbia Statistical Foundations 的联系在于统计估计、实验设计和决策，而非把系统跑分当统计方法创新。

## 2. 当前实机事实与启动门槛

证据：[环境 JSON](../../evidence/environment/2026-11-28-hardware.json)。

| 项目 | 实测/观察 | 对计划的影响 |
|---|---|---|
| GPU | 4060 Laptop，8188 MiB，总量中当时空闲 5895 MiB | 模型权重估算不能代替峰值 VRAM；运行前重查 |
| 主存 | 15.69 GiB | 禁止并行加载多个完整模型副本或存全 logits |
| 系统 | Windows 11，无 WSL | 首选原生 PyTorch eager CUDA |
| Python | 3.12.0；当前解释器没有 torch/transformers 等 | 在项目内新建 venv，不能假定已有环境可复用 |
| 原C盘快照 | 12.08 GiB | 已通过整体迁移处理，保留旧快照便于追溯 |
| 当前项目实体 | D:\AI-Projects\SpecDecode-Lab，D盘约260.33 GiB空闲 | 原C目录保留junction入口；内容hash已校验 |

20 GiB 是本项目留给 wheel、解压、一个模型权重格式、缓存与结果的保守工程门槛，不是 PyTorch 官方最低要求。空间量门已满足，但M0仍要把各项预计bytes写入storage-budget.json，并在项目物理目录内创建缓存/临时目录。迁移记录见[路径证据](../../evidence/environment/project-location.json)，不是另一份重复项目。当前尚未安装依赖或下载模型权重。

本轮只读检查不含 CUDA runtime smoke，因此“显卡存在”不等于软件栈已验证。

## 3. 冻结首版范围

- 一个目标模型：`EleutherAI/pythia-1.4b`，revision `fedc38a16eea3bd36a96b906d78d11d2ce18ed79`。
- 一个草稿模型：`EleutherAI/pythia-160m`，revision `50f5173d932e8e61f858120bcb800b97af589f46`。
- 两者 tokenizer.json、tokenizer_config、special_tokens_map 的 SHA256 已分别一致；配置 vocab=50304，tokenizer 实际词表=50254，应比较 token ID。证据见 [manifest](../../evidence/upstream/pythia-manifest.json)。
- 一个精度：FP16 起步，`eval()`、`torch.inference_mode()`、eager attention、greedy、batch=1。若出现数值不一致，定位后可在开发阶段整体切 BF16；所有对照一起重跑，禁止按策略换精度。
- 输入长度先 128，后加 512；最大输出预算 32/128。始终小于模型 2048 context 上限。自然 EOS 计入正确性，输出实际长度单独记录。
- 动作集合正长度 `{1,2,4,8}`。`k=0` 在两周版是**本请求内吸收态**：之后不恢复草稿，下一请求彻底重置。明确放弃该请求后段重新获益的可能。
- k=0 仍走 assisted loop，不等于切换到普通 `generate()` 的实现性能；普通 AR 单列基线。真正退出循环或安全恢复草稿不是首版内容。
- 不做采样、beam、连续 batching、网络服务、量化、CUDA kernel、训练 drafter、DSpark 或多模型支持。只承诺单进程 CLI 和 Python 调用。

Transformers 固定 v5.24.1 / commit `e68083bdf4035ba6d75976a3b7ce15c98a61f278`。本轮保存的是源码证据，不是已经安装的项目依赖。PyTorch 候选固定 `2.9.1` CUDA 12.6；官方有 Windows wheel，且满足 HF 源码要求的 torch>=2.6。安装后必须跑 smoke，才锁定完整依赖与 wheel hash；失败最多尝试一次经记录的兼容版本调整。

## 4. 方案选择与个人贡献

| 方案 | 代价与收益 | 选择 |
|---|---|---|
| 完全重写 greedy speculative loop | 更易控制，但要自己承担 cache/EOS/processor 正确性 | 四周首版不采用 |
| 固定 HF 版本，组合 candidate generator，局部注入 | 复用验证主循环，同时进入关键状态接口 | 首选 |
| 只调 generation_config 做 benchmark | 最快，但个人核心实现有限 | 仅作为最小基线 |

新增功能：统一的策略协议、可审计决策与请求日志、局部 HF adapter、离线成本表控制器、吸收式停草稿、安全状态重置、验证与实验 CLI。上游已有的接受判定、原始动态策略、模型前向不能算个人发明。

当前 HF 有严格的 `type(self) is AssistedCandidateGenerator` 检查。直接继承这个类可能悄悄禁用 sklearn 动态阈值路径；应保留原类实例并组合包装。每请求新建 candidate generator，重设 assistant generation_config 的持久阈值与草稿长度。通过 identity wrapper 与未改动 HF 的逐 token 对照，确认 adapter 没改变基线语义。

## 5. 控制器的具体、可测试定义

### 5.1 两周主策略：离线成本表

开发集上用固定 k 路径收集每轮的上下文长度、实际 committed token 数和CUDA event stream span。桶宽固定64token，`bucket=floor(prefix_len/64)`，另有phase=prefill或steady；首轮prefill不与稳态轮混合。128起点、输出最多128可经过128–191与192–255，512起点可经过512–575与576–639，确有可跨桶范围。只对实际有数据的桶拟合，每phase/桶/k至少3个不同来源；同来源多轮不算多个独立来源。按phase、桶与k估计代理成本：

`cost[b,k] = sum(completed_cuda_event_span_ms) / sum(committed_tokens)`。

event span可能包含CPU提交空隙，不是纯kernel时间，也不是完整请求wall time。它是控制器的代理信号；最终效果仍用完整请求wall time检验。若开发集上代理与真实排名不一致，退为按完整请求校准的请求级lookup，并记录范围变化。这里 committed 包含已接受草稿和目标补充 token，EOS/长度限制下按实际提交数计算，不用一律 `matches + 1` 替代。不得平均每轮 `tokens/time` 后当作整段吞吐。

每轮只读取当时可得的prefix length、是否首轮、剩余最大输出预算、当前策略状态和已发生历史。查表选择预测单位成本最低的k；变化不足5%时保留当前正k；若k=0预测更优则进入吸收态。5%是预设工程防抖参数，不是安全保证。空桶/不足3来源的稀疏桶使用开发集全局最优固定k；表缺失或损坏应报错。必须记录每桶来源数、实际跨桶次数、正k切换次数和吸收态触发率；没有跨桶/切换时不声称验证请求内适应，不能为制造切换而改测试数据。

首版成本表在测试前冻结，不在最终测试上更新。可加入“去掉分桶”“去掉防抖”的消融，但不能把每种变体都重新调参直到获胜。online EWMA 和重新探索仅在四周范围仍有工时、且重新审查后考虑。

### 5.2 强自适应对照

除 HF heuristic/dynamic 外，实现一个 **time-feedback UCB-inspired** 对照。它是受 BanditSpec 启发的简化比较器，若没有逐公式复现和核对作者代码，禁止命名为完整 BanditSpec 复现。首版只在正 k 集合上探索，每请求重置，未尝试的臂按1/2/4/8先各试一次；探索开销完整计入请求时间。`raw_reward = actual_committed_tokens / completed_event_span_seconds`；它是GPU stream span代理而非完整wall reward。反馈只能在end event完成后取得，记录延迟；所有初始臂pending时沿用开发集最佳fixed，不等待GPU。

参考算法固定为：开发集确定`scale = 2 * max(valid_development_round_rewards)`；`reward = clip(raw_reward / scale, 0, 1)`；已观测臂分数`mean_reward + sqrt(2*log(1+completed_rounds)/observed_count)`，取最大者，平局取较小k。未观测但已pending的臂不重复做初始化；其他已完成反馈照常更新。参数、截断比例和pending轮次必须报告。该简化对照没有本场景regret保证，也不代表原论文全部能力。

普通 AR 和 assisted-k0 已是“不投机”对照，不把缺少 k0 的简化 UCB 说成胜过完整论文。若要主张方法优于已有自适应算法，须另行实现或运行论文对应完整版本；这不是两周验收条件。

### 5.3 状态与计时边界

`get_candidates` 前做决策；`update_candidate_strategy` 后记录可用反馈。显式记录 requested_k、actual_draft_tokens、accepted_draft_tokens、committed_tokens、prefix_len、EOS、fallback_reason。不能把候选不足 k、提前 EOS 或剩余长度截断误算为低接受率。

主结果用请求级 GPU synchronize + perf_counter，包含控制、既有运行时同步和实际生成；tokenization、模型加载、离线校准分别计时。lookup主跑分不需要每轮events，校准/诊断才添加；UCB必要的event记录和query属于其运行开销，完整计入。另测 tracing on/off。事件尚未完成时不能偷读未来结果或为每轮决策强制同步；使用明确的延迟反馈策略。

## 6. 文件职责与预期接口

以下为**将来执行任务时创建**的文件；现在不存在 CLI，也不能把下列命令当成已运行。

| 文件 | 单一职责 |
|---|---|
| pyproject.toml | 包元数据、依赖、pytest GPU 标记、`specdecode-lab` CLI |
| configs/pilot.json / experiment.json | 模型 revision、精度、策略、数据哈希和实验规模 |
| src/specdecode_lab/doctor.py | 环境、空间、CUDA、模型/tokenizer 兼容检查 |
| src/specdecode_lab/runner.py | 模型生命周期、生成参数、单请求串行运行 |
| src/specdecode_lab/hf_adapter.py | 固定 HF 版本注入、组合 wrapper、恢复与重置 |
| src/specdecode_lab/policies.py | fixed、lookup、UCB-inspired 协议与状态 |
| src/specdecode_lab/telemetry.py | 分层计时、实际 token 计数、JSONL schema |
| src/specdecode_lab/data.py | 来源分组、prompt manifest、长度和 split |
| src/specdecode_lab/analysis.py | 配对延迟、聚合吞吐、bootstrap、图表 |
| src/specdecode_lab/cli.py | doctor/smoke/calibrate/verify/run/analyze 子命令 |
| tests/test_policies.py | 可手算决策、防抖、状态重置、禁止未来反馈 |
| tests/test_adapter.py | identity、吸收式 fallback、异常后恢复 |
| tests/test_greedy_gpu.py | 真模型 AR/assisted 逐 token 对照 |
| tests/test_metrics.py | EOS、committed、比率聚合与时间边界 |
| .agents/skills/verify-specdecode-lab/ | 在基线可运行后生成并证明的验证流程 |

策略协议为 `choose(prefix_len, remaining_budget) -> int`、`observe(round_record) -> None`、`reset() -> None`。lookup 的 observe 仅记录，不改变冻结表；UCB 的 observe 更新已完成动作统计。adapter 所有更改在 `try/finally` 恢复，版本不匹配 fail closed。

## 7. 按依赖执行的任务

### M0：环境与存储门槛，3–5 小时

文件：evidence/environment/storage-budget.json、environment-lock.json、logs/setup.log；后续 pyproject.toml 与 doctor.py。

- [ ] 重查 GPU、磁盘、已有 Python；列出 CUDA wheel、一个权重格式、解压/缓存与保留空间预算。空间未达则只继续文献、CPU 逻辑与文档，GPU 安装暂停。
- [ ] 通过空间门槛后，在项目内建立 `.venv`、`.cache/pip`、`.cache/huggingface`、`.cache/tmp`。HF_HOME、PIP_CACHE_DIR、TEMP/TMP 仅在项目启动进程设定，不更改系统全局变量。
- [ ] 先安装 torch==2.9.1 的 cu126 wheel，再安装 transformers==5.24.1、accelerate、scikit-learn、pytest；记录最终依赖 freeze、安装来源与 wheel hash。只下载所需模型文件，避免 bin/safetensors 双份。
- [ ] 跑 GPU smoke：CUDA tensor 小矩阵、同步、正确数值、device capability、FP16；保存 stdout/退出码。随后按 fixed revision 加载模型，先普通生成，再原生 assisted；输入 32 token、输出 8 token。
- [ ] 记录 allocator peak allocated/reserved、设备全局显存遥测、RAM；模型总量不能只依据参数大小推断。若失败，保留日志和最小复现。

计划使用命令（门槛通过后）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install transformers==5.24.1 accelerate scikit-learn pytest numpy
.\.venv\Scripts\python.exe -m pip freeze
```

验收：硬件与软件 smoke 成功、空间有余量、同一模型对两条路径可运行。最多 6 小时或两天的有限工作时段处理环境；没有通过不得开始性能优化。模型缩小只为排障，不能悄悄改变正式研究对象。

### M1：最小 CLI 基线与验证闭环，5–7 小时

文件：runner.py、cli.py、configs/pilot.json、tests/test_greedy_gpu.py、项目本地 verification skill。

- [ ] 建 `doctor`、`smoke`、普通 AR 与原生 assisted CLI；所有输入、输出与退出码保留。
- [ ] 先用 8 个开发提示比较 token IDs，再覆盖 EOS、max_new_tokens=1、完全接受/首个拒绝/中途拒绝的受控案例、重复请求状态、长度边界。
- [ ] 生成验证 skill 与 feature map，真实跑通 `doctor → smoke → verify → JSONL artifact`；清理仅本次临时状态，证据保留。
- [ ] 每项记 tested revision、命令、expected/actual。GPU unavailable 是 blocked，不计作 passed；CPU mock 不替代此验收。

预期接口：`specdecode-lab doctor --out evidence/environment/doctor.json`；`specdecode-lab smoke --config configs/pilot.json --out results/smoke.json`；`specdecode-lab verify --suite greedy --out evidence/verification/greedy.json`。

验收：CLI 从新目录运行完成；正确性用例零未解释 token 差异。浮点差异先定位，不能通过放宽文本相似度阈值让测量继续。

### M2：adapter、计时与固定控制，5–7 小时

文件：hf_adapter.py、policies.py、telemetry.py、test_adapter.py、test_metrics.py。

- [ ] 写 identity wrapper，保持真实 AssistedCandidateGenerator 类型与其动态阈值路径；未改动 HF 对照须逐 token 一致。
- [ ] 接固定 k=1/2/4/8、absorbing k0；设置 constant schedule、关闭 confidence 截断，避免“固定 k”实际被提前停止。每请求 reset 持久配置。
- [ ] 证明停止草稿后不再调用 draft forward、target 仍正常推进；下一请求重新建立 cache。测试异常也恢复注入点。
- [ ] 实现 complete-request 主计时与诊断模式，报告 instrumentation 税。记录实际 committed 数，不把 draft 数等同输出数。

核心手算验收：两轮 `(n,t)=(2,1),(8,4)` 聚合=2 tokens/s；`(1,1),(9,3)` 聚合=2.5，不能得出逐轮均值2。k0 后任何正 k 选择应被吸收规则拒绝。计时器只接收单调时间，非正耗时/零 committed 的异常记录不得混入正常吞吐。

### M3：开发校准与简单控制器，5–7 小时

文件：data.py、policies.py、configs/experiment.json、data/manifests、results/calibration、tests/test_policies.py。

- [ ] 先冻结数据来源、组划分和 prompt ID；最终测试封存。见 [实验协议](../research/experiment-protocol.md)。
- [ ] 在开发集校准 fixed grid、assisted-k0 以及完整请求成本。拟合固定桶 lookup，保存输入哈希与拟合版本。
- [ ] 写 lookup 与5%防抖、空桶 fallback、吸收态；用手算表验证：current cost=10，candidate=9.8不切换；candidate=9.0切换；k0最佳后不可重入。
- [ ] 比较未改动HF dynamic、固定长度和lookup；只在开发集判断是否有继续价值，不调最终测试。

门槛：若所有 assisted 策略在两个长度条件都比 AR 慢，先分析控制/草稿成本。不存在可修复瓶颈时，将交付改为边界复现与失败分析；不再堆复杂在线控制。

### M4：两周最小成果，6–7 小时

文件：analysis.py、results/test-v1、docs/research/report-v1.md、docs/research/contribution-ledger.md。

- [ ] 运行小规模封存测试：24来源提示、输入128、输出预算32/128、每条件3次，策略按协议排序随机化。
- [ ] 对 AR、assisted-k0、开发集最佳 fixed、HF heuristic、HF dynamic、lookup 完成同口径比较。若 UCB 对照未完成，只报告这六项，明确尚未覆盖强时间反馈算法。
- [ ] 生成逐请求原始 JSONL、配对延迟图、控制开销与退化条件；先检查正确性再生成性能汇总。
- [ ] 用户口头解释 acceptance、cache回退、吞吐分母、固定baseline选择和一个负结果；写贡献清单与复现命令。

两周成果可作为学习/工程版本。缺少时间反馈对照时，不支持“优于现有自适应方法”的研究结论。

### M5：四周研究版的强基线与消融，8–12 小时

- [ ] 完成 time-feedback UCB-inspired；逐项列出与 BanditSpec 的差异。保留自然 reset/cold-start 开销。
- [ ] 扩到48来源提示、输入128/512、输出32/128、五次重复，先按pilot预计总GPU时间；超预算则预先缩小条件而非选择性删差结果。
- [ ] 做查表全局/分桶、防抖开关、主计时/诊断模式的限定消融。强基线有明显优势时照实报告。
- [ ] 预设 prose→code 的分布变化作为受控外推测试；不能称普遍稳健或真实生产分布适配。
- [ ] 完成独立结果审查、方法限制、复现 README 和一页申请说明。

### M6：收尾与可选上游贡献，4–6 小时

- [ ] fresh-process 运行公开复现命令，确认缓存命中不是隐含前提。
- [ ] 区分自己写的策略/adapter、继承上游、AI协助与本人验证。
- [ ] 用实测值写项目介绍：设备、模型对、输入输出、强基线、效果与不确定性；未测数字保持不写。
- [ ] 若确有通用 bug/接口需求，再核查 issue/PR 并准备小 patch。上游接受与合并不作为四周完成条件。

## 8. 通过、继续与停止规则

| 门槛 | 当前状态 | 通过条件 | 未通过怎么办 |
|---|---|---|---|
| G0 存储/软件 | 迁移后空间量门已满足；精确安装预算/软件未执行 | 精确预算+余量，CUDA smoke成功 | 只运行有明确预算的安装与smoke |
| G1 可运行/正确性 | 未执行 | 原生AR/assisted及adapter零未解释差异 | 保留最小复现，暂停性能结论 |
| G2 可研究空间 | 未执行 | 有可测策略差异或明确瓶颈；非噪声假象 | 收缩为边界复现，停止复杂方法 |
| G3 完整工程 | 未执行 | 真CLI、策略、日志、验证、复现 | 补实现，不用图表代替功能 |
| G4 性能收益 | 未执行 | 对预设强基线，配对区间支持收益，且开销已计入 | 报无明确收益，不造改善 |
| G5 新方法研究 | 未建立 | 机制与文献区分＋更广证据 | 维持工程研究定位 |

建议把5%相对延迟改善作为“值得继续优化”的工程参考，不是保证或显著性阈值；若区间宽仍不能定论。任何正确性失败均优先于速度收益。

## 9. 交付与审查

当前交付为计划、实验协议、文献/源码依据、学习路线及独立审查。开始运行后，每个阶段都有 evidence/ 与 results/ 对应文件；状态只在实际验收后更新。

独立审查者不得参与主计划撰写，检查固定快照/hash、致命缺陷、最近相关工作、强baseline、数据泄漏、GPU测量、个人学习和时间预算；修订后再审。研究计划通过不等于代码、速度或新颖性已通过。

来源：[HF v5.24.1](https://github.com/huggingface/transformers/tree/e68083bdf4035ba6d75976a3b7ce15c98a61f278)、[PyTorch Windows/CUDA版本](https://pytorch.org/get-started/previous-versions/)、[BanditSpec](https://proceedings.mlr.press/v267/hou25h.html)、[Learning to Draft](https://proceedings.iclr.cc/paper_files/paper/2026/hash/34345e243156da67605d4b63d71c8d98-Abstract-Conference.html)、[Nightjar](https://arxiv.org/abs/2512.22420)。
