# v3 定向证据核查与贡献重合表

核查日期：2026-11-28（Asia/Shanghai）。作者角色：B，仅信息核查；没有运行 GPU、复现论文或替代 C 的独立审核。适用计划：`docs/plans/2026-11-28-contribution-plan-v3.md`，SHA256 `85fd95607bd400b36bb90e134b79b7665e96067bb03d07d5b452cf46e2bee156`。v2 的逐轮 adapter、UCB、cache 重入不是本轮实现要求。

本轮先读取 AGENTS、STATUS、v3、v2 协议、已有 implementation-audit 和 literature-audit；复用原始源码缓存，并定向在线核实官方来源。`evidence/v3-sources/source-index.json` 保存本轮来源和固定版本信息。这里的“复用审计”不表示 B 本轮重读了论文全文。

## 1. 结论边界

请求级 AR/k4 选择器可以形成可维护工程原型。离线成本查表、根据成本选择草稿长度和关闭投机均已有先例，不能称本项目首次发明。v3 的可能研究增量是消费级 GPU 上短请求的收益边界、分桶相对 GLOBAL 的增量、测量不稳定与校准摊销；是否存在这些增量必须由独立观察/测试支持。

固定 k4 是今晚限定基线，不是开发集选择的最佳固定 k。即使 BUCKET 超过 k4，也不能推出超过强固定基线或现有在线方法。没有复现 BanditSpec、Nightjar 或 Cohere/vLLM 系统，不能将本项目的选择器标为这些论文的完整复现。

## 2. 证据表

下表的阅读层级严格区分本轮检查和历史审计。全部链接访问/核查日期为 2026-11-28；动态网页无 commit 的明确记为未固定网页快照，不冒充软件版本证据。

| 来源、版本与一手链接 | 本轮阅读层级 | 支持的结论 | 不能支持的结论 |
|---|---|---|---|
| HF Transformers `v5.24.1` / `e68083bdf4035ba6d75976a3b7ce15c98a61f278`，[candidate_generator.py](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/candidate_generator.py) | 检查缓存源码 L110–121、L239–283，并通过 GitHub connector 取同 commit 文件；没有执行库 | k/阈值从 assistant generation config 读取；原类和 sklearn 等条件决定 ROC 更新；短请求不必更新阈值 | 配置正确不等于本机生成正确；未观察更新不自动等于基线被关闭 |
| 同 commit，[generation/utils.py](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/utils.py)、[configuration_utils.py](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/configuration_utils.py) | 定向检查 assisted 调用和持久状态路径，复用既有默认值审计 | 普通 AR 与 assisted k=0 不应混称；请求配置应隔离；默认动态上限 20、初始阈值 0.4 | 不证明所有可能的 wrapper 或配置传递都正确；必须测实际调用链 |
| Leviathan et al., ICML 2023，[正式论文](https://proceedings.mlr.press/v202/leviathan23a.html) | 复用历史审计：正文 §2、§3.1–3.5；本轮未重新通读 | 草稿正确性与代价/接受率分析已有基础 | 不给本机 FP16 每个 token 相等或加速的实测保证 |
| Hou et al., BanditSpec, ICML 2025，[正式记录](https://proceedings.mlr.press/v267/hou25h.html)、[作者代码](https://github.com/sail-sg/BanditSpec) | 本轮核对正式记录/摘要；§6.2 长度 γ∈{0,…,4} 与吞吐反馈来自既有定向正文审计；未运行作者代码 | 免训练在线配置选择、实测反馈及普通解码动作已有直接先例 | 不能把本项目简单选择器称 BanditSpec 复现或继承其 regret 保证 |
| Nightjar，[arXiv v5](https://arxiv.org/abs/2512.22420v5) | 复用历史审计的 v5 §4–5；本轮未重读全文或执行代码 | 关闭/重启、草稿 KV 重建成本等已有讨论 | 不证明本轮请求间切换需要实现同一在线 cache 机制 |
| Cohere, Hardware-aware DSD，2026-07-10，[官方工程说明](https://cohere.com/blog/hardware-aware-dynamic-speculative-decoding) | 本轮阅读方法段、profiling/lookup 段和实现兼容段；未运行 vLLM PR；网页没有固定 commit | 离线 goodput profiling 后运行时查表选长度已有公开实现方向；异步调度和图捕获会改变工程成本 | 本文不同模型、EAGLE 和 serving 设置的速度数字不能转用；未逐项证明其表与 BUCKET 完全相同 |
| PyTorch 2.9，[CUDA semantics](https://docs.pytorch.org/docs/2.9/notes/cuda.html) | 本轮读异步执行/同步测量及 FP16 数值相关段；未执行 | CUDA 异步使未同步的 CPU 计时失真；可用同步边界或正确完成的 CUDA events | CUDA event 时间不能自动代替含 CPU 路由的请求 wall time；数值差异不能免责正确性失败 |
| PyTorch，[previous versions](https://pytorch.org/get-started/previous-versions/) 的 2.9.1 部分 | 本轮核对 Windows/Linux cu126 wheel 列表；网页无 commit | 2.9.1 的 Windows cu126 安装路线有官方依据 | 不证明本机安装/驱动/显存通过；无需因网页存在新版而升级被冻结版本 |
| NVIDIA，[CUDA minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) | 本轮读兼容表与限制；当前网页，无 commit | CUDA 12 与 13 的驱动需求不同；minor compatibility 有功能/PTX 等限制 | nvidia-smi 的 CUDA 字段不是本机已安装 toolkit；兼容表不能替代 smoke |

原始论文的全文 PDF 已在 `references/papers/`；下载不等于阅读全文。SpecDec++ 和 Learning to Draft 的更广泛重合保留在既有 `literature-audit.md`，本轮不追加未经需要的全文阅读或性能数字。

## 3. 功能重合与拟增加内容

| 本项目功能/问题 | 已有工作已做什么 | 本轮可增加什么 | 证明增量仍需什么 |
|---|---|---|---|
| 固定 k、接受率/成本、关闭投机 | Leviathan、HF、BanditSpec、Nightjar 已覆盖其不同形式 | 小型、可配置、可复现的请求级 AR/k4 实现和失败记录 | 真实 CLI、配置校验、两分支及 token 一致性证据；这首先是工程贡献 |
| GLOBAL 与长度 BUCKET | 离线 profiling lookup 已见 Cohere；条件化策略本身不是新概念 | 同一校准预算下隔离“是否需要输入长度特征” | 主比较 BUCKET vs GLOBAL；相同校准 run IDs；观察/测试无调参；报告策略相同时零增量 |
| 短请求、消费级 GPU 的边界 | 文献已有多种模型和设备性能分析 | 明确此设备/软件/模型/请求分布下获益与退化条件 | 来源配对、强固定基线、HF 原生动态、跨时段复测；仅 4+8 pilot 不能代表普遍边界 |
| 噪声保守回退、校准回本 | 控制开销与硬件感知并非首次讨论 | 同时保留原始成本、排名反转、路由开销和回本不确定性 | 预先定义 reversal/uncertain；完整校准成本；独立每请求节省；不能把 5% 写成显著性 |
| 库集成与维护 | HF 已提供验证与动态策略 | 项目本地 doctor/calibrate/run、版本指纹、证据追溯与 verification | 实际执行日志、fresh-process 复现、可定位的异常路径；不等同上游接受的开源贡献 |

## 4. 给 A/C 的固定实现提醒

1. `candidate_generator.py` L115–119 从 `assistant_model.generation_config` 深拷贝并填充默认值后读取 k 和 threshold。只更改目标模型 generate 参数不足以保证草稿配置生效。固定 k4 明确设 assistant `constant / 4 / 0.0`；HF 原生动态保留 `constant / 20 / 0.4`、sklearn 与精确原类。每次请求使用独立配置，记录最终有效值。
2. L251–254 需要 sklearn、非零 threshold 和 `type(self) is AssistedCandidateGenerator`。普通子类可能关闭 ROC 分支。L267 使用严格 `len(probs)>5`，且 matches 同时含 0、1，才有 ROC；L275 目标是 `fpr+3*fnr`；L281–283 同步两个内部阈值。短请求全接受或全拒绝时不更新可以符合设计。诊断应验证符合条件时的真实更新路径，不能强迫每条 pilot 请求更新。
3. 上述 ROC 权重是固定库策略中的代理成本，并非本机 wall latency 模型；不将其描述为已由本机校准的目标。用户选择器的请求级成本表也不应冒充 HF 原生动态内部机制。
4. 每请求 AR 真正不传 assistant；仍保持两个模型同样驻留，防止把卸载/加载造成的不等资源状态混入策略比较。cache 属于请求内部状态，不能将上一个请求的生成状态复用到下一请求。
5. 代码、模型 revision、dtype、attention backend、EOS、输出预算、输入桶和设备指纹变化后旧表失效；软件变更后的旧审查也不自动有效。加载失败不能静默冒用其他模型或 backend。

## 5. 测量、噪声与回本建议

以下是针对 v3 的实验推导/建议，不是声称某篇论文已证明本项目有效；采用时应由 A 固化到协议、C 审核。

- 主时钟：已 tokenized 的相同输入上，先 CUDA synchronize，再启动 wall clock，运行路由选择及原生 generate，完成 CUDA synchronize 后停止。这样计入选择和预填充；不把权重加载或 tokenization 混称 warm-generation latency。单独报告它们可得到另一种端到端口径。
- 校准及观察按相同来源/重复块内交错或随机顺序，保留 seed、实际顺序和 telemetry。记录温度、功耗/时钟可用性和后台活动，缺失时如实标注；不能删除慢轮只留“稳定”轮。A/C 应在看到观察结果前明确 reversal 是同来源的重复排名反转，还是预先固定的聚合比较；两者不要混写。仅两个重复不能证明噪声已充分刻画。
- 同源重复是计时噪声测量，不是新文本样本。先按来源/条件汇总，再做配对比较；正式 bootstrap 应按来源整体重采样保留其条件相关性。pilot 的 4 校准、8 观察不足以承诺统计显著或可靠 p99。
- 若每个配对方法输出完全相同，则同一集合 `sum(time)/sum(tokens)` 的分母对方法相同，比较顺序等价于 sum(time)。若失败、不同 EOS/输出或缺行导致分母不同，这种等价不成立；不能删失败行后继续声称完整请求更快。失败率、排除原因和正确性停止规则必须独立报告。
- 校准成本 C 至少保留所有额外校准运行的 wall time 与拟合开销；加载、warmup 等另列并说明是否额外。对 AR/HF-DYNAMIC 的保守口径可把全部专用校准计入。若要扣去“本来就会生成”的时间，须先定义反事实且单列，不能事后为好看而扣除。GLOBAL 与 BUCKET 共用同一批模型调用，不应在二者增量比较中重复收取 C。
- 从独立观察的来源配对延迟获得每请求平均节省 Δ，`N*=C/Δ`。Δ≤0 为不回本；Δ 区间跨 0 则上界可能无穷。报告分母和 C 的不确定性/重复时段敏感性，不能只给点估计。pilot 可计算探索性点值及逐来源范围，但不能伪装稳定的生产需求预测。
- 若 GLOBAL/BUCKET 均选择 AR，结论是当前校准没有足够证据支持投机；不能为了制造差异而改桶。若一桶只含两条校准来源，任何“该长度有效”的解释都必须承认内容与长度可能混杂。

## 6. 兼容性与云端边界

官方存在 Windows torch 2.9.1 cu126 wheel，提供先试本机的合理依据。驱动、Python ABI、实际 torch CUDA availability、矩阵乘法、模型加载峰值和短生成仍由 A 实测。Windows 依赖失败属于环境问题，不能直接推出 4060 容量不足；FP16 数值不一致也不能归类为显存不足。

本轮 B 未启动任何环境安装、GPU 任务或计费资源。现阶段没有本机实测不足的证据交给 B，因此没有必要提前列云端购买方案或启动云资源。

## 7. 文献核查状态与未决项

- 已确认：代价感知/动态长度/关闭/查表不能作为首次发明；HF 固定源码配置来源和更新条件；官方同步计时与 Windows cu126 路线。
- 待 A 真实运行、C 独立核查：有效 assistant 配置、符合条件的动态更新诊断、逐 token 一致性、错误恢复、原始 run IDs、校准重用、时钟范围与所有实际基线。
- 尚不能判断：性能收益、分桶增量、回本请求量、发表质量或上游可接受性。本文件不标任何审查“通过”。
