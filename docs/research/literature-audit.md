# 投机解码控制器：文献与机制重复性审计

检索日期：2026-11-28（Asia/Shanghai）。范围：单 GPU、batch=1、链式草稿、greedy decoding，候选长度含普通解码动作。本文是定向证据审计，不是系统综述或已完成的论文复现。

## 核心结论

**“按实测代价动态选择草稿长度，收益不佳时关闭投机解码”已有直接先例，不能作为本项目的方法新颖性。** 最直接的重合是 BanditSpec 的长度选择实验、Nightjar 的关闭/重启和切换成本，以及 Learning to Draft 的实际吞吐目标。更早的 Leviathan 等工作也已分析草稿代价与最优长度。

仍值得做的定位是：**在 8GB 笔记本 GPU、单请求、小模型、有限输出长度下，复现和审计自适应策略的端到端收益，交付正确可用的 HF 扩展，并解释冷启动、测量、缓存同步和控制开销何时吃掉收益。** 设备变化本身不构成新研究问题；可迁移的机制分析、公平强基线与可复现代码才形成增量。是否获得正收益待实测。

## 使用工具与检索记录

- 使用 Consensus `search`，查询：`speculative decoding adaptive draft length cost aware bandit online latency`。对 BanditSpec、SpecDec++、Learning to Draft 分别调用 `fetch` 核实记录。没有调用收费的全文工具。
- 使用公开一手资料补充全文：PMLR、arXiv、ICLR proceedings，以及 HF/Cohere 官方工程文章。没有采用资讯聚合页的性能数字作证据。
- Web 查询：`speculative decoding dynamic draft length cost aware optimal adaptive contextual bandit`；`BanditSpec speculative decoding`；`Nightjar speculative arxiv`；`Hardware-aware Dynamic Speculative Decoding Cohere`；`Learning to Draft Adaptive Speculative`；`SP²EC speculative decoding`。
- Consensus 返回结果中 BanditSpec 为 [3]、SpecDec++ 为 [6]、Learning to Draft 为 [10]。这些编号仅保留该次插件结果的对应关系，不代表重要性排序。
- 重要限制：未检索到不等于不存在；未执行上述仓库；未证明某个上游愿意接受我们的功能。

## 五项最直接的先例

| 工作与发表状态 | 已有机制 | 与本项目的实质关系 | 本轮阅读层级 |
|---|---|---|---|
| **Leviathan, Kalman, Matias, 2023 — Fast Inference from Transformers via Speculative Decoding**，ICML 2023 / PMLR | 给出分布保持的投机采样与墙钟代价分析；根据接受率和草稿/目标运行成本选择长度 | 不能把“接受率＋成本决定长度”当首次提出；理论的简化资源假设不能直接视为本机性能保证 | 正文 §2、§3.1–3.5、实验范围；没有逐行检查全部附录证明 |
| **Huang, Guo, Wang, 2024/2025 — SpecDec++: Boosting Speculative Decoding via Adaptive Candidate Lengths [6]**，2024 预印本，COLM 2025 | 将候选长度决策表为 MDP，训练接受预测头并按拒绝风险停止草稿 | “加入接受概率预测/校准后动态早停”已有相近方法；我们的免训练小控制器可作工程差异，不能据此声称算法首创 | v3 摘要、正文结构、方法概述；未完整阅读理论与训练实现 |
| **Hou et al., 2025 — BanditSpec: Adaptive Speculative Decoding via Bandit Algorithms [3]**，ICML 2025 / PMLR | 在线 bandit 选配置；§6.2 用实测吞吐选择长度 γ∈{0,…,4}，其中 0 是普通解码 | 与“离散 k＋实测时间＋fallback”高度重合；只比较 HF heuristic 不足证明方法增量 | 正文 §3、§6.1–6.2，以及实验与理论目标的区别；未完整复核 regret 证明 |
| **Li, Zhang, Zhang, Wang, Fu, Lai — Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving**，2025 初稿、2026 v5；有出版社记录 | 在线按 batch context 选择长度，关闭投机；考虑 0→正长度时 draft KV 重建开销；v5 另有显存压力下 draft offload | 停止投机、重启惩罚、关闭后反馈消失均已有研究；我们的 batch=1 链式短请求实验应作为缩小设置的复现扩展 | v1 §2–3，随后核对 v5 §4–5 与修订摘要；没有复核内存迁移实现或全部理论 |
| **Zhang et al., 2026 — Learning To Draft: Adaptive Speculative Decoding with Reinforcement Learning [10]**，ICLR 2026 | 以 draft/verify 周期吞吐为 reward，协同训练深度和验证规模策略 | “直接优化真实时间而非接受率”也已有先例；它针对树式草稿和 RL，我们可限定为无需策略训练的链式控制 | 正文 §3–5，含 reward、训练过程、比较方法与实验设置；未完整复核 PPO 训练代码 |

### 一手链接与本地副本

- Leviathan et al.：[PMLR 记录](https://proceedings.mlr.press/v202/leviathan23a.html)、[官方 PDF](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf)、[本地 PDF](../../references/papers/leviathan-2023.pdf)。
- SpecDec++ [6]：[arXiv v3 与发表说明](https://arxiv.org/abs/2405.19715v3)、[正文](https://arxiv.org/html/2405.19715v3)、[作者代码](https://github.com/Kaffaljidhmah2/SpecDec_pp)、[已 fetch 的 Consensus 记录](https://consensus.app/papers/huang-guo-specdec-boosting-speculative-decoding-via-adaptive/w:877ebc0c-aef6-4aae-a0c2-467d5c7e4392/)。
- BanditSpec [3]：[PMLR 记录](https://proceedings.mlr.press/v267/hou25h.html)、[正文](https://arxiv.org/html/2505.15141v1)、[作者代码](https://github.com/sail-sg/BanditSpec)、[本地正式版 PDF](../../references/papers/banditspec-2025.pdf)、[已 fetch 的 Consensus 记录](https://consensus.app/papers/yunlong-zhang-banditspec-adaptive-speculative-decoding-via/w:71038d2b-cc0d-47ac-a62f-d53a6c6858fe/)。
- Nightjar：[arXiv v5](https://arxiv.org/abs/2512.22420v5)、[v5 正文](https://arxiv.org/html/2512.22420v5)、[出版社记录](https://www.sciencedirect.com/science/article/pii/S1383762126002079)、[本地 v5 PDF](../../references/papers/nightjar-v5-2026.pdf)。出版社与 arXiv 版本未逐字核对，不混用表格数字。
- Learning to Draft [10]：[ICLR 正式记录](https://proceedings.iclr.cc/paper_files/paper/2026/hash/34345e243156da67605d4b63d71c8d98-Abstract-Conference.html)、[正文](https://arxiv.org/html/2603.01639v1)、[作者代码](https://github.com/zhzihao/Learning-to-Draft)、[已 fetch 的 Consensus 记录](https://consensus.app/papers/zhang-yu-learning-to-draft-adaptive-speculative-decoding/w:f228352a-a16c-47ad-9373-b750d55d8d55/)。

下载来源、字节数与 SHA-256 记录在 [download-manifest.json](../../references/papers/download-manifest.json)。下载成功不等于完整阅读或复现成功。

## 基础与最新补充资料

**Chen et al., 2023 — Accelerating Large Language Model Decoding with Speculative Sampling。** 作者为 Charlie Chen、Sebastian Borgeaud、Geoffrey Irving、Jean-Baptiste Lespiau、Laurent Sifre、John Jumper。本轮核实摘要与作者信息；改进拒绝采样保持目标分布是随机采样扩展的基础，首版 greedy 不需要同时重现全部采样路径。[arXiv](https://arxiv.org/abs/2302.01318)。不能把它误称为另一篇题名为 SpecDec 的论文。

**HF 动态投机解码。** 已有置信度早停与动态 lookahead，是代码层必须直接比较的强基线；实际版本、默认值和跨请求状态由源码审计文件确认。[官方文章](https://huggingface.co/blog/dynamic_speculation_lookahead)、[candidate generator](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/candidate_generator.py)。

**Cohere, 2026 — Hardware-aware Dynamic Speculative Decoding。** 官方工程说明已用离线 goodput profiling 得到运行时长度 lookup，并考虑 vLLM 异步调度与 CUDA Graph 的兼容性。由此，简单的离线 context-length/成本 lookup 是值得比较的廉价强对照；把 profiling table 本身称新方法不成立。[官方文章](https://cohere.com/blog/hardware-aware-dynamic-speculative-decoding)。

**Huang et al., 2026 — SP²ec: Adaptive Self-Speculative Decoding for Vision-Language Models。** 最新直接相关工作已将 wall-time regret 作为目标，并针对 self-speculative 的有序配置利用单峰结构。本轮只核实摘要与作者主页的接收信息，未读正文；不能借其理论保证支持我们未验证的链式控制器。[arXiv](https://arxiv.org/abs/2610.18735)、[作者主页](https://y-hou.github.io/)。本项目首版不增加 VLM 或 self-speculative 复现任务。

## 文献对计划的必要修改

1. **贡献定位：** 使用“复现与工程扩展”“受限设备下的收益边界评估”。没有新的机制证据前，不使用“提出新型代价感知算法”“首次动态关闭”等表述。
2. **强基线：** 普通目标模型解码；固定 k 网格且在开发集选定；HF 现有动态策略；一个同 action space 的简单吞吐/UCB 式在线对照；廉价离线 lookup。若只实现简化 UCB，不称完整复现 BanditSpec，也不继承其理论保证。
3. **成本口径：** 主结果是完整请求的同步 wall-clock 与实际提交 token 数。每轮 goodput 的算术平均 `mean(n_r/t_r)` 一般不同于 `sum(n_r)/sum(t_r)`，不能用前者代替端到端结果。
4. **关闭动作：** 关闭后没有新接受反馈，重启需要缓存追赶；短请求内频繁切换可能比永不切换更差。首版可以限定为本请求余下部分不再生成草稿，由target继续；HF的zero-draft assisted仍有bookkeeping，不能等同原生普通AR路径，必须分别计时。重新启用留到后续经过测试的版本。
5. **短输出开销：** 在线探索、profiling、CPU/GPU 同步和控制耗时均计入预算。先用开发集判断短输出是否有足够轮次摊销，不能拿长输出结果代表日常短请求。
6. **假设限制：** 独立同分布接受率、恒定验证时间、足够并行资源和单峰吞吐均需验证，不能直接继承论文简化假设。质量保持来自正确的验证/回退路径，而非接受概率预测准确。
7. **样本独立性：** 不把一条长生成中的每个 token 当作独立实验样本；按 prompt/请求做配对汇总和重采样，计时重复反映设备噪声，不能当作新增独立文本。
8. **可比性：** 原论文的 A100、4090、多请求、树式草稿或大模型性能数字不能移植到 4060。即使本机得到正收益，也只先报告本机、已测模型与输入范围。

## 推荐的可检验问题

- **RQ1：** 对同一个目标/草稿模型对，输入与输出长度如何改变最佳固定 k，以及投机解码是否有收益？
- **RQ2：** 加入实测成本后，控制器能否在未用于调参的请求上优于 HF 动态策略及开发集选出的固定 k？控制开销计入后结论是否仍成立？
- **RQ3：** 如果收益主要来自少数长度/领域条件，便宜的离线 lookup 是否已经足够？在线控制的额外复杂度在哪些条件下值得？

这三问能够产生有用的工程研究，即使答案包含“某些条件下无收益”。若完全没有可复现的优化空间，可完成可信负结果与故障诊断工具，但不能仍把项目表述为成功加速。若拟进一步投稿，还需要扩大模型/硬件、证明更普遍的新机制，或形成有价值的可复现基准；本轮资料不足以作出发表承诺。

## 给学习阶段的最小阅读顺序

1. Leviathan §2：用手算例子解释草稿、验证、首个拒绝、额外 token；能说明为什么 greedy 输出必须一致。
2. Leviathan §3.3–3.5：自己写出简化速度模型，标记每个假设；用实测数据检查哪个假设失效。
3. HF 源码：沿调用链定位 candidate generation、验证、缓存裁剪和策略更新；画出状态变化。
4. BanditSpec §6.2 与 Nightjar v5 §4–5：解释已有在线长度选择和重启成本，与本项目的实际增量逐条对照。
5. Learning to Draft §3–5：理解接受长度与真实吞吐的差别；首版只借鉴目标与对照设计，不训练 PPO。

完成以上阅读不要求声称完整读完全部论文，也不应仅凭摘要在申请材料中写“复现了论文”。
