# SpecDecode full paper citation verification

**审查对象：** `docs/manuscript/specdecode-full-paper-en.md`  
**核查日期：** 2026-11-30  
**审查性质：** 独立、只读的引用与归因核查；未核查实验数值本身，未修改论文、代码或其他项目文件。

## 1. 最终结论

**结论：需要修改。**

9 条参考文献对应的工作均真实存在，没有发现虚构论文、伪造 arXiv 编号或失效到无关对象的 URL。正文对 [1]、[2]、[4]、[5]、[7]、[8]、[9] 的核心方法归因均可由一手来源直接支持，[6] 的方法归因也受原文支持。

但是，当前稿件仍有 4 项影响学术引用完整性的 **MAJOR** 问题：

1. [3] 把 Mamou et al. 的 DISCO 分类器论文和 Hugging Face 的置信度阈值实现合并为一个条目，且采用了与当前 arXiv 正式记录不一致的旧题名；正文论断实际只由 Hugging Face 官方文章支持，而不是由该论文支持。
2. [6] Nightjar 的六位作者全部写错或错位；该工作已有 2026 年正式期刊版本，当前条目还混用了 arXiv 版本号与年份。
3. 第 22 行关于 “looks up a length bucket” 已是已有工作的历史性判断，但 [3]-[8] 中没有一篇直接展示本稿使用的输入长度分桶查表策略。
4. 第 198 行把 “higher-precision attention” 归入 [1, 3-8] 的既有思想，但这些来源均不支持该归因。

严重程度汇总：**CRITICAL 0；MAJOR 4；MINOR 1。** 这不是“当前证据不足”：所需一手来源可以访问，问题是书目信息和正文归因需要修正。

## 2. 核查方法与证据边界

- 对正式发表论文，优先核对会议/期刊官方记录：PMLR、ICLR proceedings、COLM accepted-paper/OpenReview、Elsevier Journal of Systems Architecture。
- 对预印本，核对 arXiv 当前元数据、版本历史和可用的 HTML 全文，而不以搜索结果摘要替代原文。
- 对实现行为，使用 Hugging Face 官方文章；对数值行为，使用 PyTorch 官方文档。
- 对需要正文细节的论断，直接检查论文相应章节：BanditSpec Section 6.2、Nightjar Sections 4-5、SpecDec++ Sections 4-6、Learning to Draft 方法部分、Sequoia tree optimizer 部分。
- 本报告只判断“所引来源是否支持稿件中的外部归因”。本项目自己的实验、代码、日志和数值结果不因本报告而得到再次验证。

## 3. 逐条参考文献核查

### [1] Leviathan, Kalman, and Matias, ICML 2023

| 项目 | 核查结果 |
|---|---|
| 真实性与元数据 | **通过。** 作者、题名、ICML 2023、PMLR 202、页码 19274-19286 和 URL 均与 [PMLR 官方记录](https://proceedings.mlr.press/v202/leviathan23a.html) 一致。 |
| 核查方式 | PMLR 官方元数据、摘要和官方 PDF 入口。 |
| 支持的正文论断 | 第 20、36 行关于 draft-and-verify、并行验证以及在算法层面保持目标模型输出分布的表述受支持。 |
| 不支持或需限定 | 来源证明的是算法分布保持，不保证不同有限精度执行形状在具体 GPU 上 bitwise identical。稿件第 36 行已明确写出该限制，没有越界。 |
| 严重程度 | 无问题。 |
| 所需修订 | 无。 |

### [2] Chen et al., arXiv:2302.01318

| 项目 | 核查结果 |
|---|---|
| 真实性与元数据 | **通过。** 作者、题名、arXiv 编号、2023 年和 URL 与 [arXiv 官方记录](https://arxiv.org/abs/2302.01318) 一致。 |
| 核查方式 | arXiv 元数据及[全文 HTML](https://arxiv.org/html/2302.01318v1)，特别是 Introduction、Related Work、Section 4.2。 |
| 支持的正文论断 | 第 36 行的 modified/adjusted rejection sampling 受全文支持；论文还明确声明其工作与 Leviathan et al. concurrently and independently 完成，因此 “independently described” 有直接依据。 |
| 不支持或需限定 | 论文使用 “within hardware numerics” 限定分布保持；稿件没有把它夸大为跨执行形状的逐位一致。 |
| 严重程度 | 无问题。 |
| 所需修订 | 无。 |

### [3] Mamou et al. 与 Hugging Face dynamic speculation

| 项目 | 核查结果 |
|---|---|
| 真实性与元数据 | **部分通过。** arXiv:2405.04304 真实存在，但当前正式题名是 [“Dynamic Speculation Lookahead Accelerates Speculative Decoding of Large Language Models”](https://arxiv.org/abs/2405.04304)，不是稿件中的 “Accelerating Speculative Decoding using Dynamic Speculation Length”。后一个题名来自 Hugging Face 文章末尾的旧 BibTeX，不能覆盖 arXiv 当前元数据。 |
| 核查方式 | arXiv 元数据与[全文 HTML](https://arxiv.org/html/2405.04304v5)，以及 Hugging Face 官方文章 [“Faster Assisted Generation with Dynamic Speculation”](https://huggingface.co/blog/dynamic_speculation_lookahead)。 |
| 支持的正文论断 | 第 42 行所述 `assistant_confidence_threshold` 行为由 Hugging Face 官方文章直接支持：低于阈值时提前停止 drafting，即使尚未达到 `num_assistant_tokens` 上限。 |
| 不支持或需限定 | Mamou et al. 的论文方法 DISCO 使用训练出的浅层分类器预测 draft/target agreement，不是 Hugging Face 默认实现所述的简单 assistant-confidence threshold。当前合并条目会使读者误以为论文与实现是同一方法。 |
| 严重程度 | **MAJOR。** 书目题名错误，且论文证据与实现证据被合并。 |
| 所需修订 | 将论文和官方实现文章拆成两个参考文献；纠正论文题名并加入 arXiv URL。第 42 行的 confidence-threshold 论断只引用 Hugging Face 官方文章；若保留 DISCO，则另写一句说明其 learned classifier 方法。 |

### [4] Huang, Guo, and Wang, SpecDec++

| 项目 | 核查结果 |
|---|---|
| 真实性与元数据 | **通过。** 作者、题名、arXiv:2405.19715 和 2024 首次发布信息正确；“later published at COLM 2025” 可由 [COLM 2025 官方 accepted-paper 列表](https://colmweb.org/2025/AcceptedPapers) 和 [OpenReview conference paper](https://openreview.net/pdf?id=Y131N9fUbU) 确认。 |
| 核查方式 | [arXiv 元数据](https://arxiv.org/abs/2405.19715)、[全文 HTML](https://arxiv.org/html/2405.19715v3)、COLM/OpenReview 正式记录。 |
| 支持的正文论断 | 第 42 行关于把 candidate-length choice 表述为 MDP/decision problem，并训练 acceptance-prediction head 的归因受全文直接支持。 |
| 不支持或需限定 | 未发现。稿件没有引用其具体性能数字或把其保证迁移到本项目。 |
| 严重程度 | 无实质问题。 |
| 所需修订 | 非强制：既然已写“published at COLM 2025”，建议改成完整 COLM 2025 会议条目并使用官方 OpenReview URL，而不是保留“arXiv + later published”的混合格式。 |

### [5] Hou et al., BanditSpec, ICML 2025

| 项目 | 核查结果 |
|---|---|
| 真实性与元数据 | **通过。** 题名、作者首位、ICML 2025、PMLR 267 和 URL 与 [PMLR 官方记录](https://proceedings.mlr.press/v267/hou25h.html) 一致。 |
| 核查方式 | PMLR 元数据及官方全文 PDF，重点核查 Section 6.2。 |
| 支持的正文论断 | 第 42 行关于在线 bandit 选择 speculative configuration 受支持。Section 6.2 明确令 speculation length `gamma` 取 `{0,...,4}`，并说明 `gamma=0` 对应 canonical decoding，因此“includes ordinary decoding in the action space”准确。 |
| 不支持或需限定 | BanditSpec 的决策发生于其在线生成/服务设置；这不证明本稿的 request-level GLOBAL/BUCKET 与 BanditSpec 等价。稿件第 44 行已明确不复现其方法。 |
| 严重程度 | 无问题。 |
| 所需修订 | 无。 |

### [6] Nightjar

| 项目 | 核查结果 |
|---|---|
| 真实性与元数据 | **论文真实，但作者表错误。** 正确作者为 **Rui Li, Zhaoning Zhang, Libo Zhang, Huaimin Wang, Xiang Fu, Zhiquan Lai**，见 [arXiv v5](https://arxiv.org/abs/2512.22420v5) 和 [Elsevier 正式期刊记录](https://www.sciencedirect.com/science/article/pii/S1383762126002079)。稿件的 “H. Li, Z. Zhang, Z. Zhang, Y. Wang, H. Fu, X. Lai” 与任何版本均不符。 |
| 核查方式 | arXiv v1-v5 版本元数据、[v5 全文 HTML](https://arxiv.org/html/2512.22420v5)、Journal of Systems Architecture 正式页面。 |
| 支持的正文论断 | 第 42 行关于动态关闭 speculation、把 `gamma=0` 作为 vanilla decoding、以及显式计入从 0 恢复到正 speculation length 时的 KV-cache reconstruction/switching cost，均受全文 Sections 4-5 直接支持。 |
| 不支持或需限定 | 方法归因本身没有夸大，但它面向动态连续批处理服务，不等价于本稿 batch=1、request-level selector。稿件第 44 行已作边界说明。 |
| 严重程度 | **MAJOR。** 作者错误属于正式引用完整性问题。 |
| 所需修订 | 使用正式期刊版本：R. Li, Z. Zhang, L. Zhang, H. Wang, X. Fu, and Z. Lai, “Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving,” *Journal of Systems Architecture*, article 103889, 2026, DOI [10.1016/j.sysarc.2026.103889](https://doi.org/10.1016/j.sysarc.2026.103889)。如果坚持引用 arXiv，应保留正确作者，并把首次发布年份 2025 与 v5 修订日期 2026 表达清楚。 |

### [7] Zhang et al., Learning to Draft, ICLR 2026

| 项目 | 核查结果 |
|---|---|
| 真实性与元数据 | **通过。** 题名、首位作者、年份和 ICLR 2026 venue 可由 [ICLR 官方 proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/34345e243156da67605d4b63d71c8d98-Abstract-Conference.html) 确认；arXiv:2603.01639 URL 也正确。 |
| 核查方式 | ICLR 官方记录、[arXiv 元数据](https://arxiv.org/abs/2603.01639) 和[全文 HTML](https://arxiv.org/html/2603.01639v1)。 |
| 支持的正文论断 | 第 42 行关于直接优化每个 draft-and-verify cycle 的 throughput，以及用两个 co-adaptive policies 协同 draft 与 verification，受摘要和方法正文直接支持。 |
| 不支持或需限定 | 稿件没有把 LTD 的 RL 训练、树策略或性能数字移植为本项目的能力。 |
| 严重程度 | 无问题。 |
| 所需修订 | 非强制：venue 已写明时，建议 URL 改为 ICLR 官方 proceedings 或 OpenReview，而不是仅链接 arXiv。 |

### [8] Chen et al., Sequoia

| 项目 | 核查结果 |
|---|---|
| 真实性与元数据 | **通过。** arXiv 官方元数据的作者、题名 “Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding”、编号 2402.12374 和 2024 首次发布信息与稿件一致。 |
| 核查方式 | [arXiv 元数据](https://arxiv.org/abs/2402.12374) 与[全文 HTML](https://arxiv.org/html/2402.12374v3)，重点核查 tree construction 和 hardware-aware optimizer。 |
| 支持的正文论断 | 第 42 行关于 hardware-aware speculative tree-shape optimization 受全文直接支持：论文使用 dynamic programming 求 tree structure，并以硬件相关验证耗时选择 tree size/depth。 |
| 不支持或需限定 | 未发现。稿件未引用其性能数字。 |
| 严重程度 | 无问题。 |
| 所需修订 | 无。 |

### [9] PyTorch Numerical Accuracy

| 项目 | 核查结果 |
|---|---|
| 真实性与元数据 | **通过。** [PyTorch 官方 Numerical Accuracy 文档](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html) 真实存在，访问日期 2026-11-30 与本次稿件日期一致。当前 stable 入口会重定向至版本化文档。 |
| 核查方式 | PyTorch 官方文档中 “Numerical accuracy” 和 “Batched computations or slice computations” 段落。 |
| 支持的正文论断 | 第 24、48 行的两个核心论断均是文档直接表述：数学等价的浮点计算不保证 bitwise identical；batched computation 或 slice 与逐项计算可能不同。 |
| 不支持或需限定 | PyTorch 文档是一般性数值说明，不能单独证明本项目某次 mismatch 的唯一根因。稿件使用 “supports a bounded interpretation” 且不声称唯一 kernel，边界正确。 |
| 严重程度 | **MINOR。** stable URL 会随版本漂移，不影响当前真实性，但降低未来可复查性。 |
| 所需修订 | 建议在条目中补充本次核查对应的 PyTorch 文档版本（当前为 2.15 文档）或使用版本化 URL，并保留访问日期。 |

## 4. 正文跨文献归因核查

### 4.1 受来源充分支持的论断

| 稿件位置 | 论断 | 判断 | 主要支持来源 |
|---|---|---|---|
| 第 20、36 行 | speculative decoding 通过 draft-and-verify 在算法层面保持目标分布 | 支持；稿件正确区分算法分布保证与具体浮点执行逐位一致 | [1], [2] |
| 第 22 行前半 | 已有工作会调整 candidate length、使用 confidence/acceptance 信号、在线选配置、按硬件优化 tree | 支持 | [3] official HF article、[4]、[5]、[7]、[8] |
| 第 24、48 行 | 浮点结合顺序、batched/sliced execution 可导致非 bitwise-identical 结果 | 支持 | [9] |
| 第 42 行 SpecDec++ | MDP/decision problem + acceptance-prediction head | 支持 | [4] 全文 |
| 第 42 行 BanditSpec | online bandit + canonical decoding action | 支持 | [5] Section 6.2 |
| 第 42 行 Nightjar | 可关闭 speculation，并显式考虑重启/重建成本 | 支持 | [6] Sections 4-5 |
| 第 42 行 Learning to Draft | cycle-throughput direct objective + co-adaptive policies | 支持 | [7] 全文 |
| 第 42 行 Sequoia | hardware-aware tree optimization | 支持 | [8] 全文 |

### 4.2 不受当前引用直接支持的论断

#### Finding A: 输入长度分桶的既有性没有直接来源

- **位置：** 第 22 行：`... or looks up a length bucket is not by itself a new algorithmic contribution.`
- **核查结果：** [3]-[8] 支持动态长度、置信度停止、在线配置选择、关闭 speculation、batch-size context 和 hardware-aware tree optimization；但没有一篇直接展示本稿的 **input-length bucket request-level lookup**。Nightjar 的 context 是实时 batch size，不是 input length；BanditSpec 的 `gamma=0...4` 是 speculation length action，不是输入长度分桶。
- **严重程度：** **MAJOR。** 这是 novelty boundary 的历史性断言，必须有直接先例或改写为作者自己的贡献边界。
- **所需修订：** 二选一：
  1. 删除 “looks up a length bucket” 作为已有工作的事实断言，改成 “we treat this simple lookup policy as an engineering heuristic and do not claim algorithmic novelty”；或
  2. 增加直接使用输入/前缀长度分桶或等价 context lookup 的一手来源，并明确它与本稿 BUCKET 的相同点和不同点。

#### Finding B: “higher-precision attention” 引错来源

- **位置：** 第 198 行：`... higher-precision attention are prior ideas [1, 3-8].`
- **核查结果：** [1] 和 [3]-[8] 是 speculative-decoding 方法论文，均未为“higher-precision attention 是既有思想”提供直接证据。[9] 解释浮点误差，但也不是 higher-precision attention 的先例来源。
- **严重程度：** **MAJOR。** 这是 Contribution and Authorship Boundary 中的直接外部归因，当前 citation set 不支持。
- **所需修订：** 最稳妥的改法是拆开：`Speculative decoding, confidence-based dynamic drafting, cost-aware configuration, and fallback to AR are prior ideas [1, 3-8]. Our use of FP32 attention is an implementation choice and is not claimed as novel.` 若要保留“prior idea”，必须增加真正讨论 higher-precision attention/softmax 的一手实现或论文来源。

### 4.3 摘要阅读与全文证据检查

未发现稿件把仅从摘要得到的内容写成“已检查全文证明、实现或复现实验”的情况：

- [2] 的 independence 和 modified rejection sampling 在全文中可直接确认。
- [4] 的 MDP 和 prediction head、[7] 的 co-adaptive throughput objective、[8] 的 hardware-aware tree optimizer 都在各自摘要中已明确出现，并且本次核查又用全文确认。
- [5] 的 canonical decoding action 和 [6] 的 switch cost 属于摘要不足以覆盖的细节；本次已分别用全文 Section 6.2 和 Sections 4-5 核实。
- 稿件第 44 行明确说没有复现这些工作的 training、scheduler、tree construction 或理论保证，因此没有把文献阅读夸大为代码复现或继承保证。

唯一需要处理的证据来源错配是 [3]：confidence-threshold 论断来自 Hugging Face 官方文章，而 Mamou et al. 论文采用 learned classifier。拆分引用后即可消除歧义。

## 5. 最小修订清单

1. 拆分 [3] 为 Mamou et al. 论文和 Hugging Face 官方实现文章；纠正论文题名和 URL；第 42 行 confidence-threshold 只引官方文章。
2. 把 [6] 作者改为 Rui Li, Zhaoning Zhang, Libo Zhang, Huaimin Wang, Xiang Fu, Zhiquan Lai；优先更新为 2026 Journal of Systems Architecture 正式版本和 DOI。
3. 改写第 22 行 input-length bucket 的 novelty 句，或补充真正直接的先例来源。
4. 改写第 198 行，不能用 [1, 3-8] 支持 higher-precision attention。
5. 建议把 [4]、[7] 更新为正式 venue URL，并把 [9] 固定到版本化 PyTorch 文档；这些是可复查性改进，不改变主要结论。

完成前四项并再次检查正文引用编号后，本稿的引用与归因部分可进入“通过”状态；当前状态仍为 **需要修改**。

## 6. 修订后复审记录（2026-11-30）

### 6.1 复审范围

本次只复查原报告列出的五项修订要求及其引用编号连锁影响。重新读取了最新 `docs/manuscript/specdecode-full-paper-en.md`，并再次对照 Hugging Face 官方文章、Elsevier Nightjar 正式记录和 PyTorch 2.8 版本化文档。未修改论文或代码。

### 6.2 原问题关闭情况

| 原问题 | 最新稿件证据 | 复审判断 |
|---|---|---|
| [3] 混合 Mamou/DISCO 论文与 Hugging Face confidence-threshold 实现 | 第 42 行只把 confidence-threshold 行为归给 Hugging Face；第 214 行只保留 Hugging Face 官方工程文章，不再把 arXiv:2405.04304 或 DISCO 合并进同一条目 | **原 MAJOR 实质关闭。** 方法和来源已经一一对应；但该条目的发布日期仍有一项新的 MINOR 错误，见 6.3。 |
| [6] Nightjar 作者错误及版本混用 | 第 220 行现为 R. Li, Z. Zhang, L. Zhang, H. Wang, X. Fu, Z. Lai，并引用 *Journal of Systems Architecture*, article 103889, 2026 及 DOI `10.1016/j.sysarc.2026.103889` | **关闭。** 作者、期刊、article number、年份和 DOI 与 Elsevier 正式记录一致。 |
| 第 22 行把 input-length lookup 写成已有直接先例 | 第 22 行现写明 `We likewise treat our simple input-length lookup as an engineering heuristic, not a novel method.` | **关闭。** 当前句子是本项目主动限定贡献边界，不再声称文献已经直接提出相同的 input-length bucket lookup。 |
| 第 198 行用 [1, 3-8] 支持 higher-precision attention | 第 198 行已删除该归因，并改为 `Our use of FP32 execution is an implementation repair and is not claimed as novel.` | **关闭。** FP32 被正确表述为本项目的实现修复和非新颖性声明，不再伪托给 speculative-decoding 文献。 |
| [9] 使用会漂移的 stable PyTorch URL | 第 226 行现明确写 `PyTorch 2.8 documentation` 并使用 `https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html` | **关闭。** 版本化页面存在，且正文使用的 bitwise/batched/sliced 论断在该版本中可直接核对。 |

引用编号也保持连贯：正文 [1]-[9] 均有对应条目，[3] 改成单一 Hugging Face 来源后未出现悬空的 Mamou/DISCO 归因。

### 6.3 新发现的残余书目问题

#### [3] Hugging Face 官方文章发布日期错误

- **稿件位置：** 第 214 行写为 `17 October 2024`。
- **一手来源：** Hugging Face 官方页面 [“Faster Assisted Generation with Dynamic Speculation”](https://huggingface.co/blog/dynamic_speculation_lookahead) 标注 `Published October 8, 2024`。
- **严重程度：** **MINOR。** URL、题名、发布机构和正文方法归因均正确，仅发布日期错误。
- **所需修订：** 将 `17 October 2024` 改为 `8 October 2024`。

### 6.4 更新后的结论

**复审结论：有条件通过。**

原报告的 4 项 MAJOR 和 PyTorch URL 的 MINOR 均已实质关闭，未发现新的方法归因、作者、venue、DOI 或证据层级问题。当前仅剩 [3] 官方文章发布日期这一项 MINOR 书目错误。修正 `17 October 2024` 为 `8 October 2024` 后，引用与归因核查可更新为 **通过**，无需再次进行全文级文献审计。

### 6.5 最终关闭记录（2026-11-30）

已做最小复查：

- Markdown 第 214 行现为 `8 October 2024`，题名和 Hugging Face 官方 URL 保持正确。
- 对应 TeX 第 741-744 行同样为 `8 October 2024`，与 Markdown 一致。
- 在两份稿件中均未再检出 `17 October 2024`。

**最终结论：通过。**

原报告发现的 4 项 MAJOR、PyTorch 版本化 URL 的 MINOR，以及复审新增的 Hugging Face 发布日期 MINOR 均已关闭。当前未发现仍会阻碍引用与归因验收的问题。本结论只覆盖本报告界定的引用真实性、书目信息、正文归因和证据层级，不扩大为对实验数值或代码正确性的重新验收。
