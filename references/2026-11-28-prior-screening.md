# 轻量投机解码项目选项：源代码核查与可交付范围

核查日期：2026-11-28。约束：RTX 4060 Laptop 8GB、2–4 周首个成果。本文仅做官方资料与代码审查，未安装框架、下载模型、运行 GPU 基准；任何显存和时间判断均为工程估计。

## 优先结论

最适合第一份完整成果的是 **在 Hugging Face Transformers 上实现并评估基于实测代价的投机解码预算控制器**。重点不是再次实现已有的动态草稿长度，而是把本机的 draft/verify 时间、接受概率和退化回退组合起来，回答：在什么输入、上下文长度和模型组合下，投机解码值得做，以及应当生成多少个草稿 token？

这条路线同时提供统计实验与工程实现证据。对 Columbia MS AI 的 Statistical Foundations 叙述，接受概率校准、决策代价、域外评估和不确定性，比单独展示一个 token/s 更能连接统计背景。此为申请匹配判断，不代表学校官方对某项目的认可，也不代表招生优势已被验证。

## 候选 1：Transformers assisted generation

仓库：[huggingface/transformers](https://github.com/huggingface/transformers)。官方 [dynamic speculation 文章](https://huggingface.co/blog/dynamic_speculation_lookahead) 说明动态草稿长度早已存在；当前 [candidate_generator.py](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/candidate_generator.py) 进一步已有基于概率/接受标签的在线阈值调整，用 ROC 的 `fpr + 3 * fnr` 选阈值，并且已有 heuristic 增减草稿长度。

因此不能声称“首次加入动态长度”“首次依据置信度停止”“首次学习置信阈值”。也不能把调用 `assistant_model=` 当完整个人贡献。

### 建议独立实现的范围

实现可替换的 candidate strategy 和一个可复现 benchmark：

1. 对给定模型、设备、上下文长度，测量草稿生成与 target 验证代价。
2. 利用独立校准集或仅过去的数据，估计不同草稿位置被接受的概率。
3. 在少量候选草稿长度间选择，例如 1、2、4、8，并在预计不获益时退回普通解码；fallback 本身需工程实现，不能假定某个库参数原生支持所有行为。
4. 与普通自回归、固定长度、现有 heuristic、现有动态置信阈值分别比较。记录控制器自身开销。

这是一个值得做的个人工程研究问题；本次检索并未证明此策略在学术界或其他仓库尚不存在，因此不能预先写成新算法贡献。先证明它在明确硬件与工作负载下有价值。

### 8GB 预算与模型

- 最稳妥的机制验证候选：官方文章中的 Pythia 1.4B target + 160M draft。按名义参数计算，BF16 权重约 3.12GB，另需 KV、激活、CUDA 缓冲等；这是估计，不是峰值测量。
- 更贴近近期小模型的候选：Qwen3-1.7B target + Qwen3-0.6B draft，BF16 名义权重约 4.6GB，batch=1、短上下文可作为试验起点。双方 config 的词表规模相同并不能独立证明 tokenizer 完全一致，开始时仍需核对映射、特殊 token 与模板。[1.7B config](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json)、[0.6B config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)。
- 较小的 target 本身已经很快，双模型开销可能吃掉收益。未测出加速并不自动说明实现失败；需要报告为何失效，不能承诺任何 token/s。

### 两周与四周交付

**两周版本**：固定依赖和模型 revision；完成无投机与已有投机基线；完成 timing/acceptance/VRAM 日志；实现小型实测代价控制器；验证 greedy token 一致性；在留出 prompt 上报告结果与失败条件；提供可重复运行命令、原始结果和短技术报告。

**四周版本**：加入接受概率校准与域变化实验；比较“仅代价”“仅置信度”“两者组合”；补全 fallback、边界条件和统计区间；抽取一个适合上游的独立改动或回归测试。提交 PR 与合并均是额外结果，不能提前保证。

### 验证重点

- 正确性：同一 target、精度和解码配置下，greedy 输出与非投机参考逐 token 比较，覆盖 EOS、最大输出长度、拒绝后 cache 回滚。浮点误差与近似相同 logits 可能导致极少数分歧，需记录并解释。
- 若扩展随机采样：采用小型可枚举分布和经验分布检查；同 seed 文本相同不是分布正确性的充分条件。
- 性能：端到端生成时间、decode tokens/s、首 token 时间、draft/verify/控制器耗时、峰值显存、每轮接受长度，分 prompt 域和上下文长度报告。不要只展示 acceptance rate。
- 实验：同一组 prompt 做配对比较；预热，排除模型加载时间；保持笔记本插电、功耗模式和散热条件；独立重复，报告中位数与区间。解码速率与多请求总吞吐不能混写。

### 已核实的上游入口

[Issue #48390：Vectorized (batched) logits processors for assisted decoding](https://github.com/huggingface/transformers/issues/48390)，2026-11-28 检查为 open，无 assignee；最近更新 2026-10-21。本次 API timeline 未见 cross-reference 或关联 PR 事件，但这不证明全仓不存在相关 PR。Issue 作者已表示愿意动手，不能当无人认领任务。

Issue 描述 3D logits 上的维度问题及逐位置 prefix 语义问题。可评估一个有明确参考语义的 processor 修正及回归测试，适合作为主项目之外的小贡献；完整重写全部 processors 超出首个两周版本。是否还有可接范围应在实际开始前重新核查，不能承诺 PR merge。

## 候选 2：llama.cpp 中的 DSpark 小模型扩展

首先修正一个容易误导选题的判断：**DSpark 不只对应 Nemotron 大模型**。当前 [llama.cpp speculative 文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md) 明确提供 `deepseek-ai/dspark_qwen3_4b_block7` 配 `Qwen/Qwen3-4B` 的转换与运行流程。初始支持 [PR #25173](https://github.com/ggml-org/llama.cpp/pull/25173) 已 merged。

当前已存在 DSpark、DFlash、EAGLE3、多种 n-gram 草稿及普通 draft；DSpark 文档也已有 `--spec-draft-p-min`，按置信度截断。因此“添加 DSpark 支持”“添加置信阈值”“实现 n-gram speculation”均不能直接作为新贡献。

### 真实硬件可行性

[DeepSeek 官方 checkpoint](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7/tree/main) 的 BF16 safetensors 实际文件约 **2.79GB**；[config](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7/blob/main/config.json) 为 5 层 drafter、block size 7、带 confidence head、从 36 层 target 中提取 5 处 hidden states。不能仅凭页面舍入后的参数规模把草稿当成极小模型。

[Qwen 官方 Qwen3-4B GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF) 提供 Q4_K_M，文件约 2.5GB。初始 DSpark PR 明确允许量化 target、建议保留 BF16 draft，并复用 target embedding/lm_head。因此量化 target + BF16 draft 是有源码与说明支持的候选组合，并非自行杜撰的加载方案。

二者磁盘权重合计约 5.3GB，**不能等同于运行峰值显存**。还要计算转换后的实际 GGUF、target/draft KV、提取特征、计算缓冲、CUDA 图和桌面占用。8GB 下 batch=1、1024–2048 上下文值得试验，但本次没有验证会装得下，更没有验证会加速。第一步应是实际加载与短请求显存探针，失败则回到更小的普通 draft 组合。

### 可贡献的方向与时间判断

合适的研究问题是：量化 target、不同 prompt 域与上下文长度下，DSpark 的置信分数是否仍准确预测接受概率；基于本机代价选择阈值，是否优于固定阈值。工程交付应包含可导出的逐位置 confidence/accept 标签、校准评估、实际控制策略及完整 benchmark，而不只是启动现有 server。

两周能做成的更现实范围是已有实现的正确性/性能复现和 telemetry；四周才考虑一个经过基线验证的控制策略。对初次接触 C++ 推理库的学生，其按时完成风险高于 Python/Transformers。因此推荐为第二阶段，而非为了名词更新替换首个闭环。

这可以展示对完整推理仓库的理解，但不能写成“从头复刻完整 DSpark 原论文”或“首次支持 DSpark”。本次仅核实代码、配置与 PR，没有完成原论文的全文审读或结果复现。

## 申请材料的证据边界

最终能写的是你实际实现的模块、真实测得的相对基线变化、正确性约束与复现条件。例如：在 RTX 4060 Laptop 8GB、明确 model/revision、batch=1 和上下文长度下，某项控制策略相比指定基线改善 X%，峰值显存 Y GiB，并附公开代码和原始测量。X、Y 必须待实验后填入。

如果没有显著加速，仍可写有质量的系统研究：识别适用边界、量化控制开销、证明在某类输入上回退能避免退化。但不能把这类负结果包装为已经解决行业瓶颈。
