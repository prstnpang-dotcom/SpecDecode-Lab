# v3.1 / v3.2 计时与结果解释核查

日期：2026-11-28。B 角色：证据研究者；这是静态代码/解释检查，不是 C 的设计、实现或结果审核。没有运行 GPU、没有读取 pilot 生成结果、没有修改实现。本轮只新增核对与当前 torch 2.8 对应的官方 CUDA semantics 页面，其余原始论文阅读层级沿用 `evidence-and-overlap.md`，不声称重新阅读全文或复现论文。

## 检查快照

| 已读材料 | SHA256 |
|---|---|
| scripts/analyze_pilot.py | `819fc5ed31f6f15ea248668fcc18e228faa864fcb8466c46c2d40ac3c25bdf5a` |
| src/specdecode_lab/runner.py | `658d7d258632f3c437ce6dd6cfb8c1850349a4fb485caa7857f83ba8cc1b54b0` |
| src/specdecode_lab/policy.py | `b3b9a9cfe908d7ab07863c3107f1a7229132bd00af71409c6d559493fa840d8b` |
| src/specdecode_lab/__main__.py | `5fa3384d2fa770e05364470d74cb1a3dd7e52398cdc6387a6899eb0d35670dc7` |
| docs/plans/2026-11-28-protocol-v3.1-execution.md | `439c5a4fe7975a9a62b3d8a3c9dbe1b712d68b28391d50b4e93257e394eb068b` |
| docs/plans/2026-11-28-protocol-v3.2-runtime.md | `655a4b5db8e2cd72a4b4c60b9ee8ecbb6cd5ae15869a87f97c7a78e20e5ac52f` |
| data/manifest.json | `ec51cac37d983b0e2af9bbb65b4368d3e092248db965b60bbf6af28a60ebe7fd` |

行号以下述快照为准；后续修订必须另行复核，不继承本检查。协议的正式通过状态由 C 文件决定，本检查不改变状态。

## 1. 同步计时与短请求口径

`runner.py:86–94` 在 CUDA 同步后开始 wall clock，随后执行 `choose`、草稿配置和原生 generate，最后 CUDA 同步后结束。这个结构计入选择器 CPU 开销与预填充/解码，是合理的 warm generation plus selection 指标。官方明确 GPU 默认异步执行，正确耗时测量需要同步或适当的 CUDA events。[PyTorch 2.8 CUDA semantics](https://docs.pytorch.org/docs/2.8/notes/cuda.html#asynchronous-execution)（本轮读相关段，访问 2026-11-28）。

但此指标不是完整服务端到端延迟：输入 tokenization、输入张量构造和 H2D 搬运、两个 generation config 深拷贝/reset、before/after telemetry、最终 `tolist()` 物化及 JSON 序列化均在计时外。加载单列正确；稿件应明确这些排除项。不能把 tokens/s 写成“客户端流式吞吐”“TTFT”“每 token decode-only 速度”或并发服务吞吐。分母含预填充，分子是实际新生成 token 数。

短请求下任何 setup/profiling 成本可能占较大比例；现在排除的公共项目不自动影响方法排序，却会降低实际端到端加速比例。所有策略保持相同输入与驻留状态，才支持该受控口径的比较。温度/功率日志是协变量描述，不足以证明已排除后台工作或热漂移。不得凭两次重复宣称系统稳定。

当前记录的 `assistant_config_after` 是外部 assistant model config，而原生动态阈值会在请求内部的候选生成器副本更新；这个字段本身不是“发生 ROC 更新”的直接证据。实际动态诊断应引用独立的原调用链验证；不要在论文中把外部阈值未变解释为动态策略没有工作。此前固定源码 `candidate_generator.py:115–119,251–283` 已提供这一边界。

## 2. 成本、收益和回本

`__main__.py:63–86` 从校准块前到行日志写出之后测 acquisition，包含调度/telemetry/logging；`policy.py` 对 GLOBAL/BUCKET 分别测 fit；`analyze_pilot.py:35–43` 对两个假想部署各收同一 acquisition 加对应 fit，没有把两份 acquisition 相加。BUCKET 对 GLOBAL 只比较额外 fit，符合共享校准设计。

`C/Δ` 是摊销恒等式在假定未来请求分布/设备状态保持时的推导，不是文献提供的本项目速度保证。C 是实测成本，Δ 是八个来源中位数的等权配对均值。非正 Δ 不给正回本数；正 Δ 仍标 uncertain、无有限上界保证，符合 pilot 限制。其“主成本”排除公共加载/warmup，“inclusive”加入校准 warmup/serialization，是两种有标签的口径，不应挑较小者冒充实际全生命周期成本。

细节限制：按方法计的 fit 是一次极短 CPU 测量；其 BUCKET-GLOBAL 差可能被计时噪声主导，不能解释为可靠算法复杂度差。当前 primary/inclusive 用分策略 fit，而另有整个 `calibrate()` 总耗时；共同的 fingerprint/组装等开销应在报告解释，最好同时展示已记录的 total fit，以免把微小差值写成确定回本优势。当前 50/50 长度构成是人工观察混合；真实工作负载比例未知，回本数不能外推。

前述已有工作支持“真实成本与短请求开销需要测量”“离线查表不是新机制”，但没有证明 GLOBAL/BUCKET 会加速，也没有证明四个校准来源足够稳定。Leviathan 的简化成本分析、BanditSpec 的在线策略和 Cohere serving lookup 都不同于本次完整请求设置；不能直接套用其数字、定理或评价优越性。

## 3. 配对与噪声：现在能解释什么

`policy.py` 检查同来源 AR/k4 每次重复 token 一致、两个重复 token 一致，按每个重复和 pooled 成本选择；每来源重复差的符号变化触发 rank_reversal。这让 v3.1 的规则明确可执行。5% 与两重复符号检查只是保守工程规则，既没有校准覆盖保证，也不代表显著性检验。

`analyze_pilot.py:28–34` 先按 source/method 对两个技术重复取中位数，再等权来源汇总，避免把 16 次计时叫 16 个文本样本。两个数的中位数等于其算术平均，并不具备多重复中位数的抗异常能力。relative range 只描述这两次差距，不能估计稳定尾部或跨时段方差。汇总吞吐使用总 tokens/总秒，与 mean(tokens/s) 区分正确；它与等权来源延迟是不同 estimand，报告时不要互换。

“8 distinct synthetic sources”可以成立；“8 independent sources”（当前 analyzer:29）会暗示未证明的随机独立抽样。不同 ID、文本不重叠及校准/观察分离不证明 iid，更不能推导内容域代表性。所有样本为 AI-authored 合成输入，先承担流程验证职责。

## 4. 已直接发送 A/C 的可修复问题

| 位置/问题 | 影响 | 建议修复与证据 |
|---|---|---|
| analyzer:27 只检查 row data_hash == policy data_hash，没有检查当下 manifest SHA == policy data_hash | 用变更后的同 ID manifest 描述旧结果时可能未拒绝；来源标签/文字/hash 追溯不完整 | 明确核对 current manifest SHA、metadata 与 policy；保存分析脚本自身 hash。修改后跑不依赖 GPU 的错 manifest 拒绝检查 |
| analyzer:29 使用 independent sources | 把文本区分与统计独立混同 | 改 distinct synthetic sources，并写无随机抽样/外推保证 |
| analyzer:32–34 只输出绝对 repeat range 和来源中位比；v3.1 要求 source/repeat signs | 无法从汇总直接看配对优势是否在重复间翻转；BUCKET vs GLOBAL 主比较尤其不显式 | 输出各 source 每 repeat 的配对秒差/符号/反转，明确主比较 BUCKET-GLOBAL；保留全部原始行 |
| worst degradation 未显式汇总，虽可从 source ratio 重算 | 只报平均可能掩盖单来源损失 | 显式报告相对 AR 最坏退化，并列 BUCKET 相对 GLOBAL 的来源差异，标题方向明确 |

以上是 B 静态发现，不代表 C 必须沿用严重程度或结论。性能 pipeline 遇错误即停止，完整成功观察中 failed_requests 必然为零；不可把该零推广到所有尝试。总失败情况应从独立 failure/status 日志汇总，保留失败运行不因新成功 run 消失。

## 5. 只能由后续真实数据检验的假设

- 请求长度是否解释收益，是否需要 BUCKET，而不是 GLOBAL 已足够。两桶各两个校准文本，长度与内容混杂不能靠查表机制消除。
- 5% 规则及符号一致是否能在新来源/新时段保持，而非一次校准噪声。
- 现有 dynamic 相对 fixed k4/AR 的实用收益；没有开发集选出的最佳 k，不能声称战胜最强固定基线。
- 当前获益是否能抵消前处理/服务开销及校准冷启动；这需要明确工作负载和请求量，不由吞吐单点决定。
- 观测到的性能差异是否来自某个机制。只有 profile、开关消融或隔离实验支持才可归因；短请求慢不能直接归因为 Python、同步或 cache。

本轮未读取性能结果，所以不存在基于结果改阈值或挑图。若完整 4+8 pilot 成功，只能形成探索性流程与本组输入的描述；若没有完整权重/生成结果，则仅能报告工程验证和协议状态。正式样本、强固定 k、跨时段测试与推断应另行冻结审核。
