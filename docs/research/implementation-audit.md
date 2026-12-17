# Transformers 集成与运行可行性审计

核查日期：2026-11-28。此文仅依据官方源码、配置和文档；未安装 PyTorch/Transformers，未加载模型，未运行生成或基准。源码静态可行不等于实机正确或加速。

执行优先级：本文件列举技术备选；唯一生效参数由当前今晚计划/正式实验配置决定，不能混用本文件的BF16或不同输入长度建议。资源部分保留迁移前检查背景；项目已统一迁到D盘，最新路径/空间见`evidence/environment/project-location.json`。

## 结论

建议按 **固定版本、局部 CandidateGenerator 组合适配、原生 Windows eager CUDA、单模型对、batch=1、greedy** 开始。首版不改目标模型的采样、token 验证与 cache crop 算法。可执行的范围是“接入和评估已有/代价感知策略”，不能据此声称新投机解码算法。

三项必须写入主计划的约束：

1. **k=0 在 HF assisted loop 中确实有原生入口，但不是普通 autoregressive generate 的同等性能路径。** 首版将 k=0 设为本请求内不可恢复的 fallback，另测真正的普通 AR。
2. **不要继承 AssistedCandidateGenerator 来测官方动态基线。** 当前源码用精确类型判断开启 sklearn ROC 更新；子类可能静默关闭强基线的一部分。
3. **正确计时比选择公式更容易出错。** 主结果用请求边界同步后的 wall time；CUDA events 用于诊断或已经完成的历史反馈，不能在每轮人为同步后把变慢的基线当作真实系统性能。

## 版本与留存证据

GitHub latest stable release：**v5.24.1**，发布时间 2026-11-24，非 prerelease。tag 解析到完整 commit：

`e68083bdf4035ba6d75976a3b7ce15c98a61f278`

来源：[release](https://github.com/huggingface/transformers/releases/tag/v5.24.1)、[commit](https://github.com/huggingface/transformers/commit/e68083bdf4035ba6d75976a3b7ce15c98a61f278)。

已保存到 `evidence/upstream/`：

- `commit.json`
- `candidate_generator.py`
- `generation_utils.py`
- `configuration_utils.py`
- `test_candidate_generator.py`
- `test_utils_selected.txt`：带原始行号的定向测试摘录，不声称已执行
- `pythia-manifest.json`：模型 revision、配置与 tokenizer 文件 SHA256
- 两模型的 config/tokenizer 三类小文件（没有模型权重）

固定源码入口：

- [candidate_generator.py](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/candidate_generator.py)
- [generation/utils.py](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/utils.py)
- [generation/configuration_utils.py](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/configuration_utils.py)
- [test_utils.py](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/tests/generation/test_utils.py)

## 1. 实际接口与最小集成方式

此版本并没有一个应当假定稳定的公开 `candidate_generator=...` 参数。实际工厂是 GenerationMixin 的私有方法：

```python
_get_candidate_generator(
    generation_config, input_ids, inputs_tensor, logits_processor,
    model_kwargs, assistant_model=None,
    target_tokenizer=None, assistant_tokenizer=None,
) -> CandidateGenerator
```

实际循环在 `_assisted_decoding`，关键调用顺序是：

1. `candidate_generator.get_candidates(input_ids)`
2. 根据返回序列与原序列长度之差确定实际 candidate_length
3. 目标模型一次 forward，得到 candidate_length+1 个相关预测
4. greedy 比较并截取匹配前缀，处理 max length 与 EOS
5. 目标 cache crop，提交已验证 token
6. `candidate_generator.update_candidate_strategy(input_ids, new_logits, n_matches)`

### 建议实现

项目本地 `src/specdecode_lab/hf_adapter.py` 定义 context manager，在进入时只替换目标模型实例的工厂方法，退出时在 finally 中恢复。它调用保存的原工厂得到一个**精确类型的原生 AssistedCandidateGenerator 实例**，再将此实例放进组合 wrapper。不全局 monkeypatch、不复制整段生成循环、不修改 site-packages。

wrapper 只控制：

- 决策前设置内部 `num_assistant_tokens`
- 调用原始 `get_candidates`
- 记录 requested_k 与实际 candidate_length
- 在 update 时向策略反馈实际 committed token 数和观测成本
- 调用原始 update，或在自有策略实验中明确禁用其 threshold/heuristic 更新
- 在同一请求内保持 fallback 状态；请求结束销毁 wrapper 与状态

wrapper 必须保留 `requires_model_outputs=False` 等接口属性；禁止传入不同 tokenizer、MTP、DFlash、early exit、encoder-decoder 等未支持模式，遇到不支持模式直接报清晰错误。不猜测它们能够共用逻辑。

### k 与 accepted 的含义

get_candidates 前的 requested_k 不等于实际草稿长度。置信度早停、剩余输出预算和 EOS 都可能让后者较小。

update 收到的 `n_matches` 已经经过 EOS/长度截断后重算为 `valid_tokens.shape[1]-1`。它适合表示“本轮提交 token 数减一”，但在终止轮不能不加区别地当成完整草稿接受标签。日志字段至少分别保存：

- requested_k
- drafted_tokens
- committed_tokens
- reported_n_matches
- terminal_by_eos / terminal_by_length
- request_id、round_id、context_length
- 是否属于 prefill / 是否处于 absorbing fallback

代价 reward 使用实际 committed_tokens；概率/接受率建模应将终止轮标为截尾或单独排除，并报告处理规则。

## 2. k=0 与缓存正确性

`AssistedCandidateGenerator.get_candidates` 会计算 max_new_tokens；若结果为 0，直接返回 `input_ids, None`。目标循环此时 candidate_length=0，仍执行一个目标预测并提交一个 token。因此“无草稿的 target-only round”有静态代码支持。

不过，它仍经过 assisted loop 的 bookkeeping。需要区分：

- **AR baseline：** 不传 assistant_model，走原生普通 generate；
- **zero-draft assisted：** 传 assistant_model、k=0，走 assisted loop；
- **fallback controller：** 先投机，再切入 zero-draft assisted。

不能把第二项直接标成与第一项完全相同的实现或零开销。

### 为什么首版禁止 k=0 后恢复草稿

原助手 cache 在下一次 get_candidates 时，按当前 input_ids 长度裁剪。若在拒绝草稿之后连续做多个 k=0 round，旧草稿 cache 可能仍包含已拒绝后缀；单纯依赖“长度够不够”不能证明其内容仍是当前目标前缀。此风险来自源码状态路径分析，**尚未用运行反例证实为上游 bug**。

两周版安全收敛为：一旦选择 0，本请求剩余部分均为 0；下一请求重新创建 generator。这样不再复用潜在旧助手状态。四周若要允许重入，应明确保存最后一个已验证草稿缓存边界并裁剪，或重新构建助手 cache 与 mask；“把 cache 设成 None”本身还不足够，因为原 attention_mask / position_ids 等状态也需要恢复。

## 3. 强基线必须保持的设置

固定版本默认值是 `num_assistant_tokens=20`、schedule=`constant`、confidence threshold=0.4。配置类字段初始化可能为 None，实际使用时会填默认；记录最终有效配置。

建议基线：

| 实验项 | schedule | threshold | 备注 |
|---|---|---|---|
| 原生 AR | 不传 assistant | 不适用 | 真正普通解码 |
| 固定 k=1/2/4/8 | constant | 0.0 | 排除置信阈值早停；末轮截短除外 |
| 原生 heuristic | heuristic_transient | 0.0 | 每请求相同初始 k；避免跨请求持久状态 |
| 原生动态 | constant | 0.4 初始值 | 保留原生 exact class、sklearn、默认上限 20 |
| matched-cap 动态（附加消融） | constant | 0.4 | 上限 8，仅作受控消融，不替代默认上限 20 的强基线 |
| 自有策略 | constant | 0.0 | 禁用库内另一个策略，明确自己的 k 与 absorbing 0 |

当前源码在 `type(self) is AssistedCandidateGenerator` 且 sklearn 可用、threshold 非零时，收集概率和匹配标签，使用 ROC 的 `fpr + 3 * fnr` 调整阈值。精确类型检查意味着普通 subclass 会关闭此分支。组合 wrapper 内保留原始对象可以避免这个问题。

每个请求从同一深拷贝配置开始；每个方法使用独立策略状态，不能先运行 A 再把其学习状态给 B。自有策略如允许跨请求学习，必须另设在线实验，给对照相同 warm-up 和顺序，不能和逐请求 reset 结果混合。

原生 `heuristic` 的最终状态持久化还检查外部 generator 是否是 AssistedCandidateGenerator；wrapper 会改变这一行为。因此首版对照使用 `heuristic_transient` 并明确每请求 reset。动态基线还要检查原生更新确实发生，不能只看到配置上写了 0.4 就认为测试覆盖了在线调阈值。

`assistant_ensemble_weight=None` 必须固定。该值非 None 会混合目标与助手分布，不能作为标准 lossless greedy 对照。

## 4. 计时：哪些可包装，哪些需要内部改动

PyTorch CUDA 默认异步执行；CPU 函数返回不代表 GPU 工作完成。[官方 CUDA 语义](https://docs.pytorch.org/docs/2.14/notes/cuda.html)、[CUDA Event](https://docs.pytorch.org/docs/2.14/generated/torch.cuda.Event.html)。

### 无需复制循环即可获得

- **draft 范围：** wrapper 的 get_candidates 前后记录 CUDA events 与 host timestamps。
- **target forward 范围：** 在目标模型顶层 forward pre/post hooks 中记录 events；只匹配目标模型，不能对子模块逐个重复统计。
- **策略 CPU 计算：** 在 choose/observe 调用外用 perf_counter 计时；不把设备同步算成算法算术时间。
- **每请求端到端：** CUDA synchronize → perf_counter → generate → CUDA synchronize → perf_counter；排除权重加载与 tokenization，并明确预填充是否计入。
- **实际输出 token 数：** 用 token tensor 长度差计算，EOS 计数规则固定。

CUDA event 记录本身通常不要求同步；读取 elapsed_time 必须等事件完成。事件可延迟到请求结束后统一读，用于离线 profiling。若在线控制器需要历史反馈，使用已完成事件；query 未完成就继续用旧估计，并记录反馈滞后。禁止为每轮决策无条件 synchronize 再声称开销很小。

### 不能从 wrapper 精确分离的量

get_candidates 返回到 update 回调之间包含目标输入准备、target forward、logits 处理、匹配、EOS、cache crop 等，不能全部命名为“纯 verify kernel 时间”。target 顶层 hooks 能隔离 forward，却不能给出每一段额外 CPU/GPU bookkeeping。若研究确需这些细分，才考虑一个小的、可展示 diff 的 instrumentation patch；不在首版强制引入。

源码已有 GPU 到 CPU 的潜在同步点：`p.tolist()`、使用 GPU 的 n_matches 进行 Python slice、EOS position 的 `.item()`、停止条件等。我们不应擅自删除这些让某一策略占优势。若把同步优化作为新贡献，应另开消融，避免与控制策略收益混在一起。

CUDA kernel/event 时间与 host wall time可能重叠，不直接求和构成端到端时间。控制器应选定一种一致的时间目标；最终性能结论以真实 wall latency 和 tokens/s 为准，profiling 是解释证据。

## 5. Pythia 模型对：已核对到什么程度

固定模型 revision：

| 模型 | revision | 配置 |
|---|---|---|
| EleutherAI/pythia-1.4b | fedc38a16eea3bd36a96b906d78d11d2ce18ed79 | GPTNeoX，24层，hidden2048，16heads |
| EleutherAI/pythia-160m | 50f5173d932e8e61f858120bcb800b97af589f46 | GPTNeoX，12层，hidden768，12heads |

两者 config 都是 vocab_size=50304，max_position_embeddings=2048，BOS=EOS=0，记录 torch_dtype=float16。

对两个固定 revision 实际下载并比较了 tokenizer.json、tokenizer_config.json、special_tokens_map.json。三者逐文件 SHA256 全部相同；tokenizer.json 的 SHA256：

`c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624`

这比仅比较词表大小更强。tokenizer model vocab 实际条目为 50254，模型输出层含额外 padded vocab；测试应比较 token IDs，不以解码字符串相同替代。运行时仍应检查实际 AutoTokenizer 的 get_vocab、special IDs 及编码结果，因为库版本也参与解释。

来源：[1.4B config](https://huggingface.co/EleutherAI/pythia-1.4b/blob/fedc38a16eea3bd36a96b906d78d11d2ce18ed79/config.json)、[160M config](https://huggingface.co/EleutherAI/pythia-160m/blob/50f5173d932e8e61f858120bcb800b97af589f46/config.json)。模型 checkpoint 的运行正确性尚未验证。

首版可用 BF16，先检查 torch.cuda.is_bf16_supported；FP16是替代路线而非已保证更优。与 AR 比较时固定同一 dtype 和 attention backend。BF16/FP16 会因为计算形状不同产生浮点误差，接近并列的 argmax 可能变动；seed 不足以解决。先用 tiny GPTNeoX FP32 CPU 检查语义，再在真实 BF16/FP16 CUDA 比较 token IDs、首次分歧位置和目标 top-2 logit margin。不能把差异一概忽略，或用宽松 logits tolerance 宣称 greedy 序列等价。

首日文本规模先用 input≤256、new_tokens≤64；总长度必须≤2048。通过后再扩大到 input256/1024等预注册档位。Pythia 是研究用 base 模型，不应将其对话回答质量当本项目的主要结果。

## 6. 环境与存储检查

主代理已保存实机快照：Win11、Python3.12、GPU总8188MiB、当前空闲5895MiB、RAM15.69GiB、driver572.16、项目盘空闲12.08GiB、该Python无torch/transformers等。当前占用会变化；不能用总8GB代替可用空间。

建议优先原生 Windows 的 PyTorch CUDA wheel。PyTorch 官方发布 Windows 轮子；Transformers v5.24.1 setup要求 torch>=2.6。当前官方 previous-versions 页列出了2.14.1的 cu126 Windows 安装方案。[PyTorch安装](https://pytorch.org/get-started/previous-versions/)、[固定HF setup](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/setup.py)。

当前驱动优先考虑 CUDA12.6 wheel；CUDA13.x要求更高驱动系列，不能直接装最新默认CUDA13轮子后把失败归为显卡不支持。[NVIDIA兼容表](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)。版本组合最终必须经 CUDA smoke 验证。

第一版不需要 Triton、FlashAttention 或自编 CUDA extension；不需要先装 WSL。WSL仅作为具体兼容问题的后备，不能在磁盘紧张时当作无代价前置。

**迁移前存储门未通过；后续整体迁到D盘已解除空间量不足。** 母计划的至少20GiB可用空间是项目工程预算，不是框架官方最低要求。仍需为权重下载、缓存、虚拟环境、CUDA wheels、安装临时空间、日志核算具体预算。没有删除个人文件。当前只保存源码、tokenizer和论文等证据，尚未下载权重或依赖。

用户要求产出都在项目目录：HF_HOME、PIP_CACHE_DIR、临时实验目录均应指向本项目相应子目录；不要让默认用户缓存悄悄占另一目录。OneDrive 同步和 Windows WDDM 调度也可能增加波动，计时期间记录同步/后台活动，不能宣称跨机器通用性能。

## 7. 最小正确性与可行性门

已有上游测试涵盖“assisted与greedy一致”、最大生成长度、heuristic schedule、sklearn动态更新等；它们是测试设计参考，不是本项目已经通过的证据。

必须新增或运行的行为级检查：

1. tiny GPTNeoX，固定seed，target=assistant时全接受；随机assistant造成拒绝；与普通greedy token IDs一致。
2. 固定草稿k=1/2/4/8，包含首轮拒绝、部分接受、全接受；检查目标前缀与cache长度。
3. 请求剩余token预算为1、EOS在已接受前缀中、EOS在首个位置；不重复、不漏写、不越过停止位置。
4. 首轮k=0、正常轮后切0、连续0；无额外助手forward，目标输出与原生AR一致。禁止0后再非零。
5. 原生动态基线必须保留精确原类，sklearn存在，构造正负匹配样本后能观察阈值变化。
6. 每次请求/方法配置reset；上下文管理器异常退出仍恢复目标工厂；无状态污染。
7. 同一native fixed策略有无适配wrapper，输出一致；测量instrumentation开销，避免把大量日志开销误归策略。
8. 实机小模型对在当前空闲显存内完成短生成，日志包含峰值allocated/reserved及进程/RAM；这一步现在未执行。
9. 至少一个开发用工作负载存在加速空间或明显可避免退化；最终测试prompt不参与选择。
10. 若只比固定k好，却输给原生动态或文献策略，结论明确写“未超过强基线”，不更换测试集追求漂亮数字。

该技术路线可作为受控工程实验计划；不能在环境、存储和正确性门尚未通过时标成已验证可行。

