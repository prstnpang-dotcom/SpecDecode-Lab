# Greedy assisted 逐 token 一致性：固定源码与数值边界

日期：2026-11-30；B 证据核查。未运行GPU、未改实现、未读取其余观察来源。本轮运行现象来自协调者/A交接：v3.5观察首来源O-S-P1中AR/GLOBAL/BUCKET/HF_DYNAMIC的32个token一致，FIXED_K4从零起始index11分歧，且已硬停。本文件没有独立读取该观察日志或推导任何性能结论。

## 1. 固定版本与阅读层级

HF 5.24.1，commit `e68083bdf4035ba6d75976a3b7ce15c98a61f278`。本轮实际读已固定缓存：

- `evidence/upstream/generation_utils.py`：SHA256 `813e2c5f514d86f8db0d8ae5efe9d12140fc8f679695bb9b1bfe45463c1a342b`，L1685–1700以及L4000–4205。
- `evidence/upstream/candidate_generator.py`：SHA256 `105b1b2dc605d574d585e3de3fbbb12964bc56731d4c920ccf422a1c9c361e89`，初始化、置信阈值分支、L285–340候选与cache逻辑。
- 安装版本 `generation/stopping_criteria.py:596–614`，`cache_utils.py:164–181`：只定向阅读，无执行。DynamicLayer.crop(0)明确直接返回，不是旧API中的“裁到长度0”；不能把旧版本crop语义误套过来。
- 本轮读 [Leviathan et al. ICML2023正式PDF](https://proceedings.mlr.press/v202/leviathan23a/leviathan23a.pdf) §2.1–2.3及Algorithm1相关文本；没有重读全部证明/附录。
- 本轮读 [PyTorch2.8 Numerical accuracy](https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html) 的数学等价与batched/slice差异段。

有界官方issue检索未找到与本机“HF5.24.1+torch2.8+项目v3.5数值路径+本提示”完全对应的已确认报告；其他模型或版本的generation问题不作为本次根因。

## 2. Greedy assisted 理论上应保持什么

Leviathan §2.2将argmax采样表达为保留最大项后的分布；在相同目标条件分布与一致tie规则下，greedy相当于确定性选择。推断：同一个已提交prefix若target总给同一argmax，草稿无论好坏只影响接受数/工作量，不应改变最终token序列。论文的分布保持结论不包含不同浮点计算形状产生不同目标分布的保证，也不等于随机采样在相同seed下必须同一序列。

本项目冻结协议要求实际AR/assisted逐token相同，因此浮点机制即使解释得通，也不能自动豁免当前失败或继续发布lossless性能比较。

## 3. HF实际验证/提交路径

[固定 generation/utils.py](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/utils.py#L4056)：

1. L4056取得实际candidate_length；L4060起扩展mask/position，目标模型一次验证草稿以及下一位置。非prefill的`next_sequence_length=candidate_length+1`，因此与单token AR计算形状不同。
2. L4105–4111取得目标logits并转FP32，保存raw副本，然后对各候选prefix应用logits processors。这里转换FP32不会恢复前面模型层已产生的舍入误差。
3. `do_sample=False`且`assistant_ensemble_weight=None`时，L4143直接对目标验证logits取argmax。
4. L4146从草稿与目标argmax相等的位置计最长连续前缀；L4148提交的是`selected_tokens[:n_matches+1]`，即目标所选token，包括第一处纠正/额外token。
5. 随后处理输出预算/EOS，更新n_matches，拼接已验证输出、crop target cache，更新候选策略与model kwargs。

重要例外：L4135–4141若`assistant_ensemble_weight`非None且有草稿logits，会混合目标/助手概率，属于不同目标。当前必须实际记录该值为None，不能只凭调用时未手填就认为不存在。

### constant k4、confidence=0改变什么

`generation_utils.py:1692–1698`仅在is_assistant且threshold>0时加入ConfidenceCriteria；threshold0关闭这个草稿置信早停。`candidate_generator.py`的ROC收集/更新也要求非零threshold。constant/4/0改变草稿长度与目标验证的批块形状，不跳过目标argmax验证，不是“允许错误token”的开关。EOS和剩余长度仍可使实际k小于4。

因此，HF_DYNAMIC一致而FIXED_K4分歧既不能证明HF策略有bug，也不能证明confidence0改变了理论输出。较短草稿可能恰好避开某种计算形状或cache路径；是否如此需要实际trace，不能只猜。

## 4. 浮点舍入是否可能翻转argmax

PyTorch2.8官方明确：数学等价的运算不保证逐bit一致；批处理矩阵运算或tensor切片与整体计算的相应切片可能有数值差异。注意这里不要求请求batch>1；不同q_len、矩阵维度、验证块大小和执行路径同样可能调用不同计算形状。

v3.5仅将attention score/softmax升精度；模型linear、projection、MLP、KV以及概率转回FP16等仍可能存在舍入。即使全部FP32也没有一般逐bit等价保证。若竞争token接近，较小数值差足以换argmax；固定随机seed或deterministic algorithms通常只解决相同计算的可重复性，不保证不同形状得到同一结果。

这只是允许的机制，不是本次已证明的原因。必须在**首分歧的同一prefix**比较两条目标计算。分歧之后prefix不同，后续logits差异不能当首因证据。

辅助判读（数学推导）：设某条processed-logit向量top1与第二名差为m，两向量最大逐项差为ε。若m>2ε，另一向量不可能仅由这次有界扰动换top1；若m≤2ε，只表示翻转可能，不能独自证明误差来源。并列top1还需核对tie-breaking。

## 5. 已给A/C的最小定位链

只针对已暴露的O-S-P1首分歧，不运行/观察更多holdout来源：

- 保存AR和k4首次分歧前完全相同的prefix、input IDs/hash、候选token、实际draft长度、target本轮提交范围、n_matches；确认index11是某轮匹配草稿、纠正token还是bonus。
- 同步保存目标raw logits和processed logits的top2、margin、两个争议token各自logit、向量最大绝对差；记录实际processor清单、do_sample、ensemble weight、EOS/forced/suppression配置。
- 保存target forward的q_len/kv_len、cache长度与有效prefix、position IDs、mask与cache crop前后信息。尤其检查pre-fill与decode切换、拒绝后的crop、非方阵causal偏移；mask值合法不等于mask位置正确。
- 若verifier本身argmax已与AR不同，定位相同prefix的数值路径/cache几何；若verifier argmax与AR一致而实际提交不同，优先查token切片、匹配数、EOS/预算与提交路径。两者不可混同。
- 保留真实失败，不通过调confidence、换k、换输入或事后容差让观察集“通过”。后续修复/改研究目标需要新协议和C审查；暴露后的来源只能作为调试证据，不能再次冒充未接触测试样本。

## 当前可作与不可作的表述

可作：项目在观测到实际token分歧时停止，正在核查验证路径与有限精度一致性；这是工程正确性边界的记录。

不可作：已经证明是浮点近tie、已经证明HF验证算法错误、已经保持lossless加速、用“文本意思相近”替代exact、借论文正确性保证覆盖本地数值实现。B本轮未运行诊断，因此不宣告修复或审核通过。
