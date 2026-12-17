# GPTNeoX 首 token 为 EOS：固定版本数值与兼容性核查

日期：2026-11-29。B：静态源码及官方 issue/PR 核查；没有 import 模型、运行 GPU、修改实现或重新下载权重。触发信息来自 A：冻结 Pythia 的 smoke 提示在 AR/k4/HF 动态均得到 `[0]`，A 正检查 logits 有限性/top-k。本文件不把该现象预判为数值故障。

## 固定源码

HF commit `e68083bdf4035ba6d75976a3b7ce15c98a61f278`（5.24.1）[modeling_gpt_neox.py](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/gpt_neox/modeling_gpt_neox.py) 已通过 GitHub connector 重新获取，副本 `evidence/v3-sources/modeling-gpt-neox-fixed.py`。与实际 `.venv/Lib/site-packages/transformers/models/gpt_neox/modeling_gpt_neox.py` 内容在归一化换行/末尾空白后完全相同；新存副本比安装文件多一个末尾换行。

SHA256：新存副本 `468f43b1aa4eaf621aea106a4fd2b528ebf229e531cc63b44c5dc2cafb539014`；安装文件 `9368cb5bdcbc5703193a1e7c5ac0aa22ea6d167878ad8e09c31f185e668fe6ae`。

本轮实际检查路径：RoPE L52–97、eager attention L143–166、QKV/调用 L181–223、残差层、模型 forward 与 logits head；并读安装 `modeling_utils.py:2356–2368` 的 RoPE 缓冲初始化分支及 tokenizer 的 post_processor 修复。

- eager L153 在当前 query/key dtype 计算 matmul 后乘 scaling，L156 加 attention mask，L158 才以 FP32 softmax，随后转回 query dtype。因而 FP32 softmax 不能逆转此前已经产生的 Inf/NaN。这是源码推理，不是当前运行已发生 overflow 的证据。
- RoPE `inv_freq/original_inv_freq` 是 nonpersistent buffers，权重文件 SHA 不直接验证运行时 buffer 值。不过固定库的基类初始化中确有针对 RotaryEmbedding 的初始化分支，不能仅见 nonpersistent 就推断其未初始化。
- tokenizer 当前 L148 包含 `update_post_processor()` 修复。错误的输入 EOS 是需要看实际 token IDs 排除的另一种机制，不能仅凭字符串想当然。

## 官方问题记录：相似不等于同一问题

所有下列来源于 2026-11-29 定向检索/阅读；未运行原报告复现。

| 原始来源 | 已读层级和对应版本 | 对本项目的线索 | 不适用/不能证明的部分 |
|---|---|---|---|
| [HF #51079：Qwen2 eager fp16 左 padding NaN](https://github.com/huggingface/transformers/issues/51079) | 阅读报告及相关复现说明；报告 HF5.23.0、torch2.11.0+cu128、Windows RTX3060、Qwen2.5-0.5B；评论有另一 main commit 的局部复现 | mask 加法也可能产生非finite；只有看到实际 mask/attention 中间值才可归因 | 其关键条件是左 padding 的 fully masked query 行，无 padding 对照有限；当前短无 padding Pythia 不满足已报告触发条件；不是HF5.24.1/Pythia官方确认 |
| [HF #11076：GPT-Neo FP16 overflow](https://github.com/huggingface/transformers/issues/11076) | 阅读原报告；2021、GPT-Neo1.3b、2048长度、训练/AMP/DeepSpeed | 证明同类精度风险历史存在，提示区分架构和长度 | GPT-Neo 不等于 GPTNeoX；2048训练失败不能解释当前短推理 |
| [HF PR #47988：GPTNeoX tokenizer post_processor](https://github.com/huggingface/transformers/pull/47988) | GitHub API读取 PR 正文；2026-08-15 创建/关闭；检查当前安装源码有其核心修复 | 可检查实际输入末端是否被额外加 EOS | PR问题主要是OLMo特殊TemplateProcessing；正文明确常规Pythia ByteLevel模型不受该影响；不能把“garbage generation”标题当当前根因 |
| [HF debugging 文档](https://github.com/huggingface/transformers/blob/main/docs/source/en/debugging.md) | 阅读overflow检测相关段；main动态页面，未绑定commit | 支持按模块查第一个非finite激活/权重的方法 | 其中其他架构或训练示例不提供当前固定Pythia故障结论 |

有界检索没有找到与当前完整版本/架构/短无padding设置完全匹配且已确认的上游问题；这不证明不存在问题。未将CPU FP16慢、其他架构训练NaN或第三方个人报告当本机故障证据。

## A 的诊断应区分的三种情况

1. **原始最后位置 logits 全有限，EOS 确为最大**：可能是模型在该提示下的合法停止。再检查实际 token IDs、generation config 中 forced/suppress/min_length 等处理与直接 forward 是否一致。不要为了生成更长而暗改EOS或原pilot样本。
2. **原始 logits 非finite**：先报类型/数量/首次出现模块，保留原始日志。可定位embedding输出、layernorm、QKV、RoPE、缩放前qk、mask相加、softmax、MLP/residual、lm_head。若上游首次出现已经非finite，不把最后softmax作为根因。AR/assisted同得0可能共同失败，不是正确性通过证据。
3. **原始 logits 有限但 generate scores 改变结果**：优先检查 generation config、logits processor 与 forced token 条件，不先修改模型数值路径。

改变dtype、attention backend、torch/HF版本或局部upcast只能作为单独标记的诊断/后续协议修订，不能替换冻结基线后继续沿用原审查。B 不建议在根因未定位前直接加 `nan_to_num`，它可能掩盖坏状态并改变目标分布。

本文件的有效结论是“定位路径与排除不匹配的历史报告”，没有确认本机 overflow、NaN、tokenizer bug 或性能退化。A 的实测有限性/top-k 和 C 的独立检查决定下一步。

## 2026-11-29 追加：原始 forward 已出现非有限值（替代上面的待测状态）

B 实际读取 `evidence/verification/frozen-numerics-20261129T130851662158Z/result.json`，SHA256 `99218fc794c56c5a295e8d83e1c1b04825fa925a2ff0301499c743d5b2f9f4ce`。该记录绑定代码 hash `51248ec250b1bdadbb927df2009441899eeb388f6f2162f9ac44852e122783aa`、固定模型 SHA、torch2.8.0+cu126/HF5.24.1、FP16/eager、RTX4060 Laptop。它是非pilot数值诊断，不是性能结果；B 没有执行该实验。

| 固定诊断输入 | target 有限 logits / 总 logits | draft 有限 logits / 总 logits | 能支持的判断 |
|---|---:|---:|---|
| `The capital of France is`，5 tokens | 251520 / 251520 | 0 / 251520 | target该次forward有限，最后位置top1 ID7785；draft全部非有限，列出top5均为nan |
| fibonacci代码续写，21 tokens | 0 / 1056384 | 0 / 1056384 | 两模型该次forward全部非有限，列出top5均为nan |

这已确认真实数值失败，不能继续把所有方法都得到EOS当作lossless正确性证据；A停止性能比较合理。记录没有全tensor的 nan_count/inf_count，因此严格说“全部非有限且top5为NaN”，不从top5单独推断每一项均NaN。

`first_nonfinite_modules=[]` 不是没有故障的证据：此诊断尚未定位真实失败组合首层。rotary两个buffer的长度均16且有限，符合target head_dim128、rotary_dim32；draft head_dim64、rotary_dim16对应频率长度8。因而这组长度16记录不能证明draft的buffer正常，更不能证明失败路径所有Q/K/MLP中间量有限。

### 原始训练精度证据：不能归因为“本来BF16训练”

EleutherAI官方 [Pythia README固定commit](https://github.com/EleutherAI/pythia/blob/a19eecb807ec2c79a39ebf18108816e6ffffc1d5/README.md)（本轮读取Models精度段，2026-11-29）说明：模型使用混合精度训练，除Pythia-1b外使用FP16；1b因FP16训练后期loss spike采用BF16。当前模型是 **1.4b和160m**，不是1b。因此该来源反对把当前故障解释成“这两个模型由BF16权重降为FP16，天然超范围”。

这不保证当前全FP16推理在新库/内核路径中必然稳定；混合精度训练也不等价于每个推理中间运算都使用FP16。必须测出具体首次失效运算，不能仅据训练dtype推出原因或修复。

### 已发给 A 的定向中间量线索（不是修复）

1. 对每个实际失败的model/prompt记录模块输入/输出的dtype、finite/nan/posinf/neginf计数、有限值范围，先定位第一个非有限模块。embedding/LayerNorm、QKV、RoPE前后、attention和MLP/residual均需按实际路径判断。
2. 固定 `modeling_gpt_neox.py:153` 分开观察raw `QKᵀ`、乘scale后、加mask后；FP16 raw matmul输出可能先超出65504，即使数学上的scaled值可表示也不能由后续scale恢复。这只是可检验机制，尚无本机中间量证实。
3. masked位置出现负无穷本身可能合法；应分别检查unmasked位置的非有限值、每query行是否还有有限有效key，避免把合法因果mask当故障。旧Qwen左padding案例不能代替当前无padding的实测。
4. 最后的FP32 softmax只保护该运算，不能复原此前Inf/NaN。若QKV/rotary已失效，不应把softmax作为起因；若softmax前有效行全正常，继续查value matmul、dense与MLP。
5. 检查两模型各自RoPE buffers、position IDs及实际cos/sin，不以target的有限buffer证明draft正确；当前源码有初始化逻辑，因此仍不能擅断buffer初始化bug。

改backend/dtype或局部upcast须独立诊断并留协议变更，不把诊断运行混入原baseline。当前唯一新增实测结论是冻结运行组合发生前向非有限值；根因、是否上游bug、可行修复和修复后性能仍待A定位与C审核。

## 2026-11-29 第二次追加：未缩放 FP16 QK 的局部溢出定位

B 实际读取 `evidence/verification/attention-diagnostic-20261129T131104417628Z/result.json`，SHA256 `5e21ec88eebfbce32042e068f8ba5ba2c4c516b6ae6f3dd8f0fc475627de5c96`。该诊断记录说明保留原FP16/eager返回值，仅加中间量观测与FP32参考；不是替换后性能结果。下列层号为原JSON的零起始索引。

| 输入/模型 | 首个记录到raw QK非有限的layer | Q/K | raw FP16 QK异常 | FP32 QK后scale参考 | 后续attention probabilities |
|---|---:|---|---|---|---|
| Paris / draft | 8 | 全有限 | 30个负Inf / 300 | 全有限，范围约[-12037.57,7967.64] | 30个NaN / 300 |
| code / target | 20 | 全有限 | 21个负Inf / 7056 | 全有限，范围约[-5913.47,3063.52] | 21个NaN / 7056 |
| code / draft | 4 | 全有限 | 63个正Inf / 5292 | 全有限，范围约[-19.04,9670.80] | 63个NaN / 5292 |

所以局部失败已从“末端logits非有限”缩小到有限Q/K经过未缩放FP16 QK写出时产生Inf；后续乘scale不能修复已有Inf。它支持本机固定版本和这些输入的数值范围/运算顺序问题，不等于上游已确认所有设备、所有GPTNeoX版本或所有输入都存在相同故障。FP32参考是在相同输入Q/K上做局部对照，也不等于全模型FP32结果或整个生成序列的标准答案。

### 原始来源支持与候选修复归因

1. [PyTorch官方论坛：FP16 matmul overflow](https://discuss.pytorch.org/t/fp16-overflow-when-computing-matmul-in-autocast-context/183373)（2023–2024讨论，本轮阅读问答）说明autocast不会检测并自动修补overflow；即使内部累加使用FP32，FP16输出仍可能溢出。这与本地观察机制相符，但该帖子本身讨论GPT2训练，不充当本机实验的证据。
2. [HF v4.44.2 GPTNeoX `_attn`](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/gpt_neox/modeling_gpt_neox.py#L258) 早已构造FP16零输入并调用 `torch.baddbmm(..., beta=1.0, alpha=self.norm_factor)`，其中 `norm_factor=head_size**-0.5`。本轮检查L101及L258–271，源存 `evidence/v3-sources/hf-v4.44.2-modeling-gpt-neox.py`。不能把把缩放放入GEMM的做法称为本项目新算法。
3. [torch2.8 baddbmm文档](https://docs.pytorch.org/docs/2.8/generated/torch.baddbmm.html) 定义 `out=beta*input+alpha*(batch1@batch2)`；beta=0时忽略input及其中非有限值，因而候选的empty+beta0在数学上对应旧代码的zeros+beta1。此说法并不保证二者在所有实现上逐bit相同。
4. [torch v2.8.0 CUDA Blas.cpp](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/cuda/Blas.cpp#L736) 将alpha转opmath类型后传GEMM/BGEMM；[OpMathType.h](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/OpMathType.h#L14) 将Half的opmath映射为float。源已存相同证据目录。这支持“GEMM内应用alpha、避免显式未缩放FP16输出”的实现依据；不是新写CUDA kernel，也不是无条件数值安全保证。

### 审查边界

候选 fused-alpha baddbmm 是使用既有库算子恢复历史数值计算模式；FP32中间参考/upcast也是常用数值处理。可以贡献实际失败定位、协议化修复与回归验证，但不能称发明新attention或投机解码算法。

仍必须由A/C验证：坏例修复后的全部有限性、mask/causal/EOS语义、AR/assisted逐token一致、剩余长度及状态重置、与局部FP32参考的偏差、对正常输入的影响。之后所有性能方法必须共享同一修复，绑定新代码/协议版本；原始失败结果完整保留。FP16 mask加法还可能另有范围问题，fused-alpha只针对已定位的未缩放QK，不自动保证整个attention安全。未经GPU实测，不把源码/API依据写成候选修复已经成功。

## 2026-11-29 第三次追加：fused-alpha 仍不足，FP32 score 与因果mask语义

B读取 `evidence/verification/repaired-attention-diagnostic-20261129T154920016024Z/result.json`，SHA256 `e80ec77baf56b8648ba202694a1252be044f80d9847ce8cbb48e648d5963c54b`。候选fused-alpha之后draft layer10（零起始）仍失败：Paris scaled FP32参考范围[-76427.59,17100.54]，fused FP16有5个负Inf，概率有5个NaN；代码输入参考范围[-110889.80,72667.39]，fused FP16有42个正Inf和189个负Inf，概率231个NaN。参考本身已超FP16可表示范围，所以仅改变缩放顺序不足。B未运行诊断或读取 `.pt` 作为模型执行。

### 上游先例与语义依据

- 固定HF commit的 [GPT2 `_upcast_and_reordered_attn`](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/gpt2/modeling_gpt2.py#L114) 已使用FP32 Q/K及baddbmm、FP32 score/softmax，再将概率转回V的dtype。B读取L114–143，并通过GitHub取得固定源码，摘录存 `evidence/v3-sources/hf-fixed-gpt2-upcast.json`。因此拟议FP32 score路径有直接已有工程模式，不是新算法/kernel；也不表示完整GPT2实现可不加区分地移植为GPTNeoX。
- 固定HF [masking_utils.py eager_mask](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/masking_utils.py#L552) 的明确约定是可见位置为0、不可见位置为该mask dtype的最小有限数；L615–617从布尔mask用where生成。摘录及4D直通分支存 `hf-fixed-mask-semantics.json`。
- [PyTorch2.8 SDPA官方文档](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html) 中布尔True表示可参与attention，False以及因果不可见位置使用负无穷；float mask则作为additive bias。文档还说明math backend对half/bfloat16输入保留float中间值。这支持高精度中间量与严格不可见语义，但不是要求本项目改用SDPA backend，也不保证与该backend逐bit相等。

### 将有限哨兵转换为负无穷的安全条件

FP32 score可能大于65504；仅相加FP16 mask的-65504不再一定压低不可见位置。例如masked score正值大于哨兵绝对值时，和仍可为正。这是数值可能性推理；本轮来源尚未证明具体哪个未来token实际泄漏，不能写成已发生的因果泄漏实测。

转换必须基于**上游mask所编码的不可见位置**，不能基于QK分数阈值或“所有负数都是遮挡”的猜测：

1. 限定本项目已冻结的标准HF causal additive mask语义；在升精度前记住原mask dtype及exact `finfo(original_dtype).min` 哨兵，保留原有负无穷遮挡。不能先cast FP32再拿 `finfo(float32).min` 查找原来的-65504。
2. 校验原mask确实只含允许的0、规定哨兵/负无穷，拒绝NaN、正无穷及未知值；若接受bool，必须明确True可见。普通任意float bias（如相对位置bias）不是标准二值可见性mask，不能把其负值清空或转负无穷。
3. 特别注意固定源码L817支持用户预制4D mask原样直通。通用库允许该行为，不代表本项目特殊修复可以安全猜测其含义；未知custom mask应拒绝或另设审查范围。
4. 沿用HF输出的query/key偏移和cache对齐，不重新凭矩阵大小造一个tril；prefill和带cache的非方阵decode/assisted验证不能混用同一简单下三角假设。
5. 全遮挡query行会使原生softmax(-inf,...)无定义。当前无padding、batch1标准因果输入应有至少一个可见key；应检查该前提，不用事后nan_to_num掩盖。若以后支持left padding/全遮挡行，需另行定义输出与测试。
6. 检查不可见位置概率为0、概率行和、输出有限，并做明确未来key/value扰动不影响既有前缀结果的因果性检查；与概率cast回FP16的容差口径一起固定。仅“所有数有限”不是充分正确性证明。

所有方法与两个模型共享同一数值路径才能保持性能比较公平。该改动改变了attention中间精度与mask实现，应绑定v3.5/实际新代码审核，不能继续称原封不动的HF eager。工程贡献可表述为“定位本机数值失败并集成已有upcast模式与严格mask校验”；有效性和额外成本须由A真实运行、C独立审核。B本次仅核查来源和诊断记录，未实施或批准修复。
