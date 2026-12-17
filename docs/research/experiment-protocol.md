> **v3 当前入口（2026-11-28）**：用户要求强化学术与工程贡献，现以[贡献与执行计划v3](../plans/2026-11-28-contribution-plan-v3.md)为准。下文v2为历史设计；旧独立审核不覆盖v3。新增GLOBAL对照、噪声规则与校准回本。尚未执行新GPU实验。

# 实验协议 v1：先正确，再测完整请求

日期：2026-11-28。版本v2（回应独立审查）。状态：预先设计，未执行。今晚 pilot 与后续正式评估分开；不能把开发结果转称封存测试。

## 1. 实验对象和基线

同一 Pythia 模型对、tokenizer、FP16、eager backend、batch=1、greedy。精度如需调整须在开发期统一变更并记录。固定模型 revision 见主计划。所有方法用同一输入 token IDs、EOS 与输出预算，`assistant_ensemble_weight=None`。

| ID | 实际路径 | 配置与公平性 |
|---|---|---|
| AR | 不传 assistant_model 的原生 generate | 主参照，普通目标解码 |
| ZERO | assisted loop，k=0 | 量化 assisted bookkeeping 开销，不命名为普通 AR |
| FIXED | k∈{1,2,4,8} | constant、threshold=0；仅开发集选择一个全局最佳 k 用于主测试 |
| HEURISTIC | 原生 heuristic_transient | 初始 k=4、threshold=0，每请求 reset |
| HF-DYNAMIC | 原生动态阈值 | 默认上限20、初始threshold=0.4、sklearn可用且保留精确原类 |
| LOOKUP | 冻结的成本表策略 | threshold=0；正k防抖、吸收式0；不跨测试请求学习 |
| UCB-REF | 简化时间反馈对照 | 只作为受BanditSpec启发的参考，不继承论文完整性或理论保证 |

HF-DYNAMIC cap=8 可作为额外消融，但不能取代 cap=20 的默认强基线。若cap20 OOM，先记录失败，再增加资源匹配对照；不能静默缩小强基线后声称超越默认。

首晚只做 AR、一个事先指定 fixed k=4、原生HF-DYNAMIC、一个简单请求级成本选择模块。ZERO和更多k不属于当晚验收。今晚没有时间反馈对照，结论只适用于实际运行的几种策略。执行配置以今晚计划为唯一来源，审计文件里的其他建议不自动生效。

## 2. 数据分组与封存

不使用私人申请材料。首晚12条原创来源，4条calibration、8条pilot observation。来源是不同主题/模板的英文文本、Python片段或格式序列；同一来源不得改写后跨两个角色。输入编码后截取32或96token，原文不够长则在任何性能运行前补全原文，再冻结manifest；不在看到结果后补换。唯一输出上限32，不扩到64。

| Prompt ID | 角色 | 来源/题材 | 输入token | 桶 |
|---|---|---|---:|---|
| C-S-P1 | calibration | 原创散文：海边灯塔维护日志 | 32 | short 1–64 |
| C-S-C1 | calibration | 原创Python：对整数列表求移动平均 | 32 | short 1–64 |
| C-L-P1 | calibration | 原创说明文：雨水收集系统流程 | 96 | long 65–128 |
| C-L-C1 | calibration | 原创Python：按日期聚合库存记录 | 96 | long 65–128 |
| O-S-P1 | pilot observation | 原创散文：夜间列车观察 | 32 | short |
| O-S-C1 | pilot observation | 原创Python：检查括号配对 | 32 | short |
| O-S-F1 | pilot observation | 原创格式序列：颜色/编号对应记录 | 32 | short |
| O-S-P2 | pilot observation | 原创说明文：图书修复工序 | 32 | short |
| O-L-P1 | pilot observation | 原创说明文：社区花园轮作记录 | 96 | long |
| O-L-C1 | pilot observation | 原创Python：对传感器记录去重排序 | 96 | long |
| O-L-F1 | pilot observation | 原创格式序列：站点/温度/单位记录 | 96 | long |
| O-L-P2 | pilot observation | 原创散文：山间步道维护说明 | 96 | long |

校准每桶两来源，每路径重复两次，成本为sum wall seconds / sum actual generated tokens。表键必须含模型revision、dtype、backend、输入桶、输出上限与EOS设置。任一路径有错误、零输出或空桶，先标invalid并停止正式四策略观察；平局/优势不足5%默认AR。观察来源不用于改表。受控表测试双分支，真实拟合可以退化为恒定策略。

正式阶段的数据先确定来源后切分：英文自然文本使用 WikiText-2-raw 的完整文档，代码使用项目原创模板族。同一文档窗口、同一代码模板的改写必须在同一组；先按来源ID分组划分，再截取token。保存来源、许可、原文SHA256、模板族ID、tokenizer hash、split与截断位置。来源无法合规留存时仅存可重建引用，不复制私人文本。

开发24来源（自然文/代码各12）；两周测试24个新来源，四周最多48新来源。两个输入长度128/512、两个输出预算32/128是在同一来源上的重复条件，统计单位仍是来源，不是每个窗口或token。自创代码不能代表真实开源代码分布，这个限制必须进入报告。

正式测试manifest在首次测试前冻结并保存hash。由独立审查确认配置和分析口径后解封。最终测试发现问题可以修复正确性，但修改策略/阈值/分组后，原测试变成开发证据，须用新holdout才能恢复确认性说法。

## 3. 成本估计与指标的区别

最终主指标：输入已tokenize、模型已加载后的**完整generate请求wall latency**，包含prefill、draft、target、控制、框架与缓存维护；开始前和结束后各做一次CUDA synchronize。排除权重加载和tokenization，但分别记录它们的时间。首次冷启动另报，不能只给最漂亮的warm结果。

性能指标：每请求延迟；`sum(actual_output_tokens) / sum(request_wall_seconds)`；配对策略延迟比；各条件的退化比例。EOS算一个实际生成token，候选但未提交token不计输出。若输出不一致，这一对不能进入“同质量加速”结论，错误仍保留。

控制器校准采用可明确观测的代理：CUDA event从轮次开始到结束的stream span，延迟到事件完成后读取；其中可能包含CPU提交空隙，不能称纯kernel时间，也不等于完整request wall。CPU choose/observe耗时另报；二者有重叠，不能机械相加。

后续逐轮lookup按 `sum(event_span_ms)/sum(committed_tokens)` 拟合冻结表，标明代理误差；今晚的请求级lookup直接使用完整请求wall，不使用该代理。后续桶宽64token，键含prefill/steady phase；当前128/512输入和128输出最多可跨两个稳态桶。每桶每k至少3个不同来源才拟合，少于3来源或空桶回退开发集全局最佳fixed，不能把同一来源的许多轮当独立来源。首轮prefill单独标记，不与稳态混合。

后续必须记录桶覆盖、不同来源数、每请求正k切换次数、吸收式0触发率。若真实EOS导致没有跨桶/切换，不得说测到了请求内适应；允许用受控tiny模型验证状态逻辑，但不能当真实性能证据。开发期比较代理与请求排名；不一致则退为请求级lookup，变更协议后冻结，禁止在最终测试后重新划桶。

UCB仅用`end_event.query()`已完成的反馈，记录反馈延迟和pending状态；没有可用反馈时沿用开发集固定k。事件未完成不能读取elapsed_time。不能为了简便给所有基线每轮同步。完整UCB参考方案的动作、奖励缩放与反馈处理必须在实施前写入其独立配置和测试，今晚不实现。

## 4. 测量顺序与笔电状态

模型对只加载一次、所有主比较都保持同样的驻留状态；AR不调用草稿，但不通过中途卸载草稿改变环境。纯AR最低内存若另测须单列。方法顺序分块随机化。先用独立warmup提示各方法预热，且每个请求清空其KV/策略/config学习状态；配置clone而不是复用被修改对象。GPU任务串行。请求级路由的主计时在查表之前开始，不能排除选择器自己的开销。

插电、记录电源模式与后台活动。按请求块采样温度、功率、频率、设备全局显存；未知项记unavailable。不自动改全局功耗、不停止未知用户进程。相同seed不能消除热降频、WDDM调度和浮点差异。

今晚每条件2次仅作噪声观察；两周3次、四周5次，分块/分时运行。重复计时不是新增独立文本样本。单独报告加tracing与不加tracing的差值；若tracing改变排名，最终用不加细粒度tracing的主结果解释，诊断结果保留限制。

PyTorch max_memory_allocated/reserved 是该allocator的峰值；设备NVML/nvidia-smi总占用含其他进程，轮询最大值不是精确峰值。Windows WDDM下per-process memory可能不可用，不能伪造。参考：[NVML进程字段说明](https://docs.nvidia.com/deploy/nvml-api/latest/api/structnvmlProcessInfo__t.html)。

## 5. 正确性与失效处理

真实模型逐token检查：AR vs 原生assisted、identity adapter vs未改动HF、自有策略 vs AR。受控tiny模型检查：全接受、首个拒绝、中间拒绝、EOS、长度剩1、连续k0、下一请求重置、异常退出恢复注入点。

FP16路径因计算形状不同可能有数值分歧。记录首次差异位置、目标top2 margin与缓存状态；先用CPU FP32 tiny模型分离语义错误。没有解释的真实模型差异时暂停“保持同输出”速度结论，不能只比较解码字符串或用文本相似度放行。

所有失败均保留request ID、policy、seed、配置、exception、stdout。OOM、NaN、零输出等不得静默删掉；分母使用有效运行并同时披露失败率。吞吐不能靠删困难提示抬高。

## 6. 统计分析与结论边界

今晚：只报告逐请求结果、重复范围、正确性与观察，不给显著性、新领域保证或正式提升百分比结论。

正式阶段：先对同来源、同条件的重复计时取中位数，再按来源分组做配对bootstrap（2000次，固定seed），重算整体延迟比/聚合吞吐比，报告95%区间。分组保留同一来源的不同长度条件，不能逐token重采样。少量来源的区间不证明外部有效性。

预设主比较为LOOKUP相对HF-DYNAMIC的完整请求延迟；AR与开发集最佳fixed必须同时报告。若只胜HF-DYNAMIC却输AR，不叫实际生成加速。多条件结果探索性报告，不从最优子集推全局结论。5%是工程参考量，区间跨过无效应仍属不确定。

输出文件：runs.jsonl、failures.jsonl、manifest.json、environment.json、summary.csv、latency.png、overhead.png、report.md。每份summary能追溯原始run ID、代码和模型hash。

## 7. 实验时间预算

先用4条pilot估算单请求p50/p95与总用时，公式：`条件数×策略数×重复数×实测均时＋warmup＋校准＋分析`。上界乘1.5应对笔电波动。

今晚剩余GPU预算上限45分钟；两周正式版最多4小时，四周全部实验最多12小时。若预测超预算，运行前统一缩小来源数或删除次要条件并记录协议版本，不能在看过结果后选择性删条件。
