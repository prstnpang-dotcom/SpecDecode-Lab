# v3.4 数值修复设计审查

2026-11-29，C。结论：**有条件通过**实施候选正确性诊断；关口2仍为**需要修改**，不准性能实验。

绑定v3.4协议SHA256 `a8fdb5f8edf6b1068cadb2db2d9b62a05dd1a90b3b6e68ed217e2f8ca3160b19`；attention.py候选 `36f89d7dd8abe4f4272105dabc3d6e7c3014ac471df5e880060404fe28dbc765`；逐层原始诊断 `5e21ec88eebfbce32042e068f8ba5ba2c4c516b6ae6f3dd8f0fc475627de5c96`。后续guard尚未接入的部分不视为已经审过实现。

C直接读取attention-diagnostic-20261129T131104417628Z源码及逐层原始记录：Paris/draft第8层raw QK有30个-Inf，随后prob有30个NaN；code/target第20层对应21个-Inf/21个NaN；code/draft第4层对应63个+Inf/63个NaN。进入这些层的Q/K/V均有限，同一Q/K的FP32缩放后参考全有限。支持“未缩放FP16中间结果先溢出”的定位；候选干预是否修复仍需实测，不能直接据定位宣称完成。

| 问题 | 严重程度 | 设计判断 / 影响 | 通过条件 |
|---|---|---|---|
| 共用attention计算改变 | MAJOR | 使用已存在baddbmm内部alpha是合理候选，保留FP16权重；不是stock HF eager或原创CUDA核 | 两模型和5方法同一实现，配置含backend/hash，旧源码与NaN运行完整保留 |
| 参考正确性 | MAJOR | FP32中间scores参考不等于完整FP32模型 | 候选前明确误差metric/tolerance；同Q/K对照FP32 scaled及必要的FP16 cast参考，prefill与q_len1/cache；真实非pilot多步有限和AR/assisted exact IDs |
| 常驻有限性guard改变时延 | MAJOR（解释） | 每forward GPU flag累积、请求末读取是可执行方案；forward数不同使开销成为测量的一部分 | 两模型/全部方法统一；所有guard kernels、hook和flag读取计时；结论限带guard的修复实现，不能推广至无guard服务；记录forward counts |
| guard失效或跨请求污染 | MAJOR | 上次相同EOS暴露token一致不足 | 受控非finite应真实拒绝；恢复及跨请求flag/count重置验证；raw logits而非含合法mask -Inf的processed scores |
| 近邻归因与无效对照 | MAJOR（结论） | 历史HF GPTNeoX已有baddbmm fused-alpha模式，B已有官方源码依据 | 归因为已知数值模式应用/兼容修复，不称新算法；原NaN路径只能作为正确性失败对照，不产生速度收益比例 |

诊断hooks/topk/FP32参考不能只落在某个性能方法上；测量时移除这些诊断，常驻guard统一保留。修复如不满足数值正确性则停止依赖实验，不用remove_invalid_values掩盖问题。

此次没有批准任何候选性能数字。新源码改变全局code hash，应在成功正确性之后重新冻结协议、配置、模型、输入与依赖；此前分析工程验收不自动代表修复后的运行验收。
