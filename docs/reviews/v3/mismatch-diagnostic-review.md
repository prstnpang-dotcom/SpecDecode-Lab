# 首次分歧数值诊断审查

2026-11-30，C。结论：**有条件通过**，只用于限定的失败案例描述；对唯一底层根因仍为**当前证据不足**，性能关口保持关闭。

C 用项目 Python、CPU `torch.load(map_location='cpu', weights_only=True)` 独立读取三份完整 50304 维保存向量，重新计算 finite、argmax、两个竞争 token 值、top2 margin 和向量最大差；同时核诊断输出与原始失败 run 一致、共同43token前缀、query/cache长度及layer0 mask可见数量。9项核验通过，证据 `mismatch-logits-independent-audit.json`，命令 `audit_mismatch_logits.py`。没有GPU复跑。

| 路径 | q_len / past_length | token1469 | token7016 | CPU重算argmax |
|---|---|---:|---:|---:|
| AR，绝对位置42 | 1 / 42 | 13.9921875 | 13.9921875 | 1469 |
| fixed k4块验证，绝对位置42 | 5 / 41 | 13.9921875 | 14.0 | 7016 |
| 相同前缀fresh、无cache | 43 / 0 | 14.0078125 | 14.0 | 1469 |

该位置预测第12个新token。前缀为32个输入token加11个共同输出token；诊断生成和原始未加hooks的失败生成一致。AR与fixed该位置完整向量最大绝对差为0.078125；这不是top2 margin，不能混写。AR的top2 margin为0，fixed和fresh为0.0078125。

原诊断 `result.json` SHA256 `b105d6bf29762e46a0ff64ae3d1b1165e8adbc35a3ae911381f3c8b0ae0977b3`；`position42-logits.pt` SHA256 `a3ce92790985d412a7a132c154bf72c53e94d7fbc6a976f1fb50ea366daa95e2`。

| 问题 | 严重程度 | 影响 / 证据边界 | 修改要求与通过条件 |
|---|---|---|---|
| 将关联写成唯一形状/内核原因 | MAJOR | query形状与cache历史同时变化；没有相同KV状态的单变量干预，也没有逐层误差归因 | 可称“相同token前缀在不同执行路径出现有限数值差异，足以改变近tie处argmax”；不得称已证明唯一kernel/shape根因 |
| 将mask/位置检查写成全面排除cache错误 | MAJOR | 捕获layer0可见数量与位置正常；并未证明每层KV张量等价 | 描述实际检查范围，保留cache路径和累积数值误差尚未完全分离 |
| 提交路径与raw logits | MINOR，限制 | 保存raw target logits，argmax与实际输出一致；没有独立记录processed logits及候选提交内部trace | 结合固定源码可以说明greedy verifier规则，不能称本次完整运行时追踪了每个内部提交步骤 |
| 泛化错误率或性能 | CRITICAL | 只研究一个已暴露失败来源，未完成观察 | 不提供速度图/回本、不推普遍失败率，不把近tie当作允许事后放宽exact门的理由 |

本轮停止并交付失败案例报告是合理结项档位。保留非有限值两次修复尝试、局部正确性通过及最终观察反例，分别说明工程贡献与研究目标未完成；不要求为了文字完整再扩大GPU实验。
