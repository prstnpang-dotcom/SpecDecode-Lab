# 关口3：观察正确性失败与诊断边界

2026-11-30，C。结论：**需要修改**。本次 pilot 已触发停止条件；不得继续旧观察或输出性能图、速度排名、回本结论。根因判断目前为**当前证据不足**。

C 独立核原始 JSONL、failure.json、failure-status.json、配置与全部冻结 hash，执行 `audit_observation_failure.py`，记录在 `observation-failure-audit/independent-findings.json` 与 `run-audit.json`。真实 strict validator 拒绝，未生成图。原始观察 SHA256 `0fec6e6e5cdfb98c3fff248120ed5991a1a5fc2c1c5cedad38e227d161fecc78`；代码仍为 `d1e5a48f402d954f00633e60d5d9ff1522fdfd9d918c7cd4173766d833986908`。

| 问题 | 严重程度 | 原始位置 / 影响 | 修改要求与通过条件 |
|---|---|---|---|
| fixed k4 与 AR 逐 token 不一致 | CRITICAL | `results/pilot-v35-observation-01/runs.jsonl` 第5行 FIXED_K4，来源 O-S-P1、repeat0，第12个新 token 为7016；AR 第3行及GLOBAL/BUCKET/HF_DYNAMIC均为1469。此前11token相同，后续分叉。所有行 raw logits finite、mask valid，不是已知NaN早停 | 关闭旧pilot。必须定位并解释数值/生成/cache路径差异；不能因为输出都有限而宣称正确 |
| 失败率不能只看请求异常字段 | MAJOR | 5行 error=null，但唯一完成的配对块发生1次正确性失败；另75个计划请求未执行，completion不存在 | 报告“5次请求完成、0行运行异常、1/1已检查配对块失败、75次未执行”；不能写总体失败率0%，不能将75次未执行计为成功或失败 |
| 先前测试范围有限 | MAJOR | v3.5两个非pilot16token和CLI8token通过不能覆盖当前32token观察 | 先前运行证据保持真实，但不推广为所有提示逐token等价。关口2条件被实际观察反例触发，相关性能许可停止 |
| 已接触观察数据 | MAJOR | 首个来源O-S-P1已暴露，其余7来源尚未执行 | 后续任何修复/协议调整须注明观察后变更；旧pilot不能重新包装成未触碰的检验。新版本重新冻结并独立审查 |

允许 A 在 GPU 串行及预算约束内，只对已暴露 O-S-P1 与非pilot构造做正确性诊断，不接触其余7个观察来源。优先最小诊断：

1. 保持失败源码和权重，捕获首次分歧对应的共同11token前缀；记录 AR 单步与 assisted target verification 对齐位置的 top-k logits、两个竞争 token 的 margin、输入/位置/cache 长度/query shape/mask。只比较相同因果前缀，不能拿分叉后不同上下文的 logits 判断数值误差。
2. 同前缀比较 fresh full-prefix 与逐步 cache，必要时复用相同 prefix cache 的块验证。区分 cache 裁剪/位置/mask 语义错误与 query shape 引起的浮点差异；不要先假定是上游 bug 或自定义 attention 问题。
3. 只有证据显示有限 logits 近似相等且 argmax 边界不稳定时，才提出对应数值解释；用受控参考与重复诊断检验。数值差异本身不证明 exact-ID 合同无法实现，更不允许事后直接放宽该合同换取性能结论。
4. 若修复涉及计算、精度、cache或校验策略，保留原版本，新协议注明已见数据、改变原因及影响，重新做受影响正确性检查。任何新性能实验需重新冻结及C审查；不能挑选一个“碰巧一致”的重跑替代失败。

本次可以交付真实工程故障发现和有限范围校准记录；没有完成80行观察，不具备收益边界或校准回本的有效性能结论。费用、负结果、用户理解未验收与AI协作边界继续如实保留。
