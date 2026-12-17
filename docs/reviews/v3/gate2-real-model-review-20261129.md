# 关口2：真实模型原始记录审查

2026-11-29，C。结论：**当前证据不足**。尚不允许校准或性能pilot。

已直接读取attempt `setup-20261129T130541846589Z` 的命令、退出码、模型加载日志、配置、loading.json和smoke.json。C未运行GPU；独立CPU重算两个完整模型权重SHA、全部冻结快照hash与实际模型输出IDs。证据 `independent-real-smoke-audit-20261129.json`。

确认事实：冻结权重与官方保存SHA一致；生产Runner初始化确实成功，两模型参数全部cuda:0/FP16；请求记录最大allocated约3.17GB。旧watcher导入错误已修复且实际走过CPU/doctor/模型加载。CPU策略及tiny多步诊断保持有效，但不能代替真实模型多步结果。

| 问题 | 严重程度 | 原始位置 / run ID | 影响 | 修改要求 / 通过条件 |
|---|---|---|---|---|
| same_tokens_8实际只有1个EOS | MAJOR | smoke.json rows：AR、FIXED_K4、HF_DYNAMIC、重复AR均output_ids=[0] | max_new_tokens是上限，布尔相同只证明该提示早停一致，未测真实模型多轮缓存/候选校验 | 使用不属于pilot的新诊断提示实际生成多个token，保存完整IDs与轮次/候选证据；可追加明确标注的受控min_new_tokens诊断，但不改pilot生成规则 |
| 相同坏输出尚未排除 | MAJOR | 同一早停现象；当前没有logits有限性诊断 | NaN/Inf等数值问题也可能共同产生token0，不能把路径相同等同数值正确 | 检查真实模型首步和多步logits有限性、topk及相关配置；异常先定位，不发布性能比较 |
| 版本、输入、资源与失败留痕 | 无新增阻碍 | code_hash 51248ec250b1bdadbb927df2009441899eeb388f6f2162f9ac44852e122783aa；manifest ec51cac37d983b0e2af9bbb65b4368d3e092248db965b60bbf6af28a60ebe7fd | 工程链已比前阶段更完整 | 新诊断若改生产代码，重新绑定hash和复跑受影响检查 |

审查不把“只输出EOS”直接定为模型错误。它是证据覆盖不足，必须用实际多步及有限性检查区分正常早停和共同数值故障。原始运行保留，不能替换后称首次运行已完全通过。

## 数值诊断后的结论更新

C 已独立读取 `evidence/verification/frozen-numerics-20261129T130851662158Z/result.json`。Paris提示：target logits 251520/251520有限，draft 0/251520有限；代码提示：target和draft各0/1056384有限。controlled_generation为空，因为初始有限性失败后未执行。汇总及原件hash见 `nonfinite-evidence-audit-20261129.json`。

结论更新为**需要修改**：现在已证实冻结FP16/eager配置出现真实NaN，不再仅是测试覆盖不足。先前smoke的“same_tokens_8=true”等布尔不能作为模型正确性通过证据；它们只记录早EOS相同，存在假阳性。明确撤销任何把该smoke称为“冻结Pythia正确性通过”的表述。模型已成功驻留的容量事实仍成立，不应混为显存不足。

严重问题：CRITICAL（阻断所有性能结论），对应上述数值run。修复要求：在实际失败模型/提示上定位最早非有限层或算子，保留原配置和失败原件；任何计算路径或精度变更须新协议版本并重新独立审查。在非pilot提示上证明首步/多步有限、真实多token及AR/assisted一致后才能重新考虑关口2。不能仅设置remove_invalid_values、忽略NaN或挑有正常输出的提示来放行。

诊断脚本目前只hook正常target/Paris，因此first_nonfinite_modules空不支持“所有层正常”；A已确认该诊断选择问题，下一次须选择实际失败组合。此处同样不把未执行的定位写成机制解释。
