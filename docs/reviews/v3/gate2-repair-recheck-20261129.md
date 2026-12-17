# 关口2：fused-alpha首次整模型复查

2026-11-29，C。结论：**需要修改**，性能准入继续阻断。

独立读取 `repaired-model-20261129T154728495113Z/result.json` 与诊断源码。绑定生产code hash `e5829c79793851f6138b87abd039626400d481de9908535644b191539f088706`；C提取原始计数/失败及原件hash至 `repaired-model-failure-audit.json`。未运行GPU。

| 问题 | 严重程度 | 对应证据 | 影响 / 修改要求 / 通过条件 |
|---|---|---|---|
| draft仍非有限 | CRITICAL | 两提示draft初始logits有限数均0，FIXED/HF/GLOBAL均被guard拒绝 | 局部算子通过不代表整个模型修复；在修复后的实际draft路径定位后续首坏层，保留本轮失败，不允许校准 |
| cache诊断读取旧字段 | MAJOR（测试） | verify_repaired_model.py prehook仅kwargs.past_key_values；固定HF GPTNeoX源码L311/398改为cache | 所有past_length=0不能证明没缓存；改读cache并记录实际动态长度，重测q_len1与缓存增长 |
| draft注入没有健康基线 | MAJOR（测试） | draft原已坏，注入后recovery只执行AR | 可以证明guard拒绝非有限，却不能归因于该注入或证明draft恢复；修复后同assisted路径未注入正常→注入拒绝→移除恢复 |
| guard初始化计时 | 已关闭（静态） | 最新runner.start计时后guard.start，finish在终止计时前 | 初始化、每forward检查和最终flag读取均在主时段；需保持最终冻结一致 |

可确认的局部进展：target两提示初始logits有限，受控16token AR生成有限且输出正常；guard确实拒绝真实draft非有限路径，阻止之前相同EOS假阳性继续。AR路径和恢复检查通过不扩张为“投机解码完整正确”。

首次repaired诊断还因错误假定embed_out属性而失败；A随后使用公共get_output_embeddings接口。旧错误日志与空结果目录保留。仅出现目录不能视为一次已完成验证。
