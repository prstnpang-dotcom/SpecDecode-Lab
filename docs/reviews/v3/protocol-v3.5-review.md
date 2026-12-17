# v3.5 混合精度attention审查

2026-11-29，C。结论：**有条件通过**设计及局部CPU算子检查；关口2整模型仍待证据，不准性能实验。

协议绑定SHA256 `cd3d30f803e6327666140da80e56249c9243a71bf86878c920c0bb5cf12ea733`。

证据：C独立加载保存的两份失败QKV，在CPU用FP64重算确认draft第10层数学scaled scores本身超FP16范围。当前mask只有0/-65504且与标准因果位置一致。参见 `captured-qkv-fp64-audit.json`。fused-alpha不足这一反例保留，不能将此前方案称完整修复。

C 独立执行当前attention_fp32.py，对两份实际QKV的prefill和最后query切片共4例，与FP64 scores/probabilities/output比较，均满足协议预设容差；masked概率精确0、输出有限。另测bool True可见和未知additive bias拒绝。记录 `independent-fp32-operator-cpu.json`，绑定候选源码 `45c8638f1a9aaf450f346fdb7f5a4ae16f026ab1aa8584966c9a18af12810103`。这是CPU算子结果，不是CUDA运行或完整FP64模型等价。

| 问题 | 严重程度 | 审查判断 / 通过条件 |
|---|---|---|
| 数学score超FP16 | CRITICAL，旧路径未关闭 | FP32 score/softmax是有依据的新候选；权重/KV FP16，必须称混合精度；实际两个模型完整多步有限才能关闭 |
| mask转换语义 | MAJOR | 精确按原mask的dtype最低值/-Inf判不可见，保留非方阵cache位置；拒未知additive bias。当前捕获例没有实际mask泄漏，不作该实测宣称 |
| finite/mask guard | MAJOR | 初始化、各层GPU flag累积、最后读取均统一计时；无法因mask不合法产生“成功”结果；全遮挡等导致NaN的路径必须由guard拒绝 |
| 容差和参考边界 | MAJOR（解释） | 使用预设score rtol5e-6/atol0.05，prob maxabs0.01，output rtol/atol0.01；不是数学无误差保证；CPU最大prob误差约0.00588，不能称逐bit相同 |
| 真实cache与非finite注入闭环 | MAJOR，待运行 | 新HF cache字段、实际多步、正常assisted→注入→同路径恢复、count/flag/config清理，不能只恢复AR |
| 性能与归因 | MAJOR | 所有五方法共享backend/guard，原失败路径不计算速度比；归因已有HF GPT2 upcast/PyTorch mixed-intermediate实践，不是新核 |

任何最终冻结以实际成功的同版本源码/config/manifest为准。当前局部通过不恢复旧smoke的正确性结论，也不自动批准校准或观察。

后续A增加显式全遮挡行检查，候选源码hash变为 `48e432d7aced3efc45475bd887ef4f1b2eca6f3fd70427cc6b5c6076b874fed1`。C已针对新hash独立重跑以上4例及未知bias/bool语义，并额外验证bool与浮点全遮挡行均拒绝，全部通过；新记录 `independent-fp32-operator-cpu-v2.json` 保留旧记录不覆盖。整模型CUDA仍待审查。
