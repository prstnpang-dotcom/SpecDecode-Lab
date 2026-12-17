# 关口2：v3.5 最终实现独立复审

2026-11-29，C。结论：**有条件通过**。允许且仅允许冻结的探索性 pilot：4 条校准、8 条不同的合成观察来源、每来源 2 次重复、5 种观察方法。不是正式测试许可，不是性能或科研创新通过。

审查绑定 `evidence/freezes/pilot-20261129T155707527008Z/manifest.json` 和同目录 config.json；全源代码聚合 SHA256 `d1e5a48f402d954f00633e60d5d9ff1522fdfd9d918c7cd4173766d833986908`。C 独立逐项重算冻结文件 hash、成功整模型源码快照、配置一致性及原始输出，见 `gate2-v35-independent-audit.json`；全部 16 项通过。该审查不继承旧失败 smoke 或旧 v2 结论。

## 原始运行证据与已关闭问题

| 问题 | 严重程度 | 对应文件 / run ID | 影响与核查结果 | 修改要求与通过条件 |
|---|---|---|---|---|
| native FP16 非有限值、相同 EOS 假阳性 | CRITICAL，当前候选关闭 | frozen-numerics-20261129T130851662158Z；repaired-model-20261129T154728495113Z；成功 repaired-model-20261129T155445911864Z | 旧路径确实失败且保留。成功新路径两提示双模型初始 logits 全有限；5 方法各实际生成 16 token，逐 ID 相同，各行 finite/mask flag 为 true | 所有方法和双模型须保持相同混合精度 backend/guard；不能把旧失败路径用于速度比较 |
| 实际 KV 多步证据 | MAJOR，关闭于限定用例 | 成功 result.json 的每方法 cache_trace、acceptance | C 按原始 trace 重算每行确有 q_len=1 且 past_length>0；有接受与拒绝。不是从 Q 切片算子测试推定 cache 正确 | 结论限已测提示/生成规则；pilot 仍逐行核输出和数值 |
| 非有限值错误恢复与状态清理 | MAJOR，关闭 | 同 run injections；runner.py、numerics.py | target AR 与 draft fixed 分别正常→注入 NaN 拒绝→相同方法恢复；前后 ID 与 forward_counts 一致。finally 清 flag、重置两模型 generation_config | 不删除失败行；新错误立即停止性能解释 |
| mask 与数值算子语义 | MAJOR，关闭于限定 mask 合同 | fp32-operator-20261129T155417977953Z；independent-fp32-operator-cpu-v2.json | CPU FP64 同 Q/K/V 参考与 GPU 候选按预设容差；精确屏蔽、未知 bias/全遮挡拒绝、非方阵 mask 保留。C 另做 CPU 独立重跑 | 仅 0 / 原 dtype min / -Inf 和 bool True 可见合同；不得称任意 additive bias 兼容、全模型 FP64 等价或新 kernel |
| 自然早停及边界 | MAJOR，关闭 | cli-v35-smoke-20261129/smoke.json | C 重算自然 min_new_tokens=0 三方法及重复 AR 均实际 8 token；1 token、forced EOS [0]、缺配置失败后恢复正确。数值和 mask flag 均 true | 诊断强制 min16 不进入 pilot；pilot min0/max32 |
| 选择器、guard 计时及公平性 | MAJOR，关闭于当前实现 | runner.py 的 run；最终 config | 同步后开始时钟，再 guard.start/choose/generate；末次同步、raw/mask flag 读取后停止。双模型始终驻留，所有方法同 backend。HF 原生候选类未替换，fixed 4/constant/0，dynamic 20/constant/0.4，逐请求配置重置 | 指标只能称 warm generation + selection，不能称服务端到端；原生策略短请求阈值不变不代表被禁用 |
| 数据血缘与失败审计 | MAJOR，关闭于预检 | validate_pilot.py SHA f0a441b8637a89f42a12fdf412de39717c47f2453cb74a6840a9896b581fa742；independent-analysis-guards-v35.json | C 实跑 19 个临时 CPU fixtures：含 raw finite/mask false、min token 改动拒绝；先写失败 audit，非法/不完整证据无性能图；manifest/config/校准原始 ID 与重拟合相符才能分析 | 实际结果仍须关口3独立重算；测试 fixture 不是性能数据 |

## 执行许可与停止条件

从项目目录按顺序，以未存在的新目录运行：

```powershell
scripts\run.ps1 calibrate --out results/pilot-v35-calibration-01
scripts\run.ps1 run --policy results/pilot-v35-calibration-01/policy.json --out results/pilot-v35-observation-01
```

第一条必须完整 16 行、输出/数值正确、无 failure 文件、policy/config/manifest 与冻结一致后，才运行第二条。观察完整应为 80 行。A 独占 GPU 串行运行；C/B 不加载模型。冻结文件变更先重新审查，不把此许可自动迁移。累积 GPU 预算审计时已用 144.174919 秒，剩余 2555.825081 秒；每请求前后遵守现有 2700 秒停止规则。任意非有限值、mask 不支持、token 不一致、配置/数据变化、异常或预算触发，保留所有原始记录并停止依赖性性能结论。

GLOBAL/BUCKET 必须共用此次 16 行校准，观察不能反向调参；5% 是工程阈值。fixed k4 不能改称开发集最佳固定 k。共同比较的混合精度 backend 和 guard 开销不代表原生 HF 或最优化推理引擎性能。8 个不同合成来源不能当作独立随机样本；重复计时不增样本量。用户手算、修改与指标复算仍未验收。

当前只证明有限范围工程正确性。关口3须另查真实 raw JSONL、失败总账、配对差/噪声、校准回本和全部实际基线后，才能给任何数值结论。C 本次没有运行 GPU；CPU 独立复核命令为 `.venv\Scripts\python.exe docs\reviews\v3\audit_v35_gate2.py` 和 `check_analysis_guards_v35.py`。
