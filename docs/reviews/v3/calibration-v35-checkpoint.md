# 校准后观察准入复核

2026-11-30（本地），C。结论：**有条件通过**，允许同冻结策略的 80 行观察运行，不允许调整规则。

C 已直接读取 16 行真实 JSONL，运行独立 CPU 复算 `audit_calibration_v35.py`，14 项全部通过，详见 `calibration-v35-independent-audit.json`。零错误、数值/二值 mask guard 全真、输出逐来源跨方法与重复一致、max32/min0、原始成员/seed1729 方法顺序正确；全部冻结文件 hash 未变，config 与 prepilot 完全相同；无 failure 文件，completion 完整。

校准原始 SHA256：`605635d4755121a3eb116956984a5f3baeaa10221f6966e5bd0c1267da960de3`。策略 SHA256：`086aea8f56b82937a9306bde366c05389453f34ee5a8ceba3322212056f12e17`。代码继续绑定 `d1e5a48f402d954f00633e60d5d9ff1522fdfd9d918c7cd4173766d833986908`。

| 问题 | 严重程度 | 原始证据与影响 | 修改要求 / 通过条件 |
|---|---|---|---|
| GLOBAL / BUCKET 是否正确共享校准并按预设规则回退 | MAJOR，已关闭 | C 按 raw 独立重算每重复与合并成本；C-L-P1、C-S-C1 各发生方法排名反转；三个池都未满足固定 k4 稳定节省 5% 的条件，均 AR / uncertain=true | 观察必须保持此策略，不因全回退而重新挑校准样本或阈值 |
| 校准成本口径 | MAJOR，已关闭 | raw 计时合计 17.381023 秒；包含采集循环的 acquisition 19.335318 秒；加 warmup、全部 fit、serialization 共 22.193395 秒。所有非负且分解相符 | 不能用 raw 17.38 秒冒充完整校准成本；后续分别按既定 primary/inclusive 口径报告 |
| 全 AR 退化策略的解释 | MAJOR，结果阶段必须遵守 | 三个控制器路径选择均 AR，BUCKET 相对 GLOBAL 没有动作区别 | 观察时两者的差值不能解释成分桶策略获益；可能包含查表开销、系统波动与方法顺序影响，仍照常运行所有已冻结基线 |

GPU 预算复核剩余 2522.381607 秒。允许 A 单进程运行：

```powershell
scripts\run.ps1 run --policy results/pilot-v35-calibration-01/policy.json --out results/pilot-v35-observation-01
```

继续遵守关口2的数值/输出/版本/预算停止条件；不覆盖旧目录，不根据观察调整模型或策略。关口3待完整原始观察、失败总账与分析后独立复算，当前不作性能收益或回本结论。
