# 自动正确性流水线审查

2026-11-28，C。对象 `scripts/await_models_and_verify.py` SHA256 `0ca8eb23ff8083861745ad1f9d4a0898b1f867c4c17ee724be0da354865c212b`。结论：**需要修改**。C 未运行 GPU。

命令白名单只有 CPU verification、doctor、smoke；没有 calibrate/run，最后状态明确等待 C 关口2。因此流程本身没有擅自放行性能实验。但权重准入和自动化终止留痕尚不足，应在触发 GPU 前修复。

| 问题 | 严重程度 | 位置 | 影响 | 修改要求 / 通过条件 |
|---|---|---|---|---|
| ready仅为JSON长度等于2 | MAJOR | watcher第8–12行 | 任意两项、陈旧或缺文件记录也能触发加载，不等于SHA验证成立 | 核对模型ID/revision唯一集合、对应项目内文件size、与冻结官方元数据一致的SHA，实际重新验文件；完整性失败明确停止 |
| timeout仍留下waiting状态 | MAJOR | watcher第15–16行 | 状态文件不能反映终止原因，易误认为仍在后台等待 | try/except/finally写terminal失败/超时、时间、traceback/已完成步骤；保留日志 |
| 2小时只限等待，不限子进程 | MAJOR | watcher第16、25行 | 子进程挂住时不能称全流程有2小时硬上限 | 明确等待与执行上限；为子进程配置剩余预算/合理timeout，只终止自身启动的子进程，保留日志和失败记录 |
| 固定输出名与快照覆盖 | MINOR | pre-gate2-snapshot、doctor-03、smoke-01、step日志 | 重新运行会改写先前留痕，或混入旧目录 | 使用唯一run ID目录并禁止覆盖，快照包括执行脚本与依赖版本；失败不会覆盖原实验结果 |

已通知 A 仅停止其自有 watcher、修复后使用新目录重启；模型下载可继续，不能停止未知进程。

另读 `verify_gpu_loader.py`（SHA256 `b1c6102fe183a275720bf7459128ee55f4d4f7f030619f1e66cd50ffa43d2c13`）及 tiny-gpu-01 原始结果：实际tiny随机权重CUDA/FP16加载并调用生产Runner.run，AR/k4/HF/重复AR输出相同、缺配置异常后恢复、placement及config reset均通过。构造使用Runner.__new__，所以它验证run路径和单独loader调用，不能称生产Runner.__init__及真实Pythia模型对已成功。其计时只作正确性日志，不可拿冷启动AR与后续warm方法计算性能收益。

## 修订复核

修订脚本 SHA256：`89dae1add0d29cb8e1c3fa236eb6d7855e5438dfd10714a9aba9d1a808d80713`。

已读 A 停止旧 watcher 的 `setup-watcher-stopped-01.json`，旧流水线没有进入GPU。新代码按顺序核对两模型ID/revision/size、项目缓存snapshot路径和文件实际SHA；生成唯一时间戳attempt目录；每个阶段受剩余总2小时与最多600秒约束，GPU阶段还受累计45分钟剩余预算约束；超时只kill自身Popen子进程并补记预算。捕获异常后写terminal状态和traceback，保留各attempt日志；命令仍只有CPU/doctor/smoke，验证correct字段后停在C门口。

修订结论：**有条件通过**重启这条正确性流水线。它不会自动批准或启动性能实验。该结论是代码审查，超时/异常分支尚未由C实际触发验证；实际模型加载仍待运行。后续送审须包括本attempt快照、最终依赖清单及真实模型结果。未获得这些材料前，关口2保持**当前证据不足**。
