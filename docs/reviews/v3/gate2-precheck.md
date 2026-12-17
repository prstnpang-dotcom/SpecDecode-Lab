# 关口2预检查：当前证据不足

2026-11-28，C独立审查。此为安装期间的中间记录，不批准性能比较。绑定[gate2-precheck-manifest.json](gate2-precheck-manifest.json)。

已经核查：policy.py、runner.py、__main__.py初稿；A的6组CPU测试日志；C通过项目venv独立复跑同6组测试，全部通过，并用独立合成输入验证NaN、额外repeat、平局后收益不一致的处理。证据：[independent-cpu-tests.log](independent-cpu-tests.log)、[cpu-preflight-probes.json](cpu-preflight-probes.json)。这是CPU策略正确性，不是GPU模型正确性。

| 问题 | 严重程度 | 位置/证据 | 影响 | 修改要求/通过条件 |
|---|---|---|---|---|
| 非有限耗时/额外行可能污染校准 | MAJOR，初稿已修复 | policy.fit_pool；独立probes | invalid变uncertain会允许损坏数据进入拟合 | 当前CPU拒绝NaN/Inf/额外repeat，后续冻结版须维持 |
| warmup与异常结果丢失 | MAJOR，静态已修复待运行 | __main__.py warmup检查与failure-status | 错误后继续比较或无追溯 | 真实CLI验证warmup失败停止、保留config/session/progress/原JSONL |
| GPU及同模型输出未验 | MAJOR，未满足 | 尚无doctor/smoke JSON | 不能以CPU策略推断模型可运行或保持输出 | CUDA smoke、同模型AR/k4/HF dynamic token IDs、重复请求、资源峰值证据 |
| verification旅程未证实 | MAJOR，未满足 | 暂无项目skill真实运行记录 | 文件完整不等于用户路径可用 | 最小baseline后建立/复用skill，真实doctor/smoke旅程及命令/退出码/结果文件 |
| 输入配置尚未提交冻结 | MAJOR，未满足 | 未收到可核对manifest/配置快照 | 校准与观察可能混淆、hash不能复现 | 提交原文及token IDs、固定角色/长度、完整依赖/模型/代码hash，校准前冻结 |

GLOBAL/BUCKET相同校准来源、配置拒绝旧hash、边界64/65及双分支合成反例已有CPU证据。最终选择是否双路由取决于实测，不能作为必须正结果的验收条件。

需要A提交冻结代码与真实基线结果后复审。当前关口1仅设计有条件通过；关口2结论**当前证据不足**。正式性能pilot暂不放行。
