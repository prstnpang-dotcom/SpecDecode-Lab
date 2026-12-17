# 独立 GPU smoke 验收：启动失败即停

2026-11-30 04:10:37 Asia/Shanghai，C。结论：**需要修改**。对本次 doctor/CUDA/冻结模型 smoke 验收，结论为**当前证据不足**，因为 Python 与 GPU 任务尚未启动。不能继承 A 的旧 6/6 检查宣称本次独立复跑通过。

当前生产代码聚合 SHA256 已在运行前独立核对为 `2b65c52ed061e9b0fe801cfae13a8a3eb4dbc27767f5ff8b3336ccd68eb42703`。A 已正式交接，C重读当前 verification skill、v3.6协议、CLI代码与资源记录。启动前预算累计454.853826秒，未达到2700秒限制。初次只读资源显示6331MiB空闲、系统GPU利用率22%；无项目Python进程。这不代表系统GPU独占。

## 实际命令和结果

由项目 `.venv\Scripts\python.exe docs\reviews\v3\run_acceptance_gpu_smoke_c.py` 发起以下唯一命令，将 stdout/stderr 分别保存，避免父 PowerShell 把原生 stderr 转成终止异常：

```text
powershell.exe -NoProfile -File D:\AI-Projects\SpecDecode-Lab\scripts\run.ps1 doctor --out evidence\verification\acceptance-gpu-smoke-c-20261130\doctor
```

实际 exit code：**1**；命令墙钟约0.245334秒。stderr：

```text
Parameter cannot be processed because the parameter name 'out' is ambiguous.
Possible matches include: -OutVariable -OutBuffer.
FullyQualifiedErrorId : AmbiguousParameter,run.ps1
```

该路径在 PowerShell 脚本参数绑定阶段失败，未调用 Python CLI；没有 doctor.json，没有 CUDA 矩阵证据，也没有模型 smoke、6/6、异常恢复或状态重置的本次运行证据。它是本次调用路径的启动兼容性问题，不是 CUDA 不可用、显存不足或模型数值失败的证据。

## 问题与通过条件

| 问题 | 严重程度 | 对应证据 / 影响 | 修改要求与通过条件 |
|---|---|---|---|
| 文档化脚本入口经 Windows PowerShell -File 不能传递 --out | MAJOR | `doctor-stderr.log`、`execution-status.json`；阻断本次独立验收 | A/协调者确定可复现的调用方式或修复入口，保留失败。任何后续验收用全新目录；通过条件是实际doctor exit0/矩阵正确，再实际smoke exit0及原始IDs、finite/mask、6/6与恢复/reset核对，而不是仅改文档 |
| 模型 smoke 未执行 | MAJOR，当前证据不足 | 无smoke输出 | 不标记C独立GPU通过；既有A结果维持其原证据范围，本次不提供扩展背书 |

全部证据在 `evidence/verification/acceptance-gpu-smoke-c-20261130/`：执行前源码/协议/数据/依赖hash快照、资源信息、完整命令、退出码、stdout/stderr、终态和每个证据文件SHA。C没有修改生产代码、旧结果或交付文档，没有重试或续跑pilot。发现失败后立即停止，检查无python/pythonw进程，并已明确通知A及协调者释放GPU窗口。

本报告仅验收指定 doctor + smoke 入口，不审核或追认期间新增的v3.6性能研究结论。
