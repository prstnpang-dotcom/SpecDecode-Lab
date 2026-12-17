# SpecDecode-Lab

## 研究归档 · 2026 年 12 月

[英文论文](output/pdf/specdecode-full-paper-en.pdf) · [LaTeX 源稿](docs/manuscript/specdecode-full-paper-en.tex) · [中文工程报告](output/pdf/specdecode-engineering-case-study-zh.pdf) · [实现](src) · [测试](tests)

从[合成输入](data/manifest.json)、[校准记录](results/pilot-v36-calibration-01/runs.jsonl)、[观察记录](results/pilot-v36-observation-01/runs.jsonl)和[分析结果](results/pilot-v36-analysis-01)可追溯论文数字。v3.5 的失败记录单独保留，请勿与 v3.6 合并。

This private snapshot preserves the working source and selected evidence. Historical paths and commit IDs refer to the original lab. Some machine paths are masked. Application packages, build environments, third-party papers, weights and binary diagnostics are excluded. Historical audit and packaging scripts may need local files. See [SHA-256 inventory](SHA256SUMS) for this snapshot.


消费级GPU、短请求下的投机解码收益边界、测量噪声与校准回本研究。实体目录：D:\AI-Projects\SpecDecode-Lab。

本轮实现请求级AR/k4选择，比较AR、今晚固定k4、HF原生动态、GLOBAL和长度BUCKET。GLOBAL/BUCKET共享校准；不声称首次提出动态长度、成本感知或自动关闭投机解码。

**当前（v3.6）：两模型统一FP32后，16行校准与80行观察全部逐ID一致并通过严格分析；没有得到稳定的加速证据：按平均来源延迟算，固定k4为1.011×、HF动态为0.99×；按逐来源比值的均值算，分别为1.076×和1.119×；来源之间差异大；GLOBAL/BUCKET全部回退AR。结论只适用于FP32、这台4060、batch1。v3.5 FP16 run 因近平局处的数值差异停止，记录保留。** 详见[状态](STATUS.md)、[v3.6协议](docs/plans/2026-11-30-protocol-v3.6-fp32.md)。

## 当前协议与证据

- [完整英文论文：数学与统计修订版（2026-12-06）](docs/manuscript/specdecode-full-paper-en.md) / [12页PDF](output/pdf/specdecode-full-paper-en.pdf)
- [本轮修订记录与重建命令](docs/manuscript/math-revision-log-20261206.md) / [原始日志复算](results/paper-math-20261206/audit.md) / [独立数学与引用复审](docs/reviews/acceptance/math-citation-review-20261206.md)
- 新版新增解释和CPU复算，没有重跑模型、改动实验结果或计算推断统计；旧版留存于`docs/history/paper-pre-math-20261206/`。

- v3.6版（v3.5版存于docs/history/manuscript-v35与output/pdf/archive-v35）：[英文工程个案稿](docs/manuscript/engineering-case-study-en.md) / [English PDF](output/pdf/specdecode-engineering-case-study-en.pdf)
- [中文解释](docs/manuscript/engineering-case-study-zh.md) / [中文PDF](output/pdf/specdecode-engineering-case-study-zh.pdf)
- [观察失败审查](docs/reviews/v3/gate3-stopped-observation-review.md)；[原始失败审计](results/pilot-v35-analysis-01/run-audit.json)

- [v3贡献计划](docs/plans/2026-11-28-contribution-plan-v3.md)；[v3.1可执行补充](docs/plans/2026-11-28-protocol-v3.1-execution.md)
- [固定版本证据与重合表](docs/research/v3-evidence/evidence-and-overlap.md)
- [独立关口1](docs/reviews/v3/gate1-recheck.md)；[关口2预检查](docs/reviews/v3/gate2-precheck.md)
- [CPU实际验证](evidence/verification/cpu/result.json)；[原文与token输入manifest](data/manifest.json)
- [学习验收与AI协作边界](docs/learning-and-contributions.md)

## 环境和命令

仅使用项目.venv；缓存、模型和临时文件均放项目.cache。冻结模型为Pythia1.4b/160m，v3.6为FP32权重/KV/激活（v3.5为FP16权重/KV+FP32 scores/softmax）、batch1、greedy；精确revision在src/specdecode_lab/runner.py和证据表。下载脚本核对完整权重SHA，不下载重复pickle权重。

```powershell
Set-Location D:\AI-Projects\SpecDecode-Lab
$runId = Get-Date -Format 'yyyyMMdd-HHmmssfff'
.venv\Scripts\python.exe scripts\verify_cpu.py
scripts\run.ps1 doctor --out "evidence/runtime/doctor-$runId"
scripts\run.ps1 smoke --out "evidence/runtime/smoke-$runId"
```

doctor和冻结模型有限用例smoke已真实通过；v3.5观察发现exact-ID反例并停止，v3.6重新冻结后完成有限FP32 pilot。下列命令仅展示接口，新的性能运行须修订/冻结/独立审查后放行；输出目录必须是新的，不能覆盖原记录。示例已有输出目录应换新名称。

```powershell
$pilotId = Get-Date -Format 'yyyyMMdd-HHmmssfff'
scripts\run.ps1 calibrate --out "results/pilot-cal-$pilotId"
scripts\run.ps1 run --out "results/pilot-obs-$pilotId" --policy "results/pilot-cal-$pilotId/policy.json"
.venv\Scripts\python.exe scripts\analyze_pilot.py --calibration "results/pilot-cal-$pilotId" --observation "results/pilot-obs-$pilotId" --out "results/pilot-analysis-$pilotId"
```

这是4校准源+8观察源、每方法2技术重复的探索性pilot。统计单位是来源，不是重复计时。固定k4不等于开发集选出的最佳固定k。没有强固定对照、正式holdout或真实服务负载时，不做广泛性能优越性声明。

## 文件组织

src实现；tests CPU政策检查；scripts运行/分析；data冻结输入；evidence资源/固定版本/验证；results原始JSONL、配置和分析；docs/reviews/v3仅由独立C写审查；docs/research/v3-evidence仅由B写资料证据。所有负结果和失败保留。

正式学术发现、工程可维护性、性能收益和本人掌握分别验收。未完成用户亲自解释、修改和复算之前，不把AI完成的代码写成用户独立掌握；不自动发布仓库或联系维护者。