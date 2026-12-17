# 关口 v3.6 独立审查（审查者 C）

日期：2026-11-30。范围：v3.6 诊断、FP32 协议、代码改动、冻结、校准/观察/分析。只读文件，只用 CPU Python（`.venv\Scripts\python.exe -I`），没有运行 GPU，没有修改代码、结果或证据。

**结论：有条件通过。** 没有 CRITICAL，也没有 MAJOR。数据与声明一致；问题是若干措辞偏强和流程上的小缺口，写报告前需按下表修正。

## 一、独立复核结果

- **冻结**：`pilot-20261129T163442483778Z/manifest.json` 中 25 个文件的 sha256 与当前文件全部一致；`src/specdecode_lab/*.py` 共 7 个，全部在 manifest 内。按 `Runner.code_hash` 重算为 `2b65c52e…`，与 smoke-v36-02、校准、观察三处 `config.json` 及 `session.json` 的 code_hash、cpu-v36-01、regression-green 一致。冻结 config sha `87d113e6…` 与三个 run 的 config.json 字节级一致。
- **时间顺序**：协议文件 mtime 为 16:32:50Z；RED/GREEN 在 16:33；冻结在 16:34:42；校准在 16:34:49 开始；观察在 16:35:27 开始。冻结确实早于校准。
- **代码改动**：与 v3.5 冻结 manifest 比较，`src` 下只有 `runner.py` 和 `attention_fp32.py` 的 hash 变了；`analyze_pilot.py`、`validate_pilot.py`、`policy.py`、`numerics.py`、`attention.py`、tests 都没变。v3.5 源码没有留副本，所以只能读当前文件判断。可见的 v3.6 相关行是：
  - `PROTOCOL='v3.6'`、`DTYPE='float32'`；
  - `install(DTYPE)`；
  - `from_pretrained(dtype=getattr(torch,DTYPE))`；
  - 参数 dtype 断言；
  - config 中新增的 `'protocol'` 键（会改变 config_hash，属于协议相关改动）；
  - `attention_fp32.install(weights_kv_dtype)` 参数及 docstring。

  没有看到 dtype/协议以外的逻辑改动。RED 的 code_hash `d1e5a48f…` 等于 v3.5 观察的 code_hash，RED 按预期失败（`identical_ids=False`）；GREEN 全部为 true。
- **原始 runs.jsonl 重算**：
  - 校准 16/16 行、观察 80/80 行：error 全为 null，`raw_logits_all_finite` 与 `binary_attention_mask_valid` 全为 true，config_hash/data_hash 唯一；
  - 每个来源 5 种方法 × 2 个重复，`output_ids` 完全相同；每行 parameter_placement 均为 `cuda:0/torch.float32`，TF32 为 False。
- **时间比值**：口径为 AR 与各方法"每来源中位数的均值"之比。全部复现：

| 方法 | 8 个来源 | 不含 O-S-P1 | 对照：每来源比值的均值（8 / 7 个来源） |
|---|---|---|---|
| FIXED_K4 | 1.0113 | 0.9904 | 1.076 / 1.060 |
| HF_DYNAMIC | 0.9899 | 0.9842 | 1.119 / 1.132 |
| GLOBAL | 1.0010 | 1.0012 | 1.001 |
| BUCKET | 0.9968 | 0.9963 | 0.996 |

- **账本**：`gpu-budget.json` 共 28 条，合计 434.85 s，低于脚本上限 2700 s。v3.6 诊断记了 3 次 shape-cache（含已删除的那一次），另有 feasibility、RED、GREEN、smoke-02、校准、观察各 1 次。

## 二、问题表

| # | 级别 | 问题 | 通过条件 |
|---|---|---|---|
| 1 | MINOR | 协议说"逐位复现两条原始 logit"。但原记录只存了 top-5，脚本只把 1469/7016 两个值与记录对照，而且没有程序化 assert；不是整条 logit 向量逐位复现。 | 改为"复现了记录的 top-k logit 值（两个候选值完全相同）"；以后的诊断应 assert 对照。 |
| 2 | MINOR | "第 1 层起所有位置的 KV 不逐位相等"偏强。`first_diff_position=0` 只说明从位置 0 起就有差异，不说明每个位置都不等。另外，把差异归因于"预填充长度不同（q36/q32）"是推断，没有做单变量隔离。 | 改为"第 1 层起在位置 0 即出现非逐位相等（第 0 层从位置 32 起）"，并把预填充长度标为"可能来源"。 |
| 3 | MINOR（根因表述基本合格） | 已明确不声称单一 kernel 是唯一原因，也不声称 FP32 保证逐位一致，这符合边界。需要补一句：FP32 下 O-S-P1 第 42 位的 margin 只有 6.4e-5，约为文中"可能翻转"阈值 1e-5 的 6 倍。v3.6 通过 exact 只说明这 8 个来源在这台机器上没有翻转，不是正确性证明。另外，v3.6 的参照输出（O-S-P1 第 12 个 token 为 7016）与 v3.5 FP16 AR（1469）不同，exact 是相对 FP32 AR 而言。 | 报告写明这三点，不使用"证明正确""已修复"。 |
| 4 | MINOR | 校准后 GLOBAL/BUCKET 在 16/16 次请求上都回退到 AR（uncertain=true）。所以它们约 1.00 的比值是 AR 对 AR 的噪声，不是对自适应策略的评价。 | 报告明确写"策略全部回退 AR，未评估投机分支"，不能写成"策略与 AR 持平/无损"。 |
| 5 | MINOR | 来源间差异很大：FIXED_K4 每来源中位数为 0.64–1.26 s，AR 约 0.91 s；HF_DYNAMIC 最差的来源慢 87%。比值的口径不同结论也不同：均值之比约 0.99–1.01，比值的均值是 1.08–1.12。这两种口径都不能支持"有加速"或"无加速"的一般结论。 | 报告逐来源列出比值，同时给出两种口径，并说明主口径是事先定义的；只做描述，不做推断。 |
| 6 | MINOR | 外推边界：结果只适用于 FP32、RTX 4060 Laptop、batch1、Pythia1.4b/160m；固定 k=4 不是最佳固定 k；没有正式 holdout；O-S-P1 已暴露。协议都已写明。 | 所有对外文字保留这些限定；8 来源结果为主，7 来源只作为敏感性分析。 |
| 7 | MINOR（流程） | agent 删除了第一次 shape-cache 失败目录 `v36-shape-cache-20261129T162933942911Z`。日志 `logs/v36-shape-cache-01.log` 和账本条目还在，但这与"失败一律保留"的惯例不符。 | 在 status/历史文档中登记这次删除（时间、原因、残留证据）；以后不再删除。 |
| 8 | MINOR（流程） | smoke-v36-01 只有 `session.json`（16:33:55Z 开始），没有 failure-status.json，也没有账本条目。进程被外部 wrapper 终止，期间的 GPU 时间没有记账（估计不超过约 20 s，不影响上限）。 | 在账本备注或 status 中补一条"未计时的中止 smoke"，并写上估计的上界。 |
| 9 | MINOR | `attention_fp32.py` 的内容改了（sha 变了），但 `BACKEND_ID` 仍是 `_v2`。靠 sha 可以区分，但 ID 容易让人误读。 | 下一次协议改版时更新 ID，或在报告里注明以 sha 为准。 |

## 三、本次未能核查

- 没有 v3.5 源码副本，代码改动只能靠读当前文件和对比 manifest hash 判断，无法逐行 diff。
- 没有复跑任何 GPU 结果；数值诊断的结论以证据 JSON 为准。
