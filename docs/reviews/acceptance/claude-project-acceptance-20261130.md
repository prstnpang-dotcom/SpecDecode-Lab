# Claude 项目成果独立验收（2026-11-30）

验收结论：**需要修改**。科研核心结果可以接受为“探索性工程 pilot 的真实负结果”，但当前目录不能作为“已完成、可直接用于申请或开源发布的最终交付包”。这两个判断必须分开。

## 1. 已通过的部分

| 项目 | 结论 | 独立核查 |
|---|---|---|
| v3.6 冻结身份 | 通过 | `evidence/freezes/pilot-20261129T163442483778Z/manifest.json` 的 25 个文件重新计算 SHA256，0 mismatch。当前生产代码聚合 hash 为 `2b65c52ed061e9b0fe801cfae13a8a3eb4dbc27767f5ff8b3336ccd68eb42703`。 |
| 原始数据完整性 | 通过 | 校准 16/16 行，观察 80/80 行；观察键 80 个且唯一；8 个来源；0 error、0 非有限值、0 无效 mask。 |
| 正确性关口 | 限定通过 | v3.6 本 pilot 的五方法、两重复逐 token ID 一致；不能外推为任意输入、FP16/BF16、其他 GPU 或其他模型对的一般正确性证明。 |
| 分析可追溯性 | 通过 | 严格审计的 provenance、成员关系、策略重建和 correctness 检查均通过；新运行 19 个失败/污染守卫案例也全部按预期拒绝。 |
| 数字可重算 | 通过 | 独立从原始 JSONL 重算：平均来源延迟的 AR/方法比为 fixed-k4 `1.0113`、HF dynamic `0.9899`、GLOBAL `1.0010`、BUCKET `0.9968`；与 summary、STATUS 和论文一致。逐来源比值均值 fixed-k4 `1.0761`、HF `1.1191`；排除已暴露 O-S-P1 后分别约 `1.0599`、`1.1315`。 |
| 结论强度 | 通过 | 稿件明确写成“correctness restored on tested requests; speed not demonstrated”，没有把成本感知、动态草稿长度、回退或查表选择包装成首次发明。GLOBAL/BUCKET 全部选择 AR，因此其比值被正确解释为 AR-vs-AR 噪声。 |
| CPU/CLI | 通过 | 新目录 `evidence/verification/acceptance-cpu-20261130`：单元测试、CLI help、非法命令退出码全部通过。 |
| 分析防护 | 通过 | `evidence/verification/acceptance-analysis-guards-20261130.json`：19/19 预设污染、缺失、重复、非有限和 provenance 错误均被拒绝。 |
| 报告生成链 | 通过 | v3.6 报告 manifest 的 6 个输入、生成器和 5 个产物重新计算后 0 mismatch。中英文 PDF 分别 4 页；逐页抽取无 replacement character；人工目视未见截断、重叠、乱码或错误图注。 |

## 2. 阻止“最终完成”验收的问题

| 严重程度 | 问题 | 证据与影响 | 通过条件 |
|---|---|---|---|
| **MAJOR** | 给中介老师的材料仍是 v3.5 停止态 | `docs/application/consultant-update-draft.md:7-17` 声称观察只运行 5/80、没有完成性能比较，并列 v3.5 路径；这与已完成的 v3.6 80/80 直接冲突。若交付会向外传播事实错误。 | 改为 v3.6 的准确材料，或把旧稿移入 history 并明确标记过期；重核所有数字、限制、本人贡献和 AI 协作边界。 |
| **MAJOR** | 最终证据索引仍指向 v3.5 | `docs/delivery-index.md:1-16` 标题仍为“停止档位”，只列 v3.5 的 5 行失败观察、旧 freeze、旧 PDF 页数和旧 manifest。 | 建立唯一的 v3.6 当前入口，旧索引归档；所有链接、行数、页数、freeze、run ID、review 和 manifest 与当前产物一致。 |
| **MAJOR** | 当前总交付 manifest 不成立 | `evidence/delivery-manifest-20261130.json` 对当前目录有 9 个 hash mismatch；它是 v3.5 后继续修改文件留下的旧清单。`results/pilot-v36-report/artifact-manifest.json` 虽 0 mismatch，但只覆盖报告链，不是完整交付包。 | 冻结最终目录后重新生成全局 manifest；旧 manifest 改名/归档并注明适用版本；重新独立核验 0 mismatch。 |
| **MAJOR** | 结论账本内部混合 v3.5 与 v3.6 | `docs/conclusion-ledger.md:5-12` 仍把工程证据写成“观察 5 行”、性能比较未完成；同文件 15-18 行又写 v3.6 80 行完成。 | 按 v3.5 历史、v3.6 当前分层重写，每条主张只对应一个版本和明确证据。 |
| **MAJOR** | README 当前状态与操作说明冲突 | `README.md:7` 写 v3.6 80/80 完成；`README.md:34` 又写观察存在新的 exact-ID 反例、性能门关闭并要求另修协议。当前证据链接区 `README.md:13-19` 主要仍指 v3.5。 | README 统一到 v3.6；保留 v3.5 为历史失败入口，但不得让读者误以为它仍是当前状态。 |
| **MAJOR（开源/可维护性）** | 没有版本库与开源元数据 | 项目根目录不是 Git repository；无 `LICENSE`、`.gitignore`、`pyproject.toml`/安装元数据或 `CITATION.cff`。现有 hash 能证明文件身份，但不能替代可审计开发历史、分支或可安装发布。 | 若目标包含“开源工程贡献”，初始化并提交干净 Git 历史，排除 `.venv/.cache/models/raw results`，补许可证、安装/运行元数据和最小贡献说明；发布仍需用户另行授权。 |
| **MAJOR（本轮独立 GPU 验收）** | C 的新 GPU doctor/smoke 未形成通过证据 | `powershell.exe -File scripts/run.ps1 doctor --out ...` 在脚本参数绑定阶段因 `--out` 与 PowerShell common parameters 冲突而 exit 1，Python/GPU 未启动；见 `docs/reviews/v3/acceptance-gpu-smoke-c-20261130.md`。README 直接调用 `scripts\run.ps1 ...` 的路径未被此失败推翻，旧 A 证据仍有效，但本轮没有新的 C GPU 背书。 | 明确支持的调用契约；若承诺 `powershell.exe -File` 兼容则修复 wrapper。用全新目录按冻结 hash 重新跑 doctor 和 smoke，核对真实输出、6/6、异常恢复与状态重置。不得覆盖本次失败。 |

## 3. 次要问题

- `evidence/verification/report-pdf-qa/qa.json` 的 `visual_review` 仍写 `pending image inspection`；本次验收已独立目视通过，但生产者自己的 QA 状态未闭环。
- 新生成的 `evidence/verification/acceptance-cpu-20261130/result.json` 仍沿用 “CUDA/model correctness blocked until environment ready” 的旧 scope 文案；它不影响 CPU 结果，但容易误读当前环境状态。
- `scripts/run.ps1` 的文档化直接调用可把参数传给 Python，但 `powershell.exe -File` 路径存在兼容性缺陷。该问题应写入支持矩阵，不能把它误报成 CUDA 或模型失败。

## 4. 科研与申请层面的最终判定

1. **学术发现：有价值但范围有限。** 可以陈述：在单台 RTX 4060 Laptop、固定 Pythia 1.4b/160m、batch=1、greedy、FP32 和 8 个合成来源下，没有得到稳定加速证据；同时发现 FP16 近平局下不同合法计算路径可改变 argmax，并用形状/cache 历史诊断缩小了机制范围。不能陈述新算法、通用 bug、统计显著加速或一般正确性。
2. **工程贡献：真实但尚未开源就绪。** doctor/calibrate/run、原始 JSONL、策略保存/加载、失败守卫、冻结和报告链均有真实证据；但版本控制、最终交付一致性和独立 GPU 复验仍未闭环。
3. **性能收益：未建立。** fixed-k4 的两种汇总口径方向/幅度不稳定；HF dynamic 两种汇总方向相反；GLOBAL/BUCKET 从未选择 speculative。简历不得写提升 x%、达到 1000 token/s 或“校准可回本”。
4. **本人掌握：未验收。** `docs/learning-and-contributions.md` 仍应保留“本人理解未验收”。在用户没有亲自完成接受/拒绝手算、参数修改解释和原始日志复算前，不应写成独立手写整套系统或完全掌握机制。

## 5. 验收结论

**科研核心：有条件通过。最终项目交付：需要修改。申请/对外材料：当前禁止直接使用。开源发布：尚未就绪。**

最小闭环顺序：先修正四个当前文档（README、delivery index、conclusion ledger、consultant draft）→ 冻结并生成新的全局 manifest → 修复或明确 PowerShell wrapper 契约并完成独立 GPU doctor/smoke → 再做一次只读最终验收。不得重跑或调参以追求更好速度数字。
