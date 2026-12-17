# 关口2运行证据复核：当前证据不足

2026-11-28，C。绑定 `gate2-runtime-progress-manifest.json`。本次没有运行 GPU。

已证实的进展：

- C 独立读取并重新计算项目 torch 的全部11512项文件 SHA256/size，与 RECORD 及 A 复制清单一致，零差异。`runtime-files-independent.json` 保留结果与逐文件hash；不等同官方wheel下载链认证。
- 项目解释器导入路径为项目 `.venv`，torch2.8.0+cu126、CUDA12.6；pip check 无破损依赖。A 的 doctor-01 原始 JSON 显示真实 CUDA 矩阵 [[7,10],[15,22]] 正确，不能据此认定完整模型显存足够。
- C 独立复跑目前7组 CPU 单测，含 fresh-process 配置重载，全部通过，日志 `independent-cpu-tests-v3.2.log`。
- 已读 A 的 tiny HF 诊断代码和结果：实际 CPU GPTNeoX 随机小模型全接受/拒绝/剩余1token输出等同 AR；原类方法在受控6概率及正负标签条件下阈值0.4→0.7，写回一致。该检查证明上游 ROC 分支可执行，不证明真实 Pythia 请求出现阈值更新。
- 已安装 candidate_generator.py 与冻结下载源码仅末尾多一个空行不同，AST相等；见 `installed-hf-source-comparison.json`。不得把两者原始字节hash写成相等。
- 本地 verification skill 的 doctor-02 命令和输出真实存在；skill-proof只声明doctor旅程，范围恰当。

| 问题 | 严重程度 | 位置 / run ID | 影响 | 修改要求 / 通过条件 |
|---|---|---|---|---|
| 尚无冻结Pythia逐token与加载峰值 | MAJOR，未满足 | 权重下载中；无真实smoke | CUDA矩阵和CPU tiny不证明目标模型容量/正确性 | 完成同模型AR/k4/HF动态smoke、实际加载峰值、重置和异常恢复，再送审 |
| EOS检查与剩余1token重合 | MAJOR，部分覆盖 | scripts/verify_hf_tiny.py forced-eos；tiny-hf/result.json trace draft_tokens=0 | 尚未验证EOS位于已接受候选内时提前截断 | 增加预算大于1的CPU受控EOS诊断，保留实际候选长度/接受和输出证据；不能把现有检查称完整EOS覆盖 |
| 低RAM下加载路径改变 | MAJOR，待运行 | runner.py device_map cuda:0；doctor-01可用RAM约2.33GB；新增accelerate | 降低CPU副本是合理方案，但未证明无offload/meta或dtype偏离 | 记录变更理由/accelerate版本，实际参数device/dtype分布、峰值；不能以静态推断加载一定成功 |
| 当前快照后还会修改代码 | MAJOR，冻结待完成 | gate2-runtime-progress-manifest | 早期CPU通过不能自动覆盖后续代码 | 校准前提交最终代码/config/data/hash；按变化复跑受影响验证 |

此次结论为**当前证据不足**，继续允许环境准备和正确性诊断，仍未放行校准/性能pilot。首次tiny脚本因numpy bool序列化失败与修复后的成功日志均保留，前者不能被抹去，后者也不能升级为完整模型结果。

## EOS后续复查

A 补充 tiny-hf-03 后，C 读取新增 LogitsProcessor 受控案例，并用项目解释器独立 CPU 复跑到 `docs/reviews/v3/independent-tiny-hf-03/`，exit0。预算8下候选为 [36,63]，最终提交也为 [36,63]，与AR一致且没有补发EOS后的token；上游num_matches记录为1（EOS终止处理使其不宜直接理解成所有最终提交token数）。6项检查均通过。EOS覆盖问题在这个CPU语义诊断范围内关闭。

最新 runner 已静态加入逐参数CUDA/FP16断言及placement、host memory、CUDA峰值记录；accelerate后的pip check无破损依赖。尚无真实Pythia运行，加载风险仍未关闭。绑定追加快照 `gate2-tiny-eos-recheck-manifest.json`，整体关口2仍为**当前证据不足**。
