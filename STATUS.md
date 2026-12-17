# 当前状态：v3.6（统一FP32）测试内正确性通过，pilot完成；未建立稳定加速证据

更新：2026-12-06（Asia/Shanghai），仅完善论文数学解释、复算现有日志和PDF交付，无新模型实验。v3.5停止记录保存在 docs/history/status-v35-stopped-20261130.md，v3.5 run 原样保留、未续写。

## 根因诊断（只用已暴露的O-S-P1）
- 记录重放，复现了原始记录中1469与7016两个logit值（原记录只存top5；脚本未写assert）：evidence/verification/v36-shape-cache-20261129T163022304419Z（脚本 scripts/diagnose_v36_shape_cache.py；日志 logs/v36-shape-cache-0[1-3].log，前两次因cache.crop API用法失败）。只改形状（AR cache+q5）→1469；只改cache历史（k4 cache+q1）→14.0/14.0平局→1469；两者同时变化→7016。AR与k4两种cache在第1层起从位置0就出现差异；归因于预填充长度q36/q32是推断，未单独隔离。
- 同一AR FP16隐状态用FP32 lm_head：7016领先0.00125，小于FP16在14附近的半刻度；FP32整模型无cache的margin为6.4e-5（7016）。FP16下AR的1469同样是平局按最小下标选出的。
- FP32实测margin为6.389617919921875e-5，即14附近67个FP32间隔；没有建立完整路径误差上界，旧约1e-5说法不是证明过的翻转阈值。v3.6参照输出（FP32 AR）第12 token为7016，而v3.5 FP16 AR为1469。
- 限定表述：诊断与近平局附近、依赖执行路径的有限精度效应相符，未定位唯一算术原因或证明单一kernel错误。FP32不保证一般输入逐位一致；14附近FP16/FP32相邻表示间隔之比为2^13，不能当作整个网络误差之比。

## v3.6（协议 docs/plans/2026-11-30-protocol-v3.6-fp32.md，写于校准前）
- 唯一改动：两模型、全部方法统一FP32权重/KV/激活，TF32关闭；其余（模型、数据、k4、HF动态、GLOBAL/BUCKET、exact验收、guard、停止规则）不变。代码：runner.py DTYPE/PROTOCOL，attention_fp32.install(dtype)。code_hash 2b65c52ed061e9b0fe801cfae13a8a3eb4dbc27767f5ff8b3336ccd68eb42703。
- 验证：回归 RED evidence/verification/v36-regression-red-01（v3.5 exit1）→ GREEN v36-regression-green-01（exit0）；CPU cpu-v36-01 exit0；smoke-v36-02 6/6 true（smoke-v36-01被PowerShell包装器stderr中止，保留）。
- 冻结 evidence/freezes/pilot-20261129T163442483778Z（校准前）。
- 校准 results/pilot-v36-calibration-01：16/16 exact，GLOBAL/BUCKET全选AR且uncertain。
- 观察 results/pilot-v36-observation-01：80/80，无错误，5方法×2重复逐ID一致。严格分析 results/pilot-v36-analysis-01 exit0，审计“all checks passed”。

## 结果（描述性，8来源×2技术重复，无推断统计）
| 方法 | AR/方法 平均来源中位延迟比 | 慢于AR来源数 | 不含O-S-P1 |
|---|---:|---:|---:|
| FIXED_K4 | 1.011 | 3/8 | 0.990 |
| HF_DYNAMIC | 0.990 | 3/8 | 0.984 |
| GLOBAL（16/16回退AR） | 1.001 | 5/8 | 1.001 |
| BUCKET（16/16回退AR） | 0.997 | 7/8 | 0.996 |
- 逐来源AR/k4比值：O-S-P1 1.19，O-S-C1 0.80，O-S-F1 1.43，O-S-P2 1.04，O-L-P1 0.78，O-L-C1 1.28，O-L-F1 1.35，O-L-P2 0.74；HF动态0.54–1.70。按“逐来源比值取均值”计算则k4为1.076、HF为1.119，两种汇总方式给出的方向不同，所以不下一般的加速/无加速结论。
- GLOBAL/BUCKET全部回退AR，约1.00的比值包含计时变化和控制路径开销，现有设计没有分离其贡献，不代表策略与AR等价；对固定k4没有正的点节省。两个汇总量的方向差异来自权重与估计对象，不能单凭方向差异认定噪声。
- 结论：v3.6下这8个来源没有出现翻转（exact通过，这不是一般正确性证明），但原加速目标没有得到稳定证据。FP32改变了内存/速度权衡，结果不外推到FP16/BF16；固定k4不是最佳固定k；O-S-P1已暴露；没有正式holdout。

## 账本与边界
- GPU累计约454.9s/2700s（29条，其中smoke-v36-01中止的那条按20s上限估计）。第一次shape-cache失败的证据目录（v36-shape-cache-20261129T162933942911Z）已被删除；对应日志logs/v36-shape-cache-01.log和账本条目保留。attention_fp32.py的BACKEND_ID仍是_v2，以其sha256为准。无云端费用，无对外发布。
- 独立审查：docs/reviews/v3/gate-v36-review.md（一个审查agent，只读核查）。
- 论文/PDF已更新为v3.6：docs/manuscript/engineering-case-study-{en,zh}.md，output/pdf/specdecode-engineering-case-study-{en,zh}.pdf（生成器scripts/build_case_report_v36.py，manifest results/pilot-v36-report/artifact-manifest.json，PDF QA evidence/verification/report-pdf-qa）；v3.5版已归档。用户学习验收未完成，代码由AI协助。

## 完整论文与申请补充材料（2026-11-30初版；12-06数学修订）
- 完整英文技术论文：`docs/manuscript/specdecode-full-paper-en.md`；排版源：`docs/manuscript/specdecode-full-paper-en.tex`；当前 12 页 PDF：`output/pdf/specdecode-full-paper-en.pdf`。原9页版与对应文稿、QA和manifest保留在`docs/history/paper-pre-math-20261206/`。
- 论文包含统一格式的 4 张图和 3 个表；图表生成脚本为 `scripts/build_full_paper_assets.py`，输出在 `results/full-paper-assets/`。
- 独立引用审查：`docs/reviews/acceptance/full-paper-citation-verification-20261130.md`。首轮发现并修复动态策略引用混合、Nightjar 作者、BUCKET 既有性归因、FP32 归因和版本化 URL；最终复审结论为“通过”。
- PDF QA：`evidence/verification/full-paper-pdf-qa/qa.json`，当前12/12页已实际渲染并逐页检查公式、图表、编号与参考文献，无裁切、重叠、乱码或Overfull；记录当前PDF哈希。本次验收没有沿用旧9页版的排版结论。
- 给中介老师的中文补充材料：`docs/application/consultant-research-report-zh-20261130.md`，含可直接发送短信、论文选择与阅读层级、工程与实验过程、数据/图表解释、局限、贡献和 AI 协作边界。
- 完整论文证据映射与结构蓝图：`docs/manuscript/full-paper-evidence-map.md`、`docs/manuscript/full-paper-blueprint.md`；最终 artifact manifest：`results/full-paper-assets/full-paper-artifact-manifest.json`。
- 论文仍定位为探索性技术报告，不是正式投稿版本；用户三项学习验收仍未完成，不将 AI 协助实现写成已独立掌握。

## 数学与统计修订验收（2026-12-06）
- 12组编号公式嵌入英文方法、诊断、结果与讨论；中文报告同步补充接受/拒绝、成本平衡、校准规则、指标和权重、重复波动、margin/ULP、回本条件及真实算例。
- 原始日志CPU复算：`scripts/recompute_paper_math_20261206.py`，`results/paper-math-20261206/`；25个输入hash，16条校准和80条观察，原summary的全部方法字段、配对比较和回本数字复现通过。最终两稿hash复查见audit.md第7节。
- 独立公式与引用审查：`docs/reviews/acceptance/math-citation-review-20261206.md`；首轮有条件通过，修正round-to-nearest假设、全AR差异归因和数值根因强度后，最终两稿复审通过。不是外部同行评议，也不替代GPU验证。
- 新增解释不改变原图、原始结果、协议或代码冻结；无CI、p值、bootstrap、等价性检验、最优k搜索或新holdout。17,916请求只是GLOBAL/AR描述性回本点除法，没有可靠回本保证。
- 构建与验收：`scripts/build_math_revision_pdf.py`、`scripts/inspect_full_paper_pdf.py`、`scripts/verify_full_paper.py`；变更原因、证据映射与重建命令见`docs/manuscript/math-revision-log-20261206.md`。
- 最终交付验证已实际执行并通过：26项产物，25个输入hash保持一致，4张原图和原summary内容未变；当前产物hash见`results/full-paper-assets/full-paper-artifact-manifest.json`。

## 中文文书老师素材PDF（2026-12-06）
- 新交付：`output/pdf/consultant-research-dossier-zh.pdf`，19页；可编辑源稿`docs/application/consultant-research-dossier-zh.md`与`.tex`。按用户批注简写整体背景/文献，重点展开研究设计、公式统计、工程失败诊断及文书素材，含随附件发送短信。
- 5张中文图、6个表、12组编号公式、12条参考资料；新增架构示意，其余图从既有数据重绘，未新增GPU或模型实验。
- 正文独立审查：`docs/reviews/acceptance/consultant-zh-dossier-review-20261206.md`，最终hash绑定通过；图资产与数学检查在`results/consultant-zh-assets/manifest.json`，最终PDF视觉检查在`evidence/verification/consultant-zh-pdf-qa/qa.json`。
- 实际执行`verify_consultant_zh_pdf.py`通过47项产物核验，全部字体嵌入、无缺字/超宽；旧中英文母稿、英文PDF、原图与原始记录保持不变。交付清单`results/consultant-zh-assets/dossier-artifact-manifest.json`。
- 个人学习验收仍未完成；AI协作及独立审查边界在正文明确，没有向老师发送或对外发布。排版宏包仅加入项目`.cache/texmf`，没有修改全局Python或系统TeX配置。

## 第一人称交付版《infra0简介》（2026-12-06）
- 按用户要求另存 `output/pdf/infra0简介.pdf`，19页；源稿为 `docs/application/infra0简介.md` 与 `.tex`。调整为庞博第一人称项目自述，保留 AI 实施和个人验收未完成的边界。
- 原中文报告及 PDF 保留；全部公式、数字结果、图表数据、图注与参考资料核验一致。本次无新 GPU 实验，无新的独立科研复审；已完成口吻改写检查与 PDF 视觉检查。
- 微信草稿：`docs/application/infra0简介-微信消息.md`。六个列举专业的官方依据及匹配限度：`results/infra0-intro/programme-fit-evidence.md`。没有向老师发送。
- 实际执行 `scripts/verify_infra0_pdf.py` 通过；19页全部渲染检查，重点放大第7、11、16页，全部字体嵌入，无缺字/超宽警告。47项产物哈希及范围见 `results/infra0-intro/manifest.json`。构建命令沿用项目环境：`.venv/Scripts/python.exe -I scripts/build_infra0_pdf.py`；重建后须重新检查渲染并绑定新哈希。
