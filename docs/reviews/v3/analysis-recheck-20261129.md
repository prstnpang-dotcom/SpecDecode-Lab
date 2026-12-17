# 分析入口第二轮复查

日期：2026-11-29。C 独立审查。结论：**有条件通过**分析工程准入；不是实际结果审查通过，不放行关口2。

绑定：validate_pilot.py SHA256 `2d90aa7e5adbf3ab97bc0503c59176814a3fc3ec55dbb01b65f9fa1f1f845128`；analyze_pilot.py SHA256 `aa874f111870f0a5bf506e44799c6ba2dad203122d2ba5eb271c71dc04451b78`。

C 直接读取修订源码，并在审查目录临时fixture内独立复跑16个输入/血缘/失败/成本检查，全部符合期望，未生成任何图表。证据 `independent-analysis-guards-20261129.json`。另外再次独立构造负acquisition及截断failure.json，前者被拒绝，后者被拒绝且audit仍保留，见 `independent-analysis-negative-probes-20261129.json`。

| 原问题 | 严重程度 | 修订依据 / 状态 | 通过条件 |
|---|---|---|---|
| 负值/非有限成本可通过 | MAJOR | 非负有限检查覆盖cost/fit/serialization及metadata；总fit不少于分项；cost与metadata相符；acquisition不少于被包含计时；独立反例已关闭 | 真实原始校准记录仍需在关口3重算 |
| 截断失败文件使audit丢失 | MAJOR | failure文件JSON错误被写为parse_error，审计后拒绝性能分析；独立反例已关闭 | 实际故障若出现，保留原件和audit |
| 数据/config/校准策略血缘 | MAJOR | manifest SHA、config指纹、成员及长度、16/80行、输出IDs、路由与校准重拟合校验均保留 | 真实run需通过同一validator，不许删失败后构造成功报告 |
| 主比较、独立性措辞、成本漏项 | 分析口径 | BUCKET/GLOBAL显式比值与逐repeat符号，distinct synthetic sources；共有fit bookkeeping计入两种假设部署一次 | 两次技术重复不增样本量；不宣称概率抽样独立或可靠回本上界 |

新增共有fit bookkeeping为total_fit减两策略专用fit，补足已有“acquisition+fit”口径；BUCKET/GLOBAL增量仍只比较专用fit差。尚无校准/观察性能结果被用于该修订。

范围限制：以上为人工构造fixture及代码分析正确性证据。待真实Pythia关口2、pilot执行后，关口3还必须核对实际原始JSONL、来源/时序、失败、图表和结论；目前没有速度发现或回本数字可认可。
