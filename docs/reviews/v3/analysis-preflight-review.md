# 分析入口静态审查

2026-11-28，C。结论：**需要修改**。尚无真实Pythia性能结果，以下不阻断下载或正确性诊断；未关闭前不形成性能材料。

绑定 `scripts/analyze_pilot.py` SHA256 `819fc5ed31f6f15ea248668fcc18e228faa864fcb8466c46c2d40ac3c25bdf5a`。

| 问题 | 严重程度 | 位置 | 影响 | 修改要求 / 通过条件 |
|---|---|---|---|---|
| 当前manifest未绑定真实输入hash | MAJOR | scripts/analyze_pilot.py 第14、27、29行 | rows与policy可自洽，但报告附上另一份当前manifest | 当前/冻结manifest SHA必须等于policy、metadata及每row data_hash；验证来源集合、角色、长度与token IDs；快照输入用于重现 |
| metadata/config及校准来源未完整复核 | MAJOR | 第14、27、29行 | 原始校准hash不等于策略由这些数据拟合；meta读取未使用 | 配置指纹与meta校验，校准完整16行、原始run IDs与策略共享关系验证；CPU重算GLOBAL/BUCKET选择（忽略测量fit时间） |
| token数量未等于实际IDs长度 | MAJOR | 第24行 | 数量字段损坏可虚增吞吐 | output_tokens==len(output_ids)，并保留跨方法/重复完全一致检查 |
| 失败请求数在成功分支必为0 | MAJOR | 第24、34行 | 不完整或失败run仅抛错，不能输出诚实失败分母和未运行数 | 单独失败/中止审计路径，保留已完成/实际失败/未运行/停止原因；中止run不画性能图、不删失败后比较 |
| independent sources措辞过强 | MINOR | 第29行scope | 8条AI合成文本不同，不证明概率抽样或统计独立 | 改为distinct sources，保留2次技术重复、不声称独立随机样本 |
| 主比较与排名反转未显式汇总 | MAJOR（分析口径） | 第32–34、42–43行 | 绝对重复范围无法区分同来源两次的排名是否一致 | 主BUCKET/GLOBAL完整请求延迟比及配对差；每source/repeat符号与反转标识，不能以重复计时增加样本量 |

现有回本计算方向基本符合v3.1：同源中位数后等权平均节省、相同校准acquisition、各自fit、warmup/serialization敏感性、非正节省无回本及正节省上界未知。没有从这些静态公式推导任何实测收益。

## 第一轮修订复核

修订分析脚本 `cbd2c7d7a1ef150fbf218201425b38385094be449871ac588fb327c0642a3155`；新增 validator `cb4013db0b92395f3bd6bc057bd55522ad98cdbb4031b82a98c3a4fcea293b6a`。

C 已实际独立复跑 A 的11个临时fixture，符合预期且未生成图；记录 `independent-analysis-guards.json`。manifest/config/raw/meta绑定、16/80行完整成员、token计数、校准run IDs/重拟合、路由重算已经加入。主BUCKET/GLOBAL比值、逐来源重复差值/符号/反转及distinct sources措辞已加入。普通缺行、失败行、坏JSONL会保留失败audit，不能继续图表。

仍需修改两项，均由C额外实际反例证实，见 `independent-analysis-negative-probes.json`：

| 问题 | 严重程度 | 证据 | 影响 | 通过条件 |
|---|---|---|---|---|
| 校准成本未验证 | MAJOR | negative_calibration_cost：acquisition=-1仍accepted | 负值/NaN成本可生成无意义或虚假回本 | policy.cost、fit_seconds、serialization有限非负；校准acquisition/warmup与cal metadata一致；原始计时和acquisition边界合理 |
| 失败文件本身损坏时未留audit | MAJOR（故障留痕） | truncated_failure_file：reject但audit_preserved=false | 崩溃造成的截断failure.json反而使失败汇总消失 | audit_run记录failure文件解析错误，仍写terminal run-audit并拒绝图表 |

当前分析入口结论仍为**需要修改**。这些检查只验收CPU分析工程，不能代替关口2真实模型正确性或关口3实际结果审查。
