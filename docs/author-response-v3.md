# A作者回应（不构成独立审核结论）

## 关口1

- D1决策规则：保留原v3，新增v3.1；明确重复/合并cost、逐来源符号一致、5%工程阈值与invalid停止。未接触校准/观察性能。
- D2成本：共享acquisition分列；GLOBAL/BUCKET fit独立计时；校准专属warmup+序列化做inclusive sensitivity；负增量成本不输出负回本数。
- 主比较与统计单位：固定8观察来源、2技术重复，以来源中位数为单位；pilot不宣称显著性或可靠回本上界。
- C后续独立结论见docs/reviews/v3/gate1-recheck.md；A不自批。

## 关口2预检查修复

- 非有限耗时、额外repeat/method、缺失/重复、零输出、token长度不符：policy.fit_pool拒绝，CPU测试包含这些路径。
- 来源收益从平局到正/负：作为符号不一致返回AR/uncertain，不能绕过稳定规则。
- warmup错误/输出不同：写warmup并停止。校准/观察同源跨方法与跨repeat均对比token IDs。
- 成本：分别记录GLOBAL/BUCKET fit时间；policy序列化另存serialization.json，分析脚本纳入inclusive。
- 错误追溯：运行前session/config、逐行JSONL、逐次progress，异常failure-status和traceback；input_setup异常有failure_phase。
- 累计预算：所有GPU命令共用evidence/runtime/gpu-budget.json，合计45分钟，不能每命令重新开始预算。
- 模型配置：每请求前后deepcopy重置双模型，HF动态20/.4保留原类；fixed4/0，单精度；真实诊断待GPU环境完成。
- 可观察验证：CPU7组、真实CLI help/非法命令和fresh-process JSON重新加载通过，evidence/verification/cpu。CUDA/model/verification旅程尚待完成，不声称关口2通过。

## v3.2运行时修订

因官方2.9.1大文件下载缓慢，在性能数据未接触时申请使用本机已有2.8.0cu126展开wheel。C已对精确源与逐文件核验要求条件通过。协议独立保留；不使用旧项目结果，不修改外部环境。复制/导入/实际CUDA证据须完成后追加，不能用文档审查代替。

## 2026-11-30 最终实际回应

- 环境核验已完成：torch11512文件逐项核验、项目内import/pip check、实际CUDA/模型加载；不继承旧项目研究结果。
- C指出旧smoke预算8但仅EOS1且非有限。接受此问题，撤销该正确性结论，保存失败并新增raw-logit guard。
- v3.4融合缩放局部通过但draft scaled score超half，保留失败；v3.5明确混合attention、二值mask契约、所有方法共享guard且初始化计时。独立FP64算子参考、真实cache、多token、同路径注入恢复、自然CLI边界通过后，C关口2仅有条件允许pilot。
- C校准checkpoint核验16行/成本/冻结/全AR策略；没有更改阈值或样本。
- 第一个观察块发现FIXED_K4第12token与AR不一致。依协议立即停止，保留5行与failure-status，75请求未运行。分析器真实拒绝，仅生成run-audit；没有性能图或收益结论。
- 仅已暴露O-S-P1诊断保存三个同前缀logit向量。C独立复算支持near-tie差异事实；接受“shape/cache历史一起变化，未唯一定位根因”的限制。没有放宽exact门，不再执行其他七观察源。
- 当前关口3“需要修改”适用于性能研究；稿件是停止的探索工程个案，文稿审查另行绑定。用户学习未验收；中介材料明确AI协作与未发送。

以上为A作者回应，不替代C复查，不把修复或失败报告自评为独立通过。
