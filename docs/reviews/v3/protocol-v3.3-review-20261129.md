# v3.3 解释与成本记账审查

2026-11-29，C。结论：**通过**这份预性能阶段的口径澄清。只批准协议解释，不批准实际模型实现或性能结果。

绑定 `docs/plans/2026-11-29-protocol-v3.3-accounting.md` SHA256 `9c0883dcd65bc34fd9b4291e3a06ecd63ded77143fe0f7e5af71c1080c2c618c`。v3/v3.1/v3.2保留；未接触校准或观察性能结果。

| 问题 | 严重程度 | 依据与影响 | 通过条件 / 状态 |
|---|---|---|---|
| 计时名称超出实际边界 | MAJOR（解释） | 明确warm generation+selection，排除输入搬运/config reset等，不再称完整服务端到端 | 与现有计时代码边界一致，已关闭 |
| common fit开销漏记 | MINOR（成本） | 两种假设部署均支付共同acquisition和shared fit一次，各自加专用fit；两者增量不重复收取共成本 | 与已独立验证分析源码一致，已关闭 |
| distinct误称独立抽样来源 | MINOR（推断） | 明确合成来源不能假定部署总体随机抽样，重复不增统计单位 | 已关闭；正式测试仍另审 |
| 成本或血缘错误后继续结论 | MAJOR | 失败只出audit，不画性能图；回本依旧无可靠有限上界 | validator的16个CPU fixture独立复跑通过；真实原始数据仍待关口3 |

本轮另发现并留存：前次watcher虽然经过静态审查，运行时仍因未设置当前进程sys.path而失败。这是审查漏检的工程问题，不是GPU不足。修订hash `4f4c52f3cf231bc2c3043449743cdad1b7617d84a7e46a98c47fe1e8dccc48e5` 增加当前sys.path后，新attempt `setup-20261129T130541846589Z` 已实际完成CPU检查和doctor，进入真实模型smoke；以其最终原始结果决定关口2，不能沿用静态通过代替。
