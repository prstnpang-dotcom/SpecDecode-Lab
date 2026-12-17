# 学习路线：能独立解释，才算完成

这份路线服务于实际代码与实验。今晚只学第1–3步必需内容；完整阶段再补统计分析与文献差异。

## 1. 手算一轮投机解码，20分钟

假设目标模型在同一前缀下greedy输出应为 `A B X Y`，草稿先提出 `A B C`。目标并行验证后，前两个一致，第三个不同，因此提交 `A B X`；草稿中的C及后续缓存不可作为已经确认的内容保留。下一轮从 `... A B X` 开始。

练习：草稿第一个就错会提交几个token？三个都对时为何有机会多提交一个目标token？如果第二个token是EOS，为什么不能按常规公式盲目多提交一个？写答案并用受控测试对照。

核心区分：草稿只建议；目标决定最终序列。首版greedy可用逐token等价验证；随机采样需要另一套分布保持推导。

## 2. 手算速度模型，20分钟

简化假设：每个draft token成本d，验证k个草稿的成本v(k)，控制成本c，平均每轮实际提交a(k)个token；单位输出成本约为 `(k*d+v(k)+c)/a(k)`。普通解码单位成本记t。

例：d=1ms，v(4)=8ms，c=1ms，a(4)=3，则约4.33ms/token；若普通解码是5ms/token，有理论空间。若控制成本升到4ms，则约5.33ms/token，接受情况相同却变慢。

以上全是假想手算数字，不是4060测量结果。你需要指出：v未必恒定、接受并非独立同分布、prefill和EOS不一定符合稳态、CPU/GPU异步也使时间不能随便相加。

## 3. 沿源码画状态，40–60分钟

阅读项目固定版本 `evidence/upstream/candidate_generator.py` 和 `generation_utils.py` 的相关函数，画出：选择k → 草稿 → 目标验证 → 截断/提交 → cache裁剪 → 策略反馈。

完成四个问题：为何k=0仍不等于普通AR路径？为什么首版不允许0后重入？为什么直接subclass可能破坏HF动态基线？为何用模型输出层大小不能代替tokenizer映射核对？

## 4. 读论文时带着问题

- [Leviathan ICML2023](https://proceedings.mlr.press/v202/leviathan23a.html)：读§2和速度模型；标出分布保持与wall-clock假设。
- [BanditSpec ICML2025](https://proceedings.mlr.press/v267/hou25h.html)：读长度选择实验；解释γ=0、探索代价与本项目简化UCB的差异。
- [Nightjar v5](https://arxiv.org/abs/2512.22420v5)：读关闭/重启、cache和反馈问题；说明为何多请求结论不能直接迁移到本项目。
- [Learning to Draft ICLR2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/34345e243156da67605d4b63d71c8d98-Abstract-Conference.html)：理解优化接受长度与优化实际吞吐的区别；今晚不训练RL策略。

阅读记录用“读过摘要/读过指定章节/完整阅读/运行复现”分别标记。下载PDF不算已读，理解方法不算已复现。

## 5. 实验与口头验收

解释为什么不能用每轮吞吐的简单平均当整段吞吐；为什么12条pilot提示不能宣称稳健性；为什么对同一提示计时五遍仍不是五条独立数据；为什么只能在开发集选固定k。

交付一份自己的 `docs/research/my-explanation.md`：用自己的话解释实现和一个失败例子，附亲自改动的代码位置。AI可以协助生成代码和检查，但你应能修改阈值、添加边界测试、解释结果改变。这个文件未来由学习过程产生，本轮不代写你的理解证明。
