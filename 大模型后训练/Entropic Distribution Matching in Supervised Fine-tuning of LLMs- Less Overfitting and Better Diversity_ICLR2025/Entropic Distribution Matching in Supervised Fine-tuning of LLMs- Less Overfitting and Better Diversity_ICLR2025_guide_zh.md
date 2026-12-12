# Entropic Distribution Matching in Supervised Fine-tuning of LLMs: Less Overfitting and Better Diversity｜中文导读

[论文原文](https://arxiv.org/abs/2408.16673v1) · [完整阅读报告](Entropic%20Distribution%20Matching%20in%20Supervised%20Fine-tuning%20of%20LLMs-%20Less%20Overfitting%20and%20Better%20Diversity_ICLR2025.md)

## 这篇在问什么

同一条指令可能有多种正确回答，但监督微调通常只看得到一条示范。交叉熵不断强化这条路径，会不会压低模型本来能生成的其他好答案？论文用 GEM 改训练目标，检验能否在学会指令的同时保留候选空间。

## 建议阅读顺序

1. **先看图 1 和 §4.1。** 对照普通交叉熵与分布匹配如何看待未被标注的候选，理解作者为什么引入熵正则。重点不是把分布一律拉平，而是如何决定哪些候选值得保留。
2. **再看 §4.2 和算法 1–2。** 追踪辅助分布怎么从当前模型构造、哪里停止梯度、序列目标怎样近似成逐 token 更新。最后用附录 C 区分 GEM 与直接给交叉熵加熵奖励。
3. **用表 2、图 7、表 6/9 读结果。** 分别核对创作多样性、验证困惑度与代码候选成功率；单次与多候选表现应分开看，不要用一个 pass@k 概括两者。

## 实践判断

复现时建议固定预训练模型、数据、解码参数和候选预算，至少对照 CE 与 CE+Entropy，同时记录单次正确率及候选差异。v1 的增益更多出现在多候选设置，不能当成单次推理必然变强；本导读跟随仓库的 v1 版本，不混入后续会议版数字。
