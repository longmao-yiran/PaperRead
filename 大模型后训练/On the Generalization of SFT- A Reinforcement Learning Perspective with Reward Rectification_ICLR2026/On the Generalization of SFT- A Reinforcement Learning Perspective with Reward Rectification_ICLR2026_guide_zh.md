# On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification｜中文导读

[论文原文](https://arxiv.org/abs/2508.05629) · [完整阅读报告](On%20the%20Generalization%20of%20SFT-%20A%20Reinforcement%20Learning%20Perspective%20with%20Reward%20Rectification_ICLR2026.md)

## 这篇在问什么

模型越不相信某个正确的示范 token，标准交叉熵越会试图提高它的概率。但它可能是对完成任务很重要的新信息，也可能只是某条示范的特殊表达。DFT 试着减弱这部分更新，观察推理泛化与知识吸收会出现什么取舍。

## 建议阅读顺序

1. **原文 §3.1–3.2：**先看作者如何用固定示范和指示奖励，把 SFT 的梯度写成带逆概率权重的形式。区分这套解释与实际在线 RL：训练时依然使用给定数据，并不采样新答案来打分。
2. **§3.3、§4.6 和附录 A.3：**把推导中的句子级修正与实际 token 级做法分开。实现是在目标 token 的交叉熵上乘当前模型给它的概率，并对权重停梯度；这不是按整个回答统一缩放。
3. **表 1、图 2 和事实知识实验：**同时看数学平均提升、目标 token 的概率分布和 Natural Questions 反例。后者说明置信度低不等于示范噪声。

## 实践判断

优先拿已有一定能力基础的数学或代码任务做小对照，同时留出专门的新知识测试。记录不同目标概率区间的损失和更新；若只验推理 benchmark，可能漏掉模型一直没有学会的陌生事实。
