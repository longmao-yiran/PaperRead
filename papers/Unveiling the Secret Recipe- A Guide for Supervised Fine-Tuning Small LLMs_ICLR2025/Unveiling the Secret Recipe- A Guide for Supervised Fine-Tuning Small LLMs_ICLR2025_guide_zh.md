# Unveiling the Secret Recipe: A Guide for Supervised Fine-Tuning Small LLMs｜中文导读

[论文原文](https://proceedings.iclr.cc/paper_files/paper/2025/file/b6e2c96bc4702f761d7d108d6e31930f-Paper-Conference.pdf) · [完整阅读报告](Unveiling%20the%20Secret%20Recipe-%20A%20Guide%20for%20Supervised%20Fine-Tuning%20Small%20LLMs_ICLR2025.md)

## 这篇在问什么

对已经预训练的小型 LLM 做 SFT，复杂课程、很大的有效 batch、学习率预热和衰减各自值不值得？论文围绕 3B–7B 模型做训练配方对照，没有更换模型架构或交叉熵。

## 建议阅读顺序

1. **§2.2、表 2 与图 3–6：**先看知识和技能样本混训，再看按类别或答案长度分阶段。除了最终分数，也比较看到多少样本才达到可用效果。
2. **§2.3、表 3 与图 7–8：**分清 micro-batch、累积步数和有效 batch。大 batch 充分训练时的峰值较高，不等价于固定样本或固定计算量下更好。
3. **表 4、图 9/13，接着看跨模型实验。** 把恒定学习率、余弦衰减和预热视为可单独测试的开关；不同配方整套比较，不能独立归因到某一种调度或优化器。

## 实践判断

资源紧时可从混合数据与保守学习率起步，在相同 token 预算内测试两个 batch 和两种调度。保留基础模型作为对照并单列退化任务。论文中的无预热和恒定学习率是候选设定，不应直接当作跨模型默认值。
