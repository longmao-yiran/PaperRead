# TEASR 简要总结

## 核心创新点是什么

TEASR 在同一个条件 Diffusion Transformer 内构造真实轨迹与伪轨迹，并以二者速度差完成 Self-Adversarial Distillation，不需要外部教师或判别器。它还提出：用 DTC 将当前噪声时间和目标时间分别输入噪声/条件分支；用 TAR 按时间步权重强化低噪声阶段的可靠校正。由此，一个模型同时支持单步、少步和多步真实图像超分。

## 主要实验结论或研究结论是什么

TEASR 在 RealSR 上取得 LPIPS 0.2542、FID 103.97，在 DRealSR 与 DIV2K-Val 上的 PSNR/SSIM 超过 OSEDiff，同时训练只维护一个模型。DTC 主要改善结构保真，TAR 主要减少棋盘格伪影并提升无参考感知指标。增加采样步数通常带来更自然的主观细节，但全参考指标与 FID 并不随步数单调改善；实际使用应按保真、感知质量和延迟需求选择步数。
