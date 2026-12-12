# Diffusion-4K｜中文导读

[论文原文](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Diffusion-4K_Ultra-High-Resolution_Image_Synthesis_with_Latent_Diffusion_Models_CVPR_2025_paper.pdf) · [完整阅读报告](Diffusion-4K-%20Ultra-High-Resolution%20Image%20Synthesis%20with%20Latent%20Diffusion%20Models_CVPR2025.md)

## 先抓住问题
文生图的长宽从约 1K 拉到 4K 时，潜空间要处理更多位置，显存与计算量大涨；把结果缩小再跑常用指标，又可能看不见细纹理。读这篇时，把「生成得动」和「局部经得起放大」当成两个问题。

## 建议阅读顺序
1. **先看 §3.1 的 Aesthetic-4K。** 核对训练图像与评估子集，再分开看整体质量、文本一致性和局部纹理的指标。GLCM 和 JPEG 压缩比只是纹理代理，对锐化和噪声也可能敏感。
2. **读 §3.2 的 Partitioned VAE。** 把空间压缩倍率由 8 调到 16，同一输出网格的潜位置约减为四分之一。对照 VAE 重建与表 5 的显存、每步耗时，确认收益在哪个阶段。
3. **读小波潜空间微调，再看表 7–8。** 训练时先由模型速度还原干净潜变量估计，再算 Haar 子带误差。2K 主指标与 4K 消融分别解读，不要混用。

## 阅读边界
若使用完整正交 Haar 分解、等权聚合所有子带的平方误差，误差与原潜空间 MSE 等价，不等于给高频加权。要验证小波机制，需控制数据、目标参数化和训练预算；做 4K 产品评测还应加原尺寸盲评与完整耗时。
