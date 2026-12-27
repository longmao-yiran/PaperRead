# PixelDiT 简要总结

## 核心创新点

在 RGB 像素空间直接进行流匹配生成，不需要 VAE。每步先用粗 patch DiT 建立全局语义，再通过 Pixel-wise AdaLN 对齐逐像素更新。PiT 的 PTC 将一块内密集像素特征临时压缩为单个 token、全局注意力后展开，原像素特征走残差旁路；整个采样状态不被压缩。

## 主要实验结论

ImageNet 256²/512² gFID 1.61/1.81；1.3B T2I 原生 1024² GenEval 0.74、DPG-Bench 83.5。固定 80 epochs 下 PTC + patch-wise AdaLN gFID 3.50，逐像素调制为 2.36；局部编辑框外 MSE 约为 FLUX 的 1/6。属于单次前向的计算优化，论文默认文生图 25 步而非真正四步蒸馏，也未验证原生 4K 或 RAW 恢复。
