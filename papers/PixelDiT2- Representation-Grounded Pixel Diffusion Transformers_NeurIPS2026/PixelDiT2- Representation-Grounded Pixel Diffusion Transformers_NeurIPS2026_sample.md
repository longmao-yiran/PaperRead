# 简要总结

## 核心创新点

- 单 patch RGB 扩散主干结合冻结 DINOv3 与时间条件 Pg；通过 Spatial AdaLN 在各层注入逐 patch 视觉表征，保留 RGB 扩散空间。
- 独立 grounding/class dropout 建立匹配 CFG 的空条件；推理期 grounding 与训练期 REPA 互补。

## 主要实验结论

- ImageNet 256/512 在 600/680 epoch 达到 FID 1.46/1.48。512 的 200 epoch FID 1.78 已低于 PixelDiT 的 850 epoch 1.81；这是 epoch 对比而非实际加速。
- Spatial AdaLN、冻结 DINO 与时间条件 Pg 在受控消融中更优。没有验证 2K/4K 或真正 1–4 步蒸馏。
