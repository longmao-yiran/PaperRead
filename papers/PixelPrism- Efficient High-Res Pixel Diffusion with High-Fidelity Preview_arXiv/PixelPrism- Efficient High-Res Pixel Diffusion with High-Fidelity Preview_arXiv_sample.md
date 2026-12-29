# 简要总结

## 核心创新点

- 使用平均池化白噪声推导高低分辨率的流匹配时间映射；低分基础模型先训练并冻结，高分 Prism 仅学习残差细节。
- 高分支每步读取低分最后层语义 token 和自身 noisy RGB，输出 RGB 残差与低分 clean estimate 上采样相加，支持缓存预览轨迹后再细化。

## 主要实验结论

- DeCo 512→1K 为1.89s/36.99dB，相较3.90s native fine-tuning约2.1倍；PixelDiT 1K→2K为9.79s/39.81dB；PRX-Pixel 1K→4K为160.42s/38.85dB，相较失败的直接外推约7.3倍。
- 4×4 element 在细节和速度间折中；时间匹配、语义 tokens、相关噪声和 LR blur 有消融支持；仅运行最后7步的 Prism 仍非全链路7步或4步蒸馏。
