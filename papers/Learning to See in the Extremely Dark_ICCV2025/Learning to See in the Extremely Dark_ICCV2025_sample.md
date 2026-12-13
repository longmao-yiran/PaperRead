# Learning to See in the Extremely Dark：简要总结

## 核心创新点是什么

提出 SIED 极暗 RAW 数据集与 paired-to-paired 合成流程，在三档最低 0.0001 lux 的照度下，结合实验室标定、真实低照度图像对和泊松/高斯/暗帧噪声得到高质量配对数据；提出 AICM 从输入 RAW 潜特征自适应预测曝光校正，并以该条件驱动潜空间扩散完成 RAW 到正常光 sRGB 的恢复；颜色直方图一致性损失用于减少全局偏色。

## 主要实验结论或研究结论是什么

在 SIED 的 Canon、Sony 全部三档照度上，方法在 PSNR、SSIM、LPIPS 均为最佳；最暗档 Canon 达到 22.52 dB/0.811/0.435，Sony 达到 23.10 dB/0.814/0.466。SID 的 Sony/Fuji 子集上也优于或持平最强对比方法。消融显示两阶段训练、AICM 和颜色一致性损失均有明确贡献。
