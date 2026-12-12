# From Synthetic to Real（S2R）｜中文导读

[原论文](https://openaccess.thecvf.com/content/CVPR2024W/MIPI/papers/Li_From_Synthetic_to_Real_A_Calibration-free_Pipeline_for_Few-shot_Raw_CVPRW_2024_paper.pdf) · [PaperRead 完整报告](From%20Synthetic%20to%20Real-%20A%20Calibration-free%20Pipeline%20for%20Few-shot%20Raw%20Image%20Denoising_CVPRW2024.md)

## 先抓住的问题
换一颗传感器时，如果不重新测量噪声参数，只能采少量成对 RAW，怎样让去噪器适配新相机？论文把“扩大训练噪声的覆盖范围”和“贴合目标相机”放在两个阶段解决；免标定不等于不需要目标相机数据。

## 建议阅读路线
1. **从图 2 画出数据流。** PAug 用于合成预训练，扩大噪声类型和强度的覆盖；真实微调使用少量成对样本，并由 IAug 扩展样本变化。用同一个 NAFNet 骨干读这两段，才能看清收益不依赖换架构。接着看图 3，比较合成扩充与真实域增强各自在补什么。
2. **图 4 看少样本适配。** 多视角特征集成是额外的稳健化设计，不是 S2R 迁移成立的前提。按表 1、表 2 分别追踪数据增强和特征集成的增益，再到表 3 核对 MultiRAW 挑战赛成绩。

## 如何用到工程上
在新传感器上，保留同一批真实验证对，比较仅合成预训练、真实微调、微调加特征集成三组。把平坦区残噪和细纹解析力拆开记录；同一挑战赛上的排名，不足以推出极端 ISO 或另一类 CFA 的效果。
