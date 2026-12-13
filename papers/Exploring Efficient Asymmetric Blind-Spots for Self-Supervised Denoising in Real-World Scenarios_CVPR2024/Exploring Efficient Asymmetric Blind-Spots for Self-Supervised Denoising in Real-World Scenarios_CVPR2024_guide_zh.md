# Exploring Efficient Asymmetric Blind-Spots（AT-BSN）｜中文导读

[原论文](https://openaccess.thecvf.com/content/CVPR2024/html/Chen_Exploring_Efficient_Asymmetric_Blind-Spots_for_Self-Supervised_Denoising_in_Real-World_Scenarios_CVPR_2024_paper.html) · [PaperRead 完整报告](Exploring%20Efficient%20Asymmetric%20Blind-Spots%20for%20Self-Supervised%20Denoising%20in%20Real-World%20Scenarios_CVPR2024.md)

## 先抓住的问题
盲点在训练时要足够大，才能避开相关噪声；推理时又希望多看一点近邻，否则损失细纹。和 AP-BSN 不同，AT-BSN 不靠把像素重排到低分辨率子图来改变有效间隔，而在全分辨率特征上调节盲区。

## 建议阅读路线
1. **图 2、图 4 看可调偏移。** 先定位盲区在哪个特征算子形成，再追训练用大盲区、推理用小盲区的流程。训练和测试的不对称发生在遮挡范围，而非输入图缩放。
2. **把蒸馏作为独立环节读。** 同一训练好的 AT-BSN 可用不同盲区产生多位互补教师；轻量普通 U-Net 学习这些教师的预测，部署时不再需要跑多位教师。对照表 1 的质量和表 2–4 的消融、计算开销，分开记录教师与学生。

## 如何用到工程上
选择盲区前先估计典型 ISP 的噪声相关范围；换到 Bayer、Quad Bayer 或强非局部降噪后的图像，不应照搬固定尺寸。即使 MAC 更低，也需测真实设备耗时，并单独观察重复纹理和细线是否被教师共性偏差抹掉。
