# Rethinking Reconstruction and Denoising in the Dark（CANS / CANS++）｜中文导读

[原论文](https://openaccess.thecvf.com/content/CVPR2025/papers/Ma_Rethinking_Reconstruction_and_Denoising_in_the_Dark_New_Perspective_General_CVPR_2025_paper.pdf) · [PaperRead 完整报告](Rethinking%20Reconstruction%20and%20Denoising%20in%20the%20Dark-%20New%20Perspective%2C%20General%20Architecture%20and%20Beyond_CVPR2025.md)

## 先抓住的问题
极暗 Bayer RAW 的去噪和正常曝光 RGB 的重建，是否必须串行做？论文比较级联和共享表征两种思路，关键不是少一个网络，而是避免把去噪头的错误当作重建的必经输入。

## 建议阅读路线
1. **图 1、图 2 先看任务关系。** 分清共享骨干、干净 RAW 去噪头、正常曝光 RGB 重建头。随后看图 3：全局颜色感知与局部细节提取分别处理什么信息，哪些特征能服务两项任务。
2. **读 CANS++ 的双头交互。** 共享骨干构造键和值，两头用各自任务的查询来读取；画清查询从哪里来，不要误画成“先输出干净 RAW，再喂 RGB 头”。再看表 1 的任务策略对照，以及表 5、表 6 的消融和迁移证据。

## 如何用到工程上
若产品既要输出 RAW 给后续 ISP，又要直接预览 RGB，可分别考察 RAW 残噪、各色通道细节与 RGB 色偏。论文中的参数和计算量有利于筛选，却不能替代摄像链上的实测；也不能把单帧 Bayer 基准视作对 Quad Bayer 或多帧时序的验证。
