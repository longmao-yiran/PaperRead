# RawMetaDiff｜中文导读

[原论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_RawMetaDiff_Unlocking_Extreme_Darkness_from_Dual-Exposure_RAW_with_Meta-Guided_Diffusion_CVPR_2026_paper.pdf) · [PaperRead 完整报告](RawMetaDiff-%20Unlocking%20Extreme%20Darkness%20from%20Dual-Exposure%20RAW%20with%20Meta-Guided%20Diffusion_CVPR2026.md)

## 先抓住的问题
短曝光更能保住空间定位，却噪声很重；长曝光积累了信号，却可能受运动模糊影响。论文试图用后者补颜色与局部证据，同时避免把长曝光的拖影直接搬到输出。论文标题里的 Meta 是拍摄元数据，不是元学习。

## 建议阅读路线
1. **正文第 3 节与图 3 看配对怎么来。** 区分真实 DERaw 三元组与合成的双曝光；短曝光噪声和颜色偏差、长曝光模糊属于不同退化。真实采集的短曝光用了三脚架，这个条件影响外推。
2. **正文第 4 节与图 4 看三路输入。** 短曝光是主分支起点，长曝光供参考特征；MACT 由长曝光参考与元数据共同决定特征调制，MNCA 先用元数据调整查询、键，再从长曝光聚合局部内容。看表 3 时把这两处消融分开，不要当成两张图后融合。

## 如何用到工程上
推理为单步恢复，但输入不是任意一张 RAW。验证时可按长短曝光错位和运动强度分桶，并在固定曝光数据上扰动元数据，分别检查双边、重影和色偏。论文基准不能直接代表两帧都手持的极端情况。
