# RAPID｜中英对照导读

[arXiv v1 原文](https://arxiv.org/html/2612.25853v1) · [版本许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html)

左栏为重新撰写的英文导读，右栏为对应中文；不是论文原文或全文译本。原图请打开 arXiv 查看。

| English reading notes | 中文导读 |
| --- | --- |
| **Problem.** A RAW denoiser needs useful noisy and clean pairs, but fitting single-pixel variance alone can miss structured sensor noise. Diffusion-based noise synthesis can capture richer statistics at a higher sampling cost. | **问题。** RAW 去噪器需要可用的带噪、干净配对。只拟合单像素方差容易漏掉有空间结构的噪声；扩散生成可以补这一点，却需要更多采样。 |
| **Physical source.** Start from a sampled residual, not a noisy picture. Draw signal-dependent photon-count noise and independent Gaussian read noise on the packed Bayer grid. | **物理起点。** 起点是采样得到的残差，不是带噪图片。在四相位 Bayer 打包网格上分别采集信号相关的散粒噪声与独立的高斯读噪。 |
| **Train the flow.** Rescale a real short exposure before subtracting the clean reference. Interpolate between that residual and a physics sample; predict the direction and speed conditional on the clean RAW and capture settings. | **训练流匹配。** 实拍短曝光先按曝光对齐再减干净参考。将该残差与物理噪声插值，在干净 RAW 和拍摄参数的条件下预测速度。 |
| **Train the denoiser.** Add the generated residual to clean RAW and refresh a fixed-capacity pool. Reusing clean images and sampling new residuals grows the set of synthetic pairs without implying that more real noise was observed. | **训练去噪器。** 将生成残差加回干净 RAW，再刷新固定容量的合成池。复用干净图并重采残差可以扩充合成配对，但没有增加实拍噪声观测。 |
| **Read the headline carefully.** Ten midpoint steps require twenty evaluations. The 33.5× figure applies to batch noise synthesis versus NoiseDiff, not to the separately trained U-Net used at deployment. | **看清速度口径。** 10 步中点法需 20 次网络评估。33.5 倍是相对 NoiseDiff 的批量造噪声速度；部署运行的是另训的 U-Net。 |
| **Know the limit.** The low-data setup limits real pairs used for generator training and calibration, not the clean images available for synthesis. Four-plane Bayer results do not validate native Quad cross-phase noise. | **适用边界。** 少样本限制的是生成器训练和校准的实拍配对，不限制合成时使用完整划分的干净图。四通道 Bayer 实验不能验证原生 Quad 的跨相位噪声。 |
