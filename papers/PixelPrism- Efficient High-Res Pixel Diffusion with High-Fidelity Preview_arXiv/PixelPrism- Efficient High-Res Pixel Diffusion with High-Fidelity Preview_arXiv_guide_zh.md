# PixelPrism 中英对照导读

[原文 v1](https://arxiv.org/html/2612.27478v1)。以下原创英文阅读笔记及中文对照按方法顺序排列，不是逐段原文翻译；论文为 arXiv 非独占许可。

| English reading notes | 中文导读 |
|---|---|
| **1. Motivation.** High-resolution pixel diffusion is expensive because the patch sequence grows with image area. Larger patches and post-generation upscaling trade away details or consistency. | **动机：** 大图的 patch 序列随面积增长，像素扩散成本高。增大 patch 或生成后超分可能牺牲细节或一致性。 |
| **2. Two branches.** A pretrained low-resolution pixel denoiser provides coarse structure. A lightweight high-resolution network supplies a correction at each matching sampling time. | **双分支：** 低分预训练像素去噪器生成粗结构；轻量高分网络在每个匹配采样时刻补偿细节。 |
| **3. Noise across resolutions.** Averaging independent Gaussian samples reduces their standard deviation by the spatial scale factor. Renormalizing the pooled noisy image gives an analytically matched coarse time. | **跨分辨率噪声：** 平均池化独立高斯噪声会按空间倍率降低标准差。归一化池化后的带噪图可解析得到匹配的低分时间。 |
| **4. Semantic conditions.** The last-layer coarse tokens are spatially expanded using a convolutional upsampler. Different child patches can receive different semantic conditions from their neighbors. | **语义条件：** 利用卷积上采样扩展最后层 coarse token；不同子 patch 从邻近粗 token 接收不同条件。 |
| **5. Prism detail blocks.** The current HR noisy RGB is embedded in 4×4 elements. Four blocks modulate individual elements, exchange information across child patches with compact attention, and apply elementwise feed-forward layers. | **细节模块：** 当前 HR noisy RGB 切成4×4元素嵌入。四个 block 对元素调制，在子 patch 间进行压缩后的 Attention，再执行逐元素 FFN。 |
| **6. RGB residual.** The detail network predicts a correction to the bilinearly upscaled clean-image estimate, not an update added directly to noisy RGB. The resulting clean estimate determines the high-resolution velocity. | **RGB 残差：** 细节网络输出的是对双线性上采样干净预测的修正，而非直接加到 HR noisy RGB；最终 clean estimate 决定高分流速度。 |
| **7. Training curriculum.** Load or train the coarse network first and freeze it. In the second stage both branches run but only Prism learns from high-resolution flow-matching loss. | **训练：** 先训练或加载低分模型并冻结。第二阶段双分支均前向，但只用 HR 流匹配目标更新 Prism。 |
| **8. Preview and sampling.** Start from one correlated noise draw. The low-resolution trajectory can be stored because it does not need the high-resolution branch. Selected previews can later be refined using the cached estimates and tokens. | **预览及采样：** 由同一次噪声采样得到关联状态。低分轨迹不依赖高分分支，可提前缓存；选中预览后利用缓存估计和 token 继续细化。 |
| **9. Efficiency.** Conditional coarse tokens permit an unguided Prism residual, reducing additional evaluations. Running Prism only at the final steps reduces work, but the base still follows its full schedule. | **效率：** 条件 coarse token 让 Prism 只执行有条件残差预测，减少额外评估。只在末段运行 Prism 更快，但低分仍执行完整日程。 |
| **10. Evaluation.** Preview consistency measures agreement after pooling, not absolute ground-truth fidelity of newly generated details. The quantified PixelDiT result is 2K; 4K figures use other bases. | **评估：** 预览一致性是高分池化后的匹配程度，不代表新纹理对真实未知像素的准确性。PixelDiT 量化只到2K，4K使用其他基座。 |

## 关键公式

高低分辨率时间匹配（t 为 HR 时间，t′ 为 LR 时间，r 为边长比例）：

$$
t'=\frac{t}{r-(r-1)t}
$$

干净 RGB 残差相加（s 为低分语义 token，Rθ 为 Prism）：

$$
\hat x_0^H=\mathrm{up}(\hat x_0^L)+R_\theta(x_t^H,t,s)
$$

![原创双分支示意](images/fig_02_two_branches.svg)
