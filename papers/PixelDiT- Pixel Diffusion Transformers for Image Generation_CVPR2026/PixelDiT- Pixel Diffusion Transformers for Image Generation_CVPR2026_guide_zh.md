# PixelDiT 中英对照导读（English–Chinese reading guide）

**源版本**：[arXiv v2, 2026-04-16](https://arxiv.org/abs/2511.20645v2)。英文为独立概要，并非逐句引用；中文为对应导读，不是全文翻译。原稿未经确认可授权公开翻译再分发，参阅[原文 PDF](https://arxiv.org/pdf/2511.20645v2)。图号以 PDF 为准。

| English reading notes | 中文导读 |
| --- | --- |
| **Abstract and motivation** | **摘要与动机** |
| Latent diffusion is efficient because its state is compact, but reconstruction may change visual details before editing begins. A full-resolution pixel state can avoid the autoencoder reconstruction stage, although naïve pixel attention is prohibitively expensive. | 潜空间扩散之所以高效，是因为压缩了扩散状态，但 VAE 重建可能在编辑开始前就改变细节。直接在全分辨率像素空间生成可以避开重建环节，朴素逐像素注意力却难以承受。 |
| **§1–2: Background** | **第 1–2 节：背景** |
| Prior pixel models balance patch granularity, attention cost and fine-grained modeling. Representation alignment can help learn semantics and convergence, but it does not by itself create an efficient pixel pathway. | 像素生成方法需要权衡 patch 粒度、注意力成本与细粒度建模。表征对齐有利于语义学习及收敛，但不能独立解决像素路径的效率问题。 |
| **§3.1: Dual-level transformer** | **第 3.1 节：双层 Transformer** |
| The patch branch produces semantic representations of the same noisy RGB image consumed by the pixel branch. The N patch blocks run before the M pixel blocks; they are inner stages of one model evaluation, not distinct diffusion trajectories. | 两条路径都以当前带噪 RGB 为输入。先执行 N 个 patch DiT blocks 得到语义，再执行 M 个 PiT blocks；这是同一次模型前向内部的执行顺序，不是两段扩散轨迹。 |
| **§3.2: Pixel-wise modulation** | **第 3.2 节：逐像素调制** |
| A learned projection turns one patch-level semantic vector into independent scale, shift and gate parameters for every pixel position. This is more expressive than broadcasting a common modulation within a patch. | 一个 patch 语义向量通过学习的投影形成不同像素位置的缩放、平移和门控参数，比在整块内复制同一调制参数具有更多自由度。 |
| **§3.2: Pixel Token Compaction (PTC)** | **第 3.2 节：像素 token 压缩** |
| PTC temporarily flattens and projects pixel features within each patch, attends over compressed patch tokens, and expands the result back to the per-pixel layout. The residual path keeps the original dense features available. | PTC 临时展平并投影每块的像素特征，在压缩后的 patch token 序列上做注意力，再展开回逐像素布局。残差路径保留原来的密集特征。 |
| The reduction in attention pair count is not the same as a wall-clock acceleration, and the RGB diffusion state is never replaced by a compressed latent. | 注意力 pair 数的降低不能直接当作整个推理过程的加速倍数，RGB 扩散状态也没有被压缩 latent 替代。 |
| **§3.3: Text-conditioned generation** | **第 3.3 节：文本条件生成** |
| Gemma-2 encodes prompts; multimodal DiT blocks fuse image and text representations. The pixel stream gets this information through semantic modulation rather than a second direct text-attention path. | Gemma-2 编码提示词，MM-DiT 融合图像与文本语义，像素路径通过调制获得文本信息，而不是直接再执行一套文本注意力。 |
| **§3.4: Optimization** | **第 3.4 节：优化** |
| Rectified Flow trains RGB velocity prediction. REPA aligns intermediate patch representations with frozen DINOv2 features of clean training images. DINOv2 is not part of v1 inference. | Rectified Flow 学习 RGB 速度预测；REPA 将中层 patch 特征与冻结 DINOv2 从干净训练图提取的语义对齐。第一代推理无需运行 DINOv2。 |
| **§4: Experiments** | **第 4 节：实验** |
| At 256 and 512 pixels, class-conditioned gFID reaches 1.61 and 1.81. Native 1024² text-to-image generation obtains GenEval 0.74 and DPG 83.5. These measurements are not tiny-text transcription accuracy. | ImageNet 256、512 的 gFID 为 1.61、1.81；原生 1024² 文生图 GenEval 0.74、DPG 83.5。这些不是小文字准确转录指标。 |
| In editing, VAE-free generation improves preservation outside the edit bounding box. At matched early training duration, PTC enables feasible attention and pixel-specific modulation improves quality further. | 局部编辑中，无 VAE 结构改善编辑框外背景保持。相同早期训练轮数下，PTC 让注意力可运行，逐像素调制进一步提升质量。 |
| **Appendices A–F** | **附录 A–F：架构与消融** |
| Read the architecture and optimization tables before attempting reproduction. The choice of sampler, CFG and training duration influences reported quality. Larger patches reduce compute at a cost to fidelity, and more compact tokens did not improve the tested FID. | 复现前阅读架构与优化配置表。采样器、CFG 和训练时间都会影响报告质量；增大 patch 节省计算但牺牲画质，测试中放宽 PTC 压缩也未提升 FID。 |
| **Appendix G: Negative results** | **附录 G：负结果** |
| Frequency-factorized modulation, Haar preprocessing and alternate condition-injection methods did not outperform the chosen approach under the authors' explored settings. The trials show the importance of explicit spatially varying conditions and stable training. | 低频分解调制、Haar 预变换和替代条件注入方法在作者探索设置下未超过最终方案，说明空间差异化条件和稳定训练的重要性。 |
| **Appendices H–I and conclusion** | **附录 H–I 与总结** |
| The extra samples illustrate generation diversity, but complex hands, buildings and training loss spikes remain limitations. Further work must test native 4K scaling, genuine few-step distillation, and actual low-quality-to-high-quality restoration separately. | 更多样例展示生成多样性，但复杂手部、建筑和训练 loss spikes 仍存在。原生 4K、真正少步蒸馏及 LQ→HQ 恢复需要分别验证。 |

## 关键阅读导航

- [图 2：整体结构](https://arxiv.org/pdf/2511.20645v2#page=3)
- [图 3：AdaLN 调制](https://arxiv.org/pdf/2511.20645v2#page=4)
- [表 5：组件消融](https://arxiv.org/pdf/2511.20645v2#page=8)
- [表 6：PTC 成本](https://arxiv.org/pdf/2511.20645v2#page=9)
- [图 7：文生图架构](https://arxiv.org/pdf/2511.20645v2#page=13)
- [图 9–11：推理步数、深度分配、压缩比例](https://arxiv.org/pdf/2511.20645v2#page=15)

具体张量形状、公式和实测口径请查看同目录完整阅读报告。
