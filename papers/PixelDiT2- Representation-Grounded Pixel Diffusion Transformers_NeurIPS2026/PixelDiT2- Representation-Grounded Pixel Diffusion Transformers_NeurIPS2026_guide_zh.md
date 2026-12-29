# PixelDiT2 中英对照导读

[阅读原文（v2）](https://arxiv.org/html/2609.24919v2)。本文件为原创英文概述与对应中文导读，按章节对齐，非逐字全文译文；原文采用 arXiv 非独占许可。

| English reading notes | 中文导读 |
|---|---|
| **1. Motivation.** An RGB denoiser must build a useful visual representation while learning the image-generation dynamics. A frozen visual backbone offers a way to separate these responsibilities without changing the state space. | **动机：** RGB 去噪器需要同时学视觉表征与生成动态。冻结视觉骨干可辅助分工，但不改变扩散状态空间。 |
| **2. State and target.** The state is a noisy RGB image, and the transformer predicts clean RGB. The estimate is converted into a velocity for training and ODE sampling. | **状态与目标：** 扩散状态是带噪 RGB，网络预测干净 RGB，再转为速度用于训练及 ODE 积分。 |
| **3. Grounding.** DINOv3 encodes the current sample, not the unknown clean target. A trainable time-aware block projects its patch features to the denoiser width. | **表征条件：** DINOv3 读取当前样本，不读取未知干净目标。时间条件投影块将 patch 特征映射至去噪主干宽度。 |
| **4. Spatial modulation.** Matching patch positions allow distinct normalization controls for different image regions. The denoiser uses a single patch path rather than the dense pixel path in PixelDiT v1. | **空间调制：** 两侧 patch 位置对应，可对不同空间位置使用不同归一化控制参数。主干是单 patch 路径，不是第一代密集像素支路。 |
| **5. Training and guidance.** REPA aligns intermediate features using clean-image supervision only during training. Dropping the class and grounding independently supplies a matched unconditional mode for guidance. | **训练与引导：** REPA 仅训练期使用干净图表征监督。分别对类别与 grounding 执行 dropout，使 CFG 空条件和训练匹配。 |
| **6. Sampling.** At each conditioned evaluation, the frozen encoder reads the updated noisy image again. Heun integration generates RGB; there is no latent decoder. | **推理：** 每次有条件评估都重新编码当前 RGB 状态；Heun 积分生成 RGB，没有 latent 解码器。 |
| **7. Evidence.** Better FID and lower epoch budgets on ImageNet support the representation design. The results do not establish lower total computing time or large-image text-to-image performance. | **证据：** ImageNet FID 和 epoch 预算改善支持表征方案，但不代表总计算时间减少，也没有证明大图文生图能力。 |
| **8. Open questions.** Dynamic grounding overhead, large token grids, fidelity-sensitive restoration, and true few-step distillation require additional experiments. | **待验证：** 动态条件成本、大图长序列、保真恢复以及真实少步蒸馏需另做实验。 |

## 结构示意

![原创结构示意](images/fig_01_grounding_overview.svg)
