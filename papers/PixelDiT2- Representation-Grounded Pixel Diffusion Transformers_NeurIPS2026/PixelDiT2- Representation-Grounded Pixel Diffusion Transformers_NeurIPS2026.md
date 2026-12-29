# PixelDiT2: Representation-Grounded Pixel Diffusion Transformers

> 阅读版本：arXiv v2（2026-09-30）。本文是独立中文研究笔记，不是原文译本。原论文采用 arXiv 非独占许可；图表以原文链接、数据摘录和原创示意图辅助阅读。

## 一、论文基本信息

- 论文类型：图像生成与扩散基础；像素空间扩散、视觉表征、Spatial AdaLN。
- 会议：NeurIPS 2026，arXiv 2609.24919v2（2026-09-21 首传，09-30 修订）。
- 作者：Yongsheng Yu（NVIDIA / University of Rochester）；Wei Xiong、Yichen Sheng、Shiqiu Liu（NVIDIA）；Jiebo Luo（University of Rochester）。
- [论文](https://arxiv.org/abs/2609.24919v2) · [PDF](https://arxiv.org/pdf/2609.24919v2) · [HTML](https://arxiv.org/html/2609.24919v2) · [项目主页](https://pixeldit.github.io/) · [代码](https://github.com/NVlabs/PixelDiT) · [模型集合](https://huggingface.co/collections/nvidia/pixeldit)
- 任务：ImageNet 类别条件 RGB 生成，256×256、512×512。没有证明 2K/4K 文生图或少步蒸馏。

## 二、摘要总结

像素域扩散直接操作 RGB，无需先通过 VAE 压缩图像，因此能够绕开潜空间解码器的信息瓶颈。但像素值受噪声、纹理和空间相关性影响，模型既要理解主体与布局，又要拟合像素演化规律，学习难度较大。PixelDiT2 的问题不是如何再增加一个高分辨率像素分支，而是如何利用现成视觉表征降低去噪 Transformer 学习语义的负担。作者舍弃第一代独立的密集像素级 PiT 和 PTC 结构，采用单路径 patch Transformer，同时让冻结的 DINOv3 在每次去噪时读取当前带噪图像。由于 DINOv3 原本并非针对扩散噪声训练，论文增加时间条件投影，将随噪声水平变化的 patch 表征转成空间对齐的调制信号，注入去噪网络各层。模型输出仍为干净 RGB 图像，再由时间关系换算速度并进行流匹配训练。训练阶段还利用 REPA 表征对齐监督，并引入独立的类别和 grounding dropout，以免 CFG 无条件分支通过视觉条件泄漏类别信息。实验中 256 分辨率在 600 epoch 达到 FID 1.46，512 分辨率在 680 epoch 达到 1.48，说明外部冻结表征能改善像素扩散的收敛和生成质量；但更少 epoch 不等于更少实际计算，DINO 也会增加每步推理成本。论文对原生像素扩散与表征辅助建模有启发，尚不能直接解释高分辨率文生图、真实图像恢复或四步推理性能。

## 三、研究背景

### 3.1 已有研究进展

潜空间扩散使用预训练编码器形成更加紧凑的生成坐标；REPA 则在训练时对齐扩散隐藏特征与视觉编码器表征。PixelDiT 第一代通过 patch 语义路径及像素路径分别处理全局结构和细节，JiT 则表明直接预测干净 RGB 可以简化像素生成。第二代探索让预训练视觉先验直接进入去噪前向过程，与仅训练时使用 REPA 或把视觉表征本身作为生成变量的方案不同。

表1补充区分各方法：REPA/REPA-E 的视觉编码器只参加训练监督，RAE/RPiAE 以表征或压缩表征作为生成坐标，REG 同时生成全局语义 token，Latent Forcing 同时生成像素与 patch 表征；PixelDiT2 则每次条件采样主动运行预训练编码器，只生成 RGB。上述其他方案都不要求推理时重复调用视觉编码器。

### 3.2 具体科学问题

- 如何让模型专注于像素生成而不必从随机初始化同时学习全部视觉表征？
- DINO 在干净图像上预训练，其带噪特征如何适配不同时间？
- 如何空间对齐地接入表征，并构建真正匹配训练分布的 CFG 无条件分支？

## 四、研究方法

### 4.1 数据来源和范围

采用 [ImageNet](https://www.image-net.org/) 类别条件生成；训练/评估尺寸为 256² 和 512²，FID-50K 与 IS 基于 50,000 张生成样本。DINOv3 与 REPA 的预训练模型是外部既有权重，不在本文重新训练。没有文生图文本配对数据、RAW 数据或 SR 配对数据。附录 A 给出配置，未报告能直接等同于 1K/4K 的实验。

### 4.2 方法及模型（原论文 §3）

#### 4.2.1 RGB Rectified Flow 与 x-prediction（§3.1）

$$
x_t=tx+(1-t)\varepsilon,\qquad v=x-\varepsilon
$$

x 为干净 RGB，ε 为高斯噪声，t 为流的时间，v 为真实速度；t=0 是纯噪声、t=1 是干净图。注意与 PixelPrism 的时间方向相反。

网络由带噪 RGB、时间、类别以及 grounding 条件估计干净 RGB，再换算速度：

$$
\hat v_\theta=\frac{\hat x_\theta-x_t}{\max(1-t,\tau)}
$$

x̂θ 为模型估计的干净图像，τ=0.05 是数值截断常量，避免时间趋近 1 时除零。网络不是直接预测 DINO 特征或 VAE latent。

$$
\mathcal L_{\mathrm{diff}}=\mathbb E_{x,\varepsilon,t}\|\hat v_\theta-v\|_2^2
$$

Ldiff 为速度域均方误差，v 是真实流速度；训练时的图像空间输出由该目标间接约束，未截断区等价于随时间加权的 RGB 误差。t 服从 logit-normal，均值参数 −0.8，标准差 0.8。512 配置的噪声尺度为 2，256 为 1（表 10）。

#### 4.2.2 网络拓扑：单 patch 路径与冻结编码器（§3.2，图 1）

![原创示意：PixelDiT2 中 RGB 状态、DINO 和 Pg 的关系](images/fig_01_grounding_overview.svg)

[查看原文图 1 和 §3](https://arxiv.org/html/2609.24919v2#S3)

去噪主干直接把当前 RGB 切成 16×16 patch，在 patch 序列上执行 Transformer，再投影到每个 patch 的 RGB 数值并重排为全图。冻结的 DINOv3 并行读取同一个当前 noisy RGB。它不取训练目标的干净图作为推理输入，也没有将生成过程转移至 DINO latent。第二代没有第一代的密集 PiT/PTC 像素支路。

$$
\bar{\mathbf g}_t=\mathcal E(x_t)\in\mathbb R^{B\times L\times d_{\mathcal E}}
$$

E 是冻结 DINOv3，ḡt 为逐 patch 表征；B 为 batch，L 为 patch 数，dE 为特征维度。以 H/16 为例，256×256 下是 [B,256,384]，512×512 下是 [B,1024,768]（不同编码器）。这些都不是扩散状态；真正积分的状态仍是 RGB。

#### 4.2.3 时间条件 Pg：适配 noisy representation

$$
\mathbf g_t=P_g(\bar{\mathbf g}_t,t)\in\mathbb R^{B\times L\times D}
$$

Pg 是可训练的时间条件投影，gt 是与去噪主干 patch 对齐的条件 token，D 是主干宽度。处理依次是：

1. Linear 将编码器维度转换成 D。
2. 一个 DiT 风格 Transformer block：Self-Attention、MLP，由时间 embedding 通过 AdaLN 调节归一化。
3. Linear 输出 patch 对齐的 grounding token。H/16 256：384→1280；512：768→1280。

冻结编码器处于噪声分布之外，直接使用其原始特征容易变化剧烈。Pg 目标是学习适合去噪的稳定条件，不是从纯噪声精确恢复真实语义。图4的余弦相似度只能表明投影表示的稳定性，不能证明从纯噪声识别真实类别。

#### 4.2.4 Spatial AdaLN（不是简单 Add）

同一 patch 网格上，gt 控制主干每一层的归一化调制。下面是对 AdaLN 原理的示意，而非声称原文给出精确参数化：

$$
h'_i=\gamma_i\odot\mathrm{LN}(h_i)+\beta_i
$$

hi 为第 i 个 patch 的隐藏特征，LN 为 LayerNorm，γi/βi 为空间相关的缩放和平移，由 grounding 条件形成。普通全局 AdaLN 跨位置共享条件，Spatial AdaLN 可逐位置改变调制。输出进入相应 Transformer block。具体每层控制参数实现以官方代码为准。相比只在网络输入进行 Add、拼接 token 或使用一个 CLS token，此设计能够在深层保留空间条件。

#### 4.2.5 REPA 与 grounding 是两条不同的表征路径

默认 REPA 从干净 GT 提取冻结 DINOv2-B/14 目标，将去噪 Transformer 的中间特征与目标对齐；B 模型在 block 4，L/H 在 block 8，权重 0.5，训练完成后移除对应目标网络。Grounding 的 DINOv3 读取 noisy RGB，推理仍存在。两者不是同一个损失、同一输入，也不是同一个编码器。表4为受控比较，两条表征路径都改用 DINOv3-S/16，使编码器选择不干扰消融。

$$
\mathcal L=\mathcal L_{\mathrm{diff}}+0.5\mathcal L_{\mathrm{REPA}}
$$

L 为总训练目标，Ldiff 约束 RGB 流速度，LREPA 约束中间表征。0.5 是表10的权重。需要注意，具体 REPA 投影的实现并非另一条生成路径。

#### 4.2.6 Grounding Dropout 与 CFG

只移除类别标签并不一定产生真正的无条件输出：冻结视觉特征仍可能携带类别相关信息。默认训练分别对类别和 grounding 使用独立 Bernoulli mask，概率均为 0.1。Grounding 被丢弃时绕开 E 和 Pg，用广播时间及空类别 embedding 作为条件；CFG 无条件推理使用相同空 grounding。

$$
v_{\mathrm{cfg}}=v_{\mathrm{u}}+w(v_{\mathrm{c}}-v_{\mathrm{u}})
$$

vc、vu 是有条件与无条件的速度预测，w 为 CFG 强度。CFG 在指定时间区间开启，而不是所有时间都必须双路计算。另一种训练日程先保留 grounding，在 160 epoch 后开启 grounding dropout，以便先学好带条件去噪，再补充无条件分支；不是额外的少步蒸馏阶段。

### 4.3 关键步骤：训练与推理

#### 训练配置（表 10）

| 配置 | B/16 256 | L/16 256 | H/16 256 | H/16 512 |
|---|---:|---:|---:|---:|
| 主干 blocks | 12 | 24 | 32 | 32 |
| D | 768 | 1024 | 1280 | 1280 |
| heads | 12 | 16 | 16 | 16 |
| patch 数 | 256 | 256 | 256 | 1024 |
| Pg 参数 M | 12 | 22 | 33.6 | 34.1 |
| 冻结 DINOv3 | S/16 | S/16 | S/16 | B/16 |
| GFLOPs | 91 | 281 | 568 | 2438 |

AdamW，学习率 2e-4，5 epoch warmup，无 weight decay，batch 1024，EMA 0.9999，梯度裁剪 1.0，BF16。主干、Pg、REPA head 联合优化，冻结编码器不更新。

训练：采样干净 RGB、噪声、时间与类别 → 构建 noisy RGB → DINO/Pg 条件归一化 + 主干预测干净 RGB → 速度损失及训练期 REPA → 更新可训练权重。

推理：根据类别从随机 RGB 噪声起步；每次求解器评估时，条件分支重新用 DINO/Pg 读取当前 noisy RGB；主干预测干净 RGB，回算速度，在 CFG 区间组合有条件与空条件预测；Heun 积分至干净端。最后将 patch 输出排列为 RGB，不再调用 VAE 解码。标准 Heun 50 步约 100 次求解器函数评估，未计 CFG 双分支；不能按 50 次或 4 次网络前向来理解。CFG 强度和区间逐配置搜索，256 常见 2.4，512 常见 2.1（表10、13）。

## 五、图表分析

图表原文：[主实验 §4](https://arxiv.org/html/2609.24919v2#S4)、[附录 A](https://arxiv.org/html/2609.24919v2#A1)、[附录 B、C](https://arxiv.org/pdf/2609.24919v2)。以下为独立解读和关键数值摘录。图1的结构已在第四节说明；其右下收敛曲线显示 512 的 200 epoch FID 1.78，低于 v1 850 epoch 的 1.81，至 680 epoch 为 1.48。

- **图2**：256 类别条件生成示例说明模型可以生成不同类别及细节；不是文生图或 OCR 测试。
- **图3**：训练 dropout 日程对照。一直保留 grounding 时后期趋于停滞；独立 dropout 从 320 epoch 的 1.59 降到 600 epoch 的 1.46。延迟到 160 epoch 开启后，200/320/480 epoch FID 为 1.66/1.50/1.48，比同期保留 grounding 的 1.75/1.59/1.54 更好。
- **图4a**：原始 DINO 特征在噪声增大时与干净特征的相似度急降，Pg 输出的相似度保持高于 0.77。**图4b**：空类别标签的线性探测中，grounding+REPA 在所有主干 block 高于只用 REPA 的同架构基线，最早层差距约 38 个百分点。体现表征可分性，不等价于去噪输出逐像素正确。
- **图5**：采样器与 NFE 的联合扫描。50 NFE 时 Euler50 的 FID 1.72 优于 Heun25 的 1.76；100 NFE 时 Heun50 的 1.50 优于 Euler100 的 1.54。相同 NFE 下求解器的优势随预算变化。
- **图6、图7**：附录未人工挑选的类别生成样本，覆盖蜘蛛、恐龙、犬、间歇泉、床、蝴蝶、鬣狗、果实，以及蝴蝶、木材厂、鸟、屋顶、存钱罐、水塔、骆驼、犬。样本是 256 的延迟 dropout 320 epoch 模型，不要误当作 512 或 4K 实验。

### 表 2、3、14：主结果和扩展结果

| 模型 / 分辨率 | Epoch | FID ↓ |
|---|---:|---:|
| PixelDiT-XL 256 | 320 | 1.61 |
| PixelDiT-XL 256 | 800 | 1.54 |
| PixelDiT2-H 256 | 320 | 1.59 |
| PixelDiT2-H 256 | 600 | 1.46 |
| PixelDiT2-H 256，delayed | 480 | 1.48 |
| PixelDiT-XL 512 | 850 | 1.81 |
| PixelDiT2-H 512 | 200 | 1.78 |
| PixelDiT2-H 512 | 680 | 1.48 |

表14也列出 RAE-XL 等更强 latent baseline，不能宣称 PixelDiT2 超越全部生成方法；256 H/16 1008M、568 GFLOPs 相比 v1 797M、311 GFLOPs，单次评估更重。512 H/16 为 1074M、2438 GFLOPs。

### 表4：双表征路径的互补性

| 方案 | 200 epoch | 320 epoch | 480 epoch |
|---|---:|---:|---:|
| bare backbone | 2.53 | 2.30 | 2.19 |
| REPA only | 1.89 | 1.75 | 1.73 |
| grounding only | 2.28 | 2.08 | 1.83 |
| 两者 | 1.90 | 1.70 | 1.59 |

200 epoch REPA 已带来较大改善，grounding 贡献在训练后期更明显；两者联合最佳。

### 表5–9：条件接入、编码器与 Pg

- 表5（H/16 600 epoch）：Spatial AdaLN 1.462，输入 Add 1.521，layer0/8 token concat 为 1.621/1.603。
- 表6：冻结 DINOv3-S/16 在 256 最佳（1.462），B/L 为 1.547/1.552；DINOv2-S/B 为 1.624/1.591，MAE-B 为 1.553。不能推导任意分辨率都应使用小编码器。
- 表7：冻结优于被测试的 joint 或 two-stage encoder adaptation（1.581–1.625）。
- 表8：B/16 参数匹配时 Linear Pg FID 6.79，时间条件 DiT Pg 为 5.29，表明不只是增加参数。
- 表9：DINOv3-L 配合加宽/加深 Pg 改善至 1.64/1.69（320 epoch），仍未达到 S 版本 1.59。

### 附录表10–16

表10配置已在第四节列出。表11在 B/16 同设置下比较 CLS concat（6.04）与空间调制（5.29）。表12同训练200 epoch，PixelDiT2 FID 1.822 vs Latent Forcing 2.287，IS 275.4 vs 295.7，不能把辅助表征目标直接等同于空间条件注入；表13扫描 CFG 强度及区间，600 epoch 最佳为2.4/[0.125,0.9]。表14扩展不同家族结果与 B/L/H 尺度，表15比较 512 的 DINOv3-B/L：200 epoch 1.78/1.71、600 epoch 1.52/1.54；表16测试 512 的编码器与 patch32 模型缩放：G/32 比 H/32 好但 400 epoch 仍不及 H/16（1.625 vs 1.543），大 patch 降 token 代价不能免费恢复。512 下更大 DINO 有早期收敛收益，但后期不一定更优。

## 六、主要发现

1. 引入稳定的空间视觉条件后，原生像素生成在 ImageNet 两个尺寸上改善 FID。
2. 训练期 REPA 与推理期 grounding 有互补关系；空间调制优于直接 Add 或 concat 的测试方案。
3. 小型冻结编码器加时间条件 Pg 比测试中的编码器微调更有效。
4. 512 上 v2 达到 v1 850 epoch 的水平只需 200 epoch，约 4.25 倍 epoch 预算差异。不能据此宣称同等差异的实际训练时间或计算成本。

## 七、核心贡献

引入面向 noisy RGB 的推理期 DINO 表征先验；明确通过时间条件 Pg 适配噪声并用 Spatial AdaLN 逐位置注入；解决 CFG 类别泄漏问题；通过统一消融区分 REPA、grounding 和编码器容量的作用。

## 八、研究局限

- 仅验证 ImageNet 类别条件 256/512，未验证原生 1K/2K/4K 文生图、高分辨率小字、真实图像恢复或 RAW。
- 去噪过程中每个条件评估都重新编码当前 noisy RGB，编码器计算及长序列 Attention 在大图可能很昂贵。
- 50 Heun 步不是 4 步蒸馏，需独立设计训练目标。
- 若用于条件超分或去噪，可研究缓存固定 LQ 的 DINO 特征与动态 noisy RGB DINO 的差异，需在相同 backbone、训练目标和分辨率预算下比较。此为建议，不是作者已验证结果。
- 全局语义表征改善 FID 不保证小文字、局部结构、真实像素保真；应加入独立 OCR、细节纹理及平坦区域噪声测量。

## 九、论文总结

PixelDiT2 不是将初代 PiT/PTC 加深，而是转向单 patch 主干加冻结视觉条件。核心区别在于扩散变量仍是 RGB、DINO 只提供随时间变化的空间条件，Pg 负责将该条件适配噪声，REPA 另作训练监督。对于研究高效像素扩散，值得优先学习表征条件如何进入网络和如何控制 CFG；大图生成与真实少步蒸馏仍需验证。
