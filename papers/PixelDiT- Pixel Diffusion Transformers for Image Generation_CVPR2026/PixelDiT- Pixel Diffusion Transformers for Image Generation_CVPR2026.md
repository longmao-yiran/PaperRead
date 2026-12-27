# PixelDiT: Pixel Diffusion Transformers for Image Generation

> 核心观点：扩散状态始终是 RGB 像素网格，而全局注意力只处理粗化后的 token。双层 Transformer 让语义与像素更新分工；PTC 降低单次前向的注意力成本，并非少步蒸馏。

## 一、论文基本信息

| 项目 | 信息 |
| --- | --- |
| 标题 | PixelDiT: Pixel Diffusion Transformers for Image Generation |
| 论文类型 | 图像生成与扩散基础 |
| 会议 | CVPR 2026 Oral，Best Paper Finalist（不是获奖论文） |
| 作者 | Yongsheng Yu、Wei Xiong、Weili Nie、Yichen Sheng、Shiqiu Liu、Jiebo Luo |
| 单位 | Yu：NVIDIA、University of Rochester；Xiong、Nie、Sheng、Liu：NVIDIA；Luo：University of Rochester |
| 时间 | 2025-11-25 首发；2026-04-16 v2；本文按 v2 PDF |
| 原文 | [arXiv v2](https://arxiv.org/abs/2511.20645v2) · [PDF（25 页，含附录）](https://arxiv.org/pdf/2511.20645v2) · [HTML](https://arxiv.org/html/2511.20645v2) |
| 项目 | [项目主页](https://pixeldit.github.io/) · [GitHub](https://github.com/NVlabs/PixelDiT) |
| 权重 | [ImageNet](https://huggingface.co/nvidia/PixelDiT-ImageNet) · [1.3B T2I](https://huggingface.co/nvidia/PixelDiT-1300M-1024px)；模型卡注明非商业研究/评估许可，工程部署须另核许可 |
| 标签 | 像素空间扩散、DiT、Pixel-wise AdaLN、PTC、原生 1K 生成、局部编辑保真 |
| 归档 | papers/PixelDiT- Pixel Diffusion Transformers for Image Generation_CVPR2026/；PDF 按仓库 .gitignore 不上传 |

说明：本报告为独立中文分析，图号使用 PDF v2（HTML 图号可能偏移）。原稿许可为 arXiv perpetual non-exclusive，未确认允许公开再分发整篇译文和全部原图；公开仓库使用作者托管的关键图链接、原创示意图和每图表的 PDF 定位，不复制整套原稿。

## 二、摘要总结

潜空间扩散利用预训练自编码器压缩图像，减少 DiT 的序列长度和计算量，但重建损失会限制高频信息的保留。在局部编辑任务中，即使某些背景区域完全不需要修改，也可能先被 VAE 压缩和重建，导致场景小字、纹理、边缘发生不可逆的变化。直接在 RGB 空间训练扩散模型能绕开该环节，却面临逐像素注意力的巨大开销；如果只是增大 patch，再对一个块输出全部像素，密集的局部建模又可能不足。

PixelDiT 将每次去噪网络拆成两条内部路径。较深的 patch 路径负责全图语义与布局；较浅的像素路径从同一个当前带噪 RGB 建立每像素低维特征，并由 patch 的语义向量生成空间位置各异的归一化调制参数。为使每个像素仍可感知其他块的更新，作者在像素路径中使用 Pixel Token Compaction（PTC），临时合并一块的特征进行全局注意力，再恢复像素维度；残差传递原像素特征，避免整个扩散状态被压缩。训练采用 RGB 速度匹配与训练期语义表征对齐，采样直接更新 RGB。

模型在 ImageNet 256×256 和 512×512 上报告 gFID 1.61、1.81；1.3B 文生图模型原生 1024×1024 达到 GenEval 0.74、DPG-Bench 83.5，局部编辑框外背景误差低于 FLUX。结果支持像素空间生成的可行性及细节保留优势，但不是原生 4K、四步蒸馏或 RAW 去噪的证明。

## 三、研究背景

### 3.1 已有研究进展

- 潜空间 DiT（LDM、DiT、SiT 等）：通过图像自编码器降低空间分辨率，再在 latent 空间完成噪声预测或流匹配。优点是高效；缺点是训练与推理需要自编码器，保真上限受其重建性能影响。
- 像素空间生成（ADM、VDM++、Simple Diffusion、PixelFlow、PixNerd、JiT 等）：摆脱 latent 压缩的像素重建损失，但需解决更高维状态和昂贵的全局空间交互。大 patch 直接预测 RGB 可能缺乏逐像素更新，小 patch 全局注意力则导致序列太长。
- 表征对齐（REPA）：利用冻结自监督视觉编码器的语义作为训练辅助，帮助生成骨干学习更有效的特征。注意 PixelDiT v1 的 DINOv2 只在训练出现，与 PixelDiT2 的推理期表征条件不同。

### 3.2 科学问题

如何在不依赖 VAE 的情况下，让网络在粗网格上获得长距离结构信息，并在高分辨率像素网格上保留足够的更新自由度？研究目标不是把高分辨率输出作为另一个超分阶段，而是让目标尺寸 RGB 自始至终参与同一条流匹配轨迹。

## 四、研究方法

### 4.1 数据来源和范围

| 场景 | 数据 / 训练规模 | 测试 |
| --- | --- | --- |
| 类别条件生成 | [ImageNet-1K](https://www.image-net.org/download.php)，256×256；再从 320 epochs 的 256 checkpoint 继续训练 512 | 生成 50,000 张，ADM 口径，gFID、sFID、IS、Precision、Recall |
| 文生图 | 约 2,600 万图文对，多长宽比；512 从零训练 400K iterations，再 1024 训练 100K | GenEval 533 prompts，DPG-Bench 1,065 prompts |
| 编辑保真 | FlowEdit 281 个源图/编辑目标，SAM3 生成边界框，框外区域测定 | MSE、SSIM |

论文未提供 2,600 万对训练数据的完整公开下载入口。GitHub 与模型卡有代码和部分预训练权重，不代表训练数据已完整开放。REPA 针对干净训练图提取冻结 DINOv2 特征，不需额外图像标注。

### 4.2 双层 DiT：结构与数据流（原文 §3.1，图 2）

[图 2（PDF 第 3 页）](https://arxiv.org/pdf/2511.20645v2#page=3) · [作者架构图](https://pixeldit.github.io/image_assets/figures/class-pixeldit-archi.png)

![双层 DiT 数据流（独立绘制）](images/dual_path.svg)

**同一时刻的 RGB 是两路的共同输入。** Patch 分支先执行 N 个 DiT blocks，产生语义；Pixel 分支使用同一 RGB 的独立像素投影，之后执行 M 个 PiT blocks，接受最终 patch 语义与时间条件，输出速度场。不是先生成低分辨率 RGB 再做超分，也不是每个 DiT 后接一个 PiT。

令图像批次形状为 B×C×H×W。非重叠 p×p patch 的数量：

$$
L=(H/p)(W/p)
$$

L 是 patch token 数，H、W 是当前扩散图像尺寸，p 是 patch 边长。取 p=16，把每块 p²C 个值投影到语义宽度 D，初始化语义 token。

$$
s_0=W_{\mathrm{patch}}x_{\mathrm{patch}}
$$

x_patch 为切块后张量（B×L×p²C）；W_patch 为学习得到的线性投影；s₀ 为 B×L×D 的语义输入。

类条件和时间向量合成全局条件（式 2）：

$$
c=\mathrm{SiLU}(W_t t+W_y y+b)
$$

t 为时间嵌入、y 为类别嵌入、Wₜ/Wᵧ 为投影、b 是偏置；c 为全局语义调制信息。每块语义经过 RMSNorm、二维 RoPE 注意力、MLP 和门控残差。以注意力子层为例（式 3–4）：

$$
\tilde{s}_i=\mathrm{RMSNorm}(s_i)
$$

sᵢ 为第 i 层输入，归一化后通过全局条件产生逐通道缩放、平移、门控。

$$
\bar{s}_i=s_i+\alpha_1(c)\odot\mathrm{Attn}(\gamma_1(c)\odot\tilde{s}_i+\beta_1(c);\mathrm{RoPE})
$$

α₁ 控制残差分支强度，γ₁、β₁ 调整归一化特征；注意力以 patch token 序列交互，RoPE 提供二维位置关系。之后的 MLP（式 5）同样有独立的一组参数。

$$
s_{i+1}=\bar{s}_i+\alpha_2(c)\odot\mathrm{MLP}(\gamma_2(c)\odot\mathrm{RMSNorm}(\bar{s}_i)+\beta_2(c))
$$

α₂、γ₂、β₂ 对应 MLP 子层，sᵢ₊₁ 交给下一 DiT block。全体 patch 共享由 c 生成的调制参数，但各 patch 内容不同。

$$
s_{\mathrm{cond}}=s_N+t
$$

s_N 是最后一层 patch 输出，t 是匹配宽度的时间嵌入，s_cond 是 PiT 的逐 patch 条件。这个 Add 是**语义向量与时间条件**相加，不是把语义向量 Add 到每个像素。

### 4.3 Pixel Transformer（原文 §3.2）

#### 4.3.1 Pixel-wise AdaLN（PDF 图 3）

[图 3（PDF 第 4 页）](https://arxiv.org/pdf/2511.20645v2#page=4) · [作者原图](https://arxiv.org/html/2511.20645v2/pixeladaln.png)

![AdaLN 三种方式（独立绘制）](images/adaln.svg)

三种策略的区别是调制参数空间粒度，而不是 Attention 的输入或 RGB 颜色：

- A Global AdaLN：整幅图所有像素共享一个条件生成的 Scale、Shift、Gate。
- B Patch-wise AdaLN：一个 patch 有自己的参数，但块内 256 个像素共享。
- C Pixel-wise AdaLN（本文）：同一 patch 的语义向量通过一次可学习投影生成 256 套不同位置的参数。每个位置有独立的线性权重，不是额外运行 256 个语义 Transformer。

RGB 每像素通过 3→D_pix 的投影，重排为 (B·L)×p²×D_pix（式 6）。D_pix=16 使密集操作仍然可承受。每个 PiT 对当前像素与对应 patch 条件执行式 7：

$$
\Theta=\Phi(s_{\mathrm{cond}})\in\mathbb{R}^{(B L)\times p^2\times6D_{\mathrm{pix}}}
$$

Θ 是调制张量；Φ 为线性投影，p² 是块内像素数，D_pix 是每像素宽度，6 代表注意力和 MLP 各自的 Shift、Scale、Gate。具体拆为 β₁、γ₁、α₁、β₂、γ₂、α₂。每组尺寸为 (B·L)×p²×D_pix，参数按像素位置取用。

以 ImageNet XL 为例，p=16、D=1152、D_pix=16，一个 patch 的语义 token 被映射到 256×6×16=24576 个调制系数，因此能分别控制文字笔画与背景的局部更新。调制后的像素特征仍是 256×16，调制参数不是 RGB，也不是 Attention 矩阵。

#### 4.3.2 PTC（Pixel Token Compaction）详细实现

![PTC 压缩、展开与旁路（独立绘制）](images/ptc.svg)

**PTC 只压缩像素路径中的 Attention 支路，不压缩采样器中的 RGB 状态。**

为了便于复现，以 ImageNet 256×256、p=16 的 XL 设置为例，整个 PiT 的像素特征为 [B,256,256,16]，即 256 个 patch × 256 个 pixel tokens。每块先按位置调制，再 flatten 和线性映射：

$$
U=\mathcal{C}(X_{\mathrm{mod}})\in\mathbb{R}^{B\times L\times D_{\mathrm{attn}}}
$$

X_mod 是调制后的像素特征；C 为每块联合空间与通道的 compaction（不是平均池化），D_attn 为压缩后注意力宽度。XL 的一个块由 4096 维压到 1152 维，序列得到 [B,256,1152]。

$$
V=\mathrm{Attn}_{\mathrm{RoPE}}(U)
$$

V 为处理跨 patch 关系后的 token，仍与 U 形状相同。它与 4.2 中的 s_N 不相同：U、V 来自像素特征分支；s_N 来自语义分支。

$$
\Delta X=\mathcal{E}(V)\in\mathbb{R}^{B\times L\times p^2\times D_{\mathrm{pix}}}
$$

E 为学习得到的 expansion，把每个压缩 token 映射回 4096 维并恢复块内像素排列。它并不是 C 的逆矩阵。经门控后与原像素特征残差相加，再进行逐像素 FFN。

$$
X'=X+\alpha_1\odot\Delta X
$$

X 原始的高分辨率特征绕过 Attention 压缩，因此即便 C/E 线性变换有信息损失，整个像素路径不必经过不可逆压缩。随后做归一化、第二组 AdaLN、MLP 与残差。各 PiT 输出仍是密集像素张量，最后逐像素映射回三通道速度场。

| 例子 | 原始 RGB | Patch 路径 | 像素 Attention 路径 |
| --- | --- | --- | --- |
| ImageNet XL 256² | [B,3,256,256] | [B,256,1152]，26 DiT | [B,256,256,16] → [B,256,1152] → [B,256,256,16]，4 PiT |
| T2I 1024² | [B,3,1024,1024] | [B,4096,1536]，14 MM-DiT | [B,4096,256,16] → [B,4096,D_attn] → [B,4096,256,16]，2 PiT |

论文符号将 compaction 描述为映射至 D；实际实现中像素 attention 宽度可单独配置，1.3B T2I 的 compact attention 维度为 1152，不能把语义路径的 1536 直接套到像素路径。

计算量：原始逐像素注意力 token 数为 H×W，PTC 后变成 L。p=16 时序列缩短 256 倍；固定注意力隐宽的理论 pair 数缩短 65,536 倍。

$$
\frac{(HW)^2}{L^2}=p^4
$$

HW 是原始像素 token 数，L 是一块一个 token 后的数量；这是注意力矩阵元素数量的理论比例，不是端到端提速，也不是所有 FLOPs 的比例。线性压缩、展开、逐像素 MLP、Patch 路径仍然耗费资源。与 RALU 的区域分辨率分配不同，PTC 默认所有 patch 都使用同样压缩规则。

### 4.4 文生图架构（原文 §3.3 与附录 A.2，PDF 图 7）

[图 7（PDF 第 13 页）](https://arxiv.org/pdf/2511.20645v2#page=13) · [作者架构图](https://pixeldit.github.io/image_assets/figures/t2i-pixeldit-archi.png)

冻结 Gemma-2 编码系统文本和用户 prompt。MM-DiT 使用图像流和文本流各自的投影与 MLP，通过联合 attention 融合语义；语义图像 tokens 经时间加法和 Pixel-wise AdaLN 送到像素支路。PiT 不直接接收整段文本 tokens，也不进行额外文本跨注意力。它只接收当前噪声像素及已经包含文本和时间信息的 patch 语义。

### 4.5 训练目标（原文 §3.4）

使用 RGB Rectified Flow 的速度匹配（式 8）。一条由高斯噪声与训练真实 RGB 连接的插值轨迹上，网络在当前时刻预测速度；具体正负号随实现时间方向定义而变。

$$
\mathcal{L}_{\mathrm{diff}}=\mathbb{E}_{t,x,\varepsilon}\left[\left\|f_\theta(x_t,t,y)-v_t\right\|_2^2\right]
$$

xₜ 是当前带噪 RGB；x、ε 分别为训练图与噪声；t 是流时间；y 是类标签或文本；fθ 为模型输出速度；vₜ 为训练插值路径的目标速度。网络不预测 VAE latent，也不需要多步教师。

作者还使用 REPA，将中间 patch 特征投影后与冻结 DINOv2 对干净训练图提取的语义对齐。其约束作用于 patch 路径，不是将 DINOv2 作为推理期条件。

$$
\mathcal{L}=\mathcal{L}_{\mathrm{diff}}+\lambda_{\mathrm{repa}}\mathcal{L}_{\mathrm{repa}}
$$

λ_repa 为表征对齐权重，L_repa 为冻结视觉特征与中间语义特征的对齐损失；两项联合优化。ImageNet 第 8 个 DiT block 对齐，λ=0.5；T2I 512² 第 6 个 block，λ=0.5；1024² 微调停用 REPA。附录 G 说明移除 REPA 时训练失稳；像素模型仍依赖训练策略。

### 4.6 训练配置、推理与工程实现（原文 §4.1，附录 A/B）

| 模型 | N | M | D | D_pix | Heads (语义路径) | 参数 |
| --- | --- | --- | --- | --- | --- | --- |
| B | 12 | 2 | 768 | 16 | 12 | 184M |
| L | 22 | 4 | 1024 | 16 | 16 | 569M |
| XL | 26 | 4 | 1152 | 16 | 16 | 797M |
| T2I | 14 | 2 | 1536 | 16 | 24 | 1311M |

- ImageNet：AdamW β=(0.9,0.999)，EMA 0.9999、batch 256、BF16，logit-normal 时间采样，class drop 0.1。256 XL 前 160 epochs LR=1e-4、之后 1e-5；梯度裁剪从 1.0 调到 0.5。512 从 320-epoch 256 checkpoint 继续 530 epochs，1e-5。
- T2I：512 从零训练 400K iterations，batch 1024，LR 1e-4、clip 0.5、time shift 3；之后 1024 微调 100K，batch 768，LR 2e-5、clip 0.1、time shift 4；text drop 0.1。
- 最终推理：编码条件 → 初始化三通道 RGB 高斯噪声 → 每次 solver evaluation 对同一 xₜ 分别 patchify/pixelify → N 个 DiT → 生成语义调制条件 → M 个 PiT → 三通道预测速度 → FlowDPMSolver 更新 RGB → 重复至最终 RGB。文本编码可提前算；DINOv2 训练期对齐编码器不参加推理。
- 论文 ImageNet 默认 100 steps，256 320-epoch 主结果 CFG 2.75，区间 [0.10,0.90]；512 CFG 3.5，区间 [0.10,1.00]。T2I 默认 25 steps、CFG 4.5。官方 T2I CLI 参数可能不同，应显式设置。
- [推理和训练代码](https://github.com/NVlabs/PixelDiT)；[T2I README](https://github.com/NVlabs/PixelDiT/blob/master/t2i/README.md)。复现时固定分辨率、模型版本、采样步数、CFG、seed；统计 physical solver steps、模型调用数和 CFG 批处理数；不能只按步数推算 latency。本文没有实跑权重。

### 4.7 附录 G：无效尝试与设计取舍

- 低频 DCT 基底产生逐像素调制，参数更少但不及完整逐像素投影；Haar 可逆预变换及频带损失权重未取得提升。
- 语义加法、cross-attention、语义/像素 token 拼接共同 self-attention 等替代：交叉和拼接质量较差，加法较接近但略差；加法适合研究增加 PiT 深度时参数开销的折中。
- patch 序列加可学习前缀 token 未明显提升类条件生成；移除 REPA 导致不稳定；x-prediction 可减轻 loss spikes，但在作者配置下未超过 velocity prediction。
- 分层 encoder–decoder token bottleneck 虽省算力，但跳连设计敏感；PTC 简单且稳定。像素特征宽度从 4 到 128 试验：太小不足，太大带来额外投影成本，16 已够配合 compact attention。
- 浅层共享 modulation 网络未明显降低质量，深层受限；固定二维位置特征与可学习版本接近，选择固定位置编码。这些是附录中的定性实验，不应当成严格受控的统一结论。

## 五、图表分析

下列使用 PDF v2 图表编号和页码；图 2、3、7 已在第四节讲解，不重复。作者原图/原表可通过每项定位查看，表内数值为为本次研究问题选取的摘要，并非整表复制。

### 5.1 主要结果与消融

| 图表 | 观察和分析 |
| --- | --- |
| [图 1a / 1b，第 1 页](https://arxiv.org/pdf/2511.20645v2#page=1) | a 是原生 1K 文生图样例，不是先 512 再超分；b 对比纯 VAE 重建与 FlowEdit 编辑，背景小字在 VAE 重建列就可能出错。编辑样图说明保留原始内容的优势，而非新生成文字一定正确。 |
| [表 1，第 5 页](https://arxiv.org/pdf/2511.20645v2#page=5) | ImageNet-256 XL 320 epochs gFID 1.61；PixelFlow-XL 1.98、PixNerd-XL 1.93。RAE-XL 1.13，不能称超越所有潜空间模型。 |
| [图 4，第 6 页](https://arxiv.org/pdf/2511.20645v2#page=6) | 256² 类条件样例可检查纹理和物体边界；使用 CFG 4.0，不能和主结果不同 CFG 口径混淆。 |
| [表 2，第 6 页](https://arxiv.org/pdf/2511.20645v2#page=6) | ImageNet-512 gFID 1.81，sFID 5.61、IS 278.6、precision 0.78、recall 0.67。细节与多样性有所改善，不是局部保真指标。 |
| [表 3，第 6 页](https://arxiv.org/pdf/2511.20645v2#page=6) | B/L/XL 的层数和宽度，见 4.6；语义路径明显比像素路径深。 |
| [表 4，第 7 页](https://arxiv.org/pdf/2511.20645v2#page=7) | T2I 512² GenEval 0.78、DPG 83.7、A100 fp16 1.07 samples/s；1024² 0.74、83.5、0.33 samples/s。相比部分像素模型更高吞吐，与 latent 模型仍各有优势。 |
| [图 5a/b，第 8 页](https://arxiv.org/pdf/2511.20645v2#page=8) | 训练步数横轴、gFID 纵轴。a 比较 B/L/XL 各自 patch size，b 固定 p=16 比较模型规模；XL 收敛更好，不能把更多训练迭代收益计为单一模块贡献。 |
| [图 6，第 8 页](https://arxiv.org/pdf/2511.20645v2#page=8) | 512² 类条件图片展示较高分辨率下纹理及边缘（CFG 4.0），定性样图不证明泛化到任意尺寸。 |
| [表 5，第 8 页](https://arxiv.org/pdf/2511.20645v2#page=8) | 固定 80 epochs，基础 patch-only gFID 9.84；+RoPE/RMSNorm 8.53；朴素双路径 OOM；加入 PTC 3.50；再采用 Pixel-wise AdaLN 为 2.36。PTC 解决计算，逐像素调制进一步改善生成。 |
| [表 6，第 9 页](https://arxiv.org/pdf/2511.20645v2#page=9) | 无 PTC 估算 82,247 GFLOPs（OOM）；删除像素 Attention 279 GFLOPs，80 epochs gFID 2.56；完整模型 311 GFLOPs、2.36。说明 compact 全局交互不仅是语义路径重复计算。 |

### 5.2 模型配置、采样与附录消融

| 图表 | 观察和分析 |
| --- | --- |
| [表 7，第 12 页](https://arxiv.org/pdf/2511.20645v2#page=12) | ImageNet B/L/XL 配置、优化参数和 100 steps 推理选择，见 4.6；复现实验对齐 CFG interval。 |
| [表 8，第 12 页](https://arxiv.org/pdf/2511.20645v2#page=12) | T2I 512 与 1024 阶段训练条件不同，后期关闭 REPA，提高时间 shift，默认 25 steps。 |
| [图 8，第 13 页](https://arxiv.org/pdf/2511.20645v2#page=13) | 100 steps、无 CFG 下比较 FlowDPMSolver、Euler、Heun 的 gFID/sFID/IS/precision/recall 随训练变化；FlowDPM 在该设置综合表现较好。不同 solver 的 NFE 不一定相同。 |
| [表 9，第 14 页](https://arxiv.org/pdf/2511.20645v2#page=14) | 80 epoch 最优 CFG 3.25、interval [0.10,1]；320 epoch 最优 CFG 2.75、[0.10,0.90]。并非同一规模越强 CFG 越好。 |
| [表 10，第 14 页](https://arxiv.org/pdf/2511.20645v2#page=14) | GenEval 分解单物体、双物体、计数、颜色、位置、颜色归属。总体分数不能直接代替文字识别或 OCR。 |
| [表 11，第 14 页](https://arxiv.org/pdf/2511.20645v2#page=14) | 80 epochs，去掉 REPA 的 6.58 与使用 REPA 的 2.36 gFID，显示中层语义辅助是关键训练条件。 |
| [表 12，第 15 页](https://arxiv.org/pdf/2511.20645v2#page=15) | DPG-Bench 按整体、对象、属性、关系等维度分析，1K 总分 83.5；不能外推为精确小字。 |
| [图 9，第 15 页](https://arxiv.org/pdf/2511.20645v2#page=15) | 训练成熟度影响采样预算收益，1.6M checkpoint 25 步约 2.50 gFID，100 步 1.61；该模型不是 4-step 蒸馏。 |
| [图 10，第 15 页](https://arxiv.org/pdf/2511.20645v2#page=15) | 调整 N/M 分配，选择 26/4 兼顾训练收敛与最终质量；不是在每一层交替 DiT / PiT。 |
| [图 11，第 16 页](https://arxiv.org/pdf/2511.20645v2#page=16) | PTC 一块压成 1/2/4 tokens 的对照；相同训练下增加 token 数没有提高 FID，更多 token 带来注意力成本。1 token 结果略优，不代表所有任务都应这样压缩。 |
| [表 13，第 16 页](https://arxiv.org/pdf/2511.20645v2#page=16) | 512² 的 120 epochs 对照：p=16 gFID 2.23、p=32 3.78；较大 patch 节省算力但牺牲质量。 |
| [表 14，第 16 页](https://arxiv.org/pdf/2511.20645v2#page=16) | FlowEdit 281 pairs 框外 MSE 0.001522 vs FLUX 0.009105，SSIM 0.8628 vs 0.8254；约 6 倍低 MSE 不等于 OCR 或编辑总体质量升高 6 倍。 |
| [表 15，第 17 页](https://arxiv.org/pdf/2511.20645v2#page=17) | 256² XL 311 GFLOPs 与 latent DiT-XL 238 GFLOPs 为单次前向估算（multiply-add=2 FLOPs），而非端到端 latency。 |
| [表 16，第 17 页](https://arxiv.org/pdf/2511.20645v2#page=17) | p=16 时，256²/512²/1024² FLOPs 分别约 311/1352/7147 GFLOPs；p=32 降低成本，但表 13 显示质量下降。该表为 XL，不是 1.3B T2I 的测量。 |
| [表 17、第 17 页](https://arxiv.org/pdf/2511.20645v2#page=17) | 80→320→800 epochs gFID 2.36→1.61→1.54，训练更久收益递减，不是模型结构单独贡献。 |
| [表 18，第 17 页](https://arxiv.org/pdf/2511.20645v2#page=17) | 256 checkpoint 继续 512 多阶段训练；530 epochs 结果为 1.81，不能与从零训练相同迭代直接对比。 |

### 5.3 补充定性图片

| PDF 图号/页码 | 内容和阅读方法 |
| --- | --- |
| [图 12：第 20 页](https://arxiv.org/pdf/2511.20645v2#page=20) | 文生图生成例子及对应提示词；观察风格、布局、细节，注意不是像素保真 ground truth。 |
| [图 13：第 21 页](https://arxiv.org/pdf/2511.20645v2#page=21) | 额外文生图例子；观察不同内容和长宽比下结构。 |
| [图 14：第 22 页](https://arxiv.org/pdf/2511.20645v2#page=22) | 文生图定性结果；观察复杂主体和纹理而不是只看全局比例。 |
| [图 15：第 23 页](https://arxiv.org/pdf/2511.20645v2#page=23) | 更多文生图样例，展示提示词对齐和风格多样性，不能代替定量文字/细节指标。 |
| [图 16：第 24 页](https://arxiv.org/pdf/2511.20645v2#page=24) | 未筛选的 ImageNet 256² 类条件生成，检查同类内部多样性。 |
| [图 17：第 24 页](https://arxiv.org/pdf/2511.20645v2#page=24) | 未筛选的类条件图组，检查主体典型性和随机样本的细节。 |
| [图 18：第 24 页](https://arxiv.org/pdf/2511.20645v2#page=24) | 未筛选的类条件图组，检查全局结构、一致性。 |
| [图 19：第 24 页](https://arxiv.org/pdf/2511.20645v2#page=24) | 未筛选的类条件图组，结合 Figure 4 看样例稳定性。 |
| [图 20：第 25 页](https://arxiv.org/pdf/2511.20645v2#page=25) | 更多未筛选的类条件图组，检查纹理重复、边缘和背景。 |
| [图 21：第 25 页](https://arxiv.org/pdf/2511.20645v2#page=25) | 更多未筛选的类条件图组，观察同一类别的姿态/背景变化。 |
| [图 22：第 25 页](https://arxiv.org/pdf/2511.20645v2#page=25) | 更多未筛选的类条件图组，检查形状和局部纹理多样性。 |
| [图 23：第 25 页](https://arxiv.org/pdf/2511.20645v2#page=25) | 更多未筛选的类条件图组，不因单张好看样例就断言所有内容都正确。 |

## 六、主要发现

1. PixelDiT 在 ImageNet 256/512 的 1.61/1.81 gFID 说明单阶段直接像素扩散可达到很强的生成质量，但 latent RAE 等仍有优势。
2. 双路径、PTC 与像素 AdaLN 是互补机制：固定 80 epochs，PTC 让 Attention 可运行，逐像素调制进一步由 3.50 降至 2.36 gFID。
3. 1.3B 原生 1K T2I GenEval 0.74、DPG 83.5，支持语义模型可扩展至百万像素；没有原生 4K 训练与同尺寸实验。
4. 框外背景保留定量证据揭示 VAE 影响：无 VAE 对局部编辑有利，但不证明从低清图恢复不存在的字笔画或生成正确文字。
5. 单次前向加速、采样步数以及网络调用数是不同指标。100-step C2I 与 25-step T2I 都不属于训练好的 1–4 step 模型。

## 七、核心贡献

- 像素空间端到端 Transformer：无需图像自编码器重建，RGB 是整个扩散过程的状态。
- 双层设计：全图语义由较深粗粒度 DiT 学习，密集纹理通过较浅 PiT 学习。
- Pixel-wise AdaLN 将语义条件转化成每像素独立调制参数；PTC 将像素注意力缩短为 patch 序列，并通过恢复和残差保留高分辨率状态。
- 在类条件、T2I 与编辑的三个角度证明可行性。没有提出全新公开训练数据集，数据许可及复现边界需核实。

## 八、研究局限

- p=16 时 1K 的 4096 patch tokens 到 4K 的 65536；在相同隐宽下全局注意力 pair 数理论上增至 256 倍。PTC 不自动解决 4K。
- 受模型容量、训练数据质量限制，复杂手部和建筑困难。速度预测深层长训练可能出现 loss spikes；REPA 对稳定性重要。
- v1 不是少步蒸馏，直接截到 4 步不等价于重新训练四步 student。生图时延仍取决于 patch attention、PiT 与 solver。
- VAE-free 并不保证真实高频可辨识，若低清观测中已丢失笔画，生成模型仍可能猜错；小字 OCR、RAW Bayer、Quad-to-Bayer、真实噪声恢复均未经本文验证。
- 模型权重为非商业研究/评估；公开工程应用需检查许可证与数据来源。

## 九、论文总结

PixelDiT 把语义和像素计算拆开，但没有拆成两个独立生成过程。同一张带噪 RGB 先提供全局 patch 语义，再将其作为每像素更新的条件；PTC 仅对注意力支路做压缩，原密集像素状态仍经残差与采样器保持完整。

针对后续研究，可将它视为原生像素生成骨干。建议固定 checkpoint、分辨率、seed 与提示词，对比原版 25 步、直接截断 4 步及真正训练的四步模型；分别测 NFE、包括条件分支在内的算力、端到端时间、精确文字转写、低纹理区域噪声与细纹理。进一步与 RALU/Spectral Tracing 的局部或频域预算分配对照时，要区分分辨率/位置的动态策略与 PTC 本身。对于图像恢复任务应另训练 LQ 条件与目标轨迹，不能把该生成骨干的结果直接视作去噪或超分效果。

原始资料：[论文 PDF v2](https://arxiv.org/pdf/2511.20645v2) · [作者项目](https://pixeldit.github.io/) · [官方实现](https://github.com/NVlabs/PixelDiT)。本报告未执行模型推理或训练。
