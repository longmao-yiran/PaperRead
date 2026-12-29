# PixelPrism: Efficient High-Res Pixel Diffusion with High-Fidelity Preview

> 依据 arXiv v1（2026-12-16 UTC），已融合后续讨论的高低分辨率训练、Prism Branch 内部流程及 RGB 残差公式。原论文为 arXiv 非独占许可；本文使用独立示意图和原图链接，不重新分发论文图像或全文译本。

## 一、论文基本信息

- 主任务：图像生成与扩散基础；标签：像素空间扩散、高分辨率 2K/4K 输出、跨尺度同步、残差细节、推理加速。
- 发表状态：arXiv:2612.27478v1，2026-12-16 UTC（北京时间 12-17），顶会录用未核实。
- 作者、单位：Lehan Yang（University of Virginia、Adobe Research）；Haitian Zheng、Zhifei Zhang、Yiwei Hu、Zhe Lin（Adobe Research）；Daniel Lin（Independent Researcher）；Xin Lin（UC San Diego）；Sheng Li（University of Virginia）。
- [论文](https://arxiv.org/abs/2612.27478v1) · [PDF](https://arxiv.org/pdf/2612.27478v1) · [HTML](https://arxiv.org/html/2612.27478v1) · [项目主页](https://bio.lehanyang.info/PixelPrism/) · [GitHub](https://github.com/Hansxsourse/PixelPrism)
- 代码状态：截至 2026-12-29 未核实可直接执行的 Prism 训练/推理代码或其权重；原文引用的补充材料未包含在该 arXiv v1 主文中。不要将基础模型权重视为 Prism 权重。

## 二、摘要总结

原生像素扩散不依赖 VAE，能避免编解码过程中损失细节，但随着分辨率提升，patch token 数随像素数量增长，全局 Attention 成本变得很高。如果简单增大 patch，模型能够降低序列长度，却可能受到纹理和小结构还原能力下降的影响。另一方面，文生图用户往往需要先尝试提示词或随机种子，再选择某张预览生成高分图，直接为所有候选运行 4K 模型浪费算力。PixelPrism 将生成过程拆成两个分辨率下协作的 RGB 扩散路径：已训练好的低分辨率基础模型负责主体结构和语义，轻量 Prism Branch 根据低分辨率模型每一步的语义 token、干净图估计与当前高分辨率带噪图，预测附加细节。作者利用高斯噪声均值池化后方差缩小的规律推导出两个时间坐标的映射，使上下两个分辨率具有兼容的噪声水平。高分支预测的残差与双线性上采样的低分辨率干净预测相加，再计算高分辨率速度推进自身采样轨迹。由于低分支不读取高分支，可以提前生成和缓存预览轨迹，仅对选中图像进行高分细化。DeCo 512→1K 实验约 2.1 倍加速，PRX-Pixel 1K→4K 实验约 7.3 倍加速，但后者直接外推基线生成失败。该方案直接回应高分辨率计算和预览保真问题，不过不是端到端少步蒸馏，也不是面向既有 LQ 输入的超分模型；小字保真、实际 4K 成本和局部自适应计算还需要进一步验证。

## 三、研究背景

### 3.1 已有研究进展

PixelDiT 通过 patch 路径和 PiT/PTC 兼顾语义及像素细节。对于 16×16 patch，256×256 对应 256 个 patch，1024² 对应 4,096 个，2048² 对应 16,384 个，4096² 对应 65,536 个。

$$
L=\frac Hp\frac Wp
$$

H、W 为图像高宽，p 为 patch 边长，L 为序列长度。边长翻倍对应 L 扩大四倍；普通全局 Attention 矩阵元素数扩大十六倍（仅理论矩阵规模，不等于端到端实际时间）。

增大 patch 可节约 Attention，但损失细粒细节。已有生成后超分、重新加噪进行高分辨率生成的方法只能看到完成的预览像素，可能使对象结构变化或无法充分补充纹理。PixelPrism 关注的是已有像素扩散生成模型内部如何分工，而非固定输入低清照片的复原。

### 3.2 具体科学问题

1. 如何以较低成本生成符合预览的高分辨率图像？
2. 两个分辨率的噪声水平如何同步？
3. 高分支只做细节时怎样利用语义 token，同时不破坏主体和布局？

## 四、研究方法

### 4.1 数据来源和范围

- 基础模型：DeCo（512²），PixelGen、PixelDiT、PRX-Pixel、内部 3B 像素级 DiT；主实验在 DeCo 上训练约 250M 的 Prism。
- 1K 训练数据：[BLIP3o-60k](https://huggingface.co/datasets/BLIP3o/BLIP3o-60k)（[ModelScope](https://www.modelscope.cn/datasets/BLIP3o/BLIP3o-60k)）；2K 使用内部图像，原文未给出公开下载地址。
- 评估：ShareGPT-4o-Image 的 10,000 个 prompt（G10k）；较高分辨率和消融用随机 1,000 个 prompt，统计量不能和 10,000 全集的绝对 pFID 直接比较。
- 指标：native-resolution crop 的 patch FID、DINOv2 特征距离、NIQE；一致性 Cons 为平均池化高分图与低分预览之间的 PSNR，另用 FIDb、DPG 和 GenEval；速度为 A100 batch 1。
- DeCo 1K Prism 训练开销 81.6 H100-hours；主文没有提供完整优化器、学习率、batch、Gaussian blur 核宽分布和所有网络维度，不能以 PixelDiT 默认值代替。

### 4.2 研究方法和模型

#### 4.2.1 总体架构（原论文 §3.1–3.3，图2）

![原创示意：同步低分与高分的每步去噪](images/fig_02_two_branches.svg)

[查看原文图2、§3](https://arxiv.org/html/2612.27478v1#S3)

- **Coarse Branch**：预训练的低分辨率 pixel diffusion 主干，负责全局语义与主体排布。每次前向提供低分辨率干净图估计和最后一层 patch semantic tokens。
- **Prism Branch**：根据当前 HR noisy RGB 和对应低分支的语义条件，对高分辨率 clean estimate 产生 RGB 残差。与最终低分图加一次 SR 不同，两个分支在采样过程中都拥有自己的状态。
- 原生像素域的优势是池化与信号/白噪声关系清晰，不需假设 VAE latent 对空间缩放等变。

#### 4.2.2 Flow Matching 与时间匹配（§3.2，式1）

本文的时间方向是 t=1 纯噪声、t=0 干净图。

$$
x_t^H=(1-t)x^H+t\varepsilon^H
$$

xH 是干净高分辨率 RGB，εH 是逐像素独立标准高斯，xtH 为当前带噪高分图，t 为高分支时间。

设 A 为互不重叠 r×r 的平均池化、r 为长宽放大倍率（不是像素数量倍率）。

$$
x^L=A(x^H),\qquad A(\varepsilon^H)=\frac{\varepsilon^L}{r},\quad\varepsilon^L\sim\mathcal N(0,I)
$$

xL 是低分干净图，εL 是标准低分噪声。由于平均 r² 个独立方差1的值，池化结果方差是 1/r²、标准差 1/r。若原噪声存在非独立相关性，这一关系不一定成立。

$$
A(x_t^H)=(1-t)x^L+\frac{t}{r}\varepsilon^L
$$

池化后的图中，信号系数为 1−t，噪声系数为 t/r，已不能直接按 t 输入原来的低分扩散模型。定义归一化：

$$
c_t=1-t+\frac tr
$$

ct 为两个系数的和，用其缩放池化图，使低分状态回到对应的标准 Flow Matching 参数化。

$$
x_{t'}^L=\frac{A(x_t^H)}{c_t}=(1-t')x^L+t'\varepsilon^L
$$

xt′L 是匹配后的低分 noisy RGB，t′ 是低分时间；从噪声系数求得：

$$
t'=\frac{t}{r-(r-1)t}
$$

r 控制高低分辨率比例，t′≤t，表示平均池化后相对噪声变少。反求高分时间：

$$
t=\frac{rt'}{1+(r-1)t'}
$$

采样中可以保留基础模型原始时间网格，根据此逆映射计算高分支时间，不必另外猜测噪声日程。

| r=2，HR 时间 t | LR 时间 t′ |
|---:|---:|
| 1.0 | 1.0 |
| 0.8 | 0.6667 |
| 0.6 | 0.4286 |
| 0.4 | 0.25 |
| 0.2 | 0.1111 |
| 0.0 | 0.0 |

例如高分支还处在 t=0.6 时，低分支实际在 t′≈0.429。若直接给两个模型相同 0.6，它们观察到的信噪比并不一致。

#### 4.2.3 速度误差拆解（§3.2，式2）

$$
\|\hat v^H-v^H\|^2=\frac{1}{c_t^2}\|\hat v^L-v^L\|^2+\|Q(\hat v^H-v^H)\|^2
$$

- vH/vL 是两种分辨率的真实速度，v̂H 为高分干净估计所换算的速度，v̂L 特指把**该高分干净估计池化**再按低分时刻计算所得速度，并不是无条件等价于另一模型独立预测的低分速度。
- Q 对每个 r×r block 内的像素减去其平均值；第一项对应块均值误差（低频结构），第二项是块内波动（细节）。范数采用对应分辨率的归一化平方误差理解。
- 对于任意误差张量，块均值和减去块均值的残差在各块正交，因而存在上述分解。结合时间映射，可得低分速度误差与高分误差块均值之间的比例。该式证明可以利用低分模型处理均值成分，并为冻结基础模型提供动机，不强制 Prism 的残差均值处处为零。
- 原文将详细证明放于补充材料；这里区分理论分解与实际采样中两条预测轨迹是否完全相等。

#### 4.2.4 Prism Branch 内部结构（§3.3）

![原创示意：从 coarse patch 到 fine children 及像素残差](images/fig_03_prism_branch.svg)

以 PixelDiT 1024²→2048²、r=2、patch p=16 举例：

| 阶段 | 典型 tensor 形状 / 像素覆盖 |
|---|---|
| Coarse noisy RGB | [B,3,1024,1024] |
| Coarse semantic tokens s | [B,4096,C]，64×64 patch；每个 token 对应 HR 32×32 像素 |
| 卷积上采样后的 child conditions | [B,16384,C′]，128×128 patch；每个 child 对应 HR 16×16 |
| HR noisy RGB | [B,3,2048,2048] |
| 4×4 elements | [B,16384,16,48]，每个 element 16 个 RGB 像素，共48个数 |
| Element embedding | [B,16384,16,d] |
| Prism 输出 | [B,3,2048,2048]，RGB 残差 |

1. 输入条件 s 来自 Coarse 最后一层的语义 token，而不是仅用已经完成的 1K RGB。每个粗 token 展开为 r² 个 child，r=2 时为4个。卷积上采样利用邻近 coarse tokens，使四个 child 有不同的空间条件，不是把同一个 token 机械复制四次。
2. HR noisy RGB 本身也进入高分支，切成 16×16 patch，每个 patch 再由16个 4×4 像素元素组成，各自进行 embedding。与粗 token 没有相加的空间位置错配。
3. 四个串行 PiT-style blocks：每个 element 由所属 child 的条件调制；Self-Attention 在 child/patch 间执行，每个 child 只使用一个汇总向量；随后逐 element FFN。不同 patch 的纹理可以通过 Attention 协调，而非各块完全独立。与 PixelDiT 的 PTC 思路相近，但论文没有公开精确压缩/扩展层维度、卷积核或注意力头数，不能直接复制第一代的 4096→1152 参数。
4. 在示例 2048² 下，element 总数 262,144，Attention 序列只有 16,384 个 child，矩阵元素数相对直接 element 全局 Attention 理论减少 256 倍，不代表实际运行时间等比例降低。高分 child 层 Attention 仍随分辨率增长。
5. 输出 head 还原 RGB 残差图（最终与低分 clean estimate 的双线性上采样相加）。文本 prompt 经过 coarse 主干进入语义 token，高分支没有独立文本编码过程。

#### 4.2.5 残差到底体现在哪？（§3.3，式3）

$$
\hat x_0^H=\mathrm{up}(\hat x_0^L)+R_\theta(x_t^H,t,s)
$$

x̂0H 为预测的高分干净图，x̂0L 为同一步低分支的干净预测（不是最终预览），up 为倍率 r 的 bilinear upsample；Rθ 为高分支输出的 RGB 残差；xtH 是当前 noisy RGB，t 为高分时间，s 为匹配时刻低分语义 token。

**Add 在 RGB clean estimate 上，而不是在 noisy xtH、latent 或 token 上。** 两项张量均为 [B,3,H,W]，逐像素逐通道相加。Rθ 输出零初始化，因此开始训练时预测退化为低分干净估计上采样。模型学习补偿其不足，不是直接预测全幅高分图的全部内容。

示意：某低分灰度值上采样后为四个 100，高分支分别预测 −5、+5、−10、+10，相加得到 95、105、90、110。这只是演示残差机制；真实残差可以有非零块均值，同时修正低频误差。没有硬性规定其为固定高通滤波器。

高分支由预测的 clean estimate 回算速度：

$$
\hat v^H=\frac{x_t^H-\hat x_0^H}{t}
$$

v̂H 是噪声流方向的速度，xtH 是当前高分状态，t 为噪声端到干净端的时间。生成积分从 t=1 向0推进；需要区分 clean estimate 的 Add 与 ODE 更新的 Add。

$$
v^H=\varepsilon^H-x^H
$$

vH 为目标速度。因为训练 GT 端已知，所以可以直接监督高分速度。与以单张 LQ 图为直接输入起点的残差复原不是同一个任务。

#### 4.2.6 高低分辨率怎么训练？（§3.4，式4）

是**分阶段训练**，但第二阶段两个分辨率共同执行前向，不是训练两套完全独立再拼接的模型。

- 阶段一：低分基础模型按自己的像素扩散任务预训练。若已经有 DeCo/PixelDiT 等预训练模型直接加载即可，保持权重冻结。
- 阶段二：使用高分真实训练图，采样 t 和 εH，构造 xtH，利用式1得到低分 noisy input 及 t′；冻结 coarse 前向输出 x̂0L 和 s；Prism 用 xtH、t、s 预测 RGB residual 并得到 x̂0H；根据下式反向传播，只优化 Prism Branch θ。
- LR blur：随机一半训练样本先在干净低分图上施加随机尺度 Gaussian blur，再按匹配时刻加相同的关联噪声。HR clean GT 仍保持锐利。原因是基础模型实际生成的低分图比真实 HR 平均池化图更平滑，训练时需模拟这种差异。这里不是将 HR 目标模糊。

$$
\mathcal L(\theta)=\mathbb E_{x^H,\varepsilon^H,t}\|\hat v^H-v^H\|^2
$$

Lθ 是 HR flow-matching MSE，只更新 Prism 的参数 θ。由速度公式可知其误差等价于时间加权的 HR clean estimate 误差；因此固定 coarse estimate 下，理想 Rθ 补偿下式。

$$
R_\theta^*=x^H-\mathrm{up}(\hat x_0^L)
$$

Rθ* 为理想补偿的 RGB 差异、xH 为真实干净图；这是对式3/4的解释，不是论文另加了单独的预计算残差标签或显式高通损失。真正的训练噪声与监督仍按式4。

#### 4.2.7 同步采样、预览缓存与 CFG（§3.4，图1）

![原创示意：低分预览与按选择细化的生成流程](images/fig_01_preview_workflow.svg)

[查看原文图1与完整实验](https://arxiv.org/pdf/2612.27478v1)

初始随机源只有一份高分噪声：

$$
x^H_1=\varepsilon^H,\qquad x^L_1=rA(\varepsilon^H)
$$

x1H 是高分纯噪声、x1L 是通过平均池化再乘 r 得到的低分纯噪声。它们相关联，低分方差恢复到1；这不同于独立采两份同 seed 的不同尺寸张量。

在第 k 个低分求解器时刻 t′k 上，coarse 依据自己的状态求得带文本指导的低分 clean estimate 和条件 token；逆时间映射得 HR 时刻 tk，Prism 计算高分残差，按式3相加，再按各自时间步推进两个分辨率的状态。Coarse 不依赖高分支输出。使用兼容的池化关系和一阶求解器时匹配时间有助于避免结构漂移，但不能假设任意高分残差、插值及求解器都使两幅图逐像素严格相等；实际一致性由 Cons 评估。

残差引导：coarse 正常执行 CFG，PRISM 用条件 coarse token 且 residual guidance=1。记 x̂0L,w 为引导后的低分估计，Ry 为仅有条件高分残差：

$$
\hat x_0^H=\mathrm{up}(\hat x_{0,w}^L)+R_y
$$

w 为低分 CFG 强度，Ry 仅从 conditional tokens 产生。这样高分支每步只调用一次。对高分残差执行额外无条件评估会增加时间且导致边缘 overshoot（表4）。

可先完成低分采样并缓存每一步的估计和 token，同时保留高分初始噪声、时间和求解器信息。用户选择某张低分预览后再通过缓存推进对应高分状态，无需把完成预览重新加噪或重复 coarse 前向。缓存的是整条 coarse 轨迹，不只是一张完成的低分图；同样的初始高分噪声、缓存与求解器才可复现同步采样结果。

#### 4.2.8 其他尺度与加速（§3.5、4.2）

可以训练更大倍率的 Prism；在已适度外推的低分主干上应用 Prism；也可以重复两次 Prism 逐级到 4K。基础模型仍必须提供每步 clean estimate 和 tokens。直接外推到大图有可能发生主体重复；该方法不能凭空纠正低分预览本身的语义错误。

DeCo 默认25步，早期可只运行 coarse，Prism 在最后13或7步才进入，以当前估计初始化 HR 状态。低分预览不变，整体仍有25步；这不是将网络蒸馏成7、4或1步，主文未交代延迟启动的全部细节（补充材料未取得）。

### 4.3 关键分析步骤

**训练**：高分 GT → 采样相关 HR/LR noisy 状态 → 冻结低分基础模型 → 条件 token 卷积上采样 → HR 4×4 elements + 四个 PiT 风格 blocks → 输出 RGB 残差 → 和低分 clean estimate 上采样相加 → HR velocity → MSE 更新 Prism。

**推理**：初始高分高斯 + 池化归一化低分噪声 → coarse 生成及缓存完整轨迹（或同步执行）→ 每个对应去噪时刻 Prism 预测残差 → RGB Add → HR velocity → ODE 更新 → 输出高分图。整个生成原生在 RGB 中执行；不需要 latent-to-RGB VAE。

## 五、图表分析

图1、图2已结合方法解释；以下链接到[原文实验图表](https://arxiv.org/html/2612.27478v1#S4)，图片原版权归其权利人。原文未提供的补充图7/8和表8仅据主文引用说明。

### 图3：局部纹理对比

对同一 coarse 生成内容，放大后的图块展示毛发、绒面、砂粒和皮肤等细节。Prism 能增加相对于双线性低分图的纹理变化，同时尽可能保留原布局。结果是生成纹理，不意味着能恢复未知真实高分像素。

### 图4：训练计算效率

原文将从头联合高分训练的路径与分阶段训练比较，在对应损失处所需计算量降低约1.4倍。不是直接得出所有基础模型的同等训练时间加速；比较还包括训练成本所采用的口径。

### 图5：与 DemoFusion 对照

观察椅子和杯身图案在预览到成图过程中是否变化。重新加噪的 DemoFusion 可能改变内容；Prism 利用原 coarse 轨迹维持一致性。DemoFusion 2K Cons 21.45dB，91% prompts 低于25dB；论文报告约68秒额外细化延迟。

### 图6：速度与质量

(a)(b) 直接外推基础模型与 Prism 在不同尺寸的时间柱状对比，阴影标识直接外推失败；(c) 1K 时间与局部 pFIDphoto 对照。在 4K 下加速明显，但应保留基线生成失败这一限制。不是与已专门训练至4K的所有模型比较。

### 表1：DeCo 512→1K 主结果

| 方法 | 时间 s | pFID4o ↓ | pFIDphoto ↓ | Cons dB ↑ | GenEval ↑ |
|---|---:|---:|---:|---:|---:|
| DeCo 512 + bilinear | 1.12 | 22.96 | 50.59 | 42.02 | 0.826 |
| DeCo native FT 1K | 3.90 | 10.93 | 37.79 | 13.14 | 0.832 |
| Real-ESRGAN | 1.20 | 20.50 | 50.43 | 35.20 | 0.809 |
| PixelPrism 25 | 1.89 | 14.40 | 39.38 | 36.99 | 0.818 |
| PixelPrism last13 | 1.50 | 15.74 | 41.13 | 39.86 | 0.822 |
| PixelPrism last7 | 1.33 | 16.89 | 42.86 | 41.45 | 0.826 |

基准为10k prompts、A100 batch1。PixelPrism 1.89s 相比 native FT 3.90s 约2.1倍；直接低分双线性 Cons更高但细节弱，native FT 局部 pFID 更好却生成不同图像。后段调用更少能减少耗时，细节指标变差而一致性提高。另据主文引用补充表8，真实照片低分回原尺寸测试 LPIPS 0.094 vs 对照0.192，但未验证一般真实 SR、OCR 或 RAW。

### 表2：其他像素基础模型与2K、4K

| 基础/输出 | 直接外推 s | Prism s | Prism Cons dB | 直接外推状态 |
|---|---:|---:|---:|---|
| DeCo 512→2048 | 19.86 | 4.67 | 38.67 | 失败 |
| PixelGen 512→1024 | 3.10 | 1.70 | 35.18 | 可用 |
| PixelDiT 1024→2048 | 16.65 | 9.79 | 39.81 | 失败 |
| PRX-Pixel 1024→2048 | 143.95 | 23.23 | 38.85 | 重复主体 |
| PRX-Pixel 1024→4096 | 1163.11 | 160.42 | 38.85 | 失败 |
| In-house 512→2048 | 108.33 | 13.99 | 42.37 | 质量弱 |

PixelDiT 专项：基础 1K + 双线性时间3.12s、pFIDphoto 69.52、pFD 480.7、Cons 36.57；Real-ESRGAN 3.46s、71.02、549.9、32.45；Prism 9.79s、64.38、472.8、39.81。这里直接2K是未经2K训练的外推，不等同于 NVIDIA [PiD 专门微调的 native 2K PixelDiT](https://arxiv.org/abs/2605.23902)。PRX-Pixel 的 4K 结果是两次 Prism 的结果；**不是 PixelDiT + Prism 4K 的量化结果**。图1的 4K 预览示例是另一设置：2K 预览与4K细化，报告9.8倍预览、2.8倍最终加速及50.7dB中位一致性，不能与表2混用。潜空间 SDXL/FLUX 的 cascade 在本表是独立对照，不是 Prism 的训练基座。

### 表3：高分支 element 大小与条件消融

| element | 参数 M | 训练 img/s | 推理 s | pFID4o |
|---|---:|---:|---:|---:|
| 2×2 | 854.6 | 4.9 | 3.47 | 23.96 |
| 4×4 | 250.3 | 15.5 | 1.89 | 24.30 |
| 8×8 | 99.3 | 28.8 | 1.50 | 25.45 |
| 16×16 | 61.8 | 34.8 | 1.42 | 28.03 |

以上为1k prompts子集，故不可与表1绝对分数对比。4×4在细节与训练/推理开销之间折中；仅输入粗像素、不读 coarse tokens 时 pFID4o 从24.30变为25.88；不做 LR blur 时25.62、pFIDphoto从49.60变为51.01。单像素 element 的受控 PiT 与 DiT 比较说明 PiT 在 pFID4o、NIQE 更优（25.88 vs28.03；5.02 vs5.22），不是直接与默认4×4比较。

### 表4：时间匹配与残差引导

| 变体 | 表中 NFE | 时间 s | pFID4o | Cons dB | edge overshoot |
|---|---:|---:|---:|---:|---:|
| 原始 grid 同步 | 50 | 1.89 | 24.30 | 36.93 | 2.81 |
| 错误地使用 HR 时间 grid | 50 | 1.89 | 24.70 | 19.02 | 2.83 |
| 完成低分图再 re-noise | 100 | 2.92 | 31.61 | 57.44* | 1.84 |
| 训练使用独立 LR 噪声 | 50 | 1.89 | 26.53 | 36.35 | 2.30 |
| residual CFG=4 | 50 | 2.43 | 23.76 | 33.68 | 5.33 |

* 两阶段 re-noise 实验按构造固定 block means，因而高 Cons 并不表示细节更好。表中 NFE 是作者口径（25步 coarse CFG 对应50），不能忽略 Prism 每步的额外前向。实际 residual CFG 增大时还要执行无条件 Prism，耗时和过冲上升。错误时间匹配造成结构明显漂移。

## 六、主要发现

冻结低分模型并通过关联噪声/时间匹配驱动高分支，既提供可独立生成的预览，又增加高分纹理。1K 全链路速度优于文中 native DeCo FT，PRX-Pixel 外推到4K时避免了失败，PixelDiT 仅实测1K→2K。条件 token、4×4 element、LR blur、残差 CFG=1 都有实验依据。结果依赖基础模型和目标尺寸，不能泛化成所有基础模型均达到相同加速。

## 七、核心贡献

- 从 pixel-space 平均池化推导跨尺度 RF 时间映射和速度误差分解。
- 复用冻结低分基础模型，轻量高分支从每步语义 token 与 noisy RGB 预测 RGB residual。
- 低分预览和高分生成共享随机源、时间映射及轨迹，可先看预览再选择细化。
- 使用残差 CFG 与后段调用控制开销，并验证多种像素级基础模型。

## 八、研究局限

1. 细节只受低分语义先验与生成分布约束，预览中的小字可能不可识别，无法保证准确补全。
2. HR 分支仍对全图执行计算，不按局部频率、纹理或噪声程度分配算力。背景平滑与小文字并存时，全局频率统计不足以决定细节预算。
3. 4K 160.42s 说明延迟仍高；直接基线失败导致加速倍数不能与成功的 native 4K 模型等价比较。
4. 未验证真正1–4步联合蒸馏；少调用 Prism 不等同于全链路少步。
5. 训练用2K数据及可运行 Prism 权重未核实公开，部分实现依赖未取得的补充材料。
6. 可考虑受控实验：同一 GPU、prompt、初始噪声与输出分辨率下，对照训练好的 PiD native 2K 与 Prism；再固定 NFE 和细节预算引入局部频域/SNR自适应；最后研究真正的四步训练蒸馏。对照应包含小字转录、纹理、跨 patch 接缝、预览 Cons、GPU峰值显存与完整端到端耗时。上述是研究建议，不是论文已完成的结果。

## 九、论文总结

PixelPrism 的核心不是训练一个超分模型专门处理完成的低分图片，而是在 RGB 扩散的每一步，把低分辨率 clean estimate 和跨尺度语义条件用于高分辨率 RGB residual 预测。Coarse 预训练后冻结；Prism 在目标分辨率训练，输入 HR noisy RGB、匹配时刻及细化 token，输出残差与 upsampled coarse clean estimate 做逐像素 Add，再通过速度推进 HR 状态。这个设计给高分辨率像素生成提供了可复用的分工方式。若目标是原生2K/4K加真正1–4步，仍须结合额外蒸馏训练与局部算力分配验证。
