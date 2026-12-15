# 面向快速扩散的频谱追踪｜中文译文

原文：**Spectral Tracing for Fast Diffusion**，Ting-Hsun Chi、Brian Chao（共同一作）、Lior Yariv、Howard Xiao、Gordon Wetzstein，Stanford University。  
版本：[arXiv:2612.12113v1，2026-12-07](https://arxiv.org/abs/2612.12113v1)｜[原文 PDF](https://arxiv.org/pdf/2612.12113v1)。  
非官方翻译，图表由原文裁剪，数值及参考文献书目信息保留原文；译文和图表裁剪属于改动，不代表原作者认可。原文及本改编按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 分享。

## 摘要

渐进分辨率采样器让早期去噪在低分辨率进行，从而加速扩散模型。这是因为扩散图像生成在频率上由粗到细，高频直到较晚才从噪声中显现。现有采样器通常手工选定少数阶段，例如四分之一、二分之一及全分辨率，再用精心调节的参数或大样本统计确定上采样时机，并让所有样本采用同一计划。

我们提出 Spectral Tracing，一种无需训练的采样器。它根据每个样本的频谱前沿来扩展 latent；前沿指从噪声中显现的最高频率。每一步，方法根据已经比较干净的低频推断当前 latent 的 Nyquist 频率（可表示的最高频率）处的功率；一旦该频率显现，方法就增加网格。阶段数与阶段尺寸不再需要预先设定，而是在采样中逐样本确定。FLUX.2 [klein] 在 2048² 生成自然图像时，速度相对全分辨率采样提高约 4.7 倍，图像质量相近；在相同速度下优于若干其他免训练加速方法。

![图 1](images/fig_01.png)

**图 1．跟踪每个样本的频谱前沿。** 左：单样本各去噪步及空间频率的信噪比。每一步的前沿是 SNR 超过门槛的最高频率；下方红色由信号主导，上方蓝色由噪声主导。不同内容的前沿不同，采样前未知。全尺寸去噪会对被噪声主导的部分（阴影）进行计算；本文在线估计该前沿，按黄线扩展潜变量。右：若干编号步骤解码后的带噪 latent，对比全尺寸采样与本文的渐进轨迹。

## 1. 引言

图像和视频生成模型提供了新的创作能力。但更高的分辨率、帧率与更长的上下文，让扩散 Transformer 的 token 计算显著增加。扩散模型的频谱自回归特性提供了降低计算量的机会。自然图像频谱呈幂律衰减，扩散去噪通常先确定低空间频率，再确定高频。免训练的渐进采样器据此在低分辨率运行早期步骤，之后上采样。

![图 2](images/fig_02.png)

**图 2．去噪的频谱图分析。** (a) 每一列是一个去噪时刻的径向谱，颜色表示该环的 SNR。全尺寸采样在被噪声主导的频率消耗计算。(b) 以各方法每步 latent 的 Nyquist 为曲线，其短边决定可表示的频率范围和 token 量；纵轴按单步计算量缩放，曲线下的面积对应总计算量。灰色阴影突出其他方法相对本文在噪声主导区域的多余计算。(c) 低细节样本的高频较迟显现，高细节样本较早显现，本文相应地提前或延后扩容。

现有方法都假设分辨率日程在采样启动前就已决定：它可能来自参数搜索，也可能来自拟合数据集。浪费有两方面。首先是升到多大：固定的倍增阶段一下子引入大量频率，其中不少还会在之后多步中被噪声主导；增加阶段虽能节省计算，却需要更多人工设定。其次是何时提高：SPEED 等按整个数据集在当前 Nyquist 处的平均功率定时，而这个功率随图而异。雾湖或失焦背景的高频弱，升档太早会浪费加速潜力；砖墙、密集叶片和小文字的高频强，平均日程反而给了太少的高分辨率细化步骤。

本文有两个出发点。首先，已经去噪的低频足以通过闭式估计器推断边界频率的功率；去噪器本身已经给出干净端点的预测，无需增加网络调用。只要边界开始显现，更细的新频率就将超出现有网格，因而必须扩容。其次，同一估计器可以测试任意候选环，跳出固定档位的限制，只增长到覆盖前沿所需的尺寸。阶段数量、大小和时机成为采样的结果。

图像上，方法相对全分辨率快约 4.7 倍，并在平滑场景中取得较大的收益。双向 Wan2.2-TI2V-5B 与自回归 Self-Forcing 视频上，分别快 1.46 和 1.42 倍。相对单独的步数蒸馏、TeaCache、SpargeAttn，组合后分别再快 2.5、2.8、4.0 倍。

贡献包括：用频谱图确认全尺寸去噪在噪声区域的计算开销；提出在线跟踪频谱前沿、尽可能使用小网格的渐进采样器；在图像、双向视频和自回归视频的预训练模型上检验速度与质量。

## 2. 相关工作

**扩散中的频域设计。** 低频先于高频生成启发了小波、DCT 空间扩散、损失频率重加权、自编码器正则化及噪声调度。小波和 DCT 域扩散模型通常从头训练，不能直接迁到现有网络。这些设计大多改善收敛或质量，SPEED 则直接利用谱来降低计算，但其阶段划分和目标尺寸仍需设定。

**渐进采样。** 一些免训练分辨率外推方法先生成完整的较低分辨率图，再把它用于生成更大图像，因此节省有限。渐进式采样在单条轨迹中改变网格。一些方法需专门训练，另一些复用预训练网络；有的还能逐样本挑出应优先上采样的 token。然而阶段尺寸、数量和切换时机通常仍由全局参数或统计共享，本文则在线选择。

**其他效率方向。** 快速 ODE 求解器、一致性模型、蒸馏减少调用次数；特征缓存重用中间结果；token 合并、混合分辨率和稀疏注意力减少计算。这些改动与本文在线选择扩容时机及幅度互补。

## 3. 频谱追踪

每个采样步都应用同一个原则：将网格增长到下一步预计的频谱前沿。当前网格已覆盖前沿时不变。下文先定义任务、再给出功率估计和换档方法。

### 3.1 预备知识

**流匹配。** 干净 latent x₀ 和高斯噪声 ε 形成线性路径（式 1）：

$$
\mathbf{x}_t=(1-t)\mathbf{x}_0+t\boldsymbol{\epsilon}
$$

预测速度是 ε−x₀，采样从 t=1 向 t=0 求解速度 ODE。图像与视频模型通常在自编码器的 latent 空间用 DiT 做速度预测；网格较小意味着 token 较少、单步开销较低。

**渐进采样。** 全尺寸 latent 为 H×W，短边 N。频率 ω 按每幅图的周期数计算，以便不同尺寸共享频率坐标。环内积是在所有通道和径向环内对正交 2D FFT 复系数乘积求平均。Pω 是最终完整样本的同环功率。阶段 i 的尺度 sᵢ 决定尺寸及短边 nᵢ，其 Nyquist 截止频率为 nᵢ/2。转换时扩大网格并为新频带补噪声。允许给定的速度误差 δ 时，安全变换时间由式（2）给出：

$$
\mathcal T_\delta(P)=\left(1+\sqrt{\frac{\delta}{P(1+P-\delta)}}\right)^{-1}
$$

Tδ 随功率 P 增加。其反函数 F(t) 是时刻 t 刚从噪声中显现的最小功率。前沿取为达到该噪声底的最高频率：

$$
\omega^*(t)=\max\{\omega:P_\omega\geq F(t)\}
$$

上述式（3）的 ω* 决定所需的潜变量带宽。过去的方法为所有样本固定阶段及切换：SPEED 采用四分之一、二分之一、全尺寸，并根据平均谱决定时机；Bottleneck 前段全尺寸、中段半尺寸、尾段全尺寸；RALU 含混合网格的半尺寸阶段，在该阶段让检测到的边缘 token（约 30%）用全尺度处理。它们还需要阶段步数、时间偏移及重新加噪程度。本文将阶段大小和时机交给逐样本的在线估计。

### 3.2 功率估计

![图 3](images/fig_03.png)

**图 3．每步的频谱追踪。** 在同一个 102² latent 上，深青色点表示低频可靠读数，虚线为推断的高频谱。第 39 步边界功率低于下一步的门槛，保持原尺寸；第 41 步达到门槛，找到下一个能刚超过前沿的合法尺寸 110²。在原网格完成该步，然后扩大。

真实的全尺寸功率 Pω 在较小 latent 中不可观测，因为网格仅能表示 Nyquist 以内的频率，而预测需要该边界或更高处的功率。方法先从较可靠的环取得低频观测，再利用跨频率的相关性估目标环。

**可靠观测。** 边界尚被噪声支配时，在那里直接读取极不稳定；已显现的低频环更稳。用去噪器的输出得到干净端点估计，再计算式（4）的交叉功率：

$$
\hat{\mathbf{x}}_0(t)=\mathbf{x}_t-t\mathbf v_\theta(\mathbf{x}_t,t)
$$

其中 x̂₀ 为估计，vθ 为本次求解已有的速度输出。

$$
C_\omega(t)=\frac{\mathrm{Re}\langle\mathbf x_t,\hat{\mathbf x}_0(t)\rangle_\omega}{1-t}
$$

其中环内积取两份状态的对应频率系数的交叉乘积。x̂₀ 的功率向下偏差，而交叉功率在理想条件下是小 latent 干净谱的无偏估计。仍需通过针对尺度 s 标定的仿射变换映射到全尺寸功率（式 5）：

$$
\widehat{\log P}_\omega=\mathcal M_s\!\left(\log C_\omega(t)\right)
$$

ℳₛ 给出从小分辨率对数功率到全分辨率对数功率的校准，不直接把两处谱视为相同。

**目标频率功率推断。** 用协方差核描述全尺寸对数功率的跨频率相关性。基于可靠环观测，通过极大似然获得目标环的对数功率均值 μ、标准差 η；近似为高斯后，将相应的对数正态分布众数作为功率估计（式 6）：

$$
\widehat P_{\omega_{\mathrm t}}(t)=\exp(\mu-\eta^2)
$$

ωₜ 是目标，η² 为估计不确定性。完整估计器见补充材料。

### 3.3 增长至估计的前沿

下一步 t′ 所需尺寸是能表示所有显现频率的最小网格，其 Nyquist 刚越过估计的前沿。更小会丢信号，更大则计算仍是噪声的频率。逐个测试从当前 n 起、以 tokenizer 所允许的 Δ 增长的候选 m，取第一个满足式（7）的边长：

$$
n'=\min\{m\geq n:\widehat P_{m/2}(t)<F(t')\}
$$

若找不到就选最终尺寸 N。若当前 Nyquist 仍低于功率门槛，则保持 n；否则先走到 t′ 再按 n′/n 做 SPEED 的频谱噪声扩容，见附录 B.1。使用 t 时已有的观测，不需再调用模型；每步做判断，并保持基本求解器及噪声日程。

## 4. 实验

### 4.1 实验配置

图像使用 Aesthetic-Train-V2 的图文描述，以 600 次生成标定本文统计和 SPEED 平均谱，再从剩余描述中抽取 20,000 条测试提示。视频使用 MovieGenBench 前 200 条提示，每条生成一个视频，并使用 VChitect-T2V-Dataverse 的 400 个提示标定。

图像基线包括 RALU、Bottleneck、SPEED 及特征缓存 TeaCache。SPEED 用两阶或三阶，其他方法遵循原阶段及超参数；对照时，给每种方法调整一个参数以匹配本文的平均速度。视频对照全尺寸生成。图像指标为 ImageReward、HPSv2.1、LAION 美学、CLIP-IQA/CLIP-IQA+、TOPIQ 和 NIQE。计时相对同分辨率全尺寸采样，使用端到端实际时间。

### 4.2 实现细节

图像使用未对步数和引导做蒸馏的 FLUX.2 [klein] Base 9B，主评估 2048²，附录提供 1024²，图 4 另展示 4096²。本文在 2048² 从 64² latent 开始，1024² 从 32² 开始；最小增量为两个 latent 单位。视频使用双向 Wan2.2-TI2V-5B 和基于 Wan2.1-T2V-1.3B 蒸馏的自回归 Self-Forcing。所有墙钟计时用 NVIDIA B200。额外设置见附录。

![图 4](images/fig_04.jpg)

**图 4．图像生成定性基线对比。** 上两排 2048²、下两排 4096²，比较全尺寸、TeaCache、Bottleneck、RALU、两阶段 SPEED 和本文。加速基线按提示集合匹配平均时间；同一行采用相同提示和噪声。图中数字表示单样本相对同输出分辨率的加速。较平滑的例子通常得到更高收益。

### 4.3 图像生成结果

![表 1](images/table_01.png)

**表 1．2048² 定量比较。** 随机、高功率前 5% 和低功率后 5% 分组，各取 1,000 条。IR 为 ImageReward，H2.1 为放大 100 倍显示的 HPSv2.1，Aes. 为 LAION 美学，CQA 和 CQA+ 为对应质量分，Spd. 为墙钟加速。两阶段 SPEED 即使用最快配置也达不到本文的匹配速度。

总体相对全尺寸快 4.73 倍，质量相近。相同耗时下，TeaCache、Bottleneck 和 RALU 的图像质量明显下降，SPEED 与本文相近。默认 SPEED 明显慢于本文。低功率后 5% 得到 5.45 倍，高功率前 5% 更早升档，得到 3.94 倍。

![图 5](images/fig_05.jpg)

**图 5．低功率图像的定性结果。** 同一初始噪声和提示，对比 2048² 全分辨率与频谱追踪；纯背景、雾、开阔沙漠等大块平滑内容让高频较晚显现，因此加速幅度较大。

### 4.4 视频生成结果

![图 6](images/fig_06.jpg)

**图 6．视频定性对比。** 上为全尺寸，下为本文，同提示和噪声。左为 720p Self-Forcing，右为 704p Wan2.2；按 0 秒、2.5 秒和 5 秒截帧。本文首帧的数字是对应片段的加速。

![表 2](images/table_02.png)

**表 2．约 720p 的视频定量结果。** 在 200 条提示上比较双向 Wan2.2 和逐块生成的 Self-Forcing。VQ、DOVER、Img. 为画质，MQ、Dyn. 为动作；倍率相对于全尺寸。

只增长空间大小，不改变帧数。双向 Wan 在原生 704×1280 下快 1.46 倍，在约两倍原生尺寸下快 1.90 倍；自回归四步 Self-Forcing 在约 720p 快 1.42 倍。视频模型远低于训练尺寸时布局较差，起始边长到目标约只增 1.5 倍（静态图为 4 倍）；同时 Wan 的 VAE 每帧已压成约 22×40 个 token，进一步节约的空间较小。

### 4.5 消融研究

![表 3](images/table_03.png)

**表 3．2048² 随机组的消融。** 逐一移除功率映射、目标频率推断或逐样本调度；平均频谱行的 IR 差异不显著，其他下降显著。

去掉映射意味着把小 latent 的功率直接当成全尺寸功率；直接看 Nyquist 意味着不从可靠低频推断。两者会低估或增大估计噪声，使网格扩展太迟。用样本平均谱确定共享计划可匹配平均阶段数和墙钟耗时，但质量低于逐样本估计。

### 4.6 与其他加速方法组合

![图 7](images/fig_07.jpg)

**图 7．2048² 的组合加速。** 上排为四步蒸馏、TeaCache、SpargeAttn，底排分别叠加本文。白字对比全尺寸，黄字表示相对原加速器的额外收益。

步数蒸馏减少迭代，特征缓存在步间复用，中间稀疏注意力跳过部分计算，与本文压缩每步网格互补。画质相近时，相对各自单独的方法，叠加后分别快 2.5 倍、2.8 倍和 4.0 倍。

## 5. 讨论

**局限和未来工作。** 当前只在空间频率上追踪；视频时间频率的统计不同，可扩展到时空频谱。前沿衡量每个时间已经决定的信号比例，也可能在图像各处不同。空间自适应采样器已有按区域改变 token 密度的能力，可引入局部前沿在线决定密度。类似思路也可能应用于有衰减谱的连续扩散模型，例如音频改变采样率，连续扩散语言模型增大序列长度。

**结论。** 全尺寸去噪在噪声主导的频率上消耗大量计算。本文的免训练渐进采样器用在线估计按样本确定每步所需最小 latent，在图像和视频生成中提高速度，同时达到与全尺寸采样相近的质量。

## 附录 A．额外实验设置

### A.1 骨干与 A.2 采样器配置

评估使用一个图像骨干和两个视频骨干。FLUX.2 [klein] Base 9B 用于图像；Wan2.2-TI2V-5B 用双向注意力一起去噪全部帧；Self-Forcing 从 Wan2.1-T2V-1.3B 蒸馏成每块四步的因果采样器，每块三帧 latent。

![表 S1](images/table_s01.png)

**表 S1．采样器设置。** 同模型的所有比较共享文本表示与基准设置。DiT 每 2×2 个 latent 打包一个 token，因此短边最小合法变化是 2。两个图像输出 1024²、2048² 分别由 32²、64² latent 起步，最终为 128²、256²。Wan 分别从 30×54 长到 44×80、从 44×80 长到 90×160，最终输出为 704×1280、1440×2560。Self-Forcing 分块从 60×104 起步，按测试输出增长到 90×156 或 136×234。FLUX.2 与 Self-Forcing 的 VAE 空间下采样 8 倍，Wan 为 16 倍；Self-Forcing 采用蒸馏，不使用引导。

### A.3 数据和提示集合

使用 Aesthetic-Train-V2 的图像与描述进行校准和评估。由 600 条描述生成的同批样本用于两个分辨率的标定。剩余描述中随机抽取 20,000 条测试提示，每条种子固定。视频用 extended MovieGenBench 前 200 条，每条一段视频；标定另用 VChitect-T2V-Dataverse 的 400 条描述进行全分辨率生成，与测试不重合。相同比较各行使用相同提示和种子。

### A.4 基线配置

保留发表的设置，每个基线只变一个参数来贴近本文平均端到端时间。

![表 S2](images/table_s02.png)

**表 S2．等时延参数。** RALU 保持三阶段步数比例 5:6:7，只改变总步数（各档允许一步舍入）；Bottleneck 按原始 [6,20,8] 缩放阶段步数，保持尺寸比例、时间偏移和再加噪后的比例；TeaCache 在留出提示上拟合预测变化的多项式，扫描并插值跳步阈值。SPEED 可用两阶或三阶 DCT 扩容，整体谱与本文用同一校准集。两阶在 1024² 由 64² 到 128²，在 2048² 由 128² 到 256²。三阶分别为 32²→64²→128² 和 64²→128²→256²。默认 δ=0.01；匹配时延时提高 δ 来延后升档。两阶段在 2048² 即使使用 δ=0.16 的最快设置也无法到达本文速度。

### A.5 评估协议

图像用官方权重和实现逐图评分后算集合均值。ImageReward v1.0 和 HPSv2.1 读取提示，LAION v2 美学用 CLIP ViT-L/14；这些模型内部将输入缩到 224²，主要关注构图和整体外观。PyIQA 的 CLIP-IQA、CLIP-IQA+、无参考 TOPIQ、NIQE 接收原来的生成分辨率。方法间用相同提示与种子。

视频用三个官方评测套件，报告 200 条提示的平均。VideoAlign 以 2 fps 取帧，量化画质、动作和文本一致性及其和；DOVER 统计技术分、美学分和总分，其中技术视角随机取片段，应比较多视频均值。VBench 实测主体一致性、背景一致性、运动平滑、时间闪烁、动态程度、美学和成像质量。1440×2560 视频的 VBench 在经 Lanczos 缩到 720×1280 的无损副本上评估，其他大小按原尺寸评估。

所有计时在无其他进程的同一 B200 上依次执行。从编码文本到解码视频或图像，含在线功率估计及所有扩容；GPU 同步，丢弃一次暖机。速度比是同提示平均时间的比例。

## 附录 B．额外实现细节

![表 S3](images/table_s03.png)

**表 S3．参数。** 列出误差容忍度、起止网格、边长增量及基准时间；VAE 往返误差、可靠环、对数谱均值和标准差、跨尺度映射、频率相关长度依模型及分辨率做一次离线标定；噪声阈值及切换时间由公式给出。

### B.1 频谱噪声扩展

谱自回归及切换时间推导来自 SPEED。扩容时先对当前状态做 DCT，保留低频系数。新高频使用与粗尺度起始噪声来自同一份全分辨率随机抽样的 DCT 系数，据切换时间 tᵢ 缩放后补入。逆变换得到大网格状态。新增噪声改变了噪声程度，应对齐幅度和时间（式 S1）：

$
\tilde t_i=\frac{rt_i}{1+(r-1)t_i}
$

其中 r 是新、旧尺度之比，t̃ᵢ 是恢复去噪的时间。

$
\tilde{\mathbf x}_{\tilde t_i}^{s_{i+1}}=\frac{r}{1+(r-1)t_i}\mathbf x_{t_i}^{s_{i+1}}
$

右端是逆变换后的未校正大尺寸状态。DCT 补频可以按任意合法比例保留小网格频谱，本文原样沿用扩容，只把比例改为逐样本在线决定。

### B.2 功率估计

每个测试尺寸只需要知道其 Nyquist 目标环的全尺寸功率。标定阶段，先解码最终生成 latent，再重编码，得到全尺寸参考谱；另对输出做面积下采样后编码，作为小尺寸观测。无需用生成过程中的完整轨迹训练网络。

**环内积。** 频率半径按每幅图周期数标定并四舍五入至整数 ω，得到频率集合 𝓡ω。每个通道的正交 FFT 系数作共轭乘积，跨通道与环内频点平均（式 S2）：

$
\langle \mathbf f,\mathbf g\rangle_\omega=\frac{\sum_{\xi\in\mathcal R_\omega}\sum_{k=1}^{n_{\mathrm{ch}}}\hat f(\xi,k)\overline{\hat g(\xi,k)}}{n_{\mathrm{ch}}|\mathcal R_\omega|}
$

f̂、ĝ 分别为输入 f、g 的 FFT 系数，k 为通道。正交规范下白噪声每个频带有单位期望功率。

**噪声底。** 时刻 t 的信号项与噪声项的平方系数比 q(t) 由线性路径确定：

$
q(t)=\frac{(1-t)^2}{t^2}
$

q 是 SNR 中与时间有关的因子。对式（2）反解得到式（S3）：

$
F(t)=\frac{\sqrt{(1-\delta)^2+4\delta/q(t)}-(1-\delta)}{2}
$

δ 为速度误差容忍度，F 在 t 从 1 下降到 0 时由无穷大降到零。幂律描述的是总体趋势；低功率样本比平均更晚跨越门槛，高功率样本更早。

**第一步：可靠功率观测。** 平方损失训练的去噪器近似后验均值。理想后验均值的功率缺少后验方差，因此会低估干净功率。条件期望的塔式法则表明，带噪状态与精确后验均值的交叉期望，等于带噪状态与干净目标的交叉期望；独立零均值噪声的交叉项消失，剩下乘以 1−t 的目标干净功率。这说明式（4）在理想前向过程上期望无偏。实际轨迹中，前几步以后环平均读数已接近最终平均功率，而直接对后验均值取功率仍偏低。

![图 S1](images/fig_s01.png)

**图 S1．真实轨迹中的交叉功率。** 1,000 条轨迹以 64² latent 开始。对环 2 至 32 取各时刻的平均读数与最终平均功率之比，折线为跨环中位数，阴影为 25%–75% 区间。

可读环不仅要高于噪声，还应超出 VAE 往返测量误差。相对误差 εω 为样本 VAE 往返残差的环功率和除以该环总干净功率。以当前边界按平均谱开始显现的时间 t꜀ 为基准，对已形成的可靠频率选取从 2 开始的连续频段；式 S4 用环的平均功率、时间因子与 VAE 误差决定可用上界。将 t꜀ 定为平均边界功率对应的切换时间，按式（S4）选择可靠环：

$
\mathcal W_n=\{2,\ldots,\omega_{\mathcal W}\},\qquad \omega_{\mathcal W}=\max\{\omega:q(t_c)\bar P_\omega\geq\varepsilon_\omega\}
$

q(t꜀) 与平均环功率 P̄ω 的乘积是参考时刻的环 SNR，εω 是 VAE 相对往返误差。每步 Cω≤0 的环不取对数，予以剔除。低频能比直接测边界提供更稳定的输入。

![图 S2](images/fig_s02.png)

**图 S2．首次扩容的估计与事后参考的偏差。** 对比直接边界估计、去掉 VAE 映射和完整估计的首次扩容误差；后两种简化基线更易扩容过迟。

**小尺寸到全尺寸。** 设 mω 为全尺寸对数功率均值，dω 为样本相对均值的偏差；小尺寸功率模型是式（S5）：

$
\log P_\omega^{(n)}=m_\omega+a_\omega+\lambda_\omega d_\omega+e_\omega
$

aω 是均值偏移，λω 扩缩偏差，eω 是映射误差；其协方差记作 R。以小尺寸与全尺寸同频环数据做回归拟合 a、λ，R 取残差协方差。

![图 S3](images/fig_s03.png)

**图 S3．不同分辨率间的 VAE 映射。** 同一全尺寸图像经面积下采样、编码到各尺寸后的环功率并不相同；颜色区分大小，给出均值及分位范围。

扣除期望的小网格功率，得到式（S6）的读数：

$
y_\omega(t)=\log C_\omega(t)-m_\omega-a_\omega
$

yω 由 λωdω、VAE 映射误差及读数噪声构成。主文的全尺寸映射等价于把 yω 除以 λω 后加回 mω。读数噪声来自随机项与估计的交叉乘积；环中有 Nω 个通道频点，已显现的频带上，式（S7）的对数功率标准差近似为：

$
\nu_\omega(t)\approx\frac{1}{\sqrt{N_\omega\,\mathrm{SNR}_\omega(t)}}
$

其中 SNRω 是时间因子 q 乘期望小尺寸功率；系数越多、信噪比越高，读数越可信。早期读数不可靠，目标估计将更不确定，升档会等待。

**第二步：外推到目标环。** 不同频率的功率偏差会一起变化，频率距离按对数尺度计。拟合目标频率特定的相关长度 ℓ，得到指数协方差（式 S8）：

$
K_{\omega\omega'}=\sigma_\omega\sigma_{\omega'}\exp\left(-\frac{|\log\omega-\log\omega'|}{\ell_{\omega_{\mathrm t}}}\right)
$

σω 是全尺寸该环对数功率的标准差。令 dₜ 表示目标频率相对均值的偏差。给定 dₜ 后，y 的条件均值为 b 乘 dₜ，第 ω 项系数（S9）为：

$
b_\omega=\lambda_\omega K_{\omega\omega_{\mathrm t}}/K_{\omega_{\mathrm t}\omega_{\mathrm t}}
$

条件协方差 Σ 由条件化后剩余的环间变差、映射残差和独立读数噪声三部分构成（S10）：

$
\Sigma=\Lambda\left(K_{\mathcal W\mathcal W}-K_{\mathcal W\omega_{\mathrm t}}K_{\omega_{\mathrm t}\mathcal W}/K_{\omega_{\mathrm t}\omega_{\mathrm t}}\right)\Lambda+R_{\mathcal W\mathcal W}+\mathrm{diag}(\nu^2)
$

Λ 是 λ 的对角阵，𝒲 是参与估计的可靠环集合。对目标偏差最大化条件似然得到广义最小二乘估计（S11）：

$
\widehat d_{\omega_{\mathrm t}}=\frac{b^\top\Sigma^{-1}y}{b^\top\Sigma^{-1}b}
$

其中 η 是信息量 bᵀΣ⁻¹b 的平方根倒数；将目标环均值 mωₜ 加回偏差即得 μ。将估计离散过程整理为算法 1：

1. 接收 xₜ、x̂₀、时间 t、当前短边、目标环及标定统计；选交叉功率为正的可靠环。
2. 对各环计算对数读数，扣去期望小尺寸均值，并从环系数数量、时间和谱功率估计读数噪声。
3. 构造跨环相关矩阵，求给定目标环功率时的条件均值系数 b 及协方差 Σ。
4. 令信息量为 bᵀΣ⁻¹b；将 bᵀΣ⁻¹y 除以信息量并加目标均值作为 μ，返回 μ 和标准误 η。

**点估计与开销。** 既然网格只会增大，误高估会让后续一直用较大网格。故用对数正态众数折扣不确定性。每步只做 FFT、环归约与线性求解，不多跑去噪器。附录的事后 oracle 用噪声匹配的全尺寸成图读取真实边界功率。对 2048²，从最低到最高边界功率十分位，其首次扩容约从第 35 步提前到第 25 步，固定平均计划约为 30 步。在线估计跟随这个趋势。

### B.3 增长到估计的前沿

从 n 开始按 Δ 测试网格，每个候选测试其 Nyquist 环。各尺寸的 VAE 映射事前校准；对各目标环应用算法 1，观测来自同一小 latent。假定频率由低到高生成，首个估计功率低于下一步噪声底的候选即刚越过前沿，扩容至该尺寸。

![图 S4](images/fig_s04.png)

**图 S4．在线估计与事后 oracle。** 以最终全尺寸的边界功率分十分位，横轴由低到高；黑线为事后参考切换步，蓝线为在线看到的切换步及四分位带，灰虚线为固定的平均切换步。

## 附录 C．扩展图像结果

### C.1 扩展定量比较

![表 S4](images/table_s04.png)

**表 S4．1024² 与 2048²。** 在两种大小下，本文针对 Aesthetic-Train-V2 测试描述评估随机与两端功率分组，与全分辨率、SPEED 和其他免训练方法比较。两种分辨率都取得加速及相近画质。较高输出尺寸有较大的加速空间；低功率组相较高功率组加速更多。

### C.2 扩展定性比较

![图 S5](images/fig_s05.jpg)

**图 S5．Aesthetic-Train-V2 的测试提示。** 每行同提示及初始噪声，以定性对照展示同尺度下的采样结果。

![图 S6](images/fig_s06.jpg)

**图 S6．自定义电影风提示。** 在另外一组自定义提示上，以同样的视觉方法验证。作者观察到 Bottleneck 的图像有时模糊或偏暗，部分其他基线生成错误的物品数量或形状，比如月饼数量或犬只数量；本文示例更接近对应全尺寸输出，并维持细节。

![图 S7](images/fig_s07.jpg)

**图 S7．超过原生尺寸。** 用 FLUX.2 [klein] 在每边两倍原生分辨率的 4096² 上比较。每列用同提示和初始噪声。(a) 上方文字是提示要求渲染的内容，行顺序为全尺寸影像及其放大、本文影像及其放大，框出其实际文字位置；(b) 通用提示对比。作者指出直接在超大网格起步会导致文字错误、结构变形和对象重复，本文从较小网格建立布局再扩大，在这些样例中改善效果，单图加速为 4.9–8.2 倍。

![图 S8](images/fig_s08.jpg)

**图 S8．加速组合的更多提示。** 与图 7 一样，比较 4 步蒸馏、TeaCache、SpargeAttn 单独使用及与本文组合。每列同等提示和噪声，白字是对全尺寸的倍率，黄字是本文带来的额外倍率。作者报告质量相近且叠加后相对各自方法更快。

## 附录 D．扩展视频结果

### D.1 扩展定量比较

![表 S5](images/table_s05.png)

**表 S5．两个视频骨干分别在两种空间尺寸上评估。** 每项使用同 200 个 MovieGenBench 提示与相同噪声。Wan 为 121 帧、50 步，尺寸 704×1280 或 1440×2560；后一种的 VBench 用 720×1280 无损缩小版评估。Self-Forcing 为 81 帧、每块四步，720×1248 或 1088×1872。表列出 VideoAlign、DOVER、VBench 的全部子指标，以及 B200 上相对全尺寸的端到端速度。

四种设置均比全尺寸快 1.42–1.90 倍，视频质量大体可比。扩展到高于原生尺寸时，全尺寸从过大的网格起步可能难以建立场景布局；在 Wan 1440×2560 上本文的若干指标优于全尺寸。四种设置有三种相较 SPEED 总体分更高、速度相近或更快。对 1088×1872 的 Self-Forcing，SPEED 质量分更高，但本文更快（1.82 倍对 1.51 倍）。

### D.2 扩展定性比较

补充站点并排展示所有表 S5 配置的全尺寸生成、两阶段 SPEED 和本文视频，同组采用相同提示和起始噪声。覆盖 Wan 的 704×1280 与 1440×2560，以及 Self-Forcing 的 720×1248 与 1088×1872。

## 参考文献

书目信息保留原文以便检索；正文文献引用可与原文编号对应。

1. Iz Beltagy, Matthew E Peters, and Arman Cohan. Longformer: The long-document transformer, 2020.

2. Roi Benita, Miki Elad, and Joseph Keshet. Spectral analysis of diffusion models with application to schedule design. In Adv. Neural Inform. Process. Syst., pages 2073–2127, 2025.

3. Black Forest Labs. FLUX.1, 2024. https://github.com/black-forest-labs/flux.

4. Black Forest Labs. FLUX.2: Frontier visual intelligence. https://bfl.ai/blog/flux-2, 2025.

5. Black Forest Labs. FLUX.2 [klein] base 9b. https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B, 2026.

6. Daniel Bolya and Judy Hoffman. Token merging for fast stable diffusion. In IEEE Conf. Comput. Vis. Pattern Recog. Worksh., pages 4599–4603. IEEE, 2023.

7. Satish Chandran, Nicolas Roque dos Santos, Yunshu Wu, Greg Ver Steeg, and Evangelos Papalexakis. Spectral regularization for diffusion models, 2026.

8. Brian Chao, Lior Yariv, Howard Xiao, and Gordon Wetzstein. Foveated diffusion: Efficient spatially adaptive image and video generation, 2026.

9. Chaofeng Chen and Jiadi Mo. IQA-PyTorch: PyTorch toolbox for image quality assessment. https://github.com/chaofengc/IQA-PyTorch, 2022.

10. Chaofeng Chen, Jiadi Mo, Jingwen Hou, Haoning Wu, Liang Liao, Wenxiu Sun, Qiong Yan, and Weisi Lin. TOPIQ: A top-down approach from semantics to distortions for image quality assessment. IEEE Trans. Image Process., 33:2404–2418, 2024.

11. Krzysztof Choromanski, Valerii Likhosherstov, David Dohan, Xingyou Song, Andreea Gane, Tamas Sarlos, Peter Hawkins, Jared Davis, Afroz Mohiuddin, Lukasz Kaiser, et al. Rethinking attention with performers. In Int. Conf. Learn. Represent., 2021.

12. Sander Dieleman. Diffusion is spectral autoregression, 2024. Blog post, https://sander.ai/2024/09/02/spectral-autoregression.html.

13. Weitao Du, Jiasheng Tang, Shuning Chang, Yu Rong, Fan Wang, and Shengchao Liu. Flow along the KK-amplitude for generative modeling. In Int. Conf. Learn. Represent., 2026.

14. Bradley Efron. Tweedie’s formula and selection bias. J. Am. Stat. Assoc., 106(496):1602–1614, 2011.

15. Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, Dustin Podell, Tim Dockhorn, Zion English, and Robin Rombach. Scaling rectified flow transformers for high-resolution image synthesis. In Int. Conf. Mach. Learn., 2024.

16. Carlos Esteves and Ameesh Makadia. Spectrally-guided diffusion noise schedules. In Int. Conf. Mach. Learn., pages 28285–28304, 2026.

17. Fabian Falck, Teodora Pandeva, Kiarash Zahirnia, Rachel Lawrence, Richard Turner, Edward Meeds, Javier Zazo, and Sushrut Karmalkar. A Fourier space perspective on diffusion models, 2025a.

18. Fabian Falck, Teodora Pandeva, Kiarash Zahirnia, Rachel Lawrence, Richard Turner, Edward Meeds, Javier Zazo, and Sushrut Karmalkar. A fourier space perspective on diffusion models, 2025b.

19. Weichen Fan, Chenyang Si, Junhao Song, Zhenyu Yang, Yinan He, Long Zhuo, Ziqi Huang, Ziyue Dong, Jingwen He, Dongwei Pan, et al. Vchitect-2.0: Parallel transformer for scaling up video diffusion models. arXiv preprint arXiv:2501.08453, 2025.

20. David J. Field. Relations between the statistics of natural images and the response properties of cortical cells. J. Opt. Soc. Am. A, 4(12):2379–2394, 1987.

21. Jiatao Gu, Shuangfei Zhai, Yizhe Zhang, Joshua M. Susskind, and Navdeep Jaitly. Matryoshka diffusion models. In Int. Conf. Learn. Represent., 2024.

22. Florentin Guth, Simon Coste, Valentin De Bortoli, and Stephane Mallat. Wavelet score-based generative modeling. In Adv. Neural Inform. Process. Syst., pages 478–491, 2022.

23. Jiaqi Han, Juntong Shi, Puheng Li, Haotian Ye, Qiushan Guo, and Stefano Ermon. Adaptive spectral feature forecasting for diffusion sampling acceleration. In IEEE Conf. Comput. Vis. Pattern Recog., 2026.

24. Jonathan Ho and Tim Salimans. Classifier-free diffusion guidance, 2021.

25. Jonathan Ho, Chitwan Saharia, William Chan, David J. Fleet, Mohammad Norouzi, and Tim Salimans. Cascaded diffusion models for high fidelity image generation. J. Mach. Learn. Res., 23(47):1–33, 2022.

26. Keya Hu, Linlu Qiu, Yiyang Lu, Hanhong Zhao, Tianhong Li, Yoon Kim, Jacob Andreas, and Kaiming He. ELF: Embedded language flows, 2026.

27. Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, and Eli Shechtman. Self forcing: Bridging the train-test gap in autoregressive video diffusion. In Adv. Neural Inform. Process. Syst., 2025.

28. Ziqi Huang, Yinan He, Jiashuo Yu, Fan Zhang, Chenyang Si, Yuming Jiang, Yuanhan Zhang, Tianxing Wu, Qingyang Jin, Nattapol Chanpaisit, Yaohui Wang, Xinyuan Chen, Limin Wang, Dahua Lin, Yu Qiao, and Ziwei Liu. VBench: Comprehensive benchmark suite for video generative models. In IEEE Conf. Comput. Vis. Pattern Recog., pages 21807–21818, 2024.

29. Wongi Jeong, Kyungryeol Lee, Hoigi Seo, and Se Young Chun. Training-free mixed-resolution latent upsampling for spatially accelerated diffusion transformers. In IEEE Conf. Comput. Vis. Pattern Recog., pages 18673–18682, 2026.

30. Yang Jin, Zhicheng Sun, Ningyuan Li, Kun Xu, Hao Jiang, Nan Zhuang, Quzhe Huang, Yang Song, Yadong Mu, and Zhouchen Lin. Pyramidal flow matching for efficient video generative modeling. In Int. Conf. Learn. Represent., 2025.

31. Kumara Kahatapitiya, Haozhe Liu, Sen He, Ding Liu, Menglin Jia, Chenyang Zhang, Michael S. Ryoo, and Tian Xie. Adaptive caching for faster video generation with diffusion transformers. In Int. Conf. Comput. Vis., pages 15240–15252, 2025.

32. Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. Transformers are rnns: Fast autoregressive transformers with linear attention. In Int. Conf. Mach. Learn., pages 5156–5165. PMLR, 2020.

33. Minchul Kim, Shangqian Gao, Yen-Chang Hsu, Yilin Shen, and Hongxia Jin. Token fusion: Bridging the gap between token pruning and token merging. In IEEE Winter Conf. Appl. Comput. Vis., pages 1372–1381. IEEE, 2024.

34. Younghyun Kim, Geunmin Hwang, Junyu Zhang, and Eunbyung Park. Diffusehigh: Training-free progressive high-resolution image synthesis through structure guidance. In AAAI, pages 4338–4346, 2025.

35. Zhifeng Kong, Wei Ping, Jiaji Huang, Kexin Zhao, and Bryan Catanzaro. DiffWave: A versatile diffusion model for audio synthesis. In Int. Conf. Learn. Represent., 2021.

36. Theodoros Kouzelis, Ioannis Kakogeorgiou, Spyros Gidaris, and Nikos Komodakis. EQ-VAE: Equivariance regularized latent space for improved generative image modeling. In Int. Conf. Mach. Learn., pages 31648–31666, 2025.

37. Haeil Lee, Hansang Lee, Seoyeon Gye, and Junmo Kim. Beta sampling is all you need: Efficient image generation strategy for diffusion models using stepwise spectral analysis. In IEEE Winter Conf. Appl. Comput. Vis., pages 4215–4224. IEEE, 2025.

38. Xingyang Li, Muyang Li, Tianle Cai, Haocheng Xi, Shuo Yang, Yujun Lin, Lvmin Zhang, Songlin Yang, Jinbo Hu, Kelly Peng, et al. Radial attention: 𝒪⁡(n​log⁡n)\mathcal{O}(n\log n) sparse attention with energy decay for long video generation. In Adv. Neural Inform. Process. Syst., pages 16822–16852, 2025.

39. Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. In Int. Conf. Learn. Represent., 2023.

40. Feng Liu, Shiwei Zhang, Xiaofeng Wang, Yujie Wei, Haonan Qiu, Yuzhong Zhao, Yingya Zhang, Qixiang Ye, and Fang Wan. Timestep embedding tells: It’s time to cache for video diffusion model. In IEEE Conf. Comput. Vis. Pattern Recog., pages 7353–7363, 2025a.

41. Jiacheng Liu, Peiliang Cai, Qinming Zhou, Yuqi Lin, Deyang Kong, Benhao Huang, Yupei Pan, Haowen Xu, Chang Zou, Junshu Tang, et al. Freqca: Accelerating diffusion models via frequency-aware caching, 2025b.

42. Jie Liu, Gongye Liu, Jiajun Liang, Ziyang Yuan, Xiaokun Liu, Mingwu Zheng, Xiele Wu, Qiulin Wang, Menghan Xia, Xintao Wang, Xiaohong Liu, Fei Yang, Pengfei Wan, Di Zhang, Kun Gai, Yujiu Yang, and Wanli Ouyang. Improving video generation with human feedback. In Adv. Neural Inform. Process. Syst., pages 91326–91363, 2025c.

43. Xingchao Liu, Chengyue Gong, and Qiang Liu. Flow straight and fast: Learning to generate and transfer data with rectified flow. In Int. Conf. Learn. Represent., 2023.

44. Cheng Lu, Yuhao Zhou, Fan Bao, Jianfei Chen, Chongxuan Li, and Jun Zhu. DPM-Solver: A fast ODE solver for diffusion probabilistic model sampling in around 10 steps. 2022.

45. Wenbo Lu, Shaoyi Zheng, Yuxuan Xia, and Shengjie Wang. Toma: Token merge with attention for diffusion models. In Int. Conf. Mach. Learn., 2025.

46. Simian Luo, Yiqin Tan, Longbo Huang, Jian Li, and Hang Zhao. Latent consistency models: Synthesizing high-resolution images with few-step inference, 2023.

47. Xinyin Ma, Gongfan Fang, and Xinchao Wang. DeepCache: Accelerating diffusion models for free. In IEEE Conf. Comput. Vis. Pattern Recog., 2024.

48. Anish Mittal, Rajiv Soundararajan, and Alan C. Bovik. Making a “completely blind” image quality analyzer. IEEE Sign. Process. Letters, 20(3):209–212, 2013.

49. Soumik Mukhopadhyay, Prateksha Udhayanan, and Abhinav Shrivastava. Scale space diffusion. In IEEE Conf. Comput. Vis. Pattern Recog., pages 35851–35860, 2026.

50. Kiyohiro Nakayama, Brian Chao, Jan Ackermann, Hansheng Chen, Federico Tombari, Leonidas Guibas, Lior Yariv, and Gordon Wetzstein. Level-of-token diffusion, 2026.

51. Mang Ning, Mingxiao Li, Jianlin Su, Haozhe Jia, Lanmiao Liu, Martin Beneš, Wenshuo Chen, Albert Ali Salah, and Itir Onal Ertugrul. Dctdiff: Intriguing properties of image generative modeling in the dct space. In Int. Conf. Mach. Learn., pages 46498–46524. PMLR, 2025.

52. William Peebles and Saining Xie. Scalable diffusion models with transformers. In Int. Conf. Comput. Vis., pages 4172–4182, 2023.

53. Hao Phung, Quan Dao, and Anh Tran. Wavelet diffusion models are fast and scalable image generators. In IEEE Conf. Comput. Vis. Pattern Recog., pages 10199–10208. IEEE, 2023.

54. Adam Polyak, Amit Zohar, Andrew Brown, Andros Tjandra, Animesh Sinha, Ann Lee, Apoorv Vyas, Bowen Shi, Chih-Yao Ma, Ching-Yao Chuang, et al. Movie gen: A cast of media foundation models. arXiv preprint arXiv:2410.13720, 2024.

55. Haoran Qin, Zhengan Yan, Shikang Zheng, Xiaobing Tu, Jiacheng Liu, Yuqi Lin, Chang Zou, JinShan Liu, Peiliang Cai, Xiantao Zhang, Jinkui Ren, and Linfeng Zhang. AViTS: Adaptive spatiotemporal token selection for efficient dynamic-resolution generation. In Eur. Conf. Comput. Vis., 2026.

56. Carl Edward Rasmussen and Christopher K. I. Williams. Gaussian Processes for Machine Learning. MIT Press, 2006.

57. Severi Rissanen, Markus Heinonen, and Arno Solin. Generative modelling with inverse heat dissipation. In Int. Conf. Learn. Represent., 2023.

58. Daniel L. Ruderman and William Bialek. Statistics of natural images: Scaling in the woods. Phys. Rev. Lett., 73(6):814–817, 1994.

59. Tim Salimans and Jonathan Ho. Progressive distillation for fast sampling of diffusion models. In Int. Conf. Learn. Represent., 2022.

60. Christoph Schuhmann, Romain Beaumont, Richard Vencu, Cade Gordon, Ross Wightman, Mehdi Cherti, et al. LAION-5B: An open large-scale dataset for training next generation image-text models. In Adv. Neural Inform. Process. Syst. Datasets Benchmarks, 2022.

61. Luigi Sigillo, Shengfeng He, and Danilo Comminiello. Latent wavelet diffusion for ultra high-resolution image synthesis. In Int. Conf. Learn. Represent., 2026.

62. Ivan Skorokhodov, Sharath Girish, Benran Hu, Willi Menapace, Yanyu Li, Rameen Abdal, Sergey Tulyakov, and Aliaksandr Siarohin. Improving the diffusability of autoencoders. In Int. Conf. Mach. Learn., 2025.

63. Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. In Int. Conf. Learn. Represent., 2021.

64. Yang Song, Prafulla Dhariwal, Mark Chen, and Ilya Sutskever. Consistency models. In Int. Conf. Mach. Learn., pages 32211–32252, 2023.

65. Wenhao Sun, Ji Li, and Zhaoqiang Liu. Just-in-time: Training-free spatial acceleration for diffusion transformers. In IEEE Conf. Comput. Vis. Pattern Recog., 2026.

66. Team Wan. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314, 2025a.

67. Team Wan. Wan: Open and advanced large-scale video generative models. https://github.com/Wan-Video/Wan2.2, 2025b.

68. Jiayan Teng, Wendi Zheng, Ming Ding, Wenyi Hong, Jianqiao Wangni, Zhuoyi Yang, and Jie Tang. Relay diffusion: Unifying diffusion process across resolutions for image synthesis. In Int. Conf. Learn. Represent., 2024.

69. Ye Tian, Xin Xia, Yuxi Ren, Shanchuan Lin, Xing Wang, Xuefeng Xiao, Yunhai Tong, Ling Yang, and Bin Cui. Training-free diffusion acceleration with bottleneck sampling, 2025.

70. Antonio Torralba and Aude Oliva. Statistics of natural image categories. Network: Comput. Neural Syst., 14(3):391–412, 2003.

71. A. van der Schaaf and J. H. van Hateren. Modelling the power spectra of natural images: Statistics and information. Vis. Res., 36(17):2759–2770, 1996.

72. Tobias Vontobel, Seyedmorteza Sadat, Farnood Salehi, and Romann Weber. Hiwave: Training-free high-resolution image generation via wavelet-based diffusion sampling. In SIGGRAPH Asia, pages 1–11, 2025.

73. Fu-Yun Wang, Zhaoyang Huang, Alexander W Bergman, Dazhong Shen, Peng Gao, Michael Lingelbach, Keqiang Sun, Weikang Bian, Guanglu Song, Yu Liu, et al. Phased consistency models. In Adv. Neural Inform. Process. Syst., pages 83951–84009, 2024.

74. Jianyi Wang, Kelvin C. K. Chan, and Chen Change Loy. Exploring CLIP for assessing the look and feel of images. In AAAI, pages 2555–2563, 2023.

75. Sinong Wang, Belinda Z Li, Madian Khabsa, Han Fang, and Hao Ma. Linformer: Self-attention with linear complexity, 2020.

76. Haoning Wu, Erli Zhang, Liang Liao, Chaofeng Chen, Jingwen Hou, Annan Wang, Wenxiu Sun, Qiong Yan, and Weisi Lin. Exploring video quality assessment on user generated contents from aesthetic and technical perspectives. In Int. Conf. Comput. Vis., 2023a.

77. Haoyu Wu, Jingyi Xu, Qiaomu Miao, Dimitris Samaras, and Hieu Le. Phase-aligned RoPE for mixed-resolution diffusion transformer. In Eur. Conf. Comput. Vis. Springer, 2026.

78. Xiaoshi Wu, Yiming Hao, Keqiang Sun, Yixiong Chen, Feng Zhu, Rui Zhao, and Hongsheng Li. Human preference score v2: A solid benchmark for evaluating human preferences of text-to-image synthesis, 2023b.

79. Yifei Xia, Suhan Ling, Fangcheng Fu, Yujie Wang, Huixia Li, Xuefeng Xiao, and Bin Cui. Training-free and adaptive sparse attention for efficient long video generation. In Int. Conf. Comput. Vis., pages 15982–15993. IEEE, 2025.

80. Howard Xiao, Brian Chao, Lior Yariv, and Gordon Wetzstein. Spectral progressive diffusion for efficient image and video generation, 2026.

81. Jiazheng Xu, Xiao Liu, Yuchen Wu, Yuxuan Tong, Qinkai Li, Ming Ding, Jie Tang, and Yuxiao Dong. Imagereward: Learning and evaluating human preferences for text-to-image generation. In Adv. Neural Inform. Process. Syst., pages 15903–15935, 2023.

82. Zhihan Yang, Wei Guo, Shuibai Zhang, Subham Sekhar Sahoo, Yongxin Chen, Arash Vahdat, Morteza Mardani, and John Thickstun. Continuous diffusion scales competitively with discrete diffusion for language, 2026.

83. Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Fredo Durand, and William T Freeman. Improved distribution matching distillation for fast image synthesis. In Adv. Neural Inform. Process. Syst., pages 47455–47487, 2024a.

84. Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Fredo Durand, William T Freeman, and Taesung Park. One-step diffusion with distribution matching distillation. In IEEE Conf. Comput. Vis. Pattern Recog., pages 6613–6623. IEEE, 2024b.

85. Tianwei Yin, Qiang Zhang, Richard Zhang, William T Freeman, Fredo Durand, Eli Shechtman, and Xun Huang. From slow bidirectional to fast autoregressive video diffusion models. In IEEE Conf. Comput. Vis. Pattern Recog., pages 22963–22974. IEEE, 2025.

86. Chenlu Zhan, Wen Li, Chuyu Shen, Jun Zhang, Suhui Wu, and Hao Zhang. Bidirectional sparse attention for faster video diffusion training, 2025.

87. Jinjin Zhang, Qiuyu Huang, Junjie Liu, Xiefan Guo, and Di Huang. Diffusion-4k: Ultra-high-resolution image synthesis with latent diffusion models. In IEEE Conf. Comput. Vis. Pattern Recog., pages 23464–23473, 2025a.

88. Jinjin Zhang, Qiuyu Huang, Junjie Liu, Xiefan Guo, and Di Huang. Ultra-high-resolution image synthesis: Data, method and evaluation, 2025b.

89. Jintao Zhang, Chendong Xiang, Haofeng Huang, Jia Wei, Haocheng Xi, Jun Zhu, and Jianfei Chen. SpargeAttention: Accurate and training-free sparse attention accelerating any model inference. In Int. Conf. Mach. Learn., 2025c.

90. Yuechen Zhang, Jinbo Xing, Bin Xia, Shaoteng Liu, Bohao Peng, Xin Tao, Pengfei Wan, Eric Lo, and Jiaya Jia. Training-free efficient video generation via dynamic token carving. In Adv. Neural Inform. Process. Syst., 2025d.

91. Zhengqiang Zhang, Ruihuang Li, and Lei Zhang. Frecas: Efficient higher-resolution image generation via frequency-aware cascaded sampling. In Int. Conf. Learn. Represent., 2025e.

92. Shikang Zheng, Guantao Chen, Landis He, Jiacheng Liu, Yuqi Lin, Chang Zou, and Linfeng Zhang. From sketch to fresco: Efficient diffusion transformer with progressive resolution. In IEEE Conf. Comput. Vis. Pattern Recog., pages 18714–18723, 2026.

93. Feiyan Zhou, Luyuan Wang, Shoufa Chen, Zhe Wang, Zhiheng Liu, Yuren Cong, Xiaohui Zhang, Fanny Yang, and Belinda Zeng. WavFlow: Audio generation in waveform space, 2026.

94. Chang Zou, Xuyang Liu, Ting Liu, Siteng Huang, and Linfeng Zhang. Accelerating diffusion transformers with token-wise feature caching. In Int. Conf. Learn. Represent., 2025.
