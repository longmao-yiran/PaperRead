# 跳出裁剪框：利用上下文进行生成式超分辨率

原文：**Looking Outside the Box: Leveraging Context for Generative Super-Resolution**  
Asvin Kumar Venkataramanan（得克萨斯大学奥斯汀分校，本研究在三星美国研究院实习期间完成）；Abhiram Gnanasambandam、Abhinau K. Venkataramanan、Seok-Jun Lee、Hamid Rahim Sheikh（三星美国研究院）。  
版本：[arXiv:2612.15991v2，2026-12-12](https://arxiv.org/abs/2612.15991v2)｜[原文 PDF](https://arxiv.org/pdf/2612.15991v2)。

本文为非官方中文译文，包含正文、图注、补充材料和提示词；原表的数值、指标名及书目信息保留原文。译文和图表裁剪属于改动，不代表原作者认可。原作按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授权，见原 PDF 元数据。本译文依相同许可分享。

![图 1](images/fig_01.png)

**图 1．跳出裁剪框。** 上：传统图像超分辨率流程丢弃感兴趣区域周围的上下文。缺乏周围像素提供的空间和语义信息时，标准超分方法难以处理结构歧义，导致重建不佳。下：所提出的 LOB-SR 保留并利用这些上下文来指导生成式重建 LOB-Gen，从而得到更准确的超分结果。

## 摘要

现代智能手机相机把光学变焦和数字变焦结合起来，实现较宽的变焦范围。数字变焦会从传感器采集的画面中裁出感兴趣区域（ROI），再用图像信号处理（ISP）流程将其放大至所需分辨率。先进的超分辨率（SR）算法以该流程输出的低质量图像（LQ）为输入。然而，ROI 之外被丢弃的像素不可用，算法无法利用其中丰富的上下文来引导重建。为解决这个问题，我们提出 Looking Outside the Box（LOB-SR），联合设计采集阶段的 ISP 和后处理算法以使用周围信息。该系统在拍摄时保留场景上下文。

为共同处理裁剪后的 LQ 和周围上下文，我们设计了生成式超分方法 LOB-Gen。它包括定制的多流扩散 Transformer（DiT）及分数位置 ID 机制 SmartRoPE。LOB-Gen 能有效利用周围区域的语义和结构信号。大量合成实验显示其有效性，MUSIQ、MANIQA、CLIPIQA 等无参考指标有明显提升，真实手机拍摄示例的观感也显著改善。

## 1. 引言

消费级相机的数字变焦可以追溯到 20 世纪 90 年代末，当时它是体积较大的光学变焦硬件的一种低成本替代方案 [6]。现代手机通过多枚固定光学倍率的镜头，加上基于传感器画面的数字裁剪，获得较宽的变焦范围。传统数字变焦在全帧里裁出用户选定的 ROI，再放大到所需大小；在计算成像文献中，这被建模为单图超分辨率（SISR）问题。

早期超分依靠最近邻、双线性和双三次等空间插值算法 [9]。但 SR 本质上是一个不适定逆问题 [4]，早期基于优化的框架借助手工或学习到的先验限制解空间 [3, 16, 60, 74]。后来，深度学习带来了非生成神经网络 [14, 35, 56, 82] 及生成式方法 [42, 55, 57, 62, 76, 78]，推进了图像质量。还有一条并行路线：通过连拍，从不同帧取得亚像素信息 [66]。

![图 2](images/fig_02.jpg)

**图 2．真实手机画面的超分。** (a) 上下文；(b) LQ；(c) 标准 SR；(d) LOB-SR。无上下文时，标准 SR 容易生成场景中并不存在的细节。上排：标准方法生成了金属栏杆；LOB-SR 用周围场景识别出拍到的是印刷气球图案，而非实体热气球。下排：标准方法将细纹理误解为碎石；LOB-SR 依据整体场景将其恢复成地毯。

本文提出 LOB-SR，改变了超分流程：不额外采帧，而是保留并使用已裁剪 ROI 周围的环境信息。这源于经典图像统计结果 [22, 88]。Glasner 等发现，自然图像中的图块在同一图像内及其不同尺度间经常重复；Zontak 等表明，内部图块统计对重建的预测力明显高于外部数据库先验。现代自相似学习也利用这类现象 [1, 20, 21, 63]，但它一般位于相机 ISP 裁剪之后，而上下文在裁剪时已经被丢掉了 [12]。如果把较宽画面和裁剪后的低质输入一起保留，LOB-Gen 就能利用周围场景显式提供的内部自相似性，以提高重建保真度。

不同于隔离处理裁剪图的方法，额外的全帧上下文让 LOB-Gen 能得到与环境一致的输出。它在这些附加条件下用生成先验解决细节恢复的逆问题。周围场景补充了重复图块和语义信息，可为不完整或变形的景物消歧，对得到上下文一致的结果很重要。

已有生成式方法接受多张条件图，但常见用途是组合不同主体或迁移风格。直接组合 LQ 和 context 会造成明显的幻觉与不符合场景的位置关系，因为 LQ 实际上是 context 的一部分，而不是独立的图像。二者用途不同，应采用不同处理：LQ 是待恢复的输入，context 是局部语义和结构的参照。

我们的贡献如下：
1. 为手机相机提出 LOB-SR 数字变焦流程，保留并利用低质裁剪图周围的场景信息，以改善超分。
2. 提出生成框架 LOB-Gen，其中多流扩散 Transformer LOB-DiT 分别处理 LQ 和 context。上下文流负责提取相关信息，LQ 流利用这些信息进行恢复。
3. 采用定制位置 ID（SmartRoPE）在 LOB-DiT 内对齐 ROI 与上下文，引导注意力关注场景中相关的区域。

## 2. 相关工作

**真实图像超分（Real-ISR）。** 自然低质图像比双三次下采样得到的图像更难超分，早期已有多个基准应对这一差距 [7, 10, 52, 65]。一些盲超分方法估计退化参数，以减少对配对训练集的依赖 [5, 23, 82]。BSRGAN [81] 和 Real-ESRGAN [64] 则采用由缩放、高斯模糊、噪声和 JPEG 压缩等组成的合成退化。Real-ESRGAN 的二阶退化已广泛用于真实图像超分训练。

**生成式超分。** 近期方法借助扩散先验 [42, 55, 57, 62, 76, 78]。StableSR [62] 通过时间感知编码器适配固定的 Stable Diffusion 先验。DiffBIR [42] 先用 SwinIR [41] 去除退化，再用基于 ControlNet 的扩散模型细化。PASD [76]、SeeSR [71]、SUPIR [78] 继续引入从低质图像提取的语义描述，分别使用 ResNet／BLIP 描述、退化感知提示、多模态语言模型描述。S3Diff [80] 也用退化感知模块引导预训练扩散模型。

**上下文超分。** 不同工作以多种形式利用额外信息。参考图超分 [8, 29, 30, 46, 73, 83, 84, 87] 多从高质量、高分辨率参考图迁移纹理；CLSR [28] 以更大的图像作为上下文，用学习方法恢复小 ROI。生成方法中，SeeSR [71] 用退化感知编码器提取文本语义。后续一些工作利用视觉语言模型获得更准确的语义超分 [13, 15, 33, 34]。CoZ [33] 迭代生成高倍率超分提示；TiledPrompts [34] 把分块关键词与整体描述结合；DreamSR [15] 通过恢复重叠块对齐局部与周边信息，以抑制过度生成及语义不一致。

**RoPE。** 旋转位置编码的变体已用于额外条件图 [36, 50, 58, 67, 68, 72, 79]、分辨率外推 [17, 27, 47, 49, 54, 86]、混合分辨率 DiT [69]、动态调度 [85]、球面任务 [25, 48] 和视频 [18, 38, 39]。

## 3. 跳出裁剪框

LOB-SR 包含协同设计的拍摄 ISP 与后处理算法 LOB-Gen，利用传感器所见的更宽场景。ISP 输出两张图。一种方案是并行运行两个 ISP，例如修改 Cohen 和 Mendlovic [11] 的方案，对全图使用轻量 ISP；另一种是修改类似 Delbracio 等 [12] 的 ISP，在原流程本来要裁去上下文时把它保留。无论选哪种做法，ISP 都产生两张图。不同配置的利弊不属于本文讨论范围。接下来由生成式超分模型 LOB-Gen 联合处理两张图。它用定制 DiT 从 LQ 和周围视觉信息里提取细节。

LOB-DiT 借鉴 FLUX.2 并调整为本任务。基础 DiT 最多支持十张条件图，把这些图的视觉 token 拼接，再与文本条件进入双流架构。这种做法让所有条件图共享 Q/K/V 投影，而且没有显式引入 LQ 被包含在 context 内的先验关系。我们采用多流架构（§3.1）和 SmartRoPE（§3.2）；训练结合流匹配和像素域重建，以兼顾真实感和忠实度（§3.3）。

### 3.1 多流结构

![图 3](images/fig_03.png)

**图 3．LOB-DiT 架构。** 使用扩散 Transformer 在附加上下文的帮助下恢复 LQ。恢复、上下文、文本各自形成特征流，并在注意力层交互；多流阶段之后接单流阶段。图中的位置编码计算考虑裁剪相对于宽画面的几何关系。

图 3 的主干含恢复流（噪声与 LQ）、上下文流和文本流。LQ 和 context 高度相关，共享语义和重复纹样，但只有 LQ 对应区域需要恢复；context token 作为局部视觉字典，辅助恢复细节并保持语义一致。因此分开处理两个来源，让网络分别提取所需特征。

图像流与上下文流经过预训练 VAE 得到 latent 空间的视觉 token。两流的 Q、K、V 与前馈矩阵使用秩为 32 的 LoRA [26] 作微调。恢复提示采用固定指令，告诉模型修复输入，并描述 LQ 与 context 的裁剪关系。最后参考输入 LQ，按照 [33] 使用小波颜色匹配校正输出，以消除扩散模型可能引入的色漂。

### 3.2 SmartRoPE

![图 4](images/fig_04.png)

**图 4．SmartRoPE。** (a) Context；(b) LQ。网格标出计算旋转位置编码用到的位置 ID。Context 位置是整数；LQ 可使用分数位置，以便在 context 中准确定位。

FLUX.2 Transformer 使用四元素位置 ID，前三个供图像 token 使用，最后一个供文本 token 使用。编码图像时末项为零，编码文本时前三项为零。

基线 DiT 接收高斯噪声 latent 与 LQ 条件 latent。位置元组的首项区分图像相关输入，ID 从零开始，对不同输入使用固定间隔（默认 10）。第二、第三项是从零开始的行、列索引，受 VAE patch 大小以及后续 packing 影响。

LOB-Gen 的两张条件图并非互不相关，LQ 是 context 的裁剪。SmartRoPE 让视觉 token 关注空间上有关联的位置。图 4 展示通过分数位置 ID 实现这一点；这些 ID 根据 LQ 相对于较大上下文的两个方向尺度和偏移计算。原文式（1）写为：

$$
(x_t',y_t')=(x_t/s_x+o_x,\;y_t/s_y+o_y)
$$

其中 xₜ、yₜ 是第 t 个 LQ token 的默认空间位置 ID，x′ₜ、y′ₜ 是修正后的位置；sₓ、sᵧ 和 oₓ、oᵧ 分别是尺度与偏移。这里的 t 为 token 索引，不是训练式中的时间。

### 3.3 训练

![图 5](images/fig_05.png)

**图 5．训练概览。** 用 Real-ESRGAN [64] 对 LSDIR [40] 和 FFHQ-10K [31] 中的高质量图像进行随机退化，得到低质量图和对应上下文。预训练 VAE（图中略去）把图像送到 latent 空间。LOB-DiT 以 LQ 和 context 的 latent 为条件，学习通向恢复后高质量 latent 的流。向 DiT 提供裁剪的位置、比例和偏移以计算 SmartRoPE。除流匹配外，还最小化重建误差，以兼顾保真和真实感。

**数据。** 沿用 [70] 的数据组合：LSDIR 和 FFHQ 的前 10,000 张。取 512×512 或 1024×1024 图块，经 Real-ESRGAN 的退化流程得到 context，从中随机裁出 256×256 LQ，使 context 的视野边长相对 LQ 扩展 2 或 4 倍。除另有说明，结果使用 2 倍上下文。相应 GT 取自干净训练图像。

**骨干。** LOB-DiT 由 FLUX.2-klein-base-4B [37] 初始化，新 context 流用 FLUX 双流块的图像流权重初始化，因为两者的输入模态相同。

**损失函数。** 条件流匹配 [19, 43, 44] 与重建项合用，重建权重设为 0.5。时间 t 从零到一均匀采样，x₀ 取标准高斯噪声，x₁ 取目标数据的 latent。xₜ 为两端点插值得到的当前 latent，𝒟 表示 VAE 解码器。以下对应原文式（2）至（6）：

$$
x_t=(1-t)x_0+t x_1
$$

式（2）计算时刻 t 的带噪目标 latent xₜ。

$$
\mathcal{L}_{\mathrm{flow}}(\theta)=\mathbb{E}_{t,x_0,x_1}\!\left[\left\|v_\theta(x_t)-(x_1-x_0)\right\|^2\right]
$$

式（3）用噪声到目标的速度 x₁−x₀ 监督 LOB-DiT 的预测 vθ，θ 是模型参数。

$$
\hat{x}_1=x_t+(1-t)v_\theta(x_t)
$$

式（4）从 xₜ 外推到终点，得到估计的干净 latent x̂₁。

$$
\mathcal{L}_{\mathrm{recon}}(\theta)=\mathbb{E}_{t,x_0,x_1}\!\left[\left|\mathcal{D}(\hat{x}_1)-\mathcal{D}(x_1)\right|\right]
$$

式（5）比较预测终点与真实终点经过 𝒟 解码后的图像。

$$
\mathcal{L}_{\mathrm{LOB}}(\theta)=\mathcal{L}_{\mathrm{flow}}(\theta)+\lambda_{\mathrm{recon}}\mathcal{L}_{\mathrm{recon}}(\theta)
$$

式（6）合并两项；λᵣₑ꜀ₒₙ 为重建项超参数，这里取 0.5。

**训练细节。** 一张 NVIDIA H200，batch size 为 2。使用 AdamW [45]、学习率 2e−5。作者观察到训练 30,000 次迭代后能获得较高的感知质量。

## 4. 实验

![表 1](images/table_01.png)

**表 1．定量评估。** 采用 DIV2K-Train 和 DIV8K-Train 的 4× 超分无参考指标。LOB-SR 在 MUSIQ、MANIQA 上表现出色，超过 CoZ。

**比较方法。** CoZ [33] 是最接近的基线，因此沿用其设置。也比较 OSEDiff [70]、SeeSR [71]、S3Diff [80] 等不使用额外上下文的生成式方法，以了解额外信息可能带来的改善。

**数据集。** 在 DIV2K [2] 的 800 张和 DIV8K [24] 的 1,500 张图像上评估。按 [33] 准备 4× 数据。训练采用 2 倍 context；评估采用 512×512 LQ 和 1024×1024 的中心裁剪 context。

**评估指标。** 参照 [33, 70]，使用 NIQE [51]、MUSIQ [32]、MANIQA [75]、CLIPIQA [61] 等无参考指标。

**实现细节。** 若未另外说明，LOB-Gen 的无分类器引导（CFG）为 7.5。CoZ 使用将 CFG 7 蒸馏进模型的一步 Stable Diffusion 3.0 [19]；LOB-Gen 没有蒸馏固定 CFG，因此可按任务调整保真与真实感。LOB-Gen 使用 25 次函数评估。

### 4.1 4× 超分

表 1 比较 LOB-SR 与 CoZ 和其他生成式方法。即使不用视觉语言模型读取周围语义，LOB-SR 的 MUSIQ 和 MANIQA 仍领先；高倍率结果见补充材料。CLIPIQA 和 NIQE 不总与 MUSIQ、MANIQA 一致。CLIPIQA 基于语义能力强的 CLIP [53]，作者发现它难以区分最佳方法间细微的感知差异；NIQE 对生成退化的泛化也较差 [77]。

![图 6](images/fig_06.jpg)

**图 6．定性评估。** 前两行取自 DIV2K-Train，后两行取自 DIV8K-Train。LQ 是 context 的中心裁块，每张图用放大框突出局部。从上到下可查看羽毛、砖块、焦纹、油漆的纹理。列顺序为 context、LQ、LOB-SR、CoZ、GT。作者认为，较宽上下文作为视觉 token 有助于恢复丰富细节。

### 4.2 真实图像超分

图 2 给出 Samsung S26 Ultra 所拍摄的样本。我们在不使用上下文的情况下、按相同训练设置微调 FLUX.2，用作标准 SR 基线。没有 context 时，模型补出的细节与场景语义不符，例如把地毯变成碎石，或给气球印刷图案增加金属栏杆。补充材料提供更多真实拍摄实例。作者据此认为，上下文对于保持语义一致至关重要。

### 4.3 消融实验

这里考察额外视觉上下文、多流块和 SmartRoPE 的作用，并分析后两者组合的注意对象。

#### 4.3.1 图像上下文

![表 2](images/table_02.png)

**表 2．上下文模态消融。** 在 DIV2K-Train 上用无参考指标评估上下文模态。

CoZ [33] 由视觉语言模型观察更宽场景，再写下下一步超分所用的文本提示。我们采用图像 token。表 1 的两个方法在骨干、位置编码和模态上同时不同，无法单独证明视觉上下文优于文字。为隔离条件模态的影响，我们训练文本条件版本，用相同骨干、LoRA 秩和训练设置。文本变体把 context 和 LQ 交给 Gemma-4-E4B [59]，让它生成恢复提示，再用文本编码器编码。另一变体是本文的视觉 LOB-SR。表 2 显示多项指标支持视觉上下文，DIV8K-Train 结果与提示词细节见补充材料。

#### 4.3.2 多流

![表 3](images/table_03.png)

**表 3．多流消融。** 在 DIV2K-Train 上以无参考指标评价多流处理。

LOB-DiT 分别处理 LQ 和 context；这不同于基础 FLUX.2-klein-4B，把各条件图的 token 拼接后统一处理。为评估这种架构区分，将 LOB-SR 与使用 context 拼接作为额外条件的 FLUX.2-klein-4B 比较，两者均采用 SmartRoPE。表 3 显示，各自分流有助于改善超分质量。

#### 4.3.3 SmartRoPE

![表 4](images/table_04.png)

**表 4．SmartRoPE 消融。** 用 DIV2K-Train 无参考指标考察其对 SR 质量的影响。

旋转位置编码对 Transformer、特别是扩散模型中的 token 注意力十分重要。FLUX.2 常把每个条件图作为独立输入，而 LQ 与 context 具有包含关系，因此需要调整 RoPE 的位置计算。我们比较完整 LOB-SR 和沿用 FLUX.2 原始计算的变体。两者均以相近设置训练，LQ 和 context 都分流。表 4 和图 7 显示 SmartRoPE 在多项指标和注意力分布中的作用。

### 4.4 注意力图

![图 7](images/fig_07.jpg)

**图 7．注意力图。** 第一行：带红框的 LQ，框指示被分析的 token；第二行：不加 SmartRoPE 的拼接基线在较宽 context 上的响应，出现于预期之外的位置；第三行：同一拼接结构加 SmartRoPE 后，响应更接近 LQ token 的对应区域；第四行：完整 LOB-DiT 在照顾局部的同时，也探索更广的 context。

图 7 对比拼接基线和 LOB-DiT，取双流／多流阶段最后一个块的注意力输出。LOB-DiT 可以利用上下文并维持局部纹理连贯；统一处理 LQ 与 context token 的拼接基线，注意力更分散，较难聚焦局部特征。为量化 context token 对注意力输出的贡献，作者定义式（7）：

$$
S_i=\frac{\left\|\sum_{j\in\mathcal{C}}w_{ij}V_j\right\|_2}{\left\|\sum_jw_{ij}V_j\right\|_2}
$$

i 是图像查询 token，j 是联合键集合中的 token，𝒞 为 context 键的子集，wᵢⱼ 是 softmax 权重，Vⱼ 是值向量。上式以欧氏范数衡量 context 部分的输出与完整输出的比值。

![表 5](images/table_05.png)

**表 5．注意力消融。** 表中比较 context 对注意力输出的贡献。对 DIV2K-Train 随机取 100 个裁剪，求第 1 至第 5 个块的平均结果。LOB-DiT 提取的上下文贡献与拼接基线相当，或在若干块中更高，支持为 context 单独设计处理流的做法。

## 5. 结论

本文提出一个新的生成式超分问题：利用相机传感器能额外保留的上下文。LOB-SR 由拍摄时保留关键信息的流程和新型恢复算法 LOB-Gen 组成。在真实手机示例及通用基准中，LOB-SR 获得语义一致的输出。定制多流扩散 Transformer 与经过几何修正的 RoPE 把 LQ 放进较大场景的合适位置，在常用基准上取得有竞争力的表现。结果支持将手机可获取的附加场景信息与生成先验相结合，以得到更真实的超分图像；也为多模态上下文、多帧上下文和自适应上下文处理提出进一步研究的方向。

## 6. 大语言模型使用声明

**写作。** Claude（Anthropic）与 ChatGPT（OpenAI）用于编辑初稿语法和措辞，也用于辅助调研及整理既有工作。技术内容、实验设计、结果、结论均由作者完成，大模型仅用于润色；最终稿由作者核验。

**代码。** Claude 和 ChatGPT 用于编写文中实验的部分代码。实验及算法由作者先行设计，模型按明确指令对既有设计提供修改支持。作者核验了所有代码改动。

**图表。** 论文图件未用大语言模型生成。

## 补充材料

### S1. 定性样本

#### S1.1 真实拍摄的 10× 超分

正文图 2 展示标准方法和 LOB-SR 在三星 S26 Ultra 实拍中的差异。为进一步检验方法上限，作者用真实拍摄与附加上下文评估 10× 超分。为该任务分别重新训练基于 FLUX.2 的标准 SR 与 LOB-SR，上下文系数设为 4。

![图 8](images/fig_08.jpg)

**图 8．真实拍摄的 10× 超分。** 第一列是由 S26 Ultra 以 10× 模式拍摄的 768×1024 context，第二列为再放大裁切条件下的等效 100× LQ，后两列分别为标准 SR 和 LOB-SR。对照每行观察上下文对物体形态及材料纹理的影响。第一个样例中，额外上下文使恢复出的主体看起来更像玩具，而非被生成变形的漫画式形象。

#### S1.2 4× 测试集样本

图 6 是 DIV2K 和 DIV8K 上的 4× 场景样本；图 9、图 10 按数据集分别扩展，供对照 CoZ 的恢复细节。

![图 9](images/fig_09.jpg)

**图 9．DIV2K-Train 附加样本。** LQ 是 context 的中心裁剪。小框标出放大观察的局部，五列为 context、LQ、LOB-SR、CoZ、GT。

![图 10](images/fig_10.jpg)

**图 10．DIV8K-Train 附加样本。** 小框显示局部，在相同的五列安排下比较两种模型及真实参考。

### S2. 递归超分

§4.1 把 CoZ 作为最接近的 4× 基线。CoZ 的主要目的其实是高倍率超分；虽然 LOB-SR 并非为该任务专门设计，本文仍在相似配置中评估其迁移能力。

每一阶段从 context 中心裁出新的 LQ，将放大恢复后的 LQ 作为下一阶段 context。每阶段 4×，重复四次累计为 256×。两套数据的定量结果见表 6；图 11 对照两种方法逐轮恢复的细节。

![表 6](images/table_06.png)

**表 6．递归超分。** 同倍率最优方法用粗体，次优以下划线标记。

![图 11](images/fig_11.jpg)

**图 11．递归超分。** DIV2K-Train、DIV8K-Train 的多个倍率样本，用 CoZ 和 LOB-SR 对相同局部作递归恢复对比。

### S3. 提示词细节

#### S3.1 LOB-DiT 文本指令

训练与推理对所有图像使用同一条文本指令：

> 恢复这张图像，使它具有高分辨率和丰富细节。去除 JPEG 伪影与数字压缩噪声，生成对焦清晰、专业照片品质的图像。

#### S3.2 文本上下文消融：Gemma 生成提示词

对 Gemma 的 context 图像指令（配完整宽图输入）：

> 第一张图提供场景的完整上下文。下一张图从这个场景中裁出，经历了一定的退化，需要恢复。请从完整上下文图像中提取有助于恢复后一张裁剪图的信息。

#### S3.3 生成提示词示例

![DIV2K 0001 的 context 和 LQ](images/prompt_0001.jpg)

**DIV2K 0001：** 恢复这张洋红色海葵的裁剪图。图像因退化出现噪声、细节缺失和色偏，触手纹理尤其明显。提升整体清晰度和锐度，在保持浓郁洋红色的同时，还原海葵表面独特的颗粒纹理。减少颗粒噪声或数字伪影，使触手上的小突起更清楚。边缘要平滑自然，与完整场景中生物的外观相匹配。

![DIV2K 0010 的 context 和 LQ](images/prompt_0010.jpg)

**DIV2K 0010：** 将老虎面部裁剪图恢复成高分辨率、写实的照片。原图普遍退化，锐度不足、略有噪声，色彩不够饱和，毛发和面部较明显。尤其要提高眼睛附近及黑白毛纹的清晰度。恢复毛皮浓郁的橙色和黄褐色，使色彩重新饱满，同时保留口鼻处自然的色调。锐化可见眼睛的虹膜，呈现绿色与黄色细节。减少整张图的轻微颗粒和噪声，保留细致毛发。目标是获得专业的、高细节野生动物近摄照片。

![DIV2K 0042 的 context 和 LQ](images/prompt_0042.jpg)

**DIV2K 0042：** 以高分辨率真实还原旧铸造金属发动机部件的近景。原图退化严重，细节不足且有颗粒感，色彩暗淡混浊。增强氧化粗糙铸铁的质感，使细小蚀坑、磨损、包浆清晰。锐化前景三处铰接金属拉杆或夹具的边缘和细节，使螺栓、螺丝及金属表面结实而清楚。恢复拉杆的反光和金属光泽，以真实高光与深阴影刻画立体形状。锐化上部蓝色金属带并细化其纹理。背景隐约可见的冲压或铸造文字，尤其是「PERF」及一些工具痕迹，应该清晰可辨。调整整体对比和色彩以还原旧金属的深沉色调，保留粗粝工业气质。

### S4. 消融实验

正文 §4.3 报告了上下文模态、多流以及 SmartRoPE 的消融，对应表 2、3、4。这里在表 7、8、9 补充 DIV8K-Train 结果，并重复 DIV2K-Train 便于比较。DIV8K 的总体趋势与 DIV2K 一致：视觉上下文、SmartRoPE 和多流处理均改善以 MUSIQ、MANIQA、CLIPIQA 衡量的感知质量。

![表 7](images/table_07.png)

**表 7．上下文模态消融。** DIV2K-Train 和 DIV8K-Train 两套数据上的无参考比较。

![表 8](images/table_08.png)

**表 8．SmartRoPE 消融。** 在两套数据上比较是否使用 SmartRoPE。

![表 9](images/table_09.png)

**表 9．多流消融。** 在两套数据上比较拼接与多流处理。

### S5. 注意力图

正文 §4.4 用图 7 分析各设计的影响。图 12 提供更多定性示例。

![图 12](images/fig_12.jpg)

**图 12．更多注意力图。** 第一列是红框标出的 LQ 查询，第二列是直接拼接基线。第三列用 SmartRoPE 使注意指向相关区域，第四列的 LOB-DiT 在局部注意与上下文探索间取得平衡。

## 参考文献

以下书目信息保留原文，以便检索和按编号核对。

1. K. Aarizou and A. Loukil (2022) Self-similarity single image super-resolution based on blur kernel estimation for texture reconstruction. International Journal of Computational Science and Engineering 25 (1), pp. 64–73. Cited by: §1.

2. E. Agustsson and R. Timofte (2017) Ntire 2017 challenge on single image super-resolution: dataset and study. In CVPRW, pp. 1122–1131. Cited by: §1.2, Figure 6, Figure 6, Table 1, Table 1, §4.

3. S. Arjomand Bigdeli, M. Zwicker, P. Favaro, and M. Jin (2017) Deep mean-shift priors for image restoration. NeurIPS 30. Cited by: §1.

4. S. Baker and T. Kanade (2002) Limits on super-resolution and how to break them. IEEE TPAMI 24 (9), pp. 1167–1183. Cited by: §1.

5. S. Bell-Kligler, A. Shocher, and M. Irani (2019) Blind super-resolution kernel estimation using an internal-gan. NeurIPS 32. Cited by: §2.

6. M. J. Benner and M. Tripsas (2012) The influence of prior industry affiliation on framing in nascent industries: the evolution of digital cameras. Strategic Management Journal 33 (3), pp. 277–302. Cited by: §1.

7. J. Cai, H. Zeng, H. Yong, Z. Cao, and L. Zhang (2019) Toward real-world single image super-resolution: a new benchmark and a new model. In ICCV, pp. 3086–3095. Cited by: §2.

8. J. Cao, J. Liang, K. Zhang, Y. Li, Y. Zhang, W. Wang, and L. V. Gool (2022) Reference-based image super-resolution with deformable attention transformer. In ECCV, pp. 325–342. Cited by: §2.

9. S. Chaudhuri (2006) Super-resolution imaging. Vol. 632, Springer Science & Business Media. Cited by: §1.

10. C. Chen, Z. Xiong, X. Tian, Z. Zha, and F. Wu (2019) Camera lens super-resolution. In CVPR, pp. 1652–1660. Cited by: §2.

11. N. Cohen and E. U. Mendlovic (2013) Digital zoom on bayer. Google Patents. Note: US Patent 8,482,636 Cited by: §3.

12. M. Delbracio, D. Kelly, M. S. Brown, and P. Milanfar (2021) Mobile computational photography: a tour. Annual review of vision science 7 (1), pp. 571–604. Cited by: §1, §3.

13. S. R. Dipta, S. Saha, S. Saha, and N. Sarwar (2026) OracleZoom: on-policy self-distillation inspired reference-constrained recursive image super resolution. arXiv preprint arXiv:2609.06490. Cited by: §2.

14. C. Dong, C. C. Loy, K. He, and X. Tang (2015) Image super-resolution using deep convolutional networks. IEEE TPAMI 38 (2), pp. 295–307. Cited by: §1.

15. Q. Dong, H. Dong, M. Chen, R. Zhang, and Y. Wang (2026) DreamSR: towards ultra-high-resolution image super-resolution via a receptive-field enhanced diffusion transformer. arXiv preprint arXiv:2605.15682. Cited by: §2.

16. W. Dong, L. Zhang, G. Shi, and X. Li (2012) Nonlocally centralized sparse representation for image restoration. IEEE TIP 22 (4), pp. 1620–1630. Cited by: §1.

17. R. Du, D. Liu, L. Zhuo, Q. Qi, H. Li, Z. Ma, and P. Gao (2024) I-max: maximize the resolution potential of pre-trained rectified flow transformers with projected flow. arXiv preprint arXiv:2410.07536. Cited by: §2.

18. S. Du, M. Xia, C. Liu, Q. Liu, X. Wang, P. Wan, and X. Ji (2025) UniMMVSR: a unified multi-modal framework for cascaded video super-resolution. arXiv preprint arXiv:2510.08143. Cited by: §2.

19. P. Esser, S. Kulal, A. Blattmann, R. Entezari, J. Müller, H. Saini, Y. Levi, D. Lorenz, A. Sauer, F. Boesel, et al. (2024) Scaling rectified flow transformers for high-resolution image synthesis. In Int. Conf. Mach. Learn., Cited by: §3.3, §4.

20. Z. Fan, W. Yang, Z. Guo, and J. Liu (2024) Toward real-world super resolution with adaptive self-similarity mining. IEEE TIP 33, pp. 5959–5974. Cited by: §1.

21. G. Freedman and R. Fattal (2011) Image and video upscaling from local self-examples. ACM TOG 30 (2), pp. 1–11. Cited by: §1.

22. D. Glasner, S. Bagon, and M. Irani (2009) Super-resolution from a single image. In ICCV, pp. 349–356. Cited by: §1.

23. J. Gu, H. Lu, W. Zuo, and C. Dong (2019) Blind super-resolution with iterative kernel correction. In CVPR, pp. 1604–1613. Cited by: §2.

24. S. Gu, A. Lugmayr, M. Danelljan, M. Fritsche, J. Lamour, and R. Timofte (2019) Div8k: diverse 8k resolution image dataset. In Int. Conf. Comput. Vis. Worksh., pp. 3512–3516. Cited by: §1.2, Figure 6, Figure 6, Table 1, Table 1, §4.

25. O. Hirschorn, A. Olender, E. Alshan, I. Ideses, L. Fritz, and S. Benaim (2026) SpheRoPE: zero-shot optimization-free 360 panorama generation with spherical rope. arXiv preprint arXiv:2606.32033. Cited by: §2.

26. E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen (2021) Lora: low-rank adaptation of large language models. arXiv preprint arXiv:2106.09685. Cited by: §3.1.

27. N. Issachar, G. Yariv, S. Benaim, Y. Adi, D. Lischinski, and R. Fattal (2026) Dype: dynamic position extrapolation for ultra high resolution diffusion. In Int. Conf. Mach. Learn., Cited by: §2.

28. B. Ji and A. Yao (2024) LocalSR: image super-resolution in local region. arXiv preprint arXiv:2412.04314. Cited by: §2.

29. Y. Jiang, K. C. Chan, X. Wang, C. C. Loy, and Z. Liu (2022) Reference-based image and video super-resolution via C2{}^{2}-matching. IEEE TPAMI 45 (7), pp. 8874–8887. Cited by: §2.

30. V. R. Jois, A. DiLillo, and J. Storer (2024) Reference-based face super-resolution using the spatial transformer. In ACCV, pp. 409–425. Cited by: §2.

31. T. Karras, S. Laine, and T. Aila (2019) A style-based generator architecture for generative adversarial networks. In CVPR, pp. 4396–4405. Cited by: Figure 5, Figure 5, §3.3.

32. J. Ke, Q. Wang, Y. Wang, P. Milanfar, and F. Yang (2021) Musiq: multi-scale image quality transformer. In ICCV, pp. 5128–5137. Cited by: Table 1, Table 1, §4.

33. B. S. Kim, J. Kim, and J. C. Ye (2026) Chain-of-zoom: extreme super-resolution via scale autoregression and preference alignment. NeurIPS 38, pp. 125428–125460. Cited by: Figure 10, Figure 9, §2, §2, §3.1, Figure 6, §4.1, §4.1, §4.3.1, Table 1, Table 1, Table 1, §4, §4, §4.

34. B. S. Kim, J. Park, and J. C. Ye (2026) Tiled prompts: overcoming prompt misguidance in image and video super-resolution. In ECCV, pp. 21–40. Cited by: §2.

35. J. Kim, J. K. Lee, and K. M. Lee (2016) Accurate image super-resolution using very deep convolutional networks. In CVPR, pp. 1646–1654. Cited by: §1.

36. B. F. Labs, S. Batifol, A. Blattmann, F. Boesel, S. Consul, C. Diagne, T. Dockhorn, J. English, Z. English, P. Esser, et al. (2025) Flux. 1 kontext: flow matching for in-context image generation and editing in latent space. arXiv preprint arXiv:2506.15742. Cited by: §2.

37. B. F. Labs (2025) FLUX.2: Frontier Visual Intelligence. Note: https://bfl.ai/blog/flux-2 Cited by: §3.3.

38. C. Li, Y. Yang, J. Shao, H. Zhou, K. Schwarz, and Y. Liao (2026) ReRoPE: repurposing rope for relative camera control. arXiv preprint arXiv:2602.08068. Cited by: §2.

39. R. Li, B. Yi, J. Liu, H. Gao, Y. Ma, and A. Kanazawa (2026) Cameras as relative positional encoding. NeurIPS 38, pp. 15984–16009. Cited by: §2.

40. Y. Li, K. Zhang, J. Liang, J. Cao, C. Liu, R. Gong, Y. Zhang, H. Tang, Y. Liu, D. Demandolx, et al. (2023) Lsdir: a large scale dataset for image restoration. In CVPRW, pp. 1775–1787. Cited by: Figure 5, Figure 5, §3.3.

41. J. Liang, J. Cao, G. Sun, K. Zhang, L. Van Gool, and R. Timofte (2021) Swinir: image restoration using swin transformer. In Int. Conf. Comput. Vis. Worksh., pp. 1833–1844. Cited by: §2.

42. X. Lin, J. He, Z. Chen, Z. Lyu, B. Dai, F. Yu, Y. Qiao, W. Ouyang, and C. Dong (2024) Diffbir: toward blind image restoration with generative diffusion prior. In ECCV, pp. 430–448. Cited by: §1, §2.

43. Y. Lipman, R. T. Chen, H. Ben-Hamu, M. Nickel, and M. Le (2022) Flow matching for generative modeling. arXiv preprint arXiv:2210.02747. Cited by: §3.3.

44. X. Liu, C. Gong, and Q. Liu (2022) Flow straight and fast: learning to generate and transfer data with rectified flow. arXiv preprint arXiv:2209.03003. Cited by: §3.3.

45. I. Loshchilov and F. Hutter (2017) Decoupled weight decay regularization. arXiv preprint arXiv:1711.05101. Cited by: §3.3.

46. L. Lu, W. Li, X. Tao, J. Lu, and J. Jia (2021) Masa-sr: matching acceleration and spatial adaptation for reference-based image super-resolution. In CVPR, pp. 6364–6373. Cited by: §2.

47. Z. Lu, Z. Wang, D. Huang, C. Wu, X. Liu, W. Ouyang, and L. Bai (2024) Fit: flexible vision transformer for diffusion model. arXiv preprint arXiv:2402.12376. Cited by: §2.

48. Y. Luo, K. Hu, M. He, X. Zhu, S. Zeng, A. Benter, W. Xiang, P. Filippi, T. F. Bishop, and Z. Wang (2026) GeoRoPE: ground-aware rotary adaptation for remote sensing foundation models. arXiv preprint arXiv:2606.14760. Cited by: §2.

49. Y. Ma, F. Zhou, X. Yin, P. Cao, Y. Dang, and J. Yin (2026) ResDiT: evoking the intrinsic resolution scalability in diffusion transformers. In CVPR, pp. 40612–40621. Cited by: §2.

50. A. Mikaeili, O. Patashnik, A. Tagliasacchi, D. Cohen-Or, and A. Mahdavi-Amiri (2026) Untwisting rope: frequency control for shared attention in dits. arXiv preprint arXiv:2602.05013. Cited by: §2.

51. A. Mittal, R. Soundararajan, and A. C. Bovik (2012) Making a “completely blind” image quality analyzer. IEEE Signal processing letters 20 (3), pp. 209–212. Cited by: §4.

52. A. Mosleh, F. Ali, F. Zhang, S. Tsogkas, J. Lee, M. S. Brown, and A. Levinshtein (2026) RAW-domain degradation models for realistic smartphone super-resolution. In CVPR, pp. 23430–23439. Cited by: §2.

53. A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, and I. Sutskever (2021) Learning transferable visual models from natural language supervision. External Links: 2103.00020, Link Cited by: §4.1.

54. J. Rajabi, K. Shaban, K. Roohi, D. B. Lindell, and B. Taati (2026) SEGA: spectral-energy guided attention for resolution extrapolation in diffusion transformers. arXiv preprint arXiv:2605.22668. Cited by: §2.

55. C. Saharia, J. Ho, W. Chan, T. Salimans, D. J. Fleet, and M. Norouzi (2022) Image super-resolution via iterative refinement. IEEE TPAMI 45 (4), pp. 4713–4726. Cited by: §1, §2.

56. W. Shi, J. Caballero, F. Huszár, J. Totz, A. P. Aitken, R. Bishop, D. Rueckert, and Z. Wang (2016) Real-time single image and video super-resolution using an efficient sub-pixel convolutional neural network. In CVPR, pp. 1874–1883. Cited by: §1.

57. L. Sun, R. Wu, J. Liang, Z. Zhang, H. Yong, and L. Zhang (2023) Improving the stability and efficiency of diffusion models for content consistent super-resolution. arXiv preprint arXiv:2401.00877. Cited by: §1, §2.

58. Z. Tan, S. Liu, X. Yang, Q. Xue, and X. Wang (2025) Ominicontrol: minimal and universal control for diffusion transformer. In ICCV, pp. 14940–14950. Cited by: §2.

59. G. Team (2026) Gemma 4 technical report. External Links: 2607.02770, Link Cited by: §4.3.1.

60. R. Timofte, V. De Smet, and L. Van Gool (2014) A+: adjusted anchored neighborhood regression for fast super-resolution. In ACCV, pp. 111–126. Cited by: §1.

61. J. Wang, K. C. Chan, and C. C. Loy (2023) Exploring clip for assessing the look and feel of images. In Proceedings of the AAAI conference on artificial intelligence, Vol. 37, pp. 2555–2563. Cited by: §4.

62. J. Wang, Z. Yue, S. Zhou, K. C. Chan, and C. C. Loy (2024) Exploiting diffusion prior for real-world image super-resolution. IJCV 132 (12), pp. 5929–5949. Cited by: §1, §2.

63. S. Wang, Z. Sun, and Q. Li (2023) Image super-resolution based on self-similarity generative adversarial networks. IET Image Processing 17 (1), pp. 157–165. Cited by: §1.

64. X. Wang, L. Xie, C. Dong, and Y. Shan (2021) Real-esrgan: training real-world blind super-resolution with pure synthetic data. In Int. Conf. Comput. Vis. Worksh., pp. 1905–1914. Cited by: §2, Figure 5, Figure 5, §3.3.

65. P. Wei, Z. Xie, H. Lu, Z. Zhan, Q. Ye, W. Zuo, and L. Lin (2020) Component divide-and-conquer for real-world image super-resolution. In ECCV, pp. 101–117. Cited by: §2.

66. B. Wronski, I. Garcia-Dorado, M. Ernst, D. Kelly, M. Krainin, C. Liang, M. Levoy, and P. Milanfar (2019) Handheld multi-frame super-resolution. ACM TOG 38 (4), pp. 1–18. Cited by: §1.

67. C. Wu, J. Li, J. Zhou, J. Lin, K. Gao, K. Yan, S. Yin, S. Bai, X. Xu, Y. Chen, et al. (2025) Qwen-image technical report. arXiv preprint arXiv:2508.02324. Cited by: §2.

68. C. Wu, J. Wang, P. Zheng, R. Yan, S. Xiao, X. Luo, Y. Wang, W. Li, X. Jiang, Y. Liu, et al. (2026) Omnigen2: towards instruction-aligned multimodal generation. In CVPR, pp. 21964–21975. Cited by: §2.

69. H. Wu, J. Xu, Q. Miao, D. Samaras, and H. Le (2026) Phase-aligned rope for mixed-resolution diffusion transformer. In ECCV, pp. 272–293. Cited by: §2.

70. R. Wu, L. Sun, Z. Ma, and L. Zhang (2024) One-step effective diffusion network for real-world image super-resolution. NeurIPS 37, pp. 92529–92553. Cited by: §3.3, §4.1, Table 1, §4, §4.

71. R. Wu, T. Yang, L. Sun, Z. Zhang, S. Li, and L. Zhang (2024) Seesr: towards semantics-aware real-world image super-resolution. In CVPR, pp. 25456–25467. Cited by: §2, §2, §4.1, Table 1, §4.

72. S. Wu, M. Huang, W. Wu, Y. Cheng, F. Ding, and Q. He (2025) Less-to-more generalization: unlocking more controllability by in-context generation. In ICCV, pp. 18682–18692. Cited by: §2.

73. F. Yang, H. Yang, J. Fu, H. Lu, and B. Guo (2020) Learning texture transformer network for image super-resolution. In CVPR, pp. 5790–5799. Cited by: §2.

74. J. Yang, J. Wright, T. S. Huang, and Y. Ma (2010) Image super-resolution via sparse representation. IEEE TIP 19 (11), pp. 2861–2873. Cited by: §1.

75. S. Yang, T. Wu, S. Shi, S. Lao, Y. Gong, M. Cao, J. Wang, and Y. Yang (2022) Maniqa: multi-dimension attention network for no-reference image quality assessment. In CVPRW, pp. 1190–1199. Cited by: Table 1, Table 1, §4.

76. T. Yang, R. Wu, P. Ren, X. Xie, and L. Zhang (2024) Pixel-aware stable diffusion for realistic image super-resolution and personalized stylization. In ECCV, pp. 74–91. Cited by: §1, §2.

77. Z. Ying, H. Niu, P. Gupta, D. Mahajan, D. Ghadiyaram, and A. Bovik (2020) From patches to pictures (paq-2-piq): mapping the perceptual space of picture quality. In CVPR, pp. 3572–3582. Cited by: §4.1.

78. F. Yu, J. Gu, Z. Li, J. Hu, X. Kong, X. Wang, J. He, Y. Qiao, and C. Dong (2024) Scaling up to excellence: practicing model scaling for photo-realistic image restoration in the wild. In CVPR, pp. 25669–25680. Cited by: §1, §2.

79. W. Zeng, P. Wei, H. Wang, B. Zhang, J. Sun, D. Fan, L. HE, L. Chen, Q. Gan, F. Yang, et al. (2026) OmniDiT: extending diffusion transformer to omni-vton framework. arXiv preprint arXiv:2603.19643. Cited by: §2.

80. A. Zhang, Z. Yue, R. Pei, W. Ren, and X. Cao (2024) Degradation-guided one-step image super-resolution with diffusion priors. arXiv preprint arXiv:2409.17058. Cited by: §2, §4.1, Table 1, §4.

81. K. Zhang, J. Liang, L. Van Gool, and R. Timofte (2021) Designing a practical degradation model for deep blind image super-resolution. In ICCV, pp. 4771–4780. Cited by: §2.

82. K. Zhang, W. Zuo, and L. Zhang (2018) Learning a single convolutional super-resolution network for multiple degradations. In CVPR, pp. 3262–3271. Cited by: §1, §2.

83. L. Zhang, X. Li, D. He, F. Li, E. Ding, and Z. Zhang (2023) LMR: a large-scale multi-reference dataset for reference-based super-resolution. In ICCV, pp. 13072–13081. Cited by: §2.

84. Z. Zhang, Z. Wang, Z. Lin, and H. Qi (2019) Image super-resolution by neural texture transfer. In CVPR, pp. 7974–7983. Cited by: §2.

85. B. Zhao, Q. Zhou, C. Yang, J. Gao, and Q. Wang (2026) SHARP: spectrum-aware highly-dynamic adaptation for resolution promotion in remote sensing synthesis. arXiv preprint arXiv:2603.21783. Cited by: §2.

86. M. Zhao, B. Yan, X. Yang, H. Zhu, J. Zhang, S. Liu, C. Li, and J. Zhu (2025) Ultraimage: rethinking resolution extrapolation in image diffusion transformers. arXiv preprint arXiv:2512.04504. Cited by: §2.

87. H. Zheng, M. Ji, H. Wang, Y. Liu, and L. Fang (2018) Crossnet: an end-to-end reference-based super resolution network using cross-scale warping. In ECCV, pp. 87–104. Cited by: §2.

88. M. Zontak and M. Irani (2011) Internal statistics of a single natural image. In CVPR, pp. 977–984. Cited by: §1.
