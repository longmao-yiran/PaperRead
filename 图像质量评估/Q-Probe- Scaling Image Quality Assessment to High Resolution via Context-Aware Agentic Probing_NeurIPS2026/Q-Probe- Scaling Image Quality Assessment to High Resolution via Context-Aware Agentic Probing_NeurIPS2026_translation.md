# Q-Probe：通过上下文感知的智能体探查，将图像质量评估扩展到高分辨率

**原作者**：Xiang Li、Xueheng Li、Yu Wang、Xuanhua He、Zhangchi Hu、Chengjun Xie  
**单位**：中国科学技术大学；中国科学院合肥物质科学研究院；香港科技大学。原文标记 Xiang Li、Xueheng Li 与 Yu Wang 为同等贡献作者。  
**原文**：[arXiv:2601.15356v6，2026-09-25](https://arxiv.org/abs/2601.15356v6)（NeurIPS 2026）。  
**许可**：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)；原文作者保留署名。本文是基于该版本的非官方中文译文，由 PaperRead 借助 AI 制作；改动包括翻译、Markdown 重排和图表重录，非原作者审订。原文中的主张由原作者提出。参考文献保留原文书目信息。数字、标记及术语以原文为准。

## 摘要

强化学习（RL）已使多模态大语言模型（MLLM）在图像质量评估（IQA）中更符合人类偏好。然而，现有基于强化学习的 IQA 模型通常依赖粗粒度全局视图，难以捕捉高分辨率图像中的细微局部退化。新兴的“用图像思考”范式能够通过放大实现多尺度视觉感知，但直接将其用于 IQA 会导致“裁剪意味着退化”的虚假关联，还会把自然景深误判为伪影。为此，我们提出 Q-Probe。据我们所知，这是首个通过上下文感知探查将 IQA 扩展到高分辨率场景的智能体框架。我们首先构建了 Vista-Bench，用于在高分辨率 IQA 中分析细粒度的局部退化；随后提出三阶段训练范式，逐步将模型与人类偏好对齐，并用上下文感知裁剪策略消除这种因果偏差。大量实验表明，Q-Probe 在高分辨率评估中达到最先进的性能，在不同分辨率上也保持了较强的表现。

![图 1](images/fig_01.png)

**图 1. 全局观察与局部放大在细微失真识别方面的挑战。** (a) 现有模型漏掉细微局部伪影；(b) 即使裁剪后伪影可见，语义鲁棒性偏差仍使模型忽略关键语义区域的缺陷，例如人脸；(c) 不加约束的局部放大会把自然散景认作模糊缺陷；(d) 也会错误学到“放大就意味着低质量”；(e) Q-Probe 通过全局感知、局部审视、批判性判断来区分伪影和自然效果；(f–g) Vista-Bench 高分辨率数据分布及其性能比较。

## 1 引言

图像质量评估（IQA）是一项基础视觉任务，旨在模拟人类对视觉保真度的感知 [4,18,8]。其中，无参考方法 [22,14] 不依赖无损参考图像，因此尤其适用于实际场景。从早期手工特征 [1] 到深度方法 [19,32]，传统路线一直受到过拟合与分布外泛化不足的制约 [38]。多模态大语言模型 [23,24] 为此带来新路径。借助思维链（CoT），多模态模型可以综合噪声、模糊等低层退化和审美、内容等高层语义，提高泛化能力 [28,31]。然而，现有监督微调（SFT）范式标注成本高、推理较浅，未能充分释放模型能力。

近期研究转向使用强化学习对齐人类感知 [3,36]。这一方向通过显式设计奖励，统筹回答一致性与偏好对齐，不再只追求排序或回归准确性。目前有两类典型方法。回归类方法（如 Q-Insight [12]）将 IQA 视为绝对分数预测，通过可验证的误差容许奖励逼近人类偏好；比较类方法（如 VisualQuality-R1 [29]）从相对差异推导质量，通过对齐人类偏好排序，促成兼顾排序准确率与逻辑可解释性的思维链。

但强化学习方法高度依赖全局宏观视图，难以看到精细局部缺陷（图 1(a)），即使看到了，也可能没分配足够注意力。现实中，人脸、车牌等语义价值高的区域一旦发生退化，质量评分理应受到较大影响；模型却往往因语义鲁棒性偏差而高估质量（图 1(b)）。由于方法通常只处理全局质量，其粗粒度输入也使高分辨率图像的小目标和细微局部缺陷难以分辨，导致明显评分偏差。

“用图像思考”范式 [17] 促进了借助多尺度视觉工具识别高分辨率图中微小目标的研究 [21,37]。但直接移植到 IQA 面临两项困难。第一，传统视觉放大任务的目标本身丰富，监督轨迹只需覆盖目标即可；IQA 中如果训练只看退化区域，模型就可能形成“裁剪意味着低质量”的错误因果关联（图 1(d)），无法区分不同局部内容，并系统性地给裁图打低分。第二，即使模型能放大，也常忽视质量判断对全局语境的依赖。例如，摄影中清晰前景配以虚化背景往往意味着较高成像质量；孤立地看背景，模型却可能把自然散景误判为模糊退化（图 1(c)）。

此外，IQA 尚缺少专门用于测试高分辨率局部细粒度退化的基准，妨碍了对此类能力的可靠评估。我们构建 Vista-Bench（图 1(f)），覆盖多种场景和局部失真。为了使合成伪影真实而准确，我们通过小波变换 [33] 将结构与纹理解耦，有选择地向纹理丰富区注入退化；为建立可信真值，由六位专业评估员按局部退化程度和区域语义价值分层加权评估。为了让模型同时具备稳定的全局感知和有效的局部探查能力，我们提出 Q-Probe，模拟人由整体到局部再到综合判断的观察方式（图 1(e)）。第一阶段先让模型掌握平均意见分（MOS）这一基础概念，给后续学习复杂智能体行为提供稳定起点。然后构建含有混合分辨率图像和推理轨迹的 Probe-CoT-3K，进行 SFT 热身。轨迹结合全局概览与多样化局部裁剪，例如捕捉退化、定位清晰区域和检查远景。全局推理先初判是否需要更精细地观察；进入局部阶段后，区别于只聚焦目标语义的传统视觉问答，我们让裁剪既覆盖所有退化区域，也保留自然景深或清晰前景。这样可打破“局部裁剪等于低质量”的虚假关联，并让模型根据全局与局部证据决定何时调用工具。然而，纳入背景上下文虽增强了推理稳健性，却不可避免地损害了细小退化的定位精度。为进一步识别微小伪影，我们构建 Probe-RL-4K，通过强化微调同步优化推理轨迹和工具调用精度，以便在复杂场景中准确决策。大量实验证明，Q-Probe 在高分辨率场景显著超越既有模型，在低分辨率场景也有不同程度的提升。

我们有四项贡献：

1. 提出面向高分辨率场景的智能体式 IQA 模型 Q-Probe，用自适应裁剪同时评估全局质量和细微局部退化。
2. 引入面向高分辨率细粒度退化的 Vista-Bench，涵盖丰富的场景和局部失真样式。
3. 构建 Probe-CoT-3K 与 Probe-RL-4K，通过上下文感知裁剪消除虚假关联并提供高质量的工具使用轨迹。
4. 设计递进式三阶段训练：先将全局感知与人类偏好对齐，再用 SFT 稳定推理，最后通过解耦奖励恢复定位精度。

## 2 相关工作

### 2.1 图像质量评估

IQA 从基于自然场景统计（NSS）的手工特征 [15,16] 发展到数据驱动的深度模型。随后的 CNN 和 Transformer 方法提高了性能，但往往仍把 IQA 当作黑盒回归。多模态大语言模型推动了语义层面的转向；Q-Align [28] 和 DeQA-Score [31] 利用基础模型，通过 SFT 学习质量评分。不过，此类方法依赖昂贵标注，推理也往往不够深入。因此，强化学习成为对齐多模态模型和人类偏好的重要途径。Q-Insight [12] 率先将组相对策略优化（GRPO）应用于视觉质量理解，VisualQuality-R1 [29] 则通过 RL-to-Rank 将 IQA 重构为排序任务。

### 2.2 用图像思考

OpenAI-o3 [17] 提出的“用图像思考”范式推动了智能体式视觉推理模型的发展：模型将文字推理、图像推理和迭代视觉分析结合起来。DeepEyes [37] 的开源实现表明，端到端强化学习能促使模型在细粒度任务中主动取证，不过后续工作发现，单靠强化学习不足以支撑复杂多轮交互。Pixel Reasoner [21] 发现模型会绕过不熟练的视觉工具，陷入学习困境，为此先冷启动建立工具使用能力，再做好奇心驱动的强化学习。其他工作也用多阶段训练在困难视觉搜索中激活较长的推理轨迹。即便如此，把智能体探查直接迁移到 IQA 仍不容易。与目标检测不同，IQA 中的裁剪具有因果歧义：如果训练只裁退化区域，很容易把放大误等同于退化，因而给高质量的裁图扣分。Q-Probe 因此引入上下文感知探查。

## 3 方法

### 3.1 概览

Q-Probe 用递进式三阶段训练模仿人的由粗到细观察机制，以平衡全局审美感知和局部缺陷审视。为此，我们构建 Vista-Bench：从公共数据集出发，通过小波注入伪影，然后由专家打分。首先使用 GRPO [5] 做感知对齐，学习人类 MOS 所表达的基本概念；继而以数据飞轮提供混合分辨率 SFT，通过上下文感知裁剪切断工具使用与低质量的关联；最后用解耦的强化学习后训练，同时优化缺陷定位和质量评分，缓和探索多样性与检测精度之间的冲突。

![图 2](images/fig_02.png)

**图 2. 三阶段训练框架。** 强化学习预训练利用排序奖励将全局感知与人类偏好对齐；混合分辨率 SFT 用于习得稳健推理；强化学习后训练再精修退化检测与自适应工具调用。

### 3.2 数据构建：Vista-Bench

既有 IQA 数据集的图像多为低分辨率（小于 1K），通常对全图施加退化，而非只退化局部。Vista-Bench 为高分辨率时代的细粒度质量感知而构建。我们从 HR-Bench 4K [25]、Pixel-Reasoner [21] 和 UHD-IQA [7] 选取高质量样本。如图 3，先用小波变换提取全局高频成分，再针对性施加模糊、压缩、马赛克等退化，从而尽可能将退化施加在具有语义意义的前景区域。六位专家进行严格的两阶段人工标注：先评估全局画质，然后看明确裁出的区域，按局部退化程度及区域的语义重要性给细粒度分数。最终基准包含 3,000 余张分辨率高于 4K 的图像，涵盖多种场景并带有局部退化标注。详情见附录 A。

![图 3](images/fig_03.png)

**图 3. Vista-Bench 的构建与 SFT 数据飞轮。** 通过小波将结构与纹理解耦，选择性地向纹理丰富、语义重要的区域注入伪影；专家手工给出基于重要性的细粒度分数。SFT 轨迹交织全局概览、缺陷放大及上下文核验（包括审视清晰区域），避免模型只把工具使用和缺陷联系起来。

### 3.3 阶段 1：强化学习预训练中的感知对齐

**为什么要先对齐？** 引入复杂工具前先拆分学习目标。同时学习是否放大、放大哪里、如何给局部相对于全图分配重要性，以及 MOS 的基本含义，会造成优化极不稳定。因此我们从 KADID-10k [13] 随机抽取 3,000 张低分辨率图像，用成对 GRPO 训练，先独立建立 MOS 概念和基础审美感知，使第二阶段可以集中掌握三个与裁剪有关的能力，而不再承担基础质量对齐。

**为什么第一阶段不用 SFT？** 我们采用 GRPO → SFT → GRPO。据我们所知，这是首次把这种交错的 RL 范式用于多模态视觉质量评估。我们观察到，把 SFT 放在第一阶段会强化模型对全局质量分析的依赖，使第二阶段很难学会调用放大工具。标准 SFT 直接灌输 MOS 容易让判断锚定在全局宏观特征上，加重语义鲁棒性偏差：模型偏信整体语义而忽略客观局部保真度。陷入偏差后，第二阶段很难学好裁剪动作、细微局部缺陷分析，以及把缺陷放回全局理解。进一步讨论见 F.1。

**Thurstone 概率排序。** 区别于把质量作为确定点值的回归做法，我们按照 Thurstone 模型 [20] 的情形 V 将视觉质量建模为相对概念。给定一对训练图像（等效批大小为 2），策略为每张图像采样 K 条独立推理路径和质量评分。这一分布体现了预测不确定性。用联合不确定性标准化第 k 个预测相对对照图像预测均值的差，得到非对称比较：

$$
\mathcal{Z}_{ij}^{k}=\frac{q_k(x_i)-\mu(q(x_j))}{\sqrt{\sigma^2(q(x_i))+\sigma^2(q(x_j))+\gamma}}
$$

式 (1) 中，μ 和 σ² 分别为组内样本均值和方差，qₖ(xᵢ) 是对图像 xᵢ 的第 k 次评分，γ 是数值稳定项。标准高斯累积分布函数将其映射为偏好概率：

$$
P_k(x_i\succ x_j)=\Phi(\mathcal{Z}_{ij}^{k})
$$

式 (2) 中，Φ 为标准高斯累积分布函数，Pₖ 表示 xᵢ 被认为感知质量高于 xⱼ 的概率。来自 GRPO 组输出的方差动态反映不确定性，可避免在难辨图像上过度自信。

**保真奖励与优化。** 用人类 MOS 大小关系定义偏好真值 yᵢⱼ：若 xᵢ 分数更高则为 1，打平则为 0.5，否则为 0。连续排序奖励为：

$$
R_{\mathrm{rank}}(x_i)=y_{ij}P_k(x_i\succ x_j)+(1-y_{ij})(1-P_k(x_i\succ x_j))
$$

式 (3) 中，排序奖励在真值偏好方向概率增大时相应提高，支持细粒度质量排序。最大化 GRPO 目标以稳定训练：

$$
\mathcal{J}(\theta)=\mathbb{E}\left[\min\left(\frac{\pi_\theta}{\pi_{\mathrm{old}}}A_k,\operatorname{clip}\left(\frac{\pi_\theta}{\pi_{\mathrm{old}}},1-\epsilon,1+\epsilon\right)A_k\right)-\beta D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})\right]
$$

式 (4) 中，πθ 和 πold 为当前、上一轮策略，Aₖ 是奖励算出的优势，ε 控制策略更新的裁剪范围，πref 是参考策略，通常取初始 SFT 模型；β 控制 KL 散度惩罚强度。这一步使全局图像质量理解更接近人类 MOS 机制。

### 3.4 阶段 2：基于数据飞轮的混合分辨率 SFT

为打通全局感知与局部审视，我们通过数据飞轮构建 Probe-CoT-3K（图 3）。低分辨率和高分辨率图像的比例为 2:1。传统视觉问答的裁剪内容天然多样；智能体式 IQA 如果总裁退化区域，就会过拟合为“工具使用意味着退化和低质量”，动摇推理逻辑。因此，我们合成包含实际退化、自然景深及清晰前景的思维链轨迹，切断“裁剪等于低质量”的虚假因果关系。样本主要分两类：一类可直接从全图看出细节，无需放大；另一类为高分辨率图像或全局细节不明确，须放大再分析。放大后如发现缺陷，则依据区域对整图的重要性扣分；若没有缺陷，或模糊只是正常的焦外背景，则不扣分。

采用推理与动作标记混合序列上的标准交叉熵：

$$
\mathcal{L}_{\mathrm{SFT}}=-\sum_{t=1}^{L}\log P(y_t\mid y_{<t},\mathbf{x})
$$

式 (5) 中，SFT 损失 是监督微调损失，L 是序列长度，x 为图像及指令构成的多模态输入；yₜ 为给定此前的标记序列 时的第 t 个目标标记。SFT 使模型理解全局语境，且能够辨别多种局部特征。但人为引入零扣分区域会降低放大定位精度，附录 F.3 给出了这项权衡的实验。

### 3.5 阶段 3：通过解耦的强化学习后训练追求精度

SFT 策略以定位精度换取逻辑稳健性。最终阶段构建并使用 Probe-RL-4K，进一步精修细粒度检测能力。我们分别优化“观察策略”和“评分策略”，独立定义准确率奖励与定位奖励：

$$
R_{\mathrm{acc}}=\exp\left(-\frac{|s_{\mathrm{pred}}-s_{\mathrm{MOS}}|}{\tau}\right)
$$

式 (6) 中，sₚᵣₑ𝒹 为预测分数，sₘₒₛ 为人工 MOS 真值，τ 是控制奖励对误差敏感性的温度。

$$
R_{\mathrm{loc}}=\mathbb{I}(\mathrm{has\_defect})\cdot\operatorname{IoU}(B_{\mathrm{pred}},B_{\mathrm{gt}})
$$

式 (7) 中，𝕀 为指示函数，图中存在缺陷时为 1；IoU 计算预测裁框 Bₚᵣₑ𝒹 和真实退化框 B𝓰ₜ 的交并比。该奖励激励模型捕捉退化并准确调用工具进行区域放大。

$$
R_{\mathrm{total}}=\alpha R_{\mathrm{acc}}+\beta R_{\mathrm{loc}}+\gamma R_{\mathrm{format}}
$$

式 (8) 中，α、β、γ 分别控制评分、定位和格式合规奖励 格式项 的贡献。解耦后的奖励在 SFT 已获得的稳健推理之上进一步增强定位能力。


## 4 实验

### 4.1 实验设置

**数据集和指标。** 我们在多个 IQA 基准上检验 Q-Probe 的综合能力。对常规分辨率，采用 KonIQ-10k [6]、SPAQ [4] 和 KADID-10k [13] 覆盖真实场景与合成失真；用 PIPAL [9] 检验对算法处理所致失真的鲁棒性，用 AGIQA-3K [11] 检验生成内容。对高分辨率中的细粒度感知，重点使用含高分辨率局部伪影的 Vista-Bench。主要指标是斯皮尔曼秩相关系数（SRCC）和皮尔逊线性相关系数（PLCC）。按照既有评测实践 [27,4]，我们计算多数据集平均性能考察整体泛化。表 1 汇总七项基准的两个指标。

![表 1：标准与高分辨率数据集上的综合性能](images/table_01.png)

**表 1.** 标准与高分辨率数据集上的综合性能比较（SRCC／PLCC）。从左至右为方法、Vista、SPAQ、KADID、PIPAL、TID13、KonIQ、AGIQA 和平均。颜色区分手工特征、深度学习、多模态大语言模型方法。Q-Probe 的表现领先，尤其在高分辨率 Vista 基准上。

**实现细节。** 基座是 Qwen2.5-VL-7B [2]。感知对齐时采用 GRPO，每组生成数 K 为 6，裁剪阈值 ε 为 0.2。使用 AdamW 优化器，学习率为 10⁻⁶。混合分辨率 SFT 使用 Probe-CoT-3K，裁图分辨率是 768×768。实验使用八张 NVIDIA A100（80 GB）。

![图 4：不同检查点下重复推理评分的离散程度](images/fig_04.png)

**图 4.** 在不同检查点重复推理，计算各次预测分数的平均标准差。离散程度随训练单调减小，体现出第一阶段的稳定性。

### 4.2 消融实验

**三阶段课程的必要性。** 表 2 验证了递进式训练的有效性。第一阶段单独对高分辨率细节表现较弱，却在常规基准上建立了与人类审美感知的对齐；去掉第一阶段，模型达不到最优性能。第二阶段用混合分辨率训练缩小感知粒度差距，第三阶段再以强化学习提升评分精度，组合起来获得最优总体结果。三阶段也在常规低分辨率基准上持续提高性能。

![表 2：递进式训练策略的消融](images/table_02.png)

**表 2.** 多基准上的递进式训练消融。行分别为仅阶段 1、阶段 2+3、阶段 1+2、完整三阶段；列为 Vista、SPAQ、KADID-10k、KonIQ-10k、平均值，每列均报告 SRCC／PLCC。

**强化学习后训练中的各项奖励。** 表 3 显示，只用分数准确性奖励已有较强基线；增加格式奖励可确保 CoT 结构有效，带来小幅提高；解耦的定位奖励通过明确引导模型注意缺陷，贡献最大，使 SRCC 达到 0.801。更多细节见 F.4。

![表 3：第三阶段奖励机制消融](images/table_03.png)

**表 3.** Vista-Bench 上的奖励消融，依次为仅评分、评分加格式、评分加格式再加定位，数值列为 SRCC、PLCC。

**裁剪覆盖策略。** 表 4 考察裁图与缺陷的空间关系。裁图严格限制在退化区域（策略 1）会严重过拟合，模型将所有裁剪与退化关联，SRCC 降至 0.578。策略 2 同时覆盖部分退化与正常区域，SRCC 提升至 0.767，但可能漏检未被覆盖的缺陷。策略 3 在保留部分正常环境的同时覆盖全部退化，使模型较完整地评估缺陷并避免臆造，达到最优 SRCC 0.801。

![表 4：不同裁剪覆盖策略](images/table_04.png)

**表 4.** Vista-Bench 上的裁剪策略消融，三行为仅退化区、部分退化加部分正常区、全部退化加部分正常区，数值列为 SRCC、PLCC。

## 5 结论

我们提出 Q-Probe，据我们所知，这是首个用上下文感知探查将 IQA 扩展到高分辨率的智能体框架。鉴于基于全局视图的强化学习方法难以发现精细缺陷，我们设计了模拟人类由粗到细感知的三阶段课程，使模型结合受退化区域的重要性评估质量。通过构建 Vista-Bench 并使用数据飞轮，我们去除了“裁剪即退化”的虚假偏差，令模型能够区分技术失真与艺术表现。模型在高、低分辨率数据集上均取得先进性能。

## 参考文献

为便于检索，保留原文题名与书目信息。

1. Nisar Ahmed, Hafiz Muhammad Shahzad Asif, and Hassan Khalid. Image quality assessment using a combination of hand-crafted and deep features. In International Conference on Intelligent Technologies and Applications, pages 593–605. Springer, 2019.
2. Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. arXiv preprint arXiv:2502.13923, 2025.
3. Zhuoxuan Cai, Jian Zhang, Xinbin Yuan, Peng-Tao Jiang, Wenxiang Chen, Bowen Tang, Lujian Yao, Qiyuan Wang, Jinwen Chen, and Bo Li. Q-ponder: A unified training pipeline for reasoning-based visual quality assessment. arXiv preprint arXiv:2506.05384, 2025.
4. Yuming Fang, Hanwei Zhu, Yan Zeng, Kede Ma, and Zhou Wang. Perceptual quality assessment of smartphone photography. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 3677–3686, 2020.
5. Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025.
6. Vlad Hosu, Hanhe Lin, Tamas Sziranyi, and Dietmar Saupe. Koniq-10k: An ecologically valid database for deep learning of blind image quality assessment. IEEE Transactions on Image Processing, 29:4041–4056, 2020.
7. Vlad Hosu, Lorenzo Agnolucci, Oliver Wiedemann, Daisuke Iso, and Dietmar Saupe. Uhd-iqa benchmark database: Pushing the boundaries of blind photo quality assessment. In European Conference on Computer Vision, pages 467–482. Springer, 2024.
8. Ziheng Jia, Jiaying Qian, Zicheng Zhang, Zijian Chen, and Xiongkuo Min. Refine-iqa: Multi-stage reinforcement finetuning for perceptual image quality assessment. arXiv preprint arXiv:2508.03763, 2025.
9. Gu Jinjin, Cai Haoming, Chen Haoyu, Ye Xiaoxing, Jimmy S Ren, and Dong Chao. Pipal: a large-scale image quality assessment dataset for perceptual image restoration. In European conference on computer vision, pages 633–651. Springer, 2020.
10. Junjie Ke, Qifei Wang, Yilin Wang, Peyman Milanfar, and Feng Yang. Musiq: Multi-scale image quality transformer. In Proceedings of the IEEE/CVF international conference on computer vision, pages 5148–5157, 2021.
11. Chunyi Li, Zicheng Zhang, Haoning Wu, Wei Sun, Xiongkuo Min, Xiaohong Liu, Guangtao Zhai, and Weisi Lin. Agiqa-3k: An open database for ai-generated image quality assessment. IEEE Transactions on Circuits and Systems for Video Technology, 34(8):6833–6846, 2023.
12. Weiqi Li, Xuanyu Zhang, Shijie Zhao, Yabin Zhang, Junlin Li, Li Zhang, and Jian Zhang. Q-insight: Understanding image quality via visual reinforcement learning. arXiv preprint arXiv:2503.22679, 2025.
13. Hanhe Lin, Vlad Hosu, and Dietmar Saupe. Kadid-10k: A large-scale artificially distorted iqa database. In 2019 Eleventh International Conference on Quality of Multimedia Experience (QoMEX), pages 1–3. IEEE, 2019.
14. Qingyu Mao, Shuai Liu, Qilei Li, Gwanggil Jeon, Hyunbum Kim, and David Camacho. Noreference image quality assessment: Past, present, and future. Expert Systems, 42(3):e13842, 2025.
15. Anish Mittal, Anush Krishna Moorthy, and Alan Conrad Bovik. No-reference image quality assessment in the spatial domain. IEEE Transactions on image processing, 21(12):4695–4708, 2012.
16. Anish Mittal, Rajiv Soundararajan, and Alan C Bovik. Making a “completely blind” image quality analyzer. IEEE Signal processing letters, 20(3):209–212, 2012.
17. OpenAI. Thinking with images. https://openai.com/index/thinking-with-images/, 2025.
18. Avinab Saha, Sandeep Mishra, and Alan C Bovik. Re-iqa: Unsupervised learning for image quality assessment in the wild. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 5846–5855, 2023.
19. Hossein Talebi and Peyman Milanfar. Nima: Neural image assessment. IEEE transactions on image processing, 27(8):3998–4011, 2018.
20. Louis L Thurstone. A law of comparative judgment. In Scaling, pages 81–92. Routledge, 2017.
21. Haozhe Wang, Alex Su, Weiming Ren, Fangzhen Lin, and Wenhu Chen. Pixel reasoner: Incentivizing pixel-space reasoning with curiosity-driven reinforcement learning. arXiv preprint arXiv:2505.15966, 2025.
22. Lanjiang Wang. A survey on iqa. arXiv preprint arXiv:2109.00347, 2021.
23. Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, et al. Qwen2-vl: Enhancing vision-language model’s perception of the world at any resolution. arXiv preprint arXiv:2409.12191, 2024.
24. Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui, Xingguang Wei, Zhaoyang Liu, Linglin Jing, Shenglong Ye, Jie Shao, et al. Internvl3. 5: Advancing open-source multimodal models in versatility, reasoning, and efficiency. arXiv preprint arXiv:2508.18265, 2025.
25. Wenbin Wang, Liang Ding, Minyan Zeng, Xiabin Zhou, Li Shen, Yong Luo, Wei Yu, and Dacheng Tao. Divide, conquer and combine: A training-free framework for high-resolution image perception in multimodal large language models. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 39, pages 7907–7915, 2025.
26. Yibin Wang, Zhimin Li, Yuhang Zang, Chunyu Wang, Qinglin Lu, Cheng Jin, and Jiaqi Wang. Unified multimodal chain-of-thought reward model through reinforcement fine-tuning. arXiv preprint arXiv:2505.03318, 2025.
27. Haoning Wu, Zicheng Zhang, Weixia Zhang, Chaofeng Chen, Liang Liao, Chunyi Li, Yixuan Gao, Annan Wang, Erli Zhang, Wenxiu Sun, et al. Q-align: Teaching lmms for visual scoring via discrete text-defined levels. arXiv preprint arXiv:2312.17090, 2023.
28. Haoning Wu, Zicheng Zhang, Erli Zhang, Chaofeng Chen, Liang Liao, Annan Wang, Kaixin Xu, Chunyi Li, Jingwen Hou, Guangtao Zhai, et al. Q-instruct: Improving low-level visual abilities for multi-modality foundation models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 25490–25500, 2024.
29. Tianhe Wu, Jian Zou, Jie Liang, Lei Zhang, and Kede Ma. Visualquality-r1: Reasoning-induced image quality assessment via reinforcement learning to rank. arXiv preprint arXiv:2505.14460, 2025.
30. Sidi Yang, Tianhe Wu, Shuwei Shi, Shanshan Lao, Yuan Gong, Mingdeng Cao, Jiahao Wang, and Yujiu Yang. Maniqa: Multi-dimension attention network for no-reference image quality assessment. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 1191–1200, 2022.
31. Zhiyuan You, Xin Cai, Jinjin Gu, Tianfan Xue, and Chao Dong. Teaching large language models to regress accurate image quality scores using score distribution. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 14483–14494, 2025.
32. Zihao Yu, Fengbin Guan, Yiting Lu, Xin Li, and Zhibo Chen. Sf-iqa: Quality and similarity integration for ai generated image quality assessment. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 6692–6701, 2024.
33. Dengsheng Zhang. Wavelet transform. In Fundamentals of image data mining: Analysis, Features, Classification and Retrieval, pages 35–44. Springer, 2019.
34. Weixia Zhang, Kede Ma, Guangtao Zhai, and Xiaokang Yang. Uncertainty-aware blind image quality assessment in the laboratory and wild. IEEE Transactions on Image Processing, 30: 3474–3486, 2021.
35. Weixia Zhang, Guangtao Zhai, Ying Wei, Xiaokang Yang, and Kede Ma. Blind image quality assessment via vision-language correspondence: A multitask learning perspective. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 14071–14081, 2023.
36. Shijie Zhao, Xuanyu Zhang, Weiqi Li, Junlin Li, Li Zhang, Tianfan Xue, and Jian Zhang. Reasoning as representation: Rethinking visual reinforcement learning in image quality assessment. arXiv preprint arXiv:2510.11369, 2025.
37. Ziwei Zheng, Michael Yang, Jack Hong, Chenxiao Zhao, Guohai Xu, Le Yang, Chao Shen, and Xing Yu. Deepeyes: Incentivizing" thinking with images" via reinforcement learning. arXiv:2505.14362, 2025.
38. Yan Zhong, Xingyu Wu, Li Zhang, Chenxi Yang, and Tingting Jiang. Causal-iqa: Towards the generalization of image quality assessment based on causal inference. In Forty-first International Conference on Machine Learning, 2024.

## 附录 A：数据构建与轨迹合成细节

为使 Vista-Bench 在高分辨率场景的 IQA 中尽可能可靠，我们采用严格的人工标注规范。六位专家给出分层的细粒度质量标注。以下说明人工评估流程和上下文感知指南。

### A.1 通过小波注入退化

已有 IQA 数据往往使用整图失真，例如均匀施加高斯模糊。这使模型可能只学全局统计差异，而绕过真正的视觉检查。为避免这种捷径并模拟真实的高分辨率缺陷，我们采用基于离散小波变换（DWT）的定向退化注入。

- **结构与纹理解耦。** Haar 小波将高分辨率图像分解为四个频段：低频近似 LL 和三个高频细节 LH、HL、HH。LL 保留全局语义结构和平坦区域，高频部分记录细纹理与边缘，高分辨率伪影往往出现在其中（图 5）。
- **定向伪影合成。** 不损坏全图，而在高频子带中有选择地注入压缩振铃、传感器噪声或轻微失焦等退化。这样把伪影置于头发、树叶和建筑细节等复杂纹理区，既不显眼又对感知质量有影响。保留 LL 使整体结构不变。
- **重建。** 通过离散小波逆变换（IDWT）生成退化样本，迫使智能体实际放大并审视局部细节来检测质量降低，模拟 4K 场景所需的细粒度感知。

![图 5：基于小波的局部退化注入](images/fig_05.png)

**图 5.** 小波提取出的高频成分提供空间引导，使退化注入集中于语义丰富的前景区域。

### A.2 专家人工评估完整指南

为了让人工标注的基准可复现，向六位专家提供如下规范。所有评估者都必须严格按四阶段流程由粗到细观察，以减少主观偏差。

1. **全局质量评价。** 以适合屏幕的全局尺度看图，给出 1.0 至 5.0 的基础目标分数，体现全局结构完整性、光线和总体审美保真度。此时不检查微小细节。
2. **精细审视局部。** 放大并主动检查头发、树叶、建筑边缘等纹理丰富的语义区域及独立的背景区域，寻找小波注入的马赛克或像素化、JPEG 振铃、色调分离、扫描线与网格线等人工伪影。
3. **语义加权并最终给分。** 如果局部模糊或纹理损失完全来自摄影的自然景深（散景），扣分为 0。若存在人工退化，按区域语义价值给不同处罚：主要主体或显著前景可扣 1.0 至 2.0 分；背景或非显著区域可扣 0.2 至 0.5 分，并考虑空间语境，例如封闭室内背景比远处室外背景扣得更多。基础分扣减这些处罚，得到最终目标评分。
4. **共识与质量保证。** 如果专家分数方差过大，或对语义归属存在根本分歧（例如无法一致判断退化区属于前景主体还是背景），标记该样本，予以剔除。

### A.3 异步生成 CoT 轨迹

高分辨率原图和密集裁图使串行生成数千张图像的推理轨迹代价过高。我们开发了 Python 异步流水线，让多模态模型以较高并发合成 CoT，分三个关键环节：

1. **动态预处理与编码。** 采用 Lanczos 自适应重采样，将原图最长边限制为 1,024 像素，在保留整体缺陷特征的同时控制视觉 token 和带宽，随后编码为 Base64 供 API 传输。
2. **信号量控制并发。** 用异步信号量将并发限制在 5，以并行处理图像批次、提高吞吐量并避免超过 API 速率限制；aiohttp 的非阻塞网络 I/O 防止图像编码和 API 等待成为瓶颈。
3. **稳健输出解析。** 以正则表达式从混合文本中取出 JSON 结构，即使模型以 Markdown 围栏或仿 XML 标记包装结果，也能提取合法轨迹。

### A.4 面向轨迹合成的上下文感知提示

SFT 轨迹既要沿合理的逻辑抵达人工真值，又不能让模型知道真值是事先提供的，否则会在 SFT 时造成数据泄漏。为防止合成阶段的视觉幻觉和事后找理由，我们使用严格约束的隐状态锚定提示。合成教师可看到全局目标分数、各裁图的精确退化标签及其类型，例如马赛克、扫描线或无缺陷。它必须严格依照已注入的真实缺陷组织推理，同时以独立评价图像的方式输出，不得透露真值已提供。

**自主式轨迹合成的系统提示（译）：**

> 你是资深图像质量评估专家。请为 SFT 数据集生成逐步推理轨迹。你会秘密获得目标基础分、最终目标分和每张裁图的退化真值标签（如裁图 1 无缺陷，裁图 2 有马赛克），不可透露。应像从零评价图像那样回答，不能提及专家分数或给定标签，必须将缺陷表述为你自己观察到的。关注五类人为退化：马赛克、JPEG 压缩、色调分离、扫描线或网格、噪声或模糊。
>
> 第一步，给出全局技术保真度分析，并以与目标基础分完全一致的分数结尾。第二步，局部审视并计算：标签为清晰的裁图应判为无缺陷、扣分为零，可说明这是自然散景或正常纹理；有退化的裁图必须只使用给定的真实退化类型，并让扣分理由和数额将基础分过渡到最终分。例如仔细观察后发现背景中有严重马赛克块，因此扣 2.0 分。不要凭空添加标签中没有的缺陷。
>
> 只输出对话轨迹，即推理、工具调用与最终评分；不要输出 JSON 元数据，仅提供 SFT 助手自然文本。

隐状态锚定让轨迹与人类共识对齐，同时保留独立演绎推理的表达形式，可用于 SFT。


## 附录 B：推理流水线实现细节

为评估 Q-Probe 对高分辨率细微退化的检测能力，我们基于 vLLM 实现专用推理流水线，支持多轮视觉推理与动态工具调用，能够主动放大可疑区域。

### B.1 引擎配置与分辨率管理

使用 vLLM 提高推理吞吐与内存效率。为处理经常超过 4K 的 Vista-Bench 图像，视觉处理器的最少像素参数设为 256×28×28，最多设为 2,560×28×28，尽量保住初次全局编码所需的高频信息，避免丢失小马赛克块或网格线。推理运行在两张 NVIDIA RTX 4090，采用 bfloat16，张量并行度为 2，并启用前缀缓存以加快多轮对话中的共享系统提示处理。

### B.2 智能体推理循环

这不是静态推理，而是多轮的“观察—推理—行动”循环：

1. **初始化。** 系统提示定义五种目标退化（马赛克、JPEG 压缩、色调分离、扫描线、网格）和零扣分规则；随后输入高分辨率图像的全局视图。
2. **全局分析并提出假设。** 模型先评价全局技术保真度。若发现全局视图上无法确认的潜在局部退化，便在工具调用 XML 标签中生成归一化边框坐标，申请更细致的检查。
3. **动态执行工具。** 解析器以正则表达式监测流式输出；检测到 crop_image_normalized 后暂停文本生成，执行裁图：

$$
I_{\mathrm{crop}}=\operatorname{Crop}(I_{\mathrm{global}},[x_1,y_1,x_2,y_2])
$$

式 (9) 中，Iglobal 是高分辨率源图，Icrop 为通过归一化边框坐标取得的局部图，裁切在原始像素上实现，不使用缩小后的视觉 token，以尽量保持清晰度。

4. **更新上下文。** 裁图编码为 Base64，并作为一条新用户消息追加到历史记录。模型恢复生成，根据新证据确认或否定退化假设。
5. **结束。** 循环最多 6 轮。如果模型停止调用工具或输出最终分数，提前结束。

### B.3 状态管理与复现

为保证可复现并便于分析误差，流水线将完整对话历史（文本推理、工具参数和裁图序列）序列化为 JSON。推理时以 Base64 传递图像；存档时只保留本地路径，例如 image_id_turn_i_crop_j.png，以便控制日志体积。结构化日志可定量分析观察行为，例如计算裁框 IoU。

### B.4 提示工程

系统提示承担四项职责：指定角色、定义缺陷类别、约束流程、统一输出。实际提示文本的中文译文如下：

> 你是图像质量评估专家助手。请分析图像的技术退化，重点检查：一，马赛克或像素化，即块状结构；二，JPEG 压缩，即振铃和块效应；三，色调分离，即色带或渐变丢失；四，扫描线或网格，即人为线条覆盖；五，噪声或模糊，例如 KADID-10k 的常见退化。
>
> 先简述全局内容与感知质量，判断锐度、噪声；随后主动寻找上述伪影。怀疑特定区域（如背景纹理或边缘）存在伪影时，用 crop_image_normalized 仔细检查。最后按程度打分：5.0 优秀，无可见缺陷；4.0 良好，只有仔细观察才看到轻微缺陷；3.0 一般，缺陷显眼但仍可辨认内容；2.0 较差，缺陷明显影响质量；1.0 很差，退化极其严重。
>
> 最终回答最后必须以 XML 标记输出最终分数，如 &lt;score&gt;3.45&lt;/score&gt;。

## 附录 C：监督微调数据构建

为了使智能体同时获得稳健的视觉感知和推理能力，我们构建 Probe-CoT-3K，用严格的合成策略配对图像和多轮对话轨迹。虽然轨迹使用附录 A 所述的隐藏真值锚点合成，但最终 SFT 数据严格模拟零样本的真实推理场景，避免泄漏。

### C.1 数据格式与模板

Probe-CoT-3K 的每条数据采用统一的多轮格式：系统提示定义智能体角色及退化分类；用户只提供图像和通用请求（例如“请分析图像质量”），不向受训模型暴露真值分数；助手给出全局评价和基础分，可选择调用裁剪工具，对返回的局部进行分析，进而扣分得到最终结果。隐提示使这一轨迹从表面独立的观察过程自然推导到正确人工评分。

![表 5：高分辨率智能体路径的 SFT 数据模板](images/table_05.png)

**表 5.** 高分辨率或智能体路径（工具调用）模板。用户只发送全图和评估要求；助手初评清晰、构图良好，基础分 4.5，但怀疑背景复杂纹理有压缩伪影，于是调用裁剪。用户消息回传裁图；助手确认背景并非只有自然散景，而是存在明显 8×8 马赛克块，扣 2.0 分，最终评分 2.5。示例不给助手真值作为用户输入。

![表 6：低分辨率直接路径的 SFT 数据模板](images/table_06.png)

**表 6.** 低分辨率或直接路径（无工具调用）模板。用户发送全图和评估要求；助手从全局已看到各处严重且均匀的传感器噪声和模糊，故不做局部放大，判定技术保真度很低，最终评分 1.2。

### C.2 轨迹多样性与质量控制

智能体 SFT 面临的主要困难是防止捷径学习，例如只看是否调用了剪裁工具就给低分。为此加入三种轨迹并使其相互平衡：

1. **正向轨迹。** 放大树叶、织物等复杂纹理，正确识别为无缺陷，零扣分。
2. **负向轨迹。** 确认裁图确有 JPEG 块等退化，扣分幅度与专家意见相符。
3. **仅全局轨迹。** 图像明显低分辨率或低质量时，不放大，直接根据全局视图说明分数。

表 5、6 给出最终数据组织示例。用户提示完全不含目标分数，促使模型学习如何将视觉特征映射到多轮推理行为。

## 附录 D：Vista-Bench 补充说明

Q-Probe 在 Vista-Bench 上显著优于全局视图方法。我们将其归因于从被动观察转到主动、上下文感知的智能体探查：

1. **精细感知与粗粒度全局评分。** 既有多模态模型主要看全局，4K 等场景的细微退化往往在编码时消失，实质上只能凭低保真全局印象猜分。Q-Probe 主动定位、放大并检查微小缺陷，再结合受损区域的语义重要性估计感知影响。例如，对主体伪影重扣分，对自然背景散景不扣分。这使评分逻辑更接近人的视觉注意力，而非只判断缺陷存在与否。
2. **泛化到未见退化。** Vista-Bench 的测试部分有策略地引入训练未出现过的退化类型，检验提升究竟来自视觉理解还是对训练分布的过拟合。依赖记忆固定伪影特征的基线常在这类分布外样本上失败，但 Q-Probe 仍保持较高表现。作者据此认为，模型已超越简单模式匹配，即使先前未见特定退化，也能判断一般视觉异常如何损害整图保真度。

## 附录 E：局限与失败案例

我们分析成功案例和失败模式。对于典型高分辨率场景（图 6），上下文感知裁图能区分人工退化与自然景深。智能体定位低质量区域，同时忽略不属于主体的自然虚化背景，遵循零扣分规则。

![图 6：自然散景零扣分的成功案例](images/fig_06.png)

**图 6.** 正确找出主体，对背景自然散景不扣分，体现了上下文感知裁剪在常规场景中的有效性。

**失败一：前景与背景的语义纠缠。** 单独的远景虚化一般能正确忽略；但背景纹理若与主体叙事紧密相联（例如汽车背后的复杂街景），模型的注意力会被这种联系扰乱。它可能把复杂自然纹理当成噪声或处理伪影，去裁不相关区域并不合理扣分，说明需要更强的场景构图语义理解。

![图 7：语义纠缠](images/fig_07.png)

**图 7.** 背景与主体高度相关时，散景辨别能力下降，复杂背景纹理可能被认作伪影并触发错误裁剪。

**失败二：空间语境不敏感。** 模型通常把各类背景退化都轻微扣分，忽略室内外的差别。因为室内空间受限，背景伪影比开阔场景的远背景更影响感知；它虽然不如主体缺陷重要，也不能忽略。现有模型没能适当扣分，常低估室内背景噪声。

![图 8：空间语境不敏感](images/fig_08.png)

**图 8.** 受限室内空间的背景伪影仍明显，应该适度扣分，但智能体给的惩罚过小。

**失败三：显著性偏差。** 主体定义有歧义时会偏置裁框。图 9 中，它因远处小房子是唯一明显建筑而将其视为主体，把接近画面一半且主导视觉体验的河流当作背景。明显水面上的退化本应显著损害感知质量，错误的背景判定导致推理忽略缺陷，最终评分偏高。

![图 9：显著性偏差](images/fig_09.png)

**图 9.** 模型对独特物体的偏好导致错选远处房屋为主体，未对占据主导面积的河面退化充分扣分。

## 附录 F：额外实验与分析

以下补充实验、消融和人工标注细节来自论文答辩阶段的讨论。

### F.1 通过成对优化减轻语义鲁棒性偏差

语义鲁棒性偏差是指过度重视全局语义而忽视关键局部缺陷。已有排序式 RL 常进行组级图像比较，例如 VisualQuality-R1 的组大小为 6，可能无意中巩固全局判断而弱化局部敏感性。Q-Probe 采用成对的对比优化（每组比较两张图），以精细而动态地学习，从而减轻全局偏差。表 7 表明，直接用 SFT 作为阶段 1，在全局质量占主导的低分辨率 SPAQ、KonIQ 上可以保持竞争力甚至更强，却也容易锚定在宏观语义上并忽略局部退化，致使其在高分辨率 Vista-Bench 表现最弱。

组级对比 RL（如组大小 6 的 VisualQuality-R1）相对 SFT 略微提高局部敏感性，却仍更强调全局一致。成对 RL 分离细微相对差异，使模型继续具备探索高分辨率细节的能力，给后续主动裁图打下偏差更小的基础。作者另抽取了 Vista-Bench 中关键区域有局部模糊的 500 张样本，VisualQuality-R1 平均 3.94，明显高估；Q-Probe 平均 2.06，更接近人工真值均分 1.82。

![表 7：第一阶段预对齐策略和组大小](images/table_07.png)

**表 7.** 比较仅阶段 1 的成对方法、VisualQuality-R1 方法、SFT 方法，列为 Vista、SPAQ、KADID、KonIQ 上的 SRCC／PLCC。

### F.2 训练稳定性：不确定性感知对齐与 Bradley–Terry

IQA 具有主观性，单样本排序损失（如 Bradley–Terry）使第一阶段容易在模棱两可的样本上拟合噪声。Q-Probe 通过多次采样的方差信息对齐，减小高不确定性样本梯度的权重。表 8 显示，该方法在所列各数据集上均胜过 Bradley–Terry。表 9 跟踪训练中预测分数的平均标准差；Bradley–Terry 遇到优化瓶颈，主观噪声过拟合后离散程度反复波动（约 0.15–0.20）；本方法持续下降，训练更稳定。

![表 8：强化学习建模方法的性能对比](images/table_08.png)

**表 8.** 仅阶段 1，本方法与 Bradley–Terry；列依次为 Vista SRCC、Vista PLCC、SPAQ SRCC、SPAQ PLCC、KADID SRCC、KonIQ SRCC。

![表 9：第一阶段训练中分数离散程度的变化](images/table_09.png)

**表 9.** 第一阶段各训练步的离散程度；蓝色为本方法，灰色为 Bradley–Terry，分别报告 Vista、KADID 和 KonIQ。

### F.3 定位精度与 SFT 的权衡

在第二阶段，我们主动放宽严格定位要求，使模型同时学习退化与背景，防止形成“裁剪就是退化”的虚假因果偏差。如表 10，这以少量 mIoU 换取 SRCC／PLCC 的大幅提升。第三阶段用专门的位置奖励恢复并进一步提高 mIoU，优化细粒度检测。

![表 10：定位精度的权衡](images/table_10.png)

**表 10.** 配置 A 严格只看退化区域，配置 B 混合退化和背景，配置 C 为含第三阶段的完整流程；列为平均 IoU、SRCC、PLCC。A/B 不含第三阶段。

### F.4 解耦强化学习后训练的奖励参数

我们消融第三阶段的三个权重：准确性 α、定位 β、格式 γ。准确性奖励中的温度 τ 按经验设为 1.0（见式 6）。表 11 显示，降低评分或定位权重都会减弱性能；格式奖励影响较小，前两项是 Q-Probe 精度的主要来源。

![表 11：解耦奖励的权重消融](images/table_11.png)

**表 11.** 评分、定位、格式三种奖励权重及其对应的 SRCC、PLCC。

### F.5 严格人工标注与真值验证

Vista-Bench 的最终真值完全来自独立的人工标注。鉴于 IQA 的主观性，不使用自动化系统或大模型评分，而由专门的领域专家对全量图像进行系统且交叉验证的评价。独立打分方差过大、无法形成共识的样本会被严格剔除；专家对局部区域属于主要前景还是背景等语义类别有分歧时，也会剔除。所有数据划分均经人工审核，以兼顾多个判断者的意见和数据保真度。


## NeurIPS 论文核对清单

以下为论文所附核对清单的中文翻译。“是”和“不适用”均为论文作者的作答，不代表独立核查结论。

### 1. 主张

**问题：** 摘要和引言的主要主张是否准确反映论文贡献及范围？  
**回答：是。** 摘要和引言明确列出 Vista-Bench、Q-Probe 和三阶段训练，这些贡献均在方法和实验中得到广泛支持。

**指南：** 不适用表示摘要和引言没有载明论文主张。应在摘要或引言清楚说明主张、贡献及重要假设和局限；回答否或不适用不利于评审。主张应与理论和实验结果一致，并反映结果可预期泛化到何种场景。可以用有待实现的目标作为动机，但应明确论文并未实现这些目标。

### 2. 局限

**问题：** 论文是否讨论了工作局限？  
**回答：是。** 附录 E 专节讨论并图解了语义纠缠、空间语境不敏感和显著性偏差。

**指南：** 不适用表示没有局限；否表示虽有局限但未讨论。建议单列局限性章节；应说明强假设及违反假设时的稳健性，如独立性、无噪声、模型设定正确、仅局部成立的渐近近似，并分析现实中何时会违背以及后果。应说明主张适用范围，例如仅测试少数数据集或少量运行，阐明实证结果背后的隐含假设。应分析影响性能的因素，例如低分辨率和弱光会降低人脸识别效果，专业术语可能妨碍语音转写生成课程字幕。应讨论计算效率及算法随数据规模的变化，以及适用时在隐私、公平方面的局限。虽然作者或忧虑坦白局限影响录取，但未披露而被评审发现风险更大；透明有助于建立学术规范，评审也获告知不因诚实披露局限而处罚作者。

### 3. 理论假设与证明

**问题：** 每项理论结果是否提供全部假设及完整准确的证明？  
**回答：不适用。** 本文侧重实证和方法，提出智能体 IQA 框架与新基准，不涉及正式理论证明。

**指南：** 不适用表示无理论结果。定理、公式、证明应编号并互相引用；假设应在定理中明确写出或引用。证明可在正文或补充材料，若在后者建议补以简明直觉；正文的非正式证明亦应配上正式证明。证明依赖的定理与引理要正确引用。

### 4. 实验结果的可复现性

**问题：** 无论是否提供代码和数据，论文是否充分披露重现主要结果所需、且会影响主张或结论的信息？  
**回答：是。** 文中给出底座、GRPO 生成次数、学习率等超参数，说明评价指标以及合成轨迹和推理所用的系统提示。

**指南：** 不适用表示无实验；有实验却回答否不利于评审，因为有无代码与数据都应重视复现。若贡献是数据集或模型，应说明使结果可复现或可验证的步骤。新架构可充分描述结构；特定模型与实证结果可能需要公开同数据复跑或模型访问途径。放出代码和数据是常见途径，也可提供详尽说明、托管模型入口或检查点，具体取决于贡献类型。NeurIPS 不强制开源，但要求合理的复现路径：新算法应有复现方法；新架构应有完整架构说明；新模型应可访问或可通过开放数据、数据构建说明等重训。确有难度时可解释具体方案，闭源模型可以只给注册用户访问，但其他研究人员仍应有途径复现或验证。

### 5. 数据与代码的开放

**问题：** 是否按补充材料所述开放数据、代码并提供足够指引，忠实复现主要结果？  
**回答：是。** 作者称代码与数据包含于随附补充材料，正文及附录详述实现和数据构建，包括真值评分与 CoT 推理。

**指南：** 不适用表示无需要代码的实验。参阅 [NeurIPS 投稿代码和数据政策](https://neurips.cc/public/guides/CodeSubmissionPolicy)。开放是鼓励而非普遍强制，不能仅因没有代码拒稿，除非开放是贡献的核心，例如新开源基准。应给出所需命令和运行环境，说明如何获取与预处理原始、预处理、中间和生成数据，提供新方法及基线的实验复现脚本；如果仅支持部分实验，指明缺少哪些及原因。初次投稿时适用的代码和数据应匿名化。推荐在补充材料中提供尽可能多的信息，也可提供网址。

### 6. 实验设定与细节

**问题：** 是否说明理解结果所需的训练和测试细节，如数据划分、超参数、如何选取及优化器？  
**回答：是。** 第 4.1 节报告了 AdamW、学习率、GRPO 生成数、裁剪阈值，以及批次及裁图设置等关键参数。

**指南：** 不适用表示无实验。应在正文提供理解结果所需的信息，完整细节可随代码、附录或补充材料给出。

### 7. 实验统计显著性

**问题：** 是否报告正确界定的误差条或其他适当的统计显著性信息？  
**回答：是。** 作者在不同训练步上，针对重复推理统计平均预测标准差（图 4、表 9），用于实证展示稳定性和离散程度的降低。

**指南：** 不适用表示无实验。至少对支撑主要主张的实验，若提供误差条、置信区间或显著性检验可回答是。应注明误差条涵盖哪些变化（如划分、初始化、参数抽样或整个运行），解释计算方法（显式公式、库函数、bootstrap 等）、假设（例如误差正态），以及是否为标准差或标准误。可报告一倍标准差，但应明示；未经正态检验时，宁可写两倍标准差也不要声称是 96% 置信区间。对非对称分布，图表中的对称误差条不应超出合法范围，如得到负错误率。正文应说明计算方式并交叉引用相应图表。

### 8. 算力资源

**问题：** 对每项实验，是否给出复现所需算力信息，包括计算硬件类型、内存和运行时间？  
**回答：是。** 作者明确指出实验使用八张 NVIDIA A100（80 GB），推理部署在 NVIDIA RTX 4090。

**指南：** 不适用表示无实验。注明 CPU/GPU 等设备类型、内部集群或云服务商与相关内存、存储；给出各次实验和总算力估计；如果研究整体还用了论文未报告的算力，如预实验和失败实验，也应披露。

### 9. 伦理规范

**问题：** 论文中的研究是否在各方面均符合 [NeurIPS 伦理规范](https://neurips.cc/public/EthicsGuidelines)？  
**回答：是。** 研究以安全方式改进 IQA 方法，没有明显伦理违规、恶意使用场景或有害数据处理。

**指南：** 不适用表示作者尚未阅读规范。若答否，说明为何需要例外。适用时保持匿名，例如涉及特定司法辖区的法律与监管因素。

### 10. 广泛影响

**问题：** 是否讨论了潜在的正面和负面社会影响？  
**回答：不适用。** 作者认为本文聚焦高分辨率 IQA 技术本身，没有潜在的正面或负面社会影响。

**指南：** 不适用表示无社会影响。答不适用或否须说明为何没有社会影响或未讨论。负面影响可能来自恶意或意外用途（如虚假信息、仿冒身份或监控），以及不公、隐私、安全等问题。基础研究常不直接对应应用；若存在通往负面应用的直接路径应指出，例如更逼真的生成模型可能用于带欺骗意图的深度伪造，但不必泛称通用神经网络优化会加速深度伪造。应考虑按设计正确运行、按设计但运行错误，以及有意或无意误用造成的各种风险。若有负面影响，可讨论受控发布、在提出攻击时一并给出防御、监测滥用、跟踪系统从反馈中学习的变化，以及提高机器学习效率和可及性等缓解方式。

### 11. 防护措施

**问题：** 对滥用风险较高的数据或模型（如预训练语言模型、图像生成器、抓取的数据集），是否说明负责任发布的防护措施？  
**回答：不适用。** Q-Probe 和 Vista-Bench 用于评价技术保真度和失真，作者认为其误用风险较生成模型或敏感人口统计数据集低。

**指南：** 不适用表示不存在上述风险。高滥用或双重用途风险模型应有受控使用措施，例如使用规则、访问限制或安全过滤。公开抓取数据集可能带来安全风险，应说明怎样避免发布不安全图像。有效防护是有挑战的，虽并非许多论文所必需，仍建议作者诚意考虑。

### 12. 既有资产的许可

**问题：** 是否正确署名既有代码、数据和模型的创作者或原所有者，并明确遵守许可及使用条款？  
**回答：是。** 作者称已按学术规范引用 HR-Bench 4K、UHD-IQA、KADID-10k 以及 Qwen2.5-VL-7B 底座，但没有在正文逐项抄录许可。

**指南：** 不适用表示未使用既有资产。引用原代码包或数据集的论文；写明所用版本，条件允许时附链接；每项资产写明许可名称（如 CC BY 4.0）；如果数据由特定网站抓取，说明其版权和服务条款。发布资产时，应在包中附许可、版权和使用条款。Papers with Code 等已有部分许可索引。重打包既有数据，在衍生资产许可有变化时，应同时给出原许可和衍生许可。找不到公开信息时，宜联络作者确认。

### 13. 新资产

**问题：** 是否充分说明新资产，且文档与资产一同提供？  
**回答：是。** 正文和附录详述 Vista-Bench 的小波退化、标注过程及 Probe-CoT-3K 的 SFT 格式。

**指南：** 不适用表示未发布新资产。数据、代码、模型应采用结构化模板说明，例如训练、许可与局限；应讨论如何取得资产相关人员的同意。投稿时如适用须匿名化，可用匿名化链接或 ZIP。

### 14. 众包与人类参与研究

**问题：** 如适用，是否给出参与者所收指令全文与截图，以及报酬详情？  
**回答：是。** 附录 A.2 给出人工标注流程与完整指令。六位领域专家或博士研究人员的工作均由实验室经费按机构标准支付，符合道德用工规范。

**指南：** 不适用表示既无众包也无人类参与研究。可以附在补充材料，但人类参与是主要贡献时，正文应尽量详述。按 NeurIPS 伦理规范，数据采集、策展和其他劳务的从业者至少应获得数据采集方所在国家规定的最低工资。

### 15. 人类参与研究的伦理审查（IRB 或同等机构）

**问题：** 是否描述对受试者的潜在风险、是否向其披露，以及是否取得伦理委员会或适用制度下的同等批准？  
**回答：不适用。** 参与者仅为评价图像技术质量的专家。作者认为这属于常规数据标注，不涉及通常需要伦理审查的风险或干预。

**指南：** 不适用表示无众包或人类受试者研究。部分国家要求所有人类研究都进行伦理审查，若已获批，须在论文中说明。程序因机构及所在地而异，作者须遵循 NeurIPS 和其机构的规范。初次投稿时如适用，不应披露可破坏匿名性的信息，如开展伦理审查的机构。

