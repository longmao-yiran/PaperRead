# TEASR: Training-Efficient Any-Step Diffusion Transformer for Real-World Image Super-Resolution

## 一、论文基本信息

- **论文类型**：真实场景图像超分辨率（Real-ISR）
- **会议与版本**：ECCV 2026；arXiv:2606.16188v2，2026-08-11
- **作者**：Xiang Gao、Chenxin Zhu、Yushun Fang、Qiang Hu、Xiaoyun Zhang
- **作者单位**：上海交通大学
- **论文链接**：<https://arxiv.org/abs/2606.16188>
- **代码**：<https://github.com/MediaX-SJTU/TEASR>
- **任务设置**：四倍真实图像超分；从低质量图像恢复真实感与结构保真兼具的高质量图像。

## 二、摘要总结

真实场景图像超分的输入同时含有未知模糊、噪声、压缩和设备退化；仅用像素回归会过平滑，而扩散模型虽具有强生成先验，却通常需要许多次采样。已有单步蒸馏方法能加速推理，但训练往往需要教师、学生及判别器等多个共驻模型，显存负担很重，难以扩展至大规模 Diffusion Transformer；并且它们大多固定在单步范式，不能按延迟预算继续采样以提升视觉质量。

TEASR 提出训练高效的任意步数超分框架。其核心是 **Self-Adversarial Distillation（SAD）**：一个条件流匹配模型同时表示真实轨迹与由自身单步结果诱导的伪轨迹，以二者速度场差异构造分布校正信号，因此无需外部教师或判别器。针对不同噪声时刻的校正可靠性不一致，作者进一步提出 **Time-Aware Rectification（TAR）**，抑制高噪声阶段不可靠的梯度、强调低噪声阶段的精细结构信息。网络则采用带 **Decoupled Timestep Condition（DTC）** 的双分支 DiT：噪声分支接收当前时间，条件分支接收目标时间，使当前噪声状态与去噪目的地不在同一时间嵌入中混叠。

在 RealSR、DRealSR 与 DIV2K-Val 上，TEASR 仅维护一个训练模型便取得有竞争力的单步结果，并能在无额外训练下使用 1、2、4、8 或 30 步采样。作者还报告可将 20B Qwen-Image 用于该蒸馏任务。论文的主要意义是将高效单步恢复与可扩展的多步细化统一在同一生成模型中，而不是把二者视为互斥方案。

## 三、研究背景

### 3.1 已有研究进展

真实超分的早期方法通常优化 PSNR 一类逐像素误差，内容对齐但纹理易模糊。GAN 改善感知质量，却可能出现训练不稳定、模式坍塌和伪影。扩散模型通过预训练图像先验生成细节，成为当前真实超分的重要路线；DiT 又提供了更强的可扩展性。

扩散模型的不足是迭代采样慢。渐进蒸馏、一致性模型可以减少步数，但极端的一步生成常明显降质。OSEDiff、TSD-SR 等单步真实超分方法通过多模型蒸馏获得速度，却在训练时维护三套模型，且大多不能利用额外采样计算来继续提升结果。

### 3.2 具体科学问题

论文要同时解决三件事：第一，不依赖外部教师或判别器获得单步分布匹配信号；第二，让一个模型覆盖单步到多步采样；第三，在任意步一致性目标需要两个时间步时，保留“当前噪声等级”和“目标终点”两种不同信息，以避免时间条件纠缠导致的结构恢复损失。

## 四、研究方法

### 4.1 数据来源和范围

训练 HQ 数据来自 LSDIR 与 FFHQ 的前 10,000 张图像，合计 94,991 张。LQ 图像采用 Real-ESRGAN 的在线退化管线合成，参数设置与已有工作一致。评测使用真实数据集 RealSR、DRealSR，以及按 OSEDiff 设置评估的合成集 DIV2K-Val。默认使用空文本提示。

指标包括全参考的 PSNR、SSIM、LPIPS、DISTS、FID，以及无参考的 MUSIQ、MANIQA、NIQE。前者更强调与 GT 的一致性，后者更接近真实输入没有 GT 时的感知质量评价。

### 4.2 任意步一致性的条件流匹配基础

模型在 VAE latent 空间内工作。设当前状态为 $z_t$、当前时间为 $t$、目标时间为 $s$、中点为 $m=(t+s)/2$。它要求从 $t$ 直接跳到 $s$ 的速度，与经过中点的复合速度一致。

$$
\mathbf{v}_1=v_\theta(z_t,t,s)
$$

其中 $v_\theta$ 是速度网络，$\mathbf{v}_1$ 是从 $z_t$ 直接前往时间 $s$ 的捷径速度；该预测在推理中允许跨越任意长度的时间区间。

$$
z_m=z_t-\frac{t-s}{2}v_\theta(z_t,t,m)
$$

该式以速度网络先得到中点状态 $z_m$。$t-s$ 是本次跳转长度，构造 $z_m$ 是为了取得两段轨迹的训练参照。

$$
\mathbf{v}_2=\frac{1}{2}v_\theta(z_t,t,m)+\frac{1}{2}v_\theta(z_m,m,s)
$$

$\mathbf{v}_2$ 是经中点两段路径的合成速度；它与 $\mathbf{v}_1$ 对应同一总体迁移，但通过两次网络预测得到。

$$
L_{\mathrm{cons}}=\lVert\mathbf{v}_1-\mathbf{v}_2\rVert_2
$$

$L_{\mathrm{cons}}$ 将直接路径与两段路径对齐。它与后续的 Flow Matching 损失共同训练真实轨迹，使模型既能预测局部速度，也能支持任意跨度的采样。

### 4.3 SAD：在一个模型中构造真实与伪轨迹

![图 2：整体 SAD 框架。红色为真实轨迹，绿色为伪轨迹；冻结的噪声分支保留生成先验，LoRA 只训练条件分支。](images/fig_02_sad_framework.png)

图 2 展示 SAD 的数据流。LQ/HQ 经 VAE 编码后进入双分支 DiT：真实轨迹先进行 Flow Matching 和一致性训练；网络由纯噪声直接得到单步伪样本，再通过像素重建、伪轨迹建模及 TAR 校正共同更新同一个模型。

真实轨迹的基础损失为：

$$
L_{\mathrm{base}}=L_{\mathrm{flow}}+\lambda_{\mathrm{cons}}L_{\mathrm{cons}}
$$

$L_{\mathrm{flow}}$ 让 $v_\theta$ 学习真实数据与噪声之间的瞬时速度，$L_{\mathrm{cons}}$ 则使用前一小节的跨步一致性。前者是后续分布校正的真实速度锚点，后者是任意步推理能力的来源。

从纯噪声作一次端到端预测，产生单步伪样本：

$$
z^{\mathrm{fake}}=\epsilon-v_\theta(\epsilon,1,z_{\mathrm{lq}},0)
$$

$\epsilon$ 是高斯噪声，$z_{\mathrm{lq}}$ 是 LQ latent，时间对 $(1,0)$ 表示从纯噪声直达数据端。$z^{\mathrm{fake}}$ 是训练时的单步输出；随后既被解码为图像计算保真损失，也被用来构建伪轨迹。

伪轨迹通过对停止梯度的单步结果重新加噪获得：

$$
z_{t'}^{\mathrm{fake}}=t'\epsilon^{\mathrm{fake}}+(1-t')\operatorname{sg}(z^{\mathrm{fake}})
$$

$\operatorname{sg}$ 表示 stop-gradient，避免该分支直接修改 $z^{\mathrm{fake}}$；$\epsilon^{\mathrm{fake}}$ 为重新采样的高斯噪声。模型以负的目标时间标记并学习伪分布速度：

$$
L_{\mathrm{adv}}=\mathbb{E}\lVert v_\theta(z_{t'}^{\mathrm{fake}},t',z_{\mathrm{lq}},-t')-(\epsilon^{\mathrm{fake}}-\operatorname{sg}(z^{\mathrm{fake}}))\rVert_2
$$

负目标时间 $-t'$ 是论文在同一网络中区分伪轨迹与真实轨迹的编码约定。$L_{\mathrm{adv}}$ 让 $v_\theta$ 表示当前单步生成分布，而不是直接让其靠近真实分布；二者之差留给 TAR 使用。

为避免早期的 $z^{\mathrm{fake}}$ 无意义而使伪轨迹不稳定，作者直接把它解码到像素空间：

$$
x^{\mathrm{fake}}=\mathcal{D}(z^{\mathrm{fake}})
$$

$\mathcal{D}$ 是冻结 VAE 解码器，$x^{\mathrm{fake}}$ 是单步图像结果。它与 HQ 图像 $x_0$ 构成混合重建约束：

$$
L_{\mathrm{data}}=L_{\mathrm{MSE}}(x^{\mathrm{fake}},x_0)+\lambda_{\mathrm{lpips}}L_{\mathrm{lpips}}(x^{\mathrm{fake}},x_0)
$$

$L_{\mathrm{MSE}}$ 锚定基本内容，$L_{\mathrm{lpips}}$ 约束感知相似性；该项把单步结果与真实 HQ 直接相连，稳定随后的伪分布学习和校正。

### 4.4 TAR：按噪声可靠性进行分布校正

对重新加噪的 $z_s^{\mathrm{fake}}$，网络以负、正目标时间分别预测伪、真实速度：

$$
\Delta_v(z_s^{\mathrm{fake}})=v_\theta(z_s^{\mathrm{fake}},s,z_{\mathrm{lq}},-s)-v_\theta(z_s^{\mathrm{fake}},s,z_{\mathrm{lq}},s)
$$

$\Delta_v$ 是伪轨迹速度减真实轨迹速度。它是 SAD 的分布匹配方向：通过减小该差异，单步结果被推向真实数据分布。高 $s$ 时 latent 主要是噪声、该差异估计不可靠；低 $s$ 时结构可辨，校正更可信。

论文从 KL 散度的梯度与 Flow Matching 的 score–velocity 关系推导出时间权重：

$$
w(s)=\frac{(1-s)^2}{s}
$$

$w(s)$ 使 $s$ 接近 1 时的噪声主导梯度被抑制，并放大低噪声区域的结构与纹理校正。实现中 $s$ 从区间 $[0.05,0.95]$ 采样，避免端点数值不稳定。

$$
L_{\mathrm{rectify}}=\lVert v_{\mathrm{e2e}}-\operatorname{sg}[v_{\mathrm{e2e}}-w(s)\Delta_v]\rVert_2^2
$$

$v_{\mathrm{e2e}}=v_\theta(\epsilon,1,z_{\mathrm{lq}},0)$ 是单步速度预测。右侧停止梯度目标将 TAR 的方向传回这一预测，而不在构造目标处反传；它把真实/伪轨迹速度差转化为可优化的单步蒸馏损失。

### 4.5 DTC：双分支的解耦时间条件

DiT 输入序列被分为噪声分支与条件分支。噪声分支接收当前 noisy latent 与当前时间 $t_{\mathrm{cur}}$，其参数冻结以保护预训练生成先验；条件分支接收 LQ latent 与目标时间 $t_{\mathrm{tar}}$，只在该分支加入 LoRA 微调。两个 token 序列经自注意力交互，使 LQ 信息可空间对齐地注入生成过程。

与把 $t_{\mathrm{cur}}$、$t_{\mathrm{tar}}$ 相加或作数值融合不同，DTC 将二者始终放在不同分支中：前者回答“当前有多噪”，后者回答“本步要走向哪里”。这是对真实超分尤其重要的设计，因为错误的噪声等级感知容易导致过平滑或虚假纹理。

### 4.6 训练目标、超参数与任意步推理

完整优化目标为：

$$
L_{\mathrm{total}}=\lambda_{\mathrm{flow}}L_{\mathrm{flow}}+\lambda_{\mathrm{cons}}L_{\mathrm{cons}}+\lambda_{\mathrm{data}}L_{\mathrm{data}}+\lambda_{\mathrm{adv}}L_{\mathrm{adv}}+\lambda_{\mathrm{rectify}}L_{\mathrm{rectify}}
$$

论文设 $\lambda_{\mathrm{data}}=\lambda_{\mathrm{adv}}=\lambda_{\mathrm{rectify}}=1$，而 $\lambda_{\mathrm{flow}}$ 与 $\lambda_{\mathrm{cons}}$ 随时间间隔变化，以优先保证局部速度的精确性：

$$
\lambda_{\mathrm{flow}/\mathrm{cons}}(t_{\mathrm{cur}},t_{\mathrm{tar}})=\tan((1-(t_{\mathrm{cur}}-t_{\mathrm{tar}}))\frac{\pi}{2.5})+1
$$

这里 $t_{\mathrm{cur}}-t_{\mathrm{tar}}$ 是本次跳转长度；当目标更接近当前时间时，该权重更强调局部、稳定的速度拟合，为后续多步 ODE 积分提供可靠基础。

补充材料给出的配置为：Qwen-Image-2512 骨干、条件分支 LoRA rank/alpha 均为 128、AdamW 学习率 5e-5、beta 为 $(0.9,0.99)$、无权重衰减、梯度裁剪 1.0、bfloat16、梯度检查点、47,496 次迭代；正文称训练约 47,000 步，使用两张 A100，批大小为 1、梯度累积为 2。论文未进一步披露训练时长、退化管线的全部随机参数或 LoRA 注入到每层的精确位置。

推理时先由编码器得到 $z_{\mathrm{lq}}$，从噪声初始化 $z_{\tau_0}$，把 $[1,0]$ 均匀分为 $N$ 段。第 $i$ 步把 $(z_{\tau_i},\tau_i)$ 送入噪声分支，把 $(z_{\mathrm{lq}},\tau_{i+1})$ 送入条件分支，并作 Euler 更新：

$$
z_{\tau_{i+1}}=z_{\tau_i}-v_\theta(z_{\tau_i},\tau_i,z_{\mathrm{lq}},\tau_{i+1})\Delta\tau
$$

$\Delta\tau=1/N$。当 $N=1$ 时，这一式就是单步恢复；更大的 $N$ 沿同一学得轨迹逐步细化，最后由 VAE 解码器输出图像。

## 五、图表分析

### 5.1 方法和主观结果图

**图 1：任务定位。**

![图 1：多步方法、固定单步方法与 TEASR 的可视化对比。](images/fig_01_any_step_overview.png)

图中 TEASR 的单步结果已优于部分多步基线，增加到 4 或 30 步后文字结构更自然。作者借此说明“任意步”不是只允许改变步数，而是让同一个模型能在低延迟与更多细化之间选择。

**图 3：SOTA 视觉对比。**

![图 3：Real-ISR 主观比较。](images/fig_03_sota_comparison.png)

四组样例覆盖枝叶、屋檐、毛绒纹理和文字。作者指出其他方法容易过平滑或产生不自然细节，而 TEASR 的边缘与文字笔画更接近 HQ；这属于定性观察，仍需结合表 1 的指标阅读。

**图 4：主文中的任意步可视化。**

![图 4：1、2、4、8、30 步 TEASR 的结果。](images/fig_04_sampling_steps.png)

增加步数后，交通灯锈迹和风车叶片等细节更明显，并减少局部不自然纹理；但同一图也显示输出内容基本保持一致，说明多步过程主要是细化而非改变全局语义。

**图 5：训练效率与 Z-Image 泛化。**

![图 5：不同蒸馏方式的训练显存、迭代时间与 Z-Image 输出。](images/fig_05_efficiency.png)

左侧显示 TEASR 在 Z-Image-6B 设置下的额外训练显存低于 DMD、ADD；右侧表明该方法也可用于较小骨干。该图支持“减少多模型共驻开销”，不等价于证明其绝对训练吞吐最高。

**图 6：DTC 与 TAR 的视觉消融。**

![图 6：DTC 和 TAR 的消融比较。](images/fig_06_ablation_visuals.png)

加入 DTC 后人脸、海面和鸟的结构更接近 HQ；加入 TAR 后作者强调棋盘格伪影减少。其对应的定量取舍见表 4。

### 5.2 主文定量表

**表 1：与 SOTA 的完整量化比较。**

![表 1：RealSR、DRealSR、DIV2K-Val 上的比较。](images/table_01_sota_results.png)

在 RealSR，TEASR 的 LPIPS 为 0.2542、FID 为 103.97，优于列出的比较对象；但 OSEDiff 的 PSNR 和 SSIM 略高。DRealSR 上，TEASR 的 PSNR/SSIM 为 28.54/0.7876，高于 OSEDiff 的 27.92/0.7835；DIV2K-Val 也是 24.36/0.6144，高于 23.72/0.6109。TEASR 训练仅维护 1 个模型，而 OSEDiff、TSD-SR 为 3 个。

**表 2：推理效率。**

![表 2：A100 上的推理显存和延迟。](images/table_02_inference_efficiency.png)

20B TEASR 的单步、4 步、30 步延迟分别为 0.72、2.48、10.31 秒，峰值显存为 59,190 MB。它显著大于 0.8B OSEDiff 的单步 0.15 秒和 5,934 MB。因此论文所谓“高效”应主要理解为训练阶段单模型化和任意步复用，不能理解为最小绝对推理成本。

**表 3：不同采样步数。**

![表 3：RealSR 上的 1 至 30 步比较。](images/table_03_sampling_steps.png)

一步的 PSNR、SSIM、LPIPS、DISTS 和 FID 均优于 30 步；NIQE 从 5.4334 降到 5.2327，部分无参考指标改善，但 MUSIQ 并不单调。故“更多步数更自然”有图像证据和部分无参考指标支持，却不是所有定量指标一致上升；这是报告中应保留的指标—视觉质量取舍。

**表 4：DTC/TAR 消融。**

![表 4：单步 RealSR 消融。](images/table_04_ablation.png)

仅加入 DTC 时，PSNR 从 24.93 提至 25.52，LPIPS 从 0.2904 降至 0.2335，说明分离时间条件主要提高保真度。再加入 TAR 后，PSNR 和 LPIPS 变为 24.83、0.2542，但 MUSIQ 从 66.39 升至 68.50、NIQE 从 6.72 降至 5.43；TAR 明确偏向感知与伪影控制。

### 5.3 补充材料：成本、训练稳定性和更多结果

**表 5：训练显存。**

![表 5：不同蒸馏式超分的训练显存。](images/table_05_training_memory.png)

补充材料以 LoRA 微调为基线。20B TEASR 从 67.18 GB 到 77.69 GB，额外增加 15.6%；对比 OSEDiff 从 4.62 GB 到 22.87 GB，增加 395%。这解释了 SAD 的工程优势，但总显存仍要求大容量 A100。

**表 6：超参数。**

![表 6：训练超参数。](images/table_06_hyperparameters.png)

该表补充了正文未完整列出的固定学习率、LoRA、精度和迭代次数，是复现时最直接的配置来源。

**补充图 1：损失曲线。**

![补充图 1：六个损失分量的训练曲线。](images/fig_07_loss_curves.png)

曲线包括 Flow Matching、一致性、MSE、LPIPS、伪轨迹和校正项。作者称各项平稳下降；从图中可见有较大 batch 级波动，但平滑趋势未见明显发散。

**补充图 2 与表 7：任意步比较和 TAR 灵敏度。**

![补充图 2：DiT4SR、OSEDiff 与 TEASR 的步数曲线。](images/fig_08_supp_any_step.png)

该图显示 DiT4SR 在极少步下 LPIPS 很差，TEASR 的曲线较稳定；OSEDiff 只提供单步点，无法形成同类曲线。

![表 7：TAR 调度函数灵敏度。](images/table_07_tar_sensitivity.png)

常数权重在 LPIPS 上最好，但出现棋盘格；$1-s$ 有所改善；理论权重 $(1-s)^2/s$ 的 LPIPS 较高，却取得 MUSIQ 68.50、MANIQA 0.6265、NIQE 5.43 和“最少伪影”的主观结论。这与主文消融相互印证：TAR 的优化目标不是单独最小化 LPIPS。

**补充图 3：早期训练稳定性。**

![补充图 3：不同迭代次数的单步估计与伪轨迹生成。](images/fig_09_early_training.png)

训练初期全局结构先出现、真实细节不足；随着训练推进，单步估计与伪轨迹均变得更自然。它解释了为何需 $L_{\mathrm{data}}$ 在早期给 $z^{\mathrm{fake}}$ 提供 HQ 锚点。

**补充图 4、5、6：更多可视化。**

![补充图 4：不同步数的额外结果。](images/fig_10_more_visuals_a.png)

![补充图 5：不同步数的额外结果。](images/fig_11_more_visuals_b.png)

![补充图 6：与多种 SOTA 和不同 TEASR 步数的额外比较。](images/fig_12_more_visuals_sota.png)

补充图 4、5 从左至右比较 LQ、HQ 与 1/4/30 步 TEASR；补充图 6 同时加入 SUPIR、DiT4SR、OSEDiff、TSD-SR。它们进一步展示了多步细化、文字/植物/物体纹理恢复及不同方法的伪影差异，但仍属于主观比较，不替代表 1 与表 3 的定量结论。

## 六、主要发现

1. **单模型 SAD 可行。** 用正/负目标时间在同一网络中区分真实、伪速度场，避免维护额外教师或判别器。
2. **DTC 改善保真。** 消融表明 DTC 对 PSNR、SSIM、LPIPS、DISTS 和 FID 的改善明显，是双时间步建模的关键结构设计。
3. **TAR 改善感知质量与伪影。** 它并非对所有全参考指标最优，而是把优化重点转向无参考感知质量和棋盘格抑制。
4. **任意步能力可用但具有取舍。** 同一网络可运行一步到 30 步；视觉上多步通常更自然，但表 3 不支持所有定量指标随步数单调改善。

## 七、核心贡献

- 提出 SAD，以同一条件流模型的双轨迹替代传统多模型单步蒸馏。
- 从 KL 分布匹配梯度推导 TAR 的时间权重，使校正聚焦于低噪声区域。
- 提出 DTC 双分支 DiT，把 $t_{\mathrm{cur}}$ 与 $t_{\mathrm{tar}}$ 显式解耦。
- 在一个模型中统一单步、少步和多步真实超分，提供可按延迟预算调整的采样接口。

## 八、研究局限

- 单模型同时承担真实轨迹、伪轨迹、一致性、重建与校正，作者承认模型容量受限时可能出现质量折中。
- 20B 骨干的单步推理仍需约 59 GB 显存，不适用于资源受限部署。
- 多步“质量提升”并非在全部指标上成立，尤其全参考指标和 FID 在表 3 中反而以一步更优。
- 训练 LQ 来自合成退化；跨相机、跨压缩链路与未知极端退化的泛化尚未系统验证。
- 论文没有给出固定步数内独立控制“真实性”和“保真度”的机制，作者也将其列为未来问题。

## 九、论文总结

TEASR 将真实超分中的单步蒸馏重写为单网络内部的真实/伪轨迹分布匹配问题。SAD 提供低显存的自对抗信号，DTC 保留当前噪声和目标终点的独立语义，TAR 则降低高噪声校正的干扰。它对工程实践的启发是：大规模生成先验的加速不必必然依赖外部教师与判别器；通过共享模型、显式条件编码和合理的目标构造，可以同时兼顾训练可扩展性、单步可用性和多步细化能力。其应用时仍应根据业务指标选择步数，并明确区分像素保真、感知质量与实际部署成本。
