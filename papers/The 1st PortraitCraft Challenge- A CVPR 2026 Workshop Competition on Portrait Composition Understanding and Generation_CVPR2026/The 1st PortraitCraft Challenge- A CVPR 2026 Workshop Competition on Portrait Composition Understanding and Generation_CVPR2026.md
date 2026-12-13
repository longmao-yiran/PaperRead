# PortraitCraft 首届挑战赛：人像构图理解与生成

> 本文整合论文原文、官方代码与此前问答。论文明确公开的流程、辅助解释和分析推断分别标注；没有公开的参数不作补全。原文中的 Track 1/Track 2 在此前对话中也称赛道 A/B。

## 一、论文基本信息

| 项目 | 内容 |
| --- | --- |
| 官方标题 | The 1st PortraitCraft Challenge: A CVPR 2026 Workshop Competition on Portrait Composition Understanding and Generation |
| 中文标题 | 首届 PortraitCraft 挑战赛：CVPR 2026 Workshop 人像构图理解与生成竞赛 |
| 论文类型 | 智能构图；比赛报告；人像美学理解与受约束生成 |
| 会议背景 | CVPR 2026 第三届 AI for Visual Arts Workshop（AI4VA） |
| arXiv | 2606.10894v1，2026 年 6 月 9 日提交 |
| 作者 | Zijie Lou、Youyun Tang、Xiaochao Qu、Haoxiang Li、Ting Liu、Luoqi Liu 等，共 43 位 |
| 作者身份与单位 | 前六位标为比赛组织者，其余为参赛者；本报告未列完整单位及作者对应关系 |
| 原文 | [摘要](https://arxiv.org/abs/2606.10894)、[PDF](https://arxiv.org/pdf/2606.10894)、[HTML](https://arxiv.org/html/2606.10894v1) |
| 基础 benchmark 论文 | [PortraitCraft: A Benchmark for Portrait Composition Understanding and Generation](https://arxiv.org/abs/2604.03611) |
| 官方代码与数据 | [GitHub](https://github.com/yytang25/PortraitCraft)、[Hugging Face 数据集](https://huggingface.co/datasets/zijielou/PortraitCraft) |

完整作者名单：Zijie Lou、Youyun Tang、Xiaochao Qu、Haoxiang Li、Ting Liu、Luoqi Liu、Xun Zhu、Zheng Zhang、Xi Chen、Miao Li、Ji Wu、Dizhe Zhang、Xian Ge、Sujia Wang、Ruiyang Zhang、Jiaming Wang、Xianshun Wang、Lu Qi、Boao Kang、Wei Zhou、Jinghui Sun、Zhenyu Yan、Jiliang Zhao、Rui Yang、Yipo Huang、Boyuan Liu、Shanglin Li、Zifan Xie、Yichen Zhang、Anlan Wang、Wenfeng Lin、Mingyu Guo、Dong Li、Xinghao Wang、Yanting Li、Shanzhao Tong、Shuai He、Qiu Zhou、Yongqi Yang、Taoyang Mu、Dianqiao Lei、Anlong Ming、Huadong Ma。

本次核实了比赛的会议背景，未核实本报告已进入正式 Workshop Proceedings。归档文件名中的 CVPR2026 表示赛事背景，不作为正式出版状态的证明。

### 1.1 比赛官网与组织方

| 项目 | 信息 |
| --- | --- |
| 比赛官网 | [AI4VA / PortraitCraft Challenge](https://ai4va-cvpr.github.io/) |
| 理解赛道 | [CodaBench 15386](https://www.codabench.org/competitions/15386/) |
| 生成赛道 | [CodaBench 15479](https://www.codabench.org/competitions/15479/) |
| 联合组织机构 | 美图影像研究院 MT Lab、英国巴斯大学 University of Bath |
| 官网相关负责人 | Deblina Bhattacharjee（巴斯大学，Workshop 首席组织者）；Haoxiang Li（美图 / Pixocial）、Luoqi Liu（美图技术副总裁，挑战赛共同组织者） |
| 日期与规模 | 2026 年 4 月 5 日至 5 月 17 日；Workshop 6 月 3 日；两个赛道共 295 支队伍 |

官网明确注明美图共同组织并列出负责人；联合机构信息可与[赛事报道](https://www.itiger.com/news/1171572508)交叉核对。官网部分标题仍显示 Accepting Submissions，但公布的截止日期已过且报告已发布最终结果。

### 1.2 理解赛道队伍机构与独立论文检索

以下为此前对话截至 2026 年 10 月 13 日的检索结果，不意味着未检索到的论文一定不存在。

| 排名 | 队伍 | 机构 | 独立论文与公开资源 |
| --- | --- | --- | --- |
| 1 | MSIIP | 清华大学电子工程系 MSIIP 实验室，官方消息确认 | 未检索到独立参赛方法论文；见总报告 §3.1.1 |
| 2 | sky | 暂未找到明确公开证据 | 未检索到独立论文；[模型及推理代码](https://huggingface.co/xiaokuixk/PortraitCraft-Track1-sky) |
| 3 | ZTE_CHU | 暂未确认，不能凭队名推定中兴或某所高校 | 未检索到独立论文；[权重及复现代码](https://huggingface.co/kbaaaa/PortraitCraft-Track1-ZTE_CHU) |

清华[官方新闻列表](https://www.ee.tsinghua.edu.cn/dzxw/tpxw/99.htm)的 2026 年 6 月 9 日消息列出：参赛成员朱洵、张正、陈希，指导老师吴及、李淼。第四、第五名在表 1 仅列用户名，无法可靠对应机构。基础 PortraitCraft 论文是组织方 benchmark 文献，不是获奖队伍的独立方法论文。

## 二、摘要总结

人像构图涉及主体位置、身体姿态、视觉中心、留白及人物与背景的关系，仅预测整体美学分数难以验证模型是否真正理解这些因素。PortraitCraft 将研究组织为两个互补任务：理解赛道要求预测总体分数、十三项属性等级并回答视觉问题；生成赛道要求根据结构化描述生成符合内容与构图约束的人像。比赛依托约五万张真实人像及多层次标注，吸引 295 支队伍参与。

理解赛道的优秀方案主要基于四十亿参数级视觉语言模型。冠军 MSIIP 分别训练离散等级模型与连续分数模型，利用测试时增强、数值平均、等级投票及逐属性阈值校准提高表现。结果显示总体评分相关性和问答准确率较高，但细粒度等级判断更难。生成冠军 ContentU&G 从真实图与教师生成图的差异中提炼错误规则，用批评模型指导教师迭代修图，再将训练侧和测试提示侧偏好对用于姿态条件 DPO-LoRA 训练；其他方案强调领域微调、画布选择和级联细化。

生成评价结合自动评分与人工复核，突出构图遵循程度。本报告的价值是统一任务、记录评价协议与总结技术经验，而非提出完整统一的新模型。测试提示适配、自动评审偏差、资源差异及复现细节缺失，仍限制对泛化和独立模块效果的判断。

## 三、研究背景

### 3.1 已有研究进展

整体美学评价预测图像质量或排序，但难以解释具体构图原因。属性级分析增强解释性，却未必针对人物中心的布局。视觉语言模型能够结合图像与问题推理；生成模型已有写实能力，但精确的位置、朝向、动作和留白仍易执行错误。人像完整、画面自然，并不保证构图要求被正确实现。

论文列举 AVA、AADB、APDDv2 等资源，认为缺少统一的人像结构化理解与受约束生成监督。引言的美学 AVA 引用误对应动作识别 AVA；后文另有正确美学 AVA 文献，应辨别这一引用问题。

### 3.2 具体科学问题

理解侧要验证模型能否同时评分、判断细粒度属性并辨认图像证据；生成侧要验证模型能否把结构化描述转为满足空间约束的人像。两赛道共享语义但独立训练排名，不要求每个系统直接以理解模型控制生成模型。本报告汇总比赛，数据集首次提出应归于基础 benchmark 论文。

## 四、研究方法

### 4.1 数据来源和范围

| 项目 | 理解 Track 1 | 生成 Track 2 |
| --- | --- | --- |
| 训练 | 47,863 张图 | 4,500 对图像与描述 |
| 测试 | 2,000 张图 | 500 条描述 |
| 监督 | 总分、十三属性、解释、VQA | 图像、内容及构图描述 |
| 测试输入 | 图像、问题与选项 | 结构化描述 |
| 输出 | 总分、十三等级、答案 | 人像图像 |

理解共 49,863 张，生成使用子集。基础[benchmark 论文](https://arxiv.org/html/2604.03611v2)补充：来自 Unsplash，约十万候选图经自动与人工筛选，剔除严重模糊、低分辨率、曝光问题、主体不突出、非摄影和疑似 AI 图。覆盖单人、多人、半身、全身及日常场景。MLLM 辅助生成解释、VQA、描述，专家审核修订，训练集抽样复检、测试集完整审核。比例与全部操作参数在比赛报告中未展开。比赛结束后须提交代码、权重与方法供验证。

### 4.2 理解赛道：分数、等级、属性解释和 VQA

#### 4.2.1 字段与最终提交

| 信息 | 字段 | 语义 | 最终是否提交 |
| --- | --- | --- | --- |
| 总体分数 | total_score | 百分制总体构图 / 美学质量 | 是 |
| 属性分数 | criteria 内 score | 零到十分的细粒度质量 | 不要求；可内部预测 |
| 属性等级 | criteria 内 level | A/Poor、B/Medium、C/Good | 是，十三项 |
| 属性解释 | reason | 支撑判断的视觉证据 | 不要求 |
| 问答 | question、options、answer | 图像证据四选一 | 预测答案 |

**最终十三项属性只提交等级，不提交属性分数或解释；还需总体分数和 VQA 答案。** [测试样例](https://raw.githubusercontent.com/yytang25/PortraitCraft/main/qwen-vl-finetune/demo/single_images_test.json)中的 total_score=0、level/answer=x 是占位符，不是真实标签。

```json
{
  "image_path": "example.jpg",
  "criteria": {
    "Color Harmony": {"level": "C"},
    "Sharpness": {"level": "B"}
  },
  "total_score": 75,
  "question": "原问题",
  "options": {"A": "选项一", "B": "选项二", "C": "选项三", "D": "选项四"},
  "answer": "B"
}
```

此代码仅示意字段，正式提交必须补齐全部十三项。格式见[官方提交转换脚本](https://raw.githubusercontent.com/yytang25/PortraitCraft/main/qwen-vl-finetune/convert_json_test.py)。

#### 4.2.2 十三属性及解释

下列中文是阅读解释，不替代完整官方评分细则。

| 官方字段 | 中文 | 观察对象 |
| --- | --- | --- |
| Color Harmony | 色彩和谐 | 人物、衣服、背景颜色关系 |
| Visual Style Consistency | 风格一致性 | 色调、光照、环境表达的统一 |
| Sharpness | 清晰度 | 主体关键细节是否清楚 |
| Light and Shadow Modeling | 光影塑造 | 人物体积、形态和氛围 |
| Creativity and Originality | 创意与原创性 | 视角、布局及表达独特性 |
| Exposure Control | 曝光控制 | 高光、暗部、主体亮度 |
| Application of Classical Composition Principles | 经典构图原则 | 三分法、对称、引导线等 |
| Depth of Field and Layering | 景深与层次 | 前景、人物、背景的分离 |
| Visual Center Stability | 视觉中心稳定 | 重点是否明确，是否被抢夺 |
| Visual Flow Guidance | 视觉流动引导 | 元素关系能否引导观看 |
| Structural Support Stability | 结构支撑稳定 | 布局平衡和稳定感 |
| Appropriateness of Negative Space | 留白合理性 | 空余区域、拥挤与呼吸空间 |
| Subject Integrity | 主体完整性 | 裁切、遮挡和人物呈现 |

任务不仅评价几何构图，还评价曝光、清晰度、色彩和光影。[官方训练示例](https://github.com/yytang25/PortraitCraft/blob/main/README.md)的留白分数为 4.2，解释画面拥挤、主体和复杂背景缺少呼吸空间。分数表达程度，等级表达区间，reason 指出证据。

官方 baseline 的[训练转换脚本](https://raw.githubusercontent.com/yytang25/PortraitCraft/main/qwen-vl-finetune/convert_json_train.py)将分数划等级并保留 reason；这不是已确认的 MSIIP 最终训练模板。测试不评价解释文字。

#### 4.2.3 VQA 与属性等级的区别

VQA 每图一道四选一题，例如询问哪种描述最符合主体完整性的视觉证据，选项分别描述裁切、遮挡、模糊或主体突出的不同情况。属性等级回答质量好坏，VQA 回答图中具体证据是什么。**属性 A/B/C 是质量编码，问答 A/B/C/D 是选项编号，二者没有对应关系。** 题目、选项为输入，答案是待预测标签。解释、VQA 由模型辅助生成并经专家审核，不应认为所有监督都由专家从零逐字撰写。

### 4.3 理解赛道评价

#### 4.3.1 总体评分与综合分

SRCC 比较预测与标注排序一致性，PLCC 比较线性相关性。最终综合分为归一化 SRCC、PLCC、属性准确率和问答准确率的平均；完整归一化实现未公开。相关性高不代表数值误差一定小，也不保证属性分类准确。

#### 4.3.2 Criteria Acc 如何计算

论文将其定义为十三属性等级准确率。对完整有效提交，标准等权表达如下（为文字定义的数学整理，非已核实服务端源码）：

$$
\mathrm{CriteriaAcc}=\frac{1}{13N}\sum_{i=1}^{N}\sum_{j=1}^{13}\mathbf{1}[\hat{\ell}_{ij}=\ell_{ij}]
$$

N 是图像数，ℓ̂ᵢⱼ 是预测等级，ℓᵢⱼ 是真实等级，相同记 1，不同记 0。它比较最终标签，不比较 score 或 reason。缺失字段和非法等级如何处理，完整服务端脚本未核实。

若两图分别对十项和八项：

$$
\mathrm{CriteriaAcc}=\frac{10+8}{2\times13}\approx0.6923
$$

共 26 次判断、18 次正确，准确率 69.23%，不要求每图十三项全对。每图均有十三有效项时，逐图平均与全部项统计等价。真实 B 预测 C、真实 A 预测 C 都为错误，没有自动的部分分数。

MSIIP 的 0.764808 对应约 76.48% 的属性判断正确。按 2,000 图、26,000 项口径，约 19,885 项正确，与四舍五入一致；不代表 76.48% 图像十三项全对。

#### 4.3.3 QA Acc

$$
\mathrm{QAAcc}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[\hat{a}_i=a_i]
$$

âᵢ 是预测选项，aᵢ 是真实选项，匹配记 1 后平均。它独立于属性等级。MSIIP 的 0.9845 在 2,000 题上对应 1,969 题正确。

### 4.4 MSIIP：双监督、多增强、阈值校准及融合（原文 §3.1.1）

#### 4.4.1 动机与两个模型

MSIIP 发现整体相关性超过 0.9，而属性准确率较低，推测模型能排序但未精确对齐类别阈值。还发现图文、分数与理由的顺序影响输出，推测与因果注意力有关，但缺少因果验证。

两个独立 Qwen3-VL-4B：模型 A 用十三离散 A/B/C 标签，模型 B 用零到十分细粒度分数，均包含整体评分监督。分类直接学习边界，连续监督保留等级内部差异：3.0、4.2、4.9 都为 Poor，但数值目标不同。4.9 与 5.0 接近，却落入不同等级。

连续目标不等于已确认使用 MSE 回归头。论文未说明数值预测损失、最终模板、解释与 VQA 样本组织；不能补写具体回归网络或训练参数。报告称回归提供更细信号、较好排序，分类更关注准确边界，这是队伍观察。

#### 4.4.2 属性总和与整体分数：图 1

![图 1：十三项属性总和与整体分数](images/fig_01_msiip_score_relation.png)

图 1 为训练集散点和拟合线，展示属性总和与整体分数关联：

$$
y=0.86x-8.92
$$

y 为总体分数，x 为十三分数之和。它是经验拟合，可用于一致性参考和可选微调，不是官方评分定律或属性到等级映射。

$$
R^2=0.9827
$$

R² 是拟合决定系数，说明训练集解释程度高，不保证新分布成立，也不证明各属性独立因果贡献。推理总分在全部前向预测间平均，可依据上述关系小幅调整；调整公式、幅度、最终是否启用以及取整规则未说明。

#### 4.4.3 默认等级规则与逐属性校准

官方示例：低于 5 为 A/Poor；5 及以上、低于 7 为 B/Medium；7 及以上为 C/Good。所以 5.0 为 B、7.0 为 C。MSIIP 对预测分数重新校准，每个属性搜索两个边界，最大化验证等级准确率，不统一固定 5 和 7。

例如模型普遍偏低，真实 Good 经常预测 6.7，默认 7 边界会错分。校准修改预测后处理，不修改真实标签。以下公式为对方法的形式化，不是原文公式。

$$
\bar{s}_{ij}=\frac{1}{K}\sum_{k=1}^{K}\hat{s}_{ij}^{(k)}
$$

ŝᵢⱼ⁽ᵏ⁾ 是图 i、属性 j 在增强 k 的分数，K 为参与次数，s̄ᵢⱼ 为平均值。**模型 B 先平均，再阈值化**，保留数值信息并降低波动。

$$
(\tau_{j,1}^{*},\tau_{j,2}^{*})=\arg\max_{\tau_{j,1}<\tau_{j,2}}\frac{1}{N_{\mathrm{val}}}\sum_i\mathbf{1}[g_j(\bar{s}_{ij};\tau_{j,1},\tau_{j,2})=\ell_{ij}]
$$

N_val 为验证图数，gⱼ 按两阈值映射等级，ℓᵢⱼ 为真实等级。第一阈值以下为 Poor，中间为 Medium，第二阈值以上为 Good；精确等号实现未公开。验证选择后测试固定使用。十三组阈值、验证划分、搜索范围/步长、校准是否采用全部最终增强、同分处理均未说明。

先平均与先划等级投票不同：默认边界下 6.8、6.9、7.6 对应 B、B、C，投票为 B；数值均值 7.1 划为 C。若示意校准边界为 4.8 和 6.6，均值 6.8 可划 C；这些不是冠军真实阈值。

#### 4.4.4 测试时增强与离散投票

使用水平翻转并替换左右/东西方向词；多分辨率包括 448、2048、8192；开启 do_sample 并调温度。具体尺度定义、温度、重复次数和组合未说明。翻转问答必须对应问题和选项方向，但完整答案恢复映射未公开。

模型 A 的离散等级采用多数投票，可整理为：

$$
\hat{\ell}_{ij}=\arg\max_{c\in\{A,B,C\}}\sum_k\mathbf{1}[\hat{\ell}_{ij}^{(k)}=c]
$$

ℓ̂ᵢⱼ⁽ᵏ⁾ 是一次等级预测，c 是候选级别，选择出现最多者。B、B、C、B、C 得 B。它不是把 A/B/C 编码数字后求均值；平票与非法输出规则未说明。VQA 同样对选项投票，不使用属性阈值。

#### 4.4.5 模型 A 与 B 如何最终组合

```text
模型 A + 增强 → 离散等级 → 投票聚合 ──────────┐
                                            ├→ 最终十三项等级
模型 B + 增强 → 数值平均 → 属性校准 → 等级 ───┘
                         最后组合权重与冲突规则未公开
```

报告明确结合两个模型及所有增强，但没有说明模型 B 等级是否仅算一票、是否先分别聚合再加权、不同增强权重、属性专属融合或平局处理。若 A 得 B、B 得 C，无法据原文确定提交结果。不能认定各占一半权重或 B 优先。直接汇总全部前向会使运行更多的模型拥有更大隐含权重，论文未提供次数以判断。

融合降低波动、校准对齐边界、总分一致性调整是三种不同操作。多次稳定犯同一错误仍会融合错误；阈值不能修复完全错误的属性排序。没有组件消融，不能分别归因冠军收益。

### 4.5 sky：集成教师蒸馏与四次推理（原文 §3.1.2）

输入图像和问题，Qwen3.5-4B-VL 单次输出十三连续分数、百分制总分、四选一答案。先在官方训练集微调多个较大 Qwen 教师，集成生成软标签，再以 LoRA SFT 训练 4B 学生，作用于全部线性投影层，合并权重后 vLLM 服务。连续分数可平均，VQA 如何形成软标签未充分说明。

**图 2：两种分辨率、原图和翻转的推理路径。**

![图 2：sky 理解推理](images/fig_02_sky_understanding_tta.png)

标准 max_pixels=1,003,520，高分辨率 2,007,040，各原图与翻转，共四次前向。图中的每路径先平均，再跨路径平均。属性连续分数平均后固定阈值划等级，总分平均取整；VQA 取标准原图，避免空间方向变化。公开[模型卡](https://huggingface.co/xiaokuixk/PortraitCraft-Track1-sky)说明阈值为 5 和 7。使用 H20。教师型号/数量、LoRA rank、训练损失细节与超参数未说明。

### 4.6 ZTE_CHU：共享底座、多 LoRA 与 GRPO（原文 §3.1.3）

**图 3：不同目标的适配器与结果聚合。**

![图 3：ZTE_CHU 方法](images/fig_03_zte_chu_workflow.png)

共享 Qwen3.5-VL-4B：LoRA 1 属性预测辅助总分，LoRA 2 Q-Align 式有序质量 token 概率加权评分，LoRA 3 VQA。等级数量、代表分和概率取得方式未说明。目标是利用不同输出形式互补，最终不换更大底座。

**表 3：参数量。**

![表 3：适配器参数](images/table_03_zte_lora_parameters.png)

底座 4,659,865,088 参数，每个适配器 6,291,456，三者共 4,678,739,456，约 4.68B。存储增加小不代表多路径推理成本小。

数据以官方训练为主，短边 640 保持比例；外部模型离线补充 QA，最终不调用该模型。先 SFT 学格式与能力，再 GRPO，奖励包括格式一致、总体分数、等级、QA；较好 checkpoint 继续训练。奖励公式/权重、组大小、训练步数与优化器未说明。

推理尺度 0.95/1.0/1.05，变换提示模板、选项顺序，按一致性选择 QA，适配器与多配置融合总分和等级，最后规范 JSON。融合权重与一致性细则未说明。

**表 4：模块作用与定性观察。**

![表 4：ZTE_CHU 方法变体](images/table_04_zte_method_variants.png)

SFT 改进格式，Q-Align 减少数值漂移，GRPO 改进输出一致性，多 LoRA 减少单策略偏差，TTA 减少尺度波动。没有定量贡献或置信区间，不能当作完整消融。

### 4.7 生成评价协议

Gemini-3.1-pro 分别给出百分制内容与构图分：

$$
\mathrm{AutoScore}=0.3\,\mathrm{ContentScore}+0.7\,\mathrm{CompositionScore}
$$

ContentScore 评价合理性、完整性、伪影；CompositionScore 评价位置、布局和视觉中心等遵循，AutoScore 用于初榜，构图权重较高。

前五提交由三位专业体验设计师逐图评分、平均：

$$
\mathrm{FinalScore}=0.4\,\mathrm{AutoScore}+0.6\,\mathrm{HumanScore}
$$

HumanScore 为人工均分，FinalScore 决定最终排名。表 2 实际只列前四人工分，第五缺失原因未说明。评审提示、稳定性与一致性未完整公开。

### 4.8 ContentU&G：生成冠军（原文 §3.2.1）

#### 4.8.1 总体结构与角色

**图 4：错误提炼、修图与姿态偏好蒸馏。**

![图 4：冠军三阶段](images/fig_04_contentug_pipeline.png)

闭源教师 G 负责初图和编辑；VLM 批评错误，图中 LLM Summarization 汇总规则；姿态估计器提取优选图关键点；Z-Image-Turbo 学生冻结底座与 ControlNet，仅训练 DPO-LoRA。具体教师、批评和姿态模型名称未说明，不能把官方 Gemini 评审当作这些模块。

#### 4.8.2 易错模式提炼 Prone-to-Error Extraction

输入真实训练图和内容/构图描述，抽取子集，由教师生成同条件对照：

$$
\tilde{x}_i=G(c_i)
$$

G 为教师，cᵢ 为提示，x̃ᵢ 为生成图，与真实 xᵢ* 比较；真实作为 chosen、生成作为 rejected。这是作者数据假设，逐对是否另验证真实一定更优未说明。

$$
c_i=(c_i^{\mathrm{comp}},c_i^{\mathrm{cont}})
$$

cᵢᶜᵒᵐᵖ 表示空间构图，cᵢᶜᵒⁿᵗ 表示内容，共同约束人物与环境；两部分用于后续生成与批评。

VLM 列可见差异和修图指令，再跨样本归纳常见失败，形成规则：

$$
\mathrm{VLM}(x,p_m,c)\rightarrow\{r_{\mathrm{det}},r_{\mathrm{ins}}\}
$$

x 为当前图，pₘ 为第 m 条文字规则，c 为条件；r_det 表示错误存在，r_ins 给编辑指令。pₘ 不是后面的姿态。规则 P 被复用于测试伪图；规则数、文本、抽样量和汇总算法未说明。

错误包括姿态、左右/视线、宏观布局与三分法。图 4 另标 Entity Presence Critic，正文未单独解释。

**图 5：姿态批评与修正。**

![图 5：姿态纠正](images/fig_05_pose_correction.png)

前后人像与骨架逐对展示手臂、手部位置调整，批评给出局部操作，例如降低手的位置；机器人为批评模块示意。说明动作可以针对性纠正，不代表独立收益已量化。

**图 6：方向与视线纠正。**

![图 6：朝向纠正](images/fig_06_orientation_correction.png)

服饰、人物和背景保持，脸及视线改变，针对人物自身左右与观看者左右混淆。提示红色片段说明期望方向，左右对照分别为错误/正确；它证明内容正确不代表空间方向正确。

**图 7：宏观布局与三分法。**

![图 7：布局纠正](images/fig_07_layout_correction.png)

四组案例叠加网格和骨架，展示主体大小、画面位置、留白变化。它们是精选定性案例，没有模块级量化消融。

#### 4.8.3 伪图合成 Pseudo-Image Synthesis

输入已知测试提示和规则。教师初稿：

$$
\tilde{x}_j^{(0)}=G(c_j)
$$

cⱼ 为测试描述，x̃ⱼ⁽⁰⁾ 为初稿；不使用测试真实图对照。批评检查所有规则，合并指令，再由同一 G 编辑：

$$
\tilde{x}_j^{(k)}=G(\tilde{x}_j^{(k-1)},u^{(k)})
$$

u⁽ᵏ⁾ 为本轮合并意见，x̃ⱼ⁽ᵏ⁻¹⁾ 为旧图，x̃ⱼ⁽ᵏ⁾ 为新图。不是独立编辑器，也不只是每轮从文本重生成。正文称无剩余错误时停止，最终 x̂ⱼ 为 chosen，初稿为 rejected。

图 4 标最多 N 次，N 数值、未消错处理、冲突合并、编辑破坏其他属性后的回退均未说明。批评认可不等于人工专家偏好或理论收敛；更接近真实分布是作者动机，未用分布距离验证。

**使用测试提示构造数据继续训练属于已知提示适配；未声称使用测试真实图，不能据此认定违规，但不同于完全未见提示泛化。**

#### 4.8.4 姿态条件偏好蒸馏 Pose-Conditioned Preference Distillation

从优选图提取二维姿态：训练侧用真实图，测试提示侧用修正图。两图共享同一条件。

$$
(c_i,x_i^{\mathrm{chosen}}=x_i^*,x_i^{\mathrm{rejected}}=\tilde{x}_i,p_i^*)
$$

cᵢ 为描述，xᵢ* 为真实优选，x̃ᵢ 为非优选，pᵢ* 为真实图姿态。四元组输入偏好训练，共享姿态减少输入差异混淆。

$$
(c_j,x_j^{\mathrm{chosen}}=\hat{x}_j,x_j^{\mathrm{rejected}}=\tilde{x}_j^{(0)},\hat{p}_j)
$$

cⱼ 为测试提示，x̂ⱼ 为修正图，初稿为非优选，p̂ⱼ 为修正图姿态，提供提示适配与结构监督。两类数据数量、混合比例及采样未说明。

共享条件不等于偏好与姿态完全独立：非优选可能正因未遵循该姿态而受惩罚。姿态能表达身体位置连接，不能代替色彩、背景、光照等全部构图。

架构是冻结 Z-Image-Turbo + 可训练 DPO-LoRA + 冻结 Z-Image-Turbo-Fun-Controlnet-Union-2.1，仅 Pose；Union 的 Canny、Depth、MLSD、HED、Scribble、Grayscale 不启用。

原文 DPO：

$$
\mathcal{L}_{\mathrm{DPO}}=-\log\sigma\left(\beta\log\frac{\pi_\theta(x_i^*\mid c_i,p_i^*)}{\pi_{\mathrm{ref}}(x_i^*\mid c_i,p_i^*)}-\beta\log\frac{\pi_\theta(\tilde{x}_i\mid c_i,p_i^*)}{\pi_{\mathrm{ref}}(\tilde{x}_i\mid c_i,p_i^*)}\right)
$$

πθ 为 LoRA 学生，π_ref 为冻结参考，xᵢ* 与 x̃ᵢ 为优/非优图，cᵢ 和 pᵢ* 为共享条件；σ 为 sigmoid，β 控制相对参考的优化尺度。比较两图相对参考的概率提升，鼓励学生偏向 chosen；测试侧同理替换两图。区别于只对好图 SFT，它包含显式相对偏好。

扩散/流图像概率比如何近似、时间步/噪声采样、是否共享噪声、β 和其他损失未说明，不能擅定某种 Diffusion-DPO/Flow-DPO 实现。

#### 4.8.5 Implementation Details 与推理

八张 A100 训练 19,200 步。DPO 部分破坏 Turbo 少步蒸馏特性，最终 40 步。尝试 DistillPatch 性能下降，未用。体现构图偏好质量与少步效率取舍，速度曲线未提供。

LoRA rank、层、学习率、batch、CFG、分辨率、种子未说明。测试侧能从修正图提取姿态，但最终是否直接复用、是否继续教师修图、完全未见提示如何取得姿态没有单独算法；复用修正姿态是合理理解，不能当成明确实现。

### 4.9 elephant：微调、画布预测、级联细化（原文 §3.2.2）

Z-Image 6B 的 S3-DiT 将文本、视觉语义和 VAE token 放统一序列，每层交互。LoRA 冻结底座，在注意力加低秩矩阵，避免全量成本和遗忘；rank 32、AdamW、学习率 0.0001、batch 8、8,000 迭代。损失/时间采样/训练分辨率未说明。

官方 4,500 对加 Unsplash 10,000 对。补充流程：人物检测→Improved Aesthetic Predictor（CLIP/AVA）分数超过 5.5→随机一万→论文所称 Qwen3.6-27B 生成结构化描述，共约 14,500。

Qwen3-0.6B 从描述预测横/纵，标签来自训练图比例，映射宽高 1216×832、832×1216。它为全身和多人环境分配空间；分类损失/参数/方图处理未说明。

**图 8：先画布，再生成，再细化。**

![图 8：elephant 推理](images/fig_08_elephant_pipeline.png)

描述→方向分类→LoRA Z-Image 50 步、CFG 4.0→Turbo 以 SDEdit 图生图去噪 0.3。小扰动保布局、改善皮肤/光照/细节。正文介绍 Turbo 八次评估能力，但未单独确认细化实际步数。原文 Experiments 的累加消融在第五节表 5 分析。

### 4.10 sky：全参数微调与画布策略（原文 §3.2.3）

Qwen-Image-2512 用官方 4,500 + 私人构图数据，关注人物位置、环境、光照和平衡。比较 LoRA/全量，最终全量表现更好；量化对照、私人规模和训练超参未说明。

策略读提示与学习状态，最长边 1584，短边从候选比例选。训练集进化搜索调整关键词权重、阈值和比例；不确信则方形 1584；未见提示回退确定性文本规则。报告称策略状态与代码发布，但具体候选、目标和地址未完整列出。

**图 9：四个画布案例与子图。**

![图 9：sky 自适应画布](images/fig_09_sky_canvas_examples.png)

左至右依次为方形居中人像、纵向全身、横向环境人像、宽幅环境布局。四子图全部保留。方形突出主体，纵向容纳身体，横/宽幅容纳引导线、道路、海岸和留白。定性支持，未量化独立策略收益。

**表 6：最终推理配置。**

![表 6：sky 推理配置](images/table_06_sky_inference.png)

50 步、CFG 4.0、种子 346346、最长边 1584、checkpoint portraitcraft-track2.safetensors。先选尺寸再生成，保持任务文件名并打平 zip。总结为领域模型与提示画布共同实现空间意图。

### 4.11 PCU-vRobotit@BUPT：增强、DoRA 与本地评审（原文 §3.2.4）

**图 10：数据准备、训练、评审与生成。**

![图 10：BUPT 生成方案](images/fig_10_bupt_pipeline.png)

Data Augmentation/Prompt Enhancement：取理解训练子集，以 Qwen3-VL-8B-Thinking 固定提示生成内容和构图描述，并重排片段增强位置方向关注；数量和模板未说明。

Training：Qwen-Image-2512、LoRA rank 128、关闭 caption dropout、采用 DoRA。原文将 DoRA 展开为 Decomposed Ranking Adaptation，术语有表述问题，具体实现未展开；学习率/步数/batch/损失和定量配置对照未说明。

Image-Text Similarity：同 VLM 给生成图内容和构图分，指导训练和选择图集，减少官方有限提交依赖；与官方 Gemini 一致性未验证。

Inference：加载适配器和配套脚本生成提交，采样器/步数/CFG/候选数与筛选预算未说明。

### 4.12 核心 pipeline 对照

理解：原始分数/解释/问答→组织 SFT 目标→VLM 训练→增强推理→数值平均或投票→阈值/字段规范→总分、等级、答案。

冠军生成：真实图与教师图比较→错误规则→测试初图反复编辑→两类优/非优对→优选图姿态→共享条件 DPO-LoRA→学生生成。校准/规则构造发生于预处理或验证阶段，最终评价只读取提交结果，不能将内部分数或批评意见当成额外评分项。

## 五、图表分析

第四节已嵌入分析全部方法图 1—10，以及表 3、4、6，本节只分析剩余结果表 1、2、5。

### 5.1 表 1：理解最终结果

![表 1：理解排行榜全部二十行](images/table_01_understanding_results.png)

| 队伍 | SRCC | PLCC | 属性 Acc | QA Acc | 总分 |
| --- | --- | --- | --- | --- | --- |
| MSIIP | 0.923211 | 0.921970 | 0.764808 | 0.984500 | 0.898622 |
| sky | 0.930660 | 0.931163 | 0.732885 | 0.979500 | 0.893552 |
| ZTE_CHU | 0.923499 | 0.921940 | 0.752538 | 0.969000 | 0.891744 |

sky 相关性最高，MSIIP 属性和问答更好、综合第一。属性分类明显更难。前三差距小，无重复与区间不能判统计稳定。表注明前三去重，后面可能同队多账号，不等于二十独立方法。

### 5.2 表 2：生成最终结果

![表 2：生成排行榜全部二十行](images/table_02_generation_results.png)

| 队伍 | 内容 | 构图 | 自动 | 人工 | 最终 |
| --- | --- | --- | --- | --- | --- |
| ContentU&G | 87.8918 | 87.1383 | 87.3643 | 78 | 81.74572 |
| elephant | 85.9820 | 84.0000 | 84.5946 | 68 | 74.63784 |
| sky | 87.1260 | 82.9740 | 84.2196 | 60 | 69.68784 |
| PCU-vRobotit@BUPT | 86.6940 | 83.5620 | 84.5016 | 58 | 68.60064 |

冠军自动与人工均领先；sky 自动低于 BUPT，人工使最终反超。自动普遍高于人工，尺度未校准。冠军方法中的 87.36 是自动分，排名分 81.74572。前四队名已去重，其余仍可能重复。第五人工分缺失，不能补值。冠军缺组件定量消融，不能归因每阶段贡献。

### 5.3 表 5：elephant 累加消融

![表 5：生成消融](images/table_05_elephant_ablation.png)

| 配置 | 内容 | 构图 | 自动总分 |
| --- | --- | --- | --- |
| Z-Image 未微调 | 79.5 | 67.3 | 70.9 |
| + LoRA SFT | 85.9 | 82.5 | 83.5 |
| + 级联细化 | 86.0 | 82.6 | 83.6 |
| + 画布预测 | 86.0 | 84.0 | 84.6 |

微调收益最大，总分增加 12.6；细化只有 0.1；画布主要改善构图 1.4，内容不变。顺序累加不能代替独立因子实验；无人工分，不能认定人工收益相同。

## 六、主要发现

1. 总分排序与属性边界能力存在差距。高相关性不代表每项等级正确。
2. 分类/数值监督互补；验证阈值可修正数值到等级的偏差，完整融合收益尚无独立证据。
3. 画布是构图条件的一部分，elephant 有明确消融支持。
4. 针对姿态、朝向、布局的批评可形成修图反馈与偏好训练数据，完整冠军系统有效，独立机制待验证。
5. 自动与人工评价不完全一致，须分别报告。
6. 比赛内表现不等于统一资源下外部 SOTA 或完全未见提示泛化；作者的领域推进结论应限制在报告证据范围内。

## 七、核心贡献

任务/评测：整体分数、十三属性、VQA 与条件生成形成互补协议。数据价值：多层次真实人像监督，但首次数据贡献归基础论文。技术经验：双目标校准、蒸馏、多适配器、GRPO、画布、姿态 DPO。工程：轻量适配、复现提交和本地评审流程。没有新的统一理论或保证。

## 八、研究局限

### 8.1 信息缺口与复现

MSIIP 缺阈值、融合权重、冲突规则、训练模板；ContentU&G 缺教师/批评型号、偏好规模、DPO 实际近似、最终姿态获取；其他队伍训练/数据细节不齐。不能把辅助公式与合理猜测写成冠军源码。

### 8.2 数据与泛化

额外公开数据、私人数据、闭源教师和预算不统一。冠军接触测试提示训练，结果包含适配效果。人群、风格、复杂多人覆盖与跨分布评估不充分。

### 8.3 评审与训练偏好依赖

自动评审依赖单 VLM，人工限榜首；一致性/稳定性/评分提示未完整公开。批评模型错误、姿态提取错误和编辑漂移可传播；真实图一定优于教师图、修正一定优于初稿是需要检查的数据假设。

### 8.4 实验与工程

多数方案缺模块消融、置信区间、重复种子。多模型/增强、多轮闭源修图及四十至五十步推理成本高，延迟/显存/费用未统一报告。LoRA-DPO 损伤 Turbo 蒸馏说明质量与效率存在取舍。

### 8.5 改进方向（分析建议）

分开未见提示与允许测试提示适配赛道；统一数据、算力、候选图和推理预算；扩大盲评并报告一致性与区间；独立消融错误规则、修图、姿态、DPO；增加方向、姿态、位置、留白可检验指标；补跨人群、风格、多人实验与闭源成本审计。

## 九、论文总结

PortraitCraft 从单一美学分数推进到结构化理解与受约束生成。MSIIP 展示离散/连续监督、增强、阈值校准的价值，最终十三属性只需等级，但两模型冲突怎样融合仍未公开。ContentU&G 将错误诊断、修图偏好与姿态控制结合，训练开放学生，获得生成冠军；测试提示适配与未见泛化需要区分。

对智能构图实践，优先关注领域数据、等级校准、画布与显式结构条件；复现应先补齐关键训练和推理缺口。来源以本报告为主，官方代码/基础论文仅补任务定义，不混作参赛实现。

### 归档与来源

- 论文类型：智能构图。
- 论文文件夹：`C:\Users\longmao\Desktop\PaperRead\智能构图\The 1st PortraitCraft Challenge- A CVPR 2026 Workshop Competition on Portrait Composition Understanding and Generation_CVPR2026`。
- 本地 PDF：[原始论文](The%201st%20PortraitCraft%20Challenge-%20A%20CVPR%202026%20Workshop%20Competition%20on%20Portrait%20Composition%20Understanding%20and%20Generation_CVPR2026.pdf)，15 页，12,394,030 字节；本地保留，README 不链接被忽略的 PDF。
- 图像：`images/`，从原始 PDF 独立裁剪，包含图 1—10（图 9 全四子图）和表 1—6，保留图注。
- 除原文外，任务字段以官方 README、convert_json_train.py、convert_json_test.py 和测试示例交叉核对；机构检索结果保留原检索日期。
