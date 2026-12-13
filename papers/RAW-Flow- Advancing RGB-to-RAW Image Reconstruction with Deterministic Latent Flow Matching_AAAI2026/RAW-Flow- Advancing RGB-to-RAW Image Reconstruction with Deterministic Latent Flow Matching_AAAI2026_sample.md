# 核心创新点是什么

RAW-Flow 将 RGB→RAW 逆 ISP 建模为 RGB 潜变量到 RAW 潜变量的确定性 Flow Matching，以配对潜变量差监督速度场，再用 20 步 Euler 积分重建 RAW。双域自编码器通过浅层特征对齐及 RGB 到 RAW 解码器的特征注入改善表征，跨尺度 RGB 上下文进一步引导速度估计。

# 主要实验结论或研究结论是什么

在 FiveK-Nikon、FiveK-Canon、PASCALRAW 上，RAW 域 PSNR 分别为 30.79、32.55、37.62 dB，均为论文比较方法中的最高值；Nikon 相比最强基线提高 2.75 dB。SSIM 并非全部最优：Canon 上低于 RAW-Diff，PASCALRAW 的 RAW SSIM 低于 ReRAW-S。消融支持完整双域对齐、确定性起点和跨尺度引导的组合，但不能据此证明逆 ISP 唯一可逆、跨相机泛化或端到端运行速度优势。
