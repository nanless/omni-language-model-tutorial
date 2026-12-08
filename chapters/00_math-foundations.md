# 第 0 章 全书数学、信号与深度学习预备

🌐 **简体中文** ｜ [English](../chapters_en/00_math-foundations.md)

阅读语音、通用音频与全模态语言模型教材时，读者常常不是被系统架构本身难住，而是被横跨多个学科的数学记号打断节奏。传统声学信号处理讲采样定理、分贝与短时傅里叶变换，深度学习讲步长卷积、缩放点积注意力与旋转位置编码，神经音频编解码器讲残差向量量化与直通估计，流式生成与对齐又涉及连接主义时序分类和最优传输流匹配。

本章把全书核心主线所需的全部数学与深度学习前置知识，按**从头到尾严格线性推进、零前向依赖**的顺序拆成四道闯关模块：**关卡 1A → 关卡 1B → 关卡 2a → 关卡 2b**。在引入复相量之前不使用任何复指数，在引入注意力与位置编码之前不提前调用多流建模，在介绍量化之后才展开多码本自回归。全书假定的起点仅为大学微积分、基础实线性代数、初等概率与基础 Python/NumPy。

所有面向强化学习对齐、离散扩散马尔可夫链、对比学习与弗雷歇音频距离、空间声学以及二阶海森量化的高阶推导，均归入**关卡 3**并独立收录在附录 C（`21_appendix-advanced-math.md`）。初学首遍阅读第 0～10a 章时完全可以跳过关卡 3，待进入第 11～18 章或高阶选读小节时再按需查阅；全书全局符号规范与跨仓张量轴序对照汇总于附录 A（`19_appendix-symbols-math.md`）。

> **适用范围与复现提示**：本章正文提供 5 组可纸笔复算的**锚点手算**（`锚点手算 0-1` ～ `0-5`）、10 张定量与机理配图以及 4 段固定增益合成试听 WAV。本章所有数值算例与 16 道零 GPU 练习（`E00-01` ～ `E00-16`）均由纯 NumPy 数学核 [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) 与练习入口 [`chapter00_exercises.py`](../codes/chapters/ch00/chapter00_exercises.py) 确定性复现；试听音频由 [`generate_ch00_audio.py`](../codes/chapters/ch00/examples/generate_ch00_audio.py) 生成并支持只读 `--check` 核验。

### 本章四关卡进度总览

| 关卡与定位 | 章节范围 | 掌握的核心数学与深度学习工具 | 通关后直接解锁 |
|---|---|---|---|
| **关卡 1A**（零门槛基石） | [§0.1](#sec-0-1) | 采样定理与混叠、PCM 量化信噪比、码率算术、分贝、点积余弦、稳定 Softmax、交叉熵、KL 与困惑度 | 第 1 章、第 10 章工程预算、第 13 章指标基础 |
| **关卡 1B**（时频与序列） | [§0.2](#sec-0-2) | 复相量与 DFT/STFT、Hann COLA、HTK/Slaney 梅尔谱、1D 步长因果卷积感受野、注意力/GQA/KV 显存、RoPE 与 TMRoPE | 第 2 章、第 3 章声学前端、第 12 章显存建模 |
| **关卡 2a**（离散化与量化） | [§0.3](#sec-0-3) | VQ-VAE、直通估计器（STE）、EMA 与死码重启、残差向量量化（RVQ）、FSQ 与 LFQ | 第 3 章神经音频编解码与 Tokenizer |
| **关卡 2b**（对齐与生成） | [§0.4](#sec-0-4)–[§0.5](#sec-0-5) | CTC 空白折叠与前向-后向动态规划、多流自回归与延迟模式、OT-CFM 流匹配、Euler/中点积分与 CFG | 第 4～10、10a 章全书核心主干 |
| **关卡 3**（按需进阶） | 附录 C（`21_appendix-advanced-math.md`） | 音频 RL、离散扩散、InfoNCE/FAD、FOA 空间声学、排队尾延迟、量化海森分析 | 第 11～18 章高阶推导（首遍可跳过） |

### DSP 与纯文本大模型双背景自检跳读表

不同技术背景的读者不必把已经滚瓜烂熟的小节逐行重读。先对照下表做一次快速自检，确认能口头答出自检问题后即可跳到未掌握的小节；零基础读者建议按顺序通读全部小节。

| 读者背景 | 可快速扫读的小节 | 重点精读的小节 | 跳过前的三秒自检标准 |
|---|---|---|---|
| **零基础初学者** | 无（建议顺序通读） | §0.1 ～ §0.6 全部内容 | 动手运行 `E00-01` ～ `E00-16` 并核对 5 组锚点手算 |
| **传统语音与 DSP 工程师** | §0.1.1、§0.1.2、§0.2.1 | §0.1.3–§0.1.4、§0.2.3–§0.2.5、§0.3–§0.5 | 能写出 HTK 与 Slaney 梅尔差异，以及分贝均值陷阱 |
| **纯文本 LLM 工程师** | §0.1.3–§0.1.4、§0.2.4 | §0.1.1–§0.1.2、§0.2.1–§0.2.3、§0.2.5、§0.3–§0.5 | 能直接手算 GQA 的 KV 缓存字节数与 RoPE 相对位移不变性 |
| **架构与产品决策者** | §0.2 全部、§0.3–§0.5 推导 | §0.1 全节、§0.2.4 显存表、§0.4.2 延迟模式表 | 能区分 $100\ \mathrm{Hz}$ 梅尔与 $12.5\ \mathrm{Hz}$ token 的码率及显存差距 |

---

<a name="sec-0-1"></a>

## 0.1 关卡 1A：采样定理、量化信噪比、分贝与信息论概率

这一关是全书的最低数学起点，全程只使用实数代数、微积分和离散概率，不引入任何复数或神经网络反向传播概念。通过本节后，读者即可无障碍阅读[导读](00_overview.md)、[入门前哨](00a_quickstart.md)与第 1 章的全部内容。先看图 88，建立本章四关卡与全书章节之间的依赖地图。

![图88 四关卡数学进阶路线与全书章节依赖地图](../figures/fig88_concept_gate_roadmap.png)

读图 88 时，沿从左到右的依赖箭头把握三点：

- **单向无环拓扑**：每一级关卡仅依赖它左侧的数学原语，绝不存在前向循环引用；关卡 1A 只要求实数运算，关卡 1B 才引入复相量与矩阵注意力。
- **核心主线收敛点**：通过关卡 2a 与 2b 之后，第 3～10 章涉及的神经编解码、全模态主干、语音识别、流匹配合成与全双工系统在数学上已经完全打通。
- **高阶工具按需剥离**：位于最右侧的关卡 3（附录 C）以虚线框与虚线接口挂接至第 11～18 章，初学者首遍学习时无需提前背诵强化学习或离散扩散公式。

<a name="sec-0-1-1"></a>

### 0.1.1 采样定理与奈奎斯特混叠折叠

麦克风捕捉到的声压随连续时间 $t_{\mathrm{c}}$ 连续起伏，记为连续实信号 $x_{\mathrm{c}}(t_{\mathrm{c}})$。数字计算机无法存储无限稠密的实数时刻，只能按固定时间间隔 $T_s = 1 / f_s$ 等间距读取样本值，得到离散序列 $x[n] = x_{\mathrm{c}}(n / f_s)$，其中整数 $n$ 为采样点索引，$f_s$ 为**采样率**，单位为赫兹（$\mathrm{Hz}$）。

直观来看，要想不失真地描出一条正弦波的波峰和波谷，每个完整周期内至少需要采集多于两个点。如果采样间隔太大，高频正弦波在采样时刻上的取值会与另一条频率低得多的正弦波完全重合，这种无法从采样值中区分真实高频与假低频的现象称为**频谱混叠**。

先看一个极小的手算玩具例。取采样率 $f_s = 4\ \mathrm{Hz}$，分别采样一条 $1\ \mathrm{Hz}$ 余弦波 $\cos(2\pi \cdot 1 \cdot n/4)$ 与一条 $3\ \mathrm{Hz}$ 余弦波 $\cos(2\pi \cdot 3 \cdot n/4)$。

逐点代入 $n = 0, 1, 2, 3$：前者依次取值 $1, 0, -1, 0$；后者对应相位为 $0, \frac{3\pi}{2}, 3\pi, \frac{9\pi}{2}$，余弦值同样为 $1, 0, -1, 0$。两者在离散序列上逐点相等，事后任何算法都无法把 $3\ \mathrm{Hz}$ 还原出来。

下面给出实数域内的零跳步证明。设连续信号为频率 $f > 0$ 的实余弦波 $x_{\mathrm{c}}(t_{\mathrm{c}}) = \cos(2\pi f t_{\mathrm{c}})$，记任意整数 $k \in \mathbb{Z}$。考虑两个频率满足 $f' = k f_s \pm f$ 的余弦波，在采样点 $t_{\mathrm{c}} = n / f_s$ 处展开相位：

$$\begin{aligned}
x'[n] &= \cos\!\left(2\pi (k f_s \pm f)\frac{n}{f_s}\right) \\
&= \cos\!\left(2\pi k n \pm \frac{2\pi f n}{f_s}\right) \\
&= \cos\!\left(\pm \frac{2\pi f n}{f_s}\right) \\
&= \cos\!\left(\frac{2\pi f n}{f_s}\right) = x[n].
\end{aligned}$$

第二行到第三行利用了余弦函数周期为 $2\pi$ 且 $kn$ 为整数，第三行到第四行利用了余弦函数的偶对称性 $\cos(-\phi) = \cos(\phi)$。由此可知，凡是与 $f$ 相差 $f_s$ 整数倍或关于 $k f_s / 2$ 对称的频率，在采样后都会折叠到主频率区间 $[0, f_s / 2]$ 内。我们把 $f_{\mathrm{Nyq}} = f_s / 2$ 称为**奈奎斯特频率**，混叠后的视在频率可写成闭式公式：

$$\begin{aligned}
f_{\max} &< \frac{f_s}{2} \quad \text{(Nyquist sampling condition)},\\
f_{\mathrm{alias}}(f, f_s) &= \bigl\lvert f - k f_s \bigr\rvert,\qquad k = \operatorname{round}\!\left(\frac{f}{f_s}\right) \in \mathbb{Z}.
\end{aligned}\tag{0-1}$$

对式(0-1)做两个边界退化检查：当 $0 \le f \le f_s / 2$ 时，$k = 0$，于是 $f_{\mathrm{alias}} = f$，零混叠；当 $f = f_s$ 时，$k = 1$，于是 $f_{\mathrm{alias}} = 0\ \mathrm{Hz}$，整条高频正弦波退化成了恒定直流。再代入两个工程常见数值：

- **语音 $16\ \mathrm{kHz}$ 场景**：奈奎斯特频率为 $8\ \mathrm{kHz}$。若输入中混入 $f = 10\ \mathrm{kHz}$ 的高频啸叫且未做抗混叠低通滤波，则 $k = \operatorname{round}(10/16) = 1$，它会在语谱图上折叠为 $f_{\mathrm{alias}} = \lvert 10 - 16 \rvert = 6\ \mathrm{kHz}$ 的虚假尖峰。
- **粗糙 $4\times$ 抽样场景**：对 $16\ \mathrm{kHz}$ 音频直接每 $4$ 点取 $1$ 点降采样到 $f_s' = 4\ \mathrm{kHz}$，新奈奎斯特频率为 $2\ \mathrm{kHz}$。原信号中 $2800\ \mathrm{Hz}$ 与 $3600\ \mathrm{Hz}$ 成分分别以 $k = 1$ 折叠为 $\lvert 2800 - 4000 \rvert = 1200\ \mathrm{Hz}$ 与 $\lvert 3600 - 4000 \rvert = 400\ \mathrm{Hz}$。

![图1 奈奎斯特采样混叠折叠与 PCM 位深量化信噪比对比](../figures/fig01_ch00_sampling_aliasing.png)

读图 1 时，建议将左右子图与下方音频一同对照：

- **左图（采样与混叠折叠）**：展示高于奈奎斯特频率的连续波形如何穿过完全相同的离散采样点，在时域表现为低频包络假象，在频域表现为沿 $f_s / 2$ 镜像折返。
- **右图（PCM 位深与信噪比标度）**：展示均匀量化阶梯误差与理论信噪比随位深 $B_{\mathrm{bit}}$ 的线性爬升关系，对应下一小节推导的每比特约 $6.02\ \mathrm{dB}$ 规律。

为了亲耳听见式(0-1)的折叠效应，请先**调低设备音量**，再依次试听本节配套的两段固定共享增益（`0.50`，峰值 $-6.02\ \mathrm{dBFS}$）合成音频：

- **洁净上升扫频（$16\ \mathrm{kHz}$）**：[`ch00_alias_clean_16k.wav`](../codes/chapters/ch00/audio/ch00_alias_clean_16k.wav)。音频长 $2.0\ \mathrm{s}$，频率从 $400\ \mathrm{Hz}$ 线性扫升至 $3600\ \mathrm{Hz}$，全程低于 $8\ \mathrm{kHz}$ 奈奎斯特上限，听感为连续攀升的音调。
- **无滤波 $4\times$ 抽样混叠（$4\ \mathrm{kHz}$）**：[`ch00_alias_folded_4k.wav`](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav)。直接取前者的每第 $4$ 个采样点，前半段 $0\text{–}1.0\ \mathrm{s}$ 从 $400\ \mathrm{Hz}$ 升至 $2000\ \mathrm{Hz}$；在 $t_{\mathrm{c}} = 1.0\ \mathrm{s}$ 撞上奈奎斯特墙后，后半段音调明显**折返下降**，从 $2000\ \mathrm{Hz}$ 一路跌回 $400\ \mathrm{Hz}$。

**失效边界**：在音频重采样或神经编解码器预处理中，只要直接丢弃采样点而未预先施加截止频率低于目标 $f_s'/2$ 的抗混叠低通滤波器，折叠进通带的混叠分量就会与真实语音永久混叠，后续任何去噪网络都无法将其完全剥离。

<a name="sec-0-1-2"></a>

### 0.1.2 均匀 PCM 量化信噪比、码率算术与分贝标度

采样只完成了**时间离散化**，每个采样点的振幅仍是连续实数。脉冲编码调制（PCM）进一步把连续振幅四舍五入到有限个离散台阶上，完成**幅度离散化**。若有效幅度范围为 $[-A_{\max}, +A_{\max}]$，用 $B_{\mathrm{bit}}$ 比特（全局符号 `N7`，与 batch size $B$ 区分）无偏均匀表示 $2^{B_{\mathrm{bit}}}$ 个台阶，则相邻台阶间距为量化步长 $\Delta_{\mathrm{pcm}} = 2 A_{\max} / 2^{B_{\mathrm{bit}}} = A_{\max} \cdot 2^{1-B_{\mathrm{bit}}}$。

当信号不发生削波截幅时，任意样本的量化误差 $e = \hat{x} - x$ 落在区间 $[-\Delta_{\mathrm{pcm}} / 2, +\Delta_{\mathrm{pcm}} / 2]$ 内。在 $B_{\mathrm{bit}}$ 足够大且信号起伏跨越多个台阶的**高分辨率假设**下，误差 $e$ 可近似建模为在 $[-\Delta_{\mathrm{pcm}} / 2, +\Delta_{\mathrm{pcm}} / 2]$ 上均匀分布的零均值随机变量，概率密度为 $p(e) = 1 / \Delta_{\mathrm{pcm}}$。逐行积分求出量化噪声功率 $\sigma_e^2$：

$$\begin{aligned}
\sigma_e^2 &= \mathbb{E}[e^2] = \int_{-\Delta_{\mathrm{pcm}} / 2}^{+\Delta_{\mathrm{pcm}} / 2} e^2 \cdot \frac{1}{\Delta_{\mathrm{pcm}}}\,\mathrm{d}e \\
&= \frac{1}{\Delta_{\mathrm{pcm}}}\left[\frac{e^3}{3}\right]_{-\Delta_{\mathrm{pcm}} / 2}^{+\Delta_{\mathrm{pcm}} / 2}
= \frac{1}{\Delta_{\mathrm{pcm}}} \cdot \frac{2(\Delta_{\mathrm{pcm}} / 2)^3}{3} = \frac{\Delta_{\mathrm{pcm}}^2}{12}.
\end{aligned}$$

为了得到行业通用的基准标尺，代入一条满量程正弦波 $x_{\mathrm{c}}(t_{\mathrm{c}}) = A_{\max}\sin(2\pi f t_{\mathrm{c}})$。它在一个周期 $T_0 = 1 / f$ 内的平均功率为 $P_s = \frac{1}{T_0}\int_0^{T_0} A_{\max}^2 \sin^2(2\pi f t_{\mathrm{c}})\,\mathrm{d}t_{\mathrm{c}} = A_{\max}^2 / 2$。

把 $P_s$ 与 $\sigma_e^2 = \Delta_{\mathrm{pcm}}^2 / 12 = A_{\max}^2 / (3 \cdot 2^{2B_{\mathrm{bit}}})$ 相除，再取以 $10$ 为底的对数乘以 $10$，得到**满量程正弦波量化信噪比（SQNR）**：

$$\begin{aligned}
\mathrm{SQNR}_{\mathrm{lin}} &= \frac{P_s}{\sigma_e^2}
= \frac{A_{\max}^2 / 2}{A_{\max}^2 / (3 \cdot 2^{2B_{\mathrm{bit}}})}
= \frac{3}{2} \cdot 2^{2B_{\mathrm{bit}}},\\
\mathrm{SQNR}_{\mathrm{dB}} &= 10\log_{10}\!\left(\frac{3}{2}\right) + 20 B_{\mathrm{bit}} \log_{10} 2 \\
&\approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}.
\end{aligned}\tag{0-2}$$

式(0-2)揭示了一个简洁而关键的规律：**每增加 $1$ 比特位深，线性量化台阶缩小一半，量化噪声功率降至四分之一，信噪比精确提升 $20\log_{10} 2 \approx 6.02\ \mathrm{dB}$**。代入常见位深可得：$B_{\mathrm{bit}} = 4$ 比特为 $25.84\ \mathrm{dB}$，$B_{\mathrm{bit}} = 8$ 比特为 $49.93\ \mathrm{dB}$，$B_{\mathrm{bit}} = 16$ 比特（CD 与语音语料默认标准）为 $98.09\ \mathrm{dB}$（对应练习 `E00-01`）。

不过，真实语音远非恒定满幅正弦波，它存在大量轻声与停顿。峰值振幅与均方根振幅（RMS）之比称为**峰均比**，记作 $\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}(A_{\max} / x_{\mathrm{rms}})$。

由于满幅正弦波的峰均比恰为 $20\log_{10}\sqrt{2} \approx 3.01\ \mathrm{dB}$，对于一般语音信号，式(0-2)需扣除额外的峰均比惩罚：$\mathrm{SQNR}_{\mathrm{dB}} \approx 6.02 B_{\mathrm{bit}} + 4.77 - \mathrm{CF}_{\mathrm{dB}}$。

请在低音量下试听第二组共享导出增益（`0.65`，峰值 $-3.74\ \mathrm{dBFS}$）的对比音频。源信号为峰均比 $\mathrm{CF} = 10.30\ \mathrm{dB}$ 的三元音谐波短句：

- **16 比特均匀 PCM**：[`ch00_pcm_16bit.wav`](../codes/chapters/ch00/audio/ch00_pcm_16bit.wav)。实测 SQNR 为 $90.78\ \mathrm{dB}$，对比满幅正弦理论值 $98.09\ \mathrm{dB}$ 恰好相差 $7.31\ \mathrm{dB} \approx 10.30 - 3.01\ \mathrm{dB}$，听感洁净无底噪。
- **4 比特均匀 PCM**：[`ch00_pcm_4bit_quant.wav`](../codes/chapters/ch00/audio/ch00_pcm_4bit_quant.wav)。仅保留 $16$ 个量化台阶并存回 16 比特容器以保持相同响度，实测 SQNR 骤降至 $18.36\ \mathrm{dB}$，在句首句尾轻声处可清晰听见沙哑的颗粒状量化嘶声。

掌握采样率与位深后，就能立刻算清原始波形与离散音频 token 之间的**码率鸿沟**。对于 $C$ 声道原始 PCM 音频，以及每秒输出 $f_r$ 帧、每帧包含 $Q$ 层码本（第 $q$ 层词表大小为 $V_q$）的离散神经音频编解码器，两者比特率（全书统一采用十进制 `bps/kbps` 计量通信码率，采用二进制 `KiB/MiB/GiB` 计量内存与显存）分别为：

$$\begin{aligned}
R_{\mathrm{PCM}} &= f_s \cdot B_{\mathrm{bit}} \cdot C\ \mathrm{bps},\\
R_{\mathrm{tok}} &= f_r \sum_{q=1}^{Q} \log_2 V_q\ \mathrm{bps}.
\end{aligned}\tag{0-3}$$

代入具体数值即可直观体会压缩力度：单声道 $16\ \mathrm{kHz}$、$16\ \mathrm{bit}$ 原始 PCM 码率为 $16000 \times 16 = 256\ \mathrm{kbps}$。

相比之下，现代 $12.5\ \mathrm{Hz}$、$Q = 8$ 层、每层词表 $V_q = 2048$（每层 $11\ \mathrm{bit}$）的神经编解码器码率仅为 $12.5 \times 8 \times 11 = 1100\ \mathrm{bps} = 1.1\ \mathrm{kbps}$，压缩比高达 $232.7\times$。

**分贝（dB）标度与多帧均值陷阱**

声学能量常跨越六到十个数量级，工程上使用以 $10$ 为底的对数标度**分贝（$\mathrm{dB}$）**把乘除变成加减。分贝的根本定义始终作用于**功率（能量或方差）之比**；只有当两个物理量处于相同负载阻抗下、满足功率与幅值平方成正比（$P \propto \lvert A\rvert^2$）时，把平方指数 $2$ 提到对数前，系数 $10$ 才变为 $20$：

$$\begin{aligned}
\Delta L_{\mathrm{dB}} &= 10\log_{10}\!\left(\frac{P_2}{P_1}\right)
= 10\log_{10}\!\left(\frac{\lvert A_2\rvert^2}{\lvert A_1\rvert^2}\right)
= 20\log_{10}\!\left(\frac{\lvert A_2\rvert}{\lvert A_1\rvert}\right),\\
\frac{1}{N}\sum_{i=1}^{N} 10\log_{10} P_i
&= 10\log_{10}\!\left(\prod_{i=1}^{N} P_i\right)^{1/N}
\le 10\log_{10}\!\left(\frac{1}{N}\sum_{i=1}^{N} P_i\right).
\end{aligned}\tag{0-4}$$

对照式(0-4)记住两组最常用的标尺：功率翻倍对应 $10\log_{10} 2 \approx +3.0103\ \mathrm{dB}$，幅值翻倍（功率变为四倍）对应 $20\log_{10} 2 \approx +6.0206\ \mathrm{dB}$（对应练习 `E00-01`）。式(0-4)第二行源自算术-几何均值不等式（AM–GM 不等式）：**先对各帧取分贝再求算术平均，等价于对功率求几何平均，恒小于等于先平均功率再取分贝**。

拿两帧功率 $P_1 = 1$（$0\ \mathrm{dB}$）与 $P_2 = 100$（$20\ \mathrm{dB}$）手算校验：先取分贝再平均得 $(0 + 20)/2 = 10.00\ \mathrm{dB}$，而真实平均功率为 $(1 + 100)/2 = 50.5$，对应 $10\log_{10}(50.5) \approx 17.03\ \mathrm{dB}$，两者相差整整 $7.03\ \mathrm{dB}$。因此统计全句物理能量比（整体 SNR）时须在线性功率域求和后再转分贝；仅在专门定义分段信噪比（SegSNR）时才对各帧分贝取平均。

**失效边界**：式(0-2)依赖“无截幅”与“均匀误差分布”两大前提。当位深很低（如 $B_{\mathrm{bit}} \le 3$）或信号振幅极小仅在零附近跳动一两个台阶时，量化误差与信号本身高度相关，会退化为刺耳的谐波失真而非平稳白噪声。

<a name="sec-0-1-3"></a>

### 0.1.3 实向量点积、余弦相似度与数值稳定 Softmax

在音频与语言模型中，一帧频谱、一段说话人音色或一个文本 token 都会表示成 $D$ 维实列向量 $\mathbf{a}, \mathbf{b} \in \mathbb{R}^D$。衡量两个向量方向是否一致，最基础的运算是**欧氏点积**、**欧氏二范数**与**余弦相似度**：

$$\begin{aligned}
\mathbf{a}^\top \mathbf{b} &= \sum_{d=1}^{D} a_d b_d = \|\mathbf{a}\|_2 \|\mathbf{b}\|_2 \cos\gamma,\\
\|\mathbf{a}\|_2 &= \sqrt{\mathbf{a}^\top \mathbf{a}}, \qquad
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2} \in [-1, 1].
\end{aligned}\tag{0-5}$$

点积同时受向量长度与夹角 $\gamma$ 影响，而余弦相似度先将两向量各自除以长度归一化到单位球面上，对任意正标量缩放 $\alpha > 0$ 恒有 $\cos(\alpha \mathbf{a}, \mathbf{b}) = \cos(\mathbf{a}, \mathbf{b})$。这一性质使余弦相似度成为第 5～7 章说话人音色核验（`SIM-o`）与跨模态声学检索的标准度量。

当语言模型面对大小为 $V$ 的离散词表，输出未归一化的实数打分向量（称为 **logits**）$\mathbf{z} = [z_1, \dots, z_V]^\top \in \mathbb{R}^V$ 时，我们需要把它映射成合法的概率分布（每项非负且总和为 $1$）。引入正标量**温度参数** $T_{\mathrm{temp}} > 0$（全局符号 `N5`），标准 Softmax 定义为 $p_k = \exp(z_k / T_{\mathrm{temp}}) / \sum_{j=1}^V \exp(z_j / T_{\mathrm{temp}})$。

但在半精度浮点（`float16` 上限约 $65504$，$\ln 65504 \approx 11.09$）中，只要某个 $z_k / T_{\mathrm{temp}} > 12$，直接计算 $\exp(z_k / T_{\mathrm{temp}})$ 就会上溢为 `inf`，导致 `inf / inf = NaN`。利用指数函数的乘除律，把最大值 $z_{\max} = \max_j z_j$ 提出分子与分母并约去，即可证明 Softmax 具有精确的**平移不变性**：

$$\begin{aligned}
p_k &= \frac{\exp(z_k / T_{\mathrm{temp}})}{\sum_{j=1}^{V} \exp(z_j / T_{\mathrm{temp}})}
= \frac{\exp(z_{\max} / T_{\mathrm{temp}}) \cdot \exp\bigl((z_k - z_{\max}) / T_{\mathrm{temp}}\bigr)}{\exp(z_{\max} / T_{\mathrm{temp}}) \cdot \sum_{j=1}^{V} \exp\bigl((z_j - z_{\max}) / T_{\mathrm{temp}}\bigr)} \\
&= \frac{\exp\bigl((z_k - z_{\max}) / T_{\mathrm{temp}}\bigr)}{\sum_{j=1}^{V} \exp\bigl((z_j - z_{\max}) / T_{\mathrm{temp}}\bigr)},\\
\operatorname{LSE}(\mathbf{z}) &= \ln \sum_{j=1}^{V} e^{z_j} = z_{\max} + \ln \sum_{j=1}^{V} e^{z_j - z_{\max}}.
\end{aligned}\tag{0-6}$$

在式(0-6)中，所有指数自变量 $(z_k - z_{\max}) / T_{\mathrm{temp}} \le 0$，因此指数值严格落在 $(0, 1]$ 内，且至少有一项等于 $e^0 = 1$，分母恒大于等于 $1$，从根本上消除了上溢与除零风险。再检验温度 $T_{\mathrm{temp}}$ 的两个退化极限：

- 当 $T_{\mathrm{temp}} \to 0^+$ 时，最大分量与其他分量的差值 $(z_k - z_{\max}) / T_{\mathrm{temp}} \to -\infty$，概率全部坍缩到最大值处，退化为确定性 `argmax`（独热分布）；
- 当 $T_{\mathrm{temp}} \to +\infty$ 时，所有指数自变量趋于 $0$，分子分母均趋于 $1$，分布退化为等概率均匀分布 $p_k = 1 / V$。

<a name="sec-0-1-4"></a>

### 0.1.4 信息熵、交叉熵、KL 散度、困惑度与锚点手算 0-1

有了离散概率分布，就可以用信息论定量衡量“模型预测得有多准”以及“两个分布相差多远”。设真实离散分布为 $p = (p_1, \dots, p_V)$，模型预测分布为 $q = (q_1, \dots, q_V)$，本节默认采用自然对数 $\ln$（信息单位为奈特 $\mathrm{nat}$；除以 $\ln 2$ 即换算为比特 $\mathrm{bit}$）。

定义**香农熵** $H(p)$ 为分布自身平均不确定度，**交叉熵** $H(p, q)$ 为用模型 $q$ 编码真实分布 $p$ 所需的平均代价，**KL 散度** $D_{\mathrm{KL}}(p \| q)$ 为两者之差（额外付出的编码冗余），**困惑度（Perplexity）** $\mathrm{PPL}$ 为平均负对数似然的指数：

$$\begin{aligned}
H(p) &= -\sum_{k=1}^{V} p_k \ln p_k, \qquad
H(p, q) = -\sum_{k=1}^{V} p_k \ln q_k,\\
D_{\mathrm{KL}}(p \| q) &= \sum_{k=1}^{V} p_k \ln \frac{p_k}{q_k} = H(p, q) - H(p) \ge 0,\\
\mathcal{L}_{\mathrm{CE}}(\mathbf{z}, y^*) &= -\ln q_{y^*} = \operatorname{LSE}(\mathbf{z}) - z_{y^*}, \qquad
\mathrm{PPL} = \exp\!\left(\bar{\mathcal{L}}_{\mathrm{CE}}\right).
\end{aligned}\tag{0-7}$$

下面用初等微积分零跳步证明 **Gibbs 不等式** $D_{\mathrm{KL}}(p \| q) \ge 0$。构造辅助函数 $g(u) = u - 1 - \ln u$（$u > 0$），求导得 $g'(u) = 1 - 1/u$。

在 $(0, 1)$ 上 $g'(u) < 0$ 单调递减，在 $(1, +\infty)$ 上 $g'(u) > 0$ 单调递增，因此在 $u = 1$ 处取得唯一全局最小值 $g(1) = 0$。从而对一切 $u > 0$ 恒有 $\ln u \le u - 1$，等号仅在 $u = 1$ 时成立。将 $u = q_k / p_k$ 代入（仅对 $p_k > 0$ 项求和，并要求 $q_k > 0$）：

$$\begin{aligned}
-D_{\mathrm{KL}}(p \| q) &= \sum_{k:\,p_k > 0} p_k \ln \frac{q_k}{p_k}
\le \sum_{k:\,p_k > 0} p_k \left(\frac{q_k}{p_k} - 1\right) \\
&= \sum_{k:\,p_k > 0} q_k - \sum_{k:\,p_k > 0} p_k \le 1 - 1 = 0.
\end{aligned}$$

两边同乘 $-1$ 即证明 $D_{\mathrm{KL}}(p \| q) \ge 0$，且等号成立当且仅当对所有 $k$ 有 $q_k = p_k$。这说明在真实标签 $p$ 固定时，最小化交叉熵 $H(p, q)$ 与最小化 $D_{\mathrm{KL}}(p \| q)$ 拥有完全一致的最优解。

需要特别注意，KL 散度**不满足对称性**，即一般有 $D_{\mathrm{KL}}(p \| q) \ne D_{\mathrm{KL}}(q \| p)$。用练习 `E00-03` 的二元分布 $p = [0.8, 0.2]^\top$ 与 $q = [0.5, 0.5]^\top$ 直接手算检验：

- **前向 KL**：$D_{\mathrm{KL}}(p \| q) = 0.8 \ln(0.8 / 0.5) + 0.2 \ln(0.2 / 0.5) = 0.8 \ln 1.6 + 0.2 \ln 0.4 \approx 0.376003 - 0.183258 = 0.192745\ \mathrm{nats}$。
- **反向 KL**：$D_{\mathrm{KL}}(q \| p) = 0.5 \ln(0.5 / 0.8) + 0.5 \ln(0.5 / 0.2) = 0.5 \ln(0.625 \times 2.5) = 0.5 \ln(1.5625) \approx 0.223144\ \mathrm{nats}$。

困惑度 $\mathrm{PPL}$ 赋予交叉熵直观的组合意义：若模型每步在 $K$ 个等概率 token 中随机猜测，则 $\mathcal{L}_{\mathrm{CE}} = -\ln(1/K) = \ln K$，此时 $\mathrm{PPL} = e^{\ln K} = K$。因此 $\mathrm{PPL}$ 可以直接理解为模型在每一步预测时的**等效分支因子**。

> **锚点手算 0-1：3 token 数值稳定 Softmax、温度缩放与困惑度（对应 `E00-02`）**
>
> 给定词表大小 $V = 3$，某一步输出 logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$，真实目标 token 索引为第 $0$ 项（$z_0 = 2.0$）。
>
> 1. **标准温度 $T_{\mathrm{temp}} = 1.0$**：先减去 $z_{\max} = 2.0$ 得平移向量 $[0.0, -1.0, -2.0]^\top$；逐项取指数得 $[1.000000,\ 0.367879,\ 0.135335]^\top$，分母之和 $Z = 1.503215$。归一化后概率分布为 $\mathbf{p} = [0.665241,\ 0.244728,\ 0.090031]^\top$。交叉熵损失 $\mathcal{L}_{\mathrm{CE}} = -\ln(0.665241) = \ln(1.503215) = 0.407606\ \mathrm{nats}$，困惑度 $\mathrm{PPL} = e^{0.407606} = 1.503215$（正好等于平移后的配分和 $Z$），信息熵 $H(p) = 0.832396\ \mathrm{nats}$。若把 $\mathbf{z}$ 整体加 $1000.0$，按式(0-6)减去 $z_{\max} = 1002.0$ 后所得概率误差严格为 $0.0$。
> 2. **低温锐化 $T_{\mathrm{temp}} = 0.5$**：缩放并平移得 $[0.0, -2.0, -4.0]^\top$，指数为 $[1.000000,\ 0.135335,\ 0.018316]^\top$，和为 $1.153651$，故 $\mathbf{p} = [0.866813,\ 0.117310,\ 0.015876]^\top$，$\mathcal{L}_{\mathrm{CE}} = 0.142932\ \mathrm{nats}$，$\mathrm{PPL} = 1.153651$，$H(p) = 0.441057\ \mathrm{nats}$。
> 3. **高温平坦 $T_{\mathrm{temp}} = 2.0$**：缩放并平移得 $[0.0, -0.5, -1.0]^\top$，指数为 $[1.000000,\ 0.606531,\ 0.367879]^\top$，和为 $1.974410$，故 $\mathbf{p} = [0.506480,\ 0.307196,\ 0.186324]^\top$，$\mathcal{L}_{\mathrm{CE}} = 0.680270\ \mathrm{nats}$，$\mathrm{PPL} = 1.974410$，$H(p) = 1.020191\ \mathrm{nats}$。

**失效边界**：在语言模型训练或知识蒸馏中，若对 `float16` logits 省略减最大值步骤，单个大幅度异常值即触发指数上溢与 `NaN` 梯度；而在计算 $D_{\mathrm{KL}}(p \| q)$ 时，只要在 $p_k > 0$ 处出现 $q_k = 0$，散度便发散至 $+\infty$，工程实现通常对概率加平滑截断或直接基于 log-softmax 计算。

---

<a name="sec-0-2"></a>

## 0.2 关卡 1B：时频分析、卷积感受野、注意力机制与时间对齐位置编码

通过关卡 1A 后，我们已经看懂了一维波形的数字化和离散概率分布。然而，音频语言模型并不直接把每秒上万个波形点塞进 Transformer，而是先通过时频变换或一维步长卷积将波形压成短序列，再送入带旋转位置编码的注意力主干。本节按线性顺序逐一拆解这四件核心构件。

<a name="sec-0-2-1"></a>

### 0.2.1 复相量、DFT、STFT 与 Hann 窗 COLA 完美重建

要同时描述某一频率正弦波的振幅与初始相位，仅用实数三角恒等式会十分繁琐。引入虚数单位 $\mathrm{j} = \sqrt{-1}$（全书统一采用正体 $\mathrm{j}$，避免与索引 $i, j$ 冲突），借助欧拉公式 $e^{\mathrm{j}\phi} = \cos\phi + \mathrm{j}\sin\phi$，我们可以把单位圆上旋转的相位打包成一个复相量。

对于长度为 $N$ 的有限离散信号 $x[0], \dots, x[N-1]$，**离散傅里叶变换（DFT）**将信号投影到 $N$ 个等间隔复正弦基上；逆变换（IDFT）则把各频率分量重新叠加回时域：

$$\begin{aligned}
X[k] &= \sum_{n=0}^{N-1} x[n]\, e^{-\mathrm{j} 2\pi k n / N}, \qquad
x[n] = \frac{1}{N} \sum_{k=0}^{N-1} X[k]\, e^{+\mathrm{j} 2\pi k n / N},\\
\sum_{n=0}^{N-1} \lvert x[n]\rvert^2 &= \frac{1}{N} \sum_{k=0}^{N-1} \lvert X[k]\rvert^2 \quad \text{(Parseval identity)},\\
X[N - k] &= X^*[k] \quad (\text{for real } x[n],\ k = 1, \dots, N-1).
\end{aligned}\tag{0-8}$$

下面给出帕塞瓦尔（Parseval）能量守恒定理的零跳步证明。先验证单位根的正交求和性质：对任意整数 $m$，若 $m$ 是 $N$ 的整数倍，则 $\sum_{k=0}^{N-1} e^{\mathrm{j}2\pi k m / N} = N$。

若 $m$ 不是 $N$ 的整数倍，则该级数是公比 $r = e^{\mathrm{j}2\pi m / N} \ne 1$ 的等比数列，求和为 $(1 - r^N)/(1 - r) = (1 - e^{\mathrm{j}2\pi m})/(1 - r) = 0$。把 $\lvert X[k]\rvert^2 = X[k] X^*[k]$ 代入并交换求和次序：

$$\begin{aligned}
\frac{1}{N}\sum_{k=0}^{N-1} \lvert X[k]\rvert^2
&= \frac{1}{N}\sum_{k=0}^{N-1} \left(\sum_{n=0}^{N-1} x[n] e^{-\mathrm{j}2\pi kn / N}\right) \left(\sum_{m=0}^{N-1} x^*[m] e^{+\mathrm{j}2\pi km / N}\right) \\
&= \sum_{n=0}^{N-1}\sum_{m=0}^{N-1} x[n] x^*[m] \left(\frac{1}{N}\sum_{k=0}^{N-1} e^{\mathrm{j}2\pi k(m-n)/N}\right)
= \sum_{n=0}^{N-1} \lvert x[n]\rvert^2.
\end{aligned}$$

再看实信号的共轭对称性：当 $x[n]$ 为实数时，$X[N-k] = \sum_n x[n] e^{-\mathrm{j}2\pi(N-k)n/N} = \sum_n x[n] e^{+\mathrm{j}2\pi kn/N} = X^*[k]$。这意味着后半段频率系数完全由前半段共轭决定，没有任何新信息。因此实数快速傅里叶变换（`rfft`）只需保留前 $N_{\mathrm{fft}} / 2 + 1$ 个非负频点（例如 $N_{\mathrm{fft}} = 400$ 时保留 $201$ 个频点，对应练习 `E00-04`）。

语音是典型的**非平稳信号**：声带发声、元音共振峰与清擦音每隔十几毫秒就在剧烈变化，对整段录音做一次全局 DFT 会彻底抹平“哪个音在什么时刻发生”。解决办法是**短时傅里叶变换（STFT）**：用长度为 $N_{\mathrm{win}}$ 的局部窗函数 $w[m]$ 截取一小段信号，每次向右滑动帧移 $H$ 个采样点，逐帧做 $N_{\mathrm{fft}}$ 点 DFT。记帧索引为 $\ell$、频点索引为 $k$（全局符号 `N1`），并使用周期型（DFT-even）Hann 窗：

$$\begin{aligned}
w[m] &= 0.5 - 0.5\cos\!\left(\frac{2\pi m}{N_{\mathrm{win}}}\right), \qquad m = 0, 1, \dots, N_{\mathrm{win}} - 1,\\
X[k, \ell] &= \sum_{m=0}^{N_{\mathrm{win}} - 1} x[\ell H + m]\, w[m]\, e^{-\mathrm{j} 2\pi k m / N_{\mathrm{fft}}},\\
\hat{x}[n] &= \frac{\sum_{\ell} w[n - \ell H]\, \tilde{x}_\ell[n - \ell H]}{\sum_{\ell} w^2[n - \ell H]}, \qquad
\tilde{x}_\ell[m] = \frac{1}{N_{\mathrm{fft}}} \sum_{k=0}^{N_{\mathrm{fft}}-1} X[k, \ell]\, e^{+\mathrm{j} 2\pi k m / N_{\mathrm{fft}}}.
\end{aligned}\tag{0-9}$$

为什么窗长 $N_{\mathrm{win}}$ 不能既极短又极长？这受制于**时频测不准原理**：窗长越短，时间定位越锐利（$\Delta t$ 小），但频谱主瓣展宽难以分辨相邻谐波（$\Delta f$ 大）；窗长越长则相反，两者乘积存在下界 $\Delta t \cdot \Delta f \ge \frac{1}{4\pi}$。

语音建模的经典折中是 $25\ \mathrm{ms}$ 窗长配 $10\ \mathrm{ms}$ 帧移。在 $16\ \mathrm{kHz}$ 采样率下，这恰好对应 $N_{\mathrm{win}} = 400$、$H = 160$，输出帧率为 $100\ \mathrm{Hz}$。

![图89 STFT 时频测不准权衡与短窗/长窗铺砌示意图](../figures/fig89_concept_stft_uncertainty.png)

读图 89 时，对比上下两套时频格网：

- **宽带语谱图（短窗）**：时间格窄、频率格宽，能清晰锁定爆破音起始时刻与声带脉冲周期，但相邻基频谐波混成粗横带。
- **窄带语谱图（长窗）**：频率格细、时间格宽，能逐条分离基频及其各次谐波，却把短促辅音的边界在时间轴上涂抹变宽。

下面严格证明式(0-9)第三行的加权重叠相加（WOLA）满足**恒定重叠相加（COLA）完美重建**。若复数谱 $X[k, \ell]$ 未经改动，逆 DFT 精确还原出加窗帧 $\tilde{x}_\ell[m] = x[\ell H + m]\, w[m]$（$0 \le m < N_{\mathrm{win}}$）。代入 $\hat{x}[n]$ 的分子：

$$\sum_{\ell} w[n - \ell H]\, \tilde{x}_\ell[n - \ell H]
= \sum_{\ell} w[n - \ell H] \cdot \bigl(x[n]\, w[n - \ell H]\bigr)
= x[n] \sum_{\ell} w^2[n - \ell H].$$

只要在采样点 $n$ 处窗函数平方和 $W_2[n] = \sum_\ell w^2[n - \ell H] > 0$，分子分母中的 $W_2[n]$ 精确相消，恒有 $\hat{x}[n] = x[n]$。进一步对比一次窗与平方窗的重叠性质：当采用 $50\%$ 重叠（$H = N_{\mathrm{win}} / 2$）时，任意内部时刻 $n$ 恰好被两帧相差 $\pi$ 的窗覆盖：

$$\begin{aligned}
w[m] + w\!\left[m + \frac{N_{\mathrm{win}}}{2}\right] &= \left(0.5 - 0.5\cos\phi\right) + \left(0.5 - 0.5\cos(\phi + \pi)\right) = 1,\\
w^2[m] + w^2\!\left[m + \frac{N_{\mathrm{win}}}{2}\right] &= 0.5 + 0.5\cos^2\phi = 0.75 + 0.25\cos(2\phi) \in [0.5, 1.0].
\end{aligned}$$

由此可见，$50\%$ 重叠仅对**一次 Hann 窗**满足严格常数 COLA（和恒为 $1$），而**平方 Hann 窗叠加和**会在 $[0.5, 1.0]$ 之间周期波动（均值 $0.75$，仍处处严格为正，因此式(0-9)除以 $W_2[n]$ 依然无损重建）。

只有在 $75\%$ 重叠（$H = N_{\mathrm{win}} / 4$）时，四帧相位依次相差 $\pi / 2$，利用 $\cos^2\phi + \cos^2(\phi + \pi/2) = 1$ 与 $\cos\phi + \cos(\phi + \pi) = 0$，平方和才恒为严格常数 $W_2[n] = \frac{3}{2} = 1.50$。在练习 `E00-04`（$N_{\mathrm{win}} = N_{\mathrm{fft}} = 400$、$H = 160$）中，经逐点除以 $W_2[n]$ 归一化后，内部采样点的重建最大误差仅为 $6.66 \times 10^{-16}$，达到双精度浮点机器零。

**失效边界**：式(0-9)的完美重建仅在**同时保留复数谱的幅值与相位**且首尾留出完整重叠边界时成立；若对幅度谱做非线性修改后直接复用原相位，相邻帧在时域重叠处会产生相位冲突，使逆 STFT 结果与目标幅度谱不再一致。

<a name="sec-0-2-2"></a>

### 0.2.2 梅尔标度（HTK 与 Slaney）、三角滤波器组与相位抹除

人类耳蜗基底膜对频率的分辨力并非线性分布：我们能轻易分辨 $200\ \mathrm{Hz}$ 与 $300\ \mathrm{Hz}$ 的音高差异，却很难听出 $5200\ \mathrm{Hz}$ 与 $5300\ \mathrm{Hz}$ 的区别。**梅尔（Mel）标度**将物理频率 $f$ 映射到近似符合人耳感知的非线性刻度，但工程生态中长期并存两套互不相同的转换公式，混用它们是音频模型迁移中最常见的隐蔽错误之一：

- **HTK 公式**（纯对数曲线，对应本仓库 [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) 及 `torchaudio` 默认选项）：全程使用一条光滑对数曲线。
- **Slaney 公式**（分段线性+对数曲线，对应 `librosa` 与 Whisper 前端默认选项）：$1000\ \mathrm{Hz}$ 以下呈线性映射，$1000\ \mathrm{Hz}$ 以上呈对数映射，且常配合按三角带宽倒数归一化的等面积滤波权重。

两套映射以及从复数 STFT 构造对数梅尔谱矩阵 $\mathbf{M}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times L}$ 的完整算式如下（全局符号 `N3`）：

$$\begin{aligned}
m_{\mathrm{HTK}}(f) &= 2595\log_{10}\!\left(1 + \frac{f}{700}\right), \qquad
f_{\mathrm{HTK}}(m) = 700\left(10^{m / 2595} - 1\right),\\
m_{\mathrm{Slaney}}(f) &= \begin{cases}
\dfrac{3f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln(6.4)}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz},
\end{cases}\\
\mathbf{M}_{\mathrm{mel}} &= \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}}\,\lvert \mathbf{X}\rvert^2,\ \varepsilon\right)\right),
\qquad \mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times (N_{\mathrm{fft}}/2 + 1)}.
\end{aligned}\tag{0-10}$$

代入四个频率点即可直观看到两套标度的数值差异：在 $500\ \mathrm{Hz}$、$1000\ \mathrm{Hz}$、$4000\ \mathrm{Hz}$ 与 $8000\ \mathrm{Hz}$ 处，HTK 值依次为 $607.45$、$999.99$、$2146.06$ 与 $2840.02$；Slaney 值依次为 $7.50$、$15.00$、$35.16$ 与 $45.25$。由于分界拐点与弯曲度不同，等间隔切分 $80$ 个三角滤波器时，两者的中心频率排布与高频权重截然不同。

观察式(0-10)末行的矩阵运算 $\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2$，这里存在两次不可逆的信息压缩。第一，取功率谱 $\lvert X[k, \ell]\rvert^2 = (\operatorname{Re} X[k,\ell])^2 + (\operatorname{Im} X[k,\ell])^2$ 彻底**抹除了复数相位 $\angle X[k, \ell]$**。

第二，非负三角权重矩阵 $\mathbf{W}_{\mathrm{mel}}$ 把 $201$ 个线性频点（$N_{\mathrm{fft}} = 400$）降维压缩成 $80$ 个梅尔频带（练习 `E00-05`），属于欠定投影。因此对数梅尔谱虽适合作为识别与理解编码器的输入，却**无法通过线性逆运算直接变回波形**，这也正是第 3 章和第 6 章引入神经声码器的数学根源。

![图2 周期 Hann 窗平方叠加和（COLA/WOLA）、40 通道 HTK 梅尔滤波器组与对数梅尔谱](../figures/fig02_ch00_stft_cola_mel.png)

读图 2 时，重点核对三部分信息：

- **左图（周期 Hann 窗平方叠加和与重建验证）**：$75\%$ 重叠（$H = 100$）保持严格常数 $1.50$，$50\%$ 重叠（$H = 200$）在 $[0.5, 1.0]$ 间周期波动（均值 $0.75$）但仍处处为正；经平方窗和归一化后，$60\%$ 重叠（$H = 160$）的 STFT→ISTFT 内部重建 RMS 误差为机器零。
- **中图（40 通道 HTK 三角梅尔滤波器组）**：低频滤波器尖窄密集以高分辨捕捉共振峰，高频滤波器宽阔稀疏以匹配耳蜗对数压缩。
- **右图（四元音轨迹对数梅尔谱）**：展示 `/a/`、`/i/`、`/u/`、`/e/` 共振峰随时间平移的亮带轨迹，以及 $10\ \mathrm{ms}$ 帧移对应的 $100\ \mathrm{Hz}$ 时间采样网格。

**失效边界**：跨开源代码库复用预训练音频编码器权重时，若训练端采用 Slaney 等面积滤波且取 $\log_{10}$ 裁剪，而推理端误用 HTK 未归一化滤波与自然对数 $\ln$，高频通道幅值偏移可达数个标准差，会直接导致语音识别词错误率大幅恶化。

<a name="sec-0-2-3"></a>

### 0.2.3 一维步长卷积、空洞扩张、因果填充与感受野递推

除了手工设计的 STFT/Mel 前端，现代自监督语音编码器（如 wav2vec 2.0）与神经音频编解码器（如 Mimi）常用多层**一维步长卷积（1D Strided Convolution）**直接从原始波形提取低帧率潜特征。

设第 $l$ 层卷积核宽度为 $k_l$、步长为 $s_l$、空洞扩张率为 $d_l$，输入序列为 $\mathbf{u}^{(l-1)}$。对于需要实时推流的系统，当前输出步不能偷看未来采样点，因此采用**纯左侧因果填充**：只在序列左端补 $(k_l - 1) d_l$ 个零，右端补零数为 $0$。此时第 $l$ 层单个输出步所覆盖的原始波形采样点跨度称为**感受野（Receptive Field）** $R_l$，而相邻两个输出步对应的原始波形时间间隔称为**累积步长** $S_l$。

我们来零跳步推导 $(S_l, R_l)$ 的递推关系。第 $0$ 层（原始波形）单个点仅看到自己，故初值为 $R_0 = 1$、$S_0 = 1$。经过前 $l - 1$ 层后，第 $l - 1$ 层输出序列上相邻两点在原始波形上相距 $S_{l-1}$ 个采样点，每个点各自覆盖 $R_{l-1}$ 个原始点。

现在第 $l$ 层卷积核在 $\mathbf{u}^{(l-1)}$ 上一共采样 $k_l$ 个位置，相邻核点间隔为 $d_l$，首尾两个核点跨越了 $(k_l - 1) d_l$ 个上层步距，折合原始波形上的额外跨度为 $(k_l - 1) d_l S_{l-1}$。把首尾两点自身的原始覆盖区间合并，便可写出严格递推式：

$$\begin{aligned}
y_t^{(l)} &= \sum_{m=0}^{k_l - 1} w_m^{(l)}\, u^{(l-1)}_{\,s_l t - d_l m} \quad (\text{causal 1D convolution}),\\
S_0 &= 1, \qquad R_0 = 1,\\
R_l &= R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad S_l = S_{l-1} \cdot s_l = \prod_{j=1}^{l} s_j.
\end{aligned}\tag{0-11}$$

检验两个退化情形：若所有层都是逐点卷积 $k_l = 1$，则 $(k_l - 1) = 0$，感受野恒为 $R_l = 1$，无论堆叠多少层都无法跨时间聚合上下文；若仅有单层 $k_1 = 10, d_1 = 1$，则 $R_1 = 1 + 9 \times 1 \times 1 = 10$，恰好等于核宽。下面把式(0-11)逐层代入全书最重要的两套真实音频架构（与练习 `E00-06` 和 `E00-07` 逐项核对）：

**实例 A：wav2vec 2.0 七层卷积前端（$f_s = 16\ \mathrm{kHz}$，扩张率全为 $d_l = 1$）**

| 层号 $l$ | $(k_l, s_l, d_l)$ | 递推算式 $R_l = R_{l-1} + (k_l - 1) d_l S_{l-1}$ | 累积步长 $S_l$（ms） | 感受野 $R_l$（ms） |
|---|---|---|---|---|
| $1$ | $(10, 5, 1)$ | $1 + 9 \times 1 \times 1 = 10$ | $5$（$0.31$） | $10$（$0.62$） |
| $2$ | $(3, 2, 1)$ | $10 + 2 \times 1 \times 5 = 20$ | $10$（$0.62$） | $20$（$1.25$） |
| $3$ | $(3, 2, 1)$ | $20 + 2 \times 1 \times 10 = 40$ | $20$（$1.25$） | $40$（$2.50$） |
| $4$ | $(3, 2, 1)$ | $40 + 2 \times 1 \times 20 = 80$ | $40$（$2.50$） | $80$（$5.00$） |
| $5$ | $(3, 2, 1)$ | $80 + 2 \times 1 \times 40 = 160$ | $80$（$5.00$） | $160$（$10.00$） |
| $6$ | $(2, 2, 1)$ | $160 + 1 \times 1 \times 80 = 240$ | $160$（$10.00$） | $240$（$15.00$） |
| $7$ | $(2, 2, 1)$ | $240 + 1 \times 1 \times 160 = \mathbf{400}$ | $\mathbf{320}$（$\mathbf{20.00}$） | $\mathbf{400}$（$\mathbf{25.00}$） |

值得注意，这套纯卷积前端最终给出 $20\ \mathrm{ms}$ 帧移（$f_r = 16000 / 320 = 50\ \mathrm{Hz}$）与 $25\ \mathrm{ms}$ 感受野，在时间尺度上精准对齐了传统短时语音分析窗。

**实例 B：Mimi SEANet 五级下采样主干（$f_s = 24\ \mathrm{kHz}$，扩张率全为 $d_l = 1$）**

| 层号 $l$ | $(k_l, s_l, d_l)$ | 递推算式 $R_l = R_{l-1} + (k_l - 1) d_l S_{l-1}$ | 累积步长 $S_l$（ms） | 感受野 $R_l$（ms） |
|---|---|---|---|---|
| $1$ | $(8, 4, 1)$ | $1 + 7 \times 1 \times 1 = 8$ | $4$（$0.17$） | $8$（$0.33$） |
| $2$ | $(10, 5, 1)$ | $8 + 9 \times 1 \times 4 = 44$ | $20$（$0.83$） | $44$（$1.83$） |
| $3$ | $(12, 6, 1)$ | $44 + 11 \times 1 \times 20 = 264$ | $120$（$5.00$） | $264$（$11.00$） |
| $4$ | $(16, 8, 1)$ | $264 + 15 \times 1 \times 120 = 2064$ | $960$（$40.00$） | $2064$（$86.00$） |
| $5$ | $(4, 2, 1)$ | $2064 + 3 \times 1 \times 960 = \mathbf{4944}$ | $\mathbf{1920}$（$\mathbf{80.00}$） | $\mathbf{4944}$（$\mathbf{206.00}$） |

五级步长连乘 $4 \times 5 \times 6 \times 8 \times 2 = 1920$，将 $24\ \mathrm{kHz}$ 波形压缩到 $f_r = 24000 / 1920 = 12.5\ \mathrm{Hz}$（每帧 $80\ \mathrm{ms}$），同时单帧感受野扩大至 $4944$ 采样点（$206.0\ \mathrm{ms}$），足以覆盖一个完整音节的声学过渡。

![图3 多级卷积感受野与步长演化曲线及主流音频前端对比](../figures/fig03_ch00_conv_rf_scaling.png)

读图 3 时，对比左右两幅子图：左图展示步长卷积（HuBERT 7-CNN）与空洞卷积逐层累积后的感受野扩张，后期高累积步长 $S_{l-1}$ 会成倍放大每一层卷积核跨越的物理毫秒数；右图对比六类主流前端的帧步长与局部感受野，如 EnCodec-24k 约 $29.0\ \mathrm{ms}$、AuT $165\ \mathrm{ms}$、Mimi $206\ \mathrm{ms}$。采用因果左填充时，感受野全部落在当前时刻左侧，因此零前瞻延迟，但非因果对称填充会额外引入约 $R_L / 2$ 的算法前瞻延迟。

**失效边界**：在流式编解码器实现中，若把某层残差支路的对称填充误当作因果填充，哪怕只有 $1$ 个未来帧泄露，整条编码器也会退化为非因果系统，流式逐块推理输出将与离线整句推理出现系统性漂移。

<a name="sec-0-2-4"></a>

### 0.2.4 缩放点积自注意力、交叉注意力、GQA、因果掩码与 KV 缓存显存

一维卷积只看局部固定窗口，而一句话中第 $1$ 秒提到的专有名词可能决定第 $8$ 秒的语义或韵律重音。**缩放点积注意力**允许序列中任意两帧直接交换信息：为每个位置构造查询向量（Query）、键向量（Key）和值向量（Value），通过查询与键的相似度加权聚合所有值向量。

设查询矩阵 $\mathbf{Q} \in \mathbb{R}^{T_q \times d_k}$、键矩阵 $\mathbf{K} \in \mathbb{R}^{T_k \times d_k}$、值矩阵 $\mathbf{V} \in \mathbb{R}^{T_k \times d_v}$，掩码矩阵 $\mathbf{M} \in \mathbb{R}^{T_q \times T_k}$。注意力输出定义为：

$$\begin{aligned}
\mathbf{A} &= \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right) \in \mathbb{R}^{T_q \times T_k},\\
\operatorname{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) &= \mathbf{A}\,\mathbf{V} \in \mathbb{R}^{T_q \times d_v},\\
M_{t, s}^{\mathrm{causal}} &= \begin{cases}
0, & s \le t, \\
-\infty, & s > t.
\end{cases}
\end{aligned}\tag{0-12}$$

先解释式(0-12)中至关重要的缩放因子 $1 / \sqrt{d_k}$。假设 $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}$ 的各分量彼此独立，均值为 $0$、方差为 $1$。

逐分量计算点积 $\mathbf{q}^\top \mathbf{k} = \sum_{j=1}^{d_k} q_j k_j$ 的统计量：每项期望 $\mathbb{E}[q_j k_j] = \mathbb{E}[q_j]\mathbb{E}[k_j] = 0$，方差 $\operatorname{Var}(q_j k_j) = \mathbb{E}[q_j^2]\mathbb{E}[k_j^2] = 1$；由于各项独立，总方差相加为 $\operatorname{Var}(\mathbf{q}^\top \mathbf{k}) = d_k$，标准差为 $\sqrt{d_k}$。

若不除以 $\sqrt{d_k}$，当头维度 $d_k = 128$ 时，点积幅值动辄达到 $\pm 20$，送入 Softmax 后概率几乎全部集中到单个最大元素上，梯度趋近于零，训练陷入停滞。除以 $\sqrt{d_k}$ 后，打分方差精确恢复为 $\operatorname{Var}(\mathbf{q}^\top \mathbf{k} / \sqrt{d_k}) = d_k / d_k = 1$，使 Softmax 维持在梯度灵敏区。

式(0-12)同时涵盖了音频大模型里的两种核心连接形态：

- **自注意力（Self-Attention）**：$\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 由同一长度为 $T$ 的序列经线性投影得到（$T_q = T_k = T$）。在自回归生成任务中叠加**因果掩码** $M_{t,s}^{\mathrm{causal}}$，令所有未来位置 $s > t$ 经指数运算后权重 $e^{-\infty} = 0$，严格阻断未来信息泄露；在流式语音编码器中则常采用分块因果掩码，只允许块内双向关注、块间单向因果。
- **交叉注意力（Cross-Attention）**：$\mathbf{Q} \in \mathbb{R}^{T_q \times d_k}$ 来自解码器序列（例如长度为 $T_q$ 的文本 token），而 $\mathbf{K} \in \mathbb{R}^{T_k \times d_k}$ 与 $\mathbf{V} \in \mathbb{R}^{T_k \times d_v}$ 来自编码器序列（例如长度为 $T_k$ 的声学帧）。两者长度不必相等（$T_q \ne T_k$），正是编码器-解码器型语音识别（如 Whisper）与语音合成对齐声学和文本的数学桥梁。

用练习 `E00-08` 的 $2 \times 2$ 因果自注意力做一次纸笔验证。取 $\mathbf{Q} = \mathbf{K} = \mathbf{I}_2$（$d_k = 2$）、$\mathbf{V} = \begin{bmatrix}10 & 0\\ 0 & 20\end{bmatrix}$。缩放打分矩阵为 $\mathbf{Q}\mathbf{K}^\top / \sqrt{2} = \begin{bmatrix}0.7071 & 0\\ 0 & 0.7071\end{bmatrix}$。施加因果掩码后右上角变为 $-\infty$：

- 第 $0$ 行仅看到自身：$a_{0,0} = 1.0$、$a_{0,1} = 0.0$，输出第 $0$ 行为 $1.0 \times [10, 0] = [10.0, 0.0]$；
- 第 $1$ 行看到位置 $0$ 与 $1$：logits 为 $[0, 1/\sqrt{2}] \approx [0, 0.707107]$，Softmax 得 $a_{1,0} = \frac{1}{1 + e^{0.707107}} = 0.330238$、$a_{1,1} = 0.669762$，加权值向量输出为 $[3.302385,\ 13.395231]$。

**分组查询注意力（GQA）与 KV 缓存显存公式**

在多头注意力（MHA）中，$H_q$ 个查询头各自拥有独立的键头与值头（$H_{\mathrm{kv}} = H_q$）。自回归推理每生成一步新 token 时，为了避免重复计算历史所有步的键和值，系统把历史 $\mathbf{K}, \mathbf{V}$ 驻留在显存中形成 **KV 缓存（KV Cache）**。音频序列极长，MHA 的 KV 缓存很快会撑爆显存带宽。

**分组查询注意力（GQA）**把 $H_q$ 个查询头均匀分成 $H_{\mathrm{kv}}$ 组，要求 $H_q$ 整除 $H_{\mathrm{kv}}$，每组包含 $g = H_q / H_{\mathrm{kv}}$ 个查询头，共享同一份键头和值头。

当 $H_{\mathrm{kv}} = H_q$ 时 GQA 退化为标准 MHA；当 $H_{\mathrm{kv}} = 1$ 时退化为多查询注意力（MQA）。对应的头映射与 $L$ 层主干在 batch size $B$、序列长度 $S$、单头维度 $d_h$、单元素字节数 $b_{\mathrm{elem}}$ 下的精确 KV 显存占用为：

$$\begin{aligned}
\operatorname{head}_h &= \operatorname{Attn}\!\left(\mathbf{Q}_h,\ \mathbf{K}_{\lfloor h / g \rfloor},\ \mathbf{V}_{\lfloor h / g \rfloor}\right),
\qquad h \in \{0, \dots, H_q - 1\},\ g = \frac{H_q}{H_{\mathrm{kv}}},\\
\mathrm{Mem}_{\mathrm{KV}} &= 2 \cdot L \cdot B \cdot H_{\mathrm{kv}} \cdot S \cdot d_h \cdot b_{\mathrm{elem}}\ \mathrm{bytes}.
\end{aligned}\tag{0-13}$$

公式中的因子 $2$ 对应同时存储键（K）与值（V）两张张量。先核对练习 `E00-09`：当 $H_q = 4, H_{\mathrm{kv}} = 2$ 时，每组 $g = 2$，查询头 $0, 1$ 共享 KV 头 $0$（输出 $1.0$），查询头 $2, 3$ 共享 KV 头 $1$（输出 $5.0$）。

再代入 $L = 32, B = 1, H_{\mathrm{kv}} = 8, S = 4096, d_h = 128, b_{\mathrm{elem}} = 2$（BF16/FP16），算得 $\mathrm{Mem}_{\mathrm{KV}} = 2 \times 32 \times 1 \times 8 \times 4096 \times 128 \times 2 = 536{,}870{,}912\ \mathrm{bytes} = 512.00\ \mathrm{MiB}$。

再算一笔直击全模态系统痛点的显存账：对一台典型的 7B 级 GQA 模型，设 $L = 28, H_{\mathrm{kv}} = 4, d_h = 128, b_{\mathrm{elem}} = 2$，每新增 $1$ 步上下文占用 $2 \times 28 \times 4 \times 128 \times 2 = 57{,}344\ \mathrm{bytes} = 56.0\ \mathrm{KiB}$。输入一段 $5$ 分钟（$300\ \mathrm{s}$）音频时：

| 表征形态 | 序列帧率 | 5 分钟总步数 $S$ | 单路 KV 缓存显存（$\mathrm{MiB}$） | 相对纯文本倍数 |
|---|---|---|---|---|
| 对数梅尔谱 | $100\ \mathrm{Hz}$ | $30{,}000$ | $1640.62\ \mathrm{MiB}$ | $33.3\times$ |
| $25\ \mathrm{Hz}$ 音频 token | $25\ \mathrm{Hz}$ | $7{,}500$ | $410.16\ \mathrm{MiB}$ | $8.3\times$ |
| $12.5\ \mathrm{Hz}$ 低帧率 Codec | $12.5\ \mathrm{Hz}$ | $3{,}750$ | $205.08\ \mathrm{MiB}$ | $4.2\times$ |
| 纯文本口语转写 | 约 $3\ \mathrm{Hz}$ | $900$ | $49.22\ \mathrm{MiB}$ | $1.0\times$ |

这张表直观地把第 1 章的“速率鸿沟”、第 3 章的“$12.5\ \mathrm{Hz}$ 低帧率编解码器”与第 12 章的“显存瓶颈”连成了一条清晰的因果线。

![图90 因果掩码注意力矩阵与分组查询注意力（GQA）头共享机理](../figures/fig90_concept_causal_gqa.png)

读图 90 时，左右对照观察两件事：左图加性因果掩码 $M_{\mathrm{causal}}$ 下三角为 $0$（允许关注）、上三角被置为 $-\infty$（屏蔽未来）的严格时间因果结构；右图多条查询头箭线汇聚至少数共享 KV 缓存槽的压缩路径，将 KV 显存按比例缩小为 $H_{\mathrm{kv}} / H_q$。

**失效边界**：标准注意力计算量随序列长度呈 $O(S^2)$ 增长，KV 缓存随 $S$ 与并发路数 $B$ 线性增长。若未压缩音频帧率直接把长达数十分钟的 $100\ \mathrm{Hz}$ 梅尔帧输入全局自注意力，显存与首字延迟都会迅速突破单卡实时上限。

<a name="sec-0-2-5"></a>

### 0.2.5 一维旋转位置编码（RoPE）、三维时间对齐 TMRoPE 与锚点手算 0-2

观察式(0-12)可以发现：如果把输入序列中所有 token 的顺序任意打乱，注意力输出的对应行也只是随之置换，内部打分毫不受顺序影响。这种性质称为**置换等变性**。对于时间顺序决定一切的语音与视频，模型必须知道每帧所处的精确位置。

**一维旋转位置编码（RoPE）**不把位置向量粗暴地加到特征上，而是将偶数维向量 $\mathbf{x} \in \mathbb{R}^d$ 按相邻两维切分成 $d / 2$ 个二维子平面，在每个子平面 $j \in \{0, 1, \dots, d/2 - 1\}$ 内按角速度 $\theta_j = \mathrm{base}^{-2j/d}$（默认 $\mathrm{base} = 10000$）旋转角度 $m \theta_j$，其中 $m$ 是离散位置索引：

$$\begin{aligned}
\mathbf{R}(\phi) &= \begin{bmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{bmatrix},
\qquad \theta_j = \mathrm{base}^{-2j / d},\\
\bigl(\mathbf{R}_m \mathbf{x}\bigr)_{2j : 2j+1} &= \mathbf{R}(m \theta_j) \begin{bmatrix} x_{2j} \\ x_{2j+1} \end{bmatrix}
= \begin{bmatrix} x_{2j}\cos(m\theta_j) - x_{2j+1}\sin(m\theta_j) \\ x_{2j}\sin(m\theta_j) + x_{2j+1}\cos(m\theta_j) \end{bmatrix}.
\end{aligned}$$

RoPE 最核心的数学优雅在于：**对查询施加位置 $m$ 的旋转、对键施加位置 $n$ 的旋转，两者的内积只依赖于相对位移 $(n - m)$，与绝对位置 $m, n$ 无关**。下面通过直接展开 $2 \times 2$ 矩阵乘法给出零跳步证明。在单个子平面内记 $\alpha = m\theta_j$、$\beta = n\theta_j$：

$$\begin{aligned}
\mathbf{R}(\alpha)^\top \mathbf{R}(\beta)
&= \begin{bmatrix} \cos\alpha & \sin\alpha \\ -\sin\alpha & \cos\alpha \end{bmatrix}
   \begin{bmatrix} \cos\beta & -\sin\beta \\ \sin\beta & \cos\beta \end{bmatrix} \\
&= \begin{bmatrix}
\cos\alpha\cos\beta + \sin\alpha\sin\beta & -\cos\alpha\sin\beta + \sin\alpha\cos\beta \\
-\sin\alpha\cos\beta + \cos\alpha\sin\beta & \sin\alpha\sin\beta + \cos\alpha\cos\beta
\end{bmatrix} \\
&= \begin{bmatrix} \cos(\beta - \alpha) & -\sin(\beta - \alpha) \\ \sin(\beta - \alpha) & \cos(\beta - \alpha) \end{bmatrix}
= \mathbf{R}\bigl((n - m)\theta_j\bigr).
\end{aligned}\tag{0-14}$$

第二行到第三行逐项使用了两角差余弦公式 $\cos(\beta - \alpha) = \cos\alpha\cos\beta + \sin\alpha\sin\beta$ 与两角差正弦公式 $\sin(\beta - \alpha) = \sin\beta\cos\alpha - \cos\beta\sin\alpha$。

将全部 $d / 2$ 个子平面求和，便可得出 $\langle \mathbf{R}_m \mathbf{q}, \mathbf{R}_n \mathbf{k} \rangle = \sum_{j=0}^{d/2 - 1} \mathbf{q}^{(j)\top} \mathbf{R}\bigl((n - m)\theta_j\bigr) \mathbf{k}^{(j)}$，严格仅取决于相对滞后 $n - m$。

此外，由于 $\mathbf{R}(\phi)$ 是正交矩阵，旋转前后向量范数保持不变，即 $\|\mathbf{R}_m \mathbf{x}\|_2 = \|\mathbf{x}\|_2$。

**三维时间对齐多模态旋转编码（TMRoPE）与抽象物理时钟**

进入原生全模态模型（如第 4 章剖析的 Qwen-Omni 系列）后，单条 1D 位置序列遇到棘手矛盾：音频流按 $25\ \mathrm{Hz}$ 推进，视频流按 $2\ \mathrm{fps}$ 推进（每帧还包含空间高 $H$ 和宽 $W$ 二维网格），文本 token 则没有固定物理节拍。如果把它们简单拼成一条 1D 位置序号，画面中嘴唇张合的时刻与对应音频帧的相对距离就会随分辨率和语速剧烈漂移。

**3D 时间对齐旋转位置编码（TMRoPE）**把注意力头的 $d/2$ 对旋转通道拆分为时间（$T$）、高度（$H$）与宽度（$W$）三组独立子空间，并把时间轴 $T$ 绑定到统一的**抽象物理挂钟滴答** $\Delta_{\mathrm{tick}}$（例如每滴答 $40\ \mathrm{ms}$）：

$$\begin{aligned}
t_{\mathrm{stream}}[m] &= \operatorname{round}\!\left(\frac{m}{f_{\mathrm{stream}}} \cdot \frac{1000}{\Delta_{\mathrm{tick}}}\right),\\
\mathbf{p}_{\mathrm{text}}(i) &= (i,\, i,\, i), \qquad
\mathbf{p}_{\mathrm{aud}}(m) = \bigl(t_{\mathrm{aud}}[m],\, t_{\mathrm{aud}}[m],\, t_{\mathrm{aud}}[m]\bigr),\\
\mathbf{p}_{\mathrm{vid}}(m, r, c) &= \bigl(t_{\mathrm{vid}}[m],\, r,\, c\bigr).
\end{aligned}\tag{0-15}$$

检查式(0-15)的退化一致性：对纯文本输入，$(T, H, W)$ 三轴被赋予相同坐标 $(i, i, i)$，三组子空间的旋转角度退化为同一位置 $i$，因此 3D TMRoPE **无缝退化为标准 1D RoPE**，完整保留纯文本语言模型的原有能力。

再看音视频同步流：音频（$f_{\mathrm{aud}} = 25\ \mathrm{Hz}$）每步推进 $1$ 滴答（$40\ \mathrm{ms}$），视频（$f_{\mathrm{vid}} = 2\ \mathrm{fps}$）每帧前进 $500\ \mathrm{ms} = 12.5$ 滴答，两者在同一物理时刻的 $T$ 轴坐标差趋近于零，注意力头可直接靠相对时间差锁定唇音同步。

> **锚点手算 0-2：4D RoPE 相对位移不变性与 3D TMRoPE 统一时钟校验（对应 `E00-10`）**
>
> 1. **解析双平面手算**：取 $d = 4$，$\mathbf{q} = [1, 0, 1, 0]^\top$、$\mathbf{k} = [0, 1, 1, 0]^\top$，设两组角速度为 $\theta_0 = 1.0$、$\theta_1 = 0.1\ \mathrm{rad/step}$。先算相对位移 $n - m = 2$ 的解析内积：第 $0$ 平面 $[1, 0]\,\mathbf{R}(2.0)\,[0, 1]^\top = -\sin(2.0) = -0.909297$；第 $1$ 平面 $[1, 0]\,\mathbf{R}(0.2)\,[1, 0]^\top = \cos(0.2) = 0.980067$；两者相加得 $\mathbf{0.070769}$。无论取 $(m, n) = (1, 3)$ 还是平移至 $(5, 7)$，直接旋转后求点积均精确等于 $0.070769$。
> 2. **标准 `base=10000` 数值与 3D 时钟校验（`E00-10`）**：取 $\mathbf{a} = [1.0, 2.0, -1.0, 0.5]^\top$、$\mathbf{b} = [0.5, -1.5, 2.0, 1.0]^\top$，按 $\theta_0 = 1.0$、$\theta_1 = 10000^{-2/4} = 0.01$ 分别计算 $(m,n)=(0,3)$ 与 $(7,10)$ 的旋转内积，两者均为 $1.388447$，绝对偏差 $4.44 \times 10^{-16}$。再代入 $2.0\ \mathrm{s}$ 音视频流（$\Delta_{\mathrm{tick}} = 40\ \mathrm{ms}$）：$25\ \mathrm{Hz}$ 音频产生 $50$ 个滴答（$0, 1, \dots, 49$）；$2\ \mathrm{fps}$ 视频对应原始时刻 $0, 0.5, 1.0, 1.5\ \mathrm{s}$，换算为 $0, 12.5, 25.0, 37.5$ 滴答，经 IEEE 奇偶舍入（`np.round`）落于 `[0, 12, 25, 38]`。

![图4 RoPE 相对位移不变性验证与多帧率音频 KV 缓存增长对比](../figures/fig04_ch00_rope_kv_growth.png)

读图 4 时，左右对照两个核心现象：左图直观展示不同绝对位置对 $(m, n)$ 只要保持 $n - m$ 恒定，旋转内积曲线完全重合；右图对比 $100\ \mathrm{Hz}$ 梅尔、$25\ \mathrm{Hz}$ 编解码、$12.5\ \mathrm{Hz}$ 编解码与 $3\ \mathrm{Hz}$ 文本随音频时长增长的 KV 缓存斜率差异。

**失效边界**：当推理音频总时长远超预训练上下文窗口时，高频旋转分量绕圈数过大且未见过长距离组合相位，注意力权重会出现周期性幻觉与长程遗忘，需借助 YaRN/NTK 频率缩放或滑动窗口缓存（第 12 章）加以缓解。

---

<a name="sec-0-3"></a>

## 0.3 关卡 2a：离散化与量化数学（VQ-VAE、STE、RVQ 与 FSQ/LFQ）

通过关卡 1B 之后，我们已经能用卷积编码器把原始波形压缩成低帧率连续向量序列 $\mathbf{z}_{e,1}, \dots, \mathbf{z}_{e,T} \in \mathbb{R}^D$。但是，标准自回归语言模型输出的是有限词表上的离散符号概率，如果希望让语言模型像预测汉字或英文子词一样直接“预测并生成声音”，就必须把连续向量离散化为整数索引。本节构建第 3 章神经音频编解码器与语音 Tokenizer 的全部数学基础。

<a name="sec-0-3-1"></a>

### 0.3.1 向量量化（VQ-VAE）、直通估计器（STE）与 EMA 码本更新

**向量量化（Vector Quantization, VQ）**的核心想法十分朴素：预先维护一张包含 $K$ 个可学习原型向量的**码本（Codebook）** $\mathcal{E} = \{\mathbf{e}_1, \dots, \mathbf{e}_K\} \subset \mathbb{R}^D$。

每来一个编码器连续输出向量 $\mathbf{z}_e \in \mathbb{R}^D$，就在码本里寻找欧氏距离最近的原型向量 $\mathbf{e}_{k^*}$ 替换它，同时记录整数编号 $k^*$。在几何上，这等价于把高维空间划分成 $K$ 个沃罗诺伊（Voronoi）凸多面体单元，落入同一单元内的所有连续向量全部映射到同一个中心点。

这一操作在反向传播时立刻碰上一堵数学墙：最近邻索引 $k^* = \arg\min_k \|\mathbf{z}_e - \mathbf{e}_k\|_2^2$ 是一个分段常数阶梯函数。只要 $\mathbf{z}_e$ 没有恰好踩在两个单元的分界超平面上，对 $\mathbf{z}_e$ 做微小扰动不会改变最近邻编号 $k^*$，从而 $\frac{\partial \mathbf{z}_q}{\partial \mathbf{z}_e} = \mathbf{0}$ 几乎处处成立，解码器的重建误差梯度完全传不回编码器。

为了跨越不可微障碍，VQ-VAE 引入**直通估计器（Straight-Through Estimator, STE）**。定义“停止梯度”算子 $\operatorname{sg}[\cdot]$：在前向计算时它等于恒等映射 $\operatorname{sg}[\mathbf{u}] = \mathbf{u}$，在反向求导时其雅可比强制为零 $\partial \operatorname{sg}[\mathbf{u}] / \partial \mathbf{u} = \mathbf{0}$。借助这一技巧，量化输出与完整训练目标写作：

$$\begin{aligned}
k^* &= \arg\min_{k \in \{1, \dots, K\}} \|\mathbf{z}_e - \mathbf{e}_k\|_2^2,\\
\mathbf{z}_q &= \mathbf{z}_e + \operatorname{sg}\!\left[\mathbf{e}_{k^*} - \mathbf{z}_e\right],
\qquad \frac{\partial \mathbf{z}_q}{\partial \mathbf{z}_e} = \mathbf{I},\\
\mathcal{L}_{\mathrm{VQ}} &= \mathcal{L}_{\mathrm{rec}}\!\left(x, \hat{x}(\mathbf{z}_q)\right)
+ \bigl\|\operatorname{sg}[\mathbf{z}_e] - \mathbf{e}_{k^*}\bigr\|_2^2
+ \beta_{\mathrm{cmt}}\,\bigl\|\mathbf{z}_e - \operatorname{sg}[\mathbf{e}_{k^*}]\bigr\|_2^2.
\end{aligned}\tag{0-16}$$

逐项验证式(0-16)的前向与反向行为：

1. **前向传播**：$\mathbf{z}_q = \mathbf{z}_e + (\mathbf{e}_{k^*} - \mathbf{z}_e) = \mathbf{e}_{k^*}$，解码器收到的依然是严格离散的码本向量。
2. **反向传播（解码器到编码器）**：对 $\mathbf{z}_e$ 求导时 $\operatorname{sg}[\cdot]$ 项导数为零，只剩下 $\frac{\partial \mathbf{z}_q}{\partial \mathbf{z}_e} = \mathbf{I}$，于是链式法则把 $\frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_q}$ 原封不动地复制给编码器输出 $\mathbf{z}_e$。
3. **码本项与承诺项**：第二项 $\|\operatorname{sg}[\mathbf{z}_e] - \mathbf{e}_{k^*}\|_2^2$ 只对码本 $\mathbf{e}_{k^*}$ 产生梯度，把选中的码本中心拉向编码器输出；第三项 $\beta_{\mathrm{cmt}}\|\mathbf{z}_e - \operatorname{sg}[\mathbf{e}_{k^*}]\|_2^2$ 只对编码器产生梯度，约束编码器输出靠近对应码本而不至于无限发散（典型权重 $\beta_{\mathrm{cmt}} \approx 0.25$）。

检查退化极限：若编码器输出与码本中心完全重合（$\mathbf{z}_e = \mathbf{e}_{k^*}$），则后两项辅助损失同时归零，STE 梯度近似误差也随之消失。

**指数移动平均（EMA）更新与死码重启**

实践表明，直接用梯度下降更新码本项容易在批量较小或学习率不当时出现抖动，甚至导致大量码本向量长期无人选中而彻底失效，称为**码本坍缩（Codebook Collapse）**。神经音频编解码器普遍改用**指数移动平均（EMA）**按在线 $k$-均值方式更新码本。设衰减系数 $\gamma \in (0, 1)$（常见 $0.99$），当前小批量中落入第 $k$ 个码本的样本集合为 $S_k$、样本数为 $n_k = \lvert S_k\rvert$，拉普拉斯平滑常数为 $\varepsilon_{\mathrm{lap}}$：

$$\begin{aligned}
N_k^{(\mathrm{new})} &= \gamma N_k + (1 - \gamma)\, n_k, \qquad
\mathbf{m}_k^{(\mathrm{new})} = \gamma \mathbf{m}_k + (1 - \gamma) \sum_{i \in S_k} \mathbf{z}_{e, i},\\
\tilde{N}_k &= \frac{N_k^{(\mathrm{new})} + \varepsilon_{\mathrm{lap}}}{N_{\mathrm{tot}} + K \varepsilon_{\mathrm{lap}}} \cdot N_{\mathrm{tot}}, \qquad
\mathbf{e}_k^{(\mathrm{new})} = \frac{\mathbf{m}_k^{(\mathrm{new})}}{\tilde{N}_k},
\end{aligned}\tag{0-17}$$

其中 $N_{\mathrm{tot}} = \sum_{j=1}^K N_j^{(\mathrm{new})}$。平滑分母 $\tilde{N}_k$ 避免了某个冷门码本计数趋近于零时发生除零爆炸。进一步配合**死码重启（Dead-Code Reset）**机制：每当监控到某条码本的 EMA 使用计数 $N_k$ 低于阈值（如 $1.0$ 或 $2.0$）时，直接从当前训练批次的编码器特征中随机抽取一个活跃向量，叠加微小高斯扰动后覆写该死码，令其重新参与竞争。

<a name="sec-0-3-2"></a>

### 0.3.2 残差向量量化（RVQ）与残差能量单调收敛

单级向量量化面临严重的组合爆炸困境：若想用单张码本达到每帧 $40\ \mathrm{bit}$ 的高保真声学精度，码本大小需要达到 $K = 2^{40} \approx 1.1 \times 10^{12}$，在内存与搜索算力上完全不可行。

**残差向量量化（Residual Vector Quantization, RVQ）**采用“先粗画轮廓、再逐层补细节”的级联思想：串联 $Q$ 张规模适中（如 $V = 1024$，每级 $10\ \mathrm{bit}$）的独立码本。第 $1$ 级直接量化原始潜向量 $\mathbf{z}_e$；随后计算量化后残留的误差向量，交给第 $2$ 级专门量化；如此往复至第 $Q$ 级，最终把各级选出的码本向量相加作为总重建结果。按全书全局符号 `N3`（第 $q$ 层第 $k$ 个码本记为 $\mathbf{e}_{q, k}$）：

$$\begin{aligned}
\mathbf{r}_0 &= \mathbf{z}_e, \qquad
k_q = \arg\min_{k \in \{1, \dots, V_q\}} \bigl\|\mathbf{r}_{q-1} - \mathbf{e}_{q, k}\bigr\|_2^2,\\
\mathbf{r}_q &= \mathbf{r}_{q-1} - \mathbf{e}_{q, k_q}, \qquad
\hat{\mathbf{z}} = \sum_{q=1}^{Q} \mathbf{e}_{q, k_q} = \mathbf{z}_e - \mathbf{r}_Q.
\end{aligned}\tag{0-18}$$

将式(0-18)的每一级残差递推从 $q = 1$ 加到 $Q$，中间项 $\mathbf{r}_1, \dots, \mathbf{r}_{Q-1}$ 首尾相消，可得精确恒等式 $\mathbf{z}_e - \hat{\mathbf{z}} = \mathbf{r}_Q$。也就是说，总重建均方误差恰好等于末级残差向量的能量 $\|\mathbf{r}_Q\|_2^2$。

为什么级数 $Q$ 增加时重建信噪比能够稳定提高？我们来零跳步证明**最优质心下的残差能量单调递减定理**。假设第 $q$ 级码本中心按当前划分 $S_k$ 取精确均值质心 $\mathbf{e}_{q, k} = \frac{1}{\lvert S_k\rvert} \sum_{i \in S_k} \mathbf{r}_{q-1, i}$。在任意一个簇 $S_k$ 内展开残差能量和：

$$\begin{aligned}
\sum_{i \in S_k} \bigl\|\mathbf{r}_{q-1, i} - \mathbf{e}_{q, k}\bigr\|_2^2
&= \sum_{i \in S_k} \left(\|\mathbf{r}_{q-1, i}\|_2^2 - 2\,\mathbf{r}_{q-1, i}^\top \mathbf{e}_{q, k} + \|\mathbf{e}_{q, k}\|_2^2\right) \\
&= \sum_{i \in S_k} \|\mathbf{r}_{q-1, i}\|_2^2 - 2\left(\lvert S_k\rvert\,\mathbf{e}_{q, k}\right)^\top \mathbf{e}_{q, k} + \lvert S_k\rvert\,\|\mathbf{e}_{q, k}\|_2^2 \\
&= \sum_{i \in S_k} \|\mathbf{r}_{q-1, i}\|_2^2 - \lvert S_k\rvert\,\|\mathbf{e}_{q, k}\|_2^2
\le \sum_{i \in S_k} \|\mathbf{r}_{q-1, i}\|_2^2.
\end{aligned}$$

对全部 $k = 1, \dots, V_q$ 求和可见：只要至少存在一个非零质心 $\mathbf{e}_{q, k} \ne \mathbf{0}$，第 $q$ 级总残差能量就严格小于第 $q - 1$ 级，且每级带来的能量净减少量正好等于 $\sum_k \lvert S_k\rvert \|\mathbf{e}_{q, k}\|_2^2$。与此同时，由于大能量主成分已由前几级吸收，后续深层码本的边际信噪比收益呈自然递减，这也呼应了[入门前哨](00a_quickstart.md)实测的曲线规律。

工程上还常在训练时施加**量化器随机丢弃（Quantizer Dropout）**：对每个样本随机抽取截断深度 $Q_{\mathrm{drop}} \sim \operatorname{Uniform}\{1, \dots, Q\}$，只用前 $Q_{\mathrm{drop}}$ 层之和送入解码器计算重建损失。这一简单机制强迫第 $1$ 层独立承担最核心的语音语义与基频结构，既方便同一模型推理时按网络带宽动态切换码率，也为第 3 章的语义-声学分层蒸馏奠定了基础。

<a name="sec-0-3-3"></a>

### 0.3.3 有限标量量化（FSQ）、无查表量化（LFQ）与锚点手算 0-3

无论是 VQ 还是 RVQ，都必须维护显式码本权重矩阵，并调参平衡承诺损失、EMA 衰减与死码重启。能否彻底抛弃显式码本查找表，从几何上杜绝码本坍缩？**有限标量量化（Finite Scalar Quantization, FSQ）**给出了极其简洁的答案。

FSQ 先用线性层把高维潜特征投影到很低的维度 $d_{\mathrm{fsq}}$（通常仅 $5\text{–}8$ 维），然后对第 $j$ 个标量坐标单独设定离散刻度数 $L_j \ge 2$。记半宽 $h_j = (L_j - 1) / 2$，先用双曲正切 $\tanh$ 把坐标压入有界区间 $(-h_j, +h_j)$，**先加半宽 $h_j$ 平移至 $(0, L_j - 1)$ 再四舍五入**得到非负整数档位 $d_j$（反向传播仍借用 STE 保持梯度为 $1$），最后还原居中格点 $\tilde{u}_j = d_j - h_j$ 并利用**混合进制编码**压成单一 token 编号 $I$：

$$\begin{aligned}
h_j &= \frac{L_j - 1}{2}, \qquad
u_j = h_j \tanh(z_j),\\
d_j &= \operatorname{clip}\!\left(\operatorname{round}(u_j + h_j),\ 0,\ L_j - 1\right), \qquad
\tilde{u}_j = d_j - h_j,\\
\hat{u}_j &= u_j + \operatorname{sg}[\tilde{u}_j - u_j], \qquad
\hat{z}_j = \frac{\hat{u}_j}{h_j} \in [-1, 1],\\
I &= \sum_{j=1}^{d_{\mathrm{fsq}}} d_j \prod_{r = j+1}^{d_{\mathrm{fsq}}} L_r, \qquad
V_{\mathrm{FSQ}} = \prod_{j=1}^{d_{\mathrm{fsq}}} L_j.
\end{aligned}\tag{0-19}$$

注意式(0-19)必须**先平移 $+h_j$ 再取整**：当 $L_j$ 为偶数时（如 $L_j = 2$ 时 $h_j = 0.5$，$L_j = 4$ 时 $h_j = 1.5$），若先对 $u_j$ 直接取整再加 $h_j$，则 $L_j = 2$ 下 $u_j \in (-0.5, 0.5)$ 会全部坍缩为 $0$。

先平移再取整后，所有奇偶级数 $L_j \ge 2$ 均对称铺满 $L_j$ 个格点；当每维取 $L_j = 2$ 时，式(0-19)给出 $\hat{z}_j \in \{-1, +1\}$，严格退化为**无查表量化（Lookup-Free Quantization, LFQ）**，其 $d_{\mathrm{lfq}}$ 维隐式词表规模为 $V_{\mathrm{LFQ}} = 2^{d_{\mathrm{lfq}}}$，与 [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) 中的 `fsq_quantize` 及第 3 章式(3-15)完全一致。

FSQ 带来的工程优势非常突出：不需要存储庞大的码本嵌入矩阵，不需要承诺损失和 EMA 调参，而且隐式词表规模呈指数级膨胀。对照练习 `E00-12` 中的两个真实语音 Tokenizer 配置即可验证：

- **S3 Tokenizer 风格配置**：$d_{\mathrm{fsq}} = 8$，每维 $L_j = 3$ 档（$\{-1, 0, +1\}$），隐式词表 $V = 3^8 = 6561$。
- **NeuCodec 官方配置**：$d_{\mathrm{fsq}} = 8$，刻度向量 $[4, 4, 4, 4, 4, 4, 4, 4]$（简记 $[4]^8$），隐式词表 $V = 4^8 = 65{,}536$，每帧 $16\ \mathrm{bits}$、$50\ \mathrm{Hz}$ 下码率 $800.0\ \mathrm{bps}$，极值边界索引为 `neucodec_boundary_ids: [0, 65535]`。

![图91 向量量化 Voronoi 划分、多级 RVQ 残差逼近与 FSQ 超立方体格点几何对比](../figures/fig91_concept_rvq_fsq_geometry.png)

读图 91 时，对比三幅几何示意即可建立清晰的直觉：

- **左图（单级 VQ）**：不规则的 Voronoi 多面体切分平面；一旦某些中心漂离数据流形，对应单元即沦为死码。
- **中图（多级 RVQ）**：粗级码本先迈出大步抵近目标，细级残差码本以更小步长逐级螺旋收敛，把残差向量压缩至原点附近。
- **右图（FSQ/LFQ）**：所有离散点规则铺满有界超立方体格网，编码器直接用 $\tanh$ 铺满盒子内部，无需显式查找表即可获得接近 $100\%$ 的码本利用率。

> **锚点手算 0-3：2D 两级 RVQ 残差衰减与 3D FSQ 混合进制编码（对应 `E00-11` 与 `E00-12`）**
>
> **第一部分（精确零残差验证，`E00-11`）**：给定两帧二维特征 $\mathbf{z}^{(0)} = [1.2, -0.8]^\top$ 与 $\mathbf{z}^{(1)} = [-0.9, 1.1]^\top$，初始平均每维能量 $\mathrm{MSE}_0 = (1.44 + 0.64 + 0.81 + 1.21)/4 = 1.025$。第 $1$ 级码本 $\mathcal{C}_1 = \{[1.0, -1.0]^\top, [-1.0, 1.0]^\top\}$，第 $2$ 级码本 $\mathcal{C}_2 = \{[0.2, 0.2]^\top, [0.1, 0.1]^\top\}$。
>
> - **第 $1$ 级查找**：$\mathbf{z}^{(0)}$ 距 $\mathbf{e}_{1,0}$ 平方距离为 $0.2^2 + 0.2^2 = 0.08$（远小于距 $\mathbf{e}_{1,1}$ 的 $8.08$），故 $k_1^{(0)} = 0$，残差 $\mathbf{r}_1^{(0)} = [0.2, 0.2]^\top$；同理 $\mathbf{z}^{(1)}$ 选中 $k_1^{(1)} = 1$，残差 $\mathbf{r}_1^{(1)} = [0.1, 0.1]^\top$。第 $1$ 级后平均均方误差骤降至 $\mathrm{MSE}_1 = (0.08 + 0.02)/4 = 0.025$。
> - **第 $2$ 级查找**：$\mathbf{r}_1^{(0)}$ 精确命中 $\mathbf{e}_{2,0}$，$k_2^{(0)} = 0$；$\mathbf{r}_1^{(1)}$ 精确命中 $\mathbf{e}_{2,1}$，$k_2^{(1)} = 1$。两帧索引分别为 $(0, 0)$ 与 $(1, 1)$，末级 $\mathrm{MSE}_2 = 0.0$。
>
> **第二部分（非零残差 SNR 增幅核对）**：把目标换成 $\mathbf{z} = [1.3, -0.7]^\top$（$\|\mathbf{z}\|_2^2 = 2.18$），第 $2$ 级码本取 $\mathcal{C}_2' = \{[0.25, 0.25]^\top, [-0.25, -0.25]^\top\}$。第 $1$ 级残差 $\mathbf{r}_1 = [0.3, 0.3]^\top$，能量 $0.18$，信噪比 $\mathrm{SNR}_1 = 10\log_{10}(2.18 / 0.18) = 10.83\ \mathrm{dB}$；第 $2$ 级后残差 $\mathbf{r}_2 = [0.05, 0.05]^\top$，能量仅 $0.005$，信噪比跃升至 $\mathrm{SNR}_2 = 10\log_{10}(2.18 / 0.005) = 26.39\ \mathrm{dB}$（仅增 $1$ 比特即获 $+15.56\ \mathrm{dB}$ 增益）。
>
> **第三部分（3D FSQ 混合进制索引，`E00-12`）**：设 $L = [3, 3, 3]$，半宽全为 $h_j = 1$，总词表 $V = 27$，混合进制步长向量为 $[3 \times 3,\ 3,\ 1] = [9, 3, 1]$。
>
> - 输入 $[0.0, 0.0, 0.0]^\top$：经 $u_j = \tanh(0) = 0$，先平移 $+1$ 再取整得数码 $(1, 1, 1)$（对应 $\tilde{\mathbf{u}} = [0, 0, 0]^\top$），token 编号 $I = 1 \times 9 + 1 \times 3 + 1 \times 1 = \mathbf{13}$。
> - 输入 $[5.0, 5.0, 5.0]^\top$：经 $u_j = \tanh(5) \approx 0.9999$，先平移 $+1$ 得 $1.9999$ 再取整得数码 $(2, 2, 2)$（对应 $\tilde{\mathbf{u}} = [1, 1, 1]^\top$），token 编号 $I = 2 \times 9 + 2 \times 3 + 2 \times 1 = \mathbf{26}$。

**失效边界**：当采用高维单层 VQ 且批量特征分布极度偏斜时，若不配置死码重启或改用 FSQ，超过半数码本会在前数千步训练中彻底死去；反过来，FSQ 若将隐式维度 $d_{\mathrm{fsq}}$ 设得过高而下游语言模型词表无法容纳全部 $V_{\mathrm{FSQ}}$ 个组合，则仍需拆分成多流并行输出。

---

<a name="sec-0-4"></a>

## 0.4 关卡 2b（上）：序列对齐与多流自回归因子分解（CTC 与 Delay Pattern）

有了离散符号序列之后，音频语言模型面临两类核心序列建模难题：第一类是**跨长度单调对齐**——声学编码器每秒吐出 $50$ 帧，而对应文本只有 $4$ 个词，我们并不知道每个字精确始于哪一帧、终于哪一帧；第二类是**二维多流展开**——RVQ 每帧同时产出 $Q$ 层码本，如何把这张 $(T, Q)$ 二维网格放进一维自回归主干中兼顾音质与延迟？本节逐一拆解这两套核心数学工具。

<a name="sec-0-4-1"></a>

### 0.4.1 连接主义时序分类（CTC）：空白折叠、前向-后向动态规划与前缀束搜索

在没有逐帧人工切分时间戳的语音识别语料上训练声学模型时，输入序列长度为 $T$ 帧，目标文本序列 $\mathbf{y} = (y_1, \dots, y_U)$ 长度满足 $U \le T$。**连接主义时序分类（Connectionist Temporal Classification, CTC）**在原始字符表 $\mathcal{V}$ 中额外引入一个特殊的**空白符号（blank）** $\varnothing$，扩充词表为 $\mathcal{V}' = \mathcal{V} \cup \{\varnothing\}$。

模型在每个时间步 $t \in \{1, \dots, T\}$ 独立输出 $\mathcal{V}'$ 上的概率分布 $p_{t, k}$。一条长度为 $T$ 的逐帧符号路径 $\boldsymbol{\pi} = (\pi_1, \dots, \pi_T) \in (\mathcal{V}')^T$ 通过**折叠映射（Collapsing Map）** $\mathcal{B}$ 规约为文本标签，规则严格分两步执行：

1. **第一步（合并连续重复符号）**：把路径中紧邻的相同符号压成一个；
2. **第二步（删除全部空白符 $\varnothing$）**：去掉所有 $\varnothing$，剩下即为最终文本。

为什么要专门设置 $\varnothing$，而不是只做“合并重复”？因为人类语言里存在连续相同的字母或音节（如英文 `"apple"` 中的 `"pp"` 或 `"aa"`）。借助 $\varnothing$ 作为分隔符，两步规则就能准确区分单字母与叠字母：

- $\mathcal{B}(\mathrm{a}, \mathrm{a}, \varnothing) = \mathcal{B}_{\text{del}}(\mathrm{a}, \varnothing) = \text{``a''}$；
- $\mathcal{B}(\mathrm{a}, \varnothing, \mathrm{a}) = \mathcal{B}_{\text{del}}(\mathrm{a}, \varnothing, \mathrm{a}) = \text{``aa''}$。

由于多条不同对齐路径都可能折叠成同一目标 $\mathbf{y}$，CTC 定义目标序列的边缘似然为**所有合法路径概率之和**（在给定声学特征 $\mathbf{X}$ 条件下假设各帧条件独立）：

$$\begin{aligned}
P(\boldsymbol{\pi} \mid \mathbf{X}) &= \prod_{t=1}^{T} p_{t, \pi_t}, \qquad
P(\mathbf{y} \mid \mathbf{X}) = \sum_{\boldsymbol{\pi} \in \mathcal{B}^{-1}(\mathbf{y})} P(\boldsymbol{\pi} \mid \mathbf{X}),\\
\mathcal{L}_{\mathrm{CTC}}(\mathbf{X}, \mathbf{y}) &= -\ln P(\mathbf{y} \mid \mathbf{X}).
\end{aligned}\tag{0-20}$$

直接枚举 $\mathcal{B}^{-1}(\mathbf{y})$ 的路径数随 $T$ 呈指数爆炸，必须改用**前向-后向动态规划（Forward-Backward DP）**在 $O(T U)$ 时间内精确求和。先把目标序列 $\mathbf{y}$ 的首尾与每两个字符之间都插入空白符，构成长度为 $S' = 2U + 1$ 的**扩展标签序列** $\mathbf{y}' = (\varnothing, y_1, \varnothing, y_2, \dots, y_U, \varnothing)$，下标 $s \in \{1, \dots, S'\}$。

定义**前向变量** $\alpha_t(s)$ 为前 $t$ 帧所有前缀路径中、恰好停在扩展状态 $s$ 的概率总和；定义**后向变量** $\beta_t(s)$ 为从状态 $s$ 出发、走完剩余 $t + 1 \dots T$ 帧并合法结束的概率总和（不含 $t$ 时刻自身发射概率 $p_{t, y'_s}$）。仔细检查转移规则：在 $t$ 时刻要到达状态 $s$，上一时刻 $t - 1$ 必然来自以下三种前驱之一：

1. 停留在原状态 $s$（重复发射相同字符或连续空白）；
2. 前进一步，从 $s - 1$ 转移至 $s$（例如从空白进入字符，或从字符进入空白）；
3. **跨过空白符跳两步**，从 $s - 2$ 直接跳至 $s$——但此跳转**仅在 $y'_s \ne \varnothing$ 且 $y'_s \ne y'_{s-2}$ 时允许**。若 $y'_s = \varnothing$ 则不可跳过真实字符；若 $y'_s = y'_{s-2}$（叠字母如 `"aa"`），则两字符之间必须至少留一帧 $\varnothing$ 隔开，因此也不允许跳过。

写齐边界初始化、前后向递推以及精确的 logits 梯度：

$$\begin{aligned}
\alpha_1(1) &= p_{1, \varnothing}, \qquad \alpha_1(2) = p_{1, y_1}, \qquad \alpha_1(s) = 0 \ \ (s > 2),\\
\alpha_t(s) &= \begin{cases}
\bigl(\alpha_{t-1}(s) + \alpha_{t-1}(s-1)\bigr)\, p_{t, y'_s}, & \text{if } y'_s = \varnothing \text{ or } y'_s = y'_{s-2}, \\[4pt]
\bigl(\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + \alpha_{t-1}(s-2)\bigr)\, p_{t, y'_s}, & \text{otherwise},
\end{cases}\\
P(\mathbf{y} \mid \mathbf{X}) &= \alpha_T(S') + \alpha_T(S' - 1),\\
\beta_T(S') &= 1, \qquad \beta_T(S' - 1) = 1, \qquad \beta_T(s) = 0 \ \ (s < S' - 1),\\
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t, k}} &= p_{t, k} - \frac{1}{P(\mathbf{y} \mid \mathbf{X})} \sum_{s:\, y'_s = k} \alpha_t(s)\,\beta_t(s).
\end{aligned}\tag{0-21}$$

对式(0-21)的梯度给出零跳步推导。由于经过时刻 $t$ 状态 $s$ 的所有合法完整路径总概率恰为 $\alpha_t(s)\,\beta_t(s)$，于是 $P(\mathbf{y} \mid \mathbf{X}) = \sum_{s=1}^{S'} \alpha_t(s)\,\beta_t(s)$。

其中仅当 $y'_s = k$ 时该项包含因子 $p_{t, k}$ 的一次幂，因此对概率求偏导得 $\frac{\partial P}{\partial p_{t, k}} = \frac{1}{p_{t, k}} \sum_{s: y'_s = k} \alpha_t(s)\,\beta_t(s)$。

再结合 Softmax 雅可比矩阵 $\frac{\partial p_{t, j}}{\partial z_{t, k}} = p_{t, j}(\delta_{j k} - p_{t, k})$，套用链式法则对 $\mathcal{L}_{\mathrm{CTC}} = -\ln P$ 求偏导：

$$\begin{aligned}
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t, k}}
&= -\frac{1}{P} \sum_{j} \frac{\partial P}{\partial p_{t, j}}\, p_{t, j}(\delta_{j k} - p_{t, k}) \\
&= -\frac{1}{P} \left(\sum_{s:\, y'_s = k} \alpha_t(s)\beta_t(s) - p_{t, k} \sum_{s=1}^{S'} \alpha_t(s)\beta_t(s)\right)
= p_{t, k} - \frac{1}{P} \sum_{s:\, y'_s = k} \alpha_t(s)\beta_t(s).
\end{aligned}$$

这一结果与交叉熵梯度 $p_{t, k} - y_{t, k}$ 形式完全呼应：第二项正是给定整句标签时、第 $t$ 帧处于字符 $k$ 的**后验软对齐概率**。工程实现中，所有乘法与加法均在对数空间借助式(0-6)的 $\operatorname{LSE}$ 完成（如 [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) 中的 `ctc_forward_logprob`），防止长语音连乘导致浮点下溢为零。

**贪心解码为何会出错与前缀束搜索直觉**

推理阶段最省事的做法是**贪心解码**：每帧取 $\hat{\pi}_t = \arg\max_k p_{t, k}$ 后再折叠。但它找的是“单条最大概率路径 $\arg\max_{\boldsymbol{\pi}} P(\boldsymbol{\pi} \mid \mathbf{X})$”，而不是“边缘总概率最大的文本 $\arg\max_{\mathbf{y}} \sum_{\boldsymbol{\pi} \in \mathcal{B}^{-1}(\mathbf{y})} P(\boldsymbol{\pi} \mid \mathbf{X})$”。

举一个极简反例：设两帧模型对词表 $\{\varnothing, \mathrm{a}\}$ 的输出均为 $[0.55, 0.45]$。单条概率最高的路径是 $(\varnothing, \varnothing)$，概率为 $0.55^2 = 0.3025$，贪心解码输出空串。

然而，折叠为 `"a"` 的三条路径 $(\varnothing, \mathrm{a})$、$(\mathrm{a}, \varnothing)$ 与 $(\mathrm{a}, \mathrm{a})$ 概率之和高达 $0.2475 + 0.2475 + 0.2025 = \mathbf{0.6975}$，超过空串的两倍。

**前缀束搜索（Prefix Beam Search）**正是为解决这一失配而设计：在每一步为每个候选文本前缀 $\ell$ 分别维护以空白结尾的概率 $P_{\mathrm{blank}}(\ell, t)$ 与以非空白结尾的概率 $P_{\mathrm{nonblank}}(\ell, t)$，把折叠到同一前缀的多条路径概率即时合并后再按束宽截断。

> **锚点手算 0-4：3 帧 CTC 精确前向 DP 与暴力枚举验证（对应 `E00-13`，精确等于 `0.8`）**
>
> 取词表 $\{\varnothing, \mathrm{a}\}$（索引 $0 = \varnothing$、$1 = \mathrm{a}$），目标文本 $\mathbf{y} = (\mathrm{a})$，扩展状态 $\mathbf{y}' = (\varnothing, \mathrm{a}, \varnothing)$（长度 $S' = 3$）。三帧概率矩阵与练习 `E00-13` 完全一致：$P_1 = [0.5, 0.5]$、$P_2 = [0.4, 0.6]$、$P_3 = [0.7, 0.3]$。
>
> **方法一（穷举全部 $2^3 = 8$ 条路径）**：
>
> - 折叠为**空串**的路径（$1$ 条）：$(\varnothing, \varnothing, \varnothing) = 0.5 \times 0.4 \times 0.7 = 0.140$；
> - 折叠为 **`"aa"`** 的路径（$1$ 条，必须剔除）：$(\mathrm{a}, \varnothing, \mathrm{a}) = 0.5 \times 0.4 \times 0.3 = 0.060$；
> - 折叠为 **`"a"`** 的合法路径（$6$ 条）：$(\mathrm{a}, \varnothing, \varnothing) = 0.140$、$(\varnothing, \mathrm{a}, \varnothing) = 0.210$、$(\varnothing, \varnothing, \mathrm{a}) = 0.060$、$(\mathrm{a}, \mathrm{a}, \varnothing) = 0.210$、$(\varnothing, \mathrm{a}, \mathrm{a}) = 0.090$、$(\mathrm{a}, \mathrm{a}, \mathrm{a}) = 0.090$。
> - 精确求和：$0.140 + 0.210 + 0.060 + 0.210 + 0.090 + 0.090 = \mathbf{0.800}$（也可由补集直接核验 $1 - 0.140 - 0.060 = \mathbf{0.800}$）。
>
> **方法二（按式(0-21)逐帧填前向 DP 表）**：
>
> | 时间帧 $t$ | $\alpha_t(1)$（状态 $\varnothing$） | $\alpha_t(2)$（状态 $\mathrm{a}$） | $\alpha_t(3)$（状态 $\varnothing$） |
> |---|---|---|---|
> | $t = 1$ | $0.500$ | $0.500$ | $0.000$ |
> | $t = 2$ | $0.5 \times 0.4 = 0.200$ | $(0.5 + 0.5) \times 0.6 = 0.600$ | $(0.5 + 0.0) \times 0.4 = 0.200$ |
> | $t = 3$ | $0.2 \times 0.7 = 0.140$ | $(0.2 + 0.6) \times 0.3 = 0.240$ | $(0.6 + 0.2) \times 0.7 = 0.560$ |
>
> 终止求和：$P(\mathrm{a} \mid \mathbf{X}) = \alpha_3(2) + \alpha_3(3) = 0.240 + 0.560 = \mathbf{0.800}$，与暴力枚举及 `E00-13` 输出 `0.8` 严格一致，对应损失 $\mathcal{L}_{\mathrm{CTC}} = -\ln 0.8 \approx 0.223144\ \mathrm{nats}$。请特别留意 $s = 3$ 状态对应 $\varnothing$，因此 $t = 2, 3$ 时不允许从 $s = 1$ 跳过 $s = 2$；若误加跳过项，错误路径 $(\varnothing, \varnothing, \varnothing)$ 就会混入结果。

**失效边界**：CTC 假设输出与输入之间严格单调对齐且 $U \le T$，同时假设帧间条件独立。因此它天然适用于语音识别，但无法直接处理词序大幅重排的同声传译（需交叉注意力或解码器自回归，第 5 章），也难以单独建模强语言上下文约束。

<a name="sec-0-4-2"></a>

### 0.4.2 多流自回归因子分解与延迟模式（Delay Pattern）

现在转向语音与通用音频的**多码本自回归生成**。经过 §0.3.2 的 $Q$ 级 RVQ 离散化后，一段长度为 $T$ 帧的音频变成了一张二维整数矩阵 $\mathbf{A} = \{a_{t, q}\}_{t=0..T-1,\, q=1..Q}$。按概率链式法则，联合分布 $P(\mathbf{A})$ 可以按不同展开顺序进行精确或近似因子分解，不同展开方式直接决定了模型算力、音质连贯度与流式首包延迟。

在音频大模型发展史上，形成了四种最具代表性的多流因子分解范式（第 4 章将剖析其对应旗舰架构，此处先打牢统一数学表达）：

$$\begin{aligned}
P_{\mathrm{flat}}(\mathbf{A}) &= \prod_{t=0}^{T-1} \prod_{q=1}^{Q} P\!\left(a_{t, q} \mid \mathbf{a}_{<t, :},\, a_{t, <q}\right),\\
P_{\mathrm{par}}(\mathbf{A}) &= \prod_{t=0}^{T-1} \prod_{q=1}^{Q} P\!\left(a_{t, q} \mid \mathbf{a}_{<t, :}\right),\\
P_{\mathrm{delay}}(\mathbf{A}) &= \prod_{s=0}^{T + Q - 2} \prod_{q=1}^{Q} P\!\left(a_{s - \Delta_q,\, q} \mid \bigl\{a_{s' - \Delta_{q'},\, q'} : s' < s\bigr\}\right), \qquad \Delta_q = q - 1,\\
P_{\mathrm{RQ}}(\mathbf{A}) &= \prod_{t=0}^{T-1} \prod_{q=1}^{Q} P_{\mathrm{depth}}\!\left(a_{t, q} \mid \mathbf{h}_t(\mathbf{a}_{<t, :}),\, a_{t, <q}\right).
\end{aligned}\tag{0-22}$$

式(0-22)的四行公式看似相近，工程后果却截然不同，对照下表一眼看清四者的取舍：

| 因子分解范式 | 主干前向步数 | 注意力复杂度 | 帧内粗到细依赖 $a_{t, q} \mid a_{t, <q}$ | 额外流式延迟 | 典型痛点或优势 |
|---|---|---|---|---|---|
| **展平（Flattened）** | $Q T$ | $O(Q^2 T^2)$ | 完整保留 | $0$ | 序列拉长 $Q$ 倍，KV 缓存与延迟激增 |
| **全并行（Parallel）** | $T$ | $O(T^2)$ | **丢失**（同帧假设独立） | $0$ | 速度快，但同帧残差码本冲突导致金属杂音 |
| **延迟模式（Delay Pattern）** | $T + Q - 1$ | $O\bigl((T+Q)^2\bigr)$ | **完整保留**（借时间错位） | $(Q - 1) / f_r$ | 仅多走 $Q - 1$ 步就恢复帧内粗到细条件链 |
| **分层时序-深度（RQ / Depth）** | 主干 $T$ + 轻量深度 $Q T$ | 主干 $O(T^2)$ | **完整保留**（靠轻量深度头） | $0$ | 主干短且零额外错位延迟，需独立深度模块 |

重点审视第三行**延迟模式（Delay Pattern）**的精巧构造（对应 MusicGen 及练习 `E00-14`）：第 $q$ 层码本（$q = 1, \dots, Q$，代码 $0$-起始记为 $0, \dots, Q - 1$）相对第 $1$ 层整体向后平移 $\Delta_q = q - 1$ 步。于是当主干走到第 $s$ 个宏观步时，同时预测的是斜对角线上的一组 token $(a_{s, 1},\, a_{s-1, 2},\, \dots,\, a_{s - Q + 1, Q})$。

检查为什么这样就能兼得“低步数”与“帧内依赖”：当主干在步 $s = t + q - 1$ 预测第 $t$ 帧的第 $q$ 层码本 $a_{t, q}$ 时，同一帧的更粗码本 $a_{t, 1}, \dots, a_{t, q-1}$ 早在步 $t, \dots, t + q - 2$ 就已经生成并写进了历史上下文。以练习 `E00-14`（$T = 4$ 帧、$Q = 4$ 层码本）为例，总步数为 $4 + 4 - 1 = 7$ 步（用 `-1` 表示尚未开始或已结束的填充槽）：

- **第 $0$ 步**：各码本对应源帧号依次为 $0, -1, -1, -1$（只启动最粗的第 $1$ 层）；
- **第 $1$ 步**：源帧号 $1, 0, -1, -1$（第 $2$ 层在看到第 $0$ 帧第 $1$ 层后开始生成）；
- **第 $3$ 步**（满流稳态）：源帧号 $3, 2, 1, 0$（四层同时活跃，此时第 $0$ 帧的四层码本全部齐备，可送入因果声码器输出首包音频）；
- **第 $6$ 步**（收尾）：源帧号 $-1, -1, -1, 3$。

验证两个退化极限：当 $Q = 1$ 或所有延迟偏移设为 $\Delta_q = 0$ 时，总步数 $T + 0 = T$，延迟模式退化为全并行模式。同时也能直接读出它的代价：要集齐第 $0$ 帧全部 $Q$ 层码本，流式系统必须多等 $Q - 1$ 个步长，即 $\Delta L_{\mathrm{delay}} = (Q - 1) / f_r$。

在 $12.5\ \mathrm{Hz}$（每帧 $80\ \mathrm{ms}$）且 $Q = 8$ 时，如果全部做阶梯延迟会增加 $7 \times 80 = 560\ \mathrm{ms}$ 等待。因此第 4 章和第 9 章的实时全双工模型常把语义-声学延迟压到 $\Delta = 1$，或改用零延迟的 Depth Transformer。

**失效边界**：若在未启用延迟模式也未启用深度 Transformer 的纯并行解码器上，直接增大残差级数 $Q$ 并独立采样各层，同帧多级码本会各自抽中互不兼容的分支，重建语音迅速出现颤抖与高频爆音。

---

<a name="sec-0-5"></a>

## 0.5 关卡 2b（下）：连续生成基础（OT-CFM 流匹配、Euler 积分与 CFG）

离散自回归擅长建模语义结构与粗粒度韵律，但要把粗 token、文本音素或提示词还原成高保真连续梅尔谱与波形潜变量（第 3 章声码器、第 6 章流匹配语音合成、第 8 章音乐与音效生成），现代音频系统广泛采用**条件流匹配（Conditional Flow Matching, CFM）**。本节用大一常微分方程和初等期望讲透最优传输流匹配（OT-CFM）、数值积分与无分类器引导，不提前引入任何随机微分方程或关卡 3 扩散理论。

<a name="sec-0-5-1"></a>

### 0.5.1 概率流、连续性方程与最优传输条件流匹配（OT-CFM）

设想我们手头有一团简单的标准高斯噪声粒子 $\mathbf{x}_0 \sim p_0 = \mathcal{N}(\mathbf{0}, \mathbf{I})$，希望把这团粒子在连续**流时间** $\tau \in [0, 1]$（全局符号 `N2`，与离散 token 步 $t$ 严格区分）内平滑地搬运到目标声学数据分布 $\mathbf{x}_1 \sim p_1 = p_{\mathrm{data}}$。

如果为空间中的每个位置 $\mathbf{x}$ 和时刻 $\tau$ 指定一个确定性速度向量 $\mathbf{v}_\tau(\mathbf{x})$，粒子就会沿着常微分方程（ODE）轨迹流动。就像不可压缩流体满足质量守恒一样，概率密度 $p_\tau(\mathbf{x})$ 随流时间 $\tau$ 的演化必须满足**连续性方程**（某微元体积内概率密度的增加率，等于流入该体积的概率通量净值）。

然而，给定复杂语音数据分布 $p_1$ 时，全局边缘速度场 $\mathbf{v}_\tau(\mathbf{x})$ 并没有显式闭式解。**最优传输条件流匹配（OT-CFM）**的核心思路在于：如果我们**先固定一对起点噪声 $\mathbf{x}_0$ 与终点真实样本 $\mathbf{x}_1$**，两点之间最直、最省功的路径就是一条匀速直线。写出概率流 ODE、连续性方程与 OT 直线条件路径：

$$\begin{aligned}
\frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} &= \mathbf{v}_\tau(\mathbf{x}_\tau), \qquad
\frac{\partial p_\tau(\mathbf{x})}{\partial \tau} + \nabla_{\mathbf{x}} \cdot \bigl(p_\tau(\mathbf{x})\,\mathbf{v}_\tau(\mathbf{x})\bigr) = 0,\\
\mathbf{x}_\tau &= (1 - \tau)\,\mathbf{x}_0 + \tau\,\mathbf{x}_1, \qquad
\mathbf{u}_\tau(\mathbf{x}_\tau \mid \mathbf{x}_0, \mathbf{x}_1) = \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} = \mathbf{x}_1 - \mathbf{x}_0.
\end{aligned}\tag{0-23}$$

检验式(0-23)的两端退化边界：在 $\tau = 0$ 时 $\mathbf{x}_0 = 1\cdot\mathbf{x}_0 + 0\cdot\mathbf{x}_1 = \mathbf{x}_0$（纯噪声）；在 $\tau = 1$ 时 $\mathbf{x}_1 = 0\cdot\mathbf{x}_0 + 1\cdot\mathbf{x}_1 = \mathbf{x}_1$（真实声学样本）；在整个区间 $\tau \in [0, 1]$ 上条件速度恒为常向量 $\mathbf{x}_1 - \mathbf{x}_0$，加速度为零。

关键问题来了：我们真正想拟合的是未知边缘速度场 $\mathbf{v}_\tau(\mathbf{x})$，但训练时手里只有单对样本的条件速度 $\mathbf{u}_\tau = \mathbf{x}_1 - \mathbf{x}_0$。为什么直接用神经网络 $\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)$ 去回归 $\mathbf{x}_1 - \mathbf{x}_0$，就能无偏学出边缘速度场 $\mathbf{v}_\tau(\mathbf{x})$？

下面给出零跳步的**梯度等价定理证明**。定义理想的边缘流匹配损失 $\mathcal{L}_{\mathrm{FM}}(\theta) = \mathbb{E}_{\tau, \mathbf{x}_\tau}[\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \mathbf{v}_\tau(\mathbf{x}_\tau)\|_2^2]$。

同时定义可计算的条件流匹配损失 $\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{\tau, \mathbf{x}_0, \mathbf{x}_1}[\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \mathbf{u}_\tau\|_2^2]$。

在流匹配构造下，边缘速度正是给定当前点 $\mathbf{x}_\tau = \mathbf{x}$ 时所有穿过该点的条件速度之条件期望，即 $\mathbf{v}_\tau(\mathbf{x}) = \mathbb{E}[\mathbf{u}_\tau \mid \mathbf{x}_\tau = \mathbf{x}]$。将两个二次范数逐项展开：

$$\begin{aligned}
\mathcal{L}_{\mathrm{FM}}(\theta)
&= \mathbb{E}_{\tau, \mathbf{x}_\tau}\!\left[\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)\|_2^2\right]
- 2\,\mathbb{E}_{\tau, \mathbf{x}_\tau}\!\left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)^\top \mathbf{v}_\tau(\mathbf{x}_\tau)\right] + C_1,\\
\mathcal{L}_{\mathrm{CFM}}(\theta)
&= \mathbb{E}_{\tau, \mathbf{x}_0, \mathbf{x}_1}\!\left[\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)\|_2^2\right]
- 2\,\mathbb{E}_{\tau, \mathbf{x}_0, \mathbf{x}_1}\!\left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)^\top \mathbf{u}_\tau\right] + C_2,
\end{aligned}$$

其中 $C_1 = \mathbb{E}[\|\mathbf{v}_\tau\|_2^2]$ 与 $C_2 = \mathbb{E}[\|\mathbf{u}_\tau\|_2^2]$ 均不依赖网络参数 $\theta$。对 $\mathcal{L}_{\mathrm{CFM}}$ 的交叉项套用**重期望公式**（先按 $\mathbf{x}_\tau$ 分层取条件期望，再对 $\mathbf{x}_\tau$ 取期望）：

$$\begin{aligned}
\mathbb{E}_{\mathbf{x}_0, \mathbf{x}_1}\!\left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)^\top \mathbf{u}_\tau\right]
&= \mathbb{E}_{\mathbf{x}_\tau}\!\Bigl[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)^\top \,\mathbb{E}\!\left[\mathbf{u}_\tau \mid \mathbf{x}_\tau\right]\Bigr]
= \mathbb{E}_{\mathbf{x}_\tau}\!\left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)^\top \mathbf{v}_\tau(\mathbf{x}_\tau)\right].
\end{aligned}$$

两式相减可见 $\mathcal{L}_{\mathrm{CFM}}(\theta) - \mathcal{L}_{\mathrm{FM}}(\theta) = C_2 - C_1$ 是一个与 $\theta$ 无关的常数，因此对参数 $\theta$ 求梯度严格相等：

$$\begin{aligned}
\nabla_\theta \mathcal{L}_{\mathrm{FM}}(\theta)
&= \nabla_\theta \mathcal{L}_{\mathrm{CFM}}(\theta)
= \nabla_\theta\, \mathbb{E}_{\tau \sim \mathcal{U}(0,1),\,\mathbf{x}_0 \sim p_0,\,\mathbf{x}_1 \sim p_1}\!\Bigl[\bigl\|\mathbf{v}_\theta\bigl((1-\tau)\mathbf{x}_0 + \tau\mathbf{x}_1,\ \tau\bigr) - (\mathbf{x}_1 - \mathbf{x}_0)\bigr\|_2^2\Bigr].
\end{aligned}\tag{0-24}$$

这一证明解释了为什么 OT-CFM 训练代码简洁到只有三行：随机采 $\tau \in [0, 1]$，线性插值出 $\mathbf{x}_\tau$，用均方误差拟合目标向量 $\mathbf{x}_1 - \mathbf{x}_0$ 即可。

![图92 OT-CFM 直线传输轨迹与弯曲扩散路径的几何对比](../figures/fig92_concept_otcfm_vs_diffusion.png)

读图 92 时，把握一条核心几何直觉：传统曲折扩散轨迹在采样中途需要反复转向，若数值积分步长稍大就会偏离流形；而 OT-CFM 在条件层面构造匀速直线，使得边缘流场也大幅拉直，因此在极少步数（$4\text{–}16$ 步）下依然能保持低截断误差。

<a name="sec-0-5-2"></a>

### 0.5.2 Euler 与中点（Midpoint）ODE 积分器与无分类器引导（CFG）

推理生成时，我们先采一个初始高斯噪声 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，再把区间 $[0, 1]$ 均分为 $N$ 步（步长 $\Delta\tau = 1 / N$），用常微分方程数值积分器把 $\mathbf{x}_0$ 推进到 $\mathbf{x}_1$。音频流匹配最常用的两类显式求解器是**前向欧拉法（Euler）**与**中点法（Midpoint / RK2）**：

$$\begin{aligned}
\text{Euler:}\quad \mathbf{x}_{\tau + \Delta\tau} &= \mathbf{x}_\tau + \Delta\tau\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau),\\
\text{Midpoint:}\quad \mathbf{x}_{\tau + \Delta\tau / 2} &= \mathbf{x}_\tau + \frac{\Delta\tau}{2}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau), \qquad
\mathbf{x}_{\tau + \Delta\tau} = \mathbf{x}_\tau + \Delta\tau\,\mathbf{v}_\theta\!\left(\mathbf{x}_{\tau + \Delta\tau / 2},\ \tau + \frac{\Delta\tau}{2}\right).
\end{aligned}\tag{0-25}$$

按泰勒展开评估精度与计算开销：Euler 法每步仅需 $1$ 次网络前向评估（$1\ \mathrm{NFE}$），全局截断误差为 $O(\Delta\tau)$；若轨迹是精确常速直线（二阶导数为零），Euler 法即使只走 $N = 1$ 步也是严格精确的。Midpoint 法先试探半步并在中点重新测速，全局截断误差降至 $O(\Delta\tau^2)$，能显著抑制弯曲边缘流的拐弯漂移，代价是每步消耗 $2\ \mathrm{NFE}$。

在语音合成或文本生成音效任务中，我们希望生成的梅尔谱紧紧贴合输入文本、音色参考或提示词条件 $\mathbf{c}$。如果仅按普通条件速度 $\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c})$ 积分，生成结果往往偏柔和模糊。

训练时只需以一定概率（如 $10\%$）把条件 $\mathbf{c}$ 替换为空条件 $\varnothing$，让同一网络同时学会条件速度 $\mathbf{v}_c = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c})$ 与无条件速度 $\mathbf{v}_u = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)$。推理时施加**无分类器引导（CFG）**，使用全局符号 $w_{\mathrm{cfg}}$（`N5`）：

$$\begin{aligned}
\tilde{\mathbf{v}}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c})
&= (1 - w_{\mathrm{cfg}})\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)
+ w_{\mathrm{cfg}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) \\
&= \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)
+ w_{\mathrm{cfg}}\bigl(\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)\bigr).
\end{aligned}\tag{0-26}$$

逐一核对式(0-26)的退化边界与跨仓库符号换算：

- **退化点 $w_{\mathrm{cfg}} = 0$**：条件项消去，退化为纯无条件生成 $\tilde{\mathbf{v}}_\theta = \mathbf{v}_u$；
- **退化点 $w_{\mathrm{cfg}} = 1$**：无条件项精确抵消，退化为标准无引导条件生成 $\tilde{\mathbf{v}}_\theta = \mathbf{v}_c$（练习 `E00-15`）；
- **外推引导 $w_{\mathrm{cfg}} > 1$**：沿着条件差异方向 $(\mathbf{v}_c - \mathbf{v}_u)$ 放大推力，使生成结果更贴近条件 $\mathbf{c}$；
- **跨代码库符号警示**：部分开源实现采用等价写法 $\tilde{\mathbf{v}}_\theta = \mathbf{v}_c + \alpha_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u)$，两套参数满足线性换算 $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$。例如本书 $w_{\mathrm{cfg}} = 3.0$ 对应另一套记法中的 $\alpha_{\mathrm{cfg}} = 2.0$，移植超参前应先核对定义。

<a name="sec-0-5-3"></a>

### 0.5.3 锚点手算 0-5（OT-CFM 1D 高斯传输、Euler 精确性与 CFG 过冲）

> **锚点手算 0-5：OT-CFM 直线积分精确性与 CFG 过冲现象（对应 `E00-15`）**
>
> **第一部分（常速条件路径与 CFG 边界核验，`E00-15`）**：取一维起点 $x_0 = -1.0$、终点 $x_1 = 3.0$，常条件速度 $u = x_1 - x_0 = 4.0$。按 $N = 4$ 步 Euler 法（$\Delta\tau = 0.25$）推进，每步增量 $\Delta\tau \cdot u = 0.25 \times 4.0 = 1.0$，轨线依次经过 $-1.0 \to 0.0 \to 1.0 \to 2.0 \to \mathbf{3.0}$，终点精确命中目标，误差为零。再取单步速度 $v_c = 2.0$、$v_u = 0.5$ 代入式(0-26)：$w_{\mathrm{cfg}} = 1.0$ 时 $\tilde{v} = 0.5 + 1.0 \times (2.0 - 0.5) = \mathbf{2.0}$（严格还原 $v_c$）；$w_{\mathrm{cfg}} = 3.0$ 时 $\tilde{v} = 0.5 + 3.0 \times 1.5 = \mathbf{5.0}$。
>
> **第二部分（一维高斯边缘 OT 传输与 CFG 过冲推导）**：考虑把噪声 $\mathcal{N}(0, 1)$ 搬运至目标高斯分布 $\mathcal{N}(\mu, \sigma_1^2)$，取 $\sigma_1 = 0.5$、无条件中心 $\mu_u = 0.0$、条件中心 $\mu_c = 2.0$。此时任意时刻 $\tau$ 的解析边缘 OT 速度场为 $v(x, \tau; \mu) = \mu - \frac{1 - \sigma_1}{1 - (1 - \sigma_1)\tau}(x - \tau \mu) = \mu - \frac{0.5}{1 - 0.5\tau}(x - \tau \mu)$。从 $x_0 = -1.0$ 出发，取 $N = 2$ 步 Euler（$\Delta\tau = 0.5$）：
>
> - **无引导（$w_{\mathrm{cfg}} = 1.0$）**：第 $1$ 步（$\tau = 0.0$）算得 $v_c = 2.0 - 0.5(-1.0) = 2.5000$，$x_{0.5} = -1.0 + 0.5 \times 2.5000 = \mathbf{0.2500}$；第 $2$ 步（$\tau = 0.5$）算得 $v_c = 2.0 - \frac{0.5}{0.75}(0.25 - 1.0) = 2.0 - (-0.5) = 2.5000$（恒速直线），$x_1 = 0.25 + 0.5 \times 2.5000 = \mathbf{1.5000}$。对比解析最优传输终点 $\mu_c + \sigma_1 x_0 = 2.0 + 0.5(-1.0) = 1.5000$，**离散误差严格为零**。
>
> - **强引导（$w_{\mathrm{cfg}} = 2.0$）**：第 $1$ 步（$\tau = 0.0$）算得 $v_u = 0 - 0.5(-1.0) = 0.5000$、$v_c = 2.5000$，外推速度 $\tilde{v} = 0.5 + 2.0(2.5 - 0.5) = 4.5000$，$x_{0.5} = -1.0 + 0.5 \times 4.5000 = \mathbf{1.2500}$；第 $2$ 步（$\tau = 0.5$）算得 $v_u = 0 - \frac{0.5}{0.75}(1.25) = -0.8333$、$v_c = 2.0 - \frac{0.5}{0.75}(1.25 - 1.0) = 1.8333$，外推速度 $\tilde{v} = -0.8333 + 2.0(1.8333 + 0.8333) = 4.5000$，$x_1 = 1.25 + 0.5 \times 4.5000 = \mathbf{3.5000}$。

对比两个终点数值极具启发性：$w_{\mathrm{cfg}} = 1.0$ 精准落在目标分布 $\mathcal{N}(2.0, 0.5^2)$ 的 $1\sigma$ 区间内（$1.50$），而 $w_{\mathrm{cfg}} = 2.0$ 把样本猛推到了 $3.50$（偏离目标均值足足 $+3\sigma_1$）。在声学梅尔谱生成中，这种越界过冲会令高频能量过饱和，经神经声码器还原后立刻表现为尖锐的金属振铃与过曝嘶声。

![图5 3 帧 CTC 前向动态规划网格与 1D OT-CFM 流匹配/CFG 轨迹对比](../figures/fig05_ch00_ctc_otcfm_toy.png)

读图 5 时，左右两幅子图正好对应关卡 2b 的上下两半：左图把锚点手算 0-4 的扩展状态转移与路径聚合可视化，标出合法与被禁的跨越边；右图对照无引导直线与强 CFG 外推曲线，直观呈现引导强度如何拉大条件分离度并在过高时冲出目标支撑集。

**失效边界**：CFG 每步须同时评估条件与无条件两路前向网络（推理计算量翻倍），且当引导强度 $w_{\mathrm{cfg}}$ 过大时，轨迹会被推离训练数据流形导致梅尔谱能量截顶与音色机械化；实践中通常把音频流匹配的 $w_{\mathrm{cfg}}$ 约束在 $1.5\text{–}3.0$ 之间，或在蒸馏阶段将 CFG 融合进单次前向网络（第 12 章）。

---

<a name="sec-0-6"></a>

## 0.6 全书数学检索表与 16 道零 GPU 基础练习（E00-01 ～ E00-16）

恭喜通过第 0 章的全部四道基础关卡。在进入第 1 章之前，本节提供一张跨章公式检索表供随时回查，随后逐题展开与本仓库零 GPU 脚本一一对应的 16 道基础练习。

<a name="sec-0-6-1"></a>

### 0.6.1 全书核心公式与章节依赖检索表

下表将本章 26 组编号公式映射到全书主干与扩展章节；需要高阶工具时，请按最末行指引直达附录 C（`21_appendix-advanced-math.md`）。

| 所属关卡 | 本章公式编号 | 核心数学工具 | 直接调用的后续章节 |
|---|---|---|---|
| **关卡 1A** | `(0-1)` ～ `(0-4)` | 奈奎斯特混叠、PCM SQNR、码率算术、分贝与均值陷阱 | 第 1、2、3、10、13 章 |
| **关卡 1A** | `(0-5)` ～ `(0-7)` | 点积与余弦、数值稳定 Softmax、交叉熵、KL 与困惑度 | 第 1、5、6、7、11、13 章 |
| **关卡 1B** | `(0-8)` ～ `(0-10)` | DFT/Parseval、STFT/Hann COLA、HTK/Slaney 梅尔谱 | 第 2、3、5、6、14 章 |
| **关卡 1B** | `(0-11)` | 一维步长/扩张/因果卷积与感受野递推（wav2vec 2.0、Mimi） | 第 2、3、9、12 章 |
| **关卡 1B** | `(0-12)` ～ `(0-15)` | 自注意力/交叉注意力、GQA、KV 显存、1D RoPE 与 3D TMRoPE | 第 2、4、5、7、9、12、17 章 |
| **关卡 2a** | `(0-16)` ～ `(0-19)` | VQ-VAE、STE、EMA 死码重启、RVQ 能量收敛与 FSQ/LFQ | 第 3、4、6、8、15 章 |
| **关卡 2b** | `(0-20)` ～ `(0-22)` | CTC 折叠与前后向 DP、多流自回归、Delay Pattern 与 RQ 分解 | 第 4、5、6、9 章 |
| **关卡 2b** | `(0-23)` ～ `(0-26)` | 连续性方程、OT-CFM 梯度等价、Euler/Midpoint 与 CFG | 第 3、6、8、12、15 章 |
| **关卡 3（按需）** | 附录 C（`21_appendix-advanced-math.md`） | 音频 RL（DPO/GRPO/GSPO/DiffRO）、离散扩散、InfoNCE/FAD、FOA 空间声学、排队延迟与海森量化 | 第 11～18 章（首遍无需预先推导） |

除本章四道主线关卡外，若干局部专有工具在首次登场章节以自包含微桥接框直接给出，无需提前跳转查阅：InfoNCE 与 Gumbel-Softmax 见[第 2 章 §2.3](02_acoustic-frontends-ssl.md#sec-2-3)，对抗 GAN 判别器与 DiT 见[第 3 章 §3.1](03_neural-codecs-tokenizers.md#sec-3-1)及[第 6 章](06_tts-speech-generation.md)，稀疏 MoE 与 Gated DeltaNet 见[第 4 章 §4.4](04_multistream-omni-architectures.md#sec-4-4)，HBM 带宽 Roofline 直觉见[第 10 章 §10.4](10_voice-agent-engineering.md#sec-10-4)并衔接[第 12 章 §12.1](12_streaming-serving-edge.md#sec-12-1)。

<a name="sec-0-6-2"></a>

### 0.6.2 本章练习（E00-01 ～ E00-16）

本节按 `E00-01` ～ `E00-16` 原有编号汇集第 0 章全部 16 道零 GPU 可复算练习。为方便由浅入深地自测，下表在保持编号与锚点不变的前提下，将全部练习分为两档：

| 层次 | 建议练习编号 | 覆盖核心主题 |
|---|---|---|
| **基础与核心练习** | `E00-01` ～ `E00-09`、`E00-11`、`E00-12`、`E00-14` | PCM SQNR 与分贝、稳定 Softmax/交叉熵/困惑度、KL 非对称性、STFT COLA 完美重建、对数梅尔谱、wav2vec 2.0 与 Mimi 感受野、因果注意力、GQA 与 KV 显存、两级 RVQ、FSQ 混合进制编码与延迟模式网格 |
| **★ 进阶与前沿延伸练习** | `E00-10`、`E00-13`、`E00-15`、`E00-16` | 1D RoPE 相对位移不变性与 3D TMRoPE 音视频时钟同步、3 帧 CTC 精确前向 DP、OT-CFM Euler 直线精确性与 CFG 外推边界、关卡 2 端到端串联（对数梅尔 → 延迟网格 → 因果 KV 显存） |

> **适用范围与复现提示**：全部 16 道练习均由纯 NumPy 数学核 [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) 与练习入口 [`chapter00_exercises.py`](../codes/chapters/ch00/chapter00_exercises.py) 确定性复算，通用试听与环境口径见[15 分钟入门前哨](00a_quickstart.md)。在仓库根目录运行下方命令即可在半秒内无 GPU 逐题核验：

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
```

<a id="e00-01"></a>

#### E00-01：PCM 量化位深每增 1 比特，信噪比和分贝换算为何不同？

依据式(0-2)与式(0-4)，分别计算 $8$-bit 与 $16$-bit 均匀线性 PCM 在满量程正弦波激励下的理论量化信噪比（SQNR，单位 $\mathrm{dB}$），再计算 $2\times$ 功率比与 $2\times$ 同阻抗幅值比各自对应的分贝数，说明为何两者的系数差一倍。

**参考答案**：将 $B_{\mathrm{bit}} = 8$ 与 $16$ 代入满量程公式 $\mathrm{SQNR}_{\mathrm{dB}} = 6.0206\,B_{\mathrm{bit}} + 1.7609$，得 $8$-bit 量化信噪比约 $\mathbf{49.9257\ \mathrm{dB}}$，$16$-bit 约 $\mathbf{98.0905\ \mathrm{dB}}$；位深每增 $1\ \mathrm{bit}$ 固定提升 $20\log_{10} 2 \approx 6.0206\ \mathrm{dB}$，$8\ \mathrm{bit}$ 差值恰好贡献 $+48.1648\ \mathrm{dB}$。

分贝定义始终以功率比为基准：功率翻倍对应 $10\log_{10} 2 \approx \mathbf{3.0103\ \mathrm{dB}}$；在同阻抗下功率与幅值平方成正比，幅值翻倍即功率变为 $4$ 倍，对应 $20\log_{10} 2 \approx \mathbf{6.0206\ \mathrm{dB}}$。物理边界上，上述 SQNR 公式仅在信号满幅且量化误差近似均匀白噪声时成立；若输入语音长期低于满量程 $20\ \mathrm{dB}$，有效信噪比也会等量下降 $20\ \mathrm{dB}$。

<a id="e00-02"></a>

#### E00-02：数值稳定 Softmax 为何满足平移不变性？

给定三类对数几率向量 $\mathbf{z} = [2.0, 1.0, 0.0]^\top$ 且真实类别为索引 $0$，按式(0-5)与式(0-6)手算标准 Softmax 的首项概率 $p_0$、交叉熵损失 $\mathcal{L}_{\mathrm{CE}}$（单位 $\mathrm{nats}$）与困惑度 $\mathrm{PPL}$；再将 $\mathbf{z}$ 整体平移 $+1000.0$，检验减最大值稳定化后的最大绝对误差。

**参考答案**：减去最大值 $m = 2.0$ 后平移向量为 $[0.0, -1.0, -2.0]^\top$，配分和 $Z = 1 + e^{-1} + e^{-2} \approx 1.503215$。由此求得首项概率 $p_0 = 1 / Z \approx \mathbf{0.665241}$（其余两项为 $0.244728$ 与 $0.090031$），交叉熵 $\mathcal{L}_{\mathrm{CE}} = \ln Z \approx \mathbf{0.407606\ \mathrm{nats}}$，困惑度 $\mathrm{PPL} = Z \approx \mathbf{1.503215}$。

对每个分量统一加常数 $c = 1000.0$ 后，最大值同步变为 $m + c$，差值 $(z_k + c) - (m + c) = z_k - m$ 逐位不变，故平移前后概率分布的最大绝对误差严格为 $\mathbf{0.0}$。若不做最大值平移，直接计算 $e^{1002}$ 在 IEEE 754 双精度下会立即上溢为 `inf`，导致 `inf / inf = NaN`。

<a id="e00-03"></a>

#### E00-03：为什么 KL 散度交换方向后会得到不同数值？

取两个离散二元概率分布 $p = [0.8, 0.2]^\top$ 与 $q = [0.5, 0.5]^\top$，依据式(0-7)分别计算前向散度 $D_{\mathrm{KL}}(p \| q)$ 与反向散度 $D_{\mathrm{KL}}(q \| p)$（单位 $\mathrm{nats}$），并说明两者差异在语音模型蒸馏与强化学习正则中的工程含义。

**参考答案**：按离散 KL 定义逐项代入，前向散度以 $p$ 为权重：

$$
D_{\mathrm{KL}}(p \| q) = 0.8\ln\!\left(\frac{0.8}{0.5}\right) + 0.2\ln\!\left(\frac{0.2}{0.5}\right) = 0.8\ln 1.6 + 0.2\ln 0.4 \approx \mathbf{0.192745\ \mathrm{nats}}.
$$

反向散度改以 $q$ 为权重：

$$
D_{\mathrm{KL}}(q \| p) = 0.5\ln\!\left(\frac{0.5}{0.8}\right) + 0.5\ln\!\left(\frac{0.5}{0.2}\right) = 0.5\ln(0.625 \times 2.5) \approx \mathbf{0.223144\ \mathrm{nats}}.
$$

两者相差 $0.030399\ \mathrm{nats}$，清晰验证 KL 散度不满足对称性，并非严格数学距离。工程上，最小化前向 KL 倾向于“覆盖所有高概率模态”而避免漏失真分布支撑，最小化反向 KL 则倾向于“锁定单一主峰”，在知识蒸馏与音频 RL 策略约束中须按任务目标明确指定方向。

<a id="e00-04"></a>

#### E00-04：Hann 窗 STFT 与逆 STFT 如何实现双精度完美重建？

在采样率 $f_s = 16\ \mathrm{kHz}$ 下生成长度 $N = 1680 = 400 + 8 \times 160$ 采样点的双频测试信号 $x[n] = \sin(2\pi \cdot 440\,n / f_s) + 0.5\cos(2\pi \cdot 1000\,n / f_s)$。采用周期 Hann 窗、窗长 $N_{\mathrm{fft}} = 400$（$25\ \mathrm{ms}$）与帧移 $H = 160$（$10\ \mathrm{ms}$）执行单边实数 STFT，再按式(0-9)的加权叠加法（WOLA）还原，求复数谱矩阵形状及内部稳态区间 $[400, 1280)$ 内的最大绝对重建误差。

**参考答案**：实数信号的非负频点数为 $N_{\mathrm{fft}} / 2 + 1 = 400 / 2 + 1 = 201$，完整不补零时间帧数为 $1 + (1680 - 400) / 160 = 9$，因此单边复数谱矩阵形状为 $\mathbf{201 \times 9}$。在帧移 $H = 160$（$60\%$ 重叠）下，周期 Hann 窗的平方和 $\sum_\ell w^2[n - \ell H]$ 在内部区间处处严格为正。

经逐点平方窗归一化的逆 STFT 还原后，内部区间 $[400, 1280)$ 的最大绝对重建误差仅为 $\mathbf{6.66 \times 10^{-16}}$（脚本实测 $6.661338 \times 10^{-16}$），已触及双精度浮点机器零。边界提示：两端前 $400$ 点与末 $400$ 点叠加帧数不足，且若采用对称窗替代周期窗，或在流式分块中丢弃平方窗归一化，都会引入显著的幅值涟漪。

<a id="e00-05"></a>

#### E00-05：从 STFT 功率谱映射到 80 维对数梅尔谱会改变帧率吗？

沿用 E00-04 的 $16\ \mathrm{kHz}$、$1680$ 采样点信号与 $N_{\mathrm{fft}} = 400$、$H = 160$ 参数，按式(0-10)通过 $80$ 频带 HTK 三角梅尔滤波器组并取对数（下限截断 $10^{-10}$），求输出对数梅尔谱矩阵的维度以及时间帧率。

**参考答案**：梅尔滤波器组矩阵形状为 $80 \times 201$，左乘 $201 \times 9$ 的 STFT 功率谱后，仅在频率轴将 $201$ 个线性频点压缩为 $80$ 个对数感知频带，时间轴帧数保持 $9$ 帧不变，因此输出对数梅尔谱矩阵形状为 $\mathbf{80 \times 9}$。

时间帧率完全由采样率与帧移决定，为 $f_{\mathrm{stft}} = f_s / H = 16000 / 160 = \mathbf{100.0\ \mathrm{Hz}}$（每帧步进 $10\ \mathrm{ms}$）。需注意对数梅尔变换丢弃了全部复数相位并合并了高频线性频点，属于不可逆的特征降维，因此语音生成链路必须依赖神经声码器（第 3、6 章）才能从梅尔谱恢复波形。

<a id="e00-06"></a>

#### E00-06：递推核验 wav2vec 2.0 七层卷积的步长与感受野

已知 wav2vec 2.0 波形特征提取器在 $16\ \mathrm{kHz}$ 输入下包含七层一维卷积，各层核宽与步长依次为 $(10, 5)$、$(3, 2)$、$(3, 2)$、$(3, 2)$、$(3, 2)$、$(2, 2)$、$(2, 2)$（膨胀率均为 $1$）。依据式(0-11)逐层递推，计算总累积步长、感受野采样点数（及对应毫秒时长）与输出帧率。

**参考答案**：从初始状态累积步长 $S_0 = 1$、感受野 $R_0 = 1$ 出发，按 $R_\ell = R_{\ell-1} + (k_\ell - 1) S_{\ell-1}$ 与 $S_\ell = S_{\ell-1} s_\ell$ 逐层递推：第 $1$ 层后 $R_1 = 10, S_1 = 5$；随后四层核宽 $3$、步长 $2$ 依次给出 $R = 20, 40, 80, 160$ 与 $S = 10, 20, 40, 80$；最后两层核宽 $2$、步长 $2$ 给出 $R_6 = 240, S_6 = 160$ 及终值 $R_7 = \mathbf{400}$、$S_7 = \mathbf{320}$。

换算至 $16\ \mathrm{kHz}$ 物理时间：总步长 $320$ 点对应 $\mathbf{20.0\ \mathrm{ms}}$（输出帧率 $16000 / 320 = \mathbf{50.0\ \mathrm{Hz}}$），感受野 $400$ 点恰好对应 $\mathbf{25.0\ \mathrm{ms}}$。这意味着 wav2vec 2.0 的七层卷积前端在时域尺度上刻意对齐了经典 $25\ \mathrm{ms}$ 窗长、$20\ \mathrm{ms}$ 步进的短时语音分析窗口。

<a id="e00-07"></a>

#### E00-07：Mimi 编解码器如何把 24 kHz 波形压缩到 12.5 Hz？

Mimi 神经音频编解码器的 SEANet 下采样主干在 $24\ \mathrm{kHz}$ 下串联五级步长卷积，核宽依次为 $(8, 10, 12, 16, 4)$，步长依次为 $(4, 5, 6, 8, 2)$（膨胀率均为 $1$）。依据式(0-11)计算总下采样倍率、输出 token 帧率与感受野时长，并对比 E00-06 说明超低帧率带来的延迟含义。

**参考答案**：五级步长连乘得总下采样倍率 $S_5 = 4 \times 5 \times 6 \times 8 \times 2 = \mathbf{1920}$ 采样点，在 $24\ \mathrm{kHz}$ 下每帧跨度 $1920 / 24000 = 80.0\ \mathrm{ms}$，输出 token 帧率精确为 $24000 / 1920 = \mathbf{12.5\ \mathrm{Hz}}$。

按式(0-11)逐层累加感受野：由 $1$ 依次增至 $8 \to 44 \to 264 \to 2064 \to \mathbf{4944}$ 采样点，对应 $4944 / 24000 = \mathbf{206.0\ \mathrm{ms}}$。相比 E00-06 的 $50\ \mathrm{Hz}$ 帧率，$12.5\ \mathrm{Hz}$ 将语言模型序列长度压缩 $4\times$、注意力计算量压缩 $16\times$；但单帧算法积攒时间达 $80.0\ \mathrm{ms}$，要求流式编解码必须使用全因果卷积并严格控制额外缓冲。

<a id="e00-08"></a>

#### E00-08：手算 $2 \times 2$ 因果缩放点积注意力，检验未来信息屏蔽

设单头注意力的查询与键矩阵均为单位阵 $\mathbf{Q} = \mathbf{K} = \mathbf{I}_2$（头维度 $d_k = 2$），值矩阵为 $\mathbf{V} = \operatorname{diag}(10, 20)$。依据式(0-12)施加严格上三角因果掩码（屏蔽未来位置），求第 $0$ 行的注意力权重 $w_{0,0}, w_{0,1}$ 与输出首分量，并给出第 $1$ 行的完整权重与输出向量。

**参考答案**：未掩码缩放相似度矩阵为 $\mathbf{Q}\mathbf{K}^\top / \sqrt{2} = \operatorname{diag}(1/\sqrt{2}, 1/\sqrt{2})$。施加因果掩码后，第 $0$ 行仅允许关注位置 $0$，未来位置 $(0, 1)$ 被置为 $-\infty$，经 Softmax 后权重严格为 $w_{0,0} = \mathbf{1.0}$、$w_{0,1} = \mathbf{0.0}$，乘以 $\mathbf{V}$ 得第 $0$ 行输出 $[10.0, 0.0]$，其首分量为 $\mathbf{10.0}$。

第 $1$ 行可同时关注过去位置 $0$ 与当前位置 $1$，缩放得分为 $[0, 1/\sqrt{2}] \approx [0, 0.707107]$，经 Softmax 归一化为权重 $[0.330238, 0.669762]$，加权求和得输出 $[3.302385, 13.395231]$。若误将掩码置零而非 $-\infty$，$e^0 = 1$ 会把未来位置 $1$ 的值信息直接泄露给时刻 $0$，彻底破坏自回归因果性。

<a id="e00-09"></a>

#### E00-09：分组查询注意力（GQA）如何映射查询头并缩减 KV 缓存显存？

设分组查询注意力共有 $H_q = 4$ 个查询头、$H_{\mathrm{kv}} = 2$ 个键值头（序列长度 $T = 3$、头维度 $d_h = 2$），所有查询与键张量分量均为 $1.0$，第 $0$ 组值张量全为 $1.0$、第 $1$ 组全为 $5.0$，求因果注意力下查询头 $0$ 与查询头 $2$ 的输出值；随后按式(0-13)计算层数 $L = 32$、键值头 $H_{\mathrm{kv}} = 8$、头维度 $d_h = 128$、上下文长度 $S = 4096$、batch size $B = 1$、半精度元素字节数 $b_{\mathrm{elem}} = 2$ 时的 KV 缓存显存（单位二进制 $\mathrm{MiB}$）。

**参考答案**：每组共享同一个键值头的查询头数为 $g = H_q / H_{\mathrm{kv}} = 4 / 2 = 2$。因此查询头 $0$ 与头 $1$ 映射到键值头 $0$，其值向量恒为 $1.0$，任意权重凸组合后输出均为 $\mathbf{1.0}$；查询头 $2$ 与头 $3$ 映射到键值头 $1$，输出恒为 $\mathbf{5.0}$。

代入式(0-13)可得总字节数 $2 \times 32 \times 1 \times 8 \times 4096 \times 128 \times 2 = 536{,}870{,}912\ \mathrm{bytes}$，除以 $2^{20}$ 恰好等于 $\mathbf{512.0\ \mathrm{MiB}}$。相比标准多头注意力（$H_{\mathrm{kv}} = 32$ 时需 $2048\ \mathrm{MiB}$），$4:1$ 分组节省 $75\%$ 长对话缓存显存，且显存随 $S$ 线性增长。

<a id="e00-10"></a>

#### E00-10：验证 1D RoPE 相对位移不变性与 3D TMRoPE 音视频时钟对齐

取四维向量 $\mathbf{a} = [1.0, 2.0, -1.0, 0.5]^\top$ 与 $\mathbf{b} = [0.5, -1.5, 2.0, 1.0]^\top$，在旋转基准 $\theta_0 = 10000$ 下依据式(0-14)分别计算绝对位置对 $(0, 3)$ 与 $(7, 10)$ 的 1D RoPE 旋转内积及其绝对偏差。再依据式(0-15)考察一段 $2.0\ \mathrm{s}$ 的音视频流，设音频 token 率 $25\ \mathrm{Hz}$、视频帧率 $2\ \mathrm{fps}$、公共时钟刻度 $40\ \mathrm{ms}$，求音频刻度总数与视频刻度序列。

**参考答案**：因为 $(0, 3)$ 与 $(7, 10)$ 共享相同相对位移 $\Delta m = 3$，而正交旋转矩阵满足 $\mathbf{R}_{m_1}^\top \mathbf{R}_{m_2} = \mathbf{R}_{m_2 - m_1}$，按锚点手算 0-2 展开两对二维子空间旋转后，两处内积均等于 $\mathbf{1.388447}$，双精度计算绝对偏差仅为 $\mathbf{4.44 \times 10^{-16}}$（脚本实测 $4.440892 \times 10^{-16}$），严格验证相对位置不变性。

在 $40\ \mathrm{ms}$ 统一时钟刻度下，音频每帧间隔 $1000 / 25 = 40\ \mathrm{ms}$ 恰好对应 $1$ 刻度，$2.0\ \mathrm{s}$ 音频共产生 $\mathbf{50}$ 个连续时间刻度（$0, 1, \dots, 49$）；视频每帧间隔 $500\ \mathrm{ms}$ 对应 $12.5$ 刻度，四帧时间戳 $0, 0.5, 1.0, 1.5\ \mathrm{s}$ 经就近取偶（IEEE 舍入规则）映射至刻度序列 $\mathbf{0, 12, 25, 38}$。物理意义在于：即使帧率相差 $12.5\times$，音视频 token 仍在同一物理时间轴上锁定同步。

<a id="e00-11"></a>

#### E00-11：两级残差向量量化（RVQ）如何逐级压低重建误差？

给定两帧二维特征向量 $\mathbf{z}^{(0)} = [1.2, -0.8]^\top$ 与 $\mathbf{z}^{(1)} = [-0.9, 1.1]^\top$，采用两级码本 $\mathcal{C}_1 = \{[1.0, -1.0]^\top, [-1.0, 1.0]^\top\}$ 与 $\mathcal{C}_2 = \{[0.2, 0.2]^\top, [0.1, 0.1]^\top\}$。依据式(0-18)按欧氏最近邻依次执行第 $1$ 级与第 $2$ 级残差量化，写出两帧选中的码字索引对，并对比第 $1$ 级后与第 $2$ 级后的逐坐标均方误差（MSE）。

**参考答案**：第 $1$ 级在 $\mathcal{C}_1$ 中查找最近码字：$\mathbf{z}^{(0)}$ 距 $\mathbf{e}_{1,0} = [1.0, -1.0]^\top$ 最近，选中索引 $0$ 并留下残差 $\mathbf{r}_1^{(0)} = [0.2, 0.2]^\top$；$\mathbf{z}^{(1)}$ 距 $\mathbf{e}_{1,1} = [-1.0, 1.0]^\top$ 最近，选中索引 $1$ 并留下残差 $\mathbf{r}_1^{(1)} = [0.1, 0.1]^\top$。此时仅用第 $1$ 级重建的逐坐标均方误差为 $(0.2^2 + 0.2^2 + 0.1^2 + 0.1^2) / 4 = 0.025$。

第 $2$ 级对两帧残差在 $\mathcal{C}_2$ 中查找：$\mathbf{r}_1^{(0)}$ 精确命中索引 $0$，$\mathbf{r}_1^{(1)}$ 精确命中索引 $1$，两帧完整索引对依次为 $\mathbf{(0, 0)}$ 与 $\mathbf{(1, 1)}$。两级码字相加后精确还原原特征，末级均方误差归零为 $\mathbf{0.0}$。这直观展示了 RVQ 的核心机制：前级捕获大尺度轮廓，后级专注吸收逐级缩小的残差细节，且在码本训练充分时残差能量单调非增。

<a id="e00-12"></a>

#### E00-12：有限标量量化（FSQ）的隐式词表规模与混合进制无碰撞编码

依据式(0-19)计算两种主流音频 Tokenizer 的 FSQ 隐式词表规模与码率：S3 Tokenizer 风格配置的八维三档级数 $[3]^8$，以及 NeuCodec 官方八维四档级数 $[4, 4, 4, 4, 4, 4, 4, 4]$（$[4]^8$，帧率 $50\ \mathrm{Hz}$），并核对饱和输入 $[-5.0]^8$ 与 $[5.0]^8$ 在 NeuCodec 下的边界索引。再取三维玩具级数 $L = [3, 3, 3]$，求输入 $[0.0, 0.0, 0.0]^\top$ 与 $[5.0, 5.0, 5.0]^\top$ 对应的单一 token 编号。

**参考答案**：隐式词表大小为各维级数乘积 $|\mathcal{V}| = \prod_d L_d$。S3 Tokenizer 风格 $[3]^8$ 的词表规模为 $3^8 = \mathbf{6561}$；NeuCodec 官方 $[4, 4, 4, 4, 4, 4, 4, 4]$ 的词表规模为 $4^8 = \mathbf{65{,}536}$，每帧恰好 $16\ \mathrm{bits}$，$50\ \mathrm{Hz}$ 下码率为 $50 \times 16 = \mathbf{800.0\ \mathrm{bps}}$。

在 NeuCodec 的 $[4]^8$ 网格中，每维半宽 $h_j = 1.5$、合法档位为 $\{0, 1, 2, 3\}$：输入 $[-5.0]^8$ 经 $+1.5$ 平移取整落入全 $0$ 档位，输入 $[5.0]^8$ 落入全 $3$ 档位，对应边界编号 `neucodec_boundary_ids: [0, 65535]`。在三维 $L = [3, 3, 3]$ 中，每维半宽为 $1$、混合进制步长 $(9, 3, 1)$，输入 $[0.0, 0.0, 0.0]^\top$ 映射为档位 $(1, 1, 1)$ 得编号 $\mathbf{13}$，饱和输入 $[5.0, 5.0, 5.0]^\top$ 映射为 $(2, 2, 2)$ 得编号 $\mathbf{26}$。

工程上，FSQ 无需显式码本查表与 EMA 重启即可天然消除死码坍塌，但每个隐维度必须保持适度方差，才能充分利用隐式网格的全部离散档位。

<a id="e00-13"></a>

#### E00-13：3 帧 CTC 精确前向动态规划与路径补集核对

设词表仅含空白符与字符 `"a"`，即 $\{\varnothing, \mathrm{a}\}$（索引 $0$ 与 $1$），目标转录文本为 $\mathbf{y} = (\mathrm{a})$，三帧模型输出的概率分布依次为 $[0.5, 0.5]$、$[0.4, 0.6]$、$[0.7, 0.3]$。分别用式(0-21)的对数空间前向动态规划与穷举补集法计算边缘总概率 $P(\mathrm{a} \mid \mathbf{X})$，并检验两者偏差与对应的 CTC 负对数似然损失。

**参考答案**：扩展状态序列为 $\mathbf{y}' = (\varnothing, \mathrm{a}, \varnothing)$。按式(0-21)逐帧填表（详表见锚点手算 0-4）：第 $1$ 帧 $\alpha_1 = (0.50, 0.50, 0.00)$；第 $2$ 帧 $\alpha_2 = (0.20, 0.60, 0.20)$；第 $3$ 帧 $\alpha_3 = (0.14, 0.24, 0.56)$。终止求和得前向 DP 概率 $P(\mathrm{a} \mid \mathbf{X}) = \alpha_3(2) + \alpha_3(3) = 0.24 + 0.56 = \mathbf{0.8}$。

用补集法核验全部 $2^3 = 8$ 条路径：仅有两条不折叠为 `"a"`，即全空路径 $(\varnothing, \varnothing, \varnothing)$（概率 $0.14$）与双字符路径 $(\mathrm{a}, \varnothing, \mathrm{a})$（概率 $0.06$）。由此得 $1.0 - 0.14 - 0.06 = \mathbf{0.8}$，与前向 DP 偏差严格为 $\mathbf{0.0}$，对应负对数似然 $\mathcal{L}_{\mathrm{CTC}} = -\ln 0.8 \approx 0.223144\ \mathrm{nats}$。

边界提醒：空白符状态 $s = 3$ 禁止从 $s = 1$ 跨越转移，否则全空路径 $(\varnothing, \varnothing, \varnothing)$ 会非法混入目标概率求和。

<a id="e00-14"></a>

#### E00-14：构造 MusicGen 延迟模式调度网格并追踪首包齐备时刻

针对时长 $T = 4$ 帧、残差码本层数 $Q = 4$ 的音频序列，依据式(0-22)第三行构造延迟偏移 $\Delta_q = q - 1$（$q = 1, \dots, 4$）的二维调度网格（用 $-1$ 表示未激活的填充槽）。计算主干前向总步数与矩阵维度，并写出启动步（第 $0$ 步）与首次满流步（第 $3$ 步）各码本对应的源帧编号。

**参考答案**：总宏观步数为 $S = T + Q - 1 = 4 + 4 - 1 = 7$，加上 $Q = 4$ 个码本列，调度矩阵维度为 $\mathbf{7 \times 4}$。在第 $s$ 步中，第 $q$ 层码本（$0$-起始索引为 $0, 1, 2, 3$）读取源帧号 $t = s - (q - 1)$，超出 $[0, T - 1]$ 范围则填 $-1$。

由此读出两个关键时刻：第 $0$ 步源帧索引为 $\mathbf{(0, -1, -1, -1)}$，仅最粗的第 $1$ 级语义/基频码本启动；第 $3$ 步源帧索引为 $\mathbf{(3, 2, 1, 0)}$，此时四层全部活跃，且第 $0$ 帧的四级码本首次全部齐备、可送入因果声码器输出首包音频。工程权衡上，阶梯延迟仅多耗 $Q - 1$ 步就恢复了同帧粗到细条件依赖，但流式首包需额外等待 $(Q - 1) / f_r$ 秒；当 $f_r = 12.5\ \mathrm{Hz}$ 且 $Q = 8$ 时该等待高达 $560\ \mathrm{ms}$。

<a id="e00-15"></a>

#### E00-15：验证 OT-CFM 一维常速直线 Euler 精确性与 CFG 缩放边界

设一维最优传输条件流匹配（OT-CFM）路径的起点为噪声样本 $x_0 = -1.0$、终点为真实目标 $x_1 = 3.0$，常条件速度 $u = x_1 - x_0 = 4.0$。按式(0-25)执行 $N = 4$ 步显式前向 Euler 积分（步长 $\Delta\tau = 0.25$），求终止点位置与离散误差；再给定条件速度 $v_c = 2.0$ 与无条件速度 $v_u = 0.5$，按式(0-26)计算引导尺度 $w_{\mathrm{cfg}} = 1.0$ 与 $w_{\mathrm{cfg}} = 3.0$ 时的无分类器引导（CFG）合成速度。

**参考答案**：每步 Euler 增量为 $\Delta\tau \cdot u = 0.25 \times 4.0 = 1.0$，轨线依次经过 $-1.0 \to 0.0 \to 1.0 \to 2.0 \to \mathbf{3.0}$，终点精确命中目标 $x_1 = 3.0$，全局截断误差严格为零。这是因为直线的二阶及高阶导数恒为零，一阶 Euler 展开本身已是精确解。

代入 CFG 公式 $\tilde{v} = v_u + w_{\mathrm{cfg}}(v_c - v_u)$：当 $w_{\mathrm{cfg}} = 1.0$ 时，$\tilde{v} = 0.5 + 1.0 \times (2.0 - 0.5) = \mathbf{2.0}$，精确退化为标准无引导条件速度 $v_c$；当 $w_{\mathrm{cfg}} = 3.0$ 时，$\tilde{v} = 0.5 + 3.0 \times 1.5 = \mathbf{5.0}$。实践边界在于：真实边缘流场往往带有一定曲率，过大 $w_{\mathrm{cfg}}$ 会把轨迹推离梅尔谱有效支撑集（锚点手算 0-5 第二部分），引发神经声码器高频过曝与金属振铃。

<a id="e00-16"></a>

#### E00-16：关卡 2 综合端到端串联（对数梅尔 → 延迟网格 → 因果 KV 显存）

将 E00-04 的 $16\ \mathrm{kHz}$、$1680$ 采样点双频测试信号送入 $16$ 频带 HTK 对数梅尔前端（$N_{\mathrm{fft}} = 400, H = 160$），再施加 $Q = 4$ 级延迟模式调度。随后将总步数 $S$ 代入轻量化因果解码器，配置为层数 $L = 12$、键值头 $H_{\mathrm{kv}} = 4$、头维度 $d_h = 64$、batch size $B = 1$、半精度 $b_{\mathrm{elem}} = 2$，依次求对数梅尔帧数 $T$、延迟总步数 $S$ 与 KV 缓存字节数。

**参考答案**：第一步，按 E00-04 与 E00-05 的分帧公式，长度 $1680$ 点经窗长 $400$、帧移 $160$ 切片得对数梅尔时间帧数 $T = 1 + (1680 - 400) / 160 = \mathbf{9}$ 帧（频带数 $16$ 不影响时间长度）。

第二步，套用 $Q = 4$ 级阶梯延迟模式（式(0-22)），总前向步数扩展为 $S = T + Q - 1 = 9 + 4 - 1 = \mathbf{12}$ 步。第三步，将 $S = 12$ 代入式(0-13)计算因果 KV 缓存显存：

$$
M_{\mathrm{KV}} = 2 \times 12 \times 1 \times 4 \times 12 \times 64 \times 2 = \mathbf{147{,}456\ \mathrm{bytes}} = 144.0\ \mathrm{KiB}.
$$

这道端到端串联把前端步长、多码本调度与解码器显存连成了一条闭环算式：只要给定原始录音时长、声学帧率、码本深度与 GQA 架构参数，便能在启动训练或部署前精确反推出实时推理所需的显存与首包延迟下界。

---

如果读者希望把本节的离散量化与梅尔频谱直觉进一步变成可交互的听觉体验，可以随时打开免安装的[浏览器实验室 1（Mel 与 RVQ 量化）](../assets/readme/lab/lab01_mel_rvq_codec.html)，或继续进入[第 1 章](01_problem-definition.md)，正式展开从原始声波到全模态语言模型的六大系统范式。
