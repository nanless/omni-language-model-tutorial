# 第 0 章 全书数学、信号与深度学习预备

🌐 **简体中文** ｜ [English](../chapters_en/00_math-foundations.md)

语音、通用音频与全模态语言模型之所以常常让初学者望而生畏，并非架构图本身复杂，而是横跨声学信号处理、信息论与序列深度学习的三套记号交替出现。本章聚焦**读懂第 1～2 章及全书工程账本真正必需的最小数学与信号底座**，按严格线性、零前向依赖的顺序分为两关推进：**关卡 1A（实数采样、量化信噪比、分贝与离散概率）→ 关卡 1B（时频分析、1D 因果卷积感受野、最小缩放点积注意力与 1D 旋转位置编码）**。

为避免在尚未接触具体模型前一次性堆砌过多专用推导，离散向量量化、跨模态时钟 `TMRoPE`、连接主义时序分类 `CTC` 与流匹配 `OT-CFM` 等下游专题数学，全部遵循“**用时即推、单一主讲**”原则归口至第 3～6 章主线，映射见 [§0.3.1](#sec-0-3-1)；强化学习对齐、离散扩散与海森量化等高阶定理统一收录于附录 C（[第 22 章](22_appendix-advanced-math.md)，关卡 3）。读完本章前两节，即可无障碍进入第 1 章。

> **适用范围与复现提示**：本章包含 2 组可纸笔复算的**锚点手算**（`锚点手算 0-1` ～ `0-2`）、8 张定量与概念配图、4 段固定增益合成试听 WAV 以及 8 道零 GPU 练习（`E00-01` ～ `E00-08`），全部由纯 NumPy 数学核 [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) 与练习入口 [`chapter00_exercises.py`](../codes/chapters/ch00/chapter00_exercises.py) 确定性复现；试听音频由 [`generate_ch00_audio.py`](../codes/chapters/ch00/examples/generate_ch00_audio.py) 生成并支持 `--check` 校验。

> **全书公式速读约定盒（首次阅读记住这三条就够用）**
>
> - **字体区分维度**：普通斜体如 $x, f_s, \tau$ 表示实标量；加粗小写如 $\mathbf{z}, \mathbf{q}$ 表示列向量；加粗大写如 $\mathbf{X}, \mathbf{W}$ 表示矩阵；虚数单位统一写正体 $\mathrm{j} = \sqrt{-1}$，绝不与下标 $i, j$ 混淆。
> - **四类时间索引各司其职**：$n$ 表示原始波形采样点（如 $16{,}000\ \mathrm{Hz}$）；$\ell$ 表示 STFT 短时分析帧（如 $100\ \mathrm{Hz}$），网络层号统一用 $l \in \{1, \dots, L_{\mathrm{lyr}}\}$；$t$ 表示大模型离散 token 步（如 $12.5\ \mathrm{Hz}$）；$\tau \in [0, 1]$ 专指流匹配连续时间。
> - **容量与码率单位分清**：通信码率采用十进制 `bps / kbps`（底数 $1{,}000$）；显存与内存占用采用二进制 `KiB / MiB / GiB`（底数 $1{,}024$）；完整全局符号基准见[附录 A](20_appendix-symbols-math.md)。

### 本章关卡与全书按需数学路线总览

| 关卡与定位 | 章节归口 | 核心数学与信号工具 | 直接解锁范围 |
|---|---|---|---|
| **关卡 1A**（零门槛基石） | 本章 [§0.1](#sec-0-1) | 采样定理与混叠、均匀 PCM 信噪比、码率算术、分贝标度、点积余弦、稳定 Softmax、交叉熵与 KL 散度 | 第 1 章速率鸿沟、全书延迟/成本与指标账本 |
| **关卡 1B**（时频与序列底座） | 本章 [§0.2](#sec-0-2) | 复相量与 STFT、Hann 窗 NOLA/COLA 重建、三角梅尔滤波聚合、1D 因果卷积感受野递推、缩放点积注意力与 1D RoPE | 第 2 章听觉前端、第 3～4 章卷积与注意力底座 |
| **关卡 2a / 2b**（专用主干即时推导） | 第 3～6 章主讲节（索引见 [§0.3.1](#sec-0-3-1)） | VQ-VAE / STE / RVQ / FSQ（第 3 章）、Delay Pattern / 3D TMRoPE / GQA 显存（第 4 章）、CTC 动态规划（第 5 章）、OT-CFM 流匹配与 CFG（第 6 章） | 第 3～14 章核心架构、训练与实时工程主线 |
| **关卡 3**（按需高阶证明） | [附录 C](22_appendix-advanced-math.md) | 序列级 RL 方差比、吸收态离散扩散 ELBO、InfoNCE/FAD、FOA 球谐旋转、Kingman 排队尾延迟、海森迹量化位宽分配 | 前沿扩展专题与高阶选读节（首遍阅读可跳过） |

### DSP 与纯文本大模型双背景自检跳读表

| 读者背景 | 可快速扫读的小节 | 重点精读的小节 | 跳过前的三秒自检标准 |
|---|---|---|---|
| **零基础初学者** | 无（建议顺序通读） | §0.1 ～ §0.3 全部内容 | 跑通 `E00-01` ～ `E00-08` 并核对 2 组锚点手算 |
| **传统语音与 DSP 工程师** | §0.1.1–§0.1.2、§0.2.1 | §0.1.3–§0.1.4、§0.2.3–§0.2.5 | 能解释分贝均值陷阱，并写出 Softmax 平移不变性与因果注意力掩码 |
| **纯文本 LLM 工程师** | §0.1.3–§0.1.4、§0.2.4 | §0.1.1–§0.1.2、§0.2.1–§0.2.3、§0.2.5 | 能区分 NOLA 与 COLA 重建条件，并递推多层步长卷积感受野 |
| **架构与产品决策者** | §0.2 细节推导 | §0.1 全节、§0.2.4 注意力复杂度、§0.3.1 索引表 | 能口算 $16\ \mathrm{kHz}$ PCM 与 $12.5\ \mathrm{Hz}$ 离散 token 的码率与序列长度比 |

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 采样混叠、均匀 PCM 信噪比与分贝标度（[§0.1](#sec-0-1)） | 式 (0-1) ～ 式 (0-3) | 图 88、图 1 | [`E00-01`](#e00-01) |
| 向量点积、数值稳定 Softmax、交叉熵与非对称 KL 散度（[§0.1](#sec-0-1)） | 式 (0-4) ～ 式 (0-6) | — | [`E00-02`](#e00-02)、[`E00-03`](#e00-03) |
| STFT、Hann 窗 NOLA/COLA 重建与对数梅尔投影（[§0.2](#sec-0-2)） | 式 (0-7) ～ 式 (0-9) | 图 89、图 2 | [`E00-04`](#e00-04)、[`E00-05`](#e00-05) |
| 1D 因果卷积感受野递推、因果注意力与 1D RoPE（[§0.2](#sec-0-2)） | 式 (0-10) ～ 式 (0-12) | 图 145、图 3、图 90、图 4 | [`E00-06`](#e00-06) ～ [`E00-08`](#e00-08) |

---

<a name="sec-0-1"></a>

## 0.1 关卡 1A：采样定理、量化信噪比、分贝与信息论概率

本节只使用实数代数、单变量积分与离散概率，不引入任何复数或反向传播梯度。读完本节即可进入[第 1 章](01_problem-definition.md)。先看图 88，建立全书数学关卡与章节依赖的全局坐标。

![图88 四关卡数学进阶路线与全书章节依赖地图](../figures/fig88_concept_gate_roadmap.png)

读图 88 时按从左到右把握三层递进关系：左端**关卡 1A → 1B** 构成本章最小信号与注意力底座；中段**关卡 2a → 2b** 在第 3～6 章遇到具体模块时就地推导离散量化、多流延迟、CTC 与流匹配；右端紫色虚线**关卡 3** 收录于[附录 C](22_appendix-advanced-math.md) 供高阶章节按需查阅。

<a name="sec-0-1-1"></a>

### 0.1.1 采样定理与奈奎斯特混叠折叠

麦克风捕捉的连续声压记为实函数 $x_{\mathrm{c}}(t_{\mathrm{c}})$。真实人声与音乐的能量按频段分工明确：

| 声学频段 | 典型频率范围 | 承载的听觉信息 | 对应的工程采样率（$f_s$） |
|---|---|---|---|
| **基频音高（$f_0$）** | $85\text{–}300\ \mathrm{Hz}$ | 说话人性别、语调起伏与汉语四声 | $8\ \mathrm{kHz}$ 电话窄带即可保留 |
| **元音共振峰（$F_1\text{–}F_3$）** | $300\text{–}3400\ \mathrm{Hz}$ | `/a/ /i/ /u/ /e/` 字词清晰度主干 | $8\ \mathrm{kHz}$ 电话勉强可懂 |
| **清擦音与气音** | $4000\text{–}8000\ \mathrm{Hz}$ | `s / sh / f / x` 齿音锐度与自然度 | **$16\ \mathrm{kHz}$ 语音 AI 标准**（上限 $8\ \mathrm{kHz}$） |
| **泛音与音乐空气感** | $8000\text{–}20000\ \mathrm{Hz}$ | 乐器金属泛音、录音室临场感 | **$24 / 48\ \mathrm{kHz}$ 编解码与音乐标准** |

计算机按固定周期 $T_s = 1 / f_s$ 等距读取离散序列 $x[n] = x_{\mathrm{c}}(n / f_s)$（$n \in \mathbb{Z}$，$f_s$ 单位 $\mathrm{Hz}$）。若采样过疏，高频正弦波在采样点上的取值会与某条低频正弦波完全重合，产生不可逆的**频谱混叠（Aliasing）**。设实余弦波频率 $f > 0$，对任意整数 $k \in \mathbb{Z}$ 与折叠频率 $f' = k f_s \pm f$，在 $t_{\mathrm{c}} = n / f_s$ 处由余弦函数的 $2\pi$ 周期性与偶对称性可得：

$$x'[n] = \cos\!\left(2\pi(k f_s \pm f)\frac{n}{f_s}\right) = \cos\!\left(2\pi k n \pm \frac{2\pi f n}{f_s}\right) = \cos\!\left(\frac{2\pi f n}{f_s}\right) = x[n].$$

因此任何超出**奈奎斯特频率** $f_{\mathrm{Nyq}} = f_s / 2$ 的分量都会折叠回主频带 $[0, f_s / 2]$：

$$\begin{aligned}
f_{\max} &< \frac{f_s}{2} \quad \text{(Nyquist sampling condition)},\\
f_{\mathrm{alias}}(f, f_s) &= \bigl\lvert f - k f_s \bigr\rvert,\qquad k = \operatorname{round}\!\left(\frac{f}{f_s}\right) \in \mathbb{Z}.
\end{aligned}\tag{0-1}$$

当 $0 \le f < f_s/2$ 时，$k=0$，$f_{\mathrm{alias}}=f$。在临界点 $f=f_s/2$，无论半整数舍向哪边，折回频率都等于原频率，但无法恢复任意相位。零初相正弦的采样值为 $\sin(\pi n)=0$，换成余弦则为 $(-1)^n$。当 $f=f_s$ 时，$k=1$，所有采样值恒定。

几何上，$k = \operatorname{round}(f/f_s)$ 选取最接近 $f$ 的整数倍频 $k f_s$，令余频 $\lvert f - k f_s\rvert \le f_s/2$ 落回主带；偶数奈奎斯特区（如第 2 区 $[f_s/2, f_s]$）折叠伴随反相，奇数区（第 1、3、…区）保持同相。

对照图 1(a) 电话窄带 $f_s = 8\ \mathrm{kHz}$（$f_{\mathrm{Nyq}} = 4\ \mathrm{kHz}$）采集 $f = 6.5\ \mathrm{kHz}$ 正弦波：$k = \operatorname{round}(6.5/8) = 1$，视在频率折返至 $\lvert 6.5 - 8.0\rvert = \mathbf{1.5\ \mathrm{kHz}}$。

由正弦奇对称性 $\sin(2\pi\cdot 6.5\,n/8) = \sin(2\pi n - 3\pi n/8) = -\sin(3\pi n/8)$，代入 $n=0,1,2,3$ 得 $0, -0.9239, -0.7071, +0.3827$，与反相 $1.5\ \mathrm{kHz}$ 正弦波逐点重合。**失效边界**：降采样前只要 $f_s'/2$ 以上仍有非零能量，混叠分量便与基带永久叠加，事后数字低通滤波无法分离（试听 `ch00_alias_folded_4k.wav`），故抗混叠滤波必须在采样或抽样前施加。

![图1 奈奎斯特欠采样时域混叠折返与均匀 PCM 位深信噪比对比](../figures/fig01_ch00_sampling_aliasing.png)

读图 1 时重点核对三处细节：（1）左图（a）深绿色采样点同时落在 $6.5\ \mathrm{kHz}$ 蓝实线与 $1.5\ \mathrm{kHz}$ 红虚线上，直观展示欠采样不可逆混叠；（2）右图（b）均匀 PCM 实测信噪比沿 $6.02 B_{\mathrm{bit}} + 1.76\ \mathrm{dB}$ 理论蓝线每比特抬升 $+6.02\ \mathrm{dB}$；（3）最左端 $B_{\mathrm{bit}}=4$ 红方块略低于理论直线，预示低位深下均匀白噪声假设开始失效。

<a name="sec-0-1-2"></a>

### 0.1.2 均匀 PCM 量化信噪比、码率算术与分贝标度

脉冲编码调制（PCM）将连续幅值 $[-A_{\max}, +A_{\max}]$ 均匀划分为 $2^{B_{\mathrm{bit}}}$ 个台阶，步长 $\Delta_{\mathrm{pcm}} = 2 A_{\max} / 2^{B_{\mathrm{bit}}}$。

在高分辨率无削波假设下，舍入误差服从均匀分布 $e \sim \mathcal{U}[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$。

由定积分算得噪声功率 $\sigma_e^2 = \int_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2}\frac{e^2}{\Delta_{\mathrm{pcm}}}\,\mathrm{d}e = \frac{1}{\Delta_{\mathrm{pcm}}}\bigl[\frac{e^3}{3}\bigr]_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2} = \frac{\Delta_{\mathrm{pcm}}^2}{12} = \frac{A_{\max}^2}{3\cdot 2^{2B_{\mathrm{bit}}}}$。

满量程正弦波 $A_{\max}\sin(2\pi f t_{\mathrm{c}})$ 的周期平均功率为 $P_s = A_{\max}^2 / 2$，代入 $\sigma_e^2$ 并消去 $A_{\max}^2$，可导出**满量程正弦波量化信噪比（SQNR）**：

$$\begin{aligned}
\mathrm{SQNR}_{\mathrm{lin}} &= \frac{P_s}{\sigma_e^2} = \frac{A_{\max}^2 / 2}{\Delta_{\mathrm{pcm}}^2 / 12} = \frac{A_{\max}^2 / 2}{A_{\max}^2 / (3\cdot 2^{2B_{\mathrm{bit}}})} = \frac{3}{2}\cdot 2^{2B_{\mathrm{bit}}},\\
\mathrm{SQNR}_{\mathrm{dB}} &= 10\log_{10}\!\left(\frac{3}{2}\right) + 20 B_{\mathrm{bit}}\log_{10} 2 \approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}.
\end{aligned}\tag{0-2}$$

每增加 $1$ 比特，台阶减半、噪声方差降至 $1/4$，SQNR 提升 $+6.02\ \mathrm{dB}$：$8$-bit 为 $49.93\ \mathrm{dB}$，$16$-bit 为 $98.09\ \mathrm{dB}$。

一般语音峰均比 $\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}(A_{\max}/x_{\mathrm{rms}})$ 常达 $10\text{–}15\ \mathrm{dB}$，信号功率为 $P_s = x_{\mathrm{rms}}^2 = A_{\max}^2\cdot 10^{-\mathrm{CF}_{\mathrm{dB}}/10}$。

代入 $\sigma_e^2$ 得 $\mathrm{SQNR}_{\mathrm{dB}} = 6.0206\,B_{\mathrm{bit}} + 10\log_{10}(3) - \mathrm{CF}_{\mathrm{dB}} \approx 6.0206\,B_{\mathrm{bit}} + 4.7712 - \mathrm{CF}_{\mathrm{dB}}$，满幅正弦 $\mathrm{CF}_{\mathrm{dB}} = 3.0103$ 恰好还原 $+1.7609\ \mathrm{dB}$。

**失效边界**：当位深 $B_{\mathrm{bit}} \le 4$、弱信号仅占极少台阶或幅值超出 $\pm A_{\max}$ 发生削波时，均匀白噪声误差假设失效，量化误差退化为与信号强相关的谐波毛刺（见图 1b $B_{\mathrm{bit}}=4$ 及 `ch00_pcm_4bit_quant.wav`）。

由此可并排对比 $C$ 声道原始 PCM、离散神经编解码器（帧率 $f_r$、$Q$ 层码本词表 $V_q$）的十进制通信码率，以及功率比与等阻抗幅值比（$P \propto \lvert A\rvert^2$）的**分贝（$\mathrm{dB}$）换算律**：

$$\begin{aligned}
R_{\mathrm{PCM}} &= f_s \cdot B_{\mathrm{bit}} \cdot C\ \mathrm{bps}, \qquad R_{\mathrm{tok}} = f_r \sum_{q=1}^{Q}\log_2 V_q\ \mathrm{bps},\\
G_{\mathrm{dB}} &= 10\log_{10}\!\left(\frac{P_2}{P_1}\right) = 20\log_{10}\!\left(\frac{\lvert A_2\rvert}{\lvert A_1\rvert}\right).
\end{aligned}\tag{0-3}$$

| 音频表示形态 | 速率与位宽/码本规格 | 精确十进制码率 | 相对 16 kHz PCM 压缩比 |
|---|---|---:|---:|
| **16 kHz 语音 AI 标准 PCM** | $16000\ \mathrm{Hz},\ 16\text{-bit}$ 单声道 | $256.00\ \mathrm{kbps}$ | $1.0\times$（基准） |
| **24 kHz 编解码输入 PCM** | $24000\ \mathrm{Hz},\ 16\text{-bit}$ 单声道 | $384.00\ \mathrm{kbps}$ | $0.67\times$ |
| **Mimi 实时 8 码本（第 3 章）** | $12.5\ \mathrm{Hz},\ Q=8,\ V_q=2048$（$11\ \mathrm{bit}$） | **$1.10\ \mathrm{kbps}$** | **$232.7\times$** |
| **GLM-4-Voice 单码本（第 3 章）** | $12.5\ \mathrm{Hz},\ Q=1,\ V_1=16384$（$14\ \mathrm{bit}$） | **$0.175\ \mathrm{kbps}$** | **$1462.9\times$** |

注意**分贝多帧平均陷阱**：由于 $\log_{10}$ 严格凹，Jensen 不等式保证先取分贝再算术平均恒低估真实平均功率，例如 $0\ \mathrm{dB}$（$P_1=1$）与 $20\ \mathrm{dB}$（$P_2=100$）两帧的真实平均能量为 $10\log_{10}(50.5) = \mathbf{17.03\ \mathrm{dB}}$，直接均分分贝却误得 $10.0\ \mathrm{dB}$（低估逾 $7\ \mathrm{dB}$）。聚合多帧能量指标时务必**先在线性功率域求均值，最后一步再转分贝**。

**本章 4 段确定性试听对照（点播前请先调低音量）**

| 试听音频文件 | 信号配置与物理现象 | 时长与听感核对重点 |
|---|---|---|
| [`ch00_alias_clean_16k.wav`](../codes/chapters/ch00/audio/ch00_alias_clean_16k.wav) | 混叠组 · $16\ \mathrm{kHz}$ 洁净上行扫频 | `0.80 s`：音高随时间单调平滑上升 |
| [`ch00_alias_folded_4k.wav`](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav) | 混叠组 · 无抗混叠滤波 $4\times$ 抽样至 $4\ \mathrm{kHz}$ | `0.80 s`：越过 $2\ \mathrm{kHz}$ 后音高诡异“折返下滑”再弹起 |
| [`ch00_pcm_16bit.wav`](../codes/chapters/ch00/audio/ch00_pcm_16bit.wav) | 量化组 · $16$-bit 均匀 PCM（实测 SQNR `90.78 dB`） | `0.80 s`：底噪完全不可闻，和弦纯净顺滑 |
| [`ch00_pcm_4bit_quant.wav`](../codes/chapters/ch00/audio/ch00_pcm_4bit_quant.wav) | 量化组 · $4$-bit 16 台阶量化（实测 SQNR `18.36 dB`） | `0.80 s`：叠加强烈颗粒沙沙声与低位深相关谐波毛刺 |

<a name="sec-0-1-3"></a>

### 0.1.3 实向量点积、余弦相似度与数值稳定 Softmax

音频编码器与语言模型把每一帧声音或每一个 token 表示为向量 $\mathbf{a}, \mathbf{b} \in \mathbb{R}^d$。衡量两个非零向量方向一致性的标准工具是剔除模长干扰的**余弦相似度**：

$$\langle \mathbf{a}, \mathbf{b}\rangle = \mathbf{a}^\top \mathbf{b} = \sum_{i=1}^{d} a_i b_i, \qquad \cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\lVert\mathbf{a}\rVert_2\,\lVert\mathbf{b}\rVert_2} \in [-1, 1], \qquad \lVert\mathbf{a}\rVert_2 = \sqrt{\sum_{i=1}^{d} a_i^2}.\tag{0-4}$$

模型输出层给出未归一化的实数打分向量 $\mathbf{z} \in \mathbb{R}^V$，经温度 $T_{\mathrm{temp}} > 0$（区分序列长度 $T$）的 **Softmax** 映射为概率分布。

在半精度 `float16`（上限 $65504$，$\exp(12)$ 已上溢）下，直接求指数会产出 `inf / inf = NaN`。令分子分母同乘 $\exp(-m / T_{\mathrm{temp}})$（$m = \max_k z_k$），可推出等价且防上溢的**平移不变稳定 Softmax** 与 **LogSumExp**：

$$\begin{aligned}
p_i &= \operatorname{softmax}_i(\mathbf{z}; T_{\mathrm{temp}}) = \frac{\exp\!\bigl((z_i - m)/T_{\mathrm{temp}}\bigr)}{\sum_{j=1}^{V}\exp\!\bigl((z_j - m)/T_{\mathrm{temp}}\bigr)}, \qquad m = \max_{1 \le k \le V} z_k,\\
\operatorname{LSE}(\mathbf{z}; T_{\mathrm{temp}}) &= m + T_{\mathrm{temp}}\ln\sum_{j=1}^{V}\exp\!\bigl((z_j - m)/T_{\mathrm{temp}}\bigr).
\end{aligned}\tag{0-5}$$

对有限打分，减去最大值后每个指数都不超过 1，且至少有一项为 1。若有 $r$ 项并列最大，$T_{\mathrm{temp}}\to0^+$ 时每项获得 $1/r$，其余项趋于零。例如 $[2,2,1]$ 的极限为 $[0.5,0.5,0]$。只有最大项唯一时才得到独热分布。高温极限则是均匀分布。

平移能限制单项大小。极小项在有限精度下仍可能舍入为零，求和也可能溢出。例如七万个相同打分平移后均为零，各项指数均为 1。用 `float16` 求和会超过 65504，改用 `np.sum(terms, dtype=np.float32)` 得 70000。

<a name="sec-0-1-4"></a>

### 0.1.4 信息熵、交叉熵、KL 散度、困惑度与锚点手算 0-1

给定真实分布 $\mathbf{p}$ 与模型预测分布 $\mathbf{q}$，取自然对数底，单位为 $\mathrm{nats}$（$1\ \mathrm{nat} \approx 1.4427\ \mathrm{bits}$），**香农熵** $H(\mathbf{p})$、**交叉熵** $H(\mathbf{p}, \mathbf{q})$、**KL 散度** $D_{\mathrm{KL}}(\mathbf{p}\parallel \mathbf{q})$ 与**困惑度（Perplexity）**定义为：

$$\begin{aligned}
H(\mathbf{p}) &= -\sum_{i=1}^{V} p_i \ln p_i, \qquad H(\mathbf{p}, \mathbf{q}) = -\sum_{i=1}^{V} p_i \ln q_i = H(\mathbf{p}) + D_{\mathrm{KL}}(\mathbf{p}\parallel \mathbf{q}),\\
D_{\mathrm{KL}}(\mathbf{p}\parallel \mathbf{q}) &= \sum_{i=1}^{V} p_i \ln\!\left(\frac{p_i}{q_i}\right) \ge 0, \qquad \mathrm{PPL} = \exp\!\bigl(\mathcal{L}_{\mathrm{CE}}\bigr).
\end{aligned}\tag{0-6}$$

非负性 $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) \ge 0$ 由吉布斯不等式与 $\ln u \le u - 1$ 证得：$-D_{\mathrm{KL}} = \sum_{i:p_i>0} p_i \ln(q_i/p_i) \le \sum_i q_i - \sum_i p_i = 0$，仅当 $\mathbf{p}=\mathbf{q}$ 时取等。

当真实标签为独热类别 $y \in \{0, \dots, V-1\}$ 时，将式 (0-5) 代入交叉熵得 $\mathcal{L}_{\mathrm{CE}}(\mathbf{z}, y) = -\ln\frac{e^{z_y-m}}{\sum_j e^{z_j-m}} = (m + \ln Z) - z_y = \operatorname{LSE}(\mathbf{z}; 1) - z_y$。

同时注意 **KL 散度的方向不对称性**：前向 $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ 呈均值覆盖特性，凡 $p_i > 0$ 处若 $q_i \to 0$ 则代价发散；蒸馏与强化学习常用的反向 $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p})$ 呈模态锁定特性，允许 $\mathbf{q}$ 聚焦主峰。

> **锚点手算 0-1：三分类稳定 Softmax、交叉熵与困惑度（$T_{\mathrm{temp}}=1$）**
>
> 设词表 $V = 3$，logits $\mathbf{z} = [2.0, 1.0, 0.0]^\top$，真实类别 $y = 0$（$z_0 = 2.0$）：
>
> 1. **平移稳定化**：$m = 2.0$，平移向量 $\mathbf{z} - m = [0.0, -1.0, -2.0]^\top$；若给 $\mathbf{z}$ 整体加 $+1000$，平移结果分毫不差。
> 2. **配分函数与概率**：$e^0 = 1.000000$，$e^{-1} \approx 0.367879$，$e^{-2} \approx 0.135335$，和 $Z = 1.503215$；归一化得 $\mathbf{q} \approx [\mathbf{0.665241},\ 0.244728,\ 0.090031]^\top$。
> 3. **交叉熵与困惑度**：$\mathcal{L}_{\mathrm{CE}} = (m + \ln Z) - z_0 = (2.0 + \ln 1.503215) - 2.0 = \mathbf{0.407606\ \mathrm{nats}}$（折合 $0.588051\ \mathrm{bits}$），困惑度 $\mathrm{PPL} = e^{0.407606} = \mathbf{1.503215}$（介于确定无疑的 $1$ 与三选一盲猜的 $3$ 之间）。

<a name="sec-0-2"></a>

## 0.2 关卡 1B：时频分析、因果卷积感受野、注意力与 1D 旋转位置编码

语音的共振峰随时间快速演化，全局傅里叶变换无法定位“哪一毫秒发出了哪个音素”，而纯局部卷积又难以关联跨秒级的语义上下文。本节补齐连接波形前端与序列主干的四块基石：短时傅里叶变换与完美重建、三角梅尔滤波聚合、一维因果步长/空洞卷积感受野递推，以及缩放点积注意力与 1D RoPE。

<a name="sec-0-2-1"></a>

### 0.2.1 复相量、DFT、STFT 与 Hann 窗 NOLA/COLA 重建

由欧拉公式 $e^{\mathrm{j}\theta} = \cos\theta + \mathrm{j}\sin\theta$（$\mathrm{j}^2 = -1$），复相量在单位圆上旋转即可同时记录特定频率的**幅度**与**相位**。对非平稳波形 $x[n]$ 施加长度为 $N_{\mathrm{win}}$ 的窗函数 $w[m]$，每次滑动**帧移（Hop Size）** $H$ 个采样点截取第 $\ell$ 帧并做 $N_{\mathrm{fft}}$ 点离散傅里叶变换，便得到**短时傅里叶变换（STFT）**：

$$\begin{aligned}
X[k, \ell] &= \sum_{m=0}^{N_{\mathrm{win}}-1} x[\ell H + m]\,w[m]\,e^{-\mathrm{j}2\pi k m / N_{\mathrm{fft}}}, \qquad k \in \left\{0, \dots, \frac{N_{\mathrm{fft}}}{2}\right\},\\
\lvert X[k, \ell]\rvert &= \sqrt{(\operatorname{Re} X[k,\ell])^2 + (\operatorname{Im} X[k,\ell])^2}, \qquad \angle X[k, \ell] = \operatorname{atan2}\!\bigl(\operatorname{Im} X[k,\ell],\ \operatorname{Re} X[k,\ell]\bigr).
\end{aligned}\tag{0-7}$$

以 $4$ 点矩形窗信号 $x=[1,0,-1,0]$ 手算式 (0-7)：$X[1] = 1 - (-1) = 2 = X^*[3]$，幅值为 $2$、相位为 $0$。由于实信号的傅里叶谱满足共轭对称 $X[N_{\mathrm{fft}}-k, \ell] = X^*[k, \ell]$，工程上只需保留前 $N_{\mathrm{fft}}/2 + 1$ 个非负频点（`rfft`）。时间分辨率 $\Delta t = N_{\mathrm{win}}/f_s$ 与频率间隔 $\Delta f = f_s/N_{\mathrm{fft}}$ 受 **Gabor 时频不确定性原理**制约，无法同时无限加细（图 89）。

![图89 Gabor 时频不确定性原理：短窗、标准窗与长窗的三栏铺砌与多分辨率 STFT 动机](../figures/fig89_concept_stft_uncertainty.png)

读图 89 可见：左栏 `5 ms` 极短窗精确定位爆破音瞬态却在频域糊成宽带；中栏 `25 ms / 10 ms` 在 $16\ \mathrm{kHz}$ 下取 $N_{\mathrm{win}}=400, H=160$（$100\ \mathrm{Hz}$ 帧流），兼顾清辅音瞬态与共振峰包络，成为语音识别与大模型前端的黄金默认配置；右栏 `64 ms` 长窗看清密集谐波却模糊了时间边界——这正是第 3、6 章声码器采用**多分辨率 STFT 损失**同时架设三把标尺的原因。

以**周期型（DFT-even）Hann 窗**为例，分析和合成都用同一实窗 $w$。对未经修改的复数谱补齐共轭频点，逐帧逆变换得到 $\tilde{x}_\ell[m]=x[\ell H+m]w[m]$。再乘一次窗并将重叠帧相加，每个采样点就带上了平方窗之和 $W_2[n]$。**加权重叠相加（WOLA）**用这个和做归一化。

$$\begin{aligned}
w_{\mathrm{Hann}}[m] &= 0.5 - 0.5\cos\!\left(\frac{2\pi m}{N_{\mathrm{win}}}\right), \qquad m \in \{0, \dots, N_{\mathrm{win}}-1\},\\
\hat{x}[n] &= \frac{\sum_{\ell} \tilde{x}_\ell[n - \ell H]\,w[n - \ell H]}{W_2[n]}, \qquad W_2[n] = \sum_{\ell} w^2[n - \ell H] > 0.
\end{aligned}\tag{0-8}$$

在要重建的区间内，**非零重叠相加（NOLA）**要求 $W_2[n]>0$。此时式 (0-8) 的分子为 $x[n]W_2[n]$，精确运算可还原 $x[n]$。`E00-04` 取 $N_{\mathrm{win}}=400,H=160$（重叠 $60\%$），内部区间 $W_2[n]\in[0.85,1.02]$，最大重建误差小于 $10^{-13}$。该误差取决于数值精度和窗的覆盖情况。

这里把**恒定重叠相加（COLA）**条件施加在分析窗与合成窗的乘积 $w^2$ 上。令 $\phi_m = 2\pi m/N_{\mathrm{win}}$，展开得 $w_{\mathrm{Hann}}^2[m] = \frac{3}{8} - \frac{1}{2}\cos\phi_m + \frac{1}{8}\cos(2\phi_m)$。取 $75\%$ 重叠（$H=N_{\mathrm{win}}/4=100$）时，叠加的 $4$ 个相位相差 $\frac{\pi}{2}$，余弦与倍频余弦项分别抵消为零，仅余常数 $W_2[n] = 4\times\frac{3}{8} = 1.5$，故须将 $2/3$ 预乘进合成窗或做 WOLA 除法。

严格抵消依赖周期型窗除以 $N_{\mathrm{win}}$（DFT-even）而非 $N_{\mathrm{win}}-1$，使相邻帧相位等分 $2\pi$。若改用 $50\%$ 重叠（$H=N_{\mathrm{win}}/2$），线性窗和恒为 $1$（线性 COLA），但平方窗中的 $\cos(2\phi_m)$ 同相叠加，使 $W_2[n] = 0.75 + 0.25\cos(4\pi n/N_{\mathrm{win}}) \in [0.5, 1.0]$，仅满足 NOLA；零重叠 $H=400$ 在接缝处 $w[0]=0$，NOLA 失效且采样值丢失。

<a name="sec-0-2-2"></a>

### 0.2.2 梅尔三角滤波器组聚合与不可逆相位抹除

人耳耳蜗对低频音高极其敏锐、对高频则呈对数钝化。通过非线性**梅尔频率映射** $m(f) = 2595\log_{10}(1 + f/700)$（`HTK` 与 `Slaney` 跨库差异见[第 2 章 §2.1](02_acoustic-frontends-ssl.md#sec-2-1)），在梅尔轴等距布设 $B_{\mathrm{mel}}$ 个三角形构成矩阵 $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times (N_{\mathrm{fft}}/2+1)}$，左乘功率谱并取对数便得到**对数梅尔谱**：

$$\mathbf{M}_{\mathrm{mel}} = \ln\!\Bigl(\max\!\bigl(\mathbf{W}_{\mathrm{mel}}\,\lvert \mathbf{X}\rvert^2,\ \varepsilon\bigr)\Bigr) \in \mathbb{R}^{B_{\mathrm{mel}} \times L_{\mathrm{frm}}}, \qquad \varepsilon > 0.\tag{0-9}$$

用 `5` 个线性频点 $[0,1,2,3,4]\ \mathrm{kHz}$（功率 $\mathbf{p}=[0,4,10,6,2]^\top$）压成 `2` 个梅尔带即可看透式(0-9)：第 1 行权重 $[0,1,0,0,0]$ 提取 $e_1 = 4$，第 2 行权重 $[0,0,1,0.5,0]$ 聚合 $e_2 = 10 + 3 = 13$，取对数得 $[\ln 4, \ln 13]^\top \approx [1.386, 2.565]^\top$。取对数既契合人耳对数响度律，又把发声源—声道频域乘积 $E(f)H(f)$ 拆成线性可加的 $\ln\lvert E\rvert + \ln\lvert H\rvert$。

但式(0-9)发生了**两次不可逆信息丢失**：一是 $\lvert X[k,\ell]\rvert^2$ 彻底抹除了复相位 $\angle X[k,\ell]$；二是 $\mathbf{W}_{\mathrm{mel}}$ 将 $201$ 个频点（$N_{\mathrm{fft}}=400$）欠定压缩为 $80$ 或 $128$ 维（仅压缩频率维，**时间帧率 $f_s/H$ 毫厘不变**）。因此对数梅尔谱无法通过线性逆变换还原波形，这正是合成端必须引入神经声码器的物理根源。

![图2 周期 Hann 平方窗 NOLA 与 75% 常数 COLA 对照、40 通道 HTK 梅尔滤波器组与对数梅尔谱](../figures/fig02_ch00_stft_cola_mel.png)

读图 2 三栏对照：（a）$75\%$ 重叠绿实线恒为 $1.50$（常数 COLA），$60\%$ 重叠蓝虚线虽微幅起伏但严格大于零（满足 NOLA，WOLA 均方根误差 `5.3e-17`）；（b）梅尔三角滤波器低频窄密、高频宽疏；（c）四元音 `/a/ → /i/ → /u/ → /e/` 的 $100\ \mathrm{Hz}$ 对数梅尔谱清晰呈现水平蜿蜒的共振峰能量轨迹。

<a name="sec-0-2-3"></a>

### 0.2.3 一维步长卷积、空洞扩张、因果填充与感受野递推

自监督编码器（wav2vec 2.0）与神经音频编解码器（DAC、Mimi）常直接用 $L_{\mathrm{lyr}}$ 层**一维步长/空洞卷积**把高频波形下采样为低帧率潜序列。设第 $l$ 层核宽 $k_l$、步长 $s_l$、扩张率 $d_l$。在实时流式推理中，当前步不能读取未来采样点，须采用**纯左侧因果填充** $p_l^{\mathrm{left}} = (k_l - 1)d_l$（右侧补零为 $0$）。记初始 $S_0 = 1, R_0 = 1$，则第 $l$ 层输出帧之间的原始采样点间隔（**累积步长** $S_l$）与单个输出帧覆盖的原始波形跨度（**感受野** $R_l$）满足通用闭式递推：

$$\begin{aligned}
y^{(l)}[t] &= \sum_{m=0}^{k_l - 1} w^{(l)}[m]\,u^{(l-1)}\!\bigl[t\cdot s_l - (k_l - 1)d_l + m\cdot d_l\bigr],\\
S_l &= S_{l-1}\cdot s_l = \prod_{i=1}^{l} s_i, \qquad R_l = R_{l-1} + (k_l - 1)\,d_l\,S_{l-1}.
\end{aligned}\tag{0-10}$$

核对式 (0-10) 的两端点：$m=0$ 读取最早历史位置 $t s_l - (k_l-1)d_l$（说明左填充须为 $p_l^{\mathrm{left}} = (k_l-1)d_l$），$m=k_l-1$ 恰好落在当前位置 $t s_l$，严格杜绝未来泄漏。第 $l$ 层每跨越 $1$ 格输入对应原始波形 $S_{l-1}$ 个采样点，故 $(k_l-1)d_l$ 个间隔在底层伸展 $(k_l-1)d_l S_{l-1}$ 点（两端闭区间已含在 $R_{l-1}$ 内）。图 145 对比了对称填充的未来泄漏与纯左因果填充。

![图145 3 层空洞 1D 卷积感受野对比：对称 Same 填充未来泄漏与严格因果左填充](../figures/fig145_concept_conv1d_causal_padding.png)

读图 145 可见：3 层 `k=3, s=1, d=[1,2,4]` 空洞链总感受野同为 $R_3 = \mathbf{15}$ 点，但左栏对称填充跨越未来 $+7$ 点，右栏严格左补 $2, 4, 8$ 个零，将全部 $15$ 点限制在历史与当下 $[t-14, t]$。

代入 `wav2vec 2.0` 七层前端 `[(10,5,1), (3,2,1)×4, (2,2,1)×2]`（$16\ \mathrm{kHz}$）：第 1 层 $R_1 = 1 + 9\cdot 1 = 10$、$S_1 = 5$；第 2 层须乘前置步长 $S_1$ 而非本层 $S_2=10$，得 $R_2 = 10 + 2\cdot 5 = 20$。

继续递推，七层总步长为 $S_7 = 5 \times 2^6 = \mathbf{320}$（$50\ \mathrm{Hz}$、帧移 $20\ \mathrm{ms}$），感受野沿 $10 \to 20 \to 40 \to 80 \to 160 \to 240 \to \mathbf{400}$ 点（$25.0\ \mathrm{ms}$）逐级扩张。

**失效边界**：若任意一层引入右侧填充，扰动 $n > S_L t$ 处的未来样本就会直接改变输出 $y^{(L)}[t]$，破坏严格因果流式推理。

![图3 多级卷积感受野与步长演化曲线及七大主流音频前端对比](../figures/fig03_ch00_conv_rf_scaling.png)

读图 3 左右对照：（a）步长下采样链与指数空洞链均能令感受野快速扩张，而步长链同时把序列帧率压低 $S_L$ 倍；（b）对比主流音频前端可见，纯卷积局部感受野通常不足两百毫秒。例如 Mimi 前置 10 层 `25 Hz` SEANet 的卷积感受野为 $4{,}280$ 点（$178.33\ \mathrm{ms}$），经 8 层因果注意力与末端 `s=2` 卷积后达 $12.5\ \mathrm{Hz}$（总步长 $1{,}920$）；跨秒级依赖均交由注意力层建模。

<a name="sec-0-2-4"></a>

### 0.2.4 最小缩放点积注意力、因果掩码与增量 KV 复用直觉

一维卷积只看固定局部窗口，而**缩放点积注意力（Scaled Dot-Product Attention）**允许序列任意位置直接检索历史上下文。给定查询 $\mathbf{Q} \in \mathbb{R}^{T_q \times d_k}$、键 $\mathbf{K} \in \mathbb{R}^{T_k \times d_k}$、值 $\mathbf{V} \in \mathbb{R}^{T_k \times d_v}$ 与掩码矩阵 $\mathbf{M} \in \mathbb{R}^{T_q \times T_k}$：

$$\operatorname{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}, \qquad M_{t, s}^{\mathrm{causal}} = \begin{cases}0, & s \le t,\\ -\infty, & s > t.\end{cases}\tag{0-11}$$

除以 $\sqrt{d_k}$ 的统计原因在于：若 $\mathbf{q}, \mathbf{k}$ 各分量独立且零均值单位方差，则点积方差为 $\operatorname{Var}(\mathbf{q}^\top\mathbf{k}) = \sum_{i=1}^{d_k}\operatorname{Var}(q_i)\operatorname{Var}(k_i) = d_k$。

当 $d_k=128$ 时，未缩放标准差达 $\sqrt{128} \approx 11.3$，$2\sigma$ 打分差（$22.6$）即可令 Softmax 逼近 $1 - 1.5\times 10^{-10}$、梯度 $p(1-p) \approx 1.5\times 10^{-10}$ 消失；除以 $\sqrt{d_k}$ 可把方差拉回 $1$。

当 $\mathbf{Q},\mathbf{K},\mathbf{V}$ 同源并叠加上三角 $-\infty$ 掩码 $M_{t,s}^{\mathrm{causal}}$ 时，未来权重归零（因果自注意力）；当 $\mathbf{Q}$ 来自文本而 $\mathbf{K},\mathbf{V}$ 来自声学帧（$T_q \ne T_k$）时即为交叉注意力。

![图90 因果掩码注意力矩阵、分组查询注意力（GQA）与增量 KV Cache 复用机理](../figures/fig90_concept_causal_gqa.png)

读图 90 把握两条关乎全书推理成本的工程铁律：（1）训练或首包并行阶段（Prefill）需计算 $T \times T$ 下三角矩阵，算力随序列长度呈 **$O(T^2)$ 二次方暴涨**——把 $100\ \mathrm{Hz}$ 梅尔帧压到 $12.5\ \mathrm{Hz}$ token（长度缩 $8\times$），注意力开销立降 $64\times$；（2）逐帧自回归解码时将历史键值存入 **KV 缓存**，单步计算降至 $O(T)$，而**分组查询注意力（GQA）**让每组查询头共享同一套 KV 头以成倍削减显存带宽（双流 GQA 精确字节账本在[第 4 章 §4.4](04_multistream-omni-architectures.md#sec-4-4) 展开）。

<a name="sec-0-2-5"></a>

### 0.2.5 一维旋转位置编码（1D RoPE）与锚点手算 0-2

不带位置信息的注意力对词序置换不敏感，而音频与对话流式推理要求模型只关心两帧之间的**相对时间间隔 $n - m$**，不依赖绝对起点。**一维旋转位置编码（1D RoPE）**把偶数维特征两两配对为 $d_k/2$ 个二维子平面（$i \in \{0, \dots, d_k/2 - 1\}$），按逆频率 $\theta_i = B_{\mathrm{rope}}^{-2i/d_k}$（旋转基数 $B_{\mathrm{rope}} \in [10^4, 10^6]$）将位置 $m$ 逆时针旋转 $m\theta_i$：

$$\begin{aligned}
\mathbf{R}_m^{(i)} &= \begin{bmatrix}\cos(m\theta_i) & -\sin(m\theta_i)\\ \sin(m\theta_i) & \cos(m\theta_i)\end{bmatrix}, \qquad \mathbf{R}_m^{(i)\top}\mathbf{R}_n^{(i)} = \begin{bmatrix}\cos((n-m)\theta_i) & -\sin((n-m)\theta_i)\\ \sin((n-m)\theta_i) & \cos((n-m)\theta_i)\end{bmatrix} = \mathbf{R}_{n-m}^{(i)},\\
\bigl(\mathbf{R}_m\mathbf{q}\bigr)^\top\bigl(\mathbf{R}_n\mathbf{k}\bigr) &= \mathbf{q}^\top\bigl(\mathbf{R}_m^\top\mathbf{R}_n\bigr)\mathbf{k} = \mathbf{q}^\top\mathbf{R}_{n-m}\mathbf{k}.
\end{aligned}\tag{0-12}$$

由三角和差公式 $\cos(m\theta_i)\cos(n\theta_i) + \sin(m\theta_i)\sin(n\theta_i) = \cos((n-m)\theta_i)$ 与对应正弦差项，正交旋转满足 $\mathbf{R}_m^{(i)\top}\mathbf{R}_n^{(i)} = \mathbf{R}_{n-m}^{(i)}$，**旋转后的点积严格只依赖相对位移 $n - m$**。三维跨模态物理时钟扩展 `TMRoPE` 将在[第 4 章 §4.3.2](04_multistream-omni-architectures.md#sec-4-3-2) 推导。

各子平面的旋转波长为 $\lambda_i = 2\pi / \theta_i = 2\pi B_{\mathrm{rope}}^{2i/d_k}$。当 $d_k = 128$ 时，最快平面 $\lambda_0 = 2\pi \approx 6.28$ 步（与旋转基数无关），而最慢平面 $i=63$ 在 $B_{\mathrm{rope}} = 10^4 \to 10^6$ 时从约 $5.44\times 10^4$ 步拉长至 $5.06\times 10^6$ 步，将无相位折返的长上下文视界扩展近 $100\times$。

> **锚点手算 0-2：二维平面 RoPE 相对位移不变性一步验证**
>
> 取单平面 $d_k = 2$、角速度 $\theta_0 = \frac{\pi}{2}$（每步旋转 $90^\circ$），设 $\mathbf{q} = [2, 0]^\top$、$\mathbf{k} = [0, 3]^\top$：
>
> - **位置对 $(m=0, n=1)$（相对间隔 $+1$）**：$\mathbf{R}_0\mathbf{q} = [2, 0]^\top$；$\mathbf{R}_1\mathbf{k}$ 将 $[0,3]^\top$ 逆时针转 $90^\circ$ 得 $[-3, 0]^\top$，点积为 $2\times(-3) + 0 = \mathbf{-6}$。
> - **整体平移至 $(m=2, n=3)$（相对间隔仍为 $+1$）**：$\mathbf{R}_2\mathbf{q}$ 转 $180^\circ$ 得 $[-2, 0]^\top$；$\mathbf{R}_3\mathbf{k}$ 转 $270^\circ$ 得 $[3, 0]^\top$，点积同样为 $(-2)\times 3 + 0 = \mathbf{-6}$，严格平移不变。

![图4 1D RoPE 相对距离衰减与帧率/GQA 联合降低长音频 KV 显存](../figures/fig04_ch00_rope_kv_growth.png)

图 4(a) 用相同的 128 维等分量单位向量，观察相隔 0～255 步时的旋转点积 $\frac{1}{64}\sum_{i=0}^{63}\cos(\Delta\cdot\theta_i)$。各子平面余弦波存在相长与相消干涉，曲线并非单调：在 128 步处，基数从 $10^5$ 升到 $10^6$ 时点积反从 0.58218 降至 0.53751，该曲线不能当作任意输入的注意力上界。**失效边界**：推理长度超出训练上限 $T_{\mathrm{train}}$ 而未采用调大旋转基数（ABF）或 YaRN 频域重标定时，未见跨平面相位组合会引发长程注意力崩溃。

图 4(b) 固定层数、头维、并发与精度。帧率从 50 Hz 降到 12.5 Hz，每小时缓存的时间步数减至四分之一。键值头数再从 32 降到 8，每步字节数也减至四分之一。两者合计使一小时 KV 缓存从 87.89 GiB 降到 5.49 GiB，缩小 16 倍。

<a name="sec-0-3"></a>

## 0.3 全书按需数学工具即时索引与 8 道零 GPU 基础练习（E00-01 ～ E00-08）

恭喜读完第 0 章！你已经掌握了进入第 1～2 章所需的全部数学与信号底座。为了彻底消除跨章重复推导，下表列出本章 12 条核心公式及迁入下游主讲章节的专用数学工具位置，遇到时再按需翻阅即可。

<a name="sec-0-3-1"></a>

### 0.3.1 本章公式与后续章节专用数学归口检索表

| 知识模块 | 核心公式或定理 | 唯一主讲归口位置 | 主要服务章节 |
|---|---|---|---|
| 采样与混叠折叠 | 式 (0-1) $f_{\mathrm{alias}} = \lvert f - k f_s\rvert$ | 本章 [§0.1.1](#sec-0-1-1) | 第 1、2、3、12、15、19 章 |
| 均匀 PCM 信噪比、码率与分贝 | 式 (0-2)–(0-3) $6.02 B_{\mathrm{bit}} + 1.76\ \mathrm{dB}$ | 本章 [§0.1.2](#sec-0-1-2) | 第 1、3、12、13 章 |
| 余弦相似度、稳定 Softmax 与交叉熵/KL | 式 (0-4)–(0-6) $\operatorname{LSE}$ 与 $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ | 本章 [§0.1.3](#sec-0-1-3)–[§0.1.4](#sec-0-1-4) | 全书分类、蒸馏与 RL 对齐 |
| STFT、Hann 窗 NOLA/COLA 与对数梅尔投影 | 式 (0-7)–(0-9) WOLA 与 $\mathbf{W}_{\mathrm{mel}}\lvert\mathbf{X}\rvert^2$ | 本章 [§0.2.1](#sec-0-2-1)–[§0.2.2](#sec-0-2-2)，HTK/Slaney 见[第 2 章 §2.1](02_acoustic-frontends-ssl.md#sec-2-1) | 第 2、3、5、6、8 章 |
| 1D 因果步长/空洞卷积感受野递推 | 式 (0-10) $R_l = R_{l-1} + (k_l-1)d_l S_{l-1}$ | 本章 [§0.2.3](#sec-0-2-3) | 第 2、3 章编码器与声码器 |
| 缩放点积注意力与 1D RoPE 相对旋转 | 式 (0-11)–(0-12) $\mathbf{q}^\top\mathbf{R}_{n-m}\mathbf{k}$ | 本章 [§0.2.4](#sec-0-2-4)–[§0.2.5](#sec-0-2-5) | 全书 Transformer 主干 |
| VQ-VAE、直通估计 STE、EMA 死码重启与 RVQ | 承诺损失、旋转技巧、多级残差逼近 | **迁入[第 3 章 §3.1–§3.2](03_neural-codecs-tokenizers.md#sec-3-1)** | 第 3、4、6、8 章离散编解码 |
| 有限标量量化 FSQ / LFQ / BSQ 隐式格点 | 偶数级预平移、混合进制双射与双项熵 | **迁入[第 3 章 §3.2.4](03_neural-codecs-tokenizers.md#sec-3-2-4)**（含图 91） | 第 3、5、6 章单流 Tokenizer |
| 多码本 Delay Pattern、3D TMRoPE 与 GQA 显存账本 | 阶梯延迟步数 $T_a + Q - 1$、音画毫秒时钟、双流 KV | **迁入[第 4 章 §4.1、§4.3.2、§4.4](04_multistream-omni-architectures.md#sec-4-1)** | 第 4、11、13、18 章全模态主干 |
| 连接主义时序分类（CTC）空白折叠与前后向梯度 | $\mathcal{B}$ 折叠算子、前向—后向动态规划与前缀束搜索 | **迁入[第 5 章 §5.1](05_asr-translation-speaker.md#sec-5-1)**（含图 144） | 第 2、5 章语音识别与翻译 |
| 最优传输条件流匹配（OT-CFM）、ODE 积分与 CFG | 直线条件速度场、Euler/Midpoint 阶数、Sway 与 $w_{\mathrm{cfg}}$ | **迁入[第 6 章 §6.2](06_tts-speech-generation.md#sec-6-2)**（含图 92、图 5） | 第 6、8、13、16 章连续生成 |
| 关卡 3 高阶定理与边界证明 | GSPO 方差界、CTMC ELBO、FOA 球谐、Kingman 排队与海森量化 | **按需查阅[附录 C](22_appendix-advanced-math.md)** | 高阶对齐、扩散、阵列与量化 |

<a name="sec-0-3-2"></a>

### 0.3.2 本章练习（E00-01 ～ E00-08）

以下 8 道零 GPU 练习覆盖关卡 1A 与 1B 的全部计算主干，且**严格采用与正文锚点手算不同的全新工程参数**以检验真实迁移能力。在仓库根目录运行：

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --list
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --exercise E00-06 --trace
```

<a id="e00-01"></a>

#### E00-01：宽动态语音下 12-bit 与 24-bit PCM 的有效信噪比及功率/幅值分贝换算

**题目**：设某段带轻声停顿的真实语音峰均比为 $\mathrm{CF}_{\mathrm{dB}} = 12.0\ \mathrm{dB}$。求 `12-bit` 与 `24-bit` 均匀 PCM 在满幅正弦标尺下的理论 SQNR 及该语音下的有效 SQNR，并对比功率放大 $4\times$ 与幅值放大 $4\times$ 的分贝增益。

<details>
<summary>💡 提示</summary>

满幅正弦基准套用式 (0-2)；宽动态真实语音的有效 SQNR 取决于峰均比偏移 $4.7712 - \mathrm{CF}_{\mathrm{dB}}$；分贝换算需区分功率量（$10\log_{10}$）与幅值量（$20\log_{10}$）。

</details>

<details>
<summary>🔑 关键一步</summary>

先写出位深每增加 $1\ \mathrm{bit}$ 带来的量化信噪比增量 $20\log_{10} 2 \approx 6.0206\ \mathrm{dB}$，以及真实语音相对满幅正弦的峰均比落差 $\Delta_{\mathrm{CF}} = 12.0 - 3.0103 = 8.9897\ \mathrm{dB}$；再分别代入 $B_{\mathrm{bit}} \in \{12, 24\}$ 与增益倍数 $4\times$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **`12-bit` / `24-bit` SQNR**：`12-bit` 满幅正弦 **$74.0081\ \mathrm{dB}$**、有效语音 **$65.0184\ \mathrm{dB}$**；`24-bit` 满幅正弦 **$146.2553\ \mathrm{dB}$**、有效语音 **$137.2656\ \mathrm{dB}$**（差值精确为 **$72.2472\ \mathrm{dB}$**）。
- **分贝增益**：功率放大 $4\times \Rightarrow \mathbf{+6.0206\ \mathrm{dB}}$；幅值放大 $4\times \Rightarrow \mathbf{+12.0412\ \mathrm{dB}}$。

</details>

<a id="e00-02"></a>

#### E00-02：高温蒸馏 vs. 常温下的稳定 Softmax、`fp16` 防溢出平移与交叉熵重算

**题目**：区别于锚点手算 0-1，设大边距三分类 logits $\mathbf{z} = [4.0, 1.0, 0.0]^\top$，真实类别 $y = 0$。分别在常温 $T_{\mathrm{temp}} = 1.0$ 与知识蒸馏高温 $T_{\mathrm{temp}} = 2.0$ 下求预测概率 $\mathbf{p}$、交叉熵 $\mathcal{L}_{\mathrm{CE}}$ 与困惑度 $\mathrm{PPL}$，并验证整体平移 $+80.0$（直接取指数在 `float16` 下必溢出）后最大绝对误差为 `0.0`。

<details>
<summary>💡 提示</summary>

为避免 `float16` 指数上溢，先减去最大分量 $m = \max_k z_k = 4.0$，再按温度 $T_{\mathrm{temp}}$ 缩放后计算归一化配分函数 $Z_T = \sum_k \exp((z_k - m)/T_{\mathrm{temp}})$。

</details>

<details>
<summary>🔑 关键一步</summary>

平移后向量为 $[0, -3, -4]^\top$：在 $T_{\mathrm{temp}} = 1.0$ 时配分函数 $Z_1 = 1 + e^{-3} + e^{-4} \approx 1.068103$；在 $T_{\mathrm{temp}} = 2.0$ 时缩放向量变为 $[0, -1.5, -2.0]^\top$，配分函数 $Z_2 = 1 + e^{-1.5} + e^{-2} \approx 1.358465$，且 $\mathcal{L}_{\mathrm{CE}} = \ln Z_T$（因 $z_y = m$）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **常温 $T_{\mathrm{temp}} = 1.0$**：$\mathbf{p}_1 = [\mathbf{0.936240},\ 0.046613,\ 0.017148]^\top$，$\mathcal{L}_{\mathrm{CE}} = \mathbf{0.065884\ \mathrm{nats}}$，$\mathrm{PPL} = \mathbf{1.068103}$。
- **高温 $T_{\mathrm{temp}}=2$** 下，$\mathbf{p}_2=[0.736125,0.164252,0.099624]^\top$，交叉熵为 $0.306356\ \mathrm{nats}$，$\mathrm{PPL}=1/p_{2,0}\approx1.358465$。本题用 `float64` 检验平移 $+80$，最大绝对误差为 0。另用 `float16` 和 `float32` 分别累加七万个 1，比较两种求和精度。

</details>

<a id="e00-03"></a>

#### E00-03：尖锐分布下前向与反向 KL 散度的不对称性量化

**题目**：设高置信真实分布 $\mathbf{p} = [0.90, 0.10]^\top$ 与平坦近似分布 $\mathbf{q} = [0.50, 0.50]^\top$，分别计算前向散度 $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ 与反向散度 $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p})$（单位 $\mathrm{nats}$）。

<details>
<summary>💡 提示</summary>

按式 (0-6) 逐类展开 $\sum_i p_i \ln(p_i / q_i)$；注意对调 $\mathbf{p}, \mathbf{q}$ 时，求期望的概率权重与对数似然比分子分母会同时反转。

</details>

<details>
<summary>🔑 关键一步</summary>

列出两式的精确对数项：$D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = 0.9\ln(0.9/0.5) + 0.1\ln(0.1/0.5)$，而 $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p}) = 0.5\ln(0.5/0.9) + 0.5\ln(0.5/0.1) = 0.5\ln(25/9)$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **前向 KL**：$D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = \mathbf{0.368064\ \mathrm{nats}}$。
- **反向 KL**：$D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p}) = \mathbf{0.510826\ \mathrm{nats}}$（反向散度显著大于前向散度）。

</details>

<a id="e00-04"></a>

#### E00-04：周期 Hann 窗 WOLA 在 60% 重叠（NOLA）与零重叠破裂下的重建对比

**题目**：取 $f_s=16000\ \mathrm{Hz}$，构造 1680 点信号 $x[n]=\sin(2\pi\,440n/f_s)+0.5\cos(2\pi\,1000n/f_s)$。采用 400 点周期 Hann 窗和 400 点 FFT。帧移 160 点时使用全段，帧移 400 点时只用前 1600 点以保留完整帧。两组各去掉首尾 400 点，比较剩余区间的平方窗和最小值和最大重建绝对误差。

<details>
<summary>💡 提示</summary>

完美 WOLA 逆变换的充要条件是式 (0-8) 分母平方窗累加包络处处满足 NOLA（$W_2[n] > 0$），而非必须恒等于常数 COLA；重点检查周期 Hann 窗在帧起点 $m = 0$ 处的取值。

</details>

<details>
<summary>🔑 关键一步</summary>

周期 Hann 窗首点满足 $w_{\mathrm{Hann}}[0] = 0$：当 `hop_length = 160` 时相邻帧 $60\%$ 交叠补偿了零点，使内部 $W_2[n] > 0$；当 `hop_length = 400` 零重叠时，所有边界点 $n = 400k$ 仅由单帧覆盖，导致 $W_2[400k] = 0$ 不可逆抹零。

</details>

<details>
<summary>✅ 最终答案</summary>

- **帧移 160 点**时，对每个样点累加覆盖它的各帧窗值的平方。内部区间 $400\le n<1280$ 的最小值为 0.856762746，最大值为 1.018237254。满足 NOLA，最大重建误差小于 $10^{-13}$。
- **帧移 400 点**时，内部区间 $400\le n<1200$ 的接缝处 $W_2[400k]=0$。每 400 点恰有 11 个正弦周期与 25 个余弦周期，故 $x[400k]=0.5$。重建将这些点置零，最大绝对误差约为 0.5，取决于信号的接缝幅值。

</details>

<a id="e00-05"></a>

#### E00-05：128 维对数梅尔投影的频率维压缩比与时间帧率守恒检验

**题目**：将上述 $16\ \mathrm{kHz}$ 波形经 $N_{\mathrm{fft}}=400, H=160$ 的功率 STFT 投影至现代大模型常用的 $B_{\mathrm{mel}} = 128$ 通道对数梅尔谱（如 Whisper-v3 / Qwen3-ASR 频带数），求单帧频点压缩比、输出矩阵形状与输出时间帧率。

<details>
<summary>💡 提示</summary>

区分频率轴的线性子空间投影与时间轴的分帧步移：左乘梅尔滤波矩阵 $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times F}$ 仅压缩频率行数，不改变时间帧列数 $L_{\mathrm{frm}}$。

</details>

<details>
<summary>🔑 关键一步</summary>

由 $N_{\mathrm{fft}} = 400$ 得单边非负频点数 $F = 400/2 + 1 = 201$，由 $1{,}680$ 点信号在 $N_{\mathrm{win}}=400, H=160$ 下分帧数 $L_{\mathrm{frm}} = (1680 - 400)/160 + 1 = 9$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **输出形状与频域压缩比**：矩阵形状 **`(128, 9)`**，单帧频点压缩比 $201 / 128 \approx \mathbf{1.5703\times}$。
- **时间帧率**：严格守恒为 $16000 / 160 = \mathbf{100.0\ \mathrm{Hz}}$（帧移 $10.0\ \mathrm{ms}$）。

</details>

<a id="e00-06"></a>

#### E00-06：递推音乐编解码器 DAC（44.1 kHz）五级步长骨架的帧率与感受野

**题目**：区别于正文 wav2vec 2.0 算例，给定高保真音频编解码器 **DAC `44.1 kHz`** 的五级一维因果下采样主干 `[(7, 1), (4, 2), (8, 4), (16, 8), (16, 8)]`（扩张率 $d_l = 1$）。用式(0-10) 逐步递推总累积步长 $S_5$、潜空间帧率（$\mathrm{Hz}$）及主干卷积感受野 $R_5$（采样点数与毫秒数）。

<details>
<summary>💡 提示</summary>

按式 (0-10) 从 $S_0 = 1, R_0 = 1$ 自底向上递推：注意每层感受野增量 $(k_l - 1) d_l S_{l-1}$ 必须乘**进入该层前**的旧累积步长 $S_{l-1}$，随后再更新 $S_l = S_{l-1} s_l$。

</details>

<details>
<summary>🔑 关键一步</summary>

前四级递推依次给出 $(R_1,S_1)=(7,1) \to (10,2) \to (24,8) \to (144,64)$；第五级 `(16, 8)` 的感受野增量为 $(16 - 1)\times 64 = 960$ 点，并由 $f_s / S_5$ 与 $R_5 / f_s$ 换算物理帧率与毫秒跨度。

</details>

<details>
<summary>✅ 最终答案</summary>

- **总步长与潜空间帧率**：$S_5 = \mathbf{512}$，帧率 $44100 / 512 = \mathbf{86.1328\ \mathrm{Hz}}$（帧移 $11.61\ \mathrm{ms}$）。
- **五级卷积感受野**：$R_5 = \mathbf{1{,}104}$ 采样点，折合 **$25.0340\ \mathrm{ms}$**。

</details>

<a id="e00-07"></a>

#### E00-07：Mimi 编解码器进入注意力前的 25 Hz 十层 SEANet 真实感受野与 12.5 Hz 总步长

**题目**：Mimi（$f_s = 24\ \mathrm{kHz}$）在进入 8 层因果 Transformer 前包含完整的 **10 层因果 SEANet 卷积链** `[(7,1), (3,1), (8,4), (3,1), (10,5), (3,1), (12,6), (3,1), (16,8), (3,1)]`（$d_l=1$），经注意力后再过一层 `(4, 2)` 因果下采样至 $12.5\ \mathrm{Hz}$。求进入注意力前的累积步长 $S_{\mathrm{pre}}$、纯卷积感受野 $R_{\mathrm{pre}}$（点数与毫秒）及全链路总步长 $S_{\mathrm{tot}}$。

<details>
<summary>💡 提示</summary>

不可漏算 `4` 个残差层 + `1` 个尾层共 `5` 个步长为 `1`、核宽为 `3` 的卷积层——它们虽不改变累积步长 $S$，却会按当时的 $2 S_{l-1}$ 大幅扩张感受野；注意力之后的 `(4, 2)` 层需单独计入总步长。

</details>

<details>
<summary>🔑 关键一步</summary>

10 层前置 SEANet 的步长乘积为 $S_{\mathrm{pre}} = 1\times 1\times 4\times 1\times 5\times 1\times 6\times 1\times 8\times 1 = 960$；逐层累加 $(k_l - 1)S_{l-1}$ 在第 9、10 层分别为 $560 + 15\times 120 = 2{,}360$ 与 $2{,}360 + 2\times 960 = 4{,}280$ 点。

</details>

<details>
<summary>✅ 最终答案</summary>

- **注意力前 10 层纯卷积链**：$S_{\mathrm{pre}} = \mathbf{960}$（前置帧率 **$25.0\ \mathrm{Hz}$**），$R_{\mathrm{pre}} = \mathbf{4{,}280}$ 点（**$178.3333\ \mathrm{ms}$** @ $24\ \mathrm{kHz}$）。
- **全链路总步长**：$S_{\mathrm{tot}} = 960 \times 2 = \mathbf{1{,}920}$（输出帧率 **$12.5\ \mathrm{Hz}$**，帧移 $80.0\ \mathrm{ms}$）。

</details>

<a id="e00-08"></a>

#### E00-08：非对称 $2\times 2$ 因果缩放点积注意力手算与 1D RoPE 相对位移不变性检验

**题目**：设 $d_k = 2$，查询 $\mathbf{Q} = \begin{bmatrix}1 & 1\\ 0 & 1\end{bmatrix}$、键 $\mathbf{K} = \mathbf{I}_2$、值 $\mathbf{V} = \begin{bmatrix}4 & 0\\ 0 & 8\end{bmatrix}$，求施加因果掩码后的注意力权重矩阵 $\mathbf{A}$ 与输出矩阵 $\mathbf{A}\mathbf{V}$。

再对四维向量 $\mathbf{a} = [1.0, 2.0, -1.0, 0.5]^\top, \mathbf{b} = [0.5, -1.5, 2.0, 1.0]^\top$ 验证 $\langle \mathbf{R}_0\mathbf{a}, \mathbf{R}_3\mathbf{b}\rangle = \langle \mathbf{R}_7\mathbf{a}, \mathbf{R}_{10}\mathbf{b}\rangle$。

<details>
<summary>💡 提示</summary>

因果掩码将上三角未来位置 $j > i$ 的打分置为 $-\infty$，使第 $0$ 行无需指数运算即可锁定权重；1D RoPE 利用正交旋转矩阵的群同态性质 $\mathbf{R}_m^\top \mathbf{R}_n = \mathbf{R}_{n-m}$。

</details>

<details>
<summary>🔑 关键一步</summary>

计算缩放打分矩阵 $\mathbf{Q}\mathbf{K}^\top / \sqrt{2}$：第 $0$ 行掩码后为 $[1/\sqrt{2}, -\infty]$；第 $1$ 行为 $[0, 1/\sqrt{2}]$，对应二元 Softmax 权重 $[1/(1+e^{1/\sqrt{2}}),\ e^{1/\sqrt{2}}/(1+e^{1/\sqrt{2}})]$，再右乘 $\mathbf{V} = \mathrm{diag}(4, 8)$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **因果注意力**：权重 $\mathbf{A} \approx \begin{bmatrix}\mathbf{1.0} & \mathbf{0.0}\\ \mathbf{0.330238} & \mathbf{0.669762}\end{bmatrix}$，输出矩阵 $\approx \begin{bmatrix}\mathbf{4.0000} & \mathbf{0.0000}\\ \mathbf{1.3210} & \mathbf{5.3581}\end{bmatrix}$。
- **1D RoPE** 以 10000 为基数，按相邻坐标配对。两组位置的相对位移均为 3，故两个平面分别转 3 和 0.03 弧度。第一对贡献 $-2.5\cos(3)+2.5\sin(3)$，第二对贡献 $-1.5\cos(0.03)+2\sin(0.03)$，相加得 **`1.388447211432`**。位置从 $(0,3)$ 平移至 $(7,10)$ 后点积不变。

</details>
