# 第 0 章 · 声音信号、信息论与序列注意力按需基石

🌐 **简体中文** ｜ [English](../chapters_en/00_math-foundations.md)

> **阅读节奏**：精读 45 分钟（关卡 1A 20 分钟 + 关卡 1B 25 分钟）· 试听 5 分钟 · 微玩具 10 分钟
>
> **LLM 工程师快速差分通道（Skip-to-Audio-Delta）**：如果你已熟练掌握 Softmax、KL 散度、GQA KV Cache 与 1D RoPE，可跳过 §0.1.3–§0.1.4 与 §0.2.4–§0.2.5，只读 **§0.1.1 采样混叠、§0.1.2 量化与波峰因数、§0.2.1–§0.2.2 STFT/Hann COLA/梅尔谱，以及 §0.2.3 因果空洞卷积**，约 20 分钟即可补齐全部声学底座。

语音与全模态大模型横跨声学信号处理、信息论与序列神经网络三套工具。本章只收进读懂第 1～2 章及全书工程账本真正必需的最小数学底座，按“时间采样 → 幅度量化 → 概率分布 → 时频变换 → 因果卷积 → 注意力与位置编码”线性推进；其余专题数学（VQ/RVQ/FSQ、CTC、OT-CFM、TMRoPE 与音频强化学习）都留到各自的主讲章节就地推导，索引见 [§0.3.1](#sec-0-3-1)。

> **零基础 3 分钟认识深度学习 4 个基础零件**（若你已熟悉深度学习训练流程，直接跳到 §0.1）：
>
> - **张量形状 `(B, T, D)`**：把一叠数据想成一摞 Excel 表——`B` 是这一批同时处理的录音条数，`T` 是每条录音切出的时间步行数，`D` 是每一行描述声音特征的列数。
> - **损失、梯度与反向传播**：把训练想成蒙眼下山找最低谷——**损失（Loss）**是当前海拔（越低越准），**梯度**是脚下最陡的下坡方向，**反向传播**把山脚的误差一层层传回去微调参数。
> - **权重矩阵与冻结**：神经网络的参数矩阵就像调音台旋钮，训练就是反复拧旋钮压低损失；**冻结**某个模块等于给这片旋钮扣上透明罩，只调新接上的部分，避免破坏原有能力。
> - **预训练、SFT、蒸馏与对抗训练（GAN）**：预训练是刷海量无答案完形填空练通识；监督微调（SFT）是照标准答案批改；蒸馏是让大老师带小模型抄近道；GAN 是生成器与判别器互相找茬倒逼画质与音质提升。

---

<a name="sec-0-1"></a>

## 0.1 关卡 1A：采样定理、量化与分贝、Softmax 与非对称 KL

自然界的声音是空气压强的连续波动，而计算机只能处理离散数字与有限精度浮点张量。关卡 1A 用四步把连续声波送进概率空间，全程只需要实数、对数和高中三角函数，不涉及复数与反向传播，读完即可直接进入[第 1 章](01_problem-definition.md)。

![图88 四关卡数学进阶路线与全书章节依赖地图](../figures/fig88_concept_gate_roadmap.png)

全书数学按需拆成四关：左侧关卡 1A 与 1B 构成本章底座，中段关卡 2a/2b 在第 3～6 章随用随推，右端高阶证明收纳于[附录 C](23_appendix-advanced-math.md)，初学者不必一次背完全书公式。

<a name="sec-0-1-1"></a>

### 0.1.1 采样定理、奈奎斯特混叠折返与吉布斯现象

电影里高速旋转的车轮常显得在倒转，并不是轮子真的反转，而是摄像机每秒拍的帧数有限——两帧之间辐条转过超过半圈后，人眼会按“转角更短的近路”脑补出低速倒转。麦克风录音面临完全相同的周期规律：每隔 $T_s = 1 / f_s$ 秒记下一次瞬时声压，得到离散序列 $x[n] = x(n T_s)$。

高中三角函数的周期性决定了采样上限：频率每相差一个 $f_s$，相邻采样点的相位差刚好差一整圈 $2\pi$，采出来的正弦数值分毫不差。如果原始高频超过了折叠频率（奈奎斯特频率）$f_{\mathrm{nyq}} = f_s / 2$，它在离散点上就会和某个低频替身逐点重合，发生不可逆的**混叠**：

$$
\begin{aligned}
f_s &> 2 f_{\max}, \\
f_{\mathrm{alias}}(f)
&= \left\lvert f - f_s \cdot
   \operatorname{round}\!\left(\frac{f}{f_s}\right) \right\rvert
\end{aligned}
\tag{0-1}
$$

其中 $f_s$ 是采样率（单位 $\mathrm{Hz}$，每秒采样次数），$f_{\max}$ 是原始信号包含的最高频率，$f$ 是待检正弦成分的真实频率，$\operatorname{round}(\cdot)$ 表示四舍五入取最近整数，$f_{\mathrm{alias}}(f) \in [0, f_s/2]$ 是混叠后在离散序列里呈现的假频率。

> **15 秒整数手算**：假设采样率 $f_s = 10\ \mathrm{Hz}$（折叠线 $5\ \mathrm{Hz}$），去采一段真实频率 $f = 8\ \mathrm{Hz}$ 的信号。先算 $8 / 10 = 0.8$，四舍五入得 $1$，代入式 `(0-1)` 得 $f_{\mathrm{alias}} = \lvert 8 - 10 \times 1 \rvert = \mathbf{2\ \mathrm{Hz}}$——这个 $8\ \mathrm{Hz}$ 信号在离散点上与反相的 $2\ \mathrm{Hz}$ 正弦波逐点重合。换成电话音频常见参数也一样：用 $f_s = 8\ \mathrm{kHz}$（折叠线 $4\ \mathrm{kHz}$）直接采 $f = 6.5\ \mathrm{kHz}$ 的清脆齿擦音，就会折叠成 $\lvert 6.5 - 8 \rvert = \mathbf{1.5\ \mathrm{kHz}}$ 的低频假音，后续任何神经网络都无法把这串数字再分辨回 $6.5\ \mathrm{kHz}$。

为什么条件必须严格大于 $2 f_{\max}$ 而不能取等号？因为恰好落在折叠边界 $f = f_s/2$ 时，每步相位刚好跳 $\pi$ 弧度：对正弦波有 $\sin(\pi n) = 0$，整段声音会直接归零变成静音。因此工程上总会按频带留出余量：电话窄带用 $8\ \mathrm{kHz}$（保留 $0\text{–}4\ \mathrm{kHz}$ 基础语音但声音发闷）、宽带语音识别用 $16\ \mathrm{kHz}$（保住 `/s/, /f/` 齿擦音）、高保真对话与 TTS 用 $24\ \mathrm{kHz}$、音乐母带用 $44.1 / 48\ \mathrm{kHz}$。

降采样之前必须先用低通滤网挡住高于 $f_s/2$ 的高频，但滤网也不能设计成“一刀垂直切死”的理想砖墙。数学上强行垂直截断高频，会在时域等价于拿衰减缓慢的 $\operatorname{sinc}$ 波形逐点滑动加权叠加（这一运算将在 §0.2.3 正式引入为卷积），遇到 `/p/, /t/, /k/` 这类陡峭爆破音时，阶跃边缘旁恒定会甩出约 **`8.95%`** 的多余振铃波纹（称为**吉布斯现象**，注意区别于 §0.1.4 的信息论吉布斯不等式）。因此抗混叠重采样器都会在 $0.45 f_s \to 0.50 f_s$ 预留平滑过渡带；实际写代码降采样时，不要直接用切片 `wav[::2]` 粗暴抽点，而应调用带抗混叠低通滤波的重采样函数。

<details>
<summary>轻量折叠：混叠三角恒等式与吉布斯 8.95% 过冲常数（完整逆变换推导见卷二 / 附录 C）</summary>

对任意整数 $k$，因 $2\pi k n$ 是整圈周期，故 $\sin\!\bigl(2\pi \frac{k f_s - f}{f_s} n\bigr) = -\sin\!\bigl(2\pi \frac{f}{f_s} n\bigr)$，正弦成分在折返时反相、余弦成分同相。矩形理想低通 $H_{\mathrm{ideal}}(f)=\mathbb{I}(\lvert f\rvert\le f_c)$ 的逆傅里叶变换是 $2 f_c \operatorname{sinc}(2 f_c t_{\mathrm{c}})$，它对阶跃信号的首峰超调由常数 $\operatorname{Si}(\pi)/\pi - 1/2 \approx 0.0895$ 决定。

</details>

![图1 奈奎斯特欠采样时域混叠折返与均匀 PCM 位深信噪比对比](../figures/fig01_ch00_sampling_aliasing.png)

图 1 左栏直观展示了高频正弦波与低频反相替身如何在欠采样点上逐点交汇；右栏预告了下一节的线性规律——均匀量化每多给 1 比特，信噪比就稳定抬升约 `6 dB`。

> **真实口语 vs 欠采样折返听觉对照**（播放前先调低音量）：先听 `16 kHz` 干净中文口语基准 [hero_zh_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)（完整保住 `0–8 kHz` 频带，“四十二”“嘶——”清脆齿擦音历历在目），再对比 `4 kHz` 欠采样扫频折返反例 [ch00_alias_folded_4k.wav](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav)（第 `1.0 s` 撞上 `2,000 Hz` 奈奎斯特折返线后掉头降调）；若运行 `.venv/bin/python scripts/omni_lab.py toy 01`，还可直接听出 `hero_zh_cafe_clean_3200ms.wav` 经无抗混叠 `4×` 抽取后高频齿擦音折返成的低频怪音。

<a name="sec-0-1-2"></a>

### 0.1.2 均匀 PCM 量化、波峰因数、码率与分贝

采样解决了“多久记一次”，**量化**解决“每次声压允许用几位二进制数来记”。把连续幅值 $[-A_{\max}, +A_{\max}]$ 切成 $2^{B_{\mathrm{bit}}}$ 格等距刻度，就像拿一把固定刻度的梯子尺去量身高——四舍五入丢掉的零头就是量化误差 $e[n] = \hat{x}[n] - x[n]$。语音编码通常采用把 `0` 直接设为刻度线的中平型量化，让静音底噪平稳归零。

在不削波、位深不太低且误差近似均匀铺在 $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$ 的高分辨率条件下，步长 $\Delta_{\mathrm{pcm}} = 2 A_{\max} / 2^{B_{\mathrm{bit}}}$，误差方差为 $\sigma_e^2 = \Delta_{\mathrm{pcm}}^2 / 12$（完整连续积分推导归卷二与[第 14 章](14_streaming-serving-edge.md)）。只需记住一条最好用的物理结论：**位深每加 `1 bit`，刻度翻倍、台阶步长减半，误差能量 $\Delta_{\mathrm{pcm}}^2/12$ 缩成原来的 `1/4`，信噪比就稳涨 $10\log_{10}(4) \approx 6.02\ \mathrm{dB}$（约 `每加 1 bit 涨 6 dB`）**。对满幅正弦波（功率 $P_s = A_{\max}^2 / 2$），量化信噪比为：

$$
\begin{aligned}
\mathrm{SQNR}_{\mathrm{dB}}
&= 10\log_{10}\!\left(\frac{P_s}{\sigma_e^2}\right) \\
&= 10\log_{10}\!\left(\frac{3}{2}\right)
 + B_{\mathrm{bit}}\cdot 10\log_{10}(4) \\
&\approx 6.02\,B_{\mathrm{bit}} + 1.76
\end{aligned}
\tag{0-2}
$$

其中 $B_{\mathrm{bit}}$ 是均匀 PCM 的量化位深（单位 `bit`），$P_s$ 是满量程正弦波的平均功率，$\sigma_e^2$ 是量化噪声方差，$\mathrm{SQNR}_{\mathrm{dB}}$ 是信号与量化噪声功率比的分贝值（越大越纯净）。常数 `1.76 dB` 来自正弦波功率系数 $1/2$ 与均匀误差系数 $1/3$ 之比 $3/2$。

> **15 秒整数心算**：先看一把极简 **3-bit** 有符号尺（共 $2^3 = 8$ 格，步长 $\Delta_{\mathrm{pcm}} = 0.25$，合法刻度 `-1.00, -0.75, ..., 0, +0.25, +0.50, +0.75`）。样点 `+0.3` 归到 `+0.25`（误差仅 `-0.05`）；样点 `+0.95` 超出顶格 `+0.75` 被硬削顶，触发削波失真。再按“每 bit 约 6 dB + 2 dB”速算常见录音位深：`4-bit` 约 `26 dB`、`8-bit` 约 `50 dB`、`16-bit` 达 **`98.1 dB`**、`24-bit` 达 **`146.3 dB`**。

![图168 教学图示：声波均匀量化台阶、±Δ/2 锯齿误差与过载削波对比](../figures/svg/svg_ch00_quant_clipping.svg)

图 168 把这三种状态并排摊开：正常幅值内，量化误差被关在 $\pm \Delta/2$ 的窄盒子里；一旦瞬时峰值撞破 $\pm A_{\max}$，波形顶部会被硬砍平并激发出刺耳高次谐波。真实人声平时电平低、爆破音才冲尖峰，最高峰与均方根平均响度之比称为**波峰因数**（$\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}(A_{\mathrm{peak}} / A_{\mathrm{rms}})$）。正弦波波峰因数仅 `3 dB`，自然口语却达 `12–18 dB`；为了给爆破音留净空防削波，`16-bit` 录真实人声的实际有效动态会比 `98 dB` 掉下 `9–15 dB`（实测约 `83–89 dB`），这也是专业棚录采用 `24-bit` 并把常规电平留在 `-18 dBFS` 的原因。

| 音频格式 / 编解码器 | 采样率 $f_s$ | 声道与位深 / 帧率 | 比特率（`kbps`） | 每小时体积（`MiB/hr`） | 典型用途 |
|---|---|---|---|---|---|
| 电话窄带 PCM | $8\ \mathrm{kHz}$ | 单声道，`8-bit` | $64.0$ | $27.5$ | 窄带通话对照 |
| ASR 标准 PCM | $16\ \mathrm{kHz}$ | 单声道，`16-bit` | $256.0$ | $109.9$ | Whisper 等语音识别前端 |
| 对话与 TTS PCM | $24\ \mathrm{kHz}$ | 单声道，`16-bit` | $384.0$ | $164.8$ | 高保真对话与声码器目标 |
| CD / 棚录 PCM | $44.1 / 48\ \mathrm{kHz}$ | 双声道 `16-bit` / 单声道 `24-bit` | $1411.2 / 1152.0$ | $605.6 / 494.4$ | 音乐母带 / 大动态采集 |
| Mimi（8 层 RVQ） | $24\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz} \times 8 \times 11\ \mathrm{bit}$ | $1.1$ | $\approx 0.47$ | 全双工离散声学 Token |
| GLM-4-Voice（单码） | $16\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz} \times 1 \times 14\ \mathrm{bit}$ | $0.175$ | $\approx 0.08$ | 超低比特率语义语音模型 |

分贝把跨越多数量级的乘除比值转成加减法。因为功率与振幅平方成正比（$P \propto A^2$），由 $\log_{10}(A^2) = 2\log_{10} A$，功率比乘 `10` 而振幅比乘 `20`：

$$
\begin{aligned}
\mathrm{SNR}_{\mathrm{dB}}
&= 10\log_{10}\!\left(\frac{P_{\mathrm{signal}}}{P_{\mathrm{noise}}}\right)
 = 10\log_{10}\!\left(\frac{A_{\mathrm{rms,sig}}^2}{A_{\mathrm{rms,noise}}^2}\right) \\
&= 20\log_{10}\!\left(\frac{A_{\mathrm{rms,sig}}}{A_{\mathrm{rms,noise}}}\right)
\end{aligned}
\tag{0-3}
$$

其中 $P_{\mathrm{signal}}, P_{\mathrm{noise}}$ 是信号与噪声平均功率，$A_{\mathrm{rms,sig}}, A_{\mathrm{rms,noise}}$ 是均方根振幅，$\mathrm{SNR}_{\mathrm{dB}}$ 是分贝信噪比。记住两个速算锚点：功率翻 `2` 倍约 `+3 dB`、翻 `10` 倍是 `+10 dB`、翻 `100` 倍是 `+20 dB`。切忌直接把多段音频的分贝值做算术平均——例如片段 A 为 `0 dB`（线性比 `1`）、片段 B 为 `20 dB`（线性比 `100`），直接平均得 `10 dB`，而先回线性域平均 `(1 + 100)/2 = 50.5` 再取对数是 `17.0 dB`，两者差出整整 `7 dB`。

> **听觉对照**（播放前先调低音量）：
>
> - **扫频混叠组（对应式 0-1）**：2.0 秒内音高从 `400 Hz` 匀速升到 `3,600 Hz`。对比纯净基准 [ch00_alias_clean_16k.wav](../codes/chapters/ch00/audio/ch00_alias_clean_16k.wav)（一路平稳升调）与 `4 kHz` 欠采样反例 [ch00_alias_folded_4k.wav](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav)（第 `1.0` 秒撞上 `2,000 Hz` 折叠线后掉头降调）。
> - **真实女声量化组（对应式 0-2）**：同一段真实中文女声（波峰因数 `16.1 dB`），对比 `16-bit` [ch00_pcm_16bit.wav](../codes/chapters/ch00/audio/ch00_pcm_16bit.wav)（实测 SQNR `85.0 dB`）与 `4-bit` [ch00_pcm_4bit_quant.wav](../codes/chapters/ch00/audio/ch00_pcm_4bit_quant.wav)（实测仅 `13.7 dB`，字尾带明显颗粒沙声）。对于 `1–2 bit` 极低位深、静音或削波信号，式 `(0-2)` 的高分辨率假设不再成立。

<a name="sec-0-1-3"></a>

### 0.1.3 向量点积、余弦相似度与半精度数值稳定 Softmax

声音切帧送入神经网络后，每帧特征和每个 token 都变成高维向量 $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$。比较两个向量有多像，常用两把尺子：**点积**同时感受夹角与长度，**余弦相似度**先除以模长，只比方向夹角：

$$
\begin{aligned}
\langle \mathbf{u}, \mathbf{v} \rangle
&= \sum_{i=1}^{d} u_i v_i
 = \lVert \mathbf{u} \rVert_2 \lVert \mathbf{v} \rVert_2 \cos\theta, \\
\operatorname{sim}(\mathbf{u}, \mathbf{v})
&= \frac{\langle \mathbf{u}, \mathbf{v} \rangle}
   {\lVert \mathbf{u} \rVert_2 \lVert \mathbf{v} \rVert_2}
\end{aligned}
\tag{0-4}
$$

其中 $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ 是两个特征向量，$\lVert \mathbf{u} \rVert_2 = \sqrt{\sum u_i^2}$ 是向量模长，$\theta \in [0, \pi]$ 是两向量夹角，余弦相似度 $\operatorname{sim} \in [-1, 1]$。

> **15 秒整数手算**：取 $\mathbf{u} = [3, 4]^\top$（模长 `5`），对比放大 2 倍的同向向量 $\mathbf{v}_1 = [6, 8]^\top$（模长 `10`）与偏转向量 $\mathbf{v}_2 = [4, 3]^\top$（模长 `5`）。点积分别为 $3\times 6 + 4\times 8 = \mathbf{50}$ 和 $3\times 4 + 4\times 3 = \mathbf{24}$；除以模长后，余弦相似度分别为 $50/50 = \mathbf{1.0}$ 和 $24/25 = \mathbf{0.96}$。这就是为什么声纹相似度 `SIM-o` 必须除以模长防音量放大干扰，而分类头点积会因向量长度变化直接改变输出置信度。

模型输出层给出的原始打分向量（Logit）$\mathbf{z} \in \mathbb{R}^V$ 可正可负，套上指数 $e^{z_i}$ 再归一化成概率就是 **Softmax**。但半精度 `float16` 的最大正数只有 `65,504`（指数上限仅 $\ln 65{,}504 \approx 11.1$），打分一旦达到 `12`，算 $e^{12} \approx 162{,}755$ 就会上溢成 `Inf` 并炸出 `NaN`。把所有打分先减去最大值 $m = \max_j z_j$，分子分母同乘 $e^{-m / T_{\mathrm{temp}}}$，就能把最大指数稳稳压在 $e^0 = 1$：

$$
p_i
= \frac{e^{z_i / T_{\mathrm{temp}}}}{\sum_{j=1}^{V} e^{z_j / T_{\mathrm{temp}}}}
= \frac{e^{z_i / T_{\mathrm{temp}}} \cdot e^{-m / T_{\mathrm{temp}}}}
       {\sum_{j=1}^{V} e^{z_j / T_{\mathrm{temp}}} \cdot e^{-m / T_{\mathrm{temp}}}}
= \frac{e^{(z_i - m) / T_{\mathrm{temp}}}}
       {\sum_{j=1}^{V} e^{(z_j - m) / T_{\mathrm{temp}}}}
\tag{0-5}
$$

其中 $\mathbf{z} \in \mathbb{R}^V$ 是 $V$ 个候选词/码点的未归一化打分，$m = \max_j z_j$ 是最大分量，$T_{\mathrm{temp}} > 0$ 是采样温度（低温分布尖锐、高温分布平缓），$p_i \in (0, 1]$ 是归一化后的预测概率。

训练算对数概率 $\ln p_i$ 时（$T_{\mathrm{temp}} = 1$），如果先算 $p_i$ 再取 $\ln$，极小概率下溢为 `0` 会触发 $\ln(0) = -\infty$。工程上把最大项 $e^m$ 提到求和外，写成对数求和指数 $\operatorname{LSE}(\mathbf{z})$ 兼防上溢与下溢：

$$
\operatorname{LSE}(\mathbf{z}) = \ln\!\left(e^m \sum_{j=1}^{V} e^{z_j - m}\right) = m + \ln\!\left(\sum_{j=1}^{V} e^{z_j - m}\right),
\qquad
\ln p_i = z_i - \operatorname{LSE}(\mathbf{z})
$$

其中 $m = \max_j z_j$，括号内每项满足 $e^{z_j - m} \le 1$。

> **15 秒整数手算**：拿 $\mathbf{z} = [2, 2, 0]^\top$ 和整体加 100 后的 $\mathbf{z}' = [102, 102, 100]^\top$ 对比。直接算 $e^{102}$ 在 `float16` 和 `float32` 上都会立刻溢出；先减去最大值后，两者都变成 $[0, 0, -2]^\top$，在 $T_{\mathrm{temp}} = 1$ 下对应权重 $[1, 1, 0.14]$，归一化概率约为 $[0.47, 0.47, 0.06]^\top$。若把温度压低到 $T_{\mathrm{temp}} = 0.25$，差值拉开成 $[0, 0, -8]^\top$，概率几乎全压在前两项；把温度抬高到 $T_{\mathrm{temp}} = 4$，分布就趋向均匀三分。在 `152,000` 级多模态超大词表上，即便减去最大值，用 `float16` 累加 15 万个接近 `1` 的数仍会突破 `65,504`，因此分母归约与交叉熵必须升维到 `float32` 计算。

<a name="sec-0-1-4"></a>

### 0.1.4 信息熵、交叉熵、吉布斯不等式与非对称 KL

把事件发生的“意外程度”记作 $-\ln p_i$（以自然对数计，单位 `nats`；换用 $\log_2$ 单位为 `bits`，$1\ \mathrm{nat} \approx 1.44\ \mathrm{bits}$）：必然发生的事（$p=1$）意外为 `0`，极罕见的事意外极高。按真实概率 $\mathbf{p}$ 对自身意外求平均是**信息熵** $H(\mathbf{p})$；改用模型预测 $\mathbf{q}$ 的意外按真实 $\mathbf{p}$ 求平均是**交叉熵** $H(\mathbf{p}, \mathbf{q})$：

$$
H(\mathbf{p}) = -\sum_{i} p_i \ln p_i, \qquad
H(\mathbf{p}, \mathbf{q}) = -\sum_{i} p_i \ln q_i
$$

其中 $p_i$ 是第 $i$ 类的真实概率，$q_i$ 是模型预测概率。交叉熵高出真实熵的那部分“猜错弯路代价”，就是衡量两个分布差距的 **KL 散度**（口诀：**$D_{\mathrm{KL}}(\mathbf{A}\parallel\mathbf{B})$ 里谁在左边，就按谁的概率权重算账**）：

$$
D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})
= \sum_{i} p_i \ln\frac{p_i}{q_i}
= H(\mathbf{p}, \mathbf{q}) - H(\mathbf{p})
\tag{0-6}
$$

其中 $\mathbf{p}$ 是真实目标分布，$\mathbf{q}$ 是模型预测分布，约定 $0\ln 0 = 0$；由吉布斯不等式恒有 $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) \ge 0$，且仅当 $\mathbf{p} = \mathbf{q}$ 时取 `0`。

把左右顺序对调得到**反向 KL** $D_{\mathrm{KL}}(\mathbf{q} \parallel \mathbf{p}) = \sum_i q_i \ln(q_i / p_i)$，算账权重换成模型自己的 $q_i$。结果截然不同：如果真实声音有两种同样自然的读法（双峰分布，中间是含糊低谷），**前向 KL（监督微调 SFT）**按 $p_i$ 算账，漏掉任意一座真峰就会被重罚，于是模型宁可铺开跨过低谷也要罩住两峰，容易吐出模糊平均音；**反向 KL（强化学习 RL 约束）**按 $q_i$ 算账，敢在低谷 $p_i \approx 0$ 处放非零概率就会招来天价惩罚，于是模型果断放弃一侧、锁死清晰的单峰。

> **15 秒手算**：设真实分布是双峰 $\mathbf{p} = [0.49, 0.02, 0.49]^\top$（类别 2 是低谷），比较铺开的宽分布 $\mathbf{q}_{\mathrm{broad}} = [0.34, 0.32, 0.34]^\top$ 与锁单峰的 $\mathbf{q}_{\mathrm{mode}} = [0.96, 0.02, 0.02]^\top$：
>
> - **前向 KL（SFT 视角）**：漏掉右峰让 $\mathbf{q}_{\mathrm{mode}}$ 单项吃罚 $0.49 \ln(0.49/0.02) \approx +1.57$，总散度 **`1.24`** 惨败给宽分布的 **`0.30`**；
> - **反向 KL（RL 视角）**：跨过低谷让 $\mathbf{q}_{\mathrm{broad}}$ 单项吃罚 $0.32 \ln(0.32/0.02) \approx +0.89$，总散度 **`0.64`**，单峰分布以 **`0.58`** 反超。
>
> 顺带记住困惑度 $\mathrm{PPL} = e^{\mathrm{CE}}$：交叉熵为 `0.41 nats` 时，$\mathrm{PPL} \approx 1.5$，相当于每次预测只需在 1.5 个等概率选项里猜。写代码时应使用 `log_softmax` 在对数域计算差值，避免 $q_i$ 下溢为 `0` 污染梯度。

<details>
<summary>轻量折叠：三行证明吉布斯不等式 D_KL(p ‖ q) ≥ 0（完整讨论见附录 C）</summary>

对任意 $u > 0$，函数 $\ln u$ 在 $u = 1$ 处的切线是 $u - 1$，且曲线处处在切线下方，即 $\ln u \le u - 1$（仅 $u=1$ 取等）。令 $u_i = q_i / p_i$ 代入正支撑集 $S = \{i : p_i > 0\}$：$-D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = \sum_{i\in S} p_i \ln(q_i/p_i) \le \sum_{i\in S} p_i(q_i/p_i - 1) = \sum_{i\in S} q_i - 1 \le 0$，两侧同乘 $-1$ 即可得到 $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) \ge 0$。

</details>

![图169 教学图示：从余弦打分到稳定 Softmax 与非对称 KL 散度一图通](../figures/svg/svg_ch00_softmax_kl.svg)

图 169 把本节三步串成一条完整链路：左栏比方向余弦，中栏看温度如何拉尖或摊平 Softmax，右栏对照前向 KL 跨峰铺开与反向 KL 锁死单峰的差异。

> **关卡 1A 通关分流提示**：到此你已经集齐读懂[第 1 章（问题定义与六大范式）](01_problem-definition.md)所需的全部实数尺子。零基础首遍阅读可以先跳去读第 1 章建立全局视野，准备学习[第 2 章（听觉前端与编码器）](02_acoustic-frontends-ssl.md)时再回到下方通关关卡 1B；也可以一鼓作气顺读下去。

---

<a name="sec-0-2"></a>

## 0.2 关卡 1B：时频分析、因果卷积、注意力与 1D 旋转位置编码

大模型无法直接吞下每秒两万多个采样点：序列过长会击穿自注意力的平方计算墙，单个瞬时电压也不含独立语义。关卡 1B 依次建立五根支柱：短时傅里叶变换与窗重建、梅尔投影、1D 因果卷积、因果注意力与 GQA 显存账本，以及 1D 旋转位置编码。

<a name="sec-0-2-1"></a>

### 0.2.1 复数相量、4 点 DFT、时频不确定性与 Hann COLA 重建

如果只拿一根余弦尺去量一段纯正弦波，两者在一个整周期内正负抵消、内积归零——波形平移四分之一周期，单尺就会彻底失明。把复数 $a + b\mathrm{j}$ 想成平面上的一支小箭头：实部 $a$ 由余弦尺量出，虚部 $b$ 由负正弦尺量出。离散傅里叶变换（DFT）借欧拉公式 $e^{-\mathrm{j}\theta} = \cos\theta - \mathrm{j}\sin\theta$ 同时派出这支正交双尺箭头：无论波形沿时间怎么平移，箭头长度（幅度）不变，箭头指向（相位）忠实记下平移量。

因为语音的音高和音色每秒都在变，我们给波形套上一只长为 $N_{\mathrm{win}}$ 的平滑窗口 $w[m]$，每次向右滑动步长 $H$ 点逐帧做 DFT，就得到**短时傅里叶变换（STFT）**。工程上常把 `400` 点（`25 ms`）语音窗口右侧补 `112` 个零凑到 $N_{\mathrm{fft}} = 512$（$2^9$），让快速傅里叶变换（FFT）算得飞快。全书统一采用 `(F, L)` 轴序（频点数 × 帧数）：

$$
\begin{aligned}
X[k, \ell]
&= \sum_{m=0}^{N_{\mathrm{win}}-1}
   x[\ell H + m] \, w[m] \,
   e^{-\mathrm{j}\frac{2\pi}{N_{\mathrm{fft}}} k m}, \\
k &= 0, \dots, N_{\mathrm{fft}}-1
\end{aligned}
\tag{0-7}
$$

其中 $x[n]$ 是原始时域波形，$w[m]$ 是长为 $N_{\mathrm{win}}$ 的窗函数（常用周期 Hann 窗），$H$ 是帧移步长，$N_{\mathrm{fft}} \ge N_{\mathrm{win}}$ 是 FFT 网格点数，$k$ 与 $\ell$ 分别是频点索引与 STFT 时间帧号（注意区分于下文网络层号 $l$），$\mathrm{j} = \sqrt{-1}$ 为虚数单位，$X[k, \ell]$ 是第 $\ell$ 帧第 $k$ 频点的复频谱。对实信号只需存单边 $F = N_{\mathrm{fft}}/2 + 1$ 个频点（$N_{\mathrm{fft}} = 512$ 时存 `257` 点）。

> **15 秒整数手算（4 点单帧 DFT）**：设 $N_{\mathrm{fft}} = 4$、基础旋转因子 $W_4 = -\mathrm{j}$（连续相乘依次循环 `1, -j, -1, j`），对比差 1/4 周期的余弦相 $x = [1, 0, -1, 0]^\top$ 与正弦相 $x_{\mathrm{shift}} = [0, 1, 0, -1]^\top$：
>
> - $k = 0$（尺子 `[1, 1, 1, 1]`）：两段点积均为 `0`；
> - $k = 1$（尺子 `[1, -j, -1, j]`）：$x$ 得 $1 + 0 + 1 + 0 = \mathbf{2}$，$x_{\mathrm{shift}}$ 得 $0 - \mathrm{j} + 0 - \mathrm{j} = \mathbf{-2\mathrm{j}}$；
> - $k = 2$（尺子 `[1, -1, 1, -1]`）：两段点积均为 `0`；
> - $k = 3$（尺子 `[1, j, -1, -j]`）：分别得 `2` 与 `+2j`（正好是 $k = 1$ 的共轭）。
>
> 一眼看透三条规律：平移不改主峰幅度（$\lvert 2 \rvert = \lvert -2\mathrm{j} \rvert = 2$）；相位从 `0` 转到 $-\pi/2$ 记下时移；$k=3$ 是 $k=1$ 的冗余镜像。再顺手算下帧数：`10 s` 音频（$160{,}000$ 点）、$N_{\mathrm{fft}} = 512$、$H = 160$，不补零（`center=False`）得 $\lfloor(160000 - 512)/160\rfloor + 1 = \mathbf{997}$ 帧，首尾各补半窗（`center=True`）得 **`1,001`** 帧。

窗长选择受 **Gabor 时频不确定性原理** $\Delta t \cdot \Delta f \ge 1 / (4\pi)$ 刚性制约：窗口缩到 `5 ms` 能卡准爆破音瞬态，但频率模糊到 `200 Hz` 分不开人声谐波；拉长到 `64 ms` 频率细到 `15.6 Hz`，却会把快速辅音糊成一团。因此语音识别折中选 `25 ms` 窗（`10 ms` 帧移、`100 Hz` 帧率），声码器训练则联合短、中、长多套窗口计算多分辨率 STFT 损失。同时，用两端归零的周期 Hann 窗代替硬切矩形窗，能把第一旁瓣频谱泄漏从 `-13.3 dB` 压低到 `-31.5 dB`。

![图89 Gabor 时频不确定性原理：短窗、标准窗与长窗的三栏铺砌与多分辨率 STFT 动机](../figures/fig89_concept_stft_uncertainty.png)

把修改后的 STFT 逆变换回波形（`torch.istft`）时，合成端会**再乘一次窗函数**再错位相加（加权叠加相加 **WOLA**）——这样既避免在 Hann 窗两端除零，又能靠淡入淡出抹平帧间咔嗒声。能否无失真还原波形，取决于所有重叠帧的**平方窗累加包络** $W_2[n]$：

$$
W_2[n] = \sum_{\ell} w^2[n - \ell H]
\begin{cases}
> 0, & \mathrm{NOLA} \\
= C\ (C > 0), & \mathrm{COLA}
\end{cases}
\tag{0-8}
$$

其中 $w[\cdot]$ 是周期窗函数，$n$ 是时域采样点索引，$H$ 是帧移，$W_2[n]$ 是覆盖样点 $n$ 的全部平方窗之和；处处大于 `0` 称 **NOLA**（逐点除以 $W_2[n]$ 即可无损还原），处处等于同一正常数 $C$ 称 **COLA**（直接相加免除法）。

> **15 秒手算（4 点周期 Hann 窗）**：窗值为 `[0, 0.5, 1, 0.5]`，平方得 `[0, 0.25, 1, 0.25]`。① **50% 重叠（每次右移 2 格）**：相邻样点叠出 `1.0 + 0 = 1.0` 和 `0.25 + 0.25 = 0.5`，在 `0.5～1.0` 之间起伏但处处大于 `0`，满足 **NOLA**；② **75% 重叠（每次右移 1 格）**：每列都是四个数换顺序相加 `0 + 0.25 + 1 + 0.25 = 1.5`，列列精确恒等 **`1.5`**，满足严格 **COLA**。实现时须开 `periodic=True`（分母用 $N_{\mathrm{win}}$ 而非 $N_{\mathrm{win}}-1$），且帧移不可大到 0% 重叠，否则接缝点 $w[0]=0$ 会把原声永久抹零。

<details>
<summary>轻量折叠：周期 Hann 窗 50% NOLA 与 75% 恒等 1.5 的三角展开</summary>

周期 Hann 窗 $w[m] = \frac{1}{2}(1 - \cos\phi_m)$ 平方后展开为 $w^2[m] = \frac{3}{8} - \frac{1}{2}\cos\phi_m + \frac{1}{8}\cos(2\phi_m)$。50% 重叠时两帧差半圈，基频项抵消而二倍频项翻倍，得 $W_2[n] = 0.75 + 0.25\cos(4\pi n / N_{\mathrm{win}}) \in [0.5, 1.0]$；75% 重叠时四帧间隔四分之一圈，基频与二倍频余弦和均归零，恒得 $4 \times \frac{3}{8} = 1.5$。

</details>

<a name="sec-0-2-2"></a>

### 0.2.2 梅尔滤波器组矩阵投影、对数压缩与双重不可逆性

人耳对低频敏感、对高频迟钝（`100 → 200 Hz` 听感跨度一个八度，`4,000 → 4,100 Hz` 几乎听不出差别），而且响度感知也接近对数刻度。**对数梅尔谱**先用非线性曲线把物理频率映射到梅尔标度，再用一组“低频窄、高频宽”的固定三角滤波器矩阵 $\mathbf{W}_{\mathrm{mel}}$ 把 $F$ 个线性功率频点压成 $B_{\mathrm{mel}}$ 个通道（常见 40、80 或 128 维），最后取自然对数压缩动态范围：

$$
\begin{aligned}
m_{\mathrm{mel}}(f)
&= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
\mathbf{M}_{\mathrm{mel}}[\ell]
&= \ln\!\left(\max\!\left(
   \mathbf{W}_{\mathrm{mel}}
   \lvert \mathbf{X}[\cdot, \ell] \rvert^2,\,
   \varepsilon\right)\right)
\end{aligned}
\tag{0-9}
$$

其中 $f$ 是物理频率（$\mathrm{Hz}$），$m_{\mathrm{mel}}(f)$ 是对应的梅尔刻度（$1000\ \mathrm{Hz} \approx 1000\ \mathrm{Mel}$），$\lvert \mathbf{X}[\cdot, \ell] \rvert^2$ 是第 $\ell$ 帧丢弃相位后的功率谱列向量，$\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times F}$ 是固定三角滤波矩阵，$\varepsilon$ 是防 $\ln(0)$ 与梯度爆炸的截断下限（工程常用 $10^{-5}$），$\mathbf{M}_{\mathrm{mel}}[\ell]$ 是输出的对数梅尔特征列向量。

> **15 秒整数手算（2 个方程解不出 5 个未知数）**：取 $2\times 5$ 压缩矩阵 $\mathbf{W}_{\mathrm{mel}} = \begin{bmatrix}0 & 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 1 & 0\end{bmatrix}$。把正常功率谱 $\mathbf{p} = [0, 3, 5, 5, 2]^\top$ 和人为在高频塞入 `99` 强啸叫的 $\mathbf{p}' = [0, 3, 2, 8, 99]^\top$ 分别左乘，结果都精确等于 **`[3, 10]`**！可见扁平矩阵压缩存在无穷多不同原谱对应同一输出，加上第一步取模平方已丢光相位，对数梅尔谱是**双重不可逆的单行道**——还原人声必须靠神经声码器（第 3 章）用数据先验“补回”相位与高频细节。同时切记：梅尔投影只压频率维，时间帧率 $f_s / H$ 原封不动。

![图2 周期 Hann 平方窗 NOLA 与 75% 常数 COLA 对照、40 通道 HTK 梅尔滤波器组与对数梅尔谱](../figures/fig02_ch00_stft_cola_mel.png)

图 2 将这两节连成一体：左栏对照 50% NOLA 波纹与 75% 平坦 COLA 线，中栏展示 40 个低密高疏的三角梅尔滤波器，右栏呈现最终的对数梅尔谱。

<a name="sec-0-2-3"></a>

### 0.2.3 1D 因果空洞卷积感受野与 Mimi SEANet 账本

要把每秒两万多点的原始波形或 `100 Hz` 梅尔谱压成 `12.5–50 Hz` 的语音 token，主力模块是**一维（1D）卷积**——拿一把宽 $k_l$ 的滑动加权尺沿时间轴右移，每次跳步长 $s_l$ 格，触点间留空洞率 $d_l - 1$ 格以零参数拉宽视野：

```text
输入序列:    x0   x1   x2   x3   x4   x5   x6
k=3,s=1,d=1: [w0   w1   w2]  -> 右移 1 格盖住 [x1, x2, x3]
k=3,s=2,d=1: [w0   w1   w2]  -> 右移 2 格盖住 [x2, x3, x4] (帧率减半)
k=3,s=1,d=2: [w0   .    w1   .    w2]  (3 个权重横跨 5 格输入)
```

实时流式对话中未来声波尚未到来，为了只看过去、零未来泄漏，我们在每层时间轴**左侧补 $(k_l - 1)d_l$ 个零**、右侧补 `0` 个零。记单层左填充量与累计步长为：

$$
p_l^{\mathrm{left}} = (k_l - 1) d_l, \qquad S_l = S_{l-1} s_l \qquad (S_0 = 1)
$$

其中 $l$ 是卷积层号，$k_l, s_l, d_l$ 是第 $l$ 层的核宽、步长与空洞率，$p_l^{\mathrm{left}}$ 是严格因果所需的左侧补零点数（流式推理时即该层环形缓存长度），$S_l$ 是经过前 $l$ 层后的累计下采样步长（输出帧率 $f_s / S_l$）。

接着算**累计感受野 $R_l$**。最关键的直觉在于：进入第 $l$ 层时，输入网格里相邻两格在原始音频上已经相隔 $S_{l-1}$ 个点，因此本层跨过的 $(k_l - 1)d_l$ 个间隔必须乘**输入步长 $S_{l-1}$**（而不是本层输出步长 $S_l$）：

$$
R_l = R_{l-1} + (k_l - 1) d_l S_{l-1} \qquad (R_0 = 1)
\tag{0-10}
$$

其中 $R_l$ 是第 $l$ 层单个输出点在最底层原始波形上覆盖的采样点数，对应物理历史跨度 $R_l / f_s$。

> **15 秒整数手算**：① **3 层空洞栈**（$k=3, s=1, d=[1, 2, 4]$）：步长恒为 `1`，感受野依次跃升 $1 \to 3 \to 7 \to \mathbf{15}$ 点。如果训练时偷懒用对称 `padding="same"`，第 3 层会向右偷看未来 `+7` 点，流式上线切片时因缺少未来帧就会在接缝处噼啪爆音；改为纯左填充 `[2, 4, 8]`，总视野仍是 `15` 点且零未来泄漏。② **wav2vec 2.0 七层前端**（`16 kHz`、$d=1$，步长依次 `5, 2, 2, 2, 2, 2, 2`）：总步长 $S_7 = 5 \times 2^6 = \mathbf{320}$（帧率 **`50 Hz`**），核宽 `(10, 3, 3, 3, 3, 2, 2)` 逐层累加得 $R_7 = 1 + 9 + 10 + 20 + 40 + 80 + 80 + 160 = \mathbf{400}$ 点（恰为 **`25 ms`**）。

![图145 3 层空洞 1D 卷积感受野对比：对称 Same 填充未来泄漏与严格因果左填充](../figures/fig145_concept_conv1d_causal_padding.png)

把式 `(0-10)` 代入全双工编解码器 **Mimi `24 kHz` SEANet** 会看到一条反直觉规律：前 9 层把步长累乘到 $S_9 = 4\times 5\times 6\times 8 = 960$（`25 Hz`，感受野 `2,360` 点）；紧接着第 10 层看似不起眼的 `(k=3, s=1)` 尾卷积，因为乘上了巨大的 $S_9 = 960$，一步就往感受野塞进 `1,920` 点（`80 ms`），把纯卷积历史视野推至 **`4,280` 点（`178.3 ms`）**；第 11 层再做 `2×` 下采样，总步长 $S_{\mathrm{tot}} = 1{,}920$（帧率 **`12.5 Hz`**）。

![图3 多级卷积感受野与步长演化曲线及七大主流音频前端对比](../figures/fig03_ch00_conv_rf_scaling.png)

注：图 3 中 Mimi 曲线计入前 10 层 SEANet 卷积输出（`25 Hz`，累计纯卷积感受野 `4,280` 点 / `178.3 ms`），其后再经第 11 层 `2×` 下采样得到最终 `12.5 Hz` 帧率（总步长 $S_{\mathrm{tot}} = 1{,}920$）。

这里务必分清流式工程里最容易混淆的一对量：**历史感受野宽度不等于流式等待延迟**。严格因果卷积的视野全部朝过去延伸（每层只靠微型缓存记历史），回看 `178 ms` 不增加一毫秒未来等待；真正迫使系统“攒满一帧才能算”的最小帧缓冲周期，由总步长决定：$\tau_{\mathrm{alg}} = 1{,}920 / 24{,}000 = \mathbf{80\ \mathrm{ms}}$。

| 主流音频前端 | 采样率 $f_s$ | 输出帧率（总步长 $S$） | 局部历史视野 | 最小帧缓冲 | 代表系统 |
|---|---|---|---|---|---|
| 对数梅尔谱（80 / 128 维） | $16\ \mathrm{kHz}$ | $100\ \mathrm{Hz}$（$H=160$） | $25\ \mathrm{ms}$ | $10\ \mathrm{ms}$ 帧移 | Whisper、Qwen-Audio |
| wav2vec 2.0 7 层 CNN | $16\ \mathrm{kHz}$ | $50\ \mathrm{Hz}$（$S=320$） | $25\ \mathrm{ms}$ | 非因果（整句） | wav2vec 2.0、HuBERT |
| Mimi SEANet（10+1 级） | $24\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz}$（$S=1{,}920$） | $178.3\ \mathrm{ms}$ 纯卷积 | $80\ \mathrm{ms}$ | Moshi、全双工编解码 |

<a name="sec-0-2-4"></a>

### 0.2.4 缩放点积注意力、因果掩码与 GQA 显存账本

拿到每秒 `12.5–50` 个语音 token 后，模型靠**缩放点积注意力**在长序列里建立跨帧关联。把输入特征矩阵 $\mathbf{X} \in \mathbb{R}^{T\times d_{\mathrm{model}}}$ 乘以三组可学习投影矩阵，分成三种角色，就像在会议录音档案室查资料：**查询 $\mathbf{Q}$** 是当前时刻提出的问题，**键 $\mathbf{K}$** 是每个旧文件夹的封面标签，**值 $\mathbf{V}$** 是文件夹里真正要取出的声学与语义内容：

$$
\mathbf{Q} = \mathbf{X}\mathbf{W}_Q, \qquad
\mathbf{K} = \mathbf{X}\mathbf{W}_K, \qquad
\mathbf{V} = \mathbf{X}\mathbf{W}_V
$$

其中 $\mathbf{W}_Q, \mathbf{W}_K \in \mathbb{R}^{d_{\mathrm{model}}\times d_k}$ 与 $\mathbf{W}_V \in \mathbb{R}^{d_{\mathrm{model}}\times d_v}$ 是单头投影权重（通常取 $d_k = d_v = d_h$）。

把 $\mathbf{K}$ 转置成 `(d_k, T)` 与 $\mathbf{Q}$ 相乘，一次算出全部 `T × T` 对的匹配分数后，须做两道关键处理：一是**除以 $\sqrt{d_k}$**，抵消高维点积随 $\sqrt{d_k}$ 膨胀的幅度，防止 Softmax 饱和梯度消失；二是**在 Softmax 之前给未来上三角加 $-\infty$**，利用 $e^{-\infty} = 0$ 既把未来权重严格清零，又保证合法历史权重之和依然为 `1`：

$$
\begin{aligned}
\mathbf{A} &= \operatorname{softmax}\!\left(
   \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}
   + \mathbf{M}^{\mathrm{causal}}\right), \qquad
\operatorname{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \mathbf{A}\mathbf{V}, \\
M^{\mathrm{causal}}_{t,s}
&= \begin{cases}
0, & s \le t,\\
-\infty, & s > t.
\end{cases}
\end{aligned}
\tag{0-11}
$$

其中 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 是查询、键、值矩阵，$d_k$ 是单头维度（下文写作 $d_h$），$\mathbf{M}^{\mathrm{causal}}$ 是下三角为 `0`、上三角为 $-\infty$ 的因果遮罩，$\mathbf{A}$ 是每行和为 `1` 的注意力权重矩阵，$\operatorname{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ 是加权融合后的输出。

> **15 秒手算（$2\times 2$ 因果注意力）**：设 $T=2, d_h=2$，$\mathbf{Q}=\begin{bmatrix}1&0\\1&1\end{bmatrix}$，$\mathbf{K}=\begin{bmatrix}1&-1\\2&0\end{bmatrix}$，$\mathbf{V}=\begin{bmatrix}2&4\\6&0\end{bmatrix}$。① 原始点积 $\mathbf{Q}\mathbf{K}^\top = \begin{bmatrix}1&2\\0&2\end{bmatrix}$；② 除以 $\sqrt{2} \approx 1.41$ 并把第 1 行未来位改 $-\infty$，得 $\begin{bmatrix}0.71 & -\infty \\ 0 & 1.41\end{bmatrix}$；③ 逐行 Softmax，第 1 行精确得 `[1, 0]`，第 2 行得 `[0.20, 0.80]`；④ 右乘 $\mathbf{V}$，第 1 行精确等于 $\mathbf{v}_1^\top = \mathbf{[2, 4]}$，就算把 $\mathbf{v}_2$ 改成 `[999, -999]` 也丝毫不影响第 1 行。若错在 Softmax *之后*才清零上三角，第 1 行权重和就不再是 `1` 且会泄漏未来梯度。

实战中把总维度拆成 $H_q$ 组并行**多头注意力（MHA）**，并利用因果掩码锁死历史键值的性质，把已算过的 $(\mathbf{K}_{1:t-1}, \mathbf{V}_{1:t-1})$ 存入显存（**KV 缓存**），第 $t$ 步只需算一行新向量。但长语音生成很快撞上显存带宽墙，因此主流模型采用**分组查询注意力（GQA）**：保留 $H_q$ 个查询头，让每 $g_{\mathrm{gqa}} = H_q / H_{\mathrm{kv}}$ 个查询头共享同一对键值头，直接把缓存显存砍成 $1/g_{\mathrm{gqa}}$：

$$
\begin{aligned}
M_{\mathrm{KV}}
&= 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot H_{\mathrm{kv}}
   \cdot T \cdot d_h \cdot b_{\mathrm{elem}}, \\
g_{\mathrm{gqa}} &= \frac{H_q}{H_{\mathrm{kv}}}
\end{aligned}
$$

其中 $2$ 代表 K 和 V 各存一份，$L_{\mathrm{lyr}}$ 是解码器层数，$B$ 是并发对话路数，$H_q$ 与 $H_{\mathrm{kv}}$ 是查询头数与键值头数，$T$ 是序列步数，$d_h$ 是单头维度，$b_{\mathrm{elem}}$ 是单元素字节数（FP16/BF16 为 `2 B`），$M_{\mathrm{KV}}$ 是严格按二进制 `1,024` 进位的总 KV 显存（单位 `KiB / MiB / GiB`）。

> **15 秒手算（1 小时通话 16 倍显存压降）**：取主流 7B–8B FP16 主干参数 $L_{\mathrm{lyr}}=32, H_q=32, d_h=128, b_{\mathrm{elem}}=2\ \mathrm{B}, B=1$。采用 GQA-4（$H_{\mathrm{kv}}=8$）时，每一步单价为 $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128\ \mathrm{KiB}}$（恰好每 8 步占 `1 MiB`）。1 小时 `12.5 Hz` 语音（$T = 45{,}000$ 步）仅占 **`5.49 GiB`**；若换回 `50 Hz` MHA（帧率 `4×` 乘头数 `4×`），显存暴涨 `16×` 达到 **`87.89 GiB`**，单卡瞬间爆仓。写 GQA 推理代码时须用分组复制 `repeat_interleave`（`[0,0,1,1]`）而非循环平铺 `tile`（`[0,1,0,1]`），否则张量维度完全合法却会打乱预训练头配对导致乱码。

![图90 因果掩码注意力矩阵、分组查询注意力（GQA）与增量 KV Cache 复用机理](../figures/fig90_concept_causal_gqa.png)

把上述部件组装起来，一座 32 层音频大模型就是将“均方根归一化 `RMSNorm` → 因果 GQA 与 RoPE → 残差跳连 → `RMSNorm` + 门控前馈网络 `SwiGLU` → 残差跳连”重复叠 32 遍。两个高频标配零件只需 30 秒就能看透：

- **均方根归一化（RMSNorm，Root Mean Square Normalization）与 2 维口算**：先算向量各维平方的均值再开方得均方根 $\mathrm{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2}$，再把整条向量除以 $\mathrm{RMS}(\mathbf{x})$ 并乘可学习缩放系数。拿两个 2 维整数向量口算对比：对 $\mathbf{x}_1 = [4, 4]^\top$，平方均值 $(16 + 16)/2 = 16$，均方根正好为 **`4`**，归一化后为 `[1.0, 1.0]`；对 $\mathbf{x}_2 = [6, 8]^\top$，平方均值 $(36 + 64)/2 = 50$，均方根 $\sqrt{50} \approx \mathbf{7.07}$（约 `7`），归一化后约为 `[0.85, 1.13]`。与传统层归一化（LayerNorm）相比，RMSNorm **只把向量整体幅度拉齐到单位尺度、不去减均值**：既省去一次跨维求和减均值开销，又保住特征原本的直流偏置，在 Qwen、Llama 与 Moshi 等深层主干中已成默认选择。
- **门控前馈网络（SwiGLU，Swish-Gated Linear Unit）白话直觉**：传统前馈网络（FFN）只有一条升维再降维的单通道；SwiGLU 在升维时劈出两条并行支路——一条线性投影生成特征候选，另一条经过平滑 `Swish` 激活（$\mathrm{SiLU}(x) = x / (1 + e^{-x})$）充当一排连续开合的调音推子，两路逐元素相乘后再压回原维度。它让模型能按当前声学或语义语境动态决定“哪些通道放行、哪些通道压低”，在同等计算量下比单通道激活更能提炼细粒度语音特征。

<a name="sec-0-2-5"></a>

### 0.2.5 一维旋转位置编码（1D RoPE）：相对夹角不变直觉

纯注意力点积对顺序完全盲目——把语音 token 倒序，输出也跟着倒序。**一维旋转位置编码（1D RoPE）**把偶数单头维度 $d_h$ 两两配对拆成 $d_h/2$ 个二维平面，每个平面就像一只不同转速的时钟指针：第 $0$ 对是每 `6.3` 步转一圈的快秒针（紧盯相邻辅音顺序），最后一对是跨越几分钟的超慢时针（追踪长段落）。给位置 $m$ 的查询与位置 $n$ 的键各自乘上旋转矩阵后，绝对位置自动相消，点积只依赖**相对距离 $n - m$**：

$$
\begin{aligned}
\mathbf{R}_{\Theta, m}^{(i)} &=
\begin{bmatrix}
\cos(m\theta_i) & -\sin(m\theta_i) \\
\sin(m\theta_i) & \cos(m\theta_i)
\end{bmatrix}, \qquad
\theta_i = B_{\mathrm{rope}}^{-2i/d_h}, \\
\bigl(\mathbf{R}_{\Theta, m}^{(i)}\mathbf{q}_m^{(i)}\bigr)^\top
\bigl(\mathbf{R}_{\Theta, n}^{(i)}\mathbf{k}_n^{(i)}\bigr)
&= \bigl(\mathbf{q}_m^{(i)}\bigr)^\top
   \mathbf{R}_{\Theta, n-m}^{(i)} \mathbf{k}_n^{(i)}
\end{aligned}
\tag{0-12}
$$

其中 $m, n$ 是查询与键的位置索引，$i \in \{0, \dots, d_h/2 - 1\}$ 是二维旋转平面编号，$B_{\mathrm{rope}}$ 是基频底数（标准取 $10^4$，超长音频常拉到 $10^6$；附录 A 记作 $\theta_{\mathrm{base}}$，与图 4 一致），$\theta_i$ 是第 $i$ 平面的每步转角，$\mathbf{R}_{\Theta, m}^{(i)}$ 是保长正交旋转矩阵（转置即反向旋转），$\mathbf{q}_m^{(i)}, \mathbf{k}_n^{(i)} \in \mathbb{R}^2$ 是对应的二维子向量。

之所以能消去绝对位置，只需两步三角恒等式：旋转矩阵的转置等于反方向转回去（$\mathbf{R}_{\Theta, m}^\top = \mathbf{R}_{\Theta, -m}$），再用和角公式合并 $\mathbf{R}_{\Theta, -m} \mathbf{R}_{\Theta, n} = \mathbf{R}_{\Theta, n-m}$，且行列式恒为 `1`，不会破坏注意力点积的 $1/\sqrt{d_h}$ 方差缩放。

![图 0-SVG-3 1D RoPE 二维指针旋转与相对夹角不变直觉图](../figures/svg/svg_ch00_rope_clock.svg)

> **15 秒整数手算**：取单平面 $d_h = 2$、每步转 $\theta_0 = \pi/2$（$90^\circ$），固定内容向量 $\mathbf{q} = [2, 0]^\top$、$\mathbf{k} = [0, 3]^\top$：
>
> - **位置 $(m, n) = (2, 3)$**：相对距离 $n - m = +1$，把 $\mathbf{k}$ 逆时针转 $90^\circ$ 得 $[-3, 0]^\top$，与 $\mathbf{q} = [2, 0]^\top$ 点积得 **`-6`**；
> - **整体平移 100 帧到 $(102, 103)$**：相对距离仍是 $+1$，点积精确保持 **`-6`**；
> - **调换顺序令 $(m, n) = (3, 2)$**：相对距离翻成 $-1$，$\mathbf{k}$ 顺时针转 $90^\circ$ 得 $[3, 0]^\top$，点积精确翻号为 **`+6`**。
>
> 在长音频里，把基频底数 $B_{\mathrm{rope}}$ 从 $10^4$ 升到 $10^6$，能让 $d_h=128$ 的最慢指针波长从 `5.4 万` 帧拉长到 **`506 万`** 帧，1 小时 `12.5 Hz` 语音（`4.5 万` 帧）连 `1%` 圈都走不完，彻底避免慢针绕圈混淆。工程上应在写入 KV 缓存前给键旋转，并且流式分块推理时须维持全局单调递增索引——一旦第 2 块把位置索引归零，模型就会误以为新帧与第 0 帧重叠而突然失忆。

![图4 1D RoPE 相对距离衰减与帧率/GQA 联合降低长音频 KV 显存](../figures/fig04_ch00_rope_kv_growth.png)

图 4 左栏对比不同基频底数下 64 对平面的平均余弦随相对距离的变化，右栏把“帧率压到 `12.5 Hz` + GQA-4”联手带来的 `16×` 显存压降（`87.89 → 5.49 GiB`）直观呈现出来。进入[第 6 章](06_multistream-omni-architectures.md)音画同框时，1D RoPE 会自然扩展为沿时间、高度、宽度三轴分配频段的 **3D `TMRoPE`**。

下面嵌入的离线微模拟器可以直接交互验算本章三大难点：在采样页点「Ch00 手算混叠」核对 `6.5 kHz @ 8 kHz → 1.5 kHz`，在 STFT 页拖动窗长（`4 ms → 64 ms`）看时频分辨率拉锯，在 RoPE 页把 `(m, n)` 整体平移 `+100` 格验证内积 `-6` 精确不变。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim01_math_sampling_stft_rope.html?embed=1" data-sim-title="Sim-01 数学真核实验室：采样混叠 FFT · STFT 窗长权衡 · RoPE 复平面旋转">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-01 数学真核实验室——采样混叠 FFT · STFT 窗长权衡 · RoPE 复平面旋转
      <span class="sim-embed-sub">按需加载 · 实时调节采样频率、STFT 窗长（4 ms / 64 点至 64 ms / 1024 点）与 RoPE 位置索引，交互验算式 0-1、式 0-7 与式 0-12</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim01_math_sampling_stft_rope.html" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a id="omni-mini-1a"></a>

> **Omni-Mini 贯通站 1a / 9（信号量化与因果注意力）**：一键核验参考解 `.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --exercise E00-01` 与 `--exercise E00-08`；动手填空见 `codes/chapters/ch00/student/stubs.py`，完成后用 `omni_lab.py check ch00` 验收，下一站前往[第 2 章 · 站 1b](02_acoustic-frontends-ssl.md#omni-mini-1b)。

---

<a name="sec-0-3"></a>

## 0.3 全书数学归口速查与零 GPU 练习入口

<a name="sec-0-3-1"></a>

### 0.3.1 本章公式与后续专用数学归口检索表

| 知识模块 | 核心公式或机理 | 主讲归口位置 | 主要服务章节 |
|---|---|---|---|
| 采样混叠、吉布斯振铃与均匀 PCM / 分贝 | 式 (0-1)–(0-3) $f_{\mathrm{alias}}$、每 bit 约涨 `6 dB` | 本章 [§0.1.1](#sec-0-1-1)–[§0.1.2](#sec-0-1-2)（积分详推见第 14 章） | 第 1、2、3、10、14、18、20 章 |
| 余弦相似度、稳定 Softmax 与非对称 KL | 式 (0-4)–(0-6) $\operatorname{LSE}$ 与 $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ | 本章 [§0.1.3](#sec-0-1-3)–[§0.1.4](#sec-0-1-4) | 全书分类、蒸馏与 RL 对齐 |
| STFT $X[k,\ell]$、Hann COLA 与对数梅尔谱 | 式 (0-7)–(0-9) $W_2[n]=1.5$ 与 $\mathbf{W}_{\mathrm{mel}}\lvert\mathbf{X}\rvert^2$ | 本章 [§0.2.1](#sec-0-2-1)–[§0.2.2](#sec-0-2-2) | 第 2、3、4、5、8 章 |
| 1D 因果卷积感受野、因果 GQA 与 1D RoPE | 式 (0-10)–(0-12) $R_l$、$M_{\mathrm{KV}}$ 与 $\mathbf{R}_{\Theta, n-m}$ | 本章 [§0.2.3](#sec-0-2-3)–[§0.2.5](#sec-0-2-5) | 全书编码器与 Transformer 主干 |
| VQ-VAE、STE、RVQ 与 FSQ/LFQ | 承诺损失、EMA 重启、混合进制双射 | [第 3 章 §3.1–§3.2](03_neural-codecs-tokenizers.md#sec-3-1) | 第 3、4、5、6、8 章离散编解码 |
| 连接主义时序分类（CTC） | $\mathcal{B}$ 折叠算子与前后向动态规划 | [第 4 章 §4.1](04_asr-translation-speaker.md#sec-4-1) | 第 2、4 章语音识别与翻译 |
| 最优传输条件流匹配（OT-CFM）与 CFG | 直线条件速度场、ODE 积分与 $w_{\mathrm{cfg}}$ | [第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2) | 第 5、8、14、17 章连续生成 |
| 多码本 Delay Pattern 与 3D TMRoPE | 阶梯延迟 $T_a+Q-1$、毫秒时钟 | [第 6 章 §6.1、§6.3](06_multistream-omni-architectures.md#sec-6-1) | 第 6、9、14、19 章全模态主干 |
| 序列决策与音频强化学习 | 离策略比率、裁剪目标与组内相对优势 | [第 13 章 §13.1](13_audio-reinforcement-learning.md#sec-13-1) | 第 7、13 章音频推理与 RL |
| 关卡 3 高阶定理与边界证明 | GSPO 方差界、CTMC ELBO、FOA 球谐与海森量化 | [附录 C](23_appendix-advanced-math.md) | 前沿专题与高阶选读节 |

拿齐了采样、量化、时频、卷积与注意力的数学尺子，现在我们可以把镜头从“一段波形怎么算”拉升到“整个语音与全模态大模型怎么建”。在接下来的[第 1 章](01_problem-definition.md)里，我们将先听两段一字不差却意思完全相反的真实中文语音，亲耳见证纯文本识别为何丢失 `81%` 的意图信息，再顺着速率鸿沟、KV 显存与实时因子三本硬账，把六大主流架构范式一次看透。

### 配套动手微玩具与独立习题册（E00-01 ～ E00-08，共 8 题）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **8 道零 GPU 分阶练习（E00-01 ～ E00-08）**收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy01`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 01`，亲耳对比“混叠怪音与 STFT 测不准拖尾”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **打开本章完整习题与分步解析**：[第 0 章 · 声音信号、信息论与序列注意力按需基石 · 配套习题册（8 题）](../exercises/ex00_math-foundations.md)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E00-01` 或 `check ch00`
