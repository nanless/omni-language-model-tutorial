# 第 2 章 · 听觉前端、自监督编码器与跨模态投影

🌐 **简体中文** ｜ [English](../chapters_en/02_acoustic-frontends-ssl.md)

> **前置与阅读指引**：本章承接[第 0 章 §0.2.1–§0.2.3](00_math-foundations.md#sec-0-2-1)已建立的 STFT 复谱（式 0-7）、周期 Hann 窗 WOLA/COLA 重建（式 0-8）、对数梅尔压缩（式 0-9）与一维因果空洞卷积感受野（式 0-10），不再重复基础推导，直接切入工业听觉前端的增量差异与工程边界。端到端 ASR 解码归口[第 4 章](04_asr-translation-speaker.md)，离散神经编解码器归口[第 3 章](03_neural-codecs-tokenizers.md)，全模态多流主干归口[第 6 章](06_multistream-omni-architectures.md)。配合查阅 [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md)、[HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)、[HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md) 与 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html) 效果更佳。

第 1 章揭示了声音进入大语言模型时的**速率鸿沟**：每秒 $16{,}000$ 个采样点的连续声波远超自注意力的上下文承受极限。本章追踪同一段 **$10\ \mathrm{s}$、$16\ \mathrm{kHz}$ 单声道语音**（共约 25 个汉字，形状 `(B, 160000)`；按稳态补齐计 `1,000` 帧，无填充有效 STFT 为 $1+\lfloor(160{,}000-400)/160\rfloor = 998$ 帧），回答三个递进问题：梅尔前端标度差异与时频掩码如何决定特征质量；多级步幅卷积与自监督编码器如何在 $50\ \mathrm{Hz}$ 至 $6.25\ \mathrm{Hz}$ 提取语音、声景与音乐语义并守住因果底线；五类跨模态适配器如何把连续音频压进大模型算力预算。

### 本章核心符号速查

| 符号 | 角色定位 | 中文人话含义 | 典型维度 / 单位 / 取值 |
|---|---|---|---|
| $m_{\mathrm{HTK}}, m_{\mathrm{Slaney}}, W_{\mathrm{mel}}$ | 状态 / 调控 | 两套梅尔频率标度与三角滤波器矩阵 | $1000\ \mathrm{Hz}$ 对应 `999.986` / `15.000 mel` |
| $R_L^{(t)}, R_L^{(f)}, R_{\mathrm{wav}}, L_{\mathrm{la}}$ | 输出 / 调控 | 二维梅尔感受野、折合波形视野与卷积前瞻 | 正整数采样点或帧，因果时 $L_{\mathrm{la}} \equiv 0$ |
| $\mathcal{M}, \mathbf{c}_t, \mathbf{q}_t, z_t, \kappa, T_{\mathrm{hub}}$ | 状态 / 调控 | 掩码帧集合、上下文/量化向量、伪标签与低温系数 | $\kappa = T_{\mathrm{hub}} = 0.1$，余弦相似度 $\in [-1, 1]$ |
| $\mathbf{H}_a, \mathbf{Z}_a, r, W, N_q$ | 输入 / 输出 | 编码器输出特征、对齐后音频序列与压缩超参 | `(B, T', d_a) → (B, T_a, d_llm)` |
| $\alpha_t, \beta_{\mathrm{cif}}, a, \gamma_l$ | 状态 / 调控 | CIF 帧权重、发放阈值、水位累积器与交叉注意力门控 | $\alpha_t \in (0,1)$，$\beta_{\mathrm{cif}}=1.0$，$\gamma_l$ 零初始化 |

---

<a name="sec-2-1"></a>

## 2.1 时频前端增量：HTK 与 Slaney 标度、空带陷阱及 SpecAugment

关于 STFT 复谱定义、时频不确定性权衡、周期 Hann 窗 WOLA 完美重建与对数梅尔能量压缩的基础推导，直接回引[第 0 章 §0.2.1–§0.2.2](00_math-foundations.md#sec-0-2-1)（式 0-7～0-9）。在本章 `16 kHz`、$N_{\mathrm{win}}=N_{\mathrm{fft}}=400$（$25\ \mathrm{ms}$）、$H=160$（$10\ \mathrm{ms}$）的标准配置下，`E02-02` 实测内部区 WOLA 重建误差仅 $3.33 \times 10^{-16}$（双精度机器零），确认 **STFT 复谱本身无损**；真正的不可逆信息压缩始于丢弃相位与合并梅尔频带。

看下方图 95 前，先把音频张量想成一叠“三维作业本”：`B` 是同时处理的作业本册数（批次大小）。声学软件画频谱图时习惯竖着排频率、横着排时间，所以写成 `(B, F, T)`（每页 `F` 行频率、`T` 列时间）；可语言模型习惯像读文字一样逐行往后读时间步，因此特征进入编码器前要把这页纸旋转 `90°`，转置成 `(B, T, D)`（`T` 行时间、`D` 列特征）。

![图95 从原始 10 秒 16 kHz 声波到全模态大语言模型序列流的六步张量形状与速率压缩链](../figures/fig95_concept_waveform_to_llm_chain.png)

*图 95 导读：看什么——自左向右 6 张卡片追踪同一段 `10 s · 16 kHz` 语音（`int16`, `256 kbps`）逐级瘦身；轴与转置在哪里——框② `STFT (B, 201, 1000)` 与框③ `Log-Mel (B, 80, 1000)` 采用音频惯例 `(B, 频率 F, 时间 T)`，进入框④ `音频编码器 (B, 500, d_a)`、框⑤ `跨模态投影 (B, 125, d_llm)` 与框⑥ `LLM 序列流 (B, L + 125, d)` 时，第 2 维变为时间步、第 3 维变为通道维，完成 `(B, F, T) → (B, T, D)` 的轴转置；证明哪句结论——总序列长度从 `160,000` 压至 `125` 步（总压缩 `1,280×`），使自注意力二次开销直降 `1.64 × 10⁶` 倍，而 `wav2vec 2.0 / HuBERT / WavLM` 等原始波形 SSL 则绕过框②～③直达框④。*

<a name="sec-2-1-1"></a>

### 2.1.1 HTK 与 Slaney 梅尔频率映射：量纲分歧与拐点平滑性

工业听觉前端最隐蔽的“无报错掉点”根源，在于混用了 **HTK / Kaldi** 与 **Slaney / librosa / Whisper** 两套梅尔实现。两套方案先在频率映射函数上就分道扬镳：HTK 在全频段套用单一对数曲线，而 Slaney 在 $1{,}000\ \mathrm{Hz}$ 以下保持严格线性以保护低频基音与前两共振峰，在 $1{,}000\ \mathrm{Hz}$ 以上才切换为对数刻度。Slaney 里的四个常数很好记：$1{,}000\ \mathrm{Hz}$ 以下固定每 $200/3 \approx 66.7\ \mathrm{Hz}$ 记 `1 mel`（所以 $1{,}000\ \mathrm{Hz}$ 恰好等于 `15 mel`）；$1{,}000\ \mathrm{Hz}$ 以上频率每翻 `6.4` 倍记 `27 mel`，刚好让拐点两侧斜率几乎无缝衔接（`0.0150` vs `0.0146`）：

$$
\begin{aligned}
m_{\mathrm{HTK}}(f)
&= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
m_{\mathrm{Slaney}}(f)
&= \begin{cases}
\dfrac{3 f}{200}, & 0 \le f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln(6.4)}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}
\end{cases}
\end{aligned}
\tag{2-1}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $f$ | 输入 | 线性物理频率 | 实标量，单位 $\mathrm{Hz}$，$f \in [0, f_s/2]$ |
| $m_{\mathrm{HTK}}(f)$ | 输出·目标 | HTK / Kaldi 全对数标度下的梅尔频率 | 实标量，单位 `mel`（$0\text{–}8\ \mathrm{kHz}$ 对应 `0–2840.02 mel`） |
| $m_{\mathrm{Slaney}}(f)$ | 输出·目标 | Slaney / librosa 分段线性-对数标度下的梅尔频率 | 实标量，单位 `mel`（$1\ \mathrm{kHz}$ 处精确为 `15.000 mel`） |
| $1000\ \mathrm{Hz}$ | 调控 | Slaney 标度线性段与对数段的衔接拐点 | 固定声学阈值，对应 $200/3\ \mathrm{Hz/mel}$ 线性步长 |

> **30 秒代入验算**：将锚点 $f = 1{,}000\ \mathrm{Hz}$ 代入式 `(2-1)`：HTK 得 $2595 \log_{10}(1 + 1000/700) \approx 2595 \times 0.385351 = \mathbf{999.986\ \mathrm{mel}}$；Slaney 在拐点左侧得 $3 \times 1000 / 200 = \mathbf{15.000\ \mathrm{mel}}$，右侧得 $15 + 0 = \mathbf{15.000\ \mathrm{mel}}$，函数严格连续。再核对拐点两侧斜率：左导数 $3/200 = 0.01500\ \mathrm{mel/Hz}$，右导数 $27 / (1000\ln 6.4) \approx 0.01455\ \mathrm{mel/Hz}$，仅差 $3\%$，过渡平顺。

<details data-pdf-mode="open-compact">
<summary>推导证明：HTK 与 Slaney 标度的逆映射闭式解（用于等距切分滤波器中心点）</summary>

在梅尔轴上等距取 $B_{\mathrm{mel}} + 2$ 个节点后，需由逆映射还原回物理频率 $\mathrm{Hz}$ 才能构建三角形滤波器组。对式 `(2-1)` 逐段求解反函数：

$$
\begin{aligned}
f_{\mathrm{HTK}}(m) &= 700\left(10^{m / 2595} - 1\right), \\
f_{\mathrm{Slaney}}(m) &=
\begin{cases}
\dfrac{200}{3}\, m, & 0 \le m < 15, \\[6pt]
1000 \cdot 6.4^{(m - 15)/27}, & m \ge 15
\end{cases}
\end{aligned}
$$

在 $f_s = 16\ \mathrm{kHz}$、$B_{\mathrm{mel}} = 80$ 下，两套逆映射排出的 $1{,}000\ \mathrm{Hz}$ 以下滤波器数量非常接近（HTK 为 $28$ 个占 $35.0\%$，Slaney 为 $26$ 个占 $32.5\%$），说明二者真正的工程分歧不在频率排布，而在下一步的滤波器幅度归一化。

</details>

> **失效边界**：直接把 HTK 的梅尔刻度数值混入 Slaney 逆映射函数（或反过来）会造成全频段频率错位，训练与推理阶段必须成对锁定同一套正/逆映射。

<a name="sec-2-1-2"></a>

### 2.1.2 等峰高 vs 等面积归一化与 128-Mel 短 FFT 空带陷阱

设第 $b$ 个三角形滤波器的左端、中心与右端物理频率为 $(f_b, f_{b+1}, f_{b+2})$，其峰值高度为 `1`、两端线性降到 `0` 的三角响应记作 $T_b(f)$（底宽 $W_b = f_{b+2} - f_b$）。拿一段各频点功率恒为 `1.0` 的平坦白噪声手算一笔对比账：低频窄三角若只覆盖 `3` 个频点（权重 `[0.5, 1.0, 0.5]`），加权求和仅得 **`2.0`**；高频宽三角底宽拉大 `4` 倍后内含 `15` 个非零频点（对称斜坡 `[0.125, 0.25, ..., 1.0, ..., 0.125]`），峰高仍为 `1.0`，求和一下涨到 **`8.0`**（凭空放大 `4.0×`）。**HTK 等峰高**保留峰高 `1`，导致高频白噪声被大幅抬升；**Slaney 等面积**则把每个三角除以自身面积（底宽 $W_b$、高 `1` 的三角形面积恰为 $W_b / 2$，除以面积等于乘 $2 / W_b$）——窄三角乘 $2/W_1$、宽三角乘 $2/(4 W_1)$ 刚好缩小 `4×`，把高低频白噪声输出比从 `4.0×` 精确拉回 **`1.0×`**：

$$
W_{\mathrm{HTK}}[b, k] = T_b(f_k), \qquad
W_{\mathrm{Slaney}}[b, k] = \frac{2}{f_{b+2} - f_b}\, T_b(f_k)
\tag{2-2}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $b, k$ | 状态 | 梅尔通道索引与 STFT 单边线性频点索引 | $b \in \{0, \dots, B_{\mathrm{mel}}-1\}$，$k \in \{0, \dots, N_{\mathrm{fft}}/2\}$ |
| $f_k$ | 输入 | 第 $k$ 个 STFT 频点对应的物理频率 | $f_k = k f_s / N_{\mathrm{fft}}$（单位 $\mathrm{Hz}$），相邻间隔 $\Delta f = f_s / N_{\mathrm{fft}}$ |
| $f_b, f_{b+1}, f_{b+2}$ | 调控 | 第 $b$ 个三角形滤波器的左端、峰值中心与右端频率 | 严格递增物理频率（$\mathrm{Hz}$），底宽 $W_b = f_{b+2} - f_b$ |
| $T_b(f_k)$ | 状态 | 峰值高度恒为 $1$ 的标准三角形带通响应 | $\max\!\bigl(0,\min(\frac{f_k-f_b}{f_{b+1}-f_b},\frac{f_{b+2}-f_k}{f_{b+2}-f_{b+1}})\bigr)\in[0,1]$ |
| $W_{\mathrm{HTK}}, W_{\mathrm{Slaney}}$ | 输出·目标 | 等峰高与等面积两套梅尔滤波器组投影矩阵 | 非负矩阵 $\mathbb{R}_{\ge 0}^{B_{\mathrm{mel}} \times (N_{\mathrm{fft}}/2 + 1)}$ |

> **30 秒代入验算**：
>
> - **① 高频能量倾斜**：运行 `compare_htk_slaney(16000, 512, 80)`，平坦白噪声下最高 $1/4$ 与最低 $1/4$ 频带均值比在 HTK 下高达 **`6.515×`（`+8.1 dB`）**，在 Slaney 下仅 **`1.005×`（`0.0 dB`）**（128 通道 `N_fft=1024` 时为 `6.525×` vs `1.001×`）。
> - **② 128-Mel 短 FFT 空带陷阱（`E02-01`）**：现代前端普遍采用 `128-Mel`（Whisper-v3、Qwen3/3.5-Omni AuT、Voxtral）。在 $f_s = 16\ \mathrm{kHz}$ 下，HTK 第 0 号三角底宽仅 `27.89 Hz`（Slaney 为 `46.77 Hz`）；若取 $N_{\mathrm{fft}} = 400$（频点间距 $\Delta f = 40.0\ \mathrm{Hz}$），第 0 号小三角完全掉在两个离散频点缝隙里，产出全零死通道：

```text
FFT 频点网格 (N_fft=400):  | 0 Hz (端点权重=0)               | 40 Hz             | 80 Hz
HTK 第 0 号小三角:         <==== 0 .. 27.89 Hz ====>  (一个正频点都没踩中 -> 整行全 0!)
```

不同 `N_fft` 下的空带数量对照如下（零填充至 $N_{\mathrm{fft}} = 1{,}024$ 后两套空带全部归零）：

| FFT 网格点数 $N_{\mathrm{fft}}$ | 频点间距 $\Delta f$（$16\ \mathrm{kHz}$） | HTK 128-Mel 空带数 | Slaney 128-Mel 空带数 |
|---:|---:|---:|---:|
| `256` | `62.500 Hz` | `14` 带 | `13` 带 |
| `400` | `40.000 Hz` | **`4` 带** | `0` 带 |
| `512` | `31.250 Hz` | `1` 带 | `0` 带 |
| `1,024`（零填充） | `15.625 Hz` | **`0` 带** | **`0` 带** |

<details data-pdf-mode="open-compact">
<summary>推导证明：Slaney 等面积归一化因子的连续面积积分来源</summary>

对底宽 $W_b = f_{b+2} - f_b$、峰高 $1$ 的任意非对称三角形 $T_b(f)$ 沿频率轴积分，其连续面积仅由底宽决定：

$$
\int_{f_b}^{f_{b+2}} T_b(f)\,\mathrm{d}f
= \frac{1}{2}(f_{b+1} - f_b)\cdot 1 + \frac{1}{2}(f_{b+2} - f_{b+1})\cdot 1
= \frac{f_{b+2} - f_b}{2}
$$

将 $T_b(f)$ 除以该连续面积就得到式 `(2-2)` 的缩放因子 $\frac{2}{f_{b+2} - f_b}$。于是离散频点行和 $\sum_k W_{\mathrm{Slaney}}[b, k] \approx 1 / \Delta f$ 在全频段近似恒定，而 $\sum_k W_{\mathrm{HTK}}[b, k] \approx W_b / (2\Delta f)$ 随带宽线性放大。

</details>

![图9 HTK 与 Slaney 梅尔频率映射曲线及 40 通道等峰高对等面积归一化的白噪声高频增益偏差](../figures/fig09_ch02_htk_vs_slaney_mel.png)

*图 9 导读：看什么——左图 (a) 比较归一化后的频率映射曲线，右图 (b) 比较 40 通道相对第 0 通道的白噪声增益；轴是什么——左图横轴为物理频率（$\mathrm{kHz}$）、纵轴为归一化梅尔值，右图横轴为滤波器索引 $m=0\sim 39$、纵轴为相对增益（$\mathrm{dB}$）；证明哪句结论——左图说明两套频率排布差异极小，右图则坐实真正导致 `+8.1 dB`（80 通道四分位均值比）至 `> +10 dB`（40 通道首尾单带比）高频倾斜的罪魁祸首是等峰高归一化。*

> **失效边界**：推理管线若将 Slaney 面积归一化特征送入以 HTK 等峰高特征预训练的编码器（或反之），白噪声高低频均值比立刻漂移 `6.5×`（`+8.1 dB`），不改任何权重即可观察到识别词错误率明显恶化；在 `128-Mel` 下若沿用 `N_fft=400` 且未零填充，HTK 前端低频 4 维将永久输出截断常量。

<a name="sec-2-1-3"></a>

### 2.1.3 SpecAugment 时频掩码正则化与前端物理探针试听

将对数梅尔谱送入神经网络训练前，工业 ASR 与通用音频编码器普遍在特征域直接施加 **SpecAugment**（Park 等，`arXiv:1904.08779`）——做法极其朴素，几乎零 CPU 开销：把梅尔谱当作一张二维码似的二维图像，拿黑笔随机涂掉 $m_F$ 条横带（遮频率）和 $m_T$ 条竖带（遮时间），逼迫编码器依靠上下文共振峰与前后音节补全被挡住的内容：

```text
频率 b ^  ....###........###....   (### = 涂黑的竖向时间条带)
       |  ######################   (整行涂黑 = 横向频率条带，横竖交叉处重合)
       |  ....###........###....   -> 时间帧 l
```

写成数学记号就是“只要像素 $(b, \ell)$ 落进任意一条横带或竖带，就替换成填充值 $\mu_{\mathrm{fill}}$”：

$$
\tilde{M}_{\mathrm{mel}}[b, \ell] =
\begin{cases}
\mu_{\mathrm{fill}}, & b \in \bigcup_{r=1}^{m_F}[f_0^{(r)},\, f_0^{(r)} + w_F^{(r)}) \;\lor\; \ell \in \bigcup_{s=1}^{m_T}[t_0^{(s)},\, t_0^{(s)} + w_T^{(s)}), \\[6pt]
M_{\mathrm{mel}}[b, \ell], & \text{otherwise}
\end{cases}
\tag{2-3}
$$

> **符号速译**：$M_{\mathrm{mel}}[b,\ell]$ 为原谱图（输入），$\tilde{M}_{\mathrm{mel}}[b,\ell]$ 为涂黑后谱图（输出），$b\in\{0,\dots,B_{\mathrm{mel}}-1\}$ 为频带号、$\ell\in\{0,\dots,L-1\}$ 为帧号；$\lor$ 表示“或”；$m_F, m_T$ 为横竖条带数（常见各 2 条），宽度按上限 $F_{\max}, T_{\max}$ 与句长比上限 $p_T\in(0,1)$ 均匀采样 $w_F^{(r)}\sim\mathcal{U}(0,F_{\max})$、$w_T^{(s)}\sim\mathcal{U}(0,\min(T_{\max},p_T L))$，起点为随机位置 $f_0^{(r)}, t_0^{(s)}$；$\mu_{\mathrm{fill}}$ 取句内均值或归一化后的 `0`。
>
> **30 秒容斥验算**：在 `80 × 1000` 谱图上涂 2 条 $w_F=15$ 横带（占 $30/80 = 37.5\%$）与 2 条 $w_T=40$ 竖带（占 $80/1000 = 8.0\%$，各不重叠）。为什么总遮蔽不是简单相加 `37.5% + 8.0% = 45.5%`？因为横竖带交叉的小方块被算了两次！先算**未被遮蔽比例** $(1 - 30/80)(1 - 80/1000) = 0.625 \times 0.92 = 57.5\%$，再用 `1` 减掉得实际遮蔽 **`42.5%`**。

> **失效边界**：若在极短指令（`< 0.5 s`）上未按句长比例上限 $p_T$（典型 $p_T \le 0.2$）裁剪时间掩码宽度，单条掩码可能抹除整个唤醒词；且 SpecAugment 仅在训练阶段启用，推理期必须关闭。

<details>
<summary>扩展阅读：经典 39 维 MFCC 正交去相关与物理信息保留三探针（对应练习 E02-03、E02-04）</summary>

1. **正交 DCT-II 与 39 维 MFCC**：相邻梅尔三角窗重叠达 `50%`，传统对角协方差 GMM-HMM 必须沿频率轴乘以正交归一化 DCT-II 矩阵 $C[c, b] = \alpha_c \cos\!\left(\frac{\pi c (2b+1)}{2B_{\mathrm{mel}}}\right)$（$c=0$ 取 $\sqrt{1/B_{\mathrm{mel}}}$，$c\ge 1$ 取 $\sqrt{2/B_{\mathrm{mel}}}$），截留前 13 维静态倒谱剥离声带周期细锯齿，再沿 5 帧窗口（$W_\Delta = 2$，分母 $2\sum_{d=1}^2 d^2 = 10$）计算一阶速度 $\Delta \mathbf{c}_\ell$ 与二阶加速度 $\Delta^2 \mathbf{c}_\ell$ 拼成 39 维 MFCC。`E02-03` 实测 $40\times 40$ 矩阵正交误差仅 `5.06 × 10⁻¹⁵`，样本协方差非对角范数比 $\rho_{\mathrm{off}}(\mathbf{\Sigma}) = \|\mathbf{\Sigma}-\operatorname{diag}(\mathbf{\Sigma})\|_F / \|\mathbf{\Sigma}\|_F$ 从 `0.9225` 降至 `0.7821`。现代卷积与 ViT 编码器放弃 MFCC、直吃对数梅尔谱，因为 DCT-II 是全局频率混合，会破坏共振峰局部平移的卷积等变性。
2. **物理信息保留三探针**：丢弃相位并压成梅尔谱后，三把可复算探针量化了信息残留——① 帧均方根能量 $E_{\mathrm{dB}}[\ell] = 20\log_{10}\max(E_{\mathrm{rms}}[\ell], 10^{-12})$ 刻画响度与静音端点（`E02-04` 均值 `-12.56 dB`）；② 归一化自相关配三点抛物线插值 $\hat{f}_0[\ell] = f_s / (m^* + \delta_{\mathrm{parab}})$（取满足 $r_\ell[m]\ge 0.92\max r_\ell$ 的最早局部峰以防半倍频误判），在 `E02-04` 浊音占比 `1.0` 且平均绝对误差仅 `0.092 Hz`；③ 梅尔阻尼右伪逆 $\hat{\mathbf{P}} = \max(\mathbf{W}_{\mathrm{mel}}^\top(\mathbf{W}_{\mathrm{mel}}\mathbf{W}_{\mathrm{mel}}^\top + \lambda \mathbf{I})^{-1}\mathbf{P}_{\mathrm{mel}}, 0)$ 配 16 轮补零防边界奇异性的 Griffin-Lim 相位还原，`40` 通道对数谱距离（LSD）为 `26.428 dB`，压到 `8` 通道后暴涨至 `47.777 dB`（退化 `+21.35 dB`），共振峰彻底粘连。

</details>

<a name="sec-2-1-4"></a>

### 2.1.4 配套听觉对比实验（6 段 16 kHz 真实中文女声干声基准 WAV）

下表 6 段 `16 kHz`、`2.015 s` 确定性音频由 `generate_ch02_audio.py` 生成（种子 `2026`，共享导出增益 `0.60`，见 [MANIFEST.json](../codes/chapters/ch02/audio/MANIFEST.json)）。母源为公有领域真实中文女声（`zh_female_clean.wav`，LibriVox Public Domain Mark 1.0）；**试听前请先调低音量**，并按下面三组 A/B 顺序依次对比：

1. **A/B 组 1（STFT 无损验证，回锚[第 0 章式 0-8](00_math-foundations.md#sec-0-2-1)）**：先听 `ch02_vowel_clean.wav`，再听 `ch02_stft_cola_recon.wav`，全段 `0.00～2.015 s` 听不出任何音色差别，直观验证周期 Hann 窗 STFT→iSTFT 无损。
2. **A/B 组 2（频域梅尔压缩，回锚式 `2-1`～`2-2`）**：先听 `ch02_mel_40bin_inv.wav`，再听 `ch02_mel_8bin_coarse.wav`，重点盯 `0.50～1.50 s` 连续音节过渡段，感受 8 通道粗梅尔把共振峰压糊后的发闷感。
3. **A/B 组 3（时域朴素降采，回锚 §2.2 式 `2-5` 动机）**：先听 `ch02_stride_50hz.wav`，再听 `ch02_stride_12hz.wav`，重点听 `0.20～0.80 s` 音节起首爆发音，感受 80 ms 硬平均把清脆辅音抹平的块状台阶感。

| 组别与试听音频（2.015 s，16 kHz 真实中文女声） | 有效 / 峰值电平（dBFS） | 秒级锚点与聆听重点 | 听觉现象与对应公式 |
|---|---|---|---|
| **组 1A**：[ch02_vowel_clean.wav](../codes/chapters/ch02/audio/ch02_vowel_clean.wav) | $-22.71$ / $-6.60$ | `0.00～2.015 s` 全段清辅音与元音边界 | 真实女声干声基准：共振峰与气声擦音自然清晰 |
| **组 1B**：[ch02_stft_cola_recon.wav](../codes/chapters/ch02/audio/ch02_stft_cola_recon.wav) | $-22.71$ / $-6.60$ | `0.00～2.015 s` 全段对比组 1A | Hann 窗 WOLA 无损重建（式 `0-8`），与原音无法分辨 |
| **组 2A**：[ch02_mel_40bin_inv.wav](../codes/chapters/ch02/audio/ch02_mel_40bin_inv.wav) | $-22.49$ / $-2.92$ | `0.50～1.50 s` 元音谐波与齿擦音 | 40 通道 HTK 梅尔伪逆（式 `2-1`～`2-2`）：语意清晰，带轻金属感 |
| **组 2B**：[ch02_mel_8bin_coarse.wav](../codes/chapters/ch02/audio/ch02_mel_8bin_coarse.wav) | $-22.32$ / $-1.08$ | `0.50～1.50 s` 连续音节过渡段 | 8 通道粗梅尔反例：共振峰与谐波严重模糊，音色发闷 |
| **组 3A**：[ch02_stride_50hz.wav](../codes/chapters/ch02/audio/ch02_stride_50hz.wav) | $-23.02$ / $-5.86$ | `0.20～0.80 s` 音节起首瞬态 | 50 Hz（`20 ms` 分块平均）：元音平顺，辅音瞬态轮廓仍可辨 |
| **组 3B**：[ch02_stride_12hz.wav](../codes/chapters/ch02/audio/ch02_stride_12hz.wav) | $-24.28$ / $-6.08$ | `0.20～0.80 s` 爆发音与短音节起首 | 12.5 Hz 朴素 `80 ms` 分块反例：瞬态明显抹平，伴块状台阶感 |

听觉实验直接引出 §2.2 的核心问题：只要梅尔通道数 $\ge 40\text{–}80$，频率压缩仍保留清晰语义；但若把 `100 Hz` 谱简单每 8 帧平均成 `12.5 Hz`，相对幅度误差会从 `50 Hz` 的 `0.1196` 跳升至 `0.3570`（`E02-08`），爆发音被瞬间抹平。现代听觉前端因此必须依靠可学习步幅卷积，把被压缩掉的时间细节转存进高维通道。

---

<a name="sec-2-2"></a>

## 2.2 二维步幅下采样、因果前瞻边界与工业听觉前端

[第 0 章式 (0-10)](00_math-foundations.md#sec-0-2-3) 已推导出一维卷积的累积步长 $S_l = \prod_{j=1}^l s_j$、感受野递推 $R_l = R_{l-1} + (k_l-1)d_l S_{l-1}$ 与严格因果左侧补零法则。本节补充三项工业前端最容易出错的增量账本：不同填充模式下的**精确原始输入闭区间与前瞻帧数**、**二维梅尔卷积折合原始波形的精确毫秒视野**，以及五大代表性工业前端的逐项复算。

<a name="sec-2-2-1"></a>

### 2.2.1 填充模式、精确输入闭区间与波形尺度映射

仅凭感受野宽度 $R_L$ 无法区分因果与双向卷积。先拿单层 `(k=3, s=2)` 在输出步 $t=1$（名义输入时刻 $st=2$）做 3 格手算一眼看清：

| 单层 `(k=3, s=2)` 填充方式 | 左侧补零 $p$ | 算 $t=1$ 读取的 3 格输入 | 相对时刻 `2` 的未来前瞻 $L_{\mathrm{la}}$ |
|---|---:|---|---:|
| **严格因果（左补零）** | $p = k - 1 = 2$ | `[0, 1, 2]`（全在当前与过去） | **`0` 帧**（零未来泄漏） |
| **对称居中（左右各补 1）** | $p = 1$ | `[1, 2, 3]`（右端伸进了时刻 `3`） | **`1` 帧**（偷看未来 1 帧） |

一般地，没有补零时第 $t$ 个输出覆盖 $[st,\; st+k-1]$；在输入左边垫入 $p$ 个零后整体左退 $p$ 格变成 $[st - p,\; st - p + k - 1]$，右端超出名义时刻 $st$ 的格数恰是 $k - 1 - p$。推广到 $L$ 层，把每层左填充 $p_l^{\mathrm{left}}$ 按前置步长 $S_{l-1}$ 折合进累积左填充 $P_l = P_{l-1} + p_l^{\mathrm{left}} S_{l-1}$（$P_0 = 0$），就能读出第 $L$ 层输出帧 $t$ 依赖的精确输入闭区间与**卷积前瞻** $L_{\mathrm{la}}$：

$$
n(t) \in \left[S_L t - P_L,\; S_L t - P_L + R_L - 1\right], \qquad
L_{\mathrm{la}} = \max\!\left(0,\; R_L - 1 - P_L\right)
\tag{2-4}
$$

> **符号速译**：$S_L, R_L$ 为 $L$ 层累积步长与感受野（同式 0-10）；$P_L = \sum_{j=1}^{L} p_j^{\mathrm{left}} S_{j-1}$ 为折合到原始输入的累积左填充；$n(t)$ 为输出帧 $t$ 读取的原始输入索引闭区间；$L_{\mathrm{la}}$ 为向未来偷看的输入步数。
>
> **三种填充模式与 3 层算例（`E02-08`）**：① **严格因果**：$p_l^{\mathrm{left}}=(k_l-1)d_l \Rightarrow P_L = R_L - 1 \Rightarrow L_{\mathrm{la}} \equiv 0$；② **对称居中**：$p_l^{\mathrm{left}}=\lfloor(k_l-1)d_l/2\rfloor \Rightarrow L_{\mathrm{la}}\approx\lfloor R_L/2\rfloor$；③ **无填充 Valid**：$P_L=0$，超出当前整步末端的重叠前瞻为 $R_L - S_L$（如 wav2vec 2.0 为 $400 - 320 = 80$ 点即 `5.0 ms`）。对 3 层 `(k=3, s=2, d=1)`（$S_3=8, R_3=15$）在 $t=2$（名义位置 `16`）处，严格因果（$P_3=14$）精确读 `[2, 16]`、前瞻 `0` 帧；对称居中（$P_3=7$）读 `[9, 23]`、偷看未来 `7` 帧（`70 ms`）。

工业编码器（Whisper、FastConformer、Qwen3/3.5/3.8-Omni AuT、Voxtral）多将二维卷积架在 `100 Hz` 梅尔谱上。拆成两步算清它的波形视野与延迟——**第一步，双轴独立算梅尔感受野**：时间轴与频率轴互不干扰，各自套用一次一维感受野递推：

$$
R_L^{(t)} = 1 + \sum_{j=1}^{L} (k_{j,t} - 1)\, d_{j,t}\, S_{j-1}^{(t)}, \qquad
R_L^{(f)} = 1 + \sum_{j=1}^{L} (k_{j,f} - 1)\, d_{j,f}\, S_{j-1}^{(f)}
$$

其中 $(k_{j,t}, k_{j,f})$、$(d_{j,t}, d_{j,f})$ 与 $(S_{j-1}^{(t)}, S_{j-1}^{(f)})$ 分别为第 $j$ 层在时间与频率两轴上的核宽、空洞率与进入该层前的累积步长，得到时间梅尔视野 $R_{\mathrm{mel}} = R_L^{(t)}$ 帧与频率视野 $R_L^{(f)}$ 通道。

**第二步，从梅尔帧换算回原始波形**：跨越 $R_{\mathrm{mel}}$ 个重叠梅尔帧覆盖多少原始采样点？看一眼 3 帧重叠阶梯图（$N_{\mathrm{win}}=400, H=160$）就不必死记——第 0 帧占满整窗 `400` 点，后面每多 1 帧只向右新探出 `160` 点，所以总长是 $N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)H$，绝不是 $R_{\mathrm{mel}}\cdot H$：

```text
梅尔帧 0: [0 ........... 399]                              (400 点)
梅尔帧 1:       [160 ........... 559]                      (+160 点)
梅尔帧 2:             [320 ........... 719]                (+160 点 -> 共 400 + 2×160 = 720 点)
```

由此写出折合原始波形的总视野 $R_{\mathrm{wav}}$、总步移 $S_{\mathrm{wav}}$ 与前端稳态算法等待下界 $T_{\mathrm{front}}$：

$$
R_{\mathrm{wav}} = N_{\mathrm{win}} + \left(R_{\mathrm{mel}} - 1\right) H, \qquad
S_{\mathrm{wav}} = S_L^{(t)} H, \qquad
T_{\mathrm{front}} = \frac{1000\, S_{\mathrm{wav}}}{f_s} + T_{\mathrm{la,conv}} + T_{\mathrm{la,attn}}
\tag{2-5}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $R_{\mathrm{mel}}, S_L^{(t)}$ | 输入 | 前一步得到的时间轴梅尔感受野帧数与总时间步长 | 正整数，$R_{\mathrm{mel}} = R_L^{(t)}$，$S_L^{(t)}=\prod_{i=1}^L s_{i,t}$ |
| $N_{\mathrm{win}}, H, f_s$ | 调控 | STFT 分析窗长、帧移与波形采样率 | 采样点数与 $\mathrm{Hz}$（标准 `16 kHz` 取 $400, 160, 16{,}000$） |
| $R_{\mathrm{wav}}$ | 输出·目标 | 单个输出特征折算回原始波形的总采样点数 | 正整数，物理时长 $1000\, R_{\mathrm{wav}} / f_s\ \mathrm{ms}$（$R_{\mathrm{mel}}=1$ 退回 $N_{\mathrm{win}}$） |
| $S_{\mathrm{wav}}, T_{\mathrm{hop}}$ | 状态 | 折合原始波形的总帧移点数与单步凑帧周期 | $S_{\mathrm{wav}} = S_L^{(t)} H$，$T_{\mathrm{hop}} = 1000\, S_{\mathrm{wav}} / f_s\ \mathrm{ms}$ |
| $T_{\mathrm{la,conv}}, T_{\mathrm{la,attn}}$ | 调控 | 卷积层与注意力层各自额外等待的未来音频时长 | 非负实数（$\mathrm{ms}$），严格因果下两者均为 `0.0 ms` |
| $T_{\mathrm{front}}$ | 输出·目标 | 前端稳态算法音频等待下界（不含计算与网络耗时） | 正实数（$\mathrm{ms}$），冷启动另需首分析窗 $1000\, N_{\mathrm{win}}/f_s\ \mathrm{ms}$ |

> **30 秒代入验算**：按 `16 kHz`、$N_{\mathrm{win}}=400, H=160$ 逐项复算三套标杆前端（含 `E02-05`）：

| 标杆前端 | 卷积结构与总步长 $S_L^{(t)}$ | 梅尔视野 $R_{\mathrm{mel}}$ | 折合波形视野 $R_{\mathrm{wav}}$ | 输出帧率 / 步移 / 备注 |
|---|---|---|---|---|
| **Whisper** | 2 层居中 `[(3,1),(3,2)]`，$S=2$ | $1+2+2=\mathbf{5}$ 帧 | $400+4\times 160=\mathbf{1{,}040}$ 点（`65.0 ms`） | `50.0 Hz` / `20 ms` |
| **Qwen3-Omni AuT** | 3 层 `Conv2D(3×3,s=2)`，$S=8$ | $1+2(1+2+4)=\mathbf{15}$ 帧 | $400+14\times 160=\mathbf{2{,}640}$ 点（`165.0 ms`） | `12.5 Hz` / `80 ms`（居中前瞻 `70 ms`） |
| **Qwen3.5/3.8 AuT** | 4 层 `Conv2D(3×3,s=2)`，$S=16$ | $1+2(1+2+4+8)=\mathbf{31}$ 帧 | $400+30\times 160=\mathbf{5{,}200}$ 点（`325.0 ms`） | **`6.25 Hz`** / `160 ms`（重叠 `165 ms`） |

<details data-pdf-mode="open-compact">
<summary>推导证明：式 (2-4) 多层卷积精确输入闭区间的数学归纳法</summary>

基例 $l = 0$ 时 $S_0 = 1, R_0 = 1, P_0 = 0$，输入自身区间 $[t, t]$ 平凡成立。设第 $l - 1$ 层输出索引 $u$ 对应原始输入闭区间 $[S_{l-1} u - P_{l-1},\; S_{l-1} u - P_{l-1} + R_{l-1} - 1]$。第 $l$ 层计算输出 $v$ 时读取第 $l - 1$ 层的 $[u_{\min}, u_{\max}] = [s_l v - p_l^{\mathrm{left}},\; s_l v - p_l^{\mathrm{left}} + (k_l - 1)d_l]$。分别将 $u_{\min}$ 代入左端点、$u_{\max}$ 代入右端点：

$$
\begin{aligned}
n_{\min}^{(l)}(v) &= S_{l-1}\bigl(s_l v - p_l^{\mathrm{left}}\bigr) - P_{l-1} = S_l v - P_l, \\
n_{\max}^{(l)}(v) &= n_{\min}^{(l)}(v) + S_{l-1}(k_l - 1)d_l + R_{l-1} - 1 = S_l v - P_l + R_l - 1
\end{aligned}
$$

两式合并即完成归纳，由此立即读取超前量 $L_{\mathrm{la}} = \max(0,\; n_{\max}^{(L)}(t) - S_L t) = \max(0,\; R_L - 1 - P_L)$。

</details>

> **失效边界**：手算波形视野时若误写为 $R_{\mathrm{mel}} \times H$ 而漏加首帧多出的 $N_{\mathrm{win}} - H = 240$ 点（`15.0 ms`），会对全部梅尔前端产生系统性偏差；在声称流式的架构中，只要残留任意一层居中卷积或 1 帧未来注意力，扰动未来输入必然导致历史输出产生非零偏移。

<a name="sec-2-2-2"></a>

### 2.2.2 工业听觉前端演进对照：从离线波形到零前瞻与 6.25 Hz

沿**“原始波形离线 → 梅尔谱提速 → `12.5 / 6.25 Hz` 降采与动态窗 → 严格因果零前瞻”**脉络，下表汇总经 `receptive_field.py` 与 `E02-05`～`E02-07` 核验的六套代表工业前端（默认 `16 kHz`、$N_{\mathrm{win}}=400, H=160$）：

| 前端架构 | 输入域与入口骨架 | 输出帧率 / 步移 | 入口波形 RF | 卷积前瞻 / 流式属性 | 编码器注意力与演进定位 |
|---|---|---|---|---|---|
| **wav2vec 2.0 / HuBERT** | 16 kHz PCM · 7 层 Valid CNN | `50.0 Hz` / `20 ms` | `400` 点（`25 ms`） | `5.0 ms` 重叠 / 非流式 | 整句双向；用卷积复刻传统 25 ms 窗 |
| **Whisper 编码器** | 100 Hz Mel · 2 层居中 Conv1D | `50.0 Hz` / `20 ms` | `1,040` 点（`65 ms`） | `20.0 ms` / 非流式 | 30 s 固定补零双向，短语音有无效算力 |
| **SenseVoice LFR (7/6)** | 100 Hz Fbank · 零参拼帧（低帧率拼帧：把 7 帧并 1 帧再跳 6 帧） | `16.67 Hz` / `60 ms` | `1,360` 点（`85 ms`） | `30.0 ms` / 非流式 | 560 维直入双向 SAN-M；S3Tokenizer 骨架 |
| **Qwen3-Omni AuT** | 100 Hz 128-Mel · 3 级 `Conv2D(3×3,s=2)` | `12.5 Hz` / `80 ms` | `2,640` 点（`165 ms`） | `70.0 ms` / 分块流式 | 2,000 万小时预训练；动态窗摆脱 30 s 补零 |
| **Qwen3.5 / 3.8-Omni AuT** | 100 Hz 128-Mel · 4 级 `Conv2D` 档 | **`6.25 Hz` / `160 ms`** | `5,200` 点（`325 ms`） | 分块流式（3.8 增 FOA 空间路） | 超长视听上下文提效 2×；完整主干见第 6 章 |
| **Voxtral Realtime** | 100 Hz 128-Mel · 2 层因果 Stem | `12.5 Hz` / `80 ms`\* | `1,040` 点（`65 ms`） | **`0.0 ms` / 严格因果** | 32L `15 s` 因果滑窗 + 出口 `4×` 帧拼接 MLP |

\*注：Voxtral Realtime（`arXiv:2602.11298` Table 1 & §2）入口 2 层严格因果 Stem `[(3,1,1),(3,2,1)]` 先压至 `50 Hz`（局部波形视野 `65.0 ms`、前瞻 `0.0 ms`），经 32 层 `750` 帧（`15.0 s`）因果滑窗注意力后，再经出口 `4×` 帧拼接 MLP（`1280×4 → 3072`）降至 `12.5 Hz`（`80.0 ms` 步长），卷积与注意力前瞻双双归零；商业线于 `2026-12-21` 发布 Voxtral 3.1 商业服务栈（截至 `2026-12-25` 现役，含实时端到端 `<500 ms` 与内置轮次结束检测 EOT）。

![图10 五类典型音频卷积前端的累积帧步长、纯卷积感受野与帧间重叠因子对比](../figures/fig10_ch02_ssl_stride_rf_compare.png)

*图 10 导读：看什么——左图 (a) 并排对照进入注意力前的卷积累积步长 $\Delta t$（深蓝）与纯卷积感受野 $R$（斜纹绿），右图 (b) 展示帧间重叠因子 $R/\Delta t$；轴是什么——左图纵轴为毫秒，右图纵轴为无量纲倍率（红虚线 $R/\Delta t=1$ 为无重叠下界）；证明哪句结论——同样 `20 ms` 步长，Whisper 因叠加 STFT 窗宽比 HuBERT 宽 `2.6×`，而 Mimi 10 层因果 SEANet 与 AuT 分别凭深层残差和 `8×` 降采把局部视野推至 `178.3 ms` 与 `165.0 ms`，以 `1.25×～4.49×` 局部重叠换取帧间平滑过渡。*

> **微模拟器**：在下方 `Sim-02` 纯浏览器实验室中，建议直接勾选两枚一键“关键反例”复选框验证本节与 §2.1 的工程红线：（1）在左侧梅尔模块勾选「**关键反例：小 FFT (256 点) + 高通道 (128 Mel) 触发低频 FFT 频点不足与空滤波器死带**」，亲眼看到低频空带与白噪声高频倾斜如何瞬间出现；（2）切到右侧卷积模块勾选「**关键反例：将 Voxtral Realtime 因果主干误设为 centered 填充，观察右侧未来帧偷看延迟从 0 ms 跃升为 20 ms**」，直击未来泄漏如何破坏流式契约。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim02_frontend_mel_rf.html?embed=1" data-sim-title="Sim-02 · HTK vs Slaney 梅尔滤波器组与因果扩张卷积感受野实验室">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-02 听觉前端真核实验室——HTK vs. Slaney 梅尔滤波器组与因果扩张卷积感受野
      <span class="sim-embed-sub">按需加载 · 实时切换 HTK/Slaney、N_fft 与多层因果卷积参数，交互验算式 2-1～2-2 死带倾斜与式 2-4～2-5 感受野前瞻</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim02_frontend_mel_rf.html" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-2-3"></a>

## 2.3 自监督语音、通用音频与音乐表征编码器

仅靠梅尔谱与局部步幅卷积，模型只能读出能量起伏，还听不懂音素、说话人与和声。将文本 BERT 的掩码语言建模直接搬到语音上会撞上一道核心障碍：**语音是连续浮点帧，既没有天然词边界也没有有限词典**；若直接对被遮蔽梅尔帧回归 MSE，参数会被大量消耗在记忆底噪与音色细节上。现代听觉自监督学习（SSL）的全部演进，都围绕如何为连续声音构造高质量的掩码预测目标。

![图96 三类自监督掩码预测机制对比：HuBERT/WavLM 离线聚类、BEST-RQ 随机投影量化与 Audio-MAE/BEATs 二维谱块建模](../figures/fig96_concept_ssl_masking_hubert_beats.png)

*图 96 导读：看什么——三列横向对照语音与通用音频 SSL 的三种主流目标构造路线；轴与路径怎么读——每列自下而上区分“特征/目标生成支路”与“掩码上下文预测支路”；证明哪句结论——左列 HuBERT/WavLM 靠离线 $k$-means 伪标签破坍缩，中列 BEST-RQ / NVIDIA NEST 用冻结随机投影彻底省掉多轮离线聚类，右列 Audio-MAE / BEATs / OpenBEATs 转向 `16×16` 二维时频谱块以同时捕获多声部声景与音乐。*

<a name="sec-2-3-1"></a>

### 2.3.1 确定性 $k$-means 伪标签与聚类纯度

把连续声学帧聚成 $K$ 个离散原型的最简工具是 Lloyd $k$-means：给定 $T$ 个特征向量 $\{\mathbf{h}_t\}_{t=1}^T \subset \mathbb{R}^D$，算法反复交替两步——把每帧归给距离最近的质心 $\boldsymbol{\mu}_c$，再把每簇质心挪到队内样本均值，从而单调压低类内平方和惯量 $\mathcal{J}_{\mathrm{km}}$：

$$
\mathcal{J}_{\mathrm{km}}
= \sum_{t=1}^{T} \|\mathbf{h}_t - \boldsymbol{\mu}_{z_t}\|_2^2, \qquad
\boldsymbol{\mu}_c^{(s)} = \frac{1}{|C_c^{(s)}|}\sum_{t \in C_c^{(s)}} \mathbf{h}_t
$$

其中 $z_t \in \{1,\dots,K\}$ 是第 $t$ 帧归入的簇编号，$C_c^{(s)} = \{t : z_t^{(s)} = c\}$ 是第 $s$ 轮簇 $c$ 里的样本集合。

若有真实音素标签 $y_t \in \{1,\dots,C\}$，怎样打分看聚得好不好？最直白的是**聚类纯度**：把每个簇里人数最多的那个真实音素挑出来，全簇多数票人数加总再除以总帧数 $T$（抽屉原理保证哪怕完全随机分组，每簇至少有一个类别占比 $\ge 1/C$，所以下界是 $1/C$）：

$$
\mathrm{Purity}(z, y)
= \frac{1}{T}\sum_{c=1}^{K} \max_{a \in \{1,\dots,C\}} \left|\{t : z_t = c \;\land\; y_t = a\}\right| \in \left[\frac{1}{C},\; 1\right]
\tag{2-6}
$$

> **符号速译与 30 秒玩具验算**：$C$ 为真实音素类别数，$|\{\cdot\}|$ 表示满足条件的帧数；比较不同层纯度时必须固定 $K$（否则令 $K=T$ 时纯噪声也能机械刷出 `1.0`）。在 1D 玩具点 $\{1, 2, 8, 9\}$ 上取初始质心 $\mu_1=1,\ \mu_2=8$：① 第 1 轮归队分为 $\{1,2\}$ 与 $\{8,9\}$，平方误差惯量 $(0^2+1^2)+(0^2+1^2) = \mathbf{2.0}$；② 更新质心为两簇均值 $1.5$ 与 $8.5$，惯量降至 $4 \times 0.5^2 = \mathbf{1.0}$ 收敛。在 `E02-09` 四元音 40 维梅尔谱上，$k$-means++ 仅 3 步就把惯量从 `19,467.87` 单调降至 `7,392.66`（纯度 `0.70`）。

<a name="sec-2-3-2"></a>

### 2.3.2 wav2vec 2.0 对比 InfoNCE、HuBERT 迭代聚类与 WavLM 去噪掩码

先补一句基础词：**音素（Phoneme）**就像汉语拼音里的声母（`b, p, m`）和韵母（`a, o, e`），是拼出人类一切字词的最小发音砖块。三大经典语音 SSL 编码器看起来公式各异，本质上却**都在做同一道“盖住几帧声音、靠上下文完形填空”的练习题**，唯一区别在于“给填空题找谁当标准答案”：

| 三大经典语音 SSL | 共同玩法 | 唯一区别：标准答案怎么来？ | 重点攻克的难题 |
|---|---|---|---|
| **wav2vec 2.0** | 盖住连续多帧做完形填空 | 边训边量化，在 1 个真答案和 $N_{\mathrm{neg}}$ 个干扰项里做单选题 | 无标注纯语音自举起跑 |
| **HuBERT** | 盖住连续多帧做完形填空 | 离线先用 $k$-means 聚出固定伪标签，再当普通多分类题训练 | 消除在线量化坍缩与假负例冲突 |
| **WavLM** | 盖住连续多帧做完形填空 | 先故意混进背景噪声或干扰人声，只要求猜出主说话人的干净标签 | 攻克多人重叠与会议室强噪 |

**锚点一：wav2vec 2.0 掩码对比 InfoNCE（`arXiv:2006.11477`）**。7 层波形卷积吐出 `50 Hz` 潜特征 $\mathbf{z}_t$ 后分走两路：一路把连续帧量化成离散目标 $\mathbf{q}_t$（因为直接离散挑码不可求导，所以借 Gumbel-Softmax `arXiv:1611.01144` 加退火噪声做可微近似）；另一路把连续掩码跨度 $\mathcal{M}$ 替换为 `[M]` 送入双向 Transformer 得到上下文向量 $\mathbf{c}_t$。所谓 InfoNCE 损失，本质上就是一道 **“$1 + N_{\mathrm{neg}}$ 选 1”的单选题交叉熵**——把 1 个真目标和 $N_{\mathrm{neg}}$ 个同句干扰项的余弦相似度除以温度 $\kappa$，送进 Softmax 逼迫模型把真目标选成最高分。当正负例全正交、相当于完全盲猜时，均匀概率 $1/(1+N_{\mathrm{neg}})$ 对应的参考损失恰好是 $\mathcal{L}_{\mathrm{InfoNCE}}^{\mathrm{orth}} = \ln(1+N_{\mathrm{neg}})$：

$$
\mathcal{L}_{\mathrm{InfoNCE}}
= -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}
   \ln \frac{\exp\!\left(\operatorname{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right)}
            {\exp\!\left(\operatorname{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right)
             + \sum_{j=1}^{N_{\mathrm{neg}}}\exp\!\left(\operatorname{sim}(\mathbf{c}_t, \tilde{\mathbf{q}}_{t,j})/\kappa\right)}
\tag{2-7}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $\mathcal{M}$ | 调控 | 被替换成可学习掩码向量 `[M]` 的连续时间帧索引集合 | 索引子集 $\subset \{1,\dots,T\}$，连续多帧防邻帧插值作弊 |
| $\mathbf{c}_t$ | 状态 | 双向 Transformer 在掩码位置 $t$ 输出的上下文预测向量 | 列向量 $\mathbb{R}^{d_c}$ |
| $\mathbf{q}_t, \tilde{\mathbf{q}}_{t,j}$ | 目标 / 负例 | 位置 $t$ 的真实量化目标与同句采样的第 $j$ 个干扰量化向量 | 列向量 $\mathbb{R}^{d_c}$，$j \in \{1,\dots,N_{\mathrm{neg}}\}$ |
| $\operatorname{sim}(\cdot,\cdot)$ | 状态 | 单位归一化余弦相似度 $\mathbf{a}^\top\mathbf{b}/(\Vert \mathbf{a}\Vert _2\Vert \mathbf{b}\Vert _2)$ | 实标量 $\in [-1, 1]$ |
| $\kappa, N_{\mathrm{neg}}$ | 调控 | 缩放余弦打分的温度系数与同句负样本数量 | $\kappa = 0.1 > 0$；原论文取 $N_{\mathrm{neg}} = 100$ |
| $\mathcal{L}_{\mathrm{InfoNCE}}$ | 输出·目标 | 掩码对比损失（单位 `nats`），理论下界为 `0` | 非负实标量，越小表示上下文与真量化目标越一致 |

> **30 秒代入验算（`E02-10`）**：设 $N_{\mathrm{neg}} = 3$、$\kappa = 0.1$。① **完全对齐**：正例余弦 `1.0`、3 个负例均为 `0.0`，缩放打分为 `(10, 0, 0, 0)`，分子分母同除 $e^{10}$ 得 $-\ln\frac{1}{1+3e^{-10}} = \ln(1 + 3e^{-10}) \approx \mathbf{0.000136\ \mathrm{nats}}$；② **全正交盲猜**：正负例余弦全为 `0`，四项指数全为 `1`，损失精确等于 $\ln 4 \approx \mathbf{1.386294\ \mathrm{nats}}$，吻合盲猜参考值 $\ln(1+N_{\mathrm{neg}})$。

> **失效边界**：wav2vec 2.0 同时在线训练量化器与编码器，容易发生码本坍缩（需额外熵多样性损失维持码本均衡）；且从同句随机抽负样本会把同一句话里相同元音的另一帧误判为负例，引发假负例梯度冲突。

**锚点二：HuBERT 离线迭代聚类掩码分类（`arXiv:2106.07447`）**。HuBERT 沿用相同的 7 层波形卷积与 Transformer，却用“先冻结离散伪标签、再纯做多分类”化解了在线坍缩与假负例冲突：第 1 轮在噪声较大的 39 维 MFCC 上粗聚 $K=100$ 类；第 2 轮抽出第 1 轮模型中高层（第 6 或第 9 层）表征重新聚类并扩至 $K=500$ 类，以区分同一音素在不同语境下的细微变体（同位音素）。由于 Transformer 隐状态通常宽达 `768` 维而聚类原型向量为 `256` 维，公式中先乘一层线性投影 $\mathbf{W}_p$ 对齐维度，再严格只在被遮蔽位置 $t \in \mathcal{M}$ 上对全部 $K$ 类做余弦分类：

$$
\mathcal{L}_{\mathrm{HuBERT}}
= -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}
  \ln \frac{\exp\!\left(\operatorname{sim}(\mathbf{W}_p \mathbf{c}_t,\, \mathbf{e}_{z_t}) / T_{\mathrm{hub}}\right)}
           {\sum_{c=1}^{K}\exp\!\left(\operatorname{sim}(\mathbf{W}_p \mathbf{c}_t,\, \mathbf{e}_c) / T_{\mathrm{hub}}\right)}
\tag{2-8}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $\mathbf{W}_p$ | 调控 | 将上下文隐状态投射到聚类嵌入空间的线性投影矩阵 | 权重矩阵 $\mathbb{R}^{d_e \times d_c}$（典型 $d_e = 256$） |
| $\mathbf{e}_c, K$ | 调控 | 第 $c$ 个聚类原型的可学习嵌入向量与总簇数 | $\mathbf{e}_c \in \mathbb{R}^{d_e}$，$K \in \{100, 500\}$ |
| $z_t$ | 输入·目标 | 离线 $k$-means 为第 $t$ 帧生成的冻结伪标签编号 | 离散整数 $z_t \in \{1,\dots,K\}$ |
| $T_{\mathrm{hub}}$ | 调控 | 余弦交叉熵温度系数（控制概率分布锐度） | 正实标量，标准取值 $T_{\mathrm{hub}} = 0.1$ |
| $\mathcal{L}_{\mathrm{HuBERT}}$ | 输出·目标 | 掩码位置平均离散交叉熵损失（全正交退化极限 $\ln K$） | 非负实标量，单位 `nats` |

> **30 秒代入验算**：为什么必须把温度压到 $T_{\mathrm{hub}} = 0.1$？因为单位余弦值域被锁死在 $[-1, 1]$。取 $K = 100$，即便正例完美对齐 $\operatorname{sim}_+ = 1$、其余 99 类全正交 $\operatorname{sim}_- = 0$，若取 $T_{\mathrm{hub}} = 1.0$，真类概率仅 $\frac{e^1}{e^1 + 99} = \mathbf{2.67\%}$（损失 `3.62 nats`），梯度极度迟钝；将温度调至 $T_{\mathrm{hub}} = 0.1$ 把正例打分放大到 `10` 后，概率立即跃升至 $\frac{e^{10}}{e^{10} + 99} = \mathbf{99.55\%}$（损失 `0.0045 nats`）。只在 `[M]` 位置算损失则堵死了编码器靠背诵局部 MFCC 偷懒的捷径，迫使模型同时习得声学理解与隐式音素语言模型。

> **失效边界**：离线多轮 $k$-means 在千万小时语料上 I/O 与算力开销极高；且 HuBERT 仅在干净单人语料上预训练，一旦进入多人重叠或强噪声会议室即大幅掉点。

**锚点三：WavLM 混合说话人去噪掩码（`arXiv:2110.13900`）**。为攻克真实场景中的多人重叠与背景噪声，WavLM 分两步走——先在输入端动态混合主语音与干扰声，以**时长占优原则**强制干扰重叠占比低于 `50%` 从而无歧义锁定主说话人：

$$
x_{\mathrm{mix}}[n]
= x_{\mathrm{prim}}[n] + \gamma_{\mathrm{mix}}\, x_{\mathrm{sec}}[n], \qquad
\rho_{\mathrm{ovl}} = \frac{L_{\mathrm{sec}}}{L_{\mathrm{prim}}} < 0.5
$$

其中缩放系数 $\gamma_{\mathrm{mix}} = \frac{\mathrm{RMS}_{\mathrm{prim}}}{\mathrm{RMS}_{\mathrm{sec}}} 10^{-\mathrm{SNR}_{\mathrm{mix}}/20}$ 由[第 0 章式 (0-3)](00_math-foundations.md#sec-0-1-2)反解而来：因为 $\mathrm{SNR}_{\mathrm{mix}} = 20\log_{10}(\mathrm{RMS}_{\mathrm{prim}} / (\gamma_{\mathrm{mix}}\mathrm{RMS}_{\mathrm{sec}}))$，目标信噪比越高，干扰振幅 $\gamma_{\mathrm{mix}}$ 就必须压得越小，所以指数带负号。接着，编码器在听到混合声波时，**只允许还原主说话人的干净聚类标签 $z_t^{\mathrm{prim}}$**：

$$
\mathcal{L}_{\mathrm{WavLM}}
= -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}
   \ln \frac{\exp\!\left(\operatorname{sim}(\mathbf{W}_p \mathbf{c}_t^{\mathrm{mix}},\, \mathbf{e}_{z_t^{\mathrm{prim}}}) / T_{\mathrm{hub}}\right)}
            {\sum_{c=1}^{K}\exp\!\left(\operatorname{sim}(\mathbf{W}_p \mathbf{c}_t^{\mathrm{mix}},\, \mathbf{e}_c) / T_{\mathrm{hub}}\right)}
\tag{2-9}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $x_{\mathrm{prim}}[n], x_{\mathrm{sec}}[n]$ | 输入 | 主说话人干净波形与随机截取的干扰人声或背景噪声 | 16 kHz 单声道序列，同窗叠加构成 $x_{\mathrm{mix}}$ |
| $\gamma_{\mathrm{mix}}$ | 调控 | 干扰源能量缩放因子，由目标信噪比 $\mathrm{SNR}_{\mathrm{mix}}$ 换算 | 正实标量，$\gamma_{\mathrm{mix}} = \frac{\mathrm{RMS}_{\mathrm{prim}}}{\mathrm{RMS}_{\mathrm{sec}}} 10^{-\mathrm{SNR}_{\mathrm{mix}}/20}$ |
| $\rho_{\mathrm{ovl}}$ | 调控 | 干扰片段长度占主语段长度的重叠比例 | 强制严格 $< 0.5$，保证主说话人时长占优 |
| $\mathbf{c}_t^{\mathrm{mix}}, z_t^{\mathrm{prim}}$ | 状态 / 目标 | 编码混叠波形得到的上下文向量与主说话人干净伪标签 | 预测头在干扰中强制去噪并锁定主说话人音素 |
| $\mathcal{L}_{\mathrm{WavLM}}$ | 输出·目标 | 掩码去噪联合分类损失（单位 `nats`） | 兼顾 ASR、说话人验证与声纹分离，成为 Mimi 首选语义教师 |

> **30 秒代入验算**：设主语音长 `2.0 s`（$\mathrm{RMS}=0.10$），随机叠加一段 `0.7 s` 同响度干扰语音（$\mathrm{RMS}=0.10$），目标信噪比 `6.0 dB`。第一步校验重叠比 $\rho_{\mathrm{ovl}} = 0.7 / 2.0 = \mathbf{0.35 < 0.50}$，主说话人身份唯一确定；第二步算能量缩放 $\gamma_{\mathrm{mix}} = 10^{-6/20} \approx \mathbf{0.5012}$；模型在混叠波形上仅预测主语音的干净簇标签，迫使底层编码器自发学出单通道语音分离能力。

> **失效边界**：当干扰说话人占比超过 `50%` 时，主次说话人失去无歧义定义，强制预测原主标签反而制造错误监督；同时 WavLM 仍是一维人声帧建模，面对交响乐与复杂环境声景存在明显天花板。

<a name="sec-2-3-3"></a>

### 2.3.3 层级演化规律：为什么不能盲目抽取 SSL 最顶层

接入上述预训练语音 SSL 编码器（HuBERT / WavLM）时，直接抽取 Transformer 最顶层往往并非最优解。**SUPERB**（`arXiv:2105.01051`）与 **Pasad 等人**的层级探测（`arXiv:2107.04734`、`2211.03929`）揭示了编码器内部的**双向信息瓶颈**分工：浅层紧贴波形保留音色与基频 $f_0$；中高层经跨帧注意力消歧，压平说话人差异使音素语义纯度攀上峰值；最顶层因紧挨掩码声学重构头，被迫把抽象音素“回头翻译”为局部声学聚类 ID，导致音素纯度明显回落而说话人声学信息重新翘尾。

![图11 12 音素合成编码器的分层音素纯度倒 U 曲线、说话人 U 形曲线与词表大小 K 饱和权衡](../figures/fig11_ch02_kmeans_purity_layers.png)

*图 11 导读：看什么——左图 (a) 追踪 12 层合成编码器各层的音素纯度（深蓝实线）与说话人纯度（砖红虚线），右图 (b) 扫描词表规模 $K \in \{4, \dots, 128\}$ 时的纯度与量化 MSE；轴是什么——左图横轴为网络层号、纵轴为聚类纯度（%），右图横轴为对数词表 $K$、双纵轴分别为纯度与量化 MSE；证明哪句结论——左图直观呈现“音素倒 U 形（第 1 层 `32.4%` → 第 8 层峰值 `89.2%` → 第 12 层回落 `40.6%`）与说话人 U 形（`87.6% → 30.3% → 60.0%`）”的镜像分工，右图说明 $K$ 覆盖全部 12 类音素（$K=16$ 达 `76.4%`）后纯度趋于饱和，继续扩 $K$ 主要用于降低声学量化 MSE（`0.80 → 0.10`）。注：图 11 与 `E02-11`（3 层 4 音素最小探针：`0.2500 → 1.0000 → 0.7969`）均为可控教学仿真，真实预训练模型的最佳抽取层须在验证集上逐层核验。*

当下游需要同时兼顾语音识别、说话人身份与情绪韵律时，不必手工猜单层，可按 SUPERB 范式仅新增 $L$ 个标量参数（例如 24 层仅 24 个浮点数）做可学习 Softmax 层加权融合：

$$
\tilde{\mathbf{h}}_t = \sum_{l=1}^{L} w_l\, \mathbf{h}_t^{(l)}, \qquad
w_l = \frac{\exp(\lambda_l)}{\sum_{j=1}^{L}\exp(\lambda_j)}
\tag{2-10}
$$

> **符号速译**：$\mathbf{h}_t^{(l)} \in \mathbb{R}^{d_a}$ 为编码器第 $l$ 层在时刻 $t$ 的隐状态（输入），$L$ 为编码器总层数；$\lambda_l \in \mathbb{R}$ 为每层可学习的未归一化标量打分，$w_l \in (0,1)$ 为经 Softmax 归一化后的非负层权重（满足 $\sum_{l=1}^L w_l = 1$）；$\tilde{\mathbf{h}}_t$ 为自适应融合输出。

> **30 秒代入验算与失效边界**：设三层编码器（浅/中/顶）学得打分 $\boldsymbol{\lambda} = [0, 2, 0]$，代入式 `(2-10)` 得中层权重 $w_2 = e^2 / (e^2 + 2) \approx \mathbf{0.787}$，浅层与顶层各占 $\mathbf{0.107}$，既聚焦音素峰值层又保留少量音色与声学微调。**失效边界**：若各层特征幅值量纲差异悬殊且未先逐层做 `LayerNorm`（把各层特征拉回均值 `0`、方差 `1` 的同一尺度），范数大十倍的层即便权重 $w_l$ 很小仍会主导融合输出 $\tilde{\mathbf{h}}_t$，导致可学习层权重失效。

<a name="sec-2-3-4"></a>

### 2.3.4 语音与通用音频编码器演进支柱（2026-12-25 版）

跳过庞杂的中间变体，截至 `2026-12-25` 工业界已收敛为五根清晰的技术支柱。第一条路线破解离线聚类过慢的瓶颈：**BEST-RQ**（`arXiv:2202.01855`）用冻结随机投影与码本取代 $k$-means，催生了 **Google USM** 与 **NVIDIA NEST**（`arXiv:2408.13106`），后者将 FastConformer `8×` 下采样、冻结随机量化与广义噪声混叠增强合而为一。第二条路线面向大规模弱监督与全模态原生低帧率，涵盖 **Whisper** 与 **Qwen3/3.5/3.8-Omni AuT**（`12.5 Hz → 6.25 Hz`）。第三条路线转向完全开源的多域通用音频编码器 **OpenBEATs**（`arXiv:2507.14129`），基于约 2 万小时跨环境声、音乐与生物声学语料预训练，补齐了原 BEATs 预训练代码闭源且仅限 AudioSet 的短板。

| 编码器支柱 | 核心机制 / 监督信号 | 输入 → 原生速率 | 工业定位与代表下游 | 核心工程局限 |
|---|---|---|---|---|
| **HuBERT / WavLM** | 离线聚类掩码 CE + 混叠去噪 | `16 kHz PCM → 50 Hz` | 音素/说话人标杆；Mimi、FocalCodec 语义教师 | 非流式、偏向人声、弱于多声部音乐 |
| **BEST-RQ / NVIDIA NEST** | 冻结随机投影量化 + FastConformer `8×` + 噪混 | `16 kHz Mel → 12.5–25 Hz` | 千万小时多语与多任务低成本 SSL 底座（USM/NeMo） | 离线编码为主，仍需下游任务微调 |
| **Whisper / SenseVoice** | 大规模弱监督转写 / 零参 LFR + SAN-M | `16 kHz Mel → 50 / 16.67 Hz` | 强噪多口音 ASR 与 Audio-LLM 经典起点 | Whisper `30 s` 硬补零、非因果 |
| **Qwen3 / 3.5 / 3.8-Omni AuT** | 2,000 万小时语音+通用音频，动态分块窗 | `16 kHz 128-Mel → 12.5 / 6.25 Hz` | 全模态原生低率听觉底座（3.8 增 FOA 空间 AuT） | `6.25 Hz` 档有 `160 ms` 步移；双脑见第 6 章 |
| **OpenBEATs / EAT / MERT·MuQ** | 二维谱块迭代量化 / EMA 潜预测 / CQT+RVQ | `16–24 kHz 谱 → 25–75 Hz` | 通用声景、生物声学与音乐理解及 REPA 教师 | 二维切块带来整段/分窗缓冲延迟 |

<details>
<summary>展开查看：多语种与长尾语音编码器家族索引（归档至生态看板与 HB-01）</summary>

完整多语种与长尾编码器家族——包括跨语种大规模自监督模型 XLS-R、MMS、Omnilingual ASR 7B、w2v-BERT 2.0、Data2Vec 2.0、mHuBERT-147、XEUS，以及发音器官与音节切分方向代表 SPARC 与 Sylber——均已完整归档至[全景生态看板（ecosystem.html）](../site/ecosystem.html)与 [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md)。

</details>

<a name="sec-2-3-5"></a>

### 2.3.5 潜空间表征预测（EAT）与音乐自监督表征（MERT / MuQ）

纯语音编码器把声音当成单声部一维时间串，而雨声叠吉他与交响乐是多声部、二维时频同时发声的。通用音频编码器因此将梅尔谱切成二维时频块（如 `16×16`），并从重建底层像素（Audio-MAE）跃迁至**在抽象潜空间追赶指数滑动平均（EMA）教师**。**为什么老师不能跟着学生一起反向传播更新，而非要用慢速 EMA？** 如果师生同步更新，两者只需串通好一起输出全 `0` 就能立刻拿到 `0` 损失（特征坍缩）；让老师用赋值更新（左箭头 `←` 表示覆盖更新）以高动量 $\eta$ 慢慢跟进，学生就没法走捷径：

$$
\boldsymbol{\theta}_{\mathrm{tea}}
\leftarrow \eta\, \boldsymbol{\theta}_{\mathrm{tea}} + (1 - \eta)\, \boldsymbol{\theta}_{\mathrm{stu}}
$$

其中 $\boldsymbol{\theta}_{\mathrm{stu}}, \boldsymbol{\theta}_{\mathrm{tea}}$ 为学生与免梯度教师参数，$\eta \in (0.99, 0.9999)$ 为动量衰减系数。在此基础上，**EAT**（`arXiv:2401.03497`）采用**逆块掩码**——不同于普通随机撒点遮蔽（四周全是可见邻格、容易偷懒插值），它故意只在整张谱图上留出零散几小块可见窗口（`o`），其余 `80%` 大片整块涂黑（`#`），逼迫学生必须读懂整段声景才能猜出缺失特征：

```text
普通随机撒点（易抄邻居）:   o # o # # o # o   /   # o # o o # o #
EAT 逆块掩码（大块留白）:   # # # # o o # #   /   # # # # # # o #   (仅约 20% 零散块可见)
```

随后 EAT 用逐维平方误差 $\|\cdot\|_2^2$ 同时对齐被遮蔽块的帧级特征与整段音频的句级池化向量（上划线 $\bar{\mathbf{h}}_t^{\mathrm{tea}}$ 表示教师多层平均后的目标特征）：

$$
\mathcal{L}_{\mathrm{EAT}}
= \frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}
   \left\|\hat{\mathbf{h}}_{t}^{\mathrm{stu}} - \bar{\mathbf{h}}_{t}^{\mathrm{tea}}\right\|_2^2
 + \left\|\hat{\mathbf{g}}^{\mathrm{stu}} - \bar{\mathbf{g}}^{\mathrm{tea}}\right\|_2^2
\tag{2-11}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $\boldsymbol{\theta}_{\mathrm{stu}}, \boldsymbol{\theta}_{\mathrm{tea}}$ | 状态 | 学生编码器可训练参数与免梯度 EMA 教师编码器参数 | 同构网络权重张量，$\boldsymbol{\theta}_{\mathrm{tea}}$ 不做反向传播 |
| $\eta$ | 调控 | 教师参数指数滑动平均动量衰减系数 | 实标量 $\eta \in (0.99, 0.9999)$，随训练步数线性退火趋近 `1` |
| $\mathcal{M}$ | 调控 | 二维谱块上被逆块掩码遮蔽的块索引集合 | 掩码比例典型 `80%`，仅可见块送入学生编码器 |
| $\hat{\mathbf{h}}_t^{\mathrm{stu}}, \bar{\mathbf{h}}_t^{\mathrm{tea}}$ | 状态 / 目标 | 学生解码头在第 $t$ 掩码块的预测特征与教师顶 $K_L$ 层平均归一化目标（ViT-Base 12 层典型取 $K_L=12$，亦可取顶 $8$ 层） | 列向量 $\mathbb{R}^{d_a}$（教师看到完整未掩码谱图） |
| $\hat{\mathbf{g}}^{\mathrm{stu}}, \bar{\mathbf{g}}^{\mathrm{tea}}$ | 状态 / 目标 | 学生可见块的句级均值池化投影与教师全局特征均值目标 | 列向量 $\mathbb{R}^{d_a}$，强制编码全局声景语义 |
| $\mathcal{L}_{\mathrm{EAT}}$ | 输出·目标 | 帧级与句级潜空间均方误差之和（无量纲，越小越一致） | 非负实标量，同时兼顾局部事件定位与整段声景分类 |

> **30 秒代入验算**：取典型动量 $\eta = 0.999$，单步更新仅把 `0.1%` 的学生新权重混入教师，经过 `1,000` 步后初始权重残余占比为 $0.999^{1000} \approx \mathbf{0.3677}$——教师像慢速稳压器一样过滤单步梯度抖动。若某掩码块 4 维误差为 `[0.2, -0.1, 0.0, 0.3]`、句级误差为 `[0.1, 0.1, -0.1, 0.1]`，则单样本帧级平方误差为 $0.2^2 + (-0.1)^2 + 0^2 + 0.3^2 = \mathbf{0.14}$、句级为 $0.1^2 + 0.1^2 + (-0.1)^2 + 0.1^2 = \mathbf{0.04}$，合计 $\mathcal{L}_{\mathrm{EAT}} = \mathbf{0.18}$。

> **失效边界**：动量 $\eta$ 设得过小（如 `< 0.9`）会使学生与教师迅速相互迎合、坍缩为全零常数输出；若仅保留帧级项而去掉句级项 $\hat{\mathbf{g}}$，模型在整段音频事件分类与检索任务上的表征判别力会明显下滑。

**音乐自监督表征：为什么语音 SSL 听不懂和声，以及 MERT 与 MuQ 的破局**。音乐与人声有两重本质差异：一是多乐器在频域按**对数等比半音（每八度 12 个半音，频率比 $2^{1/12}$）**严格对齐泛音列（乐器发声时基频整数倍的伴生高频），而梅尔标度在高频大幅拉宽频带会破坏半音几何等距；二是音乐同时包含音色织体、和弦进行与跨小节节拍结构。为此，音乐表征领域形成了两座主力自监督编码器：

- **MERT（`arXiv:2306.00107`）**：采用**声学 + 乐理双教师掩码预测**——一路用预训练神经编解码器的 RVQ 离散码当声学教师，捕获乐器音色与混音织体；另一路用**恒定 Q 变换（CQT）**当乐理教师。STFT 按固定 Hz 切等宽格子，CQT 则按钢琴相邻半音的频率比 $2^{1/12}$ 切等比格子，所以高八度与低八度同一和弦在谱图上的几何形状完全一致，极易蒸馏音高与和声。因此 MERT 也成为[第 8 章](08_music-sfx-av-generation.md)扩散/流匹配音乐生成中表征对齐损失（REPA，把生成模型中间特征对齐到冻结教师的技巧）的首选教师。
- **MuQ 与 MuQ-MuLan（`arXiv:2501.01108`）**：舍弃对外部编解码器教师的依赖，直接对梅尔谱执行可学习的**梅尔残差向量量化（Mel-RVQ）**迭代自监督，并在其上训练中英双语音乐–文本对比模型 **MuQ-MuLan**，将自然语言曲风/情绪描述与整曲声学嵌入对齐。工程部署时须核对许可边界：部分开源音乐生成模型虽采用 Apache-2.0 代码，但其默认风格条件若绑定了非商权重的 MuQ-MuLan-large，商用前须剥离或替换（详见第 15 章与 `ecosystem.html`）；跨音频、MIDI 与乐谱的统一检索底座则可衔接 **CLaMP 2 / CLaMP 3**（`arXiv:2410.13267`、`2502.10362`，第 8 章）。

<details>
<summary>扩展阅读：通用音频编码器演化脉络（PANNs / AST / Audio-MAE / BEATs / Dasheng / JEPA）</summary>

- **从卷积基线到二维谱块（PANNs → AST → Audio-MAE）**：卷积基线 **PANNs**（`arXiv:1912.10211`）与纯 ViT 的 **AST**（`arXiv:2104.01778`）开启了二维梅尔谱分类时代。**Audio-MAE**（`arXiv:2207.06405`）把 `10 s`、128 通道梅尔谱（`1000 × 128`）切成 `16 × 16` 时频块（时间 $\lfloor 1000/16 \rfloor = 62$ 列 × 频率 $128/16 = 8$ 行 = `496` 块），随机遮蔽 `80%`、仅把约 `100` 个可见块送入编码器做像素重建（支撑第 3 章 SemantiCodec）；**Dasheng 1.2B**（`arXiv:2406.06992`）进一步将其扩至十亿参数级通用声景底座。
- **离散标签与联合嵌入预测（BEATs → OpenBEATs / Audio-JEPA / WavJEPA）**：**BEATs**（`arXiv:2212.09058`）用两阶段迭代自蒸馏量化器把谱块转为离散声学标签，避免算力浪费在高频白噪像素重建上（SALMONN 即采用 Whisper + BEATs 双塔互补），**OpenBEATs**（`arXiv:2507.14129`）将其预训练代码与多域语料全面开源。与 EAT 沿同一潜空间预测哲学，**Audio-JEPA**（`arXiv:2507.02915`）在谱块潜空间、**WavJEPA**（`arXiv:2509.23238`）直接在原始波形潜空间执行联合嵌入预测；音频–文本双塔对比模型 **CLAP**（`arXiv:2206.04769`、`2211.06687`）则承担零样本音效检索与第 15 章评测指标角色。

</details>

---

<a name="sec-2-4"></a>

## 2.4 五类跨模态投影适配器与帧率压缩

编码器吐出 `50 Hz`（Whisper、WavLM）或 `12.5 Hz`（AuT）连续特征 $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$ 后，为什么还必须经过跨模态适配器 $g_{\mathrm{conn}}(\cdot)$ 才能并入大语言模型？算一笔 **10 分钟录音（`600 s`、配 `128` 文本 token）**的显存账便一清二楚（主干取 32 层、$H_{\mathrm{kv}}=8$、$d_h=128$、BF16，单 token 占 `128 KiB`，与 `E02-16` 同口径）：直接送入 `50 Hz` 特征需 `30,000` 个音频 token，单层自注意力配对达 `9.08 × 10⁸`、KV 缓存吃掉 **`3,766.0 MiB`**；经 `4×` 压缩到 `12.5 Hz` 后降为 `7,500` token，自注意力配对直降 **`15.6×`**、KV 缓存缩至 **`953.5 MiB`**——即便如此，仍比同段口语转写（约 `1,500` 个文本 token）长 `5` 倍。

![图97 同一段 10 秒 50 Hz 语音经过五类跨模态适配器的张量形状与输出 token 数对比](../figures/fig97_concept_five_adapters.png)

*图 97 导读：看什么——五条竖向分支对比同一段 `10 s`、25 字语音（`(B, 500, d_a) @ 50 Hz`）经过五类适配器的最终输出形状；怎么分组读——左两列①②为固定时钟 `4×` 压缩（精确 `125 token` @ `12.5 Hz`），中两列③④追求逼近文本字数（`~30` 与 `~25 token`），最右列⑤把音频留在自注意力外部（新增前缀为 `0`）；证明哪句结论——不存在通吃的适配器，选型本质是在“帧级时间精度、长音频显存预算与深层跨模态推理深度”三者之间做显式权衡。*

<a name="sec-2-4-1"></a>

### 2.4.1 固定时钟两剑客：帧堆叠 MLP 与严格因果步幅 Conv1D

把 `(B, 500, d_a)` 沿时间轴缩短 $r$ 倍有两种最直接的做法。第一种是**帧堆叠 MLP**（SLAM-ASR `arXiv:2402.08846` 取 $r=5$、Voxtral Realtime 出口取 $r=4$、Ultravox 取 $r=8$ 压至 `6.25 Hz`）：把连续 $r$ 帧硬拼成一个 $r d_a$ 维大向量，再过两层非线性全连接映射到 $d_{\mathrm{llm}}$。举个极小玩具数例一看就明：把 `4` 帧 `2` 维特征 $(1, 2),\,(3, 4),\,(5, 6),\,(7, 8)$ 按 $r=2$ 相邻两帧拼成一组，直接变成 `2` 帧 `4` 维特征 $(1, 2, 3, 4),\,(5, 6, 7, 8)$——时间步直接减半、通道维翻倍，且一个数字都不丢：

$$
\mathbf{Z}_a^{\mathrm{mlp}}
= \sigma\!\left(\operatorname{Reshape}\!\left(\mathbf{H}_a,\, [B, \lceil T'/r \rceil, r d_a]\right)\mathbf{W}_1 + \mathbf{b}_1\right)\mathbf{W}_2 + \mathbf{b}_2
$$

其中 $\mathbf{H}_a \in \mathbb{R}^{B\times T'\times d_a}$ 为输入音频特征，$\mathbf{W}_1 \in \mathbb{R}^{(r d_a)\times d_{\mathrm{mid}}}, \mathbf{W}_2 \in \mathbb{R}^{d_{\mathrm{mid}}\times d_{\mathrm{llm}}}$ 为两层投影权重，$\sigma(\cdot)$ 为 GELU 或 ReLU 激活函数。

第二种是**步幅一维卷积（Conv1D）**：它本质上就是一把宽度为 $k$ 的滑动加权窗，盖住 $k$ 帧输入做加权求和算出 1 个输出步，然后向右大跨 $r$ 格（取 $k > r$ 如 $k=5, r=4$ 让相邻窗略有重叠，避免硬切撕裂辅音；设 $p_L = k-1, p_R = 0$ 则守住严格因果）。至于输出步数 $T_a = \lfloor(T'+p_L+p_R-k)/r\rfloor + 1$ 的来历很直观：补零总长减去核宽 $k$ 等于还能往右滑的余量，除以步长 $r$ 向下取整是能跳的次数，加上起点本身就是 `+1`：

$$
\mathbf{Z}_a^{\mathrm{conv}}[b, t, o]
= b_o + \sum_{c=1}^{d_a}\sum_{u=0}^{k-1} W_{\mathrm{conv}}[o, c, u]\, \mathbf{H}_a^{\mathrm{pad}}[b,\, r t + u,\, c], \qquad
T_a = \left\lfloor \frac{T' + p_L + p_R - k}{r} \right\rfloor + 1
\tag{2-12}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $\mathbf{H}_a, \mathbf{H}_a^{\mathrm{pad}}$ | 输入 | 音频编码器输出特征及沿时间轴按 $(p_L, p_R)$ 补零后的张量 | $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$，$\mathbf{H}_a^{\mathrm{pad}} \in \mathbb{R}^{B \times (T' + p_L + p_R) \times d_a}$；10 s `50 Hz` 取 $T'=500$ |
| $B, b, t, o, c, u$ | 状态 | 批次大小与卷积索引：样本、输出步、输出/输入通道、核内偏移 | $b \in \{0,\dots,B-1\}$，$t \in \{0,\dots,T_a-1\}$，$o \in \{1,\dots,d_{\mathrm{llm}}\}$，$c \in \{1,\dots,d_a\}$，$u \in \{0,\dots,k-1\}$ |
| $r, k, p_L, p_R$ | 调控 | 下采样倍率（步长）、卷积核宽与左右补零帧数 | 正整数（$p_L, p_R \ge 0$）；严格因果取 $p_L = k - 1, p_R = 0$ |
| $\mathbf{W}_{\mathrm{conv}}, b_o$ | 调控 | 多通道一维卷积核权重与第 $o$ 输出通道标量偏置 | $\mathbf{W}_{\mathrm{conv}}\in\mathbb{R}^{d_{\mathrm{llm}}\times d_a \times k}$，$b_o \in \mathbb{R}$ |
| $\mathbf{Z}_a, T_a$ | 输出·目标 | 映射至大语言模型嵌入空间的音频序列与输出步数 | $\mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$，$r=4$ 将 `50 Hz` 压至 `12.5 Hz` |

> **30 秒代入验算（`E02-12`）**：
>
> - **① 参数量对照**（锚点 Whisper-large-v3 对接 8B 主干：$d_a=1{,}280, d_{\mathrm{mid}}=d_{\mathrm{llm}}=4{,}096$）：

| 适配器结构 | 参数量计算式 | 总参数量 |
|---|---|---:|
| 帧堆叠 MLP（$r=4$） | $(4\times 1{,}280)\times 4{,}096 + 4{,}096^2 + 2\times 4{,}096$ | **`37.8M`**（$r=8$ 为 `58.7M`） |
| 步幅 Conv1D（$k=5$） | $5\times 1{,}280\times 4{,}096 + 4{,}096$ | **`26.2M`** |

> - **② 严格因果与尾帧补零**：在 $10\ \mathrm{s}$（$T'=500$）上取 $k=5, r=4, p_L=4, p_R=0$，代入式 `(2-12)` 得 $T_a = \lfloor(500+4-5)/4\rfloor + 1 = \mathbf{125}$ token。对 $T'=100$ 得 `25` 步，在 $t\ge 41$ 注入 `+10.0` 扰动后前 `11` 步变化严格为 **`0.0`**。因第 24 步（最后 1 步）右端只盖到输入索引 `96` 而非末尾 `99`，流结束开启 `flush_tail=True` 右补 $(1 - T') \bmod r = 1$ 个零即可令新增第 25 步的右端对齐至索引 `100`（窗口覆及原输入 `96～99` 全部尾帧，其中 `1 - T'` 源自末帧索引 $T'-1$ 的取模补齐），输出变为 `26` 步。此外，音频特征未必只能注入第 0 层嵌入——[中间层语音对齐研究](https://arxiv.org/html/2612.14970v1)用岭回归将语音特征对齐到冻结语言模型的不同中间层，实际最优注入层须在目标主干上实测。

> **失效边界**：帧堆叠硬切块会拆散横跨分组边界的短促辅音；因果步幅卷积在流式分块推理时必须跨块持久化保存前 $k-1$ 帧环形缓存与全局步幅相位，逐块独立调用会重置相位并在块接缝处引入失真。

<a name="sec-2-4-2"></a>

### 2.4.2 窗口级 Q-Former 交叉注意力重采样

面向长录音摘要，固定 `12.5 Hz` 时钟依然偏长。这里我们首次从前面的“自注意力”跨到**交叉注意力**：把 **Q-Former** 想成一位拿着固定问题清单的“提问秘书”——桌面上摊着一段 17 页（`17` 帧）的原始会议音频记录，秘书不逐字抄录，而是拿 $N_q$ 个可学习的固定提问向量 $\mathbf{Q}$ 去检索这 17 页的键 $\mathbf{K}$ 与值 $\mathbf{V}$，把整段声音浓缩成 $N_q$ 条精炼纪要（借鉴 BLIP-2 `arXiv:2301.12597` 与 Flamingo `arXiv:2204.14198`）。为防全局查询在超长音频上被稀释，**SALMONN**（`arXiv:2310.13289` §4.1）把单条音频切分为 $M_w = \lceil T'/W \rceil$ 个局部窗口（每窗 $W=17$ 帧，在 `50 Hz` 下为 `0.34 s`，论文记约 `0.33 s`），每窗独立执行交叉注意力再顺序拼回（批处理时沿批维 $B$ 并行）：

$$
\begin{aligned}
\mathbf{Z}_a^{(w)}
&= \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\left(\mathbf{H}_a^{(w)}\mathbf{W}_K\right)^\top}{\sqrt{d_q}}\right)
   \left(\mathbf{H}_a^{(w)}\mathbf{W}_V\right)\mathbf{W}_O \in \mathbb{R}^{N_q \times d_{\mathrm{llm}}}, \\
\mathbf{Z}_a
&= \operatorname{Concat}_{w=1}^{M_w}\!\left(\mathbf{Z}_a^{(w)}\right) \in \mathbb{R}^{(M_w N_q) \times d_{\mathrm{llm}}}
\end{aligned}
\tag{2-13}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $W, M_w$ | 调控 / 状态 | 单局部窗口包含的音频帧数与切分后的总窗口数 | $M_w = \lceil T'/W \rceil$，末窗不足时补零并在 Softmax 前屏蔽 |
| $\mathbf{H}_a^{(w)}$ | 输入 | 单样本第 $w$ 个时间窗口内的音频编码特征切片 | 矩阵 $\mathbb{R}^{W \times d_a}$（批处理时沿批维 $B$ 逐样本并行） |
| $\mathbf{Q}, N_q, d_q$ | 调控 | 窗内共享的可学习查询矩阵、每窗查询数与查询维度 | $\mathbf{Q} \in \mathbb{R}^{N_q \times d_q}$（SALMONN 典型 $N_q = 1, d_q = 768$） |
| $\mathbf{W}_K, \mathbf{W}_V, \mathbf{W}_O$ | 调控 | 键、值与输出线性投影矩阵 | $\mathbf{W}_K,\mathbf{W}_V\in\mathbb{R}^{d_a\times d_q}$，$\mathbf{W}_O\in\mathbb{R}^{d_q\times d_{\mathrm{llm}}}$ |
| $\mathbf{Z}_a, \mathbf{Z}_a^{(w)}$ | 输出·目标 | 单样本各窗摘要按时间拼接后的低速率音频序列 | 单样本 $\mathbb{R}^{(M_w N_q) \times d_{\mathrm{llm}}}$（沿批维 $B$ 堆叠后为 $\mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$，$T_a = M_w N_q$） |

> **30 秒代入验算（`E02-13`）**：在 $10\ \mathrm{s}$、`50 Hz`（`500` 帧）锚点上取 $W = 17, N_q = 1$，得 $M_w = \lceil 500/17 \rceil = \mathbf{30}$ token（等效 `3.0 Hz`）；在 `E02-13` 中 `102` 帧压成 $102/17 = \mathbf{6}$ token（压缩 `17.0×`），第 0 窗 17 帧 Softmax 权重之和精确等于 **`1.0`**；在统一锚点（$d_a=1280, d_q=768, d_{\mathrm{llm}}=4096$）下三组投影合计仅约 **`5.1M`** 参数。

> **失效边界**：单窗跨度超过 `0.3 s` 且仅设 $N_q=1$ 时，窗内多个快速音节的时间戳会不可逆混叠，无法支持词级对齐或毫秒级打断；且遇长静音仍按固定时钟机械产出空窗口 token。

<a name="sec-2-4-3"></a>

### 2.4.3 CIF / C-Former 内容自适应软积分水位

想让模型“遇到静音不花 token、遇到密语速自动加密”，**连续积分发放 CIF**（`arXiv:1905.11235`）与 **X-LLM C-Former**（`arXiv:2305.04160`）给出了直观的水杯蓄水机制：记 0 起始帧索引 $t \in \{0, \dots, T'-1\}$，为每帧编码列向量 $\mathbf{h}_t \in \mathbb{R}^{d_a}$ 预测信息权重 $\alpha_t = \sigma(\mathbf{w}_\alpha^\top \mathbf{h}_t + b_\alpha) \in (0,1)$（静音接近 `0`、发声偏大），逐帧向累积水位 $a$ 注水。整个流程只需三步——① **未满蓄水**：把本帧权重和特征累进杯里；② **满杯劈分发放**：越过满杯阈值 $\beta_{\mathrm{cif}}$（典型 `1.0`）时，把本帧劈成“刚好填满这杯的 $\alpha_{t,1}$”与“溢出结转下杯的 $\alpha_{t,2}$”，因为整杯总权重恰为 $\beta_{\mathrm{cif}}$，前面除以 $\beta_{\mathrm{cif}}$ 正是在做加权平均；③ **总量守恒**：发出的整杯数加句末残余水位恒等于全部权重之和：

$$
\begin{aligned}
\text{if } a + \alpha_t < \beta_{\mathrm{cif}}: \quad
  & a \leftarrow a + \alpha_t, \qquad \mathbf{c} \leftarrow \mathbf{c} + \alpha_t \mathbf{h}_t, \\
\text{if } a + \alpha_t \ge \beta_{\mathrm{cif}}: \quad
  & \alpha_{t,1} = \beta_{\mathrm{cif}} - a, \qquad \alpha_{t,2} = \alpha_t - \alpha_{t,1}, \\
  & \mathbf{z}_j = \frac{1}{\beta_{\mathrm{cif}}}\mathbf{W}_p\left(\mathbf{c} + \alpha_{t,1}\mathbf{h}_t\right), \quad
    a \leftarrow \alpha_{t,2}, \quad \mathbf{c} \leftarrow \alpha_{t,2}\mathbf{h}_t
\end{aligned}
\tag{2-14}
$$

其中 $\mathbf{h}_t$ 为第 $t$ 帧特征、$a, \mathbf{c}$ 为累积水位与特征累加器；整句扫描结束满足严格的权重守恒与发放计数公式：

$$
\tilde{L}\,\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=0}^{T'-1} \alpha_t, \qquad
\tilde{L} = \left\lfloor \frac{1}{\beta_{\mathrm{cif}}}\sum_{t=0}^{T'-1} \alpha_t \right\rfloor
$$

其中 $\tilde{L}$ 为整句发放 token 总数，$a_{\mathrm{rem}} \in [0, \beta_{\mathrm{cif}})$ 为句末残余水位，其余符号角色见下表：

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $\mathbf{h}_t, T'$ | 输入 | 第 $t$ 帧音频编码特征向量与输入总帧数（0 起始索引 $t \in \{0,\dots,T'-1\}$） | 列向量 $\mathbf{h}_t \in \mathbb{R}^{d_a}$，$T' \in \mathbb{Z}_{+}$ |
| $\mathbf{w}_\alpha, b_\alpha, \sigma(\cdot)$ | 调控 | 帧权重预测头线性参数与 Logistic Sigmoid 门控函数（区别于式 `2-12` 激活函数） | $\mathbf{w}_\alpha \in \mathbb{R}^{d_a}$，$b_\alpha \in \mathbb{R}$，$\sigma(x)=(1+e^{-x})^{-1}\in(0,1)$ |
| $\alpha_t$ | 状态 | 第 $t$ 帧的预测信息权重（静音趋零、音节偏大） | 实标量 $\in (0, 1)$，由 $\alpha_t = \sigma(\mathbf{w}_\alpha^\top \mathbf{h}_t + b_\alpha)$ 计算 |
| $\beta_{\mathrm{cif}}$ | 调控 | 触发一次特征发放的满杯水位阈值 | 正实标量，标准取值 $\beta_{\mathrm{cif}} = 1.0$ |
| $a, \mathbf{c}$ | 状态 | 当前标量累积水位与列向量特征加权累加器 | $a \in [0, \beta_{\mathrm{cif}})$，$\mathbf{c} \in \mathbb{R}^{d_a}$（初值皆零）；越界时劈分 $\alpha_{t,1} + \alpha_{t,2} = \alpha_t$ |
| $\mathbf{W}_p, \mathbf{z}_j, j$ | 调控 / 输出 | 左乘输出投影矩阵、第 $j$ 个发放向量与发放序号 | $\mathbf{W}_p \in \mathbb{R}^{d_{\mathrm{llm}}\times d_a}$（锚点约 `5.2M` 参），$\mathbf{z}_j \in \mathbb{R}^{d_{\mathrm{llm}}}$，$j \in \{1,\dots,\tilde{L}\}$ |
| $\tilde{L}, a_{\mathrm{rem}}$ | 输出·目标 | 整句总发放 token 数与句末残余水位 | 满足 $\tilde{L}\beta_{\mathrm{cif}} + a_{\mathrm{rem}} \equiv \sum_{t=0}^{T'-1} \alpha_t$（误差严格为 `0`） |

> **30 秒代入验算（6 帧逐帧水位跟踪表）**：设 6 帧权重为 `[0.10, 0.45, 0.65, 0.10, 0.55, 0.50]`、阈值 $\beta_{\mathrm{cif}} = 1.0$，逐帧状态如下（与图 2-SVG 下栏逐格对应）：

| 帧号 $t$ | 帧权重 $\alpha_t$ | 入前水位 $a$ | 累加 $a+\alpha_t$ | 动作与劈分（$\alpha_{t,1} / \alpha_{t,2}$） | 结转水位 $a$ |
|---:|---:|---:|---:|---|---:|
| `0` | `0.10` | `0.00` | `0.10` | 未满，蓄水 | `0.10` |
| `1` | `0.45` | `0.10` | `0.55` | 未满，蓄水 | `0.55` |
| **`2`** | `0.65` | `0.55` | **`1.20`** | **发放 $\mathbf{z}_1$**（劈分 `0.45 / 0.20`） | `0.20` |
| `3` | `0.10` | `0.20` | `0.30` | 未满（跨过短停顿） | `0.30` |
| `4` | `0.55` | `0.30` | `0.85` | 未满，蓄水 | `0.85` |
| **`5`** | `0.50` | `0.85` | **`1.35`** | **发放 $\mathbf{z}_2$**（劈分 `0.15 / 0.35`） | **`0.35`** |

核验守恒：总权重 `2.35 = 2 × 1.0 + 0.35`，误差严格为 `0.0`。训练期附加数量损失 $\mathcal{L}_{\mathrm{qua}} = |\sum_{t=0}^{T'-1} \alpha_t - L_{\mathrm{target}}|$ 把发放数拉齐真实转写长度，使 10 s、25 字语音自适应压至 **`~25 token`**。

<details data-pdf-mode="open-compact">
<summary>推导证明：当发放阈值小于 1 且单帧触发多次发放时的循环权重守恒性</summary>

若设阈值 $\beta_{\mathrm{cif}} < 1.0$，可能出现 $a + \alpha_t \ge 2\beta_{\mathrm{cif}}$ 的单帧多发现象。`ssl_kmeans_projector.py` 用 `while` 循环逐次扣除 $\beta_{\mathrm{cif}}$：设第 $t$ 帧执行了 $m_t \ge 0$ 次发放，每次恰好从总权重池移除 $\beta_{\mathrm{cif}}$ 并保留剩余 $\alpha_t - (\beta_{\mathrm{cif}} - a) - (m_t - 1)\beta_{\mathrm{cif}}$ 作为新水位 $a'$。

对全序列 $t = 0, \dots, T'-1$ 累加，中间水位逐项相消，必得精确不变量 $\bigl(\sum_{t=0}^{T'-1} m_t\bigr)\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=0}^{T'-1} \alpha_t$，且 $0 \le a_{\mathrm{rem}} < \beta_{\mathrm{cif}}$ 唯一确定 $\tilde{L} = \lfloor (\sum_{t=0}^{T'-1} \alpha_t)/\beta_{\mathrm{cif}} \rfloor$。

</details>

![图 2-SVG CIF 软积分水位与多级帧率压缩链](../figures/svg/svg_ch02_cif_waterlevel.svg)

*图 2-SVG 导读：看什么——上栏 (a) 追踪 `10 s` 语音（`160,000` 点）经 STFT 压至 `100 Hz` Log-Mel（`1,000` 帧）、经 `2×` 卷积至 `50 Hz` 编码器（Whisper 代表，`500` 帧），再分叉并列进入 `4×` 固定步幅适配器（`12.5 Hz`、`125` 帧）与 CIF 软积分（跳静音压至 `~25 token`），二者平行而非串联；下栏 (b) 以 6 帧手算还原蓄水与劈分；怎么读——下栏横轴为 0 起始帧 $t=0\sim 5$、纵轴为水位 $a+\alpha_t$，红虚线为 $\beta_{\mathrm{cif}}=1.00$，青=结转、紫/灰=增量、绿=满杯发放、橙虚=溢出 $\alpha_{t,2}$；证明什么——直观坐实式 `(2-14)` 在 `t=2`（`1.20` 发 $\mathbf{z}_1$、结转 `0.20`）与 `t=5`（`1.35` 发 $\mathbf{z}_2$、残余 `0.35`）跳静音且满足 `2 × 1.00 + 0.35 = 2.35` 守恒。*

> **失效边界**：推理阶段没有真实转写字数监督，在强背景噪声或超长静音中，即便静音帧 $\alpha_t$ 仅有 `0.01` 的微小正偏置，持续 `100` 帧（`2 s`）也会蓄满阈值触发“幽灵 token”幻觉发放。

<a name="sec-2-4-4"></a>

### 2.4.4 门控交叉注意力与 10 分钟音频 KV 显存总账

前四类适配器都把音频拼进文本自注意力前缀；面对几十分钟长音频，**Audio Flamingo 1 / 2**（`arXiv:2402.01831`、`2503.03983`）借用 Flamingo 思路采用**门控交叉注意力（`XATTN-Dense`）**——把音频特征 $\mathbf{Z}_a$ 放在自注意力之外，仅在交错层通过标量门控 $\tanh(\gamma_l)$ 注入文本隐藏状态 $\mathbf{X}_{\mathrm{txt}}^{(l)}$。之所以在 $\gamma_l$ 外面包一层 $\tanh$ 而不是直接乘 $\gamma_l$，既保证 $\gamma_l=0$ 时 $\tanh(0)=0$ 冷启动恒等，又把音频注入幅度温柔限死在 $(-1, 1)$ 之间，避免冲垮冻结的语言模型主干：

$$
\mathbf{Y}_{\mathrm{txt}}^{(l)}
= \mathbf{X}_{\mathrm{txt}}^{(l)}
+ \tanh(\gamma_l)\,
  \operatorname{Softmax}\!\left(\frac{\left(\mathbf{X}_{\mathrm{txt}}^{(l)}\mathbf{W}_Q\right)\left(\mathbf{Z}_a\mathbf{W}_K\right)^\top}{\sqrt{d_k}}\right)
  \left(\mathbf{Z}_a\mathbf{W}_V\right)\mathbf{W}_O
\tag{2-15}
$$

> **符号速译**：$\mathbf{X}_{\mathrm{txt}}^{(l)}, \mathbf{Y}_{\mathrm{txt}}^{(l)} \in \mathbb{R}^{B \times L_{\mathrm{txt}} \times d_{\mathrm{llm}}}$ 为第 $l$ 层注入前后的文本隐状态，$\mathbf{Z}_a \in \mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$ 为外置音频上下文（沿批维 $B$ 并行计算）；投影矩阵 $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V \in \mathbb{R}^{d_{\mathrm{llm}} \times d_k}$、$\mathbf{W}_O \in \mathbb{R}^{d_k \times d_{\mathrm{llm}}}$（锚点 $d_k = d_{\mathrm{llm}} = 4{,}096$ 时四矩阵合计约 **`67.1M`** 参）；$\gamma_l \in \mathbb{R}$ 为可学习标量门控。第 0 步初始化 $\gamma_l = 0$ 时 $\tanh(0)=0$ 精确退化为恒等映射（`E02-15` 偏差 `0.0`；开启 $\gamma=0.8$ 时 $\tanh(0.8)\approx 0.6640$、隐状态变化 `0.43639`、注意力矩阵 `8 × 25`）。

> **失效边界**：若在冻结语言模型冷启动时误将门控 $\gamma_l$ 初始化为非零大值，未经对齐的随机交叉注意力输出会立刻污染文本隐状态并引发梯度发散；此外，外置交叉注意力只在部分层单向读取音频，多轮交替音文深层推理能力弱于前缀联合自注意力。

为什么外置交叉注意力能在 10 分钟音频上省出惊人的 **`929.7×`** 算力？把前缀拼接的完全平方展开一眼就破案——外置模式直接把最致命的音频自平方项 **$T_a^2$**（30,000 帧时高达 $9\times 10^8$）彻底砍掉了，只留下文本自身与文本查音频两项：

$$
C_{\mathrm{prefix}} = (L_{\mathrm{txt}} + T_a)^2 = L_{\mathrm{txt}}^2 + 2 L_{\mathrm{txt}} T_a + T_a^2, \qquad
C_{\mathrm{xattn}} = L_{\mathrm{txt}}^2 + L_{\mathrm{txt}}\, T_a
$$

其中 $L_{\mathrm{txt}}$ 为文本步数、$T_a = T'/r$ 为压缩 $r$ 倍后的音频步数。对前缀拼接模式，相对原始 `50 Hz` 长度 $T'$ 的 KV 显存与二次算力压缩倍率满足统一缩放律：

$$
\frac{\mathrm{KV}_{\mathrm{raw}}}{\mathrm{KV}_{r}}
= \frac{T' + L_{\mathrm{txt}}}{T'/r + L_{\mathrm{txt}}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r, \qquad
\frac{C_{\mathrm{raw}}}{C_{r}}
= \frac{(T' + L_{\mathrm{txt}})^2}{(T'/r + L_{\mathrm{txt}})^2} \xrightarrow{T' \gg L_{\mathrm{txt}}} r^2
\tag{2-16}
$$

> **符号速译**：$C_{\mathrm{raw}} = (T' + L_{\mathrm{txt}})^2$ 与 $C_r = (T'/r + L_{\mathrm{txt}})^2$ 为原始与压缩 $r$ 倍前缀的单层自注意力配对数，$\mathrm{KV}_{\mathrm{raw}} / \mathrm{KV}_r$ 为对应主干自注意力 KV 缓存比值。前缀模式下压缩 $r$ 倍换来线性 $r\times$ 显存节省与平方 $r^2\times$ 算力节省；外置模式下主干自注意力 KV 锁死在 $L_{\mathrm{txt}}$，但工程预算仍须计入静态外置音频 KV——例如 32 层主干中插入 8 层交叉注意力时，`7,500` 音频帧仍额外常驻 $\frac{8}{32} \times 937.5 = \mathbf{234.4\ \mathrm{MiB}}$。

下表汇总 `E02-16` 的 **10 分钟录音（`600 s`、50 Hz 前端、$L_{\mathrm{txt}}=128$、单 token KV `128 KiB`）**全口径账本：

| 适配器方案（10 分钟音频） | 音频 token / 速率 | 注意力配对数 | 相对 50 Hz 算力缩减 | 主干自注意力 KV（MiB） |
|---|---|---|---|---|
| 无压缩原始 `50 Hz` 前缀 | `30,000`（`50.0 Hz`） | `9.08 × 10⁸` | `1.0×` | `3,766.0` |
| **1. Frame-Stack MLP (`r=4`)** | `7,500`（`12.5 Hz`） | `5.82 × 10⁷` | `15.6×` | `953.5` |
| **1b. Frame-Stack MLP (`r=8`)** | `3,750`（`6.25 Hz`） | `1.50 × 10⁷` | `60.4×` | `484.8` |
| **2. Strided Conv1D (`s=4`)** | `7,500`（`12.5 Hz`） | `5.82 × 10⁷` | `15.6×` | `953.5` |
| **3. Window Q-Former (`W=17`)** | `1,765`（`2.94 Hz`） | `3.58 × 10⁶` | `253.3×` | `236.6` |
| **4. CIF / C-Former（自适应）** | `2,100`（`~3.5 Hz`） | `4.96 × 10⁶` | `182.9×` | `278.5` |
| **5. Gated XATTN（12.5 Hz 外置）** | `7,500`（0 前缀） | **`9.76 × 10⁵`** | **`929.7×`** | **`16.0`**（另加外置静态 KV） |

![图12 每分钟音频下七种前缀投影方案的 token 压缩量与相对 50 Hz 原始序列的二次自注意力算力节省倍率](../figures/fig12_ch02_projector_compression.png)

*图 12 导读：看什么——左图 (a) 列出每分钟（`60 s`）各前缀方案产出的音频 token 数，右图 (b) 以对数横轴给出相对 `50 Hz` 的平方算力节省倍率；轴是什么——左图越靠左越紧凑，右图越靠右越省算力；证明哪句结论——压缩 `4×`（`12.5 Hz`）省 `16.0×`、压缩 `8×`（`6.25 Hz`）省 `64.0×`、窗口 Q-Former（`3.0 Hz`）直达 `277.8×`（与上表含 $L_{\mathrm{txt}}=128$ 的 `253.3×` 属同源口径差）；值得留意的是，NVIDIA 在 **Audio Flamingo 3**（`arXiv:2507.08128`）中反而放弃外置交叉注意力、回归朴素 MLP 前缀，因为外置音频无法在 LLM 全部深层里与文本做多跳推理与多模态穿插（见[第 7 章](07_audio-understanding-reasoning.md)）。*

![图13 主流语音与通用音频编码器的原生主干帧率与投影进入大语言模型的最终接口速率对照](../figures/fig13_ch02_audio_encoder_rates.png)

*图 13 导读：看什么——灰条标示编码器原生帧率，蓝条标示经适配器压后送入大语言模型的接口速率；轴是什么——横轴为帧率（$\mathrm{Hz}$），浅绿竖带标出 `12.5 Hz`（`80 ms`）流式全模态收敛甜点；证明哪句结论——无论原生 `50 Hz` 后接 `4×` 适配器（Whisper、Voxtral Realtime）还是原生 `8×` 卷积（Qwen3-Omni AuT、FastConformer），主流实时接口都收敛在 `12.5 Hz`，而 Ultravox 与 Qwen3.5-Omni 进一步下探 `6.25 Hz` 以压缩超长上下文成本（代价是 `160 ms` 单步缓冲）。*

> **全模态桥接注**：在全模态大模型中，上述 `6.25–25 Hz` 听觉编码器与视觉编码器（如 Qwen3-Omni 采用基于 `SigLIP2-So400m` `arXiv:2502.14786` 初始化的 ~543M Qwen3-VL 视觉编码器，MiniCPM-o 4.5 用 SigLIP ViT）并行并入同一主干。口语文本约 `2.5–4 tok/s`、低率音频 `6.25–12.5 tok/s`、`2 fps` 视频经空间合并后仍达 `130–500 tok/s`，跨速率时间轴对齐（TMRoPE）归口[第 6 章 §6.3](06_multistream-omni-architectures.md#sec-6-3)，预训练梯度平衡归口[第 11 章 §11.4](11_data-engineering-and-multimodal-pretraining.md#sec-11-4)。

<a id="omni-mini-1b"></a>

> **微模拟器**：**Omni-Mini 零 GPU 贯通站 1b / 9（Day 3 · 听觉前端感受野与帧堆叠降采样）**——承接[第 0 章站 1a](00_math-foundations.md#omni-mini-1a) 的 STFT 帧序列，先在上方 `Sim-02` 验证空带与因果区间，再运行 `python3 -m codes.chapters.ch02.chapter02_experiments --exercise E02-05`，并在 `codes/chapters/ch02/student/stubs.py` 中补全 `todo_e02_01_empty_mel_bands` 与 `todo_e02_05_conv_rf_and_waveform_span`（运行 `--mode student --check-student` 核验）。下一站前往[第 3 章站 2](03_neural-codecs-tokenizers.md#omni-mini-2) 构建可双向读写的离散音频 RVQ 码本。

---

<a name="sec-2-5"></a>

## 2.5 失效边界总账、工程选型与 16 道零 GPU 练习（E02-01 ～ E02-16）

<a name="sec-2-5-1"></a>

### 2.5.1 本章核心机制的一句话可证伪失效边界总账

| 机制模块 | 一句话可证伪失效边界 | 工程排查 / 补救 |
|---|---|---|
| **梅尔标度与归一化** | 混用 HTK 等峰高与 Slaney 等面积使白噪声高低频均值比偏移 `6.5×`（`+8.1 dB`） | 训练与推理锁定同套映射与归一化；128-Mel 避开短 FFT 空带 |
| **极低梅尔通道数** | 通道压至 `8` 以下时 LSD 恶化超 `+21 dB`，相邻共振峰与谐波彻底混叠 | 现代听觉前端保持 `80` 或 `128` 通道 |
| **伪因果流式卷积** | 残留任意一层居中卷积或 1 帧未来注意力，改未来输入即在历史帧测出非零漂移 | 全链左填充 $p_L=(k-1)d$，跨块持久化环形缓存与步幅相位 |
| **纯语音 SSL 域外失聪** | 一维单人语音 SSL（HuBERT/WavLM）在多声部音乐与复合声景上存在结构上限 | 并联 OpenBEATs / EAT / MERT·MuQ 或采用多域原生 AuT |
| **盲目抽取 SSL 顶层** | 顶层因紧挨掩码重构头易发生音素纯度回落（图 11 第 8 层 `89.2%` → 第 12 层 `40.6%`） | 验证集逐层探测或接入式 `(2-10)` 可学习层加权融合 |
| **大窗单查询 Q-Former** | 单窗 `> 0.3 s` 且仅 `1` 个查询时，窗内多瞬态事件时间戳发生不可逆混合 | 实时交互改用固定时钟 MLP/Conv，摘要长音频再启用窗口重采样 |
| **无约束 CIF 推理** | 强噪或长静音下微小正偏置 $\alpha_t$ 长时间累加越过 $\beta_{\mathrm{cif}}$ 触发幽灵 token | 叠加静音门控 VAD 截断或外部最大长度上限保护 |

<a name="sec-2-5-2"></a>

### 2.5.2 工程选型矩阵：五类典型场景搭配起点

| 目标应用场景 | 推荐听觉前端与编码器 | 推荐跨模态适配器 | 目标接口帧率 | 核心权衡与跨章衔接 |
|---|---|---|---|---|
| **高精多语转写与 LLM-ASR** | Whisper-v3-turbo / SenseVoice / NVIDIA NEST | Frame-Stack MLP (`r=4` 或 `5`) / LFR | `10–16.7 Hz` | 保留帧级对齐、训练稳健；解码见[第 4 章](04_asr-translation-speaker.md) |
| **通用声景与音乐理解** | Qwen3/3.5-Omni AuT 或 Whisper + OpenBEATs / MERT·MuQ | 轻量 MLP / 步幅 Conv（长音频配窗口 Q-Former） | `3–12.5 Hz` | 兼顾人声、环境声与半音和声；音乐生成见[第 8 章](08_music-sfx-av-generation.md) |
| **低延迟流式与全双工交互** | Voxtral Realtime 因果编码器 / 因果 FastConformer | `4×` 帧拼接 MLP / 严格因果步幅 Conv1D | `12.5 Hz`（`80 ms`） | 零未来前瞻、按组末帧标时；全双工见[第 9～10 章](09_full-duplex-dialogue.md) |
| **超长录音（10 min～数小时）** | Qwen3.5/3.8-Omni AuT (`6.25 Hz`) / 滑窗分块前端 | 高倍率 MLP (`r=8`) / Window Q-Former / XATTN | `2.9–6.25 Hz` | 压制平方注意力与 KV 显存；服务优化见[第 14 章](14_streaming-serving-edge.md) |
| **离散编解码器语义教师** | 冻结 WavLM / w2v-BERT 2.0 / SenseVoice | 式 `(2-10)` 层加权融合或验证集精选中间层 | `25–50 Hz` | 避开顶层声学回归回落；语义蒸馏见[第 3 章](03_neural-codecs-tokenizers.md) |

<a name="sec-2-5-3"></a>

### 2.5.3 本章 16 道零 GPU 练习：5 道核心必做 + 11 道分阶拓展（`E02-01` ～ `E02-16`）

在仓库根目录推荐优先用统一语义入口 `scripts/omni_lab.py` 逐题运行并查看分步追踪（`--trace`），约 `0.2 s` 即可在纯 CPU 上复现全部 16 道确定性实验（算法核位于 `codes/chapters/ch02/core/`）：

```bash
.venv/bin/python scripts/omni_lab.py run ch02 --list
.venv/bin/python scripts/omni_lab.py run E02-05 --trace
.venv/bin/python -m codes.chapters.ch02.examples.generate_ch02_audio --check
```

以下先列出覆盖全章四阶主线的 **5 道核心必做题**，其余 11 道分阶练习与参考答案收入紧随其后的折叠抽屉（全部 16 个锚点与数值完整保留）。

<a id="e02-01"></a>

#### E02-01（核心 1）：128 通道 HTK/Slaney 梅尔滤波器组空带陷阱（`N_fft=256/400/512`）与 `N_fft=1024` 修复

**题目**：设 $B_{\mathrm{mel}} = 128$、$f_s = 16\ \mathrm{kHz}$、通带 $[0, 8{,}000]\ \mathrm{Hz}$。依据式 `(2-1)` 与 `(2-2)` 求：（1）HTK 与 Slaney 第 0 号三角滤波器完整底宽 $W_0 = f_2 - f_0$；（2）$N_{\mathrm{fft}} \in \{256, 400, 512\}$（$\Delta f \in \{62.5, 40.0, 31.25\}\ \mathrm{Hz}$）下两套标度各自的全零空带数；（3）零填充至 $N_{\mathrm{fft}} = 1{,}024$ 后的空带数与平坦白噪声顶/底 $1/4$ 通道均值比。

<details><summary>提示</summary>

第 $b$ 带非空当且仅当存在整数 $k$ 满足 $f_b < k\Delta f < f_{b+2}$。HTK 在 `8,000 Hz` 为 `2840.0237 mel`（首步 `13.8088 Hz`），Slaney 在 `1 kHz` 以下线性步长恒为 `23.3828 Hz`。

</details>
<details><summary>关键一步</summary>

第 0 号三角完整底宽：HTK 为 $W_{\mathrm{HTK},0} = \mathbf{27.8901\ \mathrm{Hz}}$，Slaney 为 $W_{\mathrm{Slaney},0} = 2 \times 23.3828 = \mathbf{46.7655\ \mathrm{Hz}}$。

</details>
<details><summary>最终答案</summary>

按 `N_fft = 256 / 400 / 512 / 1024` 排列，HTK 空带数为 **`14 / 4 / 1 / 0`**，Slaney 为 **`13 / 0 / 0 / 0`**。零填充至 `1024` 点（$\Delta f = \mathbf{15.625\ \mathrm{Hz}}$）后空带全归零；白噪声顶/底 $1/4$ 均值比 Slaney 为 **`1.001×`**，HTK 为 **`6.525×`**。

</details>

<a id="e02-05"></a>

#### E02-05（核心 2）：Qwen3.5-Omni AuT 四级二维梅尔卷积 $16\times$ 下采样与波形感受野

**题目**：超低帧率听觉前端（Qwen3.5/3.8-Omni AuT `6.25 Hz` 档）在 `100 Hz` 梅尔谱（`16 kHz` PCM，$N_{\mathrm{win}}=400, H=160$）上串联 **4 层居中二维卷积 `Conv2D(k=(3,3), s=(2,2), d=(1,1))`**。按式 `(2-5)` 计算：（1）累积步幅 $S_4$、输出帧率与帧移毫秒数；（2）梅尔双轴感受野 $(R_{4,t}, R_{4,f})$；（3）折合原始波形采样点数 $R_{\mathrm{wav}}$、毫秒数与相邻输出 token 重叠时长。

<details><summary>提示</summary>

前缀步幅依次为 $1, 2, 4, 8$；换算波形视野必须用 $R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)H$，不要漏加首帧多出的 `240` 点（`15 ms`）。

</details>
<details><summary>关键一步</summary>

$S_4 = 2^4 = \mathbf{16} \Rightarrow \mathbf{6.25\ \mathrm{Hz}}$（步移 **`160.0 ms`** = `2,560` 点）；双轴感受野 $R_{4,t} = R_{4,f} = 1 + 2(1+2+4+8) = \mathbf{31}$。

</details>
<details><summary>最终答案</summary>

原始波形感受野 $R_{\mathrm{wav}} = 400 + 30 \times 160 = \mathbf{5{,}200}$ 点（**`325.0 ms`**）；相邻 `6.25 Hz` 输出 token 视野重叠 $325.0 - 160.0 = \mathbf{165.0\ \mathrm{ms}}$。

</details>

<a id="e02-10"></a>

#### E02-10（核心 3）：wav2vec 2.0 掩码对比 InfoNCE 与正交退化极限

**题目**：依据式 `(2-7)`，设负样本数 $N_{\mathrm{neg}} = 3$、温度 $\kappa = 0.1$。手算以下两构型的损失值（`nats`）：（1）上下文与正例余弦 `1.0`、与 3 个负例均为 `0.0`；（2）上下文与正负例全正交，验证其与 $\ln(1 + N_{\mathrm{neg}})$ 的偏差。

<details><summary>提示</summary>

余弦相似度先除以 $\kappa = 0.1$ 再代入 Softmax 负对数似然，单位为自然对数 `nats`。

</details>
<details><summary>关键一步</summary>

完全对齐时 logits 为 `(10, 0, 0, 0)`，损失 $\ln(1 + 3e^{-10}) \approx \mathbf{0.000136\ \mathrm{nats}}$。

</details>
<details><summary>最终答案</summary>

全正交退化极限严格等于 $\ln 4 \approx \mathbf{1.386294\ \mathrm{nats}}$，与理论式偏差严格为 **`0.0`**。

</details>

<a id="e02-14"></a>

#### E02-14（核心 4）：CIF 自适应静音跳过与权重精确守恒验证

**题目**：给定 $T' = 10$ 帧权重序列 $\boldsymbol{\alpha} = [0.05, 0.05, 0.05, 0.40, 0.50, 0.30, 0.05, 0.05, 0.60, 0.70]$，阈值 $\beta_{\mathrm{cif}} = 1.0$。按式 `(2-14)` 逐帧手算累积水位 $a$，求总权重、发射 token 数、触发帧下标、尾部残余权重与守恒误差。

<details><summary>提示</summary>

每次越过 `1.0` 时把超出部分 $\alpha_{t,2} = a + \alpha_t - 1.0$ 结转入下一轮，扫描完毕用 $\tilde{L}\cdot 1.0 + a_{\mathrm{rem}} = \sum \alpha_t$ 验算。

</details>
<details><summary>关键一步</summary>

前 3 帧静音累加 `0.15`；`t = 4` 达 `1.05` 首次发放（结转 `0.05`）；`t = 5～7` 累至 `0.45`；`t = 8` 达 `1.05` 第二次发放（结转 `0.05`）；末帧 `t = 9` 残余 **`0.75`**。

</details>
<details><summary>最终答案</summary>

总权重 **`2.75`**，发射 **$\tilde{L} = 2$** 个 token（索引 **`[4, 8]`**），尾部残余 **`0.75`**，$2 \times 1.0 + 0.75 = 2.75$，守恒误差 **`0.0`**。

</details>

<a id="e02-16"></a>

#### E02-16（核心 5）：全章综合——10 分钟音频下五类适配器的算力与 KV 缓存总账

**题目**：`10 min`（`600 s`）语音经 `50 Hz` 编码器输出原始帧流，配 $L_{\mathrm{txt}} = 128$ 文本 token 进入 32 层、$H_{\mathrm{kv}}=8$、$d_h=128$、FP16（单 token `128 KiB = 0.125 MiB`）主干。按式 `(2-16)` 核算原始 `50 Hz`、`4×` MLP（`12.5 Hz`）、窗口 Q-Former（`W=17, N_q=1`）及门控交叉注意力（`12.5 Hz` 外置）的音频 token 数、注意力缩减比与自注意力 KV 显存（`MiB`）。

<details><summary>提示</summary>

外置交叉注意力模式下，主干自注意力仅包含 $L_{\mathrm{txt}}=128$ 文本 token，音频 `7,500` 帧只参与交叉项 $L_{\mathrm{txt}} T_a$。

</details>
<details><summary>关键一步</summary>

无压缩 `50 Hz` 基线：`30,000` 音频 token、总长 `30,128`、注意力配对 **`9.08 × 10⁸`**、KV **`3,766.0 MiB`**；`4×` MLP：`7,500` 音频 token、配对 **`5.82 × 10⁷`**（缩减 **`15.6×`**）、KV **`953.5 MiB`**。

</details>
<details><summary>最终答案</summary>

窗口 Q-Former 仅保留 $\lceil 30{,}000/17 \rceil = \mathbf{1{,}765}$ token（缩减 **`253.3×`**，KV **`236.6 MiB`**）；门控交叉注意力仅需 `976,384` 次配对（缩减 **`929.7×`**），主干自注意力 KV 锁定为 **`16.0 MiB`**。

</details>

<details>
<summary>拓展练习：其余 11 道分阶实验与参考解答（E02-02～04、E02-06～09、E02-11～13、E02-15）</summary>

<a id="e02-02"></a>

#### E02-02：STFT 汉宁窗 WOLA 完美重建与频率分辨率网格

**题目**：在 $f_s = 16\ \mathrm{kHz}$ 下生成 80 帧浊音元音轨迹（总长 $N = 13{,}040$ 点），用 $N_{\mathrm{fft}}=400, H=160$ 周期 Hann 窗做 STFT 与 WOLA 逆变换（[第 0 章式 0-7～0-8](00_math-foundations.md#sec-0-2-1)）。求复谱形状、内部区 `[400, N-400)` 最大重建误差及 $N_{\mathrm{fft}} \in \{256, 512, 1024\}$ 的频点间隔 $\Delta f$。

<details><summary>提示与参考答案</summary>

非负频点数 $400/2+1 = 201$，故复谱形状 **`201 × 80`**；内部区逐点窗平方和归一化误差仅 **`3.33 × 10⁻¹⁶`**；$\Delta f = f_s / N_{\mathrm{fft}}$ 依次为 **`62.50 Hz`**、**`31.25 Hz`** 与 **`15.625 Hz`**（脚本格式化输出 `15.62 Hz`）。

</details>

<a id="e02-03"></a>

#### E02-03：正交 DCT-II 矩阵与 39 维 MFCC 协方差去相关验证

**题目**：在 `E02-02` 的 80 帧语音上提取 40 频带对数梅尔谱，构造 $40 \times 40$ 正交 DCT-II 矩阵并拼接前 13 维静态倒谱及 $\Delta, \Delta^2$（$W_\Delta = 2$）得 39 维 MFCC。核验正交误差、矩阵形状与非对角协方差范数比 $\rho_{\mathrm{off}}$ 变化。

<details><summary>提示与参考答案</summary>

正交误差 $\max|\mathbf{C}\mathbf{C}^\top - \mathbf{I}_{40}| = \mathbf{5.06 \times 10^{-15}}$，MFCC 形状 **`39 × 80`**；非对角协方差范数比由 **`0.9225`** 降至 **`0.7821`**（弗罗贝尼乌斯范数严格守恒）。

</details>

<a id="e02-04"></a>

#### E02-04：帧能量、自相关基频追踪与 40/8 通道梅尔反演探针

**题目**：在 `16 kHz`、`0.815 s` 四元音浊音信号（$f_0(t)=150+25\sin(2\pi\cdot 1.2 t)\ \mathrm{Hz}$）上运行三项探针：帧 RMS 能量（$N_{\mathrm{win}}=400, H=160$）、自相关加抛物线插值基频估计（$N_{\mathrm{win}}=512$），以及 40/8 通道梅尔伪逆配 16 轮 Griffin-Lim 对数谱距离（LSD）。

<details><summary>提示与参考答案</summary>

平均帧 RMS 能量 **`-12.56 dB`**；浊音占比 **`1.0`**，抛物线插值 $f_0$ 平均绝对误差 **`0.092 Hz`**；40 通道反演 LSD **`26.428 dB`**，压至 8 通道恶化为 **`47.777 dB`**（退化 `+21.35 dB`）。

</details>

<a id="e02-06"></a>

#### E02-06：Whisper 编码器与 SenseVoice LFR 前端的帧率及波形视野对比

**题目**：两者均输入 `100 Hz` 80 维梅尔/Fbank 谱（$N_{\mathrm{win}}=400, H=160, f_s=16\ \mathrm{kHz}$）。Whisper 为两层居中卷积 `[(3,1,1),(3,2,1)]`；SenseVoice 为 LFR（$m=7, n=6$）。按式 `(2-5)` 求输出帧率、帧移、波形感受野时长及 LFR 拼接通道维。

<details><summary>提示与参考答案</summary>

**Whisper**：`50.0 Hz`（`20.0 ms`），$R_{\mathrm{mel}}=5$ 帧，波形感受野 **`1,040` 点（`65.0 ms`）**。**SenseVoice LFR**：`16.67 Hz`（`60.0 ms`），$R_{\mathrm{mel}}=7$ 帧，波形感受野 **`1,360` 点（`85.0 ms`）**，拼接通道维 $7 \times 80 = \mathbf{560}$。

</details>

<a id="e02-07"></a>

#### E02-07：Qwen3-Omni AuT 二维下采样 vs. Voxtral Realtime 严格因果前端

**题目**：两者均输入 `100 Hz` 梅尔谱并以 `12.5 Hz` 对接主干。AuT 用 3 层居中 `Conv2D(k=(3,3), s=(2,2))`；Voxtral Realtime 入口用 2 层因果 Stem `[(3,1,1),(3,2,1)]` 降至 `50 Hz`，经 32 层 `15.0 s` 因果滑窗注意力后出口 `4×` 帧拼接至 `12.5 Hz`。按式 `(2-4)`～`(2-5)` 求双轴视野、局部波形视野与卷积前瞻。

<details><summary>提示与参考答案</summary>

**Qwen3-Omni AuT**：`12.5 Hz`，双轴梅尔感受野均为 **`15`**，折合波形 **`2,640` 点（`165.0 ms`）**。**Voxtral Realtime**：入口因果 Stem 降为 `50 Hz`，$R_{\mathrm{mel}} = \mathbf{5}$ 帧，局部波形感受野 **`1,040` 点（`65.0 ms`）**，卷积前瞻严格 **`0.0 ms`**；出口 `4×` 帧拼接输出 **`12.5 Hz`（`80.0 ms` 步长）**。

</details>

<a id="e02-08"></a>

#### E02-08：因果与居中填充的输入区间差异及朴素时间下采样失真

**题目**：（1）对三层一维卷积链 `[(3,2,1)]×3`（$S_3=8, R_3=15$），按式 `(2-4)` 求严格因果与居中填充在 $t=2$ 的精确输入闭区间与右前瞻帧数；（2）在 `E02-02` 的 80 帧幅度谱上做朴素分段均值降至 `50 Hz` 与 `12.5 Hz` 再还原，求相对弗罗贝尼乌斯幅度误差。

<details><summary>提示与参考答案</summary>

严格因果（$P_3=14$）前瞻 **`0` 帧**、区间 **`[2, 16]`**；居中（$P_3=7$）前瞻 **`7` 帧**、区间 **`[9, 23]`**。朴素平均降至 `50 Hz` 相对误差 **`0.1196`**，降至 `12.5 Hz` 暴涨至 **`0.3570`**。

</details>

<a id="e02-09"></a>

#### E02-09：确定性 $k$-means++ 惯量单调下降与四元音聚类纯度

**题目**：在 `E02-03` 的 `80 × 40` 四元音对数梅尔谱上，以种子 `2026`、$K=4$ 运行 $k$-means++ 与 Lloyd 迭代（式 2-6）。核验收敛步数、惯量单调性及元音聚类纯度。

<details><summary>提示与参考答案</summary>

仅 **`3` 步**收敛，类内平方和惯量从 **`19,467.87`** 严格单调降至 **`7,392.66`**；四元音聚类纯度为 **`0.70`**（`70%`）。

</details>

<a id="e02-11"></a>

#### E02-11：HuBERT 掩码交叉熵与浅、中、顶三层表征纯度演化

**题目**：构造 $T=64$ 帧、4 音素 × 4 说话人正交合成表征（浅层说话人权重 `0.85`、中层音素权重 `0.85`、顶层音素权重 `0.65`），按式 `(2-8)` 对中层偶数掩码帧求 $T_{\mathrm{hub}}=0.1$ 的交叉熵，并对比三层 $K=4$ 聚类纯度演化。

<details><summary>提示与参考答案</summary>

中层 32 个掩码偶数帧平均交叉熵 **`0.0111 nats`**；浅、中、顶层音素纯度 **`0.2500 → 1.0000 → 0.7969`**，说话人纯度 **`1.0000 → 0.2500 → 0.390625`**（注意本题为 3 层 4 音素最小可控探针，区别于图 11 的 12 层仿真）。

</details>

<a id="e02-12"></a>

#### E02-12：帧堆叠 MLP 与严格因果步幅 Conv1D 的未来泄漏测试

**题目**：输入 `(B=2, T'=100, d_a=16)`、目标 $d_{\mathrm{llm}}=24, r=4$。按式 `(2-12)` 求帧堆叠 MLP（隐层 32）与严格因果卷积（$k=5, r=4, p_L=4, p_R=0$）输出形状；在输入 $t\ge 41$ 注入 `+10.0` 扰动检验前 11 步（`0～10`）最大变化，并求流末尾补零覆盖尾帧后的形状。

<details><summary>提示与参考答案</summary>

两者输出形状均为 **`(2, 25, 24)`**；前 11 步仅访问 $t \le 40$，最大绝对变化严格为 **`0.0`**；流结束右补 1 帧零后形状为 **`(2, 26, 24)`**。

</details>

<a id="e02-13"></a>

#### E02-13：SALMONN 风格窗口 Q-Former 压缩比与注意力归一化

**题目**：给定 $T'=102, d_a=16$ 单条音频，按式 `(2-13)` 构造 $W=17, N_q=1, d_q=12, d_{\mathrm{llm}}=24$ 的窗口 Q-Former，求输出张量形状、时间压缩倍率及第 0 窗交叉注意力权重和。

<details><summary>提示与参考答案</summary>

窗口数 $M_w = 102/17 = 6$，输出形状 **`(1, 6, 24)`**，时间压缩倍率 **`17.0×`**（`50 Hz → 2.94 Hz`）；第 0 窗 17 帧权重之和严格等于 **`1.0`**。

</details>

<a id="e02-15"></a>

#### E02-15：门控交叉注意力 XATTN-Dense 的零初始化恒等性检验

**题目**：参照式 `(2-15)`，给定文本隐状态 `(1, 8, 16)` 与音频上下文 `(1, 25, 16)`，分别在 $\gamma=0.0$ 与 $\gamma=0.8$ 下求输出相对原文本的最大绝对变化量及交叉注意力矩阵形状。

<details><summary>提示与参考答案</summary>

$\gamma=0.0$ 时 $\tanh(0)=0$，最大变化严格为 **`0.0`**；$\gamma=0.8$ 时 $\tanh(0.8)\approx 0.6640$，最大隐状态变化 **`0.43639`**，交叉注意力矩阵形状 **`8 × 25`**。

</details>

</details>

> **本章如果只记住 3 件事 & 下一章阅读导航**：
>
> 1. **前端掉点的两颗暗雷**：混用 HTK 等峰高与 Slaney 等面积会让白噪声高频偏 `+8.1 dB`（式 `2-2`）；128-Mel 搭配 `N_fft=400` 会让低频出现 4 个全零死带；流式卷积只要漏掉一处左补零，就会偷看未来帧（式 `2-4`）。
> 2. **编码器别盲抽顶层**：wav2vec 2.0 / HuBERT / WavLM 共用完形填空框架，浅层留音色、中高层音素最纯、顶层回落，宜逐层探测或用式 `(2-10)` 层加权融合；多声部音乐与声景须搭配 OpenBEATs / EAT / MERT·MuQ。
> 3. **适配器锁定速率与显存**：固定 `12.5 Hz`（帧堆叠 MLP / 因果 Conv1D）兼顾帧级对齐与流式甜点；超长录音按需切换窗口 Q-Former、CIF 或外置交叉注意力（式 `2-16`）。
> - **下一章怎么读**：本章所有前端输出的都是**连续浮点向量**——这已经够让大模型“听懂”声音，但模型如果想自己“开口说话”，就需要像预测离散汉字一样预测离散声音编号。下一篇进入[第 3 章（神经音频编解码器、离散 Tokenizer 与流式声码器）](03_neural-codecs-tokenizers.md)，看清如何把连续声音压成离散码本，再无咔哒声还原回波形。

---

## 原始资料与延伸阅读

1. **时频前端、梅尔标度与 SpecAugment**：Griffin, D. W., & Lim, J. S. (1984), *Signal Estimation from Modified Short-Time Fourier Transform*, IEEE TASSP; Slaney, M. (1998), *Auditory Toolbox*, Interval Research Technical Report #1998-010; Young, S. et al., *The HTK Book*; Park, D. S. et al. (2019), *SpecAugment* ([arXiv:1904.08779](https://arxiv.org/abs/1904.08779))。
2. **语音自监督与层级探测**：Jang, E. et al. (2016), *Gumbel-Softmax* ([arXiv:1611.01144](https://arxiv.org/abs/1611.01144)); Gulati, A. et al. (2020), *Conformer* ([arXiv:2005.08100](https://arxiv.org/abs/2005.08100)); Baevski, A. et al. (2020), *wav2vec 2.0* ([arXiv:2006.11477](https://arxiv.org/abs/2006.11477)); Yang, S.-W. et al. (2021), *SUPERB* ([arXiv:2105.01051](https://arxiv.org/abs/2105.01051)); Hsu, W.-N. et al. (2021), *HuBERT* ([arXiv:2106.07447](https://arxiv.org/abs/2106.07447)); Pasad, A. et al. (2021/2022), *Layer-wise Analysis of SSL Speech Models* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); Chen, S. et al. (2022), *WavLM* ([arXiv:2110.13900](https://arxiv.org/abs/2110.13900)); Chiu, C.-C. et al. (2022), *BEST-RQ* ([arXiv:2202.01855](https://arxiv.org/abs/2202.01855)); Huang, H. et al. / NVIDIA (2024), *NEST: Self-supervised Fast Conformer* ([arXiv:2408.13106](https://arxiv.org/abs/2408.13106))。
3. **大规模弱监督与全模态低帧率前端**：Radford, A. et al. (2022), *Whisper* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); Rekesh, D. et al. (2023), *FastConformer* ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); An, K. et al. (2024), *FunAudioLLM / SenseVoice* ([arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); Tschannen, M. et al. (2025), *SigLIP 2* ([arXiv:2502.14786](https://arxiv.org/abs/2502.14786)); Xu, J. et al. / Qwen Team (2025/2026), *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)), *Qwen3.5-Omni* ([arXiv:2604.15804](https://arxiv.org/abs/2604.15804)) & *Qwen3.8-Omni* ([arXiv:2609.25611](https://arxiv.org/abs/2609.25611)); Mistral AI (2025/2026), *Voxtral & Voxtral Realtime* ([arXiv:2507.13264](https://arxiv.org/abs/2507.13264), [arXiv:2602.11298](https://arxiv.org/abs/2602.11298))。
4. **通用音频、潜空间预测与音乐表征**：Kong, Q. et al. (2019), *PANNs* ([arXiv:1912.10211](https://arxiv.org/abs/1912.10211)); Gong, Y. et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Elizalde, B. / Wu, Y. et al. (2022), *CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2211.06687](https://arxiv.org/abs/2211.06687)); Huang, P.-Y. et al. (2022), *Audio-MAE* ([arXiv:2207.06405](https://arxiv.org/abs/2207.06405)); Chen, S. et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Shikhar, B. et al. (2025), *OpenBEATs* ([arXiv:2507.14129](https://arxiv.org/abs/2507.14129)); Li, Y. et al. (2023), *MERT* ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); Chen, W. et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Dinkel, H. et al. (2024), *Dasheng* ([arXiv:2406.06992](https://arxiv.org/abs/2406.06992)); Wu, S. et al. (2024/2025), *CLaMP 2 & 3* ([arXiv:2410.13267](https://arxiv.org/abs/2410.13267), [arXiv:2502.10362](https://arxiv.org/abs/2502.10362)); Zhu, H. et al. (2025), *MuQ & MuQ-MuLan* ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108)); Tuncay, L. / Yuksel, G. et al. (2025), *Audio-JEPA & WavJEPA* ([arXiv:2507.02915](https://arxiv.org/abs/2507.02915), [arXiv:2509.23238](https://arxiv.org/abs/2509.23238))。
5. **五类跨模态投影适配器**：Dong, L., & Xu, B. (2019), *CIF* ([arXiv:1905.11235](https://arxiv.org/abs/1905.11235)); Alayrac, J.-B. et al. (2022), *Flamingo* ([arXiv:2204.14198](https://arxiv.org/abs/2204.14198)); Li, J. et al. (2023), *BLIP-2* ([arXiv:2301.12597](https://arxiv.org/abs/2301.12597)); Chen, F. et al. (2023), *X-LLM (C-Former)* ([arXiv:2305.04160](https://arxiv.org/abs/2305.04160)); Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Ma, Z. et al. (2024), *SLAM-ASR* ([arXiv:2402.08846](https://arxiv.org/abs/2402.08846)); Kong, Z. / Ghosh, S. / Goel, A. et al. (2024/2025), *Audio Flamingo 1, 2 & 3* ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128))。
