# 第 2 章 · 听觉前端、自监督编码器与跨模态投影

🌐 **简体中文** ｜ [English](../chapters_en/02_acoustic-frontends-ssl.md)

> **阅读耗时预估**：零基础精读约 **35～45 分钟**；熟悉 Transformer 的工程师按下方差分通道速读约 **15 分钟**。
>
> **LLM 工程师快速差分通道**：如果你已熟悉文本 Transformer，本章真正与文本不同的只有三件事：① **梅尔谱空带与归一化陷阱**（§2.1：混用 HTK 与 Slaney 会让白噪声高低频凭空漂移 `6.5×`，`128-Mel` 配短 FFT 会产出全零死通道）；② **严格因果卷积与折合波形视野**（§2.2：多一层居中卷积或漏算首帧窗长都会击穿流式延迟契约）；③ **把 `50 Hz` 连续音频压进 LLM 算力预算**（§2.4：`4×` 帧堆叠就能让 10 分钟录音的自注意力算力直降 `15.6×`）。其余基础 STFT 回引[第 0 章 §0.2](00_math-foundations.md#sec-0-2-1)，可按需略过。
>
> **前置与动手入口**：本章承接[第 0 章](00_math-foundations.md#sec-0-2-1)已推导的 STFT 复谱（式 0-7）、周期 Hann 窗 WOLA 重建（式 0-8）与一维因果卷积感受野（式 0-10）。动手验证可直接跑 10 秒可听微玩具 `.venv/bin/python scripts/omni_lab.py toy 01`（默认加载 Audio Pack v2 现代咖啡馆干声 [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)），或联动 [Sim-02](../assets/readme/lab/sim02_frontend_mel_rf.html) 与 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)。离散编解码归口[第 3 章](03_neural-codecs-tokenizers.md)，ASR 解码归口[第 4 章](04_asr-translation-speaker.md)，多流全模态主干归口[第 6 章](06_multistream-omni-architectures.md)。

第 1 章算清了声音进入大语言模型时的速率墙：每秒 `16,000` 个连续采样点远超自注意力的上下文承受极限。本章追踪同一段 **`10 s`、`16 kHz` 单声道语音**（约 25 个汉字，张量形状 `(B, 160000)`，按稳态补齐记 `1,000` 帧），解决三个递进问题：时频前端的梅尔标度与空带陷阱如何决定特征质量；步幅卷积与自监督编码器如何在 `50 Hz` 至 `6.25 Hz` 提取语音、声景与音乐表征并守住因果底线；五类跨模态适配器如何把连续特征压进大模型显存与算力预算。

### 本章核心符号速查

| 符号 | 含义与工程角色 | 典型取值 / 单位 |
|---|---|---|
| $m_{\mathrm{HTK}}, m_{\mathrm{Slaney}}, W_{\mathrm{mel}}$ | 两套梅尔频率标度与三角滤波器矩阵 | `1000 Hz` 对应 `1000` / `15 mel` |
| $R_L^{(t)}, R_L^{(f)}, R_{\mathrm{wav}}, L_{\mathrm{la}}$ | 二维梅尔感受野、折合波形视野与卷积前瞻 | 帧或采样点，因果时 $L_{\mathrm{la}} \equiv 0$ |
| $\mathcal{M}, \mathbf{c}_t, z_t, T_{\mathrm{hub}}$ | 掩码帧集合、上下文向量、聚类伪标签与低温系数 | $T_{\mathrm{hub}} = 0.1$，余弦 $\in [-1, 1]$ |
| $\mathbf{H}_a, \mathbf{Z}_a, r, W, N_q$ | 编码器输出特征、对齐后音频序列与压缩超参 | `(B, T', d_a) → (B, T_a, d_llm)` |
| $\alpha_t, \beta_{\mathrm{cif}}, a, \gamma_l$ | CIF 帧权重、满杯阈值、累积水位与交叉注意力门控 | $\alpha_t \in (0,1)$，$\beta_{\mathrm{cif}}=1.0$，$\gamma_l$ 零初始化 |

---

<a name="sec-2-1"></a>

## 2.1 时频前端增量：HTK 与 Slaney 标度、空带陷阱及 SpecAugment

在 `16 kHz`、窗长 $N_{\mathrm{win}}=N_{\mathrm{fft}}=400$（`25 ms`）、帧移 $H=160$（`10 ms`）的标准配置下，周期 Hann 窗 STFT 经 WOLA 逆变换可实现机器精度内无损重建（`E02-02` 实测误差趋零）。**真正的不可逆压缩始于丢弃复数相位与合并梅尔频带**。

读图 95 时留意一次关键轴转置：批次维 `B` 之后，声学软件习惯竖排频率、横排时间，记作 `(B, F, T)`；语言模型则按时间步逐行读取序列，因此特征进入编码器前须把频率与时间两维对调为 `(B, T, D)`。

![图95 从原始 10 秒 16 kHz 声波到全模态大语言模型序列流的六步张量形状与速率压缩链](../figures/fig95_concept_waveform_to_llm_chain.png)

*图 95 追踪同一段 `10 s · 16 kHz` 语音（`160,000` 点）逐级瘦身：STFT 与 Log-Mel 沿用 `(B, F, T)` 布局，进入编码器与适配器后转置为 `(B, T, D)`，总长度压缩 `1,280×` 至 `125` 步，自注意力二次配对直降逾百万倍；原始波形自监督模型则跳过框②～③直达框④。*

<a name="sec-2-1-1"></a>

### 2.1.1 HTK 与 Slaney 梅尔频率映射：量纲分歧与拐点平滑性

工业听觉前端最隐蔽的“无报错掉点”，源自混用 **HTK / Kaldi** 与 **Slaney / librosa / Whisper** 两套梅尔实现。HTK 全频段走单一对数曲线；Slaney 在 `1,000 Hz` 以下保持严格线性以保护低频基音与前两共振峰（每 $200/3 \approx 66.7\ \mathrm{Hz}$ 记 `1 mel`，故 `1,000 Hz` 恰为 `15 mel`），在 `1,000 Hz` 以上频率每翻 `6.4` 倍记 `27 mel`，让拐点两侧斜率几乎无缝衔接（`0.0150` vs `0.0146 mel/Hz`）：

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

> **符号速译**：$f \in [0, f_s/2]$ 为线性物理频率（`Hz`）；$m_{\mathrm{HTK}}(f)$ 与 $m_{\mathrm{Slaney}}(f)$ 为两套标度下的梅尔坐标（`mel`）；`1,000 Hz` 是 Slaney 从线性切向对数的拐点。训练与推理必须锁定同一套正/逆映射，否则全频段错位。
>
> **15 秒锚点心算**：代入拐点 $f = 1{,}000\ \mathrm{Hz}$，Slaney 左侧得 $3 \times 1000 / 200 = \mathbf{15\ \mathrm{mel}}$，右侧 $\ln 1 = 0$ 同样得 **`15 mel`**；HTK 代入 $1000/700 \approx 1.43$，得 $2595 \log_{10}(2.43) \approx \mathbf{1{,}000\ \mathrm{mel}}$。在 `16 kHz / 80-Mel` 下，两套标度在 `1,000 Hz` 以下分配的滤波器个数非常接近（HTK `28` 个 vs Slaney `26` 个），真正的分水岭在于下一步的滤波器幅度归一化。

<details data-pdf-mode="open-compact">
<summary>推导证明：HTK 与 Slaney 标度的逆映射闭式解（用于等距切分滤波器中心点）</summary>

在梅尔轴等距取 $B_{\mathrm{mel}} + 2$ 个节点后，由式 `(2-1)` 逐段求反函数还原回物理频率 `Hz` 以构造三角滤波器：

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

</details>

<a name="sec-2-1-2"></a>

### 2.1.2 等峰高 vs 等面积归一化与 128-Mel 短 FFT 空带陷阱

记第 $b$ 个三角形滤波器的左、中、右物理频率为 $(f_b, f_{b+1}, f_{b+2})$，底宽 $W_b = f_{b+2} - f_b$，峰高恒为 `1` 的三角响应记作 $T_b(f)$。拿一段各频点功率全为 `1` 的平坦白噪声做一笔 **15 秒整数心算**：若低频窄三角盖住 `2` 个等效频点、输出能量为 **`2`**，高频宽三角底宽拉大 `5` 倍、峰高仍为 `1`，盖住 `10` 个等效频点、输出直接暴涨到 **`10`**（白噪声凭空被放大 **`5×`**）。**HTK 等峰高**保留峰高 `1`，导致高频能量严重上翘；**Slaney 等面积**则把每个三角除以自身面积 $W_b / 2$（等价于乘 $2/W_b$）——窄三角除以 `2`、宽三角除以 `10`，瞬间把高低频白噪声比从 `5×` 拉回 **`1×`**：

$$
W_{\mathrm{HTK}}[b, k] = T_b(f_k), \qquad
W_{\mathrm{Slaney}}[b, k] = \frac{2}{f_{b+2} - f_b}\, T_b(f_k)
\tag{2-2}
$$

> **符号速译**：$b \in \{0,\dots,B_{\mathrm{mel}}-1\}$ 为梅尔通道号，$k \in \{0,\dots,N_{\mathrm{fft}}/2\}$ 为单边 FFT 频点号，$f_k = k f_s / N_{\mathrm{fft}}$ 为对应物理频率（相邻间距 $\Delta f = f_s / N_{\mathrm{fft}}$）；$T_b(f_k) \in [0, 1]$ 为峰高为 `1` 的三角带通响应；$W_{\mathrm{HTK}}, W_{\mathrm{Slaney}} \in \mathbb{R}_{\ge 0}^{B_{\mathrm{mel}}\times(N_{\mathrm{fft}}/2+1)}$ 为两套投影矩阵。

**两笔必查工程账**：第一，运行 `compare_htk_slaney(16000, 512, 80)`，平坦白噪声下最高四分之一与最低四分之一频带均值比在 HTK 下达 **`6.52×`（`+8.1 dB`）**，在 Slaney 下仅 **`1.01×`（`0.0 dB`）**——推理期混用两套实现会直接制造 `+8.1 dB` 频谱倾斜。第二，现代全模态编码器（Whisper-v3、Qwen3/3.5-Omni AuT、Voxtral）普遍采用 **`128-Mel`**，在 `16 kHz` 下 HTK 第 0 号三角底宽仅 `27.9 Hz`；若直接沿用 `N_fft = 400`（频点间距 $\Delta f = 40\ \mathrm{Hz}$），小三角整个掉进两个 FFT 频点的缝隙里，产出全零死通道（`E02-01`）：

```text
FFT 频点网格 (N_fft=400):  | 0 Hz (端点权重=0)               | 40 Hz             | 80 Hz
HTK 第 0 号小三角:         <==== 0 .. 27.9 Hz ====>   (未踩中任何正频点 -> 整行全 0!)
```

| FFT 点数 $N_{\mathrm{fft}}$（`16 kHz`） | 频点间距 $\Delta f$ | HTK 128-Mel 空带数 | Slaney 128-Mel 空带数 |
|---:|---:|---:|---:|
| `256` | `62.5 Hz` | `14` 带 | `13` 带 |
| `400` | `40.0 Hz` | **`4` 带** | `0` 带 |
| `512` | `31.25 Hz` | `1` 带 | `0` 带 |
| `1,024`（零填充） | `15.625 Hz` | **`0` 带** | **`0` 带** |

![图9 HTK 与 Slaney 梅尔频率映射曲线及 40 通道等峰高对等面积归一化的白噪声高频增益偏差](../figures/fig09_ch02_htk_vs_slaney_mel.png)

*图 9 左栏对比归一化频率曲线（形状几乎重合），右栏对比 40 通道白噪声相对增益——真正造成高频抬升 `+8.1 dB`（80 通道四分位均值比）至逾 `+10 dB`（首尾单带比）的罪魁祸首，是等峰高归一化而非频率映射本身。*

<a name="sec-2-1-3"></a>

### 2.1.3 SpecAugment 时频掩码正则化

把对数梅尔谱送入编码器训练前，工业界普遍直接施加零拷贝的 **SpecAugment**（`arXiv:1904.08779`）：把梅尔谱当作一张二维网格图，随机涂黑 $m_F$ 条横带（遮频率）与 $m_T$ 条竖带（遮时间），迫使模型靠前后文与邻近共振峰补全缺失信息：

$$
\tilde{M}_{\mathrm{mel}}[b, \ell] =
\begin{cases}
\mu_{\mathrm{fill}}, & b \in \bigcup_{r=1}^{m_F}[f_0^{(r)},\, f_0^{(r)} + w_F^{(r)}) \;\lor\; \ell \in \bigcup_{s=1}^{m_T}[t_0^{(s)},\, t_0^{(s)} + w_T^{(s)}), \\[6pt]
M_{\mathrm{mel}}[b, \ell], & \text{otherwise}
\end{cases}
\tag{2-3}
$$

> **符号速译**：$M_{\mathrm{mel}}[b,\ell]$ 与 $\tilde{M}_{\mathrm{mel}}[b,\ell]$ 为涂黑前后的谱图像素；$\lor$ 表示逻辑“或”；横竖各采样 $m_F, m_T$ 条掩码带（常见各 2 条），宽度上限由 $F_{\max}, T_{\max}$ 及句长比例上限 $p_T \le 0.2$ 约束（防极短唤醒词被整句抹除），被遮像素统一填为句均值或归一化后的 `0`（仅训练期启用）。
>
> **15 秒容斥心算**：一张 `10 × 10` 网格图，涂掉 `2` 行（占 `20%`）和 `3` 列（占 `30%`），实际涂黑比例不是 `20% + 30% = 50%`，因为交叉的 `2 × 3 = 6` 格算了两遍！先算未遮比例 $(1 - 0.2)(1 - 0.3) = 0.8 \times 0.7 = 56\%$，再用 `1` 减得到真实遮蔽 **`44%`**。

<details>
<summary>扩展阅读：39 维 MFCC 正交去相关与物理信息保留三探针（对应练习 E02-03、E02-04）</summary>

传统对角协方差 GMM-HMM 需对重叠梅尔谱左乘正交 DCT-II 矩阵截留前 13 维倒谱，再拼 5 帧一阶/二阶差分构成 39 维 MFCC（`E02-03` 实测非对角协方差范数比从 `0.92` 降至 `0.78`）。现代卷积与 ViT 编码器放弃 MFCC 直吃对数梅尔谱，因为 DCT-II 是全局频率混合，会破坏共振峰局部平移的卷积等变性。丢弃相位后的物理残留可由三把探针复算（`E02-04`）：帧能量 $E_{\mathrm{dB}}$ 抓响度端点、自相关三点抛物线插值追基频 $f_0$（平均误差 `< 0.1 Hz`）、阻尼伪逆配 16 轮 Griffin-Lim 还原对数谱距离 LSD（`40-Mel` 为 `26.4 dB`，压到 `8-Mel` 恶化 `+21.4 dB` 至 `47.8 dB`，共振峰粘连）。

</details>

<a name="sec-2-1-4"></a>

### 2.1.4 配套听觉对比：Audio Pack v2 咖啡馆现场与 6 段前端探针

先在终端跑 10 秒微玩具 `.venv/bin/python scripts/omni_lab.py toy 01`，直接用 Audio Pack v2 现代中文口语干声 [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)（3.20 s，含四声、高频擦音 `s/sh/x` 与句中改口）亲耳对比 4× 无抗混叠折返怪音、`128 ms` 长窗拖尾与 `25 ms` WOLA 无损重建；需要听真实环境噪声淹没频谱时，可同步试听同组共享增益的 [`hero_cafe_mix_snr10db.wav`](../assets/audio/v2/hero/hero_cafe_mix_snr10db.wav) 与 [`hero_cafe_mix_snr5db.wav`](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav)。

下表 6 段 `16 kHz`、`2.02 s` 确定性音频基于公有领域真实中文女声（`zh_female_clean.wav`，共享导出增益 `0.60`，见 [MANIFEST.json](../codes/chapters/ch02/audio/MANIFEST.json)）。**试听前请调低音量**，按三组 A/B 顺序试听：

| 组别与试听音频（16 kHz 真实中文女声） | 有效 / 峰值电平（dBFS） | 聆听锚点与对应现象 |
|---|---|---|
| **组 1A**：[ch02_vowel_clean.wav](../codes/chapters/ch02/audio/ch02_vowel_clean.wav) | $-22.7$ / $-6.6$ | 全段干声基准：共振峰与清辅音擦音清晰 |
| **组 1B**：[ch02_stft_cola_recon.wav](../codes/chapters/ch02/audio/ch02_stft_cola_recon.wav) | $-22.7$ / $-6.6$ | 全段对照 1A：Hann 窗 WOLA 无损重建（式 `0-8`），听感完全一致 |
| **组 2A**：[ch02_mel_40bin_inv.wav](../codes/chapters/ch02/audio/ch02_mel_40bin_inv.wav) | $-22.5$ / $-2.9$ | `0.50～1.50 s`：40 通道梅尔伪逆（式 `2-1`～`2-2`），语意清晰带轻金属感 |
| **组 2B**：[ch02_mel_8bin_coarse.wav](../codes/chapters/ch02/audio/ch02_mel_8bin_coarse.wav) | $-22.3$ / $-1.1$ | `0.50～1.50 s`：8 通道粗梅尔反例，共振峰糊成一团、发闷 |
| **组 3A**：[ch02_stride_50hz.wav](../codes/chapters/ch02/audio/ch02_stride_50hz.wav) | $-23.0$ / $-5.9$ | `0.20～0.80 s`：50 Hz 分块平均，爆发音轮廓尚可辨 |
| **组 3B**：[ch02_stride_12hz.wav](../codes/chapters/ch02/audio/ch02_stride_12hz.wav) | $-24.3$ / $-6.1$ | `0.20～0.80 s`：12.5 Hz 朴素 `80 ms` 硬平均反例，清辅音被抹平带台阶感 |

听完组 3 便能明白下一节的动机：把 `100 Hz` 谱简单每 8 帧硬平均成 `12.5 Hz`，幅度相对误差会从 `50 Hz` 的 `0.12` 飙升至 `0.36`（`E02-08`），爆发音瞬间被抹平。现代前端必须依靠可学习步幅卷积，把压掉的时间细节转存进高维通道。

---

<a name="sec-2-2"></a>

## 2.2 二维步幅下采样、因果前瞻边界与工业听觉前端

[第 0 章式 (0-10)](00_math-foundations.md#sec-0-2-3) 给出了一维卷积的累积步长 $S_l = \prod_{j=1}^l s_j$ 与感受野递推 $R_l = R_{l-1} + (k_l-1)d_l S_{l-1}$。工业听觉前端最容易算错三笔账：不同填充下的**未来偷看帧数（前瞻）**、二维梅尔卷积**折合原始波形的毫秒视野**，以及因果流式的算法等待下界。

<a name="sec-2-2-1"></a>

### 2.2.1 填充模式、精确输入闭区间与波形尺度映射

仅看感受野宽度分不出因果还是双向。拿单层 `(k=3, s=2)` 在输出步 $t=1$（名义输入时刻 `2`）心算 3 格：严格因果在左侧补 $p = k - 1 = 2$ 个零，读取 `[0, 1, 2]`，向未来偷看 **`0` 帧**；对称居中左右各补 `1` 个零，读取 `[1, 2, 3]`，向右偷看了未来 **`1` 帧**。把每层左填充 $p_l^{\mathrm{left}}$ 按前置步长折合成累积左填充 $P_l = P_{l-1} + p_l^{\mathrm{left}} S_{l-1}$（$P_0 = 0$），就能精确读出第 $L$ 层输出帧 $t$ 依赖的输入闭区间与**卷积前瞻** $L_{\mathrm{la}}$：

$$
n(t) \in \left[S_L t - P_L,\; S_L t - P_L + R_L - 1\right], \qquad
L_{\mathrm{la}} = \max\!\left(0,\; R_L - 1 - P_L\right)
\tag{2-4}
$$

> **符号速译**：$S_L, R_L$ 为累积步长与感受野；$P_L = \sum_{j=1}^{L} p_j^{\mathrm{left}} S_{j-1}$ 为折合到原输入的累积左填充；$L_{\mathrm{la}}$ 为偷看未来的步数——严格因果取 $p_l^{\mathrm{left}}=(k_l-1)d_l$ 使 $P_L = R_L - 1$、前瞻恒为 `0`；对称居中前瞻约 $\lfloor R_L/2\rfloor$；无填充 Valid 的重叠前瞻为 $R_L - S_L$。
>
> **15 秒 3 层心算（`E02-08`）**：3 层 `(k=3, s=2, d=1)` 的累积步长 $S_3 = 2^3 = 8$，感受野 $R_3 = 1 + 2(1 + 2 + 4) = 15$。在 $t=2$（名义时刻 `16`）：严格因果左填 $P_3 = 14$，读 `[2, 16]`、前瞻 **`0` 帧**；对称居中左填 $P_3 = 7$，读 `[9, 23]`、偷看未来 **`7` 帧（`70 ms`）**。

二维梅尔卷积的时间视野 $R_{\mathrm{mel}} = R_L^{(t)}$ 与频率视野 $R_L^{(f)}$ 各自独立套用一维感受野递推。再把跨越 $R_{\mathrm{mel}}$ 个重叠梅尔帧换算回原始波形采样点时，记住阶梯规律——第 0 帧占满整个窗长 $N_{\mathrm{win}}$，往后每多 1 帧只向右新探出一个帧移 $H$（绝不是 $R_{\mathrm{mel}} \cdot H$，否则漏算首帧多出的 $N_{\mathrm{win}} - H = 240$ 点即 `15 ms`）：

$$
R_{\mathrm{wav}} = N_{\mathrm{win}} + \left(R_{\mathrm{mel}} - 1\right) H, \qquad
S_{\mathrm{wav}} = S_L^{(t)} H, \qquad
T_{\mathrm{front}} = \frac{1000\, S_{\mathrm{wav}}}{f_s} + T_{\mathrm{la,conv}} + T_{\mathrm{la,attn}}
\tag{2-5}
$$

> **符号速译**：$R_{\mathrm{mel}}, S_L^{(t)}$ 为时间轴梅尔感受野帧数与总时间步长；$N_{\mathrm{win}}, H, f_s$ 为 STFT 窗长、帧移与采样率（`16 kHz` 标准取 `400, 160, 16000`）；$R_{\mathrm{wav}}, S_{\mathrm{wav}}$ 为折合波形的总视野与总步移点数；$T_{\mathrm{la,conv}}, T_{\mathrm{la,attn}}$ 为卷积与注意力额外等待的未来时长（严格因果皆为 `0 ms`）；$T_{\mathrm{front}}$ 为前端稳态算法等待下界（`ms`）。

| 标杆前端（`16 kHz`, $N_{\mathrm{win}}=400, H=160$） | 卷积步长 $S_L^{(t)}$ | 梅尔视野 $R_{\mathrm{mel}}$ | 折合波形视野 $R_{\mathrm{wav}}$ | 输出帧率 / 步移 |
|---|---:|---:|---:|---|
| **Whisper**（2 层居中 Conv1D） | `2` | `5` 帧 | $400 + 4\times 160 = \mathbf{1{,}040}$ 点（`65 ms`） | `50.0 Hz` / `20 ms` |
| **Qwen3-Omni AuT**（3 层 `Conv2D(3×3,s=2)`） | `8` | `15` 帧 | $400 + 14\times 160 = \mathbf{2{,}640}$ 点（`165 ms`） | `12.5 Hz` / `80 ms` |
| **Qwen3.5/3.8 AuT**（4 层 `Conv2D(3×3,s=2)`） | `16` | `31` 帧 | $400 + 30\times 160 = \mathbf{5{,}200}$ 点（`325 ms`） | **`6.25 Hz`** / `160 ms` |

<details data-pdf-mode="open-compact">
<summary>推导证明：式 (2-4) 多层卷积精确输入闭区间的数学归纳法</summary>

基例 $l = 0$ 时 $S_0 = 1, R_0 = 1, P_0 = 0$，输入区间 $[t, t]$ 成立。设第 $l - 1$ 层输出索引 $u$ 对应原始区间 $[S_{l-1} u - P_{l-1},\; S_{l-1} u - P_{l-1} + R_{l-1} - 1]$。第 $l$ 层输出 $v$ 读取 $[u_{\min}, u_{\max}] = [s_l v - p_l^{\mathrm{left}},\; s_l v - p_l^{\mathrm{left}} + (k_l - 1)d_l]$，代入端点整理得到：

$$
\begin{aligned}
n_{\min}^{(l)}(v) &= S_{l-1}\bigl(s_l v - p_l^{\mathrm{left}}\bigr) - P_{l-1} = S_l v - P_l, \\
n_{\max}^{(l)}(v) &= n_{\min}^{(l)}(v) + S_{l-1}(k_l - 1)d_l + R_{l-1} - 1 = S_l v - P_l + R_l - 1
\end{aligned}
$$

由此读出超前量 $L_{\mathrm{la}} = \max(0,\; n_{\max}^{(L)}(t) - S_L t) = \max(0,\; R_L - 1 - P_L)$。

</details>

<a name="sec-2-2-2"></a>

### 2.2.2 工业听觉前端演进对照：从离线波形到零前瞻与 6.25 Hz

沿“原始波形离线 → 梅尔谱提速 → `12.5 / 6.25 Hz` 降采 → 严格因果零前瞻”主线，下表对照六套代表工业前端（`E02-05`～`E02-07` 核验，默认 `16 kHz`）：

| 前端架构 | 输入域与入口骨架 | 输出帧率 / 步移 | 入口波形 RF | 卷积前瞻 / 流式属性 | 核心演进定位 |
|---|---|---|---|---|---|
| **WavLM / 第一代波形 SSL** | 16 kHz PCM · 7 层 Valid CNN | `50.0 Hz` / `20 ms` | `400` 点（`25 ms`） | `5 ms` 重叠 / 非流式 | 用卷积复刻 25 ms 窗，整句双向 |
| **Whisper 编码器** | 100 Hz Mel · 2 层居中 Conv1D | `50.0 Hz` / `20 ms` | `1,040` 点（`65 ms`） | `20 ms` / 非流式 | 30 s 固定补零双向，短句有无效算力 |
| **SenseVoice LFR (7/6)** | 100 Hz Fbank · 零参拼帧 | `16.67 Hz` / `60 ms` | `1,360` 点（`85 ms`） | `30 ms` / 非流式 | 7 帧并 1 帧跳 6 帧，560 维直入 SAN-M |
| **Qwen3-Omni AuT** | 100 Hz 128-Mel · 3 级 `Conv2D` | `12.5 Hz` / `80 ms` | `2,640` 点（`165 ms`） | `70 ms` / 分块流式 | 2,000 万小时预训练，动态窗去 30 s 补零 |
| **Qwen3.5/3.8 AuT** | 100 Hz 128-Mel · 4 级 `Conv2D` | **`6.25 Hz` / `160 ms`** | `5,200` 点（`325 ms`） | 分块流式（3.8 增 FOA） | 长视听上下文提效 2×（主干见第 6 章） |
| **Voxtral Realtime** | 100 Hz 128-Mel · 2 层因果 Stem | `12.5 Hz` / `80 ms`\* | `1,040` 点（`65 ms`） | **`0 ms` / 严格因果** | 32L `15 s` 因果滑窗 + 出口 `4×` 帧拼接 MLP |

\*注：Voxtral Realtime（`arXiv:2602.11298`）先由 2 层严格因果 Stem 压至 `50 Hz`（波形 RF `65 ms`、前瞻 `0 ms`），经 `15 s` 因果滑窗注意力后由出口 `4×` 帧拼接 MLP 压至 `12.5 Hz`（`80 ms` 步长），卷积与注意力前瞻均为零。

![图10 五类典型音频卷积前端的累积帧步长、纯卷积感受野与帧间重叠因子对比](../figures/fig10_ch02_ssl_stride_rf_compare.png)

*图 10 左栏对照累积步长 $\Delta t$ 与纯卷积感受野 $R$，右栏给出重叠倍率 $R/\Delta t$：同样 `20 ms` 步长，Whisper 因叠加 STFT 窗宽比波形 CNN 宽 `2.6×`；Mimi 10 层因果 SEANet 与 AuT 将局部视野拉至 `178 ms` 与 `165 ms`，以 `1.25×～4.49×` 局部重叠保证帧间平滑。*

> **Sim-02 动手验伪**：展开下方 `Sim-02`，分别勾选“256 点短 FFT + 128-Mel 触发空滤波器死带”与“把 Voxtral Realtime 误设为居中填充令未来前瞻从 `0 ms` 跳到 `20 ms`”两个关键反例，直观验证本节与 §2.1 的工程红线。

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

> **101 垫脚石：Conformer 四段三明治（现代语音编码器主力积木）**
> 标准 Transformer 擅长抓整句长距语义，但对相邻几十毫秒的清辅音突变不够敏感。**Conformer**（卷积增强 Transformer）把局部卷积夹进注意力两侧，叠成四段三明治：**前馈半步（`½ FFN`）→ 多头自注意力（抓全局上下文）→ 深度可分离卷积模块（门控加局部 `Conv1D` 抠短时声学细节）→ 前馈半步（`½ FFN`）**，尾端接层归一化。`FastConformer` 在入口改用 `8×` 深度可分离步幅卷积，是下文 NEST 等流式与自监督底座的核心骨架。

<a name="sec-2-3"></a>

## 2.3 自监督语音、通用音频与音乐表征编码器

把文本 BERT 的完形填空搬到语音上会撞上一道核心障碍：**声音是连续浮点帧，没有有限词典**；直接对遮蔽梅尔帧回归 MSE，参数会被消耗在记忆底噪与细碎音色上。现代听觉自监督学习（SSL）的全部演进，都在回答同一件事：如何给连续声音构造稳定、高质量的掩码预测目标。

![图96 三类自监督掩码预测机制对比：HuBERT/WavLM 离线聚类、BEST-RQ 随机投影量化与 Audio-MAE/BEATs 二维谱块建模](../figures/fig96_concept_ssl_masking_hubert_beats.png)

*图 96 横向对照三类掩码预测路线：左列 HuBERT/WavLM 用离线 $k$-means 伪标签破坍缩；中列 BEST-RQ / NVIDIA NEST 用冻结随机投影省掉多轮聚类；右列二维谱块模型则转向 `16×16` 时频块以同时捕捉多声部声景与音乐。*

<a name="sec-2-3-1"></a>

### 2.3.1 确定性 $k$-means 伪标签与聚类纯度

把连续声学帧聚成 $K$ 个离散原型的最简方法是 Lloyd $k$-means：交替把每帧指派给最近质心 $\boldsymbol{\mu}_c$、再将质心更新为簇均值，单调压低类内平方和惯量 $\sum_{t=1}^{T}\|\mathbf{h}_t - \boldsymbol{\mu}_{z_t}\|_2^2$。若有真实音素标签 $y_t \in \{1,\dots,C\}$，每簇挑出人数最多的真音素并累加除以总帧数 $T$，就是**聚类纯度**：

$$
\mathrm{Purity}(z, y)
= \frac{1}{T}\sum_{c=1}^{K} \max_{a \in \{1,\dots,C\}} \left|\{t : z_t = c \;\land\; y_t = a\}\right| \in \left[\frac{1}{C},\; 1\right]
\tag{2-6}
$$

> **符号速译与 15 秒整数心算**：$z_t \in \{1,\dots,K\}$ 为帧 $t$ 的聚类簇号，$C$ 为真实音素类别数；对比不同层纯度必须固定 $K$（否则令 $K=T$ 纯噪声也能刷出 `1.0`）。在 1D 整数点 `{1, 3, 9, 11}` 上取初值质心 `1` 和 `9`：归队分为 `{1, 3}` 与 `{9, 11}`，更新质心为均值 `2` 和 `10`，每个点距质心均为 `1`，惯量从 $4 + 4 = \mathbf{8}$ 骤降至 $4 \times 1^2 = \mathbf{4}$ 收敛。

<a name="sec-2-3-2"></a>

### 2.3.2 语音 SSL 三代演进卡与 WavLM 混叠去噪教师

语音 SSL 都围绕“盖住连续多帧做完形填空”展开，2020～2022 年历经三步关键演化——先把前两代浓缩为一张演化对比卡，再把完整数学留给至今仍担任 Mimi、ZipCodec 语义教师的 **WavLM**：

| 演进代际 | 代表模型 | 掩码目标构造方式 | 解决的痛点与遗留局限 |
|---|---|---|---|
| **第一代 · 在线对比**（2020） | **wav2vec 2.0**（`2006.11477`） | 边训边用 Gumbel-Softmax 量化出目标，在 `1` 个正例与 `100` 个同句负例里做 InfoNCE 单选题 | 打通无标注纯语音自举，但在线量化易码本坍缩，且同句负采样常把相同元音误判成假负例 |
| **第二代 · 离线聚类**（2021） | **HuBERT**（`2106.07447`） | 先冻结离线 $k$-means 伪标签（第 1 轮 MFCC $K=100$ → 第 2 轮中间层 $K=500$），仅在掩码位做低温（$T_{\mathrm{hub}}=0.1$）余弦多分类 | 彻底化解在线坍缩与假负例冲突，但仅在干净单人语料训练，进多人会议室即明显掉点 |
| **第三代 · 混叠去噪**（2022） | **WavLM**（`2110.13900`） | 输入端动态混入噪声或干扰人声（强制干扰时长占比 $< 50\%$ 锁定主说话人），却要求**只还原主说话人的干净聚类标签** | 同时习得音素识别与单通道语音分离，成为现代低码率 Codec 语义蒸馏的常青教师 |

**主角解剖：WavLM 混叠去噪掩码目标（`arXiv:2110.13900`）**。WavLM 先在输入端按目标信噪比 $\mathrm{SNR}_{\mathrm{mix}}$ 动态叠加主语音 $x_{\mathrm{prim}}$ 与干扰声 $x_{\mathrm{sec}}$，并以**时长占优原则**强制干扰重叠占比严格低于 `50%`（防止主次说话人失去无歧义定义）：

$$
x_{\mathrm{mix}}[n]
= x_{\mathrm{prim}}[n] + \gamma_{\mathrm{mix}}\, x_{\mathrm{sec}}[n], \qquad
\rho_{\mathrm{ovl}} = \frac{L_{\mathrm{sec}}}{L_{\mathrm{prim}}} < 0.5
$$

式中：$x_{\mathrm{mix}}[n]$ 为混叠后的输入波形，$x_{\mathrm{prim}}[n]$ 与 $x_{\mathrm{sec}}[n]$ 分别为主语音与干扰声波形，$L_{\mathrm{prim}}$ 与 $L_{\mathrm{sec}}$ 为两者有效时长，$\rho_{\mathrm{ovl}} < 0.5$ 强制干扰重叠占比低于一半；缩放因子 $\gamma_{\mathrm{mix}} = \frac{\mathrm{RMS}_{\mathrm{prim}}}{\mathrm{RMS}_{\mathrm{sec}}} 10^{-\mathrm{SNR}_{\mathrm{mix}}/20}$ 直接由分贝定义反解：目标信噪比越高，干扰振幅压得越小。随后编码器听着混叠声波 $\mathbf{c}_t^{\mathrm{mix}}$，却只允许预测主说话人的干净伪标签 $z_t^{\mathrm{prim}}$：

$$
\mathcal{L}_{\mathrm{WavLM}}
= -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}
   \ln \frac{\exp\!\left(\operatorname{sim}(\mathbf{W}_p \mathbf{c}_t^{\mathrm{mix}},\, \mathbf{e}_{z_t^{\mathrm{prim}}}) / T_{\mathrm{hub}}\right)}
            {\sum_{c=1}^{K}\exp\!\left(\operatorname{sim}(\mathbf{W}_p \mathbf{c}_t^{\mathrm{mix}},\, \mathbf{e}_c) / T_{\mathrm{hub}}\right)}
\tag{2-9}
$$

> **符号速译**：$\mathbf{c}_t^{\mathrm{mix}} \in \mathbb{R}^{d_c}$ 为混叠波形在掩码帧 $t \in \mathcal{M}$ 的上下文向量；$\mathbf{W}_p \in \mathbb{R}^{d_e \times d_c}$ 对齐维度至聚类原型 $\mathbf{e}_c \in \mathbb{R}^{d_e}$（$K \in \{100, 500\}$）；$\operatorname{sim}(\cdot,\cdot) \in [-1, 1]$ 为余弦相似度；温度必须压低至 $T_{\mathrm{hub}} = 0.1$（因为余弦上限被锁死在 `1`，不除以 `0.1` 放大十倍，100 类下完美正例概率还不到 `3%`）。
>
> **15 秒心算**：主语音长 `10 s`（$\mathrm{RMS}=2$），混入 `3 s` 干扰人声（$\mathrm{RMS}=2$），目标信噪比 `6 dB`（约 `2×` 振幅比）。校验重叠比 $\rho_{\mathrm{ovl}} = 3 / 10 = \mathbf{0.3 < 0.5}$，主说话人唯一锁定；干扰缩放 $\gamma_{\mathrm{mix}} = 10^{-6/20} \approx \mathbf{0.5}$。编码器在混音里硬猜主说话人的干净标签，从而自发学出声纹锁定与单通道抗噪能力。

<a name="sec-2-3-3"></a>

### 2.3.3 层级演化规律：为什么不能盲目抽取 SSL 最顶层

接入 WavLM 等预训练语音 SSL 编码器时，直接抽最顶层往往不是最优解。**SUPERB**（`arXiv:2105.01051`）与 **Pasad 等人**的层级探测（`arXiv:2107.04734`、`2211.03929`）揭示了清晰的双向信息瓶颈分工：浅层紧贴波形保留音色与基频 $f_0$；中高层经跨帧上下文消歧，把音素语义纯度推上峰值；最顶层因紧挨掩码重构头，被迫把抽象音素“回头翻译”回局部声学聚类 ID，音素纯度回落而声学信息翘尾。

![图11 12 音素合成编码器的分层音素纯度倒 U 曲线、说话人 U 形曲线与词表大小 K 饱和权衡](../figures/fig11_ch02_kmeans_purity_layers.png)

*图 11（可控教学仿真）左栏呈现音素纯度倒 U 形（第 1 层 `32.4%` → 第 8 层峰值 `89.2%` → 第 12 层回落 `40.6%`）与说话人纯度 U 形的镜像分工；右栏说明 $K$ 覆盖全部音素后纯度饱和，继续扩 $K$ 主要降低声学量化 MSE。真实模型最佳层须在验证集逐层核验。*

下游需要兼顾语义、音色与韵律时，不必手工盲猜单层，可按 SUPERB 范式仅新增 $L$ 个标量参数做 Softmax 可学习层融合（各层融合前须先做 `LayerNorm` 统一量纲，防高范数层反客为主）：

$$
\tilde{\mathbf{h}}_t = \sum_{l=1}^{L} w_l\, \mathbf{h}_t^{(l)}, \qquad
w_l = \frac{\exp(\lambda_l)}{\sum_{j=1}^{L}\exp(\lambda_j)}
\tag{2-10}
$$

> **符号速译与 15 秒心算**：$\mathbf{h}_t^{(l)} \in \mathbb{R}^{d_a}$ 为第 $l$ 层隐状态，$\lambda_l \in \mathbb{R}$ 为每层可学标量打分，$w_l$ 为归一化非负权重（和为 `1`）。若三层（浅/中/顶）打分为 `[0, 2, 0]`，中层权重 $w_2 = e^2/(e^2+2) \approx \mathbf{79\%}$，浅层与顶层各占约 **`10.5%`**。

<a name="sec-2-3-4"></a>

### 2.3.4 现役听觉编码器核心支柱：BEST-RQ / NEST、AuT 与多域编码

离线多轮 $k$-means 在千万小时语料上 I/O 与算力开销极高。**BEST-RQ**（`arXiv:2202.01855`）用**完全冻结的随机投影矩阵 + 随机码本**直接取代离线聚类：梅尔谱乘一次固定随机矩阵并找最近随机向量就能拿到伪标签，零聚类成本却在超大规模语料上与多轮聚类持平。**NVIDIA NEST**（`arXiv:2408.13106`）将 FastConformer `8×` 下采样、BEST-RQ 冻结随机量化与 WavLM 式广义噪声混叠合而为一，成为千万小时多语多任务开源底座；同期弱监督与全模态低帧率路线则收敛至 **Whisper**、**Qwen3/3.5/3.8-Omni AuT**（`12.5 / 6.25 Hz`）与完全开源的多域通用音频编码器 **OpenBEATs**（`arXiv:2507.14129`）：

| 现役编码器支柱 | 核心机制 / 监督信号 | 输入 → 原生速率 | 工业定位与代表下游 |
|---|---|---|---|
| **WavLM** | 离线聚类掩码 CE + 混叠去噪 | `16 kHz PCM → 50 Hz` | 音素/说话人标杆；Mimi、ZipCodec 语义教师 |
| **BEST-RQ / NVIDIA NEST** | 冻结随机投影量化 + FastConformer `8×` + 噪混 | `16 kHz Mel → 12.5–25 Hz` | 千万小时多语多任务低成本 SSL 底座 |
| **Whisper / SenseVoice** | 大规模弱监督转写 / 零参 LFR + SAN-M | `16 kHz Mel → 50 / 16.67 Hz` | 强噪多口音 ASR 与 Audio-LLM 经典起点 |
| **Qwen3 / 3.5 / 3.8-Omni AuT** | 2,000 万小时语音+通用音频，动态分块窗 | `16 kHz 128-Mel → 12.5 / 6.25 Hz` | 全模态原生低率听觉底座（3.8 增 FOA 空间路） |
| **OpenBEATs / EAT / MERT·MuQ** | 二维谱块迭代量化 / EMA 潜预测 / CQT+RVQ | `16–24 kHz 谱 → 25–75 Hz` | 通用声景、音乐理解与 REPA 生成对齐教师 |

其余多语种与长尾编码器家族（XLS-R、MMS、w2v-BERT 2.0、Data2Vec 2.0、mHuBERT-147、XEUS、SPARC、Sylber 等）及季度版本追踪，均已归档至课程站[全景生态看板（ecosystem.html）](../site/ecosystem.html#tab-repos)与 [HB-01 §5](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-5)。

![图 2-ARCH-1：自监督听觉前端四大路线整机架构对比（WavLM / BEST-RQ / BEATs / EAT-MERT）](../figures/svg/svg_arch_ch02_ssl_wavlm_beats_mert.svg)

*图 2-ARCH-1 给出四大自监督编码器家族的端到端模块流、张量维度与伪标签路线对比，便于按“语音主干 / 千万小时多语 / 通用声景 / 音乐对齐”对号入座。*

#### 四大自监督听觉前端整机剖析（WavLM 旗舰 + 三路线紧凑卡）

- **旗舰主讲 · WavLM（离线聚类 + 混叠去噪标杆）**：输入端将 `16 kHz` 主说话人波形与时长占比低于 `50%` 的噪声或干扰人声在线混叠，经 7 层步幅卷积下采样为 `50 Hz` 序列 `(B, 50T, 768)`；中段送入带**门控相对位置偏置（Gated Relative Position Bias）**的 Transformer 主干，在掩码位置只用低温余弦分类头预测主说话人的干净离线 HuBERT K-means 标签（两轮 `K=100 → 500`）。借此一套权重同时学会音素建模、声纹锁定与单通道抗噪，成为 ASR、声纹验证与 Mimi 语义蒸馏的常青教师。**失效边界**：一维单通道语音先验处理多声部环境声与交响乐存在结构上限，且不可盲目抽取最顶层（须配合式 `2-10` SUPERB 层融合或验证集中高层）。
- **BEST-RQ / NVIDIA NEST（随机固定尺免聚类）**：`100 Hz` 梅尔谱经 FastConformer `8×` 卷积压至 `12.5–25 Hz` `(B, 12.5T, 512)`，直接乘以完全冻结的随机投影矩阵并查冻结码本最近邻，单轮交叉熵即可在千万小时多语语料上直训，彻底免去离线聚类 I/O；**失效边界**：极小语料下随机尺的音素纯度略弱于多轮精炼聚类。
- **BEATs / OpenBEATs（二维谱块交替自举）**：把谱图切成二维 `16×16` 时频谱块送入双向 ViT 编码器（`75%` 谱块掩码），从随机投影起步与迭代声学 Tokenizer 交替蒸馏，产出高语义声音事件码，同步保留多声部并发谐波与瞬态（SALMONN 声景搭档）；**失效边界**：整句双向非因果，低延迟流式须改分块前端。
- **EAT & MERT（EMA 潜空间预测 / 音乐 CQT 双师）**：EAT 结合 `80%` 大块逆块掩码与高动量 `0.999` EMA 教师做帧+句双 MSE 对齐，强于通用声景理解；MERT 联合声学 RVQ 与按每八度 12 半音等比切频的恒定 Q 变换（CQT）双师蒸馏，保持高低八度和弦几何不变，是第 8 章音乐表征对齐（REPA）首选教师；**失效边界**：二者对精细音素边界均弱于纯语音 WavLM。

<a name="sec-2-3-5"></a>

### 2.3.5 潜空间表征预测（EAT）与音乐自监督表征（MERT / MuQ）

纯语音编码器把声音当成单声部一维时间串，而雨声叠吉他与交响乐是二维时频同时发声的。通用音频编码器因此将梅尔谱切成二维时频块（如 `16×16`），并从重建底层像素跃迁至**在潜空间追赶指数滑动平均（EMA）教师**。让免梯度教师以高动量 $\eta \in (0.99, 0.9999)$ 慢速更新 $\boldsymbol{\theta}_{\mathrm{tea}} \leftarrow \eta\,\boldsymbol{\theta}_{\mathrm{tea}} + (1 - \eta)\,\boldsymbol{\theta}_{\mathrm{stu}}$，能杜绝师生同步坍缩为全零常数输出。

**EAT**（`arXiv:2401.03497`）在此基础上采用**逆块掩码**——不同于随机撒点容易靠相邻可见块插值偷懒，它故意大块涂黑 `80%` 谱图、只留零散几小块可见窗口，再同时用平方误差对齐被遮蔽块的帧级特征与整段音频的句级池化向量：

$$
\mathcal{L}_{\mathrm{EAT}}
= \frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}}
   \left\|\hat{\mathbf{h}}_{t}^{\mathrm{stu}} - \bar{\mathbf{h}}_{t}^{\mathrm{tea}}\right\|_2^2
 + \left\|\hat{\mathbf{g}}^{\mathrm{stu}} - \bar{\mathbf{g}}^{\mathrm{tea}}\right\|_2^2
\tag{2-11}
$$

> **符号速译与 15 秒整数心算**：$\hat{\mathbf{h}}_t^{\mathrm{stu}}, \bar{\mathbf{h}}_t^{\mathrm{tea}} \in \mathbb{R}^{d_a}$ 为学生在掩码块 $t \in \mathcal{M}$ 的预测特征与教师顶 $K_L$ 层平均归一化目标；$\hat{\mathbf{g}}^{\mathrm{stu}}, \bar{\mathbf{g}}^{\mathrm{tea}}$ 为句级全局均值特征（去掉该项会削弱整段音频分类与检索判别力）。若某掩码块误差为 `[2, -1, 0, 1]`（平方和 $4+1+0+1 = \mathbf{6}$）、句级误差为 `[1, 1, 0, 0]`（平方和 **`2`**），合计 $\mathcal{L}_{\mathrm{EAT}} = 6 + 2 = \mathbf{8}$；动量取 $\eta = 0.999$ 时，每步只混入 `0.1%` 新权重，经 `1,000` 步初始权重仍留约 `37%`，起平滑稳压作用。

**音乐自监督（MERT / MuQ）**：语音梅尔标度在高频大幅拉宽频带，会破坏音乐按**每八度 12 半音（频率比 $2^{1/12}$）**对齐的泛音列。**MERT**（`arXiv:2306.00107`）引入“声学 RVQ + 乐理恒定 Q 变换（CQT）”双教师——CQT 按钢琴半音等比切频格，使高低八度同一和弦在谱图上几何同形，成为[第 8 章](08_music-sfx-av-generation.md)音乐流匹配表征对齐（REPA）的首选教师；**MuQ 与 MuQ-MuLan**（`arXiv:2501.01108`）则改用可学习梅尔残差量化（Mel-RVQ）自监督并对齐中英曲风文本。早期二维谱图与对比音频编码器谱系完整索引见 [`ecosystem.html`](../site/ecosystem.html#tab-repos) 与 [HB-01 §5](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-5)。

---

<a name="sec-2-4"></a>

## 2.4 五类跨模态投影适配器与帧率压缩

编码器吐出 `50 Hz` 连续特征 $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$ 后，为什么还必须再过一层跨模态适配器？算一笔 **10 分钟录音（`600 s` + `128` 文本 token）**的主干显存账便一清二楚（32 层、$H_{\mathrm{kv}}=8$、$d_h=128$、BF16，单 token 占 `128 KiB`，同 `E02-16`）：原样送 `50 Hz` 需 `30,000` 步，KV 缓存吃掉 **`3,766 MiB`**；经 `4×` 压缩至 `12.5 Hz` 后缩为 `7,500` 步，自注意力配对直降 **`15.6×`**，KV 缓存压至 **`953.5 MiB`**。

![图97 同一段 10 秒 50 Hz 语音经过五类跨模态适配器的张量形状与输出 token 数对比](../figures/fig97_concept_five_adapters.png)

*图 97 对比同一段 `10 s`、`50 Hz`（`500` 帧、约 25 字）语音经过五类适配器的输出形状：左两列固定 `4×` 压至 `125` 步，中两列逼近文字长度（`30` 与 `~25` 步），最右列外置音频使前缀增量为 `0`。选型本质是在时间精度、显存预算与深层推理间权衡。*

<a name="sec-2-4-1"></a>

### 2.4.1 固定时钟两剑客：帧堆叠 MLP 与严格因果步幅 Conv1D

把 `(B, 500, d_a)` 沿时间缩短 $r$ 倍有两种最直接的做法。第一是**帧堆叠 MLP**（SLAM-ASR `arXiv:2402.08846` 取 $r=5$、Voxtral Realtime 出口取 $r=4$、Ultravox 取 $r=8$）：把连续 $r$ 帧硬拼成 $r d_a$ 维向量，再过两层全连接投到 $d_{\mathrm{llm}}$。例如 4 帧 2 维特征 `(1,2), (3,4), (5,6), (7,8)` 按 $r=2$ 拼接直接变成 2 帧 4 维 `(1,2,3,4), (5,6,7,8)`，步数减半且零数值丢弃。

第二是**步幅一维卷积（Conv1D）**：用宽度 $k$ 的滑窗加权聚合（常取 $k > r$ 如 $k=5, r=4$ 让相邻窗轻度重叠防撕裂辅音），设左填充 $p_L = k-1, p_R = 0$ 即可守住严格因果：

$$
\mathbf{Z}_a^{\mathrm{conv}}[b, t, o]
= b_o + \sum_{c=1}^{d_a}\sum_{u=0}^{k-1} W_{\mathrm{conv}}[o, c, u]\, \mathbf{H}_a^{\mathrm{pad}}[b,\, r t + u,\, c], \qquad
T_a = \left\lfloor \frac{T' + p_L + p_R - k}{r} \right\rfloor + 1
\tag{2-12}
$$

> **符号速译**：$\mathbf{H}_a^{\mathrm{pad}}$ 为按 $(p_L, p_R)$ 补零后的输入特征；$r, k$ 为下采样步长与核宽；$\mathbf{W}_{\mathrm{conv}} \in \mathbb{R}^{d_{\mathrm{llm}}\times d_a \times k}$ 与 $b_o$ 为卷积权重与偏置；输出步数 $T_a$ 等于补零余量除以步长向下取整再加起点 `1`。
>
> **15 秒参数与步数心算（`E02-12`）**：对接 `d_a=1280` 与 8B 主干 `d_llm=4096` 时，`r=4` 帧堆叠 MLP 约 **`37.8M`** 参数（`r=8` 为 `58.7M`），`k=5` 步幅 Conv1D 约 **`26.2M`** 参数。对 `10 s`（$T'=500$）取 $k=5, r=4, p_L=4, p_R=0$，代入式 `(2-12)` 得 $T_a = \lfloor(500+4-5)/4\rfloor + 1 = \mathbf{125}$ 步；流式分块推理时须跨块持久化保存前 $k-1$ 帧环形缓存与步幅相位，句末开启尾帧右补零以防漏掉最后几帧。

<a name="sec-2-4-2"></a>

### 2.4.2 窗口级 Q-Former 交叉注意力重采样

面向长录音摘要，**Q-Former**（借鉴 BLIP-2 `arXiv:2301.12597` 与 Flamingo `arXiv:2204.14198`）像一位拿着 $N_q$ 条固定提问清单的秘书，把音频按窗长 $W$ 切成 $M_w = \lceil T'/W \rceil$ 段（SALMONN `arXiv:2310.13289` 取 $W=17$ 帧即 `0.34 s`），在每窗内用可学习查询 $\mathbf{Q}$ 做交叉注意力提炼摘要再顺序拼回：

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

> **符号速译与 15 秒心算（`E02-13`）**：$\mathbf{H}_a^{(w)} \in \mathbb{R}^{W \times d_a}$ 为第 $w$ 窗音频切片；$\mathbf{Q} \in \mathbb{R}^{N_q \times d_q}$ 为共享查询矩阵；$\mathbf{W}_K, \mathbf{W}_V, \mathbf{W}_O$ 为键值与输出投影（总参仅约 **`5.1M`**）。对 `10 s`、`50 Hz`（`500` 帧）取 $W=17, N_q=1$，压成 $\lceil 500/17 \rceil = \mathbf{30}$ 步（等效 `3.0 Hz`，`E02-13` 中 `102` 帧精确压为 `6` 步）。窗宽超 `0.3 s` 且仅设 `1` 查询时，窗内多音节时间戳会混叠，且长静音仍会产出空窗 token。
>
> **初学者必算：“谁当 Q、谁当 K/V”极简尺寸走查**：无论 Q-Former 还是下文门控交叉注意力，初学者最常把查询 `Q` 与键值 `K/V` 接反。拿 **`10` 个文本词（或 `10` 条查询槽）`(10, d)`** 与 **`300` 帧音频 `(300, d)`** 核对矩阵乘法：
>
> - **正确接法（短文本/查询当 `Q`，长音频当 `K/V`）**：`(10, d)` 乘 `K^T` `(d, 300)` 得打分矩阵 **`(10, 300)`**，再右乘 `V` `(300, d)`，输出稳锁 **`(10, d)`**——每条查询从 `300` 帧声波里淘出所需特征，序列长度牢牢停在 `10` 步；
> - **反接后果（长音频当 `Q`，短文本当 `K/V`）**：`(300, d)` 乘 `(d, 10)` 再乘 `(10, d)`，输出立刻暴涨 **`30×`** 变成 **`(300, d)`**，压缩目标彻底落空。记住口诀：**谁决定输出步数，谁当 `Q`；谁是被检索的音频素材库，谁当 `K` 和 `V`。**

<a name="sec-2-4-3"></a>

### 2.4.3 CIF / C-Former 内容自适应软积分水位

想让模型“遇静音不花 token、遇快语速自动加密”，**连续积分发放 CIF**（`arXiv:1905.11235`）与 **X-LLM C-Former**（`arXiv:2305.04160`）为每帧预测权重 $\alpha_t = \sigma(\mathbf{w}_\alpha^\top\mathbf{h}_t + b_\alpha) \in (0,1)$ 逐帧往水杯注水：未满阈值 $\beta_{\mathrm{cif}}$（常取 `1.0`）就继续蓄水；一旦满杯，把本帧劈成凑满整杯的 $\alpha_{t,1}$ 与溢出结转下杯的 $\alpha_{t,2}$，发出加权平均特征 $\mathbf{z}_j$ 并严格满足总量守恒 $\tilde{L}\,\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=0}^{T'-1}\alpha_t$：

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

> **符号速译**：$\mathbf{h}_t \in \mathbb{R}^{d_a}$ 为帧特征，$a, \mathbf{c}$ 为累积水位与特征累加器（初值皆零），$\mathbf{W}_p \in \mathbb{R}^{d_{\mathrm{llm}}\times d_a}$ 为输出投影（约 `5.2M` 参），$\tilde{L} = \lfloor(\sum \alpha_t)/\beta_{\mathrm{cif}}\rfloor$ 为发放总数，$a_{\mathrm{rem}}$ 为句末残余水位。训练期附加数量损失 $|\sum \alpha_t - L_{\mathrm{target}}|$ 把 `10 s`、25 字语音压至约 `25` 步。
>
> **15 秒 6 帧水位心算**（以 `10` 为满杯刻度便于整数口算，对应 $\beta_{\mathrm{cif}}=1.0$ 放大 `10×`）：6 帧权重依次为 `[1, 4, 7, 1, 5, 5]`（对应图 2-SVG 比例，总和 `23`）：前两帧蓄到 `1 + 4 = 5`；第 2 帧加 `7` 达 **`12 ≥ 10`**，劈出 `5` 凑满发 $\mathbf{z}_1$、溢出 **`2`** 结转；第 3 帧停顿加 `1` 到 `3`；第 4 帧加 `5` 到 `8`；第 5 帧加 `5` 达 **`13 ≥ 10`**，发 $\mathbf{z}_2$、残余 **`3`**。核验守恒：`2 × 10 + 3 = 23` 丝毫不差。

![图 2-SVG CIF 软积分水位与多级帧率压缩链](../figures/svg/svg_ch02_cif_waterlevel.svg)

*图 2-SVG 上栏把 `10 s` 语音从 `160,000` 点压缩至 `50 Hz` 后分叉对照固定步幅（`125` 步）与 CIF 软积分（跳静音压至 `~25` 步）；下栏逐帧展示 `t=2` 与 `t=5` 越过满杯红线发放并结转溢出的守恒过程。*

<a name="sec-2-4-4"></a>

### 2.4.4 门控交叉注意力与 10 分钟音频 KV 显存总账

面对数十分钟长音频，**Audio Flamingo 1 / 2**（`arXiv:2402.01831`、`2503.03983`）把音频特征 $\mathbf{Z}_a$ 留在文本自注意力之外，仅在交错层经标量门控 $\tanh(\gamma_l)$ 注入文本隐状态 $\mathbf{X}_{\mathrm{txt}}^{(l)}$——零初始化 $\gamma_l = 0$ 使 $\tanh(0)=0$ 保证冷启动恒等，且把注入幅度限死在 $(-1, 1)$ 防止冲垮冻结主干：

$$
\mathbf{Y}_{\mathrm{txt}}^{(l)}
= \mathbf{X}_{\mathrm{txt}}^{(l)}
+ \tanh(\gamma_l)\,
  \operatorname{Softmax}\!\left(\frac{\left(\mathbf{X}_{\mathrm{txt}}^{(l)}\mathbf{W}_Q\right)\left(\mathbf{Z}_a\mathbf{W}_K\right)^\top}{\sqrt{d_k}}\right)
  \left(\mathbf{Z}_a\mathbf{W}_V\right)\mathbf{W}_O
\tag{2-15}
$$

> **符号速译**：$\mathbf{X}_{\mathrm{txt}}^{(l)}, \mathbf{Y}_{\mathrm{txt}}^{(l)} \in \mathbb{R}^{B \times L_{\mathrm{txt}} \times d_{\mathrm{llm}}}$ 为注入前后文本隐状态，$\mathbf{Z}_a$ 为外置音频上下文，四组投影矩阵共约 `67.1M` 参数（`E02-15` 核验 $\gamma=0$ 零偏移、$\gamma=0.8$ 时 $\tanh(0.8)\approx 0.66$）。

外置模式能在 10 分钟音频上省出惊人算力的数学真相很简单：把前缀拼接配对数 $(L_{\mathrm{txt}} + T_a)^2 = L_{\mathrm{txt}}^2 + 2L_{\mathrm{txt}}T_a + T_a^2$ 展开后，外置交叉注意力直接砍掉了最沉重的音频自平方项 **$T_a^2$**（仅剩 $L_{\mathrm{txt}}^2 + L_{\mathrm{txt}}T_a$）。而对前缀拼接模式，压缩 $r$ 倍直接换来线性 $r\times$ 显存节省与平方 $r^2\times$ 算力节省：

$$
\frac{\mathrm{KV}_{\mathrm{raw}}}{\mathrm{KV}_{r}}
= \frac{T' + L_{\mathrm{txt}}}{T'/r + L_{\mathrm{txt}}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r, \qquad
\frac{C_{\mathrm{raw}}}{C_{r}}
= \frac{(T' + L_{\mathrm{txt}})^2}{(T'/r + L_{\mathrm{txt}})^2} \xrightarrow{T' \gg L_{\mathrm{txt}}} r^2
\tag{2-16}
$$

> **符号速译**：$C_{\mathrm{raw}}, C_r$ 为原 `50 Hz` 与压缩 $r$ 倍前缀的单层自注意力配对数，$\mathrm{KV}_{\mathrm{raw}}/\mathrm{KV}_r$ 为主干自注意力 KV 缓存比值。外置模式把主干自注意力 KV 锁死在 $L_{\mathrm{txt}}$，但须另算静态外置音频 KV（例如 32 层插 8 层交叉注意力时，`7,500` 音频帧额外常驻 `234.4 MiB`）。

下表为 **10 分钟录音（`600 s`、`50 Hz`、$L_{\mathrm{txt}}=128$、单 token `128 KiB`）**的五类适配器全口径算力与显存总账（`E02-16`）：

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

*图 12 给出每分钟前缀 token 数与平方算力节省倍率（`4×` 省 `16×`、`8×` 省 `64×`、窗口 Q-Former 省 `278×`）。但注意 **Audio Flamingo 3**（`arXiv:2507.08128`）最终放弃外置交叉注意力、回归朴素 MLP 前缀，因为外置音频无法在 LLM 全部深层里与文本做多跳交替推理（见[第 7 章](07_audio-understanding-reasoning.md)）。*

![图 2-ARCH-2：听觉前端到 LLM 投影器架构对照（AuT / SALMONN / Voxtral / SLAM-ASR）](../figures/svg/svg_arch_ch02_aut_salmonn_adapters.svg)

*图 2-ARCH-2 将前端下采样与五类投影器连成三条完整工业管线，一并标出 10 分钟音频进入大语言模型后的前缀步数与 KV 显存账本。*

#### 三大代表工业管线整机对照（AuT / SALMONN / Voxtral + SLAM-ASR）

- **Qwen-Omni AuT（入口原生直压路线）**：输入 `100 Hz` 128 维动态梅尔窗（按实长切窗去 `30 s` 补零），在编码器入口直接由 3 级 `Conv2D` 完成 `8×` 压缩至 `12.5 Hz`（波形视野 `165 ms`、卷积前瞻 `70 ms`；4 级可压至 `6.25 Hz`），经分块 Transformer 与轻量投影后输出 LLM 前缀。10 分钟音频仅占 `7,500` 步与 `953.5 MiB` 主干 KV（`6.25 Hz` 再减半至 `484.8 MiB`）；**失效边界**：入口固定时钟降采仍对长静音计步，且流式需保留分块前瞻。
- **SALMONN 双编码器（语音+声景双路拼接 + Q-Former）**：并联 Whisper `50 Hz` 语义特征与 BEATs 通用声景特征帧级拼接，再用 `W=17` 帧（`0.34 s`）窗级单查询 Q-Former 压缩 `17×` 至约 `3.0 Hz`，把 10 分钟录音压至 `1,765` 步与 `236.6 MiB` KV（算力降 `253×`）；**失效边界**：窗宽超过 `0.3 s` 易混叠音节时间戳，且长静音照常占窗。
- **Voxtral Realtime + SLAM-ASR 谱系（零前瞻因果与出口投影）**：Voxtral 用 2 层严格因果 Stem 压到 `50 Hz` 并接 32 层 `15 s` 因果滑窗注意力（前瞻恒为 `0 ms`），出口用 `r=4` 帧堆叠 MLP 压成 `12.5 Hz` 对齐 LLM；同图右侧收束了 SLAM-ASR 代表的五类投影器选型权衡——前缀压缩 $r$ 倍换来线性 $r\times$ 显存与平方 $r^2\times$ 算力节省，但外置门控 XATTN 削弱深层多跳推理，Q-Former/CIF 过度压缩会损伤时间定位。

![图13 主流语音与通用音频编码器的原生主干帧率与投影进入大语言模型的最终接口速率对照](../figures/fig13_ch02_audio_encoder_rates.png)

*图 13 显示主流实时接口帧率正高度收敛于 `12.5 Hz`（`80 ms` 绿带），而 Ultravox 与 Qwen3.5-Omni 进一步下探 `6.25 Hz` 以压缩超长上下文成本（代价是 `160 ms` 单步缓冲）；全模态音画跨速率时间轴对齐（TMRoPE）归口[第 6 章 §6.3](06_multistream-omni-architectures.md#sec-6-3)。*

<a id="omni-mini-1b"></a>

> **Omni-Mini 贯通站 1b / 9（Day 3 · 前端感受野与降采样）**：承接[第 0 章站 1a](00_math-foundations.md#omni-mini-1a)，运行 `.venv/bin/python scripts/omni_lab.py run E02-05` 并在 `codes/chapters/ch02/student/stubs.py` 补全 `todo_e02_01_empty_mel_bands` 与 `todo_e02_05_conv_rf_and_waveform_span`。下一站前往[第 3 章站 2](03_neural-codecs-tokenizers.md#omni-mini-2)构建离散音频码本。

---

<a name="sec-2-5"></a>

## 2.5 失效边界总账、工程选型与配套练习

<a name="sec-2-5-1"></a>

### 2.5.1 本章核心机制失效边界总账

| 机制模块 | 一句话可证伪失效边界 | 工程排查 / 补救 |
|---|---|---|
| **梅尔标度与空带** | 混用 HTK 与 Slaney 使白噪声高低频均值比偏移 `6.5×`（`+8.1 dB`）；`128-Mel` 配 `N_fft=400` 产出 4 个 HTK 死通道 | 训练推理锁定同套映射，128-Mel 零填充至 `N_fft=1024` |
| **伪因果流式卷积** | 残留任意一层居中卷积或 1 帧未来注意力，改未来输入即在历史帧测出非零漂移 | 全链左填 $p_L=(k-1)d$，跨块持久化环形缓存与步幅相位 |
| **纯语音 SSL 域外失聪** | 一维单人语音 SSL（WavLM）在多声部音乐与复合声景上存在结构上限 | 并联 OpenBEATs / EAT / MERT·MuQ 或采用多域原生 AuT |
| **盲目抽取 SSL 顶层** | 顶层因紧挨掩码重构头易发生音素纯度回落（图 11 第 8 层 `89.2%` → 第 12 层 `40.6%`） | 验证集逐层探测，或接入式 `(2-10)` 可学习层融合（配 `LayerNorm`） |
| **Q-Former / CIF 越界** | 单窗 `>0.3 s` 单查询混叠音节时间戳；无约束 CIF 在长静音下微小正偏置累加触发幽灵 token | 实时交互用固定时钟 MLP/Conv；CIF 叠加 VAD 静音门控与长度上限 |

<a name="sec-2-5-2"></a>

### 2.5.2 五类场景搭配选型矩阵

| 目标应用场景 | 推荐前端与编码器 | 推荐适配器与接口帧率 | 跨章衔接 |
|---|---|---|---|
| **高精多语 ASR / LLM-ASR** | Whisper-v3-turbo / SenseVoice / NVIDIA NEST | Frame-Stack MLP (`r=4` 或 `5`) / LFR（`10–16.7 Hz`） | 解码见[第 4 章](04_asr-translation-speaker.md) |
| **通用声景与音乐理解** | Qwen3/3.5-Omni AuT 或 Whisper + OpenBEATs / MERT·MuQ | 轻量 MLP / 步幅 Conv（长音频配 Q-Former，`3–12.5 Hz`） | 音乐生成见[第 8 章](08_music-sfx-av-generation.md) |
| **低延迟流式与全双工** | Voxtral Realtime 因果编码器 / 因果 FastConformer | `4×` 帧拼接 MLP / 严格因果步幅 Conv1D（`12.5 Hz`） | 全双工见[第 9～10 章](09_full-duplex-dialogue.md) |
| **超长录音（10 min～数小时）** | Qwen3.5/3.8-Omni AuT (`6.25 Hz`) / 滑窗分块前端 | 高倍率 MLP (`r=8`) / Window Q-Former / XATTN（`2.9–6.25 Hz`） | 服务优化见[第 14 章](14_streaming-serving-edge.md) |
| **离散 Codec 语义教师** | 冻结 WavLM / w2v-BERT 2.0 / SenseVoice | 式 `(2-10)` 层融合或验证集精选中间层（`25–50 Hz`） | 语义蒸馏见[第 3 章](03_neural-codecs-tokenizers.md) |

> **接力棒 → 第 3 章**：到这里，我们已经把 `16 kHz` 原始声波无痛压成了 `12.5 Hz` 或 `6.25 Hz` 的连续向量序列，让大语言模型终于“听得懂、装得下”。但连续编码器是一条单行道——它只能把声音送进大脑，却没法让大脑把学到的声学概念倒回成清晰的真实波形。下一章[第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器](03_neural-codecs-tokenizers.md)将补齐逆向回声的另一半拼图：如何把连续潜特征稳定量化成离散整数编号，并在不到 `100 ms` 内无咔哒地还原为高保真人声。

### 配套动手微玩具与独立习题册（E02-01 ～ E02-16，共 16 题）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **16 道零 GPU 分阶练习（E02-01 ～ E02-16）**收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy01`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 01`，亲耳对比“混叠怪音与 STFT 4 ms / 128 ms 测不准拖尾”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **打开本章完整习题与分步解析**：[第 2 章 · 听觉前端、自监督编码器与跨模态投影 · 配套习题册（16 题）](../exercises/ex02_acoustic-frontends-ssl.md)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E02-01` 或 `check ch02`

## 原始资料与延伸阅读

1. **时频前端与正则**：Slaney, M. (1998), *Auditory Toolbox*; Park, D. S. et al. (2019), *SpecAugment* ([arXiv:1904.08779](https://arxiv.org/abs/1904.08779))。
2. **语音自监督与层级探测**：Baevski, A. et al. (2020), *wav2vec 2.0* ([arXiv:2006.11477](https://arxiv.org/abs/2006.11477)); Yang, S.-W. et al. (2021), *SUPERB* ([arXiv:2105.01051](https://arxiv.org/abs/2105.01051)); Hsu, W.-N. et al. (2021), *HuBERT* ([arXiv:2106.07447](https://arxiv.org/abs/2106.07447)); Pasad, A. et al. (2021/2022), *Layer-wise Analysis of SSL Speech Models* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); Chen, S. et al. (2022), *WavLM* ([arXiv:2110.13900](https://arxiv.org/abs/2110.13900)); Chiu, C.-C. et al. (2022), *BEST-RQ* ([arXiv:2202.01855](https://arxiv.org/abs/2202.01855)); Huang, H. et al. / NVIDIA (2024), *NEST* ([arXiv:2408.13106](https://arxiv.org/abs/2408.13106))。
3. **大规模弱监督与全模态前端**：Whisper ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); FastConformer ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); SenseVoice ([arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); Qwen3/3.5/3.8-Omni ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765), [arXiv:2604.15804](https://arxiv.org/abs/2604.15804), [arXiv:2609.25611](https://arxiv.org/abs/2609.25611)); Voxtral Realtime ([arXiv:2602.11298](https://arxiv.org/abs/2602.11298))。
4. **通用音频与音乐表征**：OpenBEATs ([arXiv:2507.14129](https://arxiv.org/abs/2507.14129)); MERT ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); EAT ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); MuQ & MuQ-MuLan ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108))。
5. **五类跨模态适配器**：CIF ([arXiv:1905.11235](https://arxiv.org/abs/1905.11235)); Flamingo ([arXiv:2204.14198](https://arxiv.org/abs/2204.14198)); BLIP-2 ([arXiv:2301.12597](https://arxiv.org/abs/2301.12597)); X-LLM ([arXiv:2305.04160](https://arxiv.org/abs/2305.04160)); SALMONN ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); SLAM-ASR ([arXiv:2402.08846](https://arxiv.org/abs/2402.08846)); Audio Flamingo 1–3 ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128))。
