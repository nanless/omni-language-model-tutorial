# 第 2 章 · 听觉前端、自监督编码器与跨模态投影

🌐 **简体中文** ｜ [English](../chapters_en/02_acoustic-frontends-ssl.md)

> **前置知识建议**：读本章前，建议先熟悉第 0 章的离散采样、短时傅里叶变换（STFT）、恒定重叠相加条件（COLA）、一维卷积感受野与缩放点积注意力。端到端语音识别（CTC / RNN-T）的微调与解码均归口第 5 章。

第 1 章揭示了语音进入大语言模型时面对的**速率鸿沟**：每秒 $16{,}000$ 个采样点的连续声波，远远长于大语言模型的上下文承受极限。本章围绕连续听觉前端，回答三个递进问题：时频前端如何把声波压成 $100\ \mathrm{Hz}$ 对数梅尔谱并保留物理线索；卷积前端与自监督编码器如何在 $50\ \mathrm{Hz}$ 至 $12.5\ \mathrm{Hz}$ 提取语音语义并守住流式因果底线；五类跨模态适配器如何把音频压进大模型算力预算。

> **贯穿全章的唯一追踪样本**：从本节一直到 §2.4 末尾，我们始终追踪同一段 **$10\ \mathrm{s}$、$16\ \mathrm{kHz}$ 单声道语音**（共约 25 个汉字，形状 `(B, 160000)`；按每秒折算为 `(B, 16000)`）。你可以随时观察它在每一级如何“瘦身”：
> `波形 (B, 160000)` $\xrightarrow{\mathrm{STFT}}$ `(B, 201, 1000)` $\xrightarrow{\mathrm{Log\text{-}Mel}}$ `(B, 80, 1000)` →（轴转置 + 编码器）→ `(B, 500, d_a)` →（适配器）→ `(B, 125, d_llm)`。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| HTK/Slaney 梅尔滤波器组、空带陷阱与 MFCC（[§2.1](#sec-2-1)） | 式 (2-1) ～ 式 (2-11) | 图 95、图 9 | [`E02-01`](#e02-01) ～ [`E02-04`](#e02-04) |
| 二维步幅卷积下采样链与波形感受野映射（[§2.2](#sec-2-2)） | 式 (2-12) ～ 式 (2-18) | 图 10 | [`E02-05`](#e02-05) ～ [`E02-08`](#e02-08) |
| 自监督语音与通用音频编码器（HuBERT/WavLM/BEATs，[§2.3](#sec-2-3)） | 式 (2-19) ～ 式 (2-25) | 图 96、图 11 | [`E02-09`](#e02-09) ～ [`E02-11`](#e02-11) |
| 五类跨模态投影适配器、CIF 激发与 KV 显存账本（[§2.4](#sec-2-4)） | 式 (2-26) ～ 式 (2-34) | 图 97、图 12、图 13 | [`E02-12`](#e02-12) ～ [`E02-16`](#e02-16) |

---

<a name="sec-2-1"></a>

## 2.1 从声波到对数梅尔谱：HTK/Slaney 标度、MFCC 与物理信息保留

即使在端到端神经网络主导听觉建模的今天，经典数字信号处理前端依然承担两项不可替代的职责。其一，它是 Whisper、SenseVoice、FastConformer、Qwen3-Omni 音频 Transformer（AuT）与 Voxtral 等工业编码器的直接输入；其二，它构成了第 3 章神经音频编解码器多分辨率频谱重建损失的物理度量标尺。

![图95 从原始 10 秒 16 kHz 声波到全模态大语言模型序列流的六步张量形状与速率压缩链](../figures/fig95_concept_waveform_to_llm_chain.png)

**三步读懂图 95**：

1. **顺着顶部速率标签看压缩**：一段 $10\ \mathrm{s}$、$16\ \mathrm{kHz}$、16-bit（`256 kbps`）的波形包含 $160{,}000$ 个采样点，经 STFT 压至 $1{,}000$ 帧（$100\ \mathrm{Hz}$，$160\times$），再经编码器与 $4\times$ 跨模态投影降至 $125$ 步（$12.5\ \mathrm{Hz}$），总压缩比高达 **$1{,}280\times$**，自注意力二次计算量直降 **$1.64 \times 10^6$ 倍**。
2. **盯紧白框里的张量形状与轴序转置陷阱**：第 2 框 STFT `(B, 201, 1000)` 与第 3 框 Log-Mel `(B, 80, 1000)` 遵循音频工程惯例 `(B, 频率 F, 时间 T)`；进入第 4 框音频编码器 `(B, 500, d_a)` 时，**频率与时间轴悄然转置为 Transformer 惯例 `(B, 时间 T, 通道 D)`**。写代码漏掉这次转置，是新手最高频的维度报错来源。
3. **区分“无损整理”与“有损丢弃”**：第 1 框到第 2 框保留了完整复数幅度与相位，几乎零损耗；第 2 框到第 3 框丢弃相位并合并频带，才开始引入不可逆信息压缩。

<a name="sec-2-1-1"></a>

### 2.1.1 STFT 复谱、时频测不准与 WOLA 重建基准

**从 2 帧具体切法建立直觉**。先不急着看求和公式：人类说话时，口腔与声道在 $20\text{–}30\ \mathrm{ms}$ 内近似保持静止，超过这个时间就会滑向下一个音素。短时傅里叶变换（STFT）的做法非常朴素——拿一把宽 $25\ \mathrm{ms}$ 的“滑窗”（在 $16\ \mathrm{kHz}$ 下正好是 $N_{\mathrm{win}} = 400$ 个采样点），每次向右滑动 $10\ \mathrm{ms}$（帧移 $H = 160$ 个采样点）切片做频谱分析：

- 第 $0$ 帧截取 `x[0:400]`，第 $1$ 帧截取 `x[160:560]`，相邻两帧共享中间 $400 - 160 = 240$ 个采样点（重叠率 $60\%$），平滑衔接防止切帧边界出现突变。
- 每切出 $400$ 个实数采样点，做 $N_{\mathrm{fft}} = 400$ 点傅里叶变换后，由于实信号正负频率共轭对称，只需保留非负频率即可，因此恰好得到 $N_{\mathrm{fft}}/2 + 1 = 201$ 个频点——含 $0\ \mathrm{Hz}$ 直流、$199$ 个内部频点与 $8{,}000\ \mathrm{Hz}$ 奈奎斯特频点。
- 每个复数频点包含**幅度**与**相位**：可以把幅度想成“乐谱上每个音高敲得有多响”，把相位想成“这些正弦波在窗口内精确从第几毫秒开始起振”。

把上述切窗与投影写成数学式，记单通道离散波形为 $x[n]$，采样率为 $f_s$，周期 Hann 窗 $w[n] = 0.5 - 0.5\cos(2\pi n / N_{\mathrm{win}})$ 的窗长为 $N_{\mathrm{win}}$，帧移为 $H$，离散傅里叶点数为 $N_{\mathrm{fft}} \ge N_{\mathrm{win}}$。第 $\ell$ 帧、第 $k$ 个频率箱的复谱定义为：

$$
X[k, \ell] = \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w[n]\, \exp\!\left(-\mathrm{j}\frac{2\pi k n}{N_{\mathrm{fft}}}\right), \qquad k \in \{0, 1, \dots, N_{\mathrm{fft}}/2\}
\tag{2-1}
$$

非负频率箱总数 $N_{\mathrm{bins}} = N_{\mathrm{fft}}/2 + 1$，相邻频率箱间隔为 $\Delta f = f_s / N_{\mathrm{fft}}$。在 $f_s = 16{,}000\ \mathrm{Hz}$ 下，增大 $N_{\mathrm{fft}}$ 会让频率刻度变细：$256$ 点对应 $\Delta f = 62.50\ \mathrm{Hz}$，$512$ 点对应 $31.25\ \mathrm{Hz}$，$1024$ 点对应 $15.62\ \mathrm{Hz}$。但窗长越宽，短促清塞音爆发（如 `/p/、/t/、/k/` 仅约 $10\ \mathrm{ms}$）在时间轴上越容易被抹糊，这就是**时频测不准权衡**。

在经典 $N_{\mathrm{win}} = N_{\mathrm{fft}} = 400$（$25\ \mathrm{ms}$）、$H = 160$（$10\ \mathrm{ms}$）下，对 $16\ \mathrm{kHz}$ 语音调用第 0 章 `stft_1d` 与平方窗逆变换 `istft_1d`，内部区域按**加权重叠相加（WOLA）**逐点归一化完成重建。`E02-02` 实测内部最大重建误差仅 $3.33 \times 10^{-16}$（双精度机器零），证明 **STFT 复谱本身无损**，真正造成不可逆压缩的是下一步丢弃相位与合并梅尔频带。

周期 Hann 窗在 $50\%$ 重叠（$H = N_{\mathrm{win}}/2$）时满足严格线性 COLA，即 $\sum_\ell w[n - \ell H] \equiv 1$；本仓库取 $H = 160 = 0.4 N_{\mathrm{win}}$（即 $60\%$ 重叠），$\sum_\ell w[n - \ell H]$ 与 $\sum_\ell w^2[n - \ell H]$ 都不恒定，并不满足 COLA。`istft_1d` 仍能精确还原，靠的是逐点除以实际的 $\sum_\ell w^2[n - \ell H]$，即 WOLA 归一化，而非 COLA。

<a name="sec-2-1-2"></a>

### 2.1.2 HTK 标度与 Slaney 标度：频率映射与白噪声频带倾斜

**从人耳耳蜗与 5 频点微手算建立直觉**。人耳耳蜗基底膜呈对数感知特性：你很容易听出 $200\ \mathrm{Hz}$ 与 $300\ \mathrm{Hz}$ 音高不同，却几乎分辨不出 $6{,}000\ \mathrm{Hz}$ 与 $6{,}100\ \mathrm{Hz}$ 的差别。梅尔滤波器组顺应这一生理结构，在低频排布窄而密的三角形滤网，在高频排布宽而疏的三角形滤网，把 $201$ 个线性频点压缩成 $80$ 或 $128$ 个梅尔通道。

先手算一个极小例子，就能秒懂为什么工程界两大标准（**HTK / Kaldi** 与 **Slaney / librosa**）一旦混用就会酿成严重事故。假设输入是一段所有频点功率恒为 $1.0$ 的平坦白噪声，观察一低一高两个三角形滤波器：

- **低频窄三角**（覆盖 $3$ 个频点，权重为 $[0.5, 1.0, 0.5]$）：加权求和得输出功率 $0.5 + 1.0 + 0.5 = 2.0$。
- **高频宽三角**（底宽拉大至低频的 $5$ 倍，覆盖 $15$ 个频点，峰高仍为 $1.0$）：三角形面积约等于“底 $\times$ 高 $/ 2$”，权重和直接膨胀至约 $8.0$！
- **两种归一化路线的分歧**：**HTK 等峰高**让所有三角顶高恒为 $1$，导致白噪声高频输出被白白放大数倍；**Slaney 等面积**给每个三角乘以 $2 / (f_{b+2} - f_b)$，把高频三角的峰高压低，恰好抵消宽度拉长，让白噪声在所有通道保持平坦输出！

再核对两套标度在锚点 $f = 1{,}000\ \mathrm{Hz}$ 处的数值量纲：在 HTK 标度下，$\log_{10}(1 + 1000/700) \approx 0.385351$，乘以 $2595$ 得 $m_{\mathrm{HTK}}(1000) \approx 999.986\ \mathrm{mel}$；在 Slaney 标度下，$1{,}000\ \mathrm{Hz}$ 正好位于线性段与对数段的衔接拐点，$m_{\mathrm{Slaney}}(1000) = 3 \times 1000 / 200 = 15.0\ \mathrm{mel}$。两套刻度量纲完全不同。

下面给出两套标度的完整定义。HTK 标度在全频段采用统一对数曲线：

$$
m_{\mathrm{HTK}}(f) = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \qquad f_{\mathrm{HTK}}(m) = 700\left(10^{m / 2595} - 1\right)
\tag{2-2}
$$

Slaney 标度在 $f_{\mathrm{sp}} = 1{,}000\ \mathrm{Hz}$ 以下采用步长 $200/3\ \mathrm{Hz/mel}$ 的严格线性映射，在 $1{,}000\ \mathrm{Hz}$ 以上切换为对数映射，使每增加 $27$ 个梅尔刻度频率乘以 $6.4$ 倍：

$$
m_{\mathrm{Slaney}}(f) =
\begin{cases}
\dfrac{3 f}{200}, & 0 \le f < 1000\ \mathrm{Hz}, \\[8pt]
15 + \dfrac{27}{\ln(6.4)}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}
\end{cases}
\tag{2-3}
$$

在分段拐点 $f = 1{,}000\ \mathrm{Hz}$ 检验连续性与斜率：左极限为 $3 \times 1000 / 200 = 15.0$，右极限为 $15 + 0 = 15.0$，函数严格连续；左导数 $3/200 = 0.01500\ \mathrm{mel/Hz}$，右导数 $27 / (1000\ln 6.4) \approx 0.01455\ \mathrm{mel/Hz}$，斜率仅差 $3\%$，过渡平滑。

设第 $b$ 个三角形滤波器的左端、中心与右端频率分别为 $(f_b, f_{b+1}, f_{b+2})$，原始单位峰值三角形权重为 $T_b(f) = \max\!\left(0,\; \min\!\left(\frac{f - f_b}{f_{b+1} - f_b},\; \frac{f_{b+2} - f}{f_{b+2} - f_{b+1}}\right)\right)$。

记梅尔滤波器组矩阵为 $\mathbf{W}_{\mathrm{mel}}$、对数梅尔谱为 $\mathbf{M}_{\mathrm{mel}}$。HTK 保留单位峰值高度 $1$，而 Slaney（`librosa` 与 Whisper 默认）乘以宽度倒数因子使每个三角形面积恒为 $1$：

$$
W_{\mathrm{HTK}}[b, k] = T_b(f_k), \qquad W_{\mathrm{Slaney}}[b, k] = \frac{2}{f_{b+2} - f_b}\, T_b(f_k)
\tag{2-4}
$$

运行本章代码核 `stft_mel.py` 的 `compare_htk_slaney(16000, 512, 80)` 可直接复现下述 $80$ 通道经典对照表章末练习 `E02-01` 会进一步检验：升至 $128$ 通道后，HTK 与 Slaney 在短 FFT 点数下各留下多少低频空带。：

| 对比维度（16 kHz, $N_{\mathrm{fft}}=512$, 80 通道） | HTK（等峰高） | Slaney（等面积） | 工程含义 |
|---|---|---|---|
| $1000\ \mathrm{Hz}$ 对应梅尔值 | $999.986\ \mathrm{mel}$ | $15.000\ \mathrm{mel}$ | 刻度量纲不可互通 |
| $1000\ \mathrm{Hz}$ 以下滤波器个数 | $28$ 个（$35.0\%$） | $26$ 个（$32.5\%$） | 低频共振峰密度相近 |
| 白噪声最高 $1/4$ vs 最低 $1/4$ 频带均值比 | **$6.515\times$**（$+8.1\ \mathrm{dB}$） | **$1.005\times$**（$0.0\ \mathrm{dB}$） | HTK 高频大幅抬升，Slaney 能量平坦 |
| 代表性主流上游系统 | Kaldi、Torchaudio 默认 Fbank | librosa 默认、Whisper 前端 | 训练与推理预处理须一致 |

![图9 HTK 与 Slaney 梅尔频率映射曲线及 40 通道等峰高对等面积归一化的白噪声高频增益偏差](../figures/fig09_ch02_htk_vs_slaney_mel.png)

**三步读懂图 9**：

1. **先看左图 (a) 排除错觉**：HTK 蓝线与 Slaney 红虚线在归一化到 $[0, 1]$ 后走势几乎贴合，仅在绿色竖线标出的 $1.0\ \mathrm{kHz}$ 分段拐点附近微有差异，说明两者的主要分歧**不在频率排布，而在滤波器归一化**。
2. **再看右图 (b) 定位高频陷阱**：图 9(b) 绘制了 $40$ 通道梅尔组（索引 $m = 0 \sim 39$）相对第 $0$ 通道的白噪声增益。Slaney 红虚线紧贴 $0\ \mathrm{dB}$ 理想平坦基线，而 HTK 蓝线一路单调爬升，在最高端通道超过 **$+10\ \mathrm{dB}$**。
3. **打通两个口径**：图 9(b) 对比的是“最顶端单通道 vs 第 $0$ 通道”（$> 10\ \mathrm{dB}$），而上表对比的是 $80$ 通道“最高四分之一频带均值 vs 最低四分之一频带均值”（$6.515\times$ 即 $+8.1\ \mathrm{dB}$）。两者测的是同一个高频宽三角能量抬升效应。

随后对梅尔滤波器组聚合后的功率谱施加对数压缩，模拟人耳响度感知的韦伯–费希纳对数律，并用底噪截断 $\epsilon > 0$（典型取值 $10^{-10}$）防止纯静音帧取对数产生负无穷：

$$
M_{\mathrm{mel}}[b, \ell] = \ln\!\left(\max\!\left(\sum_{k=0}^{N_{\mathrm{fft}}/2} W_{\mathrm{mel}}[b, k]\, |X[k, \ell]|^2,\; \epsilon\right)\right), \qquad b \in \{0, \dots, K_{\mathrm{mel}} - 1\}
\tag{2-5}
$$

现代音频模型中，$K_{\mathrm{mel}}$ 形成两档事实标准：$80$ 通道（Whisper v1/v2、SenseVoice、FastConformer、Phi-4-Multimodal）与 $128$ 通道（Whisper-large-v3/v3-turbo、Qwen3-Omni AuT、Audio-MAE、Voxtral）。升至 $128$ 通道能更细腻地刻画音乐泛音与高频擦音，仅增加轻量矩阵乘，不改变 $100\ \mathrm{Hz}$ 时间帧率。

> **一句话可证伪失效边界**：若推理阶段误把 Slaney 面积归一化特征输入以 HTK 等峰高特征预训练的编码器（或反之），白噪声高低频均值比会偏移约 $6.5$ 倍（$+8.1\ \mathrm{dB}$），无需改动任何模型权重即可观察到词错误率显著恶化。

<a name="sec-2-1-3"></a>

### 2.1.3 正交 DCT-II、39 维 MFCC 去相关与深度编码器的输入转向

**先懂“倒谱（Cepstrum）”的源–滤波器直觉**。初学者常困惑：好好的对数梅尔谱，为什么还要再做一次离散余弦变换（DCT-II）并且只取前 $13$ 维？根据语音发声的源–滤波器模型，我们听到的语音幅度谱是两样东西的乘积：

- **声带周期脉冲**（决定说话人音高 $f_0$，在频谱上表现为密集起伏的细锯齿）$\times$ **声道共振腔包络**（决定元音音色 `/a/、/i/、/u/`，在频谱上表现为平缓起伏的大波浪）。
- **取对数把声带细锯齿 $E_{\mathrm{src}}$ 与声道大包络 $H_{\mathrm{env}}$ 的乘法变成加法**：$\log(E_{\mathrm{src}} \cdot H_{\mathrm{env}}) = \log E_{\mathrm{src}} + \log H_{\mathrm{env}}$。
- **沿频率轴再做一次余弦变换（DCT-II）**：就像对“频谱的形状”再测一次波动快慢——变化平缓的声道大包络集中在低阶前 $13$ 个系数，变化急促的声带细锯齿被推到高阶系数。截留前 $13$ 维，就同时实现了**频带去相关**与**剥离音高、提取声道共振峰**！

此外，相邻梅尔三角窗在频率轴上重叠高达 $50\%$，相邻通道高度相关。传统高斯混合模型（GMM-HMM）常假设协方差矩阵为对角阵，因此必须用正交 DCT-II 将相关频带旋转为近似不相关的倒谱系数（MFCC）。

设单帧对数梅尔向量为 $\mathbf{m}_\ell = M_{\mathrm{mel}}[:, \ell] \in \mathbb{R}^{K_{\mathrm{mel}}}$。正交归一化的第二类离散余弦变换矩阵 $\mathbf{C} \in \mathbb{R}^{N_{\mathrm{mfcc}} \times K_{\mathrm{mel}}}$ 及其静态倒谱输出 $\mathbf{c}_\ell$ 定义为：

$$
C[c, b] = \alpha_c \cos\!\left(\frac{\pi c (2b + 1)}{2 K_{\mathrm{mel}}}\right), \qquad
\alpha_c =
\begin{cases}
\sqrt{1 / K_{\mathrm{mel}}}, & c = 0, \\
\sqrt{2 / K_{\mathrm{mel}}}, & c \ge 1,
\end{cases}
\qquad \mathbf{c}_\ell = \mathbf{C}\mathbf{m}_\ell
\tag{2-6}
$$

保留全部系数 $N_{\mathrm{mfcc}} = K_{\mathrm{mel}}$ 时，正交恒等式 $\mathbf{C}\mathbf{C}^\top = \mathbf{C}^\top \mathbf{C} = \mathbf{I}$ 严格成立（`E02-03` 中 $40 \times 40$ 矩阵正交误差仅 $5.06 \times 10^{-15}$）。截取前 $13$ 维静态倒谱后，再沿时间轴以 $5$ 帧窗口（半径 $W_\Delta = 2$，边缘复制填充）计算一阶动态速度 $\Delta \mathbf{c}_\ell$ 与二阶加速度 $\Delta^2 \mathbf{c}_\ell$，拼成经典的 **39 维 MFCC**：

$$
\Delta \mathbf{c}_\ell = \frac{\sum_{d=1}^{W_\Delta} d\left(\mathbf{c}_{\ell + d} - \mathbf{c}_{\ell - d}\right)}{2 \sum_{d=1}^{W_\Delta} d^2}, \qquad
\Delta^2 \mathbf{c}_\ell = \frac{\sum_{d=1}^{W_\Delta} d\left(\Delta \mathbf{c}_{\ell + d} - \Delta \mathbf{c}_{\ell - d}\right)}{2 \sum_{d=1}^{W_\Delta} d^2}
\tag{2-7}
$$

用跨帧中心化样本协方差 $\mathbf{\Sigma} \in \mathbb{R}^{K_{\mathrm{mel}} \times K_{\mathrm{mel}}}$ 量化去相关效果。满秩正交旋转 $\tilde{\mathbf{\Sigma}} = \mathbf{C}\mathbf{\Sigma}\mathbf{C}^\top$ 严格保持弗罗贝尼乌斯范数不变，据此定义非对角协方差范数比：

$$
\|\mathbf{C}\mathbf{\Sigma}\mathbf{C}^\top\|_F = \|\mathbf{\Sigma}\|_F, \qquad
\rho_{\mathrm{off}}(\mathbf{\Sigma}) = \frac{\|\mathbf{\Sigma} - \operatorname{diag}(\mathbf{\Sigma})\|_F}{\|\mathbf{\Sigma}\|_F} \in [0, 1)
\tag{2-8}
$$

在 `E02-03` 的 40 通道合成元音上，式 (2-8) 的非对角范数比从 0.9225 降至 0.7821。它只对非零协方差有定义。保留全部系数时，正交变换保留欧氏距离，改变的是坐标；仅靠旋转无法改进欧氏聚类目标。试取两个独立通道，方差分别为 1、4。二带 DCT-II 输出为和与差各除以 $\sqrt{2}$，互协方差从 0 变为 $(1-4)/2=-1.5$，总范数仍为 $\sqrt{17}$。可见能否去相关取决于输入分布，截取前 13 维又是另一项操作。

然而，现代二维卷积网络（AuT、FastConformer）与视觉 Transformer（Audio-MAE、BEATs）却几乎全部放弃 MFCC，直接输入对数梅尔谱。原因在于 DCT-II 是全局频率轴混合：当说话人音高或共振峰沿频率轴上移 $2$ 格时，梅尔谱上只是**局部像素平移**（小卷积核和 2D 频谱块极易捕获），而在 MFCC 中却会引发全部 $13$ 维系数的全局震荡，彻底破坏局部频域平移等变性。

<a name="sec-2-1-4"></a>

### 2.1.4 物理信息保留探针：帧能量、自相关 $f_0$ 与梅尔伪逆重建

梅尔滤波器组通过加权平均丢弃了相位 $\phi[k, \ell]$，也在高频区域抹平了单个谐波峰。那么基频音高 $f_0$、响度包络与共振峰究竟留下了多少？我们用三把可复算的物理探针逐一验证。

**探针一：帧均方根能量**。捕获响度、重音与静音端点，对第 $\ell$ 帧原始波形定义线性均方根能量与分贝能量：

$$
E_{\mathrm{rms}}[\ell] = \sqrt{\frac{1}{N_{\mathrm{win}}}\sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]^2}, \qquad
E_{\mathrm{dB}}[\ell] = 20 \log_{10}\!\left(\max\!\left(E_{\mathrm{rms}}[\ell],\; 10^{-12}\right)\right)
\tag{2-9}
$$

**探针二：归一化自相关基频估计**。浊音元音由声带周期振动驱动，基频 $f_0$ 决定语调、情绪与汉语四声，成年男性约 $80\text{–}180\ \mathrm{Hz}$，成年女性约 $165\text{–}255\ \mathrm{Hz}$。对去均值帧 $\tilde{x}_\ell[n] = x[\ell H + n] - \bar{x}_\ell$，在滞后区间 $m \in [\lfloor f_s / f_{0,\max} \rfloor,\; \lceil f_s / f_{0,\min} \rceil]$ 上计算归一化自相关，并在主峰 $m^*$ 附近做三点抛物线插值获得亚采样点精度：

$$
r_\ell[m] = \frac{\sum_{n=0}^{N_{\mathrm{win}}-1-m} \tilde{x}_\ell[n]\,\tilde{x}_\ell[n+m]}{\sqrt{\sum_{n=0}^{N_{\mathrm{win}}-1-m}\tilde{x}_\ell[n]^2 \cdot \sum_{n=0}^{N_{\mathrm{win}}-1-m}\tilde{x}_\ell[n+m]^2} + \epsilon}, \qquad
\hat{f}_0[\ell] = \frac{f_s}{m^* + \delta_{\mathrm{parab}}}
\tag{2-10}
$$

其中抛物线偏移为 $\delta_{\mathrm{parab}} = \frac{r_\ell[m^*-1] - r_\ell[m^*+1]}{2(r_\ell[m^*-1] - 2r_\ell[m^*] + r_\ell[m^*+1])}$。

工程中常见**半倍频误判**：周期信号在真周期 $T_0$ 和倍周期 $2T_0$ 处均有高自相关峰，噪声常让 $2T_0$ 略高而误判为 $f_0 / 2$。在 `stft_mel.py` 的 `estimate_f0_autocorr` 中，选取满足 $r_\ell[m] \ge 0.92 \max r_\ell$ 的**最早局部极大值**即可消除半倍频跳变，在 `E02-04` 上测得平均绝对基频误差仅 $0.092\ \mathrm{Hz}$。

**探针三：梅尔伪逆与 Griffin-Lim 相位重建**。要把 $80$ 维梅尔功率谱 $\mathbf{P}_{\mathrm{mel}} = \mathbf{W}_{\mathrm{mel}} |\mathbf{X}|^2$ 反推回 $201$ 维线性频谱，本质上是求解方程数少于未知数的**欠定方程**（好比只知 $80$ 个小组平均分，要反推 $201$ 名同学成绩）。我们采用**阻尼右伪逆**求最小二乘最小范数平滑解（正则项 $\lambda \mathbf{I}$ 防止矩阵奇异），再通过 **Griffin-Lim 四步循环**无中生有地逼近自洽相位：

1. 给目标幅度谱 $|\hat{\mathbf{X}}|$ 赋予随机初相；
2. 执行 `istft_1d` 合成一条临时时域波形；
3. 再执行 `stft_1d` 算出该波形的复谱，**丢弃其幅度、只保留它天然满足重叠自洽的新相位**；
4. 把新相位贴回目标幅度谱，迭代 $16\text{–}32$ 轮，并用逐帧对数谱距离（LSD）衡量幅度失真：

$$
\begin{aligned}
\hat{\mathbf{P}} &= \max\!\left(\mathbf{W}_{\mathrm{mel}}^\top (\mathbf{W}_{\mathrm{mel}}\mathbf{W}_{\mathrm{mel}}^\top + \lambda \mathbf{I})^{-1}\mathbf{P}_{\mathrm{mel}},\; 0\right), \\
\mathrm{LSD}_{\mathrm{dB}} &= \frac{1}{L}\sum_{\ell=0}^{L-1}\sqrt{\frac{1}{N_{\mathrm{bins}}}\sum_{k=0}^{N_{\mathrm{bins}}-1}\bigl(20\log_{10}|X[k,\ell]| - 20\log_{10}|\hat{X}[k,\ell]|\bigr)^2}
\end{aligned}
\tag{2-11}
$$

> **数值边界提示**：在无补零的有限长波形首尾处，周期 Hann 窗平方和趋近于零，直接做重叠相加归一化会把边界 $1\text{–}2$ 个采样点放大上万倍。`stft_mel.py` 的 `griffin_lim` 在目标幅度谱两端各补 $\lceil N_{\mathrm{win}}/H \rceil$ 个静音帧，使全部有效采样严格落入内部 WOLA 归一化区后再裁回原长，根除了边界奇异性。

在 `E02-04` 中，$40$ 通道梅尔谱反演的对数谱距离为 $26.428\ \mathrm{dB}$，清晰保留共振峰轨迹；压缩至 $8$ 通道后，对数谱距离恶化至 $47.777\ \mathrm{dB}$（退化 $+21.35\ \mathrm{dB}$），高频泛音与共振峰糊成一团。

<a name="sec-2-1-5"></a>

### 2.1.5 配套听觉对比实验（6 段共享增益合成 WAV）

下面 $6$ 段 $16\ \mathrm{kHz}$ 确定性音频由 `generate_ch02_audio.py` 生成（固定种子 `2026`，共享导出增益 `0.60`；元数据见 [MANIFEST.json](../codes/chapters/ch02/audio/MANIFEST.json)）。基准句由四段平滑过渡元音（`0.00–0.50 s` `/a/`、`0.50–1.01 s` `/i/`、`1.01–1.51 s` `/u/`）与末段 `/e/`（`1.51–2.015 s`）组成，并在 **`0.50 s`、`1.01 s`、`1.51 s`** 穿插三处 $10\ \mathrm{ms}$ 清脆短爆发音。**点击试听前请先调低音量**。

| 试听音频（2.015 s，16 kHz） | 有效 / 峰值电平（dBFS） | 重点聆听时间戳坐标 | 听觉现象与物理机制 |
|---|---|---|---|
| [ch02_vowel_clean.wav](../codes/chapters/ch02/audio/ch02_vowel_clean.wav) | $-14.54$ / $-4.44$ | `0.50 / 1.01 / 1.51 s` | 基准锚点：四元音共振峰平滑过渡，三处 $10\ \mathrm{ms}$ 爆发音清脆利落 |
| [ch02_stft_cola_recon.wav](../codes/chapters/ch02/audio/ch02_stft_cola_recon.wav) | $-14.54$ / $-4.44$ | 全段对比基准 | Hann 窗 STFT 到 iSTFT 的 WOLA 无损重建，与原音完全无法分辨 |
| [ch02_mel_40bin_inv.wav](../codes/chapters/ch02/audio/ch02_mel_40bin_inv.wav) | $-14.40$ / $-2.63$ | `0.00–2.01 s` 元音段 | 40 通道梅尔伪逆 + Griffin-Lim：元音清晰，背景带轻微相位金属感 |
| [ch02_mel_8bin_coarse.wav](../codes/chapters/ch02/audio/ch02_mel_8bin_coarse.wav) | $-14.15$ / $-0.94$ | `0.50–1.51 s` `/i/→/u/` | 8 通道反例：共振峰严重粘连，音色闷糊发散（$\mathrm{LSD} +21.35\ \mathrm{dB}$） |
| [ch02_stride_50hz.wav](../codes/chapters/ch02/audio/ch02_stride_50hz.wav) | $-14.67$ / $-1.62$ | `0.50 / 1.01 / 1.51 s` | 50 Hz（$20\ \mathrm{ms}$ 分块）：元音平顺，三处爆发音轮廓仍清晰可辨 |
| [ch02_stride_12hz.wav](../codes/chapters/ch02/audio/ch02_stride_12hz.wav) | $-14.96$ / $-4.01$ | `0.50 / 1.01 / 1.51 s` | 12.5 Hz 朴素 $80\ \mathrm{ms}$ 分块反例：爆发音被抹糊，伴随明显块状台阶感 |

> **由点及面听觉启示**：前四段音频亲耳验证了“频率压缩”的边界——只要通道数充足（$\ge 40\text{–}80$），丢相位仍保留清晰语义；后两段音频则直接引出了 §2.2 的核心难题——把 $100\ \mathrm{Hz}$ 频谱简单每 $8$ 帧平均成 $12.5\ \mathrm{Hz}$ 时，相对幅度误差从 $50\ \mathrm{Hz}$ 的 $0.1196$ 暴增至 $0.3570$，爆发音瞬间被抹平。现代听觉前端必须用**可学习的多层步幅卷积与上下文建模**，在压缩时间维的同时把高频细节转存进高维通道中。

---

<a name="sec-2-2"></a>

## 2.2 步幅卷积、因果感受野与时间下采样链

承接刚才听到的 `ch02_stride_12hz.wav` 反例：为了把 $100\ \mathrm{Hz}$ 频谱或 $16\ \mathrm{kHz}$ 波形无痛压到 $50\ \mathrm{Hz}$ 乃至 $12.5\ \mathrm{Hz}$，同时守住实时流式响应，初学者必须分清三个常被混为一谈的物理量：**输出帧率**（每秒吐几个向量）、**感受野宽度**（单个向量覆盖多长的上下文）与**前瞻延迟**（吐出当前帧前必须多等多少毫秒未来音频）。

<a name="sec-2-2-1"></a>

### 2.2.1 步幅、感受野与三种填充模式的精确区间推导

**先看 4 采样点微直觉，再看递推公式**。假设麦克风刚收进 $4$ 帧序列 $[x_0, x_1, x_2, x_3]$，当前时刻停在 $t_0 = 2$（即 $x_3$ 尚未到达）。用一个宽 $k = 3$ 的卷积核计算 $t_0 = 2$ 处的输出 $y[2]$：

- **对称居中填充（Same）**：窗口以 $x_2$ 为中心，同时读取 $[x_1, x_2, x_3]$——它向右侧偷看了未来 $1$ 帧 $x_3$！如果把 $3$ 层空洞率为 $d = 1, 2, 4$ 的对称卷积叠起来，系统会向未来泄漏整整 $+7$ 帧（见 [第 0 章图 145](00_math-foundations.md#sec-0-2-3) 左半面板），实时流式系统被迫原地干等未来帧到达。
- **严格因果左填充（Causal）**：把窗口整体左移，只在最左端补 $p_{\mathrm{left}} = (k - 1)d$ 个零，计算 $y[2]$ 时只读 $[x_0, x_1, x_2]$——右侧连线严格为零，感受野总宽分毫不减，却实现了**零未来前瞻**（对照 [第 0 章图 145](00_math-foundations.md#sec-0-2-3) 右半面板）。

理解了单层如何防未来泄漏后，将 $L$ 层一维卷积级联成传送带：每层核宽 $k_l$、步幅 $s_l$、空洞率 $d_l$（空洞率 $d_l > 1$ 表示卷积核抽头之间隔开 $d_l - 1$ 格以扩大视野）。设输入采样率为 $f_{\mathrm{in}}$，累积步幅 $S_L$、输出帧率 $f_r$ 与每帧时长 $\Delta t_{\mathrm{frame}}$ 为：

$$
S_0 = 1, \qquad S_l = S_{l-1} s_l = \prod_{j=1}^{l} s_j, \qquad
f_r = \frac{f_{\mathrm{in}}}{S_L}, \qquad \Delta t_{\mathrm{frame}} = \frac{S_L}{f_{\mathrm{in}}} = \frac{1}{f_r}
\tag{2-12}
$$

单输出帧依赖的输入元素总数即感受野宽度 $R_L$，按第 0 章递推式逐层展开：

$$
R_0 = 1, \qquad R_l = R_{l-1} + (k_l - 1)\, d_l\, S_{l-1} = 1 + \sum_{j=1}^{l} (k_j - 1)\, d_j\, S_{j-1}
\tag{2-13}
$$

仅凭 $R_L$ 无法区分因果与双向卷积，须把每层左侧填充量 $p_l^{\mathrm{left}}$ 纳入递推。第 $l$ 层计算输出索引 $v$ 时读取第 $l - 1$ 层的闭区间 $[u_{\min}, u_{\max}] = [s_l v - p_l^{\mathrm{left}},\; s_l v - p_l^{\mathrm{left}} + (k_l - 1)d_l]$。

按数学归纳法，若第 $l - 1$ 层输出索引 $u$ 对应原始输入 $[S_{l-1} u - P_{l-1},\; S_{l-1} u - P_{l-1} + R_{l-1} - 1]$，将 $u_{\min}$ 代入左端点、$u_{\max}$ 代入右端点，合并同类项并记 $P_l = P_{l-1} + p_l^{\mathrm{left}} S_{l-1}$，就推导出第 $L$ 层输出 $t$ 的**精确原始输入闭区间**：

$$
P_0 = 0, \qquad P_l = P_{l-1} + p_l^{\mathrm{left}} S_{l-1}, \qquad
n(t) \in \left[S_L t - P_L,\; S_L t - P_L + R_L - 1\right]
\tag{2-14}
$$

由式 (2-14) 统一定义**卷积前瞻跨度** $L_{\mathrm{la}}$——输出帧 $t$ 越过名义当前时刻 $S_L t$ 向未来窥探的输入步数：

$$
L_{\mathrm{la}} = \max\!\left(0,\; (S_L t - P_L + R_L - 1) - S_L t\right) = \max\!\left(0,\; R_L - 1 - P_L\right)
\tag{2-15}
$$

三种工程填充模式在式 (2-15) 下呈现出清晰的物理退化极限：

1. **严格因果填充（Causal）**：每层仅在左侧补 $p_l^{\mathrm{left}} = (k_l - 1)d_l$ 个零，右侧补 $0$。此时 $P_L = R_L - 1$，输入区间严格落在 $[S_L t - (R_L - 1),\; S_L t]$，**前瞻 $L_{\mathrm{la}} \equiv 0$**，永不偷看未来任何一帧（与 [第 0 章图 145](00_math-foundations.md#sec-0-2-3) 右侧因果法则一致）。
2. **对称居中填充（Centered）**：每层左填充 $p_l^{\mathrm{left}} = \lfloor (k_l - 1)d_l / 2 \rfloor$，视野平分历史与未来，前瞻约为 $L_{\mathrm{la}} \approx \lfloor R_L / 2 \rfloor$。
3. **无填充有效卷积（Valid）**：每层 $p_l^{\mathrm{left}} = 0$，故 $P_L = 0$，输入区间为 $[S_L t,\; S_L t + R_L - 1]$，相对步长 $S_L$ 存在 $R_L - S_L$ 个输入元素的重叠前瞻。

**极小手算玩具例**。考察三层相同的步幅 $2$ 卷积 $(k, s, d) = (3, 2, 1)$，把 $100\ \mathrm{Hz}$ 梅尔谱 $8\times$ 下采样至 $12.5\ \mathrm{Hz}$。逐层递推：

- 第 1 层：$S_1 = 2$，$R_1 = 1 + 2 \times 1 = 3$；
- 第 2 层：$S_2 = 4$，$R_2 = 3 + 2 \times 2 = 7$；
- 第 3 层：$S_3 = 8$，$R_3 = 7 + 2 \times 4 = 15$ 帧。

查看输出索引 $t = 2$（名义位置 $S_3 t = 16$）的精确输入区间。**严格因果模式**下 $p_l^{\mathrm{left}} = 2$，$P_3 = 2 + 4 + 8 = 14$，区间为 $[2, 16]$，前瞻为 $0$ 帧；**对称居中模式**下 $p_l^{\mathrm{left}} = 1$，$P_3 = 1 + 2 + 4 = 7$，区间变为 $[9, 23]$，需向未来窥探 $L_{\mathrm{la}} = 7$ 帧（$70\ \mathrm{ms}$），与 `E02-08` 输出 `[2, 16]`、`[9, 23]` 逐位一致。

对二维频谱卷积（如 Qwen3-Omni AuT 与 FastConformer），时间轴与频率轴的核宽 $(k_{l,t}, k_{l,f})$、步幅 $(s_{l,t}, s_{l,f})$ 及空洞率 $(d_{l,t}, d_{l,f})$ 相互独立，沿双轴分别套用式 (2-13)：

$$
R_L^{(t)} = 1 + \sum_{j=1}^{L} (k_{j,t} - 1)\, d_{j,t}\, S_{j-1}^{(t)}, \qquad
R_L^{(f)} = 1 + \sum_{j=1}^{L} (k_{j,f} - 1)\, d_{j,f}\, S_{j-1}^{(f)}
\tag{2-16}
$$

若卷积架在 $100\ \mathrm{Hz}$ 梅尔谱（窗长 $N_{\mathrm{win}}$、帧移 $H$）之上，跨越 $R_{\mathrm{mel}}$ 个梅尔帧的卷积感受野折合回原始波形的采样点总数，需计入首帧窗宽加后续 $R_{\mathrm{mel}} - 1$ 次帧移：

$$
R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)\, H
\tag{2-17}
$$

检查退化极限：当 $R_{\mathrm{mel}} = 1$（无时间卷积，仅单帧梅尔谱）时，$R_{\mathrm{wav}} = N_{\mathrm{win}} = 400$ 采样点（$25\ \mathrm{ms}$），精确退回单帧 STFT 窗长。

在实时语音系统中，必须严格区分分块流式（`streaming`）、严格因果（`strictly causal`）与端到端实测实时性。单看听觉前端的算法延迟，一个输出帧从麦克风收到首个采样点到输出特征向量，至少经历三项可加等待：

$$
T_{\mathrm{front}} = T_{\mathrm{hop}} + T_{\mathrm{la,conv}} + T_{\mathrm{la,attn}}, \qquad T_{\mathrm{hop}} = \frac{S_{\mathrm{wav}}}{f_s}
\tag{2-18}
$$

用一条 **$0 \to 150\ \mathrm{ms}$ 麦克风挂钟时间轴**就能看透式 (2-18) 的反直觉之处。在 $12.5\ \mathrm{Hz}$ 帧率下，即使网络严格因果（$T_{\mathrm{la,conv}} = T_{\mathrm{la,attn}} = 0$），也必须先等满 $T_{\mathrm{hop}} = 80\ \mathrm{ms}$ 攒齐一整帧音频才能开工。

若采用对称居中 $8\times$ 卷积，还需从 $80\ \mathrm{ms}$ 干等到 $150\ \mathrm{ms}$ 才能集齐未来 $70\ \mathrm{ms}$ 音频。而若将帧率压到 $6.25\ \mathrm{Hz}$，仅帧缓冲一项就翻倍至 $160\ \mathrm{ms}$。

<a name="sec-2-2-2"></a>

### 2.2.2 五大工业听觉前端：从离线波形到零前瞻流式的演进剖析

下面沿**“原始波形离线 $\to$ 梅尔谱提速 $\to$ 压缩至 $12.5\ \mathrm{Hz}$ 与动态窗 $\to$ 严格因果零前瞻”**的演进脉络，用式 (2-12)～(2-18) 复算五套工业前端。下列数值均经 `receptive_field.py` 与 `E02-05`～`E02-07` 核验，默认 $f_s = 16\ \mathrm{kHz}$、$N_{\mathrm{win}} = 400$、$H = 160$。

- **第 1 步（波形端到端锚点）：wav2vec 2.0 / HuBERT / WavLM 七层波形卷积（$50\ \mathrm{Hz}$）**。直接吃进 $16\ \mathrm{kHz}$ 波形，为什么偏偏设计成七层无填充核宽 $(10, 3, 3, 3, 3, 2, 2)$、步幅 $(5, 2, 2, 2, 2, 2, 2)$？代入式 (2-12) 与 (2-13) 一算便知：累积步幅 $S_7 = 5 \times 2^6 = 320$ 采样点（帧移 $20.0\ \mathrm{ms}$，**$50.0\ \mathrm{Hz}$**），感受野 $R_1 = 10 \to 20 \to 40 \to 80 \to 160 \to 240 \to R_7 = \mathbf{400}$ 采样点（**$25.0\ \mathrm{ms}$**）！它恰好用可学习卷积复刻了传统语音学“$25\ \mathrm{ms}$ 窗长、$20\ \mathrm{ms}$ 帧移”的黄金尺度。但原始波形卷积算力沉重，且后端为整句双向 Transformer，无法流式推理。
- **第 2 步（换梅尔提速，却卡在 30 秒补零）：Whisper 编码器（$50\ \mathrm{Hz}$）**。先提取 $100\ \mathrm{Hz}$ 梅尔谱，再接两层居中一维卷积 `[(3, 1, 1), (3, 2, 1)]`：梅尔步幅 $S_{\mathrm{mel}} = 2$（**$50.0\ \mathrm{Hz}$**），梅尔感受野 $R_{\mathrm{mel}} = 5$ 帧，折合波形 $R_{\mathrm{wav}} = 400 + 4\times 160 = \mathbf{1040}$ 采样点（**$65.0\ \mathrm{ms}$**），卷积前瞻 $20.0\ \mathrm{ms}$。但编码器把输入硬补零至 $30\ \mathrm{s}$（$3000 \to 1500$ 帧）并执行全局双向注意力，短语音存在大量无效算力浪费。
- **第 3 步（零参拼接与 $8\times$ 降采破长序列瓶颈）：SenseVoice LFR（$16.67\ \mathrm{Hz}$）与 Qwen3-Omni AuT（$12.5\ \mathrm{Hz}$）**。
  - **SenseVoice**（`arXiv:2407.04051`）用无参数低帧率拼接（`lfr_m = 7, lfr_n = 6`）把连续 $7$ 帧 $80$ 维 Fbank 拼为 $560$ 维、步幅 $6$ 滑动：等价于单层 $(k=7, s=6, d=1)$，输出 **$16.67\ \mathrm{Hz}$**（$60.0\ \mathrm{ms}$/帧），$R_{\mathrm{wav}} = 400 + 6\times 160 = \mathbf{1360}$ 采样点（$85.0\ \mathrm{ms}$），居中前瞻 $30.0\ \mathrm{ms}$；后端接带局部深层卷积的双向注意力编码器（SAN-M）实现高速离线转写，也是 CosyVoice S3Tokenizer 的骨架（见第 3 章）。
  - **Qwen3-Omni AuT**（`arXiv:2509.17765`）在 $100\ \mathrm{Hz}$、$128$ 通道梅尔谱前部署 3 层 Conv2D 下采样块实现 $8\times$ 压缩，原生输出 **$12.5\ \mathrm{Hz}$**（$80.0\ \mathrm{ms}$/帧）。按标准 $3\times 3$、步幅 $(2, 2)$ 居中核复算：双轴感受野 $R_3^{(t)} = R_3^{(f)} = 15$，频率轴从 $128$ 压至 $16$ 通道，折合波形 $R_{\mathrm{wav}} = 400 + 14\times 160 = \mathbf{2640}$ 采样点（**$165.0\ \mathrm{ms}$**），居中前瞻 $70.0\ \mathrm{ms}$；后端以动态分块注意力摆脱了 Whisper 的 $30\ \mathrm{s}$ 补零枷锁。
- **第 4 步（归零未来前瞻，守住 $80\ \mathrm{ms}$ 流式底线）：Voxtral Realtime（$12.5\ \mathrm{Hz}$）**。Mistral 在 Voxtral（`arXiv:2507.13264`）后推出的 Voxtral Realtime（`arXiv:2602.11298` Table 1 & §2），入口以 2 层严格因果卷积 Stem `[(3, 1, 1), (3, 2, 1)]` 将 $100\ \mathrm{Hz}$ `128-Mel` 压至 $50\ \mathrm{Hz}$：谱域感受野 $R_{\mathrm{mel}} = 1 + 2\cdot 1 + 2\cdot 1 = 5$ 帧，局部波形感受野 $R_{\mathrm{wav}} = 400 + 4\times 160 = \mathbf{1{,}040}$ 采样点（**$65.0\ \mathrm{ms}$**），左填充 $P_2 = 4 = R_{\mathrm{mel}} - 1$ 令卷积前瞻为 $0.0\ \mathrm{ms}$。中间经 **32 层 `750` 帧（$15.0\ \mathrm{s}$）因果滑窗自注意力**，出口再以 **`4×` 帧拼接 MLP（`1280×4 → 3072`）** 压至 **$12.5\ \mathrm{Hz}$**（$80.0\ \mathrm{ms}$ 步长），卷积与注意力前瞻双双归零。

| 前端架构 | 输入域 | 帧率 / 帧移 | 入口卷积波形 RF | 卷积前瞻 / 因果流式 | 编码器注意力与适配器 |
|---|---|---|---|---|---|
| **wav2vec 2.0 / HuBERT** | 16 kHz PCM | $50.0\ \mathrm{Hz}$ / $20\ \mathrm{ms}$ | $400$ 点（$25\ \mathrm{ms}$） | $5.0\ \mathrm{ms}$ 重叠 / 非流式 | 整句双向 |
| **Whisper 编码器** | 100 Hz Mel | $50.0\ \mathrm{Hz}$ / $20\ \mathrm{ms}$ | $1040$ 点（$65\ \mathrm{ms}$） | $20.0\ \mathrm{ms}$ / 非流式 | 30 s 固定块双向 |
| **SenseVoice LFR (7/6)** | 100 Hz Fbank | $16.67\ \mathrm{Hz}$ / $60\ \mathrm{ms}$ | $1360$ 点（$85\ \mathrm{ms}$） | $30.0\ \mathrm{ms}$ / 非流式 | 整句双向 SAN-M |
| **Qwen3-Omni AuT** | 100 Hz 128-Mel | $12.5\ \mathrm{Hz}$ / $80\ \mathrm{ms}$ | $2640$ 点（$165\ \mathrm{ms}$） | $70.0\ \mathrm{ms}$ / 分块流式 | 动态分块窗口 |
| **Voxtral Realtime** | 100 Hz 128-Mel | $12.5\ \mathrm{Hz}$ / $80\ \mathrm{ms}$ | $1040$ 点（$65.0\ \mathrm{ms}$） | **$0.0\ \mathrm{ms}$ / 严格因果** | 32L `15 s` 因果滑窗 + `4×` 帧拼接 MLP |

![图10 五类典型音频卷积前端的累积帧步长、纯卷积感受野与帧间重叠因子对比](../figures/fig10_ch02_ssl_stride_rf_compare.png)

**三步读懂图 10**（对比表中典型卷积前端与第 3 章编解码器前端）：

1. **先看左图 (a) 的深蓝柱（进入注意力前的卷积累积步长 $\Delta t$）**：EnCodec 24k（$13.3\ \mathrm{ms}$）、HuBERT/WavLM 与 Whisper（$20.0\ \mathrm{ms}$）以及进入 $10\ \mathrm{s}$ 因果注意力前的 Mimi 25 Hz SEANet（$40.0\ \mathrm{ms}$，注意力后经 $s=2$ 降至 $80.0\ \mathrm{ms}$）步长递进，而前端一次压满 $8\times$ 的 FastConformer/AuT 直接升至 **$80.0\ \mathrm{ms}$**。
2. **再对比每组右侧的斜纹绿柱（进入注意力前的纯卷积感受野 $R$）**：同为 $20.0\ \mathrm{ms}$ 步长，HuBERT 感受野仅 $25.0\ \mathrm{ms}$，Whisper 叠加 STFT 窗宽扩至 $65.0\ \mathrm{ms}$；计入 `k=3` 残差块与首尾层后，10 层因果 SEANet 的 EnCodec 24k 达 $59.9\ \mathrm{ms}$（`1,438` 点），Mimi 25 Hz SEANet 达 **$178.3\ \mathrm{ms}$（`4,280` 点）**，AuT 为 $165.0\ \mathrm{ms}$。
3. **最后看右图 (b) 的帧间重叠因子 $R / \Delta t$**：红虚线标出“无重叠下界 $R / \Delta t = 1$”。实用前端的重叠因子分布在 $1.25\times \sim 4.49\times$ 之间，其中 EnCodec 与 Mimi 10 层 SEANet 因残差叠加分别达 $4.49\times$ 与 $4.46\times$，以局部重叠计算换取帧间平滑过渡。

> **一句话可证伪失效边界**：在流式推理管线中只要残留任意一层未改为左侧填充的居中步幅卷积，或在编码器中保留哪怕 $1$ 帧未来注意力，改变未来时刻 $t > t_0$ 的输入采样必然导致 $t \le t_0$ 的输出特征发生非零偏移（`E02-12` 实测严格因果卷积未来泄漏为精确 $0.0$）。

---

<a name="sec-2-3"></a>

## 2.3 自监督语音与通用音频编码器（HuBERT、WavLM、Whisper 编码器、BEATs/EAT/AuT）

仅靠梅尔谱与局部步幅卷积，模型只能看到“能量高低”，还听不懂音素与语义。现代音频大模型都在前端之上叠加大规模预训练编码器，承担两重角色：一是作为连续前端经适配器直连大语言模型（Qwen3-Omni、SALMONN、Voxtral），二是作为语义教师指导第 3 章神经编解码器蒸馏（WavLM 指导 Mimi，w2v-BERT 2.0 指导 X-Codec 2.0）。

**初学者的第一性困惑：为什么不能把文本 BERT 直接搬来训语音？** 文本天生有有限词典（如 $50{,}000$ 个子词），把一句话里几个词遮成 `[MASK]`，让模型做多分类交叉熵即可。但语音是一串连续浮点帧，既没有词边界也没有现成词典。如果直接对被遮蔽的连续梅尔帧算均方误差（MSE），模型往往会把大部分参数耗费在“背诵背景底噪和说话人音色”上，而不是学音素结构。

语音自监督学习（SSL）的全部创新，都围绕如何破解**“连续语音没有现成离散词典”**这一核心矛盾展开。先看清三类主流破解路线的全貌，再逐一深剖数学细节。

![图96 三类自监督掩码预测机制对比：HuBERT/WavLM 离线聚类、BEST-RQ 随机投影量化与 Audio-MAE/BEATs 二维谱块建模](../figures/fig96_concept_ssl_masking_hubert_beats.png)

**三步读懂图 96**（先建立全局地图，具体推导在 §2.3.1–§2.3.5 展开）：

1. **左列 (a) HuBERT / WavLM（潜空间离线聚类）**：先把 $16\ \mathrm{kHz}$ 波形经 7 层卷积压成 $50\ \mathrm{Hz}$ 帧序列 `[z1, z2, [M], [M], z5, z6]`，将连续若干帧遮成 `[M]` 后送入双向 Transformer，仅在被遮蔽位置预测离线 $k$-means 聚类簇标签（交叉熵 $\mathcal{L}_{\mathrm{CE}}$）。
2. **中列 (b) BEST-RQ（冻结随机投影量化）**：省去昂贵的离线聚类迭代。右路直接拿一个**永远冻结的随机矩阵 $\mathbf{R}$ 与冻结码本 $\mathbf{C}$**，把梅尔帧投影并找最近邻码字充当伪标签；左路掩码 Conformer 只需稳定预测该索引，零码本坍塌，支撑了 Google USM 与 NVIDIA NEST 等千万小时多语种底座。
3. **右列 (c) Audio-MAE / BEATs（二维时频谱块）**：面向音乐与环境声，把二维梅尔谱切成 $16\times 16$ 像素块并遮蔽 $75\%\text{–}80\%$。Audio-MAE 仅把可见块送入编码器并在解码器做像素重建；BEATs 则把含 `[MASK]` 的完整序列送入编码器，预测迭代声学量化器给出的离散标签。

> **最小操作定义盒：掩码帧自监督的四个基础部件**
>
> 1. **连续掩码跨度**：对 $T$ 帧序列 $\{\mathbf{h}_t\}_{t=1}^T$，随机挑出若干连续片段构成掩码集 $\mathcal{M}$ 并替换为可学习向量 `[M]`（连续遮多帧可防止模型靠左右相邻 1 帧简单插值作弊）。
> 2. **Lloyd $k$-means**：交替执行“按最近质心归队”与“按队内均值更新质心”，把连续语音帧划成 $K$ 个声学原型。
> 3. **掩码对比 InfoNCE（wav2vec 2.0）**：在 $t \in \mathcal{M}$ 处，以温度 $\kappa$ 缩放余弦相似度，从 $N_{\mathrm{neg}}$ 个同句干扰向量中挑出真量化目标 $\mathbf{q}_t$。
> 4. **掩码离散交叉熵（HuBERT）**：用离线 $k$-means 伪标签 $z_t$ 替代在线负采样，在 $t \in \mathcal{M}$ 处对 $K$ 个聚类嵌入做多分类交叉熵（下游 CTC 识别微调归口第 5 章）。

<a name="sec-2-3-1"></a>

### 2.3.1 确定性 $k$-means 目标、单调收敛与聚类纯度

**先看 4 个数的 1D 玩具聚类**。假设 4 帧一维特征为 $\{1.0, 2.0, 8.0, 9.0\}$，选 $K = 2$ 个初始质心 $\mu_1 = 1.0, \mu_2 = 8.0$。第一步归队：$\{1.0, 2.0\}$ 靠近 $1.0$ 归入簇 1，$\{8.0, 9.0\}$ 靠近 $8.0$ 归入簇 2，总平方距离为 $0^2 + 1^2 + 0^2 + 1^2 = 2.0$。第二步重算队心：簇 1 均值更新为 $\mu_1 = 1.5$，簇 2 更新为 $\mu_2 = 8.5$，总平方距离降为 $0.5^2 \times 4 = 1.0$，算法收工！

把这一“就近归队、重算队心”推广到 $T$ 个 $D$ 维语音特征向量 $\{\mathbf{h}_t\}_{t=1}^T \subset \mathbb{R}^D$，Lloyd 算法最小化如下类内平方和惯量目标：

$$
\begin{aligned}
&\mathcal{J}_{\mathrm{km}}\!\left(\{\boldsymbol{\mu}_c\}_{c=1}^K,\; \{z_t\}_{t=1}^T\right) = \sum_{t=1}^{T} \|\mathbf{h}_t - \boldsymbol{\mu}_{z_t}\|_2^2, \\
&z_t^{(s)} = \arg\min_{c \in \{1,\dots,K\}} \|\mathbf{h}_t - \boldsymbol{\mu}_c^{(s-1)}\|_2^2, \qquad
\boldsymbol{\mu}_c^{(s)} = \frac{1}{|C_c^{(s)}|}\sum_{t \in C_c^{(s)}} \mathbf{h}_t
\end{aligned}
\tag{2-19}
$$

其中 $C_c^{(s)} = \{t : z_t^{(s)} = c\}$。每轮迭代为何必定单调不增？归队步固定质心，改选最近质心必使逐项距离不增；更新步固定归队，令 $\sum_{t \in C_c} \|\mathbf{h}_t - \boldsymbol{\mu}\|_2^2$ 对 $\boldsymbol{\mu}$ 梯度为零，唯一全局极小点恰为簇内均值 $\boldsymbol{\mu}_c^{(s)}$。由此保证 $\mathcal{J}_{\mathrm{km}}^{(s)} \le \mathcal{J}_{\mathrm{km}}^{(s - 1/2)} \le \mathcal{J}_{\mathrm{km}}^{(s-1)}$。

工程上用确定性 $k$-means++ 初始化（按距已选质心最小平方距离 $D^2$ 的概率依次挑选新质心）可避免两个初始质心撞进同一簇。在 `E02-09` 的 $40$ 维四元音梅尔聚类中，惯量在 $3$ 步内从 $19{,}467.87$ 严格单调降至 $7{,}392.66$。

存在参考标签 $y_t \in \{1, \dots, C\}$（如真实音素或说话人）时，用**聚类纯度**衡量每个簇是否只对应单一真类：

$$
\mathrm{Purity}(z, y) = \frac{1}{T}\sum_{c=1}^{K} \max_{a \in \{1,\dots,C\}} \left|\{t \in \{1,\dots,T\} : z_t = c \;\land\; y_t = a\}\right| \in \left[\frac{1}{C},\; 1\right]
\tag{2-20}
$$

纯度衡量给定分簇的多数票命中率。`E02-09` 的四元音纯度 0.7000 只描述这批样本与这次聚类。取正方形四个顶点，给同一对角线上的两点同一个标签，两对标签不同。每点单独成簇，纯度就是 1，但两条对角线交于中心，两类凸包相交，任何一条直线都无法分开两类。比较层间纯度要固定样本、簇数和聚类协议。

<a name="sec-2-3-2"></a>

### 2.3.2 wav2vec 2.0 对比 InfoNCE 与 HuBERT 掩码离散预测

> **前置微桥接：InfoNCE 与 Gumbel-Softmax 直觉**。**InfoNCE** 把无标注表征学习变成一场“$1$ 个正例对 $N_{\mathrm{neg}}$ 个干扰项”的分类竞赛，温度 $\kappa$ 控制分数尖锐度（跨模态对比对齐详见第 7 章 §7.1）；**Gumbel-Softmax**（`arXiv:1611.01144`）在离散对数几率上叠加 Gumbel 噪声并用退火 Softmax 近似离散选码，使前向近似挑词、反向仍可传梯（量化梯度流详见第 3 章 §3.1）。

**路线一：wav2vec 2.0 在线量化 + 对比 InfoNCE**（`arXiv:2006.11477`）。七层波形卷积输出 $50\ \mathrm{Hz}$ 潜向量 $\mathbf{z}_t$ 后分两路：一路经 Gumbel-Softmax 乘积量化成离散目标 $\mathbf{q}_t$，另一路把掩码跨度 $\mathcal{M}$ 换成 `[M]` 再过双向 Transformer 得上下文向量 $\mathbf{c}_t$。

记单位余弦相似度 $\mathrm{sim}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2}$。对每个掩码帧从同句采样 $N_{\mathrm{neg}}$ 个干扰量化向量 $\{\tilde{\mathbf{q}}_{t,j}\}_{j=1}^{N_{\mathrm{neg}}}$，对比 InfoNCE 损失（原论文取 $\kappa = 0.1$）为：

$$
\mathcal{L}_{\mathrm{InfoNCE}} = -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \ln \frac{\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right)}{\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right) + \sum_{j=1}^{N_{\mathrm{neg}}}\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \tilde{\mathbf{q}}_{t,j})/\kappa\right)}
\tag{2-21}
$$

**极小手算玩具例与退化极限**。设维度 $D = 4$、负样本数 $N_{\mathrm{neg}} = 3$、温度 $\kappa = 0.1$：

- **完全对齐**：$\mathbf{c}_t = \mathbf{q}_t = (1, 0, 0, 0)^\top$，三个负样本为另三个正交基。缩放后对数几率为 $(10, 0, 0, 0)$，代入式 (2-21) 得 $\mathcal{L} = \ln(1 + 3 e^{-10}) \approx 0.000136\ \mathrm{nats}$。
- **完全正交退化极限**：若 $\mathbf{c}_t$ 与正负样本全正交（$\mathrm{sim} = 0$），所有指数项均为 $1$，损失退化为随机猜测熵：

$$
\mathcal{L}_{\mathrm{InfoNCE}}^{\mathrm{orth}} = -\ln\frac{1}{1 + N_{\mathrm{neg}}} = \ln(1 + N_{\mathrm{neg}})
\tag{2-22}
$$

当 $N_{\mathrm{neg}} = 3$ 时，$\ln 4 \approx 1.386294\ \mathrm{nats}$，与 `E02-10` 实测值逐位吻合。但 wav2vec 2.0 存在两处痛点：在线量化容易发生码本坍缩（需额外多样性损失兜住），且同句采样容易把同一句话里相同元音的另一帧误当负样本（假负例冲突）。

**路线二：核心锚点 HuBERT 离线迭代聚类**（`arXiv:2106.07447`）。HuBERT 沿用相同的 $50\ \mathrm{Hz}$ 七层卷积与 Transformer，但用“先冻结伪标签、再纯做分类”彻底化解了坍缩与假负例：

1. **第 1 轮（为什么只聚 $K = 100$ 类？）**：在 $39$ 维 MFCC 上跑离线 $k$-means 生成伪标签 $z_t$。原始 MFCC 噪声大、纯度有限，硬切太大词表只会把噪声切成碎簇，因此先粗聚 $K = 100$。
2. **第 2 轮（为什么扩到 $K = 500$ 类？）**：抽出第 1 轮 HuBERT 中间层（如 Base 第 6 或第 9 层）特征重新聚类。此时表征已大幅滤除说话人干扰，扩至 $K = 500$ 能细腻区分不同语境下的同位音素。
3. **仅在掩码位计算交叉熵**：对玩具序列 `[z1, z2, [M], [M], z5, z6]`，只在被遮蔽的第 $3$、$4$ 帧上计算上下文投影 $\mathbf{W}_p \mathbf{c}_t$ 与 $K$ 个聚类嵌入 $\{\mathbf{e}_c\}_{c=1}^K$ 的缩放余弦交叉熵（温度 $T_{\mathrm{hub}} = 0.1$）：

$$
\mathcal{L}_{\mathrm{HuBERT}} = -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \ln \frac{\exp\!\left(\mathrm{sim}(\mathbf{W}_p \mathbf{c}_t, \mathbf{e}_{z_t})/T_{\mathrm{hub}}\right)}{\sum_{c=1}^{K}\exp\!\left(\mathrm{sim}(\mathbf{W}_p \mathbf{c}_t, \mathbf{e}_c)/T_{\mathrm{hub}}\right)}
\tag{2-23}
$$

**为什么只在 `[M]` 位置算损失？** 若未掩码帧也算损失，模型偷懒背诵局部 MFCC 映射就能拿高分；只考被遮蔽的连续空缺，才逼迫 Transformer 结合前后文推测缺失音素，同时练出声学理解与隐式音素语言模型两项本领。

<a name="sec-2-3-3"></a>

### 2.3.3 由点及面：破解 HuBERT 三大瓶颈的语音编码器演化谱系

以 HuBERT 为锚点，过去五年的工业语音编码器演进并不杂乱——它们恰好围绕三个递进的核心工程问题展开：

- **瓶颈 A（多人重叠与噪声环境崩盘）$\to$ WavLM（`arXiv:2110.13900`）**。HuBERT 仅在干净单人语料上预训练，一进多人会议室就失准。WavLM 在输入端人为叠加干扰说话人与环境噪声，却要求掩码预测头**只输出主说话人的干净聚类标签**，同时在注意力中引入门控相对位置偏置。这一“掩码预测 + 去噪分离”双目标让 WavLM 兼顾语音识别、说话人与副语言，成为 Mimi、FocalCodec 等编解码器的首选语义教师。
- **瓶颈 B（离线多轮 $k$-means 在千万小时语料上太慢）$\to$ Conformer + BEST-RQ / w2v-BERT 2.0**。
  - **Conformer**（`arXiv:2005.08100`）用“前馈–自注意力–深度可分离卷积–前馈”三明治结构同时捕获全局上下文与局部声学细节，成为现代语音主干标配。
  - **BEST-RQ**（`arXiv:2202.01855`）用一个反直觉的绝招跳过离线 $k$-means：随机初始化一个投影矩阵 $\mathbf{R}$ 与码本 $\mathbf{C}$ 并**全程冻结不训练**。为什么“随机切分空间”也能训出顶级编码器？因为自监督掩码预测真正需要的是**目标一致性**（相似声学帧总落进同一个随机格），而非目标本身先具备完美音素语义！配合无需迭代的工程极简性，Google USM（`arXiv:2303.01037`，2B，1,200 万小时）轻松扩张至 $300+$ 语种。
  - 另两条高可扩展路线是联合对比与掩码双目标的 **w2v-BERT 2.0**（`arXiv:2312.05187`，600M，$143+$ 语种，支撑 X-Codec 2.0），以及回归指数滑动平均（EMA）教师连续表征、仅编码可见帧提速 $2\text{–}16\times$ 的 **Data2Vec 2.0**（`arXiv:2212.07525`）。
- **瓶颈 C（纯无监督域外泛化与 $50\ \mathrm{Hz}$ 速率瓶颈）$\to$ 弱监督 Whisper 与原生 $12.5\ \mathrm{Hz}$ AuT**。**Whisper**（`arXiv:2212.04356`）用海量弱监督多语种转写获得极强抗噪力，`v3-turbo` 保留 32 层编码器并将解码器裁至 4 层（809M）；且 **Whisper-AT**（`arXiv:2307.03183`）证实其冻结编码器内部仍保留环境声线索，真正筛掉非人声的是顶层 ASR 解码瓶颈。为彻底根除 $30\ \mathrm{s}$ 补零与高帧率负担，Qwen3-Omni 的 **AuT**（`arXiv:2509.17765`，约 0.6B）在两千万小时语音与通用音频上从零预训练，借助动态分块窗原生输出 $12.5\ \mathrm{Hz}$。

至于大规模多语种扩展（如 Meta XLS-R、MMS、Omnilingual ASR 7B、mHuBERT-147、XEUS）与发音生理/音节极低率探索（SPARC 与 Sylber），可按需查阅下表速查定位：

| 编码器家族 | 核心机制 / 监督信号 | 输入 $\to$ 原生速率 | 优势与代表下游角色 | 主要工程局限 |
|---|---|---|---|---|
| **HuBERT** | 离线迭代 $k$-means 掩码 CE | 16 kHz PCM $\to$ 50 Hz | 音素分离标杆；SpeechTokenizer 教师 | 非流式、单人干净语料为主 |
| **WavLM** | 掩码 CE + 混合说话人去噪 | 16 kHz PCM $\to$ 50 Hz | ASR + 说话人 + 抗混叠；Mimi 语义教师 | 非流式、弱于通用音效音乐 |
| **w2v-BERT 2.0** | 对比 + 掩码双目标 Conformer | 16 kHz Fbank $\to$ 50 Hz | $143+$ 语种跨语言语义；X-Codec 2.0 干路 | 参数量偏大（~600M）、非流式 |
| **BEST-RQ / USM / Omnilingual** | 冻结随机量化或百语种 SSL | Mel / PCM $\to$ 25～50 Hz | 300～4,000+ 语种底座（USM/XEUS/MMS） | 重计算、通常面向离线编码 |
| **SPARC / Sylber** | 声道运动学 / 音节自监督切分 | 16 kHz PCM $\to$ 50 / 4–5 Hz | 发音生理可解释解耦、极低率音节语义 | 专注人声，不适合复合环境声 |
| **Whisper 编码器** | 大规模弱监督多语种转写 | 16 kHz Mel $\to$ 50 Hz | 强噪声多口音鲁棒；LALM 常用起点 | 30 s 固定补零、非因果 |
| **Qwen3-Omni AuT** | 两千万小时语音+通用音频 | 16 kHz 128-Mel $\to$ 12.5 Hz | 原生 12.5 Hz、免补零、语音环境兼顾 | 完整双脑架构见第 4 章 |

<a name="sec-2-3-4"></a>

### 2.3.4 层级演化规律：从底层声学到中高层语言

初学者使用预训练语音编码器时，最容易凭直觉直接取 Transformer **最后一层**特征。然而 **SUPERB**（`arXiv:2105.01051`）与 **Pasad 等人**的层级探测（`arXiv:2107.04734`、`2211.03929`）在 wav2vec 2.0、HuBERT 与 WavLM 上一致发现了经典的**“音素倒 U 形、说话人 U 形”**交叉分工。

为什么最顶层反而比中高层更差？可以用**双向信息瓶颈**直觉理解：

1. **浅层（第 1～3 层）**：紧贴输入波形，完整保留说话人音色、基频 $f_0$ 与信道声学，音素类别彼此混杂。
2. **中高层（总层数的 60%～80%，如 12 层模型的第 6～9 层）**：跨帧注意力完成去噪与上下文消歧，刻意压平与词义无关的说话人差异，**音素语义纯度达到峰值**。
3. **最顶层（第 10～12 层）**：因为终点紧挨掩码重构损失，表征被迫从抽象音素“回头翻译”成局部声学聚类 ID 以迎合训练目标，于是音素纯度明显回落，而局部说话人声学信息反而重新回升。

![图11 12 音素合成编码器的分层音素纯度倒 U 曲线、说话人 U 形曲线与词表大小 K 饱和权衡](../figures/fig11_ch02_kmeans_purity_layers.png)

**三步读懂图 11**（基于 12 层、12 音素、4 说话人的确定性教学仿真模型）：

1. **先看左图 (a) 的深蓝实线（音素聚类纯度，$K = 16$）**：从第 1 层的 `32.4%` 陡升进入浅绿阴影区（第 6～9 层常用蒸馏中深层），在**第 8 层攀上 `89.2%` 峰值**（第 9 层 `88.6%`），随后在第 10～12 层一路回落至 **`40.6%`**，呈现极其清晰的倒 U 形语义峰。
2. **再看左图 (a) 的砖红虚线（说话人聚类纯度）**：轨迹与音素恰好镜像互补——在第 1 层高达 **`87.6%`**，到第 9 层压至最低谷 **`30.3%`**（说话人身份被主动抹平以服务音素识别），但到第 12 层又因回归声学目标翘尾回升至 **`60.0%`**。
3. **最后看右图 (b) 的双纵轴（词表数 $K$ 扫描）**：横轴为对数刻度 $K \in \{4, 8, 16, 32, 64, 128\}$（对应码率 $50 \log_2 K\ \mathrm{bps}$）。绿实线（左轴音素纯度）从 $K=4$ 的 `33.2%` 跃升至 $K=16$ 的 `76.4%` 后迅速进入平缓饱和平台（覆盖全部 $12$ 类合成音素后继续扩 $K$ 收益递减）；而金虚线（右轴量化 MSE）则持续从 `0.80` 降至 `0.10`，说明继续增大 $K$ 主要是在刻画声学细粒度而非语义类别。

> 图 11 扫描 12 层、12 个音素。`E02-11` 另用 3 层和 4 个音素，浅、中、顶层的音素纯度为 `0.2500 → 1.0000 → 0.7969`，说话人纯度为 `1.0000 → 0.2500 → 0.390625`。这是两套模拟，不能据此推断真实网络必然呈同样的层间变化。

因此，下游若需要语义蒸馏或识别，应锁定中高层特征；若需兼顾说话人识别、情感与内容，可采用 SUPERB 的可学习层加权融合（仅新增 $L$ 个标量参数，例如 24 个浮点数）：

$$
\tilde{\mathbf{h}}_t = \sum_{l=1}^{L} w_l\, \mathbf{h}_t^{(l)}, \qquad w_l = \frac{\exp(\lambda_l)}{\sum_{j=1}^{L}\exp(\lambda_j)}
\tag{2-24}
$$

<a name="sec-2-3-5"></a>

### 2.3.5 [★★ 进阶选读] 通用音频编码器：二维谱块、BEATs 与 EAT / Audio-JEPA

> **首遍选读提示**：若你当前只构建纯人声识别或语音对话，可先跳至 §2.4；若要让模型同时听懂交响乐、警笛与厨房环境声景，本小节讲清为何纯语音 SSL 在此失效及通用音频编码器的两次跃迁。

**为什么纯语音编码器听不懂复合环境声？** 说话近似“单声部、一维时间串”——同一瞬间通常只有一条声道在发声，因此 HuBERT 沿时间轴做一维切帧。但现实声景（如雨声叠加吉他与犬吠）是**多声部、二维时频重叠**的：低频鼓点、中频人声与高频鸟鸣在同一毫秒并存。一旦压成一维时间向量，不同声源就会搅成一团。

**1 个具体切块锚点 + 2 次范式跃迁**：

- **锚点手算（二维谱块 + 像素重建：Audio-MAE）**：把 $10\ \mathrm{s}$、$128$ 通道梅尔谱（形状 $1{,}000 \times 128$）像图片一样切成 $16 \times 16$ 的时频小块（Patch），沿时间得 $\lfloor 1000 / 16 \rfloor = 62$ 列、沿频率得 $128 / 16 = 8$ 行，共 $62 \times 8 = 496$ 个块！**Audio-MAE**（`arXiv:2207.06405`，承袭卷积基线 **PANNs** 与纯 ViT 的 **AST**）随机遮蔽 $80\%$ 块，仅把约 $100$ 个可见块送入编码器，再由解码器重建被遮蔽像素（成为第 3 章 SemantiCodec 的语义骨干）。
- **跃迁 1（像素重建把算力浪费在高频白噪）$\to$ BEATs 离散声学标签**：**BEATs**（`arXiv:2212.09058`）放弃像素均方误差，改用“迭代声学量化器”把每个二维谱块映射成离散声学标签，让 ViT 预测语义事件而非白噪纹路；SALMONN 便用 Whisper + BEATs 双塔互补兼顾人声与环境声。
- **跃迁 2（在抽象潜空间预测表征）$\to$ EAT 与 Audio-JEPA / WavJEPA**：直接预测“教师编码器的抽象特征”比预测底层像素更高阶。**EAT**（`arXiv:2401.03497`）采用二维逆块掩码（优先保留连续小块、遮蔽大片背景）并让学生回归 EMA 教师（$\eta \in (0.99, 0.9999)$）的帧级与句级表征：

$$
\boldsymbol{\theta}_{\mathrm{tea}} \leftarrow \eta\, \boldsymbol{\theta}_{\mathrm{tea}} + (1 - \eta)\, \boldsymbol{\theta}_{\mathrm{stu}}, \qquad
\mathcal{L}_{\mathrm{EAT}} = \mathcal{L}_{\mathrm{frame}}\!\left(\hat{\mathbf{h}}_{\mathcal{M}}^{\mathrm{stu}},\; \bar{\mathbf{h}}_{\mathcal{M}}^{\mathrm{tea}}\right) + \mathcal{L}_{\mathrm{utt}}\!\left(\hat{\mathbf{g}}^{\mathrm{stu}},\; \bar{\mathbf{g}}^{\mathrm{tea}}\right)
\tag{2-25}
$$

沿同一潜空间预测哲学，**Audio-JEPA**（`arXiv:2507.02915`）在梅尔谱块上做联合嵌入预测，**WavJEPA**（`arXiv:2509.23238`）进一步直接在原始波形上执行语义潜空间预测，规避频谱丢相。下表汇总通用音频与音乐专用延伸底座（跨章衔接第 7、8、13 章）：

| 领域延伸编码器 | 核心设计亮点 | 适用场景与跨章指针 |
|---|---|---|
| **Dasheng（1.2B）** | 超大规模通用音频 MAE 扩展 | 通用声景理解与 DashengTokenizer（第 3 章） |
| **CLAP** | 音频–文本双塔对比对齐 | 零样本音效检索与音频评测指标（第 7、13 章） |
| **MERT / MusicFM / MuQ** | CQT 乐理 + RVQ / BEST-RQ / 梅尔残差量化 | 和声、节奏与全曲音乐理解（第 8 章） |
| **CLaMP 2 / CLaMP 3** | 音频、MIDI、乐谱与百语文本统一检索空间 | 跨符号与波形的音乐多模态检索（第 8 章） |

---

<a name="sec-2-4"></a>

## 2.4 五类跨模态投影适配器与帧率压缩

拿到 $50\ \mathrm{Hz}$（Whisper、WavLM、BEATs）或 $12.5\ \mathrm{Hz}$（AuT、FastConformer）连续音频特征 $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$ 后，能不能直接拼接到大语言模型输入前缀里？

先算一笔 $10$ 分钟录音（$600\ \mathrm{s}$、配 $L_{\mathrm{txt}} = 128$ 文本提示）的**上下文账本**，目标模型为 32 层、8 键值头、$d_h = 128$、BF16 大模型（与 `E02-16` 对应）：

- 直接送入 $50\ \mathrm{Hz}$ Whisper 输出：$T' = 30{,}000$ 向量，拼接文本后总长 $30{,}128$，单层自注意力配对数高达 $9.08 \times 10^8$，KV 缓存吃掉 $3{,}766.0\ \mathrm{MiB}$。
- 经 $4\times$ 下采样压到 **$12.5\ \mathrm{Hz}$**：$T_a = 7{,}500$ token，自注意力配对数骤降 **$15.6\times$**，KV 缓存缩至 $953.5\ \mathrm{MiB}$。
- 对照同段录音的口语文本转写（约 $2.5\ \mathrm{tok/s}$）：仅约 **$1{,}500$ 个文本 token**——即使压到 $12.5\ \mathrm{Hz}$，音频仍比纯文本长 $5$ 倍！

跨模态投影适配器 $g_{\mathrm{conn}}(\cdot)$ 的核心使命，就是在尽量保住语义与副语言线索的前提下，把 $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$ 压缩并映射进大模型嵌入空间 $\mathbf{Z}_a \in \mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$，使范式 B 的自回归条件概率高效可算：

$$
P(\mathbf{y}_{\mathrm{txt}} \mid \mathbf{X}_{\mathrm{mel}}, \mathbf{p}) = \prod_{i=1}^{L_y} P_\theta\!\left(y_i \mid y_{<i},\; g_{\mathrm{conn}}\!\left(f_{\mathrm{enc}}(\mathbf{X}_{\mathrm{mel}})\right),\; \mathbf{E}(\mathbf{p})\right)
\tag{2-26}
$$

**用同一条 $10\ \mathrm{s}$ 语音（说 25 个字，编码器输出 `(B, 500, d_a) @ 50 Hz`）串联五种桥接方案**：工业界围绕式 (2-26) 演化出的五类适配器，每一步都在针对性补齐上一代结构的短板：

![图97 同一段 10 秒 50 Hz 语音经过五类跨模态适配器的张量形状与输出 token 数对比](../figures/fig97_concept_five_adapters.png)

**三步读懂图 97**（盯紧顶部同一锚点：`10 s 语音、25 字 → (B, 500, d_a) @ 50 Hz`）：

1. **看前两列（固定时钟 $4\times$ 压缩 $\to$ `125 token`）**：① 帧拼接 MLP 把相邻 $4$ 帧硬拼成 $1$ 帧，② 步长卷积用滑动核平滑压 $4\times$，两者都把 `500` 帧变成精确的 **`125 token`（$12.5\ \mathrm{Hz}$）**，严格保留时间顺序。
2. **看中间两列（极限压缩逼近字数 $\to$ `~30 / ~25 token`）**：③ 窗口 Q-Former 在每个局部窗口里只派固定查询提问，把 $500$ 帧抽成 **`~30 token`（约 $3\ \mathrm{Hz}$）**；④ C-Former（CIF）像神经元膜电位一样遇到静音跳过、遇到语音才累加发放，输出 **`~25 token`**，恰好贴近这句话真实说的 $25$ 个字！
3. **看最右列（跳出前缀框 $\to$ `0` 新增自注意力 token）**：⑤ 门控交叉注意力根本不把音频塞进文本自注意力序列，而是让文本在内部交错层里按需“回头翻看”外置音频记忆，因此自注意力长度增量为 **`0`**！

本章配套核 `ssl_kmeans_projector.py` 已用纯 NumPy 逐一实现全部五类结构。下面按演进顺序逐一拆解它们的公式与权衡。

<a name="sec-2-4-1"></a>

### 2.4.1 第一类：帧堆叠多层感知机（Frame-Stack MLP）

**起点与极简张量操作**。想把 `(B, 500, d_a)` 缩短 $r = 4$ 倍，最直白的办法是什么？把每连续 $4$ 帧首尾拼成一个 $4 d_a$ 维宽向量（尾部不足补零），再用两层带 GELU 或 SwiGLU 的 MLP 映射至 $d_{\mathrm{llm}}$。这就是 SLAM-ASR（`arXiv:2402.08846`）、LTU（`arXiv:2305.10790`）、Ultravox 与 Audio Flamingo 3（`arXiv:2507.08128`）采用的主流基线：

$$
\tilde{\mathbf{H}} = \operatorname{Reshape}\!\left(\mathbf{H}_a,\; \left[B,\; \lceil T'/r \rceil,\; r d_a\right]\right), \qquad
\mathbf{Z}_a = \sigma\!\left(\tilde{\mathbf{H}}\mathbf{W}_1 + \mathbf{b}_1\right)\mathbf{W}_2 + \mathbf{b}_2 \in \mathbb{R}^{B \times \lceil T'/r \rceil \times d_{\mathrm{llm}}}
\tag{2-27}
$$

在我们的 $10\ \mathrm{s}$ 锚点上，取 $r = 4$ 就得到 $\lceil 500 / 4 \rceil = \mathbf{125\ \mathrm{token}}$（$12.5\ \mathrm{Hz}$）；Ultravox 取 $r = 8$ 一步压至 $6.25\ \mathrm{Hz}$。在 `E02-12` 中，输入 `(2, 100, 16)` 经 $r = 4$ 拼为 `(2, 25, 64)` 后投影为 `(2, 25, 24)`。

**硬切块的跨界割裂局限**：帧堆叠优化极稳、严格保序，但它属于**无重叠硬切块**——如果一个短音素恰好跨在第 $4$ 帧与第 $5$ 帧的交界处，硬切块会把它拦腰斩断，跨块融合只能交给后续大模型。

<a name="sec-2-4-2"></a>

### 2.4.2 第二类：步幅一维卷积与平均池化下采样（Strided Conv1D / AvgPool）

**破解硬切块边界断层**。把核宽 $k$ 设得略大于步幅 $r$（例如 $k = 5, r = 4$），相邻输出 token 之间就会自然共享边界帧，消除硬切块伪影。代表作包括 Qwen-Audio（`arXiv:2311.07919`）、Qwen2-Audio（`arXiv:2407.10759`，步幅 $2$ 平均池化至 $25\ \mathrm{Hz}$）、Qwen3-Omni AuT 与 Voxtral Realtime（因果池化 $p = 4$ 至 $12.5\ \mathrm{Hz}$）。

对输入 $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$，核宽 $k$、步幅 $r$、权重 $\mathbf{W}_{\mathrm{conv}} \in \mathbb{R}^{d_{\mathrm{llm}} \times d_a \times k}$ 的步幅一维卷积为：

$$
\mathbf{Z}_a[b, t, o] = b_o + \sum_{c=1}^{d_a}\sum_{u=0}^{k-1} W_{\mathrm{conv}}[o, c, u]\, \mathbf{H}_a^{\mathrm{pad}}[b,\; r t + u,\; c], \qquad T_a = \left\lfloor \frac{T' + p_L + p_R - k}{r} \right\rfloor + 1
\tag{2-28}
$$

在我们的 $10\ \mathrm{s}$ 锚点上，设定因果左填充 $p_L = k - 1, p_R = 0$ 与 $r = 4$，输出同样为精确的 **`125 token`（$12.5\ \mathrm{Hz}$）**，且 `E02-12` 实测对未来位置注入 $+10.0$ 强扰动后，前 $11$ 帧变化为精确的 **$0.0$**。

**有限序列的末端**。核宽 5 时，第 124 步读 492～496，500 帧中的末三帧未用。若需覆盖尾帧，可在流结束时指定 `flush_tail=True`，右补一个零使第 125 步覆盖 496～500，共 126 步。一般在核宽不小于步长时，右补 $(1-T')\bmod r$ 个零即可。连续分块须保存前 4 帧与全局步幅相位，逐块独立调用会重置两者。仅在流结束时补齐。

**长音频序列膨胀瓶颈**：$12.5\ \mathrm{Hz}$ 虽然流式友好，但在 $10$ 分钟长音频上仍占 $7{,}500$ token，比纯文本长 $5$ 倍。能否把每段局部音频摘要成更少的 token？

<a name="sec-2-4-3"></a>

### 2.4.3 第三类：窗口级 Q-Former 交叉注意力重采样（Window Q-Former）

**用“固定问题清单”做局部摘要**。源于 **BLIP-2**（`arXiv:2301.12597`）与 **Flamingo**（`arXiv:2204.14198`）的全局重采样器，其直觉极其好懂：训练一组可学习的查询向量 $\mathbf{Q}$（就像提前拟好 $N_q$ 个固定问题：“这段里说了什么内容？情绪如何？”），让它们用交叉注意力去检索音频帧并带回定长摘要。但如果全局共享一套查询，遇到比训练时更长的音频，查询会被严重稀释而崩溃。

SALMONN（`arXiv:2310.13289`）提出的窗口级 Q-Former 化解了长度泛化难题：把 $50\ \mathrm{Hz}$ 特征切成 $M_w = \lceil T' / W \rceil$ 个局部窗口 $\mathbf{H}_a^{(w)} \in \mathbb{R}^{W \times d_a}$（典型 $W = 17$ 帧，约 $0.34\ \mathrm{s}$），每窗独立用 $N_q$ 个查询 $\mathbf{Q} \in \mathbb{R}^{N_q \times d_q}$ 做交叉注意力再拼回：

$$
\begin{aligned}
\mathbf{Z}_a^{(w)} &= \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\left(\mathbf{H}_a^{(w)}\mathbf{W}_K\right)^\top}{\sqrt{d_q}}\right)\left(\mathbf{H}_a^{(w)}\mathbf{W}_V\right)\mathbf{W}_O \in \mathbb{R}^{N_q \times d_{\mathrm{llm}}}, \\
\mathbf{Z}_a &= \operatorname{Concat}_{w=1}^{M_w}\!\left(\mathbf{Z}_a^{(w)}\right) \in \mathbb{R}^{B \times (M_w N_q) \times d_{\mathrm{llm}}}
\end{aligned}
\tag{2-29}
$$

在我们的 $10\ \mathrm{s}$（$500$ 帧）锚点上，取 $W = 17, N_q = 1$ 得到 $M_w = \lceil 500 / 17 \rceil = \mathbf{30\ \mathrm{token}}$（等效 $3.0\ \mathrm{Hz}$，与图 97 中列一致）；在 `E02-13` 中 $102$ 帧压至 $6$ token 即 $17\times$ 压缩。

**固定窗口的时间戳模糊与静音冗余**：窗口 Q-Former 有两重代价——一是 $0.34\ \mathrm{s}$ 窗内若有多个快速音节，单个查询会把它们的精确时间戳糊在一起；二是即便用户沉默了三秒，它仍按固定时钟机械产出空窗口 token。

<a name="sec-2-4-4"></a>

### 2.4.4 第四类：CIF / C-Former 内容自适应软积分（Adaptive Variable Rate）

**破解“静音也占坑”的神经元膜电位机制**。借鉴语音识别的**连续积分发放 CIF**（`arXiv:1905.11235`），X-LLM（`arXiv:2305.04160`）提出 **C-Former**：为每一帧预测一个“含金量权重” $\alpha_t \in (0, 1)$——静音帧权重接近 $0$，有效音节帧权重较大。像神经元累积膜电位一样沿时间累加，每当总电位跨过阈值 $\beta_{\mathrm{cif}} = 1.0$，就立刻发放一个对齐词级边界的融合向量！

对特征 $\mathbf{h}_t \in \mathbb{R}^{d_a}$，先算 $\alpha_t = \sigma(\mathbf{w}_\alpha^\top \mathbf{h}_t + b_\alpha) \in (0, 1)$，维护标量累积权重 $a$ 与向量累积器 $\mathbf{c}$（初值为 $0$），逐帧扫描：

$$
\begin{aligned}
&\text{if } a + \alpha_t < \beta_{\mathrm{cif}}: \quad a \leftarrow a + \alpha_t, \qquad \mathbf{c} \leftarrow \mathbf{c} + \alpha_t \mathbf{h}_t, \\
&\text{if } a + \alpha_t \ge \beta_{\mathrm{cif}}: \quad \alpha_{t,1} = \beta_{\mathrm{cif}} - a, \quad \alpha_{t,2} = \alpha_t - \alpha_{t,1}, \\
&\qquad\qquad\qquad\quad \mathbf{z}_j = \frac{1}{\beta_{\mathrm{cif}}}\left(\mathbf{c} + \alpha_{t,1}\mathbf{h}_t\right)\mathbf{W}_p, \quad
a \leftarrow \alpha_{t,2}, \quad \mathbf{c} \leftarrow \alpha_{t,2}\mathbf{h}_t
\end{aligned}
\tag{2-30}
$$

每次发放恰好凑满权重 $\beta_{\mathrm{cif}} = 1.0$，跨界帧按 $(\alpha_{t,1}, \alpha_{t,2})$ 无缝劈给前后两项，全过程几乎处处可微，且严格遵守**权重守恒定理**：

$$
\tilde{L}\,\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=1}^{T'} \alpha_t, \qquad \tilde{L} = \left\lfloor \frac{1}{\beta_{\mathrm{cif}}}\sum_{t=1}^{T'} \alpha_t \right\rfloor
\tag{2-31}
$$

训练期用数量损失 $\mathcal{L}_{\mathrm{qua}} = \left|\sum_{t=1}^{T'} \alpha_t - L_{\mathrm{target}}\right|$ 约束总权重贴近真实字数，因此在我们 $10\ \mathrm{s}$、$25$ 字的锚点句上，它自适应地跳过停顿并吐出 **`~25 token`**（对照图 97 第四列）。

**极小 6 帧手算走查**：设 6 帧权重依次为首帧静音 `0.10`、第一音节 `(0.45, 0.65)`、停顿 `0.10`、第二音节 `(0.55, 0.50)`，阈值 $\beta_{\mathrm{cif}} = 1.0$：

- $t = 0 \to 1$：$a$ 从 $0.10$ 升至 $0.55 < 1$（静音与起音平滑积分）；
- $t = 2$：$0.55 + 0.65 = 1.20 \ge 1$，在 **$t = 2$ 首次发放**（劈分 $0.45 / 0.20$，结转 $a \leftarrow 0.20$）；
- $t = 3 \to 4$：$a$ 依次为 $0.30 \to 0.85 < 1$（跨过句中停顿）；
- $t = 5$：$0.85 + 0.50 = 1.35 \ge 1$，在 **$t = 5$ 第二次发放**，留下尾部残余 $a_{\mathrm{rem}} = 0.35$。

核验守恒：总权重 $2.35 = 2 \times 1.0 + 0.35$，误差严格为 $0.0$（章末练习 `E02-14` 将在更长的双静音段 10 帧序列上进一步检验该守恒律）。CIF 的工程脆弱点在于**推理期缺少真实字数监督**：在强噪声或超长静音中，微小正偏置的 $\alpha_t$ 长时间累积后会触发“幽灵 token”幻觉发放。

<a name="sec-2-4-5"></a>

### 2.4.5 第五类：门控交叉注意力（Gated Cross-Attention / `XATTN-Dense`）

**破解前缀拼接的平方膨胀**。前四类都把音频拼进文本自注意力前缀；面对几十分钟长音频，有没有办法**干脆不让音频占用主干自注意力槽位**？

Audio Flamingo 1（`arXiv:2402.01831`）与 Audio Flamingo 2（`arXiv:2503.03983`）借用 Flamingo 思路，把音频特征 $\mathbf{Z}_a \in \mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$ 放在自注意力外部，仅在交错层通过 $\tanh(\gamma_l)$ 门控的交叉注意力注入文本隐藏状态 $\mathbf{X}_{\mathrm{txt}}^{(l)}$：

$$
\mathbf{Y}_{\mathrm{txt}}^{(l)} = \mathbf{X}_{\mathrm{txt}}^{(l)} + \tanh(\gamma_l)\,\operatorname{Softmax}\!\left(\frac{\left(\mathbf{X}_{\mathrm{txt}}^{(l)}\mathbf{W}_Q\right)\left(\mathbf{Z}_a\mathbf{W}_K\right)^\top}{\sqrt{d_k}}\right)\left(\mathbf{Z}_a\mathbf{W}_V\right)\mathbf{W}_O
\tag{2-32}
$$

**零初始化保护**：训练第 $0$ 步令 $\gamma_l = 0$，由于 $\tanh(0) = 0$，式 (2-32) 精确退化为恒等映射 $\mathbf{Y}_{\mathrm{txt}}^{(l)} \equiv \mathbf{X}_{\mathrm{txt}}^{(l)}$（`E02-15` 实测偏差为精确 $0.0$），保证冻结语言大模型冷启动时不被随机音频噪声冲毁。

比较前缀拼接自注意力与门控交叉注意力的总注意力计算对数：

$$
C_{\mathrm{prefix}} = (L_{\mathrm{txt}} + T_a)^2, \qquad
C_{\mathrm{xattn}} = L_{\mathrm{txt}}^2 + L_{\mathrm{txt}}\, T_a
\tag{2-33}
$$

在前缀模式下，把 $50\ \mathrm{Hz}$ 序列压缩 $r$ 倍时，自注意力 KV 缓存近似降至 $1/r$，二次计算量骤降至 $1/r^2$：

$$
\frac{\mathrm{KV}_{\mathrm{raw}}}{\mathrm{KV}_{r}} = \frac{T' + L_{\mathrm{txt}}}{T'/r + L_{\mathrm{txt}}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r, \qquad
\frac{C_{\mathrm{raw}}}{C_{r}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r^2
\tag{2-34}
$$

而在门控交叉注意力下，文本自注意力的 KV 缓存**完全独立于音频时长 $T_a$**（新增自注意力 token 为 $0$）！下表汇总 `E02-16` 的 **10 分钟长音频（$600\ \mathrm{s}$、$L_{\mathrm{txt}} = 128$）**全口径对比账本：

| 适配器（10 分钟音频，50 Hz 前端） | 音频 token / 速率 | 注意力计算对数 | 相对 50 Hz 算力缩减 | 自注意力 KV（MiB） |
|---|---|---|---|---|
| 无压缩原始 50 Hz 前缀 | $30{,}000$（$50.0\ \mathrm{Hz}$） | $9.08 \times 10^8$ | $1.0\times$ | $3{,}766.0$ |
| **1. Frame-Stack MLP ($r=4$)** | $7{,}500$（$12.5\ \mathrm{Hz}$） | $5.82 \times 10^7$ | $15.6\times$ | $953.5$ |
| **1b. Frame-Stack MLP ($r=8$)** | $3{,}750$（$6.25\ \mathrm{Hz}$） | $1.50 \times 10^7$ | $60.4\times$ | $484.8$ |
| **2. Strided Conv1D ($s=4$)** | $7{,}500$（$12.5\ \mathrm{Hz}$） | $5.82 \times 10^7$ | $15.6\times$ | $953.5$ |
| **3. Window Q-Former ($W=17$)** | $1{,}765$（$2.94\ \mathrm{Hz}$） | $3.58 \times 10^6$ | $253.3\times$ | $236.6$ |
| **4. CIF / C-Former（自适应）** | $2{,}100$（$\sim 3.5\ \mathrm{Hz}$） | $4.96 \times 10^6$ | $182.9\times$ | $278.5$ |
| **5. Gated XATTN（12.5 Hz 外置）** | $7{,}500$（外置 0 前缀） | **$9.76 \times 10^5$** | **$929.7\times$** | **$16.0$** |

![图12 每分钟音频下七种前缀投影方案的 token 压缩量与相对 50 Hz 原始序列的二次自注意力算力节省倍率](../figures/fig12_ch02_projector_compression.png)

**三步读懂图 12**（聚焦前缀注入类投影器的**每分钟 `60 s`** 压缩账本）：

1. **先看左图 (a) 每分钟 token 数（`tokens / 60 s`，越左越紧凑）**：原始 $50\ \mathrm{Hz}$ Whisper 每分钟输出高达 `3,000 tok/min`；主流 $12.5\ \mathrm{Hz}$ 方案（AuT / Voxtral）砍至 `750 tok/min`；MiniCPM-o 4.5（$10\ \mathrm{Hz}$）与 Ultravox（$6.25\ \mathrm{Hz}$）进一步压至 `600` 与 `375 tok/min`；而自适应 CIF 与窗口 Q-Former 直降到 `192` 与 `180 tok/min`。
2. **再看右图 (b) 的对数刻度算力降本（越右省算力越多）**：因自注意力按序列长度平方缩放（式 2-34），$4\times$ 帧率压缩（$12.5\ \mathrm{Hz}$）换来 **`16.0×`** 二次算力节省，$8\times$ 压缩（$6.25\ \mathrm{Hz}$）换来 **`64.0×`**，而窗口 Q-Former（$3.0\ \mathrm{Hz}$）直达 **`277.8×`**。
3. **对照上表看第五类外置方案与架构回调**：上表显示门控交叉注意力还能把 10 分钟自注意力 KV 锁定在 `16.0 MiB`（算力省 `929.7×`）；但 NVIDIA 在 **Audio Flamingo 3**（`arXiv:2507.08128`）中却放弃交叉注意力、回归朴素 **MLP 投影器**——因为外置音频无法在 LLM 全部深层里与文本做多跳推理、图文音穿插与流式对话（详见第 7 章）。

![图13 主流语音与通用音频编码器的原生主干帧率与投影进入大语言模型的最终接口速率对照](../figures/fig13_ch02_audio_encoder_rates.png)

**三步读懂图 13**：

1. **区分灰条与蓝条**：灰条是编码器主干原生帧率，蓝条是经适配器压后送入大语言模型的最终接口速率。绝大多数经典编码器（Whisper、HuBERT、Voxtral、MiniCPM-o 4.5、Ultravox）的灰条都停在 **`50 Hz`**，依靠后级适配器压短序列。
2. **锁定浅绿色的“$12.5\ \mathrm{Hz}$ 流式全模态收敛甜点带”**：无论靠前端原生 $8\times$ 卷积直接输出 $12.5\ \mathrm{Hz}$（Qwen3-Omni AuT、Phi-4-Multimodal、FastConformer / Parakeet），还是靠 $50\ \mathrm{Hz}$ 因果注意力主干后接 $4\times$ 帧拼接 MLP（Voxtral Realtime），蓝条都不约而同汇集在 **`12.5 Hz`（$80\ \mathrm{ms}$/帧）**。
3. **识别两极权衡**：偏右侧 $25\text{–}50\ \mathrm{Hz}$ 保细粒度但显存沉重；最顶部 Ultravox 与 Qwen3.5-Omni 压到 `6.25 Hz` 极致省上下文，却要付出 $160\ \mathrm{ms}$ 帧缓冲代价。

> **全模态桥接：音频编码器如何与视觉编码器（SigLIP 2 / Qwen-ViT）汇入同一主干**。在全模态大模型中，上述 $12.5\text{–}25\ \mathrm{Hz}$ 音频编码器与可变分辨率视觉编码器并行接入同一主干——例如 Qwen2.5-Omni（`arXiv:2503.20215`）承袭 Qwen2-VL 的动态分块 **Qwen-ViT**，而 **Qwen3-Omni**（`arXiv:2509.17765`，见第 4 章图 102）、MiniCPM-o 4.5 与 Gemma 4 统一采用 **SigLIP 2**（`SigLIP2-So400m` 约 `543M`，`arXiv:2502.14786`）。三模态速率悬殊：口语文本约 $2.5\text{–}4\ \mathrm{tok/s}$，低率音频为 $12.5\text{–}25\ \mathrm{tok/s}$，$2\ \mathrm{fps}$ 视频经空间合并后仍达 $130\text{–}500\ \mathrm{tok/s}$。三维时间位置编码（TMRoPE）对齐见第 4 章 §4.3，预训练梯度平衡见第 9 章 §9.4。

---

<a name="sec-2-5"></a>

## 2.5 失效边界、编码器选型与 16 道练习（E02-01 ～ E02-16）

<a name="sec-2-5-1"></a>

### 2.5.1 本章核心机制的一句话可证伪失效边界总账

把本章所有算法从纸面推向线上服务之前，请用以下七条可证伪判据逐项自检：

1. **梅尔标度与归一化错配**：若将 HTK 单位峰值特征与 Slaney 面积归一化特征混用于训练和推理，白噪声高低频比值会立刻偏离 $6.5$ 倍（$+8.1\ \mathrm{dB}$），无需改动模型即可观测到识别率显著下滑。
2. **极低通道梅尔信息坍塌**：将梅尔滤波器数压至 8 通道以下时，40 通道到 8 通道的对数谱距离上升超过 $+21\ \mathrm{dB}$，相邻共振峰与基频谐波混叠，任何后级线性伪逆都无法恢复元音区分度。
3. **伪因果流式前瞻泄漏**：在声称流式的编码器或适配器中若残留任意一层居中卷积或块内双向注意力，仅修改未来帧输入即可在当前及历史输出帧测出非零数值漂移。
4. **纯语音编码器域外失聪与顶层瓶颈**：将仅经语音转写或纯人声 SSL 预训练的 Whisper/HuBERT 单独用于多声部音乐或复合环境声景时，虽然 `Whisper-AT`（`arXiv:2307.03183`）表明冻结 Whisper 编码器内部仍保留环境声线索，但纯 ASR 解码瓶颈或一维时间帧切分仍会带来系统性上限，需并联二维通用音频或音乐编码器。
5. **错选 SSL 顶层提取特征**：在语音内容聚类或语义蒸馏中直接抽取自监督编码器最后一层而非 60%～80% 中高层时，受预训练重构目标回折影响，音素聚类纯度往往低于中高层。
6. **高压缩窗口适配器时间戳模糊**：当窗口 Q-Former 的单窗跨度超过 $0.3\ \mathrm{s}$ 且每窗仅分配 1 个查询时，窗内多个瞬态声学事件的精确起止时间发生不可逆混合，无法胜任词级时间戳或毫秒级打断决策。
7. **CIF 推理期长度缩放失配**：在强噪声或长静音音频上运行无外部长度约束的 CIF 适配器时，若背景帧权重 $\alpha_t$ 存在微小正向偏置，长时长累积超过 $\beta_{\mathrm{cif}}$ 会触发虚假 token 发放。

<a name="sec-2-5-2"></a>

### 2.5.2 工程选型矩阵：不同场景如何搭配编码器与适配器

结合前四节的数学特性与成本账，下表给出五类典型业务场景的推荐选型起点（定量基准分数与四条评测红线详见第 14 章）：

| 目标应用场景 | 推荐听觉前端与编码器 | 推荐跨模态适配器 | 目标输出帧率 | 核心权衡依据与跨章衔接 |
|---|---|---|---|---|
| **高精多语种语音转写与 LLM-ASR** | Whisper-v3-turbo / SenseVoice / FastConformer | Frame-Stack MLP ($r=4$ 或 $r=5$) 或 LFR | 10～16.7 Hz | 保持帧级对齐、训练简单稳定；解码与后处理见第 5 章 |
| **通用音频理解（语音+音乐+音效）** | Qwen3-Omni AuT 或 Whisper + BEATs / EAT 双路 | 轻量 MLP / 步幅 Conv（或超长音频用窗口 Q-Former） | 3～12.5 Hz | 二维频谱块补齐多声部环境音盲区；推理与 CoT 见第 7 章 |
| **低延迟流式转写与全双工语音交互** | Voxtral Realtime 因果编码器 / 因果 FastConformer | `4×` 帧拼接 MLP（`1280×4→3072`）/ 因果步幅 Conv | 12.5 Hz（80 ms） | 按组末帧标时可避免使用未来帧，全双工调度见第 11～12 章 |
| **超长录音（10 分钟～数小时）问答** | AuT 动态窗口 / 滑窗 CLAP / Whisper 分块 | 高倍率 MLP ($r=8$) / Window Q-Former / XATTN-Dense | 2.9～6.25 Hz | 控制 KV 缓存与平方注意力爆炸；服务期优化见第 13 章 |
| **离散神经音频编解码器的语义教师** | 冻结 WavLM（中高层）或 w2v-BERT 2.0 / SenseVoice | 层加权融合或中间层直接抽特征 | 25～50 Hz | 优先取 60%～80% 音素纯度峰值层；蒸馏细节见第 3 章 |

<a name="sec-2-5-3"></a>

### 2.5.3 本章 16 道零 GPU 动手练习（`E02-01` ～ `E02-16`）

在仓库根目录运行以下命令，即可在普通笔记本 CPU 上约 $0.2\ \mathrm{s}$ 内一次性复现全部 16 道确定性实验（所有代码核位于 `codes/chapters/ch02/core/`）：

```bash
.venv/bin/python -m codes.chapters.ch02.chapter02_experiments
.venv/bin/python -m codes.chapters.ch02.examples.generate_ch02_audio --check
```

以下 $16$ 道练习按**四阶渐进路线**编排，建议每道题先独立停笔推算 $2$ 分钟，再依次展开提示与参考答案核对：

| 练习层级 | 涵盖题号 | 核心训练主题 | 建议方式 |
|---|---|---|---|
| **第 1 阶 · 时频前端入门** | [E02-01](#e02-01)～[E02-04](#e02-04) | HTK/Slaney 标度倾斜、STFT WOLA、DCT-II 去相关与声学物理探针 | 纸笔手算 + CPU 复现 |
| **第 2 阶 · 卷积与流式因果** | [E02-05](#e02-05)～[E02-08](#e02-08) | 步幅递推、波形感受野、因果 vs 居中区间与朴素平均失真 | 逐层递推手算 |
| **第 3 阶 · 自监督表征机理** | [E02-09](#e02-09)～[E02-11](#e02-11) | $k$-means++ 惯量、InfoNCE 正交红线与 HuBERT 分层倒 U 纯度 | 公式推导 + 零 GPU 仿真 |
| **第 4 阶 · 适配器与算力账本** | [E02-12](#e02-12)～[E02-16](#e02-16) | 因果泄漏单测、窗口 Q-Former、CIF 守恒、零门控与 10 分钟 KV 账本 | 端到端系统核算 |

<a id="e02-01"></a>

#### E02-01：128 通道 HTK/Slaney 梅尔滤波器组空带陷阱（`N_fft=256/400/512`）与 `N_fft=1024` 修复

**题目**（手算 + 零 GPU 核验）：现代音频底座（Audio-MAE、Whisper v3、Qwen3-Omni AuT）普遍把梅尔通道扩至 $K_{\mathrm{mel}} = 128$（$f_s = 16\ \mathrm{kHz}$，通带 $[0, 8{,}000]\ \mathrm{Hz}$）。

依据式 `(2-2)`～`(2-4)` 计算：（1）在 HTK 全对数标度与 Slaney 分段线性标度下，第 0 号三角滤波器 $(f_0, f_2)$ 的**完整底宽** $W_0 = f_2 - f_0$ 各为多少？（2）分别检验 $N_{\mathrm{fft}} \in \{256, 400, 512\}$（对应 $\Delta f \in \{62.5,\; 40.0,\; 31.25\}\ \mathrm{Hz}$）时，HTK 与 Slaney 各产生多少个**全零空三角滤波器**？为什么 `N_fft=400` 下 HTK 空 4 带而 Slaney 恰好为 0 带，但在 $16\ \mathrm{ms}$ 短窗 `N_fft=256` 下 Slaney 也会空 13 带？

（3）零填充至 $N_{\mathrm{fft}} = 1{,}024$ 后两套标度的空带数及平坦白噪声顶/底 $1/4$ 通道均值比各是多少？

<details>
<summary>💡 提示</summary>

1. 对第 $b$ 带，若存在整数频点 $k$ 满足 $f_b<k\Delta f<f_{b+2}$，该行就非空。底宽大于网格间距足以保证非空。宽度更小时看位置，例如间距 40 Hz，开区间 (39, 41) Hz 仍含 40 Hz，(0, 40) Hz 只有端点落在网格上。
2. HTK 在 $8{,}000\ \mathrm{Hz}$ 为 $2840.0237\ \mathrm{mel}$（$\Delta m \approx 22.0157\ \mathrm{mel}$），首节点 $f_1 \approx 13.81\ \mathrm{Hz}$、第二节点 $f_2 \approx 27.89\ \mathrm{Hz}$；而 Slaney 在 $1\ \mathrm{kHz}$ 以下恒定线性，每步 $\approx 23.3828\ \mathrm{Hz}$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **（1）128-Mel 首三角完整底宽**：HTK 首步 $13.8088\ \mathrm{Hz}$、首三角底宽 $W_{\mathrm{HTK},0} = \mathbf{27.8901\ \mathrm{Hz}}$；Slaney 线性区首步 $23.3828\ \mathrm{Hz}$、首三角底宽 $W_{\mathrm{Slaney},0} = 2 \times 23.3828 = \mathbf{46.7655\ \mathrm{Hz}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **（2）逐带枚举**。按 `N_fft = 256 / 400 / 512 / 1024` 排列，HTK 空带数为 **14 / 4 / 1 / 0**，Slaney 为 **13 / 0 / 0 / 0**。400 点时首个 HTK 三角形止于 27.89 Hz，未及首个正频点 40 Hz，Slaney 最窄底宽 46.77 Hz 已跨过一步。
- **（3）`N_fft = 1024` 零填充修复**：$\Delta f_{1024} = \mathbf{15.625\ \mathrm{Hz}} < 27.8901\ \mathrm{Hz}$，两套标度空滤波器全部归零（**$0$ 个**）；平坦白噪声下 Slaney 顶/底 $1/4$ 通道均值比为 **$1.001\times$**，而 HTK 等峰高高达 **$6.525\times$**。

</details>

<a id="e02-02"></a>

#### E02-02：STFT 汉宁窗 WOLA 完美重建与频率分辨率网格

**题目**（手算 + 零 GPU 核验）：在 $f_s = 16\ \mathrm{kHz}$ 下生成 $80$ 帧连续浊音元音轨迹，总长 $N = 400 + 79 \times 160 = 13{,}040$ 采样点（约 $0.815\ \mathrm{s}$），采用 $N_{\mathrm{fft}} = 400$、帧移 $H = 160$ 的周期 Hann 窗做实数 STFT 与加权叠加逆变换。求复数谱矩阵形状、内部区间 $[400, N-400)$ 的最大绝对重建误差，以及 $N_{\mathrm{fft}} \in \{256, 512, 1024\}$ 对应的频点间隔 $\Delta f$。

<details>
<summary>💡 提示</summary>

1. 实信号傅里叶谱共轭对称，只保留非负频率 $N_{\mathrm{fft}}/2 + 1$ 个频点；频点间隔 $\Delta f = f_s / N_{\mathrm{fft}}$。
2. **易错点**：不要把 $N_{\mathrm{bins}}$ 错算成 $N_{\mathrm{fft}}/2 = 200$，会漏掉 $0\ \mathrm{Hz}$ 直流或奈奎斯特频点；另外只检验内部 WOLA 归一化稳态区，避开首尾各 $400$ 点的边界截断。

</details>

<details>
<summary>🔑 关键一步</summary>

- **谱形状与 WOLA 重建误差**：非负频点数 $400/2 + 1 = 201$，时间帧数 $80$，故复谱矩阵形状为 **$201 \times 80$**；内部区按逐点窗平方和归一化（不依赖 COLA），最大重建误差仅 **$3.33 \times 10^{-16}$**（双精度机器零）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **时频分辨网格**：$\Delta f$ 依次为 **$62.50\ \mathrm{Hz}$**（256 点）、**$31.25\ \mathrm{Hz}$**（512 点）与 **$15.625\ \mathrm{Hz}$**（1024 点，脚本输出 $15.62\ \mathrm{Hz}$）。

</details>

<a id="e02-03"></a>

#### E02-03：正交 DCT-II 矩阵与 39 维 MFCC 协方差去相关验证

**题目**（零 GPU 代码实验）：在 `E02-02` 的 $80$ 帧 $16\ \mathrm{kHz}$ 语音上提取 $40$ 频带对数梅尔谱（$N_{\mathrm{fft}} = 400, H = 160$），按式 (2-6) 构造 $40 \times 40$ 正交 DCT-II 矩阵 $\mathbf{C}$，按式 (2-7) 取 $W_\Delta = 2$ 拼接前 $13$ 维静态倒谱及其 $\Delta$、$\Delta^2$ 构成 39 维 MFCC。验证 $\|\mathbf{C}\mathbf{C}^\top - \mathbf{I}_{40}\|_\infty$、39 维矩阵形状，以及式 (2-8) 非对角协方差范数比的变化。

<details>
<summary>💡 提示</summary>

1. 运行 `chapter02_experiments` 核验样本协方差矩阵旋转前后的 $\rho_{\mathrm{off}}(\mathbf{\Sigma})$。
2. **易错点**：DCT-II 第 $0$ 行缩放系数是 $\sqrt{1/K_{\mathrm{mel}}}$，第 $c \ge 1$ 行是 $\sqrt{2/K_{\mathrm{mel}}}$；漏掉第 $0$ 行区别会破坏矩阵正交性。

</details>

<details>
<summary>🔑 关键一步</summary>

- **正交性与维度**：$40 \times 40$ DCT-II 矩阵正交误差 $\max|\mathbf{C}\mathbf{C}^\top - \mathbf{I}_{40}| = \mathbf{5.06 \times 10^{-15}}$；拼接静态、一阶与二阶差分后形成 **$39 \times 80$** 特征矩阵。

</details>

<details>
<summary>✅ 最终答案</summary>

- **去相关效果**：非对角协方差范数比从原始对数梅尔谱的 **$0.9225$** 降至 DCT-II 旋转后的 **$0.7821$**（弗罗贝尼乌斯范数严格守恒）。

</details>

<a id="e02-04"></a>

#### E02-04：帧能量、自相关基频追踪与 40/8 通道梅尔反演探针

**题目**（零 GPU 代码实验）：在 $f_s = 16\ \mathrm{kHz}$ 的 $0.815\ \mathrm{s}$ 四元音浊音信号（真值基频 $f_0(t) = 150 + 25\sin(2\pi \cdot 1.2 t)\ \mathrm{Hz}$）上运行三项探针：（1）用 $N_{\mathrm{win}} = 400, H = 160$ 按式 (2-9) 求平均帧 RMS 能量（$\mathrm{dB}$）；

（2）用 $N_{\mathrm{win}} = 512, H = 160$ 按式 (2-10) 做自相关与抛物线插值估计基频，求浊音占比与 $f_0$ 平均绝对误差；（3）按式 (2-11) 对 $40$ 与 $8$ 通道梅尔谱做阻尼伪逆加 $16$ 轮 Griffin-Lim 还原，比较对数谱距离（$\mathrm{LSD}$）。

<details>
<summary>💡 提示</summary>

1. 基频在 $125\text{–}175\ \mathrm{Hz}$ 波动，对应 $16\ \mathrm{kHz}$ 周期滞后 $m \in [91, 128]$ 采样点；注意寻找满足 $r_\ell[m] \ge 0.92\max r_\ell$ 的**最早局部峰**以防半倍频误判。
2. **易错点**：Griffin-Lim 前须在幅度谱两端补静音帧再截回原长，防止 Hann 窗边界平方和趋零触发数值爆炸。

</details>

<details>
<summary>🔑 关键一步</summary>

- **（1）能量与基频**：平均帧 RMS 能量为 **$-12.56\ \mathrm{dB}$**；浊音检出占比 **$1.0$**（$100\%$），抛物线插值将基频平均绝对误差压至 **$0.092\ \mathrm{Hz}$**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **（2）梅尔反演失真**：$40$ 通道反演对数谱距离为 **$26.428\ \mathrm{dB}$**，压缩至 $8$ 通道后恶化至 **$47.777\ \mathrm{dB}$**（退化 $+21.35\ \mathrm{dB}$）。

</details>

<a id="e02-05"></a>

#### E02-05：Qwen3.5-Omni AuT 四级二维梅尔卷积 $16\times$ 下采样与波形感受野

**题目**（纯手算 + 核验）：新一代超低帧率听觉前端（如 Qwen3.5-Omni AuT $6.25\ \mathrm{Hz}$ 档）在 $100\ \mathrm{Hz}$ 梅尔谱：$16\ \mathrm{kHz}$ PCM，STFT 窗长 $N_{\mathrm{win}} = 400$ 点 / $25\ \mathrm{ms}$，帧移 $H = 160$ 点 / $10\ \mathrm{ms}$之上串联 **4 层居中二维卷积 `Conv2D(k=(3,3), s=(2,2), d=(1,1))`**。

利用式 `(2-12)`、`(2-13)`、`(2-16)` 与 `(2-17)` 手算：（1）4 层后的时间累积步幅 $S_4$、输出 token 帧率与帧移毫秒数；（2）梅尔时间轴与频率轴感受野 $(R_{4,t}, R_{4,f})$；（3）折算回 $16\ \mathrm{kHz}$ 原始波形的感受野采样点数 $R_{\mathrm{wav}}$、毫秒数与相邻输出 token 的重叠时长。

<details>
<summary>💡 提示</summary>

1. 4 层 $(k=3, s=2, d=1)$ 的前缀步幅依次为 $S_0=1, S_1=2, S_2=4, S_3=8$，最终 $S_4 = 16$。
2. **易错点**：把梅尔帧感受野 $R_{\mathrm{mel}}$ 换算回波形采样点时，必须用式 `(2-17)` $R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1) H$，不要直接写成 $R_{\mathrm{mel}} \times H$ 而漏掉首帧窗长多出的 $N_{\mathrm{win}} - H = 240$ 点（$15\ \mathrm{ms}$）！

</details>

<details>
<summary>🔑 关键一步</summary>

- **（1）累积步幅与输出帧率**：$S_4 = 2^4 = \mathbf{16}$（梅尔帧），输出帧率为 $100\ \mathrm{Hz} / 16 = \mathbf{6.25\ \mathrm{Hz}}$，对应步移 $16 \times 10 = \mathbf{160.0\ \mathrm{ms}}$（$2{,}560$ 采样点）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **（2）二维梅尔感受野**：时间与频率维对称递推，$R_{4,t} = R_{4,f} = 1 + 2 \times (1 + 2 + 4 + 8) = \mathbf{31}$（$31$ 帧梅尔时间 $\times 31$ 个梅尔频带）。
- **（3）原始波形感受野与帧间重叠**：代入式 `(2-17)` 得 $R_{\mathrm{wav}} = 400 + (31 - 1) \times 160 = \mathbf{5{,}200}$ 采样点，即 $5{,}200 / 16 = \mathbf{325.0\ \mathrm{ms}}$；相邻 $6.25\ \mathrm{Hz}$ 输出 token 之间的波形视野重叠高达 $325.0 - 160.0 = \mathbf{165.0\ \mathrm{ms}}$。

</details>

<a id="e02-06"></a>

#### E02-06：Whisper 编码器与 SenseVoice LFR 前端的帧率及波形视野对比

**题目**（纯手算 + 核验）：两者均接收 $16\ \mathrm{kHz}$ 语音经 $N_{\mathrm{win}} = 400$（$25\ \mathrm{ms}$）、$H = 160$（$10\ \mathrm{ms}$）提取的 $100\ \mathrm{Hz}$ 80 维梅尔/Fbank 谱。Whisper 前端为两层居中卷积 `[(3, 1, 1), (3, 2, 1)]`；SenseVoice 采用低帧率帧拼接 LFR（窗宽 $m = 7$、步幅 $n = 6$）。用式 (2-12)、(2-13) 与式 (2-17) 计算两者输出帧率、帧移、波形感受野时长，以及 LFR 拼接后的通道维。

<details>
<summary>💡 提示</summary>

1. 先把梅尔帧看作输入序列算出 $R_{\mathrm{mel}}$，再用式 (2-17) $R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)H$ 换算回波形采样点。
2. **易错点**：不要把 $R_{\mathrm{mel}}$ 帧直接乘以 $H = 160$——首帧宽度是 $N_{\mathrm{win}} = 400$ 而不是 $160$，漏算会凭空少 $240$ 个采样点（$15\ \mathrm{ms}$）。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Whisper 编码器**：步幅 $2 \Rightarrow \mathbf{50.0\ \mathrm{Hz}}$（$20.0\ \mathrm{ms}$）；$R_{\mathrm{mel}} = 1 + 2\cdot 1 + 2\cdot 1 = 5$ 帧，波形感受野 $400 + 4\times 160 = \mathbf{1{,}040}$ 点（**$65.0\ \mathrm{ms}$**）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **SenseVoice LFR**：步幅 $6 \Rightarrow \mathbf{16.67\ \mathrm{Hz}}$（$60.0\ \mathrm{ms}$）；$R_{\mathrm{mel}} = 7$ 帧，波形感受野 $400 + 6\times 160 = \mathbf{1{,}360}$ 点（**$85.0\ \mathrm{ms}$**）；拼接通道维 $7 \times 80 = \mathbf{560}$。

</details>

<a id="e02-07"></a>

#### E02-07：Qwen3-Omni AuT 二维下采样 vs. Voxtral Realtime 严格因果前端

**题目**（纯手算 + 核验）：两者均输入 $100\ \mathrm{Hz}$ 梅尔谱（$N_{\mathrm{win}} = 400, H = 160, f_s = 16\ \mathrm{kHz}$）并以 $12.5\ \mathrm{Hz}$ 对接主干。AuT 采用三层居中二维卷积，核宽 $(3, 3)$、步幅 $(2, 2)$、空洞 $(1, 1)$。

Voxtral Realtime（`arXiv:2602.11298`）入口采用两层严格因果卷积 Stem `[(3, 1, 1), (3, 2, 1)]` 降至 $50\ \mathrm{Hz}$，经 32 层 `750` 帧（$15.0\ \mathrm{s}$）因果滑窗注意力后，出口用 `4×` 帧拼接 MLP（`1280×4 → 3072`）降至 $12.5\ \mathrm{Hz}$。按式 (2-15)～(2-18) 求 AuT 的二维谱域与波形视野，以及 Voxtral Realtime 入口因果 Stem 的局部波形视野、卷积前瞻与最终接口步长。

<details>
<summary>💡 提示</summary>

1. 不可跳过中间 32 层 $15.0\ \mathrm{s}$ 因果自注意力把出口 `4×` 帧拼接硬串进入口卷积递推——纯卷积感受野仅对入口 2 层因果 Stem `[(3, 1, 1), (3, 2, 1)]` 计算。
2. **易错点**：Voxtral Realtime 虽是零卷积与零注意力前瞻（$L_{\mathrm{la}} = 0$），但出口 `4×` 帧拼接到 $12.5\ \mathrm{Hz}$ 仍固有 $80\ \mathrm{ms}$ 的单步凑帧步长 $T_{\mathrm{hop}}$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Qwen3-Omni AuT**：累积步幅 $2^3 = 8 \Rightarrow 12.5\ \mathrm{Hz}$；时频双轴梅尔感受野均为 $1 + 2(1+2+4) = \mathbf{15}$ 帧/频带，折合波形 $400 + 14\times 160 = \mathbf{2{,}640}$ 点（**$165.0\ \mathrm{ms}$**）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Voxtral Realtime**：入口 2 层因果 Stem 步幅 $1\times 2 = 2 \Rightarrow 50\ \mathrm{Hz}$，谱域感受野 $R_{\mathrm{mel}} = 1 + 2\cdot 1 + 2\cdot 1 = \mathbf{5}$ 帧，折合局部波形感受野 $400 + 4\times 160 = \mathbf{1{,}040}$ 点（**$65.0\ \mathrm{ms}$**），左填充令卷积前瞻严格为 **$0.0\ \mathrm{ms}$**；经 32 层 $15.0\ \mathrm{s}$ 因果滑窗注意力后，出口 `4×` 帧拼接输出 **$12.5\ \mathrm{Hz}$（$80.0\ \mathrm{ms}$ 步长）**。

</details>

<a id="e02-08"></a>

#### E02-08：因果与居中填充的输入区间差异及朴素时间下采样失真

**题目**（手算 + 零 GPU 核验）：考察三层一维卷积链 `[(3, 2, 1)] × 3`（$S_3 = 8, R_3 = 15$）。（1）依据式 (2-14) 与式 (2-15)，求严格因果填充与居中填充在输出步 $t = 2$ 时依赖的精确输入下标区间 $[n_{\min}(2), n_{\max}(2)]$ 及右前瞻帧数；（2）在 `E02-02` 的 $80$ 帧 $100\ \mathrm{Hz}$ 幅度谱上，用朴素分段均值下采样至 $50\ \mathrm{Hz}$ 与 $12.5\ \mathrm{Hz}$ 再重复还原，求相对弗罗贝尼乌斯幅度误差。

<details>
<summary>💡 提示</summary>

1. 累积左填充 $P_3 = p_1^{\mathrm{left}}\cdot 1 + p_2^{\mathrm{left}}\cdot 2 + p_3^{\mathrm{left}}\cdot 4$；因果每层 $p^{\mathrm{left}} = 2$，居中每层 $p^{\mathrm{left}} = 1$。
2. **易错点**：代入式 (2-14) 时右端点是 $S_3 t - P_3 + R_3 - 1$，别忘减 $1$；可对照 [第 0 章图 145](00_math-foundations.md#sec-0-2-3) 验证因果零右漏。

</details>

<details>
<summary>🔑 关键一步</summary>

- **（1）输入闭区间**：$t = 2$ 对应名义位置 $S_3 t = 16$。严格因果模式 $P_3 = 14$，前瞻 **$0$ 帧**，区间为 **`[2, 16]`**；居中模式 $P_3 = 7$，前瞻 **$7$ 帧**，区间为 **`[9, 23]`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **（2）朴素平均失真**：$2\times$ 降采至 $50\ \mathrm{Hz}$ 的相对幅度误差为 **$0.1196$**，$8\times$ 降采至 $12.5\ \mathrm{Hz}$ 暴涨至 **$0.3570$**（呼应 §2.1.5 音频反例 `ch02_stride_12hz.wav`）。

</details>

<a id="e02-09"></a>

#### E02-09：确定性 $k$-means++ 惯量单调下降与四元音聚类纯度

**题目**（零 GPU 代码实验）：将 `E02-03` 得到的 $80 \times 40$ 对数梅尔谱（$4$ 个合成元音各占连续 $20$ 帧）作为输入，以固定种子 `2026` 和 $K = 4$ 运行 $k$-means++ 初始化与 Lloyd 迭代（式 2-19）。核验迭代收敛步数、初始与终止惯量是否单调下降，并按式 (2-20) 计算元音聚类纯度。

<details>
<summary>💡 提示</summary>

1. 运行 `chapter02_experiments` 观察每步迭代的惯量列表；聚类纯度不受簇编号置换影响，对每个簇取占优真类帧数再求和除以 $80$。
2. **易错点**：纯度并非分类准确率，不能要求簇 0 一定对应元音 0。

</details>

<details>
<summary>🔑 关键一步</summary>

- **单调收敛**：算法仅需 **$3$ 步**完全收敛，类内平方和惯量从初始 **$19{,}467.87$** 严格单调降至 **$7{,}392.66$**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **聚类纯度**：原始梅尔特征的四元音聚类纯度为 **$0.70$**（$70\%$）。

</details>

<a id="e02-10"></a>

#### E02-10：wav2vec 2.0 掩码对比 InfoNCE 与正交退化极限

**题目**（纯手算 + 核验）：依据式 (2-21) 的 wav2vec 2.0 掩码对比损失，设负样本数 $N_{\mathrm{neg}} = 3$、温度 $\kappa = 0.1$。分别手算两种构型下的损失值（$\mathrm{nats}$）：（1）上下文向量与正样本余弦相似度 $1.0$、与 $3$ 个负样本均为 $0.0$；（2）上下文向量与正负样本全部正交，验证其是否严格等于式 (2-22) 的 $\ln(1 + N_{\mathrm{neg}})$。

<details>
<summary>💡 提示</summary>

1. 把余弦相似度除以 $\kappa = 0.1$ 得到 logits，再套 $-\ln\frac{e^{l_+}}{e^{l_+} + \sum e^{l_-}}$。
2. **易错点**：注意单位是自然对数 $\mathrm{nats}$ 而非以 $2$ 为底的 $\mathrm{bits}$；$\ln(1 + 3e^{-10}) \approx 3e^{-10} \approx 0.000136$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **（1）完全对齐**：logits 为 $(10, 0, 0, 0)$，损失 $\ln(1 + 3e^{-10}) \approx \mathbf{0.000136\ \mathrm{nats}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **（2）正交退化极限**：全部 logits 为 $0$，均匀概率 $1/4$，损失严格等于 $\ln 4 \approx \mathbf{1.386294\ \mathrm{nats}}$，与理论式偏差严格为 $0.0$。

</details>

<a id="e02-11"></a>

#### E02-11：HuBERT 掩码交叉熵与浅、中、顶三层表征纯度演化

**题目**（零 GPU 代码实验）：构造 $T = 64$ 帧、含 $4$ 种音素与 $4$ 位说话人正交组合的合成表征，设定浅层说话人权重 $0.85$、中层音素权重 $0.85$、顶层叠加噪声与声学回流（权重 $0.65$）。按式 (2-23) 对中层偶数掩码帧计算 $T_{\mathrm{hub}} = 0.1$ 的 HuBERT 交叉熵，并对三层分别做 $K = 4$ 聚类，对比音素纯度与说话人纯度的层级演化。

<details>
<summary>💡 提示</summary>

1. 四类标签的最大占比至少为 0.25。逐簇求最大值再累加，随机分簇的样本纯度也可能高于这个下界。
2. **易错点**：本题是 3 层 4 音素最小可控探针，不要把本题数值与图 11（12 层 12 音素仿真，`89.2%→40.6%`）混淆。

</details>

<details>
<summary>🔑 关键一步</summary>

- **掩码交叉熵**：中层在 $32$ 个掩码偶数帧上的平均交叉熵仅 **$0.0111\ \mathrm{nats}$**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **层级演化**。以种子 2026 合成 64 帧，各层以种子 7 分四簇。复用同一层的指派，浅、中、顶层音素多数票为 16、64、51，纯度为 `0.2500 → 1.0000 → 0.7969`。说话人多数票为 64、16、25，纯度为 `1.0000 → 0.2500 → 0.390625`。

</details>

<a id="e02-12"></a>

#### E02-12：帧堆叠 MLP 与严格因果步幅 Conv1D 的未来泄漏测试

**题目**（手算 + 零 GPU 单测）：输入特征形状为 $(B = 2, T' = 100, d_a = 16)$，目标维度 $d_{\mathrm{llm}} = 24$、下采样倍率 $r = 4$。（1）按式 (2-27) 的帧堆叠 MLP（隐层 $32$ 维）与式 (2-28) 的严格因果卷积（核宽 $k = 5$、步幅 $r = 4$），求两者输出形状；（2）在原始输入 $t \ge 41$ 处全部注入 $+10.0$ 强扰动，检验因果卷积前 $11$ 个输出步（下标 $0 \sim 10$）的最大绝对变化量。（3）若需保留尾帧，流结束时应补几个零？

<details>
<summary>💡 提示</summary>

1. 严格因果卷积设 $p_L = k - 1 = 4, p_R = 0$，代入式 (2-28) 检查输出帧数 $T_a$。
2. 第 $t = 10$ 个输出步在未填充原序列上的最右访问下标是 $r \cdot t = 4 \times 10 = 40$，恰好停在扰动起点 $41$ 之前！

</details>

<details>
<summary>🔑 关键一步</summary>

- **（1）输出形状**：帧堆叠 MLP 与因果步幅卷积均输出 **`(2, 25, 24)`**（因果卷积 $\lfloor (100 + 4 - 5)/4 \rfloor + 1 = 25$）。（3）最后一步只读到第 96 号输入。结束时右补 1 帧零，形状变为 `(2, 26, 24)`。

</details>

<details>
<summary>✅ 最终答案</summary>

- **（2）零未来泄漏**：前 $11$ 个输出步（$0 \sim 10$）仅访问 $t \le 40$，最大绝对变化严格为 **`0.0`**。

</details>

<a id="e02-13"></a>

#### E02-13：SALMONN 风格窗口 Q-Former 压缩比与注意力归一化

**题目**（纯手算 + 核验）：给定长度 $T' = 102$ 帧、通道 $d_a = 16$ 的单条音频特征，按式 (2-29) 构造窗口级 Q-Former：窗宽 $W = 17$ 帧，每窗共享 $N_q = 1$ 个可学习查询向量（$d_q = 12$），输出投影至 $d_{\mathrm{llm}} = 24$。求输出张量形状、时间压缩倍率以及第 $0$ 窗口交叉注意力权重之和。

<details>
<summary>💡 提示</summary>

1. 先算窗口数 $M_w = \lceil T' / W \rceil$，再乘以每窗查询数 $N_q$ 得输出序列长度。
2. **易错点**：交叉注意力 Softmax 沿被查询的 $W = 17$ 个音频键维归一化，权重和恒为 $1.0$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **形状与压缩比**：$M_w = 102 / 17 = 6$ 个窗口，输出形状 **`(1, 6, 24)`**，时间压缩倍率 **$17.0\times$**（$50\ \mathrm{Hz}$ 前端等效压至 $2.94\ \mathrm{Hz}$）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **注意力守恒**：第 $0$ 窗口内 $17$ 帧权重之和严格等于 **$1.0$**。

</details>

<a id="e02-14"></a>

#### E02-14：CIF 自适应静音跳过与权重精确守恒验证

**题目**（纯手算 + 核验）：给定 $T' = 10$ 帧权重序列 $\boldsymbol{\alpha} = [0.05, 0.05, 0.05, 0.40, 0.50, 0.30, 0.05, 0.05, 0.60, 0.70]$，阈值 $\beta_{\mathrm{cif}} = 1.0$。按式 (2-30) 与式 (2-31) 逐帧手算累积器 $a$，给出总权重、发射 token 数、触发帧下标、尾部残余权重与守恒误差。

<details>
<summary>💡 提示</summary>

1. 每次跨越 $1.0$ 时，记得把超出部分 $\alpha_{t,2} = a + \alpha_t - 1.0$ 结转进下一轮累积器 $a$，不要清零丢弃！
2. 全部扫描完后，用 $\tilde{L} \cdot 1.0 + a_{\mathrm{rem}} = \sum \alpha_t$ 交叉验算。

</details>

<details>
<summary>🔑 关键一步</summary>

- **逐帧发射**：前 $3$ 帧静音累积 $0.15$ 跳过；$t = 3 \to 4$ 达 $1.05$ 在 **`t = 4`** 首次发射（结转 $0.05$）；$t = 5 \sim 7$ 累积至 $0.45$；$t = 8$ 达 $1.05$ 在 **`t = 8`** 第二次发射（结转 $0.05$）；末帧 $t = 9$ 累计残余 **$a_{\mathrm{rem}} = 0.75$**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **守恒核验**：总权重 **$2.75$**，发射 **$\tilde{L} = 2$** 个 token（索引 `[4, 8]`），$2 \times 1.0 + 0.75 = 2.75$，误差为 **$0.0$**。

</details>

<a id="e02-15"></a>

#### E02-15：门控交叉注意力 XATTN-Dense 的零初始化恒等性检验

**题目**（手算 + 零 GPU 核验）：参照式 (2-32)，给定文本隐藏状态 $(B = 1, L_{\mathrm{txt}} = 8, d_{\mathrm{llm}} = 16)$ 与音频上下文 $(B = 1, T_a = 25, d_{\mathrm{llm}} = 16)$。分别在标量门控 $\gamma = 0.0$ 与 $\gamma = 0.8$ 下执行前向计算，求输出相对原文本隐藏状态的最大绝对变化量及交叉注意力矩阵形状。

<details>
<summary>💡 提示</summary>

1. $\gamma = 0$ 时直接用 $\tanh(0) = 0$ 判定结果，无需展开注意力矩阵。
2. 交叉注意力由文本查询音频，故矩阵形状是 $(L_{\mathrm{txt}}, T_a)$ 而非 $(T_a, L_{\mathrm{txt}})$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **零初始化（$\gamma = 0.0$）**：$\tanh(0) = 0$，输出相对原文本隐藏状态最大变化严格为 **$0.0$**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **开启注入（$\gamma = 0.8$）**：$\tanh(0.8) \approx 0.6640$，最大隐状态变化 **$0.43639$**；交叉注意力矩阵形状为 **`8 × 25`**。

</details>

<a id="e02-16"></a>

#### E02-16：全章综合——10 分钟音频下五类适配器的算力与 KV 缓存总账

**题目**（纯手算 + 系统核验）：一段 $10$ 分钟（$600\ \mathrm{s}$）语音经 $50\ \mathrm{Hz}$ 编码器输出原始帧流，配 $L_{\mathrm{txt}} = 128$ 文本 token 进入 GQA 主干。该主干含 $L = 32$ 层、$H_{\mathrm{kv}} = 8$ 键值头、$d_h = 128$，FP16 下单 token 占 $128\ \mathrm{KiB}$。

按式 (2-33) 与式 (2-34) 核算原始 $50\ \mathrm{Hz}$、$4\times$ MLP（$12.5\ \mathrm{Hz}$）、窗口 Q-Former（$W = 17, N_q = 1$）及门控交叉注意力（$12.5\ \mathrm{Hz}$ 外置 KV）的音频 token 数、注意力缩减比与自注意力 KV 显存（$\mathrm{MiB}$）。

<details>
<summary>💡 提示</summary>

1. 单 token KV 缓存 $= 2 \times 32 \times 8 \times 128 \times 2\ \mathrm{B} = 131{,}072\ \mathrm{B} = 128\ \mathrm{KiB} = 0.125\ \mathrm{MiB}$。
2. **易错点**：门控交叉注意力中，主干自注意力只包含 $L_{\mathrm{txt}} = 128$ 个文本 token，音频 $7{,}500$ 帧只参与跨层交叉项 $L_{\mathrm{txt}} T_a$，不进入自注意力平方项与主干 KV 缓存。

</details>

<details>
<summary>🔑 关键一步</summary>

- **无压缩 $50\ \mathrm{Hz}$ 基线**：音频 $30{,}000$ token，总长 $30{,}128$，注意力对数 **$9.08 \times 10^8$**，KV 缓存 **$3{,}766.0\ \mathrm{MiB}$**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **$4\times$ 帧堆叠 MLP（$12.5\ \mathrm{Hz}$）**：音频 $7{,}500$ token，总长 $7{,}628$，注意力对数 **$5.82 \times 10^7$**（缩减 **$15.6\times$**），KV 缓存 **$953.5\ \mathrm{MiB}$**。
- **窗口 Q-Former 与门控交叉注意力**：窗口 Q-Former 仅保留 $\lceil 30{,}000 / 17 \rceil = \mathbf{1{,}765}$ token（缩减 $253.3\times$，KV $236.6\ \mathrm{MiB}$）；门控交叉注意力仅需 $128^2 + 128\times 7{,}500 = \mathbf{976{,}384}$ 次配对（缩减 **$929.7\times$**），自注意力 KV 锁定为 $128 \times 0.125 = \mathbf{16.0\ \mathrm{MiB}}$。

</details>

---

## 原始资料与延伸阅读

1. **短时分析、梅尔标度与相位重建**：Griffin, D. W., & Lim, J. S. (1984), *Signal Estimation from Modified Short-Time Fourier Transform*, IEEE TASSP; Slaney, M. (1998), *Auditory Toolbox*, Interval Research Technical Report #1998-010; Young, S. et al., *The HTK Book* (HTK Mel 标度与 $\Delta/\Delta^2$ 回归差分标准定义)。
2. **语音自监督编码器与层级探测**：Jang, E., Gu, S., & Poole, B. (2016), *Categorical Reparameterization with Gumbel-Softmax* ([arXiv:1611.01144](https://arxiv.org/abs/1611.01144)); Gulati, A. et al. (2020), *Conformer* ([arXiv:2005.08100](https://arxiv.org/abs/2005.08100)); Baevski, A. et al. (2020), *wav2vec 2.0* ([arXiv:2006.11477](https://arxiv.org/abs/2006.11477)); Yang, S.-W. et al. (2021), *SUPERB* ([arXiv:2105.01051](https://arxiv.org/abs/2105.01051)); Hsu, W.-N. et al. (2021), *HuBERT* ([arXiv:2106.07447](https://arxiv.org/abs/2106.07447)); Pasad, A., Chou, J.-C., & Livescu, K. (2021) / Pasad, A., Shi, B., & Livescu, K. (2022), *Layer-wise Analysis of Self-Supervised Speech Models* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); Chen, S. et al. (2022), *WavLM* ([arXiv:2110.13900](https://arxiv.org/abs/2110.13900)); Baevski, A. et al. (2022), *data2vec & data2vec 2.0* ([arXiv:2202.03555](https://arxiv.org/abs/2202.03555), [arXiv:2212.07525](https://arxiv.org/abs/2212.07525)); Chiu, C.-C. et al. (2022), *BEST-RQ* ([arXiv:2202.01855](https://arxiv.org/abs/2202.01855)); Chung, Y.-A. et al. (2021) / Seamless Comm. (2023), *w2v-BERT 1.0 & 2.0* ([arXiv:2108.06209](https://arxiv.org/abs/2108.06209), [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)); Cho, C. J. et al. (2024), *SPARC* ([arXiv:2406.12998](https://arxiv.org/abs/2406.12998)) & *Sylber* ([arXiv:2410.07168](https://arxiv.org/abs/2410.07168))。
3. **大规模多语种 SSL、弱监督与全能编码器**：Babu, A. et al. (2021), *XLS-R* ([arXiv:2111.09296](https://arxiv.org/abs/2111.09296)); Radford, A. et al. (2022), *Whisper* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); Zhang, Y. et al. (2023), *Google USM* ([arXiv:2303.01037](https://arxiv.org/abs/2303.01037)); Pratap, V. et al. (2023), *MMS* ([arXiv:2305.13516](https://arxiv.org/abs/2305.13516)); Rekesh, D. et al. (2023), *FastConformer* ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); Gong, Y. et al. (2023), *Whisper-AT* ([arXiv:2307.03183](https://arxiv.org/abs/2307.03183)); Boito, M. Z. et al. (2024), *mHuBERT-147* ([arXiv:2406.06371](https://arxiv.org/abs/2406.06371)); Chen, W. et al. (2024), *XEUS* ([arXiv:2407.00837](https://arxiv.org/abs/2407.00837)); An, K. et al. (2024), *FunAudioLLM / SenseVoice* ([arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); Tschannen, M. et al. (2025), *SigLIP 2* ([arXiv:2502.14786](https://arxiv.org/abs/2502.14786)); Xu, J. et al. (2025), *Qwen3-Omni Technical Report (AuT)* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Omnilingual ASR Team (2025), *Omnilingual ASR* ([arXiv:2511.09690](https://arxiv.org/abs/2511.09690)); Liu, A. H. et al. / Mistral AI (2025/2026), *Voxtral & Voxtral Realtime* ([arXiv:2507.13264](https://arxiv.org/abs/2507.13264), [arXiv:2602.11298](https://arxiv.org/abs/2602.11298))。
4. **通用音频、JEPA 与音乐自监督编码器**：Kong, Q. et al. (2019), *PANNs* ([arXiv:1912.10211](https://arxiv.org/abs/1912.10211)); Gong, Y. et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Elizalde, B. et al. (2022) / Wu, Y. et al. (2022), *CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2211.06687](https://arxiv.org/abs/2211.06687)); Huang, P.-Y. et al. (2022), *Audio-MAE* ([arXiv:2207.06405](https://arxiv.org/abs/2207.06405)); Chen, S. et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Li, Y. et al. (2023), *MERT* ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); Won, M. et al. (2023), *MusicFM* ([arXiv:2311.03318](https://arxiv.org/abs/2311.03318)); Chen, W. et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Dinkel, H. et al. (2024), *Dasheng* ([arXiv:2406.06992](https://arxiv.org/abs/2406.06992)); Wu, S. et al. (2024/2025), *CLaMP 2 & CLaMP 3* ([arXiv:2410.13267](https://arxiv.org/abs/2410.13267), [arXiv:2502.10362](https://arxiv.org/abs/2502.10362)); Zhu, H. et al. (2025), *MuQ & MuQ-MuLan* ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108)); Tuncay, L. et al. (2025), *Audio-JEPA* ([arXiv:2507.02915](https://arxiv.org/abs/2507.02915)); Yuksel, G. et al. (2025), *WavJEPA* ([arXiv:2509.23238](https://arxiv.org/abs/2509.23238))。
5. **五类跨模态投影适配器**：Dong, L., & Xu, B. (2019), *CIF: Continuous Integrate-and-Fire* ([arXiv:1905.11235](https://arxiv.org/abs/1905.11235)); Alayrac, J.-B. et al. (2022), *Flamingo* ([arXiv:2204.14198](https://arxiv.org/abs/2204.14198)); Li, J. et al. (2023), *BLIP-2* ([arXiv:2301.12597](https://arxiv.org/abs/2301.12597)); Chen, F. et al. (2023), *X-LLM (C-Former / CIF)* ([arXiv:2305.04160](https://arxiv.org/abs/2305.04160)); Gong, Y. et al. (2023), *LTU* ([arXiv:2305.10790](https://arxiv.org/abs/2305.10790)); Tang, C. et al. (2023), *SALMONN (Window Q-Former)* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chu, Y. et al. (2023/2024), *Qwen-Audio & Qwen2-Audio* ([arXiv:2311.07919](https://arxiv.org/abs/2311.07919), [arXiv:2407.10759](https://arxiv.org/abs/2407.10759)); Ma, Z. et al. (2024), *SLAM-ASR* ([arXiv:2402.08846](https://arxiv.org/abs/2402.08846)); Kong, Z. et al. (2024) / Ghosh, S. et al. (2025) / Goel, A. et al. (2025), *Audio Flamingo 1, 2 & 3* ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128))。
