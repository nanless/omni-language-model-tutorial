# 第 2 章 · 听觉前端、自监督编码器与跨模态投影

🌐 **简体中文** ｜ [English](../chapters_en/02_acoustic-frontends-ssl.md)

> **本篇前置门槛：关卡 1B**。建议先掌握第 0 章的离散采样、短时傅里叶变换、恒定重叠相加条件、一维卷积感受野以及缩放点积注意力。本章不涉及连接主义时序分类损失推导，凡涉及端到端语音识别微调与解码之处均归口第 5 章。

第 1 章确立了语音与全模态语言模型面对的速率鸿沟：每秒 16,000 个采样点的声波无法直接作为大语言模型的输入 token。本章聚焦连续听觉通路的前端链路，依次回答三个核心问题：时频前端如何将声波压为 100 Hz 对数梅尔谱并保留关键物理线索；步幅卷积、低帧率拼接与自监督编码器如何在 50 Hz 至 12.5 Hz 提取层级表征并控制因果延迟；五类跨模态适配器如何把音频序列压入大模型上下文预算。

---

<a name="sec-2-1"></a>

## 2.1 从声波到对数梅尔谱：HTK/Slaney 标度、MFCC 与物理信息保留

即使在端到端神经网络主导听觉建模的今天，经典数字信号处理前端依然承担着两项不可替代的职责。其一，它是 Whisper、SenseVoice、FastConformer、Qwen3-Omni 的音频 Transformer（AuT，Audio Transformer）与 Voxtral 等绝大多数工业编码器的直接输入格式；其二，它构成了第 3 章神经音频编解码器与声码器多分辨率频谱重建损失的物理度量基准。

![图95 从原始声波到全模态大语言模型输入链路的五级速率与表征压缩](../figures/fig95_concept_waveform_to_llm_chain.png)

读图 95 时，留意纵贯全链路的**五级速率压缩**：原始 16 kHz、16-bit（`int16`，256 kbps）脉冲编码调制波形经短时分析变为 100 Hz 对数梅尔谱（$160\times$ 压缩），再经卷积前端或自监督编码器降至 50 Hz、16.67 Hz 或 12.5 Hz，最后通过跨模态投影适配器送入大语言模型主干。每一级压缩都在时间分辨率、频谱细粒度与上下文计算量之间做出明确权衡。

<a name="sec-2-1-1"></a>

### 2.1.1 STFT 复谱、时频测不准与 COLA 重建基准

**物理直觉**。人类语音属于短时平稳信号：声道形状在 20～30 ms 内近似不变，但在更长尺度上会随音素切换剧烈变化。短时傅里叶变换用一个平滑窗函数截出局部片段并计算离散傅里叶变换，使每一帧同时携带局部时间位置与频率能量分布。

记单通道离散波形为 $x[n]$，采样率为 $f_s$，周期 Hann 窗 $w[n] = 0.5 - 0.5\cos(2\pi n / N_{\mathrm{win}})$ 的窗长为 $N_{\mathrm{win}}$，帧移为 $H$，离散傅里叶点数为 $N_{\mathrm{fft}} \ge N_{\mathrm{win}}$。第 $\ell$ 帧、第 $k$ 个频率箱的复谱定义为：

$$
X[k, \ell] = \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w[n]\, \exp\!\left(-\mathrm{j}\frac{2\pi k n}{N_{\mathrm{fft}}}\right), \qquad k \in \{0, 1, \dots, N_{\mathrm{fft}}/2\}
\tag{2-1}
$$

由于实信号频谱满足共轭对称，仅需保留 $N_{\mathrm{bins}} = N_{\mathrm{fft}}/2 + 1$ 个非负频率箱，相邻频率箱间隔为 $\Delta f = f_s / N_{\mathrm{fft}}$。当 $f_s = 16{,}000\ \mathrm{Hz}$ 时，增大 $N_{\mathrm{fft}}$ 可细化频率分辨率：256 点对应 $\Delta f = 62.50\ \mathrm{Hz}$，512 点对应 $31.25\ \mathrm{Hz}$，1024 点对应 $15.62\ \mathrm{Hz}$。然而窗长越长，清塞音爆发等短时瞬态在时间轴上越容易被涂抹，这就是经典的**时频测不准权衡**。

在经典 $N_{\mathrm{win}} = N_{\mathrm{fft}} = 400$（25 ms）、$H = 160$（10 ms）配置下，对 16 kHz 语音调用第 0 章 `stft_1d` 与平方窗逆变换 `istft_1d`，内部区域满足恒定重叠相加条件（COLA），复谱到波形误差达双精度极限。`E02-02` 实测内部最大误差仅为 $3.33 \times 10^{-16}$，说明 **STFT 复谱本身零损耗**，真正带来不可逆损失的是丢弃相位与梅尔频带合并。

<a name="sec-2-1-2"></a>

### 2.1.2 HTK 标度与 Slaney 标度：频率映射与白噪声频带倾斜

**物理直觉**。人耳耳蜗基底膜对低频音高极其敏感，能清晰分辨 200 Hz 与 300 Hz 的差异，但对 6000 Hz 与 6100 Hz 的高频间隔几乎察觉不到区别。梅尔滤波器组在低频布置窄而密的三角形带通滤波器，在高频布置宽而疏的滤波器，以较少的通道数近似对齐人耳感知精度。

工程界并行存在两套互相不兼容的梅尔实现：**HTK / Kaldi 标度**与 **Slaney / librosa 标度**。两者不仅频率映射公式不同，滤波器增益归一化方式也有本质差别。

**极小手算玩具例**。取 $f = 1000\ \mathrm{Hz}$ 这一基准频率。在 HTK 标度下，$\log_{10}(1 + 1000/700) = \log_{10}(17/7) \approx 0.385351$，乘以 2595 得到 $m_{\mathrm{HTK}}(1000) \approx 999.986\ \mathrm{mel}$。在 Slaney 标度下，1000 Hz 正好处于线性段与对数段的衔接点，$m_{\mathrm{Slaney}}(1000) = 3 \times 1000 / 200 = 15.0\ \mathrm{mel}$。两者数值量纲完全不同，直接混用会破坏预训练模型的输入分布。

下面给出两套标度的完整零跳步公式。HTK 标度在全频段采用统一的对数曲线：

$$
m_{\mathrm{HTK}}(f) = 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \qquad f_{\mathrm{HTK}}(m) = 700\left(10^{m / 2595} - 1\right)
\tag{2-2}
$$

Slaney 标度在 $f_{\mathrm{sp}} = 1000\ \mathrm{Hz}$ 以下采用步长 $200/3\ \mathrm{Hz/mel}$ 的严格线性映射，在 $1000\ \mathrm{Hz}$ 以上切换为对数映射，使每 27 个梅尔刻度频率乘以 $6.4$ 倍：

$$
m_{\mathrm{Slaney}}(f) =
\begin{cases}
\dfrac{3 f}{200}, & 0 \le f < 1000\ \mathrm{Hz}, \\[8pt]
15 + \dfrac{27}{\ln(6.4)}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}
\end{cases}
\tag{2-3}
$$

对式 (2-3) 在分段点 $f = 1000\ \mathrm{Hz}$ 做连续性与导数自检：左极限为 $3 \times 1000 / 200 = 15.0$，右极限为 $15 + 0 = 15.0$，函数严格连续；左导数为 $3/200 = 0.01500\ \mathrm{mel/Hz}$，右导数为 $27 / (1000\ln 6.4) \approx 0.01455\ \mathrm{mel/Hz}$，斜率仅相差 $3\%$，过渡平滑。

比频率刻度更重要的是**归一化差异**。设第 $b$ 个三角形滤波器在频率轴上的左端、中心与右端分别为 $(f_b, f_{b+1}, f_{b+2})$，原始单位峰值三角形权重为 $T_b(f) = \max\!\left(0,\; \min\!\left(\frac{f - f_b}{f_{b+1} - f_b},\; \frac{f_{b+2} - f}{f_{b+2} - f_{b+1}}\right)\right)$。

沿用全书全局符号 `N3`，记梅尔滤波器组矩阵为 $\mathbf{W}_{\mathrm{mel}}$、对数梅尔谱为 $\mathbf{M}_{\mathrm{mel}}$。HTK 默认保留单位峰值高度 1，而 Slaney（`librosa` 与 Whisper 预处理默认）额外乘以宽度倒数因子，使每个三角形的连续面积恒等于 1：

$$
W_{\mathrm{HTK}}[b, k] = T_b(f_k), \qquad W_{\mathrm{Slaney}}[b, k] = \frac{2}{f_{b+2} - f_b}\, T_b(f_k)
\tag{2-4}
$$

**退化极限与白噪声倾斜检验**。当输入平坦白噪声 $|X[k, \ell]|^2 \equiv 1$ 时，第 $b$ 通道输出功率等于该行权重和 $\sum_k W_{\mathrm{mel}}[b, k]$。单位峰值 HTK 滤波器在高频底宽指数拉宽，覆盖的频率箱数成倍增加，导致高频能量陡升；Slaney 面积归一化以 $2/(f_{b+2} - f_b)$ 精确抵消宽度增长，使全频带维持平坦响应。

运行本章代码核 `stft_mel.py` 的 `compare_htk_slaney` 可复现 `E02-01`（16 kHz, 512 点, 80 通道）：

| 对比维度（16 kHz, $N_{\mathrm{fft}}=512$, 80 通道） | HTK（单位峰值） | Slaney（单位面积） | 工程含义 |
|---|---|---|---|
| $1000\ \mathrm{Hz}$ 对应梅尔值 | $999.986\ \mathrm{mel}$ | $15.000\ \mathrm{mel}$ | 标度刻度不可直接互通 |
| $1000\ \mathrm{Hz}$ 以下滤波器个数 | $28$ 个（占比 $35.0\%$） | $26$ 个（占比 $32.5\%$） | 低频共振峰覆盖密度接近 |
| 白噪声最高 1/4 频带与最低 1/4 频带能量比 | **$6.515\times$** | **$1.005\times$** | HTK 存在显著高频能量倾斜，Slaney 能量平坦 |
| 代表性主流上游系统 | Kaldi、Torchaudio 默认 Fbank | librosa 默认、Whisper 特征提取器 | 训练与推理前端必须严格对齐 |

![图9 HTK 与 Slaney 梅尔标度、80 通道滤波器组响应与白噪声频带倾斜对比](../figures/fig09_ch02_htk_vs_slaney_mel.png)

读图 9 时，重点对比左右两幅曲线：左图可见 HTK 与 Slaney 在 0～8 kHz 上归一化频率分配高度接近，但右图的滤波器行和曲线清晰暴露了核心差异——HTK 通道行和随频率陡升至低频的 $6.5$ 倍以上，而 Slaney 面积归一化行和紧贴水平基准线（高低频比值 $1.005$）。

随后对梅尔滤波器组聚合后的功率谱施加对数动态范围压缩，以模拟人耳响度感知的韦伯-费希纳对数规律，并用下限 $\epsilon > 0$（典型取值 $10^{-10}$）防止静音帧取对数产生负无穷：

$$
M_{\mathrm{mel}}[b, \ell] = \ln\!\left(\max\!\left(\sum_{k=0}^{N_{\mathrm{fft}}/2} W_{\mathrm{mel}}[b, k]\, |X[k, \ell]|^2,\; \epsilon\right)\right), \qquad b \in \{0, \dots, K_{\mathrm{mel}} - 1\}
\tag{2-5}
$$

在现代音频模型中，$K_{\mathrm{mel}}$ 形成两档事实标准：80 通道（Whisper v1/v2、SenseVoice、FastConformer、Phi-4-Multimodal）与 128 通道（Whisper-large-v3/v3-turbo、Qwen3-Omni AuT、Audio-MAE、Voxtral）。提升至 128 通道能更细粒度地刻画高采样率音乐泛音与高频擦音，但仅增加前端矩阵乘法开销，不改变时间帧率。

> **一句话可证伪失效边界**：若推理阶段误将 Slaney 面积归一化特征送入以 HTK 单位峰值特征预训练的编码器（或反之），白噪声高低频比值将出现约 $6.5$ 倍（$+8.1\ \mathrm{dB}$）的系统性频谱倾斜，无需改变任何模型权重即可直接推高词错误率。

<a name="sec-2-1-3"></a>

### 2.1.3 正交 DCT-II、39 维 MFCC 去相关与深度编码器的输入转向

**物理直觉**。相邻梅尔三角形滤波器在频率轴上重叠高达 $50\%$，导致同一时刻相邻梅尔通道高度相关。传统混合高斯-隐马尔可夫模型常假设特征协方差矩阵为对角阵，因此需要对对数梅尔谱沿频率轴做离散余弦变换（DCT-II），把相关频带旋转为近似不相关的倒谱系数（MFCC）。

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

当保留全部系数 $N_{\mathrm{mfcc}} = K_{\mathrm{mel}}$ 时，正交恒等式 $\mathbf{C}\mathbf{C}^\top = \mathbf{C}^\top \mathbf{C} = \mathbf{I}$ 严格成立。在 `E02-03` 中，$40 \times 40$ DCT-II 矩阵的正交误差 $\|\mathbf{C}\mathbf{C}^\top - \mathbf{I}\|_\infty = 5.06 \times 10^{-15}$。

工程上通常截取低阶 $N_{\mathrm{mfcc}} = 13$ 维以保留声道平滑共振峰包络，再沿时间轴计算一阶差分 $\Delta \mathbf{c}_\ell$ 与二阶差分 $\Delta^2 \mathbf{c}_\ell$（窗口半径 $W_\Delta = 2$，边缘复制填充），拼成经典的 **39 维 MFCC**：

$$
\Delta \mathbf{c}_\ell = \frac{\sum_{d=1}^{W_\Delta} d\left(\mathbf{c}_{\ell + d} - \mathbf{c}_{\ell - d}\right)}{2 \sum_{d=1}^{W_\Delta} d^2}, \qquad
\Delta^2 \mathbf{c}_\ell = \frac{\sum_{d=1}^{W_\Delta} d\left(\Delta \mathbf{c}_{\ell + d} - \Delta \mathbf{c}_{\ell - d}\right)}{2 \sum_{d=1}^{W_\Delta} d^2}
\tag{2-7}
$$

如何严格量化 DCT-II 的去相关效果？记跨帧中心化特征矩阵的样本协方差为 $\mathbf{\Sigma} \in \mathbb{R}^{K_{\mathrm{mel}} \times K_{\mathrm{mel}}}$。由于满秩正交变换 $\tilde{\mathbf{\Sigma}} = \mathbf{C}\mathbf{\Sigma}\mathbf{C}^\top$ 严格保持弗罗贝尼乌斯范数不变（帕塞瓦尔守恒），我们可以定义非对角协方差能量占比：

$$
\|\mathbf{C}\mathbf{\Sigma}\mathbf{C}^\top\|_F = \|\mathbf{\Sigma}\|_F, \qquad
\rho_{\mathrm{off}}(\mathbf{\Sigma}) = \frac{\|\mathbf{\Sigma} - \operatorname{diag}(\mathbf{\Sigma})\|_F}{\|\mathbf{\Sigma}\|_F} \in [0, 1)
\tag{2-8}
$$

在 `E02-03` 的 40 通道合成元音实验上，原始对数梅尔谱的非对角能量占比高达 $\rho_{\mathrm{off}}(\mathbf{\Sigma}_{\mathrm{mel}}) = 0.9225$，经正交 DCT-II 旋转后在总能量严格守恒的前提下直接降至 $\rho_{\mathrm{off}}(\tilde{\mathbf{\Sigma}}_{\mathrm{DCT}}) = 0.7821$。这正是 HuBERT 在第 1 轮离线聚类时选用 39 维 MFCC 作为欧氏 $k$-means 初始特征的深层数学动因。

然而，现代二维卷积网络（如 AuT、FastConformer）与视觉 Transformer（如 Audio-MAE、BEATs）却几乎全部放弃了 MFCC，转而直接输入对数梅尔谱。原因在于 DCT-II 是全局频率轴线性混合，彻底破坏了声谱图的**局部频域平移等变性**：共振峰沿频率轴的局部移动在梅尔谱上对应局部像素平移，在 MFCC 中则变成所有倒谱维度的全局相位震荡，使小卷积核与二维频谱块失去归纳偏置。

<a name="sec-2-1-4"></a>

### 2.1.4 物理信息保留探针：帧能量、自相关 $f_0$ 与梅尔伪逆重建

梅尔滤波器组通过加权平均丢弃了相位 $\phi[k, \ell]$，也在高频区域抹平了单个谐波峰。那么，基频音高 $f_0$、响度包络与共振峰到底保留了多少？我们用三把可复算的物理探针逐一测量。

**探针一：帧均方根能量**。用于捕获响度、重音与静音端点，对第 $\ell$ 帧原始波形定义线性均方根能量与分贝能量：

$$
E_{\mathrm{rms}}[\ell] = \sqrt{\frac{1}{N_{\mathrm{win}}}\sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]^2}, \qquad
E_{\mathrm{dB}}[\ell] = 20 \log_{10}\!\left(\max\!\left(E_{\mathrm{rms}}[\ell],\; 10^{-12}\right)\right)
\tag{2-9}
$$

**探针二：归一化自相关基频估计**。浊音元音由声带周期性振动驱动，基频 $f_0$ 决定语调、情绪与汉语四声声调（成年男性约 80～180 Hz，成年女性约 165～255 Hz）。对去均值帧 $\tilde{x}_\ell[n] = x[\ell H + n] - \bar{x}_\ell$，在搜索滞后区间 $m \in [\lfloor f_s / f_{0,\max} \rfloor,\; \lceil f_s / f_{0,\min} \rceil]$ 上计算滞后归一化自相关，并在主峰 $m^*$ 附近做三点抛物线插值获得亚采样点精度：

$$
r_\ell[m] = \frac{\sum_{n=0}^{N_{\mathrm{win}}-1-m} \tilde{x}_\ell[n]\,\tilde{x}_\ell[n+m]}{\sqrt{\sum_{n=0}^{N_{\mathrm{win}}-1-m}\tilde{x}_\ell[n]^2 \cdot \sum_{n=0}^{N_{\mathrm{win}}-1-m}\tilde{x}_\ell[n+m]^2} + \epsilon}, \qquad
\hat{f}_0[\ell] = \frac{f_s}{m^* + \delta_{\mathrm{parab}}}
\tag{2-10}
$$

其中抛物线偏移为 $\delta_{\mathrm{parab}} = \frac{r_\ell[m^*-1] - r_\ell[m^*+1]}{2(r_\ell[m^*-1] - 2r_\ell[m^*] + r_\ell[m^*+1])}$。

工程实现中存在一个经典隐患——**半倍频误判**：周期信号在真周期 $T_0$ 和倍周期 $2T_0$ 处均有高自相关峰，噪声常使 $2T_0$ 处略高而把基频误估为 $f_0/2$。在 `stft_mel.py` 的 `estimate_f0_autocorr` 中，选取满足 $r_\ell[m] \ge 0.92 \max r_\ell$ 的**最早局部极大值**可有效消除半倍频跳变，在 `E02-04` 上实现了 $0.092\ \mathrm{Hz}$ 的平均绝对基频误差。

**探针三：梅尔伪逆与 Griffin-Lim 相位重建**。为了直观检验不同通道数梅尔谱究竟丢弃了多少物理细节，我们将梅尔功率矩阵 $\mathbf{P}_{\mathrm{mel}} = \mathbf{W}_{\mathrm{mel}} |\mathbf{X}|^2$ 通过阻尼右伪逆映射回线性频率箱，再复用第 0 章的 `stft_1d` 与 `istft_1d` 执行确定性 Griffin-Lim 迭代相位恢复，并用逐帧对数谱距离（LSD）衡量幅度失真：

$$
\begin{aligned}
\hat{\mathbf{P}} &= \max\!\left(\mathbf{W}_{\mathrm{mel}}^\top (\mathbf{W}_{\mathrm{mel}}\mathbf{W}_{\mathrm{mel}}^\top + \lambda \mathbf{I})^{-1}\mathbf{P}_{\mathrm{mel}},\; 0\right), \\
\mathrm{LSD}_{\mathrm{dB}} &= \frac{1}{L}\sum_{\ell=0}^{L-1}\sqrt{\frac{1}{N_{\mathrm{bins}}}\sum_{k=0}^{N_{\mathrm{bins}}-1}\bigl(20\log_{10}|X[k,\ell]| - 20\log_{10}|\hat{X}[k,\ell]|\bigr)^2}
\end{aligned}
\tag{2-11}
$$

> **数值陷阱提示**：在无补零的有限长波形边界处，周期 Hann 窗首尾平方和趋近于零，若直接对随机初相复谱执行重叠相加归一化，边界 1～2 个采样点会被放大上万倍。`stft_mel.py` 的 `griffin_lim` 在目标幅度谱两端各补齐 $\lceil N_{\mathrm{win}}/H \rceil$ 个静音帧，使全部有效采样严格落入内部 COLA 恒定区，随后再精确裁回原长度，既完整复用了第 0 章的 `istft_1d`，又根除了边界奇异性。

在 `E02-04` 中，40 通道梅尔谱反演的对数谱距离为 $26.428\ \mathrm{dB}$，保留了清晰可辨的共振峰轨迹；压缩至 8 通道粗粒度梅尔谱后，对数谱距离恶化至 $47.777\ \mathrm{dB}$（退化 $+21.35\ \mathrm{dB}$），高频泛音与相邻共振峰融成一团模糊噪声。

<a name="sec-2-1-5"></a>

### 2.1.5 配套听觉对比实验（6 段共享增益合成 WAV）

下面 6 段 16 kHz 确定性音频由本章脚本 `generate_ch02_audio.py` 生成（固定种子，全组共用唯一显式导出增益 $0.60$，不做逐文件峰值归一化，以保留各处理链路真实的响度与失真差异）。**点击试听前请先调低设备音量**。

| 试听音频链接（2.015 s，16 kHz 单声道） | 有效电平（dBFS） | 峰值电平（dBFS） | 听觉现象与对应物理机制 |
|---|---|---|---|
| [ch02_vowel_clean.wav](../codes/chapters/ch02/audio/ch02_vowel_clean.wav) | $-14.543$ | $-4.437$ | 基准锚点：四元音平滑共振峰过渡与三处 10 ms 短爆发音 |
| [ch02_stft_cola_recon.wav](../codes/chapters/ch02/audio/ch02_stft_cola_recon.wav) | $-14.543$ | $-4.437$ | Hann 窗 STFT 到 iSTFT 精确重建，听感与基准完全一致 |
| [ch02_mel_40bin_inv.wav](../codes/chapters/ch02/audio/ch02_mel_40bin_inv.wav) | $-14.396$ | $-2.627$ | 40 通道梅尔伪逆与相位恢复：元音音色清晰，带轻微相位金属感 |
| [ch02_mel_8bin_coarse.wav](../codes/chapters/ch02/audio/ch02_mel_8bin_coarse.wav) | $-14.152$ | $-0.937$ | 反例一（8 通道梅尔）：共振峰严重模糊，谐波音高糊化发闷 |
| [ch02_stride_50hz.wav](../codes/chapters/ch02/audio/ch02_stride_50hz.wav) | $-14.669$ | $-1.616$ | 50 Hz（20 ms 分块）：元音平顺，短爆发音轮廓基本保留 |
| [ch02_stride_12hz.wav](../codes/chapters/ch02/audio/ch02_stride_12hz.wav) | $-14.960$ | $-4.014$ | 反例二（12.5 Hz 朴素 80 ms 分块）：爆发音被抹平，出现明显阶梯感 |

请特别对比最后两段音频：朴素地把 100 Hz 声谱图按每 8 帧直接平均到 12.5 Hz 会带来明显瞬态涂抹（在 `E02-08` 中，相对幅度误差从 50 Hz 的 $0.1196$ 跃升至 12.5 Hz 的 $0.3570$）。下一节将揭示现代听觉前端如何利用多层步幅卷积与上下文建模，在降至 12.5 Hz 的同时仍保留关键瞬态信息。

---

<a name="sec-2-2"></a>

## 2.2 步幅卷积、因果感受野与时间下采样链

初学者在分析语音编码器时，最常混淆三个物理量：**输出帧率**、**感受野宽度**与**前瞻延迟**。输出帧率只决定每秒吐出多少个向量；感受野宽度决定单个向量看见了多长的历史与未来音频；而前瞻延迟才决定流式系统在吐出当前帧之前必须额外多等多少毫秒的未来音频。

<a name="sec-2-2-1"></a>

### 2.2.1 步幅、感受野与三种填充模式的精确区间推导

**物理直觉**。想象一条由 $L$ 层一维卷积级联而成的传送带，每层以步幅 $s_\ell$ 把序列长度缩减为原来的 $1/s_\ell$，并用宽为 $k_\ell$、空洞率为 $d_\ell$ 的窗口融合相邻特征。输出步幅只由各级步幅相乘决定，而感受野则按“上一层视野叠加当前层跨度乘以累积步幅”逐级放大。

设输入序列采样率（波形采样率或前端帧率）为 $f_{\mathrm{in}}$。级联 $L$ 层一维卷积后，累积步幅 $S_L$、输出帧率 $f_r$ 与每帧时长 $\Delta t_{\mathrm{frame}}$ 为：

$$
S_0 = 1, \qquad S_\ell = S_{\ell-1} s_\ell = \prod_{j=1}^{\ell} s_j, \qquad
f_r = \frac{f_{\mathrm{in}}}{S_L}, \qquad \Delta t_{\mathrm{frame}} = \frac{S_L}{f_{\mathrm{in}}} = \frac{1}{f_r}
\tag{2-12}
$$

单输出帧依赖的输入元素总数即感受野宽度 $R_L$，按第 0 章建立的递推式逐层展开：

$$
R_0 = 1, \qquad R_\ell = R_{\ell-1} + (k_\ell - 1)\, d_\ell\, S_{\ell-1} = 1 + \sum_{j=1}^{\ell} (k_j - 1)\, d_j\, S_{j-1}
\tag{2-13}
$$

仅凭 $R_L$ 无法区分因果卷积与双向居中卷积，必须把每层左侧填充量 $p_\ell^{\mathrm{left}}$ 纳入递推。设第 $\ell$ 层计算输出索引 $v$ 时读取的输入索引区间为 $[s_\ell v - p_\ell^{\mathrm{left}},\; s_\ell v - p_\ell^{\mathrm{left}} + (k_\ell - 1)d_\ell]$。

用数学归纳法回溯到第 0 层原始输入：若第 $\ell - 1$ 层输出索引 $u$ 覆盖 $[S_{\ell-1} u - P_{\ell-1},\; S_{\ell-1} u - P_{\ell-1} + R_{\ell-1} - 1]$，代入 $u_{\min} = s_\ell v - p_\ell^{\mathrm{left}}$ 与 $u_{\max} = u_{\min} + (k_\ell - 1)d_\ell$，整理系数便得累积左填充偏移 $P_L$ 与第 $L$ 层输出 $t$ 的**精确输入闭区间**：

$$
P_0 = 0, \qquad P_\ell = P_{\ell-1} + p_\ell^{\mathrm{left}} S_{\ell-1}, \qquad
n(t) \in \left[S_L t - P_L,\; S_L t - P_L + R_L - 1\right]
\tag{2-14}
$$

由式 (2-14) 可统一定义**卷积前瞻跨度** $L_{\mathrm{la}}$——输出帧 $t$ 越过其名义当前时刻 $S_L t$ 向未来窥探的输入步数：

$$
L_{\mathrm{la}} = \max\!\left(0,\; (S_L t - P_L + R_L - 1) - S_L t\right) = \max\!\left(0,\; R_L - 1 - P_L\right)
\tag{2-15}
$$

三种工程填充模式在式 (2-15) 下呈现出极其清晰的退化极限：

1. **严格因果填充（Causal）**：每层仅在左侧补齐 $p_\ell^{\mathrm{left}} = (k_\ell - 1)d_\ell$ 个零，右侧补零数为 $0$。此时 $P_L = \sum_{j=1}^L (k_j - 1)d_j S_{j-1} = R_L - 1$，输入区间严格落在 $[S_L t - (R_L - 1),\; S_L t]$，**前瞻 $L_{\mathrm{la}} \equiv 0$**，永不偷看未来任何一帧。
2. **对称居中填充（Centered）**：每层左填充 $p_\ell^{\mathrm{left}} = \lfloor (k_\ell - 1)d_\ell / 2 \rfloor$，视野大致平分历史与未来，前瞻约为 $L_{\mathrm{la}} \approx \lfloor R_L / 2 \rfloor$。
3. **无填充有效卷积（Valid）**：每层 $p_\ell^{\mathrm{left}} = 0$，故 $P_L = 0$，输入区间为 $[S_L t,\; S_L t + R_L - 1]$。相对名义帧步长 $S_L$，相邻两帧存在 $R_L - S_L$ 个输入元素的重叠前瞻。

**极小手算玩具例**。考察三层完全相同的步幅 2 卷积 $(k, s, d) = (3, 2, 1)$，对应 100 Hz 梅尔谱 $8\times$ 下采样至 12.5 Hz。逐层递推：

- 第 1 层：$S_1 = 2$，$R_1 = 1 + 2 \times 1 = 3$；
- 第 2 层：$S_2 = 4$，$R_2 = 3 + 2 \times 2 = 7$；
- 第 3 层：$S_3 = 8$，$R_3 = 7 + 2 \times 4 = 15$ 帧。

考察输出索引 $t = 2$（名义位置 $S_3 t = 16$）的精确输入区间。在**严格因果模式**下，$p_\ell^{\mathrm{left}} = 2$，得 $P_3 = 2 + 4 + 8 = 14$，区间为 $[2, 16]$，前瞻为 $0$ 帧。

在**对称居中模式**下，$p_\ell^{\mathrm{left}} = 1$，得 $P_3 = 1 + 2 + 4 = 7$，区间为 $[9, 23]$，需向未来窥探 $L_{\mathrm{la}} = 7$ 帧（70 ms）。这一手算结果与 `E02-08` 的输出 `[2, 16]` 和 `[9, 23]` 完全一致。

对于二维频谱卷积（如 Qwen3-Omni AuT 与 FastConformer），时间轴与频率轴的核宽 $(k_{\ell,t}, k_{\ell,f})$、步幅 $(s_{\ell,t}, s_{\ell,f})$ 及空洞率 $(d_{\ell,t}, d_{\ell,f})$ 相互独立，直接沿双轴分别套用式 (2-13)：

$$
R_L^{(t)} = 1 + \sum_{j=1}^{L} (k_{j,t} - 1)\, d_{j,t}\, S_{j-1}^{(t)}, \qquad
R_L^{(f)} = 1 + \sum_{j=1}^{L} (k_{j,f} - 1)\, d_{j,f}\, S_{j-1}^{(f)}
\tag{2-16}
$$

若卷积建立在 100 Hz 梅尔谱（窗长 $N_{\mathrm{win}}$、帧移 $H$）之上，一个跨越 $R_{\mathrm{mel}}$ 个连续梅尔帧的卷积感受野，回溯到原始一维波形所跨越的采样点总数必须计入首帧窗宽与后续 $R_{\mathrm{mel}} - 1$ 次帧移：

$$
R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)\, H
\tag{2-17}
$$

检查退化极限：当 $R_{\mathrm{mel}} = 1$（无时间卷积，仅看单帧梅尔谱）时，$R_{\mathrm{wav}} = N_{\mathrm{win}} = 400$ 采样点（25 ms），精确回到单帧 STFT 窗长。

在流式语音系统中，必须严格区分 `streaming`（分块流式）、`strictly causal`（严格因果）与实测实时（音频评测红线 3）。单就听觉前端的算法延迟而言，一个输出帧从采样进入麦克风到送出特征向量，至少经历三项可加延迟：

$$
T_{\mathrm{front}} = T_{\mathrm{hop}} + T_{\mathrm{la,conv}} + T_{\mathrm{la,attn}}, \qquad T_{\mathrm{hop}} = \frac{S_{\mathrm{wav}}}{f_s}
\tag{2-18}
$$

式中第一项 $T_{\mathrm{hop}}$ 为输出帧缓冲等待，第二项 $T_{\mathrm{la,conv}}$ 为卷积前瞻延迟，第三项 $T_{\mathrm{la,attn}}$ 为编码器注意力前瞻延迟。

注意式 (2-18) 揭示了一个反直觉事实：即便网络是**严格因果**的（$T_{\mathrm{la,conv}} = T_{\mathrm{la,attn}} = 0$），只要输出帧率降至 $12.5\ \mathrm{Hz}$，你依然躲不掉 $T_{\mathrm{hop}} = 1 / 12.5 = 80\ \mathrm{ms}$ 的固有帧缓冲等待（必须攒齐 80 ms 新音频才能算出一帧）；而若降至 $6.25\ \mathrm{Hz}$，仅帧缓冲一项就翻倍到 $160\ \mathrm{ms}$。

<a name="sec-2-2-2"></a>

### 2.2.2 五大工业听觉前端完整手算剖析

下面使用式 (2-12)～(2-18) 逐一复算五套工业架构的下采样链，结果均已由 `receptive_field.py` 与 `E02-05`～`E02-07` 验证。除特殊说明外，基准采样率 $f_s = 16\ \mathrm{kHz}$，STFT 参数为 $N_{\mathrm{win}} = 400$、$H = 160$。

**架构一：wav2vec 2.0 / HuBERT / WavLM 七层波形卷积（50 Hz）**。直接接收 16 kHz PCM 波形，经七层无填充一维卷积，核宽 $(10, 3, 3, 3, 3, 2, 2)$，步幅 $(5, 2, 2, 2, 2, 2, 2)$，空洞率全为 1：

- 累积步幅：$S_7 = 5 \times 2^6 = 320$ 采样点，帧移 $20.0\ \mathrm{ms}$，输出帧率 **$50.0\ \mathrm{Hz}$**。
- 感受野递推：$R_1 = 10 \to R_2 = 20 \to R_3 = 40 \to R_4 = 80 \to R_5 = 160 \to R_6 = 240 \to R_7 = 240 + 1\times 160 = \mathbf{400}$ 采样点 $= \mathbf{25.0\ \mathrm{ms}}$。
- 相邻帧重叠 $400 - 320 = 80$ 采样点（$5.0\ \mathrm{ms}$），对应经典 25 ms 窗长与 20 ms 帧移；但后端 Transformer 采用整句双向注意力，非因果流式。

**架构二：Whisper 编码器（50 Hz + 30 秒分块）**。先提取 100 Hz 对数梅尔谱（v1/v2 为 80 通道，v3/turbo 为 128 通道），再接两层居中一维卷积 $(k_1=3, s_1=1)$ 与 $(k_2=3, s_2=2)$：

- 梅尔步幅 $S_{\mathrm{mel}} = 2$，输出帧率 **$50.0\ \mathrm{Hz}$**（$20.0\ \mathrm{ms}$/帧）。
- 梅尔感受野 $R_1 = 3 \to R_2 = \mathbf{5}$ 帧；折算波形感受野 $R_{\mathrm{wav}} = 400 + 4\times 160 = \mathbf{1040}$ 采样点 $= \mathbf{65.0\ \mathrm{ms}}$。
- 居中卷积自身前瞻 $L_{\mathrm{la}} = 2$ 梅尔帧（$20.0\ \mathrm{ms}$）。但编码器将输入硬补零至 30 秒（3000 梅尔帧 $\to$ 1500 帧）并做全局双向注意力，注意力前瞻高达 $30{,}000\ \mathrm{ms}$，短语音下存在显著补零浪费。

**架构三：SenseVoice 低帧率帧拼接 LFR（16.67 Hz）**。SenseVoice（`arXiv:2407.04051`）采用无参数低帧率拼接（`lfr_m = 7, lfr_n = 6`），把连续 7 个 80 维 Fbank 帧拼成 $560$ 维向量并按步幅 6 帧滑动：

- LFR 等价于单层 $(k = 7, s = 6, d = 1)$ 算子：输出帧率 $100 / 6 \approx \mathbf{16.67\ \mathrm{Hz}}$，帧移 $60.0\ \mathrm{ms}$（960 采样点）。
- 梅尔感受野 $R_{\mathrm{mel}} = 7$ 帧（相邻重叠 1 帧即 10 ms），波形感受野 $R_{\mathrm{wav}} = 400 + 6\times 160 = \mathbf{1360}$ 采样点 $= \mathbf{85.0\ \mathrm{ms}}$。
- 居中左填充 3 帧对应 $30.0\ \mathrm{ms}$ 前瞻；后端接双向 SAN-M 编码器实现高速离线转写，亦作 CosyVoice S3 Tokenizer 的核心骨架（见第 3 章）。

**架构四：Qwen3-Omni AuT 编码器（12.5 Hz）**。Qwen3-Omni（`arXiv:2509.17765`）的 AuT 在 100 Hz、128 通道梅尔谱前部署 **3 个 Conv2D 下采样块**，实现 $8\times$ 时间压缩并原生输出 **$12.5\ \mathrm{Hz}$**（完整全模态主干见第 4 章）。公开报告给出 3 层 Conv2D 实现 $8\times$ 下采样，下文以标准 $3\times 3$、步幅 $(2, 2)$ 居中核复算：

- 由式 (2-16)，时频双轴累积步幅均为 $2^3 = 8$，输出帧率 $\mathbf{12.5\ \mathrm{Hz}}$（$80.0\ \mathrm{ms}$/帧），频率轴从 128 压缩至 16 通道。
- 双轴感受野均为 $R_3^{(t)} = R_3^{(f)} = 15$；折算波形感受野 $R_{\mathrm{wav}} = 400 + 14\times 160 = \mathbf{2640}$ 采样点 $= \mathbf{165.0\ \mathrm{ms}}$，居中前瞻 $70.0\ \mathrm{ms}$。
- 后端采用动态块注意力窗口，支持流式分块与任意时长音频，消除了 Whisper 的 30 秒补零浪费。

**架构五：Voxtral Realtime 严格因果编码器（12.5 Hz，零前瞻）**。Mistral 在 Voxtral（`arXiv:2507.13264`）之后推出 Voxtral Realtime（`arXiv:2602.11298`），先用严格因果 50 Hz 编码器处理 100 Hz 梅尔谱，再接因果时间池化 $p = 4$ 输出 **$12.5\ \mathrm{Hz}$**。按典型因果前级 $[(3, 1, 1), (3, 2, 1)]$ 接因果池化 $(4, 4, 1)$ 复算：

- 累积步幅 $S_3 = 1 \times 2 \times 4 = 8$，输出帧率 $\mathbf{12.5\ \mathrm{Hz}}$，帧移 $80.0\ \mathrm{ms}$（1280 采样点）。
- 感受野 $R_1 = 3 \to R_2 = 5 \to R_3 = 5 + 3\times 2 = \mathbf{11}$ 梅尔帧，波形感受野 $R_{\mathrm{wav}} = 400 + 10\times 160 = \mathbf{2000}$ 采样点 $= \mathbf{125.0\ \mathrm{ms}}$。
- 累积左填充 $P_3 = 2 + 2 + 6 = 10 = R_3 - 1$，**卷积前瞻 $L_{\mathrm{la}} = 0\ \mathrm{ms}$**；叠加严格因果滑动注意力（$T_{\mathrm{la,attn}} = 0$），前端总算法延迟仅为一个输出帧的缓冲等待 **$80.0\ \mathrm{ms}$**。

| 前端架构 | 输入域 | 输出帧率（Hz） | 帧移 $T_{\mathrm{hop}}$（ms） | 等效波形 RF（采样点 / ms） | 卷积前瞻（ms） | 编码器注意力模式 | 严格因果流式 |
|---|---|---|---|---|---|---|---|
| **wav2vec 2.0 / HuBERT** | 16 kHz PCM | $50.00$ | $20.0$ | $400$ / $25.0$ | $5.0$（重叠） | 整句双向 | 否 |
| **Whisper 编码器** | 100 Hz Mel | $50.00$ | $20.0$ | $1040$ / $65.0$ | $20.0$ | 30 s 固定块双向 | 否 |
| **SenseVoice LFR (7/6)** | 100 Hz Fbank | $16.67$ | $60.0$ | $1360$ / $85.0$ | $30.0$ | 整句双向 SAN-M | 否 |
| **Qwen3-Omni AuT** | 100 Hz Mel (128) | $12.50$ | $80.0$ | $2640$ / $165.0$ | $70.0$（居中 $3\times 3$） | 动态分块窗口 | 分块流式 |
| **Voxtral Realtime** | 100 Hz Mel (128) | $12.50$ | $80.0$ | $2000$ / $125.0$ | **$0.0$** | 严格因果滑动窗 | **是** |

![图10 五类主流听觉前端的时间步幅、等效波形感受野与前瞻延迟对比](../figures/fig10_ch02_ssl_stride_rf_compare.png)

读图 10 时，留意帧率与延迟之间的深层张力：将帧率从 50 Hz 压到 12.5 Hz 使序列长度缩短为原来的四分之一，却不可避免地将最小帧缓冲延迟从 20 ms 抬高到 80 ms；只有像 Voxtral Realtime 那样把卷积前瞻与注意力前瞻同时清零，才能在 12.5 Hz 下守住 80 ms 的流式延迟底线。

> **一句话可证伪失效边界**：在流式推理管线中只要引入任意一层未改为左侧填充的居中步幅卷积，或在编码器中保留哪怕 1 帧未来注意力，改变未来时刻 $t > t_0$ 的输入采样必然导致 $t \le t_0$ 输出特征发生非零偏移（`E02-12` 实测严格因果卷积未来泄漏为精确 $0.0$）。

---

<a name="sec-2-3"></a>

## 2.3 自监督语音与通用音频编码器（HuBERT、WavLM、Whisper 编码器、BEATs/EAT/AuT）

仅靠梅尔谱与局部步幅卷积还不足以让大语言模型听懂语音内容与复杂环境声。现代音频大模型通常在前端之上接入大规模预训练编码器，承担两重角色：一是作为连续前端经适配器直连大模型（如 Qwen3-Omni、SALMONN、Voxtral），二是作为语义教师指导第 3 章离散编解码器蒸馏，例如 WavLM 指导 Mimi、w2v-BERT 2.0 指导 X-Codec 2.0。

本节先给出自监督聚类与掩码预测所需的最小操作定义盒，再依次推导语音自监督编码器、弱监督全能编码器、表征层级规律以及面向音乐与环境声的通用音频编码器。

> **最小操作定义盒：确定性 $k$-means 聚类与掩码帧自监督目标**
> 1. **掩码跨度**：对编码器输出 $T$ 帧向量 $\{\mathbf{h}_t\}_{t=1}^T \subset \mathbb{R}^D$，随机选取连续掩码集 $\mathcal{M} \subset \{1, \dots, T\}$ 并以可学习掩码向量替换输入。
> 2. **Lloyd $k$-means**：交替执行最近质心指派 $z_t \in \{1, \dots, K\}$ 与簇均值质心更新 $\boldsymbol{\mu}_c$，保证总平方距离目标单调不增。
> 3. **掩码对比 InfoNCE（wav2vec 2.0）**：在 $t \in \mathcal{M}$ 处，以温度 $\kappa$ 缩放余弦相似度，从 $N_{\mathrm{neg}}$ 个同句干扰量化向量中分辨真量化目标 $\mathbf{q}_t$。
> 4. **掩码离散交叉熵（HuBERT）**：用离线 $k$-means 伪标签 $z_t$ 替代在线负采样，在 $t \in \mathcal{M}$ 处对 $K$ 个聚类嵌入做多分类交叉熵预测。
> 5. **下游边界**：自监督预训练仅学习通用听觉表征；下游 Wav2Vec2-CTC 语音识别微调与解码归口第 5 章。

![图96 三类自监督掩码预测机制对比：HuBERT/WavLM 离线聚类、BEST-RQ 随机投影量化与 Audio-MAE/BEATs 二维谱块建模](../figures/fig96_concept_ssl_masking_hubert_beats.png)

读图 96 时，把握三类掩码预测路线的核心差异：（a）HuBERT 与 WavLM 通过迭代离线 $k$-means 聚类将自监督转为稳定的掩码分类；（b）BEST-RQ 以冻结随机投影与冻结码本省去多轮聚类，便于扩展至千万小时语料；（c）Audio-MAE 与 BEATs 将掩码自监督推广到二维梅尔谱块——其中 Audio-MAE 的 ViT 编码器仅处理可见块并由解码器重建掩码块（MSE），而 BEATs 将含 `[MASK]` token 的完整序列送入编码器并预测迭代 Tokenizer 的离散标签。

<a name="sec-2-3-1"></a>

### 2.3.1 确定性 $k$-means 目标、单调收敛与聚类纯度

**物理直觉**。无标注语音里虽然没有音素标签，但同一个元音在不同时刻形成的声学特征向量在特征空间中往往聚成紧致的团块。$k$-means 算法通过反复“就近归队、重算队心”，把连续语音自动划分为若干声学原型，为后续掩码预测提供离散伪标签。

给定 $T$ 个特征向量 $\{\mathbf{h}_t\}_{t=1}^T \subset \mathbb{R}^D$，Lloyd 算法最小化如下聚类惯量目标：

$$
\begin{aligned}
&\mathcal{J}_{\mathrm{km}}\!\left(\{\boldsymbol{\mu}_c\}_{c=1}^K,\; \{z_t\}_{t=1}^T\right) = \sum_{t=1}^{T} \|\mathbf{h}_t - \boldsymbol{\mu}_{z_t}\|_2^2, \\
&z_t^{(s)} = \arg\min_{c \in \{1,\dots,K\}} \|\mathbf{h}_t - \boldsymbol{\mu}_c^{(s-1)}\|_2^2, \qquad
\boldsymbol{\mu}_c^{(s)} = \frac{1}{|C_c^{(s)}|}\sum_{t \in C_c^{(s)}} \mathbf{h}_t
\end{aligned}
\tag{2-19}
$$

其中 $C_c^{(s)} = \{t : z_t^{(s)} = c\}$。为什么每步迭代必定单调不增？在指派步中，质心固定，每帧改选最近质心必使逐项平方距离不大于旧指派；在更新步中，指派固定，对 $\sum_{t \in C_c} \|\mathbf{h}_t - \boldsymbol{\mu}\|_2^2$ 求梯度并令其为零，唯一全局极小点恰为样本均值 $\boldsymbol{\mu}_c^{(s)}$。由此得到严格不等式链 $\mathcal{J}_{\mathrm{km}}^{(s)} \le \mathcal{J}_{\mathrm{km}}^{(s - 1/2)} \le \mathcal{J}_{\mathrm{km}}^{(s-1)}$。

在实践工程中，均匀随机初始化容易把两个质心落入同一个密集簇而遗漏其他簇，导致算法陷入劣质局部极小。采用确定性 $k$-means++ 初始化（按距已选质心最小平方距离 $D^2$ 的概率依次采样新质心）可有效避免空簇与合并簇。在 `E02-09` 的 40 维四元音梅尔特征聚类中，惯量在 3 步内从 $19467.87$ 单调下降至 $7392.66$，未出现任何震荡。

当存在参考离散标签 $y_t \in \{1, \dots, C\}$（如真实音素或说话人编号）时，用**聚类纯度**衡量每个声学聚类是否只对应单一真实类别：

$$
\mathrm{Purity}(z, y) = \frac{1}{T}\sum_{c=1}^{K} \max_{a \in \{1,\dots,C\}} \left|\{t \in \{1,\dots,T\} : z_t = c \;\land\; y_t = a\}\right| \in \left[\frac{1}{C},\; 1\right]
\tag{2-20}
$$

纯度越接近 1，说明该层特征在欧氏距离意义下对目标属性（音素或说话人）具有越清晰的可分性。在 `E02-09` 的原始梅尔谱上四元音纯度为 $0.7000$，说明仅靠低层声学谱尚受基频起伏与共振峰过渡干扰，仍需深层上下文编码进一步提纯。

<a name="sec-2-3-2"></a>

### 2.3.2 wav2vec 2.0 对比 InfoNCE 与 HuBERT 掩码离散预测

> **前置微桥接：InfoNCE 与 Gumbel-Softmax 直觉**。在读入式 (2-21) 之前，只需把握两件工具的直觉：**InfoNCE** 把无标注表示学习转化为一场“$1$ 个正例对 $N_{\mathrm{neg}}$ 个干扰项”的分类竞赛，用温度 $\kappa$ 控制相似度尖锐度，拉近配对特征并推远干扰特征（双塔互信息下界与跨模态对比对齐详见第 7 章 §7.1 与第 11 章）；**Gumbel-Softmax**（`arXiv:1611.01144`）在离散对数几率上叠加 Gumbel 噪声并施以退火 Softmax，使前向近似离散选码而反向仍可平滑传梯（离散量化机理详见第 3 章 §3.1）。

**wav2vec 2.0 掩码对比学习**（`arXiv:2006.11477`）。七层卷积输出 50 Hz 潜向量 $\mathbf{z}_t$ 后分出两路：一路送入 Gumbel-Softmax 乘积量化模块得到离散目标 $\mathbf{q}_t$（量化数学归口第 3 章），另一路将掩码跨度 $\mathcal{M}$ 替换为掩码嵌入再经双向 Transformer 得到上下文向量 $\mathbf{c}_t$。

记单位余弦相似度为 $\mathrm{sim}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a}^\top \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2}$。对每个掩码帧采样 $N_{\mathrm{neg}}$ 个同句干扰量化向量 $\{\tilde{\mathbf{q}}_{t,j}\}_{j=1}^{N_{\mathrm{neg}}}$，对比 InfoNCE 损失（原论文取温度 $\kappa = 0.1$）定义为：

$$
\mathcal{L}_{\mathrm{InfoNCE}} = -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \ln \frac{\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right)}{\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa\right) + \sum_{j=1}^{N_{\mathrm{neg}}}\exp\!\left(\mathrm{sim}(\mathbf{c}_t, \tilde{\mathbf{q}}_{t,j})/\kappa\right)}
\tag{2-21}
$$

**极小手算玩具例与退化极限自检**。设维度 $D = 4$，干扰负样本数 $N_{\mathrm{neg}} = 3$，温度 $\kappa = 0.1$：

- **完全对齐情形**：取 $\mathbf{c}_t = \mathbf{q}_t = (1, 0, 0, 0)^\top$，三个负样本为另外三个正交基向量。正样本相似度为 $1$，负样本相似度均为 $0$，缩放后对数几率为 $(10, 0, 0, 0)$，代入式 (2-21) 得 $\mathcal{L} = \ln(1 + 3 e^{-10}) \approx 0.000136\ \mathrm{nats}$。
- **完全正交退化极限**：若 $\mathbf{c}_t$ 与正负样本全部正交（$\mathrm{sim} = 0$），所有指数项均为 $1$，无论温度 $\kappa$ 取何值，损失精确退化为随机猜测熵：

$$
\mathcal{L}_{\mathrm{InfoNCE}}^{\mathrm{orth}} = -\ln\frac{1}{1 + N_{\mathrm{neg}}} = \ln(1 + N_{\mathrm{neg}})
\tag{2-22}
$$

当 $N_{\mathrm{neg}} = 3$ 时，$\ln 4 \approx 1.386294\ \mathrm{nats}$，与 `E02-10` 实测值（对齐损失 $0.000136$、正交损失 $1.386294$、误差 $0.0$）逐位一致。此外，wav2vec 2.0 必须配合码本多样性损失防止乘积量化坍缩，且句内负采样可能误把同一句话里相同音素的另一帧当作负样本（假负例问题）。若需将预训练好的 wav2vec 2.0 接入字符级监督识别微调，下游 CTC 目标与贪心/束搜索解码详见第 5 章。

**HuBERT 迭代离线聚类与掩码预测**（`arXiv:2106.07447`）。HuBERT 保留与 wav2vec 2.0 相同的 50 Hz 七层卷积与 Transformer 主干，却以更简洁的方式根除了在线量化坍缩与假负例冲突：

1. **第 1 轮迭代**：在无标注语料的 39 维 MFCC 特征上运行离线 $k$-means（$K = 100$），生成每帧伪标签 $z_t$；
2. **第 2 轮及以后**：抽取上一轮 HuBERT 中间层（如 Base 模型第 6 或第 9 层）特征重新聚类（$K = 500$），获得音素纯度远高于 MFCC 的伪标签；
3. **掩码预测目标**：仅在掩码位置 $t \in \mathcal{M}$ 上计算上下文投影 $\mathbf{W}_p \mathbf{c}_t$ 与 $K$ 个聚类嵌入 $\{\mathbf{e}_c\}_{c=1}^K$ 的缩放余弦交叉熵（温度 $T_{\mathrm{hub}} = 0.1$，遵从 `N5`）：

$$
\mathcal{L}_{\mathrm{HuBERT}} = -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \ln \frac{\exp\!\left(\mathrm{sim}(\mathbf{W}_p \mathbf{c}_t, \mathbf{e}_{z_t})/T_{\mathrm{hub}}\right)}{\sum_{c=1}^{K}\exp\!\left(\mathrm{sim}(\mathbf{W}_p \mathbf{c}_t, \mathbf{e}_c)/T_{\mathrm{hub}}\right)}
\tag{2-23}
$$

只在掩码位置计算损失这一设计至关重要：若在未掩码帧上计入损失，模型只需记住前端局部声学映射即可拿高分，无需学习跨帧语言上下文；强制仅在被遮蔽的连续跨度内预测聚类编号，逼迫 Transformer 同时承担**声学建模**与**隐式音素语言建模**两项职责。

<a name="sec-2-3-3"></a>

### 2.3.3 语音主干谱系：WavLM、w2v-BERT 2.0、BEST-RQ、Whisper 与 AuT

在 wav2vec 2.0 与 HuBERT 奠基之后，语音与全模态编码器分化出三条互补的技术主线，各有清晰的工程定位：

- **WavLM（微软，`arXiv:2110.13900`）**：在 HuBERT 基础上新增**语料混合去噪预训练**（叠加干扰说话人与噪声，仅预测主说话人干净伪标签）及**门控相对位置偏置**，兼顾识别、说话人与副语言，成为 Mimi、FocalCodec 与 ZipCodec 首选语义教师（见第 3 章）。
- **w2v-BERT、BEST-RQ 与 Data2Vec 2.0**：结合卷积与自注意力的 **Conformer**（`arXiv:2005.08100`）奠定了现代语音编码器主干；w2v-BERT 1.0/2.0（`arXiv:2108.06209`、`2312.05187`，约 600M）联合对比与掩码双目标覆盖 143+ 语种，支撑 X-Codec 2.0 与 DualCodec；BEST-RQ（`arXiv:2202.01855`）用冻结随机投影与冻结码本消除坍缩；Data2Vec 与 **Data2Vec 2.0**（`arXiv:2202.03555`、`2212.07525`）回归 EMA 教师连续表征，后者仅编码可见帧并复用摊销教师，将预训练提速 $2\text{–}16\times$。
- **大规模多语种语音 SSL 谱系**：从千小时英语扩展至全球语种形成了清晰阶梯——Meta 的 **XLS-R**（`arXiv:2111.09296`，2B wav2vec 2.0，128 语种）与 **MMS**（`arXiv:2305.13516`，1,000+ 语种）、**Google USM**（`arXiv:2303.01037`，2B Conformer + BEST-RQ，1,200 万小时、300+ 语种）、开源轻量的 **mHuBERT-147**（`arXiv:2406.06371`，147 语种）、CMU/ESPnet 的 **XEUS**（`arXiv:2407.00837`，4,000+ 语种、100 万小时且含去混响目标），以及 **Meta Omnilingual ASR**（`arXiv:2511.09690`，7B Apache-2.0 开源多语种 SSL，覆盖 1,600+ 语种）。
- **发音器官与音节级极低率表征**：**SPARC**（`arXiv:2406.12998`）将语音解码为 50 Hz 的 14 通道声道运动学与基频响度变量，实现说话人与发音动作显式解耦；**Sylber**（`arXiv:2410.07168`）直接从波形提取约 $4\text{–}5\ \mathrm{Hz}$ 的音节级嵌入，把语音编码器与第 3 章超低帧率 token 及第 18 章发音生理建模贯通起来。
- **Whisper 编码器、SenseVoice、FastConformer 与 AuT**：Whisper（`arXiv:2212.04356`）凭借弱监督获得强抗噪能力，`v3-turbo` 保留 32 层编码器并将解码器裁至 4 层（809M），但受限于 30 秒补零；**Whisper-AT**（`arXiv:2307.03183`）证实其冻结编码器内部仍保留丰富环境声线索（加轻量头即可在 AudioSet 标注获高分），真正过滤非人声的是顶层 ASR 文本解码瓶颈。SenseVoice（`arXiv:2407.04051`）补足副语言；FastConformer（`arXiv:2305.05084`）以 $8\times$ Conv2D 支持缓存流式；Qwen3-Omni 的 **AuT**（`arXiv:2509.17765`，约 0.6B）在两千万小时混合音频上从零训练，原生输出 12.5 Hz。

| 编码器家族 | 预训练监督信号 | 输入与原生输出率 | 优势领域 | 典型下游角色与结构局限 |
|---|---|---|---|---|
| **HuBERT** | 迭代离线 $k$-means 掩码 CE | 16 kHz PCM $\to$ 50 Hz | 音素分离与无文本语音建模 | GSLM 与 SpeechTokenizer 教师；非流式、弱于非人声 |
| **WavLM** | 掩码 CE + 混合说话人去噪 | 16 kHz PCM $\to$ 50 Hz | 全谱语音（ASR + 说话人 + 抗混叠） | Mimi / FocalCodec 首选语义教师；非流式、非通用音效 |
| **w2v-BERT 2.0** | 对比 + 掩码双目标 Conformer | 16 kHz Fbank $\to$ 50 Hz | 143+ 语种跨语言语义对齐 | X-Codec 2.0 / DualCodec 语义干路；参数量较大（~600M） |
| **BEST-RQ / USM / Omnilingual** | 冻结随机投影或大规模多语种 SSL | 16 kHz Mel/PCM $\to$ 25～50 Hz | 300～4,000+ 语种与千万小时可扩展底座 | USM/XEUS/Omnilingual ASR（7B）；重计算、通常非因果 |
| **SPARC / Sylber** | 声道运动学回归 / 音节自监督切分 | 16 kHz PCM $\to$ 50 Hz / 4～5 Hz | 发音生理可解释解耦与极低率音节语义 | 衔接低率编解码器与临床语音；不适合通用环境声景 |
| **Whisper 编码器** | 大规模弱监督多语种转写/翻译 | 16 kHz Mel $\to$ 50 Hz | 强噪声多口音语音；冻结编码器仍存环境线索 | 众多 LALM 起点；30 s 固定补零、ASR 顶层瓶颈过滤非人声 |
| **Qwen3-Omni AuT** | 两千万小时混合语音与通用音频 | 16 kHz 128-Mel $\to$ 12.5 Hz | 原生低帧率语音与通用声学兼顾 | 免 30 s 补零、动态窗口流式；完整主干见第 4 章 |

<a name="sec-2-3-4"></a>

### 2.3.4 层级演化规律：从底层声学到中高层语言

理解自监督编码器时，有一个常见的工程误区：默认直接抽取 Transformer **最后一层**隐藏状态送入下游聚类或适配器。**SUPERB** 基准（`arXiv:2105.01051`）与 **Pasad 等人**的经典层级探测（`arXiv:2107.04734`、`2211.03929`）对 wav2vec 2.0、HuBERT 与 WavLM 的剖析揭示了一个稳定的“倒 U 形”规律：

1. **底层（第 1～3 层）**：仍紧贴卷积特征提取器，密集编码局部频谱包络、基频 $f_0$、信道混响与说话人身份信息，此时按音素聚类的纯度很低。
2. **中高层（约总层数的 60%～80%，如 12 层模型的第 6～9 层，24 层模型的第 15～21 层）**：跨帧注意力完成去噪与上下文消歧，声学无关的说话人差异被逐步压平，**音素与词级语义纯度达到峰值**。
3. **最顶层（最后 1～2 层）**：为了迎合预训练损失（重构被掩码的底层 MFCC 或聚类目标），表征反而向原始声学目标轻微回折，音素纯度往往略低于中高层。

在本章受控三层合成探测实验 `E02-11` 中，浅层由说话人特征主导，中层由音素原型主导，顶层叠加目标回归扰动。用相同确定性 $k$-means 探测三层输出，得到清晰的分层曲线：音素纯度按浅→中→顶依次为 **`0.2500 → 1.0000 → 0.7969`**（中层封顶、顶层回落），而说话人纯度从浅层的 **`1.0000`** 骤降至中层的 **`0.2500`**。

![图11 自监督语音编码器各层 k-means 音素纯度与说话人信息分层演化](../figures/fig11_ch02_kmeans_purity_layers.png)

读图 11 时，把两条交叉曲线牢记于心：若下游任务需要**语义 token 或语音识别**，应优先提取中高层表征；若下游任务需要**说话人识别、情绪感知或音色克隆**，则需保留浅层特征，或采用 SUPERB 范式的可学习层加权融合（保持权重非负归一）：

$$
\tilde{\mathbf{h}}_t = \sum_{\ell=1}^{L} w_\ell\, \mathbf{h}_t^{(\ell)}, \qquad w_\ell = \frac{\exp(\lambda_\ell)}{\sum_{j=1}^{L}\exp(\lambda_j)}
\tag{2-24}
$$

在工程实现中，式 (2-24) 仅新增 $L$ 个标量参数（例如 24 个浮点数），却能让冻结的预训练编码器在说话人识别、情感分析与语音转写之间自动切换最佳提取层深。

<a name="sec-2-3-5"></a>

### 2.3.5 [★★ 进阶选读] 通用音频编码器：BEATs 迭代声学分词、Audio-MAE 与 EAT / Dasheng

> **首遍选读提示**：若你当前主要构建纯人声语音识别或语音对话系统，可先跳过本小节直奔 §2.4；若你需要让全模态大模型同时听懂交响乐、厨房水壶鸣叫、警笛与复合环境声景，本小节解释为何语音 SSL 编码器在此失效以及通用音频编码器的核心设计。

**为什么纯语音 SSL 在音乐与环境音上会大幅退化**？语音具有鲜明的“单声部、一维时间顺序”特征：每一时刻几乎只有一个声道在发声，因此 wav2vec 2.0 与 HuBERT 只沿时间轴做一维帧切分。然而现实中的音乐与环境声（如 AudioSet 中的雨声叠加吉他与犬吠）是**多声部、二维时频重叠**的：不同频带在同一时刻承载着彼此独立的声源。一旦用一维时间帧把全频带压缩成单一向量，多声源信息就会互相污染。

因此，通用音频编码器普遍借用视觉 Transformer（ViT）范式，将二维对数梅尔谱切分为 $16 \times 16$ 的局部时频块（Patch）后进行二维注意力建模。沿着 CNN 基线到 ViT、JEPA 与音乐专用编码器，形成了六条互补路线：

1. **PANNs、AST 与 Audio-MAE**：**PANNs**（`arXiv:1912.10211`）奠定了大规模 AudioSet 卷积标注基线；AST（`arXiv:2104.01778`）以无卷积纯 ViT 建模二维梅尔块；Audio-MAE（`arXiv:2207.06405`）以 $80\%$ 掩码率重建被遮蔽梅尔块，充当 SemantiCodec 的通用语义骨干（见第 3 章）。
2. **BEATs（微软，`arXiv:2212.09058`）与 Whisper-AT**：BEATs 提出**迭代声学预训练**，交替优化离散声学 Tokenizer 与掩码标签预测 ViT，避免像素重建把容量耗费在高频背景噪声上；SALMONN 将 Whisper 与 BEATs 并联兼顾语音与环境声。另一方面，**Whisper-AT**（`arXiv:2307.03183`）表明冻结 Whisper 编码器加轻量时间注意头即可做强环境声标注，打破了“Whisper 完全抹除环境音”的常见误解。
3. **EAT（`arXiv:2401.03497`）与 EMA 自蒸馏**：沿袭 Data2Vec 2.0（`arXiv:2212.07525`）思想并结合二维**逆块掩码**，学生 $\boldsymbol{\theta}_{\mathrm{stu}}$ 仅见稀疏可见块，同时回归 EMA 教师 $\boldsymbol{\theta}_{\mathrm{tea}}$（$\eta \in (0.99, 0.9999)$）的帧级与句级完整表征：

$$
\boldsymbol{\theta}_{\mathrm{tea}} \leftarrow \eta\, \boldsymbol{\theta}_{\mathrm{tea}} + (1 - \eta)\, \boldsymbol{\theta}_{\mathrm{stu}}, \qquad
\mathcal{L}_{\mathrm{EAT}} = \mathcal{L}_{\mathrm{frame}}\!\left(\hat{\mathbf{h}}_{\mathcal{M}}^{\mathrm{stu}},\; \bar{\mathbf{h}}_{\mathcal{M}}^{\mathrm{tea}}\right) + \mathcal{L}_{\mathrm{utt}}\!\left(\hat{\mathbf{g}}^{\mathrm{stu}},\; \bar{\mathbf{g}}^{\mathrm{tea}}\right)
\tag{2-25}
$$

4. **Dasheng 与 CLAP**：Dasheng（`arXiv:2406.06992`）将通用音频 MAE 扩展至 1.2B 参数（衍生编解码器 DashengTokenizer 见第 3 章）；对比对齐音文的 **CLAP**（`arXiv:2206.04769`、`2211.06687`）及其评测指标归口第 7 与第 13 章。
5. **音频潜空间预测 JEPA（Audio-JEPA 与 WavJEPA）**：联合嵌入预测架构（JEPA）放弃像素级频谱重构，转为在抽象潜空间预测被遮蔽块表征。**Audio-JEPA**（`arXiv:2507.02915`）将掩码潜空间预测引入梅尔频谱块，**WavJEPA**（`arXiv:2509.23238`）进一步直接在原始波形上执行语义潜空间预测，规避频谱丢相损失并统一语音与环境声表征。
6. **音乐专用 SSL 与跨模态音乐编码器**：针对和声、节奏与长程曲式结构，**MERT**（`arXiv:2306.00107`）融合 RVQ-VAE 声学教师与恒 Q 变换（CQT）乐理教师；**MusicFM**（`arXiv:2311.03318`）以 BEST-RQ 构建音乐基础模型；**MuQ / MuQ-MuLan**（`arXiv:2501.01108`）以梅尔残差量化自监督联合中英音乐-文本对比对齐；**CLaMP 2**（`arXiv:2410.13267`）与 **CLaMP 3**（`arXiv:2502.10362`）将音频、MIDI、乐谱与百余语种文本对齐至统一检索空间（音乐生成归口第 8 章）。

---

<a name="sec-2-4"></a>

## 2.4 五类跨模态投影适配器与帧率压缩

有了 50 Hz（如 Whisper、WavLM、BEATs）或 12.5 Hz（如 AuT、FastConformer）的连续音频特征 $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$ 之后，能否直接把它们拼接到文本大语言模型（隐藏维度 $d_{\mathrm{llm}}$）的输入词向量之前？

先做一笔决定系统预算的**长音频序列算术**（与 `E02-16` 对应）。设一段 **10 分钟（$600\ \mathrm{s}$）** 录音加 $L_{\mathrm{txt}} = 128$ 个文本提示 token，接入 32 层、8 个键值头、头维 $d_h = 128$、BF16 精度的大语言模型：

- 原始 16 kHz 波形：$9{,}600{,}000$ 个采样点；100 Hz 对数梅尔谱：$60{,}000$ 帧；
- 直接送入 50 Hz Whisper 输出：$T' = 30{,}000$ 个向量，拼接文本后总长 $30{,}128$，单层自注意力计算对数 $9.08 \times 10^8$，KV 缓存达 $3{,}766.0\ \mathrm{MiB}$；
- 经 $4\times$ 下采样至 **12.5 Hz**：$T_a = 7{,}500$ 个 token，自注意力计算对数缩减 **$15.6\times$**，KV 缓存降至 $953.5\ \mathrm{MiB}$；
- 对照同段录音的英文口语转写（约 2.5 token/秒）：仅约 **$1{,}500$ 个文本 token**——即便压到 12.5 Hz，音频序列密度仍约为纯文本的 $5$ 倍。

这就是跨模态投影适配器（Connector / Projector）的核心使命：在**尽量不丢弃语义与关键副语言线索**的前提下，将连续编码器输出 $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$ 映射为与大模型兼容的低帧率表征 $\mathbf{Z}_a = g_{\mathrm{conn}}(\mathbf{H}_a) \in \mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$，使范式 B（连续编码器 + 适配器 $\to$ 文本大模型）的自回归条件概率得以高效计算：

$$
P(\mathbf{y}_{\mathrm{txt}} \mid \mathbf{X}_{\mathrm{mel}}, \mathbf{p}) = \prod_{i=1}^{L_y} P_\theta\!\left(y_i \mid y_{<i},\; g_{\mathrm{conn}}\!\left(f_{\mathrm{enc}}(\mathbf{X}_{\mathrm{mel}})\right),\; \mathbf{E}(\mathbf{p})\right)
\tag{2-26}
$$

2023～2026 年间，工业界与学术界围绕式 (2-26) 演化出了**五类拓扑截然不同的投影适配器**。本章配套核 `ssl_kmeans_projector.py` 已用纯 NumPy 逐一实现了全部五类模块。

![图97 连续音频编码器衔接大语言模型的五类投影适配器拓扑对比](../figures/fig97_concept_five_adapters.png)

读图 97 时，沿着“固定步幅局部拼接 → 窗口注意力摘要 → 内容自适应变速发射 → 外置门控交叉注入”的演进主轴，对比每一类结构如何处理序列长度与时间对齐。

<a name="sec-2-4-1"></a>

### 2.4.1 第一类：帧堆叠多层感知机（Frame-Stack MLP）

**机制与精确张量操作**。这是最简明却在 2024～2026 年成为主流基线的方案，代表作包括 SLAM-ASR（`arXiv:2402.08846`）、LTU（`arXiv:2305.10790`）、Ultravox 与 Audio Flamingo 3（`arXiv:2507.08128`）。它不引入循环或注意力，直接将连续 $r$ 帧沿通道维拼成宽向量（尾部不足时补零），再用带 GELU 或 SwiGLU 的两层感知机投影至 $d_{\mathrm{llm}}$：

$$
\tilde{\mathbf{H}} = \operatorname{Reshape}\!\left(\mathbf{H}_a,\; \left[B,\; \lceil T'/r \rceil,\; r d_a\right]\right), \qquad
\mathbf{Z}_a = \sigma\!\left(\tilde{\mathbf{H}}\mathbf{W}_1 + \mathbf{b}_1\right)\mathbf{W}_2 + \mathbf{b}_2 \in \mathbb{R}^{B \times \lceil T'/r \rceil \times d_{\mathrm{llm}}}
\tag{2-27}
$$

其中权重矩阵形状为 $\mathbf{W}_1 \in \mathbb{R}^{(r d_a) \times d_{\mathrm{mid}}}$、$\mathbf{W}_2 \in \mathbb{R}^{d_{\mathrm{mid}} \times d_{\mathrm{llm}}}$。以 50 Hz 编码器为例：取 $r = 4$ 降至 $12.5\ \mathrm{Hz}$；Ultravox 在 Whisper-v3-turbo 之上取 $r = 8$，一步压至 **$6.25\ \mathrm{Hz}$**。在 `E02-12` 中，输入张量形状 `(2, 100, 16)` 经 $r = 4$ 堆叠后先变为 `(2, 25, 64)`，再映射为 `(2, 25, 24)`。

**工程利弊**。Frame-Stack MLP 参数量适中、优化极稳定、严格保持帧级先后顺序，在 SLAM-ASR 中被证明在纯语音识别上与复杂 Q-Former 旗鼓相当；但它属于无重叠硬切块，块边界处的跨帧交互完全依赖后续大模型自注意力完成。

<a name="sec-2-4-2"></a>

### 2.4.2 第二类：步幅一维卷积与平均池化下采样（Strided Conv1D / AvgPool）

**机制与精确张量操作**。代表作包括 Qwen-Audio（`arXiv:2311.07919`）、Qwen2-Audio（`arXiv:2407.10759`，步幅 2 平均池化降至 25 Hz 再接线性层）、Qwen3-Omni AuT（前级 $8\times$ Conv2D 原生 12.5 Hz）与 Voxtral Realtime（因果池化 $p=4$ 降至 12.5 Hz）。

对输入 $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$，核宽 $k$、步幅 $r$、权重 $\mathbf{W}_{\mathrm{conv}} \in \mathbb{R}^{d_{\mathrm{llm}} \times d_a \times k}$ 的步幅一维卷积定义为：

$$
\mathbf{Z}_a[b, t, o] = b_o + \sum_{c=1}^{d_a}\sum_{u=0}^{k-1} W_{\mathrm{conv}}[o, c, u]\, \mathbf{H}_a^{\mathrm{pad}}[b,\; r t + u,\; c], \qquad T_a = \left\lfloor \frac{T' + p_L + p_R - k}{r} \right\rfloor + 1
\tag{2-28}
$$

与帧堆叠的关键区别在于核宽 $k$ 可大于步幅 $r$（例如 $k = 5, r = 4$），在相邻输出 token 之间自然引入平滑重叠，减轻硬切块带来的边界伪影。在流式系统中只需设置左侧填充 $p_L = k - 1, p_R = 0$，即可确保严格因果性。在 `E02-12` 的因果泄漏探针测试中，将输入第 41 帧及之后的全部特征加上 $10.0$ 的剧烈扰动，因果步幅卷积前 11 个输出帧（仅依赖输入索引 $\le 40$）的最大数值变化为精确的 **$0.0$**。

<a name="sec-2-4-3"></a>

### 2.4.3 第三类：窗口级 Q-Former 交叉注意力重采样（Window Q-Former）

**机制与精确张量操作**。源于 **BLIP-2**（`arXiv:2301.12597`）的全局 Q-Former（以及 **Flamingo** `arXiv:2204.14198` 的 **Perceiver Resampler**）用固定数量的可学习查询向量压缩变长输入；但若直接作用于整段音频，一旦推理时长远超训练时长，查询就会被过度稀释而发生**长度泛化崩溃**。

SALMONN（`arXiv:2310.13289`）提出的窗口级 Q-Former 化解了这一矛盾：将 50 Hz Whisper + BEATs 拼接特征切分为 $M_w = \lceil T' / W \rceil$ 个固定窗口 $\mathbf{H}_a^{(w)} \in \mathbb{R}^{W \times d_a}$（典型取 $W = 17$ 帧，约 $0.34\ \mathrm{s}$），在每窗内独立用 $N_q$ 个查询 $\mathbf{Q} \in \mathbb{R}^{N_q \times d_q}$ 做交叉注意力再按序拼回：

$$
\begin{aligned}
\mathbf{Z}_a^{(w)} &= \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\left(\mathbf{H}_a^{(w)}\mathbf{W}_K\right)^\top}{\sqrt{d_q}}\right)\left(\mathbf{H}_a^{(w)}\mathbf{W}_V\right)\mathbf{W}_O \in \mathbb{R}^{N_q \times d_{\mathrm{llm}}}, \\
\mathbf{Z}_a &= \operatorname{Concat}_{w=1}^{M_w}\!\left(\mathbf{Z}_a^{(w)}\right) \in \mathbb{R}^{B \times (M_w N_q) \times d_{\mathrm{llm}}}
\end{aligned}
\tag{2-29}
$$

**数字算例与权衡**。当 $W = 17$、$N_q = 1$ 时，输入 102 帧（2.04 秒）压缩为 $M_w = 6$ 个 token（压缩比 $17\times$，等效帧率仅 **$2.94\ \mathrm{Hz}$**，见 `E02-13`）；在 10 分钟录音上仅生成 $1{,}765$ 个 token，与纯文本长度处于同一量级。但极致压缩的代价是**窗内时间定位模糊**：若一个 $0.34\ \mathrm{s}$ 窗口内连续出现两个快速音节或短打断，单个查询向量会把它们的精确起止时间戳揉合在一起，因此窗口 Q-Former 非常适合长音频理解与摘要，却不适合毫秒级时间戳对齐或全双工打断控制。

<a name="sec-2-4-4"></a>

### 2.4.4 第四类：CIF / C-Former 内容自适应软积分（Adaptive Variable Rate）

**物理直觉**。前三类适配器都采用**固定时钟下采样**：无论用户是在快速念绕口令，还是陷入了三秒钟的安静停顿，它们都机械地以相同频率输出 token，既浪费静音上下文，又在快语速辅音簇上捉襟见肘。借鉴端到端识别中的**连续积分发放 CIF**（Dong & Xu，`arXiv:1905.11235`），X-LLM（`arXiv:2305.04160`）引入 **C-Former**（CIF + Transformer），像神经元膜电位一样工作：每一帧按信息密度贡献权重 $\alpha_t \in (0, 1)$，静音帧权重趋近于 0，有效语音帧权重较大，每当累积电位跨过阈值 $\beta_{\mathrm{cif}}$（通常取 $1.0$），便发放一个对齐词级边界的融合向量。

**零跳步数学推导**。对单条语料的连续特征 $\mathbf{h}_t \in \mathbb{R}^{d_a}$（$t = 1, \dots, T'$），先预测每帧发放权重 $\alpha_t = \sigma(\mathbf{w}_\alpha^\top \mathbf{h}_t + b_\alpha) \in (0, 1)$。维护标量累积权重 $a$ 与向量累积器 $\mathbf{c}$（初值均为 0），逐帧扫描更新：

$$
\begin{aligned}
&\text{if } a + \alpha_t < \beta_{\mathrm{cif}}: \quad a \leftarrow a + \alpha_t, \qquad \mathbf{c} \leftarrow \mathbf{c} + \alpha_t \mathbf{h}_t, \\
&\text{if } a + \alpha_t \ge \beta_{\mathrm{cif}}: \quad \alpha_{t,1} = \beta_{\mathrm{cif}} - a, \quad \alpha_{t,2} = \alpha_t - \alpha_{t,1}, \\
&\qquad\qquad\qquad\quad \mathbf{z}_j = \frac{1}{\beta_{\mathrm{cif}}}\left(\mathbf{c} + \alpha_{t,1}\mathbf{h}_t\right)\mathbf{W}_p, \quad
a \leftarrow \alpha_{t,2}, \quad \mathbf{c} \leftarrow \alpha_{t,2}\mathbf{h}_t
\end{aligned}
\tag{2-30}
$$

当 $\beta_{\mathrm{cif}} = 1.0$ 时，每次发放的权重恰好凑满 1，因此未投影前的融合向量 $\mathbf{c} + \alpha_{t,1}\mathbf{h}_t$ 严格是参与帧的**凸组合**，跨边界帧则按 $(\alpha_{t,1}, \alpha_{t,2})$ 无缝劈分给前后两个 token，使全过程对 $\alpha_t$ 几乎处处可微。此外，由于每一帧权重 $\alpha_t$ 要么并入某次发放（消耗总量 $\beta_{\mathrm{cif}}$），要么留存在末尾残余累加器 $a_{\mathrm{rem}} \in [0, \beta_{\mathrm{cif}})$ 中，由此必然满足精确的**权重守恒定理**：

$$
\tilde{L}\,\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=1}^{T'} \alpha_t, \qquad \tilde{L} = \left\lfloor \frac{1}{\beta_{\mathrm{cif}}}\sum_{t=1}^{T'} \alpha_t \right\rfloor
\tag{2-31}
$$

**极小手算玩具例**（严格对应 `E02-14`）。设 10 帧语音的权重序列为：前 3 帧静音 $(0.05, 0.05, 0.05)$，第 3～5 帧为第一词 $(0.40, 0.50, 0.30)$，第 6～7 帧静音 $(0.05, 0.05)$，第 8～9 帧为第二词 $(0.60, 0.70)$，阈值 $\beta_{\mathrm{cif}} = 1.0$。逐帧累加如下：

- $t = 0, 1, 2$：累积 $a$ 依次为 $0.05 \to 0.10 \to 0.15 < 1$（静音不发放）；
- $t = 3$：$a = 0.55 < 1$；$t = 4$：$0.55 + 0.50 = 1.05 \ge 1$，在 **$t = 4$ 首次发放**（劈分 $0.45 / 0.05$），残余 $a \leftarrow 0.05$；
- $t = 5, 6, 7$：$a$ 依次为 $0.35 \to 0.40 \to 0.45 < 1$（句中停顿不发放）；
- $t = 8$：$0.45 + 0.60 = 1.05 \ge 1$，在 **$t = 8$ 第二次发放**（劈分 $0.55 / 0.05$），残余 $a \leftarrow 0.05$；
- $t = 9$：$a = 0.05 + 0.70 = 0.75 < 1$，扫描结束。

检验式 (2-31) 守恒：权重总和 $\sum \alpha_t = 2.75$，发放 token 数 $\tilde{L} = 2$（索引 `[4, 8]`），末尾残余 $a_{\mathrm{rem}} = 0.75$，$2 \times 1.0 + 0.75 = 2.75$，守恒误差为精确 $0.0$。CIF 把输出速率自适应对齐到约 2.5～4 Hz 语速，但工程上的主要脆弱点在于**训练与推理长度缩放失配**：训练期常借助目标文本长度对 $\alpha_t$ 施加缩放归一化，而推理期无参考长度可用，一旦遇到强背景噪声或长停顿，微小正偏置的 $\alpha_t$ 会在长时间累积后触发幽灵 token（幻觉发放）。

<a name="sec-2-4-5"></a>

### 2.4.5 第五类：门控交叉注意力（Gated Cross-Attention / `XATTN-Dense`）

**机制与精确张量操作**。前四类适配器都把音频向量作为前缀 token 并入大模型自注意力序列，随着音频变长，自注意力计算量与 KV 缓存同步膨胀。

Audio Flamingo 1（`arXiv:2402.01831`）与 Audio Flamingo 2（`arXiv:2503.03983`）借用 **Flamingo**（`arXiv:2204.14198`）的门控交叉注意力架构，将音频表征 $\mathbf{Z}_a \in \mathbb{R}^{B \times T_a \times d_{\mathrm{llm}}}$ **留在自注意力主干之外**，仅在交错层中用双曲正切门控 $\tanh(\gamma_\ell)$ 经交叉注意力注入文本隐藏状态 $\mathbf{X}_{\mathrm{txt}}^{(\ell)}$：

$$
\mathbf{Y}_{\mathrm{txt}}^{(\ell)} = \mathbf{X}_{\mathrm{txt}}^{(\ell)} + \tanh(\gamma_\ell)\,\operatorname{Softmax}\!\left(\frac{\left(\mathbf{X}_{\mathrm{txt}}^{(\ell)}\mathbf{W}_Q\right)\left(\mathbf{Z}_a\mathbf{W}_K\right)^\top}{\sqrt{d_k}}\right)\left(\mathbf{Z}_a\mathbf{W}_V\right)\mathbf{W}_O
\tag{2-32}
$$

**零初始化恒等退化极限**。训练初始令标量门控 $\gamma_\ell = 0$，由于 $\tanh(0) = 0$，式 (2-32) 严格退化为 $\mathbf{Y}_{\mathrm{txt}}^{(\ell)} \equiv \mathbf{X}_{\mathrm{txt}}^{(\ell)}$（`E02-15` 实测最大差异为精确 $0.0$）。这一性质极其优雅：即使大模型权重全部冻结，在训练第 0 步也不会向文本主干注入任何随机噪声，避免了跨模态冷启动时的梯度震荡与文本能力灾难性遗忘。

更显著的优势在于**长音频复杂度解耦**。比较前缀拼接型自注意力与门控交叉注意力的总注意力计算对数：

$$
C_{\mathrm{prefix}} = (L_{\mathrm{txt}} + T_a)^2, \qquad
C_{\mathrm{xattn}} = L_{\mathrm{txt}}^2 + L_{\mathrm{txt}}\, T_a
\tag{2-33}
$$

前缀模式下，自注意力 KV 缓存显存随总长度线性增长，将 50 Hz 序列以因子 $r$ 下采样后，KV 缓存与计算量的节省比近似为：

$$
\frac{\mathrm{KV}_{\mathrm{raw}}}{\mathrm{KV}_{r}} = \frac{T' + L_{\mathrm{txt}}}{T'/r + L_{\mathrm{txt}}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r, \qquad
\frac{C_{\mathrm{raw}}}{C_{r}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r^2
\tag{2-34}
$$

而在门控交叉注意力模式下，**文本自注意力的 KV 缓存完全独立于音频时长 $T_a$**。在 `E02-16` 的 10 分钟（$600\ \mathrm{s}$）长音频综合算例（$L_{\mathrm{txt}} = 128$）中，五类适配器的精确开销对比如下：

| 适配器配置（10 分钟音频，50 Hz 编码器，$L_{\mathrm{txt}}=128$） | 音频 token 数 $T_a$ | 等效帧率（Hz） | 注意力计算对数 | 相对 50 Hz 原始计算缩减 | 自注意力 KV 缓存（MiB） |
|---|---|---|---|---|---|
| 无压缩原始 50 Hz 前缀 | $30{,}000$ | $50.00$ | $9.08 \times 10^8$ | $1.0\times$ | $3{,}766.0$ |
| **1. Frame-Stack MLP ($r=4$)** | $7{,}500$ | $12.50$ | $5.82 \times 10^7$ | $15.6\times$ | $953.5$ |
| **1b. Frame-Stack MLP ($r=8$，Ultravox 风格)** | $3{,}750$ | $6.25$ | $1.50 \times 10^7$ | $60.4\times$ | $484.8$ |
| **2. Strided Conv1D ($s=4$)** | $7{,}500$ | $12.50$ | $5.82 \times 10^7$ | $15.6\times$ | $953.5$ |
| **3. Window Q-Former ($W=17, N_q=1$)** | $1{,}765$ | $2.94$ | $3.58 \times 10^6$ | $253.3\times$ | $236.6$ |
| **4. CIF / C-Former（自适应 $\sim 3.5\ \mathrm{Hz}$）** | $2{,}100$ | $3.50$ | $4.96 \times 10^6$ | $182.9\times$ | $278.5$ |
| **5. Gated Cross-Attention（12.5 Hz KV）** | $7{,}500$（外置） | $12.50$ | **$9.76 \times 10^5$** | **$929.7\times$** | **$16.0$** |

![图12 十分钟音频下五类适配器的 token 数、自注意力计算对与 KV 缓存显存压缩对比](../figures/fig12_ch02_projector_compression.png)

读图 12 可见门控交叉注意力在十分钟长音频上的显著显存优势：自注意力 KV 缓存锁定在 16.0 MiB，注意力计算对数缩减近千倍。然而，NVIDIA 在 **Audio Flamingo 3**（`arXiv:2507.08128`）中却放弃了交叉注意力，回归了朴素的 **MLP 投影器**。

原因在于深层跨模态推理与原生对话需求：在交叉注意力架构中，音频 token 无法在大模型全层自注意力里直接做多跳推理和图文音穿插，也难以扩展至流式语音对话与声学思维链（见第 7 章）。因此，工业界逐渐收敛到“12.5 Hz / 6.25 Hz 低帧率编码器 + 轻量 MLP 或步幅卷积”的平衡方案。

![图13 主流语音与全模态编码器及适配器输出帧率演进谱系](../figures/fig13_ch02_audio_encoder_rates.png)

读图 13 可以看清 2020～2026 年连续前端与适配器帧率的宏观收敛曲线：从 100 Hz 梅尔谱和 50 Hz 自监督编码器起步，经 25 Hz 过渡，最终全面汇聚在 **12.5 Hz（80 ms/帧）** 这一全双工流式实时标准，以及面向超长上下文与低成本推理的 **6.25 Hz（160 ms/帧）** 极简前沿。

> **全模态桥接：音频编码器如何与视觉编码器（SigLIP 2 / Qwen-ViT）协同进入同一主干**。在真正的全模态大模型中，上述 12.5–25 Hz 音频编码器并非孤立运行，而是与可变分辨率视觉编码器并行接入同一大语言模型——例如 MiniCPM-o 4.5 与 Gemma 4 采用支持原生宽高比的 **SigLIP 2**（`arXiv:2502.14786`），Qwen3-Omni 采用支持动态时空分块的 **Qwen-ViT**（`arXiv:2509.17765`）。三模态速率量级差异悬殊：口语文本约 $2.5\text{–}4\ \mathrm{tokens/s}$，低率音频为 $12.5\text{–}25\ \mathrm{tokens/s}$，而 $2\ \mathrm{fps}$ 视频流经空间合并后仍高达 $130\text{–}500\ \mathrm{tokens/s}$。如何用三维时间位置编码（TMRoPE）对齐音视双流详见第 4 章 §4.3，如何在预训练期防止高密度视频梯度淹没稀疏音频梯度详见第 10a 章 §10a.4。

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

结合前四节的数学特性与成本账，下表给出五类典型业务场景的推荐选型起点（定量基准分数与四条评测红线详见第 13 章）：

| 目标应用场景 | 推荐听觉前端与编码器 | 推荐跨模态适配器 | 目标输出帧率 | 核心权衡依据与跨章衔接 |
|---|---|---|---|---|
| **高精多语种语音转写与 LLM-ASR** | Whisper-v3-turbo / SenseVoice / FastConformer | Frame-Stack MLP ($r=4$ 或 $r=5$) 或 LFR | 10～16.7 Hz | 保持帧级对齐、训练简单稳定；解码与后处理见第 5 章 |
| **通用音频理解（语音+音乐+音效）** | Qwen3-Omni AuT 或 Whisper + BEATs / EAT 双路 | 轻量 MLP / 步幅 Conv（或超长音频用窗口 Q-Former） | 3～12.5 Hz | 二维频谱块补齐多声部环境音盲区；推理与 CoT 见第 7 章 |
| **低延迟流式转写与全双工语音交互** | Voxtral Realtime 因果编码器 / 因果 FastConformer | 严格因果步幅 Conv1D / 因果池化 | 12.5 Hz（80 ms） | 零未来前瞻，严守流式因果底线；全双工调度见第 9～10 章 |
| **超长录音（10 分钟～数小时）问答** | AuT 动态窗口 / 滑窗 CLAP / Whisper 分块 | 高倍率 MLP ($r=8$) / Window Q-Former / XATTN-Dense | 2.9～6.25 Hz | 控制 KV 缓存与平方注意力爆炸；服务期优化见第 12 章 |
| **离散神经音频编解码器的语义教师** | 冻结 WavLM（中高层）或 w2v-BERT 2.0 / SenseVoice | 层加权融合或中间层直接抽特征 | 25～50 Hz | 优先取 60%～80% 音素纯度峰值层；蒸馏细节见第 3 章 |

<a name="sec-2-5-3"></a>

### 2.5.3 本章 16 道零 GPU 动手练习（`E02-01` ～ `E02-16`）

在仓库根目录运行以下命令，即可在普通笔记本 CPU 上约 0.2 秒内一次性复现全部 16 道确定性实验（所有代码核位于 `codes/chapters/ch02/core/`）：

```bash
.venv/bin/python -m codes.chapters.ch02.chapter02_experiments
.venv/bin/python -m codes.chapters.ch02.examples.generate_ch02_audio --check
```

以下 $16$ 道练习按由浅入深分为两层，覆盖从短时谱特征到跨模态投影适配器的完整数值链条：

| 练习层级 | 涵盖题号 | 核心训练主题 | 对应正文 |
|---|---|---|---|
| **基础与核心练习** | [E02-01](#e02-01)～[E02-08](#e02-08) | HTK/Slaney 梅尔标度、STFT COLA、DCT-II 与 MFCC、$f_0$ 与反演探针、卷积感受野与因果前瞻 | §2.1～§2.2 |
| **★ 进阶与前沿延伸练习** | [E02-09](#e02-09)～[E02-16](#e02-16) | $k$-means++ 惯量、InfoNCE 正交极限、HuBERT 分层纯度、五类适配器机制与 10 分钟算力账本 | §2.3～§2.4 |

<a id="e02-01"></a>

#### E02-01：HTK 与 Slaney 80 通道梅尔滤波器组对比与白噪声倾斜

**题目**：在采样率 $f_s = 16\ \mathrm{kHz}$、$N_{\mathrm{fft}} = 512$、通带 $[0, 8{,}000]\ \mathrm{Hz}$ 下构造 $K_{\mathrm{mel}} = 80$ 通道的 HTK（单位峰值）与 Slaney（单位面积）三角梅尔滤波器组。依据式(2-2)～(2-4)，分别计算：（1）两标度在 $f = 1{,}000\ \mathrm{Hz}$ 处的梅尔值；（2）中心频率低于 $1\ \mathrm{kHz}$ 的通道数量；（3）在平坦白噪声功率谱下，高频四分之一通道与低频四分之一通道平均行和之比。

**参考答案**：代入式(2-2)～(2-4)与数值脚本核对：

- **（1）$1\ \mathrm{kHz}$ 标度锚点**：HTK 标度给出 $2595 \log_{10}(1 + 1000/700) \approx 999.986\ \mathrm{Mel}$；Slaney 线性段斜率为 $200/3\ \mathrm{Hz/Mel}$，在 $1\ \mathrm{kHz}$ 拐点处精确等于 $15.0\ \mathrm{Mel}$。
- **（2）$1\ \mathrm{kHz}$ 以下通道数与白噪声倾斜**：HTK 在 $1\ \mathrm{kHz}$ 以下分配 $28$ 个通道，Slaney 分配 $26$ 个通道。由于高频三角滤波器支撑带宽随频率指数拉宽，单位峰值 HTK 汇集更多频点，导致白噪声高低频能量比高达 $6.515\times$；而 Slaney 施加 $2/(f_{b+2}-f_b)$ 面积归一化后，高低频比稳定在 $1.005\times$。

**物理启示**：不应混用两套滤波器提取与推理权重；Whisper 与 `librosa` 默认采用面积归一化的 Slaney 谱，若误输入未归一化的 HTK 梅尔谱会人为引入超过 $8\ \mathrm{dB}$ 的高频倾斜。

<a id="e02-02"></a>

#### E02-02：STFT 汉宁窗 COLA 完美重建与频率分辨率网格

**题目**：在 $f_s = 16\ \mathrm{kHz}$ 下生成 $80$ 帧连续浊音元音轨迹，总长 $N = 400 + 79 \times 160 = 13{,}040$ 采样点（约 $0.815\ \mathrm{s}$），采用 $N_{\mathrm{fft}} = 400$、帧移 $H = 160$ 的汉宁窗做实数 STFT 与加权叠加逆变换。求复数谱矩阵形状、内部区间 $[400, N-400)$ 的最大绝对重建误差，以及 $N_{\mathrm{fft}} \in \{256, 512, 1024\}$ 对应的频点间隔 $\Delta f$。

**参考答案**：依据式(2-1)及 §2.1 短时窗叠加性质逐步核验：

- **谱形状与 COLA 误差**：实信号的非负频点数为 $N_{\mathrm{fft}}/2 + 1 = 201$，时间帧数为 $80$，故复数谱矩阵维度为 $201 \times 80$。在远离首尾截断区的内部采样点上，汉宁窗满足恒定叠加条件，逆变换最大绝对误差仅 $3.33 \times 10^{-16}$（双精度机器零）。
- **时频分辨权衡网格**：频点间隔 $\Delta f = f_s / N_{\mathrm{fft}}$ 依次为 $16{,}000 / 256 = 62.5\ \mathrm{Hz}$、$16{,}000 / 512 = 31.25\ \mathrm{Hz}$ 与 $16{,}000 / 1{,}024 = 15.625\ \mathrm{Hz}$（脚本四舍五入输出 $15.62\ \mathrm{Hz}$）。

**物理启示**：短窗提供更敏锐的爆破音瞬态时间定位，却以粗糙频点间隔为代价；长窗能够分辨密集基频谐波，但会抹平快速音节过渡。

<a id="e02-03"></a>

#### E02-03：正交 DCT-II 矩阵与 39 维 MFCC 协方差去相关验证

**题目**：在 `E02-02` 的 $80$ 帧 $16\ \mathrm{kHz}$ 语音上提取 $40$ 频带对数梅尔谱（$N_{\mathrm{fft}} = 400, H = 160$），按式(2-6)构造 $40 \times 40$ 正交 DCT-II 矩阵 $\mathbf{C}$，并按式(2-7)以回归窗宽 $W_\Delta = 2$ 计算前 $13$ 维静态倒谱及其一阶、二阶差分组成 39 维 MFCC。验证 $\mathbf{C}\mathbf{C}^\top = \mathbf{I}_{40}$ 的最大误差、39 维特征矩阵形状，以及式(2-8)的协方差非对角能量比变化。

**参考答案**：逐步代入正交性检验与协方差能量分解：

- **正交性与特征维度**：$40 \times 40$ 规范正交 DCT-II 矩阵满足 $\max|\mathbf{C}\mathbf{C}^\top - \mathbf{I}_{40}| = 5.06 \times 10^{-15}$，达到双精度机器精度；$13$ 维静态倒谱叠加 $\Delta$ 与 $\Delta^2$ 后形成 $39 \times 80$ 的特征矩阵。
- **去相关效果**：按式(2-8)计算 $\rho_{\mathrm{off}}(\mathbf{\Sigma}) = \|\mathbf{\Sigma} - \operatorname{diag}(\mathbf{\Sigma})\|_F / \|\mathbf{\Sigma}\|_F$，原始 40 频带对数梅尔谱因相邻三角窗交叠高达 $0.9225$，经 40 维 DCT-II 旋转后显著降至 $0.7821$。

**物理启示**：DCT-II 本质上是对光滑对数谱包络做近似 Karhunen–Loève 正交旋转，适合传统对角协方差 GMM；但深度卷积与注意力网络能直接利用局部频带邻接结构，因此现代端到端模型更偏好直接输入高维对数梅尔谱。

<a id="e02-04"></a>

#### E02-04：帧能量、自相关基频追踪与 40/8 通道梅尔反演探针

**题目**：在 $f_s = 16\ \mathrm{kHz}$ 的 $0.815\ \mathrm{s}$ 四元音浊音信号（真值基频 $f_0(t) = 150 + 25\sin(2\pi \cdot 1.2 t)\ \mathrm{Hz}$）上完成三项物理探针：（1）用 $N_{\mathrm{win}} = 400, H = 160$ 按式(2-9)求平均帧 RMS 能量（$\mathrm{dB}$）；

（2）用 $N_{\mathrm{win}} = 512, H = 160$ 按式(2-10)做归一化自相关与抛物线插值估计基频，求浊音占比与 $f_0$ 平均绝对误差；（3）按式(2-11)对 $40$ 与 $8$ 通道梅尔谱执行阻尼伪逆加 16 轮 Griffin–Lim 还原，比较对数谱距离（$\mathrm{LSD}$）。

**参考答案**：逐项核算声学探针指标：

- **（1）能量与基频追踪**：该全浊音轨迹的平均帧 RMS 能量为 $-12.56\ \mathrm{dB}$；自相关检测出 $100\%$ 浊音帧（浊音占比 $1.0$），抛物线亚采样精修将基频平均绝对误差压低至 $0.092\ \mathrm{Hz}$。
- **（2）通道数对谱包络保真的影响**：经阻尼伪逆与 16 轮相位迭代还原后，$40$ 通道梅尔谱的对数谱距离为 $26.428\ \mathrm{dB}$，而压缩至 $8$ 通道时失真升至 $47.777\ \mathrm{dB}$。

**物理启示**：梅尔滤波器组的多对一加权求和与丢弃相位均属不可逆信息折损；过低的梅尔通道数会彻底抹平声道共振峰与精细谐波结构，令下游声码器或理解模块失去音色辨识依据。

<a id="e02-05"></a>

#### E02-05：wav2vec 2.0 七层原始波形卷积的步幅与感受野递推

**题目**：wav2vec 2.0、HuBERT 与 WavLM 共享七层 `valid` 一维波形卷积前端，输入为 $16\ \mathrm{kHz}$ 原始 PCM，各层 $(k_\ell, s_\ell, d_\ell)$ 依次为 $(10, 5, 1)$、四层 $(3, 2, 1)$ 及两层 $(2, 2, 1)$。利用式(2-12)与式(2-13)手算累积步幅 $S_7$、感受野 $R_7$、输出帧率与相邻帧重叠时长，并确认与第 0 章核心函数一致。

**参考答案**：按式(2-12)与式(2-13)逐层展开递推（初值 $S_0 = 1, R_0 = 1$）：

- **累积步幅与帧率**：$S_7 = 5 \times 2^6 = 320$ 采样点，在 $16\ \mathrm{kHz}$ 下对应帧移 $320 / 16 = 20.0\ \mathrm{ms}$，输出帧率 $16{,}000 / 320 = 50.0\ \mathrm{Hz}$。
- **感受野与重叠窗口**：各层前置步幅依次为 $1, 5, 10, 20, 40, 80, 160$，代入求和得 $R_7 = 1 + 9\cdot 1 + 2\cdot(5 + 10 + 20 + 40) + 1\cdot(80 + 160) = 400$ 采样点（$25.0\ \mathrm{ms}$）。相邻输出帧之间的重叠时长为 $(400 - 320)/16 = 5.0\ \mathrm{ms}$，与第 0 章步幅感受野函数完全吻合。

**物理启示**：七层端到端波形卷积恰好复刻了传统语音学“$25\ \mathrm{ms}$ 窗长、$20\ \mathrm{ms}$ 帧移”的准平稳短时分析尺度，但把滤波基函数交由数据端到端学得。

<a id="e02-06"></a>

#### E02-06：Whisper 编码器与 SenseVoice LFR 前端的帧率及波形视野对比

**题目**：设两者均以 $16\ \mathrm{kHz}$ 语音经 $N_{\mathrm{win}} = 400$（$25\ \mathrm{ms}$）、$H = 160$（$10\ \mathrm{ms}$）提取的 $100\ \mathrm{Hz}$ 80 维 Fbank/Mel 谱为输入。Whisper 前端接两层居中一维卷积 `[(3, 1, 1), (3, 2, 1)]`；SenseVoice 采用低帧率帧堆叠 LFR（窗宽 $m = 7$、步幅 $n = 6$）。利用式(2-12)、(2-13)与式(2-17)，分别计算两者的输出帧率、帧移、原始波形感受野时长，以及 SenseVoice LFR 堆叠后的通道维度。

**参考答案**：先在 $100\ \mathrm{Hz}$ 谱帧域求步幅与视野，再用式(2-17) $R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1) H$ 折算回波形采样点：

- **Whisper 编码器前端**：累积步幅 $1 \times 2 = 2$，输出帧率 $100 / 2 = 50.0\ \mathrm{Hz}$（帧移 $20.0\ \mathrm{ms}$）；谱域感受野 $R_{\mathrm{mel}} = 1 + 2\cdot 1 + 2\cdot 1 = 5$ 帧，折合波形 $400 + 4 \times 160 = 1{,}040$ 采样点，即 $65.0\ \mathrm{ms}$。
- **SenseVoice LFR 前端**：步幅 $6$ 将输出帧率直接压至 $100 / 6 \approx 16.6667\ \mathrm{Hz}$（帧移 $60.0\ \mathrm{ms}$）；谱域视野 $R_{\mathrm{mel}} = 7$ 帧，折合波形 $400 + 6 \times 160 = 1{,}360$ 采样点，即 $85.0\ \mathrm{ms}$；连续拼接 $7$ 帧 80 维 Fbank 形成 $7 \times 80 = 560$ 维输入向量。

**物理启示**：LFR 仅用零参数拼接就把序列长度砍至 Whisper 的三分之一，使非自回归声学主干获得极高的离线推理吞吐。

<a id="e02-07"></a>

#### E02-07：Qwen3-Omni AuT 二维下采样 vs. Voxtral Realtime 严格因果前端

**题目**：两者均以 $100\ \mathrm{Hz}$ 梅尔谱（$N_{\mathrm{win}} = 400, H = 160, f_s = 16\ \mathrm{kHz}$）为入口并输出 $12.5\ \mathrm{Hz}$ 帧流。Qwen3-Omni AuT 采用三层居中二维卷积，核宽 $(3, 3)$、步幅 $(2, 2)$、空洞 $(1, 1)$；Voxtral Realtime 采用两层严格因果卷积 `[(3, 1, 1), (3, 2, 1)]` 接严格因果 $4\times$ 池化 `(4, 4, 1)`。按式(2-15)～(2-18)求 AuT 的时间与频率二维谱域感受野及波形视野，并计算 Voxtral Realtime 的波形视野与卷积右前瞻延迟。

**参考答案**：分别对二维可分卷积链与严格因果一维链展开核算：

- **Qwen3-Omni AuT（3 层 Conv2D）**：时间轴累积步幅 $2^3 = 8$，输出帧率 $100 / 8 = 12.5\ \mathrm{Hz}$。由式(2-16)，时间轴与频率轴的梅尔感受野均为 $1 + 2\cdot(1 + 2 + 4) = 15$ 帧/频带；代入式(2-17)折合原始波形 $400 + 14 \times 160 = 2{,}640$ 采样点，即 $165.0\ \mathrm{ms}$。
- **Voxtral Realtime（因果 50 Hz + $p = 4$）**：累积步幅 $1 \times 2 \times 4 = 8$，同样输出 $12.5\ \mathrm{Hz}$。谱域感受野为 $1 + 2\cdot 1 + 2\cdot 1 + 3\cdot 2 = 11$ 帧，折合波形 $400 + 10 \times 160 = 2{,}000$ 采样点，即 $125.0\ \mathrm{ms}$；因全程左填充因果卷积，卷积右前瞻延迟严格为 $0.0\ \mathrm{ms}$。

**物理启示**：相同 $12.5\ \mathrm{Hz}$ 输出帧率下，居中二维卷积借助双侧上下文获得更广局部时频视野，而严格因果流式前端则以零未来前瞻换取即时首包响应。

<a id="e02-08"></a>

#### E02-08：因果与居中填充的输入区间差异及朴素时间下采样失真

**题目**：考虑三层相同结构的一维卷积链 `[(3, 2, 1)] × 3`（$S_3 = 8, R_3 = 15$）。（1）依据式(2-14)与式(2-15)，分别求严格因果填充与居中填充在输出步 $t = 2$ 时依赖的精确输入下标区间 $[n_{\min}(2), n_{\max}(2)]$ 及右前瞻帧数；（2）在 `E02-02` 的 $80$ 帧 $100\ \mathrm{Hz}$ 幅度谱上，用朴素分段均值分别下采样至 $50\ \mathrm{Hz}$（$2\times$）与 $12.5\ \mathrm{Hz}$（$8\times$）后再重复还原，求相对弗罗贝尼乌斯幅度误差。

**参考答案**：先做填充偏移递推，再评估无学习平均池化的信息折损：

- **（1）因果 vs. 居中输入区间**：严格因果每层左填 $k - 1 = 2$，有效左填充 $P_3 = 2(1 + 2 + 4) = 14$，右前瞻 $L_{\mathrm{la}} = \max(0, 15 - 1 - 14) = 0$ 帧；在 $t = 2$ 处输入覆盖 $[16 - 14, 16] = [2, 16]$，完全不越界。居中模式每层左填 $1$，$P_3 = 1(1 + 2 + 4) = 7$，右前瞻高达 $15 - 1 - 7 = 7$ 帧；在 $t = 2$ 处区间变为 $[9, 23]$，偷看未来 $7$ 帧。
- **（2）朴素平均下采样失真**：将 $100\ \mathrm{Hz}$ 幅度谱直接每 $2$ 帧平均降为 $50\ \mathrm{Hz}$，相对幅度误差为 $0.1196$（$11.96\%$）；若直接每 $8$ 帧平均降至 $12.5\ \mathrm{Hz}$，相对幅度误差跃升至 $0.3570$（$35.70\%$）。

**失效边界**：高倍率时间压缩不能依赖简单帧均值；必须通过可学习的多层卷积或通道拼接，将压缩掉的时间自由度转存至更高的特征通道维。

<a id="e02-09"></a>

#### E02-09：确定性 $k$-means++ 惯量单调下降与四元音聚类纯度

**题目**：将 `E02-03` 得到的 $80 \times 40$ 对数梅尔谱矩阵（$4$ 个合成元音各占连续 $20$ 帧）作为输入，以固定随机种子 `2026` 和 $K = 4$ 运行 $k$-means++ 初始化与 Lloyd 迭代（式 (2-19)）。核验迭代收敛步数、初始与终止类内平方和惯量是否严格单调不增，并按式(2-20)计算相对真值元音标签的聚类纯度。

**参考答案**：结合 Lloyd 交替极小化理论与脚本实测：

- **单调下降与快速收敛**：Lloyd 算法每步依次在固定中心下极小化指派、在固定指派下取欧氏均值更新中心，数学上保证目标惯量单调不增。实测仅经 $3$ 步即完全收敛，惯量从初始 $19{,}467.87$ 严格单调降至 $7{,}392.66$。
- **元音聚类纯度**：按式(2-20)统计每个簇内占优元音帧数之和除以总帧数 $80$，纯度为 $0.70$（即 $70\%$ 帧落入一致主元音簇）。

**物理启示**：纯声学梅尔特征上的无监督 $k$-means 已能捕获粗粒度共振峰元音团块，为 HuBERT 第 1 轮伪标签提供冷启动，但也因受基频与过渡帧干扰存在明显纯度上限。

<a id="e02-10"></a>

#### E02-10：wav2vec 2.0 掩码对比 InfoNCE 与正交退化极限

**题目**：依据式(2-21)的 wav2vec 2.0 掩码对比损失，设负样本数 $N_{\mathrm{neg}} = 3$、温度 $\kappa = 0.1$。分别手算并验证两种基准几何构型下的损失值（$\mathrm{nats}$）：（1）上下文向量与正样本完全对齐（余弦相似度 $1.0$），与全部 $3$ 个负样本正交（相似度 $0.0$）；（2）上下文向量同时与正样本及全部 $3$ 个负样本正交，验证其是否严格等于式(2-22)的理论随机极限 $\ln(1 + N_{\mathrm{neg}})$。

**参考答案**：将余弦相似度除以温度 $\kappa = 0.1$ 代入交叉熵公式：

- **（1）完全对齐构型**：正样本 logit 为 $1.0 / 0.1 = 10$，三个负样本 logit 均为 $0$，损失为 $-\ln\!\frac{e^{10}}{e^{10} + 3} = \ln(1 + 3e^{-10}) \approx 0.000136\ \mathrm{nats}$，接近零损失。
- **（2）正交随机猜测极限**：所有 $4$ 个候选项 logit 均为 $0$，归一化后呈均匀分布 $1/4$，故损失严格等于 $-\ln(1/4) = \ln 4 \approx 1.386294\ \mathrm{nats}$，与精确理论值偏差严格为 $0.0$。

**物理启示**：$\ln(1 + N_{\mathrm{neg}})$ 是监控对比预训练是否发生表征坍缩的“黄金红线”；若训练若干步后损失长期停滞在该值附近，说明编码器未能区分真假量化单元。

<a id="e02-11"></a>

#### E02-11：HuBERT 掩码交叉熵与浅、中、顶三层表征纯度演化

**题目**：构造 $T = 64$ 帧、含 $4$ 种音素与 $4$ 位说话人正交组合的合成表征，设定浅层以说话人原型为主（权重 $0.85$）、中层以音素原型为主（权重 $0.85$）、顶层叠加噪声与部分声学回流（权重 $0.65$）。按式(2-23)对中层偶数掩码帧计算温度 $T_{\mathrm{hub}} = 0.1$ 的 HuBERT 掩码交叉熵，并对三层分别做 $K = 4$ 聚类，对比音素纯度与说话人纯度的层级演化趋势。

**参考答案**：逐层解析聚类纯度与掩码预测损失：

- **掩码离散交叉熵**：中层表征高度对齐音素原型，在 $32$ 个掩码偶数帧上求得平均交叉熵仅 $0.0111\ \mathrm{nats}$。
- **双维层级演化**：浅→中→顶三层的**音素纯度**依次为 $0.25 \to 1.0 \to 0.7969$，呈现典型的“先升后降、中高层封顶”倒 U 形；与此同时，**说话人纯度**从浅层的 $1.0$ 在中层骤降至 $0.25$（随机均匀下界 $1/4$）。

**物理启示**：该玩具实验精准复现了真实 HuBERT 与 WavLM 的层间分工——浅层保说话人音色与声学细节，中高层抽离语音内容，顶层因重构目标略微回落；因此语义蒸馏与 ASR 适配常从 60%～80% 中高层或按式(2-24)加权融合提取特征。

<a id="e02-12"></a>

#### E02-12：帧堆叠 MLP 与严格因果步幅 Conv1D 的未来泄漏测试

**题目**：输入音频隐藏状态张量形状为 $(B = 2, T' = 100, d_a = 16)$，目标投影维度 $d_{\mathrm{llm}} = 24$、下采样倍率 $r = 4$。（1）按式(2-27)的帧堆叠 MLP（隐层 $32$ 维）与式(2-28)的严格因果一维卷积（核宽 $k = 5$、步幅 $r = 4$），求两者的输出形状；（2）在原始输入张量的未来位置 $t \ge 41$ 全部注入 $+10.0$ 的强扰动，检验因果卷积前 $11$ 个输出步（下标 $0 \sim 10$）的最大绝对变化量。

**参考答案**：分别核算维度映射与严格因果隔离边界：

- **（1）输出形状验证**：$100 / 4 = 25$，帧堆叠 MLP 将每 $4$ 帧拼为 $64$ 维后经两层映射得 $(2, 25, 24)$；因果步幅卷积左填充 $p_L = k - 1 = 4$、右填充 $p_R = 0$，由式(2-28)得输出帧数 $\lfloor (100 + 4 - 5)/4 \rfloor + 1 = 25$，形状同为 $(2, 25, 24)$。
- **（2）零未来泄漏校验**：因果卷积第 $t = 10$ 步采样原始序列的最大下标为 $10 \times 4 = 40$，完全不触及 $t \ge 41$ 的扰动区域，故前 $11$ 步输出差异严格为 $0.0$。

**物理启示**：在上线流式语音适配器前，施加“未来阶跃扰动检验”是捕捉居中填充越界或批量归一化未来统计量泄漏的最直接单元测试。

<a id="e02-13"></a>

#### E02-13：SALMONN 风格窗口 Q-Former 压缩比与注意力归一化

**题目**：给定长度 $T' = 102$ 帧、通道 $d_a = 16$ 的单条音频特征，按式(2-29)构造 SALMONN 风格窗口级 Q-Former：窗宽 $W = 17$ 帧，每窗共享 $N_q = 1$ 个可学习查询向量（查询维 $d_q = 12$），输出投影至 $d_{\mathrm{llm}} = 24$。求输出张量形状、时间压缩倍率以及第 $0$ 窗口交叉注意力权重之和。

**参考答案**：逐步代入式(2-29)的窗口切分与注意力运算：

- **窗口切分与压缩比**：$102$ 帧划分为 $M_w = \lceil 102 / 17 \rceil = 6$ 个不重叠窗口，每窗输出 $N_q = 1$ 个查询向量，最终输出形状为 $(1, 6, 24)$，实现 $102 / 6 = 17.0\times$ 的高倍率压缩（对应 $50\ \mathrm{Hz}$ 前端压至约 $2.94\ \mathrm{Hz}$）。
- **注意力权重守恒**：第 $0$ 窗口内 Softmax 在全部 $17$ 个有效音频帧上归一化，其权重总和严格等于 $1.0$。

**物理启示**：窗口 Q-Former 将长音频切成等长局部摘要块，兼顾极低 token 预算与变长泛化能力，但固定的粗时间窗会损失亚秒级精细时间对齐。

<a id="e02-14"></a>

#### E02-14：CIF 自适应静音跳过与权重精确守恒验证

**题目**：考虑长度 $T' = 10$ 帧的音频序列，其中第 $0 \sim 2$ 与第 $6 \sim 7$ 帧为静音，其余为两个有效词段，逐帧预测权重向量为 $\boldsymbol{\alpha} = [0.05, 0.05, 0.05, 0.40, 0.50, 0.30, 0.05, 0.05, 0.60, 0.70]$，发射阈值 $\beta_{\mathrm{cif}} = 1.0$。按式(2-30)与式(2-31)手算逐帧累积过程，给出总权重、发射 token 数、触发帧下标、尾部剩余权重以及权重守恒误差。

**参考答案**：逐帧追踪累积器 $a$ 的演化轨迹：

- **前段静音与首个 token 发射**：$t = 0, 1, 2$ 仅累积至 $0.15$，顺利跳过静音；$t = 3$ 增至 $0.55$；$t = 4$ 加上 $0.50$ 达 $1.05 \ge 1.0$，在**第 $4$ 帧触发首次发射**（拆分出 $0.45$ 凑满 $1.0$，结转 $0.05$）。
- **中段静音与次个 token 发射**：$t = 5 \sim 7$ 依次累积至 $0.35, 0.40, 0.45$；$t = 8$ 加上 $0.60$ 达 $1.05 \ge 1.0$，在**第 $8$ 帧触发第二次发射**（结转 $0.05$）；末帧 $t = 9$ 加上 $0.70$ 得尾部残余权重 $a_{\mathrm{rem}} = 0.75$。
- **精确守恒核验**：总权重 $\sum \alpha_t = 2.75$，共发射 $\tilde{L} = 2$ 个 token，满足 $2 \times 1.0 + 0.75 = 2.75$，守恒误差严格为 $0.0$。

**物理启示**：CIF 通过内容感知软积分自动略过长静音、按词素密度分配 token，但训练期必须对齐文本长度监管以防发射漂移。

<a id="e02-15"></a>

#### E02-15：门控交叉注意力 XATTN-Dense 的零初始化恒等性检验

**题目**：参照 Audio Flamingo 的门控交叉注意力机制（式 (2-32)），给定文本隐藏状态 $(B = 1, L_{\mathrm{txt}} = 8, d_{\mathrm{llm}} = 16)$ 与音频上下文 $(B = 1, T_a = 25, d_{\mathrm{llm}} = 16)$。分别在标量门控 $\gamma = 0.0$ 与 $\gamma = 0.8$ 下执行前向计算，求输出相对原文本隐藏状态的最大绝对变化量及交叉注意力矩阵形状。

**参考答案**：代入式(2-32) $\mathbf{Y}_{\mathrm{txt}} = \mathbf{X}_{\mathrm{txt}} + \tanh(\gamma)\,\mathrm{CrossAttn}(\mathbf{X}_{\mathrm{txt}}, \mathbf{Z}_a)$：

- **零初始化恒等保护（$\gamma = 0.0$）**：$\tanh(0) = 0$ 使整条音频交叉注意力支路在训练第 $0$ 步完全关闭，输出与原始文本状态最大绝对偏差严格为 $0.0$，保证冻结大语言模型不会在冷启动阶段遭受随机梯度破坏。
- **开启音频注入（$\gamma = 0.8$）**：门控系数升至 $\tanh(0.8) \approx 0.6640$，音频信息平滑融入文本表示，最大隐状态变化达 $0.43639$；跨模态注意力矩阵维度为 $8 \times 25$（每个文本 token 查询全部 $25$ 个音频帧）。

**物理启示**：零门控残差设计使新增音频通路能够从恒等映射温和起步，是冻结文本大模型挂接交叉注意力适配器时不损失语言智力的关键工程保障。

<a id="e02-16"></a>

#### E02-16：全章综合——10 分钟音频下五类适配器的算力与 KV 缓存总账

**题目**：给定一段 $10$ 分钟（$600\ \mathrm{s}$）语音经 $50\ \mathrm{Hz}$ 编码器输出原始帧流，搭配 $L_{\mathrm{txt}} = 128$ 个文本 token 进入 GQA 主干。该主干含 $L = 32$ 层、$H_{\mathrm{kv}} = 8$ 个键值头、$d_h = 128$，FP16 占 $128\ \mathrm{KiB/token}$。

依据式(2-33)与式(2-34)，核对无压缩 $50\ \mathrm{Hz}$、$4\times$ 帧堆叠 MLP（$12.5\ \mathrm{Hz}$）、SALMONN 窗口 Q-Former（$W = 17, N_q = 1$）及门控交叉注意力（$12.5\ \mathrm{Hz}$ 音频 KV）的音频 token 数、注意力缩减比与主干自注意力 KV 显存。

**参考答案**：逐项计算 token 规模、配对数与二进制显存（$\mathrm{MiB}$）：

- **无压缩 $50\ \mathrm{Hz}$ 基线**：音频占 $600 \times 50 = 30{,}000$ token，拼接文本后总长 $30{,}128$，自注意力配对数为 $30{,}128^2 = 907{,}696{,}384$。
- **$4\times$ 帧堆叠 MLP（$12.5\ \mathrm{Hz}$）**：音频压至 $7{,}500$ token，总长 $7{,}628$，自注意力配对数为 $7{,}628^2 = 58{,}186{,}384$，相对基线缩减 $15.6\times$（逼近理论极限 $r^2 = 16\times$）；主干自注意力 KV 缓存为 $7{,}628 \times 128 / 1{,}024 = 953.5\ \mathrm{MiB}$。
- **窗口 Q-Former 与门控交叉注意力**：窗口 Q-Former（$W = 17, N_q = 1$）仅保留 $\lceil 30{,}000 / 17 \rceil = 1{,}765$ 个音频 token；而门控交叉注意力按式(2-33)仅需 $128^2 + 128 \times 7{,}500 = 976{,}384$ 次配对，相对原始 $50\ \mathrm{Hz}$ 缩减高达 $929.7\times$，且主干自注意力 KV 缓存仅与文本长度相关，恒定为 $128 \times 128 / 1{,}024 = 16.0\ \mathrm{MiB}$。

**物理启示**：对于超长音频理解，前缀拼接类适配器受限于二次自注意力增长，而窗口重采样与门控交叉注意力能够把长音频与文本解码显存彻底解耦。

---

## 原始资料与延伸阅读

1. **短时分析、梅尔标度与相位重建**：Griffin, D. W., & Lim, J. S. (1984), *Signal Estimation from Modified Short-Time Fourier Transform*, IEEE TASSP; Slaney, M. (1998), *Auditory Toolbox*, Interval Research Technical Report #1998-010; Young, S. et al., *The HTK Book* (HTK Mel 标度与 $\Delta/\Delta^2$ 回归差分标准定义)。
2. **语音自监督编码器与层级探测**：Jang, E., Gu, S., & Poole, B. (2016), *Categorical Reparameterization with Gumbel-Softmax* ([arXiv:1611.01144](https://arxiv.org/abs/1611.01144)); Gulati, A. et al. (2020), *Conformer* ([arXiv:2005.08100](https://arxiv.org/abs/2005.08100)); Baevski, A. et al. (2020), *wav2vec 2.0* ([arXiv:2006.11477](https://arxiv.org/abs/2006.11477)); Yang, S.-W. et al. (2021), *SUPERB* ([arXiv:2105.01051](https://arxiv.org/abs/2105.01051)); Hsu, W.-N. et al. (2021), *HuBERT* ([arXiv:2106.07447](https://arxiv.org/abs/2106.07447)); Pasad, A., Chou, J.-C., & Livescu, K. (2021) / Pasad, A., Shi, B., & Livescu, K. (2022), *Layer-wise Analysis of Self-Supervised Speech Models* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); Chen, S. et al. (2022), *WavLM* ([arXiv:2110.13900](https://arxiv.org/abs/2110.13900)); Baevski, A. et al. (2022), *data2vec & data2vec 2.0* ([arXiv:2202.03555](https://arxiv.org/abs/2202.03555), [arXiv:2212.07525](https://arxiv.org/abs/2212.07525)); Chiu, C.-C. et al. (2022), *BEST-RQ* ([arXiv:2202.01855](https://arxiv.org/abs/2202.01855)); Chung, Y.-A. et al. (2021) / Seamless Comm. (2023), *w2v-BERT 1.0 & 2.0* ([arXiv:2108.06209](https://arxiv.org/abs/2108.06209), [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)); Cho, C. J. et al. (2024), *SPARC* ([arXiv:2406.12998](https://arxiv.org/abs/2406.12998)) & *Sylber* ([arXiv:2410.07168](https://arxiv.org/abs/2410.07168))。
3. **大规模多语种 SSL、弱监督与全能编码器**：Babu, A. et al. (2021), *XLS-R* ([arXiv:2111.09296](https://arxiv.org/abs/2111.09296)); Radford, A. et al. (2022), *Whisper* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); Zhang, Y. et al. (2023), *Google USM* ([arXiv:2303.01037](https://arxiv.org/abs/2303.01037)); Pratap, V. et al. (2023), *MMS* ([arXiv:2305.13516](https://arxiv.org/abs/2305.13516)); Rekesh, D. et al. (2023), *FastConformer* ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); Gong, Y. et al. (2023), *Whisper-AT* ([arXiv:2307.03183](https://arxiv.org/abs/2307.03183)); Boito, M. Z. et al. (2024), *mHuBERT-147* ([arXiv:2406.06371](https://arxiv.org/abs/2406.06371)); Chen, W. et al. (2024), *XEUS* ([arXiv:2407.00837](https://arxiv.org/abs/2407.00837)); An, K. et al. (2024), *FunAudioLLM / SenseVoice* ([arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); Tschannen, M. et al. (2025), *SigLIP 2* ([arXiv:2502.14786](https://arxiv.org/abs/2502.14786)); Xu, J. et al. (2025), *Qwen3-Omni Technical Report (AuT)* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Omnilingual ASR Team (2025), *Omnilingual ASR* ([arXiv:2511.09690](https://arxiv.org/abs/2511.09690)); Liu, A. H. et al. / Mistral AI (2025/2026), *Voxtral & Voxtral Realtime* ([arXiv:2507.13264](https://arxiv.org/abs/2507.13264), [arXiv:2602.11298](https://arxiv.org/abs/2602.11298))。
4. **通用音频、JEPA 与音乐自监督编码器**：Kong, Q. et al. (2019), *PANNs* ([arXiv:1912.10211](https://arxiv.org/abs/1912.10211)); Gong, Y. et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Elizalde, B. et al. (2022) / Wu, Y. et al. (2022), *CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2211.06687](https://arxiv.org/abs/2211.06687)); Huang, P.-Y. et al. (2022), *Audio-MAE* ([arXiv:2207.06405](https://arxiv.org/abs/2207.06405)); Chen, S. et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Li, Y. et al. (2023), *MERT* ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); Won, M. et al. (2023), *MusicFM* ([arXiv:2311.03318](https://arxiv.org/abs/2311.03318)); Chen, W. et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Dinkel, H. et al. (2024), *Dasheng* ([arXiv:2406.06992](https://arxiv.org/abs/2406.06992)); Wu, S. et al. (2024/2025), *CLaMP 2 & CLaMP 3* ([arXiv:2410.13267](https://arxiv.org/abs/2410.13267), [arXiv:2502.10362](https://arxiv.org/abs/2502.10362)); Zhu, H. et al. (2025), *MuQ & MuQ-MuLan* ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108)); Tuncay, L. et al. (2025), *Audio-JEPA* ([arXiv:2507.02915](https://arxiv.org/abs/2507.02915)); Yuksel, G. et al. (2025), *WavJEPA* ([arXiv:2509.23238](https://arxiv.org/abs/2509.23238))。
5. **五类跨模态投影适配器**：Dong, L., & Xu, B. (2019), *CIF: Continuous Integrate-and-Fire* ([arXiv:1905.11235](https://arxiv.org/abs/1905.11235)); Alayrac, J.-B. et al. (2022), *Flamingo* ([arXiv:2204.14198](https://arxiv.org/abs/2204.14198)); Li, J. et al. (2023), *BLIP-2* ([arXiv:2301.12597](https://arxiv.org/abs/2301.12597)); Chen, F. et al. (2023), *X-LLM (C-Former / CIF)* ([arXiv:2305.04160](https://arxiv.org/abs/2305.04160)); Gong, Y. et al. (2023), *LTU* ([arXiv:2305.10790](https://arxiv.org/abs/2305.10790)); Tang, C. et al. (2023), *SALMONN (Window Q-Former)* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chu, Y. et al. (2023/2024), *Qwen-Audio & Qwen2-Audio* ([arXiv:2311.07919](https://arxiv.org/abs/2311.07919), [arXiv:2407.10759](https://arxiv.org/abs/2407.10759)); Ma, Z. et al. (2024), *SLAM-ASR* ([arXiv:2402.08846](https://arxiv.org/abs/2402.08846)); Kong, Z. et al. (2024) / Ghosh, S. et al. (2025) / Goel, A. et al. (2025), *Audio Flamingo 1, 2 & 3* ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128))。
