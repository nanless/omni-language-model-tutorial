# 第 3 章 · 前端门控（上）：在线噪声跟踪、因果流式增强（SE）、SE-ASR 伪影与双路回声消除（AEC）

🌐 **简体中文** ｜ [English](../chapters_en/03_front-end-enhancement-aec.md)

> **阅读耗时预估**：零基础精读约 **55～70 分钟**；熟悉音频前端或语音识别系统的工程师按下方差分通道速读约 **25 分钟**。
>
> **LLM 工程师快速差分通道**：从纯文本大模型转入实时语音系统时，最常见的工程误判是“把麦克风波形直接送进声学编码器”或“在编码器前盲目串联一款高分降噪模型”。本章聚焦信号进入编码器之前的前半程声学净化门控：① **在线非稳态噪声跟踪与经典统计谱增益**（§3.1：Martin 最小统计、MCRA 逐步递推、Ephraim-Malah DD 先验信噪比将过减谱减 `150.36` 峰度压至 `55.16` 及 1 帧尾拖）；② **SE-ASR 伪影悖论与 AEC 后双路分叉契约**（§3.2：用 OPD 与 OA 证明为何 PESQ/SI-SDR 涨 `3 dB` 后词错率反升，并划定 A/B 双路职责）；③ **因果流式神经语音增强全谱系**（§3.3：RNNoise、PercepNet、DeepFilterNet 1/2/3、GTCRN、MP-SENet、ZipEnhancer、FlowSE 与 GAP-URGENet 的维度流、训练损失与延迟账）；④ **双路声学回声消除全链路**（§3.4：50% OLS 的 PBFDAF 推导与 2 分区手算、WebRTC AEC3 五级流水线与 Main/Shadow 自愈、蓝牙 HFP 陷阱与 Align-CRUSE / DeepVQE）。紧随 B 路之后的端侧唤醒词检测（KWS）、工业声学语音活动检测（VAD）与语义端点检测（EOU），已独立划归[第 4 章](04_front-end-kws-vad-eou.md)展开（详见第 4 章）。
>
> **前置与动手入口**：[第 2 章](02_audio-io-physics-classical-features.md)已完成音频采集封装、采播时钟漂移（SRO）补偿与短时傅里叶变换（STFT）精确定义。本章直接从洁净对齐的复数时频帧出发，配套零 GPU 确定性教学核 [`codes/kernels/g06_spectral_wiener_se.py`](../codes/kernels/g06_spectral_wiener_se.py)（经典谱减、DD-Wiener 与音乐噪声峰度探针）与 [`codes/kernels/g26_pbfdaf_aec_dtd.py`](../codes/kernels/g26_pbfdaf_aec_dtd.py)（PBFDAF、GCC-PHAT 时延估计、WebRTC AEC3 Main/Shadow 双滤波接管与 Wiener NLP + CNG），以及过降噪可听崩塌微玩具 `.venv/bin/python scripts/omni_lab.py toy 11`（[`codes/toys/toy11_spatial_comb_se.py`](../codes/toys/toy11_spatial_comb_se.py)）。多说话人盲源分离主干（如 `TF-GridNet`）唯一归口[第 15 章](15_cocktail-party-bss-pse-avtse-avsr.md)（详见第 15 章），空间麦克风阵列波束成形（如 `MVDR`）归口[第 61 章](61_elective-spatial-arrays-gense-hrtf-foa.md)（详见第 61 章）。

在消声录音棚里录下的语音只是实验室理想切片。真实客厅、开放式办公室与行驶车厢里的麦克风波形，时刻叠合着四股破坏性力量：空调与风扇构成的准稳态底噪、餐具磕碰与键盘敲击构成的突发非稳态干扰、墙壁反射引发的房间混响，以及设备自身扬声器播报语音后反灌回麦克风的强能量声学回声。倘若前端完全不做回声消除，实时助手会把自己的播报声当成用户新指令，陷入自说自话的死循环；反过来，倘若前端不加区分地挂上一套激进单路降噪器，强行抹除一切非人声频段并留下神经网络特有的非线性伪影，不仅会让后端自动语音识别（ASR）词错率不降反升，还会令全模态模型对警笛、敲门声、哭笑与叹息彻底失聪。本章沿着信号流经真实硬件设备的物理顺序，把“如何在剥离回声与噪声的同时，死守近端人声相位细节与全模态声景保真度”这一核心工程命题逐层拆解。

### 本章核心符号速查

| 符号 | 含义与工程角色 | 典型取值 / 单位 |
|---|---|---|
| $Y[k,\ell], S[k,\ell], D[k,\ell]$ | 带噪观测、纯净目标语音与加性噪声的复数 STFT 谱 | 频点 $k \in \{0,\dots,N_{\mathrm{fft}}/2\}$，帧号 $\ell$ |
| $\lambda_s[k,\ell], \lambda_d[k,\ell]$ | 目标语音功率谱密度与背景噪声功率谱密度估计 | 非负实数（线性功率） |
| $S_{\mathrm{sm}}[k,\ell], S_{\min}[k,\ell], p[k,\ell]$ | MCRA 时频平滑功率、滑动窗局部最小功率与语音存在概率 | $p[k,\ell] \in [0, 1]$ |
| $\gamma[k,\ell], \xi[k,\ell], G[k,\ell]$ | 后验信噪比、先验信噪比与实数/复数时频增益 | $G \in [0, 1]$，无量纲 |
| $\alpha_{\mathrm{os}}, \beta_{\mathrm{fl}}, \alpha_{\mathrm{dd}}$ | 谱减过减系数、谱下限系数与判决引导平滑系数 | $\alpha_{\mathrm{os}} \ge 1$，$\alpha_{\mathrm{dd}} \in [0.92, 0.98]$ |
| $s_{\mathrm{target}}, e_{\mathrm{noise}}, e_{\mathrm{artif}}, \omega_{\mathrm{oa}}$ | OPD 正交分解三项（目标、残噪、伪影）与 OA 观测回混权重 | $\omega_{\mathrm{oa}} \in [0, 1]$ |
| $w^{\mathrm{DF}}_i[\ell, k], N_{\mathrm{df}}, l_{\mathrm{df}}$ | DeepFilterNet 低频复数深度滤波系数、阶数与局部前瞻帧数 | $N_{\mathrm{df}}=5$，$l_{\mathrm{df}} \in \{0, 1, 2\}$ |
| $x[n], d[n], \hat{y}[n], e[n]$ | 远端播放参考信号、麦克风混合信号、估计回声与残余误差 | 时域采样索引 $n$，帧块长 $B$ |
| $\mathbf{H}_p[k], P, \mathrm{ERLE}$ | PBFDAF 第 $p$ 分区频域权重、分区数与回声返回损耗增强 | $\mathrm{ERLE}$ 单位 $\mathrm{dB}$ |

![图 3-SVG-1 语音系统前端门控全景与 AEC 后双路分叉系统契约](../figures/svg/svg_v3_v1_02_front_gate_aec_bifurcation.svg)

*图 3-SVG-1 给出前端门控的总接口路线图：经过第 2 章采集与 SRO 时钟对齐后的音频流，首先进入以远端播放信号为参考的线性与神经声学回声消除（AEC），剥离设备自身播放回声；紧随 AEC 出口完成 A/B 双路分叉——A 路直通或轻度混湿保留全模态声景与清辅音细节，B 路经深度流式语音增强净化后供给第 4 章的端侧唤醒（KWS）与语音活动检测（VAD）（详见第 4 章）。*

---

<a name="sec-3-1"></a>

## 3.1 经典在线噪声跟踪与统计谱增益：从 MCRA 到 DD-Wiener 与 MMSE-STSA

现代神经语音增强模型虽然参数灵活，但其核心物理难题——如何在单帧随机涨落的背景噪声中分离出稳定统计量、如何避免压噪时造出刺耳伪影——全部由经典统计信号处理奠定了数学底座。更现实的是，在蓝牙耳机、助听芯片与微控制器等毫瓦级算力平台上，在线噪声跟踪与统计谱增益至今仍是不可替代的第一级前端引擎。

<a name="sec-3-1-1"></a>

### 3.1.1 短时频域观测模型、带噪相位上限与音乐噪声成因

设单通道麦克风在无显著混响近似下拾取的离散信号为 $y[n] = s[n] + d[n]$，其中目标人声 $s[n]$ 与环境噪声 $d[n]$ 彼此零均值且统计独立。沿用第 2 章周期 Hann 窗 STFT 线性变换，时域叠加精确映射为各时频单元 $[k,\ell]$ 上的复数向量相加：

$$
Y[k,\ell] = S[k,\ell] + D[k,\ell] = \lvert Y[k,\ell] \rvert e^{\mathrm{j}\phi_Y[k,\ell]}
\tag{3-1}
$$

> **符号速译**：$k \in \{0,\dots,N_{\mathrm{fft}}/2\}$ 为单边 FFT 频点索引，$\ell$ 为时间帧索引；$Y[k,\ell], S[k,\ell], D[k,\ell] \in \mathbb{C}$ 分别为带噪观测、纯净语音与背景噪声的复数频谱；$\lvert Y[k,\ell] \rvert$ 与 $\phi_Y[k,\ell]$ 为观测幅度与相位。

经典实数增益降噪均依赖一条近似前提：仅估算出非负实数增益 $G[k,\ell] \in [0, 1]$ 去缩放幅度谱，逆变换时直接沿用带噪相位 $\phi_Y[k,\ell]$，令 $\hat{S}[k,\ell] = G[k,\ell]\,Y[k,\ell]$。在信噪比高于 `+6 dB` 时，噪声向量远短于语音向量，观测相位与真实纯净相位夹角较小，人耳几乎察觉不到畸变；一旦信噪比跌落至 `0 dB` 甚至负分贝区间，观测相位已被随机噪声严重拉偏，此时即便把真实幅度 $\lvert S[k,\ell] \rvert$ 完美恢复，带噪相位仍会令合成波形充满粗糙沙哑的颗粒感。这一物理天花板正是 §3.3 中 `DeepFilterNet` 与 `MP-SENet` 等现代模型必须显式建模复数滤波或相位谱的根本原因。

若在语音停顿期估得噪声平均功率 $\hat{\lambda}_d[k,\ell]$，最直白的降噪方法是 Berouti 广义功率谱减法，引入过减系数 $\alpha_{\mathrm{os}} \ge 1$ 压制噪声随机峰，并用谱下限 $\beta_{\mathrm{fl}} \in [0, 0.1]$ 托住底噪防止截断成死寂空洞：

$$
\lvert \hat{S}[k,\ell] \rvert^2 = \max\!\left(\lvert Y[k,\ell] \rvert^2 - \alpha_{\mathrm{os}}\,\hat{\lambda}_d[k,\ell],\; \beta_{\mathrm{fl}}\,\hat{\lambda}_d[k,\ell]\right), \qquad
G_{\mathrm{ss}}[k,\ell] = \sqrt{\frac{\lvert \hat{S}[k,\ell] \rvert^2}{\max(\lvert Y[k,\ell] \rvert^2,\; \varepsilon)}}
\tag{3-2}
$$

> **符号速译**：$\hat{\lambda}_d[k,\ell]$ 为第 $k$ 频点第 $\ell$ 帧的噪声功率谱估计；$\alpha_{\mathrm{os}} \ge 1$ 为过减系数；$\beta_{\mathrm{fl}} \in [0, 0.1]$ 为谱下限系数，用于留存温和底噪掩蔽孤立尖峰；$G_{\mathrm{ss}}[k,\ell]$ 为谱减幅度增益；$\varepsilon > 0$ 为防除零保护常数（`G06` 取 `1e-18`）。
>
> **15 秒指数尾部心算**：在纯噪帧中，复高斯噪声单频点瞬时功率 $Z = \lvert D[k,\ell] \rvert^2$ 服从均值为 $\lambda_d$ 的指数分布，其超过 $\alpha_{\mathrm{os}}\lambda_d$ 的尾概率精确等于 $P(Z > \alpha_{\mathrm{os}}\lambda_d) = e^{-\alpha_{\mathrm{os}}}$。当 $\alpha_{\mathrm{os}} = 1$ 时仍有 $e^{-1} \approx \mathbf{36.8\%}$ 的纯噪格子残存正峰；将过减猛拉至 $\alpha_{\mathrm{os}} = 3$ 且令 $\beta_{\mathrm{fl}} = 0$ 时，约 `95.0%` 的纯噪格被强行削平为零，却仍有 $e^{-3} \approx \mathbf{5.0\%}$ 的孤立随机格顶着超高尖峰随机跳频出现。这些时长 `10～30 ms` 的孤立短脉冲经 ISTFT 重叠相加回时域，便化作清脆刺耳的“水滴叮咚声”——即音频处理中臭名昭著的**音乐噪声（Musical Noise）**。

<a name="sec-3-1-2"></a>

### 3.1.2 在线非稳态噪声跟踪：Martin 最小统计与 MCRA 逐步递推

式 `(3-2)` 假设已经知道当前帧的背景噪声功率谱 $\hat{\lambda}_d[k,\ell]$。在实验室玩具里，人们常偷懒取音频开头前 8 帧的均值当作固定噪声底；但在真实流式通话中，用户一开口就会走入地铁、打开车窗或推开咖啡馆大门，噪声功率谱随时在变。若直接用语音活动检测（VAD，详见第 4 章）硬切静音帧来更新噪声底，一旦低信噪比下端点漏检，噪声估计器要么长期冻死不更新，要么误把持续元音吃进噪声模型里把人声一起消光。

解决这一难题的两块经典基石是 **Martin 最小统计（Minimum Statistics, MS）** 与 **Cohen 的最小控制递归平均（Minima Controlled Recursive Averaging, MCRA）**。两者的物理直觉一脉相承：**即使在连续不断的语音流中，任一独立频率通道在 `1.0～1.5 s` 的有限滑动窗内，也必然会因音节停顿或清辅音空隙而短暂跌回纯噪声基底**。Martin 最小统计沿时间窗 $D$ 追踪平滑观测功率的局部最小值 $S_{\min}[k,\ell] = \min_{\ell-D < m \le \ell} S_{\mathrm{sm}}[k,m]$；由于一组随机变量的样本最小值系统性低于其真实期望（正如连续掷 10 次骰子取最小值几乎总接近 1 而非 3.5），Martin 严格推导出随自由度与平滑系数变化的偏差补偿因子 $B_{\min}(D, Q_{\mathrm{eq}})$，以 $\hat{\lambda}_d[k,\ell] = B_{\min}\cdot S_{\min}[k,\ell]$ 还原无偏噪声功率。

然而，最小统计法对突发上升噪声的响应滞后约等于整个滑动窗长 $D$（约 `1 s`）。**MCRA** 将局部最小值追踪与软概率递归平滑结合起来，实现了既能在纯噪期快速跟进、又能在语音突发时自动冻结的在线更新闭环，共包含四个紧扣的递推步骤。

第一步，计算频率与时间双维度平滑后的局部观测功率谱 $S_{\mathrm{sm}}[k,\ell]$（时间平滑系数 $\alpha_s \in [0.7, 0.9]$，频率短窗 $b[-w..w]$ 如三点窗 `[0.25, 0.5, 0.25]` 抑制单频点起伏）：

$$
S_f[k,\ell] = \sum_{i=-w}^{w} b[i]\,\lvert Y[k-i,\ell] \rvert^2, \qquad
S_{\mathrm{sm}}[k,\ell] = \alpha_s\, S_{\mathrm{sm}}[k,\ell-1] + (1 - \alpha_s)\, S_f[k,\ell]
\tag{3-3}
$$

> **符号速译**：$b[i]$ 为归一化频域局部平滑窗权重（半宽 $w$，如 `[0.25, 0.5, 0.25]`）；$S_f[k,\ell]$ 为频域平滑后的局部观测功率；$\alpha_s \in [0.7, 0.9]$ 为时间一阶递归平滑系数；$S_{\mathrm{sm}}[k,\ell]$ 为时频双维平滑功率谱。

第二步，在长度约 `0.8～1.5 s` 的滑动历史窗内追踪最小值 $S_{\min}[k,\ell]$，计算当前平滑功率与局部基底的比值 $S_r[k,\ell] = S_{\mathrm{sm}}[k,\ell] / \max(S_{\min}[k,\ell], \varepsilon)$，并与阈值 $\delta$（典型取 `2.0～5.0`）比较得到瞬时语音存在指示 $I[k,\ell] \in \{0, 1\}$，再经递归平滑得到条件**语音存在概率** $p[k,\ell]$：

$$
I[k,\ell] = \mathbb{I}\!\left[\frac{S_{\mathrm{sm}}[k,\ell]}{\max(S_{\min}[k,\ell],\; \varepsilon)} > \delta\right], \qquad
p[k,\ell] = \alpha_p\, p[k,\ell-1] + (1 - \alpha_p)\, I[k,\ell]
\tag{3-4}
$$

> **符号速译**：$S_{\min}[k,\ell]$ 为滑动历史窗内观测平滑功率的局部最小值；$\delta$ 为语音存在比值判决门限；$I[k,\ell] \in \{0, 1\}$ 为瞬时二值语音存在指示；$\alpha_p \in (0, 1)$ 为概率时间平滑系数；$p[k,\ell] \in [0, 1]$ 为平滑后的条件语音存在概率。

第三步，用语音存在概率 $p[k,\ell]$ 动态调制噪声功率谱的时变平滑系数 $\tilde{\alpha}_d[k,\ell]$，并执行噪声功率谱的一阶递归更新：

$$
\tilde{\alpha}_d[k,\ell] = \alpha_d + (1 - \alpha_d)\, p[k,\ell], \qquad
\hat{\lambda}_d[k,\ell] = \tilde{\alpha}_d[k,\ell]\,\hat{\lambda}_d[k,\ell-1] + \left(1 - \tilde{\alpha}_d[k,\ell]\right)\,\lvert Y[k,\ell] \rvert^2
\tag{3-5}
$$

> **符号速译**：$\alpha_s \in (0, 1)$ 控制观测功率谱平滑惯性；$\alpha_p \in (0, 1)$ 控制语音存在概率平滑惯性（典型 `0.2`）；$\alpha_d \in (0, 1)$ 为纯噪声时的基础递归平滑系数（典型 `0.85～0.95`）；$\tilde{\alpha}_d[k,\ell] \in [\alpha_d, 1]$ 为受语音存在概率门控的等效平滑系数。检验两个退化极限：纯噪段 $p \to 0$ 时 $\tilde{\alpha}_d \to \alpha_d$，噪声估计以 $(1-\alpha_d)$ 速率迅速跟踪环境变化；强语音段 $p \to 1$ 时 $\tilde{\alpha}_d \to 1$，噪声更新权重 $(1-\tilde{\alpha}_d) \to 0$，自动锁死旧噪声底而不吞噬人声。

**MCRA 四帧单频点手算玩具例**：为省去频域窗干扰，令 $S_f = \lvert Y \rvert^2$，取超参 $\alpha_s = 0.70,\; \alpha_p = 0.20,\; \alpha_d = 0.85,\; \delta = 3.0$，初值 $S_{\mathrm{sm}}[0] = S_{\min}[0] = \hat{\lambda}_d[0] = 1.0,\; p[0] = 0.0$。观测四帧输入功率 $\lvert Y \rvert^2 = [1.0,\; 1.2,\; 12.0,\; 14.0]$（前 2 帧背景噪声轻度爬升，第 3 帧语音突然切入）：

| 帧号 $\ell$ | 观测功率 $\lvert Y \rvert^2$ | 平滑功率 $S_{\mathrm{sm}}$ | 比值 $S_r = S_{\mathrm{sm}} / S_{\min}$（指示 $I$） | 语音概率 $p$ | 门控系数 $\tilde{\alpha}_d$ | 更新后噪声底 $\hat{\lambda}_d$ |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `1.0` | `1.000` | `1.000`（$I=0$） | `0.000` | `0.8500` | `1.0000` |
| `2` | `1.2` | `1.060` | `1.060`（$I=0$） | `0.000` | `0.8500` | `1.0300` |
| `3` | `12.0` | `4.342` | `4.342 > 3.0`（$I=1$） | `0.800` | `0.9700` | `1.3591` |
| `4` | `14.0` | `7.239` | `7.239 > 3.0`（$I=1$） | `0.960` | `0.9940` | `1.4349` |

逐行数字清楚呈现出 MCRA 的精妙分工：第 2 帧噪声轻微抬升时，$p=0$ 使噪声底平稳跟进到 `1.0300`；第 3 帧人声功率暴涨至 `12.0` 时，$p$ 立即拉升至 `0.800`，把 $\tilde{\alpha}_d$ 推高至 `0.9700`；到第 4 帧 $\tilde{\alpha}_d = 0.9940$，仅有 `0.6%` 的语音能量能渗入噪声估计，成功守住噪声基底不被语音污染。工程实践中的 **IMCRA（改进型 MCRA）** 还会在第一遍粗略剔除强语音帧后再做第二遍最小值搜索，进一步压低强语流中的底噪高估。

```mermaid
flowchart LR
    In["带噪 STFT 功率 |Y(k,l)|^2"] --> Sm["时频双维平滑 S_sm(k,l)"]
    Sm --> MinW["滑动窗局部最小追踪 S_min(k,l)"]
    Sm --> Ratio["比值判决 S_r = S_sm / S_min > delta"]
    MinW --> Ratio
    Ratio --> Prob["语音存在概率递推 p(k,l)"]
    Prob --> Gate["门控平滑系数 alpha_d_tilde"]
    Gate --> PSD["在线噪声功率底 lambda_d(k,l)"]
    PSD --> DD["DD 先验信噪比 xi(k,l)"]
    In --> DD
    DD --> Gain["Wiener / MMSE-STSA 谱增益 G(k,l)"]
    Gain --> Out["输出复谱 S_hat = G * Y"]
```

<a name="sec-3-1-3"></a>

### 3.1.3 Ephraim-Malah DD 先验信噪比、Wiener 与 MMSE-STSA 增益

拿到稳定的在线噪声功率 $\hat{\lambda}_d[k,\ell]$ 后，如何在最小均方误差（MMSE）准则下求最优增益？若直接最小化复频谱均方误差 $\mathbb{E}[\lvert S[k,\ell] - G[k,\ell]Y[k,\ell] \rvert^2]$，由语音与噪声独立假设可推导得到经典频域**维纳增益**：

$$
G_{\mathrm{Wiener}}(\xi) = \frac{\lambda_s}{\lambda_s + \lambda_d} = \frac{\xi}{1 + \xi}, \qquad
\xi[k,\ell] \triangleq \frac{\lambda_s[k,\ell]}{\lambda_d[k,\ell]}
\tag{3-6}
$$

> **符号速译**：$\lambda_s[k,\ell]$ 与 $\lambda_d[k,\ell]$ 分别为目标语音与噪声的真实功率谱密度；$\xi[k,\ell] \ge 0$ 为先验信噪比；$G_{\mathrm{Wiener}}(\xi) \in [0, 1)$ 为复谱 MMSE 最优实数增益。
>
> **15 秒锚点口算**：当语音功率是噪声的 `3` 倍（$\xi = 3$，约 `+4.77 dB`）时，$G(3) = 3 / 4 = \mathbf{0.75}$；当语音与噪声等功率（$\xi = 1$，`0 dB`）时，$G(1) = 1 / 2 = \mathbf{0.50}$。纯静音极限 $\xi \to 0$ 时 $G \to 0$ 彻底衰减；高信噪比极限 $\xi \to \infty$ 时 $G \to 1$ 无损直通。

<details data-pdf-mode="open-compact">
<summary>推导证明：式 (3-6) 频域维纳增益的最小均方误差极值求解</summary>

固定单个时频单元并省略下标 $[k,\ell]$，展开均方误差 $J(G) = \mathbb{E}[\lvert S - G(S+D) \rvert^2]$。利用 $S$ 与 $D$ 零均值且统计独立，交叉期望 $\mathbb{E}[SD^*]=0$ 消失：

$$
J(G) = \mathbb{E}\!\left[\lvert (1-G)S - GD \rvert^2\right] = (1-G)^2\lambda_s + G^2\lambda_d
$$

对实数增益 $G$ 求一阶导数并令其为零，且验证二阶导数 $2(\lambda_s+\lambda_d)>0$ 为严格极小值：

$$
\frac{\mathrm{d}J}{\mathrm{d}G} = -2(1-G)\lambda_s + 2G\lambda_d = 0 \implies G^* = \frac{\lambda_s}{\lambda_s + \lambda_d} = \frac{\xi}{1 + \xi}
$$

</details>

进一步，由于人耳听觉对短时**幅度谱**误差比复谱误差更敏感，Ephraim 与 Malah 推导了直接最小化幅度均方误差 $\mathbb{E}[(\lvert S \rvert - \lvert \hat{S} \rvert)^2]$ 的 **MMSE-STSA（短时谱幅度最小均方误差）** 闭式增益，其中 $I_0(\cdot), I_1(\cdot)$ 分别为零阶与一阶修正贝塞尔函数：

$$
G_{\mathrm{STSA}}(\xi, \gamma) = \frac{\sqrt{\pi}}{2}\,\frac{\sqrt{\nu}}{\gamma}\,\exp\!\left(-\frac{\nu}{2}\right)\left[(1 + \nu) I_0\!\left(\frac{\nu}{2}\right) + \nu I_1\!\left(\frac{\nu}{2}\right)\right], \qquad
\nu[k,\ell] \triangleq \frac{\xi[k,\ell]}{1 + \xi[k,\ell]}\,\gamma[k,\ell]
\tag{3-7}
$$

> **符号速译**：$\gamma[k,\ell] \triangleq \lvert Y[k,\ell] \rvert^2 / \hat{\lambda}_d[k,\ell]$ 为瞬时后验信噪比；$\nu[k,\ell]$ 为复合信噪比变量。在相同 $\xi$ 下，当 $\gamma$ 偏高时 $G_{\mathrm{STSA}}$ 比 $G_{\mathrm{Wiener}}$ 略柔和，而当 $\xi$ 极高时两者渐近收敛于同一高信噪比曲线。实际工业 DSP 常将式 `(3-7)` 预先离线算成二维查表（LUT）以实现零开销在线评估。

然而无论是 Wiener 还是 MMSE-STSA，真正决定音乐噪声是否消失的“胜负手”并不在增益函数形状本身，而在**先验信噪比 $\xi[k,\ell]$ 的在线估计器**。倘若简单用最大似然瞬时估计 $\hat{\xi}_{\mathrm{inst}} = \max(\gamma - 1, 0)$，噪声单帧起伏会原样穿透进增益曲线，音乐噪声死灰复燃。Ephraim 与 Malah 提出的 **Decision-Directed（DD，判决引导）** 递推估计器用高递归权重 $\alpha_{\mathrm{dd}}$（原论文经典值 `0.98`，低延迟实时核 `G06` 取 `0.92`）锚定上一帧已增强的纯净语音功率，仅给当前帧瞬时估计留极小权重 $(1-\alpha_{\mathrm{dd}})$：

$$
\hat{\xi}[k,\ell] = \max\!\left(
\alpha_{\mathrm{dd}}\,\frac{\lvert \hat{S}[k,\ell-1] \rvert^2}{\hat{\lambda}_d[k,\ell-1]}
+ (1 - \alpha_{\mathrm{dd}})\,\max\!\left(\gamma[k,\ell] - 1,\; 0\right),\;
\xi_{\min}
\right)
\tag{3-8}
$$

> **符号速译**：$\alpha_{\mathrm{dd}} \in [0, 1)$ 为判决引导时间递归权重；$\lvert \hat{S}[k,\ell-1] \rvert^2 = G^2[k,\ell-1]\lvert Y[k,\ell-1] \rvert^2$ 为上一帧增强后的语音功率估计；$\gamma[k,\ell] = \lvert Y[k,\ell] \rvert^2 / \hat{\lambda}_d[k,\ell]$ 为当前帧后验信噪比；$\xi_{\min} > 0$ 为数值下限（`G06` 取 `1e-4`）。

**$\alpha_{\mathrm{dd}} = 0.98$ 手算玩具例——为何抹平音乐噪声却带来 1 帧能量尾拖**：固定同一频点，考察两种极端瞬态并代入维纳增益 $G = \hat{\xi}/(1+\hat{\xi})$：

1. **场景 A（纯噪区孤立单帧噪声尖峰）**：上一帧已彻底静音（$\lvert \hat{S}[\ell-1] \rvert^2 / \hat{\lambda}_d = 0$），当前帧因随机涨落冒出 6 倍于均值的极端尖峰（$\gamma[\ell] = 6.0$）。若用瞬时估计，$\hat{\xi}_{\mathrm{inst}} = 5.0 \implies G = 5/6 = \mathbf{0.8333}$，刺耳水滴声直接放行；改用 DD（$\alpha_{\mathrm{dd}}=0.98$）后，$\hat{\xi}[\ell] = 0.98 \times 0 + 0.02 \times (6.0 - 1) = \mathbf{0.1000} \implies G = 0.1 / 1.1 = \mathbf{0.0909}$，尖峰幅度被狠压逾 `20 dB`，音乐噪声烟消云散。
2. **场景 B（强语音骤停的下一帧）**：上一帧语音能量强劲（$\lvert \hat{S}[\ell-1] \rvert^2 / \hat{\lambda}_d = 10.0$），当前帧 $\ell$ 用户已闭嘴退回纯噪（$\gamma[\ell] = 1.0$）。DD 计算出 $\hat{\xi}[\ell] = 0.98 \times 10.0 + 0.02 \times 0 = \mathbf{9.8000} \implies G[\ell] = 9.8 / 10.8 = \mathbf{0.9074}$！这意味着语音刚结束的**第 1 帧纯噪声几乎被无衰减放行**，形成明显的 **1 帧能量尾拖（Hangover Lag）**；直到第 $\ell+1$ 帧，因上一帧实测输出功率已跌回 $G^2[\ell]\gamma[\ell] = 0.9074^2 \times 1.0 = 0.8234$，先验信噪比才滑落至 $\hat{\xi}[\ell+1] = 0.98 \times 0.8234 = \mathbf{0.8069}$（$G = \mathbf{0.4466}$），完成延迟收束。

同理，当用户从静音突然发出短促清爆破音（`/p/, /t/, /k/`）时，$\alpha_{\mathrm{dd}} = 0.98$ 也会造成 1 帧起声发闷；因此工业实时系统常把 $\alpha_{\mathrm{dd}}$ 回调至 `0.92～0.95` 或采用声学事件自适应平滑因子。运行仓内确定性教学核 [`codes/kernels/g06_spectral_wiener_se.py`](../codes/kernels/g06_spectral_wiener_se.py) 的 `run_demo()`（输入 SNR `10.50 dB` 的多谐波语音，前 `640` 采样点为纯噪测试区，`N_fft=256, hop=64`），三种经典策略的定量剖面验证了上述全部推论：

| 增强策略（`G06` 实测，输入 SNR `10.50 dB`） | 关键参数配置 | 语音段输出 SNR | 纯噪区触底率 | 纯噪区残余谱峰度 | 听感与工程诊断 |
|---|---|---:|---:|---:|---|
| 过减功率谱减（无谱下限） | $\alpha_{\mathrm{os}}=3.0,\ \beta_{\mathrm{fl}}=0.0$ | `18.04 dB` | `86.14%` | **`150.36`** | 极端尖刺林立，严重音乐噪声 |
| 轻度谱减（带谱下限） | $\alpha_{\mathrm{os}}=1.2,\ \beta_{\mathrm{fl}}=0.02$ | `14.35 dB` | — | 低尖刺残余 | 失真较轻，但抑噪深度有限 |
| 判决引导维纳滤波（DD-Wiener） | $\alpha_{\mathrm{dd}}=0.92,\ G_{\min}=0.05$ | **`18.76 dB`** | — | **`55.16`** | SNR 更高，音乐噪声峰度压降近三分之二 |

纯噪区残余谱峰度（Noise Spectral Kurtosis）的四阶矩变化直截了当：平坦底噪峰度低，而 `86.14%` 格子归零加少数孤峰的极端长尾把峰度拉爆到 `150.36`；启用 DD 平滑后，不仅语音段输出信噪比更高，纯噪区峰度同步骤降至 `55.16`。

---

<a name="sec-3-2"></a>

## 3.2 SE-ASR 伪影悖论、OPD 正交投影分解与“AEC 后双路分叉”系统契约

过去十年，深度神经网络把语音增强的客观音质分（PESQ、SI-SDR、DNSMOS，指标详尽定义见第 49 章）一路推高。然而一线工程团队在把顶级单通道神经降噪器串联进自动语音识别（ASR）或全模态大模型前端时，却一再遭遇令人错愕的倒挂现象：**听觉评分与信噪比明明涨了 `3 dB` 以上，后端识别词错率（WER，即插入、删除与替换错误总数占参考词数的比例，详见第 49 章）反而在中高信噪比或真实噪声下飙升 `15%～30%`！** 本节用严密的线性代数分解拆穿这一悖论，并由此推导出全模态语音系统的核心前端契约。

<a name="sec-3-2-1"></a>

### 3.2.1 为什么“PESQ/SI-SDR 涨 3 dB，后端 ASR 词错率反升”

导致这一反直觉退化的罪魁祸首，被称为**增强-识别失配（SE–ASR Mismatch）**，背后叠加着三条彼此共振的物理与统计失真机制：

1. **非线性处理失真（Processing Artifacts）引发的分布外冲击**：现代端到端 ASR 与全模态编码器早已在数万小时带噪真实录音与数据增强上练就了极强的抗噪能力，它们见过咖啡馆人声、马路车流和风扇白噪，却从未见过某款特定神经网络降噪器特有的非线性频谱空洞、时变相位撕裂与虚假谐波残影。降噪器滤掉的那部分背景噪声对编码器本就威胁不大，顺手制造出的分布外伪影却直接破坏了特征空间里的音素判别超平面。
2. **高频清擦音与弱辅音抹平**：汉语与英语中的清擦音（`/s/, /sh/, /f/, /x/`）和弱塞音能量集中在 `4～8 kHz`，其短时谱形态酷似宽带白噪声。激进的幅度掩码在压制宽带噪声时极易误伤高频擦音，把“四（si）”抹成“衣（yi）”、把英语词尾复数 `-s` 与过去式 `-ed` 直接削光，造成高频替换与删除错误暴涨。运行仓内微玩具 `.venv/bin/python scripts/omni_lab.py toy 11`（`--break over_se`），即可在 10 秒内亲耳听出过降噪空洞感，以及仅 `2 ms` 梳状延迟造成的 `250 Hz` 深达 `23.90 dB` 陷波桶音（`toy11 --verify` 实测 `|H(250)|=0.12, |H(500)|=1.88`）。
3. **低信噪比音素删失与全模态警报失聪**：当局部信噪比跌破 `0 dB` 时，判别式增强趋向于将可疑弱音节整体静音（造成词删除错误飙升），而生成式增强则会凭语言先验强行“脑补”出听感流畅但内容张冠李戴的虚假音素；更致命的是，面向具身与全模态语音助手时，单路强人声降噪会把烟雾警报、玻璃碎裂、婴儿啼哭与背景音乐统统当成“噪声”一刀切灭，令全模态大脑彻底丧失环境感知能力。

![图69 SE-ASR 失配悖论：正交投影分解与观测回混单调增 SAR 下的 U 型 WER 曲线](../figures/fig69_ch14_se_asr_opd_oa.png)

*图 69 定量展示了 SE-ASR 失配悖论的核心规律：纯增强信号（最左端 $\omega_{\mathrm{oa}}=0$）虽然噪声极低，但处理伪影拉低了信号伪影比（SAR）并拖高后端词错率（WER，详见第 49 章）；按比例线性回混原始带噪观测后，SAR 单调上升，词错率呈现典型的先降后升 U 型曲线，在适度混湿区间触底最优。*

<a name="sec-3-2-2"></a>

### 3.2.2 正交投影失真分解（OPD）与观测加权融合（OA）数学证明

为了把“去噪收益”与“伪影伤害”从数学上彻底解耦，Iwamoto 等人（`arXiv:2201.06685`）与 Sato 等人（`arXiv:2404.14860`）将经典信号分离评估中的**正交投影失真分解（Orthogonal Projection Decomposition, OPD）**引入语音增强诊断。设纯净语音向量 $\mathbf{s} \in \mathbb{R}^L$ 与原始加性噪声向量 $\mathbf{d} \in \mathbb{R}^L$ 构成二维信号-噪声子空间，将任意增强器输出 $\hat{\mathbf{s}}$ 正交投影到该子空间及其正交补空间上，即可唯一分解为三项彼此正交（近似正交）的物理分量：

$$
\hat{\mathbf{s}} = \mathbf{s}_{\mathrm{target}} + \mathbf{e}_{\mathrm{noise}} + \mathbf{e}_{\mathrm{artif}}
\tag{3-9}
$$

> **符号速译**：$\hat{\mathbf{s}} \in \mathbb{R}^L$ 为单通道增强器输出时域向量；$\mathbf{s}_{\mathrm{target}} = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}\mathbf{s}$ 为保真目标语音缩放投影；$\mathbf{e}_{\mathrm{noise}} = P_{\mathrm{span}(\mathbf{s}, \mathbf{d})}(\hat{\mathbf{s}}) - \mathbf{s}_{\mathrm{target}}$ 为落在原信号-噪声子空间内的残余噪声分量；$\mathbf{e}_{\mathrm{artif}} = \hat{\mathbf{s}} - P_{\mathrm{span}(\mathbf{s}, \mathbf{d})}(\hat{\mathbf{s}})$ 为落在正交补空间上、完全由增强器非线性运算新造出的处理伪影。

由此分别定义增强输出的**信噪比（$\mathrm{SNR}$）**与**信号伪影比（$\mathrm{SAR}$）**：

$$
\mathrm{SNR}(\hat{\mathbf{s}}) = 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2}, \qquad
\mathrm{SAR}(\hat{\mathbf{s}}) = 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{artif}}\|_2^2}
\tag{3-10}
$$

> **符号速译**：$\mathrm{SNR}(\hat{\mathbf{s}})$ 仅度量原噪声的残余程度，$\mathrm{SAR}(\hat{\mathbf{s}})$ 专门度量非线性处理伪影的严重程度，两者合在一起则构成综合信失真比 $\mathrm{SDR} = 10\log_{10}(\|\mathbf{s}_{\mathrm{target}}\|_2^2 / \|\mathbf{e}_{\mathrm{noise}} + \mathbf{e}_{\mathrm{artif}}\|_2^2)$。

Iwamoto 等人的受控分解实验揭示了一项颠覆认知的定量规律：**后端 ASR 词错率与残余噪声分量 $\mathbf{e}_{\mathrm{noise}}$ 的相关性远弱于其与处理伪影 $\mathbf{e}_{\mathrm{artif}}$ 的强正相关性**——哪怕把 $\mathbf{e}_{\mathrm{noise}}$ 再降 `10 dB`，只要 $\mathbf{e}_{\mathrm{artif}}$ 略微抬头，识别率就立刻掉头向下。

基于式 `(3-9)`，现在只需两行代数即可严格证明**观测加权融合（Observation Adding, OA）**——即把原始带噪观测 $\mathbf{y} = \mathbf{s} + \mathbf{d}$ 按权重 $\omega_{\mathrm{oa}} \in (0, 1)$ 线性加回增强输出——为何能在不重训任何模型的情况下立竿见影地挽救后端 ASR！规范化缩放使 $\mathbf{s}_{\mathrm{target}} = \mathbf{s}$ 且设残余噪声 $\mathbf{e}_{\mathrm{noise}} = c_n \mathbf{d}$（$0 \le c_n \ll 1$），写出 OA 融合输出 $\hat{\mathbf{s}}_{\mathrm{oa}}(\omega_{\mathrm{oa}})$ 的精确 OPD 分解：

$$
\hat{\mathbf{s}}_{\mathrm{oa}}(\omega_{\mathrm{oa}})
= (1 - \omega_{\mathrm{oa}})\,\hat{\mathbf{s}} + \omega_{\mathrm{oa}}\,\mathbf{y}
= \underbrace{\mathbf{s}}_{\mathrm{target}}
+ \underbrace{\left[(1 - \omega_{\mathrm{oa}}) c_n + \omega_{\mathrm{oa}}\right]\mathbf{d}}_{\mathrm{in\text{-}dist\ noise}}
+ \underbrace{(1 - \omega_{\mathrm{oa}})\,\mathbf{e}_{\mathrm{artif}}}_{\mathrm{attenuated\ artifacts}}
\tag{3-11}
$$

> **符号速译与核心定理**：$\omega_{\mathrm{oa}} \in [0, 1]$ 为原始带噪观测 $\mathbf{y}$ 的回混权重；$c_n$ 为增强器残余噪声系数。由于原始观测 $\mathbf{y}$ 本身**零处理伪影**（$\mathbf{e}_{\mathrm{artif}}(\mathbf{y}) \equiv \mathbf{0}$），OA 融合令第一项目标语音能量保持不变，第三项分布外处理伪影的能量按二次方因子 $(1 - \omega_{\mathrm{oa}})^2$ 严格压低，直接给出 $\mathrm{SAR}$ 的精确单调增益：$\Delta\mathrm{SAR}(\omega_{\mathrm{oa}}) = -20\log_{10}(1 - \omega_{\mathrm{oa}}) > 0$；代价仅是第二项按线性比例放回少量后端编码器早已在训练期见惯的分布内原始噪声 $\mathbf{d}$。

**OA 数值证明算例**：设纯净语音能量 $\|\mathbf{s}\|_2^2 = 1.0$，原始噪声能量 $\|\mathbf{d}\|_2^2 = 0.25$（输入 SNR `+6.02 dB`），强神经增强器将残余噪声压至 $c_n = 0.2$（残噪能量 `0.01`，输出 SNR 飙至 `20.00 dB`），却引入正交伪影能量 $\|\mathbf{e}_{\mathrm{artif}}\|_2^2 = 0.16$（`SAR = 7.96 dB`）。按式 `(3-11)` 扫描回混权重 $\omega_{\mathrm{oa}}$：

| 观测回混权重 $\omega_{\mathrm{oa}}$ | 残余噪声能量 $P_{e_n}$ | 处理伪影能量 $P_{e_a}$ | 输出 SNR | 信号伪影比 SAR | 综合 SDR | 后端识别影响判断 |
|---:|---:|---:|---:|---:|---:|---|
| `0.0`（纯增强直连） | `0.0100` | `0.1600` | `20.00 dB` | `7.96 dB` | `7.70 dB` | 伪影最重，高频擦音易受损，WER 偏高 |
| `0.2`（轻度 OA） | `0.0324` | `0.1024` | `14.89 dB` | `9.90 dB` | `8.70 dB` | 伪影压降 `36%`，综合 SDR 涨 `+1.00 dB` |
| **`0.3`（甜蜜点）** | `0.0484` | `0.0784` | `13.15 dB` | **`11.06 dB`** | **`8.97 dB`** | SAR 净涨 **`+3.10 dB`**，保留自然辅音，WER 触底 |
| `0.5`（半干半湿） | `0.0900` | `0.0400` | `10.46 dB` | `13.98 dB` | `8.86 dB` | 极低伪影，适合高信噪比与抗失真场景 |
| `1.0`（完全直通） | `0.2500` | `0.0000` | `6.02 dB` | $+\infty$ | `6.02 dB` | 零伪影，但极低信噪比下背景噪声开始淹没语音 |

这组五步手算把图 69 的 U 型曲线背后的数学机制扒得一干二净：在 $\omega_{\mathrm{oa}} = 0.3$ 处，伪影能量砍半以上、`SAR` 抬升 `+3.10 dB`，连客观综合 `SDR` 都反超纯增强 `+1.27 dB`！当然，OA 也有明确失效边界——当输入信噪比跌破 `-5 dB` 时，原观测 $\mathbf{y}$ 中噪声能量远压过人声，此时回混比例 $\omega_{\mathrm{oa}}$ 必须下调至 `0.05～0.15` 甚至动态随信噪比自适应衰减。

<a name="sec-3-2-3"></a>

### 3.2.3 “AEC 后双路分叉”系统契约与三种 SE-ASR 缓解路径边界

理解了 OPD 与 OA 之后，整机音频前端的架构设计豁然开朗。在全双工与全模态语音系统中，**唯一必须全局统一、不可省略的前置净化是声学回声消除（AEC）**——设备自身扬声器播报的声音永远属于自激干扰，不携带外部环境信息。但在 AEC 出口之后，不宜把所有下游消费者塞进同一条强降噪管道，必须立刻实施**AEC 后双路分叉（Post-AEC Bifurcation）系统契约**：

$$
Y_{\mathrm{A}}[k,\ell] = \left(1 - \eta_{\mathrm{wet}}\right)\, Y_{\mathrm{aec}}[k,\ell] + \eta_{\mathrm{wet}}\, \hat{S}_{\mathrm{se}}[k,\ell], \qquad
Y_{\mathrm{B}}[k,\ell] = \hat{S}_{\mathrm{se}}[k,\ell]
\tag{3-12}
$$

> **符号速译**：$Y_{\mathrm{aec}}[k,\ell]$ 为经线性与神经 AEC 剥离远端扬声器回声后的近端复数频谱；$\hat{S}_{\mathrm{se}}[k,\ell]$ 为经流式神经增强器输出的强净化人声谱；$\eta_{\mathrm{wet}} = 1 - \omega_{\mathrm{oa}} \in [0, 1]$ 为 A 路湿声混入比。**A 路（全模态感知与主编码器路）** 在通用全模态场景下常设 $\eta_{\mathrm{wet}} = 0$（原声直通，保留警笛、哭笑与完整清辅音），仅在极强稳态工业噪声下调至 `0.2～0.3`；**B 路（强净化门控与听觉路）** 取 $\eta_{\mathrm{wet}} = 1.0$ 彻底压平背景底噪，专门驱动[第 4 章](04_front-end-kws-vad-eou.md)的远场端侧唤醒（KWS）与声学语音活动检测（VAD）（详见第 4 章），并可供实时通话人耳监听。

工程界针对 SE-ASR 失配还有另外两条路径，下表给出三种方案的定量收益、算力代价与适用边界对照：

| SE-ASR 失配缓解路径 | 核心做法 | 典型收益与优势 | 工程代价与失效边界 |
|---|---|---|---|
| **观测加权融合（OA / A 路混湿）** | 推理期免训练线性回混 $\omega_{\mathrm{oa}} \in [0.2, 0.4]$ 或限制 `atten_lim_db` | 零训练开销、即插即用，中高信噪比几乎消除 WER 倒挂，保留全模态环境线索 | 极低信噪比（`< -5 dB`）或非稳态强人声干扰下单纯回混会带回过多干扰 |
| **前端输出带噪微调（SE-Matched ASR Finetuning）** | 固定前端 SE，用其真实增强输出与原始带噪音频按比例混合微调后端 ASR | 编码器彻底适应特定 SE 的伪影分布，中低信噪比下 WER 可较纯带噪显著下降 | 强绑定单一 SE 版本——前端一旦升级换代，后端 ASR 与全模态模型须全量重微调 |
| **前端-ASR 端到端联合训练（Joint SE+ASR）** | 令 ASR 损失（如梯度回传）与增强损失联合微调前端与后端（如 ESPnet-SE++ `arXiv:2207.09514`） | 在 `< 0 dB` 强噪声与远场会议场景下达到最优识别精度上限 | 联合优化后的前端听感往往变差（出现对人耳刺耳但对 ASR 友好的频谱畸变），丧失给人类监听和 B 路复用的能力 |

```mermaid
flowchart LR
    AEC["AEC 出口近端复谱 Y_aec"] --> Fork{"A/B 双路分叉节点"}
    Fork -->|"直通权重 1 - eta_wet"| MixA["A 路线性混湿节点"]
    Fork --> SE["因果神经语音增强 SE"]
    SE -->|"湿声权重 eta_wet"| MixA
    MixA --> Enc["A 路输出 Y_A -> 全模态主编码器与声景感知"]
    SE --> OutB["B 路输出 Y_B -> KWS / VAD 门控与人耳监听"]
```

---

<a name="sec-3-3"></a>

## 3.3 因果流式神经语音增强（SE）全谱系深度解剖

脱离了纸面稳态噪声假设，现实中的因果流式神经增强沿着三条清晰的技术主线演化：**① 混合信号处理派**（把传统 DSP 频带/梳状/复数滤波保留在结构里，神经网络只预测极低维控制参数）；**② 轻量化时频双路径派**（在复数 STFT 网格上同时沿频率轴与时间轴做高效卷积/循环/压缩变换）；**③ 生成式与多退化通用修复前沿**（突破纯降噪局限，统一修复混响、削波、带宽受限与丢包）。下文逐一拆解其架构原图、逐行张量维度流、训练损失与实时步进延迟，并挂接 13 段同组共享增益的实盘真实音频供逐项听辨。

<a name="sec-3-3-1"></a>

### 3.3.1 混合信号处理派：RNNoise → PercepNet → DeepFilterNet 三部曲

**第一代 · RNNoise（Valin, `arXiv:1709.08243`）**：针对嵌入式 CPU 极度受限的场景，RNNoise 拒绝在数百个 FFT 频点上逐点预测掩码，而是把 `48 kHz`、帧长 `20 ms`（帧移 `10 ms`）的频谱按人耳听觉尺度合并为 **`22` 维 Bark 临界频带**，仅提取 42 维手工声学特征（22 维带能量 + 一/二阶差分、基频周期与谐波相关性等），送入仅含 **3 层门控循环单元（GRU，即通过更新门与重置门动态记忆历史帧状态的轻量循环网络，详见第 5 章）** 的超小网络（约 `85 K` 参数，`~40 MFLOPS`），输出 22 维频带实数增益与辅助人声概率，再插值回 STFT 频点并辅以基频梳状滤波器削减谐波间噪声。它的致命弱点在于 Bark 频带过粗，无法在单个频带内精细剥离窄带周期干扰。

**第二代 · PercepNet（Valin et al., `arXiv:2008.04259`）**：将频带细化为 `34` 维等响度/等效矩形带宽（ERB）尺度，显式输出 34 维包络增益与 34 维**基频梳状滤波强度** $r_b \in [0, 1]$，按感知响度对谐波峰与谷做精细重塑，在仅占单核 CPU `< 5%` 算力的前提下大幅改善了 RNNoise 的沙哑音色，但在强非稳态噪声下受限于纯实数包络加标量梳状模型，仍难以修复严重畸变的低频相位。

**第三代 · DeepFilterNet 1/2/3（Schröter et al., `arXiv:2110.05588`, `2205.05474`, `2305.08227`）**：完成了混合信号处理派的终极形态飞跃。作者敏锐观察到全频带（`48 kHz`，`960` 点窗 / `481` 频点）人声的物理分工：`5 kHz` 以上主要是非周期清擦音，只需要粗粒度幅度包络就能自然还原；而 `0～4.8 kHz`（前 `96` 个 FFT 频点）承载了人声基频与绝大多数谐波能量，也是背景噪声最易毁掉听感与相位的核心区。

DeepFilterNet 因此采用**两阶段解耦混合架构**（见下方论文原图 `PF-57`）：
- **Stage 1（全频带 ERB 粗包络）**：提取 `32` 维 ERB 能量特征，经共享二维因果卷积（Conv2D，即在时频二维网格上局部滑窗提特征的算子，详见第 5 章）与分组 GRU 编码器，由 ERB 解码器输出 `32` 维实数增益 $G_{\mathrm{erb}}[\ell, b]$，插值乘回全频带谱得到粗增强复谱 $Y_G[\ell, k]$；
- **Stage 2（低频多帧复数深度滤波 DF）**：仅对前 $k_{\mathrm{df}} = 96$ 个低频点（`< 4.8 kHz`）提取归一化复数实/虚部特征，由 DF 解码器为每个低频格预测阶数 $N_{\mathrm{df}} = 5$ 的复数有限脉冲响应（FIR）滤波器抽头权重 $w^{\mathrm{DF}}_i[\ell, k] \in \mathbb{C}$，跨 5 个相邻时间帧做线性复数加权组合，从而同时净化谐波峰谷噪声并精确修复相位：

$$
Y_{\mathrm{DF}}[\ell, k] = \sum_{i = 0}^{N_{\mathrm{df}} - 1} w^{\mathrm{DF}}_{i}[\ell, k] \cdot Y_{G}[\ell - i + l_{\mathrm{df}},\; k], \qquad
0 \le k < k_{\mathrm{df}}
\tag{3-13}
$$

> **符号速译与退化自检**：$Y_G[\ell, k]$ 为 Stage 1 经 ERB 实数增益粗抑噪后的复谱；$w^{\mathrm{DF}}_i \in \mathbb{C}$ 为 DF 解码器输出的 $N_{\mathrm{df}}=5$ 阶复数滤波系数；$l_{\mathrm{df}} \in \{0, 1, 2\}$ 为局部前瞻帧数（控制总算法延迟在 `20～40 ms`）；高于 $k_{\mathrm{df}}$ 的高频段直接沿用 $Y_G[\ell, k]$ 拼接送入 ISTFT。检验退化极限：当 $N_{\mathrm{df}} = 1,\; l_{\mathrm{df}} = 0$ 且强制虚部为零时，式 `(3-13)` 精确退化为普通实数频谱掩码，立即丧失跨帧相位修复与谐波间去噪能力！

![图 3-PF-57 DeepFilterNet 两阶段混合语音增强架构原图（CC BY-SA 4.0 原样白底未改动）](../figures/papers/tier1/PF-57.png)

*图 3-PF-57 采编自原论文（Schröter et al., `arXiv:2305.08227`, Fig. 1；`CC BY-SA 4.0` 原样白底未改动）。上方橙色通路为 Stage 1（ERB 特征 → 共享编码器 → ERB 解码器 → 实数包络增益 $G_{\mathrm{erb}}$），下方绿色通路为 Stage 2（低频复数特征 → DF 解码器 → 5 阶复数深度滤波 $w^{\mathrm{DF}}$），两路经 `Concat` 拼回完整 `481` 频点复谱并由 `ISTFT` 还原 `48 kHz` 波形。*

**DeepFilterNet2/3 逐行张量维度流（`48 kHz`，`N_fft=960, hop=480`，单步 $T=1$ 帧）**：

- **输入分帧**：`x_frame`: `(B, 480)` 拼接历史半帧缓存 `(B, 480)` $\xrightarrow{\mathrm{Vorbis\text{-}STFT}}$ 复谱 `X`: `(B, 1, 481)`；
- **Stage 1 全频带支路**：`X` $\xrightarrow{\mathrm{ERB}(481\times 32)}$ `feat_erb`: `(B, 1, 1, 32)` $\xrightarrow{\mathrm{Causal\ Conv2D + GGRU}}$ `emb`: `(B, 1, 256)` $\xrightarrow{\mathrm{ERB\ Dec}}$ `G_erb`: `(B, 1, 32)` $\xrightarrow{\mathrm{Inv\text{-}ERB}}$ 粗增强谱 `Y_G`: `(B, 1, 481)`；
- **Stage 2 低频深度滤波支路**：低频截断 `X[:, :, :96]` 拆实虚部 `(B, 2, 1, 96)` 拼入共享编码，经 DF 解码器投影得复系数 `W_df`: `(B, 1, 96, 5, 2)`，与低频 5 帧历史环形缓存 `Y_G_ring`: `(B, 5, 96)` 做复数点积得 `Y_DF`: `(B, 1, 96)`；
- **拼接重建**：`concat([Y_DF, Y_G[:, :, 96:]])`: `(B, 1, 481)` $\xrightarrow{\mathrm{ISTFT + OLA}(B, 480)}$ 输出 `y_hat`: `(B, 480)`（每 `10 ms` 实时步进出流）。

在流式步进延迟与内存账本上，当设为严格零前瞻（`l_df=0`）时，算法延迟精确等于分析窗长 `20 ms`（`10 ms` 帧移 + `10 ms` 重叠缓冲）；允许 `2` 帧前瞻（`l_df=2`，默认高质量模式）时，算法延迟为 `40 ms`，低频复数环形缓存仅需 $5 \times 96 \times 2 = 960$ 个浮点数（`< 4 KiB`）。特别值得强调的是 DeepFilterNet3 引入的衰减上限参数 `atten_lim_db`（例如限定最大降噪深度 `12～18 dB`），它与 §3.2.2 的 OA 观测回混异曲同工，可有效防止过抑制空洞。

**实盘真声听诊组 1（48 kHz 经典→神经 SE 演进同源 4 联，组 `v4_g02_df2_dns`，全组共享导出增益 `1.0`；试听前请调低音量）**：以下四段音频源自同一条 DNS Challenge 真实 `48 kHz` 移动设备带噪录音，依次展示从经典混合派到 DeepFilterNet2 的听感飞跃：

| 试听样本（共享增益 `1.0`） | 时长 / RMS | 在线试听控件 | 多角度听辨诊断要点 |
|---|---:|---|---|
| 原带噪输入 (`v4_02_df2_noisy`) | `10.01 s` / `-26.55 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_df2_noisy.ogg"></audio> | 含显著移动场景宽带与非稳态背景噪，高频辅音掩蔽严重 |
| RNNoise 输出 (`v4_02_df2_rnnoise`) | `10.00 s` / `-26.71 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_df2_rnnoise.ogg"></audio> | 22 维粗 Bark 频带压噪后，留意句间残留“呼呼”调制与略显生硬的音色边缘 |
| NSNet2 输出 (`v4_02_df2_nsnet2`) | `10.00 s` / `-27.07 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_df2_nsnet2.ogg"></audio> | 逐频点实数掩码抑噪更深，但注意高能量噪段出现轻微高频擦音发闷与空洞感 |
| DeepFilterNet2 (`v4_02_df2_enhanced`) | `10.01 s` / `-26.81 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_df2_enhanced.ogg"></audio> | 低频 5 阶复数 DF 清除谐波间底噪同时保住自然声带质感，高频清脆无金属伪影 |

<a name="sec-3-3-2"></a>

### 3.3.2 轻量化时频双路径派：GTCRN → MP-SENet → ZipEnhancer

当部署目标下探到低端耳机芯片、物联网 MCU，或需要同时在复数谱上追求极致相位与语音清晰度时，时频双路径架构展现出了惊人的参数效率。

**1. GTCRN（Rong et al., ICASSP 2024）——`48.2 K` 参数严格因果超轻量奇迹**：GTCRN 把算力压缩到仅 **`48.2 K` 参数**与 **`33.0 M MACs/s`**（在单核普通 CPU 上 `RTF < 0.03`），却在 DNS 与 VoiceBank+DEMAND 上逼近百万级参数模型。其秘诀是四道精巧的维度压缩算子，以 `16 kHz`、窗长 `512`（`32 ms`）、帧移 `256`（`16 ms`）为例，逐行张量形状流清晰如下：

1. **三通道复谱拼接**：STFT 实部、虚部与幅度拼接为 `X_in`: `(B, 3, T, 257)`；
2. **混合 ERB 频带压缩**：保留低频 `0..64` 原生高分辨率频点（护住基频谐波），仅把高频 `65..256` 映射压缩为 `64` 维 ERB 频带，维度折半为 `(B, 3, T, 129)`；
3. **子带特征抽取（SFE）**：沿频率轴做 3 邻域展开（Unfold），把相邻 3 个子带拼进通道维：`(B, 3, T, 129) -> (B, 9, T, 129)`，以极低代价赋予首层局部谐波感受野；
4. **因果编码器 + 双路径分组循环（DPGRNN）**：经 2 层因果 Conv2D 与 3 层**分组时间卷积块（GTConvBlock，通道拆半配合深度可分离因果扩张卷积，详见第 5 章）**将频率下采样至 `33` 维：`(B, 9, T, 129) -> (B, 16, T, 33)`；随后进入 2 层 **DPGRNN**——先沿频率轴运行双向分组 GRU 捕捉全频谐波结构 `(B*T, 33, 16)`，再沿时间轴运行**严格因果单向分组 GRU** `(B*33, T, 16)`（每步仅需缓存 `(B, 33, 16)` 隐态）；最后经对称解码器与逆 ERB 还原为复数比值掩码 `M_crm`: `(B, 2, T, 257)`，复数相乘并做 ISTFT 输出波形。整个系统严格零前瞻，算法延迟锁定在 `32 ms`（`16 ms` 步进）。

**2. MP-SENet（Lu et al., `arXiv:2305.13686`, `2308.08926`）——并行幅度与抗缠绕相位谱恢复**：传统复数掩码把实部和虚部混在一起回归，容易出现幅度与相位相互掣肘（“补偿效应”）。MP-SENet 将 STFT 显式拆解为**幅度谱** $\lvert Y \rvert^c$（压缩指数 $c=0.3$ 抬升弱高频权重）与**包裹相位谱** $\phi_Y \in [-\pi, \pi]$ 两条并行通道，送入共享编码器与多层时间-频率交替注意力/卷积主干（TF-Transformer，关于自注意力机制详尽展开详见第 5 章），再分叉为**幅度掩码解码器**与**并行相位解码器**（输出两路实值经 $\operatorname{atan2}(P_i, P_r)$ 映射至 $[-\pi, \pi]$，避免直接回归相位在 $\pm\pi$ 处发生跳变断裂），最终组合为 $\hat{S} = \lvert \hat{S} \rvert e^{\mathrm{j}\hat{\phi}}$ 重建波形（见下方论文原图 `PF-V4-043`）。

![图 3-PF-V4-043 MP-SENet 振幅谱与相位谱并行交互语音增强架构原图](../figures/papers/v4_pool/PF-V4-043_mp_senet.png)

*图 3-PF-V4-043 采编自原论文（Lu et al., `arXiv:2308.08926`）。左侧提取压缩幅度与相位谱拼入编码器，中段经 $N$ 层交替时间/频率块联合建模幅度与相位依赖，右侧并行输出幅度掩码与 $\operatorname{atan2}$ 抗断裂相位估计，再经 ISTFT 合成并联合多目标损失优化。*

MP-SENet 最具启发性的数学贡献是**三项抗缠绕相位损失（Anti-Wrapping Phase Loss）**：定义周期缠绕误差函数 $f_{\mathrm{AW}}(x) = \lvert x - 2\pi \cdot \mathrm{round}(x / 2\pi) \rvert \in [0, \pi]$，同时约束**瞬时相位（IP）**、沿频率轴差分的**群延迟（GD）**与沿时间轴差分的**瞬时角频率（IAF）**：

$$
\mathcal{L}_{\mathrm{Pha}} = \mathbb{E}\!\left[f_{\mathrm{AW}}(\phi - \hat{\phi})\right]
+ \mathbb{E}\!\left[f_{\mathrm{AW}}(\Delta_F \phi - \Delta_F \hat{\phi})\right]
+ \mathbb{E}\!\left[f_{\mathrm{AW}}(\Delta_T \phi - \Delta_T \hat{\phi})\right]
\tag{3-14}
$$

> **符号速译与直觉**：$\phi, \hat{\phi}$ 分别为真值与估计包裹相位谱；$f_{\mathrm{AW}}(x) = \lvert x - 2\pi \cdot \mathrm{round}(x / 2\pi) \rvert \in [0, \pi]$ 为周期抗缠绕误差算子；$\Delta_F$ 与 $\Delta_T$ 分别为沿频率轴与时间轴的一阶差分算子（对应群延迟 GD 与瞬时角频率 IAF）。直接对相位算 L1/L2 误差会把 `+\pi - 0.01` 与 `-\pi + 0.01` 两个几乎重合的角度错判成相差 `2\pi` 的巨大错误；引入 $f_{\mathrm{AW}}(\cdot)$ 自动把角度差折回 $[0, \pi]$，而追加群延迟与瞬时频率约束迫使恢复相位保持谐波跨频连续性与时域基频平滑，配合 PESQ 指标判别器（MetricGAN 思想）使 MP-SENet 在 VoiceBank+DEMAND 上将 PESQ 推至 `3.50+`。需要留意的是，原版 MP-SENet 为离线非因果双向设计，面向流式部署时须将时间维替换为因果卷积或因果滑窗注意力（详见第 5 章）。

**3. ZipEnhancer（`arXiv:2501.05183`）——双路径降采样压缩时频变换**：传统全分辨率时频双路径模块在 257 个频点与长序列上计算注意力开销随序列长度二次膨胀。ZipEnhancer 引入类似 `Zipformer`（六栈降采样高效声学编码器，详见第 5 章）的**U 形时频双路径降采样-上采样结构**（见下方论文原图 `PF-V4-042`）：在频率轴与时间轴同步做多级压缩（如 $2\times \to 4\times$ 降采样），在低分辨率瓶颈层以极低 FLOPs 捕获全局谐波与长程声景上下文，再经跳跃连接逐级上采样恢复细粒度幅度与相位谱，以约 `2.0 M` 参数在高精度离线与低延迟分块流式模式间取得优异帕累托平衡。

![图 3-PF-V4-042 ZipEnhancer 双路径降采样-上采样压缩时频增强架构原图](../figures/papers/v4_pool/PF-V4-042_zipenhancer.png)

*图 3-PF-V4-042 采编自原论文（`arXiv:2501.05183`）。网络保留幅度/相位并行解耦设计，中段通过多尺度双路径下采样-上采样模块大幅压缩高频与长时计算量，并在末段融合重构完整复数语谱图。*

**实盘真声听诊组 2（轻量严格因果 GTCRN 与并行相位恢复 MP-SENet 对比，各自组内共享增益 `1.0`；试听前请调低音量）**：

| 试听样本（各自组内共享增益 `1.0`） | 时长 / RMS | 在线试听控件 | 多角度听辨诊断要点 |
|---|---:|---|---|
| GTCRN 带噪输入 (`v4_02_gtcrn_noisy`) | `9.78 s` / `-21.58 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_gtcrn_noisy.ogg"></audio> | 强背景噪混杂人声，作为 48.2K 参数超轻量因果模型压力测试输入 |
| GTCRN 增强输出 (`v4_02_gtcrn_enh`) | `9.77 s` / `-24.03 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_gtcrn_enh.ogg"></audio> | 仅 48.2K 参数即实现干净底噪抑制与清晰辅音，留意极重噪瞬间仍有轻微残噪 |
| MP-SENet 带噪输入 (`v4_02_mpsenet_noisy`) | `2.77 s` / `-20.20 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_mpsenet_noisy.ogg"></audio> | 短句带噪语音输入，注意原声高频齿音与底噪重叠细节 |
| MP-SENet 增强输出 (`v4_02_mpsenet_enh`) | `2.77 s` / `-22.06 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_mpsenet_enh.ogg"></audio> | 并行显式抗缠绕相位恢复令高频通透顺滑，几乎无实数掩码常见的粗糙嘶哑感 |

<a name="sec-3-3-3"></a>

### 3.3.3 生成式增强与多退化通用修复前沿：FlowSE 与 URGENT / GAP-URGENet

当输入音频不再只是“加性背景噪声”，而是同时叠加了严重房间混响、网络丢包断帧（PLC）、麦克风硬削波、电话 `8 kHz` 带宽截断以及 `< 0 dB` 极低信噪比时，纯判别式掩码模型遇到了物理极限——**已被削波截平或带宽砍掉的高频信息在输入谱里根本不存在，任何乘法掩码都变不出“无中生有”的高频谐波**，回归 MSE 损失还会把缺失区域抹成模糊一片。生成式语音增强因此崛起为前沿焦点。

**1. FlowSE（`arXiv:2505.19476`, `2508.06840`）——条件流匹配语音增强与延迟边界**：与早期需要数十步随机反向扩散的复数扩散模型（如 `SGMSE+`, `arXiv:2208.05830`）相比，FlowSE 采用**条件流匹配（Conditional Flow Matching, OT-CFM，完整最优传输速度场与 ODE 积分推导详见第 57 章）**，在带噪语音（及可选文本提示）条件下，直接学习一条从先验噪声分布指向干净梅尔/潜特征分布的近似直线常微分方程（ODE）轨迹（见下方论文原图 `PF-V4-046`）。直线轨迹令 FlowSE 只需 **`NFE = 4～10` 步**（配合均值流蒸馏如 `MeanFlowSE`, `arXiv:2509.23299` 甚至可压缩至 **1 步**）即可合成高自然度干净音频。

必须严守 FlowSE 的**流式与延迟边界**：标准 FlowSE 是整句非因果 ODE 求解器，无法逐 `10 ms` 单帧吐出；若要迁入实时交互，必须改为**分块重叠流式（Chunk-wise Streaming，如 `200～500 ms` 块长 + 右侧历史交叉缓存）**，其单步算法延迟下界等于“块长 + $N_{\mathrm{NFE}}$ 次前向推理耗时”，在端侧 CPU 上通常远高于 DeepFilterNet/GTCRN，更适合云端离线修复或弱网高质量转码场景。

![图 3-PF-V4-046 FlowSE 条件流匹配语音增强架构原图](../figures/papers/v4_pool/PF-V4-046_flowse.png)

*图 3-PF-V4-046 采编自原论文（`arXiv:2505.19476`）。模型以带噪语音表征与可选辅助条件作为引导，在连续潜/梅尔空间通过条件流匹配预测速度场，仅需少量 ODE 求解步数即可重构高保真目标语音，避免多步扩散高延迟。*

**2. URGENT 挑战赛与 GAP-URGENet（`arXiv:2505.23212`, `2601.13531`, `2604.01832`）——多退化统一基准与判别-生成融合防幻觉**：传统增强模型往往专治单一病症（只管 `16 kHz` 加性降噪），换到 `8 kHz` 电话窄带或 `48 kHz` 风噪削波便全线崩盘。**URGENT（Universal, Robust, and Generalizable Speech Enhancement）** 基准将**降噪、去混响、带宽扩展（BWE）、去削波、编解码失真修复、风噪抑制与丢包隐藏（PLC）**七类异构退化以及 `8～48 kHz` 任意采样率统一到单一模型与多维评测体系下。

然而纯生成式模型在极低信噪比下藏着一处致命陷阱（见下方图 162）：当人声几乎被噪声淹没时，生成式解码器为了讨好听感与 DNSMOS 分数，会“自信地”凭空编造出音色极其逼真但内容完全错误的音节——即**低信噪比音素幻觉悬崖**！

![图162 低信噪比语音增强的音素幻觉悬崖与多维 URGENT 评测剖面](../figures/fig162_ch15_gen_se_hallucination_urgent.png)

*图 162 直观展示了纯生成式语音增强在 `< 0 dB` 极低信噪比区的幻觉风险，以及 URGENT 基准为何强制同时考核侵入式保真、非侵入式感知与下游 ASR 识别率（详见第 49 章）多维指标，防止模型以牺牲语义忠实度来刷高听感分数。*

**GAP-URGENet（`arXiv:2604.01832`）** 给出了一条优雅的工业破局之路——**判别-生成融合（Generative-Predictive Fusion）**（见下方论文原图 `PF-V4-052`）：前端先由采样率无关的判别式预测分支提取高忠实度的骨架特征（守住词义与时间对齐不发生音素漂移），再与生成式修复分支互补融合（填补带宽缺失与削波高频细节），在 ICASSP 2026 URGENT 3 盲测中同时拿下高音质感知与低后端词错率。

![图 3-PF-V4-052 GAP-URGENet 判别-生成融合跨失真通用语音增强架构原图](../figures/papers/v4_pool/PF-V4-052_gap_urgenet.png)

*图 3-PF-V4-052 采编自原论文（`arXiv:2604.01832`）。架构将高忠实度判别式预测路径与高感知生成式修复路径深度耦合，兼顾多采样率（`8～48 kHz`）与多种并发声学退化，有效压制纯生成式方案的音素幻觉。*

**实盘真声听诊组 3（FlowSE 与 URGENT 3 GAP-URGENet 判别-生成融合对比，各自组内共享增益 `1.0`；试听前请调低音量）**：

| 试听样本（各自组内共享增益 `1.0`） | 时长 / RMS | 在线试听控件 | 多角度听辨诊断要点 |
|---|---:|---|---|
| FlowSE 带噪输入 (`v4_02_flowse_noisy`) | `6.41 s` / `-25.46 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_flowse_noisy.ogg"></audio> | 含重度宽带干扰的真实带噪输入 |
| FlowSE 生成输出 (`v4_02_flowse_enh`) | `6.41 s` / `-25.11 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_flowse_enh.ogg"></audio> | 条件流匹配重构出极自然的空气感与共振峰，但须留意非因果整句求解延迟 |
| URGENT 3 多退化输入 (`v4_02_urgent3_noisy`) | `12.34 s` / `-15.41 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_urgent3_noisy.ogg"></audio> | 盲测复合退化（噪声+混响+带宽受限）极难输入 |
| 纯生成分支 (`v4_02_urgent3_gen`) | `12.34 s` / `-21.84 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_urgent3_gen.ogg"></audio> | 音质干净饱满，但仔细对照弱音节处可察觉细微音色或发音漂移 |
| GAP 融合冠军 (`v4_02_urgent3_gap_fused`) | `12.34 s` / `-20.51 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_urgent3_gap_fused.ogg"></audio> | 判别分支锚定原话音素忠实度，生成分支补全高频细节，清晰度与忠实度兼得 |

<a name="sec-3-3-4"></a>

### 3.3.4 因果与前沿神经语音增强全谱系工程超参总表

下表汇集本章拆解的 8 款代表性神经增强模型的真实架构规模、典型训练损失与流式步进延迟口径（多分辨率短时谱损失 `MR-STFT` 与多周期判别器 `MPD` 等生成损失详见第 6 章；未公开或随配置可调项均如实标注范围）：

| 模型体系与出处 | 采样率 / 核心骨架 | 参数量 / 算力特征 | 核心训练损失与典型配方 | 因果性与算法延迟 | 最佳工程落点 |
|---|---|---|---|---|---|
| **RNNoise**（`1709.08243`） | `48 kHz` · 22 Bark 频带 + 3×GRU + 梳状滤波 | `~85 K` 参 / `~40 MFLOPS` | 频带增益平方根 MSE + 辅助人声交叉熵 | 严格因果 · `20 ms`（步移 `10 ms`） | MCU / 极低功耗 VoIP 基础降噪 |
| **PercepNet**（`2008.04259`） | `48 kHz` · 34 ERB + 卷积/GRU + 梳状滤波 | `~8 M` 参（轻量版更小）/ 单核 `<5%` CPU | 感知响度加权频带增益与滤波强度损失 | 严格因果 · `40 ms`（含 `20 ms` 前瞻） | 实时语音通话低算力 CPU |
| **DeepFilterNet 3**（`2305.08227`） | `48 kHz` · 32 ERB 粗增益 + 低频 5 阶复数 DF | `~2.1 M` 参 / `~0.35 GMACs/s` | 多分辨率压缩谱损失 + 局部 SNR 感知损失 + 可控 `atten_lim_db` | 因果/微前瞻 · `20～40 ms`（步移 `10 ms`） | 全频带 B 路主力、桌面/移动端实时降噪 |
| **GTCRN**（ICASSP 2024） | `16 kHz` · ERB + SFE + GTConv + 2×DPGRNN | **`48.2 K` 参 / `33.0 MMACs/s`** | 压缩复谱 + 幅度混合 L1/MSE + SISNR | **严格零前瞻因果** · `32 ms`（步移 `16 ms`） | 耳机/车载端侧极轻 B 路预处理 |
| **MP-SENet**（`2308.08926`） | `16 kHz` · 幅度+相位并行 + TF-Transformer | `~2.05 M` 参 | 幅度损失 + 抗缠绕相位 $(L_{\mathrm{IP}}, L_{\mathrm{GD}}, L_{\mathrm{IAF}})$ + 复谱 + PESQ 判别器 | 原版非因果离线；流式改版需加因果窗 | 离线高质量语音精修、声学数据清洗 |
| **ZipEnhancer**（`2501.05183`） | `16 kHz` · 双路径降采样-上采样 Zipformer（详见第 5 章） | `~2.0 M` 参（显著降 FLOPs） | 压缩幅度 + 抗缠绕相位 + 复谱 + 指标判别器 | 离线为主，支持分块因果改版 | 高精度低 FLOPs 服务端批处理增强 |
| **FlowSE**（`2505.19476`） | `16 kHz` · 条件流匹配（详见第 57 章）连续潜/谱修复 | 随 DiT/骨干规模而定（数十至百兆参） | 条件速度场回归损失 $\mathbb{E}[\|v_\theta(x_t,t\mid c) - (x_1-x_0)\|^2]$ | 离线整句或大块流式（`NFE=4～10`） | 极强噪声/严重失真离线重建 |
| **GAP-URGENet**（`2604.01832`） | `8～48 kHz` 采样率无关 · 判别预测 + 生成融合 | 多阶段复合模型（云端 GPU 级） | 预测保真损失 + 生成修复损失 + `MR-STFT` 协同（详见第 6 章） | 非因果/大块离线多退化修复 | 野生多退化语料提纯、极端混杂退化盲测 |

---

<a name="sec-3-4"></a>

## 3.4 双路声学回声消除（AEC）全链路：PBFDAF、WebRTC AEC3 与神经混合 AEC

单通道语音增强无论多强，面对设备自己播放的扬声器声音都会彻底失明——从单通道麦克风看来，扬声器播出的助理语音本身就是高保真清晰人声，单通道 SE 只会把它洗得更亮然后送回大模型触发无限自打断。要切除自身回声，必须引入远端播放参考信号 $x[n]$，构建**双路声学回声消除（Acoustic Echo Cancellation, AEC）**链路。

<a name="sec-3-4-1"></a>

### 3.4.1 回声物理回路、ERLE 口径与 PBFDAF（50% Overlap-Save）零跳步推导

扬声器播放的远端数字参考信号 $x[n]$ 经数模转换、功放、喇叭非线性失真与房间脉冲响应（RIR）$h[n]$（长 $L$ 采样，典型 `64～256 ms`）耦合进本地麦克风，叠加近端说话人语音 $s_{\mathrm{near}}[n]$ 与环境底噪 $v[n]$，构成麦克风观测：

$$
d[n] = \underbrace{(h * x)[n]}_{y_{\mathrm{echo}}[n]} + \underbrace{f_{\mathrm{nl}}(x[n])}_{y_{\mathrm{nl}}[n]} + s_{\mathrm{near}}[n] + v[n]
\tag{3-15}
$$

> **符号速译**：$x[n]$ 为远端扬声器播放参考信号；$h[n]$ 为房间冲激响应（RIR），其与 $x[n]$ 的线性卷积记作线性回声 $y_{\mathrm{echo}}[n]$；$f_{\mathrm{nl}}(x[n]) = y_{\mathrm{nl}}[n]$ 为功放饱和与外壳谐振引入的非线性回声；$s_{\mathrm{near}}[n]$ 为近端目标说话人语音；$v[n]$ 为本地环境加性噪声。

衡量线性与神经回声消除能力的首要物理指标是**回声返回损耗增强（Echo Return Loss Enhancement, ERLE）**，在仅远端发声（单讲）或拥有真值回声参考的受控评测下定义为输入回声功率与残余回声功率之比的分贝值：

$$
\mathrm{ERLE}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{\mathbb{E}\!\left[y_{\mathrm{echo}}^2[n]\right]}{\mathbb{E}\!\left[(y_{\mathrm{echo}}[n] - \hat{y}[n])^2\right]}\right)
\tag{3-16}
$$

> **符号速译与评测红线**：$y_{\mathrm{echo}}[n]$ 为麦克风拾取的真实回声分量，$\hat{y}[n]$ 为 AEC 滤波器输出的回声估计值，分母为其残余误差功率。当近端说话人同时开口——即**双讲（Double-Talk）**——时，麦克风误差 $e[n] = d[n] - \hat{y}[n]$ 中包含必须完好保真的近端人声 $s_{\mathrm{near}}[n]$，此时绝不可用 $\mathbb{E}[d^2]/\mathbb{E}[e^2]$ 冒充 ERLE，必须用真值回声残差测 ERLE，并同步评估近端保真指标（PESQ / 词错率，详见第 49 章）防止“把回声和近端用户一起抹静音”的假高分。

![图150 声学回声消除物理回路与未来发声活动预测示意图](../figures/fig150_concept_aec_loop_vap_heatmap.png)

*图 150 左栏标明了远端参考信号 $x[n]$ 经扬声器与房间冲激响应耦合进入麦克风的声学回路，以及自适应 AEC 并行抵消回声的闭环拓扑；右栏示意了将在第 36 章系统展开的连续双流发声预测（VAP，详见第 36 章）。*

若直接在时域运行长 $L = 2{,}048$ 抽头（`128 ms @ 16 kHz`）的归一化最小均方（NLMS）滤波器，每采样点需 $2L$ 次乘加，不仅算力高昂，而且语音高度相关的谱特征会让时域梯度收敛极慢；而若一次性做整段 $2L$ 点频域分块自适应滤波（FDAF），又会带来高达 `128 ms` 的块等待延迟。**分块频域自适应滤波（Partitioned-Block Frequency-Domain Adaptive Filter, PBFDAF）** 完美化解了长尾长与低延迟的矛盾：将总长 $L = P B$ 的滤波器切成 $P$ 个短分区（如 WebRTC AEC3 取块长 $B = 64$ 样本 = `4 ms`，分区数 $P = 12$ 覆盖 `48 ms` 直达与早期反射，或扩展至 `128～256 ms` 尾长），每到达 $B$ 个新采样点便利用 **50% Overlap-Save（OLS）** 在 $2B$ 点 FFT 频域完成严格等价的线性卷积与梯度更新！

逐行写出 PBFDAF 第 $m$ 块（时间索引覆盖 $mB \dots mB+B-1$）的五步核心公式：

**Step 1 · 50% 重叠输入块拼接与频域延迟线**：将上一块 $\mathbf{x}_{m-1}$ 与当前新块 $\mathbf{x}_m$ 拼接为长 $2B$ 的缓冲向量，经 $2B$ 点 FFT 推入长 $P$ 的频域延迟线：

$$
\mathbf{X}_m = \mathrm{FFT}_{2B}\!\left(\begin{bmatrix} \mathbf{x}_{m-1} \\ \mathbf{x}_m \end{bmatrix}\right) \in \mathbb{C}^{2B}, \qquad
\mathcal{B}_{\mathrm{delay}}[m] = \{\mathbf{X}_{m},\; \mathbf{X}_{m-1},\; \dots,\; \mathbf{X}_{m-P+1}\}
\tag{3-17}
$$

> **符号速译**：$\mathbf{x}_m \in \mathbb{R}^B$ 为第 $m$ 帧远端参考采样块；$\mathbf{X}_m \in \mathbb{C}^{2B}$ 为 50% 重叠输入窗的 $2B$ 点频谱；$\mathcal{B}_{\mathrm{delay}}[m]$ 为缓存最近 $P$ 个历史输入频谱的频域延迟线。

**Step 2 · 多分区频域复数乘累加与 OLS 截取后半段**：各分区权重 $\mathbf{H}_p \in \mathbb{C}^{2B}$ 均为“前 $B$ 点有效时域脉冲响应 + 后 $B$ 点补零”的 $2B$ 点 FFT。频域逐点相乘累加后做逆 FFT，由循环卷积定理，前 $B$ 点混叠作废，**精确保留后半段 $[B : 2B)$** 即可得到无混叠线性卷积回声估计 $\hat{\mathbf{y}}_m$：

$$
\hat{\mathbf{y}}_m = \left[\mathrm{IFFT}_{2B}\!\left(\sum_{p=0}^{P-1} \mathbf{H}_p[m] \odot \mathbf{X}_{m-p}\right)\right]_{B\,:\,2B}, \qquad
\mathbf{e}_m = \mathbf{d}_m - \hat{\mathbf{y}}_m
\tag{3-18}
$$

> **符号速译**：$\mathbf{H}_p[m]$ 为第 $p$ 分区在块 $m$ 的频域权重向量；$\odot$ 为逐频点复数乘法；下标 $B:2B$ 表示严格截取 $2B$ 点逆变换结果的后半段；$\mathbf{d}_m$ 与 $\mathbf{e}_m$ 分别为当前麦克风采样块与残余误差块。

**Step 3 · 误差前补零、频域 NLMS 归一化与强制梯度约束（Gradient Constraint）**：将长 $B$ 的残余误差 $\mathbf{e}_m$ **前补 $B$ 个零**做 $2B$ 点 FFT 得到 $\mathbf{E}_m = \mathrm{FFT}_{2B}([\mathbf{0}_B;\, \mathbf{e}_m])$；用跨分区平滑功率谱 $P_x[k, m] = \beta P_x[k, m-1] + (1-\beta)\sum_{p=0}^{P-1}\lvert X_{m-p}[k] \rvert^2$ 逐频点归一化步长，求各分区共轭梯度并**强制回到时域将后半段 $[B : 2B)$ 置零再转回频域**，杜绝圆周卷积混叠污染权重：

$$
\mathbf{G}_p^{\mathrm{raw}}[m] = \frac{\mu\,\mathbf{X}_{m-p}^* \odot \mathbf{E}_m}{\mathbf{P}_x[m] + \varepsilon}, \qquad
\mathbf{H}_p[m+1] = \mathbf{H}_p[m] + \mathrm{FFT}_{2B}\!\left(\begin{bmatrix} \left[\mathrm{IFFT}_{2B}(\mathbf{G}_p^{\mathrm{raw}}[m])\right]_{0\,:\,B} \\ \mathbf{0}_B \end{bmatrix}\right)
\tag{3-19}
$$

> **符号速译**：$\mu \in (0, 1]$ 为频域 NLMS 归一化步长；$\mathbf{X}_{m-p}^*$ 为延迟线频谱的复共轭；$\mathbf{P}_x[m]$ 为跨分区平滑功率谱估计；$\varepsilon > 0$ 为防除零正则项；下标 $0:B$ 与后补 $\mathbf{0}_B$ 构成因果梯度投影算子。

> **反例警示（省略梯度约束的后果）**：有些工程实现为了省掉每个分区额外的一次 `IFFT + FFT` 而直接用 $\mathbf{G}_p^{\mathrm{raw}}$ 更新 $\mathbf{H}_p$（称作无约束 U-PBFDAF）。虽然在白噪声输入下仍能缓慢收敛，但一旦权重时域后半段 $[B : 2B)$ 积累非零拖尾，式 `(3-18)` 的 OLS 线性卷积精确性被彻底打破，在强相关性语音信号下不仅稳态 ERLE 大幅劣化，还极易出现频域混叠发散！在随仓核 [`codes/kernels/g26_pbfdaf_aec_dtd.py`](../codes/kernels/g26_pbfdaf_aec_dtd.py) 中，带梯度约束的 `overlap_save_linear_conv` 与时域 `np.convolve` 实测最大误差精确低至 **`7.49 × 10^{-16}`**（双精度机器零误差）。

**PBFDAF $P=2$ 分区、$B=2$（$2B=4$ 点 FFT）极小手算玩具例**：设 4 抽头房间冲激响应 $\mathbf{h} = [1,\; 0.5,\; 0.25,\; -0.5]$，按 $B=2$ 拆成两分区 $\mathbf{h}_0 = [1,\; 0.5]$ 与 $\mathbf{h}_1 = [0.25,\; -0.5]$；远端输入三块 $\mathbf{x}_0 = [2,\; 0],\; \mathbf{x}_1 = [4,\; 2],\; \mathbf{x}_2 = [0,\; 2]$（全序列 $\mathbf{x} = [2,0,4,2,0,2]$）。

先在时域直接手算第 $m=2$ 块（索引 `4, 5`）的真实线性卷积：

- $y[4] = 1\cdot x[4] + 0.5\cdot x[3] + 0.25\cdot x[2] + (-0.5)\cdot x[1] = 1(0) + 0.5(2) + 0.25(4) - 0.5(0) = \mathbf{2.0}$；
- $y[5] = 1\cdot x[5] + 0.5\cdot x[4] + 0.25\cdot x[3] + (-0.5)\cdot x[2] = 1(2) + 0.5(0) + 0.25(2) - 0.5(4) = \mathbf{0.5}$。

现按式 `(3-17)`～`(3-18)` 在 $2B=4$ 点频域一步核验（4 点 DFT 旋转因子为 $1, -\mathrm{j}, -1, +\mathrm{j}$）：

1. **分区权重后补零求 4 点 FFT**：$\mathbf{H}_0 = \mathrm{FFT}([1, 0.5, 0, 0]) = [1.5,\; 1-0.5\mathrm{j},\; 0.5,\; 1+0.5\mathrm{j}]$；$\mathbf{H}_1 = \mathrm{FFT}([0.25, -0.5, 0, 0]) = [-0.25,\; 0.25+0.5\mathrm{j},\; 0.75,\; 0.25-0.5\mathrm{j}]$。
2. **50% 重叠输入块求 4 点 FFT**：$\mathbf{X}_{m=2} = \mathrm{FFT}([4, 2, 0, 2]) = [8,\; 4,\; 0,\; 4]$；$\mathbf{X}_{m=1} = \mathrm{FFT}([2, 0, 4, 2]) = [8,\; -2+2\mathrm{j},\; 4,\; -2-2\mathrm{j}]$。
3. **逐频点复数乘累加 $\mathbf{Y} = \mathbf{H}_0 \odot \mathbf{X}_2 + \mathbf{H}_1 \odot \mathbf{X}_1$**：
    - $k=0$：$1.5(8) + (-0.25)(8) = 12 - 2 = \mathbf{10}$；
    - $k=1$：$(1-0.5\mathrm{j})(4) + (0.25+0.5\mathrm{j})(-2+2\mathrm{j}) = (4-2\mathrm{j}) + (-1.5-0.5\mathrm{j}) = \mathbf{2.5 - 2.5\mathrm{j}}$；
    - $k=2$：$0.5(0) + 0.75(4) = \mathbf{3}$；$k=3$（共轭对称）：$\mathbf{2.5 + 2.5\mathrm{j}}$。
4. **4 点逆 FFT 并截取后半段**：$\mathrm{IFFT}([10,\; 2.5-2.5\mathrm{j},\; 3,\; 2.5+2.5\mathrm{j}]) = [\underline{4.5,\; 3.0},\; \mathbf{2.0,\; 0.5}]$。丢弃混叠前半段 `[4.5, 3.0]`，保留后半段 **`[2.0, 0.5]`**，与时域线性卷积分毫不差。

<a name="sec-3-4-2"></a>

### 3.4.2 WebRTC AEC3 工业级五级流水线与 Main/Shadow 双滤波自愈机制

拥有了 PBFDAF 内核，离能扛住真实客厅与会议室的工业回声消除还差四道关键工程护城河。Chrome、Zoom 与全球数十亿端侧通话共同验证的 **WebRTC AEC3**，将线性自适应滤波、双讲保护、非线性残余抑制与舒适噪声组织为一套严丝合缝的**五级流水线**（见下方 Mermaid 流程图）：

```mermaid
flowchart LR
    Far["远端参考 x(n)"] --> Delay["1. 线性延迟估计器：Matched-Filter / GCC-PHAT"]
    Mic["麦克风混合 d(n)"] --> Delay
    Delay -->|"对齐参考 x_aligned"| Main["2a. Main PBFDAF：保守步长 mu_main + DTD 保护"]
    Delay -->|"对齐参考 x_aligned"| Shadow["2b. Shadow PBFDAF：激进步长 mu_shadow 永不冻结"]
    Mic --> Main
    Mic --> Shadow
    Shadow -->|"误差竞争 e_shadow < rho * e_main；原子覆盖 H_main := H_shadow"| Main
    Main -->|"残余误差 e_main 与回声估计 y_hat"| ResEst["3. 残余回声功率估计：线性尾长 + 非线性泄露方差"]
    ResEst --> NLP["4. 非线性后置抑制 NLP：谱相干 Wiener 掩蔽 G(t,k)"]
    NLP --> CNG["5. 舒适噪声生成 CNG：补齐 sqrt(1 - G^2) 避免死寂抽吸"]
    CNG --> Out["洁净近端输出 y_aec(n)：进入 A/B 双路分叉"]
```

逐级剖析这五道关卡的物理与数学逻辑：

1. **线性延迟估计器（Delay Estimator）**：操作系统音频缓冲抖动、蓝牙路由与硬件 DSP 管道常使远端播放与麦克风拾音之间出现 `20～350 ms` 的未知固定加随机时延，远超 PBFDAF 自身的尾长窗口。AEC3 在最前端以多组下采样匹配滤波器（或广义互相关相位变换 GCC-PHAT，见 `g26.aec3_delay_estimator_gcc`）持续锁定粗声学时延并缓冲对齐参考流，确保脉冲响应主峰始终落在 PBFDAF 的前几个分区内（`g26` 实测真实延迟 `45` 样本时，GCC-PHAT 精准检出 `45` 样本，峰均比高达 `197.73`）。
2. **Main Filter + Shadow Filter 双滤波器架构（破解 Geigel DTD 永久锁死！）**：为什么经典单滤波器配合 **Geigel 双讲检测（DTD）** 在真实房间里屡屡失灵？传统 Geigel DTD 用经验门限 $\max\lvert d_m \rvert / \max_{0 \le i < L}\lvert x_{n-i} \rvert > \theta_{\mathrm{dtd}}$ 判断近端是否开口双讲：一旦判定双讲，就立刻冻结滤波器权重防止近端人声把权重带偏。在固定 RIR 的双讲测试中这招极有效——`g26.run_demo()` 实测显示，双讲期关闭 DTD 时权重瞬间发散、`ERLE` 崩塌至 **`-25.99 dB`**，而开启 Geigel DTD 后稳稳守住 **`+36.55 dB`**（净收益 `62.54 dB`）！
   **但 Geigel DTD 藏着一条致命死穴**：假如用户正在通话时顺手挪动了音箱、转动了笔记本盖子或起身走过麦克风前，房间冲激响应（RIR）发生**阶跃突变**，新回声与旧权重完全失配，残余误差 $e[n]$ 和麦克风峰值比瞬间越过门限。此时单滤波 Geigel DTD 会把“RIR 突变导致的大误差”误判成“用户一直在双讲”，于是**把旧的错误权重彻底冻死，从此永久放行刺耳回声**！
   WebRTC AEC3 用 **Main + Shadow 双滤波竞争切换**彻底终结了这一死锁：**Main 滤波器**步长保守（如 $\mu_{\mathrm{main}}=0.35$）且受 DTD 保护，对外输出平稳低失真的主误差 $e_{\mathrm{main}}$；**Shadow 滤波器**步长激进（如 $\mu_{\mathrm{shadow}}=0.75$）且**绝不受 Geigel DTD 冻结**，时刻紧跟声学路径。系统持续比较两者的平滑块能量 $E_{\mathrm{shadow}}$ 与 $E_{\mathrm{main}}$：一旦在远端发声期连续若干块满足 $E_{\mathrm{shadow}} < \rho E_{\mathrm{main}}$（如 $\rho = 0.75$）且确实抵消了麦克风能量，说明 Shadow 已经率先适应了新 RIR，于是立刻**原子复制** $\mathbf{H}_{\mathrm{main}} \leftarrow \mathbf{H}_{\mathrm{shadow}}$ 完成瞬间自愈；反之，若在真双讲期间 Shadow 因不冻结而发散（$E_{\mathrm{shadow}} > 2.5 E_{\mathrm{main}}$），则反手用稳健的 Main 重置 Shadow！在 `g26.aec3_main_shadow_run` 的 RIR 突变实测（`0.5 s` 处冲激响应路径跳变并反相）中，单滤波 Geigel DTD 因持续误冻（冻结 `246` 块）导致突变后稳态 `ERLE` 惨跌至 **`-0.68 dB`**（完全失效），而同条件下的 AEC3 Main/Shadow 触发快速竞争接管，突变后 `ERLE` 迅速飙回 **`39.83 dB`**！
3. **残余回声估计与第 4 级非线性后置抑制（NLP）**：即使线性滤波器完美收敛，功放削波、塑料腔体谐振与超出尾长的漫反射混响仍会漏出 `-15～-10 dB` 的残余回声。AEC3 依据残余误差 $e$ 与线性回声估计 $\hat{y}$ 的频域平方相干度 $\gamma_{e\hat{y}}^2[k,\ell] = \lvert S_{e\hat{y}} \rvert^2 / (S_{ee} S_{\hat{y}\hat{y}})$ 构造维纳后置抑制掩蔽（见 `g26.aec3_nlp_wiener_cng`）：相关成分按过减系数 $\alpha_{\mathrm{nlp}}$ 强压，而与远端不相关的近端语音相干度趋近 `0`，得以近似无损通行。
4. **第 5 级舒适噪声生成（CNG）**：当 NLP 把纯远端单讲段的残余回声狠压至极低增益 $G_{\mathrm{nlp}} \ll 1$ 时，连带背景空调声也被压成绝对死寂的零电平，一旦近端开口底噪又突然冒出，产生令听者极度不适的“声音抽吸感（Noise Pumping）”。CNG 按残余衰减幅度补回一段与房间底噪谱包络匹配的微弱平稳白/粉红噪声，公式如下：

$$
G_{\mathrm{nlp}}[k,\ell] = \mathrm{clip}\!\left(1 - \alpha_{\mathrm{nlp}}\,\gamma_{e\hat{y}}^2[k,\ell],\; G_{\min},\; 1\right), \qquad
Y_{\mathrm{aec}}[k,\ell] = G_{\mathrm{nlp}}[k,\ell]\, E[k,\ell] + \sqrt{1 - G_{\mathrm{nlp}}^2[k,\ell]}\, N_{\mathrm{cng}}[k,\ell]
\tag{3-20}
$$

> **符号速译**：$\gamma_{e\hat{y}}^2[k,\ell] \in [0, 1]$ 为线性残余误差 $e$ 与回声估计 $\hat{y}$ 之间的频域平方相干度；$\alpha_{\mathrm{nlp}} \ge 1$ 为后置过抑制系数；$G_{\min}$ 为最小增益下限；$E[k,\ell]$ 为线性残余误差谱；$N_{\mathrm{cng}}[k,\ell]$ 为匹配房间底噪谱包络的舒适噪声谱。

> **端侧采播两大隐形杀手——蓝牙免提窄带降级陷阱（Bluetooth HFP）与 SRO 失锁**：在把上述算法落到真实手机、耳机与浏览器上时，有两处硬件链路坑最易摧毁全部努力。其一是**蓝牙免提窄带降级陷阱（Bluetooth HFP）**：普通蓝牙耳机播放音乐走高音质 `A2DP`（`44.1/48 kHz` 立体声），但只要网页或应用一申请打开蓝牙麦克风进行双工通话，操作系统便强制切换至 `HFP` 协议，采样率骤降为 `8 kHz`（CVSD，奈奎斯特上限仅 `4 kHz`）或 `16 kHz`（mSBC，上限 `8 kHz`），造成高频清擦音一刀切死、回声参考链路不同步（见图 `3-SVG-AEC`）。其二是**采播时钟漂移（SRO）**：独立 USB 麦克风与蓝牙音箱晶振只要存在数十 `ppm` 的微差，线性 AEC 滤波器的相位就会每秒滑移数个采样点，导致原本收敛的回声周期性反弹回灌。

![图 3-SVG-AEC 端侧浏览器与蓝牙链路 AEC 及采播时序排坑对照](../figures/svg/svg_ch10_browser_aec_pitfalls.svg)

*图 3-SVG-AEC 总结了浏览器与蓝牙 HFP 链路中常见的硬件 AEC 误关、参考通道错位、采样率窄带回落与 SRO 时钟失锁排坑清单，上生产前务必对端侧采集驱动执行实机环回校验。*

**物理退化与 SRO 失锁实录参照（`real_bench` 组 `rb_t8`，全组共享导出增益 `0.794476`；试听前请调低音量）**：

| 试听样本（共享增益 `0.794476`） | 时长 | 在线试听控件 | 物理退化条件与聆听诊断要点 |
|---|---:|---|---|
| 近讲干净基准 (`rb_t8_01`) | `4.20 s` | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t8_01.ogg"></audio> | 无混响无回声，齿擦音锐利，作全组基准参照 |
| 会议室中度混响 (`rb_t8_02`) | `4.55 s` | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t8_02.ogg"></audio> | `RT60=0.50 s, DRR=+3 dB`，尾音轻扩散，可懂度尚佳 |
| 远场强混响 (`rb_t8_03`) | `4.75 s` | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t8_03.ogg"></audio> | `RT60=1.10 s, DRR=-3 dB`，反射压过直达声，音节粘连 |
| 真实双讲回声麦克风实录 (`rb_t8_04`) | `15.00 s` | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t8_04.ogg"></audio> | Microsoft AEC-Challenge 真实房间外放双讲麦克风实录（节选 `15 s`），远端回声与近端叠撞，无 AEC 时必触发自打断 |
| Align-CRUSE 神经 AEC 输出 (`rb_t8_05`) | `15.00 s` | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t8_05.ogg"></audio> | 同源双讲实录经 Align-CRUSE 神经 AEC 消除后输出（节选 `15 s`），远端回声被干净压制且近端语流连贯自然 |
| `62.5 ppm` SRO 失锁 (`rb_t8_06`) | `4.51 s` | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t8_06.ogg"></audio> | 采播晶振微差令线性滤波器相位滑移，回声周期性反弹 |

<a name="sec-3-4-3"></a>

### 3.4.3 神经混合 AEC：Align-CRUSE、DeepVQE 与双讲保真折中

虽然 WebRTC AEC3 的线性加 NLP 架构在单讲下极为稳健，但在**高响度手机外放非线性削波**与**激烈双讲**重叠瞬间，传统谱相干 NLP 仍会在“漏回声”与“削掉近端半个字”之间左右为难。现代神经混合 AEC 因此把线性自适应滤波（或隐式神经时间对齐）与复数深度神经网络紧密结合，形成了两条工业主力路线：

**1. DTLN-aec（`arXiv:2010.14337`）→ Align-CRUSE（`arXiv:2208.11308`）——隐式交叉注意力时间对齐**：早期 `DTLN-aec` 直接把麦克风谱与远端参考谱在通道维硬拼送入双段 LSTM，一旦操作系统播放缓冲抖动超过几十毫秒就会因时序错位而大幅失效。**Align-CRUSE**（见下方论文原图 `PF-V4-053`）在因果卷积循环 U-Net（CRUSE）的编码器瓶颈层内建了一套**隐式交叉注意力时间对齐模块（Cross-Attention Alignment，关于查询-键-值注意力计算机制详见第 5 章）**：以当前麦克风编码特征作查询（Query），去扫描过去若干帧（如覆盖 `200～400 ms` 缓冲抖动窗口）的远端参考编码特征键（Key），自动产出软时间对齐权重并加权聚合参考值（Value），再拼入解码器预测复数抑制掩码。该设计无需外置易错的显式延迟估计器，在动态抖动与强非线性失真下双讲表现大幅领先传统方法。

![图 3-PF-V4-053 Align-CRUSE 隐式交叉注意力对齐神经回声消除架构原图](../figures/papers/v4_pool/PF-V4-053_align_cruse.png)

*图 3-PF-V4-053 采编自原论文（`arXiv:2208.11308`）。左侧双编码器分别提取麦克风与远端参考的因果时频特征，中段交叉注意力模块在无需显式外部时延估计器的前提下自动完成动态时延对齐，右侧解码器结合对称跳跃连接输出复数近端语音估计。*

**2. DeepVQE（Indenbom et al., `arXiv:2306.03177`）与 Align-ULCNet（`arXiv:2410.13620`）——AEC + 降噪 + 去混响联合统一低延迟架构**：传统语音会议前端把线性 AEC、单通道降噪（ANS）、去混响与自动增益控制（AGC）串成四级黑盒，每一级都引入独立 STFT/ISTFT 帧延迟且误差级联放大。**DeepVQE**（微软工业实时语音质量增强主力，见下方论文原图 `PF-V4-054`）把三项任务融进同一套低延迟因果网络：先对麦克风与远端参考做子带编码，通过轻量化**逐频带交叉注意力对齐块**完成帧级回声对齐，随后经因果残差卷积与循环层直接预测多帧复数深度滤波系数（类似 DeepFilterNet 思想），单次前向同步剥离线性/非线性回声、背景噪声与室内混响，总算法延迟压至 `20 ms`（`10 ms` 步移），实时因子远低于单核 CPU 实时线。而超轻量的 **Align-ULCNet** 则以显式帧级互相关对齐配双阶段超低复杂度复数网络，把同类能力进一步下沉到极致受限的端侧芯片。

![图 3-PF-V4-054 DeepVQE 工业级低延迟联合降噪、去混响与回声消除架构原图](../figures/papers/v4_pool/PF-V4-054_deepvqe.png)

*图 3-PF-V4-054 采编自原论文（Indenbom et al., `arXiv:2306.03177`）。架构以双编码分支接收麦克风与远端参考信号，经轻量化跨帧对齐块与瓶颈时序循环模块融合，在解码端输出复数滤波系数，一站式完成 AEC、降噪（ANS）与去混响，避免多级级联延迟叠加。*

下表总结经典 AEC3 与主流神经混合 AEC 在对齐机理、训练损失以及**双讲（Double-Talk）ERLE vs 近端保真（PESQ / 词错率）折中**上的工程边界：

| AEC 架构与出处 | 时延对齐与建模机制 | 典型训练损失 | 远端单讲 ERLE | 双讲近端保真（PESQ / WER）折中 | 工程适用边界 |
|---|---|---|---|---|---|
| **WebRTC AEC3**（经典工业基线） | Matched-Filter 时延 + Main/Shadow 双 PBFDAF + 相干 NLP + CNG | 无需训练（纯在线自适应统计） | 极高（线性路径 `25～40 dB`） | 线性段保真极佳；强非线性削波双讲时 NLP 易轻度吞噬近端弱音 | 零 NPU 依赖、跨平台必选第一级线性底座 |
| **DTLN-aec**（`2010.14337`） | 频域幅度掩码 + 时域可学核双段 LSTM | 时域 SNR / SI-SNR 联合损失 | 中高（能消非线性回声） | 小时延双讲自然；参考漂移 `> 50 ms` 时退化明显 | 需前置粗对齐的轻量嵌入式场景 |
| **Align-CRUSE**（`2208.11308`） | 瓶颈层隐式交叉注意力软对齐 + 因果复数 U-Net | 压缩复谱 MSE + 幅度 MSE + 双讲加权保护损失 | 高（强非线性与抖动稳健） | 双讲保真显著优于纯 NLP；需合理设双讲样本权重防过抑 | 蓝牙/软件驱动缓冲抖动大的实时通讯 |
| **DeepVQE**（`2306.03177`） | 轻量化帧级对齐 + 因果残差复数深度滤波统一引擎 | 压缩复谱 + 幅度 + 感知/一致性多任务损失（AEC+ANS+去混响） | 极高（兼去混响与底噪） | 在 `20 ms` 延迟下平衡高 ERLE 与高近端语音自然度 | 桌面/云端会议、全双工 Voice Agent 统一前端 |
| **Align-ULCNet**（`2410.13620`） | 显式互相关对齐 + 超低复杂度双阶段复数网络 | 压缩复谱与幅度联合损失 | 高 | 极低 MACs 下保住双讲清辅音；强 SRO 仍需前置重采样 | 算力严苛的端侧音箱与移动 App |

**实盘真声听诊组 4（ICASSP AEC Challenge 真实双讲三联实录，组 `v4_g02_aec_cruse`，共享增益 `1.0`，前 `30 s`；试听前请调低音量）**：

| 试听样本（共享增益 `1.0`） | 时长 / RMS | 在线试听控件 | 多角度听辨诊断要点 |
|---|---:|---|---|
| 远端环回参考 (`v4_02_aec_far_lpb`) | `30.01 s` / `-32.51 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_aec_far_lpb.ogg"></audio> | 扬声器实际播放的远端声音参考流（即 AEC 必须彻底抹掉的信号） |
| 麦克风双讲实录 (`v4_02_aec_doubletalk_mic`) | `30.01 s` / `-20.76 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_aec_doubletalk_mic.ogg"></audio> | 远端强回声与近端说话人剧烈重叠双讲，仔细听辨两路人声叠撞瞬间 |
| Align-CRUSE 输出 (`v4_02_aec_cruse_enh`) | `30.01 s` / `-22.84 dBFS` | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_aec_cruse_enh.ogg"></audio> | 远端回声被干净切除的同时，近端双讲语流保持连续完整、无明显抽吸断字 |

> **交互实测与可听反例**：展开下方 **Lab 4** 交互实验室，在 `VAD / AEC` 标签页观察 AEC 回声消除链路如何影响全双工交互预算（关于实验室内的 VAD 端点等待滑块与双工打断策略，将在[第 4 章](04_front-end-kws-vad-eou.md)与第 35 章深入剖析，详见第 4 章）；同时在终端运行 `.venv/bin/python scripts/omni_lab.py toy 11`（`--break over_se` 与 `--break comb_2ms`）亲耳对比过度降噪空洞感与 `2 ms` 声学反射梳状滤波桶音。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1&amp;tab=vad_aec" data-sim-title="Lab 4 · 端到端语音交互延迟拆解、AEC 回声与前端门控实验室">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 4 前端门控与全双工延迟实验室——AEC 回声链路、噪声环境与级联/双工预算对比
      <span class="sim-embed-sub">按需加载 · 切换嘈杂咖啡馆开关与前端链路预设，量化拆解声学前端延迟对整机首包响应时间的影响</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互实验室</button>
      <a href="../assets/readme/lab/lab04_duplex_latency_bargein.html?tab=vad_aec" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-3-5"></a>

## 3.5 失效边界总账、SE/AEC 选型矩阵、向第 4 章交接与配套习题

<a name="sec-3-5-1"></a>

### 3.5.1 本章核心机制失效边界总账

下表汇总本章在线噪声跟踪、因果流式增强、SE-ASR 防失配与双路 AEC 的六条硬失效红线，每一条都可直接用仓内零 GPU 核或实录音频复现证伪。

| 前端核心模块 | 一句话可证伪失效边界 | 工程排查与补救措施 |
|---|---|---|
| **固定噪声底与过减谱减** | $\alpha_{\mathrm{os}}=3.0, \beta_{\mathrm{fl}}=0$ 时纯噪区残余谱峰度飙至 `150.36` 产生刺耳音乐噪声；静态底噪在非稳态场景立刻失配 | 改用 MCRA 在线噪声跟踪 + DD-Wiener（$\alpha_{\mathrm{dd}} \in [0.92, 0.95]$ 防 1 帧过重尾拖）或低频复数滤波 |
| **盲目单路强神经降噪** | 把强降噪直连 ASR/全模态编码器会因非线性处理伪影（低 SAR）推高词错率，并抹除警笛/哭笑等全模态声景 | 强制执行 **AEC 后双路分叉**：A 路直通或轻度 OA 回混（$\omega_{\mathrm{oa}} \in [0.2, 0.3]$），B 路强净化专供端侧门控 |
| **低信噪比纯生成式 SE** | 输入信噪比跌破 `0 dB` 时，纯生成式增强易在缺失频段凭空编造流畅但错词的音素幻觉，且整句 ODE 延迟过高 | 实时场景坚守因果判别/复数滤波；离线多退化场景采用 GAP-URGENet 式判别-生成融合并考核下游 WER（详见第 49 章） |
| **无梯度约束的 PBFDAF** | 省略式 `(3-19)` 的时域后半段置零投影会破坏 50% OLS 线性卷积精确性，强相关语音下诱发圆周混叠与 ERLE 跌落 | 严格执行每分区后半段置零约束（`G26` 验证误差 `< 10^{-15}`），并用 GCC-PHAT 粗对齐保障大时延同步 |
| **单滤波器 + Geigel DTD** | 房间脉冲响应（RIR）突发改变时，Geigel 比值误判为持续双讲将旧权重永久冻死（`G26` 实测 `ERLE` 跌至 `-0.68 dB`） | 升级 WebRTC AEC3 **Main + Shadow 双滤波竞争接管**（同条件实测恢复至 `39.83 dB`），再级联神经残余抑制 |
| **无 SRO 对齐与蓝牙 HFP 陷阱** | `62.5 ppm` 采播时钟漂移令线性 AEC 周期性失锁反弹；开启蓝牙麦强制切入 HFP `8 kHz` 会切死高频清擦音 | 前端先做 SRO 自适应重采样，并在客户端监控音频路由协议与硬件 AEC 状态防静默回落 |

<a name="sec-3-5-2"></a>

### 3.5.2 四类典型业务场景 SE + AEC 选型矩阵与向第 4 章交接

| 业务场景 | 声学回声消除（AEC）配置 | 语音增强（SE）与 A/B 双路分叉策略 | 算力与算法延迟预算 |
|---|---|---|---|
| **全模态实时 Voice Agent（手机 / 网页）** | 硬件/WebRTC AEC3 + 轻神经残余抑制（Align-ULCNet / DeepVQE） | **A 路直通**（$\eta_{\mathrm{wet}}=0$）进全模态编码器；**B 路**经 DeepFilterNet3 / GTCRN 供下章门控 | 前端总延迟 `20～40 ms`，单核 CPU 实时 |
| **智能音箱 / 车载远场常开设备** | 多麦阵列先波束成形（详见第 61 章）+ SRO 同步 + AEC3 + Align-CRUSE | **A 路轻混湿**（$\omega_{\mathrm{oa}} \approx 0.3$）保车外警笛与清晰度；**B 路**强抑噪送端侧唤醒 | 端侧 DSP/小核常驻，严格控制 `< 40 ms` |
| **超低功耗耳机 / 可穿戴 MCU** | 单核轻量 PBFDAF（短尾长 `32～48 ms`）+ 相干 NLP | 严格零前瞻 **GTCRN**（`48.2 K` 参）或 **RNNoise**（`85 K` 参） | 内存 `< 200 KiB`，`RTF < 0.05`，延迟 `20～32 ms` |
| **离线会议 / 播客 / 野生语料提纯** | 无需实时 AEC（纯录制文件） | 噪声平稳用 **MP-SENet / ZipEnhancer**；多退化混杂用 **GAP-URGENet** 并做双轨保留 | 离线 GPU 吞吐优先，免受因果延迟约束 |

> **接力棒 → 卷一第 4 章**：走到本章出口，原始麦克风声波已经完成了时钟对齐、线性与神经回声消除以及 A/B 双路隔离——A 路完好保留了全模态环境声景与自然清辅音，B 路则吐出了高信噪比、低音乐噪声的纯净人声流。接下来，系统必须回答端侧常驻交互的另外三个生死问题：**什么时候该唤醒？用户哪一毫秒开口？他是在句中喘气思考，还是真的说完了？** 请无缝进入[第 4 章 · 前端门控（下）：端侧关键词唤醒（KWS）、工业声学 VAD 与多级语义端点检测（EOU/sVAD）](04_front-end-kws-vad-eou.md)，接过 B 路净化输出与 A 路 `0.5 s` Pre-roll 环形缓冲，完成前端门控的最后半程闭环。

---

### 本章配套习题题干（E03-01 ～ E03-06）

> 下列 6 道分阶练习紧扣本章在线噪声估计、DD-Wiener、OPD/OA 双路分叉、因果流式 SE 与 PBFDAF/AEC3 核心推导，配套零 GPU 参考核见 [`codes/kernels/g06_spectral_wiener_se.py`](../codes/kernels/g06_spectral_wiener_se.py) 与 [`codes/kernels/g26_pbfdaf_aec_dtd.py`](../codes/kernels/g26_pbfdaf_aec_dtd.py)，并可衔接卷九独立纯题解（上）查阅对应 CLI 复现编号与扩展解析。

- <a id="q-e03-01"></a>**E03-01（★☆☆ · 维纳增益单调性与 DD 先验信噪比尾拖手算）**：依据式 `(3-6)` 手工计算 $\xi \in \{0, 0.25, 1, 3, 9\}$ 时的维纳增益与对应分贝值 $10\log_{10}\xi$；随后设 $\alpha_{\mathrm{dd}} = 0.98$，在语音刚结束（上一帧 $\lvert \hat{S} \rvert^2/\hat{\lambda}_d = 10.0$、当前帧及下一帧 $\gamma = 1.0$）的条件下，复算式 `(3-8)` 在第 1 帧与第 2 帧的增益值，解释为何 $\alpha_{\mathrm{dd}} = 0.98$ 能压平孤立噪峰却引发 1 帧尾拖，并用 `g06_spectral_wiener_se.wiener_gain` 复核。
- <a id="q-e03-02"></a>**E03-02（★★☆ · MCRA 在线噪声跟踪与过减音乐噪声峰度实验）**：沿用 §3.1.2 超参（$\alpha_s=0.70, \alpha_p=0.20, \alpha_d=0.85, \delta=3.0$），将 4 帧观测功率改为“背景底噪阶跃抬升 2 倍后无语音”情形 $\lvert Y \rvert^2 = [1.0, 2.0, 2.0, 2.0]$，逐帧手算 MCRA 噪声估计 $\hat{\lambda}_d$ 能否顺利跟上；随后运行 `g06_spectral_wiener_se.py` 对比过减谱减（$\alpha_{\mathrm{os}}=3.0, \beta_{\mathrm{fl}}=0.0$ vs $\beta_{\mathrm{fl}}=0.02$）与 DD-Wiener 的纯噪区残余谱峰度差异。
- <a id="q-e03-03"></a>**E03-03（★★☆ · OPD 正交分解与 OA 观测回混曲线验证）**：依据式 `(3-11)`，将 §3.2.2 算例中的原始输入噪声能量改为 $\|\mathbf{d}\|_2^2 = 1.0$（输入 SNR `0 dB`），保持 $c_n = 0.2$、处理伪影能量 $\|\mathbf{e}_{\mathrm{artif}}\|_2^2 = 0.16$，重新计算 $\omega_{\mathrm{oa}} \in \{0.0, 0.1, 0.2, 0.3, 0.5\}$ 对应的输出 SNR、SAR 与综合 SDR，指出综合 SDR 最优点如何向更小的回混比例移动，并据此为车载“指令识别 + 救护车警笛提醒”设计 AEC 后 A/B 双路分叉方案。
- <a id="q-e03-04"></a>**E03-04（★★☆ · DeepFilterNet 与 GTCRN 流式张量缓存与延迟核算）**：分别核算 `DeepFilterNet3`（`48 kHz`，`N_fft=960, hop=480`，低频 `k_df=96`，`N_df=5`）在 `l_df=0` 与 `l_df=2` 两种模式下的总算法延迟与低频环形复谱缓存浮点数量，以及 `GTCRN`（`16 kHz`，`N_fft=512, hop=256`，DPGRNN 频率压缩维 `33`、通道 `16`）的严格零前瞻算法延迟与单层时序 GRU 隐态缓存大小。
- <a id="q-e03-05"></a>**E03-05（★★★ · PBFDAF 两分区 50% OLS 频域卷积与梯度约束证明）**：将 §3.4.1 的 $P=2, B=2$ 手算算例中的第 2 分区冲激响应改为 $\mathbf{h}_1 = [0.5,\; 0.25]$，分别用时域直接线性卷积与 4 点 FFT 50% Overlap-Save 计算第 $m=2$ 块输出，确认后半段误差精确为零；随后调用 `g26_pbfdaf_aec_dtd.overlap_save_linear_conv` 验证随机长 256 抽头 RIR 的机器精度误差，并论述省略式 `(3-19)` 后半段置零约束为何破坏线性卷积等价性。
- <a id="q-e03-06"></a>**E03-06（★★★ · WebRTC AEC3 Main/Shadow RIR 突变自愈实测）**：编写 20 行短脚本调用 `codes/kernels/g26_pbfdaf_aec_dtd.py` 中的 `pbfdaf_aec_run` 与 `aec3_main_shadow_run`，在 `1.0 s` 远端白噪激励的中点（`0.5 s`）将房间冲激响应延迟与符号突发跳变，同时开启 `enable_dtd=True`（$\theta_{\mathrm{dtd}}=0.5$）。分别记录突变后 `0.25 s` 窗口内的稳态 ERLE、DTD 冻结块数与 Shadow 原子接管次数，并结合实验结果总结神经混合 AEC（如 Align-CRUSE / DeepVQE）在非线性削波双讲下相对纯 NLP 的增补价值。

---

## 原始资料与延伸阅读

1. **经典噪声跟踪、统计谱增益与 SE-ASR 失配**：Boll, S. F. (1979), *Suppression of Acoustic Noise in Speech Using Spectral Subtraction*, IEEE TASSP; Ephraim, Y. & Malah, D. (1984), *Speech Enhancement Using a Minimum Mean-Square Error Short-Time Spectral Amplitude Estimator*, IEEE TASSP; Martin, R. (2001), *Noise Power Spectral Density Estimation Based on Optimal Smoothing and Minimum Statistics*, IEEE TSAP; Cohen, I. & Berdugo, B. (2002), *Noise Estimation by Minima Controlled Recursive Averaging for Robust Speech Enhancement*, IEEE SPL; Iwamoto, K. et al. (2022), *How Bad Are Artifacts?: Analyzing the Impact of Speech Enhancement Errors on ASR* ([arXiv:2201.06685](https://arxiv.org/abs/2201.06685)); Sato, H. et al. (2024), *Rethinking Processing Distortions: Disentangling the Impact of Speech Enhancement Errors on Speech Recognition Performance* ([arXiv:2404.14860](https://arxiv.org/abs/2404.14860)); Lu, Y.-J. et al. (2022), *ESPnet-SE++: Speech Enhancement for Robust Speech Recognition, Translation, and Understanding* ([arXiv:2207.09514](https://arxiv.org/abs/2207.09514))。
2. **混合信号处理与因果轻量神经增强**：Valin, J.-M. (2018), *A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech Enhancement (RNNoise)* ([arXiv:1709.08243](https://arxiv.org/abs/1709.08243)); Valin, J.-M. et al. (2020), *A Perceptually-Motivated Approach for Low-Complexity, Real-Time Enhancement of Fullband Speech (PercepNet)* ([arXiv:2008.04259](https://arxiv.org/abs/2008.04259)); Schröter, H. et al. (2022/2023), *DeepFilterNet* ([arXiv:2110.05588](https://arxiv.org/abs/2110.05588)), *DeepFilterNet2* ([arXiv:2205.05474](https://arxiv.org/abs/2205.05474)), *DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement* ([arXiv:2305.08227](https://arxiv.org/abs/2305.08227)); Rong, X. et al. (2024), *GTCRN: A Speech Enhancement Model Requiring Ultralow Computational Resources*, ICASSP 2024; Lu, Y.-X. et al. (2023), *MP-SENet: Explicit Estimation of Magnitude and Phase Spectra in Parallel for High-Quality Speech Enhancement* ([arXiv:2305.13686](https://arxiv.org/abs/2305.13686), [arXiv:2308.08926](https://arxiv.org/abs/2308.08926)); *ZipEnhancer: Dual-Path Down-Up Sampling-based Zipformer for Monaural Speech Enhancement* ([arXiv:2501.05183](https://arxiv.org/abs/2501.05183))。
3. **生成式增强与 URGENT 多退化通用修复**：Richter, J. et al. (2023), *Speech Enhancement and Dereverberation with Diffusion-based Generative Models (SGMSE+)* ([arXiv:2208.05830](https://arxiv.org/abs/2208.05830)); *FlowSE: Efficient and High-Quality Speech Enhancement via Flow Matching* ([arXiv:2505.19476](https://arxiv.org/abs/2505.19476), [arXiv:2508.06840](https://arxiv.org/abs/2508.06840)); *MeanFlowSE: One-Step Generative Speech Enhancement via MeanFlow* ([arXiv:2509.23299](https://arxiv.org/abs/2509.23299)); *Interspeech 2025 / ICASSP 2026 URGENT Speech Enhancement Challenge* ([arXiv:2505.23212](https://arxiv.org/abs/2505.23212), [arXiv:2601.13531](https://arxiv.org/abs/2601.13531)); *GAP-URGENet: A Generative-Predictive Fusion Framework for Universal Speech Enhancement* ([arXiv:2604.01832](https://arxiv.org/abs/2604.01832))。
4. **经典与神经混合声学回声消除（AEC）**：Soo, J.-S. & Pang, K. K. (1990), *Multidelay Block Frequency Domain Adaptive Filter*, IEEE TASSP; WebRTC AEC3 官方开源参考实现; Cutler, R. et al. (2021), *ICASSP 2021 Acoustic Echo Cancellation Challenge* ([arXiv:2009.04972](https://arxiv.org/abs/2009.04972)); Westhausen, N. L. & Meyer, B. T. (2021), *Acoustic Echo Cancellation with the Dual-Signal Transformation LSTM Network (DTLN-aec)* ([arXiv:2010.14337](https://arxiv.org/abs/2010.14337)); Ristea, N.-C. et al. (2022), *Deep Model with Built-in Cross-Attention Alignment for Acoustic Echo Cancellation (Align-CRUSE)* ([arXiv:2208.11308](https://arxiv.org/abs/2208.11308)); Indenbom, E. et al. (2023), *DeepVQE: Real Time Deep Voice Quality Enhancement for Joint Acoustic Echo Cancellation, Noise Suppression and Dereverberation* ([arXiv:2306.03177](https://arxiv.org/abs/2306.03177)); *Align-ULCNet: Towards Low-Complexity and Robust Acoustic Echo and Noise Reduction* ([arXiv:2410.13620](https://arxiv.org/abs/2410.13620))。
