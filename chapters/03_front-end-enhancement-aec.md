# 第 3 章 · 前端门控（上）：在线噪声跟踪、因果流式增强（SE）、SE-ASR 伪影与双路回声消除（AEC）

🌐 **简体中文** ｜ [English](../chapters_en/03_front-end-enhancement-aec.md)

> **阅读耗时预估**：零基础精读约 **40～50 分钟**；熟悉音频前端或语音识别系统的工程师按下方差分通道速读约 **18 分钟**。
>
> **LLM 工程师快速差分通道**：如果你直接从大语言模型转入语音系统，常会以为把麦克风波形喂入编码器就能开工。本章拆解真实声学环境下不可或缺的四道前置门控：① **经典降噪与音乐噪声根因**（§3.1：为何盲目加大谱减过减系数会让纯噪区残余谱峰度飙升至 `150.36`，并制造刺耳水滴伪影）；② **AEC 后双路分叉系统契约**（§3.2：为何单一强降噪链路会同时引发 `SE-ASR Mismatch` 与全模态环境警报失聪，以及 DeepFilterNet 三部曲与神经 AEC 如何分工）；③ **唤醒词检测与 `0.5 s` Pre-roll 交接**（§3.3：如何以 `15.63 KiB` 环形预缓冲解决 One-Shot 连读吞字）；④ **多级声学 VAD、四态施密特滞回机与向语义端点演进**（§3.4：为何单阈值能量门控在敲键盘与短停顿下必然失效，以及三大联防层级如何衔接全双工交互）。
>
> **前置与动手入口**：[第 2 章](02_audio-io-physics-classical-features.md)已经完成了音频采集封装、采播时钟漂移（SRO）补偿以及短时傅里叶变换（STFT）与对数梅尔频谱的精确表示。本章不再重复采样与容器细节，直接从洁净对齐的时频帧出发，把全部篇幅留给语音进入编码器之前的四道门控机制。读者可随时运行确定性零 GPU 教学内核 [`codes/kernels/g06_spectral_wiener_se.py`](../codes/kernels/g06_spectral_wiener_se.py) 与 [`codes/kernels/g07_vad_schmitt_fsm.py`](../codes/kernels/g07_vad_schmitt_fsm.py)、体验可听崩塌微玩具 `.venv/bin/python scripts/omni_lab.py toy 07`，并在 [§3.4 交互实验室](#sec-3-4-4) 中调节端到端端点预算。多说话人盲分离与目标说话人提取主干（如 `MossFormer2` 与 `TF-GridNet`）唯一归口[卷一第 9 章](14_speaker-verification-diarization-mtasr.md)，完整全双工双流打断与回滚理论归口卷三第 18 章。

在安静录音棚里录下的一段语音，只代表实验室理想状态。真实会议室、客厅与车厢中的麦克风信号，同时混杂空调稳态底噪、房间反射混响、设备扬声器反灌回声、键盘敲击与旁人交谈。若缺乏前置门控，大语言模型不仅会把每小时数十分钟的无人静音全部送进注意力矩阵白烧算力，还会把自身播报的回声误判为用户新指令，陷入永无止境的自问自答。反过来，若前置降噪不加区分地暴力抹除一切非人声成分，又会让全模态模型彻底听不见烟雾报警器、玻璃碎裂或哭笑叹息。本章围绕这一对根本矛盾，按信号流经真实设备的先后顺序，逐层拆解降噪增强、回声消除双路分叉、唤醒预缓冲与多级端点检测四个环节的数学机制、工程契约与失效边界。

### 本章核心符号速查

| 符号 | 含义与工程角色 | 典型取值 / 单位 |
|---|---|---|
| $Y[k,\ell], S[k,\ell], D[k,\ell]$ | 带噪语音、干净目标语音与加性噪声的复数 STFT 谱 | 频点 $k$，帧号 $\ell$ |
| $\lambda_s[k,\ell], \lambda_d[k,\ell]$ | 目标语音功率谱密度与背景噪声功率谱密度估计 | 非负实数（线性功率） |
| $\gamma[k,\ell], \xi[k,\ell], G[k,\ell]$ | 后验信噪比、先验信噪比与实数/复数时频增益 | $G \in [0, 1]$，无量纲 |
| $\alpha_{\mathrm{os}}, \beta_{\mathrm{fl}}, \alpha_{\mathrm{dd}}$ | 谱减过减系数、谱下限系数与判决引导平滑系数 | $\alpha_{\mathrm{os}} \ge 1$，$\alpha_{\mathrm{dd}} \approx 0.92$ |
| $X_{\mathrm{far}}[k,\ell], \hat{E}[k,\ell], \eta_{\mathrm{wet}}$ | 远端扬声器参考谱、估计回声谱与双路混湿比例 | $\eta_{\mathrm{wet}} \in [0, 1]$ |
| $\mathrm{FAR}, \mathrm{FRR}, \mathrm{FA/h}$ | 唤醒误报率、漏报率与每小时误唤醒次数 | 生产级常控 $\le 0.1\ \mathrm{FA/h}$ |
| $p_t, \theta_{\mathrm{on}}, \theta_{\mathrm{off}}$ | 帧级人声后验概率、施密特开启阈值与释放阈值 | $0 \le \theta_{\mathrm{off}} < \theta_{\mathrm{on}} \le 1$ |

![图 3-SVG-1 语音系统前端门控全景与 AEC 后双路分叉系统契约](../figures/svg/svg_v3_v1_02_front_gate_aec_bifurcation.svg)

*图 3-SVG-1 给出本章四道前端门控的总路线图：声学流自采集与 SRO 对齐出口进入，先经参考信号对齐的线性与神经 AEC 剥离自身扬声器回声，随即在分叉节点拆为保留环境声景与辅音细节的 A 路（直通或轻混湿进入编码器）与强净化 B 路（专供 KWS 唤醒与多级声学 VAD），避免单路暴力降噪同时损毁 ASR 与全模态感知。*

---

<a name="sec-3-1"></a>

## 3.1 声学降噪基础：谱减法、维纳滤波与音乐噪声诊断

理解现代神经网络增强之前，必须先看透经典时频增益降噪的两条基准法则——功率谱减法与最小均方误差维纳滤波。它们不仅至今仍在超低功耗蓝牙芯片与数字信号处理器（DSP）中承担第一级轻量抑噪，而且揭示了一个贯穿所有语音增强系统的核心物理定律：任何基于有限噪声统计估计的幅度压制，都会在**残余噪声方差**与**语音信号失真**之间形成不可消除的权衡。

<a name="sec-3-1-1"></a>

### 3.1.1 短时频域加性观测模型与带噪相位假设

设单通道麦克风在无混响近似下采集到的带噪离散波形为 $y[n] = s[n] + d[n]$，其中目标语音 $s[n]$ 与环境噪声 $d[n]$ 彼此统计独立且零均值。沿用第 2 章周期 Hann 窗 STFT 线性变换，时域加法直接映射为每个时频单元 $[k, \ell]$ 上的复数加法，并可按幅度与相位拆写：

$$
Y[k,\ell] = S[k,\ell] + D[k,\ell] = \lvert Y[k,\ell] \rvert e^{\mathrm{j}\phi_Y[k,\ell]}
\tag{3-1}
$$

> **符号速译**：$k \in \{0,\dots,N_{\mathrm{fft}}/2\}$ 为单边 FFT 频率索引，$\ell$ 为时间帧索引；$Y[k,\ell], S[k,\ell], D[k,\ell] \in \mathbb{C}$ 分别为带噪观测、纯净语音与加性噪声的复数频谱；$\lvert Y[k,\ell] \rvert$ 与 $\phi_Y[k,\ell]$ 为观测幅度与相位。

经典单通道降噪普遍采用一条关键工程近似：**只估计干净幅度谱 $\lvert \hat{S}[k,\ell] \rvert$，逆变换时原样沿用带噪观测相位 $\phi_Y[k,\ell]$**，即 $\hat{S}[k,\ell] = G[k,\ell]\,Y[k,\ell]$。这一近似在信噪比高于 `+6 dB` 时相当有效，因为人耳对高信噪比下的局部相位扰动相对迟钝；但当信噪比跌至 `0 dB` 甚至负分贝区间时，观测相位 $\phi_Y[k,\ell]$ 已被噪声向量大幅拉偏，仅靠非负实数增益 $G[k,\ell]$ 无论多精确都无法修复相位畸变，听感上会出现明显的粗糙嘶哑声。这正是 §3.2 中 `DeepFilterNet` 等现代复数深度滤波模型放弃纯实数掩码的物理起点。

<a name="sec-3-1-2"></a>

### 3.1.2 广义功率谱减法与音乐噪声的物理成因

若语音与噪声统计独立，交叉项在数学期望意义下为零，观测功率谱的期望满足 $\mathbb{E}[\lvert Y[k,\ell] \rvert^2] = \lambda_s[k,\ell] + \lambda_d[k,\ell]$。由此推出最直观的降噪想法：在语音停顿的纯噪帧中统计噪声平均功率 $\hat{\lambda}_d[k]$，再从每一帧观测功率中直接扣除。然而，噪声在单帧上的真实功率 $\lvert D[k,\ell] \rvert^2$ 并非定值，而是围绕均值剧烈起伏的随机变量（在复高斯噪声假设下服从指数分布，标准差恰好等于均值本身）。如果仅做朴素减法 $\lvert Y \rvert^2 - \hat{\lambda}_d$，噪声功率超过均值一半以上的频点会残留大量孤立尖峰，低估的频点则出现负值。

为了压掉这些随机尖峰，Berouti 提出了带过减因子 $\alpha_{\mathrm{os}}$ 与谱下限因子 $\beta_{\mathrm{fl}}$ 的广义功率谱减法，并将增益直接作用回带噪复谱：

$$
\lvert \hat{S}[k,\ell] \rvert^2 = \max\!\left(\lvert Y[k,\ell] \rvert^2 - \alpha_{\mathrm{os}}\,\hat{\lambda}_d[k],\; \beta_{\mathrm{fl}}\,\hat{\lambda}_d[k]\right), \qquad
G_{\mathrm{ss}}[k,\ell] = \sqrt{\frac{\lvert \hat{S}[k,\ell] \rvert^2}{\max(\lvert Y[k,\ell] \rvert^2,\; \varepsilon)}}
\tag{3-2}
$$

> **符号速译**：$\hat{\lambda}_d[k]$ 为由前置纯噪帧估算的第 $k$ 频点噪声平均功率；$\alpha_{\mathrm{os}} \ge 1$ 为过减系数，增大它可把更多噪声随机峰压回零线以下，但同步削弱真实语音微弱谐波；$\beta_{\mathrm{fl}} \in [0, 0.1]$ 为谱下限系数，用于在纯噪区留存一层平滑微弱底噪以掩蔽孤立尖峰；$\varepsilon > 0$ 为防除零保护常数（`G06` 取 `1e-18`）。
>
> **15 秒指数尾部心算**：在纯噪帧中，复高斯噪声单频点功率 $Z = \lvert D[k,\ell] \rvert^2$ 服从均值为 $\lambda_d$ 的指数分布，超过 $\alpha_{\mathrm{os}}\lambda_d$ 的尾概率精确等于 $P(Z > \alpha_{\mathrm{os}}\lambda_d) = e^{-\alpha_{\mathrm{os}}}$。当不设过减（$\alpha_{\mathrm{os}}=1$）时，仍有 $e^{-1} \approx \mathbf{36.8\%}$ 的纯噪格子残存正值；将过减猛拉至 $\alpha_{\mathrm{os}}=3$ 时，约 `95.0%` 的格子被削成零，但剩余 $e^{-3} \approx \mathbf{5.0\%}$ 的极端随机格仍带着远超均值的孤立正值凸起。这种“绝大部分归零、极少数孤峰耸立”的极端分布正是高频滴答声的数学根源。

当工程人员把过减系数调得过大且关闭谱下限时（例如 $\alpha_{\mathrm{os}} = 3.0, \beta_{\mathrm{fl}} = 0.0$），一个反直觉的声学现象立刻浮现：绝大多数纯噪时频格被强行削平到零，但指数分布长尾仍会在少数孤立的 `[k, l]` 格子上冒出超过 $3\hat{\lambda}_d$ 的极端随机峰。这些孤立亮斑在相邻帧间随机跳频、忽生忽灭，经逆短时傅里叶变换（ISTFT）重叠相加回时域后，就化作一连串时长 `10～30 ms` 的短促正弦滴答声——音频信号处理领域称之为**音乐噪声（Musical Noise）**。它不仅让人类听者极度疲劳，更会在声谱图上伪造出酷似高频清辅音的虚假短脉冲，直接误导后端语音识别与端点检测。

<a name="sec-3-1-3"></a>

### 3.1.3 最小均方误差维纳滤波、手算锚点与 G06 实测诊断

与其用硬阈值截断做减法，不如在最小均方误差（MMSE）准则下寻找最优线性滤波器 $G[k,\ell]$，使复谱估计误差 $\mathbb{E}[\lvert S[k,\ell] - G[k,\ell]Y[k,\ell] \rvert^2]$ 达到最小。展开均方误差并对实数增益 $G$ 求导置零，利用语音与噪声独立假设 $\mathbb{E}[S D^*] = 0$，可推导得到经典的频域**维纳增益**闭式解：

$$
G_{\mathrm{Wiener}}(\xi) = \frac{\lambda_s}{\lambda_s + \lambda_d} = \frac{\xi}{1 + \xi}, \qquad
\xi[k,\ell] \triangleq \frac{\lambda_s[k,\ell]}{\lambda_d[k,\ell]}
\tag{3-3}
$$

> **符号速译**：$\xi[k,\ell] \ge 0$ 为当前时频单元的**先验信噪比（a priori SNR）**，即真实纯净语音功率与噪声平均功率之比；$G_{\mathrm{Wiener}}(\xi) \in [0, 1)$ 为最优实数幅度缩放因子。
>
> **15 秒锚点口算**：代入两组极简整数比即可摸清维纳增益的行为边界。当语音功率是噪声的 `3` 倍（$\xi = 3$，对应约 $+4.77\ \mathrm{dB}$）时，$G(3) = 3 / (1 + 3) = \mathbf{3/4 = 0.75}$，系统保留 `75%` 幅度；当语音与噪声等功率（$\xi = 1$，对应 `0 dB`）时，$G(1) = 1 / (1 + 1) = \mathbf{1/2 = 0.50}$，幅度减半。检验两个退化极限：纯静音帧 $\xi \to 0$ 时 $G \to 0$ 彻底衰减；极高信噪比 $\xi \to \infty$ 时 $G \to 1$ 近似无损直通。

<details data-pdf-mode="open-compact">
<summary>推导证明：式 (3-3) 频域维纳增益的最小均方误差极值求解</summary>

固定单个时频单元并省略下标 $[k,\ell]$，定义均方误差目标函数 $J(G) = \mathbb{E}[\lvert S - G(S + D) \rvert^2]$。利用 $S$ 与 $D$ 零均值且统计独立，交叉项期望消失，展开得到：

$$
J(G) = \mathbb{E}\!\left[\lvert (1 - G)S - G D \rvert^2\right]
= (1 - G)^2 \lambda_s + G^2 \lambda_d
$$

对实数增益 $G$ 求一阶导数并令其为零：

$$
\frac{\mathrm{d} J}{\mathrm{d} G} = -2(1 - G)\lambda_s + 2 G \lambda_d = 0
\implies G^* = \frac{\lambda_s}{\lambda_s + \lambda_d} = \frac{\xi}{1 + \xi}
$$

二阶导数 $\mathrm{d}^2 J / \mathrm{d} G^2 = 2(\lambda_s + \lambda_d) > 0$，保证 $G^*$ 是全局唯一极小值。

</details>

实际推理中无法直接观测真实语音功率 $\lambda_s[k,\ell]$，如果简单用瞬时后验信噪比 $\gamma[k,\ell] = \lvert Y[k,\ell] \rvert^2 / \hat{\lambda}_d[k]$ 替代，令 $\hat{\xi}_{\mathrm{inst}} = \max(\gamma - 1, 0)$，它依然会跟随噪声单帧抖动而诱发音乐噪声。Ephraim 与 Malah 提出的**判决引导（Decision-Directed, DD）**递推方法完美破解了这一难题：用高权重 $\alpha_{\mathrm{dd}}$（通常取 `0.92～0.98`）沿时间轴平滑上一帧的已增强语音功率，只混入极小比例的当前帧瞬时估计：

$$
\hat{\xi}[k,\ell] = \max\!\left(
\alpha_{\mathrm{dd}}\,\frac{\lvert \hat{S}[k,\ell-1] \rvert^2}{\hat{\lambda}_d[k]}
+ (1 - \alpha_{\mathrm{dd}})\,\max\!\left(\gamma[k,\ell] - 1,\; 0\right),\;
\xi_{\min}
\right)
\tag{3-4}
$$

> **符号速译**：$\gamma[k,\ell] = \lvert Y[k,\ell] \rvert^2 / \hat{\lambda}_d[k]$ 为后验信噪比；$\lvert \hat{S}[k,\ell-1] \rvert^2 = G^2[k,\ell-1]\lvert Y[k,\ell-1] \rvert^2$ 为上一帧增强后的语音功率估计；$\alpha_{\mathrm{dd}} \in [0, 1)$ 为时间递归遗忘因子；$\xi_{\min} > 0$ 为数值下限（`G06` 取 `1e-4`）。

这一平滑机制带来了极强的音乐噪声抑制能力：孤立单帧噪声尖峰只占 $(1-\alpha_{\mathrm{dd}}) = 8\%$ 权重，无法拉起平滑后的 $\hat{\xi}$，从而在时域上被自然抹平；而持续多帧的真实元音与谐波通过自回归累积迅速建立高先验信噪比，得以平滑放行。运行随仓确定性教学核 [`codes/kernels/g06_spectral_wiener_se.py`](../codes/kernels/g06_spectral_wiener_se.py) 的 `run_demo()`，在同一段输入信噪比 `10.50 dB` 的含噪多谐波语音（前 `640` 采样点为纯噪测试区，`N_fft=256, hop=64`）上实测三种策略，定量差异一目了然：

| 增强策略（`G06` 实测，输入 SNR `10.50 dB`） | 关键参数配置 | 语音段输出 SNR | 纯噪区触底率 | 纯噪区残余谱峰度 | 听感与工程诊断 |
|---|---|---:|---:|---:|---|
| 过减功率谱减（无谱下限） | $\alpha_{\mathrm{os}}=3.0,\ \beta_{\mathrm{fl}}=0.0$ | `18.04 dB` | `86.14%` | **`150.36`** | 极端尖刺林立，严重音乐噪声 |
| 轻度谱减（带谱下限） | $\alpha_{\mathrm{os}}=1.2,\ \beta_{\mathrm{fl}}=0.02$ | `14.35 dB` | — | 低尖刺残余 | 失真较轻，但抑噪深度有限 |
| 判决引导维纳滤波（DD-Wiener） | $\alpha_{\mathrm{dd}}=0.92,\ G_{\min}=0.05$ | **`18.76 dB`** | — | **`55.16`** | SNR 更高，音乐噪声峰度压降近三分之二 |

表中的**纯噪区残余谱峰度**（Noise Spectral Kurtosis）是定量捕捉音乐噪声的敏锐探针：平坦白噪声经平滑抑制后能量均匀，峰度较低；而当 `86.14%` 的纯噪格被强行置零、只留少数孤立随机峰时，分布出现极厚重长尾，峰度暴涨至 `150.36`。不过判决引导平滑也有一条清晰的失效边界：当用户突然从静音开口发出短促爆破音（如 `/p/, /t/, /k/`）时，高惯性 $\alpha_{\mathrm{dd}} = 0.92$ 会带来约 1～2 帧的滞后追踪，令句首瞬态音略显发闷。更棘手的是，当干扰降至低信噪比或叠加房间混响与远端扬声器回声时，单帧统计均值 $\hat{\lambda}_d[k]$ 完全失效——而且即便换上强生成式语音增强模型，在 `-10 dB` 至 `0 dB` 极低信噪比区间也会撞上音素幻觉悬崖（见图 162），系统必须跨入现代神经增强与回声消除分叉契约阶段。

![图162 低信噪比语音增强的音素幻觉悬崖与多维 URGENT 评测剖面](../figures/fig162_ch15_gen_se_hallucination_urgent.png)

*图 162 展示了强语音增强在低信噪比区间的真实代价：当输入信噪比跌破 `0 dB` 时，试图凭空补全缺失频谱的生成式增强会迅速触发音素幻觉，提醒工程团队在前端降噪时必须把控抑噪深度与失真边界。*

---

<a name="sec-3-2"></a>

## 3.2 现代神经增强与“AEC 后双路分叉”系统契约

过去十年间，深度神经网络大幅提升了单通道语音增强的主观听感与信噪比。但当工程团队把最强的语音增强模型直接串联到语音识别（ASR）或全模态语音大模型前端时，却频频遇到“人耳听着更干净，机器识别率反而更差”的怪象。要解开这一悖论，需要跳出单个降噪模块的视野，从整机系统契约的高度重新设计声学前端。

<a name="sec-3-2-1"></a>

### 3.2.1 六步问题驱动：从单路降噪失真到 AEC 后双路分叉契约

工业语音交互架构演化至现代**AEC 后双路分叉**范式，背后有六步环环相扣的工程因果链：

第一步是**现场异常现象**：在早期级联语音助手中，团队把高 PESQ / DNSMOS 得分的单通道神经降噪模型（SE）无脑插在麦克风与 ASR 之间，却发现在中高信噪比或轻噪场景下，经过降噪的音频反而让 ASR 词错率上升，且全模态模型对敲门声、笑声、警笛声的召回率断崖式下跌。

第二步是**处理失真引发的分布失配（SE-ASR Mismatch）**。已有实证研究（`arXiv:2201.06685`、`arXiv:2404.14860`）借助正交投影分解定量剖析了语音增强误差对 ASR 的影响：神经降噪在压制非稳态噪声时，会在频谱上留下细微的**过抑制空洞**（抹掉高频清擦音 `/s/, /sh/, /f/`）与**伪造谐波伪影**。现代端到端 ASR 与全模态编码器本就在千万小时含噪真声上练就了抗噪鲁棒性，却从未见过某款特定降噪模型特有的非线性伪影；结果降噪去掉的那点背景噪音对编码器本就无关痛痒，引入的分布外伪影却直接破坏了音素判别边界。将一定比例的原始观测回混（Observation Adding）后，WER 往往呈现典型的先降后升 U 型曲线（见图 69）。

![图69 SE-ASR 失配悖论：正交投影分解与观测回混单调增 SAR 下的 U 型 WER 曲线](../figures/fig69_ch14_se_asr_opd_oa.png)

*图 69 定量揭示了单路强降噪在 ASR 前端失效的机理：纯增强输出虽然噪声更低，但处理失真与伪影拖累识别率；按比例回混原始观测（观测回混）可显著抬升信号伪影比（SAR），令词错率在适度混湿点触底，这也是下文 AEC 后双路分叉与干湿比旋钮的直接定量依据。*

第三步是**全模态环境警报失聪**。传统电话降噪的唯一目标是“只留近讲人声、杀光一切环境声”。但在具身智能、车载座舱与全模态语音助手中，用户会问“刚才窗外那声响是什么”或依赖系统识别婴儿啼哭、火灾警报与背景音乐。单路强降噪把非人声频段视作垃圾一刀切掉，等同于在进入全模态大脑之前先蒙住了耳朵的一半。

第四步是**全双工声学回声耦合与时钟漂移击穿**。当助手正在通过扬声器播报语音时，声音经房间墙壁反射后再次被同设备麦克风拾取，形成强能量回声。如果前端不做声学回声消除（AEC），哪怕回声仅延迟 `45 ms` 且经功放产生非线性削波，后端也会把助手自己的声音当成用户打断，立刻闭嘴或自己接自己的话茬；更隐蔽的是，消费级 USB 麦克风与蓝牙音箱常存在数十 `ppm` 的采播时钟漂移（SRO），会令纯线性自适应滤波器迅速失锁，残留大量刺耳金属回声。

第五步是**系统级破局——AEC 后双路分叉（Post-AEC Bifurcation）契约**。唯一必须全局统一且不可妥协的前置净化，是**声学回声消除（线性自适应滤波 + 神经残余回声抑制）**，因为设备自己发出的播放声永远属于干扰而非外部世界信息。紧接在 AEC 出口之后，音频流必须立刻分叉为两条职责严格隔离的通道：

- **A 路（全模态主感知路，直通或可控轻度混湿）**：直接承接 AEC 后的近端干净观测，或仅以保守混湿比 $\eta_{\mathrm{wet}} \in [0, 0.3]$ 轻微混合增强信号，保留真实环境声事件、副语言气口、清辅音细节与房间声景线索，专供全模态编码器（AuT / Whisper 等）与声学事件识别模块消费；
- **B 路（强净化门控与听觉路）**：经过深度神经语音增强（如 DeepFilterNet3 或 GTCRN）与窄带抗噪优化，彻底剥离稳态与突发背景噪声，专供低信噪比远场唤醒词检测（KWS）、声学 VAD、弱网通信人耳监听及轻量端侧指令识别使用。

用一行线性混湿方程即可刻画 A 路如何以单一旋钮把控抑噪深度与失真上界（与 DeepFilterNet3 衰减上限 `atten_lim_db` 异曲同工）：

$$
Y_{\mathrm{A}}[k,\ell] = \left(1 - \eta_{\mathrm{wet}}\right)\, Y_{\mathrm{aec}}[k,\ell] + \eta_{\mathrm{wet}}\, \hat{S}_{\mathrm{se}}[k,\ell], \qquad
Y_{\mathrm{B}}[k,\ell] = \hat{S}_{\mathrm{se}}[k,\ell]
\tag{3-5}
$$

> **符号速译**：$Y_{\mathrm{aec}}[k,\ell]$ 为完成线性与神经 AEC 消除远端回声后的残余近端观测谱；$\hat{S}_{\mathrm{se}}[k,\ell]$ 为经强神经语音增强器输出的纯净人声估计谱；$\eta_{\mathrm{wet}} \in [0, 1]$ 为 A 路干湿混合权重——全模态声景理解常设为 `0.0`（完全直通无损），极强噪声下的纯语音转写可按实测微调至 `0.2～0.3` 防过度失真。

第六步是**架构职责划界**。本节聚焦单通道/带参考通道的前端门控增强与双路分叉契约；面向多人同时交谈场景的**单通道多说话人分离与目标说话人提取主干**（例如 `MossFormer2` `arXiv:2312.11825` 与 `TF-GridNet` `arXiv:2211.12433`），其完整网络结构与置换不变训练唯一归口[卷一第 9 章](14_speaker-verification-diarization-mtasr.md)，本节不展开重复推导。回看开篇图 3-SVG-1 即可核对 A/B 双路分叉在整条前端门控链中的精确接口位置。

<a name="sec-3-2-2"></a>

### 3.2.2 DeepFilterNet 原作三部曲：ERB 粗包络与低频复数深度滤波

在单通道实时全频带（`48 kHz`）语音增强领域，**DeepFilterNet** 原作三部曲（`DF1 arXiv:2110.05588`、`DF2 arXiv:2205.05474`、`DF3 arXiv:2305.08227`）是最具工程代表性的基准骨架。它直击全频带增强的两大痛点：第一，`48 kHz` 在 `20 ms` 窗长下拥有 `481` 个复数频点，逐频点预测复数掩码在 CPU 上算力过高；第二，低频谐波（`< 5 kHz`）包含人声绝大部分能量与基频周期性，单靠实数增益无法消除谐波峰谷之间的残留噪声，而 `5 kHz` 以上主要是非周期擦音噪声谱，只需要粗粒度幅度包络即可恢复。

DeepFilterNet 因此将增强拆为**两阶段混合建模**（见下方论文原图 `PF-57`）：Stage 1 在等效矩形带宽（ERB，共 `32` 频带）上预测粗粒度实数增益 $G_{\mathrm{erb}}[\ell, b]$，完成全频段噪声包络压制，输出粗增强谱 $Y_G[\ell, k]$；Stage 2 仅针对周期性主导的低频子带（`0～4.8 kHz`，约前 `96` 个 FFT 频点）预测阶数为 $N$（通常 `N = 5`）的**复数多帧深度滤波系数（Deep Filtering）** $w^{\mathrm{DF}}_{i}[\ell, k]$，在当前帧前后微小时间窗口内做复数线性加权组合，从而同步修复基频相位与清除谐波间噪声：

$$
Y_{\mathrm{DF}}[\ell, k] = \sum_{i = 0}^{N - 1} w^{\mathrm{DF}}_{i}[\ell, k] \cdot Y_{G}[\ell - i + l_{\mathrm{df}},\; k], \qquad
0 \le k < k_{\mathrm{df}}
\tag{3-6}
$$

> **符号速译**：本式与式 (3-5) 统一遵循全书 `N1` 记号，以 $\ell$ 表示时间帧索引、$k$ 表示频率索引，写成 $[\ell, k]$（原论文图 `PF-57` 中以 $(k, f)$ 对应 $[\ell, k]$）；$Y_G$ 为 Stage 1 经 ERB 实数增益粗增强后的复数频谱；$w^{\mathrm{DF}}_i \in \mathbb{C}$ 为 DF 解码器为每个低频格输出的 $N$ 阶复数滤波器抽头权重；$l_{\mathrm{df}} \in \{0, 1, 2\}$ 为深度滤波允许的局部前瞻帧数（控制延迟与相位精修效果）；$k_{\mathrm{df}}$ 为低频截止频点（`48 kHz` 下常取 `96`，对应 `4.8 kHz`），高于 $k_{\mathrm{df}}$ 的高频段直接沿用 $Y_G$ 拼接输出再做 `ISTFT`。

![图 3-PF-57 DeepFilterNet 两阶段混合语音增强架构原图（CC BY-SA 4.0 原样白底未改动）](../figures/papers/tier1/PF-57.png)

*图 3-PF-57 采编自原论文（Schröter et al., `arXiv:2305.08227`, Fig. 1；许可协议 `CC BY-SA 4.0`，按原协议保留白底原样未改动）。上方橙区为 Stage 1（ERB 特征提取 → 共享编码器 → ERB 解码器 → 实数包络增益 $G_{\mathrm{erb}}$），下方绿区为 Stage 2（低频复数特征 → DF 解码器 → 多帧复数滤波 $w^{\mathrm{DF}}$），两端结果经 `Concat` 拼回完整频谱并由 `ISTFT` 重建波形。*

三代论文之间并非简单堆参数，而是沿着“全频带可行 → 嵌入式实时 → 感知保真与防过抑”三条工程主线迭代：

| 版本与出处 | 核心架构演进 | 前瞻与算法延迟 | 工程定位与关键特性 |
|---|---|---|---|
| **DeepFilterNet 1**（`arXiv:2110.05588`） | 首创 `ERB + 低频复数 DF` 两阶段分离设计，双独立解码分支 | `40 ms`（`20 ms` 窗 + `2` 帧前瞻） | 验证 `48 kHz` 全频带在单核桌面 CPU 上实时运行 |
| **DeepFilterNet 2**（`arXiv:2205.05474`） | 合并为单共享编码器、精简 GRU 与卷积通道、用分组线性层降 MACs | `20～40 ms`（可配前瞻） | 面向树莓派等嵌入式设备实现显著提速与低内存占用 |
| **DeepFilterNet 3**（`arXiv:2305.08227`） | 升级多帧复数滤波、引入多分辨率感知损失与可控衰减上限 `atten_lim_db` | `20～40 ms`（`10 ms` 帧移） | 显著降低语音过抑与金属失真，适合作为 B 路实时强降噪主力 |

值得在工程中重点留意 DeepFilterNet 3 提供的衰减上限旋钮 `atten_lim_db`（例如限制最大噪声衰减不超过 `12 dB` 或 `18 dB`）：与其追求在纯噪段压出绝对死寂的 `-60 dB` 真空（结果把人声尾音一起掐断），不如保留温和自然的底噪基底，既消除音乐噪声突变，又降低对下游识别模型的分布冲击。

<a name="sec-3-2-3"></a>

### 3.2.3 端侧轻量因果增强（GTCRN）与神经回声消除三代演进

在手机、耳机、会议麦阵列芯片等极度受限的端侧算力预算下，即使 DeepFilterNet2 的数百万参数有时仍显偏重。**GTCRN**（Grouped Temporal Convolutional Recurrent Network，Rong et al., ICASSP 2024）展示了超轻量因果增强的极致设计：它先对频谱执行子带特征抽取，再以**分组时间卷积网络（GTConv）**结合双路径分组循环模块（DPGRNN）分别扫过频轴与时间轴，用不到 **`50 K`** 参数量（约 `33 M MACs/s`）实现 `16 kHz` 严格因果语音增强，在端侧实时因子（RTF）极低的前提下接近大型模型指标，非常适合塞进端侧 KWS/VAD 前的 B 路预处理。

然而，无论单通道降噪做得多轻多强，**单通道模型本质上不知道设备扬声器此刻正在播什么**——面对扬声器放出的清晰人声回声，单通道降噪会忠实地把回声当成“高质量人声”原样保留甚至放大。要切除回声，必须把远端播放参考信号 $X_{\mathrm{far}}[k,\ell]$ 显式送入**声学回声消除（AEC）**模块。

经典线性 AEC（如分区块频域自适应滤波 PBFDAF，详见配套内核 `codes/kernels/g26_pbfdaf_aec_dtd.py`）先用线性冲激响应模型抵消绝大部分直达与早期反射回声，但面对功放饱和削波、塑料外壳谐振以及扬声器剧烈非线性失真，线性滤波总会留下 `-15～-10 dB` 的残余回声。现代工业前端因此普遍采用**“线性 AEC + 神经残余回声抑制”**或**端到端对齐神经 AEC** 混合路线，代表了三条递进架构：

| 神经 AEC 代表路线 | 核心对齐与建模机制 | 解决的关键痛点 | 工程适用边界 |
|---|---|---|---|
| **DTLN-aec**（`arXiv:2010.14337`） | 双信号变换双核结构：核 1 在 STFT 幅度域拼参考信号估掩码；核 2 在可学时域编码器上做波形与相位级精修 | 以极简两段式 LSTM 骨架同时清除线性与非线性残余回声，极易量化部署 | 未内建显式大时延对齐模块，参考信号漂移超过几十毫秒时性能退化 |
| **Align-CRUSE**（Interspeech 2022） | 在因果 U-Net（CRUSE）瓶颈层嵌入**隐式注意力时延对齐**模块，联合麦克风与远端参考特征动态对齐 | 无需额外前置时延估计器，可容忍蓝牙/驱动缓冲抖动带来的动态播放时延 | 注意力窗口随最大支持时延增长，需约束对齐范围防算力膨胀 |
| **Align-ULCNet**（`arXiv:2410.13620`） | 显式帧级互相关时延对齐 + 超低复杂度双阶段复数网络（ULCNet），先消主回声再做复数子带精修 | 在极低算力与小模型体积下，兼顾强非线性回声抑制（ERLE）与近端双讲人声保真 | 强时钟漂移（如 `>50 ppm`）长时间累积仍需外层 SRO 重采样配合 |

**配套实录听诊对比（`real_bench` 组 `rb_t8`，全组共享导出增益 `0.794476`）**：为直观建立听觉基准，本节挂接 `assets/audio/real_bench/part1/` 下已验证的 6 段真实前端退化对比样本（均由公有领域真人语料经可控物理混响、回声与时钟漂移生成，共享同一导出增益以严防响度错觉）。**试听前请调低音量**，按顺序对比聆听：

| 试听样本（共享增益 `0.794476`） | 时长 | 物理退化条件与聆听诊断要点 |
|---|---:|---|
| [`rb_t8_01.ogg`](../assets/audio/real_bench/part1/rb_t8_01.ogg) | `4.20 s` | **近讲干净基准**：无混响无回声，清辅音齿音锐利，作为全组参照 |
| [`rb_t8_02.ogg`](../assets/audio/real_bench/part1/rb_t8_02.ogg) | `4.55 s` | **会议室中度混响**（`RT60 = 0.50 s`, `DRR = +3 dB`）：听出尾音轻度扩散，尚不影响可懂度 |
| [`rb_t8_03.ogg`](../assets/audio/real_bench/part1/rb_t8_03.ogg) | `4.75 s` | **远场强混响**（`RT60 = 1.10 s`, `DRR = -3 dB`）：反射声压过直达声，音节边界明显模糊粘连 |
| [`rb_t8_04.ogg`](../assets/audio/real_bench/part1/rb_t8_04.ogg) | `4.20 s` | **双讲未消除回声**（`45 ms` 远端泄露）：两路人声叠撞，无 AEC 时必然触发助手自打断 |
| [`rb_t8_05.ogg`](../assets/audio/real_bench/part1/rb_t8_05.ogg) | `4.20 s` | **非线性残余回声**（`-12 dB` 残余）：线性滤波已压掉主回声，仍留刺耳非线性尾音需神经残余抑制 |
| [`rb_t8_06.ogg`](../assets/audio/real_bench/part1/rb_t8_06.ogg) | `4.51 s` | **`62.5 ppm` 采播时钟漂移失锁**：采样率微差令线性滤波器相位持续滑移，回声周期性反弹回灌 |

![图150 声学回声消除物理回路与未来发声活动预测示意图](../figures/fig150_concept_aec_loop_vap_heatmap.png)

*图 150 左栏清晰绘出扬声器播放声经房间冲激响应耦合进麦克风的声学回声回路，以及参考信号输入线性与神经 AEC 抵消远端泄漏的闭环位置；右栏预示了将在卷三第 18 章深入的连续语音活动投影（VAP）演进方向。*

听完 `rb_t8_04` 至 `rb_t8_06` 便能深刻理解系统架构的先后铁律：先在采集层稳住时钟（SRO 补偿），再过线性与神经 AEC 剥离远端回声，随后在 AEC 出口立刻完成 A/B 双路分叉——只有守住这条契约，后续的唤醒与端点门控才不会在自身回声里反复误触发。

---

<a name="sec-3-3"></a>

## 3.3 唤醒词检测（KWS）与 0.5 s Pre-roll 环形预缓冲交接

对于智能音箱、车载语音、可穿戴耳机与待机手机而言，麦克风虽然 24 小时常开，但后端云端大模型不可能全天候维持长连接流式推理——既耗电、费流量，又触碰隐私红线。此时必须在端侧部署一道极低功耗的“守门犬”：**唤醒词检测（Keyword Spotting, KWS）**，全天监听特定口令（如“你好小助手”），仅在命中后才拉起后续语音链路。

<a name="sec-3-3-1"></a>

### 3.3.1 DET 权衡与每小时误唤醒率（FA/h）核算

初学者设计唤醒模型时常犯的错误，是用常规分类准确率（Accuracy）汇报结果。在 24 小时真实客厅录音中，超过 `99.9%` 的时间里没人喊唤醒词，即便模型永远输出“未唤醒”，准确率也能轻松超过 `99.9%`。工业 KWS 评测因此一律使用**检测误差权衡曲线（DET Curve）**，横轴为**每小时误唤醒次数（False Alarms per Hour, `FA/h`）**或误报率（FAR），纵轴为**拒唤醒率（False Reject Rate, `FRR`）**：

$$
\mathrm{FRR}(\tau) = \frac{N_{\mathrm{FN}}(\tau)}{N_{\mathrm{pos}}}, \qquad
\mathrm{FAR}(\tau) = \frac{N_{\mathrm{FP}}(\tau)}{N_{\mathrm{neg}}}, \qquad
\mathrm{FA/h}(\tau) = \frac{N_{\mathrm{FP,event}}(\tau)}{T_{\mathrm{hours}}}
\tag{3-7}
$$

> **符号速译**：$\tau \in (0, 1)$ 为唤醒后验置信度触发阈值；$N_{\mathrm{pos}}$ 为测试集中真实唤醒词出现次数，$N_{\mathrm{FN}}(\tau)$ 为漏判次数；$N_{\mathrm{neg}}$ 为负样本窗口数；$N_{\mathrm{FP,event}}(\tau)$ 为施加触发冷却（Debouncing，例如 1～2 秒内合并为一次事件）后在总负样本时长 $T_{\mathrm{hours}}$（小时）内触发的独立误唤醒事件数。
>
> **15 秒底线心算**：假设流式 KWS 每 `10 ms` 输出一帧打分（`100 Hz`），一小时累计做出 $3{,}600 \times 100 = \mathbf{360{,}000}$ 次帧级判定。如果模型帧级误报率看似低至 `0.01%`（$10^{-4}$），在不做滑窗平滑与冷却合并的情况下，一小时就会爆出 $360{,}000 \times 10^{-4} = \mathbf{36}$ 次误唤醒——半夜每隔两分钟亮灯播报一次，产品直接不可用。生产级消费电子通常要求在 `<= 0.05～0.1 FA/h`（每 10～20 小时最多误醒一次）的严苛约束下，将真唤醒 `FRR` 压至 `2%～5%` 以内，并在端侧配合云端二次复核（Cloud Second-Pass Verification）把可见误打扰降到接近零。

<a name="sec-3-3-2"></a>

### 3.3.2 四大端侧 KWS 轻量架构与闭源参照谱系

端侧常驻 KWS 往往跑在几十兆赫兹主频的微控制器（MCU）、DSP 或应用处理器小核上，内存预算仅有几十到几百 `KiB`，因此架构演进围绕“如何在极小乘加运算量（MACs）下同时保住频率共振峰判别力与时间上下文视野”展开，形成了四条主流开源路线与一条经典闭源参照：

| 代表体系 | 核心骨架与算力巧思 | 参数量 / 算力特征 | 优势与典型适用场景 |
|---|---|---|---|
| **BC-ResNet**（Kim et al., Interspeech 2021） | **广播残差块**：先用 2D 频率深度卷积提频域特征，沿频轴平均压成 1D 时间序列做轻量时间卷积，再广播回 2D 残差相加 | `9 K～320 K` 参数，极大压缩 2D 卷积 MACs | 在 Speech Commands 与噪声场景下精度-算力帕累托前沿极佳 |
| **MatchboxNet**（Majumdar & Ginsburg, Interspeech 2020） | 1D 时间通道可分离卷积（TCSConv）堆叠残差块，源自 QuartzNet 的极致瘦身版 | `77 K～140 K` 参数，全 1D 算子对 NPU/DSP 友好 | 规则算子无复杂张量重排，极易转 TensorRT / TFLite Micro |
| **WeKws**（Wang et al., 2022） | 轻量 **DFSMN / MDTC** 流式骨架 + **Max-Pooling 损失函数**，只在唤醒词区间最大值处回传正样本梯度 | `< 300 K` 参数，原生逐帧流式低延迟 | 无需人工强制对齐帧级标注，自动锁定唤醒词尾音尖峰，工业中文部署广泛 |
| **openWakeWord**（开源轻量框架） | 冻结通用共享语音嵌入主干 + 每个自定义唤醒词仅挂极小全连接/RNN 分类头，配合 TTS 合成数据快速冷启 | 单词分类头仅数万参数，支持多词并发共享主干 | 适合创客、开源家居与需要用户快速自定义新唤醒词的场景 |
| **Porcupine**（Picovoice，商用闭源参照） | 专有端侧极轻量声学引擎与多语言定制词编译（内部权重未公开，仅作商用能力基准对照） | 官方标称可在 Cortex-M MCU 上低 RAM 实时运行 | 提供跨平台免云端、极低功耗商用级唤醒方案，需遵守商业授权 |

对比这五条路线可以抓住两条关键的工程规律。其一是 **BC-ResNet 的 2D-to-1D 广播算力折叠**：对于尺寸为 `(C, F, T)` 的梅尔特征图，标准 2D 深度时间卷积需要在每个频率行上重复滑窗，计算量正比于 $C \cdot F \cdot T \cdot k_t$；BC-ResNet 先沿频率维做局部 2D 卷积提取音高与共振峰局部差异，再沿频率维求平均压成 `(C, 1, T)`，仅在这条一维时间序列上跑高感受野时间卷积，最后广播加回 `(C, F, T)`，令时间建模开销直接缩减约 $F$ 倍。其二是在 `WeKws` 中广泛采用的 **Max-Pooling 损失**：早期训练唤醒模型高度依赖强对齐工具逐帧标出每个音节的起止毫秒，稍有标注漂移便会拉低召回；Max-Pooling 损失允许在整个唤醒词片段的帧级得分序列 $\{p_t\}_{t \in \mathcal{W}}$ 中自动挑出最高分帧 $p_{\max} = \max_{t \in \mathcal{W}} p_t$ 计算二元交叉熵，让模型自己学会在信息最完整、最不易与日常口语混淆的尾音节上打高分，既省去繁琐对齐，又大幅压低了中间音节误触发。

读者可以试听同组共享增益的负样本实录 [`rb_t8_07.ogg`](../assets/audio/real_bench/part1/rb_t8_07.ogg)（`4.13 s`，`+8 dB` 咖啡馆底噪下包含易混淆近音词的日常语流），切身感受为何必须把包含近音负例与咖啡馆人声背景的困难负样本（Hard Negatives）按高比例混入 KWS 训练集，否则单靠白噪声训练出的唤醒器在真实嘈杂客厅里会出现密集误唤醒。

<a name="sec-3-3-3"></a>

### 3.3.3 0.5 s Pre-roll 环形预缓冲与 One-Shot 无缝交接契约

用户喊智能助手时，最自然的说话习惯不是“嗨小智（停顿两秒等嘀一声）……明天天气怎么样”，而是**一句话连读（One-Shot）**：“嗨小智明天北京下雨吗”。这里藏着一个极易踩中的系统时序坑：KWS 为了确认尾音完整并平滑去抖，检测到唤醒词的物理时刻 $t_{\mathrm{trig}}$ 往往滞后于唤醒词实际结束时刻 `120～250 ms`——此时用户后续指令的第一个甚至前两个字（“明”“天”）已经从嘴里说出！如果系统在 $t_{\mathrm{trig}}$ 才打开麦克风通道向后端 ASR 或全模态模型发流，后端收到的就只剩下残缺的“……北京下雨吗”。

解决连读吞字与云端二次复核的标准工程原语，是在 KWS 前端常驻一块固定容量的**环形预缓冲（Pre-roll Ring Buffer）**。麦克风采集线程以恒定速率不断把原始未压缩的近端 PCM 采样点写入环形队列，指针到达尾部自动回绕覆盖最老采样点，内存占用恒定零分配。一旦 KWS 在时刻 $t_{\mathrm{trig}}$ 触发唤醒，系统只需原子计算回溯起点，把唤醒词窗口与额外预留的 **`0.5 s` Pre-roll 缓冲**一次性打包倒出，再无缝拼接后续实时流发往后端：

$$
B_{\mathrm{ring}} = \left(T_{\mathrm{pre}} + T_{\mathrm{kw}} + T_{\mathrm{la,kws}}\right) \cdot f_s \cdot b_{\mathrm{sample}}, \qquad
n_{\mathrm{send,0}} = \left(n_{\mathrm{trig}} - \left\lfloor (T_{\mathrm{pre}} + T_{\mathrm{kw}})\, f_s \right\rfloor\right) \bmod N_{\mathrm{cap}}
\tag{3-8}
$$

> **符号速译**：$T_{\mathrm{pre}}$ 为预留的前导上下文时长（工程标配 `0.5 s`，既覆盖声学前沿气口与环境底噪自适应，又为云端二次唤醒校验提供背景参考）；$T_{\mathrm{kw}}$ 为唤醒词最长持续时长（典型 `1.0 s`）；$T_{\mathrm{la,kws}}$ 为 KWS 自身检测确认滞后（`0.15～0.25 s`）；$f_s$ 为采样率（`16,000 Hz`）；$b_{\mathrm{sample}}$ 为每采样字节数（16-bit PCM 取 `2 B`）；$N_{\mathrm{cap}}$ 为环形缓冲总样本容量；$n_{\mathrm{send,0}}$ 为交接时刻的读指针起点。
>
> **15 秒内存账**：单算 `0.5 s` Pre-roll 本身，在 `16 kHz / 16-bit` 单声道下仅占 $0.5 \times 16{,}000 \times 2 = \mathbf{16{,}000\ B \approx 15.63\ KiB}$；连同 `1.0 s` 唤醒词本体与 `0.25 s` 触发滞后（合计 `1.75 s`），整块环形预缓冲也仅消耗 $1.75 \times 32{,}000 = 56{,}000\ B \approx \mathbf{54.69\ KiB}$。哪怕在极其紧张的嵌入式 SRAM 里也能轻松常驻。交接时要注意两处细节：一是若启用了 AEC 后双路分叉，Pre-roll 缓冲应存 **A 路（AEC 后未过度降噪流）**而非 B 路强降噪流，避免把 KWS 专用增强伪影带进云端全模态主干；二是发送端须给历史回溯包打上明确时间戳偏移，由后端在 `100～200 ms` 内加速突发追平（Burst Catch-up）至实时时钟，防止累积额外首包延迟。

---

![图 3-SVG-AEC 端侧浏览器与蓝牙链路 AEC 及采播时序排坑对照](../figures/svg/svg_ch10_browser_aec_pitfalls.svg)

*图 3-SVG-AEC 总结了消费级设备与浏览器/蓝牙 HFP 链路中常见的参考信号错位、硬件 AEC 误关与窄带回落陷阱，提醒团队在 Pre-roll 交接与唤醒链路上线前务必对端侧采集驱动做实机环回校验。*

<a name="sec-3-4"></a>

## 3.4 多级声学 VAD、G07 四态施密特滞回机与向语义端点演进

通道唤醒或进入通话状态之后，系统面对的下一个高频决策是：**用户现在开口说话了吗？说完了没有？** 这一问题看似简单，却是级联语音助手延迟与交互自然度的第一瓶颈——切得太早，把用户句中喘气当成说完，助手粗暴抢话；切得太晚，用户说完干等一秒多才响应，对话迟钝笨拙。

<a name="sec-3-4-1"></a>

### 3.4.1 从老式能量“声控灯”到现代神经人声概率门卫

早期电信标准（如 WebRTC 经典 GMM-VAD 与能量/过零率门限法）的工作逻辑酷似楼道里的**能量声控灯**：计算当前帧短时能量与自适应底噪均值的信噪比，只要能量猛蹿过线就亮灯报“有声”。在安静电话亭里它省电好用，一旦搬进真实办公室与家庭，缺陷立刻暴露无遗：机械键盘敲击、瓷杯磕碰、咳嗽与拍手都具备极高的瞬时能量，能量门控会瞬间误判成“用户开始说话”，强行把大段无意义杂音送进 ASR 诱发幻觉文本（例如 Whisper 在纯噪声上凭空吐出“谢谢观看”）；反过来，用户低声说出的清擦音与句尾弱音节能量极低，又会被当成静音直接截断。

现代**神经声学语音活动检测（Neural Acoustic VAD）**彻底更换了底层判据：它不再问“声音大不大”，而是通过轻量时频卷积或循环网络，提取人声独有的基频谐波梳状结构、共振峰轨迹与音节包络调制特征，逐帧输出校准后的**人声后验概率** $p_t = P(\text{human speech} \mid \mathbf{x}_{1:t}) \in [0, 1]$。读者可立即对照试听同组共享增益的两段实录样本：

- [`rb_t8_08.ogg`](../assets/audio/real_bench/part1/rb_t8_08.ogg)（`4.66 s`）：包含清晰语音起止与一段 **`250 ms` 句中短停顿**，考验状态机能否保住弱首尾音且不因短喘气误断句；
- [`rb_t8_09.ogg`](../assets/audio/real_bench/part1/rb_t8_09.ogg)（`4.51 s`）：包含**键盘敲击、咳嗽与掌声**三类高能量非人声瞬态，老式能量门控会全线误触发，而现代神经人声概率门卫必须保持低分静默。

<a name="sec-3-4-2"></a>

### 3.4.2 四大工业声学 VAD 深度横评与开源许可核查

当前工业生产环境最常部署的四款开源声学 VAD 各有清晰的骨架取舍、步长粒度与合规边界。选型前除了比较噪声下召回与延迟，更必须同步核验其上游许可证条款——其中 **`TEN-VAD`** 并非标准 OSI 开源协议，而受许可审计 **`L08`** 条款约束，即 **`Apache-2.0 + Additional Restrictions`（Non-OSI）**，明确禁止终端/端侧设备部署，且禁止与声网 Agora 竞争；在商用语音产品立项前必须经过法务评审，不可按普通 `Apache-2.0` 一笔带过。

| 工业声学 VAD | 核心网络骨架与分类设计 | 步长 / 典型延迟 | 许可证与合规边界 | 核心优势与典型短板 |
|---|---|---|---|---|
| **Silero-VAD** | STFT + Conv/LSTM（~`2 MiB` ONNX/JIT，极低单核 CPU 消耗） | `32 ms`（`512` 样本 @ `16 kHz`） | **`MIT`**（商业友好） | 生态最完善、开箱即用；强非稳态噪声与极快抢话边界响应略逊于细步长模型 |
| **TEN-VAD** | 轻量低延迟时频神经检测器，原生面向实时全双工对话优化 | `10 ms` / `16 ms` 细粒度步移 | **`Apache-2.0 + Additional Restrictions`**（`L08` Non-OSI：禁止终端/端侧设备部署，且禁止与声网 Agora 竞争）\* | 语音起止紧贴真实边界、极速响应打断；必须按 `L08` 非 OSI 附加条款做合规隔离与法务核准 |
| **FireRedVAD**（`arXiv:2603.10420`） | 轻量 **DFSMN**（~`0.6 M` 参数），支持流式 VAD 与 **mVAD 三分类（语音 / 歌声 / 音乐噪声）** | `10 ms` 帧移，典型端点等待 `~160 ms` | `Apache-2.0`（以仓库声明为准） | mVAD 三分类专治车载与客厅背景歌声误触发；流式与离线统一接口 |
| **FSMN-VAD**（Deep-FSMN 2018 / FunASR 2023） | 前馈序列记忆网络（DFSMN），以有限脉冲记忆块替代 RNN 递归 | `10 ms` 帧移，可控有限前瞻 | `MIT`（FunASR 仓库） | 零循环依赖吞吐极高、中文长音频切分极其稳健；强噪声下小片段精修不如专用新模型 |

\*表注（合规红线）：`TEN-VAD` 上游仓库在 `Apache-2.0` 文本之外附加了 `L08` 非 OSI 限制条款，明确禁止终端/端侧设备部署，且禁止与声网 Agora 竞争，属于 **`Apache-2.0 + Additional Restrictions`（`L08` Non-OSI）**，绝不可将其简写或混同为纯 `Apache-2.0` 许可。

在评测不同声学 VAD 时，还有一个常被忽视的基准变量：**分析窗长与帧移 $H$ 的对齐口径**。Kumar 等人的系统噪声基准研究（`arXiv:2610.14607`）将 LibriSpeech 干净语音与 9 大类环境噪声在 `-5 dB` 至 `+20 dB` 信噪比范围内混合，再将强制对齐得到的逐采样真值标签映射到帧移 $H$ 网格上计算 `AUC`、`AP` 与 `F1@0.5`。在线查看原论文评测管线见 [PF-56：噪声下 VAD 窗长评测管线（arXiv:2610.14607 Fig. 1，Tier-2 网页直览）](../figures/papers/tier2/PF-56.png)。该基准证明，把 `10 ms` 细步长模型与 `32 ms` 粗步长模型放在不同窗长口径下直接比 F1 会产生系统偏差；工程对比必须在统一的采样级真值与相同帧移网格下进行，才能公平衡量噪声鲁棒性与边界紧密度。

<a name="sec-3-4-3"></a>

### 3.4.3 G07 四态施密特滞回状态机与 12 帧手算演练

拿到神经 VAD 输出的逐帧人声概率序列 $\{p_t\}$ 后，能否直接写一句 `if p_t >= 0.5: speech` 就完事？不行。真实人声在清擦音、连读过渡与气口处，概率常在 `0.40～0.55` 之间高频上下抖动；单阈值硬切会把一句话剁成七八段碎片（称作**颤振，Chatter**），还会漏掉起声前微弱的清辅音起头。

工业界消除颤振的标准方案，是借用电子电路中的**施密特触发器（Schmitt Trigger）双阈值滞回机制**，构建显式的**四态有限状态机（4-State FSM）**：`SILENCE`（静默）、`MAYBE_SPEECH`（起声确认中）、`SPEECH`（已确认语音）与 `HANGOVER`（尾音挂起等待）。定义高开启阈值 $\theta_{\mathrm{on}}$ 与低释放阈值 $\theta_{\mathrm{off}}$（满足 $\theta_{\mathrm{off}} < \theta_{\mathrm{on}}$），两者之间夹出一条宽度为 $\theta_{\mathrm{on}} - \theta_{\mathrm{off}}$ 的**滞回死区**：

$$
S_t =
\begin{cases}
\mathrm{SPEECH}, & S_{t-1} \in \{\mathrm{SILENCE},\, \mathrm{MAYBE}\} \;\land\; p_t \ge \theta_{\mathrm{on}} \;\land\; c_{\mathrm{sp}} + 1 \ge N_{\mathrm{sp}}, \\
\mathrm{MAYBE}, & S_{t-1} \in \{\mathrm{SILENCE},\, \mathrm{MAYBE}\} \;\land\; p_t \ge \theta_{\mathrm{on}} \;\land\; c_{\mathrm{sp}} + 1 < N_{\mathrm{sp}}, \\
\mathrm{SILENCE}, & S_{t-1} = \mathrm{MAYBE} \;\land\; p_t < \theta_{\mathrm{on}}, \\
\mathrm{SPEECH}, & S_{t-1} \in \{\mathrm{SPEECH},\, \mathrm{HANGOVER}\} \;\land\; p_t \ge \theta_{\mathrm{off}}, \\
\mathrm{SILENCE}, & S_{t-1} \in \{\mathrm{SPEECH},\, \mathrm{HANGOVER}\} \;\land\; p_t < \theta_{\mathrm{off}} \;\land\; c_{\mathrm{sil}} + 1 \ge N_{\mathrm{sil}}, \\
\mathrm{HANGOVER}, & S_{t-1} \in \{\mathrm{SPEECH},\, \mathrm{HANGOVER}\} \;\land\; p_t < \theta_{\mathrm{off}} \;\land\; c_{\mathrm{sil}} + 1 < N_{\mathrm{sil}}
\end{cases}
\tag{3-9}
$$

> **符号速译**：$S_t$ 为帧 $t$ 结束后的状态机状态（其中 $\mathrm{MAYBE}$ 简记 `MAYBE_SPEECH`）；$p_t \in [0, 1]$ 为当前帧神经 VAD 人声概率；$\theta_{\mathrm{on}}$ 为从静默进入或持续起声确认的高阈值；$\theta_{\mathrm{off}}$ 为维持发声或从挂起态拉回发声的低阈值；$c_{\mathrm{sp}}$ 与 $c_{\mathrm{sil}}$ 分别为当前连续达标帧计数与连续静音帧计数；$N_{\mathrm{sp}}$（`min_speech_frames`）为确认起声所需的连续达标帧数（滤除短瞬态脉冲）；$N_{\mathrm{sil}}$（`min_silence_frames`）为从挂起彻底收束断句所需的连续静音帧数（桥接句中短停顿）。

每当 `HANGOVER` 连续低分达到 $N_{\mathrm{sil}}$ 帧时，状态机闭合裸语音段 $[s_{\mathrm{onset}},\, t_{\mathrm{last}} + 1)$——注意结束端点回退至**最后一个实际激活帧** $t_{\mathrm{last}}$ 之后，而不是把整段挂起尾部的纯静音全包进去。随后对所有确认裸段统一施加前后对称保护带 $N_{\mathrm{pad}}$（`pad_frames`）并合并相邻或重叠区间，以兜住语音起头微弱的清爆破音与句尾气音：

$$
[\tilde{s}_m,\, \tilde{e}_m) = \left[\max(0,\, s_m - N_{\mathrm{pad}}),\; \min(T,\, e_m + N_{\mathrm{pad}})\right), \qquad
[\tilde{s}_{m-1},\, \tilde{e}_{m-1}) \cup [\tilde{s}_m,\, \tilde{e}_m) \;\text{if}\; \tilde{s}_m \le \tilde{e}_{m-1}
\tag{3-10}
$$

> **符号速译**：$[s_m, e_m)$ 为第 $m$ 条原始裸语音半开区间，$[\tilde{s}_m, \tilde{e}_m)$ 为加前后保护带并截断至总帧长 $[0, T]$ 后的最终输出区间；当满足 $\tilde{s}_m \le \tilde{e}_{m-1}$ 时，将两段合并为 $[\tilde{s}_{m-1},\, \max(\tilde{e}_{m-1},\, \tilde{e}_m))$。

![图159 声学 VAD 单阈值抖动与施密特滞回尾挂对比及延迟预算可行域冲突](../figures/fig159_ch11_vad_schmitt_empty_feasible.png)

*图 159 左栏直观对比单阈值硬切引发的语音碎片化抖动与施密特滞回状态机对弱音节及短停顿的平滑保护；右栏进一步揭示纯声学静音挂起的根本瓶颈——当用户需要保护 `400 ms` 句中思考停顿，同时端到端响应预算又卡死在 `500 ms` 以内时，纯声学计时陷入无解的空可行域，迫使系统向下一节的语义端点演进。*

**12 帧精确手算走查（与 [`codes/kernels/g07_vad_schmitt_fsm.py`](../codes/kernels/g07_vad_schmitt_fsm.py) 实跑完全一致）**：设超参为 $\theta_{\mathrm{on}} = 0.50$、$\theta_{\mathrm{off}} = 0.35$、$N_{\mathrm{sp}} = 2$、$N_{\mathrm{sil}} = 2$、$N_{\mathrm{pad}} = 1$，逐帧追踪以下 12 帧概率序列 `p = [0.10, 0.72, 0.12, 0.65, 0.78, 0.42, 0.20, 0.68, 0.55, 0.15, 0.10, 0.08]`：

| 帧号 $t$ | 概率 $p_t$ | 门槛判定 | 新状态 $S_t$ | 计数器与区间关键动作 |
|---:|---:|---|---|---|
| `0` | `0.10` | $< 0.50$ | `SILENCE` | 初始静默 |
| `1` | `0.72` | $\ge 0.50$ | `MAYBE_SPEECH` | 瞬态脉冲触发试探：`onset=1, sp=1 < 2` |
| `2` | `0.12` | $< 0.50$ | `SILENCE` | **单帧咔哒被拒**，清空 `onset` 与 `sp=0` |
| `3` | `0.65` | $\ge 0.50$ | `MAYBE_SPEECH` | 真语音起头：`onset=3, sp=1` |
| `4` | `0.78` | $\ge 0.50$ | `SPEECH` | `sp=2 >= 2` 升格确认，`last_active=4` |
| `5` | `0.42` | $\in [0.35, 0.50)$ | `SPEECH` | **落入滞回带且 $\ge \theta_{\mathrm{off}}$，弱音节保活**，`last_active=5` |
| `6` | `0.20` | $< 0.35$ | `HANGOVER` | 句中短停顿挂起：`sil=1 < 2`（不急于断句） |
| `7` | `0.68` | $\ge 0.35$ | `SPEECH` | **从挂起无缝恢复**，清零 `sil=0`，`last_active=7` |
| `8` | `0.55` | $\ge 0.35$ | `SPEECH` | 持续语音，`last_active=8` |
| `9` | `0.15` | $< 0.35$ | `HANGOVER` | 句尾静音开始：`sil=1 < 2` |
| `10` | `0.10` | $< 0.35$ | `SILENCE` | `sil=2 >= 2` 闭合裸段 **`[3, 9)`**，回退至 `last_active+1=9` |
| `11` | `0.08` | $< 0.50$ | `SILENCE` | 保持静默 |

最后对裸段 `[3, 9)` 施加前后 `pad_frames = 1` 对称保护带，得到最终输出区间 **`[(2, 10)]`**。短短 12 帧把四态滞回机的全部护栏一次性验证完毕：帧 1 的孤立敲击被拦在门外，帧 5 处于 `0.42` 的弱音节靠滞回带保住了连续性，帧 6 的句中短停顿靠挂起态成功桥接而未被劈成两截。运行 `codes/kernels/g07_vad_schmitt_fsm.py` 内置 32 帧 `run_demo()`（$\theta_{\mathrm{on}}=0.50, \theta_{\mathrm{off}}=0.35, N_{\mathrm{sp}}=3, N_{\mathrm{sil}}=5, N_{\mathrm{pad}}=1$），同样会精准拒识 `[3, 4]` 两帧瞬态脉冲、保留 `[13, 14]` 弱音节、桥接 `[15, 17]` 三帧停顿，输出唯一裸段 `[8, 22)` 与保护带区间 `[7, 23)`（各态计数：`SILENCE=12, MAYBE_SPEECH=4, SPEECH=9, HANGOVER=7`）。

<a name="sec-3-4-4"></a>

### 3.4.4 三层端点联防与向语义端点演进（Smart-Turn v3 与 LiveKit Turn Detector）

即便把声学 VAD 状态机调校到极致，它依然存在一条无法靠声学本身突破的物理天花板：**声学 VAD 只能测出“嘴闭上了多久”，无法判断“意思说完没有”**。设想用户说：“帮我订一张明天下午去上海的……（停顿 `600 ms` 想航班号）……虹桥机场的机票。”若把 `min_silence_frames` 设短至 `300 ms`，助手在“去上海的”之后立刻抢话打断；若为了容忍思考停顿把静音门槛拉长到 `1,200 ms`，每一句干脆利落的短指令（如“打开空调”）都要白白傻等 `1.2 s`，交互体验立刻变得迟钝。

现代实时语音助手（Voice Agent）因此构建了**声学—韵律—语义三层联防端点体系**，用极低开销动态伸缩挂起窗口：

- **第一层 · 声学 VAD（`10～32 ms` 粒度）**：由 Silero-VAD / FireRedVAD / FSMN-VAD 等担任毫秒级第一道哨兵，负责过滤纯静音、检测起声与瞬时打断，并给出候选停顿触发点。
- **第二层 · 声学-韵律端到端轮次判别（`Smart-Turn v3`）**：当第一层检测到短暂静默（例如 `150～200 ms`）时，无需等待上游 ASR 输出文本，直接截取最近数秒音频送入基于 Whisper Tiny 编码器微调的端到端话轮完结分类器（开源 `Smart-Turn v3` 的 INT8 量化权重文件仅约 `8 MiB`，FP32 约 `32 MiB`，支持多语言且 CPU 推理仅需十余毫秒）。它通过句尾语调是**降调收束**还是**平/升调悬停**、语速是否拖长等纯声学韵律线索，瞬间给出完结概率 $p_{\mathrm{turn}}^{\mathrm{ac}}$。
- **第三层 · 文本-语义轮次预测（`LiveKit Turn Detector v1 → v1.1`）**：在具备流式 ASR 中间文本的级联或半级联管线中，将当前最新部分转写送入极轻量因果语言模型（LiveKit Turn Detector 从首代纯英文 `v1` 演进至支持十余种语言含中文的 `v1.1`），输出话轮完结概率 $p_{\mathrm{turn}}^{\mathrm{sem}}$。遇到“帮我查一下……”这类语法未闭合残句时，$p_{\mathrm{turn}}^{\mathrm{sem}}$ 极低，调度器自动把声学挂起阈值从 `300 ms` 动态放宽至 `1,500 ms` 耐心等待；遇到“打开客厅灯”这类语义完结句时，立刻把等待压短至 `150～200 ms` 极速提交回复。

把三层联防写成一条清晰的动态挂起时间映射，即可在代码里把“不抢话”与“不傻等”同时握在手里：

$$
T_{\mathrm{hang,dyn}} = T_{\mathrm{min}} + \left(1 - p_{\mathrm{eou}}\right)\,\left(T_{\mathrm{max}} - T_{\mathrm{min}}\right), \qquad
p_{\mathrm{eou}} = w_{\mathrm{ac}}\, p_{\mathrm{turn}}^{\mathrm{ac}} + (1 - w_{\mathrm{ac}})\, p_{\mathrm{turn}}^{\mathrm{sem}}
\tag{3-11}
$$

> **符号速译**：$p_{\mathrm{eou}} \in [0, 1]$ 为融合声学韵律完结度 $p_{\mathrm{turn}}^{\mathrm{ac}}$ 与语义完结度 $p_{\mathrm{turn}}^{\mathrm{sem}}$ 的综合话轮结束概率（$w_{\mathrm{ac}} \in [0, 1]$ 为融合权重，纯音频无 ASR 文本时取 $w_{\mathrm{ac}} = 1$）；$T_{\mathrm{min}}$ 与 $T_{\mathrm{max}}$ 为允许的最短与最长静音挂起时长（例如 `160 ms` 与 `1,400 ms`）。当 $p_{\mathrm{eou}} = 0.95$（说完降调且句意完整）时，等待缩短至 `222 ms`；当 $p_{\mathrm{eou}} = 0.10$（句中卡壳停顿）时，自动放宽至 `1,276 ms`。

![图47 声学 VAD 静音计时与韵律/语义端点检测的 ROC 与响应延迟权衡曲线](../figures/fig47_ch09_vad_vs_eot_roc.png)

*图 47 对比纯声学固定静音计时与引入韵律/语义轮次预测（EOT）后的帕累托前沿：在同等误打断率约束下，三层联防能把平均收尾等待时间压缩数百毫秒，直接释放给下游大模型首字生成预算。*

更进一步，在原生全双工语音大模型中，离散“说完再切”的端点检测本身会演进为连续时间双流预测——模型像人类听众一样在边听边说的同时预测双方未来发声走势（如语音活动投影 VAP `arXiv:2205.09812`、TurnGPT `arXiv:2010.10874` 与双流原生模型）。关于全双工重叠判别、附和保流（Backchannel Hold）与真实打断回滚的完整推导，留待**卷三第 18 章**系统展开。

> **交互实测与 10 秒可听反例**：展开下方 **Lab 4** 交互工作台，拖动 `VAD 静音等待` 滑块或一键切换 `FireRedVAD (0.6M DFSMN · 160 ms)` 预设，直观观察端点等待如何直接占据级联语音交互延迟的大头；同时在终端运行 `.venv/bin/python scripts/omni_lab.py toy 07`（对应 [`codes/toys/toy07_duplex_collision.py`](../codes/toys/toy07_duplex_collision.py)），亲耳对比“朴素能量 VAD 把用户正常‘嗯嗯’附和词误判为打断、粗暴将助手声音砍到 4%”与“动态多特征判别保流”的巨大听感落差。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1&amp;tab=vad_aec" data-sim-title="Lab 4 · 端到端语音交互延迟拆解、VAD 端点与双工打断实验室">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 4 前端门控与全双工延迟实验室——声学 VAD 等待、AEC 回声与级联/双工预算对比
      <span class="sim-embed-sub">按需加载 · 实时拖动 VAD 静音等待时长、切换 FireRedVAD 预设与嘈杂咖啡馆开关，量化拆解端点等待对首包响应时间的影响</span>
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

## 3.5 失效边界总账、前端门控选型矩阵与配套习题

<a name="sec-3-5-1"></a>

### 3.5.1 本章核心机制失效边界总账

下表汇总本章四道门控机制的典型失效红线与工程排查口径。所有依赖噪声或回声统计估计的前端模块，都必须以双路隔离和合规核查为前提落地。

| 前端门控模块 | 一句话可证伪失效边界 | 工程排查与补救措施 |
|---|---|---|
| **过减谱减与纯实数掩码** | $\alpha_{\mathrm{os}}=3.0, \beta_{\mathrm{fl}}=0$ 时纯噪区残余谱峰度飙至 `150.36` 产生音乐噪声；`< 0 dB` 低信噪比下带噪相位锁死听感上界 | 改用判决引导维纳滤波或复数深度滤波（DeepFilterNet3），设置合理衰减上限 |
| **盲目单路神经降噪** | 把强降噪直接串联在编码器之前会诱发 `SE-ASR Mismatch` 且令全模态模型丧失环境警报与副语言感知 | 强制执行 **AEC 后双路分叉**：A 路直通/轻混湿供编码器，B 路强增强供 VAD/KWS |
| **无 SRO 对齐的线性 AEC** | `62.5 ppm` 采播时钟漂移会在数秒内令线性自适应滤波器相位失锁，导致扬声器回声周期性反弹自打断 | 前端先做 SRO 同步重采样，再级联神经残余抑制（Align-CRUSE / Align-ULCNet） |
| **无 Pre-roll 的唤醒交接** | 唤醒确认滞后 `120～250 ms` 时再开麦推流，One-Shot 连读指令首字被系统性截断 | 常驻 `0.5 s`（`15.63 KiB`）至 `1.75 s`（`54.69 KiB`）A 路环形预缓冲并突发追平 |
| **单阈值能量 VAD 与许可漏检** | 能量门控遇键盘/咳嗽即误触发，单阈值概率切碎弱音节；将 `TEN-VAD` 误当作普通 `Apache-2.0` 上线会触发合规风险 | 改用神经人声概率 + 四态施密特滞回机 + 语义端点联防；明确核查 `TEN-VAD` 的 **`L08` 非 OSI 限制**（禁止终端/端侧设备部署，且禁止与声网 Agora 竞争） |

<a name="sec-3-5-2"></a>

### 3.5.2 四类典型业务场景前端门控选型矩阵

| 业务场景 | AEC 与双路分叉配置 | 唤醒与预缓冲方案 | 声学与语义端点组合 |
|---|---|---|---|
| **全模态实时 Voice Agent（手机 / 网页）** | 线性 AEC + Align-ULCNet / 硬件 AEC；A 路直通（$\eta_{\mathrm{wet}}=0$）入全模态编码器 | 按键或可选端侧 WeKws + `0.5 s` A 路 Pre-roll | Silero-VAD / FireRedVAD（商用先核法务再评 `TEN-VAD`）+ Smart-Turn v3 + LiveKit Turn Detector v1.1 |
| **智能音箱 / 车载座舱（常开远场唤醒）** | 多麦阵列先波束成形（见卷六）+ SRO 对齐 + 神经 AEC；A/B 双路分叉 | 端侧 BC-ResNet / WeKws（`<= 0.1 FA/h`）+ `1.75 s` 环形缓冲 + 云端复核 | B 路经 DeepFilterNet3/GTCRN 后送 FireRedVAD（mVAD 滤除车内音乐歌声） |
| **离线会议 / 播客长音频转写** | 无需实时 AEC（已录制完） | 无需 KWS | FSMN-VAD 或 FireRedVAD 批量切段，配四态滞回与对称保护带防止切头去尾 |
| **超低功耗可穿戴 / MCU 离线指令** | 单核轻量线性 AEC 或半双工切换 | MatchboxNet / BC-ResNet（`< 100 K` 参）+ `55 KiB` 静态 SRAM 环形队列 | 极轻因果 GTCRN（`< 50 K` 参）+ 轻量帧级神经 VAD + 本地固定词表 |

> **接力棒 → 卷一第 4 章**：经过本章的四道前端门控，原始声波已经剥离了自身扬声器回声、滤除了无人静音并守住了 A 路全模态声学细节，以洁净对齐的 `100 Hz` 梅尔频谱形态稳稳抵达编码器门口。接下来[第 4 章 · 现代连续音频编码器主干与跨模态模长校准](05_neural-bridge-continuous-encoders.md)将拆开语音识别与全模态模型最核心的“听觉皮层”：对比 `Conformer`、`Cache-Aware FastConformer`、`Zipformer` 与三代 `AuT` 动态窗如何把 `100 Hz` 声学帧压缩成 `25 / 12.5 / 6.25 Hz` 的高密度表征，并解决连续音频并入 Pre-RMSNorm 大语言模型残差主干时的模长校准难题。

---

### 本章配套习题题干（E03-01 ～ E03-06）

> 下列 6 道分阶练习覆盖本章全部核心推导与前端工程账本，配套零 GPU 参考实现见 [`codes/kernels/g06_spectral_wiener_se.py`](../codes/kernels/g06_spectral_wiener_se.py) 与 [`codes/kernels/g07_vad_schmitt_fsm.py`](../codes/kernels/g07_vad_schmitt_fsm.py)，完整分步解析收录于卷七独立习题册。

- <a id="q-e03-01"></a>**E03-01（★☆☆ · 维纳增益与信噪比单调性口算）**：依据式 `(3-3)` 的频域维纳增益 $G(\xi) = \xi / (1 + \xi)$，手工计算先验信噪比 $\xi \in \{0, 0.25, 1, 3, 9\}$ 时的增益值与对应输入分贝值 $10\log_{10}\xi$（$\xi > 0$），并解释为何当 $\xi = 1$（`0 dB`）时幅度只衰减至 `0.5` 而非 `0`。调用 `g06_spectral_wiener_se.wiener_gain` 复核结果。
- <a id="q-e03-02"></a>**E03-02（★★☆ · 过减音乐噪声峰度与判决引导平滑对照）**：运行 `codes/kernels/g06_spectral_wiener_se.py` 中的 `spectral_subtraction_enhance` 与 `wiener_enhance_signal`，在同一输入信号上扫描过减系数 $\alpha_{\mathrm{os}} \in \{1.0, 1.5, 2.5, 3.0\}$（分别设 $\beta_{\mathrm{fl}} = 0.0$ 与 $\beta_{\mathrm{fl}} = 0.02$），记录语音段输出 SNR、纯噪区触底率与残余谱峰度变化，结合分布长尾解释为何加大谱下限 $\beta_{\mathrm{fl}}$ 能换来峰度下降但牺牲纯噪段抑噪深度。
- <a id="q-e03-03"></a>**E03-03（★★☆ · AEC 后双路分叉与混湿比边界设计）**：某车载全模态语音助手同时承担“指令识别 + 车外救护车警笛提醒 + 远场唤醒”三项任务。请画出 AEC 出口后的 A/B 双路分叉信号流图，说明 A 路混湿权重 $\eta_{\mathrm{wet}}$ 与 DeepFilterNet3 的 `atten_lim_db` 各自应如何设定，并给出一条可在离线测试集上证伪“单路强降噪无损”假设的对照实验方案。
- <a id="q-e03-04"></a>**E03-04（★★☆ · 唤醒误报折算与 Pre-roll 环形缓冲精确容量）**：一台 `16 kHz / 16-bit` 双通道采集的智能音箱运行 `100 Hz` 帧率 KWS，要求在 `24` 小时客厅压力测试中误唤醒不超过 `2` 次（记 `FA/h` 上限），且支持最长 `1.2 s` 唤醒词、`0.20 s` 确认滞后与 `0.5 s` Pre-roll 连读无吞字。请计算允许的等效事件级 `FA/h`、单通道与双通道环形预缓冲各自所需的精确二进制字节数（`KiB`），并说明为何 Pre-roll 必须缓存 A 路而非 B 路音频。
- <a id="q-e03-05"></a>**E03-05（★★☆ · G07 四态施密特滞回机逐帧追踪）**：给定 12 帧概率序列 `[0.10, 0.72, 0.12, 0.65, 0.78, 0.42, 0.20, 0.68, 0.55, 0.15, 0.10, 0.08]`，保持 $\theta_{\mathrm{on}}=0.50, \theta_{\mathrm{off}}=0.35, N_{\mathrm{sp}}=2, N_{\mathrm{sil}}=2, N_{\mathrm{pad}}=1$，先验证输出为 `[(2, 10)]`；随后将参数修改为单阈值模式（$\theta_{\mathrm{on}}=\theta_{\mathrm{off}}=0.50, N_{\mathrm{sp}}=1, N_{\mathrm{sil}}=1, N_{\mathrm{pad}}=0$）重新逐帧手算，对比前后输出的语音段数量差异并用 `g07_vad_schmitt_fsm.schmitt_vad_fsm` 校验。
- <a id="q-e03-06"></a>**E03-06（★★★ · 三层端点联防延迟预算与许可证合规审计）**：对照式 `(3-11)`，设声学 VAD 步长 `10 ms`、最短挂起 `T_min = 160 ms`、最长挂起 `T_max = 1,400 ms`、融合权重 `w_ac = 0.4`。分别计算“干脆指令（$p_{\mathrm{turn}}^{\mathrm{ac}} = 0.90, p_{\mathrm{turn}}^{\mathrm{sem}} = 0.95$）”与“思考卡壳（$p_{\mathrm{turn}}^{\mathrm{ac}} = 0.25, p_{\mathrm{turn}}^{\mathrm{sem}} = 0.10$）”下的动态等待时长；同时为一家计划开源商用语音助手的创业团队撰写一份 150 字以内的四款声学 VAD（Silero-VAD / TEN-VAD / FireRedVAD / FSMN-VAD）选型与许可证合规建议。

---

## 原始资料与延伸阅读

1. **经典增强与处理失真**：Boll, S. F. (1979), *Suppression of Acoustic Noise in Speech Using Spectral Subtraction*, IEEE TASSP; Ephraim, Y. & Malah, D. (1984), *Speech Enhancement Using a Minimum Mean-Square Error Short-Time Spectral Amplitude Estimator*, IEEE TASSP; Iwamoto, K. et al. (2022), *How Bad Are Artifacts?: Analyzing the Impact of Speech Enhancement Errors on ASR* ([arXiv:2201.06685](https://arxiv.org/abs/2201.06685)); Sato, H. et al. (2024), *Rethinking Processing Distortions: Disentangling the Impact of Speech Enhancement Errors on Speech Recognition Performance* ([arXiv:2404.14860](https://arxiv.org/abs/2404.14860))。
2. **现代神经语音增强与轻量化**：Schröter, H. et al. (2022), *DeepFilterNet* ([arXiv:2110.05588](https://arxiv.org/abs/2110.05588)); Schröter, H. et al. (2022), *DeepFilterNet2* ([arXiv:2205.05474](https://arxiv.org/abs/2205.05474)); Schröter, H. et al. (2023), *DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement* ([arXiv:2305.08227](https://arxiv.org/abs/2305.08227)); Rong, X. et al. (2024), *GTCRN: A Speech Enhancement Model Requiring Ultralow Computational Resources*, ICASSP 2024; *Ultra-Low Latency Speech Enhancement - A Comprehensive Study* ([arXiv:2409.10358](https://arxiv.org/abs/2409.10358))。单/多说话人分离参照：MossFormer2 ([arXiv:2312.11825](https://arxiv.org/abs/2312.11825)); TF-GridNet ([arXiv:2211.12433](https://arxiv.org/abs/2211.12433))。
3. **神经回声消除（AEC）**：Cutler, R. et al. (2021), *ICASSP 2021 Acoustic Echo Cancellation Challenge* ([arXiv:2009.04972](https://arxiv.org/abs/2009.04972)); Westhausen, N. L. & Meyer, B. T. (2021), *Acoustic Echo Cancellation with the Dual-Signal Transformation LSTM Network (DTLN-aec)* ([arXiv:2010.14337](https://arxiv.org/abs/2010.14337)); Braun, S. et al. (2022), *Align-CRUSE: Neural Acoustic Echo Cancellation with Implicit Alignment*, Interspeech 2022; *Align-ULCNet* ([arXiv:2410.13620](https://arxiv.org/abs/2410.13620))。
4. **端侧唤醒词检测（KWS）**：Majumdar, S. & Ginsburg, B. (2020), *MatchboxNet: 1D Time-Channel Separable Convolutional Neural Network Architecture for Speech Commands Recognition*, Interspeech 2020; Kim, B. et al. (2021), *Broadcasted Residual Learning for Efficient Keyword Spotting (BC-ResNet)*, Interspeech 2021; Wang, J. et al. (2022), *WeKws: A Production-First Keyword Spotting Toolkit*; openWakeWord 开源项目与 Picovoice Porcupine 官方文档。
5. **声学 VAD 与语义轮次检测**：Zhang, S. et al. (2018), *Deep-FSMN for Large Vocabulary Continuous Speech Recognition*, ICASSP 2018; Gao, Z. et al. (2023), *FunASR: A Fundamental End-to-End Speech Recognition Toolkit*, Interspeech 2023; Xu, K. et al. (2026), *FireRedASR2S* ([arXiv:2603.10420](https://arxiv.org/abs/2603.10420)); Kumar, A. et al. (2026), *Window Size Matters: Benchmarking Voice Activity Detectors in Noise* ([arXiv:2610.14607](https://arxiv.org/abs/2610.14607)); Ekstedt, E. & Skantze, G. (2020/2022), *TurnGPT* ([arXiv:2010.10874](https://arxiv.org/abs/2010.10874)) 与 *Voice Activity Projection (VAP)* ([arXiv:2205.09812](https://arxiv.org/abs/2205.09812)); Silero-VAD、TEN-VAD、Smart-Turn v3 与 LiveKit Turn Detector 官方仓库。
