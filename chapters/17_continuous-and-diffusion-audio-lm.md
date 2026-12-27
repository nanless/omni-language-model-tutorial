# 第 17 章 · 扩展专题 Ⅰ：无 Tokenizer 连续潜空间与离散扩散音频语言模型

🌐 **简体中文** ｜ [English](../chapters_en/17_continuous-and-diffusion-audio-lm.md)

> **卷二定位与阅读建议**：本章属于**本书《卷二 · 前沿扩展专题》独立进阶章节（不影响卷一主干顺读，按研究/业务方向选修）**，预计精读耗时 **45～60 分钟**（资料截止：`2026-12-25`）。
>
> - **前置衔接**：默认已掌握[第 3 章](03_neural-codecs-tokenizers.md)神经编解码、[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2)连续流匹配语音合成及[第 12～14 章](12_multimodal-sft-and-preference.md)偏好对齐与流式推理基础。
> - **导读路径**：聚焦四条核心机理——**连续香农容量**（§17.1）、**$\sigma$-VAE 稳态走廊与 1 步流映射蒸馏**（§17.2）、**块扩散 KV 复用与 VRPO 降方差**（§17.3）及**稳定性界推导**（§17.4，首遍可略读）；季度性能对比、旗舰名录与四层许可详见[生态与合规总库](../site/ecosystem.html#tab-sota)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)。
> - **代码与交互联动**：零 GPU 代码核与试听音频沿用历史编号 `ch16`（入口 [`chapter16_experiments.py`](../codes/chapters/ch16/chapter16_experiments.py)、音频 [`generate_ch16_audio.py`](../codes/chapters/ch16/examples/generate_ch16_audio.py)）；正文题号与统一 CLI `omni_lab.py` 均使用 `E17-01`～`E17-14`，配套交互沙盒为 [Sim-14 微模拟器](../assets/readme/lab/sim14_masked_diffusion_lm.html)与 [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html)。

写完一段 10 秒配音，突然发现第 4 秒念错了一个词——传统自回归语音大模型像老式打字机，只能从左往右逐格敲字，无法原地改词并贴合前后语调；与此同时，把连续声波压成离散 token 如同把油画转为马赛克，码本太少会听出发扁的金属味，叠到 8 层又拖慢推理速度。本章承接[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2)的连续流匹配语音合成，系统剖析**范式 F（Paradigm F）**打破这两道天花板的两条正交路径：

- **路线 F-A（无 Tokenizer 连续潜空间 LM）**：取消离散 VQ/RVQ 瓶颈，由因果主干直接驱动连续采样头（代表机理：MELLE、VibeVoice 的 $\sigma$-VAE、CALM / Pocket-TTS 的 1 步流映射与 VoxCPM2 非对称编解码）；
- **路线 F-B（吸收态掩码离散扩散与块扩散）**：将单向自回归改为双向并行解蔽与块间因果 KV 缓存（代表机理：吸收态 ELBO、块扩散 BD3-LM 与 VRPO 对偶对齐）。

### 本章核心符号与统一时间轴约定

为了彻底理顺连续扩散、流匹配与离散掩码扩散三类文献中容易撞车的反向时间轴，本章全篇仅保留**两套统一流时间符号**：

- **正向生成时间 $\tau \in [0, 1]$**：$\tau = 0$ 为纯高斯噪声，$\tau = 1$ 为干净声学目标，ODE / LSD 流映射推理沿 **$\tau: 0 \to 1$** 正向前进（与[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2)的 OT-CFM 一致）。
- **逆向加噪 / 掩码时间 $\tau_{\mathrm{rev}} \in [0, 1]$**：$\tau_{\mathrm{rev}} = 0$ 为干净数据，$\tau_{\mathrm{rev}} = 1$ 为纯高斯噪声（DDPM）或全吸收态 `[M]`（掩码离散扩散），去噪与解蔽推理统一沿 **$\tau_{\mathrm{rev}}: 1 \to 0$** 反向推进（对应配图与[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)中的 $\tau_{\mathrm{ddpm}}$ / $\tau_{\mathrm{mask}}$）。

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $C_{\mathrm{frame}},\ R_{\mathrm{cont}}$ | 连续潜帧单帧有效香农容量（`bits/frame`）与等效码率（`bps`） | §17.1.1 |
| $\boldsymbol{\mu}_t,\ \boldsymbol{\sigma}_t,\ \mathcal{L}_{\mathrm{flux}}$ | 变分高斯头均值、标准差与防帧停滞的负 $L_1$ 频谱通量损失 | §17.2.1 |
| $\sigma_{\mathrm{inj}},\ \lambda_{\mathrm{cl}},\ \sigma_{\min},\ \sigma_{\max}$ | $\sigma$-VAE 注入噪声尺度、闭环误差谱半径（$\lvert\lambda_{\mathrm{cl}}\rvert<1$ 稳定）及双级安全走廊上下界 | §17.2.2 |
| $f_\phi(\cdot,\tau_{\mathrm{src}},\tau_{\mathrm{dst}},\mathbf{h}_t)$ | LSD 双时间流映射头，把多步弯曲 ODE 压成 1 步直达弦线 | §17.2.3 |
| $\bar{\alpha}_{\tau_{\mathrm{rev}}},\ w(\tau_{\mathrm{rev}})$ | 逆向时间下的原词留存概率与连续时间 ELBO 失效率配重 | §17.3.1 |
| $B_{\mathrm{blk}},\ S_{\mathrm{blk}}$ | 块扩散单块宽度与块内并行解蔽步数（块间锁 KV，块内双向） | §17.3.2 |
| $N_{\mathrm{mc}},\ \rho$ | VRPO 固定前向预算与对偶配对相关系数（$\rho < 0$ 时净降方差） | §17.3.3 |

---

<a name="sec-17-1"></a>

## 17.1 为何突破离散 Tokenizer：连续香农容量与范式 F 全景

<a name="sec-17-1-1"></a>

### 17.1.1 物理与信息论直觉：离散音频 Tokenizer 的三重代价与连续香农容量

为迁就语言模型的上下文长度而压低帧率与码本数时，离散化本身的三重代价会同时暴露：第一是**不可逆的速率—失真天花板**，$f_r$ 帧率配 $Q$ 层词表 $V_q$ 的每帧容量被锁死在 $\sum_{q=1}^Q \log_2 V_q$ 比特以内，超低码率方案会抹去细腻气声、混响空间与高频擦音；第二是**多码本展开带来的延迟与带宽墙**，展平 8～16 层码本使上下文膨胀 $Q$ 倍，延迟模式引入 $(Q-1)$ 帧固有滞后，深度子网每帧串联小矩阵访存又在低批量推理下受困于显存带宽；第三是**直通估计器（STE）梯度偏差与码本坍缩**，硬查表将连续基频与共振峰切碎为台阶跳变。

以 `24 kHz` 语音、`12.5 Hz` 帧率（每帧 `80 ms`，`10 s` 共 `125` 帧）为例，横向对比 8 码本离散流与 32 维连续潜流（对应 `E17-01`）：

| 账本维度 | 8-RVQ 离散流（Mimi 口径，$V_q=2{,}048$） | 32 维连续潜流（CALM 口径，`20 dB` SNR） |
|---|---|---|
| **`10 s` 主干序列长** | 展平 `1,000` token（膨胀 `8×`） | 仅 **`125` 帧**（每帧占 1 槽） |
| **延迟模式固有滞后** | $(8 - 1)\times 80 = \mathbf{560\ \mathrm{ms}}$ | **`0 ms`**（无码本级联滞后） |
| **单帧有效信息容量** | $8\times 11 = \mathbf{88\ \mathrm{bits/frame}}$ | **`106.53 bits/frame`**（式 17-1） |
| **等效信息码率** | `1,100.0 bps` | **`1,331.6 bps`**（达离散流 `1.21×`） |

32 维 `float32` 向量表面占 `1,024` 比特，为何要按信噪比算有效容量？因为 VAE 注入噪声、编码失真与预测不确定性共同构成等效高斯底噪，把每维可分辨状态数约束在香农信道容量之内。将 `20 dB` 换算为线性功率比 $\mathrm{SNR} = 10^{20/10} = 100$，按每维实值高斯通道容量 $\frac{1}{2}\log_2(1+\mathrm{SNR})$ 叠加 $D$ 维，可得单帧容量与等效码率：

$$\begin{aligned}
C_{\mathrm{frame}} &= \frac{D}{2}\log_2\!\bigl(1 + \mathrm{SNR}\bigr) = 16 \times \log_2(101) \approx 106.53\ \mathrm{bits/frame}, \\
R_{\mathrm{cont}} &= f_r\,C_{\mathrm{frame}} \approx 1{,}331.6\ \mathrm{bps}
\end{aligned} \tag{17-1}$$

式中 $D = 32$ 为单帧连续潜向量维数，$\mathrm{SNR} = 100$ 为线性功率信噪比，$f_r = 12.5\ \mathrm{Hz}$ 为帧率。单个连续向量在不拉长主干序列、不引入码本滞后的前提下，有效容量已超越 8 层离散流。

> **即学即听 17-A `[真实人声母源衍生]`：连续真实语音 vs. 粗量化金属蜂鸣（共享导出增益 `1.0752`，试听前请调低音量）**
>
> 两段 `2.56 s` 音频均源自真实英文男声母源（`en_male_clean.wav`）。第二段每 `80 ms` 做 `12.5 Hz` 四质心粗量化与 `3.6 kHz` 窄带截断，再叠加幅度取整与 `4.65 / 5.45 / 6.35 kHz` 高频蜂鸣（仅粗量化、仅蜂鸣与叠加的对数梅尔 RMSE 依次为 `8.87`、`4.23` 与 `4.49`）：
>
> | 试听音频 | 关键时间戳与听觉定位 | 对数梅尔 RMSE | 物理诊断 |
> |---|---|---:|---|
> | [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav) | `0.00–2.56 s` 真实男声干声参考 | `0.00` | 自然基频起伏与连续频谱包络 |
> | [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav) | 重点听 `0.58–2.02 s` 音色台阶与高频金属蜂鸣 | `4.49` | 超低码率粗谱塌缩叠高频失真 |

<a name="sec-17-1-2"></a>

### 17.1.2 范式 F 双路线坐标与架构对照

| 维度 | 范式 C/D（离散 AR） | 范式 E（Thinker–Talker） | 路线 F-A（连续潜空间 LM） | 路线 F-B（吸收态离散扩散 LM） |
|---|---|---|---|---|
| **音频表征** | 单/多码本 RVQ / Split-RVQ | 连续输入 + 多码本输出 | 连续梅尔谱或 AudioVAE / $\sigma$-VAE | 离散 token + `[M]` 吸收态 |
| **序列化方式** | 左到右自回归 | Thinker 文本 + Talker 因果 | 因果主干 + 逐帧/逐块连续头 | 全序列双向并行解蔽，或**块扩散** |
| **核心瓶颈** | 码本坍缩、深度访存与长漂移 | 双 KV 调度与跨系统对齐 | **连续暴露偏差**、多峰模糊与 NFE | 流式约束、ELBO 方差与 **VRPO** |
| **原位编辑** | 单向掩码难看右侧韵律 | 依赖局部重合成 | 局域流匹配可补全，主干仍单向 | **原生零样本无缝插删替换** |

![图132 范式 F 无 Tokenizer 连续潜空间双架构对照：左栏 Kyutai CALM / Pocket-TTS（12.5 Hz 连续 Mimi-VAE + LSD 单步流映射头），右栏 Microsoft VibeVoice（7.5 Hz 双路 σ-VAE + 4 层流式扩散头，对比自回归 MELLE）](../figures/fig132_concept_continuous_lm_calm_vibevoice.png)

**图 132** 并列展示了路线 F-A 的两种主力工程解：左栏 `(a)` 的 Kyutai CALM / Pocket-TTS 去掉 Mimi 的 RVQ，让 `12.5 Hz` 连续潜向量进入因果 LM，再由 1 步 LSD 流映射头跨越弯曲 ODE 轨迹直达下一帧，同时规避 MSE 均值掉进双峰死谷；右栏 `(b)` 的 Microsoft VibeVoice 凭借 `7.5 Hz` 超低帧率把 90 分钟播客压进 `40.5k` 帧（稳落 `64K` 上下文预算），并用 $\sigma$-VAE 将编码器后验标准差 $\sigma_\phi$ 锁在稳态带内以抑制自回归漂移（注意右下小图追踪的是编码器后验标准差，与下文图 72(a) 向上发散的预测误差曲线物理量互逆）。

> **失效边界**：若业务核心是 `< 500 bps` 弱网语音传输或直接复用现成 `vLLM` 离散推理内核，低帧率离散编解码器（第 3 章）在工程兼容性上依然占优；未加噪声正则的连续自回归模型在长句上反而比离散采样更早失稳漂移。

---

<a name="sec-17-2"></a>

## 17.2 无 Tokenizer 连续潜空间音频语言模型（MELLE、$\sigma$-VAE、LSD 与非对称 VAE）

当语言模型直接输出连续向量 $\mathbf{z}_t \in \mathbb{R}^D$ 时，三个在离散世界里被词表掩盖的难题立即浮出水面：**单峰均值模糊与帧停滞**、**开环连续暴露偏差**、以及**多峰采样的多步 NFE 延迟**。本节沿四级机理演进逐一拆解。

> **VAE 与 ELBO 101 垫脚石**：变分自编码器（VAE，Variational Autoencoder）不把语音压成固定单点，而是编码为带均值与方差的高斯分布 $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$ 再采样重建；证据下界（ELBO，Evidence Lower Bound）同时拉紧重建保真与后验贴近先验两根绳，防止潜空间塌缩成零方差薄刃。

![图 17-ARCH-1：无 Tokenizer 连续潜空间自回归与掩码离散扩散双路线全景（MELLE / VibeVoice / CALM / VoxCPM2 / DIFFA-2 / BD3-LM）](../figures/svg/svg_arch_ch17_continuous_diffusion_full_map.svg)

**图 17-ARCH-1** 将范式 F 的六大代表系统按上下两栏收束为无 Tokenizer 连续潜空间自回归与吸收态掩码离散扩散两条正交主线。上栏展示连续化的四级推进：MELLE 以变分高斯与频谱通量破解 MSE 模糊，VibeVoice 以 `7.5 Hz` $\sigma$-VAE 稳住 `116.5 min` 长音频走廊，CALM / Pocket-TTS 凭 1 步拉格朗日自蒸馏（LSD）流映射在 CPU 上跨过实时红线，VoxCPM2 则靠非对称 AudioVAE 与局域流匹配实现 `16 → 48 kHz` 三倍超分。下栏刻画离散扩散从全句双向解蔽（DIFFA-2，4 步准确率 `99.1%` 但 KV 缓存失效、长句首包 `455.7 ms`）向分块因果缓存（BD3-LM 块扩散与 LLaDA-TTS，块内并行、块间固化 KV，首包压至 `17.2 ms`）的流式演进。选型判据清晰：长音频高保真或端侧 CPU 实时合成优先选上栏连续路线，原位换词编辑与并行语音理解优先选下栏块扩散路线。

<a name="sec-17-2-1"></a>

### 17.2.1 连续自回归高斯似然与 MELLE 频谱通量（`arXiv:2407.08551`）

语音声学帧天生多峰：同一音节可以偏亮（$+1$）或偏暗（$-1$），确定性均方误差（MSE）输出正中间的均值 `0` 会把共振峰抹糊；同时相邻 `10 ms` 梅尔帧高度自相关，模型极易直接抄写上一帧 $\mathbf{y}_{t-1}^{\mathrm{gt}}$ 导致卡死拉长音。**MELLE**（`arXiv:2407.08551`）沿着 `主干隐状态 h_t → 变分头 (μ_t, ln σ_t^2) → 重参数化采样 z_t → 预细化 γ_t → PostNet ŷ_t` 的数据流，先以重参数化对角高斯头恢复随机性（预测对数方差保方差恒正）：

$$\bigl[\boldsymbol{\mu}_t,\; \ln\boldsymbol{\sigma}_t^2\bigr] = \mathbf{W}_G \mathbf{h}_t + \mathbf{b}_G, \qquad \mathbf{z}_t = \boldsymbol{\mu}_t + \boldsymbol{\sigma}_t \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \tag{17-2}$$

式中 $\mathbf{h}_t \in \mathbb{R}^d$ 为因果主干隐状态，$\mathbf{W}_G, \mathbf{b}_G$ 投影出均值 $\boldsymbol{\mu}_t$ 与对数方差 $\ln\boldsymbol{\sigma}_t^2$，$\odot$ 为逐元素乘积，$\boldsymbol{\epsilon}$ 为标准高斯噪声。若直接优化带自适应方差的负对数似然 $\mathcal{L}_{\mathrm{NLL}}$，模型会在难帧故意拉大方差 $\sigma_{t,d}^2$ 逃避误差惩罚，换来发糊的梅尔谱；因此 MELLE 改用 $L_1 + L_2$ 双支回归管准度，把解析 KL 先验中心架在真值帧 $\mathcal{N}(\mathbf{y}_t^{\mathrm{gt}}, \mathbf{I})$ 上锁住方差，并叠加带负号的**频谱通量损失** $\mathcal{L}_{\mathrm{flux}}$ 逼迫当前预测远离上一帧真值：

$$\begin{aligned}
\mathcal{L}_{\mathrm{MELLE}} &= \mathcal{L}_{\mathrm{reg}} + \lambda_{\mathrm{KL}}\,\mathcal{L}_{\mathrm{KL}} + \lambda_{\mathrm{flux}}\,\mathcal{L}_{\mathrm{flux}} + \lambda_{\mathrm{stop}}\,\mathcal{L}_{\mathrm{stop}}, \\
\mathcal{L}_{\mathrm{reg}} &= \sum_{t=0}^{T-1}\Big[\bigl\|\boldsymbol{\gamma}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_1 + \bigl\|\boldsymbol{\gamma}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_2^2 + \bigl\|\hat{\mathbf{y}}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_1 + \bigl\|\hat{\mathbf{y}}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_2^2\Big], \\
\mathcal{L}_{\mathrm{KL}} &= \frac{1}{2}\sum_{t=0}^{T-1}\sum_{d=1}^{D}\Big(\sigma_{t,d}^2 + \bigl(\mu_{t,d} - y_{t,d}^{\mathrm{gt}}\bigr)^2 - 1 - \ln\sigma_{t,d}^2\Big), \\
\mathcal{L}_{\mathrm{flux}} &= -\sum_{t=1}^{T-1}\bigl\|\boldsymbol{\mu}_t - \mathbf{y}_{t-1}^{\mathrm{gt}}\bigr\|_1
\end{aligned} \tag{17-4}$$

其中 $\mathbf{y}_t^{\mathrm{gt}}, \boldsymbol{\gamma}_t, \hat{\mathbf{y}}_t \in \mathbb{R}^D$ 分别为真实梅尔帧、预细化预测与 PostNet 细化预测，$\mathcal{L}_{\mathrm{stop}}$ 为帧末停止二元交叉熵，$\lambda_{\mathrm{KL}}, \lambda_{\mathrm{flux}}, \lambda_{\mathrm{stop}}$ 为非负平衡权重（原论文取 `0.1 / 0.5 / 1.0`）。在 `E17-02`（$24 \times 16$ 演化谱场）中，机械抄写上一帧的逐帧平均通量为 `0.00`、总损失达 **`8.28`**，动态跟随真值演化则将平均通量压至 **`-3.46`**、总损失骤降至 **`0.62`**。

以 4 维对角高斯单步手算为例：取 $\sigma = 0.5$（方差 `0.25`，单维常数项 $\frac{1}{2}\ln(2\pi\times 0.25) \approx 0.226\ \mathrm{nats}$），若四维观测与均值残差平方依次为 `0.04, 0.01, 0.04, 0.09`，则四维总负对数似然为 $4\times 0.226 + 0.18/0.50 = \mathbf{1.26\ \mathrm{nats}}$；而在式 `(17-4)` 中令 $\boldsymbol{\mu}_t = \mathbf{y}_t^{\mathrm{gt}}$、$\boldsymbol{\sigma}_t = \mathbf{1}$ 时解析 KL 精确归零，置零均值时 KL 升至 `4.46`。

> **失效边界**：单峰对角高斯头在强情绪与复杂多峰韵律处仍有平滑妥协；若缺乏下节的 $\sigma$-VAE 噪声护栏，长句开环自回归很快发生暴露偏差漂移。

<a name="sec-17-2-2"></a>

### 17.2.2 $\sigma$-VAE 双级香农走廊与逐 token 扩散（VibeVoice，`arXiv:2508.19205`）

连续自回归最大的威胁像**用复印机反复复印复印件**：第 $t$ 步潜向量偏离流形 $2\%$ 后被原样喂回第 $t+1$ 步，若闭环放大倍率超过 `1.0`，几十秒后便滑出解码流形爆发金属啸叫。普通 VAE 在追求低重建误差时还容易把后验方差压近于零（**左悬崖：方差坍缩**），把容错流形削成薄刀锋；反之噪声注入过大又会淹没信息（**右悬崖：后验坍缩**）。微软研究院 **VibeVoice**（`arXiv:2508.19205`）引入固定方差分布的 **$\sigma$-VAE** 噪声注入与 `7.5 Hz` 双路编解码：

$$\mathbf{z}_t = \boldsymbol{\mu}_\phi(\mathbf{x})_t + |\sigma| \odot \boldsymbol{\epsilon}_t, \qquad \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{64}) \tag{17-5}$$

式中 $\boldsymbol{\mu}_\phi(\mathbf{x})_t \in \mathbb{R}^{64}$ 为声学编码器均值，随机尺度 $\sigma \sim \mathcal{N}(0, C_\sigma^2)$ 取绝对值保证非负幅度（分析中记固定等效注入尺度为 $\sigma_{\mathrm{inj}}$），彻底剥夺编码器压零方差的自由度。训练时故意给潜向量加噪，相当于给易失控的复印机装上阻尼器：模型被迫按维纳岭收缩因子 $\gamma(\sigma_{\mathrm{inj}}) = \sigma_z^2/(\sigma_z^2 + \sigma_{\mathrm{inj}}^2)$ 对一步转移权重打折，只要闭环谱半径 $\lambda_{\mathrm{cl}} = \gamma(\sigma_{\mathrm{inj}})(a + \eta) < 1$（$a$ 为平稳转移系数，$\eta$ 为开环分布外增益，完整下上界推导见 §17.4.2），偶发偏差就会越传越小并自动回正。

用一则 3 步纸笔口算例即可直观验算阻尼威力：设第 0 步初始偏移 $e_0 = 1.00$，无噪声正则时开环每步误差放大倍率 $(a + \eta) = 1.1$。若关闭 $\sigma$-VAE（$\gamma = 1.0$），3 步误差按 $1.10 \to 1.1^2 = 1.21 \to 1.1^3 = \mathbf{1.33}$ 逐拍膨胀，长句下必然指数发散；开启 $\sigma$-VAE 注入合适噪声把岭收缩因子拉至 $\gamma = 0.8$ 后，单步闭环放大率降为 $0.8 \times 1.1 = 0.88 < 1$，3 步误差反向下跌为 $0.88 \to 0.88^2 = 0.774 \to (0.8 \times 1.1)^3 = \mathbf{0.68}$，偏移在三拍内便被稳稳按回流形中心。

为把 90 分钟长播客装进 `64k` 窗口，VibeVoice 声学编解码器采用六级步幅链 `[8, 5, 5, 4, 2, 2]`，总下采样倍率与帧率为：

$$R_{\mathrm{VibeVoice}} = 8 \times 5 \times 5 \times 4 \times 2 \times 2 = 3{,}200 \implies f_r = \frac{24{,}000\ \mathrm{Hz}}{3{,}200} = 7.5\ \mathrm{Hz} \tag{17-6}$$

其中 $R_{\mathrm{VibeVoice}} = 3{,}200$ 为总下采样倍率，$f_r = 7.5\ \mathrm{Hz}$ 为最终潜帧率（单帧 `133.3 ms`）。`64k` 窗口预留 `20%` 文本后仍剩 `52,428` 槽位，可承载 **`116.5 分钟`** 语音（对比 `50 Hz` 展平 8 码本的 `2.18 分钟`，续航拉开逾 **`53×`**，`E17-04`）。取 $a=0.96, \eta=0.08, \sigma_z^2=0.50, D=64, f_r=7.5\ \mathrm{Hz}$，稳定下界为 $\sigma_{\min} = \mathbf{0.1414}$，结合 §17.4.2 的香农上界 $\sigma_{\max}$ 可精确划出**双级安全走廊**（`E17-03`）：

| 噪声档位 $\sigma_{\mathrm{inj}}$ | 岭收缩 $\gamma$ | 闭环谱半径 $\lambda_{\mathrm{cl}}$ | 120 步误差 / 末帧 RMS | 有效声学码率 | 走廊判定 |
|---|---:|---:|---|---:|---|
| `0.00`（无噪） | `1.000` | `1.040 > 1` | 放大 `111×` / RMS **`12.62`** | 无注入瓶颈 | 左悬崖：指数发散 |
| `0.10`（欠噪） | `0.980` | `1.020 > 1` | 放大 `10.3×` / 持续抬头 | `1,361 bps` | 低于 `0.1414`，失稳 |
| **`0.35`（稳态）** | **`0.803`** | **`0.835 < 1`** | RMS 压至 **`0.094`**（降 `134×`） | **`563 bps`** | 稳落双路残差带 `[0.172, 0.393]` |
| `2.00`（过噪） | `0.111` | `0.116 < 1` | 误差收敛但信号淹没 | **`40.8 bps`** | 右悬崖：后验坍缩 |

> **即学即听 17-B `[真实人声母源衍生]`：无 $\sigma$-VAE 漂移爆发 vs. 稳态锁音色（共享增益 `1.0752`）**
>
> 两段音频共享真实英文男声母源（`en_male_clean.wav`），重点对比后半段 `1.28–2.56 s`：
>
> | 试听音频 | 听觉变化与定位 | 前半 / 后半 RMSE | 物理要点 |
> |---|---|---:|---|
> | [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav) | `1.28 s` 后共振峰跑偏、金属毛刺爆发 | `1.11` / **`3.48`** | 无 $\sigma$-VAE（$\lambda_{\mathrm{cl}}=1.07$）误差逐帧放大 |
> | [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav) | 全程紧锁原男声音色与清晰度 | `0.29` / **`0.32`** | $\sigma=0.40$ 压低 $\lambda_{\mathrm{cl}}=0.92$，后半失真降 **`11.0×`** |

![图72 连续潜空间自回归暴露偏差漂移与 sigma-VAE 噪声注入稳定窗口：左图对比无噪声、噪声不足与 sigma=0.35 稳态收敛（误差压缩 134 倍），右图展示失稳区、单路 1 kbps 严带与双路 500 bps 残差带及后验坍缩区](../figures/fig72_ch15_sigma_vae_posterior.png)

**图 72** 直观刻画了双级走廊的物理意义：左图 `(a)` 中无噪与欠噪曲线在 120 步内指数抬头（末帧 RMS 达 `12.62`），而 $\sigma=0.35$ 将末帧压在 `0.094`（误差压缩 **`134×`**）；右图 `(b)` 将安全区切为两档——纯声学单路需承担 `1 kbps` 全量信息，走廊仅剩深绿严带 **`[0.1414, 0.172]`**；而 VibeVoice 并联了语义编码器，声学通道只需承载 `500 bps` 残差，走廊放宽至浅蓝带 **`[0.172, 0.393]`**，使 $\sigma=0.35$（`563 bps`）稳落其中（可在 [Sim-14 Tab 2](../assets/readme/lab/sim14_masked_diffusion_lm.html) 实时拖拽验证）。

为用单步隐状态 $\mathbf{h}_t$ 生成多峰声学分布，VibeVoice 在 Qwen2.5 主干之上外挂 4 层轻量扩散头（AdaLN 调制），按逆向 DDPM 时间 $\tau_{\mathrm{rev}} \in [0, 1]$（`0` 洁净、`1` 纯噪，去噪沿 $1\to 0$）联合优化均方噪声预测损失：

$$\mathcal{L}_{\mathrm{NTD}}(\theta, \psi) = \mathbb{E}_{t,\, \tau_{\mathrm{rev}},\, \boldsymbol{\epsilon}}\!\left[\Big\|\boldsymbol{\epsilon}_\psi\!\bigl(\sqrt{\bar{\alpha}_{\tau_{\mathrm{rev}}}}\,\mathbf{z}_t + \sqrt{1 - \bar{\alpha}_{\tau_{\mathrm{rev}}}}\,\boldsymbol{\epsilon},\; \tau_{\mathrm{rev}},\; \mathbf{h}_t\bigr) - \boldsymbol{\epsilon}\Big\|_2^2\right] \tag{17-7}$$

式中 $\bar{\alpha}_{\tau_{\mathrm{rev}}}$ 为累积信噪保留系数（带根号保总方差恒为 `1`），$\boldsymbol{\epsilon}_\psi$ 为 4 层扩散头（主版 `123M` / 流式版 `40M`）。在 `7.5 Hz`（`133.3 ms/帧`）下，10 步 DPM-Solver 叠加 CFG 耗 `20` NFE，GPU 上单帧总耗时约 `51 ms`（$\mathrm{RTF} \approx 0.38$），但部署至普通 CPU 时多步 NFE 会迅速击穿实时红线。

> **生态演进与失效边界**：原 VibeVoice 多人播客权重已于 2025-09 因防滥用撤回，后续转向低延迟单说话人 `VibeVoice-Realtime-0.5B`（首包约 `300 ms`）与 `VibeVoice-ASR`（详见[生态与合规总库](../site/ecosystem.html#tab-repos)）；若单路连续模型缺少并联语义支路却把 $\sigma_{\mathrm{inj}}$ 拉到 `0.35`，信道容量不足会引发漏字与辅音含糊。

<a name="sec-17-2-3"></a>

### 17.2.3 1 步流映射蒸馏：Kyutai CALM / Pocket-TTS 与拉格朗日自蒸馏（`2509.06926`、`2505.18825`）

把从纯噪（$\tau=0$）去噪到干净声学帧（$\tau=1$）想象成沿盘山公路下山：标准流匹配把路线切成 16 段绕弯，稳当却在 CPU 上太慢；硬压成 1 步欧拉法等于沿山顶切线冲出弯道；而 **拉格朗日自蒸馏（LSD，`arXiv:2505.18825`）** 直接打通起终点间的**穿山直达隧道**，1 步直落目标。Kyutai 的 **CALM**（`arXiv:2509.06926`）与 100M 端侧 **Pocket-TTS** 去掉 Mimi 的 Split-RVQ，改为连续 Mimi-VAE（`24 kHz → 12.5 Hz`、32 维，以时域、多分辨率频谱、对抗 Hinge、特征匹配与轻量 KL 五项损失训练），再用 1 步 MLP 流映射头拆除 NFE 墙（注意区分通用音频连续自回归框架 `AudioCALM` 与纯文本 CALM，完整归类见[生态与合规总库](../site/ecosystem.html#tab-repos)）。

用二维螺线流直观检验弯道误差（`E17-05`）：

$$\mathbf{x}(\tau) = \mathbf{z}_t + (1 - \tau)\,\mathbf{R}(\omega\tau)\,(\mathbf{x}_0 - \mathbf{z}_t), \qquad \tau \in [0, 1] \tag{17-8}$$

式中 $\mathbf{x}_0$ 为纯噪起点、$\mathbf{z}_t$ 为干净目标、$\mathbf{R}(\omega\tau)$ 为转角 $\omega\tau$ 的二维旋转阵。取目标 $[0,0]^\top$、起点 $[1,0]^\top$、$\omega = \pi/2$ 时，起点速度 $\mathbf{x}'(0) = [-1, +\pi/2]^\top$，1 步欧拉法沿切线直飞至 $[0, +1.57]^\top$ 跑偏 `1.57`；在四维强弯曲流（$\omega=2.4\ \mathrm{rad}$）中，1 步欧拉误差更飙至 `8.08`，16 步二阶中点法才降至 `0.015`。

衔接[第 14 章 §14.4](14_streaming-serving-edge.md#sec-14-4)，不同于依赖高显存雅可比向量积（JVP）的 MeanFlow，**LSD** 参数化任意起止正向时刻 $(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}})$ 间的双时间流映射 $f_\phi$，令其同时满足“中转联程等于直飞”（半群自洽律）与“终点切速贴合瞬时速度场 $\mathbf{b}_{\tau_{\mathrm{dst}}}$”（拉格朗日偏导约束，防止恒输出零的平凡解）：

$$\begin{aligned}
f_\phi\!\Big(f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{mid}}, \mathbf{h}_t),\; \tau_{\mathrm{mid}}, \tau_{\mathrm{dst}}, \mathbf{h}_t\Big) &= f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t), \\
\frac{\partial}{\partial \tau_{\mathrm{dst}}}\, f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t) &= \mathbf{b}_{\tau_{\mathrm{dst}}}\!\bigl(f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t),\; \mathbf{h}_t\bigr)
\end{aligned} \tag{17-10}$$

其中 $f_\phi$ 为参数为 $\phi$ 的轻量 MLP 双时间流映射头，$\tau_{\mathrm{src}}, \tau_{\mathrm{mid}}, \tau_{\mathrm{dst}} \in [0, 1]$ 为正向流时间节点，$\mathbf{b}_{\tau_{\mathrm{dst}}}$ 为终点时刻的瞬时速度场，$\mathbf{h}_t$ 为因果主干条件隐状态。蒸馏收敛后，推理仅做一次按温度 $T_{\mathrm{temp}}$ 收缩方差的高斯采样（如 $T_{\mathrm{temp}}=0.7$ 时标准差约 `0.84`），单步（**1 NFE**）直出潜帧：

$$\hat{\mathbf{z}}_t = f_\phi\bigl(\boldsymbol{\epsilon}',\; \tau_{\mathrm{src}} = 0,\; \tau_{\mathrm{dst}} = 1,\; \mathbf{h}_t\bigr), \qquad \boldsymbol{\epsilon}' \sim \mathcal{N}\!\bigl(\mathbf{0},\; T_{\mathrm{temp}}\,\mathbf{I}\bigr) \tag{17-11}$$

其中 $\boldsymbol{\epsilon}'$ 为经温度缩放的先验高斯噪声，$\hat{\mathbf{z}}_t$ 为单步输出的连续潜帧（语音 $\mathbb{R}^{32}$、音乐 $\mathbb{R}^{128}$）。在 `12.5 Hz`（`80 ms/帧`）笔记本 CPU 账本（`E17-06`，主干 `11.0 ms`、流头单次 `2.0 ms`）下，16 步 CFG 流匹配（`32` NFE）单帧耗时 `75.0 ms`（$\mathrm{RTF}=0.94$，贴近实时红线），而 **LSD 1 步流映射**仅耗 **`13.0 ms`**（$\mathrm{RTF}=0.16$，达 **`6.15×` 实时**，提速 `5.77×`）。同方向中，开源的 `MingTok-Audio`（`arXiv:2511.05516`）进一步验证了 `50 Hz` 无 VQ 连续表征同时服务理解与生成的潜力。

> **失效边界**：LSD 依赖教师速度场或自蒸馏稳定覆盖长步长区间，训练步长采样不足时，单步映射在分布外强情绪或罕见音色上可能退化为轻微平滑感；且对称 `24 kHz` Mimi-VAE 仍无法直接输出 `48 kHz` 录音室全频带。

<a name="sec-17-2-4"></a>

### 17.2.4 非对称 AudioVAE 与半离散局域块流匹配（VoxCPM2，`arXiv:2606.06928`）

日常语料与用户麦克风多为 `16 kHz`（奈奎斯特带宽 `8 kHz`），而专业有声书期待 `48 kHz` 全频带（带宽 `24 kHz`）。**VoxCPM2**（`arXiv:2606.06928`，Apache-2.0）提出**非对称 AudioVAE V2**：编码器以步幅链 `[2, 5, 8, 8]`（$R_{\mathrm{enc}}=640$）把 `16 kHz` 压至 `25 Hz`、64 维连续潜帧，解码器以三倍深度步幅链 `[8, 6, 5, 2, 2, 2]`（$R_{\mathrm{dec}}=1{,}920$）原生还原 `48 kHz` 波形（`E17-07`）：

$$\rho_{\mathrm{asym}} = \frac{R_{\mathrm{dec}}}{R_{\mathrm{enc}}} = \frac{1{,}920}{640} = 3.0, \qquad \Delta f_{\mathrm{Nyquist}} = \frac{f_{s,\mathrm{out}} - f_{s,\mathrm{in}}}{2} = 24.0 - 8.0 = +16.0\ \mathrm{kHz} \tag{17-12}$$

式中 $\rho_{\mathrm{asym}}$ 为编解码非对称超分倍率，$\Delta f_{\mathrm{Nyquist}}$ 为单边奈奎斯特带宽净增量。VoxCPM2 的工程巧思在于**连续与半离散分工**：`LocEnc` 先将每 `4` 帧连续潜向量打包为 `6.25 Hz` 块；深层语义主干 `TSLM` 插入一层 `512` 维 9 级半离散 FSQ（整数格点 `{-4..+4}`，单块容量约 `1,623 bits`）滤出抗漂移的语义骨架；随后 `RALM` 与 12 层局域块流匹配 `LocDiT` 恢复连续潜帧并经三倍解码输出 `48 kHz` 语音。

VoxCPM2 与 MingTok-Audio、VibeVoice、Qwen3-TTS、CosyVoice 3、Chatterbox-Flash 等旗舰模型的 `Seed-TTS-Eval` 季度指标对照及许可清单，已统一归口至[生态与合规总库（`ecosystem.html#tab-sota`）](../site/ecosystem.html#tab-sota)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)。需牢记其失效边界：非对称 `16→48 kHz` 超分本质是生成式高频先验补全，适合人声听感美化，但对分布外乐器泛音或工业声学高频指纹不保证物理保真。

---

<a name="sec-17-3"></a>

## 17.3 吸收态掩码离散扩散、块扩散 KV 复用与 VRPO 对齐

如果说 §17.2 打破了“离散 token”前提，本节打破的则是“严格左到右自回归”前提。按照章首统一约定，本节逆向掩码时间统一写作 $\tau_{\mathrm{rev}} \in (0, 1]$（`0` 为干净序列、`1` 为全 `[M]`，推理沿 $1 \to 0$ 并行解蔽），与连续流匹配的正向时间 $\tau: 0 \to 1$ 方向严格相反。

![图 17-SVG 吸收态掩码扩散“今天下雨”蒙眼填空天平与时间轴对照](../figures/svg/svg_ch17_masked_diff_balance.svg)

**图 17-SVG** 用三面板浓缩了吸收态离散扩散的核心机理：左上 `(a)` 展示 `“今天下雨”` 四字在每字裸熵 $\ln 2 \approx 0.693\ \mathrm{nats}$ 下的天平配平——轻度掩码（$\tau_{\mathrm{rev}}=0.25$，盖 1 字）裸损失 `0.693 nats` 乘以权重 `4.0` 得 `2.773 nats`，重度掩码（$\tau_{\mathrm{rev}}=0.75$，盖 3 字）裸损失 `2.079 nats` 乘以权重 `1.333` 同为 `2.773 nats`，支点恒等配平；右上 `(b)` 绘出掩码数线性递增与权重 $w(\tau_{\mathrm{rev}})=1/\tau_{\mathrm{rev}}$ 反比递减的等面积矩形守恒（$\tau_{\mathrm{rev}}\cdot(1/\tau_{\mathrm{rev}})\equiv 1$）；下栏 `(c)` 直观对照逆向掩码解蔽 $\tau_{\mathrm{rev}}: 1 \to 0$ 与正向流匹配 $\tau: 0 \to 1$ 的端点反极性演化轨迹。

<a name="sec-17-3-1"></a>

### 17.3.1 吸收态 `[MASK]` 前向加噪、蒙眼填空天平与置信度重掩码

吸收态离散扩散把单向打字改造成“蒙眼填空”：前向过程按留存概率 $\bar{\alpha}_{\tau_{\mathrm{rev}}} \in [0, 1]$ 独立决定每个 token 保持原词或永久涂黑为吸收态 `[M]`（一旦涂黑不再跳回）：

$$q(\mathbf{x}_{\tau_{\mathrm{rev}}} \mid \mathbf{x}_0) = \prod_{i=1}^{L} q(x_{\tau_{\mathrm{rev}},i} \mid x_{0,i}), \qquad q(x_{\tau_{\mathrm{rev}},i} \mid x_{0,i}) = \bar{\alpha}_{\tau_{\mathrm{rev}}}\,\delta_{x_{\tau_{\mathrm{rev}},i},\, x_{0,i}} + (1 - \bar{\alpha}_{\tau_{\mathrm{rev}}})\,\delta_{x_{\tau_{\mathrm{rev}},i},\, [\mathrm{M}]} \tag{17-13}$$

式中 $\mathbf{x}_0 \in \mathcal{V}^L$ 为干净离散序列，$\delta_{a,b}$ 为克罗内克指示符。将固定多模态提示记为 $\mathbf{p}_0$、待生成目标记为 $\mathbf{r}_0 \in \mathcal{V}^{L'}$，经 **MDLM**（`arXiv:2406.07524`）化简的连续时间负 ELBO 收束为加权掩码交叉熵（完整测度论推导见[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)）：

$$\mathcal{L}_{\mathrm{MDM}}(\theta) = -\mathbb{E}_{\tau_{\mathrm{rev}} \sim \mathcal{U}(0,1],\, (\mathbf{p}_0, \mathbf{r}_0),\, \mathbf{r}_{\tau_{\mathrm{rev}}} \sim q(\cdot \mid \mathbf{r}_0)}\!\left[\frac{-\bar{\alpha}'_{\tau_{\mathrm{rev}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{rev}}}}\sum_{i=1}^{L'} \mathbb{I}\!\bigl[r_{\tau_{\mathrm{rev}},i} = [\mathrm{M}]\bigr]\,\ln p_\theta\!\bigl(r_{0,i} \mid \mathbf{p}_0, \mathbf{r}_{\tau_{\mathrm{rev}}}\bigr)\right] \tag{17-14}$$

式中失效率权重 $w(\tau_{\mathrm{rev}}) = \frac{-\bar{\alpha}'_{\tau_{\mathrm{rev}}}}{1-\bar{\alpha}_{\tau_{\mathrm{rev}}}}$ 等于“当前瞬间揭幕速率除以剩余盲盒占比”。在线性调度 $\bar{\alpha}_{\tau_{\mathrm{rev}}}=1-\tau_{\mathrm{rev}}$ 下 $w(\tau_{\mathrm{rev}}) = 1/\tau_{\mathrm{rev}}$，抵消了不同时刻遮挡字数的差异（`E17-08` 中四字短语两端期望分严格拉平在 `2.773 nats`）；而余弦调度 $\bar{\alpha}_{\tau_{\mathrm{rev}}}=\cos(\frac{\pi}{2}\tau_{\mathrm{rev}})$ 在轻掩码 $\tau_{\mathrm{rev}}=0.25$ 处仅盖 `7.6%` 却配以 `7.90` 高权重，把更多梯度预算留给收尾精修。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim14_masked_diffusion_lm.html?embed=1" data-sim-title="Sim-14 真核实验室：吸收态掩码并行解蔽、1/τ 考分拉平与 σ-VAE 双级带检核台">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-14 真核实验室——吸收态掩码并行解蔽、1/τ 考分拉平与 σ-VAE 双级带检核台
      <span class="sim-embed-sub">按需加载 · Tab 1 交互演练吸收态并行解蔽与 1/τ 考分拉平（2.773 nats）；Tab 2 检核 σ-VAE 单路严带 [0.1414, 0.172]、双路残差带 [0.172, 0.393] 与 120 步展开包络</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **互动剧本（[全屏打开 Sim-14](../assets/readme/lab/sim14_masked_diffusion_lm.html)）**：按序触发顶部 4 枚反例按钮——`反例 A` 看 $S=1$ 一步硬解蔽因缺邻居上下文拼缝出错；`反例 B` 看 $\tau_{\mathrm{rev}}=0.10$ 裸交叉熵缩水后经 $1/\tau_{\mathrm{rev}}=10$ 重新拉平；`反例 C` 看 $\sigma=0.10 < 0.1414$ 暴露偏差发散；`反例 D` 看窄潜维 $D=16$ 令稳定走廊彻底闭合。

反向并行解蔽从全 `[M]` 画布沿 $\tau_{\mathrm{rev}}: 1 \to 0$ 推进。若每轮同时盲猜过多高度耦合的相邻空位（如本该同为“下雨”或“刮风”，各自独立采样却拼出“下风”），条件独立假设会付出等于条件总相关的 KL 失配。因此 **ReMDM**（`arXiv:2503.00307`）按最高置信度或负香农熵排序，每轮优先锁定最笃定的锚点位（必要时可对低置信已解蔽位重新掩码纠错）：

$$H_i = -\sum_{v \in \mathcal{V}} p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{rev},s-1}})\ln p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{rev},s-1}}), \qquad \mathrm{Score}_i^{\mathrm{ent}} = -H_i \tag{17-15}$$

式中 $H_i$ 为第 $i$ 掩码位的预测香农熵（单位 `nats`）：笃定位 `(0.90, 0.10)` 熵仅 `0.325 nats`，自动领先犹豫位 `(0.50, 0.50)` 的 `0.693 nats` 优先解锁。

![图133 吸收态离散扩散三阶演进：① DIFFA-2 全句并行解蔽（掩码时间 τ_mask: 1→0 与序列位 y_1..y_6）与 VRPO 对偶采样；② LLaDA-TTS 冻结左右语境原位填空；③ 块扩散块间因果 KV 缓存与块内双向去噪](../figures/fig133_concept_discrete_diffusion_diffa.png)

![图73 吸收掩码离散扩散步数相变与调度剖面：左图对比 1～16 步置信度、负熵与随机解蔽准确率（置信度 4 步即达 99.1%），右图对比线性与余弦留存概率及 ELBO 权重剖面](../figures/fig73_ch15_masked_diffusion_steps.png)

结合 **图 133** 与 **图 73** 可把握离散扩散的收敛拐点：图 133 自上而下串联了全句多轮锚定解蔽、冻结左右上下文的原位填空以及块间因果 KV 缓存；图 73(a) 的 64 帧多步实验（`E17-09`）显示，置信度解蔽在 $S=1\to 2\to 4\to 8$ 步准确率跃升为 **`47.8% → 72.4% → 99.1% → 99.6%`**，关键相变落在 `4` 步（同为 8 步时大幅领先随机解蔽的 `69.0%`）；图 73(b) 反向解蔽须**从右往左看**，左端绿色区凸显了余弦调度在收尾细化阶段的高配重优势。

> **即学即听 17-C `[真实人声母源衍生]`：2 步拼缝跳帧 vs. 8 步无拼缝精修（共享增益 `1.0752`）**
>
> | 试听音频（母源 `en_male_clean.wav`） | 关键时间戳与听觉定位 | token / 转移准确率 | 对数梅尔 RMSE | 物理诊断 |
> |---|---|---:|---:|---|
> | [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav) | 重点听 `0.58–2.02 s` 音色跳帧与相位切音 | `56.3%` / `42.9%` | `1.81` | $S=2$ 并行盲猜过多引发邻帧耦合撕裂 |
> | [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav) | 同段对比 17-B 的 `sigma_vae_stable` | **`100%`** / **`100%`** | **`0.027`** | 8 步迭代精准还原真值谱，优于连续滚出残差 `0.29` |

#### Case-11：8 词句子 4 步吸收态 Masked Diffusion 去掩码走查与六段实听对照

为把式 `(17-15)` 的负熵优先锁定落到肉眼可见的序列演化，以 8 词目标句 **`"今天 下午 三点 在 会议室 讨论 新 方案"`**（槽位 1～8）做 4 步吸收态掩码扩散走查，并与 `Step = 1` 一步盲猜失效对照：

| 去掩码步次（$\tau_{\mathrm{rev}}$） | 本步锁定策略（按最低香农熵 $-H_i$） | 当前 8 槽序列状态 | 物理与语义诊断 |
|---|---|---|---|
| **Step 0**（`1.00`） | 初始全吸收态画布 | `[M] [M] [M] [M] [M] [M] [M] [M]` | 8 槽全空，全局条件约束尚未建立 |
| **Step 1**（`0.75`） | 优先锁最低熵锚点词 `"今天"`（槽 1）、`"方案"`（槽 8） | **`今天`** `[M] [M] [M] [M] [M] [M]` **`方案`** | 句首时间锚点与句尾宾语率先落定，搭起双侧骨架 |
| **Step 2**（`0.50`） | 借双侧骨架揭晓次低熵词 `"下午"`（槽 2）、`"讨论"`（槽 6） | `今天` **`下午`** `[M] [M] [M]` **`讨论`** `[M] 方案` | 时间短语与核心动词定型，收敛地点与修饰语分布 |
| **Step 3**（`0.25`） | 锁定地点介词短语 `"在"`（槽 4）、`"会议室"`（槽 5） | `今天 下午 [M]` **`在 会议室`** `讨论 [M] 方案` | 动作与地点对齐，仅余两处局部强耦合修饰槽 |
| **Step 4**（`0.00`） | 精修强耦合细节 `"三点"`（槽 3）、`"新"`（槽 7） | **`今天 下午 三点 在 会议室 讨论 新 方案`** | 4 步无拼缝完整还原，契合图 73(a) `4` 步 `99.1%` 拐点 |
| **反例：`Step = 1` 盲猜** | 全 `[M]` 下一次并行独立采样全部 8 槽 | `今天 晚上 讨论 在 方案 三点 会议室 新`（拼缝错乱） | 条件独立假设撕裂邻词共现约束，词序与搭配同步失真 |

将本章全部 6 段同源实听 WAV 串联收听，可直接验证范式 F 两条路线的四类物理边界：从干净原声 [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav) 出发，先听低码率离散粗量化的金属蜂鸣 [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav)（`RMSE = 4.49`）；再对比连续自回归无正则漂移 [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav)（后半 `3.48`）与开启 $\sigma$-VAE 后的稳态锁音色 [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav)（后半 `0.32`）；最后听离散扩散 2 步拼缝跳帧 [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav)（`1.81`）如何随迭代收束到 8 步零拼缝还原 [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav)（`0.027`）。

<a name="sec-17-3-2"></a>

### 17.3.2 块扩散流式 KV 缓存复用（BD3-LM）与工程代表路线

全序列双向扩散有两处生产硬伤：每步全句上下文都在变，导致 **KV 缓存完全失效**；必须等整句全部 $S_{\mathrm{full}}$ 步跑完才能出声，首包音频延迟（TTFA）随句长二次暴涨且无法流式输出。**块扩散（Block Diffusion / BD3-LM，`arXiv:2503.09573`）**将序列切分为 $N_b$ 个定长块（每块宽 $B_{\mathrm{blk}}$）：**块间保持严格因果并永久固化历史 KV 缓存，当前块内保留双向并行解蔽 $S_{\mathrm{blk}}$ 步**，首块定稿即刻流式发声。

按“总注意力配对数 = 步数 × Query 数 × 可见 Key 数”对照三种范式（提示长 $L_p$、目标长 $L = N_b B_{\mathrm{blk}}$，`E17-11`）：

$$\begin{aligned}
\mathcal{C}_{\mathrm{full}} &= S_{\mathrm{full}}\,(L_p + L)^2, \\
\mathcal{C}_{\mathrm{block}} &= \sum_{b=0}^{N_b - 1} S_{\mathrm{blk}}\,B_{\mathrm{blk}}\,\bigl(L_p + (b + 1)B_{\mathrm{blk}}\bigr), \\
\mathcal{C}_{\mathrm{AR}} &= \sum_{t=0}^{L - 1} \bigl(L_p + t + 1\bigr)
\end{aligned} \tag{17-16}$$

其中 $L_p, L$ 分别为提示长与目标总长（$L = N_b B_{\mathrm{blk}}$），$S_{\mathrm{full}}, S_{\mathrm{blk}}$ 分别为全序列与单块内部解蔽步数，$\mathcal{C}_{\mathrm{full}}, \mathcal{C}_{\mathrm{block}}, \mathcal{C}_{\mathrm{AR}}$ 为三类范式的总注意力计算对数。块扩散天然统一了两端极限：$B_{\mathrm{blk}}=1, S_{\mathrm{blk}}=1$ 严格退化为纯自回归 $\mathcal{C}_{\mathrm{AR}}$；$B_{\mathrm{blk}}=L, L_p=0$ 退化为全序列扩散 $\mathcal{C}_{\mathrm{full}}$。在 `12.5 Hz`、`10.24 s` 语音（$L_p=32, L=128$，单步基础 `4 ms` 加每对 `0.0004 ms`）下对比三种范式：

| 生成范式 | 首块 / 首字注意力对数 | 全句总注意力对数 | 首包延迟 TTFA（`10.24 s`） |
|---|---:|---:|---:|
| 全序列扩散（$S_{\mathrm{full}}=32$） | `819,200`（须全句完） | `819,200` | `455.7 ms` |
| **块扩散（$B_{\mathrm{blk}}=16, S_{\mathrm{blk}}=4$）** | **`3,072`**（缩减 `267×`） | **`53,248`**（省 `15.4×`） | **`17.2 ms`**（快 **`26.45×`**） |
| 纯自回归 AR（逐帧 KV 缓存） | `33` | `12,352` | `4.0 ms` |

在 `30 s` 长句上，块扩散 TTFA 仍稳守 `17.2 ms`，相对全序列扩散提速达 **`130×`**。

![图167 自回归 AR、全序列离散扩散（DIFFA-2）与块扩散（式 17-16）的 8x8 注意力掩码、KV 缓存复用与首响延迟对比](../figures/fig167_concept_block_diffusion_kv_masks.png)

**图 167** 直观呈现了三种 $8 \times 8$ 注意力掩码的几何差异：左栏下三角因果掩码逐点复用 KV 却只能串行；中栏全双向掩码迫使每步全句重算；右栏分块阶梯掩码在块间锁死 KV 复用、在块内释放并行去噪。流式场景应按声码器缓冲窗把块宽选在 `8～16` 帧（块宽 $\le 2$ 时多步开销反而逊于纯 AR）。

沿此骨架，音频离散扩散分化为两类主要落地角色（完整旗舰规格表与通用 dLLM 坐标见[生态与合规总库](../site/ecosystem.html#tab-repos)）：在理解与原位编辑侧，**DIFFA-2**（`2601.23161`）用 Whisper-Large-V3 双适配器接 `LLaDA-8B` 并引入下节 VRPO，**LLaDA-TTS**（`2603.26364`）借内部对齐头定位词跨度并向两侧各扩协同发音裕量（`E17-10` 复现零外部改动无缝换词）；在多语与流式合成侧，单阶段多语模型 **OmniVoice** 与 8 步流式块扩散 **Chatterbox-Flash** 进一步拓宽了语种覆盖与低延迟实用性。

在全模态统一扩散侧（如 **Omni-Diffusion**，`2603.06577`），固定长度画布尾部常填满极易猜中的 `[PAD]` 填充符；若直接按负熵排序，模型会把前几步预算浪费在填空白上。为此需对尾部位置 $i \ge 100$ 施加线性位置惩罚（`E17-10` 在 $L=140, \gamma_p=0.5$ 下将末 40 位平均解蔽轮次由 `4.73` 推迟至 `7.90`）：

$$\mathrm{Score}_i^{\mathrm{omni}} = -H_i - \mathbb{I}\!\bigl[i \ge 100\bigr]\,\gamma_p\,\frac{i}{L}, \qquad i \in \{0, \dots, L - 1\} \tag{17-17}$$

其中 $H_i$ 为式 `(17-15)` 香农熵，$\gamma_p = 0.5$ 为尾部惩罚系数，$L$ 为序列总长。同熵 $H_i = 0.50\ \mathrm{nats}$ 时，中段位 $i = 50$ 保持得分 `-0.50`，而尾部填充位 $i = 126$ 被压低至 `-0.95`，从而把前几轮预算留给真正的语音骨架。

<a name="sec-17-3-3"></a>

### 17.3.3 VRPO：离散扩散对偶 ELBO 方差缩减偏好优化（`arXiv:2505.19223`）

> **跨章分工**：自回归与流匹配模型的 DPO / GRPO / DiffRO 归口[第 12～13 章](12_multimodal-sft-and-preference.md#sec-12-3)；双向离散扩散缺乏闭式对数似然，由 **LLaDA 1.5**（`arXiv:2505.19223`）提出并用于 **DIFFA-2** 的 **VRPO** 在本节聚焦核心降方差机理，完整证明见[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)。

为何离散扩散不能直接套用标准 DPO？因为缺少链式法则精确总概率，只能随机抽时间与掩码用蒙特卡洛 ELBO 估算胜败优势 $\hat{\Delta}$；而 DPO 损失 $f(z) = -\ln\sigma(z)$ 是严格向上弯曲的凸碗，把带噪估计量塞进凸碗后，猜偏小的重罚远超猜偏大的奖赏，即使均值无偏，期望损失也会被**琴生不等式**系统性吹胖：

$$\mathbb{E}\!\bigl[-\ln\sigma(\beta_{\mathrm{DPO}}\,\hat{\Delta})\bigr] > -\ln\sigma\!\bigl(\beta_{\mathrm{DPO}}\,\mathbb{E}[\hat{\Delta}]\bigr) \tag{17-18}$$

式中 $\beta_{\mathrm{DPO}} > 0$ 为偏好逆温系数。真值 $\Delta=0, \beta_{\mathrm{DPO}}=1$ 时真损失为 $\ln 2 \approx 0.693$；若估计量等概率抖动至 $\pm 2$，期望损失便虚胖至 `1.127`（**`+62.6%`** 琴生膨胀），且偏差上界正比于 $\frac{1}{8}\beta_{\mathrm{DPO}}^2\mathrm{Var}(\hat{\Delta})$。

设固定前向预算为 $N_{\mathrm{mc}}$，记单次策略 ELBO 估计为 $\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y})$，令胜出与落败响应 $(\mathbf{y}_w, \mathbf{y}_l)$ 的 ELBO 优势差为 $\hat{\Delta}_{\mathrm{ELBO}} = (\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_w)-\hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_w)) - (\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_l)-\hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_l))$，得 DPO-ELBO 损失：

$$\mathcal{L}_{\mathrm{DPO\text{-}E}}(\theta) = -\ln \sigma\!\bigl(\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}}\bigr) = \ln\!\bigl(1 + \exp(-\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}})\bigr) \tag{17-20}$$

其中 $\beta_{\mathrm{DPO}} > 0$ 为偏好逆温系数，$\hat{\Delta}_{\mathrm{ELBO}}$ 为策略与参考模型在胜败响应上的 ELBO 优势差。反传时未掩码位梯度恒为零；为防止 $\tau_{\mathrm{rev}}\to 0$ 时线性权重 $1/\tau_{\mathrm{rev}}$ 引发二阶矩发散，采样区间须截断至 $[\epsilon_{\tau}, 1]$（如 `[0.02, 1]`）。

在不增加 1 次前向计算的硬预算 $N_{\mathrm{mc}} = n_{\tau_{\mathrm{rev}}}\,n_{\mathrm{mask}}$ 下，**VRPO** 依靠两根零额外算力支柱斩断估计方差：

**支柱一（最优预算分配 $n_{\mathrm{mask}} = 1$）**：记 $Z$ 为单次前向条件 ELBO，按全方差分解，固定 $N_{\mathrm{mc}}$ 时第二项恒定，唯有把时间步数拉满（$n_{\tau_{\mathrm{rev}}}=N_{\mathrm{mc}}, n_{\mathrm{mask}}=1$，类似去 8 个不同年级各量 1 人身高而非在同 1 个年级量 8 人），才能最小化总方差：

$$\mathrm{Var}\!\bigl(\bar{Z}_{n_{\tau_{\mathrm{rev}}}, n_{\mathrm{mask}}}\bigr) = \frac{\mathrm{Var}_{\tau_{\mathrm{rev}}}\bigl(\mu(\tau_{\mathrm{rev}})\bigr)}{n_{\tau_{\mathrm{rev}}}} + \frac{\mathbb{E}_{\tau_{\mathrm{rev}}}\bigl[v(\tau_{\mathrm{rev}})\bigr]}{N_{\mathrm{mc}}} \tag{17-22}$$

其中 $\mu(\tau_{\mathrm{rev}}) = \mathbb{E}[Z \mid \tau_{\mathrm{rev}}]$ 与 $v(\tau_{\mathrm{rev}}) = \mathrm{Var}(Z \mid \tau_{\mathrm{rev}})$ 分别为给定逆向时间步下的条件均值与条件方差。

**支柱二（跷跷板式互补对偶配对）**：将偶数预算两两配对，构造镜像互补时间 $\tau'_{\mathrm{rev},k} = 1 + \epsilon_{\tau} - \tau_{\mathrm{rev},k}$ 与互补均匀掩码随机数 $\mathbf{1} - \mathbf{u}_k$（让一轻一重掩码互补覆盖，且与参考模型共享同对随机种子）。只要成对相关系数 $\rho < 0$，总方差立刻再缩减为独立采样的 $(1 + \rho)$ 倍：

$$\begin{aligned}
\tilde{\mathcal{B}}_{\pi_\theta}(\mathbf{y}) &= \frac{1}{N_{\mathrm{mc}}}\sum_{k=1}^{N_{\mathrm{mc}}/2}\Bigl[\hat{\mathcal{B}}_1(\mathbf{y};\, \tau_{\mathrm{rev},k}, \mathbf{u}_k) + \hat{\mathcal{B}}_1(\mathbf{y};\, \tau'_{\mathrm{rev},k}, \mathbf{1}-\mathbf{u}_k)\Bigr], \\
\mathrm{Var}\!\bigl(\tilde{\mathcal{B}}\bigr) &= \frac{1 + \rho}{N_{\mathrm{mc}}}\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_1\bigr) = (1 + \rho)\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_{N_{\mathrm{mc}}}^{\mathrm{iid}}\bigr)
\end{aligned} \tag{17-23}$$

其中 $\hat{\mathcal{B}}_1(\mathbf{y}; \tau_{\mathrm{rev}}, \mathbf{u})$ 为单次前向 ELBO 估计，$\tilde{\mathcal{B}}_{\pi_\theta}$ 为对偶配对均值估计，$\rho$ 为互补配对相关系数。

在 `E17-13` 固定 `8` 次前向预算下，三种策略的实测降噪与消偏对比如下：

| 采样策略（固定 $N_{\mathrm{mc}}=8$） | 前向分配 | 成对相关 $\rho$ | ELBO 方差 | 降噪倍率 | DPO 琴生偏差 |
|---|---|---:|---:|---:|---:|
| 朴素分配 | `1 × 8` | `0`（独立） | `3.42` | `1.00×` | `0.023` |
| VRPO 最优分配 | `8 × 1` | `0`（独立） | `0.95` | **`3.60×`** | `0.0082` |
| **VRPO 对偶配对** | **4 对（8 次）** | **`-0.48`** | **`0.58`** | **`5.94×`** | **`0.0036`**（降 `6.4×`） |

![图 17-SVG-2 VRPO 琴生凸碗膨胀与互补对偶降方差示意](../figures/svg/svg_ch17_vrpo_jensen_antithetic.svg)

![图74 离散扩散 VRPO 对偶采样降噪与块扩散流式 TTFA 压缩：左图对比固定 8 次预算下朴素分配、VRPO 最优分配与 VRPO 对偶配对的方差和琴生偏差，右图展示块扩散在 10.24 s 快 26.45×、30 s 快 130× 且恒定破 200 ms 实时线](../figures/fig74_ch15_vrpo_block_diffusion.png)

**图 17-SVG-2** 与 **图 74** 将训练与推理两根杠杆合二为一：凸碗图说明只要借 `8×1` 分配与互补对偶配对把估计弦端点收窄，就能把琴生偏差压低 `6.4×`、总方差压低 `5.94×`；图 74(b) 则显示全序列扩散 TTFA 在 `3.44 s` 即触 `200 ms` 红线，而块扩散稳锁 `17.2 ms`，在 `10.24 s` 上快 `26.45×`、`30 s` 上快 `130×`。

> **失效边界**：对偶配对仅在目标单调依赖掩码时间、实测 $\rho < 0$ 时获得净降噪收益；若奖励函数关于区间中点偶对称（如 $(\tau_{\mathrm{rev}}-0.5)^2$ 令 $\rho=+1$），对偶配对反而会让方差加倍。

<a name="sec-17-3-4"></a>

### 17.3.4 跨路线应用分工：语音编辑与声音转换（衔接第 5 章 §5.4.2）

局部语音编辑与零样本声音转换（VC）同时受益于连续流匹配的音色保真与双向离散扩散的原位填空（衔接[第 5 章 §5.4.2](05_tts-speech-generation.md#sec-5-4-2)与[第 8 章 §8.4](08_music-sfx-av-generation.md#sec-8-4)）。工程选型按三类边界划分：开箱宽松许可零训练 VC 优先选 **kNN-VC**（MIT）；多轮情绪与副语言精修优先选 **Step-Audio-EditX**（Apache-2.0）；原位无缝换词优先选 **LLaDA-TTS** 或 **FluentEditor2**。其余代表系统（如 Audiobox、Seed-VC `GPL-3.0`、Vevo 权重 `CC-BY-NC-4.0`、Audio-Omni 与 FlowEdit）的完整对比与四层许可审查见[生态与合规总库](../site/ecosystem.html#tab-license)及 [HB-06 §3.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3)。

---

<a name="sec-17-4"></a>

## 17.4 [★★ 进阶选读] 连续时间 ELBO 紧致性结论与 $\sigma$-VAE 稳定走廊界

<a name="sec-17-4-1"></a>

### 17.4.1 连续时间吸收态 ELBO 零间隙结论（完整证明见[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)）

在吸收态连续时间马尔可夫链上，当去噪网络采用 **SUBS 参数化**（不给吸收态 `[M]` 分配概率，且所有未遮挡位原样输出已知词）时，离散步长 $\Delta\tau_{\mathrm{rev}} \to 0$ 的极限给出一条核心物理结论：**对任意严格单调掩码调度（$\bar{\alpha}_0 = 1,\ \bar{\alpha}_1 = 0$），贝叶斯最优去噪器 $p^*$ 的连续时间负 ELBO 积分与调度函数形态完全无关，且零间隙精确等于真实序列联合熵 $H(X_1, \dots, X_L)$**。换言之，线性调度与余弦调度改变的只是训练期方差分布与采样步进节奏，并不扭曲理论最优目标；反之，若模型退化为忽略双向上下文的独立分解模型，其负 ELBO 超额损失精确等于各位置间的互信息（在 `E17-14` 的强相关 $4 \times 4$ 分布中，联合熵 `2.045 nats`、独立分解 `2.566 nats`，差值精确等于互信息 `0.522 nats`）。

一般 $L$ 维生成元矩阵指数、奇点相消与多坐标零间隙的完整数学证明统一归口于[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)，此处不再重复展开。工程采样时须注意：有限步网格的脱掩概率必须用精确差分 $p_{\mathrm{unmask}} = (\bar{\alpha}_{\tau_{\mathrm{rev}}-\Delta\tau_{\mathrm{rev}}} - \bar{\alpha}_{\tau_{\mathrm{rev}}})/(1 - \bar{\alpha}_{\tau_{\mathrm{rev}}})$，而不能在末步直接套用一阶导数近似（否则会越出 `[0, 1]` 概率区间）。

<a name="sec-17-4-2"></a>

### 17.4.2 $\sigma$-VAE 李雅普诺夫稳定下界与双级香农容量上界

在各向同性平稳线性高斯轨迹 $\mathbf{z}_{t+1} = a\mathbf{z}_t + \mathbf{u}_t$（单维方差 $\sigma_z^2$）与维纳岭收缩反馈 $\lambda_{\mathrm{cl}} = \frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\mathrm{inj}}^2}(a + \eta)$ 下，开环误差长期方差有界当且仅当 $|\lambda_{\mathrm{cl}}| < 1$，由此直接反解出防止暴露偏差发散的**李雅普诺夫稳定下界** $\sigma_{\min}$：

$$\frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\mathrm{inj}}^2}(a + \eta) < 1 \iff \sigma_{\mathrm{inj}} > \sigma_{\min} \triangleq \sigma_z\sqrt{\max(a + \eta - 1,\; 0)} \tag{17-26}$$

其中 $\sigma_z$ 为单维信号标准差，$a$ 为自回归转移系数，$\eta$ 为开环分布外增益，$\sigma_{\min}$ 为防止误差发散的最小噪声下界（本例 `0.1414`）。另一方面，要求帧率 $f_r$ 下的 $D$ 维连续通道至少承载最低有效声学信息率 $R_{\min}$（单位 `bps`），由 $f_r \cdot \frac{D}{2}\log_2(1 + \sigma_z^2/\sigma_{\mathrm{inj}}^2) \ge R_{\min}$ 反解出防止后验坍缩的**香农容量上界** $\sigma_{\max}$：

$$\sigma_{\mathrm{inj}} \le \sigma_{\max} \triangleq \frac{\sigma_z}{\sqrt{2^{2 R_{\min} / (D f_r)} - 1}} \tag{17-27}$$

其中 $\sigma_{\max}$ 为防止信息淹没的最大噪声上界，$D$ 为潜向量维数，$f_r$ 为潜帧率。代入 $f_r = 7.5\ \mathrm{Hz},\ \sigma_z = \sqrt{0.5} \approx 0.707$ 与 $\sigma_{\min} = 0.1414$，三组配置立即决定安全走廊是否开启：

| 架构配置（潜维 $D$） | 目标下限 $R_{\min}$ | 香农上界 $\sigma_{\max}$ | 与 $\sigma_{\min}=0.1414$ 的走廊状态 |
|---|---:|---:|---|
| 单路全频（$D=64$） | `1,000 bps` | **`0.172`** | 严带 `[0.1414, 0.172]` 存在 |
| 双路残差（$D=64$） | `500 bps` | **`0.393`** | 宽带 `[0.172, 0.393]` 容下 `0.35`（`563 bps`） |
| 窄潜维反例（$D=16$） | `1,000 bps` | **`0.0022`** | $\sigma_{\max} \ll \sigma_{\min}$，安全走廊闭合无解 |

---

<a name="sec-17-5"></a>

## 17.5 失效边界总表、试听音频索引与独立习题册

<a name="sec-17-5-1"></a>

### 17.5.1 全章核心机制失效边界与选型总表

| 核心机制 | 最佳适用场景 | 一句话可证伪失效边界 | 工程补救手段 |
|---|---|---|---|
| **变分高斯连续 AR（MELLE）** | 轻量单阶段无 VQ 短中句合成 | 纯 $L_2$ 回归致频谱模糊与帧停滞；单峰高斯难拟合复杂多峰韵律 | 加频谱通量 $\mathcal{L}_{\mathrm{flux}}$；长句升至 $\sigma$-VAE + 扩散头 |
| **$\sigma$-VAE + NTD / LSD（VibeVoice、CALM）** | 长对话或端侧 CPU 高保真连续流 | 无 $\sigma$-VAE 时 $\lambda_{\mathrm{cl}}>1$ 数十秒发散；过噪超上界致信息坍缩；多步头在 CPU 难破实时 | 按单路 `[0.1414, 0.172]` 或双路 `[0.172, 0.393]` 定界；端侧改用 LSD 1 步头 |
| **非对称 16→48 kHz VAE + 块流匹配（VoxCPM2）** | 录音室 `48 kHz` 零样本高相似度合成 | 非对称超分属生成先验补全，对分布外乐器泛音与声学指纹无物理保真保证 | 结合半离散 FSQ 稳语义；科学/工业测声保留原始 `48 kHz` 输入 |
| **吸收态离散扩散、块扩散与 VRPO** | 零样本词级编辑、多语并行与高吞吐解码 | 全序列扩散无法复用 KV 且 TTFA 等同全句；$S\le 2$ 引发拼缝毛刺；朴素 DPO-ELBO 带琴生偏差 | 流式改用块扩散（$B_{\mathrm{blk}}=16$）；对齐启用 VRPO（$n_{\mathrm{mask}}=1$ + 对偶配对） |

<details data-pdf-mode="open-compact"><summary>音频索引：本章 6 段确定性 16 kHz / 2.56 s 零 GPU 试听音频总表（共享增益 1.0752）</summary>

全部 6 段音频由 [`generate_ch16_audio.py`](../codes/chapters/ch16/examples/generate_ch16_audio.py) 基于同一真实英文男声母源（`en_male_clean.wav`）确定性加工导出（元数据见 [`MANIFEST.json`](../codes/chapters/ch16/audio/MANIFEST.json)，试听前请调低音量）：

| 音频文件（归属小节） | RMS / Peak (dBFS) | 对数梅尔 RMSE | 听觉焦点与核心诊断 |
|---|---:|---:|---|
| [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav)（§17.1.1） | `-16.6` / `-1.8` | `0.00` | `0.00–2.56 s` 干净真实男声参考 |
| [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav)（§17.1.1） | `-14.4` / `-1.4` | `4.49` | `12.5 Hz` 四质心粗谱塌缩叠高频蜂鸣 |
| [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav)（§17.2.2） | `-17.7` / `-4.4` | `2.60` | 后半 `1.28–2.56 s` 漂移飙至 **`3.48`** 爆发金属畸变 |
| [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav)（§17.2.2） | `-16.9` / `-3.5` | `0.29` | 后半 RMSE 压至 **`0.32`**（较无 $\sigma$-VAE 降 `11.0×`） |
| [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav)（§17.3.1） | `-18.1` / `-3.4` | `1.81` | 准确率 `56.3%`，`0.58–2.02 s` 突兀拼缝跳帧 |
| [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav)（§17.3.1） | `-16.6` / `-1.8` | **`0.027`** | 准确率 **`100%`**，无拼缝复原且优于连续滚出残差 `0.29` |

</details>

<a id="sec-17-5-2"></a><a id="sec-17-5-3"></a>

### 配套动手微玩具与独立习题册（E17-01 ～ E17-14，共 14 题）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **14 道零 GPU 分阶练习（E17-01 ～ E17-14）**收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（跨章复用 `toy05`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 05`，直观体验流匹配与连续轨迹在强引导下的过冲失真（支持 `--in your_voice.wav`；附加 `--student` 时校验第 8 章 `E08-05` 双条件 CFG 填空，本章专属练习请运行下方 `check ch17`）。
- **打开本章完整习题与分步解析**：[第 17 章 · 扩展专题 Ⅰ：无 Tokenizer 连续潜空间与离散扩散音频语言模型 · 配套习题册（14 题）](../exercises/ex17_continuous-and-diffusion-audio-lm.md)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E17-01` 或 `check ch17`

## 延伸阅读与核心文献

1. **连续潜空间与 1 步流映射**：MELLE (`arXiv:2407.08551`); Flow Map Matching & LSD (`arXiv:2406.07507`, `2505.18825`); Microsoft VibeVoice (`arXiv:2508.19205`, `2601.18184`); Kyutai CALM & Pocket-TTS (`arXiv:2509.06926`); MingTok-Audio (`arXiv:2511.05516`); OpenBMB VoxCPM2 (`arXiv:2606.06928`).
2. **吸收态离散扩散、块扩散与 VRPO**：MDLM (`arXiv:2406.07524`); LLaDA (`arXiv:2502.09992`); ReMDM (`arXiv:2503.00307`); Block Diffusion / BD3-LM (`arXiv:2503.09573`); LLaDA 1.5 / VRPO (`arXiv:2505.19223`); DIFFA-2 (`arXiv:2601.23161`); LLaDA-TTS (`arXiv:2603.26364`); Omni-Diffusion (`arXiv:2603.06577`); OmniVoice (`arXiv:2604.00688`); Chatterbox-Flash (`arXiv:2605.30748`).
3. **语音编辑、声音转换与生态总账**：kNN-VC (`arXiv:2305.18975`); FluentEditor2 (`arXiv:2410.03719`); Step-Audio-EditX (`arXiv:2511.03601`); 完整商业季度对比与开源四层许可清册见[生态与合规总库](../site/ecosystem.html#tab-sota)与 [HB-06 §3.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3).
