# 第 17 章 · 扩展专题 Ⅰ：无 Tokenizer 连续潜空间与离散扩散音频语言模型

🌐 **简体中文** ｜ [English](../chapters_en/17_continuous-and-diffusion-audio-lm.md)

写完一段 10 秒配音，突然发现第 4 秒念错了一个词——传统自回归语音大模型就像一台老式打字机，只能从左往右一格格敲字，没法只改中间那两个字而保持前后语调无缝贴合；与此同时，把连续声波压成离散 token 就像把油画转成马赛克，码本太少会听出发扁的金属味，叠到 8 层又会把推理速度拖慢好几倍。承接前 16 章核心主干的收官，本章作为四大前沿选修的第 1 篇，系统拆解第 1 章确立的**范式 F（Paradigm F）**如何从两条正交路径打破这两道天花板：

- **路线 F-A（无 Tokenizer 连续潜空间 LM）**：取消离散量化，让主干直接预测连续声学向量（代表系统：**CALM / Pocket-TTS**、**VibeVoice**，及下文各节展开的 MELLE、AudioCALM、MingTok-Audio 与 VoxCPM2）；
- **路线 F-B（吸收态掩码离散扩散与块扩散）**：把单向自回归改为双向并行解蔽与块间 KV 缓存（代表系统：**DIFFA-2**、**LLaDA-TTS**，及下文展开的 OmniVoice、Chatterbox-Flash、Omni-Diffusion 与偏好对齐算法 VRPO）。

> **轻量化阅读指引与实验联动（关卡 3，资料截止：2026-12-25）**：默认已掌握第 0、3、5、12～14 章基础。
>
> - **算法与架构主干**：§17.1 → §17.2（连续潜空间与 $\sigma$-VAE 走廊、LSD 单步头、非对称 VAE）→ §17.3（吸收态扩散、块扩散与 VRPO）→ §17.5，首遍可跳过 `[★★ 进阶选读]` 的 §17.4 与[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)。
> - **手册与交互工具**：联动 [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md)、[HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)、[Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html)、[Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 与本章 [Sim-14 微模拟器](../assets/readme/lab/sim14_masked_diffusion_lm.html)。
> - **目录编号兼容说明**：因全书章节重排保持脚本向后兼容，本章（第 17 章）零 GPU 代码核与试听音频沿用历史编号 `ch16`——入口 [`chapter16_experiments.py`](../codes/chapters/ch16/chapter16_experiments.py)、音频 [`generate_ch16_audio.py`](../codes/chapters/ch16/examples/generate_ch16_audio.py) 与 `ch16_*.wav`；正文题号与统一 CLI `omni_lab.py` 均使用 `E17-01`～`E17-14`。

### 本章核心符号速查

| 符号 | 含义 | 首次出现 / 关键直觉 |
|---|---|---|
| $C_{\mathrm{frame}},\ R_{\mathrm{cont}}$ | 连续潜帧单帧有效容量与等效码率 | §17.1.1：按 $\frac{D}{2}\log_2(1+\mathrm{SNR})$ 核算 |
| $\boldsymbol{\mu}_t,\ \boldsymbol{\sigma}_t,\ \mathcal{L}_{\mathrm{flux}}$ | 变分高斯头均值、标准差与频谱通量损失 | §17.2.1：负距离逼模型远离上一帧防停滞 |
| $\sigma_{\mathrm{inj}},\ \lambda_{\mathrm{cl}}$ | $\sigma$-VAE 噪声注入尺度与闭环误差谱半径 | §17.2.2：$\lvert\lambda_{\mathrm{cl}}\rvert < 1$ 才不发散 |
| $\sigma_{\min},\ \sigma_{\max}$ | 李雅普诺夫稳定下界与香农信息率上界 | §17.2.2 / §17.4.2：夹出双级安全走廊 |
| $\tau_{\mathrm{ddpm}},\ \tau,\ \tau_{\mathrm{mask}}$ | DDPM、流匹配 OT-CFM、吸收态扩散三套时间轴 | §17.3 开头：前两者与后者端点方向相反 |
| $f_\phi(\cdot,\tau_{\mathrm{src}},\tau_{\mathrm{dst}},\mathbf{h}_t)$ | LSD 双时间流映射头 | §17.2.3：把多步弯道 ODE 压成 1 步弦线 |
| $\bar{\alpha}_{\tau_{\mathrm{mask}}},\ w(\tau_{\mathrm{mask}})$ | 吸收态原词留存概率与 ELBO 失效率配重 | §17.3.1：线性调度下 $1/\tau_{\mathrm{mask}}$ 拉平期望分 |
| $B_{\mathrm{blk}},\ S_{\mathrm{blk}}$ | 块扩散单块宽度与块内解蔽步数 | §17.3.2：块间锁 KV 缓存、块内双向并行 |
| $N_{\mathrm{mc}},\ \rho$ | VRPO 固定前向预算与对偶配对相关系数 | §17.3.3：$n_{\mathrm{mask}}=1$ 加互补配对（$\rho<0$）省方差 |

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图与模拟器 | 对应实验 / 练习 |
|---|---|---|---|
| 离散量化天花板与范式 F 双路线全景（[§17.1](#sec-17-1)） | 式 (17-1) | 图 132 | [`E17-01`](#e17-01) |
| 无 Tokenizer 连续潜空间自回归与双级香农走廊（[§17.2](#sec-17-2)） | 式 (17-2) ～ 式 (17-12) | 图 72、Sim-14（Tab 2） | [`E17-02`](#e17-02) ～ [`E17-07`](#e17-07) |
| 吸收态掩码扩散、块扩散流式化与 VRPO 对齐（[§17.3](#sec-17-3)） | 式 (17-13) ～ 式 (17-23) | 图 17-SVG、图 17-SVG-2、Sim-14（Tab 1）、图 133、图 73、图 167、图 74 | [`E17-08`](#e17-08) ～ [`E17-13`](#e17-13) |
| 连续时间吸收态 ELBO 零间隙与 $\sigma$-VAE 走廊界（[§17.4](#sec-17-4)） | 式 (17-24) ～ 式 (17-27) | — | [`E17-14`](#e17-14) |

---

<a name="sec-17-1"></a>

## 17.1 为何突破离散 Tokenizer：量化天花板、多码本开销与范式 F 全景

<a name="sec-17-1-1"></a>

### 17.1.1 物理与信息论直觉：离散音频 Tokenizer 的三重结构性代价

把连续声波压成离散 token，就像把一幅油画转成有限色板的马赛克拼图。只要格子够密、色板够大，远看依然清晰；但为了迎合语言模型的上下文窗口而缩减帧率与码本数时，三类根植于离散化本身的代价会同时显现。

- **不可逆的速率-失真天花板**：任何以帧率 $f_r$ 与 $Q$ 层码本（每层词表 $V_q$）工作的离散编解码器，每帧信息容量上限锁定在 $\sum_{q=1}^{Q}\log_2 V_q$ 比特以内。单码本超低码率方案（如第 3 章的 $12.5\ \mathrm{Hz}$、$175\ \mathrm{bps}$ 语音 token）便于文本对齐，却丢弃了细腻气声、混响空间感与高频擦音，迫使声码器凭空补全声学细节。
- **多码本展开带来的延迟与显存带宽墙**：将码本叠至 $Q = 8$ 或 $Q = 16$ 层后，若展平为一维序列则上下文膨胀 $Q$ 倍、注意力算力增长 $Q^2$ 倍；若采用第 6 章的延迟模式（Delay Pattern），则至少引入 $(Q - 1)$ 帧固有滞后；若外挂深度变换器（Depth Transformer）或 MTP 子网，每帧串联小矩阵访存在低批量推理下受困于显存带宽瓶颈。
- **语义与声学张力及码本坍缩**：离散编码器训练期依赖直通估计器（STE）跨越不可微的最近邻查表，易出现死码与梯度偏差；即便引入 Mimi 的 Split-RVQ 或 FSQ 隐式格点，离散化仍把平滑的基频与共振峰切碎为硬跳变索引。

用一组极简手算对照表直接核对离散多码本与连续潜空间的账本（对应 `E17-01`，统一取 `24 kHz` 语音、`12.5 Hz` 帧率即每帧 `80 ms`、压缩比 `1,920×` 的 `10 s` 语音共 `125` 帧）：

| 账本维度 | 8-RVQ 离散流（Mimi 口径，$V_q=2{,}048$） | 32 维连续潜流（CALM 口径，$20\ \mathrm{dB}$ SNR） |
|---|---|---|
| **帧率与单帧时长** | `12.5 Hz`（`80 ms/帧`） | `12.5 Hz`（`80 ms/帧`） |
| **`10 s` 主干序列长** | 展平 `1,000` token（膨胀 `8×`） | 仅 **`125` 帧**（每帧占主干 1 槽） |
| **延迟模式固有滞后** | $(8 - 1)\times 80 = \mathbf{560\ \mathrm{ms}}$ | **`0 ms`**（零码本级联滞后） |
| **单帧信息容量** | $8\times 11 = \mathbf{88\ \mathrm{bits/frame}}$ | **`106.53 bits/frame`**（式 17-1） |
| **有效信息码率** | `1,100.0 bps` | **`1,331.6 bps`**（达离散流 `1.211×`） |

初学者常疑惑：32 维 `float32` 向量表面占 `1,024` 比特，为何要按信噪比算有效容量？这像一把刻着微米线却在轻微抖动的尺子——VAE 注入噪声、编码误差与预测不确定性构成等效高斯底噪，把每维可分辨状态数约束在香农信道容量之内。代入 `20 dB` 信噪比，先换算为线性功率比 $\mathrm{SNR} = 10^{20/10} = 100$（不要把分贝数 `20` 直接代入对数），可得每帧有效容量与等效码率：

$$\begin{aligned}
C_{\mathrm{frame}} &= \frac{D}{2}\log_2\!\bigl(1 + \mathrm{SNR}\bigr) = 16 \times \log_2(101) \approx 106.53\ \mathrm{bits/frame}, \\
R_{\mathrm{cont}} &= f_r\,C_{\mathrm{frame}} \approx 1{,}331.6\ \mathrm{bps}
\end{aligned} \tag{17-1}$$

其中 $D$ 为单帧连续潜向量维数（本例 $D = 32$），$\mathrm{SNR}$ 为通道线性信噪比（本例 $100$），$f_r$ 为潜帧率（本例 $12.5\ \mathrm{Hz}$），$C_{\mathrm{frame}}$ 与 $R_{\mathrm{cont}}$ 分别为单帧与每秒有效信息容量。系数为何是 $\frac{D}{2}$ 而非 $D$？因为香农公式按功率（幅度的平方）计信噪比，每 1 维实值高斯通道单次传输容量上限是 $\frac{1}{2}\log_2(1+\mathrm{SNR})$，故 $D$ 条独立实值通道叠加恰好乘以 $\frac{D}{2}$。单个 `32` 维连续潜向量在不拉长主干序列的前提下，容量已达 8 码本离散流的 **`1.211×`**。

> **即学即听 17-A `[真实人声母源衍生]`：连续真实语音与粗量化叠加蜂鸣对照（共享导出增益 `1.0752`，试听前请调低音量）**
>
> 两段 `2.56 s` 音频均源自同一真实英文男声母源（`en_male_clean.wav`）。第二段每 `80 ms` 做一次 `12.5 Hz` 四质心粗量化与 `3.6 kHz` 窄带截断，再施加波形幅度取整与 `4.65 / 5.45 / 6.35 kHz` 高频金属蜂鸣；在相同导出增益下，仅粗量化（含窄带截断）、仅高频蜂鸣、两者叠加的对数梅尔 RMSE 依次为 `8.8679`、`4.2308` 与 `4.4871`。
>
> | 试听音频 | 关键时间戳与听觉定位 | 对数梅尔 RMSE | 核心物理要点 |
> |---|---|---:|---|
> | [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav) | 全程 `0.00–2.56 s` 真实英文男声参考（`en_male_clean.wav`） | $0.0000$ | 干净真实人声锚点：自然基频起伏与连续频谱包络 |
> | [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav) | 重点听 `0.58–2.02 s` 粗码音色台阶与高频金属蜂鸣 | $4.4871$ | `12.5 Hz` 四质心粗谱塌缩叠加波形取整与 `>4.2 kHz` 金属蜂鸣 |

<a name="sec-17-1-2"></a>

### 17.1.2 范式 F 双路线坐标与架构对照

跳出“离散 token + 左到右自回归”双定式后，2024～2026 年的范式 F 分化出两条正交主线：

- **路线 F-A（无 Tokenizer 连续潜空间自回归与局域扩散）**：保留因果主干对可变时长与流式输出的天然亲和，移除离散 VQ/RVQ 瓶颈，由隐状态 $\mathbf{h}_t$ 驱动连续采样头——包括变分高斯头（MELLE）、1 步拉格朗日流映射头（CALM / Pocket-TTS）、逐 token 扩散头（SALAD / VibeVoice）及局域块流匹配头（DiTAR / AudioCALM / VoxCPM2）。
- **路线 F-B（吸收态掩码离散扩散与块扩散）**：将单向因果主干改为双向自注意力，在前向掩码时间 $\tau_{\mathrm{mask}} \in (0, 1]$ 上把目标 token 逐步替换为吸收态 `[M]`，推理时在固定步数内并行解蔽，或经块间因果 KV 缓存实现流式低首响（DIFFA-2、LLaDA-TTS、OmniVoice、Chatterbox-Flash、Omni-Diffusion）。

| 维度 | 范式 C/D（离散 AR） | 范式 E（Thinker–Talker） | 路线 F-A（连续潜空间 LM） | 路线 F-B（吸收态离散扩散 LM） |
|---|---|---|---|---|
| **音频表征** | 单/多码本 RVQ / Split-RVQ | 连续输入 + 多码本 RVQ 输出 | 连续梅尔谱或 AudioVAE / $\sigma$-VAE | 离散语音/多模态 token + `[M]` 吸收态 |
| **序列化方式** | 左到右自回归（延迟或深度网） | Thinker 文本 + Talker 因果 | 因果主干 + 逐帧/逐块连续生成头 | 全序列双向并行解蔽，或半自回归**块扩散** |
| **量化上限** | 受码率与码本层数硬限制 | 输出端仍受离散 Codec 制约 | **无离散 VQ 瓶颈**（原生可达 48 kHz） | 存在离散词表地板，无需多码本深度展开 |
| **核心挑战** | 码本坍缩、深度访存与长漂移 | 双 KV 调度与跨系统对齐 | **连续暴露偏差**、多峰模糊与采样 NFE | 变长流式约束、ELBO 方差与 **VRPO 对齐** |
| **原位编辑** | 因果掩码无法看见右侧韵律 | 仅支持重合成，难无缝插改 | 局域流匹配可补全，主干仍单向 | **原生零样本无缝插删替换**（双向上下文） |
| **代表旗舰** | GLM-4-Voice、Moshi、MiMo-Audio | Qwen3/3.5-Omni、MiniCPM-o 4.5 | MELLE、CALM/Pocket-TTS、VibeVoice、VoxCPM2 | DIFFA-2、LLaDA-TTS、OmniVoice、Omni-Diffusion |

![图132 范式 F 无 Tokenizer 连续潜空间双架构对照：左栏 Kyutai CALM / Pocket-TTS（12.5 Hz 连续 Mimi-VAE + LSD 单步流映射头），右栏 Microsoft VibeVoice（7.5 Hz 双路 σ-VAE + 4 层流式扩散头，对比自回归 MELLE）](../figures/fig132_concept_continuous_lm_calm_vibevoice.png)

读 **图 132** 按三步把握连续潜空间主干与生成头的分工：

- **左栏 `(a)`（Kyutai CALM / Pocket-TTS）**：$24\ \mathrm{kHz}$ 波形经去掉 RVQ 的连续 Mimi-VAE（$12.5\ \mathrm{Hz}$）进入因果 LM，再由 $N_{\mathrm{FE}}=1$ 的 LSD 单步流映射头直达 $\hat{\mathbf{z}}_{t+1}$；下方两小图分别点明拒绝掉入双峰谷底的 MSE 均值，以及 LSD 把 16 步弯曲 ODE 压缩成 1 条直达弦线的原理。
- **右栏 `(b)`（Microsoft VibeVoice）**：$7.5\ \mathrm{Hz}$ 语义编码与声学 $\sigma$-VAE 拼入 Qwen2.5 主干后交由 4 层逐帧扩散头采样；左下条形图直接对比 `90 min` 播客帧数——$50\ \mathrm{Hz}$ 需 `270k`、$12.5\ \mathrm{Hz}$ 需 `67.5k` 均超出 `64K` 窗口，唯有 $7.5\ \mathrm{Hz}$ 的 `40.5k` 稳落预算内。
- **右下“$\sigma$-VAE 稳方差防塌缩”小图辨析**：此处纵轴追踪编码器后验标准差 $\sigma_\phi$——普通 VAE 随训练向下塌缩至零（红虚线），$\sigma$-VAE 将其锁在青绿稳态带内以抑制自回归漂移（与下文图 72(a) 向上发散的预测误差曲线物理量互逆）。

> **失效边界**：取消离散 token 并非无代价替代。若业务核心是极低码率弱网通信（`< 500 bps`）或直接复用标准 `vLLM` 离散采样内核，低帧率离散编解码器（第 3 章）在部署兼容性上依然占优；未加噪声正则化的连续自回归在长句上反而比离散采样更早漂移失稳。

---

<a name="sec-17-2"></a>

## 17.2 无 Tokenizer 连续潜空间音频语言模型（MELLE、VibeVoice、CALM、VoxCPM2）

当语言模型直接预测连续向量 $\mathbf{z}_t \in \mathbb{R}^D$ 时，三个在离散世界里被词表掩盖的数学难题立即浮出水面：**单峰均值回归模糊与帧停滞**、**开环连续暴露偏差**、以及**多峰采样的步数延迟**。本节沿四级演进阶梯逐一拆解：

1. **MELLE（§17.2.1）**：以变分对角高斯头与频谱通量损失打破帧停滞，证实无 VQ 连续 AR 可行；
2. **VibeVoice（§17.2.2）**：以 $\sigma$-VAE 双级香农走廊压制长程漂移，配 4 层逐帧扩散头解锁 90 分钟长播客；
3. **CALM / Pocket-TTS、AudioCALM 与 MingTok-Audio（§17.2.3）**：以 1 步拉格朗日自蒸馏（LSD）拆除逐帧 NFE 墙，在普通笔记本 CPU 跑出约 $6\times$ 实时，并向通用音频与连续统一表征延伸；
4. **VoxCPM2（§17.2.4）**：以非对称 $16\ \mathrm{kHz}\to 48\ \mathrm{kHz}$ AudioVAE V2 与半离散 FSQ 局域块流匹配实现录音室全频带输出。

<a name="sec-17-2-1"></a>

### 17.2.1 连续自回归高斯似然与 MELLE 变分频谱通量（`arXiv:2407.08551`）

语音声学帧天生具有多峰性：同一个音节可以偏亮（$+1.0$）或偏暗（$-1.0$）发出，而正中间 $0.0$ 是概率为零的“死谷”。确定性均方误差（MSE）为最小化 $\frac{1}{2}(\hat{z}-1)^2+\frac{1}{2}(\hat{z}+1)^2$，只能输出均值 $0.0$，导致共振峰涂抹发闷（图 132a 左下红叉）。同时，相邻 `10 ms` 梅尔帧高度自相关，模型容易直接把上一帧 $\mathbf{y}_{t-1}$ 抄到第 $t$ 帧，在开环生成时卡死在拉长单音上。**MELLE**（`arXiv:2407.08551`）用单阶段因果 Transformer 直接建模连续梅尔帧，借变分高斯头恢复多样性，借频谱通量损失打破停滞。

#### 核心式 1：MELLE 变分高斯头、目标中心 KL 先验与频谱通量复合损失（`E17-02`）

先沿着单帧前向数据流看清挂载位置：`主干隐状态 h_t → 变分投影头 (μ_t, ln σ_t^2) → 重参数化采样 z_t → 线性映射得预细化梅尔帧 γ_t → PostNet 细化得 ŷ_t`。

四项损失各管一段：$\mathcal{L}_{\mathrm{KL}}$ 管 $(\boldsymbol{\mu}_t,\boldsymbol{\sigma}_t)$ 防方差失控；$\mathcal{L}_{\mathrm{flux}}$ 管 $\boldsymbol{\mu}_t$ 治帧停滞；$\mathcal{L}_{\mathrm{reg}}$ 同时管 $\boldsymbol{\gamma}_t$ 与 $\hat{\mathbf{y}}_t$ 保重建准度；$\mathcal{L}_{\mathrm{stop}}$ 管帧末停止分类头。变分采样头写法如下：

$$\bigl[\boldsymbol{\mu}_t,\; \ln\boldsymbol{\sigma}_t^2\bigr] = \mathbf{W}_G \mathbf{h}_t + \mathbf{b}_G, \qquad \mathbf{z}_t = \boldsymbol{\mu}_t + \boldsymbol{\sigma}_t \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \tag{17-2}$$

其中 $\mathbf{h}_t \in \mathbb{R}^d$ 为因果主干隐状态，$\mathbf{W}_G \in \mathbb{R}^{2D\times d}, \mathbf{b}_G \in \mathbb{R}^{2D}$ 投影出对角高斯均值 $\boldsymbol{\mu}_t$ 与对数方差 $\ln\boldsymbol{\sigma}_t^2$，$\odot$ 为逐元素乘积，$\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 为外部标准高斯噪声。这里有两处巧思：第一，预测**对数方差**再取指数天然保证方差恒正；第二，把随机性剥离给外部噪声 $\boldsymbol{\epsilon}$（重参数化），梯度就能顺畅回传给 $\boldsymbol{\mu}_t$ 与 $\boldsymbol{\sigma}_t$。

对预测分布 $q_\theta(\mathbf{z}_t \mid \mathbf{h}_t) = \mathcal{N}(\boldsymbol{\mu}_t, \operatorname{diag}(\boldsymbol{\sigma}_t^2))$ 与先验 $p(\mathbf{z}_t) = \mathcal{N}(\mathbf{m}_p, \sigma_p^2\mathbf{I})$，逐帧负对数似然 $\mathcal{L}_{\mathrm{NLL}}$ 与解析 KL 散度 $D_{\mathrm{KL}}$ 为：

$$\begin{aligned}
\mathcal{L}_{\mathrm{NLL}}(\mathbf{z}_t) &= -\ln \prod_{d=1}^{D} \frac{1}{\sqrt{2\pi\sigma_{t,d}^2}}\exp\!\left(-\frac{(z_{t,d} - \mu_{t,d})^2}{2\sigma_{t,d}^2}\right) = \frac{1}{2}\sum_{d=1}^{D}\left(\ln(2\pi) + \ln\sigma_{t,d}^2 + \frac{(z_{t,d} - \mu_{t,d})^2}{\sigma_{t,d}^2}\right), \\
D_{\mathrm{KL}}\!\bigl(q_\theta \,\|\, p\bigr) &= \frac{1}{2}\sum_{d=1}^{D}\left(\ln\frac{\sigma_p^2}{\sigma_{t,d}^2} + \frac{\sigma_{t,d}^2 + (\mu_{t,d} - m_{p,d})^2}{\sigma_p^2} - 1\right)
\end{aligned} \tag{17-3}$$

式中 $D$ 为特征维数，$\mathbf{m}_p, \sigma_p$ 为先验中心与标准差，$q_\theta$ 与 $p$ 分别为预测对角高斯与先验分布。细心的读者会问：刚推完高斯 $\mathcal{L}_{\mathrm{NLL}}$，为何下面的 MELLE 总损失里却没有它？因为在声学梅尔重建中，直接优化带自适应方差的 NLL 会让模型在难帧故意拉大方差 $\sigma_{t,d}^2$ 逃避误差惩罚，反而换来发糊的梅尔谱。

因此 MELLE 改用 $L_1+L_2$ 双支回归 $\mathcal{L}_{\mathrm{reg}}$ 管准度，把 KL 先验中心架在真值帧 $\mathbf{m}_p = \mathbf{y}_t^{\mathrm{gt}}, \sigma_p = 1$ 上锁住方差，并在 $\boldsymbol{\mu}_t$ 上叠加带**负号**的频谱通量项 $\mathcal{L}_{\mathrm{flux}}$——最小化负距离逼迫当前帧远离上一帧真值，专治“抄写上一帧作业”，同时由 $\mathcal{L}_{\mathrm{reg}}$ 拉回当前真值防跑飞：

$$\begin{aligned}
\mathcal{L}_{\mathrm{MELLE}} &= \mathcal{L}_{\mathrm{reg}} + \lambda_{\mathrm{KL}}\,\mathcal{L}_{\mathrm{KL}} + \lambda_{\mathrm{flux}}\,\mathcal{L}_{\mathrm{flux}} + \lambda_{\mathrm{stop}}\,\mathcal{L}_{\mathrm{stop}}, \\
\mathcal{L}_{\mathrm{reg}} &= \sum_{t=0}^{T-1}\Big[\bigl\|\boldsymbol{\gamma}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_1 + \bigl\|\boldsymbol{\gamma}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_2^2 + \bigl\|\hat{\mathbf{y}}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_1 + \bigl\|\hat{\mathbf{y}}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_2^2\Big], \\
\mathcal{L}_{\mathrm{KL}} &= \frac{1}{2}\sum_{t=0}^{T-1}\sum_{d=1}^{D}\Big(\sigma_{t,d}^2 + \bigl(\mu_{t,d} - y_{t,d}^{\mathrm{gt}}\bigr)^2 - 1 - \ln\sigma_{t,d}^2\Big), \\
\mathcal{L}_{\mathrm{flux}} &= -\sum_{t=1}^{T-1}\bigl\|\boldsymbol{\mu}_t - \mathbf{y}_{t-1}^{\mathrm{gt}}\bigr\|_1
\end{aligned} \tag{17-4}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{y}_t^{\mathrm{gt}},\ \boldsymbol{\gamma}_t,\ \hat{\mathbf{y}}_t$ | 输入/输出 | 第 $t$ 帧真实梅尔谱、预细化预测与 PostNet 细化预测 | $\mathbb{R}^{D}$，$t \in \{0,\dots,T-1\}$ |
| $\boldsymbol{\mu}_t,\ \boldsymbol{\sigma}_t$ | 状态 | 对角高斯变分头的预测均值与逐维标准差 | $\mathbb{R}^{D}$，$\sigma_{t,d} > 0$ |
| $\mathcal{L}_{\mathrm{KL}}$ | 目标 | 相对目标中心先验 $\mathcal{N}(\mathbf{y}_t^{\mathrm{gt}}, \mathbf{I})$ 的解析 KL 正则 | 标量 $\ge 0$，当且仅当 $\boldsymbol{\mu}_t=\mathbf{y}_t^{\mathrm{gt}}, \boldsymbol{\sigma}_t=\mathbf{1}$ 归零 |
| $\mathcal{L}_{\mathrm{flux}}$ | 目标 | 鼓励高斯均值偏离上一帧真值的负 $L_1$ 频谱通量项 | 标量 $\le 0$，抄写上一帧时恒为 `0` |
| $\lambda_{\mathrm{KL}}, \lambda_{\mathrm{flux}}, \lambda_{\mathrm{stop}}$ | 调控 | KL、频谱通量与停止预测损失（$\mathcal{L}_{\mathrm{stop}}$ 为逐帧预测语音终止标志的二元交叉熵）权重 | 论文训练取 `0.1 / 0.5 / 1.0`（`E17-02` 取 `0.01 / 0.5`） |

> **30 秒代入验算**：① **4 维高斯 NLL 逐维手算**：取 $\sigma=0.5$（$\sigma^2=0.25$），单维常数项 $\frac{1}{2}\ln(2\pi\times 0.25) = 0.2258\ \mathrm{nats}$，逐维代入式 `(17-3)`：
>
> | 维度 $d$ | 观测 $z_{t,d}$ | 均值 $\mu_{t,d}$ | 平方差 $(z_{t,d}-\mu_{t,d})^2$ | 单维 NLL（`nats`） |
> |---|---:|---:|---:|---:|
> | $d=1$ | `1.2` | `1.0` | `0.04` | `0.2258 + 0.0800 = 0.3058` |
> | $d=2$ | `-0.4` | `-0.5` | `0.01` | `0.2258 + 0.0200 = 0.2458` |
> | $d=3$ | `0.8` | `0.6` | `0.04` | `0.2258 + 0.0800 = 0.3058` |
> | $d=4$ | `-0.6` | `-0.3` | `0.09` | `0.2258 + 0.1800 = 0.4058` |
>
> 四维合计 $\mathbf{1.2632\ \mathrm{nats}}$（与各向同性闭式 $2\ln(2\pi\times 0.25) + 0.18/0.50 = 0.9032 + 0.36$ 偏差 `0.0`）。
>
> ② **抄写上一帧 vs. 动态跟随对照（`E17-02`，$24\times 16$ 演化谱场）**：令 $\boldsymbol{\mu}_t=\mathbf{y}_t^{\mathrm{gt}}, \boldsymbol{\sigma}_t=\mathbf{1}$ 时 KL 精确为 `0.0`，置零均值时 KL 升至 `4.4604`；下表对比两种预测策略的通量与总损失：
>
> | 预测策略 | 逐帧平均通量 $\mathcal{L}_{\mathrm{flux}}$ | 原式求和通量 | `E17-02` 总损失 |
> |---|---:|---:|---:|
> | 机械抄写上一帧（$\boldsymbol{\mu}_t = \mathbf{y}_{t-1}^{\mathrm{gt}}$） | `0.0000` | `0.0000` | **`8.2835`** |
> | 动态跟随真值演化 | **`-3.4561`** | `-79.4897` | **`0.6200`** |

<details data-pdf-mode="open-compact"><summary>推导证明：MELLE 退化极限、时间归一化口径与同期连续生成脉络</summary>

1. **NLL 退化与时间归一化口径**：当 $\sigma_{t,d}\equiv\sigma$ 时，式 `(17-3)` 精确退化为 $\frac{D}{2}\ln(2\pi\sigma^2)+\|\mathbf{z}_t-\boldsymbol{\mu}_t\|_2^2/(2\sigma^2)$。声学训练若直接放开自适应方差 NLL，模型会拉大难帧方差逃避惩罚，因此 MELLE 在梅尔重建侧改用 $L_1+L_2$ 双支回归。记式 `(17-4)` 的回归、KL 与通量总和为 $R, K, F$，教学核 `melle_composite_loss` 取逐帧与逐帧对均值 $L_{\mathrm{demo}}=(R+\lambda_{\mathrm{KL}}K)/T + \lambda_{\mathrm{flux}}F/(T-1)$，相对原式使通量权重多乘 $T/(T-1)$。
2. **同期连续生成脉络**：**Hojo-TTS-Light V2**（`arXiv:2612.20795v1`）分离冻结 VAE 均值编码、停止预测与流匹配头；MELLE 继任者 **FELLE**（`arXiv:2502.11128`）把高斯头升级为逐 token 粗到细流匹配；潜扩散与块扩散路线还包括 **DiffVoice**（`2304.11750`）、**DiTTo-TTS**（`2406.11427`）、**SALAD**（`2410.16048`）、**DiTAR**（`2502.03930`）及跨模态 **Transfusion**（`2408.11039`）。

</details>

> **失效边界**：单峰对角高斯头在复杂情感与多说话人强韵律处仍存在平滑妥协；且未引入 $\sigma$-VAE 噪声护栏时，长句开环自回归容易触发暴露偏差漂移。

<a name="sec-17-2-2"></a>

### 17.2.2 $\sigma$-VAE 双级香农走廊、逐 token 扩散与 VibeVoice 演进（`arXiv:2508.19205`）

离散语言模型每步采样输出的始终是词表内合法嵌入；连续自回归模型却像**用复印机反复复印复印件**——第 $t$ 步潜向量偏离流形 $2\%$ 后被原样送回第 $t+1$ 步，若反馈放大系数超过 `1.0`，几十秒后便滑出解码流形爆发金属啸叫。普通连续 VAE 在追求低重建误差时还容易把后验方差压近于零（**左悬崖：方差坍缩**），把容错流形削成细刀锋；反之噪声注入过大则令信道信噪比归零、解码器忽略潜向量（**右悬崖：后验坍缩**）。微软研究院 **VibeVoice**（`arXiv:2508.19205`）引入 **$\sigma$-VAE** 噪声注入管道与 $7.5\ \mathrm{Hz}$ 超低帧率双路架构，在 $64\mathrm{k}$ 窗口内实现长达 90 分钟的多人连续语音合成。

#### 核心式 2：$\sigma$-VAE 固定方差噪声注入、7.5 Hz 步幅链与双级香农安全走廊（`E17-03`、`E17-04`）

$$\mathbf{z}_t = \boldsymbol{\mu}_\phi(\mathbf{x})_t + |\sigma| \odot \boldsymbol{\epsilon}_t, \qquad \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{64}) \tag{17-5}$$

其中 $\boldsymbol{\mu}_\phi(\mathbf{x})_t \in \mathbb{R}^{64}$ 为声学编码器均值输出，全局或帧级尺度 $\sigma \sim \mathcal{N}(0, C_\sigma^2)$（因为正态抽样可正可负，取绝对值 $|\sigma|$ 表示非负噪声幅度并逐维乘到标准噪声 $\boldsymbol{\epsilon}_t$ 上；分析中记固定等效注入尺度为 $\sigma_{\mathrm{inj}}$），剥夺了编码器把方差压成零的自由度。

故意给潜向量加噪不是把特征弄脏了吗，为何反而能阻止自回归漂移？道理好比给一台容易失控的复印机装上阻尼器：训练时每次输入都带随机抖动，逼着预测头学会“不迷信上一帧的微小偏差”，把一步转移权重按维纳岭收缩因子 $\gamma$ 打折；只要打折后的闭环放大倍率 $\lambda_{\mathrm{cl}}$ 压到 `1` 以下，偶发偏差就会越传越小并自动回正（完整反解与香农上界 $\sigma_{\max}$ 推导见 §17.4.2 式 `(17-26)`～`(17-27)`）：

$$\gamma(\sigma_{\mathrm{inj}}) = \frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\mathrm{inj}}^2}, \qquad \lambda_{\mathrm{cl}} = \gamma(\sigma_{\mathrm{inj}})\,(a + \eta) < 1 \iff \sigma_{\mathrm{inj}} > \sigma_{\min} = \sigma_z\sqrt{\max(a + \eta - 1,\, 0)}$$

其中 $\sigma_z^2$ 为单维信号方差，$a$ 为一维平稳潜轨迹转移系数，$\eta$ 为开环分布外反馈增益，$\sigma_{\min}$ 为阻止误差发散的最小噪声下界。为将 90 分钟播客压入 `64k` 窗口，VibeVoice 镜像对称声学编解码器（各约 `340M`）采用六级步幅链 `[8, 5, 5, 4, 2, 2]`：

$$R_{\mathrm{VibeVoice}} = 8 \times 5 \times 5 \times 4 \times 2 \times 2 = 3{,}200 \implies f_r = \frac{24{,}000\ \mathrm{Hz}}{3{,}200} = 7.5\ \mathrm{Hz} \tag{17-6}$$

其中 $R_{\mathrm{VibeVoice}}$ 为总下采样倍率，$f_r$ 为 `7.5 Hz` 潜帧率（单帧 `133.33 ms`，90 分钟仅占 `40,500` 帧）。结合下文 §17.4.2 的稳定下界 $\sigma_{\min}$ 与香农容量上界 $\sigma_{\max}$，可精确统一 `fig72(b)` 中 **$\sigma = 0.35$ 与 $\sigma_{\max} = 0.172$ 的双级口径**：

| 走廊档位与通道口径 | 要求信息率 $R_{\min}$ | 稳定下界 $\sigma_{\min}$ | 香农上界 $\sigma_{\max}$ | $\sigma_{\mathrm{inj}}=0.35$ 落点与解释 |
|---|---:|---:|---:|---|
| **单路 1 kbps 严带**（纯声学承载全部语义+声学） | `1,000 bps` | `0.1414` | **`0.172`** | 仅 `[0.1414, 0.172]` 同时满足稳定与 `1 kbps` |
| **双路 500 bps 残差带**（VibeVoice 并联语义编码器） | `500 bps`（声学残差） | `0.1414` | **`0.393`** | **$\sigma=0.35$ 承载 `562.9 bps`**，稳落 **`[0.172, 0.393]`** |
| **后验坍缩模糊区**（过量噪声淹没信号） | `< 500 bps` | — | `> 0.393` | $\sigma=2.0$ 时容量塌至 `0.0849 bits/dim` |

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\boldsymbol{\mu}_\phi(\mathbf{x})_t,\ \mathbf{z}_t$ | 输入/输出 | 声学编码器均值与注入高斯噪声后的带噪潜向量 | $\mathbb{R}^{64}$，帧率 $f_r = 7.5\ \mathrm{Hz}$ |
| $\sigma_{\mathrm{inj}},\ \sigma_z^2$ | 调控/状态 | 等效训练噪声注入标准差与单维信号方差 | 本例 $\sigma_z^2 = 0.50$（$\sigma_z \approx 0.7071$） |
| $a,\ \eta$ | 状态/调控 | 一维平稳潜轨迹自回归转移系数与开环分布外反馈放大增益 | 基准取 $a = 0.96,\ \eta = 0.08$（$a + \eta = 1.04$） |
| $\gamma(\sigma_{\mathrm{inj}}),\ \lambda_{\mathrm{cl}}$ | 状态 | 维纳岭收缩因子 $\sigma_z^2/(\sigma_z^2+\sigma_{\mathrm{inj}}^2)$ 与反馈谱半径 | 稳定要求 $\lvert \lambda_{\mathrm{cl}}\rvert  < 1$ |
| $\sigma_{\min},\ \sigma_{\max}$ | 目标 | 李雅普诺夫稳定下界与香农信息率上界 | 稳定下界 `0.1414`；上界 `0.172`（1 kbps）/ `0.393`（500 bps） |

> **30 秒代入验算**：取 $a=0.96, \eta=0.08$（$a+\eta=1.04$）、$\sigma_z^2=0.50$、$D=64, f_r=7.5\ \mathrm{Hz}$，稳定下界 $\sigma_{\min}=\sqrt{0.50\times 0.04}=\mathbf{0.1414}$。下表横向对照 4 档 $\sigma_{\mathrm{inj}}$ 的收缩因子、闭环稳定性与有效声学码率（$240\log_2(1+0.50/\sigma_{\mathrm{inj}}^2)$）：
>
> | 噪声档位 $\sigma_{\mathrm{inj}}$ | 收缩因子 $\gamma$ | 闭环谱半径 $\lambda_{\mathrm{cl}}$ | 120 步误差 / `E17-03` 末帧 RMS | 有效声学码率 | 区域判定 |
> |---|---:|---:|---|---:|---|
> | `0.00`（无噪） | `1.0000` | `1.0400 > 1` | 放大 `110.7×` / RMS **`12.62`** | 无注入瓶颈 | 左悬崖：指数发散 |
> | `0.10`（欠噪） | `0.9804` | `1.0196 > 1` | 放大 `10.3×` / 持续抬头 | `1,361.4 bps` | 低于 `0.1414`，失稳 |
> | **`0.35`（稳态）** | **`0.8032`** | **`0.8353 < 1`** | RMS 压至 **`0.0944`**（降 `133.7×`） | **`562.9 bps`** | 稳落双路带 `[0.172, 0.393]` |
> | `2.00`（过噪） | `0.1111` | `0.1156 < 1` | 误差收敛但信号淹没 | **`40.8 bps`** | 右悬崖：后验坍缩 |

<details data-pdf-mode="open-compact"><summary>推导证明：维纳岭收缩求导、64k 续航账本与反馈同步假设说明</summary>

1. **岭收缩推导**：记创新项方差 $\sigma_u^2=(1-a^2)\sigma_z^2=0.0392$，预测损失 $\mathcal{L}(w)=\mathbb{E}[(z_{t+1}-w(z_t+\epsilon))^2]=(a-w)^2\sigma_z^2+w^2\sigma_{\mathrm{inj}}^2+\sigma_u^2$，对 $w$ 求导归零可得 $w^* = a\,\sigma_z^2/(\sigma_z^2+\sigma_{\mathrm{inj}}^2) = a\,\gamma(\sigma_{\mathrm{inj}})$。当 $\sigma_{\mathrm{inj}}=0.35$ 时 $w^*=0.77108$；若分布外反馈 $\eta$ 保持不收缩，则反馈系数为 $w^*+\eta\approx 0.85108$，仍严格小于 `1`。
2. **64k 上下文 90 分钟续航（`E17-04`）**：总窗 `65,536` 预留 `20%` 文本后剩 `52,428` 音频槽位——VibeVoice $7.5\ \mathrm{Hz}$ 支持 **`116.51 分钟`**，$12.5\ \mathrm{Hz}$ 单流支持 **`69.90 分钟`**，而 $50\ \mathrm{Hz}$ 展平 8 码本 EnCodec（`400 tok/s`）仅支持 **`2.18 分钟`**，续航差距逾 **`53×`**。

</details>

> **失效边界**：若单路连续编码器既无并联语义分支又把 $\sigma_{\mathrm{inj}}$ 拉高到 `0.35`，声学通道容量跌至 `562.9 bps` 将出现辅音含糊与语义漏字；须按单路严带 `[0.1414, 0.172]` 或双路残差带 `[0.172, 0.393]` 匹配架构。

> **即学即听 17-B `[真实人声母源衍生]`：暴露偏差在 `1.28 s` 后爆发 vs. $\sigma$-VAE 稳场（共享增益 `1.0752`）**
>
> 两段音频共享同一真实英文男声母源（`en_male_clean.wav`）与开环连续自回归初始步噪，将 25 Hz 潜轨迹偏差映射至短时频谱（含柔限幅与差异随机种子，下表数值为完整加工对照）。
>
> | 试听音频 | 关键时间戳与听觉变化 | 前半 / 后半 RMSE | 核心物理要点 |
> |---|---|---:|---|
> | [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav) | `0.00–1.28 s` 尚可辨认 → `1.28–2.56 s` 共振峰跑偏、金属毛刺爆发 | `1.1080` / **`3.4827`** | 无 $\sigma$-VAE（$\lambda_{\mathrm{cl}}=1.07$，全段 `2.5970`）复印机误差逐帧放大 |
> | [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav) | 全程紧锁原男声音色（重点对比后半段 `1.28–2.56 s`） | 全程 `0.2910` / 后半 **`0.3161`** | $\sigma=0.40$ 将 $\lambda_{\mathrm{cl}}$ 压至 `0.9224`，后半段失真降 **`11.02×`** |

![图72 连续潜空间自回归暴露偏差漂移与 sigma-VAE 噪声注入稳定窗口：左图对比无噪声、噪声不足与 sigma=0.35 稳态收敛（误差压缩 134 倍），右图展示失稳区、单路 1 kbps 严带与双路 500 bps 残差带及后验坍缩区](../figures/fig72_ch15_sigma_vae_posterior.png)

读 **图 72** 按 `(a) → (b)` 核对双级安全走廊与误差压缩倍数：

- **左图 `(a)`（对数纵轴，越低越稳）**：无 $\sigma$-VAE（$\lambda_{\mathrm{cl}}=1.04$，红线）与噪声不足（$\sigma=0.10 < 0.1414$，黄虚线）在 120 步内指数抬头，红线末帧 RMS 飙至 **`12.62`**（精确 `12.6183`）；启用 $\sigma=0.35$（青绿实线，$\lambda_{\mathrm{cl}}=0.8353$）将末帧 RMS 压在 **`0.0944`**，误差压缩 **`133.7×`**（图内取整 `134×`）。
- **右图 `(b)` 双级香农走廊着色**：蓝线（左轴）为反馈谱半径 $\lambda_{\mathrm{cl}}(\sigma)$，在红点线 $\sigma_{\min}=0.1414$ 穿过 `1.0` 失稳线；紫线（右轴）为重建失真 MSE。青绿深带 **`[0.1414, 0.172]`** 对应单路 `1 kbps` 严带；浅蓝带 **`[0.172, 0.393]`** 对应 VibeVoice 双路架构下声学通道 `500 bps` 残差带——绿点 $\sigma=0.35$ 正好落在此带内，实算容量 `562.9 bps`，其余词义与发音信息由并联的 $340\mathrm{M}$ 语义编码器分担；越过 `0.393` 则进入米黄后验坍缩区。

> **互动联动**：想亲手测试稳定走廊何时闭合、何时发散，可跳转下文 §17.3.1 的 **[Sim-14 微模拟器](../assets/readme/lab/sim14_masked_diffusion_lm.html)（Tab 2）**，依次点击 **`反例 C：σ=0.10 < 0.1414 暴露偏差发散`** 与 **`反例 D：窄潜维 D=16 稳定走廊彻底消失`**，对照 120 步展开包络实时核验。

#### 核心式 3：VibeVoice 逐 token 连续扩散头（Next-Token Diffusion）

为用单步隐状态生成多峰声学分布，VibeVoice 将声学 $\sigma$-VAE 与无 VAE 瓶颈的 ASR 语义编码器（各约 `340M`）相加送入 Qwen2.5（`1.5B / 7B`）主干，再由 4 层轻量扩散头（主版约 `123M`、流式版约 `40M`）按 DDPM 加噪预测损失联合优化；为与下节流匹配时间 $\tau$ 明确区分，此处 DDPM 加噪时间记为 $\tau_{\mathrm{ddpm}}$：

$$\mathcal{L}_{\mathrm{NTD}}(\theta, \psi) = \mathbb{E}_{t,\, \tau_{\mathrm{ddpm}},\, \boldsymbol{\epsilon}}\!\left[\Big\|\boldsymbol{\epsilon}_\psi\!\bigl(\sqrt{\bar{\alpha}_{\tau_{\mathrm{ddpm}}}}\,\mathbf{z}_t + \sqrt{1 - \bar{\alpha}_{\tau_{\mathrm{ddpm}}}}\,\boldsymbol{\epsilon},\; \tau_{\mathrm{ddpm}},\; \mathbf{h}_t\bigr) - \boldsymbol{\epsilon}\Big\|_2^2\right] \tag{17-7}$$

系数带根号是为了保总方差为 `1`（信号功率占比 $\bar{\alpha}_{\tau_{\mathrm{ddpm}}}$ 加噪声功率占比 $1-\bar{\alpha}_{\tau_{\mathrm{ddpm}}}$ 恒等于 `1`）；主干隐状态 $\mathbf{h}_t$ 通过 **AdaLN**（自适应层归一化，用 $\mathbf{h}_t$ 动态调节扩散头各层的缩放与平移）注入网络。注意时间轴方向：此处 DDPM 惯例以 $\tau_{\mathrm{ddpm}}=0$ 为洁净潜帧、$\tau_{\mathrm{ddpm}}=1$ 为纯噪声（去噪沿 $1\to 0$），与 §17.2.3 流匹配 OT-CFM 的 $\tau: 0 \to 1$（纯噪到洁净）方向相反。

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{z}_t,\ \mathbf{h}_t$ | 目标/条件 | 第 $t$ 帧 64 维连续潜目标与 Qwen2.5 主干输出的上下文隐状态 | $\mathbf{z}_t\in\mathbb{R}^{64}$，通过 AdaLN 调制扩散头 |
| $\tau_{\mathrm{ddpm}},\ \bar{\alpha}_{\tau_{\mathrm{ddpm}}}$ | 调控 | 连续 DDPM 加噪时间步（`0` 洁净、`1` 纯噪）及累积信噪保留系数 | $\tau_{\mathrm{ddpm}}\in[0, 1]$，$\bar{\alpha}_{\tau_{\mathrm{ddpm}}}$ 从 `1` 降至 `0` |
| $\boldsymbol{\epsilon},\ \boldsymbol{\epsilon}_\psi$ | 噪声/网络 | 标准高斯采样噪声与参数为 $\psi$ 的 4 层轻量噪声预测网络 | $\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0}, \mathbf{I}_{64})$，主版 `123M` / 实时版 `40M` |
| $\mathcal{L}_{\mathrm{NTD}}$ | 目标 | 主干 $\theta$ 与逐 token 扩散头 $\psi$ 联合优化的均方噪声预测损失 | 推理期配合 DPM-Solver 与 CFG 逐帧去噪 |

> **30 秒代入验算**：取帧率 $7.5\ \mathrm{Hz}$（单帧预算 `133.33 ms`）、4 层扩散头单次前向耗 `1.8 ms`。若用 10 步 DPM-Solver 叠加 CFG（$10\times 2 = 20$ NFE），单帧扩散耗时 $20\times 1.8 = \mathbf{36.0\ \mathrm{ms}}$，叠加 `15 ms` 主干前向后单帧总计 `51.0 ms`（$\mathrm{RTF} = 51.0 / 133.33 \approx \mathbf{0.3825}$），GPU 上流畅实时；但在普通单核 CPU 上单次前向慢一个量级，多步 NFE 会立刻击穿 `133.33 ms` 实时红线。

<details data-pdf-mode="open-compact"><summary>仓库演进注记：VibeVoice 2025-09 撤回原播客仓并转向 Realtime-0.5B 与 VibeVoice-ASR</summary>

2025 年 9 月，Microsoft 因多人长播客合成模型在社区出现超出研究范围的深度伪造滥用风险，主动撤回了原长播客开源仓库与 `VibeVoice-Large` 等预训练权重；随后该系列转向两条更可控的实用分支——面向单说话人低延迟交互的轻量流式模型 **`VibeVoice-Realtime-0.5B`**（采用交错窗口与轻量扩散头，实测首包音频延迟约 `300 ms`），以及面向小时级长音频多说话人转写与分离的 **`VibeVoice-ASR`**（`arXiv:2601.18184`，沿用 `7.5 Hz` 连续潜表征）。架构设计上，原始技术报告（`arXiv:2508.19205`）确立的 $\sigma$-VAE 稳态设计与 `7.5 Hz` 双路范式仍是连续音频 LM 的核心教科书样本。

</details>

> **失效边界**：原始 VibeVoice 多人播客权重已于 2025-09 下线不可直接作为商用底座；实时交互应评估 `VibeVoice-Realtime-0.5B` 或下文 1 步蒸馏路线，且高帧率场景下多步 NTD 头在纯 CPU 上难以维持 $\mathrm{RTF} < 1$。

<a name="sec-17-2-3"></a>

### 17.2.3 Kyutai CALM / Pocket-TTS、AudioCALM 与 MingTok-Audio（`2509.06926`、`2505.18825`、`2511.05516`）

> **零基础直觉：盘山公路开车——1 步切线冲悬崖 vs. 16 步绕弯 vs. LSD 穿山直达隧道**
>
> 把从纯噪声去噪到干净声学潜帧想象成沿着盘山公路下山：标准流匹配把路线切成 16 段小步绕弯（16 步 ODE），稳当却在普通 CPU 上耗时太久；如果硬把步数压成 1 步欧拉法，就等于只看山顶出发点的切线方向猛踩油门，瞬间冲出弯道掉下悬崖；而 **LSD（拉格朗日自蒸馏）** 不再顺着山路一步步贴着弯道开，而是直接修出一条连接起点与终点的**穿山直达隧道**，1 步直落终点。

每帧跑 10～20 步 ODE 在 GPU 上游刃有余，却在笔记本 CPU 上受限于 NFE 墙。Kyutai 提出的 **CALM（Continuous Audio Language Models，`arXiv:2509.06926`）**与 100M 端侧模型 **Pocket-TTS** 去掉第 3 章 Mimi 的 Split-RVQ，改为连续 Mimi-VAE（语音 `24 kHz → 12.5 Hz`、$32$ 维；音乐 `25 Hz`、$128$ 维），并借助随机插值流映射理论（`2406.07507`）与 **拉格朗日自蒸馏（LSD，`arXiv:2505.18825`）**把多步弯曲 ODE 压进一台 **1 步 MLP 流映射头**。

> **同名消歧：音频 CALM / AudioCALM vs. 文本语言模型 CALM**
>
> 文献中至少存在三类共享缩略词 `CALM` 的不同路线，阅读与选型时须区分边界：
>
> - **Kyutai CALM（`arXiv:2509.06926`）**：本节主角，面向语音与音乐的连续 Mimi-VAE + LSD 单步流映射音频 LM，衍生端侧 `Pocket-TTS`（门控 CC-BY-4.0 权重）。
> - **AudioCALM（`arXiv:2606.23080`，2026）**：面向**通用音频生成**（统一语音、环境音效与音乐）的连续自回归框架，采用块因果注意力主干（AR-Flow）与非对称模态混合专家叠加轻量流匹配头，端到端预测连续音频潜表示。
> - **文本语言模型 CALM**：指纯文本领域的连续自回归块预测（Continuous Autoregressive Language Models，预测连续向量块以减少解码步数）以及更早期的置信自适应早退推理（Confident Adaptive Language Modeling），与音频潜编解码路线分属不同问题域。

先用一条二维螺线流直观展示弯道跑偏问题（`E17-05`）：

$$\mathbf{x}(\tau) = \mathbf{z}_t + (1 - \tau)\,\mathbf{R}(\omega\tau)\,(\mathbf{x}_0 - \mathbf{z}_t), \qquad \tau \in [0, 1] \tag{17-8}$$

式中 $\mathbf{x}_0$ 为纯噪起点（$\tau=0$），$\mathbf{z}_t$ 为干净目标潜帧（$\tau=1$），$\mathbf{x}(\tau)$ 为中间时刻状态，$\omega$ 为弯道角速度（`rad`），二维旋转矩阵 $\mathbf{R}(\omega\tau)$ 显式写作：

$$\mathbf{R}(\omega\tau) = \begin{bmatrix} \cos(\omega\tau) & -\sin(\omega\tau) \\ \sin(\omega\tau) & \cos(\omega\tau) \end{bmatrix}$$

其中旋转角 $\omega\tau$ 随流时间 $\tau\in[0,1]$ 线性增长，保证向量模长不变而方向持续弯曲。在套用单步流映射头之前，CALM 先把去掉 RVQ 的连续 Mimi-VAE 用五项复合损失训稳，产出连续潜帧 $\mathbf{z}_t$：

$$\mathcal{L}_{\mathrm{VAE}} = \lambda_t \mathcal{L}_t(\mathbf{x}, \hat{\mathbf{x}}) + \lambda_f \mathcal{L}_f(\mathbf{x}, \hat{\mathbf{x}}) + \lambda_{\mathrm{adv}}\mathcal{L}_{\mathrm{adv}}(\hat{\mathbf{x}}) + \lambda_{\mathrm{feat}}\mathcal{L}_{\mathrm{feat}}(\mathbf{x}, \hat{\mathbf{x}}) + \lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}} \tag{17-9}$$

式中 $\mathbf{x}, \hat{\mathbf{x}}$ 分别为原始与重建波形，$\mathcal{L}_t, \mathcal{L}_f, \mathcal{L}_{\mathrm{adv}}, \mathcal{L}_{\mathrm{feat}}, \mathcal{L}_{\mathrm{KL}}$ 依次为时域重建、多分辨率频谱、对抗 Hinge、判别器特征匹配与轻量 KL 正则项，$\lambda_t, \lambda_f, \lambda_{\mathrm{adv}}, \lambda_{\mathrm{feat}}, \lambda_{\mathrm{KL}}$ 为对应非负平衡权重（编码器结构与对抗细节见下方折叠卡）。

<details><summary>展开查看：连续 Mimi-VAE 编解码骨架与对抗 Hinge 损失细节</summary>

去掉 Split-RVQ 后的连续 Mimi-VAE 完整保留了因果 SEANet 卷积编解码骨架与嵌入式因果 Transformer，在时域 $\mathcal{L}_t$ 与多分辨率频谱 $\mathcal{L}_f$ 保真之上，借多尺度 STFT 判别器的对抗 Hinge 损失 $\mathcal{L}_{\mathrm{adv}}$ 与中间层特征匹配损失 $\mathcal{L}_{\mathrm{feat}}$ 消除高频模糊，再配以极小权重 $\lambda_{\mathrm{KL}}$ 的轻量 KL 正则平滑潜空间分布。

</details>

衔接[第 14 章 §14.4](14_streaming-serving-edge.md#sec-14-4)，不同于依赖雅可比向量积（JVP，沿切向量做高阶微分、显存开销大）的 MeanFlow，**LSD** 直接参数化任意起止时刻 $(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}})$ 间的双时间流映射 $f_\phi$，使其同时满足两条约束：

$$\begin{aligned}
f_\phi\!\Big(f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{mid}}, \mathbf{h}_t),\; \tau_{\mathrm{mid}}, \tau_{\mathrm{dst}}, \mathbf{h}_t\Big) &= f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t), \\
\frac{\partial}{\partial \tau_{\mathrm{dst}}}\, f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t) &= \mathbf{b}_{\tau_{\mathrm{dst}}}\!\bigl(f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t),\; \mathbf{h}_t\bigr)
\end{aligned} \tag{17-10}$$

其中 $\tau_{\mathrm{src}}, \tau_{\mathrm{mid}}, \tau_{\mathrm{dst}} \in [0, 1]$ 为连续流时间节点（`0` 纯噪、`1` 干净目标），$\mathbf{b}_{\tau_{\mathrm{dst}}}$ 为条件瞬时速度场。第一行保证“中转联程等于直飞”（半群自洽律）；**为何还必须配第二行偏导方程？** 因为如果只有第一行，一个偷懒恒输出 `0` 的平凡网络也能满足“联程=直飞”，必须靠第二行把终点切线速度钉死在真实风速场 $\mathbf{b}_{\tau_{\mathrm{dst}}}$ 上；而追踪随时间移动的粒子并对终点时间求导，正是流体力学中“拉格朗日视角”的由来。自蒸馏收敛后，推理阶段只需做一次**高斯温度先验采样**，单步前向（1 NFE）直接输出连续潜帧：

$$\hat{\mathbf{z}}_t = f_\phi\bigl(\boldsymbol{\epsilon}',\; \tau_{\mathrm{src}} = 0,\; \tau_{\mathrm{dst}} = 1,\; \mathbf{h}_t\bigr), \qquad \boldsymbol{\epsilon}' \sim \mathcal{N}\!\bigl(\mathbf{0},\; T_{\mathrm{temp}}\,\mathbf{I}\bigr) \tag{17-11}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $f_\phi(\cdot, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t)$ | 网络 | 参数为 $\phi$ 的轻量 MLP 双时间流映射头 | 推理固定 $\tau_{\mathrm{src}}=0 \to \tau_{\mathrm{dst}}=1$（1 NFE） |
| $\mathbf{b}_{\tau_{\mathrm{dst}}}(\cdot, \mathbf{h}_t)$ | 状态 | 连续流匹配在终点时刻的瞬时速度场 | 边界 $\tau_{\mathrm{src}}=\tau_{\mathrm{dst}}$ 时精确还原速度场 |
| $\boldsymbol{\epsilon}',\ T_{\mathrm{temp}}$ | 调控 | 按温度缩放方差的高斯先验噪声与温度系数 | $T_{\mathrm{temp}} > 0$；取 `0.7` 时柔和收缩采样方差 |
| $\hat{\mathbf{z}}_t$ | 目标 | 单步生成的连续声学潜帧 | 语音 $\mathbb{R}^{32}$（`12.5 Hz`），音乐 $\mathbb{R}^{128}$（`25 Hz`） |

> **30 秒代入验算**：① **螺线弯道乘积求导**：在式 `(17-8)` 取目标 $[0,0]^\top$、起点 $[1,0]^\top$、角速度 $\omega=\pi/2$，轨迹化为 $\mathbf{x}(\tau)=(1-\tau)[\cos(\omega\tau),\,\sin(\omega\tau)]^\top$。按乘积法则求导得 $\mathbf{x}'(\tau) = -[\cos(\omega\tau),\,\sin(\omega\tau)]^\top + (1-\tau)\omega[-\sin(\omega\tau),\,\cos(\omega\tau)]^\top$，代入 $\tau=0$ 算出起点速度 $\mathbf{x}'(0) = [-1,\,0]^\top + [0,\,+\pi/2]^\top = [-1,\,+\pi/2]^\top$。1 步欧拉沿切线飞至 $[0, +1.57]^\top$ 跑偏整整 **`1.57`**，而 LSD 单步直落 $[0, 0]^\top$（误差 `0.0`）。
>
> ② **`12.5 Hz`（`80 ms/帧`）笔记本 CPU 延迟账本（`E17-06`，主干 `11.0 ms`、流头单次 `2.0 ms`）**：
>
> | 连续生成头方案 | 每帧 NFE | 主干 / 流头耗时 | 单帧总耗时 | RTF（80 ms 帧长） | 实时倍数 |
> |---|---:|---|---:|---:|---:|
> | 16 步 CFG 流匹配 | `32` | `11.0 / 64.0 ms` | `75.0 ms` | `0.9375` | `1.07×`（贴红线） |
> | **LSD 1 步流映射** | **`1`** | `11.0 / 2.0 ms` | **`13.0 ms`** | **`0.1625`** | **`6.154×`**（提速 `5.769×`） |
>
> 配合低温收缩 $T_{\mathrm{temp}}=0.7$ 时，先验标准差为 $\sqrt{0.7}\approx\mathbf{0.8367}$。

除 CALM 与 AudioCALM 外，蚂蚁/包容系开源的 **MingTok-Audio**（`arXiv:2511.05516`，Apache-2.0）进一步探索了 `50 Hz` 无 VQ 连续统一音频表征：在 Seed-TTS-Eval 重建中取得 EN PESQ `4.04` / ZH PESQ `4.21`、STOI `0.98`、SIM `0.96`，接入 TTS 后取得 EN WER `1.54%`（`SIM-o 0.68`）与 ZH CER `1.04%`（`SIM-o 0.75`），验证了同一连续表征同时服务理解与生成的潜力。

<details data-pdf-mode="open-compact"><summary>推导证明：四维螺线流 E17-05 精度阶梯与温度归零极限辨析</summary>

1. **四维螺线流精度对照（`E17-05`）**：在 $\omega=2.4\ \mathrm{rad}$ 弯曲流上，1 步欧拉误差高达 **`8.0829`**，4 步仍达 **`1.3596`**，16 步欧拉 `0.0408`、16 步二阶中点法 `0.0153`；LSD 半群复合误差精确为 **`0.0`**，中心差分拉格朗日 PDE 残差仅 **`1.41e-10`**，单步误差为 **`0.0`**。
2. **温度趋零极限**：在式 `(17-10)` 令 $\tau_{\mathrm{mid}}=\tau_{\mathrm{src}}$ 得恒等映射。式 `(17-11)` 中固定 $\mathbf{h}_t$ 且 $f_\phi$ 连续时，$T_{\mathrm{temp}}\to 0^+$ 使输出依概率收敛到确定点 $f_\phi(\mathbf{0}, 0, 1, \mathbf{h}_t)$，但由于非线性流映射会改变局部雅可比行列式，该确定值未必等于原条件分布的众数。

</details>

> **失效边界**：LSD 依赖教师速度场或自蒸馏稳定收敛，若训练期步长覆盖不足，单步映射在分布外强情绪或罕见音色上可能退化为轻微金属平滑感；此外，对称 `24 kHz` Mimi-VAE 仍无法直接输出 `48 kHz` 录音室全频带。

<a name="sec-17-2-4"></a>

### 17.2.4 OpenBMB VoxCPM2（`arXiv:2606.06928`）与 Seed-TTS-Eval 同口径对照

多数开源语音语料与用户麦克风仅采样于 `16 kHz`（奈奎斯特带宽 `8 kHz`），而专业有声书与发烧级助手期待 `48 kHz` 录音室全频带（带宽 `24 kHz`）。面壁智能与清华大学开源的 **VoxCPM2**（`arXiv:2606.06928`，Apache-2.0）提出**非对称 AudioVAE V2**：因果编码器以步幅链 `[2, 5, 8, 8]`（$R_{\mathrm{enc}} = 640$）将 `16 kHz` 压至 `25 Hz`、64 维连续潜帧，因果解码器以 3 倍深度步幅链 `[8, 6, 5, 2, 2, 2]`（$R_{\mathrm{dec}} = 1{,}920$）直接原生还原 `48 kHz` 波形（对应 `E17-07`）：

$$\rho_{\mathrm{asym}} = \frac{R_{\mathrm{dec}}}{R_{\mathrm{enc}}} = \frac{1{,}920}{640} = 3.0, \qquad \Delta f_{\mathrm{Nyquist}} = \frac{f_{s,\mathrm{out}} - f_{s,\mathrm{in}}}{2} = 24.0 - 8.0 = +16.0\ \mathrm{kHz} \tag{17-12}$$

其中 $\rho_{\mathrm{asym}}$ 为编解码非对称超分倍率，$\Delta f_{\mathrm{Nyquist}}$ 为单边奈奎斯特带宽净增量。读者或许会问：本节主打无 Tokenizer 连续潜空间，为何 VoxCPM2 中间又插了一层 `512×9` 半离散 FSQ？原因是纯连续向量直接交给深层语言模型容易发散跑词，VoxCPM2 先用半离散 FSQ 滤出清晰稳定的语义骨架，再交由连续 `RALM + LocDiT` 补回 `48 kHz` 音色与气声细节。

以 `4 s` 语音为例，VoxCPM2 的完整张量流拆成清晰 4 步：

1. **编码压缩**：`16 kHz` 波形 `[64000]` 经 AudioVAE V2 压成 `25 Hz` 连续潜帧 `[100, 64]`；
2. **局域打包**：`LocEnc` 每 $P=4$ 帧拼成一块，变为 `6.25 Hz` 块序列 `[25, 256]`（`1 s` 25 帧推流输出 6 块并缓存 1 帧，分段收尾补 3 帧成 7 块后按原时长裁切）；
3. **语义过滤**：`TSLM` 过 512 维 9 级半离散 FSQ，按 $\mathbf{q}=\operatorname{round}(4\tanh(\mathbf{W}_{\mathrm{fsq}}\mathbf{h}))$ 映射到 `{-4..+4}` 共 **9 个格点**，每块容量 $512\log_2 9 \approx \mathbf{1{,}623.0\ \mathrm{bits/patch}}$；
4. **声学还原与 3 倍超分**：`RALM` + `LocDiT` 恢复连续潜帧 `[100, 64]`，再由解码器原生输出 `48 kHz` 波形 `[192000]`。

| 模块阶段 | 核验结构规格 | 帧率 / 形态 | 数学职责与信息流 |
|---|---|---|---|
| **1. `LocEnc`** | 局域块大小 $P = 4$ 帧连续潜向量 | `25 Hz → 6.25 Hz`（`160 ms`/块） | 将 $4\times 64$ 连续帧打包，主干序列缩短 `4×` |
| **2. `TSLM` + 半离散 FSQ** | MiniCPM-4（28L, $d=2048$, LongRoPE 32k）+ 512 维 9 级 FSQ | `6.25 Hz` 与文本交错 | 经确定性整数格点 `{-4..+4}` 滤出纯语义骨架 |
| **3. `RALM`** | 8 层 Transformer（较 1.x 的 6 层加深） | `6.25 Hz` | 融合 FSQ 语义骨架与历史连续声学块，补齐音色韵律 |
| **4. `LocDiT`** | 12 层 DiT（$d = 1024$） | 逐块输出 $P = 4$ 帧 $\mathbb{R}^{64}$ | 对数正态时间采样 CFM（把训练集中在去噪最难中段）；推理用欧拉 + CFG（约 `2.0`） |

按全书评测八要素口径对照连续潜空间、块扩散与离散基线的已核验公开数据（完整协议见[第 15 章 §15.4](15_evaluation-benchmarks-selection.md#sec-15-4)与 [`HB-06 §2.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）。其中 `test-en` 由 `Whisper-large-v3` 评估、`test-zh/hard` 由 `Paraformer-zh` 评估，`SIM-o` 为相对原始提示的 WavLM 余弦：

| 模型（参数与范式） | `test-en` WER (%) $\downarrow$ / `SIM-o` $\uparrow$ | `test-zh` CER (%) $\downarrow$ / `SIM-o` $\uparrow$ | `test-hard` CER (%) $\downarrow$ | 一手出处 |
|---|---|---|---|---|
| **真人参考（Ground Truth）** | `2.14` / `0.734` | `1.26` / `0.755` | — | Seed-TTS-Eval 官方基线 |
| **VoxCPM2**（2.0B · 48 kHz 连续非对称 VAE + LocDiT） | `1.84` / **`0.753`** | `0.97` / **`0.795`** | `8.13` | `arXiv:2606.06928` |
| **MingTok-Audio-TTS**（50 Hz 连续统一表征） | `1.54` / `0.68` | `1.04` / `0.75` | — | `arXiv:2511.05516` 表 3 |
| **Chatterbox-Flash**（0.5B · PMI 8 步块扩散） | `1.96` / `0.704` | — | — | `arXiv:2605.30748` 表 1–2 |
| **VibeVoice-1.5B**（1.5B · 7.5 Hz $\sigma$-VAE + NTD） | `3.04` / `0.689` | `1.16` / `0.744` | — | `arXiv:2508.19205` 表 2 |
| **Qwen3-TTS-12Hz-1.7B**（1.7B · 12.5 Hz 多码本） | **`1.24`** / 见跨语表 | `0.77` / 见跨语表 | — | `arXiv:2601.15621` 表 5 |
| **CosyVoice 3-1.5B RL**（1.5B · 离散 FSQ + 流匹配 RL） | `1.45` / `0.695` | **`0.71`** / `0.775` | **`5.66`** | `arXiv:2505.17589` 表 4 |
| **F5-TTS**（0.3B · 非自回归 OT-CFM DiT） | `1.83` / `0.647` | `1.56` / `0.741` | `8.67` | `arXiv:2601.15621` 表 5 |

> **跨报告口径与失效边界**：表内客观 `WER / SIM-o` 属代理指标且各仓库 ASR 文本归一化存在细微差异，不可等同于真人盲听自然度；VoxCPM2 在中英 `SIM-o`（`0.795 / 0.753`）追平乃至超越真人参考并原生输出 `48 kHz`，但非对称 `16→48 kHz` 超分本质是生成式先验补全，对分布外高频乐器泛音或工业声学指纹无法保证物理保真还原。

---

<a name="sec-17-3"></a>

## 17.3 吸收态掩码离散扩散、块扩散与 VRPO 偏好对齐

如果说 §17.2 打破了“离散 token”前提，本节打破的是“严格从左到右自回归”前提。语音信号天然具备双向依赖——句尾升调牵动句首重音，原位换词须同时贴合左右协同发音。在深入推导之前，先牢记一条极易混淆的符号极性红线：

> **三向时间轴方向前置预警：分清本章三套时间符号的端点极性**
>
> - **§17.2.2 VibeVoice 连续 DDPM（$\tau_{\mathrm{ddpm}}$）**：$\tau_{\mathrm{ddpm}} = 0$ 为洁净潜帧，$\tau_{\mathrm{ddpm}} = 1$ 为纯噪声，**去噪推理沿 $\tau_{\mathrm{ddpm}}: 1 \to 0$ 反向推进**。
> - **第 5 章 OT-CFM 与 §17.2.3 LSD 流匹配（$\tau$）**：$\tau = 0$ 为纯噪声，$\tau = 1$ 为干净数据，**ODE 推理沿 $\tau: 0 \to 1$ 正向前进**。
> - **本节吸收态掩码离散扩散（$\tau_{\mathrm{mask}}$）**：$\tau_{\mathrm{mask}} = 0$ 为干净 token，$\tau_{\mathrm{mask}} = 1$ 为全遮挡 `[M]`，留存概率 $\bar{\alpha}_{\tau_{\mathrm{mask}}}$ 从 `1` 单调降至 `0`；**反向解蔽推理沿 $\tau_{\mathrm{mask}}: 1.0 \to 0.0$ 推进**，与[附录 A §21.4.3](21_appendix-symbols-math.md#sec-21-4-3)及[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)保持一致。

![图 17-SVG 吸收态掩码扩散“今天下雨”蒙眼填空天平与时间轴对照](../figures/svg/svg_ch17_masked_diff_balance.svg)

读 **图 17-SVG** 抓住上下两栏的核心结构：

- **上半 `(a)`（“今天下雨”4 字天平如何配平？）**：在每字裸熵 $\ln 2 \approx 0.6931\ \mathrm{nats}$ 下，左盘轻度掩码 `今天[M]雨`（$\tau_{\mathrm{mask}}=0.25$，盖 1 字）裸交叉熵仅 `0.6931 nats`，经 ELBO 权重 $1/\tau_{\mathrm{mask}} = 4.0$ 放大至 `2.7726 nats`；右盘重度掩码 `今[M][M][M]`（$\tau_{\mathrm{mask}}=0.75$，盖 3 字）裸交叉熵达 `2.0794 nats`，经权重 `1.3333` 压平后同为 `2.7726 nats`，支点以 $\tau_{\mathrm{mask}}\cdot(1/\tau_{\mathrm{mask}})\equiv 1$ 严格水平配平。
- **下半 `(b)`（双时间轴为何反向？）**：离散掩码扩散以 $\tau_{\mathrm{mask}}=0$ 为干净序列、$\tau_{\mathrm{mask}}=1$ 为全 `[M]`，推理并行解蔽沿 $\tau_{\mathrm{mask}}: 1 \to 0$ 反向推进；而连续流匹配 OT-CFM 以 $\tau=0$ 为纯高斯噪声、$\tau=1$ 为干净声学目标，ODE 推理沿 $\tau: 0 \to 1$ 前进，二者端点方向完全相反（线性与余弦调度剖面见下文 **图 73(b)**）。

<a name="sec-17-3-1"></a>

### 17.3.1 吸收态 `[MASK]` 前向加噪、蒙眼填空天平与并行置信度重掩码

自回归模型写字或发声像打字机，必须硬着头皮从第 1 格敲到第 $L$ 格；吸收态掩码离散扩散则像拼图与蒙眼填空：训练期按掩码时间 $\tau_{\mathrm{mask}}$ 随机把部分 token 涂黑为吸收态 `[M]`（一旦涂黑不再变回原词），让双向 Transformer 根据未遮挡上下文猜回原字；推理期从全 `[M]` 画布出发，每轮一次前向并行评估全句，优先锁定置信度最高（或香农熵最低）的骨干位，再借新揭开的左右邻居在下一轮补齐模糊过渡位。

#### 核心式 4：吸收态前向核与连续时间加权 ELBO 蒙眼填空天平（`E17-08`，完整证明见[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)）

设干净离散序列 $\mathbf{x}_0 = (x_{0,1}, \dots, x_{0,L}) \in \mathcal{V}^L$，扩充吸收态 $[\mathrm{M}]$ 得 $\mathcal{V}_{\mathrm{M}} = \mathcal{V}\cup\{[\mathrm{M}]\}$。独立坐标吸收态前向边缘分布为：

$$q(\mathbf{x}_{\tau_{\mathrm{mask}}} \mid \mathbf{x}_0) = \prod_{i=1}^{L} q(x_{\tau_{\mathrm{mask}},i} \mid x_{0,i}), \qquad q(x_{\tau_{\mathrm{mask}},i} \mid x_{0,i}) = \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\delta_{x_{\tau_{\mathrm{mask}},i},\, x_{0,i}} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\delta_{x_{\tau_{\mathrm{mask}},i},\, [\mathrm{M}]} \tag{17-13}$$

其中 $\bar{\alpha}_{\tau_{\mathrm{mask}}} \in [0, 1]$ 为时刻 $\tau_{\mathrm{mask}}$ 的原词留存概率（$1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}$ 为被盖成 $[\mathrm{M}]$ 的概率），$\delta_{a,b}$ 为克罗内克指示符。在条件生成任务中，将序列拆分为保持可见的固定多模态提示 $\mathbf{p}_0$ 与待生成目标响应 $\mathbf{r}_0 \in \mathcal{V}^{L'}$；由 **MDLM**（`arXiv:2406.07524`，Apache-2.0）化简的 Rao-Blackwellized 连续时间负 ELBO 目标收束为加权掩码交叉熵（开源 8B 基座 **LLaDA** `arXiv:2502.09992` 采用其线性特例）：

$$\mathcal{L}_{\mathrm{MDM}}(\theta) = -\mathbb{E}_{\tau_{\mathrm{mask}} \sim \mathcal{U}(0,1],\, (\mathbf{p}_0, \mathbf{r}_0),\, \mathbf{r}_{\tau_{\mathrm{mask}}} \sim q(\cdot \mid \mathbf{r}_0)}\!\left[\frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\sum_{i=1}^{L'} \mathbb{I}\!\bigl[r_{\tau_{\mathrm{mask}},i} = [\mathrm{M}]\bigr]\,\ln p_\theta\!\bigl(r_{0,i} \mid \mathbf{p}_0, \mathbf{r}_{\tau_{\mathrm{mask}}}\bigr)\right] \tag{17-14}$$

权重 $w(\tau_{\mathrm{mask}}) = \frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1-\bar{\alpha}_{\tau_{\mathrm{mask}}}}$ 背后有清晰的物理直觉：分子 $-\bar{\alpha}'_{\tau_{\mathrm{mask}}}$ 是当前瞬间全句揭开盲盒的速率，分母 $1-\bar{\alpha}_{\tau_{\mathrm{mask}}}$ 是尚未揭开的盲盒占比，两者相除恰好等于“单个盲盒在下一瞬间被揭开的条件失效率”。

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tau_{\mathrm{mask}},\ \bar{\alpha}_{\tau_{\mathrm{mask}}}$ | 调控 | 吸收态前向掩码时间（`0` 洁净、`1` 全黑）与原词留存概率 | $\tau_{\mathrm{mask}}\in(0,1]$；线性取 $1-\tau_{\mathrm{mask}}$，余弦取 $\cos(\frac{\pi}{2}\tau_{\mathrm{mask}})$ |
| $w(\tau_{\mathrm{mask}})$ | 调控 | 解蔽失效率权重 $-\bar{\alpha}'_{\tau_{\mathrm{mask}}}/(1-\bar{\alpha}_{\tau_{\mathrm{mask}}})$，充当天平配重 | 线性退化为 $1/\tau_{\mathrm{mask}}$；分子为揭幕速率、分母为当前掩码比例 |
| $\mathbf{p}_0,\ \mathbf{r}_0,\ \mathbf{r}_{\tau_{\mathrm{mask}}}$ | 输入/目标 | 冻结的多模态提示、干净目标序列及加噪后的含 `[M]` 序列 | 目标长 $L'$，掩码指示 $\mathbb{I}[r_{\tau_{\mathrm{mask}},i}=[\mathrm{M}]]\in\{0,1\}$ |
| $p_\theta(r_{0,i}\mid\mathbf{p}_0,\mathbf{r}_{\tau_{\mathrm{mask}}})$ | 输出 | 双向 Transformer 对第 $i$ 个遮挡位预测原词的条件概率 | 标量 $\in(0, 1]$，取负对数得单字交叉熵（单位 `nats`） |

> **30 秒代入验算**：拿 4 字短语`“今天下雨”`（$L'=4$，设每字只猜对一半概率 $p_\theta=0.5$，单字裸交叉熵 $-\ln 0.5 = 0.6931\ \mathrm{nats}$），并列出余弦调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}}=\cos(\frac{\pi}{2}\tau_{\mathrm{mask}})$ 的导数 $-\bar{\alpha}'_{\tau_{\mathrm{mask}}}=\frac{\pi}{2}\sin(\frac{\pi}{2}\tau_{\mathrm{mask}})$，横向对比线性与余弦调度（`E17-08`）：
>
> | 调度方案 | $\tau_{\mathrm{mask}}$ | 掩码率 $1-\bar{\alpha}$ | 导数 $-\bar{\alpha}'$ | 权重 $w(\tau_{\mathrm{mask}})$ | 4 字期望加权分 |
> |---|---:|---:|---:|---:|---:|
> | 线性（轻掩码） | `0.25` | `0.2500`（盖 1 字） | `1.0000` | `4.0000` | **`2.7726 nats`** |
> | 线性（重掩码） | `0.75` | `0.7500`（盖 3 字） | `1.0000` | `1.3333` | **`2.7726 nats`** |
> | 余弦（轻掩码） | `0.25` | `0.0761` | `0.6011` | **`7.8969`** | `1.6667 nats` |
> | 余弦（中掩码） | `0.50` | `0.2929` | `1.1107` | `3.7922` | `3.0796 nats` |
>
> 线性调度两端精确拉平在 $4\ln 2 \approx \mathbf{2.7726\ \mathrm{nats}}$，抵消了掩码个数变化带来的梯度倾斜；余弦调度则在 $\tau_{\mathrm{mask}}=0.25$ 处仅盖 `7.61%` 而配以高权重 `7.8969`，把更多算力留给收尾精修。

<details data-pdf-mode="open-compact"><summary>推导证明：吸收态生成元负幂等闭式指数与回链附录 C</summary>

1. **吸收态矩阵指数**：单坐标生成元 $\mathbf{Q}_{\tau_{\mathrm{mask}}} = \sigma(\tau_{\mathrm{mask}})\mathbf{Q}_{\mathrm{abs}}$，其中 $\mathbf{Q}_{\mathrm{abs}} = \mathbf{1}\mathbf{e}_{[\mathrm{M}]}^\top - \mathbf{I}$ 满足负幂等 $\mathbf{Q}_{\mathrm{abs}}^2 = -\mathbf{Q}_{\mathrm{abs}}$，故对 $k\ge 1$ 有 $\mathbf{Q}_{\mathrm{abs}}^k = (-1)^{k-1}\mathbf{Q}_{\mathrm{abs}}$。
2. **闭式转移与吸收不动点**：令累积积分 $\bar{\sigma}(\tau_{\mathrm{mask}})=\int_0^{\tau_{\mathrm{mask}}}\sigma(s)\,\mathrm{d}s$、$\bar{\alpha}_{\tau_{\mathrm{mask}}}=e^{-\bar{\sigma}(\tau_{\mathrm{mask}})}$，泰勒展开直接闭合为 $\mathbf{P}_{0\to\tau_{\mathrm{mask}}} = \bar{\alpha}_{\tau_{\mathrm{mask}}}\mathbf{I} + (1-\bar{\alpha}_{\tau_{\mathrm{mask}}})\mathbf{1}\mathbf{e}_{[\mathrm{M}]}^\top$，且 $\mathbf{e}_{[\mathrm{M}]}^\top\mathbf{P}_{0\to\tau_{\mathrm{mask}}}=\mathbf{e}_{[\mathrm{M}]}^\top$ 证实 $[\mathrm{M}]$ 为吸收不动点，推出式 `(17-13)`。
3. **连续时间似然界严格证明**：式 `(17-14)` 的连续时间测度论、奇点相消与多坐标精确紧致性证明见[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)及下文 §17.4.1。

</details>

> **失效边界**：当均匀采样 $\tau_{\mathrm{mask}}$ 逼近 `0` 时，权重 $1/\tau_{\mathrm{mask}}$ 导致单次蒙特卡洛估计量的二阶矩发散（详见 §17.3.3）；训练与偏好优化实践通常对 $\tau_{\mathrm{mask}}$ 设置下限截断（如 `0.02`）或低方差分层采样。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim14_masked_diffusion_lm.html?embed=1" data-sim-title="Sim-14 真核实验室：吸收态掩码并行解蔽、1/τ 考分拉平与 σ-VAE 双级带检核台">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-14 真核实验室——吸收态掩码并行解蔽、1/τ 考分拉平与 σ-VAE 双级带检核台
      <span class="sim-embed-sub">按需加载 · Tab 1 逐步演练吸收态掩码并行解蔽与置信度重掩码，拖动 τ_mask 验证“今天下雨”4 字 1/τ 期望考分拉平（2.7726 nats）；Tab 2 检核 σ-VAE 单路 1 kbps 严带 [0.1414, 0.172] 与双路 500 bps 残差带 [0.172, 0.393] 及 120 步展开包络</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **独立全屏版**：[微模拟器 Sim-14：吸收态掩码并行解蔽、1/τ 考分拉平与 σ-VAE 双级带检核台](../assets/readme/lab/sim14_masked_diffusion_lm.html)（零安装离线运行）。
>
> **Sim-14 四反例动手剧本（按顺序点击顶部 4 个红色按钮）**：
>
> 1. **点 `反例 A：S=1 一步硬解蔽（无邻居上下文）`（Tab 1）**：看一次揭开全部空位时缺少左右锚点导致拼缝错误，再将步数升至 $S=8$ 逐步单步执行对比；
> 2. **点 `反例 B：τ=0.10 裸交叉熵坍缩至 0.2773 nats`（Tab 1）**：观察轻掩码下裸损失严重缩水，乘上 $1/\tau_{\mathrm{mask}} = 10$ 才重新拉平至 `2.7726 nats`；
> 3. **点 `反例 C：σ=0.10 < 0.1414 暴露偏差发散`（Tab 2）**：呼应 §17.2.2 图 72，亲眼看到噪声低于李雅普诺夫下界时 120 步误差包络指数抬头；
> 4. **点 `反例 D：窄潜维 D=16 稳定走廊彻底消失`（Tab 2）**：把潜维压窄至 $D=16$，观察香农上界跌至 `0.0022`、安全走廊完全闭合无解。

**反向并行解蔽与置信度/负熵重掩码（ReMDM，`arXiv:2503.00307`）**。推理从全掩码画布 $\mathbf{x}_1$ 出发，划分 $S$ 步退火网格 $1 = \tau_{\mathrm{mask},0} > \dots > \tau_{\mathrm{mask},S} = 0$。在第 $s$ 步中，双向主干 1 次前向输出全部当前掩码位 $\mathcal{M}_s$ 的后验，按最高置信度 $c_i = p_\theta(\hat{x}_i \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{mask},s-1}})$ 或负香农熵打分排序，仅锁定得分最高的 $K_s$ 个位置，其余位置留待下轮（ReMDM 还允许对低置信已解蔽位重新掩码纠错）：

$$H_i = -\sum_{v \in \mathcal{V}} p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{mask},s-1}})\ln p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{mask},s-1}}), \qquad \mathrm{Score}_i^{\mathrm{ent}} = -H_i \tag{17-15}$$

其中 $H_i$ 为第 $i$ 掩码位（在当前轮掩码时刻 $\tau_{\mathrm{mask},s-1}$、剩余掩码集 $\mathcal{M}_s$ 中，本轮计划揭开 $K_s$ 位）预测分布的香农熵（单位 `nats`），$\mathrm{Score}_i^{\mathrm{ent}}$ 越高表示预测越笃定。以二词候选为例，笃定位 `(0.90, 0.10)` 的熵为 $-0.90\ln 0.90 - 0.10\ln 0.10 \approx \mathbf{0.3251\ \mathrm{nats}}$（得分 `-0.3251`），犹豫位 `(0.50, 0.50)` 的熵为 $\ln 2 \approx \mathbf{0.6931\ \mathrm{nats}}$（得分 `-0.6931`），前者自动优先解锁。

为什么同时揭开太多空位会产生听感上的拼缝跳帧？好比相邻两个空位 `[M][M]` 的合理答案要么是“下雨”、要么是“刮风”；如果两格各自独立盲猜，第一格选了“下”、第二格选了“风”，就会拼出不合逻辑的“下风”。在信息论里，同时解蔽子集 $\mathcal{U}$ 用条件独立边缘积近似联合分布所付出的精确 KL 失配，正好等于两空之间的捆绑紧密度——条件总相关 $\sum_{i\in\mathcal{U}}H(X_i\mid\mathbf{x}_{\bar{\mathcal{U}}}) - H(\mathbf{x}_{\mathcal{U}}\mid\mathbf{x}_{\bar{\mathcal{U}}})$；优先锁定最笃定的低熵锚点，就能把并行盲猜的拼缝误差压到最低。

![图133 吸收态离散扩散三阶演进：① DIFFA-2 全句并行解蔽（掩码时间 τ_mask: 1→0 与序列位 y_1..y_6）与 VRPO 对偶采样；② LLaDA-TTS 冻结左右语境原位填空；③ 块扩散块间因果 KV 缓存与块内双向去噪](../figures/fig133_concept_discrete_diffusion_diffa.png)

读 **图 133** 自上而下串联三条主线：① 顶层展示全句 6 位序列沿 $\tau_{\mathrm{mask}}: 1.0 \to 0.6 \to 0.2 \to 0.0$ 三轮锁定高置信锚点（首轮锁 $y_2, y_5$，次轮锁 $y_1, y_3, y_6$，末轮借左右完备语境补全最难位 $y_4$）与 VRPO 对偶采样；② 中层展示冻结左右语音上下文、仅对中段 4 个 `[M]` 原位双向填空；③ 底层展示块扩散用块间因果 KV 缓存打破流式瓶颈。

![图73 吸收掩码离散扩散步数相变与调度剖面：左图对比 1～16 步置信度、负熵与随机解蔽准确率（置信度 4 步即达 99.1%），右图对比线性与余弦留存概率及 ELBO 权重剖面](../figures/fig73_ch15_masked_diffusion_steps.png)

读 **图 73** 聚焦两个拐点：左图 `(a)`（`E17-09`，64 帧序列 12 种子均值）显示置信度解蔽在 $S = 1 \to 2 \to 4 \to 8 \to 16$ 步准确率依次为 **`47.79% → 72.40% → 99.09% → 99.61% → 100.00%`**，关键相变落在 `4` 步（四步时置信度 `99.09%`、负熵 `72.40%`、随机解蔽 `67.06%`）；同为 8 步时置信度（`99.61%`）与负熵（`85.03%`）大幅领先随机解蔽（`69.01%`）。右图 `(b)` 反向推理须**从右往左看（$\tau_{\mathrm{mask}}: 1.0 \to 0.0$）**，最左绿色阴影区（$\tau_{\mathrm{mask}}<0.25$）凸显余弦调度的细化预算优势。

> **即学即听 17-C `[真实人声母源衍生]`：2 步并行拼缝毛刺 vs. 8 步迭代精修（共享增益 `1.0752`）**
>
> | 试听音频（母源 `en_male_clean.wav`） | 关键时间戳与听觉定位 | token / 转移准确率 | 对数梅尔 RMSE | 核心物理要点 |
> |---|---|---:|---:|---|
> | [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav) | 重点听 `0.58–2.02 s` 错配帧引发的音色跳帧与相位切音 | `56.25%` / `42.86%` | $1.8078$ | $S=2$ 条件独立盲猜过多，邻帧缺乏耦合协调 |
> | [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav) | 同段 `0.58–2.02 s` 对比 17-B 的 `sigma_vae_stable` | **`100%`** / **`100%`** | **$0.0269$** | 8 步迭代无拼缝复原真值谱，RMSE 压至 `0.0269`，显著优于连续 $\sigma$-VAE 滚出残差 `0.2910` |

<a name="sec-17-3-2"></a>

### 17.3.2 块扩散流式 KV 缓存与离散扩散旗舰群（DIFFA-2、LLaDA-TTS、OmniVoice、Chatterbox-Flash、Omni-Diffusion）

标准全序列离散扩散面临两道生产障碍：全双向注意力令每步上下文改变、**KV 缓存完全失效**；必须等整句全部 $S_{\mathrm{full}}$ 步解蔽完才能出声，首包音频延迟（TTFA）等于全句时长且无法支持不定长流式输出。ICLR 2025 提出的**块扩散（Block Diffusion / BD3-LM，`arXiv:2503.09573`，Apache-2.0）**将序列切分为 $N_b$ 个定长块（每块宽 $B_{\mathrm{blk}}$），**块间严格因果并永久固化历史 KV 缓存，当前块内保持双向并行解蔽 $S_{\mathrm{blk}}$ 步**，首块定稿立即流式播放。

#### 核心式 5：全序列扩散、块扩散与纯自回归的注意力计算对数对比（`E17-11`）

下面三个式子共用一把通用钥匙——**总注意力配对数 = 解蔽步数 × 每步发问的 Query 个数 × 可见的 Key 个数**：全扩散每步全句重算，Query 与 Key 均为 $L_p+L$；块扩散锁住前 $b$ 块历史 KV，只让本块 $B_{\mathrm{blk}}$ 个 Query 去看前 $L_p+(b+1)B_{\mathrm{blk}}$ 个 Key；纯 AR 每步只有 `1` 个新 Query 去看前 $L_p+t+1$ 个 Key：

$$\begin{aligned}
\mathcal{C}_{\mathrm{full}} &= S_{\mathrm{full}}\,(L_p + L)^2, \\
\mathcal{C}_{\mathrm{block}} &= \sum_{b=0}^{N_b - 1} S_{\mathrm{blk}}\,B_{\mathrm{blk}}\,\bigl(L_p + (b + 1)B_{\mathrm{blk}}\bigr), \\
\mathcal{C}_{\mathrm{AR}} &= \sum_{t=0}^{L - 1} \bigl(L_p + t + 1\bigr)
\end{aligned} \tag{17-16}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $L_p,\ L$ | 输入 | 提示长度与目标音频总生成长度（$L = N_b B_{\mathrm{blk}}$） | 正整数（本例 $L_p=32, L=128$，约 `10.24 s`） |
| $B_{\mathrm{blk}},\ N_b$ | 调控 | 块扩散单块宽度与总块数（$b \in \{0,\dots,N_b-1\}$） | $B_{\mathrm{blk}}=1$ 退化为 AR，$B_{\mathrm{blk}}=L$ 退化为全扩散 |
| $S_{\mathrm{full}},\ S_{\mathrm{blk}}$ | 调控 | 全序列解蔽总步数与块扩散单块内部解蔽步数 | 本例 $S_{\mathrm{full}}=32,\ S_{\mathrm{blk}}=4$ |
| $\mathcal{C}_{\mathrm{full}}, \mathcal{C}_{\mathrm{block}}, \mathcal{C}_{\mathrm{AR}}$ | 目标 | 三类范式在整个生成期的总注意力计算对数 | 标量，决定总算力与首块 TTFA 缩减比 |

> **30 秒代入验算**：取 `12.5 Hz` 下 `10.24 s` 语音（$L_p=32, L=128$），按 `E17-11` 延迟口径（单步基础耗时 `4 ms` 加每对注意力 `0.0004 ms`，故全序列耗时 $32[4+0.0004(32+L)^2]\ \mathrm{ms}$）对比三种范式：
>
> | 生成范式 | 首块 / 首字注意力对数 | 全句总注意力对数 | 首包延迟 TTFA（`10.24 s`） |
> |---|---:|---:|---:|
> | 全序列扩散（$S_{\mathrm{full}}=32$） | `819,200`（须全句完） | `819,200` | `455.68 ms` |
> | **块扩散（$B_{\mathrm{blk}}=16, S_{\mathrm{blk}}=4$）** | **`3,072`**（缩减 `267×`） | **`53,248`**（省 `15.38×`） | **`17.23 ms`**（快 **`26.45×`**） |
> | 纯自回归 AR（逐帧 KV 缓存） | `33` | `12,352` | `4.01 ms` |
>
> 在 `30 s` 长句下，块扩散 TTFA 仍稳守 `17.23 ms`，相对全序列扩散提速达 **`130×`**。

![图167 自回归 AR、全序列离散扩散（DIFFA-2）与块扩散（式 17-16）的 8x8 注意力掩码、KV 缓存复用与首响延迟对比](../figures/fig167_concept_block_diffusion_kv_masks.png)

读 **图 167** 可直观对照三种 $8\times 8$ 注意力掩码几何：左栏 `(a)` 严格下三角因果掩码全量复用 KV 但逐点串行；中栏 `(b)` 全双向掩码每步重算全句键值对并拖慢首响；右栏 `(c)` 分块阶梯掩码在块间保留因果 KV 复用、在块内释放并行双向去噪。

<details data-pdf-mode="open-compact"><summary>推导证明：块扩散自回归与全序列扩散双极限严格退化检验</summary>

1. **自回归极限**：令 $B_{\mathrm{blk}}=1, S_{\mathrm{blk}}=1$，则 $N_b=L$，式 `(17-16)` 第二行化为 $\sum_{b=0}^{L-1}(L_p+b+1) \equiv \mathcal{C}_{\mathrm{AR}}$，`E17-11` 测得相对纯 AR 总延迟偏差精确为 **`0.0`**。
2. **全序列扩散极限**：令 $B_{\mathrm{blk}}=L, N_b=1, S_{\mathrm{blk}}=S_{\mathrm{full}}$ 且 $L_p=0$，第二行化为 $S_{\mathrm{full}} L^2 \equiv \mathcal{C}_{\mathrm{full}}$，`E17-11` 测得相对全序列扩散 TTFA 偏差精确为 **`0.0`**。

</details>

> **失效边界**：当单块宽度缩得过小（$B_{\mathrm{blk}} \le 2$）时，块内多步解蔽开销反超纯自回归单步前向，丧失并行吞吐红利；流式场景需按声码器缓冲窗权衡块长（如 `8～16` 帧）。

围绕上述掩码扩散与块扩散机理，2025～2026 年音频与全模态前沿快速成型五大代表分支：

- **DIFFA / DIFFA-2（`2507.18452` / `2601.23161`，音频理解）**：编码器从冻结 `Whisper-small` 升级为冻结 `Whisper-Large-V3`，配语义线性投影与声学 Q-Former 双适配器输入 `LLaDA-8B`；DIFFA-2 扩展为四阶段训练（两阶段对齐 + 式 `(17-14)` LoRA SFT + 下节 **VRPO** 偏好对齐）。
- **LLaDA-TTS（`arXiv:2603.26364`，合成与零样本词级编辑）**：由自回归 CosyVoice 3（`Qwen2-0.5B`）直接迁移为全双向注意力，工作于 `25 Hz` 单码本 FSQ（$3^8=6{,}561$ 词表），无论句长均在固定 **$S=64$** 步并行解蔽。借助承载词-声对齐的内部注意力头（`L16-H2 / L11-H5`）定位目标词跨度，向两侧各扩协同发音裕量（替换各扩 $C=5$ token，插删各扩 $\Delta L_{\mathrm{edit}}=3$ token），冻结外部上下文重绘即可完成无缝原位编辑（`E17-10` 复现 $[40, 52)$ 加 $C=5$ 共 `22` 掩码位，外部改动 `0`、准确率 `100%`）。
- **OmniVoice（`arXiv:2604.00688`，600+ 语种单阶段离散扩散 TTS）**：Next-gen Kaldi（`k2-fsa`）团队推出的超大规模多语种零样本离散扩散语音合成框架。它以预训练语言模型初始化，跳过传统两阶段“文本→语义→声学”级联，改用**全码本随机掩码策略**在单阶段离散扩散模型内直接把文本映射至多码本声学 token，在约 58.1 万小时开源多语语料上扩展至 **600+ 语种与方言**，统一支持 3–10 s 零样本克隆与自然语言音色设计，展现出低资源语种上的跨语迁移优势。
- **Chatterbox-Flash（`arXiv:2605.30748`，先验校准流式块扩散）**：承接已归档 MIT 开源项目 Chatterbox，Resemble AI 推出 0.5B 参数先验校准 8 步流式块扩散 TTS（PMI），在 Seed-TTS-Eval 取得 EN WER `1.96%` / `SIM-o 0.704`（流式 EN WER `1.73%`、UTMOS `4.09`），验证了块扩散在低步数商业流式合成中的工程实用性。
- **Omni-Diffusion（`arXiv:2603.06577`，统一图文音全模态）与扩散 ASR 探索**：Omni-Diffusion 以 `Dream-7B-Instruct` 统一接管文本 BPE、视觉 `MAGViT-v2` 与语音 `SenseVoiceSmall` / `GLM-4-Voice` 离散 token，训练期将尾部填充位掩码率乘以 $\gamma = 0.6$ 防过拟合。为什么必须压低尾部填充位的解蔽优先级？因为全序列扩散须预先铺好固定长度的画布，短语音后半段往往填满极易猜中的 `[PAD]` 填充符；如果不压低尾部得分，模型在置信度排序时会把前几步宝贵的解蔽预算全浪费在填空白 `[PAD]` 上，拖慢真正语音骨架的成型。为此教学算例对零基索引 $i \ge 100$ 施加负熵位置惩罚（`E17-10` 在 $L=140$ 中将末 40 位平均解蔽轮次由 `4.725` 推迟至 `7.900`）：

$$\mathrm{Score}_i^{\mathrm{omni}} = -H_i - \mathbb{I}\!\bigl[i \ge 100\bigr]\,\gamma_p\,\frac{i}{L}, \qquad i \in \{0, \dots, L - 1\} \tag{17-17}$$

其中 $\gamma_p = 0.5$ 为位置惩罚系数，$H_i$ 为式 `(17-15)` 香农熵，$L$ 为序列总长。代入 $L = 140$ 与同熵 $H_i = 0.50\ \mathrm{nats}$，中段位 $i = 50$（$< 100$）保持得分 $\mathbf{-0.5000}$，而尾部填充位 $i = 126$ 追加惩罚 $-0.5 \times 126/140 = -0.4500$、得分压低至 $\mathbf{-0.9500}$ 从而自动延后解蔽。语音识别侧另有 **Whisper-LLaDA**（`2509.16622`）及基于 25.2B/激活 3.8B MoE 文本扩散主干 **DiffusionGemma**（`2608.00146`，单卡 H100 约 `1,500 tok/s`）冻结适配的均匀替换扩散 ASR（`2607.13013`）。

下表收束本章归口的范式 F 核心代表系统规格总账：

| 系统名称与出处 | 采样率与帧率 | 潜空间 / token 表征 | 序列主干 | 生成 / 解码机制 |
|---|---|---|---|---|
| **MELLE**（`2407.08551`） | 16/24 kHz 梅尔 | 连续梅尔谱（无 VQ） | 因果 Transformer | 对角高斯变分头 + PostNet + 频谱通量 |
| **CALM / Pocket-TTS**（`2509.06926`） | 24 kHz → **12.5 Hz** 语音 | 连续 Mimi-VAE（$\mathbb{R}^{32}$） | 因果 LM（Pocket ~100M） | **1 步 MLP 流映射头（LSD）**，CPU 约 `6×` 实时 |
| **VibeVoice**（`2508.19205`；Realtime-0.5B） | 24 kHz → **7.5 Hz**（`3,200×`） | 双路连续 **$\sigma$-VAE** + 语义（$\mathbb{R}^{64}$） | Qwen2.5（1.5B/7B；0.5B 流式） | 4 层 **NTD** 扩散头（123M / 40M）+ DPM-Solver |
| **VoxCPM2**（`2606.06928`） | **16 kHz 入 / 48 kHz 出**；6.25 Hz 块 | **非对称 AudioVAE V2** + 512×9 FSQ | LocEnc → TSLM(28L) → RALM(8L) | 12L **LocDiT** 块流匹配 + CFG |
| **DIFFA-2**（`2601.23161`） | 16 kHz 输入 | Whisper-Large-V3 + 双适配器 | **LLaDA-8B** 双向主干 | 迭代解蔽输出文本 + **VRPO** 偏好对齐 |
| **LLaDA-TTS / OmniVoice / Chatterbox-Flash** | 24 kHz 语音输出 | 单码本 FSQ / 全码本随机掩码 / 块 token | 双向 / 预训练 LLM / 0.5B 块主干 | 64 步编辑 / 600+ 语种单阶段 / 8 步流式块扩散 |
| **Omni-Diffusion**（`2603.06577`） | 12.5 tok/s 语音 | SenseVoice + GLM-4-Voice + MAGViT-v2 | **Dream-7B-Instruct** 双向 | 负熵排序 + 填充位 $\gamma=0.6$ 缩放 |

<details><summary>延伸视野：通用文本与视觉离散扩散语言模型（dLLM）大坐标</summary>

音频离散扩散并非孤岛：工业界已将高吞吐离散扩散语言模型（dLLM）推进至实用文本与代码生成——包括 Inception Labs 的 **Mercury**、ByteDance 的 **Seed Diffusion** 与 Google DeepMind 的 **Gemini Diffusion**（块级并行精修将生成吞吐推升至每秒千级以上 token）；视觉多模态侧诞生了基于双向扩散指令微调的 **LLaDA-V**；另有 **D-AR**（Diffusion via Autoregressive Models）反向把扩散步骤重写为标准自回归序列。本节的 **DIFFA-2、LLaDA-TTS、OmniVoice、Chatterbox-Flash 与 Omni-Diffusion** 正是这场非自回归并行生成浪潮在语音与全模态领域的集中落地。

</details>

<a name="sec-17-3-3"></a>

### 17.3.3 VRPO：离散扩散对偶 ELBO 方差缩减偏好优化（`arXiv:2505.19223`）

> **跨章分工声明**：自回归与流匹配模型的 DPO / SimPO / GRPO / DiffRO 体系归口[第 12～13 章](12_multimodal-sft-and-preference.md#sec-12-3)；双向离散扩散缺乏闭式对数似然，由 **LLaDA 1.5**（`arXiv:2505.19223`）提出并被 **DIFFA-2** 引入音频对齐的 **VRPO** 集中在本节剖析，底层证明见[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)。

为什么离散扩散不能直接套用第 12 章的 DPO？整条因果链只有四环：① 自回归模型可按链式法则逐词连乘算出精确总概率，但双向离散扩散缺乏闭式对数似然；② 只好随机抽遮挡比例与随机掩码，用蒙特卡洛 ELBO 估算胜败优势 $\hat{\Delta}$；③ 带随机噪声的估计量一旦塞进 DPO 向上弯曲的严格凸函数碗 $f(z)=-\ln\sigma(z)$，猜偏小受到的重罚远超猜偏大换来的奖励，即便均值无偏，期望损失仍会被系统性吹胖（琴生膨胀）；④ 想消除这块虚胖偏差，唯一出路是在不增加前向次数的前提下把估计方差压到极低：

$$\mathbb{E}\!\bigl[-\ln\sigma(\beta_{\mathrm{DPO}}\,\hat{\Delta})\bigr] > -\ln\sigma\!\bigl(\beta_{\mathrm{DPO}}\,\mathbb{E}[\hat{\Delta}]\bigr) \tag{17-18}$$

其中 $\beta_{\mathrm{DPO}} > 0$ 为偏好温度，$\hat{\Delta}$ 为胜败样本对数似然优势的无偏随机估计。以真值 $\Delta=0$（$\beta_{\mathrm{DPO}}=1$）为例，真损失是 $\ln 2 \approx \mathbf{0.6931}$；如果估计量以各 `50%` 概率抖动到 $\pm 2$，期望损失为 $\frac{1}{2}[\ln(1+e^{-2})+\ln(1+e^{2})] = \frac{1}{2}(0.1269+2.1269) = \mathbf{1.1269}$（琴生膨胀高达 **`+62.6%`**），二阶泰勒展开表明该偏差上界正比于 $\frac{1}{8}\beta_{\mathrm{DPO}}^2\mathrm{Var}(\hat{\Delta})$。

本节沿用 DPO 惯例，将多模态提示简记为 $\mathbf{x}$、胜出与落败响应记为 $\mathbf{y}_w, \mathbf{y}_l$。单次预算 $N_{\mathrm{mc}}$ 下的条件 ELBO 估计为：

$$\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}) = \frac{1}{N_{\mathrm{mc}}}\sum_{k=1}^{N_{\mathrm{mc}}} w(\tau_{\mathrm{mask},k})\sum_{i=1}^{L} m_{k,i}\,\ln p_\theta\!\bigl(y_i \mid \mathbf{x}, \mathbf{y}_{\tau_{\mathrm{mask},k}}\bigr) \tag{17-19}$$

其中 $N_{\mathrm{mc}}$ 为固定前向预算，$w(\tau_{\mathrm{mask},k})=-\bar{\alpha}'_{\tau_{\mathrm{mask},k}}/(1-\bar{\alpha}_{\tau_{\mathrm{mask},k}})$ 为调度权重，$m_{k,i}=\mathbb{I}[y_{\tau_{\mathrm{mask},k},i}=[\mathrm{M}]]$ 为掩码指示。令优势差 $\hat{\Delta}_{\mathrm{ELBO}} = (\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_w)-\hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_w)) - (\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_l)-\hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_l))$，得 DPO-ELBO 损失：

$$\mathcal{L}_{\mathrm{DPO\text{-}E}}(\theta) = -\ln \sigma\!\bigl(\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}}\bigr) = \ln\!\bigl(1 + \exp(-\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}})\bigr) \tag{17-20}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{x},\ \mathbf{y}_w,\ \mathbf{y}_l$ | 输入 | 多模态提示与人工/奖励选出的胜出响应、落败响应 | 响应长 $L$，词表大小 $V$ |
| $\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}),\ N_{\mathrm{mc}}$ | 状态/调控 | 策略 $\pi_\theta$ 的蒙特卡洛 ELBO 估计与固定前向抽样预算 | $N_{\mathrm{mc}}$ 为正整数（如 `8` 次前向） |
| $m_{k,i},\ \hat{\Delta}_{\mathrm{ELBO}}$ | 状态 | 第 $k$ 次抽样第 $i$ 位的掩码指示（`0/1`）与胜败 ELBO 优势差 | 未掩码位 $m_{k,i}=0$ 不贡献梯度 |
| $\beta_{\mathrm{DPO}},\ u_{k,i,v}^{(w/l)}$ | 调控/输出 | 偏好逆温系数与策略在胜/败分支第 $k$ 抽样、第 $i$ 位、第 $v$ 词的 logits | $\beta_{\mathrm{DPO}}>0$（`E17-12` 取 `0.15`） |

对式 `(17-20)` 关于策略 logits $u_{k,i,v}^{(w)}, u_{k,i,v}^{(l)}$ 求偏导，按三行零跳步链式法则逐层拆开（以胜出支为例，落败支仅在第二步反号）：

$$\begin{aligned}
\frac{\partial \mathcal{L}_{\mathrm{DPO\text{-}E}}}{\partial \hat{\Delta}_{\mathrm{ELBO}}} &= -\beta_{\mathrm{DPO}}\,\bigl(1 - \sigma(\beta_{\mathrm{DPO}}\hat{\Delta}_{\mathrm{ELBO}})\bigr), \\
\frac{\partial \hat{\Delta}_{\mathrm{ELBO}}}{\partial \ln p_\theta(y_{w,i}\mid \mathbf{x},\mathbf{y}_{w,\tau_{\mathrm{mask},k}})} &= +\frac{1}{N_{\mathrm{mc}}}\,w(\tau_{\mathrm{mask},k})\,m_{k,i}^{(w)}, \\
\frac{\partial \ln p_\theta(y_{w,i}\mid \mathbf{x},\mathbf{y}_{w,\tau_{\mathrm{mask},k}})}{\partial u_{k,i,v}^{(w)}} &= \mathbb{I}[v = y_{w,i}] - p_\theta(v \mid \mathbf{x}, \mathbf{y}_{w,\tau_{\mathrm{mask},k}})
\end{aligned}$$

三行相乘便得到式 `(17-21)` 解析梯度（其中 $u_{k,i,v}^{(w)}, u_{k,i,v}^{(l)}$ 为策略在胜/败分支的词表 logits，$m_{k,i}^{(w/l)}$ 为对应掩码指示）：

$$\begin{aligned}
\frac{\partial \mathcal{L}_{\mathrm{DPO\text{-}E}}}{\partial u_{k,i,v}^{(w)}} &= -\frac{\beta_{\mathrm{DPO}}\,\bigl(1 - \sigma(\beta_{\mathrm{DPO}}\hat{\Delta}_{\mathrm{ELBO}})\bigr)}{N_{\mathrm{mc}}}\,w(\tau_{\mathrm{mask},k})\,m_{k,i}^{(w)}\,\Bigl(\mathbb{I}[v = y_{w,i}] - p_\theta(v \mid \mathbf{x}, \mathbf{y}_{w,\tau_{\mathrm{mask},k}})\Bigr), \\
\frac{\partial \mathcal{L}_{\mathrm{DPO\text{-}E}}}{\partial u_{k,i,v}^{(l)}} &= +\frac{\beta_{\mathrm{DPO}}\,\bigl(1 - \sigma(\beta_{\mathrm{DPO}}\hat{\Delta}_{\mathrm{ELBO}})\bigr)}{N_{\mathrm{mc}}}\,w(\tau_{\mathrm{mask},k})\,m_{k,i}^{(l)}\,\Bigl(\mathbb{I}[v = y_{l,i}] - p_\theta(v \mid \mathbf{x}, \mathbf{y}_{l,\tau_{\mathrm{mask},k}})\Bigr)
\end{aligned} \tag{17-21}$$

这组公式拆成三块人话积木就清晰可读：① **全局拉扯力度** $\frac{\beta_{\mathrm{DPO}}(1-\sigma(\beta_{\mathrm{DPO}}\hat{\Delta}_{\mathrm{ELBO}}))}{N_{\mathrm{mc}}}$，胜败拉得越开，更新力度自动变小；② **局部掩码开关与天平权重** $w(\tau_{\mathrm{mask},k})m_{k,i}$，未遮挡位（$m_{k,i}=0$）梯度恒为零；③ **Softmax 推拉项** $\mathbb{I}[v=y_i]-p_\theta(v\mid\dots)$，胜出支前带负号推高好答案概率、落败支前带正号压低差答案概率（`E17-12` 有限差分最大误差仅 **`8.79e-11`**）。

在固定总预算 $N_{\mathrm{mc}} = n_{\tau_{\mathrm{mask}}}\,n_{\mathrm{mask}}$ 下（截断采样区间 $[\epsilon_{\tau_{\mathrm{mask}}}, 1]$ 保有限二阶矩，如 `E17-13` 取 `[0.02, 1]`），**VRPO** 靠两根零额外算力支柱斩断方差。记 $Z$ 为单次前向随机抽样得到的条件 ELBO 值，$\bar{Z}_{n_{\tau_{\mathrm{mask}}}, n_{\mathrm{mask}}}$ 为抽 $n_{\tau_{\mathrm{mask}}}$ 个时间步、每步抽 $n_{\mathrm{mask}}$ 份掩码求出的样本均值。全方差分解给出第一根支柱：

$$\mathrm{Var}\!\bigl(\bar{Z}_{n_{\tau_{\mathrm{mask}}}, n_{\mathrm{mask}}}\bigr) = \frac{\mathrm{Var}_{\tau_{\mathrm{mask}}}\bigl(\mu(\tau_{\mathrm{mask}})\bigr)}{n_{\tau_{\mathrm{mask}}}} + \frac{\mathbb{E}_{\tau_{\mathrm{mask}}}\bigl[v(\tau_{\mathrm{mask}})\bigr]}{n_{\tau_{\mathrm{mask}}}\, n_{\mathrm{mask}}} = \frac{\mathrm{Var}_{\tau_{\mathrm{mask}}}\bigl(\mu(\tau_{\mathrm{mask}})\bigr)}{n_{\tau_{\mathrm{mask}}}} + \frac{\mathbb{E}_{\tau_{\mathrm{mask}}}\bigl[v(\tau_{\mathrm{mask}})\bigr]}{N_{\mathrm{mc}}} \tag{17-22}$$

其中 $\mu(\tau_{\mathrm{mask}})=\mathbb{E}[Z\mid\tau_{\mathrm{mask}}]$ 与 $v(\tau_{\mathrm{mask}})=\mathrm{Var}(Z\mid\tau_{\mathrm{mask}})$ 为给定掩码时间的条件均值与方差。打个“全校量身高”的比方：若只有 8 次测量预算，把 8 次全花在同 1 个年级里（$1\times 8$），只压低了年级内波动，抽中矮年级还是高年级的跨年级误差丝毫未降；改去 8 个不同年级各量 1 人（$8\times 1$），才能最大化削减外层波动。式 `(17-22)` 第二项在固定 $N_{\mathrm{mc}}$ 下恒定，因此唯有把时间步数拉满（$n_{\mathrm{mask}}=1, n_{\tau_{\mathrm{mask}}}=N_{\mathrm{mc}}$）才能最小化总方差。

第二根支柱是“跷跷板式”对偶配对：把偶数预算两两配对，构造互补时间 $\tau'_{\mathrm{mask},k} = 1 + \epsilon_{\tau_{\mathrm{mask}}} - \tau_{\mathrm{mask},k}$ 与互补均匀随机数 $\mathbf{u}'_k = \mathbf{1} - \mathbf{u}_k$（同构于[附录 C 式 `(23-22)`](23_appendix-advanced-math.md#sec-23-2-2)）。这里写成 $1+\epsilon_{\tau_{\mathrm{mask}}}-\tau_{\mathrm{mask},k}$ 而非 $1-\tau_{\mathrm{mask},k}$，是为了在截断区间 $[\epsilon_{\tau_{\mathrm{mask}}}, 1]$ 上把左端点 $\epsilon$ 精确镜像到右端点 `1`。

同时，第 $i$ 位在 $u_{k,i} < 1-\bar{\alpha}_{\tau_{\mathrm{mask},k}}$ 时会被盖成 `[M]`，改用 $\mathbf{1}-\mathbf{u}_k$ 可让上次没盖的词下次优先被盖，形成一轻一重的互补覆盖。对任意同方差成对变量，有 $\mathrm{Var}\!\bigl(\frac{A+B}{2}\bigr)=\frac{1}{4}\bigl(\mathrm{Var}(A)+\mathrm{Var}(B)+2\,\mathrm{Cov}(A,B)\bigr)=\frac{1+\rho}{2}\mathrm{Var}(A)$，将 $N_{\mathrm{mc}}/2$ 个独立对偶组求平均就得到：

$$\begin{aligned}
\tilde{\mathcal{B}}_{\pi_\theta}(\mathbf{y}) &= \frac{1}{N_{\mathrm{mc}}}\sum_{k=1}^{N_{\mathrm{mc}}/2}\Bigl[\hat{\mathcal{B}}_1(\mathbf{y};\, \tau_{\mathrm{mask},k}, \mathbf{u}_k) + \hat{\mathcal{B}}_1(\mathbf{y};\, \tau'_{\mathrm{mask},k}, \mathbf{1}-\mathbf{u}_k)\Bigr], \\
\mathrm{Var}\!\bigl(\tilde{\mathcal{B}}\bigr) &= \frac{1 + \rho}{N_{\mathrm{mc}}}\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_1\bigr) = (1 + \rho)\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_{N_{\mathrm{mc}}}^{\mathrm{iid}}\bigr)
\end{aligned} \tag{17-23}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $n_{\tau_{\mathrm{mask}}},\ n_{\mathrm{mask}}$ | 调控 | 采样的扩散时间步数与每个时间步下的掩码实现数 | 满足 $n_{\tau_{\mathrm{mask}}}\,n_{\mathrm{mask}}=N_{\mathrm{mc}}$，最优取 $n_{\mathrm{mask}}=1$ |
| $\hat{\mathcal{B}}_1(\mathbf{y};\tau_{\mathrm{mask}},\mathbf{u})$ | 状态 | 单次前向由时间 $\tau_{\mathrm{mask}}$ 与均匀随机数 $\mathbf{u}$ 生成的 ELBO 估计 | 与参考模型共享同一对 $(\tau_{\mathrm{mask}}, \mathbf{u})$ |
| $\tau'_{\mathrm{mask},k},\ \mathbf{1}-\mathbf{u}_k$ | 调控 | 互补对偶时间与互补掩码随机数（一轻一重互补覆盖） | 仅当成对相关 $\rho < 0$ 时获得净降噪收益 |
| $\rho,\ \mathrm{Var}(\tilde{\mathcal{B}})$ | 目标 | 对偶搭档相关系数与配对后的总方差（缩小为独立采样 $(1+\rho)$ 倍） | `E17-13` 实测 $\rho = -0.4769$ |

> **30 秒代入验算**：先看理想线性跷跷板 $X(\tau_{\mathrm{mask}})=1-\tau_{\mathrm{mask}}$：均匀分布 $\mathcal{U}[0,1]$ 单次方差为 `1/12`，两次独立抽样求平均的方差减半为 `1/24 ≈ 0.0417`，而对偶配对 $\frac{1}{2}[(1-\tau_{\mathrm{mask}})+\tau_{\mathrm{mask}}]\equiv 0.5$ 直接把方差压成 `0`。下表汇总 `E17-13` 在固定 `8` 次前向预算下三种策略的实测方差与琴生偏差：
>
> | 采样策略（固定 $N_{\mathrm{mc}}=8$） | 前向分配 | 成对相关 $\rho$ | ELBO 估计方差 | 降噪倍率 | DPO 琴生偏差 |
> |---|---|---:|---:|---:|---:|
> | 朴素分配 | `1 × 8` | `0`（独立） | `3.4186` | `1.00×` | `0.02284` |
> | VRPO 最优分配 | `8 × 1` | `0`（独立） | `0.9498` | **`3.60×`** | `0.00820` |
> | **VRPO 对偶配对** | **4 对（8 次）** | **`-0.4769`** | **`0.5753`** | **`5.94×`** | **`0.00356`**（降 `6.4×`） |

![图 17-SVG-2 VRPO 琴生凸碗膨胀与互补对偶降方差示意](../figures/svg/svg_ch17_vrpo_jensen_antithetic.svg)

**两问读懂图 17-SVG-2**：

- **① 左栏凸碗图如何直观说明“均值无偏，损失却被吹胖 `+62.6%`”？** 严格凸曲线 $f(z)=-\ln\sigma(z)$ 像一只向上弯的碗：在真值 $0$ 处碗底高度为 `0.6931`，若估计量各以 `50%` 抖动到 `-2` 与 `+2`，连接两点弦的中点落在碗内上方 `1.1269` 处——只要把弦的两个端点收窄（压低方差），中点就会紧贴碗底消除虚胖。
- **② 右栏 8 次前向预算对比如何拆解两根降噪支柱？** 从 `1×8` 切到 `8×1` 先用全方差分解砍掉跨时间波动（方差降 `3.60×`），再把 8 次改成 4 对互补跷跷板（一轻掩码配一重掩码，$\rho=-0.4769$），不增 1 次前向便把累计降噪推至 `5.94×`。

![图74 离散扩散 VRPO 对偶采样降噪与块扩散流式 TTFA 压缩：左图对比固定 8 次预算下朴素分配、VRPO 最优分配与 VRPO 对偶配对的方差和琴生偏差，右图展示块扩散在 10.24 s 快 26.4×、30 s 快 130× 且恒定破 200 ms 实时线](../figures/fig74_ch15_vrpo_block_diffusion.png)

读 **图 74** 联动训练与推理两根杠杆：左图 `(a)` 蓝绿实柱读左轴方差、红斜线柱读右轴琴生偏差（$\times 10^{-3}$），清晰展示同为 8 次前向下的 `5.94×` 降噪与 `6.4×` 消偏；右图 `(b)` 中全序列扩散按 $32[4+0.0004(32+L)^2]\ \mathrm{ms}$ 二次攀升（`3.44 s` 即触 `200 ms` 红线，`4 s` 达 `214.07 ms`），而绿色水平线块扩散恒稳 `17.2 ms`，在 `10.24 s` 时快 `26.4×`（精确 `26.45×`）、`30 s` 时快 `130×`，逼近纯因果 AR 基线 `4.0 ms`。

<details data-pdf-mode="open-compact"><summary>推导证明：线性调度零附近二阶矩发散反例与对偶采样失效情形</summary>

1. **零附近截断必要性**：若单 token 掩码预测对数概率恒为 $-\ln 2$，线性调度下条件二阶矩为 $(\ln 2)^2/\tau_{\mathrm{mask}}$，在 $(0,1]$ 上积分 $\int_0^1 \mathrm{d}\tau_{\mathrm{mask}}/\tau_{\mathrm{mask}}$ 发散，故所有方差比较须在截断区间 $[\epsilon_{\tau_{\mathrm{mask}}}, 1]$（如 `[0.02, 1]`）上进行。
2. **对偶采样的非单调反例**：对偶配对仅在 $\rho < 0$ 时省方差；若目标函数关于 $0.5$ 偶对称，如 $X(\tau_{\mathrm{mask}})=(\tau_{\mathrm{mask}}-0.5)^2$，互补点函数值完全相同（$\rho=+1$），配对方差反而加倍。

</details>

> **失效边界**：全序列扩散仍需预估目标总长 $L$，步数过少（$S\le 2$）会引发拼缝跳变；VRPO 对偶降噪仅在单调依赖掩码时间的 ELBO 估计上呈现强负相关，非单调奖励函数须实测 $\rho < 0$ 方可启用。

<a name="sec-17-3-4"></a>

### 17.3.4 跨路线应用汇总：语音编辑与声音转换分工（衔接第 5 章 §5.4.2）

局部语音编辑与零样本声音转换（VC）同时受益于连续流匹配的音色保真与双向离散扩散的原位填空（衔接[第 5 章 §5.4.2](05_tts-speech-generation.md#sec-5-4-2)与[第 8 章 §8.4](08_music-sfx-av-generation.md#sec-8-4)）。下表汇总八大代表系统（许可细目见 [`HB-06 §3.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：

| 系统与出处 | 开源与许可提示 | 核心架构与编辑/转换机制 | 典型工程定位 |
|---|---|---|---|
| **kNN-VC**（`2305.18975`） | `bshall/knn-vc`（**MIT**） | 免训练多对多 VC：目标 WavLM 第 6 层 $k$-近邻帧替换 + HiFi-GAN | 宽松许可零训练基线 |
| **FluentEditor / 2**（`2309.11725` / `2410.03719`） | `Ai-S2-Lab/FluentEditor` | 文本引导编辑，显式约束跨编辑边界多尺度声学与韵律平滑 | 缓解局域补全接缝基频跳变 |
| **Audiobox**（`2312.15821`） | Meta（主权重闭源；美学打分器 CC-BY-4.0） | 统一流匹配框架：支持自然语言与音频联合提示的语音/音效填空 | 通用声音流匹配编辑先驱 |
| **Seed-VC**（`2411.09943`） | `Plachtaa/seed-vc`（**`GPL-3.0` 强传染 `L23`**） | Whisper 内容 + 说话人嵌入 + DiT 条件流匹配 | 低延迟语音与歌声零样本 VC |
| **Vevo**（`2502.07243`） | Amphion 代码 **MIT**；公开权重继承 Emilia `CC-BY-NC-4.0`（`L05`） | 自监督信息瓶颈解耦内容与风格 + 级联流匹配 | 统一零样本 VC、口音与风格迁移 |
| **Step-Audio-EditX**（`2511.03601`） | **Apache-2.0** 代码与权重 | 3B 音频 LLM + 大间隔合成 RL 后训练，免风格嵌入多轮编辑 | 多轮情绪、副语言与语速精修 |
| **Audio-Omni**（`2604.10708`） | arXiv 预印本 | Qwen2.5-Omni 理解 + DiT 扩散生成统一 `AudioEdit` | 理解推理驱动通用音频编辑 |
| **FlowEdit**（`2606.20518`） | arXiv 预印本 | 现代 Hopfield 联想记忆外挂冻结流匹配 TTS 主干 | 免重训终身专有名词发音修订 |

选型脉络：开箱宽松许可 VC 选 **kNN-VC（MIT）**；多轮情感副语言编辑选 **Step-Audio-EditX（Apache-2.0）**；原位无缝换词选 **LLaDA-TTS** 或 **FluentEditor2**；商用采用 **Vevo** 须用合规语料重训以避开 `L05`，采用 **Seed-VC** 须守 `GPL-3.0`（`L23`）边界。

---

<a name="sec-17-4"></a>

## 17.4 [★★ 进阶选读] 连续时间吸收态 ELBO 零间隙与 $\sigma$-VAE 稳定走廊界

<a name="sec-17-4-1"></a>

### 17.4.1 连续时间吸收态 ELBO 精确紧致性与调度不变性（→ [附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)）

在 $N$ 步离散吸收态马尔可夫链（步长 $\Delta\tau_{\mathrm{mask}}=1/N$）上，令模型采用 **SUBS 参数化**（两条硬规则：绝不把任何概率分给吸收态 `[M]`，且所有未遮挡位原样输出已知词、概率恒为 `1`）以精确匹配停留概率 $1 - p_{\mathrm{unmask}}$，代入二元 KL 散度后停留项恒等抵消，令 $N\to\infty$ 得到连续时间负 ELBO 积分（完整一般 $L$ 维生成元证明见[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)）：

$$\mathcal{L}_{\mathrm{ELBO}}^{\infty}(\theta) = \int_{0}^{1} \frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}} \mid \mathbf{x}_0)}\!\left[\sum_{i=1}^{L} \mathbb{I}\!\bigl[x_{\tau_{\mathrm{mask}},i} = [\mathrm{M}]\bigr]\,\bigl(-\ln p_\theta(x_{0,i} \mid \mathbf{x}_{\tau_{\mathrm{mask}}})\bigr)\right]\mathrm{d}\tau_{\mathrm{mask}} \tag{17-24}$$

其中 $p_\theta(x_{0,i}\mid\mathbf{x}_{\tau_{\mathrm{mask}}})$ 为参数化去噪器对掩码位原词的预测概率。对任意严格单调调度（$\bar{\alpha}_0=1,\ \bar{\alpha}_1=0$）与耦合双 token 联合分布 $p(x_1, x_2)$，先把贝叶斯最优去噪器 $p^*$ 的 4 类掩码事件逐行摊开（简记 $\bar{\alpha}=\bar{\alpha}_{\tau_{\mathrm{mask}}}$）：

| 双 token 掩码事件 | 出现概率 | 贝叶斯最优损失 | 单步期望贡献 |
|---|---|---|---|
| 两词均可见（`x_1, x_2`） | $\bar{\alpha}^2$ | `0` | `0` |
| 仅盖 $X_1$（`[M], x_2`） | $(1-\bar{\alpha})\bar{\alpha}$ | $H(X_1\mid X_2)$ | $(1-\bar{\alpha})\bar{\alpha}\,H(X_1\mid X_2)$ |
| 仅盖 $X_2$（`x_1, [M]`） | $\bar{\alpha}(1-\bar{\alpha})$ | $H(X_2\mid X_1)$ | $(1-\bar{\alpha})\bar{\alpha}\,H(X_2\mid X_1)$ |
| 两词全盖（`[M], [M]`） | $(1-\bar{\alpha})^2$ | $H(X_1)+H(X_2)$ | $(1-\bar{\alpha})^2\bigl(H(X_1)+H(X_2)\bigr)$ |

将后三行相加，恰好都能提取出公因子 $(1-\bar{\alpha})$，与式 `(17-24)` 权重里的分母 $(1-\bar{\alpha}_{\tau_{\mathrm{mask}}})$ 精确约分消去；再做变量代换 $u = \bar{\alpha}_{\tau_{\mathrm{mask}}}$，调度函数完全消失，负 ELBO 零间隙还原真实联合熵：

$$\begin{aligned}
&\mathcal{L}_{\mathrm{ELBO}}^{\infty}(p^*) \\
&\quad = \int_{0}^{1} (-\bar{\alpha}'_{\tau_{\mathrm{mask}}})\Bigl[\bar{\alpha}_{\tau_{\mathrm{mask}}}\bigl(H(X_1 \mid X_2) + H(X_2 \mid X_1)\bigr) \\
&\qquad\qquad\qquad + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\bigl(H(X_1) + H(X_2)\bigr)\Bigr]\mathrm{d}\tau_{\mathrm{mask}} \\
&\quad = \int_{0}^{1} \Bigl[u\bigl(H(X_1 \mid X_2) + H(X_2 \mid X_1)\bigr) \\
&\qquad\qquad + (1 - u)\bigl(H(X_1) + H(X_2)\bigr)\Bigr]\mathrm{d}u \\
&\quad = \frac{1}{2}\bigl(H(X_1 \mid X_2) + H(X_2 \mid X_1)\bigr) + \frac{1}{2}\bigl(H(X_1) + H(X_2)\bigr) \\
&\quad = \frac{1}{2}\bigl(H(X_1) + H(X_2 \mid X_1)\bigr) + \frac{1}{2}\bigl(H(X_2) + H(X_1 \mid X_2)\bigr) \\
&\quad = H(X_1, X_2)
\end{aligned} \tag{17-25}$$

其中 $H(X_1, X_2)$ 为精确联合熵，$H(X_1), H(X_2)$ 与 $H(X_1\mid X_2), H(X_2\mid X_1)$ 分别为边缘熵与条件熵。若模型退化为忽略双向上下文的独立分解模型，积分结果升至 $H(X_1)+H(X_2)=H(X_1,X_2)+I(X_1;X_2)$，超额损失精确等于互信息 $I(X_1;X_2)$。`E17-14` 在强相关 $4\times 4$ 分布（联合熵 `2.044659 nats`、互信息 `0.521609 nats`）上以 400 点高斯-勒让德求积验算：线性与余弦调度贝叶斯间隙分别为 **`0.0`** 与 **`8.88e-16`**，独立分解模型负 ELBO 为 **`2.566268 nats`**，超额量与互信息偏差精确为 **`0.0`**。

<details data-pdf-mode="open-compact"><summary>推导证明：离散步脱掩概率精确式与一阶近似越界警示</summary>

有限步离散网格中，已掩码位在一步内脱掩的精确概率为 $p_{\mathrm{unmask}}(\tau_{\mathrm{mask}}, \Delta\tau_{\mathrm{mask}}) = (\bar{\alpha}_{\tau_{\mathrm{mask}}-\Delta\tau_{\mathrm{mask}}} - \bar{\alpha}_{\tau_{\mathrm{mask}}})/(1-\bar{\alpha}_{\tau_{\mathrm{mask}}})$，仅在固定正时间、$\Delta\tau_{\mathrm{mask}}\to 0$ 时渐近于 $(-\bar{\alpha}'_{\tau_{\mathrm{mask}}}\Delta\tau_{\mathrm{mask}})/(1-\bar{\alpha}_{\tau_{\mathrm{mask}}})$。例如 $\tau_{\mathrm{mask}}=\Delta\tau_{\mathrm{mask}}=0.1$ 末步须解开全部剩余位，精确值必为 `1`，而余弦调度一阶导数近似给出 `1.99589` 已越出概率范围，故采样代码必须使用精确差分式。

</details>

<a name="sec-17-4-2"></a>

### 17.4.2 $\sigma$-VAE 李雅普诺夫稳定下界与双级香农容量上界

在各向同性平稳线性高斯过程 $\mathbf{z}_{t+1} = a\mathbf{z}_t + \mathbf{u}_t$（单维方差 $\sigma_z^2$）与同步岭收缩反馈 $\lambda_{\mathrm{cl}} = \gamma(a+\eta)$ 下，误差递推 $\mathbf{e}_{t+1} = \lambda_{\mathrm{cl}}\mathbf{e}_t + \boldsymbol{\xi}_t$ 长期方差有界当且仅当 $|\lambda_{\mathrm{cl}}| < 1$，反解出稳定下界：

$$\frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\mathrm{inj}}^2}(a + \eta) < 1 \iff \sigma_{\mathrm{inj}} > \sigma_{\min} \triangleq \sigma_z\sqrt{\max(a + \eta - 1,\; 0)} \tag{17-26}$$

其中 $\sigma_{\min}$ 为防止开环暴露偏差发散的最小噪声下界（本例 `0.1414`）。纯线性递推的噪声底为 $\sqrt{\sigma_\xi^2/(1-\lambda_{\mathrm{cl}}^2)} = \mathbf{0.0637}$，叠加 `0.15` 岭收缩偏置后 `E17-03` 实测末帧 RMS 为 `0.0944`。同时，要求帧率 $f_r$ 下 $D$ 维连续通道至少承载最低有效声学信息率 $R_{\min}$（单位 `bps`），由 $f_r\cdot\frac{D}{2}\log_2(1+\sigma_z^2/\sigma_{\mathrm{inj}}^2) \ge R_{\min}$ 反解出信息论上界：

$$\sigma_{\mathrm{inj}} \le \sigma_{\max} \triangleq \frac{\sigma_z}{\sqrt{2^{2 R_{\min} / (D f_r)} - 1}} \tag{17-27}$$

其中 $\sigma_{\max}$ 为防止后验坍缩的最大噪声上界。代入 $f_r = 7.5\ \mathrm{Hz},\ \sigma_z = \sqrt{0.5} \approx 0.7071$，下表对照三组潜维与信息率配置：

| 架构配置（潜维 $D$） | 目标下限 $R_{\min}$ | 指数 $2R_{\min}/(D f_r)$ | 香农上界 $\sigma_{\max}$ | 与 $\sigma_{\min}=0.1414$ 的走廊状态 |
|---|---:|---:|---:|---|
| 单路全频（$D=64$） | `1,000 bps` | `4.167` | **`0.172`** | 严带 `[0.1414, 0.172]` 存在 |
| 双路残差（$D=64$） | `500 bps` | `2.083` | **`0.393`** | 宽带 `[0.172, 0.393]` 容下 `0.35`（`562.9 bps`） |
| 窄潜维反例（$D=16$） | `1,000 bps` | `16.667` | **`0.0022`** | $\sigma_{\max}\ll\sigma_{\min}$，安全走廊闭合无解 |

---

<a name="sec-17-5"></a>

## 17.5 失效边界总表、试听音频索引与 14 道零 GPU 练习（E17-01 ～ E17-14）

<a name="sec-17-5-1"></a>

### 17.5.1 全章核心机制失效边界与范式选型总表

| 机制与代表系统 | 最佳适用场景 | 一句话可证伪失效边界 | 工程补救手段 |
|---|---|---|---|
| **变分高斯连续 AR（MELLE）** | 轻量单阶段无 VQ 短中句合成 | 纯 $L_2$ 回归引发频谱模糊与帧停滞；单峰高斯难表达复杂多峰韵律 | 加频谱通量损失 $\mathcal{L}_{\mathrm{flux}}$；长句升至 $\sigma$-VAE + 扩散头 |
| **$\sigma$-VAE + NTD / LSD（VibeVoice、CALM/Pocket-TTS）** | 长对话或端侧 CPU 高保真连续流 | 无 $\sigma$-VAE 时 $\lambda_{\mathrm{cl}}>1$ 数十秒发散；过度注入超双级上界致信息坍缩；多步头在 CPU 难破实时 | 按单路 `[0.1414, 0.172]` 或双路 `[0.172, 0.393]` 定界；端侧用 LSD 1 步头 |
| **非对称 16→48 kHz VAE + 块流匹配（VoxCPM2）** | 录音室 48 kHz 零样本高相似度合成 | 非对称超分属先验补全，对分布外乐器泛音与声学指纹无物理保真保证 | 结合 `512×9` 半离散 FSQ 稳语义；工业测声保留原始 `48 kHz` 输入 |
| **吸收态离散扩散、块扩散与 VRPO（DIFFA-2、LLaDA-TTS、OmniVoice、Chatterbox-Flash）** | 零样本词级编辑、600+ 语种合成与并行理解 | 全序列扩散无法复用 KV 且 TTFA 等同全句；$S\le 2$ 引发拼缝毛刺；朴素 DPO-ELBO 高方差带琴生偏差 | 流式改用块扩散（$B_{\mathrm{blk}}=16$）；对齐启用 VRPO（$n_{\mathrm{mask}}=1$ + 对偶配对） |

<details data-pdf-mode="open-compact"><summary>音频索引：6 段确定性 16 kHz / 2.56 s 零 GPU 试听音频总表（共享导出增益 1.0752）</summary>

全部 6 段音频由 [`generate_ch16_audio.py`](../codes/chapters/ch16/examples/generate_ch16_audio.py) 基于同一真实英文男声母源（`en_male_clean.wav`）确定性加工导出（完整元数据见 [`MANIFEST.json`](../codes/chapters/ch16/audio/MANIFEST.json)，禁止逐文件峰值归一化，试听前请调低音量）：

| 音频文件与归属小节 | RMS / Peak (dBFS) | 对数梅尔 RMSE | 听觉焦点时间戳与核心诊断 |
|---|---:|---:|---|
| [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav)（§17.1.1） | $-16.621$ / $-1.754$ | $0.0000$ | `0.00–2.56 s` 干净真实英文男声参考（`en_male_clean.wav`） |
| [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav)（§17.1.1） | $-14.394$ / $-1.412$ | $4.4871$ | `12.5 Hz` 四质心粗谱塌缩（仅粗量化 `8.8679`）叠加高频金属蜂鸣 |
| [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav)（§17.2.2） | $-17.669$ / $-4.397$ | $2.5970$ | 前半 `1.1080` → `1.28–2.56 s` 后半漂移飙至 **`3.4827`** 爆发金属畸变 |
| [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav)（§17.2.2） | $-16.943$ / $-3.495$ | $0.2910$ | `1.28–2.56 s` 后半 RMSE 压至 **`0.3161`**（较无 $\sigma$-VAE 降 `11.02×`） |
| [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav)（§17.3.1） | $-18.127$ / $-3.399$ | $1.8078$ | `0.58–2.02 s` 准确率 `56.25%`（转移 `42.86%`），突兀拼缝跳帧 |
| [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav)（§17.3.1） | $-16.638$ / $-1.754$ | **$0.0269$** | 准确率升至 **`100%`**（转移 `100%`），显著优于连续 $\sigma$-VAE 残差 `0.2910` |

</details>

<a id="sec-17-5-2"></a><a id="sec-17-5-3"></a>

<a name="sec-17-5-2"></a>

### 17.5.2 14 道零 GPU 动手练习（正文 4 道核心题 + 10 道拓展题）

全部 14 道纯 NumPy 零 GPU 练习位于历史目录 `codes/chapters/ch16/`（入口 [`chapter16_experiments.py`](../codes/chapters/ch16/chapter16_experiments.py)，核心 [`discrete_diffusion_toy.py`](../codes/chapters/ch16/core/discrete_diffusion_toy.py)）。日常单题精练**推荐优先使用统一入口 `omni_lab.py` 并加 `--trace` 观察逐步中间量**，也可一键全量回归：

```bash
# 推荐单题带过程追踪运行（将 E17-03 替换为 E17-01～E17-14 任意题号）
.venv/bin/python scripts/omni_lab.py run E17-03 --trace
# 全量 14 题回归（约 0.3 s）与 6 段试听音频校验
.venv/bin/python -m codes.chapters.ch16.chapter16_experiments
.venv/bin/python -m codes.chapters.ch16.examples.generate_ch16_audio --check
```

| 练习阶梯 | 推荐题号 | 核心训练目标 |
|---|---|---|
| **第一阶：入门热身** | [E17-01](#e17-01)、[E17-04](#e17-04)、[E17-07](#e17-07) | 离散 vs 连续容量账本、VibeVoice 步幅链、VoxCPM2 非对称超分 |
| **第二阶：核心验算** | [E17-02](#e17-02)、[E17-06](#e17-06)、[E17-08](#e17-08)、[E17-11](#e17-11) | MELLE 高斯 NLL 与通量、Pocket-TTS 实时率、吸收态权重拉平、块扩散加速 |
| **第三阶：零 GPU 仿真** | [E17-03](#e17-03)、[E17-05](#e17-05)、[E17-09](#e17-09)、[E17-10](#e17-10) | $\sigma$-VAE 双级走廊、LSD 曲率误差、解蔽相变与零样本词级编辑 |
| **第四阶：★ 对齐与理论** | [E17-12](#e17-12)、[E17-13](#e17-13)、[E17-14](#e17-14) | VRPO 有限差分梯度、对偶配对降噪消偏、连续时间 ELBO 零间隙定理 |

#### 正文 4 道核心必做题（`E17-03 / E17-08 / E17-11 / E17-13`）

<a id="e17-03"></a>

#### E17-03：`[实验 · 零 GPU]` 连续自回归暴露偏差漂移与 $\sigma$-VAE 李雅普诺夫稳态

**题目**：运行 `.venv/bin/python scripts/omni_lab.py run E17-03 --trace`（`120` 步、`8` 维正弦潜轨迹，40 次试验，$\sigma_z^2 \approx 0.50, a=0.96, \eta=0.08$，单步噪声 `0.035`）：（1）按式 `(17-26)`～`(17-27)` 手算临界稳定下界 $\sigma_{\min}$、$\sigma_{\mathrm{inj}}\in\{0.0, 0.35\}$ 的反馈特征值 $\lambda_{\mathrm{cl}}$，以及 $D=64, f_r=7.5\ \mathrm{Hz}$ 下单路 `1,000 bps` 上界 $\sigma_{\max}^{(1\mathrm{k})}$ 与双路 `500 bps` 上界 $\sigma_{\max}^{(500)}$；（2）核对三档 $\sigma_{\mathrm{inj}}\in\{0.0, 0.35, 2.0\}$ 的末帧 RMS 与信道容量。

> **直觉预判**：$\sigma=0$ 就像不加阻尼的复印机反复复印，误差会在 120 步里呈指数放大超过百倍；$\sigma=0.35$ 应稳稳把闭环谱半径压到 `1` 以下且留出 `500+ bps` 声学容量；而 $\sigma=2.0$ 噪声过大，虽然不发散但信息几乎被淹没。

<details><summary>参考解答</summary>

1. 纸笔核算：$\sigma_{\min} = \sqrt{0.50\times 0.04} = \mathbf{0.1414}$；$\sigma_{\mathrm{inj}}=0$ 时 $\lambda_{\mathrm{cl}}=\mathbf{1.0400}$；$\sigma_{\mathrm{inj}}=0.35$ 时 $\gamma=0.8032 \implies \lambda_{\mathrm{cl}}=\mathbf{0.8353}<1$。按式 `(17-27)`，$1{,}000\ \mathrm{bps}$ 单路严带上界为 **`0.172`**，$500\ \mathrm{bps}$ 双路残差带上界为 **`0.393`**，$\sigma=0.35$ 精确承载 **`562.9 bps`** 稳落双路残差带。
2. 零 GPU 实测：$\sigma=0.0$ 末帧 RMS 飙至 **`12.6183`**；$\sigma=0.35$ 收束于 **`0.0944`**（缩小 `133.7×`，样本潜信噪比 `5.932 dB`，略高于纯噪声底 `0.0637` 源于岭收缩偏置）；$\sigma=2.0$ 单维容量塌至 **`0.0849 bits/dim`**。注意不可把 $\sigma_z^2=0.50$ 误作 $\sigma_z=0.50$。

</details>

<a id="e17-08"></a>

#### E17-08：`[核心 · 推导与实验]` 吸收态离散扩散线性与余弦调度及经验掩码率核验

**题目**：按式 `(17-13)`～`(17-14)` 对比线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$ 与余弦调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}}=\cos(\frac{\pi}{2}\tau_{\mathrm{mask}})$：（1）手算 $\tau_{\mathrm{mask}}=0.25$ 处的线性权重 $w_{\mathrm{lin}}(0.25)$、余弦掩码率与权重 $w_{\mathrm{cos}}(0.25)$，及 $\tau_{\mathrm{mask}}=0.50$ 处余弦掩码率，并验算 4 字短语“今天下雨”在 $\tau_{\mathrm{mask}}=0.25$ 与 $0.75$ 下的线性加权损失是否严格拉平在 `2.7726 nats`；（2）运行 `.venv/bin/python scripts/omni_lab.py run E17-08 --trace` 核验 `20,000` token 抽样在线性 `0.40` 与余弦 `0.50` 处的经验掩码率。

> **直觉预判**：线性调度盖 1 字给 4 倍权重、盖 3 字给 `4/3` 倍权重，两边乘积必然严格拉平；余弦调度在 $\tau_{\mathrm{mask}}=0.25$ 处遮得更轻，所以分母更小、权重必然明显高于线性的 `4.0`。

<details><summary>参考解答</summary>

1. 解析手算：$w_{\mathrm{lin}}(0.25)=1/0.25=\mathbf{4.0}$；余弦 `0.25` 处掩码率 $1-\cos(\pi/8)=\mathbf{0.0761}$、导数 $\frac{\pi}{2}\sin(\pi/8)\approx 0.60111 \implies w_{\mathrm{cos}}(0.25)=\mathbf{7.8969}$；余弦 `0.50` 处掩码率 **`0.2929`**。4 字短语单字交叉熵 `0.6931 nats` 时，盖 1 字 `0.6931 × 4.0 = 2.7726 nats`、盖 3 字 `2.0794 × 1.3333 = 2.7726 nats`，精确拉平。
2. 抽样验算：线性 `0.40` 经验掩码率 **`0.4037`**（理论 `0.4000`，偏差 `1.07` 个标准误），余弦 `0.50` 经验掩码率 **`0.2946`**（理论 `0.2929`，偏差 `0.53` 个标准误）。注意余弦求导须乘链式因子 $\frac{\pi}{2}$。

</details>

<a id="e17-11"></a>

#### E17-11：`[核心 · 推导与实验]` 块扩散流式 KV 缓存加速与双极限退化自检

**题目**：在 $L_p=32, L=128, f_r=12.5\ \mathrm{Hz}$ 下按式 `(17-16)`：（1）手算全序列扩散（$S_{\mathrm{full}}=32$）与块扩散（$B_{\mathrm{blk}}=16, S_{\mathrm{blk}}=4$）的总注意力配对数之比；（2）运行 `.venv/bin/python scripts/omni_lab.py run E17-11 --trace` 对比三类架构的 TTFA，并检验 $L=64$ 上 $B=1, S_{\mathrm{blk}}=1$ 与 $B=L, L_p=0$ 双极限误差。

> **直觉预判**：全序列扩散要算完一整段 `128` 帧才出第一声，而块扩散算完第一块 `16` 帧就能播，TTFA 应当能压缩一个数量级以上，且两种极端块宽会精确退化回纯 AR 和全序列扩散。

<details><summary>参考解答</summary>

1. 配对数手算：$\mathcal{C}_{\mathrm{full}} = 32\times 160^2 = \mathbf{819{,}200}$；8 块等差求和 $\sum_{b=0}^{7}(48+16b)=832$，乘以 $64$ 得 $\mathcal{C}_{\mathrm{block}} = \mathbf{53{,}248}$，算力削减 **`15.38×`**。
2. 脚本实测：TTFA 从全序列 **`455.68 ms`** 压至块扩散 **`17.23 ms`**（加速 **`26.45×`**，紧追纯 AR **`4.01 ms`**）；双极限相对误差均精确为 **`0.0`**。

</details>

<a id="e17-13"></a>

#### E17-13：`[挑战 ★ · 实验]` VRPO 固定预算方差缩减与非线性琴生偏差实证

**题目**：运行 `.venv/bin/python scripts/omni_lab.py run E17-13 --trace`（种子 `1513`，240 次试验），在固定预算 $N_{\mathrm{mc}}=n_{\tau_{\mathrm{mask}}}\times n_{\mathrm{mask}}=8$ 及 $L=16, \beta_{\mathrm{DPO}}=0.25$ 下，按式 `(17-18)` 与 `(17-22)`～`(17-23)` 对比朴素分配 $1\times 8$、VRPO 最优 $8\times 1$ 与 VRPO 互补对偶配对的偏好边际方差、相关系数 $\rho$ 与琴生偏差。

> **直觉预判**：同样是 8 次前向，把算力从“1 个时间步抽 8 份掩码”分散到“8 个不同时间步各抽 1 份”就能砍掉跨时间大波动；再两两配成“轻掩码 + 重掩码”互补跷跷板（$\rho < 0$），方差与琴生偏差应会进一步腰斩。

<details><summary>参考解答</summary>

1. 预算重配（$1\times 8 \to 8\times 1$）：方差由 **`3.4186`** 降至 **`0.9498`**（缩小 `3.60×`），琴生偏差由 **`0.02284`** 降至 **`0.00820`**。
2. 对偶配对二次压降：成对相关系数 **$\rho = -0.4769$**，总方差压至 **`0.5753`**（累计降噪 **`5.94×`**），琴生偏差骤降至 **`0.00356`**（缩减 **`6.4×`**），且 4 对对偶样本总前向仍为 `8` 次、零额外算力。

</details>

<details><summary>拓展练习：容量账本、MELLE、LSD、VoxCPM2、解蔽编辑与 ELBO 零间隙（共 10 题）</summary>

> 收录题号：`E17-01`、`E17-02`、`E17-04`、`E17-05`、`E17-06`、`E17-07`、`E17-09`、`E17-10`、`E17-12`、`E17-14`。

<a id="e17-01"></a>

#### E17-01：`[热身 · 纸笔手算]` 离散多码本开销与连续高斯潜容量账本对比

**题目**：取 `10 s`、`24 kHz`、`12.5 Hz` 语音，按式 `(17-1)` 对比 8 码本离散 RVQ（$V_q=2{,}048$）与 32 维 `20 dB` 连续高斯潜流的压缩比、码率、延迟模式滞后、序列长度与容量比。

<details><summary>参考解答</summary>

离散流压缩比 **`1,920×`**（帧长 `80 ms`、`125` 帧）、码率 **`1,100.0 bps`**、延迟模式滞后 **`560.0 ms`**、展平 **`1,000`** token；32 维连续流仅 **`125`** 帧、单帧 `106.53 bits`、等效码率 **`1,331.6 bps`**，容量比达 **`1.211×`**。

</details>

<a id="e17-02"></a>

#### E17-02：`[核心 · 推导与实验]` 对角高斯 NLL 退化、KL 先验中心与 MELLE 频谱通量防停滞

**题目**：（1）手算 4 维帧 $\mathbf{z}_t=[1.2,-0.4,0.8,-0.6]^\top, \boldsymbol{\mu}_t=[1.0,-0.5,0.6,-0.3]^\top, \sigma=0.5$ 的 NLL 与退化偏差；（2）核对 MELLE 先验 $\mathcal{N}(\mathbf{y}_t^{\mathrm{gt}}, \mathbf{I})$ 在 $\boldsymbol{\mu}_t=\mathbf{y}_t^{\mathrm{gt}}$ 与 $\boldsymbol{\mu}_t=\mathbf{0}$（$\boldsymbol{\sigma}_t=\mathbf{1}$）下的 KL 值；（3）运行 `E17-02`（$24\times 16$ 演化谱，$\lambda_{\mathrm{KL}}=0.01, \lambda_{\mathrm{flux}}=0.5$）对比停滞抄写与动态跟随的通量及总损失。

<details><summary>参考解答</summary>

1. 4 维 NLL 为 **`1.2632 nats`**，与各向同性闭式解偏差精确 **`0.0`**。
2. $\boldsymbol{\mu}_t=\mathbf{y}_t^{\mathrm{gt}}, \boldsymbol{\sigma}_t=\mathbf{1}$ 时 KL 精确 **`0.0`**；$\boldsymbol{\mu}_t=\mathbf{0}, \boldsymbol{\sigma}_t=\mathbf{1}$ 时逐帧平均 KL 为 **`4.4604`**（仅目标全零时归零）。
3. 停滞抄写 $\mathcal{L}_{\mathrm{flux}}=\mathbf{0.0}$、总损失 **`8.2835`**；动态预测逐帧平均通量 **`-3.4561`**（原式量级 `-79.4897`）、总损失 **`0.6200`**。

</details>

<a id="e17-04"></a>

#### E17-04：`[热身 · 纸笔手算]` VibeVoice 精确步幅链与 64k 上下文 90 分钟续航核算

**题目**：按式 `(17-6)` 核对 `24 kHz` 步幅链 `[8, 5, 5, 4, 2, 2]` 的总压缩比、帧率、单帧时长与 90 分钟总帧数；在 `65,536` 上下文预留 `20%` 文本（剩 `52,428` 槽位）下，对比 `7.5 Hz`、`12.5 Hz` 单流与 `50 Hz` 8-RVQ 展平流的最大续航分钟数。

<details><summary>参考解答</summary>

总压缩比 **`3,200×`**、帧率 **`7.5 Hz`**、帧长 **`133.333 ms`**、90 分钟共 **`40,500`** 帧。三类方案 64k 最大续航依次为 **`116.51 min`**、**`69.90 min`** 与 **`2.18 min`**（差距逾 `53×`）。

</details>

<a id="e17-05"></a>

#### E17-05：`[实验 · 零 GPU]` CALM / LSD 单步流映射与多步 CFM 数值积分精度对比

**题目**：在式 `(17-8)` 与 `(17-10)` 的 4 维螺线流（$\omega=2.4\ \mathrm{rad}$）上运行 `E17-05`，核验 LSD 单步误差、半群自洽误差、$\tau=0.45$ 拉格朗日 PDE 残差，并与 CFM 欧拉（1/4/16 步）及中点法（4/16 步）对比。

<details><summary>参考解答</summary>

LSD 单步与半群复合误差均为 **`0.0`**，中心差分拉格朗日 PDE 残差 **`1.41e-10`**；CFM 欧拉 1/4/16 步误差依次 **`8.0829 / 1.3596 / 0.0408`**，二阶中点法 4/16 步为 **`0.2126 / 0.0153`**。

</details>

<a id="e17-06"></a>

#### E17-06：`[核心 · 推导与实验]` Pocket-TTS 高斯温度先验、潜空间 CFG 与 CPU 实时率核算

**题目**：按式 `(17-11)` 取 $T_{\mathrm{temp}}=0.7, w_{\mathrm{cfg}}=2.0$，手算先验标准差并核对 $\tau=0.25$ 处 CFG 速度范数；在 `12.5 Hz`（`80 ms`/帧，主干 `11.0 ms`、流头单次 `2.0 ms`）CPU 预算下对比 1 步 LSD 与 16 步 CFG（32 NFE）的 RTF、RTFx 与加速比。

<details><summary>参考解答</summary>

先验标准差 $\sqrt{0.7}=\mathbf{0.83666}$，CFG 速度范数 **`14.0597`**；1 步 LSD 耗时 `13.0 ms`（$\mathrm{RTF}=\mathbf{0.1625}$，**`6.154×` 实时**），16 步 CFG 耗时 `75.0 ms`（$\mathrm{RTF}=\mathbf{0.9375}$），端到端加速 **`5.769×`**。

</details>

<a id="e17-07"></a>

#### E17-07：`[热身 · 纸笔手算]` VoxCPM2 非对称 16→48 kHz AudioVAE V2 与半离散 FSQ 容量

**题目**：按式 `(17-12)` 核对输入 `16 kHz`、输出 `48 kHz`、编码 `[2, 5, 8, 8]`、解码 `[8, 6, 5, 2, 2, 2]`、$P=4$、512 维 9 级 FSQ 的各项比率、帧率、奈奎斯特增量与每块比特容量。

<details><summary>参考解答</summary>

$R_{\mathrm{enc}}=\mathbf{640}$，$R_{\mathrm{dec}}=\mathbf{1{,}920}$，$\rho_{\mathrm{asym}}=\mathbf{3.0}$，奈奎斯特带宽净增 **`+16.0 kHz`**（`8 → 24 kHz`）；潜帧率 **`25.0 Hz`**、块率 **`6.25 Hz`**；每块 FSQ 容量 $512\log_2 9=\mathbf{1{,}623.0\ \mathrm{bits/patch}}$，全部 **`9`** 格点均激活。

</details>

<a id="e17-09"></a>

#### E17-09：`[实验 · 零 GPU]` 并行迭代解蔽步数曲线与置信度、负熵及随机策略对比

**题目**：运行 `E17-09`（$L=64, V=12$，12 种子均值，余弦进度表），记录置信度策略在 $S\in\{1, 2, 4, 8, 16\}$ 的准确率曲线，并对比 $S=8$ 下置信度、式 `(17-15)` 负熵与随机解蔽三策略。

<details><summary>参考解答</summary>

置信度曲线：$S=1$ **`0.4779`**（即约 `47.8%`）、$S=2$ **`0.7240`**、$S=4$ **`0.9909`**（相变拐点）、$S=8$ **`0.9961`**、$S=16$ **`1.0000`**；8 步横向对比：置信度 **`0.9961`** $>$ 负熵 **`0.8503`** $>$ 随机 **`0.6901`**。

</details>

<a id="e17-10"></a>

#### E17-10：`[实验 · 零 GPU]` Omni-Diffusion 尾段位置惩罚与 LLaDA-TTS 零样本词级编辑

**题目**：运行 `E17-10`：（1）$L=140$ 线性 10 步负熵解蔽，比较式 `(17-17)` 无惩罚与 $\gamma_p=0.5$ 时末 40 位平均解蔽轮次；（2）$L=100$ 替换跨度 $[40, 52)$ 加左右裕量 $C=5$，手算掩码总数并核对外部改动数与编辑区准确率。

<details><summary>参考解答</summary>

（1）尾 40 位平均解蔽轮次由 **`4.725`** 延后至 **`7.900`**；（2）掩码扩展为 $[35, 57)$ 共 **`22`** 个 token，8 步重绘后外部改动 **`0`**、编辑区准确率 **`1.0`（100%）**。

</details>

<a id="e17-12"></a>

#### E17-12：`[挑战 ★ · 实验]` VRPO 离散扩散 DPO-ELBO 损失与解析梯度有限差分检验

**题目**：运行 `E17-12`（$N_{\mathrm{mc}}=4, L=6, V=5, \beta_{\mathrm{DPO}}=0.15$，种子 `1512`），按式 `(17-19)`～`(17-21)` 核对偏好优势边际 $\hat{\Delta}_{\mathrm{ELBO}}$、DPO-ELBO 损失及步长 $10^{-6}$ 中心有限差分的最大梯度误差。

<details><summary>参考解答</summary>

$\hat{\Delta}_{\mathrm{ELBO}}=\mathbf{-1.105607}$，手算 $\ln(1+e^{0.165841})=\mathbf{0.779502}$；胜出 3 坐标与落败 2 坐标解析梯度相对中心有限差分最大绝对误差 **`8.79e-11`**。

</details>

<a id="e17-14"></a>

#### E17-14：`[挑战 ★ · 推导与实验]` 连续时间吸收态 ELBO 双 token 精确零间隙与互信息定理

**题目**：运行 `E17-14`（强相关 $4\times 4$ 联合分布，400 点高斯-勒让德求积），按式 `(17-24)`～`(17-25)` 核验联合熵 $H(X_1,X_2)$、互信息 $I(X_1;X_2)$、线性与余弦调度贝叶斯最优间隙及独立分解模型的超额损失。

<details><summary>参考解答</summary>

联合熵 **`2.044659 nats`**、互信息 **`0.521609 nats`**；贝叶斯最优间隙线性 **`0.0`**、余弦 **`8.88e-16`**；独立分解模型负 ELBO 升至 **`2.566268 nats`**，超额量精确等于互信息（误差 **`0.0`**）。

</details>

</details>

---

> **本章如果只记住 3 件事 & 下一章阅读导航**
>
> 1. **连续潜空间靠噪声走廊保稳、靠单步流映射提速**：去掉离散 VQ 并不免费，必须用 $\sigma$-VAE 落入李雅普诺夫下界与香农上界夹出的双级安全走廊压住暴露偏差，并用 LSD 单步流映射拆除 CPU 端 NFE 墙；
> 2. **离散扩散解锁原位编辑，块扩散解锁流式首响**：吸收态掩码扩散借双向注意力与权重 $w(\tau_{\mathrm{mask}})$ 实现并行解蔽和零样本词级插删，而块扩散用“块间因果 KV 缓存 + 块内双向去噪”把长句首响延迟从数百毫秒压到十几毫秒；
> 3. **双向扩散偏好对齐必须先降方差再进 DPO**：没有闭式似然的 ELBO 估计放进严格凸函数会产生琴生膨胀，VRPO 用“时间步拉满（$n_{\mathrm{mask}}=1$）+ 互补对偶配对”在不增 1 次前向的前提下实现近 6 倍降噪。
>
> **下一章阅读导航**：若你的系统需要面对远场会议室混响、多人交叠拾音、3D 空间音频或开放式助听器低延迟约束，请继续进入 **[第 18 章 · 空间音频、麦克风阵列前端衔接与生成式语音增强](18_spatial-array-enhancement-bridge.md)**；也可以按需直接跳转 [第 19 章（具身视听与数字人）](19_embodied-av-avatars-gui-agents.md) 或 [第 20 章（临床神经与科学声学）](20_clinical-neuro-and-scientific-acoustics.md)。

## 延伸阅读与核心文献

1. **无 Tokenizer 连续潜空间音频 LM**：DiffVoice (`arXiv:2304.11750`); DiTTo-TTS (`arXiv:2406.11427`); MELLE (`arXiv:2407.08551`); Transfusion (`arXiv:2408.11039`); SALAD (`arXiv:2410.16048`); DiTAR (`arXiv:2502.03930`); FELLE (`arXiv:2502.11128`); Flow Map Matching & LSD (`arXiv:2406.07507`, NeurIPS 2025 `arXiv:2505.18825`); Microsoft VibeVoice (`arXiv:2508.19205`, 原长播客仓于 2025-09 撤回并转向 `VibeVoice-Realtime-0.5B` 与 `VibeVoice-ASR` `arXiv:2601.18184`); Kyutai CALM & Pocket-TTS (`arXiv:2509.06926`, ICLR 2026); MingTok-Audio (`arXiv:2511.05516`); Qwen3-TTS (`arXiv:2601.15621`); OpenBMB VoxCPM2 (`arXiv:2606.06928`); Hojo-TTS-Light V2 (`arXiv:2612.20795v1`); AudioCALM (`arXiv:2606.23080`, 2026, 通用连续音频自回归框架，区别于文本语言模型 CALM)。
2. **吸收态掩码离散扩散、块扩散、VRPO 与通用 dLLM 坐标**：MDLM (`arXiv:2406.07524`, NeurIPS 2024); LLaDA (`arXiv:2502.09992`); ReMDM (`arXiv:2503.00307`); Block Diffusion / BD3-LM (`arXiv:2503.09573`, ICLR 2025); LLaDA 1.5 / VRPO (`arXiv:2505.19223`); DIFFA (`arXiv:2507.18452`) & DIFFA-2 (`arXiv:2601.23161`); Whisper-LLaDA (`arXiv:2509.16622`); Omni-Diffusion (`arXiv:2603.06577`); LLaDA-TTS (`arXiv:2603.26364`); **OmniVoice** (`arXiv:2604.00688`, Next-gen Kaldi / k2-fsa 600+ 语种离散扩散 TTS); **Chatterbox-Flash** (`arXiv:2605.30748`, Resemble AI 8 步块扩散); DiffusionGemma (`arXiv:2608.00146`) & 冻结扩散 ASR (`arXiv:2607.13013`); 通用 dLLM 工业与多模态坐标：Mercury (Inception Labs)、Seed Diffusion (ByteDance)、Gemini Diffusion (Google DeepMind)、LLaDA-V 与 D-AR。
3. **跨路线语音编辑与声音转换**：kNN-VC (`arXiv:2305.18975`, MIT); FluentEditor / 2 (`arXiv:2309.11725`, `2410.03719`); Meta Audiobox (`arXiv:2312.15821`); Seed-VC (`arXiv:2411.09943`, GPL-3.0 `L23`); Vevo (`arXiv:2502.07243`, ICLR 2025, MIT 代码 / Emilia CC-BY-NC-4.0 权重 `L05`); Step-Audio-EditX (`arXiv:2511.03601`, Apache-2.0); Audio-Omni (`arXiv:2604.10708`); FlowEdit (`arXiv:2606.20518`).
