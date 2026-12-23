# 第 17 章 · 扩展专题 Ⅰ：无 Tokenizer 连续潜空间与离散扩散音频语言模型

🌐 **简体中文** ｜ [English](../chapters_en/17_continuous-and-diffusion-audio-lm.md)

> **实战手册与互动实验联动**：衔接 [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md) 对比离散码本与连续潜在空间接口，在 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 查阅扩散与流匹配训练配方；在 [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html) 观察连续 OT-CFM 流轨迹与欧拉步数误差，在 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 调试偏好与奖励对齐方差。

回望第 3～8 章走过的技术主线，绝大多数主流语音与全模态大模型都建立在两条默契的前提之上：其一，连续声波必须先经向量量化或标量量化压成离散 token，语言模型才能用熟悉的交叉熵与 `softmax` 建模；其二，音频生成必须严格沿着时间轴从左到右逐帧自回归推进。这两条前提成就了 Mimi、Moshi、CosyVoice 与 Qwen3-Omni 等一代工程旗舰，但也同时在声学保真度、长时稳定性、并行吞吐与局部编辑能力上筑起了结构性天花板。

本章作为前沿扩展专题 Ⅱ，系统剖析第 1 章确立的**范式 F（Paradigm F）**，从两个正交维度突破上述束缚。第一条路线取消离散量化瓶颈，让语言模型直接预测连续声学潜向量，代表系统为 **MELLE、Kyutai CALM / Pocket-TTS、Microsoft VibeVoice 与 OpenBMB VoxCPM2**。

第二条路线则把自回归主干替换为双向**吸收掩码离散扩散模型（MDM / dLLM）**，代表系统包括 **DIFFA / DIFFA-2、LLaDA-TTS 与 Omni-Diffusion**。围绕该路线，本章还将深入剖析降低流式首包延迟的**块扩散（Block Diffusion）**与扩散偏好对齐算法 **VRPO**。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 3（Gate 3）**，默认读者已掌握第 0 章的高斯似然与 KL 散度，第 3 章的 RVQ/FSQ 编解码器，[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2) 的连续流匹配（OT-CFM）及流式与掩码 TTS，第 12～13 章的离线偏好优化 DPO，以及第 14 章的少步流蒸馏思想。正文采用双轨编排：**§17.1～§17.3** 为核心主干，首遍阅读可跳过标有 [★★ 进阶选读] 的 **§17.4**。本章系统归口 **MELLE、CALM/Pocket-TTS、VibeVoice、VoxCPM2、DIFFA/DIFFA-2、LLaDA-TTS、Omni-Diffusion 与 VRPO**；连续时间吸收态 ELBO 的完整测度与生成器证明见[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)。全部 14 道零 GPU 纯 NumPy 实验位于 [`chapter16_experiments.py`](../codes/chapters/ch16/chapter16_experiments.py)，配套 6 段确定性试听音频由 [`generate_ch16_audio.py`](../codes/chapters/ch16/examples/generate_ch16_audio.py) 生成。

| 阅读轨道 | 建议覆盖范围 | 跳过或按需查阅部分 |
|---|---|---|
| **算法与架构工程师主干** | §17.1 → §17.2（连续潜空间与 $\sigma$-VAE/LSD/非对称 VAE）→ §17.3（离散扩散、块扩散与 VRPO）→ §17.5 | 首遍可跳过 §17.4 [★★] 与[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2) |
| **前沿研究者全章深读** | 全章通读，结合 `E17-01`～`E17-14` 与 6 段试听音频复核所有闭式界 | 按需联动[第 12 章 §12.3](12_multimodal-sft-and-preference.md#sec-12-3)、[第 14 章 §14.4](14_streaming-serving-edge.md#sec-14-4)与[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2) |

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 离散量化率失真天花板与连续/扩散音频语言模型（范式 F，[§17.1](#sec-17-1)） | 式 (17-1) | — | [`E17-01`](#e17-01) |
| 无 Tokenizer 连续潜空间自回归（MELLE/CALM/VibeVoice，[§17.2](#sec-17-2)） | 式 (17-2) ～ 式 (17-12) | 图 132、图 72 | [`E17-02`](#e17-02) ～ [`E17-07`](#e17-07) |
| 吸收态掩码离散扩散音频模型（DIFFA-2/LLaDA）与 VRPO 对齐（[§17.3](#sec-17-3)） | 式 (17-13) ～ 式 (17-23) | 图 133、图 167、图 73、图 74 | [`E17-08`](#e17-08) ～ [`E17-13`](#e17-13) |
| 连续时间吸收态 ELBO 严格似然界与 $\sigma$-VAE 方差坍塌防护（[§17.4](#sec-17-4)） | 式 (17-24) ～ 式 (17-27) | — | [`E17-14`](#e17-14) |

---

<a name="sec-17-1"></a>

## 17.1 为何突破离散 Tokenizer：量化天花板、多码本开销与范式 F 全景

<a name="sec-17-1-1"></a>

### 17.1.1 物理与信息论直觉：离散音频 Tokenizer 的三重结构性代价

把声波压成离散 token，就像把一幅油画强行转成有限色板的马赛克拼图。只要格子够密、色板够大，远看依然栩栩如生；可一旦为了迎合语言模型的上下文窗口而缩减帧率与码本数，三类根植于离散化本身的代价便会同时显现。

第一重代价是**不可逆的速率-失真量化天花板**。任何以帧率 $f_r$ 和 $Q$ 层码本（每层词表 $V_q$）工作的离散编解码器，其每帧信息容量被严格锁死在 $\sum_{q=1}^{Q}\log_2 V_q$ 比特以内。单码本超低码率方案如第 3 章的 $12.5\ \mathrm{Hz}$、$175\ \mathrm{bps}$ 语音 token，虽便于文本对齐，却丢弃了细腻气声、混响空间感、叠音与高频擦音，迫使声码器凭空补全声学细节。

第二重代价是**多码本展开带来的延迟与显存带宽墙**。为冲破单码本音质天花板，工程上通常把码本叠到 $Q = 8$ 或 $Q = 16$ 层。然而这立刻把难题抛回语言模型侧：若将 $Q$ 层展平为一维序列，上下文长度直接膨胀 $Q$ 倍，自注意力算力暴涨 $Q^2$ 倍；若采用第 6 章的延迟模式（Delay Pattern），则至少引入 $Q - 1$ 帧固有延迟；若引入深度变换器（Depth Transformer）或多 token 预测模块（MTP），则每帧必须串联多次小矩阵访存，在低批量推理下受困于显存带宽瓶颈。

第三重代价是**语义与声学的内生张力及码本坍缩**。离散编码器在训练期常依赖直通估计器（STE）跨越不可微的最近邻查找，极易出现死码与梯度方向偏差；即便借助 Mimi 的 Split-RVQ 并行分支或 FSQ 隐式格点（详见第 3 章 §3.2～§3.3），离散 token 仍强制把连续平滑的基频与共振峰演化切碎为硬跳变索引，放大了细微韵律与声调的表达损耗。

下面通过一个极简手算例直观比较连续潜空间与离散多码本的账本（对应实验 `E17-01`）。考虑 $24\ \mathrm{kHz}$ 语音、$12.5\ \mathrm{Hz}$ 帧率（每帧 $80\ \mathrm{ms}$，压缩比 $1{,}920\times$）的一段 $10\ \mathrm{s}$ 语音（共 $125$ 帧）：

1. **离散 8 码本 RVQ（Mimi 默认口径，$V_q = 2{,}048$）**：每码 $11\ \mathrm{bit}$，每帧承载 $8 \times 11 = 88\ \mathrm{bit}$，码率为 $12.5 \times 88 = 1{,}100\ \mathrm{bps}$。展平序列长达 $125 \times 8 = 1{,}000$ token；采用延迟模式需额外付出 $(8 - 1) \times 80 = 560\ \mathrm{ms}$ 对齐滞后。
2. **连续高斯潜向量（CALM 语音口径，$D = 32$ 维）**：每帧仅占语言模型 **1 个序列位置**（$10\ \mathrm{s}$ 仅 $125$ 帧，比展平离散流短 $8\times$），且零深度子网延迟。初学者常会疑惑：32 维 `float32` 向量表面上有 $32 \times 32 = 1{,}024$ 比特，为什么还要算“信噪比”？这就像一把刻着微米线却总在轻微抖动的尺子——VAE 注入噪声、编码重构误差与预测不确定性共同构成等效高斯底噪 $\sigma_{\mathrm{inj}}^2$，把每维可分辨的独立状态数锁死在香农信道容量之内。设该潜通道信噪比为 $20\ \mathrm{dB}$（线性信噪比 $\mathrm{SNR} = 100$），由香农高斯信道容量公式可得每帧有效容量与等效码率：

$$\begin{aligned}
C_{\mathrm{frame}} &= \frac{D}{2}\log_2\!\bigl(1 + \mathrm{SNR}\bigr) = 16 \times \log_2(101) \approx 106.53\ \mathrm{bits/frame}, \\
R_{\mathrm{cont}} &= f_r\,C_{\mathrm{frame}} \approx 1{,}331.6\ \mathrm{bps}
\end{aligned} \tag{17-1}$$

在不增加语言模型步数、也不引入多码本延迟的前提下，单个 $32$ 维连续潜向量已拥有 $1.211\times$ 于 8 码本 RVQ 的信息容量，并且保留了端到端可微的平滑流形几何。

> **🎧 即学即听 16-A　连续轨迹与叠加蜂鸣的粗量化轨迹（共享导出增益 `1.3255`，请先调低音量）**
>
> 两段 2.56 s 音频来自同一条五元音轨迹。第二段每 80 ms 选一次粗码，另对波形幅度取整并混入第 26、31 次谐波。生成器的 `quantization_controls()` 在相同导出增益下分别关闭两个因素。相对参考音，仅粗量化、仅附加扰动、两者叠加的对数梅尔 RMSE 依次为 1.7423、5.2901、5.4270。
>
> | 试听音频 | 关键时间戳与听觉定位 | 对数梅尔 RMSE | 核心物理 takeaway |
> |---|---|---:|---|
> | [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav) | 全程 `0.08–2.48 s` 五音节平滑过渡 | $0.0000$ | 干净连续参考锚点：基频与共振峰柔和滑移，无任何台阶感 |
> | [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav) | 听 `0.58–2.02 s` 音节间的音高变化和高频蜂鸣 | $5.4270$ | `12.5 Hz`、4 个质心。全段 32 次选码，码字只改变 3 次 |

<a name="sec-17-1-2"></a>

### 17.1.2 范式 F 的两条技术路线与跨范式坐标

跳出“离散 token + 从左到右自回归”的双重定式后，2024～2026 年的范式 F 清晰分化出两条互补的前沿主线：

- **路线 F-A（无 Tokenizer 连续潜空间自回归与局域扩散）**：保留因果主干对可变时长与流式输出的天然亲和，但彻底移除离散 VQ/RVQ 瓶颈，改为由主干隐状态 $\mathbf{h}_t$ 驱动连续分布采样头——包括变分高斯头（MELLE）、1 步拉格朗日自蒸馏流映射头（CALM / Pocket-TTS）、逐 token 扩散头（SALAD / VibeVoice）以及局域块流匹配头（DiTAR / VoxCPM2）。
- **路线 F-B（吸收掩码离散扩散音频与全模态语言模型）**：改变序列生成范式本身，将单向因果注意力改为双向自注意力，在前向掩码时间 $\tau_{\mathrm{mask}} \in [0, 1]$ 上把目标 token 逐步替换为吸收态 `[MASK]`，推理时在固定步数 $S \ll L$ 内并行解蔽并迭代重掩码。代表模型涵盖理解型 **DIFFA / DIFFA-2**、语音合成与零样本编辑统一的 **LLaDA-TTS**，以及首个文本/语音/图像统一离散扩散全模态模型 **Omni-Diffusion**。

下表将范式 F 两条路线与前文详述的范式 C、D、E 放在同一坐标系中对比（范式 C/D/E 细节见第 6 章）：

| 维度 | 范式 C/D（单流/多流离散 AR） | 范式 E（Thinker–Talker 解耦） | 路线 F-A（无 Tokenizer 连续潜空间 LM） | 路线 F-B（吸收掩码离散扩散 LM） |
|---|---|---|---|---|
| **音频表征** | 单/多码本 RVQ / Split-RVQ | 连续输入 + 多码本 RVQ 输出 | 连续梅尔谱或连续 AudioVAE / $\sigma$-VAE | 离散语音/多模态 token + `[MASK]` 吸收态 |
| **序列化方式** | 左到右自回归（需延迟或深度网） | Thinker 文本流 + Talker 因果解码 | 因果主干 + 逐帧/逐块连续生成头 | 全序列双向并行解蔽，或半自回归**块扩散** |
| **量化天花板** | 受码率与码本层数硬限制 | 输出端仍受离散 Codec 制约 | **无离散 VQ 瓶颈**（可原生输出 48 kHz） | 存在离散 token 瓶颈，但无需多码本深度展开 |
| **核心新挑战** | 码本坍缩、深度访存与长程漂移 | 双 KV 缓存调度与跨系统对齐 | **连续暴露偏差**、多峰模糊与采样 NFE | 变长流式约束、ELBO 近似与 **VRPO 对齐** |
| **局域声学编辑** | 因果掩码无法看右侧声学上下文 | 仅支持重合成，难以无缝插改 | 局部流匹配可修复，但主干仍单向 | **原生零样本无缝插删替换**（双向上下文） |
| **代表旗舰** | GLM-4-Voice、Moshi、MiMo-Audio | Qwen3/3.5-Omni、MiniCPM-o 4.5 | MELLE、CALM/Pocket-TTS、VibeVoice、VoxCPM2 | DIFFA-2、LLaDA-TTS、Omni-Diffusion |

<a name="sec-17-1-3"></a>

### 17.1.3 失效边界

> **本节失效边界**：抛弃离散 token 并不意味着“免费午餐”。若任务核心需求是极低码率通信（如 `< 500 bps` 弱网语音传输）或依赖成熟文本推理引擎的无改动词表复用（直接接入标准 `vLLM` 离散采样内核），传统低帧率离散编解码器（第 3 章）在工程兼容性上依然占优；盲目改用未加噪声正则化的连续自回归架构，反而在长句上暴露出比离散采样更剧烈的漂移失稳。

---

<a name="sec-17-2"></a>

## 17.2 无 Tokenizer 连续潜空间音频语言模型（MELLE、CALM、VibeVoice、VoxCPM2）

当语言模型不再输出词表上的离散概率分布，而是直接输出连续向量 $\mathbf{z}_t \in \mathbb{R}^{D}$ 时，三个在离散模型中几乎被掩盖的数学问题会迎面扑来：第一，**单峰均值回归模糊与帧停滞**；第二，**开环连续暴露偏差**；第三，**多峰分布采样的步数延迟**。

为了方便由点及面地把握全局，本节按一条“发现瓶颈 → 架构破局”的四级演进阶梯展开：

1. **MELLE（§17.2.1）**：率先证明无 VQ 连续自回归可行，用频谱通量损失打破帧停滞 → *但单峰高斯头在复杂韵律下仍偏模糊*。
2. **VibeVoice（§17.2.2）**：引入 $\sigma$-VAE 固定方差管道压制长程漂移，并用 4 层逐帧扩散头替代单峰高斯，一口气解锁 90 分钟播客 → *但每帧多步扩散在纯 CPU 端侧延迟偏高*。
3. **CALM / Pocket-TTS（§17.2.3）**：将 16 步 ODE 蒸馏为 1 步拉格朗日流映射头（LSD），在笔记本 CPU 跑出约 $6\times$ 实时 → *受限于 $24\ \mathrm{kHz}$ 对称编解码带宽*。
4. **VoxCPM2（§17.2.4）**：提出非对称 $16\ \mathrm{kHz}\to 48\ \mathrm{kHz}$ AudioVAE V2 与半离散 FSQ 局域块扩散，把连续路线推至录音室全频带。

<a name="sec-17-2-1"></a>

### 17.2.1 连续自回归高斯似然与 MELLE 变分频谱通量（`arXiv:2407.08551`）

#### 1. 物理直觉：为何纯 MSE 回归会陷入“谷底模糊与停滞复读”

语音声学轨迹在每一帧都具备高度多峰性——同一个音节可以用略高或略低的基频、偏亮或偏暗的音色发出来。下面用一个两值数字直觉看清均方误差（MSE）的陷阱：

- **双峰谷底演示**：假设下一帧合法的声学特征等概率落在 $+1.0$（清亮音色）或 $-1.0$（低沉音色）两个峰值处，中间 $0.0$ 是概率密度为零的“死谷”。确定性 MSE 回归为了最小化 $\frac{1}{2}(\hat{z}-1)^2 + \frac{1}{2}(\hat{z}+1)^2$，只能输出条件期望均值 $\hat{z}^* = 0.0$——结果精准掉进两峰之间的空白谷底（见图 132(a) 的“MSE 均值”红叉），在频谱上表现为共振峰被涂抹变宽、听感发闷嗡鸣。
- **停滞抄写捷径**：由于 $10\ \mathrm{ms}$ 相邻梅尔帧高度自相关，模型还极易学会偷懒把上一帧 $\mathbf{y}_{t-1}$ 原样抄到第 $t$ 帧，在开环推理时卡死在拉长单音上。

微软亚洲研究院与香港中文大学提出的 **MELLE**（Meng 等，`arXiv:2407.08551`）率先打破离散编解码器垄断：它采用单阶段因果 Transformer，直接以连续梅尔谱帧 $\mathbf{y}_t \in \mathbb{R}^{d_{\mathrm{mel}}}$ 为自回归单元，用**变分对角高斯采样头**恢复发声多样性，并用**频谱通量损失（Spectrogram Flux Loss）**打破帧停滞。

#### 2. 极小手算玩具例：对角高斯 NLL 退化与停滞抄写惩罚

设某帧 4 维潜目标 $\mathbf{z}_t = [1.2, -0.4, 0.8, -0.6]^\top$，模型预测均值 $\boldsymbol{\mu}_t = [1.0, -0.5, 0.6, -0.3]^\top$，并给出各向同性标准差 $\sigma = 0.5$（即方差 $\sigma^2 = 0.25$）。先算平方误差和：

$$\|\mathbf{z}_t - \boldsymbol{\mu}_t\|_2^2 = 0.2^2 + 0.1^2 + 0.2^2 + (-0.3)^2 = 0.04 + 0.01 + 0.04 + 0.09 = 0.18$$

将其代入 4 维对角高斯负对数似然公式，可得：

$$-\ln \mathcal{N}(\mathbf{z}_t; \boldsymbol{\mu}_t, 0.25\,\mathbf{I}_4) = \frac{4}{2}\ln(2\pi \times 0.25) + \frac{0.18}{2 \times 0.25} = 2\ln(1.5708) + 0.36 \approx 0.9032 + 0.36 = 1.2632\ \mathrm{nats}$$

再看停滞抄写与动态推进的通量差：按论文式 (8)，通量项的作用对象是**高斯均值** $\boldsymbol{\mu}_t$ 而非梅尔帧预测 $\boldsymbol{\gamma}_t$。若相邻两帧真实梅尔谱的 $L_1$ 距离平均为 $\Delta = 3.456$，偷懒模型直接令 $\boldsymbol{\mu}_t = \mathbf{y}_{t-1}^{\mathrm{gt}}$，则逐帧通量 $\|\boldsymbol{\mu}_t - \mathbf{y}_{t-1}^{\mathrm{gt}}\|_1 = 0.0$；而忠实跟踪动态演化的模型逐帧通量约 $3.456$，求和后取负号使动态预测的这一项损失更小（实验 `E17-02` 精确核验了这两项数值）。

#### 3. 零跳步数学推导：对角高斯变分头、KL 正则与 MELLE 复合损失

在离散帧步 $t \in \{0, \dots, T-1\}$，因果 Transformer 输出隐状态 $\mathbf{h}_t \in \mathbb{R}^{d}$，线性头映射出对角高斯的均值与对数方差，随后借助重参数化技巧完成可微随机采样：

$$\bigl[\boldsymbol{\mu}_t,\; \ln\boldsymbol{\sigma}_t^2\bigr] = \mathbf{W}_G \mathbf{h}_t + \mathbf{b}_G, \qquad \mathbf{z}_t = \boldsymbol{\mu}_t + \boldsymbol{\sigma}_t \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \tag{17-2}$$

采样后的潜向量 $\mathbf{z}_t$ 经轻量线性映射得到预细化梅尔帧 $\boldsymbol{\gamma}_t$，再经残差后处理网络（PostNet）输出最终预测 $\hat{\mathbf{y}}_t$。

MELLE 与标准 VAE（Kingma 与 Welling，2014）最关键的一处分歧就在**先验的选法**：标准 VAE 令 $p(\mathbf{z}_t) = \mathcal{N}(\mathbf{0}, \mathbf{I})$，把潜变量拉向原点；MELLE 则把先验中心直接架在当前帧真实梅尔谱 $\mathbf{y}_t^{\mathrm{gt}}$ 上。MELLE 论文 §3.3 的原话是：

> Unlike Kingma and Welling (2014), which selects $p(\mathbf{z}_t)$ as a standard normal distribution, we define $p(\mathbf{z}_t)$ as $\mathcal{N}(\mathbf{y}_t, \mathbf{I})$.

也就是说 $p(\mathbf{z}_t) = \mathcal{N}(\mathbf{y}_t^{\mathrm{gt}}, \mathbf{I})$，且潜维度取成与梅尔谱相同的 $D$。KL 项的语义因此从“把潜变量拉向原点”变成“把潜变量拉向目标帧本身”，这正是论文称之为 optimization shortcut 的那层含义。

对任意对角高斯预测分布 $q_\theta(\mathbf{z}_t \mid \mathbf{h}_t) = \mathcal{N}(\boldsymbol{\mu}_t, \operatorname{diag}(\boldsymbol{\sigma}_t^2))$ 与先验 $p(\mathbf{z}_t) = \mathcal{N}(\mathbf{m}_p, \sigma_p^2\mathbf{I})$，逐帧负对数似然与解析 KL 散度展开如下：

$$\begin{aligned}
\mathcal{L}_{\mathrm{NLL}}(\mathbf{z}_t) &= -\ln \prod_{d=1}^{D} \frac{1}{\sqrt{2\pi\sigma_{t,d}^2}}\exp\!\left(-\frac{(z_{t,d} - \mu_{t,d})^2}{2\sigma_{t,d}^2}\right) = \frac{1}{2}\sum_{d=1}^{D}\left(\ln(2\pi) + \ln\sigma_{t,d}^2 + \frac{(z_{t,d} - \mu_{t,d})^2}{\sigma_{t,d}^2}\right), \\
D_{\mathrm{KL}}\!\bigl(q_\theta \,\|\, p\bigr) &= \frac{1}{2}\sum_{d=1}^{D}\left(\ln\frac{\sigma_p^2}{\sigma_{t,d}^2} + \frac{\sigma_{t,d}^2 + (\mu_{t,d} - m_{p,d})^2}{\sigma_p^2} - 1\right)
\end{aligned} \tag{17-3}$$

把 $\mathbf{m}_p = \mathbf{y}_t^{\mathrm{gt}}$、$\sigma_p = 1$ 代入第二式，第二式就化为论文式 (7) 与附录式 (9) 给出的 KL：$D_{\mathrm{KL}} = \frac{1}{2}\sum_{d}\bigl(\sigma_{t,d}^2 + (\mu_{t,d} - y_{t,d}^{\mathrm{gt}})^2 - 1 - \ln\sigma_{t,d}^2\bigr)$。注意论文里的 $d$ 是特征维数 $D$，常数项被写成 $-d$。

**退化极限自检**：当对角方差退化为常数 $\sigma_{t,d} \equiv \sigma$ 时，式 `(17-3)` 首项合并为 $\frac{D}{2}\ln(2\pi\sigma^2) + \frac{\|\mathbf{z}_t - \boldsymbol{\mu}_t\|_2^2}{2\sigma^2}$，精确退化为各向同性高斯 NLL，即加权 MSE 回归。

MELLE 先验取 $\sigma_p=1$。KL 为零当且仅当两个高斯分布相同，即 $\boldsymbol{\mu}_t=\mathbf{y}_t^{\mathrm{gt}}$ 且 $\boldsymbol{\sigma}_t=\mathbf{1}$。

若取 $\boldsymbol{\mu}_t=\mathbf{0}$、$\boldsymbol{\sigma}_t=\mathbf{1}$，代入式 `(17-3)` 可得 $D_{\mathrm{KL}}=\frac12\sum_d(1+(y_{t,d}^{\mathrm{gt}})^2-1-\ln 1)=\frac12\|\mathbf{y}_t^{\mathrm{gt}}\|_2^2$。目标帧非零时该值严格为正。若目标帧全为零，先验中心恰在原点，此时 KL 也为零。

实验 `E17-02` 同时核验了两件事：对角 NLL 与各向同性闭式解的数值偏差精确为 $0.0$；以及 $\boldsymbol{\mu}_t = \mathbf{y}_t^{\mathrm{gt}}, \boldsymbol{\sigma}_t = \mathbf{1}$ 时 KL 为 `0.0`，而 $\boldsymbol{\mu}_t = \mathbf{0}, \boldsymbol{\sigma}_t = \mathbf{1}$ 时 KL 为 `4.4604`，即 $24\times 16$ 玩具谱场的逐帧平均值。

这里顺便解答初学者常见的衔接疑问：为什么式 `(17-3)` 推导了高斯 NLL，而下面 MELLE 的实际训练总损失式 `(17-4)` 却改用 $L_1 + L_2$ 回归？因为在声学梅尔谱重建中，若直接最小化自适应方差 NLL，模型容易把难预测的帧方差 $\sigma_{t,d}^2$ 拉得很大来逃避惩罚。

MELLE 因此把随机采样与 KL 正则放在潜变量 $\mathbf{z}_t$ 一侧，而在梅尔帧上用稳健的 $L_1 + L_2$ 损失，等价于固定各向同性方差的 NLL 再叠加防模糊的 $L_1$ 项。关键在于它**同时对预细化预测 $\boldsymbol{\gamma}_t$ 与后处理网输出 $\hat{\mathbf{y}}_t$ 两支各算一遍**，再配**频谱通量损失**与停止预测损失，组合成论文式 (5) 的完整目标：

$$\begin{aligned}
\mathcal{L}_{\mathrm{MELLE}} &= \mathcal{L}_{\mathrm{reg}} + \lambda_{\mathrm{KL}}\,\mathcal{L}_{\mathrm{KL}} + \lambda_{\mathrm{flux}}\,\mathcal{L}_{\mathrm{flux}} + \lambda_{\mathrm{stop}}\,\mathcal{L}_{\mathrm{stop}}, \\
\mathcal{L}_{\mathrm{reg}} &= \sum_{t=0}^{T-1}\Big[\bigl\|\boldsymbol{\gamma}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_1 + \bigl\|\boldsymbol{\gamma}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_2^2 + \bigl\|\hat{\mathbf{y}}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_1 + \bigl\|\hat{\mathbf{y}}_t - \mathbf{y}_t^{\mathrm{gt}}\bigr\|_2^2\Big], \\
\mathcal{L}_{\mathrm{KL}} &= \frac{1}{2}\sum_{t=0}^{T-1}\sum_{d=1}^{D}\Big(\sigma_{t,d}^2 + \bigl(\mu_{t,d} - y_{t,d}^{\mathrm{gt}}\bigr)^2 - 1 - \ln\sigma_{t,d}^2\Big), \\
\mathcal{L}_{\mathrm{flux}} &= -\sum_{t=1}^{T-1}\bigl\|\boldsymbol{\mu}_t - \mathbf{y}_{t-1}^{\mathrm{gt}}\bigr\|_1
\end{aligned} \tag{17-4}$$

三处细节值得逐字核对：

- **回归项覆盖两支**：论文式 (6) 写的是 $\|\mathbf{y} - \mathbf{y}'\|_1 + \|\mathbf{y} - \mathbf{y}'\|_2^2 + \|\mathbf{y} - \mathbf{y}''\|_1 + \|\mathbf{y} - \mathbf{y}''\|_2^2$，预细化预测与后处理输出各自受罚，并非只罚最终帧。
- **通量项的对象是高斯均值**：论文式 (8) 给出 $-\sum_{t=1}^{T-1}\|\boldsymbol{\mu}_t - \mathbf{y}_{t-1}\|_1$，作用在 $\boldsymbol{\mu}_t$ 上而非梅尔帧 $\boldsymbol{\gamma}_t$ 上，且不带 $\frac{1}{T-1}$ 的时间归一化。
- **三系数取值**：论文训练配置取 $\lambda_{\mathrm{KL}} = 0.1$（前 1 万步置 0）、$\lambda_{\mathrm{flux}} = 0.5$、$\lambda_{\mathrm{stop}} = 1.0$。

记式 `(17-4)` 的回归、KL 与负通量总和分别为 $R,K,F$。教学核 `melle_composite_loss` 对前两项取整帧均值，对通量取相邻帧对的均值。暂略停止项，$T\ge2$ 时有

$$L_{\mathrm{demo}}=\frac{R+\lambda_{\mathrm{KL}}K}{T}+\lambda_{\mathrm{flux}}\frac{F}{T-1},\qquad T L_{\mathrm{demo}}=R+\lambda_{\mathrm{KL}}K+\frac{T}{T-1}\lambda_{\mathrm{flux}}F.$$

同系数下通量的相对权重因此多乘 $T/(T-1)$，两帧时恰好加倍。`E17-02` 用 $\lambda_{\mathrm{KL}}=0.01$、$\lambda_{\mathrm{flux}}=0.5$ 且不传停止标签，与上面的训练配置分开读。

实验 `E17-02` 在 $24\times 16$ 正弦演化频谱上实测（$T = 24$，逐帧平均口径）：停滞抄写策略的 $\mathcal{L}_{\mathrm{flux}} = 0.0$、总损失高达 **`8.2835`**，而动态轨迹预测将 $\mathcal{L}_{\mathrm{flux}}$ 拉低至 **`-3.4561`**（逐帧平均，精确 `-3.456075`；乘 $T-1 = 23$ 即论文原始量级的 `-79.4897`）、总损失降至 **`0.6200`**（精确 `0.620042`），强力驱动自回归步向前演进。

怎样把下一帧预测和停止判断分开？Hojo-TTS-Light V2（`arXiv:2612.20795v1`，§2.1～§2.2）用冻结的变分自编码器将 24 kHz 波形编码为逐帧后验均值。自回归主干输出隐状态，停止预测器据此决定何时收尾，流匹配头据此和前一潜帧生成下一帧。编码时省去随机采样，生成时仍可引入随机性。再看两种组织预测任务的方式。

- **单帧升级为流匹配**：MELLE 继任者 **FELLE**（`arXiv:2502.11128`）把高斯头换为逐 token 粗到细流匹配；同期潜扩散路线诞生了 **DiffVoice**（`arXiv:2304.11750`）与零对齐 **DiTTo-TTS**（`arXiv:2406.11427`）。
- **自回归与扩散的分工**。SALAD（`arXiv:2410.16048`）通过逐 token 扩散预测下一时刻的连续语音表示。DiTAR（`arXiv:2502.03930`）先由语言模型处理块嵌入，再由扩散 Transformer 根据上下文 $\mathbf{h}_m$ 生成下一块。跨模态的 Transfusion（`arXiv:2408.11039`）在同一 Transformer 中联合训练文本下一词预测与图像扩散。

<a name="sec-17-2-2"></a>

### 17.2.2 $\sigma$-VAE 固定方差噪声注入与 VibeVoice 7.5 Hz 超长播客（`arXiv:2508.19205`）

#### 1. 物理直觉：复印机式“暴露偏差”与 $\sigma$-VAE 防漂移护栏

离散语言模型每步采样后，输入下一步的一定是词表里某一个**严格合法的码字嵌入**——即便选错了词，向量本身也稳稳落在训练流形内。连续自回归模型却像**用复印机反复复印复印件**：第一张印偏的微小灰斑会被当成第二张的“原稿”，印完 120 轮后整页纸只剩满屏噪点。第 $t$ 步潜向量 $\hat{\mathbf{z}}_t$ 只要偏离训练流形 $2\%$，被原样送入第 $t+1$ 步就会引发正反馈放大，几十秒后滑出声学流形变成金属啸叫——这就是连续空间的**暴露偏差漂移（Exposure-Bias Drift）**。

更微妙的是，普通连续 VAE 在追求低重建误差时，编码器学出的后验方差常会急剧缩小，触发**方差坍缩**（$\sigma_\phi(\mathbf{x}) \to 0$）。这把原本宽容的潜空间压成了一张薄如蝉翼的“刀锋”，自回归预测哪怕偏离一根头发丝就会跌落悬崖。微软研究院的 **VibeVoice**（Peng 等，`arXiv:2508.19205`）借鉴 *LatentLM* 的 **$\sigma$-VAE** 思想，取消编码器自主缩小方差的权力，改为注入预设尺度的固定高斯噪声，把“薄刀锋”拓宽成一根带容错半径的“光滑管道”。

![图132 范式 F 无 Tokenizer 连续潜空间双架构对照：左栏 Kyutai CALM / Pocket-TTS（12.5 Hz 连续 Mimi-VAE + LSD 单步流映射头），右栏 Microsoft VibeVoice（7.5 Hz 双路 σ-VAE + 4 层流式扩散头，对比自回归 MELLE）](../figures/fig132_concept_continuous_lm_calm_vibevoice.png)

读**图 132** 建议按三步走：

1. **先看左栏 `(a)`（Kyutai CALM / Pocket-TTS）**：顶行展示 $24\ \mathrm{kHz}$ 波形经去掉 RVQ 的连续 Mimi-VAE（$12.5\ \mathrm{Hz}$）进入连续自回归 LM，再由 $N_{\mathrm{FE}}=1$ 的 LSD 单步流映射头直达 $\hat{\mathbf{z}}_{t+1}$；下方两张机理小图分别点破两大痛点——左下解释为何拒绝掉进双峰谷底嗡鸣的 MSE 均值改用流采样，右下展示 LSD 如何把 $16$ 步弯曲 ODE 压成 1 条直达弦线。
2. **再看右栏 `(b)`（Microsoft VibeVoice）**：顶行把 $7.5\ \mathrm{Hz}$ 语义编码与声学 $\sigma$-VAE 拼入 Qwen2.5 主干，再交由 4 层轻量 Next-Token Diffusion 头预测多峰潜向量；左下条形图直接核算出 $90\ \mathrm{min}$ 播客的帧数对比——$50\ \mathrm{Hz}$ 需 `270k`、$12.5\ \mathrm{Hz}$ 需 `67.5k` 均爆出红线，唯有 $7.5\ \mathrm{Hz}$ 的 `40.5k` 稳稳落入 `64K` 窗口上限内。
3. **重点辨析右下角“$\sigma$-VAE 稳方差防塌缩”小图与底注**：这里纵轴追踪的是**编码器后验标准差 $\sigma_\phi$**——普通 VAE 随训练向下塌缩至零（红虚线），而 $\sigma$-VAE 将标准差限制在青绿稳态带内以抑制自回归漂移（注意它与下文图 72(a) 向上发散的预测误差曲线物理量相反）；底部总结对照传统自回归 MELLE，凸显轻量扩散头在 90 分钟 4 人播客上的低开销优势。

#### 2. 极小手算玩具例：开环特征值放大、维纳岭收缩证明与“双悬崖”对照

考虑一维零均值连续声学潜轨迹 $z_{t+1} = a z_t + u_t$，取平稳自回归系数 $a = 0.96$、信号方差 $\sigma_z^2 = 0.50$。若预测器在无噪流形上用教师强制训练，遇分布外偏移产生正反馈增益 $\eta = 0.08$，则开环误差满足 $e_{t+1} = (a + \eta)e_t = 1.04\,e_t$。短短 $120$ 步（仅 $16\ \mathrm{s}$）后，初始单步误差会被放大 $1.04^{120} \approx 110.7$ 倍。

设创新项 $u_t$ 均值为零，与 $z_t$ 不相关。注入的零均值噪声 $\epsilon$ 独立于两者。由平稳性，$\sigma_u^2=(1-a^2)\sigma_z^2=0.0392$。把误差写成 $(a-w)z_t+u_t-w\epsilon$，展开平方取期望，三个交叉项都为零。

$$\begin{aligned}
\mathcal{L}(w) &= \mathbb{E}\bigl[(z_{t+1}-w(z_t+\epsilon))^2\bigr]=(a-w)^2\sigma_z^2+w^2\sigma_{\mathrm{inj}}^2+\sigma_u^2,\\
\frac{\mathrm{d}\mathcal{L}}{\mathrm{d}w} &= -2(a - w)\sigma_z^2 + 2w\sigma_{\mathrm{inj}}^2 = 0 \implies w^* = a\,\frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\mathrm{inj}}^2} = a\,\gamma(\sigma_{\mathrm{inj}})
\end{aligned}$$

创新方差是常数，故 $\sigma_{\mathrm{inj}}=0.35$ 时，最优回归系数为 $w^*=0.77108$。本例另假设分布外反馈增益 $\eta$ 也按相同比例收缩。若反馈保持不变，闭环系数应为 $w^*+\eta\approx0.85108$。同步收缩时则有

$$\gamma(\sigma_{\mathrm{inj}}) = \frac{0.50}{0.50 + 0.1225} \approx 0.8032, \qquad \lambda_{\mathrm{cl}} = \gamma(\sigma_{\mathrm{inj}})\,(a + \eta) = 0.8032 \times 1.04 \approx 0.8353 < 1$$

当 $|\lambda_{\mathrm{cl}}|<1$ 时，单次扰动会逐步衰减，本例经过 $k$ 步约余原值的 $0.8353^k$ 倍。若每步都引入独立的零均值、固定有限方差扰动，误差方差仍有界，但单次生成的峰值未必小。还要区分 $\sigma$-VAE 的两类“坍缩”。

> **⚠️ 易混双悬崖对照：方差坍缩（左崖）vs. 后验坍缩（右崖）**
>
> - **左悬崖——方差坍缩（$\sigma_{\mathrm{inj}} \to 0$）**：潜流形细如刀锋，$\lambda_{\mathrm{cl}} = 1.04 > 1$，开环暴露偏差滚雪球爆炸（末帧 RMS 飙至 `12.62`），听觉表现为音高飘移与刺耳金属啸叫。
> - **右悬崖——后验坍缩（$\sigma_{\mathrm{inj}} \to \infty$）**：注入噪声彻底淹没信号，连续潜通道信噪比归零（如 $\sigma_{\mathrm{inj}} = 2.0$ 时容量跌至 `0.0849 bits/dim`），解码器发现潜向量里全是白噪、索性将其“静音忽略”，听觉表现为发闷含糊。

#### 3. 零跳步数学推导：$\sigma$-VAE、VibeVoice 3200 倍步长链与逐 token 扩散头

**$\sigma$-VAE 编码与噪声管半径**。记连续编码器输出均值为 $\boldsymbol{\mu}_\phi(\mathbf{x})_t \in \mathbb{R}^{64}$。与常规 VAE 学习每个样本专属的 $\boldsymbol{\sigma}_\phi(\mathbf{x})_t$ 不同，$\sigma$-VAE 从预设零均值高斯分布抽取全局或帧级噪声尺度 $\sigma \sim \mathcal{N}(0, C_\sigma^2)$（取幅值 $|\sigma|$），构造带噪潜表示：

$$\mathbf{z}_t = \boldsymbol{\mu}_\phi(\mathbf{x})_t + |\sigma| \odot \boldsymbol{\epsilon}_t, \qquad \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{64}) \tag{17-5}$$

为何常规 VAE 容易方差坍缩？当 KL 权重 $\beta_{\mathrm{KL}}$ 较小时，重建均方误差随 $\mathcal{O}(\sigma_\phi^2)$ 下降，而 KL 势垒 $\beta_{\mathrm{KL}}\ln(1/\sigma_\phi)$ 仅呈对数增长。优化器因而把 $\sigma_\phi$ 压近于零，抹去了保护自回归展开的噪声管。

按全期望公式，式 `(17-5)` 的随机尺度满足 $\mathbb{E}[\sigma^2] = C_\sigma^2$ 与 $\mathbb{E}[|\sigma|] = C_\sigma\sqrt{2/\pi}$。将 §17.4.2 中的固定方差 $\sigma_{\mathrm{inj}}^2$ 换为 $\mathbb{E}[\sigma^2] = C_\sigma^2$，岭收缩因子保持同形 $\gamma = \sigma_z^2 / (\sigma_z^2 + C_\sigma^2)$，同时让骨干见识从近干净到约 $2C_\sigma$ 的连续噪声谱。

为便于手算，§17.4.2 改用固定注入尺度 $\sigma_{\mathrm{inj}}$。在线性模型中，它须严格高于稳定下界 $\sigma_{\min} = \sigma_z\sqrt{\max(a + \eta - 1, 0)}$，且不超给定信息率上界 $\sigma_{\max}$；式 `(17-5)` 的单次随机抽样不必逐次落在该区间内。

实验 `E17-03` 在 8 维 120 步轨迹上测得 $\sigma_{\min} = 0.1414$。无 $\sigma$-VAE 时闭环特征值 $\lambda_{\mathrm{cl}} = 1.04$，末帧 RMS 爆炸至 **`12.6183`**；启用 $\sigma_{\mathrm{inj}} = 0.35$ 后特征值收缩为 $0.8353$，末帧 RMS 稳压在 **`0.0944`**（误差压缩约 **`133.7×`**，图中四舍五入标为 `134×`）；而推高至 $\sigma_{\mathrm{inj}} = 2.0$ 时，单维容量骤降至 **`0.0849 bits/dim`**，可传递的信息很少。

![图72 连续潜空间自回归暴露偏差漂移与 sigma-VAE 噪声注入稳定窗口：左图对比无噪声、噪声不足与 sigma=0.35 稳态收敛（误差压缩 134 倍），右图展示失稳区、VibeVoice 等安全设计走廊与后验坍缩模糊区](../figures/fig72_ch15_sigma_vae_posterior.png)

读**图 72** 请按 `(a) → (b)` 三步把握连续 AR 的稳定护栏：

1. **先看左图 `(a)`（对数纵轴，越低越稳）**：红实线（无 $\sigma$-VAE，$\lambda_{\mathrm{cl}}=1.04$）与黄虚线（噪声不足 $\sigma=0.10 < \sigma_{\min}$，$\lambda=1.02$）在 120 步内持续指数抬头，红线末帧 RMS 飙至 `12.62`；青绿实线（$\sigma=0.35, \lambda=0.84$）始终紧贴底部稳态带，把误差压低 `133.7×`（图注取整 `134×`，末帧 `0.0944`）。
2. **再看右图 `(b)` 的双色纵轴**：横轴扫过编码器注入噪声 $\sigma_{\mathrm{inj}} \in [0, 1.0]$。蓝色左轴画闭环谱半径 $\lambda_{\mathrm{cl}}(\sigma)$，它在红点线 $\sigma_{\min}=0.1414$ 附近穿过 `1.0` 失稳红线；紫色右轴画 VAE 重建失真 MSE，随 $\sigma_{\mathrm{inj}}$ 增大单调攀升。
3. **读懂绿色区间的标定**。左侧红区（$\sigma < 0.1414$）失稳，右侧米黄区（$\sigma > 0.55$）按本图示例的重建失真划分。绿点 $\sigma=0.35$ 通过稳定性检查。若另设最低信息率，还须按式 (17-27) 检查容量。

> **🎧 即学即听 16-B：听见暴露偏差在 `1.28 s` 后如何爆发，以及 $\sigma$-VAE 如何一键稳场（共享增益 `1.3255`）**
>
> 两段音频共享同一 `2.56 s` 五元音潜轨迹与初始步噪。比较 $\sigma=0$ 和 $\sigma=0.40$ 的轨迹时，合成器还对漂移轨迹限幅，并给两组设置不同的粗糙噪声触发阈值与随机种子。下表的误差比反映两套完整合成设置，无法单独估计训练噪声的贡献。
>
> | 试听音频 | 关键时间戳与听觉变化 | 前半 / 后半 RMSE | 核心物理 takeaway |
> |---|---|---:|---|
> | [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav) | **`0.00–1.28 s`** 尚可辨认 → **`1.28–2.56 s`** 音高跑偏、金属刺耳毛刺爆发 | `3.3408` / **`7.5300`** | 无 $\sigma$-VAE（$\lambda_{\mathrm{cl}}=1.07$）复印机误差逐帧滚雪球，后半程跌出解码流形 |
> | [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav) | 全程 `0.08–2.48 s`（尤其对比 **`1.28–2.56 s`** 末三音节）紧锁原音色 | 全程 `0.6136` / 后半 **`0.5933`** | $\sigma=0.40$ 把 $\lambda_{\mathrm{cl}}$ 压至 `0.9224 < 1`，后半程失真猛降 **`12.7×`** |

**VibeVoice 精确 $3{,}200\times$ 步长链与 90 分钟单次生成**。为在常规 $64\mathrm{k}$ 上下文中一口气生成长达 **90 分钟**的多人播客，VibeVoice 将 $24\ \mathrm{kHz}$ 声波压缩至 **$7.5\ \mathrm{Hz}$**（每帧 $133.33\ \mathrm{ms}$）。

其镜像对称的声学编码器与解码器（各约 $340\mathrm{M}$ 参数）由 7 级因果深度可分离卷积与改进 Transformer 块构成，穿插 6 层下采样步幅 **`[8, 5, 5, 4, 2, 2]`**：

$$R_{\mathrm{VibeVoice}} = 8 \times 5 \times 5 \times 4 \times 2 \times 2 = 3{,}200 \implies f_r = \frac{24{,}000\ \mathrm{Hz}}{3{,}200} = 7.5\ \mathrm{Hz} \tag{17-6}$$

在 $7.5\ \mathrm{Hz}$ 速率下，英语口语仅约需 2 个连续音频帧对应 1 个 BPE 文本 token，90 分钟音频总计仅占 $40{,}500$ 帧。

实验 `E17-04` 在 $65{,}536$ 总上下文下预留 $20\%$ 文本剧本，测得剩余 $52{,}428$ 槽位的单次续航上限：VibeVoice $7.5\ \mathrm{Hz}$ 高达 **`116.51 分钟`**，$12.5\ \mathrm{Hz}$ 单流为 **`69.90 分钟`**，而 $50\ \mathrm{Hz}$ 展平 8 码本 EnCodec 仅能容纳 **`2.18 分钟`**，差距逾 $53\times$。

**双路连续表征与 4 层 Next-Token Diffusion 头**。单靠高压缩声学 $\sigma$-VAE 容易丢失细粒度发音语义，VibeVoice 额外并联了一支同结构（约 $340\mathrm{M}$）、取消 VAE 瓶颈且以 ASR 代理损失训练的**连续语义编码器**，将两路连续特征投影相加后送入 **Qwen2.5（1.5B 或 7B）** 骨干。

骨干每步输出上下文隐状态 $\mathbf{h}_t$，驱动 4 层轻量**逐 token 扩散头（Next-Token Diffusion）**。该头主版本约 $123\mathrm{M}$ 参数，实时流式版缩减至约 $40\mathrm{M}$，通过 AdaLN 注入 $\mathbf{h}_t$ 与扩散时间 $\tau \in [0, 1]$，按加噪预测损失联合优化：

$$\mathcal{L}_{\mathrm{NTD}}(\theta, \psi) = \mathbb{E}_{t,\, \tau,\, \boldsymbol{\epsilon}}\!\left[\Big\|\boldsymbol{\epsilon}_\psi\!\bigl(\sqrt{\bar{\alpha}_\tau}\,\mathbf{z}_t + \sqrt{1 - \bar{\alpha}_\tau}\,\boldsymbol{\epsilon},\; \tau,\; \mathbf{h}_t\bigr) - \boldsymbol{\epsilon}\Big\|_2^2\right] \tag{17-7}$$

推理阶段，逐 token 扩散头配合快速 **DPM-Solver** 与无分类器引导（CFG）为每个 $133.3\ \mathrm{ms}$ 帧去噪出 $\hat{\mathbf{z}}_t \in \mathbb{R}^{64}$，再经因果 $\sigma$-VAE 解码器实时流式还原为 $24\ \mathrm{kHz}$ 波形。

<a name="sec-17-2-3"></a>

### 17.2.3 Kyutai CALM 与 Pocket-TTS：连续 Mimi-VAE 与 LSD 单步流头（`2509.06926`、`2505.18825`）

#### 1. 物理直觉：用一步“时空传送门”取代每帧十步 ODE

VibeVoice 证明了“因果主干 + 逐帧扩散头”的高保真威力，但如果每生成一帧音频都要在扩散头上迭代 10～20 步 ODE（叠加 CFG 后高达 20～40 次前向评估 NFE），在单核 CPU 或轻端侧芯片上实时率依然吃紧。能否既享受连续潜空间的零量化失真与多峰表达力，又把逐帧扩散头压缩到 **1 步前向（1 NFE）**？

Kyutai 提出的 **CALM（Continuous Audio Language Models，`2509.06926`）** 及其蒸馏出的 100M 级端侧模型 **Pocket-TTS** 给出了优雅解答。CALM 首先把第 3 章 Mimi 的 Split-RVQ 替换为**连续 Mimi-VAE**：语音端以 $24\ \mathrm{kHz} \to 12.5\ \mathrm{Hz}$（$1{,}920\times$ 压缩）输出 $32$ 维潜向量，音乐端以 $25\ \mathrm{Hz}$ 输出 $128$ 维潜向量。

与此同时，CALM 移除了 Moshi 的多码本深度变换器，换用一台轻量 MLP 一致性流头，借助 Boffi 等人在随机插值流映射理论（`arXiv:2406.07507`）与 NeurIPS 2025 **拉格朗日自蒸馏（LSD，`arXiv:2505.18825`）**上的进展，直接学习从 $\tau_{\mathrm{src}} = 0$ 一步直达 $\tau_{\mathrm{dst}} = 1$ 的双时间流映射。

#### 2. 极小手算玩具例：弯曲流上的 1 步欧拉飞离 vs. LSD 一步直达

设二维弯曲流场让噪声起点 $\mathbf{x}_0$ 沿半径线性收缩且以角速度 $\omega$ 旋转的螺线飞向目标潜向量 $\mathbf{z}_t$：

$$\mathbf{x}(\tau) = \mathbf{z}_t + (1 - \tau)\,\mathbf{R}(\omega\tau)\,(\mathbf{x}_0 - \mathbf{z}_t), \qquad \tau \in [0, 1] \tag{17-8}$$

先用一组随手可算的四分之一圆弧数字感受为何单步欧拉会跑偏：取目标 $\mathbf{z}_t = [0, 0]^\top$、噪声起点 $\mathbf{x}_0 = [1, 0]^\top$、旋转角 $\omega = \pi/2$（转过 $90^\circ$）。对式 `(17-8)` 求导得起点 $\tau = 0$ 处的瞬时速度为 $\mathbf{x}'(0) = [-1, +\pi/2]^\top \approx [-1, +1.57]^\top$。若直接走 1 步欧拉法，终点落在：

$$\hat{\mathbf{x}}_1^{\mathrm{Euler}} = [1, 0]^\top + 1 \cdot [-1, +1.57]^\top = [0, +1.57]^\top$$

它沿起点切线横飞出去，离真正目标 $[0, 0]^\top$ 偏出整整 **`1.57`**！反观 LSD 流映射 $f_\phi([1, 0]^\top, 0, 1)$，它直接学习起点到终点的弯曲弦映射，单步精确落回 $[0, 0]^\top$（误差 `0.0`，见图 132(a) 右下插图）。

实验 `E17-05` 将这一算例扩至 $\omega = 2.4\ \mathrm{rad}$ 的 4 维向量：1 步欧拉误差高达 **`8.0829`**，4 步仍有 **`1.3596`**，直到 16 步中点法才压至 **`0.0153`**；而 LSD 把整段旋转积分打包进一次前向，单步误差精确为 **`0.0`**。

#### 3. 零跳步数学推导：连续 Mimi-VAE、LSD 流映射方程与高温采样

**第一，连续 Mimi-VAE 训练目标**。沿用 Mimi 的因果 SEANet 与嵌入式因果 Transformer 骨干，仅将量化瓶颈替换为对角高斯潜变量（零离散码本），综合时域、多分辨率频谱、对抗 Hinge、特征匹配与轻量 KL 正则五项损失训练：

$$\mathcal{L}_{\mathrm{VAE}} = \lambda_t \mathcal{L}_t(\mathbf{x}, \hat{\mathbf{x}}) + \lambda_f \mathcal{L}_f(\mathbf{x}, \hat{\mathbf{x}}) + \lambda_{\mathrm{adv}}\mathcal{L}_{\mathrm{adv}}(\hat{\mathbf{x}}) + \lambda_{\mathrm{feat}}\mathcal{L}_{\mathrm{feat}}(\mathbf{x}, \hat{\mathbf{x}}) + \lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}} \tag{17-9}$$

**第二，线性流匹配与 LSD 双时间流映射（衔接[第 14 章 §14.4](14_streaming-serving-edge.md#sec-14-4)）**。在噪声 $\mathbf{x}_0 = \boldsymbol{\epsilon}$ 与目标帧 $\mathbf{x}_1 = \mathbf{z}_t$ 之间建立条件流 $\mathbf{x}_\tau = (1-\tau)\boldsymbol{\epsilon} + \tau \mathbf{z}_t$，瞬时条件速度为 $\mathbf{z}_t - \boldsymbol{\epsilon}$。

初学者可以把下面两行方程想成**直飞航班与中转联程**：第一条“半群自洽律”要求“从北京飞上海、再从上海飞东京”的落地位置，必须等于“北京直飞东京”；第二条“拉格朗日时间导数方程”要求航班在任意终点时刻的瞬时航向，必须贴合当地风速场 $\mathbf{b}_{\tau_{\mathrm{dst}}}$。

与[第 14 章 §14.4](14_streaming-serving-edge.md#sec-14-4)的 MeanFlow 需计算雅可比向量积（JVP）不同，**LSD** 直接参数化任意两时刻 $(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}})$ 间的流映射 $f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t)$，使其同时满足这两条物理约束：

$$\begin{aligned}
f_\phi\!\Big(f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{mid}}, \mathbf{h}_t),\; \tau_{\mathrm{mid}}, \tau_{\mathrm{dst}}, \mathbf{h}_t\Big) &= f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t), \\
\frac{\partial}{\partial \tau_{\mathrm{dst}}}\, f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t) &= \mathbf{b}_{\tau_{\mathrm{dst}}}\!\bigl(f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t),\; \mathbf{h}_t\bigr)
\end{aligned} \tag{17-10}$$

以流映射自蒸馏目标联合优化瞬时边界（$\tau_{\mathrm{src}} = \tau_{\mathrm{dst}}$ 时还原瞬时速度场）与跨步一致性后，推理阶段只需把条件隐状态 $\mathbf{h}_t$ 与一次先验采样送入 MLP 流头，即可 **1 步直接输出连续声学潜帧**：

$$\hat{\mathbf{z}}_t = f_\phi\bigl(\boldsymbol{\epsilon}',\; \tau_{\mathrm{src}} = 0,\; \tau_{\mathrm{dst}} = 1,\; \mathbf{h}_t\bigr), \qquad \boldsymbol{\epsilon}' \sim \mathcal{N}\!\bigl(\mathbf{0},\; T_{\mathrm{temp}}\,\mathbf{I}\bigr) \tag{17-11}$$

**退化极限与数值验算**。在式 (17-10) 中令 $\tau_{\mathrm{mid}}=\tau_{\mathrm{src}}$，首段映射为恒等映射。式 (17-11) 中若 $T_{\mathrm{temp}}=0.7$，每维先验标准差为 $\sqrt{0.7}\approx0.8367$。固定条件且流头连续时，温度趋于零，输出依概率收敛到 $f_\phi(\mathbf{0},0,1,\mathbf{h}_t)$。非线性映射能改变局部概率密度，这个确定值未必是原条件分布的众数。

实验 `E17-05` 与 `E17-06` 量化了这套单步机制的精度与速度红利。在弯曲螺线流上，LSD 半群自洽误差为 `0.0`，中心差分拉格朗日 PDE 残差仅 `1.41e-10`，单步端点误差精确为 `0.0`。

按 $12.5\ \mathrm{Hz}$（$80\ \mathrm{ms}$/帧）CPU 延迟账本核算：设骨干每帧耗时 $11\ \mathrm{ms}$、流头单次前向 $2\ \mathrm{ms}$，16 步 CFG 流匹配（$32$ NFE）的实时因子达 $\mathrm{RTF} = 0.9375$；切换 LSD 单步头后骤降至 $\mathrm{RTF} = 0.1625$（**`6.154×` 实时**，提速 **`5.769×`**）。这正是 ~100M 参数 **Pocket-TTS**（MIT 许可）在笔记本 CPU 上实现约 `6×` 实时流式合成的底层原因。

<a name="sec-17-2-4"></a>

### 17.2.4 OpenBMB VoxCPM2：非对称 16 kHz→48 kHz AudioVAE V2 与 LocDiT（`arXiv:2606.06928`）

#### 1. 物理直觉：为何让编码器听 16 kHz，却让解码器原生唱出 48 kHz

现实中绝大多数开源语音预训练语料与用户麦克风录音仅包含 $16\ \mathrm{kHz}$ 宽带信号（奈奎斯特带宽 $8\ \mathrm{kHz}$），但专业广播、有声书与发烧级语音助手期待 $48\ \mathrm{kHz}$ 录音室全频带输出（奈奎斯特带宽 $24\ \mathrm{kHz}$，涵括人声空气感与清脆齿擦音）。传统做法是先合成 $16\ \mathrm{kHz}$ 或 $24\ \mathrm{kHz}$ 波形，再外挂一套独立神经带宽扩展（BWE）超分模型，既增加延迟又产生级联伪影。

面壁智能与清华大学开源的 **VoxCPM2**（Zhou 等，`arXiv:2606.06928`）提出了一种简洁却极其巧妙的结构——**非对称 AudioVAE V2**：编码器只按 $16\ \mathrm{kHz}$ 输入步幅下采样至 $25\ \mathrm{Hz}$ 连续潜空间，解码器却采用 **3 倍深度的非对称上采样步幅链**直接把同一份 $25\ \mathrm{Hz}$ 潜表示还原为 $48\ \mathrm{kHz}$ 波形，把神经带宽扩展原生融进了自编码器解码端。

#### 2. 非对称步幅链算术与四阶段 2B 连续-半离散层级架构

先验算 AudioVAE V2 的精确采样率变换（对应实验 `E17-07`）：

- **因果编码器（$16\ \mathrm{kHz} \to 25\ \mathrm{Hz}$）**：步幅链 **`[2, 5, 8, 8]`**，总下采样率 $R_{\mathrm{enc}} = 2 \times 5 \times 8 \times 8 = 640$，输出 $25\ \mathrm{Hz}$、$64$ 维连续潜帧 $\mathbf{z}_t \in \mathbb{R}^{64}$。
- **因果解码器（$25\ \mathrm{Hz} \to 48\ \mathrm{kHz}$）**：步幅链 **`[8, 6, 5, 2, 2, 2]`**，总上采样率 $R_{\mathrm{dec}} = 8 \times 6 \times 5 \times 2 \times 2 \times 2 = 1{,}920$，原生重建 $25 \times 1{,}920 = 48{,}000\ \mathrm{Hz}$ 录音室音频：

$$\rho_{\mathrm{asym}} = \frac{R_{\mathrm{dec}}}{R_{\mathrm{enc}}} = \frac{1{,}920}{640} = 3.0, \qquad \Delta f_{\mathrm{Nyquist}} = \frac{f_{s,\mathrm{out}} - f_{s,\mathrm{in}}}{2} = 24.0 - 8.0 = +16.0\ \mathrm{kHz} \tag{17-12}$$

以 4 秒音频为例，VoxCPM2 在连续声学路径之外保留半离散语义层。下面追踪从波形到语义骨架、再还原声学细节的过程。

16 kHz 输入 `[64000]` → AudioVAE V2 编码 `[100,64]` → LocEnc 每 4 帧合成一块 `[25,256]`（6.25 Hz）→ TSLM 与 FSQ 输出 512 维九级语义骨架 → RALM 与 LocDiT 恢复 `[100,64]` → 48 kHz 输出 `[192000]`。

| 1 秒输入的 25 帧 | 完整输出块 | 末尾处理 |
|---|---:|---|
| 连续推流 | 6 | 缓存 1 帧，与下一秒开头 3 帧拼接 |
| 分段结束且需要保留尾帧 | 7 | 补 3 帧，解码后按原时长裁去补齐部分 |

其中半离散 FSQ 使用 $\mathbf{q} = \operatorname{round}(4\tanh(\mathbf{W}_{\mathrm{fsq}}\mathbf{h}))$：由于 $\tanh$ 将输出压进 $(-1, 1)$，乘以 $4$ 后落在 $(-4, 4)$，取整正好产生 $L = 9$ 个对称整数格点 $\{-4, -3, \dots, +4\}$。之所以叫“半离散”，是因为只有语义骨架过 FSQ 离散格点，声学细节全程留在连续潜空间中由 LocDiT 生成：

| 阶段模块 | 经核验结构规格 | 帧率 / 张量形态 | 数学职责与信息流 |
|---|---|---|---|
| **1. `LocEnc`（局域打包编码器）** | 块大小 $P = 4$ 帧连续潜向量 | $25\ \mathrm{Hz} \to \mathbf{6.25\ \mathrm{Hz}}$（$160\ \mathrm{ms}$/块） | 将连续 $4\times 64$ 帧打包为单块表示，缩短主干序列长度 $4\times$ |
| **2. `TSLM`（文本语义主干）** | MiniCPM-4：**28 层**，$d = 2{,}048$，16 Q / 2 KV 头（GQA），SwiGLU，LongRoPE（32k 上下文） | $6.25\ \mathrm{Hz}$ 与文本交错 | 建模高层语言语义、跨语种发声规则与整句全局韵律 |
| **半离散 FSQ 瓶颈** | **$512$ 维**（较 VoxCPM 1.x 的 256 维翻倍），每维 **$L = 9$ 级**标量量化 | $\mathbf{q} = \operatorname{round}\!\bigl(4\tanh(\mathbf{W}_{\mathrm{fsq}}\mathbf{h})\bigr)$ + STE | 以确定性格点滤出纯语义骨架，隐含容量 $512\log_2 9 \approx \mathbf{1{,}623.0}\ \mathrm{bits/patch}$ |
| **3. `RALM`（残差声学主干）** | **8 层** Transformer（较 1.x 的 6 层加深） | $6.25\ \mathrm{Hz}$ | 将 FSQ 语义骨架与历史连续声学块拼接投影，补齐音色与微观韵律 |
| **4. `LocDiT`（局域流匹配头）** | **12 层** DiT，$d = 1{,}024$ | 逐块输出 $P = 4$ 帧 $\mathbb{R}^{64}$ | 以对数正态时间采样训练条件流匹配，推理用欧拉法 + CFG（约 $2.0$）生成连续块 |

#### 3. Seed-TTS-Eval 同口径定量对照（遵循八要素与评测红线）

按照全书评测八要素口径，下表汇总 **Seed-TTS-Eval** 上连续潜空间旗舰与离散/非自回归基线的已核验公开数据（完整协议见[第 15 章 §15.4](15_evaluation-benchmarks-selection.md#sec-15-4)与 [`HB-06 §2.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）。英文 WER 由 `Whisper-large-v3` 评估，中文 CER 由 `Paraformer-zh` 评估，`SIM-o` 为微调 `WavLM-large` 相对原始提示的余弦相似度：

| 模型（参数与架构范式） | `test-en` WER (%) $\downarrow$ / `SIM-o` $\uparrow$ | `test-zh` CER (%) $\downarrow$ / `SIM-o` $\uparrow$ | `test-hard` CER (%) $\downarrow$ | 一手出处 |
|---|---|---|---|---|
| **真人参考（Ground Truth）** | $2.14$ / $0.734$ | $1.26$ / $0.755$ | — | Seed-TTS-Eval 官方基线 |
| **VoxCPM2**（开源 2.0B · 48 kHz 连续非对称 VAE + LocDiT） | $1.84$ / **$0.753$** | $0.97$ / **$0.795$** | $8.13$ | OpenBMB 官方报告 |
| **VibeVoice-1.5B**（开源 1.5B · 7.5 Hz $\sigma$-VAE + NTD） | $3.04$ / $0.689$ | $1.16$ / $0.744$ | — | VibeVoice 报告（`2508.19205`） |
| **Qwen3-TTS-12Hz-1.7B**（开源 1.7B · 12.5 Hz 双轨多码本） | **$1.24$** / 另见跨语表 | $0.77$ / 另见跨语表 | — | `arXiv:2601.15621` 表 5 |
| **CosyVoice 3-1.5B RL**（开源 1.5B · 离散 FSQ + 流匹配 RL） | **$1.45$** / $0.695$ | **$0.71$** / $0.775$ | **$5.66$** | `2505.17589` 表 4（1.5B RL）；`2601.15621` 表 5 复列 WER |
| **F5-TTS**（开源 0.3B · 非自回归 OT-CFM DiT） | $1.83$ / $0.647$ | $1.56$ / $0.741$ | $8.67$ | `2601.15621` 表 5 / ModelScope |

> **跨报告归一化口径说明**：表中跨报告数据来自不同开源仓库在略有差异的 ASR 文本归一化脚本下的评测口径（详见[第 15 章 §15.3](15_evaluation-benchmarks-selection.md#sec-15-3)文本归一化陷阱）；此外，表内客观 `WER/SIM-o` 属于代理指标，不能直接等同于真人盲听自然度，且 VibeVoice 的核心优势在于长达 **90 分钟多人对话连贯性**而非单短句打榜。从中仍可清晰看出：无 Tokenizer 连续方案 **VoxCPM2** 在中英 `SIM-o`（$0.795 / 0.753$）上全面追平乃至反超真人参考基准，同时原生输出 $48\ \mathrm{kHz}$ 音频，验证了取消离散 VQ 后音色保真度的结构红利。

<a name="sec-17-2-5"></a>

### 17.2.5 连续潜空间路线的失效边界

> **本节失效边界**：无 Tokenizer 连续潜空间模型存在三条硬边界：第一，若未配置足够宽的 $\sigma$-VAE 训练噪声裕度（或块级扩散重锚定），开环自回归长度一旦超过数分钟，连续暴露偏差会令输出跌出解码器流形并爆发金属畸变；第二，将极高帧率（如 $25\ \mathrm{Hz}$）直接配多步 CFG 扩散头（$> 10$ NFE/帧）时，端侧 CPU 难以维持 $\mathrm{RTF} < 1$，必须借助块打包（如 VoxCPM2 $6.25\ \mathrm{Hz}$）或单步 LSD 蒸馏（如 CALM / Pocket-TTS）；第三，非对称 $16\ \mathrm{kHz}\to 48\ \mathrm{kHz}$ 超分本质是生成式先验补全，对训练分布外的高频乐器泛音或特殊声学指纹无法保证物理保真还原。

---

<a name="sec-17-3"></a>

## 17.3 吸收掩码离散扩散音频与全模态模型及 VRPO 偏好对齐（DIFFA-2、LLaDA-TTS、Omni-Diffusion、VRPO）

如果说 §17.2 打破的是“离散 token”前提，本节要打破的则是“严格从左到右自回归”前提。在语音理解、长句并行合成与局部音频编辑中，声学信号天生具有双向依赖——句尾语调牵动句首重音，句中换词需同时贴合左右两端的协同发音过渡。

**吸收掩码离散扩散模型（MDM / dLLM）**以双向 Transformer 为主干，把生成重构为从全 `[MASK]` 画布出发的多步并行解蔽，并迅速落地至音频理解（**DIFFA / DIFFA-2**）、语音合成与编辑（**LLaDA-TTS**）及图文音统一全模态（**Omni-Diffusion**）。

<a name="sec-17-3-1"></a>

### 17.3.1 吸收态 `[MASK]` 前向加噪、余弦调度与并行置信度重掩码

#### 1. 物理与信息论直觉：像拼图一样“先填最确定的 token，再逐步细化”

自回归模型写一句话或吐一段语音，必须像打字机一样从第 1 格严格敲到第 $L$ 格——即使第 1 格很模糊而第 50 格非常明确，也必须硬着头皮先猜第 1 格，错一步则步步歪。吸收掩码离散扩散则更像拼图：前向过程在连续扩散时间 $\tau_{\mathrm{mask}} \in [0, 1]$ 上把干净 token 随机涂黑为吸收态 $[\mathrm{M}]$（一旦涂黑便不再变回原词，直到 $\tau_{\mathrm{mask}} = 1$ 全序列变为掩码）；反向推理时，双向注意力一次性扫视全序列，优先揭开**置信度最高（或香农熵最低）**的骨干 token，把尚未拿准的过渡帧重新涂回掩码，在下一轮借着刚揭开的左右邻居把模糊处填得严丝合缝。

![图133 吸收态离散扩散三阶演进：① DIFFA-2 全句并行解蔽（噪声时间 τ: 1→0 与序列位 y_1..y_6）与 VRPO 对偶采样；② LLaDA-TTS 冻结左右语境原位填空；③ 块扩散块间因果 KV 缓存与块内双向去噪](../figures/fig133_concept_discrete_diffusion_diffa.png)

读**图 133** 请自上而下按 **`① → ② → ③`** 三阶演进主线把握离散扩散如何一步步走向实用：

1. **先看顶层 `①`（全句并行解蔽 + VRPO）**：音频经双路适配器送入双向 LLaDA 主干；中央网格严格区分纵轴**噪声时间 $\tau_{\mathrm{mask}}: 1.0 \to 0.6 \to 0.2 \to 0.0$** 与横轴**序列位 $y_1 \dots y_6$**，展示高置信位一旦解蔽即被锁定；最右侧 VRPO 用**对偶采样**估算 $\widehat{\Delta\mathrm{ELBO}}$ 并回传低方差梯度。
2. **再看中层 `②`（冻结左右语境原位填空）**：把`“明天上午会议改为”`与`“在三号会议室举行”`两侧冻结，仅对中段 4 个 `[M]` 做双向并行解蔽，一口气填出`“下午三点准时开始”`，天然承接左右音色与韵律（单向自回归模型无法看见右侧韵律）。
3. **最后看底层 `③`（块扩散流式化）**：左侧 $3\times 3$ 注意力矩阵把块间设为因果 `KV`（右上角 $-\infty$ 禁止偷看未来块 $B_3$）、块内保留 `双向`；块 $B_1$ 解蔽完立即写入 KV 缓存并流式吐音，从而把首包延迟压至单块时长。

#### 2. 极小手算玩具例：时间方向预警、前向留存概率与 ELBO 权重

> **⚠️ 扩散时间轴方向提醒（避免与 §17.2.3 混淆）**
>
> - **§17.2.3 连续流匹配（OT-CFM / LSD）**：$\tau = 0$ 是纯噪声，$\tau = 1$ 是干净数据，推理沿 $\tau: 0 \to 1$ 前进；而前文 §17.2.2 式 `(17-7)` 的 DDPM 扩散头已沿用 $\tau: 0 \to 1$ 加噪惯例。
> - **本节吸收态离散扩散（MDLM / LLaDA）**：记前向掩码时间 $\tau_{\mathrm{mask}} = 1 - \tau \in [0, 1]$，$\tau_{\mathrm{mask}} = 0$ 是洁净 token，$\tau_{\mathrm{mask}} = 1$ 是全掩码态 $[\mathrm{M}]$，留存概率 $\bar{\alpha}_{\tau_{\mathrm{mask}}}$ 从 $1$ 单调降至 $0$；**反向生成推理沿 $\tau_{\mathrm{mask}}: 1.0 \to 0.0$ 推进**，与[附录 A §21.4.3](21_appendix-symbols-math.md#sec-21-4-3)、[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)及图 133 完全一致。

遵循全书符号规范 `N1–N2`：连续扩散时间一律记为 $\tau_{\mathrm{mask}} \in (0, 1]$，序列位置记为 $i \in \{1, \dots, L\}$（图中输出 token 记为 $y_1, \dots, y_6$），避免与离散帧步 $t$ 混淆。下面对比两种常用调度：

1. **线性调度**：$\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$，导数 $\bar{\alpha}'_{\tau_{\mathrm{mask}}} = -1$。在 $\tau_{\mathrm{mask}} = 0.25$ 处，掩码率为 $1 - \bar{\alpha}_{0.25} = 0.25$，连续时间 ELBO 权重 $w(\tau_{\mathrm{mask}}) = -\bar{\alpha}'_{\tau_{\mathrm{mask}}} / (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}) = 1 / 0.25 = 4.0$。
2. **余弦调度**：$\bar{\alpha}_{\tau_{\mathrm{mask}}} = \cos\!\bigl(\frac{\pi}{2}\tau_{\mathrm{mask}}\bigr)$，导数 $\bar{\alpha}'_{\tau_{\mathrm{mask}}} = -\frac{\pi}{2}\sin\!\bigl(\frac{\pi}{2}\tau_{\mathrm{mask}}\bigr)$。在 $\tau_{\mathrm{mask}} = 0.25$ 处，留存率高达 $\cos(\pi/8) \approx 0.9239$，掩码率仅 $0.0761$，权重 $w(0.25) \approx 7.8969$；在 $\tau_{\mathrm{mask}} = 0.50$ 处，掩码率仅 $1 - \frac{\sqrt{2}}{2} \approx 0.2929$。可见余弦调度在低噪声段（$\tau_{\mathrm{mask}}$ 较小）保留了更细腻的局部声学细化预算，避免了线性调度在收尾阶段过早耗尽解蔽步数（对应实验 `E17-08`）。

#### 3. 零跳步数学推导：吸收态前向核、连续时间 ELBO 与并行置信度重掩码

设干净离散 token 序列为 $\mathbf{x}_0 = (x_{0,1}, \dots, x_{0,L}) \in \mathcal{V}^L$，扩充吸收掩码态 $[\mathrm{M}]$ 得到词表 $\mathcal{V}_{\mathrm{M}} = \mathcal{V} \cup \{[\mathrm{M}]\}$。

**独立坐标吸收态马尔可夫前向核**。从连续时间马尔可夫链出发，定义单坐标吸收速率生成元 $\mathbf{Q}_{\tau_{\mathrm{mask}}} = \sigma(\tau_{\mathrm{mask}})\mathbf{Q}_{\mathrm{abs}}$，其中 $\mathbf{Q}_{\mathrm{abs}} = \mathbf{1}\mathbf{e}_{[\mathrm{M}]}^\top - \mathbf{I}$ 满足负幂等关系 $\mathbf{Q}_{\mathrm{abs}}^2 = -\mathbf{Q}_{\mathrm{abs}}$，故 $k \ge 1$ 时有 $\mathbf{Q}_{\mathrm{abs}}^k = (-1)^{k-1}\mathbf{Q}_{\mathrm{abs}}$。

令累积噪声积分 $\bar{\sigma}(\tau_{\mathrm{mask}}) = \int_0^{\tau_{\mathrm{mask}}} \sigma(s)\,\mathrm{d}s$ 且 $\bar{\alpha}_{\tau_{\mathrm{mask}}} = e^{-\bar{\sigma}(\tau_{\mathrm{mask}})}$，矩阵指数闭合为 $\mathbf{P}_{0\to\tau_{\mathrm{mask}}} = \exp(\bar{\sigma}(\tau_{\mathrm{mask}})\mathbf{Q}_{\mathrm{abs}}) = \bar{\alpha}_{\tau_{\mathrm{mask}}}\mathbf{I} + (1-\bar{\alpha}_{\tau_{\mathrm{mask}}})\mathbf{1}\mathbf{e}_{[\mathrm{M}]}^\top$。

代入吸收态单位向量可见 $\mathbf{e}_{[\mathrm{M}]}^\top\mathbf{P}_{0\to\tau_{\mathrm{mask}}} = \mathbf{e}_{[\mathrm{M}]}^\top$，这确认 $[\mathrm{M}]$ 是吸收不动点，并零近似导出前向边缘分布：

$$q(\mathbf{x}_{\tau_{\mathrm{mask}}} \mid \mathbf{x}_0) = \prod_{i=1}^{L} q(x_{\tau_{\mathrm{mask}},i} \mid x_{0,i}), \qquad q(x_{\tau_{\mathrm{mask}},i} \mid x_{0,i}) = \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\delta_{x_{\tau_{\mathrm{mask}},i},\, x_{0,i}} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\delta_{x_{\tau_{\mathrm{mask}},i},\, [\mathrm{M}]} \tag{17-13}$$

**条件连续时间负 ELBO 目标（完整证明见[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)）**。给定不加掩码的多模态提示 $\mathbf{p}_0$（如音频特征或文本指令）与目标响应 $\mathbf{r}_0 \in \mathcal{V}^{L'}$，仅对 $\mathbf{r}_0$ 按式 `(17-13)` 加噪得 $\mathbf{r}_{\tau_{\mathrm{mask}}}$。由 **MDLM**（Sahoo 等，NeurIPS 2024，`arXiv:2406.07524`，Apache-2.0）系统化简的 Rao-Blackwellized 连续时间吸收态变分下界收敛为简洁的**加权掩码交叉熵**：

$$\mathcal{L}_{\mathrm{MDM}}(\theta) = -\mathbb{E}_{\tau_{\mathrm{mask}} \sim \mathcal{U}(0,1],\, (\mathbf{p}_0, \mathbf{r}_0),\, \mathbf{r}_{\tau_{\mathrm{mask}}} \sim q(\cdot \mid \mathbf{r}_0)}\!\left[\frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\sum_{i=1}^{L'} \mathbb{I}\!\bigl[r_{\tau_{\mathrm{mask}},i} = [\mathrm{M}]\bigr]\,\ln p_\theta\!\bigl(r_{0,i} \mid \mathbf{p}_0, \mathbf{r}_{\tau_{\mathrm{mask}}}\bigr)\right] \tag{17-14}$$

**退化极限与权重直觉**：怎样直观理解式 `(17-14)` 前面的权重 $w(\tau_{\mathrm{mask}}) = -\bar{\alpha}'_{\tau_{\mathrm{mask}}} / (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})$？它正是统计学里的**解蔽失效率（Unmasking Hazard Rate）**：分子 $-\bar{\alpha}'_{\tau_{\mathrm{mask}}}$ 是当前瞬间新揭开的 token 速率，分母 $1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}$ 是此刻仍被盖住的掩码比例。

代入线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$，权重化简为 $1/\tau_{\mathrm{mask}}$——这正是开源 8B 基座 **LLaDA**（Nie 等，`arXiv:2502.09992`，MIT）以及 DIFFA-2 与 LLaDA-TTS 的核心公式。随机掩码下期望被盖住的 token 数正比于 $\tau_{\mathrm{mask}}$，乘以 $1/\tau_{\mathrm{mask}}$ 恰好抵消掩码个数缩放，使每个噪声时间段对似然界的贡献严格平衡（§17.4.1 将证明该界零间隙）。

**反向并行解蔽与置信度/负熵重掩码（ReMDM，`arXiv:2503.00307`）**。推理从全掩码目标 $\mathbf{x}_1 = ([\mathrm{M}], \dots, [\mathrm{M}])$ 出发，划分 $S$ 个离散退火步 $1 = \tau_{\mathrm{mask},0} > \tau_{\mathrm{mask},1} > \dots > \tau_{\mathrm{mask},S} = 0$；Wang 等人提出的 **ReMDM** 进一步允许对已解蔽但低置信的 token 执行迭代重掩码纠错，解锁推理期算力扩展（Inference-Time Scaling）。

在第 $s$ 步从 $\tau_{\mathrm{src}} = \tau_{\mathrm{mask},s-1}$ 推进至 $\tau_{\mathrm{dst}} = \tau_{\mathrm{mask},s}$ 时，双向 Transformer 仅做 **1 次前向**即可并行输出全部当前掩码集合 $\mathcal{M}_s = \{i : x_{\tau_{\mathrm{src}}, i} = [\mathrm{M}]\}$ 的后验分布 $p_\theta(\cdot \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{src}}})$：

1. 对所有 $i \in \mathcal{M}_s$，以温度 $T_{\mathrm{temp}}$（或核采样 top-$p$）采样候选 token $\hat{x}_i \sim p_\theta(\cdot \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{src}}})$；
2. 按**最大置信度** $c_i = p_\theta(\hat{x}_i \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{src}}})$ 或**负香农熵**（Omni-Diffusion 方案）为每个掩码位打分：

    $$H_i = -\sum_{v \in \mathcal{V}} p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{src}}})\ln p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{src}}}), \qquad \mathrm{Score}_i^{\mathrm{ent}} = -H_i \tag{17-15}$$

3. 依据调度目标剩余掩码数 $\lfloor L' (1 - \bar{\alpha}_{\tau_{\mathrm{dst}}}) \rfloor$，仅保留得分最高的 $K_s$ 个位置写入 $\hat{x}_i$，其余低置信度位置继续保持（或在 ReMDM 中重新置回）$[\mathrm{M}]$，留待下一步在更完整双向上下文中重新预测。

为什么步数过少会触发严重语音毛刺？我们直接把**图 133 顶层 `①`** 的 6 个 token 位 $y_1 \dots y_6$ 拿来做一次 **3 步解蔽全流程走查**（对应 $\tau_{\mathrm{mask}}: 1.0 \to 0.6 \to 0.2 \to 0.0$）：

| 推理轮次与噪声时间 $\tau_{\mathrm{mask}}$ | 当前 6 位序列状态 | 双向主干预测各掩码位最高置信度 | 本轮动作（锁定最高置信位） |
|---|---|---|---|
| **初始**（$\tau_{\mathrm{mask}} = 1.0$） | `[ [M], [M], [M], [M], [M], [M] ]` | — | 全画布涂黑，尚未落子 |
| **第 1 步**（$\tau_{\mathrm{mask}} \to 0.6$） | `[ [M], y_2, [M], [M], y_5, [M] ]` | `[0.42, 0.91*, 0.55, 0.38, 0.88*, 0.49]` | 优先锁定高把握的 $y_2, y_5$ 作双向锚点 |
| **第 2 步**（$\tau_{\mathrm{mask}} \to 0.2$） | `[ y_1, y_2, y_3, [M], y_5, y_6 ]` | `[0.89*, –, 0.84*, 0.61, –, 0.86*]` | 看见 $y_2, y_5$ 后，邻位 $y_1, y_3, y_6$ 置信度暴涨并锁定 |
| **第 3 步**（$\tau_{\mathrm{mask}} \to 0.0$） | `[ y_1, y_2, y_3, y_4, y_5, y_6 ]` | `[–, –, –, 0.96*, –, –]` | 左右语境齐备，补全最难衔接位 $y_4$ 收官 |

对照上表一眼就能明白症结所在：同一轮中并行解蔽的所有 token 彼此**条件独立采样**。若强行压缩到 $S = 1$ 步，位置 1、3、4、6 只能在看不见 $y_2, y_5$ 的情况下凭 $38\%\text{–}55\%$ 的低置信盲猜，极易拼出不合法的共振峰跳变与音节断裂。

从信息论看，同时解蔽位置子集 $\mathcal{U}$ 相当于用边缘积 $\prod_{i\in \mathcal{U}} p(x_i \mid \mathbf{x}_{\bar{\mathcal{U}}})$ 近似真实联合分布 $p(\mathbf{x}_{\mathcal{U}} \mid \mathbf{x}_{\bar{\mathcal{U}}})$。

这一近似产生的精确 KL 误差恰为条件总相关 $D_{\mathrm{KL}}\bigl(p(\mathbf{x}_{\mathcal{U}} \mid \mathbf{x}_{\bar{\mathcal{U}}}) \,\|\, \prod_{i\in \mathcal{U}} p(x_i \mid \mathbf{x}_{\bar{\mathcal{U}}})\bigr) = \sum_{i\in \mathcal{U}} H(X_i \mid \mathbf{x}_{\bar{\mathcal{U}}}) - H(\mathbf{x}_{\mathcal{U}} \mid \mathbf{x}_{\bar{\mathcal{U}}})$。

对任意成对位置 $i, j \in \mathcal{U}$，条件互信息满足上界 $I(X_i; X_j \mid \mathbf{x}_{\bar{\mathcal{U}}}) \le \min\bigl(H(X_i \mid \mathbf{x}_{\bar{\mathcal{U}}}), H(X_j \mid \mathbf{x}_{\bar{\mathcal{U}}})\bigr)$。优先锁定低熵高置信位（$H(X_i \mid \mathbf{x}_{\bar{\mathcal{U}}}) \approx 0$）能直接压制并行耦合失配，把强耦合的高熵韵律位留给后续轮次。

实验 `E17-09` 在 64 帧局部耦合序列上给出清晰的步数相变：置信度解蔽准确率随 $S$ 从 `47.79%`（$S=1$）、`72.40%`（$S=2$）跃升至 `99.09%`（$S=4$）、`99.61%`（$S=8$）与 `100.00%`（$S=16$）。同等 8 步下，置信度（`99.61%`）与负熵（`85.03%`）均大幅领先随机解蔽（`69.01%`）。

![图73 吸收掩码离散扩散步数相变与调度剖面：左图对比 1～16 步置信度、负熵与随机解蔽准确率（置信度 4 步即达 99.1%），右图对比线性与余弦留存概率及 ELBO 权重剖面](../figures/fig73_ch15_masked_diffusion_steps.png)

读**图 73** 请按 `(a) → (b)` 三步把握并行解蔽的步数门槛与调度设计：

1. **比较左图 (a) 的同一步数。** 沿用 `E17-09` 的 64 帧序列，取 12 个种子的平均 token 准确率。四步时，置信度优先为 `99.09%`，负熵优先为 `72.40%`，随机解蔽为 `67.06%`。八步时三者依次为 `99.61%`、`85.03%` 和 `69.01%`。下方试听采用另一条五元音序列。
2. **再看右图 `(b)` 的阅读方向提示**：横轴 $\tau_{\mathrm{mask}}$ 从左到右画的是前向加噪 `0.0 → 1.0`（洁净到全掩码），因此**反向生成推理时请从右往左看（$\tau_{\mathrm{mask}}: 1.0 \to 0.0$）**；左侧青蓝纵轴画留存率 $\bar{\alpha}(\tau_{\mathrm{mask}})$，右侧棕红纵轴画 ELBO 权重 $w(\tau_{\mathrm{mask}})$。
3. **聚焦最左绿色阴影带（$\tau_{\mathrm{mask}} < 0.25$ 低噪声收尾区）**：余弦留存曲线（绿实线）在此段比线性（蓝虚线）更平缓、ELBO 权重（红点划线）抬得更高，把更多精修步数留给最后的声学细节打磨。

> **🎧 即学即听 16-C：亲耳分辨“2 步并行拼缝毛刺 vs. 8 步迭代平滑精修”（共享增益 `1.3255`）**
>
> 两段音频均由同一 12 簇余弦置信度离散扩散器解码，仅将并行步数从 $S=2$ 增至 $S=8$：
>
> | 试听音频 | 关键时间戳与听觉定位 | token / 转移准确率 | 对数梅尔 RMSE | 核心物理 takeaway |
> |---|---|---:|---:|---|
> | [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav) | 重点听 **`0.58–2.02 s`** 中间三音节 `/i/-/e/-/u/` 的突兀切音与跳帧毛刺 | `56.25%` / `42.86%` | $1.2671$ | $S=2$ 条件独立盲猜过多，邻帧来不及看彼此结果就硬落子 |
> | [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav) | 同段 **`0.58–2.02 s`** 听音节过渡，再对照 16-B 的 `sigma_vae_stable` | **`100%`** / **`100%`** | $0.7307$ | 本例词表下，八步解蔽的残差为 `0.7307`，连续 $\sigma$-VAE 算例的残差为 `0.6136` |

<a name="sec-17-3-2"></a>

### 17.3.2 块扩散流式 KV 缓存与三大旗舰：DIFFA-2、LLaDA-TTS 与 Omni-Diffusion

#### 1. 块扩散（Block Diffusion）：打破全序列扩散的流式延迟僵局

标准全序列离散扩散面临两道生产死穴：第一，所有 $L$ 个位置都参与双向自注意力，每一步都会改动上下文，导致常规自回归的 **KV 缓存完全失效**，总注意力计算量高达 $S_{\mathrm{full}}(L_p + L)^2$；第二，必须等整句全部 $S_{\mathrm{full}}$ 步解蔽完毕才能吐出第 1 帧可播放音频，导致首包音频延迟（TTFA）等于整句生成时长，且无法支持开放式不定长流式输出。

**块扩散（Block Diffusion / BD3-LM**，`arXiv:2503.09573`）由 Arriola 等人于 ICLR 2025 提出（Apache-2.0），在自回归与全序列扩散之间切出一条黄金折中：将目标序列切分为连续定长块 $\mathrm{Blk}_1, \dots, \mathrm{Blk}_{N_b}$，每块宽 $B_{\mathrm{blk}}$ 个 token。

**块间采用严格因果注意力**，已解蔽的历史块 $\mathrm{Blk}_{<b}$ 像自回归一样永久冻结于 KV 缓存；**当前活跃块 $\mathrm{Blk}_b$ 内部保持双向注意力**，并行执行 $S_{\mathrm{blk}}$ 步解蔽，首块一旦定稿立即送入流式声码器出声。

对比三种架构的总注意力计算对数（记提示长为 $L_p$，生成总长为 $L = N_b B_{\mathrm{blk}}$）：

$$\begin{aligned}
\mathcal{C}_{\mathrm{full}} &= S_{\mathrm{full}}\,(L_p + L)^2, \\
\mathcal{C}_{\mathrm{block}} &= \sum_{b=0}^{N_b - 1} S_{\mathrm{blk}}\,B_{\mathrm{blk}}\,\bigl(L_p + (b + 1)B_{\mathrm{blk}}\bigr), \\
\mathcal{C}_{\mathrm{AR}} &= \sum_{t=0}^{L - 1} \bigl(L_p + t + 1\bigr)
\end{aligned} \tag{17-16}$$

**双极限自检与 3 行算术验算（实验 `E17-11`）**：令 $B_{\mathrm{blk}} = 1$、$S_{\mathrm{blk}} = 1$，式 `(17-16)` 的 $\mathcal{C}_{\mathrm{block}}$ 精确退化为纯自回归 $\mathcal{C}_{\mathrm{AR}}$（误差 `0.0`）；令 $B_{\mathrm{blk}} = L$、$S_{\mathrm{blk}} = S_{\mathrm{full}}$ 且 $L_p = 0$，它又精确退化为全序列扩散 $\mathcal{C}_{\mathrm{full}}$（误差 `0.0`）。

把具体参数 $L_p = 32$、$L = 128$（$12.5\ \mathrm{Hz}$ 约 $10.24\ \mathrm{s}$）、$B_{\mathrm{blk}} = 16$（共 $N_b = 8$ 块，每块 $1.28\ \mathrm{s}$）、$S_{\mathrm{blk}} = 4$ 与全序列 $S_{\mathrm{full}} = 32$ 直接代入式 `(17-16)`：

$$\begin{aligned}
\mathcal{C}_{\mathrm{full}} &= 32 \times (32 + 128)^2 = \mathbf{819{,}200}, \\
\mathcal{C}_{\mathrm{block}}^{(b=0)} &= 4 \times 16 \times (32 + 16) = \mathbf{3{,}072}, \\
\mathcal{C}_{\mathrm{block}} &= 64 \times \sum_{b=0}^{7}(48 + 16b) = 64 \times 832 = \mathbf{53{,}248} \implies \frac{819{,}200}{53{,}248} = \mathbf{15.38\times}
\end{aligned}$$

全序列扩散必须跑完全部 $819{,}200$ 次注意力配对才吐第 1 帧，而块扩散仅算完首块 $3{,}072$ 对便立刻流式发声！正是凭借这 $266\times$ 的首块算力缩减，块扩散在该 $10.24\ \mathrm{s}$ 任务上把 TTFA 从 **`455.68 ms`** 压至 **`17.23 ms`**（加速 **`26.45×`**，30 s 长句加速 **`130×`**），总注意力计算量同步削减 **`15.38×`**。

![图167 自回归 AR、全序列离散扩散（DIFFA-2）与块扩散（式 17-16）的 8x8 注意力掩码、KV 缓存复用与首响延迟对比](../figures/fig167_concept_block_diffusion_kv_masks.png)

图 167 从 $8\times 8$ 注意力掩码几何直观对照三条路线：左栏 `(a)` 传统自回归受严格下三角因果掩码约束、支持全量 KV 复用但逐点串行；中栏 `(b)` 全序列离散扩散采用全双向掩码，每步重算所有键值对、无法缓存并拖慢首响；右栏 `(c)` 块扩散采用分块阶梯掩码——块间单向因果复用已固化历史 KV、块内并行双向去噪，兼顾低首响与多步并行加速。

#### 2. 三大离散扩散旗舰架构剖析

1. **DIFFA（`arXiv:2507.18452`）与 DIFFA-2（`arXiv:2601.23161`）——离散扩散通用音频理解**：
   - **两代编码器**。初代 DIFFA 冻结 Whisper-small 和 LLaDA-8B-Instruct。DIFFA-2 换用冻结的 Whisper-Large-V3 编码器。
   - **双适配器解耦设计**：一支*语义适配器*投影 Whisper 顶层特征以对齐语音识别与词义；另一支*声学适配器*利用 Q-Former 查询向量从 Whisper 中间层抽取副语言、情感与环境声线索，克服纯 ASR 编码器抑制非言语声学的老毛病。
   - **训练阶段**。初代 DIFFA 先用 ASR 训练语义适配器，再用合成指令数据联训双适配器。DIFFA-2 在这两类对齐之后增加两步。第三阶段按式 `(17-14)` 用 LoRA 做监督微调，第四阶段用 **VRPO** 做偏好对齐（见 §17.3.3）。
2. **LLaDA-TTS（`arXiv:2603.26364`，BRVoice）——固定步数并行合成与零样本词级语音编辑**：
   - **AR 到 dLLM 无缝迁移**：直接以自回归 **CosyVoice 3（`Qwen2-0.5B`）** 权重初始化，工作于 $25\ \mathrm{Hz}$ 单码本 FSQ 语音 token（$3^8 = 6{,}561$ 词表），把下三角因果掩码替换为全双向自注意力（仅掩蔽填充位），大幅降低从零预训练成本。
   - **固定 $S = 64$ 步解耦时长与延迟**：无论合成 3 秒短句还是 15 秒长句，均在固定 $64$ 步并行解蔽内经线性调度、温度核采样与 top-$K$ 置信度选择收束，再送入 CosyVoice 声码器还原 $24\ \mathrm{kHz}$ 波形。
   - **原生零样本词级语音编辑（插、删、替零重训）**：研究发现特定内部注意力头（如 `L16-H2` 与 `L11-H5`）精确承载了文本词与语音 token 的跨模态对齐。执行编辑时，系统先借这些对齐头定位目标词的语音 token 跨度，再向外各扩展一段**协同发音边界裕量**——替换任务两侧各扩 **$C = 5$ 个 token**，插入与删除任务各扩 **$\Delta L_{\mathrm{edit}} = 3$ 个 token**——随后冻结区间外全部声学 token，仅对带裕量的掩码区间跑常规双向解蔽，实现零接缝原位换词。实验 `E17-10` 复现了 $[40, 52)$ 词跨度配 $C=5$ 裕量（共 $22$ 个掩码 token）的编辑流程，外部改动数严格为 **`0`**，区间填充准确率达 **`100%`**。
3. **Omni-Diffusion（`arXiv:2603.06577`）——首个统一图文音多模态离散扩散全模态模型**：
   - 以 **Dream-7B-Instruct** 双向 dLLM 为共享底座，统一接管文本 BPE、视觉 **MAGViT-v2** 离散 token，以及语音理解 **SenseVoiceSmall** 与语音生成 **GLM-4-Voice** 离散 token，成为首个完全无自回归解码器的任意到任意（Any-to-Any）离散扩散全模态模型。
   - **尾部填充位的掩码比例**。为减少对填充符 `[PAD]` 的过拟合，训练时将尾部填充位的掩码比例乘以 $\gamma=0.6$，使这些位置较少成为预测目标。
   - **位置惩罚**。图像生成初期，论文把末尾 $N^T=L-100$ 个位置的 logits 乘以随索引递减的因子，最小值为 0.5，以减少重复图案。口语对话另用特殊 token 的预填来安排文本和语音。为单独观察尾部解蔽顺序，下面的教学算例按零基索引 $i$ 直接从负熵分数中减去位置项，取 $\gamma_p=0.5$。

$$\mathrm{Score}_i^{\mathrm{omni}} = -H_i - \mathbb{I}\!\bigl[i \ge 100\bigr]\,\gamma_p\,\frac{i}{L}, \qquad i \in \{0, \dots, L - 1\} \tag{17-17}$$

在 `E17-10` 的教学序列 $L=140$ 中，末尾 40 个 token 的平均解蔽轮次从无惩罚时的 **`4.725`** 移到 $\gamma_p=0.5$ 时的 **`7.900`**。该实验只测顺序变化。

**Whisper-LLaDA**（Wang 等，`arXiv:2509.16622`）研究音频条件下的掩码扩散识别与转写精炼。Google DeepMind 的 **DiffusionGemma**（`arXiv:2608.00146`）采用总参 25.2B、激活 3.8B 的 MoE 主干，原模型在单张 H100 上平均每秒生成约 1,500 个文本 token。Khurdula 等（`arXiv:2607.13013`）冻结这一主干并适配语音识别（`diffusion-gemma-asr-small`），其扩散过程使用均匀随机 token 替换。

为便于横向查阅，下表收束本章归口的七大范式 F 代表系统规格总账（所有参数均经一手论文核验）：

| 系统名称与 arXiv | 采样率与帧率 | 声学潜空间 / token 表征 | 序列主干架构 | 生成 / 解码机制 | 训练与对齐机制 |
|---|---|---|---|---|---|
| **MELLE**（`2407.08551`） | 16/24 kHz 梅尔帧率 | 连续梅尔谱帧（零 VQ） | 因果自回归 Transformer | 对角高斯变分采样头 + PostNet + 声码器 | 回归 + KL + **频谱通量损失** |
| **CALM / Pocket-TTS**（`2509.06926`） | 24 kHz → **12.5 Hz** 语音 / 25 Hz 音乐 | 连续 Mimi-VAE（$\mathbb{R}^{32}$ / $\mathbb{R}^{128}$） | 因果 Transformer（Pocket-TTS 约 100M） | **1 步 MLP 流映射头（LSD）** | **拉格朗日自蒸馏（LSD）** + 潜 CFG |
| **VibeVoice**（`2508.19205`） | 24 kHz → **7.5 Hz**（$3{,}200\times$） | 双路连续 **$\sigma$-VAE** + 语义编码器（$\mathbb{R}^{64}$） | Qwen2.5（1.5B / 7B，64k $\approx 90\ \mathrm{min}$） | 4 层 **Next-Token Diffusion**（123M / 40M） | DDPM / DPM-Solver + CFG |
| **VoxCPM2**（`2606.06928`） | **16 kHz 入 / 48 kHz 出**；25 Hz → 6.25 Hz | **非对称 AudioVAE V2**（$\mathbb{R}^{64}$）+ 512 维 9 级 FSQ | LocEnc → TSLM（28L）→ RALM（8L） | **LocDiT**（12L，$d=1024$）CFM 欧拉 + CFG | 端到端 CFM + FSQ 直通估计 |
| **DIFFA / DIFFA-2**（`2507.18452` / `2601.23161`） | 16 kHz 输入 | Whisper-small / Whisper-Large-V3，语义投影与声学 Q-Former | **LLaDA-8B** 双向掩码模型 | 迭代解蔽输出文本 | 两阶段适配 / 四阶段训练含 **VRPO** |
| **LLaDA-TTS**（`2603.26364`） | 24 kHz → **25 Hz** | CosyVoice 3 单码本 FSQ（$3^8=6{,}561$） | **Qwen2-0.5B** 双向注意力迁移 | 固定 $64$ 步并行解蔽 + CosyVoice 声码器 | 掩码扩散 ELBO + **零样本对齐头编辑** |
| **Omni-Diffusion**（`2603.06577`） | 每秒 12.5 个语音 token | SenseVoiceSmall + GLM-4-Voice + MAGViT-v2 + BPE | **Dream-7B-Instruct** 双向模型 | 负熵排序，图像尾段缩放因子 $\gamma_p\ge 0.5$ | 填充位掩码比例乘以 $\gamma=0.6$ |

<a name="sec-17-3-3"></a>

### 17.3.3 VRPO：离散扩散对偶 ELBO 方差缩减偏好优化

> **跨章分工声明**：[第 12 章 §12.3～§13.3](12_multimodal-sft-and-preference.md#sec-12-3) 已系统建立自回归与流匹配音频模型的强化学习与偏好优化体系（DPO、SimPO、KTO、GRPO、GSPO、DiffRO、MGRD 与 DuplexPO）。离散扩散模型缺乏精确的逐 token 自回归对数似然，无法直接套用标准 DPO；由 **LLaDA 1.5**（Zhu 等，`arXiv:2505.19223`）率先提出并被 **DIFFA-2**（`arXiv:2601.23161`）引入音频对齐的**方差缩减偏好优化（VRPO）**集中在本节剖析，底层连续时间 ELBO 证明见[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)。

#### 1. 物理与统计直觉：为何把含噪 ELBO 塞进 DPO 会既“抖动”又“跑偏”

回忆第 12 章 §12.3 的 DPO 目标：给定音频提示 $\mathbf{x}$ 与偏好对 $(\mathbf{y}_w, \mathbf{y}_l)$（$\mathbf{y}_w$ 胜出、$\mathbf{y}_l$ 落败），DPO 依赖策略相对参考模型的精确对数似然比 $\ln[\pi_\theta(\mathbf{y}\mid\mathbf{x}) / \pi_{\mathrm{ref}}(\mathbf{y}\mid\mathbf{x})]$ 之差。

然而双向离散扩散模型缺乏闭式 $\ln \pi_\theta(\mathbf{y} \mid \mathbf{x})$，只能借随机扩散时间 $\tau_{\mathrm{mask}}$ 与掩码 $\mathbf{m}$ 构造蒙特卡洛 **ELBO 估计量** $\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y})$。

这里潜藏着一个关键统计陷阱：**即便 $\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y})$ 对真实 ELBO 无偏，代入严格凸函数 $f(z) = -\ln\sigma(z) = \ln(1 + e^{-z})$ 后，由琴生不等式必然引发系统性正向偏差**：

$$\mathbb{E}\!\bigl[-\ln\sigma(\beta_{\mathrm{DPO}}\,\hat{\Delta})\bigr] > -\ln\sigma\!\bigl(\beta_{\mathrm{DPO}}\,\mathbb{E}[\hat{\Delta}]\bigr) \tag{17-18}$$

先用两个极简数字验算为何“无偏估计塞进凸损失反而跑偏”：设真实偏好边际 $\Delta = 0$，真损失为 $-\ln\sigma(0) = \ln 2 \approx \mathbf{0.6931}$。若无偏蒙特卡洛估计量以各 $50\%$ 概率抖动到 $+2$ 或 $-2$（均值仍严格为 $0$），实际期望损失却暴涨至：

$$\mathbb{E}[f(\hat{\Delta})] = \frac{1}{2}\bigl[-\ln\sigma(+2) - \ln\sigma(-2)\bigr] = \frac{1}{2}(0.1269 + 2.1269) = \mathbf{1.1269}\quad (+62.6\%\ \mathrm{Jensen\ inflation})$$

对 $f(z) = -\ln\sigma(z)$ 求二阶导有 $f''(z) = \sigma(z)(1 - \sigma(z)) \in (0, \tfrac{1}{4}]$。

对其做二阶泰勒展开，得 $\mathbb{E}[f(\beta_{\mathrm{DPO}}\hat{\Delta})] - f(\beta_{\mathrm{DPO}}\Delta) \approx \frac{1}{2}\beta_{\mathrm{DPO}}^2\sigma(\beta_{\mathrm{DPO}}\Delta)(1-\sigma(\beta_{\mathrm{DPO}}\Delta))\,\mathrm{Var}(\hat{\Delta}) \le \frac{\beta_{\mathrm{DPO}}^2}{8}\mathrm{Var}(\hat{\Delta})$。

因此将方差 $\mathrm{Var}(\hat{\Delta})$ 压低 `5.94×` 时，琴生偏差同步缩减约 `6×`（下文 `E17-13` 中由 `0.02284` 降至 `0.00356`）。在固定前向预算（如 $N_{\mathrm{mc}} = 8$）下，**VRPO** 靠两根支柱斩断方差。

#### 2. 极小手算玩具例：像“跷跷板”一样的对偶采样如何零算力消方差

把 **VRPO 对偶采样（Antithetic Sampling）**想成游乐场里的**跷跷板**：如果每次随机抽样都把木板一端抬高或压低，单点读数就会剧烈晃动；可只要每次同时在对称位置 $(u, 1-u)$（以及互补时间 $(\tau_{\mathrm{mask}}, 1-\tau_{\mathrm{mask}})$）各坐一个人，一端偏高 $+0.3$ 时另一端正好偏低 $-0.3$，两端一平均就把线性斜率带来的抖动完全抵消！

用一行代数验证这个跷跷板效应。设单次估计量随扩散时间线性递减 $X(\tau_{\mathrm{mask}}) = 1 - \tau_{\mathrm{mask}}$（$\tau_{\mathrm{mask}} \sim \mathcal{U}(0, 1]$），单次抽样方差为 $\mathrm{Var}(X) = \frac{1}{12} \approx 0.0833$：

1. **两次独立抽样平均**：$\bar{X}_{\mathrm{iid}} = \frac{1}{2}(X(\tau_{\mathrm{mask},1}) + X(\tau_{\mathrm{mask},2}))$，方差减半为 $\frac{1}{24} \approx 0.0417$。
2. **对偶配对（Antithetic Pairing）**：令 $\tau_{\mathrm{mask},2} = 1 - \tau_{\mathrm{mask},1}$，构造 $\tilde{X}_{\mathrm{anti}} = \frac{1}{2}(X(\tau_{\mathrm{mask},1}) + X(1 - \tau_{\mathrm{mask},1})) = \frac{1}{2}((1-\tau_{\mathrm{mask},1}) + \tau_{\mathrm{mask},1}) \equiv 0.5$。由于两次抽样完美负相关（$\rho = -1$），组合方差 $\mathrm{Var}(\tilde{X}_{\mathrm{anti}}) = \frac{1}{2}(1 + \rho)\mathrm{Var}(X)$ 直接归 **`0`**。在真实随机掩码扩散 ELBO 中，$\rho$ 虽不至于达到 $-1$，但仍稳落在强负相关区间（如 $\rho \approx -0.48$），零额外算力即可再斩断近半方差。

#### 3. 零跳步数学推导：DPO-ELBO 解析梯度、最优预算分配与对偶估计量

**DPO-ELBO 目标与精确解析梯度**。设第 $k$ 次蒙特卡洛实现抽取扩散时间 $\tau_{\mathrm{mask},k} \in (0, 1]$ 与二值掩码 $m_{k,i} = \mathbb{I}[y_{\tau_{\mathrm{mask},k}, i} = [\mathrm{M}]]$，并记调度权重为 $w(\tau_{\mathrm{mask},k}) = -\bar{\alpha}'_{\tau_{\mathrm{mask},k}} / (1 - \bar{\alpha}_{\tau_{\mathrm{mask},k}})$，则条件 ELBO 估计为：

$$\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}) = \frac{1}{N_{\mathrm{mc}}}\sum_{k=1}^{N_{\mathrm{mc}}} w(\tau_{\mathrm{mask},k})\sum_{i=1}^{L} m_{k,i}\,\ln p_\theta\!\bigl(y_i \mid \mathbf{x}, \mathbf{y}_{\tau_{\mathrm{mask},k}}\bigr) \tag{17-19}$$

记策略与冻结参考模型的 ELBO 净优势差为 $\hat{\Delta}_{\mathrm{ELBO}} = \bigl(\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_w) - \hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_w)\bigr) - \bigl(\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_l) - \hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_l)\bigr)$，则离散扩散的 DPO-ELBO 损失为：

$$\mathcal{L}_{\mathrm{DPO\text{-}E}}(\theta) = -\ln \sigma\!\bigl(\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}}\bigr) = \ln\!\bigl(1 + \exp(-\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}})\bigr) \tag{17-20}$$

下面逐步推导式 `(17-20)` 对策略第 $k$ 次实现、第 $i$ 位、第 $v$ 维词表 logits $u_{k,i,v}^{(w)}$（胜出）与 $u_{k,i,v}^{(l)}$（落败）的精确解析梯度。

利用 $\frac{\mathrm{d}}{\mathrm{d}z}\ln(1 + e^{-z}) = -(1 - \sigma(z))$ 与 $\frac{\partial \ln p_\theta(y_i)}{\partial u_{k,i,v}} = \mathbb{I}[v = y_i] - p_\theta(v)$，链式法则给出：

$$\begin{aligned}
\frac{\partial \mathcal{L}_{\mathrm{DPO\text{-}E}}}{\partial u_{k,i,v}^{(w)}} &= -\frac{\beta_{\mathrm{DPO}}\,\bigl(1 - \sigma(\beta_{\mathrm{DPO}}\hat{\Delta}_{\mathrm{ELBO}})\bigr)}{N_{\mathrm{mc}}}\,w(\tau_{\mathrm{mask},k})\,m_{k,i}^{(w)}\,\Bigl(\mathbb{I}[v = y_{w,i}] - p_\theta(v \mid \mathbf{x}, \mathbf{y}_{w,\tau_{\mathrm{mask},k}})\Bigr), \\
\frac{\partial \mathcal{L}_{\mathrm{DPO\text{-}E}}}{\partial u_{k,i,v}^{(l)}} &= +\frac{\beta_{\mathrm{DPO}}\,\bigl(1 - \sigma(\beta_{\mathrm{DPO}}\hat{\Delta}_{\mathrm{ELBO}})\bigr)}{N_{\mathrm{mc}}}\,w(\tau_{\mathrm{mask},k})\,m_{k,i}^{(l)}\,\Bigl(\mathbb{I}[v = y_{l,i}] - p_\theta(v \mid \mathbf{x}, \mathbf{y}_{l,\tau_{\mathrm{mask},k}})\Bigr)
\end{aligned} \tag{17-21}$$

实验 `E17-12` 用中心差分抽查式 `(17-21)` 胜出分支的三个坐标和落败分支的两个坐标，最大偏差为 `8.79e-11`。

**按时间与掩码拆解方差**。固定等成本前向预算 $N_{\mathrm{mc}}=n_{\tau_{\mathrm{mask}}} n_{\mathrm{mask}}$，各时间独立抽取，各组互相独立，每组掩码在给定时间后条件独立同分布。下面的方差比较要求估计量有有限二阶矩。

考虑一个 token。它被掩盖时，模型为正确答案给出的对数概率恒为 $-\ln 2$。在线性调度下，掩码 $M$ 给定 $\tau_{\mathrm{mask}}$ 后为参数 $\tau_{\mathrm{mask}}$ 的伯努利变量。单次贡献 $-M\ln 2/\tau_{\mathrm{mask}}$ 的条件均值恒为 $-\ln 2$，但条件二阶矩为 $(\ln 2)^2/\tau_{\mathrm{mask}}$。均匀时间若一直取到零附近，积分 $\int_0^1\mathrm{d}\tau_{\mathrm{mask}}/\tau_{\mathrm{mask}}$ 发散。`E17-13` 在 $[0.02,1]$ 上采样，比较基准也使用同一区间。

记条件期望 $\mu(\tau_{\mathrm{mask}}) = \mathbb{E}[Z \mid \tau_{\mathrm{mask}}]$、条件方差 $v(\tau_{\mathrm{mask}}) = \mathrm{Var}(Z \mid \tau_{\mathrm{mask}})$，应用全方差定律展开样本均值 $\bar{Z}_{n_{\tau_{\mathrm{mask}}}, n_{\mathrm{mask}}}$ 的总方差：

$$\mathrm{Var}\!\bigl(\bar{Z}_{n_{\tau_{\mathrm{mask}}}, n_{\mathrm{mask}}}\bigr) = \frac{\mathrm{Var}_{\tau_{\mathrm{mask}}}\bigl(\mu(\tau_{\mathrm{mask}})\bigr)}{n_{\tau_{\mathrm{mask}}}} + \frac{\mathbb{E}_{\tau_{\mathrm{mask}}}\bigl[v(\tau_{\mathrm{mask}})\bigr]}{n_{\tau_{\mathrm{mask}}}\, n_{\mathrm{mask}}} = \frac{\mathrm{Var}_{\tau_{\mathrm{mask}}}\bigl(\mu(\tau_{\mathrm{mask}})\bigr)}{n_{\tau_{\mathrm{mask}}}} + \frac{\mathbb{E}_{\tau_{\mathrm{mask}}}\bigl[v(\tau_{\mathrm{mask}})\bigr]}{N_{\mathrm{mc}}} \tag{17-22}$$

仔细审视式 `(17-22)` 的物理含义：外层 $\mathrm{Var}_{\tau_{\mathrm{mask}}}(\mu(\tau_{\mathrm{mask}}))$ 衡量“抽到轻掩码（简单）还是重掩码（极难）带来的难度跨度”，内层 $\mathbb{E}_{\tau_{\mathrm{mask}}}[v(\tau_{\mathrm{mask}})]$ 衡量“固定掩码比例下随机挑哪几个词被盖住的抖动”。

第二项在固定预算下保持不变。仅当 $\mathrm{Var}_{\tau_{\mathrm{mask}}}(\mu(\tau_{\mathrm{mask}}))>0$ 时，第一项才严格随时间样本数递减，此时每个时间只抽一个掩码是唯一最优分配。若条件均值恒定、条件方差为 1 且预算为 8，所有分配的方差均为 $1/8$。

**VRPO 支柱二——对偶采样（Antithetic Sampling）**。记单次前向的 ELBO 估计量为 $\hat{\mathcal{B}}_1(\mathbf{y}; \tau_{\mathrm{mask}}, \mathbf{u}) \triangleq w(\tau_{\mathrm{mask}})\sum_{i=1}^{L} m_i(\tau_{\mathrm{mask}}, \mathbf{u})\ln p_\theta(y_i \mid \mathbf{x}, \mathbf{y}_{\tau_{\mathrm{mask}}})$。

在 $n_{\mathrm{mask}} = 1$ 基础上，把偶数预算 $N_{\mathrm{mc}}$ 两两配对：抽取 $N_{\mathrm{mc}}/2$ 组扩散时间 $\tau_{\mathrm{mask},k}$ 与均匀随机数 $\mathbf{u}_k$，构造对称对偶搭档 $\tau'_{\mathrm{mask},k} = 1 - \tau_{\mathrm{mask},k}$，截断于 $[\epsilon_{\tau_{\mathrm{mask}}}, 1]$ 时改取 $1 + \epsilon_{\tau_{\mathrm{mask}}} - \tau_{\mathrm{mask},k}$，并与 $\mathbf{u}'_k = \mathbf{1} - \mathbf{u}_k$，并共享给策略与参考模型（同构于[附录 C 式 `(23-22)`](23_appendix-advanced-math.md#sec-23-2-3)）：

$$\begin{aligned}
\tilde{\mathcal{B}}_{\pi_\theta}(\mathbf{y}) &= \frac{1}{N_{\mathrm{mc}}}\sum_{k=1}^{N_{\mathrm{mc}}/2}\Bigl[\hat{\mathcal{B}}_1(\mathbf{y};\, \tau_{\mathrm{mask},k}, \mathbf{u}_k) + \hat{\mathcal{B}}_1(\mathbf{y};\, \tau'_{\mathrm{mask},k}, \mathbf{1}-\mathbf{u}_k)\Bigr], \\
\mathrm{Var}\!\bigl(\tilde{\mathcal{B}}\bigr) &= \frac{1 + \rho}{N_{\mathrm{mc}}}\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_1\bigr) = (1 + \rho)\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_{N_{\mathrm{mc}}}^{\mathrm{iid}}\bigr)
\end{aligned} \tag{17-23}$$

为何同时耦合 $(\tau'_{\mathrm{mask},k}, \mathbf{u}'_k)$ 能稳定拉出强负相关？当 $\tau_{\mathrm{mask},k}$ 较小时掩码少而权重 $w(\tau_{\mathrm{mask},k})$ 高，$\tau'_{\mathrm{mask},k} = 1 + \epsilon_{\tau_{\mathrm{mask}}} - \tau_{\mathrm{mask},k}$ 恰好掩码多而权重 $w(\tau'_{\mathrm{mask},k})$ 低，平衡了调度波动；同时 $\mathbf{u}'_k = \mathbf{1} - \mathbf{u}_k$ 让 $\tau_{\mathrm{mask},k}$ 处被遮住的位置在 $\tau'_{\mathrm{mask},k}$ 处优先保留，实现互补覆盖并驱动 $\rho < 0$。

只有 $\rho<0$ 时，对偶配对才比同预算独立采样更省方差。线性函数的配对方差为零，但 $X(\tau_{\mathrm{mask}})=(\tau_{\mathrm{mask}}-0.5)^2$ 在互补时间完全相同，配对方差反而加倍。实验用 240 次试验估计方差，另抽 400 对估计相关系数，二者存在各自的抽样误差。

实验 `E17-13` 在固定预算 $N_{\mathrm{mc}} = 8$ 上完成三组同预算实测：朴素分配 $1\times 8$ 的 ELBO 优势方差高达 **`3.4186`**、琴生偏差 `22.84×10^-3`；切换至 VRPO 最优分配 $8\times 1$ 后方差骤降至 **`0.9498`**（缩小 `3.60×`）、琴生偏差同步降至 **`8.20×10^-3`**。

叠加 **VRPO 对偶配对**后，实测相关性达 **$\rho = -0.4769$**，总方差进一步压至 **`0.5753`**（累计降噪 **`5.94×`**），琴生偏差骤降至 **`3.56×10^-3`**（误差缩小 **`6.4×`**）。

![图74 离散扩散 VRPO 对偶采样降噪与块扩散流式 TTFA 压缩：左图对比固定 8 次预算下朴素分配、VRPO 最优分配与 VRPO 对偶配对的方差和琴生偏差，右图展示块扩散在 10.24 s 快 26.4×、30 s 快 130× 且恒定破 200 ms 实时线](../figures/fig74_ch15_vrpo_block_diffusion.png)

读**图 74** 请按 `(a) → (b)` 三步拆解离散扩散训练与推理的两大加速杠杆：

1. **先看左图 `(a)` 的三组双色柱（同为 8 次前向预算，越低越优）**：蓝/绿实柱读左轴（ELBO 优势方差），红斜线柱读右轴（琴生偏差 $\times 10^{-3}$）。从朴素 $1\times 8$（`3.419` / `22.84`）改到 VRPO 最优 $8\times 1$（`0.950` / `8.20`），再升级到 **VRPO 对偶配对**（`0.575` / `3.56`，$\rho = -0.477$），零额外算力把方差压低 `5.94×`、琴生偏差压低 `6.4×`。
2. **右图 (b)** 从 2 秒开始。目标音频含 $L$ 帧，帧率为 12.5 Hz。全序列首包预算为 $32[4+0.0004(32+L)^2]$ ms。取 43 帧即 3.44 秒时恰为 200 ms，取 4 秒时已达 214.07 ms。这两个中间时长由公式换算，图中只画离散采样点。
3. **盯紧绿色水平线（块扩散 `17.2 ms`）**：凭借块间因果 KV 缓存，块扩散首包延迟完全不随总时长增长——在 **`10.24 s`** 音频上快 **`26.4×`**，在 **`30 s`** 长音频上快 **`130×`**，恒定稳守 **`200 ms` 实时线**之下，逼近纯因果 AR 基线（`4.0 ms`）。

<a name="sec-17-3-4"></a>

### 17.3.4 跨路线应用汇总：连续流匹配 vs. 离散扩散在语音编辑与声音转换中的分工（衔接第 5 章 §5.4.3）

局部语音编辑（增、删、替、风格改写）与零样本声音转换（Voice Conversion, VC）既需要**路线 F-A 连续流匹配**的细粒度音色重建，也受益于**路线 F-B 双向离散扩散**的原位双侧上下文冻结填空。本节将两类路线放进同一张选型总账，并与[第 5 章四象限 TTS 谱系及 §5.4.3](05_tts-speech-generation.md#sec-5-4-3)（`VoiceCraft`、`SSR-Speech`、`FreeVC`、`OpenVoice`）及[第 8 章 §8.4](08_music-sfx-av-generation.md#sec-8-4)衔接。

下表以单一权威总账收束 2023～2026 年最具工程代表性的八大语音编辑与声音转换系统，涵盖免训练近邻检索、流匹配/扩散转换、迭代指令编辑与终身发音适配四类范式：

| 系统与核验 arXiv | 开源与许可风险 | 核心架构与编辑/转换机制 | 典型定位与优势 |
|---|---|---|---|
| **kNN-VC**（`arXiv:2305.18975`） | `bshall/knn-vc`（**MIT**） | 免训练多对多 VC：用目标说话人 WavLM 第 6 层 $k$-近邻帧直接替换源帧 + HiFi-GAN | 极简零训练教学基线，直观对照神经流式 VC |
| **FluentEditor / 2**（`2309.11725` / `2410.03719`） | `Ai-S2-Lab/FluentEditor` | 文本引导语音编辑，显式约束跨编辑边界的多尺度声学平滑与全局韵律一致 | 缓解传统局域补全在编辑接缝处的基频跳变与语速割裂 |
| **Audiobox**（`arXiv:2312.15821`） | Meta（主权重闭源；配套美学打分器 `CC-BY-4.0`） | 统一流匹配框架：支持自然语言与音频提示联合驱动语音/音效生成与局域填空编辑 | 连接通用声音生成与美学评估生态的关键流匹配先驱 |
| **Seed-VC**（`arXiv:2411.09943`） | `Plachtaa/seed-vc`（**`GPL-3.0` 强传染许可警告**，`L23`） | Whisper 内容特征 + 说话人嵌入 + Diffusion Transformer 条件流匹配 | 兼顾低延迟语音与歌声零样本转换；**`GPL-3.0` 强传染条款不兼容闭源商用分发** |
| **Vevo**（`arXiv:2502.07243`，ICLR 2025） | `open-mmlab/Amphion`（代码 **MIT**；公开预训练权重继承 Emilia **`CC-BY-NC-4.0`**，`L05` 非商用限制） | 自监督码本信息瓶颈解耦内容与风格，级联流匹配统一零样本模仿与转换 | 单框架统一零样本 VC、口音转换、风格迁移与表现力 TTS；**商用部署须以洁净数据从零重训** |
| **Step-Audio-EditX**（`arXiv:2511.03601`） | `stepfun-ai/Step-Audio-EditX`（**Apache-2.0** 代码与权重） | 3B 音频 LLM + 大间隔合成 RL 后训练，无需额外风格嵌入实现多轮迭代编辑 | 精准迭代调控情绪、语风、副语言、语速与人声气口 |
| **Audio-Omni**（`arXiv:2604.10708`） | arXiv 预印本 | 融合 Qwen2.5-Omni 多模态理解与 DiT 扩散生成，构建通用音频编辑体系 `AudioEdit` | 打通音频理解推理与通用连续扩散编辑的统一多模态接口 |
| **FlowEdit**（`arXiv:2606.20518`） | arXiv 预印本 | 引入现代 Hopfield 联想记忆模块，在冻结流匹配 TTS 主干上执行终身发音修订 | 免重训增量纠正专有名词与罕见词发音，避免主干权重遗忘 |

将此表与 §17.3.2 的 **LLaDA-TTS**（`arXiv:2603.26364`，借助内部对齐头加双向边界裕量实现免重训零样本词级填空）及[第 5 章 §5.4.3](05_tts-speech-generation.md#sec-5-4-3) 的因果重排方案合并对照，工程选型脉络清晰可循。

需直接开箱的宽松许可商用声音转换优先 **kNN-VC（MIT）**；若选用 **Vevo**（Amphion **MIT** 代码），则须避开其继承 Emilia **`CC-BY-NC-4.0`**（`L05`）的公开预训练权重，并在洁净合规语料上重新训练，同时严守 **Seed-VC** 的 **`GPL-3.0` `strong_copyleft`**（`L23`）合规边界；需多轮情感与副语言精修优先 **Step-Audio-EditX（Apache-2.0）**；需双侧无缝字词替换则启用 **LLaDA-TTS** 或 **FluentEditor2**；完整许可审计见[第 15 章 §15.5.2](15_evaluation-benchmarks-selection.md#sec-15-5-2)与 [`HB-06 §3.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。

<a name="sec-17-3-5"></a>

### 17.3.5 离散扩散与块扩散路线的失效边界

> **本节失效边界**：吸收掩码离散扩散仍有三处显著工程短板：第一，全序列双向模型要求生成前预估目标总长度 $L$，过短会截断话语，过长则浪费大量尾部填充算力，且不兼容实时流式播放（必须切换为块扩散）；第二，当并行解蔽步数被压得过低（$S \le 2$）时，跨 token 条件独立采样会引发明显的音素拼缝与局部跳变；第三，在块扩散中若单块过小（$B_{\mathrm{blk}} \le 2$），多步迭代开销反而超过纯自回归单步前向，丧失并行吞吐优势。

---

<a name="sec-17-4"></a>

## 17.4 [★★ 进阶选读] 连续时间吸收态 ELBO 似然界与 $\sigma$-VAE 暴露偏差稳定性分析

本节面向希望追根溯源的研究型读者，给出两条核心数学结论的零跳步推导：其一，为什么式 `(17-14)` 中的加权掩码交叉熵在连续时间极限下是精确紧致的变分似然界（完整连续时间马尔可夫链生成器证明见[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)）；其二，$\sigma$-VAE 如何在暴露偏差发散与后验信息坍缩之间切出一条可计算的设计走廊。

<a name="sec-17-4-1"></a>

### 17.4.1 连续时间吸收态 ELBO 的精确紧性与调度不变性（→ 附录 C §23.2）

在离散时间 $N$ 步吸收态马尔可夫链中（遵循 **MDLM**，`arXiv:2406.07524`），令步长 $\Delta\tau_{\mathrm{mask}} = 1 / N$、网格点 $\tau_{\mathrm{mask},k} = k / N$。由贝叶斯规则，在 $\mathbf{x}_0$ 已知时，从 $\tau_{\mathrm{mask}}$ 退至 $\tau_{\mathrm{dst}} = \tau_{\mathrm{mask}} - \Delta\tau_{\mathrm{mask}}$ 的真实单坐标后验转移只有两种情形：若当前位未掩码（$x_{\tau_{\mathrm{mask}},i} \neq [\mathrm{M}]$），由于吸收态不可逆，上一时刻必为 $x_{0,i}$，后验概率为 $1$（KL 为 $0$）；若处于吸收态（$x_{\tau_{\mathrm{mask}},i} = [\mathrm{M}]$），则以概率

$$p_{\mathrm{unmask}}(\tau_{\mathrm{mask}}, \Delta\tau_{\mathrm{mask}}) = \frac{\bar{\alpha}_{\tau_{\mathrm{mask}} - \Delta\tau_{\mathrm{mask}}} - \bar{\alpha}_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}} \approx \frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}\,\Delta\tau_{\mathrm{mask}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}$$

有限步用左侧的精确概率。若 $\tau_{\mathrm{mask}}=\Delta\tau_{\mathrm{mask}}=0.1$，末步必须解开所有剩余位置，精确值为 1。线性调度的导数式也给 1，但余弦调度的一阶近似给出 1.99589，已经越出概率范围。右侧仅在固定正时间、步长趋零时用于推导。

在已掩码位 $x_{\tau_{\mathrm{mask}},i} = [\mathrm{M}]$ 上，真实反向后验 $q$ 以概率 $1 - p_{\mathrm{unmask}}$ 留在 $[\mathrm{M}]$，以概率 $p_{\mathrm{unmask}}$ 跳回 $x_{0,i}$。SUBS 参数化让模型 $p_\theta$ 精确匹配停留概率 $1 - p_{\mathrm{unmask}}$，并将脱掩质量 $p_{\mathrm{unmask}}\,p_\theta(v \mid \mathbf{x}_{\tau_{\mathrm{mask}}})$ 分配给非掩码词 $v$（对 $[\mathrm{M}]$ 置零）。

代入二元 KL 散度，停留项恒等抵消：$(1 - p_{\mathrm{unmask}})\ln\frac{1 - p_{\mathrm{unmask}}}{1 - p_{\mathrm{unmask}}} = 0$，仅余 $p_{\mathrm{unmask}}\ln\frac{p_{\mathrm{unmask}}}{p_{\mathrm{unmask}}p_\theta(x_{0,i} \mid \mathbf{x}_{\tau_{\mathrm{mask}}})} = p_{\mathrm{unmask}}\bigl(-\ln p_\theta(x_{0,i} \mid \mathbf{x}_{\tau_{\mathrm{mask}}})\bigr)$。保留 $O(\Delta\tau_{\mathrm{mask}})$ 一阶项并令 $N \to \infty$，黎曼和收敛为积分：

$$\mathcal{L}_{\mathrm{ELBO}}^{\infty}(\theta) = \int_{0}^{1} \frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}} \mid \mathbf{x}_0)}\!\left[\sum_{i=1}^{L} \mathbb{I}\!\bigl[x_{\tau_{\mathrm{mask}},i} = [\mathrm{M}]\bigr]\,\bigl(-\ln p_\theta(x_{0,i} \mid \mathbf{x}_{\tau_{\mathrm{mask}}})\bigr)\right]\mathrm{d}\tau_{\mathrm{mask}} \tag{17-24}$$

下面在一个可完全手算的 **2 token 耦合联合分布 $p(x_1, x_2)$** 上检验式 `(17-24)` 的两项深刻性质（对应实验 `E17-14`，一般 $L$ 维连续时间生成器推广见[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)）。先看一个极简 $2\times 2$ 直觉检验：设两枚硬币永远同步正反（$p(0,0)=p(1,1)=0.5$），则联合熵 $H(X_1, X_2)=\ln 2$、条件熵 $H(X_1\mid X_2)=0$、边缘熵 $H(X_1)=H(X_2)=\ln 2$；只要一个位置已经揭开，另一个位置毫无悬念。下面的积分正是把这个直觉推广到任意相关性：

对任意严格单调的调度函数 $\bar{\alpha}_{\tau_{\mathrm{mask}}}$（$\bar{\alpha}_0 = 1, \bar{\alpha}_1 = 0$），设贝叶斯最优去噪器精确输出条件后验 $p^*(x_{0,i} \mid \mathbf{x}_{\tau_{\mathrm{mask}}})$。在时间 $\tau_{\mathrm{mask}}$，四个掩码事件对应的条件交叉熵期望分别为：

- 仅第 1 位被掩码：概率 $(1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\bar{\alpha}_{\tau_{\mathrm{mask}}}$，交叉熵 $H(X_1 \mid X_2)$；
- 仅第 2 位被掩码：概率 $\bar{\alpha}_{\tau_{\mathrm{mask}}}(1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})$，交叉熵 $H(X_2 \mid X_1)$；
- 两位同时被掩码：概率 $(1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})^2$，交叉熵 $H(X_1) + H(X_2)$；
- 两位均未掩码：交叉熵为 $0$。

代入式 `(17-24)`，先消去公因子 $(1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})$，再做变量代换 $u = \bar{\alpha}_{\tau_{\mathrm{mask}}}$。由于 $\mathrm{d}u = \bar{\alpha}'_{\tau_{\mathrm{mask}}}\,\mathrm{d}\tau_{\mathrm{mask}}$ 且积分限从 $u(0) = 1$ 翻至 $u(1) = 0$，负号恰好消去：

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

式 `(17-25)` 以**负 ELBO** 为损失。在贝叶斯最优去噪器与上述端点条件下，换元消去了调度函数。线性、余弦与余弦平方调度的连续时间最优损失均为真实联合熵 $H(X_1, X_2)$。对应的对数似然下界与此损失符号相反。

第二，若参数化模型退化为忽略双向上下文耦合的独立分解模型 $q(x_{0,i} \mid \mathbf{x}_{\tau_{\mathrm{mask}}}) = p(x_i)$，第一项中的条件熵变为边缘熵，积分结果精确为 $H(X_1) + H(X_2) = H(X_1, X_2) + I(X_1; X_2)$，超额损失恰好等于互信息 $I(X_1; X_2)$。

实验 `E17-14` 在强相关 $4\times 4$ 联合分布上以 400 点高斯-勒让德求积验算（联合熵 `2.044659`，互信息 `0.521609` nats）：线性与余弦调度的贝叶斯最优间隙分别为 `0.0` 与 `8.88e-16`，独立分解模型的负 ELBO 为 `2.566268 nats`，超额部分与互信息偏差精确为 `0.0`。

<a name="sec-17-4-2"></a>

### 17.4.2 $\sigma$-VAE 暴露偏差李雅普诺夫稳定下界与后验坍缩上界

在 §17.2.2 中我们直观看到 $\sigma$-VAE 存在一个“既不能太小、也不能太大”的甜点区间。下面用线性高斯动力学与香农率失真不等式，把这组上下界精确写出来。

设连续声学潜态遵循各向同性平稳线性高斯过程 $\mathbf{z}_{t+1} = a \mathbf{z}_t + \mathbf{u}_t$，每维方差为 $\sigma_z^2$。在常规无噪自编码器上，预测器对分布外偏移 $\mathbf{e}_t = \hat{\mathbf{z}}_t - \mathbf{z}_t$ 引入未正则化反馈增益 $\eta > 0$，形成不稳定闭环系数 $a + \eta > 1$。

在训练输入端注入方差为 $\sigma_{\mathrm{inj}}^2$ 的独立 $\sigma$-VAE 噪声后，状态回归获得期望岭收缩因子 $\gamma = \sigma_z^2 / (\sigma_z^2 + \sigma_{\mathrm{inj}}^2)$，另假定反馈也同比收缩，闭环误差递推满足 $\mathbf{e}_{t+1} = \lambda_{\mathrm{cl}}\,\mathbf{e}_t + \boldsymbol{\xi}_t$，其中 $\lambda_{\mathrm{cl}} = \gamma(a + \eta)$。

1. **长期稳定下界**。设初始误差方差有限，每步扰动独立于过去、均值为零、方差固定且为有限正数。迭代后各步对方差的贡献构成公比为 $|\lambda_{\mathrm{cl}}|^2$ 的几何级数。因此当 $T \to \infty$ 时方差有界，当且仅当 $|\lambda_{\mathrm{cl}}| < 1$。由此得到

    $$\frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\mathrm{inj}}^2}(a + \eta) < 1 \iff \sigma_{\mathrm{inj}} > \sigma_{\min} \triangleq \sigma_z\sqrt{\max(a + \eta - 1,\; 0)} \tag{17-26}$$

    当 $|\lambda_{\mathrm{cl}}| < 1$ 时，纯线性递推收敛至稳态李雅普诺夫 RMS $\sqrt{\sigma_\xi^2 / (1 - \lambda_{\mathrm{cl}}^2)}$；若 $|\lambda_{\mathrm{cl}}| > 1$ 则按 $\lambda_{\mathrm{cl}}^{2t}$ 指数发散。代入 $\lambda_{\mathrm{cl}} = 0.8353$、$\sigma_\xi = 0.035$，纯噪声底为 `0.0637`。

    此外，岭收缩 $\gamma < 1$ 会引入有界收缩偏置项 $-(1 - \gamma)a\mathbf{z}_t$；配套代码 `continuous_ar_vae.py` 在玩具递推中以 `0.15` 系数计入该强迫偏置，因此 `E17-03` 实测末帧 RMS 为 `0.0944`（略高于 `0.0637` 噪声底），直观体现过大 $\sigma_{\mathrm{inj}}$ 的偏置—稳定权衡。

2. **由容量导出的噪声上界**：与此同时，噪声注入把每个 $D$ 维潜帧的高斯信道容量限制在 $\frac{D}{2}\log_2(1 + \sigma_z^2 / \sigma_{\mathrm{inj}}^2)$ 比特。若要求承载帧率 $f_r$ 下最低必需的语音声学信息率 $R_{\min}$（单位 $\mathrm{bps}$），每秒容量必须满足 $f_r \cdot \frac{D}{2}\log_2(1 + \sigma_z^2 / \sigma_{\mathrm{inj}}^2) \ge R_{\min}$，反解出噪声尺度的信息论上限：

$$\sigma_{\mathrm{inj}} \le \sigma_{\max} \triangleq \frac{\sigma_z}{\sqrt{2^{2 R_{\min} / (D f_r)} - 1}} \tag{17-27}$$

两个必要条件的交集为 **$(\sigma_{\min}, \sigma_{\max}]$**。沿用 VibeVoice 的帧率 $f_r = 7.5\ \mathrm{Hz}$。为比较潜维宽度，本例假设 $R_{\min} = 1{,}000\ \mathrm{bps}$、$\sigma_z = \sqrt{0.5} \approx 0.7071$，并沿用上例的 $\sigma_{\min} \approx 0.1414$。代入式 `(17-27)` 得

- **宽潜维 $D = 64$（VibeVoice 实际配置）**：指数 $\frac{2R_{\min}}{D f_r} = \frac{2{,}000}{480} = 4.167 \implies \sigma_{\max} = \frac{0.7071}{\sqrt{2^{4.167} - 1}} \approx \mathbf{0.172} > \sigma_{\min} = 0.1414$，稳定走廊真实存在。
- **窄潜维 $D = 16$（反例）**：指数暴涨至 $16.67 \implies \sigma_{\max} \approx \mathbf{0.0022} \ll \sigma_{\min} = 0.1414$，走廊彻底消失！

在本例中，把图 72 的 $\sigma=0.35$ 代入 $D=64$ 的容量式，每秒容量约为 $563\ \mathrm{bps}$，低于设定的最低信息率。即使动力学稳定，容量也可能不足。这里仅计算声学通道，另一路语义编码器传递的信息需单独估计。

---

<a name="sec-17-5"></a>

## 17.5 失效边界总账、6 段试听音频与 14 道零 GPU 练习（E17-01 ～ E17-14）

<a name="sec-17-5-1"></a>

### 17.5.1 全章核心机制失效边界与范式选型总表

在进入听觉对照与动手实验前，用一张总表收束范式 F 四组核心机制的适用场景、一句话可证伪失效边界与工程替代手段：

| 机制与代表系统 | 最佳适用场景 | 一句话可证伪失效边界 | 工程替代或补救手段 |
|---|---|---|---|
| **变分高斯连续 AR（MELLE）** | 轻量单阶段无 VQ 短中句语音合成 | 纯 $L_2$ 回归引发频谱模糊与帧停滞；单峰高斯难以表达复杂多峰韵律与长时稳定 | 加入频谱通量损失 $\mathcal{L}_{\mathrm{flux}}$；长句升级为 $\sigma$-VAE + 逐帧扩散头 |
| **$\sigma$-VAE + 逐 token 扩散 / LSD（VibeVoice、CALM/Pocket-TTS）** | 90 分钟超长多人播客或端侧高保真连续语音流 | 无 $\sigma$-VAE 噪声注入时 $\lambda_{\mathrm{cl}} > 1$ 在数十秒后漂移崩溃；过度注入（$\sigma_{\mathrm{inj}} > \sigma_{\max}$）使本例信道容量低于需求；未蒸馏多步头令 CPU 实时率超 $1$ | 将 $\sigma_{\mathrm{inj}}$ 锚定在 $(\sigma_{\min}, \sigma_{\max}]$ 稳定窗；端侧部署采用 CALM / LSD 单步流映射头 |
| **非对称 16→48 kHz VAE + 块流匹配（VoxCPM2）** | 录音室级 48 kHz 零样本高相似度语音合成 | 非对称超分本质是先验补全，对分布外高频乐器泛音或特殊声学指纹无法保证物理保真 | 结合半离散 FSQ（$512\times 9$）稳定语义骨架，工业声学检测场景仍保留原始 $48\ \mathrm{kHz}$ 输入 |
| **吸收掩码离散扩散、块扩散与 VRPO（DIFFA-2、LLaDA-TTS、Omni-Diffusion）** | 原生零样本词级语音编辑、图文音统一生成与并行音频理解 | 全序列扩散无法复用 KV 缓存且 TTFA 等于全句时长；$S \le 2$ 步并行解蔽引发拼缝毛刺；朴素 DPO-ELBO 在低预算下高方差且有琴生偏差 | 流式部署采用块扩散（$B_{\mathrm{blk}} = 16$）；对齐采用 VRPO（$n_{\mathrm{mask}}=1$ + 对偶采样）；用式 (17-17) 的 $\gamma_p = 0.5$ 模拟尾段解蔽顺序 |

<a name="sec-17-5-2"></a>

### 17.5.2 6 段确定性试听音频总索引（已内嵌至对应原理小节）

> **机制验证合成音频总账（六轨共用导出增益 `1.3255`，禁用逐文件峰值归一化，完整元数据见 [`MANIFEST.json`](../codes/chapters/ch16/audio/MANIFEST.json)）**：全部 6 段 $16\ \mathrm{kHz}$、$2.56\ \mathrm{s}$ 音频由 [`generate_ch16_audio.py`](../codes/chapters/ch16/examples/generate_ch16_audio.py) 从同一五元音共振峰潜轨迹确定性合成，并已按机理拆入正文三处“即学即听”盒（**16-A** 见 §17.1.1、**16-B** 见 §17.2.2、**16-C** 见 §17.3.1）。下表保留总索引以便一键复听对比：

| 音频文件与归属小节 | RMS / Peak (dBFS) | 对数梅尔 RMSE | 听觉焦点时间戳与核心诊断 |
|---|---:|---:|---|
| [`ch16_ref_clean_phrase.wav`](../codes/chapters/ch16/audio/ch16_ref_clean_phrase.wav)（§17.1.1） | $-19.13$ / $-6.67$ | $0.0000$ | `0.08–2.48 s` 干净参考锚点：五音节共振峰平滑滑移 |
| [`ch16_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch16/audio/ch16_discrete_low_bitrate_buzz.wav)（§17.1.1） | $-18.18$ / $-6.01$ | $5.4270$ | `0.58–2.02 s` 注意粗码保持段和人为叠加的高频蜂鸣 |
| [`ch16_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_drift_no_sigma.wav)（§17.2.2） | $-17.43$ / $-1.41$ | $5.8186$ | `0.00–1.28 s` 尚可辨认 → `1.28–2.56 s` 漂移飙升至 **`7.5300`** 爆发金属畸变 |
| [`ch16_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch16/audio/ch16_cont_ar_sigma_vae_stable.wav)（§17.2.2） | $-19.21$ / $-6.77$ | **$0.6136$** | `1.28–2.56 s` 后半段 RMSE 仅 **`0.5933`**（低 `12.7×`），全程紧锁共振峰 |
| [`ch16_discrete_diff_2step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_2step.wav)（§17.3.1） | $-18.93$ / $-6.86$ | $1.2671$ | `0.58–2.02 s` 仅 `56.25%` 准确率（转移 `42.86%`），听见突兀拼缝跳帧 |
| [`ch16_discrete_diff_8step.wav`](../codes/chapters/ch16/audio/ch16_discrete_diff_8step.wav)（§17.3.1） | $-19.04$ / $-6.85$ | $0.7307$ | `0.58–2.02 s` 准确率升至 **`100%`**；残余 `0.7307` 为离散词表不可约量化地板 |

<a name="sec-17-5-3"></a>

### 17.5.3 14 道零 GPU 动手练习（`E17-01` ～ `E17-14`）

本章全部 14 道练习的纯 NumPy 零 GPU 实现位于 [`chapter16_experiments.py`](../codes/chapters/ch16/chapter16_experiments.py)，核心算法核位于 [`discrete_diffusion_toy.py`](../codes/chapters/ch16/core/discrete_diffusion_toy.py)。在仓库根目录运行以下命令，不到 0.3 秒即可完成全套数值实验与音频完整性校验：

```bash
.venv/bin/python -m codes.chapters.ch16.chapter16_experiments
.venv/bin/python -m codes.chapters.ch16.examples.generate_ch16_audio --check
```

为便于初学者循序渐进，下表按四阶难度给出推荐刷题路线（各题保留原有编号锚点，思考提示与分步解答默认折叠防剧透）：

| 练习阶梯 | 推荐题号 | 核心训练目标与能力跃迁 |
|---|---|---|
| **第一阶：入门热身与直觉计算** | [E17-01](#e17-01)、[E17-04](#e17-04)、[E17-07](#e17-07) | 纸笔算清离散 vs 连续容量账本、VibeVoice 90 分钟步幅链、VoxCPM2 非对称超分 |
| **第二阶：核心机制与手算推导** | [E17-02](#e17-02)、[E17-06](#e17-06)、[E17-08](#e17-08)、[E17-11](#e17-11) | 对角高斯 NLL 退化与 KL 先验中心、Pocket-TTS CPU 实时率、吸收态调度权重、块扩散 KV 加速 |
| **第三阶：零 GPU 代码仿真与反例** | [E17-03](#e17-03)、[E17-05](#e17-05)、[E17-09](#e17-09)、[E17-10](#e17-10) | $\sigma$-VAE 暴露偏差稳态走廊、LSD vs 多步欧拉曲率误差、迭代解蔽相变与零样本编辑 |
| **第四阶：★ 前沿对齐与理论闭式校验** | [E17-12](#e17-12)、[E17-13](#e17-13)、[E17-14](#e17-14) | VRPO DPO-ELBO 有限差分梯度、对偶配对方差与琴生消偏、连续时间 ELBO 零间隙定理 |

<a id="e17-01"></a>

#### E17-01：`[热身 · 纸笔]` 离散多码本开销与连续高斯潜容量账本对比

**题目**：考虑一段时长 $10\,\mathrm{s}$、采样率 $24\,\mathrm{kHz}$、帧率 $12.5\,\mathrm{Hz}$ 的语音流。按式 `(17-1)` 对比以下两种表征：（1）8 码本、每层词表 $V_q = 2{,}048$ 的离散 RVQ 流的压缩比、比特率、延迟模式滞后与展平 token 数；（2）32 维、信噪比 $20\,\mathrm{dB}$（即线性 $\mathrm{SNR}=100$）的连续高斯潜流的帧数、香农等效容量及相对离散流的容量比。

<details>
<summary>💡 提示</summary>

1. 先算单帧跨度 $T_f = 1 / 12.5 = 80\,\mathrm{ms}$ 与总帧数 $10 \times 12.5 = 125$ 帧；延迟模式第 $Q$ 层滞后 $(Q - 1)$ 帧。
2. 香农公式里 $20\,\mathrm{dB}$ 先转线性倍率 $10^{20/10} = 100$，再算 $\frac{D}{2}\log_2(1 + 100)$，注意不要漏掉 $+1$。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **离散 8 码本 RVQ**：
   - 压缩比 $R = 24{,}000 / 12.5 = \mathbf{1{,}920\times}$，帧长 $80\,\mathrm{ms}$，$10\,\mathrm{s}$ 共 $125$ 帧。
   - 单码比特 $\log_2 2048 = 11\,\mathrm{bits}$，总码率 $12.5 \times 8 \times 11 = \mathbf{1{,}100.0\,\mathrm{bps}}$。
   - 延迟模式滞后 $(8 - 1) \times 80 = \mathbf{560.0\,\mathrm{ms}}$；展平为一维序列共 $125 \times 8 = \mathbf{1{,}000}$ token。
2. **32 维连续高斯潜流**：
   - 同样 $12.5\,\mathrm{Hz}$ 仅占 **$125$ 帧**（序列短 $8\times$，零延迟模式滞后）。
   - 代入式 `(17-1)`：$C_{\mathrm{frame}} = \frac{32}{2}\log_2(1 + 100) = 16 \times 6.6582 = 106.53\,\mathrm{bits/frame}$，等效码率 $R_{\mathrm{cont}} = 12.5 \times 106.53 = \mathbf{1{,}331.6\,\mathrm{bps}}$，容量为离散流的 $1{,}331.6 / 1{,}100.0 = \mathbf{1.211\times}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：误把 $20\,\mathrm{dB}$ 直接当线性信噪比 $20$ 代入 $\log_2(1+20)$，或忘记延迟模式是 $(Q - 1)$ 帧而非 $Q$ 帧。
- **物理启示**：连续潜表征能以极短单流序列承载更高信息密度，从根源缓解长音频注意力二次膨胀。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-01`）。

</details>

<a id="e17-02"></a>

#### E17-02：`[核心 · 推导与实验]` 对角高斯 NLL 退化、KL 先验中心与 MELLE 频谱通量防停滞

**题目**：本练习分三步完成。

- **（1）纸笔手算**：取 4 维玩具帧 $\mathbf{z}_t = [1.2, -0.4, 0.8, -0.6]^\top$、预测均值 $\boldsymbol{\mu}_t = [1.0, -0.5, 0.6, -0.3]^\top$，对角标准差均为 $\sigma = 0.5$，分别用式 `(17-3)` 逐维求和与各向同性闭式解计算 NLL 并核验差值。
- **（2）先验归零点核对**：在 MELLE 先验 $p(\mathbf{z}_t) = \mathcal{N}(\mathbf{y}_t^{\mathrm{gt}}, \mathbf{I})$ 下，分别令 $\boldsymbol{\mu}_t = \mathbf{0}, \boldsymbol{\sigma}_t = \mathbf{1}$ 与 $\boldsymbol{\mu}_t = \mathbf{y}_t^{\mathrm{gt}}, \boldsymbol{\sigma}_t = \mathbf{1}$ 代入式 `(17-3)` 的 KL 支，分别讨论目标帧非零和全零时哪几组能使 KL 归零，并用 $24 \times 16$ 玩具谱场的实测值核对。
- **（3）零 GPU 实验**：在 `chapter16_experiments.py` 的 $24 \times 16$ 正弦演化梅尔谱上取 $\lambda_{\mathrm{KL}} = 0.01$ 与 $\lambda_{\mathrm{flux}} = 0.5$，按式 `(17-4)` 对比“机械抄写上一真值帧 $\mathbf{y}_{t-1}^{\mathrm{gt}}$”与“跟随真实动态轨迹（含 $0.08$ 标准差微噪）”的通量损失与总损失。

> **本玩具的检验边界**：为把三项逐帧损失摊在同一张 $24\times 16$ 数值表上，实验令高斯均值、预细化预测与后处理输出取同一张张量，即 $\boldsymbol{\mu}_t = \boldsymbol{\gamma}_t = \hat{\mathbf{y}}_t$，等价于假设后处理网残差为零。
>
> 在这个设置下可以检查时间归一化与 KL 先验中心。若误把通量项中的 $\boldsymbol{\mu}_t$ 换成 $\boldsymbol{\gamma}_t$，数值也完全相同。另取两帧单通道输入，前一真值为 $0$，当前均值为 $2$，预细化预测为 $3$。按式 `(17-4)`，通量项应为 $-|2-0|=-2$，误用预细化预测才会得到 $-3$。检验后处理的影响也要让两支预测不同。

<details>
<summary>💡 提示</summary>

1. 先逐维求平方差之和 $\|\mathbf{z}_t - \boldsymbol{\mu}_t\|_2^2 = 0.2^2 + 0.1^2 + 0.2^2 + (-0.3)^2 = 0.18$，再除以 $2\sigma^2 = 0.5$。
2. 抄写上一帧时 $\boldsymbol{\mu}_t = \mathbf{y}_{t-1}^{\mathrm{gt}}$，因此通量项 $-\|\boldsymbol{\mu}_t - \mathbf{y}_{t-1}^{\mathrm{gt}}\|_1$ 恒等于 $0$；把对象误写成 $\boldsymbol{\gamma}_t$ 会算出同一数值，从而掩盖“通量作用在均值上”这一设计。
3. KL 归零要求均值和方差都匹配。两组的标准差均为 $\mathbf{1}$，只需比较各自的均值与先验中心 $\mathbf{y}_t^{\mathrm{gt}}$。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **4 维 NLL 退化校验**：
   - 逐维平方误差和 $\|\mathbf{z}_t - \boldsymbol{\mu}_t\|_2^2 = 0.04 + 0.01 + 0.04 + 0.09 = 0.18$。
   - 代入各向同性式：$\frac{4}{2}\ln(2\pi \times 0.25) + \frac{0.18}{2 \times 0.25} = 2\ln(1.5708) + 0.36 = 0.9032 + 0.36 = \mathbf{1.2632\,\mathrm{nats}}$。
   - 与式 `(17-3)` 逐维求和结果之差精确为 **`0.0`**。注意 NLL 支与先验无关，改先验不影响这一步。
2. **KL 先验归零点**：
   - $\boldsymbol{\mu}_t = \mathbf{y}_t^{\mathrm{gt}}, \boldsymbol{\sigma}_t = \mathbf{1}$：每维 $\sigma^2 + (\mu - y)^2 - 1 - \ln\sigma^2 = 1 + 0 - 1 - 0 = 0$，KL 精确为 **`0.0`**。
   - $\boldsymbol{\mu}_t = \mathbf{0}, \boldsymbol{\sigma}_t = \mathbf{1}$：每维 $1 + (y^{\mathrm{gt}}_d)^2 - 1 - 0 = (y^{\mathrm{gt}}_d)^2$，$24\times 16$ 谱场逐帧平均后实测为 **`4.4604`**，并不归零。若目标帧全为零，两组重合，该帧 KL 均为零。
3. **MELLE 频谱通量防停滞（零 GPU 实测，逐帧平均口径）**：
   - 沿 16 个梅尔通道求和再对时间步取均值：停滞抄写策略的 $\mathcal{L}_{\mathrm{flux}} = \mathbf{0.0}$，总损失高达 **`8.2835`**；其中 $\mathcal{L}_{\mathrm{reg}}$ 因两支各算一遍而恰为单支的两倍。
   - 紧跟动态演化预测把 $\mathcal{L}_{\mathrm{flux}}$ 拉低至 **`-3.4561`**（逐帧平均，精确 `-3.456075`；乘 $T-1 = 23$ 即论文原始求和量级 `-79.4897`），总损失降至 **`0.6200`**（精确 `0.620042`）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：写代码时对特征维误用 `mean(axis=-1)` 而非 `sum(axis=-1)`，会把回归与通量项相对 $\mathcal{L}_{\mathrm{KL}}$ 凭空缩水 $16\times$；另一类错误是把通量项的被减数写成 $\boldsymbol{\gamma}_t$，或在归一化时保留 $\frac{1}{T-1}$ 却仍按论文原式报告量级，两种写法会让正文数字与代码输出对不上。
- **物理启示**。偏离复制帧可以降低负 $L_1$ 项。两帧完全相等时，绝对值在该点不可微，实现可能返回零梯度。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-02`）。

</details>

<a id="e17-03"></a>

#### E17-03：`[实验 · 零 GPU]` 连续自回归暴露偏差漂移与 $\sigma$-VAE 李雅普诺夫稳态

**题目**：在 `chapter16_experiments.py` 的 $120$ 步、$8$ 维正弦潜轨迹上开展 40 次试验，设定单维信号方差 $\sigma_z^2 \approx 0.50$、真实系数 $a = 0.96$、反馈增益 $\eta = 0.08$、单步噪声 $0.035$：

1. 先手算式 `(17-26)` 的临界稳定下界 $\sigma_{\min}$，及 $\sigma_{\mathrm{inj}} \in \{0.0, 0.35\}$ 的闭环特征值 $\lambda_{\mathrm{cl}}$；
2. 再运行脚本对比 $\sigma_{\mathrm{inj}} \in \{0.0, 0.35, 2.0\}$ 三档下的末帧误差 RMS 与 $\sigma_{\mathrm{inj}}=2.0$ 时的单维信道容量。

<details>
<summary>💡 提示</summary>

1. 临界点满足 $\lambda_{\mathrm{cl}} = \frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\min}^2}(a + \eta) = 1$，把 $a + \eta = 1.04$ 与 $\sigma_z^2 = 0.50$ 直接解出 $\sigma_{\min} = \sqrt{0.50 \times 0.04}$。
2. $\sigma_{\mathrm{inj}} = 2.0$ 时信噪比 $\sigma_z^2 / \sigma_{\mathrm{inj}}^2 = 0.50 / 4.0 = 0.125$，代入 $\frac{1}{2}\log_2(1 + 0.125)$ 即可算出单维容量。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **纸笔临界值核算**：
   - $\sigma_{\min} = \sqrt{0.50 \times (1.04 - 1)} = \sqrt{0.02} = \mathbf{0.1414}$。
   - 无噪声（$\sigma_{\mathrm{inj}} = 0$）：$\gamma = 1.0 \implies \lambda_{\mathrm{cl}} = \mathbf{1.0400} > 1$（指数发散）。
   - 适度噪声（$\sigma_{\mathrm{inj}} = 0.35$）：$\gamma = \frac{0.50}{0.50 + 0.1225} = 0.8032 \implies \lambda_{\mathrm{cl}} = 0.8032 \times 1.04 = \mathbf{0.8353} < 1$（指数收敛）。
2. **40 次蒙特卡洛零 GPU 实测**：
   - $\sigma_{\mathrm{inj}} = 0.0$：120 步末帧 RMS 飙升至 **`12.6183`**。
   - $\sigma_{\mathrm{inj}} = 0.35$：末帧 RMS 稳稳收束在 **`0.0944`**（缩小 `133.7×`，样本潜信噪比 `5.932 dB`）；因代码含岭收缩偏置项 $-(1-\gamma)a\mathbf{z}_t$，该值略高于纯噪声底 $\sqrt{0.035^2/(1-0.8353^2)} = 0.0637$。
   - $\sigma_{\mathrm{inj}} = 2.0$：单维容量塌陷至 $\frac{1}{2}\log_2(1 + 0.125) = \mathbf{0.0849\,\mathrm{bits/dim}}$，触发后验坍缩与重构发闷。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：把 $\sigma_z^2 = 0.50$ 错当成 $\sigma_z = 0.50$，导致 $\sigma_{\min}$ 算成 $0.10$（偏小 $\sqrt{2}$ 倍）。
- **物理启示**：$\sigma$-VAE 的注入尺度必须卡在 $(\sigma_{\min}, \sigma_{\max}]$ 安全走廊内，左偏爆漂移、右偏失信息。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-03`）。

</details>

<a id="e17-04"></a>

#### E17-04：`[热身 · 纸笔]` VibeVoice 精确步幅链与 64k 上下文 90 分钟续航核算

**题目**：依据式 `(17-6)` 核对 Microsoft VibeVoice 在 $24\,\mathrm{kHz}$ 采样率、六级下采样步幅链 $[8, 5, 5, 4, 2, 2]$ 下的总压缩比、帧率、单帧时长与 90 分钟语音总帧数。设主干上下文上限为 $65{,}536$ token 并预留 $20\%$ 给文本剧本（向下取整剩余 $52{,}428$ 音频槽位），对比 VibeVoice $7.5\,\mathrm{Hz}$、$12.5\,\mathrm{Hz}$ 单流模型与 $50\,\mathrm{Hz}$ 8 码本展平流各自支持的最大音频分钟数。

<details>
<summary>💡 提示</summary>

1. 先把 6 个步幅连乘求 $R_{\mathrm{VibeVoice}}$，再用 $24{,}000 / R$ 得帧率 $f_r$。
2. 展平 8 码本 $50\,\mathrm{Hz}$ 流每秒消耗 $50 \times 8 = 400$ 个序列槽位，最大分钟数 $= 52{,}428 / (60 \times r_{\mathrm{slot}})$（其中 $r_{\mathrm{slot}} = 400$ 为每秒槽位数）。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **步幅链与 90 分钟帧数**：
   - 总压缩比 $R = 8 \times 5 \times 5 \times 4 \times 2 \times 2 = \mathbf{3{,}200\times}$。
   - 帧率 $f_r = 24{,}000 / 3{,}200 = \mathbf{7.5\,\mathrm{Hz}}$，单帧时长 $1{,}000 / 7.5 = \mathbf{133.333\,\mathrm{ms}}$。
   - 90 分钟音频总帧数 $= 90 \times 60 \times 7.5 = \mathbf{40{,}500}$ 帧（低于 $52{,}428$ 预算，可单窗直出）。
2. **三类方案 64k 续航对比（音频可用 $52{,}428$ 槽位）**：
   - **VibeVoice $7.5\,\mathrm{Hz}$**：$52{,}428 / (7.5 \times 60) = \mathbf{116.51\,\mathrm{min}}$。
   - **$12.5\,\mathrm{Hz}$ 单流**：$52{,}428 / (12.5 \times 60) = \mathbf{69.90\,\mathrm{min}}$。
   - **$50\,\mathrm{Hz}$ 8-RVQ 展平流**（$400\,\mathrm{tok/s}$）：$52{,}428 / (400 \times 60) = \mathbf{2.18\,\mathrm{min}}$（差距逾 $53\times$）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：忘记给文本剧本扣掉 20% 上下文，或漏乘 8 码本展平系数导致高估 EnCodec 续航 $8\times$。
- **物理启示**：超低帧率连续潜表征是突破小时级多说话人长播客上下文墙的关键钥匙。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-04`）。

</details>

<a id="e17-05"></a>

#### E17-05：`[实验 · 零 GPU]` CALM / LSD 单步流映射与多步 CFM 数值积分精度对比

**题目**：在式 `(17-8)` 与 `(17-10)` 定义的 4 维弯曲螺线流上取角速度 $\omega = 2.4\ \mathrm{rad}$、目标 $\mathbf{z}_t = [1.1, -0.7, 0.85, -1.25]^\top$、起点 $\mathbf{e}_0 = [-0.6, 1.0, -0.4, 0.75]^\top$，运行 `chapter16_experiments.py`：

1. 检验拉格朗日自蒸馏（LSD）流映射的单步跳转误差（$0\to 1$）、半群自洽误差（$0\to 0.35\to 0.8$）与 $\tau=0.45$ 处中心差分拉格朗日 PDE 残差；
2. 与传统条件流匹配（CFM）欧拉法（1/4/16 步）和中点法（4/16 步）的终点误差横向对比。

<details>
<summary>💡 提示</summary>

1. 旋转角 $\omega = 2.4\ \mathrm{rad} \approx 137.5^\circ$ 弯曲极其剧烈；一阶欧拉法全局截断误差按 $O(1/S)$ 缩小，二阶中点法按 $O(1/S^2)$ 缩小。
2. LSD 把旋转矩阵 $\mathbf{R}(\omega(\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}))$ 直接打包进双时间映射，所以跳过数值离散化。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **LSD 双时间流映射校验**：
   - 单步跳转（$\tau: 0 \to 1$）与两段半群复合（$0 \to 0.35 \to 0.8$）误差均精确为 **`0.0`**。
   - $\tau = 0.45$ 处中心差分拉格朗日 PDE 残差仅 **`1.41e-10`**，证实流映射与瞬时速度场严格自洽。
2. **传统 CFM 数值积分误差阶梯**：
   - 欧拉法：1 步高达 **`8.0829`**，4 步仍达 **`1.3596`**，16 步降至 **`0.0408`**。
   - 二阶中点法：4 步 **`0.2126`**，16 步压至 **`0.0153`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：误以为“只要把线性插值速度场训准，1 步欧拉就能零误差”——实际高维多峰边际速度场天然弯曲，1 步欧拉必然沿切线飞出。
- **物理启示**：通过自蒸馏直接学习双时间流映射，可把多步弯曲积分一步坍缩为零曲率误差。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-05`）。

</details>

<a id="e17-06"></a>

#### E17-06：`[核心 · 推导]` Pocket-TTS 高斯温度先验、潜空间 CFG 与 CPU 实时率核算

**题目**：在 [E17-05](#e17-05) 的连续流模型上，依据式 `(17-11)` 取高斯温度 $T_{\mathrm{temp}} = 0.7$、在 $\tau = 0.25$ 处取潜空间无分类器引导权重 $w_{\mathrm{cfg}} = 2.0$，计算先验采样标准差并核对脚本输出的 CFG 速度矢量范数。随后在 $12.5\,\mathrm{Hz}$（$80\,\mathrm{ms}$/帧）CPU 推理预算下（主干每帧 $11.0\,\mathrm{ms}$、流头单次前向 $2.0\,\mathrm{ms}$），手算对比 1 步 LSD 头与 16 步 CFG 流匹配头（每步 2 次前向，共 32 NFE）的 RTF、实时倍率 RTFx 与端到端加速比。

<details>
<summary>💡 提示</summary>

1. 方差乘以温度 $T_{\mathrm{temp}} = 0.7$，故标准差是 $\sqrt{0.7}$ 而非 $0.7$。
2. 按单帧总耗时 $T_{\mathrm{comp}}$ 除以帧跨度 $D_{\mathrm{hop}} = 80\,\mathrm{ms}$ 计算 $\mathrm{RTF} = T_{\mathrm{comp}} / D_{\mathrm{hop}}$；实时倍率 $\mathrm{RTFx} = 1 / \mathrm{RTF}$。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **温度先验与 CFG 范数**：
   - 先验标准差 $\sqrt{0.7} = \mathbf{0.83666}$（柔和收缩尾部奇异采样）；脚本测得 $\tau = 0.25$ 处 CFG 速度范数为 **`14.0597`**。
2. **CPU 实时率手算对照（帧预算 $80\,\mathrm{ms}$）**：
   - **单步 LSD 头（1 NFE）**：单帧耗时 $11.0 + 1 \times 2.0 = 13.0\,\mathrm{ms} \implies \mathrm{RTF} = 13.0 / 80 = \mathbf{0.1625}$，即 **`6.154×` 实时**。
   - **16 步 CFG 流匹配（32 NFE）**：单帧耗时 $11.0 + 32 \times 2.0 = 75.0\,\mathrm{ms} \implies \mathrm{RTF} = 75.0 / 80 = \mathbf{0.9375}$（逼近实时卡顿红线）。
   - **综合端到端加速比**：$75.0 / 13.0 = \mathbf{5.769\times}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：忘记 CFG 每步需要同时跑有条件与无条件两路前向（$16 \times 2 = 32$ NFE），导致少算一半耗时。
- **物理启示**：LSD 单步蒸馏直接拆除了逐帧扩散的 NFE 延迟墙，使 100M 级 Pocket-TTS 在普通笔记本 CPU 跑出约 $6\times$ 实时流式合成。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-06`）。

</details>

<a id="e17-07"></a>

#### E17-07：`[热身 · 纸笔]` VoxCPM2 非对称 16→48 kHz AudioVAE V2 与半离散 FSQ 容量

**题目**：按式 `(17-12)` 核对 OpenBMB VoxCPM2 的非对称编解码架构：输入 $16\,\mathrm{kHz}$、输出 $48\,\mathrm{kHz}$，编码步幅链 $[2, 5, 8, 8]$、解码步幅链 $[8, 6, 5, 2, 2, 2]$，局部块长 $P = 4$，语义瓶颈采用 512 维、$L = 9$ 级有限标量量化（FSQ）。手算 $R_{\mathrm{enc}}$、$R_{\mathrm{dec}}$、非对称比 $\rho_{\mathrm{asym}}$、潜帧率、LM 块率、奈奎斯特带宽增量与每块 FSQ 比特容量，并用脚本核验随机样本激活的格点数。

<details>
<summary>💡 提示</summary>

1. 奈奎斯特带宽永远是采样率的一半：$f_s / 2$，所以 $16 \to 48\,\mathrm{kHz}$ 对应带宽从 $8\,\mathrm{kHz}$ 扩至 $24\,\mathrm{kHz}$。
2. 512 维、每维 $L=9$ 级 FSQ 的总比特容量为 $512 \log_2 9$。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **非对称步幅与带宽扩展**：
   - 编码下采样 $R_{\mathrm{enc}} = 2 \times 5 \times 8 \times 8 = \mathbf{640}$，解码上采样 $R_{\mathrm{dec}} = 8 \times 6 \times 5 \times 2 \times 2 \times 2 = \mathbf{1{,}920}$。
   - 非对称超分比 $\rho_{\mathrm{asym}} = 1{,}920 / 640 = \mathbf{3.0}$，奈奎斯特上限从 $8.0\,\mathrm{kHz}$ 扩至 $24.0\,\mathrm{kHz}$（净增 **`+16.0 kHz`**）。
2. **帧率对齐与 FSQ 容量**：
   - 瓶颈潜帧率 $16{,}000 / 640 = 48{,}000 / 1{,}920 = \mathbf{25.0\,\mathrm{Hz}}$；经 $P = 4$ 打包后主干块率降至 $25.0 / 4 = \mathbf{6.25\,\mathrm{Hz}}$。
   - 每块 FSQ 容量 $512 \log_2 9 = 512 \times 3.169925 = \mathbf{1{,}623.0\,\mathrm{bits/patch}}$；脚本直通估计实测全部 **`9`** 个离散格点（`{-4..+4}`）均被激活。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：把采样率差 $48 - 16 = 32\,\mathrm{kHz}$ 错当成奈奎斯特带宽增量（忘除以 $2$）。
- **物理启示**：非对称 VAE 把带宽扩展原生吸收进解码端，但 $8\text{–}24\,\mathrm{kHz}$ 高频属于生成式先验补全，不可替代物理高频传感器。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-07`）。

</details>

<a id="e17-08"></a>

#### E17-08：`[核心 · 推导]` 吸收态离散扩散线性与余弦调度及经验掩码率核验

**题目**：按式 `(17-13)`～`(17-14)` 对比吸收态离散扩散的线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$ 与余弦调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}} = \cos(\frac{\pi}{2}\tau_{\mathrm{mask}})$：

1. 手算 $\tau_{\mathrm{mask}} = 0.25$ 处的线性 ELBO 权重 $w_{\mathrm{lin}}(0.25)$、余弦掩码概率 $1 - \bar{\alpha}_{\mathrm{cos}}(0.25)$、余弦 ELBO 权重 $w_{\mathrm{cos}}(0.25)$，以及 $\tau_{\mathrm{mask}} = 0.50$ 处的余弦掩码概率；
2. 在脚本的 $20{,}000$ token 前向加噪抽样上核验线性（$\tau_{\mathrm{mask}} = 0.40$）与余弦（$\tau_{\mathrm{mask}} = 0.50$）的经验掩码率。

<details>
<summary>💡 提示</summary>

1. ELBO 权重通式为 $w(\tau_{\mathrm{mask}}) = -\bar{\alpha}'_{\tau_{\mathrm{mask}}} / (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})$；对余弦调度求导别忘链式法则因子 $\frac{\pi}{2}$。
2. $\cos(\pi/8) \approx 0.92388$，$\sin(\pi/8) \approx 0.38268$，$\cos(\pi/4) = \sqrt{2}/2 \approx 0.70711$。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **解析调度与权重手算**：
   - 线性 $\tau_{\mathrm{mask}} = 0.25$：$\bar{\alpha}'_{\tau_{\mathrm{mask}}} = -1$，$1 - \bar{\alpha}_{0.25} = 0.25 \implies w_{\mathrm{lin}}(0.25) = 1 / 0.25 = \mathbf{4.0}$。
   - 余弦 $\tau_{\mathrm{mask}} = 0.25$：掩码概率 $1 - \cos(\pi/8) = 1 - 0.92388 = \mathbf{0.0761}$；导数 $-\bar{\alpha}'_{0.25} = \frac{\pi}{2}\sin(\pi/8) \approx 0.60111 \implies w_{\mathrm{cos}}(0.25) = 0.60111 / 0.07612 = \mathbf{7.8969}$。
   - 余弦 $\tau_{\mathrm{mask}} = 0.50$：掩码概率 $1 - \cos(\pi/4) = 1 - 0.70711 = \mathbf{0.2929}$。
2. **20,000 token 蒙特卡洛验算**：
   - 线性 $\tau_{\mathrm{mask}} = 0.40$ 经验掩码率 **`0.4037`**（理论 `0.4000`）；余弦 $\tau_{\mathrm{mask}} = 0.50$ 经验掩码率 **`0.2946`**（理论 `0.2929`），偏差分别约为 1.07 和 0.53 个标准误。这里按独立抽样计算，掩码概率为 $p$ 时，经验比例的标准误为 $\sqrt{p(1-p)/20000}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：把余弦求导漏乘 $\frac{\pi}{2}$，或者混淆 $\bar{\alpha}_{\tau_{\mathrm{mask}}}$（留存率）与 $1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}$（掩码率）。
- **物理启示**：余弦调度在低噪声收尾区保持较低掩码率与更高 ELBO 权重，把精修算力集中在声学细节定型阶段。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-08`）。

</details>

<a id="e17-09"></a>

#### E17-09：`[实验 · 零 GPU]` 并行迭代解蔽步数曲线与置信度、负熵及随机策略对比

**题目**：运行 `chapter16_experiments.py`，在长度 $L = 64$、词表 $V = 12$ 的局部耦合声学 token 序列上（12 组随机种子平均），使用余弦进度表执行并行吸收态离散扩散逆向解蔽。记录置信度策略在步数 $S \in \{1, 2, 4, 8, 16\}$ 下的 token 准确率曲线，并在固定 $S = 8$ 步时横向对比置信度、式 `(17-15)` 负熵与随机解蔽三种策略。

<details>
<summary>💡 提示</summary>

1. 观察准确率随 $S$ 增长时，拐点并非均匀线性上升，而是集中在 $S = 2 \to 4$ 发生陡峭相变。
2. 想想看：为什么先锁定高把握锚点，能帮下一轮把邻近模糊位的条件分布收紧？

</details>

<details>
<summary>🔑 关键一步</summary>

1. **步数相变曲线（置信度优先）**：
   - $S = 1$（一次性独立全预测）：**`0.4779`**；$S = 2$：**`0.7240`**；$S = 4$：**`0.9909`**（关键拐点！）；$S = 8$：**`0.9961`**；$S = 16$：**`1.0000`**。
2. **同等 8 步三策略横向对比**：
   - 置信度优先 **`0.9961`** $>$ Omni-Diffusion 负熵优先 **`0.8503`** $>$ 盲目随机解蔽 **`0.6901`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：误以为“离散扩散可以像单步流蒸馏一样强压到 $S=1$”——没有条件耦合传递的 $S=1$ 会直接跌回 `47.8%` 并引发严重音素拼缝（回听 16-C 音频对照）。
- **物理启示**：在 4–8 步以上配合确定性引导顺序，才能以少量双向迭代换取接近 $100\%$ 的局部声学一致。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-09`）。

</details>

<a id="e17-10"></a>

#### E17-10：`[实验 · 零 GPU]` Omni-Diffusion 尾段位置惩罚与 LLaDA-TTS 零样本词级编辑

**题目**。运行 `chapter16_experiments.py` 比较两例。（1）对 $L=140$ 的序列执行线性 10 步负熵解蔽。采用式 `(17-17)` 的教学模型，在 $i\ge100$ 处使用 $\gamma_p=0.5$ 的惩罚，测量末尾 40 个 token 的平均解蔽轮次变化。（2）对 $L=100$ 的序列，按 LLaDA-TTS 替换协议在词跨度 $[40,52)$ 左右各留 $C=5$ 个 token。手算掩码总数，再核对 8 步局部重绘后的外部改动数和编辑区准确率。

<details>
<summary>💡 提示</summary>

1. 替换跨度 $[40, 52)$ 本身长 $52 - 40 = 12$ 个 token，左右各扩 $C = 5$ 个 token 形成闭开区间 $[35, 57)$。
2. 位置惩罚把 $i \ge 100$ 的负熵得分整体拉低，从而在排序选 top-$K$ 时自然把末尾推迟到后期轮次。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **式 `(17-17)` 的教学版尾段惩罚**。
   - 无惩罚（$\gamma_p = 0.0$）时，末尾 40 个 token 平均在第 **`4.725`** 步解蔽。
   - 取 $\gamma_p = 0.5$ 后，平均解蔽轮次为 **`7.900`**，比无惩罚时晚 3.175 步。
2. **LLaDA-TTS 零样本替换编辑**：
   - 掩码区间扩展为 $[40-5,\, 52+5) = [35, 57)$，共 **$12 + 2 \times 5 = 22$** 个掩码 token；其余 $78$ 个上下文完全冻结。
   - 8 步双向重绘后：外部改动数精确为 **`0`**，编辑区还原准确率达 **`1.0`（$100\%$）**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：只扩一侧裕量或忘记把左右两翼各加 $5$（误算成 $12 + 5 = 17$ 个 token）。
- **物理启示**：冻结左右上下文并预留协同发音过渡裕量，是离散扩散在原位局部重绘上显著胜过单向 AR 的核心结构优势。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-10`）。

</details>

<a id="e17-11"></a>

#### E17-11：`[核心 · 推导]` 块扩散流式 KV 缓存加速与双极限退化自检

**题目**：在提示长度 $L_p = 32$、生成长度 $L = 128$、帧率 $12.5\,\mathrm{Hz}$ 下，按式 `(17-16)`：（1）先手算全序列离散扩散（$S_{\mathrm{full}} = 32$）与块扩散（块长 $B_{\mathrm{blk}} = 16$、每块 $S_{\mathrm{blk}} = 4$ 步）的总注意力计算对数之比；（2）再运行脚本对比两者及纯自回归基线的 TTFA，并在 $L = 64$ 上检验 $B = 1, S_{\mathrm{blk}} = 1$（退化至 AR）与 $B = L, L_p = 0$（退化至全序列扩散）的双极限误差。

<details>
<summary>💡 提示</summary>

1. $L = 128, B_{\mathrm{blk}} = 16$ 共有 $N_b = 8$ 块；块 $b = 0, \dots, 7$ 每次可见的历史加当前长度为 $48, 64, \dots, 160$，等差数列求平均即 $(48 + 160)/2 = 104$。
2. 全序列扩散首包延迟覆盖全部 $32$ 步全局前向，块扩散首包只需完成第 0 块（$b=0$）的 $4$ 步。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **总注意力配对数手算**：
   - 全序列扩散：$\mathcal{C}_{\mathrm{full}} = 32 \times (32 + 128)^2 = 32 \times 25{,}600 = \mathbf{819{,}200}$。
   - 块扩散：$8$ 块等差求和 $\sum_{b=0}^{7}(48 + 16b) = 8 \times 104 = 832$，乘以 $S_{\mathrm{blk}}B_{\mathrm{blk}} = 64$ 得 $\mathcal{C}_{\mathrm{block}} = \mathbf{53{,}248}$。
   - 计算量削减倍数：$819{,}200 / 53{,}248 = \mathbf{15.38\times}$。
2. **流式 TTFA 与双极限自检（脚本核验）**：
   - TTFA：全序列扩散 **`455.68 ms`** → 块扩散 **`17.23 ms`**（加速 **`26.45×`**，紧追纯 AR 的 **`4.01 ms`**）。
   - 双极限误差：$B=1, S_{\mathrm{blk}}=1$ 相对纯 AR 总延迟偏差精确为 **`0.0`**；$B=L, L_p=0$ 相对全序列扩散 TTFA 偏差精确为 **`0.0`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：把块索引从 $b=1$ 开始代入 $(b+1)B_{\mathrm{blk}}$，或忘记首块计算仍要包含提示长度 $L_p = 32$。
- **物理启示**：块扩散以单一块长超参连续贯通了自回归流式与双向并行扩散两端。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-11`）。

</details>

<a id="e17-12"></a>

#### E17-12：`[挑战 ★ · 实验]` VRPO 离散扩散 DPO-ELBO 损失与解析梯度有限差分检验

**题目**：运行 `chapter16_experiments.py` 的 `E17-12` 模块：在 $N_{\mathrm{mc}} = 4$ 组蒙特卡洛掩码实现（$\tau_{\mathrm{mask}} \in \{0.2, 0.4, 0.6, 0.8\}$）、序列长 $L = 6$、词表 $V = 5$、偏好温度 $\beta_{\mathrm{DPO}} = 0.15$（固定种子 `1512`）下，依据式 `(17-19)`～`(17-21)` 计算离散扩散 DPO-ELBO 损失值与偏好优势边际 $\hat{\Delta}_{\mathrm{ELBO}}$，并以步长 $\epsilon = 10^{-6}$ 的中心有限差分核验胜出与落败策略 logits 的解析梯度最大绝对误差。

<details>
<summary>💡 提示</summary>

1. 先核对标量损失关系：已知 $\hat{\Delta}_{\mathrm{ELBO}}$ 与 $\beta_{\mathrm{DPO}} = 0.15$，可用 $\ln(1 + e^{-\beta \hat{\Delta}})$ 手算交叉复验 $\mathcal{L}_{\mathrm{DPO\text{-}E}}$。
2. 胜出样本 $\mathbf{y}_w$ 与落败样本 $\mathbf{y}_l$ 的梯度只差一个正负号，且均被二值掩码 $m_{k,i}$ 门控——未掩码位梯度恒为零。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **损失与边际交叉验算**：
   - 脚本代入四组掩码实现算得偏好优势边际 $\hat{\Delta}_{\mathrm{ELBO}} = \mathbf{-1.105607}$。
   - 手算验证损失：$\beta_{\mathrm{DPO}}\hat{\Delta} = 0.15 \times (-1.105607) = -0.165841 \implies \ln(1 + e^{+0.165841}) = \mathbf{0.779502}$。
2. **中心有限差分梯度校验**：
   - 对胜出 logits 3 组抽检坐标与落败 logits 2 组抽检坐标逐一比对式 `(17-21)` 解析梯度与 $[f(u+\epsilon)-f(u-\epsilon)]/(2\epsilon)$，最大绝对误差仅 **`8.79e-11`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：忘记给每个掩码位乘上调度权重 $w(\tau_{\mathrm{mask},k}) = 1/\tau_{\mathrm{mask},k}$ 或漏除 $N_{\mathrm{mc}}$，导致梯度量级漂移。
- **物理启示**：有限差分校验确认离散扩散偏好反传梯度的精确性，是部署 VRPO 方差缩减的可靠基座。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-12`）。

</details>

<a id="e17-13"></a>

#### E17-13：`[挑战 ★ · 实验]` VRPO 固定预算方差缩减与非线性琴生偏差实证

**题目**：运行 `chapter16_experiments.py` 的 `E17-13` 模块，在固定预算 $N_{\mathrm{mc}} = n_{\tau_{\mathrm{mask}}} \times n_{\mathrm{mask}} = 8$（$L = 16, \beta_{\mathrm{DPO}} = 0.25$、240 次试验、种子 `1513`）下，按式 `(17-18)` 与 `(17-22)`～`(17-23)` 对比三组方案的偏好边际方差与琴生偏差 $|\mathbb{E}[\hat{\mathcal{L}}] - \mathcal{L}_{\mathrm{exact}}|$：

1. 朴素分配 $1 \times 8$；
2. VRPO 最优分配 $8 \times 1$；
3. VRPO 对偶配对：扩散时间 $\tau_{\mathrm{mask}}$ 与 $1 + \epsilon_{\tau_{\mathrm{mask}}} - \tau_{\mathrm{mask}}$ 互补，且掩码均匀随机数 $\mathbf{u}$ 与 $\mathbf{1}-\mathbf{u}$ 反向偶合。

<details>
<summary>💡 提示</summary>

1. 用全方差公式 `(17-22)` 先做定性预判：内层掩码项除以总预算 $N_{\mathrm{mc}} = 8$ 不变，唯有拉大 $n_{\tau_{\mathrm{mask}}}$ 才能压低外层时间方差。
2. 已知 $8 \times 1$ 方差与对偶相关系数 $\rho$，用式 `(17-23)` 的 $(1 + \rho)$ 估算对偶方差，看看是否与实测一致。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **预算重配收益（$1 \times 8 \to 8 \times 1$）**：
   - 朴素 $1 \times 8$ 仅采 1 个时间步，偏好边际方差高达 **`3.4186`**，琴生偏差达 **`0.02284`**。
   - 改为 VRPO 最优 $8 \times 1$ 后，方差立即骤降至 **`0.9498`**（缩小 `3.60×`），琴生偏差降至 `0.00820`。
2. **对偶配对二次压降**：
   - 引入互补对偶配对后，成对样本呈现显著负相关 **$\rho = -0.4769$**，总方差压至 **`0.5753`**（相对朴素方案累计降噪 **`5.94×`**），琴生偏差骤降至 **`0.00356`**（缩减 **`6.4×`**）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：误把 $n_{\tau_{\mathrm{mask}}} \times n_{\mathrm{mask}}$ 的对称采样当成“增加了 2 倍算力”——实际上 $4$ 对对偶样本总计仍是 $8$ 次前向，算力预算丝毫未增。
- **物理启示**：在同等显存与算力下，“时间步拉满 + 对偶配对”是稳住离散扩散 RL/DPO 训练的零成本利器。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-13`）。

</details>

<a id="e17-14"></a>

#### E17-14：`[挑战 ★ · 推导与实验]` 连续时间吸收态 ELBO 双 token 精确零间隙与互信息定理

**题目**：运行 `chapter16_experiments.py` 的 `E17-14` 模块：在强相关 $4 \times 4$ 双 token 联合分布 $p(x_1, x_2)$（主对角概率 $0.34, 0.22, 0.14, 0.06$，其余非对角概率之和 $0.24$）上，计算精确联合熵 $H(X_1, X_2)$ 与互信息 $I(X_1; X_2)$。随后以 400 点高斯—勒让德数值求积计算式 `(17-24)`～`(17-25)` 的连续时间吸收态 ELBO：分别检验线性与余弦调度下贝叶斯最优去噪器的 ELBO 间隙，并核验忽略耦合的独立分解模型的 ELBO 超额量是否严格等于互信息。

<details>
<summary>💡 提示</summary>

1. 回顾式 `(17-25)` 的换元技巧 $u = \bar{\alpha}_{\tau_{\mathrm{mask}}}$：只要调度严格单调从 $1$ 降到 $0$，导数因子 $-\bar{\alpha}'_{\tau_{\mathrm{mask}}}\,\mathrm{d}\tau_{\mathrm{mask}}$ 自动变成 $\mathrm{d}u$，因此积分结果完全不依赖调度形状。
2. 独立分解模型把条件熵 $H(X_1\mid X_2)$ 错估为边缘熵 $H(X_1)$，由 $H(X_1) + H(X_2) - H(X_1, X_2) = I(X_1; X_2)$ 即可预判超额量。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **信息论基准值**：
   - 精确联合熵 $H(X_1, X_2) = \mathbf{2.044659\,\mathrm{nats}}$，互信息 $I(X_1; X_2) = \mathbf{0.521609\,\mathrm{nats}}$。
2. **连续时间 ELBO 零间隙与独立超额校验**：
   - 贝叶斯最优去噪器下，线性调度间隙精确为 **`0.0`**、余弦调度间隙为 **`8.88e-16`**（机器零），证实连续时间吸收态 ELBO 严格紧致且与调度无关。
   - 忽略耦合的独立分解模型的负 ELBO 升至 **`2.566268 nats`**，超出联合熵的松弛量 $2.566268 - 2.044659 = \mathbf{0.521609\,\mathrm{nats}}$，与互信息偏差精确为 **`0.0`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **⚠️ 常见错误陷阱**：误以为连续时间下余弦调度能给贝叶斯最优去噪器带来更紧的理论下界——实际上理论下界完全相同，余弦调度的优势体现在**有限离散采样步数与神经函数近似**阶段。
- **物理启示**：离散扩散逼近似然下界的成败，本质上取决于双向网络捕获跨 token 互信息的能力。
- **💻 零 GPU 复现**：`.venv/bin/python -m codes.chapters.ch16.chapter16_experiments`（核对输出键 `E17-14`）。

</details>

---

## 延伸阅读与核心文献

1. Liu, Z., Guo, Y., & Yu, K. (2023). *DiffVoice: Text-to-Speech with Latent Diffusion*. IEEE ICASSP, `arXiv:2304.11750`.
2. Baas, M., van Niekerk, B., & Kamper, H. (2023). *Voice Conversion With Just Nearest Neighbors* (kNN-VC, MIT). Interspeech 2023, `arXiv:2305.18975`.
3. Liu, R., Xi, J., Jiang, Z., & Li, H. (2023–2024). *FluentEditor: Text-based Speech Editing by Considering Acoustic and Prosody Consistency* (`arXiv:2309.11725`); *FluentEditor2: Text-based Speech Editing by Modeling Multi-Scale Acoustic and Prosody Consistency* (`arXiv:2410.03719`).
4. Vyas, A., Shi, B., Le, M., Tjandra, A., Wu, Y.-C., et al. (Meta, 2023). *Audiobox: Unified Audio Generation with Natural Language Prompts*. `arXiv:2312.15821`.
5. Boffi, N. M., Albergo, M. S., & Vanden-Eijnden, E. (2024–2025). *Flow map matching with stochastic interpolants: A mathematical framework for consistency models* (`arXiv:2406.07507`); *How to build a consistency model: Learning flow maps via self-distillation* (LSD, NeurIPS 2025, `arXiv:2505.18825`).
6. Sahoo, S. S., Arriola, M., Schiff, Y., Gokaslan, A., Marroquin, E., et al. (2024). *Simple and Effective Masked Diffusion Language Models* (MDLM, Apache-2.0). NeurIPS 2024, `arXiv:2406.07524`.
7. Lee, K., Kim, D. W., Kim, J., Chung, S., & Cho, J. (2025). *DiTTo-TTS: Diffusion Transformers for Scalable Text-to-Speech without Domain-Specific Factors*. ICLR 2025, `arXiv:2406.11427`.
8. Meng, L., Zhou, L., Liu, S., Chen, S., Han, B., Hu, S., Liu, Y., Li, J., Zhao, S., Wu, X., Meng, H., & Wei, F. (2024). *Autoregressive Speech Synthesis without Vector Quantization* (MELLE). `arXiv:2407.08551`.
9. Zhou, C., Yu, L., Babu, A., et al. (2024). *Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model*. `arXiv:2408.11039`.
10. Turetzky, A., Shabtay, N., Shechtman, S., et al. (2024). *Speech Synthesis From Continuous Features Using Per-Token Latent Diffusion* (SALAD). `arXiv:2410.16048`.
11. Liu, S. (2024). *Zero-shot Voice Conversion with Diffusion Transformers* (Seed-VC, GPL-3.0). `arXiv:2411.09943`.
12. Jia, D., Chen, Z., Chen, J., Du, C., Wu, J., et al. (ByteDance Seed, 2025). *DiTAR: Diffusion Transformer Autoregressive Modeling for Speech Generation*. `arXiv:2502.03930`.
13. Zhang, X., Zhang, X., Peng, K., Tang, Z., Manohar, V., et al. (2025). *Vevo: Controllable Zero-Shot Voice Imitation with Self-Supervised Disentanglement* (Amphion, MIT code; pretrained weights CC-BY-NC-4.0 via Emilia). ICLR 2025, `arXiv:2502.07243`.
14. Nie, S., Zhu, F., You, Z., Zhang, X., Ou, J., et al. (2025). *Large Language Diffusion Models* (LLaDA, MIT). `arXiv:2502.09992`.
15. Wang, H., Liu, S., Meng, L., Li, J., Yang, Y., et al. (Microsoft Research, 2025). *FELLE: Autoregressive Speech Synthesis with Token-Wise Coarse-to-Fine Flow Matching*. `arXiv:2502.11128`.
16. Wang, G., Schiff, Y., Sahoo, S. S., & Kuleshov, V. (2025). *Remasking Discrete Diffusion Models with Inference-Time Scaling* (ReMDM). `arXiv:2503.00307`.
17. Arriola, M., Gokaslan, A., Chiu, J. T., Yang, Z., Qi, Z., et al. (2025). *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* (BD3-LM, Apache-2.0). ICLR 2025, `arXiv:2503.09573`.
18. Zhu, F., Wang, R., Nie, S., Zhang, X., Wu, C., et al. (2025). *LLaDA 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models* (VRPO). `arXiv:2505.19223`.
19. Zhou, J., Chen, H., Zhao, S., Kang, J., Li, J., Wang, E., Guo, Y., Sun, H., Wang, H., Kong, A., Qin, Y., & Li, X. (2025). *DIFFA: Large Language Diffusion Models Can Listen and Understand*. `arXiv:2507.18452`.
20. Peng, Z., Yu, J., Wang, W., Chang, Y., Sun, Y., Dong, L., Zhu, Y., Xu, W., Bao, H., Wang, Z., Huang, S., Xia, Y., & Wei, F. (Microsoft Research, 2025). *VibeVoice Technical Report*. `arXiv:2508.19205`.
21. Rouard, S., Orsini, M., Roebel, A., Zeghidour, N., & Défossez, A. (Kyutai, 2025/2026). *Continuous Audio Language Models* (CALM & Pocket-TTS). ICLR 2026, `arXiv:2509.06926`.
22. Wang, M., Liu, Z., Jin, Z., Sun, G., Zhang, C., & Woodland, P. C. (2025). *Audio-Conditioned Diffusion LLMs for ASR and Deliberation Processing* (Whisper-LLaDA). `arXiv:2509.16622`.
23. Yan, C., Wu, B., Yang, P., Tan, P., Hu, G., et al. (StepFun, 2025). *Step-Audio-EditX Technical Report* (Apache-2.0). `arXiv:2511.03601`.
24. Qwen Team (2026). *Qwen3-TTS Technical Report*. `arXiv:2601.15621`.
25. Zhou, J., Cheng, X., Zhao, S., Jia, Y., Liu, C., Zeng, K., Cai, X., & Qin, Y. (2026). *DIFFA-2: A Practical Diffusion Large Language Model for General Audio Understanding*. `arXiv:2601.23161`.
26. Li, L., Long, Z., Shen, Y., Gao, H., Cao, H., Sun, X., Shan, C., He, R., & Fu, C. (2026). *Omni-Diffusion: Unified Multimodal Understanding and Generation with Masked Discrete Diffusion*. `arXiv:2603.06577`.
27. Fan, X., Xie, H., Zou, W., & Chen, Y. (BRVoice Team, 2026). *LLaDA-TTS: Unifying Speech Synthesis and Zero-Shot Editing via Masked Diffusion Modeling*. `arXiv:2603.26364`.
28. Tian, Z., Yang, B., Liu, Z., Zhang, J., Yuan, R., et al. (2026). *Audio-Omni: Extending Multi-modal Understanding to Versatile Audio Generation and Editing*. `arXiv:2604.10708`.
29. Zhou, Y., Zeng, G., Liu, X., Li, X., Yu, R., Gui, J., Wu, J., Wang, Z., et al. (OpenBMB, 2026). *VoxCPM2 Technical Report*. `arXiv:2606.06928`.
30. Singh, H., Singh, A. P., & Mathur, N. (2026). *FlowEdit: Associative Memory for Lifelong Pronunciation Adaptation in Flow-Matching TTS*. `arXiv:2606.20518`.
31. Khurdula, H. V., Singh, A. K., Khemlani, Y. D., & Agarwal, V. (2026). *Audio-Native Speech Recognition with a Frozen Discrete-Diffusion Language Model*. `arXiv:2607.13013`.
32. DiffusionGemma Team, Taïga, A. A., Assiene, J., Calandriello, D., Chaabouni, R., et al. (Google DeepMind, 2026). *DiffusionGemma Technical Report*. `arXiv:2608.00146`.
