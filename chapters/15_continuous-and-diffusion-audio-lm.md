# 第 15 章 扩展专题 Ⅱ：无 Tokenizer 连续潜空间与离散扩散音频语言模型

🌐 **简体中文** ｜ [English](../chapters_en/15_continuous-and-diffusion-audio-lm.md)

回望第 3～8 章走过的技术主线，绝大多数主流语音与全模态大模型都建立在两条默契的前提之上：其一，连续声波必须先经向量量化或标量量化压成离散 token，语言模型才能用熟悉的交叉熵与 `softmax` 建模；其二，音频生成必须严格沿着时间轴从左到右逐帧自回归推进。这两条前提成就了 Mimi、Moshi、CosyVoice 与 Qwen3-Omni 等一代工程旗舰，但也同时在声学保真度、长时稳定性、并行吞吐与局部编辑能力上筑起了结构性天花板。

本章作为前沿扩展专题 Ⅱ，系统剖析第 1 章确立的**范式 F（Paradigm F）**，从两个正交维度突破上述束缚。第一条路线取消离散量化瓶颈，让语言模型直接预测连续声学潜向量，代表系统为 **MELLE、Kyutai CALM / Pocket-TTS、Microsoft VibeVoice 与 OpenBMB VoxCPM2**。

第二条路线则把自回归主干替换为双向**吸收掩码离散扩散模型（MDM / dLLM）**，代表系统包括 **DIFFA / DIFFA-2、LLaDA-TTS 与 Omni-Diffusion**。围绕该路线，本章还将深入剖析降低流式首包延迟的**块扩散（Block Diffusion）**与扩散偏好对齐算法 **VRPO**。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 3（Gate 3）**，默认读者已掌握第 0 章的连续流匹配、高斯似然与 KL 散度，第 3 章的 RVQ/FSQ 编解码器，第 6 章的流式与掩码 TTS，第 11 章的离线偏好优化 DPO，以及第 12 章的少步流蒸馏思想。正文采用双轨编排：**§15.1～§15.3** 为核心主干，首遍阅读可跳过标有 [★★ 进阶选读] 的 **§15.4**。本章系统归口 **MELLE、CALM/Pocket-TTS、VibeVoice、VoxCPM2、DIFFA/DIFFA-2、LLaDA-TTS、Omni-Diffusion 与 VRPO**；连续时间吸收态 ELBO 的完整测度与生成器证明见[附录 C §21.2](21_appendix-advanced-math.md#sec-21-2)。全部 14 道零 GPU 纯 NumPy 实验位于 [`chapter15_experiments.py`](../codes/chapters/ch15/chapter15_experiments.py)，配套 6 段确定性试听音频由 [`generate_ch15_audio.py`](../codes/chapters/ch15/examples/generate_ch15_audio.py) 生成。

| 阅读轨道 | 建议覆盖范围 | 跳过或按需查阅部分 |
|---|---|---|
| **算法与架构工程师主干** | §15.1 → §15.2（连续潜空间与 $\sigma$-VAE/LSD/非对称 VAE）→ §15.3（离散扩散、块扩散与 VRPO）→ §15.5 | 首遍可跳过 §15.4 [★★] 与附录 C §21.2 |
| **前沿研究者全章深读** | 全章通读，结合 `E15-01`～`E15-14` 与 6 段试听音频复核所有闭式界 | 按需联动第 11 章 §11.3、第 12 章 §12.4 与附录 C §21.2 |

---

<a name="sec-15-1"></a>

## 15.1 为何突破离散 Tokenizer：量化天花板、多码本开销与范式 F 全景

<a name="sec-15-1-1"></a>

### 15.1.1 物理与信息论直觉：离散音频 Tokenizer 的三重结构性代价

把声波压成离散 token，就像把一幅油画强行转成有限色板的马赛克拼图。只要格子够密、色板够大，远看依然栩栩如生；可一旦为了迎合语言模型的上下文窗口而缩减帧率与码本数，三类根植于离散化本身的代价便会同时显现。

第一重代价是**不可逆的速率-失真量化天花板**。任何以帧率 $f_r$ 和 $Q$ 层码本（每层词表 $V_q$）工作的离散编解码器，其每帧信息容量被严格锁死在 $\sum_{q=1}^{Q}\log_2 V_q$ 比特以内。单码本超低码率方案如第 3 章的 $12.5\ \mathrm{Hz}$、$175\ \mathrm{bps}$ 语音 token，虽便于文本对齐，却丢弃了细腻气声、混响空间感、叠音与高频擦音，迫使声码器凭空补全声学细节。

第二重代价是**多码本展开带来的延迟与显存带宽墙**。为冲破单码本音质天花板，工程上通常把码本叠到 $Q = 8$ 或 $Q = 16$ 层。然而这立刻把难题抛回语言模型侧：若将 $Q$ 层展平为一维序列，上下文长度直接膨胀 $Q$ 倍，自注意力算力暴涨 $Q^2$ 倍；若采用第 4 章的延迟模式（Delay Pattern），则至少引入 $Q - 1$ 帧固有延迟；若引入深度变换器（Depth Transformer）或多 token 预测模块（MTP），则每帧必须串联多次小矩阵访存，在低批量推理下受困于显存带宽瓶颈。

第三重代价是**语义与声学的内生张力及码本坍缩**。离散编码器在训练期常依赖直通估计器（STE）跨越不可微的最近邻查找，极易出现死码与梯度方向偏差；即便借助 Mimi 的 Split-RVQ 并行分支或 FSQ 隐式格点（详见第 3 章 §3.2～§3.3），离散 token 仍强制把连续平滑的基频与共振峰演化切碎为硬跳变索引，放大了细微韵律与声调的表达损耗。

下面通过一个极简手算例直观比较连续潜空间与离散多码本的账本（对应实验 `E15-01`）。考虑 $24\ \mathrm{kHz}$ 语音、$12.5\ \mathrm{Hz}$ 帧率（每帧 $80\ \mathrm{ms}$，压缩比 $1{,}920\times$）的一段 $10\ \mathrm{s}$ 语音（共 $125$ 帧）：

1. **离散 8 码本 RVQ（Mimi 默认口径，$V_q = 2{,}048$）**：每码 $11\ \mathrm{bit}$，每帧承载 $8 \times 11 = 88\ \mathrm{bit}$，码率为 $12.5 \times 88 = 1{,}100\ \mathrm{bps}$。展平序列长达 $125 \times 8 = 1{,}000$ token；采用延迟模式需额外付出 $(8 - 1) \times 80 = 560\ \mathrm{ms}$ 对齐滞后。
2. **连续高斯潜向量（CALM 语音口径，$D = 32$ 维）**：每帧仅占语言模型 **1 个序列位置**（$10\ \mathrm{s}$ 仅 $125$ 帧，比展平离散流短 $8\times$），且零深度子网延迟。设连续潜通道信噪比为 $20\ \mathrm{dB}$（线性信噪比 $\mathrm{SNR} = 100$），由香农高斯信道容量公式可得每帧有效容量与等效码率：

$$\begin{aligned}
C_{\mathrm{frame}} &= \frac{D}{2}\log_2\!\bigl(1 + \mathrm{SNR}\bigr) = 16 \times \log_2(101) \approx 106.53\ \mathrm{bits/frame}, \\
R_{\mathrm{cont}} &= f_r\,C_{\mathrm{frame}} \approx 1{,}331.6\ \mathrm{bps}
\end{aligned} \tag{15-1}$$

在不增加语言模型步数、也不引入多码本延迟的前提下，单个 $32$ 维连续潜向量已拥有 $1.211\times$ 于 8 码本 RVQ 的信息容量，并且保留了端到端可微的平滑流形几何。

<a name="sec-15-1-2"></a>

### 15.1.2 范式 F 的两条技术路线与跨范式坐标

跳出“离散 token + 从左到右自回归”的双重定式后，2024～2026 年的范式 F 清晰分化出两条互补的前沿主线：

- **路线 F-A（无 Tokenizer 连续潜空间自回归与局域扩散）**：保留因果主干对可变时长与流式输出的天然亲和，但彻底移除离散 VQ/RVQ 瓶颈，改为由主干隐状态 $\mathbf{h}_t$ 驱动连续分布采样头——包括变分高斯头（MELLE）、1 步拉格朗日自蒸馏流映射头（CALM / Pocket-TTS）、逐 token 扩散头（SALAD / VibeVoice）以及局域块流匹配头（DiTAR / VoxCPM2）。
- **路线 F-B（吸收掩码离散扩散音频与全模态语言模型）**：改变序列生成范式本身，将单向因果注意力改为双向自注意力，在扩散连续时间 $\tau \in [0, 1]$ 上把目标 token 逐步替换为吸收态 `[MASK]`，推理时在固定步数 $S \ll L$ 内并行解蔽并迭代重掩码。代表模型涵盖理解型 **DIFFA / DIFFA-2**、语音合成与零样本编辑统一的 **LLaDA-TTS**，以及首个文本/语音/图像统一离散扩散全模态模型 **Omni-Diffusion**。

下表将范式 F 两条路线与前文详述的范式 C、D、E 放在同一坐标系中对比（范式 C/D/E 细节见第 4 章）：

| 维度 | 范式 C/D（单流/多流离散 AR） | 范式 E（Thinker–Talker 解耦） | 路线 F-A（无 Tokenizer 连续潜空间 LM） | 路线 F-B（吸收掩码离散扩散 LM） |
|---|---|---|---|---|
| **音频表征** | 单/多码本 RVQ / Split-RVQ | 连续输入 + 多码本 RVQ 输出 | 连续梅尔谱或连续 AudioVAE / $\sigma$-VAE | 离散语音/多模态 token + `[MASK]` 吸收态 |
| **序列化方式** | 左到右自回归（需延迟或深度网） | Thinker 文本流 + Talker 因果解码 | 因果主干 + 逐帧/逐块连续生成头 | 全序列双向并行解蔽，或半自回归**块扩散** |
| **量化天花板** | 受码率与码本层数硬限制 | 输出端仍受离散 Codec 制约 | **无离散 VQ 瓶颈**（可原生输出 48 kHz） | 存在离散 token 瓶颈，但无需多码本深度展开 |
| **核心新挑战** | 码本坍缩、深度访存与长程漂移 | 双 KV 缓存调度与跨系统对齐 | **连续暴露偏差**、多峰模糊与采样 NFE | 变长流式约束、ELBO 近似与 **VRPO 对齐** |
| **局域声学编辑** | 因果掩码无法看右侧声学上下文 | 仅支持重合成，难以无缝插改 | 局部流匹配可修复，但主干仍单向 | **原生零样本无缝插删替换**（双向上下文） |
| **代表旗舰** | GLM-4-Voice、Moshi、MiMo-Audio | Qwen3/3.5-Omni、MiniCPM-o 4.5 | MELLE、CALM/Pocket-TTS、VibeVoice、VoxCPM2 | DIFFA-2、LLaDA-TTS、Omni-Diffusion |

<a name="sec-15-1-3"></a>

### 15.1.3 失效边界

> **本节失效边界**：抛弃离散 token 并不意味着“免费午餐”。若任务核心需求是极低码率通信（如 `< 500 bps` 弱网语音传输）或依赖成熟文本推理引擎的无改动词表复用（直接接入标准 `vLLM` 离散采样内核），传统低帧率离散编解码器（第 3 章）在工程兼容性上依然占优；盲目改用未加噪声正则化的连续自回归架构，反而在长句上暴露出比离散采样更剧烈的漂移失稳。

---

<a name="sec-15-2"></a>

## 15.2 无 Tokenizer 连续潜空间音频语言模型（MELLE、CALM、VibeVoice、VoxCPM2）

当语言模型不再输出词表上的离散概率分布，而是直接输出连续向量 $\mathbf{z}_t \in \mathbb{R}^{D}$ 时，三个在离散模型中几乎被掩盖的数学问题会迎面扑来：第一，**单峰均值回归模糊与帧停滞**（为什么不能只用 $L_2$ 回归预测下一帧）；第二，**开环连续暴露偏差**（微小预测误差如何在几十秒后把状态推出声学流形）；第三，**多峰分布采样的步数延迟**（如何避免每帧跑 20 步扩散把实时率拖垮）。本节依次剖析四座里程碑系统，展示学术界与工业界如何逐一破解这三道关卡。

<a name="sec-15-2-1"></a>

### 15.2.1 连续自回归高斯似然与 MELLE 变分频谱通量（`arXiv:2407.08551`）

#### 1. 物理直觉：为何纯 MSE 回归会陷入“模糊复读”

语音声学轨迹在每一帧都具备高度多峰性——同一个音节可以用略高或略低的基频、偏亮或偏暗的音色发出来。如果用一个确定性回归头去最小化均方误差 $\|\hat{\mathbf{y}}_t - \mathbf{y}_t\|_2^2$，最优解是所有可能合法声学帧的**条件期望均值**，在频谱上表现为共振峰被涂抹变宽、听感发闷。更棘手的是，相邻声学帧高度自相关（$10\ \mathrm{ms}$ 梅尔谱相邻帧极其接近），模型很容易学会一条偷懒捷径：把上一帧 $\mathbf{y}_{t-1}$ 几乎原封不动地抄写到第 $t$ 帧，从而在开环生成时陷入长音卡死（帧停滞）。

微软亚洲研究院与香港中文大学提出的 **MELLE**（Meng 等，`arXiv:2407.08551`）率先打破离散编解码器垄断：它采用单阶段因果 Transformer，直接以连续梅尔谱帧 $\mathbf{y}_t \in \mathbb{R}^{d_{\mathrm{mel}}}$ 为自回归单元，用**变分对角高斯采样头**恢复发声多样性，并用**频谱通量损失（Spectrogram Flux Loss）**打破帧停滞。

#### 2. 极小手算玩具例：对角高斯 NLL 退化与停滞抄写惩罚

设某帧 4 维潜目标 $\mathbf{z}_t = [1.2, -0.4, 0.8, -0.6]^\top$，模型预测均值 $\boldsymbol{\mu}_t = [1.0, -0.5, 0.6, -0.3]^\top$，并给出各向同性标准差 $\sigma = 0.5$（即方差 $\sigma^2 = 0.25$）。先算平方误差和：

$$\|\mathbf{z}_t - \boldsymbol{\mu}_t\|_2^2 = 0.2^2 + 0.1^2 + 0.2^2 + (-0.3)^2 = 0.04 + 0.01 + 0.04 + 0.09 = 0.18$$

将其代入 4 维对角高斯负对数似然公式，可得：

$$-\ln \mathcal{N}(\mathbf{z}_t; \boldsymbol{\mu}_t, 0.25\,\mathbf{I}_4) = \frac{4}{2}\ln(2\pi \times 0.25) + \frac{0.18}{2 \times 0.25} = 2\ln(1.5708) + 0.36 \approx 0.9032 + 0.36 = 1.2632\ \mathrm{nats}$$

再看停滞抄写与动态推进的通量差：若相邻两帧真实梅尔谱差了 $\Delta = 3.456$（$L_1$ 范数），偷懒模型直接令前置预测 $\boldsymbol{\gamma}_t = \mathbf{y}_{t-1}^{\mathrm{gt}}$，则通量损失 $-\|\boldsymbol{\gamma}_t - \mathbf{y}_{t-1}^{\mathrm{gt}}\|_1 = 0.0$；而忠实跟踪动态演化的模型取得通量损失 $-3.456$，在总损失中立刻获得明确梯度优势（实验 `E15-02` 精确核验了这两项数值）。

#### 3. 零跳步数学推导：对角高斯变分头、KL 正则与 MELLE 复合损失

在离散帧步 $t \in \{0, \dots, T-1\}$，因果 Transformer 输出隐状态 $\mathbf{e}_t \in \mathbb{R}^{d}$，线性头映射出对角高斯的均值与对数方差，随后借助重参数化技巧完成可微随机采样：

$$\bigl[\boldsymbol{\mu}_t,\; \ln\boldsymbol{\sigma}_t^2\bigr] = \mathbf{W}_G \mathbf{e}_t + \mathbf{b}_G, \qquad \mathbf{z}_t = \boldsymbol{\mu}_t + \boldsymbol{\sigma}_t \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \tag{15-2}$$

采样后的潜向量 $\mathbf{z}_t$ 经轻量线性映射得到预细化梅尔帧 $\boldsymbol{\gamma}_t$，再经残差后处理网络（PostNet）输出最终预测 $\hat{\mathbf{y}}_t$。

对于任意对角高斯预测分布 $q_\theta(\mathbf{z}_t \mid \mathbf{e}_t) = \mathcal{N}(\boldsymbol{\mu}_t, \operatorname{diag}(\boldsymbol{\sigma}_t^2))$ 与先验 $p(\mathbf{z}_t) = \mathcal{N}(\mathbf{0}, \sigma_p^2\mathbf{I})$，逐帧负对数似然与解析 KL 散度逐步展开如下：

$$\begin{aligned}
\mathcal{L}_{\mathrm{NLL}}(\mathbf{z}_t) &= -\ln \prod_{d=1}^{D} \frac{1}{\sqrt{2\pi\sigma_{t,d}^2}}\exp\!\left(-\frac{(z_{t,d} - \mu_{t,d})^2}{2\sigma_{t,d}^2}\right) = \frac{1}{2}\sum_{d=1}^{D}\left(\ln(2\pi) + \ln\sigma_{t,d}^2 + \frac{(z_{t,d} - \mu_{t,d})^2}{\sigma_{t,d}^2}\right), \\
D_{\mathrm{KL}}\!\bigl(q_\theta \,\|\, p\bigr) &= \frac{1}{2}\sum_{d=1}^{D}\left(\ln\frac{\sigma_p^2}{\sigma_{t,d}^2} + \frac{\sigma_{t,d}^2 + \mu_{t,d}^2}{\sigma_p^2} - 1\right)
\end{aligned} \tag{15-3}$$

**退化极限自检**：当对角方差退化为常数 $\sigma_{t,d} \equiv \sigma$ 时，式 `(15-3)` 首项合并为 $\frac{D}{2}\ln(2\pi\sigma^2) + \frac{\|\mathbf{z}_t - \boldsymbol{\mu}_t\|_2^2}{2\sigma^2}$，精确退化为各向同性高斯 NLL，即加权 MSE 回归。

当 $\boldsymbol{\mu}_t = \mathbf{0}$ 且 $\boldsymbol{\sigma}_t = \sigma_p \mathbf{1}$ 时，KL 散度严格归零。实验 `E15-02` 验证了对角公式与各向同性闭式解之间的数值偏差精确为 $0.0$。

MELLE 的完整训练损失将重建回归、变分 KL、**频谱通量损失**与停止预测二元交叉熵组合为一体：

$$\mathcal{L}_{\mathrm{MELLE}} = \underbrace{\frac{1}{T}\sum_{t=0}^{T-1}\Big(\|\hat{\mathbf{y}}_t - \mathbf{y}_t^{\mathrm{gt}}\|_1 + \|\hat{\mathbf{y}}_t - \mathbf{y}_t^{\mathrm{gt}}\|_2^2\Big)}_{\mathcal{L}_{\mathrm{reg}}} + \lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}} \underbrace{-\frac{\lambda_{\mathrm{flux}}}{T-1}\sum_{t=1}^{T-1}\bigl\|\boldsymbol{\gamma}_t - \mathbf{y}_{t-1}^{\mathrm{gt}}\bigr\|_1}_{\lambda_{\mathrm{flux}}\mathcal{L}_{\mathrm{flux}}} + \mathcal{L}_{\mathrm{stop}} \tag{15-4}$$

注意式 `(15-4)` 中逐帧向量范数 $\|\cdot\|_1$ 与 $\|\cdot\|_2^2$ 均沿特征维 $D$ **求和**——即代码 `melle_composite_loss` 的 `sum(axis=-1)` 再对时间步 $T$ 取均值，而非对通道取均值——从而与 $\mathcal{L}_{\mathrm{KL}}$ 及 $\mathcal{L}_{\mathrm{flux}}$ 保持同一量纲。

实验 `E15-02` 在 $24\times 16$ 正弦演化频谱上实测：停滞抄写策略的 $\mathcal{L}_{\mathrm{flux}} = 0.0$、总损失高达 **`4.2101`**，而动态轨迹预测将 $\mathcal{L}_{\mathrm{flux}}$ 拉低至 **`-3.4561`**（精确 `-3.456075`）、总损失骤降至 **`-0.4836`**，强力驱动自回归步向前演进。

尽管 MELLE 证明了无 VQ 语音合成的可行性，单峰对角高斯仍难以精准拟合高度非高斯的声学后验分布。为此，微软研究院后续推出直接继任者 **FELLE**（`arXiv:2502.11128`），将 MELLE 的对角高斯头替换为**逐 token 粗到细流匹配（Token-Wise Coarse-to-Fine Flow Matching）**与动态先验条件，彻底消除单峰高斯导致的频谱模糊。

同期沿连续潜扩散路线演进的还包括：以音素速率 VAE-GAN 潜扩散统一合成、零样本适配与文本语音编辑的 **DiffVoice**（`arXiv:2304.11750`），以及消除显式音素对齐与时长预测器的可扩展潜扩散 DiT 架构 **DiTTo-TTS**（`arXiv:2406.11427`，ICLR 2025）。

逐 token/逐块条件扩散架构 **SALAD**（`arXiv:2410.16048`）、**DiTAR**（`arXiv:2502.03930`）与多模态 **Transfusion**（`arXiv:2408.11039`）更进一步：宏观因果 Transformer 提取历史条件 $\mathbf{h}_m$，微观扩散小网络再以 $\mathbf{h}_m$ 为条件生成多峰连续潜块，由此打开了 VibeVoice、CALM 与 VoxCPM2 的爆发窗口。

<a name="sec-15-2-2"></a>

### 15.2.2 $\sigma$-VAE 固定方差噪声注入与 VibeVoice 7.5 Hz 超长播客（`arXiv:2508.19205`）

#### 1. 物理直觉：为何连续自回归长句会滚雪球崩溃，以及 $\sigma$-VAE 的防漂移护栏

离散语言模型在每一步采样后，输入下一步的一定是词表里某一个**严格合法的码字嵌入**——即便选错了词，向量本身也仍然稳稳落在训练流形之内。连续自回归模型却没有这个“安全网”：第 $t$ 步生成的潜向量 $\hat{\mathbf{z}}_t$ 只要偏离训练分布哪怕 $2\%$，被原样送入第 $t+1$ 步时就会触发轻微分布外误差，第 $t+2$ 步误差进一步放大，几十秒后就会滑出声学流形，变成金属啸叫或彻底沉默。这就是连续空间的**暴露偏差漂移（Exposure-Bias Drift）**。

更微妙的是，标准连续 VAE 在与自回归主干联合或预训练时，为了压低重构误差，编码器学出的后验方差常常发生**方差坍缩**（$\sigma_\phi(\mathbf{x}) \to 0$）。这把潜流形压成了一张薄如蝉翼的“刀锋”，语言模型推理时哪怕踩偏一根头发丝的距离就会跌落悬崖。微软研究院的 **VibeVoice**（Peng 等，`arXiv:2508.19205`）借鉴 *LatentLM* 的 **$\sigma$-VAE** 思想，干脆取消编码器自主缩小方差的权力，强制向连续潜变量注入服从预设分布的固定尺度高斯噪声，把“薄刀锋”拓宽成一根具有容错半径的“光滑管道”。

![图132 范式 F 无 Tokenizer 连续潜空间两大旗舰架构对照：Kyutai CALM/Pocket-TTS 连续 Mimi-VAE + LSD 单步流头 vs. Microsoft VibeVoice 7.5 Hz 双路连续编码器 + 4 层 Next-Token Diffusion](../figures/fig132_concept_continuous_lm_calm_vibevoice.png)

读**图 132** 时，请对照左右两翼的设计哲学：右侧 **VibeVoice** 将超低帧率（$7.5\ \mathrm{Hz}$）双路连续编码器送入 Qwen2.5 骨干，再以 4 层轻量逐 token 扩散头建模多峰连续潜向量；左侧 **Kyutai CALM / Pocket-TTS** 则直接在连续 Mimi-VAE（$12.5\ \mathrm{Hz}$）上用 1 步 LSD 流映射头消除多步扩散延迟。

#### 2. 极小手算玩具例：开环特征值放大 vs. 噪声注入岭收缩

考虑一维零均值连续声学潜轨迹 $z_{t+1} = a z_t + u_t$，取平稳自回归系数 $a = 0.96$、信号方差 $\sigma_z^2 = 0.50$。若预测器在无噪声的干净流形上用教师强制训练，遇分布外误差产生微小正反馈增益 $\eta = 0.08$，则开环误差满足 $e_{t+1} = (a + \eta) e_t = 1.04\,e_t$。短短 $120$ 步（仅 $16\ \mathrm{s}$）后，初始单步误差会被放大 $1.04^{120} \approx 110.7$ 倍。

如果在编码端启用 $\sigma$-VAE，向训练输入注入方差 $\sigma_{\mathrm{inj}}^2 = 0.35^2 = 0.1225$ 的独立高斯噪声，最优最小二乘预测器自动获得维纳/岭收缩系数：

$$\gamma(\sigma_{\mathrm{inj}}) = \frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\mathrm{inj}}^2} = \frac{0.50}{0.50 + 0.1225} \approx 0.8032, \qquad \lambda_{\mathrm{cl}} = \gamma(\sigma_{\mathrm{inj}})\,(a + \eta) = 0.8032 \times 1.04 \approx 0.8353 < 1$$

只要闭环误差特征值被压到严格小于 $1$，任何单步随机预测误差都会以 $0.8353^k$ 的指数速率迅速衰减，即使生成 90 分钟长播客也稳态有界。

#### 3. 零跳步数学推导：$\sigma$-VAE、VibeVoice 3200 倍步长链与逐 token 扩散头

**第一步：$\sigma$-VAE 编码与噪声管半径**。记连续编码器输出均值为 $\boldsymbol{\mu}_\phi(\mathbf{x})_t \in \mathbb{R}^{64}$。与常规 VAE 学习每个样本专属的 $\boldsymbol{\sigma}_\phi(\mathbf{x})_t$ 不同，$\sigma$-VAE 从预设零均值高斯分布抽取全局或帧级噪声尺度 $\sigma \sim \mathcal{N}(0, C_\sigma^2)$（取幅值 $|\sigma|$），构造带噪潜表示：

$$\mathbf{z}_t = \boldsymbol{\mu}_\phi(\mathbf{x})_t + |\sigma| \odot \boldsymbol{\epsilon}_t, \qquad \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{64}) \tag{15-5}$$

由此形成一条双向硬约束（详细推导见进阶选读 §15.4.2）：注入尺度 $|\sigma|$ 必须高于临界稳定下界 $\sigma_{\min} = \sigma_z\sqrt{\max(a + \eta - 1, 0)}$ 以压制暴露偏差，同时不可过高以免信道容量坍塌。

实验 `E15-03` 在 8 维 120 步轨迹上测得 $\sigma_{\min} = 0.1414$。无 $\sigma$-VAE 时闭环特征值 $\lambda_{\mathrm{cl}} = 1.04$，末帧 RMS 爆炸至 **`12.6183`**；启用 $\sigma_{\mathrm{inj}} = 0.35$ 后特征值收缩为 $0.8353$，末帧 RMS 稳压在 **`0.0944`**（缩小 $133\times$）；而推高至 $\sigma_{\mathrm{inj}} = 2.0$ 时，单维容量骤降至 **`0.0849 bits/dim`**，引发后验坍缩。

![图72 连续潜空间自回归暴露偏差漂移与 sigma-VAE 噪声注入稳定窗口：左图展示无噪声注入时的指数发散与适度 sigma-VAE 稳态收敛，右图揭示稳定下界与后验坍缩上界之间的可行设计走廊](../figures/fig72_ch15_sigma_vae_posterior.png)

读**图 72** 时，请把左右两图合在一起看：左图呈现开环步数拉长后，无 $\sigma$-VAE 轨迹如何越过流形边界呈指数发散，而适度噪声注入将其锁死在低误差稳态管道内；右图横轴扫过 $\sigma_{\mathrm{inj}}$，清楚标出左侧“暴露偏差失稳区”、中间“安全走廊”与右侧“后验坍缩模糊区”。

**第二步：VibeVoice 精确 $3{,}200\times$ 步长链与 90 分钟单次生成**。为在常规 $64\mathrm{k}$ 上下文中一口气生成长达 **90 分钟**的多人播客，VibeVoice 将 $24\ \mathrm{kHz}$ 声波压缩至 **$7.5\ \mathrm{Hz}$**（每帧 $133.33\ \mathrm{ms}$）。

其镜像对称的声学编码器与解码器（各约 $340\mathrm{M}$ 参数）由 7 级因果深度可分离卷积与改进 Transformer 块构成，穿插 6 层下采样步幅 **`[8, 5, 5, 4, 2, 2]`**：

$$R_{\mathrm{VibeVoice}} = 8 \times 5 \times 5 \times 4 \times 2 \times 2 = 3{,}200 \implies f_r = \frac{24{,}000\ \mathrm{Hz}}{3{,}200} = 7.5\ \mathrm{Hz} \tag{15-6}$$

在 $7.5\ \mathrm{Hz}$ 速率下，英语口语仅约需 2 个连续音频帧对应 1 个 BPE 文本 token，90 分钟音频总计仅占 $40{,}500$ 帧。

实验 `E15-04` 在 $65{,}536$ 总上下文下预留 $20\%$ 文本剧本，测得剩余 $52{,}428$ 槽位的单次续航上限：VibeVoice $7.5\ \mathrm{Hz}$ 高达 **`116.51 分钟`**，$12.5\ \mathrm{Hz}$ 单流为 **`69.90 分钟`**，而 $50\ \mathrm{Hz}$ 展平 8 码本 EnCodec 仅能容纳 **`2.18 分钟`**，差距逾 $53\times$。

**第三步：双路连续表征与 4 层 Next-Token Diffusion 头**。单靠高压缩声学 $\sigma$-VAE 容易丢失细粒度发音语义，VibeVoice 额外并联了一支同结构（约 $340\mathrm{M}$）、取消 VAE 瓶颈且以 ASR 代理损失训练的**连续语义编码器**，将两路连续特征投影相加后送入 **Qwen2.5（1.5B 或 7B）** 骨干。

骨干每步输出上下文隐状态 $\mathbf{h}_t$，驱动 4 层轻量**逐 token 扩散头（Next-Token Diffusion）**。该头主版本约 $123\mathrm{M}$ 参数，实时流式版缩减至约 $40\mathrm{M}$，通过 AdaLN 注入 $\mathbf{h}_t$ 与扩散时间 $\tau \in [0, 1]$，按加噪预测损失联合优化：

$$\mathcal{L}_{\mathrm{NTD}}(\theta, \psi) = \mathbb{E}_{t,\, \tau,\, \boldsymbol{\epsilon}}\!\left[\Big\|\boldsymbol{\epsilon}_\psi\!\bigl(\sqrt{\bar{\alpha}_\tau}\,\mathbf{z}_t + \sqrt{1 - \bar{\alpha}_\tau}\,\boldsymbol{\epsilon},\; \tau,\; \mathbf{h}_t\bigr) - \boldsymbol{\epsilon}\Big\|_2^2\right] \tag{15-7}$$

推理阶段，逐 token 扩散头配合快速 **DPM-Solver** 与无分类器引导（CFG）为每个 $133.3\ \mathrm{ms}$ 帧去噪出 $\hat{\mathbf{z}}_t \in \mathbb{R}^{64}$，再经因果 $\sigma$-VAE 解码器实时流式还原为 $24\ \mathrm{kHz}$ 波形。

<a name="sec-15-2-3"></a>

### 15.2.3 Kyutai CALM 与 Pocket-TTS：连续 Mimi-VAE 与 LSD 单步流头（`2509.06926`、`2505.18825`）

#### 1. 物理直觉：用一步“时空传送门”取代每帧十步 ODE

VibeVoice 证明了“因果主干 + 逐帧扩散头”的高保真威力，但如果每生成一帧音频都要在扩散头上迭代 10～20 步 ODE（叠加 CFG 后高达 20～40 次前向评估 NFE），在单核 CPU 或轻端侧芯片上实时率依然吃紧。能否既享受连续潜空间的零量化失真与多峰表达力，又把逐帧扩散头压缩到 **1 步前向（1 NFE）**？

Kyutai 提出的 **CALM（Continuous Audio Language Models，`2509.06926`）** 及其蒸馏出的 100M 级端侧模型 **Pocket-TTS** 给出了优雅解答。CALM 首先把第 3 章 Mimi 的 Split-RVQ 替换为**连续 Mimi-VAE**：语音端以 $24\ \mathrm{kHz} \to 12.5\ \mathrm{Hz}$（$1{,}920\times$ 压缩）输出 $32$ 维潜向量，音乐端以 $25\ \mathrm{Hz}$ 输出 $128$ 维潜向量。

与此同时，CALM 移除了 Moshi 的多码本深度变换器，换用一台轻量 MLP 一致性流头，借助 Boffi 等人在随机插值流映射理论（`arXiv:2406.07507`）与 NeurIPS 2025 **拉格朗日自蒸馏（LSD，`arXiv:2505.18825`）**上的进展，直接学习从 $\tau_{\mathrm{src}} = 0$ 一步直达 $\tau_{\mathrm{dst}} = 1$ 的双时间流映射。

#### 2. 极小手算玩具例：弯曲流上的 1 步欧拉飞离 vs. LSD 一步直达

设二维弯曲流场让噪声起点 $\mathbf{x}_0$ 沿半径线性收缩且以角速度 $\omega = 2.4\ \mathrm{rad}$ 旋转的螺线飞向目标潜向量 $\mathbf{z}_t$：

$$\mathbf{x}(\tau) = \mathbf{z}_t + (1 - \tau)\,\mathbf{R}(\omega\tau)\,(\mathbf{x}_0 - \mathbf{z}_t), \qquad \tau \in [0, 1] \tag{15-8}$$

若用标准条件流匹配（CFM）学习瞬时速度场 $\mathbf{b}_\tau(\mathbf{x})$，推理时只走 1 步欧拉法 $\hat{\mathbf{x}}_1 = \mathbf{x}_0 + \mathbf{b}_0(\mathbf{x}_0)$，起点旋转切线会把样本远远甩离终点。

实验 `E15-05` 在 4 维向量上测得 1 步欧拉误差高达 **`8.0829`**，4 步仍有 **`1.3596`**，直到 16 步中点法才压至 **`0.0153`**。相反，LSD 直接参数化双时间流映射 $X_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{x}_{\tau_{\mathrm{src}}})$，把整段旋转积分打包进一次前向，单步误差精确为 **`0.0`**。

#### 3. 零跳步数学推导：连续 Mimi-VAE、LSD 流映射方程与高温采样

**第一，连续 Mimi-VAE 训练目标**。沿用 Mimi 的因果 SEANet 与嵌入式因果 Transformer 骨干，仅将量化瓶颈替换为对角高斯潜变量（零离散码本），综合时域、多分辨率频谱、对抗 Hinge、特征匹配与轻量 KL 正则五项损失训练：

$$\mathcal{L}_{\mathrm{VAE}} = \lambda_t \mathcal{L}_t(\mathbf{x}, \hat{\mathbf{x}}) + \lambda_f \mathcal{L}_f(\mathbf{x}, \hat{\mathbf{x}}) + \lambda_{\mathrm{adv}}\mathcal{L}_{\mathrm{adv}}(\hat{\mathbf{x}}) + \lambda_{\mathrm{feat}}\mathcal{L}_{\mathrm{feat}}(\mathbf{x}, \hat{\mathbf{x}}) + \lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}} \tag{15-9}$$

**第二，线性流匹配与 LSD 双时间流映射（衔接第 12 章 §12.4）**。在噪声 $\mathbf{x}_0 = \boldsymbol{\epsilon}$ 与目标帧 $\mathbf{x}_1 = \mathbf{z}_t$ 之间建立条件流 $\mathbf{x}_\tau = (1-\tau)\boldsymbol{\epsilon} + \tau \mathbf{z}_t$，瞬时条件速度为 $\mathbf{z}_t - \boldsymbol{\epsilon}$。

与第 12 章 §12.4 讨论的 MeanFlow 需计算雅可比向量积（JVP）不同，**LSD** 直接参数化任意两时刻 $(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}})$ 间的流映射 $f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t)$，使其同时满足**半群自洽律**与**拉格朗日时间导数方程**：

$$\begin{aligned}
f_\phi\!\Big(f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{mid}}, \mathbf{h}_t),\; \tau_{\mathrm{mid}}, \tau_{\mathrm{dst}}, \mathbf{h}_t\Big) &= f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t), \\
\frac{\partial}{\partial \tau_{\mathrm{dst}}}\, f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t) &= \mathbf{b}_{\tau_{\mathrm{dst}}}\!\bigl(f_\phi(\mathbf{x}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}, \mathbf{h}_t),\; \mathbf{h}_t\bigr)
\end{aligned} \tag{15-10}$$

以流映射自蒸馏目标联合优化瞬时边界（$\tau_{\mathrm{src}} = \tau_{\mathrm{dst}}$ 时还原瞬时速度场）与跨步一致性后，推理阶段只需把条件隐状态 $\mathbf{h}_t$ 与一次先验采样送入 MLP 流头，即可 **1 步直接输出连续声学潜帧**：

$$\hat{\mathbf{z}}_t = f_\phi\bigl(\boldsymbol{\epsilon}',\; \tau_{\mathrm{src}} = 0,\; \tau_{\mathrm{dst}} = 1,\; \mathbf{h}_t\bigr), \qquad \boldsymbol{\epsilon}' \sim \mathcal{N}\!\bigl(\mathbf{0},\; T_{\mathrm{temp}}\,\mathbf{I}\bigr) \tag{15-11}$$

**退化极限与数值验算**：在式 `(15-10)` 中令 $\tau_{\mathrm{mid}} = \tau_{\mathrm{src}}$，由边界恒等 $f_\phi(\mathbf{x}, \tau, \tau, \mathbf{h}_t) = \mathbf{x}$ 左右两端严格相等。在式 `(15-11)` 中令温度 $T_{\mathrm{temp}} \to 0$，输出退化为确定性条件众数；Pocket-TTS 实践常取 $T_{\mathrm{temp}} = 0.7$（标准差 $\sqrt{0.7} \approx 0.8367$），并辅以潜空间 CFG 增强音色清晰度。

实验 `E15-05` 与 `E15-06` 量化了这套单步机制的精度与速度红利。在弯曲螺线流上，LSD 半群自洽误差为 `0.0`，中心差分拉格朗日 PDE 残差仅 `1.41e-10`，单步端点误差精确为 `0.0`。

按 $12.5\ \mathrm{Hz}$（$80\ \mathrm{ms}$/帧）CPU 延迟账本核算：设骨干每帧耗时 $11\ \mathrm{ms}$、流头单次前向 $2\ \mathrm{ms}$，16 步 CFG 流匹配（$32$ NFE）的实时因子达 $\mathrm{RTF} = 0.9375$；切换 LSD 单步头后骤降至 $\mathrm{RTF} = 0.1625$（**`6.154×` 实时**，提速 **`5.769×`**）。这正是 ~100M 参数 **Pocket-TTS**（MIT 许可）在笔记本 CPU 上实现约 `6×` 实时流式合成的底层原因。

<a name="sec-15-2-4"></a>

### 15.2.4 OpenBMB VoxCPM2：非对称 16 kHz→48 kHz AudioVAE V2 与 LocDiT（`arXiv:2606.06928`）

#### 1. 物理直觉：为何让编码器听 16 kHz，却让解码器原生唱出 48 kHz

现实中绝大多数开源语音预训练语料与用户麦克风录音仅包含 $16\ \mathrm{kHz}$ 宽带信号（奈奎斯特带宽 $8\ \mathrm{kHz}$），但专业广播、有声书与发烧级语音助手期待 $48\ \mathrm{kHz}$ 录音室全频带输出（奈奎斯特带宽 $24\ \mathrm{kHz}$，涵括人声空气感与清脆齿擦音）。传统做法是先合成 $16\ \mathrm{kHz}$ 或 $24\ \mathrm{kHz}$ 波形，再外挂一套独立神经带宽扩展（BWE）超分模型，既增加延迟又产生级联伪影。

面壁智能与清华大学开源的 **VoxCPM2**（Zhou 等，`arXiv:2606.06928`）提出了一种简洁却极其巧妙的结构——**非对称 AudioVAE V2**：编码器只按 $16\ \mathrm{kHz}$ 输入步幅下采样至 $25\ \mathrm{Hz}$ 连续潜空间，解码器却采用 **3 倍深度的非对称上采样步幅链**直接把同一份 $25\ \mathrm{Hz}$ 潜表示还原为 $48\ \mathrm{kHz}$ 波形，把神经带宽扩展原生融进了自编码器解码端。

#### 2. 非对称步幅链算术与四阶段 2B 连续-半离散层级架构

先验算 AudioVAE V2 的精确采样率变换（对应实验 `E15-07`）：

- **因果编码器（$16\ \mathrm{kHz} \to 25\ \mathrm{Hz}$）**：步幅链 **`[2, 5, 8, 8]`**，总下采样率 $R_{\mathrm{enc}} = 2 \times 5 \times 8 \times 8 = 640$，输出 $25\ \mathrm{Hz}$、$64$ 维连续潜帧 $\mathbf{z}_t \in \mathbb{R}^{64}$。
- **因果解码器（$25\ \mathrm{Hz} \to 48\ \mathrm{kHz}$）**：步幅链 **`[8, 6, 5, 2, 2, 2]`**，总上采样率 $R_{\mathrm{dec}} = 8 \times 6 \times 5 \times 2 \times 2 \times 2 = 1{,}920$，原生重建 $25 \times 1{,}920 = 48{,}000\ \mathrm{Hz}$ 录音室音频：

$$\rho_{\mathrm{asym}} = \frac{R_{\mathrm{dec}}}{R_{\mathrm{enc}}} = \frac{1{,}920}{640} = 3.0, \qquad \Delta f_{\mathrm{Nyquist}} = \frac{f_{s,\mathrm{out}} - f_{s,\mathrm{in}}}{2} = 24.0 - 8.0 = +16.0\ \mathrm{kHz} \tag{15-12}$$

为同时兼顾语言模型的长上下文效率、显式语义-声学解耦与高保真连续细节，VoxCPM2 的 2B 主干划分为四个串联级（`LocEnc → TSLM → 半离散 FSQ → RALM → LocDiT`）：

| 阶段模块 | 经核验结构规格 | 帧率 / 张量形态 | 数学职责与信息流 |
|---|---|---|---|
| **1. `LocEnc`（局域打包编码器）** | 块大小 $P = 4$ 帧连续潜向量 | $25\ \mathrm{Hz} \to \mathbf{6.25\ \mathrm{Hz}}$（$160\ \mathrm{ms}$/块） | 将连续 $4\times 64$ 帧打包为单块表示，缩短主干序列长度 $4\times$ |
| **2. `TSLM`（文本语义主干）** | MiniCPM-4：**28 层**，$d = 2{,}048$，16 Q / 2 KV 头（GQA），SwiGLU，LongRoPE（32k 上下文） | $6.25\ \mathrm{Hz}$ 与文本交错 | 建模高层语言语义、跨语种发声规则与整句全局韵律 |
| **半离散 FSQ 瓶颈** | **$512$ 维**（较 VoxCPM 1.x 的 256 维翻倍），每维 **$L = 9$ 级**标量量化 | $\mathbf{q} = \operatorname{round}\!\bigl(4\tanh(\mathbf{W}_{\mathrm{fsq}}\mathbf{h})\bigr)$ + STE | 以确定性格点滤出纯语义骨架，隐含容量 $512\log_2 9 \approx \mathbf{1{,}623.0}\ \mathrm{bits/patch}$ |
| **3. `RALM`（残差声学主干）** | **8 层** Transformer（较 1.x 的 6 层加深） | $6.25\ \mathrm{Hz}$ | 将 FSQ 语义骨架与历史连续声学块拼接投影，补齐音色与微观韵律 |
| **4. `LocDiT`（局域流匹配头）** | **12 层** DiT，$d = 1{,}024$ | 逐块输出 $P = 4$ 帧 $\mathbb{R}^{64}$ | 以对数正态时间采样训练条件流匹配，推理用欧拉法 + CFG（约 $2.0$）生成连续块 |

#### 3. Seed-TTS-Eval 同口径定量对照（遵循八要素与评测红线）

按照全书评测八要素口径，下表汇总 **Seed-TTS-Eval** 上连续潜空间旗舰与离散/非自回归基线的已核验公开数据（完整基准协议见第 13 章 §13.4）。其中 `test-en` 源自 Common Voice 英语、`test-zh` 源自 DiDiSpeech 中文、`test-hard` 为中文难句；英文 WER 由 `Whisper-large-v3` 评估，中文 CER 由 `Paraformer-zh` 评估，`SIM-o` 为微调 `WavLM-large` 相对原始参考提示的余弦相似度：

| 模型 | 开源与参数量 | 架构范式 | `test-en` WER (%) $\downarrow$ | `test-en` `SIM-o` $\uparrow$ | `test-zh` CER (%) $\downarrow$ | `test-zh` `SIM-o` $\uparrow$ | `test-hard` CER (%) $\downarrow$ | 一手出处 |
|---|---|---|---|---|---|---|---|---|
| **真人参考（Ground Truth）** | — | 真实录音 | $2.14$ | $0.734$ | $1.26$ | $0.755$ | — | Seed-TTS-Eval 官方基线 |
| **VoxCPM2（48 kHz）** | 开源 · 2.0B | 范式 F 连续非对称 VAE + LocDiT | $1.84$ | **$0.753$** | $0.97$ | **$0.795$** | $8.13$ | OpenBMB `VoxCPM2` 官方报告 |
| **VibeVoice-1.5B** | 开源 · 1.5B | 范式 F 7.5 Hz $\sigma$-VAE + NTD（90 分钟） | $3.04$ | $0.689$ | $1.16$ | $0.744$ | — | VibeVoice 技术报告（`2508.19205`） |
| **Qwen3-TTS-12Hz-1.7B** | 开源 · 1.7B | 范式 D/E 双轨 12.5 Hz 多码本 | **$1.24$** | 另见跨语表 | $0.77$ | 另见跨语表 | — | `arXiv:2601.15621` 表 5 |
| **CosyVoice 3（1.5B）** | 开源 · 1.5B | 范式 C 离散 FSQ + 流匹配（经 RL） | $1.45$ / $2.22^*$ | $0.720^*$ | **$0.71$** / $1.12^*$ | $0.781^*$ | **$5.83^*$** | `2601.15621` 表 5 / VoxCPM 复测$^*$ |
| **F5-TTS** | 开源 · 0.3B | 非自回归 OT-CFM DiT | $1.83$ | $0.647$ | $1.56$ | $0.741$ | $8.67$ | `2601.15621` 表 5 / ModelScope |

> **跨报告归一化口径说明**：表中带 `*` 项为不同开源仓库在略有差异的 ASR 文本归一化脚本下的同测口径（详见第 13 章 §13.3 文本归一化陷阱）；此外，表内客观 `WER/SIM-o` 属于代理指标，不能直接等同于真人盲听自然度，且 VibeVoice 的核心优势在于长达 **90 分钟多人对话连贯性**而非单短句打榜。从中仍可清晰看出：无 Tokenizer 连续方案 **VoxCPM2** 在中英 `SIM-o`（$0.795 / 0.753$）上全面追平乃至反超真人参考基准，同时原生输出 $48\ \mathrm{kHz}$ 音频，验证了取消离散 VQ 后音色保真度的结构红利。

<a name="sec-15-2-5"></a>

### 15.2.5 连续潜空间路线的失效边界

> **本节失效边界**：无 Tokenizer 连续潜空间模型存在三条硬边界：第一，若未配置足够宽的 $\sigma$-VAE 训练噪声裕度（或块级扩散重锚定），开环自回归长度一旦超过数分钟，连续暴露偏差会令输出跌出解码器流形并爆发金属畸变；第二，将极高帧率（如 $25\ \mathrm{Hz}$）直接配多步 CFG 扩散头（$> 10$ NFE/帧）时，端侧 CPU 难以维持 $\mathrm{RTF} < 1$，必须借助块打包（如 VoxCPM2 $6.25\ \mathrm{Hz}$）或单步 LSD 蒸馏（如 CALM / Pocket-TTS）；第三，非对称 $16\ \mathrm{kHz}\to 48\ \mathrm{kHz}$ 超分本质是生成式先验补全，对训练分布外的高频乐器泛音或特殊声学指纹无法保证物理保真还原。

---

<a name="sec-15-3"></a>

## 15.3 吸收掩码离散扩散音频与全模态模型及 VRPO 偏好对齐（DIFFA-2、LLaDA-TTS、Omni-Diffusion、VRPO）

如果说 §15.2 打破的是“离散 token”前提，本节要打破的则是“严格从左到右自回归”前提。在语音理解、长句并行合成与局部音频编辑中，声学信号天生具有双向依赖——句尾语调牵动句首重音，句中换词需同时贴合左右两端的协同发音过渡。

**吸收掩码离散扩散模型（MDM / dLLM）**以双向 Transformer 为主干，把生成重构为从全 `[MASK]` 画布出发的多步并行解蔽，并迅速落地至音频理解（**DIFFA / DIFFA-2**）、语音合成与编辑（**LLaDA-TTS**）及图文音统一全模态（**Omni-Diffusion**）。

<a name="sec-15-3-1"></a>

### 15.3.1 吸收态 `[MASK]` 前向加噪、余弦调度与并行置信度重掩码

#### 1. 物理与信息论直觉：像拼图一样“先填最确定的 token，再逐步细化”

自回归模型写一句话或吐一段语音，必须像打字机一样从第 1 格严格敲到第 $L$ 格——即使第 1 格很模糊而第 50 格非常明确，也必须硬着头皮先猜第 1 格，错一步则步步歪。吸收掩码离散扩散则更像拼图：前向过程在连续扩散时间 $\tau \in [0, 1]$ 上把干净 token 随机涂黑为吸收态 $[\mathrm{M}]$（一旦涂黑便不再变回原词，直到 $\tau = 1$ 全序列变为掩码）；反向推理时，双向注意力一次性扫视全序列，优先揭开**置信度最高（或香农熵最低）**的骨干 token，把尚未拿准的过渡帧重新涂回掩码，在下一轮借着刚揭开的左右邻居把模糊处填得严丝合缝。

![图133 吸收掩码离散扩散音频与全模态模型架构（DIFFA-2、LLaDA-TTS 与 Omni-Diffusion）：双向 dLLM 并行解蔽、双语义-声学适配器与块扩散因果 KV 缓存拓扑](../figures/fig133_concept_discrete_diffusion_diffa.png)

读**图 133** 时，注意三条核心数据通路的互补性：上层为 **DIFFA-2** 的双语义-声学适配器对接双向 LLaDA 理解骨干；中层为 **LLaDA-TTS** 冻结编辑区间外上下文、在双向注意力下原位填空的机制；下层则展示**块扩散**如何以块间因果掩码与块内双向掩码同时赢得 KV 缓存与局域并行。

#### 2. 极小手算玩具例：前向留存概率、ELBO 权重与多步解蔽增益

遵循全书符号规范 `N1–N2`：**连续扩散时间一律记为 $\tau \in (0, 1]$**，序列 token 位置记为 $i \in \{1, \dots, L\}$，避免与离散帧步 $t$ 混淆。需要留意时间方向约定：§15.2.3 连续流匹配沿 $\tau = 0$（噪声）$\to \tau = 1$（数据）演化，而本节吸收态离散扩散沿前向加噪文献惯例取 $\tau = 0$（洁净 token）$\to \tau = 1$（全掩码态 $[\mathrm{M}]$），与[附录 C §21.2](21_appendix-advanced-math.md#sec-21-2)一致，留存概率统一记为 $\bar{\alpha}_\tau$（从 $\bar{\alpha}_0 = 1$ 单调降至 $\bar{\alpha}_1 = 0$）。对比两种常用调度：

1. **线性调度**：$\bar{\alpha}_\tau = 1 - \tau$，导数 $\bar{\alpha}'_\tau = -1$。在 $\tau = 0.25$ 处，掩码率为 $1 - \bar{\alpha}_{0.25} = 0.25$，连续时间 ELBO 权重 $w(\tau) = -\bar{\alpha}'_\tau / (1 - \bar{\alpha}_\tau) = 1 / 0.25 = 4.0$。
2. **余弦调度**：$\bar{\alpha}_\tau = \cos\!\bigl(\frac{\pi}{2}\tau\bigr)$，导数 $\bar{\alpha}'_\tau = -\frac{\pi}{2}\sin\!\bigl(\frac{\pi}{2}\tau\bigr)$。在 $\tau = 0.25$ 处，留存率高达 $\cos(\pi/8) \approx 0.9239$，掩码率仅 $0.0761$，权重 $w(0.25) \approx 7.8969$；在 $\tau = 0.50$ 处，掩码率仅 $1 - \frac{\sqrt{2}}{2} \approx 0.2929$。可见余弦调度在低噪声段（$\tau$ 较小）保留了更细腻的局部声学细化预算，避免了线性调度在收尾阶段过早耗尽解蔽步数（对应实验 `E15-08`）。

#### 3. 零跳步数学推导：吸收态前向核、连续时间 ELBO 与并行置信度重掩码

设干净离散 token 序列为 $\mathbf{x}_0 = (x_{0,1}, \dots, x_{0,L}) \in \mathcal{V}^L$，扩充吸收掩码态 $[\mathrm{M}]$ 得到词表 $\mathcal{V}_{\mathrm{M}} = \mathcal{V} \cup \{[\mathrm{M}]\}$。

**第一步：独立坐标吸收态马尔可夫前向核**。在扩散时间 $\tau \in (0, 1]$，每个 token 以留存概率 $\bar{\alpha}_\tau$ 保持原值，以掩码概率 $1 - \bar{\alpha}_\tau$ 落入吸收态 $[\mathrm{M}]$：

$$q(\mathbf{x}_\tau \mid \mathbf{x}_0) = \prod_{i=1}^{L} q(x_{\tau,i} \mid x_{0,i}), \qquad q(x_{\tau,i} \mid x_{0,i}) = \bar{\alpha}_\tau\,\delta_{x_{\tau,i},\, x_{0,i}} + (1 - \bar{\alpha}_\tau)\,\delta_{x_{\tau,i},\, [\mathrm{M}]} \tag{15-13}$$

**第二步：条件连续时间负 ELBO 目标（完整证明见[附录 C §21.2](21_appendix-advanced-math.md#sec-21-2)）**。给定不加掩码的多模态提示 $\mathbf{p}_0$（如音频特征或文本指令）与目标响应 $\mathbf{r}_0 \in \mathcal{V}^{L'}$，仅对 $\mathbf{r}_0$ 按式 `(15-13)` 加噪得 $\mathbf{r}_\tau$。由 **MDLM**（Sahoo 等，NeurIPS 2024，`arXiv:2406.07524`，Apache-2.0）系统化简的 Rao-Blackwellized 连续时间吸收态变分下界收敛为简洁的**加权掩码交叉熵**：

$$\mathcal{L}_{\mathrm{MDM}}(\theta) = -\mathbb{E}_{\tau \sim \mathcal{U}(0,1],\, (\mathbf{p}_0, \mathbf{r}_0),\, \mathbf{r}_\tau \sim q(\cdot \mid \mathbf{r}_0)}\!\left[\frac{-\bar{\alpha}'_\tau}{1 - \bar{\alpha}_\tau}\sum_{i=1}^{L'} \mathbb{I}\!\bigl[r_{\tau,i} = [\mathrm{M}]\bigr]\,\ln p_\theta\!\bigl(r_{0,i} \mid \mathbf{p}_0, \mathbf{r}_\tau\bigr)\right] \tag{15-14}$$

**退化极限与数值自检**：代入线性调度 $\bar{\alpha}_\tau = 1 - \tau$，权重恰好化简为 $-\bar{\alpha}'_\tau / (1 - \bar{\alpha}_\tau) = 1 / \tau$——这正是 8B 开源掩码扩散语言模型基座 **LLaDA**（Nie 等，`arXiv:2502.09992`，MIT）以及构建于其上的 DIFFA-2 与 LLaDA-TTS 的核心训练公式。直观上，随机掩码下期望被掩盖的 token 数正比于 $\tau$，乘以 $1/\tau$ 恰好抵消掩码数量缩放，使每个扩散时间尺度对总似然界的贡献严格平衡（进阶选读 §15.4.1 将证明该界在贝叶斯最优去噪器下与真实联合负对数似然精确零间隙相等）。

**第三步：反向并行解蔽与置信度/负熵重掩码（ReMDM，`arXiv:2503.00307`）**。推理从全掩码目标 $\mathbf{x}_1 = ([\mathrm{M}], \dots, [\mathrm{M}])$ 出发，划分 $S$ 个离散退火步 $1 = \tau_0 > \tau_1 > \dots > \tau_S = 0$；Wang 等人提出的 **ReMDM** 进一步允许对已解蔽但低置信的 token 执行迭代重掩码纠错，解锁推理期算力扩展（Inference-Time Scaling）。

在第 $s$ 步从 $\tau_{\mathrm{src}} = \tau_{s-1}$ 推进至 $\tau_{\mathrm{dst}} = \tau_s$ 时，双向 Transformer 仅做 **1 次前向**即可并行输出全部当前掩码集合 $\mathcal{M}_s = \{i : x_{\tau_{\mathrm{src}}, i} = [\mathrm{M}]\}$ 的后验分布 $p_\theta(\cdot \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{src}}})$：

1. 对所有 $i \in \mathcal{M}_s$，以温度 $T_{\mathrm{temp}}$（或核采样 top-$p$）采样候选 token $\hat{x}_i \sim p_\theta(\cdot \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{src}}})$；
2. 按**最大置信度** $c_i = p_\theta(\hat{x}_i \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{src}}})$ 或**负香农熵**（Omni-Diffusion 方案）为每个掩码位打分：

$$H_i = -\sum_{v \in \mathcal{V}} p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{src}}})\ln p_\theta(v \mid \mathbf{p}_0, \mathbf{x}_{\tau_{\mathrm{src}}}), \qquad \mathrm{Score}_i^{\mathrm{ent}} = -H_i \tag{15-15}$$

3. 依据调度目标剩余掩码数 $\lfloor L' (1 - \bar{\alpha}_{\tau_{\mathrm{dst}}}) \rfloor$，仅保留得分最高的 $K_s$ 个位置写入 $\hat{x}_i$，其余低置信度位置继续保持（或在 ReMDM 中重新置回）$[\mathrm{M}]$，留待下一步在更完整双向上下文中重新预测。

为什么步数过少会触发严重语音毛刺？因为同一轮中并行解蔽的所有 token 彼此**条件独立采样**——若 $S = 1$ 或 $S = 2$，相邻两个声学帧在看不到彼此结果的情况下同时落子，极易拼出不合法的共振峰跳变与音节断裂。

实验 `E15-09` 在 64 帧局部耦合序列上给出清晰的步数相变：置信度解蔽准确率随 $S$ 从 `47.79%`（$S=1$）、`72.40%`（$S=2$）跃升至 `99.09%`（$S=4$）、`99.61%`（$S=8$）与 `100.00%`（$S=16$）。同等 8 步下，置信度（`99.61%`）与负熵（`85.03%`）均大幅领先随机解蔽（`69.01%`）。

![图73 吸收掩码离散扩散步数精度曲线与调度对比：左图对比 1～16 步并行解蔽下置信度、负熵与随机策略的准确率爬升，右图对比线性与余弦调度的留存概率及 ELBO 权重分布](../figures/fig73_ch15_masked_diffusion_steps.png)

读**图 73** 时，左图展示了 $S = 2 \to 4 \to 8$ 之间的陡峭精度爬坡，说明局部耦合 token 只需少量迭代即可建立双向上下文一致性；右图精确绘制了线性 $\bar{\alpha}_{\mathrm{lin}}(\tau) = 1 - \tau$ 与余弦 $\bar{\alpha}_{\mathrm{cos}}(\tau) = \cos(\frac{\pi}{2}\tau)$（$\tau = 0.5$ 时掩码率 `0.2929`，与 `E15-08` 一致）的留存率及权重曲线，解释为何余弦调度在低噪声收尾区提供更细致的精修步数。

<a name="sec-15-3-2"></a>

### 15.3.2 块扩散流式 KV 缓存与三大旗舰：DIFFA-2、LLaDA-TTS 与 Omni-Diffusion

#### 1. 块扩散（Block Diffusion）：打破全序列扩散的流式延迟僵局

标准全序列离散扩散面临两道生产死穴：第一，所有 $L$ 个位置都参与双向自注意力，每一步都会改动上下文，导致常规自回归的 **KV 缓存完全失效**，总注意力计算量高达 $S_{\mathrm{full}}(L_p + L)^2$；第二，必须等整句全部 $S_{\mathrm{full}}$ 步解蔽完毕才能吐出第 1 帧可播放音频，导致首包音频延迟（TTFA）等于整句生成时长，且无法支持开放式不定长流式输出。

**块扩散（Block Diffusion / BD3-LM**，`arXiv:2503.09573`）由 Arriola 等人于 ICLR 2025 提出（Apache-2.0），在自回归与全序列扩散之间切出一条黄金折中：将目标序列切分为连续定长块 $\mathrm{Blk}_1, \dots, \mathrm{Blk}_{N_b}$，每块宽 $B_{\mathrm{blk}}$ 个 token。

**块间采用严格因果注意力**，已解蔽的历史块 $\mathrm{Blk}_{<b}$ 像自回归一样永久冻结于 KV 缓存；**当前活跃块 $\mathrm{Blk}_b$ 内部保持双向注意力**，并行执行 $S_{\mathrm{blk}}$ 步解蔽，首块一旦定稿立即送入流式声码器出声。

对比三种架构的总注意力计算对数（记提示长为 $L_p$，生成总长为 $L = N_b B_{\mathrm{blk}}$）：

$$\begin{aligned}
\mathcal{C}_{\mathrm{full}} &= S_{\mathrm{full}}\,(L_p + L)^2, \\
\mathcal{C}_{\mathrm{block}} &= \sum_{b=0}^{N_b - 1} S_{\mathrm{blk}}\,B_{\mathrm{blk}}\,\bigl(L_p + (b + 1)B_{\mathrm{blk}}\bigr), \\
\mathcal{C}_{\mathrm{AR}} &= \sum_{t=0}^{L - 1} \bigl(L_p + t + 1\bigr)
\end{aligned} \tag{15-16}$$

**双极限自检（实验 `E15-11`）**：令 $B_{\mathrm{blk}} = 1$、$S_{\mathrm{blk}} = 1$，式 `(15-16)` 的 $\mathcal{C}_{\mathrm{block}}$ 精确退化为纯自回归 $\mathcal{C}_{\mathrm{AR}}$（误差 `0.0`）；令 $B_{\mathrm{blk}} = L$、$S_{\mathrm{blk}} = S_{\mathrm{full}}$ 且 $L_p = 0$，它又精确退化为全序列扩散 $\mathcal{C}_{\mathrm{full}}$（误差 `0.0`）。

在 $L = 128$ 帧（$12.5\ \mathrm{Hz}$ 约 $10.2\ \mathrm{s}$）、提示 $L_p = 32$ 的流式任务上，相比 $32$ 步全序列扩散，取 $B_{\mathrm{blk}} = 16$（每块 $1.28\ \mathrm{s}$）、$S_{\mathrm{blk}} = 4$ 的块扩散将 TTFA 从 **`455.68 ms`** 压至 **`17.23 ms`**（加速 **`26.45×`**），并借 KV 缓存复用把总注意力计算削减 **`15.38×`**。

#### 2. 三大离散扩散旗舰架构剖析

1. **DIFFA（`arXiv:2507.18452`）与 DIFFA-2（`arXiv:2601.23161`）——离散扩散通用音频理解**：
   - 将冻结的 **Whisper-Large-V3** 编码器接入 **LLaDA-8B** 双向掩码离散扩散骨干。
   - **双适配器解耦设计**：一支*语义适配器*投影 Whisper 顶层特征以对齐语音识别与词义；另一支*声学适配器*利用 Q-Former 查询向量从 Whisper 中间层抽取副语言、情感与环境声线索，克服纯 ASR 编码器抑制非言语声学的老毛病。
   - **四阶段训练课程**：Stage 1 在 ASR 上仅训语义适配器 → Stage 2 在音频描述与副语言指令上联合训双适配器 → Stage 3 通过 LoRA 解冻 LLaDA-8B 在大规模音频指令上以式 `(15-14)` 执行 SFT → Stage 4 引入 **VRPO**（见 §15.3.3）执行扩散偏好对齐。
2. **LLaDA-TTS（`arXiv:2603.26364`，BRVoice）——固定步数并行合成与零样本词级语音编辑**：
   - **AR 到 dLLM 无缝迁移**：直接以自回归 **CosyVoice 3（`Qwen2-0.5B`）** 权重初始化，工作于 $25\ \mathrm{Hz}$ 单码本 FSQ 语音 token（$3^8 = 6{,}561$ 词表），把下三角因果掩码替换为全双向自注意力（仅掩蔽填充位），大幅降低从零预训练成本。
   - **固定 $S = 64$ 步解耦时长与延迟**：无论合成 3 秒短句还是 15 秒长句，均在固定 $64$ 步并行解蔽内经线性调度、温度核采样与 top-$K$ 置信度选择收束，再送入 CosyVoice 声码器还原 $24\ \mathrm{kHz}$ 波形。
   - **原生零样本词级语音编辑（插、删、替零重训）**：研究发现特定内部注意力头（如 `L16-H2` 与 `L11-H5`）精确承载了文本词与语音 token 的跨模态对齐。执行编辑时，系统先借这些对齐头定位目标词的语音 token 跨度，再向外各扩展一段**协同发音边界裕量**——替换任务两侧各扩 **$C = 5$ 个 token**，插入与删除任务各扩 **$S = 3$ 个 token**——随后冻结区间外全部声学 token，仅对带裕量的掩码区间跑常规双向解蔽，实现零接缝原位换词。实验 `E15-10` 复现了 $[40, 52)$ 词跨度配 $C=5$ 裕量（共 $22$ 个掩码 token）的编辑流程，外部改动数严格为 **`0`**，区间填充准确率达 **`100%`**。
3. **Omni-Diffusion（`arXiv:2603.06577`）——首个统一图文音多模态离散扩散全模态模型**：
   - 以 **Dream-7B-Instruct** 双向 dLLM 为共享底座，统一接管文本 BPE、视觉 **MAGViT-v2** 离散 token，以及语音理解 **SenseVoiceSmall** 与语音生成 **GLM-4-Voice** 离散 token，成为首个完全无自回归解码器的任意到任意（Any-to-Any）离散扩散全模态模型。
   - **衰减尾填充掩码（Attenuated Tail-Pad Masking）**：为防止变长多模态序列在训练期过度拟合尾部 `[PAD]` token，系统对尾部填充位的掩码损失显式乘以精确衰减系数 **$\gamma = 0.6$**。
   - **负熵解码与防两端向内坍缩的位置惩罚**：双向扩散在长序列上极易同时从句首和句尾向中间推进解蔽，导致两股生成流在序列中段碰撞出语法或韵律接缝。Omni-Diffusion 在负熵得分上叠加尾段**位置惩罚**，采用零基索引 $i \in \{0, \dots, L-1\}$ 并以权重 **$\gamma_p = 0.5$** 作用于末尾 $N^T = L - 100$ 个 token，配合对话控制符 Prefill（Special Token Pre-Infilling），引导序列呈现健康的全局到局部展开：

$$\mathrm{Score}_i^{\mathrm{omni}} = -H_i - \mathbb{I}\!\bigl[i \ge 100\bigr]\,\gamma_p\,\frac{i}{L}, \qquad i \in \{0, \dots, L - 1\} \tag{15-17}$$

实验 `E15-10` 在 $L = 140$ 序列上实测：启用 $\gamma_p = 0.5$ 后，末尾 40 个 token 的平均解蔽轮次由无惩罚时的第 **`4.725`** 步平稳后移至第 **`7.900`** 步，有效抑制了尾端抢跑与中段碰撞。

在语音识别与高效离散扩散主干侧，有两项需明确区分的前沿进展：其一是剑桥大学提出的音频条件掩码扩散语音识别与反思精炼模型 **Whisper-LLaDA**（Wang 等，`arXiv:2509.16622`）；其二是 Google DeepMind 发布的 **DiffusionGemma**（`arXiv:2608.00146`），采用总参 **25.2B / 激活 3.8B** MoE 离散扩散主干，单张 H100 推理吞吐约 `1,500 tok/s`，而 Khurdula 等人（`arXiv:2607.13013`）在此冻结离散扩散主干之上构建了音频原生语音识别适配模型 `diffusion-gemma-asr-small`。

为便于横向查阅，下表收束本章归口的七大范式 F 代表系统规格总账（所有参数均经一手论文核验）：

| 系统名称与 arXiv | 采样率与帧率 | 声学潜空间 / token 表征 | 序列主干架构 | 生成 / 解码机制 | 训练与对齐机制 |
|---|---|---|---|---|---|
| **MELLE**（`2407.08551`） | 16/24 kHz 梅尔帧率 | 连续梅尔谱帧（零 VQ） | 因果自回归 Transformer | 对角高斯变分采样头 + PostNet + 声码器 | 回归 + KL + **频谱通量损失** |
| **CALM / Pocket-TTS**（`2509.06926`） | 24 kHz → **12.5 Hz** 语音 / 25 Hz 音乐 | 连续 Mimi-VAE（$\mathbb{R}^{32}$ / $\mathbb{R}^{128}$） | 因果 Transformer（Pocket-TTS 约 100M） | **1 步 MLP 流映射头（LSD）** | **拉格朗日自蒸馏（LSD）** + 潜 CFG |
| **VibeVoice**（`2508.19205`） | 24 kHz → **7.5 Hz**（$3{,}200\times$） | 双路连续 **$\sigma$-VAE** + 语义编码器（$\mathbb{R}^{64}$） | Qwen2.5（1.5B / 7B，64k $\approx 90\ \mathrm{min}$） | 4 层 **Next-Token Diffusion**（123M / 40M） | DDPM / DPM-Solver + CFG |
| **VoxCPM2**（`2606.06928`） | **16 kHz 入 / 48 kHz 出**；25 Hz → 6.25 Hz | **非对称 AudioVAE V2**（$\mathbb{R}^{64}$）+ 512 维 9 级 FSQ | LocEnc → TSLM（28L）→ RALM（8L） | **LocDiT**（12L，$d=1024$）CFM 欧拉 + CFG | 端到端 CFM + FSQ 直通估计 |
| **DIFFA / DIFFA-2**（`2507.18452` / `2601.23161`） | 16 kHz Whisper 特征帧 | Whisper-Large-V3 + 双语义/声学 Q-Former | **LLaDA-8B** 双向掩码 dLLM | 迭代置信度并行解蔽（文本输出） | 四阶段课程 + **VRPO 反义 ELBO** |
| **LLaDA-TTS**（`2603.26364`） | 24 kHz → **25 Hz** | CosyVoice 3 单码本 FSQ（$3^8=6{,}561$） | **Qwen2-0.5B** 双向注意力迁移 | 固定 $64$ 步并行解蔽 + CosyVoice 声码器 | 掩码扩散 ELBO + **零样本对齐头编辑** |
| **Omni-Diffusion**（`2603.06577`） | 16/24 kHz 统一多模态 | SenseVoice + GLM-4-Voice + MAGViT-v2 + BPE | **Dream-7B-Instruct** 双向 dLLM | **负熵解码** + 位置惩罚（$\gamma_p=0.5$） | 衰减尾填充掩码（$\gamma=0.6$） |

<a name="sec-15-3-3"></a>

### 15.3.3 VRPO：离散扩散反义 ELBO 方差缩减偏好优化

> **跨章分工声明**：[第 11 章 §11.3～§11.4](11_sft-preference-and-audio-rl.md) 已系统建立自回归与流匹配音频模型的强化学习与偏好优化体系（DPO、SimPO、KTO、GRPO、GSPO、DiffRO、MGRD 与 DuplexPO）。离散扩散模型缺乏精确的逐 token 自回归对数似然，无法直接套用标准 DPO；由 **LLaDA 1.5**（Zhu 等，`arXiv:2505.19223`）率先提出并被 **DIFFA-2**（`arXiv:2601.23161`）引入音频对齐的**方差缩减偏好优化（VRPO）**集中在本节剖析，底层连续时间 ELBO 证明见[附录 C §21.2](21_appendix-advanced-math.md#sec-21-2)。

#### 1. 物理与统计直觉：为何把含噪 ELBO 塞进 DPO 会既“抖动”又“跑偏”

回忆第 11 章 §11.3 的 DPO 目标：给定音频提示 $\mathbf{x}$ 与偏好对 $(\mathbf{y}_w, \mathbf{y}_l)$（$\mathbf{y}_w$ 胜出、$\mathbf{y}_l$ 落败），DPO 依赖策略相对参考模型的精确对数似然比 $\ln[\pi_\theta(\mathbf{y}\mid\mathbf{x}) / \pi_{\mathrm{ref}}(\mathbf{y}\mid\mathbf{x})]$ 之差。

然而双向离散扩散模型缺乏闭式 $\ln \pi_\theta(\mathbf{y} \mid \mathbf{x})$，只能借随机扩散时间 $\tau$ 与掩码 $\mathbf{m}$ 构造蒙特卡洛 **ELBO 估计量** $\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y})$。

这里潜藏着一个关键统计陷阱：**即便 $\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y})$ 对真实 ELBO 无偏，代入严格凸函数 $f(z) = -\ln\sigma(z) = \ln(1 + e^{-z})$ 后，由琴生不等式必然引发系统性正向偏差**：

$$\mathbb{E}\!\bigl[-\ln\sigma(\beta_{\mathrm{DPO}}\,\hat{\Delta})\bigr] > -\ln\sigma\!\bigl(\beta_{\mathrm{DPO}}\,\mathbb{E}[\hat{\Delta}]\bigr) \tag{15-18}$$

二阶泰勒展开表明，这种非线性偏差与梯度的随机抖动都正比于估计量的方差 $\mathrm{Var}(\hat{\Delta})$。当训练步数宝贵、每条样本只允许做少量蒙特卡洛前向（例如总预算 $N_{\mathrm{mc}} = 8$ 次）时，朴素采样会让方差暴涨、偏好边界漂移甚至训练发散。**VRPO（Variance-Reduced Preference Optimization）**通过两根支柱从根源上压缩方差。

#### 2. 极小手算玩具例：反义配对如何凭空消灭一半以上方差

设某蒙特卡洛估计量 $X$ 在随机时间 $\tau \in (0, 1]$ 上单调递减，即 $\tau$ 越大上下文越稀薄、策略相对参考的优势越小，记作 $X(\tau) = 1 - \tau$，单次抽样方差为 $\mathrm{Var}(X) = \frac{1}{12} \approx 0.0833$。

1. **两次独立抽样平均**：$\bar{X}_{\mathrm{iid}} = \frac{1}{2}(X(\tau_1) + X(\tau_2))$，方差减半为 $\frac{1}{24} \approx 0.0417$。
2. **反义配对（Antithetic Pairing）**：令 $\tau_2 = 1 - \tau_1$，构造 $\tilde{X}_{\mathrm{anti}} = \frac{1}{2}(X(\tau_1) + X(1 - \tau_1)) = \frac{1}{2}((1-\tau_1) + \tau_1) \equiv 0.5$。因为两次抽样呈负相关（$\rho = -1$），组合方差 $\mathrm{Var}(\tilde{X}_{\mathrm{anti}}) = \frac{1}{2}(1 + \rho)\mathrm{Var}(X)$ 直接坍缩为 **`0`**。在真实的含随机掩码扩散 ELBO 中，$\rho$ 虽不至于达到 $-1$，但仍能稳定落在强烈负相关区间（如 $\rho \approx -0.48$），零额外算力即可斩断近半方差。

#### 3. 零跳步数学推导：DPO-ELBO 解析梯度、最优预算分配与反义估计量

**第一步：DPO-ELBO 目标与精确解析梯度**。设第 $k$ 次蒙特卡洛实现抽取扩散时间 $\tau_k \in (0, 1]$ 与二值掩码 $m_{k,i} = \mathbb{I}[y_{\tau_k, i} = [\mathrm{M}]]$，并记调度权重为 $w(\tau_k) = -\bar{\alpha}'_{\tau_k} / (1 - \bar{\alpha}_{\tau_k})$，则条件 ELBO 估计为：

$$\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}) = \frac{1}{N_{\mathrm{mc}}}\sum_{k=1}^{N_{\mathrm{mc}}} w(\tau_k)\sum_{i=1}^{L} m_{k,i}\,\ln p_\theta\!\bigl(y_i \mid \mathbf{x}, \mathbf{y}_{\tau_k}\bigr) \tag{15-19}$$

记策略与冻结参考模型的 ELBO 净优势差为 $\hat{\Delta}_{\mathrm{ELBO}} = \bigl(\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_w) - \hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_w)\bigr) - \bigl(\hat{\mathcal{B}}_{\pi_\theta}(\mathbf{y}_l) - \hat{\mathcal{B}}_{\pi_{\mathrm{ref}}}(\mathbf{y}_l)\bigr)$，则离散扩散的 DPO-ELBO 损失为：

$$\mathcal{L}_{\mathrm{DPO\text{-}E}}(\theta) = -\ln \sigma\!\bigl(\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}}\bigr) = \ln\!\bigl(1 + \exp(-\beta_{\mathrm{DPO}}\,\hat{\Delta}_{\mathrm{ELBO}})\bigr) \tag{15-20}$$

下面逐步推导式 `(15-20)` 对策略第 $k$ 次实现、第 $i$ 位、第 $v$ 维词表 logits $u_{k,i,v}^{(w)}$（胜出）与 $u_{k,i,v}^{(l)}$（落败）的精确解析梯度。

利用 $\frac{\mathrm{d}}{\mathrm{d}z}\ln(1 + e^{-z}) = -(1 - \sigma(z))$ 与 $\frac{\partial \ln p_\theta(y_i)}{\partial u_{k,i,v}} = \mathbb{I}[v = y_i] - p_\theta(v)$，链式法则给出：

$$\begin{aligned}
\frac{\partial \mathcal{L}_{\mathrm{DPO\text{-}E}}}{\partial u_{k,i,v}^{(w)}} &= -\frac{\beta_{\mathrm{DPO}}\,\bigl(1 - \sigma(\beta_{\mathrm{DPO}}\hat{\Delta}_{\mathrm{ELBO}})\bigr)}{N_{\mathrm{mc}}}\,w(\tau_k)\,m_{k,i}^{(w)}\,\Bigl(\mathbb{I}[v = y_{w,i}] - p_\theta(v \mid \mathbf{x}, \mathbf{y}_{w,\tau_k})\Bigr), \\
\frac{\partial \mathcal{L}_{\mathrm{DPO\text{-}E}}}{\partial u_{k,i,v}^{(l)}} &= +\frac{\beta_{\mathrm{DPO}}\,\bigl(1 - \sigma(\beta_{\mathrm{DPO}}\hat{\Delta}_{\mathrm{ELBO}})\bigr)}{N_{\mathrm{mc}}}\,w(\tau_k)\,m_{k,i}^{(l)}\,\Bigl(\mathbb{I}[v = y_{l,i}] - p_\theta(v \mid \mathbf{x}, \mathbf{y}_{l,\tau_k})\Bigr)
\end{aligned} \tag{15-21}$$

实验 `E15-12` 对式 `(15-21)` 的全部胜出与落败梯度分量执行中心有限差分校验，最大偏差低至 **`8.79e-11`**，确认推导精确无误。

**第二步：VRPO 支柱一——全方差定理证明 $n_{\mathrm{mask}} = 1$ 最优**。设总前向预算固定为 $N_{\mathrm{mc}} = n_\tau \times n_{\mathrm{mask}}$：抽取 $n_\tau$ 个独立时间 $\tau_j$，每个时间点下再抽 $n_{\mathrm{mask}}$ 个独立掩码。

记条件期望 $\mu(\tau) = \mathbb{E}[Z \mid \tau]$、条件方差 $v(\tau) = \mathrm{Var}(Z \mid \tau)$，应用全方差定律展开样本均值 $\bar{Z}_{n_\tau, n_{\mathrm{mask}}}$ 的总方差：

$$\mathrm{Var}\!\bigl(\bar{Z}_{n_\tau, n_{\mathrm{mask}}}\bigr) = \frac{\mathrm{Var}_\tau\bigl(\mu(\tau)\bigr)}{n_\tau} + \frac{\mathbb{E}_\tau\bigl[v(\tau)\bigr]}{n_\tau\, n_{\mathrm{mask}}} = \frac{\mathrm{Var}_\tau\bigl(\mu(\tau)\bigr)}{n_\tau} + \frac{\mathbb{E}_\tau\bigl[v(\tau)\bigr]}{N_{\mathrm{mc}}} \tag{15-22}$$

仔细审视式 `(15-22)` 的右端：在固定总预算 $N_{\mathrm{mc}}$ 下，第二项 $\mathbb{E}_\tau[v(\tau)] / N_{\mathrm{mc}}$ 是一个**完全不随分配比例改变的常数**；而第一项 $\mathrm{Var}_\tau(\mu(\tau)) / n_\tau$ 严格随时间采样数 $n_\tau$ 增大而单调缩小。因此，在任何正整数因子分解中，将时间采样拉满、每个时间点仅抽单次掩码——即 **$n_{\mathrm{mask}} = 1,\; n_\tau = N_{\mathrm{mc}}$**——是严格全局方差最小解。

**第三步：VRPO 支柱二——反义采样（Antithetic Sampling）**。记单次前向的 ELBO 估计量为 $\hat{\mathcal{B}}_1(\mathbf{y}; \tau, \mathbf{u}) \triangleq w(\tau)\sum_{i=1}^{L} m_i(\tau, \mathbf{u})\ln p_\theta(y_i \mid \mathbf{x}, \mathbf{y}_\tau)$。

在 $n_{\mathrm{mask}} = 1$ 基础上，把偶数预算 $N_{\mathrm{mc}}$ 两两配对：抽取 $N_{\mathrm{mc}}/2$ 组扩散时间 $\tau_k$ 与均匀随机数 $\mathbf{u}_k$，构造对称反义搭档 $\tau'_k = 1 - \tau_k$（截断于 $[\epsilon_\tau, 1]$ 时改取 $1 + \epsilon_\tau - \tau_k$）与 $\mathbf{u}'_k = \mathbf{1} - \mathbf{u}_k$，并共享给策略与参考模型（同构于[附录 C 式 `(21-22)`](21_appendix-advanced-math.md#sec-21-2-3)）：

$$\begin{aligned}
\tilde{\mathcal{B}}_{\pi_\theta}(\mathbf{y}) &= \frac{1}{N_{\mathrm{mc}}}\sum_{k=1}^{N_{\mathrm{mc}}/2}\Bigl[\hat{\mathcal{B}}_1(\mathbf{y};\, \tau_k, \mathbf{u}_k) + \hat{\mathcal{B}}_1(\mathbf{y};\, \tau'_k, \mathbf{1}-\mathbf{u}_k)\Bigr], \\
\mathrm{Var}\!\bigl(\tilde{\mathcal{B}}\bigr) &= \frac{1 + \rho}{N_{\mathrm{mc}}}\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_1\bigr) = (1 + \rho)\,\mathrm{Var}\!\bigl(\hat{\mathcal{B}}_{N_{\mathrm{mc}}}^{\mathrm{iid}}\bigr)
\end{aligned} \tag{15-23}$$

只要反义对相关系数 $\rho < 0$，总方差就在同预算 $N_{\mathrm{mc}}$ 次独立抽样 $\hat{\mathcal{B}}_{N_{\mathrm{mc}}}^{\mathrm{iid}}$ 基础上再乘以压缩因子 $(1 + \rho)$，进而同步压低式 `(15-18)` 中的非线性琴生偏差。

实验 `E15-13` 在固定预算 $N_{\mathrm{mc}} = 8$ 上完成三组同预算实测：朴素分配 $1\times 8$ 的 ELBO 优势方差高达 **`3.4186`**、琴生偏差 `0.02284`；切换至 VRPO 最优分配 $8\times 1$ 后方差骤降至 **`0.9498`**（缩小 `3.60×`）。

叠加反义配对后，实测反义对相关性达 **$\rho = -0.4769$**，总方差进一步压至 **`0.5753`**（累计降噪 **`5.94×`**），琴生偏差骤降至 **`0.00356`**（误差缩小 **`6.4×`**）。

![图74 离散扩散 VRPO 方差缩减与块扩散流式延迟对照：左图对比固定预算下朴素采样、最优分配与 VRPO 反义采样的 ELBO 方差与琴生偏差，右图展示块扩散相对全序列扩散的 26 倍 TTFA 压缩](../figures/fig74_ch15_vrpo_block_diffusion.png)

读**图 74** 时，左图把“相同 8 次前向算力”下的方差阶梯一眼呈现：单是改写预算分配便砍掉逾七成方差，再配反义采样连非线性琴生偏差也一并抹平；右图则把全序列扩散、块扩散与纯自回归的首包音频延迟放在同一对数坐标下，直观凸显块扩散对实时语音交互的解锁作用。

<a name="sec-15-3-4"></a>

### 15.3.4 语音编辑与声音转换全景（衔接第 6 章四象限 TTS 地图与 §6.4.3）

局部语音编辑（增、删、替、风格改写）与零样本声音转换（Voice Conversion, VC）天生需要同时关照左右声学上下文或实现内容-音色正交解耦，因此成为连接[第 6 章四象限 TTS 谱系及 §6.4.3](06_tts-speech-generation.md#sec-6-4-3)（`VoiceCraft` token 重排、`SSR-Speech`、`FreeVC`、`OpenVoice`）、[第 8 章 §8.4](08_music-sfx-av-generation.md#sec-8-4)（通用音频编辑分离）与本章连续流/离散扩散架构的天然枢纽。

下表以单一权威总账收束 2023～2026 年最具工程代表性的八大语音编辑与声音转换系统，涵盖免训练近邻检索、流匹配/扩散转换、迭代指令编辑与终身发音适配四类范式：

| 系统与核验 arXiv | 开源与许可风险 | 核心架构与编辑/转换机制 | 典型定位与优势 |
|---|---|---|---|
| **kNN-VC**（`arXiv:2305.18975`） | `bshall/knn-vc`（**MIT**） | 免训练多对多 VC：用目标说话人 WavLM 第 6 层 $k$-近邻帧直接替换源帧 + HiFi-GAN | 极简零训练教学基线，直观对照神经流式 VC |
| **FluentEditor / 2**（`2309.11725` / `2410.03719`） | `Ai-S2-Lab/FluentEditor` | 文本引导语音编辑，显式约束跨编辑边界的多尺度声学平滑与全局韵律一致 | 缓解传统局域补全在编辑接缝处的基频跳变与语速割裂 |
| **Audiobox**（`arXiv:2312.15821`） | Meta（主权重闭源；配套美学打分器 `CC-BY-4.0`） | 统一流匹配框架：支持自然语言与音频提示联合驱动语音/音效生成与局域填空编辑 | 连接通用声音生成与美学评估生态的关键流匹配先驱 |
| **Seed-VC**（`arXiv:2411.09943`） | `Plachtaa/seed-vc`（**`GPL-3.0` 强传染许可警告**） | Whisper 内容特征 + 说话人嵌入 + Diffusion Transformer 条件流匹配 | 兼顾低延迟语音与歌声零样本转换；**`GPL-3.0` 强传染条款不兼容闭源商用分发** |
| **Vevo**（`arXiv:2502.07243`，ICLR 2025） | `open-mmlab/Amphion`（代码 **MIT**；公开预训练权重继承 Emilia **`CC-BY-NC-4.0`**，`L05` 非商用限制） | 自监督码本信息瓶颈解耦内容与风格，级联流匹配统一零样本模仿与转换 | 单框架统一零样本 VC、口音转换、风格迁移与表现力 TTS；**商用部署须以洁净数据从零重训** |
| **Step-Audio-EditX**（`arXiv:2511.03601`） | `stepfun-ai/Step-Audio-EditX`（**Apache-2.0** 代码与权重） | 3B 音频 LLM + 大间隔合成 RL 后训练，无需额外风格嵌入实现多轮迭代编辑 | 精准迭代调控情绪、语风、副语言、语速与人声气口 |
| **Audio-Omni**（`arXiv:2604.10708`） | arXiv 预印本 | 融合 Qwen2.5-Omni 多模态理解与 DiT 扩散生成，构建通用音频编辑体系 `AudioEdit` | 打通音频理解推理与通用连续扩散编辑的统一多模态接口 |
| **FlowEdit**（`arXiv:2606.20518`） | arXiv 预印本 | 引入现代 Hopfield 联想记忆模块，在冻结流匹配 TTS 主干上执行终身发音修订 | 免重训增量纠正专有名词与罕见词发音，避免主干权重遗忘 |

将此表与 §15.3.2 的 **LLaDA-TTS**（`arXiv:2603.26364`，借助内部对齐头加双向边界裕量实现免重训零样本词级填空）及[第 6 章 §6.4.3](06_tts-speech-generation.md#sec-6-4-3) 的因果重排方案合并对照，工程选型脉络清晰可循。

需直接开箱的宽松许可商用声音转换优先 **kNN-VC（MIT）**；若选用 **Vevo**（Amphion **MIT** 代码），则须避开其继承 Emilia **`CC-BY-NC-4.0`**（`L05`）的公开预训练权重，并在洁净合规语料上重新训练（同时严守 **Seed-VC** 的 **`GPL-3.0` `strong_copyleft`** 合规边界）；需多轮情感与副语言精修优先 **Step-Audio-EditX（Apache-2.0）**；需双侧无缝字词替换则启用 **LLaDA-TTS** 或 **FluentEditor2**。

<a name="sec-15-3-5"></a>

### 15.3.5 离散扩散与块扩散路线的失效边界

> **本节失效边界**：吸收掩码离散扩散仍有三处显著工程短板：第一，全序列双向模型要求生成前预估目标总长度 $L$，过短会截断话语，过长则浪费大量尾部填充算力，且不兼容实时流式播放（必须切换为块扩散）；第二，当并行解蔽步数被压得过低（$S \le 2$）时，跨 token 条件独立采样会引发明显的音素拼缝与局部跳变；第三，在块扩散中若单块过小（$B_{\mathrm{blk}} \le 2$），多步迭代开销反而超过纯自回归单步前向，丧失并行吞吐优势。

---

<a name="sec-15-4"></a>

## 15.4 [★★ 进阶选读] 连续时间吸收态 ELBO 似然界与 $\sigma$-VAE 暴露偏差稳定性分析

本节面向希望追根溯源的研究型读者，给出两条核心数学结论的零跳步推导：其一，为什么式 `(15-14)` 中的加权掩码交叉熵在连续时间极限下是精确紧致的变分似然界（完整连续时间马尔可夫链生成器证明见[附录 C §21.2](21_appendix-advanced-math.md#sec-21-2)）；其二，$\sigma$-VAE 如何在暴露偏差发散与后验信息坍缩之间切出一条可计算的设计走廊。

<a name="sec-15-4-1"></a>

### 15.4.1 连续时间吸收态 ELBO 的精确紧性与调度不变性（→ 附录 C §21.2）

在离散时间 $N$ 步吸收态马尔可夫链中（遵循 **MDLM**，`arXiv:2406.07524`），令步长 $\Delta\tau = 1 / N$、网格点 $\tau_k = k / N$。由贝叶斯规则，在 $\mathbf{x}_0$ 已知时，从 $\tau$ 退至 $\tau_{\mathrm{dst}} = \tau - \Delta\tau$ 的真实单坐标后验转移只有两种情形：若当前位未掩码（$x_{\tau,i} \neq [\mathrm{M}]$），由于吸收态不可逆，上一时刻必为 $x_{0,i}$，后验概率为 $1$（KL 为 $0$）；若处于吸收态（$x_{\tau,i} = [\mathrm{M}]$），则以概率

$$p_{\mathrm{unmask}}(\tau, \Delta\tau) = \frac{\bar{\alpha}_{\tau - \Delta\tau} - \bar{\alpha}_\tau}{1 - \bar{\alpha}_\tau} \approx \frac{-\bar{\alpha}'_\tau\,\Delta\tau}{1 - \bar{\alpha}_\tau}$$

脱掩回到真实 token $x_{0,i}$，并以互补概率 $1 - p_{\mathrm{unmask}}$ 继续留在 $[\mathrm{M}]$。将参数化反向转移 $p_\theta(x_{\tau-\Delta\tau, i} \mid \mathbf{x}_\tau)$ 设为：以同样速率 $p_{\mathrm{unmask}}$ 按去噪器预测 $p_\theta(x_{0,i} \mid \mathbf{x}_\tau)$ 脱掩。此时单步 KL 散度在所有已掩码位置上展开，保留至 $O(\Delta\tau)$ 一阶项并令 $N \to \infty$，黎曼和收敛为积分形式：

$$\mathcal{L}_{\mathrm{ELBO}}^{\infty}(\theta) = \int_{0}^{1} \frac{-\bar{\alpha}'_\tau}{1 - \bar{\alpha}_\tau}\,\mathbb{E}_{q(\mathbf{x}_\tau \mid \mathbf{x}_0)}\!\left[\sum_{i=1}^{L} \mathbb{I}\!\bigl[x_{\tau,i} = [\mathrm{M}]\bigr]\,\bigl(-\ln p_\theta(x_{0,i} \mid \mathbf{x}_\tau)\bigr)\right]\mathrm{d}\tau \tag{15-24}$$

下面在一个可完全手算的 **2 token 耦合联合分布 $p(x_1, x_2)$** 上检验式 `(15-24)` 的两项深刻性质（对应实验 `E15-14`，一般 $L$ 维连续时间生成器推广见[附录 C §21.2](21_appendix-advanced-math.md#sec-21-2)）。

对任意严格单调的调度函数 $\bar{\alpha}_\tau$（$\bar{\alpha}_0 = 1, \bar{\alpha}_1 = 0$），设贝叶斯最优去噪器精确输出条件后验 $p^*(x_{0,i} \mid \mathbf{x}_\tau)$。在时间 $\tau$，四个掩码事件对应的条件交叉熵期望分别为：

- 仅第 1 位被掩码：概率 $(1 - \bar{\alpha}_\tau)\bar{\alpha}_\tau$，交叉熵 $H(X_1 \mid X_2)$；
- 仅第 2 位被掩码：概率 $\bar{\alpha}_\tau(1 - \bar{\alpha}_\tau)$，交叉熵 $H(X_2 \mid X_1)$；
- 两位同时被掩码：概率 $(1 - \bar{\alpha}_\tau)^2$，交叉熵 $H(X_1) + H(X_2)$；
- 两位均未掩码：交叉熵为 $0$。

代入式 `(15-24)`，先消去公因子 $(1 - \bar{\alpha}_\tau)$，再做变量代换 $u = \bar{\alpha}_\tau$。由于 $\mathrm{d}u = \bar{\alpha}'_\tau\,\mathrm{d}\tau$ 且积分限从 $u(0) = 1$ 翻至 $u(1) = 0$，负号恰好消去：

$$\begin{aligned}
&\mathcal{L}_{\mathrm{ELBO}}^{\infty}(p^*) \\
&\quad = \int_{0}^{1} (-\bar{\alpha}'_\tau)\Bigl[\bar{\alpha}_\tau\bigl(H(X_1 \mid X_2) + H(X_2 \mid X_1)\bigr) \\
&\qquad\qquad\qquad + (1 - \bar{\alpha}_\tau)\bigl(H(X_1) + H(X_2)\bigr)\Bigr]\mathrm{d}\tau \\
&\quad = \int_{0}^{1} \Bigl[u\bigl(H(X_1 \mid X_2) + H(X_2 \mid X_1)\bigr) \\
&\qquad\qquad + (1 - u)\bigl(H(X_1) + H(X_2)\bigr)\Bigr]\mathrm{d}u \\
&\quad = \frac{1}{2}\bigl(H(X_1 \mid X_2) + H(X_2 \mid X_1)\bigr) + \frac{1}{2}\bigl(H(X_1) + H(X_2)\bigr) \\
&\quad = \frac{1}{2}\bigl(H(X_1) + H(X_2 \mid X_1)\bigr) + \frac{1}{2}\bigl(H(X_2) + H(X_1 \mid X_2)\bigr) \\
&\quad = H(X_1, X_2)
\end{aligned} \tag{15-25}$$

式 `(15-25)` 揭示了两条深刻结论。第一，**连续时间吸收态 ELBO 对调度函数 $\bar{\alpha}_\tau$ 严格不变**：只要去噪器足够强，线性、余弦与余弦平方调度享有完全相同的紧致似然界，最优值精确等于真实联合熵 $H(X_1, X_2)$（零变分间隙）。

第二，若参数化模型退化为忽略双向上下文耦合的独立分解模型 $q(x_{0,i} \mid \mathbf{x}_\tau) = p(x_i)$，第一项中的条件熵变为边缘熵，积分结果精确为 $H(X_1) + H(X_2) = H(X_1, X_2) + I(X_1; X_2)$，超额损失恰好等于互信息 $I(X_1; X_2)$。

实验 `E15-14` 在强相关 $4\times 4$ 联合分布上以 400 点高斯-勒让德求积验算（联合熵 `2.044659`，互信息 `0.521609` nats）：线性与余弦调度的贝叶斯最优间隙分别为 `0.0` 与 `8.88e-16`，独立分解模型 ELBO 为 `2.566268 nats`，超额部分与互信息偏差精确为 `0.0`。

<a name="sec-15-4-2"></a>

### 15.4.2 $\sigma$-VAE 暴露偏差李雅普诺夫稳定下界与后验坍缩上界

在 §15.2.2 中我们直观看到 $\sigma$-VAE 存在一个“既不能太小、也不能太大”的甜点区间。下面用线性高斯动力学与香农率失真不等式，把这组上下界精确写出来。

设连续声学潜态遵循各向同性平稳线性高斯过程 $\mathbf{z}_{t+1} = a \mathbf{z}_t + \mathbf{u}_t$，每维方差为 $\sigma_z^2$。在常规无噪自编码器上，预测器对分布外偏移 $\mathbf{e}_t = \hat{\mathbf{z}}_t - \mathbf{z}_t$ 引入未正则化反馈增益 $\eta > 0$，形成不稳定闭环系数 $a + \eta > 1$。

在训练输入端注入方差为 $\sigma_{\mathrm{inj}}^2$ 的独立 $\sigma$-VAE 噪声后，状态回归获得期望岭收缩因子 $\gamma = \sigma_z^2 / (\sigma_z^2 + \sigma_{\mathrm{inj}}^2)$，闭环误差递推满足 $\mathbf{e}_{t+1} = \lambda_{\mathrm{cl}}\,\mathbf{e}_t + \boldsymbol{\xi}_t$，其中 $\lambda_{\mathrm{cl}} = \gamma(a + \eta)$。

1. **李雅普诺夫长期稳定下界（防暴露偏差爆炸）**：要求误差方差在 $T \to \infty$（如 90 分钟 $40{,}500$ 帧播客）下有界，等价于闭环谱半径严格收缩 $|\lambda_{\mathrm{cl}}| < 1$：

$$\frac{\sigma_z^2}{\sigma_z^2 + \sigma_{\mathrm{inj}}^2}(a + \eta) < 1 \iff \sigma_{\mathrm{inj}} > \sigma_{\min} \triangleq \sigma_z\sqrt{\max(a + \eta - 1,\; 0)} \tag{15-26}$$

2. **后验坍缩容量上界（防信息瓶颈塌陷）**：与此同时，噪声注入把每个 $D$ 维潜帧的高斯信道容量限制在 $\frac{D}{2}\log_2(1 + \sigma_z^2 / \sigma_{\mathrm{inj}}^2)$ 比特。为不失真地承载帧率 $f_r$ 下最低必需的语音声学信息率 $R_{\min}$（单位 $\mathrm{bps}$），单帧容量必须满足 $f_r \cdot \frac{D}{2}\log_2(1 + \sigma_z^2 / \sigma_{\mathrm{inj}}^2) \ge R_{\min}$，反解出噪声尺度的信息论上限：

$$\sigma_{\mathrm{inj}} \le \sigma_{\max} \triangleq \frac{\sigma_z}{\sqrt{2^{2 R_{\min} / (D f_r)} - 1}} \tag{15-27}$$

合二为一，**$\sigma$-VAE 的可行工程走廊即半开区间 $(\sigma_{\min}, \sigma_{\max}]$**。若模型将帧率压得过低（$f_r$ 过小）且通道维数 $D$ 过窄，指数项 $2^{2 R_{\min}/(D f_r)}$ 会迅速放大并把 $\sigma_{\max}$ 压到 $\sigma_{\min}$ 以下，导致稳定区间彻底消失——这正是 VibeVoice 在压低到 $7.5\ \mathrm{Hz}$ 时把连续声学潜维设到宽裕的 $D = 64$、并额外并联无 VAE 瓶颈的 $340\mathrm{M}$ 语义编码器的深层数学缘由。

---

<a name="sec-15-5"></a>

## 15.5 失效边界总账、6 段试听音频与 14 道零 GPU 练习（E15-01 ～ E15-14）

<a name="sec-15-5-1"></a>

### 15.5.1 全章核心机制失效边界与范式选型总表

在进入听觉对照与动手实验前，用一张总表收束范式 F 四组核心机制的适用场景、一句话可证伪失效边界与工程替代手段：

| 机制与代表系统 | 最佳适用场景 | 一句话可证伪失效边界 | 工程替代或补救手段 |
|---|---|---|---|
| **变分高斯连续 AR（MELLE）** | 轻量单阶段无 VQ 短中句语音合成 | 纯 $L_2$ 回归引发频谱模糊与帧停滞；单峰高斯难以表达复杂多峰韵律与长时稳定 | 加入频谱通量损失 $\mathcal{L}_{\mathrm{flux}}$；长句升级为 $\sigma$-VAE + 逐帧扩散头 |
| **$\sigma$-VAE + 逐 token 扩散 / LSD（VibeVoice、CALM/Pocket-TTS）** | 90 分钟超长多人播客或端侧高保真连续语音流 | 无 $\sigma$-VAE 噪声注入时 $\lambda_{\mathrm{cl}} > 1$ 在数十秒后漂移崩溃；过度注入（$\sigma_{\mathrm{inj}} > \sigma_{\max}$）触发后验坍缩发闷；未蒸馏多步头令 CPU 实时率超 $1$ | 将 $\sigma_{\mathrm{inj}}$ 锚定在 $(\sigma_{\min}, \sigma_{\max}]$ 稳定窗；端侧部署采用 CALM / LSD 单步流映射头 |
| **非对称 16→48 kHz VAE + 块流匹配（VoxCPM2）** | 录音室级 48 kHz 零样本高相似度语音合成 | 非对称超分本质是先验补全，对分布外高频乐器泛音或特殊声学指纹无法保证物理保真 | 结合半离散 FSQ（$512\times 9$）稳定语义骨架，工业声学检测场景仍保留原始 $48\ \mathrm{kHz}$ 输入 |
| **吸收掩码离散扩散、块扩散与 VRPO（DIFFA-2、LLaDA-TTS、Omni-Diffusion）** | 原生零样本词级语音编辑、图文音统一生成与并行音频理解 | 全序列扩散无法复用 KV 缓存且 TTFA 等于全句时长；$S \le 2$ 步并行解蔽引发拼缝毛刺；朴素 DPO-ELBO 在低预算下高方差且有琴生偏差 | 流式部署采用块扩散（$B_{\mathrm{blk}} = 16$）；对齐采用 VRPO（$n_{\mathrm{mask}}=1$ + 反义采样）；长句叠加尾段位置惩罚 $\gamma_p = 0.5$ |

<a name="sec-15-5-2"></a>

### 15.5.2 6 段确定性试听音频对照（共享导出增益）

> **机制验证合成音频试听提示（六轨共用导出增益 `1.3255`，请先调低音量，禁用自动播放）**：以下 6 段 $16\ \mathrm{kHz}$ 单声道音频由 [`generate_ch15_audio.py`](../codes/chapters/ch15/examples/generate_ch15_audio.py) 从同一条 $2.56\ \mathrm{s}$、$25\ \mathrm{Hz}$（$64$ 帧）连续五元音共振峰潜轨迹确定性合成，全程严格禁用逐文件峰值归一化，完整元数据记录于 [`MANIFEST.json`](../codes/chapters/ch15/audio/MANIFEST.json)。它们将本章三大物理机制直接转化为可听辨的对照。

| 音频文件 | 共享增益 | RMS / Peak (dBFS) | 相对参考对数梅尔 RMSE | 核心诊断指标与听觉观察要点 |
|---|---|---|---|---|
| [`ch15_ref_clean_phrase.wav`](../codes/chapters/ch15/audio/ch15_ref_clean_phrase.wav) | `1.3255` | $-19.13$ / $-6.67$ | $0.0000$ | 干净参考锚点：连续平滑演化的 `/a/-/i/-/e/-/u/-/o/` 五音节语调与清晰共振峰 |
| [`ch15_discrete_low_bitrate_buzz.wav`](../codes/chapters/ch15/audio/ch15_discrete_low_bitrate_buzz.wav) | `1.3255` | $-18.18$ / $-6.01$ | $5.4270$ | 低码率离散量化蜂鸣：12.5 Hz 粗糙 4 质心单码本带来明显阶梯音高跳变与高频蜂鸣 |
| [`ch15_cont_ar_drift_no_sigma.wav`](../codes/chapters/ch15/audio/ch15_cont_ar_drift_no_sigma.wav) | `1.3255` | $-17.43$ / $-1.41$ | $5.8186$ | 无 $\sigma$-VAE 连续 AR 暴露偏差（$\lambda_{\mathrm{cl}}=1.07$）：前半段 RMSE `3.3408` 尚可辨认，后半段漂移飙升至 **`7.5300`** 并爆发金属畸变 |
| [`ch15_cont_ar_sigma_vae_stable.wav`](../codes/chapters/ch15/audio/ch15_cont_ar_sigma_vae_stable.wav) | `1.3255` | $-19.21$ / $-6.77$ | **$0.6136$** | $\sigma$-VAE 稳态连续轨迹（$\sigma=0.40, \lambda_{\mathrm{cl}}=0.9224$）：后半段 RMSE 仅 **`0.5933`**（比无 $\sigma$-VAE 低 `12.7×`），全程紧贴参考共振峰 |
| [`ch15_discrete_diff_2step.wav`](../codes/chapters/ch15/audio/ch15_discrete_diff_2step.wav) | `1.3255` | $-18.93$ / $-6.86$ | $1.2671$ | 2 步吸收掩码离散扩散：token 准确率仅 `56.25%`（转移连贯度 `42.86%`），可听见孤立帧跳变与生硬音节衔接 |
| [`ch15_discrete_diff_8step.wav`](../codes/chapters/ch15/audio/ch15_discrete_diff_8step.wav) | `1.3255` | $-19.04$ / $-6.85$ | $0.7307$ | 8 步迭代置信度细化：token 与转移准确率双双升至 **`100%`**，听感显著平滑；残余 `0.7307` 直观体现离散词表相对连续轨迹的不可约量化地板（高于 $\sigma$-VAE 连续方案的 `0.6136`） |

<a name="sec-15-5-3"></a>

### 15.5.3 14 道零 GPU 动手练习（`E15-01` ～ `E15-14`）

本章全部 14 道练习的纯 NumPy 零 GPU 实现位于 [`chapter15_experiments.py`](../codes/chapters/ch15/chapter15_experiments.py)，核心算法核位于 [`discrete_diffusion_toy.py`](../codes/chapters/ch15/core/discrete_diffusion_toy.py)。在仓库根目录运行以下命令，不到 0.3 秒即可完成全套数值实验与音频完整性校验：

```bash
.venv/bin/python -m codes.chapters.ch15.chapter15_experiments
.venv/bin/python -m codes.chapters.ch15.examples.generate_ch15_audio --check
```

| 练习层级 | 题号范围 | 核心训练主题 |
|---|---|---|
| **基础与核心练习** | [E15-01](#e15-01)～[E15-11](#e15-11) | 连续与离散容量账本、MELLE 频谱通量、$\sigma$-VAE 李雅普诺夫稳态、VibeVoice 续航、CALM/LSD 单步流与 Pocket-TTS RTF、VoxCPM2 非对称超分、吸收态离散扩散与块扩散流式加速 |
| **★ 进阶与前沿延伸练习** | [E15-12](#e15-12)～[E15-14](#e15-14) | VRPO 离散扩散 DPO-ELBO 解析梯度校验、固定预算反义方差与琴生偏差缩减、连续时间吸收态 ELBO 零间隙与互信息定理 |

<a id="e15-01"></a>

#### E15-01：离散多码本开销与连续高斯潜容量账本对比

**题目**：考虑一段时长 $10\,\mathrm{s}$、采样率 $24\,\mathrm{kHz}$、帧率 $12.5\,\mathrm{Hz}$ 的语音流。按式 `(15-1)` 对比以下两种表征：（1）8 码本、词表 $2{,}048$ 的离散 RVQ 流的压缩比、比特率、延迟模式滞后与展平 token 数；（2）32 维、信噪比 $20\,\mathrm{dB}$ 的连续高斯潜流的帧数、香农等效容量及相对离散流的容量比。

**参考答案**：采样率 $24\,\mathrm{kHz}$ 降至 $12.5\,\mathrm{Hz}$ 对应 $1{,}920\times$ 压缩（每帧 $80\,\mathrm{ms}$），$10\,\mathrm{s}$ 音频共 $125$ 帧。离散 8 码本流每码 $\log_2 2048 = 11\,\mathrm{bits}$，总码率为 $12.5 \times 8 \times 11 = 1{,}100.0\,\mathrm{bps}$；采用延迟模式需额外付出 $(8 - 1) \times 80 = 560.0\,\mathrm{ms}$ 滞后，若展平输入主干则膨胀为 $1{,}000$ token。

在同等 $12.5\,\mathrm{Hz}$ 下，32 维连续流仅占 $125$ 帧（零延迟滞后、序列短 $8\times$），由式 `(15-1)` 得香农信道容量 $12.5 \times 16 \log_2(101) = 1{,}331.6\,\mathrm{bps}$，容量为离散方案的 $1.211\times$。连续潜表征能以极短单流序列承载高信息密度，直接缓解长音频注意力瓶颈。

<a id="e15-02"></a>

#### E15-02：对角高斯 NLL 退化校验与 MELLE 频谱通量防停滞

**题目**：首先在 4 维玩具帧上，设对角高斯各维同方差 $\sigma = 0.5$，核验式 `(15-2)`～`(15-3)` 的对角高斯 NLL 是否与各向同性闭式解严格一致。随后在 $24 \times 16$ 演化频谱上取 $\lambda_{\mathrm{KL}} = 0.01, \lambda_{\mathrm{flux}} = 0.5$，按式 `(15-4)` 对比“机械抄写上一真值帧 $\mathbf{y}_{t-1}^{\mathrm{gt}}$”与“跟随真实动态轨迹”两类预测的通量损失与总损失。

**参考答案**：当各维对数方差均设为 $\ln(0.5^2)$ 时，逐维对角高斯 NLL 与各向同性解析式之间的数值误差精确为 $0.0$，验证两者在常方差极限下完全等价。

在 $24 \times 16$ 演化梅尔谱上（按式 `(15-4)` 沿 16 个梅尔通道求和并对时间步取均值），若解码器退化为偷懒抄写上一真值帧，频谱通量项 $\mathcal{L}_{\mathrm{flux}} = 0.0$，总损失高达 $4.2101$；反之，紧跟真实动态演化的预测将频谱通量项拉低至 $-3.4561$（精确 $-3.456075$），总损失显著降至 $-0.4836$。引入显式通量奖励可有效打破连续回归模型的“帧停滞”局部最优。

<a id="e15-03"></a>

#### E15-03：连续自回归暴露偏差漂移与 $\sigma$-VAE 李雅普诺夫稳态

**题目**：在 $120$ 步、$8$ 维周期潜轨迹上设定真实转移系数 $a = 0.96$、未正则反馈增益 $\eta = 0.08$、单步预测噪声 $0.035$（40 次试验）。按式 `(15-5)` 与式 `(15-26)`～`(15-27)` 计算临界噪声下界 $\sigma_{\min}$，并对比 $\sigma_{\mathrm{inj}} \in \{0.0, 0.35, 2.0\}$ 三档下的闭环特征值 $\lambda_{\mathrm{cl}}$、末帧误差 RMS 及高噪声下的单维信道容量。

**参考答案**：由式 `(15-26)` 求得临界稳定下界 $\sigma_{\min} = \sigma_z\sqrt{a + \eta - 1} = 0.1414$。无噪声注入（$\sigma_{\mathrm{inj}} = 0.0$）时闭环放大因子 $\lambda_{\mathrm{cl}} = 1.04 > 1$，微小暴露偏差在 120 步内呈指数失控，末帧误差 RMS 飙升至 $12.6183$。

施加适度 $\sigma$-VAE 训练噪声（$\sigma_{\mathrm{inj}} = 0.35 > \sigma_{\min}$）后，维纳收缩将闭环特征值压至 $\lambda_{\mathrm{cl}} = 0.8353 < 1$，含微弱岭收缩偏置项与单步噪声 `0.035` 的末帧 RMS 稳稳收敛在 $0.0944$（样本潜空间信噪比 $5.932\,\mathrm{dB}$）。若过度加大至 $\sigma_{\mathrm{inj}} = 2.0$，虽仍稳定，但单维信道容量坍塌至 $0.0849\,\mathrm{bits/dim}$，触发后验坍缩与音质发闷。工程上须把注入噪声精确锁定在稳态走廊 $(\sigma_{\min}, \sigma_{\max}]$ 内。

<a id="e15-04"></a>

#### E15-04：VibeVoice 精确步幅链与 64k 上下文 90 分钟续航核算

**题目**：依据式 `(15-6)` 核对 Microsoft VibeVoice 在 $24\,\mathrm{kHz}$ 采样率、六级下采样步幅链 $[8, 5, 5, 4, 2, 2]$ 下的总压缩比、帧率、单帧时长与 90 分钟语音总帧数。设主干上下文上限为 $65{,}536$ token 并预留 $20\%$ 文本开销，对比 VibeVoice $7.5\,\mathrm{Hz}$、$12.5\,\mathrm{Hz}$ 单流模型与 $50\,\mathrm{Hz}$ 8 码本展平流各自支持的最大音频分钟数。

**参考答案**：六级步幅连乘得总压缩比 $8 \times 5 \times 5 \times 4 \times 2 \times 2 = 3{,}200\times$，帧率降至 $24{,}000 / 3{,}200 = 7.5\,\mathrm{Hz}$，每帧跨度 $133.333\,\mathrm{ms}$。生成 90 分钟长播客仅需 $90 \times 60 \times 7.5 = 40{,}500$ 帧，轻松装入 64k 窗口。

扣除 20% 文本后剩余 $52{,}428$ 音频 token 预算：VibeVoice 最长可连续承载 $116.51\,\mathrm{min}$ 语音；$12.5\,\mathrm{Hz}$ 单流上限为 $69.90\,\mathrm{min}$；而 $50\,\mathrm{Hz}$ 8-RVQ 展平流每秒消耗 400 token，续航骤缩至 $2.18\,\mathrm{min}$。超低帧率连续潜表征是突破小时级多说话人长音频上下文墙的钥匙。

<a id="e15-05"></a>

#### E15-05：CALM / LSD 单步流映射与多步 CFM 数值积分精度对比

**题目**：在式 `(15-8)` 与 `(15-10)` 定义的 4 维弯曲螺线流（角速度 $\omega = 2.4$）上，分别检验拉格朗日自蒸馏（LSD）流映射的单步跳转误差、半群自洽误差与中心差分拉格朗日 PDE 残差，再与传统条件流匹配（CFM）欧拉法（1/4/16 步）和中点法（4/16 步）的终点误差对比。

**参考答案**：解析流映射满足精确半群演化，在单步跳转（$\tau: 0 \to 1$）与两段复合（$0 \to 0.35 \to 0.8$）校验中误差均为精确 $0.0$；在 $\tau = 0.45$ 处的中心差分拉格朗日 PDE 残差仅 $1.41 \times 10^{-10}$，确认流映射与瞬时速度场严格自洽。

相比之下，沿弯曲流线作数值积分的 CFM 面临明显的曲率离散误差：欧拉法 1 步误差高达 $8.0829$，增至 4 步仍有 $1.3596$，直至 16 步才降至 $0.0408$；二阶中点法 4 步与 16 步误差分别为 $0.2126$ 与 $0.0153$。通过自蒸馏直接学习双时间流映射，可把多步弯曲积分一步坍缩为零曲率误差。

<a id="e15-06"></a>

#### E15-06：Pocket-TTS 高斯温度先验、潜空间 CFG 与 CPU 实时率核算

**题目**：在 [E15-05](#e15-05) 的连续流模型上，依据式 `(15-11)` 取高斯温度 $T_{\mathrm{temp}} = 0.7$、在 $\tau = 0.25$ 处取潜空间无分类器引导权重 $w_{\mathrm{cfg}} = 2.0$，计算先验标准差与 CFG 速度矢量范数。在 $12.5\,\mathrm{Hz}$（$80\,\mathrm{ms}$/帧）CPU 推理预算下（主干 $11.0\,\mathrm{ms}$、单次流头前向 $2.0\,\mathrm{ms}$），对比单步 LSD 头与 16 步 CFG 流匹配头的 RTF 与综合加速比。

**参考答案**：温度 $T_{\mathrm{temp}} = 0.7$ 将初始高斯采样标准差柔和收缩至 $\sqrt{0.7} = 0.83666$，抑制尾部奇异采样；在 $\tau = 0.25$ 处无分类器引导组合出的潜空间速度范数为 $14.0597$。

落到 $80\,\mathrm{ms}$ 帧预算上：单步 LSD 头仅需 $11.0 + 1 \times 2.0 = 13.0\,\mathrm{ms}$，实测 $\mathrm{RTF} = 0.1625$（达到 $6.154\times$ CPU 实时吞吐）；而 16 步 CFG 流匹配需 $32$ 次头前向，单帧耗时 $11.0 + 32 \times 2.0 = 75.0\,\mathrm{ms}$（$\mathrm{RTF} = 0.9375$，逼近卡顿红线）。LSD 单步蒸馏带来了 $5.769\times$ 端到端 CPU 推理加速。

<a id="e15-07"></a>

#### E15-07：VoxCPM2 非对称 16→48 kHz AudioVAE V2 与半离散 FSQ 容量

**题目**：按式 `(15-12)` 核对 OpenBMB VoxCPM2 的非对称编解码架构：输入 $16\,\mathrm{kHz}$、输出 $48\,\mathrm{kHz}$，编码步幅链 $[2, 5, 8, 8]$、解码步幅链 $[8, 6, 5, 2, 2, 2]$，局部块长 $P = 4$，语义瓶颈采用 512 维、$L = 9$ 级有限标量量化（FSQ）。计算 $R_{\mathrm{enc}}$、$R_{\mathrm{dec}}$、非对称比、潜帧率、LM 块率、奈奎斯特带宽增量、每块 FSQ 比特容量及随机样本激活的格点数。

**参考答案**：编码总下采样 $R_{\mathrm{enc}} = 2 \times 5 \times 8 \times 8 = 640$，解码总上采样 $R_{\mathrm{dec}} = 8 \times 6 \times 5 \times 2 \times 2 \times 2 = 1{,}920$，非对称超分比 $\rho_{\mathrm{asym}} = 1{,}920 / 640 = 3.0$，在重构阶段将奈奎斯特上限由 $8.0\,\mathrm{kHz}$ 推展至 $24.0\,\mathrm{kHz}$（净增 $+16.0\,\mathrm{kHz}$）。

两侧在瓶颈处完美对齐于 $16{,}000 / 640 = 25.0\,\mathrm{Hz}$ 潜帧率；经 $P = 4$ 打包后，主干自回归步率进一步压低至 $6.25\,\mathrm{Hz}$。512 维 9 级 FSQ 单块信息容量高达 $512 \log_2 9 = 1{,}623.0\,\mathrm{bits/patch}$，且经直通估计器测试全部 9 个离散格点均被充分激活，兼顾语义稳定与 48 kHz 高保真。

<a id="e15-08"></a>

#### E15-08：吸收态离散扩散线性与余弦调度及经验掩码率核验

**题目**：按式 `(15-13)`～`(15-14)` 对比吸收态离散扩散的线性调度 $\bar{\alpha}_\tau = 1 - \tau$ 与余弦调度 $\bar{\alpha}_\tau = \cos(\frac{\pi}{2}\tau)$：计算 $\tau = 0.25$ 处的线性 ELBO 权重、余弦掩码概率与余弦 ELBO 权重，以及 $\tau = 0.50$ 处的余弦掩码概率；并在 $20{,}000$ token 前向加噪抽样上核验线性（$\tau = 0.40$）与余弦（$\tau = 0.50$）的经验掩码率。

**参考答案**：在线性调度下，$\bar{\alpha}'_\tau = -1$ 且 $1 - \bar{\alpha}_\tau = \tau$，故 $\tau = 0.25$ 处 ELBO 权重为 $1 / 0.25 = 4.0$。切换至余弦调度后，低噪声区掩码演进更平缓：$\tau = 0.25$ 处掩码概率仅 $1 - \cos(\pi/8) = 0.0761$，但分母收缩使权重升至 $7.8969$；$\tau = 0.50$ 处理论掩码概率为 $1 - \sqrt{2}/2 = 0.2929$。

对 $20{,}000$ token 执行独立伯努利吸收加噪，测得线性 $\tau = 0.40$ 经验掩码率为 $0.4037$（理论 $0.4000$），余弦 $\tau = 0.50$ 经验掩码率为 $0.2946$（理论 $0.2929$），均在蒙特卡洛标准误内精确吻合。余弦调度把更多精修预算集中在低掩码高上下文阶段，有利于声学细节收敛。

<a id="e15-09"></a>

#### E15-09：并行迭代解蔽步数曲线与置信度、负熵及随机策略对比

**题目**：在长度 $L = 64$、词表 $V = 12$ 的局部耦合声学 token 序列上（12 组随机种子平均），使用余弦进度表运行并行吸收态离散扩散逆向解蔽。记录置信度策略在步数 $S \in \{1, 2, 4, 8, 16\}$ 下的 token 准确率曲线，并在固定 $S = 8$ 步时横向对比置信度、式 `(15-15)` 负熵与随机解蔽三种策略。

**参考答案**：受相邻帧声学耦合驱动，多步并行细化展现出急剧的准确率跃升：置信度解蔽在 $S = 1$ 步（一次性全预测）仅得 $0.4779$，2 步升至 $0.7240$，4 步即跨过拐点达 $0.9909$，8 步达 $0.9961$，16 步达到精确 $1.0000$。

在同等 8 步算力下，优先锁定高确定性锚点的策略大幅领先盲目随机解蔽：置信度策略准确率 $0.9961$，Omni-Diffusion 负熵策略 $0.8503$，而随机解蔽仅 $0.6901$。并行扩散应在 4–8 步以上配合确定性引导顺序，方可消除单步独立采样造成的拼缝毛刺。

<a id="e15-10"></a>

#### E15-10：Omni-Diffusion 尾段位置惩罚与 LLaDA-TTS 零样本词级编辑

**题目**：完成两项离散扩散控制实验：（1）在 $L = 140$ 序列（线性 10 步负熵解蔽、尾段起始 $i \ge 100$）上，验证式 `(15-17)` 的位置惩罚 $\gamma_p = 0.5$ 对末尾 40 token 平均解蔽步序的影响；（2）在 $L = 100$ 序列上按 LLaDA-TTS 替换协议对词跨度 $[40, 52)$ 加 $C = 5$ 双向过渡裕量执行 8 步局部重绘，统计掩码总 token 数、外部改动数与编辑区准确率。

**参考答案**：未加位置惩罚（$\gamma_p = 0.0$）时，末尾 40 个 token 的平均解蔽步为 $4.725$，与中段同时成型易引发前后语义撕裂；启用 $\gamma_p = 0.5$ 后，末尾段平均解蔽步显著后移至 $7.900$，迫使模型优先锚定前文再平滑收尾。

在 LLaDA-TTS 零样本替换编辑中，跨度 $[40, 52)$ 向左右各扩 5 token 形成 $[35, 57)$ 共 $22$ 个掩码 token；其余 78 个上下文 token 在双向注意力中保持完全冻结（外部改动数精确为 $0$），经 8 步重绘后编辑区还原准确率达 $1.0$（$100\%$）。天然支持双侧上下文冻结重绘是离散扩散相对单向自回归的独到优势。

<a id="e15-11"></a>

#### E15-11：块扩散流式 KV 缓存加速与双极限退化自检

**题目**：在提示长度 $L_p = 32$、生成长度 $L = 128$、帧率 $12.5\,\mathrm{Hz}$ 下，按式 `(15-16)` 对比全序列离散扩散（$S_{\mathrm{full}} = 32$）、块扩散（块长 $B_{\mathrm{blk}} = 16$、每块 $S_{\mathrm{blk}} = 4$ 步）与纯自回归基线的首包音频延迟（TTFA）与注意力计算量削减倍数；再在 $L = 64$ 上验证 $B = 1, S_{\mathrm{blk}} = 1$ 退化至 AR 与 $B = L, L_p = 0$ 退化至全序列扩散的误差。

**参考答案**：全序列扩散无法复用 KV 缓存且须待全句 $128$ token 解蔽完成方能发声，TTFA 高达 $455.68\,\mathrm{ms}$。块扩散对已定稿前缀块严格复用因果 KV 缓存，仅在当前 16 token 活跃块内执行 4 步双向精修，首块完成后立即吐音，将 TTFA 骤压至 $17.23\,\mathrm{ms}$（加速 $26.45\times$，逼近纯自回归的 $4.01\,\mathrm{ms}$），同时把总注意力配对计算量削减 $15.38\times$。

双极限自检给出精确零误差：$B = 1, S_{\mathrm{blk}} = 1$ 时总延迟与纯 AR 偏差精确为 $0.0$；$B = L, L_p = 0$ 时 TTFA 与全序列扩散偏差精确为 $0.0$。块扩散以单一块长超参连续贯通了自回归流式与并行扩散两端。

<a id="e15-12"></a>

#### E15-12：★ VRPO 离散扩散 DPO-ELBO 损失与解析梯度有限差分检验

**题目**：在 $N_{\mathrm{mc}} = 4$ 组蒙特卡洛掩码实现（$\tau \in \{0.2, 0.4, 0.6, 0.8\}$）、序列长 $L = 6$、词表 $V = 5$、偏好温度 $\beta_{\mathrm{DPO}} = 0.15$ 的设置下，依据式 `(15-19)`～`(15-21)` 计算离散扩散 DPO-ELBO 损失值与偏好优势边际 $\hat{\Delta}_{\mathrm{ELBO}}$，并利用步长 $\epsilon = 10^{-6}$ 的中心有限差分逐项核验胜出与落败策略 logits 的解析梯度精度。

**参考答案**：代入四组掩码实现对胜出与落败响应分别估算带权 ELBO 差值，求得偏好优势边际 $\hat{\Delta}_{\mathrm{ELBO}} = -1.105607$，经对数 Sigmoid 映射得精确 DPO-ELBO 损失 $\mathcal{L}_{\mathrm{DPO\text{-}E}} = 0.779502$。

将式 `(15-21)` 推出的解析梯度 $\nabla_{\theta_w}\mathcal{L}$、$\nabla_{\theta_l}\mathcal{L}$ 与中心有限差分在胜出与落败 logits 的 5 组抽检坐标上逐一比对，最大绝对误差仅为 $8.79 \times 10^{-11}$。该检验确认了离散扩散偏好优化反向传播梯度的严格正确性，为后续方差缩减提供无偏梯度基座。

<a id="e15-13"></a>

#### E15-13：★ VRPO 固定预算方差缩减与非线性琴生偏差实证

**题目**：在固定预算 $N_{\mathrm{mc}} = n_\tau \times n_{\mathrm{mask}} = 8$（$L = 16, \beta_{\mathrm{DPO}} = 0.25$、240 次试验）下，按式 `(15-18)` 与 `(15-22)`～`(15-23)` 对比三组方案的偏好边际方差与琴生偏差 $|\mathbb{E}[\hat{\mathcal{L}}] - \mathcal{L}_{\mathrm{exact}}|$：（1）朴素 $1 \times 8$；（2）VRPO 最优 $8 \times 1$；（3）反义配对（$\tau$ 与 $1 + \epsilon_\tau - \tau$ 互补且掩码反向偶合）。

**参考答案**：依据全方差分解式 `(15-22)`，外层时间步方差仅随 $1/n_\tau$ 下降，内层掩码方差则已按 $1/N_{\mathrm{mc}}$ 固定。朴素 $1 \times 8$ 仅采单个 $\tau$，导致边际方差高达 $3.4186$、经凸损失放大产生 $0.02284$ 的琴生正偏；改用 VRPO 最优分配 $8 \times 1$ 后，方差立即骤降至 $0.9498$。

进一步引入反义互补配对后，成对样本呈现显著负相关（$\rho = -0.4769$），把方差再压低至 $0.5753$（相对朴素方案缩减 $5.94\times$），非线性琴生偏差同步降至 $0.00356$（缩减 $6.4\times$）。在同等显存与算力下，最大化独立时间步采样并配合反义配对是稳定离散扩散 RL/DPO 训练的必备手段。

<a id="e15-14"></a>

#### E15-14：★ 连续时间吸收态 ELBO 双 token 精确零间隙与互信息定理

**题目**：在给定强相关 $4 \times 4$ 双 token 联合分布 $p(x_1, x_2)$ 上，计算精确联合熵 $H(X_1, X_2)$ 与互信息 $I(X_1; X_2)$。采用 400 点高斯—勒让德数值求积计算式 `(15-24)`～`(15-25)` 的连续时间吸收态 ELBO：分别检验线性与余弦调度下贝叶斯最优去噪器的 ELBO 间隙，并求忽略 token 耦合的独立分解模型的 ELBO 及其相对联合熵的超额量。

**参考答案**：该强相关双 token 分布的精确联合熵为 $H(X_1, X_2) = 2.044659\,\mathrm{nats}$，两 token 间互信息为 $I(X_1; X_2) = 0.521609\,\mathrm{nats}$。对贝叶斯最优去噪器积分发现，无论线性调度还是余弦调度，连续时间 ELBO 与精确联合负对数似然之间的间隙均达到机器零（线性为精确 $0.0$，余弦为 $8.88 \times 10^{-16}$），印证连续时间吸收态 ELBO 的无松弛紧致性与调度无关性。

反之，当去噪模型错误假设两 token 条件独立时，其 ELBO 升至 $2.566268\,\mathrm{nats}$，超出联合熵的松弛量恰好等于互信息 $0.521609\,\mathrm{nats}$（偏差精确 $0.0$）。这从信息论上证明，离散扩散逼近似然下界的成败完全取决于双向网络捕获跨 token 互信息的能力。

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
