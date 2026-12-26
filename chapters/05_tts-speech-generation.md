# 第 5 章 · 语音合成、零样本克隆、流匹配与对话式发声

🌐 **简体中文** ｜ [English](../chapters_en/05_tts-speech-generation.md)

想象一句普通的文字：“你真厉害”。如果把它交给低沉男声带着冷笑放慢念出，听起来是赤裸裸的讽刺；如果交给清亮女声伴着笑意轻快说完，传递的却是真诚夸赞——文字一字未变，背后的梅尔频谱、基频轮廓、语速与停顿节奏却天差地别。

[第 4 章](04_asr-translation-speaker.md)攻克的是“把连续声波稳定听写为结构化文本”的多对一归约，本章直面完全相反的**一对多逆问题**：如何只凭 `3 秒` 参考音频，把任意文本合成成“听得清、像本人、够自然、起播快、少出错”的连续人声？现代零样本 TTS 绕开传统五段式级联误差（文本规整、音素时长预测、声学频谱生成、声码器与后处理串联，前一段微错后一段连环放大），收敛为两条声学主干——以离散语音 token 逐帧续写的**自回归与混合流式架构（§5.1）**，以及沿直线速度场整句并行雕琢声谱的**非自回归流匹配与掩码生成（§5.2）**；随后在 **§5.3** 架设与第 4 章 `Post-ASR ITN` 严格互逆的前 TTS 文本卫生防线，在 **§5.4** 展开副语言解耦、多人播客与局部编辑，并在 **§5.5** 收束奖励接口、失效边界与零 GPU 练习。

> **前置门槛与阅读指引**：本章承接[第 0 章](00_math-foundations.md)信号与注意力基础、[第 3 章](03_neural-codecs-tokenizers.md)离散编解码，以及[第 4 章 §4.1–§4.2](04_asr-translation-speaker.md#sec-4-1)的 CTC 对齐与 `Post-ASR ITN`。**本章 `§5.2` 是全书最优传输条件流匹配（OT-CFM）、Sway Sampling、Dual-CFG 与流式首包延迟（TTFA）的唯一主讲章节（SSOT）**，无须多流全模态先修即可直读；连续无 Tokenizer 主干（VibeVoice、VoxCPM2）与离散扩散完整理论归口[第 17 章](17_continuous-and-diffusion-audio-lm.md)，音频强化学习策略推导归口[第 13 章 §13.2](13_audio-reinforcement-learning.md#sec-13-2)。完整模型生态表、许可细目与商业价目见课程站 [`ecosystem.html`](../site/ecosystem.html) 与 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)；全部 18 道零 GPU 实验统一通过 `.venv/bin/python scripts/omni_lab.py run E05-01 --trace` 运行（底层冻结包 [`chapter06_experiments.py`](../codes/chapters/ch06/chapter06_experiments.py)，题号 `E05-01..E05-18`，兼容别名 `E06-01..E06-18`），两套统一增益试听音频见 [`MANIFEST.json`](../codes/chapters/ch06/audio/MANIFEST.json)。

### 本章核心符号速查

| 符号 | 含义与直觉 | 常见维度 / 单位 |
|---|---|---|
| $f_r,\; T_p,\; T_y$ | 语音编解码帧率、参考提示帧数与目标合成帧数 | `Hz`、帧、帧 |
| $H_t,\; \tilde{H}_t,\; \mu_t$ | 解码第 $t$ 步的香农熵、归一化熵与注意力文本光标位置 | `nats`、$[0,1]$、token 索引 |
| $N_{\mathrm{chunk}},\; N_{\mathrm{la}},\; \mathrm{TTFA}$ | 流式首块帧数、前瞻帧数与首包音频到达延迟 | 帧、帧、`ms` |
| $\tau,\; \psi_\tau,\; \mathbf{u}_\tau,\; \mathbf{v}_\theta$ | 连续流时间、线性插值状态、条件目标速度与网络预测速度 | $[0,1]$、$\mathbb{R}^{L\times D}$ |
| $\mathbf{m}_{\mathrm{bin}},\; f_{\mathrm{sway}}(u; s)$ | 语音填空二值帧掩码（$0$ 保留提示/$1$ 待生成）与非均匀时间弯曲 | $\{0,1\}^L$、$[0,1]$ |
| $w_{\mathrm{cfg}},\; w_{\mathrm{txt}},\; w_{\mathrm{spk}}$ | 无分类器引导强度（大于 1 时放大条件方向）与文本/音色双路引导权重 | 无量纲标量 |
| $\mathcal{F},\; \mathcal{C}(c_i)$ | 解码期禁用排版 token 集合与汉字 $c_i$ 的合法候选读音集合 | 词表子集、音节子集 |

> **最小操作指标盒（TTS 四组评测速查，完整协议与陷阱见[第 15 章 §15.4](15_evaluation-benchmarks-selection.md#sec-15-4)）**
>
> - **可懂度 `WER` / `CER`（%，$\downarrow$）**：用固定参考 ASR（英 `Whisper-large-v3`、中 `Paraformer-zh`）回译合成语音计算错率，跨系统比较须锁定同一识别器与文本规整脚本。
> - **音色相似度 `SIM-o` vs. `SIM-r`（余弦 $[-1,1]$，$\uparrow$）**：均由同一 `WavLM-large` 提取说话人嵌入；`SIM-o` 对照原始参考音，`SIM-r` 对照编解码重建音。把参考音和合成音都过一遍同一编解码器后，两段声音叠上了相同的压缩失真滤镜，相似度会被人为拉高。
> - **主观代理 `UTMOS` / `TTSDS2`（$\uparrow$）**：`UTMOS` 用于粗筛，`TTSDS2` 以 2-Wasserstein 分布距离（即把两堆声学特征分布搬运重合所需的最小搬运成本）贴近真人听测（`2506.19441`），二者均不可替代同组盲听 MOS 或 CMOS。
> - **起播延迟 `TTFA`（`ms`，$\downarrow$）与稳态实时率 `RTF`（$\downarrow$）**：收到起播文本至吐出首帧可播波形的墙钟耗时；`RTF < 1` 为快于实时，分母只按本块新播出的音频时长归一化，不把重复前瞻帧算进去。

---

<a name="sec-5-1"></a>

## 5.1 自回归语音合成与混合流式架构：从 VALL-E 到 Qwen3-TTS 与 CosyVoice 3

先从工程直觉入手。如果从零搭建一款零样本语音合成系统，把一句 `"今天天气真好"` 变成像真人的音频，必须依次答好四个问题：

- **怎么念准字词、不念乱码？** 大语言模型输出的 `**重点**`、`$1.5k` 与多音字 `"银行行长"` 须先通过前 TTS 文本卫生层与读音消歧（§5.3）。
- **怎么只听 3 秒参考音就“像本人”？** 要么把参考音拼在开头让模型续写，要么提炼成定长全局音色前缀或掩码填空参考（§5.1.3、§5.2.3）。
- **怎么把离散文字变成连续声波？** 工程界演进出两条主线：自回归逐帧续写（天然适合流式与灵动韵律）与非自回归流匹配（沿直线速度场并行雕琢声谱）。
- **怎么防复读卡带或金属爆音？** 自回归靠步级熵监控与重复感知采样防锁死，流匹配靠引导强度上限防共振峰过冲。

<a name="sec-5-1-1"></a>

### 5.1.1 物理与信息论直觉：暴露偏差为何引发“卡带”与“漏字”

把语音合成想成一场即兴朗诵。非自回归模型先画好整句时长轮廓再整体填色，拍子规整但语调容易偏平；自回归语音语言模型像真人边念边听自己上一秒的声音，可以自然安排换气、轻重读和停顿。

这种自由度的代价叫**暴露偏差（Exposure Bias）**。训练时采用**教师强制（Teacher Forcing）**——就像平时做题每写完一步老师都立刻给标准答案，模型每步看到的都是真实历史语音 token；可到了线上推理，没人再给标准答案，它只能顺着自己上一步采样出来的“歪字”往下续写。

在 $75\ \mathrm{Hz}$ 等高帧率编解码器中，相邻帧原本就高度相似。一旦历史里出现微小抖动，误差就会朝两个相反极端分化：若生成出的声学片段碰巧与前文雷同，模型越听越像在复读，信心爆棚导致概率坍塌到单点，陷入**低熵复读循环（卡带）**；反之若歪进训练从未见过的陌生状态，模型对词表里每个词都拿不准，概率被摊平，注意力光标失焦跳过中间实词，造成**高熵漏字**。

<a name="sec-5-1-2"></a>

### 5.1.2 两条自回归工程主线与 2026-12 代表选型

![图107 零样本语音合成三大架构从左到右并排对照：AR 暴露偏差、并行 OT-CFM 直线流与并行 MaskGCT](../figures/fig107_concept_ar_vs_cfm_maskgct.png)

**三问读懂图 107**：① **三条路线输入是否一致？** 顶部横条相同，均由 `3 s` 音色参考与文本生成 `[B, T, d]` 声学表征及波形；② **生成顺序的本质分水岭在哪？** 左栏 AR 逐帧依赖前一步输出（红箭头传递暴露偏差），中栏 OT-CFM 沿直线速度场并行更新全句梅尔帧，右栏 MaskGCT 按余弦掩码率分轮解蔽离散 token；③ **生产验收怎么抓重点？** 交互式 AR 先核首包与长数字串防复读，整句并行模型先核总时长预测偏差。

围绕零样本声音克隆，现代自回归与混合流式 TTS 收敛为两条主干：**纯离散 Codec AR**（由主干 LLM 直接预测离散音频 token 再经因果解码器还原波形，跳过多步流匹配，详见 §5.2，原生契合 LLM 推理引擎）与 **混合流式 AR + 因果流匹配**（主干先生成低帧率语义 token，再由分块流式流匹配结合参考提示补全精细声学纹理）。下表仅保留 5 个代表锚点，完整 30 余款开源/商业模型与四层许可矩阵（含 `L03/L05/L10/L16/L22/L24` 定义）归口 [`ecosystem.html`](../site/ecosystem.html) 与[第 1 章 §1.4.5](01_problem-definition.md#sec-1-4-5)：

| 代表体系（状态与许可） | 路线与语音表示 | 核心工程特性 | 代表延迟 / 精度口径 |
|---|---|---|---|
| **Qwen3-TTS-12Hz**（开源，**Apache-2.0**） | 纯离散双轨 AR，$12.5\ \mathrm{Hz}$（1 语义 + 15 RVQ） | 因果卷积直出波形，免多步 ODE；原生适配 vLLM 流式栈 | 官方单并发首包 `0.6B = 97 ms`（`93 + 4`），`1.7B = 101 ms`（`97 + 4`） |
| **CosyVoice 3**（论文 1.5B 闭源 / 开源 `0.5B-2512` **Apache-2.0**） | 混合流式，$25\ \mathrm{Hz}$ 有限标量量化 FSQ + 分块因果 CFM | 上下文续写 + 可微奖励对齐 DiffRO/RL；严区分闭源 1.5B 与开源 0.5B | CosyVoice 2 实测 `150 ms`（2-token 前瞻）；1.5B RL `ZH 0.71%`、0.5B CV3-Eval `ZH 2.89%` |
| **FireRedTTS-2** / **MOSS-TTS**（开源，**Apache-2.0**） | $12.5\ \mathrm{Hz}$ 因果离散 AR（双 Transformer / MOSS Tokenizer） | 原生长对话上下文、多说话人播客与跨轮音色锚定 | FireRedTTS-2 首包约 `140 ms`；Seed-TTS-Eval `ZH 1.14% / EN 1.95%` |
| **Fish Audio S2-Pro / Drama 3**（`L10` 分化） | 纯 LLM 双层离散 AR + `44.1 kHz` 流式神经声码器 DAC | 强多语克隆与戏剧表现力；商业 API 另为闭源 **S3 Pro**（`$15/1M` 字节） | **许可纠偏**：`S2-Pro` 为 Research License（零免费商用），`Drama 3` 为 FACL（Fish Audio Community License，`<$500k` 营收） |
| **VibeVoice-Realtime-0.5B** / **Kyutai Pocket TTS** | 轻量连续流式 AR（`7.5 Hz` / 连续潜变量自回归 CALM，Pocket 为门控 CC-BY-4.0） | 打破离散量化上限，面向轻量实时流式与纯 CPU 端侧 | Pocket 100M 纯 CPU `6×` 实时、首包约 `200 ms`；完整连续 AR 见第 17 章 |

<details><summary>2026-12 商业云端 TTS 价目与接口退市提醒（快照：2026-12-25）</summary>

- **主力商用接口（截至 `2026-12-25`）**：**Qwen-Audio-3.1-TTS**（AA Voice Arena 盲听榜 #1，约 `1365 Elo` 排位分）、**Mistral Voxtral Mini TTS 3.1**（`2026-12-21` 发布，39 语 / 43 音色 / 约 `90 ms` 首包，统一 `$13/1M` 字符，AA #4）、**Fish Audio S3 Pro**（`2026-12-02` 发布，AA #5）与 **Seed TTS 3.0**。
- **其他在役云端价目**：**MiniMax Speech 2.8 Turbo / HD**（`$60/$100` 每百万字，`<250 ms` 流式）、**Google Gemini 3.8 Flash / Flash-Lite TTS**（2026 年底前 `$9 / $6` 每百万输出音频 token，`2027-01-01` 起翻倍至 `$18 / $12`）与 **ElevenLabs Eleven v4 / v4 Turbo**（`$0.08 / $0.04` 每千字）。
- **停服与退市提醒**：已于 `2026-11-13` 永久停服的 Hume Octave，以及排定于 `2027-01-06` 退市的 OpenAI `tts-1` / `tts-1-hd` / `gpt-4o-mini-tts`（官方迁移目标为 `gpt-realtime-2.1-mini`）不再列入现役主表，历史归档见 [`ecosystem.html`](../site/ecosystem.html)。

</details>

<a name="sec-5-1-3"></a>

### 5.1.3 核心数学推导：零样本续写、步级熵与重复感知采样、流式 TTFA 预算

#### 核心式 1：上下文声学续写条件概率（`E05-03`）

零样本克隆最直接的做法，是把参考文本 $\mathbf{w}_p$ 与目标文本 $\mathbf{w}_y$ 首尾拼接，再把 3～5 秒参考语音的离散码拼在音频前缀，让自回归语言模型顺势当作“同一个人继续往下读”来逐帧续写。之所以必须把**参考文本 $\mathbf{w}_p$** 一并拼进去，是因为模型需要先对照“参考字 ↔ 参考声”摸清这个人的音色、吐字习惯和语速，才能无缝接续后面的目标文本。

先把物理时长换算为离散帧数：

$$
T_p = \mathrm{round}(D_p f_r), \qquad T_y = \mathrm{round}(D_y f_r)
$$

其中 $D_p, D_y$ 分别为参考音频与目标语音的时长（秒），$f_r$ 为编解码器帧率（`Hz`）。整段目标语音的联合条件概率按时间步逐步展开为连乘：

$$
P_{\theta}\!\left(\mathbf{a}_{1:T_y} \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}\right) = \prod_{t=1}^{T_y} P_{\theta}\!\left(a_t \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}, \mathbf{a}_{<t}\right) \tag{5-1}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{w}_p,\; \mathbf{w}_y$ | 输入 | 参考音频的转写文本与待合成的目标文本 | 长度 $L_{\mathrm{txt},p}, L_{\mathrm{txt},y}$ 的离散词序列 |
| $\mathbf{a}_{1:T_p}^{(p)}$ | 输入 | 参考音频经编解码器提取的离散声学前缀 | 长度 $T_p$ 帧的整数 token 序列 |
| $a_t,\; \mathbf{a}_{<t}$ | 目标 / 状态 | 当前第 $t$ 步待预测语音码，以及第 $t$ 步前已生成的历史语音码 | 单帧整数；长度 $t-1$ 的历史序列 |
| $\mathbf{a}_{1:T_y},\; \theta$ | 目标 / 参数 | 完整目标语音 token 序列与自回归模型权重参数 | 长度 $T_y$ 帧；神经网络可学习参数集 |
| $D_p,\; D_y,\; f_r$ | 输入 / 调控 | 参考与目标时长（秒）及决定每秒步数的编解码帧率 | 秒、`Hz`（现代流式多为 `12.5` 或 `25`） |

> **30 秒代入验算**：取 $L_{\mathrm{txt},p} = 15$、$L_{\mathrm{txt},y} = 20$、$D_p = 5.0\ \mathrm{s}$、$D_y = 4.0\ \mathrm{s}$（$12.5\ \mathrm{Hz}$ 下 $5.0\times 12.5 = 62.5$ 按偶舍入取 $T_p = 62$）。由于全序列自注意力计算量与总步数平方 $S^2$ 成正比（详见下方折叠式 5-2、5-3 与 `E05-03`），降帧率与换全局音色前缀可大幅压低开销：

| 方案配置 | 参考声学/前缀步数 | 目标帧数 $T_y$ | 总步数 $S$ | 提示步数占比 | 相对 `12.5 Hz` 拼接的 $S^2$ 节约 |
|---|---:|---:|---:|---:|---:|
| **`75 Hz` 上下文拼接** | $T_p = 375$ | $300$ | **`710`** | `54.93%` | 基准的 `23.33×` 开销（步数长 `4.83×`） |
| **`12.5 Hz` 上下文拼接** | $T_p = 62$ | $50$ | **`147`** | `52.38%` | `0.00%`（低帧率对照基准） |
| **`12.5 Hz` + 全局音色前缀（$K_{\mathrm{spk}}=32$）** | $K_{\mathrm{spk}} = 32$ | $50$ | **`102`** | `31.37%` | **`51.85%`**（省去参考文本与逐帧提示） |

> **失效边界**：上下文续写会把参考音频尾端的咖啡馆底噪、呼吸声以及参考文本里的错字原样延展进目标语音（即**提示泄漏**）；在短回复（$D_y \approx 1\sim 3\ \mathrm{s}$）对话场景下，高帧率拼接会把过半 Prefill 算力浪费在重复编码参考音上，此时宜改用低帧率编解码或全局说话人嵌入。

<details data-pdf-mode="open-compact"><summary>推导证明：提示拼接步数占比与全局说话人前缀二次注意力节约（式 5-2、5-3，E05-03）</summary>

**提示拼接总步数与占比（式 5-2）及全局前缀二次注意力节约（式 5-3，`E05-03`）**：沿用式 (5-1) 中的参考文本长度 $L_{\mathrm{txt},p}$、目标文本长度 $L_{\mathrm{txt},y}$、参考声学帧数 $T_p$ 与目标声学帧数 $T_y$，拼接上下文总步数 $S_{\mathrm{concat}}$（单位：步）与参考提示步数占比 $r_{\mathrm{prompt}} \in [0, 1)$ 为：

$$
S_{\mathrm{concat}} = L_{\mathrm{txt},p} + L_{\mathrm{txt},y} + T_p + T_y, \qquad r_{\mathrm{prompt}} = \frac{L_{\mathrm{txt},p} + T_p}{S_{\mathrm{concat}}} \tag{5-2}
$$

改用固定长度 $K_{\mathrm{spk}}$（正整数步）的全局说话人前缀、省去参考文本与逐帧声学提示时，总步数降为 $S_{\mathrm{global}} = K_{\mathrm{spk}} + L_{\mathrm{txt},y} + T_y$；由于全序列自注意力计算量与步数平方 $\mathcal{O}(S^2)$ 成正比，理论二次计算节约率 $\eta_{\mathrm{quad}} \in [0, 1)$ 为：

$$
\eta_{\mathrm{quad}} = 1 - \left(\frac{S_{\mathrm{global}}}{S_{\mathrm{concat}}}\right)^2 \tag{5-3}
$$

退化极限：当 $T_y \gg T_p$ 时 $r_{\mathrm{prompt}} \to 0$，提示成本被长文摊薄；反之短句对话中 $r_{\mathrm{prompt}}$ 超过 $50\%$。

</details>

#### 核心式 2：自回归步级香农熵与失稳指纹（`E05-01`）

为了在生产线上秒级捕捉“卡带复读”与“失焦漏字”，只需实时监测解码器每一步输出分布 $\mathbf{p}_t$ 的香农熵 $H_t$。理解它的直觉很直接：把 $-\ln p_{t,k}$ 看作选到词 $k$ 时的**“意外度”**——概率越小的词越让人意外，因为 $\ln p < 0$，前面加负号才使意外度为正数；香农熵就是全词表按概率加权的**平均意外度**。当 $V$ 个词完全均分概率 $1/V$ 时，平均意外度达到最大值 $-\sum_{k=1}^V \frac{1}{V}\ln\frac{1}{V} = \ln V$；使用自然对数 $\ln$ 算出的单位叫 `nats`（`1 nat ≈ 1.44 bits`）。

$$
H_t = -\sum_{k=1}^{V} p_{t,k}\ln p_{t,k} \in [0, \ln V], \qquad \tilde{H}_t = \frac{H_t}{\ln V} \in [0, 1] \tag{5-4}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $V$ | 调控 | 当前语音码本的离散词表大小 | 正整数，常见 $1{,}024 \sim 6{,}561$ |
| $p_{t,k}$ | 状态 | 第 $t$ 步模型分配给第 $k$ 号语音 token 的概率 | 标量，$p_{t,k} \in [0,1]$ 且 $\sum_k p_{t,k} = 1$ |
| $H_t$ | 目标 | 第 $t$ 步香农熵（自然对数平均意外度） | 单位 `nats`（`1 nat ≈ 1.44 bits`），$[0, \ln V]$ |
| $\tilde{H}_t$ | 目标 | 除以最大熵 $\ln V$ 得到的相对不确定度 | 无量纲，取值 $[0, 1]$ |

> **30 秒代入验算**：取 `E05-01` 的 $V = 16$ 算例（最大熵 $\ln 16 = \mathbf{2.7726\ \mathrm{nats}}$），每步由单一峰值 $p_{\max}$ 与其余 15 个词平分 $q = (1-p_{\max})/15$ 组成，代入式 (5-4) 化简为 $H = -p_{\max}\ln p_{\max} - (1-p_{\max})\ln q$：

| 解码状态（步号） | 峰值概率 $p_{\max}$ | 其余 15 格单格 $q$ | 香农熵 $H_t$（`nats`） | 归一化熵 $\tilde{H}_t$ | 线上告警判定 |
|---|---:|---:|---:|---:|---|
| **健康朗读（步 0）** | `0.72` | `0.01867` | **`1.3512`** | `48.7%` | 正常走廊内 |
| **失焦摊平（步 4）** | `0.14` | `0.05733` | **`2.7339`** | **`98.6%`** | 触发熵峰漏字告警 |
| **二元复读（步 8）** | `0.96` | `0.00267` | **`0.2763`** | **`10.0%`** | 触发低熵复读告警 |

> **失效边界**：单凭低熵不能直接等价为复读故障——正常语流中的平稳长元音或静音段也会短时出现低熵；线上护栏必须把低熵与滑窗 $n$-gram 复现或光标停滞（见下方折叠式 5-5）联合判定，避免误杀正常拖音。

<details data-pdf-mode="open-compact"><summary>推导证明：交叉注意力文本光标位置、速度与对角聚焦度（式 5-5，E05-02）</summary>

给定行归一化的交叉注意力矩阵 $\mathbf{A} \in \mathbb{R}^{T_y \times L_{\mathrm{txt}}}$，其中 $T_y$ 为目标语音帧数、$L_{\mathrm{txt}}$ 为目标文本 token 数、$A_{t,i} \ge 0$ 为第 $t$ 音频帧（$t \in \{0,\dots,T_y-1\}$）分配给第 $i$ 文本词（0-indexed，$i \in \{0,\dots,L_{\mathrm{txt}}-1\}$）的注意力权重且满足 $\sum_{i=0}^{L_{\mathrm{txt}}-1} A_{t,i} = 1$。第 $t$ 步的文本期望光标位置 $\mu_t$（单位：文本 token 索引）与步间推进速度 $\Delta\mu_t$（单位：token/帧）定义为：

$$
\mu_t = \sum_{i=0}^{L_{\mathrm{txt}}-1} i \cdot A_{t,i}, \qquad \Delta\mu_t = \mu_t - \mu_{t-1} \quad (t \ge 1) \tag{5-5}
$$

理想朗读时，音频播放进度 $\hat{t} = t/(T_y-1) \in [0,1]$ 与文本阅读进度 $\hat{i} = i/(L_{\mathrm{txt}}-1) \in [0,1]$ 沿矩阵对角线同步前进；贴近对角线得满分 1，偏离对角线按高斯钟形曲线扣分（带宽 $\sigma_{\mathrm{diag}} = 0.18$）：

$$
F_{\mathrm{diag}} = \frac{1}{T_y}\sum_{t=0}^{T_y-1}\sum_{i=0}^{L_{\mathrm{txt}}-1} A_{t,i}\exp\!\left(-\frac{(\hat{t}-\hat{i})^2}{2\sigma_{\mathrm{diag}}^2}\right) \in (0, 1]
$$

其中 $F_{\mathrm{diag}}$ 越接近 $1$ 表示声文单调对齐越紧密。在 `E05-02` 中，健康朗读 $F_{\mathrm{diag}} = 0.9026$ 且漏词为空；跳词故障检出未覆盖索引 `[2, 3]` 与步 `[5]` 正向跃迁；结巴故障检出停滞步 `[5, 6, 7, 8]`（$F_{\mathrm{diag}}$ 跌至 `0.7250`）。

</details>

#### 核心式 3：重复感知采样 RAS（`E05-01`）

模型在每一步先输出全词表的未归一化原始打分（logits $z_{t,k}$），再经 Softmax 转为采样概率。一旦解码历史出现局部环路，VALL-E 2 提出的**重复感知采样（Repetition-Aware Sampling, RAS）**分两步在 Softmax 前干预：第一步修改原始打分——若最近连续 $M_{\max}$ 步全吐了同一个词 $k$（即切片 $a_{t-M_{\max}:t-1} = (k,\dots,k)$），直接将其打分打成 $-\infty$，由于 $e^{-\infty}=0$，该词概率彻底归零；其余在滑窗中反复出现但未触及连击上限的词，按出现次数做线性扣分；第二步再将修改后的打分送入温度 Softmax 转为概率：

$$
\begin{aligned}
\text{Step 1 (Adjust logits):}\quad \tilde{z}_{t,k} &= \begin{cases} -\infty, & \text{if } a_{t-M_{\max}:t-1} = (k,\dots,k), \\ z_{t,k} - \lambda_{\mathrm{rep}}\,\mathrm{count}_{\mathcal{W}_t}(k), & \text{otherwise}, \end{cases} \\
\text{Step 2 (Softmax):}\quad \tilde{p}_{t,k} &= \frac{\exp(\tilde{z}_{t,k}/T_{\mathrm{temp}})}{\sum_{j} \exp(\tilde{z}_{t,j}/T_{\mathrm{temp}})}
\end{aligned} \tag{5-6}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $z_{t,k},\; \tilde{z}_{t,k}$ | 输入 / 状态 | Softmax 前的原始打分（logits）与施加惩罚后的打分 | 实数，$\mathbb{R} \cup \{-\infty\}$ |
| $a_{t-M_{\max}:t-1}$ | 状态 | 最近连续 $M_{\max}$ 步生成的历史语音 token 切片 | 长度 $M_{\max}$ 的整数序列 |
| $\mathcal{W}_t,\; \mathrm{count}_{\mathcal{W}_t}(k)$ | 状态 | 最近历史滑窗及其内部 token $k$ 的出现次数 | 非负整数 |
| $\lambda_{\mathrm{rep}},\; M_{\max}$ | 调控 | 频次软惩罚扣分系数与触发硬屏蔽的最大连续重复步数 | $\lambda_{\mathrm{rep}} \ge 0$、正整数 $M_{\max}$ |
| $T_{\mathrm{temp}},\; \tilde{p}_{t,k}$ | 调控 / 目标 | 采样温度（带下标区分时间 $T$）与惩罚后采样概率 | $T_{\mathrm{temp}} > 0$、$\tilde{p}_{t,k} \in [0,1]$ |

> **30 秒代入验算**：沿用 `E05-01` 的 8 词 logits `[1.2, 4.5, 2.8, 0.5, 0.1, -0.4, 2.2, 0.0]`（$T_{\mathrm{temp}} = 1.0$，8 项指数和 $\sum_j e^{z_j} = \mathbf{123.231}$），设最近历史滑窗为 `[3, 1, 1]`（即词 `1` 出现 2 次、词 `3` 出现 1 次），取 $\lambda_{\mathrm{rep}} = 1.5$ 对比原始分布、仅软惩罚（$M_{\max}=3$）与硬屏蔽（$M_{\max}=2$）三档效果：

| 候选词索引 | 原始 logit $z_k$ | 原始概率 $p_k$ | 软惩罚后 logit（$M_{\max}=3$） | 仅软惩罚概率 | 硬屏蔽后概率（$M_{\max}=2$） |
|---:|---:|---:|---:|---:|---:|
| **词 `1`（历史连吐 2 次）** | `4.5` | **`73.05%`** | `4.5 - 3.0 = 1.5` | **`12.31%`** | **`0.00%`**（$\tilde{z}_1=-\infty$） |
| **词 `2`（未出现，次优）** | `2.8` | `13.34%` | `2.8`（不扣分） | **`45.16%`** | **`51.50%`** |
| **词 `6`（未出现，第三）** | `2.2` | `7.32%` | `2.2`（不扣分） | `24.78%` | `28.26%` |
| **词 `3`（历史出现 1 次）** | `0.5` | `1.34%` | `0.5 - 1.5 = -1.0` | `1.01%` | `1.15%` |

可以看到，即使未触发硬屏蔽，软惩罚也把重复词 `1` 从 `73.05%` 压到 `12.31%`，把概率主动让给次优词 `2`；一旦触及 $M_{\max}=2$ 硬上限，词 `1` 直接清零，强迫解码跳出死循环。

> **失效边界**：在 $75\ \mathrm{Hz}$ 等高帧率编解码器上若将 $\lambda_{\mathrm{rep}}$ 设得过高或取 $M_{\max}=1$，原本需连续多帧保持稳态频谱的长元音、歌唱拖音和自然笑声会被强行折断为爆裂杂音。

#### 核心式 4：流式 TTS 首包延迟（TTFA）四段加法预算与稳态实时率（`E05-04`）

与第 4 章 ASR 必须等物理声音流过录音窗口不同，流式 TTS 的**首包音频到达延迟（TTFA）**由四段墙钟耗时严格累加：先等上游文本攒够起播字数，再由自回归主干生成首块音频帧与少量**前瞻帧 $N_{\mathrm{la}}$**（就像真人念字前会瞄一眼后面两三个字以做好协同发音过渡），随后经因果声码器还原波形，最后通过**重叠相加（OLA）**在音频块接缝处做几毫秒交叉淡化，防止波形硬拼接发出“咔哒”爆音。

$$
\mathrm{TTFA} = \underbrace{1000\cdot\frac{N_{\mathrm{txt}}^{\mathrm{wait}}}{R_{\mathrm{txt}}}}_{L_{\mathrm{txt\_wait}}} + \underbrace{(N_{\mathrm{chunk}} + N_{\mathrm{la}})\,t_{\mathrm{LM}}}_{L_{\mathrm{LM\_gen}}} + \underbrace{t_{\mathrm{dec}}}_{L_{\mathrm{dec}}} + \underbrace{t_{\mathrm{ola}}}_{L_{\mathrm{ola}}} \tag{5-7}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $N_{\mathrm{txt}}^{\mathrm{wait}},\; R_{\mathrm{txt}}$ | 输入 | 触发起播前等待的文本 token 数与上游 LLM 吐字速率 | token、`tokens/s`；乘 `1000` 换算为 `ms` |
| $N_{\mathrm{chunk}},\; N_{\mathrm{la}}$ | 调控 | 首包生成的语音帧数与协同发音所需的前瞻偷看帧数 | 帧（正整数、非负整数） |
| $t_{\mathrm{LM}},\; t_{\mathrm{dec}},\; t_{\mathrm{ola}}$ | 状态 | 单帧 LM 生成耗时、因果解码耗时与防爆音交叉淡化缓冲 | 毫秒（`ms`），均 $\ge 0$ |
| $\mathrm{TTFA}$ | 目标 | 从首个字到达至首帧可播波形送出的端到端起播延迟 | 毫秒（`ms`），全项单位统一 `ms`，交互红线 `< 200 ms` |

首包足够快之后，第二包起能否丝滑续播取决于**稳态实时率**。**为什么式 (5-7) 里的 $N_{\mathrm{la}}$、$L_{\mathrm{txt\_wait}}$ 和 $t_{\mathrm{ola}}$ 在稳态公式里全消失了？**这是一条核心流式铁律：进入稳态续播后，上游文本已在后台源源到达（不再死等首字），交叉淡化窗口被流水线掩盖，而且上一块提前偷看过的 $N_{\mathrm{la}}$ 帧可直接滚入下一块复用——每续播一块只需**新生成** $N_{\mathrm{chunk}}$ 帧并解码。只要算出这一块的墙钟时间短于它能播出的音频时长 $N_{\mathrm{chunk}}/f_r$（按单块新增时长归一化，呼应音频评测红线 3），播放队列就永远不会欠载断音：

$$
\mathrm{RTF}_{\mathrm{steady}} = \frac{(N_{\mathrm{chunk}}\,t_{\mathrm{LM}} + t_{\mathrm{dec}})/1000}{N_{\mathrm{chunk}} / f_r} = \frac{f_r\,(t_{\mathrm{LM}} + t_{\mathrm{dec}}/N_{\mathrm{chunk}})}{1000} < 1 \tag{5-8}
$$

> **符号速译**：沿用式 (5-7) 单位——$t_{\mathrm{LM}}, t_{\mathrm{dec}}$ 为毫秒（`ms`），编解码帧率 $f_r$ 为赫兹（`Hz`）；分子显式除以 `1000` 将单块总计算耗时换算为秒，再除以该块新增音频时长 $N_{\mathrm{chunk}}/f_r$（秒），化简后得无量纲稳态实时率；仅当比值严格小于 $1$ 时，播放队列才不会在第二包起持续欠载卡顿。

> **30 秒代入验算与严格口径区隔（教学算术例 vs 官方实测完全解耦）**：先用下表 4 组中性教学方案（对应 `E05-04`）演示式 (5-7) 四段墙钟时间如何严丝合缝相加，再紧接单列真实商业/开源官方实测口径，避免把教学参数与论文实测混为一谈：

| 教学算术方案（`E05-04` 四段加法演示） | 文本等待 $L_{\mathrm{txt\_wait}}$ | 首块 LM 生成 $L_{\mathrm{LM\_gen}}$ | 声学解码 $t_{\mathrm{dec}}$ | 交叉淡化 $t_{\mathrm{ola}}$ | 合计 TTFA（相对基线） |
|---|---:|---:|---:|---:|---:|
| **方案 A（零前瞻极速流式）** | `25.0 ms`（1 词） | `48.0 ms`（1 帧） | `24.0 ms` | `0.0 ms` | **`97.0 ms`**（**快 `10.93×`**） |
| **方案 B（轻量 2 帧流式）** | `50.0 ms`（2 词） | `60.0 ms`（2 帧） | `22.0 ms` | `8.0 ms` | **`140.0 ms`**（快 `7.57×`） |
| **方案 C（含 3 帧前瞻流式）** | `50.0 ms`（2 词） | `60.0 ms`（`5+3` 帧） | `30.0 ms` | `10.0 ms` | **`150.0 ms`**（快 `7.07×`） |
| **离线整句 NAR（全句等待基线）** | `800.0 ms`（24 词） | —（离线并行） | `260.0 ms`（ODE） | `0.0 ms` | **`1,060.0 ms`**（`1.00×` 基线） |

> **官方实测口径对照注（不可与上表教学分项混拆）**：① **`Qwen3-TTS-12Hz`**（`arXiv:2601.15621` 表 2）内部 vLLM V0 单并发实测 `0.6B` 首包 **`97 ms = 93 ms`（LM TTFP）+ `4 ms`（因果解码）**，`1.7B` 为 **`101 ms = 97 + 4 ms`**（零前瞻，每包 4 帧 = `320 ms` 音频；vLLM-Omni H100/H200 优化可达 `64 ms`）；② **`FireRedTTS-2`** 公开流式首包约 **`140 ms`**；③ **`CosyVoice 2`**（`arXiv:2412.10117`）官方实测为 2-token 前瞻约 **`150 ms`**（3-token 前瞻算法下界为 `160 ms`）。上表方案 A/B/C 仅按这三档总时延构造四段加法算术例，并非原论文逐段实测拆解。

> **失效边界**：当模型依赖整句双向注意力（$N_{\mathrm{la}} \to T_y$）时，式 (5-7) 的首包延迟随句长线性膨胀并退化为离线模式；反之若仅靠把首块压成 $N_{\mathrm{chunk}} = 1$ 来刷低首包，但单帧计算耗时超过帧移毫秒数（$t_{\mathrm{LM}} + t_{\mathrm{dec}} > 1000/f_r$），则 $\mathrm{RTF}_{\mathrm{steady}} > 1$，听众会在第一句开口后立刻听到断续卡顿。

![图 5-SVG-1 流式 TTS 首包延迟 TTFA 瀑布拆解](../figures/svg/svg_ch05_ttfa_waterfall.svg)

**三问读懂图 5-SVG-1**：① **图中各类色条分别对应哪几段耗时？** 上栏 `(a)` 与下栏 `(b)` 将式 (5-7) 合并为每行两段计算条——靛紫段表示“文本等待与 LM 首块生成”，琥珀段表示“CFM / 因果声码器解码与 OLA”；随后绿色长条是首包音频播放窗，上方青绿虚框是后台并发续播计算（单块算力耗时短于播放窗即满足 $\mathrm{RTF}_{\mathrm{steady}} < 1$ 平滑续播），下栏底行砖红段标出离线整句等待瓶颈；② **两组流式口径如何对应？** `Qwen3-TTS-12Hz (0.6B)` 官方实测 `97 ms (93 + 4)`，零前瞻直出 4 帧 `320 ms` 首包；`CosyVoice 2` 官方 2-token 前瞻实测总值约 `150 ms`，图中两段 `110 ms + 40 ms`（首包播 `200 ms`）是对齐该总值的教学示意拆解（对应 `E05-04`，非原论文逐段实测），两者前瞻假设与边界不同；③ **离线全句 NAR 为何慢至 `1,060 ms`？** 底行砖红段占去 `800 ms` 死等整句 24 词吐完，叠加 `260 ms` 声学积分，较流式慢 `7.1×–10.9×`。

<a name="sec-5-1-4"></a>

### 5.1.4 配套图示导读与本节失效边界

![图30 AR 语音合成暴露偏差熵坍塌复读陷阱及温度与编解码帧率联合失稳曲线](../figures/fig30_ch06_ar_tts_entropy_loop.png)

**三问读懂图 30**：① **左栏 `(a)` 绿带与红线分叉在哪一步？** 低温/贪婪解码在第 `46` 步跌破 `1.1–2.6 nats` 健康走廊并锁死在 `< 0.25 nats` 复读吸引子，而启用 RAS + Top-$p$ 全程稳居走廊内；② **右栏 `(b)` 为何呈 U 形？** 温度过低诱发复读、过高诱发跳词，中间 `T ∈ [0.65, 0.95]` 是稳定甜点区；③ **三条线的垂直间距说明什么？** 以 $T_{\mathrm{temp}} = 0.8$ 为例，`12.5 Hz` 低帧率多码本的失稳率为 `0.70%`，低于 `25 Hz` 的 `1.26%` 与 `75 Hz` 的 `2.09%`，步数缩短减少了暴露偏差的逐步累积。

> **本节失效边界**：面对重复数字串且用户中途打断的交互场景，仅靠自回归音频缓冲无法精准判断“客户端已播到哪一字”。`AFTER`（`arXiv:2612.21839`）在冻结自回归 TTS 上引入高斯混合隐马尔可夫对齐跟踪与词边界校准，但在回滚对话状态时仍须以[第 10 章 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2)的客户端实际已播时钟为准。

---

<a name="sec-5-2"></a>

## 5.2 非自回归流匹配与掩码生成 TTS：OT-CFM、Sway Sampling 与 Dual-CFG（SSOT）

如果说自回归合成是“边说边听”，整句非自回归（NAR）合成则是“先定篇幅、再把随机白雾沿平滑路径整体雕成清晰声谱”。需要明确一点：固定输出总长度只约束了总帧数，并不自动杜绝局部音节重复或漏读；同时像 `LongCat-AudioDiT2-AR-2.5B` 这类块自回归变体在块内用流匹配并行渲染、块间仍依赖前文，能否流式取决于下一块所需的前瞻输入。

<a name="sec-5-2-1"></a>

### 5.2.1 物理与信息论直觉：直线流场、DiT 与“前密后疏”时间网格

> **零基础 30 秒懂流匹配（Flow Matching）**：先抛开所有术语，只需记住四个生活画面——① **状态点 $\mathbf{x}_\tau$**：把整张梅尔声谱想象成画布上的一枚棋子，$\tau=0$ 时棋子落在随机白噪声起点，$\tau=1$ 时走到清晰语音终点；② **速度场 $\mathbf{v}_\theta$**：画布上处处插着风向标，神经网络每次只回答一件事“棋子此刻应该朝哪边推、推多快”；③ **为什么 OT-CFM 比传统扩散快**：传统扩散（VP-SDE）走的路线弯弯曲曲，小步跟进才不冲出跑道，而**最优传输条件流匹配（OT-CFM，Lipman et al., `arXiv:2210.02747`）**直接把已知噪声与目标声谱连成笔直匀速直线；④ **条件直线 vs 边缘弯道**：训练时知道终点，能直接教网络走直线；但推理时终点未知，同一地点可能被通往不同音素或音色的多条直线同时穿过，模型学到的只能是“所有路过直线的平均方向”——因此在多路交汇的早期（$\tau \approx 0$ 十字路口）平均路径仍会拐弯，等过了路口选定分支（$\tau \to 1$）才重新拉直。

这正是 **Sway Sampling** 将有限步数向早期加密的物理根源。

> **前置微引桥（大白话看懂 DiT、AdaLN-Zero 与 MaskGCT）**：本节主干广泛使用两种网络形态。**扩散 Transformer（DiT）**把整张带噪梅尔声谱按时间切成帧块排成一队，用双向 Transformer 同时盯住前文和后文来并行预测每帧该往哪边推（替代只看局部感受野的卷积 U-Net）；至于如何把“现在走到几分之几时刻 $\tau$”和“谁在说什么”告诉每一层，它用的是**自适应层归一化（AdaLN-Zero）**——在每层归一化后用条件向量动态算出缩放倍数和偏置，并给每条残差支路装一扇初始闭合为 `0` 的开关门，让深层网络起步时像透明玻璃一样稳定，再慢慢学会出力（结构详推见[第 8 章 §8.1](08_music-sfx-av-generation.md#sec-8-1)）。**并行掩码生成（MaskGCT）**则由双向 Transformer 在 $R$ 轮内按余弦比例逐步解蔽最高置信度的离散语音 token（连续时间吸收态离散扩散理论归口[第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)）。

![图92 最优传输条件流匹配（OT-CFM）直线路径与弯曲扩散路径对比及 CFG 引导几何](../figures/fig92_concept_otcfm_vs_diffusion.png)

**三问读懂图 92**：① **左栏传统扩散为何需要几十步？** 高曲率弯道上大步 Euler 切线步进会严重偏离流形；② **中栏 OT-CFM 省步的本质是什么？** 条件路径 $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau\mathbf{x}_1$ 速度恒定，大幅拉直了传输几何；③ **右栏 CFG 的箭头指向哪里？** 从无条件速度 $\mathbf{v}_u$ 出发，沿条件增量 $\mathbf{v}_c - \mathbf{v}_u$ 外推放大特征区分度。

<a name="sec-5-2-2"></a>

### 5.2.2 2026-12 非自回归与端侧轻量代表锚点

2023～2026 年非自回归与端侧 TTS 沿着“拉直流轨迹压缩步数”“摆脱显式音素对齐”与“低至 11.5 MB 体积的端侧轻量化部署”三条路线演进。下表精选 5 个标志性支柱（早期铺路模型 StyleTTS 2 / Voicebox / E2-TTS / SoundStorm / Supertonic / NeuTTS 等完整谱系与四层许可见 [`ecosystem.html`](../site/ecosystem.html)）：

| 代表模型（发布与许可） | 范式与核心机制 | 步数 / 速度与规模 | 关键实测锚点与合规提醒 |
|---|---|---|---|
| **LongCat-AudioDiT2**（`2026-12`，**MIT**） | NAR 3.5B / 块 AR 2.5B DiT + **NFT + DMDR 2 步蒸馏** | **2 步**达 **`33.6× RTFx`** | Seed-TTS-Eval `ZH CER 1.08%`、`ZH SIM-o 0.822`、`EN WER 1.31%`、`ZH-Hard 5.01%` |
| **F5-TTS**（`2410.06885`，`L05` NC 权重） / **Matcha-TTS**（MIT） | ConvNeXt V2 + DiT + **Sway Sampling** / MAS + 1D U-Net | F5 默认 32 NFE；ZipVoice-Distill 4 NFE 提速 `23.7×` | F5-TTS `EN 1.83% / ZH 1.56%`，注意其权重继承 Emilia CC-BY-NC-4.0 |
| **Chatterbox-Flash**（`2605.30748`，MIT 谱系） / **MaskGCT** | 先验校准块扩散 / 两阶段余弦掩码生成 | Chatterbox-Flash **8 步**流式块扩散 | EN WER `1.96%`（流式 `1.73%`，UTMOS `4.09`）；免显式音素对齐 |
| **Gradium Phonon**（`2026-12-15`） | 超轻量端侧合成（`4.5M / 6.8M / 13M` + `2.7M` 编解码） | 总下载体积低至 **`11.5 MB`**，15 语 | 专为浏览器、穿戴设备与 MCU 极低存储预算打造 |
| **KittenTTS 2**（`L22`） / **Kokoro-82M**（**Apache-2.0**） | `1.6-bit` 三值 1.7B（16 语 115 音色） / 82M 无扩散前馈 | 纯 CPU 远快于实时，免多步 ODE 积分 | **许可提醒**：`KittenTTS 2` 权重受 Stellon Labs Community License（`<$1M` 营收）约束，商用零风险基线选 `Kokoro-82M` |

<a name="sec-5-2-3"></a>

### 5.2.3 零跳步数学推导：OT-CFM、ODE 求解器、Sway Sampling 与 Dual-CFG

本章严守全书符号 `N2` 与 `N5`：连续流时间记为 $\tau \in [0, 1]$，无分类器引导强度记为 $w_{\mathrm{cfg}}$（$w_{\mathrm{cfg}}=0$ 纯无条件，$w_{\mathrm{cfg}}=1$ 标准条件，$w_{\mathrm{cfg}}>1$ 外推锐化）。先看 **图 147** 建立“掩码条件 → Sway 网格 → CFG 引导”的三步协作全景：

![图147 现代流匹配 TTS 推理三步曲：掩码上下文条件、Sway 非均匀采样与 CFG 速度矢量引导](../figures/fig147_concept_masked_otcfm_sway_cfg.png)

**三问读懂图 147**：① **左栏 ① 如何零微调保住音色？** 左侧参考梅尔谱标为 $m=0$ 原样送入上下文，训练损失只在右侧 $m=1$ 目标噪声区回传梯度；② **中栏 ② 底部时间刻度有何变化？** `Sway (s=-1)` 把超过一半的采样节点压进早期 $\tau < 0.30$ 区间，优先稳住多峰分叉骨架；③ **右栏 ③ 的红虚箭为何冲出安全区？** 当 $w_{\mathrm{cfg}}$ 远大于 $3$ 时，沿 $\mathbf{v}_c - \mathbf{v}_u$ 的线性外推把共振峰推入右上粉红过冲失真区。

#### 核心式 5：OT-CFM 直线条件路径与常目标速度场（`E05-05`）

给定标准高斯噪声起点 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与目标声学帧矩阵 $\mathbf{x}_1 \in \mathbb{R}^{L \times D}$，我们在 $\tau=1$ 终点保留一丁点残余噪声下界 $\sigma_{\min} = 10^{-4}$：如果不留这层极微噪声，终点会塌缩成零宽度的无限尖峰，数学上容易出现除零奇点；留一个肉耳听不出的极微“毛球”，就能保证整条路径处处方差为正、光滑可导。

先把时刻 $\tau$ 的插值位置按 $\tau$ 合并同类项，就能看清为什么速度是与时间无关的常数斜率：

$$
\psi_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \bigl(1 - (1 - \sigma_{\min})\tau\bigr)\mathbf{x}_0 + \tau \mathbf{x}_1 = \mathbf{x}_0 + \tau\bigl[\mathbf{x}_1 - (1 - \sigma_{\min})\mathbf{x}_0\bigr]
$$

这里记号 $\psi_\tau(\mathbf{x}_0 \mid \mathbf{x}_1)$ 仅表示“在已知目标声谱 $\mathbf{x}_1$ 时，起点 $\mathbf{x}_0$ 沿直线走到时刻 $\tau$ 的位置”（并非条件概率）。对 $\tau$ 求一次导数，括号里的常数斜率正是全程不变的目标推力速度：

$$
\begin{aligned}
\text{Position:}\quad \psi_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) &= \bigl(1 - (1 - \sigma_{\min})\tau\bigr)\mathbf{x}_0 + \tau \mathbf{x}_1, \\
\text{Velocity:}\quad \mathbf{u}_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) &= \frac{\mathrm{d}\psi_\tau}{\mathrm{d}\tau} = \mathbf{x}_1 - (1 - \sigma_{\min})\mathbf{x}_0
\end{aligned} \tag{5-9}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tau$ | 输入 | 连续流匹配时间（$0$ 为纯噪声，$1$ 为清晰目标声谱） | 标量，$\tau \in [0, 1]$ |
| $\mathbf{x}_0,\; \mathbf{x}_1$ | 输入 / 目标 | 初始高斯噪声矩阵与目标梅尔谱/潜变量矩阵 | $\mathbb{R}^{L \times D}$（$L$ 帧，$D$ 维） |
| $\sigma_{\min}$ | 调控 | 终点极微残余噪声标准差，保证终点成“小毛球”而光滑可导 | 正实数，常用 $10^{-4}$ |
| $\psi_\tau,\; \mathbf{u}_\tau$ | 状态 / 目标 | 时刻 $\tau$ 的带噪插值位置与全程恒定的目标推力速度 | $\mathbb{R}^{L \times D}$ |

> **30 秒代入验算**：取 `E05-05` 第 2 帧 $\mathbf{x}_0 = [0.2, -0.6]^\top$、$\mathbf{x}_1 = [1.4, 0.8]^\top$、$\sigma_{\min} = 10^{-4}$、$\tau = 0.5$。系数 $1 - 0.9999\times 0.5 = 0.50005$，得中点插值 $\psi_{0.5} = 0.50005[0.2,-0.6]^\top + 0.5[1.4,0.8]^\top = \mathbf{[0.80001,\, 0.09997]^\top}$；恒定目标速度 $\mathbf{u} = [1.4, 0.8]^\top - 0.9999[0.2, -0.6]^\top = \mathbf{[1.20002,\, 1.39994]^\top}$。

> **失效边界**：条件路径虽然笔直，但推理时目标 $\mathbf{x}_1$ 未知；当单条路径被海量不同音素与说话人的条件直线共同覆盖时，回归出的边缘速度场仍具明显曲率，不能单靠单步 Euler 完成高保真合成。

#### 核心式 6：掩码 OT-CFM 语音填空训练目标与“十字路口拉锯”（`E05-05`、`E05-06`）

零样本克隆训练时引入二值帧掩码 $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^L$：$m_\ell = 0$ 表示保留原样的参考音色半边，$m_\ell = 1$ 表示盖住待生成的目标半边。我们把网络调用和损失计算拆成两步看——先喂入四项原料让速度网络预测整句速度：

$$
\hat{\mathbf{v}}_\theta = \mathbf{v}_\theta\!\Bigl(\underbrace{\psi_\tau}_{\text{noisy canvas}},\; \underbrace{\tau}_{\text{flow time}},\; \underbrace{\mathbf{c}}_{\text{text condition}},\; \underbrace{(1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1}_{\text{unmasked prompt half}}\Bigr)
$$

其中 $\hat{\mathbf{v}}_\theta \in \mathbb{R}^{L\times D}$ 为网络对全部 $L$ 帧的速度预测。接着用掩码把参考半边清零，只把待生成半边所有格子的误差平方加总（即 Frobenius 范数平方 $\Vert\cdot\Vert_F^2$），再除以待生成格子总数 $\|\mathbf{m}_{\mathrm{bin}}\|_1 D$ 算出平均均方误差（MSE）：

$$
\mathcal{L}_{\mathrm{OT\text{-}CFM}}(\theta) = \mathbb{E}_{\tau \sim \mathcal{U}[0,1],\, \mathbf{x}_0,\, (\mathbf{x}_1, \mathbf{c})}\!\left[\frac{1}{\|\mathbf{m}_{\mathrm{bin}}\|_1 D} \Bigl\| \mathbf{m}_{\mathrm{bin}} \odot \Bigl(\mathbf{v}_\theta\bigl(\psi_\tau, \tau, \mathbf{c}, (1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1\bigr) - \mathbf{u}_\tau\Bigr) \Bigr\|_F^2 \right] \tag{5-10}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{m}_{\mathrm{bin}}$ | 调控 | 帧级二值掩码（$0$ 保留已知参考提示，$1$ 参与损失回归） | $\{0, 1\}^L$，待生成帧数 $\Vert \mathbf{m}_{\mathrm{bin}}\Vert _1 = \sum_\ell m_\ell \ge 1$ |
| $\odot,\; \Vert \cdot\Vert _F^2$ | 算子 | 逐元素相乘与矩阵所有元素误差平方总和（Frobenius 范数平方） | $\mathbf{m}_{\mathrm{bin}}$ 广播至 $L \times D$；$\Vert \mathbf{A}\Vert _F^2 = \sum_{\ell,d} A_{\ell,d}^2$ |
| $\Vert \mathbf{m}_{\mathrm{bin}}\Vert _1 D$ | 调控 | 待生成区域的标量格子总数，作分母即求平均 MSE | 正整数标量 |
| $\mathbf{c},\; \mathcal{U}[0,1]$ | 输入 | 文本字符/音素或语义 token 条件；流时间均匀采样分布 | 文本/语义特征张量；$\tau \in [0, 1]$ |
| $\mathbf{v}_\theta(\cdot),\; \mathcal{L}_{\mathrm{OT\text{-}CFM}}$ | 目标 | 神经网络预测的瞬时速度场与掩码均方误差损失 | $\mathbb{R}^{L \times D}$；非负标量 |

> **30 秒代入验算**：承接 `E05-05`（$L=4, D=2$，$\mathbf{m}_{\mathrm{bin}} = [0, 0, 1, 1]$，待生成格子总数 $\|\mathbf{m}_{\mathrm{bin}}\|_1 D = 4$）。四帧逐项拆开如下：

| 帧索引 $\ell$ | 掩码 $m_\ell$ | 预测速度 $\mathbf{v}_\theta$ | 精确目标速度 $\mathbf{u}_\tau$ | 计入损失的平方误差 |
|---:|:---:|---|---|---:|
| 帧 0（参考） | `0` | 任意值（改为 `-100.0` 亦被屏蔽） | 不参与回归 | **`0.000000`** |
| 帧 1（参考） | `0` | 任意值（改为 `-100.0` 亦被屏蔽） | 不参与回归 | **`0.000000`** |
| 帧 2（生成） | `1` | `[1.0, 1.2]` | `[1.20002, 1.39994]` | `0.079984` |
| 帧 3（生成） | `1` | `[-0.6, 0.8]` | `[-0.50003, 0.70004]` | `0.019986` |

四元误差平方总和为 `0.099970`，除以格子数 `4` 得掩码损失 **`0.024993`**；将前两提示帧强改至 `-100.0`，损失变化精确为 **`0.0`**，活跃元 `(2, 0)` 解析梯度 `-0.10001` 与有限差分误差仅 $3.24 \times 10^{-12}$。

**为什么拿一条条直线训练，模型学出来的却是正确的平均弯道？** 这一步是流匹配最精巧的数学性质（Lipman 定理 2），用**“猜身高平均数”**就能一眼看穿：假如全班同学排在同一个路口，每个人报的身高各不相同，你想猜一个固定数字让所有人的“误差平方和（MSE）”最小，微积分保证最优答案正好是全班身高的**平均值**；而且你根本不用先算出平均身高再教机器，只要每次随机抽一个同学的真实身高算 MSE，梯度更新的数学期望就与直接拿平均身高训练**完全一致**。同理，经过同一时空点 $(\mathbf{x}, \tau)$ 的多条直线速度各异，直接拿每条单样本直线做 MSE，网络收敛到的正是所有路过直线的条件平均速度场！

**正文手算：1D 十字路口拉锯为何“前弯后直”（`E05-06`）**。设一维空间有两个对称目标峰 $\mu_1 = -2$ 与 $\mu_2 = +2$（各占 50% 概率，$\sigma_1 = \sigma_{\min} = 0$，于是时刻 $\tau$ 的条件标准差 $s_\tau = 1 - \tau$）。先用两行代数算出“单条直线经过点 $(\tau, x)$ 时的必经速度”：

$$
x = (1 - \tau)x_0 + \tau\mu_m \;\Longrightarrow\; x_0 = \frac{x - \tau\mu_m}{1 - \tau}, \qquad
u = \mu_m - x_0 = \mu_m - \frac{x - \tau\mu_m}{1 - \tau} = \frac{\mu_m - x}{1 - \tau}
$$

式中分子 $\mu_m - x$ 是**“离终点还剩的距离”**，分母 $1 - \tau$ 是**“离终点还剩的时间”**，所以匀速直线速度 $u$ 恰好就是**“剩下的距离除以剩下的时间”**。现在观察粒子在起点与半程两处的“拔河”：

- **半程后验权重里的指数 `4` 从哪来？** 在 $(\tau=0.5, x=0.5)$ 处，两峰中点分别在 $\tau\mu_1 = -1$ 与 $\tau\mu_2 = +1$，方差 $s_{0.5}^2 = 0.25$；右峰与左峰的高斯指数差为 $-\frac{(0.5 - 1)^2}{2\times 0.25} - \left(-\frac{(0.5 - (-1))^2}{2\times 0.25}\right) = (-0.5) - (-4.5) = \mathbf{+4}$，因此右峰后验权重骤增至 $\frac{e^4}{1 + e^4} \approx \mathbf{0.9820}$（左峰仅余 `0.0180`），加权平均速度为 $0.0180\times(-5.00) + 0.9820\times(+3.00) = -0.090 + 2.946 = \mathbf{+2.856}$（未舍入精算 **`+2.8561`**）：

| 观测时空点 $(\tau, x)$ | 左峰 $\mu_1=-2$ 权重 / 速度 | 右峰 $\mu_2=+2$ 权重 / 速度 | 净平均速度 $v_\tau(x)$ | 几何直觉 |
|---|---|---|---|---|
| **起点 $(\tau=0,\; x=0.2)$** | `0.5000` / `-2.20` | `0.5000` / `+1.80` | **`-0.2000`** | 刚进十字路口，左右两股拉力几乎抵消 |
| **半程 $(\tau=0.5,\; x=0.5)$** | `0.0180` / `-5.00` | `0.9820` / `+3.00` | **`+2.8561`** | 一旦偏向右侧，右峰接管，速度骤拐奔向 $+2$ |

明明每条训练样本都是笔直的，平均后却在 $\tau \in [0, 0.5]$ 出现急转弯，过了半程才重新拉直——这正是下文 Sway Sampling 必须把步数压在早期的根本原因。

> **失效边界**：若掩码比例长期偏小，模型会过度依赖右侧已知上下文而退化为局部修补器，无法独立完成长句续写。对齐引导体系（如 Matcha-TTS）另用单调对齐搜索（MAS）与前缀和差分取整把总时长误差锁在半帧内。

<details data-pdf-mode="open-compact"><summary>推导证明：多峰 GMM 闭式边缘弯曲速度场完整推导（式 5-11，E05-06）</summary>

设多峰高斯混合目标分布 $p_1(\mathbf{x}_1) = \sum_{m=1}^{M} \pi_m \mathcal{N}(\boldsymbol{\mu}_m, \sigma_1^2 \mathbf{I})$，其中 $M$ 为高斯混合分量总数（例如 `E05-06` 中 $M = 4$ 个二维元音共振峰簇），$\pi_m \ge 0$ 为第 $m$ 分量的混合先验权重且满足 $\sum_{m=1}^{M} \pi_m = 1$，$\boldsymbol{\mu}_m \in \mathbb{R}^D$ 为均值中心，$\sigma_1 > 0$ 为共享各向同性标准差，$\mathbf{I} \in \mathbb{R}^{D\times D}$ 为单位阵。

在 OT 线性插值 $\mathbf{X}_\tau = a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1$（记 $a_\tau = 1 - (1-\sigma_{\min})\tau$）下，给定分量 $m$ 有 $\mathbf{X}_\tau \mid m \sim \mathcal{N}(\tau\boldsymbol{\mu}_m,\, s_\tau^2\mathbf{I})$，方差 $s_\tau^2 = a_\tau^2 + \tau^2\sigma_1^2$。

由条件独立性 $\mathrm{Cov}(\mathbf{X}_0, \mathbf{X}_1 \mid m) = \mathbf{0}$，条件速度 $\mathbf{U} = \mathbf{X}_1 - (1-\sigma_{\min})\mathbf{X}_0$ 与 $\mathbf{X}_\tau$ 的协方差为 $[\tau\sigma_1^2 - (1-\sigma_{\min})a_\tau]\mathbf{I}$。

由于 $\mathbb{E}[\mathbf{U}\mid m] = \boldsymbol{\mu}_m$，将其代入二元联合高斯条件期望公式 $\mathbb{E}[\mathbf{U}\mid \mathbf{X}_\tau=\mathbf{x}, m] = \mathbb{E}[\mathbf{U}\mid m] + \frac{\mathrm{Cov}(\mathbf{U},\mathbf{X}_\tau\mid m)}{\mathrm{Var}(\mathbf{X}_\tau\mid m)}(\mathbf{x}-\tau\boldsymbol{\mu}_m)$，再按贝叶斯后验 $p(m\mid \mathbf{x}, \tau)$ 加权，就得到精确闭式边缘速度场 $\mathbf{v}_\tau(\mathbf{x})$：

$$
\begin{aligned}
p(m \mid \mathbf{x}, \tau) &= \frac{\pi_m \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_m\|_2^2 / (2 s_\tau^2)\right)}{\sum_{j=1}^{M} \pi_j \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_j\|_2^2 / (2 s_\tau^2)\right)}, \\
\mathbf{v}_\tau(\mathbf{x}) &= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\,\mathbb{E}\!\left[\mathbf{X}_1 - (1-\sigma_{\min})\mathbf{X}_0 \;\middle|\; \mathbf{X}_\tau = \mathbf{x},\, m\right] \\
&= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\left[\boldsymbol{\mu}_m + \frac{\tau \sigma_1^2 - (1-\sigma_{\min}) a_\tau}{s_\tau^2}(\mathbf{x} - \tau \boldsymbol{\mu}_m)\right]
\end{aligned} \tag{5-11}
$$

将 $\sigma_1 = \sigma_{\min} = 0$ 代入式 (5-11) 即可写出正文中一维双峰十字路口拉锯算式 $\frac{\mu_m - x}{1-\tau}$。

</details>

#### 核心式 7：一阶 Euler 与二阶显式中点法（RK2）ODE 积分器（`E05-06`）

推理阶段所谓“解常微分方程（ODE）”，就是站在随机白噪声起点 $\mathbf{x}_0$，看着脚下每一点的速度风向标 $\tilde{\mathbf{v}}_\theta$，沿着离散时间网格 $0 = \tau_0 < \tau_1 < \dots < \tau_N = 1$（步长 $\Delta\tau_k = \tau_{k+1} - \tau_k$）一步步走到 $\tau=1$ 的清晰声谱。画声谱过弯时，**一阶 Euler** 像蒙头按入弯前的车头方向猛踩一脚油门，弯道一急就冲出外侧；**二阶中点法（RK2）**则遵守“画声谱拐弯先探半步”的物理直觉——先轻踩半步探到弯道中点，看清中点风向再回起点按中点斜率跨整步，左右偏误相互抵消，精度高出一个量级。

$$
\begin{aligned}
\mathrm{Euler:}\quad & \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
\mathrm{Midpoint:}\quad & \mathbf{x}_{k+1/2} = \mathbf{x}_k + \frac{\Delta\tau_k}{2}\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
& \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta\!\left(\mathbf{x}_{k+1/2},\, \tau_k + \frac{\Delta\tau_k}{2}\right)
\end{aligned} \tag{5-12}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tau_k,\; \Delta\tau_k$ | 调控 | 第 $k$ 个网格时间点与当前步长 $\tau_{k+1} - \tau_k$ | $[0, 1]$，$\sum_{k=0}^{N-1} \Delta\tau_k = 1$ |
| $\mathbf{x}_k,\; \mathbf{x}_{k+1/2}$ | 状态 | 第 $k$ 步声学状态与中点试探状态 | $\mathbb{R}^{L \times D}$ |
| $\tilde{\mathbf{v}}_\theta(\cdot)$ | 状态 | 送入积分器的瞬时速度场评估（下文叠加 CFG 引导） | $\mathbb{R}^{L \times D}$ |
| $N,\; \mathrm{NFE}$ | 调控 | 离散积分步数与神经网络总前向评估次数 | 单前向时 Euler $\mathrm{NFE}=N$、中点法 $\mathrm{NFE}=2N$（叠加下节双前向 CFG 后翻倍） |

> **30 秒代入验算**：先用弯曲标量方程 $\dot{x} = x,\ x(0)=1$（真解 $x(1) = e \approx 2.7183$）做 1 步手算，再对照 `E05-06` 四元音 2D 弯曲流场在等算力 `NFE = 32`（含双前向 CFG）下的实测收敛阶：

| 求解器 | 1D 方程 1 步手算（真解 `2.718`） | 1D 绝对误差 | 2D 流场等 `NFE=32` 步数 $N$ | 2D 终点 RMSE（实证阶） |
|---|---|---:|---:|---|
| **一阶 Euler** | $1 + 1\times 1 = \mathbf{2.000}$ | `0.718` | $N = 16$ | `0.070153`（阶 `0.971`） |
| **二阶中点法（RK2）** | 探半步 $x_{0.5}=1.5 \to 1 + 1\times 1.5 = \mathbf{2.500}$ | **`0.218`**（降逾 `3×`） | $N = 8$ | **`0.005540`**（阶 `1.965`，**领先 `12.66×`**） |

> **MeanFlow 微引桥与失效边界**：当总算力预算被压至极低步数（1～2 NFE）时，中点法每步双倍评估反而吃掉一半步数。普通 OT-CFM 让网络预测某瞬间的**瞬时速度**（就像只看瞬时车速表，过弯仍须小步走）；**MeanFlow** 则把网络目标直接改为预测从时刻 $r$ 到 $t$ 整段路程的**区间平均速度**，让模型学会一步跨过弯道，从而将采样压缩至 1～2 NFE（完整推导与 1-NFE 蒸馏见[第 14 章](14_streaming-serving-edge.md)，代表工程另含 `LongCat-AudioDiT2` 的 2 步蒸馏）。若要支持 CosyVoice 2/3 式流式合成，则须在训练期随机混合分块因果注意力掩码，推理时仅对新增窗 $(N_{\mathrm{chunk}} + N_{\mathrm{la}})$ 做局部 ODE 积分。

#### 核心式 8：F5-TTS Sway Sampling 非均匀时间弯曲函数（`E05-07`）

既然十字路口急转弯集中在早期 $\tau \approx 0$，能否零成本改造推理时间网格、把步数往前密布？下面用三步人话把 F5-TTS（`arXiv:2410.06885`）的弯曲函数从零造出来：

1. **在均匀网格上叠一道扰动**：把原均匀节点 $u \in [0, 1]$ 改成 $u + s \cdot h(u)$，由旋钮 $s$ 控制弯曲方向与幅度；
2. **造一座“两端钉死为零”的拱桥 $h(u)$**：为了保住起点 $f(0)=0$ 和终点 $f(1)=1$ 不跑偏，扰动函数两端必须归零。四分之一余弦弧 $\cos(\frac{\pi}{2}u)$ 起点是 1、终点是 0，而斜直线 $1 - u$ 起点也是 1、终点也是 0——两者相减 $h(u) = \cos(\frac{\pi}{2}u) - (1 - u) = \cos(\frac{\pi}{2}u) - 1 + u$，就成了最简单的一座光滑拱桥（两端为 0，中间向上鼓起）；
3. **取负值 $s < 0$ 把拱桥往下压**：把正拱桥乘以负数往下压，起点斜率变缓、网格节点自动向 $\tau \approx 0$ 早期聚拢！

$$
f_{\mathrm{sway}}(u; s) = u + s\left(\cos\!\left(\frac{\pi}{2} u\right) - 1 + u\right), \qquad u \in [0, 1] \tag{5-13}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $u$ | 输入 | 原始均匀网格参数（如 $k / N$） | 标量，$u \in [0, 1]$ |
| $s$ | 调控 | 时间网格弯曲系数（负值下压拱桥加密早期，正值加密末期） | 合法单调域 $s \in [-1,\, 2/(\pi-2)] \approx [-1, 1.7519]$ |
| $f_{\mathrm{sway}}(u; s)$ | 目标 | 映射后的非均匀流时间节点 $\tau_k$ | 严格保端点：$f(0)=0,\ f(1)=1$ |

> **30 秒代入验算**：取论文默认 $s = -1.0$，式 (5-13) 中的 $u$ 相互抵消，化简为 $f_{\mathrm{sway}}(u; -1) = 1 - \cos(\frac{\pi}{2}u)$。将 $N = 8$ 的全部 9 个节点展开对照，一眼看清前 4 个内部节点全部被压进早期 `[0, 0.30)` 分叉窗（占比从 `2/7 = 28.57%` 翻倍至 **`4/7 = 57.14%`**），在 `E05-07` 宽分离四元音流场上零额外 NFE 削减 **`7.04%`** 误差（`0.36503 → 0.33934`）：

| 步号 $k$ | 均匀网格 $u_k = k/8$ | Sway 节点 $\tau_k = 1-\cos(\frac{\pi}{2}u_k)$ | 较均匀网格变化与区间归属 |
|---:|---:|---:|---|
| $k=0$ | `0.000` | `0.00000` | 起点钉死 |
| $k=1$ | `0.125` | **`0.01921`** | 首步骤缩 `6.5×`，落入早期 `[0, 0.30)` |
| $k=2$ | `0.250` | **`0.07612`** | 落入早期 `[0, 0.30)` |
| $k=3$ | `0.375` | **`0.16853`** | 落入早期 `[0, 0.30)` |
| $k=4$ | `0.500` | **`0.29289`** | 第 4 内部节点仍卡进早期 `[0, 0.30)` |
| $k=5$ | `0.625` | `0.44443` | 进入中后期平直滑行区 |
| $k=6$ | `0.750` | `0.61732` | 步幅自然放大 |
| $k=7$ | `0.875` | `0.80491` | 步幅继续放大 |
| $k=8$ | `1.000` | `1.00000` | 终点钉死 |

> **失效边界**：当 $s < -1$ 时起点导数 $1 + s < 0$，流时间出现非法倒退；当目标分布的弯曲反常地集中在末期 $\tau \to 1$ 时，负 $s$ 会拉大末步步长并放大高频细节截断误差，迁移到新模型前应在同文本、同 NFE 下做均匀网格对照消融。

<details data-pdf-mode="open-compact"><summary>推导证明：Sway Sampling 一阶导数与不倒流单调区间边界（式 5-14，E05-07）</summary>

对式 (5-13) 关于 $u$ 求导得：

$$
f'_{\mathrm{sway}}(u; s) = 1 + s\left(1 - \frac{\pi}{2}\sin\!\left(\frac{\pi}{2} u\right)\right) \tag{5-14}
$$

由于 $u \in [0, 1]$ 时 $g(u) = 1 - \frac{\pi}{2}\sin(\frac{\pi}{2}u)$ 严格递减，值域为 $[1 - \frac{\pi}{2},\, 1] \approx [-0.5708,\, 1]$。为保证全体 $u \in [0, 1]$ 均有 $f'_{\mathrm{sway}}(u; s) \ge 0$：当 $s \le 0$ 时最小值在 $u=0$ 取得，要求 $1 + s \ge 0 \iff s \ge -1$；当 $s > 0$ 时最小值在 $u=1$ 取得，要求 $1 + s(1 - \frac{\pi}{2}) \ge 0 \iff s \le \frac{2}{\pi - 2} \approx 1.7519$。两端点处导数仅在边界单点归零、开区间内严格为正，因此网格严格递增（极密步长下仍须核查浮点舍入是否造成节点重合）。当 $s = 0$ 时退化为标准均匀网格。

</details>

#### 核心式 9：无分类器引导（CFG）速度场外推与共振峰过冲（`E05-08`）

推理时，若只用标准条件速度 $\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c})$，训练分布里的条件模糊会让语音发闷。**无分类器引导（Classifier-Free Guidance, CFG，Ho & Salimans，`arXiv:2207.12598`）**在训练阶段埋下了一个简单伏笔：随机把 10%～20% 样本的文本/音色条件替换成空占位符 $\varnothing$，让同一个网络同时学会“看条件预测 $\mathbf{v}_c$”与“蒙眼瞎猜无条件平均方向 $\mathbf{v}_u$”。推理时，沿“条件减去无条件”的差矢量向外多推一截，即可大幅锐化音素边界与音色辨识度：

$$
\tilde{\mathbf{v}}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = (1 - w_{\mathrm{cfg}})\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\bigl(\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)\bigr) \tag{5-15}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{v}_\theta(\cdot, \mathbf{c}),\; \mathbf{v}_\theta(\cdot, \varnothing)$ | 状态 | 带文本/音色条件的预测速度与丢弃条件的无条件速度 | $\mathbb{R}^{L \times D}$，双前向计算 |
| $w_{\mathrm{cfg}}$ | 调控 | CFG 引导强度（$=0$ 纯无条件，$=1$ 标准条件，$>1$ 外推锐化） | 实数，生产甜点 $w_{\mathrm{cfg}} \in [2.0, 3.0]$ |
| $\tilde{\mathbf{v}}_\theta$ | 目标 | 送入 ODE 求解器的最终引导速度场 | $\mathbb{R}^{L \times D}$ |

**为什么开源脚本里的 `cfg_strength` 总比书上 $w_{\mathrm{cfg}}$ 少 1？** 把开源代码常用的“从条件速度出发再加 $\alpha$ 倍差矢量”展开一下即可明白：

$$
\mathbf{v}_c + \alpha(\mathbf{v}_c - \mathbf{v}_u) = \mathbf{v}_u + (1 + \alpha)(\mathbf{v}_c - \mathbf{v}_u)
$$

其中 $\mathbf{v}_c = \mathbf{v}_\theta(\cdot, \mathbf{c})$、$\mathbf{v}_u = \mathbf{v}_\theta(\cdot, \varnothing)$，对照式 (5-15) 右端可见 $w_{\mathrm{cfg}} = 1 + \alpha$，因此开源配置里的 `cfg_strength` $\alpha = w_{\mathrm{cfg}} - 1$（例如 `cfg_strength = 2.0` 对应本书 $w_{\mathrm{cfg}} = 3.0$）。

> **30 秒代入验算**：先看 1 维直觉——目标清晰元音在 `1.0`，无条件速度 $v_u = 0.2$，模糊条件速度 $v_c = 0.8$（差值 `0.6`）：$w_{\mathrm{cfg}} = 1$ 停在 `0.8` 发闷；$w_{\mathrm{cfg}} = 4/3$ 精准命中 `1.0`；拉到 $w_{\mathrm{cfg}} = 8$ 则冲至 `5.0` 严重过冲。下表列出 `E05-08` 在含 `40%` 模糊度的 2D 共振峰流场上 6 档扫描的完整 U 形曲线：

| 引导强度 $w_{\mathrm{cfg}}$（开源 $\alpha$） | 终点距目标误差 | 径向过冲量 | 能量变化（`dB`） | 削波占比 | 听感状态判定 |
|---|---:|---:|---:|---:|---|
| `0.0`（纯无条件） | `2.6406` | `0.0000` | `-1.41` | `0.00%` | 偏离目标，语意失真 |
| `1.0`（$\alpha=0.0$） | `0.1933` | `0.0000` | `-1.24` | `0.00%` | 欠引导，吐字偏闷 |
| **`2.0`（$\alpha=1.0$）** | **`0.0179`** | `0.0171` | `+0.10` | `0.00%` | **最准甜点，清晰自然** |
| `3.0`（$\alpha=2.0$） | `0.1434` | `0.1427` | `+0.82` | `0.00%` | 甜点上沿，仍无削波 |
| `5.0`（$\alpha=4.0$） | `0.3166` | `0.3157` | `+1.72` | `5.88%` | 越界起刺，开始削波 |
| **`8.0`（$\alpha=7.0$）** | **`0.4990`** | `0.4980` | **`+2.58`** | **`47.06%`** | 严重过冲，刺耳金属爆音 |

> **失效边界**：标准双前向 CFG 会使推理前向算力直接翻倍；当 $w_{\mathrm{cfg}} > 3.5$（即开源参数 `cfg_strength > 2.5`）时，外推将 $F_1/F_2/F_3$ 共振峰脊推出人声道动态范围与 `0 dBFS` 声码器上限，引发刺耳金属嘶声与削波爆音。

#### 核心式 10：MegaTTS 3 多条件解耦 Dual-CFG（`E05-08`）

单标量 $w_{\mathrm{cfg}}$ 同时放大文本清晰度与说话人音色，常常出现“调高后口音太重、调低后吐字发糊”的拉扯。MegaTTS 3（`arXiv:2502.18924`）把条件 $\mathbf{c}$ 拆为文本 $\mathbf{c}_{\mathrm{txt}}$ 与音色提示 $\mathbf{c}_{\mathrm{spk}}$，各自配独立外推旋钮：

$$
\tilde{\mathbf{v}}_\theta = \mathbf{v}_\theta(\varnothing, \varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}}) - \mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)\bigr) \tag{5-16}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{v}_\theta(\varnothing, \varnothing)$ | 状态 | 无文本、无音色的纯无条件基底速度 | $\mathbb{R}^{L \times D}$ |
| $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)$ | 状态 | 仅给文本、屏蔽音色提示的中间条件速度 | $\mathbb{R}^{L \times D}$ |
| $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}})$ | 状态 | 同时给文本与参考音色的联合条件速度 | $\mathbb{R}^{L \times D}$ |
| $w_{\mathrm{txt}},\; w_{\mathrm{spk}}$ | 调控 | 文本清晰度引导权重与音色/口音相似度引导权重 | 实数；同取 $1$ 时退化为联合速度 |

**为什么第二项必须减 $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)$，而不是减纯无条件 $\mathbf{v}_\theta(\varnothing, \varnothing)$？** 用“望远镜首尾抵消”检查当 $w_{\mathrm{txt}} = w_{\mathrm{spk}} = 1$ 时的基准态就明白了：

$$
\mathbf{v}(\varnothing,\varnothing) + \bigl(\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing) - \mathbf{v}(\varnothing,\varnothing)\bigr) + \bigl(\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}}) - \mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)\bigr) = \mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}})
$$

这里中间两项一正一负精确抵消，正好还原完整联合速度；而且第二项的差值 $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}}) - \mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)$ 提取的是“在给定文字的基础上，纯粹由参考音色带来的增量”。如果两项都减 $\mathbf{v}(\varnothing,\varnothing)$，就会把文本方向重复叠两遍，导致两个旋钮重新纠缠在一起！

> **30 秒代入验算**：沿用 `E05-08` 数值，设三组速度依次为 `[0.2, -0.1]`、`[1.0, -0.4]` 与 `[1.3, -0.9]`，取 $w_{\mathrm{txt}} = 2.0, w_{\mathrm{spk}} = 3.0$。先算两段增量：文本增量 `[0.8, -0.3]`、纯音色增量 `[0.3, -0.5]`；代入式 (5-16) 得 $[0.2, -0.1]^\top + 2.0[0.8, -0.3]^\top + 3.0[0.3, -0.5]^\top = \mathbf{[2.7,\, -2.2]^\top}$。

> **失效边界**：Dual-CFG 每步需要三次网络前向评估（无条件、仅文本、文本加音色），比标准 CFG 再多 50% 算力；且训练期须按一定概率独立丢弃 $\mathbf{c}_{\mathrm{spk}}$ 与 $\mathbf{c}_{\mathrm{txt}}$，否则推理期中间项 $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)$ 会落入分布外导致音色漂移。

![图 5-SVG-2 OT-CFM 十字路口拉锯与 Dual-CFG 矢量拉伸示意](../figures/svg/svg_ch05_flow_crossroads.svg)

**两问读懂图 5-SVG-2**：① **左面板如何直观印证“条件直、边缘弯”？** 从早期十字路口出发的两条条件轨迹各奔左右双峰，平均速度在早期相互拉锯偏小、过半程偏向一侧后才急拐拉直，解释了为何 Sway Sampling 要把步数集中压进早期；② **右面板的双段矢量折线如何体现 Dual-CFG 解耦？** 先从无条件基底沿文本差矢量拉长 $w_{\mathrm{txt}}$ 倍定清字音，再从中间点沿纯音色差矢量拉长 $w_{\mathrm{spk}}$ 倍刻画声线，两条方向互不重复叠加。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab03_flow_matching_ode.html?embed=1" data-sim-title="Lab 3：OT-CFM 直线流、1–2 步蒸馏与 CFG 过冲">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 3：OT-CFM 直线流、1–2 步蒸馏与 CFG 过冲
      <span class="sim-embed-sub">按需加载 · 切换五种预设，调 NFE 与 w_cfg 滑块并试听双反例</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab03_flow_matching_ode.html" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 3 观察点**（[离线直达](../assets/readme/lab/lab03_flow_matching_ode.html)）：① 在 `NFE = 2/4/8` 切换 `OT-CFM 直线流` 与 `弯曲扩散 (VP-SDE)`（或勾反例 B）看直曲漂移；② 点 `2 步 MeanFlow`、`LongCat-AudioDiT2`、`MeanFlowSE (1-NFE)` 对照 `2/1 pass` 蒸馏；③ 拖 $w_{\mathrm{cfg}}$ 至 `8.0`（或勾反例 A）试听共振峰过冲削波（Sway 与 Midpoint 见 `E05-06 / E05-07`）。

此外，离散非自回归路线 **MaskGCT**（`arXiv:2409.00750`）省去显式音素时长对齐，把合成拆成 `T2S`（文本到粗语义码）与 `S2A`（语义码到多级声学码）两阶段，共跑 $R$ 轮迭代。先用一条 **5 格解蔽迷你演示** 看懂“先锁骨架、再填细节”：

```text
轮 0（全遮蔽） : [  ?  ] [  ?  ] [  ?  ] [  ?  ] [  ?  ]   ← 5 格全为 <MASK>
轮 1（定骨架） : [  ?  ] [ 42  ] [  ?  ] [  ?  ] [  ?  ]   ← 先只揭 1 格最高置信度重读元音
轮 2（补过渡） : [ 17  ] [ 42  ] [  ?  ] [ 88  ] [  ?  ]   ← 借已知元音锚点再揭 2 格辅音过渡
轮 3（填细节） : [ 17  ] [ 42  ] [ 63  ] [ 88  ] [ 09  ]   ← 末轮并行填满剩余 2 格微弱细节
```

第 $r$ 轮（$r = 0, 1, \dots, R$）结束后仍保持遮盖的掩码数由余弦掩码率 $\gamma(r/R)$ 决定：

$$
\gamma\!\left(\frac{r}{R}\right) = \cos\!\left(\frac{\pi r}{2R}\right), \qquad M_r = \mathrm{round}\!\left(L \cdot \gamma\!\left(\frac{r}{R}\right)\right)
$$

其中 $L$ 为序列总长度，$R$ 为总解蔽轮数，第 $r$ 轮新揭开的格子数即 $M_{r-1} - M_r$。在 `E05-09`（$L=100, R=8$）上对照余弦调度与匀速线性调度，前两轮只锁定 `2 + 6 = 8` 格最高置信度骨架锚点、最后两轮加速填满 `18 + 20 = 38` 格细节（近 `5×` 非对称加速），既防早期误判连锁放大，又天然免除自回归复读循环：

| 轮次 $r$ | 余弦剩余掩码 $M_r$ | 余弦本轮解蔽数 | 线性剩余掩码 | 线性本轮解蔽数 |
|---:|---:|---:|---:|---:|
| `0`（初始） | `100` | — | `100` | — |
| `1` / `2`（定骨架） | `98` / `92` | **`2` / `6`**（共 `8` 格） | `88` / `75` | `12` / `13`（共 `25` 格） |
| `3` / `4` | `83` / `71` | `9` / `12` | `62` / `50` | `13` / `12` |
| `5` / `6` | `56` / `38` | `15` / `18` | `38` / `25` | `12` / `13` |
| `7` / `8`（填细节） | `20` / `0` | **`18` / `20`**（共 `38` 格） | `12` / `0` | `13` / `12`（共 `25` 格） |

> **2026-12 选型小结**：交互式实时播报优先考察低帧率流式 AR（如 `Qwen3-TTS-12Hz`）或 2 步蒸馏流匹配（如 `LongCat-AudioDiT2`）；超轻量端侧先按存储与商用许可在 `Gradium Phonon`、`Kokoro-82M`、`Kyutai Pocket TTS` 与 `KittenTTS 2` 间权衡。

<a name="sec-5-2-4"></a>

### 5.2.4 配套图示、CFG 统一增益试听与 2026-12 定量前沿锚点

![图31 不同向量场与少步蒸馏的 ODE 步数–误差收敛曲线及去 CFG 蒸馏延迟压缩](../figures/fig31_ch06_otcfm_nfe_tradeoff.png)

**三问读懂图 31**：① **左栏 `(a)` 两条直线斜率差在哪？** 弯曲扩散配 Euler 为一阶斜率 $\mathcal{O}(1/N)$，换中点法陡降为二阶 $\mathcal{O}(1/N^2)$，而 OT-CFM 与少步蒸馏用 1～2 步即压到 $10^{-2}$ 量级；② **右栏 `(b)` 哪条红线划分实时与离线？** `100 ms` 实时首包红线将 32 步弯曲扩散（`434 ms`）与 16 步 OT-CFM（`226 ms`）挡在门外；③ **底端两柱如何压进 `31 ms` 以内？** 靠去 CFG 蒸馏省去双前向，再叠加 1～2 步流蒸馏。

![图32 CFG 引导强度从 1 到 8 的共振峰对数谱包络放大、高频纹波与失真–对齐权衡曲线](../figures/fig32_ch06_cfg_formant_overshoot.png)

**三问读懂图 32**：① **左栏 `(a)` 哪条线代表失真警戒？** 横向 `0 dBFS` 虚线代表声码器满刻度上限，$w_{\mathrm{cfg}} = 2.0$ 峰谷分明且安全位于线下方，而 $w_{\mathrm{cfg}} = 5.0 / 8.0$ 冲破上限并伴随 `3–8 kHz` 高频纹波剧增；② **右栏 `(b)` 甜点区间在哪？** 频谱代理的对齐度呈倒 U 形而畸变在 $w_{\mathrm{cfg}} > 2$ 后陡升，均衡区落在 `1.5–2.5`；③ **读图与听音频有何区别？** 下方三段真实人声调制音频叠加了频谱倾斜与过驱动限幅变化，用作过冲失真机理示意而非单一公式回放。

> **音量安全提醒（Group B：CFG 过冲试听，严格共享导出增益 `0.9565`）**：播放第三段 `w8` 前请调低设备音量。三段 `16 kHz` 单声道 WAV 由 [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py) 基于真实英语女声母源（`en_female_clean.wav`）施加物理 CFG 频谱调制与过驱动限幅，同组共享单一增益以如实暴露相对 `w3` 高达 `+12.42 dB` 的响度飙升与削波；同时对照两段 LibriVox 真人朗读（Public Domain Mark 1.0，[rv_002_50.wav](../assets/audio/real_voice/rv_002_50.wav)、[rv_002_80.wav](../assets/audio/real_voice/rv_002_80.wav)）感受自然气息与柔和共振峰滑动。
>
> **三步对比听法**：① **先听均衡基准**：播 `ch06_cfg_w3_balanced.wav`（$w_{\mathrm{cfg}}=3.0$），记住自然清晰的女声共振峰与零削波质感；② **向两侧切换对比**：先切 `ch06_cfg_w1_under.wav`（$w_{\mathrm{cfg}}=1.0$）听高频滚降后的发闷感，再调低音量切至 `ch06_cfg_w8_overshoot.wav`（$w_{\mathrm{cfg}}=8.0$）紧盯每个重音元音峰值处的响度猛冲（`+12.42 dB`）与金属嘶声硬削波；③ **对照式号与参数**：这一“发闷 → 清晰 → 削波”三段式听感直接印证式 `(5-15)` 中 $w_{\mathrm{cfg}} \in [2.0, 3.0]$ 的安全甜点与 $w_{\mathrm{cfg}} > 3.5$ 越界失真（图 32a 冲破 `0 dBFS` 虚线）。

| 试听文件（2.40 s，真实女声母源调制） | $w_{\mathrm{cfg}}$ | RMS / Peak（dBFS） | 削波 / 高频占比（≥ 2.4 kHz） | 听辨焦点 |
|---|---|---|---|---|
| [ch06_cfg_w1_under.wav](../codes/chapters/ch06/audio/ch06_cfg_w1_under.wav) | $1.0$ | `-20.10` / `-3.74` | `0.00%` / `0.25%` | 上共振峰低通滚降明显、声音偏闷发糊 |
| [ch06_cfg_w3_balanced.wav](../codes/chapters/ch06/audio/ch06_cfg_w3_balanced.wav) | $3.0$ | `-18.02` / `-1.90` | `0.00%` / `3.72%` | 清晰自然、零削波，作前后对比基准 |
| [ch06_cfg_w8_overshoot.wav](../codes/chapters/ch06/audio/ch06_cfg_w8_overshoot.wav) | $8.0$ | **`-5.60`** / `-1.11` | **`14.36%`** / **`17.14%`** | 相对 `w3` 响度猛增 `+12.42 dB`，高频振铃与 `2.35×` 过驱动硬削波刺耳 |

![图33 Seed-TTS-Eval 零样本语音克隆可懂度与说话人相似度前沿帕累托图](../figures/fig33_ch06_seed_tts_frontier.png)

**三问读懂图 33**：① **先认清图例符号与反转坐标轴**：两栏共用三类标记——**青绿圆点**为开源权重模型、**蓝色三角**为闭源商用模型、**砖红五角星**（及右栏水平砖红虚线 `SIM-o = 0.755`）为真人参考真值 `Human Ref`；左栏 `(a)` 横纵两轴均已反转（越向右 EN WER 越低、越向上 ZH CER 越低），右栏 `(b)` 反转横轴 ZH CER，因此两栏均满足 **`↗ 右上更优`**；② **客观 `SIM-o` 高于真人 `0.755` 是否等于更像真人？** 并非如此，真人异句朗读存在自然嗓音起伏，而模型可能过度贴死参考音频的静态声纹；③ **洁净朗读集饱和后该补测什么？** 须同步查验困难集 `test-hard`、多语 `CV3-Eval`（`2505.17589`）、`InstructTTSEval`（`2506.16381`）、`TTSDS2`（跨四域平均 Spearman $\rho = 0.67$，`2506.19441`）与独立盲听榜 **AA Voice Arena 2026-12**。

#### 表 5-1　Seed-TTS-Eval 零样本克隆代表锚点（EN `Whisper-large-v3` WER $\downarrow$ / ZH `Paraformer-zh` CER $\downarrow$ / `WavLM` `SIM-o` $\uparrow$）

| 代表模型（参数与路线） | EN（WER / SIM-o） | ZH（CER / SIM-o） | `test-hard` CER | 出处、许可与口径边界 |
|---|---|---|---|---|
| **Human（真人参考基线）** | `2.14%` / `0.734` | `1.26%` / `0.755` | `N/A` | 官方基线；洁净集已近饱和 |
| **LongCat-AudioDiT2**（3.5B NAR，2 步蒸馏） | `1.31%` / `N/A` | `1.08%` / **`0.822`** | **`5.01%`** | `2026-12`，**MIT**，`33.6× RTFx` |
| **Qwen3-TTS-12Hz**（1.7B，纯离散 AR） | **`1.24%`** / `N/A` | `0.77%` / `N/A` | `N/A` | `2601.15621`，**Apache-2.0**，单并发首包 `101 ms` |
| **CosyVoice 3**（1.5B RL，AR + CFM） | `1.45%` / `0.695` | **`0.71%`** / `0.775` | `5.66%` | `2505.17589` 表 4（**1.5B 闭源**；开源 `0.5B-2512` 见 CV3-Eval `ZH 2.89% / EN 3.68%`） |
| **VoxCPM2**（2.0B，无 Tokenizer 48k） | `1.84%` / **`0.753`** | `0.97%` / `0.795` | `8.13%` | `2606.06928`，**Apache-2.0**，详拆见第 17 章 |

> **补充评测边界（EmergentTTS-Eval 与 TTSDS2）**：`EmergentTTS-Eval`（`2505.23009`）为 `2025-05` 静态表现力基线，以排期退市的旧接口 Alloy 作 50% 胜率锚点；完整静态表与 `F5-TTS`、`Voxtral-4B-TTS`、`IndexTTS 2` 及 `Fish Audio S2` CV3-Eval 细目归档于 [`ecosystem.html`](../site/ecosystem.html) 与 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)。`TTSDS2` 同面板听测显示 `F5-TTS`（$3.33\pm 0.14$）、`MaskGCT`（$3.28\pm 0.14$）与 `Fish Speech`（$3.24\pm 0.15$）置信区间高度重叠，再次印证不可跨面板比对绝对 MOS。

> **本节失效边界**：非自回归 OT-CFM 与 MaskGCT 虽消除自回归复读循环，但依赖预先估计整句总帧数，时长预估失真会引起硬性抢读或拖腔；双前向 CFG 令计算量翻倍，且超过 $w_{\mathrm{cfg}} > 3.5$ 或误设 Sway 系数会直接触发高频金属削波。

---

<a name="sec-5-3"></a>

## 5.3 前 TTS 文本卫生层：口语改写、多音字 G2P 与禁用 token 屏蔽

把声学模型的朗读字错率压进 `1%` 后，生产环境一半以上的尴尬事故仍发生在 LLM 与 TTS 之间的文本接口：模型把 `**重点**` 念成“星号星号重点”，把 Markdown 表格竖线和裸 URL 逐字拼读半分钟，或者把“银行行业”错读成 *xíng yè*。根源在于 LLM 习惯输出**二维视觉排版语法**，而语音是**一维不可回看的线性时间流**；陌生排版字符撞进声学模型，还会诱发 §5.1 的熵峰跳词。

<a name="sec-5-3-1"></a>

### 5.3.1 三层纵深防御：原生口语对齐、解码硬屏蔽与两阶段文本规整

现代工业 Voice Agent 在进入声学合成前布设三道防线：

- **上游原生口语对齐**：`Ready to Speak`（Thonet et al., EMNLP 2026，`arXiv:2609.01246`）构建 CORA 点单与 Recipe 菜谱口语偏好集，借助特征感知采样与微调直接让 LLM 生成天然适合朗读的句式，减少后处理硬切带来的语义断层。
- **中游解码期硬门禁（`forbidden_tokens`）**：在 MiniCPM-o 4.5（`2604.27393`）或 vLLM 推理栈中，每步 Softmax 前将 `*`、`#`、`` ` ``、`|` 等排版符号的 logits 强制置 $-\infty$，在数学上实现零泄漏保证。
- **下游非标准词规整（TN）、字素转音素（G2P）与流式切句**：先把专业缩写说清——**NSW（Non-Standard Word，非标准词）**指日期、金额、版本号等不能按字面直念的符号，**WFST（加权有限状态转换器）**是把替换规则编译成状态机的高速查表引擎，**G2P（Grapheme-to-Phoneme，字素转音素）**就是把汉字或英文拼写转成带调拼音/音标。确定性 WFST（如 `WeTextProcessing`，对照 ASR 侧免后处理端到端规整 CPPF `2309.07413`）以微秒级延迟展开常见 NSW；复杂语境歧义（如 `1/2` 读分数还是日期）则交由少样本神经规整器 `PolyNorm`（`2511.03080`，延续 GPT-TN `2309.13426`）处理。流式切句常在前 8～15 个汉字即刷出首块以保低 TTFA，但提前切句会截断句末问号与右侧搭配词，削弱疑问升调与多音字消歧。

<a name="sec-5-3-2"></a>

### 5.3.2 核心数学推导：禁用屏蔽精确重归一化与 `g2pW` 候选掩码

#### 核心式 11：解码期 `forbidden_tokens` 屏蔽与重归一化恒等式（`E05-11`）

记语言模型当前步原始分布为 $P_{\mathrm{raw}}(k) = \exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}$，其中总指数和 $Z_{\mathrm{raw}} = \sum_{j=1}^{V} \exp(z_j / T_{\mathrm{temp}})$ 为全词表归一化常数，$T_{\mathrm{temp}} > 0$ 为采样温度；禁用排版集合为 $\mathcal{F}$，其原本占据的总概率质量为 $P_{\mathcal{F}} = \sum_{j \in \mathcal{F}} P_{\mathrm{raw}}(j) < 1$。将所有 $j \in \mathcal{F}$ 的 logit 置为 $-\infty$ 后，禁用项指数归零，剩余合法项之和恰为 $\sum_{j \notin \mathcal{F}} \exp(z_j / T_{\mathrm{temp}}) = Z_{\mathrm{raw}}(1 - P_{\mathcal{F}})$，于是所有合法口语 token 按严格等比例放大重归一：

$$
\begin{aligned}
P_{\mathrm{masked}}(k)
&= \frac{\exp(\tilde{z}_k / T_{\mathrm{temp}})}{\sum_{j \notin \mathcal{F}} \exp(z_j / T_{\mathrm{temp}}) + \sum_{j \in \mathcal{F}} \exp(-\infty)}
= \frac{\exp(z_k / T_{\mathrm{temp}})}{Z_{\mathrm{raw}}(1 - P_{\mathcal{F}})} \\
&= \frac{P_{\mathrm{raw}}(k)}{1 - P_{\mathcal{F}}}, \qquad P_{\mathrm{masked}}(j) = 0 \quad (\forall j \in \mathcal{F})
\end{aligned} \tag{5-17}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $z_k,\; \tilde{z}_k$ | 输入 / 状态 | 屏蔽前后的第 $k$ 号文本 token logits | 实数，$\forall j \in \mathcal{F}$ 有 $\tilde{z}_j = -\infty$ |
| $\mathcal{F},\; P_{\mathcal{F}}$ | 调控 / 状态 | 禁用不可发声符号集合及其原始总概率质量 | $\mathcal{F} \subsetneq \{1,\dots,V\}$，$P_{\mathcal{F}} \in [0, 1)$ |
| $P_{\mathrm{raw}}(k),\; P_{\mathrm{masked}}(k)$ | 状态 / 目标 | 屏蔽前与屏蔽后的单步 token 采样概率 | 标量，$[0, 1]$，合法项相对比值严格不变 |

> **30 秒代入验算**：沿用 `E05-11` 的 6 词词表（$T_{\mathrm{temp}} = 1.0$），屏蔽前四个禁用符合计夺去 $P_{\mathcal{F}} = \mathbf{65.532\%}$，施加式 (5-17) 后禁用质量清零，合法词等比放大 $1/(1-0.65532)\approx 2.901\times$（`你好` 与 `世界` 比值 $e^{2.4}/e^{1.8}=e^{0.6}$ 纹丝不动，重归一误差仅 $5.55 \times 10^{-17}$）：

| 词项 | 原始 logit $z_k$ | 屏蔽前概率 $P_{\mathrm{raw}}$ | 屏蔽后概率 $P_{\mathrm{masked}}$ |
|---|---:|---:|---:|
| **`你好`（合法口语）** | `2.4` | `22.255%` | **`64.566%`** |
| **`世界`（合法口语）** | `1.8` | `12.214%` | **`35.434%`** |
| `**`（禁用 Markdown） | `3.1` | `44.815%` | `0.000%` |
| `#`（禁用 Markdown） | `1.5` | `9.048%` | `0.000%` |
| ```` ``` ````（禁用代码块） | `0.9` | `4.966%` | `0.000%` |
| <code>&#124;</code>（禁用表格竖线） | `1.2` | `6.703%` | `0.000%` |

> **失效边界**：若业务前端需要同时在屏幕上渲染富文本表格或调用 JSON 工具，在单一文本流上粗暴封禁 `*`、`#`、`{`、`}` 会破坏展示与函数调用；工程上应拆分独立的“屏幕展示流”与“语音播报流”。若误将全词表加入 $\mathcal{F}$，分母归零，推理服务必须立即抛错而不可静默吐出 `NaN`。

#### 核心式 12：中文多音字 `g2pW` 候选掩码条件加权 Softmax（`E05-12`）

若在全部 1,300 余个带调音节词表 $\mathcal{P}_{\mathrm{all}}$ 上做无约束分类，生僻语境下模型可能给某个汉字预测出字典里根本不存在的读音。**`g2pW`**（`arXiv:2203.10430`）先用音节模板向量与语境向量的内积 $\mathbf{u}_p^\top \mathbf{h}_i$ 算出匹配打分，再在 $\exp$ 外乘上字符专属的词典频率先验 $w_{c_i, p}$，并用指示函数将预测严格锁死在当前汉字 $c_i$ 的合法读音集合 $\mathcal{C}(c_i)$ 内：

$$
P_{\mathrm{g2pW}}\!\left(p \;\middle|\; \mathbf{h}_i, c_i\right) = \frac{\mathbb{I}[p \in \mathcal{C}(c_i)]\, w_{c_i, p}\exp\!\left(\mathbf{u}_p^\top \mathbf{h}_i\right)}{\sum_{q \in \mathcal{C}(c_i)} w_{c_i, q}\exp\!\left(\mathbf{u}_q^\top \mathbf{h}_i\right)} \tag{5-18}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $c_i,\; \mathbf{h}_i$ | 输入 | 句子第 $i$ 个汉字及其预训练编码器语境向量 | 字符、$\mathbb{R}^{d}$ |
| $\mathcal{C}(c_i)$ | 调控 | 该汉字在标准词典中允许出现的合法读音集合 | $\mathcal{C}(c_i) \subseteq \mathcal{P}_{\mathrm{all}}$ |
| $\mathbb{I}[\cdot],\; p, q$ | 调控 / 索引 | 指示函数（条件成立取 $1$，否则取 $0$）及目标与求和候选音节 | $\{0, 1\}$；$p, q \in \mathcal{P}_{\mathrm{all}}$ |
| $\mathbf{u}_p^\top \mathbf{h}_i,\; w_{c_i, p}$ | 状态 / 调控 | 音节 $p$ 模板与语境的匹配打分；乘在指数外的词典频率先验权重 | 实数；$w_{c_i, p} \ge 0$ |
| $P_{\mathrm{g2pW}}(p;\, \mathbf{h}_i, c_i)$ | 目标 | 约束在合法候选集内的多音字后验读音概率 | $[0, 1]$，非法读音概率恒为 `0` |

> **30 秒代入验算**：取 `E05-12` 的 6 音节微型分类头 logits（均匀先验 $w = 1$），汉字 `'行'` 仅允许 `{1: 'xíng', 2: 'háng'}`。无约束 Softmax 被索引 `4`（$e^{3.6} \approx 36.60$）劫持，非法音节共吸走 **`74.85%`** 概率并误判为 `4`；施加式 (5-18) 后非法概率归零，精准锁定 **`2`（`háng`）**：

| 音节索引 | 原始 logit $\mathbf{u}_p^\top\mathbf{h}_i$ | 无约束 Softmax 概率 | 合法读音掩码 | `g2pW` 掩码概率 |
|---:|---:|---:|:---:|---:|
| `0`（非法音节） | `-0.5` | `1.17%` | `0` | `0.00%` |
| **`1`（`xíng`）** | `1.4` | `7.80%` | **`1`** | **`31.00%`** |
| **`2`（`háng`）** | `2.2` | `17.35%` | **`1`** | **`69.00%`** |
| `3`（非法音节） | `0.3` | `2.60%` | `0` | `0.00%` |
| `4`（非法高分干扰） | `3.6` | **`70.38%`**（误判） | `0` | `0.00%` |
| `5`（非法音节） | `-1.0` | `0.71%` | `0` | `0.00%` |

> **失效边界**：面对未登录新品牌名或罕见姓氏（如 `重[chóng]轻科技`、`长[zhǎng]林工作室`），统计或神经 G2P 仍可能回退至常见先验读音；工业引擎（如 CosyVoice 3、IndexTTS）因此补充**混合内联拼音修补**（`E05-13`），在剥离界面展示标记的同时精准覆写单字音素，免去重训权重。

![图108 前 TTS 文本卫生四级管线：口语对齐、forbidden_tokens 屏蔽、NSW 规整与多音字修补](../figures/fig108_concept_pre_tts_text_hygiene.png)

**三问读懂图 108**：① **最左红框的典型线上事故有哪些？** 读出星号、拼读裸 URL、按字符拆分 `$1.5k` 与错读“银行行长”；② **中间四级管线按什么顺序工作？** 先经 `forbidden_tokens` 拦截排版符，再做非标准词展开与多音字消歧，最后按 8～15 字流式分句送入声学模块；③ **底栏揭示了怎样的跨章对称？** 第 4 章 `ASR Post-ITN`（口语转书面）与本节 `Pre-TTS`（书面转口语）互为逆管线，须成对验收。

---

<a name="sec-5-4"></a>

## 5.4 副语言情感解耦、多人播客合成与声音编辑

做到“念准、像本人、不念乱码”之后，高阶发声能力取决于三项拓展：把“说什么、谁在说、怎么说”拆开控制的**属性解耦**，还原人类重叠附和与韵律呼应的**多人播客合成**，以及无需重录整句的**零样本换声与局部编辑**。

<a name="sec-5-4-1"></a>

### 5.4.1 属性因子分解与副语言情感听辨

普通零样本克隆把音色、情绪和语速混在一段参考音里，换用惊喜参考音时往往连陌生嗓音一并串进来。**NaturalSpeech 3**（`arXiv:2403.03100`）的 **FACodec（属性因子分解声学编解码器）** 借音素/$f_0$/说话人瓶颈与**梯度反转层**（给偷窥音色的侦探分类器反向传负梯度，逼着内容抽屉把音色残留彻底擦干净），把内容、韵律、音色挤进近似正交的独立抽屉；**Vevo / Vevo2**（`2502.07243`、`2508.16332`，Emilia NC 权重）则以自监督码本瓶颈免标注解耦风格与音色。实验 `E05-14` 验证，经正交因子分解后跨属性线性可预测解释方差 $R^2$ 由强耦合基线的 `75.90%` 骤降至 **`3.81%`**（泄漏削减 `94.98%`，意味着拿内容向量去猜说话人音色几乎猜不准）。

> **试听指南（Group A：副语言情感对比，真实英语语音母源，严格共享导出增益 `0.8854`）**：播放前请调低音量。**重要口径提醒**：三段 `16 kHz` WAV 分别取材自三段**不同说话人**的真实英语实录（`en_female_clean.wav` / `en_expressive_fast.wav` / `en_calm_slow.wav`），属于**跨说话人唤醒度对照**——因此 `ch06_prosody_happy_high_f0.wav` 因说话人本底音域不同、绝对基频（`158.4 Hz`）低于中性女声（`200.0 Hz`），听辨时**重在对比语速提快 `25%`、响度抬升 `+1.01 dB` 与频谱变亮（谱质心 `784.0 Hz`）**，而不是单比绝对 $f_0$。
>
> **三步对比听法**：① **先听中性锚点**：播 `ch06_prosody_neutral.wav`（`2.40 s`），记住 `1.00×` 平稳语速与 `620.8 Hz` 中等音色亮度；② **切至高/低唤醒两端**：先切 `ch06_prosody_happy_high_f0.wav` 盯住前 `1.0 s` 内明显提速 `25%` 的紧密节奏与清亮高频能量，再切 `ch06_prosody_sad_slow.wav` 听 `3.20 s` 拖慢节奏、`-4.10 dB` 能量下沉与 `408.0 Hz` 暗沉频谱；③ **对照机理与代码**：这组跨说话人差异直观呼应 §5.4.1 的 FACodec 属性解耦（`E05-14`），说明为何必须把“说话人音域本底”与“语速/频谱亮度等情绪韵律”拆进独立子空间。

| 试听文件（16 kHz） | 时长 / 语速 | 实测基频 $f_0$ | RMS / Peak（dBFS） | 听辨焦点 |
|---|---|---|---|---|
| [ch06_prosody_neutral.wav](../codes/chapters/ch06/audio/ch06_prosody_neutral.wav) | `2.40 s` / `1.00×` | `200.0 Hz` | `-18.78` / `-2.62` | 真实中性英语女声（`en_female_clean.wav`），平稳推进（实测谱质心 `620.8 Hz`） |
| [ch06_prosody_happy_high_f0.wav](../codes/chapters/ch06/audio/ch06_prosody_happy_high_f0.wav) | `1.92 s` / `1.25×` | `158.4 Hz` | `-17.77` / `-1.41` | 真实高表现力英语语音（`en_expressive_fast.wav`），提速 `25%`、响度 `+1.01 dB`、高频更亮（谱质心 `784.0 Hz`） |
| [ch06_prosody_sad_slow.wav](../codes/chapters/ch06/audio/ch06_prosody_sad_slow.wav) | `3.20 s` / `0.75×` | `92.5 Hz` | `-22.88` / `-5.39` | 真实舒缓低沉英语语音（`en_calm_slow.wav`），拉长至 `3.20 s`、响度 `-4.10 dB`、音色暗沉（谱质心 `408.0 Hz`） |

<a name="sec-5-4-2"></a>

### 5.4.2 多人播客对话与零样本局部语音编辑

单句 TTS 之间硬插 `500 ms` 静音拼成的双人播客一听就僵硬。真实对话同时具备**非对称话轮转换偏移（FTO）**（自然换轮约 `+150～250 ms`，附和与抢话呈负 FTO 重叠）、笑声叹气等副语言标签，以及**跨轮基频协同**（接话方基频向对方适度靠拢）。**Sesame CSM**、**Dia / Dia2**、**FireRedTTS-2**、**MOSS-TTS（TTSD）** 与第 17 章详述的 **VibeVoice / VoxCPM2** 均将多轮文本与历史音频并入统一上下文，在单次推理内自然调度双轨重叠与情感延续。

![图109 多人对话与播客合成的 A/B 双平行声轨负 FTO 重叠调度与跨轮基频协同对照](../figures/fig109_concept_podcast_dialogue_prosody.png)

**三问读懂图 109**：① **中栏 `(a)` 为何听起来像机械拼盘？** 两轨之间永远零重叠且基频在 `135 Hz` 与 `215 Hz` 间生硬阶跃；② **底栏 `(b)` 的三段彩色重叠带对应什么？** 分别是 `-700 ms` 附和插话、`-260 ms` 笑声抢话与吸气接话重叠，整段重叠占 `11.63%`（`E05-15`）；③ **底部协同曲线如何在亲切与辨识间平衡？** 协同系数 $\alpha_{\mathrm{ent}} = 0.25$ 让双方基频柔和靠拢至 `150 Hz` 与 `195 Hz`，同时留足 `45 Hz` 音色区隔。

在局部录音修改与零样本换声场景下，代表路线按“换声 / 局部改词 / 指令迭代编辑”归为三类：

| 应用路线 | 代表模型与出处 | 核心机制与商用许可边界 |
|---|---|---|
| **零样本声音转换（VC）** | `kNN-VC`（MIT）、`OpenVoice`、`Vevo`、`Seed-VC` | 分别覆盖免训练近邻检索、跨语换色、自监督解耦与低延迟流匹配；商用须警惕 `Seed-VC` 的 `GPL-3.0` 强传染条款（`L23`） |
| **单向因果局部改词** | **VoiceCraft**（`2403.16973`） | 将待改区间挪到序列末尾实现单向因果架构下的双向可见无损插回（`E05-16`）；注意 CPML 非商权重（`L24`） |
| **指令编辑与溯源水印** | `FluentEditor2`（`2410.03719`）、`SSR-Speech`（`2409.07556`）、**Step-Audio-EditX**（`2511.03601`） | 分别主打流利局部修补、带溯源水印编辑及开源 Apache-2.0 自然语言迭代改情绪与笑声 |

<details data-pdf-mode="open-compact"><summary>推导证明：属性正交探针、播客 FTO/基频协同调度与 VoiceCraft 双向重排（式 5-19 ～ 5-21）</summary>

**（1）属性因子分解正交性与线性泄漏探针（式 5-19，`E05-14`）**：对 $N$ 条样本上经零均值、单位方差标准化后的属性嵌入矩阵 $\tilde{\mathbf{Z}}_a \in \mathbb{R}^{N \times d_a}$ 与 $\tilde{\mathbf{Z}}_b \in \mathbb{R}^{N \times d_b}$（$a, b \in \{\mathrm{content}, \mathrm{prosody}, \mathrm{timbre}\}$ 分别指内容、韵律与音色，$d_a, d_b$ 为对应子空间维度），计算归一化互相关 Frobenius 范数与跨子空间岭回归解释方差 $R^2$：

$$
\|\mathbf{R}_{ab}\|_F^{\mathrm{norm}} = \frac{1}{\sqrt{d_a d_b}}\left\|\frac{1}{N}\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_b\right\|_F \in [0, 1], \qquad R^2(a \to b) = 1 - \frac{\|\tilde{\mathbf{Z}}_b - \tilde{\mathbf{Z}}_a \hat{\mathbf{W}}_{a\to b}\|_F^2}{\|\tilde{\mathbf{Z}}_b\|_F^2} \tag{5-19}
$$

其中 $\hat{\mathbf{W}}_{a\to b} = (\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_a + \lambda N \mathbf{I})^{-1}\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_b \in \mathbb{R}^{d_a \times d_b}$ 为以 $\tilde{\mathbf{Z}}_a$ 预测 $\tilde{\mathbf{Z}}_b$ 的岭回归探针权重矩阵（`E05-14` 取正则系数 $\lambda = 10^{-4}$），$\|\cdot\|_F$ 为矩阵 Frobenius 范数。`E05-14` 验证解耦表征把互相关范数由 `0.3741` 压至 `0.0827`，线性 $R^2$ 由 `0.7590` 压至 `0.0381`。

**（2）多人播客话轮偏移与跨轮基频协同（式 5-20，`E05-15`）**：记第 $m$ 轮（0-indexed）词数为 $N_{\mathrm{words},m}$（`words`）、基准语速 $R_0$（`words/s`）、相对语速倍率 $\gamma_m > 0$（无量纲），计划时长为 $D_m = 1000\cdot N_{\mathrm{words},m} / (R_0\gamma_m)$（单位 `ms`）；相对上一主话轮结束时刻 $t_{\mathrm{end}}^{\mathrm{prev}}$（`ms`）的偏移为 $\mathrm{FTO}_m$（`ms`，负值表示重叠抢话或附和，正值表示轮间停顿），第 $m$ 轮起始时刻 $t_{\mathrm{start}}^{(m)}$（`ms`）、协同系数 $\alpha_{\mathrm{ent}} \in [0, 0.35]$（无量纲）以及基准/有效基频 $f_0^{(m),\mathrm{base}}, f_0^{(m),\mathrm{eff}}$（`Hz`）满足：

$$
t_{\mathrm{start}}^{(m)} = \max\!\left(0,\; t_{\mathrm{end}}^{\mathrm{prev}} + \mathrm{FTO}_m\right), \qquad f_0^{(m),\mathrm{eff}} = \begin{cases} (1 - \alpha_{\mathrm{ent}}) f_0^{(m),\mathrm{base}} + \alpha_{\mathrm{ent}} f_0^{\mathrm{prev},\mathrm{eff}}, & \text{if } m \ge 1 \text{ and } \mathrm{spk}_m \ne \mathrm{spk}_{\mathrm{prev}}, \\ f_0^{(m),\mathrm{base}}, & \text{otherwise} \end{cases} \tag{5-20}
$$

同说话人连发与附和边界规则：首轮 $m=0$ 或同说话人连发（$\mathrm{spk}_m = \mathrm{spk}_{\mathrm{prev}}$）时不施加跨说话人协同，保持 $f_0^{(m),\mathrm{eff}} = f_0^{(m),\mathrm{base}}$；短附和轮若在上一主话轮结束前说完，不抢占主话轮时钟 $t_{\mathrm{end}}^{\mathrm{prev}}$ 与前序主话者参考 $(\mathrm{spk}_{\mathrm{prev}}, f_0^{\mathrm{prev},\mathrm{eff}})$。

**（3）VoiceCraft 双向可见 token 重排（式 5-21，`E05-16`）**：给定原声学码本网格 $\mathbf{C} \in \mathbb{Z}^{T \times Q}$（总长 $T \ge 2$ 帧、$Q$ 层码本，单码本退化为长度 $T$ 的一维序列）与左闭右开待改区间 $[a, b)$（$0 \le a < b \le T$），将其切为左文 $\mathbf{L} = \mathbf{C}_{0:a}$（$a$ 帧）、待改段 $\mathbf{E} = \mathbf{C}_{a:b}$（$b-a$ 帧）与右文 $\mathbf{R} = \mathbf{C}_{b:T}$（$T-b$ 帧），并挪至序列末尾由纯因果 Transformer 自回归生成变长替换段 $\mathbf{E}_{\mathrm{new}} \in \mathbb{Z}^{T_{\mathrm{new}} \times Q}$：

$$
\tilde{\mathbf{C}}_{\mathrm{VC}} = \bigl[\,\mathbf{L},\; \langle\mathrm{MASK}\rangle,\; \mathbf{R},\; \langle\mathrm{MASK}\rangle,\; \mathbf{E}_{\mathrm{new}},\; \langle\mathrm{END}\rangle\,\bigr] \tag{5-21}
$$

其中单帧哨兵符号 $\langle\mathrm{MASK}\rangle$（代码默认 `-1`）标定挖空位与续写起点，$\langle\mathrm{END}\rangle$（代码默认 `-2`）标定替换段终止；生成后剥离哨兵即可将 $\mathbf{E}_{\mathrm{new}}$ 无损插回，重建总长为 $T - (b-a) + T_{\mathrm{new}}$。

</details>

<a id="sec-5-4-3"></a>
<a id="sec-5-4-4"></a>

<details data-pdf-mode="open-compact"><summary>进阶选读（§5.4.3）：计算机辅助发音评测（CAPT）、无切分 GOP-SF 与歌唱质量评价（式 5-22 ～ 5-24）</summary>

在 TTS 工业流水线里，`GOP-SF` 不仅服务于外语学习者的自动纠音，更常被部署为 **TTS 上线前的自动发音质检探针**——无需人工逐句抽听，也无需先做易出错的音素硬切分，即可自动抓出合成音频里的多音字错读、吞音漏字与尾音截断。发音评测在算法底层属于识别对齐诊断，与本章共同构成“人类纠音”与“TTS 多音字自动质检”的同一把标尺。经典强制对齐**发音优度（GOP）**依赖左闭右开先验切分帧窗 $[t_1, t_2)$（$0 \le t_1 < t_2 \le T$），在非空白音素词表 $\mathcal{V}$ 上计算目标音素 $p \in \mathcal{V}$ 相对帧内最优竞争音素 $q \in \mathcal{V}$ 的平均自然对数后验差（$\mathbf{x}_t$ 为第 $t$ 帧声学特征向量，得分单位 `nats`）。之所以得分恒 $\le 0$，是因为如果目标音素 $p$ 本身就是该帧概率最高者，差值恰好为 `0`（满分）；如果不如竞争音素，则得负分且落后越远扣分越多：

$$
\mathrm{GOP}_{\mathrm{FA}}(p;\, t_1, t_2) = \frac{1}{t_2 - t_1}\sum_{t=t_1}^{t_2-1}\left(\ln P(p \mid \mathbf{x}_t) - \max_{q \in \mathcal{V}} \ln P(q \mid \mathbf{x}_t)\right) \le 0 \tag{5-22}
$$

学习者语速起伏或发错音时，硬切分窗口极易偏离一两帧并导致 $\mathrm{GOP}_{\mathrm{FA}}$ 误杀正确发音。Cao 等人（IEEE TASLP 2025，`arXiv:2507.16838`）提出**无切分 CTC-GOP（`GOP-SF`）**：记整句 $T$ 帧声学特征序列为 $\mathbf{X} = (\mathbf{x}_0,\dots,\mathbf{x}_{T-1})$，目标音素序列 $\mathbf{y}$ 长度为 $U$，插入空白符后的扩展序列 $\mathbf{y}'$ 长度为 $S = 2U + 1$，状态索引 $s \in \{0,\dots,S-1\}$ 上的对数空间前向变量 $\alpha_t(s)$ 与后向变量 $\beta_t(s)$（单位 `nats`）递推直接回引[第 4 章 §4.1.1](04_asr-translation-speaker.md#sec-4-1-1)。由于 CTC 合法对齐路径在末帧 $T-1$ 要么停在末音素状态 $S-2$、要么停在末空白状态 $S-1$，全路径边际对数似然即为这两态的 $\mathrm{logsumexp}(a, b) = \ln(e^a + e^b)$（右侧另附前向–后向实现自检校验式：逐帧各态占据概率之和须恒等于 1，全式单位 `nats`）：

$$
\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) = \mathrm{logsumexp}\!\bigl(\alpha_{T-1}(S-1),\; \alpha_{T-1}(S-2)\bigr), \qquad \sum_{s=0}^{S-1}\exp\!\bigl(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y}\mid\mathbf{X})\bigr) = 1 \tag{5-23}
$$

`GOP-SF` 的核心直觉是**“整句替换完形填空 + 贝叶斯后验比取对数”**：把标准音素串 $\mathbf{y}$ 中要考的第 $u$ 个位置挖空，依次换成词表里的每一个候选音素 $q \in \mathcal{V}$ 得到替换句 $\mathbf{y}_{u \leftarrow q}$，再对每条替换句核算整段录音上所有合法对齐的总概率 $P_{\mathrm{CTC}}$；标准答案在全部替换方案中所占的后验比重为：

$$
P_{\mathrm{post}}(u;\, \mathbf{y}, \mathbf{X}) = \frac{P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})}{\sum_{q \in \mathcal{V}} P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})} \in (0, 1]
$$

其中分子为标准句全路径总概率、分母为全部替换句总概率之和。两边取自然对数 $\ln$，分母的对数求和正是数值稳定的 $\mathrm{logsumexp}$，由此得到无切分 `GOP-SF` 及最大竞争变体 `GOP-SF-max`：

$$
\begin{aligned}
\mathrm{GOP}_{\mathrm{SF}}(u;\, \mathbf{y}, \mathbf{X}) &= \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \mathrm{logsumexp}_{q \in \mathcal{V}}\!\left(\ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})\right) \le 0, \\
\mathrm{GOP}_{\mathrm{SF\text{-}max}}(u;\, \mathbf{y}, \mathbf{X}) &= \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \max_{q \in \mathcal{V}} \ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X}) \le 0
\end{aligned} \tag{5-24}
$$

在 `E05-17` 的 6 帧 `/k/ /ae/ /t/` 算例上（见下表与 **图 34**），当 `/k/` 拖长 1 帧使 `/ae/` 右移至左闭右开区间 `[3, 5)` 时，沿用陈旧窗 `[2, 4)` 的经典 $\mathrm{GOP}_{\mathrm{FA}}$ 在帧 2 错吃了 `/k/` 帧（`/ae/` 概率仅 `0.04` 对比 `/k/` `0.82`），平均得分暴跌至 **`-1.5102`** 触发误报；而无切分 $\mathrm{GOP}_{\mathrm{SF}}$ 自动覆盖所有合法对齐，漂移态稳守 **`-0.00994`**（干净态 `-0.01029`，真错音 `/e/` 骤跌至 `-4.7633`）：

| 帧号 $t$ | 干净组主峰 | 偏移组 `/k/` 概率 | 偏移组 `/ae/` 概率 | 偏移组 `/t/` 概率 | 陈旧窗 `[2, 4)` 命中诊断 |
|---:|:---:|---:|---:|---:|---|
| `0` | `/k/` (`0.86`) | `0.86` | `0.02` | `0.02` | 正常 `/k/` |
| `1` | `/k/` (`0.84`) | `0.84` | `0.02` | `0.02` | 正常 `/k/` |
| **`2`** | `/ae/` (`0.86`) | **`0.82`** | **`0.04`** | `0.02` | **旧窗错吃 `/k/` 帧（扣 `-3.02`）** |
| **`3`** | `/ae/` (`0.84`) | `0.02` | **`0.86`** | `0.02` | 命中真实 `/ae/`（扣 `0.00`） |
| `4` | `/t/` (`0.86`) | `0.02` | **`0.86`** | `0.02` | 真实 `/ae/` 右移到帧 4 |
| `5` | `/t/` (`0.82`) | `0.02` | `0.02` | `0.84` | 正常 `/t/` |

注意短录音若出现相邻同音替换不可达，须同步报告可达竞争数并按需并入删除路径（`include_deletion=True`）。在可解释诊断方向，`TextPA`（`2509.14187`）将声学统计转译为结构化文本交由 LLM 给出纠音建议；歌唱评估涵盖 `VocalCritic`（`2512.02523`）、`Sing-MD / VocalVerse`（`2512.06999`）与 30 年综述（`2601.12153`），实际产品仍应与基频 DSP 或 `GOP-SF` 证据耦合。

![图34 强制对齐 GOP-FA 与无切分 GOP-SF 在切分漂移下的对比](../figures/fig34_ch06_capt_gop_scoring.png)

**两步读懂图 34**：① 观察横向帧轴上的先验旧窗 `[2, 4)` 与实际漂移区间 `[3, 5)`，强制对齐 `GOP-FA` 因错框吃入 `/k/` 帧而骤降至 `-1.5102` 误判正确发音；② 全路径求和的无切分 `GOP-SF` 自动边缘化一切合法对齐路径，漂移态仍稳守 `-0.00994`，仅在真正错读为 `/e/` 时才给出 `-4.7633` 强惩罚。

</details>

> **本节失效边界**：属性解耦若缺对抗或互信息约束，跨性别或极端情绪迁移仍会串音色；多人播客超过 10～15 分钟易发角色漂移，需要长上下文或持续状态锚定；`GOP-SF` 逐槽替换重算 CTC 前向的复杂度随词表大小 $|\mathcal{V}|$ 线性增长，线上需配 Top-$K$ 竞争剪枝。

---

<a name="sec-5-5"></a>

## 5.5 失效模式总览、奖励接口（零 RL 推导）与练习（E05-01 ～ E05-18）

<a name="sec-5-5-1"></a>

### 5.5.1 向上游 RL 暴露的四维奖励接口与流匹配后训练衔接

监督训练只能逼近局部平均，现代旗舰（CosyVoice 3、IndexTTS 2.5、LongCat-AudioDiT2）普遍在预训练后接入奖励对齐。本章不展开强化学习策略梯度或 SDE 推导（全部算法推导归口[第 13 章 §13.2](13_audio-reinforcement-learning.md#sec-13-2)），仅界定 TTS 侧向上游暴露的四维归一化奖励接口 $R_{\mathrm{TTS}} = \sum_{j=1}^{4} w_j r_j$ 及其单指标刷分（reward hacking）风险：

| TTS 典型失效模式 | 暴露给第 13 章的归一化奖励信号 | 单指标过度优化引发的反例 |
|---|---|---|
| **漏字 / 吞音** | 可懂度 $r_{\mathrm{intel}} = \mathrm{clip}(1 - \mathrm{WER}, 0, 1)$ | 纯追低 WER 诱使模型放慢为机械播音腔，丢弃自然连读与情绪 |
| **音色漂移** | 音色保真 $r_{\mathrm{sim}} = \mathrm{clip}(\mathrm{SIM\text{-}o}, 0, 1)$ | 纯追高 `SIM-o` 死板复读参考音频底噪与固定平调 |
| **时长失控** | 时长贴合 $r_{\mathrm{dur}} = \exp(-2\lvert\ln(D_{\mathrm{gen}}/D_{\mathrm{ref}})\rvert)$（系数 `2` 为经验衰减斜率超参） | 机械锁死总时长吞掉换气停顿，长句显得急促窒息 |
| **复读 / 嗡鸣** | 稳定性 $r_{\mathrm{stab}} = \exp(-0.75\, N_{\mathrm{loop}})$（系数 `0.75` 为经验衰减斜率超参） | 过度惩罚重复会误伤叠词、绕口令与自然笑声 |

2026 年面向连续流匹配 TTS 的音频原生后训练沿两条互补路径消费上述奖励接口：**`FlowTTS-GRPO`** 沿第 13 章 §13.2.4 将确定性流匹配 ODE 转为等价随机 SDE 采样轨迹以计算组相对优势（确定性 ODE 每次走同一条路径，无法采出多样候选来对比优劣，因此须注入随机探索）；**`DiffusionNFT`**（亦被 `LongCat-AudioDiT2` 与 DMDR 少步蒸馏联动采用）则直接在前向流匹配速度目标上做正负奖励加权微调，避免反向 SDE 噪声调度损伤高频音质。无论采用哪条路线，都必须同步上报四项奖励的**最小值短板监控**：`E05-18` 复现显示，在重 WER 权重 `(0.90, 0.04, 0.03, 0.03)` 下，音色崩塌至 `0.35` 且语速拖慢 `1.65×` 的机械样本能骗到 **`0.9505`** 虚高总分（与短板裂口高达 `0.6005`），退化为纯 WER `(1, 0, 0, 0)` 时甚至直接反超健康语音。

<a name="sec-5-5-2"></a>

### 5.5.2 全章五组核心机制可证伪失效边界总表

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救方案 |
|---|---|---|---|
| **高帧率上下文续写 AR** | 洁净参考音配精确转写、长句离线 | `75 Hz` 下 5 s 参考音令提示占比超 `54%`，且底噪与错字原样泄漏 | 降帧至 `12.5 Hz`（Qwen3-TTS）或换全局音色前缀（Spark-TTS） |
| **OT-CFM + Sway Sampling** | 早期 $\tau \approx 0$ 分叉剧烈的并行合成 | 弯曲集中在末期或 $s < -1$ 时会放大截断误差甚至流时间倒退 | 改用二阶中点法 + 合法域 $s \in [-1, 0]$，或采用 2 步流蒸馏 |
| **无分类器引导（CFG）** | 条件存在模糊度、算力允许双前向 | $w_{\mathrm{cfg}} > 3.5$（`cfg_strength > 2.5`）时共振峰越界触发削波金属声 | 锁定 $w_{\mathrm{cfg}} \in [2.0, 3.0]$，改用 Dual-CFG 或去 CFG 蒸馏 |
| **前 TTS 卫生与 `g2pW`** | LLM 驱动的开放域实时语音播报 | 裸排版符诱发拼读与熵峰；无候选掩码 G2P 会输出非法音节 | 实施 `forbidden_tokens` 分流屏蔽 + NSW 规整 + 候选掩码与内联拼音 |
| **奖励对齐与 `GOP-SF`** | 后训练优化与发音自动质检 | 纯 WER 单目标触发机械腔反超；无剪枝 `GOP-SF` 耗时随词表线性增 | 绑定四维最小值护栏监控；`GOP-SF` 配 Top-$K$ 竞争音素剪枝 |

<a id="omni-mini-4"></a>

> **Omni-Mini 零 GPU 贯通站 4 / 9（Day 6 · 单流发声贯通）**：承接[第 4 章 · 站 3](04_asr-translation-speaker.md#omni-mini-3)，先在 [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html) 观察 OT-CFM 与 CFG 过冲，再运行 `python3 -m codes.chapters.ch06.chapter06_experiments --exercise E05-07` 与 `--mode student --check-student` 补全 `codes/chapters/ch06/student/stubs.py`；完成后前往[第 6 章 · 站 5](06_multistream-omni-architectures.md#omni-mini-5)。

> **本章如果只记住 3 件事 & 下一章阅读导航**
>
> 1. **自回归 vs 流匹配各有护栏**：自回归 TTS 天然流式、韵律灵动，但须靠降帧率（`12.5 Hz`）、步级熵监控与 RAS（式 `5-6`）防暴露偏差卡带；OT-CFM 靠直线速度场大幅减步，但多路交汇导致“条件直、边缘弯”，须用 Sway Sampling（式 `5-13`）加密早期并把 CFG 锁在 $w_{\mathrm{cfg}} \in [2.0, 3.0]$ 防削波。
> 2. **好声音同样靠“声学模型之外”**：线上事故过半来自前 TTS 排版符号与多音字，须用 `forbidden_tokens` 精确重归一（式 `5-17`）、NSW 规整与 `g2pW` 候选掩码（式 `5-18`）封堵；后训练优化须监控四维奖励最小值防纯 WER 刷出机械腔。
> 3. **下一章阅读导航（`Ch 5 → Ch 6` 听说合脑）**：至此你已同时打通“单流怎么听（第 4 章）”与“单流怎么说（第 5 章）”。下一章[第 6 章 · 多流自回归与统一全模态主干](06_multistream-omni-architectures.md)将把听、说、看装进同一个大脑——拆解多层码本延迟排布、单流词表竞争、Thinker–Talker 双脑解耦、3D TMRoPE 物理挂钟与 Gated DeltaNet 定长显存。

<a name="sec-5-5-3"></a>

### 5.5.3 核心练习（5 题留正文，13 题拓展折叠）

在仓库根目录推荐通过统一路由 `omni_lab.py` 运行单题分步追踪或全章复现（`0.3 s` 内完成全部 18 题确定性校验；小注：底层直接模块路径为 `.venv/bin/python -m codes.chapters.ch06.chapter06_experiments`）：

```bash
.venv/bin/python scripts/omni_lab.py run E05-01 --trace
.venv/bin/python scripts/omni_lab.py run ch05
.venv/bin/python -m codes.chapters.ch06.examples.generate_ch06_audio --check
```

<a id="e05-01"></a>

#### E05-01（核心 1 · 手算）：自回归步级香农熵指纹与重复感知采样 RAS

**先凭直觉猜**：正常朗读时词表峰值概率 `0.72`、卡带复读时峰值飙到 `0.96`、失焦跳词时峰值跌到 `0.14`——这三种状态里，哪一种香农熵接近 `0`，哪一种几乎顶到最大熵 $\ln 16$？

**题目**：在词表 $V = 16$ 的 12 步解码串 `[1,2,3,4,9,5,6,5,6,5,6,5]` 中，每步由单峰 $p_{\max}$ 与其余 15 格平摊 $(1-p_{\max})/15$ 构成：步 `0–3` 健康（$0.72$），步 `4` 失焦（$0.14$），步 `5–11` 二元环路（$0.96$）。（1）按式 (5-4) 手算 $\ln 16$、步 `0 / 4 / 8` 的熵及告警步号；（2）给定 8 词 logits `[1.2, 4.5, 2.8, 0.5, 0.1, -0.4, 2.2, 0.0]`（$T_{\mathrm{temp}}=1.0$）与历史尾部 `[3, 1, 1]`，按式 (5-6) 施加 $M_{\max}=2$ 硬屏蔽与 $\lambda_{\mathrm{rep}}=1.5$，求 token `1` 屏蔽前后的概率。

<details><summary>提示</summary>

单峰配均匀尾部的香农熵闭式为 $H = -p\ln p - (1-p)\ln\frac{1-p}{15}$（单位 `nats`）；历史尾部连续两次出现 `1` 直接触发硬屏蔽。

</details>
<details><summary>关键一步</summary>

$\ln 16 = \mathbf{2.7726\ \mathrm{nats}}$；三阶段步熵依次为步 0 **`1.3512`**、步 4 **`2.7339`**（触发熵峰告警 `[4]`）、步 8 **`0.2763`**（配合二元组复现触发循环告警 `[8, 9, 10, 11]`）。

</details>
<details><summary>最终答案</summary>

屏蔽前 $P(1) = e^{4.5} / 123.231 = \mathbf{0.7305}$；命中 $M_{\max}=2$ 硬屏蔽后 $\tilde{z}_1 = -\infty$，概率精确归零（**`0.0`**）。脚本顶层字段另附 $V=32$ 扩展校验。

</details>

<a id="e05-04"></a>

#### E05-04（核心 2 · 手算）：流式 TTS 首包延迟 TTFA 瀑布与口径校准

**先凭直觉猜**：同样要播一句 24 个词的回复，离线模型光等大模型把整句吐完就要 `800 ms`，而流式模型收到第 1 个词就开工——首包速度大约能快几倍（3 倍、5 倍，还是超过 10 倍）？

**题目**：按式 (5-7) 四段加法模型手算下列四套教学参数的 TTFA 及最快方案相对离线模型的倍率，并明确说明教学参数与官方实测口径的边界（官方口径：`Qwen3-TTS-12Hz 0.6B` 为 `93 + 4 = 97 ms`、`1.7B` 为 `97 + 4 = 101 ms`；`CosyVoice 2` 实测 `150 ms`）：

- **Qwen3-TTS-12Hz（教学参数）**：等 `1` 词（`40 tps`）、`1` 帧 × `48 ms` LM、`24 ms` 解码、`0 ms` OLA；
- **FireRedTTS-2**：等 `2` 词（`40 tps`）、`2 × 30 ms` LM、`22 ms` 解码、`8 ms` OLA；
- **CosyVoice 2/3**：等 `2` 词（`40 tps`）、`(5 + 3) × 7.5 ms` LM、`30 ms` 解码、`10 ms` OLA；
- **离线 NAR**：等全句 `24` 词（`30 tps`）加 `260 ms` ODE 积分。

<details><summary>提示</summary>

先折算文本等待：`1/40 s = 25 ms`、`2/40 s = 50 ms`、`24/30 s = 800 ms`；CosyVoice 须把 3 帧前瞻计入首包生成（共 `5 + 3 = 8` 帧）。

</details>
<details><summary>关键一步</summary>

三款流式管线教学拆解依次为 `25 + 48 + 24 + 0 = 97.0 ms`、`50 + 60 + 22 + 8 = 140.0 ms`、`50 + 60 + 30 + 10 = 150.0 ms`；其中 Qwen3-TTS 教学拆解仅演示加法项，官方 0.6B 实测实为 `93 ms` LM TTFP + `4 ms` 解码。

</details>
<details><summary>最终答案</summary>

离线 NAR 为 $800 + 260 = \mathbf{1{,}060.0\ \mathrm{ms}}$，相对 `97.0 ms` 起播慢 **`10.93×`**。

</details>

<a id="e05-05"></a>

#### E05-05（核心 3 · 手算）：掩码 OT-CFM 直线路径与语音填空梯度核验

**先凭直觉猜**：如果把掩码为 `0` 的参考音提示帧预测值疯狂乱改成 `-100.0`，掩码 OT-CFM 的训练损失会暴涨，还是纹丝不动？

**题目**：设 4 帧 2 维语音掩码 $\mathbf{m}_{\mathrm{bin}} = [0, 0, 1, 1]$、$\sigma_{\min} = 10^{-4}$。待生成帧 2 为 $\mathbf{x}_0 = [0.2, -0.6]^\top$、$\mathbf{x}_1 = [1.4, 0.8]^\top$、$\mathbf{v}_\theta = [1.0, 1.2]^\top$；帧 3 为 $\mathbf{x}_0 = [-0.3, 0.4]^\top$、$\mathbf{x}_1 = [-0.8, 1.1]^\top$、$\mathbf{v}_\theta = [-0.6, 0.8]^\top$。按式 (5-9)～(5-10) 计算：（1）帧 2 在 $\tau = 0.5$ 的插值 $\psi_{0.5}$ 与目标速度 $\mathbf{u}_2$；（2）掩码 MSE 损失及提示帧改为 `-100.0` 后的损失差；（3）活跃元 `(2, 0)` 解析梯度与有限差分误差。

<details><summary>提示</summary>

活跃元素总数 $\|\mathbf{m}_{\mathrm{bin}}\|_1 D = 2 \times 2 = 4$，求导系数为 $2 / 4 = 0.5$。

</details>
<details><summary>关键一步</summary>

帧 2 $\psi_{0.5} = \mathbf{[0.80001,\, 0.09997]^\top}$，$\mathbf{u}_2 = \mathbf{[1.20002,\, 1.39994]^\top}$；帧 3 $\mathbf{u}_3 = [-0.50003,\, 0.70004]^\top$。

</details>
<details><summary>最终答案</summary>

四元误差平方和 `0.099970` 除以 `4` 得掩码损失 **`0.024993`**；扰动提示帧后损失变化精确为 **`0.0`**；解析梯度 `-0.10001` 与有限差分误差仅 `3.24 × 10⁻¹²`。

</details>

<a id="e05-07"></a>

#### E05-07（核心 4 · 零 GPU 实验）：F5-TTS Sway Sampling（$s = -1.0$）密度与低 NFE 收益

**先凭直觉猜**：总步数 $N=8$ 一步不加，只是把时间节点从均匀分布改成“前密后疏”的 $1-\cos(\frac{\pi}{2}u)$，落入前 `30%` 早期拐弯区的节点数能多出几倍？

**题目**：对 $N = 8$ 步 ODE 对比均匀网格与式 (5-13) 的 Sway Sampling（$s = -1.0$，化简为 $1 - \cos(\frac{\pi}{2}u)$）：（1）手算首步 $\tau_1$ 及 7 个内部节点中落入早期窗 $\tau \in (0, 0.30)$ 的比例；（2）运行零 GPU 实验，核验宽分离四元音流场（种子 `202606`，32 起点）上 8 步 Euler 平均终点误差及降幅。

<details><summary>提示</summary>

解 $1 - \cos(\frac{\pi}{2}u) < 0.30$ 得 $u < 0.5064$，故 $u = 1/8 \dots 4/8$ 共 4 个内部节点落入早期窗口。

</details>
<details><summary>关键一步</summary>

首步由 `0.125` 压缩至 $1 - \cos(\pi/16) = \mathbf{0.01921}$；早期内部节点比例由 `2/7`（`28.57%`）翻倍至 `4/7`（**`57.14%`**）。

</details>
<details><summary>最终答案</summary>

8 步 Euler 平均终点误差由 `0.36503` 降至 `0.33934`，零额外 NFE 削减 **`7.04%`** 误差。

</details>

<a id="e05-08"></a>

#### E05-08（核心 5 · 零 GPU 实验）：CFG 引导强度扫描与 MegaTTS 3 多条件 Dual-CFG

**先凭直觉猜**：把无分类器引导强度 $w_{\mathrm{cfg}}$ 从 `1` 一路推高到 `8`，语音会越来越清晰，还是过了某个甜点之后反而失真反弹？

**题目**：（1）在含 `40%` 模糊度的 2D 共振峰流场上按式 (5-15) 运行零 GPU 实验扫描 $w_{\mathrm{cfg}} \in \{0, 1, 2, 3, 5, 8\}$，记录终点距离、能量比与削波占比；（2）手算 Dual-CFG：设无条件 `[0.2, -0.1]`、仅文本 `[1.0, -0.4]`、文本加音色 `[1.3, -0.9]`，取 $w_{\mathrm{txt}}=2.0, w_{\mathrm{spk}}=3.0$ 按式 (5-16) 求引导速度。

<details><summary>提示</summary>

第（2）问的音色增量须减去**仅文本速度** `[1.0, -0.4]`，再乘以 $w_{\mathrm{spk}} = 3.0$。

</details>
<details><summary>关键一步</summary>

单条件扫描呈典型 U 形：$w_{\mathrm{cfg}} = 0$ 距离 `2.6406`、$w_{\mathrm{cfg}} = 1$ 距离 `0.1933`、$w_{\mathrm{cfg}} = 2$ 最准 **`0.0179`**、$w_{\mathrm{cfg}} = 8$ 反弹至 **`0.4990`**（能量 `+2.58 dB`，削波 **`47.06%`**）。

</details>
<details><summary>最终答案</summary>

Dual-CFG 引导速度为 $[0.2,-0.1]^\top + 2.0[0.8,-0.3]^\top + 3.0[0.3,-0.5]^\top = \mathbf{[2.7,\, -2.2]^\top}$。

</details>

<details><summary>拓展练习：其余 13 道分阶实验与参考解答（E05-02、03、06、09 ～ 18）</summary>

<a id="e05-02"></a>

#### E05-02：交叉注意力单调性、漏词跳跃与结巴停滞探针

**题目**（零 GPU 实验）：在 $T_y = 12$ 帧、$L_{\mathrm{txt}} = 6$ token 的高斯注意力矩阵上按式 (5-5) 对比正常朗读、跳读与结巴三组样本，核算对角聚焦度、漏词索引、跳跃步与停滞步。

<details><summary>最终答案</summary>

正常朗读对角聚焦度 `0.9026`、漏词 `[]`；跳读检出漏词 `[2, 3]` 与跳变步 `[5]`；结巴检出停滞步 `[5, 6, 7, 8]`，对角聚焦度跌至 `0.7250`。

</details>

<a id="e05-03"></a>

#### E05-03：零样本上下文续写对比全局说话人前缀的开销算术

**题目**（手算）：设 $L_{\mathrm{txt},p}=15, L_{\mathrm{txt},y}=20, D_p=5.0\ \mathrm{s}, D_y=4.0\ \mathrm{s}$，按式 (5-1)～(5-3) 计算 `75 / 25 / 12.5 Hz` 的拼接总步数、提示占比及 `12.5 Hz` 下换用 $K_{\mathrm{spk}}=32$ 全局前缀的二次注意力节约率。

<details><summary>最终答案</summary>

三档拼接总步数依次为 `710`（提示占 `54.93%`）、`260`、`147`（较 `75 Hz` 缩减 `4.83×`）；换用 32-token 全局前缀缩至 `102` 步，二次注意力节约 `51.85%`。

</details>

<a id="e05-06"></a>

#### E05-06：弯曲 2D 共振峰流场上 Euler 对比中点法收敛阶与等 NFE 审计

**题目**（零 GPU 实验）：在四元音高斯混合边缘 OT-CFM 速度场（式 5-11 与 5-12）上对 $N \in \{8, 16, 32\}$ 步运行 Euler 与 RK2 中点法，核验实证收敛阶与 `NFE = 32` 等算力精度倍率。

<details><summary>最终答案</summary>

Euler RMSE 为 `0.135961 / 0.070153 / 0.035787`（阶 `0.971`）；中点法为 `0.005540 / 0.001456 / 0.000373`（阶 `1.965`）；同在 `NFE = 32` 下中点法精度领先 `12.66×`。

</details>

<a id="e05-09"></a>

#### E05-09：MaskGCT 余弦迭代解蔽调度对比线性调度

**题目**（手算）：对 $L = 100, R = 8$ 写出余弦调度 $M_r = \mathrm{round}(100\cos(\frac{\pi r}{16}))$ 与线性调度每轮剩余掩码数及每轮解蔽数，比较前两轮与后两轮释出比例。

<details><summary>最终答案</summary>

余弦剩余掩码 `[100, 98, 92, 83, 71, 56, 38, 20, 0]`，每轮解蔽 `[2, 6, 9, 12, 15, 18, 18, 20]`（前两轮 `8` 格 vs 后两轮 `38` 格）；线性调度为 `[12, 13, 13, 12, 12, 13, 13, 12]`。

</details>

<a id="e05-10"></a>

#### E05-10：前 TTS 文本卫生清洗器实战审计

**题目**（零 GPU 实验）：将含标题（`## 报价汇总`）、粗体（`**Qwen3-TTS**`）、版本号（`v2.5`）、百分比（`15.5%`）、双币种（`$1,250.50` 与 `¥98.5/千字`）、日期（`2026-12-07`）、Markdown 表格（`首包延迟 | 97 ms`）、裸 URL（`https://example.com/docs/tts`）及 3 行 Python 围栏代码块的 LLM 原始输出送入 `sanitize_pre_tts_text`，核算非口语视觉符号消除率与模式命中计数。

<details><summary>最终答案</summary>

原始 23 个不可发声视觉符号清零至 `0`（消除率 `100%`），精准命中 `1` 处代码块、`1` 条 URL、`1` 组日期、`2` 处货币、`1` 处百分比、`1` 处版本号与 `3` 行 Markdown 结构；口语前段为“报价汇总。截至 二零二六年十二月七日，Qwen3-TTS 第二点五版 降价 百分之十五点五…”。

</details>

<a id="e05-11"></a>

#### E05-11：解码期 `forbidden_tokens` 屏蔽与精确重归一化恒等式

**题目**（手算）：在 6 词 logits `[2.4, 1.8, 3.1, 1.5, 0.9, 1.2]`（后四项为禁用 Markdown 符，$T_{\mathrm{temp}}=1.0$）上按式 (5-17) 屏蔽并核验重归一化恒等式。

<details><summary>最终答案</summary>

禁用原总概率 $P_{\mathcal{F}} = 0.65532$，屏蔽后归零；`'你好'` 由 `0.22255` 跃升至 `0.64566`，与 $0.22255 / (1 - 0.65532)$ 偏差仅 `5.55 × 10⁻¹⁷`。

</details>

<a id="e05-12"></a>

#### E05-12：中文多音字语境消歧与 `g2pW` 候选掩码加权 Softmax

**题目**（手算）：（1）标出“银行行业并行执行重要重建任务，校长在漫长音乐会上感到快乐”全部 10 处多音字拼音；（2）在 6 类 logits `[-0.5, 1.4, 2.2, 0.3, 3.6, -1.0]` 上对比无约束 Softmax 与式 (5-18) 候选 `{1: 'xíng', 2: 'háng'}` 掩码预测。

<details><summary>最终答案</summary>

10 处依次为 `háng, háng, xíng, xíng, zhòng, chóng, zhǎng, cháng, yuè, lè`；无约束 Softmax 非法音节占 `74.85%` 误判为 `4`，`g2pW` 将非法概率归零并准确命中索引 `2`（`háng`，`69.00%`）。

</details>

<a id="e05-13"></a>

#### E05-13：混合内联拼音修补挽救未登录专有名词

**题目**（零 GPU 实验）：对 `"欢迎来到重[chóng]轻科技与长[zhǎng]林工作室。"` 运行内联拼音解析器，核验覆写计数与展示文本还原。

<details><summary>最终答案</summary>

精准触发 `2` 处覆写 `(重, chóng)` 与 `(长, zhǎng)`，剥离标记后展示文本无损还原为 `"欢迎来到重轻科技与长林工作室。"`。

</details>

<a id="e05-14"></a>

#### E05-14：NaturalSpeech 3 属性因子分解正交性探针

**题目**（零 GPU 实验）：在固定种子 `202606` 的 $N=128$ 样本上，按式 (5-19) 对比正交解耦表征与强耦合基线的归一化互相关范数及线性岭回归 $R^2$。

<details><summary>最终答案</summary>

耦合基线互相关范数 `0.3741`、平均 $R^2 = 0.7590$；解耦表征降至 `0.0827` 与 `0.0381`，跨属性线性泄漏削减 `94.98%`。

</details>

<a id="e05-15"></a>

#### E05-15：多人播客话轮重叠与跨轮基频协同调度

**题目**（手算）：S1 基准 `135.0 Hz`、S2 基准 `215.0 Hz`、$R_0 = 2.8\ \mathrm{words/s}$、$\alpha_{\mathrm{ent}} = 0.25$，四轮按 0-indexed（轮 0～3）依次为：轮 0 为 S1 主轮 8 词（$\gamma=1.0$）、轮 1 为 S2 2 词附和（$\gamma=1.25, \mathrm{FTO}=-700\ \mathrm{ms}$，在轮 0 结束前说完故不夺主话权）、轮 2 为 S2 主轮 7 词（$\gamma=1.05, +220\ \mathrm{ms}$）、轮 3 为 S1 6 词打断（$\gamma=1.10, -260\ \mathrm{ms}$）。按式 (5-20) 手算总时长、重叠占比与 0-indexed 第 2、3 轮有效基频。

<details><summary>最终答案</summary>

全段总长 `7,146.1 ms`，两处重叠共 `571.4 + 260.0 = 831.4 ms`（占 `11.63%`）；0-indexed 第 2 轮 S2 有效基频 `195.0 Hz`，第 3 轮 S1 有效基频 `150.0 Hz`。

</details>

<a id="e05-16"></a>

#### E05-16：VoiceCraft 语音编辑双向 token 重排无损回环

**题目**（手算与零 GPU 实验）：将 10 帧 4 码本网格的 `[3:5)`（2 帧）替换为 3 帧新语音，按式 (5-21) 写出重排序列长度、未编辑前缀长度与还原总长。

<details><summary>最终答案</summary>

重排为 `[L(3), MASK(1), R(5), MASK(1), E(2), END(1)]`，总长 `13` 帧、双侧前缀 `10` 帧（因果双向可见）；插回新 3 帧后总长 `11` 帧，左右未改区逐元素无损。

</details>

<a id="e05-17"></a>

#### E05-17：无切分 `GOP-SF` 对比强制对齐 GOP 抗边界偏移稳健性

**题目**（手算与零 GPU 实验）：在 6 帧 `/k/ /ae/ /t/` 算例上，对 `/k/` 拖长 1 帧的偏移组套用旧窗 `[2, 4)` 按式 (5-22) 手算 $\mathrm{GOP}_{\mathrm{FA}}$，并按式 (5-23)～(5-24) 核验 `GOP-SF` 在干净、错音与偏移三组的得分。

<details><summary>最终答案</summary>

偏移组经典 $\mathrm{GOP}_{\mathrm{FA}} = (\ln(0.04/0.82) + 0)/2 = \mathbf{-1.5102}$（误报）；前向–后向占据守恒偏差 `2.22 × 10⁻¹⁶`，`GOP-SF` 干净态 `-0.01029`、错音态 `-4.7633`（锁定 `/e/`）、偏移态稳守 **`-0.00994`**。

</details>

<a id="e05-18"></a>

#### E05-18：TTS 奖励接口反作弊核算与 `FlowTTS-GRPO` vs. `DiffusionNFT` 流匹配后训练辨析

**题目**（手算与机制辨析）：（1）按 §5.5.1 四维归一化接口，记时长比 $\rho = D_{\mathrm{gen}}/D_{\mathrm{ref}}$、复读次数为 `loop`，在均衡权重 `(0.45, 0.30, 0.15, 0.10)`、重 WER 权重 `(0.90, 0.04, 0.03, 0.03)` 与仅 WER `(1, 0, 0, 0)` 下，核算均衡语音（`WER 1.5% / SIM-o 0.78 / ρ=1.03 / loop=0`）、机械黑客样本（`0.5% / 0.35 / 1.65 / 0`）与复读样本（`22% / 0.76 / 1.40 / 3`）的综合分与黑客裂口；（2）结合第（1）问，在不展开 RL 策略公式的前提下，比较 `FlowTTS-GRPO`（确定性 ODE 转随机采样轨迹接黑盒组优势）与 `DiffusionNFT`（直接在流匹配速度目标上做正负奖励加权微调）在采样开销、高频音质保持与奖励护栏需求上的异同（算法推导见[第 13 章 §13.2.4](13_audio-reinforcement-learning.md#sec-13-2-4)）。

<details><summary>最终答案</summary>

（1）均衡权重下依次得 **`0.9186`、`0.7078`、`0.6661`**；重 WER 下依次得 `0.9760`、**`0.9505`**、`0.7509`，机械样本总分与最弱短板 `0.35` 裂口达 **`0.6005`**；退化为仅 WER 时机械样本以 `0.9950` 反超均衡语音 `0.9850`。（2）`FlowTTS-GRPO` 可直接消费任意不可微外部 ASR/SIM 裁判，但反向 SDE 注入噪声会增加多步采样开销并可能抹平高频纹理；`DiffusionNFT` 留在前向流匹配速度监督范式内，天然兼容少步蒸馏与高频保真，但对奖励信号排序质量更敏感；两者均须绑定四维最小值护栏以防单指标刷出机械腔。

</details>

</details>

---

## 延伸阅读与核心文献

1. **离散自回归与混合流式 TTS**：VALL-E / X / 2 (`arXiv:2301.02111`, `2303.03926`, `2406.05370`); XTTS-v2 (`arXiv:2406.04904`); Seed-TTS (`arXiv:2406.02430`); CosyVoice 1–3 (`arXiv:2407.05407`, `2412.10117`, `2505.17589`); Qwen3-TTS (`arXiv:2601.15621`); Spark-TTS (`arXiv:2503.01710`); IndexTTS 1–2.5 (`arXiv:2502.05512`, `2506.21619`, `2601.03888`); MiniMax-Speech (`arXiv:2505.07916`); Voxtral TTS (`arXiv:2603.25551`); Fish Audio S1/S2/Drama 3 (`arXiv:2411.01156`, `2603.08823`, `2610.18010`); StepAudio 3 Gen (`arXiv:2609.12945`); FireRedTTS-2 (`arXiv:2509.02020`); Kyutai DSM-TTS & Pocket TTS (`arXiv:2509.08753`, `2509.06926`); AFTER (`arXiv:2612.21839`).
2. **流匹配、引导、掩码扩散与轻量化**：OT-CFM (`arXiv:2210.02747`); CFG (`arXiv:2207.12598`); Voicebox (`arXiv:2306.15687`); Matcha-TTS (`arXiv:2309.03199`); E2-TTS (`arXiv:2406.18009`); DiTTo-TTS (`arXiv:2406.11427`); F5-TTS (`arXiv:2410.06885`); MegaTTS 3 (`arXiv:2502.18924`); ZipVoice (`arXiv:2506.13053`); SupertonicTTS (`arXiv:2503.23108`); SoundStorm (`arXiv:2305.09636`); MaskGCT (`arXiv:2409.00750`); Chatterbox-Flash (`arXiv:2605.30748`); StyleTTS 2 & iSTFTNet (`arXiv:2306.07691`, `2203.02395`); VibeVoice (`arXiv:2508.19205`); VoxCPM2 (`arXiv:2606.06928`).
3. **前 TTS 文本卫生与多音字消歧**：Ready to Speak (`arXiv:2609.01246`); MiniCPM-o 4.5 (`arXiv:2604.27393`); PolyNorm (`arXiv:2511.03080`); GPT-TN (`arXiv:2309.13426`); CPPF (`arXiv:2309.07413`); g2pW (`arXiv:2203.10430`).
4. **解耦控制、声音编辑、发音评测与基准**：NaturalSpeech 2/3 (`arXiv:2304.09116`, `2403.03100`); Vevo / Vevo2 (`arXiv:2502.07243`, `2508.16332`); FreeVC (`arXiv:2210.15418`); kNN-VC (`arXiv:2305.18975`); OpenVoice (`arXiv:2312.01479`); Seed-VC (`arXiv:2411.09943`); VoiceCraft (`arXiv:2403.16973`); FluentEditor 1–2 (`arXiv:2309.11725`, `2410.03719`); SSR-Speech (`arXiv:2409.07556`); Step-Audio-EditX (`arXiv:2511.03601`); GOP-SF (`arXiv:2507.16838`); TextPA (`arXiv:2509.14187`); VocalCritic (`arXiv:2512.02523`); Sing-MD / VocalVerse (`arXiv:2512.06999`); Singing Survey (`arXiv:2601.12153`); EmergentTTS-Eval (`arXiv:2505.23009`); TTSDS2 (`arXiv:2506.19441`); InstructTTSEval (`arXiv:2506.16381`); DiffRO (`arXiv:2507.05911`).
