# 第 5 章 · 语音合成、零样本克隆、流匹配与对话式发声

🌐 **简体中文** ｜ [English](../chapters_en/05_tts-speech-generation.md)

如果说第 4 章解决的是“让模型把声音准确听懂并转成结构化文本”，那么本章面对的则是完全相反却同样棘手的逆问题：**一对多映射（One-to-Many Mapping）**。同一句“你真厉害”，既可以由低沉男声以讽刺语调缓慢说出，也可以由清亮女声带着笑意飞快吐出，背后对应的梅尔频谱与基频曲线截然不同。

传统级联语音合成把问题切碎为文本规整、字素转音素、声学模型、时长预测与声码器五个孤立模块，误差逐级放大且丢弃上下文语用。进入大语言模型时代后，现代零样本语音合成收敛为三大技术主线：以离散语音 token 为核心的**自回归与混合流式架构**、以最优传输条件流匹配为核心的**非自回归并行合成**，以及面向超长播客与极简端到端渲染的**连续无 Tokenizer 与离散扩散前沿**（后者完整理论归口第 17 章）。

本章围绕“能听清、像本人、够自然、低延迟、不出错”五项核心指标，依次拆解自回归与混合流式 TTS（§5.1）、非自回归流匹配与掩码生成（§5.2）、生产管线中最易被忽视的前 TTS 文本卫生层与多音字消歧（§5.3）、副语言情感控制、多人对话合成、声音编辑与发音评测（§5.4），并在 §5.5 系统收束失效模式与面向第 12～13 章的奖励信号接口。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 2b（Gate 2b）**，紧接第 4 章“单流怎么听”展开逆向的“单流怎么说”——读者仅需完成[第 0 章](00_math-foundations.md)信号与注意力基础、[第 3 章](03_neural-codecs-tokenizers.md)的 RVQ/FSQ 语音编解码，以及[第 4 章 §4.1–§4.2](04_asr-translation-speaker.md#sec-4-1) 的 CTC 对齐与 `Post-ASR ITN`（与本章 `§5.3 Pre-TTS G2P` 构成严丝合缝的互逆文本接口），**无需任何多流全模态先修**。同时，**本章 `§5.2` 是全书一维最优传输条件流匹配（`OT-CFM`）与无分类器引导（`CFG`）的首次唯一主责推导（SSOT）**，为第 6 章多流声学头与后续连续生成章节奠定生成数学底座。
>
> - 🌱 **首遍主干必读**：§5.1.1–§5.1.4（离散自回归 TTS 熵坍缩与 CosyVoice 2/3 流式 TTFA）、§5.2.1–§5.2.4（**1D OT-CFM 常微分方程生成、Sway 调度与 CFG 过冲试听**，配套 **[Lab 3：OT-CFM 流匹配互动实验室](../assets/readme/lab/lab03_flow_matching_ode.html)**）、§5.3（前 TTS 文本卫生层与多音字 G2P）、§5.5（失效模式与奖励信号接口）。
> - 🔬 **二遍进阶与谱系选读**：§5.4 多人播客 / VC 编辑 / `[★★ 进阶选读]` CAPT（§5.4.4）及各节折叠模型清单 + [HB-02 ASR、TTS 与全模态模型源码手册](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)。
>
> 所有纯 NumPy 零 GPU 验证实验保持冻结包路径 [`chapter06_experiments.py`](../codes/chapters/ch06/chapter06_experiments.py)（同时接受新题号 `E05-01..E05-18` 与历史别名 `E06-01..E06-18`），两套统一增益试听音频位于 [`codes/chapters/ch06/audio/`](../codes/chapters/ch06/audio/MANIFEST.json)。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 自回归离散语音合成、重复感知采样 RAS 与双流分块首包延迟（[§5.1](#sec-5-1)） | 式 (5-1) ～ 式 (5-8) | 图 30、图 107 | [`E05-01`](#e05-01) ～ [`E05-04`](#e05-04) |
| 非自回归 OT-CFM 流匹配、Sway 调度、CFG 与掩码生成（[§5.2](#sec-5-2)） | 式 (5-9) ～ 式 (5-16) | 图 92、图 147、图 31 ～ 图 33 | [`E05-05`](#e05-05) ～ [`E05-09`](#e05-09) |
| 前 TTS 文本归一化、多音字 G2P 消歧与禁用 token 屏蔽（[§5.3](#sec-5-3)） | 式 (5-17) ～ 式 (5-18) | 图 108 | [`E05-10`](#e05-10) ～ [`E05-13`](#e05-13) |
| 副语言情感控制、多人播客合成与无切分发音评测 GOP-SF（[§5.4](#sec-5-4)） | 式 (5-19) ～ 式 (5-24) | 图 109、图 34 | [`E05-14`](#e05-14) ～ [`E05-18`](#e05-18) |

---

<a name="sec-5-1"></a>

## 5.1 自回归语音合成与混合流式架构：VALL-E、CosyVoice 2/3、Qwen3-TTS 与 Spark-TTS

#### 入门直觉：给一段文字配音必须回答的 4 个问题

先别急着背几十个模型名字。假如你从零设计一款零样本配音系统，只要把用户发来的一句 `"今天天气真好"` 变成像真人的音频，你必须依次回答 4 个具体问题：

1. **怎么念准字词、不念乱码？** 大语言模型写出的 `**重点**`、`$1.5k` 与多音字 `"银行行长"` 必须先经过文本卫生清洗与读音消歧（`§5.3`）。
2. **怎么只听 3 秒参考音就“像本人”？** 要么把参考音拼在开头让模型续写（上下文续写），要么提炼成定长全局音色向量或掩码填空参考（`§5.1.3`、`§5.2.3`）。
3. **怎么把离散文字变成连续声波？** 工程界演化出两种截然不同的“画法”——**自回归逐帧续写**（像真人边念边听自己上一秒的声音，灵活且天然流式）与 **非自回归流匹配**（像把随机雾气沿直线一步步拉成完整声谱）。
4. **怎么避免复读卡带或金属爆音？** 自回归要防重复死循环（`§5.1.3`），流匹配要控引导强度避免共振峰过冲（`§5.2.3`）。

> **30 秒热身手算：把一条“噪声 $\to$ 语音”直线流算明白**
>
> 先用一维元音特征试算 **OT-CFM 直线流匹配**。取初始噪声 $x_0=-1.0$、目标特征 $x_1=+3.0$，流时间 $\tau$ 从 $0$ 走到 $1$。线性插值给出 $x_\tau=(1-\tau)x_0+\tau x_1=-1.0+4.0\tau$，速度为 $u=x_1-x_0=3.0-(-1.0)=\mathbf{+4.0}$。半程 $x_{0.5}=-1.0+0.5\times4.0=\mathbf{+1.0}$，再走半步抵达 $+3.0$。这是已知两端时的训练路径。推理时终点未知，要用模型估计速度。

有了这套直觉后，只需扫一眼下方 **4 象限轻量坐标卡**（每象限仅留 2–3 个标杆锚点，完整模型清单见后文各节与 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)）与最小操作指标盒，即可轻松定位全章内容：

| 架构象限 | 生成机制 | 标杆锚点（2–3 个） | 核心优势与本节归口 |
|---|---|---|---|
| **象限 Ⅰ：离散 AR / 混合流式** | 因果 AR 预测离散 token，后接编解码器或流匹配模块 | VALL-E、CosyVoice 3、Qwen3-TTS | 检查生成顺序、首包大小与前瞻（**§5.1**） |
| **象限 Ⅱ：掩码离散扩散** | 离散 token + 并行余弦解蔽或块扩散 | SoundStorm、MaskGCT、Chatterbox-Flash | 多位置并行更新，流式能力取决于分块设计（§5.2、**第 17 章**） |
| **象限 Ⅲ：连续流匹配 / DiT** | 连续梅尔谱或潜变量 + 条件速度场 | Matcha-TTS、F5-TTS、ZipVoice | 并行合成，须给定或估计输出长度（**§5.2**） |
| **象限 Ⅳ：无 Tokenizer 连续 AR** | 连续潜帧 + 因果 AR（单步流头/扩散） | MELLE、VibeVoice、VoxCPM2 | 打破量化上限、超长播客（**第 17 章**） |

> **最小操作指标盒（TTS 评测四组速查，详表与陷阱见第 15 章）**
>
> 1. **可懂度 `WER` / `CER`（%，$\downarrow$）**：用固定参考 ASR（英 `Whisper-large-v3`、中 `Paraformer-zh`）回译合成语音算错率，跨模型对比须锁定同一裁判与归一化。
> 2. **音色相似度 `SIM-o` 与 `SIM-r`（原始余弦 $[-1,1]$，$\uparrow$）**。用同一 `WavLM-large` 编码器提取嵌入。`SIM-o` 对照原始参考音，`SIM-r` 对照编解码重建音，共同失真可能抬高后者。
> 3. **自然度代理 `UTMOS`（$\uparrow$）与 `TTSDS2`（$\uparrow$）**：前者粗筛、后者以 2-Wasserstein 分布距离对齐真人听测（`2506.19441`），二者均不可替代盲听 MOS/CMOS。
> 4. **首包延迟 `TTFA`（$\mathrm{ms}$，$\downarrow$）与实时率 `RTF`（$\downarrow$）**：收到首段文本至吐出首帧可播波形的耗时；`RTF < 1` 为快于实时，须按新增音频时长归一化。

<a name="sec-5-1-1"></a>

### 5.1.1 物理与信息论直觉：为何自回归语言模型天然擅长韵律，却容易“卡带”和“漏字”？

把语音合成看作一场即兴朗诵。非自回归模型像事先画好完整五线谱再一次涂色，拍子绝对整齐却容易显得刻板；自回归语音语言模型则像真人一边念一边听自己刚发出的声音，自然地决定在哪里停顿换气、哪里拖长重读、何时带出轻笑。

这种自由度背后的信息论代价叫**暴露偏差（Exposure Bias）**。训练时模型每一步看到的都是教师强制的完美历史语音 token；推理时模型必须消费自己上一步采样出来的 token。由于高帧率编解码器（如 $75\ \mathrm{Hz}$）中相邻帧高度冗余，一旦声学历史里出现微小抖动，注意力光标就可能产生两种互补灾难：要么原地打转陷入低熵死循环（“卡带/复读”），要么高熵失焦直接跨过中间字词（“漏字/跳词”）。

<a name="sec-5-1-2"></a>

### 5.1.2 零样本克隆与两条自回归主干路线：纯 Codec AR vs. 混合 AR + 因果流匹配

自 Microsoft 提出 **VALL-E**（`arXiv:2301.02111`）与跨语种先驱 **VALL-E X**（`arXiv:2303.03926`），以及早期开源多语克隆里程碑 **XTTS-v2**（Casanova et al.，`arXiv:2406.04904`，IndexTTS 前身；代码 MPL-2.0）并附 **CPML 非商用权重 `L24`** 以来，现代自回归 TTS 围绕**零样本声音克隆**分化出两条清晰路线：

- **纯离散编解码自回归（Pure Codec AR）**：文本 token 经大语言模型直接预测离散音频 token，再由因果声码解码器还原波形，跳过迭代流匹配，天然适配低延迟流式与标准 LLM 推理栈。完整模型谱系、权重许可与代码入口见下方折叠扩展表及 [HB-02 ASR、TTS 与全模态模型源码手册](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)。

<details>
<summary>📚 扩展阅读：纯离散编解码自回归（Pure Codec AR）代表模型谱系与许可细目（点击展开）</summary>

- **纯离散编解码自回归（Pure Codec AR）**：文本 token 经大语言模型直接预测离散音频 token，再由因果声码解码器还原波形，跳过迭代流匹配，天然适配低延迟流式与标准 LLM 推理栈。代表体系涵盖 **Llasa**（`2502.04128`）、**Orpheus-TTS**、**Fish Audio S1 / S2 / Drama 3**（`2411.01156`、`2603.08823`、`2610.18010`，双层离散自回归）、**Kyutai DSM-TTS**（`arXiv:2509.08753`，延迟多流配 Mimi 编解码）、**StepAudio 3 Gen**（`arXiv:2609.12945`，离散 RVQ 自回归）以及 **Higgs Audio v2 / v3**（Boson AI 5.8B DualFFN 与 ~4B 8-RVQ 路线），各模型帧率、评测分与许可细目见下方路线 A 表。端侧轻量路线则有 **Zyphra Zonos-v0.1**（1.6B Transformer/Mamba，Apache-2.0，须隔离 GPLv3 `espeak-ng`）与 **NeuTTS**（0.5B Qwen2 配 `50 Hz FSQ` `NeuCodec`），其 `Air` 为 Apache-2.0，而 `Nano/2E` 受 `<$5M` 营收条款 `L22` 约束。

</details>
- **混合两阶段（Hybrid AR + 因果流匹配 / 声学解码）**：第一阶段由 AR LLM 只预测高语义密度、低冗余的离散语义 token；第二阶段由条件流匹配（OT-CFM）或流式声学模块结合参考声学提示渲染梅尔谱与波形，兼顾长句稳健度与高音色保真。除 CosyVoice、IndexTTS 与 MiniMax 外，Mistral 开源的 **Voxtral-4B-TTS**（`arXiv:2603.25551`）同样采用 AR 语义 + 流匹配声学，因 EARS/IndicVoices-R 数据血统限制，其开源权重仅限非商用（细目见下方路线 B 表，商用须改用 `Voxtral Mini TTS 3` API）。

下表按“纯离散 Codec AR（跳过迭代流匹配）”与“混合流式 AR + 因果流匹配”两代路线拆分汇总代表体系，便于按场景选型（完整扩展谱系见 `HB-02` / `HB-06`）：

> **许可代码速查提示**：本章模型表与正文出现的 `L03`（分变体研究限权）、`L05`（NC 训练语料继承限制）、`L10`（营收阈值/商业自定义条款）、`L16`（自定义商业/AUP 限制）、`L22`（端侧轻量化 TTS 权重分化，如 Open RAIL-M / 社区许可 / 营收上限）、`L23`（GPL-3.0 强传染 Copyleft）、`L24`（CPML / OneWay NC 非商用权重与非商用数据分片传染；缺失显式根目录许可证归属 `L14`）均对应[第 1 章 §1.4.5 四层开源许可速查卡](01_problem-definition.md#sec-1-4-5)；选型商用前请以该卡核对代码、权重与训练语料三层边界。

**路线 A：纯离散编解码自回归（单主干直出，原生适配 LLM 推理栈）**

| 代表模型（许可） | 语音 token / 帧率 | 声学还原与可控亮点 | 首包 / 吞吐口径 |
|---|---|---|---|
| **VALL-E / X / 2**（闭源） | EnCodec 8-RVQ，$75\ \mathrm{Hz}$ | 开创 3 s 续写与跨语克隆；v2 引入重复感知采样 | 离线全句生成 |
| **Qwen3-TTS-12Hz**（**Apache-2.0**） | 1 语义 + 15 RVQ，**$12.5\ \mathrm{Hz}$** | 双轨 AR + 轻量因果卷积解码器 | [表 2](https://arxiv.org/html/2601.15621v1) 单并发首包，0.6B 为 97 ms，1.7B 为 101 ms |
| **Spark-TTS**（NC-SA `L05`） | BiCodec 语义 + 32 全局音色 token | 单流 Qwen2.5-0.5B 直解，免参考音频转写 | 单主干流式友好 |
| **Kyutai DSM / Pocket**（**CC-BY-4.0**） | Mimi $12.5\ \mathrm{Hz}$ / 连续 CALM | DSM 长句 EN `1.72%`；Pocket 100M 纯 CPU 6× 实时 | Pocket CPU 首包 **$200\ \mathrm{ms}$** |
| **Fish Audio S2 / Drama 3**（`L10`） | GFSQ / 多层离散码本 | 纯 LLM 双层 AR，多语强健与多角色戏剧表现力 | 适配标准 LLM 流式引擎 |
| **StepAudio 3 Gen** / **Higgs v2–v3** | 离散 RVQ（Higgs 25 Hz，`L16`） | StepAudio 中文拟人 `1755.3 Elo`；Higgs 100+ 语种 | SGLang-Omni `< 268 ms` |

**路线 B：混合流式（AR 语义主干 + 因果流匹配 / 声学解码）**

| 代表模型（许可） | 语义帧率与声学还原 | 克隆与可控核心亮点 | 首包 / 吞吐口径 |
|---|---|---|---|
| **CosyVoice 2 / 3**（**Apache-2.0**） | [第 2 代](https://arxiv.org/html/2412.10117v1)和[第 3 代](https://arxiv.org/html/2505.17589v2)均以 $25\ \mathrm{Hz}$ 生成语音 token | 分块流匹配合成，上下文续写。奖励对齐见 §13.2 | `E05-04` 的首包教学预算为 $150\ \mathrm{ms}$ |
| **FireRedTTS-2**（**Apache-2.0**） | $12.5\ \mathrm{Hz}$ 文本–语音交错双 Transformer | 长对话播客上下文与跨轮音色稳定保持 | 首包延迟约 **$140\ \mathrm{ms}$** |
| **IndexTTS / 2 / 2.5**（`L10`） | $25\ \mathrm{Hz}$ AR T2S（文本到语义）+ Zipformer S2M（语义到梅尔谱，v2.5） | 显式配音时长控制 + 音色/情感双参考解耦 | v2.5 RTF 较 v2 提速 $2.28\times$ |
| **Voxtral-4B-TTS**（**CC-BY-NC `L03`**） | AR 语义流 + 流匹配声学 | UTMOS `4.11`、高自然度克隆（WER 见表 5A，商用改用 API） | 商业 API 35 语 ~90 ms |
| **MiniMax Speech 2.5 / 2.6**（API） | 可学习说话人编码器 + Flow-VAE | 免参考音频转写零样本克隆、40+ 语种 Fluent LoRA | 商用流式 **$< 250\ \mathrm{ms}$** |

> **商业云端 TTS 2026-12 锚点（详见 `2026-12.json`）**：**MiniMax Speech 2.5 / 2.6** 按 `$60/$100` 每百万字计费，且需澄清论文 `2505.07916` 中的“免转写”仅指参考音频免文本标注而非输入文本免写。**Google Gemini 3.8 Flash / Flash-Lite TTS** 覆盖 130 / 101 语种，2026 年底前定价 `$9` / `$6` 每百万输出音频 token，全面取代旧版 2.5 Flash Preview TTS；**ElevenLabs Eleven v4 / v4 Turbo** 支持 90+ 语种与 10,000 字上下文，`v4 Turbo` 约 $100\ \mathrm{ms}$ TTFA；API 定价 `v4` `$0.08`、`v4 Turbo` `$0.04` 每千字（ElevenLabs API Pricing，2026-12 核验）。

<a name="sec-5-1-3"></a>

### 5.1.3 零跳步数学推导：提示拼接开销、熵坍缩与熵峰检测、及流式 TTFA 预算

我们从数学上定量刻画自回归 TTS 的三项核心工程机制，并在退化极限下自检，所有数值均与实验 `E05-01`～`E05-04` 严格一致。

#### 1. 零样本上下文续写 vs. 全局说话人前缀的序列成本

设参考文本含 $L_{\mathrm{txt},p}$ 个 token、目标文本含 $L_{\mathrm{txt},y}$ 个 token，参考音频时长 $D_p$、目标合成时长 $D_y$，声学分词帧率为 $f_r$，多码本总层数为 $Q$。

在**上下文声学续写（In-Context Prompt Continuation）**范式下，零样本克隆的机理其实非常直观——把参考文本与目标文本拼成一句长稿，再把 3 秒参考声学码拼在前面，让 Transformer 当作“同一个人接着往下念”做自回归续写：

```text
[文本前缀: "你好世界" + "今天天气真好"] + [参考声学码: a_p1, a_p2, ..., a_p37] ──▶ 模型顺势续写 [目标声学码: a_1, a_2, ...]
```

看懂这条拼接条就同时懂了两件事：（1）为何零微调就能复刻音色；（2）为何会发生**提示泄漏**——若参考文本写错字，或参考音频尾端留有 0.5 秒咖啡馆底噪，自注意力会把底噪与错字原样延续进目标语音！其联合条件概率写作：

$$P_{\theta}\!\left(\mathbf{a}_{1:T_y} \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}\right) = \prod_{t=1}^{T_y} P_{\theta}\!\left(a_t \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}, \mathbf{a}_{<t}\right), \qquad T_p = \mathrm{round}(D_p f_r),\; T_y = \mathrm{round}(D_y f_r) \tag{5-1}$$

时间主干总序列步数与提示前缀占比分别为：

$$S_{\mathrm{concat}} = L_{\mathrm{txt},p} + L_{\mathrm{txt},y} + T_p + T_y, \qquad r_{\mathrm{prompt}} = \frac{L_{\mathrm{txt},p} + T_p}{S_{\mathrm{concat}}} \tag{5-2}$$

若改用**全局固定说话人前缀**，例如 Spark-TTS 的 $K_{\mathrm{spk}} = 32$ 个全局 token 或 MiniMax 的可学习说话人嵌入，则无须拼入参考文本与逐帧声学提示。此时总步数缩减为 $S_{\mathrm{global}} = K_{\mathrm{spk}} + L_{\mathrm{txt},y} + T_y$，自回归主干二次注意力开销的理论节约为：

$$\eta_{\mathrm{quad}} = 1 - \left(\frac{S_{\mathrm{global}}}{S_{\mathrm{concat}}}\right)^2 \tag{5-3}$$

**极小手算与实验核验（`E05-03`）**：取 $L_{\mathrm{txt},p} = 15,\ L_{\mathrm{txt},y} = 20,\ D_p = 5.0\ \mathrm{s},\ D_y = 4.0\ \mathrm{s}$，逐项核算：

- 若沿用 $75\ \mathrm{Hz}$ EnCodec，$5\ \mathrm{s}$ 提示即占 $T_p = 375$ 帧，总步数高达 $S_{\mathrm{concat}} = 15 + 20 + 375 + 300 = \mathbf{710}$ 步，提示占比 $r_{\mathrm{prompt}} = \mathbf{54.93\%}$；
- 帧率降至 $25\ \mathrm{Hz}$ 后，总步数跌至 $260$ 步；
- 降至 $12.5\ \mathrm{Hz}$（Qwen3-TTS-12Hz / FireRedTTS-2）后，$T_p = 62,\ T_y = 50$，总步数仅 $\mathbf{147}$ 步，较 $75\ \mathrm{Hz}$ 缩短 $\mathbf{4.83\times}$；
- 替换为 $K_{\mathrm{spk}} = 32$ 全局前缀后，$S_{\mathrm{global}} = 32 + 20 + 50 = \mathbf{102}$ 步，二次注意力再省 $\eta_{\mathrm{quad}} = 1 - (102/147)^2 = \mathbf{51.85\%}$。

**退化极限自检**：当目标合成很长（$T_y \gg T_p$）时，$r_{\mathrm{prompt}} \to 0$，提示开销被摊薄；但在实时对话短回复（$D_y \approx 1\sim 3\ \mathrm{s}$）场景下，高帧率上下文续写会把超过一半的 Prefill 算力浪费在重复编码参考音色上。

#### 2. 步级香农熵诊断、注意力单调性探针与重复感知采样

记自回归声学解码器在第 $t$ 步输出的离散 token 概率分布为 $\mathbf{p}_t \in \Delta^{V-1}$，其步级香农熵与归一化熵定义为：

$$H_t = -\sum_{k=1}^{V} p_{t,k}\ln p_{t,k} \in [0, \ln V], \qquad \tilde{H}_t = \frac{H_t}{\ln V} \in [0, 1] \tag{5-4}$$

在退化极限下，当分布坍缩为单点独热分布时 $H_t = \tilde{H}_t = 0$（高度锁死或陷入复读）；当分布退化为全词表均匀分布 $p_{t,k} = 1/V$ 时 $H_t = \ln V,\ \tilde{H}_t = 1$（完全失焦）。

结合每步发射的 token 序列 $a_{1:T_y}$ 与交叉注意力矩阵 $\mathbf{A} \in \mathbb{R}^{T_y \times L_{\mathrm{txt}}}$（每行归一化求和为 $1$），定义文本期望光标位置 $\mu_t$ 与光标速度 $\Delta\mu_t$：

$$\mu_t = \sum_{i=0}^{L_{\mathrm{txt}}-1} i \cdot A_{t,i}, \qquad \Delta\mu_t = \mu_t - \mu_{t-1} \quad (t \ge 1) \tag{5-5}$$

为量化整体对齐紧贴主对角线的程度，令归一化坐标为 $\hat{t} = t / (T_y - 1)$ 与 $\hat{i} = i / (L_{\mathrm{txt}} - 1)$，配合高斯引导带宽 $\sigma_{\mathrm{diag}} = 0.18$，定义**对角聚焦度** $F_{\mathrm{diag}} = \frac{1}{T_y}\sum_{t=0}^{T_y-1}\sum_{i=0}^{L_{\mathrm{txt}}-1} A_{t,i}\exp\!\bigl(-(\hat{t}-\hat{i})^2 / (2\sigma_{\mathrm{diag}}^2)\bigr) \in (0, 1]$，越接近 $1$ 表示单调对齐越紧密。

据此可把自回归 TTS 的两类经典听觉故障严格量化为可实时监控的线上告警信号：

- **对齐漂移与漏字（Entropy Spike + Forward Jump）**：当某步概率平坦化（$\tilde{H}_t \ge \eta_{\mathrm{high}}$）且光标发生大跨步跃迁（$\Delta\mu_t > \Delta_{\mathrm{skip}}$）时，中间文本列最大注意力覆盖 $\max_t A_{t,i} < \eta_{\mathrm{cov}}$，对应字词在波形中彻底消失。
- **复读死循环（Entropy Collapse + $n$-gram Loop）**：当模型锁定在极低熵局部环路（连续多步 $\tilde{H}_t \le \eta_{\mathrm{low}}$），同时滑窗内重复出现相同 $n$-gram 语音 token 且光标停滞（$|\Delta\mu_t| \le \Delta_{\mathrm{stall}}$）时，输出退化为无限结巴或嗡鸣。

针对复读死循环，**重复感知采样**（VALL-E 2 思路）在采样前对最近滑窗 $\mathcal{W}_t$ 内已出现 token 施加线性频次惩罚，并对达到连续重复上限 $M_{\max}$ 的尾部 token 施加硬屏蔽：

$$\tilde{z}_{t,k} = \begin{cases} -\infty, & \text{if } a_{t-M_{\max}:t-1} = (k,\dots,k), \\ z_{t,k} - \lambda_{\mathrm{rep}}\,\mathrm{count}_{\mathcal{W}_t}(k), & \text{otherwise}, \end{cases} \qquad \tilde{p}_{t,k} = \frac{\exp(\tilde{z}_{t,k}/T_{\mathrm{temp}})}{\sum_{j} \exp(\tilde{z}_{t,j}/T_{\mathrm{temp}})} \tag{5-6}$$

**失效边界**：若在 $75\ \mathrm{Hz}$ 等高帧率编解码器上将惩罚 $\lambda_{\mathrm{rep}}$ 设得过高或取 $M_{\max}=1$，原本需要连续多帧保持稳态频谱的长元音、歌唱拖音与自然笑声会被强行打断为爆裂杂音。

在实验 `E05-01`（$V=16,\ \ln 16 = 2.7726\ \mathrm{nats}$，脚本另附 $V=32$ 扩展校验）中，健康解码步熵为 $1.3512\ \mathrm{nats}$；第 4 步对齐松动时熵骤飙至 $\mathbf{2.7339\ \mathrm{nats}}$ 触发尖峰告警；第 $8\sim 11$ 步陷入二元环路时熵骤降至 $\mathbf{0.2763\ \mathrm{nats}}$。施加式 (5-6) 后，连续重复两次的 token 1 概率由 $0.7305$ 直接压零（$0.0$）。

实验 `E05-02` 进一步在交叉注意力矩阵上验证：正常朗读对角聚焦度 $F_{\mathrm{diag}}$ 为 $0.9026$ 且漏词为空，跳词故障准确检出漏掉的 `[2, 3]` 号 token 与第 5 步跃迁，结巴故障准确检出第 `[5, 6, 7, 8]` 步停滞。用三行微型注意力矩阵直观对比光标轨迹（`*` 代表高权重）：

```text
健康对角: t0[* . . .] t1[. * . .] t2[. . * .] t3[. . . *]  → 光标稳步右移
跳词漏字: t0[* . . .] t1[. . . *] (中间两列最大覆盖 ≈ 0!)  → 跃迁漏读
复读结巴: t0[* . . .] t1[. * . .] t2[. * . .] t3[. * . .]  → Δμ ≈ 0 停滞
```

#### 3. 流式首包音频延迟（TTFA）的精确加法分解

在线语音助手要求双向流式：大语言模型每吐出几个字，TTS 就要立刻合成可播放波形。需要区分 **ASR 采集等待**与 **TTS 生成等待**——TTS 无需等待物理录音流过一帧，首包延迟由四项墙钟耗时累加决定：

$$\mathrm{TTFA} = \underbrace{\frac{N_{\mathrm{txt}}^{\mathrm{wait}}}{R_{\mathrm{txt}}}}_{L_{\mathrm{txt\_wait}}} + \underbrace{(N_{\mathrm{chunk}} + N_{\mathrm{la}})\cdot t_{\mathrm{LM}}}_{L_{\mathrm{LM\_gen}}} + \underbrace{t_{\mathrm{dec}}}_{L_{\mathrm{dec}}} + \underbrace{t_{\mathrm{ola}}}_{L_{\mathrm{ola}}} \tag{5-7}$$

其中首段文本等待 $L_{\mathrm{txt\_wait}}$ 取决于起播文本 token 数 $N_{\mathrm{txt}}^{\mathrm{wait}}$ 与上游速率 $R_{\mathrm{txt}}$；自回归生成耗时 $L_{\mathrm{LM\_gen}}$ 取决于首块帧数 $N_{\mathrm{chunk}}$、前瞻帧数 $N_{\mathrm{la}}$ 与单帧耗时 $t_{\mathrm{LM}}$；$t_{\mathrm{dec}}$ 为因果声学/声码耗时，$t_{\mathrm{ola}}$ 为重叠相加缓冲。

对应稳态流式实时率须按**单块新增音频时长** $D_{\mathrm{chunk}} = N_{\mathrm{chunk}} / f_r$ 归一化（呼应音频评测红线 3）：

$$\mathrm{RTF}_{\mathrm{steady}} = \frac{N_{\mathrm{chunk}}\cdot t_{\mathrm{LM}} + t_{\mathrm{dec}}}{N_{\mathrm{chunk}} / f_r} < 1 \tag{5-8}$$

在实验 `E05-04` 的参数化瀑布对比中，四类代表管线的首包延迟差距清晰可见（Qwen3-TTS 行以官方实测分解为锚点，其余为教学参数）：

- **Qwen3-TTS-12Hz**。作者用内部 vLLM V0 引擎测得单并发 0.6B 首包为 $93+4=97\ \mathrm{ms}$，1.7B 为 $97+4=101\ \mathrm{ms}$（`2601.15621` 表 2）。解码器无需未来帧，测试却把四帧攒成一包，即 $4/12.5=0.32$ 秒语音。包内语音长度、生成耗时与用户听到首音的时间要分开记录，见[第 14 章 §14.1.4](14_streaming-serving-edge.md#sec-14-1-4)。
- **FireRedTTS-2**：$12.5\ \mathrm{Hz}$ 双 Transformer 交错流，首包为 $\mathbf{140.0\ \mathrm{ms}}$；
- **CosyVoice 2/3**：$25\ \mathrm{Hz}$ 语义流配块感知因果流匹配（$N_{\mathrm{chunk}}=5,\ N_{\mathrm{la}}=3$），首包约 $\mathbf{150.0\ \mathrm{ms}}$；
- **离线全句 NAR 模型**：须等完 $24$ token 整句文本加全句 DiT 积分，$800 + 260 = \mathbf{1{,}060.0\ \mathrm{ms}}$，Qwen3-TTS-12Hz 首包响应快了 **$\mathbf{10.93\times}$**。

```text
Qwen3-TTS (97 ms)  : [LM TTFP 93][解码 4]▶ 发声!（0.6B 官方；1.7B 101 ms）
CosyVoice (150 ms) : [等字 50][LM 60][CFM 30][OLA 10]▶ 发声!
离线 NAR (1060 ms) : [================ 等整句 800 ms ================][=== DiT 260 ms ===]▶ 发声
```

**退化极限自检**：当模型要求整句双向注意力（$N_{\mathrm{la}} \to T_y$）时，式 (5-7) 中首包延迟线性随句长膨胀，彻底退化为离线模式；反之若仅靠压缩 $N_{\mathrm{chunk}}=1$ 但 $t_{\mathrm{LM}} + t_{\mathrm{dec}} > 1/f_r$，则 $\mathrm{RTF}_{\mathrm{steady}} > 1$，首包虽快却会在第二包起持续卡顿断音。

<a name="sec-5-1-4"></a>

### 5.1.4 配套图示导读

阅读以下两张图时，建议将微观动态故障曲线与宏观架构谱系对照理解：

![图30 AR 语音合成暴露偏差熵坍塌复读陷阱及温度与编解码帧率联合失稳曲线](../figures/fig30_ch06_ar_tts_entropy_loop.png)

**三步读懂图 30**：

1. **先看左栏 `(a)` 步级香农熵的“健康走廊 vs. 复读吸引子”**：横轴为自回归语音 token 解码步 $t$，绿阴影标出 `1.1–2.6 nats` 健康中熵走廊。启用重复感知采样（RAS + Top-$p$，绿实线）全程稳在走廊内；而贪婪/低温解码（砖红虚线）在第 `46` 步踩进**暴露偏差锁死循环**，步级熵骤跌并锁死在 $H(p_t) < 0.25\ \mathrm{nats}$ 的地板上。
2. **再看右栏 `(b)` 温度与帧率联合失稳 U 形曲线**：横轴为采样温度 $T_{\mathrm{temp}}$，纵轴为复读加跳字综合失稳率（`↓ 越低越稳`）。温度过低（左侧）诱发复读卡带，温度过高（右侧）诱发漏字乱码，中间绿框 **`T ∈ [0.65, 0.95]`** 是稳定甜点区。
3. **关键架构结论在三条线的垂直间距**：在任意温度下，`75 Hz` 展平高帧率（红点线）因序列过长显著放大暴露偏差，失稳率远高于 `25 Hz` 单流 FSQ（`CosyVoice` 型，橙虚线），而 **`12.5 Hz` 低帧率多码本（`Qwen3-TTS` 型，绿实线）** 全程贴底最稳。

![图107 零样本语音合成三大架构从左到右并排对照：AR 暴露偏差、并行 OT-CFM 直线流与并行 MaskGCT](../figures/fig107_concept_ar_vs_cfm_maskgct.png)

**三步读懂图 107**：

1. **先扫顶部共享输入横条**：三条路线接收完全相同的任务——`3 s 音色参考 + 文本“今天天气真不错” → [B, T, d] 声学表征 → 24/48 kHz 波形`。
2. **比较生成次序**。左栏 ① 的红箭头 $s'_3 \to s'_4$ 表示前一步的输出会进入下一步的条件。CosyVoice 2/3 与 Qwen3-TTS-25Hz 后接流匹配。Qwen3-TTS-12Hz 的实际帧率为 12.5 Hz，后接因果卷积解码器。中栏 ② 的 F5-TTS 等在每个积分步并行更新声学帧。右栏 ③ 的 MaskGCT 按余弦掩码率 $\gamma(t)=\cos(\frac{\pi t}{2})$ 分轮确定离散 token。
3. **核对实际约束**。交互式合成先测首包与前瞻，整句并行合成先测时长预测偏差。三条路线都应在长数字串上逐字核对漏读与复读。

<a name="sec-5-1-5"></a>

### 5.1.5 失效边界

> **本节失效边界**。给语音助手一串重复数字，在中途打断。合成器已经读到哪一位，用户又听到了哪一位？[AFTER](https://arxiv.org/html/2612.21839v1)（`arXiv:2612.21839v1`）冻结自回归 TTS，用高斯混合隐马尔可夫模型跟踪各注意力头对齐到的文本位置。软掩码引导生成，另用少量已对齐的文本和语音训练校准器来估计词边界。若最后两个词仍在播放缓冲区，回滚时须以[客户端已播时间](10_voice-agent-engineering.md#sec-10-3-2)为准。

---

<a name="sec-5-2"></a>

## 5.2 非自回归流匹配与掩码生成 TTS：F5-TTS、Matcha-TTS、MaskGCT 与 Kokoro

整句非自回归（NAR）合成先确定输出长度，再并行更新各位置。固定长度限制了输出总帧数，仍可能在一处重复音节、在另一处漏字。[LongCat-AudioDiT2 模型卡](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-AR-2.5B)还给出了块自回归版本。块内可以用流匹配并行生成，块间仍依赖前文。判断能否流式输出时，要看下一块需要哪些输入。

<a name="sec-5-2-1"></a>

### 5.2.1 物理与信息论直觉：为何直线流场配“前密后疏”时间网格能大幅压缩推理步数？

**最优传输条件流匹配（OT-CFM）**为固定的一对噪声与语音特征构造直线路径（Lipman 等，`arXiv:2210.02747`）。推理时只知道当前位置、时间与条件。多条路径经过同一区域时，模型需要综合不同的速度方向，积分得到的轨迹仍可能弯曲。

> **前置微引桥（DiT 与并行掩码预测）**：下文高频出现两种主干机制，在此给出零前向依赖的最小直觉定义。**扩散 Transformer（DiT）**以标准双向 Transformer 替代传统卷积 U-Net 来预测连续速度场，并在每一层通过**自适应层归一化（AdaLN-Zero）**将流时间 $\tau$ 与文本/说话人条件映射为缩放、平移与残差门控向量（完整结构推导见[第 8 章 §8.1](08_music-sfx-av-generation.md#sec-8-1)）。**并行掩码 token 预测（Masked Token Prediction）**则放弃从左到右逐帧自回归，令双向 Transformer 在 $R$ 轮迭代中按余弦比例逐步解蔽最高置信度的离散语音 token（完整连续时间吸收态离散扩散理论见[第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)）。

![图92 最优传输条件流匹配（OT-CFM）直线路径与弯曲扩散路径对比及 CFG 引导几何](../figures/fig92_concept_otcfm_vs_diffusion.png)

读图 92 可见：左栏传统扩散路径大幅弯曲，大步 Euler 积分必然沿切线偏离；中栏 OT-CFM 条件路径 $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau\mathbf{x}_1$ 以常速度 $\mathbf{x}_1 - \mathbf{x}_0$ 笔直前进；右栏无分类器引导（CFG）沿“条件减无条件”方向 $\mathbf{v}_c - \mathbf{v}_u$ 线性外推。

固定步数时，可以改变时间网格。F5-TTS 的 [Sway Sampling 消融](https://arxiv.org/html/2410.06885v1)考察了向早期分配更多步数的做法。判断这个选择能否迁移到另一模型，应保持文本、参考音频和求解器调用次数相同，对比均匀网格与前密后疏网格的漏字和复读。条件直线本身不能确定误差最大的时间段。

<a name="sec-5-2-2"></a>

### 5.2.2 四类非自回归标杆架构谱系（Matcha-TTS、F5-TTS、MaskGCT、Kokoro-82M）

2023～2026 年非自回归 TTS 围绕“消除强制对齐”“拉直流轨迹并加速采样”与“极简边缘部署”三大工程目标，分化为对齐引导 OT-CFM、零对齐填充 DiT/Zipformer、全离散并行掩码生成以及无扩散轻量化四类路线。其中前两类依托连续速度场回归，第三类通过余弦掩码迭代衔接第 17 章离散扩散（连续无 Tokenizer **VibeVoice** / **VoxCPM2** 亦归口第 17 章），第四类则以纯前馈声码架构稳守纯 CPU 边缘场景。

| 范式分组 | 代表模型与出处 | 核心机制与架构亮点 | 对齐、步数与四层许可定位 |
|---|---|---|---|
| **潜扩散 / 风格扩散先驱** | **NaturalSpeech 2**（`2304.09116`）& **StyleTTS 2**（`2306.07691`） | 前者首将 RVQ 编解码与潜扩散结合实现零样本语音/歌声；后者以风格扩散 + WavLM 对抗判别器达人类级自然度 | **StyleTTS 2**（MIT）是 `Kokoro-82M` 的直接架构前身 |
| **对齐引导 OT-CFM** | **Voicebox**（`2306.15687`）& **Matcha-TTS**（`2309.03199`） | Voicebox 以二值掩码 $\mathbf{m}_{\mathrm{bin}}$ 统一填空与去噪；Matcha 以 RoPE + 单调对齐搜索（MAS）+ 1D U-Net 实现 $2\sim 10$ 步合成 | Matcha-TTS（MIT）为 CosyVoice CFM 蓝本 |
| **免音素对齐的流匹配与潜扩散** | **E2-TTS**（`2406.18009`）& **DiTTo-TTS**（`2406.11427`） | E2-TTS 给字符序列添加填充单元，以流匹配生成梅尔谱。DiTTo-TTS 用潜空间扩散 Transformer，并预测整句语音长度 | 两者均可省去显式音素时长对齐 |
| **填充与稀疏对齐** | **F5-TTS**（`2410.06885`）& **MegaTTS 3**（`2502.18924`） | F5-TTS 用 ConvNeXt V2 + DiT + 零训练 **Sway Sampling**；MegaTTS 3 以稀疏对齐边界引导潜空间 DiT，用**多条件 CFG** 调节口音强度 | 注意 F5-TTS 权重继承 Emilia **CC-BY-NC-4.0**（`L05`） |
| **极速端侧流匹配** | **ZipVoice**（`2506.13053`）& **SupertonicTTS**（`2503.23108`） | H20 上以 3 s 提示生成 10 s，123M ZipVoice-Distill（4 NFE）相对 F5-TTS（32 NFE）加速约 $23.7\times$。SupertonicTTS（44M）直接处理字符并预测整句时长 | ZipVoice 权重 `L05`；Supertonic 代码 MIT 而权重受 **BigScience Open RAIL-M** 约束（`L22`） |
| **离散掩码 / 块扩散** | **SoundStorm**（`2305.09636`）、**MaskGCT**（`2409.00750`）& **Chatterbox-Flash**（`2605.30748`） | SoundStorm 与 MaskGCT 以余弦比例并行解蔽离散 token；Chatterbox-Flash 在 0.5B MIT Chatterbox（已归档，内嵌 PerTh 水印）上提出**先验校准块扩散**实现流式零样本合成 | MaskGCT 免显式对齐；Chatterbox-Flash 8 步 EN WER `1.96%`（流式 `1.73%`） |
| **无扩散超轻量端侧** | **Kokoro-82M**（Apache-2.0，基于 `2306.07691` / `2203.02395`） | 82M 参数 StyleTTS 2 + ISTFTNet 声码器，无扩散/无多步 ODE | 纯 CPU 远快于实时，商用干净的边缘常青基线 |

<a name="sec-5-2-3"></a>

### 5.2.3 零跳步数学推导：掩码 OT-CFM、Euler vs. 中点法阶数、Sway Sampling 单调域与 CFG 过冲

本章严格遵循全书全局符号 `N2` 与 `N5`：连续流时间记为 $\tau \in [0, 1]$，引导强度记为 $w_{\mathrm{cfg}}$。其中 $w_{\mathrm{cfg}}=0$ 为纯无条件，$w_{\mathrm{cfg}}=1$ 为标准无引导条件，$w_{\mathrm{cfg}}>1$ 为外推强化。在逐条展开公式前，先借助 **图 147** 把现代流匹配 TTS 推理的三大协作机理一眼看穿：

![图147 现代流匹配 TTS 推理三步曲：掩码上下文条件、Sway 非均匀采样与 CFG 速度矢量引导](../figures/fig147_concept_masked_otcfm_sway_cfg.png)

**三步读懂图 147**：

1. **先看左栏 `① 掩码上下文条件（In-Context）`**：把左侧已知的 `3 s 参考梅尔谱（m=0）` 与右侧待去噪的 `掩码目标噪声区（m=1）` 拼接送入 DiT 主干，下方同步对齐参考文本与目标合成文本；训练损失只计算右侧 $m=1$ 区域，完整保留左侧音色而不浪费容量。
2. **再看中栏 `② Sway Sampling 非均匀时间网格`**：对比灰虚线均匀网格 $\tau = u$ 与绿实线 `Sway (s=-1)` 曲线 $\tau = 1 - \cos(\frac{\pi}{2}u)$，留意底部时间点分布——Sway 把大量采样步加密在早期 $\tau \approx 0$ 区间，优先锁住最易分叉的音素与韵律骨架。
3. **最后看右栏 `③ CFG 速度矢量引导与过冲警示`**：从当前点 $x_\tau$ 出发，按公式 $v_{\mathrm{guided}} = v_{\mathrm{uncond}} + w(v_{\mathrm{cond}} - v_{\mathrm{uncond}})$ 沿条件差矢量外推。适度取 $w \approx 2$（绿箭）精准锐化发音；一旦拉高至 $w \gg 3$（红虚箭），矢量直接冲进右上粉红**过冲失真区**，引发金属爆音。

> **免安装互动实验推荐 → [Lab 3：流匹配 ODE 与 CFG 过冲交互实验室](../assets/readme/lab/lab03_flow_matching_ode.html)**
>
> 强烈建议边读本节公式边在浏览器直接双击打开 **Lab 3**（零 GPU 离线运行）：实时拖动滑块对比 OT-CFM 直线流、弯曲扩散 VP-SDE 与 2 步 MeanFlow 轨迹，并一键开启 **反例 A（$w_{\mathrm{cfg}}=8.0$ 共振峰过冲金属削波试听）** 与 **反例 B（2 步 Euler 弯曲扩散坍缩）**，把公式直接变成看得见、听得着的直觉。

#### 1. 掩码 OT-CFM 语音填空目标与梯度检验

与 F5-TTS 用填充单元对齐不同，Matcha-TTS 等对齐引导架构在训练期先用**单调对齐搜索（Monotonic Alignment Search, MAS）**在线求解最优单调硬对齐。设第 $t$ 帧对第 $i$ 个音素的对数似然为 $\ell_{t,i}$，MAS 通过 Viterbi 递推 $Q_{t,i} = \ell_{t,i} + \max(Q_{t-1,i},\, Q_{t-1,i-1})$（$Q_{1,1}=\ell_{1,1}$，且 $i>t$ 或 $i<1$ 时取 $-\infty$）求解全局最优分。

从终点 $(T, L_{\mathrm{txt}})$ 回溯最优路径 $A^*(t)$，即可统计整数帧长 $d_i = \sum_{t=1}^{T}\mathbb{I}[A^*(t)=i] \ge 1$。例如 $3$ 音素（`/k/, /ae/, /t/`）$\times 5$ 帧极小算例中，回溯路径 $(5,3)\to(4,2)\to(3,2)\to(2,1)\to(1,1)$ 对应 $A^*=(1,1,2,2,3)$ 与时长向量 $\mathbf{d}=[2,2,1]$。

推理期时长预测器输出连续期望帧长 $\hat{d}_i$。若逐音素独立取整 $\tilde{d}_i = \max(1,\mathrm{round}(\hat{d}_i))$，细小舍入偏置会沿全句累加——例如 $20$ 个 $\hat{d}_i=2.4$ 的音素逐个舍为 $2$ 会少算 $8$ 帧，即 $160\ \mathrm{ms}$（按 $50\ \mathrm{Hz}$、$20\ \mathrm{ms}$/帧计）；改用**前缀和差分取整** $\tilde{d}_i = \mathrm{round}(\sum_{j\le i}\hat{d}_j) - \mathrm{round}(\sum_{j<i}\hat{d}_j)$ 可将总时长误差锁死在半帧以内。

在退化极限下，当 $T = L_{\mathrm{txt}}$ 时强制每个音素恰好占 $d_i \equiv 1$ 帧；当 $T < L_{\mathrm{txt}}$ 时，由于每帧至多前进一步且无空帧跳步，MAS 严格无解，与第 4 章允许同帧连续吐字的 RNN-T 形成鲜明对照。

给定高斯噪声起点 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与目标语音梅尔谱或潜变量 $\mathbf{x}_1 \in \mathbb{R}^{L \times D}$，最小噪声下界 $\sigma_{\min} \ll 1$（通常取 $10^{-4}$），OT 线性条件路径与常条件速度场为：

$$\psi_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \bigl(1 - (1 - \sigma_{\min})\tau\bigr)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \mathbf{u}_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \frac{\mathrm{d}\psi_\tau}{\mathrm{d}\tau} = \mathbf{x}_1 - (1 - \sigma_{\min})\mathbf{x}_0 \tag{5-9}$$

在零样本语音填空训练中，引入二值帧掩码 $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^{L}$（$m_\ell = 0$ 表示保留原样的参考音频提示帧，$m_\ell = 1$ 表示待合成的目标语音帧）。网络以带噪插值 $\psi_\tau$、流时间 $\tau$、文本/语义条件 $\mathbf{c}$ 以及未掩蔽参考提示 $(1 - \mathbf{m}_{\mathrm{bin}}) \odot \mathbf{x}_1$ 为输入，最小化**仅覆盖待生成区域的掩码均方误差**：

$$\mathcal{L}_{\mathrm{OT\text{-}CFM}}(\theta) = \mathbb{E}_{\tau \sim \mathcal{U}[0,1],\, \mathbf{x}_0,\, (\mathbf{x}_1, \mathbf{c})}\!\left[\frac{1}{\|\mathbf{m}_{\mathrm{bin}}\|_1 D} \Bigl\| \mathbf{m}_{\mathrm{bin}} \odot \Bigl(\mathbf{v}_\theta\bigl(\psi_\tau, \tau, \mathbf{c}, (1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1\bigr) - \mathbf{u}_\tau\Bigr) \Bigr\|_F^2 \right] \tag{5-10}$$

对预测速度 $\mathbf{v}_\theta$ 求偏导可知，凡 $m_\ell = 0$ 的参考提示帧梯度恒为零，模型不会在已知提示段上浪费容量。实验 `E05-05` 验证：任意剧烈扰动参考提示帧上的预测速度，掩码损失变化精确为 $0.0$，待生成帧解析梯度与有限差分误差仅 $3.24 \times 10^{-12}$。

为何回归带噪单样本直线速度 $\mathbf{u}_\tau$ 能学到后文式 (5-11) 的弯曲边缘流场？由 $L^2$ 条件期望正交性（Lipman et al. 定理 2），梯度满足恒等式 $\nabla_\theta \mathbb{E}[\|\mathbf{v}_\theta(\mathbf{X}_\tau,\tau)-\mathbf{u}_\tau\|^2] = \nabla_\theta \mathbb{E}[\|\mathbf{v}_\theta(\mathbf{X}_\tau,\tau)-\mathbb{E}[\mathbf{u}_\tau\mid\mathbf{X}_\tau]\|^2]$，两者优化方向完全一致。

同时，式 (5-9) 保留 $\sigma_{\min} > 0$ 而非取 $0$，使 $\tau=1$ 处维持方差 $\sigma_{\min}^2$ 的非退化高斯球，保证后文路径方差 $s_\tau^2 > 0$ 处处有界，避免终点遭遇狄拉克奇点。

#### 2. 多峰边缘流场的真实弯曲：Euler（一阶）vs. 显式中点法（二阶）

前文 §5.1 热身算例在单点恒速路径上已直观表明 Euler 法一步精确到达，但真实语音对应多音素、多说话人的**多峰混合分布**。不妨构造可解析求值的二维共振峰混合分布 $p_1(\mathbf{x}_1) = \sum_{m=1}^{M} \pi_m \mathcal{N}(\boldsymbol{\mu}_m, \sigma_1^2 \mathbf{I})$，以四元音归一化 $(F_1, F_2)$ 为中心。

在 OT 线性插值 $\mathbf{X}_\tau = a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1$ 下（记 $a_\tau = 1 - (1-\sigma_{\min})\tau$），给定分量 $m$ 时 $\mathbf{X}_0$ 与 $\mathbf{X}_1$ 相互独立，故 $\mathbf{X}_\tau \mid m \sim \mathcal{N}(\tau \boldsymbol{\mu}_m,\, s_\tau^2 \mathbf{I})$，方差 $s_\tau^2 = a_\tau^2 + \tau^2 \sigma_1^2$。

进一步计算条件速度 $\mathbf{U} = \mathbf{X}_1 - (1-\sigma_{\min})\mathbf{X}_0$ 与 $\mathbf{X}_\tau$ 的条件协方差：

$$\mathrm{Cov}(\mathbf{U}, \mathbf{X}_\tau \mid m) = \mathrm{Cov}(\mathbf{X}_1, \mathbf{X}_\tau \mid m) - (1-\sigma_{\min})\,\mathrm{Cov}(\mathbf{X}_0, \mathbf{X}_\tau \mid m) = \bigl[\tau\sigma_1^2 - (1-\sigma_{\min})a_\tau\bigr]\mathbf{I}$$

这两项拆开看完全是初等线性代数——利用协方差双线性与条件独立性 $\mathrm{Cov}(\mathbf{X}_0, \mathbf{X}_1 \mid m) = \mathbf{0}$，把 $\mathbf{X}_\tau = a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1$ 直接代回即可：第一项 $\mathrm{Cov}(\mathbf{X}_1, a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1 \mid m)$ 消去 $\mathbf{X}_0$ 交叉项后只剩 $\tau\,\mathrm{Var}(\mathbf{X}_1 \mid m) = \tau \sigma_1^2 \mathbf{I}$；第二项同理 $\mathrm{Cov}(\mathbf{X}_0, a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1 \mid m) = a_\tau\,\mathrm{Var}(\mathbf{X}_0 \mid m) = a_\tau \mathbf{I}$。用第一项减去 $(1-\sigma_{\min})$ 倍第二项，就得到上式方括号系数 $\tau\sigma_1^2 - (1-\sigma_{\min})a_\tau$。

将其代入联合高斯条件期望 $\mathbb{E}[\mathbf{U}\mid\mathbf{X}_\tau=\mathbf{x},m] = \boldsymbol{\mu}_m + \frac{\mathrm{Cov}(\mathbf{U},\mathbf{X}_\tau)}{s_\tau^2}(\mathbf{x}-\tau\boldsymbol{\mu}_m)$，再按贝叶斯后验加权，即可零跳步得到闭式边缘速度场：

$$\begin{aligned}
p(m \mid \mathbf{x}, \tau) &= \frac{\pi_m \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_m\|_2^2 / (2 s_\tau^2)\right)}{\sum_{j=1}^{M} \pi_j \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_j\|_2^2 / (2 s_\tau^2)\right)}, \\
\mathbf{v}_\tau(\mathbf{x}) &= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\,\mathbb{E}\!\left[\mathbf{X}_1 - (1-\sigma_{\min})\mathbf{X}_0 \;\middle|\; \mathbf{X}_\tau = \mathbf{x},\, m\right] \\
&= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\left[\boldsymbol{\mu}_m + \frac{\tau \sigma_1^2 - (1-\sigma_{\min}) a_\tau}{s_\tau^2}(\mathbf{x} - \tau \boldsymbol{\mu}_m)\right]
\end{aligned} \tag{5-11}$$

由于后验权重 $p(m \mid \mathbf{x}, \tau)$ 随 $(\mathbf{x}, \tau)$ 非线性切换，式 (5-11) 给出的真实边缘速度场必然弯曲。不妨用 **“十字路口双共振峰拉锯”一维手算例子** 看清两条直路如何平均出弯道：设两个对称元音峰等权出现（$\pi_1 = \pi_2 = 0.5$，中心 $\mu_1 = -2.0$、$\mu_2 = +2.0$），且目标极锐利（$\sigma_1 = 0,\ \sigma_{\min} = 0$），此时 $a_\tau = 1 - \tau$、$s_\tau = 1 - \tau$，给定模式 $m$ 与位置 $x_\tau = x$ 的单条直线速度直接化简为 $\frac{\mu_m - x}{1 - \tau}$：

- **起点十字路口（$\tau = 0,\ x = 0.2$）**：两个缩放中心 $\tau\mu_m$ 都塌缩在 $0$，到 $x=0.2$ 的距离完全相等（$0.04$），故后验对半平分 $p(1 \mid 0.2, 0) = p(2 \mid 0.2, 0) = 0.5$。两条直线速度分别是 $(-2.0 - 0.2)/1 = -2.2$ 与 $(+2.0 - 0.2)/1 = +1.8$——**方向相反的 $\pm 2$ 拉力彼此抵消**，净速度只剩 $v_0(0.2) = \mathbf{-0.2000}$（在中心线附近犹豫慢行）。
- **半程选边拐弯（$\tau = 0.5,\ x = 0.5$，$s_{0.5}^2 = 0.25$）**：此时 $\tau\mu_2 = +1.0$ 的平方距离仅 $0.25$，而 $\tau\mu_1 = -1.0$ 的平方距离为 $2.25$，后验优势比飙升至 $\exp(-(0.25 - 2.25)/(2 \times 0.25)) = e^4 \approx \mathbf{54.60}\times$！权重瞬间坍缩至 $p(2 \mid 0.5, 0.5) = \frac{e^4}{1 + e^4} \approx \mathbf{0.9820}$、$p(1 \mid 0.5, 0.5) \approx \mathbf{0.0180}$，净速度猛拐向右侧：$0.9820 \times \frac{2.0 - 0.5}{0.5} + 0.0180 \times \frac{-2.0 - 0.5}{0.5} = \mathbf{+2.8560}$（精确后验权重下为 $+2.8561$）。

这正是 **Sway Sampling**（图 147 中栏）的物理根源：**早期 $\tau \in [0, 0.5]$ 是后验分叉与轨迹急拐的最剧烈区间**，把采样步加密在早期才能用最少步数贴紧真实弯道。为什么“中点法”能大幅压低弯曲误差？用一维弯曲微分方程 $\dot{x} = x,\ x(0)=1$（精确解 $x(1) = e \approx 2.7183$）手算单步对比便很清楚：

- **1 步 Euler 法（只看起点斜率）**：起点斜率 $v(0) = 1.0$，直接迈一整步 $\Delta\tau=1$ 得 $x_1 = 1 + 1\times 1.0 = \mathbf{2.000}$（误差高达 `0.718`）。
- **1 步中点法（先探半步看弯道斜率）**：先走半步到 $x_{0.5} = 1 + 0.5\times 1.0 = 1.5$，测得中点斜率 $v(0.5) = 1.5$，再回起点用中点斜率迈一整步得 $x_1 = 1 + 1\times 1.5 = \mathbf{2.500}$（误差骤降逾 3 倍至 `0.218`）。

设离散网格 $0 = \tau_0 < \tau_1 < \dots < \tau_N = 1$、步长 $\Delta\tau_k = \tau_{k+1} - \tau_k$，一阶 Euler（每步 1 次评估）与二阶显式中点法 RK2（每步 2 次评估）的通用形式为：

$$\begin{aligned}
\mathrm{Euler:}\quad & \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
\mathrm{Midpoint:}\quad & \mathbf{x}_{k+1/2} = \mathbf{x}_k + \frac{\Delta\tau_k}{2}\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
& \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta\!\left(\mathbf{x}_{k+1/2},\, \tau_k + \frac{\Delta\tau_k}{2}\right)
\end{aligned} \tag{5-12}$$

当启用双前向 CFG 时，总函数评估次数（NFE）须再乘以 $2$：即 $N$ 步 Euler 消耗 $\mathrm{NFE} = 2N$，$N$ 步中点法消耗 $\mathrm{NFE} = 4N$。

为使多步流匹配像 CosyVoice 2/3 一样支持低延迟流式输出，**块感知因果流匹配（Chunk-Aware Causal Flow Matching）**在训练时于同一主干中随机混合非因果、全因果与分块因果掩码：第 $c = \lfloor t / N_{\mathrm{chunk}}\rfloor$ 块内的帧 $t$ 仅关注参考提示及键索引 $j < (c+1)N_{\mathrm{chunk}} + N_{\mathrm{la}}$ 的历史与前瞻帧。

推理时每收齐新窗口 $(N_{\mathrm{chunk}} + N_{\mathrm{la}})$，即依托缓存的过往梅尔谱与 KV 上下文执行局部 $N$ 步 ODE 求解，仅将前 $N_{\mathrm{chunk}}$ 帧经重叠相加（$t_{\mathrm{ola}}$）提交给声码器，剩余 $N_{\mathrm{la}}$ 帧留待下一块到达后刷新，无缝衔接式 (5-7)。退化极限下，$N_{\mathrm{chunk}}=1,\ N_{\mathrm{la}}=0$ 退化为严格逐帧因果流式，$N_{\mathrm{chunk}} \to L$ 则回归离线双向流匹配。

在实验 `E05-06` 的四元音 2D 共振峰流场上，我们精确测得两种求解器的收敛曲线：

- **Euler 法**在 $N = 8, 16, 32$ 步的终点误差依次为 $0.135961 \to 0.070153 \to 0.035787$，实证收敛阶为 $\mathbf{0.971}$（贴合理论一阶 $\mathcal{O}(\Delta\tau)$）；
- **中点法**在 $N = 8, 16, 32$ 步的误差依次为 $\mathbf{0.005540} \to 0.001456 \to 0.000373$，实证收敛阶为 $\mathbf{1.965}$（贴合理论二阶 $\mathcal{O}(\Delta\tau^2)$）；
- **等算力对比**：$N=8$ 步中点法与 $N=16$ 步 Euler 均消耗 $\mathrm{NFE}=32$（含 CFG），但中点法误差小了 **$12.66\times$**（$0.005540$ vs. $0.070153$），解释了为何 F5-TTS 与 Matcha-TTS 偏爱中点法。

#### 3. F5-TTS Sway Sampling 时间弯曲函数与单调性边界推导

针对均匀网格在弯曲最剧烈的早期流时间 $\tau \approx 0$ 采样过疏的问题，F5-TTS（`arXiv:2410.06885`）把均匀参数 $u \in [0, 1]$ 映射为非均匀流时间网格：

$$f_{\mathrm{sway}}(u; s) = u + s\left(\cos\!\left(\frac{\pi}{2} u\right) - 1 + u\right), \qquad u \in [0, 1] \tag{5-13}$$

逐步检验端点与一阶导数单调性：

1. **端点守恒**：代入 $u = 0$ 得 $f_{\mathrm{sway}}(0; s) = 0$；代入 $u = 1$ 得 $f_{\mathrm{sway}}(1; s) = 1$，无论 $s$ 取何值都严格锁定起止边界。
2. **严格单调不减充要条件**：对 $u$ 求导得：

$$f'_{\mathrm{sway}}(u; s) = 1 + s\left(1 - \frac{\pi}{2}\sin\!\left(\frac{\pi}{2} u\right)\right) \tag{5-14}$$

由于 $u \in [0, 1]$ 时 $\sin(\frac{\pi}{2} u) \in [0, 1]$，括号内项 $g(u) = 1 - \frac{\pi}{2}\sin(\frac{\pi}{2}u)$ 严格单调递减，值域为 $[1 - \frac{\pi}{2},\, 1] \approx [-0.5708,\, 1]$。为保证全体 $u \in [0, 1]$ 均满足 $f'_{\mathrm{sway}}(u; s) \ge 0$，分正负号核查端点极值：

- 当 $s \le 0$ 时，导数最小值在 $u=0$ 处取得：$f'(0; s) = 1 + s \ge 0 \iff s \ge -1$；
- 当 $s > 0$ 时，导数最小值在 $u=1$ 处取得：$f'(1; s) = 1 + s(1 - \frac{\pi}{2}) \ge 0 \iff s \le \frac{2}{\pi - 2} \approx 1.7519$。

因此时间网格不倒流的合法区间为 $s \in \bigl[-1,\, \frac{2}{\pi - 2}\bigr]$。取论文推荐值 $s = -1.0$ 时，式 (5-13) 化简为 $f_{\mathrm{sway}}(u; -1) = 1 - \cos(\frac{\pi}{2} u)$。

在右端点，导数化为 $\pi(1-\sin(\pi u/2))/(\pi-2)$，只在 $u=1$ 时为零。左端点的导数只在 $u=0$ 时为零。两种情形在开区间内导数都为正，网格严格递增。网格过密时还要检查浮点舍入是否让相邻节点重合。

实验 `E05-07` 表明，在 $N=8$ 步下第一步流时间从均匀网格的 $0.125$ 加密至 $\mathbf{0.01921}$，落在早期区间 $\tau < 0.30$ 的节点比例从 $28.57\%$ 翻倍至 $\mathbf{57.14\%}$，在早分叉多模态流场上把 8 步 Euler 平均误差降低了 **$\mathbf{7.04\%}$**（$0.36503 \to 0.33934$）。

**退化极限自检**：当 $s = 0$ 时，$f_{\mathrm{sway}}(u; 0) \equiv u$ 退化为标准均匀网格；当 $s < -1$ 时，起点导数变负，流时间出现非法倒退。

#### 4. CFG 引导外推、多条件解耦与共振峰过冲失真

沿用全书 `N5` 记法，无分类器引导（Ho & Salimans，`arXiv:2207.12598`）在扩散模型中组合条件得分和无条件得分。本节把这一思路用于流匹配，推理时对两个速度场做线性外推：

$$\tilde{\mathbf{v}}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = (1 - w_{\mathrm{cfg}})\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\bigl(\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)\bigr) \tag{5-15}$$

从概率得分视角看，高斯条件路径上的速度差正比于条件似然对数梯度，即 $\mathbf{v}_\tau(\mathbf{x}\mid\mathbf{c}) - \mathbf{v}_\tau(\mathbf{x}\mid\varnothing) \propto \nabla_{\mathbf{x}}\ln p_\tau(\mathbf{c}\mid\mathbf{x})$。

因此式 (5-15) 等价于瞄准锐化后的退火后验 $\tilde{p}(\mathbf{x}\mid\mathbf{c}) \propto p(\mathbf{x})\,p(\mathbf{c}\mid\mathbf{x})^{w_{\mathrm{cfg}}}$：当 $w_{\mathrm{cfg}}$ 过大时，轨迹被强烈推离频谱平缓的无条件均值，将 $F_1/F_2/F_3$ 共振峰脊推超人声道生理动态范围与 $0\ \mathrm{dBFS}$ 声码器上限，同时令音素内部自然方差坍缩。

> **跨仓库超参换算提醒**：部分开源代码（如原始 F5-TTS 与 Matcha-TTS 命令行参数 `cfg_strength`）使用等价记法 $\tilde{\mathbf{v}}_\theta = \mathbf{v}_c + \alpha_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u)$，二者换算关系为 $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$。因此本书讨论的甜点区间 $w_{\mathrm{cfg}} \in [2.0, 3.0]$ 恰好对应开源脚本里的 `cfg_strength` $\in [1.0, 2.0]$，而极端的 $w_{\mathrm{cfg}} = 8.0$ 对应 `cfg_strength` $= 7.0$。

MegaTTS 3（`arXiv:2502.18924`）进一步把条件 $\mathbf{c}$ 拆解为文本 $\mathbf{c}_{\mathrm{txt}}$ 与说话人声学提示 $\mathbf{c}_{\mathrm{spk}}$，引入独立可控的**多条件 CFG**：

$$\tilde{\mathbf{v}}_\theta = \mathbf{v}_\theta(\varnothing, \varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}}) - \mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)\bigr) \tag{5-16}$$

当 $w_{\mathrm{txt}} = w_{\mathrm{spk}} = 1$ 时中间项两两抵消，严格退化为无引导联合条件速度 $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}})$。

为何语音合成既不能只用 $w_{\mathrm{cfg}}=1$，又不宜盲目拉大 $w_{\mathrm{cfg}}$？先用 3 行 1 维心算把 CFG 的 U 形曲线看透：设清晰目标元音在 `1.0`，无条件速度 $v_u = 0.2$，受训练模糊拖累的条件速度仅 $v_c = 0.8$（还差 `0.2` 才到位，条件差值 $v_c - v_u = 0.6$）：

- 取 $w_{\mathrm{cfg}} = 1.0 \Rightarrow \tilde{v} = 0.8$（没推到位，听感发闷）；
- 取 $w_{\mathrm{cfg}} = 4/3 \approx 1.33 \Rightarrow \tilde{v} = 0.2 + \frac{4}{3}\times 0.6 = \mathbf{1.0}$（外推恰好补足模糊，精准命中甜点！）；
- 取 $w_{\mathrm{cfg}} = 8.0 \Rightarrow \tilde{v} = 0.2 + 8.0\times 0.6 = \mathbf{5.0}$（冲出目标 5 倍，共振峰直接撞顶硬削波爆音！）。

实验 `E05-08` 在含 $40\%$ 条件模糊度的二维共振峰流场上扫描 $w_{\mathrm{cfg}} \in \{0, 1, 2, 3, 5, 8\}$，精确复现了这一 **U 形误差-过冲曲线**：

- **$w_{\mathrm{cfg}} = 0$（无条件）**：终点偏离目标元音达 $2.6406$，彻底丢失字词辨识度；
- **$w_{\mathrm{cfg}} = 1$（弱/无引导）**：受条件模糊拖累，终点滞留在目标内侧（距目标 $0.1933$），听感发闷；
- **$w_{\mathrm{cfg}} = 2 \sim 3$（平衡甜点）**：外推项恰好抵消条件模糊，$w_{\mathrm{cfg}}=2$ 距目标骤降至 $\mathbf{0.0179}$，$w_{\mathrm{cfg}}=3$ 轻度锐化（过冲 $0.1427$、零削波）；
- **$w_{\mathrm{cfg}} = 8$（严重过冲）**：轨迹冲破生理共振峰包络，误差反弹至 $0.4990$，径向过冲 $0.4980$，能量虚增 $+2.58\ \mathrm{dB}$，轨迹削波占比达 $\mathbf{47.06\%}$，呈现刺耳金属过饱和失真。

#### 5. 概念预览：MaskGCT 并行余弦解蔽（完整离散扩散见第 17 章）

**MaskGCT**（`arXiv:2409.00750`）无需任何显式音素时长对齐器，而是将合成拆成 **T2S（文本 $\to$ 粗语义码）+ S2A（语义码 $\to$ 多级声学码）** 两个并行掩码填空阶段。对于长度为 $L$ 的离散序列，模型在 $R$ 轮中按余弦掩码率 $\gamma(r/R) = \cos(\frac{\pi r}{2R})$ 逐步解蔽最高置信度位置，用 8 个 token 格可视化其“先慢定骨架、后快填细节”节奏：

```text
初始 R0 : [M  M  M  M  M  M  M  M]  (100% 掩码)
第 1 轮 : [M  c1 M  M  M  c2 M  M]  (仅锁最稳 2 个全局韵律骨架)
第 2 轮 : [c3 c1 c4 M  c5 c2 M  c6] (依骨架并行解锁 4 格)
最终轮  : [c3 c1 c4 c7 c5 c2 c8 c6] (全部填满，零自回归复读)
```

实验 `E05-09` 对 $L=100,\ R=8$ 计算可见：前两轮合计仅固化 $2 + 6 = \mathbf{8}$ 个最高置信度骨架 token，最后两轮则并行填完 $18 + 20 = \mathbf{38}$ 个声学细节 token，避免早期误判在后续轮次中雪球式扩散。

<a name="sec-5-2-4"></a>

### 5.2.4 配套图示、CFG 统一增益试听与定量前沿榜单（Seed-TTS-Eval / EmergentTTS-Eval / TTSDS2）

阅读以下三张图与听觉对照表，将数值误差、听觉失真与真实模型榜单串联起来：

在完整梅尔流匹配声学空间上，图 31 给出了不同向量场、ODE 求解器与少步蒸馏的步数—误差收敛规律及块延迟对比：

![图31 不同向量场与少步蒸馏的 ODE 步数–误差收敛曲线及去 CFG 蒸馏延迟压缩](../figures/fig31_ch06_otcfm_nfe_tradeoff.png)

**三步读懂图 31**：

1. **先看左栏 `(a)` 双对数步数–误差收敛曲线**（`↙ 左下更优`）：弯曲扩散 + Euler（砖红线）呈一阶斜率 $\mathcal{O}(1/N)$，换用中点法 Midpoint（橙虚线）陡降为二阶斜率 $\mathcal{O}(1/N^2)$；而在最左侧绿影 **`少步甜点（N=1~2）`** 内，直线化 OT-CFM（蓝线）与 **MeanFlow / 一致性少步蒸馏（绿点划线）** 仅用 1～2 步便将漂移误差压至 $10^{-2}$ 量级。
2. **再看右栏 `(b)` 单块声学解码延迟压缩**（按 `6.5 ms/NFE + 18 ms` 声码估算）：盯住纵穿全图的**锈红色虚线 `100 ms 实时首包红线`**！弯曲扩散 32 步 + CFG（64 NFE）高达 `434 ms`，OT-CFM 16 步（`226 ms`）与 10 步（`148 ms`）仍越线。
3. **关键突破在底部两根短柱**：通过去 CFG 蒸馏把双前向压成单前向后，**MeanFlow 2 步（`31 ms`, 2 NFE）** 与 **单步蒸馏（`24 ms`, 1 NFE）** 一举穿进 `100 ms` 实时红线以内！

![图32 CFG 引导强度从 1 到 8 的共振峰对数谱包络放大、高频纹波与失真–对齐权衡曲线](../figures/fig32_ch06_cfg_formant_overshoot.png)

**三步读懂图 32**：

1. **先看左栏 `(a)` 未限幅引导对数谱包络**：注意纵轴为“未限幅理论外推 dBFS”，横向锈红点线标出 **`0 dBFS 削波/过饱和警戒线`**（数字音频满刻度上限）。$w_{\mathrm{cfg}}=1.0$（灰点线）共振峰扁平发闷；$w_{\mathrm{cfg}}=2.0$（绿实线）峰谷清晰且安全留在 0 dBFS 下方；一旦拉到 $w_{\mathrm{cfg}}=5.0$ 或 $8.0$（红点划线），低频共振峰线性飙破警戒线（触发硬削波）且 $3\sim 8\ \mathrm{kHz}$ 高频纹波剧烈放大。
2. **再看右栏 `(b)` 双纵轴倒 U 型权衡**：左锈红轴为频谱过冲畸变 RMS（`↓ 越低越好`），右蓝轴为文本–语音对齐度（`↑ 越高越好`）。文本对齐度呈倒 U 形，畸变则在 $w>2$ 后单调陡升。
3. **区分频谱模型与合成试听**。图 32(b) 给出的 1.5～2.5 区间适用于该频谱代理。下方三段合成音频还同时改变了共振峰带宽、谐波衰减、振幅、气声与过驱动，只用于演示一种可能的失真。

> **⚠️ 音量安全警告与试听指南（Group B：CFG 过冲听觉对比，共享导出增益 `0.9565`）**：播放第三段 `w8` 前请**务必调低设备音量**！三段 $16\ \mathrm{kHz}$ 单声道 WAV 由 [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py) 依次合成 `0.0–0.6 s /a/`、`0.6–1.2 s /i/`、`1.2–1.8 s /e/` 与 `1.8–2.4 s /o/` 四元音，**同组严格共享单一增益 `0.9565`**，以真实暴露 $w_{\mathrm{cfg}}=8.0$ 高出 $+7.3\ \mathrm{dB}$ 的能量抬升与削波失真：

| 试听文件（2.40 s） | $w_{\mathrm{cfg}}$ | RMS / Peak（dBFS） | 削波 / 高频能量占比（≥ 2.4 kHz） | 精确时间段听辨提示 |
|---|---|---|---|---|
| [ch06_cfg_w1_under.wav](../codes/chapters/ch06/audio/ch06_cfg_w1_under.wav) | $1.0$ | $-13.81$ / $-3.17$ | `0.00%` / `5.46%` | `0.0–2.4 s` 四元音过渡模糊偏闷，尤其 `0.6–1.2 s /i/` 缺乏明亮度 |
| [ch06_cfg_w3_balanced.wav](../codes/chapters/ch06/audio/ch06_cfg_w3_balanced.wav) | $3.0$ | $-13.11$ / $-2.52$ | `0.00%` / `10.13%` | 平衡甜点：四元音边界清脆自然、零削波，可作前后对比基准 |
| [ch06_cfg_w8_overshoot.wav](../codes/chapters/ch06/audio/ch06_cfg_w8_overshoot.wav) | $8.0$ | **$-5.84$** / $-1.11$ | **`14.36%`** / **`28.85%`** | 音量骤升 `+7.3 dB`！全段伴随奇次谐波刺耳金属嘶声，与图 32(a) 越线完全一致 |

> **听辨提示（Group B 为 `[合成机理听觉示意]`）**。第三段额外施加 2.35 倍过驱动，限幅前约 14.35% 的样点超出 ±0.92。限幅并淡化两端后，导出增益前满足 $\lvert x\rvert\ge0.919$ 的比例为 14.36%。导出 PCM 的峰值为 −1.11 dBFS，满幅样点数为 0，先前的失真仍会保留。仅将过驱动改为 1，平均 ODE 过冲仍为 0.4822，阈值命中率降至 0.03%。

**真实人声自然气息与共振峰微抖动基线（LibriVox Public Domain Mark 1.0）**：对比合成过冲前，先听两段 `2.4 s` / `16 kHz` 单声道真实朗读片段作为自然基准（耳机试听请先调至舒适音量）：

| 真实人声基线文件 | 时长 / 来源与许可 | 听辨焦点（对比过冲 $w_{\mathrm{cfg}} = 8.0$） |
|---|---|---|
| [rv_002_50.wav](../assets/audio/real_voice/rv_002_50.wav) | `2.4 s` · LibriVox `sestinas_1808_librivox` `002` @ `50 s`（Public Domain Mark 1.0） | 留意元音–辅音过渡时的自然气息与柔和共振峰滑动，无高频金属振铃 |
| [rv_002_80.wav](../assets/audio/real_voice/rv_002_80.wav) | `2.4 s` · LibriVox `sestinas_1808_librivox` `002` @ `80 s`（Public Domain Mark 1.0） | 留意真实语流中的微小基频抖动与句末自然衰减，对比高 CFG 过度锐化带来的僵硬感 |

![图33 Seed-TTS-Eval 零样本语音克隆可懂度与说话人相似度前沿帕累托图](../figures/fig33_ch06_seed_tts_frontier.png)

**三步读懂图 33**：

1. **先看左栏 `(a)` 中英可懂度前沿——注意双轴均反转！** 横轴 `test-en WER` 向右更低、纵轴 `test-zh CER` 向上更低，因此角标明确写着 **`↗ 右上更优（中英错率双低）`**。`CosyVoice 3`、`Qwen3-TTS-12Hz-1.7B` 与闭源 `MiniMax-Speech` 齐聚右上角，在双语字错率上已全面超越红星标注的 `Human Ref`（真人参考本身也会偶发口误或被参考 ASR 误识）。
2. **再看右栏 `(b)` 中文克隆保真度 `SIM-o` 与 `CER` 权衡**（横轴反转、`↗ 右上更优`）：红点线标出 **`真人参考 SIM-o = 0.755`**。`Seed-TTS`、`VoxCPM2`、`MiniMax` 与 `CosyVoice 3 (1.5B)` 均落在线上方的 `0.78–0.80` 区间。
3. **警惕“客观 `SIM-o` 超真人”的直觉陷阱**：模型 `SIM-o` 高于真人参考并不等于“比真人更像真人”，而是因为真人在不同句子间会有自然的情感与嗓音起伏（导致同人异句余弦仅 `0.755`），而克隆模型有时会过度贴死参考音频的局部频谱纹路；因此必须配合下方 `EmergentTTS-Eval` 与 `TTSDS2` 综合评估。

下方遵循**八要素定量口径**将原 10 列宽表精简合并为 **6 列紧凑基准表**，完整逐项指标与许可明细统一归口 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)、[手册 06 HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 及[第 15 章 §15.4](15_evaluation-benchmarks-selection.md#sec-15-4)：

#### 定量表 5A：Seed-TTS-Eval 零样本语音克隆帕累托锚点（2025–2026 一手出处）

- **数据集与裁判口径**：`Seed-TTS-Eval`，EN 以 `Whisper-large-v3` 测 WER %（$\downarrow$），ZH 以 `Paraformer-zh` 测 CER %（$\downarrow$），`SIM-o` 为 `WavLM-large` 与真实参考余弦（$\uparrow$），未公开项标 `N/A`。洁净集趋近饱和，2026 年须同步辅以 **CV3-Eval**（`2505.17589`）与 **InstructTTSEval**（`2506.16381`）。

| 模型（参数） | 架构路线 | EN（WER / SIM-o） | ZH（CER / SIM-o） | `test-hard` CER | 出处与许可要点 |
|---|---|---|---|---|---|
| **Human（真人参考）** | 真实录音基线 | `2.14%` / `0.734` | `1.26%` / `0.755` | `N/A` | 官方基线 |
| **Seed-TTS**（闭源） | AR + Diffusion | `2.25%` / **`0.762`** | `1.12%` / **`0.796`** | `7.59%` | `2406.02430` 表 1，困难集见下方 VoxCPM2 报告表 3 |
| **MiniMax-Speech**（闭源） | AR + Flow-VAE | `1.65%` / `0.692` | `0.83%` / `0.783` | `N/A` | `2505.07916` [表 1](https://arxiv.org/html/2505.07916v1) 将中文列称为 WER，图 33 和本表沿用 [VoxCPM2 表 3](https://arxiv.org/html/2606.06928v1) 的 CER 列名，两表同报 0.83% |
| **Voxtral-4B-TTS**（4.0B） | AR 语义 + 流匹配 | **`1.23%`** / `0.628` | `N/A` | `N/A` | `2603.25551`（**NC `L03`**） |
| **Qwen3-TTS-12Hz**（1.7B） | 12.5 Hz 双轨 AR | `1.24%` / `N/A` | `0.77%` / `N/A` | `N/A` | `2601.15621`（**Apache-2.0**） |
| **CosyVoice 3**（1.5B） | AR + 因果 CFM | `2.21%` / `0.720` | `1.12%` / `0.781` | `5.83%` | `2505.17589`（表 4；**Apache-2.0**）；另见 `2601.15621` 表 5 |
| **CosyVoice 3**（1.5B，RL） | AR + 因果 CFM + RL | **`1.45%`** / `0.695` | **`0.71%`** / `0.775` | **`5.66%`** | `2505.17589`（表 4；**Apache-2.0**） |
| **IndexTTS 2**（1.5B） | AR T2S + NAR S2M | `2.23%` / `0.706` | `1.03%` / `0.765` | `7.12%` | 模型 `2506.21619`（`L10`），分数见下方 VoxCPM2 报告表 3 |
| **F5-TTS**（0.3B） | NAR DiT + OT-CFM | `1.83%` / `0.647` | `1.56%` / `0.741` | `8.67%` | `2410.06885`（**NC `L05`**） |
| **Chatterbox-Flash**（0.5B） | 8 步块扩散 | `1.96%` / `0.704` | `N/A` | `N/A` | `2605.30748`（MIT 谱系） |
| **MaskGCT**（~1.0B） | 两阶段掩码生成 | `2.62%` / `0.714` | `2.27%` / `0.774` | `N/A` | `2409.00750` |
| **VoxCPM2**（2.0B，第 17 章） | 无 Tokenizer 48k DiT | `1.84%` / `0.753` | `0.97%` / `0.795` | `8.13%` | `2606.06928`（**Apache-2.0**） |

> 注：`CosyVoice 3` 两行同取自 `2505.17589` 表 4（SEED test-zh / test-en / test-hard，`SIM-o` 为 WavLM 口径），未标 RL 者为 1.5B 原始 checkpoint；`2601.15621` 表 5 的 `CosyVoice 3` 列（ZH `0.71%` / EN `1.45%`）与本表 RL 行一致。`Chatterbox-Flash` 流式模式 EN WER 达 `1.73%`。

#### 定量表 5B：复杂表现力（EmergentTTS-Eval）与分布保真（TTSDS2）补充锚点

仅看朗读式 `Seed-TTS-Eval` 会掩盖情感起伏、疑问句升调与副语言短板。以下两项互补评测分别检验高难表现力与跨域真人相关性：

> **列序提醒**：`EmergentTTS-Eval` 表 1 的列序为 Emotions → Foreign Words → Paralinguistics → Complex Pronunciation → Questions → Syntactic Complexity → Overall；官方仓库榜把 Overall 放在最前，引用时勿混。

1. **EmergentTTS-Eval**（`arXiv:2505.23009`）：以 LALM 为裁判，相对 `gpt-4o-mini-tts` 基线（Alloy $= 50.00\%$）计算胜率（$\uparrow$）：
   - **GPT-4o-audio-preview**（强提示 Ballad）：情感 **$88.84\%$**、外语词 $60.17\%$、副语言 **$82.14\%$**、复杂发音 $40.40\%$、疑问句 **$56.96\%$**、句法 $59.53\%$、总胜率 **$65.17\%$**；
   - **Qwen2.5-Omni**（强提示 Chelsie）：情感 $41.60\%$，疑问句 **$51.78\%$**；
   - **MiniMax `speech-02-hd`**（仓库榜，Gemini 2.5 Pro 05-06 裁判，`English_expressive_narrator`）：情感 $40.86\%$，疑问句 $47.32\%$；
   - **ElevenLabs Multilingual v2**（Brian 音色）：情感 $30.35\%$、外语词 $35.53\%$、副语言 $45.53\%$、复杂发音 $14.48\%$、疑问句 $39.46\%$、句法 $35.53\%$、总胜率 $33.89\%$；
   - **Sesame CSM-1B**：情感 $7.32\%$，疑问句 $31.78\%$，总胜率 $15.96\%$，说明缺显式强情感指令的会话小模型在极端情绪上仍弱于大型全模态模型。
2. **TTSDS2 跨听测分布评测**（`arXiv:2506.19441`）：汇集 200 名听众逾 $11{,}000$ 条评分，横跨洁净、噪声、野外与儿童四域。在 16 种客观指标中，仅 **TTSDS2** 在全部四域的 MOS、CMOS、SMOS 均达 Spearman $\rho > 0.50$（均值 $\rho = \mathbf{0.67}$）。同面板带 $95\%$ 置信区间的真人静态得分中：**F5-TTS** 为 $\mathrm{MOS} = 3.33 \pm 0.14$（$\mathrm{CMOS} = -0.34 \pm 0.18$），**MaskGCT** 为 $\mathrm{MOS} = 3.28 \pm 0.14$（$\mathrm{CMOS} = -0.17 \pm 0.17$），**Fish Speech** 为 $\mathrm{MOS} = 3.24 \pm 0.15$（$\mathrm{CMOS} = -0.43 \pm 0.21$）——三者置信区间高度重叠，印证跨面板直接比较绝对 MOS 毫无统计意义（音频评测红线 1）。

<a name="sec-5-2-5"></a>

### 5.2.5 失效边界

> **本节失效边界**：非自回归 OT-CFM 与 MaskGCT 虽然彻底消除自回归复读死循环，但必须预先估计整句总时长，一旦语速或总帧数预估偏差过大就会出现硬性抢读或拖腔；同时标准双前向 CFG 使推理算力翻倍，且当 $w_{\mathrm{cfg}} > 3.5$（或 Sway 系数在晚分叉流场上错误偏向负极端）时，会诱发明显的共振峰过冲与高频金属削波失真。

---

<a name="sec-5-3"></a>

## 5.3 前 TTS 文本卫生层：口语改写、多音字 G2P 与禁用 token 屏蔽

许多工程师花费数周把 TTS 声学模型的 `Seed-TTS-Eval` 字错率压到 $1\%$ 以下，一上线接入真实大语言模型却立刻口碑崩盘：模型把 `**重要提示**` 逐字念成“星号星号重要提示星号星号”，把 Markdown 表格竖线读成一串杂音，把 `https://example.com/docs/tts` 拼读半分钟，或者把“行业”念成“xíng yè”。**生产级语音系统一半以上的尴尬播报，根源不在声学解码器，而在 LLM 与 TTS 之间失守的文本卫生边界。**

<a name="sec-5-3-1"></a>

### 5.3.1 物理与信息论直觉：书面视觉排版符号与口语线性流的结构冲突

大语言模型在海量网页、代码与学术文档上预训练，天生偏好用**二维视觉语法**组织信息：标题 `#`、粗体 `**`、表格 `|`、代码块 `` ``` ``、LaTeX 公式与裸 URL 在屏幕上赏心悦目，却没有任何对应发声动作。语音则是一维不可回看的线性时间流。如果直接把书面 Markdown 送入流式 TTS，就像让广播员照着网页 HTML 源码一字不漏地朗读标签，既破坏听众工作记忆，又会触发声学模型从未见过的 token 分布，进而诱发第 5.1 节分析的熵峰跳词。

<a name="sec-5-3-2"></a>

### 5.3.2 三层防御体系：原生口语对齐、解码期 `forbidden_tokens` 屏蔽与两阶段文本规整

现代工业 Voice Agent 不再把文本清理寄托在脆弱的几行正则表达式上，而是自上游到下游构建三层纵深防御：

1. **上游原生口语对齐——`Ready to Speak`（Thonet et al., EMNLP 2026，`arXiv:2609.01246`）**：与其让 LLM 先写出满屏 Markdown 再由后处理硬砍（经常破坏语义连贯性），不如在对齐阶段直接教会 LLM 生成“天生适合朗读”的口语回答。NAVER LABS Europe 提出 **CORA**（点单）与 **Recipe**（菜谱）口语偏好数据集，并评估已有的**特征感知采样与微调（FaST）**如何兼顾回答有用性与可解释口语特征（缩写密度、数字口语化、句式流畅度），从源头压低非口语文本比例。
2. **中游解码期硬门禁——`forbidden_tokens` Logits 屏蔽**：即使做了口语提示或微调，长尾采样下 LLM 仍可能偶发吐出 `*`、`#`、`` ` ``、`|`、`[`、`]` 等排版符号。在开源与自托管语音助手推理栈（如 **MiniCPM-o 4.5** `arXiv:2604.27393`、vLLM 与自定义 logits 处理器）中，工程标配是在每步 Softmax 之前维护一张禁用 token 表 $\mathcal{F}$，把全部不可发声排版 token 的 logits 强制置为 $-\infty$，在数学上实现**零泄漏硬保证**。
3. **下游非标准词规整（TN）与流式切句**：面对合法数字与实体——如日期 `2026-12-07`、货币 `$1,250.50` / `¥98.5`、百分比 `15.5%`、版本号 `v2.5` 与代码段——系统按延迟预算选择两条规整路线：
   - **确定性加权有限状态机（WFST）**：把 `$1.5k → 一千五百美元` 这类展开规则编译成状态转移图，输入字符逐格查表输出，如开源 **WeTextProcessing**（工具包见 GitHub；ASR 侧免后处理对照见 CPPF `arXiv:2309.07413`），微秒级延迟且完全可审计，但歧义缩写维护成本高；
   - **少样本神经/LLM 文本规整**：延续 NVIDIA GPT-TN（`arXiv:2309.13426`）思路，**`PolyNorm`**（EMNLP Industry 2025，`arXiv:2511.03080`）利用少样本 LLM 统一多语种非标准词口语展开，在复杂上下文歧义（如 `"1/2"` 读“二分之一”还是“一月二日”）上显著优于静态规则图；
   - **流式切句的延迟–韵律权衡**：为压低首包延迟，流式管线常在仅收到前 $4\sim 8$ 词（中文约 $8\sim 15$ 字）时即刷出首块送入 TTS；然而提前切句会截断右侧语境，使模型在未见到句末问号“？”或后续搭配词前就锁定语调与多音字读音，显著劣化疑问句升调与跨词消歧精度。

<a name="sec-5-3-3"></a>

### 5.3.3 零跳步数学推导：`forbidden_tokens` 精确重归一化与 `g2pW` 候选掩码多音字消歧

#### 1. 解码期 `forbidden_tokens` 屏蔽的精确重归一化恒等式

设语言模型在当前步输出原始 logits 向量 $\mathbf{z} \in \mathbb{R}^{V}$，原始温度 Softmax 分布为 $P_{\mathrm{raw}}(k) = \exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}$，禁用 token 集合为 $\mathcal{F} \subsetneq \{1, \dots, V\}$，记禁用集合原本占据的总概率质量为 $P_{\mathcal{F}} = \sum_{j \in \mathcal{F}} P_{\mathrm{raw}}(j) < 1$。

施加硬屏蔽 $\tilde{z}_k = -\infty\ (\forall k \in \mathcal{F})$ 且 $\tilde{z}_k = z_k\ (\forall k \notin \mathcal{F})$ 后，对任意合法 token $k \notin \mathcal{F}$，新分布逐步推导如下：

$$\begin{aligned}
P_{\mathrm{masked}}(k)
&= \frac{\exp(\tilde{z}_k / T_{\mathrm{temp}})}{\sum_{j \notin \mathcal{F}} \exp(z_j / T_{\mathrm{temp}}) + \sum_{j \in \mathcal{F}} \exp(-\infty)} \\
&= \frac{\exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}}{\bigl(Z_{\mathrm{raw}} - \sum_{j \in \mathcal{F}} \exp(z_j / T_{\mathrm{temp}})\bigr) / Z_{\mathrm{raw}}} \\
&= \frac{P_{\mathrm{raw}}(k)}{1 - P_{\mathcal{F}}}, \qquad P_{\mathrm{masked}}(j) = 0 \quad (\forall j \in \mathcal{F})
\end{aligned} \tag{5-17}$$

式 (5-17) 揭示一条极佳的工程性质：**`forbidden_tokens` 屏蔽不仅保证禁用符号泄漏率严格为零，而且严格保持所有合法口语 token 之间的相对概率比值 $P_{\mathrm{masked}}(k_1)/P_{\mathrm{masked}}(k_2) = P_{\mathrm{raw}}(k_1)/P_{\mathrm{raw}}(k_2)$ 不变**，不会扭曲原本的语言语义排序。

**极小手算与实验核验（`E05-11`）**：设 6 词微型词表，其中口语 token 为 `你好`（$z=2.4$）与 `世界`（$z=1.8$），四个禁用 Markdown 符号为 `**`（$z=3.1$）、`#`（$z=1.5$）、```` ``` ````（$z=0.9$）与 `|`（$z=1.2$），温度 $T_{\mathrm{temp}}=1.0$。

未屏蔽时，粗体符 `**` 反而占据最高 logit，四个禁用符共夺去 $P_{\mathcal{F}} = \mathbf{65.532\%}$ 概率，`你好` 仅占 $22.255\%$。施加式 (5-17) 后，禁用集合概率精确归零，`你好` 概率精确抬升至 $0.22255 / (1 - 0.65532) = \mathbf{64.566\%}$，数值误差仅 $5.55 \times 10^{-17}$。

**退化极限自检**：当 $\mathcal{F} = \varnothing$ 时，$P_{\mathcal{F}}=0$，严格还原原始分布；当所有 token 被误加入 $\mathcal{F}$ 时分母为零，推理引擎必须抛出异常而非静默输出 `NaN`。

#### 2. 中文多音字消歧：`g2pW` 条件加权 Softmax 与内联拼音修补

中文语音合成的高频失效点在于多音字，例如“行”（*háng/xíng*）、“长”（*zhǎng/cháng*）、“重”（*zhòng/chóng*）与“乐”（*yuè/lè*），以及英文同形异音词（如 `read`、`lead`）。若在全量 1,300 余个汉语带调音节词表 $\mathcal{P}_{\mathrm{all}}$ 上做无约束 Softmax，模型在生僻语境下甚至会预测出该汉字根本不存在的非法读音。

**`g2pW`**（Chen et al., `arXiv:2203.10430`）在预训练 BERT 语境隐状态 $\mathbf{h}_i$ 之上引入字符专属**合法候选掩码** $\mathcal{C}(c_i) \subseteq \mathcal{P}_{\mathrm{all}}$ 与条件先验权重 $w_{c_i, p} \ge 0$，将多音字读音后验严格约束在合法候选集合内：

$$P_{\mathrm{g2pW}}\!\left(p \;\middle|\; \mathbf{h}_i, c_i\right) = \frac{\mathbb{I}[p \in \mathcal{C}(c_i)]\, w_{c_i, p}\exp\!\left(\mathbf{u}_p^\top \mathbf{h}_i\right)}{\sum_{q \in \mathcal{C}(c_i)} w_{c_i, q}\exp\!\left(\mathbf{u}_q^\top \mathbf{h}_i\right)} \tag{5-18}$$

将分子改写为 $\exp(\mathbf{u}_p^\top \mathbf{h}_i + \ln w_{c_i, p})$ 可见，$\ln w_{c_i, p}$ 充当字符专属的可学习对数先验偏置：默认压制生僻古音或低频异读，仅当 BERT 语境打分 $\mathbf{u}_p^\top \mathbf{h}_i$ 足够强时才翻盘覆盖；`E05-12` 为聚焦掩码机制取均匀先验 $w_{c_i,p}=1$。

实验 `E05-12` 在测试句“银行行业并行执行重要重建任务，校长在漫长音乐会上感到快乐”上，通过上下文规则准确标注全部 10 处多音字，正确区分“银行/行业”（*háng*）与“并行/执行”（*xíng*）以及“重要”（*zhòng*）与“重建”（*chóng*）。

在 6 音节微型分类头上对照可见：当无约束 Softmax 在非法音节 4 上飙出最高 logit（$3.6$）时，分配给非法读音的概率高达 **$74.85\%$** 且预测出错；施加式 (5-18) 的候选掩码后，非法读音概率严格归零，模型精准命中合法候选 `háng`（索引 2）。

然而，面对训练语料未曾收录的**新造品牌名、罕见姓氏或古诗词异读**（如“重轻科技”要求读作 *chóng*、“长林工作室”要求读作 *zhǎng*），任何统计或大模型 G2P 都可能失手。因此 CosyVoice 3 与 IndexTTS 等工业引擎普遍支持**混合字素 + 内联拼音/CMU 音素修补（Inline Phoneme Inpainting）**：允许业务方在文本中局部嵌入 `重[chóng]轻科技与长[zhǎng]林工作室`（实验 `E05-13`），前端解析器在保持展示文本无损的同时，将指定字位强制覆盖为精确音素，无需重新微调模型权重。

<a name="sec-5-3-4"></a>

### 5.3.4 配套图示导读与完整清洗验证

![图108 前 TTS 文本卫生四级管线：口语对齐、forbidden_tokens 屏蔽、NSW 规整与多音字修补](../figures/fig108_concept_pre_tts_text_hygiene.png)

**三步读懂图 108**：

1. **先看最左红色灾难栏**：`**重点**` 读星号、`$1.5k` 逐字拼、`银行行长` 误读 *xíng*、`https://…` 冗余拼读——这些都源于书面二维排版直接撞进一维语音流。
2. **沿中间四步 `① → ④` 追踪治理链**：`①` 解码期 `forbidden_tokens` 把 `* / # / |` 的 logit 置 $-\infty$；`②` NSW 口语规范化将 `$1.5k`、`2026/12`、`3.14%` 转为自然读法；`③` `g2pW` 结合行内拼音 `[háng][zhǎng]` 消歧多音字；`④` 流式韵律分句把首块压在 8–15 字保住低 TTFA。
3. **扫一眼底部双向对称条**：第 4 章 `ASR Post-ITN`（口语 $\to$ 书面）与本章 `Pre-TTS`（书面 $\to$ 口语）互为逆管线，必须成对设计。

实验 `E05-10` 对一段混合标题、粗体、版本号、双币种、表格、URL 与代码块的真实 LLM 输出执行清洗，把 **$23$ 个不可发声视觉符号清零至 `0`**（清洗前后对照如下）：

```text
清洗前: ## 报价汇总 | **Qwen3-TTS** v2.5 降价 `15.5%`，单价 $1,250.50 ... https://example.com ... ```python ...```
清洗后: 报价汇总。截至 二零二六年十二月七日，Qwen3-TTS 第二点五版 降价 百分之十五点五，单价 一千二百五十点五美元 ...
```

<a name="sec-5-3-5"></a>

### 5.3.5 失效边界

> **本节失效边界**：解码期 `forbidden_tokens` 硬屏蔽虽能彻底杜绝 Markdown 与表格符号泄漏，但若过度封禁数学算符或标点，会损害后端需要同步展示屏幕富文本或工具 JSON 参数的多用途对话界面（工程上应分离“展示文本流”与“播报口语流”）；而静态词典规则 G2P 在无词表覆盖的罕见人名、地名与方言专词上必然回退到默认先验读音，需配合上下文神经模型（`g2pW` / LLM）与内联音素修补机制联合防护。

---

<a name="sec-5-4"></a>

## 5.4 副语言情感控制、多人对话合成、声音编辑与发音评测（CAPT）

当系统已经能够“读准字、像本人、不念乱码”之后，区分“普通语音播报”与“真正有温度的人类沟通”的分水岭在于四项高阶能力：**解耦可控的情感副语言**、**有来有往的多人播客对话**、**无缝隙的局部语音编辑**，以及反向服务于教育与声乐评估的**发音与歌唱质量评测**。

<a name="sec-5-4-1"></a>

### 5.4.1 物理与信息论直觉：声学解耦如何让“谁在说”“说什么”“怎么说”互不串台？

普通零样本克隆把参考音频里的音色、语调、情绪和语速揉进同一段声学提示，往往牵一发而动全身：想让一位温和的客服音色用惊喜语气说话，却不小心把惊喜参考音频里的另一位陌生人嗓音也克隆了过来。**因子分解表征（Factorized Representation）**的核心直觉，是在潜空间里把语音拆进彼此正交的独立抽屉——**语言内容、韵律情感、说话人音色与细粒度声学细节**——使更改“情感抽屉”时，“音色抽屉”纹丝不动。

代表性的 **NaturalSpeech 3**（Microsoft，`arXiv:2403.03100`）提出 **FACodec**，在音素、$f_0$/能量与说话人监督瓶颈上叠加**梯度反转层（GRL）**：前向传播保持恒等，反向传播时把梯度乘以 $-\lambda$。当说话人分类器试图从“内容抽屉”偷猜说话人身份时，负梯度会迫使内容编码器故意“骗过”分类器，从而把残留音色彻底挤出内容向量。

**Vevo**（Zhang 等，ICLR 2025，`arXiv:2502.07243`）与 **Vevo2**（`arXiv:2508.16332`）进一步借助自监督码本信息瓶颈解耦内容、风格与音色，无需强标注即可统一风格可控 TTS、声音转换与免乐谱歌声生成（权重继承 Emilia **CC-BY-NC-4.0**）。为定量检验解耦是否成功，我们对标准化后的内容矩阵 $\tilde{\mathbf{Z}}_c$、韵律矩阵 $\tilde{\mathbf{Z}}_p$ 与音色矩阵 $\tilde{\mathbf{Z}}_s$ 计算归一化互相关矩阵 Frobenius 范数与线性岭回归预测解释方差 $R^2$：

$$\|\mathbf{R}_{ab}\|_F^{\mathrm{norm}} = \frac{1}{\sqrt{d_a d_b}}\left\|\frac{1}{N}\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_b\right\|_F \in [0, 1], \qquad R^2(a \to b) = 1 - \frac{\|\tilde{\mathbf{Z}}_b - \tilde{\mathbf{Z}}_a \hat{\mathbf{W}}_{a\to b}\|_F^2}{\|\tilde{\mathbf{Z}}_b\|_F^2} \tag{5-19}$$

在实验 `E05-14` 中，未解耦的强耦合表征跨子空间平均互相关范数高达 $0.3741$，线性探针仅凭内容向量就能预测出 $R^2 = \mathbf{75.90\%}$ 的韵律/音色方差；而经正交因子分解后，跨子空间平均 $R^2$ 骤降至 $\mathbf{3.81\%}$（泄漏削减 **$94.98\%$**），从根源上支撑了 IndexTTS 2 式“跨参考音色-情感任意混搭”。

> **试听指南 [合成机理听觉示意]（Group A：副语言情感控制对比，共享导出增益 `0.8712`）**：播放前请调低设备音量。由 [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py) 合成，三段 $16\ \mathrm{kHz}$ 单声道 WAV 保持完全相同的四元音内容骨架（`/a/ → /i/ → /e/ → /o/`），仅操纵基频 $f_0$、语速、谐波亮度与 `1200 Hz` 低通气声，且**严格共享单一导出增益 `0.8712`**，完整保留悲伤语气的真实响度回落：

| 试听文件（16 kHz） | 时长 / 语速 | 基频 $f_0$ | RMS / Peak（dBFS） | 精确时间段听辨提示 |
|---|---|---|---|---|
| [ch06_prosody_neutral.wav](../codes/chapters/ch06/audio/ch06_prosody_neutral.wav) | `2.40 s` / `1.00×` | `148 Hz` | `-13.87` / `-3.57` | `0.0–2.4 s` 四元音平稳推进，尾段 `1.8–2.4 s` 轻微句末下倾（质心 `1,744 Hz`） |
| [ch06_prosody_happy_high_f0.wav](../codes/chapters/ch06/audio/ch06_prosody_happy_high_f0.wav) | `1.92 s` / `1.25×` | `228 Hz` | `-11.39` / `-1.41` | 全段提速 `25%` 且响度高 `+2.5 dB`，留意 `0.5–1.5 s` 宽幅升调起伏与明亮高频 |
| [ch06_prosody_sad_slow.wav](../codes/chapters/ch06/audio/ch06_prosody_sad_slow.wav) | `3.20 s` / `0.75×` | `108 Hz` | `-17.50` / `-5.47` | 拉长至 `3.2 s` 且响度低 `-3.6 dB`；`2.0–3.2 s` 尾音伴随柔和低通气声（质心 `975 Hz`） |

> **听完带走什么**：同样的四元音内容骨架，仅靠解耦后的韵律参数（语速 `0.75×–1.25×`、基频 `108–228 Hz` 与气声滚降）就能呈现截然不同的情绪唤醒度；这也解释了为何因子分解（如 `FACodec` / `Vevo`）必须把韵律抽屉与内容抽屉彻底拆开。

<a name="sec-5-4-2"></a>

### 5.4.2 多人对话与播客合成：轮次重叠、话轮转换偏移与跨轮基频协同

把单句 TTS 逐句生成后中间硬塞 $500\ \mathrm{ms}$ 静音拼成播客，听众三秒钟就能听出机械感。真实人类对话包含三大声学规律：**非对称话轮转换偏移（FTO）**（自然接话约 $150\sim 250\ \mathrm{ms}$，附和回馈与打断则呈**负 FTO 重叠**）、**内联非语言发声**（笑声、叹气、咳嗽）以及**跨轮韵律协同**——说话人 2 的语速与基频会向说话人 1 刚说完的话语产生适度靠近。

2025～2026 年的多人对话合成引擎直接把完整多轮脚本与历史音频放进统一序列建模：

- **Sesame CSM**（基于 Mimi 分离 RVQ 与双层 Llama AR）：将过去多轮的文本转写与历史音频 token 一并送入上下文，使当前回复的语气停顿自然承接前文对话氛围；
- **Dia / Dia2**（1.6B 离线 / 2B 流式 Mimi 解码器）：在单次生成序列内原生支持 `[S1]`、`[S2]` 角色切换与 `(laughs)`、`(sighs)` 等副语言标记；
- **FireRedTTS-2**（`arXiv:2509.02020`）：以 $12.5\ \mathrm{Hz}$ 文本-语音交错双 Transformer 统筹长时多说话人播客与低延迟对话机器人；第 17 章分别介绍 **VibeVoice**（`2508.19205`）的连续语音 tokenizer 与最长 90 分钟、最多 4 人的播客，以及 **VoxCPM2**（`2606.06928`）无需外部离散语音 tokenizer 的 48 kHz 重建路线。

在数学上，记第 $m$ 轮的计划时长为 $D_m = N_{\mathrm{words},m} / (R_0 \cdot \gamma_m)$，相对前一主话轮结束时刻 $t_{\mathrm{end}}^{\mathrm{prev}}$ 的话轮偏移为 $\mathrm{FTO}_m$，则第 $m$ 轮起止时刻与跨说话人基频协同模型可写为：

$$t_{\mathrm{start}}^{(m)} = \max\!\left(0,\; t_{\mathrm{end}}^{\mathrm{prev}} + \mathrm{FTO}_m\right), \qquad f_0^{(m),\mathrm{eff}} = (1 - \alpha_{\mathrm{ent}}) f_0^{(m),\mathrm{base}} + \alpha_{\mathrm{ent}} f_0^{(m-1),\mathrm{eff}} \quad (\mathrm{spk}_m \ne \mathrm{spk}_{m-1}) \tag{5-20}$$

其中 $\mathrm{FTO}_m > 0$ 代表自然停顿间隔，$\mathrm{FTO}_m < 0$ 代表附和回馈或打断重叠；协同系数 $\alpha_{\mathrm{ent}} \in [0, 0.35]$ 既能带来融洽的语调呼应，又避免双方基频趋同引发音色混淆。

实验 `E05-15` 设 S1 基准 $135\ \mathrm{Hz}$、S2 基准 $215\ \mathrm{Hz}$、$\alpha_{\mathrm{ent}} = 0.25$，调度含 $-700\ \mathrm{ms}$ 附和与 $-260\ \mathrm{ms}$ 打断的四轮播客。总长 $7{,}146.1\ \mathrm{ms}$ 中重叠占 $831.4\ \mathrm{ms}$（**$11.63\%$**），跨轮基频平滑移至 $195.0\ \mathrm{Hz}$ 与 $150.0\ \mathrm{Hz}$，保留 $45\ \mathrm{Hz}$ 音色区隔。

![图109 多人对话与播客合成的 A/B 双平行声轨负 FTO 重叠调度与跨轮基频协同对照](../figures/fig109_concept_podcast_dialogue_prosody.png)

**三步读懂图 109**：

1. **先看顶栏三步引擎（`① → ③`）**：输入带 `[A]`/`[B]` 角色与 `(笑声)` 副语言标记的双人剧本，经跨轮联合 KV 历史与超低帧率主干（`VibeVoice / CSM / Dia`），用公式 (5-20) 同步锚定 A（`135 Hz`）与 B（`215 Hz`）的跨轮基频协同。
2. **再看中栏 `(a)` 传统单句拼接基线**：轨 A 与轨 B 之间严格零重叠（`FTO 恒 > 0`），轮次之间硬塞死板静音间隙，且每轮基频在 `135 Hz` 与 `215 Hz` 之间僵硬阶跃。
3. **重点对比底栏 `(b)` 统一对话模型双平行声轨**：Speaker A 与 Speaker B 两条平行声轨上清晰出现**三段彩色阴影负 FTO 重叠带**——`附和重叠 (-700 ms)`（B 插话“嗯”）、`笑声抢话 (-260 ms)`（B 带笑接话）与`吸气接话重叠`，整段重叠占比 `11.6%`；最底部的协同 $f_0$ 曲线则由刚性阶跃变为柔和互相靠近（A `135→150 Hz`、B `215→195 Hz`）。

<a name="sec-5-4-3"></a>

### 5.4.3 零样本声音转换与文本引导语音编辑（Vevo / Seed-VC / Step-Audio-EditX / VoiceCraft）

生产录音中经常出现“只改一句话里的两个词”“保留演员节奏但更换音色或情绪”的需求，演化出零样本声音转换（VC）与文本/指令语音编辑两条主线：

- **零样本声音转换（Voice Conversion, VC）**：核心目标是剥离源说话人音色、保留内容与韵律，工程路线已从特征瓶颈与免训练近邻替换演进至扩散/流匹配低延迟换声（商用前注意 `Seed-VC` 的 `GPL-3.0` 强传染条款 `L23`，见[第 1 章 §1.4.5](01_problem-definition.md#sec-1-4-5)）。完整论文与源码清单见下方折叠块及 [HB-02 ASR、TTS 与全模态模型源码手册](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)。

<details>
<summary>📚 扩展阅读：零样本声音转换（VC）多论文谱系与许可预警（点击展开）</summary>

- **零样本声音转换（Voice Conversion, VC）**：保留源语音内容与韵律，仅置换说话人音色。**FreeVC**（`arXiv:2210.15418`）借 WavLM 信息瓶颈与频谱缩放增强剥离源说话人特征；**kNN-VC**（Baas 等，`arXiv:2305.18975`，MIT）给出极简免训练对照——直接把源语音 WavLM 第 6 层帧向量替换为目标说话人特征库中的 $k$ 近邻平均再送入 HiFi-GAN；**OpenVoice**（`arXiv:2312.01479`）以可逆流音色转换器实现瞬时跨语种换声；**Vevo / Vevo2**（`arXiv:2502.07243`、`arXiv:2508.16332`）以自监督码本信息瓶颈统一口音转换、情绪模仿与歌声换声。**Seed-VC**（Liu，`arXiv:2411.09943`）结合扩散 Transformer 与条件流匹配实现低延迟语音/歌声转换，但**商业合规硬预警（`L23`）**：`Plachtaa/seed-vc` 采用 **`GPL-3.0` 强 Copyleft 许可**。用于闭源产品前，要按具体链接和分发方式核查许可义务，另行评估进程隔离或替换组件的方案。

</details>
- **文本引导与指令式语音编辑**：传统严格因果 AR 模型只能看到编辑区左侧历史，无法看见右侧延续波形，导致编辑区右边界出现突兀音高断层。**VoiceCraft**（Peng 等，`arXiv:2403.16973`；注意其预训练权重为 **CPML 非商用许可 `L24`**）提出巧妙的**token 重排（Token Rearrangement）**机制：把原声学网格 $\mathbf{C}_{0:T}$ 拆为左上下文 $\mathbf{L} = \mathbf{C}_{0:a}$、待改区间 $\mathbf{E} = \mathbf{C}_{a:b}$ 与右上下文 $\mathbf{R} = \mathbf{C}_{b:T}$，推理前将待改区间挪到序列最末尾：

$$\tilde{\mathbf{C}}_{\mathrm{VC}} = \bigl[\,\mathbf{L},\; \langle\mathrm{MASK}\rangle,\; \mathbf{R},\; \langle\mathrm{MASK}\rangle,\; \mathbf{E}_{\mathrm{new}},\; \langle\mathrm{END}\rangle\,\bigr] \tag{5-21}$$

用一句 7 词中文直观看懂这一巧妙重排（把 2 词替换为 3 词）：

```text
原始音频 : [我 很 喜欢]  | 昨天的 咖啡 |  [味道 不错]   (左文 L | 待改 E | 右文 R)
重排输入 : [我 很 喜欢] <M> [味道 不错] <M> ──▶ 因果 LM 在末尾自回归生成 [今天的 抹茶 拿铁] <END>
贴回输出 : [我 很 喜欢]  [今天的 抹茶 拿铁]  [味道 不错]  (左右未改区逐 token 无损!)
```

这样，一个**纯因果自回归 Transformer**在末尾生成变长 $\mathbf{E}_{\mathrm{new}}$ 时，左侧因果视野已同时装下完整的 $\mathbf{L}$ 与 $\mathbf{R}$（实验 `E05-16` 在 10 帧网格上验证双向视野与无损回环）。

后续生态从纯文本增删拓展至声学平滑与自然语言副语言编辑：**FluentEditor / FluentEditor2**（`arXiv:2309.11725`、`arXiv:2410.03719`）显式建模多尺度声学与全局韵律一致性以抹平编辑缝隙；**SSR-Speech**（`arXiv:2409.07556`）叠加推理期 CFG 与内嵌水印编解码器以支持防伪溯源（水印与局部伪造定位见第 16 章）。

面向高层表现力编辑，**Step-Audio-EditX**（Yan 等，`arXiv:2511.03601`，**Apache-2.0**）以 3B 音频大模型配合大间隔合成强化学习，无需外挂风格嵌入即可按自然语言指令迭代修改情绪、语速、笑声与副语言爆发。歌唱合成如 **DiffSinger**（`2105.02446`）与全曲模型 **YuE2**、**ACE-Step 1.5** 归口第 8 章。

<a name="sec-5-4-4"></a>

### 5.4.4 `[★★ 进阶选读]` 计算机辅助发音评测（CAPT）：无切分 CTC-GOP、诊断式 LLM 与歌唱质量评价

> **ASR↔TTS 闭环桥接与选读定位**：发音评测在算法底层属于**识别对齐诊断**，直接复用[第 4 章 §4.1–§4.2](04_asr-translation-speaker.md#sec-4-1) 的 CTC 前向–后向格点与强制对齐原理；将其安放在本章发声模块末尾，正是为了打通“人类学习者纠音”与“TTS 合成发音/多音字闭环质检”的同一把声学标尺。首遍学习通用 TTS 工程主线时可先跳过，直接进入 §5.5。

发声生成的镜像任务是**自动评价学习者发得准不准**。传统**发音优度（Goodness of Pronunciation, GOP）**依赖隐马尔可夫或强制对齐器先把学习者语音切分为每个音素的硬起止帧 $[t_1, t_2)$，再计算目标音素 $p$ 相对每帧最优竞争音素的平均对数后验差：

$$\mathrm{GOP}_{\mathrm{FA}}(p;\, t_1, t_2) = \frac{1}{t_2 - t_1}\sum_{t=t_1}^{t_2-1}\left(\ln P(p \mid \mathbf{x}_t) - \max_{q \in \mathcal{V}} \ln P(q \mid \mathbf{x}_t)\right) \le 0 \tag{5-22}$$

#### 1. 强制对齐陷阱与无切分 CTC-GOP（`GOP-SF`）零跳步推导

式 (5-22) 存在致命软肋：**学习者本身发音不准或语速变化时，强制对齐边界 $[t_1, t_2)$ 最容易发生偏移**。一旦偏移哪怕一两帧，真实正确发音的音素窗口就会混入相邻音素帧，导致 $\mathrm{GOP}_{\mathrm{FA}}$ 暴跌并错判为发音错误。此外，现代 CTC 声学编码器的后验呈极度尖峰状（大部分帧输出空白符 $\varnothing$），经典帧平均法在 CTC 上几乎失效。

Cao 等人（IEEE TASLP 2025，`arXiv:2507.16838`）提出**无切分 CTC 发音优度（Segmentation-Free GOP, `GOP-SF`）**，彻底摒弃硬帧切分。

回顾[第 4 章 §4.1.1](04_asr-translation-speaker.md#sec-4-1-1) 的 CTC 扩展标签 $\mathbf{y}' = (\varnothing, y_0, \varnothing, \dots, y_{U-1}, \varnothing)$（长度 $S = 2U+1$），设帧级对数发射概率为 $\ell_{t, k} = \ln P(k \mid \mathbf{x}_t)$，定义对数空间前向变量 $\alpha_t(s)$ 与不含当前帧发射的后向变量 $\beta_t(s)$（越界状态取 $-\infty$，不写作对数空间的 $0=\ln 1$）：

$$\begin{aligned}
\alpha_t(s) &= \ell_{t, y'_s} + \mathrm{logsumexp}\!\Bigl(\alpha_{t-1}(s),\; \alpha_{t-1}(s-1),\; a_{t-1}^{\mathrm{skip}}(s)\Bigr), \\
\beta_t(s) &= \mathrm{logsumexp}\!\Bigl(\beta_{t+1}(s) + \ell_{t+1, y'_s},\; \beta_{t+1}(s+1) + \ell_{t+1, y'_{s+1}},\; b_{t+1}^{\mathrm{skip}}(s)\Bigr), \\
a_{t-1}^{\mathrm{skip}}(s) &= \begin{cases}
\alpha_{t-1}(s-2), & \text{if } s \ge 2 \wedge y'_s \ne \varnothing \wedge y'_s \ne y'_{s-2}, \\
-\infty, & \text{otherwise},
\end{cases} \\
b_{t+1}^{\mathrm{skip}}(s) &= \begin{cases}
\beta_{t+1}(s+2) + \ell_{t+1, y'_{s+2}}, & \text{if } s \le S-3 \wedge y'_{s+2} \ne \varnothing \wedge y'_{s+2} \ne y'_s, \\
-\infty, & \text{otherwise}.
\end{cases}
\end{aligned} \tag{5-23}$$

递推初值为前向 $\alpha_0(0)=\ell_{0,\varnothing},\ \alpha_0(1)=\ell_{0,y_0}$ 且 $\alpha_0(s\ge 2)=-\infty$，后向 $\beta_{T-1}(S-1)=\beta_{T-1}(S-2)=0$ 且 $\beta_{T-1}(s<S-2)=-\infty$。

只有对齐概率为正才有状态后验。连续两个相同标签须用空白隔开，至少需要三帧。对任意帧 $t \in \{0, \dots, T-1\}$，状态占据概率满足 $\sum_{s=0}^{S-1}\exp(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y}\mid \mathbf{X})) = 1$，其中 $\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) = \mathrm{logsumexp}(\alpha_{T-1}(S-1), \alpha_{T-1}(S-2))$ 对**所有合法对齐路径求和**。

现在评估标准音素序列 $\mathbf{y} = (y_0, \dots, y_{U-1})$ 中第 $u$ 个槽位的发音质量：将槽位 $u$ 依次替换为非空白词表中的任意竞争音素 $q \in \mathcal{V}$，得到替换序列 $\mathbf{y}_{u \leftarrow q}$。分别用精确 CTC 前向动态规划算出边缘似然 $P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})$，定义**无切分对数后验比 `GOP-SF`**（以及最大竞争变体 `GOP-SF-max`）：

$$\begin{aligned}
&\mathrm{GOP}_{\mathrm{SF}}(u;\, \mathbf{y}, \mathbf{X}) = \ln \frac{P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})}{\sum_{q \in \mathcal{V}} P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})} \\
&\qquad = \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \mathrm{logsumexp}_{q \in \mathcal{V}}\!\left(\ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})\right) \le 0, \\
&\mathrm{GOP}_{\mathrm{SF\text{-}max}}(u;\, \mathbf{y}, \mathbf{X}) = \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \max_{q \in \mathcal{V}} \ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X}) \le 0
\end{aligned} \tag{5-24}$$

在均匀音素先验下，指数化得分 $\exp(\mathrm{GOP}_{\mathrm{SF}}(u)) = P(y_u \mid \mathbf{y}_{-u}, \mathbf{X})$ 即为给定其余标准音素 $\mathbf{y}_{-u}$ 与声学帧 $\mathbf{X}$ 时该槽位的精确贝叶斯后验；若需同时检出漏音，只需在分母竞争集合中额外并入删去槽位 $u$ 后的序列 $\mathbf{y}_{-u}$（对应代码开关 `include_deletion=True`）。

**退化极限与可证伪性质自检**：

1. **分数符号**。当标准序列有合法路径时，分母包含标准序列的似然，所以分数非正。它表示标准序列相对于可达竞争项的支持度。
2. **竞争候选**。最高分候选提供了复听线索。相邻重复标签之间需要空白，短录音中有些替换无法对齐。应同时报告可达替换数。若没有可达替换，且未启用删除，零分缺乏比较依据。
3. **两帧反例**。设两帧各给空白、A、B 分配概率 $(0.01,0.01,0.98)$。标准序列 AB 的概率为 $0.0098$，替换首音后 BB 不可达，所以首位评分为 0。允许删除时，分母额外计入 B 的概率 $0.98$，得 $\ln(0.0098/0.9898)\approx-4.61512$。路径求和可以缓解切分误差，却无法恢复不存在的路径。

**极小 6 帧算例与实验核验（`E05-17`）**：设词表含 4 个音素（1:`/k/`、2:`/ae/`、3:`/t/`、4:`/e/`）加空白符 0，标准词为 `/k/ /ae/ /t/`，共 $T=6$ 帧：

- **场景 A（标准对齐发音）**：前向-后向逐帧后验和误差为 $2.22 \times 10^{-16}$（机器精度）；元音 `/ae/` 的 $\mathrm{GOP}_{\mathrm{FA}} = 0.0$，$\mathrm{GOP}_{\mathrm{SF}} = \mathbf{-0.01029}$；
- **场景 B（元音替换错误，把 `/ae/` 发成 `/e/`）**：$\mathrm{GOP}_{\mathrm{SF}}$ 骤跌至 **$\mathbf{-4.7633}$**，并自动诊断出替代音素正是 4 号 `/e/`；
- **场景 C（音素发对，但 `/k/` 拖长 1 帧致 `/ae/` 右移至 `[3, 4]`）**：套用过期强制对齐窗口 `[2, 4)` 时，经典 $\mathrm{GOP}_{\mathrm{FA}}$ 从 $0.0$ 暴跌至 **$\mathbf{-1.5102}$** 触发误报；无切分 $\mathrm{GOP}_{\mathrm{SF}}$ 依然稳守 **$\mathbf{-0.00994}$**，与未偏移前几乎一致。

![图34 六帧音素后验与三种发音条件下的固定窗和无切分元音评分](../figures/fig34_ch06_capt_gop_scoring.png)

**读图 34 时先问一个问题**。分数低，是因为读错了音，还是评分窗口没有跟上发音？沿用上面的六帧例子，分别改变音素和时长，可以把两种原因分开。

1. **定位元音**。左图是场景 C。固定窗取第 2、3 帧，实际元音落在第 3、4 帧，两个窗口只交叠一帧。
2. **先换音素**。右图从 A 到 B，固定窗评分从 0 降至 −3.3321，无切分评分从 −0.01029 降至 −4.7633。两者都能发现本例的元音替换。
3. **再换时长**。从 A 到 C，固定窗评分降至 −1.5102，无切分评分为 −0.00994。按图中 −1 的示意阈值，只有固定窗误报。换说话人或录音环境后，需用人工标注重新校准阈值。

#### 2. 零样本诊断式语言模型（TextPA）与歌唱质量评估（VocalCritic / VocalVerse）

标量 GOP 分数只能告诉学生“这个音扣了分”，却解释不清“舌位偏高还是气息不足”。2025～2026 年 CAPT 与自动歌唱评价（SQA）迅速迈向**可解释多维诊断**：

- **零样本可解释发音诊断 `TextPA`**（Chen et al., `arXiv:2509.14187`）：将声学与音素统计特征转译为结构化文本描述送入大语言模型，在零微调下同步输出准确度/流利度评分与自然语言纠音建议。
- **多维歌唱评价框架**：30 年自动歌唱评估综述（`arXiv:2601.12153`）指出，自动评测仍难刻画艺术表现力。**`VocalCritic`**（`arXiv:2512.02523`）微调音频语言模型，点评旋律、内容与听觉质量。无参考评估研究（`arXiv:2512.06999`）中，**`Sing-MD`** 提供专家多维标注，**`VocalVerse`** 用轻量声学编码器减轻处理整曲的内存负担，**人机协同分级感知排序（H-TPR）**则请人参与评判模型给出的质量排序。
- **感知鸿沟警示**：前沿多模态模型在符号化 MIDI/乐谱上表现接近满分，但直接听取原始歌声判断精细音程与声乐技巧时仍明显退化——教学评分产品中，多模态裁判须与专业 DSP 基频提取或 `GOP-SF` 声学证据耦合，不宜纯凭黑箱生成打分。

<a name="sec-5-4-5"></a>

### 5.4.5 失效边界

> **本节失效边界**：属性因子分解若缺少对抗或互信息惩罚，在跨性别、极端情绪迁移时仍会出现音色泄露；多人播客合成在超过 $10\sim 15$ 分钟的超长轮次后易发说话人角色漂移（需长上下文或持续状态锚定）；而无切分 `GOP-SF` 虽可减轻帧边界偏移的影响，但每次槽位替换需重跑一次 CTC 前向动态规划（复杂度与词表大小 $|\mathcal{V}|$ 线性成正比），在超长句子上需采用 Top-$K$ 竞争音素剪枝或对数格（lattice）复用以控制在线延迟。

<a id="omni-mini-4"></a>

> **🔧 Omni-Mini 零 GPU 贯通站 4 / 9（Day 6 · 单流发声：1D OT-CFM 流匹配采样与防复读护栏）**
> 承接 [站 3](04_asr-translation-speaker.md#omni-mini-3)，先在浏览器 [Lab 03](../assets/readme/lab/lab03_flow_matching_ode.html) 观察直线传输流场与 Sway 时间网格，再动手编写非均匀 ODE 采样网格与自回归熵循环护栏（代码包 `ch06`）。
>
> - **一键核验参考解**：`python3 -m codes.chapters.ch06.chapter06_experiments --exercise E05-07`
> - **零泄露动手填空**：补全 `codes/chapters/ch06/student/stubs.py` 中的 `todo_e06_01_entropy_loop_guard` 与 `todo_e06_07_sway_grid`，运行 `--mode student --check-student`。
> - **下一站衔接**：单流听、说全部就绪，前往 [第 6 章 · 站 5](06_multistream-omni-architectures.md#omni-mini-5) 把文字与多层语音码本合进同一主干。

---

<a name="sec-5-5"></a>

## 5.5 TTS 失效模式、奖励信号接口（零 RL 推导）与 18 道练习（E05-01 ～ E05-18）

<a name="sec-5-5-1"></a>

### 5.5.1 TTS 生产失效模式总览与奖励信号接口（零强化学习公式推导）

监督微调（最大似然下一 token 预测或流匹配均方误差）只能教会模型“模仿训练分布的局部平均”，却无法直接优化句级可懂度、长尾绕口令稳定与主观自然度。正因如此，CosyVoice 3（`2505.17589`）、IndexTTS 2.5（`2601.03888`）、Seed-TTS（`2406.02430`）与 OpenAudio S1 等现代旗舰均在预训练后接入了强化学习或可微奖励对齐（如 DiffRO `arXiv:2507.05911`、GRPO 与 GSPO）。

为保持各章内容分工清晰，本章**不做强化学习目标函数、策略梯度或可微松弛的数学推导**（全部算法推导与代码实现统一归口第 13 章 §13.2 与附录 C §23.1），这里仅明确界定 **TTS 任务端向上游对齐算法暴露的四维可验证奖励信号接口**，以及工程师必须警惕的**单指标 reward hacking**陷阱：

| TTS 典型失效模式 | 线上可听症状 | 暴露给第 13 章 RL 的标量信号接口 | 单指标过度优化引发的 reward hacking 反例 |
|---|---|---|---|
| **跳词 / 漏字 / 吞音** | 中间实词或数字消失 | 可懂度奖励 $r_{\mathrm{intel}} = \mathrm{clip}(1 - \mathrm{WER}, 0, 1)$ | 仅追极低 WER 会诱使模型放慢成播音腔机械拼读、丢失自然口语连读与情感 |
| **音色漂移 / 克隆失真** | 后半句嗓音变脸或串味 | 说话人相似度 $r_{\mathrm{sim}} = \mathrm{clip}(\mathrm{SIM\text{-}o}, 0, 1)$ | 仅追极高 `SIM-o` 会令模型死板复读参考音频底噪与固定语调，牺牲情绪表现力 |
| **时长失控 / 抢读拖腔** | 语速忽快忽慢、配音失步 | 时长贴合度 $r_{\mathrm{dur}} = \exp(-2\lvert\ln(D_{\mathrm{gen}}/D_{\mathrm{ref}})\rvert)$ | 机械锁死时长会迫使模型吞掉必要换气停顿，使复杂长句显得急促窒息 |
| **复读死循环 / 尾音嗡鸣** | 结巴卡带、句末无限拖音 | 稳定性奖励 $r_{\mathrm{stab}} = \exp(-0.75\, N_{\mathrm{loop}})$ | 过度惩罚重复会误伤真实叠词、绕口令与笑声（如“哈哈哈”“人人人”） |

将四维归一化信号通过凸组合权重 $\mathbf{w} = (w_1, w_2, w_3, w_4)$（$\sum w_j = 1$）聚合为标量接口 $R_{\mathrm{TTS}} = \sum_{j=1}^{4} w_j r_j$ 后，实验 `E05-18` 定量复现了一起典型的 reward hacking 事故：

- **均衡健康候选**（`WER=1.5%`、`SIM-o=0.78`、时长比 `1.03`、零循环）：在均衡权重 $(0.45, 0.30, 0.15, 0.10)$ 下得综合分 $\mathbf{0.9186}$；
- **机械拼读黑客候选**：为刷低 WER 强行把语速拉长 $1.65\times$、音色崩塌至 `SIM-o=0.35`，虽换得 `WER=0.5%`，但在均衡权重下仅得 $0.7078$。若改用重 WER 偏置权重 $(0.90, 0.04, 0.03, 0.03)$，均衡健康候选虽仍以 $0.9760$ 略微领先，劣质语音却被掩饰成 **$\mathbf{0.9505}$** 的虚假高分，与最差短板（$0.35$）之间的**黑客裂口高达 $\mathbf{0.6005}$**；一旦退化为纯 WER 单指标 $(1, 0, 0, 0)$，名次便直接反转（$0.9950$ 反超 $0.9850$）。

因此，交付给第 13 章 §13.2 策略优化器的奖励接口必须同时上报**各分项最小值监控与反作弊护栏**，才能在压低 `test-hard` 难句错字率的同时保住真人质感。

<a name="sec-5-5-2"></a>

### 5.5.2 全章核心机制一句话可证伪失效边界总表

在运行 18 道零 GPU 练习前，先用一张速查表收束本章五组核心机制的适用前提、可证伪边界与工程补救方案：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代/补救手段 |
|---|---|---|---|
| **高帧率上下文续写 AR TTS** | 长句离线合成、参考音频洁净且配精确转写 | 当参考时长 $5\ \mathrm{s}$ 且帧率 $75\ \mathrm{Hz}$ 时提示占比超 $54\%$，且底噪与转写错字会直接复制到输出 | 降至 $12.5\ \mathrm{Hz}$ 编解码（Qwen3-TTS）或改用全局说话人前缀（Spark-TTS / MiniMax） |
| **OT-CFM + Sway Sampling** | 早期流时间 $\tau \approx 0$ 弯曲剧烈的并行梅尔/潜变量合成 | 当目标分布弯曲集中在末期 $\tau \to 1$ 或 $s < -1$ 时，负 Sway 系数会放大末步截断误差甚至引发时间倒流 | 使用二阶中点法 + 合法区间 $s \in [-1, 0]$，或采用少步流蒸馏（第 14 章） |
| **无分类器引导（CFG）** | 条件分布存在模糊度、算力允许双前向或已蒸馏 | 当 $w_{\mathrm{cfg}} > 3.5$（即 $\alpha_{\mathrm{cfg}} > 2.5$）时共振峰外推越界，波形削波与高频金属感急剧攀升 | 锁定 $w_{\mathrm{cfg}} \in [2.0, 3.0]$，改用多条件解耦 CFG（MegaTTS 3）或去 CFG 蒸馏 |
| **前 TTS 卫生层与 `g2pW`** | LLM 驱动的开放域实时语音播报 | 裸输出 Markdown 与 URL 会诱发逐字拼读与熵峰失稳；无候选掩码 G2P 会在生僻语境预测出该汉字不存在的非法音节 | 实施 `forbidden_tokens` 解码屏蔽 + NSW 规整 + 候选掩码 `g2pW` 与内联拼音修补 |
| **强制对齐 GOP vs. `GOP-SF`** | 发音评测与声乐诊断 | 仅 $1\sim 2$ 帧强制对齐边界偏移即可使经典 $\mathrm{GOP}_{\mathrm{FA}}$ 暴跌误杀正确发音；全词表无剪枝 `GOP-SF` 开销随 $\lvert\mathcal{V}\rvert$ 线性增长 | 采用无切分 `GOP-SF` 配 Top-$K$ 竞争音素剪枝，并辅以可解释诊断提示（`TextPA` / `VocalCritic`） |

<a name="sec-5-5-3"></a>

### 5.5.3 18 道零 GPU 练习（E05-01 ～ E05-18）

以下 18 道练习全部配有纯 NumPy 零 GPU 确定性实现，入口位于 [`chapter06_experiments.py`](../codes/chapters/ch06/chapter06_experiments.py)，底层算法核拆分为 [`tts_align_prosody.py`](../codes/chapters/ch06/core/tts_align_prosody.py) 与 [`tts_flow_g2p.py`](../codes/chapters/ch06/core/tts_flow_g2p.py)，音频生成与校验入口为 [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py)。在仓库根目录运行以下命令可在 $0.3\ \mathrm{s}$ 内一次性复现全部 18 组数值结果并校验 6 段试听 WAV：

```bash
.venv/bin/python -m codes.chapters.ch06.chapter06_experiments
.venv/bin/python -m codes.chapters.ch06.examples.generate_ch06_audio --check
```

下表按学习梯度将全部 $18$ 道练习划分为 **4 层进阶路线图**，建议初学者由热身题起步、逐层通关：

| 学习梯度 | 涵盖题号 | 核心能力与题型标签 | 对应正文 |
|---|---|---|---|
| **第一层：热身直觉与预算** | [E05-03](#e05-03)、[E05-04](#e05-04)、[E05-11](#e05-11)、[E05-13](#e05-13) | `[纸笔热身]` 克隆序列预算、TTFA 瀑布、`forbidden_tokens` 重归一与内联拼音 | §5.1、§5.3 |
| **第二层：核心数学手算** | [E05-01](#e05-01)、[E05-05](#e05-05)、[E05-09](#e05-09)、[E05-12](#e05-12) | `[核心手算]` AR 熵指纹与 RAS、掩码 OT-CFM 直线损失、MaskGCT 余弦解蔽与 `g2pW` | §5.1–§5.3 |
| **第三层：流匹配、卫生与零 GPU 实验** | [E05-02](#e05-02)、[E05-06](#e05-06)、[E05-07](#e05-07)、[E05-08](#e05-08)、[E05-10](#e05-10) | `[零 GPU 实验]` 对齐探针、Euler vs. Midpoint 阶数、Sway、CFG 过冲与富文本卫生 | §5.1–§5.3 |
| **第四层：★ 进阶对话、编辑与发音评测** | [E05-14](#e05-14)～[E05-18](#e05-18) | `[进阶综合]` 属性解耦、播客 FTO 与 $f_0$ 协同、VoiceCraft、`GOP-SF` 与奖励黑箱反例 | §5.4–§5.5 |

<a id="e05-01"></a>

#### E05-01：`[核心手算]` 自回归 TTS 步级熵峰、低熵复读循环与重复感知采样

**题目**：在词表 $V = 16$ 的 12 步自回归解码序列 `tokens = [1, 2, 3, 4, 9, 5, 6, 5, 6, 5, 6, 5]` 中，每步分布由单一峰值概率 $p_{\max}$ 与其余 $15$ 个词**均匀分摊** $(1-p_{\max})/15$ 构成：第 $0\text{–}3$ 步健康发声（$p_{\max}=0.72$），第 $4$ 步对齐松动（$p_{\max}=0.14$），第 $5\text{–}11$ 步陷入二元环路 `(5, 6)`（$p_{\max}=0.96$）。

- （1）按式 (5-4) 手算最大熵 $\ln 16$、三阶段代表步熵（步 $0, 4, 8$）及触发告警的步号；
- （2）给定 $8$ 词原始 logits `[1.2, 4.5, 2.8, 0.5, 0.1, -0.4, 2.2, 0.0]`（温度 $T_{\mathrm{temp}}=1.0$）、历史尾部 `[3, 1, 1]`，按式 (5-6) 施加 $M_{\max}=2$ 硬屏蔽与 $\lambda_{\mathrm{rep}}=1.5$ 频次惩罚，手算 token `1` 屏蔽前后的概率变化。

<details>
<summary>💡 提示</summary>

- **破题直觉**：对“1 个峰值 $p$ + 其余 $15$ 格各占 $q=(1-p)/15$”的分布，香农熵可写成两项闭式公式 $H = -p\ln p - 15\,q\ln q = -p\ln p - (1-p)\ln\frac{1-p}{15}$，拿计算器 30 秒即可出精确 4 位小数！
- **常见误区**：式 (5-4) 使用**自然对数 $\ln$（单位 `nats`）**，不是以 2 为底的 $\log_2$（单位 `bits`）；第（2）问中 `1` 已在历史末尾连续出现 2 次，触发硬屏蔽 $\tilde{z}_1 = -\infty$，概率直接归零。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（三阶段香农熵代入）**：最大熵 $\ln 16 = \mathbf{2.7726\ \mathrm{nats}}$。代入闭式公式 $H(p) = -p\ln p - (1-p)\ln\frac{1-p}{15}$：
  - 健康步 $0$（$p=0.72, q=0.01867$）：$-0.72\ln 0.72 - 0.28\ln 0.01867 = 0.2365 + 1.1147 = \mathbf{1.3512\ \mathrm{nats}}$；
  - 熵峰步 $4$（$p=0.14, q=0.05733$）：$-0.14\ln 0.14 - 0.86\ln 0.05733 = 0.2753 + 2.4586 = \mathbf{2.7339\ \mathrm{nats}}$（达最大熵 `98.6%`，触发熵峰告警 `[4]`）；
  - 环路步 $8$（$p=0.96, q=0.00267$）：$-0.96\ln 0.96 - 0.04\ln 0.00267 = 0.0392 + 0.2371 = \mathbf{0.2763\ \mathrm{nats}}$，且二元组 `(5, 6)` 在滑窗内复现，触发循环告警 **`[8, 9, 10, 11]`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（重复感知采样前后的 token `1` 概率）**：对原始 logits `[1.2, 4.5, 2.8, 0.5, 0.1, -0.4, 2.2, 0.0]` 求 $\sum e^{z_k} = 3.320 + 90.017 + 16.445 + 1.649 + 1.105 + 0.670 + 9.025 + 1.000 = 123.231$，屏蔽前 $P_{\mathrm{before}}(1) = 90.017 / 123.231 = \mathbf{0.7305}$。因历史尾部 `[3, 1, 1]` 已连续出现两次 `1`（达 $M_{\max}=2$），式 (5-6) 将 $\tilde{z}_1$ 置 $-\infty$，屏蔽后 $P_{\mathrm{after}}(1) = \mathbf{0.0}$。
- **命令行扩展校验**：JSON 中 `worked_example` 对应本题 $V=16$ 算例，顶层字段另附 $V=32$ 扩展例（峰值概率 $0.55$、$1/32$ 与 $0.97$），对照时请留意词表规模与 `nats`/`bits` 单位。

</details>

<a id="e05-02"></a>

#### E05-02：`[零 GPU 实验]` 交叉注意力单调性、漏词跳跃与结巴停滞探针

**题目**：在 $T_a = 12$ 音频帧、$L_{\mathrm{txt}} = 6$ 文本 token 的对齐矩阵上，每行由高斯核 $\exp(-\frac{1}{2}((i-c_t)/\sigma)^2)$ 归一生成，运行脚本对比三组对照：

- 正常朗读：中心沿 $0\to 5$ 线性递增，$\sigma=0.45$；
- 漏词跳读：中心 `[0, 0.4, 0.8, 1.0, 1.2, 4.0, 4.3, 4.5, 4.7, 4.9, 5.0, 5.0]`，$\sigma=0.30$；
- 结巴停滞：中心 `[0, 0.8, 1.8, 2, 2, 2, 2, 2, 2, 3.2, 4.2, 5.0]`，$\sigma=0.30$。

依据式 (5-5) 核算对角聚焦度、漏词索引、跳跃步与停滞步。

<details>
<summary>💡 提示</summary>

- **破题直觉**：一眼扫过跳读中心列表——第 4 步还在 `1.2`，第 5 步直接蹦到 `4.0`，光标速度 $\Delta\mu_5 \approx +2.8$，中间索引 `2` 与 `3` 整列几乎得不到注意力覆盖！
- **常见误区**：停滞检测需连续若干步满足 $|\Delta\mu_t| \le \Delta_{\mathrm{stall}}$（脚本默认连续步判停滞），因此虽然从第 3 步起就在 `2.0`，告警步号从稳定停滞区 `[5, 6, 7, 8]` 标出。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（正常朗读基准）**：光标沿主对角线每步平稳右移 $\Delta\mu_t \approx 5/11 \approx 0.45$，对角聚焦度高达 **`0.9026`**，漏词列表为空 `[]`。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（漏词跳跃故障）**：列最大覆盖探针精准检出未覆盖文本索引 **`[2, 3]`**；且在步 **`[5]`** 检测到 $\Delta\mu_5 \approx +2.8$ 的正向跃迁尖峰。
- **Step 3（结巴停滞故障）**：第 `3–8` 步光标死锁在 token `2` 附近（$\Delta\mu_t \approx 0$），探针检出停滞步 **`[5, 6, 7, 8]`**，对角聚焦度跌至 **`0.7250`**。

</details>

<a id="e05-03"></a>

#### E05-03：`[纸笔热身]` 零样本上下文续写对比全局说话人前缀的开销算术

**题目**：设提示文本 $L_{\mathrm{txt},p}=15$ token、目标文本 $L_{\mathrm{txt},y}=20$ token、提示音频 $D_p=5.0\ \mathrm{s}$、目标音频 $D_y=4.0\ \mathrm{s}$。

依据式 (5-1)～(5-3)，手算 $75\ \mathrm{Hz}$、$25\ \mathrm{Hz}$ 与 $12.5\ \mathrm{Hz}$ 的上下文拼接总步数、$75\ \mathrm{Hz}$ 提示占比、$75\ \mathrm{Hz}\to 12.5\ \mathrm{Hz}$ 缩减倍率，以及 $12.5\ \mathrm{Hz}$ 换用 $K_{\mathrm{spk}}=32$ 全局前缀后的步数与二次注意力节约率。

<details>
<summary>💡 提示</summary>

- **破题直觉**：先用 $T = \mathrm{round}(D \cdot f_r)$ 把秒数换算成帧数，再套 $S_{\mathrm{concat}} = L_{\mathrm{txt},p} + L_{\mathrm{txt},y} + T_p + T_y$ 与 $S_{\mathrm{global}} = K_{\mathrm{spk}} + L_{\mathrm{txt},y} + T_y$。
- **常见误区**：注意 Python 银行家舍入中 `round(5.0 * 12.5) = round(62.5) = 62`（偶舍），且全局前缀模式不再需要拼入提示文本 $L_{\mathrm{txt},p}$！

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（三档帧率拼接步数）**：
  - $75\ \mathrm{Hz}$：$T_p=375, T_y=300 \Rightarrow S_{\mathrm{concat}} = 15+20+375+300 = \mathbf{710}$ 步，提示占比 $(15+375)/710 = \mathbf{54.93\%}$；
  - $25\ \mathrm{Hz}$：$T_p=125, T_y=100 \Rightarrow S_{\mathrm{concat}} = 15+20+125+100 = \mathbf{260}$ 步；
  - $12.5\ \mathrm{Hz}$：$T_p=62, T_y=50 \Rightarrow S_{\mathrm{concat}} = 15+20+62+50 = \mathbf{147}$ 步，较 $75\ \mathrm{Hz}$ 缩短 $710/147 = \mathbf{4.83\times}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（全局前缀二次注意力节约）**：换用 $32$ token 全局音色前缀后，总步数缩至 $S_{\mathrm{global}} = 32 + 20 + 50 = \mathbf{102}$ 步，二次注意力节约 $\eta_{\mathrm{quad}} = 1 - (102/147)^2 = 1 - 0.4815 = \mathbf{51.85\%}$。

</details>

<a id="e05-04"></a>

#### E05-04：`[纸笔热身]` 流式 TTS 首包延迟（TTFA）瀑布对比

**题目**：依据式 (5-7) 的四段加法模型 $\mathrm{TTFA} = N_{\mathrm{txt}}^{\mathrm{wait}}/R_{\mathrm{txt}} + (N_{\mathrm{chunk}}+N_{\mathrm{la}})t_{\mathrm{LM}} + t_{\mathrm{dec}} + t_{\mathrm{ola}}$，手算并对比下列四类架构的端到端首包延迟及最快方案相对离线模型的倍率：

> **口径说明**：本题为参数化演练，下列逐项取值是为演示加法结构而设的教学参数，不代表对应系统的官方实测拆解。Qwen3-TTS 的官方口径为 0.6B $93 + 4 = 97\ \mathrm{ms}$、1.7B $97 + 4 = 101\ \mathrm{ms}$（`2601.15621` 表 2）；通用部署预算与线上 TTFA 口径见第 14 章。

- **Qwen3-TTS-12Hz**：等 $1$ 词（$40\ \mathrm{tps}$）、$1$ 帧 $\times 48\ \mathrm{ms}$ LM、$24\ \mathrm{ms}$ 解码、$0\ \mathrm{ms}$ OLA；
- **FireRedTTS-2**：等 $2$ 词（$40\ \mathrm{tps}$）、$2\times 30\ \mathrm{ms}$ LM、$22\ \mathrm{ms}$ 解码、$8\ \mathrm{ms}$ OLA；
- **CosyVoice 2/3**：等 $2$ 词（$40\ \mathrm{tps}$）、$(5+3)\times 7.5\ \mathrm{ms}$ LM、$30\ \mathrm{ms}$ 解码、$10\ \mathrm{ms}$ OLA；
- **离线 NAR**：等全句 $24$ 词（$30\ \mathrm{tps}$）加 $260\ \mathrm{ms}$ ODE 求解。

<details>
<summary>💡 提示</summary>

- **破题直觉**：先统一把词等待折算成毫秒：$1/40\ \mathrm{s} = 25\ \mathrm{ms}$，$2/40\ \mathrm{s} = 50\ \mathrm{ms}$，$24/30\ \mathrm{s} = 800\ \mathrm{ms}$！
- **常见误区**：CosyVoice 2/3 的 $N_{\mathrm{la}}=3$ 帧前瞻必须算在首包等待里（共 $5+3=8$ 帧），不能只乘首块 $5$ 帧。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（三款流式架构 TTFA）**：
  - Qwen3-TTS-12Hz：$25 + 1\times 48 + 24 + 0 = \mathbf{97.0\ \mathrm{ms}}$（教学参数；官方 0.6B 为 $93 + 4 = 97\ \mathrm{ms}$）；
  - FireRedTTS-2：$50 + 2\times 30 + 22 + 8 = \mathbf{140.0\ \mathrm{ms}}$；
  - CosyVoice 2/3：$50 + (5+3)\times 7.5 + 30 + 10 = \mathbf{150.0\ \mathrm{ms}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（离线 NAR 对比）**：$24/30\times 1000 + 260 = 800 + 260 = \mathbf{1{,}060.0\ \mathrm{ms}}$，Qwen3-TTS-12Hz 首包响应快了 $1060 / 97 = \mathbf{10.93\times}$。

</details>

<a id="e05-05"></a>

#### E05-05：`[核心手算]` 掩码 OT-CFM 直线路径与语音填空梯度核验

**题目**：设 4 帧 2 维语音特征的掩码为 $\mathbf{m}_{\mathrm{bin}}=[0, 0, 1, 1]$（前 2 帧为提示帧，后 2 帧待生成），$\sigma_{\min} = 10^{-4}$。两待生成帧输入如下：帧 2 为 $\mathbf{x}_0=[0.2, -0.6]^\top$、$\mathbf{x}_1=[1.4, 0.8]^\top$、$\mathbf{v}_\theta=[1.0, 1.2]^\top$；帧 3 为 $\mathbf{x}_0=[-0.3, 0.4]^\top$、$\mathbf{x}_1=[-0.8, 1.1]^\top$、$\mathbf{v}_\theta=[-0.6, 0.8]^\top$。

按式 (5-9) 与 (5-10) 计算：

- （1）帧 2 在 $\tau = 0.5$ 处的插值点 $\psi_{0.5}$ 与精确目标速度 $\mathbf{u}$；
- （2）全部 4 个活跃标量元上的掩码填空 MSE 损失，以及把前两提示帧预测改为 $-100.0$ 后的损失变化；
- （3）活跃元 $(2, 0)$ 的解析梯度及与中心有限差分校验误差。

<details>
<summary>💡 提示</summary>

- **破题直觉**：对活跃帧 $2$ 和 $3$，先算恒定目标速度 $\mathbf{u} = \mathbf{x}_1 - 0.9999\,\mathbf{x}_0$，再算 $\|\mathbf{v}_\theta - \mathbf{u}\|_2^2$ 之和除以总活跃元素数 $\|\mathbf{m}_{\mathrm{bin}}\|_1 D = 2\times 2 = 4$！
- **常见误区**：式 (5-10) 的分母是**活跃元素总数** $2\times 2 = 4$，不要错除以全张量 $4\times 2 = 8$；对单元素求导时记得乘系数 $2 / 4 = 0.5$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（帧 2 插值与目标速度）**：$\tau=0.5$ 时 $1-(1-10^{-4})\cdot 0.5 = 0.50005$，故 $\psi_{0.5} = 0.50005[0.2,-0.6]^\top + 0.5[1.4,0.8]^\top = \mathbf{[0.80001,\, 0.09997]^\top}$。帧 2 目标速度 $\mathbf{u}_2 = [1.4, 0.8]^\top - 0.9999[0.2, -0.6]^\top = \mathbf{[1.20002,\, 1.39994]^\top}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（掩码 MSE 与提示帧不变性）**：帧 3 目标速度 $\mathbf{u}_3 = [-0.8, 1.1]^\top - 0.9999[-0.3, 0.4]^\top = [-0.50003,\, 0.70004]^\top$。误差平方和为 $(-0.20002)^2+(-0.19994)^2+(-0.09997)^2+(0.09996)^2 = 0.099970$，除以 $4$ 得掩码损失 **`0.024993`**。因前两帧掩码为 $0$，剧烈改写其预测为 $-100.0$ 后损失变化严格为 **`0.0`**。
- **Step 3（解析梯度检验）**：$\partial\mathcal{L}/\partial v_{2,0} = \frac{2}{4}(1.0 - 1.20002) = -0.10001$，与 $\epsilon=10^{-6}$ 中心有限差分偏差仅 $3.24\times 10^{-12}$。

</details>

<a id="e05-06"></a>

#### E05-06：`[零 GPU 实验]` 弯曲 2D 共振峰流场上 Euler 对比中点法收敛阶与等 NFE 审计

**题目**：在四元音高斯混合边缘 OT-CFM 速度场上——式 (5-11) 与 (5-12)，四元音中心 `[1.2,-0.8], [-1.1,1.2], [-0.9,-1.0], [0.8,0.9]`，$\sigma_1=0.45$——运行脚本在 $6$ 个起点上以 $N \in \{8, 16, 32\}$ 步执行 Euler 与 RK2 中点法并与 $1{,}024$ 步参考解对比。

完成以下两项审计：（1）读取三组步数下的端点 RMSE，手算 $N=16 \to 32$ 的实证收敛阶 $\log_2(\mathrm{RMSE}_{16}/\mathrm{RMSE}_{32})$；（2）在 2-pass CFG 等算力（$\mathrm{NFE} = 32$）下，对比 $N = 8$ 中点法与 $N = 16$ Euler 的精度倍率。

<details>
<summary>💡 提示</summary>

- **破题直觉**：对 $p$ 阶求解器，步数翻倍时误差缩小 $2^p$ 倍，故取 $\log_2(\mathrm{RMSE}_{16}/\mathrm{RMSE}_{32})$ 即直接读出收敛阶（Euler 约 1、中点法约 2）！
- **常见误区**：启用双前向 CFG 时，中点法每步做 2 次阶段评估 × 2 次条件/无条件前向 = **每步 4 次 NFE**，故 $N=8$ 中点法消耗 $8\times 4 = 32$ NFE，正好与 $N=16$ Euler（$16\times 2 = 32$）算力持平。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（Euler 一阶收敛）**：脚本测得 $N=8, 16, 32$ 的 RMSE 依次为 `0.135961`、`0.070153`、`0.035787`，实证收敛阶 $\log_2(0.070153/0.035787) = \mathbf{0.971}$（贴合理论一阶 $\mathcal{O}(\Delta\tau)$）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（中点法二阶收敛）**：对应 RMSE 骤降至 `0.005540`、`0.001456`、`0.000373`，实证收敛阶 $\log_2(0.001456/0.000373) = \mathbf{1.965}$（贴合理论二阶 $\mathcal{O}(\Delta\tau^2)$）。
- **Step 3（等 NFE 对比）**：同在 $\mathrm{NFE}=32$ 预算下，$N=8$ 中点法误差仅为 $N=16$ Euler 的 $0.005540 / 0.070153$，精度领先 **$12.66\times$**。

</details>

<a id="e05-07"></a>

#### E05-07：`[零 GPU 实验]` F5-TTS Sway Sampling（$s = -1.0$）时间网格密度与低 NFE 收益

**题目**：对 $N = 8$ 步 ODE 积分对比均匀网格与式 (5-13) 的 Sway Sampling（取 $s = -1.0$，化简为 $1-\cos(\frac{\pi}{2}u)$）：

- （1）纸笔手算首步流时间 $\tau_1$（$u=1/8$）的压缩值，以及 $7$ 个内部节点（$u=1/8\dots 7/8$）中落入早期分叉窗 $\tau \in (0, 0.30)$ 的节点比例；
- （2）`[零 GPU 实验]` 在脚本宽分离四元音流场（中心 `[±3, ±2.6]` 量级、种子 `202606` 的 $32$ 个起点）上，核验 8 步 Euler 平均终点误差与零成本降幅。

<details>
<summary>💡 提示</summary>

- **破题直觉**：检查临界点 $1-\cos(\frac{\pi}{2}u) < 0.30 \iff \cos(\frac{\pi}{2}u) > 0.70 \iff \frac{\pi}{2}u < 0.7954 \iff u < 0.5064$，立刻知道 $u=1/8, 2/8, 3/8, 4/8$ 共 4 个点全部落入早期窗口！
- **常见误区**：$N=8$ 步共有 $9$ 个网格点（含起点 $0$ 与终点 $1$），**内部节点**只有 $7$ 个，故比例分母是 $7$ 而非 $8$ 或 $9$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（首步压缩与早期加密手算）**：均匀网格首步 $\tau_1 = 1/8 = \mathbf{0.125}$，内部 $7$ 点中仅 $1/8, 2/8$ 小于 $0.30$（占比 $2/7 = \mathbf{28.57\%}$）。启用 Sway（$s=-1.0$）后，首步压缩至 $1-\cos(\pi/16) = \mathbf{0.01921}$，而 $u=4/8=0.5$ 时 $\tau_4 = 1-\cos(\pi/4) = 0.2929 < 0.30$，内部节点落入早期窗由 $2$ 个翻倍至 $4$ 个（$4/7 = \mathbf{57.14\%}$）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（零成本低 NFE 增益）**：在宽分离四元音流场上，8 步 Euler 平均终点误差由均匀网格的 `0.36503` 降至 Sway 的 `0.33934`，零额外算力削减 **`7.04%`** 误差。

</details>

<a id="e05-08"></a>

#### E05-08：`[零 GPU 实验]` CFG 引导强度扫描与 MegaTTS 3 多条件解耦 CFG

**题目**：完成单条件 CFG 过冲扫描与多条件 CFG 手算两项任务：

- （1）`[零 GPU 实验]` 在脚本含 $40\%$ 条件模糊度的 2D 共振峰流场上（目标 `[1.2, -0.8]`、起点 `[-0.25, 0.20]`、截断半径 $1.65$）按式 (5-15) 扫描 $w_{\mathrm{cfg}} \in \{0, 1, 2, 3, 5, 8\}$，记录目标距离、径向过冲、能量比与削波占比的 U 形变化；
- （2）纸笔手算：设无条件速度 $[0.2, -0.1]^\top$、仅文本速度 $[1.0, -0.4]^\top$ 与文本+音色速度 $[1.3, -0.9]^\top$，取 $w_{\mathrm{txt}} = 2.0, w_{\mathrm{spk}} = 3.0$ 按式 (5-16) 求多条件引导速度。

<details>
<summary>💡 提示</summary>

- **破题直觉**：第（2）问按式 (5-16) 拆成三项相加：基底 $\mathbf{v}(\varnothing,\varnothing)$ + 文本增量 $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)-\mathbf{v}(\varnothing,\varnothing)$ 乘 $w_{\mathrm{txt}}$ + 音色增量 $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}})-\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)$ 乘 $w_{\mathrm{spk}}$！
- **常见误区**：第二项音色增量减的是**仅文本速度** $[1.0,-0.4]^\top$，不要误减无条件速度 $[0.2,-0.1]^\top$！

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（U 形误差与削波退化）**：$w_{\mathrm{cfg}}=0$ 偏离目标 `2.6406`；$w_{\mathrm{cfg}}=1$ 受条件模糊牵引留有 `0.1933` 偏差；$w_{\mathrm{cfg}}=2$ 达甜点最准 **`0.0179`**；$w_{\mathrm{cfg}}=3$ 轻度过冲（距离 `0.1434`、过冲 `0.1427`）；$w_{\mathrm{cfg}}=8$ 剧烈反弹至距离 **`0.4990`**、过冲 `0.4980`、能量虚增 **`+2.58 dB`** 且轨迹削波占比高达 **`47.06%`**。
- **Step 2（多条件 CFG 手算）**：文本增量 $[1.0-0.2,\, -0.4-(-0.1)]^\top = [0.8, -0.3]^\top$，音色增量 $[1.3-1.0,\, -0.9-(-0.4)]^\top = [0.3, -0.5]^\top$，代入式 (5-16) 得：

  $$\tilde{\mathbf{v}} = [0.2, -0.1]^\top + 2.0[0.8, -0.3]^\top + 3.0[0.3, -0.5]^\top = [0.2+1.6+0.9,\, -0.1-0.6-1.5]^\top = \mathbf{[2.7,\, -2.2]^\top}$$

</details>

<details>
<summary>✅ 最终答案</summary>

- **工程启示**：生产 CFG 应稳守 $w_{\mathrm{cfg}} \in [1.5, 3.0]$ 甜点区；若需独立调节发音清晰度与音色还原度，可切换至多条件解耦 CFG。

</details>

<a id="e05-09"></a>

#### E05-09：`[核心手算]` MaskGCT 余弦迭代解蔽调度对比线性调度

**题目**：对长度为 $L = 100$、迭代 $R = 8$ 轮的并行掩码语音生成模型（衔接第 17 章），分别按四舍五入取整写出余弦调度 $M_r = \mathrm{round}(L\cos(\frac{\pi r}{2R}))$ 与线性调度 $M_r = \mathrm{round}(L(1-r/R))$（$r=0\dots 8$）每轮剩余掩码数及每轮解蔽 token 数，并对比余弦调度前两轮与后两轮释放 token 的非对称比例。

<details>
<summary>💡 提示</summary>

- **破题直觉**：余弦函数 $\cos\theta$ 在 $\theta \approx 0$ 处切线几乎水平（变化极慢），而在 $\theta \to \pi/2$ 处斜率陡增至 $-1$（变化极快），这就是“先慢后快”的几何来源。
- **常见误区**：每轮解蔽数是相邻剩余掩码数之差 $M_{r-1} - M_r$，全部 8 轮解蔽数之和必须严格等于 $L=100$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（余弦调度逐轮计算）**：$\cos(\pi r / 16)$ 乘 $100$ 取整依次得剩余掩码数 **`[100, 98, 92, 83, 71, 56, 38, 20, 0]`**；相邻作差得每轮解蔽数 **`[2, 6, 9, 12, 15, 18, 18, 20]`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（线性对照与非对称比）**：线性调度每轮匀速解蔽 `[12, 13, 13, 12, 12, 13, 13, 12]`；而余弦调度前两轮仅固化 $2+6=\mathbf{8}$ 个高置信度骨架 token，后两轮在全局语境锁定后并行填满 $18+20=\mathbf{38}$ 个精细声学细节（近 $5\times$ 非对称加速）。

</details>

<a id="e05-10"></a>

#### E05-10：`[零 GPU 实验]` 前 TTS 文本卫生清洗器实战审计

**题目**：将以下 6 行真实 LLM 原始富文本输出送入前 TTS 文本卫生清洗器 `sanitize_pre_tts_text`：

```markdown
## 报价汇总
- 截至 2026-12-07，**Qwen3-TTS** v2.5 降价 `15.5%`，单价 $1,250.50（折合 ¥98.5/千字）。
| 指标 | 数值 |
|---|---|
| 首包延迟 | 97 ms |
详情见 https://example.com/docs/tts。
```

（原文末尾另附 3 行 Python 代码块 `` ```python\nprint('hello')\n``` ``。）核算清洗前后的不可发声视觉符号数量（`#`, `*`, `` ` ``, `|` 等）、消除率、各类模式命中计数及口语前段输出。

<details>
<summary>💡 提示</summary>

- **破题直觉**：先剔除整块围栏代码与裸 URL，再删掉 Markdown 表格分隔行与标题/列表/粗体修饰符，最后按顺序展开日期、版本号、百分比与双币种金额！
- **常见误区**：一定要先处理整段代码块和 URL，再处理普通标点与数字——否则代码里的括号与 URL 里的斜杠会被误拆成残缺口语碎片。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（不可发声符号清零）**：原始文本包含 `#`（2）、`*`（4）、`` ` ``（2+6=8）、`|`（9）等共计 **`23` 个不可发声视觉符号**；经清洗后残留非口语符号严格降为 **`0` 个**，消除率 **`100%`（`1.0`）**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（分类模式命中）**：精准命中 **`1` 处代码块**、**`1` 条 URL**、**`1` 组日期**（`2026-12-07`）、**`2` 处货币**（`$1,250.50` 与 `¥98.5`）、**`1` 处百分比**（`15.5%`）、**`1` 处版本号**（`v2.5`）与 **`3` 行 Markdown 结构**。
- **Step 3（口语化输出前段）**：`"报价汇总。截至 二零二六年十二月七日，Qwen3-TTS 第二点五版 降价 百分之十五点五，单价 一千二百五..."`。

</details>

<a id="e05-11"></a>

#### E05-11：`[纸笔热身]` 解码期 `forbidden_tokens` 屏蔽与精确重归一化恒等式

**题目**：设 LLM 词表含两个可发声词（`0:'你好'`、`1:'世界'`）与四个 Markdown 符号（`2:'**'`、`3:'#'`、`4:'```'`、`5:'|'`），原始 logits 为 $[2.4, 1.8, 3.1, 1.5, 0.9, 1.2]$（温度 $T_{\mathrm{temp}}=1.0$）。按式 (5-17) 将后四项置为 $-\infty$，手算屏蔽前后的禁用总概率 $P_{\mathcal{F}}$、`'你好'` 的概率跃升及重归一化恒等误差。

<details>
<summary>💡 提示</summary>

- **破题直觉**：先分别算出 6 项 $e^{z_k}$ 求总和 $Z_{\mathrm{raw}}$；屏蔽后只需在合法两项 `0` 和 `1` 上重新做 2 类 Softmax，即 $e^{2.4}/(e^{2.4}+e^{1.8}) = 1/(1+e^{-0.6})$，完全无需死算大数！
- **常见误区**：核验恒等式 $P_{\mathrm{masked}}(0) = P_{\mathrm{raw}}(0)/(1 - P_{\mathcal{F}})$ 时保留至少 5 位小数，即可确认两者严格相等。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（屏蔽前 Softmax）**：六项指数依次为 $e^{2.4}=11.0232$、$e^{1.8}=6.0496$、$e^{3.1}=22.1980$、$e^{1.5}=4.4817$、$e^{0.9}=2.4596$、$e^{1.2}=3.3201$，总配分 $Z_{\mathrm{raw}} = 49.5322$。禁用集合四项之和为 $32.4594$，占比 $P_{\mathcal{F}} = 32.4594/49.5322 = \mathbf{0.65532}$（`65.532%`），合法 `'你好'` 仅占 $11.0232/49.5322 = \mathbf{0.22255}$（`22.255%`）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（屏蔽后重归一化）**：禁用概率质量归零（`0.0`），`'你好'` 新概率为 $11.0232/(11.0232+6.0496) = \mathbf{0.64566}$（`64.566%`）。
- **Step 3（恒等校验）**：$0.22255 / (1 - 0.65532) = 0.64566$，数值偏差仅 $5.55 \times 10^{-17}$。

</details>

<a id="e05-12"></a>

#### E05-12：`[核心手算]` 中文多音字语境消歧与 `g2pW` 候选掩码加权 Softmax

**题目**：完成以下两项多音字消歧与概率掩码核验：

- （1）对含 $10$ 处多音字的测试句 `"银行行业并行执行重要重建任务，校长在漫长音乐会上感到快乐。"`，逐字写出全部 $10$ 组语境消歧拼音；
- （2）在 $6$ 类全局音素 logits $[-0.5, 1.4, 2.2, 0.3, 3.6, -1.0]$ 上（均匀先验权重 $w=1$），汉字 `'行'` 仅允许候选索引 `{1:'xíng', 2:'háng'}`。对比无约束 Softmax 与式 (5-18) 候选掩码 Softmax 的预测类别及非法音节概率质量。

<details>
<summary>💡 提示</summary>

- **破题直觉**：第（2）问无约束 Softmax 的总指数和被索引 `4` 的 $e^{3.6} \approx 36.598$ 主导，因此非法读音会吸走近四分之三概率；加候选掩码后只需在索引 `1`（$e^{1.4}$）与 `2`（$e^{2.2}$）间比较！
- **常见误区**：第（1）问中 `"银行行业"` 连续两个 `"行"` 都读 `háng`，而 `"并行执行"` 连续两个 `"行"` 都读 `xíng`，不要受相邻字干扰。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（10 处语境消歧）**：依次为 `(行, háng)`、`(行, háng)`、`(行, xíng)`、`(行, xíng)`、`(重, zhòng)`、`(重, chóng)`、`(长, zhǎng)`、`(长, cháng)`、`(乐, yuè)`、`(乐, lè)`。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（无约束 Softmax 误判）**：六项指数和 $\sum e^{z_k} = 0.6065 + 4.0552 + 9.0250 + 1.3499 + 36.5982 + 0.3679 = 52.0027$。非法类 `{0, 3, 4, 5}` 合计占 $(0.6065+1.3499+36.5982+0.3679)/52.0027 = \mathbf{74.85\%}$，模型误判为索引 **`4`**。
- **Step 3（`g2pW` 候选掩码纠偏）**：屏蔽非法类后，非法读音概率严格归零（`0.0`），仅剩索引 `1`（$31.00\%$）与索引 `2`（$69.00\%$），精准命中索引 **`2`（`háng`）**。

</details>

<a id="e05-13"></a>

#### E05-13：`[纸笔热身]` 混合内联拼音修补挽救未登录专有名词

**题目**：面对未登录品牌名 `"欢迎来到重轻科技与长林工作室。"`，默认多音字先验会误读为 `重(zhòng)` 与 `长(cháng)`。演示引入内联拼音覆写串 `"欢迎来到重[chóng]轻科技与长[zhǎng]林工作室。"` 后的解析结果，验证展示文本无损保留与覆写计数。

<details>
<summary>💡 提示</summary>

- **破题直觉**：正则匹配 `([\u4e00-\u9fff])\[([a-zA-Zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ1-5]+)\]`，把方括号里的音素挂在紧邻前字上，再剥除方括号还原屏幕展示稿。
- **常见误区**：屏幕展示文本与送入声学模型的音素序列必须解耦保存，避免用户界面露出 `[chóng]` 标记。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（默认误读 vs. 精准覆写）**：原始串命中默认先验 `(重, zhòng)` 与 `(长, cháng)`；加入内联标记后精准触发 **`2` 处覆写**，输出 `(重, chóng, override)` 与 `(长, zhǎng, override)`。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（展示文本无损校验）**：剥离 `[chóng]` 与 `[zhǎng]` 后还原的展示文本为 `"欢迎来到重轻科技与长林工作室。"`，与原文逐字完全一致。

</details>

<a id="e05-14"></a>

#### E05-14：`[进阶综合]` ★ NaturalSpeech 3 属性因子分解正交性探针

**题目**：`[零 GPU 实验]` 在脚本固定种子 `202606` 生成的 $N = 128$ 个样本的 $6$ 维内容 $\mathbf{Z}_c$、$4$ 维韵律 $\mathbf{Z}_p$ 与 $4$ 维音色 $\mathbf{Z}_s$ 标准正态表征上，对比两类系统：（1）彼此独立采样的解耦正交表征；（2）韵律混入 $0.75\mathbf{Z}_{c,:4} + 0.25\mathbf{Z}_p$、音色混入 $0.80\mathbf{Z}_{c,2:6} + 0.20\mathbf{Z}_s$ 的耦合基线。依据式 (5-19) 运行脚本核算两者的平均归一化互相关 Frobenius 范数、线性岭回归探针 $R^2$ 及泄漏降幅。

<details>
<summary>💡 提示</summary>

- **破题直觉**：有限样本 $N=128$ 下即使完全独立的高斯随机向量，经验互相关矩阵也不严格为零（量级约 $1/\sqrt{N} \approx 0.088$），但与耦合基线（`0.37+`）存在近 5 倍鸿沟！
- **常见误区**：代码核对式 (5-19) 实际计算 $3$ 组上三角单向跨属性对（`content→prosody`、`content→timbre`、`prosody→timbre`）的线性岭回归均值 $R^2$，而非全部 $6$ 组双向对；由于特征维度不同（$6$ 维 vs. $4$ 维），$R^2(a\to b)$ 具有方向不对称性，生产完备审计时可按需补充反向回归核查。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（耦合基线严重串扰）**：平均归一化互相关 Frobenius 范数为 **`0.3741`**，跨属性平均线性解释方差 $R^2$ 高达 **`0.7590`**，说明改换参考音色极易连带污染语调或吐字。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（解耦正交表征）**：Frobenius 范数骤降至 **`0.0827`**（贴近有限样本随机噪声下界），平均线性 $R^2$ 压低至 **`0.0381`**。
- **Step 3（泄漏降幅）**：跨属性线性泄漏削减 $1 - 0.0381/0.7590 = \mathbf{94.98\%}$。

</details>

<a id="e05-15"></a>

#### E05-15：`[进阶综合]` ★ 多人播客话轮重叠与跨轮基频协同调度

**题目**：一段四轮双人播客对话中，说话人 S1 基础基频 $135.0\ \mathrm{Hz}$、S2 基础基频 $215.0\ \mathrm{Hz}$，基础语速 $R_0 = 2.8\ \mathrm{words/s}$，自然换轮默认间隙 $+220.0\ \mathrm{ms}$，跨轮基频协同系数 $\alpha_{\mathrm{ent}} = 0.25$。四轮参数依次为：

- 第 0 轮（S1 主话轮）：$8$ 词、语速倍率 $\gamma_0=1.00$（$t_{\mathrm{start}}=0$）；
- 第 1 轮（S2 内嵌附和）：$2$ 词、$\gamma_1=1.25$、相对第 0 轮结束的偏移 $\mathrm{FTO}=-700.0\ \mathrm{ms}$；
- 第 2 轮（S2 主话轮）：$7$ 词、$\gamma_2=1.05$、接第 0 轮结束加自然间隙 $+220.0\ \mathrm{ms}$；
- 第 3 轮（S1 抢话打断）：$6$ 词、$\gamma_3=1.10$、相对第 2 轮结束的偏移 $\mathrm{FTO}=-260.0\ \mathrm{ms}$。

按式 (5-20) 手算四轮时长、全段总时长、总重叠时长、重叠占比及第 2、3 轮的有效基频。

<details>
<summary>💡 提示</summary>

- **破题直觉**：先用 $D_m = 1000\cdot N_{\mathrm{words},m}/(2.8\,\gamma_m)$ 算出四轮各自毫秒时长；第 1 轮附和长 `571.4 ms` 全部落在第 0 轮尾端 `700 ms` 内，故整段 `571.4 ms` 均计入重叠，再加第 3 轮打断的 `260.0 ms` 重叠！
- **常见误区**：第 2 轮 S2 主话轮是接在**前一个主话轮（第 0 轮）**结束之后 $+220\ \mathrm{ms}$，不是接在自身短暂附和（第 1 轮）之后；且计算跨轮基频协同也是承接 S1 主话轮的 `135.0 Hz`。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（四轮时长与起止时钟）**：
  - 轮 0（S1）：$D_0 = 8/2.8 = 2{,}857.1\ \mathrm{ms}$，区间 `[0.0, 2857.1]`；
  - 轮 1（S2 附和）：$D_1 = 2/(2.8\times 1.25) = 571.4\ \mathrm{ms}$，起点 $2857.1 - 700 = 2157.1\ \mathrm{ms}$，完全内嵌于轮 0（重叠 **`571.4 ms`**）；
  - 轮 2（S2 主轮）：$D_2 = 7/(2.8\times 1.05) = 2{,}381.0\ \mathrm{ms}$，起点 $2857.1 + 220 = 3077.1\ \mathrm{ms}$，结束 $5{,}458.1\ \mathrm{ms}$；
  - 轮 3（S1 打断）：$D_3 = 6/(2.8\times 1.10) = 1{,}948.1\ \mathrm{ms}$，起点 $5458.1 - 260 = 5198.1\ \mathrm{ms}$，结束 **`7,146.1 ms`**（与轮 2 重叠 **`260.0 ms`**）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（总重叠与占比）**：共 `2` 处重叠，总重叠 $571.4 + 260.0 = \mathbf{831.4\ \mathrm{ms}}$，占比 $831.4 / 7146.1 = \mathbf{11.63\%}$。
- **Step 3（跨轮基频协同）**：
  - 轮 2（S2 承接 S1 `135.0 Hz`）：$f_0^{(2),\mathrm{eff}} = 0.75\times 215.0 + 0.25\times 135.0 = \mathbf{195.0\ \mathrm{Hz}}$；
  - 轮 3（S1 打断 S2 `195.0 Hz`）：$f_0^{(3),\mathrm{eff}} = 0.75\times 135.0 + 0.25\times 195.0 = \mathbf{150.0\ \mathrm{Hz}}$。

</details>

<a id="e05-16"></a>

#### E05-16：`[进阶综合]` ★ VoiceCraft 语音编辑双向 token 重排无损回环

**题目**：给定 $10$ 帧、$4$ 码本的离散语音网格，计划把原第 `[3:5)`（$2$ 帧）编辑段替换为新的 $3$ 帧语音段。依据式 (5-21) 写出 VoiceCraft 重排序列结构，核算重排后总长度、未编辑双侧前缀长度与还原后总长度，并验证因果视野双向可达性与未编辑帧的无损还原。

<details>
<summary>💡 提示</summary>

- **破题直觉**：切出左文 `L = [0:3)`（3 帧）、原编辑段 `E = [3:5)`（2 帧）、右文 `R = [5:10)`（5 帧），再按 `[L, MASK, R, MASK, E, END]` 拼接并逐段数清帧数！
- **常见误区**：训练/重排序列末尾还带 1 个 `<END>` 哨兵和 2 个 `<MASK>` 占位符（共多出 3 帧），所以重排后总长是 $10 + 3 = 13$ 帧；还原插回时要剥掉所有哨兵，新总长为 $3 + 3 + 5 = 11$ 帧。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（重排序列结构与长度）**：`[L(3), MASK(1), R(5), MASK(1), E(2), END(1)]`，重排总长 $3+1+5+1+2+1 = \mathbf{13}$ 帧；位于待生成区之前的未编辑双侧前缀 `[L, MASK, R, MASK]` 长 $3+1+5+1 = \mathbf{10}$ 帧。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（双向因果视野与变长还原）**：新编辑段从索引 `10` 开始自回归生成，标准单向因果掩码天然覆盖索引 `0..9` 内的完整 `L` 与 `R`（双向可见为真）。将生成好的 $3$ 帧 $\mathbf{E}_{\mathrm{new}}$ 贴回 `L` 与 `R` 之间，得还原序列 `[L(3), E_new(3), R(5)]`，总长 **`11` 帧**，左右未编辑声学码逐元素完全无损。

</details>

<a id="e05-17"></a>

#### E05-17：`[进阶综合]` ★ `[★★ 进阶选读]` 无切分 `GOP-SF` 对比强制对齐 GOP 边界偏移鲁棒性

**题目**：在 $T = 6$ 帧单词 `/k/ /ae/ /t/`（词表 `0=blank, 1=/k/, 2=/ae/, 3=/t/, 4=/e/`，目标 `[1, 2, 3]`）上构造三组对照：

- 干净组：帧 `0–1=/k/, 2–3=/ae/, 4–5=/t/`，对应峰概率 `0.82–0.86`；
- 错音组：帧 `2–3` 将 `/ae/` 错发为 `/e/`（概率 `0.85/0.83`）；
- 偏移组：`/k/` 拖长 1 帧，帧 2 为 `[0.10, 0.82, 0.04, 0.02, 0.02]`，帧 `3–4` 为 `/ae/` `[0.08, 0.02, 0.86, 0.02, 0.02]`，帧 5 为 `/t/`。

完成以下两项核验：

- （1）套用过期强制对齐窗口 `[2, 4)`，按式 (5-22) 手算偏移组元音 `/ae/` 的经典 $\mathrm{GOP}_{\mathrm{FA}}$；
- （2）`[零 GPU 实验]` 运行脚本按式 (5-23)～(5-24) 核验 CTC 前向–后向逐帧后验和误差，并对比 `GOP-SF` 在干净、错音与偏移三组中的元音得分。

<details>
<summary>💡 提示</summary>

- **破题直觉**：第（1）问仅涉及帧 2 和帧 3！帧 2 中 `/ae/` 概率仅 `0.04` 而最大非空白音素 `/k/` 达 `0.82`（差 $\ln(0.04/0.82) = -3.0204$）；帧 3 中 `/ae/` 自身最大 `0.86`（差 $0.0$），两帧平均立刻出精确结果 `-1.5102`！
- **常见误区**：式 (5-22) 经典 `GOP_FA` 在非空白音素中取最大竞争者；而式 (5-24) 的 `GOP-SF` 通过对全部合法 CTC 路径求和，把右移 1 帧的 `/ae/` 自动重新吸纳进来，在本例中减轻固定边界偏移的影响。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（偏移组经典 $\mathrm{GOP}_{\mathrm{FA}}$ 手算）**：过期窗口 `[2, 4)` 含帧 2 与帧 3。帧 2 贡献 $\ln(0.04/0.82) = -3.02042$，帧 3 贡献 $\ln(0.86/0.86) = 0.0$，均值 $\mathrm{GOP}_{\mathrm{FA}} = (-3.02042 + 0)/2 = \mathbf{-1.5102}$（由干净态 `0.0` 暴跌触发假阳性误报）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（前向–后向守恒与 `GOP-SF` 三组对比）**：脚本验证 $6$ 帧状态占据后验和与 $1.0$ 的最大偏差仅 $2.22 \times 10^{-16}$。干净组 `GOP-SF` 为 **`-0.01029`**；错音组骤跌至 **`-4.7633`** 并自动锁定替代音素 `4`（`/e/`）；而在边界右移 1 帧的偏移组上，`GOP-SF` 依然稳守 **`-0.00994`**。

</details>

<a id="e05-18"></a>

#### E05-18：`[进阶综合]` ★ TTS 多目标奖励接口与单指标 reward hacking 反例（零 RL 推导）

**题目**：TTS 奖励接口将四项指标按显式公式归一至 $[0, 1]$ 并做凸组合 $R_{\mathrm{TTS}} = \sum_{j=1}^4 w_j r_j$：

$$r_{\mathrm{intel}} = \mathrm{clip}(1-\mathrm{WER}, 0, 1),\quad r_{\mathrm{sim}} = \mathrm{clip}(\mathrm{SIM\text{-}o}, 0, 1),\quad r_{\mathrm{dur}} = \exp(-2|\ln\rho|),\quad r_{\mathrm{stab}} = \exp(-0.75\,N_{\mathrm{loop}})$$

其中 $\rho = D_{\mathrm{gen}}/D_{\mathrm{ref}}$。对三类候选分别代入均衡权重 `(0.45, 0.30, 0.15, 0.10)`、重 WER 权重 `(0.90, 0.04, 0.03, 0.03)` 和仅 WER 权重 `(1, 0, 0, 0)`。检查哪一组出现排名反转。

- **均衡语音**：$\mathrm{WER} = 1.5\%$、$\mathrm{SIM\text{-}o} = 0.78$、时长比 $\rho = 1.03$、$N_{\mathrm{loop}} = 0$；
- **机械崩音黑客样本**：$\mathrm{WER} = 0.5\%$、$\mathrm{SIM\text{-}o} = 0.35$、$\rho = 1.65$、$N_{\mathrm{loop}} = 0$；
- **复读样本**：$\mathrm{WER} = 22\%$、$\mathrm{SIM\text{-}o} = 0.76$、$\rho = 1.40$、$N_{\mathrm{loop}} = 3$。

<details>
<summary>💡 提示</summary>

- **破题直觉**：先算出三个样本各自的四维向量 $(r_{\mathrm{intel}}, r_{\mathrm{sim}}, r_{\mathrm{dur}}, r_{\mathrm{stab}})$，再与三套权重向量做点积即可！
- **常见误区**：$\ln(1.65) \approx 0.5008$，别漏掉指数里的系数 `-2`（得 $e^{-1.0016} = 0.3673$）；**黑客裂口**定义为综合高分减去最弱单项分（`composite - min(r_j)`）。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（三样本四维归一得分）**：
  - **均衡语音**：$r = (0.9850,\; 0.7800,\; e^{-2\ln 1.03}=0.9426,\; 1.0000)$；
  - **机械崩音样本**：$r = (0.9950,\; 0.3500,\; e^{-2\ln 1.65}=0.3673,\; 1.0000)$；
  - **复读样本**：$r = (0.7800,\; 0.7600,\; e^{-2\ln 1.40}=0.5102,\; e^{-2.25}=0.1054)$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（均衡权重 `(0.45, 0.30, 0.15, 0.10)` 正确排序）**：
  - 均衡语音：$0.45(0.985)+0.30(0.78)+0.15(0.9426)+0.10(1.0) = \mathbf{0.9186}$；
  - 机械崩音样本：$0.45(0.995)+0.30(0.35)+0.15(0.3673)+0.10(1.0) = \mathbf{0.7078}$；
  - 复读样本：$0.45(0.78)+0.30(0.76)+0.15(0.5102)+0.10(0.1054) = \mathbf{0.6661}$。
- **Step 3（重 WER）**：均衡语音、机械样本、复读样本依次得 0.9760、0.9505、0.7509，排序不变。机械样本的综合分与自身最弱项相差 $0.9505-0.3500=0.6005$。
- **Step 4（仅 WER）**：同样顺序下，$1-\mathrm{WER}$ 依次为 0.9850、0.9950、0.7800。此时机械样本才反超均衡语音。

</details>

---

## 延伸阅读与核心文献

1. Wang, C., Chen, S., Wu, Y., et al. (2023). *Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers* (VALL-E, `arXiv:2301.02111`); Zhang, Z., Zhou, L., Wang, C., et al. (2023). *Speak Foreign Languages with Your Own Voice: Cross-Lingual Neural Codec Language Modeling* (VALL-E X, `arXiv:2303.03926`); Chen, S., Liu, S., Zhou, L., et al. (2024). *VALL-E 2: Neural Codec Language Models are Human Parity Zero-Shot Text to Speech Synthesizers* (`arXiv:2406.05370`).
2. Anastassiou, P., Chen, J., Chen, J., et al. (ByteDance Seed) (2024). *Seed-TTS: A Family of High-Quality Versatile Speech Generation Models*. `arXiv:2406.02430`.
3. Du, Z., Chen, Q., Zhang, S., et al. (2024–2025). *CosyVoice* (`arXiv:2407.05407`), *CosyVoice 2* (`arXiv:2412.10117`), & *CosyVoice 3* (`arXiv:2505.17589`).
4. Hu, H., Zhu, X., He, T., et al. (Qwen Team) (2026). *Qwen3-TTS Technical Report* (`arXiv:2601.15621`); Lin, B., Zhao, B., Wang, B., et al. (2026). *StepAudio 3 Gen Technical Report* (`arXiv:2609.12945`).
5. Wang, X., Jiang, M., Ma, Z., et al. (SparkAudio) (2025). *Spark-TTS: An Efficient LLM-Based Text-to-Speech Model with Single-Stream Decoupled Speech Tokens* (`arXiv:2503.01710`); Casanova, E., Davis, K., Gölge, E., et al. (2024). *XTTS: a Massively Multilingual Zero-Shot Text-to-Speech Model* (`arXiv:2406.04904`).
6. Deng, W., Zhou, S., Shu, J., et al. (2025). *IndexTTS* (`arXiv:2502.05512`); Zhou, S., Zhou, Y., He, Y., et al. (2025). *IndexTTS2* (`arXiv:2506.21619`); Li, Y., Zhou, X., Wang, J., et al. (2026). *IndexTTS 2.5 Technical Report* (`arXiv:2601.03888`).
7. Xie, K., Shen, F., Li, J., et al. (FireRedTeam) (2025). *FireRedTTS-2: Towards Long Conversational Speech Generation for Podcast and Chatbot* (`arXiv:2509.02020`); Liao, S., Wang, Y., Li, T., et al. (2024). *Fish-Speech* (`arXiv:2411.01156`); Liao, S., Wang, Y., Liu, S., et al. (2026). *Fish Audio S2 Technical Report* (`arXiv:2603.08823`); Han, D., Li, S., Liao, S., et al. (2026). *Fish Audio Drama 3 Technical Report* (`arXiv:2610.18010`).
8. Zhang, B., Guo, C., Yang, G., et al. (2025). *MiniMax-Speech: Intrinsic Zero-Shot Text-to-Speech with a Learnable Speaker Encoder* (`arXiv:2505.07916`); Liu, A. H., et al. (Mistral AI) (2026). *Voxtral TTS* (`arXiv:2603.25551`).
9. Zeghidour, N., Kharitonov, E., Orsini, M., et al. (2025). *Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling* (Kyutai DSM-TTS, `arXiv:2509.08753`); Rouard, S., Orsini, M., & Roebel, A. (2025). *Continuous Audio Language Models* (Pocket TTS / CALM, `arXiv:2509.06926`).
10. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., et al. (2022). *Flow Matching for Generative Modeling* (`arXiv:2210.02747`); Ho, J., & Salimans, T. (2022). *Classifier-Free Diffusion Guidance* (`arXiv:2207.12598`).
11. Le, M., Vyas, A., Shi, B., et al. (2023). *Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale* (`arXiv:2306.15687`); Mehta, S., Tu, R., Beskow, J., et al. (2023). *Matcha-TTS: A fast TTS architecture with conditional flow matching* (`arXiv:2309.03199`); Kim, H., Yang, J., Yu, Y., et al. (2025). *SupertonicTTS* (`arXiv:2503.23108`).
12. Eskimez, S. E., Wang, X., Thakker, M., et al. (2024). *E2 TTS: Embarrassingly Easy Fully Non-Autoregressive Zero-Shot TTS* (`arXiv:2406.18009`); Lee, K., Kim, D. W., Kim, J., et al. (2024). *DiTTo-TTS* (`arXiv:2406.11427`); Chen, Y., Niu, Z., Ma, Z., et al. (2024). *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching* (`arXiv:2410.06885`).
13. Borsos, Z., Sharifi, M., Vincent, D., et al. (2023). *SoundStorm* (`arXiv:2305.09636`); Wang, Y., Zhan, H., Liu, L., et al. (2024). *MaskGCT: Zero-Shot Text-to-Speech with Masked Generative Codec Transformer* (`arXiv:2409.00750`); Seo, D., Park, G., Nam, K., et al. (2026). *Chatterbox-Flash: Prior-Calibrated Block Diffusion for Streaming Zero-Shot TTS* (`arXiv:2605.30748`); Zhu, H., Kang, W., Yao, Z., et al. (2025). *ZipVoice: Fast and High-Quality Zero-Shot Text-to-Speech with Flow Matching* (`arXiv:2506.13053`).
14. Jiang, Z., Ren, Y., Li, R., et al. (2025). *MegaTTS 3: Sparse Alignment Enhanced Latent Diffusion Transformer for Zero-Shot Speech Synthesis* (`arXiv:2502.18924`); Shen, K., Ju, Z., Tan, X., et al. (2023). *NaturalSpeech 2* (`arXiv:2304.09116`); Ju, Z., Wang, Y., Shen, K., et al. (2024). *NaturalSpeech 3: Zero-Shot Speech Synthesis with Factorized Codec and Diffusion Models* (FACodec, `arXiv:2403.03100`).
15. Li, Y. A., Han, C., Raghavan, V. S., et al. (2023). *StyleTTS 2* (`arXiv:2306.07691`) & Kaneko, T., et al. (2022). *iSTFTNet* (`arXiv:2203.02395`), Kokoro-82M 架构基础; Meng, L., et al. (2024). *MELLE* (`arXiv:2407.08551`); Wang, H., et al. (2025). *FELLE* (`arXiv:2502.11128`).
16. Manku, R. R., Tang, Y., Shi, X., Li, M., & Smola, A. (2025). *EmergentTTS-Eval* (`arXiv:2505.23009`); Minixhofer, C., Klejch, O., & Bell, P. (2025). *TTSDS2* (`arXiv:2506.19441`); Huang, K., Tu, Q., Fan, L., et al. (2025). *InstructTTSEval* (`arXiv:2506.16381`).
17. Thonet, T., Rozen, J., & Besacier, L. (EMNLP 2026). *Ready to Speak: Aligning LLMs for TTS-Friendly Text Generation*. `arXiv:2609.01246`.
18. Wong, M., Alshehri, A., Kao, S., & He, H. (EMNLP Industry 2025). *PolyNorm: Few-Shot LLM-Based Text Normalization for Text-to-Speech* (`arXiv:2511.03080`); Chen, Y.-C., Chang, Y.-C., Chang, Y.-C., & Yeh, Y.-R. (2022). *g2pW: A Conditional Weighted Softmax BERT for Polyphone Disambiguation in Mandarin* (`arXiv:2203.10430`).
19. Zhang, X., Zhang, X., Peng, K., et al. (2025). *Vevo: Controllable Zero-Shot Voice Imitation with Self-Supervised Disentanglement* (`arXiv:2502.07243`); Zhang, X., Zhang, J., Wang, Y., et al. (2025). *Vevo2* (`arXiv:2508.16332`); Liu, S. (2024). *Zero-shot Voice Conversion with Diffusion Transformers* (Seed-VC, `arXiv:2411.09943`).
20. Baas, M., van Niekerk, B., & Kamper, H. (2023). *Voice Conversion With Just Nearest Neighbors* (kNN-VC, `arXiv:2305.18975`); Peng, P., Huang, P.-Y., Li, S.-W., et al. (2024). *VoiceCraft* (`arXiv:2403.16973`); Wang, H., Yu, M., Hai, J., et al. (2024). *SSR-Speech* (`arXiv:2409.07556`); Liu, R., et al. (2023–2024). *FluentEditor* (`arXiv:2309.11725`) & *FluentEditor2* (`arXiv:2410.03719`); Yan, C., Wu, B., Yang, P., et al. (2025). *Step-Audio-EditX Technical Report* (`arXiv:2511.03601`).
21. Cao, X., Fan, Z., Svendsen, T., & Salvi, G. (IEEE TASLP 2025). *Segmentation-free Goodness of Pronunciation* (`arXiv:2507.16838`); Chen, Y.-W., Ma, M., & Hirschberg, J. (2025). *Read to Hear: A Zero-Shot Pronunciation Assessment Using Textual Descriptions and LLMs* (TextPA, `arXiv:2509.14187`).
22. Li, X., Wang, Y., Jiang, M., et al. (2025). *Generative Multi-modal Feedback for Singing Voice Synthesis Evaluation* (VocalCritic, `arXiv:2512.02523`); Wang, Z., Yuan, R., Geng, Z., et al. (2025). *Singing Timbre Popularity Assessment Based on Multimodal Large Foundation Model* (Sing-MD / VocalVerse, `arXiv:2512.06999`); Santos, A. N. dos, & Masiero, B. S. (2026). *A Survey on 30+ Years of Automatic Singing Assessment and Singing Information Processing* (`arXiv:2601.12153`); Gao, C., Du, Z., & Zhang, S. (2025). *DiffRO*（完整 RL 推导归口第 13 章 §13.2, `arXiv:2507.05911`）.
23. Ye, Z., Zhu, X., Chan, C.-M., et al. (2025). *Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis*. `arXiv:2502.04128`.
24. Peng, Z., Yu, J., Wang, W., et al. (2025). *VibeVoice Technical Report*. `arXiv:2508.19205`.
25. Zhou, Y., Zeng, G., Liu, X., et al. (2026). *VoxCPM2 Technical Report*. `arXiv:2606.06928`.
26. Cui, J., Xu, B., Wang, C., et al. (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
27. Zhang, L., Tian, Z., Chen, X., et al. (2023). *CPPF: A contextual and post-processing-free model for automatic speech recognition*. `arXiv:2309.07413`.
28. Zhang, Y., Bartley, T. M., Graterol-Fuenmayor, M., et al. (2023). *A Chat About Boring Problems: Studying GPT-based text normalization*. `arXiv:2309.13426`.
29. Li, J., Tu, W., & Xiao, L. (2022). *FreeVC: Towards High-Quality Text-Free One-Shot Voice Conversion*. `arXiv:2210.15418`.
30. Qin, Z., Zhao, W., Yu, X., & Sun, X. (2023). *OpenVoice: Versatile Instant Voice Cloning*. `arXiv:2312.01479`.
31. Liu, J., Li, C., Ren, Y., et al. (2021). *DiffSinger: Singing Voice Synthesis via Shallow Diffusion Mechanism*. `arXiv:2105.02446`.
