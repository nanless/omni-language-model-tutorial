# 第 1 章 从波形到全模态智能：问题定义与六大范式

🌐 **简体中文** ｜ [English](../chapters_en/01_problem-definition.md)

> **前置关卡**：第 0 章关卡 1A（基础实数运算、对数与分贝、离散概率与信息熵）。本章刻意不展开残差量化、注意力矩阵、流匹配或强化学习的内部公式，所有架构均从黑盒输入输出契约、时间速率与信息论直觉出发，并在各处标注后续主责章节。

当你对着手机说“帮我把明早去上海的航班往后改两小时”，麦克风收到的不是十几个汉字，而是一串每秒起伏数万次的连续气压波动。现代语音与全模态大模型的核心命题很直接：如何让原本只处理离散文字的语言模型，直接听懂声波里的语义、语气与环境声，并在几百毫秒内自然开口回应？

本章建立全书的四块基石：第一，按模态域与双工层级划清五类核心术语边界；第二，用可纸笔复算的算例看清音频到文本的速率鸿沟与上下文爆炸；第三，梳理 2021～2026 年演进脉络与六大架构范式（范式 A～F）；第四，严格定义帧移归一化 `RTF`、端到端 `V2V` 延迟，并拆解数据处理不等式与“语音税”现象。全章算例均对应纯 NumPy 核心 [rate_mismatch.py](../codes/chapters/ch01/core/rate_mismatch.py) 与 12 道可复现练习 [chapter01_experiments.py](../codes/chapters/ch01/chapter01_experiments.py)。

---

<a name="sec-1-1"></a>

## 1.1 五类核心概念的严格边界（ALM、SLM、SDM、OLM 与 Voice Agent）

文献和产品文档常将音频模型、语音模型、对话模型、全模态模型与语音智能体混用。为避免后续讨论张冠李戴，本节先按输入输出空间、时间同步层级和外部动作空间给出严格定义。

<a name="sec-1-1-1"></a>

### 1.1.1 模态域定义与五类模型的形式化契约

先约定全书沿用的六个信号与动作空间：

$$\begin{aligned}
\mathcal{T} &= \mathcal{V}_{\mathrm{text}}^{*}, \qquad
\mathcal{S} \subset \mathbb{R}^{T_{\mathrm{wav}}}, \qquad
\mathcal{A} = \mathcal{S} \cup \mathcal{M} \cup \mathcal{E}, \\
\mathcal{I} &= \text{still images}, \qquad
\mathcal{V} = \text{time-indexed video}, \qquad
\mathcal{U}_{\mathrm{tool}} = \text{external tools and actions}.
\end{aligned} \tag{1-1}$$

式（1-1）中，$\mathcal{T}$ 为文本词表上的离散序列；$\mathcal{S}$ 为人类口语波形，兼含词汇、音色与韵律；$\mathcal{A}$ 为广义声学波形，涵盖口语 $\mathcal{S}$、音乐 $\mathcal{M}$ 与环境声 $\mathcal{E}$；$\mathcal{I}$、$\mathcal{V}$ 为静态图像与带时间戳的视频流；$\mathcal{U}_{\mathrm{tool}}$ 为外部函数调用与状态读写动作。

据此可将五类系统严格区分：

1. **音频语言模型（ALM / LALM）**：面向广义声学域 $\mathcal{A}$ 的理解或生成模型。理解型 LALM 签名为 $\mathcal{A} \times \mathcal{T} \to \mathcal{T}$，代表为 LTU、SALMONN、Qwen2-Audio、Audio Flamingo 3 与 DIFFA-2；通用生成型 ALM 签名为 $\mathcal{A} \cup \mathcal{T} \to \mathcal{A} \cup \mathcal{T}$，如 AudioLM、MusicGen 与 Kimi-Audio。其声学范围严格宽于纯语音模型，多数理解型 LALM 以离线回合制运行。
2. **语音语言模型（SLM / SpeechLM）**：聚焦人类口语分布 $\mathcal{S}$，绕开“先转写再合成”的显式纯文本中转。依 Arora 等人（`arXiv:2504.08528`）与 Cui 等人（`arXiv:2410.03751`）划分，SLM 含无文本纯语音模型 $\mathcal{S} \to \mathcal{S}$（如 GSLM、dGSLM）与语音-文本联合模型 $\mathcal{S} \cup \mathcal{T} \to \mathcal{S} \cup \mathcal{T}$（如 TWIST、Spirit-LM、GLM-4-Voice、Step-Audio 与 MiMo-Audio）。
3. **口语对话模型（SDM）**：面向实时多轮人机口语交互的 SLM 或全模态分支，显式建模轮次切换、停顿、回馈词与插话打断。**半双工 SDM** 轮流听说，代表如 LLaMA-Omni；**全双工 SDM** 在共享时钟上同步吞吐用户流 $\mathbf{x}^{(\mathrm{usr})}(t)$ 与系统流 $\mathbf{y}^{(\mathrm{sys})}(t)$，代表如 dGSLM、Moshi、SyncLLM、Freeze-Omni、MinMo 与 PersonaPlex（详见第 9 章）。
4. **全模态语言模型（OLM / Omni-MLLM）**：单一统一架构原生接收至少三种异构模态，如 $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$，并原生输出至少两种模态（典型为同步流式文本与语音）。代表体系包括 GPT-4o、Gemini Live、Qwen2.5/3/3.5-Omni、MiniCPM-o 2.6/4.5 与 Ming-Omni，其核心增量在于视觉感知与音画时间同步（详见第 4 章）。
5. **语音智能体（Voice Agent）**：系统级软件与模型闭环，而非单一权重检查点。按 Negi 等人综述（`arXiv:2609.30798`），无论是外部编排的流式级联框架（LiveKit Agents、Pipecat），还是原生语音接口（OpenAI Live API、Gemini Live API），只有外接实时音频传输、回声消除、打断状态机、外部工具执行 $\mathcal{U}_{\mathrm{tool}}$ 与持久化状态后，才构成完整的 Voice Agent（详见第 10 章）。

下表给出五类概念的形式化输入输出契约总览：

| 类别 | 输入模态域 | 输出模态域 | 时间交互模式 | 外部工具 $\mathcal{U}_{\mathrm{tool}}$ | 典型代表 |
|---|---|---|---|---|---|
| **ALM / LALM** | $\mathcal{A}$ + $\mathcal{T}$ | $\mathcal{T}$ 或 $\mathcal{A} \cup \mathcal{T}$ | 离线 / 回合制 | 可选 | LTU、SALMONN、Qwen2-Audio、Audio Flamingo 3、DIFFA-2 |
| **SLM / SpeechLM** | $\mathcal{S}$ + $\mathcal{T}$ | $\mathcal{S}$ + $\mathcal{T}$ | 离线 / 流式 | 可选 | GSLM、AudioLM、TWIST、Spirit-LM、GLM-4-Voice、MiMo-Audio |
| **SDM（半双工）** | $\mathcal{S}$ + $\mathcal{T}$ | $\mathcal{S}$ + $\mathcal{T}$ | 流式轮流听说 | 可选 | LLaMA-Omni、LLaMA-Omni 2、Mini-Omni、GLM-4-Voice |
| **SDM（全双工）** | 连续 $\mathcal{S}^{(\mathrm{usr})}(t)$ | 连续 $\mathcal{S}^{(\mathrm{sys})}(t)$ + $\mathcal{T}$ | 同步双工 L0～L3 | 可选 | dGSLM、Moshi、LSLM、SyncLLM、Freeze-Omni、PersonaPlex |
| **OLM / Omni** | $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$ | $\mathcal{T} \cup \mathcal{S}$ 或含图像 | 回合制 / 全双工 | 原生或接口 | GPT-4o、Gemini Live、Qwen2.5/3/3.5-Omni、MiniCPM-o 4.5 |
| **Voice Agent** | 实时音视频 + 观测 | 实时语音 + 工具调用 | 含传输与回声消除 | **核心必需** | LiveKit/Pipecat 级联、OpenAI/Gemini Live API、Gander |

<a name="sec-1-1-2"></a>

### 1.1.2 全双工架构的 L0～L3 层级与概念包含关系

针对全双工口语对话，Lu 等人（`arXiv:2606.19453`）按“空闲、倾听、发声、等待与并发状态机决策所在位置”将现有架构划分为 **L0～L3 四级层级**：

- **L0（外部模块控制）**：由语言模型外部的语音活动检测（VAD）、端点检测器或编排脚本决定截断与播放，典型如级联管线与 FireRedChat、FlexDuo、X-Talk。其优点是热插拔灵活，缺点是声学阈值易把自然附和误判成打断。
- **L1（隐状态旁路预测）**：挂载轻量分类头读取主干每块隐状态，实时判定继续发声、让出话权或等待，代表为 Freeze-Omni 与 MinMo。
- **L2（词元级同步双流）**：单一序列模型在固定帧时钟上同步追踪用户与系统双轨（并行双流或定长时间片交错），原生学会打断与回馈词，代表为 Moshi、LSLM、SyncLLM、OmniFlatten 与 MiniCPM-o 4.5。
- **L3（共享连续潜态）**：用户流入音频与系统流出音频因果共同更新连续共享潜状态，无离散切片边界。按 `arXiv:2606.19453` 综述，L3 截至 2026 年中期仍属开放前沿，尚无量产落地系统。

对照图 1-1 可以一眼看清五类概念的集合包含关系与 L0～L3 控制层级位置：

![图1-1 五类模型概念边界与 L0～L3 全双工包含关系](../figures/fig93_concept_five_model_boundaries.png)

读图 1-1 时聚焦三条边界：声学域上 $\mathcal{S} \subset \mathcal{A}$，故 SLM 是 ALM 的声学子域，而全双工 SDM 在时间并发上超越离线 ALM；模态上 OLM 在 ALM 上叠加视觉，结合流式双工即兼任 SDM；最外层 Voice Agent 同时囊括 L0 级联与 L1/L2 原生模型，关键标志是闭环连接外部工具 $\mathcal{U}_{\mathrm{tool}}$ 与传输层。

> **可证伪边界判据**：若某系统仅输出文本且无外部工具闭环，即便支持复杂音乐与环境声推理，也属于 ALM 而非 SDM 或 Voice Agent；若某端到端模型在播放期间丢弃麦克风输入，则最多属于半双工 SDM，不满足 L0～L3 全双工定义。

---

<a name="sec-1-2"></a>

## 1.2 音频到文本的模态速率鸿沟与上下文爆炸

为什么不能把麦克风录到的数字采样点直接输入标准语言模型？核心原因在于音频与文本的时间采样密度跨越近四个数量级，叠加自注意力平方开销后，会迅速击穿上下文窗口与显存上限。

<a name="sec-1-2-1"></a>

### 1.2.1 从 24 kHz 波形到 4 tok/s 口语：60 秒与 10 分钟手算对比

设单声道音频时长为 $D$ 秒，某层表征的时间帧率为 $f_r\ \mathrm{Hz}$，每时间步并行包含 $Q$ 条离散流。时间步数 $T_{\mathrm{aud}}$ 与展平总词元数 $N_{\mathrm{flat}}$ 满足：

$$T_{\mathrm{aud}} = \lfloor f_r D \rfloor, \qquad N_{\mathrm{flat}} = T_{\mathrm{aud}} \cdot Q = \lfloor f_r D \rfloor \cdot Q. \tag{1-2}$$

若改用相邻码本错开 1 步的对角**延迟模式**（排布原理见第 4 章），或采用时间步并行、步内分层预测，则主干序列步数分别缩减为：

$$N_{\mathrm{delay}} = T_{\mathrm{aud}} + Q - 1, \qquad N_{\mathrm{par}} = T_{\mathrm{aud}}. \tag{1-3}$$

退化极限自检：当单流表征 $Q = 1$ 时，式（1-2）与式（1-3）同时退化为 $N_{\mathrm{flat}} = N_{\mathrm{delay}} = N_{\mathrm{par}} = T_{\mathrm{aud}}$。

取 **60 秒（1 分钟）** 与 **600 秒（10 分钟）** 语音，以自然口语 $f_{\mathrm{txt}} = 4\ \mathrm{tok/s}$ 为统一参考基线，逐层手算单元数（与入门前哨图 0 及 `E01-02` 同口径）：

1. **24 kHz 原始 PCM**（$f_r = 24{,}000\ \mathrm{Hz}, Q = 1$）：60 秒含 $1{,}440{,}000$ 采样点，10 分钟达 $14{,}400{,}000$ 点，是同段文本的 **$6{,}000\times$**。
2. **100 Hz Log-Mel 谱**（10 ms 帧移，$Q = 1$）：60 秒为 $6{,}000$ 帧，10 分钟为 $60{,}000$ 帧，为文本的 **$25\times$**。
3. **50 Hz SSL 特征**（HuBERT/Whisper 20 ms 帧移，$Q = 1$）：60 秒为 $3{,}000$ 帧，10 分钟为 $30{,}000$ 帧，为文本的 **$12.5\times$**。
4. **75 Hz × 8 EnCodec**（24 kHz 编解码器，$Q = 8$）：展平速率高达 $600\ \mathrm{tok/s}$，60 秒生成 $36{,}000$ 词元，10 分钟膨胀至 **$360{,}000$ 词元**，达文本的 **$150\times$**。
5. **12.5 Hz × 8 Mimi**（80 ms 帧移，$Q = 8$）：按时间步计，60 秒仅 $750$ 步、10 分钟仅 $7{,}500$ 步，为文本的 **$3.125\times$**；若强行展平 8 码本，则跳升至 $6{,}000$ 与 $60{,}000$ 词元，为文本的 $25\times$。
6. **12.5 Hz 单码本语音词元**（GLM-4-Voice，$Q = 1$）：60 秒严格为 $750$ 词元，10 分钟为 $7{,}500$ 词元，稳定在文本的 $3.125\times$。
7. **自然口语文本基线**（$f_{\mathrm{txt}} = 4\ \mathrm{tok/s}$）：60 秒为 $240$ 词元，10 分钟为 $2{,}400$ 词元。

| 音频表征层级 | 帧率 $f_r$（Hz） | 流数 $Q$ | 60 秒（时间步 / 展平） | 10 分钟（时间步 / 展平） | 展平相对文本倍率 |
|---|---:|---:|---:|---:|---:|
| **24 kHz 原始 PCM** | 24,000 | 1 | 1,440,000 / 1,440,000 | 14,400,000 / 14,400,000 | $6{,}000.0\times$ |
| **100 Hz Log-Mel** | 100 | 1 | 6,000 / 6,000 | 60,000 / 60,000 | $25.0\times$ |
| **50 Hz SSL 编码** | 50 | 1 | 3,000 / 3,000 | 30,000 / 30,000 | $12.5\times$ |
| **75 Hz × 8 EnCodec** | 75 | 8 | 4,500 / 36,000 | 45,000 / 360,000 | $150.0\times$ |
| **12.5 Hz × 8 Mimi** | 12.5 | 8 | 750 / 6,000 | 7,500 / 60,000 | $25.0\times$（步数 $3.125\times$） |
| **12.5 Hz × 1 单码本** | 12.5 | 1 | 750 / 750 | 7,500 / 7,500 | $3.125\times$ |
| **自然口语文本基线** | 4 | 1 | 240 / 240 | 2,400 / 2,400 | $1.0\times$ |

结合图 1-2 可以直观感受这跨越近四个数量级的逐级压缩阶梯：

![图1-2 音频到文本的模态速率鸿沟阶梯](../figures/fig06_ch01_rate_mismatch_ladder.png)

读图 1-2 时关注两段关键落差：24 kHz 波形压至 100 Hz 梅尔谱消去 $240\times$ 冗余（第 2 章），再压至 12.5 Hz 编解码再降 $8\times$（第 3 章）；同时可见若把多码本 $Q = 8$ 粗暴展平，速率会瞬间反弹回高密度区。

<a name="sec-1-2-2"></a>

### 1.2.2 离散码率公式与 1 分钟 / 10 分钟 / 1 小时序列展开

设离散编解码器帧率为 $f_r\ \mathrm{Hz}$，共 $Q$ 层码本，第 $q$ 层词表大小为 $V_q > 1$。其总码率（采用十进制 `bps` / `kbps`）与相对 $f_s\ \mathrm{Hz}$、$B_{\mathrm{bit}}$ 比特原始 PCM 的压缩倍数为：

$$R = f_r \sum_{q=1}^{Q} \log_2 V_q \quad [\mathrm{bps}], \tag{1-4}$$

$$\rho_{\mathrm{comp}} = \frac{f_s \cdot B_{\mathrm{bit}}}{R}. \tag{1-5}$$

利用式（1-4）与式（1-5）可手算验证六种典型词元化器（详见第 3 章，数值与 `E01-05` 逐位一致）：

- **GLM-4-Voice**（`arXiv:2412.02612`）：$12.5\ \mathrm{Hz}, Q = 1, V_1 = 16{,}384 = 2^{14}$，得 $R = 12.5 \times 14 = \mathbf{175.0\ \mathrm{bps}}$，相对 16 kHz 16-bit PCM（$256{,}000\ \mathrm{bps}$）压缩 **$1{,}462.86\times$**。
- **Single-Codec**（`arXiv:2406.07422`）：$24{,}000 / 1{,}024 = 23.4375\ \mathrm{Hz}, Q = 1, V_1 = 8{,}192 = 2^{13}$，得 $R = \mathbf{304.6875\ \mathrm{bps}}$。
- **NeuCodec**（`arXiv:2509.09550`）：$50\ \mathrm{Hz}, Q = 1, V_1 = 65{,}536 = 2^{16}$，得 $R = \mathbf{800.0\ \mathrm{bps}}$。
- **Mimi**（`arXiv:2410.00037`）：$12.5\ \mathrm{Hz}, Q = 8, V_q = 2{,}048 = 2^{11}$，得 $R = 12.5 \times 8 \times 11 = \mathbf{1{,}100.0\ \mathrm{bps}}$，相对 24 kHz 16-bit PCM（$384{,}000\ \mathrm{bps}$）压缩 **$349.09\times$**。
- **EnCodec 24 kHz**：$75\ \mathrm{Hz}, Q = 8, V_q = 1{,}024 = 2^{10}$，得 $R = 75 \times 8 \times 10 = \mathbf{6{,}000.0\ \mathrm{bps}}$，相对 24 kHz PCM 压缩 **$64.0\times$**。
- **Step-Audio 双流**（`arXiv:2502.11946`）：16.7 Hz 语义流（$V = 1{,}024$，10 bit）与 25 Hz 声学流（$V = 4{,}096$，12 bit）按 2:3 交错，总速率 $41.7\ \mathrm{tok/s}$，总码率 $167 + 300 = \mathbf{467.0\ \mathrm{bps}}$。

当音频拉长到 1 分钟、10 分钟与 1 小时，多码本展平会迅速冲破常见 $128\mathrm{k} = 131{,}072$ 词元上下文上限（对应 `E01-03`）：

| 编解码与排布方式 | 1 分钟（60 s） | 10 分钟（600 s） | 1 小时（3,600 s） | 128k 上限最长时长 |
|---|---:|---:|---:|---:|
| **EnCodec 75 Hz × 8（展平）** | 36,000 | **360,000（超限）** | **2,160,000（超限）** | **3.64 分钟** |
| **EnCodec 75 Hz × 8（延迟）** | 4,507 | 45,007 | **270,007（超限）** | **29.13 分钟** |
| **Mimi 12.5 Hz × 8（展平）** | 6,000 | 60,000 | **360,000（超限）** | **21.85 分钟** |
| **Mimi 12.5 Hz × 8（时间步）** | 750 | 7,500 | 45,000 | **174.76 分钟**（约 2.91 小时） |

仅靠把 75 Hz 展平改为 12.5 Hz 时间步并行，同等 128k 窗口可容纳音频时长就从 3.64 分钟跃升 48 倍至近 3 小时。

<a name="sec-1-2-3"></a>

### 1.2.3 二次注意力计算量与 KV 缓存显存缩放

序列长度 $N$ 同时放大算力与显存消耗。标准全局自注意力的位置配对数为 $N^2$，单层核心乘加量正比于 $4 N^2 d_{\mathrm{model}}$。将帧率从 $f_{r,1}$ 降至 $f_{r,2}$ 时，注意力计算量呈平方缩减：

$$\frac{N_1^2}{N_2^2} = \left(\frac{f_{r,1} D}{f_{r,2} D}\right)^2 = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2. \tag{1-6}$$

以 10 分钟音频和 $d_{\mathrm{model}} = 4{,}096$ 为例（对应 `E01-04`），100 Hz 梅尔谱的 60,000 帧产生 $3.6 \times 10^9$ 配对，单层注意力需 $58{,}982.4\ \mathrm{GFLOPs}$；压至 50 Hz 缩小 $4\times$，压至 12.5 Hz（7,500 步）严格缩小 **$64\times$** 至 $921.6\ \mathrm{GFLOPs}$；相较 4 tok/s 文本，100 Hz 梅尔谱的二次代价仍高出 **$625\times$**。

在自回归流式解码中，历史键值（KV）缓存随序列长度线性增长（原理详见第 4 章与第 12 章）。对于层数 $L$、批大小 $B$、键值头数 $H_{\mathrm{kv}}$、头维 $d_h$、每元素字节数 $b_{\mathrm{elem}}$ 的分组查询注意力主干，总字节数为：

$$M_{\mathrm{KV}} = 2 L B H_{\mathrm{kv}} N d_h b_{\mathrm{elem}} \quad [\mathrm{bytes}]. \tag{1-7}$$

严格按全书 `N7` 二进制单位计算，即 $1\ \mathrm{KiB} = 1{,}024\ \mathrm{B}$、$1\ \mathrm{MiB} = 1{,}024^2\ \mathrm{B}$、$1\ \mathrm{GiB} = 1{,}024^3\ \mathrm{B}$。取典型 7B～8B 级 FP16 主干参数 $L = 32, B = 1, H_{\mathrm{kv}} = 8, d_h = 128, b_{\mathrm{elem}} = 2$，可得单词元占用 $131{,}072\ \mathrm{B} = \mathbf{128\ \mathrm{KiB}}$。

代入式（1-7）核验不同速率的显存压力（对应 `E01-06`）：

- **4 tok/s 文本**，10 分钟（2,400 词元）：$\mathbf{300.0\ \mathrm{MiB}}$。
- **12.5 Hz 时间步**，10 分钟（7,500 词元）：$\mathbf{937.5\ \mathrm{MiB}}$；1 小时（45,000 词元）：$\mathbf{5.49\ \mathrm{GiB}}$。
- **50 Hz SSL**，10 分钟（30,000 词元）：$\mathbf{3.66\ \mathrm{GiB}}$。
- **600 tok/s 展平 EnCodec**，10 分钟（360,000 词元）：$\mathbf{43.95\ \mathrm{GiB}}$，单 KV 缓存已击穿 24 GiB 单卡。在 24 GiB 纯 KV 预算下，600 tok/s 展平流仅撑 **5.46 分钟**，而 12.5 Hz 流可撑 **262.14 分钟**。

图 1-3 直观展示多码本展开与 KV 缓存显存随音频时长的发散斜率：

![图1-3 多码本展开、序列长度爆炸与 KV 缓存显存缩放](../figures/fig07_ch01_context_token_explosion.png)

读图 1-3 时留意 128k 上下文与 24 GiB 显存两条警戒线：低帧率与非展平多流排布，是让长音频真正进入工程可用区的前提。

> **失效边界**：式（1-6）与式（1-7）以全局稠密自注意力为前提；若主干采用滑动窗口、混合线性注意力（如 Qwen3.5-Omni）或固定查询跨注意力，长序列复杂度可降至线性，但前端仍须先把波形压至低帧率表征。

---

<a name="sec-1-3"></a>

## 1.3 六大架构范式全景（范式 A～F）与历史演进

面对上述边界与速率矛盾，音频与全模态语言模型在 2021～2026 年迅速迭代。本节先以五阶段时间线定位演进脉络，再在统一黑盒 I/O 口径下拆解六大架构范式。

<a name="sec-1-3-1"></a>

### 1.3.1 2021～2026 年五个演进阶段全景

下表按时间顺序汇总五个阶段的里程碑工作与核心突破，具体内部结构统一留待各主责章节解剖：

| 演进阶段 | 时间跨度 | 里程碑模型（一手核验出处） | 核心架构突破 | 遗留关键瓶颈 |
|---|---|---|---|---|
| **时代 0：级联工业基线** | 2021 前至今 | Whisper / Conformer + 文本 LLM + VITS / HiFi-GAN | 模块解耦，文本智力零损耗，便于热替换与合规审计 | 纯文本窄门抹杀韵律情感，串行延迟常超 1 秒 |
| **时代 1：无文本语音与编解码 LM** | 2021～2023 | GSLM（`2102.01192`）、dGSLM（`2203.16502`）、AudioLM（`2209.03143`）、VALL-E（`2301.02111`）、TWIST（`2305.13009`）、MusicGen（`2306.05284`）、AudioPaLM（`2306.12925`） | 证实离散声学词元可直接做语言建模；提出文本初始化与多码本延迟模式 | 纯语音训练世界知识薄弱；多阶段层级难以流式交互 |
| **时代 2：编码器适配器理解** | 2023～2024 中 | LTU（`2305.10790`）、SALMONN（`2310.13289`）、Qwen-Audio（`2311.07919`）、Spirit-LM（`2402.05755`）、SLAM-ASR（`2402.08846`）、Qwen2-Audio（`2407.10759`） | 用 MLP、卷积或窗口 Q-Former 接入连续音频特征；提出词级语音-文本交错 | 多数仅支持音频理解输出文本；ASR 偏置削弱环境音感知 |
| **时代 3：原生端到端与全双工拐点** | 2024.05～2025 初 | GPT-4o、LSLM（`2408.02622`）、Mini-Omni（`2408.16725`）、LLaMA-Omni（`2409.06666`）、SyncLLM（`2409.15594`）、Moshi（`2410.00037`）、Freeze-Omni（`2411.00774`）、GLM-4-Voice（`2412.02612`）、CosyVoice 2（`2412.10117`）、Hibiki（`2502.03382`） | 亚 300 ms 原生语音对话与 L1/L2 全双工爆发；12.5 Hz 低帧率词元器与内心独白成熟 | 全双工重叠语料稀缺；同步时钟下复杂推理显著下滑 |
| **时代 4：MoE 全模态、RL 与扩散前沿** | 2025～2026 末 | Step-Audio（`2502.11946`）、Qwen2.5/3/3.5-Omni（`2503.20215` / `2509.17765` / `2604.15804`）、SALMONN-omni（`2505.17060`）、Audio Flamingo 3（`2507.08128`）、MiMo-Audio（`2512.23808`）、DIFFA-2（`2601.23161`）、PersonaPlex（`2602.06053`）、MiniCPM-o 4.5（`2604.27393`） | Thinker–Talker MoE 解耦防遗忘；音频 RL 突破推理瓶颈；无分词器连续与离散扩散兴起 | 双主干推理显存与批调度复杂；非自回归扩散与开放流式仍存张力 |

这里特别核正两处常被张冠李戴的旗舰规格。第一，开源 **Qwen3-Omni**（`arXiv:2509.17765`）为 **30B-A3B** MoE Thinker 配约 3B MoE Talker、12.5 Hz AuT 编码器与因果卷积声码器 Code2Wav，理论冷启动首包延迟 234 ms；而后继 **Qwen3.5-Omni**（`arXiv:2604.15804`）已扩展至**数千亿参数级混合注意力 MoE**，具备 256k 上下文并可吞吐超过 10 小时连续音频。

第二，**MiMo-Audio**（`arXiv:2512.23808`）的 1.2B 分词器在训练时采用 25 Hz、20 层残差码本，而 MiMo-Audio-7B 语言主干建模其前 8 层（200 tok/s）并经 4 倍成块压缩至 6.25 Hz 步进，引用时需区分分词器全深度与主干实际建模深度。

<a name="sec-1-3-2"></a>

### 1.3.2 六大架构范式（范式 A～F）的 I/O 契约与失效边界

所有音频、语音与全模态模型均可归入以下六大黑盒范式之一，内部张量推导将在后续主责章节逐一展开。

**范式 A：级联管线（ASR → 文本 LLM → TTS）与半级联变体**

范式 A 在输入语音 $\mathbf{x}_{\mathrm{aud}}$ 与输出语音 $\mathbf{y}_{\mathrm{aud}}$ 之间插入输入转写 $\hat{\mathbf{w}}_{\mathrm{in}}$ 与回复文本 $\hat{\mathbf{w}}_{\mathrm{out}}$ 两道离散文本窄门，工程中做单点解码：

$$\hat{\mathbf{w}}_{\mathrm{in}} = \arg\max_{\mathbf{w}} P_{\mathrm{ASR}}(\mathbf{w} \mid \mathbf{x}_{\mathrm{aud}}), \quad
\hat{\mathbf{w}}_{\mathrm{out}} \sim P_{\mathrm{LLM}}(\cdot \mid \hat{\mathbf{w}}_{\mathrm{in}}), \quad
\mathbf{y}_{\mathrm{aud}} \sim P_{\mathrm{TTS}}(\cdot \mid \hat{\mathbf{w}}_{\mathrm{out}}). \tag{1-8}$$

- **契约与优势**：入模速率最低（约 4 tok/s），文本主干零权重污染，热替换前沿模型最容易，且保留完整文本审计日志。半级联变体额外透传情感标签或韵律向量以缓解失真。
- **失效边界**：当意图依赖反讽语气、迟疑或声学环境时，纯文本窄门会触发不可逆信息坍塌；五段串行等待令首包延迟常达 700～1,500 ms（详见第 10 章）。

**范式 B：连续音频编码器 + 跨模态适配器 → 文本 LLM**

范式 B 取消转写，将 100 Hz 梅尔谱经连续编码器与降采样适配器（MLP、步长卷积、窗口 Q-Former 或门控跨注意力，详见第 2 章）压缩至 3～25 Hz 连续向量送入文本主干，输出文本，典型如 Qwen2-Audio、SALMONN、Audio Flamingo 3 与 Voxtral。

- **契约与优势**：输入端无离散量化损耗，兼顾语音、音乐与环境声，10 分钟音频在 12.5 Hz 下仅占 7,500 步。
- **失效边界**：仅覆盖 $\mathcal{A} \times \mathcal{T} \to \mathcal{T}$ 理解路径，无法原生发声；若编码器仅由 ASR 目标预训练，常会滤除非语音与说话人细节（详见第 2 章与第 7 章）。

**范式 C：纯离散词元单流与交错自回归语言模型**

范式 C 直接把离散音频词元并入文本词表，以统一自回归目标建模单流或交错序列。除纯语音单流（GSLM、TWIST）和先文本后语音切换（SpeechGPT）外，流式交错路线最具代表性：GLM-4-Voice 按严格的 **13 文本 : 26 语音（1:2）** 比例交替生成 12.5 Hz 单码本流；Step-Audio 以 2:3 交错 16.7 Hz 与 25 Hz 双码本（41.7 tok/s）；Kimi-Audio 则在输入侧融合离散与连续特征并设并行文本/语音输出头（详见第 3 章与第 4 章）。

- **契约与优势**：几乎不改标准 Transformer 结构即可复用现有推理引擎，支持 300～800 ms 级端到端流式发声。
- **失效边界**：单码本超低码率（如 175 bps）难以承载丰富音色与复杂背景音，且全参数联合训练若缺少大规模文本回放，易导致文本推理退化。

**范式 D：多流、层级化与时间-深度分层自回归模型**

当高保真语音、音乐或全双工需要每帧 $Q \in \{4, 8, 16\}$ 层并行码本时，范式 D 拒绝展平，改用多阶段级联（AudioLM、VALL-E）、对角延迟模式（MusicGen、Mini-Omni，仅增 $Q-1$ 步），或时间-深度分层主干。例如 Moshi 的时间主干每 80 ms 汇聚用户 8 码本、系统 8 码本与 1 个内心独白文本词元共 17 路输入，再由轻量深度子网步内逐层解码（详见第 4 章与第 9 章）。

- **契约与优势**：主干序列长度锁定在 12.5 Hz，同时保有多码本音质，原生支持 L2 同步全双工与 160～250 ms 低延迟。
- **失效边界**：刚性帧同步时钟在静默期也持续前向推理并消耗 KV 缓存；锁步发声节奏限制了模型停顿执行长链条逻辑思考的能力。

**范式 E：解耦 Thinker–Talker（思考者-发声者）双系统架构**

范式 E 是 2025～2026 年工业级全模态模型的主流范式，代表包括 Qwen2.5/3/3.5-Omni、Freeze-Omni、LLaMA-Omni 2、MinMo 与端侧 9B 全双工模型 MiniCPM-o 4.5。它把多模态推理主干 **Thinker** 与流式声学主干 **Talker** 拆开，两者通过连续隐状态桥接实时传递语义与韵律上下文（详见第 4 章、第 9 章与第 12 章）。

- **契约与优势**：解耦乃至完全冻结文本主干（如 Freeze-Omni）可几乎消除语音税；配合因果声码器（如 Qwen3-Omni 的 Code2Wav）实现 210～250 ms 冷启动流式输出，并支持 L1 旁路或 L2 时分复用全双工。
- **失效边界**：推理端需维护双主干 KV 缓存与跨模块调度，显存与批处理更复杂；若 Thinker 上下文不回写 Talker 实际发出的声学进度，中途打断时易出现状态错位。

**范式 F：无分词器连续潜空间与非自回归 / 离散扩散模型**

范式 F 打破“必须离散量化”或“必须从左到右逐帧自回归”两条常规。连续路线直接在梅尔谱或音频自编码潜块上做自回归或局部流匹配预测，代表为 MELLE、SALAD、DiTAR、Kyutai CALM、VibeVoice 与 VoxCPM2（详见第 6 章与第 15 章）；离散扩散路线则用双向扩散语言模型经少量并行去噪步恢复音频或文本，代表为 F5-TTS、MaskGCT、DIFFA-2、Whisper-LLaDA 与 LLaDA-TTS（详见第 15 章）。

- **契约与优势**：连续路线免除量化失真并通过成块预测压缩步数；双向扩散天生具备左右双侧上下文视野，天然胜任语音局部无缝编辑与并行推理。
- **失效边界**：整句非自回归与全局扩散往往需要预设总时长，开放式流式对话难度高于因果自回归，需借助分块流匹配或块扩散折中；多步去噪迭代也会抬高单块算力延迟。

图 1-4 汇总了六大范式的黑盒信号拓扑与主责章节指针：

![图1-4 六大架构范式（范式 A～F）黑盒 I/O 拓扑与速率契约](../figures/fig94_concept_six_paradigms_io.png)

下表给出六大范式的横向契约总对照（对应 `E01-07`）：

| 对比维度 | 范式 A：级联 | 范式 B：编码器+适配器 | 范式 C：单流离散 AR | 范式 D：多流 / 时间-深度 | 范式 E：Thinker–Talker | 范式 F：连续 / 扩散混合 |
|---|---|---|---|---|---|---|
| **典型 I/O** | $\mathcal{S} \to \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{T}$ | $\mathcal{S}, \mathcal{T} \to \mathcal{S}, \mathcal{T}$ | $\mathcal{S}^{(\mathrm{usr})} \leftrightarrow \mathcal{S}^{(\mathrm{sys})}, \mathcal{T}$ | $\mathcal{T}, \mathcal{A}, \mathcal{I}, \mathcal{V} \to \mathcal{T}, \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{A}, \mathcal{T}$ |
| **音频表征** | 纯文本转写 | 连续编码特征 | 单/双码本离散词元 | 多层并行离散码本 | 连续输入 + 多码本输出 | 连续潜块或双向扩散 |
| **10 分钟主干步数** | 约 2,400 步 | 约 7,500 步 | 约 7,500 步 | 约 7,500 步 | 约 7,500 步 | 视块长与迭代步而定 |
| **副语言保真** | 在转写窄门丢失 | 仅输入侧保留 | 受限于单码本容量 | 高（多码本双轨） | 高（连续感知 + 16 码本） | 极高（连续无量化损） |
| **文本智力保持** | **几乎零损耗** | 较稳健 | 需海量文本回放 | 受锁步时钟制约 | **近零损耗（解耦/冻结）** | 视主干是否冻结而定 |
| **冷启动 TTFA** | 700～1,500 ms | 不适用 | 300～800 ms | **160～250 ms** | **210～250 ms** | 150 ms（分块）～>1 s |
| **原生全双工** | 仅 L0 外部截断 | 否 | 需时间片交错 L2 | **原生 L2** | **L1 或 L2 时分复用** | 前沿探索中 |
| **深入主责章节** | 第 5、6、10 章 | 第 2、7 章 | 第 3、4 章 | 第 4、9 章 | 第 4、9、12 章 | 第 6、15 章 |

---

<a name="sec-1-4"></a>

## 1.4 实时性度量（RTF、TTFA、V2V）与“语音税”现象

把语音与全模态模型推向真实交互，必须同时跨过两道硬门槛：第一道是实时吞吐与响应延迟构成的**时间墙**，第二道是“听清了字却推理变差”构成的**智力墙**。

<a name="sec-1-4-1"></a>

### 1.4.1 帧移归一化 RTF、RTFx 与“窗长归一化陷阱”

**物理直觉**：流式系统能否长期稳态实时，取决于每推进一段**新增音频**所需计算时间是否不超过这段新增时长；一旦算得比声音流进来慢，队列积压就会无限发散。

设每推进一个流式步长覆盖的新增音频时长（帧移 / 块步长）为 $T_{\mathrm{hop}} > 0$，完成该步的计算耗时为 $T_{\mathrm{proc}} \ge 0$。按全书音频评测第三条红线，**实时因子（RTF）**与**实时倍率（RTFx）**严格定义为：

$$\mathrm{RTF} = \frac{T_{\mathrm{proc}}}{T_{\mathrm{hop}}}, \qquad \mathrm{RTFx} = \frac{1}{\mathrm{RTF}} = \frac{T_{\mathrm{hop}}}{T_{\mathrm{proc}}}. \tag{1-9}$$

可持续实时运行要求 $\mathrm{RTF} \le 1$（等价于 $\mathrm{RTFx} \ge 1\times$），生产多路并发常预留 $\mathrm{RTF} \le 0.5$。

**极小手算例与窗长归一化陷阱**：评测报告中常见的隐蔽错误，是拿**分析窗长** $T_{\mathrm{win}}$ 替代**帧移** $T_{\mathrm{hop}}$ 作分母。考虑标准 16 kHz 前端：窗长 $T_{\mathrm{win}} = 25\ \mathrm{ms}$、帧移 $T_{\mathrm{hop}} = 10\ \mathrm{ms}$，端侧单步计算耗时 $T_{\mathrm{proc}} = 12\ \mathrm{ms}$（对应 `E01-08`）：

1. **真实帧移口径**：每秒须算 100 帧、总耗时 $1{,}200\ \mathrm{ms}$，故 $\mathrm{RTF}_{\mathrm{true}} = 12 / 10 = \mathbf{1.20} > 1$（$\mathrm{RTFx} = 0.8333\times$），**无法实时**。
2. **虚假窗长口径**：误除 $T_{\mathrm{win}} = 25\ \mathrm{ms}$ 得 $\mathrm{RTF}_{\mathrm{fake}} = 12 / 25 = \mathbf{0.48} < 1$，造成超过 $2\times$ 实时的错觉。
3. **误差倍率与队列积压公式**：错用窗长系统性低估负载达重叠比 $T_{\mathrm{win}} / T_{\mathrm{hop}}$；持续推流 $D$ 秒后累计不可消除的延迟积压 $\Delta_{\mathrm{q}}(D)$ 为：

$$\frac{\mathrm{RTF}_{\mathrm{true}}}{\mathrm{RTF}_{\mathrm{fake}}} = \frac{T_{\mathrm{win}}}{T_{\mathrm{hop}}}, \qquad
\Delta_{\mathrm{q}}(D) = D \cdot \max\!\left(0,\; \mathrm{RTF}_{\mathrm{true}} - 1\right). \tag{1-10}$$

退化极限自检：无窗重叠（$T_{\mathrm{win}} = T_{\mathrm{hop}}$）时两种口径重合；存在重叠时（本例 $25 / 10 = 2.5\times$）必致严重误判。推流 60 秒后，本例队列将真实积压 $60 \times 0.20 = \mathbf{12.0\ \mathrm{s}}$ 滞后。

同理，还须区分 **`streaming`（流式分块）** 与 **`strictly causal`（严格因果）**。若流式模块输出当前步前需依赖未来 $N_{\mathrm{look}} \ge 0$ 个帧移，则算法延迟与首包延迟（TTFA）下界满足：

$$L_{\mathrm{alg}} = (1 + N_{\mathrm{look}})\, T_{\mathrm{hop}}, \qquad
L_{\mathrm{TTFA}} = L_{\mathrm{alg}} + T_{\mathrm{proc}} + L_{\mathrm{net}}. \tag{1-11}$$

仅当 $N_{\mathrm{look}} = 0$ 时才算严格因果，只需攒齐当前 1 个帧移即可启动计算。以 $T_{\mathrm{hop}} = 80\ \mathrm{ms}$、$T_{\mathrm{proc}} = 35\ \mathrm{ms}$、$L_{\mathrm{net}} = 60\ \mathrm{ms}$ 为例（`E01-09`），严格因果模块总 TTFA 为 $80 + 35 + 60 = \mathbf{175\ \mathrm{ms}}$。

若换作同样标榜“流式”、但需要 3 帧前瞻的模块，仅前瞻等待就凭空多出 $3 \times 80 = 240\ \mathrm{ms}$，总 TTFA 升至 **$415\ \mathrm{ms}$**。

> **失效边界**：任何仅报 $\mathrm{RTF} < 1$ 而未同步注明帧移口径、前瞻帧数 $N_{\mathrm{look}}$、硬件型号与并发路数的实时性声明，均不具备工程可复现性。

<a name="sec-1-4-2"></a>

### 1.4.2 人类 200 ms 对话停顿与机器 V2V 延迟瀑布

Stivers 等人（2009）跨十种语系的实证研究显示，人类自然对话的典型轮次停顿集中在约 **$200\ \mathrm{ms}$**。Levinson（2016）进一步指出，人脑启动组织一个词的发声本身需超过 $600\ \mathrm{ms}$，因此人类之所以能接得这么快，靠的是边听边预测话轮终点并提前构思。

反观范式 A 级联管线，各模块被迫串行等待，端到端语音到语音延迟（V2V）等于关键路径五阶段之和：

$$L_{\mathrm{V2V}}^{\mathrm{casc}} = L_{\mathrm{VAD/EOT}} + L_{\mathrm{ASR}} + L_{\mathrm{LLM}} + L_{\mathrm{TTS}} + L_{\mathrm{net}}. \tag{1-12}$$

代入入门前哨与 `E01-10` 基准参数核验：

- **常规级联管线**：$300 + 200 + 350 + 220 + 80 = \mathbf{1{,}150\ \mathrm{ms}}$，超出人类 200 ms 节拍整整 **$950\ \mathrm{ms}$**。若在噪声环境将静音端点阈值拉长至 $650\ \mathrm{ms}$，总延迟飙至 **$1{,}500\ \mathrm{ms}$**，仅端点等待便占去 $43.33\%$。
- **原生全双工系统**：按 80 ms 因果编解码帧同步推进：$80 + 100 + 60 + 80 = \mathbf{320\ \mathrm{ms}}$，较级联提速 **$3.59\times$**，距人类 200 ms 停顿仅差 $120\ \mathrm{ms}$。读者可在离线 [浏览器实验室 4：全双工打断与 V2V 延迟瀑布](../assets/readme/lab/lab04_duplex_latency_bargein.html) 中直观试听两者体感差距。

<a name="sec-1-4-3"></a>

### 1.4.3 数据处理不等式玩具证明：为何 0% 词错率仍会丢掉语气？

**信息论直觉**：语音同时承载字面词与韵律线索；只要前端把语音压成纯文本，被丢弃的声学信息无论下游语言模型多强都再也无法复原，这就是**数据处理不等式（DPI）**。

构造极小二元玩具例（`E01-11`）：设真实意图 $Y \in \{0, 1\}$ 由字面词极性 $W \in \{0, 1\}$ 与独立反讽韵律 $S \in \{0, 1\}$ 通过异或决定，即 $Y = W \oplus S$，并取 $P(W = 1) = 0.5$、反讽概率 $P(S = 1) = p_{\mathrm{irony}} = 0.25$。

设完整语音观测为 $X = (W, A)$，声学信道 $A$ 以错误率 $\epsilon_a$ 反映 $S$；级联转写 $\hat{W}$ 以词错率 $\epsilon_w$ 反映 $W$ 并彻底丢弃 $A$。因 $Y \to X \to \hat{W}$ 构成串联处理链，离散互信息满足：

$$H(Y) = -\sum_{y} P(y)\log_2 P(y), \qquad
I(Y; \hat{W}) = H(Y) - H(Y \mid \hat{W}) \le I(Y; X). \tag{1-13}$$

**无跳步手算（理想无噪 $\epsilon_a = 0, \epsilon_w = 0$）**：

1. $P(Y = 1) = 0.5 \times 0.75 + 0.5 \times 0.25 = 0.5$，故意图总熵 $H(Y) = 1.0000\ \mathrm{bit}$。
2. 观测完整语音 $X = (W, S)$ 时 $Y = W \oplus S$ 完全确定，$H(Y \mid X) = 0$，故 $I(Y; X) = \mathbf{1.0000\ \mathrm{bit}}$，贝叶斯准确率 $100\%$。
3. 经 0% WER 纯文本瓶颈仅见 $\hat{W} = W$ 时，无论 $\hat{W}$ 取 0 或 1，真实意图都有 0.25 概率翻转，故 $H(Y \mid \hat{W}) = -(0.25\log_2 0.25 + 0.75\log_2 0.75) \approx \mathbf{0.811278\ \mathrm{bit}}$。
4. 于是 $I(Y; \hat{W}) = 1 - 0.811278 = \mathbf{0.188722\ \mathrm{bit}}$：即便转写零错误，纯文本窄门仍永久蒸发了 **$81.13\%$** 的意图信息，下游纯文本模型准确率封顶 $75\%$。

**退化极限与噪声自检**：无反讽时 $p_{\mathrm{irony}} = 0$，纯文本保留全部 $1.0\ \mathrm{bit}$，对应纯粹字面问答中级联无损的情形；当 $p_{\mathrm{irony}} = 0.5$ 时 $I(Y; \hat{W}) = \mathbf{0\ \mathrm{bit}}$，纯文本彻底失效。

在现实噪声 $\epsilon_a = 0.10, \epsilon_w = 0.05$ 且 $p_{\mathrm{irony}} = 0.25$ 下，完整语音仍保留 $0.6010\ \mathrm{bit}$，显著高于纯文本的 $0.1515\ \mathrm{bit}$，不等式 $I(Y; \hat{W}) \le I(Y; X)$ 全域成立。

<a name="sec-1-4-4"></a>

### 1.4.4 “语音税”现象：为什么听清了字却变笨了？

既然原生语音模型绕过了文本窄门又显著降了延迟，为何大量严肃任务仍偏爱级联管线？核心障碍正是 2024～2026 年被系统揭示的**“语音税”（Voice Tax）**：同一道推理题，用清晰口语输入原生语音模型的得分常大幅低于等价文本输入，即使模型内部识别准确率近乎完美。

设等价文本得分为 $A_{\mathrm{text}}$、语音原生得分为 $A_{\mathrm{voice}}$（百分制），定义绝对跌幅与相对语音税：

$$\Delta_{\mathrm{tax}} = A_{\mathrm{text}} - A_{\mathrm{voice}}, \qquad
\eta_{\mathrm{tax}} = \frac{A_{\mathrm{text}} - A_{\mathrm{voice}}}{A_{\mathrm{text}}}. \tag{1-14}$$

四项一手研究共同勾勒出语音税的实证幅度与内部机理：

1. **实证悬崖（VERA，`arXiv:2509.26542`）**：跨 2,931 条语音原生推理任务，竞赛数学项的文本前沿模型达 **$74.8\%$**，对应语音原生模型骤降至 **$6.1\%$**——绝对跌幅 $\Delta_{\mathrm{tax}} = \mathbf{68.7}$ 个百分点，智力保留率仅 **$8.16\%$**，相对语音税达 **$91.84\%$**；同时快速流式模型普遍卡在约 **$10\%$** 的低延迟平台期。
2. **跨阶段量化（S2SBench，`arXiv:2505.14438`）**：利用成对困惑度差值 $\Delta\mathrm{PPL}$ 量化语音与等价文本的知识退化，刻画多阶段微调的遗忘代价。
3. **方向对齐但幅值分叉（`arXiv:2510.12116`）**：探针证明问题不在前端“没听清”，而在中后层 Transformer——语音与文本隐状态虽在余弦方向接近，欧氏范数幅值却在深层显著偏离。
4. **几何对齐不等价于功能等价（Hsu 等人，`arXiv:2603.01502`）**：即便跨模态表征在中心核对齐（CKA）上高度一致，末层输出逻辑值的答案间隔仍会坍缩，决策边界并不等价。

图 1-5 将数据处理不等式的纯文本信息损失与 VERA 语音税断崖并置对照：

![图1-5 语音税跨模态智力落差、低延迟平台与信息瓶颈对照](../figures/fig08_ch01_voice_tax_gap.png)

读图 1-5 时留意左右镜像张力：全靠纯文本中转会在反讽和副语言上遭遇 81.13% 的硬信息蒸发，而直接端到端语音推理又会在复杂逻辑上遭遇 68.7 个百分点的语音税。

工程界据此演化出四条核心缓解路线：Thinker–Talker 解耦或冻结主干（Qwen3-Omni、Freeze-Omni），内心独白与文本交错脚手架（Moshi、GLM-4-Voice），表征与行为联合强化学习——如 TARS（`arXiv:2601.05543`）、R1-AQA 与 Audio-Reasoner（见第 7、11 章），以及快慢双速异步思考（快通道先自然应答、慢通道后台推理，见第 10 章）。

> **失效边界**：语音税主要暴露于多步符号计算与严格约束推理；在情感共鸣、声学环境感知与日常口语闲聊场景中，原生语音模型在自然度与副语言理解上反而显著优于纯文本级联。基准分完整八要素口径与四条音频评测红线统一归口第 13 章。

---

<a name="sec-1-5"></a>

## 1.5 本章小结、选型直觉与 12 道练习（E01-01 ～ E01-12）

<a name="sec-1-5-1"></a>

### 1.5.1 核心要点回顾与初步选型直觉

全章凝练为四个可检验的定量锚点：第一，以模态域（式 1-1）与 L0～L3 控制层级划清 ALM、SLM、SDM、OLM 与 Voice Agent；第二，24 kHz PCM 相对 4 tok/s 口语高出 6,000 倍，压低帧率至 12.5 Hz 且避免多码本展平是遏制 $O(N^2)$ 算力与 KV 缓存爆炸的关键；第三，范式 A～F 各有不可兼得的延迟、保真与智力边界；第四，`RTF` 必按帧移 $T_{\mathrm{hop}}$ 归一化并区分前瞻帧数，且架构设计须直面数据处理不等式与语音税的双重夹击。

在进入第 13 章完整选型树前，可先按下表建立直觉映射：

| 典型业务场景 | 首选架构范式 | 核心工程依据 | 可证伪上线门槛 |
|---|---|---|---|
| **金融/医疗高合规问答与复杂工具链** | 范式 A（级联）或范式 E（冻结主干） | 零语音税、完整文本审计日志、热替换前沿模型 | 较文本跌幅 $< 2$ 百分点，中间文本全留痕 |
| **长录音质检与多事件音频检索** | 范式 B（连续编码器 + 适配器） | 无量化损保留环境声与音乐，12.5 Hz 适配长文 | 10 分钟输入 $\le 7{,}500$ 步，不依赖先转文字 |
| **低延迟拟人闲聊与同声插话陪伴** | 范式 D（时间-深度全双工 L2） | 160～250 ms 响应逼近人类 200 ms 节拍 | 实测 V2V $\le 350\ \mathrm{ms}$，回馈词不误打断 |
| **端侧实时看图听音多模态助手** | 范式 E（端侧 Thinker–Talker TDM） | 音画文同步，解耦保智力，内存预算可控 | 帧移口径 $\mathrm{RTF} \le 0.8$，音画双工不掉帧 |
| **播客级高保真合成与局部音频编辑** | 范式 F（连续潜块 / 离散扩散） | 免除低码率失真，双向视野支持无缝改词 | 接缝无咔哒伪影，原说话人音色韵律一致 |

<a name="sec-1-5-2"></a>

### 1.5.2 12 道零 GPU 练习与完整详解（E01-01 ～ E01-12）

全部 12 道练习均先手算再与下列确定性命令交叉核验：

```bash
.venv/bin/python -m codes.chapters.ch01.chapter01_experiments
```

---

**练习 E01-01（五类模型边界判定）**  
判定五类系统归属：（a）环境声+文本进，离线文本出；（b）纯口语波形进，离线口语出；（c）双向连续口语流，单模型按固定帧步长同步追踪双轨并输出文本与语音；（d）文本、音频、图像、视频四模态进，同步文本与语音出，配 L1 双工头；（e）双向语音加 L0 外部 VAD 与航班改签 API 回调。

> **参考解答**：依式（1-1）与 L0～L3 层级：（a）含广义音频 $\mathcal{A}$、离线出文本，属 **ALM**；（b）纯口语域 $\mathcal{S} \to \mathcal{S}$ 离线建模，属 **SLM**；（c）词元级同步双流口语交互，属 **SDM（全双工 L2）**；（d）四模态含视觉与音频且双模态输出，属 **OLM**；（e）闭环连接外部工具 $\mathcal{U}_{\mathrm{tool}}$，属系统级 **Voice Agent**。与 `E01-01` 输出一致。

---

**练习 E01-02（模态速率阶梯手算：60 秒与 10 分钟）**  
以自然口语 4 tok/s 为基准，计算 60 s 与 600 s 音频在 24 kHz PCM、100 Hz Log-Mel、50 Hz SSL、75 Hz×8 展平 EnCodec、12.5 Hz×8 Mimi（时间步与展平）及文本下的单元总数，并求相对文本倍率。

> **参考解答**：由式（1-2）：60 秒依次为 PCM `1,440,000`、Log-Mel `6,000`、SSL `3,000`、展平 EnCodec `36,000`、Mimi 时间步 `750`（展平 `6,000`）、文本 `240`；600 秒各项严格乘 10，依次为 `14,400,000`、`60,000`、`30,000`、`360,000`、`7,500`（展平 `60,000`）与 `2,400`。相对 4 tok/s 倍率：PCM 为 $6{,}000.0\times$，展平 EnCodec 为 $150.0\times$，Mimi 时间步为 $3.125\times$。

---

**练习 E01-03（1 分钟 / 10 分钟 / 1 小时多码本展开与 128k 临界时长）**  
计算 EnCodec（75 Hz, $Q = 8$）展平与延迟排布，及 Mimi（12.5 Hz, $Q = 8$）展平与时间步排布在 60 s、600 s、3,600 s 下的序列长度，并求 128k（$131{,}072$）上限可容纳的最长分钟数。

> **参考解答**：由式（1-2）与式（1-3）：EnCodec 展平为 `[36000, 360000, 2160000]`，延迟（$75D+7$）为 `[4507, 45007, 270007]`；Mimi 展平为 `[6000, 60000, 360000]`，时间步为 `[750, 7500, 45000]`。128k 上限最长时长：展平 EnCodec 为 $131{,}072 / 600 / 60 \approx \mathbf{3.6409}$ 分钟；时间步 Mimi 为 $131{,}072 / 12.5 / 60 \approx \mathbf{174.7627}$ 分钟。

---

**练习 E01-04（二次自注意力计算量与帧率平方缩减）**  
取 10 分钟音频与 $d_{\mathrm{model}} = 4{,}096$，计算 100 Hz、50 Hz、12.5 Hz 与 4 tok/s 的注意力配对数 $N^2$、单层 $4 N^2 d_{\mathrm{model}}$（GFLOPs）及平方缩减倍率。

> **参考解答**：100 Hz（$N = 60{,}000$）配对 $3.6 \times 10^9$，单层 $58{,}982.4\ \mathrm{GFLOPs}$；12.5 Hz（$N = 7{,}500$）配对 $5.625 \times 10^7$，单层 $921.6\ \mathrm{GFLOPs}$；4 tok/s 配对 $5.76 \times 10^6$。依式（1-6），100 Hz 降至 50 Hz、12.5 Hz、4 tok/s 分别缩小 $\mathbf{4.0\times}$、$\mathbf{64.0\times}$ 与 $\mathbf{625.0\times}$。

---

**练习 E01-05（编解码器码率公式与 PCM 压缩比）**  
用式（1-4）与式（1-5）手算 GLM-4-Voice、Single-Codec、NeuCodec、Mimi、EnCodec 及 Step-Audio 双流的码率（bps），以及 Mimi 对 24 kHz PCM、GLM-4-Voice 对 16 kHz PCM 的压缩比。

> **参考解答**：GLM-4-Voice：$12.5 \times 14 = \mathbf{175.0\ \mathrm{bps}}$，相对 16 kHz PCM（256 kbps）压缩 $\mathbf{1{,}462.86\times}$；Single-Codec：$23.4375 \times 13 = \mathbf{304.6875\ \mathrm{bps}}$；NeuCodec：$50 \times 16 = \mathbf{800.0\ \mathrm{bps}}$；Mimi：$12.5 \times 8 \times 11 = \mathbf{1{,}100.0\ \mathrm{bps}}$，相对 24 kHz PCM（384 kbps）压缩 $\mathbf{349.09\times}$；EnCodec：$75 \times 8 \times 10 = \mathbf{6{,}000.0\ \mathrm{bps}}$；Step-Audio：$16.7 \times 10 + 25 \times 12 = \mathbf{467.0\ \mathrm{bps}}$。

---

**练习 E01-06（长上下文 KV 缓存显存预算）**  
取 GQA 主干参数 $L = 32, H_{\mathrm{kv}} = 8, d_h = 128, B = 1, b_{\mathrm{elem}} = 2\ \mathrm{B}$，按二进制单位求单词元 KV 占用、10 分钟音频在四种速率与 1 小时 12.5 Hz 的显存，以及 24 GiB 纯 KV 预算在 12.5 Hz 与 600 tok/s 下的最长分钟数。

> **参考解答**：由式（1-7）得单词元 $\mathbf{128.0\ \mathrm{KiB}}$。10 分钟显存：4 tok/s 占 $\mathbf{300.0\ \mathrm{MiB}}$，12.5 Hz 占 $\mathbf{937.5\ \mathrm{MiB}}$，50 Hz 占 $\mathbf{3.6621\ \mathrm{GiB}}$，600 tok/s 占 $\mathbf{43.9453\ \mathrm{GiB}}$；1 小时 12.5 Hz 占 $\mathbf{5.4932\ \mathrm{GiB}}$。24 GiB 可放 $196{,}608$ 词元：12.5 Hz 撑 $\mathbf{262.14}$ 分钟，600 tok/s 仅撑 $\mathbf{5.46}$ 分钟。

---

**练习 E01-07（六大范式 10 分钟步数与首包延迟对照）**  
对比 10 分钟音频进入范式 A（4 tok/s）与范式 B～F（12.5 Hz）的主干步数及典型 TTFA 区间，指出最易进入 250 ms 以内的两类范式。

> **参考解答**：范式 A 入模仅 $2{,}400$ 步但 TTFA 为 700～1,500 ms；范式 B～F 在 12.5 Hz 下均为 $7{,}500$ 步，范式 B 无语音输出，范式 C 为 300～800 ms，范式 F 为 150～1,000 ms。最稳定进入 250 ms 以内的是**范式 D**（160～250 ms）与**范式 E**（210～250 ms）。

---

**练习 E01-08（帧移归一化 RTF 与窗长陷阱）**  
给定 $T_{\mathrm{win}} = 25\ \mathrm{ms}$、$T_{\mathrm{hop}} = 10\ \mathrm{ms}$、$T_{\mathrm{proc}} = 12\ \mathrm{ms}$，计算帧移真实 `RTF`/`RTFx`、误用窗长的虚假 `RTF`、低估倍数与推流 60 秒后的队列积压。

> **参考解答**：由式（1-9）与式（1-10）：真实 $\mathrm{RTF}_{\mathrm{true}} = 12 / 10 = \mathbf{1.20} > 1$（$\mathrm{RTFx} = \mathbf{0.8333\times}$，不可实时）；虚假窗长 $\mathrm{RTF}_{\mathrm{fake}} = 12 / 25 = \mathbf{0.48}$，低估 $25 / 10 = \mathbf{2.5\times}$；60 秒后真实队列积压 $60 \times 0.20 = \mathbf{12.0\ \mathrm{s}}$。

---

**练习 E01-09（严格因果 vs. 3 帧前瞻的 TTFA 核算）**  
帧移 $T_{\mathrm{hop}} = 80\ \mathrm{ms}$、计算 $T_{\mathrm{proc}} = 35\ \mathrm{ms}$、网络 $L_{\mathrm{net}} = 60\ \mathrm{ms}$。对比严格因果（$N_{\mathrm{look}} = 0$）与 3 帧前瞻（$N_{\mathrm{look}} = 3$）的算法延迟与总 TTFA。

> **参考解答**：由式（1-11）：严格因果算法延迟 $\mathbf{80.0\ \mathrm{ms}}$、总 TTFA $\mathbf{175.0\ \mathrm{ms}}$；3 帧前瞻算法延迟 $4 \times 80 = \mathbf{320.0\ \mathrm{ms}}$、总 TTFA $\mathbf{415.0\ \mathrm{ms}}$，仅前瞻即多耗 $\mathbf{240.0\ \mathrm{ms}}$。

---

**练习 E01-10（级联 vs. 原生全双工 V2V 延迟及端点敏感度）**  
级联五段为 300、200、350、220、80 ms，原生全双工四段为 80、100、60、80 ms。求总延迟、加速比、超人类 200 ms 停顿余量，以及级联 VAD/EOT 增至 650 ms 时的总延迟与占比。

> **参考解答**：由式（1-12）：级联总计 $\mathbf{1{,}150.0\ \mathrm{ms}}$（超人类 $\mathbf{950.0\ \mathrm{ms}}$），原生全双工 $\mathbf{320.0\ \mathrm{ms}}$（超人类 $\mathbf{120.0\ \mathrm{ms}}$），提速 $\mathbf{3.5938\times}$。当 VAD/EOT 增至 650 ms，级联升至 $\mathbf{1{,}500.0\ \mathrm{ms}}$，端点等待独占 $650 / 1{,}500 \approx \mathbf{43.33\%}$。

---

**练习 E01-11（数据处理不等式玩具实验：纯文本信息损失）**  
在 $Y = W \oplus S$、$P(W = 1) = 0.5$ 模型中核验：（a）$p_{\mathrm{irony}} = 0.25$ 无噪 0% WER 下的 $I(Y; X)$、$I(Y; \hat{W})$ 与损失率；（b）$p_{\mathrm{irony}} = 0.50$ 时的 $I(Y; \hat{W})$；（c）$\epsilon_a = 0.10, \epsilon_w = 0.05$ 时是否仍满足 $I(Y; \hat{W}) \le I(Y; X)$。

> **参考解答**：由式（1-13）：（a）$I(Y; X) = \mathbf{1.000000\ \mathrm{bit}}$，$I(Y; \hat{W}) = 1 - H_2(0.25) \approx \mathbf{0.188722\ \mathrm{bit}}$，损失 $\mathbf{81.13\%}$；（b）$p_{\mathrm{irony}} = 0.50$ 时 $I(Y; \hat{W}) = \mathbf{0.000000\ \mathrm{bit}}$；（c）噪声下 $\hat{W}$ 翻转率为 $0.275$，故 $I(Y; \hat{W}) = 1 - H_2(0.275) \approx \mathbf{0.151452\ \mathrm{bit}}$，而完整语音保留 $\mathbf{0.601017\ \mathrm{bit}}$，数据处理不等式全域成立。

---

**练习 E01-12（“语音税”定量刻画与业务范式选型）**  
基于 VERA（`arXiv:2509.26542`）竞赛数学实测（文本 74.8% vs. 语音原生 6.1%，低延迟平台约 10.0%），计算绝对跌幅、智力保留率与相对语音税，并为银行合规问答、超低延迟情感陪伴、端侧实时看图听音助手给出范式推荐。

> **参考解答**：由式（1-14）：绝对跌幅 $\mathbf{68.7}$ 百分点，保留率 $\mathbf{8.16\%}$，相对语音税 $\mathbf{91.84\%}$；相对 10.0% 平台绝对跌幅仍达 $\mathbf{64.8}$ 百分点。选型：银行合规问答选**范式 A 或冻结主干范式 E**；超低延迟情感陪伴选**范式 D（Moshi 类全双工）**；端侧实时音视频助手选**范式 E（MiniCPM-o 4.5 类端侧时分复用）**。

---

## 参考文献与延伸阅读

1. **Arora, S., Chang, K.-W., Chien, C.-M., et al.** (2025). *On The Landscape of Spoken Language Models: A Comprehensive Survey*. `arXiv:2504.08528`.
2. **Cui, W., Yu, D., Jiao, X., et al.** (2024). *Recent Advances in Speech Language Models: A Survey*. `arXiv:2410.03751`.
3. **Ji, S., Zhao, Z., et al.** (2024). *WavChat: A Survey of Spoken Dialogue Models*. `arXiv:2411.13577`.
4. **Jiang, S., Liang, J., Wang, J., et al.** (2024). *From Specific-MLLMs to Omni-MLLMs: A Survey on MLLMs Aligned with Multi-modalities*. `arXiv:2412.11694`.
5. **Su, Y., Bai, J., Xu, K., et al.** (2025). *Audio-Language Models for Audio-Centric Tasks: A Systematic Survey*. `arXiv:2501.15177`.
6. **Chen, Y., & Yu, H.** (2025). *From Turn-Taking to Synchronous Dialogue: A Survey of Full-Duplex Spoken Language Models*. `arXiv:2509.14515`.
7. **Luo, K., Zhou, Z., Wang, L., et al.** (2026). *A Survey of Large Audio Language Models: Generalization, Trustworthiness, and Outlook*. `arXiv:2605.20266`.
8. **Lu, J., et al.** (2026). *A Survey of Full-Duplex Spoken Dialogue Systems: Architectural Hierarchy, Interaction Ontology, and Decision State Machine*. `arXiv:2606.19453`.
9. **Negi, S., Rawat, A., & Jain, R.** (2026). *Evaluating Real-Time Voice Agents: A Survey from Component Quality to Grounded Outcomes*. `arXiv:2609.30798`.
10. **Défossez, A., Mazaré, L., Orsini, M., et al.** (2024). *Moshi: a speech-text foundation model for real-time dialogue*. `arXiv:2410.00037`.
11. **Zeng, A., Du, Z., Liu, M., et al.** (2024). *GLM-4-Voice: Towards Intelligent and Human-Like End-to-End Spoken Chatbot*. `arXiv:2412.02612`.
12. **Veluri, B., et al.** (2024). *Beyond Turn-Based Interfaces: Synchronous LLMs as Full-Duplex Dialogue Agents (SyncLLM)*. `arXiv:2409.15594`.
13. **Huang, A., et al. (StepFun)** (2025). *Step-Audio: Unified Understanding and Generation in Intelligent Speech Interaction*. `arXiv:2502.11946`.
14. **Xu, J., et al. (Alibaba Qwen)** (2025). *Qwen3-Omni Technical Report*. `arXiv:2509.17765`; **Qwen3.5-Omni** (2026), `arXiv:2604.15804`.
15. **OpenBMB / ModelBest** (2026). *MiniCPM-o 4.5 Technical Report*. `arXiv:2604.27393`.
16. **VERA Team** (2025). *VERA: Voice-Native Reasoning Benchmark*. `arXiv:2509.26542`.
17. **Fang, Q., et al.** (2025). *S2SBench: Quantifying Intelligence Degradation in Speech-to-Speech Models*. `arXiv:2505.14438`.
18. **Mechanistic Modality Gap Studies**: *Direction vs. Magnitude Divergence in Speech-Text Representations* (`arXiv:2510.12116`); **Hsu et al.** (2026), *Geometric Alignment Without Functional Equivalence* (`arXiv:2603.01502`); **Wang et al.** (2026), *TARS* (`arXiv:2601.05543`).
19. **Stivers, T., Enfield, N. J., Brown, P., et al.** (2009). *Universals and cultural variation in turn-taking in conversation*. PNAS, 106(26), 10587–10592; **Levinson, S. C.** (2016). *Turn-taking in human communication*. Trends in Cognitive Sciences, 20(1), 6–14.
