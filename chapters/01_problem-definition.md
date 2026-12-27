# 第 1 章 · 从波形到全模态智能：速率失配、级联瓶颈与六大范式

🌐 **简体中文** ｜ [English](../chapters_en/01_problem-definition.md)

> **阅读节奏**：精读 35 分钟 · 试听 3 分钟 · 微玩具 10 分钟
>
> **LLM 工程师快速差分通道（Skip-to-Audio-Delta）**：如果你已熟悉文本大模型的自注意力复杂度与 KV Cache 公式，可快速扫过 §1.2.3 的常规推导，重点阅读 **6,000× 速率鸿沟（§1.2）、范式 A–F 演化因果链（§1.3）、帧移归一化 RTF 窗长陷阱（§1.4.1）与 68.7 pp 语音税（§1.4.4）**，约 15 分钟即可建立全模态系统直觉。

先听两段一字不差的中文录音。两段话说的都是完全相同的 8 个汉字——**“行啊，那你可真棒！”**——哪怕把它们送进全球最强的语音识别模型，转写出来的文字也分毫不差（**`0%` 字错率**），但只要你戴上耳机听一秒，就能立刻辨出截然相反的真实意图：

> **听觉对照**（点击播放前请先调低音量；两段采用相同说话人与共享增益导出）：
>
> - **真诚赞许（`1.22 s`，中位基频 `303 Hz`，明快上扬）**：[sarcasm_zh_sincere.wav](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav)
> - **叹气反讽（`3.14 s`，中位基频 `139 Hz`，先叹气后拉长停顿）**：[sarcasm_zh_ironic.wav](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav)

这就是全书要回答的根本矛盾：**在 `25%` 反讽率的日常对话里，把声音压成零错字纯文本那一刻，就已经永久蒸发了 `81.13%` 的意图信息**（[§1.4.3](#sec-1-4-3) 会用几行小学加减与对数算清这笔账）；可一旦撤掉文字转写、让大模型直接听波形，每秒几万个采样点又会立刻把上下文窗口和显存撑爆，甚至让原本擅长逻辑推理的大模型“一开口就变笨”。

本章仅需[第 0 章关卡 1A（§0.1）](00_math-foundations.md#sec-0-1)的实数运算与离散信息熵即可通读，带你建立四块全书骨架：划清五类核心系统与全双工 L0～L3 的边界；算清速率鸿沟与 KV 显存账本；顺着这句反讽语音的痛点因果推演六大架构范式（范式 A～F）；再用帧移归一化 `RTF`、端到端 `V2V` 延迟瀑布、数据处理不等式与“语音税”拆透实时语音对话的三难张力。全部算例均由纯 NumPy 核 [`rate_mismatch.py`](../codes/chapters/ch01/core/rate_mismatch.py) 离线复现。

---

<a name="sec-1-1"></a>

## 1.1 五类核心系统的严格边界（ALM、SLM、SDM、OLM 与 Voice Agent）

论文和产品稿常把音频模型、语音模型、对话模型、全模态模型与语音智能体混为一谈。还是回到刚才那句带着叹气反讽的语音——假设你在嘈杂咖啡馆里说完“行啊，那你可真棒！”，紧接着补了一句“顺便帮我把明早去上海的航班改晚两小时”。在 `16 kHz` 采样率下，这段 3 秒声波是 **`48,000` 个连续采样点**，同时裹着四层信息：

| 信息层次 | 3 秒反讽语音中的载体 | 近似信息率 | 纯文字转写能否保留？ |
|---|---|---|---|
| **① 字面词义** | “行啊……把明早去上海的航班改晚两小时” | 约 `40 bps` | 能保留（`12–25` 个汉字） |
| **② 声调与韵律** | 拖长的重音、压低到 `139 Hz` 的反讽语调 | 约 `50–100 bps` | **丢失**（字面像夸奖，实为吐槽） |
| **③ 说话人副语言** | 开头叹气、音色情绪与 `360 ms` 停顿节奏 | 约 `100–300 bps` | **丢失**（听不出谁在说、急不急） |
| **④ 声学环境线索** | 咖啡馆人声、杯碟声或身后登机广播 | 数百至数千 `bps` | **完全丢失**（识别器直接过滤） |

不同应用需要读取的层数不同、交互节奏不同（离线问答、边听边插话，或调接口改签），业界据此分化出五类边界清晰的系统。

<a name="sec-1-1-1"></a>

### 1.1.1 模态域契约与五类系统区分

拿咖啡馆那句话一句话分清五类角色：**听懂语音加杯碟环境声、写文字答复**的是 **ALM**；**专攻人类口语、绕开文字直接听说**的是 **SLM**；**边听你说话边能插话接话**的是 **SDM**；**顺带接上摄像头看画面、同步听说**的是 **OLM**；而**听懂你想改签后还能调用外部航空接口帮你改完票**的整套工程应用，才是 **Voice Agent**。

用简洁的集合记号把输入输出契约写实：记文本序列为 $\mathcal{T}$、人类口语波形为 $\mathcal{S}$、广义声学波形为 $\mathcal{A} = \mathcal{S} \cup \mathcal{M} \cup \mathcal{E}$（口语加音乐 $\mathcal{M}$ 与环境声 $\mathcal{E}$）、图像为 $\mathcal{I}$、视频流为 $\mathcal{V}$、外部工具动作为 $\mathcal{U}_{\mathrm{tool}}$（乘号 `×` 表示同时输入，并集 `∪` 表示任选或混合输入）：

- **音频语言模型（ALM / LALM）**：面向广义声学域 $\mathcal{A}$ 的理解（$\mathcal{A} \times \mathcal{T} \to \mathcal{T}$，如 Qwen2-Audio、Audio Flamingo 3，→ 见[第 7 章](07_audio-understanding-reasoning.md)）或生成模型（$\mathcal{A} \cup \mathcal{T} \to \mathcal{A} \cup \mathcal{T}$，如 AudioLM、MusicGen，→ 见[第 8 章](08_music-sfx-av-generation.md)）。声学覆盖宽于纯口语，理解型多为离线回合制。
- **语音语言模型（SLM / SpeechLM）**：聚焦人类口语分布 $\mathcal{S}$，绕开“先转写再合成”的显式纯文本中转。按 Arora 等人（`arXiv:2504.08528`）与 Cui 等人（`arXiv:2410.03751`）划分，含纯语音模型 $\mathcal{S} \to \mathcal{S}$（GSLM、TWIST）与语音-文本联合模型 $\mathcal{S} \cup \mathcal{T} \to \mathcal{S} \cup \mathcal{T}$（Spirit-LM、GLM-4-Voice，→ 见[第 6 章](06_multistream-omni-architectures.md)）。
- **口语对话模型（SDM）**：面向实时多轮交互，显式建模停顿、回馈词与打断。**半双工 SDM** 轮流听说（LLaMA-Omni）；**全双工 SDM** 在共享时钟上同步吞吐用户流 $\mathbf{x}^{(\mathrm{usr})}(t)$ 与系统流 $\mathbf{y}^{(\mathrm{sys})}(t)$（Moshi、PersonaPlex，→ 见[第 9 章](09_full-duplex-dialogue.md)）。
- **全模态语言模型（OLM / Omni-MLLM）**：单一统一架构原生接收至少三种模态（如 $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$）并原生输出至少两种模态（典型为流式文本与语音），开源代表如 Qwen3/3.5-Omni、MiniCPM-o 4.5（→ 见[第 6 章](06_multistream-omni-architectures.md)），闭源黑盒实时契约如 GPT-4o 与 Gemini Live（输入输出契约与部署调用基线见 [`HB-04 §1`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-1)）。
- **语音智能体（Voice Agent）**：系统级工程应用（Negi 等人，`arXiv:2609.30798`）。无论内核采用级联编排（LiveKit、Pipecat）还是原生语音接口，上线时都要按业务组合实时传输、回声消除、打断状态机、外部工具 $\mathcal{U}_{\mathrm{tool}}$ 与状态回滚（→ 见[第 10 章](10_voice-agent-engineering.md)）。

| 类别 | 输入模态域 | 输出模态域 | 交互模式 | 外部工具 $\mathcal{U}_{\mathrm{tool}}$ | 典型代表 |
|---|---|---|---|---|---|
| **ALM / LALM** | $\mathcal{A}$ + $\mathcal{T}$ | $\mathcal{T}$ 或 $\mathcal{A} \cup \mathcal{T}$ | 离线 / 回合制 | 可选 | SALMONN、Qwen2-Audio、Audio Flamingo 3 |
| **SLM / SpeechLM** | $\mathcal{S}$ + $\mathcal{T}$ | $\mathcal{S}$ + $\mathcal{T}$ | 离线 / 流式 | 可选 | GSLM、AudioLM、Spirit-LM、GLM-4-Voice |
| **SDM（半双工）** | $\mathcal{S}$ + $\mathcal{T}$ | $\mathcal{S}$ + $\mathcal{T}$ | 流式轮流听说 | 可选 | LLaMA-Omni、LLaMA-Omni 2 |
| **SDM（全双工）** | 连续 $\mathcal{S}^{(\mathrm{usr})}(t)$ | 连续 $\mathcal{S}^{(\mathrm{sys})}(t)$ + $\mathcal{T}$ | 同步双工 L0～L3 | 可选 | dGSLM、Moshi、Freeze-Omni、PersonaPlex |
| **OLM / Omni** | $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$ | $\mathcal{T} \cup \mathcal{S}$ 或含图像 | 回合制 / 全双工 | 原生或接口 | GPT-4o、Gemini Live、Qwen3/3.5-Omni、MiniCPM-o 4.5 |
| **Voice Agent** | 实时语音，可含视觉 | 语音，按需调工具 | 实时状态与任务闭环 | **按任务配置** | LiveKit/Pipecat、OpenAI/Gemini Live API |

<a name="sec-1-1-2"></a>

### 1.1.2 全双工 L0～L3 层级与包含关系

Lu 等人（`arXiv:2606.19453`）按“决定何时继续说、何时停嘴让权的状态机放在哪里”，把全双工口语对话分成 **L0～L3 四级**：

- **L0（外部模块控制）**：靠模型外部的语音活动检测（VAD）和编排脚本强行截断与播放（如 LiveKit/Pipecat 级联）。热插拔灵活，但纯声学阈值容易把轻声附和“嗯”误判成插话。
- **L1（隐状态旁路预测）**：主干每读完一小块语音算出内部特征向量，外挂一只轻量分类头盯着它判定续说还是让权（Freeze-Omni、MinMo）。
- **L2（token 级同步双流）**：单模型在固定帧时钟上同步追踪用户与系统双轨——既可以两条轨道并行前进（Moshi），也可以像高速切频道那样用**时分复用（TDM）**在单条时间线上交错排入两路短片（MiniCPM-o 4.5），原生学会附和保流与打断停嘴：

```text
TDM 单时间线交错槽:  [用户片 1 | 系统片 1 | 用户片 2 | 系统片 2 | 用户片 3 | 系统片 3]
```

- **L3（共享连续潜态）**：输入与输出音频因果共同更新连续潜状态，无离散切片边界；截至 2026-12-25 仍属前沿探索，尚无量产系统。此外，判断交互智能体是否真能持续感知环境变化，还要看动作执行后的多阶段跟踪能力（如 [DuplexWorld-Omni](https://arxiv.org/html/2612.14354v1) 将任务分阶段推进并混入干扰提示）。

![图93 五类模型概念边界与 L0～L3 全双工包含关系](../figures/fig93_concept_five_model_boundaries.png)

图 93 左半幅用并列递进卡片划清五类系统的能力边界：只出文本不调工具的属 ALM，直接续写语音流的属 SLM，播放时闭麦的最多属半双工 SDM，原生融通多模态的属 OLM/Omni，最外侧 Voice Agent 打包了工程传输、回声消除与工具闭环；右半幅展示了双工控制权如何从外部脚本（L0）一路下沉至同步双流（L2）乃至连续潜态（L3）。

---

<a name="sec-1-2"></a>

## 1.2 模态速率鸿沟、上下文爆炸与 KV 显存账本

为什么不能把麦克风录下的采样点直接送进语言模型？因为原始波形与口语文本的时间密度相差近四个数量级，经自注意力平方算力与 KV 缓存显存放大后，会瞬间击穿上下文窗口与单卡显存墙。

<a name="sec-1-2-1"></a>

### 1.2.1 速率鸿沟与多流排布：3 秒、60 秒与 10 分钟手算阶梯

把连续声波压成离散序列，最直接的记账方式就是看“每秒产出多少帧，每帧并行挂几层码本”。多层离散码本（$Q > 1$）像分层素描：第 1 层先定词义与大轮廓，第 2～8 层逐层补音色与细微质感。若把这 $Q$ 层首尾摊平排成一列送进主干，序列长度立刻放大 $Q$ 倍：

$$
\begin{aligned}
T_{\mathrm{aud}} &= \lfloor f_r D \rfloor, \\
N_{\mathrm{flat}} &= T_{\mathrm{aud}} \cdot Q = \lfloor f_r D \rfloor \cdot Q
\end{aligned}
\tag{1-1}
$$

其中 $D$ 是单声道音频时长（单位 `s`），$f_r$ 是当前表征的帧率（单位 `Hz`，区分于原始采样率 $f_s$），$Q$ 是每步并行的离散码本流数，$T_{\mathrm{aud}}$ 是占用的时间步数，$N_{\mathrm{flat}}$ 是把 $Q$ 条流首尾展平后的主干总 token 数。该式适用于固定帧率表征；静音跳过或变帧率压缩时，长度会随语速动态波动。

> **15 秒手算**：回到那段 **3 秒**反讽改签语音：`16 kHz` 波形占 `48,000` 点，`100 Hz` 梅尔谱缩到 `300` 帧，`12.5 Hz` 编解码只剩 `37` 步，而 `4 tok/s` 口语文本仅 `12` 个 token。拉长到 **10 分钟（600 秒）**通话：`4 tok/s` 文本仅 `2,400` 步，`24 kHz` 波形高达 `1,440 万` 点（**`6,000×`**），`75 Hz × 8` EnCodec 展平高达 `36 万` token（**`150×`**），而 `12.5 Hz` 单时间步仅 `7,500` 步（**`3.125×`**）。

为了不被多码本展平撑爆，多流模型改用**对角延迟排布**（相邻码本像轮唱一样各错开 1 步并行推进，开头仅多耗 $Q - 1$ 步预热，详解见[第 6 章 §6.1](06_multistream-omni-architectures.md#sec-6-1)）或**时间步并行**（步内用轻量深度子网一次解完 $Q$ 层），把主干步数锁回时间步量级：

$$
\begin{aligned}
N_{\mathrm{delay}} &= T_{\mathrm{aud}} + Q - 1, \\
N_{\mathrm{par}} &= T_{\mathrm{aud}}
\end{aligned}
\tag{1-2}
$$

其中 $T_{\mathrm{aud}}$ 是时间步数，$Q$ 是码本层数，$N_{\mathrm{delay}}$ 是对角延迟下的主干总步数，$N_{\mathrm{par}}$ 是时间步并行下的主干步数（当 $Q = 1$ 时与式 `1-1` 三式合一；注意时间步并行每步仍须付出深度子网的计算开销）。拿极简例子 $T_{\mathrm{aud}} = 4, Q = 3$ 排一遍，展平要 `12` 步，对角延迟只要 `4 + 3 - 1 = 6` 步：

```text
主干步号:    步1    步2    步3    步4    步5    步6
码本层 q=1: c1,1   c1,2   c1,3   c1,4    -      -
码本层 q=2:  -     c2,1   c2,2   c2,3   c2,4    -
码本层 q=3:  -      -     c3,1   c3,2   c3,3   c3,4
```

以 `128k` 上下文窗口（$128 \times 1{,}024 = 131{,}072$ 步）测续航：`75 Hz × 8` EnCodec 展平（`600 tok/s`）只能撑 **`3.6 分钟`**，改成对角延迟扩到 **`29.1 分钟`**；换成 `12.5 Hz × 8` Mimi 时间步并行，续航直接拉升 `48×` 到 **`174.8 分钟`（近 3 小时）**。下表汇总七档常见音频表征的长度对比：

| 音频表征层级 | 帧率 $f_r$（Hz） | 流数 $Q$ | 60 秒（步数 / 展平） | 10 分钟（步数 / 展平） | 展平相对文本倍率 |
|---|---:|---:|---:|---:|---:|
| **24 kHz 原始 PCM** | 24,000 | 1 | 1,440,000 / 1,440,000 | 14,400,000 / 14,400,000 | `6,000×` |
| **100 Hz Log-Mel** | 100 | 1 | 6,000 / 6,000 | 60,000 / 60,000 | `25×` |
| **50 Hz SSL 编码** | 50 | 1 | 3,000 / 3,000 | 30,000 / 30,000 | `12.5×` |
| **75 Hz × 8 EnCodec** | 75 | 8 | 4,500 / 36,000 | 45,000 / 360,000 | `150×` |
| **12.5 Hz × 8 Mimi** | 12.5 | 8 | 750 / 6,000 | 7,500 / 60,000 | `25×`（步数 `3.125×`） |
| **12.5 Hz × 1 单码本** | 12.5 | 1 | 750 / 750 | 7,500 / 7,500 | `3.125×` |
| **自然口语文本基线** | 4 | 1 | 240 / 240 | 2,400 / 2,400 | `1.0×` |

![图6 九级音频到文本速率阶梯与帧率-单帧延迟双曲线制约](../figures/fig06_ch01_rate_mismatch_ladder.png)

图 6 左栏的对数轴把 `6,000×` 速率悬崖摊在眼前，右栏则解释了为什么帧率不能无限往下压：物理攒帧延迟 $T_{\mathrm{frame}} = 1 / f_r$ 呈双曲线攀升，压到 `5 Hz` 光等 1 帧就要耗掉 `200 ms`（直接撞上人类自然对话停顿线），因此 **`12.5 Hz`**（单帧缓冲 `80 ms`、步数仅文本 `3.125×`）成为实时流式系统的黄金拐点。

<a name="sec-1-2-2"></a>

### 1.2.2 离散音频码率与相对 PCM 压缩比

衡量语音 Tokenizer 的压缩强度，要统一换算成每秒传输多少二进制比特——**十进制码率 $R$**（$1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$）与相对原始 PCM 的压缩倍数。给 $V_q$ 个候选码点分配定长编号需要 $\log_2 V_q$ 比特（如 $2{,}048 = 2^{11}$ 占 `11 bit`）：

$$
\begin{aligned}
R &= f_r \sum_{q=1}^{Q} \log_2 V_q \quad [\mathrm{bps}], \\
\rho_{\mathrm{comp}} &= \frac{f_s \cdot B_{\mathrm{bit}}}{R}
\end{aligned}
\tag{1-3}
$$

其中 $f_r$ 是帧率，$Q$ 是码本层数，$V_q$ 是第 $q$ 层词表大小，$f_s$ 与 $B_{\mathrm{bit}}$ 是原始 PCM 的采样率与位深，$R$ 是理论定长载荷码率（不含封装头与熵编码），$\rho_{\mathrm{comp}}$ 是相对原始 PCM 的压缩倍数。

> **15 秒手算（六款主流 Tokenizer 对照）**：
>
> - **GLM-4-Voice**（`arXiv:2412.02612`）：$12.5\ \mathrm{Hz} \times 1 \times 14\ \mathrm{bit} = \mathbf{175\ \mathrm{bps}}$，相对 `16 kHz / 16-bit` PCM（`256 kbps`）压缩 **`1,463×`**；
> - **Single-Codec**：$23.44\ \mathrm{Hz} \times 1 \times 13\ \mathrm{bit} \approx \mathbf{305\ \mathrm{bps}}$；
> - **Step-Audio 双流**（`arXiv:2502.11946`）：`16.7 Hz × 10 bit` 与 `25 Hz × 12 bit` 交错，合计 **`467 bps`**；
> - **NeuCodec**：`50 Hz` 单流 $V_1 = 65{,}536$（`16 bit`，8D FSQ 隐式格点，见[第 3 章](03_neural-codecs-tokenizers.md)）→ **`800 bps`**，压缩 **`320×`**；
> - **Mimi**（`arXiv:2410.00037`）：$12.5\ \mathrm{Hz} \times 8 \times 11\ \mathrm{bit} = \mathbf{1.1\ \mathrm{kbps}}$，相对 `24 kHz / 16-bit` PCM（`384 kbps`）压缩 **`349×`**；
> - **EnCodec 24 kHz**：$75\ \mathrm{Hz} \times 8 \times 10\ \mathrm{bit} = \mathbf{6.0\ \mathrm{kbps}}$，压缩 **`64×`**。

<a name="sec-1-2-3"></a>

### 1.2.3 二次注意力算力缩放与 KV 缓存显存账本

压低帧率会立刻改写两本最硬的硬件账：**计算账（自注意力 FLOPs）**和**显存账（KV 缓存占用）**。

全局稠密自注意力在长为 $N$ 的序列上做两两比对，每步点积和加权求和各耗 $2 N^2 d_{\mathrm{model}}$ 次浮点运算（1 次乘加计 `2 FLOPs`），单层合计 $4 N^2 d_{\mathrm{model}}$。因此把帧率从 $f_{r,1}$ 压到 $f_{r,2}$，注意力算力直接按平方缩小：

$$
\begin{aligned}
C_{\mathrm{attn}} &= 4 N^2 d_{\mathrm{model}}, \\
\frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})}
&= \frac{N_1^2}{N_2^2}
 = \left(\frac{f_{r,1} D}{f_{r,2} D}\right)^2
 = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2
\end{aligned}
\tag{1-4}
$$

其中 $N = f_r D$ 是进入注意力的序列步数，$d_{\mathrm{model}}$ 是主干隐藏维度（7B–8B 模型常取 `4,096`），$C_{\mathrm{attn}}$ 是单层稠密自注意力运算量（采用滑窗或混合线性注意力时复杂度可降为线性）。对 10 分钟音频（$d_{\mathrm{model}} = 4{,}096$），`100 Hz` 梅尔谱（`60,000` 帧）单层高达 `58,982 GFLOPs`；压到 `50 Hz` 缩小 **`4×`**，压到 `12.5 Hz`（`7,500` 步）缩小整整 **`64×`** 至 `922 GFLOPs`——也顺便退回到前馈网络（FFN）拐点 $N \sim 6 d_{\mathrm{model}} \approx 24{,}576$ 步以下，不再被二次项拖死。

再算**流式 KV 缓存显存**。把 32 层大模型想成一座 32 层档案楼：为了生成新步时不重算历史，每层都要为历史每一步存下一对定长便签——检索标签 **Key** 和内容载荷 **Value**。借助分组查询注意力（GQA，每 4 个查询头共享 1 组键值头，详见[第 0 章 §0.2.4](00_math-foundations.md#sec-0-2-4)），KV 缓存总字节数是七个维度的直接连乘：

$$
M_{\mathrm{KV}} = 2 L_{\mathrm{lyr}} B H_{\mathrm{kv}} N d_h b_{\mathrm{elem}} \quad [\mathrm{bytes}]
\tag{1-5}
$$

其中常数 `2` 表示 K 与 V 各存一份，$L_{\mathrm{lyr}}$ 是解码器层数，$B$ 是并发对话路数，$H_{\mathrm{kv}}$ 是每层实际存储的键值头数，$N$ 是累计上下文步数，$d_h$ 是单头维度，$b_{\mathrm{elem}}$ 是单精度字节数（FP16/BF16 取 `2 B`，INT8 取 `1 B`），$M_{\mathrm{KV}}$ 严格按二进制 `1,024` 进位换算为 `KiB / MiB / GiB`。

> **15 秒手算（牢记 `128 KiB/token` 黄金单价）**：取主流 7B–8B FP16 主干参数 $L_{\mathrm{lyr}} = 32, B = 1, H_{\mathrm{kv}} = 8, d_h = 128, b_{\mathrm{elem}} = 2\ \mathrm{B}$。
>
> - **单步单价**：$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128\ \mathrm{KiB/token}}$（恰好**每 8 步占 `1 MiB`**，心算极快）；
> - **10 分钟通话对比**：`4 tok/s` 文本（`2,400` 步）占 `300 MiB`；`12.5 Hz` 时间步（`7,500` 步）占 **`937.5 MiB`**；`50 Hz` SSL（`30,000` 步）占 **`3.66 GiB`**；而 `600 tok/s` 展平 EnCodec（`360,000` 步）暴涨至 **`43.95 GiB`**，仅缓存就击穿单张 `24 GiB` 显卡；
> - **1 小时与并发**：`12.5 Hz` 单路 1 小时（`45,000` 步）占 **`5.49 GiB`**，并发拉到 $B = 16$ 路即达 **`87.89 GiB`**，击穿 `80 GiB` 数据中心卡（实际部署还须先扣除模型权重与激活显存，或结合 KV 量化与滑动窗口压缩）。

![图7 不同音频表示的上下文 token 爆炸曲线与二次注意力计算倍率](../figures/fig07_ch01_context_token_explosion.png)

图 7 把这两笔硬件账钉死在一条铁律上：帧率放大 10 倍，窗口续航缩水 10 倍，自注意力算力暴涨 100 倍（展平 `EnCodec 600 Hz` 是文本算力的 **`22,500×`**）。压低帧率并拒绝多码本展平，是长音频进入工程可用区的先决条件。

---

<a name="sec-1-3"></a>

## 1.3 六大架构范式全景（范式 A～F）与演化因果链

现代语音与全模态架构并不是六个互不相干的展柜，而是拿着开头那句“带着叹气反讽改签航班”的语音一路闯关，按“上代硬伤 → 本代破局 → 新代价”因果演进出来的六种解法；2021–2026 完整编年与 268 仓模型台账详见[全景生态看板](../site/ecosystem.html#tab-sota)与 [`HB-06 §2.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)，闭源实时接口黑盒契约与压测基线见 [`HB-04 §1`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-1)。

<a name="sec-1-3-1"></a>

### 1.3.1 一句反讽语音串起六大范式的因果演进

- **范式 A（级联管线）**：用 $\mathbf{x}_{\mathrm{aud}} \xrightarrow{\mathrm{ASR}} \hat{\mathbf{w}}_{\mathrm{in}} \xrightarrow{\mathrm{LLM}} \hat{\mathbf{w}}_{\mathrm{out}} \xrightarrow{\mathrm{TTS}} \mathbf{y}_{\mathrm{aud}}$ 三段串联跑通改签，文本智力零损耗、审计日志完整；代价是两道纯文本窄门抹光了叹气与反讽，且五段串行等待把首响拖到 `700–1,500 ms`（第 4、5、10 章）。
- **范式 B（连续编码器 + 适配器 → 文本 LLM）**：针对范式 A 丢光语气的硬伤，撤掉转写，把连续声学编码器（如 Whisper 或 `12.5 Hz` AuT）特征经投影适配器直连语言模型（Qwen2-Audio、SALMONN、Audio Flamingo 3），零量化损听出咖啡馆噪声与反讽；代价是右侧只会写文字、不会开口说话（第 2、7 章）。
- **范式 C（单流 / 交错离散自回归 AR）**：针对范式 B 只听不说的硬伤，把离散音频编号并入文本词表，在统一因果主干里交替生成文字与语音（如 GLM-4-Voice `1:2` 交错 `12.5 Hz` 单码本、Step-Audio `2:3` 交错双流），免改大架构就能在 `300–800 ms` 原生发声；代价是极低码率单码本装不下细腻音色，全参联训还须靠大量文本回放防推理滑坡（第 3、6 章）。
- **范式 D（多流 / 时间-深度分层 AR）**：针对单码本音色糙、展平多码本又撑爆序列的硬伤，改用对角延迟（MusicGen）或时间-深度双层主干（Moshi 每 `80 ms` 汇聚用户/系统双轨共 16 路音频加 1 路内心独白草稿，再用轻量深度头步内解 `Mimi 8-RVQ`），主干锁在 `12.5 Hz` 并实现 L2 全双工与 `160–250 ms` 超低首包；代价是刚性帧时钟在静音期持续耗 KV，且锁步发声时难以停下来做深层推理（第 6、9 章）。
- **范式 E（Thinker–Talker 双脑解耦）**：针对单脑锁步发声拖垮逻辑推理的硬伤，采用**“脑想词、嘴听声”**分工（Qwen2.5/3/3.5-Omni、Freeze-Omni、LLaMA-Omni 2、端侧全双工 MiniCPM-o 4.5）：大脑（Thinker，如 MoE 混合专家主干）专管深度思考并直出零语音税文本；嘴巴（Talker）一边接大脑语义、一边经直连旁路听原声语气，再由因果声码器 `Code2Wav` 出声，兼得 `210–250 ms` 首包与 L1/L2-TDM 双工；代价是双主干 KV 调度更复杂，打断时须按已播进度精确回写大脑历史（第 6、9、14 章）。
- **范式 F（无 Tokenizer 连续潜空间 / 扩散流）**：针对离散码本总有量化失真、逐帧生成难做局部改词的硬伤，在连续压缩潜块（`VAE`）或梅尔谱上用流匹配平滑演化出声（MELLE、F5-TTS、VibeVoice、VoxCPM2），或用离散扩散多步并行擦去噪声还原整段音频（MaskGCT、DIFFA-2）；代价是非自回归整句常需预设时长，多步去噪也会抬高流式单块算力延迟（第 5、17 章）。

<a name="sec-1-3-2"></a>

### 1.3.2 六大范式拓扑图解与横向契约对照

![图94 六大架构范式（范式 A～F）真实信号拓扑与速率契约对比](../figures/fig94_concept_six_paradigms_io.png)

图 94 上排展示如何一步步拆除范式 A 的红虚线文本窄门（经范式 B 连续听觉到范式 C 单流交错发声）；下排对比三大高阶架构——范式 D 的时间-深度双层主干、范式 E（Qwen3-Omni）的 Thinker 语义通道叠加左侧直连 Talker 的声学旁路，以及范式 F 的连续潜空间去噪。越逼近原生全双工与零量化失真，系统的调度复杂度与防遗忘成本就越高。

| 对比维度 | 范式 A：级联 | 范式 B：编码器+适配 | 范式 C：单流离散 AR | 范式 D：多流/时间-深度 | 范式 E：Thinker–Talker | 范式 F：连续/扩散 |
|---|---|---|---|---|---|---|
| **典型 I/O** | $\mathcal{S} \to \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{T}$ | $\mathcal{S}, \mathcal{T} \to \mathcal{S}, \mathcal{T}$ | $\mathcal{S}^{(\mathrm{usr})} \leftrightarrow \mathcal{S}^{(\mathrm{sys})}, \mathcal{T}$ | $\mathcal{T}, \mathcal{A}, \mathcal{I}, \mathcal{V} \to \mathcal{T}, \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{A}, \mathcal{T}$ |
| **10 分钟主干步数** | 约 `2,400` 步 | 约 `7,500` 步 | 约 `7,500` 步 | 约 `7,500` 步 | 约 `7,500` 步 | 视块长与去噪步而定 |
| **副语言保真** | 转写窄门丢失 | 仅输入侧保留 | 受限于单码本容量 | 高（多码本双轨） | 高（连续感知 + 多码本） | 极高（无量化损） |
| **文本智力保持** | **几乎零损耗** | 较稳健 | 需海量文本回放 | 受锁步时钟制约 | **近零损耗（双脑解耦）** | 视主干是否冻结而定 |
| **冷启动 TTFA** | `700–1,500 ms` | 不适用 | `300–800 ms` | **`160–250 ms`** | **`210–250 ms`** | `150 ms`（分块）～`>1 s` |
| **原生全双工** | 仅 L0 外部截断 | 否 | 需时间片交错 L2 | **原生 L2** | **L1 或 L2-TDM** | 前沿探索中 |
| **深入主讲章节** | 第 4、5、10 章 | 第 2、7 章 | 第 3、6 章 | 第 6、9 章 | 第 6、9、14 章 | 第 5、17 章 |

<a name="sec-1-3-3"></a>

### 1.3.3 Case-01：同一批真实语音在六大范式中的横切走查

纸上对比不如把同一组真实音频直接送进六条管线看分叉。请先调低音量，依次试听三组同源控制音频：第一组同句反讽对照 [sarcasm_zh_ironic.wav](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav)（`3.14 s`，中位 $f_0 = 139\ \mathrm{Hz}$，开头叹气加 `360 ms` 停顿）对比 [sarcasm_zh_sincere.wav](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav)（`1.22 s`，中位 $f_0 = 303\ \mathrm{Hz}$）；第二组同句情绪对照 [emo_same_text_neutral.wav](../assets/audio/v2/scenes/emo_same_text_neutral.wav)（`3.24 s` 中性平缓）对比 [emo_same_text_angry.wav](../assets/audio/v2/scenes/emo_same_text_angry.wav)（`2.09 s` 急促重音）；第三组咖啡馆噪声渐进对照 [hero_zh_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)（干净 `3.20 s`）、[hero_cafe_mix_snr10db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr10db.wav)（`+10 dB` 轻噪）与 [hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav)（`+5 dB` 强噪）。

| 架构范式 | 输入送进主干什么信号 | 面对“行啊，那你可真棒！”反讽与愤怒轨 | 面对咖啡馆 `+5 dB` 强噪改口流 | 输出回复与核心代价 |
|---|---|---|---|---|
| **范式 A（级联）** | 纯文本转写 `12 tok` | 文本窄门抹光 `139 Hz` 低沉基频、叹气与 `360 ms` 停顿，按字面夸奖作答导致**意图误判** | 强噪拉高 ASR 错字与静音判停等待，易把句中“嘶——算了”提前截断 | 文本推理零扣税，但副语言全丢、首响 `700–1,500 ms` |
| **范式 B（连续编码器+适配）** | `12.5 Hz` 连续特征（`~40` 步） | 零量化损失保留 $f_0$ 下坠、气声叹息与急促重音，准确判出反讽与愤怒情绪 | 同时听出主语音与背景杯碟人声，不靠纯文字硬扛 | 只输出文字，无法直接开口安抚 |
| **范式 C（单流离散 AR）** | `12.5 Hz` 单流离散 token | 保留主体语调起伏，可开口用安抚语气回应，但极低码率单码本对微弱叹气较粗糙 | 粗离散量化易受 `+5 dB` 背景谈笑干扰，需联合降噪语料训练 | 原生发声 `300–800 ms`，须靠文本回放防推理滑坡 |
| **范式 D（多流/时间-深度）** | 双轨 `12.5 Hz × 8` 离散码本 | 8 层码本保住 $f_0$ 轮廓与停顿节奏，可在约 `200 ms` 内边听边接话 | 句中改口“算了，还是送到三楼”可原生即时改向，免等静音超时 | 全双工手感最佳，但锁步发声限制深层长逻辑 |
| **范式 E（Thinker–Talker）** | 连续前端特征 + 因果多码本出声 | 大脑无损读入 $f_0$ 与愤怒重音并保持零语音税调工具；嘴巴同步听原声语气自然安抚 | 抗噪与改口理解兼顾，双脑解耦守住复杂改签业务校验 | 综合最均衡，代价是双主干 KV 调度与打断回写复杂 |
| **范式 F（连续潜块/扩散）** | 连续 VAE 潜块 / 梅尔流匹配 | 跳过离散码本保住最细腻的气声、颤音与情绪梯度，复述或改词自然度最高 | 多步去噪对高动态声学细节还原强，但实时逐块算力与时长预测更紧 | 播客级音质与局部编辑标杆，流式极低延迟门槛更高 |

<a name="sec-1-3-4"></a>

### 1.3.4 奠基双原型紧凑架构卡：AudioLM 与 Spirit-LM

图 94 里的范式 C/D 并非凭空诞生，而是建立在两座早期离散语音语言模型里程碑之上：

- **AudioLM（`arXiv:2209.03143`，分级语义-声学纯语音先驱）**：入口并联两条编码链——冻结自监督编码器提取 `25 Hz` 粗语义 token 抓长程连贯性，SoundStream RVQ 提取 `50 Hz` 粗/细声学 token 锁音色与环境声；生成端按“语义自回归 → 粗声学条件补全 → 细声学精修”三级级联，首次证明不用文字转写也能让模型连贯续写英语并原样延用原说话人音色。**失效边界**：三级串行延迟高且没有文本词表对齐，几乎不具备事实问答与逻辑推理能力（声学码本细节见 [`HB-01 §2`](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-2)）。
- **Spirit-LM（`arXiv:2402.05755`，文本-语音词级交错联合代表）**：直接在 Llama 2 文本主干上扩充离散语音词表，训练期把同一句话按词边界切碎成“文本词 + `25 Hz` 语义语音单元”交错序列续训，让语音与文字在共享参数里直接对齐；其 Expressive 版本额外串入离散基频 $f_0$ 与风格 token，面对“行啊，那你可真棒！”能保留悲喜或反讽语调跨模态续写。**失效边界**：离线交替序列仍属非同步回合制生成，原生全双工与毫秒级实时打断须演化至第 9 章架构（实时部署基线见 [`HB-04 §1`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-1)）。

---

<a name="sec-1-4"></a>

## 1.4 实时性度量（RTF、TTFA、V2V）与“语音税”现象

把语音大模型送上真实通话，必须同时过两道硬关：实时吞吐与响应构成的**时间墙**，以及“听清了字却推理骤降”构成的**智力墙**。

<a name="sec-1-4-1"></a>

### 1.4.1 帧移归一化 RTF、窗长陷阱与因果首包延迟

把流式语音推理想成一条匀速传送带：每隔一个帧移 $T_{\mathrm{hop}}$ 就送来一块新音频，处理器算完这一步要花 $T_{\mathrm{proc}}$。只要处理速度跟不上到达速度，未算完的音频就会在队列里越堆越高。因此衡量系统能否持续实时运行，**分母必须是每步真正新推进的音频时长 $T_{\mathrm{hop}}$**：

$$
\begin{aligned}
\mathrm{RTF} &= \frac{T_{\mathrm{proc}}}{T_{\mathrm{hop}}}, \\
\mathrm{RTFx} &= \frac{1}{\mathrm{RTF}} = \frac{T_{\mathrm{hop}}}{T_{\mathrm{proc}}}
\end{aligned}
\tag{1-6}
$$

其中 $T_{\mathrm{hop}} > 0$ 是相邻两步推进的新增音频时长（帧移，单位 `ms`），$T_{\mathrm{proc}}$ 是单步端到端计算墙钟耗时（单位 `ms`），$\mathrm{RTF}$ 是实时因子（可持续实时须 $\le 1$，生产并发常留 $\le 0.5$），$\mathrm{RTFx}$ 是实时吞吐倍率（须 $\ge 1\times$）。

行业报告中最隐蔽的误算，是拿重叠分帧的**分析窗长** $T_{\mathrm{win}}$ 当分母去算虚假 $\mathrm{RTF}_{\mathrm{fake}} = T_{\mathrm{proc}} / T_{\mathrm{win}}$。只要窗有重叠（$T_{\mathrm{win}} > T_{\mathrm{hop}}$），就会系统性低估负载并掩盖真实队列积压：

$$
\begin{aligned}
\frac{\mathrm{RTF}_{\mathrm{true}}}{\mathrm{RTF}_{\mathrm{fake}}} &= \frac{T_{\mathrm{win}}}{T_{\mathrm{hop}}}, \\
\Delta_{\mathrm{q}}(D) &= D \cdot \max\!\left(0,\; \mathrm{RTF}_{\mathrm{true}} - 1\right)
\end{aligned}
\tag{1-7}
$$

其中 $T_{\mathrm{win}}$ 是单帧分析窗时长，$D$ 是持续推流时长（单位 `s`），$\Delta_{\mathrm{q}}(D)$ 是推流 $D$ 秒后累计不可消除的队列滞后。

> **15 秒手算（窗长陷阱与波动排班）**：设标准 `16 kHz` 前端 $T_{\mathrm{win}} = 25\ \mathrm{ms}$、$T_{\mathrm{hop}} = 10\ \mathrm{ms}$，实测单步耗时 $T_{\mathrm{proc}} = 12\ \mathrm{ms}$。按真实帧移算，$\mathrm{RTF}_{\mathrm{true}} = 12 / 10 = \mathbf{1.20} > 1$（无法实时），连续推流 `60 s` 会堆出 $60 \times 0.20 = \mathbf{12.0\ \mathrm{s}}$ 滞后；如果错除 `25 ms` 窗长，会算出假象 $\mathrm{RTF}_{\mathrm{fake}} = 12 / 25 = \mathbf{0.48} < 1$，把负载整整低估了 `2.5×`！反过来，如果单帧耗时在 `15 ms` 与 `4 ms` 间交替，平均负载 $\overline{\mathrm{RTF}} = 9.5 / 10 = 0.95 \le 1$，偶数帧就能把奇数帧欠下的 `5 ms` 立刻追平，队列只在 `0` 与 `5 ms` 间循环而不会发散。任何只写 $\mathrm{RTF} < 1$ 却不标明帧移口径、前瞻帧数、硬件与并发路数的数字都不可复现。

除了吞吐率，流式系统还必须分清 **`streaming`（分块流式）** 与 **`strictly causal`（严格因果）**：哪怕完全不偷看未来（前瞻帧数 $N_{\mathrm{look}} = 0$），也至少要录满当前这 `1` 帧才能起算；若须向右偷看 $N_{\mathrm{look}}$ 帧，稳态算法延迟与首包延迟（TTFA）下界为：

$$
\begin{aligned}
L_{\mathrm{alg}} &= (1 + N_{\mathrm{look}})\, T_{\mathrm{hop}}, \\
L_{\mathrm{TTFA}} &= L_{\mathrm{alg}} + T_{\mathrm{proc}} + L_{\mathrm{net}}
\end{aligned}
\tag{1-8}
$$

其中 $N_{\mathrm{look}} \ge 0$ 是未来前瞻帧数（仅 `0` 称严格因果），$T_{\mathrm{hop}}$ 是稳态帧移，$L_{\mathrm{net}}$ 是网络加抖动缓冲延迟，$L_{\mathrm{alg}}$ 是纯算法延迟下界，$L_{\mathrm{TTFA}}$ 是端到端首包延迟。对 `12.5 Hz` 系统（$T_{\mathrm{hop}} = 80\ \mathrm{ms}$、$T_{\mathrm{proc}} = 35\ \mathrm{ms}$、$L_{\mathrm{net}} = 60\ \mathrm{ms}$），严格因果的总 TTFA 为 **`175 ms`**；只要加 `3` 帧前瞻，单前瞻就多耗 `240 ms`，总 TTFA 跳涨至 **`415 ms`**。另注意不补零的冷启动第 0 帧还需额外等满首个分析窗长 $\Delta L_0 = T_{\mathrm{win}} - T_{\mathrm{hop}}$（如 `25 ms` 窗、`10 ms` 帧移做 `2×` 池化，稳态每 `20 ms` 出一组，冷启动首组需 `35 ms`）。

<a name="sec-1-4-2"></a>

### 1.4.2 人类 200 ms 对话停顿与机器 V2V 延迟瀑布

Stivers 等人（2009）跨十种语言的实证发现，人类自然对话的轮次停顿集中在约 **`200 ms`**；Levinson（2016）进一步指出，人脑组织开口其实需要超过 `600 ms`，之所以能卡在 `200 ms` 接上话，是因为在对方说完前约 `400 ms` 就已边听边预判起跑。反观范式 A 级联管线，五个模块只能串行排队，总语音到语音延迟（V2V）是五段耗时的直接相加：

$$
L_{\mathrm{V2V}}^{\mathrm{casc}} = L_{\mathrm{VAD/EOT}} + L_{\mathrm{ASR}} + L_{\mathrm{LLM}} + L_{\mathrm{TTS}} + L_{\mathrm{net}}
\tag{1-9}
$$

其中五项依次是静音判停等待、语音转写封口、文本模型首字（TTFT）、语音合成首包与双程网络缓冲（启用流式抢跑与子句并发时，总延迟会小于五项直接相加）。对照全书三档统一口径：

- **① 传统未优化级联（`1,150 ms`）**：$300 + 200 + 350 + 220 + 80 = \mathbf{1{,}150\ \mathrm{ms}}$；噪声环境把静音判停拉长到 `650 ms` 时，总延迟飙至 **`1,500 ms`**（仅判停就占 `43.3%`）。
- **② 流式优化级联（`550 ms`，快 `2.09×`）**：语义端点 `150` + 流式 ASR `100` + 首词 LLM `140` + 流式 TTS `100` + 网络 `60` = **`550 ms`**；叠加投机预生成可进一步压至 **`370–410 ms`**。
- **③ 原生全双工 S2S（`320 ms`，快 `3.59×`）**：机内因果双流仅 `240 ms`（编码 `80` + 双流主干 `100` + 解码 `60`），加 `80 ms` 网络总计 **`320 ms`**（生产监控的 8/7/4 跳与 P95 长尾拆解见[第 10 章 §10.1](10_voice-agent-engineering.md#sec-10-1)）。

![图 1-SVG 级联与全双工延迟瀑布对比](../figures/svg/svg_ch01_v2v_waterfall.svg)

图 1-SVG 把这四条时间线并排放在同一标尺上：传统级联被五段串行等待推过 1 秒大关，原生全双工拆掉静音干等和转写中转后，把响应拉回人类自然接话体感区（也可打开[浏览器实验室 4](../assets/readme/lab/lab04_duplex_latency_bargein.html)亲耳试听对比）。

<a name="sec-1-4-3"></a>

### 1.4.3 数据处理不等式：为何 0% 词错率仍会丢掉 81% 的意图？

现在回到章首那两段一模一样的“行啊，那你可真棒！”，把“为什么零错字转写仍丢 `81.13%` 意图信息”算得清清楚楚。设真实意图为 $Y$、完整声波为 $X$、纯文本转写为 $\hat{W}$。三者构成传话链 $Y \to X \to \hat{W}$（转写器只能听着声音干活，无法绕过声音偷看说话人脑子里的想法）。条件熵 $H(Y \mid \hat{W})$ 衡量“看完文字后心里还剩多少疑惑”，互信息 $I(Y; \hat{W})$ 则是“文字帮你消掉的疑惑”。信息论的**数据处理不等式（DPI）**断定，经过窄门后的互信息永不增加：

$$
\begin{aligned}
H(Y) &= -\sum_{y} P(y)\log_2 P(y), \\
I(Y; \hat{W}) &= H(Y) - H(Y \mid \hat{W}) \le I(Y; X)
\end{aligned}
\tag{1-10}
$$

其中 $H(Y)$ 是真实意图原本的香农熵（单位 `bit`），$H(Y \mid \hat{W})$ 是观测纯文本后的残留疑惑，$I(Y; X)$ 与 $I(Y; \hat{W})$ 分别是完整语音与纯文本保留的互信息。

令字面正负各半 $W \in \{0, 1\}$，反讽标志 $S \in \{0, 1\}$ 以概率 $p_{\mathrm{irony}} = 0.25$ 翻转意图，即 $Y = W \oplus S$（相同取 `0`、不同取 `1`）：

> **15 秒手算（无噪 `0% WER` vs 有噪信道）**：
>
> - **无噪理想情形**：正负意图各半，$H(Y) = \mathbf{1.0\ \mathrm{bit}}$。听完整语音 $X = (W, S)$ 能一秒分辨真诚还是反讽，保留满格 $I(Y; X) = \mathbf{1.0\ \mathrm{bit}}$（准确率 `100%`）。但只看零错字文本 $\hat{W} = W$ 时，仍有 `0.25` 概率翻面，残留疑惑 $H_2(0.25) = -(0.25\log_2 0.25 + 0.75\log_2 0.75) \approx \mathbf{0.81\ \mathrm{bit}}$，于是文字只剩 $I(Y; \hat{W}) \approx \mathbf{0.19\ \mathrm{bit}}$——**永久蒸发 `81.13%` 的意图信息**，准确率硬封顶在 **`75%`**！（若反讽率升到 `50%`，纯文本互信息归零，彻底失明。）
> - **有噪真实信道**：即便声学判反讽有 `10%` 错率（$\epsilon_a = 0.10$）、语音转写有 `5%` 错字率（$\epsilon_w = 0.05$），按下方 2×2 概率表直接相除可得，完整语音依然保留 **`0.60 bit`**，而纯文本跌至 **`0.15 bit`**（完整语音仍高出近 **`4×`**）。只有当半级联管线额外向模型旁路透传声学韵律特征时，才能打破这条纯文本单通道天花板。

| 真实反讽 $S$ \ 声学判别 $A$ | 判为反讽 $A = 1$ | 判为正常 $A = 0$ | 行合计（先验） |
|---|---:|---:|---:|
| **真反讽 $S = 1$** | $0.25 \times 0.90 = \mathbf{0.225}$ | $0.25 \times 0.10 = 0.025$ | $0.25$ |
| **真正常 $S = 0$** | $0.75 \times 0.10 = 0.075$ | $0.75 \times 0.90 = 0.675$ | $0.75$ |
| **列合计（边缘概率）** | $P(A=1) = \mathbf{0.300}$ | $P(A=0) = \mathbf{0.700}$ | $1.000$ |

<details>
<summary>轻量折叠：DPI 链式证明与有噪信道贝叶斯验算（ε_a = 0.10, ε_w = 0.05）</summary>

对 $I(Y; X, \hat{W})$ 做两种链式展开得 $I(Y; X) + I(Y; \hat{W}\mid X) = I(Y; \hat{W}) + I(Y; X\mid \hat{W})$。马尔可夫链给出 $I(Y; \hat{W}\mid X) = 0$，由条件互信息非负可得 $I(Y; \hat{W}) \le I(Y; X)$。有噪信道下：纯文本净翻转率为 $0.25\times 0.95 + 0.75\times 0.05 = 0.275$，故 $I(Y; \hat{W}) = 1 - H_2(0.275) \approx 0.15\ \mathrm{bit}$；完整语音由上表后验 $0.225/0.300 = 0.75$ 与 $0.025/0.700 = 1/28$ 得 $H(S\mid A) = 0.30\,H_2(0.75) + 0.70\,H_2(1/28) \approx 0.40\ \mathrm{bit}$，故 $I(Y; X) \approx 0.60\ \mathrm{bit}$。

</details>

![图 1-SVG-2：数据处理不等式与反讽语气信息漏斗（完整声波 X 经 ASR 窄缝截断为纯文本后永久蒸发 81.13% 意图信息）](../figures/svg/svg_ch01_dpi_prosody_funnel.svg)

图 1-SVG-2 将这笔信息账画成一只直观漏斗：左侧完整声波满载 `1.00 bit` 意图，经过中间红色 ASR 窄缝后，副语言被挡在缝外，无论无噪还是有噪，纯文本端都只剩不到四分之一的信息量。

<a name="sec-1-4-4"></a>

### 1.4.4 “语音税”现象：为什么听清了字却变笨了？

既然原生语音模型保留了语气又把延迟压到 `320 ms`，为什么金融、医疗与复杂推理任务仍常偏向级联？症结在于 2024–2026 年被系统量化的**“语音税”（Voice Tax）**：同一道推理题，用清晰口语问原生语音模型，得分常远低于直接打字提问。记文本得分为 $A_{\mathrm{text}}$、语音得分为 $A_{\mathrm{voice}}$，绝对跌幅 $\Delta_{\mathrm{tax}} = A_{\mathrm{text}} - A_{\mathrm{voice}}$（百分点 `pp`），相对语音税 $\eta_{\mathrm{tax}} = \Delta_{\mathrm{tax}} / A_{\mathrm{text}}$。

四组一手实证勾勒出语音税的幅度与根因：

- **实证悬崖（VERA，`arXiv:2509.26542`）**：在横跨数学、科学、检索等 5 条赛道共 `2,931` 条任务的双协议对比中，文本前沿模型在竞赛数学拿到 **`74.8%`**，原生语音模型骤降至 **`6.1%`**——绝对跌落 **`68.7 pp`**，相对语音税高达 **`91.8%`**；主流低延迟流式模型也普遍卡在约 `10%` 平台期。
- **跨阶段定位（S2SBench，`arXiv:2505.14438`）**：用语音与等义文本在合理/不合理续写上的困惑度差 $\Delta\mathrm{PPL}$，定位智力折损发生在哪一训练阶段。
- **方向一致不等于信心等价（`arXiv:2510.12116`；Hsu 等人，`arXiv:2603.01502`）**：即便语音特征和文本特征在向量空间里方向完全重合（余弦同为 `1.0`），只要模长缩水，送到分类头里信心就会塌方。拿整数一算就懂：把文本特征看成 `10` 米长箭头 $[10, 0]^\top$、语音特征看成 `1` 米短箭头 $[1, 0]^\top$，面对分类头差向量 $[1, 0]^\top$，二分类选对概率 $1/(1 + e^{-\Delta z})$ 分别是 `99.995%` 和 `73.1%`；连续推 `5` 步，文本稳守 **`99.98%`**，语音则连乘塌成 **`20.9%`**！
- **听和说双层扣税（Big-Bench Audio 与 `arXiv:2512.23808`）**：语音税既发生在“听输入”（GPT-4o 2024 基线从文本 `92.0%` 跌至语音 `66.0%`，`-26.0 pp`），还叠加在“说输出”——同一模型从写字回答切到开口回答，7B 开源模型还会再掉 `0.6–12.7 pp`。

![图8 VERA 与 Big-Bench Audio 经典语音税落差及同框架 S2T vs. S2S 语音输出损耗](../figures/fig08_ch01_voice_tax_gap.png)

图 8 右栏给出了破局线索：把输出从文字切到语音时，`MiMo-Audio 7B` 掉了 `-12.7 pp`、`Kimi-Audio 7B` 掉了 `-8.4 pp`，而采用 Thinker–Talker 双脑解耦的 `Qwen2.5 Omni-7B` 仅微跌 **`-0.6 pp`**。用双脑解耦、内心独白与音频强化学习（如 TARS `arXiv:2601.05543`，第 7、13 章）去化解“保语气/低延迟 vs 保智力”的张力，正是后文的核心主线。而在情感共鸣与日常口语闲聊中，原生语音模型反而明显占优。

<a name="sec-1-4-5"></a>

### 1.4.5 核心评测标尺与四层许可门禁指针

读论文榜单和选开源模型前，先握住最常用的 4 把红线标尺（完整评测协议与 11 项指标见[第 15 章 §15.2–§15.3](15_evaluation-benchmarks-selection.md#sec-15-2)与[互动白话词典](../site/glossary.html)）：

| 核心标尺（优劣方向） | 物理含义与常见区间 | 跨论文对比必防的陷阱 |
|---|---|---|
| **`WER / CER / MER`**（$\downarrow$，`%`） | 词/字/中英混合错率；干净语音 `< 2%–4%`，远场噪声 `5%–15%` | 文本归一化口径不同可偏移 `2–4 pp`（数字/缩写失配可达 `10+ pp`）；中文不可直接套空格切分 `WER` |
| **`RTF`（帧移口径）与 `RTFx`**（$\downarrow$ / $\uparrow$） | 实时因子 $T_{\mathrm{proc}} / T_{\mathrm{hop}}$；可持续须 `<= 1.0`，生产留 `<= 0.5` | 错除窗长 $T_{\mathrm{win}}$ 掩盖队列积压，或隐瞒前瞻帧数 $N_{\mathrm{look}} > 0$ |
| **`MOS / CMOS` vs. `UTMOS`**（$\uparrow$） | 真人盲听自然度对比神经代理打分 `UTMOS` | 不可跨不同听测面板直接相减绝对 `MOS`；`UTMOS` 在 `4.1` 以上易饱和，不等同真人盲听 |
| **`SIM-o` vs. `SIM-r`**（$\uparrow$，`[-1, 1]`） | 声纹对比原始参考音（`SIM-o`）或重合成音（`SIM-r`）；`>= 0.70` 匹配强 | 共享编解码染色会虚抬 `SIM-r`，零样本音色克隆榜单须统一报 `SIM-o` |

开源商用审查遵循**四层最弱链原则**：一个系统的合规底线由 **`L1` 代码许可、`L2` 权重许可、`L3` 训练数据继承与 `L4` 运行时依赖**四层中最严格的一环决定，仓库首页的一枚 `MIT` 或 `Apache-2.0` 徽章不足以代表全栈可商用。全部 268 仓模型矩阵、逐层许可体检与最新价格/榜单快照，统一查阅[全景生态看板（ecosystem.html）](../site/ecosystem.html#tab-license)、[第 15 章 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5)与 [`HB-06 §3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3)。

---

<a name="sec-1-5"></a>

## 1.5 本章小结、选型起点与接力棒

<a name="sec-1-5-1"></a>

### 1.5.1 核心锚点与业务场景选型起点

整章可收束为四条硬账：用六大模态域与 L0～L3 划清五类系统；用 `6,000×` 速率鸿沟、$O(N^2)$ 算力缩放与 `128 KiB/token` KV 显存单价锁定 `12.5 Hz` 流式拐点；顺着反讽语音因果推演范式 A～F；用帧移归一化 `RTF`、端到端 `V2V` 瀑布、DPI `81.13%` 互信息损失与 VERA `68.7 pp` 语音税看清“保真、延迟与智力”三难。落地前可按业务主诉求选定初始范式（完整选型树见[第 15 章](15_evaluation-benchmarks-selection.md)）：

| 典型业务场景 | 首选架构范式 | 核心工程依据 | 验收门槛 |
|---|---|---|---|
| **金融/医疗高合规问答与工具链** | 范式 A（级联）或范式 E（冻结主干） | 零语音税、中间文本全留痕、可热替换前沿模型 | 较文本跌幅 `< 2 pp`，全链路可审计 |
| **长录音质检与多事件音频检索** | 范式 B（连续编码器 + 适配） | 无量化损保留环境声与音乐，`12.5 Hz` 适长文 | 10 分钟输入 `<= 7,500` 步，不依赖先转文字 |
| **低延迟拟人闲聊与同声插话** | 范式 D（时间-深度全双工 L2） | `160–250 ms` 响应逼近人类 `200 ms` 节拍 | 实测 V2V `<= 350 ms`，回馈词不误打断 |
| **端侧实时看图听音多模态助手** | 范式 E（Thinker–Talker TDM） | 音画文同步，双脑解耦保智力，显存可控 | 帧移口径 `RTF <= 0.8`，音画同步不掉帧 |
| **播客级高保真合成与局部编辑** | 范式 F（连续潜块 / 离散扩散） | 免低码率量化失真，双向视野支持无缝改词 | 接缝无咔哒声，原说话人音色韵律一致 |

既然已经算清必须把每秒两万多个采样点压成 `12.5–50 Hz` 紧凑序列、又不能用纯文字转写把语气全丢光，第一个落到代码上的工程问题立刻浮出水面：**前端究竟该怎样把原始声波压成既保留音色情绪、又让大模型听得懂的特征向量？**在接下来的[第 2 章（声学前端与自监督语音编码器）](02_acoustic-frontends-ssl.md)里，我们将从手工设计的梅尔滤波器出发，一路拆解到 Whisper、HuBERT 与 `12.5 Hz` AuT 编码器，并亲耳听辨频带过粗或过度降采样如何抹掉清晰辅音。

### 配套动手微玩具与独立习题册（E01-01 ～ E01-12，共 12 题）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **12 道零 GPU 分阶练习（E01-01 ～ E01-12）**收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy01`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 01`，亲耳对比“采样率与声学前端直觉”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **打开本章完整习题与分步解析**：[第 1 章 · 从波形到全模态智能：速率失配、级联瓶颈与六大范式 · 配套习题册（12 题）](../exercises/ex01_problem-definition.md)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E01-01` 或 `check ch01`

## 参考文献与延伸阅读

1. **Arora, S., Chang, K.-W., Chien, C.-M., et al.** (2025). *On The Landscape of Spoken Language Models: A Comprehensive Survey*. `arXiv:2504.08528`.
2. **Cui, W., Yu, D., Jiao, X., et al.** (2024). *Recent Advances in Speech Language Models: A Survey*. `arXiv:2410.03751`.
3. **Lu, J., Wang, Y., Luo, J., et al.** (2026). *A Survey of Full-Duplex Spoken Dialogue Systems: Architectural Hierarchy, Interaction Ontology, and Decision State Machine*. `arXiv:2606.19453`.
4. **Negi, S., Rawat, A., & Jain, R.** (2026). *Evaluating Real-Time Voice Agents: A Survey from Component Quality to Grounded Outcomes*. `arXiv:2609.30798`.
5. **Lakhotia, K., Kharitonov, E., Hsu, W.-N., et al.** (2021). *Generative Spoken Language Modeling from Raw Audio* (GSLM). `arXiv:2102.01192`.
6. **Nguyen, T. A., Kharitonov, E., Copet, J., et al.** (2022). *Generative Spoken Dialogue Language Modeling* (dGSLM). `arXiv:2203.16502`.
7. **Borsos, Z., Marinier, R., Vincent, D., et al.** (2022). *AudioLM: a Language Modeling Approach to Audio Generation*. `arXiv:2209.03143`.
8. **Hassid, M., Remez, T., Nguyen, T. A., et al.** (2023). *Textually Pretrained Speech Language Models* (TWIST). `arXiv:2305.13009`.
9. **Copet, J., Kreuk, F., Gat, I., et al.** (2023). *Simple and Controllable Music Generation* (MusicGen). `arXiv:2306.05284`.
10. **Rubenstein, P. K., Asawaroengchai, C., Nguyen, D. D., et al.** (2023). *AudioPaLM: A Large Language Model That Can Speak and Listen*. `arXiv:2306.12925`.
11. **Nguyen, T. A., Muller, B., Yu, B., et al.** (2024). *Spirit LM: Interleaved Spoken and Written Language Model*. `arXiv:2402.05755`.
12. **Gemini Team, Georgiev, P., Lei, V. I., et al.** (2024). *Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context*. `arXiv:2403.05530`.
13. **Chu, Y., Xu, J., Yang, Q., et al.** (2024). *Qwen2-Audio Technical Report*. `arXiv:2407.10759`.
14. **OpenAI: Hurst, A., et al.** (2024). *GPT-4o System Card*. `arXiv:2410.21276`.
15. **Veluri, B., Peloquin, B. N., Yu, B., et al.** (2024). *Beyond Turn-Based Interfaces: Synchronous LLMs as Full-Duplex Dialogue Agents* (SyncLLM). `arXiv:2409.15594`.
16. **Défossez, A., Mazaré, L., Orsini, M., et al.** (2024). *Moshi: a speech-text foundation model for real-time dialogue*. `arXiv:2410.00037`.
17. **Zeng, A., Du, Z., Liu, M., et al.** (2024). *GLM-4-Voice: Towards Intelligent and Human-Like End-to-End Spoken Chatbot*. `arXiv:2412.02612`.
18. **Huang, A., Wu, B., Wang, B., et al. (StepFun)** (2025). *Step-Audio: Unified Understanding and Generation in Intelligent Speech Interaction*. `arXiv:2502.11946`.
19. **Comanici, G., Bieber, E., Schaekermann, M., et al. (Gemini Team)** (2025). *Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities*. `arXiv:2507.06261`.
20. **Xu, J., Guo, Z., Hu, H., et al. (Alibaba Qwen)** (2025). *Qwen3-Omni Technical Report*. `arXiv:2509.17765`; **Qwen Team** (2026), *Qwen3.5-Omni Technical Report*, `arXiv:2604.15804`.
21. **Cui, J., Xu, B., Wang, C., et al. (OpenBMB)** (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
22. **Lin, Y., Hu, Z., Wang, Q., et al.** (2025). *Voice Evaluation of Reasoning Ability: Diagnosing the Modality-Induced Performance Gap* (VERA). `arXiv:2509.26542`.
23. **Fang, Y., Sun, H., Liu, J., et al.** (2025). *S2SBench: A Benchmark for Quantifying Intelligence Degradation in Speech-to-Speech Large Language Models*. `arXiv:2505.14438`.
24. **Xiang, B., Zhao, S., Guo, T., et al.** (2025). *Understanding the Modality Gap: An Empirical Study on the Speech-Text Alignment Mechanism of Large Speech Language Models*. `arXiv:2510.12116`.
25. **Hsu, M.-H., Tian, X., Zhang, J., et al.** (2026). *Geometric Alignment without Functional Equivalence: A Layer-wise Analysis of the Speech-Text Modality Gap*. `arXiv:2603.01502`.
26. **Wang, C., Lu, H., Zhang, X., et al.** (2026). *Closing the Modality Reasoning Gap for Speech Large Language Models* (TARS). `arXiv:2601.05543`.
27. **Stivers, T., Enfield, N. J., Brown, P., et al.** (2009). *Universals and cultural variation in turn-taking in conversation*. PNAS, 106(26), 10587–10592; **Levinson, S. C.** (2016). *Turn-taking in human communication*. Trends in Cognitive Sciences, 20(1), 6–14.
28. **Xiaomi MiMo Core Team, Zhang, D., Wang, G., et al.** (2025). *MiMo-Audio: Audio Language Models are Few-Shot Learners*. `arXiv:2512.23808`.
