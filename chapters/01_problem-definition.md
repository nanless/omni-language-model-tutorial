# 第 1 章 · 问题定义、速率失配、级联信息瓶颈与六类全模态范式

🌐 **简体中文** ｜ [English](../chapters_en/01_problem-definition.md)

> **阅读节奏**：精读 35 分钟 · 试听 4 分钟 · 微模拟器与微玩具 10 分钟
>
> **LLM 工程师快速差分通道（Skip-to-Audio-Delta）**：若已熟悉文本大模型的自注意力复杂度与 KV 显存公式，可快速扫过 §1.2.3，重点阅读 **6,000× 速率鸿沟（§1.2）、范式 A～F 因果链与 Case-01（§1.3）、帧移 RTF 窗长陷阱（§1.4.1）、DPI 漏斗（§1.4.3）与 VoiceBench/VERA 语音税（§1.4.4）**，约 15 分钟即可建立全模态系统直觉。

先戴上耳机听两段一字不差的中文录音。两段话说的都是完全相同的 8 个汉字——**“行啊，那你可真棒！”**——送入高精度语音识别模型，转写文本分毫不差，字错率为 **`0%`**。可按下播放键听一秒，你就能立刻分辨出相反意图：前一句明快上扬，是真心夸奖；后一句先发叹息，再压低基频并拉长停顿，是典型反讽吐槽。

> **听觉对照**（点击播放前请先调低音量；两段采用相同说话人与共享增益导出）：
>
> - **真诚赞许（`1.22 s`，中位基频 `303 Hz`，明快上扬）**：[sarcasm_zh_sincere.wav](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav)
> - **叹气反讽（`3.14 s`，中位基频 `139 Hz`，先叹气后拉长停顿）**：[sarcasm_zh_ironic.wav](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav)

这两段录音直指全书的根本矛盾：**在 `[教学合成例 · 25%反讽率二元对称信道]` 下，把声音压成零错字纯文本那一刻，就永久蒸发了 `81.13%` 的意图信息**（[§1.4.3](#sec-1-4-3) 给出完整推导）。然而撤掉文字转写、让语言模型直接听原始波形，每秒数万采样点又会迅速撑爆上下文与显存，甚至让模型在语音交互中出现大幅智力下滑。

本章仅需实数运算、对数与离散信息熵即可通读，带你搭建四块全书骨架：划清五类核心系统与全双工 L0～L3 边界；算清速率鸿沟与 `128 KiB/token` 显存账本；顺着这句反讽改签语音因果推演范式 A～F 并走查真实音频分叉；用帧移归一化 `RTF`、`V2V` 延迟瀑布、数据处理不等式、`VoiceBench` 与 `VERA` 双轨语音税以及四条音频评测红线和八要素口径，建立可复核的系统标尺。本章数值算例均由纯 NumPy 核 [`rate_mismatch.py`](../codes/chapters/ch01/core/rate_mismatch.py) 离线复现。

---

<a name="sec-1-1"></a>

## 1.1 五类核心系统的严格边界（ALM、SLM、SDM、OLM 与 Voice Agent）

论文与工程稿常把音频模型、语音模型、对话模型、全模态模型与语音智能体混为一谈。把刚才那句叹气反讽放进真实业务场景：你在嘈杂咖啡馆里说完“行啊，那你可真棒！”，紧接着补一句“顺便帮我把明早去上海的航班改晚两小时”。在 `16 kHz` 采样率下，这段 3 秒声波是 **`48,000` 个连续采样点**，同一条气压曲线里叠加了四层信息。

| 信息层次 | 3 秒反讽语音中的载体 | 近似信息率 | 纯文字转写能否保留 |
|---|---|---|---|
| **① 字面词义** | “行啊……把明早去上海的航班改晚两小时” | 约 `40 bps` | 能保留（`12–25` 个汉字） |
| **② 声调与韵律** | 拖长的重音、压低到 `139 Hz` 的反讽语调 | 约 `50–100 bps` | **丢失**（字面像夸奖，实为吐槽） |
| **③ 说话人副语言** | 开头叹气、音色情绪与 `360 ms` 停顿节奏 | 约 `100–300 bps` | **丢失**（听不出说话人与急缓） |
| **④ 声学环境线索** | 咖啡馆人声、杯碟声或身后登机广播 | 数百至数千 `bps` | **完全丢失**（识别器前端滤除） |

不同业务需要保留的层数与交互节拍各异，业界据此按输入输出模态域、双工时钟与外部工具动作分化出五类边界清晰的系统。

<a name="sec-1-1-1"></a>

### 1.1.1 模态域契约与五类系统区分

拿咖啡馆改签一句话区分五类角色：听懂语音与杯碟环境声、写文字答复的是 **ALM**；专攻人类口语、绕开文字直接听说的是 **SLM**；边听边能插话让权的是 **SDM**；顺带接上摄像头看画面的多模态主干是 **OLM**；听懂反讽改签并调用航空接口把票改完的整套工程应用，才是 **Voice Agent**。

用简洁集合记号写实契约：文本为 $\mathcal{T}$、口语波形为 $\mathcal{S}$、广义声学波形为 $\mathcal{A} = \mathcal{S} \cup \mathcal{M} \cup \mathcal{E}$（口语加音乐 $\mathcal{M}$ 与环境声 $\mathcal{E}$）、图像为 $\mathcal{I}$、视频为 $\mathcal{V}$、外部工具动作为 $\mathcal{U}_{\mathrm{tool}}$（$\times$ 表同时输入，$\cup$ 表任选或混合输入）：

- **音频语言模型（ALM / LALM）**：面向广义声学域 $\mathcal{A}$ 的理解（$\mathcal{A} \times \mathcal{T} \to \mathcal{T}$，如 Qwen2-Audio、Audio Flamingo 3，见卷二第 10～11 章）或生成模型（$\mathcal{A} \cup \mathcal{T} \to \mathcal{A} \cup \mathcal{T}$，如 AudioLM、MusicGen，见卷六第 36 章），理解类多为离线回合制。
- **语音语言模型（SLM / SpeechLM）**：聚焦人类口语 $\mathcal{S}$，绕开显式纯文本中转。参照 Arora 等人（`arXiv:2504.08528`）与 Cui 等人（`arXiv:2410.03751`），含纯语音模型 $\mathcal{S} \to \mathcal{S}$（GSLM、TWIST）与语音-文本联合模型 $\mathcal{S} \cup \mathcal{T} \to \mathcal{S} \cup \mathcal{T}$（Spirit-LM、GLM-4-Voice，见卷二第 12 章）。
- **口语对话模型（SDM）**：面向实时多轮交互，显式建模停顿、回馈词与打断。**半双工 SDM** 轮流听说（LLaMA-Omni）；**全双工 SDM** 在共享时钟上同步吞吐用户流 $\mathbf{x}^{(\mathrm{usr})}(t)$ 与系统流 $\mathbf{y}^{(\mathrm{sys})}(t)$（Moshi、PersonaPlex，见卷三第 18 章）。
- **全模态语言模型（OLM / Omni-MLLM）**：单一架构原生接收至少三种模态（如 $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$）并原生输出至少两种模态（典型为流式文本与语音），开源代表如 Qwen3/3.5-Omni、MiniCPM-o 4.5（见卷二第 12～14 章），闭源契约与压测基线见 [`HB-04 §1`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-1)。
- **语音智能体（Voice Agent）**：任务闭环的系统级应用（Negi 等人，`arXiv:2609.30798`）。无论内核采用级联编排（LiveKit、Pipecat）还是原生语音接口，上线须组合实时传输、回声消除、打断状态机、外部工具 $\mathcal{U}_{\mathrm{tool}}$ 与状态回滚（见卷三第 21 章）。

| 系统类别 | 输入模态域 | 输出模态域 | 交互模式 | 外部工具 $\mathcal{U}_{\mathrm{tool}}$ | 典型代表 |
|---|---|---|---|---|---|
| **ALM / LALM** | $\mathcal{A}$ 与 $\mathcal{T}$ | $\mathcal{T}$ 或 $\mathcal{A} \cup \mathcal{T}$ | 离线 / 回合制 | 可选 | SALMONN、Qwen2-Audio、Audio Flamingo 3 |
| **SLM / SpeechLM** | $\mathcal{S}$ 与 $\mathcal{T}$ | $\mathcal{S}$ 与 $\mathcal{T}$ | 离线 / 流式 | 可选 | GSLM、AudioLM、Spirit-LM、GLM-4-Voice |
| **SDM（半双工）** | $\mathcal{S}$ 与 $\mathcal{T}$ | $\mathcal{S}$ 与 $\mathcal{T}$ | 流式轮流听说 | 可选 | LLaMA-Omni、LLaMA-Omni 2 |
| **SDM（全双工）** | 连续 $\mathcal{S}^{(\mathrm{usr})}(t)$ | 连续 $\mathcal{S}^{(\mathrm{sys})}(t)$ 与 $\mathcal{T}$ | 同步双工 L0～L3 | 可选 | dGSLM、Moshi、Freeze-Omni、PersonaPlex |
| **OLM / Omni** | $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$ | $\mathcal{T} \cup \mathcal{S}$ 或含图像 | 回合制 / 全双工 | 原生或接口 | GPT-4o、Gemini Live、Qwen3/3.5-Omni、MiniCPM-o 4.5 |
| **Voice Agent** | 实时语音，可含视觉 | 语音，按需调工具 | 实时状态与任务闭环 | **按任务配置** | LiveKit/Pipecat、OpenAI/Gemini Live API |

![图93 五类模型概念边界与 L0～L3 全双工包含关系](../figures/fig93_concept_five_model_boundaries.png)

图 93 左半幅用递进卡片划清五类系统的能力边界：只出文本不调工具的属 ALM，直接续写口语流的属 SLM，播放时闭麦的最多属半双工 SDM，原生融通听觉与视觉的属 OLM/Omni，最外侧 Voice Agent 打包了传输、回声消除与工具闭环；右半幅展示双工控制权如何从外部脚本（L0）一路下沉至同步双流（L2）乃至连续潜态（L3）。

<a name="sec-1-1-2"></a>

### 1.1.2 全双工 L0～L3 层级与包含关系

Lu 等人（`arXiv:2606.19453`）按“决定续说还是停嘴让权的状态机放在哪一层”，把全双工口语对话分成 **L0～L3 四级**：

- **L0（外部模块控制）**：靠外部语音活动检测（VAD）和编排脚本截断播放（LiveKit/Pipecat 级联）。热插拔灵活，但纯声学阈值易把轻声附和“嗯”误判成插话。
- **L1（隐状态旁路预测）**：主干读完一小块语音算出内部隐状态，外挂轻量分类头判定续说或让权（Freeze-Omni、MinMo），可结合语义区分附和与真打断。
- **L2（token 级同步双流）**：单模型在固定帧时钟上同步追踪用户与系统双轨——两条轨道并行推进（Moshi），或用**时分复用（TDM）**在单时间线上交错排入两路短片（MiniCPM-o 4.5），原生习得附和保流与毫秒级停嘴：

```text
TDM 单时间线交错槽:  [用户片 1 | 系统片 1 | 用户片 2 | 系统片 2 | 用户片 3 | 系统片 3]
```

- **L3（共享连续潜态）**：输入与输出音频因果共同更新连续潜状态，无离散切片边界；当前仍属前沿探索，尚无量产系统。检验交互智能体持续感知能力还须考察动作执行后的多阶段跟踪（如 DuplexWorld-Omni，`arXiv:2612.14354`，在阶段推进中混入干扰提示）。

---

<a name="sec-1-2"></a>

## 1.2 模态速率鸿沟、上下文爆炸与 KV 显存账本

既然纯文字转写会丢失韵律与副语言，为什么不直接把麦克风采到的原始声波送进大语言模型？答案是一道跨越近四个数量级的物理与硬件鸿沟：原始波形的时间步密度远高于自然口语文本，经过自注意力平方计算量与 KV 缓存显存放大后，会立刻击穿上下文窗口和单卡显存边界。

<a name="sec-1-2-1"></a>

### 1.2.1 速率鸿沟与多流排布：3 秒、60 秒与 10 分钟手算阶梯

把一段连续声波压缩为离散序列，最直接的计量口径是“每秒产出多少时间帧，每帧并行挂多少层码本”。多层离散码本（$Q > 1$）如同分层素描：第 1 层码本先定下词义与语调骨架，第 2～8 层逐层补全说话人音色、气声与高频摩擦细节。如果把这 $Q$ 层码本首尾展平成一条一维长链送进主干模型，序列总长度会瞬间放大 $Q$ 倍：

$$
\begin{aligned}
T_{\mathrm{aud}} &= \lfloor f_r D \rfloor, \\
N_{\mathrm{flat}} &= T_{\mathrm{aud}} \cdot Q = \lfloor f_r D \rfloor \cdot Q
\end{aligned}
\tag{1-1}
$$

其中 $D$ 是单声道音频时长（单位 `s`），$f_r$ 是当前表征的输出帧率（单位 `Hz`，区分于原始波形采样率 $f_s$），$Q$ 是每步并行的离散码本层数，$T_{\mathrm{aud}}$ 是占用的时间步数，$N_{\mathrm{flat}}$ 是将 $Q$ 条码本流展平后的主干总 token 数。该式适用于固定帧率表征；采用静音跳过或变帧率压缩时，序列长度会随说话语速动态起伏。

> **15 秒手算（3 秒、60 秒与 10 分钟三级阶梯）**：回到开头那段 **`3 s`** 反讽改签语音。在 `16 kHz` 采样率下原始波形占 `48,000` 个采样点；压到 `100 Hz` 梅尔谱缩减为 `300` 帧；压到 `12.5 Hz` 单时间步编解码仅剩 `37` 步；而按自然口语 `4 tok/s` 换算的文本只有 `12` 个 token。拉长到 **`60 s`** 对话：`24 kHz` 波形高达 `1,440,000` 点，`75 Hz × 8` 展平 EnCodec 占 `36,000` token，`12.5 Hz` 时间步仅 `750` 步，文本仅 `240` 个 token。再拉长到 **`10 min`（`600 s`）** 会议通话：文本仅 `2,400` 步，`24 kHz` 原始波形膨胀至 `1,440 万` 点（相对文本 **`6,000×`**），展平 EnCodec 高达 `36 万` token（**`150×`**），而 `12.5 Hz` 单时间步锁在 `7,500` 步（仅 **`3.125×`**）。

为了既保留多层码本的高音质、又避免展平撑爆主干上下文，多流音频大模型普遍采用两种结构化排布：**对角延迟排布**（相邻码本层像轮唱一样各自错开 1 步并行推进，开头只多耗 $Q - 1$ 步预热，详见卷二第 12 章）以及**时间步并行**（每个主干时间步内挂一只轻量深度子网一次性解出全部 $Q$ 层码本）。两种排布把主干步数重新拉回时间步量级：

$$
\begin{aligned}
N_{\mathrm{delay}} &= T_{\mathrm{aud}} + Q - 1, \\
N_{\mathrm{par}} &= T_{\mathrm{aud}}
\end{aligned}
\tag{1-2}
$$

其中 $T_{\mathrm{aud}}$ 是音频时间步数，$Q$ 是并行码本层数，$N_{\mathrm{delay}}$ 是对角延迟排布下的主干总步数，$N_{\mathrm{par}}$ 是时间步并行下的主干步数。当 $Q = 1$ 时，式 `(1-1)` 与式 `(1-2)` 三者完全重合；采用时间步并行时，主干长度虽不再随 $Q$ 增长，每一步仍须承担深度子网的步内解码计算量。拿极小算例 $T_{\mathrm{aud}} = 4, Q = 3$ 排一遍，展平需要 `12` 步，而对角延迟只需要 `4 + 3 - 1 = 6` 步：

```text
主干步号:    步1    步2    步3    步4    步5    步6
码本层 q=1: c1,1   c1,2   c1,3   c1,4    -      -
码本层 q=2:  -     c2,1   c2,2   c2,3   c2,4    -
码本层 q=3:  -      -     c3,1   c3,2   c3,3   c3,4
```

拿典型的 `128k` 上下文窗口（$128 \times 1{,}024 = 131{,}072$ 步）换算最长连续对话续航：`75 Hz × 8` EnCodec 展平（`600 tok/s`）仅能维持 **`3.6 分钟`**；改用对角延迟排布，续航立刻扩展到 **`29.1 分钟`**；换成 `12.5 Hz × 8` Mimi 时间步并行，续航直接放大 `48×` 达到 **`174.8 分钟`**（近 3 小时）。下表列出七档主流表征在 60 秒与 10 分钟下的长度账本：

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

图 6 左栏的对数坐标轴清晰暴露了跨越近四个数量级的速率悬崖，右栏则解释了为何帧率不能无止境地向下压缩：任何帧率为 $f_r$ 的流式编解码器都受物理攒帧时间 $T_{\mathrm{frame}} = 1 / f_r$ 的双曲线制约。一旦把帧率压到 `5 Hz`，光等齐 1 帧输入就要耗掉 `200 ms`，直接撞上人类自然对话的停顿上限。因此 **`12.5 Hz`**（单帧缓冲 `80 ms`、时间步仅为文本的 `3.125×`）成为实时语音系统的黄金工程拐点。

<a name="sec-1-2-2"></a>

### 1.2.2 离散音频码率与相对 PCM 压缩比

除了序列长度，衡量语音 Tokenizer 压缩强度的另一把统一标尺是每秒载荷比特数——**十进制码率 $R$**（按通信惯例 $1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$）以及相对原始 PCM 的压缩倍数。给 $V_q$ 个候选码点分配定长二进制编号需要 $\log_2 V_q$ 比特（例如 $2{,}048 = 2^{11}$ 对应 `11 bit`）：

$$
\begin{aligned}
R &= f_r \sum_{q=1}^{Q} \log_2 V_q \quad [\mathrm{bps}], \\
\rho_{\mathrm{comp}} &= \frac{f_s \cdot B_{\mathrm{bit}}}{R}
\end{aligned}
\tag{1-3}
$$

其中 $f_r$ 是帧率（$\mathrm{Hz}$），$Q$ 是码本层数，$V_q$ 是第 $q$ 层码本词表大小，$f_s$ 与 $B_{\mathrm{bit}}$ 是原始 PCM 的采样率与量化位深，$R$ 是理论定长净载荷码率（不含封装头与熵编码收益），$\rho_{\mathrm{comp}}$ 是相对原始 PCM 的压缩倍率。

> **15 秒手算（六款代表性语音 Tokenizer 对照）**：
>
> - **GLM-4-Voice**（`arXiv:2412.02612`）：$12.5\ \mathrm{Hz} \times 1 \times 14\ \mathrm{bit} = \mathbf{175\ \mathrm{bps}}$，相对 `16 kHz / 16-bit` PCM（`256 kbps`）压缩 **`1,463×`**；
> - **Single-Codec**：$23.44\ \mathrm{Hz} \times 1 \times 13\ \mathrm{bit} \approx \mathbf{305\ \mathrm{bps}}$；
> - **Step-Audio 双流**（`arXiv:2502.11946`）：`16.7 Hz × 10 bit` 与 `25 Hz × 12 bit` 交错，合计 **`467 bps`**；
> - **NeuCodec**：`50 Hz` 单流 $V_1 = 65{,}536$（`16 bit`，8 维 FSQ 隐式格点，详见卷二第 12 章与卷三第 17 章），码率 **`800 bps`**，相对 `16 kHz` PCM 压缩 **`320×`**；
> - **Mimi**（`arXiv:2410.00037`）：$12.5\ \mathrm{Hz} \times 8 \times 11\ \mathrm{bit} = \mathbf{1.1\ \mathrm{kbps}}$，相对 `24 kHz / 16-bit` PCM（`384 kbps`）压缩 **`349×`**；
> - **EnCodec 24 kHz**：$75\ \mathrm{Hz} \times 8 \times 10\ \mathrm{bit} = \mathbf{6.0\ \mathrm{kbps}}$，相对 `24 kHz` PCM 压缩 **`64×`**。

<a name="sec-1-2-3"></a>

### 1.2.3 二次注意力算力缩放与 KV 缓存显存账本

压缩帧率会同步改写两笔最刚性的硬件开销：**计算账（稠密自注意力 FLOPs）**与**显存账（增量推理 KV 缓存）**。

标准全局稠密自注意力在长度为 $N$ 的序列上计算两两相关性，注意力打分点积 $\mathbf{Q}\mathbf{K}^\top$ 与加权求和 $\mathbf{A}\mathbf{V}$ 各消耗 $2 N^2 d_{\mathrm{model}}$ 次浮点运算（一次乘加计作 `2 FLOPs`），单层合计 $4 N^2 d_{\mathrm{model}}$。由此可知，把前端帧率从 $f_{r,1}$ 压低到 $f_{r,2}$，单层自注意力计算量按帧率之比的平方同步缩放：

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

其中 $N = f_r D$ 是送入自注意力层的序列步数，$d_{\mathrm{model}}$ 是主干隐藏维度（7B～8B 模型常见 `4,096`），$C_{\mathrm{attn}}$ 是单层稠密自注意力的浮点运算量。若主干改用局部滑动窗口或混合线性注意力，长序列复杂度可由二次降为线性。拿 `10 min` 音频（$d_{\mathrm{model}} = 4{,}096$）核算：`100 Hz` 对数梅尔谱（`60,000` 帧）单层耗费 `58,982 GFLOPs`；压到 `50 Hz` 降为 `1/4`；压到 `12.5 Hz`（`7,500` 步）则整整缩小 **`64×`** 至 `922 GFLOPs`，同时也回落到前馈网络与注意力的算力拐点 $N \sim 6 d_{\mathrm{model}} \approx 24{,}576$ 步以下，不再被二次项拖垮。

再核对**流式 KV 缓存显存**。把 32 层因果 Transformer 想象成一座 32 层档案楼：为了在生成新一步时不重复计算历史特征，每一层都要为历史每一步留下一对定长便签——用于检索匹配的 **Key** 与承载内容的 **Value**。借助分组查询注意力（GQA，让多个查询头共享同一组键值头），总 KV 缓存字节数等于七个维度的连乘：

$$
\mathrm{VRAM}_{\mathrm{KV}} = 2 L_{\mathrm{lyr}} B n_{\mathrm{kv}} N d_k b_{\mathrm{elem}} \quad [\mathrm{bytes}]
\tag{1-5}
$$

其中常数 `2` 表示 Key 与 Value 各存一份，$L_{\mathrm{lyr}}$ 是解码器层数，$B$ 是并发对话路数，$n_{\mathrm{kv}}$ 是每层实际缓存的键值头数，$N$ 是累计上下文步数，$d_k$ 是单头维度，$b_{\mathrm{elem}}$ 是单元素精度字节数（FP16/BF16 取 `2 B`，INT8 取 `1 B`），$\mathrm{VRAM}_{\mathrm{KV}}$ 严格按二进制 `1,024` 进位换算为 `KiB / MiB / GiB`。

> **15 秒手算（记住 `128 KiB/token` 黄金单价）**：取主流 7B～8B FP16 主干配置 $L_{\mathrm{lyr}} = 32, B = 1, n_{\mathrm{kv}} = 8, d_k = 128, b_{\mathrm{elem}} = 2\ \mathrm{B}$。
>
> - **单步显存单价**：$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128\ \mathrm{KiB/token}}$（等价于**每 8 步恰好占 `1 MiB`**，极易心算）；
> - **10 分钟对话对照**：`4 tok/s` 文本（`2,400` 步）仅占 `300.0 MiB`；`12.5 Hz` 语音时间步（`7,500` 步）占 **`937.5 MiB`**；`50 Hz` SSL 特征（`30,000` 步）占 **`3.66 GiB`**；而 `600 tok/s` 展平 EnCodec（`360,000` 步）飙升至 **`43.95 GiB`**，仅 KV 缓存本身就击穿单张 `24 GiB` 消费级显卡；
> - **1 小时通话与多路并发**：`12.5 Hz` 单路 1 小时（`45,000` 步）占 **`5.49 GiB`**；一旦线上并发拉到 $B = 16$ 路，纯 KV 缓存立刻达到 **`87.89 GiB`**，越过 `80 GiB` 数据中心卡总显存（实际线上部署还须先扣除模型权重与激活显存，并配合 KV 量化或滑动窗口淘汰策略）。

![图7 不同音频表示的上下文 token 爆炸曲线与二次注意力计算倍率](../figures/fig07_ch01_context_token_explosion.png)

图 7 将上述两本硬件账浓缩为一条工程铁律：前端帧率每放大 10 倍，同等上下文窗口的时长续航就缩水 10 倍，稠密自注意力计算量更是暴涨 100 倍（展平 `EnCodec 600 Hz` 的注意力算力高达自然口语文本的 **`22,500×`**）。因此，把时间帧率压到 `12.5–25 Hz` 区间并避免多码本展平，是长音频进入生产可用区的先决条件。

---

<a name="sec-1-3"></a>

## 1.3 六大架构范式全景（范式 A～F）与演化因果链

现代语音与全模态大模型架构并非六个彼此孤立的陈列柜。只要拿着章首那句“带着叹气反讽改签航班”的真实语音一路推进，就能清楚看到六大范式（范式 A～F）是沿着“上一代痛点 → 这一代破局 → 引入的新代价”这条因果链演化而来的。完整的 268 仓模型编年台账收录于[全景生态看板](../site/ecosystem.html#tab-sota)与 [`HB-06 §2.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)，闭源实时接口压测基线汇总于 [`HB-04 §1`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-1)。

![图 1-1：信息漏斗与六类全模态架构范式因果演化全景](../figures/svg/svg_v3_v1_00_funnel_paradigms.svg)

图 1-1 把信息瓶颈漏斗与六大范式放在同一幅全景图上：上半区标示纯文本级联如何在入口处滤掉韵律与环境线索，下半区按拓扑演进展开六类系统如何一步步拆掉文本窄门、降低首包延迟并在“语音保真、全双工响应与推理智力”之间寻找新的平衡点。

<a name="sec-1-3-1"></a>

### 1.3.1 一句反讽语音串起六大范式的因果演进

- **范式 A（级联管线）**：采用 $\mathbf{x}_{\mathrm{aud}} \xrightarrow{\mathrm{ASR}} \hat{\mathbf{w}}_{\mathrm{in}} \xrightarrow{\mathrm{LLM}} \hat{\mathbf{w}}_{\mathrm{out}} \xrightarrow{\mathrm{TTS}} \mathbf{y}_{\mathrm{aud}}$ 三段串行架构跑通航班改签。它的最大优势是文本推理智力近乎零损耗、中间转写与业务工具日志全留痕、各模块可随时热替换；硬伤在于两道纯文本窄门把叹气与反讽抹得一干二净，且五段串行等待将冷启动首响拖至 `700–1,500 ms`（详见[卷一第 6～8 章](06_streaming-asr-core-algorithms.md)、卷三第 17 章与第 19～20 章）。
- **范式 B（连续编码器加适配器接入文本 LLM）**：针对范式 A 丢光声学线索的痛点，撤掉文本转写，将连续声学编码器（如 Whisper 或 `12.5 Hz` AuT）输出的连续帧特征经投影适配器直接送入语言模型（Qwen2-Audio、SALMONN、Audio Flamingo 3）。连续特征免除了离散量化失真，能准确听出咖啡馆杯碟声与反讽压低音调；新代价是右侧只会输出文字，无法直接开口回应（详见[卷一第 4 章](04_continuous-audio-encoders-alignment.md)与卷二第 10～11 章）。
- **范式 C（单流或交错离散自回归 AR）**：针对范式 B 只听不说的局限，将离散语音 token 扩充进文本词表，在统一因果主干中交替预测文字与语音（如 GLM-4-Voice 以 `1:2` 交错 `12.5 Hz` 单码本，Step-Audio 以 `2:3` 交错双流）。它在不重构主干的前提下实现了 `300–800 ms` 原生发声；代价是极低码率单码本装不下细腻音色与微弱气声，且全参联训必须依赖高比例文本数据回放来抑制推理退化（详见卷二第 12 章与卷四第 25 章）。
- **范式 D（多流与时间-深度分层 AR）**：针对单码本音色发干、而直接展平多码本又击穿上下文的两难，架构演化为对角延迟排布（MusicGen）或时间-深度双层主干（Moshi 每 `80 ms` 汇总用户与系统双轨共 16 路音频外加 1 路内心独白文本草稿，再由轻量深度头步内逐层解码 `Mimi 8-RVQ`）。这一设计将主干时钟锁在 `12.5 Hz`，实现了原生 L2 全双工与 `160–250 ms` 超低首包；代价是刚性时钟在静音段仍持续占用 KV 缓存，且锁步实时发声压缩了复杂长链推理的思考空间（详见卷二第 12～13 章与卷三第 18 章）。
- **范式 E（Thinker–Talker 双脑解耦）**：针对单脑锁步发声拖垮深度推理的痛点，采用**“脑想词、嘴听声”**的双轨解耦设计（Qwen2.5/3/3.5-Omni、Freeze-Omni、LLaMA-Omni 2、端侧全双工 MiniCPM-o 4.5）。大脑（Thinker，典型为混合专家 MoE 主干）专职多模态理解与深度思考并输出近零语音税文本；嘴巴（Talker）一方面承接大脑语义、另一方面通过声学旁路直听原声语气，再由因果声码器 `Code2Wav` 实时合声，兼得 `210–250 ms` 首包与 L1/L2-TDM 双工；代价是双主干 KV 调度更复杂，用户中途打断时必须按实际已播音频进度精确回写大脑对话历史（详见卷二第 12～13 章与卷三第 18、21 章）。
- **范式 F（无 Tokenizer 连续潜空间与扩散流）**：针对离散码本固有的量化失真与自回归逐帧生成难以局部编辑的局限，直接在连续压缩潜块（`VAE`）或梅尔谱上通过流匹配平滑演化出声（MELLE、F5-TTS、VibeVoice、VoxCPM2），或借助离散扩散多步并行擦除掩码还原整段音频（MaskGCT、DIFFA-2）。它把合成音质与局部改词能力推至播客级标杆；代价是非自回归整句常需预先估计时长，多步迭代去噪也提高了流式低延迟单块算力门槛（详见卷三第 17 章与卷六第 35 章）。

<a name="sec-1-3-2"></a>

### 1.3.2 六大范式拓扑图解与横向契约对照

![图94 六大架构范式（范式 A～F）真实信号拓扑与速率契约对比](../figures/fig94_concept_six_paradigms_io.png)

图 94 上排逐级展示如何拆除范式 A 的红色虚线纯文本窄门，经由范式 B 的连续听觉编码过渡到范式 C 的单流交错发声；下排并列呈现三大高阶拓扑——范式 D 的时间-深度分层主干、范式 E（Qwen3-Omni）的 Thinker 语义通道叠加左侧直连 Talker 的声学旁路，以及范式 F 的连续潜空间流匹配与扩散去噪。越靠近原生全双工与无量化保真，系统的状态调度与防遗忘成本就越高。

| 对比维度 | 范式 A：级联 | 范式 B：编码器与适配 | 范式 C：单流离散 AR | 范式 D：多流与时间-深度 | 范式 E：Thinker–Talker | 范式 F：连续与扩散 |
|---|---|---|---|---|---|---|
| **典型 I/O** | $\mathcal{S} \to \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{T}$ | $\mathcal{S}, \mathcal{T} \to \mathcal{S}, \mathcal{T}$ | $\mathcal{S}^{(\mathrm{usr})} \leftrightarrow \mathcal{S}^{(\mathrm{sys})}, \mathcal{T}$ | $\mathcal{T}, \mathcal{A}, \mathcal{I}, \mathcal{V} \to \mathcal{T}, \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{A}, \mathcal{T}$ |
| **10 分钟主干步数** | 约 `2,400` 步 | 约 `7,500` 步 | 约 `7,500` 步 | 约 `7,500` 步 | 约 `7,500` 步 | 视块长与去噪步而定 |
| **副语言保真** | 转写窄门丢失 | 仅输入侧保留 | 受限于单码本容量 | 高（多码本双轨） | 高（连续感知与多码本） | 极高（无量化损） |
| **文本智力保持** | **几乎零损耗** | 较稳健 | 需高比例文本回放 | 受锁步时钟制约 | **近零损耗（双脑解耦）** | 视主干是否冻结而定 |
| **冷启动 TTFA** | `700–1,500 ms` | 不适用 | `300–800 ms` | **`160–250 ms`** | **`210–250 ms`** | `150 ms`（分块）～`> 1 s` |
| **原生全双工** | 仅 L0 外部截断 | 否 | 需时间片交错 L2 | **原生 L2** | **L1 或 L2-TDM** | 前沿探索中 |
| **深入主讲章节** | [卷一第 6～8 章](06_streaming-asr-core-algorithms.md)、卷三第 17、19 章 | [卷一第 4 章](04_continuous-audio-encoders-alignment.md)、卷二第 10～11 章 | 卷二第 12 章、卷四第 25 章 | 卷二第 12～13 章、卷三第 18 章 | 卷二第 12～13 章、卷三第 18、21 章 | 卷三第 17 章、卷六第 35 章 |

<a name="sec-1-3-3"></a>

### 1.3.3 Case-01：同一批真实语音在六大范式中的横切走查

把同一批受控真实录音送进六条管线，最能看清它们在真实业务中的行为分叉。请调低音量试听三组同源样本：同句反讽对照 [sarcasm_zh_ironic.wav](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav)（`3.14 s`、$f_0 = 139\ \mathrm{Hz}$）对比 [sarcasm_zh_sincere.wav](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav)（`1.22 s`、$f_0 = 303\ \mathrm{Hz}$）；同句情绪对照 [emo_same_text_neutral.wav](../assets/audio/v2/scenes/emo_same_text_neutral.wav)（`3.24 s`）对比 [emo_same_text_angry.wav](../assets/audio/v2/scenes/emo_same_text_angry.wav)（`2.09 s`）；咖啡馆渐进含噪对照 [hero_zh_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)（干净）、[hero_cafe_mix_snr10db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr10db.wav)（`+10 dB`）与 [hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav)（`+5 dB`）。同时可对照全书跨卷双语真声基准锚点（分组 `golden_bundle`，共享导出增益 `0.961442`）：中文双语者多句连续朗读 [golden_zh_multi.ogg](../assets/audio/real_bench/part1/golden_bundle/golden_zh_multi.ogg)（`7.21 s`，Public Domain Mark 1.0）与英文双人轻混响会议对话 [golden_en_meeting.ogg](../assets/audio/real_bench/part1/golden_bundle/golden_en_meeting.ogg)（`7.21 s`，含轻度混响与轮转重叠），直观感受多语者长语流跨范式流转时的速率与副语言保真差异。

| 架构范式 | 输入主干信号 | 反讽与愤怒同句对照 | 咖啡馆 `+5 dB` 强噪改口流 | 输出与核心代价 |
|---|---|---|---|---|
| **范式 A（级联）** | 纯文本约 `12 tok` | 窄门抹光 `139 Hz` 低基频、叹气与 `360 ms` 停顿，按字面夸奖引发**意图误判** | 强噪抬高错字与静音等待，易把“嘶——算了”提前截断 | 文本推理零扣税，但副语言全丢、首响 `700–1,500 ms` |
| **范式 B（编码器加适配）** | `12.5 Hz` 连续特征 | 无量化损保留 $f_0$ 下坠与气声叹息，准确辨出反讽与愤怒 | 同时听清主语音与背景杯碟人声 | 只输出文字，无法直接开口安抚 |
| **范式 C（单流离散 AR）** | `12.5 Hz` 单流 token | 保住主体语调并开口安抚，但低码率单码本刻画微弱叹气较粗 | 粗离散量化易受 `+5 dB` 谈笑干扰 | 原生发声 `300–800 ms`，须靠文本回放防滑坡 |
| **范式 D（多流与时间-深度）** | 双轨 `12.5 Hz × 8` | 8 层码本保住 $f_0$ 轮廓与停顿节奏，约 `200 ms` 内边听边接话 | 句中改口可原生即时转向，免等静音超时 | 全双工手感最佳，但锁步限制深层长逻辑 |
| **范式 E（Thinker–Talker）** | 连续感知加多码本出声 | 大脑无损读入反讽并近零语音税调工具，嘴巴听原声自然安抚 | 抗噪与改口理解兼顾，守住复杂业务校验 | 综合最均衡，双主干 KV 与打断回写复杂 |
| **范式 F（连续与扩散）** | 连续 VAE 或梅尔流 | 跳过码本保住气声与颤音，复述改词自然度最高 | 多步去噪细节还原强，但单块算力与时长预测更紧 | 播客级音质标杆，极低延迟流式门槛更高 |

<a name="sec-1-3-4"></a>

### 1.3.4 奠基双原型紧凑架构卡：AudioLM 与 Spirit-LM

- **AudioLM（`arXiv:2209.03143`，分级语义-声学纯语音先驱）**：入口并联冻结自监督 `25 Hz` 粗语义 token 与 SoundStream `50 Hz` RVQ 声学 token，生成端按“语义自回归 → 粗声学补全 → 细声学精修”三级级联，首次证明无需文字转写即可连贯续写口语并保持原音色。**可证伪失效边界**：三级串行延迟高且缺少文本词表对齐，几乎不具备开放事实问答与逻辑推理能力（详见 [`HB-01 §2`](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-2)）。
- **Spirit-LM（`arXiv:2402.05755`，文本-语音词级交错联合代表）**：在 Llama 2 文本主干上扩充离散语音词表，按词边界交错“文本词加 `25 Hz` 语音单元”续训，Expressive 版额外串入离散 $f_0$ 与风格 token 以保住反讽语调。**可证伪失效边界**：离线交替序列仍属非同步回合制，原生全双工与实时打断须演化至卷三第 18 章双流架构（见 [`HB-04 §1`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-1)）。

---

<a name="sec-1-4"></a>

## 1.4 实时性度量、级联信息瓶颈与“语音税”现象

把语音大模型送上真实通话，必须同时过三道硬关：实时吞吐与延迟构成的**时间墙**、纯文本窄门造成的**信息漏斗**，以及“听清了字却智力骤降”构成的**语音税墙**。

<a name="sec-1-4-1"></a>

### 1.4.1 帧移归一化 RTF、窗长陷阱与因果首包延迟

把流式推理想象成匀速传送带：每隔帧移 $D_{\mathrm{hop}}$ 送来一块新音频，单步计算耗墙钟时间 $T_{\mathrm{proc}}$。只要处理慢于到达，未算完的帧就会在队列里越堆越高，因此衡量可持续实时的**唯一合法分母是新增帧移时长 $D_{\mathrm{hop}}$**：

$$
\begin{aligned}
\mathrm{RTF} &= \frac{T_{\mathrm{proc}}}{D_{\mathrm{hop}}}, \\
\mathrm{RTFx} &= \frac{1}{\mathrm{RTF}} = \frac{D_{\mathrm{hop}}}{T_{\mathrm{proc}}}
\end{aligned}
\tag{1-6}
$$

其中 $D_{\mathrm{hop}} > 0$ 是相邻两步推进的新增帧移（`ms`），$T_{\mathrm{proc}}$ 是单步墙钟耗时（`ms`），$\mathrm{RTF}$ 是实时因子（可持续须 $\le 1$，生产多路并发常留 $\le 0.5$），$\mathrm{RTFx}$ 是实时吞吐倍率（须 $\ge 1\times$）。

工程报告中最隐蔽的误算，是错拿重叠分帧的**分析窗长** $D_{\mathrm{win}}$ 作分母去算虚假 $\mathrm{RTF}_{\mathrm{fake}} = T_{\mathrm{proc}} / D_{\mathrm{win}}$。只要窗有重叠（$D_{\mathrm{win}} > D_{\mathrm{hop}}$），就会系统性低估负载并掩盖队列积压：

$$
\begin{aligned}
\frac{\mathrm{RTF}_{\mathrm{true}}}{\mathrm{RTF}_{\mathrm{fake}}} &= \frac{D_{\mathrm{win}}}{D_{\mathrm{hop}}}, \\
\Delta_{\mathrm{q}}(D) &= D \cdot \max\!\left(0,\; \mathrm{RTF}_{\mathrm{true}} - 1\right)
\end{aligned}
\tag{1-7}
$$

其中 $D_{\mathrm{win}}$ 是单帧分析窗时长，$D$ 是持续推流时长（`s`），$\Delta_{\mathrm{q}}(D)$ 是推流 $D$ 秒后累计不可消除的队列滞后。

> **15 秒手算（窗长陷阱与波动排班）**：设 `16 kHz` 前端 $D_{\mathrm{win}} = 25\ \mathrm{ms}$、$D_{\mathrm{hop}} = 10\ \mathrm{ms}$、实测 $T_{\mathrm{proc}} = 12\ \mathrm{ms}$。按帧移算，$\mathrm{RTF}_{\mathrm{true}} = 12 / 10 = \mathbf{1.20} > 1$（无法实时），推流 `60 s` 积压 $60 \times 0.20 = \mathbf{12.0\ \mathrm{s}}$ 滞后；错除 `25 ms` 窗长则算出假象 $\mathrm{RTF}_{\mathrm{fake}} = \mathbf{0.48} < 1$，把负载低估 **`2.5×`**。反过来，若单步耗时在 `15 ms` 与 `4 ms` 间交替，平均负载 $\overline{\mathrm{RTF}} = 0.95 \le 1$，队列只在 `0` 与 `5 ms` 间有界循环而不发散。

此外，流式系统必须分清 **`streaming`** 与 **`strictly causal`**（仅前瞻帧数 $N_{\mathrm{look}} = 0$ 才称严格因果），稳态算法延迟与首包延迟下界为：

$$
\begin{aligned}
L_{\mathrm{alg}} &= (1 + N_{\mathrm{look}})\, D_{\mathrm{hop}}, \\
L_{\mathrm{TTFA}} &= L_{\mathrm{alg}} + T_{\mathrm{proc}} + L_{\mathrm{net}}
\end{aligned}
\tag{1-8}
$$

其中 $N_{\mathrm{look}} \ge 0$ 是未来前瞻帧数，$D_{\mathrm{hop}}$ 是稳态帧移，$L_{\mathrm{net}}$ 是双程网络加抖动缓冲，$L_{\mathrm{alg}}$ 与 $L_{\mathrm{TTFA}}$ 分别是纯算法与端到端首包延迟下界。对 `12.5 Hz` 系统（$D_{\mathrm{hop}} = 80\ \mathrm{ms}$、$T_{\mathrm{proc}} = 35\ \mathrm{ms}$、$L_{\mathrm{net}} = 60\ \mathrm{ms}$），严格因果总 TTFA 为 **`175 ms`**；加 `3` 帧前瞻后多耗 `240 ms`，总 TTFA 跳涨至 **`415 ms`**（冷启动第 0 帧不补零还须多等 $D_{\mathrm{win}} - D_{\mathrm{hop}}$）。

<a name="sec-1-4-2"></a>

### 1.4.2 人类 200 ms 对话停顿与机器 V2V 延迟瀑布

Stivers 等人（2009）跨十种语言发现，人类自然话轮停顿集中在 **`200 ms`**；Levinson（2016）指出人脑组织开口需超 `600 ms`，全靠提前约 `400 ms` 边听边预判起跑才卡住 `200 ms`。反观范式 A 级联管线，五段耗时串行相加：

$$
L_{\mathrm{V2V}}^{\mathrm{casc}} = L_{\mathrm{VAD/EOT}} + L_{\mathrm{ASR}} + L_{\mathrm{LLM}} + L_{\mathrm{TTS}} + L_{\mathrm{net}}
\tag{1-9}
$$

其中五项依次为静音判停、转写封口、语言模型首字、合成首包与双程网络缓冲。对照三档标准口径：传统级联为 $300 + 200 + 350 + 220 + 80 = \mathbf{1{,}150\ \mathrm{ms}}$（含噪将判停放宽至 `650 ms` 时达 **`1,500 ms`**，判停独占 **`43.33%`**）；流式优化级联为 `150 + 100 + 140 + 100 + 60 = 550 ms`（快 `2.09×`，投机预生成可压至 `370–410 ms`）；原生全双工 S2S 机内仅 `80 + 100 + 60 = 240 ms`，加 `80 ms` 网络合计 **`320 ms`**（提速 **`3.59×`**，详见卷三第 19 章）。

![图 1-SVG 级联与全双工延迟瀑布对比](../figures/svg/svg_ch01_v2v_waterfall.svg)

图 1-SVG 将四条时间线对齐在同一毫秒标尺上：原生全双工拆掉静音干等与文本中转后，把响应拉回人类自然接话体感区（也可打开[浏览器实验室 4](../assets/readme/lab/lab04_duplex_latency_bargein.html)亲耳试听对比）。

<a name="sec-1-4-3"></a>

### 1.4.3 数据处理不等式：为何 0% 词错率仍会蒸发 81.13% 的意图信息？

现在正式回到章首那两段一字不差的“行啊，那你可真棒！”，把纯文本转写的信息损耗算到小数点后两位。先明确设定边界：下述 **`81.13%`** 的精确数值属于 **`[教学合成例 · 25%反讽率二元对称信道]`**，用于以可手算的最小数学模型揭示级联窄门的信息论天花板，而非声称所有真实日常语料的反讽率恒为 `25%`。

设说话人的真实意图为随机变量 $Y$、完整声波为 $X$、经语音识别得到的纯文本转写为 $\hat{W}$。三者构成马尔可夫链 $Y \to X \to \hat{W}$，因为转写器只能听着声波工作，无法绕过声音直接读取说话人脑中的想法。香农熵 $H(Y)$ 衡量未听语音前对意图的总不确定度，条件熵 $H(Y \mid \hat{W})$ 衡量看完文字后心中残留的疑惑，两者的差值就是文字保留下来的互信息 $I(Y; \hat{W})$。信息论中的**数据处理不等式（DPI）**保证，经过任何确定性或随机压缩窄门后，互信息只可能持平或减少，不可能凭空增加：

$$
\begin{aligned}
H(Y) &= -\sum_{y} P(y)\log_2 P(y), \\
I(Y; \hat{W}) &= H(Y) - H(Y \mid \hat{W}) \le I(Y; X)
\end{aligned}
\tag{1-10}
$$

其中 $H(Y)$ 是真实意图的香农熵（单位 `bit`），$H(Y \mid \hat{W})$ 是给定纯文本后的条件熵，$I(Y; X)$ 与 $I(Y; \hat{W})$ 分别是完整声波与纯文本转写所保留的意图互信息。

在 `[教学合成例 · 25%反讽率二元对称信道]` 中，设字面正负各占一半 $W \in \{0, 1\}$，独立反讽标志 $S \in \{0, 1\}$ 以概率 $p_{\mathrm{irony}} = 0.25$ 翻转字面极性，即真实意图满足异或关系 $Y = W \oplus S$（字面与反讽相同取 `0`、不同取 `1`）。

> **15 秒手算（无噪 `0% WER` 对比有噪真实信道）**：
>
> - **无噪理想情形（`[教学合成例 · 25%反讽率二元对称信道]`）**：真实正负意图各半，先验熵 $H(Y) = \mathbf{1.0\ \mathrm{bit}}$。听完整声波 $X = (W, S)$ 能一秒分辨真诚还是叹气反讽，保留满格互信息 $I(Y; X) = \mathbf{1.0\ \mathrm{bit}}$（理论判别准确率 `100%`）。然而一旦压成零错字纯文本 $\hat{W} = W$，由于不知反讽与否，仍有 `0.25` 概率翻面，残留条件熵 $H_2(0.25) = -(0.25\log_2 0.25 + 0.75\log_2 0.75) \approx \mathbf{0.811278\ \mathrm{bit}}$。纯文本仅剩 $I(Y; \hat{W}) \approx \mathbf{0.188722\ \mathrm{bit}}$——**永久蒸发 `81.13%` 的意图信息**，任何只读文字的大语言模型准确率都被数学硬封顶在 **`75%`**。若极端场景下反讽率升至 `50%`，纯文本互信息彻底归零（`0.0 bit`）。
> - **有噪真实信道（$\epsilon_a = 0.10,\ \epsilon_w = 0.05$）**：即便声学反讽判别器有 `10%` 错率、语音识别有 `5%` 错字率，由下方 2×2 联合概率表直接算后验可知，完整声波通道依然保留 **`0.601 bit`**，而纯文本通道进一步跌至 **`0.151 bit`**（完整声波仍高出近 **`4×`**）。只有当半级联系统通过旁路通道把韵律与声学特征透传给语言模型时，才能突破纯文本单通道的信息天花板。

| 真实反讽 $S$ 与声学判别 $A$ | 判为反讽 $A = 1$ | 判为正常 $A = 0$ | 行合计（先验） |
|---|---:|---:|---:|
| **真反讽 $S = 1$** | $0.25 \times 0.90 = \mathbf{0.225}$ | $0.25 \times 0.10 = 0.025$ | $0.250$ |
| **真正常 $S = 0$** | $0.75 \times 0.10 = 0.075$ | $0.75 \times 0.90 = 0.675$ | $0.750$ |
| **列合计（边缘概率）** | $P(A=1) = \mathbf{0.300}$ | $P(A=0) = \mathbf{0.700}$ | $1.000$ |

<details>
<summary>展开推导：DPI 链式法则完整证明与有噪信道贝叶斯验算（ε_a = 0.10, ε_w = 0.05）</summary>

对三元互信息 $I(Y; X, \hat{W})$ 分别按两种顺序应用链式法则，得到恒等式：
$$I(Y; X) + I(Y; \hat{W} \mid X) = I(Y; \hat{W}) + I(Y; X \mid \hat{W})$$
由马尔可夫链 $Y \to X \to \hat{W}$ 知给定 $X$ 后 $Y$ 与 $\hat{W}$ 条件独立，故 $I(Y; \hat{W} \mid X) = 0$。又因为任意条件互信息非负 $I(Y; X \mid \hat{W}) \ge 0$，于是 $I(Y; \hat{W}) = I(Y; X) - I(Y; X \mid \hat{W}) \le I(Y; X)$。

在有噪信道下验算：纯文本通道的净翻转概率为两个独立翻转的异或概率 $p_{\mathrm{eff}} = 0.25 \times 0.95 + 0.75 \times 0.05 = 0.275$，因此 $I(Y; \hat{W}) = 1 - H_2(0.275) \approx 0.151452\ \mathrm{bit}$。声学通道中，由上表边缘概率得后验 $P(S=1 \mid A=1) = 0.225 / 0.300 = 0.75$ 与 $P(S=1 \mid A=0) = 0.025 / 0.700 = 1/28$，加权条件熵 $H(S \mid A) = 0.30\,H_2(0.75) + 0.70\,H_2(1/28) \approx 0.398983\ \mathrm{bit}$，因而完整声波通道保留互信息 $I(Y; X) = 1 - H(S \mid A) \approx 0.601017\ \mathrm{bit}$。

</details>

![图 1-SVG-2：数据处理不等式与反讽语气信息漏斗](../figures/svg/svg_ch01_dpi_prosody_funnel.svg)

图 1-SVG-2 把这笔信息论账本画成一只漏斗：左侧完整声波满载 `1.00 bit` 真实意图，撞上中间红色的 ASR 纯文本窄缝后，韵律与副语言被尽数挡在缝外，无论理想无噪还是现实有噪，纯文本出口只剩不到四分之一的有效意图信息。

读者可以在下方嵌入的交互微模拟器中亲手调节反讽先验概率 $p_{\mathrm{irony}}$、声学误判率与语音识别词错率，观察互信息曲线与“Audio-Blind 仅读文本”截断效应如何实时变动：

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?embed=1&amp;tab=sarcasm" data-sim-title="Sim-17 音频反讽推理与 Audio-CoT / SARSteer 仿真器">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-17 音频反讽推理与 Audio-Blind 截断实验室
      <span class="sim-embed-sub">按需加载 · 交互调节反讽概率与声学/文本误码率，对比真诚赞许与叹气反讽的基频轮廓、互信息衰减与推理分叉</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?tab=sarcasm" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-1-4-4"></a>

### 1.4.4 “语音税”现象：VoiceBench 与 VERA 双协议实证与机理拆解

既然原生语音模型既保住了反讽语气又把端到端延迟压到 `320 ms`，为何金融合规、医疗问诊与复杂多步推理场景仍常常保留级联管线或双脑解耦架构？症结在于学界与工业界系统量化的**“语音税”（Voice Tax）**：面对完全同一道指令或推理题，用清晰口语向原生语音模型发问，其任务得分与安全防线往往显著低于直接输入等义纯文本。记文本输入得分为 $A_{\mathrm{text}}$、等义语音输入得分为 $A_{\mathrm{voice}}$，绝对跌幅与相对语音税定义为：

$$
\begin{aligned}
\Delta_{\mathrm{tax}} &= A_{\mathrm{text}} - A_{\mathrm{voice}} \quad [\mathrm{pp}], \\
\eta_{\mathrm{tax}} &= \frac{\Delta_{\mathrm{tax}}}{A_{\mathrm{text}}}
\end{aligned}
\tag{1-11}
$$

其中 $A_{\mathrm{text}} > 0$ 与 $A_{\mathrm{voice}}$ 是在相同题集与评分器下分别测得的纯文本与原生语音准确率或通过率，$\Delta_{\mathrm{tax}}$ 是绝对跌幅（单位为百分点 `pp`），$\eta_{\mathrm{tax}}$ 是相对折损比例。对比不同论文的语音税数字时，**必须把面向指令遵循与安全的对话协议，与面向复杂多步推理的学科协议严格分列**，不可混为一个口径：

| 评测基准与一手出处 | 协议侧重与题集范围 | 代表模型与受控对照指标 | 核心诊断结论 |
|---|---|---|---|
| **VoiceBench**（`arXiv:2410.17196`） | 开放指令遵循、通用问答与安全拒答鲁棒性 | `LLaMA-Omni`：IFEval **`-54.66 pp`**，AdvBench **`-86.73 pp`** | 轻量化语音对齐剧烈侵蚀格式约束遵循与有害请求安全拒答护栏 |
| **VERA**（`arXiv:2509.26542`） | 数学、科学、检索等 5 条赛道 `2,931` 条复杂推理题 | 竞赛数学 **`-68.7 pp`**（`74.8% → 6.1%`，相对税 `91.8%`）；宏平均 **`54.0% → 11.3%`**（`-42.7 pp`） | 实时语音交互的短句输出与声学表征退化导致多步逻辑链断裂 |
| **S2SBench**（`arXiv:2505.14438`） | 语音与等义文本合理/不合理续写困惑度差 $\Delta\mathrm{PPL}$ | 跨预训练、对齐与微调阶段逐段定位 | 精确诊断智力折损发生在声学投影阶段还是语音 SFT 阶段 |
| **Big-Bench Audio 与 S2S 对比**（`arXiv:2512.23808`） | 听输入退化加说输出退化双层拆解 | GPT-4o 听输入跌 `-26.0 pp`（`92.0% → 66.0%`）；7B 模型切语音输出再跌 `0.6–12.7 pp` | 语音税在输入理解与语音生成两道关口叠加扣除 |

为什么把同一句话换成声音念给模型听，大模型会出现如此剧烈的“开口降智”？除了短口语训练数据冲刷长逻辑能力之外，近年来的机制剖析（`arXiv:2510.12116`；Hsu 等人，`arXiv:2603.01502`）揭示了一条极其直观的几何根因——**方向对齐不等于功能等价**。即便音频投影向量与文本嵌入在空间中方向完全重合（余弦相似度达到 `1.0`），只要语音隐状态的模长相对文本明显缩水，送入分类头点积后的信心就会在多步推理中连乘崩盘。

> **15 秒手算（模长缩水如何在 5 步推理中拉垮信心）**：设正确与错误两个选项的分类头权重差向量为 $[1, 0]^\top$。文本隐状态是一根长 `10` 的箭头 $[10, 0]^\top$，语音隐状态是同方向但模长缩水 10 倍的短箭头 $[1, 0]^\top$，两者余弦相似度精确等于 **`1.0`**。按二分类概率 $1 / (1 + e^{-\Delta z})$ 计算单步选对概率：文本高达 **`99.995%`**，语音则滑落至 **`73.1%`**。如果一道数学题需要连续做对 **`5`** 步推理，文本连乘仍稳守 $0.99995^5 \approx \mathbf{99.98\%}$，而语音连乘立刻塌陷为 $0.731^5 \approx \mathbf{20.9\%}$！

![图8 VERA 与 Big-Bench Audio 经典语音税落差及同框架 S2T vs. S2S 语音输出损耗](../figures/fig08_ch01_voice_tax_gap.png)

图 8 右栏同时指出了工程破局的关键线索：当把输出端从文字切为语音时，单流紧耦合的 `MiMo-Audio 7B` 下滑 `-12.7 pp`、`Kimi-Audio 7B` 下滑 `-8.4 pp`，而采用 Thinker–Talker 双脑解耦的 `Qwen2.5-Omni 7B` 仅微跌 **`-0.6 pp`**。通过双脑解耦、内心独白草稿与音频强化学习（如 TARS，`arXiv:2601.05543`，详见卷二第 14 章与卷四第 25～26 章）同时守住低延迟、副语言保真与逻辑智力，构成了全书后半程的核心主线。值得注意的是，语音税并不意味着原生语音模型在所有场景都处于劣势——在情绪陪伴、讽刺辨识与高节奏闲聊中，原生听觉通道反而展现出级联文本难以企及的优势。

<a name="sec-1-4-5"></a>

### 1.4.5 四条音频评测红线、八要素性能口径与四层许可门禁

全书所有定量性能声明须齐备**八要素口径**：数据集与划分、声学条件、算法与因果/前瞻配置、指标定义与优劣方向、同条件基线、统计聚合与种子、算力与并发延迟语境、一手出处。在此基础上严守**四条音频评测红线**：

1. **禁止跨听测面板直接比较绝对 MOS 分**：不同评委与播放条件会使绝对 MOS 漂移 `0.3–0.6` 分，仅允许同组盲听、CMOS 或 MUSHRA 附置信区间对比。
2. **代理指标不等同于真人盲听**：`UTMOS`、`FAD` 与 `Whisper` 或音频大模型裁判仅作辅助筛选；音色相似度须区分 `SIM-o` 与 `SIM-r`，并防文本归一化口径漂移。
3. **严格区分 `streaming`、`strictly causal` 与实测实时**：须披露前瞻帧数 $N_{\mathrm{look}}$、硬件型号、并发路数与按**帧移时长 $D_{\mathrm{hop}}$** 归一化的 `RTF`。
4. **伪影探针强制核查**：降噪、量化与低码率编解码须同步核验叹息、四声基频 $f_0$ 与高频齿擦音畸变。

| 核心标尺与优劣方向 | 物理含义与典型区间 | 跨论文对比必防陷阱 |
|---|---|---|
| **`WER / CER / MER`**（$\downarrow$，`%`） | 词/字/中英混合错率；干净 `< 2%–4%`，远场 `5%–15%` | 归一化差异可偏 `2–4 pp`（数字/缩写 `10+ pp`）；中文不用空格 `WER` |
| **`RTF`（帧移口径）与 `RTFx`**（$\downarrow$ / $\uparrow$） | $T_{\mathrm{proc}} / D_{\mathrm{hop}}$；可持续 `<= 1.0`，生产 `<= 0.5` | 错除窗长 $D_{\mathrm{win}}$ 掩盖积压，或隐瞒 $N_{\mathrm{look}} > 0$ |
| **`MOS / CMOS` 对比 `UTMOS`**（$\uparrow$） | 真人盲听自然度对比神经代理 `UTMOS` | 不可跨面板相减绝对 `MOS`；`UTMOS > 4.1` 易饱和 |
| **`SIM-o` 对比 `SIM-r`**（$\uparrow$，`[-1, 1]`） | 对比原参考音（`SIM-o`）或重合成音（`SIM-r`）；`>= 0.70` 强 | 编解码染色虚抬 `SIM-r`，零样本克隆须统一报 `SIM-o` |

开源选型还须通过**四层最弱链许可审查**（`L1` 代码、`L2` 权重、`L3` 数据继承与 `L4` 运行时依赖），完整台账见[全景生态看板](../site/ecosystem.html#tab-license)、卷五第 31 章与 [`HB-06 §3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3)。

---

<a name="sec-1-5"></a>

## 1.5 本章小结、选型起点与配套实践

<a name="sec-1-5-1"></a>

### 1.5.1 核心锚点与业务场景选型起点

整章围绕四笔量化硬账展开：用六大模态域与 L0～L3 划清五类语音与全模态系统；用 `6,000×` 速率鸿沟、$O(N^2)$ 注意力算力缩放与 `128 KiB/token` KV 缓存单价锁定 `12.5 Hz` 流式工程拐点；借由一句反讽改签语音因果推演范式 A～F 并完成 `Case-01` 真实音频横切走查；最后用帧移归一化 `RTF`、端到端 `V2V` 瀑布、`[教学合成例 · 25%反讽率二元对称信道]` 的 `81.13%` 意图蒸发，以及 `VoiceBench` 与 `VERA` 双协议语音税，刻画出“保真、延迟与智力”三难张力。业务落地初期可按核心痛点选定基线范式（完整选型决策树见卷五第 31 章）：

| 典型业务场景 | 首选架构范式 | 核心工程依据 | 验收门槛 |
|---|---|---|---|
| **金融/医疗高合规问答与工具链** | 范式 A（级联）或范式 E（冻结主干） | 近零语音税、中间文本全留痕、便于热替换前沿模型 | 较纯文本跌幅 `< 2 pp`，全链路可审计 |
| **长录音质检与多事件音频检索** | 范式 B（连续编码器加适配） | 无量化损保留环境声与音乐，`12.5 Hz` 适配长录音 | 10 分钟输入 `<= 7,500` 步，不依赖先转文字 |
| **低延迟拟人闲聊与同声插话** | 范式 D（时间-深度全双工 L2） | `160–250 ms` 首包逼近人类 `200 ms` 对话节拍 | 实测 V2V `<= 350 ms`，附和词不误打断 |
| **端侧实时看图听音多模态助手** | 范式 E（Thinker–Talker TDM） | 音画文同步，双脑解耦保智力，显存带宽可控 | 帧移口径 `RTF <= 0.8`，音画同步不掉帧 |
| **播客级高保真合成与局部编辑** | 范式 F（连续潜块与离散扩散） | 免除低码率量化失真，双向视野支持无缝改词 | 接缝无咔哒声，原说话人音色韵律一致 |

既然已经算清必须将每秒数万个原始采样点压入特征空间、又不能靠纯文字转写把副语言与声学细节尽数丢光，紧接着落到代码上的第一道现实关口便浮出水面：**麦克风采回的原始数字音频究竟怎样封装与重采样，双晶振时钟漂移与硬削波如何在前端悄无声息地毁掉模型精度，STFT 平方 COLA 与 128-Mel 滤波器组又藏着哪些工程陷阱？**在下一章[第 2 章（数字音频封装、硬件时钟漂移与经典声学特征）](02_audio-io-physics-classical-features.md)里，我们将沿着信号进入模型前的每一道物理关卡，逐一建立可手算、可代码实证的声学底座。

<a name="sec-1-5-2"></a>

### 1.5.2 配套微玩具与核心练习（核心题干速览）

- **10 秒可听反讽盲区微玩具（`toy13`）**：在仓库根目录运行 `.venv/bin/python scripts/omni_lab.py toy 13`，直接对章首两段“行啊，那你可真棒！”真实录音执行“完整声学通道 vs Audio-Blind 纯文本截断”对照（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **离线数值核复现**：运行 `.venv/bin/python scripts/omni_lab.py run ch01 --list` 或直接调用 `codes/chapters/ch01/core/rate_mismatch.py`，核验本章全部速率、显存、延迟与互信息算例；按题号一键核验学生填空运行 `.venv/bin/python scripts/omni_lab.py check ch01`。
- **完整分步解析与全部 12 道练习**：详见独立配套习题册[第 1 章配套习题册（E01-01 ～ E01-12）](../exercises/ex01_problem-definition.md#e01-01)。以下列出首遍阅读必做的 5 道核心题干，建议先纸笔独立推演，再前往习题册核对分步提示与参考答案。

<a id="q-e01-01"></a>

1. **核心题 1（对应 `E01-02` · 速率阶梯）**：以自然口语文本速率 `4 tok/s` 为基准，按式 `(1-1)` 计算 `60 s` 与 `600 s` 音频在 `24 kHz` 原始 PCM、`100 Hz` 对数梅尔谱、`50 Hz` SSL、`75 Hz × 8` 展平 EnCodec、`12.5 Hz × 8` Mimi（区分时间步与展平总量）以及文本六档下的序列长度，并求各档相对文本的倍率。

<a id="q-e01-02"></a>

2. **核心题 2（对应 `E01-06` · GQA KV 显存预算）**：对 `32` 层、$n_{\mathrm{kv}} = 8$、$d_k = 128$、FP16（`2 B`）单路推理主干，按式 `(1-5)` 与二进制单位计算单 token KV 缓存单价、`10 min` 音频在 `4 tok/s / 12.5 Hz / 50 Hz / 600 tok/s` 下的显存占用，以及纯 KV 预算 `24 GiB` 在 `12.5 Hz` 与 `600 tok/s` 下的最长续航分钟数。

<a id="q-e01-03"></a>

3. **核心题 3（对应 `E01-08` · 帧移 RTF 与窗长陷阱）**：流式前端分析窗 $D_{\mathrm{win}} = 25\ \mathrm{ms}$、帧移 $D_{\mathrm{hop}} = 10\ \mathrm{ms}$、实测单步耗时 $T_{\mathrm{proc}} = 12\ \mathrm{ms}$。按式 `(1-6)` 与式 `(1-7)` 分别求真实 $\mathrm{RTF}_{\mathrm{true}}$、误除窗长的虚假 $\mathrm{RTF}_{\mathrm{fake}}$、低估倍数与 `60 s` 累计队列滞后；再检验若单步耗时在 `15 ms` 与 `4 ms` 间周期交替，排队延迟是否发散。

<a id="q-e01-04"></a>

4. **核心题 4（对应 `E01-10` · V2V 延迟瀑布与端点敏感度）**：已知传统级联五段耗时依次为 `300 / 200 / 350 / 220 / 80 ms`，原生全双工四段耗时依次为 `80 / 100 / 60 / 80 ms`。参照人类 `200 ms` 对话停顿与式 `(1-9)`，求两者总 V2V 延迟、端到端提速比以及当含噪场景将级联静音判停拉长至 `650 ms` 时的总延迟与端点占比。

<a id="q-e01-05"></a>

5. **核心题 5（对应 `E01-11` · DPI 反讽信道验证）**：在 `[教学合成例 · 25%反讽率二元对称信道]` 下，依据式 `(1-10)` 验证无噪 `0% WER` 时完整语音与纯文本的意图互信息及 `81.13%` 损失率；再计算反讽率升至 `50%` 时的文本互信息，以及在声学误判 $\epsilon_a = 0.10$、转写误字 $\epsilon_w = 0.05$ 下的两路互信息大小关系。

---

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
17. **Chen, Y., Yue, X., Zhang, C., et al.** (2024). *VoiceBench: Benchmarking LLM-Based Voice Assistants*. `arXiv:2410.17196`.
18. **Zeng, A., Du, Z., Liu, M., et al.** (2024). *GLM-4-Voice: Towards Intelligent and Human-Like End-to-End Spoken Chatbot*. `arXiv:2412.02612`.
19. **Huang, A., Wu, B., Wang, B., et al. (StepFun)** (2025). *Step-Audio: Unified Understanding and Generation in Intelligent Speech Interaction*. `arXiv:2502.11946`.
20. **Comanici, G., Bieber, E., Schaekermann, M., et al. (Gemini Team)** (2025). *Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities*. `arXiv:2507.06261`.
21. **Xu, J., Guo, Z., Hu, H., et al. (Alibaba Qwen)** (2025). *Qwen3-Omni Technical Report*. `arXiv:2509.17765`; **Qwen Team** (2026), *Qwen3.5-Omni Technical Report*, `arXiv:2604.15804`.
22. **Cui, J., Xu, B., Wang, C., et al. (OpenBMB)** (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
23. **Lin, Y., Hu, Z., Wang, Q., et al.** (2025). *Voice Evaluation of Reasoning Ability: Diagnosing the Modality-Induced Performance Gap* (VERA). `arXiv:2509.26542`.
24. **Fang, Y., Sun, H., Liu, J., et al.** (2025). *S2SBench: A Benchmark for Quantifying Intelligence Degradation in Speech-to-Speech Large Language Models*. `arXiv:2505.14438`.
25. **Xiang, B., Zhao, S., Guo, T., et al.** (2025). *Understanding the Modality Gap: An Empirical Study on the Speech-Text Alignment Mechanism of Large Speech Language Models*. `arXiv:2510.12116`.
26. **Hsu, M.-H., Tian, X., Zhang, J., et al.** (2026). *Geometric Alignment without Functional Equivalence: A Layer-wise Analysis of the Speech-Text Modality Gap*. `arXiv:2603.01502`.
27. **Wang, C., Lu, H., Zhang, X., et al.** (2026). *Closing the Modality Reasoning Gap for Speech Large Language Models* (TARS). `arXiv:2601.05543`.
28. **Xiaomi MiMo Core Team, Zhang, D., Wang, G., et al.** (2025). *MiMo-Audio: Audio Language Models are Few-Shot Learners*. `arXiv:2512.23808`.
29. **DuplexWorld-Omni Authors** (2026). *DuplexWorld-Omni: Multi-Stage Interactive Tracking Under Full-Duplex Interference*. `arXiv:2612.14354`.
30. **Stivers, T., Enfield, N. J., Brown, P., et al.** (2009). *Universals and cultural variation in turn-taking in conversation*. PNAS, 106(26), 10587–10592; **Levinson, S. C.** (2016). *Turn-taking in human communication*. Trends in Cognitive Sciences, 20(1), 6–14.
