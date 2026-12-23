# 第 4 章 · 语音识别、后处理文本层、同声传译与说话人智能

🌐 **简体中文** ｜ [English](../chapters_en/04_asr-translation-speaker.md)

经过第一部分（第 0～3 章）的铺垫，读者已经掌握了声音信号数学底座、速率失配问题定义、连续听觉前端（Log-Mel 与自监督编码器）以及离散神经音频编解码器。从本章起进入第二部分——**从单流听与单流说到统一全模态主干**：我们不急于一上来就拼接复杂的多码本全模态主干，而是遵循最符合直觉的认知阶梯，**先学“单流怎么听”（第 4 章 ASR），再学“单流怎么说”（第 5 章 TTS 与流匹配），最后在第 6 章水到渠成地实现“多流听说合脑”**。本章首先聚焦“听懂人声”的三项任务：自动语音识别（ASR）、同声传译（S2TT / S2ST）与说话人智能（验证、日志与重叠语音转写）。

在真实生产环境中，把声波变成可用文字远不止声学建模本身。静音段诱发的字幕幻觉、生僻品牌词漏识、流式字幕反复闪回、数字成语被误改写的逆文本归一化事故，以及多人重叠发言时的身份串轨，才是决定语音系统能否上线的真正瓶颈。

> **全章“由点及面”路线图**：本章按真实信号流串联四大关卡——`§4.1 听清字`（从 CTC/RNN-T 格点到 LLM-ASR）→ `§4.2 稳流式`（分块端点、热词、静音防幻觉与后 ASR 文本层）→ `§4.3 边听边译`（Wait-$k$/LAAL、自适应读写与等时配音）→ `§4.4 分清谁在说`（声纹验证、日志与重叠转写）。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 2b（Gate 2b）**，默认读者仅需完成[第 0～2 章](02_acoustic-frontends-ssl.md)的信号、注意力与听觉前端基础（[第 3 章](03_neural-codecs-tokenizers.md)离散编解码器对 §4.1–§4.2 可选），一维 CTC 动态规划在[§4.1.1](#sec-4-1-1)零先修展开。
>
> - 🌱 **首遍主干必读（Track A 直通第 5 章）**：§4.1.1–§4.1.4（CTC → RNN-T → Whisper AED → LLM-ASR 四大识别范式与 WER/CER 编辑距离）、§4.2.2 / §4.2.4 / §4.2.5（热词偏置、与第 5 章 G2P 互逆的 Post-ASR ITN 文本规整及语码转换）。零基础读者读完 §4.1–§4.2 核心后即可无缝进入[第 5 章语音合成](05_tts-speech-generation.md)。
> - 🔬 **二遍进阶与专题选读 `[★★]`**：**§4.3 `[★★ 进阶选读]` 同声传译与等时配音**（Wait-$k$/LAAL/AlignAtt）、**§4.4 `[★★ 进阶选读]` 说话人验证与多说话人日志**（ECAPA-TDNN/PIT/DER/SOT），以及 §4.1.5 开源谱系、§4.2.1 / §4.2.3 `[★★]` + [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)。
>
> 纯 NumPy 零 GPU 核保持冻结包路径 [`ctc_rnnt_beam.py`](../codes/chapters/ch05/core/ctc_rnnt_beam.py) 与 [`s2st_waitk_diarize.py`](../codes/chapters/ch05/core/s2st_waitk_diarize.py)，20 道练习入口 [`chapter05_experiments.py`](../codes/chapters/ch05/chapter05_experiments.py) 同时接受新题号 `E04-01..E04-20` 与历史别名 `E05-01..E05-20`。

> **实战手册与互动实验联动**：结合 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) 核对流式 ASR 编码器与解码管线源码；可在 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html) 观察声学帧压缩对音调与声学细节保留的影响，在 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html) 实测端点检测滞后与实时流式语音周转时延之间的权衡。

> **最小操作指标盒 #2（按需速查，详表与陷阱见第 15 章）**
>
> - **词/字错误率（§4.1–4.2 立即用到）**：$\mathrm{WER} = (N_S + N_D + N_I)/N\ (\downarrow)$、$\mathrm{CER}\ (\downarrow)$，由替换、删除、插入数除以参考长度 $N$ 定义（与第 3 章判别器 $\mathcal{D}_\phi$ 区分）。跨模型对比须锁定一致的大小写、标点与口语填充词归一化脚本（`→ 第 15 章`）。
> - **翻译质量与同传滞后（§4.3 展开）**。$\mathrm{BLEU}\ (\uparrow)$ 与 $\mathrm{ASR\text{-}BLEU}\ (\uparrow)$ 衡量译文与参考的片段重合度。$\mathrm{AL}/\mathrm{LAAL}\ (\downarrow)$ 度量相对匀速参考的滞后。LAAL 修正长度偏差，仍可能出现负值。
> - **多说话人日志与转写（§4.4 展开）**：$\mathrm{DER} = (D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}})/D_{\mathrm{ref}}\ (\downarrow)$ 拆解漏检、虚警与混淆时长；$\mathrm{cpWER}\ (\downarrow)$ 枚举说话人置换取最小错率，时间约束版 $\mathrm{tcpWER}\ (\downarrow)$ 额外施加容差门控 $\Delta$ 防止跨时段错配。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| CTC 前向格点、RNN-T、TDT 跨帧跳跃与 LLM-ASR 范式（[§4.1](#sec-4-1)） | 式 (4-1) ～ 式 (4-9) | 图 144、图 25、图 104、图 26 | [`E04-01`](#e04-01) ～ [`E04-05`](#e04-05) |
| 流式块编码、热词偏置、幻觉门禁与中英混说语码转换（[§4.2](#sec-4-2)） | 式 (4-10) ～ 式 (4-17) | 图 27、图 28、图 105、图 80b | [`E04-06`](#e04-06) ～ [`E04-11`](#e04-11)、[`E04-19`](#e04-19)、[`E04-20`](#e04-20) |
| 同声传译读写策略（Wait-$k$/AlignAtt）与等时视频配音（[§4.3](#sec-4-3)） | 式 (4-18) ～ 式 (4-20) | 图 29 | [`E04-12`](#e04-12) ～ [`E04-14`](#e04-14) |
| 声纹大间隔度量、说话人日志 DER 与重叠语音 PIT/SOT（[§4.4](#sec-4-4)） | 式 (4-21) ～ 式 (4-25) | 图 106 | [`E04-15`](#e04-15) ～ [`E04-18`](#e04-18) |

---

<a name="sec-4-1"></a>

## 4.1 语音识别范式演进：CTC、RNN-T 格点、AED 与 LLM-ASR

自动语音识别的目标是将长度为 $T$ 的声学特征序列 $\mathbf{X} = (\mathbf{x}_1, \dots, \mathbf{x}_T)$ 映射为长度为 $U$ 的目标 token 序列 $\mathbf{y} = (y_1, \dots, y_U)$，其中 token 来自词表 $\mathcal{V}$（汉字、字符或 BPE 子词）。从经典端到端模型到 2025～2026 年的语音大模型，工业界先后形成了 **CTC**、**RNN-T / TDT**、**AED** 与 **Encoder–Projector–LLM** 四大范式。

为了直观把握不同范式的本质差异，可以按“是否保留严格时间单调性”与“内部语言建模能力强弱”两个维度切分：CTC 与换能器（RNN-T / TDT）把声学帧与文本死死锁在单调格点上，而 AED 与 LLM-ASR 则用全局注意力换取强大的语义纠错与指令跟随能力。

<a name="sec-4-1-1"></a>

### 4.1.1 CTC 空白折叠、贪心失配与前缀束搜索

在套用对齐公式前，先借助图 144 的 5 帧小词 `"book"` 把**连接主义时序分类（CTC）**折叠映射 $\mathcal{B}$ 的铁律看透：空白符 $\varnothing$（图中记作 `"_"`）并非普通静音，而是区分“单个元音拖长音”与“真实双写重复字母”的强制分隔符。

![图144 CTC 空白符折叠法则与 5 帧格点路径追踪（"book" vs. "bok"）](../figures/fig144_concept_ctc_trellis_collapse.png)

- **正确折叠顺序（先合并相邻重复 $\to$ 再删空白 $\varnothing$）**：图 144 绿色合法路径 `["b","o","∅","o","k"]` 先去相邻重复保持不变，再删去 `∅` 精准还原 **`"book"`**；而无空白隔开的红色路径 `["b","o","o","k"]` 先把相邻 `"o"` 合并为一个，折叠为错词 **`"bok"`**。
- **错误顺序陷阱（先删空白 $\to$ 再去重）**：若颠倒顺序先删 `∅`，两个 `"o"` 会直接相撞被误合并为 `"bok"`，彻底丧失拼出双写字母与叠词的能力。

给定长度为 $T$ 的编码器隐状态 $\mathbf{H} = \mathrm{Enc}(\mathbf{X})$，CTC 在帧间条件独立假设下，借助扩展穿插空白序列 $\mathbf{y}' = (\varnothing, y_1, \varnothing, \dots, y_U, \varnothing)$（长度 $2U+1$）的前向—后向动态规划，在 $O(T\cdot U)$ 时间内将所有折叠为 $\mathbf{y}$ 的合法路径概率精确求和：

$$\begin{aligned}
P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) &= \sum_{\boldsymbol{\pi} \in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} P(\pi_t \mid \mathbf{h}_t) = \exp\!\bigl(\alpha_T(2U)\bigr) + \exp\!\bigl(\alpha_T(2U+1)\bigr), \\
\alpha_t(s) &= \ln P(y'_s \mid \mathbf{h}_t) + \ln \sum_{r \in \mathcal{N}(s)} \exp\!\bigl(\alpha_{t-1}(r)\bigr), \qquad \mathcal{N}(s) = \begin{cases} \{s, s-1, s-2\}, & s \ge 3 \wedge y'_s \ne \varnothing \wedge y'_s \ne y'_{s-2}, \\ \{s, s-1\}, & \text{otherwise}, \end{cases} \\
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} &= P(k \mid \mathbf{h}_t) - \sum_{s:\, y'_s = k} \gamma_t(s), \qquad \gamma_t(s) = \exp\!\bigl(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})\bigr).
\end{aligned} \tag{4-1}$$

其中 $\mathcal{L}_{\mathrm{CTC}} = -\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})$，前向初值为 $\alpha_1(1)=\ln P(\varnothing\mid\mathbf{h}_1)$、$\alpha_1(2)=\ln P(y_1\mid\mathbf{h}_1)$，其余及越界项均为 $-\infty$；对称后向变量 $\beta_t(s)$ 的完整对数递推见[第 5 章式 (5-23)](05_tts-speech-generation.md#sec-5-4-4)（采用 0 起始下标且不含当前帧发射概率，故此处直接将 $\alpha_t$ 与 $\beta_t$ 相加）。

隔两步跳格 $s-2\to s$ 必须满足 $s\ge 3 \wedge y'_s\ne\varnothing \wedge y'_s\ne y'_{s-2}$，否则会跨过空白把 `"book"` 中的两个 `"o"` 非法合并。

对任意时刻 $t$，全部合法路径按扩展状态 $s\in\{1,\dots,2U+1\}$ 互不相交地划分。因此，把所有满足 $y'_s=k$ 的状态占据概率 $\gamma_t(s)$ 相加（如出现 $U+1$ 次的 $\varnothing$ 或重复字母 `"o"`），恰好等于帧 $t$ 发射符号 $k$ 的精确后验概率 $Q_t(k)$。

在下方 2 帧反例 `[0.55, 0.45]` 与 $\mathbf{y}=(\mathrm{a})$ 上，$t=1$ 发射 `'a'` 的两条路径和为 $0.2475+0.2025=0.4500$，得 $Q_1(\mathrm{a})=0.4500/0.6975\approx 0.6452$，于是 $\partial\mathcal{L}_{\mathrm{CTC}}/\partial z_{1,\mathrm{a}} = -0.1952$、$\partial\mathcal{L}_{\mathrm{CTC}}/\partial z_{1,\varnothing}=+0.1952$。

退化检验同样直观：未出现字符 $k\notin\mathbf{y}'$ 恒满足 $Q_t(k)=0$；当 $T=U=1$ 时仅存唯一路径 $(y_1)$，式 (4-1) 严格退化为标准交叉熵梯度 $P(k\mid\mathbf{h}_1)-\mathbb{I}[k=y_1]$。

推理阶段若采用**贪心解码**，每帧直接取最大概率符号再经 $\mathcal{B}$ 折叠，找到的是单条最优路径 $\arg\max_{\boldsymbol{\pi}} P(\boldsymbol{\pi} \mid \mathbf{X})$，而非边缘概率最大的文本 $\arg\max_{\mathbf{y}} P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})$。在实验 `E04-02` 的 2 帧反例中，设词表为 $\{\varnothing, \mathrm{a}\}$，两帧输出均为 $[0.55, 0.45]$：

- **贪心解码**：单条最高路径为 $(\varnothing, \varnothing)$，概率仅 $0.55^2 = 0.3025$，折叠输出空串 `""`。
- **前缀束搜索**：实时合并折叠为 `"a"` 的三条路径 $(\varnothing,\mathrm{a})$、$(\mathrm{a},\varnothing)$ 与 $(\mathrm{a},\mathrm{a})$，概率和为 $0.2475 + 0.2475 + 0.2025 = 0.6975$，超过空串两倍以上。

**前缀束搜索（Prefix Beam Search）**为什么必须把每个候选前缀 $\ell$ 拆成两条概率轨？因为同样写出 `"a"`，以空白结尾的路径（记概率为 $P_{\mathrm{b}}(\ell, t)$）下一步再吐 `"a"` 会变成 `"aa"`，而以非空白结尾的路径（记为 $P_{\mathrm{nb}}(\ell, t)$）下一步再吐 `"a"` 会被合并仍停在 `"a"`。记总概率 $P(\ell, t) = P_{\mathrm{b}}(\ell, t) + P_{\mathrm{nb}}(\ell, t)$，$\ell_{\mathrm{end}}$ 为前缀末尾字符，$\ell \oplus k$ 表示把字符 $k$ 追加到前缀末尾，递推式如下：

$$\begin{aligned}
P_{\mathrm{b}}(\ell, t) &= P(\ell, t-1)\, P(\varnothing \mid \mathbf{h}_t), \\
P_{\mathrm{nb}}(\ell, t) &\mathrel{+}= P_{\mathrm{nb}}(\ell, t-1)\, P(\ell_{\mathrm{end}} \mid \mathbf{h}_t), \\
P_{\mathrm{nb}}(\ell \oplus k, t) &\mathrel{+}= \begin{cases}
P_{\mathrm{b}}(\ell, t-1)\, P(k \mid \mathbf{h}_t), & \text{if } k = \ell_{\mathrm{end}}, \\
P(\ell, t-1)\, P(k \mid \mathbf{h}_t), & \text{if } k \ne \ell_{\mathrm{end}}.
\end{cases}
\end{aligned} \tag{4-2}$$

把上面的 2 帧反例 `[0.55, 0.45]` 逐帧代入式 (4-2)，即可亲眼看到两条轨如何精确分工（初始 $t=0$ 仅空串 `""` 具 $P_{\mathrm{b}}=1, P_{\mathrm{nb}}=0$）：

| 时刻 $t$ | 前缀 $\ell$ | 以空白结尾 $P_{\mathrm{b}}(\ell, t)$ | 以非空白结尾 $P_{\mathrm{nb}}(\ell, t)$ | 总边缘概率 $P(\ell, t)$ |
|---|---|---|---|---|
| $t=1$ | `""` | $1 \times 0.55 = 0.5500$ | $0$ | $0.5500$ |
| $t=1$ | `"a"` | $0$ | $1 \times 0.45 = 0.4500$ | $0.4500$ |
| $t=2$ | `""` | $0.55 \times 0.55 = 0.3025$ | $0$ | $0.3025$ |
| $t=2$ | `"a"` | $0.45 \times 0.55 = 0.2475$ | $0.55\times 0.45 + 0.45\times 0.45 = 0.4500$ | **$0.6975$** |
| $t=2$ | `"aa"` | $0$ | $P_{\mathrm{b}}(\text{"a"},1)\times 0.45 = 0$ | $0.0000$ |

表末一行最能点破式 (4-2) 的精妙：在 $t=2$ 时之所以无法生成 `"aa"`，正是因为 $t=1$ 的 `"a"` 尚未经过空白分隔（$P_{\mathrm{b}}(\text{"a"}, 1)=0$），新吐出的 `"a"` 只能通过第二行并回 `"a"` 自身，将 `"a"` 的总概率推高至 `0.6975`。

每步计算前各桶须先清零初始化 $P_{\mathrm{b}}(\cdot,t)=P_{\mathrm{nb}}(\cdot,t)=0$，随后用 $+=$ 将不同前驱合并入同一槽位，例如空串延伸 `"a"` 与 `"a"` 重复 `"a"` 共同累加进 $P_{\mathrm{nb}}(\text{"a"}, 2)$。工程实现一律在对数域借助 `logaddexp` 累加，避免 $T>500$ 时浮点下溢；若束宽过小，质量分散在多条未重组路径上的真文本会在合并前被过早剪枝。

在 `E04-02` 中，用充分大束宽运行式 (4-2) 计算 3 帧 CTC 锚点矩阵，结果与 [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) 中的 `ctc_forward_logprob` 参考实现精确一致（误差 $5.55 \times 10^{-17}$）。但无论束宽多大，CTC 的两大固有局限无法靠搜索根治：其一是帧间条件独立使其缺乏内置语言模型，其二是每帧至多吐出一个字符，硬性要求 $U \le T$。

<a name="sec-4-1-2"></a>

### 4.1.2 从一维 CTC 到二维 $(t,u)$ RNN-T 格点推导

为了同时打破 CTC 的“条件独立假设”与“$U \le T$ 长度锁死”，Graves（`arXiv:1211.3711`）提出了 **RNN 换能器（RNN-Transducer, RNN-T）**。下面从二维棋盘直觉与极小格点手算出发，逐步推导其二维对齐动态规划方程。

如果把一维 CTC 看作一条只能沿时间轴向右移动的传送带，那么 RNN-T 就是一张横轴为声学帧 $t$、纵轴为已吐出文本索引 $u$ 的二维棋盘。每走一步只有两种动作：发射空白符 $\varnothing$ 表示“这一帧听完了，向右看下一帧”（$t \to t+1$）；发射实 token $y_{u+1}$ 表示“就着当前帧多写一个字，向上走一格”（$u \to u+1$）。因为同一帧可以连续向上迈多步，即使说话极快导致字符数大于帧数也能从容应对，且每步落子都能回头看见已经写下的完整上文。


先手算一个 $T=2$ 帧、目标序列 $\mathbf{y}=(\mathrm{a})$（$U=1$）的极简二维格点（下标从 $t=1,\dots,T$ 与 $u=0,\dots,U$ 计）。从起点 $(1,0)$ 出发，必须完成 $T-1=1$ 次向右跳帧与 $U=1$ 次向上吐字到达 $(2,1)$，最后在 $(2,1)$ 发射终止空白 $\varnothing$ 离开末帧。全部合法路径共 $\binom{T+U-1}{U} = \binom{2}{1} = 2$ 条：

1. **路径一（先吐字再换帧）**：$(1,0)\xrightarrow{\mathrm{a}}(1,1)\xrightarrow{\varnothing}(2,1)\xrightarrow{\varnothing}\mathrm{END}$，概率为 $P(\mathrm{a}\mid 1,0) P(\varnothing\mid 1,1) P(\varnothing\mid 2,1)$。
2. **路径二（先换帧再吐字）**：$(1,0)\xrightarrow{\varnothing}(2,0)\xrightarrow{\mathrm{a}}(2,1)\xrightarrow{\varnothing}\mathrm{END}$，概率为 $P(\varnothing\mid 1,0) P(\mathrm{a}\mid 2,0) P(\varnothing\mid 2,1)$。

若取具体数值：$P(\mathrm{a}\mid 1,0)=0.6,\ P(\varnothing\mid 1,0)=0.4$，$P(\varnothing\mid 1,1)=0.7$，$P(\mathrm{a}\mid 2,0)=0.5$，$P(\varnothing\mid 2,1)=0.8$，则：

| 格点坐标 $(t,u)$ | 横向入边（来自 $t-1,u$ 发射 $\varnothing$） | 纵向入边（来自 $t,u-1$ 发射 $y_u$） | 前向变量 $\alpha(t,u)$ |
|---|---|---|---|
| $(1,0)$ | 起点初始化 | — | $1.000$ |
| $(1,1)$ | — | $1.000 \times 0.6 = 0.600$ | $0.600$ |
| $(2,0)$ | $1.000 \times 0.4 = 0.400$ | — | $0.400$ |
| $(2,1)$ | $0.600 \times 0.7 = 0.420$ | $0.400 \times 0.5 = 0.200$ | $0.620$ |

再乘以末帧终止空白 $P(\varnothing\mid 2,1)=0.8$，得到 $P_{\mathrm{RNN\text{-}T}}(\mathrm{a}\mid \mathbf{X}) = 0.620 \times 0.8 = \mathbf{0.496}$，与直接相加两条路径 $0.6\times 0.7\times 0.8 + 0.4\times 0.5\times 0.8 = \mathbf{0.496}$ 逐位吻合。

在实验 `E04-03` 中，我们对 $T=3, U=2$ 格点（$\binom{4}{2}=6$ 条路径）及 $T=2, U=3$ 格点（$U>T$，共 $4$ 条路径）执行了独立暴力枚举核验，前向 DP 与暴力求和的最大对数误差不超过 $8.88 \times 10^{-16}$。


RNN-T 由三个协同网络构成，按照全书符号规范 `N1`，以 $t \in \{1,\dots,T\}$ 索引声学帧、以 $u \in \{0,\dots,U\}$ 索引已生成的文本前缀长度：

1. **转录网络（声学编码器）**：将声学特征映射为隐向量 $\mathbf{h}_t = \mathrm{Enc}(\mathbf{X})_t \in \mathbb{R}^d$。
2. **预测网络（自回归内部语言模型）**：仅依据历史非空白 token 输出语言状态 $\mathbf{g}_u = \mathrm{Pred}(\langle\mathrm{bos}\rangle, y_1, \dots, y_u) \in \mathbb{R}^d$。跳过空白把时间轴 $T$ 与文本轴 $U+1$ 彻底解耦，使编码器仅需 $O(T)$ 步、预测网络仅需 $O(U)$ 步即可广播组合成 $(T, U+1)$ 格点，避免了 $O(TU)$ 次串行递推。
3. **联合网络（Joint Network）**：在每个二维格点 $(t,u)$ 上融合声学与语言状态，经非线性激活 $\phi$（常用 $\tanh$ 或 $\mathrm{ReLU}$）投射至扩充词表 $\mathcal{V}' = \mathcal{V} \cup \{\varnothing\}$：

$$\mathbf{z}_{t,u} = \mathbf{W}_{\mathrm{out}}\,\phi\!\left(\mathbf{W}_{\mathrm{enc}}\mathbf{h}_t + \mathbf{W}_{\mathrm{pred}}\mathbf{g}_u + \mathbf{b}\right), \qquad P(k \mid t, u) = \mathrm{softmax}(\mathbf{z}_{t,u})_k \tag{4-3}$$

记 $y(t,u) \triangleq P(y_{u+1} \mid t,u)$ 为在 $(t,u)$ 发射下一个目标 token 的概率，$\varnothing(t,u) \triangleq P(\varnothing \mid t,u)$ 为发射空白换帧的概率。定义前向变量 $\alpha(t,u)$ 为从 $(1,0)$ 出发、所有到达格点 $(t,u)$ 且尚未在 $(t,u)$ 发射符号的合法前缀路径总概率。由于到达 $(t,u)$ 的最后一步只可能来自左邻 $(t-1,u)$ 的空白转移，或下邻 $(t,u-1)$ 的标签转移，二者互斥且穷尽，于是得到零跳步递推式：

$$\begin{aligned}
\alpha(1, 0) &= 1, \\
\alpha(t, u) &= \alpha(t-1, u)\,\varnothing(t-1, u) + \alpha(t, u-1)\,y(t, u-1), \qquad (t,u) \ne (1,0), \\
P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}) &= \alpha(T, U)\,\varnothing(T, U), \qquad \mathcal{L}_{\mathrm{RNN\text{-}T}} = -\ln P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}).
\end{aligned} \tag{4-4}$$

其中越界项 $\alpha(0,u) = 0$ 与 $\alpha(t,-1) = 0$。同理可定义后向变量 $\beta(t,u)$ 为从 $(t,u)$ 出发走完余下路径到达终点的总概率：

$$\begin{aligned}
\beta(T, U) &= \varnothing(T, U), \\
\beta(t, u) &= \beta(t+1, u)\,\varnothing(t, u) + \beta(t, u+1)\,y(t, u), \\
\frac{\partial \mathcal{L}_{\mathrm{RNN\text{-}T}}}{\partial P(k \mid t, u)} &= -\frac{\alpha(t, u)}{P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X})}
\begin{cases}
\beta(t+1, u), & k = \varnothing, \\
\beta(t, u+1), & k = y_{u+1}, \\
0, & \text{otherwise}.
\end{cases}
\end{aligned} \tag{4-5}$$

**后向边界与 logits 梯度直觉**：式 (4-5) 须显式配齐终态边界 $\beta(T+1, U)=1$、$\beta(T+1, u<U)=0$ 与 $\beta(t, U+1)=0$，否则末格终止空白梯度会误算为零而非 $-\alpha(T,U)/P_{\mathrm{RNN\text{-}T}}$。

经 Softmax 雅可比矩阵传导回 logits，可得 $\partial\mathcal{L}_{\mathrm{RNN\text{-}T}}/\partial z_{t,u,k} = P(k\mid t,u)\bigl[\gamma(t,u)-\xi_k(t,u)\bigr]$。

这里 $\gamma(t,u)=\alpha(t,u)\beta(t,u)/P$ 为格点占据度（$P=P_{\mathrm{RNN\text{-}T}}$），$\xi_k(t,u)=\alpha(t,u)\beta(\text{next})/P$ 仅在合法出边 $k\in\{\varnothing, y_{u+1}\}$ 上非零，且 $P(k\mid t,u)\xi_k(t,u)$ 即该边后验期望次数。训练时均在对数域以 `logaddexp` 递推 $\alpha,\beta$ 防下溢。

**索引与符号对照提示**：正文公式遵从全书符号规范 `N1`，采用 1-based 时间索引 $t\in\{1,\dots,T\}$ 与空白符 $\varnothing$；而在后文 **图 105(a)** 及 NumPy 源码 `E04-03` 中，为贴合数组下标改用 0-based 的 $t\in\{0,\dots,T-1\}$（终点 $(T-1,U)$）与空白记号 $\varepsilon$，二者仅相差坐标平移 $1$，数学结构完全等价。

**退化极限自检**：第一，考察**极速说话极限 $U > T$**——在 CTC 中路径数直接归零，而在式 (4-4) 中只要存在纵向转移，合法路径数仍为精确正整数 $\binom{T+U-1}{U} > 0$（`E04-03` 中 $T=2,U=3$ 精确给出 $4$ 条路径）。第二，考察**空标签极限 $U=0$**——所有纵向转移消失，式 (4-4) 退化为全空白连乘 $\prod_{t=1}^{T}\varnothing(t,0)$，与一维 CTC 空串似然一致。

第三，考察**显存复杂度**：联合网络需物化 $(B, T, U+1, |\mathcal{V}'|)$ 四维张量，若 $T=500, U=100, |\mathcal{V}'|=4096$，单样本 FP32 即占约 $800\ \mathrm{MiB}$。工程训练普遍采用 `k2 / Pruned RNN-T` 仅在对齐带状窗口内计算联合网络，可将显存压低十倍以上。


对照后文 **图 105(a)** 的二维格点即可直观看到，每条合法对齐路径都是从左下角走到右上角的阶梯折线：水平段消耗声学帧、竖直段输出文字。

> **本节失效边界**：标准 RNN-T 贪心解码在极端噪声或分布外静音下，可能在同一帧 $t$ 陷入连续发射非空白 token 的竖直死循环；工业实现必须配置单帧最大吐字上限（如 `max_symbols_per_step = 5`）强制跳帧。

<a name="sec-4-1-3"></a>

### 4.1.3 token 与时长联合换能器（TDT）跳帧加速

仔细观察标准 RNN-T 的阶梯路径会发现一项显著的算力浪费：在 $12.5\ \mathrm{Hz}$ 或 $25\ \mathrm{Hz}$ 的声学帧序列中，绝大多数步都在反复发射空白符 $\varnothing$，仅为了把时间指针逐帧挪过长元音或停顿。每一步都必须唤醒一次联合网络，使一次 $T$ 帧、$U$ token 的解码至少耗时 $T + U$ 次联合网络求值。

先用一个 6 帧 3 字的极小轨迹感受跳帧威力：在后文 **图 105(a)** 的 0-based 格点 $t=0\dots 5$、$u=0\dots 3$ 上识别 `"你 / 好 / 啊"`，标准 RNN-T 必须沿砖红折线逐帧向右挪空白、再向上吐字，一共走 `8` 步；而 **token 与时长联合换能器（Token-and-Duration Transducer, TDT）**（Xu et al., `arXiv:2304.06795`）允许吐字时顺带预测“该字跨几帧”，沿青绿弧线 `(0,0) → (1,1)[你, d=1] → (3,2)[好, d=2] → (5,3)[啊, d=2]` 仅用 **`3` 条斜弧**即可直达终点！

数学上，TDT 将联合网络的输出头解耦为两个条件独立的因子分布：token 分布 $P_{\mathrm{tok}}(v \mid t, u)$ 与离散跳帧时长分布 $P_{\mathrm{dur}}(d \mid t, u)$，其中跳帧步长 $d \in \{0, 1, \dots, D_{\max}\}$（典型配置 $D_{\max}=4$）：

$$P(v, d \mid t, u) = P_{\mathrm{tok}}(v \mid t, u)\cdot P_{\mathrm{dur}}(d \mid t, u) \tag{4-6}$$

转移规则随之推广：发射非空白 token $v$ 与时长 $d \ge 0$ 时，状态直接斜跳至 $(t + d, u + 1)$；发射空白符 $\varnothing$ 时则约束时长 $d \ge 1$（防止原地踏步死循环），因此其时长分布须剔除 $d=0$ 做重归一化 $P_{\mathrm{dur}}^{(\varnothing)}(d \mid t, u) = P_{\mathrm{dur}}(d \mid t, u) / (1 - P_{\mathrm{dur}}(0 \mid t, u))$（或在 $d\ge 1$ 上独立做 Softmax），随后直接横跳至 $(t + d, u)$。于是前向递推推广为对所有合法步长的求和：

$$\begin{aligned}
\alpha_{\mathrm{TDT}}(t, u) &= \sum_{d=1}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u)\, P_{\mathrm{tok}}(\varnothing \mid t-d, u)\, P_{\mathrm{dur}}^{(\varnothing)}(d \mid t-d, u) \\
&\quad + \sum_{d=0}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u-1)\, P_{\mathrm{tok}}(y_u \mid t-d, u-1)\, P_{\mathrm{dur}}(d \mid t-d, u-1)
\end{aligned} \tag{4-7}$$

式 (4-7) 以 $\alpha_{\mathrm{TDT}}(1,0)=1$ 初始化、所有越界项置零，并在吸收终帧 $T+1$（0-based 实现 `tdt_forward_logprob` 中为帧 $T$）终止，即 $P_{\mathrm{TDT}}(\mathbf{y}\mid\mathbf{X})=\alpha_{\mathrm{TDT}}(T+1, U)$。到达吸收帧既可由 $(t,U)$ 经空白跳步 $d\ge 1$ 完成，也可由 $(t, U-1)$ 经末词非空白跳步 $d=T+1-t\ge 1$ 直达，因此图 105(a) 中停在 `(5,3)` 的 3 条斜弧仍需 1 步退出（或末词取 `d=3`）方能落入吸收帧 $t=6$。

**退化极限自检**。空白符必须单独指定时长分布。如果非空白时长的概率全在零步，直接剔除零步再归一会除以零。当令 $D_{\max}=1$，并强制非空白转移取 $P_{\mathrm{dur}}(d=0)=1$、空白转移取 $P_{\mathrm{dur}}^{(\varnothing)}(d=1)=1$ 时，式 (4-7) 第一项仅留 $d=1$、第二项仅留 $d=0$，与标准 RNN-T 的式 (4-4) 逐项重合。

在 `E04-04` 中，该退化误差精确为 `0.0`。对一段 $T=100$ 帧、含 $16$ token 的话语，标准 RNN-T 需 $116$ 次联合网络求值，而 $D_{\max}=4$ 的 TDT 仅需 **$33$ 次**（减少 $71.55\%$、加速 **$3.515\times$**），且天然产出词级时间戳。这正是 NVIDIA **Parakeet-TDT** 吞吐领先的底层数学原因。不过，若时长头高估跳步 $d$ 越过短虚词起音，便会引发漏字删除，因此工业 TDT 通常限制 $D_{\max}=4$ 并施加快速发射正则。

<a name="sec-4-1-4"></a>

### 4.1.4 AED、Whisper 解剖与 Encoder–Projector–LLM 架构

与强制单调对齐的 CTC / RNN-T 不同，**注意力编码器-解码器（AED）**直接通过全局交叉注意力自回归建模目标序列：

$$P_{\mathrm{AED}}(\mathbf{y} \mid \mathbf{X}) = \prod_{u=1}^{U} P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right), \qquad \mathcal{L}_{\mathrm{AED}} = -\sum_{u=1}^{U} \ln P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right) \tag{4-8}$$

声学编码器主干经历了两代演进：**Conformer**（Gulati et al., `arXiv:2005.08100`）用两半 $0.5\times$ 前馈块一前一后夹心多头自注意力与深度可分离卷积（即“马卡龙”前馈结构），兼顾全局语义与局部音素；**FastConformer**（Rekesh et al., `arXiv:2305.05084`）在入口改用 $8\times$ 卷积下采样，将 $100\ \mathrm{Hz}$ 梅尔帧压至 $12.5\ \mathrm{Hz}$ 并提速约 $2.8\times$，可选局部窗口注意力处理数小时长音频。

工业界还广泛采用**混合 CTC/AED 联合训练** $\mathcal{L} = \lambda\mathcal{L}_{\mathrm{CTC}} + (1-\lambda)\mathcal{L}_{\mathrm{AED}}$（常取 $\lambda \approx 0.3$），借辅助 CTC 约束强制编码器保持单调对齐并稳定注意力收敛。

**深度解剖：Whisper AED 解码机制（`arXiv:2212.04356`）**。OpenAI Whisper 采用标准 Transformer 编码器-解码器，在 68 万小时（v3 扩至 500 万小时）弱监督多语音频上证明了规模效应，其工程细节包含三项标志性设计：

1. **固定 30 秒梅尔窗口**：输入 16 kHz 语音提取 80 维（v3 为 128 维）对数梅尔谱（帧移 $10\ \mathrm{ms}$，$3{,}000$ 帧），经两层步幅卷积压缩至 $50\ \mathrm{Hz}$（$1{,}500$ 帧）并叠加固定 30 秒绝对位置编码。
2. **多任务控制 token 前缀**：解码器以 `<|startoftranscript|><|lang|><|transcribe/translate|><|notimestamps|>` 统一调度语种识别、转写、英译与 20 ms 量化时间戳预测。
3. **推理防御启发式**：由于纯 AED 缺乏单调硬约束，Whisper 推理时依赖**压缩比阈值**（按 `zlib/gzip` 算字节比，如复读 20 遍 `"感谢观看"` 飙过 $8.0$，远超 $2.4$）、**无语音概率阈值** `no_speech_prob` 以及**温度退火回退**。一旦触发异常，解码器自动按 $0.0 \to 0.2 \to \dots \to 1.0$ 升温重采样。

**开放数据与配方对照**。CMU 与 ESPnet 的 **OWSM** 系列使用公开语料。**`OWSM v3.1`**（Peng 等，`arXiv:2401.16658`）采用 E-Branchformer，完整版用 151 种语言的 18 万小时音频训练。**`OWSM-CTC`**（`arXiv:2402.12654`）改用纯编码器 CTC，避免自回归错误反馈，仍需检查重复与误识别。**`OWSM v4`**（`arXiv:2506.00338`）清洗 YODAS 的语种标签与音文对齐，再与原有语料联合训练。

![图25 中文专精 ASR 同口径 CER 对比与长静音幻觉 VAD 门控效应](../figures/fig25_ch05_ctc_vs_aed_wer.png)

**三步读懂图 25**：

1. **先看左栏 `(a)` 中文同口径字错率**：横轴按 CTC / NAR-CIF / AED / Enc–LLM 依次排开（纵轴越低越准）。在强混响远场的 `WenetSpeech-meeting`（砖红斜线柱）上，通用多语 `Whisper-v3` 高达 `18.9%`，而中文专精的 `FireRed-LLM` 压低至 `4.7%`，会议错误率整整暴降 **4 倍**。
2. **再看右栏 `(b)` 连续静音幻觉风险**：横轴为连续静音或纯底噪时长（$0\sim 25\ \mathrm{s}$），越过 `10 s` 竖虚线后，无 VAD 保护的 AED（砖红实线）因交叉注意力失去声学锚点而剧烈攀升至 $80\%$ 以上，无保护 Enc–LLM（橙虚线）也升近 $50\%$。
3. **最关键的安全线在右栏底部**：`FireRedVAD 门控 + Enc–LLM`（蓝虚线）与`帧同步 CTC / RNN-T`（绿点线）**在底部几乎完全重合**，全程稳稳锁死在 `< 3%` 安全带内——说明“前端 VAD 门控”与“单调帧同步结构”均可封堵长静音幻觉。

2024～2026 年，语音识别进一步迈入 **Encoder–Projector–LLM** 范式。在看损失函数前，先追踪一段 **5 秒、16 kHz 中文语音** 穿过整条管线的张量形状变化（精确对应下方 **图 104**）：

$$\underbrace{[B,\, 80{,}000]}_{5\ \mathrm{s}\ \mathrm{PCM}} \xrightarrow{80\text{-}\mathrm{Mel},\ 10\ \mathrm{ms}} \underbrace{[B,\, 500,\, 80]}_{100\ \mathrm{Hz}} \xrightarrow{\mathrm{Enc\ Conv}\ 2\times} \underbrace{[B,\, 250,\, 1280]}_{50\ \mathrm{Hz}} \xrightarrow{4\times\ \mathrm{Concat+MLP}} \underbrace{[B,\, 63,\, d]}_{12.5\ \mathrm{Hz}}$$

这四步压缩把 $80{,}000$ 个采样点一路压成仅 $63$ 个音频特征向量（每步 $80\ \mathrm{ms}$，末尾 2 帧补齐成第 63 帧），正好与人类 5 秒说出的 $15\sim 20$ 个汉字/词处于同一数量级，随后直接拼进文本大模型前缀，以标准语言模型交叉熵训练：

$$\mathcal{L}_{\mathrm{LLM\text{-}ASR}} = -\sum_{u=1}^{U} \ln P_{\theta}\!\left(y_u \;\middle|\; \mathbf{p}_{\mathrm{ctx}},\, \mathrm{Proj}_\psi(\mathrm{Enc}_\phi(\mathbf{X})),\, \mathbf{y}_{<u}\right) \tag{4-9}$$

**SLAM-ASR**（`arXiv:2402.08846`；框架 `arXiv:2601.09385`）冻结语音编码器和大语言模型，只训练帧拼接后的投影器。投影器在两个线性层之间加入 ReLU。**Seed-ASR**（`arXiv:2407.04675`）把约 2B 参数的自监督 Conformer 每四帧的输出拼接后接入大模型。与同期大规模识别模型相比，中文公开集的字错率和英文公开集的词错率相对降幅在 $10\%\sim 40\%$ 之间。

在 `E04-05` 中，对 30 秒音频做率域核算：$100\ \mathrm{Hz}$ 梅尔谱经 $2\times$ 卷积降至 $50\ \mathrm{Hz}$（$1{,}500$ 帧），再经 $4\times$ 或 $8\times$ 适配器压缩至 $12.5\ \mathrm{Hz}$（$375$ token）或 $6.25\ \mathrm{Hz}$（$188$ token）。

![图104 Encoder-Adaptor-LLM 语音识别全链路：5 秒张量逐级降采样、三类适配器与热词 ITN 示意](../figures/fig104_concept_llm_asr_pipeline.png)

**三步读懂图 104**：

1. **沿顶栏 `① → ③` 追踪张量降采样**：5 秒 16 kHz 语音先过 `FireRedVAD` 静音门控与 80-Mel 提取 `[B, 500, 80]`，经 50 Hz 连续编码器（Whisper / SenseVoice / FastConformer）压至 `[B, 250, 1280]`；`Qwen3-ASR` 的 `180M/300M` **Audio Transformer（AuT）**则内部 `8×` 直出 `12.5 Hz`。随后第 ③ 栏适配器缩到 `[B, 63, d]`，对比三类结构：A 线性帧拼接 + MLP（相邻 4 帧首尾拼宽再线性投影）、B 滑窗 Q-Former（`0.33 s` 窗 $\times 1$ 查询压至 `~3 Hz`，`2310.13289`）、C 两层 Transformer 适配器。
2. **看第 ④ 栏与第 ⑤ 栏的上下文输出闭环**：第 ④ 栏将 `[指令 | 热词 | 音频]` 三段嵌入拼成一条序列送入冻结或 LoRA 微调的 LLM，流利解码 `"二零二六发布 Qwen3"`；第 ⑤ 栏经 `REQUIRE-ITN`（`二零二六 → 2026`）、`FORBID-ITN`（`一二三木头人` 保留不改）与标点/幻觉抑制收尾。
3. **扫一眼底栏两条工程辅线**：左下角直挂编码器的**辅助 CTC 支路** $\mathcal{L}=(1-\lambda)\mathcal{L}_{\mathrm{CE}}+\lambda\mathcal{L}_{\mathrm{CTC}}$ 用于加速对齐收敛并产出词级时间戳；右下角总结了 **native 流式 / windowed 固定窗 / accumulated 全量** 三种流式会话折中。

同时必须正视 AED 与 LLM-ASR 在超过 30 秒长音频上的两大短板——窗口切词与时间戳漂移，工业界主流解法汇于下表：

| 长音频与强制对齐系统 | 一手出处 | 长音频切分策略（数小时级） | 词级时间戳对齐机制 | 优势与适用边界 |
|---|---|---|---|---|
| **WhisperX** | Bain et al., `arXiv:2303.00747` | 神经 VAD 在自然停顿处切分并合并（$\le 30\ \mathrm{s}$），支持批量并行推理（提速约 $12\times$） | 丢弃 Whisper 自带时间戳，外挂 `wav2vec 2.0` 音素模型与动态时间规整（DTW） | 词界精度高，但须为每种目标语种准备独立音素模型 |
| **NeMo Forced Aligner（NFA）** | Rastorgueva et al., Interspeech 2023 | 基于 `FastConformer-CTC` 启用局部注意力滑窗，线性扩展至 1 小时以上音频 | 在 CTC 逐帧 logits 上执行解耦 Viterbi 强制对齐，输出词/句级时间边界 | 单调保证、工业稳健，依赖对应语种的 CTC 模型 |
| **Qwen3-ForcedAligner-0.6B** | Alibaba Qwen, `arXiv:2601.21337` | 原生支持 3～5 分钟窗口，更长音频采用带偏移追踪的分块顺序对齐 | **非自回归 LLM 槽位填充**：在转写文本中插入时间戳槽位，单次前向并行预测全部起止时刻 | 无自回归累积漂移，支持 11 种语言与批量引擎加速 |

<a name="sec-4-1-5"></a>

### 4.1.5 2025～2026 工业与开源前沿谱系（协议分栏与架构锚点）

图 26 与 `E04-05` 从[经典八集实验表 3](https://arxiv.org/html/2510.06961v1)选取六款模型。[Qwen3-ASR-1.7B-hf 模型卡](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf)上的 `5.59%` 是 2026 年 6 月七集均值，不能参加经典八集或 12 月九集排名。参见[手册 02 HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)、[手册 06 HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 及[第 15 章 §15.4](15_evaluation-benchmarks-selection.md#sec-15-4)。

**转写正确，字幕就一定对齐吗？** [Cohere Transcribe 2 的报告 §2.2](https://arxiv.org/html/2612.19230v1)（`arXiv:2612.19230v1`）把任务拆成两步。先用辅助 CTC 头在 80 ms 网格上对齐转写，再用可选的边界头在 10 ms 网格上细调起止点。中文和日文按 token 计时。网格间隔只规定可选的时间位置，实际边界误差要与人工标注比较。下表的 WER 衡量文本，吞吐还要核对硬件和测试集。

| 模型锚点（参数） | 架构路线 | 套件与 WER（% $\downarrow$） | 吞吐 $\mathrm{RTFx}$ | 商用许可与定位 |
|---|---|---|---|---|
| **Cohere Transcribe 2**（2B） | FastConformer + 轻量 AED | 9-Set: **4.97** | $8{,}718\times$（H200） | Apache-2.0，覆盖 14 语种。Nano 另列于表注 |
| **Granite 5.0 TurboCTC**（470M） | 金字塔 Conformer + CTC | 9-Set: 7.41 | **$21{,}435\times$**（H200） | Apache-2.0；极速非自回归（`2609.20104`） |
| **Qwen3-ASR-1.7B** | AuT 编码器 + Qwen3 | 9-Set: 6.15 | $836\times$（H200） | Apache-2.0，30 语与 22 中文方言（`2601.21337`） |
| **Canary-Qwen-2.5B** | FastConformer + Qwen3 | 8-Set: **5.63** | $418.28\times$（A100） | CC-BY-4.0；历史 8-Set 前沿（`L04`） |
| **Granite-Speech-3.3-8B** | Conformer + 8B LLM | 8-Set: 5.74 | $145.42\times$（A100） | Apache-2.0；旧代大模型对照（`2505.08699`） |
| **Parakeet-TDT-0.6B v2** | FastConformer + TDT | 8-Set: **6.05** | $3{,}386.02\times$（A100） | CC-BY-4.0；跳帧转写示例（`2304.06795`） |
| **Whisper-large-v3**（1.55B） | 32 编 32 解 AED | 8-Set: 7.44 | $145.51\times$（A100） | MIT；99 语经典开源基线（`2212.04356`） |

> 注：表中 12 月单卡 H200 吞吐均仅合并新版中的七个公开集计速。`Cohere Transcribe 2` 的 450M Nano 版达 $20{,}472\times$（9-Set 5.77%）；`Granite 5.0 TurboCTC` 另在论文 7-Set 报 `5.72%`（`2609.20104` 表 3）；`Parakeet-TDT v3` 与 `Canary-1B-v2`（`2509.14128`）支持 25 种语言。**Granary**（`2505.13404`）处理了约百万小时原始数据，筛出约 63.8 万小时识别伪标注。同 H200 七公开集快照下，Parakeet v3 吞吐为 `14,320×`。分集口径详见 [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)。

> **许可代码速查**：本章表格与正文中出现的 `L04`、`L21` 等四层开源许可编号与商用边界，见[第 1 章 §1.4.5 四层开源许可速查卡](01_problem-definition.md#sec-1-4-5)。

对于初学者，与其硬背数十个模型名，不如先按四大生产场景（中文与东方方言专精、超广语种覆盖、端侧低延迟与小时级会议、商业云端锚点）记住架构分工；完整开源权重谱系与源码剖析见 [HB-02 ASR、TTS 与全模态模型源码手册](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)。

<details>
<summary>📚 扩展阅读：四大生产场景 ASR 模型谱系与论文索引（按需展开）</summary>

- **中文与东方方言专精**：**FireRedASR2S**（`arXiv:2603.10420`，Apache-2.0，全栈含 `FireRedVAD/LID/Punc`）将四大中文集平均 CER 压至 `2.89%`；**SenseVoice**（`2407.04051`）兼做情感识别与音频事件检测，**Fun-ASR**（`2509.12508`）针对流式识别、语码转换与热词定制优化。另有**Dolphin**（`2503.20212`，40 东方语种）与 **GLM-ASR-Nano-2512**（低音量耳语优化）。
- **超广语种覆盖**：**Meta Omnilingual ASR**（`arXiv:2511.09690`，Apache-2.0）将 wav2vec 2.0 扩至 7B 参数，原生覆盖 **1,600+ 语种**并支持上下文少样本扩展。
- **端侧低延迟与小时级会议**：**Moonshine v1/v2**（`2410.15608` / `2602.12241`，默认 MIT，旧版非英语非流式权重有例外，v2 采用滑窗流式编码）、**X-ASR Zipformer**（纯 CPU `sherpa-onnx` 支持 `160～1920 ms` 动态切块）、**Voxtral / Voxtral Realtime**（`2507.13264` / `2602.11298`，Apache-2.0，40 分钟上下文与亚秒延迟流）以及 **VibeVoice-ASR**（`2601.18184`，MIT，7.5 Hz 单次小时级长会议，详见第 17 章）。
- **商业云端锚点**：**ElevenLabs Scribe v3**（90+ 语种，含临床专版 `Live Medical`，见第 20 章）与 **Google Chirp 3**（多语转写与日志）。

</details>

![图26 开源 ASR Legacy 8-Set 精度排名与精度-吞吐帕累托前沿对比](../figures/fig26_ch05_open_asr_frontier.png)

**三步读懂图 26**（严格同口径对应 `E04-05`）：

1. **看左栏 (a) 的六根柱**。WER 越低越好。Canary-Qwen-2.5B 的 `5.63%` 是这六款中的最低值，随后是 Granite Speech 3.3 8B 的 `5.74%` 和 Phi 4 Multimodal Instruct 的 `6.02%`。Canary 与 Whisper-large-v3（`7.44%`）相差 1.81 个百分点。
2. **看右栏 (b) 的取舍**。纵轴反转，越高越准。横轴 RTFx 取对数，越靠右批量处理越快。Canary（`418.28×`）与 Parakeet v2（`3,386.02×`）构成六款模型的前沿。Parakeet v2 的吞吐约为 Whisper-large-v3（`145.51×`）的 23.27 倍。
3. **核对灰框中的评测条件**。[Open ASR v1.18.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) 报告 Cohere Transcribe 2 的九集平均 WER 为 `4.97%`。Cohere（`8,718×`）与 Granite TurboCTC（`21,435×`）采用表注所述的单卡 H200 计速口径，不要与早期 A100 记录混排。

---

<a name="sec-4-2"></a>

## 4.2 流式转写、热词偏置、幻觉抑制与后 ASR 文本层

离线转写看平均错误率，而实时字幕与 Voice Agent 看的是首字延迟、停顿判尾、专有名词命中率以及能否过滤掉静音幻觉和脏文本。本节沿着真实流式管线的信号流向，依次拆解分块编码与端点检测、热词偏置、静音幻觉抑制以及后 ASR 文本接口四道关键防线。

<a name="sec-4-2-1"></a>

### 4.2.1 `[★★ 进阶选读]` 流式 RNN-T $(t,u)$、分块因果 LLM-ASR 与三规则端点检测

标准 Encoder–Projector–LLM 架构天然是离线的：编码器使用双向全句自注意力，大模型必须等整句投影特征全部进满 Prefill 窗口才吐出第一个词。要打破这一瓶颈，现代流式 ASR 围绕三个耦合环节协同改造：

1. **分块因果编码与状态缓存**：将双向自注意力替换为固定时长（如 $160\sim 1{,}280\ \mathrm{ms}$）的因果分块注意力，固定每块可见的历史窗口并复用 KV 缓存，使注意力总计算量随块数线性增长 $O(T)$。**CUSIDE**（`arXiv:2203.16758`）在因果块末尾递归模拟未来右上下文以弥补无前瞻损失；**SpeechLLM-XL**（`arXiv:2410.03752`）利用 CTC 强制对齐将训练文本切分到对应音频块，以 `(音频块, 对齐文本)` 交错序列驱动解码器进行长语音流式识别；**NIM4-ASR**（`arXiv:2604.18105`）进一步复用跨块中间激活以压低大模型流式 Prefill 延迟。
2. **连续积分触发（CIF）与 CTC 引导对齐**：为打通逐帧音频与逐词解码的边界，**CIF**（Dong & Xu, `arXiv:1905.11235`，也是 Paraformer 的对齐基石）为每帧预测标量权重 $\alpha_t = \sigma(\mathbf{w}^\top\mathbf{h}_t)\in(0,1)$ 并沿时间累加，每跨过阈值 $\beta_{\mathrm{cif}} = 1.0$ 即触发一次输出。

   用 5 帧极小算例一眼看穿“切分余量（fire-and-carry）”机理：设 $\alpha = [0.4,\, 0.4,\, 0.5,\, 0.4,\, 0.3]$（总和为 $2.0$，对应 2 个字）。前两帧累计 $0.4 + 0.4 = 0.8$；第 3 帧加入 $0.5$ 达到 $1.3 \ge 1.0$，此时立刻切出 $1.0 - 0.8 = 0.2$ 凑满第 1 字（$\tilde{\alpha}_{:,1}=[0.4, 0.4, 0.2, 0, 0]$）。

   随后把第 3 帧余量 $0.5 - 0.2 = 0.3$ 滚入第 2 字，再累加第 4、5 帧 $0.3 + 0.4 + 0.3 = 1.0$ 凑满第 2 字（$\tilde{\alpha}_{:,2}=[0, 0, 0.3, 0.4, 0.3]$）。由此自然写出 CIF 加权汇聚与数量对齐损失：

    $$\mathbf{c}_i = \sum_{t} \tilde{\alpha}_{t,i}\,\mathbf{h}_t, \qquad \sum_{t} \tilde{\alpha}_{t,i} = 1, \qquad \mathcal{L}_{\mathrm{qua}} = \left|\sum_{t=1}^{T} \alpha_t - U\right| \tag{4-10}$$

3. **发射策略与流式会话模式**。过早吐字可能造成字幕抖动，过晚吐字会拉高延迟。有的读写策略用**单调分块注意力（MoChA，`arXiv:2601.22779`）**动态分块。**F-DSM**（`arXiv:2610.04333`）把等待概率与文本分布分开，**X2Streaming-ASR**（`arXiv:2609.08672`）按位置学习何时提交，提交后不再回改。部署时可分别测试原生逐符号输出、固定无重叠窗口、保留已确认前缀的累积重译。比较首字延迟和最终错误率时，应注明是否允许句末精修。

流式识别还需要明确“何时判定一句话已经说完”，避免无限等待或误切停顿。纯 CPU 端侧换能器（如 `sherpa-onnx` Zipformer）广泛采用**三规则端点检测（3-Rule Endpointing）**，其判定逻辑可写成显式分段谓词（对应 `E04-06`）：

$$\mathrm{End}(s_{\mathrm{trail}}, h_{\mathrm{sp}}, d_{\mathrm{utt}}) =
\mathbb{I}\!\left[d_{\mathrm{utt}} \ge D_{\mathrm{ep},3}\right] \;\vee\;
\mathbb{I}\!\left[\neg h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},1}\right] \;\vee\;
\mathbb{I}\!\left[h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},2}\right] \tag{4-11}$$

以典型语音交互阈值 $D_{\mathrm{ep},1} = 1.8\ \mathrm{s}$、$D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$、$D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$ 为例，四类真实对话瞬间如何映射到式 (4-11) 一目了然：

| 真实对话场景 | 已出字 $h_{\mathrm{sp}}$ | 尾静音 $s_{\mathrm{trail}}$ | 句长 $d_{\mathrm{utt}}$ | 判定结果与工程用意 |
|---|---|---|---|---|
| 误唤醒后一直沉默 | 否 | $1.85\ \mathrm{s}$ | $1.85\ \mathrm{s}$ | **触发规则一**：防麦克风空等卡死 |
| 句中自然换气停顿 | 是 | $0.30\ \mathrm{s}$ | $2.40\ \mathrm{s}$ | **保持监听**：不把一句话拦腰切碎 |
| 说完短句后停顿 | 是 | $0.50\ \mathrm{s}$ | $2.60\ \mathrm{s}$ | **触发规则二**：低延迟提交 `[final]` |
| 连续 12 秒长独白 | 是 | $0.05\ \mathrm{s}$ | $12.10\ \mathrm{s}$ | **触发规则三**：强制落盘防缓存溢出 |

![图27 流式分块延迟与识别精度权衡及 RNN-T 与 TDT 跳帧解码步数对比](../figures/fig27_ch05_rnnt_streaming_latency.png)

**三步读懂图 27**：

1. **先看左栏 `(a)` 分块前瞻与错误率权衡**：在统一多块训练的 `X-ASR-zh-en`（160M Zipformer）上，灰绿阴影标出 `160～480 ms` 低延迟交互区。当分块窗口从 `160 ms` 放宽至 `Offline`，洁净 `LibriSpeech clean`（绿线）从 `3.49%` 缓降至 `2.56%`，而复杂会议 `WenetSpeech meeting`（砖红线）从 `10.47%` 大幅降至 `7.06%`，可见远场噪声更依赖右上下文。
2. **再看右栏 `(b)` RNN-T vs. TDT 解码步数随音频时长增长**：以 `25 Hz` 帧率加 `3.5 tok/s` 计，标准 RNN-T（砖红实线）在 30 秒语音上需超过 `850` 次 Joiner 评估；开启 TDT 跳帧后，$d_{\max}=2$（蓝虚线）近乎腰斩，$d_{\max}=4$（`Parakeet-TDT` 型，绿点划线）跳过冗余静音与稳态帧，**把 Joiner 解码步数直接砍掉约 `59%`**。
3. **谨记音频评测红线 #3**：任何宣称“流式实时”的系统都须同时标注算法前瞻块长（如 `160 ms` vs. `960 ms`）、端点尾静音阈值以及硬件与并发路数，避免混淆延迟口径。

<a name="sec-4-2-2"></a>

### 4.2.2 上下文热词偏置：提示词稀释、前缀树浅融合与 TCPGen

通用 ASR 在长尾专有名词（联系人姓名、新药通用名、代码标识符、企业产品线）上错误率极高。工业界按词表规模与模型底座分化出三条主要上下文偏置路线（另有流式 CTC 检词补充）：

1. **大语言模型上下文提示**：把热词列表直接写入系统提示词（如 Seed-ASR、Fun-ASR）。它零架构改动且能利用语境区分同音词，但一旦热词超过 $100\sim 500$ 条，注意力被严重稀释，不仅拖慢首字延迟，还容易诱发**无中生有的热词误触发**。
2. **前缀树约束指针与浅融合**。**CLAS**（`arXiv:1808.02480`）对偏置短语单独计算注意力。**TCPGen**（Sun et al., `arXiv:2109.00627`；图神经扩展 `arXiv:2207.00857`）把热词组织成子词前缀树。原论文式（8）的指针还含表外选项，扣除表外概率质量后才得到有效指针权重。本书用其补值 $p_{\mathrm{gen}} \in [0,1]$ 表示基座分布 $P_{\mathrm{base}}$ 的权重。指针有有效概率质量时，将合法后续符号上的概率归一化为 $P_{\mathrm{ptr}}$，否则只用基座。两路分布按下式混合。

    $$P(y_u \mid \mathbf{y}_{<u}, \mathbf{X}, \mathcal{T}) = \left(1 - p_{\mathrm{gen}}\right) P_{\mathrm{ptr}}(y_u \mid \mathbf{y}_{<u}, \mathcal{T}) + p_{\mathrm{gen}}\, P_{\mathrm{base}}(y_u \mid \mathbf{y}_{<u}, \mathbf{X}) \tag{4-12}$$

    可以把式 (4-12) 看成一只双路混合水龙头：当门控 $p_{\mathrm{gen}}=0.4$、基座模型给热词的概率仅 $0.15$、而前缀树指针给到 $0.95$ 时，两者按 $4:6$ 混匀算出 $0.6\times 0.95 + 0.4\times 0.15 = 0.63$，既抬高热词又严守概率和为 $1$。

    在纯 CTC / RNN-T 前缀束搜索中，等价的零参数轻量化版本是**前缀树浅融合加失败回滚**：每走通热词树的一个前缀 token 就预支加分 $+\beta_{\mathrm{hw}}$，但若后续跳出前缀树或在句尾未拼完完整热词，必须立即**全额退还此前预支的过渡分**。以热词 `"par"`、$\beta_{\mathrm{hw}}=0.5$ 为例对比两条路径：

    ```text
    热词前缀树： root ──p(+0.5)──▶ pa(+0.5) ──r(+0.5)──▶ [par 命中！保留 +1.5]
    失败回滚例： root ──p(+0.5)──▶ pa(+0.5) ──n(跳出树!)─▶ 立刻扣除 -1.0 → 净加成 0.0
    ```

    实验 `E04-07` 用 3 帧玩具例清晰揭示了偏置权重的双刃剑效应：

    - **中等偏置 $\beta_{\mathrm{hw}}=0.5$**：在发音含糊的 `"bar / par"` 片段中成功挽救热词 `"par"`（token `[1, 2, 3]`），同时在清晰的非热词 `"bar"`（token `[4, 2, 3]`）上保持零误触发。
    - **过度偏置 $\beta_{\mathrm{hw}}=2.0$**：总加成 $3 \times 2.0 = 6.0$ 压倒了声学对数似然差 $\ln(0.89/0.04) \approx 3.10$，导致清晰说出的 `"bar"` 被强行篡改为热词 `"par"`。

3. **大词表热词检索与校准**。Kong 等（`arXiv:2512.21828`）用跨模态检索器 GLCLAP 从词库中召回与音频相关的前 $K$ 个候选词，写入提示。训练时采用文中称为 GRPO 的方法，同时奖励热词匹配和整体识别准确性。强化学习详见第 13 章与附录 C `§23.1`。另一条路线是**流式 CTC 检词**（`arXiv:2605.18222`），跨块延续尚未结束的关键词路径，只提交已稳定的片段，可配合 CTC 或 RNN-T 解码。

<a name="sec-4-2-3"></a>

### 4.2.3 `[★★ 进阶选读]` 静音幻觉机理、注意力探针与幻觉空间投影

Koenecke 等人在 **Careless Whisper**（`arXiv:2402.08021`，ACM FAccT 2024）中对 AphasiaBank 的失语症组与对照组语音进行转写。约 $1\%$ 的转写含有录音里并不存在的短语或整句。研究者将约 $38\%$ 的幻觉标为明确有害，包括虚构关联或冒称权威。非发声时间占比较高的说话人更容易遇到幻觉。这里的发生率按研究样本整体统计。

可以从三个角度排查非语音幻觉。首先，声学依据薄弱时，可检查解码器是否过度依赖已生成文本。其次，**Calm-Whisper**（Wang et al., `arXiv:2505.12969`）在 Whisper-large-v3 的 20 个解码器自注意力头编号中选出 1、6、11。联合屏蔽后，UrbanSound8K 幻觉率从 $99.97\%$ 降至 $24.10\%$，但 LibriSpeech test-clean 词错率从 $2.12\%$ 升至 $3.57\%$。最后，若静音被编码成高度重复的帧，可检查**归纳头**是否在按 `[A][B]…[A] → 预测 [B]` 的模式续写。

针对上述机理，生产与前沿界形成了三层递进防线：

1. **前端 VAD 门控与局部头微调**：在一切 AED / LLM-ASR 之前串联轻量化神经 VAD（如 Silero VAD、FSMN-VAD 或 FireRedVAD）切除长静音，并在噪声段关闭跨窗历史提示 `condition_on_previous_text=False`。若需保留单模型能力，Calm-Whisper 冻结 $99\%$ 以上参数，仅对定位出的 3 个异常自注意力头用平衡非语音数据微调，在正常语音 WER 变化很小的情况下抑制静音幻觉。
2. **推理期注意力探针与噪声置信度校准**：Waldendorf 等人（Findings ACL 2026）基于解码期实时注意力分布构造轻量探针，包括落于音频键上的注意力质量占比 $\mathrm{AUDIORATIO}$ 与归一化音频注意力熵 $\mathrm{AUDIOENTROPY}$：

    $$\begin{aligned}
    \mathrm{AUDIORATIO} &= \sum_{j \in \mathcal{A}} w_j, \qquad \tilde{p}_j = \frac{w_j}{\mathrm{AUDIORATIO}}, \\
    \mathrm{AUDIOENTROPY}_{\mathrm{norm}} &= -\frac{1}{\ln |\mathcal{A}|}\sum_{j \in \mathcal{A}} \tilde{p}_j \ln \tilde{p}_j
    \end{aligned} \tag{4-13}$$

    当正常发声时，注意力高度聚焦在对应音频帧（`E04-08` 中 $\mathrm{AUDIORATIO}=0.84$、归一化熵 $0.7076$）；一旦跌入静音幻觉，注意力逃离音频且在音频键上近乎均匀铺开（$\mathrm{AUDIORATIO}$ 骤降至 $0.12$、归一化熵升至 $1.0000$），探针即可实时拦截或触发重解码。同时，低信噪比下端到端 ASR 往往对错误 token 给出 $>0.7$ 的虚高概率，需配合选择性温度校准降低期望校准误差（ECE，见后文 **图 28(b)**），避免下游对话系统盲信高置信度误识。

3. **免训练表示干预——幻觉空间投影（Hallucination Space Projection）**：先用二维几何建立直觉——假如在平面里 $x$ 轴代表“静音胡言方向” $\mathbf{u}=(1,0)^\top$、$y$ 轴代表“真实语音方向”，那么对隐向量 $\mathbf{h}=(3, 4)^\top$ 执行正交投影 $\mathbf{h} - (\mathbf{u}^\top\mathbf{h})\mathbf{u} = (3,4)^\top - (3,0)^\top = (0,4)^\top$，就是精准扣掉 $x$ 轴上的幻觉影子、原封不动保留 $y$ 轴的纯净语音。在 Whisper 投影研究（`arXiv:2609.04561`）中，非语音标定样本分成产生幻觉与正确输出空串两组。在选定解码层将两组隐状态配对相减，构成差分矩阵 $\mathbf{H}_{\mathrm{cal}} \in \mathbb{R}^{N_{\mathrm{cal}} \times d}$，经奇异值分解取前 $r$ 个右奇异向量组成正交基 $\mathbf{U} \in \mathbb{R}^{d \times r}$（$\mathbf{U}^\top \mathbf{U} = \mathbf{I}_r$），下式取投影强度为 1，将隐状态投到正交补上。

$$\mathbf{P}_{\perp} = \mathbf{I}_d - \mathbf{U}\mathbf{U}^\top, \qquad \mathbf{h}' = \mathbf{P}_{\perp}\mathbf{h} = \mathbf{h} - \mathbf{U}\!\left(\mathbf{U}^\top\mathbf{h}\right) \tag{4-14}$$

**正交投影性质自检**：由 $\mathbf{U}^\top\mathbf{U}=\mathbf{I}_r$ 可直接展开验证幂等性 $\mathbf{P}_\perp^2 = \mathbf{I}_d - 2\mathbf{U}\mathbf{U}^\top + \mathbf{U}(\mathbf{U}^\top\mathbf{U})\mathbf{U}^\top = \mathbf{P}_\perp$，以及彻底清零性 $\mathbf{U}^\top\mathbf{h}' = \mathbf{U}^\top\mathbf{h} - (\mathbf{U}^\top\mathbf{U})\mathbf{U}^\top\mathbf{h} = \mathbf{0}$。

在论文的非语音基准上，全程投影和门控投影分别使平均幻觉率相对下降 **$92.21\%$** 和 **$88.05\%$**。门控投影在 LibriSpeech 上仍使词错率上升 0.33～4.39 个百分点。另一项工作用稀疏自编码器引导音频编码器（`arXiv:2606.07473`，原理见第 7 章）。`E04-08` 的玩具例将两类分量设为正交，因而投影后幻觉子空间能量由 $2.4620$ 降到 `0.0`，语音能量保留率达 **$100.0\%$**。

**[合成机理听觉示意]** 下面提供本节配套的 3 段确定性合成试听音频，由 [`generate_ch05_audio.py`](../codes/chapters/ch05/examples/generate_ch05_audio.py) 生成，同组共享统一导出增益 `0.9308`（未经逐文件峰值归一化，试听前请先调低设备音量）：

| 试听音频（2.56 s，16 kHz 单声道，共享增益 0.9308） | RMS / Peak（dBFS） | 精确时间戳听辨提示（戴耳机体验更佳） |
|---|---|---|
| [ch05_clean_speech_sim.wav](../codes/chapters/ch05/audio/ch05_clean_speech_sim.wav) | $-16.08$ / $-3.12$ | `0.10–2.46 s` 依次听清 5 个低基频音节（$f_0\approx 122\ \mathrm{Hz}$），留意每段起首 `25 ms` 轻微清辅音爆破与音节间干净停顿 |
| [ch05_noisy_snr5_sim.wav](../codes/chapters/ch05/audio/ch05_noisy_snr5_sim.wav) | $-14.86$ / $-1.41$ | 全段信噪比 $+5.0\ \mathrm{dB}$ 带限噪底；重点听 `0.52–0.58 s` 与 `0.98–1.12 s` 间隙如何被底噪填满、轻辅音起音被掩蔽 |
| [ch05_silence_halluc_trigger.wav](../codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav) | $-22.89$ / $-3.05$ | 仅 `0.08–0.56 s` 有短音节，随后 **`0.56–2.56 s` 长达 2 秒**仅剩极微弱 60/120 Hz 工频底噪（0.70～2.56 s 有效电平 `-49.31 dBFS`），模拟无 VAD 时 AED 失锚幻觉区 |

> **复算信噪比**。把带噪波形减去干净波形得到噪声。全段 2.56 s 的信噪比为 5.00 dB。仅合并 0.10～0.52、0.58～0.98、1.12～1.56、1.64～2.04、2.12～2.46 s 五段音节窗口后约为 6.00 dB。第三段的微弱嗡声用于测试静音幻觉，是否出现错误转写还需运行识别器。

**真实人声连读与弱读感知基线（LibriVox，Public Domain Mark 1.0）**

> 佩戴耳机试听前请先将音量调至舒适档位。以下两条截取自 LibriVox `sestinas_1808_librivox`（[`001`](https://archive.org/download/sestinas_1808_librivox/sestinas_001_various_64kb.mp3) 与 [`002`](https://archive.org/download/sestinas_1808_librivox/sestinas_002_various_64kb.mp3)）的真实朗读片段（详见 [`MANIFEST.json`](../assets/audio/real_voice/MANIFEST.json)），用于对照上方合成机理音，观察自然协同发音、功能词弱读与呼吸停顿如何挑战 CTC 贪心解码与语言模型上下文纠错。

| 真实人声片段（2.4 s，16 kHz 单声道） | 来源偏移与许可 | 听觉声学线索 | 对 ASR 解码的挑战 |
|---|---|---|---|
| [rv_001_80.wav](../assets/audio/real_voice/rv_001_80.wav) | `sestinas_001`，偏移 `80 s`（PD Mark 1.0） | 自然连读、辅音弱化与句间呼吸停顿 | 无语言模型约束的 CTC 贪心解码易出现边界粘连或漏字 |
| [rv_002_20.wav](../assets/audio/real_voice/rv_002_20.wav) | `sestinas_002`，偏移 `20 s`（PD Mark 1.0） | 非重读功能词弱读与语速微变 | 依赖上下文语言模型先验与长窗注意力消歧同音词 |

<a name="sec-4-2-4"></a>

### 4.2.4 后 ASR 文本层：DF-ASR 语义感知 ITN、标点恢复与 LCP 稳定器

生产语音智能体的大量故障并不出在声学模型，而出在 ASR 输出与下游大语言模型之间的**后 ASR 文本接口**。这一薄层承担三项核心职责：

1. **语义感知逆文本归一化（ITN）与禁转区间保护**：声学识别天然输出口语形式（`"二零二六年十二月七日下午三点半"`），而下游工具调用、账单检索与字幕阅读需要规范书面形式（`"2026年12月7日下午3:30"`）。传统基于加权有限状态机（WFST，如 WeTextProcessing / NeMo Sparrowhawk）的规则引擎速度快、可解释，却难以分辨上下文歧义。**DF-ASR**（Zhang et al., `arXiv:2609.02901`）确立了 **`REQUIRE-ITN` 与 `FORBID-ITN` 协议**：日期、金额、百分比与时刻必须格式化，而成语（`"一心一意"`）、约数（`"三五个人"`）与惯用词（`"万一"`）属于禁转保护区间。实验 `E04-11` 中，朴素数字转换器会把 `"三五个人花了三百五十元"` 错改成 `"35个人花了350元"`，开启 `FORBID-ITN` 门控后双指标均达 **`100%`**。面向实时场景，Read-Tag-Write 流式神经 ITN（`arXiv:2610.19492`）进一步实现了增量格式化。
2. **流式部分结果稳定器**。在最近 $W$ 条识别假设组成的队列 $\mathcal Q_t$ 内，$\mathrm{cnt}_W$ 统计完整字符串出现次数。相同前缀、不同尾部的两条假设各自计票。某个整串达到 $m_{\mathrm{vote}}$ 票即可成为候选，窗口满后再加入按字符求得的最长公共前缀，空格也算字符。只考虑能延续已提交内容的候选，按长度、票数、最近出现位置依次择优。取 $W=m_{\mathrm{vote}}=2$ 就得到 LocalAgreement-2。

    $$\mathbf{c}_t = \arg\max_{\mathbf{p} \in \mathcal{C}_t,\, \mathbf{c}_{t-1} \preceq \mathbf{p}} |\mathbf{p}|, \qquad \mathcal{C}_t = \left\{\mathbf{c}_{t-1}\right\} \cup \left\{\mathbf{s} : \mathrm{cnt}_W(\mathbf{s}) \ge m_{\mathrm{vote}}\right\} \cup \left\{\mathrm{LCP}(\mathcal{Q}_t) : |\mathcal Q_t|=W\right\} \tag{4-15}$$

    其中 $\preceq$ 表示前缀关系。下表以 `LocalAgreement-2`（$W=2, m_{\mathrm{vote}}=2$）视角追踪前 5 步真实流式抖动，直观展示“已提交区为何纹丝不动”：

    | 步 $t$ | 原始假设 $\mathbf{h}_t$ | 滑窗队列 $\mathcal{Q}_t$（$W=2$） | $\mathrm{LCP}(\mathcal{Q}_t)$ | 已提交前缀 $\mathbf{c}_t$ | UI 可改写预览尾 |
    |---|---|---|---|---|---|
    | 1 | `今天` | `[今天]` | 队列未满 | `""` | `今天` |
    | 2 | `今天天` | `[今天, 今天天]` | `今天` | **`今天`** | `天` |
    | 3 | `今天甜气`（闪回！） | `[今天天, 今天甜气]` | `今天` | **`今天`**（零回退！） | `甜气` |
    | 4 | `今天天气` | `[今天甜气, 今天天气]` | `今天` | **`今天`** | `天气` |
    | 5 | `今天天气不` | `[今天天气, 今天天气不]` | `今天天气` | **`今天天气`** | `不` |

    记单步擦除字符数 $e_t = |\mathbf{h}_{t-1}| - |\mathrm{LCP}(\mathbf{h}_{t-1}, \mathbf{h}_t)|$、闪烁率 $\frac{1}{T-1}\sum_{t=2}^{T}\mathbb{I}[e_t>0]$。实验 `E04-09` 在 11 步轨迹上运行 $W=4, m_{\mathrm{vote}}=2$ 稳定器，将原始流的 $4$ 次回退、$7$ 字擦除全部清零。

    确认滞后上界为 $(W-1)\Delta t_{\mathrm{hop}}$，多数票 $m_{\mathrm{vote}}$ 提前命中时可进一步缩短；对英文等空格分词文字，纯字符 LCP 易截断出半个残词（如 `"today t"`），工程管线须回退对齐到前一个空格（词级 LocalAgreement-$n$）。

3. **标点恢复、逐字口语保真与中文字块叠字清洗**：自发口语中的停顿与疑问语调需轻量标点模型补全句界。临床听写与口语评测常需完整保留填充词与口吃，**CrisperWhisper**（`arXiv:2408.16589`；v2.0 `arXiv:2607.18934`）支持可控逐字时间戳（核查 `L21`：代码 **MIT**，标准权重为非商用研究许可）。此外，流式分块接缝处易产生无意义单字口吃（如 `"我我我想想查查电电脑"`），维护 `SAFE_REDUPLICATION_CHARS` 白名单放行 `"爸爸"`、`"妈妈"`、`"慢慢"`、`"看看"`、`"谢谢"` 等合法叠词并折叠非法连字，`E04-10` 精准还原干净文本。

> **跨章桥接（ASR 强制对齐 → 第 5 章 §5.4.4 `CAPT / CTC-GOP` 发音诊断）**：前两节建立的 CTC 前向-后向动态规划与强制对齐工具，也是**计算机辅助发音评测（CAPT）**的声学引擎。无切分 **`GOP-SF`**（`arXiv:2507.16838`）的完整推导与实验 `E05-17` 安排在[第 5 章 §5.4.4](05_tts-speech-generation.md#sec-5-4-4)，读者可在学完本章后直接跳转对照。

![图28 流式部分结果稳定器闪烁抑制与滞后权衡及噪声 ASR 置信度校准可靠性曲线](../figures/fig28_ch05_post_asr_stabilizer.png)

**三步读懂图 28**：

1. **先看左栏 `(a)` 稳定器闪烁率与滞后的双纵轴权衡**：左锈红轴为前缀回退闪烁率（越低越稳），右蓝轴为平均显示滞后（越低越快）。不加稳定器（`W=1`）虽有 `0 ms` 滞后，却高达 `24.3%` 闪烁；启用双帧 LCP（`W=2, k=2`）即把闪烁暴压至 `5.2%`（代价 `57 ms`）；而 `sherpa-mic` 配置（`W=4, k=2`）以仅 `50 ms` 滞后将闪烁压到 `3.0%`。
2. **再看右栏 `(b)` 噪声 ASR 过自信与置信度校准可靠性曲线**：横轴为 ASR 输出置信度 $\hat{p}$，纵轴为经验 token 正确率，灰点线 $y=x$ 为完美校准基准。噪声下的未校准红线严重下沉（`ECE = 0.110`），红阴影揭示了**低信噪比过自信间隙**——模型报出 `0.85` 高置信度时真实正确率仅约 `0.65`，极易触发下游 Agent 误调用工具。
3. **关注绿虚线的校准收益**：引入选择性温度校准后，绿线几乎严丝合缝贴回 $y=x$ 对角线，**`ECE` 由 `0.110` 骤降至 `0.008`**（压缩超 13 倍），使后端可以放心依据置信度阈值决定澄清追问还是直接执行。

![图105 二维 RNN-T 格点与 TDT 跳帧转移及流式防闪烁稳定器与三规则端点架构示意](../figures/fig105_concept_rnnt_lattice_stabilizer.png)

**三步读懂图 105**：

1. **先看左栏 `(a)` 0-based 二维格点上的 `"你 / 好 / 啊"`**：横轴为声学帧 $t=0\dots 5$，纵轴为已吐出字符 $u=0\dots 3$。砖红折线是标准 RNN-T，必须沿空白符 $\varepsilon$ 逐帧向右挪步再向上吐字（共 `8` 步）；青绿弧线是 TDT，通过 `(你, d=1) → (好, d=2) → (啊, d=2)` 仅用 **`3` 条跳帧弧**直达右上终点，提速 $2\sim 5\times$。
2. **再看右栏 `(b)` 上中两级流式文本稳态管线（`① → ②`）**：`①` 每 `100 ms` 麦克风块经 Zipformer Beam（`paths=8`）进入 4 帧滑窗队列 `[今天天, 今天, 今天, 今天]`，通过多数票/LCP 剔除首帧闪烁；`②` 送入中文口吃清洗器，把异常口吃 `今今天天` 折成 `今天`，同时依托叠词白名单（`妈 / 爸 / 慢 / 刚 / 看`）完整保留合法重叠词。
3. **最后看右栏底部 `③` 三规则端点触发器**：与式 (4-11) 一一对应——无词静音 $\ge 1.8\ \mathrm{s}$（防空等卡死）、出词静音 $\ge 0.45\ \mathrm{s}$（低延迟切句）、单句时长 $\ge 12.0\ \mathrm{s}$（防独白溢出），任意命中即提交 `[final]` 并清空缓存（VAD、幻觉抑制与 ITN 链路见前文 **图 104**）。

---

<a name="sec-4-2-5"></a>

### 4.2.5 多语种句内语码转换（Code-Switching）、BPE 膨胀与混合错误率对齐

在中英双语日常对话与全球多语种落地中，语音识别与后处理层还会遭遇**文本 BPE 生育率（Fertility）失衡**与**单语解码先验劫持**的双重冲击。记语种 $L$ 平均每个实义词切分出的子词数为 $\Phi_L$、自然语速为 $r_w$（词/秒）、离散语音帧率为 $f_r$（$\mathrm{Hz}$），并设一句总词数 $N_{\mathrm{tot}}$（剔除 $u_{\mathrm{ind}}$ 个标点数字后各语种词数为 $w_l$），则**声文 token 长度比** $\rho_{\mathrm{a/t}}(L)$ 与**语码混合指数（CMI）**定义为：

$$\rho_{\mathrm{a/t}}(L) = \frac{f_r}{r_w\,\Phi_L}, \qquad \mathrm{CMI} = 100 \times \left(1 - \frac{\max_{l} w_l}{N_{\mathrm{tot}} - u_{\mathrm{ind}}}\right) \tag{4-16}$$

以 $f_r = 12.5\ \mathrm{Hz}$、$r_w = 3.0$ 词/秒核算（练习 `E04-19`）：英语（$\Phi = 1.25$）声文比为 $3.3333$；8 词中英混说句“我们 明天 sync 一下 这个 PR 的 timeline”（5 中 3 英，$\mathrm{CMI} = 37.5\%$，$\Phi = 1.95$）降至 $2.1368$；低资源约鲁巴语（$\Phi = 3.80$，$3.04\times$）骤降至 $1.0965$，击穿按英语硬编码的交错步调。

式 (4-16) 的退化极限也很清晰：纯单语句 $\mathrm{CMI}=0\%$，双语等比混说达 $50\%$，均匀 $K$ 语混说上限为 $100(1-1/K)\%$。

更隐蔽的故障发生在自回归融合解码阶段：句内嵌入英文词 `sync` 时，其声学对数似然 $-1.20$ 高于中文近音词“星克”的 $-2.60$，声学差 $\Delta_{\mathrm{ac}}=+1.40$。若锁死单语中文语种识别（LID）先验（英文 $-5.40$、中文 $-1.40$，$\Delta_{\mathrm{LM}}=-4.00$），融合边际 $\Delta s(\gamma) = 1.40 - 4.00\gamma$ 在 $\gamma_{\mathrm{crit}} = 0.35$ 处翻转，故 $\gamma=0.65$ 时英文总分 $-4.71$ 反被中文谐音 $-3.51$ 逆转。

引入轻量帧级语种预测头的**语言对齐损失（LAL）**在切换帧松绑单语先验，使 $\Delta_{\mathrm{LM}}=+0.30>0$ 从而对所有 $\gamma\ge 0$ 保持正边际；但面对 `"PR"`、`"bug"` 等单音节借词时，1～2 帧的语种检测滞后仍可能错失切点。评测时配合中文字＋英文词**混合错误率（MER）**与**语义感知错误率（SAER，`arXiv:2506.00087`）**构成闭环：

$$s_{\mathrm{LAL}}(y_u) = \ln P_{\mathrm{ac}}(y_u \mid \mathbf{X}) + \gamma \ln P_{\mathrm{LM}}\!\bigl(y_u \mid \mathbf{y}_{<u},\ \hat{l}_{t(u)}\bigr), \qquad \mathrm{MER} = \frac{N_{S,\mathrm{zh+en}} + N_{D,\mathrm{zh+en}} + N_{I,\mathrm{zh+en}}}{N_{\mathrm{char,zh}} + N_{\mathrm{word,en}}} \tag{4-17}$$

![图80b 三语种 12.5 Hz 音频与 BPE 文本 token 长度比及 LAL 声学语种对齐边际翻转](../figures/fig80b_ch18_codeswitch_bpe_lal.png)

读图 80b 左右单轴对照：（a）约鲁巴语 $3.04\times$ BPE 碎片化将声文长度比压低三倍，令解码步数同幅膨胀；（b）无 LAL 时英文词相对中文谐音边际为 $-1.20$（落入浅红误改区），接入帧级 LAL 后翻正至 **$+1.595$**（净增 $+2.795$），无需重训静态 BPE 词表即可守住句内语码切换。练习 `E04-20` 进一步对比了式 (4-17) 的 MER 与纯空格切词 WER 的失真幅度；低码率声调 $f_0$ 保真与跨语种同传配音主线分别衔接[第 3 章 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4) 与[§4.3](#sec-4-3)。下表汇总 2023～2026 多语种、方言与语码转换核心基座与评测基准：

| 代表模型或语料基准 | 出处与年份 | 语种与混语覆盖 | 核心机制与工程定位 |
|---|---|---|---|
| **Meta MMS / Omnilingual ASR** | `2305.13516` / `2511.09690` | **1,100+ → 1,600+ 语种** | 自监督底座 + 轻量适配器，`omniASR` 将开放权重识别推过千六语种门槛 |
| **SenseVoice / Qwen3-ASR** | `2407.04051` / `2601.21337` | 50+ 语种及数十汉语方言 | SenseVoice 极速非自回归联合 SER/AED；Qwen3-ASR 覆盖粤语、川渝、吴闽方言 |
| **ASCEND / CS-Dialogue / SwitchLingua** | `2112.06223` / `2502.18913` / `2506.00087` | 中英自发混说与多语切换 | 前两套中英对话分别为 10.62 和 104 小时。SwitchLingua 的文本覆盖 12 种语言，并提出兼顾语义与形式的 `SAER` |
| **FLEURS / AfriSpeech-MultiBench / IndicVoices-R / MERaLiON** | `2205.12446` / `2511.14255` / `2409.05356` / `2412.09818` | 多语与地区口音 | 依次为 102 语种平行语料、非洲口音英语评测、面向印度 22 种语言的合成训练语料、新加坡多语语音文本模型 |


<a name="sec-4-3"></a>

## 4.3 [★★ 进阶选读] 语音翻译、同声传译与等时配音：SeamlessM4T、AlignAtt、Hibiki 与 Seed-LiveInterpret 2.0

跨语种实时交流要求系统把源语言语音翻译为目标语言文本（**S2TT**）或直接合成为目标语言语音（**S2ST**），并且在说话人尚未讲完一整句时即开始边听边译（**同声传译，Simultaneous Interpretation**）。本节系统展开同声传译策略、工业级旗舰架构、等时配音与跨语种音色保真，衔接[第 3 章 §3.3.4 的声调坍塌](03_neural-codecs-tokenizers.md#sec-3-3-4)与[§4.2.5 的语码转换](#sec-4-2-5)。

<a name="sec-4-3-1"></a>

### 4.3.1 级联瓶颈与端到端离散单元 / 延迟流演进

传统语音翻译采用三级级联 `ASR → 文本机器翻译（MT）→ TTS`，优势是模块化且能直接复用最强文本大模型，却存在三项结构性短板：

1. **不可逆误差传播**：前端 ASR 漏掉否定词或误识专有名词后，后端文本翻译无法从原始波形找回真相。
2. **副语言信息归零**：纯文本中间瓶颈彻底剥离了源说话人的音色、语速、重音、反讽语调与停顿节奏。
3. **三段缓冲延迟叠加**：ASR 端点等待、MT 整句重排与 TTS 起播缓冲串联相加，使端到端滞后轻松突破 $3\sim 5\ \mathrm{s}$。

为突破级联瓶颈，2023～2026 年相继演化出两条端到端主线。第一条是 **UnitY2 直接离散单元路线**（以 Meta **SeamlessM4T v2** 为代表），编码源语音后先解码目标文本作语义锚点，再经非自回归文本-单元解码器预测离散语音单元送入声码器。

第二条是**多流自回归路线**。继 Google **AudioPaLM**（`arXiv:2306.12925`）之后，Kyutai **Hibiki**（`arXiv:2502.03382`）用同一主干处理源语音、目标文本与目标语音。下图是时序示意。Mimi 声学码本相对首层错开两帧，即 160 ms。实际译语还要等待源语上下文，论文表 2 在法英 CVSS-C 测试集上报告的长度自适应平均滞后为 3.4 秒。

```text
三级级联 : [======= 等整句 ASR (1.5s) =======]──▶[MT (0.8s)]──▶[TTS 起播 (0.9s)]  总滞后 3~5 s
Hibiki  : 源音频流  [a1][a2][a3][a4][a5]... (80 ms/步)
          目标文本      [t1][t2][t3][t4]... (错位滞后)
          目标语音          [y1][y2][y3]... (码本间错位 2 帧 = 160 ms，解码前复位)
```

<a name="sec-4-3-2"></a>

### 4.3.2 `[★★ 进阶选读]` Wait-$k$ 策略、AL 负延迟漏洞与 LAAL 精确推导

同声传译的每一微步都在做二元决策：**继续听（READ）**更多源语块以换取上下文确定性，还是**立即说（WRITE）**下一个目标词以压低延迟。下面推导经典固定策略 **Wait-$k$** 与业界核心延迟指标 **AL / LAAL**。

把同传译员想象成一位紧跟演讲者脚步的速记员：如果演讲者刚说完第 $k$ 个词组，译员就开始按“说一词、听一词”的节奏跟读，这就是 **Wait-$k$**。然而，不同语言的语序天生错位——日语、德语、韩语常把关键动词放在句尾（SOV），而英语和中文需要把动词放在句首之后（SVO）。如果 $k$ 太小，译员还没听见动词就被迫开口，只能凭概率瞎猜；如果 $k$ 太大，听众又要干等好几秒。更微妙的是，如何公平地给不同快慢、不同译文长度的系统打延迟分？如果公式设计有漏洞，一个乱吐废话（过生成）或提前截断（欠生成）的劣质系统反而能刷出“负延迟”高分。


先看语序盲区（对应 `E04-12`）：以一句真实的 6 块日→英同传为例——日语 SOV 源句为 `1:私は / 2:昨日 / 3:公園で / 4:友達と / 5:映画を / 6:見ました`，关键动词 `見ました` 藏在**第 6 块**；而英语 SVO 译文 `1:I / 2:watched / 3:a movie / 4:with my friend / 5:at the park / 6:yesterday` 必须在**第 2 步**吐出 `watched`。设每块时长 $320\ \mathrm{ms}$，按 Wait-$k$ 规则，目标第 $t$ 步可见源前缀为 $g(t) = \min(t + k - 1, |\mathbf{X}|)$：

- 当 $k=1$ 时，$g(2) = 2 < 6$（只听见“我 昨天”，盲猜动词）；
- 当 $k=3$ 时，$g(2) = 4 < 6$（听完“在公园和朋友”，依然没听见第 6 步动词）；
- 直到 $k=5$ 时，$g(2) = 6$ 才终于看见句尾动词 `見ました`，但首词延迟已飙升至 $5 \times 320 = \mathbf{1{,}600\ \mathrm{ms}}$。

再手算一组拆解 `AL` 漏洞的精确算例（对应 `E04-13`）。设源音频总长 $|\mathbf{X}| = 10\ \mathrm{s}$，标准参考译文长 $|\mathbf{y}^*| = 10$ 词，理想参考速率为 $\gamma_{\mathrm{ref}} = |\mathbf{y}^*|/|\mathbf{X}| = 1.0\ \mathrm{word/s}$：

1. **过生成漏洞（攻破 $\mathrm{AL}_{\mathrm{ref}}$）**：某模型胡乱啰嗦输出 $|\mathbf{y}| = 20$ 词，按每 $0.5\ \mathrm{s}$ 一词均匀发射，$d(t) = 0.5t$（$t_{\mathrm{cut}} = 20$）。按参考长度速率 $\gamma_{\mathrm{ref}}=1.0$ 算，$\mathrm{AL}_{\mathrm{ref}} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - (t-1)) = 1 - 0.5 \times 10.5 = \mathbf{-4.25\ \mathrm{s}}$，荒谬地奖励了啰嗦模型。
2. **欠生成漏洞（攻破 $\mathrm{AL}_{\mathrm{hyp}}$）**：某模型偷懒截断只输出 $|\mathbf{y}| = 5$ 词，$d(t) = [1,2,3,4,5]\ \mathrm{s}$（$t_{\mathrm{cut}} = 5$）。若改按假设长度速率 $\gamma_{\mathrm{hyp}} = 5/10 = 0.5\ \mathrm{word/s}$ 算，$\mathrm{AL}_{\mathrm{hyp}} = \frac{1}{5}\sum_{t=1}^{5}(t - 2(t-1)) = \frac{1}{5}(1+0-1-2-3) = \mathbf{-1.00\ \mathrm{s}}$，反过来奖励了漏译模型。
3. **LAAL 对这两例的修正**：改取 $\gamma^* = \max(|\mathbf{y}|, |\mathbf{y}^*|) / |\mathbf{X}|$。在过生成案中 $\gamma^* = 20/10 = 2.0$，代入得 $\mathrm{LAAL} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - 0.5(t-1)) = \mathbf{+0.50\ \mathrm{s}}$；在欠生成案中 $\gamma^* = 10/10 = 1.0$，代入得 $\mathrm{LAAL} = \frac{1}{5}\sum_{t=1}^{5}(t - (t-1)) = \mathbf{+1.00\ \mathrm{s}}$。两例均恢复为正值。


**Wait-$k$ / STACL**（Ma et al., `arXiv:1810.08398`）用源前缀限制每步预测可见的信息。后续研究在多个 $k$ 值下训练同一模型（`arXiv:2005.08595`）。另一种方法 DaP（`arXiv:2310.14853`）冻结翻译模型，依据未来信息可能引起的译文分布变化决定读写。记号上本节遵从 STACL / SimulEval 惯例，以 $t$ 索引目标词序，下节 `§4.3.3` 再用 $(i,j)$ 区分目标词与源帧；下面写出固定等待策略的条件概率。

$$g_{\mathrm{wait}\text{-}k}(t) = \min\!\left(t + k - 1,\; |\mathbf{X}|\right), \qquad P(\mathbf{y} \mid \mathbf{X}) = \prod_{t=1}^{|\mathbf{y}|} P\!\left(y_t \;\middle|\; \mathbf{y}_{<t},\, \mathbf{x}_{\le g(t)}\right) \tag{4-18}$$

对于任意同传策略，记 $d(t)$ 为输出第 $t$ 个目标词时已读入的源语音累计时长，截断步 $t_{\mathrm{cut}}(|\mathbf{X}|) = \min\{t \in \{1,\dots,|\mathbf{y}|\} : d(t) \ge |\mathbf{X}|\}$（未读完则取 $|\mathbf{y}|$）。首次读完源句后必须截断求和：超过 $t_{\mathrm{cut}}$ 时 $d(t)$ 锁死在 $|\mathbf{X}|$ 而 $(t-1)/\gamma^*$ 仍线性增长，继续累减会错误奖励句末倾倒译文。**长度自适应平均滞后（LAAL）**（`arXiv:2206.05807`）定义如下：

$$\begin{aligned}
\gamma^* &= \frac{\max\!\left(|\mathbf{y}|,\, |\mathbf{y}^*|\right)}{|\mathbf{X}|}, \\
\mathrm{LAAL}(\mathbf{X}, \mathbf{y}, \mathbf{y}^*) &= \frac{1}{t_{\mathrm{cut}}(|\mathbf{X}|)} \sum_{t=1}^{t_{\mathrm{cut}}(|\mathbf{X}|)} \left( d(t) - \frac{t - 1}{\gamma^*} \right).
\end{aligned} \tag{4-19}$$

**代数漏洞证明与退化极限自检**：设模型以均匀速率 $r$ 吐出 $m=|\mathbf{y}|$ 个词，满足 $d(t)=t/r$（$1\le t\le m$ 且 $m/r\le |\mathbf{X}|$），其中全跨度过生成取 $r=\gamma_{\mathrm{hyp}}$，提前截断欠生成取 $r=\gamma_{\mathrm{ref}}$。代入求和可得闭式 $\mathrm{AL}(\gamma)=\frac{m+1}{2r}-\frac{m-1}{2\gamma}$。

由此可知，$\gamma < \frac{m-1}{m+1}r$ 时滞后为负。上面两例分别有 $\mathrm{AL}_{\mathrm{ref}}<0$ 与 $\mathrm{AL}_{\mathrm{hyp}}<0$，而 $\gamma^*=\max(\gamma_{\mathrm{hyp}},\gamma_{\mathrm{ref}})\ge r$，所以 $\mathrm{LAAL}\ge 1/r>0$。**改成成批发射会怎样？** 源语音长 5 秒，译文和参考各 5 词，读到第 1 秒就发出前四词，第 5 秒发末词。三种指标都按每秒一词计，逐项差为 $[1,0,-1,-2,1]$ 秒，平均 $-1/5=-0.2$ 秒。负值表示输出领先于匀速参考。

例如在等长 Wait-$k$（$|\mathbf{X}|=|\mathbf{y}|=|\mathbf{y}^*|=10, k=3$）中，前 $t_{\mathrm{cut}} = 8$ 步满足 $d(t) = t + 2$，于是每项 $d(t) - (t-1) \equiv 3$，直接得到 $\mathrm{AL}_{\mathrm{hyp}} = \mathrm{AL}_{\mathrm{ref}} = \mathrm{LAAL} = 3.0$（`E04-13` 精确验证），直观还原滞后常量 $k$。

<a name="sec-4-3-3"></a>

### 4.3.3 `[★★ 进阶选读]` 自适应读写策略（AlignAtt / MMA / EMMA）与评测体系

既然固定 Wait-$k$ 在跨语序语言对上左右为难，更优解是让模型依据声学-译文实时对齐状态决定何时停读吐字。工业与学术界沿着“免重训注意力引导”与“端到端可微单调微调”两条路径演进：

1. **免重训注意力引导策略——AlignAtt（Papi, Turchi, & Negri，`arXiv:2305.11408`）**：与其把离线语音翻译大模型推倒重训，**AlignAtt** 直接读取离线 AED 模型（如 Whisper 或 SeamlessM4T，见 `SimulSeamless` `arXiv:2406.14177`）在解码目标词 $i$ 时对当前已缓冲源音频帧 $1 \dots J$ 的交叉注意力权重 $\bar{\alpha}_{i,j}$（对对齐敏感层/头取均值）。找出注意力最集中的源帧 $j^* = \arg\max_{1 \le j \le J} \bar{\alpha}_{i,j}$；只要 $j^*$ 落入尚未收尾的末尾 $f$ 帧边缘窗口内，说明译文正依赖仍在持续发音的片段，系统就继续 `READ`，否则立刻 `WRITE`：

    $$\mathrm{Policy}_{\mathrm{AlignAtt}}(i, J;\, f) = \begin{cases}
    \mathrm{READ}, & \text{if } J - \arg\max_{1 \le j \le J} \bar{\alpha}_{i,j} < f, \\
    \mathrm{WRITE}, & \text{otherwise}.
    \end{cases}$$

    两行算术立显其直觉：设边缘阈值 $f = 2$ 帧。当已读入 $J = 6$ 帧、注意力峰值落在第 $j^* = 5$ 帧时，$6 - 5 = 1 < 2$（译文正盯着刚进来的音节，可能还没说完），因此继续 **`READ`**；多读两帧至 $J = 8$ 后，注意力峰值仍稳稳锁在第 $5$ 帧，$8 - 5 = 3 \ge 2$，说明该词声学依据已经充分落定，立即 **`WRITE`**！相较固定 Wait-$k$，AlignAtt 在单一离线权重上仅调超参 $f$ 即可扫出整条延迟-质量帕累托曲线，几乎零训练开销。

2. **端到端可微单调注意力——MMA 与 EMMA**：若允许针对同传做专项微调，**单调多头注意力（MMA）**（Ma et al., `arXiv:1909.12406`）为每个注意力头预测步进停止概率 $p_{i,j} = \sigma(\mathrm{Energy}(\mathbf{s}_{i-1}, \mathbf{h}_j)) \in [0,1]$，表示译文第 $i$ 步在读到源步 $j$ 时选择立即 `WRITE` 的伯努利概率（否则以 $1-p_{i,j}$ 继续 `READ` 下一源步 $j+1$）。

期望对齐权重 $\alpha_{i,j}$ 满足单调马尔可夫递推：用 $2\times 3$ 小格网理解关键辅助量 $q_{i,j} \triangleq \alpha_{i,j}/p_{i,j}$ 的物理含义——$q_{i,j}$ 表示“在决定停不停之前，指针抵达格子 $(i,j)$ 的总概率”。要抵达 $(i,j)$ 只有两条路：① 上一译词已经停在同一列（概率 $\alpha_{i-1,j}$），② 本步在左邻 $(i,j-1)$ 抵达后选择**不停住**向右滑一格（概率 $(1 - p_{i,j-1})\,q_{i,j-1}$）。由此写出**无 $0/0$ 奇异点的精确等价递推**：

$$\begin{aligned}
q_{i,1} &= \alpha_{i-1, 1}, \qquad q_{i,j} = \left(1 - p_{i, j-1}\right) q_{i, j-1} + \alpha_{i-1, j} \quad (j \ge 2), \\
\alpha_{i,j} &= p_{i,j}\, q_{i,j}, \qquad \sum_{j=1}^{|\mathbf{X}|} \alpha_{i,j} \le 1.
\end{aligned} \tag{4-20}$$

例如在 `E04-14` 首行 $p_{1,:}=[0,\, 0.8,\, 0.5,\, 0.9]$ 中，从左向右手推：$q_{1,1}=1 \Rightarrow \alpha_{1,1}=0$（第 1 步必跳过，不触发除零）；接着 $q_{1,2}=(1-0)\cdot 1=1 \Rightarrow \alpha_{1,2}=0.8$；余下 $0.2$ 滑入第 3 步得 $\alpha_{1,3}=0.1$；余下 $0.1$ 滑入第 4 步得 $\alpha_{1,4}=0.09$，行和恰好为 $0.99$。

**EMMA（高效单调多头注意力）**（Ma et al., `arXiv:2312.04515`）进一步引入无偏低方差的单调对齐估计，使预训练好的离线翻译大模型可直接平滑微调为同声传译模型，成为 Meta SeamlessStreaming 的核心引擎。

**同传标准评测工具链与基准数据集**。跨论文对齐延迟与质量须依托统一评测框架与标准语料，避免混用归一化脚本或非标准缩写：

- **SimulEval（`arXiv:2007.16193`，MIT）**。这是同声翻译评测工具。客户端运行读写策略，服务端发送源输入、接收译文，统计 `BLEU` 及 `AL`、**可微平均滞后（DAL）**等指标。比较 StreamSpeech、SeamlessStreaming 与 Hibiki 时，另核对是否对译语做识别后计算 `ASR-BLEU`，以及 `LAAL` 使用的时间戳和评测版本。
- **CoVoST 2（`arXiv:2007.10310`）与 CVSS（`arXiv:2201.03713`）**。`CoVoST 2` 基于 Common Voice 构建 21 语译英与英译 15 语的 S2TT 基准。`CVSS` 取其中 21 语译英的 1,153 小时源语音，合成两版英语目标。`CVSS-C` 用统一音色，共 719 小时。`CVSS-T` 迁移源说话人音色，共 784 小时。
- **FLEURS（`arXiv:2205.12446`）与 FLEURS-R（`arXiv:2408.06227`）**。`FLEURS-R` 用 Miipher 修复原录音，保留 102 种语言的平行语料结构，可用于低资源语音合成等生成任务。
- **BLASER 2.0（Dale & Costa-jussà，ACL Anthology `2024.findings-emnlp.943`）**：早期 S2ST 依赖 **ASR-BLEU**（先转写目标语音再算 BLEU），既受参考 ASR 归一化噪声污染，又对音色韵律全盲。Meta 提出的 **BLASER 2.0** 建立在覆盖约 200 种文本语言与数十种语音的 **SONAR** 统一多语语义嵌入空间上，直接在连续向量空间预测源语音与目标语音的语义等价分，同时支持有参考与**无参考质量估计（QE）**，彻底摆脱中转 ASR 依赖。

![图29 Wait-k 策略下的 AL 长度漏洞、LAAL 修正与自适应单调读写质量-延迟前沿对比](../figures/fig29_ch05_s2st_waitk_lagging.png)

**三步读懂图 29**：

1. **先看左栏 `(a)` `AL` 长度漏洞**：横轴为固定前瞻步数 Wait-$k$（每步 `0.32 s` 语义块），纵轴为平均翻译滞后（秒）。当译文偏短（$|Y|=0.7|X|$）时，红虚线 `AL_hyp` 在 $k=1,2$ 直接跌破 `0 s` 出现负滞后（图内红框标注的 **AL 偷懒漏洞**）；而译文偏长（$|Y|=1.3|X|$）时，黄点线 `AL_hyp` 则系统性高估滞后。
2. **再看绿色菱形线**。本例短译文与参考分别有 14 和 20 词，式 (4-19) 取较大值 20。每步读入一块、写出一词时，短译文的 LAAL 就与等长译文的 AL 重合。改成成批发射时，应重新核算每一步的差。
3. **最后看右栏 (b) 的示意前沿**。向左表示 LAAL 下降，向上表示 BLEU 提高。沿着约 1.5 秒的竖线比较两条曲线，可以读出图中自适应策略的示意优势。要判断真实系统的差异，还须对齐语向、测试集、分词规则和延迟计时方式。

<a name="sec-4-3-4"></a>

### 4.3.4 旗舰体系解剖：SeamlessM4T 家族、StreamSpeech、Hibiki 与 Seed-LiveInterpret 2.0

源语转写有两种用法。Du 等（`arXiv:2409.19510`）从语音识别开始，依次训练语音辅助机器翻译和联合转写翻译。Hu 等（`arXiv:2409.11538`）采用**思维链语音翻译（CoT-ST）**提示，先转写，再结合转写与语音编码生成译文。在六项翻译任务中，后者比只用语音提示平均提高 2.4 个 BLEU 点。下表汇总语音翻译与同声传译的代表性开源与工业体系（许可边界详见仓库锁表 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)）：

| 代表体系 | 一手出处 | 覆盖范围与任务 | 核心架构与关键创新 |
|---|---|---|---|
| **AudioPaLM** | Google, `arXiv:2306.12925` | 多语 S2TT / S2ST / ASR / TTS | 统一 PaLM-2 与 AudioLM 共享离散词表，由文本大模型初始化解锁零样本跨语种语音翻译与声纹迁移 |
| **SeamlessM4T v1 / v2** | Meta FAIR, `2308.11596` / `2312.05187` | 约 100 语种语音输入 / 约 35 语种语音输出 | v1 用 **UnitY**，先生成译文，再自回归预测语音单元。v2 的 **UnitY2** 改用非自回归 T2U，再经 HiFi-GAN 合成。CC-BY-NC-4.0 权重 |
| **SeamlessStreaming & Expressive** | Meta FAIR, `arXiv:2312.05187` | ~100 语种同传 / 表现力保声纹 S2ST | 前者将 **EMMA**（`2312.04515`）嵌入 UnitY2 学习动态读写；后者以 **Prosody UnitY2 + PRETSSEL** 迁移语速、停顿与音色 |
| **Canary-1B-v2** | NVIDIA, `arXiv:2509.14128` | 25 门欧洲语言 ASR + AST | 以 **Granary**（`2505.13404`）与额外人工标注数据等训练的 1B FastConformer + Transformer，**CC-BY-4.0** 商用友好 |
| **StreamSpeech** | 中科院计算所, `arXiv:2406.03049` | 流式 ASR + 同传 S2TT + 同传 S2ST | 多任务两阶段同步联合学习翻译内容与读写策略，单模型同步输出源字幕、目标译文与目标语音单元 |
| **Kyutai Hibiki** | Kyutai, `arXiv:2502.03382` | 实时保声纹同传 S2ST | 基于 **延迟流建模（DSM）**，在单一 Transformer 中以 $80\ \mathrm{ms}$ Mimi 帧步并行推进源音频流、目标文本思维链与目标音频流，支持端侧实时运行 |
| **Hibiki-Zero** | Kyutai, [`arXiv:2602.11072`](https://arxiv.org/abs/2602.11072v2) | 五个译入英语的同传任务 | 用句级对齐数据学习翻译，再用 GRPO 在保持翻译质量的同时缩短滞后，无需词级对齐。音色保持另行评测，训练方法见第 13 章 |
| **Seed-LiveInterpret 2.0** | ByteDance, `arXiv:2507.17527` | 中英双工保声纹同传 | 结合大规模预训练与强化学习。摘要报告克隆语音平均延迟从近 10 s 降至约 3 s，降幅约 $70\%$，复杂场景人工评估正确率超过 $70\%$。表 1 的 RealSI 端到端语音到语音长度自适应平均滞后（FLAL）为中译英 2.71 s、英译中 2.34 s |

Tan 等的 `arXiv:2610.35042` 在第一版称为 **SimPOTrans**，第二版更名为 **SimEvolve**。它通过两阶段强化学习将离线语音翻译模型适配到同传任务。阅读第一版时，注意将其与文本偏好优化方法 SimPO 区分开。

<a name="sec-4-3-5"></a>

### 4.3.5 等时配音、跨语种音色泄漏与声调语言核心桥接

同声传译走向影视本地化、跨国会议与多语数字人时，除语义正确与低滞后外，还必须正面攻克**音画时长匹配（等时配音）**与**跨语种声音保真（口音泄漏）**两项棘手工程约束。

**1. 等时配音（Isochronic Dubbing）与时长比控制**。在影视与短视频自动配音中，译文发音时长 $D_{\mathrm{tgt}}$ 若与画面中说话人的原始开口窗口 $D_{\mathrm{src}}$ 偏差过大，即便语义满分也会产生“嘴闭上了声音还在响”的严重违和。学术与工业界代表工作包括 `Isochrony-Aware NMT`（`arXiv:2112.08548`）、`Isometric MT`（`arXiv:2112.08682`）及译文-时长联合优化（`arXiv:2302.12979`），其中 Isometric MT 以字符数衡量文本长度，等时感知翻译还关注停顿与对应语段时长。本节用下面的时长比容差区间刻画配音时序：

$$\rho_{\mathrm{iso}} = \frac{D_{\mathrm{tgt}}}{D_{\mathrm{src}}} \in [1 - \delta_{\mathrm{iso}},\; 1 + \delta_{\mathrm{iso}}], \qquad \delta_{\mathrm{iso}} \approx 0.10$$

以英→德配音为例，英文 `"No smoking"` 仅 3 音节（$D_{\mathrm{src}}\approx 0.7\ \mathrm{s}$），直译德语 `"Rauchen verboten"` 膨胀至 5 音节（$D_{\mathrm{tgt}}\approx 1.2\ \mathrm{s}$），时长比 $\rho_{\mathrm{iso}}=1.71$ 严重超时。

要将时长拉回 $\pm 10\%$ 容差内，需要三层协同：首先在翻译端注入**长度比率 token（Verbosity Token）**改选更凝练表达；其次对齐源句内部超过 $300\ \mathrm{ms}$ 的镜头换气停顿槽位；最后在合成端调用支持显式时长控制的声学模型（如第 5 章 `§5.1.2` 的 IndexTTS 2 或第 19 章数字人口型同步），避免机械快放变调。

**2. 跨语种零样本克隆与口音泄漏（Accent Leakage）**。用普通话参考合成英文时，听者可能认得说话人，却觉得重音位置不对。换一条参考，英语节奏改善了，音色也可能随之漂移。可以用 [S2ST-VoiceEval](https://huggingface.co/liangwenrui/S2ST-VoiceEval) 比较源语音与译出语音的说话人相似度。再固定两段译音，换用同一人录制的目标语参考复核排序。若排序反转，应分列两种条件，并请双语听者分别判断音色和口音。

生产级跨语种 S2ST 与配音系统通过**内容–韵律–音色因子解耦**化解该矛盾，代表路线包括 Meta `PRETSSEL` 以及第 5 章 `§5.4.1` 的 `FACodec` 与 `Vevo`（`arXiv:2502.07243`）：以 Vevo 为例，先用风格参考引导自回归模型生成内容与风格单元，再用音色参考引导流匹配模型生成声学表征。用于跨语种配音时，应分别检查目标语口音和源说话人音色。

> **声调与语码转换**。若译音中的普通话声调难以区分，先按[第 3 章 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4) 检查低码率下的基频 $f_0$ 轨迹。若错误集中在中英切换点，再按[§4.2.5](#sec-4-2-5) 检查 BPE 膨胀与帧级 LAL 对齐。对应练习为 `E03-19`～`E03-20` 与 `E04-19`～`E04-20`。

---

<a name="sec-4-4"></a>

## 4.4 [★★ 进阶选读] 说话人验证、多说话人日志与重叠语音识别

真实会议、电话客服与智能座舱很少只有一位发言人。要回答“是谁在说话”“每个人在哪几秒说话”以及“两人同时插话时各自说了什么”，需要贯通说话人验证（SV）、说话人日志（Diarization）与多说话人重叠转写（Multi-Talker ASR）三大模块。

<a name="sec-4-4-1"></a>

### 4.4.1 说话人验证：ECAPA-TDNN、WavLM 与 AAM-Softmax 超球面边界

说话人验证给定注册语音 $\mathbf{X}_{\mathrm{enr}}$ 与测试语音 $\mathbf{X}_{\mathrm{test}}$，提取固定维度声纹嵌入 $\mathbf{e}_1, \mathbf{e}_2 \in \mathbb{R}^D$ 后，通过余弦相似度 $s = \mathbf{e}_1^\top\mathbf{e}_2 / (\|\mathbf{e}_1\|_2\|\mathbf{e}_2\|_2)$ 判定是否来自同一人。主流声纹骨干与开源栈包括：

- **ECAPA-TDNN**（Desplanques et al., `arXiv:2005.07143`）：融合 1D Res2Net 多尺度卷积、通道挤压激励（SE）与注意力统计池化（加权均值加标准差），是轻量工业声纹与 TTS 音色提取的常青主干。
- **WavLM**（Chen et al., `arXiv:2110.13900`）：预训练阶段专门引入模拟噪声与重叠人声去噪目标，微调后成为业界高精声纹与 TTS 相似度指标 `SIM-o` 的标准裁判编码器。
- **WeSpeaker**（Wang et al., `arXiv:2210.17016`）：开源 PyTorch 生产工具链，统一提供 ResNet34/293、ECAPA-TDNN 与 CAM++ 预训练权重及 VoxCeleb / CN-Celeb 配方。

为什么普通 Softmax 做不好开集说话人验证？因为普通 Softmax 只要求把训练集里的已知人勉强分开即可停手，类内散布仍然松散；而线上核身面对的是从未见过的陌生人，必须在超球面上把同一人的所有语音死死压成紧致小团。

为此，**加性角度间隔 Softmax（AAM-Softmax / ArcFace）**（Deng et al., `arXiv:1801.07698`）先将样本嵌入 $\mathbf{e}_i$ 与第 $j$ 类权重 $\mathbf{w}_j$ 做 $L_2$ 归一化投射到单位超球面，记夹角 $\theta_{i,j} = \arccos(\hat{\mathbf{w}}_j^\top \hat{\mathbf{e}}_i)$，再对真实类别 $y_i$ 施加显式角度惩罚 $m > 0$（弧度）与半径缩放 $s > 0$：

$$\mathcal{L}_{\mathrm{AAM}} = -\frac{1}{N}\sum_{i=1}^{N} \ln \frac{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right)}{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right) + \sum_{j \ne y_i} \exp\!\left(s\cos\theta_{i, j}\right)} \tag{4-21}$$

**几何直觉与退化极限自检**：由于 $\cos(\cdot)$ 在 $[0, \pi]$ 上严格递减，只要 $\theta_{i,y_i} + m \le \pi$，就有 $\cos(\theta_{i,y_i} + m) < \cos\theta_{i,y_i}$，迫使同类向量在超球面上挤成紧致簇。若 $\theta_{i,y_i}+m > \pi$，直接取 $\cos(\theta+m)$ 会反向递增，工程实现（见 `s2st_waitk_diarize.py`）改用分段线性单调尾 $\cos\theta_{i,y_i} - m\sin(\pi-m)$ 维持全域递减；当 $m = 0$ 时，式 (4-21) 严格退化为缩放余弦 Softmax。

在实验 `E04-15` 中，设真实原型位于 $0^\circ$、样本位于 $35^\circ$、邻近冒认原型位于 $75^\circ$（间隔 $40^\circ$，$s=16$）：$m=0$ 时损失为 $0.355948$（与解析余弦交叉熵误差 `0.0`），施加 $m=0.2\ \mathrm{rad}$（约 $11.46^\circ$）后损失跃升至 **$1.490109$**，迫使网络持续拉近同类夹角。

验证系统的核心离线指标是 **等错误率（EER）** 与 **最小检测代价函数（minDCF）**：设接受阈值为 $\theta$，虚警率 $\mathcal{P}_{\mathrm{fa}}(\theta)$ 为冒认样本得分 $\ge \theta$ 的比例，拒真率 $\mathcal{P}_{\mathrm{fr}}(\theta)$ 为真实样本得分 $< \theta$ 的比例，则：

$$\mathrm{EER} = \mathcal{P}_{\mathrm{fa}}(\theta^*) = \mathcal{P}_{\mathrm{fr}}(\theta^*), \qquad \mathrm{minDCF} = \min_{\theta}\Big[ C_{\mathrm{miss}}\, P_{\mathrm{tgt}}\, \mathcal{P}_{\mathrm{fr}}(\theta) + C_{\mathrm{fa}}\,(1 - P_{\mathrm{tgt}})\,\mathcal{P}_{\mathrm{fa}}(\theta) \Big] \tag{4-22}$$

在银行声纹核身等高安全场景中，真实目标先验 $P_{\mathrm{tgt}}$ 常取 $0.01$，漏放冒认者（$C_{\mathrm{fa}}$）的风险远高于一次重试（$C_{\mathrm{miss}}$），因此 `minDCF` 比 `EER` 更能反映低虚警工作点的防线。跨系统对比通常报告归一化值 $\mathrm{minDCF}_{\mathrm{norm}} = \mathrm{minDCF}/\min(C_{\mathrm{miss}}P_{\mathrm{tgt}}, C_{\mathrm{fa}}(1-P_{\mathrm{tgt}}))$（见 `E04-15`），令恒判全拒或全收的平凡基线恰好对应 $1.0$。

<a name="sec-4-4-2"></a>

### 4.4.2 `[★★ 进阶选读]` 说话人日志四代演进与置换不变训练（PIT）

说话人日志（Speaker Diarization）回答“谁在何时说话”。在展开四代架构前，先用一段 **4 秒双人插话会议音频**（精确对应下方 **图 106** 顶部）把所有方法的思路串成一条线：`0.0 s` 说话人 A 开口说“明天上午十点开会讨论……”，`1.2 s` 说话人 B 插话“对，把预算表带上”，两人于 **`[1.2, 2.5] s` 形成清晰重叠区**，`3.0 s` 说话人 A 接续回应“好的，没问题”。四代日志与多说话人转写正是围绕“怎么给这段重叠双轨编号”展开演进：

1. **第一代：端到端神经日志与置换不变训练（EEND / PIT，`1909.05952`、`1909.06247`）**：把日志建模为 $T \times S$ 逐帧二分类，天然支持重叠人声，并通过编码器-解码器吸引子（EDA）适配可变人数。但两条输出轨天生无固定编号——模型把轨 A 与轨 B 互换同样完全正确！若按固定顺序算交叉熵，正确网络反而会收到巨额错误梯度。**置换不变训练（PIT）**在全部 $S!$ 个置换 $\pi \in \mathfrak{S}_S$ 中取最小损失（上例 $S=2$ 只需比较 2 种配对）：

    $$\mathcal{L}_{\mathrm{PIT}}(\hat{\mathbf{Y}}, \mathbf{Y}) = \min_{\pi \in \mathfrak{S}_S} \frac{1}{TS} \sum_{t=1}^{T}\sum_{s=1}^{S} \mathrm{BCE}\!\left(\hat{y}_{t, \pi(s)},\; y_{t, s}\right) \tag{4-23}$$

    在 `E04-16` 的 2 人重叠算例中，两轨互换时固定顺序 BCE 高达 **$1.915142$**，而 PIT 自动锁定置换 $[1, 0]$ 将损失降至 **$0.083382$**。由于式 (4-23) 损失按说话人配对可加，借助匈牙利算法可将最优置换求解从 $O(S!)$ 压至 $O(S^3)$，但纯 EEND 在长会议上仍受跨窗身份缝合歧义制约。

    **4 帧双人插话 PIT $2!=2$ 置换逐帧手算表（对应上方 4 秒会议场景与图 106）**

    将 4 秒会议离散为 $T=4$ 个 1 秒宏帧（$t=1,2,3,4\ \mathrm{s}$），$S=2$ 名说话人：`A` 在 $0\text{–}1\ \mathrm{s}$ 独白、$1\text{–}2\ \mathrm{s}$ 与 `B` 重叠插话；`B` 在 $2\text{–}3\ \mathrm{s}$ 独白；$3\text{–}4\ \mathrm{s}$ 静音。假设网络准确分离了两路人声，但**把轨道 1 输出成了 `B`、轨道 2 输出成了 `A`**：

    | 帧 $t$ 与真实事件 | 真值 $(y_A, y_B)$ | 网络输出 $(\hat{y}_1, \hat{y}_2)$ | 恒等配对 $\pi_{\mathrm{id}}=(1\to A, 2\to B)$ 逐帧二元交叉熵 | 交换配对 $\pi_{\mathrm{swap}}=(1\to B, 2\to A)$ 逐帧二元交叉熵 |
    | :--- | :---: | :---: | :--- | :--- |
    | $t=1$（$0\text{–}1\ \mathrm{s}$，A 独白） | $(1, 0)$ | $(0.1, 0.9)$ | $-\ln 0.1 + (-\ln 0.1) = 2.3026 + 2.3026 = \mathbf{4.6052}$ | $-\ln 0.9 + (-\ln 0.9) = 0.1054 + 0.1054 = \mathbf{0.2107}$ |
    | $t=2$（$1\text{–}2\ \mathrm{s}$，A+B 重叠） | $(1, 1)$ | $(0.9, 0.9)$ | $-\ln 0.9 + (-\ln 0.9) = 0.1054 + 0.1054 = \mathbf{0.2107}$ | $-\ln 0.9 + (-\ln 0.9) = 0.1054 + 0.1054 = \mathbf{0.2107}$ |
    | $t=3$（$2\text{–}3\ \mathrm{s}$，B 独白） | $(0, 1)$ | $(0.9, 0.1)$ | $-\ln 0.1 + (-\ln 0.1) = 2.3026 + 2.3026 = \mathbf{4.6052}$ | $-\ln 0.9 + (-\ln 0.9) = 0.1054 + 0.1054 = \mathbf{0.2107}$ |
    | $t=4$（$3\text{–}4\ \mathrm{s}$，静音） | $(0, 0)$ | $(0.1, 0.1)$ | $-\ln 0.9 + (-\ln 0.9) = 0.1054 + 0.1054 = \mathbf{0.2107}$ | $-\ln 0.9 + (-\ln 0.9) = 0.1054 + 0.1054 = \mathbf{0.2107}$ |
    | **汇总（$TS=8$ 项均值）** | — | — | 合计 $9.6318$，均值 $\mathcal{L}(\pi_{\mathrm{id}}) = \mathbf{1.2040}$ | 合计 $0.8429$，均值 $\mathcal{L}(\pi_{\mathrm{swap}}) = \mathbf{0.1054}$（低 $\mathbf{11.4\times}$） |

    重叠帧 $t=2$ 与静音帧 $t=4$ 上两种置换给出完全相同的损失，真正决定最优配对的是单人独白帧 $t=1$ 与 $t=3$。把每条输出轨 $i$ 与每位真实说话人 $s$ 在全部 $T$ 帧上的 BCE 累加为 $2\times 2$ 代价矩阵 $\mathbf{C}_{i,s}$（本例 $C_{1,A}=C_{2,B}=4.8159$，$C_{1,B}=C_{2,A}=0.4214$），最小代价置换即标准二分图线性指派问题，可用匈牙利算法在 $O(S^3)$ 时间内求解而无需枚举 $S!$；第三代 **Sortformer** 则直接固定排序规则（令 `Speaker 1 := 最早发声者`，$t=1$ 时轨道 1 必须对应 `A`），彻底消除置换歧义。

2. **第二代：局部幂集分割与跨窗聚类**。每帧只选一种发言人组合。局部有 $S$ 人，至多 $K_{\max}$ 人同时发言，连同静音共有 $\sum_{k=0}^{K_{\max}}\binom{S}{k}$ 类。两人可分静音、仅 A、仅 B、两人共说四类。[DiariZen 论文 §II](https://arxiv.org/html/2409.09408v3)（`2409.09408`）取四人、至多两人重叠，共 $1+4+6=11$ 类。WavLM Base+ 与四层 Conformer 做局部分割，受约束的凝聚层次聚类（AHC）禁止同窗两个说话人合并。pyannote.audio 的[早期论文](https://arxiv.org/abs/1911.01255v1)介绍了模块分工。[4.0 发布说明](https://github.com/pyannote/pyannote-audio/releases/tag/4.0.0)记录了 `community-1` 从 AHC 转向变分贝叶斯隐马尔可夫聚类（VBx）的变化。
3. **第三代：到达时间确定性排序（NVIDIA Sortformer）**：与其费力枚举 $S!$ 置换，**Sortformer v1**（`2409.06656`）直接立下确定性规矩——**按首次开口时间编号**！在上述 4 秒音频里，A 在 `0.0 s` 先开口就永久固定为 `轨 1`，B 在 `1.2 s` 后开口固定为 `轨 2`，直接把 $S!$ 消歧归为唯一序并用 Sort Loss 端到端监督。其流式版 **`Streaming Sortformer v2 / v2.1`**（`2507.18446`）借到达序缓存（AOSC + FIFO）达 `>200× RTFx` 且可直连 Parakeet。许可核查（`L04`）：仅旧版离线 v1 为非商用，`v2`（CC-BY-4.0）与 `v2.1`（NVIDIA Open Model License）均支持商用。
4. **第四代：大语言模型协同与长会议联合识别**：**DiarizationLM**（`2401.03506`）借文本大模型执行保文说话人迁移（TPST）修正切分错位；**SpeakerLM**（`2508.06372`）与 **VibeVoice-ASR**（`2601.18184`，MIT，7.5 Hz 连续编码器）联合完成长会议日志与转写；**目标说话人识别（TS-ASR）**则注入注册声纹，在多人混讲中只转写目标人物。

<a name="sec-4-4-3"></a>

### 4.4.3 重叠语音串行输出训练（SOT）与多说话人评测体系

在会议与电话对话中，约 $10\%\sim 20\%$ 的时间存在多人重叠发言。传统 PIT 分离网络受限于固定的输出头数 $S$，且各分离通道彼此盲视，无法利用“甲刚问完、乙顺着答话”的上下文关联。

**串行输出训练（Serialized Output Training, SOT）**（Kanda et al., `arXiv:2003.12687`）给出了一个极其优雅的单流解法：不改解码器、不设人数上限，直接把所有发言片段按**起音时刻** $t_{\mathrm{start}}^{(1)} \le t_{\mathrm{start}}^{(2)} \le \dots \le t_{\mathrm{start}}^{(M)}$ 排成一条单链，相邻说话人之间插入换人符 $\langle\mathrm{sc}\rangle$。

以上述 4 秒重叠会议为例，双轨混叠被干净展平为单链 `A: 明天上午十点开会讨论…… <sc> B: 对，把预算表带上 <sc> A: 好的，没问题 <eos>`，其一般形式为：

$$\mathbf{y}_{\mathrm{SOT}} = \Big( y_1^{(1)}, \dots, y_{L_1}^{(1)},\; \langle\mathrm{sc}\rangle,\; y_1^{(2)}, \dots, y_{L_2}^{(2)},\; \langle\mathrm{sc}\rangle, \dots,\; y_{L_M}^{(M)},\; \langle\mathrm{eos}\rangle \Big) \tag{4-24}$$

这种把多人重叠转写转化为单流条件序列预测的设计，使自回归解码器能跨说话人共享上下文，并与现代语音大模型训练管线直接兼容（更多开源实现见 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)）。

<details>
<summary>📚 扩展阅读：LLM-SOT 演进与多说话人串行输出文献清单（按需展开）</summary>

直接套用标准交叉熵训练后，解码器在转写重叠说话人 2 时可以完整注意说话人 1 刚吐出的 token。2024～2026 年该范式全面融入语音大模型：**LLM-SOT**（`arXiv:2408.17431`）在 AMI 评测集和模拟 LibriMix 数据上优于论文对照的 AED 模型；**SA-SOT**（`arXiv:2403.02010`）引入声纹相似度处理高频抢话；**SOP**（`arXiv:2509.04488`）提取串行提示，在 LibriMix 的双人和三人场景中改善识别；角色标注 SOT（`arXiv:2506.10349`）则把匿名 $\langle\mathrm{sc}\rangle$ 升级为显式角色标记（如 `[Doctor]`、`[Patient]`）。

</details>

![图106 多人重叠语音识别与日志三大范式：PIT 排列不变、SOT 串行输出与 Sortformer 到达排序对比](../figures/fig106_concept_sot_pit_diarization.png)

**三步读懂图 106**：

1. **先看顶部双轨混叠输入**：轨 A（`0.0 s` 与 `3.0 s`）与轨 B（`1.2 s` 插入）在红色虚线框 **`[1.2, 2.5] s`** 形成典型会议重叠区。
2. **自左向右对比底部三种解法**：`① PIT` 并行输出两头再枚举置换 $\pi$ 最小化损失，须固定人数 $S$ 且易在跨窗时身份互换；`② SOT` 按起音时间排成单链并用 `<sc>` 隔开，天然适配多说话人 LLM-ASR 且不限人数；`③ Sortformer / Powerset` 以到达顺序直接锁定 `轨 1 = 首达(A)`、`轨 2 = 次达(B)`，并用互斥幂集状态 `{A} | {A,B} | {B} | {A}` 消除组合歧义。
3. **带入下方评测公式核对痛点**：单流 SOT 与日志输出最终须同时过 `DER` 与 `tcpWER` 两关，防止漏掉重叠帧或掩盖跨时段错配。

**多说话人评测体系与经典陷阱（MeetEval，`arXiv:2307.11394`；体系综述 `arXiv:2508.02112`）**。三项核心指标的数学定义如下：

$$\begin{aligned}
\mathrm{DER} &= \frac{D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}}}{D_{\mathrm{ref}}}, \\
\mathrm{cpWER} &= \frac{\min_{\pi} \sum_{r} \mathrm{ED}\!\left(R_r,\, H_{\pi(r)}\right)}{\sum_{r} |R_r|}, \qquad
c_{\mathrm{tcp}}(i,j) = \begin{cases}
\mathbb{I}[w_i \ne \hat{w}_j], & |t_i - \hat{t}_j| \le \Delta, \\
\infty, & |t_i - \hat{t}_j| > \Delta.
\end{cases}
\end{aligned} \tag{4-25}$$

在最优一对一映射下，设帧 $t$ 参考、预测与正确匹配活跃人数为 $n_{\mathrm{ref},t}, n_{\mathrm{hyp},t}, n_{\mathrm{corr},t}$（帧移 $\Delta t$），则 $D_{\mathrm{miss}}=\sum_t\max(n_{\mathrm{ref},t}-n_{\mathrm{hyp},t},0)\Delta t$、$D_{\mathrm{fa}}=\sum_t\max(n_{\mathrm{hyp},t}-n_{\mathrm{ref},t},0)\Delta t$。

同理 $D_{\mathrm{conf}}=\sum_t(\min(n_{\mathrm{ref},t},n_{\mathrm{hyp},t})-n_{\mathrm{corr},t})\Delta t$ 且 $D_{\mathrm{ref}}=\sum_t n_{\mathrm{ref},t}\Delta t$，故虚警严重时 DER 可超 $100\%$。计算 `cpWER` 时若 $S_{\mathrm{hyp}}\ne S_{\mathrm{ref}}$，须先补空转写至 $S_{\max}=\max(S_{\mathrm{ref}}, S_{\mathrm{hyp}})$ 再取 $\min_\pi$。

1. **单人聚类不可突破的重叠 DER 地板（`E04-17`）**：在一段 $100$ 帧会议中，说话人 A 讲前 $60$ 帧、说话人 B 讲后 $60$ 帧，中央重叠 $20$ 帧（总参考发言时长 $120$ 帧）。哪怕单人聚类系统在非重叠区全对且零身份混淆，它在每帧至多指派一人，必然漏掉全部 $20$ 帧重叠人声，导致不可消除的 $\mathrm{DER} = 20 / 120 = \mathbf{16.67\%}$ 地板；而支持重叠的 Powerset EEND 即使轨道置换也能实现 `0.0%` DER。
2. **cpWER 的跨时空偶合漏洞与 tcpWER 修复（`E04-18`）**：由于 `cpWER` 把同一说话人整场会议的全部 token 首尾拼成一条无时间戳长串，若说话人 A 在第 $1.0\ \mathrm{s}$ 说出 `"yes"` 而系统漏识，却在 $24.5\ \mathrm{s}$ 凭空幻觉出一个 `"yes"`，`cpWER` 会把两者错误配对给出极具欺骗性的 **`0.0%`** 错误率。**时间约束 `tcpWER`** 在编辑距离中强制施加时间容差 $\Delta$（常取 $5.0\ \mathrm{s}$），超出容差禁止匹配或替换，在同一案例上立即暴露出 **`50.0%`** 的真实错位。

**[合成机理听觉示意]** 下表提供本节配套的 3 段确定性合成试听音频（共享导出增益 `1.1333`，可在零 GPU 条件下直观听辨声纹差异与双人重叠混响；试听前请调低设备音量）：

| 试听音频（2.56 s，16 kHz 单声道，共享增益 1.1333） | RMS / Peak（dBFS） | 精确时间戳听辨提示与声纹指标 |
|---|---|---|
| [ch05_speaker_a_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_a_ref.wav) | $-14.74$ / $-1.41$ | `0.12–2.42 s` 听辨 4 个低沉音节（$f_0\approx 122\ \mathrm{Hz}$，共振峰 $0.95\times$）；与洁净句 A 的梅尔包络余弦达 `0.9973` |
| [ch05_speaker_b_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_b_ref.wav) | $-14.66$ / $-1.41$ | `0.14–2.40 s` 对比明亮高基频（$f_0\approx 232\ \mathrm{Hz}$，共振峰整体上移 $1.24\times$）；与说话人 A 跨人余弦骤跌至 `0.6359` |
| [ch05_overlap_two_talkers.wav](../codes/chapters/ch05/audio/ch05_overlap_two_talkers.wav) | $-16.24$ / $-2.69$ | `0.08–0.92 s` 仅 A 独讲；**`0.92–1.62 s`（跨度 0.70 s）** B 抢话叠加形成双峰混音；`1.62–2.46 s` 转为仅 B 独讲 |

> **听辨提示**。两人发声区间的交集从 0.92 s 延伸到 1.62 s。A 在 1.10～1.14 s 停顿，B 在 1.40～1.44 s 停顿，故两人同时发声共约 0.62 s。在这些双讲帧上，每帧只允许一个说话人标签的系统必然漏掉一人。

<a id="omni-mini-3"></a>

> **🔧 Omni-Mini 零 GPU 贯通站 3 / 9（Day 5 · 单流听写：CTC 前缀边缘概率与编辑距离）**
> 承接 [站 2](03_neural-codecs-tokenizers.md#omni-mini-2)，本站用纯 NumPy 打通“帧级声学后验 → 去空白折叠文本”的单流识别闭环（内部代码包冻结为 `ch05`，CLI 原生支持 `E04-*` 题号）。
>
> - **一键核验参考解**：`python3 -m codes.chapters.ch05.chapter05_experiments --exercise E04-02`
> - **零泄露动手填空**：在 `codes/chapters/ch05/student/stubs.py` 中完成 `todo_e05_02_ctc_prefix_marginal`，运行 `--mode student --check-student` 验证先折叠重复再删 blank 的精确概率。
> - **下一站衔接**：打通“单流怎么听”后，前往 [第 5 章 · 站 4](05_tts-speech-generation.md#omni-mini-4) 构建“单流怎么说（1D OT-CFM 流匹配发声）”。

---

<a name="sec-4-5"></a>

## 4.5 失效边界与 20 道练习（E04-01 ～ E04-20）

<a name="sec-4-5-1"></a>

### 4.5.1 全章核心机制失效边界总表

下表收束本章四大模块的一句话可证伪失效边界与工程替代手段，供系统评审与线上排障速查：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|---|
| **CTC 贪心解码** | 极低算力且后验尖峰度极高的场景 | 在 E04-02 的两帧例子中，贪心输出空串，空串的边缘概率为 $0.3025$。字符 `a` 的边缘概率为 $0.6975$，超过空串概率的两倍 | 启用前缀束搜索（式 (4-2)）或切换 RNN-T / TDT |
| **RNN-T / TDT 换能器** | 需严格单调、原生时间戳与极高吞吐的 ASR | 未设单帧最大吐字上限时可在极端噪声下陷入竖直死循环；缺乏跨句世界知识与自由指令理解 | 配置 `max_symbols_per_step` 防护；复杂上下文改用 Hybrid CTC+LLM |
| **热词提示与浅融合** | 中小词库（$<500$ 条）或配声学检索过滤 | 朴素提示词塞入 $>500$ 条引发注意力稀释；浅融合权重过大压倒声学对数似然差即触发大量假阳性 | 前缀树失败回滚、TCPGen、GLCLAP 检索 + GRPO 或 CTC 声学检词 |
| **未门控 AED / LLM-ASR** | 搭配前端 VAD 与静音标定防护 | 连续 $>1.5\ \mathrm{s}$ 静音底噪下交叉注意力逃离音频（`AUDIORATIO` 跌破 $0.2$），诱发字幕套话或归纳头复读循环 | 串联神经 VAD + 禁用噪声段历史续写 + Calm-Whisper 或幻觉空间投影 |
| **朴素规则 ITN 与原样流式字幕** | 仅用于纯数字报读或离线批处理 | 缺乏 `FORBID-ITN` 保护会把“三五个人 / 一心一意”误改数字；无 LCP 稳定器与叠字白名单导致字幕反复回退或删伤合法叠词 | 采用 `REQUIRE/FORBID-ITN` 协议、LCP 单调提交与中文叠字白名单 |
| **固定 Wait-$k$、跨语配音与标准 AL** | 语序相近语言对且译文等长 | 从 SOV 译向 SVO 时，若 $k$ 太小，可能在听到源句动词前就要译出动词；`AL_ref/AL_hyp` 可被译文长度操纵出负滞后；无等时与解耦控制的配音会出现音画错位或口音泄漏 | 改用 AlignAtt、EMMA、Hibiki-Zero 或 Seed-LiveInterpret 2.0，配合等时长度控制与内容-音色解耦；统一以 `SimulEval` + `LAAL` + `BLASER 2.0` 评测 |
| **单人聚类日志与无时间 cpWER** | 严格交替发言、零重叠短对话 | 仅有双人重叠且计入重叠评分时，单人输出在每一秒重叠中至少漏掉一秒说话人时间。`E04-17` 的时钟重叠率为 $20\%$，对应 DER 下界为 $16.67\%$。无时间 `cpWER` 可能把跨时段幻觉判为零错误 | 用局部幂集分割保留重叠，跨窗可用 DiariZen 论文的受约束 AHC 或 pyannote `community-1` 的 VBx。另用 `tcpWER` 检查时间容差 |

<a name="sec-4-5-2"></a>

### 4.5.2 20 道零 GPU 练习（E04-01 ～ E04-20）

以下 20 道练习均由纯 NumPy 零 GPU 确定性脚本实现，算法核位于 [`ctc_rnnt_beam.py`](../codes/chapters/ch05/core/ctc_rnnt_beam.py) 与 [`s2st_waitk_diarize.py`](../codes/chapters/ch05/core/s2st_waitk_diarize.py)，统一入口为 [`chapter05_experiments.py`](../codes/chapters/ch05/chapter05_experiments.py)，试听资产由 [`generate_ch05_audio.py`](../codes/chapters/ch05/examples/generate_ch05_audio.py) 确定性合成。在仓库根目录运行以下命令可在 $0.5\ \mathrm{s}$ 内完整核验全部 20 组数值结果与 6 段试听音频：

```bash
.venv/bin/python -m codes.chapters.ch05.chapter05_experiments
.venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio --check
```

下表按学习梯度将全部 $20$ 道练习划分为 **4 层进阶路线图**，建议初学者由热身题起步、逐层通关：

| 学习梯度 | 涵盖题号 | 核心能力与题型标签 | 对应正文 |
|---|---|---|---|
| **第一层：热身直觉与指标** | [E04-01](#e04-01)、[E04-05](#e04-05)、[E04-06](#e04-06)、[E04-10](#e04-10) | `[纸笔热身]` WER/CER 归一化、速率账本、三规则端点与中文叠字白名单 | §4.1–§4.2 |
| **第二层：核心算法手算** | [E04-02](#e04-02)、[E04-04](#e04-04)、[E04-07](#e04-07)、[E04-11](#e04-11) | `[核心手算]` CTC 贪心失配、TDT 跳帧加速、TCPGen 热词与 DF-ASR 禁转保护 | §4.1–§4.2 |
| **第三层：流式工程与零 GPU 实操** | [E04-03](#e04-03)、[E04-08](#e04-08)、[E04-09](#e04-09)、[E04-19](#e04-19)、[E04-20](#e04-20) | `[零 GPU 实验]` RNN-T 格点核验、静音幻觉 SVD 投影、LCP 防闪回与语码转换 BPE/LAL/MER | §4.1–§4.2 |
| **第四层：★ 进阶推导与系统综合** | [E04-12](#e04-12)～[E04-18](#e04-18) | `[进阶综合]` Wait-$k$/LAAL/EMMA 同传、声纹 AAM-Softmax、PIT/DER 与 SOT/tcpWER | §4.3–§4.4 |

<a id="e04-01"></a>

#### E04-01：`[纸笔热身]` WER/CER 精确编辑距离与文本归一化陷阱

**题目**：给定英文参考句 `"Hello, uh, it costs twenty dollars today."` 与转写假设 `"hello it costs twenty dollars today"`，以及中文参考句 `"今天下午三点开会。"` 与转写假设 `"今天下午四点开回。"`。分别计算：（1）关闭与开启文本归一化（小写化并剥离标点与口语填充词 `"uh"`）后的英文替换、删除、插入计数及 WER；（2）去除标点后的中文精确 CER。

<details>
<summary>💡 提示</summary>

- **破题直觉**：关闭归一化时，严格按空格拆词并保留大小写与附着标点（`"Hello,"` 与 `"hello"` 算不同词）。
- **常见误区**：不要把中文句号也算进分母长度 $N$；跨章回顾时可联动对照第 15 章 `E15-01` 的多口径归一化陷阱。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（英文关闭归一化）**：参考按空格切分为 $7$ 词 `["Hello,", "uh,", "it", "costs", "twenty", "dollars", "today."]`。逐词对齐假设：`Hello, → hello`（替换 1）、`uh,` 缺失（删除 1）、`today. → today`（替换 1），计 $N_S=2, N_D=1, N_I=0$，得 $\mathrm{WER} = (2+1+0)/7 = \mathbf{42.86\%}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（英文开启归一化）**：统一小写并去除标点与填充词 `"uh"` 后，两句同为 $6$ 词序列 `["hello", "it", "costs", "twenty", "dollars", "today"]`，编辑数为 $0$，$\mathrm{WER} = \mathbf{0.0\%}$。
- **Step 3（中文 CER）**：去句号后参考长 $8$ 字，`"三"→"四"` 与 `"会"→"回"` 计 $N_S=2, N_D=0, N_I=0$，得 $\mathrm{CER} = 2/8 = \mathbf{25.0\%}$。
- 命令行结果中的 `worked_example` 对应原句，其余字段演示货币与拼写变化。

</details>

<a id="e04-02"></a>

#### E04-02：`[核心手算]` CTC 贪心失配反例与前向 DP 交叉核验

**题目**：设词表为 $\{\varnothing, \mathrm{a}\}$。（1）在两帧发射概率均为 $[0.55, 0.45]$ 的反例上，分别计算 CTC 贪心解码结果与式 (4-2) 前缀束搜索的最优输出及边缘概率；（2）在 3 帧 CTC 锚点矩阵（三帧分别为 $[0.5, 0.5]$、$[0.4, 0.6]$、$[0.7, 0.3]$）上，手算折叠为 `"a"` 的边缘概率，并核对与大束宽前缀束搜索的误差。

<details>
<summary>💡 提示</summary>

- **破题直觉**：对第（2）问的 $2^3 = 8$ 条路径，反向排除**不**折叠成 `"a"` 的极少数路径比正向加 $6$ 条更快。
- **常见误区**：切记 $(\mathrm{a}, \varnothing, \mathrm{a})$ 因中间有空白分隔会折叠成 **`"aa"`** 而非 `"a"`（回顾 `§4.1.1` `"book"` vs `"bok"` 铁律与图 144）！

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（2 帧贪心 vs. 前缀束搜索）**：每帧最大概率均为 $\varnothing$（$0.55$），故贪心选出单路径 $(\varnothing, \varnothing)$，概率仅 $0.55^2 = \mathbf{0.3025}$，折叠为空串 `""`。前缀束搜索合并折叠为 `"a"` 的三条路径：$(\varnothing,\mathrm{a})$ 得 $0.55\times 0.45 = 0.2475$、$(\mathrm{a},\varnothing)$ 得 $0.45\times 0.55 = 0.2475$、$(\mathrm{a},\mathrm{a})$ 得 $0.45^2 = 0.2025$，总边缘概率为 $0.2475 + 0.2475 + 0.2025 = \mathbf{0.6975}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（3 帧锚点精确求解）**：全部 $8$ 条路径概率和为 $1$，其中不折叠为 `"a"` 的仅两条：全空 $(\varnothing,\varnothing,\varnothing)$ 概率 $0.5\times 0.4\times 0.7 = 0.14$，以及双字 $(\mathrm{a},\varnothing,\mathrm{a})$ 概率 $0.5\times 0.4\times 0.3 = 0.06$。因此 $P_{\mathrm{CTC}}(\text{"a"}) = 1 - 0.14 - 0.06 = \mathbf{0.80}$。
- **Step 3（数值交叉核验）**：大束宽前缀束搜索与 `ch00/core/math_foundations.py` 中 `ctc_forward_logprob` 的绝对偏差仅 $5.55 \times 10^{-17}$（机器浮点舍入量级）。

</details>

<a id="e04-03"></a>

#### E04-03：`[零 GPU 实验]` 二维 $(t, u)$ RNN-T 前向格点 DP 与 $U > T$ 可行性验证

**题目**：依据式 (4-3) 与 (4-4)，在词表 $V = 3$（`0=blank, 1=a, 2=b`）的二维 RNN-T 格点上完成两项核验。脚本以固定种子 `503` 生成 $(3, 3, 3)$ 与 $(2, 4, 3)$ 联合网络对数概率张量，运行 `chapter05_experiments` 获取精确数值：（1）纸笔推导 $T = 3, U = 2$（目标 `[1, 2]`）的合法单调对齐路径总数，并对比前向 DP 与暴力枚举的对数似然误差；（2）对 CTC 概率恒为零的 $T = 2, U = 3$ 场景（目标 `[1, 2, 1]`），推导合法路径数并核验前向 DP 精确性。

<details>
<summary>💡 提示</summary>

- **破题直觉**：从起点 $(0,0)$ 走到终点 $(T-1, U)$（等价 1-based 的 $(1,0)\to(T,U)$），每条路径必须恰好执行 $T-1$ 次横向换帧与 $U$ 次纵向吐字，再于终点补发 $1$ 次终止空白。
- **常见误区**：总移动步数是 $(T-1)+U$ 而非 $T+U$，因为最后一个终止空白固定在终点 $(T-1,U)$ 之后，不参与排列选择。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（组合路径数推导）**：在总共 $(T - 1) + U$ 步转移中任选 $U$ 步向上发射非空白 token，其余 $T-1$ 步向右发射空白，合法单调路径数严格等于组合数 $\binom{T + U - 1}{U}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（$T = 3, U = 2$ 核验）**：代入得 $\binom{3 + 2 - 1}{2} = \binom{4}{2} = \mathbf{6}$ 条路径。在种子 `503` 的固定张量上，前向 DP 给出总概率 `0.01083917`，与暴力枚举 6 条路径之和的对数偏差仅 $8.88 \times 10^{-16}$。
- **Step 3（$T = 2, U = 3$ 核验）**：当 $U > T$ 时 CTC 合法路径数为 $0$，但 RNN-T 允许在同一声学帧内连续垂直吐字，合法路径数仍有 $\binom{2 + 3 - 1}{3} = \binom{4}{3} = \mathbf{4}$ 条，前向 DP 与暴力求和误差严格为 `0.0`。

</details>

<a id="e04-04"></a>

#### E04-04：`[核心手算]` TDT 跳帧加速比与 RNN-T 精确退化极限

**题目**：（1）依据式 (4-6) 与 (4-7)，验证在 $D_{\max} = 1$、非空白强制 $d = 0$ 且空白强制 $d = 1$ 时，TDT 前向对数似然与标准 RNN-T 的偏差；（2）对一段 $T = 100$ 帧（$8.0\ \mathrm{s}$、$12.5\ \mathrm{Hz}$）、含 $U = 16$ 个 token（每词起音位于 $t = 6i+2$ 且声学跨度为 $4$ 帧，词间有 $2$ 帧静音，末词结束后剩 $4$ 帧静音）的话语，对比标准 RNN-T、$D_{\max}=1$ 与 $D_{\max}=4$ 的 TDT 联合网络求值次数、削减比例与加速比。

<details>
<summary>💡 提示</summary>

- **破题直觉**：对 $D_{\max}=4$ 逐段数一数步数：词前 2 帧静音用 1 次空白跳（$d=2$），16 个 4 帧词各用 1 次非空白跳（$d=4$），15 个 2 帧词间静音各用 1 次空白跳（$d=2$），尾端 4 帧静音再加 1 次空白跳！
- **常见误区**：别漏算“首个词前的 2 帧前导静音”与“末词后的 4 帧尾随静音”；同时记住空白符禁止 $d=0$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（精确退化极限）**：令 $D_{\max}=1$ 且 $P_{\mathrm{dur}}(0)=1, P_{\mathrm{dur}}^{(\varnothing)}(1)=1$，式 (4-7) 仅剩两项 $\alpha(t-1,u)\varnothing(t-1,u) + \alpha(t,u-1)y(t,u-1)$，与式 (4-4) 逐项恒等，对数似然误差严格为 **`0.0`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（标准 RNN-T 与 $D_{\max}=1$ 求值数）**：标准 RNN-T 必须执行 $T=100$ 次横向空白与 $U=16$ 次纵向吐字，共 $100 + 16 = \mathbf{116}$ 次 Joiner 求值；$D_{\max}=1$ 允许发射非空白时同步前跳 $1$ 帧，每次吐字省下 $1$ 次空白，降至 $116 - 16 = \mathbf{100}$ 次。
- **Step 3（$D_{\max}=4$ 加速比核算）**：$16$ 个跨度为 $4$ 帧的词各只需 $1$ 次斜跳（$d=4$，共 $16$ 次）；前导 $2$ 帧静音（$1$ 次）、$15$ 段 $2$ 帧词间静音（$15$ 次）共需 16 次空白跳。末词占 $[92,96)$，剩余 4 帧静音再跳一次，空白共 17 次。合计仅 $16 + 17 = \mathbf{33}$ 次求值，削减 $(116-33)/116 = \mathbf{71.55\%}$，提速 $116/33 = \mathbf{3.515\times}$。
- `worked_example` 对应本题 100 帧输入，其余字段保留 150 帧扩展例。

</details>

<a id="e04-05"></a>

#### E04-05：`[纸笔热身]` Encoder–Projector–LLM 速率账本与 Open ASR 帕累托前沿

**题目**：完成以下两项率域与选型核算：

- （1）跟踪 $100.0\ \mathrm{Hz}$ 梅尔谱经 $2\times$ 卷积下采样、再经 $4\times$ 或 $8\times$ 适配器压缩后的帧率，计算 $30\ \mathrm{s}$ 音频送入 LLM 的 token 数（式 (4-9)）；
- （2）在 Open ASR Legacy 8-Set 的 6 款带测速模型 `(WER%, RTFx)` 集合——`Canary-Qwen-2.5B (5.63, 418.28)`、`Granite-Speech-3.3-8B (5.74, 145.42)`、`Parakeet-TDT-0.6B-v2 (6.05, 3386.02)`、`Parakeet-TDT-0.6B-v3 (6.32, 3332.74)`、`Whisper-large-v3 (7.44, 145.51)`、`Phi-4-Multimodal-Instruct (6.02, 151.1)`——中筛选出帕累托前沿，并计算 Parakeet v2 相对 Whisper-large-v3 的速度倍率。

<details>
<summary>💡 提示</summary>

- **破题直觉**：帕累托支配指“存在另一款模型同时做到 WER 更低（或相等）且 RTFx 更高（或相等），且至少一项严格占优”。画在图 26(b) 里就是右上边界上的点。
- **常见误区**。Granite Speech 3.3 8B（`5.74%`，`145.42×`）虽比 Parakeet v2 更准，但 Canary（`5.63%`，`418.28×`）在两项上都胜过 Granite，所以 Granite 不在前沿。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（逐级降采样与 30 s 长度）**：帧率依次为 $100.0 \xrightarrow{\div 2} 50.0 \xrightarrow{\div 4} \mathbf{12.5\ \mathrm{Hz}}$ 或 $50.0 \xrightarrow{\div 8} \mathbf{6.25\ \mathrm{Hz}}$。于是 $30\ \mathrm{s}$ 音频在 $12.5\ \mathrm{Hz}$ 占 $30\times 12.5 = \mathbf{375}$ token，在 $6.25\ \mathrm{Hz}$ 占 $30\times 6.25 = 187.5 \approx \mathbf{188}$ token。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（帕累托筛选）**。Canary-Qwen-2.5B 同时支配 Granite Speech 3.3 8B、Phi 4 Multimodal Instruct 和 Whisper-large-v3。Parakeet v2 支配 v3。前沿只含 **Canary-Qwen-2.5B** 与 **Parakeet-TDT-0.6B-v2**。
- **Step 3（吞吐倍率）**：$3{,}386.02 / 145.51 = \mathbf{23.27\times}$。

</details>

<a id="e04-06"></a>

#### E04-06：`[纸笔热身]` 流式三规则端点检测与 X-ASR 多块延迟–精度权衡

**题目**：设式 (4-11) 端点检测阈值为 $D_{\mathrm{ep},1} = 1.8\ \mathrm{s}$、$D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$、$D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$：

- （1）依次判断四组状态是否断句及触发规则：A. 无语音且尾静音 $1.85\ \mathrm{s}$、总长 $1.85\ \mathrm{s}$；B. 已出字且停顿 $0.30\ \mathrm{s}$、总长 $2.40\ \mathrm{s}$；C. 已出字且尾静音 $0.50\ \mathrm{s}$、总长 $2.60\ \mathrm{s}$；D. 已出字、尾静音 $0.05\ \mathrm{s}$、总长 $12.10\ \mathrm{s}$；
- （2）已知 X-ASR 在 LibriSpeech-other 上 `160 ms` 块 WER 为 `8.75%`、`960 ms` 块 WER 为 `6.77%`，核算放宽块长带来的绝对 WER 降幅。

<details>
<summary>💡 提示</summary>

- **破题直觉**：先查硬上限规则三（$d_{\mathrm{utt}} \ge 12.0$），再按“是否已出字 $h_{\mathrm{sp}}$”分支选查规则一或规则二。
- **常见误区**：状态 B（已出字、停顿 $0.30\ \mathrm{s}$）是人类正常换气，低于 $0.45\ \mathrm{s}$，绝不可提前切句。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（四场景逐项判定）**：
  - A：$h_{\mathrm{sp}}=\text{False},\ s_{\mathrm{trail}}=1.85 \ge 1.8 \Rightarrow$ 断句，触发**规则一**；
  - B：$h_{\mathrm{sp}}=\text{True},\ s_{\mathrm{trail}}=0.30 < 0.45,\ d_{\mathrm{utt}} < 12.0 \Rightarrow$ **不断句**；
  - C：$h_{\mathrm{sp}}=\text{True},\ s_{\mathrm{trail}}=0.50 \ge 0.45 \Rightarrow$ 断句，触发**规则二**；
  - D：$d_{\mathrm{utt}}=12.10 \ge 12.0 \Rightarrow$ 断句，触发**规则三**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（X-ASR 块长降幅）**：$8.75\% - 6.77\% = \mathbf{1.98}$ 个百分点。

</details>

<a id="e04-07"></a>

#### E04-07：`[核心手算]` 热词前缀树浅融合挽救、过偏置误触发与 TCPGen 门控

**题目**：设词表 $\{0:\varnothing, 1:\mathrm{p}, 2:\mathrm{a}, 3:\mathrm{r}, 4:\mathrm{b}\}$、目标热词为 `"par"`（`[1, 2, 3]`）：

- （1）在含糊音（首帧 `'b'` $0.48$、`'p'` $0.38$，后两帧 `'a','r'` 为 $0.84$）与清晰非热词音（首帧 `'b'` $0.89$、`'p'` $0.04$，后两帧 `'a','r'` 为 $0.92$）上，比较首帧声学对数差与 3 步前缀树总加分 $3\beta_{\mathrm{hw}}$，判断 $\beta_{\mathrm{hw}} \in \{0.0, 0.5, 2.0\}$ 的输出；
- （2）对式 (4-12) TCPGen 门控，取 $p_{\mathrm{gen}} = 0.4$、基座概率 $[0.05, 0.15, 0.10, 0.10, 0.60]$ 与指针概率 $[0, 0.95, 0.05, 0, 0]$，计算 `'p'` 的最终概率并核验归一化。

<details>
<summary>💡 提示</summary>

- **破题直觉**：两条候选 `"bar"` 与 `"par"` 在后两帧 `'a','r'` 得分完全相同，胜负仅取决于首帧声学对数差 $\ln(P(\text{b})/P(\text{p}))$ 与完整热词总加分 $3\beta_{\mathrm{hw}}$ 谁更大！
- **常见误区**：前缀树浅融合是“走通热词全部 3 个字母各加一次 $\beta_{\mathrm{hw}}$”，总加分是 **$3\beta_{\mathrm{hw}}$** 而非单次 $\beta_{\mathrm{hw}}$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（声学对数差计算）**：含糊音中 $\ln(0.48/0.38) \approx \mathbf{0.2336}$；清晰非热词音中 $\ln(0.89/0.04) \approx \mathbf{3.1023}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（三档 $\beta_{\mathrm{hw}}$ 对比）**：
  - $\beta_{\mathrm{hw}} = 0.0$（加分 $0.0$）：含糊音输出 `[4, 2, 3]`（`"bar"`）；
  - $\beta_{\mathrm{hw}} = 0.5$（总加分 $3\times 0.5 = 1.5$）：$1.5 > 0.2336$ 挽救含糊音为 **`[1, 2, 3]`（`"par"`）**，且 $1.5 < 3.1023$ 在清晰 `"bar"` 上**零误触发**；
  - $\beta_{\mathrm{hw}} = 2.0$（总加分 $3\times 2.0 = 6.0$）：$6.0 > 3.1023$ 压倒声学证据，把清晰 `"bar"` 强行篡改为热词 **`[1, 2, 3]`**（假阳性）。
- **Step 3（TCPGen 插值）**：$P(\text{p}) = (1 - 0.4)\times 0.95 + 0.4\times 0.15 = 0.57 + 0.06 = \mathbf{0.63}$。全词表为 $[0.02, 0.63, 0.07, 0.04, 0.24]$，求和严格等于 **`1.0`**。

</details>

<a id="e04-08"></a>

#### E04-08：`[零 GPU 实验]` 静音幻觉注意力探针与幻觉空间正交投影

**题目**：（1）设解码器注意力跨 $5$ 个音频键与 $3$ 个文本键，正常语音帧的音频键权重为 $[0.04, 0.10, 0.52, 0.14, 0.04]$，静音帧坍缩为 5 项均分 $0.024$。按式 (4-13) 手算两者的 `AUDIORATIO` 与归一化音频熵；（2）`[零 GPU 实验]` 在脚本固定种子 `508` 生成的 $8$ 维隐状态上，校准集非语音漂移张成前 $2$ 维、测试集真实语音位于后 $6$ 维，按式 (4-14) 执行秩 $2$ 正交投影，求投影前后幻觉能量与正交语音保留率。

<details>
<summary>💡 提示</summary>

- **破题直觉**：第（1）问先对 5 个音频权重求和得 `AUDIORATIO`，再把每个权重除以该和得到条件分布 $\tilde{p}_j$，最后用 $-\sum \tilde{p}_j \ln \tilde{p}_j / \ln 5$ 归一化到 $[0, 1]$。
- **常见误区**：归一化分母是音频键个数对数 $\ln 5 \approx 1.6094$，不是总键数 $\ln 8$！

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（正常语音帧探针）**：$\mathrm{AUDIORATIO} = 0.04+0.10+0.52+0.14+0.04 = \mathbf{0.84}$。条件分布 $\tilde{\mathbf{p}} = [0.0476, 0.1190, 0.6190, 0.1667, 0.0476]$，香农熵 $H \approx 1.1388\ \mathrm{nats}$，除以 $\ln 5 \approx 1.6094$ 得归一化熵 **`0.7076`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（静音坍缩帧探针）**：$\mathrm{AUDIORATIO} = 5\times 0.024 = \mathbf{0.12}$。条件分布为完全均匀的 $[0.2, 0.2, 0.2, 0.2, 0.2]$，熵恰好等于 $\ln 5$，故归一化熵触顶 **`1.0000`**。
- **Step 3（SVD 秩 2 正交投影）**：由于非语音校准基 $\mathbf{U}$ 张成前 2 维、语音分量位于正交的后 6 维，算子 $\mathbf{P}_\perp = \mathbf{I}_8 - \mathbf{U}\mathbf{U}^\top$ 将种子 `508` 测试集在幻觉子空间的平均能量由 **`2.4620`** 精准清零至 **`0.0`**，而正交真实语音能量保留率达 **`100.0%`**。

</details>

<a id="e04-09"></a>

#### E04-09：`[零 GPU 实验]` 流式 LCP 部分假设稳定器与字幕闪回消除

**题目**：给定完整 11 步实时流式假设序列：`["今天", "今天天", "今天甜气", "今天天气", "今天天气不", "今天天气不错", "今天天气布错", "今天天气不错，我", "今天天气不错，我们", "今天天气不错，我们出发", "今天天气不错，我们出发吧"]`。将其送入式 (4-15) 稳定器（窗长 $W = 4$、最少投票 $m_{\mathrm{vote}} = 2$），逐步对比原始流与已提交前缀的回退次数、累计擦除字数及最终单调提交结果。

<details>
<summary>💡 提示</summary>

- **破题直觉**：相邻两步 $(s_{t-1}, s_t)$ 若 $s_t$ 不以 $s_{t-1}$ 为前缀即构成 $1$ 次回退，擦除字数为 $|s_{t-1}| - |\mathrm{LCP}(s_{t-1}, s_t)|$。
- **常见误区**：每次抖动（如 `"今天天" → "今天甜气" → "今天天气"`）往往产生 **2 次**回退——先回退成错字，再从错字回退回正字！

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（原始流回退逐处统计）**：
  1. `今天天 → 今天甜气`：LCP=`今天`，擦除 `1` 字；
  2. `今天甜气 → 今天天气`：LCP=`今天`，擦除 `2` 字；
  3. `今天天气不错 → 今天天气布错`：LCP=`今天天气`，擦除 `2` 字；
  4. `今天天气布错 → 今天天气不错，我`：LCP=`今天天气`，擦除 `2` 字。
  合计原始流发生 **`4` 次回退**、累计擦除 $1+2+2+2 = \mathbf{7}$ 个汉字。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（$W=4, m_{\mathrm{vote}}=2$ 稳定器追踪）**：前 4 步满窗 LCP 为 `"今天"`（提交 `"今天"`）；第 8 步时满窗 `["今天天气不", "今天天气不错", "今天天气布错", "今天天气不错，我"]` 的 LCP 跃升至 `"今天天气"`；至第 11 步满窗 `["今天天气不错，我", ..., "今天天气不错，我们出发吧"]` 的 LCP 推进至 **`"今天天气不错，我"`**。
- **Step 3（结果汇总）**：已提交轨迹严格单调不回退（回退 **`0` 次**、擦除 **`0` 字**），末尾 `"们出发吧"` 留在可改写预览尾区。

</details>

<a id="e04-10"></a>

#### E04-10：`[纸笔热身]` 中文流式分块叠字清洗器与合法重叠词白名单

**题目**：流式分块拼接产生异常输入 `"我我我想想查查电电脑，看看看爸爸妈妈慢慢走，谢谢！"`。设计基于合法重叠词白名单 `SAFE_REDUPLICATION_CHARS = {"想", "看", "爸", "妈", "慢", "谢", ...}` 的清洗规则：若连续重复汉字长度 $\ge 2$ 且该字在白名单中则压至 $2$ 字，否则压至 $1$ 字。写出清洗后文本，并逐一核验口吃与合法叠词处理结果。

<details>
<summary>💡 提示</summary>

- **破题直觉**：先用正则眼光标出句中全部连续同字片段（长度 $\ge 2$），再对照白名单分别截断至 1 字或 2 字。
- **常见误区**：白名单字符**并非完全不管**——三连的 `"看看看"` 虽然 `"看"` 在白名单内，仍须压回合法双字 `"看看"`！

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（非法口吃截为 1 字）**：`"我"`、`"查"`、`"电"` 均不在白名单内，因此 `"我我我" → "我"`、`"查查" → "查"`、`"电电" → "电"`。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（白名单字符截为 2 字）**：`"想"`、`"看"`、`"爸"`、`"妈"`、`"慢"`、`"谢"` 均在白名单中，故 `"看看看" → "看看"`，而 `"想想"`、`"爸爸"`、`"妈妈"`、`"慢慢"`、`"谢谢"` 保持双字不变。
- **Step 3（最终输出）**：精准还原为 **`"我想想查电脑，看看爸爸妈妈慢慢走，谢谢！"`**（全部 6 组合法叠词完好保留，4 处口吃彻底清除）。

</details>

<a id="e04-11"></a>

#### E04-11：`[核心手算]` 后 ASR 语义感知逆文本归一化（`REQUIRE-ITN` vs. `FORBID-ITN`）

**题目**：给定两句完整中文口语测试样本：
- 句 1：`"二零二六年十二月七日下午三点半，三五个人花了三百五十元。"`，含 `REQUIRE-ITN` `["2026年12月7日", "3:30", "350元"]` 与 `FORBID-ITN` `["三五个人"]`；
- 句 2：`"他一心一意把错误率压低了百分之十二点五，万一失败还能重来。"`（`REQUIRE-ITN`：`["12.5%"]`；`FORBID-ITN`：`["一心一意", "万一"]`）。

对比带禁转护栏与朴素全局数字转换器的 `REQUIRE-ITN` 准确率、`FORBID-ITN` 保护率及朴素法过改写错误数，并写出句 1 对照输出。

<details>
<summary>💡 提示</summary>

- **破题直觉**：先用唯一占位符把 `FORBID-ITN` 短语全部锁住，再对剩余客观数量词执行 WFST/正则规范化，最后还原占位符。
- **常见误区**：朴素转换器不仅会把 `"三五个人"` 改成 `"35个人"`，还会把 `"一心一意"` 误改为 `"1心1意"`、`"万一"` 误改为 `"10001"`，共造成 3 处事故！

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（护栏法逐项核验）**：共 $4$ 处 `REQUIRE-ITN` 目标全部精准转为 `"2026年12月7日"`、`"3:30"`、`"350元"`、`"12.5%"`（准确率 **`100%`**）；$3$ 处 `FORBID-ITN` 短语受占位符保护分毫不改（保护率 **`100%`**）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（句 1 输出对照）**：护栏法输出 `"2026年12月7日下午3:30，三五个人花了350元。"`；朴素法错改为 `"2026年12月7日下午3:30，35个人花了350元。"`。
- **Step 3（朴素法过改写统计）**：句 1 的 `"三五个人"` 与句 2 的 `"一心一意"`、`"万一"` 全部遭破坏，`FORBID-ITN` 保护率跌至 **`0%`**，过改写错误 **`3` 处**。

</details>

<a id="e04-12"></a>

#### E04-12：`[进阶综合]` ★ Wait-$k$ 调度表与 SOV$\to$SVO 动词盲区算术

**题目**：对一段 $6$ 块 SOV 源句——如日语 `私は / 昨日 / 公園で / 友達と / 映画を / 見ました`，核心动词位于第 $6$ 位，单步块长 $320.0\ \mathrm{ms}$——向 $6$ 词 SVO 目标句（动词位于目标第 $2$ 位）同传。依据式 (4-18) 的 $g(t) = \min(t + k - 1, |\mathbf{X}|)$，分别计算 $k \in \{1, 3, 5\}$ 在目标第 $2$ 步时可见的源前缀长度、是否已看见源端动词，以及 $k = 5$ 的首词起译延迟。

<details>
<summary>💡 提示</summary>

- **破题直觉**：把 $t=2$、$|\mathbf{X}|=6$ 逐个代入 $g(2)=\min(2+k-1, 6)=\min(k+1, 6)$，判断是否达到 $6$。
- **常见误区**：Wait-$k$ 在输出第 $1$ 词时须先读满 $k$ 块（$g(1)=k$），因此首词延迟是 $k \times 320\ \mathrm{ms}$ 而非 $(k-1)\times 320\ \mathrm{ms}$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（低 $k$ 动词盲区）**：
  - $k = 1 \Rightarrow g(2) = \min(2, 6) = \mathbf{2} < 6$（未见动词）；
  - $k = 3 \Rightarrow g(2) = \min(4, 6) = \mathbf{4} < 6$（仍未见动词）。
  二者在必须输出目标第 2 词动词时均陷入盲区，只能依赖上下文猜测。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（高 $k$ 解除盲区与延迟代价）**：取 $k = 5 \Rightarrow g(2) = \min(6, 6) = \mathbf{6} \ge 6$，终于看见源端第 6 位动词；但首词起译延迟随之拉长至 $5 \times 320.0 = \mathbf{1{,}600.0\ \mathrm{ms}}$。

</details>

<a id="e04-13"></a>

#### E04-13：`[进阶综合]` ★ `AL_hyp`、`AL_ref` 与 `LAAL` 的长度修正和成批发射反例

**题目**：设源音频长 $|\mathbf{X}| = 10.0\ \mathrm{s}$、参考译文长 $|\mathbf{y}^*| = 10$。依据式 (4-19) 在三种情形下分别手算 $\mathrm{AL}_{\mathrm{hyp}}$、$\mathrm{AL}_{\mathrm{ref}}$ 与 $\mathrm{LAAL}$：（1）过生成 $|\mathbf{y}| = 20$ 且 $d(t) = 0.5 t$；（2）欠生成 $|\mathbf{y}| = 5$ 且 $d(t) = t$；（3）等长 Wait-3（$|\mathbf{y}| = 10$，$d(t) = \min(t + 2, 10)$）。

<details>
<summary>💡 提示</summary>

- **破题直觉**：先定三套斜率 $\gamma_{\mathrm{hyp}} = |\mathbf{y}|/|\mathbf{X}|$、$\gamma_{\mathrm{ref}} = |\mathbf{y}^*|/|\mathbf{X}|$、$\gamma^* = \max(|\mathbf{y}|, |\mathbf{y}^*|)/|\mathbf{X}|$，再求截断步 $t_{\mathrm{cut}}$（首次令 $d(t)\ge 10$ 的步数；若全程不到 $10$ 则取 $|\mathbf{y}|$），最后套等差数列求和。
- **常见误区**：第（3）问 Wait-3 在 $t=8$ 时 $d(8)=8+2=10$ 即首次触顶，故 **$t_{\mathrm{cut}} = 8$** 而非 $10$！若错用 $10$ 会把尾部的 $d(9)=d(10)=10$ 混入均值拉低延迟。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（过生成 $|\mathbf{y}|=20,\ d(t)=0.5t,\ t_{\mathrm{cut}}=20$）**：$\gamma_{\mathrm{ref}} = 1.0,\ \gamma_{\mathrm{hyp}} = \gamma^* = 2.0$。
  - $\mathrm{AL}_{\mathrm{ref}} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - (t-1)) = \frac{1}{20}\sum_{t=1}^{20}(1 - 0.5t) = 1 - 0.5\times 10.5 = \mathbf{-4.25\ \mathrm{s}}$（荒谬负延迟）；
  - $\mathrm{LAAL} = \mathrm{AL}_{\mathrm{hyp}} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - 0.5(t-1)) = \mathbf{+0.50\ \mathrm{s}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（欠生成 $|\mathbf{y}|=5,\ d(t)=t,\ t_{\mathrm{cut}}=5$）**：$\gamma_{\mathrm{hyp}} = 0.5,\ \gamma_{\mathrm{ref}} = \gamma^* = 1.0$。
  - $\mathrm{AL}_{\mathrm{hyp}} = \frac{1}{5}\sum_{t=1}^{5}(t - 2(t-1)) = \frac{1}{5}(1+0-1-2-3) = \mathbf{-1.00\ \mathrm{s}}$（荒谬负延迟）；
  - $\mathrm{LAAL} = \mathrm{AL}_{\mathrm{ref}} = \frac{1}{5}\sum_{t=1}^{5}(t - (t-1)) = \mathbf{+1.00\ \mathrm{s}}$。
- **Step 3（等长 Wait-3，$t_{\mathrm{cut}}=8$）**：因 $|\mathbf{y}|=|\mathbf{y}^*|=10$，三斜率均为 $1.0$，对 $t=1\dots 8$ 恒有 $d(t)-(t-1) = (t+2)-(t-1) = 3$，三者严格重合均为 **`3.0 s`**。 用 `--trace` 再看 §4.3.2 的五秒反例。若在第 1 秒连发四词，第 5 秒才发末词，三项指标都变成 `−0.2 s`。长度修正保留了相对匀速基准的提前量。

</details>

<a id="e04-14"></a>

#### E04-14：`[进阶综合]` ★ EMMA 无奇异点单调期望注意力与 Hibiki 延迟流时序

**题目**：（1）给定含精确零项的 $3 \times 4$ 伯努利停止概率矩阵 $\mathbf{p}$，三行分别为 $[0, 0.8, 0.5, 0.9]$、$[0, 0.2, 0.7, 0.9]$ 与 $[0, 0, 0.3, 0.95]$（初始第 $0$ 步停在位置 $1$，即 $\alpha_{0,:}=[1, 0, 0, 0]$），运行式 (4-20) 无除零递推，求各行期望注意力之和及条件期望源位置 $\mathbb{E}[j \mid \text{stopped}]$（1-based）；（2）核算 Hibiki 在 $12.5\ \mathrm{Hz}$ Mimi 上的单帧时长与 $\Delta_{\mathrm{ac}} = 2$ 帧的附加延迟。

<details>
<summary>💡 提示</summary>

- **破题直觉**：逐行按 $q_{i,1}=\alpha_{i-1,1}$、$q_{i,j}=(1-p_{i,j-1})q_{i,j-1}+\alpha_{i-1,j}$ 与 $\alpha_{i,j}=p_{i,j}q_{i,j}$ 从左往右填 $3\times 4$ 表格即可完全避开除以 $p=0$。
- **常见误区**：算期望源位置时须除以当行总停住概率 $Z_i = \sum_j \alpha_{i,j} \le 1$（即 $\sum_j j\,\alpha_{i,j} / Z_i$），不要直接用未归一化的 $\sum_j j\,\alpha_{i,j}$！

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（第 1 行手算）**：$q_{1,:}=[1,\, 1,\, 0.2,\, 0.1] \Rightarrow \alpha_{1,:}=[0,\, 0.8,\, 0.1,\, 0.09]$，行和 $Z_1 = \mathbf{0.99}$，期望源位置 $(2\times 0.8 + 3\times 0.1 + 4\times 0.09)/0.99 = 2.26/0.99 = \mathbf{2.2828}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（第 2、3 行递推）**：
  - 第 2 行：$q_{2,:}=[0,\, 0.8,\, 0.74,\, 0.312] \Rightarrow \alpha_{2,:}=[0,\, 0.16,\, 0.518,\, 0.2808]$，行和 $Z_2 = \mathbf{0.9588}$，期望源位置 **`3.1260`**；
  - 第 3 行：$q_{3,:}=[0,\, 0.16,\, 0.678,\, 0.7554] \Rightarrow \alpha_{3,:}=[0,\, 0,\, 0.2034,\, 0.71763]$，行和 $Z_3 = \mathbf{0.92103}$，期望源位置 **`3.7792`**（严格单调向前推进）。
- **Step 3（Hibiki 延迟流）**：$12.5\ \mathrm{Hz}$ 单帧时长为 $1{,}000 / 12.5 = \mathbf{80.0\ \mathrm{ms}}$，$\Delta_{\mathrm{ac}} = 2$ 帧的语义前置带来 $2\times 80.0 = \mathbf{160.0\ \mathrm{ms}}$ 结构偏移。

</details>

<a id="e04-15"></a>

#### E04-15：`[进阶综合]` ★ 声纹余弦验证、AAM-Softmax 角度间隔与 EER/minDCF

**题目**：在二维单位圆上设三类说话人原型位于 $0^\circ, 75^\circ, 180^\circ$，目标嵌入位于 $35^\circ$（属类 $0$），缩放 $s = 16.0$：

- （1）按式 (4-21) 手算自身余弦相似度，以及 $m = 0$ 与 $m = 0.2\ \mathrm{rad}$（约 $11.459^\circ$）下的 AAM-Softmax 损失与增量；
- （2）`[零 GPU 实验]` 在脚本固定种子 `515` 生成的 $200$ 条正样本（$\mathcal{N}(0.72, 0.10^2)$ 截断至 $[-1,1]$）与 $400$ 条冒认得分（$\mathcal{N}(0.28, 0.12^2)$ 截断）上，取 $P_{\mathrm{tgt}} = 0.01, C_{\mathrm{miss}}=C_{\mathrm{fa}}=1$，按式 (4-22) 核验精确 EER、交点阈值及归一化 $\mathrm{minDCF}$。

<details>
<summary>💡 提示</summary>

- **破题直觉**：嵌入与三类原型的夹角分别是 $\theta_0 = 35^\circ$、$\theta_1 = |75^\circ - 35^\circ| = 40^\circ$、$\theta_2 = 145^\circ$，只需把三者余弦乘 $16$ 算对数和指数即可！
- **常见误区**：公式中 $m=0.2$ 的单位是**弧度**（不是角度！），须先换算为 $0.2\times 180/\pi \approx 11.459^\circ$ 再加到 $35^\circ$ 上变成 $46.459^\circ$；同时别忘了 $\theta_2 = 180^\circ - 35^\circ = 145^\circ$，其 $\cos 145^\circ < 0$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（余弦与 $m=0$ 损失）**：自身余弦 $\cos 35^\circ = \mathbf{0.819152}$，另两类余弦为 $\cos 40^\circ = 0.766044$ 与 $\cos 145^\circ = -0.819152$。乘 $s=16$ 得 logits $[13.1064,\, 12.2567,\, -13.1064]$，代入交叉熵得 $\mathcal{L}(m=0) = \ln(1 + e^{-0.8497} + e^{-26.2129}) = \mathbf{0.355948}$（与缩放余弦 Softmax 偏差 `0.0`）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（施加 $m=0.2\ \mathrm{rad}$）**：目标夹角增至 $35^\circ + 11.459^\circ = 46.459^\circ$，新目标 logit 跌至 $16\cos 46.459^\circ = 11.0217$，低于冒认类的 $12.2567$！损失骤增至 $\ln(1 + e^{12.2567 - 11.0217}) = \ln(1 + e^{1.2350}) = \mathbf{1.490109}$（未舍入净增 **`+1.134160`**，按六位舍入相减为 `1.134161`），强力拉近同类夹角。
- **Step 3（EER 与归一化 minDCF）**：在种子 `515` 得分分布上全阈值扫描，得精确 **`EER = 2.5%`**（阈值 `0.5069`）；按式 (4-22) 除以默认代价 $\min(P_{\mathrm{tgt}}, 1-P_{\mathrm{tgt}})=0.01$ 得归一化 **`minDCF = 0.29`**。

</details>

<a id="e04-16"></a>

#### E04-16：`[进阶综合]` ★ 双说话人 PIT 置换不变损失对比固定顺序坍塌

**题目**：在 $8$ 帧双说话人重叠片段中，说话人 0 活跃于帧 $0\text{–}4$、说话人 1 活跃于帧 $3\text{–}7$（帧 $3, 4$ 重叠）。模型对每帧活跃状态判断精准（活跃输出 $0.92$、静默输出 $0.08$），但输出通道 0 与 1 恰好互换。依据式 (4-23)，手算固定顺序 BCE、PIT 最小置换 BCE、最优置换及二者损失差。

<details>
<summary>💡 提示</summary>

- **破题直觉**：整个 $8\times 2 = 16$ 格矩阵里，只有“预测与真值一致（单格损失 $-\ln 0.92$）”与“完全相反（单格损失 $-\ln 0.08$）”两种格，数清各自格数直接加权平均即可！
- **常见误区**：中间重叠的两帧（帧 3, 4）两名说话人真值均为 `1`，即使通道互换，这 $2\times 2 = 4$ 格**依然一致**！只有非重叠的 $6\times 2 = 12$ 格相反。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（单格 BCE 常量）**：匹配格 $-\ln(0.92) = 0.083382$；反向格 $-\ln(0.08) = 2.525729$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（固定顺序 $\pi=(0,1)$ 坍塌）**：$16$ 格中 $4$ 格匹配（帧 3, 4 重叠区）、$12$ 格相反，均值损失为 $(4\times 0.083382 + 12\times 2.525729)/16 = \mathbf{1.915142}$。
- **Step 3（PIT 最优置换 $\pi=[1, 0]$）**：交换通道后全部 $16$ 格完美匹配，损失精确等于 $-\ln(0.92) = \mathbf{0.083382}$，两者损失差高达 **`1.831760`**。

</details>

<a id="e04-17"></a>

#### E04-17：`[进阶综合]` ★ DER 三项拆解与单人聚类不可突破的重叠地板

**题目**：一段 $100$ 帧（$1.0\ \mathrm{s}$）双人会议中，说话人 0 活跃 $60$ 帧（$0\text{–}59$），说话人 1 活跃 $60$ 帧（$40\text{–}99$），中间 $20$ 帧两人同时重叠发言。分别手算：（1）理想单人聚类（每帧最多指派 1 人，如 $0\text{–}49$ 归人 0、$50\text{–}99$ 归人 1）的漏检率、混淆率、虚警率与总 DER；（2）支持重叠且通道互换的 Powerset EEND 总 DER。

<details>
<summary>💡 提示</summary>

- **破题直觉**：DER 的分母 $D_{\mathrm{ref}}$ 是“所有说话人各自发言时长之和”（本题 $60 + 60 = 120$ 帧），**不是**音频总时长 $100$ 帧！
- **常见误区**：许多初学者误把分母写成 $100$ 帧而算出 `20.0%`；按式 (4-25) 正确定义，$20/120 = 16.67\%$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（确定参考总时长）**：$D_{\mathrm{ref}} = 60 + 60 = \mathbf{120}$ 帧。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（单人聚类三项拆解）**：帧 $0\text{–}39$ 与 $60\text{–}99$ 全对（混淆 $0$、虚警 $0$）；帧 $40\text{–}59$ 有 2 人同时发声而单人聚类每帧只能输出 1 人（所选 1 人均在真值集合内，故混淆为 $0$，但必漏掉另 1 人），计 $D_{\mathrm{miss}} = 20$ 帧。由此得漏检率 $20/120 = \mathbf{16.67\%}$、混淆率 `0.0%`、虚警率 `0.0%`，总 DER 触及不可突破地板 **`16.67%`**。
- **Step 3（Powerset EEND 突破上限）**：幂集分类同时输出重叠状态 `{A, B}`，经 DER 最优一对一说话人映射后即便两轨互换，三项误差均为 $0$，总 DER 为 **`0.0%`**。

</details>

<a id="e04-18"></a>

#### E04-18：`[进阶综合]` ★ SOT 起始时间串行化与 `cpWER` vs. `tcpWER` 容差审计

**题目**：完成以下两项多说话人序列与评测审计：

- （1）对乱序到达的三段发言 `(2.1 s, B, "sure okay")`、`(0.5 s, A, "hello please start")` 与 `(4.0 s, A, "thanks")`，按式 (4-24) 生成 SOT 串行目标序列；
- （2）参考中 A 在 $1.0\ \mathrm{s}$ 说 `"yes"`、$25.0\ \mathrm{s}$ 说 `"done"`，B 在 $10.0\ \mathrm{s}$ 与 $11.0\ \mathrm{s}$ 说 `"start now"`；假设中 S1 在 $24.5\ \mathrm{s}$ 输出 `"yes"`、$25.5\ \mathrm{s}$ 输出 `"done"`，S2 在 $10.1\ \mathrm{s}$ 与 $11.2\ \mathrm{s}$ 输出 `"start now"`。对比式 (4-25) 的 `cpWER` 与 $\Delta = 5.0\ \mathrm{s}$ 容差 `tcpWER`。

<details>
<summary>💡 提示</summary>

- **破题直觉**：先核对 A 的 `"yes"` 时间差 $|24.5 - 1.0| = 23.5\ \mathrm{s} > 5.0\ \mathrm{s}$，在 `tcpWER` 中它既不能匹配也不能替换，只能记作“1 次删除 + 1 次插入”！
- **常见误区**：不要把超出容差的 `"yes"` 记成 1 次替换——式 (4-25) 规定超容差代价 $c_{\mathrm{tcp}} = \infty$，因此必须拆为 **2 处编辑**（删旧 + 插新）。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Step 1（SOT 起音重排）**：按 $0.5\ \mathrm{s} < 2.1\ \mathrm{s} < 4.0\ \mathrm{s}$ 排序并在段间插入 `<sc>`、句末补 `<eos>`，得 **`"hello please start <sc> sure okay <sc> thanks <eos>"`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Step 2（`cpWER` 漏洞）**：映射 `S1 → A, S2 → B`，无时间戳比对字符串：`A: ["yes", "done"]` 与 `B: ["start", "now"]` 与假设逐词完全相同，虚报 **`cpWER = 0.0%`**。
- **Step 3（`tcpWER` 容差审计）**：共 $4$ 个参考词。`"done"`（$|25.5-25.0|=0.5 \le 5$）、`"start"`（$0.1 \le 5$）、`"now"`（$0.2 \le 5$）均合法匹配；唯独 `"yes"` 相隔 $23.5\ \mathrm{s} > 5.0\ \mathrm{s}$，被时间门控拦截，计 $1$ 删除 $+ 1$ 插入共 **`2` 处编辑**，精准暴露 **`tcpWER = 2/4 = 50.0%`**。

</details>

<a id="e04-19"></a>

#### E04-19：`[零 GPU 实验]` 语码转换（ZH–EN）BPE 生育率膨胀、CMI 与帧级语言对齐（LAL）边际翻转

**题目**（零 GPU 手算与代码实验）：一段 $4.0\ \mathrm{s}$ 口语含 $12$ 个实义词，采用 $12.5\ \mathrm{Hz}$ 语音编码（$50$ 帧），单语英语、中英混说与约鲁巴语的 BPE 生育率分别为 $\Phi = 1.25, 1.95, 3.80$。（1）按式 (4-16) 求约鲁巴语相对英语的膨胀倍数、三者声文 token 比及 8 词混说句（5 中 3 英）的 $\mathrm{CMI}$；（2）嵌入英文词 `sync` 声学对数似然为 $-1.2$、中文谐音词为 $-2.6$（$\gamma = 0.65$），对比单语中文先验（英文 $-5.4$、中文 $-1.4$）与帧级 LAL（英文 $-2.1$、中文 $-2.4$）的得分边际。

<details>
<summary>💡 提示</summary>

- **破题直觉**：声文比等于 $50 / (12\Phi_L)$；融合打分边际为 $s(\text{EN}) - s(\text{ZH})$。
- **常见误区**：不要误以为帧级 LAL 会缩短 BPE 序列长度——LAL 仅在切换帧松绑解码语言先验，不改变静态 BPE 词表切分。

</details>

<details>
<summary>🔑 关键一步</summary>

- **BPE 膨胀与 CMI**：约鲁巴语膨胀 **$3.04\times$**，声文比依次为 **`3.3333`**（英语）$\to$ **`2.1368`**（中英）$\to$ **`1.0965`**（约鲁巴语）；5 中 3 英混说句 $\mathrm{CMI} = 100\times(1 - 5/8) = \mathbf{37.5\%}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **LAL 边际翻转**：单语先验下边际为 **`-1.200`**（误改为中文谐音）；帧级 LAL 下翻正为 **`+1.595`**（净增 **`+2.795`**，准确保留英文词）。

</details>

<a id="e04-20"></a>

#### E04-20：`[零 GPU 实验]` 中英句内混说混合错误率（MER）对比空格切词 WER 的失真审计

**题目**（零 GPU 手算与代码实验）：给定中英混说参考句 `"请帮我 review 这份 latency 报告"`（$7$ 个汉字 $+$ $2$ 个英文词 $= 9$ 个计分单元），某未对齐 ASR 把第一个英文词误写为中文谐音字，无空格粘连输出 `"请帮我瑞维这份 latency 报告"`（以 `瑞`、`维` 两字替换 `review`，其余全对）。

请对比两种切分口径的误差率：（1）按式 (4-17) 逐中文字＋英文词切分的标准 **MER**；（2）错误按纯空格切分——参考句被拆成 $5$ 词而假设句粘连成 `"请帮我瑞维这份"`、`"latency"`、`"报告"` 共 $3$ 词——算出的粗糙空格 **WER**。

<details>
<summary>💡 提示</summary>

- **破题直觉**：标准 MER 先把连续汉字拆成单字序列 `["请","帮","我","review","这","份","latency","报","告"]`（长度 $9$），假设拆为 `["请","帮","我","瑞","维","这","份","latency","报","告"]`（长度 $10$）：`review` 被替换为 `瑞`（$N_{S,\mathrm{zh+en}}=1$）并多插入 `维`（$N_{I,\mathrm{zh+en}}=1$，$N_{D,\mathrm{zh+en}}=0$）。
- **常见误区**：不要用纯空格切词 WER 评测中英混说——无空格汉字会被粘成单个“巨词”，使一处谐音误写连坐前后原本正确的汉字，严重夸大错误率。

</details>

<details>
<summary>🔑 关键一步</summary>

- **标准混合错误率（MER）**：参考共 $9$ 个单元，仅在 `review → 瑞 + 维` 处发生 $1$ 次替换与 $1$ 次插入（编辑距离 $2$），$\mathrm{MER} = 2 / 9 = \mathbf{22.22\%}$，真实反映“仅错 1 个嵌入英文词”。

</details>

<details>
<summary>✅ 最终答案</summary>

- **粗糙空格 WER 虚高陷阱**：按空格切分参考长 $5$ 词，假设粘连成 $3$ 词，前 $3$ 个参考块 `"请帮我"`, `"review"`, `"这份"` 仅能匹配 $1$ 处替换加 $2$ 处删除（编辑距离 $3$），算得 $\mathrm{WER} = 3 / 5 = \mathbf{60.00\%}$（虚高近 $2.7\times$）！因此中英混说榜单必须显式声明按“中文字 + 英文词”规范化计算 **MER**。

</details>

---

## 延伸阅读与核心文献

1. Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks*. ICML 2006.
2. Graves, A. (2012). *Sequence Transduction with Recurrent Neural Networks* (RNN-T). `arXiv:1211.3711`.
3. Xu, H., Jia, F., Majumdar, S., et al. (2023). *Efficient Sequence Transduction by Jointly Predicting Tokens and Durations* (TDT). `arXiv:2304.06795`.
4. Gulati, A., Qin, J., Chiu, C.-C., et al. (2020). *Conformer: Convolution-augmented Transformer for Speech Recognition*. `arXiv:2005.08100`.
5. Rekesh, D., Koluguri, N. R., Kriman, S., et al. (2023). *Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition*. `arXiv:2305.05084`.
6. Radford, A., Kim, J. W., Xu, T., et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper). `arXiv:2212.04356`.
7. Ma, Z., Yang, G., Yang, Y., et al. (2024). *An Embarrassingly Simple Approach for LLM with Strong ASR Capacity* (SLAM-ASR). `arXiv:2402.08846`.
8. Bai, Y., Chen, J., Chen, J., et al. (2024). *Seed-ASR: Understanding Diverse Speech and Contexts with LLM-based Speech Recognition*. `arXiv:2407.04675`.
9. An, K., Chen, Q., Deng, C., et al. (2024). *FunAudioLLM: Voice Understanding and Generation Foundation Models for Natural Interaction Between Humans and LLMs* (SenseVoice). `arXiv:2407.04051`.
10. Xu, K.-T., Xie, F.-L., Tang, X., & Hu, Y. (2025). *FireRedASR: Open-Source Industrial-Grade Mandarin Speech Recognition Models from Encoder-Decoder to LLM Integration* (`arXiv:2501.14350`); Xu, K., Jia, Y., Huang, K., et al. (2026). *FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System* (`arXiv:2603.10420`).
11. Sekoyan, M., Koluguri, N. R., Tadevosyan, N., et al. (2025). *Canary-1B-v2 & Parakeet-TDT-0.6B-v3: Efficient and High-Performance Models for Multilingual ASR and AST* (`arXiv:2509.14128`); Koluguri, N. R., Sekoyan, M., Zelenfroynd, G., et al. (2025). *Granary: Speech Recognition and Translation Dataset in 25 European Languages* (`arXiv:2505.13404`).
12. Kingsbury, B., Saon, G., Suzuki, M., et al. (2026). *Design of the IBM Granite 5.0 TurboCTC ASR Model* (`arXiv:2609.20104`); Saon, G., Dekel, A., Brooks, A., et al. (2025). *Granite-speech: open-source speech-aware LLMs with strong English ASR capabilities* (`arXiv:2505.08699`).
13. An, K., Chen, Y., Chen, Z., et al. (Alibaba Tongyi Lab) (2025). *Fun-ASR Technical Report* (`arXiv:2509.12508`); Shi, X., Wang, X., Guo, Z., et al. (Qwen Team) (2026). *Qwen3-ASR Technical Report* (incl. Qwen3-ForcedAligner-0.6B, `arXiv:2601.21337`).
14. Peng, Y., Tian, J., Chen, W., et al. (2024–2025). *OWSM v3.1* (`arXiv:2401.16658`), *OWSM-CTC* (`arXiv:2402.12654`), & *OWSM v4* (`arXiv:2506.00338`); Meng, Y., Li, J., Lin, G., et al. (2025). *Dolphin: A Large-Scale Automatic Speech Recognition Model for Eastern Languages* (`arXiv:2503.20212`).
15. Omnilingual ASR Team, Keren, G., Kozhevnikov, A., et al. (2025). *Omnilingual ASR: Open-Source Multilingual Speech Recognition for 1600+ Languages* (`arXiv:2511.09690`); Liu, A. H., Ehrenberg, A., Lo, A., et al. (2025–2026). *Voxtral* (`arXiv:2507.13264`) & *Voxtral Realtime* (`arXiv:2602.11298`).
16. Jeffries, N., King, E., Kudlur, M., et al. (2024–2026). *Moonshine* (`arXiv:2410.15608`) & *Moonshine v2: Ergodic Streaming Encoder ASR for Latency-Critical Speech Applications* (`arXiv:2602.12241`); Peng, Z., Yu, J., Chang, Y., et al. (2026). *VIBEVOICE-ASR Technical Report* (`arXiv:2601.18184`).
17. Bain, M., Huh, J., Han, T., & Zisserman, A. (2023). *WhisperX: Time-Accurate Speech Transcription of Long-Form Audio* (`arXiv:2303.00747`); Wagner, L., Thallinger, B., & Zusag, M. (2024–2026). *CrisperWhisper* (`arXiv:2408.16589`) & *Transcription Policy as a Latent Variable* (`arXiv:2607.18934`).
18. Dong, L., & Xu, B. (2020). *CIF: Continuous Integrate-and-Fire for End-to-End Speech Recognition* (`arXiv:1905.11235`); Jia, J., Keren, G., Zhou, W., et al. (2024). *Efficient Streaming LLM for Speech Recognition* (SpeechLLM-XL, `arXiv:2410.03752`); Lin, Z., Fu, K., Wen, R., et al. (2026). *X2Streaming-ASR: wait when uncertain, emit when ready for streaming ASR* (`arXiv:2609.08672`).
19. Sun, G., Zhang, C., & Woodland, P. C. (2021). *Tree-Constrained Pointer Generator for End-to-End Contextual Speech Recognition* (TCPGen, `arXiv:2109.00627`); Kong, Y., Hou, J., Tang, J., et al. (2025). *Contextual Biasing for LLM-Based ASR with Hotword Retrieval and Reinforcement Learning* (`arXiv:2512.21828`).
20. Koenecke, A., Choi, A. S. G., Mei, K. X., et al. (2024). *Careless Whisper: Speech-to-Text Hallucination Harms*. ACM FAccT 2024, `arXiv:2402.08021`; Wang, Y., Alhmoud, A., Alsahly, S., et al. (2025). *Calm-Whisper: Reduce Whisper Hallucination On Non-Speech By Calming Crazy Heads Down*. Interspeech 2025, `arXiv:2505.12969`.
21. Abbasihafshejani, M., & Jadliwala, M. (2026). *Reducing Hallucinated Transcripts in Whisper via Hallucination Space Projection* (`arXiv:2609.04561`); Zhang, F., Fu, L., Zhou, W., et al. (2026). *Dual-Form ASR: Semantics-Aware Inverse Text Normalization for Chinese Speech Recognition* (DF-ASR, `arXiv:2609.02901`).
22. Ma, M., Huang, L., Xiong, H., et al. (2019). *STACL: Simultaneous Translation with Implicit Anticipation and Controllable Latency using Prefix-to-Prefix Framework* (Wait-$k$, `arXiv:1810.08398`); Papi, S., Gaido, M., Negri, M., & Turchi, M. (2022). *Over-Generation Cannot Be Rewarded: Length-Adaptive Average Lagging for Simultaneous Speech Translation* (LAAL, `arXiv:2206.05807`).
23. Papi, S., Turchi, M., & Negri, M. (2023). *AlignAtt: Using Attention-based Audio-Translation Alignments as a Guide for Simultaneous Speech Translation* (`arXiv:2305.11408`); Papi, S., Gaido, M., Negri, M., & Bentivogli, L. (2024). *SimulSeamless* (`arXiv:2406.14177`).
24. Ma, X., Pino, J., Cross, J., et al. (2020–2023). *Monotonic Multihead Attention* (MMA, `arXiv:1909.12406`) & *Efficient Monotonic Multihead Attention* (EMMA, `arXiv:2312.04515`); Ma, X., Dousti, M. J., Wang, C., et al. (2020). *SimulEval: An Evaluation Toolkit for Simultaneous Translation* (`arXiv:2007.16193`).
25. Wang, C., Wu, A., & Pino, J. (2020). *CoVoST 2 and Massively Multilingual Speech-to-Text Translation* (`arXiv:2007.10310`); Jia, Y., Ramanovich, M. T., Wang, Q., et al. (2022). *CVSS Corpus and Massively Multilingual Speech-to-Speech Translation* (`arXiv:2201.03713`); Conneau, A., Ma, M., et al. (2022–2024). *FLEURS* (`arXiv:2205.12446`) & *FLEURS-R* (`arXiv:2408.06227`).
26. Seamless Communication (Meta FAIR) (2023). *SeamlessM4T: Massively Multilingual & Multimodal Machine Translation* (`arXiv:2308.11596`); *Seamless: Multilingual Expressive and Streaming Speech Translation* (`arXiv:2312.05187`); Dale, D., & Costa-jussà, M. R. (2024). *BLASER 2.0: A Metric for Speech-to-Speech Translation*, Findings of EMNLP 2024, ACL Anthology `2024.findings-emnlp.943`.
27. Zhang, S., Fang, Q., Guo, S., et al. (2024). *StreamSpeech: Simultaneous Speech-to-Speech Translation with Multi-task Learning*. ACL 2024, `arXiv:2406.03049`; Du, Y., Pan, Y., Ma, Z., et al. (2024). *Making LLMs Better Many-to-Many Speech-to-Text Translators with Curriculum Learning* (v1: *CoT-ST: Enhancing LLM-based Speech Translation with Multimodal Chain-of-Thought*, `arXiv:2409.19510`); Hu, K., Chen, Z., Yang, C.-H. H., et al. (2024). *Chain-of-Thought Prompting for Speech Translation* (`arXiv:2409.11538`).
28. Labiausse, T., Mazaré, L., Grave, E., et al. (2025). *High-Fidelity Simultaneous Speech-To-Speech Translation* (Kyutai Hibiki, `arXiv:2502.03382`); Labiausse, T., Fabre, R., Estève, Y., et al. (2026). *Simultaneous Speech-to-Speech Translation Without Aligned Data* (Hibiki-Zero, `arXiv:2602.11072`).
29. Cheng, S., Bao, Y., Huang, Z., et al. (2025). *Seed LiveInterpret 2.0: End-to-end Simultaneous Speech-to-speech Translation with Your Voice* (`arXiv:2507.17527`); Tan, H., Ouchi, H., & Sakti, S. (2026). *SimPOTrans: Self-Adaptation for Offline-to-Simultaneous Speech Translation via Reinforcement Learning* (`arXiv:2610.35042`).
30. Tam, D., Lakew, S. M., Virkar, Y., Mathur, P., & Federico, M. (2021). *Isochrony-Aware Neural Machine Translation for Automatic Dubbing* (`arXiv:2112.08548`); Lakew, S. M., et al. (2021). *Isometric MT* (`arXiv:2112.08682`); Chronopoulou, A., Thompson, B., Mathur, P., et al. (2023). *Jointly Optimizing Translations and Speech Timing to Improve Isochrony in Automatic Dubbing* (`arXiv:2302.12979`).
31. Deng, J., Guo, J., Xue, N., & Zafeiriou, S. (2019). *ArcFace: Additive Angular Margin Loss for Deep Face Recognition* (AAM-Softmax). `arXiv:1801.07698`.
32. Desplanques, B., Thienpondt, J., & Demuynck, K. (2020). *ECAPA-TDNN: Emphasized Channel Attention, Propagation and Aggregation in TDNN Based Speaker Verification*. `arXiv:2005.07143`.
33. Chen, S., Wang, C., Chen, Z., et al. (2022). *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*. `arXiv:2110.13900`.
34. Wang, H., Liang, C., Wang, S., et al. (2023). *WeSpeaker: A Research and Production Oriented Speaker Embedding Learning Toolkit*. `arXiv:2210.17016`.
35. Fujita, Y., Kanda, N., Horiguchi, S., et al. (2019). *End-to-End Neural Speaker Diarization with Permutation-Free Objectives* (EEND, `arXiv:1909.05952`) & *End-to-End Neural Speaker Diarization with Self-attention* (SA-EEND, `arXiv:1909.06247`).
36. Bredin, H., Yin, R., Coria, J. M., et al. (2020). *pyannote.audio: neural building blocks for speaker diarization* (`arXiv:1911.01255`); Han, J., Landini, F., Rohdin, J., et al. (2025). *Leveraging Self-Supervised Learning for Speaker Diarization* (DiariZen, ICASSP 2025, `arXiv:2409.09408`).
37. Park, T. J., Medennikov, I., Dhawan, K., et al. (2024). *Sortformer: A Novel Approach for Permutation-Resolved Speaker Supervision in Speech-to-Text Systems* (`arXiv:2409.06656`); Medennikov, I., Park, T. J., Wang, W., et al. (2025). *Streaming Sortformer: Speaker Cache-Based Online Speaker Diarization with Arrival-Time Ordering* (`arXiv:2507.18446`).
38. Wang, Q., Huang, Y., Zhao, G., et al. (2024). *DiarizationLM: Language Models as Post-Processors for Speaker Diarization* (`arXiv:2401.03506`); Yin, H., Chen, Y., Deng, C., et al. (2025). *SpeakerLM: End-to-End Versatile Speaker Diarization and Recognition with Multimodal Large Language Models* (`arXiv:2508.06372`).
39. Kanda, N., Gaur, Y., Wang, X., Meng, Z., & Yoshioka, T. (2020). *Serialized Output Training for End-to-End Overlapped Speech Recognition* (SOT). `arXiv:2003.12687`.
40. von Neumann, T., Boeddeker, C., Kinoshita, K., et al. (2023). *MeetEval: A Toolkit for Computation of Word Error Rates for Meeting Transcription Systems*. `arXiv:2307.11394`.
41. Ma, Z., Yang, G., Chen, W., et al. (2026). *SLAM-LLM: A Modular, Open-Source Multimodal Large Language Model Framework and Best Practice for Speech, Language, Audio and Music Processing*. `arXiv:2601.09385`.
42. An, K., Zheng, H., Ou, Z., et al. (2022). *CUSIDE: Chunking, Simulating Future Context and Decoding for Streaming ASR*. `arXiv:2203.16758`.
43. Xie, Y., Song, J., Qiu, G., et al. (2026). *NIM4-ASR: Towards Efficient, Robust, and Customizable Real-Time LLM-Based ASR*. `arXiv:2604.18105`.
44. Wan, G., Zhang, W., Zhang, J.-X., et al. (2026). *Streaming Speech Recognition with Decoder-Only Large Language Models and Latency Optimization*. `arXiv:2601.22779`.
45. Takagi, T., Washizaki, K., Kojima, A., et al. (2026). *Factorized Delayed Streams Modeling for LLM-based Streaming ASR*. `arXiv:2610.04333`.
46. Pundak, G., Sainath, T. N., Prabhavalkar, R., et al. (2018). *Deep context: end-to-end contextual speech recognition*. `arXiv:1808.02480`.
47. Sun, G., Zhang, C., & Woodland, P. C. (2022). *Tree-constrained Pointer Generator with Graph Neural Network Encodings for Contextual Speech Recognition*. `arXiv:2207.00857`.
48. Tsai, K.-C., Lo, T.-H., Sun, Y.-T., & Chen, B. (2026). *Contextual Biasing for Streaming ASR via CTC-based Word Spotting*. `arXiv:2605.18222`.
49. Aparin, G., Popov, V., Sadekova, T., & Yermekova, A. (2026). *Whisper Hallucination Detection and Mitigation via Hidden Representation Steering and Sparse AutoEncoders*. `arXiv:2606.07473`.
50. Hoang, K. A., Le, K., Nguyen, B., et al. (2026). *Towards Efficient Simultaneous Inverse Text Normalization with Pretrained Text-to-Text Language Model and Read-Tag-Write Policy*. `arXiv:2610.19492`.
51. Cao, X., Fan, Z., Svendsen, T., & Salvi, G. (2025). *Segmentation-free Goodness of Pronunciation*. `arXiv:2507.16838`.
52. Rubenstein, P. K., Asawaroengchai, C., Nguyen, D. D., et al. (2023). *AudioPaLM: A Large Language Model That Can Speak and Listen*. `arXiv:2306.12925`.
53. Elbayad, M., Besacier, L., & Verbeek, J. (2020). *Efficient Wait-k Models for Simultaneous Machine Translation*. `arXiv:2005.08595`.
54. Zhao, L., Fan, K., Luo, W., et al. (2023). *Adaptive Policy with Wait-$k$ Model for Simultaneous Translation*. `arXiv:2310.14853`.
55. Zhang, X., Zhang, X., Peng, K., et al. (2025). *Vevo: Controllable Zero-Shot Voice Imitation with Self-Supervised Disentanglement*. `arXiv:2502.07243`.
56. Fan, Z., Dong, L., Zhang, J., et al. (2024). *SA-SOT: Speaker-Aware Serialized Output Training for Multi-Talker ASR*. `arXiv:2403.02010`.
57. Shi, M., Jin, Z., Xu, Y., et al. (2024). *Advancing Multi-talker ASR Performance with Large Language Models*. `arXiv:2408.17431`.
58. Xu, A., Feng, T., & Narayanan, S. (2025). *Joint ASR and Speaker Role Tagging with Serialized Output Training*. `arXiv:2506.10349`.
59. Shi, H., Fujita, Y., Mizumoto, T., et al. (2025). *Serialized Output Prompting for Large Language Model-based Multi-Talker Speech Recognition*. `arXiv:2509.04488`.
60. von Neumann, T., Boeddeker, C., Delcroix, M., & Haeb-Umbach, R. (2025). *Word Error Rate Definitions and Algorithms for Long-Form Multi-talker Speech Recognition*. `arXiv:2508.02112`.
61. **语码转换与超多语种扩展**：Lovenia, H. et al. (2021), *ASCEND* (`arXiv:2112.06223`); Pratap, V. et al. (2023), *Meta MMS* (`arXiv:2305.13516`); Zhou, J. et al. (2025), *CS-Dialogue* (`arXiv:2502.18913`); Xie, P. et al. (2025), *SwitchLingua* (`arXiv:2506.00087`).
