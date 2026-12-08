# 第 5 章 语音识别、后处理文本层、同声传译与说话人智能

🌐 **简体中文** ｜ [English](../chapters_en/05_asr-translation-speaker.md)

经过第一部分四章的铺垫，读者已经掌握了听觉前端、自监督表征、神经编解码器以及多流全模态主干。从本章起进入第二部分——**核心任务体系**，首先聚焦“听懂人声”的三项核心任务：自动语音识别（ASR）、同声传译（S2TT / S2ST）与说话人智能（验证、日志与重叠语音转写）。

在真实生产环境中，把声波变成可用文字远不止声学建模本身。静音段诱发的字幕幻觉、生僻品牌词与人名漏识、流式字幕反复闪回、数字成语被误改写的逆文本归一化事故，以及多说话人重叠发言时的身份串轨，才是决定语音系统能否上线的真正瓶颈。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 2b（Gate 2b）**，默认读者已完成第 0 章 `§0.4.1` 的一维 CTC 与第 1～4 章基础。正文采用双轨编排：**核心主干**涵盖语音识别范式、后 ASR 文本层、同传架构与说话人系统选型，首遍阅读可跳过标有 `[★★ 进阶选读]` 的高阶推导小节；所有纯 NumPy 零 GPU 核均位于 [`ctc_rnnt_beam.py`](../codes/chapters/ch05/core/ctc_rnnt_beam.py) 与 [`s2st_waitk_diarize.py`](../codes/chapters/ch05/core/s2st_waitk_diarize.py)，18 道练习入口为 [`chapter05_experiments.py`](../codes/chapters/ch05/chapter05_experiments.py)。

> **最小操作指标盒 #2（语音识别、翻译与多说话人评测口径，详表与陷阱见第 13 章）**
>
> - **词错误率 / 字错误率** $\mathrm{WER} = (N_S + N_D + N_I)/N\ (\downarrow)$、$\mathrm{CER}\ (\downarrow)$：由替换数 $N_S$、删除数 $N_D$、插入数 $N_I$ 除以参考长度 $N$ 定义（与第 3 章判别器 $\mathcal{D}_\phi$ 符号区分）。**评测红线提醒**：大小写、标点、口语填充词与数字拼写归一化可使同一句预测的 $\mathrm{WER}$ 相差数十个百分点，跨论文比较须确认一致的归一化脚本（`→ 第 13 章`）。
> - **翻译质量与同传延迟** $\mathrm{BLEU}\ (\uparrow)$ / $\mathrm{ASR\text{-}BLEU}\ (\uparrow)$、$\mathrm{AL}/\mathrm{LAAL}\ (\downarrow)$：$\mathrm{BLEU}$ 度量译文 $n$-gram 重合度；$\mathrm{AL}/\mathrm{LAAL}$ 度量同传相对理想匀速策略的平均滞后时长（单位为词步或毫秒，`LAAL` 消除了欠生成与过生成的负延迟漏洞，`→ 第 13 章`）。
> - **日志错误率** $\mathrm{DER} = (D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}})/D_{\mathrm{ref}}\ (\downarrow)$：最优一对一说话人映射下的漏检、虚警与身份混淆时长占比（`→ 第 13 章`）。
> - **最小置换多说话人词错误率** $\mathrm{cpWER}\ (\downarrow)$ 与时间约束版 $\mathrm{tcpWER}\ (\downarrow)$：按说话人拼接全文后在全部置换中取最小编辑距离；`tcpWER` 增加时间容差门控 $\Delta$，防止跨时段偶合匹配（`→ 第 13 章`）。

---

<a name="sec-5-1"></a>

## 5.1 语音识别范式演进：CTC、RNN-T 格点、AED 与 LLM-ASR

自动语音识别的目标是将长度为 $T$ 的声学特征序列 $\mathbf{X} = (\mathbf{x}_1, \dots, \mathbf{x}_T)$ 映射为长度为 $U$ 的目标 token 序列 $\mathbf{y} = (y_1, \dots, y_U)$，其中 token 来自词表 $\mathcal{V}$（汉字、字符或 BPE 子词）。从经典端到端模型到 2025～2026 年的语音大模型，工业界先后形成了 **CTC**、**RNN-T / TDT**、**AED** 与 **Encoder–Projector–LLM** 四大范式。

为了直观把握不同范式的本质差异，可以按“是否保留严格时间单调性”与“内部语言建模能力强弱”两个维度切分：CTC 与换能器（RNN-T / TDT）把声学帧与文本死死锁在单调格点上，而 AED 与 LLM-ASR 则用全局注意力换取强大的语义纠错与指令跟随能力。

<a name="sec-5-1-1"></a>

### 5.1.1 CTC 贪心失配与前缀束搜索（衔接第 0 章）

第 0 章 `§0.4.1` 已经用一维扩展序列 $\mathbf{y}' = (\varnothing, y_1, \varnothing, \dots, y_U, \varnothing)$ 推导了 CTC 的前向动态规划与精准梯度。回顾其核心假设：给定编码器隐状态 $\mathbf{H} = \mathrm{Enc}(\mathbf{X})$，CTC 假定各帧输出彼此条件独立，并把折叠到同一文本的多条路径概率相加：

$$P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) = \sum_{\boldsymbol{\pi} \in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} P(\pi_t \mid \mathbf{h}_t) \tag{5-1}$$

推理阶段若采用**贪心解码**，每帧直接取最大概率符号再经 $\mathcal{B}$ 折叠，找到的是单条最优路径 $\arg\max_{\boldsymbol{\pi}} P(\boldsymbol{\pi} \mid \mathbf{X})$，而非边缘概率最大的文本 $\arg\max_{\mathbf{y}} P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})$。在实验 `E05-02` 的 2 帧反例中，设词表为 $\{\varnothing, \mathrm{a}\}$，两帧输出均为 $[0.55, 0.45]$：

- **贪心解码**：单条最高路径为 $(\varnothing, \varnothing)$，概率仅 $0.55^2 = 0.3025$，折叠输出空串 `""`。
- **前缀束搜索**：实时合并折叠为 `"a"` 的三条路径 $(\varnothing,\mathrm{a})$、$(\mathrm{a},\varnothing)$ 与 $(\mathrm{a},\mathrm{a})$，概率和为 $0.2475 + 0.2475 + 0.2025 = 0.6975$，超过空串两倍以上。

**前缀束搜索（Prefix Beam Search）**对每个候选前缀 $\ell$ 维护两条分轨对数概率：以空白结尾的 $P_{\mathrm{b}}(\ell, t)$ 与以非空白结尾的 $P_{\mathrm{nb}}(\ell, t)$，总概率 $P(\ell, t) = P_{\mathrm{b}}(\ell, t) + P_{\mathrm{nb}}(\ell, t)$。递推时区分“重复字符不隔空白合并”与“隔空白扩展叠字”两种情况：

$$\begin{aligned}
P_{\mathrm{b}}(\ell, t) &= P(\ell, t-1)\, P(\varnothing \mid \mathbf{h}_t), \\
P_{\mathrm{nb}}(\ell, t) &\mathrel{+}= P_{\mathrm{nb}}(\ell, t-1)\, P(\ell_{\mathrm{end}} \mid \mathbf{h}_t), \\
P_{\mathrm{nb}}(\ell \oplus k, t) &\mathrel{+}= \begin{cases}
P_{\mathrm{b}}(\ell, t-1)\, P(k \mid \mathbf{h}_t), & \text{if } k = \ell_{\mathrm{end}}, \\
P(\ell, t-1)\, P(k \mid \mathbf{h}_t), & \text{if } k \ne \ell_{\mathrm{end}}.
\end{cases}
\end{aligned} \tag{5-2}$$

在 `E05-02` 中，用充分大束宽运行式 (5-2) 计算第 0 章 3 帧锚点例，结果与第 0 章 [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) 的 `ctc_forward_logprob` 精确一致（误差 $5.55 \times 10^{-17}$）。但无论束宽多大，CTC 的两大固有局限无法靠搜索根治：其一是帧间条件独立使其缺乏内置语言模型，其二是每帧至多吐出一个字符，硬性要求 $U \le T$。

<a name="sec-5-1-2"></a>

### 5.1.2 从一维 CTC 到二维 $(t,u)$ RNN-T 格点：五步完整推导

为了同时打破 CTC 的“条件独立假设”与“$U \le T$ 长度锁死”，Graves（`arXiv:1211.3711`）提出了 **RNN 换能器（RNN-Transducer, RNN-T）**。以下严格按照五步展开协议剖析其二维对齐格点。

#### 第一步：物理与信息论直觉

如果把一维 CTC 看作一条只能沿时间轴向右移动的传送带，那么 RNN-T 就是一张横轴为声学帧 $t$、纵轴为已吐出文本索引 $u$ 的二维棋盘。每走一步只有两种动作：发射空白符 $\varnothing$ 表示“这一帧听完了，向右看下一帧”（$t \to t+1$）；发射实 token $y_{u+1}$ 表示“就着当前帧多写一个字，向上走一格”（$u \to u+1$）。因为同一帧可以连续向上迈多步，即使说话极快导致字符数大于帧数也能从容应对，且每步落子都能回头看见已经写下的完整上文。

#### 第二步：极小手算玩具例（$T=2,\ U=1$ 与 $T=3,\ U=2$）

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

在实验 `E05-03` 中，我们对 $T=3, U=2$ 格点（$\binom{4}{2}=6$ 条路径）及 $T=2, U=3$ 格点（$U>T$，共 $4$ 条路径）执行了独立暴力枚举核验，前向 DP 与暴力求和的最大对数误差不超过 $8.88 \times 10^{-16}$。

#### 第三步：零跳步数学推导与退化极限自检

RNN-T 由三个协同网络构成，按照全书符号规范 `N1`，以 $t \in \{1,\dots,T\}$ 索引声学帧、以 $u \in \{0,\dots,U\}$ 索引已生成的文本前缀长度：

1. **转录网络（声学编码器）**：将声学特征映射为隐向量 $\mathbf{h}_t = \mathrm{Enc}(\mathbf{X})_t \in \mathbb{R}^d$。
2. **预测网络（自回归内部语言模型）**：仅依据历史非空白 token 输出语言状态 $\mathbf{g}_u = \mathrm{Pred}(\langle\mathrm{bos}\rangle, y_1, \dots, y_u) \in \mathbb{R}^d$。
3. **联合网络（Joint Network）**：在每个二维格点 $(t,u)$ 上融合声学与语言状态，经非线性激活 $\phi$（常用 $\tanh$ 或 $\mathrm{ReLU}$）投射至扩充词表 $\mathcal{V}' = \mathcal{V} \cup \{\varnothing\}$：

$$\mathbf{z}_{t,u} = \mathbf{W}_{\mathrm{out}}\,\phi\!\left(\mathbf{W}_{\mathrm{enc}}\mathbf{h}_t + \mathbf{W}_{\mathrm{pred}}\mathbf{g}_u + \mathbf{b}\right), \qquad P(k \mid t, u) = \mathrm{softmax}(\mathbf{z}_{t,u})_k \tag{5-3}$$

记 $y(t,u) \triangleq P(y_{u+1} \mid t,u)$ 为在 $(t,u)$ 发射下一个目标 token 的概率，$\varnothing(t,u) \triangleq P(\varnothing \mid t,u)$ 为发射空白换帧的概率。定义前向变量 $\alpha(t,u)$ 为从 $(1,0)$ 出发、所有到达格点 $(t,u)$ 且尚未在 $(t,u)$ 发射符号的合法前缀路径总概率。由于到达 $(t,u)$ 的最后一步只可能来自左邻 $(t-1,u)$ 的空白转移，或下邻 $(t,u-1)$ 的标签转移，二者互斥且穷尽，于是得到零跳步递推式：

$$\begin{aligned}
\alpha(1, 0) &= 1, \\
\alpha(t, u) &= \alpha(t-1, u)\,\varnothing(t-1, u) + \alpha(t, u-1)\,y(t, u-1), \qquad (t,u) \ne (1,0), \\
P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}) &= \alpha(T, U)\,\varnothing(T, U), \qquad \mathcal{L}_{\mathrm{RNN\text{-}T}} = -\ln P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}).
\end{aligned} \tag{5-4}$$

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
\end{aligned} \tag{5-5}$$

**退化极限自检**：第一，考察**极速说话极限 $U > T$**——在 CTC 中路径数直接归零，而在式 (5-4) 中只要存在纵向转移，合法路径数仍为精确正整数 $\binom{T+U-1}{U} > 0$（`E05-03` 中 $T=2,U=3$ 精确给出 $4$ 条路径）。第二，考察**空标签极限 $U=0$**——所有纵向转移消失，式 (5-4) 退化为全空白连乘 $\prod_{t=1}^{T}\varnothing(t,0)$，与一维 CTC 空串似然一致。

第三，考察**显存复杂度**：联合网络需物化 $(B, T, U+1, |\mathcal{V}'|)$ 四维张量，若 $T=500, U=100, |\mathcal{V}'|=4096$，单样本 FP32 即占约 $800\ \mathrm{MiB}$。工程训练普遍采用 `k2 / Pruned RNN-T` 仅在对齐带状窗口内计算联合网络，可将显存压低十倍以上。

#### 第四步与第五步：图示导读与失效边界

对照后文 **图 105** 的二维格点即可直观看到，每条合法对齐路径都是从左下角走到右上角的阶梯折线：水平段消耗声学帧、竖直段输出文字。

> **本节失效边界**：标准 RNN-T 贪心解码在极端噪声或分布外静音下，可能在同一帧 $t$ 陷入连续发射非空白 token 的竖直死循环；工业实现必须配置单帧最大吐字上限（如 `max_symbols_per_step = 5`）强制跳帧。

<a name="sec-5-1-3"></a>

### 5.1.3 token 与时长联合换能器（TDT）跳帧加速

仔细观察标准 RNN-T 的阶梯路径会发现一项显著的算力浪费：在 $12.5\ \mathrm{Hz}$ 或 $25\ \mathrm{Hz}$ 的声学帧序列中，绝大多数步都在反复发射空白符 $\varnothing$，仅为了把时间指针逐帧挪过长元音或停顿。每一步都必须唤醒一次联合网络，使一次 $T$ 帧、$U$ token 的解码至少耗时 $T + U$ 次联合网络求值。

**token 与时长联合换能器（Token-and-Duration Transducer, TDT）**（Xu et al., `arXiv:2304.06795`）将联合网络的输出头解耦为两个条件独立的因子分布：token 分布 $P_{\mathrm{tok}}(v \mid t, u)$ 与离散跳帧时长分布 $P_{\mathrm{dur}}(d \mid t, u)$，其中跳帧步长 $d \in \{0, 1, \dots, D_{\max}\}$（典型配置 $D_{\max}=4$）：

$$P(v, d \mid t, u) = P_{\mathrm{tok}}(v \mid t, u)\cdot P_{\mathrm{dur}}(d \mid t, u) \tag{5-6}$$

转移规则随之推广：发射非空白 token $v$ 与时长 $d \ge 0$ 时，状态直接斜跳至 $(t + d, u + 1)$；发射空白符 $\varnothing$ 时则约束时长 $d \ge 1$（防止原地踏步死循环），直接横跳至 $(t + d, u)$。于是前向递推推广为对所有合法步长的求和：

$$\begin{aligned}
\alpha_{\mathrm{TDT}}(t, u) &= \sum_{d=1}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u)\, P_{\mathrm{tok}}(\varnothing \mid t-d, u)\, P_{\mathrm{dur}}^{(\varnothing)}(d \mid t-d, u) \\
&\quad + \sum_{d=0}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u-1)\, P_{\mathrm{tok}}(y_u \mid t-d, u-1)\, P_{\mathrm{dur}}(d \mid t-d, u-1)
\end{aligned} \tag{5-7}$$

**退化极限自检**：当令 $D_{\max}=1$，并强制非空白转移取 $P_{\mathrm{dur}}(d=0)=1$、空白转移取 $P_{\mathrm{dur}}^{(\varnothing)}(d=1)=1$ 时，式 (5-7) 第一项仅留 $d=1$、第二项仅留 $d=0$，与标准 RNN-T 的式 (5-4) 逐项重合。

在 `E05-04` 中，该退化误差精确为 `0.0`。对一段 $T=100$ 帧、含 $16$ token 的话语，标准 RNN-T 需 $116$ 次联合网络求值，而 $D_{\max}=4$ 的 TDT 仅需 **$33$ 次**（减少 $71.55\%$、加速 **$3.515\times$**），且天然产出词级时间戳。这正是 NVIDIA **Parakeet-TDT** 吞吐领先的底层数学原因。

<a name="sec-5-1-4"></a>

### 5.1.4 AED、Whisper 解剖与 Encoder–Projector–LLM 架构

与强制单调对齐的 CTC / RNN-T 不同，**注意力编码器-解码器（AED）**直接通过全局交叉注意力自回归建模目标序列：

$$P_{\mathrm{AED}}(\mathbf{y} \mid \mathbf{X}) = \prod_{u=1}^{U} P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right), \qquad \mathcal{L}_{\mathrm{AED}} = -\sum_{u=1}^{U} \ln P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right) \tag{5-8}$$

声学编码器主干经历了两代演进：**Conformer**（Gulati et al., `arXiv:2005.08100`）以马卡龙前馈块夹心多头自注意力与深度可分离卷积，兼顾全局上下文与局部音素结构；**FastConformer**（Rekesh et al., `arXiv:2305.05084`）改用 $8\times$ 下采样（编码提速约 $2.8\times$），并可选局部窗口注意力处理数小时长音频。

工业界还广泛采用**混合 CTC/AED 联合训练** $\mathcal{L} = \lambda\mathcal{L}_{\mathrm{CTC}} + (1-\lambda)\mathcal{L}_{\mathrm{AED}}$（常取 $\lambda \approx 0.3$），借辅助 CTC 约束强制编码器保持单调对齐并稳定注意力收敛。

**深度解剖：Whisper AED 解码机制（`arXiv:2212.04356`）**。OpenAI Whisper 采用标准 Transformer 编码器-解码器，在 68 万小时（v3 扩至 500 万小时）弱监督多语音频上证明了规模效应，其工程细节包含三项标志性设计：

1. **固定 30 秒梅尔窗口**：输入 16 kHz 语音提取 80 维（v3 为 128 维）对数梅尔谱（帧移 $10\ \mathrm{ms}$，$3{,}000$ 帧），经两层步幅卷积压缩至 $50\ \mathrm{Hz}$（$1{,}500$ 帧）并叠加固定 30 秒绝对位置编码。
2. **多任务控制 token 前缀**：解码器以 `<|startoftranscript|><|lang|><|transcribe/translate|><|notimestamps|>` 统一调度语种识别、转写、英译与 20 ms 量化时间戳预测。
3. **推理防御启发式**：由于纯 AED 缺乏单调硬约束，Whisper 推理时依赖**压缩比阈值**（检测复读循环）、**无语音概率阈值** `no_speech_prob` 以及**温度退火回退**。当首轮贪心触发高压缩比或低平均对数概率时，解码器自动按 $0.0 \to 0.2 \to \dots \to 1.0$ 升温重采样。

**完全开放数据与配方对照：CMU OWSM 家族**。由于 Whisper 训练语料闭源，卡内基梅隆大学与 ESPnet 推出了完全公开数据与复现配方的 **OWSM** 系列（Apache-2.0）：**`OWSM v3.1`**（Peng 等，`arXiv:2401.16658`）以 E-Branchformer 编码器在 18 万小时 151 语种上大幅提速；**`OWSM-CTC`**（`arXiv:2402.12654`）改用纯编码器非自回归 CTC 根治解码器幻觉循环；**`OWSM v4`**（`arXiv:2506.00338`）进一步结合清洗后的 YODAS 网络语料验证了透明数据缩放律。

![图25 不同语音识别范式在洁净与噪声条件下的词错误率与对齐机制对比](../figures/fig25_ch05_ctc_vs_aed_wer.png)

**图 25** 展示了经典 CTC、RNN-T/TDT、AED 与 LLM-ASR 四类范式在错误率与鲁棒性上的分层格局。2024～2026 年，语音识别进一步迈入 **Encoder–Projector–LLM** 范式：用预训练语音编码器 $\mathrm{Enc}_\phi$ 提取 $25\sim 50\ \mathrm{Hz}$ 连续声学特征，经时间下采样投影器 $\mathrm{Proj}_\psi$ 压缩长度后拼接进文本大模型前缀，直接以标准语言模型交叉熵训练：

$$\mathcal{L}_{\mathrm{LLM\text{-}ASR}} = -\sum_{u=1}^{U} \ln P_{\theta}\!\left(y_u \;\middle|\; \mathbf{p}_{\mathrm{ctx}},\, \mathrm{Proj}_\psi(\mathrm{Enc}_\phi(\mathbf{X})),\, \mathbf{y}_{<u}\right) \tag{5-9}$$

**SLAM-ASR**（`arXiv:2402.08846`；框架 `arXiv:2601.09385`）证明冻结编码器与冻结大语言模型、仅训练一层帧拼接线性投影器即可在英文识别上取得极强效果。**Seed-ASR**（`arXiv:2407.04675`）将 2B 自监督 Conformer 经 $4\times$ 帧拼接（$40\ \mathrm{ms} \to 160\ \mathrm{ms}$）接入大模型，实现 $10\%\sim 40\%$ 相对错误率下降与原生上下文热词理解。

在 `E05-05` 中，对 30 秒音频做率域核算：$100\ \mathrm{Hz}$ 梅尔谱经 $2\times$ 卷积降至 $50\ \mathrm{Hz}$（$1{,}500$ 帧），再经 $4\times$ 或 $8\times$ 适配器压缩至 $12.5\ \mathrm{Hz}$（$375$ token）或 $6.25\ \mathrm{Hz}$（$188$ token），从而与人类约 $3\sim 4\ \mathrm{tokens/s}$ 的语速衔接。

![图104 Encoder-Projector-LLM 语音识别管线与三类适配器结构示意](../figures/fig104_concept_llm_asr_pipeline.png)

**图 104** 对比了 `FunASR` 中封装的三类经典适配器（线性帧拼接 MLP、64 查询滑窗 Q-Former 与 2 层下采样 Transformer）如何跨越声学帧与大模型 token 的速率鸿沟。同时必须正视 AED 与 LLM-ASR 在超过 30 秒长音频上的两大短板——窗口切词与时间戳漂移，工业界主流解法汇于下表：

| 长音频与强制对齐系统 | 一手出处 | 长音频切分策略（数小时级） | 词级时间戳对齐机制 | 优势与适用边界 |
|---|---|---|---|---|
| **WhisperX** | Bain et al., `arXiv:2303.00747` | 神经 VAD 在自然停顿处切分并合并（$\le 30\ \mathrm{s}$），支持批量并行推理（提速约 $12\times$） | 丢弃 Whisper 自带时间戳，外挂 `wav2vec 2.0` 音素模型与动态时间规整（DTW） | 词界精度高，但须为每种目标语种准备独立音素模型 |
| **NeMo Forced Aligner（NFA）** | Rastorgueva et al., Interspeech 2023 | 基于 `FastConformer-CTC` 启用局部注意力滑窗，线性扩展至 1 小时以上音频 | 在 CTC 逐帧 logits 上执行解耦 Viterbi 强制对齐，输出词/句级时间边界 | 单调保证、工业稳健，依赖对应语种的 CTC 模型 |
| **Qwen3-ForcedAligner-0.6B** | Alibaba Qwen, `arXiv:2601.21337` | 原生支持 3～5 分钟窗口，更长音频采用带偏移追踪的分块顺序对齐 | **非自回归 LLM 槽位填充**：在转写文本中插入时间戳槽位，单次前向并行预测全部起止时刻 | 无自回归累积漂移，支持 11 种语言与批量引擎加速 |

<a name="sec-5-1-5"></a>

### 5.1.5 2025～2026 工业与开源前沿谱系（协议分栏与架构锚点）

在选型之前，须严格区分 **2026 年 12 月** Open ASR Leaderboard 的**两套评测协议**，二者不可跨口径混比；完整动态榜单与细分语料得分统一归口 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)、[手册 06 HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 及[第 13 章 §13.4](13_evaluation-benchmarks-selection.md#sec-13-4)：

- **传统 8 数据集套件（Legacy 8-Set）**：涵盖 AMI、Earnings22、GigaSpeech、LibriSpeech-clean/other、SPGISpeech、TED-LIUM v3 与 VoxPopuli（对应图 27 与 `E05-05` 历史基准）。
- **2026 修订 9 数据集套件（v1.18.0，含高噪 URGENT24）**：退役已饱和的 LibriSpeech，引入强噪远场 **URGENT24** 与 2 个私有测试集（7 公开集 + 2 私有集），并在单卡 H200 上统一测速 $\mathrm{RTFx} = T_{\mathrm{audio}} / T_{\mathrm{compute}}$。引入 URGENT24 会令同一模型的宏平均 WER 抬升 $+0.5\sim 1.8$ 个百分点，例如 `Qwen3-ASR-1.7B` 由 `5.59%` 升至 `6.15%`，`Parakeet-TDT v3` 由 `6.32%` 升至 `6.95%`。

下表聚焦 2026 年四大架构路线的帕累托锚点与商业许可边界，去除了与 `HB-06` 重复的逐集细分列：

| 架构锚点与参数规模 | 架构范式（编码器 / 解码器） | 评测口径与英文 WER（% $\downarrow$） | 吞吐 $\mathrm{RTFx}$（$\uparrow$） | 商用许可与核心工程特性（一手出处） |
|---|---|---|---|---|
| **Cohere Transcribe 2**（2B / Nano 450M） | FastConformer / 轻量 Transformer 解码器 | **2026 9-Set**: **4.97**（7 公开 **4.39**）；Nano 5.77 / 5.22 | $8{,}718\times$ / **$20{,}472\times$**（H200） | **Apache-2.0**；14 语种、原生词时间戳、自动 LID 及可切换逐字/规整模式（CohereLabs HF） |
| **IBM Granite Speech 5.0 TurboCTC**（470M） | 金字塔 Conformer / **非自回归 CTC** | **论文 7-Set**: **5.51**（10 月 7 语）/ 5.72；**9-Set**: 7.41（EN-v1） | **$13{,}715\times$** / **$21{,}435\times$**（H200） | **Apache-2.0**；块对角自注意力 + 中间自条件，以 17 倍小体积全面超越旧版 `Granite-3.3-8B`（`2505.08699` 31×，`arXiv:2609.20104`） |
| **Qwen3-ASR-1.7B**（及 0.6B） | AuT 编码器 / Qwen3 LLM | **Legacy 8-Set**: **5.59**；**9-Set**: 6.15 | $836\times$（H200）；0.6B 达 $2{,}000\times$（C=128） | **Apache-2.0**；30 语种 + 22 种中文方言，AISHELL-2 CER **2.71%**、SpeechIO **2.88%**，支持歌声识别（`arXiv:2601.21337`） |
| **Canary-Qwen-2.5B** & **Canary-1B-v2** | FastConformer / Qwen3 或 AED | **Legacy 8-Set**: **5.63**（2.5B） | $418.28\times$（2.5B） | 均为 **CC-BY-4.0** 商用友好（`L04`）；`Canary-1B-v2` 基于百万小时 **Granary**（`arXiv:2505.13404`）支持 25 门欧洲语言 ASR+AST（`arXiv:2509.14128`） |
| **Parakeet-TDT-0.6B v2 / v3** | FastConformer / **TDT 换能器** | **Legacy 8-Set**: **6.05**（v2）/ 6.32（v3）；**9-Set**: 6.95（v3） | $3{,}386\times$（A100）/ **$14{,}320\times$**（H200 v3） | **CC-BY-4.0** 商用友好；无幻觉循环、原生词时间戳，v3 依托 **Granary**（`2505.13404`）扩展至 25 门欧洲语言（`arXiv:2509.14128`） |
| **Whisper-large-v3 / turbo** | Conv1D + 32 编 32 解 / 4 解 AED | **Legacy 8-Set**: 7.44 / 7.83；**9-Set**: 8.24 | $145.51\times$（旧）/ $471\times$（H200） | **MIT** 99 语种经典基线；在中文 AISHELL-1（5.14%）与会议（18.87%）明显落后专精模型（`2212.04356`） |

除通用英文帕累托前沿外，中文、超多语、端侧实时与长音频联合场景还形成了七支不可替代的 2025～2026 代表生态：

1. **FireRedASR2S（`arXiv:2603.10420`，Apache-2.0）**：在初代 `FireRedASR`（`arXiv:2501.14350`，AED 1.1B 3.18% / LLM 8.3B 3.05%）基础上升级为全栈工业套件，统一 `FireRedASR2-LLM`（四大中文测试集平均 CER 降至 **2.89%**，19 种方言平均 **11.55%**，兼顾歌声识别）、`FireRedVAD`（0.6M）、`FireRedLID`（100+ 语种）与 `FireRedPunc`。
2. **SenseVoice（`arXiv:2407.04051`）与 Fun-ASR（`arXiv:2509.12508`）**：`SenseVoice` 以低帧率堆叠 LFR（`lfr_m=7, lfr_n=6`）将步长压至 $60\ \mathrm{ms}$、帧率 **$16.67\ \mathrm{Hz}$**，驱动 SANM 编码器单次并行输出转写、LID、情感与笑声/掌声事件。`Fun-ASR / FunASR-Nano`（~800M）以 SANM + 2 层适配器 + Qwen-0.6B 为底座，保留辅助 CTC 分支做强制对齐与热词检出，并结合强化学习抑制误触发（RL 推导见第 11 章）。
3. **Dolphin ASR（`arXiv:2503.20212`，Apache-2.0）与 GLM-ASR-Nano-2512**：`Dolphin` 覆盖 40 种东方语言与 22 种中文方言（21.2 万小时），以 E-Branchformer + 双级语种/方言 token 前缀统一 ASR/VAD/LID；`GLM-ASR-Nano-2512` 则针对低音量耳语与中文方言优化，支持 vLLM 原生加速。
4. **Meta Omnilingual ASR（`arXiv:2511.09690`，Apache-2.0）**：将 wav2vec 2.0 自监督编码器扩展至 **7B** 参数并结合类大模型编解码结构，原生覆盖 **1,600+ 语种**（含 500+ 此前无开源模型覆盖的语种），支持通过上下文少样本示例零微调接入新语言。
5. **Mistral Voxtral（`arXiv:2507.13264`）与 Voxtral Realtime（`arXiv:2602.11298`，Apache-2.0）**：`Voxtral`（Mini 3B / Small 24B）支持 40 分钟长音频转写与问答；`Voxtral Realtime` 引入因果音频编码器、**自适应 RMS-Norm 延迟条件化**与延迟流建模（DSM），实现亚秒级流式识别（其商业演进 `Voxtral Transcribe 3` 在 9-Set 达 `5.89%` WER）。
6. **端侧实时与长会议专精——Moonshine v1/v2、X-ASR 与 VibeVoice-ASR**：**Moonshine v1**（`arXiv:2410.15608`）以 RoPE 变长编码省去 Whisper 的 30 秒补零浪费，**Moonshine v2**（`arXiv:2602.12241`，MIT 英文与流式权重）提出遍历流式编码器将首字延迟与句长解耦；**X-ASR Zipformer** 通过多块统一训练支持纯 CPU `sherpa-onnx` 的 `160～1920 ms` 自由切换，分块放宽至 `960 ms` 时 LibriSpeech-other WER 由 `8.75%` 降至 `6.77%`；**Microsoft VibeVoice-ASR**（`arXiv:2601.18184`，MIT）则依托 $7.5\ \mathrm{Hz}$ 超低帧率连续编码器，实现小时级会议的单次无切块转写与说话人归属（连续潜空间原理见第 15 章）。
7. **商业云端锚点——ElevenLabs Scribe v3 与 Google Chirp 3**：`Scribe v3` 覆盖 90+ 语种，在 9-Set 公开 7 集达 `5.38%`、URGENT24 达 `9.18%`，按 `$0.20–$0.38/hr` 计费，自带词时间戳、日志与临床专版 `Scribe v3 Live Medical`（临床声学详见第 18 章）；`Chirp 3` 则提供云端多语转写、说话人日志与 10 秒瞬时音色定制。

![图27 2025–2026 开源语音识别前沿：错误率与吞吐率帕累托前沿对比](../figures/fig27_ch05_open_asr_frontier.png)

读**图 27** 及实验 `E05-05` 时需兼顾两代前沿格局：在传统 8 数据集 6 模型历史面板上，`Canary-Qwen-2.5B`（5.63% @ 418×）与 `Parakeet-TDT-0.6B v2`（6.05% @ 3,386×，较 Whisper-v3 快 **$23.27\times$**）组成双极前沿；而在 2026 年底的新协议与新架构下，**非自回归 TurboCTC（Granite 5.0，`21,435×`）**与 **FastConformer 紧凑编解码（Cohere Transcribe 2，`4.97%`）**再次印证了同一工程铁律——纯大模型解码并非在全部吞吐与精度维度上取代声学专精架构。

---

<a name="sec-5-2"></a>

## 5.2 流式转写、热词偏置、幻觉抑制与后 ASR 文本层

离线转写看平均错误率，而实时字幕与 Voice Agent 看的是首字延迟、停顿判尾、专有名词命中率以及能否过滤掉静音幻觉和脏文本。本节沿着真实流式管线的信号流向，依次拆解分块编码与端点检测、热词偏置、静音幻觉抑制以及后 ASR 文本接口四道关键防线。

<a name="sec-5-2-1"></a>

### 5.2.1 `[★★ 进阶选读]` 流式 RNN-T $(t,u)$、分块因果 LLM-ASR 与三规则端点检测

标准 Encoder–Projector–LLM 架构天然是离线的：编码器使用双向全句自注意力，大模型必须等整句投影特征全部进满 Prefill 窗口才吐出第一个词。要打破这一瓶颈，现代流式 ASR 围绕三个耦合环节协同改造：

1. **分块因果编码与状态缓存**：将双向自注意力替换为固定时长（如 $160\sim 1{,}280\ \mathrm{ms}$）的因果分块注意力，跨块复用编码器 KV 缓存使算力保持线性 $O(T)$。**CUSIDE**（`arXiv:2203.16758`）在因果块末尾递归模拟未来右上下文以弥补无前瞻损失；**SpeechLLM-XL**（`arXiv:2410.03752`）利用 CTC 强制对齐将训练文本切分到对应音频块，以 `(音频块, 对齐文本)` 交错序列驱动解码器实现无限时长流式识别；**NIM4-ASR**（`arXiv:2604.18105`）进一步复用跨块中间激活以压低大模型流式 Prefill 延迟。
2. **连续积分触发（CIF）与 CTC 引导对齐**：为打通逐帧音频与逐词解码的边界，**CIF**（Dong & Xu, `arXiv:1905.11235`，也是 Paraformer 的对齐基石）为每帧预测标量权重 $\alpha_t = \sigma(\mathbf{w}^\top\mathbf{h}_t)\in(0,1)$ 并沿时间累加，每逢累计权重越过阈值 $\beta_{\mathrm{cif}} = 1.0$ 即触发一次积分输出，配以数量损失 $\mathcal{L}_{\mathrm{qua}} = |\sum_{t=1}^{T}\alpha_t - U|$ 对齐 token 总数：

$$\mathbf{c}_i = \sum_{t} \tilde{\alpha}_{t,i}\,\mathbf{h}_t, \qquad \sum_{t} \tilde{\alpha}_{t,i} = 1, \qquad \mathcal{L}_{\mathrm{qua}} = \left|\sum_{t=1}^{T} \alpha_t - U\right| \tag{5-10}$$

3. **token 发射策略（Read/Write Policy）与流式会话模式**：太早吐字会导致字幕剧烈抖动，太晚吐字则拉高首字延迟。2026 年前沿方法包括为仅解码器 LLM 配备最小延迟正则化的单调分块策略（**MoChA**，`arXiv:2601.22779`）、将时间填充标记与词汇预测解耦的因子化延迟流（**F-DSM**，`arXiv:2610.04333`）——与 `Voxtral Realtime`（`arXiv:2602.11298`）延迟流设计呼应——以及面向全双工智能体的置信度门控提交策略（**X2Streaming-ASR**，`arXiv:2609.08672`）。在具体工程部署中，如 `Qwen3-ASR` 端侧流式与 `Moonshine v2`（`arXiv:2602.12241`）遍历编码器，常按延迟与稳定度权衡暴露三种会话模式：**原生 token 流式**（约 $100\ \mathrm{ms}$ 极低延迟，偶见中文字块拼接毛刺）、**固定无重叠窗口**与**累积重译加已确认前缀**（最高精度，结合前端 VAD 跳静音并在句末跑全音频精修）。

流式识别还需要明确“何时判定一句话已经说完”，避免无限等待或误切停顿。在纯 CPU 端侧换能器（如 `sherpa-onnx` Zipformer）中，经过长期生产验证的是**三规则端点检测（3-Rule Endpointing）**，其判定逻辑可直接写成显式分段谓词（对应 `E05-06`）：

$$\mathrm{End}(s_{\mathrm{trail}}, h_{\mathrm{sp}}, d_{\mathrm{utt}}) =
\mathbb{I}\!\left[d_{\mathrm{utt}} \ge D_{\mathrm{ep},3}\right] \;\vee\;
\mathbb{I}\!\left[\neg h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},1}\right] \;\vee\;
\mathbb{I}\!\left[h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},2}\right] \tag{5-11}$$

典型语音交互取值为：规则一 $D_{\mathrm{ep},1} = 1.8\ \mathrm{s}$（尚未解出任何有效文字时的初始静音超时，防止误唤醒挂起）、规则二 $D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$（已有语音输出后的句尾短静音收尾，容忍 $0.30\ \mathrm{s}$ 句内换气停顿）与规则三 $D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$（强制句长上限，确保连续独白也能定时落盘释放缓存）。

![图26 流式换能器与分块编码器在延迟-错误率曲线及三规则端点上的权衡](../figures/fig26_ch05_rnnt_streaming_latency.png)

读**图 26** 时应留意音频评测红线 #3：任何宣称“流式实时”的系统都必须同时标明**算法前瞻帧长**（如 `160 ms` vs. `960 ms`）、**端点尾静音阈值**以及**硬件型号与并发路数**，否则无法判断其真实交互响应。

<a name="sec-5-2-2"></a>

### 5.2.2 上下文热词偏置：提示词稀释、前缀树浅融合与 TCPGen

通用 ASR 在长尾专有名词（联系人姓名、新药通用名、代码标识符、企业产品线）上错误率极高。工业界按词表规模与模型底座分化出四条上下文偏置路线：

1. **大语言模型上下文提示**：把热词列表直接写入系统提示词（如 Seed-ASR、Fun-ASR）。它零架构改动且能利用语境区分同音词，但一旦热词超过 $100\sim 500$ 条，注意力被严重稀释，不仅拖慢首字延迟，还容易诱发**无中生有的热词误触发**。
2. **前缀树约束指针与浅融合（TCPGen / Trie Shallow Fusion）**：**CLAS**（`arXiv:1808.02480`）为偏置短语单独构建交叉注意力记忆库；**TCPGen**（Sun et al., `arXiv:2109.00627`；图神经扩展 `arXiv:2207.00857`）进一步将全部热词编织成子词前缀树（Trie），每步仅对树中合法后续 token 计算指针分布 $P_{\mathrm{ptr}}$，并通过可学习门控 $p_{\mathrm{gen}} \in [0,1]$ 与基座模型输出 $P_{\mathrm{base}}$ 做凸插值：

$$P(y_u \mid \mathbf{y}_{<u}, \mathbf{X}, \mathcal{T}) = \left(1 - p_{\mathrm{gen}}\right) P_{\mathrm{ptr}}(y_u \mid \mathbf{y}_{<u}, \mathcal{T}) + p_{\mathrm{gen}}\, P_{\mathrm{base}}(y_u \mid \mathbf{y}_{<u}, \mathbf{X}) \tag{5-12}$$

在纯 CTC / RNN-T 前缀束搜索中，等价的零参数轻量化版本是**前缀树浅融合加失败回滚**：每走通热词树的一个前缀 token 就加分 $+\beta_{\mathrm{hw}}$，但若后续跳出前缀树或在句尾未拼完完整热词，必须立即**全额扣除此前预支的过渡分**，避免半截路径污染排序。实验 `E05-07` 用 3 帧玩具例清晰揭示了偏置权重的双刃剑效应：

- **中等偏置 $\beta_{\mathrm{hw}}=0.5$**：在发音含糊的 `"bar / par"` 片段中成功挽救热词 `"par"`（token `[1, 2, 3]`），同时在清晰的非热词 `"bar"`（token `[4, 2, 3]`）上保持零误触发。
- **过度偏置 $\beta_{\mathrm{hw}}=2.0$**：总加成 $3 \times 2.0 = 6.0$ 压倒了声学对数似然差 $\ln(0.89/0.04) \approx 3.10$，导致清晰说出的 `"bar"` 被强行篡改为热词 `"par"`。

3. **海量热词跨模态检索 + 强化学习校准**：面对上万条企业词库，**Hotword Retrieval + GRPO**（Kong et al., `arXiv:2512.21828`）先用跨模态声文检索器（GLCLAP）召回与当前音频最相关的 Top-$K$ 候选词再送入提示，随后通过强化学习奖励真命中、惩罚假触发（群体相对策略优化细节归口第 11 章与附录 C `§21.1`）；另一条路线则是利用辅助 **CTC 声学检词头**（`arXiv:2605.18222`、Fun-ASR）先在帧级筛选出真正有声学依据的候选热词再交给大模型。

<a name="sec-5-2-3"></a>

### 5.2.3 `[★★ 进阶选读]` 静音幻觉机理、注意力探针与幻觉空间投影

Koenecke 等人在 **Careless Whisper**（`arXiv:2402.08021`，ACM FAccT 2024）中揭示了一个极具警示意义的失效模式：在长时间停顿、低信噪比噪声或失语症患者的缓慢语段中，约 $1\%$ 的 Whisper 转写出现整段无中生有的幻觉（如反复输出视频字幕套话“感谢观看，欢迎订阅”，其中约 $38\%$ 涉及编造药物、暴力或不当言论）。

2025～2026 年的机理研究定位出三大根因：第一是**语言先验接管**，当声学能量跌至底噪时，解码器注意力从音频键转向自身已生成文本，退化为自由续写；第二是 **Calm-Whisper**（Wang et al., `arXiv:2505.12969`）发现 Whisper 仅 **3/20 个异常解码器自注意力头**就贡献了超过 $75\%$ 的非语音幻觉；第三是在 SpeechLLM 中，静音段坍缩为高度相似的重复声学帧，恰好触发大模型的**归纳头（Induction Heads）**锁死在无限复读循环中。

针对上述机理，生产与前沿界形成了三层递进防线：

1. **前端 VAD 门控与局部头微调**：在一切 AED / LLM-ASR 之前串联轻量化神经 VAD（如 Silero VAD、FSMN-VAD 或 FireRedVAD）切除长静音，并在噪声段关闭跨窗历史提示 `condition_on_previous_text=False`。若需保留单模型能力，Calm-Whisper 冻结 $99\%$ 以上参数，仅对定位出的 3 个异常自注意力头用平衡非语音数据微调，在几乎不损正常 WER 的前提下消除静音幻觉。
2. **推理期注意力探针与噪声置信度校准**：Waldendorf 等人（Findings ACL 2026）基于解码期实时注意力分布构造轻量探针，包括落于音频键上的注意力质量占比 $\mathrm{AUDIORATIO}$ 与归一化音频注意力熵 $\mathrm{AUDIOENTROPY}$：

$$\begin{aligned}
\mathrm{AUDIORATIO} &= \sum_{j \in \mathcal{A}} w_j, \qquad \tilde{p}_j = \frac{w_j}{\mathrm{AUDIORATIO}}, \\
\mathrm{AUDIOENTROPY}_{\mathrm{norm}} &= -\frac{1}{\ln |\mathcal{A}|}\sum_{j \in \mathcal{A}} \tilde{p}_j \ln \tilde{p}_j
\end{aligned} \tag{5-13}$$

当正常发声时，注意力高度聚焦在对应音频帧（`E05-08` 中 $\mathrm{AUDIORATIO}=0.84$、归一化熵 $0.7076$）；一旦跌入静音幻觉，注意力逃离音频且在音频键上近乎均匀铺开（$\mathrm{AUDIORATIO}$ 骤降至 $0.12$、归一化熵升至 $1.0000$），探针即可实时拦截或触发重解码。同时，低信噪比下端到端 ASR 往往对错误 token 给出 $>0.7$ 的虚高概率，需配合温度缩放或选择性后校准降低期望校准误差（ECE），避免下游对话系统盲信高置信度误识。

3. **免训练表示干预——幻觉空间投影（Hallucination Space Projection）**：最新研究（`arXiv:2609.04561`）无需修改模型权重，仅收集一小批纯静音/背景噪声标定样本，提取解码器隐藏状态矩阵 $\mathbf{H}_{\mathrm{cal}} \in \mathbb{R}^{N_{\mathrm{cal}} \times d}$，经奇异值分解取前 $r$ 个右奇异向量组成正交基 $\mathbf{U} \in \mathbb{R}^{d \times r}$（满足 $\mathbf{U}^\top \mathbf{U} = \mathbf{I}_r$），推理期直接将每步隐状态投影到该幻觉子空间的正交补上：

$$\mathbf{P}_{\perp} = \mathbf{I}_d - \mathbf{U}\mathbf{U}^\top, \qquad \mathbf{h}' = \mathbf{P}_{\perp}\mathbf{h} = \mathbf{h} - \mathbf{U}\!\left(\mathbf{U}^\top\mathbf{h}\right) \tag{5-14}$$

**正交投影性质自检**：由 $\mathbf{U}^\top\mathbf{U}=\mathbf{I}_r$ 可直接展开验证幂等性 $\mathbf{P}_\perp^2 = \mathbf{I}_d - 2\mathbf{U}\mathbf{U}^\top + \mathbf{U}(\mathbf{U}^\top\mathbf{U})\mathbf{U}^\top = \mathbf{P}_\perp$，以及彻底清零性 $\mathbf{U}^\top\mathbf{h}' = \mathbf{U}^\top\mathbf{h} - (\mathbf{U}^\top\mathbf{U})\mathbf{U}^\top\mathbf{h} = \mathbf{0}$。

该方法在 Whisper 上零微调即可将相对静音幻觉率压低 **$88\%\sim 92\%$**（与稀疏自编码器 SAE 引导 `arXiv:2606.07473` 互补，SAE 机理剖析归口第 7 章）。在 `E05-08` 中，投影后幻觉子空间能量由 $2.4620$ 精准清零至 `0.0`，同时正交方向的有效语音表征能量保留率达 **$100.0\%$**。

下面提供本节配套的 3 段确定性合成试听音频，由 [`generate_ch05_audio.py`](../codes/chapters/ch05/examples/generate_ch05_audio.py) 生成，同组共享统一导出增益 `0.9316`（未经逐文件峰值归一化，试听前请先调低音量）：

| 试听音频链接（2.56 s，16 kHz 单声道，共享增益 0.9316） | 有效电平（dBFS） | 峰值电平（dBFS） | 听觉现象与对应声学机制 |
|---|---|---|---|
| [ch05_clean_speech_sim.wav](../codes/chapters/ch05/audio/ch05_clean_speech_sim.wav) | $-16.068$ | $-3.114$ | 洁净语音基准：说话人 A（$f_0\approx 122\ \mathrm{Hz}$）五音节共振峰与清辅音爆破 |
| [ch05_noisy_snr5_sim.wav](../codes/chapters/ch05/audio/ch05_noisy_snr5_sim.wav) | $-14.854$ | $-1.412$ | 精确 $+5.0\ \mathrm{dB}$ 信噪比带限多语噪声叠加：用于体会低信噪比下的音素掩蔽与置信度漂移 |
| [ch05_silence_halluc_trigger.wav](../codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav) | $-22.884$ | $-3.046$ | 静音幻觉触发探针：0.55 s 短语后接约 1.95 s 极低电平工频底噪（尾段 $-49.27\ \mathrm{dBFS}$），模拟无 VAD 时 AED 注意力塌缩区间 |

<a name="sec-5-2-4"></a>

### 5.2.4 后 ASR 文本层：DF-ASR 语义感知 ITN、标点恢复与 LCP 稳定器

生产语音智能体的大量故障并不出在声学模型，而出在 ASR 输出与下游大语言模型之间的**后 ASR 文本接口**。这一薄层承担三项核心职责：

1. **语义感知逆文本归一化（ITN）与禁转区间保护**：声学识别天然输出口语形式（`"二零二六年十二月七日下午三点半"`），而下游工具调用、账单检索与字幕阅读需要规范书面形式（`"2026年12月7日下午3:30"`）。传统基于加权有限状态机（WFST，如 WeTextProcessing / NeMo Sparrowhawk）的规则引擎速度快、可解释，却难以分辨上下文歧义。**DF-ASR**（Zhang et al., `arXiv:2609.02901`）提出联合监督口语与书面双形态，配合序列级 `ITN-MWER` 损失，并确立了 **`REQUIRE-ITN` 与 `FORBID-ITN` 协议**：日期、金额、百分比与时刻属于必须格式化的区间，而成语（`"一心一意"`）、约数（`"三五个人"`）与惯用词（`"万一"`）则属于避免过度转数字的保护区间。在实验 `E05-11` 中，缺乏禁转保护的朴素数字转换器会把 `"三五个人花了三百五十元"` 错改成 `"35个人花了350元"`（过改写错误 3 处、保护率 `0%`），而开启 `FORBID-ITN` 门控后必须格式化准确率与禁转保护率双双达到 **`100%`**。面向实时场景，Read-Tag-Write 流式神经 ITN（`arXiv:2610.19492`）进一步用轻量预训练文本模型替代手写 FST 实现增量格式化。
2. **流式部分结果稳定器（LCP + 重复投票）**：流式 ASR 每 $100\ \mathrm{ms}$ 吐出一次中间假设，句尾常出现“今天天 → 今天甜气 → 今天天气”的回退闪回，若直接送给下游大语言模型或 TTS 会引发重复触发。工程上采用长度为 $W$（如 $W=4$）的滑动队列维护**单调已提交前缀** $\mathbf{c}_t$：仅当同一前缀在队列中重复出现不少于 $m_{\mathrm{vote}}$ 次（如 2 次），或队列填满后所有元素的**最长公共前缀（LCP）**严格长于当前 $\mathbf{c}_{t-1}$ 时，才单调向右推进 $\mathbf{c}_t$：

$$\mathbf{c}_t = \arg\max_{\mathbf{p} \in \mathcal{C}_t,\, \mathbf{c}_{t-1} \preceq \mathbf{p}} |\mathbf{p}|, \qquad \mathcal{C}_t = \left\{\mathbf{c}_{t-1}\right\} \cup \left\{\mathbf{s} : \mathrm{cnt}_W(\mathbf{s}) \ge m_{\mathrm{vote}}\right\} \cup \left\{\mathrm{LCP}(\mathcal{Q}_t)\right\} \tag{5-15}$$

其中 $\preceq$ 表示前缀关系。实验 `E05-09` 在 11 步抖动流式轨迹上运行该稳定器，原始流发生 $4$ 次回退、共擦除 $7$ 个字符，而稳定器提交流回退次数与擦除字符均精准归零（严格单调递增），仅把末尾未定片段留在局部 UI 预览区。

3. **标点恢复、逐字口语保真与中文字块叠字清洗**：自发口语中的停顿、自我修正与疑问语调仍需轻量标点模型补全句界，否则会破坏下游分句与工具参数解析。对于临床听写、心理访谈与口语评测等需要完整保留填充词、停顿与口吃的场景，**CrisperWhisper**（`arXiv:2408.16589`）通过定制 Tokenizer 与注意力损失交付高精度词级逐字时间戳，其 v2.0（`arXiv:2607.18934`）进一步将“逐字 vs. 规整”策略建模为可控潜变量——工程选型须核查四层许可分裂（`L21`：代码 **MIT**，标准权重为 **Nyra Health 非商用研究许可**）。此外，流式分块换能器或 token 流式 LLM-ASR 在分块接缝处易产生无意义单字口吃（如 `"我我我想想查查电电脑"`），通过维护 `SAFE_REDUPLICATION_CHARS` 白名单放行 `"爸爸"`、`"妈妈"`、`"慢慢"`、`"看看"`、`"谢谢"` 等合法双连字并折叠非法连字，`E05-10` 精准还原干净口语文本。

> **跨章桥接（ASR 强制对齐 → 第 6 章 §6.4.4 `CAPT / CTC-GOP` 发音诊断）**：前两节建立的 CTC 前向-后向动态规划与强制对齐工具，不仅用于离线时间戳切分与热词检出，也直接构成了**计算机辅助发音评测（CAPT）**的声学引擎。由于该诊断模块在闭环语言教学与 TTS 发音质检中紧密服务于发声端，无切分 **`GOP-SF`**（`arXiv:2507.16838`）的完整推导与实验 `E06-17` 安排在[第 6 章 §6.4.4](06_tts-speech-generation.md#sec-6-4-4)，读者可在学完本章 CTC 对齐后直接跳转对照阅读。

![图28 流式部分结果 LCP 稳定器、中文叠字清洗与 DF-ASR 禁转保护效果定量对比](../figures/fig28_ch05_post_asr_stabilizer.png)

![图105 二维 RNN-T 格点路径、TDT 跳帧转移与流式 LCP 后处理架构示意](../figures/fig105_concept_rnnt_lattice_stabilizer.png)

结合 **图 28** 与 **图 105** 可以把前两节连成一条完整闭环：左侧声学编码器在二维 $(t,u)$ 格点上以 TDT 跳帧产出实时假设，右侧经 VAD、幻觉空间投影、三规则端点、LCP 单调稳定器与 `REQUIRE/FORBID-ITN` 过滤后，才能向后级大语言模型交付真正干净、稳定、可计费的可靠文本流。

---

<a name="sec-5-3"></a>

## 5.3 语音翻译、同声传译与等时配音：SeamlessM4T、AlignAtt、Hibiki 与 Seed-LiveInterpret 2.0

跨语种实时交流要求系统把源语言语音翻译为目标语言文本（**S2TT**）或直接合成为目标语言语音（**S2ST**），并且在说话人尚未讲完一整句时即开始边听边译（**同声传译，Simultaneous Interpretation**）。本节系统展开同声传译策略、工业级旗舰架构、等时配音与跨语种音色保真，并与第 18 章 §18.1 的声调和语码转换核心专题建立直通桥接。

<a name="sec-5-3-1"></a>

### 5.3.1 级联瓶颈与端到端离散单元 / 延迟流演进

传统语音翻译采用三级级联 `ASR → 文本机器翻译（MT）→ TTS`，优势是模块化且能直接复用最强文本大模型，却存在三项结构性短板：

1. **不可逆误差传播**：前端 ASR 漏掉否定词或误识专有名词后，后端文本翻译无法从原始波形找回真相。
2. **副语言信息归零**：纯文本中间瓶颈彻底剥离了源说话人的音色、语速、重音、反讽语调与停顿节奏。
3. **三段缓冲延迟叠加**：ASR 端点等待、MT 整句重排与 TTS 起播缓冲串联相加，使端到端滞后轻松突破 $3\sim 5\ \mathrm{s}$。

为突破级联瓶颈，2023～2026 年相继演化出两条端到端主线。第一条是 **UnitY2 直接离散单元路线**（以 Meta **SeamlessM4T** 为代表），编码源语音后先解码目标文本作语义锚点，再经非自回归文本-单元解码器预测离散语音单元送入声码器。

第二条是 **多流自回归与延迟流路线**，始于 Google **AudioPaLM**（`arXiv:2306.12925`）并成熟于 Kyutai **Hibiki**（`arXiv:2502.03382`）。它在同一自回归主干内并行调度源语音流、目标文本思维链与目标语音 Mimi 码本流，在毫秒级延迟下端到端保留源说话人音色与情感。

<a name="sec-5-3-2"></a>

### 5.3.2 `[★★ 进阶选读]` Wait-$k$ 策略、AL 负延迟漏洞与 LAAL 精确推导

同声传译的每一微步都在做二元决策：**继续听（READ）**更多源语块以换取上下文确定性，还是**立即说（WRITE）**下一个目标词以压低延迟。下面按五步法严格推导经典固定策略 **Wait-$k$** 与业界核心延迟指标 **AL / LAAL**。

#### 第一步：物理与信息论直觉

把同传译员想象成一位紧跟演讲者脚步的速记员：如果演讲者刚说完第 $k$ 个词组，译员就开始按“说一词、听一词”的节奏跟读，这就是 **Wait-$k$**。然而，不同语言的语序天生错位——日语、德语、韩语常把关键动词放在句尾（SOV），而英语和中文需要把动词放在句首之后（SVO）。如果 $k$ 太小，译员还没听见动词就被迫开口，只能凭概率瞎猜；如果 $k$ 太大，听众又要干等好几秒。更微妙的是，如何公平地给不同快慢、不同译文长度的系统打延迟分？如果公式设计有漏洞，一个乱吐废话（过生成）或提前截断（欠生成）的劣质系统反而能刷出“负延迟”高分。

#### 第二步：极小手算玩具例（Wait-$k$ 动词盲区与 AL 负延迟反例）

先看语序盲区（对应 `E05-12`）：设一段 6 词的 SOV 源句（如日语），关键动词位于第 $6$ 步，而目标 SVO 句须在第 $2$ 步输出动词，每块时长 $320\ \mathrm{ms}$。按 Wait-$k$ 规则，目标第 $t$ 词能看见的源前缀长度为 $g(t) = \min(t + k - 1, |\mathbf{X}|)$：

- 当 $k=1$ 时，$g(2) = 2 < 6$（盲目预判动词）；
- 当 $k=3$ 时，$g(2) = 4 < 6$（依然看不见第 6 步动词）；
- 直到 $k=5$ 时，$g(2) = 6$ 才终于看见句尾动词，但首词延迟已飙升至 $5 \times 320 = \mathbf{1{,}600\ \mathrm{ms}}$。

再手算一组拆解 `AL` 漏洞的精确算例（对应 `E05-13`）。设源音频总长 $|\mathbf{X}| = 10\ \mathrm{s}$，标准参考译文长 $|\mathbf{y}^*| = 10$ 词，理想参考速率为 $\gamma_{\mathrm{ref}} = |\mathbf{y}^*|/|\mathbf{X}| = 1.0\ \mathrm{word/s}$：

1. **过生成漏洞（攻破 $\mathrm{AL}_{\mathrm{ref}}$）**：某模型胡乱啰嗦输出 $|\mathbf{y}| = 20$ 词，按每 $0.5\ \mathrm{s}$ 一词均匀发射，$d(t) = 0.5t$（$t_{\mathrm{cut}} = 20$）。按参考长度速率 $\gamma_{\mathrm{ref}}=1.0$ 算，$\mathrm{AL}_{\mathrm{ref}} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - (t-1)) = 1 - 0.5 \times 10.5 = \mathbf{-4.25\ \mathrm{s}}$，荒谬地奖励了啰嗦模型。
2. **欠生成漏洞（攻破 $\mathrm{AL}_{\mathrm{hyp}}$）**：某模型偷懒截断只输出 $|\mathbf{y}| = 5$ 词，$d(t) = [1,2,3,4,5]\ \mathrm{s}$（$t_{\mathrm{cut}} = 5$）。若改按假设长度速率 $\gamma_{\mathrm{hyp}} = 5/10 = 0.5\ \mathrm{word/s}$ 算，$\mathrm{AL}_{\mathrm{hyp}} = \frac{1}{5}\sum_{t=1}^{5}(t - 2(t-1)) = \frac{1}{5}(1+0-1-2-3) = \mathbf{-1.00\ \mathrm{s}}$，反过来奖励了漏译模型。
3. **LAAL 双向封堵**：改取 $\gamma^* = \max(|\mathbf{y}|, |\mathbf{y}^*|) / |\mathbf{X}|$。在过生成案中 $\gamma^* = 20/10 = 2.0$，代入得 $\mathrm{LAAL} = \frac{1}{20}\sum_{t=1}^{20}(0.5t - 0.5(t-1)) = \mathbf{+0.50\ \mathrm{s}}$；在欠生成案中 $\gamma^* = 10/10 = 1.0$，代入得 $\mathrm{LAAL} = \frac{1}{5}\sum_{t=1}^{5}(t - (t-1)) = \mathbf{+1.00\ \mathrm{s}}$——两个漏洞被同时彻底封死。

#### 第三步：零跳步公式推导与退化极限自检

**Wait-$k$ / STACL**（Ma et al., `arXiv:1810.08398`）及后续多 $k$ 流式训练（`arXiv:2005.08595`）与语音 token 对齐扩展（`arXiv:2310.14853`），将因果掩码编码进条件概率：

$$g_{\mathrm{wait}\text{-}k}(t) = \min\!\left(t + k - 1,\; |\mathbf{X}|\right), \qquad P(\mathbf{y} \mid \mathbf{X}) = \prod_{t=1}^{|\mathbf{y}|} P\!\left(y_t \;\middle|\; \mathbf{y}_{<t},\, \mathbf{x}_{\le g(t)}\right) \tag{5-16}$$

对于任意同传策略，记 $d(t)$ 为输出第 $t$ 个目标词时已读入的源语音累计时长（或块数），定义截断步 $t_{\mathrm{cut}}(|\mathbf{X}|) = \min\{t \in \{1,\dots,|\mathbf{y}|\} : d(t) \ge |\mathbf{X}|\}$（若始终未读完则取 $|\mathbf{y}|$）。标准平均滞后将系统延迟 $d(t)$ 与斜率为 $\gamma$ 的理想零等待直线 $(t-1)/\gamma$ 逐词作差取均值；**长度自适应平均滞后（LAAL）**（Papi et al., `arXiv:2206.05807`）将斜率固定为二者之较大者：

$$\begin{aligned}
\gamma^* &= \frac{\max\!\left(|\mathbf{y}|,\, |\mathbf{y}^*|\right)}{|\mathbf{X}|}, \\
\mathrm{LAAL}(\mathbf{X}, \mathbf{y}, \mathbf{y}^*) &= \frac{1}{t_{\mathrm{cut}}(|\mathbf{X}|)} \sum_{t=1}^{t_{\mathrm{cut}}(|\mathbf{X}|)} \left( d(t) - \frac{t - 1}{\gamma^*} \right).
\end{aligned} \tag{5-17}$$

**退化极限自检**：当模型译文长度与参考译文恰好相等（$|\mathbf{y}| = |\mathbf{y}^*|$）时，$\gamma^* = \gamma_{\mathrm{hyp}} = \gamma_{\mathrm{ref}}$，三者完全重合。

例如在等长 Wait-$k$（$|\mathbf{X}|=|\mathbf{y}|=|\mathbf{y}^*|=10, k=3$）中，前 $t_{\mathrm{cut}} = 8$ 步满足 $d(t) = t + 2$，于是每项 $d(t) - (t-1) \equiv 3$，直接得到 $\mathrm{AL}_{\mathrm{hyp}} = \mathrm{AL}_{\mathrm{ref}} = \mathrm{LAAL} = 3.0$（`E05-13` 精确验证），直观还原滞后常量 $k$。

<a name="sec-5-3-3"></a>

### 5.3.3 `[★★ 进阶选读]` 自适应读写策略（AlignAtt / MMA / EMMA）与评测体系

既然固定 Wait-$k$ 在跨语序语言对上左右为难，更优解是让模型依据声学-译文实时对齐状态决定何时停读吐字。工业与学术界沿着“免重训注意力引导”与“端到端可微单调微调”两条路径演进：

1. **免重训注意力引导策略——AlignAtt（Papi, Turchi, & Negri，`arXiv:2305.11408`）**：与其把离线语音翻译大模型推倒重训，**AlignAtt** 直接读取离线 AED 模型（如 Whisper 或 SeamlessM4T，见 `SimulSeamless` `arXiv:2406.14177`）在解码目标词 $i$ 时对当前已缓冲源音频帧 $1 \dots J$ 的交叉注意力权重 $\bar{\alpha}_{i,j}$（对对齐敏感层/头取均值）。找出注意力最集中的源帧 $j^* = \arg\max_{1 \le j \le J} \bar{\alpha}_{i,j}$；只要 $j^*$ 落入尚未收尾的末尾 $f$ 帧边缘窗口内，说明译文正依赖仍在持续发音的片段，系统就继续 `READ`，否则立刻 `WRITE`：

$$\mathrm{Policy}_{\mathrm{AlignAtt}}(i, J;\, f) = \begin{cases}
\mathrm{READ}, & \text{if } J - \arg\max_{1 \le j \le J} \bar{\alpha}_{i,j} < f, \\
\mathrm{WRITE}, & \text{otherwise}.
\end{cases}$$

相较固定 Wait-$k$（对语序盲视、被迫在高滞后或盲猜动词间二选一），AlignAtt 在单一离线权重上仅调超参 $f$ 即可连续扫出整条延迟-质量帕累托曲线，几乎零训练开销；其局限在于极端高实时性下仍受限于离线编码器的分块边界精度。

2. **端到端可微单调注意力——MMA 与 EMMA**：若允许针对同传做专项微调，**单调多头注意力（MMA）**（Ma et al., `arXiv:1909.12406`）为每个注意力头预测步进停止概率 $p_{i,j} = \sigma(\mathrm{Energy}(\mathbf{s}_{i-1}, \mathbf{h}_j)) \in [0,1]$，表示译文第 $i$ 步在读到源步 $j$ 时选择立即 `WRITE` 的伯努利概率（否则以 $1-p_{i,j}$ 继续 `READ` 下一源步 $j+1$）。

期望对齐权重 $\alpha_{i,j}$ 满足单调马尔可夫递推：要停在 $(i,j)$，要么上一步已经停在 $(i-1,j)$ 且本步直接停住，要么本步从左邻 $(i,j-1)$ 未停住滑移过来。记辅助到达概率 $q_{i,j} \triangleq \alpha_{i,j} / p_{i,j}$ 为“在未做停止决策前抵达 $(i,j)$ 的总概率”，即可写出**无 $0/0$ 奇异点的精确等价递推**：

$$\begin{aligned}
q_{i,1} &= \alpha_{i-1, 1}, \qquad q_{i,j} = \left(1 - p_{i, j-1}\right) q_{i, j-1} + \alpha_{i-1, j} \quad (j \ge 2), \\
\alpha_{i,j} &= p_{i,j}\, q_{i,j}, \qquad \sum_{j=1}^{|\mathbf{X}|} \alpha_{i,j} \le 1.
\end{aligned} \tag{5-18}$$

将 $q_{i,j-1} = \alpha_{i,j-1}/p_{i,j-1}$ 回代即可还原教材常见的 $\alpha_{i,j} = p_{i,j}((1-p_{i,j-1})\alpha_{i,j-1}/p_{i,j-1} + \alpha_{i-1,j})$，但式 (5-18) 在 $p_{i,j-1} = 0$ 时完全避免了除零溢出（`E05-14` 专门以含零行向量检验数值稳健性并确认期望读入位置严格单调不减）。**EMMA（高效单调多头注意力）**（Ma et al., `arXiv:2312.04515`）进一步引入无偏低方差的单调对齐估计，使预训练好的离线翻译大模型可直接平滑微调为同声传译模型，成为 Meta SeamlessStreaming 的核心引擎。

**同传标准评测工具链与基准数据集**。跨论文对齐延迟与质量须依托统一评测框架与标准语料，避免混用归一化脚本或非标准缩写：

- **SimulEval（`arXiv:2007.16193`，MIT）**：Meta 发布的同声翻译标准评测框架，以客户端-代理流式协议统一计算 `BLEU` / `ASR-BLEU` 与 `AL`、`LAAL`、`DAL` 等延迟指标，是 StreamSpeech、SeamlessStreaming 与 Hibiki 共同遵循的裁判基准。
- **CoVoST 2（`arXiv:2007.10310`）与 CVSS（`arXiv:2201.03713`）**：`CoVoST 2` 基于 Common Voice 构建 21 语译英与英译 15 语的大规模 S2TT 基准；`CVSS` 进一步在约 1,900 小时 21 语译英语料上提供直接 S2ST 音频目标，拆分为单声标准版 `CVSS-C` 与保源音色版 `CVSS-T`。
- **FLEURS（`arXiv:2205.12446`）与 FLEURS-R（`arXiv:2408.06227`）**：覆盖 102 种语言的平行多语语音评测集；针对原始录音中的环境底噪与带宽参差，`FLEURS-R` 经高质量语音修复后专供端到端生成式 S2ST 与跨语种合成评测。
- **BLASER 2.0（Dale & Costa-jussà，ACL Anthology `2024.findings-emnlp.943`）**：早期 S2ST 依赖 **ASR-BLEU**（先转写目标语音再算 BLEU），既受参考 ASR 归一化噪声污染，又对音色韵律全盲。Meta 提出的 **BLASER 2.0** 建立在覆盖约 200 种文本语言与数十种语音的 **SONAR** 统一多语语义嵌入空间上，直接在连续向量空间预测源语音与目标语音的语义等价分，同时支持有参考与**无参考质量估计（QE）**，彻底摆脱中转 ASR 依赖。

![图29 Wait-k 同声传译的延迟-质量帕累托曲线与 AL/LAAL 长度漏洞对比](../figures/fig29_ch05_s2st_waitk_lagging.png)

<a name="sec-5-3-4"></a>

### 5.3.4 旗舰体系解剖：SeamlessM4T 家族、StreamSpeech、Hibiki 与 Seed-LiveInterpret 2.0

除传统编码器-解码器路线外，**思维链语音翻译（CoT-ST）**（Du 等，`arXiv:2409.19510`；Hu 等，`arXiv:2409.11538`）证明在语音大模型解码时显式先输出源语转写或中间语义草稿、再生成目标译文，可显著压低复杂长难句的漏译率。下表汇总语音翻译与同声传译的代表性开源与工业体系（许可边界详见仓库锁表 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)）：

| 代表体系 | 一手出处 | 覆盖范围与任务 | 核心架构与关键创新 |
|---|---|---|---|
| **AudioPaLM** | Google, `arXiv:2306.12925` | 多语 S2TT / S2ST / ASR / TTS | 统一 PaLM-2 与 AudioLM 共享离散词表，由文本大模型初始化解锁零样本跨语种语音翻译与声纹迁移 |
| **SeamlessM4T v1 / v2** | Meta FAIR, `2308.11596` / `2312.05187` | 约 100 语种语音输入 / 约 35 语种语音输出 | **UnitY2** 架构：w2v-BERT 2.0 声学编码器 + 文本解码器 + **非自回归 T2U 单元解码器** + HiFi-GAN；CC-BY-NC-4.0 权重 |
| **SeamlessStreaming & Expressive** | Meta FAIR, `arXiv:2312.05187` | ~100 语种同传 / 表现力保声纹 S2ST | 前者将 **EMMA**（`2312.04515`）嵌入 UnitY2 学习动态读写；后者以 **Prosody UnitY2 + PRETSSEL** 迁移语速、停顿与音色 |
| **Canary-1B-v2** | NVIDIA, `arXiv:2509.14128` | 25 门欧洲语言 ASR + AST | 基于百万小时 **Granary**（`2505.13404`）训练的 1B FastConformer + Transformer，**CC-BY-4.0** 商用友好 |
| **StreamSpeech** | 中科院计算所, `arXiv:2406.03049` | 流式 ASR + 同传 S2TT + 同传 S2ST | 多任务两阶段同步联合学习翻译内容与读写策略，单模型同步输出源字幕、目标译文与目标语音单元 |
| **Kyutai Hibiki** | Kyutai, `arXiv:2502.03382` | 实时保声纹同传 S2ST | 基于 **延迟流建模（DSM）**，在单一 Transformer 中以 $80\ \mathrm{ms}$ Mimi 帧步并行推进源音频流、目标文本思维链与目标音频流，支持端侧实时运行 |
| **Hibiki-Zero** | Kyutai, `arXiv:2602.11072` | 无词级对齐实时同传 S2ST | **彻底摆脱脆弱的词级强制对齐标注**：先在句级离线 S2ST 数据上训练，再经 GRPO 强化学习自动涌现最优“翻译质量-滞后-音色”策略（RL 见第 11 章） |
| **Seed-LiveInterpret 2.0** | ByteDance, `arXiv:2507.17527` | 中英全双工保声纹实时同传 | 端到端全双工 MLLM 结合**两阶段过程+结果强化学习**（局部块延迟过程奖励 + 全局翻译结果奖励），将平均同传滞后由级联 ~10 s 压低约 $70\%$ 至 **~3 s**（RealSI 长对话 FLAL ~2.37 s），人工评测准确率逾 $70\%\sim 74\%$ |

需要特别澄清一项容易在文献阅读中混淆的命名细节：**SimPOTrans**（Tan et al., `arXiv:2610.35042`）面向“离线到同传语音翻译的自适应”，采用的是**两阶段强化学习策略优化（RL Policy Optimization）**框架（英文名中 `Sim` 与 `PO` 分别对应 Simultaneous 与 Policy Optimization），并非纯文本偏好微调算法 SimPO，引用时应注意区分。

<a name="sec-5-3-5"></a>

### 5.3.5 等时配音、跨语种音色泄漏与声调语言核心桥接

同声传译走向影视本地化、跨国会议与多语数字人时，除语义正确与低滞后外，还必须正面攻克**音画时长匹配（等时配音）**与**跨语种声音保真（口音泄漏）**两项棘手工程约束。

**1. 等时配音（Isochronic Dubbing）与时长比控制**。在影视与短视频自动配音中，译文发音时长 $D_{\mathrm{tgt}}$ 若与画面中说话人的原始开口窗口 $D_{\mathrm{src}}$ 偏差过大，即便语义满分也会产生“嘴闭上了声音还在响”的严重违和。学术与工业界代表工作包括 `Isochrony-Aware NMT`（`arXiv:2112.08548`）、`Isometric MT`（`arXiv:2112.08682`）及译文-时长联合优化（`arXiv:2302.12979`），它们将等时约束写为逐句活跃窗与内部气口槽位的双重要求：

$$\rho_{\mathrm{iso}} = \frac{D_{\mathrm{tgt}}}{D_{\mathrm{src}}} \in [1 - \delta_{\mathrm{iso}},\; 1 + \delta_{\mathrm{iso}}], \qquad \delta_{\mathrm{iso}} \approx 0.10$$

实现 $\pm 10\%$ 以内等时匹配依赖三层协同：首先在翻译端注入**长度比率 token（Verbosity Token）**或约束束搜索，使德语/西班牙语等高音节扩张语种自动选用更凝练的译法；其次对齐源句内部超过 $300\ \mathrm{ms}$ 的镜头换气停顿槽位；最后在合成端调用支持显式时长控制的声学模型（如第 6 章 `§6.1.2` 的 IndexTTS 2 或第 17 章数字人口型同步流水线），把剩余的微小语速差限制在自然听感区间内，避免机械快放变调。

**2. 跨语种零样本克隆与口音泄漏（Accent Leakage）**。当用说话人 A 的中文参考音频直接驱动英文 S2ST 或零样本合成时，往往出现一对彼此拉扯的退化现象：若声学提示编码过强，目标英文会带入浓重的中文音节等时节奏与声调起伏（**源语口音泄漏**）；若强行压制源语韵律提示，又容易丢失说话人 A 的声道共振峰特征导致“像换了一个人”（**跨语种音色漂移**）。

生产级跨语种 S2ST 与配音系统通过**内容–韵律–音色因子解耦**化解该矛盾，代表路线包括 Meta `PRETSSEL` 以及第 6 章 `§6.4.1` 的 `FACodec` 与 `Vevo`（`arXiv:2502.07243`）：在潜空间剥离语种绑定的局部节奏特征，仅把语言无关的声道音色嵌入注入目标语种的韵律解码器，并在训练中混入跨语种双语说话人对比损失，从而同时守住目标语母语口音与源说话人音色辨识度。

> **【Track B 核心必读延伸桥接】声调 $f_0$ 坍塌与语码转换 → [第 18 章 §18.1](18_multilingual-clinical-bioacoustics.md#sec-18-1)**
>
> 中文、粤语、越南语、泰语与约鲁巴语等声调语言，依靠毫秒级基频 $f_0$ 轮廓直接区分词义，而非仅传递语气情绪。高倍时间下采样 ASR 适配器、超低比特率神经编解码器以及跨语种 S2ST 在压缩 $f_0$ 细粒度轨迹时，极易诱发**声调坍塌**；而在中英夹杂等**句内语码转换（Code-Switching）**对话中，单语先验与不均衡子词切分会令错误率成倍放大。
>
> 为保持全书资产与实验锚点稳定，声调量化失真推导、语码转换混合边界评测与零 GPU 声调试听实验 `E18-01`～`E18-04` 统一归口于[第 18 章 §18.1](18_multilingual-clinical-bioacoustics.md#sec-18-1)，并已**正式升格为 Track B（多语语音与生产主干）必读核心延伸**，建议学完本节后立即跳转联动阅读。

---

<a name="sec-5-4"></a>

## 5.4 说话人验证、多说话人日志与重叠语音识别

真实会议、电话客服与智能座舱很少只有一位发言人。要回答“是谁在说话”“每个人在哪几秒说话”以及“两人同时插话时各自说了什么”，需要贯通说话人验证（SV）、说话人日志（Diarization）与多说话人重叠转写（Multi-Talker ASR）三大模块。

<a name="sec-5-4-1"></a>

### 5.4.1 说话人验证：ECAPA-TDNN、WavLM 与 AAM-Softmax 超球面边界

说话人验证给定注册语音 $\mathbf{X}_{\mathrm{enr}}$ 与测试语音 $\mathbf{X}_{\mathrm{test}}$，提取固定维度声纹嵌入 $\mathbf{e}_1, \mathbf{e}_2 \in \mathbb{R}^D$ 后，通过余弦相似度 $s = \mathbf{e}_1^\top\mathbf{e}_2 / (\|\mathbf{e}_1\|_2\|\mathbf{e}_2\|_2)$ 判定是否来自同一人。主流声纹骨干与开源栈包括：

- **ECAPA-TDNN**（Desplanques et al., `arXiv:2005.07143`）：融合 1D Res2Net 多尺度卷积、通道挤压激励（SE）与注意力统计池化（加权均值加标准差），是轻量工业声纹与 TTS 音色提取的常青主干。
- **WavLM**（Chen et al., `arXiv:2110.13900`）：预训练阶段专门引入模拟噪声与重叠人声去噪目标，微调后成为业界高精声纹与 TTS 相似度指标 `SIM-o` 的标准裁判编码器。
- **WeSpeaker**（Wang et al., `arXiv:2210.17016`）：开源 PyTorch 生产工具链，统一提供 ResNet34/293、ECAPA-TDNN 与 CAM++ 预训练权重及 VoxCeleb / CN-Celeb 配方。

声纹表征之所以具备跨信道判别力，关键在于训练损失从普通交叉熵升级为 **加性角度间隔 Softmax（AAM-Softmax / ArcFace）**（Deng et al., `arXiv:1801.07698`）。先将样本嵌入 $\mathbf{e}_i$ 与第 $j$ 类权重 $\mathbf{w}_j$ 均做 $L_2$ 归一化投射到单位超球面，记夹角 $\theta_{i,j} = \arccos(\hat{\mathbf{w}}_j^\top \hat{\mathbf{e}}_i)$，再对真实类别 $y_i$ 施加显式角度惩罚 $m > 0$（弧度）与半径缩放 $s > 0$：

$$\mathcal{L}_{\mathrm{AAM}} = -\frac{1}{N}\sum_{i=1}^{N} \ln \frac{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right)}{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right) + \sum_{j \ne y_i} \exp\!\left(s\cos\theta_{i, j}\right)} \tag{5-19}$$

**几何直觉与退化极限自检**：由于 $\cos(\cdot)$ 在 $[0, \pi]$ 上严格递减，只要 $\theta_{i,y_i} + m \le \pi$，就有 $\cos(\theta_{i,y_i} + m) < \cos\theta_{i,y_i}$。这相当于在单位超球面上强行要求真实类向量比最近的冒认类更近至少 $m$ 弧度，把同类样本挤成紧致簇；当 $m = 0$ 时，式 (5-19) 严格退化为缩放余弦 Softmax。

在实验 `E05-15` 中，设真实原型位于 $0^\circ$、样本位于 $35^\circ$、邻近冒认原型位于 $75^\circ$（间隔 $40^\circ$，$s=16$）：$m=0$ 时损失为 $0.355948$（与解析余弦交叉熵误差 `0.0`），施加 $m=0.2\ \mathrm{rad}$（约 $11.46^\circ$）后损失跃升至 **$1.490109$**，迫使网络持续拉近同类夹角。

验证系统的核心离线指标是 **等错误率（EER）** 与 **最小检测代价函数（minDCF）**：设接受阈值为 $\theta$，虚警率 $\mathcal{P}_{\mathrm{fa}}(\theta)$ 为冒认样本得分 $\ge \theta$ 的比例，拒真率 $\mathcal{P}_{\mathrm{fr}}(\theta)$ 为真实样本得分 $< \theta$ 的比例，则：

$$\mathrm{EER} = \mathcal{P}_{\mathrm{fa}}(\theta^*) = \mathcal{P}_{\mathrm{fr}}(\theta^*), \qquad \mathrm{minDCF} = \min_{\theta}\Big[ C_{\mathrm{miss}}\, P_{\mathrm{tgt}}\, \mathcal{P}_{\mathrm{fr}}(\theta) + C_{\mathrm{fa}}\,(1 - P_{\mathrm{tgt}})\,\mathcal{P}_{\mathrm{fa}}(\theta) \Big] \tag{5-20}$$

在银行声纹核身等高安全场景中，真实目标先验 $P_{\mathrm{tgt}}$ 常取 $0.01$，漏放冒认者（$C_{\mathrm{fa}}$）的风险远高于一次重试（$C_{\mathrm{miss}}$），因此 `minDCF` 比 `EER` 更能反映低虚警工作点的真实防线。

<a name="sec-5-4-2"></a>

### 5.4.2 `[★★ 进阶选读]` 说话人日志四代演进与置换不变训练（PIT）

说话人日志（Speaker Diarization）回答“谁在何时说话”。过去七年间，该领域经历了四代架构跃迁：

1. **第一代：端到端神经日志（EEND / SA-EEND，`1909.05952`、`1909.06247`）**：将日志建模为 $T \times S$ 的多标签逐帧二分类，天然支持重叠人声，并通过编码器-解码器吸引子（EDA）适配可变人数。但说话人轨道本身没有固定先后编号——模型把甲乙两人的轨道互换输出同样完全正确。若用固定顺序交叉熵训练，梯度会在两轨间剧烈震荡。**置换不变训练（PIT）**在全部 $S!$ 个说话人置换 $\pi \in \mathfrak{S}_S$ 中取最小损失：

$$\mathcal{L}_{\mathrm{PIT}}(\hat{\mathbf{Y}}, \mathbf{Y}) = \min_{\pi \in \mathfrak{S}_S} \frac{1}{TS} \sum_{t=1}^{T}\sum_{s=1}^{S} \mathrm{BCE}\!\left(\hat{y}_{t, \pi(s)},\; y_{t, s}\right) \tag{5-21}$$

在 `E05-16` 的 2 人重叠算例中，若网络预测完全准确但两轨恰好对调，固定顺序 BCE 高达 **$1.915142$**，而 PIT 自动锁定置换 $[1, 0]$ 将损失降至 **$0.083382$**，彻底消除标签歧义。纯 EEND 的局限在于超过 $5\sim 10$ 分钟的长会议中全局注意力与吸引子易退化。

2. **第二代：局部幂集 EEND + 全局 VBx 聚类（pyannote & DiariZen）**：**pyannote.audio 3.1 / `community-1`**（Bredin 等，`arXiv:1911.01255`）在滑窗内运行**幂集多分类分割（Powerset Segmentation）**——把静音、单人以及任意两人同时重叠编成互斥多类别——再提取各局部片段声纹嵌入，用**变分贝叶斯隐马尔可夫聚类（VBx）**将数小时的局部编号缝合成全局一致身份。许可核查须区分门禁与非商用：`pyannote` 3.1 权重为 **MIT**、`community-1` 权重为 **CC-BY-4.0**，Hugging Face 鉴权门禁仅用于协议确认而非非商用限制，二者均可合法商用（`L13`）。开源前沿 **DiariZen**（Han 等，ICASSP 2025，`arXiv:2409.09408`）进一步结合结构化剪枝的 WavLM-Large、Conformer 幂集分割与 VBx，在远场重叠会议上刷新开源精度。
3. **第三代：到达时间确定性排序（NVIDIA Sortformer & Streaming Sortformer v2/v2.1）**：为根除 PIT 的 $S!$ 置换开销与流式跨窗编号漂移，离线 **Sortformer v1**（Park 等，`arXiv:2409.06656`）规定所有说话人轨道按**首次开口到达时间**排序，采用 **Sort Loss** 直接监督，无需置换搜索即可端到端训练。其在线流式升级版 **`Streaming Sortformer v2 / v2.1`**（Medennikov、Park 等，`arXiv:2507.18446`）引入到达序说话人缓存（AOSC + FIFO），吞吐超过 $200\times\ \mathrm{RTFx}$ 并可注入流式 Parakeet ASR 联合解码。**关键许可勘误（`L04`）**：仅旧版离线 Sortformer v1 为 `CC-BY-NC-4.0`；**`Streaming Sortformer v2` 已采用 `CC-BY-4.0`**，**`v2.1` 采用 `NVIDIA Open Model License`**，二者均支持商业部署。
4. **第四代：大语言模型协同日志、单次长会议转写与目标说话人识别**：**DiarizationLM**（`arXiv:2401.03506`）使用微调文本大模型对联合 ASR 与日志结果执行**保文说话人迁移（TPST）**，借对话语义修正说话人切分错位而不改动识别文字；**SpeakerLM**（`arXiv:2508.06372`）与 **VibeVoice-ASR**（`arXiv:2601.18184`，MIT）则分别通过多模态大模型与 $7.5\ \mathrm{Hz}$ 超低帧率连续编码器，端到端联合完成长音频说话人日志与转写；此外，**目标说话人识别（TS-ASR）**将注册声纹注入换能器或 SpeechLLM，在嘈杂多人混讲中只转写指定目标人物。

<a name="sec-5-4-3"></a>

### 5.4.3 重叠语音串行输出训练（SOT）与多说话人评测体系

在会议与电话对话中，约 $10\%\sim 20\%$ 的时间存在多人重叠发言。传统 PIT 分离网络受限于固定的输出头数 $S$，且各分离通道彼此盲视，无法利用“甲刚问完、乙顺着答话”的上下文关联。

**串行输出训练（Serialized Output Training, SOT）**（Kanda et al., `arXiv:2003.12687`）给出了一个极其优雅的序列级解法：不改解码器结构、不设人数上限，而是将全部发言片段严格按**起始时间戳** $t_{\mathrm{start}}^{(1)} \le t_{\mathrm{start}}^{(2)} \le \dots \le t_{\mathrm{start}}^{(M)}$ 排成一条单链自回归目标，相邻说话人之间插入专用换人符 $\langle\mathrm{sc}\rangle$：

$$\mathbf{y}_{\mathrm{SOT}} = \Big( y_1^{(1)}, \dots, y_{L_1}^{(1)},\; \langle\mathrm{sc}\rangle,\; y_1^{(2)}, \dots, y_{L_2}^{(2)},\; \langle\mathrm{sc}\rangle, \dots,\; y_{L_M}^{(M)},\; \langle\mathrm{eos}\rangle \Big) \tag{5-22}$$

直接套用标准交叉熵训练后，解码器在转写重叠说话人 2 时可以完整注意说话人 1 刚吐出的 token。2024～2026 年该范式全面融入语音大模型：**LLM-SOT**（`arXiv:2408.17431`）借大语言模型的对话连贯性刷新 AMI 与 LibriMix 指标；**SA-SOT**（`arXiv:2403.02010`）在 token 级引入声纹相似度矩阵处理高频交替抢话；**SOP**（`arXiv:2509.04488`）从编码器提取串行结构提示稳定 3 人以上密集重叠；角色标注 SOT（`arXiv:2506.10349`）把匿名 $\langle\mathrm{sc}\rangle$ 升级为显式角色标记（如 `[Doctor]`、`[Patient]`）。

![图106 多说话人 PIT 置换匹配、Powerset 聚类与 SOT 串行输出训练机制对比](../figures/fig106_concept_sot_pit_diarization.png)

**多说话人评测体系与经典陷阱（MeetEval，`arXiv:2307.11394`；体系综述 `arXiv:2508.02112`）**。读懂 **图 106** 后，务必同步核查三项核心指标的数学定义与隐藏漏洞：

$$\begin{aligned}
\mathrm{DER} &= \frac{D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}}}{D_{\mathrm{ref}}}, \\
\mathrm{cpWER} &= \frac{\min_{\pi} \sum_{r} \mathrm{ED}\!\left(R_r,\, H_{\pi(r)}\right)}{\sum_{r} |R_r|}, \qquad
c_{\mathrm{tcp}}(i,j) = \begin{cases}
\mathbb{I}[w_i \ne \hat{w}_j], & |t_i - \hat{t}_j| \le \Delta, \\
\infty, & |t_i - \hat{t}_j| > \Delta.
\end{cases}
\end{aligned} \tag{5-23}$$

1. **单人聚类不可突破的重叠 DER 地板（`E05-17`）**：在一段 $100$ 帧会议中，说话人 A 讲前 $60$ 帧、说话人 B 讲后 $60$ 帧，中央重叠 $20$ 帧（总参考发言时长 $120$ 帧）。哪怕单人聚类系统在非重叠区全对且零身份混淆，它在每帧至多指派一人，必然漏掉全部 $20$ 帧重叠人声，导致不可消除的 $\mathrm{DER} = 20 / 120 = \mathbf{16.67\%}$ 地板；而支持重叠的 Powerset EEND 即使轨道置换也能实现 `0.0%` DER。
2. **cpWER 的跨时空偶合漏洞与 tcpWER 修复（`E05-18`）**：由于 `cpWER` 把同一说话人整场会议的全部 token 首尾拼成一条无时间戳长串，若说话人 A 在第 $1.0\ \mathrm{s}$ 说出 `"yes"` 而系统漏识，却在 $24.5\ \mathrm{s}$ 凭空幻觉出一个 `"yes"`，`cpWER` 会把两者错误配对给出极具欺骗性的 **`0.0%`** 错误率。**时间约束 `tcpWER`** 在编辑距离中强制施加时间容差 $\Delta$（常取 $5.0\ \mathrm{s}$），超出容差禁止匹配或替换，在同一案例上立即暴露出 **`50.0%`** 的真实错位。

下表提供本节配套的 3 段确定性合成试听音频（共享导出增益 `1.1333`，可在零 GPU 条件下直观听辨声纹差异与双人重叠混响；试听前请调低音量）：

| 试听音频链接（2.56 s，16 kHz 单声道，共享增益 1.1333） | 有效电平（dBFS） | 峰值电平（dBFS） | 听觉现象与声纹/重叠诊断 |
|---|---|---|---|
| [ch05_speaker_a_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_a_ref.wav) | $-14.736$ | $-1.412$ | 说话人 A 注册参考（低基频 $f_0\approx 122\ \mathrm{Hz}$、共振峰缩放 $0.95\times$）；与洁净句 A 的梅尔包络余弦达 `0.9973` |
| [ch05_speaker_b_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_b_ref.wav) | $-14.661$ | $-1.412$ | 说话人 B 注册参考（高基频 $f_0\approx 232\ \mathrm{Hz}$、共振峰缩放 $1.24\times$）；与说话人 A 跨人余弦跌至 `0.6359` |
| [ch05_overlap_two_talkers.wav](../codes/chapters/ch05/audio/ch05_overlap_two_talkers.wav) | $-16.242$ | $-2.687$ | 双人鸡尾酒会混合：A 在 $[0.08, 1.62]\ \mathrm{s}$、B 在 $[0.92, 2.46]\ \mathrm{s}$ 发言，中央 $[0.92, 1.62]\ \mathrm{s}$ 形成 $0.70\ \mathrm{s}$ 清晰重叠区 |

---

<a name="sec-5-5"></a>

## 5.5 失效边界与 18 道练习（E05-01 ～ E05-18）

<a name="sec-5-5-1"></a>

### 5.5.1 全章核心机制失效边界总表

下表收束本章四大模块的一句话可证伪失效边界与工程替代手段，供系统评审与线上排障速查：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|---|
| **CTC 贪心解码** | 极低算力且后验尖峰度极高的场景 | 当非空白概率分散在多条对齐路径而单帧空白略高于 $0.5$ 时，贪心漏字概率超过前缀束搜索边缘和的两倍 | 启用前缀束搜索（式 (5-2)）或切换 RNN-T / TDT |
| **RNN-T / TDT 换能器** | 需严格单调、原生时间戳与极高吞吐的 ASR | 未设单帧最大吐字上限时可在极端噪声下陷入竖直死循环；缺乏跨句世界知识与自由指令理解 | 配置 `max_symbols_per_step` 防护；复杂上下文改用 Hybrid CTC+LLM |
| **热词提示与浅融合** | 中小词库（$<500$ 条）或配声学检索过滤 | 朴素提示词塞入 $>500$ 条引发注意力稀释；浅融合权重过大压倒声学对数似然差即触发大量假阳性 | 前缀树失败回滚、TCPGen、GLCLAP 检索 + GRPO 或 CTC 声学检词 |
| **未门控 AED / LLM-ASR** | 搭配前端 VAD 与静音标定防护 | 连续 $>1.5\ \mathrm{s}$ 静音底噪下交叉注意力逃离音频（`AUDIORATIO` 跌破 $0.2$），诱发字幕套话或归纳头复读循环 | 串联神经 VAD + 禁用噪声段历史续写 + Calm-Whisper 或幻觉空间投影 |
| **朴素规则 ITN 与原样流式字幕** | 仅用于纯数字报读或离线批处理 | 缺乏 `FORBID-ITN` 保护会把“三五个人 / 一心一意”误改数字；无 LCP 稳定器与叠字白名单导致字幕反复回退或删伤合法叠词 | 采用 `REQUIRE/FORBID-ITN` 协议、LCP 单调提交与中文叠字白名单 |
| **固定 Wait-$k$、跨语配音与标准 AL** | 语序相近语言对且译文等长 | SOV↔SVO 语对上低 $k$ 必诱发动词盲猜；`AL_ref/AL_hyp` 可被译文长度操纵出负滞后；无等时与解耦控制的配音会出现音画错位或口音泄漏 | 改用 AlignAtt、EMMA、Hibiki-Zero 或 Seed-LiveInterpret 2.0，配合等时长度控制与内容-音色解耦；统一以 `SimulEval` + `LAAL` + `BLASER 2.0` 评测 |
| **单人聚类日志与无时间 cpWER** | 严格交替发言、零重叠短对话 | 当重叠发言占总参考说话人时长 $D_{\mathrm{ref}}$ 的 $r\%$ 时，单人聚类存在不可突破的 $r\%$ 漏检 DER 地板（如 `E05-17` 中 $20\%$ 时钟重叠对应 $16.67\%$）；无时间 `cpWER` 会把跨时段幻觉误判为 `0%` 错误 | 采用 Powerset EEND + VBx（`pyannote` / `DiariZen`）、商用友好 `Streaming Sortformer v2/v2.1` 或 SOT，并以 `tcpWER` 强制时间容差审计 |

<a name="sec-5-5-2"></a>

### 5.5.2 18 道零 GPU 练习（E05-01 ～ E05-18）

以下 18 道练习均由纯 NumPy 零 GPU 确定性脚本实现，算法核位于 [`ctc_rnnt_beam.py`](../codes/chapters/ch05/core/ctc_rnnt_beam.py) 与 [`s2st_waitk_diarize.py`](../codes/chapters/ch05/core/s2st_waitk_diarize.py)，统一入口为 [`chapter05_experiments.py`](../codes/chapters/ch05/chapter05_experiments.py)，试听资产由 [`generate_ch05_audio.py`](../codes/chapters/ch05/examples/generate_ch05_audio.py) 确定性合成。在仓库根目录运行以下命令可在 $0.5\ \mathrm{s}$ 内完整核验全部 18 组数值结果与 6 段试听音频：

```bash
.venv/bin/python -m codes.chapters.ch05.chapter05_experiments
.venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio --check
```

下表按学习梯度将 $18$ 道练习划分为两个层级，便于结合正文按需选做：

| 练习层级 | 涵盖题号 | 核心训练主题 | 对应正文小节 |
|---|---|---|---|
| **基础与核心练习** | [E05-01](#e05-01)～[E05-11](#e05-11) | WER/CER 归一化、CTC/RNN-T/TDT 解码、速率账本、端点检测、热词、幻觉投影与后 ASR 文本层 | §5.1～§5.2 |
| **★ 进阶与前沿延伸练习** | [E05-12](#e05-12)～[E05-18](#e05-18) | Wait-$k$ 盲区、LAAL 修复、EMMA 与 Hibiki、声纹 AAM-Softmax、PIT、DER 重叠地板与 SOT/tcpWER | §5.3～§5.4 |

<a id="e05-01"></a>

#### E05-01：WER/CER 精确编辑距离与文本归一化陷阱

**题目**：给定英文参考句 `"Hello, uh, it costs twenty dollars today."` 与转写假设 `"hello it costs twenty dollars today"`，以及中文参考句 `"今天下午三点开会。"` 与转写假设 `"今天下午四点开回。"`。分别计算：（1）关闭与开启文本归一化后的英文替换、删除、插入计数及 WER；（2）去除标点后的中文精确 CER。

**参考答案**：按最小操作指标盒 #2 的定义逐步比对编辑距离：

- **英文关闭归一化**：参考含 $7$ 个空格分词，假设在 `"Hello,"`/`"hello"` 与 `"today."`/`"today"` 上出现 $2$ 处替换、漏掉填充词 `"uh,"` 计 $1$ 处删除（$N_S=2, N_D=1, N_I=0$），得 $\mathrm{WER} = 3/7 = 42.86\%$。
- **英文开启归一化**：统一小写并剥离标点与口语填充词后，两句词序列完全一致，同一假设的 $\mathrm{WER}$ 骤降至 $0.0\%$。
- **中文字符评测**：去除句号后参考长 $8$ 字，`"三"` 错为 `"四"`、`"会"` 错为 `"回"`，计 $N_S = 2, N_D = 0, N_I = 0$，得 $\mathrm{CER} = 2/8 = 25.0\%$。

工程启示：文本归一化脚本的差异即可令同一系统 WER 波动逾 $40$ 个百分点，跨模型横向基准测试必须锁定同一份归一化规则。

<a id="e05-02"></a>

#### E05-02：CTC 贪心失配反例与第 0 章前向 DP 交叉核验

**题目**：设词表为 $\{\varnothing, \mathrm{a}\}$。（1）在两帧发射概率均为 $[0.55, 0.45]$ 的反例上，分别计算 CTC 贪心解码结果与式 (5-2) 前缀束搜索的最优输出及边缘概率；（2）在第 0 章 3 帧锚点矩阵（每帧 $[0.5, 0.5]$、$[0.4, 0.6]$、$[0.7, 0.3]$）上，手算折叠为 `"a"` 的边缘概率，并与大束宽前缀束搜索核对误差。

**参考答案**：分别对两条反例逐路径求和：

- **2 帧贪心失配**：贪心每帧取最大符号得单路径 $(\varnothing, \varnothing)$，概率仅 $0.55^2 = 0.3025$，折叠为空串。前缀束搜索合并 $(\varnothing,\mathrm{a})$、$(\mathrm{a},\varnothing)$、$(\mathrm{a},\mathrm{a})$ 三条路径，边缘概率为 $0.2475 + 0.2475 + 0.2025 = 0.6975$，胜出空串两倍以上。
- **3 帧锚点核验**：$8$ 条路径中仅 $(\varnothing,\varnothing,\varnothing)$（概率 $0.14$）与 $(\mathrm{a},\varnothing,\mathrm{a})$（概率 $0.06$）不折叠为单字 `"a"`，故精确边缘概率为 $1 - 0.20 = 0.80$；大束宽束搜索与第 0 章前向 DP 误差仅 $5.55 \times 10^{-17}$。

工程启示：当空白概率略过半而字符概率分散在相邻帧时，贪心解码会系统性漏字；前缀束搜索通过合并同折叠前缀消除这一失配。

<a id="e05-03"></a>

#### E05-03：二维 $(t, u)$ RNN-T 前向格点 DP 与 $U > T$ 可行性验证

**题目**：依据式 (5-3) 与 (5-4)，在词表 $V = 3$ 的二维 RNN-T 格点上完成两项核验：（1）对 $T = 3, U = 2$（目标序列 `[1, 2]`），求出单调对齐路径总数，并对比前向 DP 与暴力枚举的对数似然误差；（2）对 CTC 概率恒为零的 $T = 2, U = 3$ 场景（目标 `[1, 2, 1]`），计算合法路径数并核验前向 DP 精确性。

**参考答案**：从起点 $(0, 0)$ 到终点 $(T-1, U)$ 共须向右 $T - 1$ 步与向上 $U$ 步，路径总数为 $\binom{T + U - 1}{U}$：

- **$T = 3, U = 2$ 核验**：合法单调路径共 $\binom{4}{2} = 6$ 条，前向 DP 求得总概率 $0.01083917$，与暴力穷举六条路径之和的对数概率偏差仅为 $8.88 \times 10^{-16}$。
- **$U > T$ 场景核验**：在 $T = 2, U = 3$ 时，RNN-T 允许单声学帧连续垂直吐出多 token，合法路径数为 $\binom{4}{3} = 4$ 条，DP 与暴力求和误差严格为 $0.0$。

工程启示：解除每帧至多一字的硬约束后，RNN-T 在高倍下采样编码器（低帧率、长输出）上仍保持合法精确的概率归一化。

<a id="e05-04"></a>

#### E05-04：TDT 跳帧加速比与 RNN-T 精确退化极限

**题目**：（1）依据式 (5-6) 与 (5-7)，验证在 $D_{\max} = 1$、非空白强制 $d = 0$ 且空白强制 $d = 1$ 时，TDT 前向对数似然与标准 RNN-T 的偏差；（2）对一段 $T = 100$ 帧（$8.0\ \mathrm{s}$、$12.5\ \mathrm{Hz}$）、含 $U = 16$ 个 token（每词跨 $4$ 帧）的话语，对比 RNN-T、$D_{\max}=1$ 与 $D_{\max}=4$ 的联合网络求值次数、削减比例与加速比。

**参考答案**：逐项核算退化恒等式与解码步数：

- **退化极限**：当非空白步长锁死为 $0$、空白步长锁死为 $1$ 时，TDT 状态转移图与 RNN-T 完全同构，前向对数似然误差严格为 $0.0$。
- **跳帧加速比**：标准 RNN-T 必历 $T$ 次横向空白与 $U$ 次纵向发射，共 $100 + 16 = 116$ 次求值；$D_{\max} = 1$ 的 TDT 发射非空白时可同时前跳 $1$ 帧，降至 $100$ 次；开放 $D_{\max} = 4$ 后每词与静音段一次跨越至多 $4$ 帧，总求值骤降至 $33$ 次，削减 $71.55\%$，实现 $3.515\times$ 提速。

工程启示：TDT 将时长预测融入换能器格点，在零精度损失下跳过大量冗余声学帧，是 Parakeet-TDT 等高吞吐模型的速度基石。

<a id="e05-05"></a>

#### E05-05：Encoder–Projector–LLM 速率账本与 Open ASR 帕累托前沿

**题目**：（1）跟踪 $100.0\ \mathrm{Hz}$ 梅尔谱经 $2\times$ 卷积下采样、再经 $4\times$ 或 $8\times$ 适配器压缩后的帧率，计算 $30\ \mathrm{s}$ 音频送入 LLM 的 token 数（式 (5-9)）；（2）在 Open ASR 榜单 6 款带测速模型中，筛选出 WER 与 $\mathrm{RTFx}$ 帕累托前沿，并计算 Parakeet-TDT-0.6B-v2 相对 Whisper-large-v3 的速度倍率。

**参考答案**：逐级折算声学压缩率并筛查帕累托支配关系：

- **速率与上下文预算**：帧率依次降为 $100.0\ \mathrm{Hz} \to 50.0\ \mathrm{Hz} \to 12.5\ \mathrm{Hz}$ 或 $6.25\ \mathrm{Hz}$。一段 $30\ \mathrm{s}$ 音频在 $12.5\ \mathrm{Hz}$ 下仅占 $30 \times 12.5 = 375$ token，在 $6.25\ \mathrm{Hz}$ 下进一步压至 $30 \times 6.25 = 187.5 \approx 188$ token。
- **帕累托前沿**：仅 **Canary-Qwen-2.5B**（WER $5.63\%$、$\mathrm{RTFx} = 418.28$）与 **Parakeet-TDT-0.6B-v2**（WER $6.05\%$、$\mathrm{RTFx} = 3{,}386.02$）不被其他测速模型同时在精度与速度上支配。
- **吞吐倍率**：Parakeet 相对 Whisper-large-v3（$\mathrm{RTFx} = 145.51$）提速达 $3{,}386.02 / 145.51 = 23.27\times$。

工程启示：适配器将声学序列压入 $6.25\sim 12.5\ \mathrm{Hz}$ 后，LLM-ASR 赢得极佳精度，而超大规模离线转写仍由 TDT 换能器占据吞吐制高点。

<a id="e05-06"></a>

#### E05-06：流式三规则端点检测与 X-ASR 多块延迟–精度权衡

**题目**：设式 (5-11) 端点检测阈值为 $D_{\mathrm{ep},1} = 1.8\ \mathrm{s}$、$D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$、$D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$。（1）依次判断四组状态是否断句：无语音静音 $1.85\ \mathrm{s}$；已出字且停顿 $0.30\ \mathrm{s}$；已出字且尾静音 $0.50\ \mathrm{s}$；总长 $12.10\ \mathrm{s}$ 且静音 $0.05\ \mathrm{s}$。

（2）核算 X-ASR 块长由 $160\ \mathrm{ms}$ 放宽至 $960\ \mathrm{ms}$ 时在 LibriSpeech-other 上的 WER 降幅。

**参考答案**：依据规则优先级（先硬上限、再初始静音、后句尾静音）逐一判定：

- **四场景判定**：初始静音 $1.85 \ge 1.8\ \mathrm{s}$ 触发**规则一**；句内停顿 $0.30 < 0.45\ \mathrm{s}$ **保持不断句**；句尾静音 $0.50 \ge 0.45\ \mathrm{s}$ 触发**规则二**；总时长 $12.10 \ge 12.0\ \mathrm{s}$ 强制触发**规则三**。
- **延迟–精度权衡**：X-ASR 在 LibriSpeech-other 上从 $160\ \mathrm{ms}$ 块（$8.75\%$）放宽至 $960\ \mathrm{ms}$ 块（$6.77\%$），WER 净降 $1.98$ 个百分点。

工程启示：句内短气口必须低于 $D_{\mathrm{ep},2}$ 以免拦腰截断语意，而规则三的硬时长上限则防止连续长演讲拖垮流式缓存与下游 LLM 响应。

<a id="e05-07"></a>

#### E05-07：热词前缀树浅融合挽救、过偏置误触发与 TCPGen 门控

**题目**：设词表 $\{0:\varnothing, 1:\mathrm{p}, 2:\mathrm{a}, 3:\mathrm{r}, 4:\mathrm{b}\}$、目标热词为 `"par"`（`[1, 2, 3]`）。（1）在含糊音（首帧 `'b'` $0.48$、`'p'` $0.38$）与清晰非热词音（首帧 `'b'` $0.89$、`'p'` $0.04$）上，对比 $\beta_{\mathrm{hw}} \in \{0.0, 0.5, 2.0\}$ 的前缀束搜索输出；（2）对式 (5-12) TCPGen 门控，取 $p_{\mathrm{gen}} = 0.4$、基座热词概率 $0.15$ 与指针概率 $0.95$，计算最终热词概率并核验归一化。

**参考答案**：平衡声学对数似然差与热词加分：

- **浅融合甜点与过偏置**：含糊段 $\beta_{\mathrm{hw}} = 0$ 判为 `[4, 2, 3]`（`"bar"`），适度加分 $\beta_{\mathrm{hw}} = 0.5$ 成功挽救热词 `[1, 2, 3]` 且在清晰非热词段仍稳守 `[4, 2, 3]`。但若将 $\beta_{\mathrm{hw}}$ 拉高至 $2.0$，加分压倒 $\ln(0.89/0.04) \approx 3.10$ 的声学差距，触发假阳性错改为 `[1, 2, 3]`。
- **TCPGen 插值计算**：$P(\mathrm{p}) = (1 - 0.4)\times 0.95 + 0.4 \times 0.15 = 0.57 + 0.06 = 0.63$；因两分布均为凸组合，全词表概率和严格保持 $1.0$。

工程启示：静态浅融合必须在挽救率与假阳性间走钢丝；TCPGen 由神经门控动态调节 $p_{\mathrm{gen}}$，仅在声学与前缀树共振时抬升热词权重。

<a id="e05-08"></a>

#### E05-08：静音幻觉注意力探针与幻觉空间正交投影

**题目**：（1）设解码器注意力跨 $5$ 个音频键与 $3$ 个文本键，正常语音帧音频权重为 $[0.04, 0.10, 0.52, 0.14, 0.04]$，静音帧坍缩为 5 项均分 $0.024$。按式 (5-13) 核算两者的 `AUDIORATIO` 与归一化音频熵；（2）在 $8$ 维隐状态上，校准集非语音漂移张成前 $2$ 维、真实语音位于后 $6$ 维，按式 (5-14) 执行秩 $2$ 正交投影，求投影前后幻觉能量与正交语音保留率。

**参考答案**：代入注意力诊断探针与 SVD 投影算子 $\mathbf{P}_\perp = \mathbf{I}_8 - \mathbf{U}\mathbf{U}^\top$：

- **注意力逃离音频**：正常发声帧 `AUDIORATIO` 为 $0.84$、归一化熵为 $0.7076$（聚焦于第 $3$ 音频键）；静音段 `AUDIORATIO` 跌至 $0.12$，且音频内部呈完全均匀分布，归一化熵触顶 $1.0$。
- **正交投影消除漂移**：测试隐状态在幻觉子空间的平均能量由 $2.462$ 精准清零至 $0.0$，而正交真实语音分量能量保留率高达 $100.0\%$。

工程启示：静音幻觉本质是交叉注意力逃离声学输入并滑入固定解码子空间，无需微调权重的正交投影即可在不损语音表征下定点切除幻觉。

<a id="e05-09"></a>

#### E05-09：流式 LCP 部分假设稳定器与字幕闪回消除

**题目**：一段 11 步实时流式识别流在识别 `"今天天气不错，我们出发吧"` 期间两次将字抖动为 `"今天甜气"` 与 `"今天天气布错"`。将其送入式 (5-15) 稳定器（窗长 $W = 4$、最少投票 $m_{\mathrm{vote}} = 2$），对比原始流与已提交前缀的回退次数、累计擦除字数及最终单调提交结果。

**参考答案**：统计逐帧前缀变动并跟踪滑窗公共前缀：

- **原始流剧烈闪回**：相邻步比对显示原始输出发生 $4$ 次回退、累计擦除并重绘 $7$ 个汉字，前端字幕与下游对话触发器均受抖动干扰。
- **稳定器单调提交**：仅当候选前缀跨滑窗达成公共前缀或获至少 $2$ 票共识且严格延伸旧前缀时才提交，使已提交轨迹回退次数与擦除字数双双归零（$0$ 次、$0$ 字），严格单调推进至 `"今天天气不错，我"`。

工程启示：把实时字幕拆成“严格单调已提交区”与“可改写尾部预览区”，以极小尾延迟彻底消除用户肉眼可见的字幕闪回。

<a id="e05-10"></a>

#### E05-10：中文流式分块叠字清洗器与合法重叠词白名单

**题目**：流式分块拼接产生异常输入 `"我我我想想查查电电脑，看看看爸爸妈妈慢慢走，谢谢！"`。设计基于合法重叠词白名单的清洗规则：若连续重复汉字长度 $\ge 2$ 且该字在白名单中则压至 $2$ 字，否则压至 $1$ 字。写出清洗后文本，并核验全部合法叠词与分块口吃处理结果。

**参考答案**：逐段扫描连续重复汉字并检索白名单：

- **口吃精准切除**：`"我"`、`"查"`、`"电"` 均不在叠词白名单内，`"我我我"`、`"查查"`、`"电电"` 分别压为单字；`"看"` 在白名单内，但三连 `"看看看"` 压回合法双字 `"看看"`。
- **合法叠词全保留**：`"想想"`、`"看看"`、`"爸爸"`、`"妈妈"`、`"慢慢"` 与 `"谢谢"` 共 $6$ 组合法叠词悉数保留，输出精准还原为 `"我想想查电脑，看看爸爸妈妈慢慢走，谢谢！"`。

工程启示：简单的“见重复就删成单字”会误伤大量汉语亲属称谓与动宾叠词；白名单分级折合是中文流式后处理必不可少的护栏。

<a id="e05-11"></a>

#### E05-11：后 ASR 语义感知逆文本归一化（`REQUIRE-ITN` vs. `FORBID-ITN`）

**题目**：在两句中文口语测试样本上对比带禁转护栏与朴素数字转换器：句 1 含日期、时刻、金额与约数 `"三五个人"`；句 2 含百分比 `"百分之十二点五"` 及成语虚词 `"一心一意"`、`"万一"`。计算两种方案的 `REQUIRE-ITN` 准确率、`FORBID-ITN` 保护率及朴素法过改写错误数，并给出句 1 输出对照。

**参考答案**：先以占位符屏蔽禁转短语再格式化客观数字，对比直接全局替换：

- **护栏法双百达标**：精准格式化 `"2026年12月7日"`、`"3:30"`、`"350元"` 与 `"12.5%"`（`REQUIRE-ITN` 准确率 $100\%$），同时完好保留全部 $3$ 处禁转表达（`FORBID-ITN` 保护率 $100\%$）。句 1 输出为 `"2026年12月7日下午3:30，三五个人花了350元。"`。
- **朴素法过改写事故**：关闭禁转保护后 `FORBID-ITN` 保护率跌至 $0\%$，产生 $3$ 处严重语义失真，将句 1 中的约数错改为 `"35个人"`。

工程启示：工业级 ITN 评测必须把 `REQUIRE-ITN` 与 `FORBID-ITN` 并列考核，否则单看数字格式准确率会掩盖破坏成语与约数的线上事故。

<a id="e05-12"></a>

#### E05-12：★ Wait-$k$ 调度表与 SOV$\to$SVO 动词盲区算术

**题目**：对一段 $6$ 词 SOV 源句（核心动词位于源端第 $6$ 位，单步块长 $320.0\ \mathrm{ms}$）向 $6$ 词 SVO 目标句（动词位于目标第 $2$ 位）同传。依据式 (5-16) 的 $g(t) = \min(t + k - 1, |\mathbf{X}|)$，分别计算 $k \in \{1, 3, 5\}$ 在目标第 $2$ 步时可见的源前缀长度、是否已看见源端动词，以及 $k = 5$ 的首词延迟。

**参考答案**：将 $t = 2$ 与 $|\mathbf{X}| = 6$ 依次代入调度式：

- **低 $k$ 动词盲区**：$k = 1$ 时 $g(2) = 2 < 6$，$k = 3$ 时 $g(2) = 4 < 6$。二者在必须吐出目标动词的时刻均尚未听到源端第 $6$ 位动词，只能依靠上下文强行预判。
- **高 $k$ 延迟代价**：须提高至 $k = 5$ 方可得 $g(2) = 6$ 看见完整动词，但首词起译延迟随之拉长至 $5 \times 320.0 = 1{,}600.0\ \mathrm{ms}$。

工程启示：跨语序语言对上存在结构性延迟下界，固定 Wait-$k$ 只能在“盲猜动词幻觉”与“高额起译等待”间两难，驱动同传转向自适应读写策略。

<a id="e05-13"></a>

#### E05-13：★ `AL_hyp`、`AL_ref` 负延迟漏洞与 `LAAL` 双向修复实证

**题目**：设源音频长 $|\mathbf{X}| = 10.0\ \mathrm{s}$、参考译文长 $|\mathbf{y}^*| = 10$。依据式 (5-17) 在以下三种情形下分别计算 $\mathrm{AL}_{\mathrm{hyp}}$、$\mathrm{AL}_{\mathrm{ref}}$ 与 $\mathrm{LAAL}$：（1）过生成 $|\mathbf{y}| = 20$ 且 $d(t) = 0.5 t$；（2）欠生成 $|\mathbf{y}| = 5$ 且 $d(t) = t$；（3）等长 Wait-3（$|\mathbf{y}| = 10$，$d(t) = \min(t + 2, 10)$）。

**参考答案**：三指标仅在理想斜率 $\gamma$ 上不同，其中 $\mathrm{LAAL}$ 取 $\gamma^* = \max(|\mathbf{y}|, |\mathbf{y}^*|) / |\mathbf{X}|$：

- **过生成漏洞（$|\mathbf{y}| = 20$）**：$\gamma_{\mathrm{ref}} = 1.0$ 令理想曲线落后于实际输出，算出荒谬的 $\mathrm{AL}_{\mathrm{ref}} = -4.25\ \mathrm{s}$；$\mathrm{LAAL}$ 切换 $\gamma^* = 2.0$，精准修复为 $+0.50\ \mathrm{s}$。
- **欠生成漏洞（$|\mathbf{y}| = 5$）**：$\gamma_{\mathrm{hyp}} = 0.5$ 给出负值 $\mathrm{AL}_{\mathrm{hyp}} = -1.00\ \mathrm{s}$；$\mathrm{LAAL}$ 坚守 $\gamma^* = 1.0$，精准修复为 $+1.00\ \mathrm{s}$。
- **等长一致性（Wait-3）**：当 $|\mathbf{y}| = |\mathbf{y}^*| = 10$ 时三条斜率合一，三指标严格相等均为 $3.0\ \mathrm{s}$。

工程启示：传统 AL 存在被译文长度操纵的负延迟漏洞；统一采用 `LAAL` 才能公平比较不同同传策略的真实滞后。

<a id="e05-14"></a>

#### E05-14：★ EMMA 无奇异点单调期望注意力与 Hibiki 延迟流时序

**题目**：（1）给定含精确零项的 $3 \times 4$ 伯努利停止概率矩阵，三行分别为 $[0, 0.8, 0.5, 0.9]$、$[0, 0.2, 0.7, 0.9]$ 与 $[0, 0, 0.3, 0.95]$，运行式 (5-18) 无除零递推，求各行期望注意力之和及期望源位置；（2）核算 Hibiki 在 $12.5\ \mathrm{Hz}$ Mimi 上的单帧时长与 $\Delta_{\mathrm{ac}} = 2$ 帧的附加延迟。

**参考答案**：引入辅助递推变量 $q_{i,j}$ 避免经典公式中的 $0/0$ 奇异点：

- **EMMA 单调分布**：三行概率和依次为 $0.99$、$0.9588$ 与 $0.92103$（严格 $\le 1$，剩余质量为读至句末未停）；期望源位置依次为 $2.2828$、$3.1260$ 与 $3.7792$，严格单调向前推进。
- **Hibiki 延迟流**：$12.5\ \mathrm{Hz}$ Mimi 单帧为 $1{,}000 / 12.5 = 80.0\ \mathrm{ms}$，设定 $\Delta_{\mathrm{ac}} = 2$ 帧的语义前置带来 $2 \times 80.0 = 160.0\ \mathrm{ms}$ 的结构偏移。

工程启示：无除零 EMMA 保证了可微单调注意力的数值稳定，而 Hibiki 的延迟双流把同传转化为可控恒定延迟的文本–声学联合自回归。

<a id="e05-15"></a>

#### E05-15：★ 声纹余弦验证、AAM-Softmax 角度间隔与 EER/minDCF

**题目**：在二维单位圆上设三类说话人原型位于 $0^\circ, 75^\circ, 180^\circ$，目标嵌入位于 $35^\circ$（属类 $0$），缩放 $s = 16.0$。（1）按式 (5-19) 计算自身余弦相似度，以及 $m = 0$ 与 $m = 0.2\ \mathrm{rad}$ 下的 AAM-Softmax 损失与增量；（2）在合成 $200$ 条正样本与 $400$ 条冒认余弦得分（先验 $P_{\mathrm{tgt}} = 0.01$）上，按式 (5-20) 求精确 EER、对应阈值及归一化 $\mathrm{minDCF}$。

**参考答案**：先验证角度间隔对目标对数几率的影响，再扫描判决阈值：

- **AAM-Softmax 间隔惩罚**：目标余弦为 $\cos 35^\circ = 0.819152$。在 $m = 0$ 时与缩放余弦 Softmax 偏差为 $0.0$，损失为 $0.355948$；加入 $m = 0.2\ \mathrm{rad}$ 后目标夹角扩至 $46.46^\circ$，损失抬升至 $1.490109$（净增 $+1.13416$），强迫类内更紧密聚拢。
- **验证运营指标**：扫描全阈值求得精确 $\mathrm{EER} = 2.5\%$（交点阈值 $0.5069$），在 $P_{\mathrm{tgt}} = 0.01$ 的严苛低误受先验下归一化 $\mathrm{minDCF} = 0.29$。

工程启示：EER 反映均衡工作点，而金融与门禁核身高度不对称，必须以低 $P_{\mathrm{tgt}}$ 的归一化 $\mathrm{minDCF}$ 作为上线硬闸门。

<a id="e05-16"></a>

#### E05-16：★ 双说话人 PIT 置换不变损失对比固定顺序坍塌

**题目**：在 $8$ 帧双说话人重叠片段中，说话人 0 活跃于帧 $0\text{–}4$、说话人 1 活跃于帧 $3\text{–}7$（帧 $3, 4$ 重叠）。模型对每帧活跃状态判断精准（活跃输出 $0.92$、静默输出 $0.08$），但输出通道 0 与 1 恰好互换。依据式 (5-21)，计算固定顺序 BCE、PIT 最小置换 BCE、最优置换及二者损失差。

**参考答案**：对通道置换 $\pi \in \{(0,1), (1,0)\}$ 分别求均值二元交叉熵：

- **固定顺序坍塌**：按原序对齐时 $16$ 个时频格中有 $12$ 个与标签完全相反（仅重叠的 $4$ 格一致），损失飙升至 $1.915142$，向正确网络回传巨大错误梯度。
- **PIT 置换最优**：交换通道锁定置换 $[1, 0]$ 后，全部 $16$ 格均完美匹配，损失精确等于 $-\ln(0.92) = 0.083382$，消除高达 $1.83176$ 的标签歧义惩罚。

工程启示：没有 PIT，端到端多说话人模型会在两个无序声道间反复拉扯并输出均值糊片；PIT 让网络专注分离人声而非死记通道号。

<a id="e05-17"></a>

#### E05-17：★ DER 三项拆解与单人聚类不可突破的重叠地板

**题目**：一段 $100$ 帧（$1.0\ \mathrm{s}$）双人会议中，说话人 0 活跃 $60$ 帧（$0\text{–}59$），说话人 1 活跃 $60$ 帧（$40\text{–}99$），中间 $20$ 帧两人同时重叠发言。分别计算：（1）理想单人聚类（每帧最多指派 1 人，如 $0\text{–}49$ 归人 0、$50\text{–}99$ 归人 1）的漏检率、混淆率与总 DER；（2）支持重叠且通道互换的 Powerset EEND 总 DER。

**参考答案**：总参考说话人帧数为 $60 + 60 = 120$ 帧，代入 DER 定义核算：

- **单人聚类重叠地板**：在帧 $40\text{–}59$ 两人同说时，单人聚类虽可保持 $0.0\%$ 身份混淆与 $0.0\%$ 虚警，但必漏掉其中 $1$ 人共 $20$ 帧，触及不可突破的漏检地板 $20 / 120 = 16.67\%$（总 DER $= 16.67\%$）。
- **Powerset EEND 突破上限**：将重叠类直接纳入幂集分类后，经最优一对一映射即使轨道互换也可达 $0.0\%$ DER。

工程启示：在存在频繁插话的真实会议中，继续打磨传统单人聚类的声纹嵌入无法压低漏检地板，必须切换至原生支持重叠的神经日志架构。

<a id="e05-18"></a>

#### E05-18：★ SOT 起始时间串行化与 `cpWER` vs. `tcpWER` 容差审计

**题目**：（1）对乱序到达的三段发言 `(2.1 s, B, "sure okay")`、`(0.5 s, A, "hello please start")` 与 `(4.0 s, A, "thanks")`，按式 (5-22) 生成 SOT 串行目标序列。

（2）参考中 A 在 $1.0\ \mathrm{s}$ 说 `"yes"`、$25.0\ \mathrm{s}$ 说 `"done"`，B 在 $10.0\ \mathrm{s}$ 与 $11.0\ \mathrm{s}$ 说 `"start now"`，而假设把 A 的 `"yes"` 错置在 $24.5\ \mathrm{s}$。对比式 (5-23) 的 `cpWER` 与 $5.0\ \mathrm{s}$ 容差 `tcpWER`。

**参考答案**：按起始时刻排序并执行带时间门控的编辑距离审计：

- **SOT 串行输出**：按 $0.5\ \mathrm{s} < 2.1\ \mathrm{s} < 4.0\ \mathrm{s}$ 重排并以换人符拼接，得 `"hello please start <sc> sure okay <sc> thanks <eos>"`。
- **`cpWER` 漏洞 vs. `tcpWER` 审计**：两说话人共 $4$ 个参考词。无时间约束的 `cpWER` 仅比对拼接文本，将相隔 $23.5\ \mathrm{s}$ 的 `"yes"` 误判匹配，虚报 $0.0\%$ 错误；加入 $5.0\ \mathrm{s}$ 时间容差门控后，`"yes"` 禁止跨时匹配，计 $1$ 删除 $+ 1$ 插入共 $2$ 处编辑，`tcpWER` 精准暴露 $2 / 4 = 50.0\%$ 错误。

工程启示：多说话人长会议转写评测若仅看 `cpWER`，会把严重时间漂移与跨段幻觉掩盖为零误差，必须引入带时间容差的 `tcpWER` 审计。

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
