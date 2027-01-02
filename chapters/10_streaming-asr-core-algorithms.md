# 第 10 章 · 流式与长音频语音识别核心算法引擎

🌐 **简体中文** ｜ [English](../chapters_en/10_streaming-asr-core-algorithms.md)

> **阅读耗时预估**：零基础精读约 **50～60 分钟**；熟悉文本自回归解码的工程师按下方差分通道速读约 **22 分钟**。
>
> **LLM 工程师快速差分通道**：如果你已熟悉文本 Transformer 自回归生成，本章真正属于语音识别的五个核心算法增量是：① **为什么声音没有逐帧对齐真值却能端到端求导**（§10.2 `G09`：CTC 空白符不是静音而是分隔符，靠对数域前后向与软对齐占比得出解析梯度）；② **为什么逐帧贪心会吞字、直接加外部语言模型又会引发先验撞车**（§10.3 `G10–G11`：双轨前缀束搜索防塌缩，以及 ILME 内部语言模型扣除与过扣幻觉警报）；③ **为什么标准 RNN-T 会在 5,000 词表下瞬间吃光 `10.91 GiB` 显存，以及 Pruned RNN-T 与 TDT 如何同时降显存并跳帧提速**（§10.4 `G12`）；④ **为什么长静音下纯自回归 AED 会失锚复读，以及 Whisper 30 秒滑窗 Seek 状态机怎样防死循环与上下文投毒**（§10.5 `G13`）。
>
> **前置与动手入口**：本章承接[第 5 章](08_ssl-jepa-sylber-unified-encoders.md)自监督听觉表征与前期时频前端，完整覆盖 `G09–G13` 五套纯 NumPy 零 GPU 教学内核（位于 `codes/kernels/g09_ctc_forward_backward.py` 至 `g13_whisper_seek_window.py`）。动手体验可直接运行 10 秒微玩具 `.venv/bin/python scripts/omni_lab.py toy 04`（对比 CTC 贪心漏字与静音复读幻觉），并展开 §10.4.3 主嵌交互实验室 [Sim-04（RNN-T / TDT 格点标签页）](../assets/readme/lab/sim04_ctc_rnnt_lattice.html?embed=1&tab=rnnt)。

当一段连续语音流以每秒 50 帧或 25 帧的节奏源源不断涌入识别引擎时，解码器面对的是一道极具挑战性的**多对一非等长对齐难题**：10 秒语音对应 500 帧连续声学特征，却往往只对应 25 个汉字或英文子词；而且训练集只给出一整句音频和一整句参考文本，几乎从不标注每个字究竟起于第几毫秒、止于第几毫秒。本章沿着从经典混合系统到现代端到端流式引擎的演进主线，逐一推演五大核心解码算法的精确数学、显存账本与工程防死锁状态机。

> **最小操作指标盒**：语音识别的基础精度标尺是词错率 `WER ↓` 与字错率 `CER ↓`，定义为替换数 $N_S$、删除数 $N_D$、插入数 $N_I$ 之和除以参考总长度；横向比较模型时必须锁死同一套文本规整脚本（标点、大小写、数字展开口径一致）。流式部署还须同步汇报**首字延迟 / 尾字延迟（`ms ↓`）**、按新增帧移时长归一化的实时因子 **`RTF ↓`**（或其倒数批吞吐 **`RTFx ↑`**），以及在 `> 10 s` 连续静音底噪下的**静音幻觉率（`% ↓`）**。

---

<a name="sec-10-1"></a>

## 10.1 从经典混合 ASR 到端到端对齐革命

在深度学习席卷语音界之前，工业级语音识别系统统治了近三十年的是**经典混合架构（GMM-HMM / DNN-HMM）**。它的顶层出发点极其清晰——利用贝叶斯定理，将“给定声学特征序列 $\mathbf{X}$ 寻找最可能词串 $\mathbf{y}$”拆分为三个完全独立的模块：

1. **声学模型（Acoustic Model）** $P(\mathbf{X} \mid \mathbf{s})$：用高斯混合模型（GMM）或深度神经网络估计每一帧声学特征属于某个隐马尔可夫模型（HMM）三状态音素片段的似然。
2. **发音词典（Lexicon）** $L$：由语言学家手工编写，规定每个词对应哪几串上下文相关音素（如英语三音素 Triphone）。
3. **语言模型（Language Model）** $P(\mathbf{y})$：通常为统计 $n$-gram 模型，刻画词串在自然语言中的先验通顺度。

为了把这三个异构模块在解码期高效拼在一起，经典系统（如 Kaldi 生态）引入了**加权有限状态转换器（WFST）**——把 HMM 拓扑图 $H$、上下文音素映射 $C$、发音词典 $L$ 与语言模型文法 $G$ 离线级联复合、确定化并最小化，编译成一张统一的静态解码图 $\mathcal{G}_{\mathrm{dec}} = \min(\det(H \circ C \circ L \circ G))$。在这张图上寻找最优路径的代数基础被称为**热带半环（Tropical Semiring）** $(\mathbb{R} \cup \{+\infty\},\; \oplus = \min,\; \otimes = +,\; \bar{0} = +\infty,\; \bar{1} = 0)$：它把原始概率空间的“串行乘法”变成负对数域的“代价加法（$\otimes$）”，把“多条等价路径选最优（Viterbi）”变成“取最小代价（$\oplus$）”：

$$
\hat{\mathbf{y}} = \arg\max_{\mathbf{y}} P(\mathbf{X} \mid \mathbf{y})\, P(\mathbf{y})
= \arg\min_{\mathbf{y}} \left( -\ln P(\mathbf{X} \mid \mathbf{y}) - \lambda_{\mathrm{lm}}\ln P(\mathbf{y}) \right), \qquad
w(\pi_1 \cup \pi_2) = w(\pi_1) \oplus w(\pi_2) = \min\!\bigl(w(\pi_1),\, w(\pi_2)\bigr) \tag{10-1}
$$

> **符号速译与 15 秒热带半环心算**：$w(\pi) = \sum_{e \in \pi} w(e)$ 为单条路径上所有弧的负对数权重之和（越小代表概率越高）；$\lambda_{\mathrm{lm}}$ 为语言模型缩放权重；半环乘法单位元 $\bar{1} = 0$（对应概率 `1`）、加法单位元 $\bar{0} = +\infty$（对应概率 `0`）。设通往同一词的两条路径弧代价分别为 `(1.2, 0.8)` 与 `(0.5, 2.0)`：按热带半环先做路径内 $\otimes$ 加法得 `2.0` 与 `2.5`，再做路径间 $\oplus$ 取小得 **`2.0`**，自动锁死最优 Viterbi 路径。

下表拆解经典 $H \circ C \circ L \circ G$ 四级转换器各自的输入/输出符号契约，便于看清传统流水线为何维护沉重：

| 级联模块 | 输入符号域 | 输出符号域 | 核心工程职责与典型体积瓶颈 |
|---|---|---|---|
| **$H$（HMM 拓扑）** | 声学三状态 ID（如 `s_1, s_2, s_3`） | 上下文相关音素（Triphone） | 吸收语音时长伸缩（自环转移） |
| **$C$（上下文映射）** | 上下文相关三音素 | 单音素（Monophone） | 刻画协同发音对前后音素的声学偏移 |
| **$L$（发音词典）** | 单音素串 | 词表整词 | 依赖语言学专家手写多音字与外语借词 |
| **$G$（语言模型文法）** | 词序列（$n$-gram 转移） | 词序列（带负对数语言代价） | 4-gram 大词表复合后静态图常超数 GiB 内存 |

尽管 WFST 解码速度惊人、极易热插拔领域词典，但混合系统背负三座沉重大山：第一，声学模型、词典和语言模型各自优化互不相干的目标，声学对齐高度依赖多轮繁琐的 GMM 强制对齐自举；第二，手工维护上百种语言的音素集与多音字词典成本极高；第三，静态 $HCLG$ 解码图在面对大词表与长程神经语言模型时体积暴涨，难以融入上下文语义推理。

端到端对齐革命的本质，就是把这三道割裂环节收拢进同一个可微计算图，让梯度从最终文字损失直接贯穿声学编码器。围绕“**如何在没有逐帧真值时，既自动对齐变长声学帧、又在流式与长静音下守住单调稳定**”，现代工业 ASR 收敛出四大端到端对齐引擎：**帧同步 CTC**、**二维格点 RNN-T / TDT**、**全局注意力 AED / 混合 CTC-AED**，以及接轨大模型的 **Encoder–Projector–LLM**。接下来四节将结合 `G09–G13` 教学内核，逐一打通它们的零黑盒数学与工程实现。

---

<a name="sec-10-2"></a>

## 10.2 `G09` CTC 折叠算子、对数域前后向与解析梯度

**连接主义时序分类（Connectionist Temporal Classification, CTC，Graves et al., 2006）**是端到端语音识别的第一块基石。它的构思简洁而深刻：既然不知道每个字落在哪几帧，就让编码器在每一帧都输出一个词表概率分布，再定义一套确定性的**多对一折叠算子 $\mathcal{B}(\boldsymbol{\pi})$**，把全部能折叠成目标句 $\mathbf{y}$ 的帧级路径概率加总起来直接最大化。

<a name="sec-10-2-1"></a>

### 10.2.1 `<blank>` 符号的严格语义与不可颠倒的两步折叠算子

初学者理解 CTC 最容易栽进一个语义误区，即把空白符 **`<blank>`**（公式记作 $\varnothing$）误解为“静音帧”或“词间空格”。必须从第一天就纠正这一概念：**`<blank>` 绝不是静音！它的唯一精确定义是“当前时间帧暂不吐出新字符，并在需要时充当连续相同字符的时间分隔符”**。

用经典的 **5 帧拼 `"book"` 撞墙实验**一眼看穿引入 `<blank>` 的刚性理由。假设说话人念出单词 `"book"`，跨越 `5` 帧声学特征。因为同一个音素在自然语速下常常持续多帧（例如 `b - b - o - k - k`），折叠规则必须合并相邻重复字符。可一旦只做相邻去重，无论编码器把两个 `'o'` 排成 `b - o - o - k - k` 还是 `b - o - o - o - k`，两个紧挨着的 `'o'` 都会被无情压成一个 `'o'`，永远塌缩成错词 **`"bok"`**。

![图144 CTC 空白符折叠法则与 5 帧格点路径追踪（"book" vs. "bok"）](../figures/fig144_concept_ctc_trellis_collapse.png)

*图 144 直观展示 5 帧路径折叠法则：绿色路径凭借中间的空白符 `∅` 隔开两个 `'o'` 精准还原 `"book"`；红色路径省去空白符导致双 `'o'` 相邻合并，永久塌缩为 `"bok"`。*

为此，CTC 在原始词表 $\mathcal{V}$ 中仅扩充唯一特殊符号 `<blank>`（记作 $\varnothing$，扩充词表大小变为 $|\mathcal{V}| + 1$），并规定**顺序不可颠倒的两步折叠算子 $\mathcal{B}(\boldsymbol{\pi})$**：

1. **第一步（相邻去重）**：将帧路径 $\boldsymbol{\pi} = (\pi_1, \dots, \pi_T)$ 中连续相同的相邻符号压成一个（注意此时 `<blank>` 仍保留在序列里，起到隔离墙作用）。
2. **第二步（删除 `<blank>`）**：删去序列中所有的 `<blank>`，得到最终输出文本 $\mathbf{y}$。

验算三条路径（对应内核 `codes/kernels/g09_ctc_forward_backward.py::ctc_collapse`）：`[a, a, <blank>, a]` 先去重得 `[a, <blank>, a]`，再删 `<blank>` 得 **`[a, a]`**；`[<blank>, a, a, <blank>]` 先去重得 `[<blank>, a, <blank>]`，再删 `<blank>` 得 **`[a]`**；`[<blank>, <blank>, <blank>]` 折叠为空串 **`[]`**。若颠倒两步顺序先删 `<blank>` 再去重，`[a, a, <blank>, a]` 立刻错塌为 `[a]`。

由此还可直接导出 CTC 的**最小对齐帧数定理**：对于长度为 $U$、包含 $R = \sum_{u=2}^{U} \mathbb{I}[y_u = y_{u-1}]$ 处相邻重复字符的目标串 $\mathbf{y}$，合法路径存在的充要条件是声学帧数 $T \ge T_{\min}(\mathbf{y}) = U + R$（每出现一对相邻同字，中间至少须夹 `1` 帧 `<blank>`）。一旦入口下采样倍率过高导致 $T < U + R$，合法路径集合直接为空、CTC 损失发散至 $+\infty$。

<a name="sec-10-2-2"></a>

### 10.2.2 扩展状态轨、对数域前向–后向递推与解析 Logit 梯度

由于 $T$ 帧、词表 $V$ 的全部路径数为 $V^T$，训练期绝不可能暴力枚举求和。CTC 的精妙之处在于将目标串 $\mathbf{y} = (y_1, \dots, y_U)$ 前后与字间全部插入 `<blank>`，构造成长度为 $S = 2U + 1$ 的**扩展状态轨** $\mathbf{y}' = [\varnothing, y_1, \varnothing, y_2, \varnothing, \dots, y_U, \varnothing]$（内核中为 0-based 索引 `0..S-1`，数学公式记 1-based $s \in \{1, \dots, S\}$）。任何合法路径在扩展轨上每推进 1 帧，仅允许三种单调转移：

- **停在原地**（$s \to s$）：拖长当前音素或连续吐 `<blank>`；
- **前进一格**（$s-1 \to s$）：从空白进入下一实字，或从实字退出到空白；
- **跨空跳两格**（$s-2 \to s$）：**仅当 $s \ge 3$、当前格为实字（$y'_s \ne \varnothing$）且与前一个实字不同（$y'_s \ne y'_{s-2}$）时合法**——如果两字相同（如 `"book"` 的两个 `'o'`），跨空跳两格被红叉禁止，强迫路径必须踩进中间的 `<blank>` 格！

![图 6-SVG-1 CTC 扩展序列跳格合法与禁止规则示意](../figures/svg/svg_ch04_ctc_trellis_rules.svg)

*图 6-SVG-1 标出 CTC 扩展轨的三类合法转移与禁止跳格红叉：遇到 `<blank>` 或相邻重复字符时禁止跨两格，以几何拓扑硬保证折叠算子 $\mathcal{B}$ 的合法性。*

为避免几十上百帧概率连乘在浮点精度下迅速下溢成零，全部动态规划必须在对数域借 `logsumexp` 完成。令 $\ell_{t,k} = \ln P_{t,k} = \ln \operatorname{Softmax}(\mathbf{z}_t)_k$ 为帧 $t$ 发射符号 $k$ 的对数概率。定义**含本帧发射**的对数前向变量 $\alpha_t(s)$（从第 `1` 帧到第 $t$ 帧停在状态 $s$ 的所有合法前缀概率之和的对数）与**不含本帧发射**的对数后向变量 $\beta_t(s)$（从第 $t$ 帧状态 $s$ 出发走完剩余 $t+1 \dots T$ 帧的所有合法后缀概率之和的对数），二者满足精确递推：

$$
\begin{aligned}
\alpha_1(1) &= \ell_{1, \varnothing}, \qquad \alpha_1(2) = \ell_{1, y_1}, \qquad \alpha_1(s) = -\infty \;\; (s \ge 3), \\
\alpha_t(s) &= \ell_{t, y'_s} + \mathrm{logsumexp}_{r \in \mathcal{N}_{\mathrm{fwd}}(s)}\!\bigl(\alpha_{t-1}(r)\bigr), \qquad
\ln Z = \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) = \mathrm{logsumexp}\!\bigl(\alpha_T(S-1),\; \alpha_T(S)\bigr), \\
\beta_T(S) &= 0, \qquad \beta_T(S-1) = 0, \qquad \beta_T(s) = -\infty \;\; (s \le S-2), \\
\beta_t(s) &= \mathrm{logsumexp}_{r \in \mathcal{N}_{\mathrm{bwd}}(s)}\!\bigl(\beta_{t+1}(r) + \ell_{t+1, y'_r}\bigr)
\end{aligned} \tag{10-2}
$$

> **符号速译**：$\mathcal{N}_{\mathrm{fwd}}(s)$ 为可合法转入状态 $s$ 的前驱集合（满足跳格条件时含 $\{s, s-1, s-2\}$，否则仅含 $\{s, s-1\} \cap \{1, \dots, S\}$）；$\mathcal{N}_{\mathrm{bwd}}(s)$ 为状态 $s$ 可合法转出的后继集合（对称地，仅当 $s+2 \le S$ 且 `can_skip[s+2]` 为真时含 $s+2$）；注意 $\alpha_t(s)$ 已包含本帧发射 $\ell_{t, y'_s}$，而 $\beta_t(s)$ 不含本帧发射，因此二者相加 $\alpha_t(s) + \beta_t(s)$ 恰好不重不漏地覆盖整条路径经过 $(t, s)$ 的完整对数概率！

据此可将帧 $t$ 占据扩展状态 $s$ 的软后验概率写为 $\gamma_t^{\mathrm{state}}(s) = \exp\bigl(\alpha_t(s) + \beta_t(s) - \ln Z\bigr)$，再把所有映射到同一词表符号 $k$ 的状态后验累加得到帧级符号边际后验 $\gamma_{t,k}$。对 CTC 负对数似然损失 $\mathcal{L}_{\mathrm{CTC}} = -\ln Z$ 按链式法则对未归一化 Logit $z_{t,k}$ 求偏导，借助 $\frac{\partial \ln Z}{\partial \ell_{t,k}} = \gamma_{t,k}$ 与 Softmax 雅可比恒等式 $\frac{\partial \ell_{t,j}}{\partial z_{t,k}} = \delta_{jk} - P_{t,k}$ 及每帧后验归一 $\sum_j \gamma_{t,j} = 1$，化简得出极其优雅的**解析梯度总式**：

$$
\gamma_{t, k} = \sum_{s:\, y'_s = k} \exp\!\bigl(\alpha_t(s) + \beta_t(s) - \ln Z\bigr), \qquad
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t, k}} = -\sum_{j=1}^{V} \gamma_{t,j}\bigl(\delta_{jk} - P_{t,k}\bigr) = P_{t, k} - \gamma_{t, k} \tag{10-3}
$$

> **符号速译**：$P_{t,k} = \operatorname{Softmax}(\mathbf{z}_t)_k$ 为模型当前在帧 $t$ 对符号 $k$ 的预测概率；$\gamma_{t,k}$ 为全部合法对齐路径投票算出的帧 $t$ 符号 $k$ 软真值占比（每一帧均严格满足 $\sum_{k=1}^{V} \gamma_{t,k} = 1$）。解析梯度的物理直觉与普通单帧交叉熵完全同构：**当前预测概率减去动态规划算出的软真值概率**——模型预测高了梯度为正往下压，预测低了梯度为负往上推。

<a name="sec-10-2-3"></a>

### 10.2.3 1 分钟完整手算例与 Peaky Behavior 尖峰机理（内核 `G09`）

把 `codes/kernels/g09_ctc_forward_backward.py::run_demo` 中的极简标杆搬到纸面，60 秒完成一次零跳步手工核验。设帧数 $T = 3$（0-based 帧索引 $t \in \{0, 1, 2\}$），词表 $V = 2$（`0: <blank>`, `1: 'a'`），所有帧的原始 Logit 均为 `0`，因此每帧均匀分布 $P_{t, \varnothing} = P_{t, \mathrm{a}} = \mathbf{0.5}$。设目标序列为单字 $\mathbf{y} = [\mathrm{a}]$，扩展轨 $\mathbf{y}' = [\varnothing, \mathrm{a}, \varnothing]$（长 $S = 3$）：

1. **枚举核验总概率 $Z$**：3 帧共有 $2^3 = 8$ 条等概率路径，每条概率均为 $0.5^3 = 1/8$。其中只有两条路径非法——全空白 `(_, _, _)` 折叠为空串 `[]`，夹空白 `(a, _, a)` 折叠为双写 `[a, a]`。其余 **`6` 条路径**全部合法折叠为 `[a]`：`(_, _, a)`、`(_, a, _)`、`(a, _, _)`、`(_, a, a)`、`(a, a, _)`、`(a, a, a)`。因此总似然精确等于 **$Z = 6/8 = 3/4 = \mathbf{0.75}$**，损失 $\mathcal{L}_{\mathrm{CTC}} = -\ln(3/4) \approx \mathbf{0.2877}$。
2. **逐帧拆解软后验 $\gamma_{t, \mathrm{a}}$ 与解析梯度**：数一数这 `6` 条合法路径在每一帧上有几条取了 `'a'`：
    - **首帧 $t = 0$**：取 `'a'` 的合法路径为 `(a, _, _)`、`(a, a, _)`、`(a, a, a)` 共 `3` 条（注意 `(a, _, a)` 非法未入选），故 $\gamma_0(\mathrm{a}) = 3/6 = \mathbf{1/2}$，梯度 $P_0(\mathrm{a}) - \gamma_0(\mathrm{a}) = 1/2 - 1/2 = \mathbf{0}$；
    - **中间帧 $t = 1$**：取 `'a'` 的合法路径为 `(_, a, _)`、`(_, a, a)`、`(a, a, _)`、`(a, a, a)` 共 **`4` 条**，故 **$\gamma_1(\mathrm{a}) = 4/6 = \mathbf{2/3} \approx 0.6667$**（$\gamma_1(\varnothing) = 1/3$），解析梯度精确等于 **$P_1(\mathrm{a}) - \gamma_1(\mathrm{a}) = 1/2 - 2/3 = \mathbf{-1/6} \approx -0.1667$**（空白梯度为 $+1/6$）；
    - **末帧 $t = 2$**：对称于首帧，取 `'a'` 的合法路径亦为 `3` 条，故 $\gamma_2(\mathrm{a}) = \mathbf{1/2}$，梯度为 **`0`**。

为验证式 (10-2) 的动态规划表格与上述穷举丝毫不差，下表将式 (10-2) 的 1-based 对数域变量切换为 0-based 线性概率域（记 $\tilde{\alpha}_t(s) = e^{\alpha_t(s)}$、$\tilde{\beta}_t(s) = e^{\beta_t(s)}$，帧与状态索引均从 `0` 起算），直接写出该例的 $3 \times 3$ 前向 $\tilde{\alpha}_t(s)$、后向 $\tilde{\beta}_t(s)$ 与状态占空 $\gamma_t^{\mathrm{state}}(s) = \tilde{\alpha}_t(s)\tilde{\beta}_t(s) / Z$ 逐格对照表（这里 $y' = [\varnothing, \mathrm{a}, \varnothing]$，每帧概率均为 $1/2$）：

| 扩展状态 $s$ | $t=0$（$\tilde{\alpha} \;/\; \tilde{\beta} \;\to\; \gamma^{\mathrm{state}}$） | $t=1$（$\tilde{\alpha} \;/\; \tilde{\beta} \;\to\; \gamma^{\mathrm{state}}$） | $t=2$（$\tilde{\alpha} \;/\; \tilde{\beta} \;\to\; \gamma^{\mathrm{state}}$） |
|---|---|---|---|
| $s=0\ (\varnothing)$ | $1/2 \;/\; 3/4 \;\to\; \mathbf{1/2}$ | $1/4 \;/\; 1/2 \;\to\; \mathbf{1/6}$ | $1/8 \;/\; 0 \;\to\; \mathbf{0}$ |
| $s=1\ (\mathrm{a})$ | $1/2 \;/\; 3/4 \;\to\; \mathbf{1/2}$ | $1/2 \;/\; 1 \;\to\; \mathbf{2/3}$ | $3/8 \;/\; 1 \;\to\; \mathbf{1/2}$ |
| $s=2\ (\varnothing)$ | $0 \;/\; 1/4 \;\to\; \mathbf{0}$ | $1/4 \;/\; 1/2 \;\to\; \mathbf{1/6}$ | $3/8 \;/\; 1 \;\to\; \mathbf{1/2}$ |

核对表内任意一列：第 $t=2$ 帧合法终态为 $s=1$ 与 $s=2$，前向相加得 $Z = 3/8 + 3/8 = \mathbf{3/4}$；第 $t=1$ 帧将 $s=0$ 与 $s=2$ 两个空白格占比相加得 $\gamma_1(\varnothing) = 1/6 + 1/6 = \mathbf{1/3}$，实字格占比为 $\gamma_1(\mathrm{a}) = \mathbf{2/3}$，每列状态和恒等于 `1.0`，与内核 `g09_ctc_forward_backward.py` 输出精度对齐至 $10^{-16}$。

请留意这个 1 分钟口算意外揭露的深刻现象：**即使输入三帧完全对称无差别，CTC 梯度也会把唯一的正向推动力（$-1/6$）全部集中在中间帧 $t = 1$，而两端帧梯度为零！** 将这一微观机制放大到完整训练周期，便诞生了 CTC 最著名的**尖峰行为（Peaky Behavior）**——收敛后的 CTC 模型在绝大多数声学帧上都会输出接近 `1.0` 的 `<blank>` 概率，只在每个音素或汉字最具辨识度的单帧核心上猛然爆发一根极窄的实字概率尖峰。

尖峰行为是一把双刃剑：工程上的巨大红利是解码器在推理期可直接跳过高置信 `<blank>` 帧大幅加速；但它的失效边界同样致命——**不能把 CTC 单帧尖峰时刻直接当作音素的物理起止边界**（尖峰常常偏滞后于真实起音几十毫秒，做精准卡拉 OK 字幕或语音编辑必须改用专用强制对齐器），同时由于 CTC 严格假设各帧输出在给定编码特征后条件独立，它缺乏显式语言模型建模能力，面对同音词与连读极易出现拼写错乱。直接运行 `.venv/bin/python codes/kernels/g09_ctc_forward_backward.py` 或微玩具 `.venv/bin/python scripts/omni_lab.py toy 04` 即可亲手验证上述全部数值与暴雷反例。

---

<a name="sec-10-3"></a>

## 10.3 `G10` CTC Prefix Beam Search 与 `G11` 外部 LM 浅融合和 ILME

训练期 CTC 把等价路径的概率全部相加求得精确边缘似然；但在推理期如果图省事只做**逐帧贪心解码**（每帧取 `argmax` 后折叠），就会把“路径边缘总概率”偷换成“单条路径最大概率”，引发严重的漏字与空输出塌缩。本节先推演精准合并等价路径的 **CTC Prefix Beam Search（`G10`）**，再攻克接入外部领域语言模型时的核心陷阱——**内部语言模型先验冲突与 ILME 扣除（`G11`）**。

<a name="sec-10-3-1"></a>

### 10.3.1 `G10` 双轨前缀束搜索与 2 帧贪心塌缩反例

先看内核 `codes/kernels/g10_ctc_prefix_beam.py::run_demo` 内置的经典 **2 帧贪心反例**。设 $T = 2$ 帧、词表 `{"<blank>", "a", "b"}`，每一帧模型都给出概率分布 `[0.50, 0.40, 0.10]`：

- **贪心解码结果**：每帧独立挑最大概率符号 `<blank>`（`0.50`），拼出路径 `(<blank>, <blank>)`，单路径概率 $0.50 \times 0.50 = \mathbf{0.25}$，折叠后错误吐出**空串 `""`**！
- **精确边缘总概率**：折叠为 `"a"` 的合法路径共有三条——`(<blank>, a)`（$0.50 \times 0.40 = 0.20$）、`(a, <blank>)`（$0.40 \times 0.50 = 0.20$）与 `(a, a)`（$0.40 \times 0.40 = 0.16$），合并总概率高达 $0.20 + 0.20 + 0.16 = \mathbf{0.56}$，是空串概率 `0.25` 的两倍多！

为什么普通的文本束搜索无法直接套用在 CTC 上？因为同一条已折叠文本前缀 $\ell$（例如 `"a"`）在第 $t-1$ 帧结束后，存在两种截然不同的“尾巴状态”：一种是第 $t-1$ 帧刚吐完 `<blank>`（如路径 `a, <blank>`），另一种是第 $t-1$ 帧刚吐完末字 `'a'`（如路径 `<blank>, a` 或 `a, a`）。当第 $t$ 帧再次到来相同字符 `'a'` 时，**前者必须拼出双写前缀 `"aa"`，后者则必须原地吸收折叠回 `"a"`**！如果把两类路径糊成单一概率，就永远分不清何时该拼双写、何时该原地合并。

因此，**CTC Prefix Beam Search（Hannun et al., 2014）**为束内每个候选前缀 $\ell$ 严格维护两条独立轨道——以空白结尾的概率 $P_{\mathrm{b}}(\ell, t)$ 与以非空白结尾的概率 $P_{\mathrm{nb}}(\ell, t)$（总声学概率 $P_{\mathrm{tot}}(\ell, t) = P_{\mathrm{b}}(\ell, t) + P_{\mathrm{nb}}(\ell, t)$，代码均在对数域用 `logaddexp` 累加），在第 $t$ 帧对每个候选前缀 $\ell$（末字记作 $\ell_{\mathrm{end}}$）执行严格分流更新：

$$
\begin{aligned}
P_{\mathrm{b}}(\ell, t) &\mathrel{+}= P_{\mathrm{tot}}(\ell, t-1)\, P_{t, \varnothing}, \\
P_{\mathrm{nb}}(\ell, t) &\mathrel{+}= P_{\mathrm{nb}}(\ell, t-1)\, P_{t, \ell_{\mathrm{end}}} \quad (\ell \ne \varepsilon), \\
P_{\mathrm{nb}}(\ell \oplus c, t) &\mathrel{+}= \begin{cases}
P_{\mathrm{b}}(\ell, t-1)\, P_{t, c}, & c = \ell_{\mathrm{end}}, \\
P_{\mathrm{tot}}(\ell, t-1)\, P_{t, c}, & c \ne \ell_{\mathrm{end}}
\end{cases}
\end{aligned} \tag{10-4}
$$

> **符号速译**：$\varepsilon$ 表示空前缀（初始化 $P_{\mathrm{b}}(\varepsilon, 0) = 1,\; P_{\mathrm{nb}}(\varepsilon, 0) = 0$）；$\ell \oplus c$ 表示在前缀 $\ell$ 末尾追加新非空白字符 $c$；$\mathrel{+}=$ 表示不同前驱落到同一目标前缀与同一尾态时执行概率累加（对数域用 `logaddexp`）。当挂载外部语言模型打分 $\ln P_{\mathrm{LM}}(\ell)$ 与长度奖励 $\beta_{\mathrm{len}} |\ell|$ 时，**组合排序分 $S(\ell, t) = \ln P_{\mathrm{tot}}(\ell, t) + \alpha_{\mathrm{lm}}\ln P_{\mathrm{LM}}(\ell) + \beta_{\mathrm{len}} |\ell|$ 只能用于每步末尾的束排序与 Top-$B$ 剪枝，不可写回声学递推态 `(log_p_blank, log_p_non_blank)`**，否则同一前缀的语言模型分数会在后续每一帧被反复叠加导致分数爆炸！

沿着上面的 2 帧反例 `[0.50, 0.40, 0.10]` 手走一遍式 (10-4)：$t=1$ 时空串 `""` 得 $P_{\mathrm{b}}=0.50$、`"a"` 得 $P_{\mathrm{nb}}=0.40$；到 $t=2$ 时，`"a"` 的空白尾收进 $0.40 \times 0.50 = 0.20$，非空白尾同时收进空串追加（$0.50 \times 0.40 = 0.20$）与自身原地吸收（$0.40 \times 0.40 = 0.16$）合计 `0.36`，两轨相加精确得 **`0.56`**，与穷举丝毫不差。

**束宽 $B = 2$ 中文同音字 3 步前缀剪枝走查**。面对中文密集同音字，前缀束搜索每帧仅保留综合分前 $B$ 个前缀。设音频真实内容为“他买”，每帧核心候选发射概率为——$t=1$（`他:0.45, 她:0.40, 塌:0.15`），$t=2$（`_:0.80, 他:0.10, 她:0.10`），$t=3$（`买:0.70, 埋:0.20, _:0.10`），外接轻量语言模型对生僻搭配 `"塌埋"` 乘 `0.1` 惩罚，追踪 $B=2$ 的 3 步演化：

```text
t=1 展开: "他"(0.45) | "她"(0.40) | "塌"(0.15)
          ──▶ B=2 剪枝: 留 "他"(0.45), "她"(0.40); 剪掉 "塌"
              │            │
t=2 吸收: "他": P_b = 0.45*0.80 = 0.360, P_nb = 0.45*0.10 = 0.045 ──▶ 合计 0.405
          "她": P_b = 0.40*0.80 = 0.320, P_nb = 0.40*0.10 = 0.040 ──▶ 合计 0.360
              │            │
t=3 拼字: "他买"(0.2835) | "她买"(0.2520) | "他埋"(0.0810)
          ──▶ B=2 终选: "他买" / "她买" 胜出, 生僻前缀 "塌" 早已出局
```

这棵 3 步树点明两条实战要点：第一，$t=2$ 上 `"他,_"` 与 `"他,他"` 被双轨合并进同一前缀 `"他"`，避免等价拖音路径挤占有限束宽；第二，若首字在嘈杂环境下真值声学分一时偏低而掉出前 $B$ 名，后续语言模型再强也无力回天，因此工业中文流式 CTC 前缀束通常将束宽设在 $B \in [8, 16]$。

![图105 二维 RNN-T 格点与 TDT 跳帧转移及流式防闪烁稳定器与三规则端点架构示意](../figures/fig105_concept_rnnt_lattice_stabilizer.png)

*图 105 将单调格点解码与后置流式防闪烁稳定器、三规则端点检测串联成端到端实时字幕工作流，承上启下连接前缀束搜索、外部语言模型重打分与二维换能器格点。*

<a name="sec-10-3-2"></a>

### 10.3.2 `G11` 外部 LM 浅融合与内部语言模型扣除（ILME）

在医疗问诊、金融投研、专有名词通讯录等垂直业务中，通用端到端 ASR（尤其是内置预测网络或自回归解码器的 RNN-T 与 AED）经常把罕见领域专词误听成发音完全相同的日常高频词。最直接的补救办法是**外部语言模型浅融合（Shallow Fusion）**：在推理重打分时加上目标领域外部语言模型（ELM）的对数概率 $\lambda_{\mathrm{ext}} \ln P_{\mathrm{ELM}}(\mathbf{y})$。

然而浅融合在实践中常常出现“加小权重拽不动高频日常词，加大权重又把正常句子改错”的怪现象。拆开贝叶斯公式就能一眼看穿病根：端到端 ASR 模型直接输出的不是纯声学似然 $P(\mathbf{X} \mid \mathbf{y})$，而是**已经把源域训练集语言先验 $P_{\mathrm{ILM}}(\mathbf{y})$ 熔铸在内的后验概率** $P_{\mathrm{ASR}}(\mathbf{y} \mid \mathbf{X}) \propto P(\mathbf{X} \mid \mathbf{y})\, P_{\mathrm{ILM}}(\mathbf{y})$！当我们把通用新闻/播客语料训出的 ASR 直接和医疗外部语言模型相加时，目标后验里同时存在“通用源域先验”与“医疗目标先验”两股互相扯皮的力。

**内部语言模型估计与扣除（ILME, Meng et al., 2021）**按贝叶斯法则给出严格修正：先从端到端后验中除以（对数域减去）源域内部语言模型先验 $P_{\mathrm{ILM}}(\mathbf{y})$ 还原出近似纯声学似然，再乘上（对数域加上）目标域外部语言模型 $P_{\mathrm{ELM}}(\mathbf{y})$：

$$
\begin{aligned}
\ln P_{\mathrm{target}}(\mathbf{y} \mid \mathbf{X}) &\propto \underbrace{\ln P_{\mathrm{ASR}}(\mathbf{y} \mid \mathbf{X}) - \lambda_{\mathrm{ilm}} \ln P_{\mathrm{ILM}}(\mathbf{y})}_{\mathrm{approx.\ acoustic\ score}} + \lambda_{\mathrm{ext}} \ln P_{\mathrm{ELM}}(\mathbf{y}) + \beta_{\mathrm{len}}\,|\mathbf{y}|, \\
\ln P_{\mathrm{ILM}}(\mathbf{y}) &\approx \sum_{u=1}^{|\mathbf{y}|} \ln P_{\mathrm{dec}}\!\bigl(y_u \;\big|\; \mathbf{y}_{<u},\; \mathbf{h}_{\mathrm{enc}} = \mathbf{0}\bigr)
\end{aligned} \tag{10-5}
$$

> **符号速译**：$\ln P_{\mathrm{ASR}}(\mathbf{y} \mid \mathbf{X})$ 为端到端 ASR 原始对数分；$\ln P_{\mathrm{ILM}}(\mathbf{y})$ 为把编码器输出强制置零（$\mathbf{h}_{\mathrm{enc}} = \mathbf{0}$，见内核 `codes/kernels/g11_shallow_fusion_ilme.py::estimate_zero_encoder_ilm`）后由预测网络或解码器独自跑出的源域先验对数分；$\lambda_{\mathrm{ilm}} \ge 0$ 为内部先验扣除系数，$\lambda_{\mathrm{ext}} \ge 0$ 为外部语言模型融合系数，$\beta_{\mathrm{len}}$ 为长度调节项。

**1 分钟同音词三档口算例与过扣幻觉警报**。把三个等长（$\beta_{\mathrm{len}} = 0$）候选词摆上台面：`y1` 是源域高频通用同音词，`y2` 是用户真实念出的医疗领域专词，`y3` 是既不符合声学也不通顺的罕见生僻乱码串（其在源域内部语言模型下的对数先验极低，达 `-10.0`）。逐项核对三档权重切换下的精确得分：

| 候选假设 | $\ln P_{\mathrm{ASR}}$ | $\ln P_{\mathrm{ILM}}$ | $\ln P_{\mathrm{ELM}}$ | 档 1：纯浅融合 (`0.0 / 0.5`) | 档 2：适度 ILME (`0.5 / 0.5`) | 档 3：过扣警报 (`1.0 / 0.5`) |
|---|---:|---:|---:|---:|---:|---:|
| **`y1` 高频通用词** | `-1.5` | `-1.0` | `-5.0` | **`-4.0`**（打平） | `-3.5` | `-3.0` |
| **`y2` 目标领域专词** | `-3.5` | `-5.0` | `-1.0` | **`-4.0`**（打平） | **`-1.5`**（**胜出**） | `+1.0` |
| **`y3` 罕见幻觉串** | `-5.0` | `-10.0` | `-4.0` | `-7.0` | `-2.0` | **`+3.0`**（**反超报警**） |

逐档复核这三组极其醒目的数值规律：

- **档 1（纯浅融合 $\lambda_{\mathrm{ilm}} = 0.0,\; \lambda_{\mathrm{ext}} = 0.5$）**：`y1` 得 $-1.5 + 0.5(-5.0) = \mathbf{-4.0}$，`y2` 得 $-3.5 + 0.5(-1.0) = \mathbf{-4.0}$。因为 `y1` 靠源域内部先验白占了 `2.0` 分声学便宜，即使外部语言模型极力力挺 `y2`，二者也只是勉强打平，专词依旧无法稳定胜出！
- **档 2（适度 ILME $\lambda_{\mathrm{ilm}} = 0.5,\; \lambda_{\mathrm{ext}} = 0.5$）**：扣除源域先验后，`y1` 退回 $-1.5 + 0.5 - 2.5 = \mathbf{-3.5}$，而 `y2` 甩掉源域歧视一跃升至 $-3.5 + 2.5 - 0.5 = \mathbf{-1.5}$，净赢 `y1` 整整 `2.0` 分，同时 `y3` 停在 `-2.0` 仍被牢牢压在下面。
- **档 3（过扣灾难 $\lambda_{\mathrm{ilm}} = 1.0,\; \lambda_{\mathrm{ext}} = 0.5$）**：一旦把扣除权重调得大于外部权重（$\lambda_{\mathrm{ilm}} > \lambda_{\mathrm{ext}}$），净先验权重 $\lambda_{\mathrm{ext}} - \lambda_{\mathrm{ilm}} = -0.5 < 0$，方程反过来**重奖内部先验极其荒谬的低概率字符串**！于是声学垫底的幻觉串 `y3` 凭借 $-1.0 \times (-10.0) = +10.0$ 的巨额正奖励，总分飙升至 $-5.0 + 10.0 - 2.0 = \mathbf{+3.0}$，疯狂反超 `y2`（`+1.0`）夺冠！

因此，内核 `codes/kernels/g11_shallow_fusion_ilme.py::check_over_subtraction_alarm` 将 **`lam_ilm > lam_ext`** 设为硬性红线（并在内置医疗同音词演示中同样展示 `lam_ilm=0.8 > lam_ext=0.2` 触发 `OVER_SUBTRACTION_ALARM`），工程调参通常将 $\lambda_{\mathrm{ilm}}$ 严控在 $[0.2, 0.5]$ 且严格满足 $\lambda_{\mathrm{ilm}} \le \lambda_{\mathrm{ext}}$。

![图28 流式部分结果稳定器闪烁抑制与滞后权衡及噪声 ASR 置信度校准可靠性曲线](../figures/fig28_ch05_post_asr_stabilizer.png)

*图 28 左栏展示流式部分结果稳定器（LCP）如何用极小滞后把字幕闪回率从 `24.3%` 压至 `3.0%`，右栏揭示噪声下未校准识别后验严重过自信（`ECE = 0.110`），经温度校准降 `13×` 后方可安全接入下游重打分与智能体工具调用。*

---

<a name="sec-10-4"></a>

## 10.4 `G12` RNN-T 4D Joiner、Pruned RNN-T (`S=5`) 与 TDT 跳步解码

CTC 虽然快，却受制于帧间条件独立假设与 $U \le T$ 的硬长度约束。工业端侧实时流式识别（如手机离线输入法、车机语音、低延迟会议字幕）真正的主力引擎，是把声学编码器与自回归预测网络通过二维 $(t, u)$ 格点有机耦合的**换能器家族（Transducer）**——从经典 **RNN-T**，到解决显存爆炸的 **Pruned RNN-T**，再到跳过稳态空白大幅提速的 **TDT**。

<a name="sec-10-4-1"></a>

### 10.4.1 RNN-T 二维格点前向、流守恒与 4D Joiner 显存灾难

**RNN 换能器（RNN-T，`arXiv:1211.3711`）**由三块积木构成：① **转录网络（Encoder）**把声学特征编成 $\mathbf{h}_t$（$t = 1, \dots, T$）；② **预测网络（Predictor）**类似一个只看历史已吐非空白文字的轻型语言模型，维护状态 $\mathbf{g}_u$（$u = 0, \dots, U$）；③ **联合网络（Joiner）**把任意声学帧 $\mathbf{h}_t$ 与任意文本状态 $\mathbf{g}_u$ 广播相加、过非线性激活后投影到扩充词表（含 `<blank>`），给出格点 $(t, u)$ 上的转移概率分布。

![图 6-SVG-2 一维 CTC 路径折叠、二维 RNN-T 格点流与 TDT 斜弧跳步解码全景对照](../figures/svg/svg_v3_v1_07_ctc_rnnt_tdt_lattice.svg)

*图 6-SVG-2 并排展示一维 CTC 折叠、二维 RNN-T 格点（横走 `<blank>` 消费帧、竖走实字推进文本）与 TDT 斜弧跳步的几何结构与步数差异。*

![图 6-SVG-3 语音识别对齐几何演进细节：1D CTC 空白分隔防塌缩、2D RNN-T 正交单步格点与 TDT 斜向跨帧跳步](../figures/svg/svg_ch04_ctc_rnnt_grid.svg)

*图 6-SVG-3 从具体路径算例拆解三种范式的拓扑演化：左栏对比 `"book"`（有 $\varnothing$ 隔开双写字母）与误塌缩为 `"bok"` 的 1D 序列限制（总步数 $T$）；中栏标出 2D RNN-T 格点仅允许右移空白与上移吐字的正交步进（总步数 $T + U$）；右栏展示 TDT 联合预测时长 $d$ 沿斜弧跨帧跳过静音与长元音，在同格点上把解码步数由 7 步压至 3 步。*

在二维 $(t, u)$ 格点上，从左下角起点 $(1, 0)$ 出发，向右走一步代表吐 `<blank>` 消费当前帧（$t \to t+1$，概率记为 $\varnothing(t, u)$），向上走一步代表吐出下一个目标字 $y_{u+1}$ 但停在当前声学帧（$u \to u+1$，概率记为 $y(t, u)$）。由于允许在单帧内连续竖直吐字，RNN-T 彻底解除了 CTC 的 $U \le T$ 约束。注意与 CTC 的口径细微差别：**RNN-T 的前向变量 $\alpha(t, u)$ 定义为“抵达节点 $(t, u)$、尚未发出本格转移”的总概率**，因此抵达右上角 $(T, U)$ 后必须再乘一次退出空白 $\varnothing(T, U)$ 才算完整结束整句：

$$
\begin{aligned}
\mathbf{z}_{t, u} &= \mathbf{W}_{\mathrm{out}}\,\phi\!\bigl(\mathbf{W}_{\mathrm{enc}}\mathbf{h}_t + \mathbf{W}_{\mathrm{pred}}\mathbf{g}_u + \mathbf{b}\bigr), \qquad
P(k \mid t, u) = \operatorname{Softmax}(\mathbf{z}_{t, u})_k, \\
\alpha(t, u) &= \alpha(t-1, u)\,\varnothing(t-1, u) + \alpha(t, u-1)\,y(t, u-1), \qquad \alpha(1, 0) = 1, \\
P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}) &= \alpha(T, U)\,\varnothing(T, U), \qquad
1 = P_{\mathrm{RNN\text{-}T}} + \underbrace{\sum_{u=0}^{U-1}\alpha(T, u)\,\varnothing(T, u)}_{P_{\mathrm{incomp}}} + \underbrace{\sum_{t=1}^{T}\sum_{u=0}^{U}\alpha(t, u)\,r_{\mathrm{leak}}(t, u)}_{P_{\mathrm{leak}}}
\end{aligned} \tag{10-6}
$$

> **符号速译与 15 秒 $2\times 2$ 棋盘概率流守恒验算**：$\phi$ 为 $\tanh$ 或 ReLU，越界节点 $\alpha$ 为 `0`；末式为内核 `codes/kernels/g12_pruned_rnnt_tdt.py::rnnt_forward_lattice` 严格验证的**格点概率流守恒恒等式**，其中 $P_{\mathrm{incomp}}$ 为末帧未写完目标即经空白退出的概率流，$P_{\mathrm{leak}}$ 为全格点发射非目标错字而离轨泄漏的概率流（$r_{\mathrm{leak}}(t, u) = 1 - \varnothing(t, u) - y(t, u)$，当 $u=U$ 时为 $1 - \varnothing(t, U)$）。
>
> 设 $T=2, U=1$，边概率标于下方棋盘：
>
> ```text
> u=1 ("a") :  (1,1) [α=0.6] ── ∅: 0.5 ──▶ (2,1) [α=0.5] ── 退出∅: 0.8 ──▶ 目标完成 0.40
>                 ▲  (漏 0.5)                 ▲  (漏 0.2)
>               a: 0.6                      a: 0.5
>                 │                           │
> u=0 ("")  :  (1,0) [α=1.0] ── ∅: 0.4 ──▶ (2,0) [α=0.4] ── 未完退出∅: 0.2 ──▶ 0.08
>                    (漏 0.0)                    (漏 0.3)
>                 t=1 (第 1 帧)                t=2 (第 2 帧)
> ```
>
> 逐项核对三股出流：目标完成流 $P_{\mathrm{RNN\text{-}T}} = (0.6\times 0.5 + 0.4\times 0.5)\times 0.8 = 0.5\times 0.8 = \mathbf{0.40}$；未完帧退出流 $P_{\mathrm{incomp}} = \alpha(2,0)\varnothing(2,0) = 0.4\times 0.2 = \mathbf{0.08}$；四格离轨泄漏流 $P_{\mathrm{leak}} = 1.0(0) + 0.6(0.5) + 0.4(0.3) + 0.5(0.2) = 0 + 0.30 + 0.12 + 0.10 = \mathbf{0.52}$。三股相加 $0.40 + 0.08 + 0.52 = \mathbf{1.00}$ 丝毫不差！推理期须设单帧吐字上限（如 `max_symbols_per_step = 5`），防止强噪声下陷入竖直无限吐字循环。

**4D Joiner 显存灾难精确算账（严格二进制 `GiB`）**。RNN-T 在推理期每步只需算当前单格 $(t, u)$，轻巧无比；但到了**训练期**，为了并行算出整张棋盘的损失与梯度，Joiner 必须实例化一个庞大的 **4D Logit 张量**，形状为 `(B, T, U + 1, V)`！让我们用最常见的工业训练配置手算一笔触目惊心的二进制显存账（`1 GiB = 1024^3 = 1,073,741,824 B`，FP32 每元素 `4 B`）：

- **常规英文子词配置**（批尺寸 $B = 32$、编码帧数 $T = 300$、目标标签数 $U = 60$ 即 $U+1 = 61$、子词表 $V = 1{,}024$）：
  - 元素总数 $= 32 \times 300 \times 61 \times 1{,}024 = \mathbf{599{,}654{,}400}$；
  - 仅前向单张 4D Logit 张量就吃掉 $599{,}654{,}400 \times 4 / 1024^3 \approx \mathbf{2.23\ \mathrm{GiB}}$；
  - 计入反向传播必须同步驻留的 Log-Softmax 激活缓存与梯度张量（至少 `3×` 拷贝），单这一层 Joiner 峰值显存就直破 **`> 6.70 GiB`**！
- **扩至中文或多语 5,000 词表配置**（其余同上，仅把 $V$ 提升至 `5,000`）：
  - 前向单张 4D Logit 张量暴涨至 $32 \times 300 \times 61 \times 5{,}000 \times 4 / 1024^3 \approx \mathbf{10.91\ \mathrm{GiB}}$，叠加反向缓存轻松击穿 **`32.7 GiB`**，连大显存计算卡都被一个孤立的线性投影层活活撑爆！

<a name="sec-10-4-2"></a>

### 10.4.2 Pruned RNN-T (`S = 5`)：把 95% 零概率空地剪掉 12.2×

破局的洞察直接写在下方的论文原图 **PF-26** 上。观察一张真实语音的完整 $(t, u)$ 格点后验分布热力图，你会发现一个惊人的稀疏事实：**整张 $300 \times 61$ 的二维棋盘里，超过 `95%` 的格子都是接近绝对零的深紫色废地；真正承载有效路径概率质量的区域，仅仅是紧贴对角线、每一帧宽度不到 `5` 个标签的极细亮带！**

![图 PF-26 Pruned RNN-T 二维 (t, u) 格点对齐后验稀疏分布原图](../figures/papers/tier1/PF-26.png)

*图 PF-26（采编自 Kuang et al. `arXiv:2206.13236` 原论文）：纵轴为目标文本步 $u$，横轴为声学帧 $t$。相比早期扩散状态 `(a)`，收敛后的后验分布 `(b)` 高度坍缩为一条极细的明亮对角带，棋盘绝大多数深紫区域概率趋零，这正是 Pruned RNN-T 仅在每帧宽 $S=5$ 窄带内评估完整 Joiner 的物理依据。*

**Pruned RNN-T**（Kuang et al., `arXiv:2206.13236`，广泛应用于 k2 / icefall 流式系统）顺势设计了一套极其优雅的**两阶段剪枝训练框架**：

1. **轻量先遣侦察（Simple Linear Joiner）**：先用两个极轻量的独立线性投影分别把 $\mathbf{h}_t$ 与 $\mathbf{g}_u$ 投到词表维度，无需非线性隐层、直接按广播加法算出近似 `simple` 格点转移，跑一遍极省显存的 $(t, u)$ 前向–后向得到粗略后验图 $\gamma_{\mathrm{simple}}(t, u) = \alpha_{\mathrm{simple}}(t, u)\,\beta_{\mathrm{simple}}(t, u)$。
2. **锁定单调窄带（$S = 5$）评估完整 Joiner**：对每一帧 $t$，寻找一条单调非降的起始索引 $s_{\mathrm{begin}}[t]$（约束覆盖起点 $(0,0)$、终点 $(T-1, U)$ 且相邻帧区间连通），使得宽度固定为 **`S = 5`** 的窄带 $[s_{\mathrm{begin}}[t],\; s_{\mathrm{begin}}[t] + S - 1]$ 框住最大的粗略后验概率质量；随后**仅在这个 `(B, T, S, V)` 极窄带内实例化完整非线性 Joiner 并计算精确剪枝 RNN-T 损失**：

$$
s_{\mathrm{begin}}[t] = \arg\max_{s \in [0,\; U+1-S]} \sum_{u = s}^{s + S - 1} \gamma_{\mathrm{simple}}(t, u) \quad \text{s.t. } s_{\mathrm{begin}}[t-1] \le s_{\mathrm{begin}}[t], \qquad
\mathcal{L}_{\mathrm{pruned}} = \mathcal{L}_{\mathrm{RNN\text{-}T}}^{(\mathrm{band}\ S)} + \lambda_{\mathrm{sim}}\,\mathcal{L}_{\mathrm{simple}} \tag{10-7}
$$

> **符号速译与 `12.2×` 显存压缩账**：$S$ 为每帧保留的标签窄带宽度（工业默认 `S = 5`）；$\lambda_{\mathrm{sim}}$ 为辅助轻量侦察损失权重（确保侦察分支始终追踪正确对角线，常取 `0.5`）。代回刚才 $U + 1 = 61$ 的配置核算压缩倍率：Joiner 节点数与显存占用直降 $(U + 1) / S = 61 / 5 = \mathbf{12.2\times}$！前向 `2.23 GiB` 瞬间压至 **`0.183 GiB`**，5,000 词表的 `10.91 GiB` 暴降至 **`0.894 GiB`**，训练吞吐提速数倍而最终 WER 与全量 RNN-T 几乎无差。

在实现 Pruned RNN-T 剪枝带时，有一条极易疏忽的拓扑边界约束：**单调窄带必须保证起点连通、终点覆盖且相邻帧区间存在交集**。如果仅凭每帧独立挑选后验最大窗口而不做单调非降修正，相邻两帧 $t-1$ 与 $t$ 的窗口起点一旦跳变超过 $S$，水平 `<blank>` 转移就会撞出窄带边界，导致剪枝格点断裂、合法路径概率归零。内核 `codes/kernels/g12_pruned_rnnt_tdt.py::compute_pruned_rnnt_bounds` 与 `pruned_rnnt_forward` 完整实现了单调修正与窄带前向核验：在 $T=10, U=7, S=5$ 演示矩阵上，它将评估节点数从 `80` 压至 `50`（算力比 `62.5%`），同时保留了绝大部分目标后验质量，可直接运行 `.venv/bin/python codes/kernels/g12_pruned_rnnt_tdt.py` 逐项查验。

<a name="sec-10-4-3"></a>

### 10.4.3 TDT 跳步解码与 `<blank>` 禁 `d = 0` 重归一化防死循环

Pruned RNN-T 治好了训练期显存爆炸，但推理期标准 RNN-T 仍有一块效率顽疾：一段 30 秒语音即使经过 4× 或 8× 入口下采样，仍有数百帧长元音和停顿静音，标准 RNN-T 必须老老实实逐帧调用 Joiner 吐出一长串 `<blank>` 才能挪步。

**Token 与时长联合换能器（TDT, Xu et al., `arXiv:2304.06795`）**为 Joiner 并联拆出两个条件独立的输出头——**符号分布头 $P_{\mathrm{tok}}(v \mid t, u)$** 与 **跨帧时长分布头 $P_{\mathrm{dur}}(d \mid t, u)$**（$d \in \{0, 1, \dots, D_{\max}\}$ 工业常取 $D_{\max} = 4$）。每走一步，模型既决定吐哪个字（或 `<blank>`），又同步预测往右跨过几帧，直接沿斜弧跳过整片稳态元音和静音！

但是 TDT 有一条生死攸关的数学禁令：**当且仅当符号头输出 `<blank>` 时，必须强制屏蔽时长 $d = 0$ 并对剩余 $d \in \{1, \dots, D_{\max}\}$ 重新归一化**！试想若允许吐 `<blank>` 时同时选中 $d = 0$，则下一刻帧指针 $t \leftarrow t + 0$ 纹丝不动、文本指针 $u \leftarrow u + 0$ 也纹丝不动，状态机完全回到同一格 $(t, u)$，贪心解码当场卡死在无限死循环里！而吐非空白实字时允许 $d = 0$（代表同一帧内连续输出多个子词，像标准 RNN-T 一样配合 `max_symbols_per_step` 上限即可）。TDT 联合概率与前向递推写为：

$$
\begin{aligned}
P_{\mathrm{dur}}^{(\varnothing)}(d \mid t, u) &= \frac{\mathbb{I}[d \ge 1]\, w_{\mathrm{dur}}(d \mid t, u)}{\sum_{d'=1}^{D_{\max}} w_{\mathrm{dur}}(d' \mid t, u)}, \qquad
P(v, d \mid t, u) = P_{\mathrm{tok}}(v \mid t, u)\cdot P_{\mathrm{dur}}^{(v)}(d \mid t, u), \\
\alpha_{\mathrm{TDT}}(t, u) &= \sum_{d=1}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u)\,P(\varnothing, d \mid t-d, u) + \sum_{d=0}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u-1)\,P(y_u, d \mid t-d, u-1)
\end{aligned} \tag{10-8}
$$

> **符号速译与 15 秒 `[4, 3, 1]` 口算例（内核 `G12`）**：$w_{\mathrm{dur}}(d \mid t, u) > 0$ 为时长头对跳步 $d \in \{0, \dots, D_{\max}\}$ 的未归一化正权重（如 $\exp(\text{logit}_d)$）；终局设在虚拟边界格 $\alpha_{\mathrm{TDT}}(T + 1, U)$；当 $D_{\max} = 1$、非空白锁死 $d=0$ 且空白锁死 $d=1$ 时精确退化回标准 RNN-T。
>
> 验算 `codes/kernels/g12_pruned_rnnt_tdt.py::tdt_duration_distribution` 的核心口算例：设 $D_{\max} = 2$，当前帧时长头原始权重为 **`[4, 3, 1]`**（对应 $d=0, 1, 2$，总和 `8`）：
>
> - **若本步吐出非空白实字**：保留 $d=0$，归一化概率为 **`[4/8, 3/8, 1/8] = [0.500, 0.375, 0.125]`**，最大概率选 $d = 0$（停在本帧继续吐字）；
> - **若本步吐出 `<blank>`**：立刻强制掩蔽 $d=0$ 使权重变为 `[0, 3, 1]`（余和 `4`），重归一化后精准得到 **`[0, 3/4, 1/4] = [0.00, 0.75, 0.25]`**，最大概率自动切换为 **`d = 1`** 稳步推进时间帧，彻底封死原地死循环！

在 `100` 帧、`16` 词话语上，标准 RNN-T 需评估 `16 + 100 = 116` 次 Joiner，而 $D_{\max} = 4$ 的 TDT 每词斜跳 `4` 帧、静音大步跨过，总步数降至约 `33` 次（砍掉逾 `70%` Joiner 步数，实测离线与批流式推理吞吐提速 **`2×～5×`**）并天然顺带产出词级时间区间。

![图27 流式分块延迟与识别精度权衡及 RNN-T 与 TDT 跳帧解码步数对比](../figures/fig27_ch05_rnnt_streaming_latency.png)

*图 27 左栏展示流式分块编码器在洁净与远场会议上的前瞻延迟–精度权衡曲线；右栏直观量化 TDT ($D_{\max}=4$) 相对标准 RNN-T 大幅削减 Joiner 评估步数的加速红利。*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?embed=1&amp;tab=rnnt" data-sim-title="Sim-04 真核实验室：CTC 路径折叠与 RNN-T / TDT 二维格点动态规划">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-04 真核实验室——CTC 路径折叠与 RNN-T / TDT 二维格点跳步解码
      <span class="sim-embed-sub">按需加载 · 实时切换 CTC 折叠、RNN-T 二维格点流守恒与 TDT 斜弧跳步，同时配合 .venv/bin/python scripts/omni_lab.py toy 04 验伪</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?tab=rnnt" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-10-5"></a>

## 10.5 AED、联合 CTC/AED、CIF 与 `G13` Whisper 30 s 滑窗状态机

帧同步 CTC 和二维格点 RNN-T / TDT 胜在单调抗幻觉与流式极低延迟，但在面对多语种重口音、强背景噪声和复杂指令上下文时，能够通过全局交叉注意力通览整段音频再落笔的**注意力编码-解码器（AED）**与 **Encoder–Projector–LLM** 依然手握强大的语义纠错优势。本节先剖析混合 CTC/AED 与非自回归 CIF 对齐，再借助内核 `G13` 彻底拆解工业界部署最广的长音频滑窗状态机——Whisper 30 秒时间戳与三阀温度回退引擎。

<a name="sec-10-5-1"></a>

### 10.5.1 混合 CTC/AED 联合打分、CIF 连续积分触发与流式分块骨架

纯 AED（如原版 Listen-Attend-Spell 或无保护的 Whisper）最大的工程软肋是**缺乏硬单调时间护栏**：交叉注意力权重可以自由回头张望，一旦遇到 `10 s` 以上长静音底噪或音乐间奏，解码器失去声学锚点后极易退化为纯文本语言模型，疯狂复读训练集高频套话（如“谢谢观看”“字幕制作……”）。

![图25 中文专精 ASR 同口径 CER 对比与长静音幻觉 VAD 门控效应](../figures/fig25_ch05_ctc_vs_aed_wer.png)

*图 25 左栏对比远场会议中文 CER，右栏量化揭示无 VAD 保护的 AED / LLM-ASR 超过 `10 s` 静音后幻觉率飙升至 `50%～80%`，而挂载 VAD 门控或单调帧同步 CTC / RNN-T 可将静音幻觉压至 `< 3%`。*

工业界（Watanabe et al., 2017；WeNet / ESPnet / Paraformer 等框架）用一套极为稳健的**混合 CTC/AED 联合框架**兼得鱼与熊掌：编码器 $\mathbf{H} = \mathrm{Enc}_\phi(\mathbf{X})$ 同时送入一个轻量单调 CTC 头和一个语义解码器 AED 头；训练期用权重 $\lambda \in [0.2, 0.3]$ 加权联合优化，推理期可用 CTC 前缀束先给出单调候选再由 AED 重打分（或在步进搜索中联合打分）：

$$
\mathcal{L}_{\mathrm{hybrid}} = \lambda\,\mathcal{L}_{\mathrm{CTC}}(\mathbf{H}, \mathbf{y}) + (1 - \lambda)\,\mathcal{L}_{\mathrm{AED}}(\mathbf{H}, \mathbf{y}), \qquad
S_{\mathrm{hybrid}}(\mathbf{y} \mid \mathbf{H}) = \lambda\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{H}) + (1 - \lambda)\ln P_{\mathrm{AED}}(\mathbf{y} \mid \mathbf{H}) \tag{10-9}
$$

> **符号速译与 15 秒纠错心算**：$\mathcal{L}_{\mathrm{AED}} = -\sum_{u=1}^{U} \ln P(y_u \mid \mathbf{y}_{<u}, \mathbf{H})$ 为标准自回归交叉熵。设某条复读错句靠交叉注意力反复盯着同一段音频拿到更高的 AED 对数分 `-1.0`（正确句为 `-2.0`），但因缺失单调帧支撑，其 CTC 对数分暴跌至 `-10.0`（正确句为 `-1.0`）；接入 $\lambda = 0.3$ 联合打分后，正确句得 $0.3(-1.0) + 0.7(-2.0) = \mathbf{-1.7}$，大幅压倒复读错句的 $0.3(-10.0) + 0.7(-1.0) = \mathbf{-3.7}$，直接掐灭注意力复读！

除了自回归 AED，面向超低延迟中文并行听写（如 Paraformer 体系），**连续积分触发（CIF, `arXiv:1905.11235`）**走出了一条精巧的单调软对齐非自回归路线：编码器为每一帧预测标量发射权重 $\alpha_t \in (0, 1)$ 往容积 $\beta_{\mathrm{cif}} = 1.0$ 的“水杯”里蓄水；未满杯继续累加帧特征，一旦水位达到或越过 `1.0`，就把当前帧劈成凑满整杯的 $\alpha_{t,1}$ 与结转下一杯的溢出余量 $\alpha_{t,2}$，触发吐出一个聚合后的字级声学向量 $\mathbf{c}_u$ 并行送入解码器：

$$
\text{if } a + \alpha_t \ge \beta_{\mathrm{cif}}:\quad
\alpha_{t,1} = \beta_{\mathrm{cif}} - a, \quad \alpha_{t,2} = \alpha_t - \alpha_{t,1}, \quad
\mathbf{c}_u = \frac{1}{\beta_{\mathrm{cif}}}\bigl(\mathbf{c}_{\mathrm{acc}} + \alpha_{t,1}\mathbf{h}_t\bigr), \quad
a \leftarrow \alpha_{t,2}, \quad \mathbf{c}_{\mathrm{acc}} \leftarrow \alpha_{t,2}\mathbf{h}_t \tag{10-10}
$$

> **符号速译与 15 秒水杯口算**：$a, \mathbf{c}_{\mathrm{acc}}$ 为当前累计水位与特征累加器（初值为 `0`），满足总量守恒 $\tilde{U}\beta_{\mathrm{cif}} + a_{\mathrm{rem}} = \sum_{t=1}^{T}\alpha_t$。将 $\beta_{\mathrm{cif}} = 1.0$ 放大 `10×` 视作满杯 `10`，设 5 帧权重为 `[4, 4, 5, 4, 3]`（总和 `20`）：前两帧蓄至 `8`；第 3 帧倒入 `5` 达 **`13 ≥ 10`**，切出 `2` 凑满触发第 1 字，余量 `3` 滚入次杯；第 4 帧加 `4` 至 `7`、第 5 帧加 `3` 刚好满 `10` 触发第 2 字，整句精准触发 **`2` 字**且零残余。工程上须给 CIF 叠加前端 VAD 门控，防止长静音下每帧微小正偏置累加满杯触发幽灵幻觉字。

在编码器实时流式化改造方面，现代生产引擎普遍将传统双向 Conformer（`arXiv:2005.08100`）替换为 `8×` 降采样的 **FastConformer**（`arXiv:2305.05084`），以极低的卷积与注意力开销支撑每秒 12.5 帧的高吞吐特征提取。

而在分块因果流式推理中，编码器跨块持久化复用卷积环形缓存与注意力状态（如 **Stateful Conformer** `arXiv:2312.17279` 与分块仿真未来上下文的 **CUSIDE** `arXiv:2203.16758`），既能把首字算法延迟锁在单块百毫秒量级，又避免每到来新块时重复计算历史帧。为了在不停说话的实时流中判定何时提交定稿 `[final]`，流式识别器还常在解码循环中嵌入显式**三规则端点检测**——三条条件命中任一条（$\vee$）即刻断句提交：

$$
\mathrm{End}(s_{\mathrm{trail}}, h_{\mathrm{sp}}, d_{\mathrm{utt}}) =
\mathbb{I}\!\bigl[d_{\mathrm{utt}} \ge D_{\mathrm{ep},3}\bigr] \;\vee\;
\mathbb{I}\!\bigl[\neg h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},1}\bigr] \;\vee\;
\mathbb{I}\!\bigl[h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},2}\bigr] \tag{10-11}
$$

> **符号速译与三档阈值分工**：$s_{\mathrm{trail}}$ 为当前连续尾静音时长，$h_{\mathrm{sp}}$ 指示本句是否已吐出至少一个有效实字，$d_{\mathrm{utt}}$ 为单句累计时长。工业典型配置中，规则 1（未出字静音 $D_{\mathrm{ep},1} = 1.80\ \mathrm{s}$）防止误唤醒空等死锁，规则 2（已出字尾静音 $D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$）放过 `0.30 s` 句中换气而迅速提交完整句，规则 3（单句累计 $D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$）防止超长独白撑爆分块缓存。

![图104 Encoder-Adaptor-LLM 语音识别全链路：5 秒张量逐级降采样、三类适配器与热词 ITN 示意](../figures/fig104_concept_llm_asr_pipeline.png)

*图 104 展示 `5 s · 16 kHz`（`80,000` 采样点）语音经 VAD、梅尔谱、声学编码器与投影适配器压至 `63` 步送入大语言模型解码，再挂载辅助 CTC 时间戳与后置 ITN 的完整管线。*

面向多语境纠错的 **Encoder–Projector–LLM** 路线进一步将 `12.5 Hz` 声学序列拼入大模型前缀（早期代表包括 **SLAM-ASR** `arXiv:2402.08846` 与 **Seed-ASR** `arXiv:2407.04675`），直接借大语言模型的世界知识与上下文推理能力修复同音专词与重口音偏差。

近期开源生态一方面沿着流式块级对齐衍生出 **SpeechLLM-XL**（`arXiv:2410.03752`）与 **NIM4-ASR**（`arXiv:2604.18105`），将大模型的长程语义纠错引入百毫秒级实时流式识别；另一方面在多语种与中文方言底座上收敛至 Qwen3-ASR 与 FireRedASR2S（详见表 6-2）。

至于识别框之后的生产级文本卫生与多说话人工程防线——包括免重训前缀树热词偏置（**TCPGen** `arXiv:2109.00627`）、静默注意力探针与幻觉空间正交投影（`arXiv:2609.04561`），以及区分“三五个人”与日期数字的语义感知 `DF-ASR ITN` 与临床逐字转写（详见文末延伸阅读）——将在后续后处理文本层与多说话人专章展开。

![图 6-ARCH-1：四代语音识别架构全景对照（Whisper / Parakeet-TDT / Granite TurboCTC / Qwen3-ASR）](../figures/svg/svg_arch_ch04_whisper_parakeet_qwen3asr.svg)

*图 6-ARCH-1 拆解四代主流开源 ASR 旗舰的数据流、帧率压缩与单调防幻觉机制：从 30 秒整块自回归听写，演进到跳帧换能器、单遍并行极速 CTC 与 12.5 Hz LLM-ASR 联合强制对齐。*

<a name="sec-10-5-2"></a>

### 10.5.2 `G13` Whisper 30 s 滑窗时间戳、Seek 状态机与三阀温度回退

**Whisper**（`arXiv:2212.04356`）把音频编码器输入硬固定为 **`30 s` 梅尔窗**（`100 Hz` 梅尔帧共 `N_FRAMES = 3,000` 帧，经 2 层 Conv1D 压成 `1,500` 步），并在词表里嵌入每 `0.02 s`（即 `2` 个梅尔帧）一格的离散时间戳特殊令牌 `<|0.00|>` 至 `<|30.00|>`。一段短于 30 秒的音频补零直出即可；但当面对几十分钟会议或播客录音时，如何靠 30 秒滑窗无缝拼接、既不在窗边界把半句话拦腰截断，又挡住贪心复读循环与死循环？这套工业级护栏正是内核 **`codes/kernels/g13_whisper_seek_window.py`** 建模的 **Seek 状态机 + 三阀温度回退引擎**。

**第一道护栏：三阀质量门控与温度阶梯回退**。对每个 30 秒窗口，解码器默认从贪心温度 $T_{\mathrm{dec}} = 0.0$ 起步，按递增温度表 $(0.0,\; 0.2,\; 0.4,\; 0.6,\; 0.8,\; 1.0)$ 逐级试探，每产出一份窗口译文就立刻送入三道硬阈值质量门阀体检：

$$
\begin{aligned}
\mathrm{CR}(\text{text}) &= \frac{\operatorname{len}(\text{UTF-8}(\text{text}))}{\operatorname{len}(\text{zlib}(\text{UTF-8}(\text{text})))} > 2.4, \qquad
\mathrm{avg\_lp} = \frac{1}{L}\sum_{u=1}^{L} \ln P(y_u \mid \mathbf{y}_{<u}, \mathbf{H}) < -1.0, \qquad
p_{\mathrm{no\_speech}} > 0.6, \\
\text{Action} &= \begin{cases}
\text{skip-silence}, & p_{\mathrm{no\_speech}} > 0.6 \;\land\; \mathrm{avg\_lp} < -1.0, \\
\text{fallback-temp}, & \mathrm{CR} > 2.4 \;\lor\; \mathrm{avg\_lp} < -1.0, \\
\text{accept}, & \text{otherwise}
\end{cases}
\end{aligned} \tag{10-12}
$$

> **符号速译**：$\mathrm{CR}$ 为基于 `zlib` 无损压缩的文本压缩比（正常自然语言信息熵高，`CR` 通常在 `1.0～1.8` 之间；一旦解码器陷入复读循环，大量重复字节被 `zlib` 压扁，`CR` 瞬间飙破 `2.4`）；$\mathrm{avg\_lp}$ 为窗口平均对数概率（跌破 `-1.0` 意味着平均每字置信度低于 $e^{-1} \approx 36.8\%$）；$p_{\mathrm{no\_speech}}$ 为解码器首步对 `<|nospeech|>` 令牌的预测概率。

**第二道护栏：三类典型工程现场精确口算（与内核 `G13` 逐位一致）**。把长音频滑窗推进里最容易出线上事故的三类现场逐一拆开算清：

1. **现场 A（42 s 录音半句重对齐，`seek = 2650`）**：设一段录音总长 `42.0 s`（共 `4,200` 帧）。第 1 窗从 `seek = 0`（覆盖 `0.00–30.00 s`）解出若干完整闭合句（起止双时间戳，最后闭合在 `26.50 s`），紧接着模型吐出一个未闭合的尾部单时间戳 `<|26.50|>` 和半截被 30 秒硬边界拦腰斩断的残句。如果傻傻地按整窗步长推进 `seek += 3000`，`26.50–30.00 s` 这一半句话就会支离破碎且丢失上下文！Seek 状态机精准识别出这个尾部单时间戳 `26.50 s`，换算帧偏移 `26.50 × 100 = 2650`，将指针仅推进至 **`seek = 2650`**，丢弃窗尾残句，让第 2 窗从 `26.50 s` 干净重新听写剩余 `15.50 s`（`2650 → 4200`），两窗衔接天衣无缝。
2. **现场 B（12 遍复读触发 `CR` 升温 + 切断 `condition_on_previous_text`）**：设某窗在贪心温度 $T_{\mathrm{dec}} = 0.0$ 下陷入复读幻觉，把同一句套话连续输出 **12 遍**。例如一段 `240` 字节 12 遍复读文本经 `zlib` 压成 `40` 字节时 **`CR = 6.0 > 2.4`**；在内核 `g13_whisper_seek_window.py` 的英文 12 遍 `"Thank you for watching. "` 演示串上实测更飙至 **`CR = 7.78`**。门阀 1 立即拦截并沿温度表依次升温重试（`0.0 → 0.2 → 0.4 → 0.6`），借适度采样随机性跳出贪心复读环。更重要的是**防上下文投毒机制**：只要窗口回退温度达到或超过 `0.5`（或由 `CR > 2.4` 触发过恢复），状态机必须把下一窗的 **`condition_on_previous_text` 强制置为 `False`**——因为高温度采样产出或复读残留极易包含病句，如果顺手送入下一窗当作历史提示，整条 1 小时录音的后半段都会被传染成连环幻觉！
3. **现场 C（无闭合段与 `<|0.00|>` 强推，根绝 $\Delta\mathrm{seek} = 0$ 死循环）**：极端背景噪音下，窗口可能输出一堆无时间戳纯文本，或只吐出一个孤立的 `<|0.00|>` 且没有任何闭合时间段。此时按尾部时间戳算出的步进量 $\Delta\mathrm{seek} = 0$，如果不加守卫，`while seek < total_frames` 主循环将永远卡死在 `seek = 0` 耗尽服务器 GPU！因此状态机强制检查：凡无闭合段或计算得 $\Delta\mathrm{seek} \le 0$，一律触发**防死锁强推**，执行 $\Delta\mathrm{seek} = \min(3000,\; N_{\mathrm{total}} - \mathrm{seek})$ 整窗强行跨过该损坏窗，确保 `delta_seek > 0` 恒成立。若还需精确到每个词的毫秒级边界，则在转写后接上 **WhisperX**（`arXiv:2303.00747`）或 `Qwen3-ForcedAligner`（`arXiv:2601.21337`）做二次强制对齐。

下表汇总内核 `codes/kernels/g13_whisper_seek_window.py::run_demo` 对上述三个现场的实测状态流转结果，可直接作为线上长音频解码器验收基线：

| 压测现场 | `seek_before` → `seek_after` | $\Delta\mathrm{seek}$（帧） | 最终温度 $T_{\mathrm{dec}}$ | 下一窗续写开关 | 触发机制与保护目标 |
|---|---|---:|---:|---|---|
| **现场 A · 42 s 窗 1** | `0` → **`2650`** | `2,650` | `0.0` | `True`（保持） | 按尾部单时间戳 `<\|26.50\|>` 回退重解半句 |
| **现场 A · 42 s 窗 2** | `2650` → `4200` | `1,550` | `0.0` | `True`（收尾） | 完整覆盖剩余 `15.50 s` 无断词结束 |
| **现场 B · 12 遍复读** | 温度 4 次尝试 | 视闭合段 | **`0.6`**（回退） | **`False`（切断）** | `CR = 7.78 > 2.4` 触发升温并阻断上下文投毒 |
| **现场 C · 无闭合段** | `0` → **`3000`** | **`3,000`**（强推） | 视门阀 | 视门阀 | 拦截 `<\|0.00\|>` 导致的 $\Delta\mathrm{seek}=0$ 死循环 |

<a name="sec-10-5-3"></a>

### 10.5.3 四大识别范式与现役开源 ASR 支柱锁口径对照

将本章涵盖的四大端到端识别引擎核心特性与现役代表开源支柱按**严格同硬件同测试集口径**（不混排 H200 9-Set 与 Legacy A100 8-Set）归纳如下，便于系统选型直查：

**表 6-1：四大端到端 ASR 识别范式机制与选型边界对比**

| 识别范式 | 时间对齐方式 | 长度限制与内置语言模型 | 静音幻觉风险 | 典型吞吐与延迟定位 |
|---|---|---|---|---|
| **CTC**（`G09–G10`） | 一维帧同步单调折叠 | 须 $T \ge U + R$；帧间条件独立 | 极低（`< 3%`） | 单遍并行极速批转写与辅助对齐头 |
| **RNN-T**（`G12`） | 二维 $(t, u)$ 单调格点 | 解除长度限制；内置预测网络 | 极低（须限单帧吐字） | 端侧超低延迟逐帧流式识别 |
| **TDT**（`G12`） | 二维格点 + 跨帧跳步 $d$ | 解除长度限制；Joiner 减步 `2–5×` | 极低（空白禁 `d=0`） | 高吞吐流式与离线转写（自带词时间戳） |
| **AED / LLM-ASR**（`G13`） | 全局交叉注意力 / 模态拼接 | 无硬单调约束；最强语境纠错 | 高（长静音须 VAD + 三阀） | 多语多方言高精度与指令跟随听写 |

**表 6-2：现役开源 ASR 核心支柱锁口径对照表（每项注明独立评测集与硬件）**

| 开源支柱（参数与出处） | 架构引擎路线 | 锁口径 WER / CER（% $\downarrow$） | 吞吐 $\mathrm{RTFx}$ | 开源许可与典型定位 |
|---|---|---|---|---|
| **Cohere Transcribe 2**（2B，`2612.19230`） | FastConformer + 轻 AED | H200 9-Set: **4.97**（7 集 `4.39`） | $8{,}718\times$（H200） | Apache-2.0；14 语高精度支柱 |
| **Qwen3-ASR-1.7B**（`2601.21337`） | AuT 12.5 Hz + LLM | H200 9-Set: **6.15**（Dec 7 公开集 `5.75`；Mid-2026 7-Set `5.59`） | $836\times$（H200） | Apache-2.0；30 语 + 22 方言上下文纠错 |
| **Granite 5.0 TurboCTC**（470M，`2609.20104`） | 金字塔 Conformer + CTC | H200 9-Set EN-v1: `7.41` | **$21{,}435\times$**（H200） | Apache-2.0；单遍非自回归极速标杆 |
| **Parakeet-TDT-0.6B v3**（`2509.14128`） | FastConformer + TDT | H200 9-Set: `6.95`（7 公开集 `6.38`；Legacy A100 8-Set `6.32`） | $14{,}320\times$（H200） | CC-BY-4.0；25 欧语跳帧流式标杆 |
| **FireRedASR2S**（`2603.10420`） | 编码器 + LLM + VAD/Punc | 中文 4 集均 CER: **2.89** | — | Apache-2.0；中文普通话与 19 方言全栈 |
| **Whisper-large-v3**（1.55B，`2212.04356`） | 30 s 固定窗 AED | Legacy A100 8-Set: `7.44`（H200 9-Set `8.24`） | **`145.5×`**（A100） | MIT；99 语开源多语转写基准 |
| **SenseVoice**（`2407.04051`） | 非自回归 SAN-M + CTC | 50+ 语多任务（ASR/情感/事件） | `~70 ms / 10 s`（单句毫秒级） | 代码 **MIT**（权重 FunASR 协议）；极速多任务理解基线 |

![图26 开源 ASR Legacy 8-Set 精度排名与精度-吞吐帕累托前沿对比](../figures/fig26_ch05_open_asr_frontier.png)

*图 26（Legacy 8-Set A100 口径，右栏右上更优）对照了精度–吞吐帕累托前沿，并在左上灰框中将 H200 9-Set 新一代支柱独立隔离，直观落实跨测试集不混排铁律。*

---

<a name="sec-10-6"></a>

## 10.6 失效边界总表、配套练习题干与延伸阅读

<a name="sec-10-6-1"></a>

### 10.6.1 全章核心机制失效边界总表

| 机制模块（内核） | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|
| **CTC 最小帧与尖峰（`G09`）** | 若声学帧数 $T < U + R$（含相邻同字所需空白），合法路径为空损失发散；单帧尖峰偏离真实词起止边界 | 控制入口降采样倍率满足 $T \gg U + R$；精确词边界改接 ForcedAligner |
| **CTC 贪心解码（`G10`）** | 2 帧 `[0.50, 0.40, 0.10]` 矩阵上贪心输出空串（`0.25`），漏掉合并边缘 `0.56` 的 `"a"` | 启用双轨 `(p_blank, p_non_blank)` 前缀束搜索，外部 LM 仅用于剪枝排序 |
| **浅融合与 ILME（`G11`）** | 纯浅融合在源域先验拖累下与专词打平（`-4.0`）；过扣 $\lambda_{\mathrm{ilm}} > \lambda_{\mathrm{ext}}$ 令罕见幻觉串 `+3.0` 反超 | 严格锁定 $\lambda_{\mathrm{ilm}} \le \lambda_{\mathrm{ext}}$ 并启用 `OVER_SUBTRACTION_ALARM` 守卫 |
| **4D RNN-T 与 TDT（`G12`）** | 5,000 词表全量 4D Joiner 前向吃掉 `10.91 GiB` 显存；TDT 吐 `<blank>` 未屏蔽 $d=0$ 当场陷入死循环 | 训练启用 Pruned RNN-T（`S=5` 降 `12.2×`）；TDT 对空白严格置零 $d=0$ 重归一 |
| **Whisper 30 s 滑窗（`G13`）** | 盲推 `3,000` 帧拦腰截断半句；无闭合段致 $\Delta\mathrm{seek} = 0$ 死循环；高热回退不断上文导致连环投毒 | 按未闭合单时间戳回退 `seek`、无闭合段强推整窗、升温 $\ge 0.5$ 或 `CR>2.4` 切断续写 |
| **无保护 AED / CIF** | 连续 `> 10 s` 静音底噪下 AED 幻觉率冲破 `50%～80%`；CIF 微小正偏置长静音累加触发幽灵字 | 前端必挂神经 VAD 门控，配混合 CTC/AED（$\lambda = 0.3$）与三规则端点 |

> **接力棒 → [第 7 章 · 主流语音识别架构剖析与前沿演进](11_flagship-asr-architectures.md)**：到这里，我们已经打通了流式语音识别的五大核心数学内核——从一维 CTC 折叠与双轨前缀束、ILME 贝叶斯先验扣除，到 Pruned RNN-T / TDT 二维格点加速与 Whisper 30 秒防死循环状态机。掌握通用算法之后，下一个现实问题是：开源社区的旗舰系统如何把这些核心组件装配成真实可用的生产权重？下一章将从核心算法进入真实旗舰架构与配置解剖，沿 AED、流式换能器、非自回归并行与 LLM-ASR 四大路线，逐层拆解 Whisper、Parakeet-TDT、SenseVoice、Granite-5.0-TurboCTC、FireRedASR2S、Qwen3-ASR 与 Voxtral-Realtime 的下采样步幅、训练配方与真实 `config.json` 字段；至于上线后必经的热词偏置、词级强制对齐、文本卫生与语音同声传译，以及多说话人日志与目标说话人提取，将在后续第 8～9 章依次展开。

<a name="sec-10-6-2"></a>

### 10.6.2 配套动手练习题干（E06-01 ～ E06-06）

1. <a id="q-e06-01"></a>**`[E06-01 · ★ 基础手算]` CTC 折叠、最小帧数与 3 帧解析梯度复算（`G09`）**：判断目标序列 `"letter"` 所需的最小 CTC 帧数 $T_{\min}$；随后修改 `codes/kernels/g09_ctc_forward_backward.py` 的输入使 $T = 3$ 帧对 `{"<blank>", "a"}` 的概率分别为 `[0.6, 0.4]`，手工列出全部 6 条合法路径计算总概率 $Z$、中间帧后验 $\gamma_1(\mathrm{a})$ 与解析梯度 $\partial \mathcal{L}_{\mathrm{CTC}} / \partial z_{1, \mathrm{a}}$，并用内核程序交叉核验误差 `< 1e-12`。
2. <a id="q-e06-02"></a>**`[E06-02 · ★ 基础验证]` 双轨 CTC 前缀束搜索与错误叠加 LM 诊断（`G10`）**：在 `codes/kernels/g10_ctc_prefix_beam.py` 上手动追踪 3 帧输入下 `"a"` 与 `"aa"` 两条前缀的 `(p_blank, p_non_blank)` 演化；再做一个对照破坏实验——把外部 LM 分数错误写进声学递推态而非仅用于剪枝排序，观察并解释长句场景下短前缀与长前缀的得分畸变。
3. <a id="q-e06-03"></a>**`[E06-03 · ★★ 进阶推导]` ILME 贝叶斯边界与临界过扣点求解（`G11`）**：沿用 §10.3.2 表中的 `y1 / y2 / y3` 数值，固定 $\lambda_{\mathrm{ext}} = 0.5$，解析求解使目标专词 `y2` 严格胜过高频词 `y1` 的最小 $\lambda_{\mathrm{ilm}}$，以及使幻觉串 `y3` 恰好反超 `y2` 的临界过扣阈值 $\lambda_{\mathrm{ilm}}^*$，并调用 `codes/kernels/g11_shallow_fusion_ilme.py::rescore_hypotheses` 验证安全窗口区间。
4. <a id="q-e06-04"></a>**`[E06-04 · ★★ 进阶算账]` RNN-T 4D 显存核算、Pruned 窄带连通与 TDT 重归一（`G12`）**：计算配置 $B = 64, T = 400, U = 80, V = 4{,}096$ 在 BF16（`2 B`）下全量 4D Joiner 前向显存（严格用 `GiB`）与 Pruned `S = 5` 的压缩倍率；随后给定 TDT 时长头权重 `[5, 2, 2, 1]`（$D_{\max} = 3$），计算非空白与 `<blank>` 下的精确跳步分布，并运行 `codes/kernels/g12_pruned_rnnt_tdt.py` 验证流守恒误差 `< 1e-12`。
5. <a id="q-e06-05"></a>**`[E06-05 · ★★ 进阶验证]` Whisper 30 s 滑窗 Seek 状态机三现场压测（`G13`）**：调用 `codes/kernels/g13_whisper_seek_window.py::run_longform_seek_simulation` 构造一段 `75 s` 模拟录音，在第 1 窗（`0–30 s`）注入 `<|24.80|>` 截断半句、在第 2 窗注入 10 遍复读文本触发 `CR > 2.4` 温度回退、在第 3 窗注入无闭合段全噪声窗口，记录每窗 `seek_before / seek_after / selected_temperature / condition_after` 并验证全程无 $\Delta\mathrm{seek} = 0$ 死锁。
6. <a id="q-e06-06"></a>**`[E06-06 · ★★★ 系统设计]` 实时字幕与离线高精双模 ASR 引擎选型**：某跨国在线教育平台同时要求“课堂实时字幕首字 `< 300 ms`、长静音零幻觉”与“课后 1 小时中英混讲高精度逐字回顾（附词级时间戳）”。请结合本章五大算法内核与表 6-1、表 6-2，分别给出实时路与离线路的架构、解码器、防幻觉门控与评测验收口径。

## 延伸阅读与核心文献

1. **混合 ASR 与 CTC 基础**：Mohri, M. et al. (2008), *Speech Recognition with Weighted Finite-State Transducers* (Springer Handbook); Graves, A. et al. (2006), *Connectionist Temporal Classification* (ICML 2006); Hannun, A. et al. (2014), *First-Pass Large Vocabulary Continuous Speech Recognition using Bi-Directional Recurrent DNNs* (CTC Prefix Beam Search)。
2. **外部 LM 融合、ILME 与热词偏置**：Meng, Z. et al. (2021), *Internal Language Model Estimation for Domain-Adaptive End-to-End Speech Recognition* (SLT 2021); Sun, G. et al. (2021), *TCPGen* ([arXiv:2109.00627](https://arxiv.org/abs/2109.00627))。
3. **RNN-T、Pruned RNN-T 与 TDT**：Graves, A. (2012), *Sequence Transduction with Recurrent Neural Networks* ([arXiv:1211.3711](https://arxiv.org/abs/1211.3711)); Kuang, F. et al. (2022), *Pruned RNN-T for fast, memory-efficient ASR training* ([arXiv:2206.13236](https://arxiv.org/abs/2206.13236)); Xu, H. et al. (2023), *TDT* ([arXiv:2304.06795](https://arxiv.org/abs/2304.06795))。
4. **混合 CTC/AED、CIF 与流式分块编码**：Watanabe, S. et al. (2017), *Hybrid CTC/Attention Architecture for End-to-End Speech Recognition* (IEEE JSTSP); Dong, L. & Xu, B. (2020), *CIF* ([arXiv:1905.11235](https://arxiv.org/abs/1905.11235)); Gulati, A. et al. (2020), *Conformer* ([arXiv:2005.08100](https://arxiv.org/abs/2005.08100)); Rekesh, D. et al. (2023), *FastConformer* ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); *Stateful Conformer* ([arXiv:2312.17279](https://arxiv.org/abs/2312.17279)); *CUSIDE* ([arXiv:2203.16758](https://arxiv.org/abs/2203.16758)); *SpeechLLM-XL* ([arXiv:2410.03752](https://arxiv.org/abs/2410.03752)); *NIM4-ASR* ([arXiv:2604.18105](https://arxiv.org/abs/2604.18105))。
5. **Whisper、幻觉治理与现役开源 ASR 支柱**：Radford, A. et al. (2022), *Whisper* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); Bain, M. et al. (2023), *WhisperX* ([arXiv:2303.00747](https://arxiv.org/abs/2303.00747)); *Careless Whisper* ([arXiv:2402.08021](https://arxiv.org/abs/2402.08021)); *Calm-Whisper* ([arXiv:2505.12969](https://arxiv.org/abs/2505.12969)); *Hallucination Space Projection* ([arXiv:2609.04561](https://arxiv.org/abs/2609.04561)); *DF-ASR ITN* ([arXiv:2609.02901](https://arxiv.org/abs/2609.02901)); *CrisperWhisper* ([arXiv:2408.16589](https://arxiv.org/abs/2408.16589)); *SLAM-ASR* ([arXiv:2402.08846](https://arxiv.org/abs/2402.08846)); *Seed-ASR* ([arXiv:2407.04675](https://arxiv.org/abs/2407.04675)); *FunAudioLLM / SenseVoice* ([arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); *Parakeet-TDT v3* ([arXiv:2509.14128](https://arxiv.org/abs/2509.14128)); *Qwen3-ASR* ([arXiv:2601.21337](https://arxiv.org/abs/2601.21337)); *FireRedASR2S* ([arXiv:2603.10420](https://arxiv.org/abs/2603.10420)); *Granite 5.0 TurboCTC* ([arXiv:2609.20104](https://arxiv.org/abs/2609.20104)); *Cohere Transcribe 2* ([arXiv:2612.19230](https://arxiv.org/abs/2612.19230))。
