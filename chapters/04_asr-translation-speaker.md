# 第 4 章 · 语音识别、后处理文本层、同声传译与说话人智能

🌐 **简体中文** ｜ [English](../chapters_en/04_asr-translation-speaker.md)

想象一场跨国线上会议：空调低鸣叠加着三人抢话，说话人随口夹杂着中英文专有名词与数字，屏幕上的实时字幕既不能在静默时凭空编出“谢谢观看”，也不能刚上屏就反复闪回重写，更不能把“三五个人”错写成“35 个人”。

前两章已备齐信号变换、注意力与听觉前端底座，[第 3 章](03_neural-codecs-tokenizers.md)给出了面向音频的离散编解码表示；本章正式迈入“单流怎么听”，按真实信号流依次打通四道工程关卡：`§4.1 听清字`（四大识别范式）→ `§4.2 稳流式`（端点、热词、去幻觉与后 ASR 文本层）→ `§4.3 边听边译`（同声传译与等时配音）→ `§4.4 分清谁在说`（声纹验证、多说话人日志与重叠转写）。解决好“把连续声波稳定听写为结构化文本”后，[第 5 章](05_tts-speech-generation.md)将转向互逆的“单流怎么说”，并在[第 6 章](06_multistream-omni-architectures.md)汇合为统一多流全模态大脑。

> **前置与双轨阅读指引**：本章属于 **关卡 2b（Gate 2b）**，承接[第 0～2 章](02_acoustic-frontends-ssl.md)信号、注意力与听觉前端基础（[第 3 章](03_neural-codecs-tokenizers.md)离散编解码器对 §4.1–§4.2 可选）。首遍主干（Track A 直通第 5 章）优先精读 **§4.1.1–§4.1.4** 与 **§4.2.2 / §4.2.4 / §4.2.5**；标有 `[★★]` 的 §4.2.1 / §4.2.3、§4.3 与 §4.4 可按需二遍进阶。零 GPU 算法核冻结路径为 [`ctc_rnnt_beam.py`](../codes/chapters/ch05/core/ctc_rnnt_beam.py) 与 [`s2st_waitk_diarize.py`](../codes/chapters/ch05/core/s2st_waitk_diarize.py)，统一通过 `.venv/bin/python scripts/omni_lab.py run E04-02 --trace` 调用（底层入口 [`chapter05_experiments.py`](../codes/chapters/ch05/chapter05_experiments.py) 原生接受 `E04-01..E04-20`）；完整开源谱系见 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) 与课程站 [`ecosystem.html`](../site/ecosystem.html)，并可联动 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html) 与 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html)。

### 本章核心符号与内容速查

| 章节主线 | 核心公式 | 配图与模拟器 | 核心练习 |
|---|---|---|---|
| **§4.1 识别范式**：CTC 前后向、RNN-T/TDT 格点、AED 与 LLM-ASR（[§4.1](#sec-4-1)） | 式 (4-1) ～ 式 (4-5) | 图 144、图 4-SVG-1、图 4-SVG-2、Sim-04、图 25、图 104、图 26 | [`E04-02`](#e04-02)、[`E04-04`](#e04-04)、[`E04-05`](#e04-05)（全套 `01..05`） |
| **§4.2 流式与文本层**：CIF/端点、TCPGen、幻觉投影、LCP 与语码转换（[§4.2](#sec-4-2)） | 式 (4-6) ～ 式 (4-10) | 图 27、图 28、图 105、图 80b | `E04-06..11`、`E04-19..20` |
| **§4.3 同声传译**：Wait-$k$/LAAL、AlignAtt/EMMA 与等时配音（[§4.3](#sec-4-3)） | 式 (4-11) ～ 式 (4-12) | 图 29 | `E04-12..14` |
| **§4.4 说话人智能**：AAM-Softmax、四代日志、PIT/SOT 与 DER/tcpWER（[§4.4](#sec-4-4)） | 式 (4-13) ～ 式 (4-15) | 图 106 | [`E04-15`](#e04-15)、[`E04-17`](#e04-17)（全套 `15..18`） |

> **最小操作指标盒 #2（按需速查，详表与陷阱见[第 15 章](15_evaluation-benchmarks-selection.md)）**
>
> - **词/字错误率（§4.1–4.2）**：$\mathrm{WER} = (N_S + N_D + N_I)/N\ (\downarrow)$、$\mathrm{CER}\ (\downarrow)$，分别计替换、删除、插入数除以参考长度 $N$（与第 3 章判别器 $\mathcal{D}_\phi$ 区分）。跨模型对比须锁定统一的大小写、标点与填充词归一化脚本。
> - **翻译质量与同传滞后（§4.3）**：$\mathrm{BLEU}\ (\uparrow)$、$\mathrm{ASR\text{-}BLEU}\ (\uparrow)$ 与无中转语义分 `BLASER 2.0` 衡量译文忠实度；$\mathrm{AL}/\mathrm{LAAL}\ (\downarrow)$ 度量相对匀速参考的滞后。
> - **声纹与多说话人日志（§4.4）**：$\mathrm{EER}\ (\downarrow)$ 与 $\mathrm{minDCF}\ (\downarrow)$ 评估声纹核身；$\mathrm{DER} = (D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}})/D_{\mathrm{ref}}\ (\downarrow)$ 拆解漏检、虚警与混淆时长；$\mathrm{cpWER}\ (\downarrow)$ 与时间容差版 $\mathrm{tcpWER}\ (\downarrow)$ 评估多人会议转写。

---

<a name="sec-4-1"></a>

## 4.1 语音识别范式演进：CTC、RNN-T 格点、AED 与 LLM-ASR

自动语音识别（ASR）将长度为 $T$ 的声学特征序列 $\mathbf{X} = (\mathbf{x}_1, \dots, \mathbf{x}_T)$ 映射为长度为 $U$ 的文本 token 序列 $\mathbf{y} = (y_1, \dots, y_U)$，其中每个符号来自词表 $\mathcal{V}$（汉字、字母或 BPE 子词）。工业界按“是否强制时间单调”与“内部语言建模强弱”分化出四大范式：帧同步单调的 **CTC**、二维格点单调的 **RNN-T / TDT**、全局注意力的 **AED**，以及接轨大语言模型的 **Encoder–Projector–LLM**。

<a name="sec-4-1-1"></a>

### 4.1.1 CTC 空白折叠、完整前向–后向递推与前缀束搜索

为什么语音识别不能像图像分类那样“每一帧预测一个字”？举一个日常例子：一段 1 秒的录音切成 `50` 帧声学特征，说话人可能只念了 `"cat"` 三个字母。问题在于，训练数据只有“录音 + 文本 `"cat"`”，**没有任何人逐帧标出 `'c'` 占第 1～14 帧、`'a'` 占第 15～36 帧、`'t'` 占第 37～50 帧**。如果靠暴力枚举把 `50` 帧切给 `3` 个字，光是合法切分就有上千种；换成长句时切分组合更是天文数字。

**连接主义时序分类（CTC）**用一个巧妙办法化解了边界缺失问题：它在词表 $\mathcal{V}$ 里增设一个专用空白符 $\varnothing$（图中记作 `"_"`），让模型在每一帧独立输出 $\mathcal{V} \cup \{\varnothing\}$ 的概率分布，再规定一个确定性折叠算子 $\mathcal{B}$ 把长度 $T$ 的帧路径规约为最终文本。训练时不必猜“哪一条边界是唯一真值”，而是**把所有折叠后能拼出目标文本的合法帧路径概率全部加起来**，借助动态规划（DP）在 $O(TU)$ 步内一次算完并反向求导。

![图144 CTC 空白符折叠法则与 5 帧格点路径追踪（"book" vs. "bok"）](../figures/fig144_concept_ctc_trellis_collapse.png)

**三问读懂图 144**：① **空白符 $\varnothing$ 的真正职责是什么？** 它不是普通静音，而是区分“单个元音拖长音”与“真实双写重复字母”的强制分隔符；② **折叠顺序为何不可颠倒？** 必须**先合并相邻重复字符、再删除空白 $\varnothing$**——绿色路径 `["b","o","∅","o","k"]` 保留中间 `∅` 精准还原 `"book"`，若先删 `∅` 再去重则会撞毁为 `"bok"`；③ **红色路径为何出错？** 路径 `["b","o","o","k"]` 缺少空白分隔，两个 `"o"` 相邻直接合并成单个 `"o"`。

![图 4-SVG-1 CTC 扩展序列跳格合法与禁止规则示意](../figures/svg/svg_ch04_ctc_trellis_rules.svg)

**三问读懂图 4-SVG-1**：① **扩展轨为什么有 $S=2U+1$ 格？** 它把目标句的每个字前后与字间都插进一个空白停靠站，构成 `∅, y1, ∅, ..., yU, ∅`，让任何拖音、静音和双写字都有合法落脚点；② **为什么图中有的斜跳标绿色实箭（`G1`/`G4`）、有的打红叉？** 普通不同字母（如 `'b'` 到 `'o'`）可以跨过中间空白直接跳两格，但遇到相邻相同字母（如 `"book"` 的两个 `'o'`）或目标格本身是空白时，跳两格会被红叉禁止；③ **首尾边界为何各占两格？** 第 1 帧只能停在开头空白或首字（$s=1$ 或 $2$），最后一帧也必须把停在末字（$S-1$）与停在尾空白（$S$）两条合法结局汇合相加。

为了把 CTC 动态规划彻底拆透，下面按**四个递进步骤**逐一推演（前 3 步先用直觉更强的普通线性概率记法，第 4 步再切回计算机实际运行的对数域总式）：

**第 1 步：构造 $S = 2U + 1$ 扩展轨与起止规则**。给定长度 $T$ 的编码器特征 $\mathbf{H} = (\mathbf{h}_1, \dots, \mathbf{h}_T)$ 与长度 $U$ 的目标序列 $\mathbf{y} = (y_1,\dots,y_U)$，在首、尾及每两个字之间各插入一个空白符 $\varnothing$，得到长度 $S = 2U + 1$ 的扩展轨（全书采用 `N1` 的 1-based 时间 $t \in \{1,\dots,T\}$ 与状态 $s \in \{1,\dots,S\}$）：

```text
状态编号 s :   1     2     3     4     5    ...   2U    2U+1
扩展序列 y': [ ∅ ] [ y1 ] [ ∅ ] [ y2 ] [ ∅ ] ... [ yU ] [ ∅ ]
               ↑     ↑                              ↑     ↑
           首空白  首字（起步二选一）            末字   尾空白（终局相加）
```

这里首空白（$s=1$）负责接住开头静音或换气，字间空白专门隔开相邻相同字符，尾空白（$s=2U+1$）负责接住说完后的尾静音。第 1 帧只能从 $s=1$（还没开口）或 $s=2$（直接念第 1 个字）起步，不能一上来跳过首字去念第 2 个字；到最后一帧 $t=T$ 时，合法路径只有两种收尾方式——刚好拖着末字结束（停在 $S-1$）或说完后留了尾静音（停在 $S$），因此总概率等于这两格之和。

**第 2 步：三选一跳格与两条“禁跳令”（线性前向递推）**。记 $p_{t,k} = P(k \mid \mathbf{h}_t)$ 为第 $t$ 帧吐出符号 $k$ 的概率，$\tilde{\alpha}_t(s)$ 为“前 $t$ 帧所有合法前缀路径走到状态 $s$ 的总概率（已乘入第 $t$ 帧发射概率）”。上一帧 $t-1$ 能合法走到状态 $s$ 的来源集合 $\mathcal{N}_{\mathrm{fwd}}(s)$ 最多三选一：

$$
\tilde{\alpha}_t(s) = p_{t, y'_s}\sum_{r \in \mathcal{N}_{\mathrm{fwd}}(s)} \tilde{\alpha}_{t-1}(r), \qquad
\mathcal{N}_{\mathrm{fwd}}(s) = \begin{cases}
\{s,\, s-1,\, s-2\}, & s \ge 3 \wedge y'_s \ne \varnothing \wedge y'_s \ne y'_{s-2}, \\
\{s,\, s-1\} \cap \{1,\dots,S\}, & \text{otherwise}
\end{cases}
$$

式中三条来路各对应一种物理动作：从 $s$ 过来表示**留在原地**（拖长音或继续静音）；从 $s-1$ 过来表示**走一步**（念完字进空白，或出空白念新字）；从 $s-2$ 过来表示**跨过空白跳两步**（紧接着念下一个字）。两条“禁跳令”决定何时不能跳两步：① 当前站是空白（$y'_s = \varnothing$）时禁止跳两步，否则会从上个空白直接飞跃中间的真字把字吃掉；② 前后两字相同（$y'_s = y'_{s-2}$，如 `"book"` 的两个 `'o'`）时禁止跳两步，否则跳过中间空白会让两个 `'o'` 贴在一起塌成 `"bok"`。

**第 3 步：后向变量 $\tilde{\beta}_t(s)$ 与软对齐真值 $\gamma_t(s)$**。训练还需要知道“所有能拼出目标句的合法路径里，第 $t$ 帧究竟有多大比例落在状态 $s$”。为此再从末尾倒推一个后向变量 $\tilde{\beta}_t(s)$，定义它为“从第 $t$ 帧状态 $s$ 出发、走完后续 $t+1 \dots T$ 帧到达合法终局的总概率”——注意它**刻意不含第 $t$ 帧的发射概率**：

$$
\tilde{\beta}_t(s) = \sum_{r \in \mathcal{N}_{\mathrm{bwd}}(s)} \tilde{\beta}_{t+1}(r)\, p_{t+1, y'_r}, \qquad
\gamma_t(s) = \frac{\tilde{\alpha}_t(s)\,\tilde{\beta}_t(s)}{P_{\mathrm{CTC}}(\mathbf{y}\mid\mathbf{X})}
$$

这里为什么 $\tilde{\beta}_t(s)$ 要刻意少乘第 $t$ 帧？好比计算“从北京经郑州到上海的所有路线总权重”：前向 $\tilde{\alpha}$ 已经把“在郑州买门票进站”的因子算进去了，后向 $\tilde{\beta}$ 就只算“离开郑州之后到上海”的费用，两者相乘 $\tilde{\alpha}_t(s)\tilde{\beta}_t(s)$ 才不会把郑州站的门票重复收两遍。除以全部合法路径总概率 $P_{\mathrm{CTC}} = \tilde{\alpha}_T(S-1) + \tilde{\alpha}_T(S)$ 后，得到的 $\gamma_t(s)$ 就是**全部合法路径共同投票算出的第 $t$ 帧软对齐真值占比**（每帧所有状态之和恒为 $1$）。

后向邻居 $\mathcal{N}_{\mathrm{bwd}}(s)$ 与前向完全对称：仅当 $s \le S-2$ 且 $y'_{s+2} \ne \varnothing$ 且 $y'_{s+2} \ne y'_s$ 时允许向右跳到 $s+2$，否则取 $\{s, s+1\} \cap \{1,\dots,S\}$（端点处有 $\mathcal{N}_{\mathrm{fwd}}(1)=\{1\}$ 与 $\mathcal{N}_{\mathrm{bwd}}(S)=\{S\}$）。

**第 4 步：切入对数域防下溢与梯度直觉**。几十帧小于 $1$ 的概率连乘在浮点硬件上会迅速下溢成 `0.000000`。工程实现把全部乘法放进对数域变成加法，令 $\ell_{t,k} = \ln P(k \mid \mathbf{h}_t)$、$\alpha_t(s) = \ln \tilde{\alpha}_t(s)$、$\beta_t(s) = \ln \tilde{\beta}_t(s)$；而普通加法则由 $\mathrm{logsumexp}(a,b) = \ln(e^a + e^b)$ 完成——它本质上就是**在对数世界里做加法**。同时记住两个边界换算：在线性概率里，**概率 `1` 进了对数世界变成 $\ln 1 = 0$，概率 `0`（不可达状态）变成 $\ln 0 = -\infty$**，这就是为何后向终值 $\beta_T(S-1) = \beta_T(S) = 0$ 而其余状态均为 $-\infty$。把上述四步合并为对数域完整总式：

#### 核心式 1：CTC 1-based 完整前向–后向递推与状态占据梯度

$$
\begin{aligned}
\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) &= \mathrm{logsumexp}\!\bigl(\alpha_T(S-1),\; \alpha_T(S)\bigr), \\
\alpha_t(s) &= \ell_{t, y'_s} + \mathrm{logsumexp}_{r \in \mathcal{N}_{\mathrm{fwd}}(s)}\!\bigl(\alpha_{t-1}(r)\bigr), \\
\beta_t(s) &= \mathrm{logsumexp}_{r \in \mathcal{N}_{\mathrm{bwd}}(s)}\!\bigl(\beta_{t+1}(r) + \ell_{t+1, y'_r}\bigr), \\
\gamma_t(s) &= \exp\!\bigl(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})\bigr), \qquad
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = P(k \mid \mathbf{h}_t) - \sum_{s:\, y'_s = k} \gamma_t(s)
\end{aligned} \tag{4-1}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{y}',\; S$ | 输入 | 首尾与字符间穿插空白 $\varnothing$ 后的扩展标签及其长度 | 序列长度 $S = 2U + 1$，1-based 下标 $s \in \{1,\dots,S\}$ |
| $z_{t,k}$ | 输入 | 第 $t$ 帧对符号 $k \in \mathcal{V} \cup \{\varnothing\}$ 的 Softmax 前未归一化打分（logit） | 实数标量 $\in \mathbb{R}$，满足 $P(k \mid \mathbf{h}_t) = \mathrm{softmax}(\mathbf{z}_t)_k$ |
| $\ell_{t,k}$ | 输入 | 第 $t$ 帧输出符号 $k \in \mathcal{V} \cup \{\varnothing\}$ 的对数发射概率 | 标量 $\le 0$，$\ell_{t,k} = \ln P(k \mid \mathbf{h}_t)$ |
| $\alpha_t(s)$ | 状态 | 第 $t$ 帧走到扩展状态 $s$ 的所有前缀合法路径总对数概率（含帧 $t$ 发射） | 标量 $\le 0$，初值 $\alpha_1(1)=\ell_{1,\varnothing},\ \alpha_1(2)=\ell_{1,y_1}$，其余 $-\infty$ |
| $\beta_t(s)$ | 状态 | 从第 $t$ 帧状态 $s$ 出发走完后续帧 $t+1\dots T$ 的总对数概率（不含帧 $t$ 发射） | 标量 $\le 0$，终值 $\beta_T(S-1)=\beta_T(S)=0$，其余 $-\infty$（因 $\ln 1=0,\ \ln 0=-\infty$） |
| $\mathcal{N}_{\mathrm{fwd}}(s),\ \mathcal{N}_{\mathrm{bwd}}(s)$ | 调控 | 允许跨空白跳两格的前驱/后继状态集 | 与 $\{1,\dots,S\}$ 取交（$\mathcal{N}_{\mathrm{fwd}}(1)=\{1\},\ \mathcal{N}_{\mathrm{bwd}}(S)=\{S\}$）；当 $s \ge 3 \wedge y'_s \ne \varnothing \wedge y'_s \ne y'_{s-2}$ 时含 $s-2$，后向对称当 $s \le S-2 \wedge y'_{s+2} \ne \varnothing \wedge y'_{s+2} \ne y'_s$ 时含 $s+2$；越界状态视作不可达，线性域取 `0`、对数域取 $-\infty$ |
| $\gamma_t(s),\ \mathcal{L}_{\mathrm{CTC}}$ | 目标 | 帧 $t$ 占据状态 $s$ 的软对齐后验占比与负对数似然损失 $-\ln P_{\mathrm{CTC}}$ | $\sum_{s=1}^S \gamma_t(s) = 1$；$\mathcal{L}_{\mathrm{CTC}} \ge 0$ |

式 (4-1) 末行的梯度公式极其直观：$\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = P(k \mid \mathbf{h}_t) - \sum_{s:\, y'_s = k} \gamma_t(s)$ 正是 **“模型当前猜的概率 − 全部合法路径投票给符号 $k$ 的软真值占比”**。模型猜得比软真值高，梯度为正就把该 logit 往下压；猜得比软真值低，梯度为负就往上拉。这与普通单分类交叉熵的“预测概率 − 真实标签（0 或 1）”完全一脉相承，只不过把死板的 `0/1` 硬标签换成了动态规划自动算出的软对齐占比 $\sum \gamma_t(s)$。

> **30 秒手算验算（两张表彻底看懂）**：取极简词表 $\{\varnothing, \mathrm{a}\}$、目标 $\mathbf{y}=(\mathrm{a})$（扩展轨 $\mathbf{y}' = (\varnothing, \mathrm{a}, \varnothing)$，$S=3$），两帧发射概率均为 $P(\varnothing)=0.55,\ P(\mathrm{a})=0.45$。先直接穷举 2 帧全部 $2^2 = 4$ 条路径，再对照动态规划逐格填表（为方便心算，表 2 直接在线性概率域 $e^\alpha, e^\beta$ 核算）：

**表 4-1a　2 帧全部 4 条路径穷举对照表**

| 帧路径 $(t=1,\, t=2)$ | 折叠结果 $\mathcal{B}(\boldsymbol{\pi})$ | 路径概率 | 是否计入 `"a"` |
|---|---|---|---|
| $(\varnothing,\; \varnothing)$ | `""`（空串） | $0.55 \times 0.55 = 0.3025$ | 否（贪心单路径最高却错） |
| $(\varnothing,\; \mathrm{a})$ | `"a"` | $0.55 \times 0.45 = 0.2475$ | 是 |
| $(\mathrm{a},\; \varnothing)$ | `"a"` | $0.45 \times 0.55 = 0.2475$ | 是 |
| $(\mathrm{a},\; \mathrm{a})$ | `"a"` | $0.45 \times 0.45 = 0.2025$ | 是 |
| **合法路径合计** | **`"a"`** | **$0.2475 + 0.2475 + 0.2025 = \mathbf{0.6975}$** | **与下表 DP 结果逐位一致** |

**表 4-1b　线性概率域前向、后向与占据概率逐格填表**

| 扩展状态 $s$ | $t=1$ 前向 $\tilde{\alpha}_1$ | $t=2$ 前向 $\tilde{\alpha}_2$ | $t=2$ 后向 $\tilde{\beta}_2$ | $t=1$ 后向 $\tilde{\beta}_1$ | $t=1$ 占据 $\gamma_1(s)$ |
|---|---|---|---|---|---|
| $s=1\ (\varnothing)$ | $0.55$ | $0.55 \times 0.55 = 0.3025$ | $0$ | $0\cdot 0.55 + 1\cdot 0.45 = 0.45$ | $\frac{0.55 \times 0.45}{0.6975} \approx \mathbf{0.3548}$ |
| $s=2\ (\mathrm{a})$ | $0.45$ | $(0.55+0.45)\times 0.45 = \mathbf{0.4500}$ | $1$ | $1\cdot 0.45 + 1\cdot 0.55 = 1.00$ | $\frac{0.45 \times 1.00}{0.6975} \approx \mathbf{0.6452}$ |
| $s=3\ (\varnothing)$ | $0$（起步禁达） | $(0.45+0)\times 0.55 = \mathbf{0.2475}$ | $1$ | $1\cdot 0.55 = 0.55$ | $\frac{0 \times 0.55}{0.6975} = \mathbf{0.0000}$ |

终局相加得 $P_{\mathrm{CTC}}(\text{"a"}) = \tilde{\alpha}_2(2) + \tilde{\alpha}_2(3) = 0.4500 + 0.2475 = \mathbf{0.6975}$，三格占据占比相加 $0.3548 + 0.6452 + 0 = 1.0000$。代入梯度公式可算出第 1 帧更新方向：$\partial \mathcal{L}_{\mathrm{CTC}} / \partial z_{1,\mathrm{a}} = 0.45 - 0.6452 = \mathbf{-0.1952}$（拉高 `'a'` 概率）、$\partial \mathcal{L}_{\mathrm{CTC}} / \partial z_{1,\varnothing} = 0.55 - 0.3548 = \mathbf{+0.1952}$（压低空白概率）。

<details data-pdf-mode="open-compact"><summary>推导证明：1-based 占据概率归一与交叉熵退化自检</summary>

1. **为什么后向变量 $\beta_t(s)$ 不含帧 $t$ 发射概率**：前向 $\alpha_t(s)$ 已乘入第 $t$ 帧的 $\ell_{t,y'_s}$，令 $\beta_t(s)$ 只累加第 $t+1\dots T$ 帧的转移与发射，即可直接把 $\alpha_t(s) + \beta_t(s)$ 相加而不重复计算第 $t$ 帧。后向跳格集合与前向对称：
   $$\mathcal{N}_{\mathrm{bwd}}(s) = \begin{cases}\{s, s+1, s+2\}, & s \le S-2 \wedge y'_{s+2} \ne \varnothing \wedge y'_{s+2} \ne y'_s, \\ \{s, s+1\} \cap \{1,\dots,S\}, & \text{otherwise}.\end{cases}$$
   若 $y'_{s+2} = y'_s$（如 `"book"` 中相邻的两个 `'o'`），不可跳过中间空白，否则会塌缩成单字符 `"bok"`。该对称 1-based 前后向框架在本章完整自洽；第 5 章 §5.4.3 构造无切分发音评分 `GOP-SF` 时只需换用 0-based 数组下标直接复用即可。
2. **退化极限自检**：未出现字符 $k \notin \mathbf{y}'$ 恒满足 $\sum_{s:y'_s=k}\gamma_t(s) = 0$；当 $T = U = 1$ 时仅存唯一合法路径 $(y_1)$，式 (4-1) 退化为标准单帧交叉熵梯度 $P(k\mid \mathbf{h}_1) - \mathbb{I}[k=y_1]$。

</details>

> **失效边界**：CTC 假设帧间条件独立、缺乏内置语言模型，且每帧至多吐出一个非空白符号，硬性要求输出长度 $U \le T$（含重复字时下界更高，如 `"aa"` 至少需要 3 帧）；一旦语速过快导致 $U > T$，合法路径数直接归零。

推理阶段若只做逐帧**贪心解码**，找到的是单条最亮路径 $\arg\max_{\boldsymbol{\pi}} P(\boldsymbol{\pi}\mid\mathbf{X})$，而非边缘概率最大的文本。表 4-1a 已给出反例（`E04-02`）：贪心选出单路径 $(\varnothing,\varnothing)$，概率仅 $0.3025$（输出空串 `""`），却错过了三条共同折叠为 `"a"` 的路径（边缘总概率 **`0.6975`**）。

**前缀束搜索（Prefix Beam Search）**逐帧合并折叠结果相同的等价路径，但它必须把每个候选前缀 $\ell$ 拆成两条轨——**以空白结尾的 $P_{\mathrm{b}}(\ell, t)$** 与**以非空白结尾的 $P_{\mathrm{nb}}(\ell, t)$**（总概率 $P(\ell, t) = P_{\mathrm{b}}(\ell, t) + P_{\mathrm{nb}}(\ell, t)$）。为什么非拆两条轨不可？假设前面已经拼出 `"a"`，下一帧又输出 `'a'`：如果上一帧停在空白（路径如 `a ∅`），新来的 `'a'` 会被隔开并追加成新词 **`"aa"`**；如果上一帧本身就是 `'a'`（路径如 `∅ a`），新来的 `'a'` 会与它合并，结果**依然停留在 `"a"`**。不记住最后一帧是不是空白，就分不清该合并还是追加。下式中 $\ell \oplus k$ 表示**字符串拼接**（如 `"a" ⊕ "b" = "ab"`），$\mathrel{+}=$ 表示同一目标前缀不断累加来自不同路径的新增概率：

$$
\begin{aligned}
P_{\mathrm{b}}(\ell, t) &= P(\ell, t-1)\, P(\varnothing \mid \mathbf{h}_t), \\
P_{\mathrm{nb}}(\ell, t) &\mathrel{+}= P_{\mathrm{nb}}(\ell, t-1)\, P(\ell_{\mathrm{end}} \mid \mathbf{h}_t), \\
P_{\mathrm{nb}}(\ell \oplus k, t) &\mathrel{+}= \begin{cases}
P_{\mathrm{b}}(\ell, t-1)\, P(k \mid \mathbf{h}_t), & \text{if } k = \ell_{\mathrm{end}}, \\
P(\ell, t-1)\, P(k \mid \mathbf{h}_t), & \text{if } k \ne \ell_{\mathrm{end}}
\end{cases}
\end{aligned} \tag{4-2}
$$

> **符号速译**：$\ell$ 为候选文本前缀，$\ell_{\mathrm{end}}$ 为其末字符，$\ell \oplus k$ 表示在末尾拼接非空白字符 $k \in \mathcal{V}$；第 1 行表示新帧出空白时前缀不变并归入 $P_{\mathrm{b}}$；第 2 行表示非空白尾重复自身末字时合并留原地；第 3 行表示拼接新字符（若与末字相同只能从空白尾出发，否则两轨均可出发）。**空串边界约定**：当 $\ell = \text{""}$ 时没有末字符，跳过第 2 行原地合并，第 3 行恒走 $k \ne \ell_{\mathrm{end}}$ 分支从 $P(\text{""}, t-1)$ 出发。每步开始前须将当前帧各桶清零再累加，工程实现统一在对数域用 `logaddexp` 防下溢。

将 2 帧反例 `[0.55, 0.45]` 代入式 (4-2)，逐帧填表即可一眼看清两条轨如何协同汇总出 `0.6975`：

| 步数 $t$ | 候选前缀 $\ell$ | 空白尾 $P_{\mathrm{b}}(\ell, t)$ | 非空白尾 $P_{\mathrm{nb}}(\ell, t)$ | 合计 $P(\ell, t)$ |
|---|---|---|---|---|
| $t=0$（初态） | `""` | $1.0000$ | $0.0000$ | $1.0000$ |
| $t=1$ | `""` | $1.0\times 0.55 = 0.5500$ | $0.0000$ | $0.5500$ |
| $t=1$ | `"a"` | $0.0000$ | $1.0\times 0.45 = 0.4500$ | $0.4500$ |
| $t=2$ | `""` | $0.55\times 0.55 = 0.3025$ | $0.0000$ | $0.3025$ |
| $t=2$ | `"a"` | $0.45\times 0.55 = 0.2475$ | $0.55\times 0.45 + 0.45\times 0.45 = 0.4500$ | **`0.6975`** |
| $t=2$ | `"aa"` | $0.0000$ | $P_{\mathrm{b}}(\text{"a"},1)\times 0.45 = 0\times 0.45 = 0.0000$ | $0.0000$ |

在 `E04-02` 的 3 帧锚点上，大束宽前缀束搜索与精确前向 DP 的误差仅 `5.55 × 10⁻¹⁷`。

<a name="sec-4-1-2"></a>

### 4.1.2 从一维 CTC 到二维 $(t, u)$ RNN-T 格点推导

为了同时打破 CTC 的“帧间独立”与“$U \le T$ 长度锁死”，Graves（`arXiv:1211.3711`）提出 **RNN 换能器（RNN-T）**。把一维 CTC 想象成只能单向向右的传送带，RNN-T 则是横轴为声学帧 $t \in \{1,\dots,T\}$、纵轴为已吐出文本索引 $u \in \{0,\dots,U\}$ 的二维棋盘：每步要么发射空白 $\varnothing$ 向右消费下一帧（$t \to t+1$），要么发射实 token $y_{u+1}$ 向上多写一字（$u \to u+1$）。同一帧允许连续垂直吐出多个字，从而彻底解除 $U \le T$ 限制，且每落一子都能回头看见已经写下的完整上文。

![图 4-SVG-2 CTC 路径折叠与 RNN-T/TDT 二维格点对比](../figures/svg/svg_ch04_ctc_rnnt_grid.svg)

**三问读懂图 4-SVG-2**：① **三栏 `(a)/(b)/(c)` 的步进规则差在哪？** `(a)` 1D CTC 每帧必消费 1 帧（步数 $=T$），`(b)` 2D RNN-T 在 $(t, u)$ 棋盘上空白横走 $t\to t+1$、吐字竖走 $u\to u+1$（步数 $=T+U$）；② **为何 CTC 在 $U > T$ 时路径归零而 RNN-T 仍可达？** 因为 `(b)` 允许在同一声学帧内连续垂直吐字，合法路径数恒为组合数 $\binom{T+U-1}{U}$；③ **栏 `(c)` 的斜弧省掉了什么？** TDT 在输出符号时同步预测跨帧时长 $d$，沿 `(y1, d=2) → (y2, d=1) → (y3, d=1)` 仅用 `3` 步斜弧直达终点，比栏 `(b)` 的 `7` 条格点内转移边（不含末帧退出吸收空白；计入退出空白共 $T+U=8$ 步）省去 `4` 步空白移动，兼得精度与 `2–5×` 加速（流式稳定器与三规则端点联动见 §4.2.4 图 105）。

> **三节前向口径切换提示（防混淆必读）**：紧接读完 §4.1.1 CTC、§4.1.2 RNN-T 与 §4.1.3 TDT 时，三节前向变量 $\alpha$ 的定义边界存在细微切换，下表一次厘清：
>
> | 识别范式 | 前向变量记号 | 是否已包含当前格发射 | 终局总似然取法与原因 |
> |---|---|---|---|
> | **CTC（§4.1.1）** | $\alpha_t(s)$ | **包含**第 $t$ 帧发射 | $\alpha_T(S-1)$ 与 $\alpha_T(S)$ 汇合（对数域 `logsumexp` / 线性域 $\tilde{\alpha}$ 相加，末帧停在末字或尾空白） |
> | **RNN-T（§4.1.2）** | $\alpha(t, u)$ | **不含**格点 $(t,u)$ 本格发射 | $\alpha(T, U)\,\varnothing(T, U)$（走到 $(T,U)$ 字已写完，须再发一空白把末帧音频翻篇） |
> | **TDT（§4.1.3）** | $\alpha_{\mathrm{TDT}}(t, u)$ | **不含**格点 $(t,u)$ 本格发射 | $\alpha_{\mathrm{TDT}}(T+1, U)$（单步可跳多帧，末步可能直接跨过 $T$ 落到虚拟终点 $T+1$） |

RNN-T 由三部分解耦协同：**转录网络**只看音频，一次性算出 $T$ 个声学向量 $\mathbf{h}_t = \mathrm{Enc}(\mathbf{X})_t$；**预测网络**只看历史非空白文字，独立算出 $U+1$ 个语言状态 $\mathbf{g}_u = \mathrm{Pred}(\langle\mathrm{bos}\rangle, y_1,\dots,y_u)$。两者互不等待，最后在**联合网络（Joiner）**里像查二维乘法表一样两两配对相加，产出每个格点 $(t,u)$ 对词表 $\mathcal{V}' = \mathcal{V} \cup \{\varnothing\}$ 的概率分布：

$$
\mathbf{z}_{t,u} = \mathbf{W}_{\mathrm{out}}\,\phi\!\left(\mathbf{W}_{\mathrm{enc}}\mathbf{h}_t + \mathbf{W}_{\mathrm{pred}}\mathbf{g}_u + \mathbf{b}\right), \qquad
P(k \mid t, u) = \mathrm{softmax}(\mathbf{z}_{t,u})_k
$$

式中 $\mathbf{W}_{\mathrm{enc}}, \mathbf{W}_{\mathrm{pred}}, \mathbf{W}_{\mathrm{out}}, \mathbf{b}$ 为联合网络的线性投影与偏置，$\phi$ 为 $\tanh$ 或 $\mathrm{ReLU}$ 激活。有了每格向右走空白 $\varnothing(t,u) = P(\varnothing\mid t,u)$ 与向上写实字 $y(t,u) = P(y_{u+1}\mid t,u)$ 的转移概率后，二维棋盘上的前向动态规划只需把“从左格向右走来”与“从下格向上走来”两条来路相加；抵达右上角 $(T, U)$ 表示全部 $U$ 个字都已吐完但第 $T$ 帧音频尚未消费，最后必须再乘一个退出空白 $\varnothing(T,U)$ 才算彻底收工。完整公式汇如下：

#### 核心式 2：RNN-T 联合网络与二维 $(t, u)$ 前向动态规划（`E04-03`）

$$
\begin{aligned}
\mathbf{z}_{t,u} &= \mathbf{W}_{\mathrm{out}}\,\phi\!\left(\mathbf{W}_{\mathrm{enc}}\mathbf{h}_t + \mathbf{W}_{\mathrm{pred}}\mathbf{g}_u + \mathbf{b}\right), \qquad P(k \mid t, u) = \mathrm{softmax}(\mathbf{z}_{t,u})_k, \\
\alpha(t, u) &= \alpha(t-1, u)\,\varnothing(t-1, u) + \alpha(t, u-1)\,y(t, u-1), \qquad \alpha(1, 0) = 1, \\
P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}) &= \alpha(T, U)\,\varnothing(T, U), \qquad \mathcal{L}_{\mathrm{RNN\text{-}T}} = -\ln P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X})
\end{aligned} \tag{4-3}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{h}_t,\ \mathbf{g}_u$ | 输入 | 第 $t$ 帧声学编码向量与前 $u$ 个非空白字的预测网络状态 | $\mathbb{R}^{d}$，$t \in \{1,\dots,T\}$、$u \in \{0,\dots,U\}$ |
| $\mathbf{W}_{\mathrm{enc}}, \mathbf{W}_{\mathrm{pred}}, \mathbf{W}_{\mathrm{out}}, \mathbf{b}$ | 调控 | 联合网络投影矩阵与偏置；$\phi$ 为 $\tanh$ 或 $\mathrm{ReLU}$ 激活 | 投影输出 logits $\mathbf{z}_{t,u} \in \mathbb{R}^{\lvert \mathcal{V}\rvert +1}$ |
| $\varnothing(t,u),\ y(t,u)$ | 状态 | 在格点 $(t,u)$ 发射空白换帧 $P(\varnothing\mid t,u)$ 与发射下一实字 $P(y_{u+1}\mid t,u)$ 的概率 | 标量 $\in (0, 1)$，与其余词概率之和为 $1$ |
| $\alpha(t, u)$ | 状态 | 从 $(1,0)$ 出发抵达 $(t,u)$ 且尚未在该格发射的所有合法路径总概率 | 越界项 $\alpha(0,u)=\alpha(t,-1)=0$ |
| $P_{\mathrm{RNN\text{-}T}},\ \mathcal{L}_{\mathrm{RNN\text{-}T}}$ | 目标 | 完整序列边缘似然（乘末帧终止空白 $\varnothing(T,U)$）与训练负对数似然 | $P \in (0,1]$，$\mathcal{L} \ge 0$ |

> **30 秒手算验算（$2\times 2$ 棋盘格填表）**：式 (4-3) 写在线性概率域是为了方便心算，实际工程训练与推理全在对数域以 `logaddexp` 累加防止长序列下溢。取 $T=2$ 帧、目标 $\mathbf{y}=(\mathrm{a})$（$U=1$），设转移概率为 $P(\mathrm{a}\mid 1,0)=0.6$、$P(\varnothing\mid 1,0)=0.4$、$P(\varnothing\mid 1,1)=0.7$、$P(\mathrm{a}\mid 2,0)=0.5$、$P(\varnothing\mid 2,1)=0.8$。先对照下方 $2\times 2$ 箭头棋盘看清两条汇合路径，再逐格填表（`E04-03` 源码用 0-based 下标 $t \in \{0,\dots,T-1\}$，与正文仅差平移 $1$）：

```text
u=1 ("a") :  (1,1) [0.600] ── ∅: 0.7 ──▶ (2,1) [0.620] ── 退出∅: 0.8 ──▶ 终点 0.496
                ▲                           ▲
              a: 0.6                      a: 0.5
                │                           │
u=0 ("")  :  (1,0) [1.000] ── ∅: 0.4 ──▶ (2,0) [0.400]
                t=1 (第 1 帧)                t=2 (第 2 帧)
```

| 格点 $(t, u)$ | 物理含义 | 合法来路计算 | 前向值 $\alpha(t,u)$ |
|---|---|---|---|
| $(1, 0)$ | 第 1 帧、尚未吐字（起点） | 起点固定为 $1$ | $\mathbf{1.000}$ |
| $(1, 1)$ | 第 1 帧、已写 `"a"` | 从 $(1,0)$ 向上写 `'a'`：$1.000 \times 0.6$ | $\mathbf{0.600}$ |
| $(2, 0)$ | 第 2 帧、尚未吐字 | 从 $(1,0)$ 向右出空白：$1.000 \times 0.4$ | $\mathbf{0.400}$ |
| $(2, 1)$ | 第 2 帧、已写 `"a"`（汇合） | 左来 $0.600\times 0.7$ + 下采 $0.400\times 0.5 = 0.420 + 0.200$ | $\mathbf{0.620}$ |
| **终局退出** | **再发末帧空白 $\varnothing(2,1)=0.8$** | **$0.620 \times 0.8$** | **`0.496`** |

直接穷举全部两条路径对照核验：路径 1（先上再右再退：`a → ∅ → ∅`）概率为 $0.6\times 0.7\times 0.8 = 0.336$；路径 2（先右再上再退：`∅ → a → ∅`）概率为 $0.4\times 0.5\times 0.8 = 0.160$；两者之和 $0.336 + 0.160 = \mathbf{0.496}$，与棋盘填表逐位吻合。

<details data-pdf-mode="open-compact"><summary>推导证明：RNN-T 后向变量、精确梯度、退化极限与 Pruned 显存剪枝</summary>

1. **后向递推与精确梯度**：定义 $\beta(t,u)$ 为从 $(t,u)$ 走完余下路径到达终点的总概率，满足 $\beta(T,U)=\varnothing(T,U)$ 及终态边界 $\beta(T+1,U)=1$、$\beta(T+1,u<U)=0$、$\beta(t,U+1)=0$：
   $$\beta(t, u) = \beta(t+1, u)\,\varnothing(t, u) + \beta(t, u+1)\,y(t, u)$$
   记占据度 $\gamma(t,u)=\alpha(t,u)\beta(t,u)/P_{\mathrm{RNN\text{-}T}}$，经 Softmax 传导回 logits 得 $\partial\mathcal{L}_{\mathrm{RNN\text{-}T}}/\partial z_{t,u,k} = P(k\mid t,u)\bigl[\gamma(t,u)-\xi_k(t,u)\bigr]$，其中 $\xi_k(t,u)=\alpha(t,u)\beta(\text{next})/P_{\mathrm{RNN\text{-}T}}$ 仅在合法出边 $k\in\{\varnothing, y_{u+1}\}$ 上非零；此处 $\xi_k$ 不含公因子 $P(k\mid t,u)$，将其提至括号外即与标准写法 $P(k\mid t,u)\gamma(t,u) - \alpha(t,u)P(k\mid t,u)\beta(\text{next})/P_{\mathrm{RNN\text{-}T}}$ 严格等价（训练期全在对数域以 `logaddexp` 防下溢）。
2. **退化极限自检**：当 $U > T$ 时合法路径总数仍为正整数 $\binom{T+U-1}{U}$（`E04-03` 在 $T=2, U=3$ 验证为 $4$ 条，DP 与暴力求和误差 `0.0`）；当 $U=0$ 时退化为全空白连乘 $\prod_{t=1}^{T}\varnothing(t,0)$。
3. **显存复杂度**：物化四维张量 $(B, T, U+1, |\mathcal{V}'|)$ 在 $T=500, U=100, |\mathcal{V}'|=4096$ 下单样本 FP32 占约 `800 MiB`；工程普遍采用 `k2 / Pruned RNN-T` 仅在带状对齐窗口内评估联合网络，将显存压低十倍以上。

</details>

> **失效边界**：标准 RNN-T 贪心解码在极端噪声或分布外静音下，可能在同一帧 $t$ 陷入连续向上发射非空白 token 的竖直死循环；工业实现必须设定单帧最大吐字上限（如 `max_symbols_per_step = 5`）强制跳帧。

<a name="sec-4-1-3"></a>

### 4.1.3 Token 与时长联合换能器（TDT）跳帧加速

观察标准 RNN-T 的阶梯轨迹会发现显著浪费：在 `12.5 Hz` 或 `25 Hz` 声学序列中，绝大多数步都在反复发射空白符 $\varnothing$，仅为了把时间指针逐帧挪过长元音或静音，整句至少耗时 $T + U$ 次联合网络计算。**Token 与时长联合换能器（TDT）**（Xu et al., `arXiv:2304.06795`）让模型在输出符号的同时预测“该符号跨过几帧”，直接沿斜弧大步跃过稳态区，这正是 NVIDIA **Parakeet-TDT** 吞吐领先的底层数学原因。

TDT 有三个设计巧思值得先看懂再读公式：第一，**“双骰子独立分解”**——模型把“写什么字”和“往右跨几帧”拆成两个条件独立的输出头 $P_{\mathrm{tok}}$ 与 $P_{\mathrm{dur}}$，像同时掷两枚骰子一样把概率相乘。这样输出层只需 $|\mathcal{V}'| + (D_{\max}+1)$ 个神经元，免去了把词表与步长做笛卡尔积扩大 5 倍的显存灾难。第二，**空白符禁止 $d=0$**——既不写新字又不推进时间等于原地踏步死循环，所以空白的时长头 $P_{\mathrm{dur}}^{(\varnothing)}$ 只在 $d \in \{1,\dots,D_{\max}\}$ 上归一。第三，**终点落在虚拟边界 $T+1$**——因为最后一步可能从第 $T-2$ 帧直接跨 $d=3$ 帧越过第 $T$ 帧，所以总似然直接取在音频结束后的边界格 $\alpha_{\mathrm{TDT}}(T+1, U)$。至于式 (4-4) 里的倒推下标 $(t-d, u)$ 与 $(t-d, u-1)$，其实就是站在目标格 $(t,u)$ **回头向左侧和左下方搜集所有能一步跳进来的出发格**。

#### 核心式 3：TDT 因子化时长分布与跨帧跳步前向递推（`E04-04`）

$$
\begin{aligned}
P(v, d \mid t, u) &= P_{\mathrm{tok}}(v \mid t, u)\cdot P_{\mathrm{dur}}(d \mid t, u), \qquad d \in \{0, 1, \dots, D_{\max}\}, \\
\alpha_{\mathrm{TDT}}(t, u) &= \sum_{d=1}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u)\, P_{\mathrm{tok}}(\varnothing \mid t-d, u)\, P_{\mathrm{dur}}^{(\varnothing)}(d \mid t-d, u) \\
&\quad + \sum_{d=0}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u-1)\, P_{\mathrm{tok}}(y_u \mid t-d, u-1)\, P_{\mathrm{dur}}(d \mid t-d, u-1)
\end{aligned} \tag{4-4}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $v,\ d$ | 目标 | 本步发射的符号（实词或空白 $\varnothing$）与同步跨越的声学帧数 | $v \in \mathcal{V} \cup \{\varnothing\}$；步长 $d \in \{0,\dots,D_{\max}\}$ |
| $D_{\max}$ | 调控 | 允许单步跨越的最大帧数上限 | 正整数，工业常用 $D_{\max} = 4$ |
| $P_{\mathrm{tok}},\ P_{\mathrm{dur}}$ | 状态 | 联合网络解耦输出的两个条件独立头：符号分布与非空白时长分布 | 各自 Softmax 归一 |
| $P_{\mathrm{dur}}^{(\varnothing)}(d\mid t,u)$ | 调控 | 发射空白时的专属时长分布（禁止 $d=0$ 防原地死循环） | 在 $d \in \{1,\dots,D_{\max}\}$ 上独立 Softmax 归一 |
| $\alpha_{\mathrm{TDT}}(t,u)$ | 状态 | TDT 跳帧前向变量，初值 $\alpha_{\mathrm{TDT}}(1,0)=1$，仅对合法源帧 $1 \le t - d \le T$ 求和（抵达虚拟终点 $t=T+1$ 时跳过 $d=0$） | $P_{\mathrm{TDT}}(\mathbf{y}\mid\mathbf{X}) = \alpha_{\mathrm{TDT}}(T+1, U)$ |

> **30 秒手算验算（一、4 格 TDT 跳帧动态规划；二、100 帧步数提速账本）**：
>
> **先看 4 格数值手算（$T=2, U=1, D_{\max}=2$，目标 $y_1=\mathrm{a}$）**：为聚焦跨帧跳步机制，令非空白时长分布仅在 $d\in\{1,2\}$ 上各取 `0.5`（即 $P_{\mathrm{dur}}(0)=0$），空白时长分布 $P_{\mathrm{dur}}^{(\varnothing)}(1)=P_{\mathrm{dur}}^{(\varnothing)}(2)=0.5$；符号概率沿用 $P_{\mathrm{tok}}(\mathrm{a}\mid 1,0)=0.6$、$P_{\mathrm{tok}}(\varnothing\mid 1,0)=0.4$、$P_{\mathrm{tok}}(\mathrm{a}\mid 2,0)=0.5$、$P_{\mathrm{tok}}(\varnothing\mid 2,1)=0.8$。代入式 (4-4) 逐格填表，一眼看清 **“跨 $d=2$ 一步直跳”** 如何与两条 **“$d=1+1$ 两步拆走”** 共同汇入虚拟终点 $\alpha_{\mathrm{TDT}}(3, 1)$：

| 格点 $(t, u)$ | 物理含义 | 式 (4-4) 合法来路拆解（符号概率 × 步长概率） | 前向值 $\alpha_{\mathrm{TDT}}(t,u)$ |
|---|---|---|---|
| $(1, 0)$ | 第 1 帧起点、未吐字 | 初值固定为 `1` | **`1.000`** |
| $(2, 0)$ | 第 2 帧、未吐字 | $(1,0)\xrightarrow{\varnothing,\,d=1}(2,0)$：$1.000 \times 0.4 \times 0.5$ | **`0.200`** |
| $(2, 1)$ | 第 2 帧、已写 `"a"` | $(1,0)\xrightarrow{\mathrm{a},\,d=1}(2,1)$：$1.000 \times 0.6 \times 0.5$ | **`0.300`** |
| **$(3, 1)$（虚拟终点 $T+1$）** | **跨过末帧、写完 `"a"`** | **直跳 $d=2$**：$(1,0)\xrightarrow{\mathrm{a},\,d=2} 1.000\times 0.6\times 0.5 = 0.300$<br>**$d=1+1$ 先写后空**：$(2,1)\xrightarrow{\varnothing,\,d=1} 0.300\times 0.8\times 0.5 = 0.120$<br>**$d=1+1$ 先空后写**：$(2,0)\xrightarrow{\mathrm{a},\,d=1} 0.200\times 0.5\times 0.5 = 0.050$ | **`0.470`**（三路汇合） |

> **再看 100 帧步数提速账本**：考察 `E04-04` 的 $T=100$ 帧（`8.0 s`、`12.5 Hz`）、$U=16$ token 话语：每个词跨度 `4` 帧，首词前有 `2` 帧静音，中间有 `15` 段 `2` 帧词间静音，末词后剩 `4` 帧静音。对比标准 RNN-T 与不同 $D_{\max}$ 的 Joiner 步数拆解如下（TDT 跳步还天然附带词级起止时间戳）：

| 解码器配置 | 非空白吐字步数 | 空白跨帧步数 | Joiner 总评估次数 | 相对提速 |
|---|---|---|---|---|
| 标准 RNN-T（等价 $d_{\mathrm{tok}}=0,\ d_\varnothing=1$） | $16$（每词原地吐字） | $100$（逐帧消费全部帧） | **$116$** | $1.000\times$ |
| TDT（$D_{\max}=1$，吐字顺带跨 1 帧） | $16$（每词跨 1 帧） | $84$（省去 16 步空白） | **$100$** | $1.160\times$ |
| TDT（$D_{\max}=4$，4 帧词一步斜跳） | $16$（16 词各跳 $d=4$） | $17$（首 1 + 词间 15 + 尾 1） | **$33$**（降 **`71.55%`**） | **`3.515×`** |

<details data-pdf-mode="open-compact"><summary>推导证明：TDT 到标准 RNN-T 的精确退化极限</summary>

空白符的时长分布须在 $d \ge 1$ 上独立归一化（而非盲目除以 $1 - P_{\mathrm{dur}}(0)$，防止非空白全押 $d=0$ 时出现除零）。当令 $D_{\max}=1$，强制非空白取 $P_{\mathrm{dur}}(d=0)=1$、空白取 $P_{\mathrm{dur}}^{(\varnothing)}(d=1)=1$ 时，式 (4-4) 第一项仅余 $d=1$、第二项仅余 $d=0$，与标准 RNN-T 式 (4-3) 逐项恒等（`E04-04` 测得退化对数似然误差精确为 `0.0`）。

</details>

> **失效边界**：若时长头在快语速段高估跳步 $d$、直接跨过短虚词的起音帧，便会造成漏字删除；工业 TDT 通常将 $D_{\max}$ 限制在 $4$ 并配合快速发射正则。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?embed=1" data-sim-title="Sim-04 真核实验室：CTC 路径折叠与 RNN-T / TDT 二维格点动态规划">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-04 真核实验室——CTC 路径折叠与 RNN-T / TDT 二维格点动态规划
      <span class="sim-embed-sub">按需加载 · 实时切换 SEE / BOOK / 2 帧贪心反例与二维 (t, u) 格点，亲手验证空白分隔、对数域前后向 DP、RNN-T 垂直吐字与 TDT 跳帧加速</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim04_ctc_rnnt_lattice.html" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Sim-04 三步动手剧本**（[独立全屏版](../assets/readme/lab/sim04_ctc_rnnt_lattice.html)，零安装离线运行）：① 在模块 A 点选 **`BOOK（图 144 同款）`**，删去中间空白 `ε` 亲眼看 `"book"` 塌缩为 `"bok"`；② 点红按钮 **`2 帧贪心失配反例`**，对照单路径贪心 `0.3025`（空串）如何被 3 条等价路径合并出的 `0.6975`（`"a"`）逆转；③ 切到模块 B 选 **`长元音跳帧 (T=8, U=3)`**，切至 **`TDT 跨帧 (Δt∈{1,2,4})`** 并向右拉大 **`TDT 大步长偏好`** 滑块，观察青绿斜弧如何一次跃过整片静音空白。

<a name="sec-4-1-4"></a>

### 4.1.4 AED、混合 CTC/AED 联合解码与 Encoder–Projector–LLM 架构

与强制按时间顺次前进的 CTC / RNN-T 不同，**注意力编码器-解码器（AED）**就像听完一整句后再提笔写作：每写一个字，解码器都可以用全局交叉注意力回头把整段录音重新扫一遍。**Encoder–Projector–LLM（LLM-ASR）**则更进一步：它用轻量投影器把压缩后的声学特征直接“翻译成一串伪文本词向量”，拼在提示词后面送给大语言模型，让大模型以为自己在读一段文字并顺势往下写字，从而直接复用大模型的语义纠错、标点恢复与指令跟随能力。

声学编码器主干历经两代演进：**Conformer**（`arXiv:2005.08100`）用前后两半 $0.5\times$ 前馈块把多头自注意力与深度可分离卷积（把“沿时间滑窗找局部音素轮廓”和“跨通道混合特征”拆成两步小计算以大幅省参）夹在中间，兼顾全局语境与局部音素边界；**FastConformer**（`arXiv:2305.05084`）在入口用 $8\times$ 卷积下采样将 `100 Hz` 梅尔帧压至 `12.5 Hz` 并提速约 `2.8×`，并用局部窗口注意力让每一帧只关注前后固定邻近窗口而非全句两两互看，把计算量从长度平方压成线性以处理数小时音频。

**明星模型解剖：Whisper AED 与防复读三道防线**。工业界流传最广的纯 AED 标杆 **Whisper**（`arXiv:2212.04356`）把每段录音统一裁补为固定 **30 秒梅尔窗**（`3,000` 帧 `100 Hz` 经两层卷积下采样为 `1,500` 帧 `50 Hz`），在解码器开头塞入多任务控制前缀 `<|startoftranscript|><|lang|><|transcribe/translate|><|notimestamps|>`，让同一套权重无缝切换转写、翻译与时间戳模式。因为纯 AED 没有时间单调护栏，一遇到静音或模糊噪声就容易原地复读，Whisper 推理时必配**三道防复读启发式防线**：① **压缩比阈值**（对输出文本做 `zlib` 压缩，字节比超 `2.4` 说明内容高度重复、立刻判定复读循环）；② **无语音概率阈值 `no_speech_prob`**（静音段直接跳过不强行写字）；③ **温度退火回退**（贪心温度 `0.0` 触发异常时，自动按 `0.0 → 0.2 → … → 1.0` 逐级升温重采样跳出死循环）。

为防止纯自回归在长音频上注意力漂移，工业界普遍采用**混合 CTC/AED 联合训练与联合解码**；而 LLM-ASR 常用的投影器包括帧拼接 MLP、滑窗 Q-Former（用少量可学查询向量在局部窗口内把多帧声音提纯成几步特征）或两层 Transformer。下面先看单路 AED 自回归交叉熵，其中 $\mathbf{y}_{<u} = (y_1,\dots,y_{u-1})$ 表示已经写出来的前 $u-1$ 个字：

$$
\mathcal{L}_{\mathrm{AED}} = -\sum_{u=1}^{U} \ln P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right)
$$

式中 $\mathbf{H}$ 为整段录音的编码特征序列。在它外面叠加 CTC 单调护栏便得到混合损失 $\mathcal{L}_{\mathrm{hybrid}}$，把编码特征经投影器拼接到提示前缀 $\mathbf{p}_{\mathrm{ctx}}$ 后交给语言模型便得到 $\mathcal{L}_{\mathrm{LLM\text{-}ASR}}$：

#### 核心式 4：AED 交叉注意力、混合 CTC/AED 联合解码与 LLM-ASR 损失（`E04-05`）

$$
\begin{aligned}
\mathcal{L}_{\mathrm{AED}} &= -\sum_{u=1}^{U} \ln P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right), \qquad
\mathcal{L}_{\mathrm{hybrid}} = \lambda\,\mathcal{L}_{\mathrm{CTC}} + (1-\lambda)\,\mathcal{L}_{\mathrm{AED}}, \\
\mathcal{L}_{\mathrm{LLM\text{-}ASR}} &= -\sum_{u=1}^{U} \ln P_{\theta}\!\left(y_u \;\middle|\; \mathbf{p}_{\mathrm{ctx}},\, \mathrm{Proj}_\psi(\mathrm{Enc}_\phi(\mathbf{X})),\, \mathbf{y}_{<u}\right)
\end{aligned} \tag{4-5}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{H} = \mathrm{Enc}_\phi(\mathbf{X})$ | 输入 | 声学编码器输出的降采样特征序列 | $(B, T', d_{\mathrm{enc}})$，典型帧率 $12.5\sim 50\ \mathrm{Hz}$ |
| $\mathbf{y}_{<u}$ | 输入 | 已经生成的第 $1$ 到第 $u-1$ 个历史输出字符 | 自回归上文前缀 |
| $\lambda$ | 调控 | 混合训练/联合解码中的 CTC 权重（强加单调护栏） | 标量 $\in [0, 1]$，工业常用 $\lambda \approx 0.3$ |
| $\mathbf{p}_{\mathrm{ctx}}$ | 输入 | 任务指令、语种提示或领域热词文本嵌入前缀 | 文本 token 嵌入序列 |
| $\mathrm{Proj}_\psi(\cdot)$ | 调控 | 模态适配器，将声学帧率进一步压缩并映射到 LLM 词嵌入空间 | 典型 $4\times$ 或 $8\times$ 帧拼接 + MLP / Q-Former |
| $P_\theta(y_u\mid \cdot)$ | 目标 | 大语言模型解码第 $u$ 个输出 token 的自回归概率分布 | 交叉熵损失 $\mathcal{L}_{\mathrm{LLM\text{-}ASR}} \ge 0$ |

> **30 秒代入验算（一、帧率压缩账本；二、混合打分纠错小表）**：
>
> 1. **5 秒与 30 秒音频压缩账本**：追踪一段 **5 秒、16 kHz** 中文语音（`[B, 80,000]` 采样点）穿过图 104 管线的形状变化——经 `10 ms` 帧移 80-Mel 提取为 `[B, 500, 80]`（`100 Hz`）→ 编码器入口 `2×` 卷积压至 `[B, 250, 1280]`（`50 Hz`）→ `4×` 帧拼接 MLP 压至 **`[B, 63, d]`**（`12.5 Hz`，每步 `80 ms`，末 2 帧补齐），与人 5 秒说出约 `15～20` 汉字同量级。按同样账本核算 `E04-05` 的 **30 秒**音频：`50 Hz`（`1,500` 帧）经 `4×` 适配得 `12.5 Hz` 共 **`375` token**，经 `8×` 适配得 `6.25 Hz` 仅 **`188` token**。
> 2. **混合 CTC/AED 联合打分纠错小表（$\lambda = 0.3$）**：假设录音原句只有 6 个字，纯 AED 解码器因注意力回头给复读句打了更高的语言分；按下式 $\lambda\ln P_{\mathrm{CTC}} + (1-\lambda)\ln P_{\mathrm{AED}}$ 接入单调 CTC 护栏后，复读句因为找不到多余声学帧支撑被重罚，正确句立刻翻盘：

| 候选输出句 | AED 对数分 $\ln P_{\mathrm{AED}}$ | CTC 单调对数分 $\ln P_{\mathrm{CTC}}$ | 纯 AED（$\lambda=0$） | 混合打分（$\lambda=0.3$） |
|---|---:|---:|---:|---:|
| **正确句**`"今天天气不错"` | `-1.80` | **`-1.20`**（声学帧齐整对齐） | `-1.80`（落败） | $0.3(-1.20)+0.7(-1.80)=\mathbf{-1.62}$（**胜出**） |
| **复读句**`"今天天气不错不错不错"` | **`-1.40`**（注意力回头误偏高） | `-8.40`（无多余声学帧匹配） | **`-1.40`**（误选） | $0.3(-8.40)+0.7(-1.40)=\mathbf{-3.50}$（淘汰） |

<details data-pdf-mode="open-compact"><summary>推导证明与解剖：混合 Joint Decoding、SLAM/Seed-ASR 与长音频强制对齐</summary>

1. **混合 Joint Decoding 机制**：束搜索中将对数得分线性融合为 $\lambda \ln P_{\mathrm{CTC}}(\mathbf{y}_{1:u}\mid\mathbf{X}) + (1-\lambda)\ln P_{\mathrm{AED}}(\mathbf{y}_{1:u}\mid\mathbf{X})$，借助 CTC 单调前缀分抑制注意力跳句或循环复读。**SLAM-ASR**（`2402.08846`）证明冻结编码器与 LLM 仅训帧拼接投影器即可达强基线；**Seed-ASR**（`2407.04675`）接入约 2B 自监督 Conformer 相对同期基线降错 $10\%\sim 40\%$。
2. **超 30 秒长音频切分与词级时间戳**：**WhisperX**（`2303.00747`）借神经 VAD 切分并外挂 `wav2vec 2.0` 音素 DTW 对齐；**NeMo Forced Aligner（NFA）**在滑窗 `FastConformer-CTC` 上做解耦 Viterbi 对齐；**Qwen3-ForcedAligner-0.6B**（`2601.21337`）把每个字的起止槽位一次并行填入时间编号（非自回归时间槽位预测），原生支持 3～5 分钟无累积漂移对齐。

</details>

> **失效边界**：纯 AED 与未门控 LLM-ASR 缺乏帧同步单调约束，在超过 `10 s` 的连续静音或纯底噪下，交叉注意力失去声学锚点会爆发高频幻觉（图 25b 超过 `50%～80%`），且直接推理超 30 秒音频易出现窗口切词与时间戳漂移。

![图25 中文专精 ASR 同口径 CER 对比与长静音幻觉 VAD 门控效应](../figures/fig25_ch05_ctc_vs_aed_wer.png)

**三问读懂图 25**：① **左栏 `(a)` 揭示了什么差距？** 在强混响 `WenetSpeech-meeting` 上，通用多语 `Whisper-v3` 的 CER 高达 `18.9%`，而中文专精 `FireRed-LLM` 压至 `4.7%`（降错 4 倍）；② **右栏 `(b)` 越过 `10 s` 虚线后为何飙升？** 无 VAD 保护的 AED 与 Enc–LLM 失去声学锚点，幻觉率迅速冲破 `50%～80%`；③ **底部的安全线说明什么？** `FireRedVAD 门控 + Enc–LLM` 与帧同步 `CTC / RNN-T` 全程锁死在 `< 3%` 区间内。

![图104 Encoder-Adaptor-LLM 语音识别全链路：5 秒张量逐级降采样、三类适配器与热词 ITN 示意](../figures/fig104_concept_llm_asr_pipeline.png)

**三问读懂图 104**：① **顶栏 `① → ③` 如何把 80,000 点压到 63 步？** 经 VAD 门控、80-Mel（`100 Hz`）、连续编码器（`50 Hz`，`Qwen3-ASR` 的 AuT 编码器内部 `8×` 直出 `12.5 Hz`）与三类适配器（帧拼接 MLP、滑窗 Q-Former、两层 Transformer）逐级降维；② **`④ → ⑤` 如何完成解码与后处理？** 指令、热词与音频拼接送入 LLM 解码，再经 `REQUIRE/FORBID-ITN` 与标点收尾；③ **底栏两条辅线有何用？** 辅助 CTC 支路稳定收敛并产出时间戳，右下角对照原生流式、固定窗与累积重译三种会话策略。

<a name="sec-4-1-5"></a>

### 4.1.5 2026-12-25 现役 ASR 核心支柱与口径隔离

对比 ASR 榜单的首要铁律是**不可跨测试集与硬件混排**（真源见 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) 与 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：现役 Open ASR 存在 **Dec 2026 9-Set（H200）**、**Legacy 8-Set（A100，对应图 26 与 `E04-05`）**与 **Mid-2026 7-Set** 三套独立口径，且时间戳网格分辨率也不能替代人工标注实测边界误差。下表聚焦截至 **`2026-12-25`** 的现役开源支柱与经典 A100 锚点（许可代号 `L04 / L12` 速查见[第 1 章 §1.4.5](01_problem-definition.md#sec-1-4-5)）：

| 现役模型支柱（参数） | 架构路线 | 评测套件与 WER（% $\downarrow$） | 吞吐 $\mathrm{RTFx}$ | 商用许可与场景定位 |
|---|---|---|---|---|
| **Cohere Transcribe 2**（2B） | FastConformer + 轻量 AED | 9-Set: **4.97**（7 公开集 `4.39`） | $8{,}718\times$（H200） | Apache-2.0；14 语高精度支柱（Nano 450M 达 `5.77%` / $20{,}472\times$） |
| **NVIDIA Nemotron 3.5 Transcribe**（30B-A4B MoE） | 长上下文语音编码器 + 稀疏 MoE | 9-Set: **6.13**（7 公开集 `5.51`） | $473\times$（H200） | OpenMDW-1.1（`L12`）；1 小时上下文，40 语 ASR + 31 语 AST + 日志 |
| **Qwen3-ASR-1.7B** | AuT 12.5 Hz + Qwen3 LLM | 9-Set: **6.15**（2026-06 7-Set `5.59`） | $836\times$（H200） | Apache-2.0；30 语 + 22 中文方言，配 `ForcedAligner-0.6B`（`2601.21337`） |
| **Granite 5.0 TurboCTC**（470M） | 金字塔 Conformer + NAR CTC | 9-Set EN-v1: 7.41（论文 7-Set `5.72`） | **$21{,}435\times$**（H200） | Apache-2.0；极速非自回归吞吐标杆（`2609.20104`） |
| **Parakeet-TDT-0.6B v3** | FastConformer + TDT | 9-Set: 6.95（8-Set `6.32`） | $14{,}320\times$（H200） | CC-BY-4.0（`L04`）；25 欧语跳帧转写；端侧流式配 `Parakeet-Realtime-EOU-120M` |
| **FireRedASR2S**（LLM 全栈） | 编码器 + LLM + VAD/LID/Punc | 中文 4 集均 CER: **2.89** | — | Apache-2.0；中文及 19 方言工业全栈标杆（`2603.10420`） |
| **Canary-Qwen-2.5B**（8-Set 锚点） | FastConformer + Qwen3 | 8-Set: **5.63**（A100 经典前沿） | $418.28\times$（A100） | CC-BY-4.0；对照 `Granite-3.3-8B`（`5.74%`/`145.42×`）与 `Phi-4`（`6.02%`/`151.1×`） |
| **Whisper-large-v3**（1.55B 基线） | 32 编 32 解 AED | 8-Set: 7.44 / 9-Set: 8.24 | $145.51\times$（A100） | MIT；99 语经典开源基线（`2212.04356`） |

<details><summary>口径细目与商业云端 API 价目快照（2026-12-25，含 7/8/9 集区分与压哨预印本）</summary>

- **三套多集评测与时间戳网格口径细节**：① **Dec 2026 9-Set（Open ASR v1.18.0）**含 URGENT24 强噪集与 2 私有集，吞吐按单卡 H200 合并 7 公开集测速；② **Legacy 8-Set**（`arXiv:2510.06961v1` 表 3，单卡 A100，对应图 26 与 `E04-05`）；③ **Mid-2026 7-Set（去 TED-LIUM）**，[`Qwen3-ASR-1.7B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) 模型卡报告的 **`5.59%`** 属该 7 集均值，不与 8-Set 或 9-Set 混排。在时间戳方面，[Cohere Transcribe 2 报告 §2.2](https://arxiv.org/html/2612.19230v1)（`arXiv:2612.19230v1`）先借辅助 CTC 头在 `80 ms` 网格粗对齐，再由可选边界头在 `10 ms` 网格精调起止点，网格步长不等于实测对齐误差。
- **现役云端转写 API（2026-12-25）**：**OpenAI `gpt-transcribe`** 定价 `$0.0045/min`，另有低延迟流式 `gpt-live-transcribe`（`$0.017/min`）；旧版 `whisper-1` 与 `gpt-4o-transcribe` 家族已排期 `2027-02-26` 退市，不列现役主表。**Google `gemini-transcribe-1`** 与流式 `gemini-transcribe-live-1` 于 `2026-12-10` 发布；**Mistral `Voxtral 3.1`** 于 `2026-12-21` 发布，含 `Mini 3.1`（`$0.0035/min`）、`Small 3.1`（`$0.004/min`）与 `<500 ms` 内置 EOT 的 `Realtime 3.1`（`$0.008/min`）；另有 **Microsoft `MAI-Transcribe-2.5`** 与 **ElevenLabs `Scribe v3`**（90+ 语种，`$0.20–$0.38/音频小时`）。
- **2026-12 压哨预印本风向**：**`Search-ASR`**（`arXiv:2612.38649`）用强化学习赋予语音模型自主检索外部知识的能力，针对性拉低长尾实体词错率；**`dots.scribe`**（`arXiv:2612.37240`）引入交错十进制时间戳推进端到端说话人感知转写（SA-ASR）。

</details>

<details><summary>扩展阅读：历史过渡款、广语种底座与完整多语谱系索引（按需展开）</summary>

- **开放数据对照与早期过渡款**：CMU **OWSM v3.1 / CTC / v4**（`2401.16658`、`2402.12654`、`2506.00338`）提供全开放语料配方；`Granite-Speech-3.3-8B`（`2505.08699`）与 `Parakeet-TDT-0.6B v2`（8-Set `6.05%` / `3,386.02×`）作为经典 A100 基线保留；`SenseVoice`（`2407.04051`）、`Fun-ASR`（`2509.12508`）、`Dolphin`（`2503.20212`）与 `GLM-ASR-Nano-2512` 分别覆盖情感/事件联合识别、东方语种与低音量耳语。
- **超广语种与端侧长会**：**Meta Omnilingual ASR**（`2511.09690`，Apache-2.0，7B 覆盖 `1,600+` 语种）；**Moonshine v1/v2**（`2410.15608`、`2602.12241`，滑窗流式端侧）；**X-ASR Zipformer**（纯 CPU `sherpa-onnx` 动态分块 `160～1,920 ms`）；**VibeVoice-ASR**（`2601.18184`，MIT，7.5 Hz 单次小时级会议，详见第 17 章）。
- 完整 268 仓许可追踪、12 月多语分集明细与已退市 API 生命周期档案见课程站 [`ecosystem.html`](../site/ecosystem.html) 及 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)。

</details>

![图26 开源 ASR Legacy 8-Set 精度排名与精度-吞吐帕累托前沿对比](../figures/fig26_ch05_open_asr_frontier.png)

**三问读懂图 26**（严格对齐 Legacy 8-Set A100 口径与 `E04-05`）：

- ① **先认清两栏坐标轴**：左栏 `(a)` 横轴为宏平均 `WER`（`←越左越准`）；右栏 `(b)` 横轴为对数刻度推理吞吐 `RTFx`（`→越右越快`），纵轴 `WER` 反转（`↑越上越准`），整幅右图满足 **`↗ 右上更优`**。
- ② **青绿虚线连起了哪两款前沿冠军？** 六款中 `Canary-Qwen-2.5B`（`5.63% / 418.28×`）全面支配 `Granite-Speech-3.3-8B`（`5.74%`）、`Phi-4-Multimodal-Instruct`（`6.02%`）与 `Whisper-large-v3`（`7.44%`，落后 `1.81` 个百分点），`Parakeet-TDT-0.6B v2`（`6.05% / 3,386.02×`，约为 Whisper 的 `23.27×`）支配 `v3`，青绿虚线连起的正是这两款双点帕累托前沿。
- ③ **为何左上灰框单独隔出新版？** `Cohere Transcribe 2`（9-Set `4.97%` / `8,718×` H200）与 `Granite 5.0 TurboCTC`（`21,435×` H200）采用不同测试集与 H200 硬件，不与 A100 8-Set 混排。

---

<a name="sec-4-2"></a>

## 4.2 流式转写、热词偏置、幻觉抑制与后 ASR 文本层

离线转写看平均 WER，而实时字幕与 Voice Agent 拼的是首字延迟、断句准确度、专有名词命中率以及能否挡住静音幻觉与脏文本。本节沿真实流式链路拆解五道工程防线。

<a name="sec-4-2-1"></a>

### 4.2.1 `[★★ 进阶选读]` 流式分块因果编码、CIF 对齐与三规则端点检测

标准 Encoder–Projector–LLM 需等整句音频填满双向编码器才能输出首字。实时流式改造围绕三件事展开：

- **分块因果编码与延迟提交**：把整句双向自注意力改成每次只看 `160～1,280 ms` 语音块的因果分块注意力，并复用跨块 KV 缓存避免重复计算。代表做法包括模拟右上下文前瞻的 `CUSIDE`（`2203.16758`）、把流式语音块送入大模型的 `SpeechLLM-XL`（`2410.03752`）与复用跨块激活的 `NIM4-ASR`（`2604.18105`），常配合单调分块注意力 `MoChA`（`2601.22779`）及流式延迟提交策略 `F-DSM`（`2610.04333`）与 `X2Streaming-ASR`（`2609.08672`）在首字速度与字幕稳定间折中。
- **CIF 积分触发（把变长帧装桶聚成字向量）**：**连续积分触发（CIF）**（`1905.11235`，Paraformer 基石）可以想象成“往容积为 `1.0` 的水桶里一帧一帧倒水”——每一帧声学特征 $\mathbf{h}_t$ 先预测自己的出水量 $\alpha_t \in (0, 1)$，往桶里累加；一旦水位跨过 `1.0`，就把当前帧刚好凑满 `1.0` 的那部分切给第 $i$ 个字、触发单字加权汇聚 $\mathbf{c}_i$，溢出来的余量直接滚进下一个字的空桶继续攒：

$$
\mathbf{c}_i = \sum_{t} \tilde{\alpha}_{t,i}\,\mathbf{h}_t, \qquad \sum_{t} \tilde{\alpha}_{t,i} = 1, \qquad \mathcal{L}_{\mathrm{qua}} = \left|\sum_{t=1}^{T}\alpha_t - U\right|
$$

式中 $\alpha_t = \sigma(\mathbf{w}^\top\mathbf{h}_t) \in (0,1)$ 为第 $t$ 帧的原始出水量，$\tilde{\alpha}_{t,i}$ 为按 `1.0` 满桶切分溢流后实际分摊给第 $i$ 个字的归一化权重，$\mathbf{c}_i \in \mathbb{R}^d$ 为聚出的第 $i$ 字声学向量，字数损失 $\mathcal{L}_{\mathrm{qua}}$ 迫使全句总水量贴近真实字数 $U$。看 5 帧权重 `[0.4, 0.4, 0.5, 0.4, 0.3]` 如何装满 2 个字：

| 帧 $t$ | 原始权重 $\alpha_t$ | 倒入后累计水位 | 分给第 1 字 $\tilde{\alpha}_{t,1}$ | 分给第 2 字 $\tilde{\alpha}_{t,2}$ | 溢流滚入下字 |
|---|---|---|---|---|---|
| $t=1$ | $0.4$ | $0.4$（未满） | $0.4$ | $0$ | $0$ |
| $t=2$ | $0.4$ | $0.8$（未满） | $0.4$ | $0$ | $0$ |
| $t=3$ | $0.5$ | $1.3$（**满桶触发第 1 字**） | **$0.2$**（凑满 `1.0`） | **$0.3$**（余量切走） | $0.3$ |
| $t=4$ | $0.4$ | $0.3 + 0.4 = 0.7$ | $0$ | $0.4$ | $0$ |
| $t=5$ | $0.3$ | $0.7 + 0.3 = 1.0$（**满桶触发第 2 字**） | $0$ | **$0.3$**（凑满 `1.0`） | $0$ |

- **三规则端点检测（判断何时说完话断句）**：CIF 负责把帧聚成字，断句则是另一道完全独立的防线。纯 CPU 端侧换能器采用显式**三规则端点检测**（而 **`Parakeet-Realtime-EOU-120M`** 将话语结束 EOU 预测内化进声学模型），只要下面三条裁判规则命中任意一条就立刻提交 `[final]`：

| 规则编号 | 触发场景 | 人话条件 | 典型阈值（`E04-06`） | 防止什么问题 |
|---|---|---|---|---|
| **规则 1** | 误唤醒一直无人开口 | 尚未吐字（$\neg h_{\mathrm{sp}}$）且尾静音 $s_{\mathrm{trail}} \ge D_{\mathrm{ep},1}$ | $D_{\mathrm{ep},1} = 1.80\ \mathrm{s}$ | 防止空等死锁（如静音 `1.85 s` 立刻退出） |
| **规则 2** | 说完一句话自然停顿 | 已经吐字（$h_{\mathrm{sp}}$）且尾静音 $s_{\mathrm{trail}} \ge D_{\mathrm{ep},2}$ | $D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$ | 换气 `0.30 s` 不断句，说完 `0.50 s` 快速提交 |
| **规则 3** | 连续不停长独白 | 单句累计时长 $d_{\mathrm{utt}} \ge D_{\mathrm{ep},3}$ | $D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$ | 防止长独白 `12.10 s` 撑爆流式缓存 |

将三条“或”（$\vee$）逻辑规则写成紧凑布尔判定式（其中 $\wedge$ 表示“且”、$\neg$ 表示“否”、$\mathbb{I}[\cdot]$ 在条件成立时取 $1$ 否则取 $0$）：

$$
\mathrm{End}(s_{\mathrm{trail}}, h_{\mathrm{sp}}, d_{\mathrm{utt}}) =
\mathbb{I}\!\left[d_{\mathrm{utt}} \ge D_{\mathrm{ep},3}\right] \;\vee\;
\mathbb{I}\!\left[\neg h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},1}\right] \;\vee\;
\mathbb{I}\!\left[h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},2}\right] \tag{4-6}
$$

> **符号速译**：$s_{\mathrm{trail}}$ 为当前连续尾静音时长（`s`），$h_{\mathrm{sp}} \in \{\text{True},\text{False}\}$ 标示本句是否已吐出至少一个有效字，$d_{\mathrm{utt}}$ 为单句累计时长（`s`），$D_{\mathrm{ep},1/2/3}$ 分别对应无语音超时、出字尾静音与最长独白硬上限（单位均为 `s`）。

![图27 流式分块延迟与识别精度权衡及 RNN-T 与 TDT 跳帧解码步数对比](../figures/fig27_ch05_rnnt_streaming_latency.png)

**三问读懂图 27**：① **左栏 `(a)` 哪种环境更吃前瞻块长？** `X-ASR-zh-en`（160M Zipformer）从 `160 ms` 放宽至离线时，洁净 `LibriSpeech clean` 仅从 `3.49%` 缓降至 `2.56%`，而远场 `WenetSpeech meeting` 从 `10.47%` 骤降至 `7.06%`；② **右栏 `(b)` 跳帧省了多少步？** `25 Hz` 帧率加 `3.5 tok/s` 在 30 秒语音上，标准 RNN-T 需超 `850` 次 Joiner 评估，而 $d_{\max}=4$ 的 TDT 将步数直砍约 `59%`；③ **汇报实时性能须守什么红线？** 须同时注明前瞻块长、尾静音阈值、硬件 SKU 与并发路数。

<a name="sec-4-2-2"></a>

### 4.2.2 上下文热词偏置：提示词稀释、前缀树浅融合与 TCPGen

通用 ASR 遇到联系人姓名、新药名或产品代号时错误率飙升。直接把热词写进 LLM 提示词虽零改动，但词表超过 `100～500` 条后会严重稀释注意力、拖慢首字并诱发热词假阳性。**树约束指针生成器（TCPGen）**（Sun et al., `arXiv:2109.00627`）先把全部热词编成一棵**子词前缀树（Trie）** $\mathcal{T}$——例如热词 `"par"` 与 `"park"` 共享 `p → a → r` 分支；当模型刚说出 `p` 时，树上只有合法后继 `a` 这盏灯亮起，因此指针分布 $P_{\mathrm{ptr}}$ 只把概率集中分配给树上亮灯的候选字。再用可学门控 $p_{\mathrm{gen}}$ 像双路混合水龙头一样，动态混合前缀树指针分布与基座声学模型分布（经典前置路线为 `CLAS` `1808.02480`）。

#### 核心式 5：TCPGen 前缀树指针混合分布（`E04-07`）

$$
P(y_u \mid \mathbf{y}_{<u}, \mathbf{X}, \mathcal{T}) = \left(1 - p_{\mathrm{gen}}\right) P_{\mathrm{ptr}}(y_u \mid \mathbf{y}_{<u}, \mathcal{T}) + p_{\mathrm{gen}}\, P_{\mathrm{base}}(y_u \mid \mathbf{y}_{<u}, \mathbf{X}) \tag{4-7}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathcal{T}$ | 输入 | 由领域热词列表编译而成的子词前缀树（Trie） | 树结构，仅点亮当前前缀下的合法热词后续符号 |
| $p_{\mathrm{gen}}$ | 调控 | 基座生成门控权重（原论文剔除表外指针质量后的补值） | 标量 $\in [0, 1]$，越大越信任基座模型 |
| $P_{\mathrm{ptr}}(\cdot\mid \mathbf{y}_{<u},\mathcal{T})$ | 状态 | 归一化后的前缀树指针分布（无合法后续时退化为纯基座） | 概率分布，仅在热词树亮灯分支上非零 |
| $P_{\mathrm{base}}(\cdot\mid \mathbf{y}_{<u},\mathbf{X})$ | 输入 | 原始 ASR 模型输出的词表概率分布 | 概率分布，覆盖全词表 $\mathcal{V}$ |
| $P(y_u\mid \cdot)$ | 目标 | 融合热词偏置后的最终解码概率，严格保持和为 $1$ | 概率分布，$\sum_{v} P(v) = 1$ |

> **30 秒代入验算（TCPGen 与前缀树浅融合两路对照）**：
>
> 1. **TCPGen 混合概率**：取 `E04-07` 的 5 符号词表 `{0:∅, 1:p, 2:a, 3:r, 4:b}`，设门控 $p_{\mathrm{gen}} = 0.4$、基座概率 `[0.05, 0.15, 0.10, 0.10, 0.60]`、指针概率 `[0, 0.95, 0.05, 0, 0]`。代入式 (4-7) 算热词首字 `'p'`：$P(\text{p}) = (1 - 0.4)\times 0.95 + 0.4\times 0.15 = 0.57 + 0.06 = \mathbf{0.63}$，压过基座错词 `'b'` 的 $0.4\times 0.60 = 0.24$，全词表 `[0.02, 0.63, 0.07, 0.04, 0.24]` 求和严格为 **`1.0`**。
> 2. **无参数前缀树浅融合 + 失败回滚**：在无需重训的 CTC / RNN-T 浅融合里，每命中热词树的一步就在对数概率上加一次奖分 $\beta_{\mathrm{hw}}$（即 $s(y_u) = \ln P_{\mathrm{base}}(y_u) + \beta_{\mathrm{hw}}$；一旦中途跳出树就立刻退还预支分）。走通 3 字符热词 `"par"` 累计加分 $3\beta_{\mathrm{hw}}$，要跟普通词与热词的声学对数概率差 $\ln(P_{\text{b}}/P_{\text{p}})$ 比大小：取 $\beta_{\mathrm{hw}}=0.5$ 时总加 `1.5`，既大于含糊音首帧声学差 $\ln(0.48/0.38) \approx 0.2336$ 救回 `"par"`，又小于清晰 `"bar"` 的声学差 $\ln(0.89/0.04) \approx 3.1023$ 保持零误触发；若拉高到 $\beta_{\mathrm{hw}}=2.0$（总加 `6.0 > 3.1023`），就会把清晰 `"bar"` 篡改成热词 `"par"`。

<details data-pdf-mode="open-compact"><summary>扩展阅读：大词表检索增强偏置、强化学习校准与流式 CTC 检词</summary>

1. **图神经前缀树与大词表检索**：`TCPGen-GNN`（`2207.00857`）为前缀树节点注入图编码增强多步前瞻；当热词库扩展至数千条时，Kong 等（`2512.21828`）先用跨模态检索器 `GLCLAP` 从词库召回音频相关的前 $K$ 个热词送入提示，再借 GRPO（第 13 章）联合优化热词命中与通用 WER。
2. **流式 CTC 检词**：`arXiv:2605.18222` 在流式分块间延续未完结关键词路径、仅提交稳定片段，可低开销挂载于 CTC 或 RNN-T 管线。

</details>

> **失效边界**：提示词塞入超过 `500` 条热词会引发注意力稀释；浅融合权重总加分超过正常非热词的声学对数似然差时，会把清晰发音的普通词强制改写为热词（假阳性）。

<a name="sec-4-2-3"></a>

### 4.2.3 `[★★ 进阶选读]` 静音幻觉机理、注意力探针与幻觉空间投影

**Careless Whisper**（`arXiv:2402.08021`，ACM FAccT 2024）审计发现，Whisper 在含长停顿语音上约 `1%` 的转写出现凭空捏造短语，其中约 `38%` 属明确有害内容。**Calm-Whisper**（`arXiv:2505.12969`）定位出 Whisper-large-v3 解码器 20 个自注意力头中的 3 个异常头（1、6、11 号）：联合屏蔽可将 UrbanSound8K 静音幻觉率由 `99.97%` 压至 `24.10%`（但 LibriSpeech `test-clean` 词错率由 `2.12%` 升至 `3.57%`，改用平衡数据局部微调这 3 个头可保住正常识别精度）。

除前端串联神经 VAD（Silero / FSMN-VAD / FireRedVAD）与关闭噪声段历史续写外，推理期可通过两道完全不同功能的数学防线主动拦截——先装一台**注意力报警器（探针）**盯住模型是不是“没在听音频”，再配一把**隐状态手术刀（正交投影）**把胡言乱语方向直接切除：

- **第一道防线：注意力监控报警器（Waldendorf 等，Findings ACL 2026）**。正常听写时，解码器会把 `80%` 以上的注意力集中盯在正在念的那 1～2 帧音频上（音频总权重高、分布尖锐即熵低）；一旦陷入静音幻觉，模型根本不看音频了（音频总权重暴跌至 `0.12`），剩下的一点点注意力像漫无目的的眼神一样均匀撒在所有音频帧上，归一化熵瞬间顶到天花板 `1.0`：

$$
\mathrm{AUDIORATIO} = \sum_{j \in \mathcal{A}} w_j, \qquad
\mathrm{AUDIOENTROPY}_{\mathrm{norm}} = -\frac{1}{\ln |\mathcal{A}|}\sum_{j \in \mathcal{A}} \frac{w_j}{\mathrm{AUDIORATIO}} \ln \frac{w_j}{\mathrm{AUDIORATIO}}
$$

式中 $\mathcal{A}$ 为解码器可见的音频帧索引集，$w_j$ 为第 $j$ 帧音频上的注意力权重。

- **第二道防线：正交补投影“扣影子”手术刀（`arXiv:2609.04561`）**。几何直觉非常简单：离线先向模型输入一批纯静音标定音频，把模型胡言乱语时的隐状态主方向提取成一组两两垂直的单位方向轴 $\mathbf{U}$；上线推理时，每来一个解码隐状态 $\mathbf{h}$，先算出它在胡言乱语方向上的投影影子 $\mathbf{U}(\mathbf{U}^\top\mathbf{h})$，再从 $\mathbf{h}$ 里把这个影子直接减掉。剩下的向量 $\mathbf{h}'$ 与胡言乱语轴严格垂直（夹角 $90^\circ$，内积 $\mathbf{U}^\top\mathbf{h}' = \mathbf{0}$），既清零幻觉分量又完好保留垂直方向的真实语音信息。两道防线合并记作式 (4-8)：

$$
\begin{aligned}
\mathrm{AUDIORATIO} &= \sum_{j \in \mathcal{A}} w_j, \qquad
\mathrm{AUDIOENTROPY}_{\mathrm{norm}} = -\frac{1}{\ln |\mathcal{A}|}\sum_{j \in \mathcal{A}} \frac{w_j}{\mathrm{AUDIORATIO}} \ln \frac{w_j}{\mathrm{AUDIORATIO}}, \\
\mathbf{P}_{\perp} &= \mathbf{I}_d - \mathbf{U}\mathbf{U}^\top, \qquad \mathbf{h}' = \mathbf{P}_{\perp}\mathbf{h} = \mathbf{h} - \mathbf{U}\!\left(\mathbf{U}^\top\mathbf{h}\right)
\end{aligned} \tag{4-8}
$$

> **符号速译**：$\mathcal{A}$ 为解码器可见音频键索引集，$w_j$ 为第 $j$ 个音频键的注意力权重；$\mathbf{U} \in \mathbb{R}^{d \times r}$（$\mathbf{U}^\top\mathbf{U}=\mathbf{I}_r$）为由纯静音标定差分矩阵经奇异值分解抽出的一组 $r$ 维单位正交幻觉轴；$\mathbf{P}_\perp$ 为“减去影子”的投影矩阵（连续投影两次结果不变，即 $\mathbf{P}_\perp^2=\mathbf{P}_\perp$，且幻觉方向分量彻底归零 $\mathbf{U}^\top\mathbf{h}'=\mathbf{0}$）；$\mathbf{h},\mathbf{h}' \in \mathbb{R}^d$ 为去毒前后的解码层隐状态。

> **10 秒 2D 投影手算**：设水平轴为纯静音幻觉方向 $\mathbf{u}=(1,0)^\top$，竖直轴为真实语音方向，当前解码隐态 $\mathbf{h}=(3,4)^\top$。按式 (4-8) 先算沿幻觉轴的影子 $\mathbf{u}(\mathbf{u}^\top\mathbf{h}) = (1,0)^\top \cdot 3 = (3,0)^\top$，再从原向量减去影子：$\mathbf{h}' = (3,4)^\top - (3,0)^\top = \mathbf{(0,4)^\top}$——水平幻觉分量从 `3` 精准归零，竖直语音分量 `4` 丝毫无损。

在 `E04-08` 中，正常语音帧的 $\mathrm{AUDIORATIO}=0.84$、归一化熵 `0.7076`；静音坍缩帧的 $\mathrm{AUDIORATIO}$ 骤降至 `0.12`、归一化熵触顶 `1.0000`。在非语音基准上，全程与门控投影将平均幻觉率分别相对压低 `92.21%` 与 `88.05%`（门控版在 LibriSpeech 上仍有 `0.33～4.39` 个百分点 WER 代价；另一路线借稀疏自编码器引导编码器 `2606.07473`，见第 7 章）。`E04-08` 正交构造下，秩 2 投影将幻觉能量由 `2.4620` 精准清零至 `0.0`，正交语音能量保留 `100.0%`。

**试听对比（真实录音母源 + LibriVox 朗读基线，试听前请先调低音量）**：下方前 3 段由 [`generate_ch05_audio.py`](../codes/chapters/ch05/examples/generate_ch05_audio.py) 基于真实英语男声（`en_male_clean.wav`）与真实咖啡馆背景人声（`env_cafe_babble_real.wav`）以统一导出增益 `1.0047` 生成（全段带噪 SNR `5.00 dB`，活动语音窗内约 `6.00 dB`），后 2 段取自 LibriVox `sestinas_1808_librivox` 真实朗读（Public Domain Mark 1.0，详见 [`MANIFEST.json`](../assets/audio/real_voice/MANIFEST.json)）。

> **三步对比听法**：① **先听洁净基线**：播 `ch05_clean_speech_sim.wav`，记住 `0.10–2.46 s` 内 5 段男声起音与干净静音间隙；② **切至带噪与静音触发**：先播 `ch05_noisy_snr5_sim.wav` 听 `+5 dB` 咖啡馆人声如何淹没轻辅音，再切 `ch05_silence_halluc_trigger.wav` 紧盯 **`0.56–2.56 s`** 长达 `2.00 s` 的低电平底噪尾段，对比两段 LibriVox 真人连读弱读；③ **对照式号与参数**：静音尾段正是式 `(4-8)` 中 $\mathrm{AUDIORATIO}$ 跌至 `0.12`、归一化熵顶到 `1.0` 触发 AED 失锚幻觉的声学现场，需靠前端 VAD 门控与式 `(4-8)` 正交投影拦截。

| 试听音频（16 kHz 单声道） | 电平 / 来源许可 | 听辨焦点与声学挑战 |
|---|---|---|
| [ch05_clean_speech_sim.wav](../codes/chapters/ch05/audio/ch05_clean_speech_sim.wav) | $-17.10$ / $-2.46\ \mathrm{dBFS}$（真实男声，增益 `1.0047`） | `0.10–2.46 s` 含 5 段清晰真实男声窗（$f_0\approx 122\ \mathrm{Hz}$），辅音起音与干净间隙清晰可辨 |
| [ch05_noisy_snr5_sim.wav](../codes/chapters/ch05/audio/ch05_noisy_snr5_sim.wav) | $-15.89$ / $-1.41\ \mathrm{dBFS}$（真实男声 + 咖啡馆底噪，$+5.00\ \mathrm{dB}$ SNR） | 留意真实多人背景喧闹如何填满间隙、掩蔽轻辅音起音与高频共振峰 |
| [ch05_silence_halluc_trigger.wav](../codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav) | $-20.84$ / $-2.47\ \mathrm{dBFS}$（真实短语音 + 长静音触发） | 仅 `0.08–0.56 s` 为真实语音，随后 `2.00 s` 仅剩 `-46.69 dBFS` 低通咖啡馆房间环境底噪，模拟 AED 失锚幻觉区 |
| [rv_001_80.wav](../assets/audio/real_voice/rv_001_80.wav) | `sestinas_001` 偏移 `80 s`（PD Mark 1.0） | 真实连读、辅音弱化与呼吸停顿，考验无语言模型 CTC 贪心解码边界 |
| [rv_002_20.wav](../assets/audio/real_voice/rv_002_20.wav) | `sestinas_002` 偏移 `20 s`（PD Mark 1.0） | 非重读功能词弱读与语速微变，依赖上下文语言模型先验消歧 |

![图28 流式部分结果稳定器闪烁抑制与滞后权衡及噪声 ASR 置信度校准可靠性曲线](../figures/fig28_ch05_post_asr_stabilizer.png)

**三问读懂图 28**：① **左栏 `(a)` 稳定器为何几乎不拖慢字幕？** 无稳定器（`W=1`）闪烁率高达 `24.3%`；`W=4, k=2`（`sherpa-asr-mic` 配置）仅付 `50 ms` 平均滞后就把闪烁压到 `3.0%`；② **右栏 `(b)` 红阴影暴露了什么风险？** 噪声下未校准 ASR 严重过自信（`ECE = 0.110`），报出 `0.85` 高置信时真实正确率仅约 `0.65`，极易诱发下游 Agent 误调用工具；③ **绿虚线有何改善？** 选择性温度校准将 `ECE` 压缩超 `13×` 至 `0.008`，重新贴紧完美对角线 $y = x$。

<a name="sec-4-2-4"></a>

### 4.2.4 后 ASR 文本层：LCP 稳定器、DF-ASR 语义感知 ITN 与叠字清洗

ASR 输出与下游大语言模型之间存在一层轻薄却决定体验的**后 ASR 文本层**，它与第 5 章 §5.3 的 Pre-TTS 文本前端（G2P）互为逆变换，负责把抖动、口语化的识别流规整为单调、可读且语义安全的书面文本。

流式识别逐帧刷新时，刚上屏的字常被下一帧推翻重写（即**字幕闪回**）。工程界采用**最长公共前缀（LCP）稳定器（LocalAgreement-$n$）**把字幕切成两段：左边“已提交区 $\mathbf{c}_t$”铁板一块绝不反悔，右边“预览尾区”允许随新帧自由改写。它的规则用人话讲只有三步：① 收集三个候选（保留上一步旧提交 $\mathbf{c}_{t-1}$、滑窗里票数达到 $m_{\mathrm{vote}}$ 的完整句子、滑窗攒满 $W$ 条后所有句子的最长公共开头）；② 剔除任何敢推翻旧提交的候选（符号 $\mathbf{c}_{t-1} \preceq \mathbf{p}$ 的意思就是“$\mathbf{p}$ 必须以旧提交 $\mathbf{c}_{t-1}$ 为开头”）；③ 从剩下的合规候选里挑最长的那条落盘锁死。

#### 核心式 6：流式部分假设单调 LCP 稳定器（`E04-09`）

$$
\mathbf{c}_t = \arg\max_{\mathbf{p} \in \mathcal{C}_t,\; \mathbf{c}_{t-1} \preceq \mathbf{p}} |\mathbf{p}|, \qquad
\mathcal{C}_t = \left\{\mathbf{c}_{t-1}\right\} \cup \left\{\mathbf{s} : \mathrm{cnt}_W(\mathbf{s}) \ge m_{\mathrm{vote}}\right\} \cup \left\{\mathrm{LCP}(\mathcal{Q}_t) : |\mathcal{Q}_t| = W\right\} \tag{4-9}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathcal{Q}_t,\ W$ | 输入 | 最近 $W$ 步原始流式假设组成的滑动队列及其窗长 | 队列长度 $\le W$，常用 $W \in \{2, 4\}$ |
| $\mathrm{cnt}_W(\mathbf{s}),\ m_{\mathrm{vote}}$ | 调控 | 完整字符串 $\mathbf{s}$ 在滑窗内精确出现的次数与提前提交票数门槛 | 整数，$1 \le m_{\mathrm{vote}} \le W$；$W=m_{\mathrm{vote}}=2$ 即 `LocalAgreement-2` |
| $\mathrm{LCP}(\mathcal{Q}_t)$ | 状态 | 滑窗内全部假设按字符对齐的最长公共前缀（空格计入字符） | 字符串，须满窗 $\lvert \mathcal{Q}_t\rvert =W$ 才纳入候选 |
| $\mathbf{c}_{t-1} \preceq \mathbf{p}$ | 调控 | 前缀包含约束（意为“$\mathbf{p}$ 必须以旧提交 $\mathbf{c}_{t-1}$ 开头，不可反悔”） | 保证已提交区回退次数恒为 `0` |
| $\mathbf{c}_t$ | 目标 | 第 $t$ 步落盘锁死的已提交前缀（同长按票数与新近度择优） | 单调递增字符串，滞后上界 $(W-1)\Delta t_{\mathrm{hop}}$（$\Delta t_{\mathrm{hop}}$ 为刷新间隔，单位 `s`） |

> **30 秒手算验算（5 步演进表）**：用 `LocalAgreement-2`（$W=2, m_{\mathrm{vote}}=2$）追踪 5 步真实流式抖动，一眼看清第 3 步识别抖动成错字时，已提交区如何纹丝不动实现零回退（在 `E04-09` 的 11 步轨迹上，$W=4, m_{\mathrm{vote}}=2$ 将原始流 `4` 次回退、`7` 字擦除全部清零）：

| 步数 $t$ | 收到原始字幕 | 滑窗队列 $\mathcal{Q}_t$（$W=2$） | 公共前缀 $\mathrm{LCP}$ | 已提交区 $\mathbf{c}_t$ | 预览尾 |
|---|---|---|---|---|---|
| $t=1$ | `今天` | `[今天]`（未满窗） | — | `""` | `今天` |
| $t=2$ | `今天天` | `[今天, 今天天]` | `今天` | **`今天`**（前移） | `天` |
| $t=3$ | `今天甜气`（抖动） | `[今天天, 今天甜气]` | `今天` | **`今天`**（**零回退**） | `甜气` |
| $t=4$ | `今天天气`（恢复） | `[今天甜气, 今天天气]` | `今天` | **`今天`** | `天气` |
| $t=5$ | `今天天气不` | `[今天天气, 今天天气不]` | `今天天气` | **`今天天气`**（前移） | `不` |

<details data-pdf-mode="open-compact"><summary>工程细则：DF-ASR 语义感知 ITN、标点保真与中文叠字白名单（E04-10、E04-11）</summary>

1. **语义感知逆文本归一化（ITN）与 `FORBID-ITN` 护栏**：传统 WFST 规则引擎（WeTextProcessing / NeMo Sparrowhawk）容易误伤成语和约数。**DF-ASR**（`2609.02901`）划分 `REQUIRE-ITN`（日期、金额、百分比、时刻）与 `FORBID-ITN`（`"三五个人"`、`"一心一意"`、`"万一"`）双协议：`E04-11` 中朴素转换器把 `"三五个人花了三百五十元"` 错改为 `"35个人花了350元"` 并破坏 3 处禁转词，加占位符护栏后双指标同达 `100%`。实时流式增量 ITN 见 Read-Tag-Write 方案（`2610.19492`）。
2. **逐字口语保真与叠字清洗**：临床听写与口语评测常需保留填充词与口吃，**CrisperWhisper**（`2408.16589`；v2.0 `2607.18934`）支持可控逐字时间戳（注意 `L21`：代码 MIT，标准权重限非商用）。对流式切缝产生的非法口吃（`"我我我想想查查电电脑"`），配 `SAFE_REDUPLICATION_CHARS` 白名单（放行 `"爸爸/妈妈/慢慢/看看/谢谢"` 压至 2 字，其余压至 1 字），`E04-10` 精准复原为 `"我想想查电脑，看看爸爸妈妈慢慢走，谢谢！"`。
3. **跨章桥接**：本节与 §4.1 建立的 CTC 前后向格点直接支撑[第 5 章 §5.4.3](05_tts-speech-generation.md#sec-5-4-3) 的无切分发音评测 `GOP-SF`（`2507.16838`，`E05-17`）。

</details>

> **失效边界**：对英文等空格分词文字，纯字符级 LCP 易把正在输入的词拦腰截成残词（如 `"today t"`），工程须回退对齐到前一个空格（词级 LocalAgreement）；此外，缺乏 `FORBID-ITN` 护栏或叠字白名单会系统性误改成语与合法重叠词。

![图105 二维 RNN-T 格点与 TDT 跳帧转移及流式防闪烁稳定器与三规则端点架构示意](../figures/fig105_concept_rnnt_lattice_stabilizer.png)

**三问读懂图 105**：① **左栏 `(a)` 如何印证 §4.1.2–4.1.3？** 在 0-based 二维格点 `"你 / 好 / 啊"` 上，砖红 RNN-T 走 `8` 步阶梯，青绿 TDT 沿 `(你,d=1)→(好,d=2)→(啊,d=2)` 仅用 `3` 条斜弧跨帧直达（补 1 步退出吸收帧）；② **右栏 `① → ②` 如何清理流式脏文本？** 4 帧 LCP 滑窗先抹平单帧抖动，中文口吃清洗器再按白名单去口吃、保叠词；③ **底部 `③` 与式 (4-6) 如何对应？** 无词 `1.8 s`、出词 `0.45 s` 与句长 `12.0 s` 三规则任意命中即落盘提交 `[final]`。

<a name="sec-4-2-5"></a>

### 4.2.5 多语种句内语码转换（Code-Switching）、BPE 膨胀与混合错误率

中英日常混说（如 `"我们明天 sync 一下这个 PR 的 timeline"`）与全球低资源多语种部署面临双重陷阱：其一是**静态 BPE 生育率 $\Phi_L$ 膨胀**——所谓“生育率”，直白说就是**平均 1 个词被子词切分器切碎成几段子词**（英语约 `1.25` 段，低资源约鲁巴语会被切碎成 `3.80` 段，导致文本序列猛涨、声文比例坍塌）；其二是**单语语言模型先验劫持**（解码器把嵌入英文词强行改写成中文谐音字）。

我们分四把独立标尺来量化并化解句内语码切换失真——先逐一把它们拆开看懂，再汇成总表式 (4-10)：

- **标尺 1–2 · 声文 token 长度比 $\rho_{\mathrm{a/t}}(L)$ 与语码混合指数 `CMI`**：前者用每秒音频帧数 $f_r$ 除以每秒文本子词数 $r_w\Phi_L$，衡量声学流与文本流的步调配比；后者用“非主语种词占比”衡量一句里混说有多严重（单语句 `CMI = 0%`，双语五五开达到 `50%`）：

$$
\rho_{\mathrm{a/t}}(L) = \frac{f_r}{r_w\,\Phi_L}, \qquad
\mathrm{CMI} = 100 \times \left(1 - \frac{\max_{l} w_l}{N_{\mathrm{tot}} - u_{\mathrm{ind}}}\right)
$$

式中 $f_r$ 为离散语音帧率（`Hz`），$r_w$ 为语速（词/秒），$\Phi_L$ 为平均每词切出的子词段数，$N_{\mathrm{tot}}$ 为句总词数，$u_{\mathrm{ind}}$ 为标点数字数，$w_l$ 为语种 $l$ 的词数。

- **标尺 3–4 · 帧级语种对齐打分 $s_{\mathrm{LAL}}$ 与混合错误率 `MER`**：解码时挂一个帧级语种预测头产出当前帧语种 $\hat{l}_{t(u)}$，放宽单语语言模型对异语嵌入词的惩罚；评测中英混说时不再按空格粗暴切分，而是对中文逐字、英文逐词统一算编辑距离（即 `MER`）。四项指标合并汇总为式 (4-10)：

$$
\begin{aligned}
\rho_{\mathrm{a/t}}(L) &= \frac{f_r}{r_w\,\Phi_L}, \qquad
\mathrm{CMI} = 100 \times \left(1 - \frac{\max_{l} w_l}{N_{\mathrm{tot}} - u_{\mathrm{ind}}}\right), \\
s_{\mathrm{LAL}}(y_u) &= \ln P_{\mathrm{ac}}(y_u \mid \mathbf{X}) + \gamma \ln P_{\mathrm{LM}}\!\bigl(y_u \mid \mathbf{y}_{<u},\ \hat{l}_{t(u)}\bigr), \qquad
\mathrm{MER} = \frac{N_{S,\mathrm{zh+en}} + N_{D,\mathrm{zh+en}} + N_{I,\mathrm{zh+en}}}{N_{\mathrm{char,zh}} + N_{\mathrm{word,en}}}
\end{aligned} \tag{4-10}
$$

> **符号速译**：$f_r$ 为离散语音帧率（`Hz`），$r_w$ 为语速（词/秒），$\Phi_L$ 为语种 $L$ 平均每词切出的子词段数；$N_{\mathrm{tot}}$ 为句总词数，$u_{\mathrm{ind}}$ 为标点数字数，$w_l$ 为语种 $l$ 词数；$P_{\mathrm{ac}}(y_u\mid\mathbf{X})$ 与 $P_{\mathrm{LM}}(y_u\mid\mathbf{y}_{<u},\hat{l}_{t(u)})$ 分别为第 $u$ 步声学模型概率与语种条件语言模型概率，$t(u)$ 为第 $u$ 个输出 token 对应的对齐声学帧索引，$\hat{l}_{t(u)}$ 为该帧的语种预测标签，$\gamma \ge 0$ 为语言模型融合权重；$N_{\mathrm{char,zh}}, N_{\mathrm{word,en}}$ 为参考句中文字数与英文词数。

在 `E04-19` 中（$f_r = 12.5\ \mathrm{Hz},\ r_w = 3.0$ 词/秒），约鲁巴语（$\Phi=3.80$）相对英语（$\Phi=1.25$）膨胀 `3.04×`，声文比由 `3.3333` 骤压至 `1.0965`（8 词中英混说 5 中 3 英 $\mathrm{CMI}=37.5\%$、声文比 `2.1368`）。再把嵌入词 `sync`（声学分 `-1.20`）与中文谐音（声学分 `-2.60`）在 $\gamma = 0.65$ 下逐项代入 $s_{\mathrm{LAL}}$ 验算翻盘过程：

- **锁死单语中文先验（`-5.40` vs `-1.40`）**：`sync` 总分为 $-1.20 + 0.65\times(-5.40) = \mathbf{-4.710}$，谐音总分为 $-2.60 + 0.65\times(-1.40) = \mathbf{-3.510}$，得分边际 $-4.710 - (-3.510) = \mathbf{-1.200}$，`sync` 落败并被误改成谐音字。
- **接入帧级语种头 LAL（`-2.10` vs `-2.40`）**：`sync` 总分为 $-1.20 + 0.65\times(-2.10) = \mathbf{-2.565}$，谐音总分为 $-2.60 + 0.65\times(-2.40) = \mathbf{-4.160}$，得分边际跃升至 $-2.565 - (-4.160) = \mathbf{+1.595}$（净增 `+2.795`），`sync` 翻盘获胜。

评测时若误用纯空格切词 WER 评测 `"请帮我 review 这份 latency 报告"`（`E04-20`），无空格汉字粘连会把单个错词的真实 **`MER = 22.22%`** 虚高 `2.7×` 成 **`WER = 60.00%`**。

![图80b 三语种 12.5 Hz 音频与 BPE 文本 token 长度比及 LAL 声学语种对齐边际翻转](../figures/fig80b_ch18_codeswitch_bpe_lal.png)

**三问读懂图 80b**：① **左栏 `(a)` 揭示了什么结构隐患？** 约鲁巴语 `3.04×` BPE 碎片化将声文长度比压低三倍，直接击穿按英语硬编码的多模态交错步调；② **右栏 `(b)` 帧级 LAL 如何救回英文词？** 无 LAL 时得分边际 `-1.20` 跌入浅红谐音误改区，接入帧级语种头后松绑先验翻正至 `+1.595`；③ **边界在哪？** 面对 `"PR"`、`"bug"` 等单音节借词，1～2 帧的语种检测滞后仍可能错失切点。相关语码语料与评测基准包括 `ASCEND`（`2112.06223`）、`CS-Dialogue`（`2502.18913`）、`SwitchLingua / SAER`（`2506.00087`）与 `FLEURS`（`2205.12446`），完整分表见课程站 [`ecosystem.html`](../site/ecosystem.html)。

---

<a name="sec-4-3"></a>

## 4.3 `[★★ 进阶选读]` 语音翻译、同声传译与等时配音

跨语种实时交流要求把源语音译为目标文本（**S2TT**）或目标语音（**S2ST**），并在发言未结束时边听边译（**同声传译**）。传统 `ASR → MT → TTS` 三级级联既会产生不可逆误差传播、剥离说话人音色韵律，又因三段缓冲串联把延迟推上 `3～5 s`。现代端到端同传分化出两条主线：**UnitY2 离散单元路线**（Meta `SeamlessM4T v2 / SeamlessStreaming`）与**多流延迟自回归路线**（Kyutai `Hibiki` 在单主干内以 `80 ms` Mimi 帧并行推进源音、目标文本与错开 2 帧 = `160 ms` 的目标语音流）。

<a name="sec-4-3-1"></a>

### 4.3.1 级联瓶颈与端到端同传时序对照

```text
三级级联 : [===== 等整句 ASR (1.5s) =====]──▶[MT (0.8s)]──▶[TTS 起播 (0.9s)]   总滞后 3~5 s
多流同传 : 源音频流  [a1][a2][a3][a4][a5]... (80 ms/步)
          目标文本      [t1][t2][t3][t4]... (边听边译)
          目标语音          [y1][y2][y3]... (码本错位 2 帧 = 160 ms，直出保声纹译音)
```

<a name="sec-4-3-2"></a>

### 4.3.2 Wait-$k$ 策略、AL 负延迟漏洞与 LAAL 精确推导

同声传译每步都面临二元抉择：继续听（`READ`）换确定性，还是立刻说（`WRITE`）压延迟。经典固定策略 **Wait-$k$**（`arXiv:1810.08398`）先静听 $k$ 块源语，随后按“吐一词、听一块”的节奏跟读，也就是在吐第 $t$ 个目标词时，最多只能看到前 $g_{\mathrm{wait}\text{-}k}(t) = \min(t+k-1, |\mathbf{X}|)$ 块源音频。面对 SOV（日/德/韩，动词在句尾）译向 SVO（英/中，动词在句首后）时，$k$ 太小会陷入动词盲区，太大又拉爆首词延迟。

更微妙的是如何公平量出“模型到底慢了几秒”。设想一位**理想匀速节拍器译员**：从第 $0$ 秒起，他以恒定速率 $\gamma^*$ 匀速开口，说出第 $t$ 个目标词的时刻恰好是 $(t-1)/\gamma^*$（第 1 词在 $0\ \mathrm{s}$、第 2 词在 $1/\gamma^*\ \mathrm{s}$）。那么真实模型吐第 $t$ 词的时间 $d(t)$ 减去 $(t-1)/\gamma^*$，就是真实模型比匀速译员多等了几秒。但这里有两个必须堵住的漏洞：第一，**源句刚听完时必须“停表”**（记为截断步 $t_{\mathrm{cut}}(|\mathbf{X}|)$），因为源句放完后模型会把剩下的半句话一口气倒出来，如果不截断，后面 $d(t)$ 锁死在 $|\mathbf{X}|$ 而 $(t-1)/\gamma^*$ 还在涨，会把平均滞后越拉越低；第二，经典 `AL` 只用单一长度算 $\gamma$，容易被啰嗦过生成或偷懒欠生成刷出荒谬负延迟，**长度自适应平均滞后（LAAL）**（Papi et al., `arXiv:2206.05807`）改取假设与参考长度之大者定斜率 $\gamma^*$，彻底封堵长度作弊。

#### 核心式 7：Wait-$k$ 调度与长度自适应平均滞后 LAAL（`E04-12`、`E04-13`）

$$
\begin{aligned}
g_{\mathrm{wait}\text{-}k}(t) &= \min\!\left(t + k - 1,\; |\mathbf{X}|\right), \qquad
P(\mathbf{y} \mid \mathbf{X}) = \prod_{t=1}^{|\mathbf{y}|} P\!\left(y_t \;\middle|\; \mathbf{y}_{<t},\, \mathbf{x}_{\le g(t)}\right), \\
\gamma^* &= \frac{\max\!\left(|\mathbf{y}|,\, |\mathbf{y}^*|\right)}{|\mathbf{X}|}, \qquad
\mathrm{LAAL}(\mathbf{X}, \mathbf{y}, \mathbf{y}^*) = \frac{1}{t_{\mathrm{cut}}(|\mathbf{X}|)} \sum_{t=1}^{t_{\mathrm{cut}}(|\mathbf{X}|)} \left( d(t) - \frac{t - 1}{\gamma^*} \right)
\end{aligned} \tag{4-11}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $k,\ g(t)$ | 调控 | 固定先听步数 $k$ 与吐第 $t$ 个目标词时已读入的源前缀长度 | 正整数；$g(1)=k$，封顶于总块数 $\lvert \mathbf{X}\rvert $ |
| $d(t)$ | 状态 | 输出第 $t$ 个目标词时累计已消耗的源语音时长 | 秒（`s`）或源词块数，单调非降 |
| $\lvert \mathbf{y}\rvert ,\ \lvert \mathbf{y}^*\rvert ,\ \lvert \mathbf{X}\rvert $ | 输入 | 生成译文长度、参考译文长度与源音频总时长 | 词/子词数、词/子词数、秒或块数 |
| $\gamma^*,\ (t-1)/\gamma^*$ | 调控 | 长度自适应节拍速率，以及理想匀速译员说出第 $t$ 词的时刻 | $\gamma^* = \max(\gamma_{\mathrm{hyp}}, \gamma_{\mathrm{ref}})$（词/秒）；时刻单位 `s` |
| $t_{\mathrm{cut}}(\lvert \mathbf{X}\rvert )$ | 调控 | 首次读满源句的“停表”截断步 $\min\{t : d(t) \ge \lvert \mathbf{X}\rvert \}$（防句末倾倒刷分） | 正整数，若未读满则取 $\lvert \mathbf{y}\rvert $ |
| $\mathrm{LAAL}$ | 目标 | 相对自适应匀速译员的平均滞后时长（越低越实时） | 秒（`s`），需配 `BLEU` / `BLASER 2.0` 共看 |

> **30 秒手算验算**：先看语序盲区（`E04-12`）：6 块日语 SOV 源句（每块 `320 ms`，核心动词在第 `6` 块）译向英语 SVO（动词须在第 `2` 步输出），代入 $g(2)=\min(k+1, 6)$：$k=1, 3$ 时仅见 `2, 4` 块仍在盲区；直到 $k=5$ 才看见第 `6` 块动词，但首词延迟已飙至 $5\times 320 = \mathbf{1{,}600\ \mathrm{ms}}$。再对照 `E04-13`（源长 $|\mathbf{X}|=10\ \mathrm{s}$、参考 $|\mathbf{y}^*|=10$ 词）的三类行为，看旧 `AL` 如何被骗而 `LAAL` 如何纠偏：

| 模型行为场景（$\lvert\mathbf{X}\rvert=10\ \mathrm{s},\ \lvert\mathbf{y}^*\rvert=10$） | 旧 `AL` 读数 | 修正后 `LAAL` | 为什么旧 `AL` 会被骗 |
|---|---|---|---|
| 过生成（$\lvert\mathbf{y}\rvert=20,\ d(t)=0.5t$） | $\mathrm{AL}_{\mathrm{ref}} = \mathbf{-4.25\ \mathrm{s}}$ | **`+0.50 s`**（$\gamma^*=2.0$） | 旧式用参考斜率 `1.0` 比对 `2.0` 词/秒输出，差值越减越负 |
| 欠生成（$\lvert\mathbf{y}\rvert=5,\ d(t)=t$） | $\mathrm{AL}_{\mathrm{hyp}} = \mathbf{-1.00\ \mathrm{s}}$ | **`+1.00 s`**（$\gamma^*=1.0$） | 旧式用假设斜率 `0.5` 把匀速译员拉慢一倍，反显模型“超前” |
| 等长 Wait-3（$\lvert\mathbf{y}\rvert=10,\ t_{\mathrm{cut}}=8$） | **`+3.00 s`** | **`+3.00 s`**（$\gamma^*=1.0$） | 两长度相等时三口径完全重合，无长度失真 |

<details data-pdf-mode="open-compact"><summary>推导证明：均匀发射闭式漏洞证明与成批发射负 LAAL 反例</summary>

设模型以均匀速率 $r$ 吐出 $m=|\mathbf{y}|$ 词，满足 $d(t)=t/r$，代入等差求和得闭式 $\mathrm{AL}(\gamma)=\frac{m+1}{2r}-\frac{m-1}{2\gamma}$。可见只要所用斜率 $\gamma < \frac{m-1}{m+1}r$ 便触发负滞后；LAAL 强制 $\gamma^* = \max(\gamma_{\mathrm{hyp}}, \gamma_{\mathrm{ref}}) \ge r$，彻底封死均匀过/欠生成作弊，保证 $\mathrm{LAAL} \ge 1/r > 0$。但 LAAL 并非恒正——考虑**成批发射反例**：源长 `5 s`、译文与参考各 `5` 词，若第 `1 s` 抢先连发 4 词、第 `5 s` 发末词，逐项差 `[1, 0, -1, -2, 1]` 秒，均值仍为 **`-0.2 s`**（反映真实领先于匀速基准）。

</details>

> **失效边界**：固定 Wait-$k$ 无法兼顾不同语向与句法重排幅度；同时，LAAL 虽封堵长度操纵，但在极端成批抢跑时仍可为负值，单看延迟不看质量会误选幻觉猜测模型。

<a name="sec-4-3-3"></a>

### 4.3.3 自适应读写（AlignAtt / EMMA）与评测体系

与其固定盲等 $k$ 步，自适应策略让模型看清声学对齐再决定开口，主要有两条互补路线。

第一条是**免重训策略 AlignAtt（`2305.11408`，`SimulSeamless` `2406.14177`）**：直接读取离线 AED 交叉注意力平均权重 $\bar{\alpha}_{i,j}$，找峰值帧 $j^* = \arg\max_{1\le j\le J}\bar{\alpha}_{i,j}$；只要 $J - j^* < f$（注意力仍钉在刚进来的末尾 $f$ 帧边缘窗口内）就继续 `READ`，一旦 $J - j^* \ge f$ 立刻 `WRITE`。单权重调 $f$ 即可零训练扫出整条质量-延迟前沿。

> **10 秒 4 帧数值例（设边缘安全窗 $f=2$）**：当前已读入 $J=4$ 帧，若第 $i$ 词的交叉注意力权重为 `[0.05, 0.10, 0.25, 0.60]`，峰值停在最右端 $j^*=4$，距末尾 $J-j^*=4-4=0 < 2$，说明该词声音还没说完，执行 **`READ`**；再多读 2 帧至 $J=6$，注意力权重变为 `[0.03, 0.08, 0.22, 0.55, 0.08, 0.04]`，峰值稳守在 $j^*=4$，距末尾 $J-j^*=6-4=2 \ge 2$，确认音素已说稳，立刻执行 **`WRITE`**。

第二条是**可微单调微调 MMA / EMMA（`1909.12406`、`2312.04515`）**：把整个同传过程想象成**“手指滑行点读”**——翻译第 $i$ 个词时，手指从左向右滑过源音频帧；每滑到第 $j$ 格，模型给出一个硬币停止概率 $p_{i,j} \in [0, 1]$（决定要不要就在此刻停下开写 `WRITE`，否则以 $1-p_{i,j}$ 继续向右滑）。手指能抵达格 $(i,j)$（概率记作 $q_{i,j}$）只有两条来路：**要么在左边一格没停下继续滑过来** $(1-p_{i,j-1})q_{i,j-1}$，**要么上一词刚在同一列写完垂直落下来** $\alpha_{i-1,j}$。抵达后再乘以本格停下的概率 $p_{i,j}$，就是最终落点权重 $\alpha_{i,j} = p_{i,j}q_{i,j}$。原版 MMA 因采用累乘相除写法在 $p=1$ 时会撞出 `0/0` 奇异点，EMMA 用这套纯加乘递推彻底消灭了除法（`SeamlessStreaming` 核心引擎）：

$$
\begin{aligned}
\alpha_{0,1} &= 1, \qquad \alpha_{0,j} = 0\quad (j \ge 2), \\
q_{i,1} &= \alpha_{i-1, 1}, \qquad
q_{i,j} = \left(1 - p_{i, j-1}\right) q_{i, j-1} + \alpha_{i-1, j}\quad (j \ge 2), \qquad
\alpha_{i,j} = p_{i,j}\, q_{i,j}
\end{aligned} \tag{4-12}
$$

> **符号速译**：$i, j$ 分别索引目标词与源音频帧（边界初值 $\alpha_{0,1}=1,\ \alpha_{0,j}=0\ (j \ge 2)$ 表示译第 $1$ 词前手指停在第 $1$ 源帧）；$p_{i,j} \in [0,1]$ 为译第 $i$ 词滑到源帧 $j$ 时立刻 `WRITE` 的停止概率；$q_{i,j}$ 为决定停不停前手指抵达格 $(i,j)$ 的总概率；$\alpha_{i,j}$ 为最终期望对齐权重（行和 $\sum_j \alpha_{i,j} \le 1$）。

以 `E04-14` 首行含零项 $p_{1,:} = [0,\, 0.8,\, 0.5,\, 0.9]$ 与初值 $\alpha_{0,:} = [1, 0, 0, 0]$ 逐格手算（全程只加不除、零 `0/0` 风险）：

| 源帧 $j$ | 停止概率 $p_{1,j}$ | 抵达概率 $q_{1,j} = (1-p_{1,j-1})q_{1,j-1} + \alpha_{0,j}$ | 对齐权重 $\alpha_{1,j} = p_{1,j}\,q_{1,j}$ |
|---|---|---|---|
| $j=1$ | $0.0$ | $q_{1,1} = \alpha_{0,1} = \mathbf{1.00}$ | $0.0 \times 1.00 = \mathbf{0.00}$ |
| $j=2$ | $0.8$ | $(1 - 0.0)\times 1.00 + 0 = \mathbf{1.00}$ | $0.8 \times 1.00 = \mathbf{0.80}$ |
| $j=3$ | $0.5$ | $(1 - 0.8)\times 1.00 + 0 = \mathbf{0.20}$ | $0.5 \times 0.20 = \mathbf{0.10}$ |
| $j=4$ | $0.9$ | $(1 - 0.5)\times 0.20 + 0 = \mathbf{0.10}$ | $0.9 \times 0.10 = \mathbf{0.09}$ |

首行权重之和为 $0 + 0.80 + 0.10 + 0.09 = \mathbf{0.99}$，剩余 `0.01` 表示手指一直滑出句尾仍未停下的尾部概率。

标准同传评测依托 **SimulEval**（`2007.16193`）统计 `BLEU / AL / DAL / LAAL`，主流平行语料包括 **CoVoST 2**（`2007.10310`）与 **CVSS-C/T**（`2201.03713`）。

在多语修复基准 **FLEURS / FLEURS-R**（`2205.12446`、`2408.06227`）与端到端语音翻译评测中，**BLASER 2.0**（ACL `2024.findings-emnlp.943`）依托 SONAR 多语语义空间直接评估源语音与译语音的语义等价度，摆脱中转 ASR 误差污染。

![图29 Wait-k 策略下的 AL 长度漏洞、LAAL 修正与自适应单调读写质量-延迟前沿对比](../figures/fig29_ch05_s2st_waitk_lagging.png)

**三问读懂图 29**：① **左栏 `(a)` 的红框暴露了什么漏洞？** 译文偏短（$|Y|=0.7|X|$）时旧 `AL_hyp` 在 $k=1,2$ 直接跌破 `0 s` 出现负滞后，偏长时又系统高估；② **绿色菱形线如何纠偏？** LAAL 取 $\max(|Y|,|Y^*|)$ 归一，把短译文拉回与等长基准重合的真实正滞后；③ **右栏 `(b)` 示意了什么权衡？** 在约 `1.5 s` LAAL 处，自适应读写策略在同延迟下显著抬升 BLEU（实测跨系统对比须锁定语向、分词与计时口径）。

<a name="sec-4-3-4"></a>

### 4.3.4 2026-12-25 旗舰同传支柱与等时配音 / 音色保真

截至 `2026-12-25`，同声传译已形成“开源稀疏 MoE / 延迟流 + 商用实时低滞后”格局（历史过渡变体与多语详情折叠并归档于 [`ecosystem.html`](../site/ecosystem.html)）：

| 旗舰同传支柱 | 出处与状态 | 架构与核心特性 |
|---|---|---|
| **Tencent `Hy-SimulMT-30B-A3B`** | Apache-2.0（`2026-10` / `Hy-ASR 3.0` `12-14`） | 开源 30B 总参 / 3B 激活实时 S2S 同声传译稀疏 MoE，兼顾低激活算力与多语同传 |
| **`Qwen3.8-LiveTranslate`** | 阿里云现役实时同传（`2026`） | 面向低延迟音视频场景的实时流式同传服务，配合 Qwen 全模态实时管线 |
| **Google `gemini-4-live-translate`** | GA 商业接口（`2026-12-02`） | 独立于对话版 `gemini-4-live` 的专职实时同传模型，面向多语种流式交互 |
| **Kyutai `Hibiki` / `Hibiki-Zero`** | `2502.03382` / `2602.11072` | 80 ms Mimi 延迟流建模（法英 CVSS-C LAAL `3.4 s`）；Zero 版借 GRPO 免词级对齐降滞后 |
| **`Seed-LiveInterpret 2.0`** | ByteDance, `2507.17527` | 中英双工保声纹同传，RealSI 端到端 FLAL 达中译英 `2.71 s`、英译中 `2.34 s` |
| **Meta `SeamlessM4T v2` / `SeamlessStreaming`** | `2312.05187`（CC-BY-NC-4.0） | UnitY2 非自回归离散单元 + EMMA 动态读写，覆盖约 100 语输入 / 35 语输出 |

<details><summary>扩展阅读：同传思维链 CoT-ST、历史基线与强化学习适配</summary>

- **先转写再翻译的思维链**：`CoT-ST`（`2409.11538`、`2409.19510`）先出源转写再结合声学特征生成译文，6 项任务平均增幅 `2.4 BLEU`；`AudioPaLM`（`2306.12925`）、`StreamSpeech`（`2406.03049`）与 `Canary-1B-v2`（`2509.14128`，CC-BY-4.0 25 欧语）为代表性演进节点；`SimPOTrans / SimEvolve`（`2610.35042`）用两阶段 RL 将离线 ST 适配为同传（注意与文本偏好算法 SimPO 区分）。

</details>

<a name="sec-4-3-5"></a>

### 4.3.5 等时配音与跨语种音色保真

影视配音要求译文开口时长 $D_{\mathrm{tgt}}$ 贴合原画开口窗 $D_{\mathrm{src}}$，即控制**等时比** $\rho_{\mathrm{iso}} = D_{\mathrm{tgt}} / D_{\mathrm{src}} \in [0.90, 1.10]$（代表工作见 `2112.08548`、`2112.08682`、`2302.12979`）。例如英文 `"No smoking"`（`0.7 s`）直译德语 `"Rauchen verboten"` 会拉长至 `1.2 s`（$\rho_{\mathrm{iso}}=1.71$），导致嘴已闭上声音还在播。工程解法需三层协同：在翻译端用长度控制 token 压缩译文字数、精准对齐画面里超过 `300 ms` 的换气停顿槽位，再由合成端控制语速与总帧数（详见第 5 章 `IndexTTS 2` 与第 19 章口型同步）。

跨语种零样本克隆还会遇到**口音泄漏**——拿中文参考音频去合成英文句子时，声线虽像本人，但重音与连读却带着浓重中文腔。化解口音泄漏的核心思路是**属性因子解耦**，把“说了什么词、语调韵律怎么走、谁的嗓音底色”拆进相互独立的表征抽屉（代表路线有 `PRETSSEL`、`FACodec` 与 `Vevo` `2502.07243`），并配合双语盲听与 [S2ST-VoiceEval](https://huggingface.co/liangwenrui/S2ST-VoiceEval) 将“像不像本人”与“口音地不地道”分开打分。普通话声调畸变与中英句内切换问题，可分别回查[第 3 章 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4) 与[§4.2.5](#sec-4-2-5)。

---

<a name="sec-4-4"></a>

## 4.4 `[★★ 进阶选读]` 说话人验证、多说话人日志与重叠语音识别

真实会议与客服场景不仅要听清字，还要回答三件事：是不是注册本人（**说话人验证 SV**）、谁在哪几秒开口（**说话人日志 Diarization**），以及两人抢话重叠时各自说了什么（**多说话人 ASR**）。

<a name="sec-4-4-1"></a>

### 4.4.1 说话人验证：ReDimNet2、ECAPA-TDNN 与 AAM-Softmax 超球面边界

说话人验证将注册音频与测试音频各自压成一条固定维声纹嵌入 $\mathbf{e}_1, \mathbf{e}_2 \in \mathbb{R}^D$，用余弦相似度 $s = \mathbf{e}_1^\top\mathbf{e}_2 / (\|\mathbf{e}_1\|_2\|\mathbf{e}_2\|_2)$ 判定是否同人。2026 年声纹骨干已形成四支主力：**`ReDimNet2` / `ReDimNet2+`**（Palabra AI, `arXiv:2603.11841`，MIT，专攻短长音频通用的可变长度声纹架构，在 VoxCeleb1-O 压至 **`0.287% EER`**）；常青轻量骨干 **ECAPA-TDNN**（`2005.07143`，结合多尺度一维残差分支 `1D Res2Net`、通道注意力加权 `SE` 与按帧重要度加权汇聚的统计池化）；抗噪重叠自监督标杆 **WavLM**（`2110.13900`，兼作 TTS 音色相似度 `SIM-o` 裁判）；以及一站式开源声纹工具链 **WeSpeaker**（`2210.17016`）。

为什么开集核身不能只用普通 Softmax？因为普通 Softmax 把训练集已知人勉强隔开就停手，遇陌生人时类内散布仍过于松散。**加性角度间隔 Softmax（AAM-Softmax / ArcFace）**（`arXiv:1801.07698`）用三步几何约束把同一人的所有语音捏成紧致小团：

1. **先归一化到单位超球面**：把每个说话人嵌入和类别原型都缩成长度 `1`，直接扔掉录音音量和时长带来的模长差异，只比两个向量之间的方向夹角 $\theta_{i,j}$；
2. **给真实类别硬塞角度惩罚 $m$**：在 $[0, \pi]$ 范围内角度越大余弦越小，故意把本尊夹角虚增 $m$（如 `0.2 rad` $\approx 11.5^\circ$），相当于给考题加难度——模型必须把同一人的声音再往原型拉近 $11.5^\circ$ 才能过关；
3. **整体乘以球面半径 $s$**：余弦值顶多落在 $[-1, +1]$，如果不乘 $s \in [16, 32]$ 拉开差距，Softmax 算出的概率分布太平坦、训练梯度根本推不动。

$$
\mathcal{L}_{\mathrm{AAM}} = -\frac{1}{N}\sum_{i=1}^{N} \ln \frac{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right)}{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right) + \sum_{j \ne y_i} \exp\!\left(s\cos\theta_{i, j}\right)}
$$

式中 $\theta_{i,j}$ 为样本 $i$ 与第 $j$ 类原型的夹角，$m > 0$ 为角度惩罚，$s > 0$ 为半径缩放。上线测试时，则用一条可滑动的余弦接受阈值 $\eta$ 把正负样本切开：阈值越严，放进冒认者的**虚警率 $\mathcal{P}_{\mathrm{fa}}(\eta)$** 越低，但把本人拦在门外的**拒真率 $\mathcal{P}_{\mathrm{fr}}(\eta)$** 越高。两条曲线的交点叫**等错误率（EER）**，而按业务误拒/冒认代价加权后的最低总代价叫 **`minDCF`**。训练目标与测试指标合并归档为式 (4-13)：

#### 核心式 8：AAM-Softmax 大角度间隔损失与 EER / minDCF 评估（`E04-15`）

$$
\begin{aligned}
\mathcal{L}_{\mathrm{AAM}} &= -\frac{1}{N}\sum_{i=1}^{N} \ln \frac{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right)}{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right) + \sum_{j \ne y_i} \exp\!\left(s\cos\theta_{i, j}\right)}, \\
\mathrm{EER} &= \mathcal{P}_{\mathrm{fa}}(\eta^*) = \mathcal{P}_{\mathrm{fr}}(\eta^*), \qquad
\mathrm{minDCF} = \min_{\eta}\Big[ C_{\mathrm{miss}}\, P_{\mathrm{tgt}}\, \mathcal{P}_{\mathrm{fr}}(\eta) + C_{\mathrm{fa}}\,(1 - P_{\mathrm{tgt}})\,\mathcal{P}_{\mathrm{fa}}(\eta) \Big]
\end{aligned} \tag{4-13}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $N,\ y_i$ | 输入 | 当前批次样本数与第 $i$ 条样本的真实说话人标签索引 | 正整数 $N \ge 1$；$y_i$ 索引第 $i$ 条样本所属真实说话人原型 |
| $\theta_{i,j}$ | 状态 | 单位化样本嵌入 $\hat{\mathbf{e}}_i$ 与第 $j$ 类原型 $\hat{\mathbf{w}}_j$ 的夹角 | 弧度 $\in [0, \pi]$，$\theta_{i,j}=\arccos(\hat{\mathbf{w}}_j^\top\hat{\mathbf{e}}_i)$ |
| $m,\ s$ | 调控 | 加性角度间隔惩罚与超球面半径缩放因子 | $m > 0$（常用 `0.2 rad` $\approx 11.46^\circ$），$s > 0$（常用 `16～32`） |
| $\eta,\ \eta^*,\ \mathcal{P}_{\mathrm{fa}}(\eta),\ \mathcal{P}_{\mathrm{fr}}(\eta)$ | 状态 | 余弦相似度接受阈值（等错误率交点 $\eta^*$）及对应虚警率与拒真率 | 阈值 $\eta,\eta^* \in [-1, 1]$；比例 $\in [0, 1]$，交点 $\mathcal{P}_{\mathrm{fa}}(\eta^*)=\mathcal{P}_{\mathrm{fr}}(\eta^*)$ 即 $\mathrm{EER}$ |
| $P_{\mathrm{tgt}},\ C_{\mathrm{miss}},\ C_{\mathrm{fa}}$ | 调控 | 真实目标先验概率及拒真/虚警业务代价权重 | 金融核身常取 $P_{\mathrm{tgt}}=0.01$；归一化 $\mathrm{minDCF}_{\mathrm{norm}}$ 以 `1.0` 为平凡基线 |
| $\mathcal{L}_{\mathrm{AAM}}$ | 目标 | 驱动超球面类内紧致、类间留白的训练损失 | 标量 $\ge 0$，$m=0$ 退化为缩放余弦 Softmax |

> **30 秒代入验算**：对照 `E04-15`，在单位圆上放三类原型 `0° / 75° / 180°`，类 0 样本位于 `35°`（$s=16$），自身余弦 $\cos 35^\circ = \mathbf{0.819152}$，另两类夹角为 `40°` 与 `145°`。不加间隔（$m=0$）时 logits 为 `[13.1064, 12.2567, -13.1064]`，损失仅 **`0.355948`**；施加 $m = 0.2\ \mathrm{rad}$（`11.459°`）后，真实类夹角增至 `46.459°`，对应 logit 跌到 `11.0219`（反而低于冒认类 `12.2567`），损失骤增至 **`1.490109`**（未舍入增量 **`+1.134160`**），逼迫网络把同类拉得更紧。在 `E04-15` 的 600 条测试分上全阈值扫描得 **`EER = 2.5%`**（余弦阈值 $\eta^* = 0.5069$）与归一化 **`minDCF = 0.29`**。

<details data-pdf-mode="open-compact"><summary>推导证明：θ + m 超过 π 单调尾保护与归一化 minDCF</summary>

由于 $\cos(\cdot)$ 越过 $\pi$ 会反向递增，当 $\theta_{i,y_i} + m > \pi$ 时工程实现（如 `s2st_waitk_diarize.py`）改用分段线性单调尾 $\cos\theta_{i,y_i} - m\sin(\pi - m)$ 保持全域递减。跨系统对比代价函数时统一除以平凡基线 $\min(C_{\mathrm{miss}}P_{\mathrm{tgt}}, C_{\mathrm{fa}}(1 - P_{\mathrm{tgt}}))$ 得 $\mathrm{minDCF}_{\mathrm{norm}}$，令恒判全拒或全收恰好得 `1.0`。

</details>

> **失效边界**：高安全场景仅看 EER 会掩盖极低虚警区（$\mathcal{P}_{\mathrm{fa}} < 10^{-3}$）的尾部渗漏，须同步约束 `minDCF`；同时短语音（`< 1.5 s`）与跨信道混响会显著拉宽类内角度方差，须采用可变长度训练架构（如 `ReDimNet2`）。

![图 4-SVG-2：AAM-Softmax 二维单位圆角度安全带对比（普通 Softmax 零余量 vs 加性角度惩罚 +m 压紧同类簇）](../figures/svg/svg_ch04_aam_softmax_hypersphere.svg)

*图 4-SVG-2 导读（三步读懂超球面边界）*：① **先看左圆（普通 Softmax）**：两位说话人决策线紧贴中分线、余量为 `0`，陌生人语音很容易擦边闯入；② **再看右圆（AAM-Softmax）**：对真实说话人夹角强加 $+m = 0.2\ \mathrm{rad}$ 惩罚，硬挤出一道红色角度安全带；③ **最后记住结果**：半径放大 $s$ 与角度惩罚 $m$ 联手把本人多条录音压进窄扇区，显著压低冒认虚警率。

<a name="sec-4-4-2"></a>

### 4.4.2 说话人日志四代演进、PIT 置换消歧与 SOT 串行输出

用一段 **4 秒双人插话会议**（对应图 106 顶部）串起所有多说话人路线：`0.0 s` 说话人 A 开口，`1.2 s` 说话人 B 抢话插嘴，两人在 **`[1.2, 2.5] s` 重叠**，`3.0 s` A 接续收尾。难点在于“两条输出轨天生无固定姓名”——模型把 A 和 B 整体对调完全等价，但若按固定通道算交叉熵，正确网络反而会遭到巨额反向梯度。

工程界给出了两条经典解路：**置换不变训练（PIT）**（EEND `1909.05952`、`1909.06247`）把所有 $S!$ 种“给输出轨道重新贴人名标签”的排列方案记为集合 $\mathfrak{S}_S$，算完每种贴法下的逐帧二元交叉熵（`BCE`，猜对罚轻、猜错重罚）后取最小的那一种；**串行输出训练（SOT）**（`2003.12687`）干脆放弃固定通道数，把所有发言段按**起音时刻** $t_{\mathrm{start}}^{(1)} \le \dots \le t_{\mathrm{start}}^{(M)}$ 排成一条单链，用换人符 $\langle\mathrm{sc}\rangle$ 隔开直接交给自回归解码器或语音大模型。

#### 核心式 9：置换不变训练（PIT）与串行输出训练（SOT）（`E04-16`、`E04-18`）

$$
\begin{aligned}
\mathcal{L}_{\mathrm{PIT}}(\hat{\mathbf{Y}}, \mathbf{Y}) &= \min_{\pi \in \mathfrak{S}_S} \frac{1}{TS} \sum_{t=1}^{T}\sum_{s=1}^{S} \mathrm{BCE}\!\left(\hat{y}_{t, \pi(s)},\; y_{t, s}\right), \\
\mathbf{y}_{\mathrm{SOT}} &= \Big( y_1^{(1)}, \dots, y_{L_1}^{(1)},\; \langle\mathrm{sc}\rangle,\; y_1^{(2)}, \dots, y_{L_2}^{(2)},\; \langle\mathrm{sc}\rangle, \dots,\; y_{L_M}^{(M)},\; \langle\mathrm{eos}\rangle \Big)
\end{aligned} \tag{4-14}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\hat{\mathbf{Y}},\ \mathbf{Y}$ | 输入 | $T$ 帧 $\times S$ 轨的逐帧说话人活跃预测概率与二值真值矩阵 | $\hat{y}_{t,s}\in(0,1)$，$y_{t,s}\in\{0,1\}$ |
| $\pi \in \mathfrak{S}_S$ | 调控 | 给 $S$ 条输出轨重新贴人名的全部 $S!$ 种一对一排列方案 | 借助匈牙利算法可在 $O(S^3)$ 求出最优 $\pi^*$ |
| $\mathrm{BCE}(\hat{y}, y),\ \mathcal{L}_{\mathrm{PIT}}$ | 目标 | 二元交叉熵（$-y\ln\hat{y}-(1-y)\ln(1-\hat{y})$，猜对罚轻、猜错重罚）与最小置换均值损失 | 标量 $\ge 0$ |
| $y_{1\dots L_m}^{(m)}$ | 目标 | 按起音时间排第 $m$ 段的转写序列（不设人数上限） | 长度 $L_m$ 的 token 串 |
| $\langle\mathrm{sc}\rangle,\ \langle\mathrm{eos}\rangle$ | 调控 | 说话人切换标记（Speaker Change）与整段结束标记 | 专用控制 token，直接融入 LLM-ASR 词表 |

> **30 秒手算验算（4 帧双轨对照表）**：把 4 秒会议离散为 $T=4$ 帧、$S=2$ 人，假设网络精准分离却刚好把两条输出轨对调（真值 `0.9` 猜成 `0.1`，注意 $-\ln 0.9 \approx 0.1054$、$-\ln 0.1 \approx 2.3026$）：

| 帧 $t$ | 真实活跃 $(y_{t,A}, y_{t,B})$ | 网络预测（轨 1, 轨 2） | 恒等配对 $\pi_{\mathrm{id}}$（两轨 BCE 和） | 交换配对 $\pi_{\mathrm{swap}}$（两轨 BCE 和） |
|---|---|---|---|---|
| $t=1$（A 独白） | $(1,\; 0)$ | $(0.1,\; 0.9)$ | $2\times 2.3026 = 4.6052$ | $2\times 0.1054 = 0.2107$ |
| $t=2$（重叠） | $(1,\; 1)$ | $(0.9,\; 0.9)$ | $2\times 0.1054 = 0.2107$ | $2\times 0.1054 = 0.2107$ |
| $t=3$（B 独白） | $(0,\; 1)$ | $(0.9,\; 0.1)$ | $2\times 2.3026 = 4.6052$ | $2\times 0.1054 = 0.2107$ |
| $t=4$（静音） | $(0,\; 0)$ | $(0.1,\; 0.1)$ | $2\times 0.1054 = 0.2107$ | $2\times 0.1054 = 0.2107$ |
| **8 格均值** | — | — | **`1.2040`**（错罚极重） | **`0.1054`**（暴降 `11.4×`） |

`E04-16` 的 8 帧双人重叠算例同理，损失由 `1.915142` 降至 `0.083382`。对同一 4 秒会议按式 (4-14) 做 SOT 串行化，双轨混叠即展平为单链 `"A 发言 <sc> B 插话 <sc> A 回应 <eos>"`。

<details data-pdf-mode="open-compact"><summary>扩展阅读：说话人日志四代演进（含 Nemotron 3 Diarization）与 LLM-SOT 变体</summary>

1. **四代日志演进脉络**：
   - **第一代 EEND / PIT**（`1909.05952`、`1909.06247`）：逐帧多标签支持重叠，匈牙利算法把指派压至 $O(S^3)$，但长会议跨窗缝合易身份互换。
   - **第二代局部幂集分割 + 跨窗聚类**：每帧单选互斥发言组合。例如 `DiariZen`（`2409.09408`）取 4 人至多 2 重叠共 `1+4+6=11` 类并配受约束 AHC，`pyannote.audio 4.0 community-1` 则由 AHC 转向 VBx 变分贝叶斯聚类（核查 `L13` 门控但可商用）。
   - **第三代到达时间确定性排序**：**NVIDIA `Sortformer`**（`2409.06656`）与 **`Streaming Sortformer v2 / v2.1`**（`2507.18446`，`>200× RTFx`，v2 CC-BY-4.0 / v2.1 NVIDIA Open Model License）直接规定按首次开口时间编号，彻底省去 $S!$ 置换；2026 年升级的 **`NVIDIA Nemotron 3 Diarization`** 进一步与 `Nemotron 3.5 Transcribe` 协同，支撑小时级长会议实时日志与转写。
   - **第四代 LLM 协同与目标说话人识别（TS-ASR）**：`DiarizationLM`（`2401.03506`）、`SpeakerLM`（`2508.06372`）与 `VibeVoice-ASR`（`2601.18184`）联合日志与转写；TS-ASR 则注入注册声纹在混讲中只转写目标人。
2. **LLM-SOT 扩展**：`LLM-SOT`（`2408.17431`）、引入声纹抗高频抢话的 `SA-SOT`（`2403.02010`）、串行提示 `SOP`（`2509.04488`）以及显式角色标记 `[Doctor]/[Patient]`（`2506.10349`）；完整谱系见 [`ecosystem.html`](../site/ecosystem.html)。

</details>

> **失效边界**：PIT 受限于固定输出通道数 $S$ 且跨长窗易换轨；SOT 在多人长独白大幅交错时，依赖起音排序会把后半段严重滞后于实时音频流，须搭配到达排序流式日志（如 `Sortformer` / `Nemotron 3 Diarization`）。

![图106 多人重叠语音识别与日志三大范式：PIT 排列不变、SOT 串行输出与 Sortformer 到达排序对比](../figures/fig106_concept_sot_pit_diarization.png)

**三问读懂图 106**：① **顶部混叠区在哪？** 轨 A 与轨 B 在 `[1.2, 2.5] s` 红色虚线框内同时发声；② **三种解法核心区别是什么？** `PIT` 枚举置换去歧义但锁死通道数，`SOT` 按起音时间展平成 `<sc>` 单链直通 LLM，`Sortformer / Powerset` 以首次到达顺序锁定 `轨 1 = A、轨 2 = B` 并用互斥幂集状态表示重叠；③ **如何检验输出不作弊？** 须同时过下方 `DER` 与时间容差 `tcpWER` 两关。

<a name="sec-4-4-3"></a>

### 4.4.3 多说话人评测体系：DER 重叠地板与 `cpWER` vs. `tcpWER` 容差审计

多说话人会议（约 `10%～20%` 时长存在重叠）的权威评测工具链为 **MeetEval**（`2307.11394`；体系综述 `2508.02112`），包含三把各司其职的标尺：

- **说话人日志错误率（DER）**：把漏检 $D_{\mathrm{miss}}$、虚警 $D_{\mathrm{fa}}$ 与身份混淆 $D_{\mathrm{conf}}$ 时长相加，再除以所有说话人各自的发言总时长 $D_{\mathrm{ref}}$。注意分母不是音频总时钟——例如一段 10 秒录音里人声只说 `2 s`，模型却胡报了 `8 s` 虚警，分子 `8` 除以分母 `2`，`DER` 直接高达 **`400%`**（所以 DER 可以远超 `100%`）。
- **拼接最小置换词错率（`cpWER`，Concatenated Minimum-Permutation WER）**：把每个人说的话拼成一条长词串，遍历说话人配对找最小词错率，但完全不看时间戳。
- **时间容差版 `tcpWER`**：在词对齐代价 $c_{\mathrm{tcp}}(i,j)$ 里加一把时间锁——只要参考词与预测词的时间差超过容差 $\Delta$（常取 `5.0 s`），代价直接设为 $\infty$ 禁止强行配对，逼着算法判成“1 删 + 1 插”。三项公式汇总如下：

$$
\begin{aligned}
\mathrm{DER} &= \frac{D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}}}{D_{\mathrm{ref}}}, \\
\mathrm{cpWER} &= \frac{\min_{\pi} \sum_{r} \mathrm{ED}\!\left(R_r,\, H_{\pi(r)}\right)}{\sum_{r} |R_r|}, \qquad
c_{\mathrm{tcp}}(i,j) = \begin{cases}
\mathbb{I}[w_i \ne \hat{w}_j], & |t_i - \hat{t}_j| \le \Delta, \\
\infty, & |t_i - \hat{t}_j| > \Delta
\end{cases}
\end{aligned} \tag{4-15}
$$

> **符号速译**：$D_{\mathrm{miss}}, D_{\mathrm{fa}}, D_{\mathrm{conf}}$ 分别为最优一对一说话人映射下的漏检、虚警与身份混淆总时长；分母 $D_{\mathrm{ref}} = \sum_t n_{\mathrm{ref},t}\Delta t$ 为所有说话人各自发言时长之和；$R_r, H_{\pi(r)}$ 为第 $r$ 人参考与匹配假设的拼接词串（人数不等时补空串至 $\max(S_{\mathrm{ref}}, S_{\mathrm{hyp}})$），$\mathrm{ED}(\cdot,\cdot)$ 为两词串间的词级编辑距离；$w_i, \hat{w}_j$ 与 $t_i, \hat{t}_j$ 分别为第 $i$ 个参考词、第 $j$ 个假设词及其对应时间戳（单位 `s`）；$c_{\mathrm{tcp}}(i,j)$ 为 `tcpWER` 词对齐代价，超出时间容差 $\Delta$（常取 `5.0 s`）即设为 $\infty$ 锁死禁止配对。

这两套指标揭示了两类高频评测陷阱：第一，在 `E04-17` 的 `100` 帧双人会议中，A 与 B 各讲 `60` 帧、中间重叠 `20` 帧（时钟重叠率 `20%`），参考总时长为 $D_{\mathrm{ref}} = 120$ 帧；单人聚类每帧最多指派 1 人，哪怕非重叠区全对，也必漏 `20` 帧重叠触发不可突破的 **`DER = 20/120 = 16.67%`** 地板，而 Powerset EEND 可达 `0.0%`。第二，`E04-18` 暴露了无时间戳 `cpWER` 的跨时空偶合漏洞——A 在 `1.0 s` 说的 `"yes"` 漏识、却在 `24.5 s` 幻觉出 `"yes"` 时，`cpWER` 虚报 `0.0%`，而 $\Delta = 5.0\ \mathrm{s}$ 的 `tcpWER` 立即判作 1 删 + 1 插暴露真实 **`50.0%`** 错位。

**声纹与双人重叠真实语音试听**（共享导出增益 `0.9957`，试听前请调低音量）：母源为真实英语男声 `en_male_clean.wav` 与真实英语女声 `en_female_clean.wav`，两人交集 `0.92–1.62 s`（跨度 `0.70 s`，扣除短停顿实同时发声约 `0.62 s`）。

> **三步对比听法**：① **先听两段单人注册参考**：依次播 `ch05_speaker_a_ref.wav`（男声 $f_0\approx 122\ \mathrm{Hz}$）与 `ch05_speaker_b_ref.wav`（女声 $f_0\approx 200\ \mathrm{Hz}$），建立两位说话人的音高与音色锚点；② **切至双人混叠音轨**：播 `ch05_overlap_two_talkers.wav`，紧盯 **`0.92–1.62 s`** 抢话交集段，分辨低沉男声与清亮女声如何同时叠加；③ **对照式号与参数**：该重叠窗口直接对应式 `(4-14)` 的 PIT/SOT 多轨分离难题与式 `(4-15)` 单人聚类不可突破的 `DER` 重叠地板（重叠占比越大，单人指派漏检 $D_{\mathrm{miss}}$ 越高）。

| 试听音频（2.56 s，16 kHz 单声道，共享增益 `0.9957`） | RMS / Peak（dBFS） | 听辨提示与声纹指标 |
|---|---|---|
| [ch05_speaker_a_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_a_ref.wav) | $-18.56$ / $-2.54$ | 真实说话人 A 注册参考（`en_male_clean.wav` 另一句段，$f_0\approx 122\ \mathrm{Hz}$）；与洁净句 A 谱包络声纹余弦 **`0.9621`** |
| [ch05_speaker_b_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_b_ref.wav) | $-18.93$ / $-2.54$ | 真实说话人 B 注册参考（`en_female_clean.wav`，$f_0\approx 200\ \mathrm{Hz}$）；与洁净句 A 余弦 **`0.5724`**（与参考 A 余弦 **`0.5352`**） |
| [ch05_overlap_two_talkers.wav](../codes/chapters/ch05/audio/ch05_overlap_two_talkers.wav) | $-18.51$ / $-1.41$ | 真实双人重叠混合：`0.08–0.92 s` 仅 A，`0.92–1.62 s` 双人重叠抢话，`1.62–2.46 s` 仅 B |

<a id="omni-mini-3"></a>

> **微模拟器与代码贯通：Omni-Mini 零 GPU 贯通站 3 / 9（Day 5 · 单流听写）**——承接[第 3 章站 2](03_neural-codecs-tokenizers.md#omni-mini-2)，先在 §4.1.3 的 Sim-04 亲手拨动 CTC 空白折叠与二维格点，再运行 `.venv/bin/python -m codes.chapters.ch05.chapter05_experiments --exercise E04-02`，并在 `codes/chapters/ch05/student/stubs.py` 补全 `todo_e05_02_ctc_prefix_marginal`（`--mode student --check-student` 验真）。下一站前往[第 5 章站 4](05_tts-speech-generation.md#omni-mini-4) 构建一维流匹配发声。

---

<a name="sec-4-5"></a>

## 4.5 失效边界与分阶练习（E04-01 ～ E04-20）

<a name="sec-4-5-1"></a>

### 4.5.1 全章核心机制失效边界总表

| 机制模块 | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|
| **CTC 贪心解码** | 在 `E04-02` 两帧 `[0.55, 0.45]` 反例上输出空串（`0.3025`），错失边缘概率 `0.6975` 的 `"a"` | 启用式 (4-2) 前缀束搜索，或切换 RNN-T / TDT |
| **RNN-T / TDT** | 无 `max_symbols_per_step` 时噪声下可陷竖直死循环；TDT 跳步过大易漏短虚词 | 设单帧吐字上限、`D_max = 4`；复杂语义改 Hybrid CTC+LLM |
| **热词提示与浅融合** | 提示塞入 `>500` 条稀释注意力；浅融合总加分超正常词声学差即爆假阳性 | 前缀树失败回滚、TCPGen（式 4-7）、GLCLAP 检索或 `Search-ASR` |
| **未门控 AED / LLM-ASR** | 连续 `>10 s` 静音底噪下注意力失锚（`AUDIORATIO < 0.2`），幻觉率冲破 `50%～80%` | 串联神经 VAD + 关噪声段历史续写 + Calm-Whisper / 幻觉空间投影 |
| **朴素 ITN 与原样字幕** | 缺 `FORBID-ITN` 误改 `"三五个人/一心一意"`；无 LCP 与白名单导致闪回或误删叠词 | 落地 `REQUIRE/FORBID-ITN`、LCP（式 4-9）与叠字白名单 |
| **固定 Wait-$k$ 与旧 AL** | SOV→SVO 遇动词盲区；旧 `AL` 可被过/欠生成刷出负值；跨语克隆易口音泄漏 | 改 AlignAtt/EMMA/`Hy-SimulMT`/`Hibiki`，统用 `SimulEval + LAAL + BLASER 2.0` |
| **单人聚类与无时间 cpWER** | 双人时钟重叠 `20%` 时单人聚类触及 `16.67%` DER 地板；`cpWER` 放过跨时段幻觉 | 用幂集分割、`Sortformer`/`Nemotron 3 Diarization` 并以 `tcpWER` 审计 |

> **本章如果只记住 3 件事 & 下一章阅读导航**
>
> 1. **三大识别范式各有硬边界**：CTC 用空白折叠与对数域前后向解决对齐但锁死 $U\le T$；RNN-T/TDT 升至二维 $(t,u)$ 格点并靠跳步提速 `2–5×`；AED/LLM-ASR 语境最强却须靠 VAD、混合 CTC 护栏或正交投影防长静音幻觉。
> 2. **工程落地胜负常在“识别框之外”**：流式体验取决于三规则端点、LCP 零回退稳定器、热词树偏置、`REQUIRE/FORBID-ITN` 与 `MER` 口径；多说话人会议须以 `DER`（防单人重叠地板）与时间容差 `tcpWER` 联合把关。
> 3. **下一章阅读导航（`Ch 4 → Ch 5` 互逆桥接）**：本章完成了“把连续声波稳定听写为结构化文本”的单流听觉闭环；下一章[第 5 章 · 语音合成与流匹配](05_tts-speech-generation.md)将直面相反的一对多逆问题——“如何把文字变成像真人、低延迟、不卡带的连续声波”，且本章 §4.2.4 的 `Post-ASR ITN` 将与第 5 章 §5.3 的 `Pre-TTS` 文本卫生层构成严格互逆接口。

<a name="sec-4-5-2"></a>

### 4.5.2 20 道零 GPU 练习：5 道核心必做 + 15 道拓展（E04-01 ～ E04-20）

全部 20 道确定性练习由纯 NumPy 零 GPU 脚本在 `< 0.5 s` 内复现，推荐统一通过 `omni_lab.py` 路由执行（支持 `--trace` 查看逐步中间结果；小注：底层直接模块路径为 `.venv/bin/python -m codes.chapters.ch05.chapter05_experiments`）：

```bash
.venv/bin/python scripts/omni_lab.py run E04-02 --trace
.venv/bin/python scripts/omni_lab.py run ch04
.venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio --check
```

以下先列出首遍必做的 **5 道骨架核心题**，其余 15 道分阶练习收入紧随其后的折叠抽屉（全部 20 个题号锚点 `E04-01..E04-20` 完整保留）。

<a id="e04-02"></a>

#### E04-02（核心 1）：CTC 贪心失配反例与前向 DP 交叉核验

**先凭直觉猜**：两帧每帧空白概率 `0.55` 都略高于 `'a'` 的 `0.45`，但拼出 `"a"` 的合法路径有 `3` 条、拼出空串的路径只有 `1` 条——你觉得合并全部合法路径后谁会胜出？

**题目**：设词表 $\{\varnothing, \mathrm{a}\}$：（1）在两帧发射概率均为 `[0.55, 0.45]` 的反例上，分别计算贪心解码与式 (4-2) 前缀束搜索的最优输出及边缘概率；（2）在 3 帧锚点 `[0.5, 0.5]`、`[0.4, 0.6]`、`[0.7, 0.3]` 上手算折叠为 `"a"` 的边缘概率并核对误差。

<details><summary>提示</summary>

对 3 帧 $2^3 = 8$ 条路径，反向扣除不折叠为 `"a"` 的全空 $(\varnothing,\varnothing,\varnothing)$ 与带空白分隔的双字 $(\mathrm{a},\varnothing,\mathrm{a})$ 最快。

</details>
<details><summary>关键一步</summary>

2 帧贪心选 $(\varnothing,\varnothing)$ 得 `0.3025`（空串）；前缀束搜索合并 $(\varnothing,\mathrm{a}), (\mathrm{a},\varnothing), (\mathrm{a},\mathrm{a})$ 得 $0.2475 + 0.2475 + 0.2025 = \mathbf{0.6975}$。

</details>
<details><summary>最终答案</summary>

3 帧锚点中全空概率 `0.14`、`"aa"` 概率 `0.06`，故 $P_{\mathrm{CTC}}(\text{"a"}) = 1 - 0.14 - 0.06 = \mathbf{0.80}$，与 `ctc_forward_logprob` 偏差 `5.55 × 10⁻¹⁷`。

</details>

<a id="e04-04"></a>

#### E04-04（核心 2）：TDT 跳帧加速比与 RNN-T 精确退化极限

**先凭直觉猜**：`100` 帧语音只说了 `16` 个词，标准 RNN-T 必须把 `100` 帧逐一挪完；如果每个 `4` 帧词能一步斜跳跨过，总计算步数大致能砍掉多少（一半，还是七成以上）？

**题目**：（1）按式 (4-4) 验证 $D_{\max}=1$ 且非空白强制 $d=0$、空白强制 $d=1$ 时相对式 (4-3) RNN-T 的偏差；（2）对 $T=100$ 帧（`12.5 Hz`）、$U=16$ token（每词起音 $6i+2$、跨度 4 帧，词间 2 帧静音，末词后 4 帧静音）比较标准 RNN-T、$D_{\max}=1$ 与 $D_{\max}=4$ 的 Joiner 求值次数与加速比。

<details><summary>提示</summary>

逐段点清 `D_max = 4` 的步数：16 个 4 帧词各 1 次斜跳，再数前导 2 帧、15 段词间 2 帧与末尾 4 帧静音的空白跳。

</details>
<details><summary>关键一步</summary>

退化极限与式 (4-3) 逐项恒等（误差 `0.0`）；标准 RNN-T 需 $100 + 16 = \mathbf{116}$ 次，$D_{\max}=1$ 省去 16 次空白降至 **`100`** 次。

</details>
<details><summary>最终答案</summary>

$D_{\max}=4$ 仅需 `16` 次非空白斜跳 + `17` 次空白跳 = **`33` 次**求值，削减 **`71.55%`**，提速 $116/33 = \mathbf{3.515\times}$（脚本 `worked_example` 对应 100 帧输入，其余字段保留 150 帧扩展例）。

</details>

<a id="e04-05"></a>

#### E04-05（核心 3）：Encoder–Projector–LLM 速率账本与 Open ASR 帕累托前沿

**先凭直觉猜**：30 秒语音的 `100 Hz` 梅尔谱原本有 `3,000` 帧，经过入口 `2×` 再加 `4×` 适配器后，送进大模型的音频 token 会剩几百个——够不够塞进常规文本窗口？

**题目**：（1）按式 (4-5) 追踪 `100.0 Hz` 梅尔谱经 `2×` 卷积再经 `4×` / `8×` 适配器后的帧率及 30 秒音频 token 数；（2）在 Legacy 8-Set 六款 A100 模型 `(WER%, RTFx)`——`Canary-Qwen-2.5B (5.63, 418.28)`、`Granite-Speech-3.3-8B (5.74, 145.42)`、`Phi-4-Multimodal-Instruct (6.02, 151.1)`、`Parakeet-TDT-0.6B-v2 (6.05, 3386.02)`、`Parakeet-TDT-0.6B-v3 (6.32, 3332.74)`、`Whisper-large-v3 (7.44, 145.51)`——中筛选帕累托前沿，求 Parakeet v2 相对 Whisper-v3 的速度倍率，并说明为何 `Qwen3-ASR-1.7B-hf` 的 `5.59%`（2026-06 7-Set 去 TED-LIUM）须单列不混排。

<details><summary>提示</summary>

`Canary-Qwen-2.5B` 在 WER 与 RTFx 两项上均优于 `Granite-3.3-8B`、`Phi-4` 与 `Whisper-v3`；`Parakeet v2` 全面支配 `v3`。

</details>
<details><summary>关键一步</summary>

帧率依次为 `100.0 → 50.0 → 12.5 Hz`（30 秒 **`375`** token）或 `6.25 Hz`（30 秒 **`188`** token）。

</details>
<details><summary>最终答案</summary>

Legacy 8-Set 前沿仅含 **`Canary-Qwen-2.5B`** 与 **`Parakeet-TDT-0.6B-v2`**；Parakeet v2 吞吐为 Whisper-v3 的 $3{,}386.02 / 145.51 = \mathbf{23.27\times}$；`Qwen3-ASR-1.7B-hf` 的 `5.59%` 缺 TED-LIUM 且无同口径 A100 RTFx，须与 8-Set / 9-Set（`6.15%` @ `836×` H200）严格分栏。

</details>

<a id="e04-15"></a>

#### E04-15（核心 4）：声纹余弦验证、AAM-Softmax 角度间隔与 EER/minDCF

**先凭直觉猜**：类 0 样本原本比冒认类更近 `5°`（`35°` vs `40°`），如果强行给本尊夹角硬加 `11.5°` 角度惩罚，训练损失会轻微上浮还是立刻翻倍以上？

**题目**：单位圆上三类原型位于 `0° / 75° / 180°`，类 0 嵌入在 `35°`（$s=16.0$）：（1）按式 (4-13) 手算自身余弦、$m=0$ 与 $m=0.2\ \mathrm{rad}$ 损失及增量；（2）在脚本种子 `515` 的 200 正 / 400 负样本分上（$P_{\mathrm{tgt}}=0.01, C_{\mathrm{miss}}=C_{\mathrm{fa}}=1$）核验精确 EER、余弦阈值 $\eta^*$ 与归一化 `minDCF`。

<details><summary>提示</summary>

$m = 0.2$ 单位为弧度（约 `11.459°`），加到 `35°` 得 `46.459°`；归一化 `minDCF` 须除以默认代价 `0.01`。

</details>
<details><summary>关键一步</summary>

自身余弦 $\cos 35^\circ = \mathbf{0.819152}$；$m=0$ 损失 **`0.355948`**（退化误差 `0.0`）；$m=0.2\ \mathrm{rad}$ 目标 logit 跌至 `11.0219` 低于冒认类 `12.2567`。

</details>
<details><summary>最终答案</summary>

施加间隔后损失跃至 **`1.490109`**（未舍入净增 **`+1.134160`**）；种子 `515` 全阈值扫描得 **`EER = 2.5%`**（余弦阈值 $\eta^* = 0.5069$）与归一化 **`minDCF = 0.29`**（对照现役声纹支柱 `ReDimNet2` VoxCeleb1-O `0.287% EER`）。

</details>

<a id="e04-17"></a>

#### E04-17（核心 5）：DER 三项拆解与单人聚类不可突破的重叠地板

**先凭直觉猜**：双人会议有 `20%` 时钟处于重叠抢话，单人聚类每帧最多判 1 人——它的最低 DER 地板是恰好 `20%`，还是比 `20%` 更低？提示先想想 DER 的分母！

**题目**（纸笔手算）：一段 `100` 帧（`1.0 s`）双人会议中，说话人 0 活跃 `0–59`（60 帧）、说话人 1 活跃 `40–99`（60 帧），中间重叠 `20` 帧（时钟重叠率 `20%`）。按式 (4-15) 比较理想单人聚类与通道互换 Powerset EEND 的三项误差及总 DER。

<details><summary>提示</summary>

DER 分母 $D_{\mathrm{ref}}$ 是各说话人发言时长之和 `60 + 60 = 120` 帧，而非音频总长 `100` 帧。

</details>
<details><summary>关键一步</summary>

单人聚类在 `20` 帧重叠区每帧必漏 1 人（$D_{\mathrm{miss}} = 20$），非重叠区零混淆零虚警。

</details>
<details><summary>最终答案</summary>

单人聚类漏检率 $20/120 = \mathbf{16.67\%}$、混淆率 `0.0%`、虚警率 `0.0%`，触及不可突破的 **`16.67%`** DER 地板；Powerset EEND 经最优说话人映射后总 DER 为 **`0.0%`**。

</details>

<details><summary>拓展练习：其余 15 道分阶手算与零 GPU 核验（E04-01、03、06～14、16、18～20）</summary>

<a id="e04-01"></a>

#### E04-01：WER/CER 精确编辑距离与文本归一化陷阱

**题目**：英文参考 `"Hello, uh, it costs twenty dollars today."` 对假设 `"hello it costs twenty dollars today"`，中文参考 `"今天下午三点开会。"` 对假设 `"今天下午四点开回。"`。分别求关/开归一化英文 WER 与去标点中文 CER。

<details><summary>最终答案</summary>

关闭归一化英文按空格 7 词计 $N_S=2, N_D=1, N_I=0$，得 **`WER = 42.86%`**；开启归一化剥离大小写、标点与 `"uh"` 后 6 词全配得 **`0.0%`**；中文去句号 8 字错 2 字得 **`CER = 25.0%`**（脚本 `worked_example` 对应原句）。

</details>

<a id="e04-03"></a>

#### E04-03：二维 $(t, u)$ RNN-T 前向格点 DP 与 $U > T$ 可行性验证

**题目**：按式 (4-3) 在词表 $V=3$（种子 `503`）上推导并验证 $T=3, U=2$ 与 $T=2, U=3$（$U>T$）的合法单调路径总数及前向 DP 与暴力枚举误差。

<details><summary>最终答案</summary>

合法路径数为组合数 $\binom{T+U-1}{U}$：$T=3, U=2$ 有 **`6`** 条路径（概率 `0.01083917`，对数偏差 `8.88 × 10⁻¹⁶`）；$T=2, U=3$ 有 **`4`** 条路径（CTC 恒零而 RNN-T 精确可达，误差 `0.0`）。

</details>

<a id="e04-06"></a>

#### E04-06：流式三规则端点检测与 X-ASR 多块延迟–精度权衡

**题目**：式 (4-6) 取 $D_{\mathrm{ep},1}=1.8\ \mathrm{s}, D_{\mathrm{ep},2}=0.45\ \mathrm{s}, D_{\mathrm{ep},3}=12.0\ \mathrm{s}$，判定 A（无语音尾静音 `1.85 s`）、B（已出字停顿 `0.30 s`）、C（已出字尾静音 `0.50 s`）、D（已出字总长 `12.10 s`）四态，并求 X-ASR 在 LibriSpeech-other 从 `160 ms`（`8.75%`）放宽到 `960 ms`（`6.77%`）的绝对降幅。

<details><summary>最终答案</summary>

A 触规则一断句、B 不断句、C 触规则二断句、D 触规则三断句；X-ASR 绝对 WER 降幅 `8.75% - 6.77% = 1.98` 个百分点。

</details>

<a id="e04-07"></a>

#### E04-07：热词前缀树浅融合挽救、过偏置误触发与 TCPGen 门控

**题目**：词表 `{0:∅, 1:p, 2:a, 3:r, 4:b}`、热词 `"par"`（`[1,2,3]`）：（1）在含糊音（首帧 `'b'` `0.48` vs `'p'` `0.38`）与清晰 `"bar"`（`0.89` vs `0.04`）上比较 $\beta_{\mathrm{hw}} \in \{0.0, 0.5, 2.0\}$ 的输出；（2）按式 (4-7) 取 $p_{\mathrm{gen}}=0.4$、基座 `[0.05, 0.15, 0.10, 0.10, 0.60]` 与指针 `[0, 0.95, 0.05, 0, 0]` 求 `P(p)`。

<details><summary>最终答案</summary>

首帧声学对数差分别为 `0.2336` 与 `3.1023`；$\beta_{\mathrm{hw}}=0.5$（总加 `1.5`）救回含糊 `"par"` 且清晰 `"bar"` 零误触发，$\beta_{\mathrm{hw}}=2.0$（总加 `6.0`）误篡改清晰 `"bar"`；TCPGen 得 **`P(p) = 0.63`**，全词表 `[0.02, 0.63, 0.07, 0.04, 0.24]` 和为 `1.0`。

</details>

<a id="e04-08"></a>

#### E04-08：静音幻觉注意力探针与幻觉空间正交投影

**题目**：（1）5 音频键权重正常 `[0.04, 0.10, 0.52, 0.14, 0.04]`、静音均分 `0.024`，按式 (4-8) 求 `AUDIORATIO` 与归一化音频熵；（2）种子 `508` 下 8 维隐态前 2 维为非语音漂移、后 6 维为真实语音，求秩 2 投影前后幻觉能量与语音保留率。

<details><summary>最终答案</summary>

正常帧 `AUDIORATIO = 0.84`、归一化熵 `0.7076`；静音帧降至 `0.12`、熵触顶 `1.0000`；秩 2 投影将幻觉能量由 `2.4620` 清零至 `0.0`，正交语音保留率 `100.0%`。

</details>

<a id="e04-09"></a>

#### E04-09：流式 LCP 部分假设稳定器与字幕闪回消除

**题目**：对 11 步轨迹 `["今天", "今天天", "今天甜气", "今天天气", "今天天气不", "今天天气不错", "今天天气布错", "今天天气不错，我", "今天天气不错，我们", "今天天气不错，我们出发", "今天天气不错，我们出发吧"]` 运行式 (4-9)（$W=4, m_{\mathrm{vote}}=2$），对比原始流与稳定器回退数和擦除字数。

<details><summary>最终答案</summary>

原始流发生 **`4` 次回退**、擦除 **`7` 字**；稳定器最终单调提交 `"今天天气不错，我"`，回退 **`0` 次**、擦除 **`0` 字**。

</details>

<a id="e04-10"></a>

#### E04-10：中文流式分块叠字清洗器与合法重叠词白名单

**题目**：以白名单 `{"想", "看", "爸", "妈", "慢", "谢", ...}` 清洗 `"我我我想想查查电电脑，看看看爸爸妈妈慢慢走，谢谢！"`（白名单连字压至 2 字，其余压至 1 字）。

<details><summary>最终答案</summary>

还原为 **`"我想想查电脑，看看爸爸妈妈慢慢走，谢谢！"`**（6 组合法叠词保留，`"看看看"` 压回 2 字，4 处口吃清除）。

</details>

<a id="e04-11"></a>

#### E04-11：后 ASR 语义感知逆文本归一化（`REQUIRE-ITN` vs. `FORBID-ITN`）

**题目**：句 1 `"二零二六年十二月七日下午三点半，三五个人花了三百五十元。"` 与句 2 `"他一心一意把错误率压低了百分之十二点五，万一失败还能重来。"`，对比带禁转护栏与朴素全局数字转换器的两项准确率。

<details><summary>最终答案</summary>

护栏法 `REQUIRE-ITN`（4 处）与 `FORBID-ITN`（3 处）均为 **`100%`**，句 1 输出 `"2026年12月7日下午3:30，三五个人花了350元。"`；朴素法 `FORBID-ITN` 跌至 **`0%`**，制造 **`3` 处**过改写错误。

</details>

<a id="e04-12"></a>

#### E04-12：Wait-$k$ 调度表与 SOV→SVO 动词盲区算术

**题目**：6 块日语 SOV 源句（动词在第 6 块，单块 `320.0 ms`）译向 SVO 目标句（动词在第 2 步），按式 (4-11) 计算 $k \in \{1, 3, 5\}$ 时第 2 步可见源前缀与 $k=5$ 的首词延迟。

<details><summary>最终答案</summary>

$k=1, 3$ 时 $g(2)=2, 4 < 6$ 均处动词盲区；$k=5$ 时 $g(2)=6$ 解除盲区，首词延迟拉长至 **`1,600.0 ms`**。

</details>

<a id="e04-13"></a>

#### E04-13：`AL_hyp`、`AL_ref` 与 `LAAL` 长度修正及成批发射反例

**题目**（纸笔手算）：源长 $|\mathbf{X}|=10.0\ \mathrm{s}$、参考 $|\mathbf{y}^*|=10$，按式 (4-11) 求（1）过生成 $|\mathbf{y}|=20, d(t)=0.5t$；（2）欠生成 $|\mathbf{y}|=5, d(t)=t$；（3）等长 Wait-3（$|\mathbf{y}|=10, d(t)=\min(t+2,10)$）的三项延迟。

<details><summary>最终答案</summary>

（1）$\mathrm{AL}_{\mathrm{ref}}=-4.25\ \mathrm{s}$，$\mathrm{LAAL}=\mathrm{AL}_{\mathrm{hyp}}=+0.50\ \mathrm{s}$；（2）$\mathrm{AL}_{\mathrm{hyp}}=-1.00\ \mathrm{s}$，$\mathrm{LAAL}=\mathrm{AL}_{\mathrm{ref}}=+1.00\ \mathrm{s}$；（3）截断步 $t_{\mathrm{cut}}=8$，三者重合为 **`3.0 s`**（5 s 成批发射反例三者均为 `-0.2 s`）。

</details>

<a id="e04-14"></a>

#### E04-14：EMMA 无奇异点单调期望注意力与 Hibiki 延迟流时序

**题目**：（1）取首行边界初值 $\alpha_{0,1}=1,\ \alpha_{0,j}=0\ (j \ge 2)$，在含零项的 $3 \times 4$ 矩阵 $\mathbf{p}$（三行 `[0,0.8,0.5,0.9]`、`[0,0.2,0.7,0.9]`、`[0,0,0.3,0.95]`）上运行式 (4-12) 求各行和与条件期望位置；（2）求 `12.5 Hz` Mimi 单帧时长及 $\Delta_{\mathrm{ac}}=2$ 帧延迟。

<details><summary>最终答案</summary>

三行和依次为 `0.99`、`0.9588`、`0.92103`，条件期望源位置单调推进为 `2.2828 → 3.1260 → 3.7792`；Mimi 单帧 `80.0 ms`，2 帧偏移 **`160.0 ms`**。

</details>

<a id="e04-16"></a>

#### E04-16：双说话人 PIT 置换不变损失对比固定顺序坍塌

**题目**（纸笔手算）：8 帧双人重叠片中人 0 活跃 `0–4`、人 1 活跃 `3–7`（重叠帧 3, 4），网络输出精准（`0.92 / 0.08`）但通道互换，按式 (4-14) 求固定顺序与 PIT 损失差。

<details><summary>最终答案</summary>

固定顺序 16 格中 12 格相反得 BCE **`1.915142`**；PIT 锁定置换 `[1, 0]` 全匹配降至 **`0.083382`**，损失差 **`1.831760`**。

</details>

<a id="e04-18"></a>

#### E04-18：SOT 起始时间串行化与 `cpWER` vs. `tcpWER` 容差审计

**题目**：（1）将 `(2.1 s, B, "sure okay")`、`(0.5 s, A, "hello please start")`、`(4.0 s, A, "thanks")` 按式 (4-14) 串行化；（2）参考 A 在 `1.0 s` 说 `"yes"`、`25.0 s` 说 `"done"`、B 在 `10.0/11.0 s` 说 `"start now"`，假设 S1 在 `24.5/25.5 s` 输出 `"yes"/"done"`、S2 在 `10.1/11.2 s` 输出 `"start now"`，按式 (4-15) 比较 `cpWER` 与 $\Delta=5.0\ \mathrm{s}$ 的 `tcpWER`。

<details><summary>最终答案</summary>

SOT 序列为 `"hello please start <sc> sure okay <sc> thanks <eos>"`；`cpWER` 虚报 **`0.0%`**，`tcpWER` 拦截相隔 `23.5 s` 的 `"yes"`（1 删 + 1 插）暴露真实 **`50.0%`** 错率。

</details>

<a id="e04-19"></a>

#### E04-19：语码转换（ZH–EN）BPE 生育率膨胀、CMI 与帧级 LAL 边际翻转

**题目**：`4.0 s` 12 词口语配 `12.5 Hz` 编码（50 帧），英/中英/约鲁巴语 $\Phi = 1.25, 1.95, 3.80$：（1）按式 (4-10) 求约鲁巴膨胀倍数、三者声文比及 5 中 3 英句 `CMI`；（2）嵌入词 `sync` 声学 `-1.2` vs 谐音 `-2.6`（$\gamma=0.65$），比较单语中文先验（`-5.4` vs `-1.4`）与 LAL（`-2.1` vs `-2.4`）的得分边际。

<details><summary>最终答案</summary>

约鲁巴膨胀 **`3.04×`**，声文比 `3.3333 / 2.1368 / 1.0965`，`CMI = 37.5%`；得分边际由单语先验 **`-1.200`** 翻正为 LAL **`+1.595`**（净增 `+2.795`）。

</details>

<a id="e04-20"></a>

#### E04-20：中英句内混说混合错误率（MER）对比空格切词 WER 的失真审计

**题目**：参考 `"请帮我 review 这份 latency 报告"`（7 汉字 + 2 英文词）对假设 `"请帮我瑞维这份 latency 报告"`，比较式 (4-10) 标准 MER 与纯空格切词 WER。

<details><summary>最终答案</summary>

标准 MER 仅计 `review → 瑞 + 维` 的 1 替换 + 1 插入，得 **`MER = 2/9 = 22.22%`**；纯空格切分因无空格汉字粘连虚高至 **`WER = 3/5 = 60.00%`**（失真近 `2.7×`）。

</details>

</details>

---

## 延伸阅读与核心文献

1. **CTC、RNN-T 与 TDT**：Graves, A. et al. (2006), *CTC* (ICML 2006); Graves, A. (2012), *RNN-T* (`arXiv:1211.3711`); Xu, H. et al. (2023), *TDT* (`arXiv:2304.06795`).
2. **编码器、AED 与 LLM-ASR 支柱**：Conformer (`arXiv:2005.08100`); FastConformer (`arXiv:2305.05084`); Whisper (`arXiv:2212.04356`); SLAM-ASR (`arXiv:2402.08846`); Seed-ASR (`arXiv:2407.04675`); FireRedASR / FireRedASR2S (`arXiv:2501.14350`, `2603.10420`); Canary-1B-v2 & Parakeet-TDT v3 (`arXiv:2509.14128`); Qwen3-ASR & ForcedAligner (`arXiv:2601.21337`); Granite Speech 3.3 / 5.0 TurboCTC (`arXiv:2505.08699`, `2609.20104`); Cohere Transcribe 2 (`arXiv:2612.19230`); Search-ASR (`arXiv:2612.38649`); dots.scribe (`arXiv:2612.37240`).
3. **广语种、端侧与长音频对齐**：OWSM v3.1 / CTC / v4 (`arXiv:2401.16658`, `2402.12654`, `2506.00338`); SenseVoice (`arXiv:2407.04051`); Fun-ASR (`arXiv:2509.12508`); Omnilingual ASR (`arXiv:2511.09690`); Moonshine v1/v2 (`arXiv:2410.15608`, `2602.12241`); VibeVoice-ASR (`arXiv:2601.18184`); WhisperX (`arXiv:2303.00747`).
4. **流式编码、热词偏置、幻觉与后 ASR 文本层**：CIF (`arXiv:1905.11235`); CUSIDE (`arXiv:2203.16758`); SpeechLLM-XL (`arXiv:2410.03752`); NIM4-ASR (`arXiv:2604.18105`); X2Streaming-ASR (`arXiv:2609.08672`); F-DSM (`arXiv:2610.04333`); CLAS (`arXiv:1808.02480`); TCPGen (`arXiv:2109.00627`, `2207.00857`); GLCLAP+RL Biasing (`arXiv:2512.21828`); CTC Word Spotting (`arXiv:2605.18222`); Careless Whisper (`arXiv:2402.08021`); Calm-Whisper (`arXiv:2505.12969`); Hallucination Space Projection (`arXiv:2609.04561`); DF-ASR ITN (`arXiv:2609.02901`); Simultaneous ITN (`arXiv:2610.19492`); CrisperWhisper (`arXiv:2408.16589`, `2607.18934`).
5. **语码转换、同声传译与等时配音**：ASCEND (`arXiv:2112.06223`); CS-Dialogue (`arXiv:2502.18913`); SwitchLingua / SAER (`arXiv:2506.00087`); Wait-$k$ (`arXiv:1810.08398`); LAAL (`arXiv:2206.05807`); AlignAtt (`arXiv:2305.11408`); SimulSeamless (`arXiv:2406.14177`); MMA / EMMA (`arXiv:1909.12406`, `2312.04515`); SimulEval (`arXiv:2007.16193`); CoVoST 2 (`arXiv:2007.10310`); CVSS (`arXiv:2201.03713`); FLEURS / FLEURS-R (`arXiv:2205.12446`, `2408.06227`); SeamlessM4T / Streaming (`arXiv:2308.11596`, `2312.05187`); BLASER 2.0 (ACL `2024.findings-emnlp.943`); StreamSpeech (`arXiv:2406.03049`); CoT-ST (`arXiv:2409.11538`, `2409.19510`); Hibiki / Hibiki-Zero (`arXiv:2502.03382`, `2602.11072`); Seed-LiveInterpret 2.0 (`arXiv:2507.17527`); SimPOTrans / SimEvolve (`arXiv:2610.35042`); Isochrony Dubbing (`arXiv:2112.08548`, `2112.08682`, `2302.12979`); Vevo (`arXiv:2502.07243`).
6. **声纹验证、说话人日志与多说话人 ASR**：AAM-Softmax (`arXiv:1801.07698`); ECAPA-TDNN (`arXiv:2005.07143`); WavLM (`arXiv:2110.13900`); WeSpeaker (`arXiv:2210.17016`); ReDimNet2 (`arXiv:2603.11841`); EEND / SA-EEND (`arXiv:1909.05952`, `1909.06247`); pyannote.audio (`arXiv:1911.01255`); DiariZen (`arXiv:2409.09408`); Sortformer & Streaming Sortformer (`arXiv:2409.06656`, `2507.18446`); DiarizationLM (`arXiv:2401.03506`); SpeakerLM (`arXiv:2508.06372`); SOT (`arXiv:2003.12687`); SA-SOT / LLM-SOT / SOP (`arXiv:2403.02010`, `2408.17431`, `2506.10349`, `2509.04488`); MeetEval & Multi-talker WER (`arXiv:2307.11394`, `2508.02112`).
