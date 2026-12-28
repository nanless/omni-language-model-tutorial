# 第 4 章 · 语音识别、后处理文本层、同声传译与说话人智能

🌐 **简体中文** ｜ [English](../chapters_en/04_asr-translation-speaker.md)

> **阅读耗时预估**：零基础精读约 **45～55 分钟**；熟悉 Transformer 的工程师按下方差分通道速读约 **20 分钟**。
>
> **LLM 工程师快速差分通道**：如果你已熟悉文本自回归解码，本章与纯文本 LLM 真正不同的四个核心增量是：① **为什么非要发明 CTC blank 与 RNN-T/TDT 二维格点**（§4.1：语音没有逐帧对齐标签，且纯自回归缺单调护栏在静音下会疯狂复读幻觉）；② **识别框之外的流式工程生死线**（§4.2：LCP 防字幕闪回、热词前缀树、正交投影去幻觉与 `FORBID-ITN`）；③ **同传延迟怎么防止被长度作弊**（§4.3：`LAAL` 与单调读写）；④ **多人鸡尾酒会里只听目标说话人且绝不伪造幻觉**（§4.4.4：声纹注册 PSE、零声纹唇动引导 AV-TSE 与目标静默门控）。
>
> **前置与动手入口**：本章承接[第 0～2 章](02_acoustic-frontends-ssl.md)信号与听觉前端（[第 3 章](03_neural-codecs-tokenizers.md)离散编解码对 §4.1–§4.2 可选）。动手验证直接运行 10 秒微玩具 `.venv/bin/python scripts/omni_lab.py toy 04`（基于 Audio Pack v2 [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) 对比 CTC 贪心漏字与静音复读幻觉），或联动 [Sim-04](../assets/readme/lab/sim04_ctc_rnnt_lattice.html) 与 [`ecosystem.html#tab-sota`](../site/ecosystem.html#tab-sota)。零 GPU 练习入口为 `.venv/bin/python scripts/omni_lab.py run E04-02 --trace`。

想象一场嘈杂的跨国线上会议：咖啡馆背景喧闹叠着两人抢话，说话人夹杂中英文术语与数字，屏幕实时字幕既不能在静默时胡编“谢谢观看”，也不能刚上屏就反复闪回，更不能把“三五个人”改成“35 个人”。本章按真实信号流依次打通四道单流听觉关卡：`§4.1 听清字`（四大识别范式）→ `§4.2 稳流式`（端点、热词、去幻觉与后 ASR 文本层）→ `§4.3 边听边译`（同声传译）→ `§4.4 分清谁在说`（声纹验证、日志、重叠转写与鸡尾酒会目标说话人提取）。

> **最小操作指标盒（详表见[第 15 章](15_evaluation-benchmarks-selection.md)）**：`WER / CER ↓` 为替换、删除、插入之和除以参考长度，跨模型对比须锁死同一文本规整脚本；同传看 `BLEU / BLASER 2.0 ↑` 配滞后 `LAAL ↓`；声纹看等错误率 `EER ↓` 与加权代价 `minDCF ↓`；多人会议看日志错误率 `DER ↓`（漏检+虚警+混淆除以总发言时长）与时间容差版 `tcpWER ↓`。

---

<a name="sec-4-1"></a>

## 4.1 语音识别范式演进：CTC、RNN-T 格点、AED 与 LLM-ASR

语音识别（ASR）将 $T$ 帧声学特征 $\mathbf{X} = (\mathbf{x}_1,\dots,\mathbf{x}_T)$ 映射为 $U$ 个文本符号 $\mathbf{y} = (y_1,\dots,y_U)$（来自词表 $\mathcal{V}$）。按时间是否单调前进与语言建模强弱，工业界分化出四大范式：帧同步 **CTC**、二维格点 **RNN-T / TDT**、全局注意力 **AED**，以及接轨大模型的 **Encoder–Projector–LLM**。

<a name="sec-4-1-1"></a>

### 4.1.1 CTC：从“5 帧拼 book 撞墙”到前向动态规划与前缀束搜索

**第一步：5 帧拼 `"book"` 撞墙——引入 blank `_` 的唯一理由**。假设 1 秒语音切成 `5` 帧，说话人念了单词 `"book"`，但训练集只给了一整句音频和文本 `"book"`，没人标出每个字母到底占哪几帧。同一字母发长音时会跨多帧（如 `b - b - o - k`），所以解码规则必须**合并相邻重复字母**。但这么一合并，立刻撞上一堵硬墙：不管模型把 `"book"` 排成 `b - o - o - k - k` 还是 `b - o - o - o - k`，两个相邻的 `'o'` 都会被无情压成一个 `'o'`，永远塌缩成错词 **`"bok"`**！

为了既允许拖长音、又能打出真实双写字母，**连接主义时序分类（CTC）**在词表里只多加了一个专用分隔符——**空白符 blank `_`**（公式中记作 $\varnothing$，它不是普通静音，只负责在需要时隔开相同字母），并定下不可颠倒的两步折叠算子 $\mathcal{B}$：**① 先把相邻相同字符压成一个；② 再删掉所有 blank `_`**。看图 144：路径 `b - o - _ - o - k` 中间的 `_` 把两个 `'o'` 隔开，先去重不变、再删 `_` 精准还原出 **`"book"`**；若是先删 `_` 再去重，就又撞毁回 `"bok"`。

![图144 CTC 空白符折叠法则与 5 帧格点路径追踪（"book" vs. "bok"）](../figures/fig144_concept_ctc_trellis_collapse.png)

*图 144 展示 5 帧路径折叠法则：绿色路径靠中间空白符 `∅` 隔开两个 `'o'` 准确拼出 `"book"`，红色路径漏掉空白符导致两 `'o'` 相邻合并成 `"bok"`。*

**第二步：极简 3 帧纯整数概率矩阵——15 秒口算把合法路径全加起来**。训练时既然不知道哪条对齐路径是唯一真值，CTC 的想法朴素而彻底：**把所有折叠后能拼出目标文本的合法路径概率全部加起来**。拿一个仅含 `3` 帧、词表 `{"_", "a"}` 的纯整数矩阵亲手算 15 秒——假设每一帧模型都按十分制给 `_` 打 **`6` 分**（概率 `0.6`）、给 `a` 打 **`4` 分**（概率 `0.4`），3 帧全部 $2^3 = 8$ 条路径总分之和为 $10^3 = \mathbf{1{,}000}$：

| 帧路径 $(t=1, 2, 3)$ | 折叠结果 $\mathcal{B}(\boldsymbol{\pi})$ | 纯整数得分（分母 `1,000`） | 归类与结论 |
|---|---|---:|---|
| `(_, _, _)` | `""`（空串） | $6 \times 6 \times 6 = \mathbf{216}$ | **贪心单路径最高，却错输出空串！** |
| `(a, _, a)` | `"aa"` | $4 \times 6 \times 4 = \mathbf{96}$ | 中间 `_` 隔开双写 `'a'` |
| `(_, _, a)` / `(_, a, _)` / `(a, _, _)`（3 条） | `"a"` | $3 \times (6 \times 6 \times 4) = \mathbf{432}$ | 各占 `144` |
| `(_, a, a)` / `(a, a, _)`（2 条） | `"a"` | $2 \times (6 \times 4 \times 4) = \mathbf{192}$ | 各占 `96` |
| `(a, a, a)`（1 条） | `"a"` | $4 \times 4 \times 4 = \mathbf{64}$ | 连发三帧折叠成单 `'a'` |
| **全部 6 条 `"a"` 路径相加** | **`"a"`** | **$432 + 192 + 64 = \mathbf{688}$** | **总概率 `68.8%`，逾贪心 `21.6%` 三倍！** |

核对总和：$216 + 96 + 688 = \mathbf{1{,}000}$ 分毫不差。这笔 15 秒口算顺带揭穿了推理期**贪心解码的致命盲区**：逐帧挑最高分只看单条路径 `(_, _, _)`（`21.6%`），却漏掉了 `6` 条条条通向 `"a"` 的路径合并出的 `68.8%` 边缘总概率！运行微玩具 `.venv/bin/python scripts/omni_lab.py toy 04`（内置 5 帧“你好”矩阵，贪心漏掉“好”、前缀 DP 边际和完整救回“你好”）即可亲眼验证。

**第三步：从加法自然长出前向动态规划**。3 帧只有 8 条路可以手加，但 50 帧有 $2^{50}$ 条路会撑爆宇宙。仔细看上面 6 条 `"a"` 路径的求和过程——其实不必记住历史走过哪条路，只需把目标句前后和字间全插上 blank 排成长度为 $S = 2U + 1$ 的扩展轨 `[∅, y1, ∅, ..., yU, ∅]`（1-based 状态 $s \in \{1,\dots,S\}$），然后**按每一帧落脚在扩展轨的第几格，把上一帧能合法走过来的总分相加，再乘本帧得分**！

![图 4-SVG-1 CTC 扩展序列跳格合法与禁止规则示意](../figures/svg/svg_ch04_ctc_trellis_rules.svg)

*图 4-SVG-1 标出扩展轨跳格规则：每步可留在原地（$s$）、前进一格（$s-1$），或跨过空白跳两格（$s-2$）；但遇到当前格是空白，或前后两字相同（如 `"book"` 的两个 `'o'`）时，跳两格被打红叉禁止。*

拿上面 3 帧 `"a"`（扩展轨 `[∅, a, ∅]`，$S=3$，每帧得分 `_ = 6, a = 4`）直接填完一张 3 行格表，亲眼验证递推与穷举逐位一致：

| 扩展状态 $s$ | $t=1$ 得分（起步二选一） | $t=2$ 得分（合规前驱相加 × 本帧得分） | $t=3$ 得分（合规前驱相加 × 本帧得分） |
|---|---:|---:|---:|
| $s=1\ (\varnothing)$ | `6` | $6 \times 6 = \mathbf{36}$ | $36 \times 6 = \mathbf{216}$（空串路径） |
| $s=2\ (\mathrm{a})$ | `4` | $(6 + 4) \times 4 = \mathbf{40}$ | $(36 + 40) \times 4 = \mathbf{304}$ |
| $s=3\ (\varnothing)$ | `0`（起步不可达） | $(4 + 0) \times 6 = \mathbf{24}$ | $(40 + 24) \times 6 = \mathbf{384}$ |

把最后一帧的合法终局（停在末字 $s=2$ 或尾空白 $s=3$）相加：$304 + 384 = \mathbf{688}$——与刚才穷举 `6` 条路径相加得到的 **`688`** 一字不差，计算量却从指数级暴降到 $O(TU)$！

为防几十帧小数连乘下溢成零，计算机把乘法搬进对数域变加法（令 $\ell_{t,k}=\ln P(k\mid\mathbf{h}_t)$、$\alpha_t(s)=\ln\tilde{\alpha}_t(s)$，普通加法改由对数域加法 `logsumexp` 完成），再从尾向头对称倒推不含帧 $t$ 发射的后向变量 $\beta_t(s)$（因 $\ln 1 = 0, \ln 0 = -\infty$，故终值 $\beta_T(S-1)=\beta_T(S)=0$），合并得到 CTC 完整前向–后向与梯度总式：

$$
\begin{aligned}
\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) &= \mathrm{logsumexp}\!\bigl(\alpha_T(S-1),\; \alpha_T(S)\bigr), \\
\alpha_t(s) &= \ell_{t, y'_s} + \mathrm{logsumexp}_{r \in \mathcal{N}_{\mathrm{fwd}}(s)}\!\bigl(\alpha_{t-1}(r)\bigr), \\
\beta_t(s) &= \mathrm{logsumexp}_{r \in \mathcal{N}_{\mathrm{bwd}}(s)}\!\bigl(\beta_{t+1}(r) + \ell_{t+1, y'_r}\bigr), \\
\gamma_t(s) &= \exp\!\bigl(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})\bigr), \qquad
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = P(k \mid \mathbf{h}_t) - \sum_{s:\, y'_s = k} \gamma_t(s)
\end{aligned} \tag{4-1}
$$

> **符号速译**：$\mathbf{y}'$ 为长 $S=2U+1$ 的插空扩展轨；$\mathcal{N}_{\mathrm{fwd}}(s)$ 仅当 $s \ge 3 \wedge y'_s \ne \varnothing \wedge y'_s \ne y'_{s-2}$ 时含跨空跳两格 $s-2$，否则为 $\{s, s-1\}\cap\{1,\dots,S\}$（后向 $\mathcal{N}_{\mathrm{bwd}}(s)$ 对称）；$\gamma_t(s)$ 是所有合法路径投票算出的帧 $t$ 软对齐占比（每帧和为 `1`）。末行梯度直觉极简：**模型当前预测概率 − 全部合法路径投给符号 $k$ 的软真值占比**（同单帧交叉熵，只是把硬 `0/1` 换成了动态规划算出的软占比）。

推理期要避免贪心漏字，须用**前缀束搜索（Prefix Beam Search）**逐帧合并等价前缀，但每个候选前缀 $\ell$ 必须拆成**以空白结尾 $P_{\mathrm{b}}(\ell, t)$** 与**以非空白结尾 $P_{\mathrm{nb}}(\ell, t)$** 两轨（合计 $P(\ell, t) = P_{\mathrm{b}} + P_{\mathrm{nb}}$）——只有记住末帧是不是空白，下一帧再来相同字母时才知道该原地合并（非空白尾）还是追加成双写词（空白尾）：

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

> **符号速译**：$\ell_{\mathrm{end}}$ 为前缀末字，$\ell \oplus k$ 为末尾拼字（空串跳过第 2 行、第 3 行恒走 $k \ne \ell_{\mathrm{end}}$ 分支）。沿着上面 3 帧 `[6, 4]` 十分制手算前 2 帧即可看清双轨汇总：$t=1$ 时空串 `""` 空白尾 `6`、`"a"` 非空白尾 `4`；到 $t=2$ 时，`"a"` 的空白尾收进 $4\times 6 = 24$（路径 `a,_`），非空白尾收进 $6\times 4 + 4\times 4 = 40$（路径 `_,a` 与 `a,a`），两轨合计 **`64 / 100`**，已远超空串的 `36 / 100`。大束宽前缀搜索与精确前向 DP 在 `E04-02` 上完全吻合。

**束宽 $B=2$ 中文 3 步前缀剪枝树（同音字竞跑）**：面对中文海量同音字，前缀束搜索每步仅保留总分前 $B$ 个前缀（其余当场剪枝）。设音频对应“他买”，每帧仅列出核心候选发射概率——$t=1$（`他:0.45, 她:0.40, 塌:0.15`），$t=2$（`_:0.80, 他:0.10, 她:0.10`），$t=3$（`买:0.70, 埋:0.20, _:0.10`），外接轻量语言模型奖分（`"他买"/"她买"` 无罚、生僻组合 `"塌埋"` 乘 `0.1`），追踪 $B=2$ 的 3 步剪枝：

```text
t=1 展开: "他"(0.45) | "她"(0.40) | "塌"(0.15)
          ──▶ B=2 剪枝: 留 "他"(0.45), "她"(0.40); 剪掉 "塌"
              │            │
t=2 吸收: "他": P_b=0.36 + P_nb=0.045 = 0.405
          "她": P_b=0.32 + P_nb=0.040 = 0.360   (空白与拖音同前缀合并)
              │            │
t=3 拼字: "他买"(0.2835) | "她买"(0.2520) | "他埋"(0.0810)
          ──▶ B=2 终选: "他买"/"她买" 留存, "塌埋"早已剪除
```

这棵 3 步树点明两条工程要点：其一，$t=2$ 上 `"他,_"` 与 `"他,他"` 合并进同一前缀 `"他"`，避免了同义路径挤占有限束宽；其二，低概率生僻前缀 `"塌"` 在 $t=1$ 即被剪枝，第 3 步连 `"塌埋"` 都无需展开，但若首字声学含糊导致真值在 $t=1$ 意外掉出前 $B$ 名，后续语言模型再强也救不回来，因此真实中文场景常取 $B \in [8, 16]$。

<a name="sec-4-1-2"></a>

### 4.1.2 从一维 CTC 到二维 $(t, u)$ RNN-T 格点推导

CTC 存在两道结构限制：假设帧间条件独立（无内置语言模型），且硬要求输出字数 $U \le T$。**RNN 换能器（RNN-T，`arXiv:1211.3711`）**将一维传送带升级为横轴为音频帧 $t \in \{1,\dots,T\}$、纵轴为已写字数 $u \in \{0,\dots,U\}$ 的二维棋盘：每步要么发空白向右消费一帧（$t \to t+1$），要么写实字向上推进一格（$u \to u+1$），允许单帧连续垂直吐字解除 $U \le T$ 限制，并由预测网络 $\mathbf{g}_u$ 随时看见已写上文。

![图 4-SVG-2 CTC 路径折叠与 RNN-T/TDT 二维格点对比](../figures/svg/svg_ch04_ctc_rnnt_grid.svg)

*图 4-SVG-2 对照 `(a)` 1D CTC（步数 $=T$）、`(b)` 2D RNN-T（横走空白、竖走吐字，解除 $U \le T$ 约束）与 `(c)` TDT 斜弧跳帧（单步同步预测跨帧时长 $d$，省去大量稳态空白步）。*

RNN-T 的**联合网络（Joiner）**把声学特征 $\mathbf{h}_t$ 与文本预测状态 $\mathbf{g}_u$ 配对相加，产出每格的转移概率（空白 $\varnothing(t,u)$、下一实字 $y(t,u)$）。注意三节前向口径微调：**CTC 的 $\alpha_t(s)$ 已含本格发射；RNN-T 的 $\alpha(t,u)$ 与 TDT 的 $\alpha_{\mathrm{TDT}}(t,u)$ 均不含本格发射**，因此 RNN-T 抵达右上角 $(T,U)$ 后须再乘末帧退出空白 $\varnothing(T,U)$ 才收工：

$$
\begin{aligned}
\mathbf{z}_{t,u} &= \mathbf{W}_{\mathrm{out}}\,\phi\!\left(\mathbf{W}_{\mathrm{enc}}\mathbf{h}_t + \mathbf{W}_{\mathrm{pred}}\mathbf{g}_u + \mathbf{b}\right), \qquad P(k \mid t, u) = \mathrm{softmax}(\mathbf{z}_{t,u})_k, \\
\alpha(t, u) &= \alpha(t-1, u)\,\varnothing(t-1, u) + \alpha(t, u-1)\,y(t, u-1), \qquad \alpha(1, 0) = 1, \\
P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X}) &= \alpha(T, U)\,\varnothing(T, U), \qquad \mathcal{L}_{\mathrm{RNN\text{-}T}} = -\ln P_{\mathrm{RNN\text{-}T}}(\mathbf{y} \mid \mathbf{X})
\end{aligned} \tag{4-3}
$$

> **符号速译与 15 秒 $2\times 2$ 棋盘心算（`E04-03`）**：$\phi$ 为 $\tanh$ 或 ReLU，越界项为 `0`（工程在对数域以 `logaddexp` 累加，显存用 `Pruned RNN-T` 剪枝压十倍）。设 $T=2, U=1$，边概率标在下方箭头上，从左下角 $(1,0)$ 起步：
>
> ```text
> u=1 ("a") :  (1,1) [0.6] ── ∅: 0.5 ──▶ (2,1) [0.5] ── 退出∅: 0.8 ──▶ 终点 0.40
>                 ▲                         ▲
>               a: 0.6                    a: 0.5
>                 │                         │
> u=0 ("")  :  (1,0) [1.0] ── ∅: 0.4 ──▶ (2,0) [0.4]
>                 t=1 (第 1 帧)              t=2 (第 2 帧)
> ```
>
> 汇入右上角 $(2,1)$ 得左来 $0.6\times 0.5 = 0.3$ 加下来 $0.4\times 0.5 = 0.2$，合计 **`0.5`**；再乘退出空白 `0.8` 得总概率 **`0.40`**（正好等于先上后右 `0.24` 加先右后上 `0.16`）。推理期须设单帧吐字上限（如 `max_symbols_per_step = 5`），防止噪声下陷入竖直死循环。

<a name="sec-4-1-3"></a>

### 4.1.3 Token 与时长联合换能器（TDT）跳帧加速

标准 RNN-T 耗费大量步数在长元音和静音里逐帧发空白。**TDT（`arXiv:2304.06795`）**让联合网络拆出两个条件独立的输出头——符号头 $P_{\mathrm{tok}}$ 与时长头 $P_{\mathrm{dur}}$，吐字的同时预测往右跨过几帧 $d \in \{0,\dots,D_{\max}\}$（空白符禁止 $d=0$ 防原地死循环），沿斜弧跨帧大步跃过稳态区，并把终局设在音频结束后的虚拟边界格 $T+1$（当 $D_{\max}=1$ 且非空白锁死 $d=0$、空白锁死 $d=1$ 时精确退化回式 4-3）：

$$
\begin{aligned}
P(v, d \mid t, u) &= P_{\mathrm{tok}}(v \mid t, u)\cdot P_{\mathrm{dur}}(d \mid t, u), \qquad d \in \{0, 1, \dots, D_{\max}\}, \\
\alpha_{\mathrm{TDT}}(t, u) &= \sum_{d=1}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u)\, P_{\mathrm{tok}}(\varnothing \mid t-d, u)\, P_{\mathrm{dur}}^{(\varnothing)}(d \mid t-d, u) \\
&\quad + \sum_{d=0}^{D_{\max}} \alpha_{\mathrm{TDT}}(t-d, u-1)\, P_{\mathrm{tok}}(y_u \mid t-d, u-1)\, P_{\mathrm{dur}}(d \mid t-d, u-1)
\end{aligned} \tag{4-4}
$$

> **符号速译与 15 秒心算（`E04-04`）**：$D_{\max}$ 工业常取 `4`，$P_{\mathrm{TDT}} = \alpha_{\mathrm{TDT}}(T+1, U)$。
>
> - **先看 4 格跳步汇合（$T=2, U=1, D_{\max}=2$）**：设非空白与空白步长在 $d\in\{1,2\}$ 各取 `0.5`，符号概率同上棋盘。起点 $(1,0)=1$；向右到 $(2,0)$ 得 $1\times 0.4\times 0.5 = \mathbf{0.20}$；斜跳 1 帧到 $(2,1)$ 得 $1\times 0.6\times 0.5 = \mathbf{0.30}$；最终汇入虚拟终点 $(3,1)$ 的三条路是**一步直跳 $d=2$**（$1\times 0.6\times 0.5 = 0.30$）、**先写后空**（$0.30\times 0.8\times 0.5 = 0.12$）与**先空后写**（$0.20\times 0.5\times 0.5 = 0.05$），合计 **`0.47`**。
> - **再看 100 帧步数提速**：在 `100` 帧、`16` 词话语（每词占 `4` 帧、词间 `2` 帧静音）上，标准 RNN-T 需评估 `16 + 100 = 116` 次 Joiner；$D_{\max}=4$ 的 TDT 每词一步斜跳 4 帧、静音 17 步跨过，合计仅 **`33` 次**（降 `71.6%`，提速 **`3.5×`**）且天然附带词级起止时间戳。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim04_ctc_rnnt_lattice.html?embed=1" data-sim-title="Sim-04 真核实验室：CTC 路径折叠与 RNN-T / TDT 二维格点动态规划">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-04 真核实验室——CTC 路径折叠与 RNN-T / TDT 二维格点动态规划
      <span class="sim-embed-sub">按需加载 · 实时切换 BOOK 空白分隔、2 帧贪心反例与二维 (t, u) 格点，亲手验证前向 DP、RNN-T 垂直吐字与 TDT 跳帧加速</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim04_ctc_rnnt_lattice.html" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-4-1-4"></a>

### 4.1.4 AED、混合 CTC/AED 联合解码与 Encoder–Projector–LLM 架构

**注意力编码器-解码器（AED）**（如 **Whisper** `arXiv:2212.04356`：固定 `30 s` 梅尔窗配多任务控制前缀，推理靠 `zlib` 压缩比 `>2.4` 检测、`no_speech_prob` 静音过滤与温度退火回退三道防线防复读）用全局交叉注意力看完整句再写作；**Encoder–Projector–LLM（LLM-ASR）**（代表 **SLAM-ASR** `2402.08846`、**Seed-ASR** `2407.04675`、**Qwen3-ASR** `2601.21337`）则经投影器把 `12.5 Hz` 声学特征拼在提示词 $\mathbf{p}_{\mathrm{ctx}}$ 后送进大模型直接复用语义与纠错能力。为防纯自回归失去时间单调护栏在长音频上飘移或复读，工业界常用权重 $\lambda \approx 0.3$ 做混合 CTC/AED 联合训练与打分：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{AED}} &= -\sum_{u=1}^{U} \ln P\!\left(y_u \;\middle|\; \mathbf{y}_{<u},\, \mathbf{H}\right), \qquad
\mathcal{L}_{\mathrm{hybrid}} = \lambda\,\mathcal{L}_{\mathrm{CTC}} + (1-\lambda)\,\mathcal{L}_{\mathrm{AED}}, \\
\mathcal{L}_{\mathrm{LLM\text{-}ASR}} &= -\sum_{u=1}^{U} \ln P_{\theta}\!\left(y_u \;\middle|\; \mathbf{p}_{\mathrm{ctx}},\, \mathrm{Proj}_\psi(\mathrm{Enc}_\phi(\mathbf{X})),\, \mathbf{y}_{<u}\right)
\end{aligned} \tag{4-5}
$$

> **符号速译与 15 秒纠错心算（`E04-05`）**：$\mathbf{H}=\mathrm{Enc}_\phi(\mathbf{X})$ 为 Conformer / FastConformer / AuT 编码特征，$\mathbf{y}_{<u}$ 为已生成上文。假设复读错句因注意力回头拿到更高的 AED 对数分 `-1`（正确句为 `-2`），但因缺声学帧支撑，其 CTC 单调对数分暴跌至 `-10`（正确句为 `-1`）；接入 $\lambda=0.3$ 联合打分后，正确句得 $0.3(-1)+0.7(-2)=\mathbf{-1.7}$，轻松压倒复读句的 $0.3(-10)+0.7(-1)=\mathbf{-3.7}$。超 30 秒长录音时间戳对齐可接 WhisperX（`2303.00747`）或非自回归 `Qwen3-ForcedAligner-0.6B`（`2601.21337`）。

![图25 中文专精 ASR 同口径 CER 对比与长静音幻觉 VAD 门控效应](../figures/fig25_ch05_ctc_vs_aed_wer.png)

*图 25 左栏对比远场会议中文 CER（专精 `FireRed-LLM` `4.7%` vs 通用 `Whisper-v3` `18.9%`）；右栏揭示无 VAD 保护的 AED / LLM-ASR 超过 `10 s` 静音后幻觉率冲破 `50%～80%`，而 VAD 门控与帧同步 CTC / RNN-T 全程压在 `<3%`。*

![图104 Encoder-Adaptor-LLM 语音识别全链路：5 秒张量逐级降采样、三类适配器与热词 ITN 示意](../figures/fig104_concept_llm_asr_pipeline.png)

*图 104 展示 `5 s · 16 kHz`（`80,000` 点）语音经 VAD、梅尔谱、编码器与适配器压至 `63` 步送入 LLM 解码，再配辅助 CTC 时间戳与后置 ITN 的完整管线。*

| 识别范式 | 时间对齐方式 | 长度限制与内置语言模型 | 静音幻觉风险与典型定位 |
|---|---|---|---|
| **CTC** | 帧同步单调折叠 | 须 $U \le T$、帧间条件独立 | 风险极低；极速非自回归与辅助对齐头 |
| **RNN-T** | 二维 $(t,u)$ 单调格点 | 解除 $U \le T$、内置预测网络 | 风险极低（须限单帧吐字）；端侧实时流式 |
| **TDT** | 二维格点 + 跨帧跳步 $d$ | 解除 $U \le T$、Joiner 减步 `2–5×` | 风险极低；高吞吐流式与自带词级时间戳 |
| **AED / LLM-ASR** | 全局注意力 / 模态拼接 | 无硬单调约束、最强语境纠错 | 长静音易失锚幻觉；多语高精度与指令跟随 |

![图 4-ARCH-1：四代语音识别架构全景对照（Whisper / Parakeet-TDT / Granite TurboCTC / Qwen3-ASR）](../figures/svg/svg_arch_ch04_whisper_parakeet_qwen3asr.svg)

*图 4-ARCH-1 拆解四代语音识别旗舰的数据流、帧率压缩与防幻觉机制：从 30 秒整块自回归听写，演进到跳帧换能器、单遍并行极速 CTC，以及 12.5 Hz LLM-ASR 联合强制对齐与静音门控。*

**四代旗舰 1-2-1 架构剖析**：

- **一条演进主线**：四款代表沿着“**声学压缩率越来越高、单调对齐与语境纠错越来越分明**”演进——从 50 Hz 整块编解码走向 12.5 Hz 轻量跳帧、单遍非自回归并行，以及原生对接大模型的跨模态投影。
- **两组关键对比**：① **整块 AED vs. 跳帧/并行非自回归**——`Whisper` 强制补零至 30 s（`(B, 1500, 1280)`）换取多语零样本开箱即用，却拖慢短句且在长静音下依赖三道启发式防线防复读；`Parakeet-TDT` 借 8× 下采样 FastConformer（12.5 Hz）与 $d\in\{0..4\}$ 斜弧跳帧将吞吐推至 `14,320×` 且自带词时间戳；`Granite 5.0 TurboCTC` 更用金字塔 Conformer 一次并行输出全部帧分布，将吞吐拉到 `21,435×`、静音幻觉压至 `< 3%`（同理，**SenseVoice** 等非自回归多任务语音理解模型亦凭单遍并行兼顾转写、语种与情感事件识别，延迟仅十毫秒级）。② **通用投影器与 LLM-ASR 闭环**——`Qwen3-ASR` 用 12.5 Hz AuT 编码器与帧拼接线性投影接入大模型（另有 **Q-Former** 滑窗查询变换器按固定查询数压缩长音频特征，压缩率高但时间边界略平滑，源码对照见 [`HB-02 §2.2`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-2-2)），以 30 语 + 22 方言上下文纠错把 9-Set WER 压至 `6.15%`，再旁挂 `Qwen3-ForcedAligner-0.6B` 精定词边界并以 VAD + LCP 锁死幻觉。
- **一句选型边界**：离线极速批转写选 `Granite 5.0 TurboCTC` 或 `Parakeet-TDT`，高噪声多方言与指令纠错选 `Qwen3-ASR`（必挂 VAD 静音门控），并严守“不混排 A100 8-Set 与 H200 9-Set”的评测铁律。

<a name="sec-4-1-5"></a>

### 4.1.5 现役开源 ASR 核心支柱对照（严格锁口径）

对比 ASR 榜单不能跨测试集与硬件混排。下表聚焦现役开源支柱与经典 A100 锚点（商业 API 价目、7/8/9 集跨季细目与完整复现配方归口 [`ecosystem.html#tab-sota`](../site/ecosystem.html#tab-sota) 与 [`HB-02 §4`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-4)）：

| 现役开源支柱（参数） | 架构路线 | 评测口径与 WER / CER（% $\downarrow$） | 吞吐 $\mathrm{RTFx}$ | 商用许可与定位 |
|---|---|---|---|---|
| **Cohere Transcribe 2**（2B） | FastConformer + 轻 AED | 9-Set: **4.97**（7 集 `4.39`） | $8{,}718\times$（H200） | Apache-2.0；14 语高精度支柱 |
| **Nemotron 3.5 Transcribe**（30B-A4B） | 长窗编码 + MoE | 9-Set: **6.13**（7 集 `5.51`） | $473\times$（H200） | OpenMDW-1.1；1h 上下文多任务 |
| **Qwen3-ASR-1.7B** | AuT 12.5 Hz + Qwen3 | 9-Set: **6.15**（7-Set `5.59`） | $836\times$（H200） | Apache-2.0；30 语 + 22 方言 |
| **Granite 5.0 TurboCTC**（470M） | 金字塔 Conformer + CTC | 9-Set EN-v1: 7.41 | **$21{,}435\times$**（H200） | Apache-2.0；极速非自回归标杆 |
| **Parakeet-TDT-0.6B v3** | FastConformer + TDT | 9-Set: 6.95（8-Set `6.32`） | $14{,}320\times$（H200） | CC-BY-4.0；25 欧语跳帧流式 |
| **FireRedASR2S**（LLM 全栈） | 编码器 + LLM + VAD/Punc | 中文 4 集均 CER: **2.89** | — | Apache-2.0；中文及 19 方言 |
| **Canary-Qwen-2.5B**（8-Set 锚点） | FastConformer + Qwen3 | 8-Set: **5.63**（A100） | $418\times$（A100） | CC-BY-4.0；照 `Whisper-v3`（`7.44%`） |

![图26 开源 ASR Legacy 8-Set 精度排名与精度-吞吐帕累托前沿对比](../figures/fig26_ch05_open_asr_frontier.png)

*图 26（Legacy 8-Set A100 口径，右栏右上更优）中，`Canary-Qwen-2.5B`（`5.63% / 418×`）与 `Parakeet-TDT-0.6B v2`（`6.05% / 3,386×`，约 Whisper `23×` 提速）组成双点帕累托前沿；左上灰框另行隔离 H200 9-Set 新版以免混排。*

---

<a name="sec-4-2"></a>

## 4.2 流式转写、热词偏置、幻觉抑制与后 ASR 文本层

实时字幕与 Voice Agent 拼的不仅是离线平均 WER，更是首字速度、断句稳健度、热词命中率以及能否挡住静音幻觉与脏文本。

<a name="sec-4-2-1"></a>

### 4.2.1 `[★★ 进阶选读]` 流式分块因果编码、CIF 对齐与三规则端点检测

实时流式改造把双向自注意力改为 `160～1,280 ms` 因果分块并跨块复用 KV 缓存（如 `CUSIDE`、`SpeechLLM-XL`、`NIM4-ASR` 与延迟提交策略）。Paraformer 等非自回归流式模型用[第 2 章 §2.4.3](02_acoustic-frontends-ssl.md#sec-2-4-3)的 **CIF 水杯蓄水**把帧聚成字向量，而判别“何时说完断句提交 `[final]`”则交由显式**三规则端点检测**（或由 `Parakeet-Realtime-EOU-120M` 内化进声学模型）——三条规则命中任一条（$\vee$）即刻断句：

$$
\mathrm{End}(s_{\mathrm{trail}}, h_{\mathrm{sp}}, d_{\mathrm{utt}}) =
\mathbb{I}\!\left[d_{\mathrm{utt}} \ge D_{\mathrm{ep},3}\right] \;\vee\;
\mathbb{I}\!\left[\neg h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},1}\right] \;\vee\;
\mathbb{I}\!\left[h_{\mathrm{sp}} \wedge s_{\mathrm{trail}} \ge D_{\mathrm{ep},2}\right] \tag{4-6}
$$

> **符号速译（`E04-06` 典型阈值与 5 帧 CIF 水杯对照）**：$s_{\mathrm{trail}}$ 为当前连续尾静音时长，$h_{\mathrm{sp}}$ 标示本句是否已出字，$d_{\mathrm{utt}}$ 为单句累计时长。三规则阈值分工明确：

| 规则编号 | 触发场景 | 人话条件与典型阈值（`E04-06`） | 解决的流式痛点 |
|---|---|---|---|
| **规则 1** | 误唤醒一直无人开口 | 未出字（$\neg h_{\mathrm{sp}}$）且尾静音 $\ge 1.80\ \mathrm{s}$ | 防止空等死锁，静音超时立即退出 |
| **规则 2** | 说完一句话自然停顿 | 已出字（$h_{\mathrm{sp}}$）且尾静音 $\ge 0.45\ \mathrm{s}$ | 放过 `0.30 s` 换气不断句，说完快速提交 |
| **规则 3** | 连续不停长独白 | 单句累计时长 $\ge 12.0\ \mathrm{s}$ | 防止超长独白撑爆流式缓存 |

配套的 **CIF 水杯蓄水**把每帧权重往容积 `10`（对应 $\beta_{\mathrm{cif}}=1.0$ 放大 `10×`）的水桶里倒：5 帧权重 `[4, 4, 5, 4, 3]` 前两帧蓄到 `8`；第 3 帧倒入 `5` 达 `13 ≥ 10`，切出 `2` 凑满触发第 1 字、余量 `3` 滚入下一桶；第 4 帧加 `4` 到 `7`、第 5 帧加 `3` 刚好满 `10` 触发第 2 字，整句总量 `20` 精准切成 `2` 字。

![图27 流式分块延迟与识别精度权衡及 RNN-T 与 TDT 跳帧解码步数对比](../figures/fig27_ch05_rnnt_streaming_latency.png)

*图 27 左栏显示远场会议对前瞻块长远比洁净语音敏感（`160 ms` 放宽至离线，会议 CER 从 `10.5%` 降至 `7.1%`）；右栏显示 $d_{\max}=4$ 的 TDT 在 30 s 语音上将 Joiner 评估步数砍掉约 `59%`。*

<a name="sec-4-2-2"></a>

### 4.2.2 上下文热词偏置：提示词稀释、前缀树浅融合与 TCPGen

往 LLM 提示词塞超过 `100～500` 条热词会稀释注意力并诱发假阳性。**树约束指针生成器（TCPGen，`arXiv:2109.00627`）**把热词编成子词前缀树 $\mathcal{T}$——每当走出前缀节点时，仅给树上合法后续分支分配指针概率 $P_{\mathrm{ptr}}$，再经可学门控 $p_{\mathrm{gen}}$ 与基座声学分布混合（超大词库可先借跨模态检索召回前 $K$ 条热词）：

$$
P(y_u \mid \mathbf{y}_{<u}, \mathbf{X}, \mathcal{T}) = \left(1 - p_{\mathrm{gen}}\right) P_{\mathrm{ptr}}(y_u \mid \mathbf{y}_{<u}, \mathcal{T}) + p_{\mathrm{gen}}\, P_{\mathrm{base}}(y_u \mid \mathbf{y}_{<u}, \mathbf{X}) \tag{4-7}
$$

> **符号速译与 15 秒心算（`E04-07`）**：$p_{\mathrm{gen}} \in [0, 1]$ 越大越信任基座 $P_{\mathrm{base}}$（无合法热词后续时自动退回纯基座）。设 $p_{\mathrm{gen}} = 0.5$，热词首字基座仅给 `0.2`、错词给 `0.6`，指针给热词 `0.8`：融合后热词涨至 $0.5\times 0.8 + 0.5\times 0.2 = \mathbf{0.5}$，压过错词的 $0.5\times 0.6 = \mathbf{0.3}$。在免重训前缀树浅融合里，每步加奖分 $\beta_{\mathrm{hw}}$（跳出树即退还预支分），总加分须大于含糊音对数似然差、且严控小于清晰普通词的声学差以防误改。

<a name="sec-4-2-3"></a>

### 4.2.3 `[★★ 进阶选读]` 静音幻觉机理、注意力探针与幻觉空间投影

**Careless Whisper**（`arXiv:2402.08021`）与 **Calm-Whisper**（`arXiv:2505.12969`）证实，AED 静音幻觉集中爆发于少数异常解码头。除前端挂载神经 VAD（Silero / FireRedVAD）与禁用噪声段续写外，推理期可布设两道正交数学防线：① **注意力报警器**盯住音频总权重 $\mathrm{AUDIORATIO}$ 与归一化熵——正常听写时模型紧盯局部声学帧（权重高、熵低），静音失锚时音频总权重暴跌至 `0.12`、熵触顶 `1.0`；② **正交补投影“扣影子”**（`arXiv:2609.04561`）离线用纯静音标定抽出正交幻觉轴 $\mathbf{U}$，上线时直接从解码隐状态 $\mathbf{h}$ 中减去沿 $\mathbf{U}$ 的投影影子 $\mathbf{U}(\mathbf{U}^\top\mathbf{h})$：

$$
\begin{aligned}
\mathrm{AUDIORATIO} &= \sum_{j \in \mathcal{A}} w_j, \qquad
\mathrm{AUDIOENTROPY}_{\mathrm{norm}} = -\frac{1}{\ln |\mathcal{A}|}\sum_{j \in \mathcal{A}} \frac{w_j}{\mathrm{AUDIORATIO}} \ln \frac{w_j}{\mathrm{AUDIORATIO}}, \\
\mathbf{P}_{\perp} &= \mathbf{I}_d - \mathbf{U}\mathbf{U}^\top, \qquad \mathbf{h}' = \mathbf{P}_{\perp}\mathbf{h} = \mathbf{h} - \mathbf{U}\!\left(\mathbf{U}^\top\mathbf{h}\right)
\end{aligned} \tag{4-8}
$$

> **符号速译与 10 秒 2D 整数心算（`E04-08`）**：$\mathcal{A}$ 为音频键索引集，$w_j$ 为注意力权重；$\mathbf{U}^\top\mathbf{U}=\mathbf{I}_r$ 为幻觉子空间正交基。设水平轴 $\mathbf{u}=(1,0)^\top$ 为幻觉方向、竖直轴为真语音方向，隐态 $\mathbf{h}=(3, 4)^\top$ 减去投影 $(3, 0)^\top$ 精准得 $\mathbf{h}'=\mathbf{(0, 4)^\top}$——幻觉清零且语音无损。

**试听对照（真实录音 + Audio Pack v2 咖啡馆噪声，试听前请调低音量）**：可先听 Audio Pack v2 同增益对照 [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) 与 [`hero_cafe_mix_snr5db.wav`](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav)，再按表听 5 段 ASR 退化现场（前 3 段共享增益 `1.005`，后 2 段为 LibriVox 真人连读 [`MANIFEST.json`](../assets/audio/real_voice/MANIFEST.json)）：

| 试听音频（16 kHz 单声道） | 电平 / 来源 | 聆听焦点 |
|---|---|---|
| [ch05_clean_speech_sim.wav](../codes/chapters/ch05/audio/ch05_clean_speech_sim.wav) | $-17.1$ / $-2.5\ \mathrm{dBFS}$（真实男声） | `0.10–2.46 s` 5 段清晰语音起音与干净间隙 |
| [ch05_noisy_snr5_sim.wav](../codes/chapters/ch05/audio/ch05_noisy_snr5_sim.wav) | $-15.9$ / $-1.4\ \mathrm{dBFS}$（`+5 dB` 咖啡馆） | 多人背景喧闹淹没轻辅音起音与高频共振峰 |
| [ch05_silence_halluc_trigger.wav](../codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav) | $-20.8$ / $-2.5\ \mathrm{dBFS}$（短语音+长底噪） | `0.56–2.56 s` 长达 `2.0 s` 低电平底噪尾段，模拟 AED 失锚幻觉区 |
| [rv_001_80.wav](../assets/audio/real_voice/rv_001_80.wav) / [rv_002_20.wav](../assets/audio/real_voice/rv_002_20.wav) | LibriVox PD Mark 1.0 真人朗读 | 真实连读、弱读与呼吸停顿，检验无语言模型 CTC 边界 |

![图28 流式部分结果稳定器闪烁抑制与滞后权衡及噪声 ASR 置信度校准可靠性曲线](../figures/fig28_ch05_post_asr_stabilizer.png)

*图 28 左栏显示 `W=4, k=2` 稳定器仅付 `50 ms` 滞后就把字幕闪烁率从 `24.3%` 压至 `3.0%`；右栏揭示噪声下未校准 ASR 严重过自信（`ECE=0.110`），经温度校准压降 `13×` 至 `0.008` 方可防止下游 Agent 误调工具。*

<a name="sec-4-2-4"></a>

### 4.2.4 后 ASR 文本层：LCP 稳定器、DF-ASR 语义感知 ITN 与叠字清洗

ASR 输出与下游 LLM 之间需架设**后 ASR 文本层**（与[第 5 章 §5.3](05_tts-speech-generation.md#sec-5-3) 的 Pre-TTS 文本前端严格互逆）。防字幕闪回采用**最长公共前缀（LCP）稳定器（LocalAgreement-$n$）**——左边已提交区 $\mathbf{c}_t$ 只进不退（$\mathbf{c}_{t-1} \preceq \mathbf{p}$），右边预览尾随新帧自由改写：

$$
\mathbf{c}_t = \arg\max_{\mathbf{p} \in \mathcal{C}_t,\; \mathbf{c}_{t-1} \preceq \mathbf{p}} |\mathbf{p}|, \qquad
\mathcal{C}_t = \left\{\mathbf{c}_{t-1}\right\} \cup \left\{\mathbf{s} : \mathrm{cnt}_W(\mathbf{s}) \ge m_{\mathrm{vote}}\right\} \cup \left\{\mathrm{LCP}(\mathcal{Q}_t) : |\mathcal{Q}_t| = W\right\} \tag{4-9}
$$

> **符号速译与 15 秒 5 步追踪（`E04-09`）**：$\mathcal{Q}_t$ 为最近 $W$ 步假设滑窗，$m_{\mathrm{vote}}$ 为提前提交票数（英文须回退到空格边界防拦腰截断单词）。用 `LocalAgreement-2`（$W=m_{\mathrm{vote}}=2$）看清第 3 步抖动成错字时，已提交区如何实现零回退：

| 步数 $t$ | 收到原始字幕 | 滑窗队列 $\mathcal{Q}_t$（$W=2$） | 公共前缀 $\mathrm{LCP}$ | 已提交区 $\mathbf{c}_t$ | 预览尾 |
|---|---|---|---|---|---|
| $t=1$ | `今天` | `[今天]`（未满窗） | — | `""` | `今天` |
| $t=2$ | `今天天` | `[今天, 今天天]` | `今天` | **`今天`**（前移） | `天` |
| $t=3$ | `今天甜气`（抖动） | `[今天天, 今天甜气]` | `今天` | **`今天`**（**零回退**） | `甜气` |
| $t=4$ | `今天天气`（恢复） | `[今天甜气, 今天天气]` | `今天` | **`今天`** | `天气` |
| $t=5$ | `今天天气不` | `[今天天气, 今天天气不]` | `今天天气` | **`今天天气`**（前移） | `不` |

紧接其后是两道文本卫生护栏：**DF-ASR 语义感知 ITN**（`2609.02901`，`E04-11`）区分 `REQUIRE-ITN`（日期金额转阿拉伯数字）与 `FORBID-ITN`（保护 `"三五个人"`、`"一心一意"`、`"万一"` 不被错改成 `"35个人"`）；**叠字清洗器**（`E04-10`）配 `SAFE_REDUPLICATION_CHARS` 白名单放行 `"爸爸/妈妈/慢慢/谢谢"` 压至 2 字，其余非法流式口吃一律压至 1 字（临床逐字保留填充词见 `CrisperWhisper` `2408.16589`）。

![图105 二维 RNN-T 格点与 TDT 跳帧转移及流式防闪烁稳定器与三规则端点架构示意](../figures/fig105_concept_rnnt_lattice_stabilizer.png)

*图 105 将左栏 RNN-T/TDT 格点与右栏 4 帧 LCP 稳定器、口吃清洗及三规则端点（式 4-6）串成完整流式转写闭环。*

<a name="sec-4-2-5"></a>

### 4.2.5 多语种句内语码转换、BPE 膨胀与混合错误率

中英混说（如 `"我们明天 sync 一下这个 PR"`）面临双重陷阱：低资源语种 BPE 生育率 $\Phi_L$（平均每词切出的子词段数）膨胀会击穿声文配比，单语语言模型先验则会把嵌入英文词强改成中文谐音。四把标尺协同量化并纠偏：声文长度比 $\rho_{\mathrm{a/t}}$、语码混合指数 `CMI`、帧级语种对齐打分 $s_{\mathrm{LAL}}$（挂帧级语种头松绑单语惩罚），以及中文字+英文词统一计错的混合错误率 **`MER`**（防纯空格 WER 把粘连汉字错率虚高数倍）：

$$
\begin{aligned}
\rho_{\mathrm{a/t}}(L) &= \frac{f_r}{r_w\,\Phi_L}, \qquad
\mathrm{CMI} = 100 \times \left(1 - \frac{\max_{l} w_l}{N_{\mathrm{tot}} - u_{\mathrm{ind}}}\right), \\
s_{\mathrm{LAL}}(y_u) &= \ln P_{\mathrm{ac}}(y_u \mid \mathbf{X}) + \gamma \ln P_{\mathrm{LM}}\!\bigl(y_u \mid \mathbf{y}_{<u},\ \hat{l}_{t(u)}\bigr), \qquad
\mathrm{MER} = \frac{N_{S,\mathrm{zh+en}} + N_{D,\mathrm{zh+en}} + N_{I,\mathrm{zh+en}}}{N_{\mathrm{char,zh}} + N_{\mathrm{word,en}}}
\end{aligned} \tag{4-10}
$$

> **符号速译与 15 秒心算（`E04-19`、`E04-20`）**：$r_w$ 为语速（词/秒），$w_l$ 为语种 $l$ 词数，$u_{\mathrm{ind}}$ 为标点数字数，$\hat{l}_{t(u)}$ 为帧级语种预测。在 10 词中英句中若 6 中 4 英，$\mathrm{CMI} = 100(1 - 6/10) = \mathbf{40\%}$；嵌入词 `sync` 在锁死中文先验时落后谐音 `-1.20`，接入帧级语种头 LAL 后翻盘领先 **`+1.60`**；用空格 WER 评无空格中文夹英文会把真实 `MER = 22.2%` 虚高至 `60.0%`。

![图80b 三语种 12.5 Hz 音频与 BPE 文本 token 长度比及 LAL 声学语种对齐边际翻转](../figures/fig80b_ch18_codeswitch_bpe_lal.png)

*图 80b 左栏显示约鲁巴语 `3.04×` BPE 膨胀如何压扁声文长度比，右栏直观呈现接入帧级语种头 LAL 后得分边际由负翻正救回嵌入英文词。*

---

<a name="sec-4-3"></a>

## 4.3 `[★★ 进阶选读]` 语音翻译与同声传译

<a name="sec-4-3-1"></a>

### 4.3.1 级联瓶颈与端到端多流同传

把源语音边听边译成目标文本（S2TT）或目标语音（S2ST），传统 `ASR → MT → TTS` 三级级联会串联 `3～5 s` 延迟并丢失原音色；现代端到端同传收敛为两条路线——**离散单元非自回归路线**（Meta `SeamlessStreaming`）与**多流延迟自回归路线**（Kyutai `Hibiki` 在单主干内以 `80 ms` 步长并行推进源音频、目标文本与错开 2 帧的目标语音流）：

```text
三级级联 :
  [=== 等整句 ASR (1.5s) ===]──▶[MT (0.8s)]──▶[TTS 起播 (0.9s)]   总滞后 3~5 s
多流同传 :
  源音频流  [a1][a2][a3][a4]... (80 ms/步)
  目标文本     [t1][t2][t3]... (边听边译)
  目标语音         [y1][y2]... (错位 2 帧 = 160 ms，直出保声纹译音)
```

<a name="sec-4-3-2"></a>

### 4.3.2 Wait-$k$ 策略与长度自适应平均滞后（LAAL）

经典固定策略 **Wait-$k$**（`arXiv:1810.08398`）先静听 $k$ 块源语，随后每吐 1 词再听 1 块，但在日/德（SOV 动词在句尾）译中/英（SVO）时易陷动词盲区。度量同传到底慢了几秒时，把真实吐词时刻 $d(t)$ 与理想匀速译员时刻 $(t-1)/\gamma^*$ 相减并在首次读满源句处 $t_{\mathrm{cut}}(|\mathbf{X}|)$ 停表（防句末倾倒刷分）；旧 `AL` 易被过生成/欠生成刷出荒谬负延迟，**LAAL**（`arXiv:2206.05807`）改取译文与参考长度之大者定斜率 $\gamma^*$ 封堵作弊：

$$
\begin{aligned}
g_{\mathrm{wait}\text{-}k}(t) &= \min\!\left(t + k - 1,\; |\mathbf{X}|\right), \qquad
P(\mathbf{y} \mid \mathbf{X}) = \prod_{t=1}^{|\mathbf{y}|} P\!\left(y_t \;\middle|\; \mathbf{y}_{<t},\, \mathbf{x}_{\le g(t)}\right), \\
\gamma^* &= \frac{\max\!\left(|\mathbf{y}|,\, |\mathbf{y}^*|\right)}{|\mathbf{X}|}, \qquad
\mathrm{LAAL}(\mathbf{X}, \mathbf{y}, \mathbf{y}^*) = \frac{1}{t_{\mathrm{cut}}(|\mathbf{X}|)} \sum_{t=1}^{t_{\mathrm{cut}}(|\mathbf{X}|)} \left( d(t) - \frac{t - 1}{\gamma^*} \right)
\end{aligned} \tag{4-11}
$$

> **符号速译与 15 秒心算（`E04-12`、`E04-13`）**：$|\mathbf{X}|, |\mathbf{y}|, |\mathbf{y}^*|$ 为源时长、译文长与参考长。旧 `AL` 的两种斜率写法各有漏洞：按译文长定斜率的 $\mathrm{AL}_{\mathrm{hyp}}$ 在短译文下会跌破 `0 s`，而按参考长定斜率的 $\mathrm{AL}_{\mathrm{ref}}$ 在 `10 s` 源句（参考 `10` 词）过生成 `20` 词（每 `0.5 s` 吐 1 词）时会误报 **`-4.25 s`**；`LAAL` 取 $\gamma^* = \max(|\mathbf{y}|, |\mathbf{y}^*|)/|\mathbf{X}|$ 双向封堵，在该例中取 $\gamma^* = 20/10 = 2$ 词/秒，如实给出 **`+0.50 s`** 正滞后。

**德语 SOV → 中文 SVO 6 步走查：Wait-1 猜错动词 vs. AlignAtt / EMMA 动态等待**。把德语完成时短句切成 6 块：`"Ich | gestern | im Café | einen Kaffee | getrunken | habe"`（字面语序：`我 | 昨天 | 在咖啡馆 | 一杯咖啡 | 喝过 | 助动词`，实义动词迟至第 5 块才出现；地道中文 SVO 须在第 4 词落笔动词：“我昨天在咖啡馆**喝了**一杯咖啡”）。逐块追踪两种策略的动作分歧：

| 步序 | 新到德语块（SOV） | 固定 Wait-1 动作与已输出中文 | AlignAtt / EMMA 动态策略动作与已输出中文 | 工程后果对照 |
|---|---|---|---|---|
| 1 | `Ich` | `WRITE` → `我`（$k=1$，读 1 块即吐 1 词） | `READ`（注意力贴尾，未达发射阈值） | Wait-1 立刻出词，动态策略多等一步 |
| 2 | `gestern` | `WRITE` → `我昨天` | `WRITE` → `我昨天`（主语+时间峰值已稳） | 两者持平 |
| 3 | `im Café` | `WRITE` → `我昨天在咖啡馆` | `WRITE` → `我昨天在咖啡馆`（状语稳定） | 两者持平 |
| 4 | `einen Kaffee` | `WRITE` → `我昨天在咖啡馆**买了**`（只见 4 块，**猜错动词！**） | **`READ`（继续等待）**（宾语虽到，动词位置注意力仍钉在末尾） | **Wait-1 从此步起被迫盲猜动词，永久写死** |
| 5 | `getrunken` | `WRITE` → `…一杯咖啡`（无法撤回“买了”） | `WRITE` → `…**喝了一杯咖啡**`（实义动词一到立刻连吐） | **AlignAtt/EMMA 准确躲开动词盲区** |
| 6 | `habe` | `WRITE` → 补句号收尾（含致命误译） | `WRITE` → 补句号收尾（语义零错译） | 仅多等 1 块，换回完整语义保真 |

可见固定 Wait-$k$ 在跨语序句型上陷入两难：$k$ 设小必猜错动词，$k$ 设大则连顺语序简单句也被迫傻等；自适应读写则“该快就快、遇动词倒置就多等一块”。关于 `SeamlessStreaming` 与 `Hibiki` 同传双旗舰的关键参数红线与实时排障深入剖析（`ARCH-34`），见 [`HB-02 §3`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-3)。

<a name="sec-4-3-3"></a>

### 4.3.3 自适应读写（AlignAtt / EMMA）与评测口径

自适应策略免去固定盲等：**AlignAtt**（`2305.11408`）零重训读取离线 AED 交叉注意力峰值帧 $j^*$，只要峰值离当前末尾 $J - j^* \ge f$ 就 `WRITE`，否则继续 `READ`；**EMMA**（`2312.04515`，`SeamlessStreaming` 内核）用纯加乘递推消灭原版 MMA 的 `0/0` 奇异点，按停止概率 $p_{i,j}$ 动态更新手指滑行抵达概率 $q_{i,j}$ 与对齐权重 $\alpha_{i,j}$：

$$
\begin{aligned}
\alpha_{0,1} &= 1, \qquad \alpha_{0,j} = 0\quad (j \ge 2), \\
q_{i,1} &= \alpha_{i-1, 1}, \qquad
q_{i,j} = \left(1 - p_{i, j-1}\right) q_{i, j-1} + \alpha_{i-1, j}\quad (j \ge 2), \qquad
\alpha_{i,j} = p_{i,j}\, q_{i,j}
\end{aligned} \tag{4-12}
$$

> **符号速译（`E04-14`）**：抵达 $(i,j)$ 来自左格未停继续右滑或上词同列落下，乘以本格停止概率便得到期望对齐权重。同传评测以 `SimulEval`（`2007.16193`）配 `LAAL` 与无中转语义分 `BLASER 2.0` 联合把关（语料与基准见 `CoVoST 2 / CVSS / FLEURS-R`）。

![图29 Wait-k 策略下的 AL 长度漏洞、LAAL 修正与自适应单调读写质量-延迟前沿对比](../figures/fig29_ch05_s2st_waitk_lagging.png)

*图 29 左栏展示短译文如何让按译文定斜率的旧 `AL_hyp` 跌破 `0 s`（而按参考定斜率的 `AL_ref` 在过生成 20 词时会误报 `-4.25 s`），`LAAL` 取二者大者双向封堵并纠回正滞后；右栏展示自适应策略在同等约 `1.5 s` 滞后下显著抬升译文质量。*

<a name="sec-4-3-4"></a>

### 4.3.4 现役同传支柱与等时配音精要

现役开源与前沿同传以稀疏 MoE（如 `Hy-SimulMT-30B-A3B`）、延迟流全双工（`Hibiki` / `Hibiki-Zero`、`Seed-LiveInterpret 2.0`）与离散单元路线（`SeamlessStreaming`）为主力（完整商业服务与多语版本表见 [`ecosystem.html#tab-repos`](../site/ecosystem.html#tab-repos)，同传参数红线与 `ARCH-34` 调优见 [`HB-02 §3`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-3)）。

<a name="sec-4-3-5"></a>

### 4.3.5 等时配音与跨语种音色保真

影视配音须约束译音与原画开口时长比 $\rho_{\mathrm{iso}} = D_{\mathrm{tgt}}/D_{\mathrm{src}} \in [0.90, 1.10]$（翻译端控字数 + 对齐停顿槽 + 合成端控语速，衔接[第 5 章](05_tts-speech-generation.md)与[第 19 章](19_embodied-av-avatars-gui-agents.md)）；跨语种克隆防“中文腔英语”口音泄漏，核心在于把词义、韵律与音色解耦（如 `Vevo` `2502.07243`）并将音色相似度与口音地道度分开盲测。

---

<a name="sec-4-4"></a>

## 4.4 `[★★ 进阶选读]` 说话人验证、多说话人日志与目标说话人提取

真实会议与端侧设备不仅要听清字，还要回答四个递进问题：是不是注册本人（**声纹验证 SV**）、谁在何时开口（**日志 Diarization**）、两人抢话各自说了什么（**重叠转写**），以及**如何在鸡尾酒会里只抽目标说话人并杜绝闭嘴幻觉（TSE / PSE / AV-TSE）**。图 4-ARCH-2 先从宏观上给出三合一闭环：阶段 1 用声纹或 25 fps 唇动锚定身份，阶段 2 并行推进流式日志与目标人声提取，阶段 3 借四态遮挡保持与双级闭嘴门控把纯净目标流送入下游 ASR，彻底挡住目标闭嘴时的旁人过提取幻觉。

![图 4-ARCH-2：说话人智能三合一闭环架构（ReDimNet2 / ECAPA-TDNN / DiariZen / Sortformer / PSE）](../figures/svg/svg_arch_ch04_speaker_redimnet_sortformer_tse.svg)

*图 4-ARCH-2 串联说话人智能三阶段：左栏以 `ReDimNet2`/`ECAPA-TDNN` 或唇动 ASD 定身，中栏以 `DiariZen`/`Streaming Sortformer` 记录发言并以 PSE/AV-TSE 抽取目标谱，右栏借四态状态机与闭嘴 `-40 dB` 压零门控守住零幻觉红线。*

<a name="sec-4-4-1"></a>

### 4.4.1 说话人验证：ReDimNet2、ECAPA-TDNN 与 AAM-Softmax（ArcFace）超球面边界

说话人验证将注册音与测试音压成单位声纹向量 $\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2$ 以余弦相似度核身。主力骨干包括可变长度架构 **`ReDimNet2`**（`arXiv:2603.11841`，MIT，VoxCeleb1-O `0.287% EER`）、轻量常青 **ECAPA-TDNN**（`2005.07143`）、抗噪 **WavLM** 与 **WeSpeaker** 工具链。为把同一人语音在单位超球面捏紧，**AAM-Softmax（即 `ArcFace`，加性角度间隔 Softmax，`arXiv:1801.07698`）**对真实类夹角硬加角度惩罚 $m$（如 `0.2 rad` $\approx 11.5^\circ$）并整体乘以半径 $s \in [16, 32]$ 拉开梯度；线上按阈值 $\eta$ 评估等错误率 `EER` 与业务加权代价 `minDCF`：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{AAM}} &= -\frac{1}{N}\sum_{i=1}^{N} \ln \frac{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right)}{\exp\!\left(s\cos(\theta_{i, y_i} + m)\right) + \sum_{j \ne y_i} \exp\!\left(s\cos\theta_{i, j}\right)}, \\
\mathrm{EER} &= \mathcal{P}_{\mathrm{fa}}(\eta^*) = \mathcal{P}_{\mathrm{fr}}(\eta^*), \qquad
\mathrm{minDCF} = \min_{\eta}\Big[ C_{\mathrm{miss}}\, P_{\mathrm{tgt}}\, \mathcal{P}_{\mathrm{fr}}(\eta) + C_{\mathrm{fa}}\,(1 - P_{\mathrm{tgt}})\,\mathcal{P}_{\mathrm{fa}}(\eta) \Big]
\end{aligned} \tag{4-13}
$$

> **符号速译（`E04-15`）**：$\theta_{i,j}=\arccos(\hat{\mathbf{w}}_j^\top\hat{\mathbf{e}}_i)$ 为样本与类原型夹角（$\theta+m > \pi$ 时启用单调线性尾保护）；$\mathcal{P}_{\mathrm{fa}}, \mathcal{P}_{\mathrm{fr}}$ 为虚警率与拒真率，$P_{\mathrm{tgt}}$ 为目标先验（高安全核身常取 `0.01`，须同步约束 `minDCF` 防低虚警尾部渗漏）。`E04-15` 核验：加 $m=0.2\ \mathrm{rad}$ 后同位置损失从 `0.36` 跃至 `1.49`，强迫类内紧致；600 条测试分扫描得 `EER = 2.5%`、`minDCF = 0.29`。

![图 4-SVG-3：AAM-Softmax 二维单位圆角度安全带对比（普通 Softmax 零余量 vs 加性角度惩罚 +m 压紧同类簇）](../figures/svg/svg_ch04_aam_softmax_hypersphere.svg)

*图 4-SVG-3 直观展示 $+m$ 角度惩罚如何在单位圆上硬挤出红色安全带，把本人多条录音压进窄扇区。*

<a name="sec-4-4-2"></a>

### 4.4.2 说话人日志演进、PIT 置换消歧与 SOT 串行输出

双人抢话重叠时，两条输出轨天生无固定姓名。**置换不变训练（PIT，`1909.05952`）**枚举全部 $S!$ 种贴人名排列取最小二元交叉熵（借匈牙利算法压至 $O(S^3)$）；**串行输出训练（SOT，`2003.12687`）**放弃固定通道，按起音时刻排成单链并用换人符 $\langle\mathrm{sc}\rangle$ 隔开直通 LLM-ASR：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{PIT}}(\hat{\mathbf{Y}}, \mathbf{Y}) &= \min_{\pi \in \mathfrak{S}_S} \frac{1}{TS} \sum_{t=1}^{T}\sum_{s=1}^{S} \mathrm{BCE}\!\left(\hat{y}_{t, \pi(s)},\; y_{t, s}\right), \\
\mathbf{y}_{\mathrm{SOT}} &= \Big( y_1^{(1)}, \dots, y_{L_1}^{(1)},\; \langle\mathrm{sc}\rangle,\; y_1^{(2)}, \dots, y_{L_2}^{(2)},\; \langle\mathrm{sc}\rangle, \dots,\; y_{L_M}^{(M)},\; \langle\mathrm{eos}\rangle \Big)
\end{aligned} \tag{4-14}
$$

> **符号速译（`E04-16`）**：$\hat{\mathbf{Y}}, \mathbf{Y}$ 为 $T\times S$ 活跃预测与真值矩阵，$\pi \in \mathfrak{S}_S$ 为说话人置换；现代流式日志已由 EEND 演进至局部幂集聚类（`DiariZen`、`pyannote 4.0`）与**到达时间确定性排序**（NVIDIA `Streaming Sortformer` `2507.18446`、`Nemotron 3 Diarization`），彻底省去 $S!$ 置换并避免长窗换轨。

![图106 多人重叠语音识别与日志三大范式：PIT 排列不变、SOT 串行输出与 Sortformer 到达排序对比](../figures/fig106_concept_sot_pit_diarization.png)

*图 106 对比 4 秒双人插话场景下 PIT（枚举置换锁通道数）、SOT（按起音展平直通 LLM）与 Sortformer / Powerset（首次到达顺序锁定身份且用互斥幂集刻画重叠）三种解法。*

<a name="sec-4-4-3"></a>

### 4.4.3 多说话人评测体系：DER 重叠地板与 `cpWER` vs. `tcpWER` 审计

多人会议评测（`MeetEval` `2307.11394`）依托三把标尺：日志错误率 `DER`（分母为所有说话人各自发言时长之和，故虚警过多时可超 `100%`）、不看时间戳的拼接最小置换词错率 `cpWER`，以及超出时间容差 $\Delta$（常取 `5.0 s`）即锁死禁止配对的 **`tcpWER`**：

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

> **符号速译与两类高频评测陷阱（`E04-17`、`E04-18`）**：式中 $D_{\mathrm{miss}}, D_{\mathrm{fa}}, D_{\mathrm{conf}}$ 分别为漏检、虚警与说话人混淆时长，$D_{\mathrm{ref}}$ 为所有说话人发言总时长，$\mathrm{ED}$ 为词级编辑距离，$t_i, \hat{t}_j$ 为参考词与识别词时间戳。① **重叠地板**：双人各讲 `60` 帧且重叠 `20` 帧（$D_{\mathrm{ref}}=120$），单人聚类每帧最多指派 1 人，哪怕非重叠全对仍必触 **`DER = 20/120 = 16.7%`** 地板；② **跨时空偶合**：A 在 `1 s` 漏识 `"yes"` 却在 `25 s` 幻觉出 `"yes"` 时，`cpWER` 虚报 `0%`，而 $\Delta=5\ \mathrm{s}$ 的 `tcpWER` 立刻判为 1 删 + 1 插暴露真实 `50%` 错位。

**双人重叠真实语音试听**（共享增益 `0.996`，请调低音量）：依次对比男声注册参考 [ch05_speaker_a_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_a_ref.wav)、女声注册参考 [ch05_speaker_b_ref.wav](../codes/chapters/ch05/audio/ch05_speaker_b_ref.wav) 与两人 `0.92–1.62 s` 抢话混叠 [ch05_overlap_two_talkers.wav](../codes/chapters/ch05/audio/ch05_overlap_two_talkers.wav)（另可试听 Audio Pack v2 双声道抢话音轨 [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav)）。

<a name="sec-4-4-4"></a>

### 4.4.4 多说话人鸡尾酒会与目标说话人提取（TSE / PSE / AV-TSE）与防幻觉

日志与 SOT 回答“会议里每个人说了什么”，但在智能耳机、AI 课堂平板、车载语音与机器人交互中，业务真正需要的是相反动作：**只把“正在跟我对话的那一位目标说话人”从鸡尾酒会喧闹中单独拎出来，把周围旁人、电视声和同屋聊天彻底压掉**——这就是**目标说话人提取（TSE）**、**个性化语音增强（PSE）**与**音视频目标说话人提取（AV-TSE）**的核心使命。相比盲分离，TSE 天生免去置换模糊且输出恒为单一目标流，却也直面三道工业生死关。

**第一关：3–5 秒声纹注册嵌入怎么注入流式骨干？** 预先采集目标用户 `3～5 s` 干净语音（或课堂/客服首句唤醒段），经 §4.4.1 的声纹编码器（如 `ReDimNet2`、`ECAPA-TDNN` 或 `WavLM`）压成固定维注册向量 $\mathbf{e}_{\mathrm{tgt}}$，再按三种主流机制注入前端分离骨干的中间特征 $\mathbf{h}_t$：

1. **特征级仿射调制（FiLM）**：用轻量映射把 $\mathbf{e}_{\mathrm{tgt}}$ 变成逐通道缩放与偏置，做一次元素乘法 $\tilde{\mathbf{h}}_t = \boldsymbol{\gamma}(\mathbf{e}_{\mathrm{tgt}}) \odot \mathbf{h}_t + \boldsymbol{\beta}(\mathbf{e}_{\mathrm{tgt}})$。算力开销几乎为零、天然严格因果，最适合端侧纯 CPU 卷积或状态空间骨干（如经典 SpeakerBeam / VoiceFilter / SpEx 家族）。
2. **跨模态交叉注意力（Cross-Attention）**：不把注册音压死成单向量，而是保留注册音频的帧级特征序列作键与值（$\mathbf{K}_{\mathrm{enr}}, \mathbf{V}_{\mathrm{enr}}$），让当前混合语流逐帧按需检索最贴近的元音与共振峰习惯，能缓解长短句音色漂移，但每层增加额外注意力计算。
3. **块因果 KV 条件注入（Block-Causal KV Conditioning）**：面向流式 Transformer / UDiT 分离主干，将注册声纹特征预先算成只读静态前缀 KV 缓存挂在时间轴最左端；推理期每新到一块混音帧，严格因果块注意力零重算复用该前缀 KV 并推进当前块缓存，既吃满深层自注意力分离力，又把流式延迟牢牢锁在单块窗移内。

| 声纹注入机制 | 计算与显存特征 | 严格因果流式兼容性 | 适用骨干与典型场景 |
|---|---|---|---|
| **FiLM 仿射调制** | 逐通道乘加，开销近乎为零 | 原生严格因果（零前缀开销） | 轻量卷积 / 状态空间（端侧纯 CPU 耳机与低功耗盒） |
| **帧级 Cross-Attention** | 每层与注册序列做交叉注意力 | 因果可控（注册序列静态离线预编码） | 保留细粒度元音习惯、抗长短句音色漂移 |
| **块因果 KV 条件注入** | 注册帧预存为静态只读 KV 前缀 | 严格块因果（每新块零重算复用前缀） | 流式 Transformer / UDiT 高保真个性化语音增强 |

**第二关：纯音频 PSE vs. 零声纹唇动引导 AV-TSE（主动说话人检测 + 遮挡保持）**。纯音频 PSE 依赖提前录入 `3～5 s` 注册声纹，在两类真实场景会立刻撞墙：一是陌生访客/新学生来不及提前录声纹；二是同性别、同龄相似音色并排抢话时，仅靠声纹余弦容易“串台”切到旁人身上。配有摄像头的端侧设备（AI 教学平板、智能眼镜、具身机器人）因此兴起**零声纹唇动引导 AV-TSE**：

- **主动说话人检测（ASD）先定身份**：视觉支路（轻量人脸检测 + 唇部关键帧特征）与实时音频对齐，先判定画面里“谁的嘴唇正在与当前声波同步开合”，零注册即可锁定屏幕前的目标说话人。
- **锁定后遮挡保持（Occlusion Hold）防一低头就断音**：真实课堂与会议里，目标说话人频繁低头记笔记、转身、手捂嘴或短暂出画。如果纯靠逐帧唇动硬门控，一低头声音就会被误砍成断续电报音。工业 AV-TSE 因此维护一套**四态流式状态机**与**在线音色原型**：

```text
 [① 未锁定] ────(a)────▶ [② 视觉锁定]  ────(b)────▶ [③ 遮挡声学保持]
 (输出静音)                 │  ▲                        │         │
     ▲                      │  └──────────(c)───────────┘         │
     │                      │(d)                                  │(e)
     │                      ▼                                     │
     └────(f)────── [④ 静默释放] ◀ ───────────────────────────────┘
                      (增益平滑压零，彻底掐断旁人过提取幻觉)

(a) 唇动与声音同步 (ASD 高置信)：持续更新在线声纹原型 e_online
(b) 人脸遮挡 / 低头 / 侧脸：无缝切回 e_online 续提
(c) 人脸重现且唇动同步
(d) 确认闭嘴 (双级闭嘴门控)
(e) 超时无唇动且声学失配
(f) 增益归零，回到未锁定
```

- **状态流转要点**：进入 `② 视觉锁定` 后，系统边输出目标语音、边用高纯度活跃帧滚动更新在线声纹原型 $\mathbf{e}_{\mathrm{online}}$；一旦人脸消失或被手挡住，立刻无缝切入 `③ 遮挡声学保持` 改靠 $\mathbf{e}_{\mathrm{online}}$ 续提，保证完整句子不断音；一旦检测到目标明显闭嘴或遮挡超时且声学失配，立刻转入 `④ 静默释放` 平滑压零输出，绝不把旁人错放进后端 ASR。

**第三关：非目标说话人拒识与目标静默门控防幻觉（最致命的隐蔽红线）**。鸡尾酒会里比“漏字”更危险的故障，是**目标说话人明明闭着嘴，屋里只剩旁人聊天或背景电视声，分离模型却因为训练数据全是“两人齐讲”而强行把旁人声音捏成目标音色吐出来（过提取伪造 / 波形幻觉）**！一旦这段伪造人声送进下游 ASR 或 Voice Agent，系统就会凭空执行旁人的指令。工程落地必须锁死三道防线：

1. **把“目标静默干扰段”列为独立一等评测集**：传统只看两人重叠混音的 `SI-SDR` 会完全掩盖过提取问题；必须单独构建“目标静默 + 仅干扰人声/电视声活跃”的**非目标说话人拒识测试集**，考核**残余能量抑制比（越深越好，如 `> 25～35 dB`）**与**下游 ASR 零误唤醒/零误转写率**。
2. **训练期加入目标静默负样本 + 推理期双级目标静默门控**：训练批次必须显式混入一定比例的“仅干扰声、目标真值为全零”样本，教会分离网络在目标缺席时合法输出静默；线上再叠加轻量**双级静音门控**（纯音频侧结合目标声纹置信度 + VAD；视听侧直接用双级闭嘴 ASD 判定目标闭嘴状态），确认目标未开口时把输出增益平滑压零，彻底掐断过提取幻觉。
3. **与前端物理阵列和后端幻觉投影联防**：多麦设备先按[第 18 章 §18.1.2](18_spatial-array-enhancement-bridge.md#sec-18-1-2)“先阵列、后编码”完成空域波束初筛，再进 PSE / AV-TSE 提纯目标人声，最后配合 §4.2.3 的 VAD 与幻觉空间投影进 ASR。

> **15 秒纯整数心算（FiLM 调制 + 目标静默门控能量抑制）**：设 2 通道特征中第 1 通道承目标声（幅值 `10`）、第 2 通道承旁人干扰（幅值 `10`）。① **目标开口时**：注册声纹 FiLM 给出增益 $\boldsymbol{\gamma} = [2, 0]$、偏置 $\boldsymbol{\beta} = [0, 0]$，调制后目标通道放大至 **`20`**、干扰通道压成 **`0`**；② **目标闭嘴、仅旁人开口时**：若分离模型发生过提取泄漏幅值 `2`（相对干扰 `10` 仅抑 `14 dB`，仍足以触发 ASR 误识别），开启双级闭嘴门控乘以平滑门控系数 $g_{\mathrm{gate}} = 0.05$ 后，残余幅值立刻压至 **`0.1`**（相对原干扰 `10` 达到 **`40 dB` 深度抑制**），下游 ASR 彻底静音零幻觉。

| 方案定位 | 所需前置条件 | 鸡尾酒会核心优势 | 典型失效点与必配防线 |
|---|---|---|---|
| **纯音频 PSE（声纹注册）** | 提前录 `3～5 s` 注册声纹 | 无摄像头可用、端侧低算力、支持 FiLM / 块因果 KV 流式 | 同性相似音色易串台、目标静默易过提取 → 必加静默负样本训练 + 声纹门控 |
| **零声纹 AV-TSE（唇动引导）** | 前置摄像头 + 唇部画面 | 免注册、不怕相似音色、直接识别“谁正对着设备开口” | 低头/侧脸/遮挡易断音 → 必配四态状态机与遮挡声学保持 + 双级闭嘴静音门控 |
| **多说话人日志 / SOT** | 无（全员保留） | 完整记录多方发言与时间戳，适合会议纪要归档 | 不分离单目标语音流 → 需配合 `DER` 与 `tcpWER` 联合质检 |

<a id="omni-mini-3"></a>

> **微模拟器：Omni-Mini 贯通站 3 / 9（Day 5 · 单流听写）**——承接[第 3 章站 2](03_neural-codecs-tokenizers.md#omni-mini-2)，先在 §4.1.3 的 Sim-04 拨动 CTC 与二维格点，再运行 `.venv/bin/python scripts/omni_lab.py run E04-02` 并补全 `codes/chapters/ch05/student/stubs.py::todo_e05_02_ctc_prefix_marginal`。下一站前往[第 5 章站 4](05_tts-speech-generation.md#omni-mini-4)构建一维流匹配发声。

---

<a name="sec-4-5"></a>

## 4.5 失效边界总表与配套练习

<a name="sec-4-5-1"></a>

### 4.5.1 全章核心机制失效边界总表

| 机制模块 | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|
| **CTC 贪心解码** | 3 帧 `[6, 4]` 矩阵上贪心输出空串（`21.6%`），错失合并边缘 `68.8%` 的 `"a"` | 启用式 (4-2) 前缀束搜索，或切换 RNN-T / TDT |
| **RNN-T / TDT** | 无单帧吐字上限时噪声下可陷竖直死循环；TDT 跳步过大易漏短虚词 | 设 `max_symbols_per_step`、`D_max = 4`；复杂语义改 Hybrid |
| **热词偏置** | 提示塞入 `>500` 条稀释注意力；浅融合总加分超正常声学差即爆假阳性 | 前缀树失败回滚、TCPGen（式 4-7）或检索召回前 $K$ 条 |
| **未门控 AED / LLM-ASR** | 连续 `>10 s` 静音底噪下注意力失锚（`AUDIORATIO < 0.2`），幻觉率冲破 `50%～80%` | 神经 VAD + 关噪声段续写 + Calm-Whisper / 正交投影（式 4-8） |
| **后 ASR 文本层** | 缺 `FORBID-ITN` 误改 `"三五个人"`；无 LCP 与白名单导致闪回或误删合法叠词 | 落地 `REQUIRE/FORBID-ITN`、LCP（式 4-9）与叠字白名单 |
| **同传与多说话人评测** | 旧 `AL` 可被过/欠生成刷出负值；单人聚类在 `20%` 重叠下触 `16.7%` DER 地板 | 统用 `LAAL + BLASER 2.0`、到达排序日志与时间容差 `tcpWER` |
| **TSE / PSE / AV-TSE** | 仅用重叠混音训提纯会在目标闭嘴时把旁人捏成目标音色（过提取幻觉）；AV 缺遮挡保持一低头即断音 | 显式混入目标静默负样本 + 双级静音门控 + 四态遮挡声学保持 |

> **接力棒 → 第 5 章**：到这里，我们打通了全模态系统“单流怎么听”的完整链路——从 5 帧拼 `"book"` 的 CTC 折叠，到零闪回后处理文本层，再到鸡尾酒会里精准锁定目标说话人且绝不闭嘴胡编的提纯防线。听写是“把千变万化的声波归约成唯一文字”的多对一问题，而下一关正好把方向完全倒转。下一章[第 5 章 · 语音合成、零样本克隆、流匹配与对话式发声](05_tts-speech-generation.md)将直面充满随机性与表现力的一对多逆问题——如何只凭 3 秒参考音，用自回归离散流与直线流匹配把文字稳定变成像真人、低延迟、不卡带的自然人声，并与本章后 ASR 文本层构成严格互逆的 Pre-TTS 卫生接口。

### 配套动手微玩具与独立习题册（E04-01 ～ E04-20，共 20 题，含 CAP-04）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **20 道零 GPU 分阶练习（E04-01 ～ E04-20）**及独立系统设计大题 **`CAP-04`** 收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy04`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 04`，亲耳对比“CTC 贪心塌缩 vs 前向 DP 边际和 + 静音复读幻觉”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **打开本章完整习题与分步解析**：[第 4 章 · 语音识别、后处理文本层、同声传译与说话人智能 · 配套习题册（20 题 + CAP-04）](../exercises/ex04_asr-translation-speaker.md) ｜ 直达 [CAP-04 系统设计大题](../exercises/ex04_asr-translation-speaker.md#cap-04)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E04-01` 或 `check ch04`

## 延伸阅读与核心文献

1. **CTC、RNN-T 与 TDT**：Graves, A. et al. (2006), *CTC* (ICML 2006); Graves, A. (2012), *RNN-T* (`arXiv:1211.3711`); Xu, H. et al. (2023), *TDT* (`arXiv:2304.06795`).
2. **编码器、AED 与现役 ASR 支柱**：Conformer (`arXiv:2005.08100`); FastConformer (`arXiv:2305.05084`); Whisper (`arXiv:2212.04356`); WhisperX (`arXiv:2303.00747`); SLAM-ASR (`arXiv:2402.08846`); Seed-ASR (`arXiv:2407.04675`); FireRedASR2S (`arXiv:2603.10420`); Parakeet-TDT v3 (`arXiv:2509.14128`); Qwen3-ASR & ForcedAligner (`arXiv:2601.21337`); Granite 5.0 TurboCTC (`arXiv:2609.20104`); Cohere Transcribe 2 (`arXiv:2612.19230`).
3. **流式编码、热词偏置、幻觉与后 ASR 文本层**：CIF (`arXiv:1905.11235`); CUSIDE (`arXiv:2203.16758`); SpeechLLM-XL (`arXiv:2410.03752`); NIM4-ASR (`arXiv:2604.18105`); TCPGen (`arXiv:2109.00627`); Careless Whisper (`arXiv:2402.08021`); Calm-Whisper (`arXiv:2505.12969`); Hallucination Space Projection (`arXiv:2609.04561`); DF-ASR ITN (`arXiv:2609.02901`); CrisperWhisper (`arXiv:2408.16589`).
4. **语码转换与同声传译**：Wait-$k$ (`arXiv:1810.08398`); LAAL (`arXiv:2206.05807`); AlignAtt (`arXiv:2305.11408`); EMMA (`arXiv:2312.04515`); SimulEval (`arXiv:2007.16193`); CoVoST 2 (`arXiv:2007.10310`); CVSS (`arXiv:2201.03713`); FLEURS / FLEURS-R (`arXiv:2205.12446`, `2408.06227`); SeamlessStreaming (`arXiv:2312.05187`); BLASER 2.0 (ACL `2024.findings-emnlp.943`); Hibiki / Hibiki-Zero (`arXiv:2502.03382`, `2602.11072`); Seed-LiveInterpret 2.0 (`arXiv:2507.17527`); Vevo (`arXiv:2502.07243`).
5. **声纹验证、日志与多说话人评测**：AAM-Softmax (`arXiv:1801.07698`); ECAPA-TDNN (`arXiv:2005.07143`); WavLM (`arXiv:2110.13900`); WeSpeaker (`arXiv:2210.17016`); ReDimNet2 (`arXiv:2603.11841`); EEND (`arXiv:1909.05952`); DiariZen (`arXiv:2409.09408`); Sortformer & Streaming Sortformer (`arXiv:2409.06656`, `2507.18446`); SOT (`arXiv:2003.12687`); MeetEval (`arXiv:2307.11394`).
