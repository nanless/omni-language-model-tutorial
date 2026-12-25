# 第 6 章 · 多流自回归与统一全模态主干架构

🌐 **简体中文** ｜ [English](../chapters_en/06_multistream-omni-architectures.md)

想象一场实时音视频对话：摄像头每秒送来两帧画面，麦克风每秒送来数十个声学 token，而人开口说话的语速只有每秒三到四个文字 token。模型既要在两三百毫秒内边看边听、立刻答话，又不能因为学了发声而把原本的数学与代码推理能力丢掉。

前五章已备齐单模块积木：第 2～3 章把声波压成连续特征与多层残差向量量化（RVQ）码本，[第 4 章](04_asr-translation-speaker.md)解决“单流怎么听”，[第 5 章](05_tts-speech-generation.md)解决“单流怎么说”。本章实现“听说合脑”，集中拆解四个核心难题：多层声学码本如何并行排布而不跑调、单流语音-文本交错为何会争夺词表概率、Thinker–Talker 双脑解耦与三维物理时钟（`3D TMRoPE`）如何消除语音税与音画错位，以及稀疏 MoE 与定长磁力黑板（Gated DeltaNet）如何在超长对话里守住显存红线。

> **前置与阅读指引**：建议先掌握第 0 章（GQA、KV 缓存、1D RoPE）、[第 3 章](03_neural-codecs-tokenizers.md)（多层 RVQ 与因果声码器）及第 4～5 章基础。首遍顺读 §6.1–§6.4.2、§6.5–§6.6，二遍再展开 `[★★ 进阶选读]` 与 `推导证明：` 抽屉。零 GPU 验证脚本位于 [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py)（兼容 `E06-01..E06-18` 与历史别名 `E04-01..E04-18`），源码许可与运行时见 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) 与 [HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)，听觉对照见 [`MANIFEST.json`](../codes/chapters/ch04/audio/MANIFEST.json)。

### 本章核心符号速查

| 符号 | 中文含义与工程角色 | 维度 / 单位 / 索引约定 |
|---|---|---|
| $T_a,\ Q,\ f_r$ | 音频总帧数、RVQ 码本层数、帧率 | $t\in\{1,\dots,T_a\}$；§6.1 用 1-based `CB1..CBQ`，Talker 用 0-based `CB0..15`；逻辑轴 `(B, T_a, Q)`，$B$ 为批次大小 |
| $\Delta_q,\ \Delta_{\mathrm{ac}}$ | 第 $q$ 层延迟偏移、Moshi 声学延迟 | 非负整数帧；MusicGen 取 $\Delta_q=q-1$，Moshi 取 $\Delta_{\mathrm{ac}}\in\{1,2\}$ |
| $Z_{\mathrm{txt}},\ Z_{\mathrm{aud}},\ P_{\mathrm{leak}}^{\mathrm{aud}}$ | 文本/音频配分函数、音频概率泄漏 | 标量，$P_{\mathrm{leak}}^{\mathrm{aud}} = Z_{\mathrm{aud}}/(Z_{\mathrm{txt}}+Z_{\mathrm{aud}})\in(0,1)$ |
| $\mathbf{h}_i^{\mathrm{think}},\ \mathbf{Z}_{\mathrm{mm}},\ \pi(t)$ | Thinker 隐态、直连多模态特征、读字游标 | $\mathbf{h}_i^{\mathrm{think}}\in\mathbb{R}^{d_T}$，$\pi(t)$ 为单调非降整数映射 |
| $\mathbf{p},\ \Delta t_{\mathrm{tick}},\ \mathbf{R}_{\Theta}$ | 3D TMRoPE 坐标、挂钟刻度、分块旋转阵 | $\mathbf{p}=(p_t,p_h,p_w)$，$\Delta t_{\mathrm{tick}}\in\{40,80,160\}\ \mathrm{ms}$，$\mathbf{R}_{\Theta}\in\mathbb{R}^{d_h\times d_h}$ |
| $E,\ k,\ f_e,\ P_e$ | MoE 总专家数、激活数、派发比、平均概率 | $1\le k\le E$，$\sum_e f_e=\sum_e P_e=1$ |
| $\mathbf{S}_t,\ \mathbf{k}_t,\ \mathbf{v}_t,\ \alpha_t,\ \beta_t$ | Gated DeltaNet 黑板、单位键、新值、衰减/擦写门 | $\mathbf{S}_t\in\mathbb{R}^{d_v\times d_k}$（FP32 定长），$\Vert \mathbf{k}_t\Vert _2=1$，$\alpha_t,\beta_t\in[0,1]$ |

---

<a name="sec-6-1"></a>

## 6.1 多流自回归因子分解：展平、并行、延迟模式与 RQ-Transformer

经过第 3 章的残差向量量化编码后，时长 $D$ 秒的音频构成一个二维离散整数矩阵：

$$
\mathbf{C} \in \prod_{q=1}^{Q}\{1,\dots,V_q\}^{T_a}, \qquad T_a = \lfloor f_r D \rfloor \tag{6-1}
$$

> **符号速译**：$\mathbf{C}$ 为二维离散码本矩阵；$T_a$ 为音频总帧数（由时长 $D$ 乘帧率 $f_r$ 向下取整）；$Q$ 为码本层数，本节用 1-based 编号 $q\in\{1,\dots,Q\}$（`CB1..CBQ`）；$V_q$ 为第 $q$ 层词表大小。按附录 A 跨仓轴序规范（`N9`），推导采用 `(B, T_a, Q)`（$B$ 为批次大小，batch size），对接 EnCodec、Mimi 或 MusicGen 的 `(B, Q, T_a)` 时须转置末两维。

MusicGen（`arXiv:2306.05284`）引入**模式映射（Pattern Map）** $\mathcal{P}:\{1,\dots,S\}\to 2^{\{1,\dots,T_a\}\times\{1,\dots,Q\}}$ 统一刻画各类单阶段多码本排布：

$$
\begin{aligned}
P(\mathbf{C}) = \prod_{s=1}^{S} \prod_{(t,q)\in\mathcal{P}(s)}
  P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{\mathcal{P}(<s)}\right)
\end{aligned} \tag{6-2}
$$

> **符号速译**：$S$ 为主干总自回归步数；$\mathcal{P}(s)$ 为第 $s$ 步并行预测的 $(t,q)$ 坐标集合；$c_{t,q}$ 为第 $t$ 帧第 $q$ 层码元；$\mathbf{C}_{\mathcal{P}(<s)}$ 为前 $s-1$ 步已生成的全部历史码元。

<a name="sec-6-1-1"></a>

### 6.1.1 物理直觉：步数、帧内耦合与首帧延迟的“不可能三角”

> **直觉锚点**：把 $Q$ 层 RVQ 码本想成一支 $Q$ 人室内乐队——首席乐手（`CB1`）定下当前拍的语义与音高骨架，其余乐手（`CB2..CBQ`）紧随其后补齐高频残差泛音。

- **展平（Flatten）**：乐手逐个轮流演奏——音准最严密，但序列拉长 $Q$ 倍，全局自注意力按 $Q^2$ 暴涨；
- **并行（Parallel）**：$Q$ 人戴耳塞同时盲奏——步数最短，却因彼此听不见同拍音符而谐波跑调；
- **延迟模式（Delay Pattern）**：第 $q$ 位乐手比首席晚 $q-1$ 拍入场——既保住“听完前一层再奏”的因果，又只多 $Q-1$ 步尾巴，代价是首拍和弦要多等 $Q-1$ 拍；
- **RQ-Transformer**：每拍由大指挥（时间主干）定调，再由微型高速接力梯（深度主干）在同拍内串完 `CB1→CBQ`，兼顾短主干与低首帧延迟。

<a name="sec-6-1-2"></a>

### 6.1.2 极小手算玩具例：$T_a=4,\ Q=4$ 阶梯网格与原理图对照

设音频共 $T_a=4$ 帧、$Q=4$ 层码本（`CB1..CB4`）、帧率 $f_r=12.5\ \mathrm{Hz}$（单帧 $80\ \mathrm{ms}$）：展平需 $S_{\mathrm{flat}}=16$ 步（$136$ 注意力对），并行需 $S_{\mathrm{par}}=4$ 步（$10$ 对，仅为展平的 $7.35\%$），线性延迟 $\Delta_q=q-1\in\{0,1,2,3\}$ 需 $S_{\mathrm{delay}}=4+4-1=7$ 步，每步预测帧号 $t=s-\Delta_q$（`—` 为 `<PAD>`）：

| 自回归步 $s$ | `CB1` ($\Delta_1=0$) | `CB2` ($\Delta_2=1$) | `CB3` ($\Delta_3=2$) | `CB4` ($\Delta_4=3$) | 此时刚集齐的完整帧 |
|---|---|---|---|---|---|
| $s=1$ | $t=1$ | — | — | — | 无（仅粗码本） |
| $s=2$ | $t=2$ | $t=1$ | — | — | 无 |
| $s=3$ | $t=3$ | $t=2$ | $t=1$ | — | 无 |
| $s=4$ | $t=4$ | $t=3$ | $t=2$ | $t=1$ | **`t=1` 完整就绪** |
| $s=5$ | — | $t=4$ | $t=3$ | $t=2$ | $t=2$ 完整就绪 |
| $s=6$ | — | — | $t=4$ | $t=3$ | $t=3$ 完整就绪 |
| $s=7$ | — | — | — | $t=4$ | $t=4$ 完整就绪 |

**每步吐出 4 个码元，下一步怎样塞回同一个 Transformer？** 把 4 路嵌入向量逐元相加成一个 $d_{\mathrm{llm}}$ 维（语言主干隐藏维）向量即可：第 $s=2$ 步输入 $\mathbf{E}_1(c_{1,1}) + \mathbf{E}_2(\text{BOS}) + \mathbf{E}_3(\text{PAD}) + \mathbf{E}_4(\text{PAD})$，顶部 4 个并行线性头同时预测 `c_{2,1}` 与 `c_{1,2}`（`CB2` 已看见刚生成的 `c_{1,1}`）；第 $s=4$ 步同步吐出 `(4,1), (3,2), (2,3), (1,4)`，首帧 4 层正式齐备。

![图 6-SVG-1 多码本并行编排对照：Delay Pattern 4×4 阶梯对齐 vs Thinker–Talker 双脑解耦](../figures/svg/svg_ch06_multistream_delay.svg)

**三问读懂上面的矢量原理图**：

1. **左面板 `(a)` 在看什么？** 4 行从 `CB1` 到 `CB4` 依次右移 1 格（图中横轴 `t=1..7` 对应正文自回归步 `s=1..7`，行标 `d=0..3` 对应偏移 `\Delta_1..\Delta_4`）；深色实心列 `t=4`（即 $s=4$）标出全通道同步预测步 `[a(4,1), a(3,2), a(2,3), a(1,4)]`，把串行 $4T$ 步压回 $T+3$ 步，左下灰色虚线 `PAD` 直观标出 $Q-1=3$ 帧启动延迟。
2. **右面板 `(b)` 与左面板是什么关系？** 左图用单个主干靠错位阶梯编排多码本；右图预览 §6.3 的 Thinker–Talker 双脑解耦——大脑专注多模态理解与推理，沿青色单向箭头向轻量 Talker 供条件（Qwen2.5-Omni 传递隐态 $\mathbf{h}_t$ 与文本流，Qwen3-Omni 演进为直连前端特征 $\mathbf{Z}_{\mathrm{mm}}$ 与离散文本流），顺带隔离高频声学梯度。
3. **这幅图支撑哪句判断？** 单主干错位追求结构极简，双脑解耦追求保护语言推理能力与拆分部署。

紧接对照图 101，在同一套 1-based `CB1..CB4` 网格里并排比较展平、并行、Delay 与 RQ-Transformer 四种拓扑：

![图101 展平、并行、延迟模式与 RQ-Transformer 在 1-based CB1..CB4 四帧网格上的拓扑对比](../figures/fig101_concept_four_ar_patterns.png)

**三步读懂图 101**：① 顶行对比展平（16 步长链，注意力放大 $16\times$）与并行（4 步但同列失明导致谐波冲突）；② 左下③红箭头把 `s=1` 的 `(1,1)` 因果传给 `s=2` 的 `(1,2)`，到 `s=4` 绿色竖虚线才凑齐首帧；③ 右下④大主干每拍只推 1 步（`h_1..h_4`），由上方 Depth 梯子同拍串完 `CB1→CB4`。

<a name="sec-6-1-3"></a>

### 6.1.3 延迟因果条件、RQ 分解与带宽边界

#### 1. 展平复杂度与广义延迟模式

展平模式令 $s=(t-1)Q+q$，总步数 $S_{\mathrm{flat}}=QT_a$：

$$
\begin{aligned}
P_{\mathrm{flat}}(\mathbf{C})
  &= \prod_{t=1}^{T_a} \prod_{q=1}^{Q}
     P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{<t},\, c_{t,1:q-1}\right), \\
N_{\mathrm{attn}}^{\mathrm{flat}}
  &= \frac{Q T_a(Q T_a + 1)}{2}
\end{aligned} \tag{6-3}
$$

> **符号速译**：$\mathbf{C}_{<t}$ 为第 $t$ 帧前全部历史帧；$c_{t,1:q-1}$ 为同帧更粗码本；$N_{\mathrm{attn}}^{\mathrm{flat}}$ 为含对角线的因果注意力对总数，按 $Q^2$ 倍增长。

<details data-pdf-mode="open-compact">
<summary>推导证明：并行独立假设的不可消除互信息下界（式 6-4 与 2×2 手算）</summary>

用边缘乘积 $Q_1(c_{t,1})Q_2(c_{t,2})$ 逼近真实联合分布 $P(c_{t,1}, c_{t,2})$ 时，KL 散度可精确拆出互信息下界：

$$
\begin{aligned}
&D_{\mathrm{KL}}\!\left(P(c_{t,1},c_{t,2}) \,\|\, Q_1(c_{t,1})Q_2(c_{t,2})\right) \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2)
  \log \left[\frac{P(c_1,c_2)}{P(c_1)P(c_2)}
  \cdot \frac{P(c_1)}{Q_1(c_1)} \cdot \frac{P(c_2)}{Q_2(c_2)}\right] \\
&\quad = I(c_{t,1};\, c_{t,2})
  + D_{\mathrm{KL}}\!\left(P(c_{t,1}) \,\|\, Q_1(c_{t,1})\right) \\
&\qquad + D_{\mathrm{KL}}\!\left(P(c_{t,2}) \,\|\, Q_2(c_{t,2})\right)
  \ge I(c_{t,1};\, c_{t,2})
\end{aligned} \tag{6-4}
$$

给定共同历史 $H$ 后，最小额外交叉熵为条件互信息 $I(C_1;C_2\mid H)$。取 `E06-03` 的 $2\times 2$ 强耦合分布 $P(0,0)=P(1,1)=0.45,\ P(0,1)=P(1,0)=0.05$（边缘均为 `0.5, 0.5`）：精确耦合联合熵为 `1.018230 nats`（$\mathrm{PPL}=2.7683$），并行最优头为 $\ln 4 \approx 1.386294\ \mathrm{nats}$（$\mathrm{PPL}=4.0000$），凭空多出 `0.368064 nats`（`0.5310 bits`）的不可消除惩罚。若给定历史后两码本确定（如 $C_1=C_2=H$），则额外代价为零；听感损失仍须通过听测或 WAV 对照确认。

</details>

为第 $q$ 层分配非负整数偏移 $\Delta_q$（令 $(t,q)$ 在步 $s=t+\Delta_q$ 生成），总步数与首帧完整就绪延迟由最大偏移决定：

$$
\begin{aligned}
S_{\mathrm{delay}} &= T_a + \max_{1 \le q \le Q}\Delta_q, \\
L_{\mathrm{delay}} &= \frac{1 + \max_{1 \le q \le Q}\Delta_q}{f_r}
\end{aligned} \tag{6-5}
$$

> **符号速译**：$S_{\mathrm{delay}}$ 为延迟模式总步数；$L_{\mathrm{delay}}$ 为集齐第 1 帧全部 $Q$ 层码本的理论等待秒数；$\max_q \Delta_q$ 为最慢码本层的右移帧数。

预测 $c_{t,q}$ 时能看见同帧全部更粗层 $c_{t,q'}$（$q'<q$）的充要条件是偏移严格递增：

$$
\Delta_{q'} < \Delta_q \quad \forall\, 1 \le q' < q \le Q \tag{6-6}
$$

> **符号速译**：$\Delta_{q'},\ \Delta_q$ 分别为粗层 $q'$ 与细层 $q$ 的帧偏移；只要 $\Delta_q-\Delta_{q'}\ge 2$，精细层还能免费前瞻未来 $\Delta_q-\Delta_{q'}-1$ 帧的粗码本。

最小整数解即 MusicGen 线性延迟 $\Delta_q = q-1$，其联合概率与每步输入嵌入聚合为：

$$
\begin{aligned}
P_{\mathrm{delay}}(\mathbf{C})
  &= \prod_{s=1}^{T_a + Q - 1} \prod_{q=1}^{Q}
     P_{\theta}\!\left(c_{s-q+1,\,q} \;\middle|\; \mathbf{C}_{\mathcal{P}(<s)}\right), \\
\mathbf{x}_s^{\mathrm{in}}
  &= \sum_{q=1}^{Q} \mathbf{E}_q\!\left(c_{s-q,\,q}\right)
     \in \mathbb{R}^{d_{\mathrm{llm}}}
\end{aligned} \tag{6-7}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\Delta_q$ | 调控 | 第 $q$ 层相对第 1 层的右移帧数 | 非负整数；线性延迟取 $q-1$，并行取 $0$ |
| $S_{\mathrm{delay}},\ L_{\mathrm{delay}}$ | 目标 | 总步数与首帧完整就绪理论等待时长 | 步数 $T_a+Q-1$；时长 $(1+\max_q\Delta_q)/f_r$ 秒 |
| $d_{\mathrm{llm}}$ | 结构 | 语言主干 Transformer 的隐藏维度 | 正整数（主干每步向量宽度） |
| $\mathbf{E}_q(\cdot)$ | 输入 | 第 $q$ 层码本的独立嵌入查表矩阵 | 输出 $\in\mathbb{R}^{d_{\mathrm{llm}}}$，越界取 `<BOS>`/`<PAD>` |
| $\mathbf{x}_s^{\mathrm{in}}$ | 状态 | 第 $s$ 步 $Q$ 路相加后送入主干的向量 | $\in\mathbb{R}^{d_{\mathrm{llm}}}$；输入取上一步已生成的 $c_{s-q,q}$ 来预测当前步 $c_{s-q+1,q}$，帧号差 1 正是自回归单步右移 |

> **30 秒代入验算**：取 $D=8\ \mathrm{s},\ f_r=12.5\ \mathrm{Hz}$（单帧 $80\ \mathrm{ms},\ T_a=100$）、$Q=8$（`E06-01`）。展平需 $800$ 步（`320,400` 注意力对）；线性延迟需 $100+7=107$ 步（`5,778` 对，缩至展平的 **`1.80%`**），但首帧须等 $(1+7)\times 80 = \mathbf{640\ \mathrm{ms}}$。退化检验：$\Delta_q\equiv 0$ 退回并行；$Q=1$ 三者重合。

#### 2. RQ-Transformer（时空深度分层）

面对 $Q=8$ 时的 $640\ \mathrm{ms}$ 首帧等待，**Moshi**（`arXiv:2410.00037`，全双工状态机见第 9 章）把架构拆为两级并加入时间对齐的**内心独白**文本 token $W_t$：

$$
\begin{aligned}
\mathbf{e}_t^{\mathrm{in}}
  &= \mathbf{E}_{\mathrm{txt}}(W_{t-1})
     + \sum_{q=1}^{Q} \mathbf{E}_q^{(\mathrm{sys})}\!
       \left(\tilde{c}_{t-1,q}^{(\mathrm{sys})}\right) \\
  &\quad + \sum_{q=1}^{Q} \mathbf{E}_q^{(\mathrm{usr})}\!
       \left(\tilde{c}_{t-1,q}^{(\mathrm{usr})}\right), \\
\mathbf{h}_t &= \mathrm{TempTransformer}\!\left(\mathbf{e}_{1:t}^{\mathrm{in}}\right)
\end{aligned} \tag{6-8}
$$

> **符号速译**：$\mathbf{e}_t^{\mathrm{in}}$ 为第 $t$ 拍将上帧 17 路嵌入（1 文本 + 8 系统码 + 8 用户码）相加后的单向量；$\mathbf{h}_t\in\mathbb{R}^{d_{\mathrm{temp}}}$ 为 7B 时间主干输出的第 $t$ 帧全局隐态，$d_{\mathrm{temp}}$ 为时间主干隐藏维；错位码元满足语义层 $\tilde{c}_{t,1}=c_{t,1}$、声学残差层 $\tilde{c}_{t,q}=c_{t-\Delta_{\mathrm{ac}},\,q}$（$q\ge 2$，越界填 `<PAD>`）。

$$
\begin{aligned}
P\!\left(W_t, \tilde{\mathbf{c}}_t^{(\mathrm{sys})} \;\middle|\; \mathbf{h}_t\right)
  &= P_{\mathrm{temp}}\!\left(W_t \;\middle|\; \mathbf{h}_t\right) \\
  &\quad \cdot \prod_{q=1}^{Q} P_{\mathrm{dep}}^{(q)}\!
     \left(\tilde{c}_{t,q}^{(\mathrm{sys})} \;\middle|\; \mathbf{h}_t,\, W_t,\, \tilde{c}_{t,1:q-1}^{(\mathrm{sys})}\right)
\end{aligned} \tag{6-9}
$$

> **符号速译**：$W_t$ 为内心独白文本 token；$P_{\mathrm{temp}}$ 为时间主干预测当前拍内心独白文本的条件概率头；深度子网只生成系统端回复码本 $\tilde{\mathbf{c}}_t^{(\mathrm{sys})}$，用户端音频仅经式 (6-8) 作为外部输入条件；$P_{\mathrm{dep}}^{(q)}$ 为 6 层轻量深度子网（深度子网隐藏维 $d_{\mathrm{dep}}=1024$，各层微步配有独立投影权重）在帧内串行跑第 $q$ 微步的条件概率头，跨帧 KV 缓存为零。

$$
L_{\mathrm{RQ}} = \frac{1 + \Delta_{\mathrm{ac}}}{f_r} \tag{6-10}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tilde{c}_{t,q}^{(\mathrm{sys})},\ \tilde{c}_{t,q}^{(\mathrm{usr})}$ | 目标/输入 | 施加声学延迟后的系统回复与用户输入离散码元 | 离散整数；$\tilde{c}_{t,1}=c_{t,1}$，对 $q\ge 2$ 有 $\tilde{c}_{t,q}=c_{t-\Delta_{\mathrm{ac}},q}$ |
| $d_{\mathrm{temp}},\ d_{\mathrm{dep}}$ | 结构 | 时间主干隐藏维与深度子网隐藏维 | 正整数；Moshi 中 $d_{\mathrm{dep}}=1024$ |
| $\Delta_{\mathrm{ac}}$ | 调控 | 仅加在声学残差层上的帧偏移 | 非负整数，Moshi 取 $1$ 或 $2$ 帧 |
| $L_{\mathrm{RQ}}$ | 目标 | 首帧全部 $Q$ 层完整就绪的理论等待时长 | 单位秒（s），$(1+\Delta_{\mathrm{ac}})/f_r$ |

> **30 秒代入验算**：取 $f_r=12.5\ \mathrm{Hz}$、$\Delta_{\mathrm{ac}}=1$。第 $t=3$ 拍（$240\ \mathrm{ms}$）时，时间主干输出 $\mathbf{h}_3$ 并预测 $W_3$，深度主干在帧内串行跑 8 微步，依次吐出第 3 帧语义码 `c_{3,1}` 与第 2 帧声学残差 `c_{2,2..8}`，首帧等待仅 $(1+1)\times 80=\mathbf{160\ \mathrm{ms}}$（比线性延迟直省 $480\ \mathrm{ms}$）。工程瓶颈在于带宽（`E06-04`）：6 层子网单套约 `75.50 M` 参数，8 路独立权重膨至 `603.98 M`，BF16 下每 $80\ \mathrm{ms}$ 需搬运 `1.208 GB`（`1.125 GiB`），单路仅深度子网即占 **`15.1 GB/s`** 显存带宽。此外，**MoshiVis**（`2503.15633`）以约 206M 门控交叉注意力适配器为冻结 Moshi 补齐视觉输入。

| 因子分解方案（$T_a=100, Q=8, 12.5\ \mathrm{Hz}$） | 全局步数 $S$ | 注意力对数占比 | 帧内因果 | 首帧延迟 | 核心工程瓶颈 |
|---|---|---|---|---|---|
| **展平（Flatten）** | $800$ | $100.0\%$ | 是 | $80\ \mathrm{ms}$（8 次主干） | 序列膨胀 $Q\times$、注意力膨胀 $Q^2\times$ |
| **并行（Parallel）** | $100$ | $1.58\%$ | **否** | $80\ \mathrm{ms}$ | 同帧独立假设引发谐波裂化 |
| **线性延迟（MusicGen）** | $107$ | $1.80\%$ | 是 | $640\ \mathrm{ms}$ | $Q$ 增大时首帧延迟线性累加 |
| **RQ-Transformer（Moshi）** | $100$（+深度微步） | $1.58\%$ | 是 | $160\ \mathrm{ms}$（$\Delta_{\mathrm{ac}}=1$） | 8 路独立权重解码带宽热点 |
| **块编码（MiMo $P=4$）** | $25$ | $0.10\%$ | 是（块内） | $320\ \mathrm{ms}$（25 Hz 为 $160\ \mathrm{ms}$） | 须攒满 $P$ 帧才产出首块 |

<a name="sec-6-1-4"></a>

### 6.1.4 配套定量图、互动微模拟器与多流对齐听觉对照

![图20 四种多流自回归模式的主干线性步数增长与注意力 FLOPs 对首帧延迟权衡](../figures/fig20_ch04_delay_pattern_steps.png)

**三步读懂图 20**：① 左图 (a) 在 $60\ \mathrm{s}$ 时展平红线直冲 `6,000` 步，Delay（`757`）与 Moshi（`750`）缩减 `7.9×`；② 右图 (b) 展示二次注意力倍率对首帧延迟的权衡，Flatten 挂顶 `(80 ms, 64.0×)`，Moshi RQ 回到 `(160 ms, 1.0×)`；③ 红框警示左下角 Parallel 为切断帧内依赖的“伪冠军”，真正可用的左下角方案是带条件预测的 Qwen3 Talker+MTP（Multi-Token Prediction，多 token 并行预测头，见 §6.3）。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?embed=1" data-sim-title="Sim-06 互动实验室：多流 Delay Pattern 排布与 TMRoPE 时间对齐">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Sim-06 互动实验室：多流 Delay Pattern 排布与 TMRoPE 时间对齐
      <span class="sim-embed-sub">动手切换 Flatten / Parallel / Delay / RQ-Transformer，并对比 Qwen2.5 (40 ms) 与 Qwen3 (80 ms) 三维时钟网格</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab02_delay_pattern_tmrope.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **离线直达**：[浏览器实验室 Lab 2：多流 Delay Pattern 与 TMRoPE 交互演示](../assets/readme/lab/lab02_delay_pattern_tmrope.html)（支持零安装本地离线运行，动手切换 Flatten / Parallel / Delay / RQ-Transformer 及 40 ms / 80 ms 三维时钟网格）。

> **听觉对照**：多码本写错 1 格偏移就会毁掉听感。运行 [`generate_ch04_audio.py`](../codes/chapters/ch04/examples/generate_ch04_audio.py)（共享增益 `1.0`，[MANIFEST.json](../codes/chapters/ch04/audio/MANIFEST.json)）基于真实中文女声与男声母源（`zh_female_clean.wav + zh_male_clean.wav`）生成两段 $2.56\ \mathrm{s}$ 对照音频（字音起振点 `0.04 / 0.64 / 1.32 / 1.92 s`，试听前请调低音量）：

| 试听音频（2.56 s, 16 kHz, 共享增益 `1.0`） | RMS / Peak（dBFS） | 跨带时延 / 零滞后相关 | 听感差异 |
|---|---|---|---|
| [`ch04_multistream_aligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_aligned.wav) | $-15.93$ / $-1.41$ | `0.0 ms` / **`0.4474`** | `CB1` 与 `CB2..8` 严密对齐，中文女声与男声辅音爆发与高频谐波自然融合 |
| [`ch04_multistream_misaligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_misaligned.wav) | $-16.08$ / $-1.91$ | `+80.0 ms` / **`-0.0534`** | 高频残差晚到 1 帧（`80 ms`），跨带零滞后相关翻负，每个音节拖出闷低频与金属双影重音 |

<a name="sec-6-1-5"></a>

### 6.1.5 失效边界

> **失效边界**：当 $Q \ge 16$ 且 $f_r=12.5\ \mathrm{Hz}$ 时，线性延迟首帧就绪延迟至少为 $1.28\ \mathrm{s}$，超出实时对话约 $300\ \mathrm{ms}$ 阈值；此时须改用深度子网络（RQ-Transformer / MTP）或转向低帧率单码本配流式解码器。

---

<a name="sec-6-2"></a>

## 6.2 单流与交错式语音-文本自回归：GLM-4-Voice、Step-Audio 与 Kimi-Audio

另一条路线把语音压成单码本或双码本并直接并入文本词表 $\mathcal{V}_{\mathrm{uni}}=\mathcal{V}_{\mathrm{txt}}\cup\mathcal{V}_{\mathrm{aud}}\cup\mathcal{V}_{\mathrm{ctrl}}$，用单流因果主干优化统一交叉熵：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{AR}}(\theta)
  &= -\sum_{m=1}^{N} \log P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right), \\
P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right)
  &= \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{uni}} \mathbf{h}_m\right)_{u_m}
\end{aligned} \tag{6-11}
$$

> **符号速译**：$\mathbf{u}=(u_1,\dots,u_N)$ 为交错拼接序列；$\mathbf{h}_m\in\mathbb{R}^{d_{\mathrm{llm}}}$ 为第 $m$ 步隐态；$\mathbf{W}_{\mathrm{uni}}$ 为覆盖全部模态的统一输出投影矩阵。

这条路线沿三代代表系统递进：**GLM-4-Voice**（`13:26` 提词交错）$\to$ **Step-Audio**（`2:3` 异频双码本）$\to$ **Kimi-Audio**（输入加连续特征、输出拆双头根治词表竞争）。

<details>
<summary>扩展阅读：早期离散统一表征探索（Unified-IO 2 / SpeechGPT / AnyGPT / MOSS-Speech）</summary>

早期 Unified-IO 2、SpeechGPT 与 AnyGPT 验证了离散统一建模，但常须生成整段文字后再开口导致首包延迟高；后续 MOSS-Speech 与 SpeechGPT 2.0 尝试直接语音输出或压缩文本前置等待。

</details>

<a name="sec-6-2-1"></a>

### 6.2.1 GLM-4-Voice：`12.5 Hz` 单码本与 `13:26` 文本提词交错

**GLM-4-Voice**（`arXiv:2412.02612`，基于 GLM-4-9B）在 Whisper 中间层插入单级 VQ（$V_a=16{,}384\Rightarrow 14\ \mathrm{bits}$），帧率 $12.5\ \mathrm{Hz}$，总码率仅 `175 bps`（音色由后端流式 CosyVoice 声码器补全）：

$$
R_{\mathrm{GLM}} = f_r \log_2 V_a = 12.5 \times 14 = 175\ \mathrm{bps} \tag{6-12}
$$

> **符号速译**：$R_{\mathrm{GLM}}$ 为单码本音频码率（十进制 $\mathrm{bps}$），由帧率 $f_r$ 乘单码信息量 $\log_2 V_a$ 得出。

输出序列按固定 `13:26` 交替吐出文本与语音块，让文字永远略微跑在声音前面充当提词器：

$$
\begin{aligned}
\mathbf{u}_{\mathrm{out}} = \big[
  &w_1,\dots,w_{13},\; a_1,\dots,a_{26}, \\
  &w_{14},\dots,w_{26},\; a_{27},\dots,a_{52},\;\dots\big]
\end{aligned} \tag{6-13}
$$

> **符号速译**：$w_i$ 为文本 token（每块 13 个），$a_t$ 为 $12.5\ \mathrm{Hz}$ 语音 token（每块 26 帧即 $2.08\ \mathrm{s}$）；后端只需攒满前 10 个语音 token（全局第 $13+10=23$ 步，对应 $800\ \mathrm{ms}$ 音频，`E06-06`）即可起播。

![图146 单流纯语音自回归与 GLM-4-Voice 文本–语音 13:26 固定交错自回归序列编排及动态交错演进对比](../figures/fig146_concept_interleaved_ar_strip.png)

**三步读懂图 146**：① 上栏 (a) 纯语音单流缺少显式文字锚点，长回复易逻辑漂移；② 下栏 (b) 先写 13 字 `T1..T13` 立刻跨过红虚线进入 TTFA 起播区，蓝弧表示声学紧锚前文，绿弧表示下文回看历史韵律；③ 固定 `13:26` 属于 GLM-4-Voice，后续 Step-Audio 2 与 Qwen3.5 ARIA 演进为自适应动态交错。

<a name="sec-6-2-2"></a>

### 6.2.2 Step-Audio：`2:3` 异频双码本谐频对齐

为保住歌唱与方言韵律，**Step-Audio**（`arXiv:2502.11946`）将 $50/3\approx 16.7\ \mathrm{Hz}$ 语言学码本（$V=1{,}024,\ 10\ \mathrm{bits}$，下标 $\mathrm{sem}$）与 $25\ \mathrm{Hz}$ 语义码本（$V=4{,}096,\ 12\ \mathrm{bits}$，下标 $\mathrm{ac}$）按 `2:3` 对齐：

$$
\begin{aligned}
\Delta T_{\mathrm{sem}} &= \frac{2}{50/3\ \mathrm{Hz}} = 0.12\ \mathrm{s}, \\
\Delta T_{\mathrm{ac}} &= \frac{3}{25\ \mathrm{Hz}} = 0.12\ \mathrm{s}
\end{aligned} \tag{6-14}
$$

> **符号速译**：$\Delta T_{\mathrm{sem}},\ \Delta T_{\mathrm{ac}}$ 为两路单块周期，精确同为 `120 ms`（零漂移）；总码率约 `467 bps`，合并速率 `41.7 tok/s`（`E06-07`）。后续 **Step-Audio 2** 适配器降采至 `12.5 Hz` 并补齐工具调用，**StepAudio 3 Realtime**（`2609.14005`）扩至五模型家族与边说边想全双工。

<a name="sec-6-2-3"></a>

### 6.2.3 Kimi-Audio：输入“连续+离散”相加与输出双并行头

**Kimi-Audio**（`arXiv:2504.18425`，基于 Qwen2.5-7B，整包约 9.8B）做了一次关键不对称改造：输入端把 $12.5\ \mathrm{Hz}$ 离散语义嵌入与连续 Whisper 特征逐帧相加，输出端拆为独立文本头与音频语义头：

$$
\begin{aligned}
\mathbf{x}_t^{\mathrm{in}}
  = \mathbf{E}_{\mathrm{sem}}\!\left(c_t^{\mathrm{sem}}\right)
  + \mathbf{W}_{\mathrm{ac}} \mathbf{h}_t^{\mathrm{Whisper}}
  \in \mathbb{R}^{d_{\mathrm{llm}}}
\end{aligned} \tag{6-15}
$$

> **符号速译**：$c_t^{\mathrm{sem}}$ 为第 $t$ 帧离散语义码，$\mathbf{h}_t^{\mathrm{Whisper}}$ 为连续 Whisper 声学隐向量，$\mathbf{W}_{\mathrm{ac}}$ 将其投影到 $d_{\mathrm{llm}}$ 维后相加，兼顾语义对齐与环境声保真。

| 维度 | GLM-4-Voice (`2412.02612`) | Step-Audio (`2502.11946`) | Kimi-Audio (`2504.18425`) |
|---|---|---|---|
| **语言主干** | GLM-4-9B | Step-1 130B | Qwen2.5-7B（整包约 9.8B） |
| **输入声学表征** | 12.5 Hz 单码本 VQ | 16.7 + 25 Hz 双码本 VQ | **12.5 Hz 离散语义 + 连续 Whisper** |
| **音频输出码率** | 12.5 Hz, 175 bps | 41.7 tok/s, 467 bps (`2:3`) | 12.5 Hz 离散语义 token |
| **输出头结构** | 统一词表交错 (`13:26`) | 统一词表交错 (`2:3`) | **分离并行文本头 + 音频头** |

<a name="sec-6-2-4"></a>

### 6.2.4 统一词表 Softmax 竞争 vs. 分离并行头

> **直觉锚点**：在统一词表里，哪怕这一步只想写一个字，Softmax 分母也须把整个音频词表的指数全算进去——只要音频打分整体上漂，文字概率就会被直接吸走。

令 $Z_{\mathrm{uni}} = Z_{\mathrm{txt}} + Z_{\mathrm{aud}}$。当目标为文本 token $y^*\in\mathcal{V}_{\mathrm{txt}}$ 时，统一词表损失增量与音频侧反向梯度总和精确为：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{uni}} - \mathcal{L}_{\mathrm{sep}}
  &= \log\!\left(\frac{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}}{Z_{\mathrm{txt}}}\right)
   = -\log\!\left(1 - P_{\mathrm{leak}}^{\mathrm{aud}}\right), \\
\sum_{u \in \mathcal{V}_{\mathrm{aud}}}
  \left|\frac{\partial \mathcal{L}_{\mathrm{uni}}}{\partial \ell_u}\right|
  &= P_{\mathrm{leak}}^{\mathrm{aud}}
   \triangleq \frac{Z_{\mathrm{aud}}}{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}}
\end{aligned} \tag{6-16}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $Z_{\mathrm{txt}},\ Z_{\mathrm{aud}}$ | 状态 | 文本与音频子词表各自的指数和 $\sum e^\ell$ | 正实数标量 |
| $\mathcal{L}_{\mathrm{uni}},\ \mathcal{L}_{\mathrm{sep}}$ | 目标 | 统一词表头与分离文本头的交叉熵损失 | 单位 `nats`，恒有 $\mathcal{L}_{\mathrm{uni}} > \mathcal{L}_{\mathrm{sep}}$ |
| $P_{\mathrm{leak}}^{\mathrm{aud}}$ | 状态 | 被音频词表吸走的概率总量（等于反向泄漏梯度和） | 无量纲比例 $\in(0,1)$ |
| $\ell_u$ | 调控 | 第 $u$ 个音频词表项的 logit（即 Softmax 前的未归一化打分） | 实数标量 |

> **30 秒代入验算**：取 `E06-08`——文本打分 `[2.5, 1.0, 0.2, -0.5]`（$Z_{\mathrm{txt}}\approx 16.7287$），音频打分 `[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]`（$Z_{\mathrm{aud}}\approx 9.6671$）。分离头损失恒为 `0.3171 nats`；统一头因音频吸走 `36.62%` 概率，损失升至 `0.7732 nats`。若音频打分整体上漂 `+2.0`（$Z_{\mathrm{aud}}$ 乘 $e^2\approx 7.3891$），泄漏骤升至 **`81.02%`**，文本损失暴涨至 **`1.9791 nats`**（分离头的 `6.24×`）。早融合统一词表（Chameleon，`2405.09818`）须配 `QK-Norm` 与 **`z-loss`**（$\lambda_z\log^2 Z_{\mathrm{uni}}$ 抑漂移），而分离并行头则从结构上根治分母竞争。

<a name="sec-6-2-5"></a>

### 6.2.5 失效边界

> **失效边界**：单流统一词表中音频帧率远超文本速率且文本回放不足时，配分竞争容易诱发文本退化（语音税）；同时极低码率单码本（如 `175 bps`）无法保真刻画重叠人声、乐器织体与复杂环境声。

---

<a name="sec-6-3"></a>

## 6.3 解耦 Thinker–Talker 双系统与 3D 时间对齐位置编码（TMRoPE）

单流统一词表易诱发语音税，退回传统级联管线（ASR $\to$ LLM $\to$ TTS）又会在离散文字瓶颈抹平语气与环境声。双系统解耦与三维挂钟同时解决“发声小脑如何读懂语气”与“异帧率音视频如何同拍对齐”两大痛点。

<a name="sec-6-3-1"></a>

### 6.3.1 Thinker–Talker 双脑桥接与 Talker+MTP 流水线

> **直觉锚点**：Thinker 是负责多模态理解与逻辑思考的“大脑”，Talker 是负责把意思说出口的“发声小脑”。它不同于传统级联，因为小脑除读文字外，还通过旁路直接读取语气隐态或原始音视特征。

给定多模态对齐序列 $\mathbf{Z}_{\mathrm{omni}}$，Thinker 自回归生成文本思考与回答：

$$
\begin{aligned}
\mathbf{h}_i^{\mathrm{think}}
  &= \mathrm{Thinker}_{\theta_T}\!\left(\mathbf{Z}_{\mathrm{omni}},\, w_{<i}\right)
     \in \mathbb{R}^{d_T}, \\
P_{\mathrm{think}}\!\left(w_i \;\middle|\; w_{<i}, \mathbf{Z}_{\mathrm{omni}}\right)
  &= \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{txt}} \mathbf{h}_i^{\mathrm{think}}\right)_{w_i}
\end{aligned} \tag{6-17}
$$

> **符号速译**：$\mathbf{Z}_{\mathrm{omni}}$ 为编码对齐后的多模态输入；$\theta_T$ 与 $d_T$ 分别为 Thinker 的参数集与隐藏维度；$\mathbf{h}_i^{\mathrm{think}}\in\mathbb{R}^{d_T}$ 为 Thinker 第 $i$ 步顶层隐态；$\mathbf{W}_{\mathrm{txt}}\in\mathbb{R}^{|\mathcal{V}_{\mathrm{txt}}|\times d_T}$ 为文本输出头投影矩阵；$w_i$ 为输出的离散文本 token。

跨过文字瓶颈的声学条件桥接经历了两代演进：**Qwen2.5-Omni**（`2503.20215`）将 Thinker 顶层连续隐态 $\mathbf{h}_i^{\mathrm{think}}$ 与文本嵌入双轨送给 Talker；[Qwen3-Omni](https://arxiv.org/html/2509.17765v1)（`2509.17765`）改为直连流式离散文本 $w_i$ 与前端底层多模态特征 $\mathbf{Z}_{\mathrm{mm}}$（发声前可改写回复文字，同时保住声学韵律语境）：

$$
\begin{aligned}
\mathbf{c}_i
  = \phi_{\mathrm{bridge}}\!\Big(
    \mathbf{h}_i^{\mathrm{think}}\ \text{or}\ \mathbf{Z}_{\mathrm{mm}},\;
    \mathbf{E}_{\mathrm{txt}}(w_i)
  \Big) \in \mathbb{R}^{d_S}
\end{aligned} \tag{6-18}
$$

> **符号速译**：$\mathbf{c}_i\in\mathbb{R}^{d_S}$ 为桥接函数 $\phi_{\mathrm{bridge}}$ 融合后传给 Talker 的第 $i$ 步声学条件，$d_S$ 为 Talker 隐藏维度；$\mathbf{Z}_{\mathrm{mm}}$ 为前端直连多模态特征。

Talker 每帧按流式游标 $\pi(t)$ 读取已到达条件 $\mathbf{c}_{\le\pi(t)}$ 预测主码 `CB0`（0-based 记 $a_{t,0}$），再由轻量 5 层 **MTP（Multi-Token Prediction，多 token 并行预测）子网**在同帧内补齐残差 `CB1..15`，其结构与 Moshi 深度子网一脉相承：

$$
\begin{aligned}
P_{\mathrm{talk}}\!\left(\mathbf{a}_{1:T_a} \;\middle|\; \mathbf{c}_{1:L_y}\right)
  &= \prod_{t=1}^{T_a}
     P_{\theta_S}\!\left(a_{t,0} \;\middle|\; \mathbf{a}_{<t},\, \mathbf{c}_{\le \pi(t)}\right) \\
  &\quad \cdot \prod_{q=1}^{Q-1}
     P_{\theta_{\mathrm{MTP}}}\!\left(a_{t,q} \;\middle|\; \mathbf{h}_t^{\mathrm{talk}},\, a_{t,<q}\right)
\end{aligned} \tag{6-19}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{h}_i^{\mathrm{think}},\ \mathbf{Z}_{\mathrm{mm}}$ | 输入 | Thinker 顶层隐态，或前端直连的多模态音视特征 | $\mathbf{h}_i^{\mathrm{think}}\in\mathbb{R}^{d_T}$，$d_T$ 为 Thinker 隐藏维 |
| $L_y,\ \mathbf{c}_i,\ \pi(t)$ | 状态/调控 | Thinker 输出文本序列长度、第 $i$ 步声学条件与流式读字游标 | $L_y\in\mathbb{Z}_{>0}$；$\mathbf{c}_i\in\mathbb{R}^{d_S}$；$\pi(t)$ 单调非降，约每 $3\text{–}4$ 帧加 1 |
| $\mathbf{h}_t^{\mathrm{talk}}$ | 状态 | Talker 第 $t$ 帧解码隐态（供同帧 MTP 子网条件生成） | $\mathbf{h}_t^{\mathrm{talk}}\in\mathbb{R}^{d_S}$，$d_S$ 为 Talker 隐藏维 |
| $\theta_T,\ \theta_S,\ \theta_{\mathrm{MTP}}$ | 参数 | Thinker、Talker 主干与 5 层 MTP 子网各自的参数集 | 独立参数组，支持梯度隔离与分卡部署 |
| $a_{t,0},\ a_{t,1:Q-1}$ | 目标 | Talker 主码本 `CB0` 与 5 层 MTP 补齐的残差码 `CB1..15` | 0-based 离散整数码元 |

> **30 秒代入验算**：将式 (6-18) 具化为线性混合 $\mathbf{c}_i=\alpha\mathbf{h}_i^{\mathrm{think}}+(1-\alpha)\mathbf{e}_{\mathrm{txt}}$（`E06-09`）。两句回复字面同为“干得真棒”，但真诚与反讽下 Thinker 隐态分别为 $[0.8, 0.6, 0.4, 0.2]^\top$ 与 $[-0.8, -0.6, 0.4, 0.2]^\top$，原始欧氏间距 $\sqrt{1.6^2+1.2^2} = \mathbf{2.0}$。取 $\alpha=0$（传统级联），Talker 条件间距塌缩为 **`0.0`**；取 $\alpha=0.5$，条件间距保留为 **`1.0`**。只有语音损失流回 Thinker 参数的全部可微路径均截断时才成立 $\nabla_{\theta_T}\mathcal{L}_{\mathrm{talk}}=\mathbf{0}$，文本能力仍须复测核实。

![图102 Qwen3-Omni 稀疏 MoE Thinker–Talker 全模态架构流（离散文本与底层多模态特征直连）](../figures/fig102_concept_thinker_talker_qwen3.png)

**三步读懂图 102**：① 左侧音频经 **AuT（~0.6B）** $8\times$ 降采至 `12.5 Hz`，视觉经 **Qwen3-VL（~543M）**，经交错 `TM-RoPE [24,20,20] · 80 ms` 汇入 **Thinker（30.5B-A3.3B MoE）**；② 中间蓝虚线传离散词 $w_i$、绿实线直连前端 $\mathbf{Z}_{\mathrm{mm}}$；③ 右侧 **Talker（3B-A0.3B）** $\to$ **5L MTP（~80M）** $\to$ **Code2Wav（~200M 因果卷积）** 一步出 $24\ \mathrm{kHz}$ 波形，[报告表 2](https://arxiv.org/html/2509.17765v1#S2.T2) 估得单路冷启首包 `234 ms`（四路 `728 ms`，不含客户端缓冲）。

围绕双脑解耦，开源社区分化出三类主流工程变体（早期渐进原型 `VITA-1.5 / Ola / OpenOmni` 属过渡脉络，完整条目见 `ecosystem.html`）：

| 开源工程变体路线 | 代表模型与许可 | 核心差异化设计 |
|---|---|---|
| **分阶段冻结主干** | **Freeze-Omni**（`2411.00774`）、**LLaMA-Omni 2**（`2505.02625`） | 阶段 II 冻结语言主干参数，仅训流式语音侧模块 |
| **双分辨与长音频解耦** | **Fun-Audio-Chat**（`2512.20156`, Apache-2.0）、**MGM-Omni**（`2509.25131`） | 双分辨缓解速率差；后者支持超 1 h 理解与超 10 min 生成 |
| **端侧轻量全双工** | **MiniCPM-o 4.5**（`2604.27393`, Apache-2.0, 9B） | **SigLIP 2 + Whisper-medium 音频编码器 + Qwen3-8B + CosyVoice2**，端侧主动全双工 |

<a name="sec-6-3-2"></a>

### 6.3.2 3D 时间对齐位置编码（TMRoPE）

> **直觉锚点**：1D RoPE 只数序列下标。一段 2 秒画面（$2\ \mathrm{fps}, 16\times 16$）占 `1,024` 格，同期 $25\ \mathrm{Hz}$ 声音只占 `50` 格——先排画面再排声音，同一毫秒的声画会被撕开几百格。TMRoPE 给所有模态发了一块统一挂钟，让同一时刻的声音和画面共享完全相同的时间刻度 $p_t$。

将 $d_h=128$ 维（64 个 2D 旋转对）切为时间、高、宽三段旋转块（以 Qwen2.5 `[16, 24, 24]` 为例）：

$$
\begin{aligned}
\mathbf{R}_{\Theta}(\mathbf{p}) = \operatorname{diag}\!\Big(
&\mathbf{R}_{\Theta^{(t)}}(p_t)_{[32\ \mathrm{dims}]},\;
\mathbf{R}_{\Theta^{(h)}}(p_h)_{[48\ \mathrm{dims}]}, \\
&\mathbf{R}_{\Theta^{(w)}}(p_w)_{[48\ \mathrm{dims}]}\Big) \in \mathbb{R}^{128 \times 128}
\end{aligned} \tag{6-20}
$$

> **符号速译**：$\mathbf{R}_{\Theta}(\mathbf{p})$ 为分块对角正交旋转矩阵（时间 16 对 32 维、高 24 对 48 维、宽 24 对 48 维，满足 $\mathbf{R}^\top\mathbf{R}=\mathbf{I}$）；$\Theta = (\Theta^{(t)}, \Theta^{(h)}, \Theta^{(w)})$ 为总旋转角频率集合及按时间、高、宽三轴切分的角频率子集，各对角频率按旋转基频底数 $B_{\mathrm{rope}} = 10^4$ 的几何级数 $B_{\mathrm{rope}}^{-2j/d_h}$ 设定。

三模态按统一物理挂钟 $\Delta t_{\mathrm{tick}}$ 赋值三维坐标：

$$
\begin{aligned}
\mathbf{p}_{\mathrm{txt}}(n) &= (n,\; n,\; n), \\
\mathbf{p}_{\mathrm{aud}}(t_{\mathrm{c}})
  &= \big(p_t(t_{\mathrm{c}}),\; p_t(t_{\mathrm{c}}),\; p_t(t_{\mathrm{c}})\big), \\
p_t(t_{\mathrm{c}})
  &= \left\lfloor \frac{t_{\mathrm{c}}}{\Delta t_{\mathrm{tick}}} \right\rfloor + p_0, \\
\mathbf{p}_{\mathrm{vid}}(t_{\mathrm{c}}, r, c) &= \big(p_t(t_{\mathrm{c}}),\; r,\; c\big)
\end{aligned} \tag{6-21}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{p}=(p_t,p_h,p_w)$ | 输入 | Token 的三维物理时空坐标（时间、行、列） | 非负整数三元组 |
| $\Theta,\ \Theta^{(t)},\ \Theta^{(h)},\ \Theta^{(w)}$ | 调控 | 总旋转角频率集合及时间、高、宽三轴角频率子集 | 单位 $\mathrm{rad/step}$，由旋转基频底数 $B_{\mathrm{rope}}=10^4$ 生成 |
| $B_{\mathrm{rope}}$ | 调控 | RoPE 旋转基频底数（决定最慢角频率波长） | 正实数常量，默认取 $10^4$ |
| $n,\ r,\ c$ | 输入 | 文本 token 序号、视频网格 patch 行号与列号 | 非负整数标量，$r, c$ 为二维图像块行列索引 |
| $\Delta t_{\mathrm{tick}}$ | 调控 | 物理挂钟每跳 1 格代表的时长 | Qwen2.5 `40 ms`、Qwen3 `80 ms`、Qwen3.5 `160 ms` |
| $t_{\mathrm{c}},\ p_0$ | 输入 | 事件物理时间戳（秒）与前序起始偏移 | $t_{\mathrm{c}}\ge 0$，$p_0\in\mathbb{Z}_{\ge 0}$ |

> **30 秒代入验算**：① 4D 极小旋转——$\mathbf{q}=[1,0,1,0]^\top$、频率 $\theta_t=\pi/2,\ \theta_h=\pi/4$，施加 $(p_t=1,p_h=2)$：前后两块各转 $90^\circ$ 变 $[0,1]$，互不串扰。② 4 秒音视频交错（`E06-11`，每 2 秒块先 1,024 视频后 50 音频）：在 $t_{\mathrm{c}}=1.0\ \mathrm{s}$ 处，1D 序号把视频放 `#512`、同期音频放 `1024+25 = #1049`，撕开 **`537` 格**（块首更达 `1,024` 格）；`40 ms` 3D TMRoPE 让二者同取 $p_t = \mathbf{25}$，时间错位归零。

**为什么音频取 `(p_t, p_t, p_t)` 而不是 `(p_t, 0, 0)`？** 后两维写零会浪费 75% 旋转维、令纯音频长程分辨力坍缩；沿对角线既让纯音频精确退化为满容量 1D RoPE，又在与视频做内积时保持 $\Delta p_t=0$。同时，Qwen2.5 连续分块 `[16,24,24]` 最慢时间波长在 $B_{\mathrm{rope}}=10^4$ 下仅 `54.4` 格（`2.18 s`）；**Qwen3-Omni** 改为全频段交错 `[24,20,20]` 与 `80 ms` 钟（与 `12.5 Hz` AuT 1:1 锁相且废除 2 秒硬分块），尾部波长跨逾 `47 min`；`floor` 量化误差落入 $[0,\Delta t_{\mathrm{tick}})$，`40 ms` 下恰与广播窗 EBU R37（$[-60,+40]\ \mathrm{ms}$）及 ITU-R BT.1359-1（$[-125,+45]\ \mathrm{ms}$）正侧同量级。

<details data-pdf-mode="open-compact">
<summary>推导证明：3D TMRoPE 一维退化与三维相对平移不变性（式 6-22）</summary>

记 $\mathbf{R}_2(\phi)=\begin{bmatrix}\cos\phi & -\sin\phi \\ \sin\phi & \cos\phi\end{bmatrix}$ 为标准 $2\times 2$ 平面旋转矩阵，并将查询与键向量按时间、高、宽三轴对应维块切分为 $\mathbf{q}=(\mathbf{q}^{(t)},\mathbf{q}^{(h)},\mathbf{q}^{(w)})$ 与 $\mathbf{k}=(\mathbf{k}^{(t)},\mathbf{k}^{(h)},\mathbf{k}^{(w)})$。利用二维旋转正交相加律 $\mathbf{R}_2(\phi)^\top \mathbf{R}_2(\psi) = \mathbf{R}_2(\psi - \phi)$ 按三轴逐块展开内积：

$$
\begin{aligned}
&\left\langle \mathbf{R}_{\Theta}(\mathbf{p}_q)\mathbf{q},\;
   \mathbf{R}_{\Theta}(\mathbf{p}_k)\mathbf{k} \right\rangle \\
&\quad = \sum_{a \in \{t,h,w\}}
  \left(\mathbf{q}^{(a)}\right)^\top
  \mathbf{R}_{\Theta^{(a)}}(p_{q,a})^\top
  \mathbf{R}_{\Theta^{(a)}}(p_{k,a}) \mathbf{k}^{(a)} \\
&\quad = \sum_{a \in \{t,h,w\}}
  \left(\mathbf{q}^{(a)}\right)^\top
  \mathbf{R}_{\Theta^{(a)}}\!\left(p_{k,a} - p_{q,a}\right) \mathbf{k}^{(a)}
\end{aligned} \tag{6-22}
$$

内积仅依赖相对偏移 $\mathbf{p}_k-\mathbf{p}_q$。纯文本 `(37,37,37)` 与 1D RoPE 误差为 `0.0`，三维同步平移 `(+15,+4,+7)` 双精度内积误差仅 `7.11e-15`（`E06-10`）。

</details>

![图21 Qwen2.5-Omni 基准：3D TMRoPE 40 ms 物理时钟四轨对齐与 mrope_section 16-24-24 波长谱分配](../figures/fig21_ch04_tmrope_40ms_timeline.png)

**三步读懂图 21**：① 左图 (a) 四轨共用 `40 ms` 挂钟，$25\ \mathrm{Hz}$ 步进 1 格、$12.5\ \mathrm{Hz}$ 步进 2 格（Qwen3 `80 ms` 下 1:1 步进且取消 2 秒分块；半刻度 `1.5/3.5 s` 因果 `floor` 记 `37/87`，图采用最近偶数标 `38/88`）；② 右图 (b) 显示连续 `[16,24,24]` 把红线时间轴锁在最高频，交错 `[24,20,20]` 铺向全频段尾部；③ 对照下图 103 看立体坐标与 1D 错位归零。

![图103 3D TMRoPE 三轴坐标立方体、2 秒交错协议与 1D 序号错位对比](../figures/fig103_concept_tmrope_3d_cube.png)

**三步读懂图 103**：① 左图 (a) 文本与音频沿紫色对角线推进，视频帧垂直切穿时间轴；② 右图 (b) 上中两栏标出 `32+48+48` 分块与 `2 s` 交错协议；③ 底部黄框对比 $t=1.0\ \mathrm{s}$ 处 `537` 格 1D 错位与 3D 挂钟 $\Delta p_t=0$。

<a name="sec-6-3-3"></a>

### 6.3.3 双系统 KV 缓存显存预算：为什么必须走向混合线性注意力？

解耦双系统要求同时托管三份状态。BF16（$b=2\ \mathrm{B}$）下，单路全模态会话的总 KV 字节开销（二进制 $\mathrm{MiB}=2^{20}\ \mathrm{B},\ \mathrm{GiB}=2^{30}\ \mathrm{B}$）为：

$$
\begin{aligned}
M_{\mathrm{KV}}^{\mathrm{omni}}
&= 2 L_T B H_{\mathrm{kv}}^{(T)} S_{\mathrm{think}} d_h^{(T)} b
+ 2 L_S B H_{\mathrm{kv}}^{(S)} S_{\mathrm{talk}} d_h^{(S)} b \\
&\quad + 2 L_E B H_{\mathrm{kv}}^{(E)} S_{\mathrm{win}} d_h^{(E)} b
\end{aligned} \tag{6-23}
$$

> **符号速译**：系数 $2$ 表示同时缓存 K 与 V；$L, H_{\mathrm{kv}}, d_h$ 为 Thinker ($T$)、Talker ($S$) 与滑窗编码器 ($E$) 的层数、KV 头数与头维；$B$ 为并发路数；$S_{\mathrm{think}}$ 与 $S_{\mathrm{talk}}$ 分别为 Thinker 与 Talker 当前已累积的上下文序列长度（单位：token 数），编码器滑窗长度 $S_{\mathrm{win}}$ 封顶为常量 $O(1)$；$b$ 为单元素字节数（BF16 取 $2\ \mathrm{B}$）。

按 `E06-12` 单路纯语音配置核算：Thinker（48L, $H_{\mathrm{kv}}=4, d_h=128$）单 token 占 `96 KiB`（$16\ \mathrm{tok/s}\Rightarrow 90.00\ \mathrm{MiB/min}$）；Talker（24L）单 token 占 `48 KiB`（50% 发声占空比折合 $8\ \mathrm{tok/s}\Rightarrow 22.50\ \mathrm{MiB/min}$）；AuT 编码器（32L, 8 s 滑窗限死 100 帧）常驻 `15.62 MiB`。三者合计 `1 / 10 / 60 min` 为 **`128.12 MiB` / `1,140.62 MiB` / `6.6071 GiB`**（60 分钟时 Thinker 占 `79.82%`、Talker 占 `19.95%`、编码器仅 `0.23%`）。

一旦叠加 $2\ \mathrm{fps}$ 视频（每帧 64 token $\Rightarrow +128\ \mathrm{tok/s}$），Thinker 速率跃升精确 **`9×`**，单路 10 分钟音视频即达 **`8.15 GiB`**，8 路并发立刻击穿 24 GiB 单卡红线——这正是 §6.4.3 引入定长磁力黑板的工程动因。

<a name="sec-6-3-4"></a>

### 6.3.4 失效边界

> **失效边界**：解耦双系统存在声学反馈盲区——若 Thinker 历史不回写 Talker 被打断时的实际截断位置，用户插话时大脑不知道自己刚说到哪一字（第 9～10 章）；固定 `40 ms` 挂钟亦无法分辨亚帧爆破音瞬态。

---

<a name="sec-6-4"></a>

## 6.4 稀疏 MoE、Gated DeltaNet 定长磁力黑板与开源全模态生态

<a name="sec-6-4-1"></a>

### 6.4.1 稀疏 Top-$k$ MoE 路由、活跃参算术与 Engram 查表分离

> **直觉锚点**：与其每次回答都唤醒一整座千亿参数图书馆，不如拆成 $E$ 个专科小组（专家），每步只唤醒最相关的 $k$ 组做矩阵乘；更进一步，把高频事实知识放进 $O(1)$ 外挂查表内存（Engram），连矩阵乘都省掉。

对隐态 $\mathbf{x}_i\in\mathbb{R}^d$ 计算路由概率 $\mathbf{p}_i=\operatorname{softmax}(\mathbf{W}_r\mathbf{x}_i)$，选中前 $k$ 项集合 $\mathcal{S}_k(\mathbf{x}_i)$ 并局部重归一：

$$
\begin{aligned}
\tilde{g}_{i,e}
  &= \frac{p_{i,e}}{\sum_{j \in \mathcal{S}_k(\mathbf{x}_i)} p_{i,j}}, \\
\mathbf{y}_i
  &= \sum_{e \in \mathcal{S}_k(\mathbf{x}_i)}
     \tilde{g}_{i,e}\,\mathrm{FFN}_e(\mathbf{x}_i)
\end{aligned} \tag{6-24}
$$

> **符号速译**：$\mathbf{W}_r\in\mathbb{R}^{E\times d}$ 为路由器线性投影矩阵，$d$ 为模型隐藏维，$p_{i,e}$ 为路由概率向量 $\mathbf{p}_i$ 的第 $e$ 个专家概率分量；$\tilde{g}_{i,e}$ 为选中专家的局部重归一化权重（求和恒为 $1$）；$\mathbf{y}_i\in\mathbb{R}^d$ 为 MoE 层输出隐态；$\mathrm{FFN}_e$ 为第 $e$ 个专家网络（现代 SwiGLU 含 Gate/Up/Down 三矩阵，$d_{\mathrm{ff}}$ 为单专家前馈中间层维，单专家参数 $3 d d_{\mathrm{ff}}$）。

在批次 $N$ 个 token 上，Switch 均衡辅助损失与纯 FFN 理论稀疏加速比为：

$$
f_e = \frac{1}{k N}\sum_{i=1}^{N}\mathbb{I}\!\left[e \in \mathcal{S}_k(\mathbf{x}_i)\right], \quad
P_e = \frac{1}{N}\sum_{i=1}^{N} p_{i,e}, \quad
\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e P_e \tag{6-25}
$$

> **符号速译**：$\mathbb{I}[\cdot]$ 为示性函数（条件成立取 $1$，否则取 $0$）；$f_e$ 为硬派发占比（不可微），$P_e$ 为软概率均值（传梯度）；均匀派发时 $\mathcal{L}_{\mathrm{aux}}=1$，全塌缩至单一专家时趋近上界 $E$（一般情形存在低于 1 的反例，见 `E06-13`）。

$$
\rho_{\mathrm{FFN}} = \frac{k}{E}, \qquad \mathrm{Speedup}_{\mathrm{FFN}} = \frac{E}{k} \tag{6-26}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{W}_r,\ \mathbf{y}_i$ | 参数/目标 | 路由器线性投影矩阵与 MoE 层输出隐态 | $\mathbf{W}_r\in\mathbb{R}^{E\times d}$，$\mathbf{y}_i\in\mathbb{R}^d$ |
| $d,\ d_{\mathrm{ff}}$ | 结构 | 模型隐藏维与单专家前馈中间层维 | 正整数（Qwen3-Omni Thinker 取 $2048,\ 768$） |
| $p_{i,e},\ \mathbb{I}[\cdot]$ | 状态 | $\mathbf{p}_i$ 第 $e$ 个专家的概率分量与示性函数 | $p_{i,e}\in(0,1)$；$\mathbb{I}[\cdot]\in\{0,1\}$ |
| $E,\ k$ | 调控 | 每层总专家数与单 token 激活专家数 | 正整数，$1\le k\le E$ |
| $\rho_{\mathrm{FFN}}$ | 目标 | 纯 FFN 活跃参数占比（总算力受稠密层 Amdahl 限制） | 无量纲比例 $k/E$ |
| $\mathrm{Speedup}_{\mathrm{FFN}}$ | 目标 | 相对同总参稠密 FFN 的理想计算加速比 | 倍率 $E/k$ |

> **30 秒代入验算**：① 4 专家 Top-2 路由概率 `[0.50, 0.30, 0.15, 0.05]` $\to$ 选中 0、1 号重归一得 `0.625` 与 `0.375`；② **Qwen3-Omni Thinker**（48L, $d=2048, E=128$, Top-8, $d_{\mathrm{ff}}=768$，`E06-14`）：单专家 `4.72 M`，总参 **`30.53 B`**、单步计算活跃参 **`3.35 B`**（FFN 加速 `16.0×`，整机活跃 `10.97%`）；③ **Qwen3.8-Omni-Flash** 采用 **`125B` 主干 / `~6.0B` 活跃（主干活跃比精确 `4.80%`）+ `51.2B` 外挂 Engram 查表内存参**：Engram 仅按 $O(1)$ 查表取值而不参与稠密矩阵乘，单步解码算力仍锚定 `~6.0B`（仅占总存储参 `176.2B` 的 **`3.41%`**）。

**Engram 外挂记忆如何查表？** 面对专有名词、历史事实等高频静态知识，Engram 直接取当前位置附近连续的局部 N-gram token 组合，经多组哈希函数映射为整数索引，以 $O(1)$ 复杂度查表取出静态记忆向量，再经轻量门控调制后加回主干残差流。由此把“查静态记忆”与“做深度推理”拆开，在不增加单步矩阵乘法开销的前提下扩充知识容量。

![图23 稠密与稀疏 MoE 全模态旗舰的总参/激活参柱图及静态显存对激活参权衡散点图](../figures/fig23_ch04_moe_active_params.png)

**三步读懂图 23**：① 左图 (a) 稠密模型 100% 激活，稀疏 MoE 仅激活 `5%～15%`；② 右图 (b) 稀疏 MoE 跃入右下甜点（大容量 + 低解码延迟）；③ 两项工程红线——Qwen3-Omni-Instruct 整包约 `35.3B`（BF16 裸权重约 `65.75 GiB`），80 GiB 单卡仅余 `14.25 GiB` 给 KV 与运行时；且高并发下至少唤醒一次的专家期望占比为 $1-(1-k/E)^B$（$E=128,k=8$ 时 $B=1$ 仅 `6.25%`，$B=64$ 飙至 **`98.4%`**），大批次仍需读取近全量专家权重。

<a name="sec-6-4-2"></a>

### 6.4.2 Qwen-Omni 四代演进：从稠密到 MoE + Gated DeltaNet + Engram

Qwen2.5 到 Qwen3 依次解开三道死结：① 用 2,000 万小时训出的原生 **AuT（~0.6B, 12.5 Hz）** 替代 Whisper（动态 `1–8 s` 窗，支持超 40 min 理解）；② 全 MoE Thinker（30.5B-A3.3B）+ Talker（3B-A0.3B）+ 5L MTP，同期开源音频细粒度描述专项变体 **`Qwen3-Omni-30B-A3B-Captioner`**（Apache-2.0）；③ 用零前瞻因果卷积 **Code2Wav（~200M）** 一步上采样 $1{,}920\times$ 直出 $24\ \mathrm{kHz}$ 波形，取代需等 `48` token（`960 ms`）的滑窗 DiT（因果声码器上采样链公式与延迟拆解回见[第 3 章 §3.5.4](03_neural-codecs-tokenizers.md#sec-3-5-4) 与 [`E03-16`](03_neural-codecs-tokenizers.md#e03-16)）。

| 维度 | Qwen2.5-Omni (`2503.20215`) | Qwen3-Omni (`2509.17765`) | Qwen3.5-Omni (`2604.15804`) | Qwen3.8-Omni-Flash (`2609.25611`) |
|---|---|---|---|---|
| **开放性与端点** | 7B Apache-2.0 / 3B NC | 开源（Apache-2.0，含 Captioner） | 闭源 API（公开报告） | 闭源 API：文本 `flash` / `2026-12-23` 语音 `flash-realtime` |
| **参数规模** | 7B 稠密（整包 ~11B） | 30.5B-A3.3B（整包 ~35.3B） | 混合 MoE，256K 上下文 | **`125B` 主干 / `~6B` 活跃（`4.80%`）+ `51.2B` Engram 查表** |
| **音视前端** | Whisper(25 Hz) + Qwen-ViT | AuT(12.5 Hz) + Qwen3-VL(543M) | AuT **6.25 Hz (160 ms)** | 通用 AuT + FOA 空间 AuT |
| **主干与声码** | 全 GQA · 40 ms $\to$ DiT | MoE · 80 ms 交错 $\to$ Code2Wav | 3:1 Gated DeltaNet + ARIA | **Gated DeltaNet + QSA** + 1M 窗口 |

<a name="sec-6-4-3"></a>

### 6.4.3 `[★★ 进阶选读]` Gated DeltaNet 定长磁力黑板与 ARIA

> **直觉锚点**：标准 Softmax 注意力像一本不停加纸的笔记本——聊满 1 小时、存满 256K token，显存就被几十 GiB 历史纸页撑爆。Gated DeltaNet 改用一块**尺寸永不变大的磁力黑板** $\mathbf{S}_t$：新消息到达时，先按地址标签读出黑板旧字、算出“新字 − 旧字”差额，再原地擦旧写新，显存从此与对话时长无关。

**第一步：一行结合律魔术**。去掉 Softmax 指数后，用矩阵乘法结合律换括号位置，即可把 $O(S)$ 历史列表压成定长矩阵：

$$
\begin{aligned}
\mathbf{o}_t
  &= \sum_{\tau \le t} \mathbf{v}_\tau (\mathbf{k}_\tau^\top \mathbf{q}_t) \\
  &= \left(\sum_{\tau \le t} \mathbf{v}_\tau \mathbf{k}_\tau^\top\right)\mathbf{q}_t
   = \mathbf{S}_t \mathbf{q}_t
\end{aligned} \tag{6-27}
$$

> **符号速译**：$\tau\in\{1,\dots,t\}$ 为当前步 $t$ 及之前的历史时间步索引；$\mathbf{q}_t, \mathbf{k}_\tau\in\mathbb{R}^{d_k}$ 为当前查询与第 $\tau$ 步历史键，$\mathbf{v}_\tau\in\mathbb{R}^{d_v}$ 为第 $\tau$ 步历史值；$\mathbf{o}_t\in\mathbb{R}^{d_v}$ 为第 $t$ 步线性注意力输出向量；先累加外积矩阵 $\mathbf{S}_t\in\mathbb{R}^{d_v\times d_k}$ 再右乘 $\mathbf{q}_t$，存储空间立刻锁定为常量 $O(d_v d_k)$。

**第二步：从直观 Delta 纠偏等价式到原论文矩阵式**。朴素累加 $\mathbf{S}_t=\mathbf{S}_{t-1}+\mathbf{v}_t\mathbf{k}_t^\top$ 只写不擦，反复写同一地址会把新旧值糊成串音。**Gated DeltaNet**（`arXiv:2412.06464`）引入全局淡化门 $\alpha_t$ 与定向擦写步长 $\beta_t$：

$$
\begin{aligned}
\mathbf{S}_t
  &= \underbrace{\alpha_t\mathbf{S}_{t-1}}_{\mathrm{global\ decay}}
   + \underbrace{\beta_t\big(\mathbf{v}_t - \alpha_t(\mathbf{S}_{t-1}\mathbf{k}_t)\big)
     \mathbf{k}_t^\top}_{\mathrm{delta\ overwrite\ along\ }\mathbf{k}_t} \\
  &= \mathbf{S}_{t-1}\!\Big(\alpha_t(\mathbf{I}-\beta_t\mathbf{k}_t\mathbf{k}_t^\top)\Big)
   + \beta_t\mathbf{v}_t\mathbf{k}_t^\top,
   \qquad \mathbf{o}_t = \mathbf{S}_t\mathbf{q}_t
\end{aligned} \tag{6-28}
$$

第一行即直觉“两步走”——前项 $\alpha_t\mathbf{S}_{t-1}$ **全局淡化旧黑板**，后项**沿地址键 $\mathbf{k}_t$ 读旧算差并原地覆写**；第二行则是展开等价的原论文矩阵形式：

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{S}_{t-1},\ \mathbf{S}_t$ | 状态 | 上一步与更新后的定长磁力黑板（记忆矩阵） | $\in\mathbb{R}^{d_v\times d_k}$，推理按 FP32 常驻固定显存 |
| $\mathbf{k}_t$ | 输入 | 写入槽位的地址标签（须经 $L_2$ 归一化） | 单位列向量 $\in\mathbb{R}^{d_k}$，$\Vert \mathbf{k}_t\Vert _2 = 1$ |
| $\mathbf{v}_t$ | 输入 | 准备写入该槽位的新内容向量 | 列向量 $\in\mathbb{R}^{d_v}$ |
| $\mathbf{q}_t,\ \mathbf{o}_t$ | 输入/目标 | 当前查询钥匙向量与黑板回读输出向量 | $\mathbf{q}_t\in\mathbb{R}^{d_k}$，$\mathbf{o}_t\in\mathbb{R}^{d_v}$ |
| $\alpha_t,\ \beta_t$ | 调控 | 全局留存门（遗忘旧背景）与定向擦写力度 | 标量 $\in[0, 1]$（由输入经门控网络动态生成） |
| $\mathbf{S}_{t-1}\mathbf{k}_t$ | 状态 | 按地址 $\mathbf{k}_t$ 从旧黑板读出的旧内容 | 列向量 $\in\mathbb{R}^{d_v}$ |
| $\mathbf{I}$ | 状态 | 单位矩阵（保住与 $\mathbf{k}_t$ 正交的其它槽位） | $\in\mathbb{R}^{d_k\times d_k}$ |

> **30 秒代入验算**：取 $2\times 2$ 磁力黑板 $\mathbf{S}_{t-1}=\begin{bmatrix}2 & -1 \\ 4 & 3\end{bmatrix}$——槽 1（$\mathbf{e}_1=[1,0]^\top$）存“北京”`[2, 4]`，槽 2（$\mathbf{e}_2=[0,1]^\top$）存“明天”`[-1, 3]`。现在把槽 1（$\mathbf{k}_t=[1,0]^\top$）改成“上海”$\mathbf{v}_t=[5, -2]^\top$，逐项算两档门控（对应 `E06-16`）：
>
> 1. **满幅覆写（$\alpha_t=1.0,\ \beta_t=1.0$）**：① 读旧 $\mathbf{S}_{t-1}\mathbf{k}_t=[2,4]^\top$；② 算差额 $[5-2,\ -2-4]^\top=[3,-6]^\top$；③ 外积 $\begin{bmatrix}3 & 0 \\ -6 & 0\end{bmatrix}$ 贴回槽 1 得 $\mathbf{S}_t=\begin{bmatrix}2+3 & -1+0 \\ 4-6 & 3+0\end{bmatrix}=\begin{bmatrix}5 & -1 \\ -2 & 3\end{bmatrix}$。槽 1 精确变成 **`[5, -2]`**，槽 2 保持 **`[-1, 3]`** 零串音；老式加性注意力不擦旧字，直接把两地糊成 `[2+5, 4-2] = [7, 2]`。
> 2. **温柔更新（$\alpha_t=0.9,\ \beta_t=0.5$）**：① 全局淡化 $0.9\mathbf{S}_{t-1}=\begin{bmatrix}1.8 & -0.9 \\ 3.6 & 2.7\end{bmatrix}$；② 读出淡化旧值 $0.9[2,4]^\top=[1.8,3.6]^\top$；③ 算差额 $[5-1.8,\ -2-3.6]^\top=[3.2,-5.6]^\top$；④ 乘 $\beta_t=0.5$ 得 $[1.6,-2.8]^\top$；⑤ 贴回槽 1 得 $[1.8+1.6,\ 3.6-2.8]^\top=\mathbf{[3.4,\ 0.8]^\top}$，槽 2 仅全局淡化为 $\mathbf{[-0.9,\ 2.7]^\top}$。

<details data-pdf-mode="open-compact">
<summary>推导证明：Delta 纠偏式与原论文矩阵式的分配律等价及正交键隔离（式 6-29）</summary>

按矩阵乘法分配律把式 (6-28) 后半形式展开，得到全局衰减、定向擦除与写入新值三项：

$$
\begin{aligned}
\mathbf{S}_t
  &= \underbrace{\alpha_t \mathbf{S}_{t-1}}_{\mathrm{global\ decay}}
   - \underbrace{\alpha_t \beta_t (\mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top}_{\mathrm{erase\ }\mathbf{k}_t}
   + \underbrace{\beta_t \mathbf{v}_t \mathbf{k}_t^\top}_{\mathrm{write\ new}}, \\
\mathbf{S}_t \mathbf{k}_t
  &= \alpha_t (\mathbf{S}_{t-1}\mathbf{k}_t)\!\left(1 - \beta_t \|\mathbf{k}_t\|_2^2\right)
   + \beta_t \|\mathbf{k}_t\|_2^2\,\mathbf{v}_t
\end{aligned} \tag{6-29}
$$

提取后两项公因式 $\beta_t(\cdot)\mathbf{k}_t^\top$ 回到式 (6-28) 的直觉纠偏式，两者最大元素误差为 $2.22\times 10^{-16}$。当 $\|\mathbf{k}_t\|_2=1$ 且 $\alpha_t=\beta_t=1$ 时旧值系数归零，在 `E06-16` 的 4 维算例（$\mathbf{v}_{\mathrm{old}}=[2,-1,3,0.5]^\top$）中，回读误差由加性注意力的 $\|\mathbf{v}_{\mathrm{old}}\|_2=\sqrt{14.25}\approx$ `3.7749` 压至 $1.11\times 10^{-16}$；对任意正交旧键 $\mathbf{k}_t^\top\mathbf{k}_\perp=0$，后两项右乘 $\mathbf{k}_\perp$ 为零，故 $\mathbf{S}_t\mathbf{k}_\perp=\alpha_t\mathbf{S}_{t-1}\mathbf{k}_\perp$，零串音。

</details>

**几何正交槽容量失效边界：为什么 Qwen3.5-Omni 必须采用 3:1 混合骨干？** 在 $d_k$ 维空间里，两两正交的单位槽最多只有 $d_k$ 个。拿上面 $2\times 2$ 黑板测试斜向键 $\mathbf{k}'=[0.6,0.8]^\top$（与槽 1 内积 `0.6 != 0`）：覆写槽 1 前回读 $\mathbf{k}'$ 得 `[0.4, 4.8]`，覆写槽 1 后被连带刮花成 `[2.2, 1.2]`（误差 `[1.8, -3.6]`）。超长对话话题数超过 $d_k$ 必然发生斜向碰撞，因此 **Qwen3.5-Omni** 与 **ZONOS3** 都采用混合骨干——每 4 层排 **3 层 Gated DeltaNet + 1 层全 Softmax GQA**，用 75% 线性层锁显存，用 25% 全注意力层周期性执行大海捞针精确检索。

![图 6-SVG-2 Gated DeltaNet 定长磁力黑板原地覆写与 3:1 混合骨干层叠图](../figures/svg/svg_ch06_gated_deltanet.svg)

**三问读懂上面的矢量原理图**：

1. **左面板 `(a)` 在看什么？** 底部三层青色 Gated DeltaNet 维持 $O(1)$ 恒定状态，顶层紫色虚框第 4 层保留全 GQA 的 $O(T)$ 精确 KV，按 `3:1` 堆叠。
2. **右面板 `(b)` 的①→②→③如何对应手算？** ① 旧黑板两列为 `[2,4]` 与 `[-1,3]`；② 沿 `k_t=[1,0]^T` 读旧并算差额 `[3,-6]`；③ 绿色新黑板精确将槽 1 改为 `[5,-2]` 且槽 2 零串音。
3. **底部红色警示框证明了什么？** 对照了加性线性注意力糊成 `[7,2]` 的串音病灶，并点明超 $d_k$ 正交槽容量后须靠 25% 全 GQA 保障精确召回。

3:1 混合骨干的总状态显存预算精确写为：

$$
\begin{aligned}
M_{\mathrm{KV}}^{\mathrm{hyb}}(S)
  &= \frac{1}{4} \cdot 2 L B H_{\mathrm{kv}} S d_h b \\
  &\quad + \frac{3}{4} \cdot L B H_{\mathrm{lin}} d_v d_k b_{\mathrm{state}}
\end{aligned} \tag{6-30}
$$

> **符号速译**：前项为 $1/4$ 全注意力层（BF16, $b=2\ \mathrm{B}$）随序列 $S$ 增长的 KV 缓存；后项为 $3/4$ 线性层（FP32, $b_{\mathrm{state}}=4\ \mathrm{B}$，头数 $H_{\mathrm{lin}}$）锁死的常量状态显存。

> **30 秒代入验算**：48 层模型（$H_{\mathrm{kv}}=4, d_h=128$, BF16; 36 层线性态 $H_{\mathrm{lin}}=16, d_k=d_v=128$, FP32，`E06-16`）中，单层 GQA 耗 `2 KiB/tok`，单层 DeltaNet 恒占 `1.00 MiB`，盈亏平衡点在 $S^*=\mathbf{512\ \mathrm{tokens}}$（约 $32\ \mathrm{s}$）；在 `256k` 上下文下，全 GQA 占 **`24.00 GiB`**，3:1 混合仅占 `6.00 + 0.0352 =` **`6.0352 GiB`**，直省 **`74.85%`**。

紧贴对照机制拓扑图 152 与生产级 8 路并发长对话显存图 22：

![图152 3:1 Gated DeltaNet 与全注意力混合骨干拓扑及定长状态覆写递推机理](../figures/fig152_concept_hybrid_deltanet_kv_budget.png)

**三步读懂图 152**：① 左图 (a) 标明“3 绿线性 + 1 蓝全注意力”重复块分工；② 右图 (b) 对应式 (6-28)～(6-29)，上卡展示 $\mathbf{S}_{t-1}\to\mathbf{S}_t$ 原地纠偏，下卡对照标准注意力 $O(T)$ 追加膨胀；③ 若预留 `24 GiB` 给状态缓存，256k 下全 GQA 仅跑 1 路，3:1 混合可跑 $\lfloor 24/6.0352\rfloor=3$ 路。

![图22 8 路并发长对话下 MHA、双路全注意力 GQA、Moshi 4 分钟滑窗与 3:1 混合线性注意力的显存增长及 30 分钟构成分解](../figures/fig22_ch04_dual_kv_memory.png)

**三步读懂图 22**（$C=8$ 路并发、BF16）：① 左图 (a) 双路全 GQA 约 **24 分钟**冲穿 `24 GiB` 红线，绿色 `3:1 DeltaNet+GQA` 跑满 **60 分钟**仍在 `15 GiB` 以下；② 金色 Moshi 滑窗虽封顶 `11.72 GiB`，却丢弃 4 分钟前历史；③ 右图 (b) 30 分钟总显存从 **`29.33 GiB`** 骤降至 **`7.54 GiB`**。

**ARIA 自适应交错与空间听觉**：为克服固定 `1:2` 交错在数字密集段抢跑、在慢语速段末尾堆积，[Qwen3.5-Omni 的 ARIA](https://arxiv.org/html/2604.15804v1#S2.SS4) 维持前缀音文比不超全局总比：

$$
\begin{aligned}
\frac{N_{\mathrm{sp}}(\mathrm{prefix}) + 1}{N_{\mathrm{txt}}(\mathrm{prefix})}
  \le \frac{N_{\mathrm{sp}}^{\mathrm{total}}}{N_{\mathrm{txt}}^{\mathrm{total}}}
  = R_{\mathrm{global}}
\end{aligned} \tag{6-31}
$$

> **符号速译**：$N_{\mathrm{sp}}(\mathrm{prefix}), N_{\mathrm{txt}}(\mathrm{prefix})$ 为当前已发语音帧与文本数，$R_{\mathrm{global}}$ 为样本全局音文比。3 字 4 帧（$R=4/3$）按整数判据 $3(N_{\mathrm{sp}}+1)\le 4N_{\mathrm{txt}}$ 逐步产出 `T1→A1→T2→A2→T3→A3→A4`；在 `E06-17` 中数字流超调归 `0.0`，慢速尾帧从 `47` 降至 `5`。此外，[Qwen3.8-Omni-Flash](https://arxiv.org/html/2609.25611v1#S2.SS1) 配独立 **Spatial AuT** 读取一阶全景声（FOA）STFT 实虚部保留声源方向相位（见[第 18 章 `E18-08`](18_spatial-array-enhancement-bridge.md#e18-08)）。

<a name="sec-6-4-4"></a>

### 6.4.4 `[★★ 进阶选读]` MiMo-Audio：4 倍块编码与涌现式音频 ICL

小米 **MiMo-Audio**（`arXiv:2512.23808`，Apache-2.0）用 6 层 Patch Encoder（$P=4$）将 $25\ \mathrm{Hz}\times 8$ 层 RVQ（$200\ \mathrm{tok/s}$；Tokenizer 训练为 20 层 `[1024,1024,128×18]`，7B 接入前 8 层）压成 **$6.25\ \mathrm{Hz}$**（$160\ \mathrm{ms}$/块）对齐文本密度，二次注意力相对全展平直降 **`1,024×`**（`E06-05`），再靠超 1 亿小时预训练逼出音频 ICL（后续已演进出 `MiMo-V2-Omni / V2.5`）：

<details data-pdf-mode="open-compact">
<summary>推导证明：MiMo-Audio 块编码与块解码两级分解（式 6-32）</summary>

$$
\begin{aligned}
\mathbf{u}_m
  &= \mathbf{W}_{\mathrm{up}}\,\operatorname{Pool}\!\Big(
     \mathrm{PatchEnc}_{6\mathrm{L}}\!\big(\{\mathbf{E}_q(c_{4m+p,\,q})\}\big)
     \Big) \in \mathbb{R}^{d_{\mathrm{llm}}}, \\
P\!\left(\mathbf{C}_m \;\middle|\; \mathbf{h}_m\right)
  &= \prod_{p=0}^{3}\prod_{q=1}^{8}
     P_{\mathrm{PatchDec}}\!\left(c_{4m+p,\,q} \;\middle|\;
     \mathbf{h}_m,\, \mathbf{C}_{m,\mathrm{causal}}\right)
\end{aligned} \tag{6-32}
$$

其中 $\mathbf{u}_m$ 为第 $m$ 块输入向量（聚合连续 $4$ 帧共 $32$ 码元），后端 16 层 Patch Decoder 在块内因果还原全部 32 码元。

</details>

<a name="sec-6-4-5"></a>

### 6.4.5 2026-12 开源全模态主力图谱

下表按“端侧紧凑 / 实时双工 / 稀疏云端 MoE”列出截至 `2026-12-25` 的主力开源模型（含开源 Apache-2.0 的 **`Sophon-Realtime v2`** 与 `2026-12-22` 发布的 **`ZONOS3-Small`**；完整 268 仓筛选见 `ecosystem.html`）：

| 开源旗舰模型（路线） | 许可 | 总参 / 活跃参 | 核心架构特色 | 输出模态 |
|---|---|---|---|---|
| **Gemma 4**（端侧） | Apache-2.0 | `E2B / E4B / 12B` | 弹性编码（音频 $\le 30\ \mathrm{s}$）；`26B-A4B / 31B` 无音频 | 文本 |
| **MiniCPM-o 4.5**（端侧双工） | Apache-2.0 | 9B 稠密 | **SigLIP 2 + Whisper-medium + Qwen3-8B + CosyVoice2**，主动全双工 | 文 + 流式语音 |
| **Phi-4-Multimodal**（端侧） | MIT | 约 5.6B（128K） | 冻结主干 + 多模态 LoRA + 12.5 Hz 音频前端 | 文本 |
| **LFM3-Omni-2B**（端侧） | LFM Open（限营收） | 2B | 门控短卷积 + GQA 混合架构配自研 Codec | 文 + 语音 |
| **Sophon-Realtime v2**（开源实时） | **Apache-2.0** | 27B 统一 + 2B 语音头 | 同套 27B 权重管轮次/思考/答句（`2612.12517`），未算完暂缓开口 | 文 + 实时语音 |
| **Zyphra ZONOS3-Small**（`2026-12-22`） | **Apache-2.0** | **61B / 3.9B 激活** | 48L **Gated DeltaNet + Global Attn** + 44.1 kHz ZAC 1，统一 TTS+ASR+Omni（另有 `800M/100M` `Mini`） | 文 + 语音 + 工具 |
| **Qwen3-Omni-30B-A3B**（通用主力） | Apache-2.0 | 30.5B / 3.3B 激活 | Thinker–Talker MoE + 5L MTP + Code2Wav（含 `Captioner`） | 文 + 流式语音 |
| **Ming-3.0-audio-flash / 2.0**（云 MoE） | MIT / CC BY | 126B / 100B-A6.1B | 跨模态双平衡稀疏 MoE，统一音频、音乐与图像 | 文 + 音/乐 + 图 |
| **LongCat-Flash-Omni**（云 MoE） | MIT | 560B / 27B 激活 | 零算力专家与捷径 MoE，降低跨节点通信延迟 | 文 + 流式语音 |

> **避坑注（为何 Meta Llama 4 不在开源音频主表）**：Meta Llama 4（109B/400B-A17B）开源权重仅含早融合图文、**不含原生音频**；静态 2D 视觉难直迁语音受制于 1D 因果时钟、语义韵律缠绕与全双工打断博弈。截至 `2026-12-25` 无 Llama 5 音频，Meta 实时语音已切至 **Muse** 品牌（§6.5）。早期过渡原型（`mini-omni2 / Baichuan-Omni-1.5 / M2-Omni / OpenOmni / Ola / VITA-1.5`）及纯理解模型 `MiDashengLM`（第 7 章）归档于 `ecosystem.html`。

<a name="sec-6-4-6"></a>

### 6.4.6 失效边界

> **失效边界**：稀疏 MoE 单卡全量 BF16 驻留仍须容纳完整权重，高并发（$B\ge 64$）下路由并集几乎触发全量专家搬运；MiMo-Audio 的 $P=4$ 块编码在 $25\ \mathrm{Hz}$ 下固有 `160 ms` 攒块底限，不满足 `<100 ms` 极速交互。

---

<a name="sec-6-5"></a>

## 6.5 闭源商业全模态前沿（2026-12-25 快照）与选型边界

<a name="sec-6-5-1"></a>

### 6.5.1 两条架构规律与 2026-12-25 现役商业接口快照

跨越厂商生命周期，新一代实时音视频 API 呈现两条稳定规律：① **前台快声与后台异步任务解耦**（把“首声开口时间”与“复杂结论交付时间”拆开度量）；② **计费转向 95% 隐式高缓存与按秒双表包干**，配合主动视听全双工。下表列出截至 **`2026-12-25`** 在役的商业接口（三轨成本与停服清单见第 10 章及 `ecosystem.html`）：

| 商业体系 / 现役主力（2026-12-25） | 核心范型与交互形态 | 公开计费与关键架构口径 |
|---|---|---|
| **Google `gemini-live-1` & `gemini-live-duplex-1`**（`2026-12-16`） | Live Interactions `v1beta`（WebRTC/WS）；前者生产默认，后者原生真全双工音视频 | `gemini-live-1` 带 **95% 隐式缓存**（`1 FPS` 视频 `` `$0.015/min` ``，70+ 语种 / 2,000+ 音色）；`duplex-1` 按秒双表：音频 `` `$0.09/min` ``、音视频 `` `$0.105/min` ``、待机 `` `$0.02/min` `` + 后台思考 token |
| **OpenAI `gpt-live-1.2`**（`2026-12-18`）& `gpt-realtime-2.1` | `gpt-live-1.2` 新增**原生全双工实时视频与屏幕共享** + 异步后端委派 | 按秒计费：纯音频 `` `$0.05/min` ``、音视频 `` `$0.07/min` ``、待机 `` `$0.02/min` ``；注：`gpt-live-1.2 Quip` 仅限 ChatGPT 免费消费端，无开发者 API |
| **Meta `Muse Realtime Voice`**（`2026-12-17`） | 品牌由 Llama 切至 Muse；首款开发者原生 S2S 实时 API | 前台流畅对话 + 异步后台任务委派，定价 `` `$0.02/min` `` |
| **Alibaba `Qwen3.8-Omni-Flash` / `Realtime`**（`2026-12-23`） | `125B-A6B + 51.2B Engram`，Gated DeltaNet + QSA，1M 窗口 | 明确区分非实时文本输出 `qwen3.8-omni-flash` 与 `2026-12-23` 开放的实时语音流 `qwen3.8-omni-flash-realtime`（配 [Qwen-Live-Harness](https://github.com/QwenLM/Qwen-Live-Harness)） |
| **Amazon `Nova 2.5 Sonic`** | 事件驱动双向 S2S（256K） | 异步工具调用 + 数字与地址防幻觉 |
| **xAI `Grok Voice 3.0`** | 双向 WebSocket 语音智能体（20+ 语种） | 现役 `3.0` 按 `` `$0.08/min` `` + 文本注入 `` `$0.004/条` ``；已弃用早期 `grok-voice-think-fast-1.0` |
| **Mistral `Voxtral 3.1` 栈**（`2026-12-21`） | 企业实时语音四件套（替代 10 月 Voxtral 3） | `Realtime 3.1`（`<500 ms` + EOT，`` `$0.008/min` ``）+ `Mini TTS 3.1`（`` `$13/1M` `` 字符）+ `Transcribe / Small 3.1` |
| **ByteDance `SeedRealtime`** | 原生音视频全双工、主动发言 | **仅落地 C 端豆包 App**，截至 `2026-12-25` 无火山引擎公开开发者 API |

两家高频被问及厂商的明确边界（截至 `2026-12-25`）：

- **Anthropic Claude**：12 月中旬大幅升级了消费端与 Claude Code “Talk to Claude” 双向语音模式（覆盖 50–60 语种），但截至 `2026-12-25` 公共 Messages API **仍无原生音频输入/输出端点**，消费端底层仍为级联方案。
- **DeepSeek**：11 月上线了官方独立 ASR/TTS 工具 API，但截至 `2026-12-25` **尚无原生 DeepSeek-Omni 多模态基座**。
- **已退市与非公开对照**：永久停服的 Hume EVI、历史预览版 Gemini 2.0/2.5/3.1 Preview 及无公开音频 API 的 Apple AFM 不列入现役主表，完整生命周期档案归档于 `ecosystem.html`。

下面通过单源生态切片自动同步截至 `2026-12-25` 的音视频前沿代表榜单（保证 PDF 与 Web 静态自洽）：

<!-- ECOSYSTEM_SLICE: ch06 max=5 -->

读图 24 前先锚定四项基准（完整定义见第 15 章）：`MMAU` 测通用听觉推理，`VoiceBench` 测口语交互鲁棒性，`WorldSense` 测真实视听联合问答，`Daily-Omni` 测音视频精细时序同步。

![图24 2026-12 开源与闭源全模态旗舰在音频理解交互及音视频同步基准上的双面板前沿格局](../figures/fig24_ch04_omni_model_landscape.png)

**三步读懂图 24**（两面板均 **`↗ 右上更优`**）：① 左图 (a) 开源 **`Qwen3-Omni-30B-Think`** 在 `VoiceBench` 达 `88.8` 逼近闭源前沿，且在 `MMAU` 直觉听觉题上体现 `Instruct (77.5%) → Think (75.4%)` 过度思考权衡；② 右图 (b) 端侧 9B `MiniCPM-o 4.5` 在 Daily-Omni 突破 `80%`，但精细音视频同步仍由闭源顶配领跑；③ 纯语音对话可优先自托管开源权重（Qwen3-Omni / MiniCPM-o 4.5 / ZONOS3-Small），复杂实时音视频时空推理仍优先评估前沿云端 API。

<a name="sec-6-5-2"></a>

### 6.5.2 工程选型可行域判定

工程拍板应先用硬约束可行域做交集过滤（`E06-18`）：

$$
\begin{aligned}
\mathcal{F}(\mathrm{req}) = \Big\{ m \in \mathcal{M} \;\Big|\;
  &V(m) \le V_{\max} \;\wedge\; L_{\mathrm{TTFA}}(m) \le L_{\max} \\
  &\wedge\; H_{\mathrm{aud}}(m) \ge H_{\min}
   \;\wedge\; \mathrm{Lic}(m) \models \mathcal{C}_{\mathrm{biz}} \Big\}
\end{aligned} \tag{6-33}
$$

> **符号速译**：$\mathcal{M}$ 为候选池；$V(m), L_{\mathrm{TTFA}}(m), H_{\mathrm{aud}}(m)$ 为实测显存（GiB）、首音延迟（ms）与最长连续音频时长（h）；$\mathrm{Lic}(m)\models\mathcal{C}_{\mathrm{biz}}$ 表示四层许可满足商用合规（见 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)）。

| 工程场景画像 | 核心硬约束 | 推荐路线与代表模型 | 选型陷阱提醒 |
|---|---|---|---|
| **端侧离线全模态** | 内存 $\le 12\ \mathrm{GiB}$、商用开源、语音输出 | **MiniCPM-o 4.5**（Apache-2.0, 9B） | 避开仅科研许可的 Qwen2.5-Omni-3B |
| **私有化低延迟客服** | 80 GiB 卡、TTFA $\le 250\ \mathrm{ms}$、商用开源 | **Qwen3-Omni-30B-A3B** / **ZONOS3-Small** | Qwen3 整包 BF16 裸权重约 `65.75 GiB`，余 `14.25 GiB` 给 KV |
| **超长会议/视频（>2h）** | 连续音频 $\ge 10\ \mathrm{h}$、256K–1M | **Qwen3.5 / 3.8-Omni API** / **gemini-live-1** | 闭源 API 需核算缓存命中率与数据出域 |
| **端侧短句听觉转写** | 显存 $\le 8\ \mathrm{GiB}$、音频 $\le 30\ \mathrm{s}$、仅文本 | **Gemma 4 E2B/E4B**、**Phi-4-MM** | Gemma 4 音频上限 30 s；26B/31B 与 Llama 4 无音频 |

<a name="sec-6-5-3"></a>

### 6.5.3 失效边界

> **失效边界**：闭源全模态 API 虽省去多卡运维，但在数据不可出域、定制多麦阵列前端（第 18 章）或规避供应商突然停服风险（如 Hume AI 永久关停 EVI 服务的教训）时，须保留开源自托管备份路径。

<a id="omni-mini-5"></a>

> **前置与阅读指引**：**Omni-Mini 零 GPU 贯通站 5 / 9（Day 7 · 多流合脑）**——承接[第 5 章站 4](05_tts-speech-generation.md#omni-mini-4)，在 `codes/chapters/ch04/student/stubs.py` 补全 `todo_e04_02_delay_grid_and_causality` 与 `todo_e04_10_tmrope_3d_rotate`，运行 `python3 -m codes.chapters.ch04.chapter04_experiments --exercise E06-02` 与 `--mode student --check-student` 验真，完成后前往[第 9 章站 6](09_full-duplex-dialogue.md#omni-mini-6)。

---

<a name="sec-6-6"></a>

## 6.6 失效边界总表与 18 道零 GPU 练习（E06-01 ～ E06-18）

<a name="sec-6-6-1"></a>

### 6.6.1 全章核心机制失效边界速查

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代手段 |
|---|---|---|---|
| **线性延迟模式 $\Delta_q=q-1$** | 中小深度多码本（$Q \le 4$） | $Q \ge 16$ 且 $f_r=12.5\ \mathrm{Hz}$ 时首帧延迟 $\ge 1.28\ \mathrm{s}$ | 改用深度子网络（RQ / 5L MTP） |
| **统一词表单流交错** | 充足文本回放 + 稳定归一化 | 音频帧率远超文本且无 QK-Norm/z-loss 时诱发语音税 | 分离并行头或双脑解耦 |
| **Thinker–Talker 与 TMRoPE** | 配截断回写的实时音视频交互 | Thinker 不知 Talker 截断位形成反馈盲区；40 ms 漏瞬态 | 打断回写（第 9～10 章）或加密时钟 |
| **MoE 与 3:1 Gated DeltaNet** | 低并发交互或 256k+ 长上下文 | 全量权重仍须驻留；$B\ge 64$ 读取饱和；超 $d_k$ 必碰撞 | 保留 1/4 全 GQA + 异构量化（第 14 章） |
| **固定比例交错（1:2）** | 语速均匀的朗读语料 | 数字密集段语音抢跑，慢速段末尾长尾堆积 | 切换为 ARIA 自适应前缀交错 |

<a name="sec-6-6-2"></a>

### 6.6.2 零 GPU 练习（主干 5 道必做 + 13 道进阶折叠）

全部 18 道练习的确定性纯 NumPy 实现位于 [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py)（底层核：`delay_pattern.py`、`rope_tmrope.py`、`attention_kv_cache.py`）：

```bash
.venv/bin/python -m codes.chapters.ch04.chapter04_experiments
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --check
```

以下先列出 **5 道核心必做题**（`E06-01`、`E06-08`、`E06-11`、`E06-14`、`E06-16`），其余 13 道进阶练习收于下方折叠抽屉中。

<a id="e06-01"></a>

#### E06-01：四种多流自回归步数、注意力开销与首帧延迟对比

**题目** `[纯手算 + 核验]`：给定 $D = 8\ \mathrm{s}$、$f_r = 12.5\ \mathrm{Hz}$（$T_a = 100$ 帧）、$Q = 8$ 码本。依据式 (6-3)、(6-5) 与 (6-10)，计算展平、并行、MusicGen 线性延迟（$\Delta_q = q-1$）与 RQ-Transformer（$\Delta_{\mathrm{ac}} = 1$）的：① 全局步数 $S$；② 因果注意力对数及线性延迟占比；③ 首帧完整延迟。

<details>
<summary>提示</summary>

单帧 $80\ \mathrm{ms}$；含对角线因果对数为 $S(S+1)/2$；线性延迟首帧需等 $(1+\Delta_Q)=8$ 帧而非 $7$ 帧。

</details>

<details>
<summary>关键一步</summary>

展平 $800$ 步；并行与 RQ 主干 $100$ 步；线性延迟 $107$ 步。

</details>

<details>
<summary>最终答案</summary>

因果注意力对数：展平 `320,400` 对，线性延迟 `5,778` 对，占比 `0.018034`（约 `1.80%`）。首帧完整延迟：展平与并行 `80.0 ms`，线性延迟 `640.0 ms`，RQ-Transformer `160.0 ms`。CLI 中 `worked_example` 对应本题。

</details>

<a id="e06-08"></a>

#### E06-08：统一词表 Softmax 配分竞争与跨模态梯度泄漏

**题目** `[纯手算 + 核验]`：设文本 logits `[2.5, 1.0, 0.2, -0.5]`（真值第 0 项），音频 logits `[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]`。依据式 (6-16) 对比分离并行头与统一词表头在 ① 零漂移、② 音频整体上漂 `+2.0` 下的文本损失与音频概率泄漏。

<details>
<summary>提示</summary>

音频上漂 `+2.0` 时把 $Z_A$ 乘 $e^2 \approx 7.3891$，额外损失精确等于 $-\ln(1 - P_{\mathrm{leak}}^{\mathrm{aud}})$。

</details>

<details>
<summary>关键一步</summary>

$Z_T \approx 16.728709$，分离头损失恒为 `0.317126 nats`（漂移差值 `0.0`）。

</details>

<details>
<summary>最终答案</summary>

无漂移时音频泄漏 `36.62%`（`0.366236`），统一头损失 `0.773205 nats`；音频上漂 `+2.0` 后泄漏升至 `81.02%`（`0.810245`），文本损失暴涨至 `1.979147 nats`（分离头的 `6.24×`）。CLI 中 `worked_example` 对应本题。

</details>

<a id="e06-11"></a>

#### E06-11：40 ms 物理时钟 2 秒音视频交错分块的对齐验证

**题目** `[纯手算 + 核验]`：$4.0\ \mathrm{s}$ 音视频含 $25\ \mathrm{Hz}$ 音频与 $2\ \mathrm{fps}$、$16\times 16$ 视频，按 $2.0\ \mathrm{s}$ 块先视频后音频排布，TMRoPE 刻度 `40.0 ms`。依据式 (6-21) 求：① 总块数与音视频 token 数；② $t_{\mathrm{c}}=1.0\ \mathrm{s}$ 处的 TMRoPE 刻度与 1D 鸿沟；③ 全段最大 1D 鸿沟与最大 TMRoPE 错位。

<details>
<summary>提示</summary>

每 $2\ \mathrm{s}$ 块含 `1,024` 视频 token 与 `50` 音频 token；$t_{\mathrm{c}}=1.0\ \mathrm{s}$ 视频首索引 `512`，音频排在 `1024+25`。

</details>

<details>
<summary>关键一步</summary>

共 2 块、`100` 音频 token 与 `2,048` 视频 token。

</details>

<details>
<summary>最终答案</summary>

$t_{\mathrm{c}}=1.0\ \mathrm{s}$ 处刻度 $p_t=25$，1D 鸿沟 `537` token；块首峰值 1D 鸿沟 `1,024` token，TMRoPE 最大错位严格为 `0`。

</details>

<a id="e06-14"></a>

#### E06-14：★ 计算活跃参 vs 查表内存参：Qwen3-Omni MoE 与 Qwen3.8-Omni-Flash 51.2B Engram 解耦账本

**题目** `[纯手算 + 核验]`：依据式 (6-26) 与 §6.4.1–§6.4.2 完成三项核算：① 核算 Qwen3-Omni Thinker（48L, $d=2048, E=128$, Top-8, SwiGLU $d_{\mathrm{ff}}=768, H_q=32, H_{\mathrm{kv}}=4, d_h=128$, 非绑定词表 $V=151{,}936$）的总参、计算活跃参与 FFN 加速比；② 对比五款旗舰全模态 MoE 的主干活跃比；③ 拆解 **Qwen3.8-Omni-Flash**（`125B` 主干 / `~6.0B` 计算活跃参 + **`51.2B` 外挂 Engram 查表内存参**）的 BF16 静态显存（GiB）与“计算活跃参占总存储参比例”。

<details>
<summary>提示</summary>

SwiGLU 单专家含三矩阵（$3 d d_{\mathrm{ff}}$），非绑定词表为 $2Vd$；$1\ \mathrm{GiB}=2^{30}\ \mathrm{B}$，BF16 每参 $2\ \mathrm{B}$；Engram 按 $O(1)$ 查表取值，不参与稠密矩阵乘。

</details>

<details>
<summary>关键一步</summary>

Qwen3-Omni 单专家 `4.719 M`，总参 **`30.53 B`**、计算活跃参 **`3.35 B`**，FFN 加速比 $E/k = \mathbf{16.0\times}$。

</details>

<details>
<summary>最终答案</summary>

- **五款旗舰主干活跃比（兼容 CLI 口径）**：Qwen3-Omni Thinker `10.82%`（公式精算 `10.97%`）、Talker `10.00%`、Ming-Flash-Omni-2.0 `6.10%`、**Qwen3.8-Omni-Flash `4.80%`**（`6.0/125.0`）、LongCat-Flash-Omni `4.82%`。
- **Qwen3.8-Omni-Flash 51.2B Engram 解耦账本**：含外挂总存储参 `176.2 B`；BF16 下主干占 `232.83 GiB`、Engram 查表占 `95.37 GiB`（合计 `328.20 GiB`）；单步解码仅对 `~6.0 B` 活跃参做矩阵乘（占总存储参仅 **`3.41%`**），靠 $O(1)$ 查表在不增加计算 FLOPs 下大幅扩充知识容量。

</details>

<a id="e06-16"></a>

#### E06-16：★ Gated DeltaNet 单步擦写恒等式与 256k 混合显存削减

**题目** `[手算 + 代码核验]`：依据式 (6-28)～(6-30) 核验：① $\alpha_t=0.9, \beta_t=0.7$ 下两式等价误差；② 单位键 $\mathbf{k}=[0.6,0.8,0,0]^\top$ 先写 $\mathbf{v}_{\mathrm{old}}=[2,-1,3,0.5]^\top$ 再覆写 $\mathbf{v}_{\mathrm{new}}=[-0.5,4,1,-2]^\top$（$\alpha_t=\beta_t=1$），对比加性注意力与 DeltaNet 误差；③ 48 层模型（$H_{\mathrm{kv}}=4, d_h=128$, BF16）在 256k 上下文下，3:1 混合（12 层 GQA + 36 层 FP32 线性态，$H_{\mathrm{lin}}=16, d_k=d_v=128$）显存节省率。

<details>
<summary>提示</summary>

加性线性注意力残留误差精确等于 $\|\mathbf{v}_{\mathrm{old}}\|_2$；36 层 FP32 线性态总占 `36.00 MiB ≈ 0.0352 GiB`。

</details>

<details>
<summary>关键一步</summary>

展开恒等式最大误差 $2.22\times 10^{-16}$；全 48 层 GQA 在 256k 下占 `24.0000 GiB`。

</details>

<details>
<summary>最终答案</summary>

加性注意力回读误差 `3.774917`，Gated DeltaNet 误差 $1.11\times 10^{-16}$；3:1 混合合计 **`6.0352 GiB`**，节省 **`74.85%`**。

</details>

<details>
<summary>拓展练习：其余 13 道零 GPU 进阶练习（E06-02～E06-07、E06-09～E06-10、E06-12～E06-13、E06-15、E06-17～E06-18）</summary>

<a id="e06-02"></a>

#### E06-02：广义延迟偏移 $\Delta_q$ 的帧内因果验证与 Moshi 声学延迟对比

**题目** `[纯手算 + 核验]`：设 $Q = 8, f_r = 12.5\ \mathrm{Hz}$。① 依据式 (6-6) 核验 MusicGen $\Delta_q=q-1$ 与 Moshi $\boldsymbol{\Delta}=(0,\Delta_{\mathrm{ac}},\dots,\Delta_{\mathrm{ac}})$ 覆盖的帧内因果对数；② 计算 MusicGen 与 Moshi（$\Delta_{\mathrm{ac}}=1, 2$）的首帧延迟；③ 写出 $T_a=4, Q=4$ 线性延迟网格形状与零基 $s=3$（一基 $s=4$）各码本帧号。

<details>
<summary>提示</summary>

$Q=8$ 共 $\binom{8}{2}=28$ 对有序码本；零基 $s=3$ 对应一基第 4 步，由 $t=s-\Delta_q$ 得帧号。

</details>

<details>
<summary>关键一步</summary>

MusicGen 覆盖全部 28 对；Moshi 时间步仅覆盖语义层与 7 层声学层间的 7 对，余 21 对由 Depth 展开。

</details>

<details>
<summary>最终答案</summary>

首帧延迟：MusicGen `640.0 ms`，Moshi $\Delta_{\mathrm{ac}}=1$ 为 `160.0 ms`、$\Delta_{\mathrm{ac}}=2$ 为 `240.0 ms`；网格形状 `7×4`，零基 `s=3` 帧号 `(3, 2, 1, 0)`（一基 `(4, 3, 2, 1)`）。

</details>

<a id="e06-03"></a>

#### E06-03：并行条件独立假设的不可消除互信息下界

**题目** `[纯手算 + 核验]`：设 $P(0,0)=P(1,1)=0.45,\ P(0,1)=P(1,0)=0.05$。依据式 (6-4) 求：① 联合熵与精确耦合困惑度；② 并行头最小交叉熵与困惑度；③ 不可消除 KL 下界（比特）及困惑度膨胀倍率。

<details>
<summary>提示</summary>

两边缘均为 `(0.5, 0.5)`；比特数等于 nats 除以 $\ln 2 \approx 0.693147$。

</details>

<details>
<summary>关键一步</summary>

联合熵 `1.018230 nats`（`PPL=2.7683`）；并行最小交叉熵 `1.386294 nats`（`PPL=4.0000`）。

</details>

<details>
<summary>最终答案</summary>

不可消除 KL 等于互信息 `0.368064 nats`（`0.531004 bits`），困惑度膨胀 `1.4449×`。

</details>

<a id="e06-04"></a>

#### E06-04：RQ-Transformer 链式法则验证与深度独立权重膨胀

**题目** `[零 GPU 代码实验]`：① 运行微型时间–深度主干（$d_{\mathrm{temp}}=8, d_{\mathrm{dep}}=4, V_{\mathrm{txt}}=6, V_{\mathrm{aud}}=4, Q=4$，目标 `(1,0,3,2)`），验证式 (6-9) 链式分解误差；② 估算 6 层 $d=1024$（每层 $12 d^2$）Depth Transformer 共享与 8 路独立权重参数规模。

<details>
<summary>提示</summary>

独立权重将总参数与单帧搬运量同时放大 $8\times$。

</details>

<details>
<summary>关键一步</summary>

帧联合对数概率 `-6.825390`，链式分解误差严格为 `0.0`。

</details>

<details>
<summary>最终答案</summary>

单套 6 层参数 `75.50 M`；8 路独立权重膨胀至 `603.98 M`。

</details>

<a id="e06-05"></a>

#### E06-05：MiMo-Audio 块编码 $P=4$ 压缩率与二次注意力加速

**题目** `[纯手算 + 核验]`：$8.0\ \mathrm{s}$、$25\ \mathrm{Hz}$、$Q=8$ 音频输入块编码器（$P=4$，投影维 `24`，式 (6-32)）。求：① 输入速率、块帧率与单块时长；② 总块数、每块码元数与输出形状；③ 相对帧级与全展平二次注意力加速比。

<details>
<summary>提示</summary>

总帧数 `200`；二次加速比为 $P^2$ 与 $(PQ)^2$。

</details>

<details>
<summary>关键一步</summary>

输入 `200 tok/s`，聚合后降至 `6.25 Hz`（单块 `160.0 ms`）。

</details>

<details>
<summary>最终答案</summary>

共 `50` 块、每块 `32` 码元、形状 `50×24`；相对帧级加速 `16.0×`，相对全展平加速 `1,024.0×`。

</details>

<a id="e06-06"></a>

#### E06-06：GLM-4-Voice `13:26` 交错调度与 175 bps 起播缓冲

**题目** `[纯手算 + 核验]`：对 $12.5\ \mathrm{Hz}$、$V_a=16{,}384$ 单码本与 `13:26` 交错（26 文本 + 52 语音），依据式 (6-12)～(6-13) 求：① 单码比特数与码率；② 总长度；③ 第 10 个语音 token 全局步数及起播音频时长。

<details>
<summary>提示</summary>

$16{,}384=2^{14}$；首轮先吐 13 文本再吐语音。

</details>

<details>
<summary>关键一步</summary>

单码 `14 bits`，码率 `175.0 bps`，总长 `78` 步。

</details>

<details>
<summary>最终答案</summary>

第 10 个语音 token 在第 `23` 步，起播缓冲 `800.0 ms`（远小于整块 `2,080.0 ms`）。

</details>

<a id="e06-07"></a>

#### E06-07：Step-Audio `2:3` 双码本谐频对齐与总码率核算

**题目** `[纯手算 + 核验]`：依据式 (6-14) 核算语言学流（$V=1{,}024$）与语义流（$25\ \mathrm{Hz}, V=4{,}096$）的：① $50/3\ \mathrm{Hz}$ 周期与错位；② 标称 `16.7 Hz` 合并速率；③ 精确与标称总码率。

<details>
<summary>提示</summary>

$1{,}024=2^{10}$，$4{,}096=2^{12}$。

</details>

<details>
<summary>关键一步</summary>

两流块周期均为 `120.0 ms`，错位 `0.0 ms`。

</details>

<details>
<summary>最终答案</summary>

合并速率 `41.7 tok/s`；总码率精确 `466.67 bps`，标称 `467.0 bps`。

</details>

<a id="e06-09"></a>

#### E06-09：Thinker–Talker 连续隐状态桥接对比硬文本瓶颈

**题目** `[纯手算 + 核验]`：共享 $\mathbf{e}_{\mathrm{txt}}=[1.0, 0.5, -0.5, 0.2]^\top$，Thinker 隐态 $[0.8, 0.6, 0.4, 0.2]^\top$ 与 $[-0.8, -0.6, 0.4, 0.2]^\top$。按式 (6-18) 线性桥接求原始间距及 $\alpha=0,\ 0.5$ 的条件向量间距。

<details>
<summary>提示</summary>

做差消去相同文本嵌入，余 $\alpha\|\mathbf{h}_1-\mathbf{h}_2\|_2$。

</details>

<details>
<summary>关键一步</summary>

原始 Thinker 间距 `2.0`。

</details>

<details>
<summary>最终答案</summary>

$\alpha=0$ 间距塌缩为 `0.0`；$\alpha=0.5$ 保留精确间距 `1.0`。

</details>

<a id="e06-10"></a>

#### E06-10：3D TMRoPE `[16, 24, 24]` 正交性、一维退化与三维平移不变性

**题目** `[零 GPU 代码实验]`：对 $d_h=128$ 向量施加式 (6-20)～(6-22) 三维旋转，验证：① `(37,37,37)` 与 1D RoPE(37) 误差；② 范数误差；③ `(10,2,3)` 与 `(25,5,1)` 同平移 `(+15,+4,+7)` 内积误差。

<details>
<summary>提示</summary>

`[16,24,24]` 为 64 对正交 2D 旋转（128 维）。

</details>

<details>
<summary>关键一步</summary>

一维退化与范数误差严格为 `0.0`。

</details>

<details>
<summary>最终答案</summary>

同步平移后双精度内积偏差仅 `7.11e-15`。

</details>

<a id="e06-12"></a>

#### E06-12：双系统 Thinker + Talker + 流式编码器显存账本

**题目** `[纯手算 + 核验]`：单路 BF16，Thinker（48L, $H_{\mathrm{kv}}=4, d_h=128, 16\ \mathrm{tok/s}$）、Talker（24L, $H_{\mathrm{kv}}=4, d_h=128, 8\ \mathrm{tok/s}$）与 AuT（32L, $H_{\mathrm{kv}}=16, d_h=80, 8\ \mathrm{s}$ 滑窗）。依据式 (6-23) 求 `1 / 10 / 60 min` 总 KV 及 60 分钟占比。

<details>
<summary>提示</summary>

单 token 字节 $2 L H_{\mathrm{kv}} d_h b$；编码器滑窗限死 100 帧（`15.62 MiB`）。

</details>

<details>
<summary>关键一步</summary>

`1 min` 为 `128.12 MiB`；`10 min` 为 `1,140.62 MiB`。

</details>

<details>
<summary>最终答案</summary>

`60 min` 共 `6.6071 GiB`（Thinker `79.82%`、Talker `19.95%`、编码器 `0.23%`）。

</details>

<a id="e06-13"></a>

#### E06-13：★ 稀疏 Top-$k$ MoE 路由器前向与负载均衡损失界限

**题目** `[纯手算 + 核验]`：在 $E=8, k=1, N=8$ 玩具 MoE 中，依据式 (6-24)～(6-25) 验证：① 均匀路由 $\mathcal{L}_{\mathrm{aux}}$；② 单专家塌缩上界；③ 局部重归一权重和守恒误差。

<details>
<summary>提示</summary>

区分硬计数 $f_e$ 与软概率 $P_e$。

</details>

<details>
<summary>关键一步</summary>

均匀派发为 `1.0`；前 4 专家微弱胜出反例可得 `0.408`。

</details>

<details>
<summary>最终答案</summary>

单专家塌缩极限趋于 `8.0`；权重和守恒误差严格为 `0.0`。

</details>

<a id="e06-15"></a>

#### E06-15：★ Code2Wav 严格因果上采样链对比滑窗 DiT 前瞻等待

**题目** `[纯手算 + 核验]`：① 承接[第 3 章 §3.5.4](03_neural-codecs-tokenizers.md#sec-3-5-4)，核算 Code2Wav 将 `12.5 Hz` 经 `[8,5,4,3]` 与 `[2,2]` 上采样的总倍率、采样率与起播延迟；② 对比滑窗 DiT（块长 24、后看 2 块、前看 1 块，50 Hz）感受野与首块等待。

<details>
<summary>提示</summary>

感受野为 4 块，起播等“当前 + 前看 = 2 块”。

</details>

<details>
<summary>关键一步</summary>

Code2Wav 总倍率 `1,920×`，输出 `24,000.0 Hz`，首帧 `80.0 ms` 即播。

</details>

<details>
<summary>最终答案</summary>

滑窗 DiT 感受野 4 块，首块等 `48` token（`960.0 ms`）。

</details>

<a id="e06-17"></a>

#### E06-17：★ ARIA 自适应交错对比固定 `1:2` 交错鲁棒性

**题目** `[纯手算 + 核验]`：在数字密集流（40 文本 / 50 语音，$R=1.25$）与慢速抒情流（20 文本 / 85 语音，$R=4.25$）下，对比式 (6-31) 的 ARIA 与固定 `1:2` 的最大超调与末尾语音长尾。

<details>
<summary>提示</summary>

ARIA 仅在 $(N_{\mathrm{sp}}+1)/N_{\mathrm{txt}}\le R_{\mathrm{global}}$ 时才发语音。

</details>

<details>
<summary>关键一步</summary>

数字流中 ARIA 超调 `0.0`，固定 `1:2` 超调 `+0.75`。

</details>

<details>
<summary>最终答案</summary>

慢速流中固定 `1:2` 句末堆积 `47` 帧长尾，ARIA 仅余 `5` 帧。

</details>

<a id="e06-18"></a>

#### E06-18：★ 多约束全模态架构选型审计

**题目** `[手算 + 系统审计]`：按式 (6-33) 用以下练习假设表为四类业务画像筛选唯一可行候选：

| 候选模型 | 显存 $V$ (GiB) | TTFA (ms) | 最长音频 $H_{\mathrm{aud}}$ (h) | 商用开源 | 语音输出 |
|---|---:|---:|---:|:---:|:---:|
| **MiniCPM-o-4.5** | $10.5$ | $320$ | $0.50$ | 是 | 是 |
| **Qwen3-Omni-30B-A3B** | $64.0$ | $234$ | $0.67$ | 是 | 是 |
| **Qwen3.5-Omni-Flash-API** | $0.0$（云端） | $235$ | $10.00$ | 否（闭源） | 是 |
| **Gemma-4-E4B** | $6.5$ | $200$ | $0.0083$ | 是 | 否 |
| **Qwen2.5-Omni-3B** | $7.5$ | $650$ | $0.50$ | 否（科研） | 是 |

约束：① 端侧笔记本（$\le 12\ \mathrm{GiB},\ \le 500\ \mathrm{ms},\ \ge 0.1\ \mathrm{h}$，商用开源+语音）；② 单卡自托管（$\le 80\ \mathrm{GiB},\ \le 250\ \mathrm{ms},\ \ge 0.5\ \mathrm{h}$，商用开源+语音）；③ 10 小时分析（允许 API，$\le 1000\ \mathrm{ms},\ \ge 10\ \mathrm{h}$，语音）；④ 端侧短指令转写（$\le 8\ \mathrm{GiB},\ \le 400\ \mathrm{ms},\ \ge 0.005\ \mathrm{h}$，商用开源+仅文本）。

<details>
<summary>提示</summary>

按许可、输出模态、显存、延迟、时长逐关过滤；`Qwen2.5-Omni-3B` 被延迟与科研许可双票否决。

</details>

<details>
<summary>关键一步</summary>

画像 1 仅 `MiniCPM-o-4.5` 通过；画像 2 仅 `Qwen3-Omni-30B-A3B` 通过。

</details>

<details>
<summary>最终答案</summary>

四画像唯一解依次为：① **MiniCPM-o-4.5**；② **Qwen3-Omni-30B-A3B**；③ **Qwen3.5-Omni-Flash-API**；④ **Gemma-4-E4B**。

</details>

</details>

---

## 延伸阅读与核心文献

1. **多流因子分解与早期统一架构**：Copet et al. (2023), *MusicGen* (`arXiv:2306.05284`); Défossez et al. (2024), *Moshi* (`arXiv:2410.00037`); Royer et al. (2025), *MoshiVis* (`arXiv:2503.15633`); Chameleon Team (2024), *Chameleon* (`arXiv:2405.09818`); Zhang et al. (2023), *SpeechGPT* (`arXiv:2305.11000`); Lu et al. (2023), *Unified-IO 2* (`arXiv:2312.17172`); Zhan et al. (2024), *AnyGPT* (`arXiv:2402.12226`).
2. **单流交错与分离双头**：Zeng et al. (2024), *GLM-4-Voice* (`arXiv:2412.02612`); Huang et al. (2025), *Step-Audio* (`arXiv:2502.11946`); Wu et al. (2025), *Step-Audio 2* (`arXiv:2507.16632`); Lin et al. (2026), *StepAudio 3 Realtime* (`arXiv:2609.14005`); KimiTeam (2025), *Kimi-Audio* (`arXiv:2504.18425`); Zhao et al. (2025), *MOSS-Speech* (`arXiv:2510.00499`).
3. **Thinker–Talker、TMRoPE 与端侧双工**：Wang et al. (2024), *Qwen2-VL (M-RoPE)* (`arXiv:2409.12191`); Wang et al. (2024), *Freeze-Omni* (`arXiv:2411.00774`); Xu et al. (2025), *Qwen2.5-Omni* (`arXiv:2503.20215`); Fang et al. (2025), *LLaMA-Omni2* (`arXiv:2505.02625`); Xu et al. (2025), *Qwen3-Omni* (`arXiv:2509.17765`); Wang et al. (2025), *MGM-Omni* (`arXiv:2509.25131`); Tongyi Fun Team (2025), *Fun-Audio-Chat* (`arXiv:2512.20156`); Cui et al. (2026), *MiniCPM-o 4.5* (`arXiv:2604.27393`).
4. **稀疏 MoE、Gated DeltaNet 与 2026 开源前沿**：Yang, Kautz & Hatamizadeh (2024), *Gated Delta Networks* (`arXiv:2412.06464`); Microsoft (2025), *Phi-4-Mini* (`arXiv:2503.01743`); Inclusion AI (2025), *Ming-Flash-Omni* (`arXiv:2510.24821`); Meituan LongCat Team (2025), *LongCat-Flash-Omni* (`arXiv:2511.00279`); Xiaomi MiMo Core Team (2025), *MiMo-Audio* (`arXiv:2512.23808`); Qwen Team (2026), *Qwen3.5-Omni* (`arXiv:2604.15804`); Gemma Team (2026), *Gemma 4* (`arXiv:2607.02770`); Qwen Team (2026), *Qwen3.8-Omni* (`arXiv:2609.25611`); Sophon Team (2026), *Sophon-Realtime v2* (`arXiv:2612.12517`); Zyphra (2026-12-22), *ZONOS3-Small / Mini* (Apache-2.0 Release).
5. **商业 API 官方口径（截至 2026-12-25）**：Google AI Developers (`gemini-live-1` & `gemini-live-duplex-1`, 2026-12-16); OpenAI Developers (`gpt-live-1.2`, 2026-12-18 & `gpt-realtime-2.1`); Meta AI (`Muse Realtime Voice 1.0`, 2026-12-17; Llama 4 不含原生音频); Alibaba Model Studio (`qwen3.8-omni-flash-realtime`, 2026-12-23); Mistral AI (`Voxtral 3.1`, 2026-12-21); Anthropic Claude Voice & DeepSeek ASR/TTS API 官方说明。
