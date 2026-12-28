# 第 6 章 · 多流自回归与统一全模态主干架构

🌐 **简体中文** ｜ [English](../chapters_en/06_multistream-omni-architectures.md)

> **预计精读耗时**：约 48 分钟（速览核心主干约 20 分钟）｜**前置门槛**：[第 0 章](00_math-foundations.md)（GQA、KV 缓存、1D RoPE）、[第 3 章](03_neural-codecs-tokenizers.md)（多层 RVQ 与因果声码器）及第 4～5 章基础。
>
> **LLM 工程师快速差分通道**
>
> - **可快速略过（与文本 LLM 同构）**：标准 Top-$k$ MoE 路由框架、基础 GQA 与交叉熵自回归训练循环。
> - **本章真正新增的全模态工程壁垒**：① **原生早融合 vs 适配器拼接**四维架构对决（导引专节）；② 多层 RVQ 码本在“序列步数、帧内耦合与首帧延迟”间的**不可能三角**，以及 Delay Pattern / RQ-Transformer / 5L MTP 排布（§6.1）；③ 单流统一词表的**Softmax 分母竞争（语音税）**与 Thinker–Talker 双脑解耦（§6.2–§6.3）；④ **3D TMRoPE 统一物理挂钟**（解决音视频序号硬撕裂）与 **3:1 Gated DeltaNet 混合骨干**（锁死 256k 长对话显存，§6.3–§6.4）。

想象一场实时音视频对话：摄像头每秒送来两帧画面，麦克风每秒送来数十个声学 token，而人开口说话的语速只有每秒三四个文字 token。模型既要在两三百毫秒内边看边听、立刻答话，又不能因为学了发声而把原本的数学与代码推理能力丢掉。

前五章已备齐单模块积木：第 2～3 章把声波压成连续特征与多层残差向量量化（RVQ）码本，[第 4 章](04_asr-translation-speaker.md)打通“单流怎么听”，[第 5 章](05_tts-speech-generation.md)打通“单流怎么说”。本章实现“听说合脑”：先从第一性原理拆解“原生早融合 vs 适配器拼接”的路线分歧，再依次攻克多流排布（§6.1）、单流词表竞争（§6.2）、双脑解耦与三维挂钟（§6.3）、稀疏 MoE 与定长磁力黑板（§6.4），最后给出商业/开源选型可行域与单卡显存避坑账本（§6.5–§6.6）。全量 268 仓模型、商业价目与停服清单见 [`ecosystem.html#tab-sota`](../site/ecosystem.html#tab-sota) 与 [`HB-02 §2`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-2)。

---

<a name="sec-6-0"></a>

## 6.0 先行对决：原生端到端早融合 / 交错注意力 vs. 适配器拼接（Encoder–Projector–LLM）

动手堆叠多流主干之前，全模态架构师面临的第一道分岔路口是：**到底该让一个原生早融合主干从第 1 层就同时吞咽音、视、文交错序列（如 Chameleon、Gemma 4 12B Unified），还是保留专用编码器 + 轻量投影器拼接成熟文本 LLM（如 Qwen3-Omni、MiniCPM-o 4.5、Gemma 4 E2B/E4B）？** 这不是审美偏好，而是由四条第一性原理决定的硬权衡：

1. **模态梯度阻抗失配（Modality Gradient Impedance Mismatch）**：声学帧率远高于文本，连续频谱或高频残差码本的梯度幅值、局部相关性与文本截然不同。原生早融合把高能耗声学梯度直接灌进第 1 层共享权重，极易引发注意力点积发散与词表打分漂移，必须配套 `QK-Norm`、`z-loss` 与跨模态梯度平衡（见 §6.2.4）；适配器拼接则用独立编码器与降采样投影器充当“声学缓冲阀”，先滤去底噪并把帧率压到 `6.25–12.5 Hz`，极大降低了主干训练震荡。
2. **预训练样本效率与文本遗忘成本**：适配器拼接直接站在万亿级纯文本 LLM 的肩膀上，用十万至百万小时音频对齐数据即可收敛，甚至可分阶段冻结主干或靠双脑隔离把“语音税”压到极低；原生早融合必须从预训练极早期就混排海量音图文语料，冷启动数据与算力门槛高出一个数量级，且稍有配比失衡就会导致代码与数学推理大幅滑坡，必须长期配大比例文本回放。
3. **底层跨模态注意力上限**：适配器拼接先把声音与画面各自压成高层语义向量再送入 LLM 入口，浅层细粒度的声画同步特征（如唇动爆破音毫秒对齐、重叠多声源空间定位）在投影器阶段已被不可逆压缩；原生早融合让音、视、文块从第 1 层就在同一注意力矩阵里直接交互，在毫秒级跨模态感知、副语言细微冲突与复杂声场联合推理上具备更高的理论上限。
4. **模块化热替换与异构量化**：适配器拼接与双脑解耦允许团队独立升级音频前端或声码器（例如把 Whisper 换成原生 AuT、把 DiT 换成 Code2Wav）而无需重训大脑，在线部署时还能施展**异构量化**——把对精度极敏感的声学前端与 Talker 保在 BF16/FP16，仅对庞大的 Thinker 文本大脑上 `W4A16` 或 `FP8`；原生早融合将全部模态耦合在同一套共享权重里，权重低比特量化误差会沿层间跨模态共振放大，模块迭代也往往牵一发而动全身。

| 决策维度 | 原生端到端早融合 / 交错注意力 | 适配器拼接（Encoder–Projector–LLM / 双脑） |
|---|---|---|
| **代表架构** | Chameleon、`Gemma 4 12B Unified` | Qwen3/3.5-Omni、MiniCPM-o 4.5、`Gemma 4 E2B/E4B` |
| **梯度稳定性** | 模态梯度阻抗失配剧烈，必配 `QK-Norm` + `z-loss` | 编码器与投影器天然缓冲，收敛稳健 |
| **样本效率与语音税** | 需极早期海量混训 + 重度文本回放，成本极高 | 复用成熟文本基座，十万小时级即可落地，文本税可控 |
| **底层跨模态上限** | 第 1 层即全局跨模态交互，音画细粒度同步上限更高 | 前端压缩带来浅层信息瓶，依赖高保真前端与直连旁路弥补 |
| **工程维护与异构量化** | 权重高度耦合，量化误差跨模态传导 | 模块可独立热替换，支持前端 BF16 + 主干 W4A16/FP8 异构部署 |

明确这条分岔线后，接下来沿工程演进主线深入：先看多码本怎么排（§6.1），再看单流词表为何打架（§6.2），最后看双脑解耦、三维挂钟与混合线性骨干如何把理论推向生产（§6.3–§6.4）。

---

<a name="sec-6-1"></a>

## 6.1 多流自回归因子分解：展平、并行、延迟模式与 RQ-Transformer

经过第 3 章的 RVQ 编码，每一帧声音由 $Q$ 层码本叠成“和弦”——如同 $Q$ 人室内乐队，首席乐手（`CB1`）定下语义与音高骨架，其余乐手（`CB2..CBQ`）补齐高频残差泛音。把时长 $D$ 秒、帧率 $f_r$ 的音频写成 $T_a \times Q$ 的二维离散网格 $\mathbf{C} = (c_{t,q})$（$V_q$ 为第 $q$ 层词表大小；本节采用 1-based `CB1..CBQ` 及逻辑轴 `(B, T_a, Q)`，对接 EnCodec/Mimi 的 `(B, Q, T_a)` 时须转置末两维）：

$$
c_{t,q} \in \{1,\dots,V_q\} \quad (t = 1,\dots,T_a,\; q = 1,\dots,Q), \qquad T_a = \lfloor f_r D \rfloor \tag{6-1}
$$

式中 $c_{t,q}$ 为第 $t$ 帧第 $q$ 层离散语音码，$V_q$ 为该层码表容量，$T_a$ 为由帧率 $f_r$ 与时长 $D$ 决定的总帧数。MusicGen（`arXiv:2306.05284`）引入**模式映射** $\mathcal{P}$：对第 $s \in \{1,\dots,S\}$ 个自回归步，$\mathcal{P}(s)$ 指定本步并行预测的 $(t,q)$ 坐标子集，以此统一刻画单阶段多码本排布：

$$
\begin{aligned}
P(\mathbf{C}) = \prod_{s=1}^{S} \prod_{(t,q)\in\mathcal{P}(s)}
  P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{\mathcal{P}(<s)}\right)
\end{aligned} \tag{6-2}
$$

其中 $\mathcal{P}(s)$ 为第 $s$ 步同步发射的坐标子集，$\mathbf{C}_{\mathcal{P}(<s)}$ 为此前全部已生成历史码本，$\theta$ 为自回归参数。

<a name="sec-6-1-1"></a>

### 6.1.1 物理直觉：步数、帧内耦合与首帧延迟的“不可能三角”

顺着 $Q$ 人室内乐队的画面，四种经典排布方案的得失一眼立判：

- **展平（Flatten）**：$Q$ 人轮流逐个拉响——音准最严密，但序列拉长 $Q$ 倍，全局自注意力按 $Q^2$ 暴涨；
- **并行（Parallel）**：$Q$ 人戴耳塞同时盲奏——步数最短，却因听不见同拍彼此的音符而谐波跑调；
- **延迟模式（Delay Pattern）**：第 $q$ 位乐手比首席晚 $q-1$ 拍入场——既保住“听完前一层再奏”的因果，又只多 $Q-1$ 步尾巴，代价是首拍和弦要多等 $Q-1$ 拍；
- **RQ-Transformer**：每拍由大指挥（时间主干）定调，再由微型高速接力梯（深度主干）在同拍内串完 `CB1→CBQ`，兼顾短主干与低首帧延迟。

<a name="sec-6-1-2"></a>

### 6.1.2 极小手算玩具例：$T_a=4,\ Q=4$ 阶梯网格与原理图对照

取 $T_a=4$ 帧、$Q=4$ 层码本（`12.5 Hz`，单帧 `80 ms`）：展平要 `4 × 4 = 16` 步，并行只要 `4` 步，线性延迟 $\Delta_q = q-1 \in \{0,1,2,3\}$ 只需 `4 + 3 = 7` 步。每步把表内第 2 列的 4 路历史嵌入向量逐元相加成单个 $d_{\mathrm{llm}}$ 维向量送入主干，顶部 4 个并行线性头同时预测帧号 $t = s - \Delta_q$（`—` 为 `<PAD>`）：

| 自回归步 $s$ | 本步输入 $\mathbf{x}_s^{\mathrm{in}}$（4 路相加） | `CB1` ($\Delta_1=0$) | `CB2` ($\Delta_2=1$) | `CB3` ($\Delta_3=2$) | `CB4` ($\Delta_4=3$) | 此时刚集齐的完整帧 |
|---|---|---|---|---|---|---|
| $s=1$ | $(\mathrm{BOS}, \mathrm{PAD}, \mathrm{PAD}, \mathrm{PAD})$ | $t=1$ | — | — | — | 无 |
| $s=2$ | $(c_{1,1}, \mathrm{BOS}, \mathrm{PAD}, \mathrm{PAD})$ | $t=2$ | $t=1$ | — | — | 无 |
| $s=3$ | $(c_{2,1}, c_{1,2}, \mathrm{BOS}, \mathrm{PAD})$ | $t=3$ | $t=2$ | $t=1$ | — | 无 |
| $s=4$ | $(c_{3,1}, c_{2,2}, c_{1,3}, \mathrm{BOS})$ | $t=4$ | $t=3$ | $t=2$ | $t=1$ | **`t=1` 完整就绪** |
| $s=5$ | $(c_{4,1}, c_{3,2}, c_{2,3}, c_{1,4})$ | — | $t=4$ | $t=3$ | $t=2$ | $t=2$ 完整就绪 |
| $s=6$ | $(\mathrm{PAD}, c_{4,2}, c_{3,3}, c_{2,4})$ | — | — | $t=4$ | $t=3$ | $t=3$ 完整就绪 |
| $s=7$ | $(\mathrm{PAD}, \mathrm{PAD}, c_{4,3}, c_{3,4})$ | — | — | — | $t=4$ | $t=4$ 完整就绪 |

![图 6-SVG-1 多码本并行编排对照：Delay Pattern 4×4 阶梯对齐 vs Thinker–Talker 双脑解耦](../figures/svg/svg_ch06_multistream_delay.svg)

图 6-SVG-1 左面板用 4 行阶梯右移（左下灰虚线即 $Q-1=3$ 帧启动等待）直观展示 Delay Pattern 如何在第 4 步凑齐首帧；右面板预告 §6.3 的 Thinker–Talker 双脑解耦，以单向特征旁路隔绝声学梯度。紧接看图 101 将展平、并行、Delay 与 RQ-Transformer 放在同一 4 帧网格上对照：

![图101 展平、并行、延迟模式与 RQ-Transformer 在 1-based CB1..CB4 四帧网格上的拓扑对比](../figures/fig101_concept_four_ar_patterns.png)

图 101 中，展平将序列拉长至 16 步、注意力膨至 `16×`，并行虽仅 4 步却切断了同列因果，Delay 借红箭头恢复斜向因果但把首帧推至绿虚线 $s=4$，而右下 RQ-Transformer 靠同拍内 Depth 梯子串完 `CB1→CB4`。

<a name="sec-6-1-3"></a>

### 6.1.3 延迟因果条件、RQ 分解与带宽边界

#### 1. 展平复杂度与广义延迟模式

展平模式将全部帧层拉成长度为 $S_{\mathrm{flat}}=QT_a$ 的长链，下三角因果自注意力格子总数随码本层数按 $Q^2$ 倍激增：

$$
\begin{aligned}
P_{\mathrm{flat}}(\mathbf{C})
  &= \prod_{t=1}^{T_a} \prod_{q=1}^{Q}
     P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{<t},\, c_{t,1:q-1}\right), \\
N_{\mathrm{attn}}^{\mathrm{flat}}
  &= \frac{Q T_a(Q T_a + 1)}{2}
\end{aligned} \tag{6-3}
$$

式中 $Q$ 为码本层数，$T_a$ 为音频总帧数，$N_{\mathrm{attn}}^{\mathrm{flat}}$ 为全展平后因果下三角注意力的格子总数。

<details data-pdf-mode="open-compact">
<summary>推导证明：并行独立假设的不可消除互信息下界（式 6-4，E06-03）</summary>

用边缘乘积 $Q_1(c_{t,1})Q_2(c_{t,2})$ 逼近强耦合真实联合分布 $P(c_{t,1}, c_{t,2})$ 时，KL 散度存在不可消除的互信息惩罚下界（就像蒙眼配左右鞋必有一半概率配成一黑一白）：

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

在 `E06-03` 的 $2\times 2$ 耦合分布（同值对各 `0.45`、异值对各 `0.05`）中，并行最优头困惑度由精确耦合的 `2.77` 劣升至 `4.00`，凭空释放 `5×` 错配谐波概率。

</details>

为第 $q$ 层分配非负偏移 $\Delta_q$（令 $(t,q)$ 在步 $s = t + \Delta_q$ 产出），总步数与集齐首帧全部 $Q$ 层的理论等待时长如下（首帧从第 1 步起跑至第 $1+\max_q\Delta_q$ 步齐备，故分子必含 `+1`）：

$$
\begin{aligned}
S_{\mathrm{delay}} &= T_a + \max_{1 \le q \le Q}\Delta_q, \\
L_{\mathrm{delay}} &= \frac{1 + \max_{1 \le q \le Q}\Delta_q}{f_r}
\end{aligned} \tag{6-5}
$$

其中 $\Delta_q$ 为第 $q$ 层的非负步数偏移，$S_{\mathrm{delay}}$ 为延迟总步数，$L_{\mathrm{delay}}$ 为首帧全部 $Q$ 层齐备的理论等待时长。预测细层 $c_{t,q}$ 时能看见同帧全部更粗层 $c_{t,q'}$（$q'<q$）的充要条件是偏移严格递增（若步差 $\ge 2$，细层还能顺带前瞻未来粗码本）：

$$
\Delta_{q'} < \Delta_q \quad \forall\, 1 \le q' < q \le Q \tag{6-6}
$$

式中任意粗层索引 $q' < q$ 对应严格更小的偏移量 $\Delta_{q'} < \Delta_q$，以锁死帧内粗到细因果方向。最小整数解即 MusicGen 线性延迟 $\Delta_q = q-1$：每步把上一步产出的 $Q$ 路嵌入 $\mathbf{E}_q(c_{s-q,q})$ 相加为 $\mathbf{x}_s^{\mathrm{in}} \in \mathbb{R}^{d_{\mathrm{llm}}}$，并行预测下一帧号 $c_{s-q+1,q}$：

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

式中 $\mathbf{E}_q(\cdot)$ 为第 $q$ 层嵌入查表，$\mathbf{x}_s^{\mathrm{in}}$ 为第 $s$ 步逐元相加后的主干输入向量。**15 秒纯整数心算**：取 `8 s` 音频、`12.5 Hz`（单帧 `80 ms`，共 `100` 帧）、$Q=8$ 层码本（`E06-01`）。展平要走 `100 × 8 = 800` 步；线性延迟只要 `100 + 7 = 107` 步，序列缩为约 `1/8`、注意力直降为约 `1/56`（精确 `1.8%`），但首帧必须苦等 `(1 + 7) × 80 = 640 ms`，直接击穿 `300 ms` 实时通话底线。

#### 2. RQ-Transformer（时空深度分层）

为把 `640 ms` 首帧压回实时线，**Moshi**（`arXiv:2410.00037`，全双工状态机见第 9 章）在 7B 时间主干上每拍把 17 路嵌入（上帧内心独白文本 $W_{t-1}$ + 8 层系统码 + 8 层用户码）相加送入时间主干得隐态 $\mathbf{h}_t$，再由 6 层轻量深度子网（$d_{\mathrm{dep}}=1024$，帧内用完即清零、跨帧 KV 为零）在同拍内串完系统端 `CB1→CB8`；仅对声学残差层施加固定声学延迟 $\Delta_{\mathrm{ac}} \in \{1, 2\}$ 帧（波浪号 $\tilde{c}_{t,q}=c_{t-\Delta_{\mathrm{ac}},q}$ 对 $q \ge 2$）：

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

式中 $\mathbf{E}_{\mathrm{txt}}, \mathbf{E}_q^{(\mathrm{sys})}, \mathbf{E}_q^{(\mathrm{usr})}$ 依次对应内心独白、系统发声与用户听入嵌入表，$\mathbf{h}_t$ 为时间主干当前步隐态。

$$
\begin{aligned}
P\!\left(W_t, \tilde{\mathbf{c}}_t^{(\mathrm{sys})} \;\middle|\; \mathbf{h}_t\right)
  &= P_{\mathrm{temp}}\!\left(W_t \;\middle|\; \mathbf{h}_t\right) \\
  &\quad \cdot \prod_{q=1}^{Q} P_{\mathrm{dep}}^{(q)}\!
     \left(\tilde{c}_{t,q}^{(\mathrm{sys})} \;\middle|\; \mathbf{h}_t,\, W_t,\, \tilde{c}_{t,1:q-1}^{(\mathrm{sys})}\right)
\end{aligned} \tag{6-9}
$$

其中 $P_{\mathrm{temp}}$ 产出本拍文本 $W_t$，$P_{\mathrm{dep}}^{(q)}$ 由深度子网在同拍内逐层串行预测系统码本 $\tilde{c}_{t,q}^{(\mathrm{sys})}$。

$$
L_{\mathrm{RQ}} = \frac{1 + \Delta_{\mathrm{ac}}}{f_r} \tag{6-10}
$$

式中 $\Delta_{\mathrm{ac}}$ 为声学残差层相对语义层的偏移帧数，$f_r$ 为编解码帧率，$L_{\mathrm{RQ}}$ 为首帧完整波形起播延迟。**15 秒纯整数心算**：`12.5 Hz`（`80 ms`/帧）配 $\Delta_{\mathrm{ac}}=1$ 时，第 1 拍吐首帧语义码、第 2 拍吐首帧全部 7 层残差码，首帧延迟仅 `(1 + 1) × 80 = 160 ms`，比线性延迟直省 `480 ms`。工程隐性瓶颈在于深度子网权重搬运（`E06-04`）：Moshi 给 8 个微步各配独立线性权重，总参放大至 `~604 M`，BF16 下每 `80 ms` 须搬运 `1.21 GB`（单路稳态带宽 `15.1 GB/s`）。此外，**MoshiVis**（`2503.15633`）以约 206M 门控交叉注意力为冻结 Moshi 补齐视觉输入。

#### 3. 早期并行解耦实时语音对话双星：LLaMA-Omni 1/2 与 Mini-Omni 1/2

在多流架构迈向大规模 Thinker–Talker（§6.3）与原生全双工（第 9 章）之前，开源界最早由 **LLaMA-Omni 1 / 2** 与 **Mini-Omni 1 / 2** 两套轻量原型验证了“**主干边想文本、旁路同步发声**”的实时对话可行性（图 6-ARCH-1）：

![图 6-ARCH-1：并行解耦实时语音对话双星架构对照（LLaMA-Omni 1/2 / Mini-Omni 1/2）](../figures/svg/svg_arch_ch06_llama_omni_mini_omni.svg)

*图 6-ARCH-1 拆解早期实时语音对话双星的并行解耦路线：上栏 `LLaMA-Omni 1/2` 用隐态旁路驱动 CTC/流式语音解码，下栏 `Mini-Omni 1/2` 采用文本优先 + 7 层延迟 SNAC 并行码本并在 v2 补齐视觉流与 `stop omni` 命令打断。*

**并行解耦双星 1-2-1 架构剖析**：

- **一条演进主线**：两套架构都不等整句文本生成完毕再级联 TTS，而是从 LLM 生成首字那一刻起并行拉起语音轨，把开源实时语音首包首次压到 `~226 ms` 级。
- **两组关键对比**：① **语音旁路形态**——`LLaMA-Omni 1/2` 冻结 Whisper 编码器接 `5×` 下采样 Adaptor 注入 Llama-3.1 主干，输出端除常规文本头外，把同一步隐藏态 $\mathbf{H}$ 直接送入独立语音解码器（v1 为非自回归 CTC 吐 HuBERT 离散单元，v2 升级为自回归流式语音解码器）；`Mini-Omni 1/2` 则在 `Qwen2-0.5B` 轻主干上走“边想边说”批量并行（Batch-Parallel），1 路文本轨与 7 路阶梯偏移的 SNAC 声学码本同步推进。② **多模态扩展与打断边界**——`LLaMA-Omni 1/2` 专注语音对话且无原生命令打断；`Mini-Omni 2` 在前端并入 CLIP 视觉流，并在对话控制中增加 `stop omni` 语义指令触发急停。
- **一句历史定位**：两套轻量原型证明了“文本引导 + 语音并行”的低延迟范式，但仍受限于单路半双工或依赖关键词指令打断，后续演进为 §6.2 的统一主干/双头、§6.3 的 Thinker–Talker 双脑以及第 9 章的原生全双工。

| 因子分解方案（$T_a=100, Q=8, 12.5\ \mathrm{Hz}$） | 全局步数 $S$ | 注意力占比 | 帧内因果 | 首帧延迟 | 核心工程瓶颈 |
|---|---|---|---|---|---|
| **展平（Flatten）** | $800$ | $100.0\%$ | 是 | $80\ \mathrm{ms}$（8 次主干） | 序列膨胀 $Q\times$、注意力膨胀 $Q^2\times$ |
| **并行（Parallel）** | $100$ | $1.58\%$ | **否** | $80\ \mathrm{ms}$ | 同帧独立假设引发谐波裂化 |
| **线性延迟（MusicGen）** | $107$ | $1.80\%$ | 是 | $640\ \mathrm{ms}$ | $Q$ 增大时首帧延迟线性累加 |
| **RQ-Transformer（Moshi）** | $100$（+微步） | $1.58\%$ | 是 | $160\ \mathrm{ms}$（$\Delta_{\mathrm{ac}}=1$） | 8 路独立权重解码带宽热点 |
| **时频块聚合（$P=4$）** | $25$ | $0.10\%$ | 是（块内） | $320\ \mathrm{ms}$（25 Hz 为 $160\ \mathrm{ms}$） | 须攒满 $P$ 帧才产出首块（§6.4.4） |

<a name="sec-6-1-4"></a>

### 6.1.4 配套定量图、互动微模拟器与 `toy06` 错位重影实听

![图20 四种多流自回归模式的主干线性步数增长与注意力 FLOPs 对首帧延迟权衡](../figures/fig20_ch04_delay_pattern_steps.png)

图 20 把上表权衡画在 60 秒尺度上：展平红线飙到 `6,000` 步与 `64×` 二次开销，Moshi RQ 稳坐 `(160 ms, 1.0×)`，红框则警示左下角 Parallel 为切断帧内因果的“伪冠军”（真正可用的左下方案须靠 §6.3 的 Talker + MTP 帧内串行补齐）。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?embed=1" data-sim-title="Lab 2 互动实验室：多流 Delay Pattern 排布与 TMRoPE 时间对齐">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 2 互动实验室：多流 Delay Pattern 排布与 TMRoPE 时间对齐
      <span class="sim-embed-sub">动手切换 Flatten / Parallel / Delay / RQ-Transformer，并对比 Qwen2.5 (40 ms) 与 Qwen3 (80 ms) 三维时钟网格</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab02_delay_pattern_tmrope.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 2 动手提示**（[离线全屏直达](../assets/readme/lab/lab02_delay_pattern_tmrope.html)）：先切换四种排布步进追踪首帧就绪拍，再勾选 `10 min · 75 Hz × 8 Flatten` 反例看 `360,000` 步撑爆 80 GB 单卡，最后对照 Qwen2.5 (`40 ms`) 与 Qwen3 (`80 ms`) 三维时钟。

> **10 秒可听崩塌微玩具（`omni-lab toy 06`）+ 多流错位实听（共享增益 `1.0`）**：Delay Pattern 索引 $s - \Delta_q$ 只要写偏 `1` 格，高频残差滞后就会把清亮人声撕成双影金属鬼音！运行 `.venv/bin/python scripts/omni_lab.py toy 06`（支持 `--in your_voice.wav` 与 `--student` 填坑验通），即刻用真实音频生成“未补偿错位重影 vs 阶梯反延迟对齐”对比 WAV。也可直接试听下方两段由 [`generate_ch04_audio.py`](../codes/chapters/ch04/examples/generate_ch04_audio.py) 制作的 2.56 s 真实中文人声对照（播放前请调低音量）：

| 试听音频（2.56 s, 16 kHz, 共享增益 `1.0`） | RMS / Peak（dBFS） | 跨带时延 / 零滞后相关 | 听感差异 |
|---|---|---|---|
| [`ch04_multistream_aligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_aligned.wav) | $-15.93$ / $-1.41$ | `0.0 ms` / **`0.4474`** | `CB1` 与 `CB2..8` 严密对齐，辅音爆发与高频谐波自然融合 |
| [`ch04_multistream_misaligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_misaligned.wav) | $-16.08$ / $-1.91$ | `+80.0 ms` / **`-0.0534`** | 高频残差晚到 1 帧（`80 ms`），跨带相关翻负，每个音节拖出闷低频与金属重影 |

<a name="sec-6-1-5"></a>

### 6.1.5 失效边界

当 $Q \ge 16$ 且 $f_r=12.5\ \mathrm{Hz}$ 时，线性延迟首帧等待至少 `1.28 s`，远超 `300 ms` 实时对话上限，须改用深度子网（RQ / MTP）或转向低帧率单码本。

---

<a name="sec-6-2"></a>

## 6.2 单流与交错式语音-文本自回归：GLM-4-Voice、Step-Audio 与 Kimi-Audio

另一条路线将语音压成单/双码本并直接并入统一词表 $\mathcal{V}_{\mathrm{uni}}=\mathcal{V}_{\mathrm{txt}}\cup\mathcal{V}_{\mathrm{aud}}\cup\mathcal{V}_{\mathrm{ctrl}}$（$\mathcal{V}_{\mathrm{ctrl}}$ 为模态切换控制符），由单流主干经统一投影矩阵 $\mathbf{W}_{\mathrm{uni}}$ 优化交叉熵（早期过渡原型归档见 [`ecosystem.html#tab-repos`](../site/ecosystem.html#tab-repos)）：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{AR}}(\theta)
  &= -\sum_{m=1}^{N} \log P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right), \\
P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right)
  &= \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{uni}} \mathbf{h}_m\right)_{u_m}
\end{aligned} \tag{6-11}
$$

式中 $u_m \in \mathcal{V}_{\mathrm{uni}}$ 为统一序列第 $m$ 个符号，$\mathbf{h}_m$ 为主干隐态，$\mathbf{W}_{\mathrm{uni}}$ 为跨模态共享分类头。这条路线沿四支代表演进：**GLM-4-Voice**（`13:26` 提词交错）$\to$ **Step-Audio / Step-Audio 2**（`2:3` 异频双码本与原生工具检索）$\to$ **Kimi-Audio**（输入加连续特征、输出拆双头根治词表竞争）以及 **MiMo-Audio**（`4×8` 时频块聚合压缩序列步长，见 §6.4.4）。

![图 6-ARCH-2：统一主干交错与分离双头全模态架构对照（GLM-4-Voice / Step-Audio 2 / Kimi-Audio / MiMo-Audio）](../figures/svg/svg_arch_ch06_glm4voice_stepaudio2_kimiaudio.svg)

*图 6-ARCH-2 并排对照四大统一主干拓扑：统一词表提词交错（`GLM-4-Voice`、`Step-Audio 2`）、连续与离散逐帧相加加分离双头（`Kimi-Audio`），以及 `4×8` 时频块聚合压缩（`MiMo-Audio`）。*

**四大统一主干 1-2-1 架构剖析**：

- **一条演进主线**：四套架构围绕“**如何在单一主干内兼顾低序列开销、声学保真与零文本语音税**”走出四条互补支路。
- **两组关键对比**：① **固定/谐频统一词表交错（`GLM-4-Voice` / `Step-Audio 2`）**——`GLM-4-Voice` 把 Whisper 中间层压成 `12.5 Hz` 单 VQ（`175 bps`），靠 `13:26` 文本先出提词、攒 10 语音帧起播并由流式 CosyVoice 补音色；`Step-Audio` 借 `2:3` 谐频（`120 ms` 公倍周期）保住方言与歌唱韵律，`Step-Audio 2` 统一降采至 `12.5 Hz` 并原生打通工具与检索调用。② **结构消竞（`Kimi-Audio`）vs. 块折叠压缩（`MiMo-Audio`）**——`Kimi-Audio` 输入把离散语义与连续 Whisper 特征逐帧相加不拉长序列，输出拆成独立文/音双头从分母上根治 Softmax 竞争；`MiMo-Audio` 则把 `4` 帧 × `8` 码本折叠成单个宏步（§6.4.4），大幅压低长序列注意力开销。
- **一句选型边界**：统一词表交错实现最简但须防 Softmax 竞争与低码率细节损失；多任务兼顾环境声优先 `Kimi-Audio` 分离双头，追求长音频上下文学习则关注 `MiMo-Audio` 块聚合。

<a name="sec-6-2-1"></a>

### 6.2.1 GLM-4-Voice：`12.5 Hz` 单码本与 `13:26` 文本提词交错

**GLM-4-Voice**（`arXiv:2412.02612`，GLM-4-9B）在 Whisper 中间层插入单级 VQ（$V_a=16{,}384 \Rightarrow 14\ \mathrm{bits}$），帧率 `12.5 Hz`，码率仅 **`175 bps`**（音色由后端流式 CosyVoice 补全）：

$$
R_{\mathrm{GLM}} = f_r \log_2 V_a = 12.5 \times 14 = 175\ \mathrm{bps} \tag{6-12}
$$

其中 $f_r = 12.5\ \mathrm{Hz}$ 为单码本帧率，$V_a = 16{,}384$ 为码表容量，$R_{\mathrm{GLM}}$ 为单流语义比特率。因自然口语每秒约 3～5 字而音频每秒 12.5 帧，取 `1:2`（固定 `13:26`）让文字略快于声音充当提词器，攒满前 10 个语音 token（第 `23` 步）即可起播（`E06-06`）：

$$
\begin{aligned}
\mathbf{u}_{\mathrm{out}} = \big[
  &w_1,\dots,w_{13},\; a_1,\dots,a_{26}, \\
  &w_{14},\dots,w_{26},\; a_{27},\dots,a_{52},\;\dots\big]
\end{aligned} \tag{6-13}
$$

式中 $w_i$ 为先行文本符号，$a_j$ 为紧随其后的 `12.5 Hz` 语音符号，按每轮 13 文配 26 音循环交错。

![图146 单流纯语音自回归与 GLM-4-Voice 文本–语音 13:26 固定交错自回归序列编排及动态交错演进对比](../figures/fig146_concept_interleaved_ar_strip.png)

图 146 对比了纯语音单流的逻辑漂移与 `13:26` 提词交错的起播边界；后续 Step-Audio 2 与 Qwen3.5 ARIA 进一步演进为自适应动态交错。

<a name="sec-6-2-2"></a>

### 6.2.2 Step-Audio：`2:3` 异频双码本谐频对齐

为保住歌唱与方言韵律，**Step-Audio**（`arXiv:2502.11946`）将 $50/3 \approx 16.7\ \mathrm{Hz}$ 语言学码本（`10 bits`）与 `25 Hz` 语义码本（`12 bits`）按 `2:3` 交错，恰好凑出严格相等的 **`120 ms`** 最小公倍周期（跨分钟零时间漂移，合并 `467 bps` / `41.7 tok/s`，`E06-07`）：

$$
\begin{aligned}
\Delta T_{\mathrm{sem}} &= \frac{2}{50/3\ \mathrm{Hz}} = 0.12\ \mathrm{s}, \\
\Delta T_{\mathrm{ac}} &= \frac{3}{25\ \mathrm{Hz}} = 0.12\ \mathrm{s}
\end{aligned} \tag{6-14}
$$

式中 $\Delta T_{\mathrm{sem}}$ 与 $\Delta T_{\mathrm{ac}}$ 分别为每 2 个语言学码与每 3 个语义码对应的物理周期，二者严格相等以根除累计飘移。后续 **Step-Audio 2** 降采至 `12.5 Hz` 并补齐工具调用，**StepAudio 3 Realtime**（`2609.14005`）扩至边说边想全双工。

<a name="sec-6-2-3"></a>

### 6.2.3 Kimi-Audio：输入“连续+离散”相加与输出双并行头

纯离散码本丢失环境声、纯连续特征不便自回归。**Kimi-Audio**（`arXiv:2504.18425`，Qwen2.5-7B 底座，整包约 9.8B）做了一次不对称改造：输入端把 `12.5 Hz` 离散语义嵌入 $\mathbf{E}_{\mathrm{sem}}(c_t^{\mathrm{sem}})$ 与投影后的连续 Whisper 特征 $\mathbf{W}_{\mathrm{ac}}\mathbf{h}_t^{\mathrm{Whisper}}$ 逐帧相加（不拉长序列），输出端拆为独立文本头与音频语义头：

$$
\begin{aligned}
\mathbf{x}_t^{\mathrm{in}}
  = \mathbf{E}_{\mathrm{sem}}\!\left(c_t^{\mathrm{sem}}\right)
  + \mathbf{W}_{\mathrm{ac}} \mathbf{h}_t^{\mathrm{Whisper}}
  \in \mathbb{R}^{d_{\mathrm{llm}}}
\end{aligned} \tag{6-15}
$$

其中 $\mathbf{E}_{\mathrm{sem}}$ 为离散语义嵌入表，$\mathbf{h}_t^{\mathrm{Whisper}}$ 为连续声学特征，$\mathbf{W}_{\mathrm{ac}}$ 为维度对齐投影矩阵。三款代表的关键参数对比如下：

| 维度 | GLM-4-Voice (`2412.02612`) | Step-Audio (`2502.11946`) | Kimi-Audio (`2504.18425`) |
|---|---|---|---|
| **底座 / 输入** | GLM-4-9B · `12.5 Hz` 单 VQ | Step-1 130B · `16.7+25 Hz` 双 VQ | Qwen2.5-7B (~9.8B) · `12.5 Hz` 离散+连续 Whisper |
| **输出 / 头结构** | `175 bps` · 统一词表 (`13:26`) | `467 bps` · 统一词表 (`2:3`) | `12.5 Hz` 语义码 · **分离并行双头** |

<a name="sec-6-2-4"></a>

### 6.2.4 统一词表 Softmax 竞争 vs. 分离并行头

把 Softmax 分母想成“指数总票池”：文本票池 $Z_{\mathrm{txt}} = \sum_{v\in\mathcal{V}_{\mathrm{txt}}} e^{\ell_v}$，音频票池 $Z_{\mathrm{aud}} = \sum_{u\in\mathcal{V}_{\mathrm{aud}}} e^{\ell_u}$。在统一词表里，即便本步真值是文本词 $y^* \in \mathcal{V}_{\mathrm{txt}}$，分母也必须把两张票池合算 $Z_{\mathrm{txt}} + Z_{\mathrm{aud}}$；把统一头损失 $\mathcal{L}_{\mathrm{uni}}$ 与分离头损失 $\mathcal{L}_{\mathrm{sep}}$ 相减，即可证明所有音频词抢走的总概率 $P_{\mathrm{leak}}^{\mathrm{aud}}$ 恰好等于反向泄漏梯度之和：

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

式中 $Z_{\mathrm{txt}}$ 与 $Z_{\mathrm{aud}}$ 分别为文本与音频词表的指数票池，$P_{\mathrm{leak}}^{\mathrm{aud}}$ 为音频词表抢走的概率占比与泄漏梯度总和。**15 秒整数心算**：假设正常时文本票池 `Z_txt = 20`、音频票池 `Z_aud = 10`，音频吸走 `10/30 = 33%` 概率。一旦音频打分整体漂高 `+2`（$e^2 \approx 7.4$ 倍），音频票池瞬间膨到 `74`，总票池飙至 `94`——音频抢走近 **`80%`** 概率，文本损失凭空暴增 $\ln(94/20) \approx 1.55\ \mathrm{nats}$（`E06-08` 中统一头损失飙升 `6.24×`，分离头则纹丝不动）。这正是早融合统一词表（Chameleon，`2405.09818`）必配 **`QK-Norm`**（防注意力点积爆炸）与 **`z-loss`**（加罚 $\lambda_z \log^2 Z_{\mathrm{uni}}$ 钉住票池）的数学原因，而分离并行头则从结构上掐断了分母竞争。

<a name="sec-6-2-5"></a>

### 6.2.5 失效边界

单流统一词表在音频帧率远超文本速率且文本回放不足时，易因配分竞争诱发文本退化（语音税）；极低码率单码本（`175 bps`）也难以保真还原重叠人声与复杂乐器织体。

---

<a name="sec-6-3"></a>

## 6.3 解耦 Thinker–Talker 双系统与 3D 时间对齐位置编码（TMRoPE）

单流统一词表易染语音税，退回级联管线（ASR $\to$ LLM $\to$ TTS）又会在纯文本瓶颈抹平语气。双系统解耦与三维挂钟同时解决“发声小脑如何继承语气”与“异帧率音视频如何同拍对齐”两道核心题。

<a name="sec-6-3-1"></a>

### 6.3.1 Thinker–Talker 双脑桥接与 Talker+MTP 流水线

**Thinker**（参数 $\theta_T$，隐藏维 $d_T$）是负责多模态理解与推理的“大脑”，在对齐输入 $\mathbf{Z}_{\mathrm{omni}}$ 上自回归输出文本 $w_i$：

$$
\begin{aligned}
\mathbf{h}_i^{\mathrm{think}}
  &= \mathrm{Thinker}_{\theta_T}\!\left(\mathbf{Z}_{\mathrm{omni}},\, w_{<i}\right)
     \in \mathbb{R}^{d_T}, \\
P_{\mathrm{think}}\!\left(w_i \;\middle|\; w_{<i}, \mathbf{Z}_{\mathrm{omni}}\right)
  &= \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{txt}} \mathbf{h}_i^{\mathrm{think}}\right)_{w_i}
\end{aligned} \tag{6-17}
$$

式中 $\mathbf{Z}_{\mathrm{omni}}$ 为多模态对齐输入，$\mathbf{h}_i^{\mathrm{think}}$ 为 Thinker 第 $i$ 步隐藏态，$\mathbf{W}_{\mathrm{txt}}$ 为纯文本分类头。**Talker**（参数 $\theta_S$，隐藏维 $d_S$）是专职发声的“小脑”。桥接函数 $\phi_{\mathrm{bridge}}$ 经历了两代演进：**Qwen2.5-Omni**（`2503.20215`）传递 Thinker 顶层隐态 $\mathbf{h}_i^{\mathrm{think}}$ 与文本嵌入；[Qwen3-Omni](https://arxiv.org/html/2509.17765v1)（`2509.17765`）改为直连流式离散文本 $w_i$ 与前端底层多模态特征 $\mathbf{Z}_{\mathrm{mm}}$——既避免顶层推理洗掉细腻声学纹理，又允许在发声前插入第 5 章的前 TTS 文本卫生层：

$$
\begin{aligned}
\mathbf{c}_i
  = \phi_{\mathrm{bridge}}\!\Big(
    \mathbf{h}_i^{\mathrm{think}}\ \text{or}\ \mathbf{Z}_{\mathrm{mm}},\;
    \mathbf{E}_{\mathrm{txt}}(w_i)
  \Big) \in \mathbb{R}^{d_S}
\end{aligned} \tag{6-18}
$$

其中 $\phi_{\mathrm{bridge}}$ 把语义文本嵌入 $\mathbf{E}_{\mathrm{txt}}(w_i)$ 与连续多模态隐态/底层特征融合成 Talker 的每步条件向量 $\mathbf{c}_i$。对接 Qwen3-Omni 源码改用 **`0-based CB0 = 主语义码`、`CB1..15 = 15 层声学残差码`**。Talker 按流式读字游标 $\pi(t)$ 预测主码 `CB0`，再由轻量 5 层 **MTP（Multi-Token Prediction）子网**在同帧内高速串行补齐 15 层残差（并非并行盲猜，见下方连乘 $\prod_{q=1}^{Q-1}$）：

$$
\begin{aligned}
P_{\mathrm{talk}}\!\left(\mathbf{a}_{1:T_a} \;\middle|\; \mathbf{c}_{1:L_y}\right)
  &= \prod_{t=1}^{T_a}
     P_{\theta_S}\!\left(a_{t,0} \;\middle|\; \mathbf{a}_{<t},\, \mathbf{c}_{\le \pi(t)}\right) \\
  &\quad \cdot \prod_{q=1}^{Q-1}
     P_{\theta_{\mathrm{MTP}}}\!\left(a_{t,q} \;\middle|\; \mathbf{h}_t^{\mathrm{talk}},\, a_{t,<q}\right)
\end{aligned} \tag{6-19}
$$

式中 $\pi(t)$ 为流式读字游标，$a_{t,0}$ 为主语义码 `CB0`，$\mathbf{h}_t^{\mathrm{talk}}$ 为 Talker 当前帧隐态，$\theta_{\mathrm{MTP}}$ 为 5 层 MTP 残差预测子网参数。

**15 秒核心账本（语气保距 + 双脑异步打断错位）**：① 线性混合 $\mathbf{c}_i = \alpha\mathbf{h}_i^{\mathrm{think}} + (1-\alpha)\mathbf{e}_{\mathrm{txt}}$（`E06-09`）中，真诚与反讽同说“行啊，那你可真棒！”时隐态间距为 `2`——传统级联（$\alpha=0$）把整句压成纯文本，间距塌为 **`0`**，旁路直连（$\alpha=0.5$）保留间距 **`1`**；试听 Audio Pack v2 [`sarcasm_zh_ironic.wav`](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav)（3.14 s，`-18.0 dBFS`，低沉降调 $f_0$ 中位 `139 Hz` + `360 ms` 冷停顿，播放前请调低音量）可亲耳体会纯文本瓶颈究竟抹掉了什么；截断反向梯度（`detach()`）则隔绝发声梯度污染大脑。② 因 Thinker 写字远快于 Talker 播音，队列会超前缓存 3～4 个字：若在第 `240 ms` 被用户打断，大脑以为已说到第 `5` 字，扬声器实际刚播完第 `2` 字，必须把实际截断位回写给大脑（详见第 9～10 章）。

![图 6-ARCH-3：Qwen2.5 到 Qwen3.5-Omni 三代 Thinker–Talker 旗舰演进架构](../figures/svg/svg_arch_ch06_qwen_omni_evolution_25_to_35.svg)

*图 6-ARCH-3 纵览 Qwen2.5 → Qwen3 → Qwen3.5-Omni 三代 Thinker–Talker 架构演进：横跨听视前端帧率与 TMRoPE 挂钟、Thinker 稠密到稀疏 MoE 再到 `3:1` Gated DeltaNet + Engram，以及 Talker 滑窗 DiT 到 MTP + Code2Wav 与 `detach()`/ARIA 隔离控制。*

**三代 Thinker–Talker 旗舰 1-2-1 架构解剖**：

- **一条演进主线**：三代架构沿着“**前端降帧拉长挂钟、大脑稀疏且锁死长窗显存、小脑去掉多步扩散实现毫秒直出**”协同演进。
- **两组关键跃迁**：① **前端与主干的显存破墙**——输入声学帧率由 `25 Hz`（Whisper + `40 ms` 连续分块 TMRoPE）逐代压至 `12.5 Hz`（AuT + `80 ms` 交错 TMRoPE，跨 `47 min`）与 `6.25 Hz`（`160 ms` 帧 + `256K` 窗，后续 3.8 扩至 FOA 空间 AuT）；Thinker 则从 7B 稠密 GQA 跃至 `30.5B-A3.3B` 稀疏 MoE（128 选 8 活跃 11%），再至 `3:1` Gated DeltaNet 定长黑板省 `75%` KV 缓存并辅以 Engram 静态查表。② **桥接隔离与发声加速**——桥接从顶层隐态升级为“离散词 + 底层特征旁路”配 `detach()` 梯度隔离与 ARIA 动态交错，发声端从首包约 `1,040 ms` 的 50 Hz 滑窗 DiT + BigVGAN 跃迁至 `234 ms` 首包的 `CB0` + 5L MTP + 因果卷积 Code2Wav，并将打断截断位精确回写大脑。
- **一句选型边界**：开源自托管优先 `Qwen3-Omni-30B-A3B`（Apache-2.0，单卡 80 GiB 可跑），超长多小时连续视听交互则需依赖 `3:1` 混合线性骨干或闭源长窗服务。

![图102 Qwen3-Omni 稀疏 MoE Thinker–Talker 全模态架构流（离散文本与底层多模态特征直连）](../figures/fig102_concept_thinker_talker_qwen3.png)

图 102 汇总了 Qwen3-Omni 的完整数据流：AuT (`12.5 Hz`) 与 Qwen3-VL 视觉编码器（基于 SigLIP2-So400m 初始化，`~543M`）经 `80 ms` 交错 TM-RoPE 汇入 Thinker (`30.5B-A3.3B`)，沿蓝虚线（离散词）与绿实线（底层特征）驱动 Talker (`3B-A0.3B`) → 5L MTP → 因果卷积 Code2Wav 直出 `24 kHz` 波形，官方表 2 估得单路冷启首包 `234 ms`。双脑解耦的开源代表还涵盖分阶段冻结主干的 **Freeze-Omni** / **LLaMA-Omni 2**、支持长音频与双分辨的 **Fun-Audio-Chat**（Apache-2.0）/ **MGM-Omni**，以及端侧 9B 主动全双工的 **MiniCPM-o 4.5**（SigLIP 2 + Whisper-medium + Qwen3-8B + CosyVoice2，Apache-2.0）。

<a name="sec-6-3-2"></a>

### 6.3.2 3D 时间对齐位置编码（TMRoPE）

1D RoPE 只数序列下标：一段 2 秒画面（`2 fps, 16×16`）占 `1,024` 格，同期 `25 Hz` 音频仅占 `50` 格，先排画再排声会把同一毫秒的声画硬撕开 `500+` 格。**3D TMRoPE** 把 $d_h=128$ 维（64 根不同转速的 2D 旋转指针，角频率 $\theta_j = B_{\mathrm{rope}}^{-2j/d_h},\ B_{\mathrm{rope}}=10^4$）切分给“时间、画面高、画面宽”三块表盘（如 Qwen2.5 `[16, 24, 24]`），并让所有模态共用一块物理挂钟 $\Delta t_{\mathrm{tick}}$：

$$
\begin{aligned}
\mathbf{R}_{\Theta}(\mathbf{p}) = \operatorname{diag}\!\Big(
&\mathbf{R}_{\Theta^{(t)}}(p_t)_{[32\ \mathrm{dims}]},\;
\mathbf{R}_{\Theta^{(h)}}(p_h)_{[48\ \mathrm{dims}]}, \\
&\mathbf{R}_{\Theta^{(w)}}(p_w)_{[48\ \mathrm{dims}]}\Big) \in \mathbb{R}^{128 \times 128}
\end{aligned} \tag{6-20}
$$

式中 $\mathbf{R}_{\Theta^{(t)}}, \mathbf{R}_{\Theta^{(h)}}, \mathbf{R}_{\Theta^{(w)}}$ 依次为时间、高度与宽度三轴的分块对角旋转矩阵，合计构成 128 维单头旋转变换。三模态按统一挂钟（加起始偏移 $p_0$ 紧接前序系统提示防撞号）赋值坐标 $\mathbf{p}=(p_t, p_h, p_w)$：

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

其中 $t_{\mathrm{c}}$ 为物理时间戳，$\Delta t_{\mathrm{tick}}$ 为统一挂钟步长，$p_0$ 为音视频起始偏置，$(r, c)$ 为图像块行列索引。**15 秒纯整数心算**：取 `40 ms` 挂钟，第 `1.0 s` 处时间刻度 $p_t = 1000/40 = \mathbf{25}$。音频坐标为 `(25, 25, 25)`，同期画面第 4 行第 8 列图像块坐标为 `(25, 4, 8)`——按三维相对内积（见下折叠式 6-22），两者时间轴相对位移 $\Delta p_t = 25 - 25 = \mathbf{0}$，旋转阵退化为单位阵（零相位漂移），而 1D RoPE 却把两者硬撕 `537` 格（`E06-11`）。

**实景 3D TMRoPE `(t, h, w)` 三坐标填表（8 词文本 + 2 秒 2 fps 视频 4 帧 + 25 Hz 音频 50 帧，挂钟 `40 ms`）**：前置 8 词文本占坐标 `(0,0,0)` 至 `(7,7,7)`，故音视频起偏 $p_0 = 8$；2 秒内 4 帧视频落在 $t_c \in \{0.0, 0.5, 1.0, 1.5\}\ \mathrm{s}$（设每帧 $4\times 4$ 块，$r,c \in \{0..3\}$），同期 50 帧音频按每帧 `40 ms` 推进 $k = 0..49$（可配合实听 CC0 真实陶瓷非洲鼓 0 ms 对齐序列 [`av_sync_0ms.wav`](../assets/audio/v2/scenes/av_sync_0ms.wav)，3.60 s，`-18.0 dBFS`，每 `500 ms` 击打一次与 `2 fps` 视觉帧严密锁拍，播放前请调低音量）：

| 物理时刻 $t_c$ | 时间刻度 $p_t = \lfloor t_c/0.04 \rfloor + 8$ | 文本轨 `(t, h, w)` | 视频轨（2 fps，4 帧，$r,c \in \{0..3\}$） | 音频轨（25 Hz，50 帧，$k=0..49$） | 音画时间差 $\Delta p_t$ |
|---|---:|---|---|---|---:|
| 前置提示 | $0 \sim 7$ | `(0,0,0)`～`(7,7,7)`（8 词） | — | — | — |
| `0.00 s`（第 1 帧） | **`8`** | — | 第 0 帧：`(8, r, c)` | 帧 $k=0$：`(8, 8, 8)` | **`0`** |
| `0.50 s`（第 2 帧） | **`20`** | — | 第 1 帧：`(20, r, c)` | 帧 $k=12$：`(20, 20, 20)` | **`0`** |
| `1.00 s`（第 3 帧） | **`33`** | — | 第 2 帧：`(33, r, c)` | 帧 $k=25$：`(33, 33, 33)` | **`0`** |
| `1.50 s`（第 4 帧） | **`45`** | — | 第 3 帧：`(45, r, c)` | 帧 $k=37$：`(45, 45, 45)` | **`0`** |
| `1.96 s`（末音帧） | `57` | — | （下一帧待 `2.00 s`） | 帧 $k=49$：`(57, 57, 57)` | 音频顺延至 `57` |

查表立见：无论每帧画面切成 16 块还是 256 块，同期视频块与音频帧的时间坐标 $p_t$ 永远钉在同一刻度上（$\Delta p_t = 0$），彻底根治 1D 序号撕裂；而视频内部各图像块仍靠 $(r, c)$ 保住二维空间拓扑。

两个关键架构追问：① **为何音频取 `(p_t, p_t, p_t)` 而非 `(p_t, 0, 0)`？** 写零会浪费 75% 旋转维；沿对角线既让纯音频精确退化为满容量 1D RoPE，又保住音画 $\Delta p_t=0$。② **为何 Qwen2.5 连续分块 `[16, 24, 24]` 刚过 `2.18 s` 就绕回，Qwen3 改发牌交错 `[24, 20, 20]` 却跨逾 `47 min`？** 连续分块把最快的 16 根“秒针”全给了时间轴，最慢一根周期仅 `54.4` 格（`× 40 ms ≈ 2.18 s`）；发牌交错把尾部最慢“时针”轮流发给三轴，配 `80 ms` 钟与 `12.5 Hz` AuT 1:1 锁相并取消 2 秒硬分块，直接把时间波长拉长上千倍。此外 `floor` 量化误差 `[0, 40) ms` 正落在广播音画同步容忍窗（EBU R37 `[-60, +40] ms`）内。

<details data-pdf-mode="open-compact">
<summary>推导证明：3D TMRoPE 一维退化与三维相对平移不变性（式 6-22，E06-10）</summary>

将查询与键按三轴切分为 $\mathbf{q}=(\mathbf{q}^{(t)},\mathbf{q}^{(h)},\mathbf{q}^{(w)})$ 与 $\mathbf{k}=(\mathbf{k}^{(t)},\mathbf{k}^{(h)},\mathbf{k}^{(w)})$，由二维旋转正交相加律 $\mathbf{R}_2(\phi)^\top \mathbf{R}_2(\psi) = \mathbf{R}_2(\psi - \phi)$ 得：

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

内积仅依赖相对偏移 $\mathbf{p}_k - \mathbf{p}_q$；纯文本 `(n, n, n)` 精确退化为 1D RoPE（`E06-10`）。

</details>

![图21 Qwen2.5-Omni 基准：3D TMRoPE 40 ms 物理时钟四轨对齐与 mrope_section 16-24-24 波长谱分配](../figures/fig21_ch04_tmrope_40ms_timeline.png)

![图103 3D TMRoPE 三轴坐标立方体、2 秒交错协议与 1D 序号错位对比](../figures/fig103_concept_tmrope_3d_cube.png)

图 21 与图 103 共同展示了 3D TMRoPE 的两层核心机制：四轨按物理挂钟统一刻度、文本与音频沿对角线推进而视频帧垂直切穿时间轴，右栏波长谱则直观揭示连续分块与发牌交错的三轴频段差异。

<a name="sec-6-3-3"></a>

### 6.3.3 双系统 KV 缓存显存预算：为什么必须走向混合线性注意力？

解耦双系统需同时托管 Thinker ($T$)、Talker ($S$) 与滑窗编码器 ($E$) 三份状态。在并发 $B$、单元素字节 $b$（BF16 为 `2 B`）下，总 KV 字节开销为：

$$
\begin{aligned}
M_{\mathrm{KV}}^{\mathrm{omni}}
&= 2 L_T B H_{\mathrm{kv}}^{(T)} S_{\mathrm{think}} d_h^{(T)} b
+ 2 L_S B H_{\mathrm{kv}}^{(S)} S_{\mathrm{talk}} d_h^{(S)} b \\
&\quad + 2 L_E B H_{\mathrm{kv}}^{(E)} S_{\mathrm{win}} d_h^{(E)} b
\end{aligned} \tag{6-23}
$$

**15 秒显存账本（`E06-12`）**：48 层 Thinker（$H_{\mathrm{kv}}=4, d_h=128$）单 token 占 `96 KiB`；纯语音（`16 tok/s`）1 小时累计三项合计 **`6.61 GiB`**（其中编码器滑窗仅占常量 `15.6 MiB`）。一旦叠加 `2 fps` 视频（每帧 64 token，即 `+128 tok/s`），Thinker 写入速率飙升 **`9×`**（`16 → 144 tok/s`），单路 10 分钟显存冲至 **`8.15 GiB`**，8 路并发瞬间击穿单卡——这直接催生了 §6.4.3 的定长磁力黑板。

<a name="sec-6-3-4"></a>

### 6.3.4 失效边界

双系统存在声学反馈盲区：若不把 Talker 被打断时的实际截断位回写给 Thinker，大脑就不知道自己刚才说到哪一字（第 9～10 章）；固定 `40 ms` 挂钟也无法分辨亚帧爆破音瞬态。

---

<a name="sec-6-4"></a>

## 6.4 稀疏 MoE、Gated DeltaNet 定长磁力黑板与开源全模态生态

<a name="sec-6-4-1"></a>

### 6.4.1 稀疏 Top-$k$ MoE 路由、活跃参算术与 Engram 查表分离

把千亿稠密前馈网络拆成 $E$ 个专科专家，每步仅由路由器 $\mathbf{W}_r$ 挑出概率前 $k$ 项 $\mathcal{S}_k(\mathbf{x}_i)$ 做局部重归一化并求和（现代 SwiGLU 单专家参数 $3 d d_{\mathrm{ff}}$）：

$$
\begin{aligned}
\tilde{g}_{i,e}
  &= \frac{p_{i,e}}{\sum_{j \in \mathcal{S}_k(\mathbf{x}_i)} p_{i,j}}, \\
\mathbf{y}_i
  &= \sum_{e \in \mathcal{S}_k(\mathbf{x}_i)}
     \tilde{g}_{i,e}\,\mathrm{FFN}_e(\mathbf{x}_i)
\end{aligned} \tag{6-24}
$$

式中 $p_{i,e}$ 为路由器对专家 $e$ 的概率打分，$\mathcal{S}_k(\mathbf{x}_i)$ 为当前步选中的前 $k$ 专家集，$\tilde{g}_{i,e}$ 为局部重归一化门控权重。为防路由器只宠少数“熟手专家”，Switch 均衡辅助损失把不可微硬派发占比 $f_e$ 乘上可微软概率均值 $P_e$（拥挤专家受更强梯度压制，均匀时恰为 `1`，塌缩至单专家趋近 $E$，`E06-13`）；理想 FFN 活跃比与加速比如下：

$$
f_e = \frac{1}{k N}\sum_{i=1}^{N}\mathbb{I}\!\left[e \in \mathcal{S}_k(\mathbf{x}_i)\right], \quad
P_e = \frac{1}{N}\sum_{i=1}^{N} p_{i,e}, \quad
\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e P_e \tag{6-25}
$$

其中 $f_e$ 为批内 $N$ 个样本实际分派到专家 $e$ 的比例，$P_e$ 为对应路由概率均值，$\mathcal{L}_{\mathrm{aux}}$ 为均衡惩罚项。

$$
\rho_{\mathrm{FFN}} = \frac{k}{E}, \qquad \mathrm{Speedup}_{\mathrm{FFN}} = \frac{E}{k} \tag{6-26}
$$

式中 $k$ 与 $E$ 分别为单步激活专家数与总专家数，$\rho_{\mathrm{FFN}}$ 与 $\mathrm{Speedup}_{\mathrm{FFN}}$ 分别为前馈层理论活跃比和加速倍数。

**旗舰活跃参对比与 Engram 外挂查表**：`Qwen3-Omni Thinker`（48L, $E=128$, Top-8，`E06-14`）总参 `30.5B`、单步活跃 **`3.35B`**（`11.0%`，理想 FFN 加速 `16×`）；`Qwen3.8-Omni-Flash` 在 `125B` 主干（活跃 **`~6.0B`**）之外再挂 **`51.2B` Engram 静态查表记忆**——遇到高频实体 N-gram 时经多哈希 $O(1)$ 查表取回记忆向量并门控加回残差，全程零稠密矩阵乘，计算活跃比压至总存储的 **`3.41%`**。

![图23 稠密与稀疏 MoE 全模态旗舰的总参/激活参柱图及静态显存对激活参权衡散点图](../figures/fig23_ch04_moe_active_params.png)

图 23 标示出稀疏 MoE 跃入右下低延迟甜点的同时，也亮出两道部署红线：① 整包全量权重仍须驻留显存（`Qwen3-Omni` 整包 `~35.3B` BF16 裸重 `65.75 GiB`）；② 高并发批次 $B$ 下，至少唤醒一次的专家期望占比为 $1-(1-k/E)^B$——在 $E=128, k=8$ 时，$B=1$ 仅搬 `6.25%` 专家，但 $B=64$ 飙至 **`98.4%`**，大批次几乎退化为全量专家搬运。

<a name="sec-6-4-2"></a>

### 6.4.2 Qwen-Omni 四代演进：从稠密到 MoE + Gated DeltaNet + Engram

Qwen-Omni 四代依次解开前端、主干与声码三道瓶颈：用 2,000 万小时原生 **AuT** 取代 Whisper、用稀疏 MoE + 5L MTP + **Code2Wav**（一步 $1{,}920\times$ 因果卷积，详推见[第 3 章 §3.5.4](03_neural-codecs-tokenizers.md#sec-3-5-4)）取代滑窗 DiT，再演进至 `3:1` 混合线性骨干与 1M 窗口微块稀疏注意力 **QSA**：

| 维度 | Qwen2.5-Omni (`2503.20215`) | Qwen3-Omni (`2509.17765`) | Qwen3.5-Omni (`2604.15804`) | Qwen3.8-Omni-Flash (`2609.25611`) |
|---|---|---|---|---|
| **开放性** | 7B Apache-2.0 / 3B NC | 开源 Apache-2.0（含 Captioner） | 闭源 API（公开报告） | 闭源 API（`flash` / `flash-realtime`） |
| **参数规模** | 7B 稠密（整包 ~11B） | 30.5B-A3.3B（整包 ~35.3B） | 混合 MoE，256K 上下文 | **`125B` / `~6B` 活跃 + `51.2B` Engram** |
| **音视前端** | Whisper(25 Hz) + ViT | AuT(12.5 Hz) + Qwen3-VL 视觉编码器（基于 SigLIP2-So400m 初始化，~543M） | AuT **6.25 Hz (160 ms)** | 通用 AuT + FOA 空间 AuT |
| **主干与声码** | 全 GQA · 40 ms $\to$ DiT | MoE · 80 ms 交错 $\to$ Code2Wav | 3:1 Gated DeltaNet + ARIA | **Gated DeltaNet + QSA** + 1M 窗口 |

<a name="sec-6-4-3"></a>

### 6.4.3 `[★★ 进阶选读]` Gated DeltaNet 定长磁力黑板与 ARIA

标准 Softmax 注意力像不断加页的笔记本，显存随对话时长线性膨胀。去掉 Softmax 指数后，矩阵结合律把标量内积 $(\mathbf{k}_\tau^\top\mathbf{q}_t)$ 翻成定长矩阵外积累加 $\mathbf{S}_t = \sum_{\tau \le t}\mathbf{v}_\tau\mathbf{k}_\tau^\top \in \mathbb{R}^{d_v \times d_k}$，显存彻底与步数脱钩：

$$
\begin{aligned}
\mathbf{o}_t
  &= \sum_{\tau \le t} \mathbf{v}_\tau (\mathbf{k}_\tau^\top \mathbf{q}_t) \\
  &= \left(\sum_{\tau \le t} \mathbf{v}_\tau \mathbf{k}_\tau^\top\right)\mathbf{q}_t
   = \mathbf{S}_t \mathbf{q}_t
\end{aligned} \tag{6-27}
$$

式中 $\mathbf{k}_\tau, \mathbf{v}_\tau, \mathbf{q}_t$ 分别为键、值与查询向量，$\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 为定长累积状态矩阵，$\mathbf{o}_t$ 为当前步线性注意力输出。朴素累加只写不擦会把同一地址糊成串音。**Gated DeltaNet**（`arXiv:2412.06464`）引入全局淡化门 $\alpha_t \in [0,1]$ 与沿单位地址键 $\mathbf{k}_t$（$\Vert \mathbf{k}_t\Vert _2 = 1$ 防回读系数负向爆炸）的定向擦写步长 $\beta_t \in [0,1]$，先全局淡化再按“新值减淡化旧值”差额原地覆写：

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

其中 $\alpha_t$ 控制历史状态全局淡化，$\beta_t$ 控制沿单位地址键 $\mathbf{k}_t$ 擦除旧值并写入新值 $\mathbf{v}_t$ 的步长。**15 秒纯整数心算**：取 $2\times 2$ 黑板 $\mathbf{S}_{t-1}=\begin{bmatrix}2 & -1 \\ 4 & 3\end{bmatrix}$，槽 1 存“北京” `[2, 4]`、槽 2 存“明天” `[-1, 3]`。把槽 1（$\mathbf{k}_t=[1,0]^\top$）覆写为“上海” $\mathbf{v}_t=[5,-2]^\top$：老式加性累加直接把槽 1 糊成 `[7, 2]`；Gated DeltaNet 取 $\alpha=\beta=1$ 时先算差额 `[5,-2] - [2,4] = [3,-6]` 加回，槽 1 精准变为 **`[5, -2]`**，正交槽 2 保持 **`[-1, 3]`** 零串音（`E06-16`）。

<details data-pdf-mode="open-compact">
<summary>推导证明：Delta 纠偏分配律等价与正交键隔离（式 6-29）</summary>

展开式 (6-28) 得全局衰减、定向擦除与写入三项，右乘 $\mathbf{k}_t$ 直接验出单位模长 $\|\mathbf{k}_t\|_2=1$ 的必要性：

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

当 $\alpha_t=\beta_t=1$ 且 $\|\mathbf{k}_t\|_2=1$ 时旧值精确归零；对任意正交键 $\mathbf{k}_t^\top\mathbf{k}_\perp=0$ 满足 $\mathbf{S}_t\mathbf{k}_\perp=\alpha_t\mathbf{S}_{t-1}\mathbf{k}_\perp$ 零串音。

</details>

**为何必须采用 `3:1` 混合骨干？** $d_k$ 维空间里两两正交的槽位上限恰好是 $d_k$ 个；一旦长对话话题数超过 $d_k$，斜向键碰撞在几何上不可避免。**Qwen3.5-Omni** 与 **ZONOS3** 由此每 4 层排 **3 层 Gated DeltaNet + 1 层全 Softmax GQA**，用 75% 线性层锁显存、25% 全注意力保大海捞针精确检索，其总状态显存预算为：

$$
\begin{aligned}
M_{\mathrm{KV}}^{\mathrm{hyb}}(S)
  &= \frac{1}{4} \cdot 2 L B H_{\mathrm{kv}} S d_h b \\
  &\quad + \frac{3}{4} \cdot L B H_{\mathrm{lin}} d_v d_k b_{\mathrm{state}}
\end{aligned} \tag{6-30}
$$

式中 $L, B, S$ 分别为总层数、并发路数与序列长度，$H_{\mathrm{kv}}, H_{\mathrm{lin}}$ 为全注意力与线性头数，$b, b_{\mathrm{state}}$ 为对应元素字节数。在 48 层骨干（单层 GQA `2 KiB/tok`，单层 FP32 DeltaNet 恒占 `1 MiB`）上，过 **`512` token**（约 `32 s`）线性层即反超省显存；推至 `256k` 上下文时，单路状态显存由全 GQA 的 **`24.0 GiB`** 骤降至 **`6.04 GiB`**（36 层线性态合计仅 `36 MiB`，狂省 **`74.9%`**，`E06-16`）。

![图 6-SVG-2 Gated DeltaNet 定长磁力黑板原地覆写与 3:1 混合骨干层叠图](../figures/svg/svg_ch06_gated_deltanet.svg)

![图152 3:1 Gated DeltaNet 与全注意力混合骨干拓扑及定长状态覆写递推机理](../figures/fig152_concept_hybrid_deltanet_kv_budget.png)

![图22 8 路并发长对话下 MHA、双路全注意力 GQA、Moshi 4 分钟滑窗与 3:1 混合线性注意力的显存增长及 30 分钟构成分解](../figures/fig22_ch04_dual_kv_memory.png)

图 6-SVG-2、图 152 与图 22 从机制到 8 路并发压测形成闭环：双路全 GQA 在第 24 分钟冲破 `24 GiB` 红线，而 `3:1` 混合骨干跑满 60 分钟仍低于 `15 GiB`（30 分钟显存从 `29.33 GiB` 压到 `7.54 GiB`）。

为克服固定 `1:2` 交错在数字段抢跑或慢语速长尾堆积，[Qwen3.5-Omni 的 ARIA](https://arxiv.org/html/2604.15804v1#S2.SS4) 每步试探“再多吐 1 帧语音是否超过全局音文比 $R_{\mathrm{global}}$”——不超吐语音、一超补文字（`E06-17` 消除数字超调并把慢速尾帧从 `47` 压到 `5`）：

$$
\begin{aligned}
\frac{N_{\mathrm{sp}}(\mathrm{prefix}) + 1}{N_{\mathrm{txt}}(\mathrm{prefix})}
  \le \frac{N_{\mathrm{sp}}^{\mathrm{total}}}{N_{\mathrm{txt}}^{\mathrm{total}}}
  = R_{\mathrm{global}}
\end{aligned} \tag{6-31}
$$

其中 $N_{\mathrm{sp}}(\mathrm{prefix}), N_{\mathrm{txt}}(\mathrm{prefix})$ 为当前前缀已产出的语音与文本步数，$R_{\mathrm{global}}$ 为整句目标音文比。

此外，[Qwen3.8-Omni-Flash](https://arxiv.org/html/2609.25611v1#S2.SS1) 配独立 **Spatial AuT** 读取一阶全景声（FOA）保留声源方向相位（见[第 18 章 `E18-08`](../exercises/ex18_spatial-array-enhancement-bridge.md#e18-08)）。

<a name="sec-6-4-4"></a>

### 6.4.4 `[★★ 进阶选读]` 时频块聚合（Patching）原理

当音频编解码帧率高于 `12.5 Hz` 且码本较深（如 `25 Hz × 8` 层 = `200 tok/s`）时，除了错位排布与深度子网，还有一条高度通用的架构原语——**时频块聚合（Patching）**：在主干入口前加一层轻量块编码器，一口气把连续 $P$ 帧、每帧 $Q$ 层共 $P \times Q$ 个声学码元揉成 **1 个宏时间步**送入大主干；生成时再由块解码器以主干隐态为条件，在块内因果还原全部 $P \times Q$ 个码元。

**15 秒纯整数心算**：取 $P=4$ 帧、$Q=8$ 层码本（如 **MiMo-Audio**，`arXiv:2512.23808`，Apache-2.0，将 `25 Hz × 8` 压为 `6.25 Hz` 宏步以对齐文本密度）。相对全展平，序列长度缩短 $P \times Q = \mathbf{32\times}$，二次自注意力开销暴降 $32^2 = \mathbf{1{,}024\times}$（`E06-05`），借超 1 亿小时预训练甚至涌现出免改权重的**音频上下文学习（Audio ICL）**。其结构性代价同样明确：入口必须攒满 $P$ 帧才能产出首块（`25 Hz` 下固有 `160 ms` 攒块底限），不适合 `< 100 ms` 极速抢话。

<details data-pdf-mode="open-compact">
<summary>推导证明：通用时频块聚合（Patching）两级编解码分解（式 6-32，以 MiMo-Audio P=4, Q=8 为例）</summary>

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

块编码器 $\mathrm{PatchEnc}$ 将块内 32 个码元融合池化并经 $\mathbf{W}_{\mathrm{up}}$ 升维至 $d_{\mathrm{llm}}$；生成期由因果块解码器 $\mathrm{PatchDec}$ 依据主干隐态 $\mathbf{h}_m$ 与块内因果前缀 $\mathbf{C}_{m,\mathrm{causal}}$ 逐一还原全部码元。

</details>

<a name="sec-6-4-5"></a>

### 6.4.5 开源全模态主力图谱（架构精确拆分）

下表按“端侧模块化 / 实时双工 / 稀疏云端 MoE”精炼列出主力开源代表（严区分专用编码器与原生早融合；端侧模块化主干谱系 `ARCH-36` 与完整 268 仓许可归口 [`HB-02 §5`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-5) 与 [`ecosystem.html#tab-license`](../site/ecosystem.html#tab-license)）：

| 开源主力模型 | 许可 / 规模 | 核心架构特征（区分编码器 vs 早融合） | 输出模态 |
|---|---|---|---|
| **Gemma 4 E2B / E4B** | Apache-2.0 · E2B/E4B | 专用 Conformer 音频编码器（$\le 30\ \mathrm{s}$） | 文本 |
| **Gemma 4 12B Unified** | Apache-2.0 · 12B | 无独立音频编码器的**原生早融合**（`26B/31B` 无音频） | 文本 |
| **MiniCPM-o 4.5** | Apache-2.0 · 9B | SigLIP 2 + Whisper + Qwen3-8B + CosyVoice2 全双工 | 文 + 语音 |
| **Phi-4-Multimodal** / **LFM3-Omni-2B** | MIT / LFM Open · 5.6B / 2B | 多模态 LoRA + `12.5 Hz` / 门控短卷积 + GQA | 文本 / 文+音 |
| **Sophon-Realtime v2** | Apache-2.0 · 27B + 2B | 同权重统一轮次/思考/答句（`2612.12517`） | 文 + 语音 |
| **Zyphra ZONOS3-Small** | Apache-2.0 · 61B/3.9B | 48L Gated DeltaNet + Global Attn + `44.1 kHz` ZAC 1 | 文 + 音 + 工具 |
| **Qwen3-Omni-30B-A3B** | Apache-2.0 · 30.5B/3.3B | Thinker–Talker MoE + 5L MTP + Code2Wav（含 Captioner） | 文 + 语音 |
| **Ming-3.0-audio-flash / LongCat-Flash-Omni** | MIT / CC BY · 126B / 560B-A27B | 跨模态双平衡稀疏 MoE / 零算力捷径 MoE | 文 + 语音 |

> **架构避坑注**：Meta Llama 4（109B/400B-A17B）开源权重仅含早融合图文、**不含原生音频**（Meta 实时语音已转至闭源 Muse 品牌）；纯音频理解主力如 `MiDashengLM` 归口第 7 章。

<a name="sec-6-4-6"></a>

### 6.4.6 失效边界

稀疏 MoE 单卡部署仍须容纳全量权重（见 §6.5.2 显存坑），且高并发 $B \ge 64$ 时路由并集触发近全量专家搬运；时频块聚合（$P=4$）存在 `160 ms` 攒块底限，不适用极速交互。

---

<a name="sec-6-5"></a>

## 6.5 商业前沿规律、显存量化红线与工程选型可行域

<a name="sec-6-5-1"></a>

### 6.5.1 商业全模态两条稳定规律与前沿格局图

跨越具体厂商版本与定价波动，商业实时音视频系统沉淀出两条稳定架构规律：① **前台快声与后台异步任务解耦**（把“首声开口时间”与“复杂工具/推理交付时间”彻底拆开）；② **计费与运行时向高命中隐式缓存与按秒包干收敛**，配合原生主动视听全双工。截至 `2026-12-25`，主流云端阵营由 Google `gemini-live-1/duplex-1`、OpenAI `gpt-live-1.2`、Meta `Muse Realtime Voice`、Alibaba `Qwen3.8-Omni-Flash-Realtime`、Amazon `Nova 2.5 Sonic`、xAI `Grok Voice 3.0` 与 Mistral `Voxtral 3.1` 构成；具体 8 家商业 API 价目、边界与停服档案（如 Hume EVI 关停、Anthropic/DeepSeek 公开 API 音频边界）已统一迁至课程站 [`ecosystem.html#tab-pricing`](../site/ecosystem.html#tab-pricing) 与 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) 集中维护。

<!-- ECOSYSTEM_SLICE: ch06 max=5 -->

![图24 2026-12 开源与闭源全模态旗舰在音频理解交互及音视频同步基准上的双面板前沿格局](../figures/fig24_ch04_omni_model_landscape.png)

图 24（青绿圆点开源、蓝色三角闭源，两栏均右上更优）给出清晰选型分界：左图纯语音交互侧，开源 `Qwen3-Omni-30B-Think` 在 `VoiceBench` 达 `88.8` 逼近闭源（但虚箭头提示直觉题 `Instruct 77.5% → Think 75.4%` 存在过度思考折损）；右图复杂实时音视频时空同步仍由闭源旗舰领跑，端侧 9B `MiniCPM-o 4.5` 则已在 `Daily-Omni` 跨过 `80%`。

<a name="sec-6-5-2"></a>

### 6.5.2 工程选型可行域判定与 80 GiB 单卡显存避坑

工程拍板应先用显存 $V(m)$、首包 $L_{\mathrm{TTFA}}(m)$、最长音频 $H_{\mathrm{aud}}(m)$ 与商用四层许可 $\mathrm{Lic}(m) \models \mathcal{C}_{\mathrm{biz}}$ 四道硬约束做可行域交集（`E06-18`）：

$$
\begin{aligned}
\mathcal{F}(\mathrm{req}) = \Big\{ m \in \mathcal{M} \;\Big|\;
  &V(m) \le V_{\max} \;\wedge\; L_{\mathrm{TTFA}}(m) \le L_{\max} \\
  &\wedge\; H_{\mathrm{aud}}(m) \ge H_{\min}
   \;\wedge\; \mathrm{Lic}(m) \models \mathcal{C}_{\mathrm{biz}} \Big\}
\end{aligned} \tag{6-33}
$$

式中 $\mathcal{M}$ 为候选模型池，$V_{\max}, L_{\max}, H_{\min}$ 分别为单卡显存、首包延迟与最长音频硬约束，$\mathcal{C}_{\mathrm{biz}}$ 为商用四层许可合规要求。

**15 秒 80 GiB 单卡显存算账（切忌只看活跃参数！）**：稀疏 MoE 的激活参数极小，但**推理前必须把全部专家权重装进显存**。以 `ZONOS3-Small`（总参 `61B`、活跃仅 `3.9B`）为例，BF16 每参数 2 字节，裸权重高达 $61 \times 10^9 \times 2 / 2^{30} \approx \mathbf{113.6\ \mathrm{GiB}}$——**完全塞不进 80 GiB 单卡**！单张 80 GiB 卡部署必须按 GPU 架构严格分流量化：

- **`A800 / A100 (sm_80)`**：硬件不支持原生 FP8，单卡部署 `ZONOS3-Small` 必须选用 **`W4A16` 或 `W8A16` Marlin** 量化（`W4A16` 裸重约 `~31 GiB` 留足长上下文 KV 空间；`W8A16` 裸重约 `~57 GiB` 留约 `~23 GiB`）；
- **`H100 / H200 (sm_90)`**：硬件原生支持 **`FP8`** 且单卡显存达 `80 GiB` 及以上，可将 `ZONOS3-Small` 裸重压至 **`~57 GiB`** 单卡平稳落盘；
- **`RTX 4090 (sm_89)`**：架构同样支持原生 **`FP8`**，但单卡仅 `24 GiB` 显存，**塞不下 `~57 GiB` 的 `ZONOS3-Small`**，需多卡张量并行切分或改选更轻量的 `Mini` 档模型；
- **`Qwen3-Omni-30B-A3B`**：整包约 `35.3B`，BF16 裸重约 **`65.75 GiB`**，80 GiB 单卡无需量化即可运行，但仅余 `14.25 GiB` 给 KV 与运行时，高并发仍建议主干量化（详推见[第 14 章](14_streaming-serving-edge.md)）。

| 工程场景画像 | 核心硬约束 | 推荐路线与代表模型 | 单卡显存与架构避坑提醒 |
|---|---|---|---|
| **端侧离线全模态** | 4-bit 权重约 `6.5 GiB`、含双脑 KV 运行态约 `10–12 GiB`（适配 `16 GiB` 端侧），商用开源 | **MiniCPM-o 4.5**（Apache-2.0, 9B） | 避开仅科研许可的 Qwen2.5-Omni-3B |
| **私有化低延迟客服** | 80 GiB 单卡、TTFA $\le 250\ \mathrm{ms}$、商用开源 | **Qwen3-Omni-30B-A3B** / **ZONOS3-Small** | Qwen3 BF16 裸重 `~65.75 GiB`；**`ZONOS3-Small` 总参 `61B` 在 BF16 下裸重 `~113.6 GiB` 塞不进 80 GiB 单卡**，`A800 sm_80` 禁原生 FP8 须用 **`W4A16/W8A16` Marlin**，`H100/H200` 可用 **`FP8 ~57 GiB`** 单卡落盘（`RTX 4090` 仅 `24 GiB` 须多卡或降档 `Mini`） |
| **超长会议/视频（>2h）** | 连续音频 $\ge 10\ \mathrm{h}$、256K–1M | **Qwen3.5 / 3.8-Omni API** / **gemini-live-1** | 核算隐式缓存命中率与数据出域合规 |
| **端侧短句听觉转写** | 显存 $\le 8\ \mathrm{GiB}$、音频 $\le 30\ \mathrm{s}$、仅文本 | **Gemma 4 E2B/E4B**、**Phi-4-MM** | 区分 `E2B/E4B`（专用 Conformer，$\le 30\ \mathrm{s}$）与 `12B Unified`（无编码器早融合）；`26B/31B` 与 Llama 4 无音频 |

<a name="sec-6-5-3"></a>

### 6.5.3 失效边界

闭源全模态 API 虽免多卡运维，但在数据不可出域、定制多麦阵列前端（第 18 章）或规避云服务突然停服风险时，必须保留开源自托管回退路径。

<a id="omni-mini-5"></a>

> **Omni-Mini 零 GPU 贯通站 5 / 9（Day 7 · 多流合脑）**：承接[第 5 章站 4](05_tts-speech-generation.md#omni-mini-4)，在 `codes/chapters/ch04/student/stubs.py` 补全 `todo_e04_02_delay_grid_and_causality` 与 `todo_e04_10_tmrope_3d_rotate`，运行 `.venv/bin/python -m codes.chapters.ch04.chapter04_experiments --exercise E06-02` 与 `--mode student --check-student` 验真，完成后前往[第 9 章站 6](09_full-duplex-dialogue.md#omni-mini-6)。

---

<a name="sec-6-6"></a>

## 6.6 失效边界总表与独立习题册（E06-01 ～ E06-18）

<a name="sec-6-6-1"></a>

### 6.6.1 全章核心机制失效边界速查

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代手段 |
|---|---|---|---|
| **原生早融合 vs 适配器** | 算力充裕且追求浅层音画同步 | 缺 `QK-Norm`/`z-loss` 与文本回放时梯度失配并诱发严重语音税 | 适配器拼接或 Thinker–Talker 双脑解耦 |
| **线性延迟 $\Delta_q=q-1$** | 中小深度码本（$Q \le 4$） | $Q \ge 16$ 且 `12.5 Hz` 下首帧等待 $\ge 1.28\ \mathrm{s}$ | 改深度子网（RQ / 5L MTP）或时频块聚合 |
| **Thinker–Talker + TMRoPE** | 配打断回写的实时音视频交互 | Thinker 不知 Talker 截断位成反馈盲区；`40 ms` 钟漏爆破瞬态 | 打断截断回写（第 9～10 章）或加密挂钟 |
| **MoE + 3:1 Gated DeltaNet** | 低并发交互或 256k+ 长上下文 | `61B` BF16 裸重 `~113.6 GiB` 爆 80 GiB 卡；$B\ge 64$ 搬运饱和；超 $d_k$ 键碰撞 | `A800` 用 `W4A16/W8A16` Marlin + 留 1/4 全 GQA |
| **固定比例交错（1:2）** | 语速均匀的朗读语料 | 数字段语音抢跑，慢速段末尾长尾堆积 | 切换为 ARIA 自适应前缀交错 |

> **下一章接力棒（`Ch 6 → Ch 7`）**：你现在已经把“听说合脑”的统一全模态主干、三维挂钟与定长显存底座彻底搭齐（若沿 `Omni-Mini` 实时实操线，可直接跳转[第 9 章站 6](09_full-duplex-dialogue.md#omni-mini-6)接入全双工打断）。顺着概念主线前行，光把声音送进大脑还远远不够——下一章[第 7 章 · 通用音频理解、情感副语言与声学推理](07_audio-understanding-reasoning.md)将直击全模态大脑的三重感知暗礁：为何全局池化会彻底抹平事件先后，为何字面反讽会劫持情绪判定，以及为何长 `<think>` 链反而让听觉准确率越想越低。

### 配套动手微玩具与独立习题册（E06-01 ～ E06-18，共 18 题，含 CAP-06）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **18 道零 GPU 分阶练习（E06-01 ～ E06-18）**及独立系统设计大题 **`CAP-06`** 收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy06`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 06`，亲耳对比“多流 Delay Pattern 错位重影”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **打开本章完整习题与分步解析**：[第 6 章 · 多流自回归与统一全模态主干架构 · 配套习题册（18 题 + CAP-06）](../exercises/ex06_multistream-omni-architectures.md) ｜ 直达 [CAP-06 系统设计大题](../exercises/ex06_multistream-omni-architectures.md#cap-06)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E06-01` 或 `check ch06`

## 延伸阅读与核心文献

1. **多流因子分解与早融合基石**：Copet et al. (2023), *MusicGen* (`arXiv:2306.05284`); Défossez et al. (2024), *Moshi* (`arXiv:2410.00037`); Royer et al. (2025), *MoshiVis* (`arXiv:2503.15633`); Chameleon Team (2024), *Chameleon* (`arXiv:2405.09818`).
2. **单流交错与分离双头**：Zeng et al. (2024), *GLM-4-Voice* (`arXiv:2412.02612`); Huang et al. (2025), *Step-Audio* (`arXiv:2502.11946`); Wu et al. (2025), *Step-Audio 2* (`arXiv:2507.16632`); Lin et al. (2026), *StepAudio 3 Realtime* (`arXiv:2609.14005`); KimiTeam (2025), *Kimi-Audio* (`arXiv:2504.18425`).
3. **Thinker–Talker、TMRoPE 与端侧双工**：Wang et al. (2024), *Qwen2-VL (M-RoPE)* (`arXiv:2409.12191`); Wang et al. (2024), *Freeze-Omni* (`arXiv:2411.00774`); Xu et al. (2025), *Qwen2.5-Omni* (`arXiv:2503.20215`); Fang et al. (2025), *LLaMA-Omni2* (`arXiv:2505.02625`); Xu et al. (2025), *Qwen3-Omni* (`arXiv:2509.17765`); Wang et al. (2025), *MGM-Omni* (`arXiv:2509.25131`); Tongyi Fun Team (2025), *Fun-Audio-Chat* (`arXiv:2512.20156`); Cui et al. (2026), *MiniCPM-o 4.5* (`arXiv:2604.27393`).
4. **稀疏 MoE、Gated DeltaNet 与开源前沿**：Yang, Kautz & Hatamizadeh (2024), *Gated Delta Networks* (`arXiv:2412.06464`); Microsoft (2025), *Phi-4-Mini* (`arXiv:2503.01743`); Inclusion AI (2025), *Ming-Flash-Omni* (`arXiv:2510.24821`); Meituan LongCat Team (2025), *LongCat-Flash-Omni* (`arXiv:2511.00279`); Xiaomi MiMo Core Team (2025), *MiMo-Audio* (`arXiv:2512.23808`); Qwen Team (2026), *Qwen3.5-Omni* (`arXiv:2604.15804`); Gemma Team (2026), *Gemma 4* (`arXiv:2607.02770`); Qwen Team (2026), *Qwen3.8-Omni* (`arXiv:2609.25611`); Sophon Team (2026), *Sophon-Realtime v2* (`arXiv:2612.12517`); Zyphra (2026-12-22), *ZONOS3-Small / Mini* (Apache-2.0 Release).
