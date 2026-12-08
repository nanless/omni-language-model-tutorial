# 第 4 章 多流自回归与全模态主干架构

🌐 **简体中文** ｜ [English](../chapters_en/04_multistream-omni-architectures.md)

想象一场真实的实时音视频对话：摄像头每秒送来两帧画面，麦克风每秒送来数十个声学 token，而用户开口说话的语速只有每秒三到四个文字 token。系统不仅要听懂语气、看懂画面，还要在两三百毫秒内同时输出文字思考与自然语音，而且不能因为学了说话就丢失文本推理能力。

第 2 章与第 3 章已经解决了“如何把声波压成连续特征或离散码本”的问题。本章进入第一部分的收官核心——**多流自回归与全模态主干架构**，系统回答四个决定现代 Omni 模型成败的结构性问题：多码本流如何因子分解、单流交错为何会引发词表竞争、Thinker–Talker 双系统与 3D 时间对齐位置编码（TMRoPE）如何消除“语音税”与音画错位，以及 2025～2026 年开源与商业旗舰如何在 MoE 稀疏激活、线性混合注意力与长上下文之间取得平衡。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 2b（Gate 2b）**，默认读者已完成第 0 章的注意力/GQA、KV 缓存、1D RoPE 与 RVQ/FSQ 预备知识，并阅读第 1～3 章。正文采用双轨编排：**核心主干**覆盖全部工程必修原理，首遍阅读可跳过标有 `[★★ 进阶选读]` 的小节（Qwen3.5/3.8-Omni 混合线性注意力与 MiMo-Audio 块编码涌现）；所有纯 NumPy 零 GPU 验证代码均位于 [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py)。

---

<a name="sec-4-1"></a>

## 4.1 多流自回归因子分解：展平、并行、延迟模式与 RQ-Transformer

经过第 3 章的残差向量量化（RVQ）或分离残差量化（Split-RVQ）编码后，一段时长为 $D$ 秒的音频不再是一维文本那样的单链序列，而是一个二维离散矩阵：

$$\mathbf{C} \in \prod_{q=1}^{Q}\{1,\dots,V_q\}^{T_a}, \qquad T_a = \lfloor f_r D \rfloor \tag{4-1}$$

其中 $t \in \{1,\dots,T_a\}$ 表示离散帧步，$f_r$ 为编解码器帧率（如 $12.5\ \mathrm{Hz}$ 或 $25\ \mathrm{Hz}$），$q \in \{1,\dots,Q\}$ 表示自粗到细的码本层级（$q=1$ 为语义或粗轮廓，其余逐级补细节），$V_q$ 为第 $q$ 层码表大小。

为统一描述所有单阶段多码本自回归建模方案，Copet 等人在 MusicGen（`arXiv:2306.05284`）中引入了**模式映射（Pattern Map）** $\mathcal{P}:\{1,\dots,S\} \to 2^{\{1,\dots,T_a\}\times\{1,\dots,Q\}}$，指明第 $s$ 步并行预测哪些 $(t,q)$ 坐标，从而将联合概率写为：

$$P(\mathbf{C}) = \prod_{s=1}^{S} \prod_{(t,q)\in\mathcal{P}(s)} P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{\mathcal{P}(<s)}\right) \tag{4-2}$$

式 (4-2) 揭示了多流自回归的核心矛盾：若每步只预测一个码元，上下文依赖完全精确，但序列长度膨胀 $Q$ 倍；若每步把同一帧的 $Q$ 个码元一股脑同时吐出，序列长度最短，却被迫假设同一帧内各码本条件独立，进而诱发严重的声学失真。接下来我们按五步法逐一解剖展平、并行、延迟模式与 RQ-Transformer 四种主流分解方案。

<a name="sec-4-1-1"></a>

### 4.1.1 物理与信息论直觉：步数、帧内耦合与首帧延迟的“不可能三角”

可以把 $Q$ 层 RVQ 码本想象成一支由 $Q$ 名乐手组成的室内乐队：首席乐手（$q=1$）定下当前时刻的音高与语义骨架，第二至第 $Q$ 名乐手（$q=2,\dots,Q$）依据首席刚奏出的和声填入残差细节。

如果让乐手按时间逐个轮流演奏（**展平**），每个音符都严丝合缝，但总时长拉长 $Q$ 倍；如果让 $Q$ 人戴上耳塞同时盲奏（**并行**），节拍最快却必然跑调；如果让第 $q$ 名乐手比首席晚 $q-1$ 拍入场（**延迟模式**），既保住了“听完上一层再奏下一层”的严格因果，又几乎不拉长总步数，代价只是观众必须多等 $Q-1$ 拍才能听见第一声完整和弦；如果每一拍由一位大指挥（**时间主干**）定调，再由一套极快的微观接力（**深度主干**）在同一拍内瞬间完成 $Q$ 层传接（**RQ-Transformer**），就能同时压低全局步数与首帧延迟。

<a name="sec-4-1-2"></a>

### 4.1.2 极小手算玩具例：$T_a=4,\ Q=4$ 网格与双码本互信息缺口

先看一个可纸笔复算的微型算例。设一段语音仅含 $T_a=4$ 帧、$Q=4$ 层码本，帧率 $f_r=12.5\ \mathrm{Hz}$（每帧 $80\ \mathrm{ms}$）：

1. **展平（Flatten）**：按光栅顺序 $(t,q)$ 依次展开为 $(1,1),(1,2),(1,3),(1,4),(2,1),\dots,(4,4)$，总步数 $S_{\mathrm{flat}} = 4 \times 4 = 16$ 步。因果自注意力对数为 $16 \times 17 / 2 = 136$。
2. **并行（Parallel）**：每步同时输出一整列，总步数 $S_{\mathrm{par}} = 4$ 步，注意力对数降至 $4 \times 5 / 2 = 10$，缩减为展平的 $7.35\%$。
3. **线性延迟模式（MusicGen Delay）**：令第 $q$ 层偏移 $\Delta_q = q - 1 \in \{0,1,2,3\}$，总步数 $S_{\mathrm{delay}} = 4 + 4 - 1 = 7$ 步。列出各步预测的原始帧索引 $t = s - \Delta_q$（用 `—` 表示未入场的填充槽）：

| 自回归步 $s$ | 码本 $q=1\ (\Delta_1=0)$ | 码本 $q=2\ (\Delta_2=1)$ | 码本 $q=3\ (\Delta_3=2)$ | 码本 $q=4\ (\Delta_4=3)$ | 此时刚集齐的完整帧 |
|---|---|---|---|---|---|
| $s=1$ | $t=1$ | — | — | — | 无（仅粗码本） |
| $s=2$ | $t=2$ | $t=1$ | — | — | 无 |
| $s=3$ | $t=3$ | $t=2$ | $t=1$ | — | 无 |
| $s=4$ | $t=4$ | $t=3$ | $t=2$ | $t=1$ | **$t=1$ 完整就绪** |
| $s=5$ | — | $t=4$ | $t=3$ | $t=2$ | $t=2$ 完整就绪 |
| $s=6$ | — | — | $t=4$ | $t=3$ | $t=3$ 完整就绪 |
| $s=7$ | — | — | — | $t=4$ | $t=4$ 完整就绪 |

观察 $s=4$ 这一行：模型输出 $(t=4, q=1)$、$(t=3, q=2)$、$(t=2, q=3)$ 与 $(t=1, q=4)$。此时要预测 $c_{1,4}$，它的更粗层 $c_{1,1}, c_{1,2}, c_{1,3}$ 早在 $s=1,2,3$ 就已进入历史上下文；但解码器也必须等到 $s=4$ 才凑齐第 1 帧的全部 4 个码元，因此带来 $Q-1 = 3$ 帧的额外等待。

再手算一个量化“并行独立假设到底损失多少”的 $2\times 2$ 双码本玩具分布（对应实验 `E04-03`）。设同一帧内 $c_1, c_2 \in \{0,1\}$ 具有强残差耦合，真实联合概率矩阵为 $P(0,0)=0.45,\ P(0,1)=0.05,\ P(1,0)=0.05,\ P(1,1)=0.45$。边缘分布均为 $P(c_1=0)=P(c_1=1)=0.5$ 与 $P(c_2=0)=P(c_2=1)=0.5$。

- **精确耦合分解**（展平、延迟或 RQ-Transformer）：可完美拟合 $P(c_1)P(c_2\mid c_1)$，理论最小交叉熵等于联合熵：
  $$H(c_1, c_2) = -2\times 0.45\ln 0.45 - 2\times 0.05\ln 0.05 \approx 1.018230\ \mathrm{nats}$$
  对应联合困惑度 $\mathrm{PPL}_{\mathrm{exact}} = e^{1.018230} \approx 2.7683$。
- **并行独立分解**：无论参数多大，最优并行头只能输出边缘乘积 $P_{\mathrm{par}}(c_1,c_2) = 0.5\times 0.5 = 0.25$，最小交叉熵为 $\ln 4 \approx 1.386294\ \mathrm{nats}$，对应困惑度升至 $\mathrm{PPL}_{\mathrm{par}} = 4.0000$，凭空多出 $1.386294 - 1.018230 = 0.368064\ \mathrm{nats}$（即 $0.5310\ \mathrm{bits}$）的不可消除惩罚。

<a name="sec-4-1-3"></a>

### 4.1.3 零跳步数学推导与退化极限自检

下面严格推导四类方案的精确因子分解、并行独立偏差下界以及广义延迟模式的因果充要条件。

#### 1. 展平与并行分解，及并行偏差的互信息下界

对于展平模式，令步索引 $s = (t-1)Q + q$，总步数 $S_{\mathrm{flat}} = Q T_a$，联合概率展开为：

$$P_{\mathrm{flat}}(\mathbf{C}) = \prod_{t=1}^{T_a} \prod_{q=1}^{Q} P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{<t},\, c_{t,1:q-1}\right), \qquad N_{\mathrm{attn}}^{\mathrm{flat}} = \frac{Q T_a(Q T_a + 1)}{2} \tag{4-3}$$

当 $T_a \gg 1$ 时，全局自注意力计算量按 $Q^2$ 倍急剧膨胀（$Q=8$ 时膨胀约 $64$ 倍）。若改用并行模式 $P_{\mathrm{par}}(\mathbf{C}) = \prod_{t=1}^{T_a}\prod_{q=1}^{Q} Q_{\theta}^{(q)}(c_{t,q} \mid \mathbf{C}_{<t})$，记第 $t$ 帧在给定历史 $\mathbf{C}_{<t}$ 下的真实联合分布为 $P(c_{t,1}, c_{t,2})$（以 $Q=2$ 为例，高维可直接推广为总相关性），任意可分解模型 $Q_1(c_{t,1})Q_2(c_{t,2})$ 相对真实分布的 KL 散度逐步展开如下：

$$\begin{aligned}
&D_{\mathrm{KL}}\!\left(P(c_{t,1},c_{t,2}) \,\|\, Q_1(c_{t,1})Q_2(c_{t,2})\right) \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2) \log \frac{P(c_1,c_2)}{Q_1(c_1)Q_2(c_2)} \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2) \log \left[ \frac{P(c_1,c_2)}{P(c_1)P(c_2)} \cdot \frac{P(c_1)}{Q_1(c_1)} \cdot \frac{P(c_2)}{Q_2(c_2)} \right] \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2) \log \frac{P(c_1,c_2)}{P(c_1)P(c_2)} + \sum_{c_1} P(c_1)\log\frac{P(c_1)}{Q_1(c_1)} \\
&\qquad + \sum_{c_2} P(c_2)\log\frac{P(c_2)}{Q_2(c_2)} \\
&\quad = I(c_{t,1};\, c_{t,2}) + D_{\mathrm{KL}}\!\left(P(c_{t,1}) \,\|\, Q_1(c_{t,1})\right) + D_{\mathrm{KL}}\!\left(P(c_{t,2}) \,\|\, Q_2(c_{t,2})\right) \\
&\quad \ge I(c_{t,1};\, c_{t,2})
\end{aligned} \tag{4-4}$$

**退化极限自检**：由于后两项 KL 散度恒非负，当且仅当 $Q_1=P(c_{t,1})$ 且 $Q_2=P(c_{t,2})$ 时取等号，说明并行模式存在一个**与模型容量无关的理论下界** $I(c_{t,1};c_{t,2})$。当 $c_{t,1}$ 与 $c_{t,2}$ 统计独立时，$I=0$，偏差归零；当二者在 RVQ 残差空间强相关时，无论把 Transformer 扩大到多少亿参数，并行头都在声学细节上存在不可磨灭的困惑度膨胀与金属伪影。

#### 2. 广义延迟模式 $\Delta_q$ 的因果条件与步数算术

为每一层码本 $q \in \{1,\dots,Q\}$ 指定非负整数偏移 $\Delta_q \in \mathbb{Z}_{\ge 0}$，规定第 $t$ 帧第 $q$ 层码元被安排在全局自回归步 $s = t + \Delta_q$ 生成。总步数与第 1 帧完整就绪所需的算法延迟分别为：

$$S_{\mathrm{delay}} = T_a + \max_{1 \le q \le Q}\Delta_q, \qquad L_{\mathrm{delay}} = \frac{1 + \max_{1 \le q \le Q}\Delta_q}{f_r} \tag{4-5}$$

对于同一帧 $t$ 内的任意两层 $q' < q$，模型在步 $s = t + \Delta_q$ 预测 $c_{t,q}$ 时能够看见同帧更粗层 $c_{t,q'}$（其生成步为 $s' = t + \Delta_{q'}$），当且仅当 $s' < s$，即严格单调条件：

$$\Delta_{q'} < \Delta_q \quad \forall\, 1 \le q' < q \le Q \tag{4-6}$$

最小满足式 (4-6) 的整数偏移正是 MusicGen 的线性延迟 $\Delta_q = q - 1$，此时 $S_{\mathrm{delay}} = T_a + Q - 1$，联合概率与每步输入嵌入聚合分别写作：

$$\begin{aligned}
P_{\mathrm{delay}}(\mathbf{C}) &= \prod_{s=1}^{T_a + Q - 1} \prod_{q=1}^{Q} P_{\theta}\!\left(c_{s-q+1,\,q} \;\middle|\; \{c_{s'-q'+1,\,q'}\}_{s' < s,\, 1 \le q' \le Q}\right), \\
\mathbf{x}_s^{\mathrm{in}} &= \sum_{q=1}^{Q} \mathbf{E}_q\!\left(c_{s-q,\,q}\right) \in \mathbb{R}^{d_{\mathrm{llm}}}
\end{aligned} \tag{4-7}$$

其中越界索引 $s-q \notin [1, T_a]$ 映射至专用起始/填充嵌入；主干输出隐状态 $\mathbf{h}_s$ 后，由 $Q$ 个并行线性头 $\mathbf{W}_q \in \mathbb{R}^{V_q \times d_{\mathrm{llm}}}$ 同时给出各码本 logits。

**退化极限自检**：当 $\Delta_q \equiv 0$ 时，式 (4-5) 与式 (4-7) 退化为并行模式（$S = T_a$，帧内因果覆盖率为 $0$）；当 $Q=1$ 时，展平、并行与延迟三者重合为标准单流自回归（$S = T_a$）。

以实验 `E04-01` 的 8 秒语音为例（$f_r = 12.5\ \mathrm{Hz},\ T_a = 100,\ Q = 8$）：展平需 $800$ 步，延迟模式仅需 $107$ 步，自注意力对数仅为展平的 $1.80\%$（加速 $55.4\times$），代价是第 1 帧完整声学延迟由 $80\ \mathrm{ms}$ 增至 $640\ \mathrm{ms}$。

#### 3. RQ-Transformer（时空深度分层）与声学延迟 $\Delta_{\mathrm{ac}}$

对实时全双工对话而言，线性延迟在 $Q=8$ 时的 $640\ \mathrm{ms}$ 首帧等待仍过长。Moshi（`arXiv:2410.00037`，其完整全双工状态机与双流交互详见第 9 章）采用 **RQ-Transformer** 将全局时间建模与帧内码本建模解耦为两级 Transformer，并在时间步 $t$ 引入时间对齐的**内心独白（Inner Monologue）**文本 token $W_t$：

1. **时间主干（Temporal Transformer，每帧运行一次）**：将上一帧所有流（文本、系统音频与用户音频）的嵌入相加送入大型主干（Moshi 中为 32 层、$d_{\mathrm{temp}}=4096$ 的 7B Helium）：
   $$\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}(W_{t-1}) + \sum_{q=1}^{Q} \mathbf{E}_q^{(\mathrm{sys})}(\tilde{c}_{t-1,q}^{(\mathrm{sys})}) + \sum_{q=1}^{Q} \mathbf{E}_q^{(\mathrm{usr})}(\tilde{c}_{t-1,q}^{(\mathrm{usr})}), \qquad \mathbf{h}_t = \mathrm{TempTransformer}(\mathbf{e}_{1:t}^{\mathrm{in}}) \tag{4-8}$$
2. **深度主干（Depth Transformer，每帧内串行跑 $Q$ 微步）**：先由 $\mathbf{h}_t$ 预测内心独白文本 token $W_t$，再通过轻量 6 层深度网络（$d_{\mathrm{dep}}=1024$，按深度步 $q$ 独立配权重 $\mathbf{W}^{(q)}$）依次自回归生成同帧各层码本：
   $$P\!\left(W_t, \tilde{\mathbf{c}}_t \;\middle|\; \mathbf{h}_t\right) = P_{\mathrm{temp}}\!\left(W_t \;\middle|\; \mathbf{h}_t\right) \prod_{q=1}^{Q} P_{\mathrm{dep}}^{(q)}\!\left(\tilde{c}_{t,q} \;\middle|\; \mathbf{h}_t,\, W_t,\, \tilde{c}_{t,1:q-1}\right) \tag{4-9}$$

为进一步缓解第 1 层语义码本与第 $2\dots Q$ 层声学码本在同一瞬间既要定语义又要定声学的张力，Moshi 在 Depth 内部叠加了轻度**声学延迟（Acoustic Delay）** $\Delta_{\mathrm{ac}}$：仅将 $q \ge 2$ 整体后移 $\Delta_{\mathrm{ac}}$ 帧，即 $\boldsymbol{\Delta} = (0, \Delta_{\mathrm{ac}}, \Delta_{\mathrm{ac}}, \dots, \Delta_{\mathrm{ac}})$，使理论首帧算法延迟压缩为：

$$L_{\mathrm{RQ}} = \frac{1 + \Delta_{\mathrm{ac}}}{f_r} \tag{4-10}$$

当 $f_r = 12.5\ \mathrm{Hz}$ 且微调至 $\Delta_{\mathrm{ac}} = 1$ 时，$L_{\mathrm{RQ}} = 2 \times 80 = 160\ \mathrm{ms}$，预训练 $\Delta_{\mathrm{ac}}=2$ 时为 $240\ \mathrm{ms}$（见实验 `E04-02`），比 $Q=8$ 线性延迟模式的 $640\ \mathrm{ms}$ 整整缩短了 $480\ \mathrm{ms}$。

不过这一速度也有显存带宽代价（见实验 `E04-04`）：Depth Transformer 为每个深度索引配置独立权重后，参数量从共享 6 层的约 $75.5\ \mathrm{M}$ 膨胀到 8 路独立的约 $604.0\ \mathrm{M}$，在单路推理下会成为带宽热点。在此基础上，**MoshiVis**（`arXiv:2503.15633`）将冻结 7B Moshi 与冻结 400M PaliGemma2 SigLIP 视觉编码器通过约 206M 门控交叉注意力适配器衔接，把 RQ-Transformer 拓展为实时视觉全双工对话架构。

下表汇总四种多流自回归模式及后文 MiMo-Audio 块分组在 $T_a=100,\ Q=8,\ f_r=12.5\ \mathrm{Hz}$ 下的精确对比（数值可由 `E04-01` 与 `E04-05` 复现）：

| 因子分解方案 | 全局主干步数 $S$ | 注意力对数占比（相对展平） | 帧内码本严格因果 | 理论首帧完整就绪延迟 | 核心工程瓶颈 |
|---|---|---|---|---|---|
| **展平（Flatten）** | $Q T_a = 800$ | $100.0\%$ | 是 | $80\ \mathrm{ms}$（需 $Q$ 次大主干前向） | 序列膨胀 $Q$ 倍，注意力膨胀 $Q^2$ 倍 |
| **并行（Parallel）** | $T_a = 100$ | $1.58\%$ | **否**（偏差 $\ge I$） | $80\ \mathrm{ms}$ | 同帧 RVQ 独立假设导致音质失真 |
| **线性延迟（MusicGen）** | $T_a + Q - 1 = 107$ | $1.80\%$ | 是 | $Q / f_r = 640\ \mathrm{ms}$ | 码本层数多时首帧延迟线性累加 |
| **RQ-Transformer（Moshi）** | $T_a = 100$（+ 深度微步） | $1.58\%$ | 是 | $(1+\Delta_{\mathrm{ac}})/f_r = 160\ \mathrm{ms}$ | 深度独立权重带宽高；定拍难长思考 |
| **块编码分组（MiMo $P=4$）** | $\lceil T_a / P \rceil = 25$ | $0.10\%$ | 是（Patch 解码器内） | $P / f_r = 320\ \mathrm{ms}$（25 Hz 时 $160\ \mathrm{ms}$） | 需先攒满 $P$ 帧才产出首块 |

<a name="sec-4-1-4"></a>

### 4.1.4 配套图示导读

阅读以下两张图时，建议将定量曲线与拓扑图对照观察：

![图20 四种多流自回归因子分解步数、注意力开销与首帧延迟对比](../figures/fig20_ch04_delay_pattern_steps.png)

![图101 展平、并行、延迟模式与 RQ-Transformer 概念拓扑对比](../figures/fig101_concept_four_ar_patterns.png)

- 在**图 20** 中，重点对比横轴时长增长时，展平曲线的二次方斜率如何把长音频注意力推向算力天花板，而延迟模式与 RQ-Transformer 几乎贴着并行模式的下界运行；再切到延迟子图，即可一眼看清“延迟模式随 $Q$ 线性爬升、RQ-Transformer 借 $\Delta_{\mathrm{ac}}=1$ 压至 $160\ \mathrm{ms}$”的分叉点。
- 在**图 101** 中，沿着每个箭头追踪信息流：展平把二维网格拉成单条长蛇；并行切断了同列竖向依赖；延迟模式借对角阶梯把竖向依赖转成横向因果；RQ-Transformer 则在每个垂直切片内部架设了微型深度接力梯。

<a name="sec-4-1-5"></a>

### 4.1.5 失效边界

> **本节失效边界**：当编解码器码本深度增至 $Q \ge 16$ 且帧率固定在 $12.5\ \mathrm{Hz}$ 时，经典线性延迟模式的首帧完整就绪延迟将超过 $1.28\ \mathrm{s}$，直接越过实时对话约 $300\ \mathrm{ms}$ 的心理阈值；此时必须改用深度子网络（RQ-Transformer / MTP）或将声学细节卸载至低帧率单码本 + 流式流匹配解码器。

---

<a name="sec-4-2"></a>

## 4.2 单流与交错式语音-文本自回归架构：GLM-4-Voice、Step-Audio 与 Kimi-Audio

多码本分解解决了“如何在一个 Transformer 里生成高码率声学码本”，但另一条极具影响力的路线提出了一个更激进的问题：如果把音频编解码器压到**单码本或极少码本**，能否直接把语音离散 token 并入文本大模型的词表，像学一门“外语”一样用原生单流因果语言模型统一处理听、想、说？

设文本 BPE 词表为 $\mathcal{V}_{\mathrm{txt}}$，离散音频词表为 $\mathcal{V}_{\mathrm{aud}}$，控制标记集为 $\mathcal{V}_{\mathrm{ctrl}}$，合并词表为 $\mathcal{V}_{\mathrm{uni}} = \mathcal{V}_{\mathrm{txt}} \cup \mathcal{V}_{\mathrm{aud}} \cup \mathcal{V}_{\mathrm{ctrl}}$。单流自回归主干在统一序列 $\mathbf{u} = (u_1,\dots,u_N) \in \mathcal{V}_{\mathrm{uni}}^N$ 上优化完全标准的下一 token 负对数似然：

$$\mathcal{L}_{\mathrm{AR}}(\theta) = -\sum_{m=1}^{N} \log P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right), \qquad P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right) = \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{uni}} \mathbf{h}_m\right)_{u_m} \tag{4-11}$$

早期工作如 **Unified-IO 2**（`arXiv:2312.17172`，首个从零统一视觉、语言、音频与动作的自回归多模态 Transformer）、**SpeechGPT**（`arXiv:2305.11000`）与 **AnyGPT**（`arXiv:2402.12226`）大多采用整段模态切换（先吐完一整段文本再吐整段语音 token），首包延迟高达数秒。

随后 OpenMOSS 团队的 **SpeechGPT 2.0-preview** 以 $750\ \mathrm{bps}$ 流式编解码器加块拼接（Codec Patchify）压至亚 $200\ \mathrm{ms}$ 响应，**MOSS-Speech**（`arXiv:2510.00499`，Apache-2.0）则靠模态分层切分实现无文本引导的纯语音交互。在此脉络上，**GLM-4-Voice**、**Step-Audio** 与 **Kimi-Audio** 分别从交错比例、双码本节拍与混合输入切入，把单流架构推向工业可用高度。

<a name="sec-4-2-1"></a>

### 4.2.1 GLM-4-Voice：12.5 Hz 超低码率单码本与 13:26 交错节拍

Zhipu AI（官方迁移仓库 `zai-org/GLM-4-Voice`）的 **GLM-4-Voice**（`arXiv:2412.02612`）抓住了语音生成延迟与语料对齐的两个关键抓手：

1. **极低码率单码本 Tokenizer**：在 Whisper 编码器中间层插入单级向量量化（VQ），词表大小 $V_a = 16{,}384$（每个 token 携带 $\log_2 16{,}384 = 14\ \mathrm{bits}$），帧率压至 $f_r = 12.5\ \mathrm{Hz}$（每帧 $80\ \mathrm{ms}$），总比特率仅为：
   $$R_{\mathrm{GLM}} = f_r \log_2 V_a = 12.5 \times 14 = 175\ \mathrm{bps} \tag{4-12}$$
   单码本彻底消除了第 4.1 节的多码本展开难题，但 $175\ \mathrm{bps}$ 仅保留了强语义与基本韵律，精细音色与声学纹理交由后端基于 CosyVoice 改造的流式流匹配声码器（Flow Matching Decoder）补全。
2. **精确的 `13:26` 文本-语音交错比例**：基于 GLM-4-9B 在约 $1\ \mathrm{T}$ 混合 token 上继续预训练，输出阶段以**每 13 个文本 token 后紧跟 26 个语音 token**（严格 $1:2$ 比例）交替推进：
   $$\mathbf{u}_{\mathrm{out}} = \big[\underbrace{w_1,\dots,w_{13}}_{13\ \text{text}},\; \underbrace{a_1,\dots,a_{26}}_{26\ \text{speech}\ (2.08\ \mathrm{s})},\; w_{14},\dots,w_{26},\; a_{27},\dots,a_{52},\;\dots\big] \tag{4-13}$$
   文字块始终略微领先于对应语音块，充当隐式声学脚本。后端流式解码器只需收到前 **10 个语音 token**（对应 $800\ \mathrm{ms}$ 音频，位于第 $23$ 个生成 token，见 `E04-06`）即可启动首包音频合成，无需等待整句结束。

<a name="sec-4-2-2"></a>

### 4.2.2 Step-Audio：16.7 Hz 与 25 Hz 双码本的 2:3 节拍对齐

GLM-4-Voice 的 $175\ \mathrm{bps}$ 单码本虽然简洁，但在歌唱、说唱与极富表现力的情感细微变化上受限于单一离散瓶颈。StepFun 的 **Step-Audio**（`arXiv:2502.11946`，130B 统一语音-文本大模型 + 3B TTS 解码器）保留单流架构，却设计了**异频双码本交错机制**：

- **语义码本（Linguistic / Semantic）**：帧率 $f_{\mathrm{sem}} \approx 16.7\ \mathrm{Hz}$（精确谐频 $50/3\ \mathrm{Hz}$），词表 $V_{\mathrm{sem}} = 1{,}024$（$10\ \mathrm{bits}$）；
- **声学码本（Acoustic）**：帧率 $f_{\mathrm{ac}} = 25\ \mathrm{Hz}$，词表 $V_{\mathrm{ac}} = 4{,}096$（$12\ \mathrm{bits}$）。

为什么交错比例精确锁定在 **`2:3`**？直接检验两路码本的时间块时长（对应实验 `E04-07`）：

$$\Delta T_{\mathrm{sem}} = \frac{2}{50/3\ \mathrm{Hz}} = 0.12\ \mathrm{s}, \qquad \Delta T_{\mathrm{ac}} = \frac{3}{25\ \mathrm{Hz}} = 0.12\ \mathrm{s} \tag{4-14}$$

每 $120\ \mathrm{ms}$ 恰好对应 $2$ 个语义 token 与 $3$ 个声学 token，时间错位精确归零。合并后的单流音频速率为 $16.7 + 25 = 41.7\ \mathrm{tokens/s}$，总比特率为 $(50/3)\times 10 + 25\times 12 \approx 466.7\ \mathrm{bps}$（标称 $16.7\ \mathrm{Hz}$ 下为 $467\ \mathrm{bps}$）。

这一设计赋予了 Step-Audio-Chat 极强的歌唱与方言表达力，但也暴露了单流展平的代价：$41.7\ \mathrm{tokens/s}$ 约为纯文本语速的 $14$ 倍，长对话上下文被迅速吃满。

后续演进清晰收敛：**Step-Audio-AQAA**（`arXiv:2506.08967`）以端到端语音问答与 DPO 衔接一代，**Step-Audio 2**（`arXiv:2507.16632`）转向 8B 潜在声学编码与工具调用，**StepAudio 3 Realtime**（`arXiv:2609.14005`）进一步引入并行私有“边说边想”全双工循环，在 Full-Duplex 评测获 `98.9`、$\tau$-Voice 达 `56.0%`；Step-Audio-R1 的声学推理详见第 7 章与第 11 章。

<a name="sec-4-2-3"></a>

### 4.2.3 Kimi-Audio：输入端“连续+离散”混合融合与输出端双并行头

GLM-4-Voice 与 Step-Audio 在输入端都依赖离散音频 Tokenizer，一旦前端量化丢失了环境声、背景音乐或微弱叹息，后端主干便永远无法找回。Moonshot AI 的 **Kimi-Audio**（`arXiv:2504.18425`，基于 Qwen2.5-7B，总参数约 9.8B）做了一次精巧的**输入输出不对称架构革新**：

1. **输入端混合融合（Hybrid Continuous + Discrete）**：对同一帧 $12.5\ \mathrm{Hz}$ 音频，同时抽取离散语义 VQ token $c_t^{\mathrm{sem}}$ 与连续 Whisper 声学隐向量 $\mathbf{h}_t^{\mathrm{Whisper}}$，经线性投影对齐后逐帧相加送入主干：
   $$\mathbf{x}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{sem}}\!\left(c_t^{\mathrm{sem}}\right) + \mathbf{W}_{\mathrm{ac}} \mathbf{h}_t^{\mathrm{Whisper}} \in \mathbb{R}^{d_{\mathrm{llm}}} \tag{4-15}$$
   这样既继承了离散语义 token 与文本空间的天然对齐，又借连续旁路保留了通用声学事件、音乐与副语言细节。
2. **输出端双并行头（Parallel Text & Audio Heads）**：主干顶部不把文本与语音 token 挤在同一个 softmax 里，而是分叉为独立的文本线性头 $\mathbf{W}_{\mathrm{txt}}$ 与音频语义 token 头 $\mathbf{W}_{\mathrm{aud}}$，再由分块流式流匹配 Detokenizer（Chunk-wise Flow-Matching Detokenizer）实时合成波形。

下表并排对照三款单流与准单流旗舰的核心架构取舍：

| 维度 | GLM-4-Voice (`2412.02612`) | Step-Audio (`2502.11946`) | Kimi-Audio (`2504.18425`) |
|---|---|---|---|
| **语言主干** | GLM-4-9B（1T token 续训） | Step-1 130B | Qwen2.5-7B（总计约 9.8B） |
| **输入声学表征** | 12.5 Hz 单码本 VQ | 16.7+25 Hz 双码本 VQ | **12.5 Hz 离散语义 + 连续 Whisper** |
| **音频输出码率与帧率** | 12.5 Hz，$V=16384$，175 bps | 41.7 tok/s，467 bps（2:3 交错） | 12.5 Hz 离散语义 token |
| **图文/语文字头结构** | 统一词表交错（`13:26`） | 统一词表交错（`2:3`） | **分离并行文本头 + 音频头** |
| **波形解码器** | 流式 CosyVoice 流匹配（10 token 起播） | 流匹配 + 神经声码器 | 分块流式流匹配 Detokenizer |
| **核心优势与短板** | 码率极低；单码本细节依赖声码器脑补 | 韵律歌唱表现力强；序列膨胀 $14\times$ | 兼顾通用音频理解与对话；仍非原生视觉全模态 |

<a name="sec-4-2-4"></a>

### 4.2.4 统一词表 Softmax 竞争 vs. 分离并行头：数学推导与手算算例

Kimi-Audio 刻意将输出头拆为独立的文本头与音频头，背后藏着一个在多模态大模型中反复出现的数值机理——**统一词表 Softmax 配分函数竞争（Partition-Function Competition）**。

#### 1. 直觉与手算玩具例

在统一词表模型中，哪怕当前步理应只输出一个文本 token，分母配分函数仍不得不把整个音频词表的指数项全加进来。设当前步正确目标为文本 token $y^* = 0$，文本 logits 为 $\boldsymbol{\ell}_{\mathrm{txt}} = [2.5, 1.0, 0.2, -0.5]^\top$，音频 logits 为 $\boldsymbol{\ell}_{\mathrm{aud}} = [1.2, 0.8, 0.5, 0.1, -0.2, -0.6]^\top$（对应实验 `E04-08`）：

- **分离并行头**：文本头只对 $\boldsymbol{\ell}_{\mathrm{txt}}$ 求 softmax，配分函数 $Z_{\mathrm{txt}} = e^{2.5}+e^{1.0}+e^{0.2}+e^{-0.5} \approx 16.720$，正确 token 概率 $p_{\mathrm{sep}}(y^*) \approx 0.7282$，负对数似然 $\mathcal{L}_{\mathrm{sep}} \approx 0.3171\ \mathrm{nats}$。无论音频头权重如何漂移，$\mathcal{L}_{\mathrm{sep}}$ 纹丝不动。
- **统一词表头**：配分函数变为 $Z_{\mathrm{uni}} = Z_{\mathrm{txt}} + Z_{\mathrm{aud}}$，基线状态 $Z_{\mathrm{aud}} \approx 9.662$，文本总质量被稀释到 $16.720 / (16.720+9.662) = 63.38\%$，有 $36.62\%$ 的概率泄漏到了音频词表，损失升至 $\mathcal{L}_{\mathrm{uni}} \approx 0.7732\ \mathrm{nats}$。若高频音频梯度把音频 logits 整体抬高 $+2.0$，音频配分函数扩大 $e^2 \approx 7.39$ 倍，音频泄漏增至 $81.02\%$，文本损失升至 $1.9791\ \mathrm{nats}$。

#### 2. 零跳步精确推导与梯度耦合

令统一词表配分函数 $Z_{\mathrm{uni}} = Z_{\mathrm{txt}} + Z_{\mathrm{aud}}$，其中 $Z_{\mathrm{txt}} = \sum_{v \in \mathcal{V}_{\mathrm{txt}}} e^{\ell_v}$，$Z_{\mathrm{aud}} = \sum_{u \in \mathcal{V}_{\mathrm{aud}}} e^{\ell_u}$。当目标为文本 token $y^* \in \mathcal{V}_{\mathrm{txt}}$ 时，统一词表损失与分离头损失之差及对音频 logits 的反向梯度精确为：

$$\begin{aligned}
\mathcal{L}_{\mathrm{uni}} - \mathcal{L}_{\mathrm{sep}}
&= \left(-\ell_{y^*} + \log(Z_{\mathrm{txt}} + Z_{\mathrm{aud}})\right) - \left(-\ell_{y^*} + \log Z_{\mathrm{txt}}\right) \\
&= \log\!\left(\frac{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}}{Z_{\mathrm{txt}}}\right)
= -\log\!\left(1 - P_{\mathrm{leak}}^{\mathrm{aud}}\right), \qquad
P_{\mathrm{leak}}^{\mathrm{aud}} \triangleq \frac{Z_{\mathrm{aud}}}{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}} \\
\frac{\partial \mathcal{L}_{\mathrm{uni}}}{\partial \ell_u}
&= \frac{e^{\ell_u}}{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}} = P_{\mathrm{uni}}(u) > 0 \quad \forall\, u \in \mathcal{V}_{\mathrm{aud}}, \qquad
\sum_{u \in \mathcal{V}_{\mathrm{aud}}} \left|\frac{\partial \mathcal{L}_{\mathrm{uni}}}{\partial \ell_u}\right| = P_{\mathrm{leak}}^{\mathrm{aud}}
\end{aligned} \tag{4-16}$$

**退化极限与工程启示**：当 $Z_{\mathrm{aud}} / Z_{\mathrm{txt}} \to 0$ 时，$P_{\mathrm{leak}}^{\mathrm{aud}} \to 0$，统一词表退化为分离头。但在混合模态训练中，音频帧率远高于文本，隐状态范数漂移会使 $Z_{\mathrm{aud}}$ 与 $Z_{\mathrm{txt}}$ 互相挤压，引发梯度振荡与文本遗忘。

这正是 Chameleon（`arXiv:2405.09818`）引入 **QK-Norm** 与 **z-loss**（$\lambda_z \log^2 Z_{\mathrm{uni}}$）稳压的根源，也是单流模型常需海量文本回放的原因。相比之下，分离并行头天然割断了配分函数竞争，并支持独立设置各模态采样温度，代价是需显式调度模态切换。

<a name="sec-4-2-5"></a>

### 4.2.5 失效边界

> **本节失效边界**：单流统一词表架构在语音帧率超过文本语速 $4\times$ 以上且缺乏大规模文本回放（或 QK-Norm 与 z-loss 稳压）时，必然发生配分函数竞争与文本推理退化（“语音税”）；同时，纯单码本极低码率压缩（如 $175\ \mathrm{bps}$）无法保真表达重叠说话人、乐器织体与复杂环境声。

---

<a name="sec-4-3"></a>

## 4.3 解耦 Thinker–Talker 双系统与 3D 时间对齐位置编码（TMRoPE）

第 4.2 节表明，把高帧率声学 token 直接塞进同一个自回归词表，会诱发配分函数竞争与文本推理退化；而如果完全退回传统级联管线（ASR $\to$ 文本 LLM $\to$ TTS），又会因离散文字瓶颈丢失语气、反讽与环境声信息，并堆出超过一秒的串行等待。

2025～2026 年工业界全模态架构给出的主流答案，正是**解耦 Thinker–Talker 双系统（范式 E）**与**3D 时间对齐旋转位置编码（TMRoPE）**。前者让“大脑（Thinker）”与“发声器官（Talker）”各司其职、以连续隐状态相连，从而几乎根除文本“语音税”；后者把文本、音频和视频全部锚定到同一条物理挂钟时间轴上，彻底终结 1D 位置编码下的音画错位。

<a name="sec-4-3-1"></a>

### 4.3.1 连续隐状态与文本 token 双轨桥接：为什么 Thinker–Talker 不同于级联？

设经编码与时空对齐后的多模态上下文表示为 $\mathbf{Z}_{\mathrm{omni}}$（包含文本、连续音频特征、图像与视频分块）。Thinker（参数 $\theta_T$）像标准多模态推理大模型一样自回归地推进文本思考与回答：

$$\mathbf{h}_i^{\mathrm{think}} = \mathrm{Thinker}_{\theta_T}\!\left(\mathbf{Z}_{\mathrm{omni}},\, w_{<i}\right) \in \mathbb{R}^{d_T}, \qquad P_{\mathrm{think}}\!\left(w_i \;\middle|\; w_{<i}, \mathbf{Z}_{\mathrm{omni}}\right) = \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{txt}} \mathbf{h}_i^{\mathrm{think}}\right)_{w_i} \tag{4-17}$$

关键区别在于 Thinker 与 Talker 之间的**双轨桥接接口（Bridge）**。级联系统只把离散采样后的硬文本 token $w_i$ 传给下游 TTS；而 Thinker–Talker（如 Qwen2.5-Omni 与 Qwen3-Omni）同步将 Thinker 顶层的连续隐状态 $\mathbf{h}_i^{\mathrm{think}}$ 与采样 token 嵌入 $\mathbf{E}_{\mathrm{txt}}(w_i)$ 流式送入 Talker 维度空间：

$$\mathbf{c}_i = \phi_{\mathrm{bridge}}\!\left(\mathbf{h}_i^{\mathrm{think}},\, \mathbf{E}_{\mathrm{txt}}(w_i)\right) \in \mathbb{R}^{d_S} \tag{4-18}$$

在实验 `E04-09` 的线性门控算例 $\mathbf{c}_i = \alpha \mathbf{W}_h \mathbf{h}_i^{\mathrm{think}} + (1-\alpha)\mathbf{W}_e \mathbf{E}_{\mathrm{txt}}(w_i)$ 中，两句回复输出了相同文字“干得真棒”（共享嵌入 $\mathbf{e}_{\mathrm{same}}$），但 Thinker 给出相反的情绪状态：真诚 $\mathbf{h}_1=[0.8,0.6,0.4,0.2]^\top$、讽刺 $\mathbf{h}_2=[-0.8,-0.6,0.4,0.2]^\top$，原始间距为 $2.0$。

当 $\alpha=0$（退化为纯文本级联瓶颈）时，下游条件向量的间距塌缩为 $0.0$，副语言线索彻底湮灭；开启连续桥接（$\alpha=0.5$）后，Talker 输入端立刻保留了 $1.0$ 的清晰判别间距。

收到实时流式抵达的条件序列 $\mathbf{c}_{\le \pi(t)}$（$\pi(t)$ 为流式文本-语音推进映射）后，Talker（参数 $\theta_S$）与 Thinker 并行运转，生成帧率 $f_r$（如 $12.5\ \mathrm{Hz}$）的多码本声学帧 $\mathbf{a}_t = (a_{t,0}, a_{t,1}, \dots, a_{t,Q-1})$（此处沿用 Qwen3-Omni 源码惯例从 0 编号主码本，详见附录 A 的跨仓索引桥接）：

$$P_{\mathrm{talk}}\!\left(\mathbf{a}_{1:T_a} \;\middle|\; \mathbf{c}_{1:L_y}\right) = \prod_{t=1}^{T_a} \underbrace{P_{\theta_S}\!\left(a_{t,0} \;\middle|\; \mathbf{a}_{<t},\, \mathbf{c}_{\le \pi(t)}\right)}_{\mathrm{Talker\ AR:\ CB\ 0}} \cdot \underbrace{\prod_{q=1}^{Q-1} P_{\theta_{\mathrm{MTP}}}\!\left(a_{t,q} \;\middle|\; \mathbf{h}_t^{\mathrm{talk}},\, a_{t,<q}\right)}_{\mathrm{MTP:\ residual\ CBs\ }1\dots Q-1} \tag{4-19}$$

这一解耦与渐进对齐思路催生了丰富的开源全模态变体：

- **冻结主干与双分辨解耦路线**：**Freeze-Omni**（`arXiv:2411.00774`）冻结 Thinker 全部权重（$\nabla_{\theta_T}\mathcal{L} = \mathbf{0}$）实现零文本遗忘；**LLaMA-Omni 2**（`arXiv:2505.02625`）以门控融合衔接读写交替流式解码器；通义 **Fun-Audio-Chat**（`arXiv:2512.20156`，Apache-2.0，提供 8B、30B-A3B 与 Duplex 版）提出双分辨语音表征与 Core-Cocktail 训练化解语-文速率失配（8B 在 VoiceBench 达 `83.21%`，30B-A3B 在 MMAU 达 `77.9%`）；**MGM-Omni**（`arXiv:2509.25131`）采用解耦“脑-口”双轨，将长程语音理解拓展至 1 小时以上并支持分块零样本克隆。
- **渐进模态对齐与端侧时分复用**：**VITA-1.5**（`arXiv:2501.01957`）、**Ola**（`arXiv:2502.04328`）与 **OpenOmni**（`arXiv:2501.04561`，辅以情感 DPO 流式语音解码）通过分阶段对齐缓和跨模态梯度冲击。端侧代表 **MiniCPM-o** 两代结构不可混为一谈：**MiniCPM-o 2.6**（8B）由 SigLIP-400M + Whisper-medium + Qwen2.5-7B + ChatTTS-200M 组成；**MiniCPM-o 4.5**（`arXiv:2604.27393`，9B）则升级为 SigLIP 2 + Whisper-medium + Qwen3-8B + 约 $0.3\ \mathrm{B}$ CosyVoice2 语音头，实现边看边听边说的全双工交互（Omni-Flow 详见第 9 章）。

![图102 Qwen3-Omni 解耦 Thinker–Talker 双系统与连续隐状态桥接拓扑](../figures/fig102_concept_thinker_talker_qwen3.png)

读**图 102** 时，请特别追踪中间那条虚实结合的“双轨通道”：上方文本轨道确保发音内容绝对忠实于推理结果，下方连续隐状态轨道把多模态上下文里的情绪、语速意图和韵律线索直接灌入 Talker，而语音 token 梯度不会反向污染 Thinker 的文本推理权重。

<a name="sec-4-3-2"></a>

### 4.3.2 3D 时间对齐位置编码（TMRoPE）与 40 ms 音视频分块交错

当 Thinker 同时摄入文本、音频与视频时，标准 1D RoPE 会遇到一道无法绕开的**物理时间错位壁垒**。

#### 1. 物理直觉：为什么 1D RoPE 会撕裂音画同步？

标准 1D RoPE 只按序列计数器 $m = 0,1,2,\dots$ 给每个 token 分配旋转角度，注意力得分只取决于 token 序号之差 $m - n$。然而在真实音视频流里，不同模态的“信息密度”天差地别：一段 $2\ \mathrm{s}$ 的 $25\ \mathrm{Hz}$ 音频仅占 $50$ 个 token，而同期的 $2\ \mathrm{fps}$、$16\times 16$ 分块视频要占 $4 \times 256 = 1{,}024$ 个 token。在 1D 序号坐标系下，物理时刻同为 $t_{\mathrm{c}} = 1.0\ \mathrm{s}$ 的嘴唇画面与对应语音相距数百个位置索引，且一旦视频帧率或分辨率变动，相对位置规律就会失效。

**M-RoPE**（Qwen2-VL，`arXiv:2409.12191`）迈出了第一步：把每个注意力头的旋转维度拆成时间、高度、宽度三组正交子空间，但它的时间维仍按视频“帧序号”加一，与音频挂钟脱节。**Qwen2.5-Omni**（`arXiv:2503.20215`）进一步提出 **TMRoPE（Time-Aligned Multimodal RoPE）**，把时间维坐标直接锁死到统一的**物理挂钟刻度**（默认每刻度 $\Delta t_{\mathrm{tick}} = 40\ \mathrm{ms}$），并按 $2\ \mathrm{s}$ 物理窗口交错排列音视频块。

#### 2. 极小手算玩具例：40 ms 时钟下的 4 秒音视频交错对齐

考虑一段 $4\ \mathrm{s}$ 的音视频输入：音频以 $25\ \mathrm{Hz}$ 编码（每 $40\ \mathrm{ms}$ 一 token，共 $100$ 个 token），视频以 $2\ \mathrm{fps}$ 采样（时刻 $0.0, 0.5, 1.0, \dots, 3.5\ \mathrm{s}$ 共 $8$ 帧），每帧切分为 $16\times 16 = 256$ 个空间块（共 $2{,}048$ 个视觉 token）。系统按 $2\ \mathrm{s}$ 切为两个时间块，块内先排视频再排音频（对应实验 `E04-11`）：

- **第 0 块（$[0, 2)\ \mathrm{s}$）**：包含 4 帧视频（1D 索引 $0\sim 1023$）与 50 个音频 token（1D 索引 $1024\sim 1073$）。
- **检验 $t_{\mathrm{c}} = 1.0\ \mathrm{s}$ 时刻的同帧对齐**：
  - 1D RoPE 视角：$t_{\mathrm{c}} = 1.0\ \mathrm{s}$ 是第 2 帧视频，其左上角块 `(0,0)` 位于序号 $512$；而 $t_{\mathrm{c}} = 1.0\ \mathrm{s}$ 对应的第 25 个音频 token 位于序号 $1024 + 25 = 1049$，两者在 1D 序列上相距 **537 个位置**（同一块内 $t_{\mathrm{c}} = 0.0\ \mathrm{s}$ 的音画相距 **1,024 个位置**）。
  - 3D TMRoPE 视角：按 $40\ \mathrm{ms}$ 量化，视频帧与音频 token 在 $t_{\mathrm{c}} = 1.0\ \mathrm{s}$ 处的时间刻度均为 $\lfloor 1000 / 40 \rfloor = 25$，视频左上角坐标为 $(25, 0, 0)$，音频坐标为 $(25, 25, 25)$，时间维相对偏移精确为 **$25 - 25 = 0$**。

#### 3. 零跳步精确数学推导：`[16, 24, 24]` 分裂旋转与双性质证明

设单注意力头维度为 $d_h$（Qwen2.5-Omni-7B 中 $d_h = 128$，含 $64$ 个二维旋转对），几何频率谱为 $\theta_j = B_{\mathrm{rope}}^{-2j/d_h}$，其中 $j = 0,\dots,d_h/2 - 1$，$B_{\mathrm{rope}}$ 取 $10000$ 或扩展长上下文基数。

TMRoPE 将 $64$ 个旋转对按 `mrope_section = [16, 24, 24]` 切为三个正交子空间——时间 16 对（32 维）、高度 24 对（48 维）与宽度 24 对（48 维），对三维坐标 $\mathbf{p} = (p_t, p_h, p_w)$ 构造分块对角正交旋转矩阵：

$$\mathbf{R}_{\Theta}(\mathbf{p}) = \operatorname{diag}\!\Big(\underbrace{\mathbf{R}_{\Theta^{(t)}}(p_t)}_{32\ \mathrm{dims}},\; \underbrace{\mathbf{R}_{\Theta^{(h)}}(p_h)}_{48\ \mathrm{dims}},\; \underbrace{\mathbf{R}_{\Theta^{(w)}}(p_w)}_{48\ \mathrm{dims}}\Big) \in \mathbb{R}^{128 \times 128} \tag{4-20}$$

其中每个 $2\times 2$ 子块为标准平面旋转 $\mathbf{R}_2(\phi) = \begin{pmatrix}\cos\phi & -\sin\phi \\ \sin\phi & \cos\phi\end{pmatrix}$，角度分别取 $\phi_j = p_t \theta_j$（$0 \le j < 16$）、$\phi_j = p_h \theta_j$（$16 \le j < 40$）与 $\phi_j = p_w \theta_j$（$40 \le j < 64$）。各模态 token 的 3D 坐标按物理挂钟统一赋值（$\Delta t_{\mathrm{tick}} = 40\ \mathrm{ms}$，$p_0$ 为前序上下文偏移）：

$$\begin{aligned}
\mathbf{p}_{\mathrm{txt}}(n) &= (n,\; n,\; n), \\
\mathbf{p}_{\mathrm{aud}}(t_{\mathrm{c}}) &= \big(p_t(t_{\mathrm{c}}),\; p_t(t_{\mathrm{c}}),\; p_t(t_{\mathrm{c}})\big), \qquad p_t(t_{\mathrm{c}}) = \left\lfloor \frac{t_{\mathrm{c}}}{\Delta t_{\mathrm{tick}}} \right\rfloor + p_0, \\
\mathbf{p}_{\mathrm{vid}}(t_{\mathrm{c}}, r, c) &= \big(p_t(t_{\mathrm{c}}),\; r,\; c\big)
\end{aligned} \tag{4-21}$$

接下来不跳步验证 TMRoPE 的两条核心代数性质。将查询 $\mathbf{q}$ 与键 $\mathbf{k}$ 按三个子空间拆为 $\mathbf{q} = [\mathbf{q}^{(t)};\mathbf{q}^{(h)};\mathbf{q}^{(w)}]$ 与 $\mathbf{k} = [\mathbf{k}^{(t)};\mathbf{k}^{(h)};\mathbf{k}^{(w)}]$，由于分块对角旋转满足正交群转置恒等式 $\mathbf{R}_2(\phi)^\top \mathbf{R}_2(\psi) = \mathbf{R}_2(\psi - \phi)$，经旋转后的内积逐步展开为：

$$\begin{aligned}
\left\langle \mathbf{R}_{\Theta}(\mathbf{p}_q)\mathbf{q},\; \mathbf{R}_{\Theta}(\mathbf{p}_k)\mathbf{k} \right\rangle
&= \mathbf{q}^\top \mathbf{R}_{\Theta}(\mathbf{p}_q)^\top \mathbf{R}_{\Theta}(\mathbf{p}_k) \mathbf{k} \\
&= \sum_{a \in \{t,h,w\}} \left(\mathbf{q}^{(a)}\right)^\top \mathbf{R}_{\Theta^{(a)}}(p_{q,a})^\top \mathbf{R}_{\Theta^{(a)}}(p_{k,a}) \mathbf{k}^{(a)} \\
&= \sum_{a \in \{t,h,w\}} \left(\mathbf{q}^{(a)}\right)^\top \mathbf{R}_{\Theta^{(a)}}\!\left(p_{k,a} - p_{q,a}\right) \mathbf{k}^{(a)}
\end{aligned} \tag{4-22}$$

**退化极限与数值验证**（见实验 `E04-10`）：

1. **文本退化恒等性**：当输入为纯文本 token $\mathbf{p}_{\mathrm{txt}}(n) = (n, n, n)$ 时，三段子空间的坐标系数完全相等，式 (4-20) 的全频率谱拼接与 1D RoPE 严丝合缝，最大绝对误差为 $0.0$（机器精度内完全等价），因此直接继承预训练文本 LLM 的全部位置外推先验。
2. **三维相对平移不变性**：由式 (4-22)，将查询与键同时平移任意三维向量 $(\delta_t, \delta_h, \delta_w)$ 后，三项相位差 $(p_{k,a} - p_{q,a})$ 均严格不变，且正交变换精确保持 $\|\mathbf{R}_\Theta(\mathbf{p})\mathbf{q}\|_2 = \|\mathbf{q}\|_2$（实验 `E04-10` 实测内积平移误差仅 $7.1\times 10^{-15}$）。
3. **频率分配与广播同步口径（ITU-R BT.1359）**：之所以将前 $16$ 对高频旋转分给时间维、后 $48$ 对低频旋转分给高宽空间维，是因为实时音频与唇动对毫秒级相对时间极其敏感。参照国际广播标准 **ITU-R BT.1359-1 / EBU R37**，按第 8 章 §8.3 口径 $\Delta_{\mathrm{AV}} = t_{\mathrm{aud}} - t_{\mathrm{vid}}$（声音晚到为正，与第 17 章 §17.2 的 $\Delta_{\mathrm{sync}}$ 互为相反数），通用可察觉窗为 $[-45, +125]\ \mathrm{ms}$、特写口型严苛窗为 $[-40, +60]\ \mathrm{ms}$——TMRoPE 将物理时钟锁在 $40\ \mathrm{ms}$ 刻度，恰好贴合声音超前的最严心理声学边界。

![图21 1D RoPE 与 3D TMRoPE 40 ms 物理时钟 2 秒交错块对齐对比](../figures/fig21_ch04_tmrope_40ms_timeline.png)

![图103 3D TMRoPE 时空立方体坐标映射与 16-24-24 旋转子空间分解](../figures/fig103_concept_tmrope_3d_cube.png)

观察**图 21** 与**图 103**：图 21 直观展示了同一 $2\ \mathrm{s}$ 分块内音频 token 与视频帧在 1D 序列索引上的剧烈偏移，以及切入 $40\ \mathrm{ms}$ 物理时钟后如何瞬间归零对齐；图 103 则把文本对角线 $(n,n,n)$、音频对角线 $(p_t,p_t,p_t)$ 与视频二维切片 $(p_t,r,c)$ 放进同一个三维坐标立方体，一目了然地解释了为何时间轴上的任意截面都天然同步。

<a name="sec-4-3-3"></a>

### 4.3.3 双系统 KV 缓存显存预算：Thinker + Talker + 流式编码器

解耦双系统消除了“语音税”，却引入了新的显存治理课题：推理引擎必须同时托管 **Thinker KV 缓存**、**Talker KV 缓存**以及**流式编码器滑窗缓存**三份状态。根据第 0 章的 GQA KV 缓存公式，单路全模态会话的总字节开销精确等于三者之和：

$$M_{\mathrm{KV}}^{\mathrm{omni}} = \underbrace{2 L_T B H_{\mathrm{kv}}^{(T)} S_{\mathrm{think}} d_h^{(T)} b}_{\mathrm{Thinker\ KV}} + \underbrace{2 L_S B H_{\mathrm{kv}}^{(S)} S_{\mathrm{talk}} d_h^{(S)} b}_{\mathrm{Talker\ KV}} + \underbrace{2 L_E B H_{\mathrm{kv}}^{(E)} S_{\mathrm{win}} d_h^{(E)} b}_{\mathrm{Encoder\ window\ KV,\ }O(1)} \tag{4-23}$$

其中 $b$ 为每元素字节数（BF16 下 $b=2$），并按全书 `N7` 约定采用二进制单位 $\mathrm{MiB} = 2^{20}\ \mathrm{B}$ 与 $\mathrm{GiB} = 2^{30}\ \mathrm{B}$。在持续 $D$ 秒的语音对话中，设 Thinker 输入音频 $12.5\ \mathrm{Hz}$ 加文本 $3.5\ \mathrm{tokens/s}$（共 $16\ \mathrm{tokens/s}$），Talker 在 $50\%$ 占空比下缓存语音与文本条件（共 $8\ \mathrm{tokens/s}$），流式编码器锁定最大 $8\ \mathrm{s}$ 滑窗（$S_{\mathrm{win}} = 100$ 帧）。

代入一套典型 Qwen3-Omni 级别几何参数（单路 $B=1$，BF16）：Thinker 为 $48\mathrm{L},\ H_{\mathrm{kv}}=4,\ d_h=128$；Talker 为 $24\mathrm{L},\ H_{\mathrm{kv}}=4,\ d_h=128$；编码器为 $32\mathrm{L},\ H_{\mathrm{kv}}=16,\ d_h=80$。实验 `E04-12` 算出的精确显存账本如下：

| 会话时长 | Thinker 序列长 / 显存 | Talker 序列长 / 显存 | 编码器滑窗 / 显存 | 三子系统合计显存 | Thinker 占比 |
|---|---|---|---|---|---|
| **1 分钟（60 s）** | 960 / 90.00 MiB | 480 / 22.50 MiB | 100 / 15.62 MiB | **128.12 MiB** | 70.24% |
| **10 分钟（600 s）** | 9,600 / 900.00 MiB | 4,800 / 225.00 MiB | 100 / 15.62 MiB | **1,140.62 MiB（1.11 GiB）** | 78.90% |
| **60 分钟（3600 s）** | 57,600 / 5.2734 GiB | 28,800 / 1.3184 GiB | 100 / 15.62 MiB | **6.6071 GiB** | 79.82% |

若进一步开启 $2\ \mathrm{fps}$ 视频流（例如每帧压缩后占 64 个视觉 token，每秒新增 128 token），Thinker 的序列增速将增至 $9$ 倍，单路 10 分钟音视频会话总缓存达约 $8.15\ \mathrm{GiB}$（仅 Thinker 扩至 $9\times$，Talker 与编码器不变）。这直接引出了第 4.4 节中 Qwen3.5-Omni 引入 3:1 混合线性注意力的核心工程动因（长上下文显存与动态剪枝部署优化详见第 12 章）。

![图22 Thinker + Talker + 流式编码器双系统 KV 缓存显存随会话时长增长曲线](../figures/fig22_ch04_dual_kv_memory.png)

读**图 22** 时留意三条曲线的斜率差异：流式编码器因有界滑窗呈现一条贴近横轴的水平线（恒为 $15.62\ \mathrm{MiB}$）；Talker 缓存按 Thinker 的约四分之一斜率爬升；而 Thinker 在接入视频流后迅速成为显存绝对主导项。

<a name="sec-4-3-4"></a>

### 4.3.4 失效边界

> **本节失效边界**：解耦 Thinker–Talker 双系统存在**声学反馈盲区（Acoustic-Feedback Blindness）**——若 Thinker 历史上下文仅记录自身生成的文本 token 而不回传 Talker 的实际声学打断截断位置与发声表现，当用户在句中插话打断或要求模仿刚刚的语气时，Thinker 无法感知自己“实际说到哪个字”；此外，固定 $40\ \mathrm{ms}$ 挂钟量化的 TMRoPE 无法分辨低于 $40\ \mathrm{ms}$ 的亚帧级声学瞬态（如爆破音与精准唇齿同步微差）。

---

<a name="sec-4-4"></a>

## 4.4 开源全模态旗舰深度剖析：Qwen2.5/3/3.5/3.8-Omni、MiMo-Audio 与 Gemma 4

2025 年下半年起，开源全模态主干迎来一次关键的算力架构演进：从稠密（Dense）Transformer 全面转向**稀疏混合专家（Sparse MoE）**与**混合线性注意力**。原因非常现实——全模态模型既要装下多语种世界知识、视觉细粒度感知，又要兼顾低延迟流式语音生成，若采用稠密 30B～500B 参数，单步解码显存带宽将把首包延迟拖垮至秒级；而稀疏 MoE 让总知识容量与单步计算开销解耦。在解剖 Qwen-Omni 家族之前，先建立两项现代主干原语的直觉桥接。

> **前置微桥接：稀疏 Top-$k$ MoE 路由与 Gated DeltaNet 线性状态直觉**。在读入式 (4-24) 至式 (4-30) 之前，先抓住两个核心杠杆：**稀疏 MoE** 用 $E$ 个小型前馈专家替换单块稠密 FFN，轻量路由器每次仅唤醒得分最高的 $k$ 个专家，从而把“海量知识容量”与“低单步算力”解耦，并用均衡辅助损失防止所有 token 挤爆同一专家；**Gated DeltaNet** 则把历史键值压缩进固定尺寸状态矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，靠衰减门 $\alpha_t$ 遗忘旧背景、靠擦写步长 $\beta_t$ 精准覆盖旧键，与全 Softmax GQA 按 3:1 混排即可在 256k 上下文下削减约四分之三的 KV 显存。

<a name="sec-4-4-1"></a>

### 4.4.1 稀疏 Top-$k$ MoE 路由器：数学机制、负载均衡与活跃参数算术

#### 1. 物理直觉与手算玩具例

稀疏 MoE 用 $E$ 个小型并行前馈子网（称为“专家”）替换 Transformer 原本硕大的单个稠密 FFN，并在每层前放置一个轻量线性门控路由器 $\mathbf{W}_r \in \mathbb{R}^{E \times d}$。每个 token 进入该层时，路由器只挑出得分最高的 $k$ 个专家（$k \ll E$）参与计算，其余 $E - k$ 个专家保持休眠。不同模态 token（文本、语音、图像块）因此可以自发分流到专长各异的子空间，避免互相挤压容量。

手算一个 $E=8,\ k=1$ 的负载均衡极值例（对应实验 `E04-13`）：当一批 8 个 token 均匀分配给 8 个专家（每专家分得比例 $f_e = 1/8$，平均路由概率 $P_e = 1/8$）时，负载均衡辅助损失 $\mathcal{L}_{\mathrm{aux}} = 8 \sum_{e=1}^8 (1/8)(1/8) = 1.0$；一旦路由器发生**专家坍塌**（所有 token 以概率 $1$ 全部涌向 0 号专家，$f_0=1, P_0=1$，其余为 $0$），损失升至 $\mathcal{L}_{\mathrm{aux}} = 8 \times (1\times 1) = 8.0$。

#### 2. 零跳步数学推导与界限证明

给定第 $i$ 个 token 的隐状态 $\mathbf{x}_i \in \mathbb{R}^d$，路由器先计算专家概率分布 $\mathbf{p}_i = \operatorname{softmax}(\mathbf{W}_r \mathbf{x}_i) \in \Delta^{E-1}$，选出前 $k$ 大索引集合 $\mathcal{S}_k(\mathbf{x}_i)$，并对选中权重重新归一化后再加权求和各专家输出：

$$\tilde{g}_{i,e} = \frac{p_{i,e}}{\sum_{j \in \mathcal{S}_k(\mathbf{x}_i)} p_{i,j}} \quad (e \in \mathcal{S}_k(\mathbf{x}_i)), \qquad \mathbf{y}_i = \sum_{e \in \mathcal{S}_k(\mathbf{x}_i)} \tilde{g}_{i,e}\,\mathrm{FFN}_e(\mathbf{x}_i) \tag{4-24}$$

为了防止所有 token 都涌向少数热门专家导致训练崩溃，Switch/GShard 范式在批次 $N$ 个 token 上统计第 $e$ 个专家的离散派发占比 $f_e$ 与连续平均路由概率 $P_e$，构造可微辅助损失：

$$\begin{aligned}
f_e &= \frac{1}{k N}\sum_{i=1}^{N}\mathbb{I}\!\left[e \in \mathcal{S}_k(\mathbf{x}_i)\right], \qquad
P_e = \frac{1}{N}\sum_{i=1}^{N} p_{i,e}, \qquad
\sum_{e=1}^{E} f_e = \sum_{e=1}^{E} P_e = 1, \\
\mathcal{L}_{\mathrm{aux}} &= E \sum_{e=1}^{E} f_e P_e
\end{aligned} \tag{4-25}$$

**界限与退化自检**：当专家路由与派发一致均匀（$f_e = P_e = 1/E$）时，$\mathcal{L}_{\mathrm{aux}} = E \cdot E \cdot (1/E^2) = 1$；由于 $0 \le f_e, P_e \le 1$，由 $\sum_e f_e P_e \le (\max_e f_e)\sum_e P_e \le 1$，上界精确为 $\mathcal{L}_{\mathrm{aux}} \le E$，且在完全单专家坍塌时取等号。在算力侧，若每层无共享专家，FFN 每 token 活跃计算占比精确等于稀疏度：

$$\rho_{\mathrm{FFN}} = \frac{k}{E}, \qquad \mathrm{Speedup}_{\mathrm{FFN}} = \frac{E}{k} \tag{4-26}$$

将 **Qwen3-Omni Thinker** 的公开结构代入实验 `E04-14`：48 层、$d=2048$、$E=128$ 个 SwiGLU 专家、Top-8 激活、单专家 $d_{\mathrm{ff}}=768$、32 查询头与 4 KV 头（$d_h=128$）。程序算得总参数量为 **$30.53\ \mathrm{B}$**、活跃参数量为 **$3.35\ \mathrm{B}$**（FFN 稀疏比 $1/16$），与官方公布的 `30.5B total / 3.3B active` 吻合至两位小数。

<a name="sec-4-4-2"></a>

### 4.4.2 Qwen2.5-Omni 与 Qwen3-Omni：从滑窗 DiT 到全 MoE 因果 234 ms 架构

阿里通义千问的 Qwen-Omni 系列清晰地展示了开源全模态架构的两代跃迁：

1. **Qwen2.5-Omni（`arXiv:2503.20215`，2025 年 3 月）**：确立了 Thinker–Talker + TMRoPE 的现代标准范式。输入端沿用 Whisper-large-v3 派生的 25 Hz 音频编码器（2 秒分块注意力）；主干为稠密 Qwen2.5-7B Thinker 配 24 层（$d=896$）Talker；波形渲染采用 **22 层滑窗流匹配 DiT** 后接改进型 BigVGAN。其 DiT 每块含 `block_size = 24` token，受限块掩码覆盖前看 2 块、当前 1 块与后看 1 块（共 4 块感受野），开源默认 10 步 Euler 积分（论文未披露默认步数）。
   - **选型许可警示**：Qwen2.5-Omni 权重采用**分裂许可**——7B 版本为 Apache-2.0（可商用），但 3B 版本为 Qwen Research License（非商用），工程落地时不宜误将 3B 权重投入生产环境。
2. **Qwen3-Omni（`arXiv:2509.17765`，2025 年 9 月，全系 Apache-2.0）**：把音频前端、双系统主干和声码器全部推倒重铸，实现冷启动理论首包延迟 **234 ms**（音频-only 约 211 ms，音视频约 507 ms；论文未披露 234 ms 在各子模块间的逐毫秒拆分）：
   - **AuT（Audio Transformer，约 0.6B）**：彻底放弃 ASR 偏向严重的 Whisper，从零在 **2,000 万小时**监督音频上预训练；128 维梅尔谱（100 Hz）经 Conv2D **$8\times$ 降采样**至 **$12.5\ \mathrm{Hz}$**，并采用 **1 s ～ 8 s 动态块注意力窗口**支持最高 40 分钟流式音频缓存（内部精确层数与宽度论文未披露）。
   - **全 MoE Thinker + MoE Talker + 5 层 MTP（整包约 35.3B）**：Thinker 升级为 **30.5B（3.3B 活跃）**稀疏 MoE；Talker 同步升级为 **3B-A0.3B** MoE，负责在 $12.5\ \mathrm{Hz}$ 上预测主码本 $a_{t,0}$；紧随其后的 **5 层 MTP 子网（约 80M）**在单帧内补齐剩余 15 层残差码本（共 16 层、$V_q=2048$）。部署显存核算须留意：`30.5B` 仅指 Thinker 主干，完整 `Instruct` 权重（含 Talker、AuT、ViT、MTP 与 Code2Wav）合计约 **35.3B 参数**，BF16 静态权重即占约 $70+\ \mathrm{GiB}$。
   - **Code2Wav 严格因果卷积声码器（约 200M）**：彻底砍掉 Qwen2.5-Omni 必须攒齐当前块加 1 块前瞻（共 48 token，实验 `E04-15`）且要跑多步 ODE 积分的滑窗 DiT，改用零前瞻的轻量因果卷积网络（`hidden_size=1024`），经两级因果上采样直出 $24\ \mathrm{kHz}$ 波形：
     $$U_{\mathrm{total}} = (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 480 \times 4 = 1{,}920 \implies 12.5\ \mathrm{Hz} \times 1{,}920 = 24{,}000\ \mathrm{Hz} \tag{4-27}$$
     只要第 1 帧 16 码本向量从 MTP 吐出，Code2Wav 无需等待任何未来帧即可立刻渲染首段 $80\ \mathrm{ms}$ 波形。

| 维度 | Qwen2.5-Omni (`2503.20215`) | Qwen3-Omni (`2509.17765`) | Qwen3.5-Omni (`2604.15804`) | Qwen3.8-Omni-Flash (`2609.25611`) |
|---|---|---|---|---|
| **权重开放性** | 7B Apache-2.0 / 3B NC | 开源（Apache-2.0） | 闭源 API（公开技术报告） | 闭源 API（开源 Harness） |
| **参数规模** | 7B 稠密（含 Talker 约 11B） | Thinker **30.5B-A3.3B** / Talker 3B-A0.3B（整包 **约 35.3B**） | **数千亿级 MoE**（精确值未披露） | 沿用 Qwen3.8-Flash-Next 约 **125B / 6B 活跃**布局（全模态总参未单列） |
| **音频前端** | Whisper-large-v3（25 Hz） | AuT 约 0.6B（20M 小时，12.5 Hz） | AuT + 多码本（支持 >10 小时音频） | 原生多通道音频 + 空间音视频 |
| **主干注意力** | 全 Softmax GQA + TMRoPE | 全 Softmax GQA MoE + TMRoPE | **3:1 混合注意力**（DeltaNet+GQA） | 稀疏 MoE（原生 **1M** 上下文） |
| **声码器与对齐** | 滑窗 DiT（LB=2/LA=1）+ BigVGAN | 5L MTP + **Code2Wav 因果卷积（234 ms）** | 混合 MoE Talker + **ARIA** 交错对齐 | 低延迟流式 + 智能体规划/工具调用 |
| **强化学习路线** | SFT / RLHF（细节未披露） | **GSPO 序列级策略优化**（→ 第 11 章） | GSPO 家族 RL（细节未披露，→ 第 11 章） | 多模态智能体推理 RL（→ 第 11 章） |

<a name="sec-4-4-3"></a>

### 4.4.3 `[★★ 进阶选读]` Qwen3.5-Omni 与 Qwen3.8-Omni-Flash：3:1 Gated DeltaNet 混合注意力与 ARIA

> **勘误提醒与阅读提示**：请留意 Qwen3.5-Omni（`arXiv:2604.15804`）属于**数千亿参数级**闭源商业 API 模型（Plus/Flash/Light 分级，精确总参/活跃参数论文未披露），不宜将其与开源 `30B-A3B` 的 Qwen3-Omni 混淆。虽然 Qwen3.5-Omni 与 Qwen3.8-Omni-Flash 未开放权重，但两篇技术报告揭示了超长全模态上下文（256k 至 1M token、10 小时以上连续音频）的两项核心架构创新：**3:1 Gated DeltaNet 混合注意力**与 **ARIA 自适应交错对齐**。

#### 1. Gated DeltaNet 线性状态递推（五步剖析）

在第 4.3.3 节我们看到，48 层全 Softmax GQA 模型在 256k 上下文下的单路 KV 缓存高达 **$24.00\ \mathrm{GiB}$**（实验 `E04-16`），连单张 24 GiB 显卡都放不下一条会话的缓存。Qwen3.5-Omni 在 Thinker 与 Talker 中均采用 **3:1 混合注意力拓扑**：每 4 层包含 **3 层 Gated DeltaNet 线性注意力**（`arXiv:2412.06464`）与 **1 层全 Softmax GQA 注意力**。

- **物理直觉**：普通加性线性注意力按 $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ 把所有历史键值对累加到一块固定矩阵里，像一块永不擦除的白板——写到第 10 万个 token 时，新旧笔迹糊成一团串扰噪声。Gated DeltaNet 给这块状态矩阵装上了两个数据驱动阀门：**全局遗忘衰减门 $\alpha_t \in (0,1)$** 与**按需擦写步长 $\beta_t \in (0,1)$**，每次写入新键前先把沿该键方向残留的旧值精准擦掉，再写进新值。
- **极小手算玩具例**（对应实验 `E04-16`）：设单位范数键 $\mathbf{k} = [0.6, 0.8, 0, 0]^\top$（$\|\mathbf{k}\|_2=1$）。第 1 步写入旧值 $\mathbf{v}_{\mathrm{old}} = [2, -1, 3, 0.5]^\top$；第 2 步对**同一个键**覆写新值 $\mathbf{v}_{\mathrm{new}} = [-0.5, 4, 1, -2]^\top$，再用查询 $\mathbf{q} = \mathbf{k}$ 读取：
  - 普通加性线性注意力给出 $\mathbf{o}_{\mathrm{add}} = (\mathbf{v}_{\mathrm{old}}\mathbf{k}^\top + \mathbf{v}_{\mathrm{new}}\mathbf{k}^\top)\mathbf{k} = \mathbf{v}_{\mathrm{old}} + \mathbf{v}_{\mathrm{new}} = [1.5, 3, 4, -1.5]^\top$，串扰误差 $\|\mathbf{o}_{\mathrm{add}} - \mathbf{v}_{\mathrm{new}}\|_2 = \|\mathbf{v}_{\mathrm{old}}\|_2 \approx \mathbf{3.7749}$。
  - Gated DeltaNet 在 $\alpha_t = 1, \beta_t = 1$ 下精准擦除旧值，读取结果 $\mathbf{o}_{\mathrm{delta}} = \mathbf{v}_{\mathrm{new}}$，覆写误差精确归零（实测 $1.1\times 10^{-16}$）。
- **零跳步精确推导与退化自检**：设每个头的固定尺寸联想记忆状态矩阵为 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，单步状态转移与输出读出定义为：
  $$\mathbf{S}_t = \mathbf{S}_{t-1}\!\Big(\alpha_t\big(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\big)\Big) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t \tag{4-28}$$
  直接展开矩阵乘积，即可清晰暴露“**全局衰减 $-$ 精准擦除 $+$ 写入新值**”三项语义，并检验单位键覆写时的精确性：
  $$\begin{aligned}
  \mathbf{S}_t
  &= \underbrace{\alpha_t \mathbf{S}_{t-1}}_{\mathrm{global\ decay}} - \underbrace{\alpha_t \beta_t (\mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top}_{\mathrm{erase\ old\ value\ along\ }\mathbf{k}_t} + \underbrace{\beta_t \mathbf{v}_t \mathbf{k}_t^\top}_{\mathrm{write\ new\ value}}, \\
  \mathbf{S}_t \mathbf{k}_t
  &= \alpha_t (\mathbf{S}_{t-1}\mathbf{k}_t)\!\left(1 - \beta_t \|\mathbf{k}_t\|_2^2\right) + \beta_t \|\mathbf{k}_t\|_2^2\,\mathbf{v}_t
  \;\xrightarrow{\|\mathbf{k}_t\|_2=1,\; \alpha_t=\beta_t=1}\; \mathbf{v}_t
  \end{aligned} \tag{4-29}$$
  **退化自检**：若任意另一历史键 $\mathbf{k}_{\perp}$ 与 $\mathbf{k}_t$ 正交（$\mathbf{k}_t^\top \mathbf{k}_{\perp} = 0$），则 $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{k}_{\perp} = \mathbf{k}_{\perp}$，对 $\mathbf{k}_t$ 的覆写完全不破坏正交键上的记忆。训练时还可借 Householder 矩阵的 WY 分解实现分块并行，推理时单步复杂度恒为 $O(d_k d_v)$。
- **3:1 混合显存账本**：将 48 层模型中 36 层换为 Gated DeltaNet，每层仅保留固定 FP32 状态 $H_{\mathrm{lin}} d_v d_k \cdot 4\ \mathrm{B}$，其余 12 层维持随长度线性增长的全量 KV 缓存：
  $$M_{\mathrm{KV}}^{\mathrm{hyb}}(S) = \frac{1}{4} \cdot 2 L B H_{\mathrm{kv}} S d_h b + \frac{3}{4} \cdot L B H_{\mathrm{lin}} d_v d_k b_{\mathrm{state}} \tag{4-30}$$
  在实验 `E04-16` 的 256k 上下文测试中，全量 GQA 缓存需 **$24.0000\ \mathrm{GiB}$**，3:1 混合注意力连同 36 层恒定 FP32 状态（仅占约 $36\ \mathrm{MiB}$）总共只占 **$6.0352\ \mathrm{GiB}$**，节省 **$74.85\%$**。

#### 2. ARIA 自适应速率交错对齐（Adaptive Rate Interleave Alignment）

不同语种与文本内容的 token 速率差异巨大：数字串、代码或低效 BPE 语种的文本 token 密度极高，而慢速抒情口语的音频帧密度极高。若 Thinker 与 Talker 沿用 GLM-4-Voice 那样的固定 `1:2` 交错比例，高文本密度场景下 Talker 会“跑赢”文本（引发抢跑幻觉或错读数字），慢语速场景下则会在文本结束后堆积长尾音频。**ARIA**（Qwen3.5-Omni，`arXiv:2604.15804`）用一条简洁的单调前缀速率不等式控制每步究竟排文本还是排语音：

$$\frac{N_{\mathrm{sp}}(\mathrm{prefix}) + 1}{N_{\mathrm{txt}}(\mathrm{prefix})} \le \frac{N_{\mathrm{sp}}^{\mathrm{total}}}{N_{\mathrm{txt}}^{\mathrm{total}}} = R_{\mathrm{global}} \tag{4-31}$$

只要追加下一帧语音不会让当前前缀语速比超过全局比例 $R_{\mathrm{global}}$，就发射语音帧；否则优先推进文本 token。实验 `E04-17` 验证了两种极端场景：在数字密集流（40 文本 token 对 50 语音帧，$R_{\mathrm{global}}=1.25$）下，固定 `1:2` 交错产生了高达 **$+0.75$** 的语音抢跑超调，而 ARIA 的超调严格为 **$0.0$**；在慢速抒情流（20 文本 token 对 85 语音帧，$R_{\mathrm{global}}=4.25$）下，固定 `1:2` 在末尾留下 **47 帧**未交错长尾，而 ARIA 将尾部压缩至仅 **5 帧**。

紧随其后的 **Qwen3.8-Omni-Flash**（`arXiv:2609.25611`，2026 年 9 月）承袭 `Qwen3.8-Flash-Next` 约 **125B 总参 / 约 6B 活跃**的稀疏 MoE 主干布局（论文未单独拆分全模态扩展后精确总参）并原生支持 **1M token 多模态上下文**，在保持前沿文本与代码能力的同时，将空间音视频声源定位与长程视频编辑智能体规划原生融入主干，并配套开源了上层编排框架 `Qwen-Live-Harness` 与 `Qwen-MM-Plugins`。

<a name="sec-4-4-4"></a>

### 4.4.4 `[★★ 进阶选读]` MiMo-Audio：20-RVQ 分词、4 倍块编码与涌现式音频 ICL

小米的 **MiMo-Audio**（`arXiv:2512.23808`，2025 年 12 月，Apache-2.0）沿着一条与 Thinker–Talker 迥异的路径，证明了单纯靠“速率对齐 + 超亿小时预训练规模”，就能在音频领域复现大语言模型最迷人的**涌现式上下文学习（Emergent In-Context Learning, ICL）**能力。

#### 1. 澄清 20-RVQ 与 8-RVQ 的常见混淆

核对论文与官方模型配置可明确区分两个容易混为一谈的数字：

- **`MiMo-Audio-Tokenizer`（1.2B 纯 Transformer）**：不含卷积下采样，编码器与解码器各为 32 层 Transformer（$d_{\mathrm{model}}=1280$，20 头），在 $24\ \mathrm{kHz}$ 音频上输出 **$25\ \mathrm{Hz}$**（$40\ \mathrm{ms}$/帧）表征。Tokenizer**内部训练采用 20 层非对称 RVQ**：前 2 层码本大小为 $1{,}024$（负责语义与粗声学），后 18 层码本大小为 $128$（负责精细残差），记作 $[1024, 1024, 128 \times 18]$。
- **`MiMo-Audio-7B` 建模接口**：语言模型并不需要吞下全部 20 层，而是只接入**前 8 层 RVQ**，原始速率为 $25\ \mathrm{Hz} \times 8 = 200\ \mathrm{tokens/s}$。

#### 2. 块编码器（Patch Encoder $P=4$）与速率均衡化数学

每秒 200 个离散 token 仍是文本语速的约 50 倍。若直接送入 7B LLM，上下文窗口根本塞不下几组“输入音频 $\to$ 目标音频”的少样本示范（Few-shot Demonstrations）。MiMo-Audio 引入 **Patch Encoder（6 层，$d_{\mathrm{local}}=1024$）— 7B Qwen2 主干 — Patch Decoder（16 层）** 三段式架构，将连续 $P = 4$ 个 $25\ \mathrm{Hz}$ 帧（共 $4 \times 8 = 32$ 个离散码元）聚合成单个连续块向量，把主干序列速率压至 **$6.25\ \mathrm{Hz}$**（$160\ \mathrm{ms}$/块）：

$$\begin{aligned}
\mathbf{u}_m &= \mathbf{W}_{\mathrm{up}}\,\operatorname{Pool}\!\left(\mathrm{PatchEnc}_{6\mathrm{L}}\!\left(\{\mathbf{E}_q(c_{4m+p,\,q})\}_{p=0..3,\,q=1..8}\right)\right) \in \mathbb{R}^{d_{\mathrm{llm}}}, \\
P\!\left(\mathbf{C}_m \;\middle|\; \mathbf{h}_m\right) &= \prod_{p=0}^{3}\prod_{q=1}^{8} P_{\mathrm{PatchDec}}\!\left(c_{4m+p,\,q} \;\middle|\; \mathbf{h}_m,\, \mathbf{C}_{m,\mathrm{causal}}\right)
\end{aligned} \tag{4-32}$$

从实验 `E04-05` 的算术可见，$P=4$ 块分组把主干相对帧级（$25\ \mathrm{Hz}$）的二次注意力开销削减了 $P^2 = \mathbf{16\times}$，相对全展平（$200\ \mathrm{Hz}$）更削减了 $(PQ)^2 = \mathbf{1{,}024\times}$。

更重要的是，**$6.25\ \mathrm{Hz}$ 恰好落在与文本 BPE（约 $3\sim 6\ \mathrm{tokens/s}$）同一数量级的密度区间**。配合超过 **1 亿小时**的多样化音频与图文交错无监督预训练，7B 主干自发涌现出跨音频类比电路，无需微调即可通过少量上下文示范完成音色转换、语音编辑与风格迁移。

<a name="sec-4-4-5"></a>

### 4.4.5 多元开源全模态生态与“为何 Llama 4 开源权重不含原生音频”

除 Qwen-Omni 与 MiMo-Audio 外，2025～2026 年开源生态沿着端侧轻量、全模态统一生成与超大稀疏 MoE 三条轴线迅速补齐：

| 模型家族 | 论文 / 许可 | 总参 / 活跃参 | 音频与多模态架构特色 | 输出模态 |
|---|---|---|---|---|
| **Gemma 4**（Google） | `2607.02770` · **Apache-2.0** | `E2B` / `E4B` / `12B Unified`（**仅此三档支持音频**）；`26B-A4B` / `31B`（**无音频**） | 端侧 MatFormer + PLE；`E2B`/`E4B` 配约 **305M** 连续音频编码器，**12B Unified** 为无编码器原生块；**`26B-A4B` 与 `31B` 仅支持图文视频、不支持音频输入** | 文本（含可调思考模式） |
| **Fun-Audio-Chat**（阿里通义） | `2512.20156` · **Apache-2.0** | `8B` / `30B-A3B` / `Duplex` | 双分辨语音表征 + Core-Cocktail 训练，兼顾 S2S 对话与音频理解（8B VoiceBench `83.21%`） | 文本 + 流式语音 |
| **MiDashengLM**（小米） | `2508.03983` · **Apache-2.0** | `7B`（公开数据全复现） | Dasheng 通用音频编码器 + `ACAVCaps` 广义标注，融合语音/音效/音乐（MMAU `74.90%`） | 文本（理解与推理） |
| **Liquid AI LFM2 / 2.5 / 3-Audio** | `2511.23404` · **LFM Open v1.0（年营收 `≤ $10M` 免费商用，`L15`）** | `1.5B`（LFM2/2.5）/ `2B`（LFM3） | 端侧混合门控短卷积 + GQA 交错 S2S；LFM2 配 FastConformer+Mimi，LFM3 自研因果编码器 + 74M `LiquidCodec` | 文本 + 交错语音 |
| **Ming-Omni & Ming-Flash-Omni / 2.0**（蚂蚁） | `2506.09344` & `2510.24821` · MIT / CC BY 4.0 | **100B–104B / 约 6.1B 活跃** | Ling-Flash 稀疏 MoE + **跨模态双平衡路由**；统一语音、音效、音乐与图像生成编辑 | 文本 + 语音/音频/音乐 + 图像 |
| **LongCat-Flash-Omni**（美团） | `2511.00279` · **MIT** | **560B / 27B 活跃** | **捷径连接 MoE（ScMoE）+ 零计算专家**，支持低延迟实时流式语音重建 | 文本 + 流式语音 |
| **Baichuan-Omni-1.5**（百川） | `2501.15368` · **Apache-2.0 + 社区许可（<1M DAU 免费商用，非无条件 Apache-2.0）** | `11B` 级全模态 | $12.5\ \mathrm{Hz}$ 8 层 RVQ 统一语音-视觉-文本架构；商用前须核验 DAU 门槛条款 | 文本 + 语音 |
| **Phi-4-Multimodal**（微软） | `2503.01743` · **MIT** | **约 5.6B**（128K 上下文） | 冻结 Phi-4-Mini 主干 + **Mixture-of-LoRAs** + 24 层 Conformer 编码器（$12.5\ \mathrm{Hz}$） | 文本 |
| **Llama 4 Scout / Maverick**（Meta，对照） | [Meta 官方博客](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)（2025-04）· Llama 4 Community | 109B-A17B / 400B-A17B | 早融合视觉-文本 MoE；**官方开源权重明确不含原生公开音频 S2S 输入输出** | 文本 + 代码（无原生音频） |

![图23 2025–2026 全模态 MoE 旗舰总参数、活跃参数与端侧/云端部署带对比](../figures/fig23_ch04_moe_active_params.png)

观察**图 23** 可以看清一条分明的结构规律：纵轴总参数量从 1.5B～5B 跨度到 560B（两个数量级），但横轴单步活跃参数量却高度收敛在 **2B ～ 27B** 的流式可解码区间内。同时，**Meta Llama 4** 与 **Chameleon**（`2405.09818`）、**Emu3**（`2409.18869`）等视觉-文本统一模型未将原生音频纳入开源权重，并非偶然疏忽，而是因为**把静态 2D 视觉架构直接照搬到实时音频会撞上三堵硬墙**：

1. **严格一维因果时钟**：图像是离线可全图双向观察的静态网格；流式语音是 $40\sim 80\ \mathrm{ms}$ 滴答推进的因果流。
2. **语义与声学二元对立**：文本 token 纯属离散符号；语音同时缠绕着离散字词与连续基频、音色、空间混响。
3. **双向全双工轮次博弈**：图文对话严格一问一答；语音交互要求边听边说、容忍附和回馈并瞬间响应打断（详见第 9 章）。

<a name="sec-4-4-6"></a>

### 4.4.6 失效边界

> **本节失效边界**：稀疏 MoE 全模态模型虽将单步算力压低至 $5\%\sim 11\%$，但在单并发本地推理时仍须将**全部总参数**驻留显存——例如 `Qwen3-Omni-30B-A3B` 完整 Instruct 整包约 `35.3B`，BF16 权重即占约 $70+\ \mathrm{GiB}$（单卡 80 GiB 在未开 FP8 或解耦前余量紧绷），`560B-A27B` 则需多卡集群；且专家路由抖动会给 token 级强化学习带来剧烈方差（需改用第 11 章的序列级 GSPO）。此外，MiMo-Audio 的 $P=4$ 块编码天然引入 $160\ \mathrm{ms}$ 攒块延迟，并不适合要求低于 $100\ \mathrm{ms}$ 亚块级反应的超低延迟全双工场景。

---

<a name="sec-4-5"></a>

## 4.5 闭源商业全模态前沿（2026-12 快照）与架构选型边界

> **时效性隔离声明（2026-12 快照）**：本节整理截至 **2026 年 12 月 7 日**的闭源商业全模态与实时语音前沿动态。商业 API 的模型代号、吞吐与定价随季度快速演进，本节仅提炼其中具有持久教学价值的**系统架构分叉与收敛趋势**；具体基准榜单与单位分钟成本详表请分别查阅第 13 章与第 10 章，以及仓库内的日期戳快照。

<a name="sec-4-5-1"></a>

### 4.5.1 商业前沿演进与三大架构收敛范型（2026-12 快照）

自 2024 年 OpenAI **GPT-4o**（系统卡 `arXiv:2410.21276`，奠定原生多模态语音交互与声音克隆安全评测基准）与 Google **Gemini 1.5**（`arXiv:2403.05530`，以 1M～2M 上下文稀疏 MoE 率先解锁长达 19 小时原生音频理解）揭开帷幕以来，闭源商业体系迅速从单一端到端演示演进至全双工、可调深度思考与主动音视频感知。随后 **Gemini 2.5**（`arXiv:2507.06261`）进一步实现大语言模型原生语音 token 生成与自然语言提示韵律控制，而截至 2026 年 12 月，主流商业前沿已分化并收敛为三大工程范型：

| 商业体系 / 旗舰代号 | 发布时间（快照） | 输入 / 输出模态 | 上下文与延迟口径 | 核心系统架构特征 |
|---|---|---|---|---|
| **OpenAI `gpt-realtime-2.1` & `gpt-live-1.1`**（承接 GPT-4o `2410.21276`） | 2026-07-06（2.1）；**2026-11-19**（live-1.1） | `2.1`: 音频/文本/图像 → 音频/文本/工具；`live-1.1`: 全双工音频 ↔ 音频（+转写） | `2.1`: 128K；`live-1.1`: 官方文档**未公开精确毫秒延迟**，支持 WebRTC 待机唤醒 | **解耦双层全双工范型**：实时全双工音频媒体前端（含轻量 `Quip` 档与 5～60 s WebRTC Standby 待机降本）+ 异步后端深度推理/工具模型 |
| **Google `Gemini 3.8 Live` & `Gemini 4 Live`**（承接 1.5 `2403.05530` / 2.5 `2507.06261`） | 2026-09-15（3.8 Live）；**2026-12-02**（4 Live） | 文本、图像、音频、实时视频 → 文本、原生音频、工具 | 131K 输入 / 65K 输出；Gemini 4 Live 官方公开 **0.39 s 首包音频延迟（TTFA）** | **统一“边说边想”实时端点范型**：内置可调 `thinking_level` 后台异步思考（3.8 Live 另提供 Extended Thinking）+ **Proactive Video** 主动音视频触发 |
| **Alibaba `Qwen3.5-Omni` & `Qwen3.8-Omni-Flash`** | 2026-03（3.5）；2026-09-22（3.8-Flash） | 文本、图像、视频、多通道/空间音频 → 流式文本、语音、工具 | 3.5 为 256K（>10 小时音频）；3.8-Flash 达 **1M token** | **超长上下文稀疏 MoE 智能体范型**：3:1 混合注意力与 MoE 共训，开源上层编排框架 `Qwen-Live-Harness` 与 `Qwen-MM-Plugins` |
| **Amazon `Nova 2.5 Sonic`**（承接 Nova 2 Sonic） | 2025-12（2.0）；**2026-10-05**（2.5） | 语音、文本 → 7 语种表现力语音、文本、异步工具 | 扩展至 **256K 上下文**（AWS Bedrock 托管，音频 `$3/$12` 价格不变） | 统一语音编码器 + LLM + 语音渲染器事件驱动双向流式 S2S，支持非阻塞异步工具调用与字母数字/地址防幻觉 |
| **xAI `Grok Voice`**（`Grok Voice 3.0` / `think-fast`） | 2025～2026 持续迭代 | 20+ 语种双向语音 ↔ 语音 + 工具 | 实时 WebSocket S2S（直连 API `$0.08/min` 音频输入） | 原生双向 WebSocket 语音智能体，内置打断处理与快速思考模式（`grok-voice-think-fast-1.0`） |
| **Mistral `Voxtral 3` 商业语音栈** | **2026-10-20** | 50+ 语种流式语音/文本 → 35+ 语种可控语音 + 工具 | 企业级 WebRTC/SIP 实时 SDK | 混合语音栈整合 Transcribe 3（带说话人分离与上下文偏置）、Mini TTS 3 与 Voice Agent SDK（语义 VAD/EOT） |
| **ByteDance `SeedRealtime`** | **2026-08-05**（商用发布，无公开 arXiv 白皮书） | 连续音频 + 实时视频 + 文本 → 流式语音 + 文本 | 低延迟实时流式（精确毫秒指标未公开发表） | 原生**音视频全双工**（由 *Seeduplex* 演进），支持边看边听边说、视觉同音词消歧与无提示主动发言 |
| **Apple `AFM` 封闭生态边界**（`2507.13575`） | 2025-07 技术报告；2026 迭代 | 端侧紧凑模型 + Private Cloud Compute 服务端 | 端侧 KV 共享量化 + 服务端 PT-MoE（**无公开可下载音频权重**） | 封闭端云协同体系；苹果在公开研究侧另发表 **SpeLangy**（`arXiv:2510.20860`，3.8B 数据中心交错预训练）与 **SALAD**（`arXiv:2510.13632`，跨模态蒸馏防文本遗忘） |
| **Hume AI `EVI 2/3` & `Octave`（历史注记）** | 2024-09 ～ 2025-07；**2026-11-13 永久停服** | 语音、韵律、文本 → 共情语音、文本 | 历史参考（公共 EVI 与 TTS API 已下线） | 早期探索情感韵律端到端 S2S 与零样本共情声音定制的先驱；**仅作历史架构对照，不应列入现役选型** |

从上述商业格局中，可以提炼出两条超越单家厂商生命周期的**恒久架构规律**：

1. **“快嘴”与“深脑”的异步解耦成为必选项**：单靠一个死锁在 $80\ \mathrm{ms}$ 帧钟上的全双工主干，难以在复杂数学推理或长链工具调用中保住高准确率（即第 1 章提及的 VERA 低延迟平台效应）。无论像 `gemini-4-live` 那样在统一模型内部引入后台异步 `thinking_level`，还是像 `gpt-live-1.1` 那样把实时音频前端与后端深度推理大模型彻底拆成两套计费与调度层级，本质都在用**双速计算**打破“低延迟”与“高智商”的零和博弈。
2. **输入从“听觉被动轮询”迈向“音视频主动触发”**：`gemini-4-live` 的 Proactive Video、`SeedRealtime` 的主动插话以及开源侧 MiniCPM-o 4.5 的 1 Hz 主动门控共同证明，全模态交互的终点不再是等用户说完再回答，而是让模型持续注视画面与环境声、自行判断“此刻是否应该开口”（具体全双工五态机与回馈词判别详见第 9 章）。

![图24 2024–2026 开源与闭源全模态语言模型架构谱系与能力边界总览](../figures/fig24_ch04_omni_model_landscape.png)

读**图 24** 时，可顺着横轴“流式实时与全双工能力”和纵轴“多模态上下文与通用推理纵深”两个维度定位每类架构：右上角由稀疏 MoE + 异步思考模型占据，左下至中左由端侧小参数模型与纯理解适配器占据，而历史停服节点（Hume EVI）则以淡灰虚线标出，提醒读者关注商业 API 的供应商锁定风险。

<a name="sec-4-5-2"></a>

### 4.5.2 工程选型边界与多约束可行性判定

面对琳琅满目的开源与商业全模态方案，工程师不应仅看论文里的单一评测分，而应先用一条**硬约束可行性判别式**过滤候选集（对应实验 `E04-18`）：

$$\mathcal{F}(\mathrm{req}) = \Big\{ m \in \mathcal{M} \;\Big|\; V(m) \le V_{\max} \;\wedge\; L_{\mathrm{TTFA}}(m) \le L_{\max} \;\wedge\; H_{\mathrm{aud}}(m) \ge H_{\min} \;\wedge\; \mathrm{Lic}(m) \models \mathcal{C}_{\mathrm{biz}} \Big\} \tag{4-33}$$

其中四项门槛依次检验**单机/集群显存上限 $V_{\max}$**、**首包音频延迟预算 $L_{\max}$**、**连续音频上下文时长 $H_{\min}$** 以及**四层许可合规谓词 $\mathcal{C}_{\mathrm{biz}}$**（代码、权重、上游数据与推理依赖均须核验，仓库锁表见 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)）。下表给出四大典型工程画像的落地选型对照：

| 工程场景画像 | 核心硬约束 | 推荐架构路线与代表模型 | 常见选型陷阱提醒 |
|---|---|---|---|
| **端侧离线全模态交互** | 内存 $<12\ \mathrm{GiB}$、可商用开源、需语音输出 | 轻量单主干 TDM + 轻量语音头（如 **MiniCPM-o 4.5**，Apache-2.0，9B） | 避开仅开源 7B 商用的 Qwen2.5-Omni-3B（3B 为非商用研究许可） |
| **私有化低延迟生产客服** | 单卡 80 GiB（H100/H200）、TTFA $<250\ \mathrm{ms}$、商用开源 | 全 MoE Thinker–Talker + 因果卷积（如 **Qwen3-Omni-30B-A3B**，Apache-2.0，234 ms） | 完整 Instruct 整包约 `35.3B`（BF16 权重即占 $70+\ \mathrm{GiB}$），单张 80 GiB 卡须配 FP8 量化或双卡解耦 |
| **超长会议/视频理解（>2 小时）** | 连续音频 $\ge 10\ \mathrm{h}$、256K～1M 上下文 | 混合线性注意力 MoE 云端 API（**Qwen3.5-Omni / 3.8-Omni-Flash**）或前端动态剪枝（第 12 章） | 开源技术报告不等于开放权重——Qwen3.5/3.8-Omni 仅为闭源 API |
| **端侧听觉理解转文本/工具** | 内存 $<8\ \mathrm{GiB}$、仅需文本/工具输出 | 紧凑连续编码器 + MatFormer / LoRA：**Gemma 4 E2B/E4B/12B Unified**（Apache-2.0）、**Phi-4-Multimodal**（MIT） | 注意 Gemma 4 的 **`26B-A4B` 与 `31B` 不支持音频**；Audio Flamingo 3 为非商用；Llama 4 开源权重不含原生音频 |

<a name="sec-4-5-3"></a>

### 4.5.3 失效边界

> **本节失效边界**：闭源商业全模态 API 虽然省去了多卡显存运维与双系统 Serving 工程，但在需要数据本地不出域、自定义声学前端（如多麦阵列波束成形直连，见第 14 章）、或要求业务长期不受单家云厂商停服与涨价冲击（参见 2026 年 11 月 Hume AI API 永久停服案例）的关键场景中，纯闭源路线存在不可转移的供应链风险。

---

<a name="sec-4-6"></a>

## 4.6 失效边界与 18 道练习（E04-01 ～ E04-18）

<a name="sec-4-6-1"></a>

### 4.6.1 全章核心机制失效边界总表

在动手跑练习前，先用一张速查表收束本章五组核心机制的一句话可证伪失效边界：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代/补救手段 |
|---|---|---|---|
| **线性延迟模式 $\Delta_q=q-1$** | 离线或中等延迟多码本生成（$Q \le 4$） | 当 $Q \ge 16$ 且 $f_r=12.5\ \mathrm{Hz}$ 时首帧延迟 $\ge 1.28\ \mathrm{s}$，超过实时对话 $300\ \mathrm{ms}$ 阈值 | 改用深度子网络（RQ-Transformer / 5 层 MTP） |
| **统一词表单流交错** | 具备大规模文本回放与稳定归一化 | 音频帧率远超文本且无 QK-Norm/z-loss 时，配分函数竞争引发文本损失漂移与“语音税” | 分离并行输出头（Kimi-Audio）或 Thinker–Talker 解耦 |
| **Thinker–Talker 与 40 ms TMRoPE** | 半双工或配状态同步的实时音视频交互 | Thinker 不感知 Talker 实际打断截断位置会导致声学反馈盲区；$40\ \mathrm{ms}$ 刻度无法分辨亚帧瞬态 | 增加打断截断回写机制（第 9～10 章）或提高时钟精度 |
| **稀疏 Top-$k$ MoE 与 3:1 DeltaNet** | 高并发云端 Serving 或 256k+ 超长上下文 | 单路部署仍须全量总权重驻留显存；线性状态在超容量键值碰撞时回忆精度弱于全 Softmax | 保留 1/4 全注意力层周期刷新 + 异构量化（第 12 章） |
| **固定比例交错（如 1:2）** | 语种与 token 密度高度均匀的朗读语料 | 遇数字/代码密集段产生语音抢跑超调，遇慢语速产生长尾堆积 | 切换为 ARIA 自适应单调前缀速率交错 |

<a name="sec-4-6-2"></a>

### 4.6.2 18 道零 GPU 练习（E04-01 ～ E04-18）

以下 18 道练习均配有纯 NumPy 零 GPU 确定性实现，入口位于 [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py)，底层算法核拆分为 [`delay_pattern.py`](../codes/chapters/ch04/core/delay_pattern.py)、[`rope_tmrope.py`](../codes/chapters/ch04/core/rope_tmrope.py) 与 [`attention_kv_cache.py`](../codes/chapters/ch04/core/attention_kv_cache.py)。在仓库根目录运行以下命令即可一次性验证全部 18 组数值结果（总耗时低于 $0.05\ \mathrm{s}$）：

```bash
.venv/bin/python -m codes.chapters.ch04.chapter04_experiments
```

下表按学习梯度将 $18$ 道练习划分为两个层级，便于结合正文按需选做：

| 练习层级 | 涵盖题号 | 核心训练主题 | 对应正文小节 |
|---|---|---|---|
| **基础与核心练习** | [E04-01](#e04-01)～[E04-12](#e04-12) | 多流分解、延迟与块编码、单流交错、配分竞争、连续桥接、TMRoPE 与双系统显存 | §4.1～§4.3 |
| **★ 进阶与前沿延伸练习** | [E04-13](#e04-13)～[E04-18](#e04-18) | 稀疏 MoE 路由与算力缩放、因果 Code2Wav、Gated DeltaNet 混合缓存、ARIA 与选型审计 | §4.4～§4.5 |

<a id="e04-01"></a>

#### E04-01：四种多流自回归步数、注意力开销与首帧延迟对比

**题目**：给定一段 $D = 8\ \mathrm{s}$、帧率 $f_r = 12.5\ \mathrm{Hz}$（$T_a = 100$ 帧）、$Q = 8$ 个码本的离散语音流。依据式 (4-3)、式 (4-5) 与式 (4-10)，分别计算展平、并行、MusicGen 线性延迟（$\Delta_q = q - 1$）与 RQ-Transformer（声学延迟 $\Delta_{\mathrm{ac}} = 1$）的：（1）全局自回归步数 $S$；（2）全局因果注意力对数及线性延迟相对展平的占比；（3）第 1 帧全部 $Q$ 个码本完整就绪的理论延迟。

**参考答案**：每帧时长为 $1/f_r = 80.0\ \mathrm{ms}$，逐项代入核对：

- **全局步数**：展平需 $S_{\mathrm{flat}} = Q T_a = 800$ 步；并行与 RQ-Transformer 全局主干均为 $S = T_a = 100$ 步；线性延迟为 $S_{\mathrm{delay}} = T_a + Q - 1 = 107$ 步。
- **因果注意力对数**：展平为 $800 \times 801 / 2 = 320{,}400$ 对，线性延迟为 $107 \times 108 / 2 = 5{,}778$ 对，占比仅 $5{,}778 / 320{,}400 = 0.018034$（约 $1.80\%$，二次注意力缩减约 $55.45\times$）。
- **首帧完整就绪延迟**：展平与并行为 $80.0\ \mathrm{ms}$；线性延迟须待最末码本到达，达 $8 \times 80.0 = 640.0\ \mathrm{ms}$；RQ-Transformer 为 $(1 + \Delta_{\mathrm{ac}})/f_r = 160.0\ \mathrm{ms}$。

工程启示：线性延迟虽将全局二次注意力压至展平的 $1.80\%$，但 $640.0\ \mathrm{ms}$ 首帧滞后越过实时对话 $300\ \mathrm{ms}$ 红线；RQ-Transformer 借局部深度解码器将首帧延迟稳控在 $160.0\ \mathrm{ms}$。

<a id="e04-02"></a>

#### E04-02：广义延迟偏移 $\Delta_q$ 的帧内因果验证与 Moshi 声学延迟对比

**题目**：设 $Q = 8$、$f_r = 12.5\ \mathrm{Hz}$。（1）依据式 (4-6) 的因果充要条件 $\Delta_{q'} < \Delta_q$，核验 MusicGen 线性延迟 $\Delta_q = q - 1$ 与 Moshi 声学延迟 $\boldsymbol{\Delta} = (0, \Delta_{\mathrm{ac}}, \dots, \Delta_{\mathrm{ac}})$ 各能通过时间步覆盖多少对帧内因果关系；

（2）计算 MusicGen 与 Moshi 在 $\Delta_{\mathrm{ac}} = 1$ 和 $\Delta_{\mathrm{ac}} = 2$ 下的完整帧就绪延迟；（3）在 $T_a = 4, Q = 4$ 线性延迟玩具网格中，写出网格维度与第 4 步（零基索引 $s = 3$）各码本输出的帧号。

**参考答案**：总帧内有序码本对数为 $\binom{8}{2} = 28$ 对：

- **帧内因果覆盖**：MusicGen 满足严格递增，覆盖全部 $28$ 对（严格因果成立）；Moshi 仅在语义码本 $q'=0$ 与 $7$ 个声学码本之间满足 $0 < \Delta_{\mathrm{ac}}$，故时间步仅覆盖 $7$ 对，其余 $21$ 对声学内部依赖须由 Depth Transformer 在帧内展开。
- **首帧完整延迟**：按 $(1 + \max_q \Delta_q)/f_r$ 计算，MusicGen 为 $8 \times 80 = 640.0\ \mathrm{ms}$，Moshi 在 $\Delta_{\mathrm{ac}} = 1$ 时为 $160.0\ \mathrm{ms}$、$\Delta_{\mathrm{ac}} = 2$ 时为 $240.0\ \mathrm{ms}$，每增 1 帧语义前置就多付 $80.0\ \mathrm{ms}$ 延迟。
- **玩具调度网格**：总步数 $S = 4 + 3 = 7$，网格形状为 $7 \times 4$；在 $s = 3$ 步由 $t = s - \Delta_q$ 算出四路帧号为 $(3, 2, 1, 0)$，恰好凑齐第 $0$ 帧全部码本。

工程启示：Moshi 把时间延迟严格固定在 $\Delta_{\mathrm{ac}} \in \{1, 2\}$，以恒定低延迟换取语义先行的规划窗口，并将剩余帧内耦合交由局部深度网络求解。

<a id="e04-03"></a>

#### E04-03：并行条件独立假设的不可消除互信息下界

**题目**：构造强耦合双码本联合分布：$P(0, 0) = P(1, 1) = 0.45$，$P(0, 1) = P(1, 0) = 0.05$。分别计算：（1）联合熵 $H(c_1, c_2)$ 及精确耦合模型（展平/延迟/RQ）的最优困惑度；（2）并行独立头 $P(c_1)P(c_2)$ 的最小交叉熵与困惑度；（3）依据式 (4-4) 求出不可消除的 KL 散度下界（比特）及困惑度膨胀倍率。

**参考答案**：由对称性得边缘分布均为 $P(c_1) = P(c_2) = (0.5, 0.5)$，乘积分布四格均为 $0.25$：

- **精确耦合下界**：联合熵 $H(c_1, c_2) = -2(0.45\ln 0.45 + 0.05\ln 0.05) = 1.018230\ \mathrm{nats}$，对应精确困惑度 $\exp(1.018230) = 2.7683$。
- **并行独立下界**：最优并行交叉熵等于边缘熵之和 $H(c_1) + H(c_2) = 2\ln 2 = 1.386294\ \mathrm{nats}$，对应困惑度 $\exp(2\ln 2) = 4.0000$。
- **互信息惩罚**：不可消除 KL 散度精确等于互信息 $I(c_1; c_2) = 1.386294 - 1.018230 = 0.368064\ \mathrm{nats}$，除以 $\ln 2$ 得 $0.531004\ \mathrm{bits}$；困惑度膨胀倍率为 $4.0000 / 2.7683 = 1.4449\times$。

工程启示：只要残差码本间存在显著互信息，无论并行头主干参数扩多大，都无法越过 $I(c_1; c_2)$ 的理论误差地板，这正是音频听感出现相位毛刺的根源。

<a id="e04-04"></a>

#### E04-04：RQ-Transformer 链式法则验证与深度独立权重膨胀

**题目**：（1）在微型时间–深度主干上取 $d_{\mathrm{temp}} = 8$、$d_{\mathrm{dep}} = 4$、$V_{\mathrm{txt}} = 6$、$V_{\mathrm{aud}} = 4$、$Q = 4$，核验式 (4-9) 的内心独白文本与四层残差码本条件对数概率之和是否严格等于帧联合对数概率；（2）对 6 层 $d = 1024$ 的 Depth Transformer（每层约 $12 d^2$ 参数），比较共享权重与 $K = 8$ 路深度独立权重的总参数规模。

**参考答案**：在给定种子与目标文本及四路码元 $(1, 0, 3, 2)$ 下分步求值：

- **链式分解精确性**：文本条件对数概率与 4 步逐级深度条件对数概率累加得帧联合对数概率 $-6.825390$，分解误差严格为 $0.0$，证得两级自回归无近似损失。
- **深度权重膨胀**：单套 6 层网络参数量为 $6 \times 12 \times 1024^2 = 75{,}497{,}472 \approx 75.50\ \mathrm{M}$；若为 8 个深度槽各配独立线性权重，总参数量升至 $8 \times 75.50\ \mathrm{M} \approx 603.98\ \mathrm{M}$。

工程启示：Moshi 等深度独立权重设计在单步 FLOPs 不变的前提下消除了码本间特征冲突，但自回归解码期每步须轮流搬运 8 套权重，显存带宽压力放大 $8\times$。

<a id="e04-05"></a>

#### E04-05：MiMo-Audio 块编码 $P = 4$ 压缩率与二次注意力加速

**题目**：一段 $8.0\ \mathrm{s}$ 音频经 $25\ \mathrm{Hz}$、$Q = 8$ 码本 RVQ 离散化后，输入 MiMo-Audio 块编码器（$P = 4$ 帧合并为 1 块，投影至 $d_{\mathrm{llm}} = 24$）。求：（1）原始 token 速率、LLM 有效帧率与单块物理时长；（2）总块数、每块承载码元数及输出张量维度；（3）相对帧级与全展平方案的二次自注意力削减倍数。

**参考答案**：$8.0\ \mathrm{s}$ 在 $25\ \mathrm{Hz}$ 下共 $T = 200$ 帧，代入块分组算术：

- **速率与块长**：输入速率为 $25 \times 8 = 200\ \mathrm{tokens/s}$；按 $P = 4$ 聚合后 LLM 速率降至 $25 / 4 = 6.25\ \mathrm{Hz}$，单块覆盖 $4 / 25 = 160.0\ \mathrm{ms}$。
- **张量与容量**：$8.0\ \mathrm{s}$ 音频压缩为 $200 / 4 = 50$ 个块，每块聚合 $4 \times 8 = 32$ 个离散码元，投影输出形状为 $50 \times 24$。
- **注意力加速**：二次复杂度随序列长度平方缩放，故相对帧级 $200$ 步削减 $P^2 = 16.0\times$，相对全展平 $1{,}600$ 步削减 $(P Q)^2 = 32^2 = 1{,}024.0\times$。

工程启示：块编码将音频序列压至接近文本词速的 $6.25\ \mathrm{Hz}$，大幅释放主干上下文窗口，代价是首包须至少缓存 1 个完整块（$160.0\ \mathrm{ms}$）。

<a id="e04-06"></a>

#### E04-06：GLM-4-Voice `13:26` 交错调度与 175 bps 起播缓冲

**题目**：GLM-4-Voice 采用 $f_r = 12.5\ \mathrm{Hz}$、词表 $V_a = 16{,}384$ 的单码本语音流，并按 `13:26` 固定比例交错输出文本与语音。给定 $26$ 个文本 token 与 $52$ 个语音 token，依据式 (4-12) 与式 (4-13) 求：（1）单语音 token 比特数与精确比特率；（2）交错总序列长度；（3）第 10 个语音 token 在全局生成流中的步数位置及 $10$ token 对应的起播音频时长。

**参考答案**：逐项核算比特率与交错时序：

- **极低码率**：单码元信息量为 $\log_2 16{,}384 = 14\ \mathrm{bits}$，总比特率 $R_{\mathrm{GLM}} = 12.5 \times 14 = 175.0\ \mathrm{bps}$。
- **交错位置**：$26$ 文本与 $52$ 语音恰好组成两轮完整 `13:26` 块，总长 $26 + 52 = 78$ 步；首轮先产出 $13$ 个文本 token 再吐语音，故第 $10$ 个语音 token 落在全局第 $13 + 10 = 23$ 步。
- **起播缓冲**：$10$ 个语音 token 对应 $10 / 12.5 = 0.8\ \mathrm{s} = 800.0\ \mathrm{ms}$ 的有声内容，远大于单轮语音块末尾等待。

工程启示：仅缓冲 $10$ 个语音 token 即可启动边生成边播放，既保持了文本逻辑先行的语义质量，又避免了等待整段回复结束的漫长静默。

<a id="e04-07"></a>

#### E04-07：Step-Audio `2:3` 双码本谐频对齐与总码率核算

**题目**：Step-Audio 将语义码本（$V_{\mathrm{sem}} = 1{,}024$）与声学码本（$25\ \mathrm{Hz}$，$V_{\mathrm{ac}} = 4{,}096$）按 `2:3` 交错。依据式 (4-14)：（1）以精确谐频 $50/3\ \mathrm{Hz}$ 代入，验证单块周期与两流时间错位；（2）以论文标称四舍五入值 $16.7\ \mathrm{Hz}$ 计算合并 token 速率；（3）分别计算精确谐频与标称频率下的总比特率。

**参考答案**：语义与声学码元分别承载 $\log_2 1{,}024 = 10\ \mathrm{bits}$ 与 $\log_2 4{,}096 = 12\ \mathrm{bits}$：

- **谐频零错位**：精确语义周期 $\Delta T_{\mathrm{sem}} = 2 / (50/3) = 0.12\ \mathrm{s} = 120.0\ \mathrm{ms}$，声学周期 $\Delta T_{\mathrm{ac}} = 3 / 25 = 120.0\ \mathrm{ms}$，两流周期错位严格为 $0.0\ \mathrm{ms}$。
- **合并速率**：在标称 $16.7\ \mathrm{Hz}$ 下，合并序列速率为 $16.7 + 25.0 = 41.7\ \mathrm{tokens/s}$。
- **总比特率**：精确谐频下为 $(50/3)\times 10 + 25 \times 12 = 166.67 + 300.0 = 466.67\ \mathrm{bps}$；按标称 $16.7\ \mathrm{Hz}$ 计算则为 $167.0 + 300.0 = 467.0\ \mathrm{bps}$。

工程启示：选择最小公倍周期 $120.0\ \mathrm{ms}$ 对应的 `2:3` 谐频比，可使不同帧率的语义流与声学流在长音频上零累计漂移。

<a id="e04-08"></a>

#### E04-08：统一词表 Softmax 配分竞争与跨模态梯度泄漏

**题目**：设文本 logits 为 $[2.5, 1.0, 0.2, -0.5]$（真实标签为第 $0$ 项），音频 logits 为 $[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]$。对比分离并行头与统一词表头在音频 logits 零漂移与整体上漂 $+2.0$ 两种情形下的文本负对数似然与音频概率泄漏，并验证式 (4-16) 的精确差值关系。

**参考答案**：先算文本配分函数 $Z_T = e^{2.5} + e^{1.0} + e^{0.2} + e^{-0.5} \approx 16.7294$：

- **分离并行头不变性**：文本损失恒为 $\mathcal{L}_{\mathrm{sep}} = -\ln(e^{2.5}/Z_T) = 0.317126\ \mathrm{nats}$，音频上漂前后差值严格为 $0.0$。
- **统一词表基准（无漂移）**：音频子空间吸走总概率的 $P_{\mathrm{leak}}^{\mathrm{aud}} = 0.366236$，文本损失按式 (4-16) 抬升至 $0.317126 - \ln(1 - 0.366236) = 0.773205\ \mathrm{nats}$。
- **音频上漂 $+2.0$ 劣化**：音频泄漏概率升至 $0.810245$，文本损失增至 $1.979147\ \mathrm{nats}$（为分离头的 $6.24\times$），且反向传播向音频维度灌入等量跨模态干扰梯度。

工程启示：统一词表在高频音频主导梯度时极易诱发“语音税”，生产训练须配合 QK-Norm、$z$-loss 抑漂，或直接采用分离并行输出头。

<a id="e04-09"></a>

#### E04-09：Thinker–Talker 连续隐状态桥接对比硬文本瓶颈

**题目**：两条回复共享完全相同的文字嵌入 $\mathbf{e}_{\mathrm{txt}} = [1.0, 0.5, -0.5, 0.2]^\top$，但 Thinker 在真诚与反讽语境下的隐状态分别为 $\mathbf{h}_1 = [0.8, 0.6, 0.4, 0.2]^\top$ 与 $\mathbf{h}_2 = [-0.8, -0.6, 0.4, 0.2]^\top$。

按式 (4-18) 线性桥接 $\mathbf{c}_i = \alpha \mathbf{h}_i + (1 - \alpha)\mathbf{e}_{\mathrm{txt}}$，计算原始 Thinker 间距，并对比 $\alpha = 0$（硬文本级联）与 $\alpha = 0.5$（连续桥接）下 Talker 条件向量的欧氏距离。

**参考答案**：计算两状态差分向量 $\mathbf{h}_1 - \mathbf{h}_2 = [1.6, 1.2, 0.0, 0.0]^\top$：

- **原始 Thinker 判别间距**：$\|\mathbf{h}_1 - \mathbf{h}_2\|_2 = \sqrt{1.6^2 + 1.2^2} = \sqrt{4.0} = 2.0$。
- **硬文本级联（$\alpha = 0$）**：$\mathbf{c}_1 = \mathbf{c}_2 = \mathbf{e}_{\mathrm{txt}}$，欧氏间距塌缩为 $0.0$，副语言与情绪信息在离散采样瓶颈处彻底归零。
- **连续隐状态桥接（$\alpha = 0.5$）**：$\mathbf{c}_1 - \mathbf{c}_2 = 0.5(\mathbf{h}_1 - \mathbf{h}_2)$，保留精确判别间距 $1.0$。

工程启示：把 Thinker 连续隐状态与文字嵌入共同送入 Talker，才能让同词不同意的情绪与重音跨过文本采样界面无损传递至合成声波。

<a id="e04-10"></a>

#### E04-10：3D TMRoPE `[16, 24, 24]` 正交性、一维退化与三维平移不变性

**题目**：对 $d_h = 128$ 维查询向量 $\mathbf{q}$ 与键向量 $\mathbf{k}$ 施加 `[16, 24, 24]` 分裂三维旋转（式 (4-20) 至式 (4-22)）。从代数与数值两方面验证：（1）纯文本坐标 $(37, 37, 37)$ 与标准 1D RoPE 位置 $37$ 的最大绝对误差；（2）旋转前后向量欧氏范数变化；（3）将 $\mathbf{p}_q = (10, 2, 3)$ 与 $\mathbf{p}_k = (25, 5, 1)$ 同步平移 $(+15, +4, +7)$ 后的内积误差。

**参考答案**：$16 + 24 + 24 = 64$ 个二维旋转子空间恰好覆满 $128$ 维：

- **一维精确退化**：当 $p_t = p_h = p_w = 37$ 时，全部 $64$ 对频率统一乘以 $37$，与标准 1D RoPE 逐元等价，数值最大误差为 $0.0$。
- **正交保范性**：每个 $2\times 2$ 块矩阵满足 $\mathbf{R}^\top \mathbf{R} = \mathbf{I}_2$，故全局旋转矩阵正交，范数误差精确为 $0.0$。
- **三维相对平移不变性**：内积仅取决于相对偏移 $\Delta\mathbf{p} = \mathbf{p}_k - \mathbf{p}_q = (15, 3, -2)$，同步平移后双精度内积偏差仅为 $7.11 \times 10^{-15}$（机器浮点舍入极限）。

工程启示：纯文本与音频退化零误差保证了全模态主干无缝复用现成 1D LLM 预训练权重，无需破坏原有长文本外推几何。

<a id="e04-11"></a>

#### E04-11：40 ms 物理时钟 2 秒音视频交错分块的对齐验证

**题目**：一段 $4.0\ \mathrm{s}$ 音视频包含 $25\ \mathrm{Hz}$ 音频流与 $2\ \mathrm{fps}$、$16 \times 16$ 分块视频流，按 $2.0\ \mathrm{s}$ 时间块交错排布（每块先放视频后放音频），TMRoPE 时间步长为 $40.0\ \mathrm{ms}$。求：（1）总块数、音频 token 数与视频 token 数；（2）在 $t_{\mathrm{c}} = 1.0\ \mathrm{s}$ 处音画对应 token 的 TMRoPE 刻度与 1D 序号鸿沟；（3）全段最大 1D 序号鸿沟与最大 TMRoPE 刻度错位。

**参考答案**：逐块盘点多模态 token 排布：

- **token 规模**：$4.0\ \mathrm{s}$ 分为 $2$ 个 $2\ \mathrm{s}$ 块；音频共 $4 \times 25 = 100$ token，视频共 $8$ 帧 $\times 256$ 块 $= 2{,}048$ token（每块 $1{,}024$ 视频 + $50$ 音频）。
- **$t_{\mathrm{c}} = 1.0\ \mathrm{s}$ 处对比**：物理刻度为 $p_t = \lfloor 1{,}000 / 40 \rfloor = 25$。块 0 中第 $2$ 帧视频起于 1D 索引 $512$，对应第 $25$ 号音频 token 排在全部 $1{,}024$ 视频 token 之后（索引 $1{,}024 + 25 = 1{,}049$），1D 序号鸿沟高达 $537$ token。
- **全段极值**：在每块起点（如 $t_{\mathrm{c}} = 0.0\ \mathrm{s}$），音画 1D 间隔触达峰值 $1{,}024$ token，而 TMRoPE 最大时间刻度错位严格为 $0$。

工程启示：若仅靠 1D 序列索引编码音画位置，视频高密度空间块会把同时刻声画强行撕开逾千步；绝对物理时钟 $p_t$ 把二者锁回同一时间锚点。

<a id="e04-12"></a>

#### E04-12：双系统 Thinker + Talker + 流式编码器显存账本

**题目**：在单路 BF16（$b = 2\ \mathrm{B}$）会话中，各子系统配置如下：Thinker 为 $48$ 层、$H_{\mathrm{kv}}=4$、$d_h=128$，接收 $12.5\ \mathrm{Hz}$ 音频与 $3.5\ \mathrm{Hz}$ 文本；Talker 为 $24$ 层、$H_{\mathrm{kv}}=4$、$d_h=128$，以 $50\%$ 占空比发声；AuT 编码器为 $32$ 层、$H_{\mathrm{kv}}=16$、$d_h=80$，固定滑窗 $8.0\ \mathrm{s}$。

依据式 (4-23) 计算 $1\ \mathrm{min}$、$10\ \mathrm{min}$ 与 $60\ \mathrm{min}$ 总 KV 缓存，并核算 $60\ \mathrm{min}$ 时三模块显存占比。

**参考答案**：先算单 token 字节成本：Thinker 为 $98{,}304\ \mathrm{B/tok}$（$16\ \mathrm{tok/s}$），Talker 为 $49{,}152\ \mathrm{B/tok}$（$8\ \mathrm{tok/s}$），编码器为 $163{,}840\ \mathrm{B/tok}$ 但受 $8\ \mathrm{s}$ 窗限死在 $100$ 帧，常驻 $16{,}384{,}000\ \mathrm{B} = 15.62\ \mathrm{MiB}$：

- **$1\ \mathrm{min}$**：Thinker $90.00\ \mathrm{MiB}$ + Talker $22.50\ \mathrm{MiB}$ + 编码器 $15.62\ \mathrm{MiB} = 128.12\ \mathrm{MiB}$。
- **$10\ \mathrm{min}$**：Thinker $900.00\ \mathrm{MiB}$ + Talker $225.00\ \mathrm{MiB}$ + 编码器 $15.62\ \mathrm{MiB} = 1{,}140.62\ \mathrm{MiB}$。
- **$60\ \mathrm{min}$**：总计 $6{,}765.625\ \mathrm{MiB} = 6.6071\ \mathrm{GiB}$，其中 Thinker 占 $79.82\%$、Talker 占 $19.95\%$，有界滑窗编码器仅占 $0.23\%$。

工程启示：长会话显存几乎完全由 Thinker 线性增长的 KV 缓存主导，因此长上下文优化的首要抓手是改造 Thinker 注意力机制（如 3:1 混合线性注意力）。

<a id="e04-13"></a>

#### E04-13：★ 稀疏 Top-$k$ MoE 路由器前向与负载均衡损失界限

**题目**：在 $E = 8$ 专家、$k = 1$、$N = 8$ token 的玩具 MoE 层中，依据式 (4-24) 与式 (4-25) 验证：（1）当 $8$ 个 token 均匀路由至 $8$ 个不同专家（$f_e = P_e = 1/8$）时，辅助负载均衡损失 $\mathcal{L}_{\mathrm{aux}}$ 的精确数值；（2）当全部 token 坍塌至第 $0$ 号专家（$f_0 = P_0 = 1$）时的 $\mathcal{L}_{\mathrm{aux}}$ 上界；（3）Top-$k$ 归一化门控权重和的守恒误差。

**参考答案**：代入 Switch 辅助损失定义 $\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e P_e$：

- **完全均衡下界**：各专家均分派发比例与平均路由概率 $1/8$，得 $\mathcal{L}_{\mathrm{aux}} = 8 \times 8 \times (1/64) = 1.000000$，达到柯西–施瓦茨不等式给出的理论下界 $1.0$。
- **单专家坍塌上界**：全部概率与派发集中于单一专家，得 $\mathcal{L}_{\mathrm{aux}} = 8 \times 1 \times 1 = 8.000000$，触发 $8\times$ 惩罚梯度。
- **权重归一化守恒**：经式 (4-24) 局部重归一化后，各 token Top-$k$ 权重之和与 $1.0$ 的最大误差严格为 $0.0$。

工程启示：辅助负载均衡损失将“均匀分流”刻画为唯一的全局极小值 $1.0$，防止多模态训练中音频高频 token 抢占全部专家而饿死文本路由。

<a id="e04-14"></a>

#### E04-14：★ 开源全模态 MoE 总参、活跃参与稀疏加速算术

**题目**：设 Qwen3-Omni Thinker 为 $48$ 层、$d = 2048$、$E = 128$、Top-$8$、SwiGLU $d_{\mathrm{ff}} = 768$、$H_q = 32$、$H_{\mathrm{kv}} = 4$、$d_h = 128$ 且非绑定词表 $151{,}936$。依据式 (4-26) 核算总参数量、活跃参数量与 FFN 稀疏加速比，并比较五款旗舰全模态 MoE 模型的活跃参数占比。

**参考答案**：单个 SwiGLU 专家含 $3 \times 2048 \times 768 = 4.719\ \mathrm{M}$ 参数，每层 $128$ 个专家共 $603.98\ \mathrm{M}$、单 token 仅激活 $8$ 个专家（$37.75\ \mathrm{M}$）；叠加每层注意力与路由（约 $19.14\ \mathrm{M}$）及双端词表（$622.33\ \mathrm{M}$）：

- **Qwen3-Omni Thinker 核算**：总参数量为 $30.53\ \mathrm{B}$，单 token 活跃参数仅 $3.35\ \mathrm{B}$，FFN 相对同总参稠密模型的理论稀疏加速比为 $E / k = 128 / 8 = 16.0\times$。
- **旗舰活跃占比横向对比**：Qwen3-Omni Thinker 为 $10.82\%$、Talker 为 $10.00\%$、Ming-Flash-Omni-2.0 为 $6.10\%$、Qwen3.8-Omni-Flash 为 $4.80\%$、LongCat-Flash-Omni 为 $4.82\%$。

工程启示：2025～2026 年全模态架构普遍将活跃占比压入 $4.8\%\sim 10.8\%$ 区间，在高并发云端实现近似小模型的单步计算延迟，同时保留百亿至千亿级模态专用容量。

<a id="e04-15"></a>

#### E04-15：★ Code2Wav 严格因果上采样链对比滑窗 DiT 前瞻等待

**题目**：（1）核算 Qwen3-Omni Code2Wav 因果卷积解码器将 $12.5\ \mathrm{Hz}$ 语音码元经 `[8, 5, 4, 3]` 与 `[2, 2]` 两级上采样后的总倍率、输出采样率与最小起播延迟（式 (4-27)）；（2）对比 Qwen2.5-Omni 滑窗 DiT（块长 $24$ token、后看 $2$ 块、前看 $1$ 块，按 $50\ \mathrm{Hz}$ 折算）的感受野块数与首块必等 token 数及延迟。

**参考答案**：分别核算两套声码器的算法起播门槛：

- **Code2Wav 因果流式解码**：总上采样倍率为 $(8 \times 5 \times 4 \times 3) \times (2 \times 2) = 480 \times 4 = 1{,}920\times$，输出采样率精确为 $12.5 \times 1{,}920 = 24{,}000.0\ \mathrm{Hz}$；因全链路因果，仅需 $1$ 帧（$80.0\ \mathrm{ms}$）即可输出首段波形。
- **滑窗 DiT 前瞻代价**：有效感受野跨越 $2 + 1 + 1 = 4$ 块；生成首块必须凑齐当前块与 $1$ 个前瞻块，共等待 $24 \times 2 = 48$ 个 token，在 $50\ \mathrm{Hz}$ 下仅算法等待便达 $960.0\ \mathrm{ms}$。

工程启示：取消前瞻块的严格因果卷积声码器将起播缓冲压缩了一个数量级，是从“准实时语音助手”迈向 $200\ \mathrm{ms}$ 级全双工对话的关键一步。

<a id="e04-16"></a>

#### E04-16：★ Gated DeltaNet 单步擦写恒等式与 256k 混合显存削减

**题目**：请完成 Gated DeltaNet 的三项数值核验：（1）在 $\alpha_t = 0.9, \beta_t = 0.7$ 下检验式 (4-28) 与式 (4-29) 三项展开的等价误差；（2）对单位键 $\mathbf{k} = [0.6, 0.8, 0, 0]^\top$ 先写 $\mathbf{v}_{\mathrm{old}} = [2, -1, 3, 0.5]^\top$ 再覆写 $\mathbf{v}_{\mathrm{new}} = [-0.5, 4, 1, -2]^\top$（$\alpha_t = \beta_t = 1$），对比加性线性注意力与 DeltaNet 的回读误差。

（3）按式 (4-30) 计算 $48$ 层模型在 $256\mathrm{k}$（$262{,}144$）上下文下，3:1 混合注意力相对全 Softmax GQA 的单路显存节省率。

**参考答案**：逐项校验代数恒等式与长上下文显存账本：

- **展开精确等价**：两种矩阵形式的最大元素误差为 $2.22 \times 10^{-16}$，严格处于双精度机器零级。
- **精准覆写对比**：加性线性注意力直接叠加旧值与新值，回读误差恰为 $\|\mathbf{v}_{\mathrm{old}}\|_2 = \sqrt{14.25} = 3.774917$；Gated DeltaNet 先减去 $\mathbf{v}_{\mathrm{old}}\mathbf{k}^\top$ 再写入新值，误差压至 $1.11 \times 10^{-16}$。
- **256k 显存账本**：全 $48$ 层 GQA（$H_{\mathrm{kv}}=4, d_h=128$, BF16）占用 $24.0000\ \mathrm{GiB}$；3:1 混合含 $12$ 层全 GQA（$6.0000\ \mathrm{GiB}$）与 $36$ 层 FP32 线性状态（$0.0352\ \mathrm{GiB}$），合计 $6.0352\ \mathrm{GiB}$，节省 $74.85\%$。

工程启示：Gated DeltaNet 以“先擦旧再写新”的 Delta 规则缓解了线性记忆串扰，配合 3:1 混合结构在 $256\mathrm{k}$ 超长音频场景直接砍掉四分之三单路 KV 显存。

<a id="e04-17"></a>

#### E04-17：★ ARIA 自适应交错对比固定 `1:2` 交错鲁棒性

**题目**：在数字密集流（$40$ 文本 / $50$ 语音，$R_{\mathrm{global}} = 1.25$）与慢速抒情流（$20$ 文本 / $85$ 语音，$R_{\mathrm{global}} = 4.25$）两种极端语速分布下，分别运行式 (4-31) 的 ARIA 调度器与固定 `1:2` 交错调度器。定量比较：（1）数字密集段的前缀速率超调量；（2）慢速抒情段末尾未交错纯语音长尾帧数。

**参考答案**：按前缀速率不变量 $(N_{\mathrm{sp}} + 1)/N_{\mathrm{txt}} \le R_{\mathrm{global}}$ 逐步调度：

- **数字密集流（$R_{\mathrm{global}} = 1.25$）**：ARIA 全程严守前缀不变量，最大超调为 $0.0$；固定 `1:2` 首步便放出 $2$ 帧语音，瞬时前缀比达 $2.0$，语音抢跑超调 $+0.75$ 帧/token。
- **慢速抒情流（$R_{\mathrm{global}} = 4.25$）**：固定 `1:2` 在前 $19$ 轮仅消化 $38$ 帧语音，第 $20$ 个文本耗尽后末尾堆积长达 $47$ 帧纯语音长尾；ARIA 按 $4.25$ 动态均摊，末尾仅余 $5$ 帧。

工程启示：固定比例交错只适配匀速朗读语料，面对代码、数字或慢速情感表达必在两端失衡；ARIA 的单调前缀约束无需人工调参即可全域自适应。

<a id="e04-18"></a>

#### E04-18：★ 多约束全模态架构选型审计

**题目**：依据式 (4-33) 的可行域判定准则，在 MiniCPM-o-4.5、Qwen3-Omni-30B-A3B、Qwen3.5-Omni-API、Gemma-4-E4B 与 Qwen2.5-Omni-3B 五款模型中，为下列四个画像执行硬约束筛选：

- **画像 1（端侧笔记本）**：显存 $\le 12\ \mathrm{GiB}$、TTFA $\le 500\ \mathrm{ms}$、音频 $\ge 0.1\ \mathrm{h}$、可商用开源且支持语音输出；
- **画像 2（单卡自托管）**：显存 $\le 80\ \mathrm{GiB}$、TTFA $\le 250\ \mathrm{ms}$、音频 $\ge 0.5\ \mathrm{h}$、可商用开源且支持语音输出；
- **画像 3（10 小时分析）**：允许云端 API、TTFA $\le 1000\ \mathrm{ms}$、音频 $\ge 10\ \mathrm{h}$ 且支持语音输出；
- **画像 4（端侧转写）**：显存 $\le 8\ \mathrm{GiB}$、TTFA $\le 400\ \mathrm{ms}$、音频 $\ge 0.1\ \mathrm{h}$、可商用开源且仅需文本输出。

**参考答案**：将显存、首包延迟、最长音频、商用许可与语音输出能力五维逐项交集过滤：

- **端侧笔记本（12 GiB）**：仅 **MiniCPM-o-4.5**（$10.5\ \mathrm{GiB}$、$320\ \mathrm{ms}$）通过；Qwen2.5-Omni-3B 虽仅占 $7.5\ \mathrm{GiB}$，但受限于 $650\ \mathrm{ms}$ 延迟与非商用科研许可被双票否决。
- **单卡低延迟商用**：仅 **Qwen3-Omni-30B-A3B**（$64\ \mathrm{GiB}$、$234\ \mathrm{ms}$、$0.67\ \mathrm{h}$）满足全部条件。
- **10 小时超长音频分析**：仅 **Qwen3.5-Omni-API** 覆盖 $10.0\ \mathrm{h}$ 连续上下文。
- **端侧纯音频理解**：仅 **Gemma-4-E4B**（$6.5\ \mathrm{GiB}$、$200\ \mathrm{ms}$）同时过关。

工程启示：真实全模态选型不是单一基准榜单排序，商用许可与尾延迟硬红线往往会直接淘汰纸面参数最轻量的候选权重。

---

## 延伸阅读与核心文献

1. **多流因子分解与早期统一架构**：Copet, J., Kreuk, F., Gat, I., et al. (2023). *Simple and Controllable Music Generation* (MusicGen). `arXiv:2306.05284`; Zhang, D., Li, S., Zhang, X., et al. (2023). *SpeechGPT*. `arXiv:2305.11000`; Lu, J., Clark, C., Lee, S., et al. (2023). *Unified-IO 2: Scaling Autoregressive Multimodal Models with Vision, Language, Audio, and Action*. `arXiv:2312.17172`; Zhan, J., Dai, J., Ye, J., et al. (2024). *AnyGPT*. `arXiv:2402.12226`; Chameleon Team (2024). *Chameleon: Mixed-Modal Early-Fusion Foundation Models*. `arXiv:2405.09818`; Wang, X., Zhang, X., Luo, Z., et al. (2024). *Emu3: Next-Token Prediction is All You Need*. `arXiv:2409.18869`; Défossez, A., Mazaré, L., Orsini, M., et al. (2024). *Moshi*. `arXiv:2410.00037`; Royer, A., Böhle, M., de Marmiesse, G., et al. (2025). *Vision-Speech Models (MoshiVis)*. `arXiv:2503.15633`.
2. **单流交错、混合双头与语音对齐**：Zeng, A., Du, Z., Liu, M., et al. (2024). *GLM-4-Voice*. `arXiv:2412.02612`; Huang, A., Wu, B., Wang, B., et al. (2025). *Step-Audio*. `arXiv:2502.11946`; Huang, A., Li, B., Wang, B., et al. (2025). *Step-Audio-AQAA*. `arXiv:2506.08967`; Wu, B., Yan, C., Hu, C., et al. (2025). *Step-Audio 2 Technical Report*. `arXiv:2507.16632`; Lin, B., Zhao, B., Zhang, B., et al. (2026). *StepAudio 3 Realtime Technical Report*. `arXiv:2609.14005`; KimiTeam, Ding, D., Ju, Z., et al. (2025). *Kimi-Audio Technical Report*. `arXiv:2504.18425`; Zhao, X., Xu, Z., Cheng, Q., et al. (2025). *MOSS-Speech*. `arXiv:2510.00499`.
3. **Thinker–Talker、TMRoPE 与渐进对齐架构**：Wang, P., Bai, S., Tan, S., et al. (2024). *Qwen2-VL (M-RoPE)*. `arXiv:2409.12191`; Wang, X., Li, Y., Fu, C., et al. (2024). *Freeze-Omni*. `arXiv:2411.00774`; Fu, C., Lin, H., Wang, X., et al. (2025). *VITA-1.5*. `arXiv:2501.01957`; Luo, R., Lin, T.-E., Zhang, H., et al. (2025). *OpenOmni*. `arXiv:2501.04561`; Liu, Z., Dong, Y., Wang, J., et al. (2025). *Ola*. `arXiv:2502.04328`; Xu, J., Guo, Z., He, J., et al. (2025). *Qwen2.5-Omni Technical Report*. `arXiv:2503.20215`; Fang, Q., Zhou, Y., Guo, S., et al. (2025). *LLaMA-Omni2*. `arXiv:2505.02625`; Wang, C., Zhong, Z., Peng, B., et al. (2025). *MGM-Omni*. `arXiv:2509.25131`; Xu, J., Guo, Z., Hu, H., et al. (2025). *Qwen3-Omni Technical Report*. `arXiv:2509.17765`; Tongyi Fun Team, Chen, Q., Cheng, L., et al. (2025). *Fun-Audio-Chat Technical Report*. `arXiv:2512.20156`; Cui, J., Xu, B., Wang, C., et al. (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
4. **稀疏 MoE、Gated DeltaNet 与多元开源全模态生态**：Yang, S., Kautz, J., & Hatamizadeh, A. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. `arXiv:2412.06464`; Li, Y., Liu, J., Zhang, T., et al. (2025). *Baichuan-Omni-1.5 Technical Report*. `arXiv:2501.15368`; Microsoft, Abouelenin, A., et al. (2025). *Phi-4-Mini Technical Report*. `arXiv:2503.01743`; Inclusion AI, Gong, B., Zou, C., et al. (2025). *Ming-Omni*. `arXiv:2506.09344`; Dinkel, H., Li, G., Liu, J., et al. (2025). *MiDashengLM*. `arXiv:2508.03983`; Inclusion AI, Ma, B., et al. (2025). *Ming-Flash-Omni*. `arXiv:2510.24821`; Meituan LongCat Team, Wang, B., et al. (2025). *LongCat-Flash-Omni Technical Report*. `arXiv:2511.00279`; Amini, A., Banaszak, A., Benoit, H., et al. (2025). *LFM2 Technical Report*. `arXiv:2511.23404`; Xiaomi MiMo Core Team, Zhang, D., Wang, G., et al. (2025). *MiMo-Audio*. `arXiv:2512.23808`; Qwen Team (2026). *Qwen3.5-Omni Technical Report*. `arXiv:2604.15804`; Gemma Team, Abd, S. E., Aggarwal, V., et al. (2026). *Gemma 4 Technical Report*. `arXiv:2607.02770`; Qwen Team (2026). *Qwen3.8-Omni: Towards Native Omni-Modal Agents*. `arXiv:2609.25611`; Meta AI (2025). *The Llama 4 Herd: The Beginning of a New Era of Natively Multimodal AI Innovation* (官方发布博客，开源权重不含原生音频：`https://ai.meta.com/blog/llama-4-multimodal-intelligence/`).
5. **闭源商业全模态前沿、广播同步与语音对齐研究**：Gemini Team, Georgiev, P., Lei, V. I., et al. (2024). *Gemini 1.5*. `arXiv:2403.05530`; OpenAI, Hurst, A., et al. (2024). *GPT-4o System Card*. `arXiv:2410.21276`; Comanici, G., Bieber, E., Schaekermann, M., et al. (2025). *Gemini 2.5*. `arXiv:2507.06261`; Li, E., Larsen, A. B. L., Zhang, C., et al. (2025). *Apple Intelligence Foundation Language Models: Tech Report 2025*. `arXiv:2507.13575`; Cuervo, S., Seto, S., de Seyssel, M., et al. (2025). *Closing the Gap Between Text and Speech Understanding in LLMs (SALAD)*. `arXiv:2510.13632`; Udandarao, V., Lu, Z., Chang, X., et al. (2025). *Data-Centric Lessons To Improve Speech-Language Pretraining (SpeLangy)*. `arXiv:2510.20860`; ITU-R Recommendation BT.1359-1 (1998) & EBU Recommendation R37 (2007).
