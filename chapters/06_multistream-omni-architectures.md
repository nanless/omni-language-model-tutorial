# 第 6 章 · 多流自回归与统一全模态主干架构

🌐 **简体中文** ｜ [English](../chapters_en/06_multistream-omni-architectures.md)

想象一场真实的实时音视频对话：摄像头每秒送来两帧画面，麦克风每秒送来数十个声学 token，而用户开口说话的语速只有每秒三到四个文字 token。系统不仅要听懂语气、看懂画面，还要在两三百毫秒内同时输出文字思考与自然语音，而且不能因为学了说话就丢失文本推理能力。

前五章已经把拼出全模态大模型的全部单模块积木交到了你手中：第 2～3 章把连续声波压成自监督特征与多层 RVQ 离散码本，[第 4 章](04_asr-translation-speaker.md)解决了“单流怎么听”（Whisper / SenseVoice 连续编码器、CTC/AED 与 LLM-ASR），[第 5 章](05_tts-speech-generation.md)解决了“单流怎么说”（CosyVoice / Step-Audio 离散语音流与一维 `OT-CFM` 流匹配声码器）。本章水到渠成地迎来“**听说合脑**”——**多流自回归与统一全模态主干架构**，系统回答四个决定现代 Omni 模型成败的结构性问题：多码本流如何在时间与深度维因子分解、单流语音-文本交错为何会引发词表概率竞争、解耦 Thinker–Talker 双脑系统与三维时间对齐位置编码（`3D TMRoPE`）如何同时消除“语音智商税”与音画漂移，以及 2025～2026 年开源与商业旗舰如何在稀疏 MoE、线性混合注意力与超长上下文之间取得平衡。

> **前置知识与实践资源**：阅读本章前，建议已完成第 0 章（GQA 注意力、KV 缓存、1D RoPE）、[第 3 章](03_neural-codecs-tokenizers.md)（多级 RVQ 矩阵）以及[第 4 章](04_asr-translation-speaker.md)与[第 5 章](05_tts-speech-generation.md)的单流听说基础——如此一来，本章涉及的 Whisper 听觉前端、CosyVoice / Step-Audio 分块流匹配声码器与因果 Code2Wav 上采样全部成为清晰的已知积木。正文采用双轨编排，首遍可跳过标有 `[★★ 进阶选读]` 的小节；配套零 GPU 验证脚本保持冻结包路径 [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py)（同时接受新题号 `E06-01..E06-18` 与历史别名 `E04-01..E04-18`），交互实验室见 **[Lab 2：多流自回归延迟模式与 3D TMRoPE](../assets/readme/lab/lab02_delay_pattern_tmrope.html)**，码本对齐听觉对照音频见 [`MANIFEST.json`](../codes/chapters/ch04/audio/MANIFEST.json)。
>
> **双轨阅读路线图（先主干、后前沿）**：
>
> - **🌱 首遍主干必读**：§6.1–§6.4.2、§6.5–§6.6（建立多码本因子分解、单流交错、Thinker–Talker + 3D TMRoPE 与稀疏 MoE 主线直觉）。
> - **🔬 二遍进阶与前沿选读**：§6.4.3 `[★★]` 3:1 Gated DeltaNet 与 ARIA、§6.4.4 `[★★]` MiMo-Audio 以及各节折叠的早期探索谱系。

> **实战手册与互动实验联动**：查阅 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) 对比 Thinker–Talker 等全模态旗舰源码与四层许可证，在 [HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md) 了解流式多路推理与 `MiniCPM-o 4.5`、`llama.cpp-omni` 运行时栈，并在 [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html) 中逐步演练 Flatten、Parallel、Delay Pattern 及三维 `TMRoPE` 时钟网格。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 多码本自回归排布：展平、并行、Delay Pattern 与 RQ-Transformer（[§6.1](#sec-6-1)） | 式 (6-1) ～ 式 (6-10) | 图 20、图 101 | [`E06-01`](#e06-01) ～ [`E06-05`](#e06-05) |
| 单流交错语音-文本自回归、内部独白与词表对数几率泄漏（[§6.2](#sec-6-2)） | 式 (6-11) ～ 式 (6-16) | 图 146 | [`E06-06`](#e06-06) ～ [`E06-08`](#e06-08) |
| Thinker–Talker 双系统解耦与三维时间对齐 TMRoPE（[§6.3](#sec-6-3)） | 式 (6-17) ～ 式 (6-23) | 图 102、图 21、图 103 | [`E06-09`](#e06-09) ～ [`E06-12`](#e06-12) |
| 稀疏 MoE、Gated DeltaNet 混合注意力与全模态旗舰对比（[§6.4–§6.5](#sec-6-4)） | 式 (6-24) ～ 式 (6-33) | 图 152、图 22、图 23、图 24 | [`E06-13`](#e06-13) ～ [`E06-18`](#e06-18) |

---

<a name="sec-6-1"></a>

## 6.1 多流自回归因子分解：展平、并行、延迟模式与 RQ-Transformer

经过第 3 章的残差向量量化（RVQ）或 Split-RVQ 编码后，一段时长为 $D$ 秒的音频不再像文本那样是一条一维链，而是一个二维离散整数矩阵：

$$\mathbf{C} \in \prod_{q=1}^{Q}\{1,\dots,V_q\}^{T_a}, \qquad T_a = \lfloor f_r D \rfloor \tag{6-1}$$

本节全程采用与图 101 严格一致的 **1-based 码本与帧号**：$t \in \{1,\dots,T_a\}$ 表示离散帧步，$q \in \{1,\dots,Q\}$ 即 `CB1..CBQ` 表示从粗到细的码本层（`CB1` 为语义或粗轮廓，$V_q$ 为词表大小）。按附录 A 跨仓轴序规范（`N9`），推导将批次张量逻辑排布为 `(B, T_a, Q)`，而 EnCodec、Mimi 与 MusicGen 等 PyTorch 源码多以通道前置 `(B, Q, T_a)` 存储，代码对接时须转置末两维。

为统一刻画所有单阶段多码本自回归方案，Copet 等人在 MusicGen（`arXiv:2306.05284`）中引入**模式映射（Pattern Map）** $\mathcal{P}:\{1,\dots,S\} \to 2^{\{1,\dots,T_a\}\times\{1,\dots,Q\}}$，指定第 $s$ 步并行预测哪些 $(t,q)$ 坐标，将联合概率写为：

$$P(\mathbf{C}) = \prod_{s=1}^{S} \prod_{(t,q)\in\mathcal{P}(s)} P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{\mathcal{P}(<s)}\right) \tag{6-2}$$

式 (6-2) 揭示了多流自回归的核心张力：每步只吐 1 个码元依赖最精确，但序列拉长 $Q$ 倍；每步把整帧 $Q$ 个码元同时吐出最快，却被迫假设同帧各码本条件独立，可能造成谐波错配。下面用直观比喻、极小手算与完整推导依次拆解展平、并行、延迟模式与 RQ-Transformer。

<a name="sec-6-1-1"></a>

### 6.1.1 物理与信息论直觉：步数、帧内耦合与首帧延迟的“不可能三角”

可以把 $Q$ 层 RVQ 码本（`CB1..CBQ`）想成一支 $Q$ 人室内乐队：首席乐手（`CB1`）定下当前拍的音高与语义骨架，其余乐手（`CB2..CBQ`）紧随首席填入残差泛音。

- **展平（Flatten）**：让乐手按时间逐个轮流演奏——每个音符严丝合缝，但总时长拉长 $Q$ 倍，自注意力按 $Q^2$ 暴涨；
- **并行（Parallel）**：让 $Q$ 人戴耳塞同时盲奏——节拍最快，却必然跑调；
- **延迟模式（Delay）**：让 `CBq` 比首席晚 $q - 1$ 拍入场——既保住“听完前一层再奏下一层”的严格因果，又几乎不拉长总步数，代价是观众要多等 $Q - 1$ 拍才能听见第一声完整和弦；
- **RQ-Transformer**：每拍由大指挥（时间主干）定调，再由微型高速接力梯（深度主干）在同一拍内瞬间串完 `CB1→CBQ`，同时压低全局步数与首帧延迟！

<a name="sec-6-1-2"></a>

### 6.1.2 极小手算玩具例：$T_a=4,\ Q=4$（`CB1..CB4`）网格与双码本互信息缺口

先手算一个与图 101 逐格对应的微型例子。设音频共 $T_a = 4$ 帧、$Q = 4$ 层码本（`CB1..CB4`），帧率 $f_r = 12.5\ \mathrm{Hz}$（每帧 $80\ \mathrm{ms}$）：

1. **展平（Flatten）**：按光栅顺序 $(1,1),(1,2),(1,3),(1,4),(2,1),\dots,(4,4)$ 展开，总步数 $S_{\mathrm{flat}} = 4 \times 4 = 16$ 步，因果自注意力对数为 $16 \times 17 / 2 = 136$。
2. **并行（Parallel）**：每步同时吐出一整列，总步数 $S_{\mathrm{par}} = 4$ 步，注意力对数降至 $4 \times 5 / 2 = 10$（仅为展平的 $7.35\%$）。
3. **线性延迟模式（MusicGen Delay）**：令第 $q$ 层偏移 $\Delta_q = q - 1 \in \{0, 1, 2, 3\}$，总步数 $S_{\mathrm{delay}} = 4 + 4 - 1 = 7$ 步（`s = 1..7`），每步预测帧号 $t = s - \Delta_q$（`—` 表示未入场的 `<PAD>` 槽）：

| 自回归步 $s$ | `CB1` ($\Delta_1=0$) | `CB2` ($\Delta_2=1$) | `CB3` ($\Delta_3=2$) | `CB4` ($\Delta_4=3$) | 此时刚集齐的完整帧 |
|---|---|---|---|---|---|
| $s=1$ | $t=1$ | — | — | — | 无（仅粗码本） |
| $s=2$ | $t=2$ | $t=1$ | — | — | 无 |
| $s=3$ | $t=3$ | $t=2$ | $t=1$ | — | 无 |
| $s=4$ | $t=4$ | $t=3$ | $t=2$ | $t=1$ | **`t=1` 完整就绪** |
| $s=5$ | — | $t=4$ | $t=3$ | $t=2$ | $t=2$ 完整就绪 |
| $s=6$ | — | — | $t=4$ | $t=3$ | $t=3$ 完整就绪 |
| $s=7$ | — | — | — | $t=4$ | $t=4$ 完整就绪 |

**初学者最常卡壳的一步：上一步吐出 4 个码元，下一步怎么塞进同一个 Transformer？** 沿着上表把每一步的输入嵌入求和展开就秒懂：

- 第 $s=1$ 步输入：$\mathbf{x}_1^{\mathrm{in}} = \mathbf{E}_1(\text{BOS}) + \mathbf{E}_2(\text{PAD}) + \mathbf{E}_3(\text{PAD}) + \mathbf{E}_4(\text{PAD})$ 经主干与 4 个输出头 $\to$ 吐出 `c_{1,1}`；
- 第 $s=2$ 步输入：$\mathbf{x}_2^{\mathrm{in}} = \mathbf{E}_1(c_{1,1}) + \mathbf{E}_2(\text{BOS}) + \mathbf{E}_3(\text{PAD}) + \mathbf{E}_4(\text{PAD})$ $\to$ 同时吐出 `c_{2,1}` 与 `c_{1,2}`（注意此时 `CB2` 已经看见刚生成的 `c_{1,1}`！）；
- 第 $s=4$ 步输入：4 路嵌入 $\mathbf{E}_1(c_{3,1}) + \mathbf{E}_2(c_{2,2}) + \mathbf{E}_3(c_{1,3}) + \mathbf{E}_4(\text{BOS})$ 相加成**一个 $d_{\mathrm{llm}}$ 维向量**送进主干，顶部 4 个并行线性头同时吐出 `(4,1), (3,2), (2,3), (1,4)`——此刻 `t=1` 全部 4 层正式齐备！

再手算一个量化“并行独立假设到底损失多少”的 $2 \times 2$ 双码本分布（对应 `E06-03`）。设同帧 `CB1, CB2` 取值 $\{0, 1\}$，联合概率为 $P(0,0) = P(1,1) = 0.45$、$P(0,1) = P(1,0) = 0.05$，两边缘分布均为 $(0.5, 0.5)$：

- **精确耦合分解**（展平、延迟或 RQ-Transformer）：完美拟合 $P(c_1)P(c_2\mid c_1)$，理论最小交叉熵即联合熵 $H(c_1, c_2) = -2(0.45\ln 0.45 + 0.05\ln 0.05) \approx 1.018230\ \mathrm{nats}$，困惑度 $\mathrm{PPL}_{\mathrm{exact}} \approx 2.7683$。
- **并行独立分解**：无论参数多大，最优并行头只能输出边缘乘积 $0.25$，最小交叉熵 $\ln 4 \approx 1.386294\ \mathrm{nats}$，困惑度飙升至 $4.0000$，凭空多出 $0.368064\ \mathrm{nats}$（$0.5310\ \mathrm{bits}$）的不可消除惩罚！

<a name="sec-6-1-3"></a>

### 6.1.3 零跳步数学推导与退化极限自检

下面严格推导四类方案的因子分解、并行偏差的互信息下界，以及广义延迟模式的因果充要条件。

#### 1. 展平与并行分解，及并行偏差的互信息下界

展平模式令 $s = (t-1)Q + q$，总步数 $S_{\mathrm{flat}} = Q T_a$，联合概率为：

$$P_{\mathrm{flat}}(\mathbf{C}) = \prod_{t=1}^{T_a} \prod_{q=1}^{Q} P_{\theta}\!\left(c_{t,q} \;\middle|\; \mathbf{C}_{<t},\, c_{t,1:q-1}\right), \qquad N_{\mathrm{attn}}^{\mathrm{flat}} = \frac{Q T_a(Q T_a + 1)}{2} \tag{6-3}$$

当 $T_a \gg 1$ 时全局自注意力按 $Q^2$ 倍膨胀（$Q = 8$ 即 $64\times$）。若改用并行模式 $Q_1(c_{t,1})Q_2(c_{t,2})$，它相对真实联合分布 $P(c_{t,1}, c_{t,2})$ 的 KL 散度逐步展开如下：

$$\begin{aligned}
&D_{\mathrm{KL}}\!\left(P(c_{t,1},c_{t,2}) \,\|\, Q_1(c_{t,1})Q_2(c_{t,2})\right) \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2) \log \frac{P(c_1,c_2)}{Q_1(c_1)Q_2(c_2)} \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2) \log \left[ \frac{P(c_1,c_2)}{P(c_1)P(c_2)} \cdot \frac{P(c_1)}{Q_1(c_1)} \cdot \frac{P(c_2)}{Q_2(c_2)} \right] \\
&\quad = \sum_{c_1, c_2} P(c_1,c_2) \log \frac{P(c_1,c_2)}{P(c_1)P(c_2)} + \sum_{c_1} P(c_1)\log\frac{P(c_1)}{Q_1(c_1)} \\
&\qquad + \sum_{c_2} P(c_2)\log\frac{P(c_2)}{Q_2(c_2)} \\
&\quad = I(c_{t,1};\, c_{t,2}) + D_{\mathrm{KL}}\!\left(P(c_{t,1}) \,\|\, Q_1(c_{t,1})\right) + D_{\mathrm{KL}}\!\left(P(c_{t,2}) \,\|\, Q_2(c_{t,2})\right) \\
&\quad \ge I(c_{t,1};\, c_{t,2})
\end{aligned} \tag{6-4}$$

先把两个输出头看到的共同历史固定为 $H=h$。每个头都拟合对应的条件边缘分布时，式 (6-4) 的两项边缘 KL 都为零。按各段历史的概率取平均，最小额外交叉熵为 $I(C_1;C_2\mid H)=\sum_h P(h)I(C_1;C_2\mid H=h)$。上面的二元例把历史视为常量。

例如令 $H$ 是等概率的一个比特，两个码本都复制该比特，即 $C_1=C_2=H$。不看历史时互信息为 $\ln 2$，给定历史后两个头都能确定输出，额外代价为零。即使代价为正，公式也只量化预测损失，听感是否受损还需另做试听对照。

#### 2. 广义延迟模式 $\Delta_q$ 的因果条件与步数算术

为每层码本 $q \in \{1,\dots,Q\}$ 分配偏移 $\Delta_q \in \mathbb{Z}_{\ge 0}$，规定 $(t, q)$ 在全局步 $s = t + \Delta_q$ 生成。因帧号最大为 $T_a$，最末码元必然落在 $S_{\mathrm{delay}} = \max_{t,q}(t + \Delta_q) = T_a + \max_q \Delta_q$；同理，首帧 $t = 1$ 的最慢码本在步 $s = 1 + \max_q \Delta_q$ 完成，故总步数与首帧完整就绪延迟精确为：

$$S_{\mathrm{delay}} = T_a + \max_{1 \le q \le Q}\Delta_q, \qquad L_{\mathrm{delay}} = \frac{1 + \max_{1 \le q \le Q}\Delta_q}{f_r} \tag{6-5}$$

预测 $c_{t,q}$ 时能看见同帧更粗层 $c_{t,q'}$（$q' < q$）的充要条件是严格单调递增：

$$\Delta_{q'} < \Delta_q \quad \forall\, 1 \le q' < q \le Q \tag{6-6}$$

进一步查看因果锥可发现一项免费红利：在全局步 $s = t + \Delta_q$ 处，历史集合 $\{s' < s\}$ 包含全部满足 $t' + \Delta_{q'} < t + \Delta_q$ 的码元，即 $t' \le t + (\Delta_q - \Delta_{q'}) - 1$。只要 $\Delta_q - \Delta_{q'} \ge 2$，精细层在预测帧 $t$ 时不仅可见同帧粗码 $c_{t,q'}$，还能**无额外步数地前瞻未来帧的粗码本**（如线性延迟下 `CB4` 预测帧 $t$ 时已可见直至 $t + 2$ 帧的 `CB1`），顺带平滑谐波过渡。

最小整数解即 MusicGen 线性延迟 $\Delta_q = q - 1$，总步数 $S_{\mathrm{delay}} = T_a + Q - 1$，联合概率与每步输入嵌入聚合为：

$$\begin{aligned}
P_{\mathrm{delay}}(\mathbf{C}) &= \prod_{s=1}^{T_a + Q - 1} \prod_{q=1}^{Q} P_{\theta}\!\left(c_{s-q+1,\,q} \;\middle|\; \{c_{s'-q'+1,\,q'}\}_{s' < s,\, 1 \le q' \le Q}\right), \\
\mathbf{x}_s^{\mathrm{in}} &= \sum_{q=1}^{Q} \mathbf{E}_q\!\left(c_{s-q,\,q}\right) \in \mathbb{R}^{d_{\mathrm{llm}}}
\end{aligned} \tag{6-7}$$

越界索引映射至 `<BOS>` / `<PAD>` 嵌入。退化自检：$\Delta_q \equiv 0$ 退化为并行模式；$Q = 1$ 时三者重合为标准单流。在 `E06-01`（$8\ \mathrm{s}, 12.5\ \mathrm{Hz}, T_a=100, Q=8$）中，延迟模式只需 $107$ 步（展平 $800$ 步），注意力对数缩至 $1.80\%$，代价是首帧完整等待增至 $640\ \mathrm{ms}$。

#### 3. RQ-Transformer（时空深度分层）与声学延迟 $\Delta_{\mathrm{ac}}$

$Q = 8$ 时 $640\ \mathrm{ms}$ 的首帧等待对全双工对话太慢了。**Moshi**（`arXiv:2410.00037`，全双工状态机详见第 9 章）用 **RQ-Transformer** 将全局时间建模与帧内码本建模拆成两级，并加入时间对齐的**内心独白（Inner Monologue）**文本 token $W_t$（防止纯语音自回归出现逻辑漂移）：

1. **时间主干（Temporal Transformer，每帧跑 1 次）**：把上一帧全部 $17$ 路嵌入（1 文本 + 8 系统码 + 8 用户码）相加送入 7B 主干：
   $$\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}(W_{t-1}) + \sum_{q=1}^{Q} \mathbf{E}_q^{(\mathrm{sys})}(\tilde{c}_{t-1,q}^{(\mathrm{sys})}) + \sum_{q=1}^{Q} \mathbf{E}_q^{(\mathrm{usr})}(\tilde{c}_{t-1,q}^{(\mathrm{usr})}), \qquad \mathbf{h}_t = \mathrm{TempTransformer}(\mathbf{e}_{1:t}^{\mathrm{in}}) \tag{6-8}$$
2. **深度主干（Depth Transformer，每帧内串行跑 $Q$ 微步）**：先由 $\mathbf{h}_t$ 预测内心独白 $W_t$，再由轻量 6 层深度网络（$d_{\mathrm{dep}} = 1024$，各层独立权重 $\mathbf{W}^{(q)}$ 防梯度冲突）依次自回归吐出同帧码本：
   $$P\!\left(W_t, \tilde{\mathbf{c}}_t \;\middle|\; \mathbf{h}_t\right) = P_{\mathrm{temp}}\!\left(W_t \;\middle|\; \mathbf{h}_t\right) \prod_{q=1}^{Q} P_{\mathrm{dep}}^{(q)}\!\left(\tilde{c}_{t,q} \;\middle|\; \mathbf{h}_t,\, W_t,\, \tilde{c}_{t,1:q-1}\right) \tag{6-9}$$

为缓解“同一拍既定语义又定声学”的张力，Moshi 在 Depth 内叠加了仅 $1\text{–}2$ 帧的**声学延迟** $\Delta_{\mathrm{ac}}$（仅把 `CB2..CB8` 整体后移 $\Delta_{\mathrm{ac}}$ 帧）：

$$L_{\mathrm{RQ}} = \frac{1 + \Delta_{\mathrm{ac}}}{f_r} \tag{6-10}$$

**单帧 $t = 3$ 完整微步走查（$\Delta_{\mathrm{ac}} = 1$）**：第 $t = 3$ 拍（$240\ \mathrm{ms}$）到来时，先将上帧全部 $17$ 个嵌入相加以 $1$ 个向量进入 7B 时间主干输出 $\mathbf{h}_3$，再由 $\mathbf{h}_3$ 预测内心独白字 $W_3$。

紧接着，6 层深度主干在帧内串行跑 $8$ 微步——先预测**第 3 帧的语义码 `c_{3,1}`（`CB1`）**，再预测**第 2 帧的声学残差 `c_{2,2..8}`（`CB2..CB8`）**，首帧完整等待仅 $L_{\mathrm{RQ}} = (1 + 1) \times 80 = \mathbf{160\ \mathrm{ms}}$（比线性延迟直省 $480\ \mathrm{ms}$）。记下这个结构：§6.3.1 中 **Qwen3-Omni 的 5 层 MTP 子网**本质上就是 Moshi Depth Transformer 的直系近亲！

Depth 子网在单帧内跑完 $Q$ 微步因果注意力后即刻释放极小的帧内状态，**跨帧 KV 缓存严格为零**（显存不随对话时长增长）。

真正制约其扩展的是**独立权重的带宽物理**（`E06-04`）：6 层网络从共享的 $75.50\ \mathrm{M}$ 膨胀为 8 路独立的 $603.98\ \mathrm{M}$。按 BF16 核算，每 $80\ \mathrm{ms}$ 帧须搬运 $1.208\ \mathrm{GB}$（$1.125\ \mathrm{GiB}$），单路便占 $\mathbf{15.1\ \mathrm{GB/s}}$（$14.06\ \mathrm{GiB/s}$），尚未计入 7B 主干。

此外，**MoshiVis**（`2503.15633`）冻结 PaliGemma 视觉编码器与 Moshi 主干，以约 206M 适配模块经门控交叉注意力融合图像信息。

下表汇总五种多码本调度方案在 $T_a = 100,\ Q = 8,\ f_r = 12.5\ \mathrm{Hz}$ 下的精确对比（`E06-01`、`E06-05`）：

| 因子分解方案 | 全局主干步数 $S$ | 注意力对数占比 | 帧内因果 | 理论首帧延迟 | 核心工程瓶颈 |
|---|---|---|---|---|---|
| **展平（Flatten）** | $800$ | $100.0\%$ | 是 | $80\ \mathrm{ms}$（需 $8$ 次主干） | 序列膨胀 $Q\times$、注意力膨胀 $Q^2\times$ |
| **并行（Parallel）** | $100$ | $1.58\%$ | **否** | $80\ \mathrm{ms}$ | 同帧独立假设引发谐波裂化 |
| **线性延迟（MusicGen）** | $107$ | $1.80\%$ | 是 | $640\ \mathrm{ms}$ | $Q$ 增大时首帧延迟线性累加 |
| **RQ-Transformer（Moshi）** | $100$（+ 深度微步） | $1.58\%$ | 是 | $160\ \mathrm{ms}$（$\Delta_{\mathrm{ac}}=1$） | 8 路独立权重解码带宽热点 |
| **块编码（MiMo $P=4$）** | $25$ | $0.10\%$ | 是（块内） | $320\ \mathrm{ms}$（25 Hz 为 $160\ \mathrm{ms}$） | 须攒满 $P$ 帧才产出首块 |

对照 §6.1.1 的“步数–耦合–延迟”不可能三角可见，上述五类方案均在多码本二维网格内做结构权衡（其中块编码详见 §6.4.4）。若换个思路，把多码本直接压至 1～2 层并串入文本流，便得到下一节的**单流语音–文本交错排程**（第 5 类工程路线）：它以串行序列长度换取极简主干，从而绕开深层多码本调度。

<a name="sec-6-1-4"></a>

### 6.1.4 配套图示、多流对齐听觉对照与 Lab 2 交互导读

动手推荐：打开交互实验室 **[Lab 2：延迟模式与 3D TMRoPE](../assets/readme/lab/lab02_delay_pattern_tmrope.html)**，亲自切换 Flatten / Parallel / Delay 阶梯格子，观察首帧完整就绪红线随 $Q$ 移动！

![图20 四种多流自回归模式的主干线性步数增长与注意力 FLOPs 对首帧延迟权衡](../figures/fig20_ch04_delay_pattern_steps.png)

**三步读懂图 20**：

1. **先看左图 (a) 的线性步数对比（$12.5\ \mathrm{Hz}, Q=8$）**：横轴为音频时长，纵轴为主干自回归步数 $S$（均为线性直线，非二次曲线）。$60\ \mathrm{s}$ 时展平红线直冲 **`6,000` 步**，而 Delay（`757` 步）与 Parallel/Moshi（`750` 步）仅差 $Q - 1 = 7$ 步，因此在图底视觉重合，步数直省 **`7.9×`**。
2. **再看右图 (b) 的固定 $Q=8$（$10\ \mathrm{s}$）散点图**：纵轴取对数刻度展示二次方注意力 FLOPs 倍率——Flatten 高挂顶部的 `(80 ms, 64.0×)`，MusicGen Delay 把算力压到 `1.1×` 却把首帧拖到 `640 ms`，Moshi RQ（$\Delta=1$）回到 `(160 ms, 1.0×)`。
3. **警惕左下角空心环里的“伪冠军”警告**：`Qwen3 Talker+MTP`（详参 §6.3）与 `Parallel` 同落理想左下角 `(80 ms, 1.0×)`（图顶空心环防遮挡），但红框明确警示——**Parallel 切断了码本条件依赖，会带来不可消除的谐波裂化**，真正可用的左下角方案是带帧内条件预测的 MTP / Depth 子网！

![图101 展平、并行、延迟模式与 RQ-Transformer 在 1-based CB1..CB4 四帧网格上的拓扑对比](../figures/fig101_concept_four_ar_patterns.png)

**三步读懂图 101**（与 §6.1.2 统一 **1-based `CB1..CB4`、`t=1..4`、`s=1..7`**）：

1. **对比顶行①展平 vs ②并行**：展平把 16 格拉成 16 步长蛇（FLOPs `×16`）；并行虽压成 4 步，但 `CB2..CB4` 在同列完全看不见 `CB1`，导致谐波冲突。
2. **盯紧左下③ Delay 阶梯的红箭头与绿虚线**：`s = 1` 吐 `1,1` 后，红箭头把依赖传入 `s = 2` 的 `1,2`（`CB2` 看见 `CB1`！）；直到 **`s = 4` 绿色竖虚线**，第 1 帧 `(1,1)..(1,4)` 才终于全部齐备。
3. **看右下④ RQ-Transformer 分层结构**：大主干每拍只推进 1 步（`h_1..h_4`），由上方微型 Depth 梯子在同一帧内火速串完 `CB1→CB4`，兼顾短主干与低延迟。

#### 配套听觉对照（2 段共享增益合成 WAV）：码本对齐 vs 错位 1 帧（`+80 ms`）

多流多码本一旦发生帧对齐错误或并行头谐波失配，人耳听起来有多惨烈？运行 [`generate_ch04_audio.py`](../codes/chapters/ch04/examples/generate_ch04_audio.py)（固定种子 `202604`，共享增益 `0.851236`，完整校验数据见 [MANIFEST.json](../codes/chapters/ch04/audio/MANIFEST.json)）生成两段 $2.56\ \mathrm{s}$ 四音节 `/pa-ti-ke-so/` 语音，四个音节起振点精确位于 **`0.16 s`、`0.76 s`、`1.36 s`、`1.96 s`**（**点击试听前请先调低音量**）：

| 试听音频（2.56 s, 16 kHz, 共享增益 `0.851236`） | RMS / Peak（dBFS） | 跨带时延 / 零滞后相关 | 重点聆听坐标与听感差异 |
|---|---|---|---|
| [`ch04_multistream_aligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_aligned.wav) | $-15.38$ / $-3.69$ | `0.0 ms` / **`0.8071`** | `0.16 / 0.76 / 1.36 / 1.96 s`：`CB1` 与 `CB2..8` 严丝合缝，爆破音与谐波清脆聚焦 |
| [`ch04_multistream_misaligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_misaligned.wav) | $-15.76$ / $-1.41$ | `+80.0 ms` / **`0.6007`** | 同四处音节起点：`CB2..8` 高频谐波与爆破音晚到 1 帧（80 ms），出现诡异“双影重音”与相位涂抹 |

> **由点及面听觉启示**：在 $12.5\ \mathrm{Hz}$ 编解码器里，只要写错 1 格延迟偏移下标（例如把 `s - Δ_q` 错写一格，或忘记把 `CB2..8` 与 `CB1` 对齐还原），跨带零滞后相关就从 `0.8071` 骤跌至 `0.6007`，每个辅音都会拖出 $80\ \mathrm{ms}$ 的幽灵重影！这正是 §6.1.2 手算索引表必须逐格严检的工程意义。

<a name="sec-6-1-5"></a>

### 6.1.5 失效边界

> **本节失效边界**：当编解码器码本深度增至 $Q \ge 16$ 且帧率固定在 $12.5\ \mathrm{Hz}$ 时，经典线性延迟模式的首帧就绪延迟至少为 $1.28\ \mathrm{s}$，越过实时对话约 $300\ \mathrm{ms}$ 阈值；此时须改用深度子网络（RQ-Transformer / MTP）或转向低帧率单码本 + 流式解码器。

---

<a name="sec-6-2"></a>

## 6.2 单流与交错式语音-文本自回归架构：GLM-4-Voice、Step-Audio 与 Kimi-Audio

多码本分解解决了多流生成难题，但另一条极简路线提出了一个直击本质的问题：如果把音频编解码器压成**单码本或极少码本**，能否直接把语音离散 token 并进文本大模型的词表，像学一门“新语言”一样用原生单流因果 Transformer 统一听、想、说？

设合并词表为 $\mathcal{V}_{\mathrm{uni}} = \mathcal{V}_{\mathrm{txt}} \cup \mathcal{V}_{\mathrm{aud}} \cup \mathcal{V}_{\mathrm{ctrl}}$，单流主干在统一序列 $\mathbf{u} = (u_1,\dots,u_N)$ 上优化标准下一 token 负对数似然：

$$\mathcal{L}_{\mathrm{AR}}(\theta) = -\sum_{m=1}^{N} \log P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right), \qquad P_{\theta}\!\left(u_m \;\middle|\; u_{<m}\right) = \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{uni}} \mathbf{h}_m\right)_{u_m} \tag{6-11}$$

关于早期离散多模态统一建模的代表架构与许可证对照，可先行查阅 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)；下方的早期探索脉络供二遍进阶对照。

<details>
<summary>📚 扩展阅读：早期离散统一表征探索（Unified-IO 2 / SpeechGPT / AnyGPT）</summary>

**Unified-IO 2**（`2312.17172`）把不同模态编码到共享空间。**SpeechGPT**（`2305.11000`）与 **AnyGPT**（`2402.12226`）用离散表示处理语音。若系统必须先生成整段文字才开始发声，首包就要等到这段文字完成。也有模型尝试直接生成语音，如 **MOSS-Speech**（`2510.00499`）。除 **SpeechGPT 2.0** 外，还可对照下面三种设计。

</details>
**GLM-4-Voice（短块 13:26 交错压低首包）$\to$ Step-Audio（2:3 双码本补回歌唱韵律）$\to$ Kimi-Audio（输入加连续特征 + 输出拆双头根治词表竞争）**。

<a name="sec-6-2-1"></a>

### 6.2.1 GLM-4-Voice：12.5 Hz 超低码率单码本与 13:26 交错节拍

Zhipu AI（`zai-org/GLM-4-Voice`）的 **GLM-4-Voice**（`arXiv:2412.02612`）靠两项简洁设计打响单流实时对话第一枪：

1. **极低码率单码本**：在 Whisper 中间层插单级 VQ（$V_a = 16{,}384 \Rightarrow 14\ \mathrm{bits}$），帧率 $12.5\ \mathrm{Hz}$，总码率仅：
   $$R_{\mathrm{GLM}} = f_r \log_2 V_a = 12.5 \times 14 = 175\ \mathrm{bps} \tag{6-12}$$
   彻底绕开多码本调度，精细音色由后端流式 CosyVoice 流匹配声码器补全。
2. **精确 `13:26` 文本–语音交错**：基于 GLM-4-9B 续训，输出时严格按**每 13 个文本 token 紧跟 26 个语音 token**（$1:2$ 比例）交替推进：
   $$\mathbf{u}_{\mathrm{out}} = \big[\underbrace{w_1,\dots,w_{13}}_{13\ \text{text}},\; \underbrace{a_1,\dots,a_{26}}_{26\ \text{speech}\ (2.08\ \mathrm{s})},\; w_{14},\dots,w_{26},\; a_{27},\dots,a_{52},\;\dots\big] \tag{6-13}$$
   **为什么选 `1:2` 而不是真实语速比 `1:3.5`？** 因为刻意多放一点文字，能让**文字块永远略微跑在对应声音前面充当“提词器”**！句子快结束时若文本先发完 `<EOS>`，剩余尾部语音则一次性连续吐完。后端只需攒满前 10 个语音 token（位于第 23 步，`E06-06`）即可启动首包播放。

![图146 单流纯语音自回归与 GLM-4-Voice 文本–语音 13:26 固定交错自回归序列编排及动态交错演进对比](../figures/fig146_concept_interleaved_ar_strip.png)

**三步读懂图 146**：

1. **先看上栏 (a) 纯语音单流的痛点**：直接让模型从头到尾只吐声学码 `A1 A2 ... A52`，缺乏显式文字思维锚点，长回复里很容易出现逻辑漂移、算错数或念错专有名词。
2. **再看下栏 (b) GLM-4-Voice 的 `13:26` 固定交错丝带与红虚线起播点**：模型先快速写下 13 个文本 token `T1..T13`，立刻越过红虚线进入 TTFA 首音起播区（开始生成语音并攒满前 10 token 即起播），续吐 26 个语音 token `A1..A26`（$2.08\ \mathrm{s}$）；蓝弧显示声学块紧紧锚定前 13 字内容，绿弧显示下一块文本 `T14..T26` 又能回看历史声学韵律！
3. **盯紧底部紫色指针与排程归属说明**：文本与语音共用**同一条因果注意力链与统一 KV Cache 顺序指针**；需注意固定 `13:26` 块排程专属于 **GLM-4-Voice**（`arXiv:2412.02612`），而后续 **Step-Audio-2** 与 **Qwen3.5 ARIA** 则演进为按语义边界自适应切换的动态交错排程。

<a name="sec-6-2-2"></a>

### 6.2.2 Step-Audio：16.7 Hz 与 25 Hz 双码本的 2:3 节拍对齐

$175\ \mathrm{bps}$ 单码本难以表现唱歌、说唱与复杂方言的韵律。**Step-Audio**（`arXiv:2502.11946`，130B 主干 + 3B TTS）保留单流框架，改为**异频双码本 `2:3` 交错**：语言学码本（linguistic）$50/3 \approx 16.7\ \mathrm{Hz}$（$V = 1{,}024$，$10\ \mathrm{bits}$）与语义码本（semantic）$25\ \mathrm{Hz}$（$V = 4{,}096$，$12\ \mathrm{bits}$）。式 (6-14) 与 `E06-07` 约定下标 $\mathrm{sem}$ 指前一路，$\mathrm{ac}$ 指后一路。按这个顺序核对周期。

$$\Delta T_{\mathrm{sem}} = \frac{2}{50/3\ \mathrm{Hz}} = 0.12\ \mathrm{s}, \qquad \Delta T_{\mathrm{ac}} = \frac{3}{25\ \mathrm{Hz}} = 0.12\ \mathrm{s} \tag{6-14}$$

每 $120\ \mathrm{ms}$ 对齐 2 个语言学符号与 3 个语义符号，总码率约 $467\ \mathrm{bps}$。合并速率为 $41.7\ \mathrm{tok/s}$，约是示例文本速率的 $14\times$。**Step-Audio-AQAA**（`2506.08967`）沿用双码本。**Step-Audio 2**（`2507.16632`）用适配器把编码器的 25 Hz 特征降至 12.5 Hz，再输入语言模型，另支持工具调用。**StepAudio 3 Realtime**（`2609.14005`）支持全双工交互和边说边想。声学推理 Step-Audio-R1 见第 7、13 章。

<a name="sec-6-2-3"></a>

### 6.2.3 Kimi-Audio：输入端“连续+离散”混合融合与输出端双并行头

**输入量化损耗与输出词表竞争**：前两款方案输入全靠离散量化（环境声与叹息一丢就找不回），且输出挤在统一词表里互抢概率。**Kimi-Audio**（`arXiv:2504.18425`，基于 Qwen2.5-7B，总参约 9.8B）做了一次精妙的不对称改造：

1. **输入端“连续 + 离散”相加**：对每帧 $12.5\ \mathrm{Hz}$ 音频，同时取离散语义 VQ token 与连续 Whisper 隐向量，线性投影对齐后逐帧相加，兼顾语义对齐与环境音保真：
   $$\mathbf{x}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{sem}}\!\left(c_t^{\mathrm{sem}}\right) + \mathbf{W}_{\mathrm{ac}} \mathbf{h}_t^{\mathrm{Whisper}} \in \mathbb{R}^{d_{\mathrm{llm}}} \tag{6-15}$$
2. **输出端双并行头**：主干顶部拆成独立的文本头 $\mathbf{W}_{\mathrm{txt}}$ 与音频语义头 $\mathbf{W}_{\mathrm{aud}}$——推理每一步按节拍同步推进，需要出字时文本头吐字、无需出字时吐 `<PAD>`，音频头同步吐声学语义码再经分块流式流匹配 Detokenizer 合成波形。

下表并排对照三款单流与准单流旗舰的递进取舍：

| 维度 | GLM-4-Voice (`2412.02612`) | Step-Audio (`2502.11946`) | Kimi-Audio (`2504.18425`) |
|---|---|---|---|
| **语言主干** | GLM-4-9B（1T token 续训） | Step-1 130B | Qwen2.5-7B（总计约 9.8B） |
| **输入声学表征** | 12.5 Hz 单码本 VQ | 16.7 + 25 Hz 双码本 VQ | **12.5 Hz 离散语义 + 连续 Whisper** |
| **音频输出码率** | 12.5 Hz, $V=16384$, 175 bps | 41.7 tok/s, 467 bps（2:3） | 12.5 Hz 离散语义 token |
| **输出头结构** | 统一词表交错（`13:26`） | 统一词表交错（`2:3`） | **分离并行文本头 + 音频头** |
| **核心优势与短板** | 码率极低；细节依赖声码器 | 歌唱韵律强；序列膨胀 $14\times$ | 兼顾理解与对话；尚无原生视觉 |

<a name="sec-6-2-4"></a>

### 6.2.4 统一词表 Softmax 竞争 vs. 分离并行头：数学推导与手算算例

Kimi-Audio 刻意拆开文本头与音频头，针对的是多模态训练中最隐蔽的数值病灶——**统一词表 Softmax 配分函数竞争**。

#### 1. 直觉与手算玩具例（`E06-08`）

在统一词表里，哪怕当前步只想吐一个文字，Softmax 分母 $Z_{\mathrm{uni}}$ 仍要把整个音频词表的指数全加进来。设真值为文本 token $y^* = 0$，文本 logits 为 `[2.5, 1.0, 0.2, -0.5]`，音频 logits 为 `[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]`：

- **分离并行头**：分母仅算 $Z_{\mathrm{txt}} \approx 16.728709$，正确概率 $p_{\mathrm{sep}}(y^*) \approx 0.7282$，损失 $\mathcal{L}_{\mathrm{sep}} \approx \mathbf{0.3171\ \mathrm{nats}}$，音频怎么漂移都纹丝不动。
- **统一词表头**：加上音频分母 $Z_{\mathrm{aud}} \approx 9.667092$ 后，$36.62\%$ 的概率泄漏给了音频词表，损失抬升至 $\mathbf{0.7732\ \mathrm{nats}}$；若音频 logits 受高频梯度牵引整体上漂 $+2.0$，$Z_{\mathrm{aud}}$ 骤增 $e^2 \approx 7.39$ 倍，音频吸走 **$81.02\%$** 概率，文本损失暴涨至 **$1.9791\ \mathrm{nats}$**！

#### 2. 零跳步推导与 `z-loss` 稳压直觉

令 $Z_{\mathrm{uni}} = Z_{\mathrm{txt}} + Z_{\mathrm{aud}}$。当目标为文本 token $y^* \in \mathcal{V}_{\mathrm{txt}}$ 时，统一词表损失增量与音频 logits 反向梯度精确为：

$$\begin{aligned}
\mathcal{L}_{\mathrm{uni}} - \mathcal{L}_{\mathrm{sep}}
&= \left(-\ell_{y^*} + \log(Z_{\mathrm{txt}} + Z_{\mathrm{aud}})\right) - \left(-\ell_{y^*} + \log Z_{\mathrm{txt}}\right) \\
&= \log\!\left(\frac{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}}{Z_{\mathrm{txt}}}\right)
= -\log\!\left(1 - P_{\mathrm{leak}}^{\mathrm{aud}}\right), \qquad
P_{\mathrm{leak}}^{\mathrm{aud}} \triangleq \frac{Z_{\mathrm{aud}}}{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}} \\
\frac{\partial \mathcal{L}_{\mathrm{uni}}}{\partial \ell_u}
&= \frac{e^{\ell_u}}{Z_{\mathrm{txt}} + Z_{\mathrm{aud}}} = P_{\mathrm{uni}}(u) > 0 \quad \forall\, u \in \mathcal{V}_{\mathrm{aud}}, \qquad
\sum_{u \in \mathcal{V}_{\mathrm{aud}}} \left|\frac{\partial \mathcal{L}_{\mathrm{uni}}}{\partial \ell_u}\right| = P_{\mathrm{leak}}^{\mathrm{aud}}
\end{aligned} \tag{6-16}$$

**为什么 Chameleon（`2405.09818`）要加 `QK-Norm` 与 `z-loss`？** 前者在注意力内部归一化查询和键。输出端所有 logits 同时加上 $+50$ 时，Softmax 概率不变，$\log Z_{\mathrm{uni}}$ 却增加 $50$。这说明概率本身无法约束共同漂移。**`z-loss`** 在损失中加入 $\lambda_z \log^2 Z_{\mathrm{uni}}$，惩罚对数配分函数偏离 $0$，但不强制它等于 $0$。分离并行头则让文本与语音分别归一化并独立设置采样温度。

<a name="sec-6-2-5"></a>

### 6.2.5 失效边界

> **本节失效边界**：在单流统一词表中，若音频帧率超过文本 token 速率的 $4$ 倍且文本回放不足，可对照训练前后的文本困惑度来检查配分竞争是否伴随文本退化（“语音税”）。这里的倍数只描述示例中的速率差。极低码率单码本（如 $175\ \mathrm{bps}$）无法保真刻画重叠人声、乐器织体与复杂环境声。

---

<a name="sec-6-3"></a>

## 6.3 解耦 Thinker–Talker 双系统与 3D 时间对齐位置编码（TMRoPE）

第 6.2 节揭示了单流统一词表的两难：高帧率声学码塞进文本词表会诱发配分竞争与“语音税”；可若退回传统级联管线（ASR $\to$ 文本 LLM $\to$ TTS），离散文字瓶颈又会把语气、反讽与环境声彻底抹平。

本节用两个问题读懂 **Thinker–Talker 双系统**与 **3D 时间对齐旋转位置编码（TMRoPE）**。发声模块除了拿到回复文字，还能读取用户说话时的哪些线索？画面和音频采样率不同，模型怎样判断二者是否同时发生？前者要追踪特征传递路径，后者要核对时间坐标的单位。

<a name="sec-6-3-1"></a>

### 6.3.1 从双轨隐态桥接到多模态特征直连：为什么 Thinker–Talker 不同于级联？

设经编码与时空对齐后的多模态上下文为 $\mathbf{Z}_{\mathrm{omni}}$。Thinker（参数 $\theta_T$）像标准多模态大模型一样自回归地推进文本思考与回答：

$$\mathbf{h}_i^{\mathrm{think}} = \mathrm{Thinker}_{\theta_T}\!\left(\mathbf{Z}_{\mathrm{omni}},\, w_{<i}\right) \in \mathbb{R}^{d_T}, \qquad P_{\mathrm{think}}\!\left(w_i \;\middle|\; w_{<i}, \mathbf{Z}_{\mathrm{omni}}\right) = \operatorname{softmax}\!\left(\mathbf{W}_{\mathrm{txt}} \mathbf{h}_i^{\mathrm{think}}\right)_{w_i} \tag{6-17}$$

Thinker–Talker 与传统级联的分水岭在于**跨文字瓶颈的声学条件桥接**，并在三代系统间完成了解耦演进：**Qwen2.5-Omni**（`arXiv:2503.20215`）将 Thinker 顶层的**连续隐状态 $\mathbf{h}_i^{\mathrm{think}}$** 与**离散文本嵌入 $\mathbf{E}_{\mathrm{txt}}(w_i)$** 双轨送入 Talker（式 6-18）。

[Qwen3-Omni 报告 §2.1、§2.4](https://arxiv.org/html/2509.17765v1) 将文字和音视频分开处理。Talker 读取流式文本 token $w_i$、历史文本和多模态特征 $\mathbf{Z}_{\mathrm{mm}}$，取消对 Thinker 高层文本表示的依赖。[Qwen3.5-Omni 报告 §2.2～§2.4](https://arxiv.org/html/2604.15804v1) 中的 $6.25\ \mathrm{Hz}$ 对应 AuT **输入编码**，每个时间位置间隔 $160\ \mathrm{ms}$。输出端的 ARIA 另行决定文字与语音单元的交错顺序。两代桥接可抽象为

$$\mathbf{c}_i = \phi_{\mathrm{bridge}}\!\left(\mathbf{h}_i^{\mathrm{think}}\ \text{or}\ \mathbf{Z}_{\mathrm{mm}},\, \mathbf{E}_{\mathrm{txt}}(w_i)\right) \in \mathbb{R}^{d_S} \tag{6-18}$$

将式 (6-18) 具化为带混合权重 $\alpha \in [0, 1]$ 的线性桥接 $\mathbf{c}_i = \alpha \mathbf{W}_h \mathbf{h}_i^{\mathrm{think}} + (1 - \alpha)\mathbf{W}_e \mathbf{E}_{\mathrm{txt}}(w_i)$，其中 $\mathbf{W}_h, \mathbf{W}_e$ 将两路投影至维度 $d_S$（维数对齐时取单位阵）。

在 `E06-09` 的玩具例中，两句回复吐出相同字面“干得真棒”（共享嵌入 $\mathbf{e}_{\mathrm{same}}$），但 Thinker 在真诚与讽刺语境下输出 $\mathbf{h}_1 = [0.8, 0.6, 0.4, 0.2]^\top$ 与 $\mathbf{h}_2 = [-0.8, -0.6, 0.4, 0.2]^\top$（间距 $2.0$）。取 $\alpha = 0$（纯文本级联）时，Talker 输入间距塌缩为 **`0.0`**；取 $\alpha = 0.5$ 时，输入间距保留为 **`1.0`**。

把例中两句话的文字固定，再遮掉音视频特征 $\mathbf{Z}_{\mathrm{mm}}$，就能检验发声模块是否利用语气线索。[Qwen3-Omni 的设计](https://arxiv.org/html/2509.17765v1) 允许在语音合成前修改回复文字，同时保留音视频条件。去掉高层文本隐态 $\mathbf{h}_i^{\mathrm{think}}$ 这一路后，仍要检查其他可微路径。只有语音损失到 Thinker 参数的梯度路径全部截断时，才可据此写出 $\nabla_{\theta_T}\mathcal{L}_{\mathrm{talk}} = \mathbf{0}$。文本能力是否保持，还要在相同任务上复测。

**形式化定义流式游标 $\pi(t)$**：记 $\pi:\{1,\dots,T_a\} \to \{1,\dots,L_y\}$ 为单调非降的流式对齐映射，表示推进至第 $t$ 帧声学码时 Talker 获准读取的最新文本条件编号，满足 $1 \le \pi(1) \le \dots \le \pi(T_a) \le L_y$。

假设播放端每秒消耗约 $3\text{–}4$ 个文本条件，每帧只推进到本帧要用的文字，则 $\pi(t)$ 约每 $3\text{–}4$ 个 $12.5\ \mathrm{Hz}$ 声学帧加 $1$。这是消费节拍，模型可以提前算出更多文字。Talker 每帧只看已到达条件 $\mathbf{c}_{\le \pi(t)}$ 并预测主码本 `CB0`（0-based 记为 $a_{t,0}$），再由轻量 5 层 **MTP 子网**同帧补齐残差 `CB1..15`——其结构正是 §6.1.3 Moshi Depth Transformer 的直系近亲：

$$P_{\mathrm{talk}}\!\left(\mathbf{a}_{1:T_a} \;\middle|\; \mathbf{c}_{1:L_y}\right) = \prod_{t=1}^{T_a} \underbrace{P_{\theta_S}\!\left(a_{t,0} \;\middle|\; \mathbf{a}_{<t},\, \mathbf{c}_{\le \pi(t)}\right)}_{\mathrm{Talker\ AR:\ CB\ 0}} \cdot \underbrace{\prod_{q=1}^{Q-1} P_{\theta_{\mathrm{MTP}}}\!\left(a_{t,q} \;\middle|\; \mathbf{h}_t^{\mathrm{talk}},\, a_{t,<q}\right)}_{\mathrm{MTP:\ residual\ CBs\ }1\dots Q-1} \tag{6-19}$$

![图102 Qwen3-Omni 稀疏 MoE Thinker–Talker 全模态架构流（离散文本与底层多模态特征直连）](../figures/fig102_concept_thinker_talker_qwen3.png)

**三步读懂图 102**：

1. **从左侧三模态前端汇入**：①a 音频经 **AuT（约 0.6B）** $8\times$ 降采为 $12.5\ \mathrm{Hz}$、①b 视觉采用以 SigLIP2-So400m 初始化的 **Qwen3-VL 视觉编码器（约 543M）**（取代 Qwen2.5-Omni 的 Qwen-ViT）、①c 文本走 BPE 对角坐标，三路经 ② **交错 TM-RoPE `[24, 20, 20]` · `80 ms`** 时钟融合（废除固定 2 秒分块）后送入 ③ **Thinker（30.5B-A3.3B 稀疏 MoE，128 专家 Top-8）**；纯文本任务可直接输出文字。
2. **看清中间 Qwen3-Omni 的解耦桥接**：上方蓝虚线仅传递 Thinker 输出的**离散文本 token $w_i$**（切断了 Qwen2.5-Omni 的顶层文本连续隐态依赖），下方绿实线从前端**直连底层多模态音视特征 $\mathbf{Z}_{\mathrm{mm}}$** 提供韵律与声学语境。两条线表示数据传递，训练时的梯度路径另行核对。
3. **追踪右侧发声流水线**：④ **Talker（3B-A0.3B MoE）** 以 $12.5\ \mathrm{Hz}$ 预测主码 `CB0` $\to$ ⑤ **5L 轻量 MTP（~80M）** 同帧 15 微步补全 `CB1..15`（$2.2\ \mathrm{kbps}$）$\to$ ⑥ **Code2Wav（~200M 因果卷积）** 零前瞻上采样 $1{,}920\times$，输出 24 kHz 波形。[报告表 2](https://arxiv.org/html/2509.17765v1#S2.T2) 估计的音频冷启动首包耗时，以毫秒计，单路为 `72 + 88 + 57 + 14 + 3 = 234`，四路并发为 `728 ms`。这些值不含客户端播放缓冲。

围绕 Thinker–Talker 范式，除渐进分阶段对齐的 **VITA-1.5**（`2501.01957`）、**Ola**（`2502.04328`）与 **OpenOmni**（`2501.04561`）外，开源社区还分化出三类典型工程变体：

| 开源工程变体路线 | 代表模型与许可 | 核心差异化设计 |
|---|---|---|
| **分阶段冻结主干** | **Freeze-Omni**（`2411.00774`）、**LLaMA-Omni 2**（`2505.02625`） | LLaMA-Omni 2 在 I(a) 训练语言主干，阶段 II 将其冻结（$\nabla_{\theta_T}\mathcal{L}=\mathbf{0}$）并训练流式语音侧模块 |
| **双分辨与长音频解耦** | **Fun-Audio-Chat**（`2512.20156`, Apache-2.0）、**MGM-Omni**（`2509.25131`） | 前者用双分辨表征缓解语音与文字的速率差。后者报告可理解超过 1 小时的输入、生成超过 10 分钟的语音 |
| **端侧轻量全双工** | **MiniCPM-o 4.5**（`2604.27393`, 9B） | 升级 SigLIP 2 + Qwen3-8B + CosyVoice2 语音头，支持端侧全双工 |

注：**MiniCPM-o 2.6**（8B，SigLIP-400M + Qwen2.5-7B + ChatTTS）与 **4.5**（9B）为两代不同结构，选型时须区分（Omni-Flow 全双工见第 9 章）。

<a name="sec-6-3-2"></a>

### 6.3.2 3D 时间对齐位置编码（TMRoPE）：从 Qwen2.5 `40 ms` 到 Qwen3 `80 ms` 交错演进

当 Thinker 同时摄入文本、音频与视频时，标准 1D RoPE 会撞上一道**物理时间错位壁垒**。

#### 1. 物理直觉与 4 秒手算例（`E06-11`，Qwen2.5-Omni `40 ms` 基准）

标准 1D RoPE 只按序列序号 $m = 0, 1, 2, \dots$ 旋转。但一段 $2\ \mathrm{s}$ 的 $25\ \mathrm{Hz}$ 音频只占 $50$ 个 token，同期 $2\ \mathrm{fps}$、$16\times 16$ 视频却占 $4 \times 256 = 1{,}024$ 个 token！在 Qwen2.5-Omni 的 $4\ \mathrm{s}$ 两块 $2\ \mathrm{s}$ 交错序列中（每块先排 1,024 视频再排 50 音频），观察物理时刻 $t_{\mathrm{c}} = 1.0\ \mathrm{s}$：

- **1D RoPE 视角**：第 2 帧视频左上角块落在序号 **`#512`**，同一毫秒的第 25 号音频却排在 **`#1049`**（$1024 + 25$）——同一声画被硬生生撕开 **`537` 格**（块首 $t_{\mathrm{c}} = 0$ 更拉开 `1,024` 格）！
- **3D TMRoPE 演进视角**：**Qwen2.5-Omni**（`2503.20215`，分块 `[16, 24, 24]`）将时间轴钉在 **`40 ms` 挂钟** $p_t = \lfloor t_{\mathrm{c}} / 40\ \mathrm{ms} \rfloor$ 上，$t_{\mathrm{c}} = 1.0\ \mathrm{s}$ 时音视频同取 **`p_t = 25`**（偏移 `0`）；**Qwen3-Omni**（`2509.17765` §2.2～2.3）则配合 $12.5\ \mathrm{Hz}$ AuT 升级为**频段交错 `[24, 20, 20]`**、每时间单位 **`80 ms`**，并废除了固定 $2\ \mathrm{s}$ 分块限制；**Qwen3.5-Omni**（`2604.15804`）进一步对齐 $6.25\ \mathrm{Hz}$（**`160 ms`**）长上下文节拍。

#### 2. 极小 4D 旋转手算与 `[16, 24, 24]` 分裂推导

先看一个极小 4 维向量 $\mathbf{q} = [1, 0, 1, 0]^\top$，拆成 2 维时间 + 2 维空间，对应频率 $\theta_t = \frac{\pi}{2}, \theta_h = \frac{\pi}{4}$。给坐标 $\mathbf{p} = (p_t=1, p_h=2)$ 做分块旋转：前两维按 $p_t \theta_t = 90^\circ$ 把 $[1, 0]$ 转成 $[0, 1]$，后两维按 $p_h \theta_h = 90^\circ$ 把 $[1, 0]$ 也转成 $[0, 1]$，两块互不串扰！

把这一思想扩到 $d_h = 128$（$64$ 个二维旋转对，频率 $\theta_j = B_{\mathrm{rope}}^{-2j/d_h}$），按 `mrope_section = [16, 24, 24]` 切为时间 16 对（32 维）、高 24 对（48 维）、宽 24 对（48 维）：

$$\mathbf{R}_{\Theta}(\mathbf{p}) = \operatorname{diag}\!\Big(\underbrace{\mathbf{R}_{\Theta^{(t)}}(p_t)}_{32\ \mathrm{dims}},\; \underbrace{\mathbf{R}_{\Theta^{(h)}}(p_h)}_{48\ \mathrm{dims}},\; \underbrace{\mathbf{R}_{\Theta^{(w)}}(p_w)}_{48\ \mathrm{dims}}\Big) \in \mathbb{R}^{128 \times 128} \tag{6-20}$$

各模态 3D 坐标按统一 `40 ms` 挂钟赋值（$p_0$ 为前序偏移）：

$$\begin{aligned}
\mathbf{p}_{\mathrm{txt}}(n) &= (n,\; n,\; n), \\
\mathbf{p}_{\mathrm{aud}}(t_{\mathrm{c}}) &= \big(p_t(t_{\mathrm{c}}),\; p_t(t_{\mathrm{c}}),\; p_t(t_{\mathrm{c}})\big), \qquad p_t(t_{\mathrm{c}}) = \left\lfloor \frac{t_{\mathrm{c}}}{\Delta t_{\mathrm{tick}}} \right\rfloor + p_0, \\
\mathbf{p}_{\mathrm{vid}}(t_{\mathrm{c}}, r, c) &= \big(p_t(t_{\mathrm{c}}),\; r,\; c\big)
\end{aligned} \tag{6-21}$$

> **初学者必问：音频没有高宽，为什么给它赋对角坐标 `(p_t, p_t, p_t)` 而不是 `(p_t, 0, 0)`？**
> 如果赋成 `(p_t, 0, 0)`，后 48 对高宽旋转维的角度永远是 $0$，相当于白白浪费了 **75%** 的旋转维度，纯音频长程位置分辨力会大幅坍缩！而走三维对角线 `(p_t, p_t, p_t)` 一举两得：① 纯音频序列精确退化为 **100% 满容量 1D RoPE**，无缝继承预训练长程先验；② 与视频 `(p_t, r, c)` 做内积时，负责毫秒级唇动对齐的**前 16 对最高频时间维**依然精确满足 $\Delta p_t = 0$！

利用 $\mathbf{R}_2(\phi)^\top \mathbf{R}_2(\psi) = \mathbf{R}_2(\psi - \phi)$ 展开分块内积，直接证得纯文本退化恒等性与三维相对平移不变性（`E06-10` 实测平移误差仅 $7.1 \times 10^{-15}$）：

$$\begin{aligned}
\left\langle \mathbf{R}_{\Theta}(\mathbf{p}_q)\mathbf{q},\; \mathbf{R}_{\Theta}(\mathbf{p}_k)\mathbf{k} \right\rangle
&= \mathbf{q}^\top \mathbf{R}_{\Theta}(\mathbf{p}_q)^\top \mathbf{R}_{\Theta}(\mathbf{p}_k) \mathbf{k} \\
&= \sum_{a \in \{t,h,w\}} \left(\mathbf{q}^{(a)}\right)^\top \mathbf{R}_{\Theta^{(a)}}(p_{q,a})^\top \mathbf{R}_{\Theta^{(a)}}(p_{k,a}) \mathbf{k}^{(a)} \\
&= \sum_{a \in \{t,h,w\}} \left(\mathbf{q}^{(a)}\right)^\top \mathbf{R}_{\Theta^{(a)}}\!\left(p_{k,a} - p_{q,a}\right) \mathbf{k}^{(a)}
\end{aligned} \tag{6-22}$$

从波长谱可直接看懂 Qwen2.5 到 Qwen3 的跃迁：在 $B_{\mathrm{rope}} = 10{,}000, d_h = 128$（图 21(b)）下，连续 `[16, 24, 24]` 把时间轴限在 $j = 0\dots 15$ 对，最慢对 $\theta_{15} = 10{,}000^{-30/128} \approx 0.1155$，波长仅 $\lambda_{15} = 2\pi/\theta_{15} \approx \mathbf{54.4\ \mathrm{ticks}}$（`40 ms` 下仅 **$2.18\ \mathrm{s}$**），长对话迅速卷绕。

改用全频段交错 `[24, 20, 20]` 后，24 对时间轴直抵低频尾部 $j \approx 60\text{–}63$。即便按 $B_{\mathrm{rope}}=10^4$ 核算，尾部波长亦超 $3.5 \times 10^4\ \mathrm{ticks}$，对应 `80 ms` 刻度跨逾 $47\ \mathrm{min}$，从而兼顾毫秒唇动与小时级长程外推。

同时，式 (6-21) 的因果向下取整带来单侧离散量化误差 $t_{\mathrm{c}} - \lfloor t_{\mathrm{c}} / \Delta t_{\mathrm{tick}} \rfloor \Delta t_{\mathrm{tick}} \in [0, \Delta t_{\mathrm{tick}})$，即在 `40 ms` 钟下严格落入 **$[0, 40)\ \mathrm{ms}$**。

参照国际广播标准 **ITU-R BT.1359-1**（$[-125, +45]\ \mathrm{ms}$）与 **EBU R37**（特写窗 $[-60, +40]\ \mathrm{ms}$），以音频超前为正 $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$（第 8、19 章）。该量化上界恰与 $+40\ \mathrm{ms}$ 同量级，但端到端音画偏差仍须实测。

Qwen3-Omni 的 `80 ms` 刻度与 $12.5\ \mathrm{Hz}$ AuT 帧移严格 1:1 锁相（$\Delta p_t = 1$）。打开 **[Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html)** 可在 `Qwen2.5-Omni (40 ms)` 与 `Qwen3-Omni (80 ms)` 预设间一键对比！

![图21 Qwen2.5-Omni 基准：3D TMRoPE 40 ms 物理时钟四轨对齐与 mrope_section 16-24-24 波长谱分配](../figures/fig21_ch04_tmrope_40ms_timeline.png)

**三步读懂图 21（Qwen2.5-Omni `40 ms` 基准与 Qwen3 `80 ms` 对照）**：

1. **看左图 (a) 四条轨道如何共用 `40 ms` 基准挂钟**：横轴 $p_t \in [0, 100)$ 对应 $0\sim 4.0\ \mathrm{s}$（绿/米底色标出 Qwen2.5-Omni 的两个 $2\ \mathrm{s}$ 交错块），$25\ \mathrm{Hz}$ 音频每步 $\Delta p_t = 1$、$12.5\ \mathrm{Hz}$ 对照流每步 $\Delta p_t = 2$；在 Qwen3-Omni 自有 `80 ms` 时钟下则直接简化为 $\Delta p_t = 1$ 且无需固定 $2\ \mathrm{s}$ 分块。细节对照：$2\ \mathrm{fps}$ 视频落在半刻度的 $1.5\ \mathrm{s}$（$37.5$）与 $3.5\ \mathrm{s}$（$87.5$）处，式 (6-21) 因果 `floor` 记为 `37/87`，而图 21(a) 绘图采用 IEEE 最近偶数刻度舍入，故标点位于 `38/88`。
2. **看右图 (b) 的对数波长曲线**：在 Qwen2.5-Omni 的连续分块 `[16, 24, 24]` 中，前 16 对（红线，时间轴 $T$）独占最高频，中后 48 对分配给空间 $H, W$；Qwen3-Omni 进一步升级为全频段交错 `[24, 20, 20]`，使时间轴同时拥有高频定位与低频超长上下文外推能力。
3. **对照下图 103(b) 底部对照条看 1D 错位对比**：图 21(a) 展示 40 ms 对齐后的多轨节拍，图 103(b) 底部用 $t = 1.0\ \mathrm{s}$ 直接对照了 1D 序号撕裂（视 `#512` vs 音 `#1049`，错位 `537` 格）与物理时钟归零（$\Delta p_t = 0$）。

![图103 3D TMRoPE 三轴坐标立方体、2 秒交错协议与 1D 序号错位对比](../figures/fig103_concept_tmrope_3d_cube.png)

**三步读懂图 103**：

1. **看左图 (a) 3D 坐标立方体**：文本 $(n,n,n)$ 与音频 $(p_t,p_t,p_t)$ 沿同一条紫虚对角线推进，视频帧 `#1` $(p_t=1)$ 与 `#2` $(p_t=4)$ 则是垂直切穿时间轴的二维平面，同一时刻的所有视觉块都在同一张切片上。
2. **看右图 (b) 上中两栏**：顶栏明示 128 维注意力头拆分为 `32 + 48 + 48` 三段旋转块；中栏展示流式 `2 s` 交错协议——每 2 秒捆绑一组视觉与音频块，让同窗音画共享 $p_t \in [0, 50)$。
3. **看右图 (b) 底部黄框**：直观对照 $t = 1.0\ \mathrm{s}$ 处 1D 序号的 `537 格` 错位如何通过 `40 ms` 物理时钟瞬间锁定为 $\Delta p_t = 0$。

<a name="sec-6-3-3"></a>

### 6.3.3 双系统 KV 缓存显存预算：Thinker + Talker + 流式编码器

解耦双系统消除了“语音税”，却要求推理引擎同时托管三份状态。BF16 下单元素 $b = 2\ \mathrm{B}$，按二进制 $\mathrm{MiB} = 2^{20}\ \mathrm{B}$、$\mathrm{GiB} = 2^{30}\ \mathrm{B}$ 核算，单路全模态会话的总字节开销为：

$$M_{\mathrm{KV}}^{\mathrm{omni}} = \underbrace{2 L_T B H_{\mathrm{kv}}^{(T)} S_{\mathrm{think}} d_h^{(T)} b}_{\mathrm{Thinker\ KV}} + \underbrace{2 L_S B H_{\mathrm{kv}}^{(S)} S_{\mathrm{talk}} d_h^{(S)} b}_{\mathrm{Talker\ KV}} + \underbrace{2 L_E B H_{\mathrm{kv}}^{(E)} S_{\mathrm{win}} d_h^{(E)} b}_{\mathrm{Encoder\ window\ KV,\ }O(1)} \tag{6-23}$$

代入单路 $B = 1$、BF16 逐因子核算：Thinker（$48\mathrm{L}, H_{\mathrm{kv}}=4, d_h=128$）单 token 占 $2 \times 48 \times 4 \times 128 \times 2\ \mathrm{B} = 98{,}304\ \mathrm{B} = \mathbf{96\ \mathrm{KiB/tok}}$；按 $12.5\ \mathrm{Hz}$ 音频加 $3.5\ \mathrm{Hz}$ 文本合计 $16\ \mathrm{tok/s}$，每分钟 $960$ token 耗 $\mathbf{90.00\ \mathrm{MiB/min}}$。

Talker（$24\mathrm{L}, H_{\mathrm{kv}}=4, d_h=128$）层数减半，单 token 占 $48\ \mathrm{KiB/tok}$；双向对话中系统约占 **$50\%$ 发声占空比**，折合平均速率 $0.5 \times 16 = \mathbf{8\ \mathrm{tok/s}}$，每分钟 $480$ token 耗费 $\mathbf{22.50\ \mathrm{MiB/min}}$。

AuT 编码器（$32\mathrm{L}, H_{\mathrm{kv}}=16, d_h=80$）单帧占 $160\ \mathrm{KiB}$，但受 $8\ \mathrm{s}$ 滑窗锁死在 $100$ 帧，常驻 $16{,}000\ \mathrm{KiB} = 15.625\ \mathrm{MiB}$（下表四舍五入记 `15.62 MiB`）。`E06-12` 精确显存账本如下：

| 单路会话时长（$B = 1$） | Thinker 序列 / 显存 | Talker 序列 / 显存 | 编码器滑窗 / 显存 | 三子系统合计 | Thinker 占比 |
|---|---|---|---|---|---|
| **1 分钟（60 s）** | 960 / 90.00 MiB | 480 / 22.50 MiB | 100 / 15.62 MiB | **128.12 MiB** | 70.24% |
| **10 分钟（600 s）** | 9,600 / 900.00 MiB | 4,800 / 225.00 MiB | 100 / 15.62 MiB | **1,140.62 MiB（1.11 GiB）** | 78.90% |
| **60 分钟（3600 s）** | 57,600 / 5.2734 GiB | 28,800 / 1.3184 GiB | 100 / 15.62 MiB | **6.6071 GiB** | 79.82% |

**视频流爆发警示**：上表仅算纯语音！叠加 $2\ \mathrm{fps}$ 视频（每帧 64 视觉 token $\Rightarrow +128\ \mathrm{tok/s}$）后，Thinker 速率从 $16$ 跃升至 $144\ \mathrm{tok/s}$（精确 **$9\times$**），10 分钟 Thinker 缓存膨胀至 $9 \times 900 = 8{,}100\ \mathrm{MiB}$。

再加 Talker $225\ \mathrm{MiB}$ 与编码器 $15.625\ \mathrm{MiB}$，单路 10 分钟音视频合计 $8{,}340.625\ \mathrm{MiB} \approx \mathbf{8.15\ \mathrm{GiB}}$（8 路并发即冲穿 24 GiB 单卡红线）。这正是 §6.4.3 引入 **3:1 Gated DeltaNet 混合线性注意力**的工程动因（并发对比见 §6.4.3 图 152 与图 22）。

<a name="sec-6-3-4"></a>

### 6.3.4 失效边界

> **本节失效边界**：解耦 Thinker–Talker 存在**声学反馈盲区**——若 Thinker 历史不回写 Talker 被打断时的实际截断位置，用户插话时大脑会不知道自己刚刚“说到哪一字”；此外，固定 `40 ms` 挂钟无法分辨亚帧级爆破音瞬态。

---

<a name="sec-6-4"></a>

## 6.4 开源全模态旗舰深度剖析：Qwen2.5/3/3.5/3.8-Omni、MiMo-Audio 与 Gemma 4

2025 年下半年起，开源全模态主干从稠密（Dense）全面转向**稀疏混合专家（Sparse MoE）**与**混合线性注意力**——因为全模态既要装下百亿至千亿级多语视听知识，又要守住百毫秒流式带宽，唯有把“总知识容量”与“单步计算量”彻底解耦。

> **前置微桥接：稀疏 Top-$k$ MoE 与 Gated DeltaNet 直觉**。**稀疏 MoE** 用 $E$ 个小型前馈专家替换单块巨型 FFN，轻量路由器每次仅唤醒得分最高的 $k$ 个专家，并用均衡损失防挤爆单一专家；**Gated DeltaNet** 把历史键值压进固定矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，靠衰减门 $\alpha_t$ 遗忘旧背景、靠擦写步长 $\beta_t$ 覆写旧键，与全 Softmax GQA 按 `3:1` 混排即可直省约 75% 长音频 KV 显存。

<a name="sec-6-4-1"></a>

### 6.4.1 稀疏 Top-$k$ MoE 路由器：数学机制、负载均衡与活跃参数算术

#### 1. 2-token、4-expert、Top-2 微手算与 SwiGLU 三矩阵直觉

设某层有 $E = 4$ 个专家、激活 Top-2。当某个 token 的路由打分经 Softmax 输出概率 $\mathbf{p} = [0.50, 0.30, 0.15, 0.05]$：

- **挑 Top-2**：选中 0 号（$0.50$）与 1 号（$0.30$）专家，2、3 号休眠零算力；
- **局部重归一**：新权重为 $\tilde{g}_0 = \frac{0.50}{0.50 + 0.30} = 0.625$、$\tilde{g}_1 = \frac{0.30}{0.80} = 0.375$（和严格为 $1.0$）；
- **加权输出**：$\mathbf{y} = 0.625\,\mathrm{FFN}_0(\mathbf{x}) + 0.375\,\mathrm{FFN}_1(\mathbf{x})$。

现代 LLM 专家普遍采用 **SwiGLU** 结构 $\mathrm{FFN}(\mathbf{x}) = \mathbf{W}_{\mathrm{down}}\!\left(\mathrm{SiLU}(\mathbf{W}_{\mathrm{gate}}\mathbf{x}) \odot (\mathbf{W}_{\mathrm{up}}\mathbf{x})\right)$——因其包含门控、升维与降维**三个矩阵**，单个专家参数量为精确的 **$3 \times d \times d_{\mathrm{ff}}$**（在 `E06-14` 中为 $4.72\ \mathrm{M}$）。

在 `E06-13` 中，8 个 token 各选一名专家。若 8 名专家各接收一个 token，辅助损失为 $1$。若全部选中 0 号专家，记它在重归一化前的平均路由概率为 $P_0$，则 $\mathcal{L}_{\mathrm{aux}}=8P_0$。例如 $P_0=0.20$ 时损失为 $1.60$。只有当 $P_0\to1$ 时，损失才趋近 $8$。

#### 2. 精确路由公式与稀疏算力加速

给定 token 隐状态 $\mathbf{x}_i \in \mathbb{R}^d$，路由概率 $\mathbf{p}_i = \operatorname{softmax}(\mathbf{W}_r \mathbf{x}_i)$，选中前 $k$ 大集合 $\mathcal{S}_k(\mathbf{x}_i)$ 并重归一求和：

$$\tilde{g}_{i,e} = \frac{p_{i,e}}{\sum_{j \in \mathcal{S}_k(\mathbf{x}_i)} p_{i,j}} \quad (e \in \mathcal{S}_k(\mathbf{x}_i)), \qquad \mathbf{y}_i = \sum_{e \in \mathcal{S}_k(\mathbf{x}_i)} \tilde{g}_{i,e}\,\mathrm{FFN}_e(\mathbf{x}_i) \tag{6-24}$$

在批次 $N$ 个 token 上统计离散派发占比 $f_e$ 与平均概率 $P_e$，构造 Switch/GShard 均衡辅助损失：

$$\begin{aligned}
f_e &= \frac{1}{k N}\sum_{i=1}^{N}\mathbb{I}\!\left[e \in \mathcal{S}_k(\mathbf{x}_i)\right], \qquad
P_e = \frac{1}{N}\sum_{i=1}^{N} p_{i,e}, \qquad
\sum_{e=1}^{E} f_e = \sum_{e=1}^{E} P_e = 1, \\
\mathcal{L}_{\mathrm{aux}} &= E \sum_{e=1}^{E} f_e P_e
\end{aligned} \tag{6-25}$$

均匀派发时损失为 1，可作为比较基准。每个 token 最多选中同一专家一次，故 $f_e\le 1/k$，代入可得 $\mathcal{L}_{\mathrm{aux}}\le(E/k)\sum_eP_e=E/k$。当 $k=1$ 且全部概率集中到一个专家时，损失趋于 $E$。

由内积展开，$\mathbf f^\top\mathbf P=\|\mathbf f\|_2^2$ 当且仅当 $\mathbf f^\top(\mathbf P-\mathbf f)=0$。此时柯西–施瓦茨不等式给出 $E\|\mathbf f\|_2^2\ge(\sum_e f_e)^2=1$。两向量相等是充分条件。一般情况下，某位专家可以多次以微弱优势胜出，平均概率却偏低，E06-13 给出了损失小于 1 的反例。

固定派发集合，记路由打分为 $z_{i,j}$。把 $\partial p_{i,e}/\partial z_{i,j}=p_{i,e}(\mathbb I[e=j]-p_{i,j})$ 代入式 (6-25)，得到 $\partial\mathcal L_{\mathrm{aux}}/\partial z_{i,j}=(E/N)p_{i,j}(f_j-\sum_e f_e p_{i,e})$。遇到并列打分，选中集合可能改变。无共享专家时，FFN 每 token 活跃占比与理想计算加速比为

$$\rho_{\mathrm{FFN}} = \frac{k}{E}, \qquad \mathrm{Speedup}_{\mathrm{FFN}} = \frac{E}{k} \tag{6-26}$$

代入 **Qwen3-Omni Thinker** 结构（48 层、$d=2048$、$E=128$、Top-8、$d_{\mathrm{ff}}=768$，`E06-14`）：算得总参 **$30.53\ \mathrm{B}$**、活跃参 **$3.35\ \mathrm{B}$**（FFN 稀疏比 $1/16$），与官方公布值高度吻合。

自回归解码单 token 线性投影算力约为 **$2 N_{\mathrm{active}}$ FLOPs**，故延迟锚定活跃参数而非总参数。同时按 **Amdahl 定律**，注意力、路由器与非绑定词表约 $1.54\ \mathrm{B}$ 参数保持稠密，整机活跃占比为 $3.35 / 30.53 \approx \mathbf{10.97\%}$（总算力缩减约 $9.1\times$），明显低于纯 FFN 的 $16\times$ 上限。

<a name="sec-6-4-2"></a>

### 6.4.2 Qwen2.5-Omni 与 Qwen3-Omni：解开三大工程死结的两代跃迁

从 **Qwen2.5-Omni**（`2503.20215`，7B 稠密 Apache-2.0，注意其 3B 为非商用许可）升级到 **Qwen3-Omni**（`2509.17765`，全系 Apache-2.0，冷启理论首包 **`234 ms`**），本质上是依次解开了三道实时全模态工程死结：

1. **死结 1（Whisper 30 s 补零与 ASR 偏科）$\to$ AuT 原生 12.5 Hz（~0.6B）**：放弃 Whisper，从零在 2,000 万小时混合音频上训出 AuT，以 $8\times$ Conv2D 直接输出 $12.5\ \mathrm{Hz}$。[报告 §2.2](https://arxiv.org/html/2509.17765v1#S2.SS2) 的 $1\text{–}8\ \mathrm{s}$ 指注意力窗口。报告另述的超过 40 分钟指可理解的音频时长。
2. **死结 2（稠密大参带宽瓶颈）$\to$ 全 MoE Thinker（30.5B-A3.3B）+ Talker（3B-A0.3B）+ 5L MTP**：总参拆解需留意——`30.5B` 仅指 Thinker，完整 `Instruct` 整包（含 Talker、AuT、ViT、MTP 与 Code2Wav）合计约 **`35.3B`**（BF16 权重占 `65.75 GiB`）。
3. **死结 3（滑窗 DiT 48 token 缓冲与 10 步 ODE）$\to$ Code2Wav 因果卷积（~200M）**：彻底砍掉 Qwen2.5-Omni 须攒满当前块加前瞻块的 22 层滑窗 DiT，改用两级零前瞻因果卷积一步直出 24 kHz 波形（因果声码器上采样链与流式延迟拆解的唯一权威推导见[第 3 章 §3.5.4](03_neural-codecs-tokenizers.md#sec-3-5-4)）：
   $$U_{\mathrm{total}} = (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 480 \times 4 = 1{,}920 \implies 12.5\ \mathrm{Hz} \times 1{,}920 = 24{,}000\ \mathrm{Hz} \tag{6-27}$$

| 维度 | Qwen2.5-Omni (`2503.20215`) | Qwen3-Omni (`2509.17765`) | Qwen3.5-Omni (`2604.15804`) | Qwen3.8-Omni-Flash (`2609.25611`) |
|---|---|---|---|---|
| **权重开放性** | 7B Apache-2.0 / 3B NC | 开源（Apache-2.0） | 闭源 API（公开报告） | 闭源 API（开源 Harness） |
| **参数规模** | 7B 稠密（整包 ~11B） | 30.5B-A3.3B（整包 ~35.3B） | 混合 MoE，整包未列 | 继承 Qwen3.8-Next 骨干，整包未列 |
| **音视前端** | Whisper(25Hz) + Qwen-ViT | AuT(12.5Hz) + **Qwen3-VL 视觉编码器（约 543M）** | 4×Conv2D **6.25 Hz(160ms)** | 原生多通道空间音视频 |
| **主干与时钟** | 全 GQA · 40ms `[16,24,24]` | MoE · **80ms 交错 `[24,20,20]`** | 混合注意力 · 160 ms | Gated DeltaNet + 稀疏注意力 |
| **桥接与声码** | 隐态+文本 $\to$ DiT+BigVGAN | **仅离散词+多模态** $\to$ **Code2Wav** | 单流异步 **ARIA** | 低延迟流式 + 智能体规划 |
| **后训练 RL** | SFT / RLHF | **GSPO 序列级 RL**（第 12～13 章） | GSPO 家族 RL | 多模态智能体推理 RL |

<a name="sec-6-4-3"></a>

### 6.4.3 `[★★ 进阶选读]` Qwen3.5-Omni 与 Qwen3.8-Omni-Flash：3:1 Gated DeltaNet 混合注意力与 ARIA

> **先分清输入长度与缓存预算。** [Qwen3.5-Omni](https://arxiv.org/html/2604.15804v1#S2) 报告给出 256K 上下文和超过 10 小时的音频理解能力。按 6.25 Hz 估算，10 小时音频就有 225,000 个时间位置，还需为时间戳、视频和文字留空间。[Qwen3.8-Omni-Flash](https://arxiv.org/html/2609.25611v1#S2.SS1) 预训练窗口为 256K，后训练后扩展至 1M。下文 3:1 层数比用于计算示例，两版模型的实际显存须按各自配置计算。

#### 1. 一行结合律魔术与 Gated DeltaNet 原地覆写

**普通注意力怎么突然变成 $O(1)$ 固定矩阵的？** 去掉 Softmax 指数后，用矩阵乘法**结合律**把计算顺序一换：

$$\mathbf{o}_t = \sum_{\tau \le t} \mathbf{v}_\tau (\mathbf{k}_\tau^\top \mathbf{q}_t) = \left(\sum_{\tau \le t} \mathbf{v}_\tau \mathbf{k}_\tau^\top\right)\mathbf{q}_t = \mathbf{S}_t \mathbf{q}_t \tag{6-27a}$$

按式 (6-27a) 的结合律重排，先算 $\mathbf{k}^\top \mathbf{q}$ 要存下全部历史 KV（显存 $O(S)$ 爆炸）；改攒累加矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，显存立刻锁死在恒定 $O(d^2)$！

朴素加性状态 $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t\mathbf{k}_t^\top$ 在同一键上反复写入时会叠加新旧值。**Gated DeltaNet**（`2412.06464`）先用 $\alpha_t$ 衰减整个状态，再用 $\beta_t$ 调节当前键上的擦写量。下面在 $[0,1]$ 上考察两个门，端点也纳入算例。推理时每个头的状态占用 $O(d_k d_v)$ 存储空间。

$$\mathbf{S}_t = \mathbf{S}_{t-1}\!\Big(\alpha_t\big(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\big)\Big) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t \tag{6-28}$$

展开乘积得到全局衰减、沿键方向擦除和写入新值三项。若 $\mathbf{k}_t^\top\mathbf{k}_\perp=0$，后两项右乘 $\mathbf{k}_\perp$ 均为零。因此 $\mathbf{S}_t\mathbf{k}_\perp=\alpha_t\mathbf{S}_{t-1}\mathbf{k}_\perp$，正交方向的旧值仍受全局衰减影响。再沿当前键回读：

$$\begin{aligned}
\mathbf{S}_t
&= \underbrace{\alpha_t \mathbf{S}_{t-1}}_{\mathrm{global\ decay}} - \underbrace{\alpha_t \beta_t (\mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top}_{\mathrm{erase\ old\ value\ along\ }\mathbf{k}_t} + \underbrace{\beta_t \mathbf{v}_t \mathbf{k}_t^\top}_{\mathrm{write\ new\ value}}, \\
\mathbf{S}_t \mathbf{k}_t
&= \alpha_t (\mathbf{S}_{t-1}\mathbf{k}_t)\!\left(1 - \beta_t \|\mathbf{k}_t\|_2^2\right) + \beta_t \|\mathbf{k}_t\|_2^2\,\mathbf{v}_t
\;\xrightarrow{\|\mathbf{k}_t\|_2=1,\; \alpha_t=\beta_t=1}\; \mathbf{v}_t
\end{aligned} \tag{6-29}$$

对单位键，旧值系数为 $\alpha_t(1-\beta_t)$。例如 `E06-16` 第一问取 $\alpha_t=0.9$、$\beta_t=0.7$，旧值系数为 $0.27$，新值系数为 $0.7$。第二问取 $\alpha_t=\beta_t=1$，旧值在这里完全消去，回读误差从加性更新的 `3.7749` 降至 $1.1\times10^{-16}$。

**二维 $2\times 2$ 秩 1“定向黑板擦”手算算例（衔接图 152 右卡 (b)）**：把 $\mathbf{S}_{t-1} \in \mathbb{R}^{2\times 2}$ 看成一块只有两列的黑板——单位键 $\mathbf{e}_1 = [1, 0]^\top$ 管第 1 列，正交单位键 $\mathbf{e}_2 = [0, 1]^\top$ 管第 2 列。设第 $t-1$ 步槽 1 存旧值 $\mathbf{v}_1^{\mathrm{old}} = [2.0, 4.0]^\top$（“出发城市 = 北京”），槽 2 存 $\mathbf{v}_2^{\mathrm{old}} = [-1.0, 3.0]^\top$（“日期 = 明天”），即 $\mathbf{S}_{t-1} = \mathbf{v}_1^{\mathrm{old}}\mathbf{e}_1^\top + \mathbf{v}_2^{\mathrm{old}}\mathbf{e}_2^\top$ 的两列分别为 $[2.0, 4.0]^\top$ 与 $[-1.0, 3.0]^\top$。

现在用户只把槽 1（$\mathbf{k}_t = \mathbf{e}_1 = [1, 0]^\top$）改写为新值 $\mathbf{v}_t = [5.0, -2.0]^\top$（“出发城市改为上海”）。投影矩阵 $\mathbf{I} - \beta_t \mathbf{k}_t\mathbf{k}_t^\top = \operatorname{diag}(1-\beta_t, 1)$ 只作用在第 1 列上，而把第 2 列原样乘以 $1$（下表第 3 行取折中门控 $\alpha_t=0.9, \beta_t=0.5$，与 4 维 `E06-16` 互为热身对照）：

| 更新机制 | 门控参数 | 槽 1 回读 $\mathbf{S}_t\mathbf{e}_1$ | 正交槽 2 回读 $\mathbf{S}_t\mathbf{e}_2$ | 物理含义与代价 |
|---|---|---|---|---|
| **朴素加性线性注意力** | 无擦除项（$\mathbf{S}_{t-1}+\mathbf{v}_t\mathbf{k}_t^\top$） | $[7.0, 2.0]^\top$ | $[-1.0, 3.0]^\top$ | 新旧值硬叠加串音（“北京+上海”混成乱码） |
| **Gated DeltaNet 满幅覆写** | $\alpha_t=1.0, \beta_t=1.0$ | $[5.0, -2.0]^\top$ | $[-1.0, 3.0]^\top$ | 右乘 $\operatorname{diag}(0,1)$ 先清零第 1 列再写入，旧值零残留，槽 2 毫发无损 |
| **门控折中衰减覆写** | $\alpha_t=0.9, \beta_t=0.5$ | $[3.4, 0.8]^\top$ | $[-0.9, 2.7]^\top$ | 旧值系数 $\alpha_t(1-\beta_t)=0.45$，槽 1 为 $0.45[2,4]^\top+0.5[5,-2]^\top$，槽 2 按全局衰减至 $0.9[-1,3]^\top$ |
| **非正交键容量边界** | $\alpha_t=1.0, \beta_t=1.0$，测 $\mathbf{k}'=[0.6,0.8]^\top$ | — | — | 原值 $0.6[2,4]^\top+0.8[-1,3]^\top=[0.4,4.8]^\top$ 变为 $[2.2,1.2]^\top$，波及误差 $\Delta=[1.8,-3.6]^\top$ |

第 4 行揭示了纯线性注意力的几何天花板：$d_k$ 维空间最多只能容纳 $d_k$ 个两两正交的单位键。一旦长对话写入超过 $d_k$ 个话题，新键 $\mathbf{k}_t$ 与历史近邻键 $\mathbf{k}'$ 的内积 $\cos\phi = \mathbf{k}_t^\top\mathbf{k}' \neq 0$，黑板擦在抹掉 $\mathbf{k}_t$ 方向的同时必然连带刮花 $\mathbf{k}'$。这正是 Qwen3.5-Omni 每 4 层必须保留 1 层全 Softmax GQA（见下文式 (6-30) 与图 152 左卡）负责大海捞针精确检索的几何根源。

将每 4 层排为 **3 层 Gated DeltaNet + 1 层全 Softmax GQA**（兼顾恒定显存与精确跨段检索），总状态显存写为：

$$M_{\mathrm{KV}}^{\mathrm{hyb}}(S) = \frac{1}{4} \cdot 2 L B H_{\mathrm{kv}} S d_h b + \frac{3}{4} \cdot L B H_{\mathrm{lin}} d_v d_k b_{\mathrm{state}} \tag{6-30}$$

在 `E06-16` 的 256k 上下文测试中，48 层全 GQA 占 `24.00 GiB`，3:1 混合连同 36 层固定 FP32 状态（仅约 `36 MiB`）总共仅占 **`6.0352 GiB`**，直省 **`74.85%`**！

单层显存**盈亏平衡点**：每层 BF16 GQA 耗 $2 \times 4 \times 128 \times 2\ \mathrm{B} = \mathbf{2\ \mathrm{KiB/tok}}$，而每层 FP32 DeltaNet 固定占 $16 \times 128^2 \times 4\ \mathrm{B} = \mathbf{1.00\ \mathrm{MiB}}$。令两者相等得 $S^* = 1.00\ \mathrm{MiB} / (2\ \mathrm{KiB/tok}) = \mathbf{512\ \mathrm{tokens}}$（约 $32\ \mathrm{s}$）：短句略逊 GQA，超过后优势逼近 $75\%$。

![图152 3:1 Gated DeltaNet 与全注意力混合骨干拓扑及定长状态覆写递推机理](../figures/fig152_concept_hybrid_deltanet_kv_budget.png)

**三步读懂图 152**：

1. **先看左图 (a) 的“3 绿 + 1 蓝”重复块**：第 1～3 层 Gated DeltaNet 用固定矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 把历史压成恒定 $O(1)$ 状态；第 4 层保留标准全注意力 GQA，定期做全局精确跨段回忆，弥补纯线性注意力的键值碰撞短板。
2. **再看右图 (b) 的定长状态原地覆写递推（式 `4-28`～`4-29`）**：上半卡展示 $\mathbf{S}_{t-1} \in \mathbb{R}^{d_v \times d_k}$ 先经 $\alpha_t$ 遗忘衰减，再按 $\beta_t(\mathbf{v}_t - \alpha_t\mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ 仅纠偏旧记忆残差并原地覆写为同尺寸 $\mathbf{S}_t$；下半卡对照全注意力每步追加 $(k_t, v_t)$ 列的 $O(T)$ 线性膨胀，60 分钟长音频的定量显存对比详见下文图 22。
3. **由状态预算估算并发**。单路状态开销接近原来的四分之一，可容纳的路数还须向下取整。回到 `E06-16` 的 48 层算例，若有 `24 GiB` 专供状态，全 GQA 能容纳 $1$ 路，混合方案能容纳 $\lfloor24/6.0352\rfloor=3$ 路。实际并发还受模型权重、激活、算力和调度限制。

再将视野拉升到真实生产集群的 **$C = 8$ 路并发全模态长对话**，对照全注意力、滑动窗口与 3:1 混合方案的显存生死线：

![图22 8 路并发长对话下 MHA、双路全注意力 GQA、Moshi 4 分钟滑窗与 3:1 混合线性注意力的显存增长及 30 分钟构成分解](../figures/fig22_ch04_dual_kv_memory.png)

**三步读懂图 22**（$C = 8$ 路并发、BF16）：

1. **盯紧左图 (a) 的水平红虚线（单卡 `24 GiB` VRAM 红线）**：砖红点线（无滑动窗 MHA）开局几分钟就爆显存；蓝实线（双路 Thinker+Talker 全 GQA）在约 **24 分钟**冲穿 24 GiB；唯有绿色虚线（`3:1 DeltaNet+GQA`）跑满 **60 分钟**仍稳稳落在 `15 GiB` 以下！
2. **理解金色点划线（Moshi 3000 帧滑动窗）**：4 分钟后显存恒定封顶在 `11.72 GiB`，代价是 4 分钟之前的历史记忆会被彻底丢弃，而 3:1 混合保留了全段长程状态。
3. **细读右图 (b) 的 30 分钟显存构成拆解**：双路全注意力合计高达 **`29.33 GiB`**（蓝柱 Thinker + 黄斜纹 Talker）；切换至 3:1 混合后总计锐减至 **`7.54 GiB`**（含顶部几乎薄成一条线的绿色 DeltaNet $O(1)$ 状态矩阵），直接反超需要丢弃历史的 Moshi 滑窗（`11.72 GiB`）。

#### 2. ARIA 自适应速率交错对齐与 7 步 逐拍手算

固定 `1:2` 交错时，数字密集段可能提前耗尽语音帧，慢语速段则会在句末积压。[Qwen3.5-Omni 的 ARIA](https://arxiv.org/html/2604.15804v1#S2.SS4) 要求每个前缀的累计语音与文本 token 数之比不超过该样本的总比。下例已知两个总数，在至少发出一个文本 token 后检查能否再发一个语音 token。在线生成若尚不知终长，还需说明如何估计总比。

$$\frac{N_{\mathrm{sp}}(\mathrm{prefix}) + 1}{N_{\mathrm{txt}}(\mathrm{prefix})} \le \frac{N_{\mathrm{sp}}^{\mathrm{total}}}{N_{\mathrm{txt}}^{\mathrm{total}}} = R_{\mathrm{global}} \tag{6-31}$$

**7 步手算**。一句话含 $3$ 个文本 token（`T1, T2, T3`）与 $4$ 帧语音（`A1..A4`），全局比 $R_{\mathrm{global}}=4/3$。先发 `T1`，随后用整数判断 $3(N_{\mathrm{sp}}+1)\le 4N_{\mathrm{txt}}$。成立就发语音，否则发文本。若将阈值截成 $1.333$，就会误拒最后一帧。

- 发 `T1` 后依次比较。`3 ≤ 4` 发 `A1`，`6 > 4` 发 `T2`，`6 ≤ 8` 发 `A2`，`9 > 8` 发 `T3`，`9 ≤ 12` 发 `A3`，最后 `12 ≤ 12` 取等，发 `A4`。完整序列为 **`T1 → A1 → T2 → A2 → T3 → A3 → A4`**。在 `E06-17` 的两组算例中，数字流最大超调为 `0.0`，慢速抒情流的尾帧从 `47` 帧降至 `5` 帧。

同一句话从左侧或右侧传来，文字可以完全一样。[Qwen3.8-Omni-Flash 的双音频编码器](https://arxiv.org/html/2609.25611v1#S2.SS1) 用通用 AuT 提取 6.25 Hz 的声音内容，另用 Spatial AuT 读取一阶全景声（FOA）各通道短时傅里叶谱的实部和虚部，保留通道间的幅度和相位关系。若先混成单声道，两路输入就无法提供同样的方向证据。可用[第 18 章的混缩实验](18_spatial-array-enhancement-bridge.md#e18-08)检验。

<a name="sec-6-4-4"></a>

### 6.4.4 `[★★ 进阶选读]` MiMo-Audio：20-RVQ、4 倍块编码与涌现式音频 ICL

小米 **MiMo-Audio**（`arXiv:2512.23808`，Apache-2.0）走了一条迥异路线：**先把音频速率压到和文本同一量级，再靠超 1 亿小时无监督预训练逼出涌现式音频上下文学习（ICL）**。

先分清两个易混数字：`MiMo-Audio-Tokenizer`（1.2B 纯 Transformer，$25\ \mathrm{Hz}$）训练期采用 20 层非对称 RVQ `[1024, 1024, 128×18]`，而 **`MiMo-Audio-7B` 仅接入前 8 层**（$25 \times 8 = 200\ \mathrm{tok/s}$）。

**1 秒张量压平追踪**：$200\ \mathrm{tok/s}$ 仍是文本语速的 50 倍。MiMo-Audio 经 **6 层 Patch Encoder（$P = 4$）** 把连续 4 帧（共 $4 \times 8 = 32$ 个码元）打包成 1 个块向量：1 秒 `200` 码元 $\to$ **`6.25` 个块（$160\ \mathrm{ms}$/块）**，恰好对齐文本 BPE 密度（$3\sim 6\ \mathrm{tok/s}$），二次注意力相对全展平直降 $(PQ)^2 = \mathbf{1{,}024\times}$（`E06-05`），后端由 16 层 Patch Decoder 展开还原：

$$\begin{aligned}
\mathbf{u}_m &= \mathbf{W}_{\mathrm{up}}\,\operatorname{Pool}\!\left(\mathrm{PatchEnc}_{6\mathrm{L}}\!\left(\{\mathbf{E}_q(c_{4m+p,\,q})\}_{p=0..3,\,q=1..8}\right)\right) \in \mathbb{R}^{d_{\mathrm{llm}}}, \\
P\!\left(\mathbf{C}_m \;\middle|\; \mathbf{h}_m\right) &= \prod_{p=0}^{3}\prod_{q=1}^{8} P_{\mathrm{PatchDec}}\!\left(c_{4m+p,\,q} \;\middle|\; \mathbf{h}_m,\, \mathbf{C}_{m,\mathrm{causal}}\right)
\end{aligned} \tag{6-32}$$

<a name="sec-6-4-5"></a>

### 6.4.5 多元开源全模态生态与“为何 Llama 4 开源权重不含原生音频”

按**端侧紧凑、云端稀疏 MoE 与纯视觉对照**三条路线，下表精简梳理 2025～2026 年多元开源生态：

| 模型家族（路线） | 许可 | 总参 / 活跃参 | 核心架构特色 | 输出模态 |
|---|---|---|---|---|
| **Gemma 4**（端侧） | Apache-2.0 | `E2B/E4B/12B` 三模态含音频 | 弹性架构（12B 免编码器，音频 $\le 30\ \mathrm{s}$）；`26B-A4B/31B` 无音频 | 文本（可调思考） |
| **Phi-4-Multimodal**（端侧） | MIT | 约 5.6B（128K） | 冻结主干 + 多模态 LoRA + 12.5 Hz 编码器 | 文本 |
| **LFM2 / 2.5 / 3-Audio**（端侧） | LFM Open（限营收） | 1.5B / 2B | 混合门控短卷积 + GQA 交错；自研 Codec | 文本 + 语音 |
| **Fun-Audio-Chat**（中大型） | Apache-2.0 | 8B / 30B-A3B | 双分辨语音表征 + 多模态混训 | 文本 + 流式语音 |
| **MiDashengLM**（理解） | Apache-2.0 | 7B | Dasheng 通用音频编码器，全数据可复现 | 文本（理解推理） |
| **Baichuan-Omni-1.5**（中大型） | Apache + DAU 门槛 | 11B 级 | 12.5 Hz 8 层 RVQ 统一音视文 | 文本 + 语音 |
| **Ming-Flash-Omni 2.0**（云 MoE） | MIT / CC BY | 100B / 6.1B 活跃 | 跨模态双平衡稀疏 MoE，统一音图生成 | 文 + 音/乐 + 图 |
| **LongCat-Flash-Omni**（云 MoE） | MIT | 560B / 27B 活跃 | 跳过通信延迟的捷径 MoE + 零算力专家 | 文本 + 流式语音 |
| **Llama 4**（纯视觉对照） | Llama 4 Community | 109B / 400B-A17B | 早融合图文 MoE，**不含原生音频权重** | 文本 + 代码 |

![图23 稠密与稀疏 MoE 全模态旗舰的总参/激活参柱图及静态显存对激活参权衡散点图](../figures/fig23_ch04_moe_active_params.png)

**三步读懂图 23**（务必看清右图横纵轴含义！）：

1. **先看左图 (a) 对数总参 vs 激活参**：下部四款稠密模型（Moshi 7.7B 到 Qwen2.5-Omni 11B）灰蓝条等长（100% 激活）；上部四款稀疏 MoE 仅激活 **`5%～15%`**（如 `LongCat` 560B 激活 27B，`Qwen3` Thinker 30.5B 激活 3.3B）。
2. **再看右图 (b) 的横纵轴与右下甜点**：**横轴是 BF16 权重静态显存（正比于总参数量）**，**纵轴是单步解码激活参数量（决定推理延迟）**！稠密红圆全被锁死在红虚线斜对角上；稀疏 MoE 绿菱形则集体跃入 **`↘ 右下角（大容量 + 低解码延迟）`**！
3. **核对完整权重的占用与批次饱和效应**。图 23(b) 只计 Thinker 的 305 亿参数，BF16 约占 57 GiB。完整模型约 353 亿参数，裸权重为 $35.3\times10^9\times2=70.6\times10^9$ 字节，约 65.75 GiB。80 GiB 卡给 KV 缓存、激活和运行时留下约 14.25 GiB。假设额外峰值合计 10 GiB 则能容纳，16 GiB 就会超限，实际开销须按目标并发实测。

此外，图 23(b) 的“低解码带宽”甜点集中于**低并发交互场景**。按均匀路由估算，批量 $B$ 内至少被唤醒一次的专家期望占比服从并集概率 $1 - (1 - k/E)^B$：在 $E = 128, k = 8$ 下，该比例从 $B = 1$ 时的 **`6.25%`**（$8$ 名专家）迅速攀升至 $B = 16$ 时的 **`64.4%`**（约 $82$ 名），再到 $B = 64$ 时的 **`98.4%`**（约 $126$ 名）——高并发大批次推理几乎仍须流式读取全部专家权重，收益主要体现为单 token 计算量下降。

至于 **Meta Llama 4** 与 **Chameleon / Emu3** 等视觉统一模型为何未含原生音频，是因为把静态 2D 视觉架构直接迁入实时语音受制于三项结构差异：① **严格 1D 因果时钟**（语音按 40–80 ms 滴答推进而非全图双向可读）；② **语义与连续韵律缠绕**；③ **边听边说全双工博弈**（第 9 章）。

<a name="sec-6-4-6"></a>

### 6.4.6 失效边界

> **本节失效边界**：即使每步只激活少量专家，单卡全量 BF16 驻留仍须容纳完整模型权重，且须按目标并发实测 KV 与运行时峰值显存。路由抖动还可能放大 token 级训练方差，详见第 13 章。此外，MiMo-Audio 的块编码在 $25\ \mathrm{Hz}$ 下收集 $4$ 帧即产生 $160\ \mathrm{ms}$ 缓冲，无法满足低于 $100\ \mathrm{ms}$ 的交互预算。

---

<a name="sec-6-5"></a>

## 6.5 闭源商业全模态前沿（2026-12 快照）与架构选型边界

> **时效性隔离声明（2026-12 快照）**：商业 API 代号与定价每季度演进，本节先提炼超越厂商生命周期的**两条恒久架构规律**，再用精简快照归类代表体系（详细榜单与成本账本见第 10、15 章）。

<a name="sec-6-5-1"></a>

### 6.5.1 两大恒久架构规律与商业前沿精简快照（2026-12）

读 **GPT-4o**（`2410.21276`）和 **Gemini 1.5 / 2.5**（`2403.05530`、`2507.06261`）等系统的技术报告时，先把“何时开口”和“何时可以给出结论”分开。以下两个问题也适用于新一代语音助手。

1. **第一声和第一个可靠答案相隔多久？** [Sophon-Realtime v2](https://arxiv.org/html/2612.12517v1)（`2612.12517v1`，§2～3）用同一套 27B 权重判断轮次、推理和组织答句，另接 2B 语音模型。待播语音快用完时才写下一句，未算完的数字或判断暂缓说出。问“还要付多少钱”时，可分别记录助手开始解释和首次报出正确金额的时刻。论文还指出，人名可能在第一句就被提前说出。
2. **从“被动听完回答”迈向“主动视听触发”**：`Gemini 4 Live` 的 Proactive Video、`SeedRealtime` 的主动插话与开源 `MiniCPM-o 4.5` 的主动门控共同说明，全模态交互正向持续注视画面与环境声、自主决定何时开口演进（全双工五态机见第 9 章）。

下表按 2026 年 12 月的产品接口区分交互方式。[ChatGPT Voice 说明](https://help.openai.com/en/articles/20001274-chatgpt-voice) 记载，12 月 11 日起旧版 Advanced 和 Standard 选项退出，默认使用 GPT-Live，具体版本随套餐而变。应用内的默认设置不能用来推断开发者所接的 API 型号。

| 商业体系 / 旗舰（2026-12） | 核心范型 | 模态与上下文 | 关键架构与公开口径 |
|---|---|---|---|
| **OpenAI** | [GPT-Realtime-2.1](https://developers.openai.com/api/docs/models/gpt-realtime-2.1) 与 [GPT-Live](https://developers.openai.com/api/docs/guides/live) | 前者支持语音到语音及工具调用 | 后者可边听边说，将任务委派给独立后端。打断播报后需另行决定是否取消任务 |
| **Google [Gemini 4 Live](https://ai.google.dev/gemini-api/docs/models/gemini-4-live)** | 同一接口切换推理深度 | 音频、视频、图像、文本输入 | 默认快速模式支持阻塞与非阻塞调用。深度推理模式要求非阻塞工具并跟踪交互状态 |
| **Alibaba `Qwen3.5` / `3.8-Omni-Flash`** | 超长混合 MoE 智能体 | 空间音视频，256K–1M | [Qwen-Live-Harness](https://github.com/QwenLM/Qwen-Live-Harness) 负责上层编排 |
| **Amazon `Nova 2.5 Sonic`** | 事件驱动双向 S2S | 语音/文本，256K | 异步工具调用 + 数字/地址防幻觉 |
| **xAI `Grok Voice 3.0`** | 双向 WebSocket 智能体 | 20+ 语种语音+工具 | 内置打断与 `think-fast` 快速思考 |
| **Mistral `Voxtral 3` 栈** | 混合企业实时语音栈 | 50+ 语种流式 | Transcribe 3 + Mini TTS 3 + 语义 VAD |
| **ByteDance `SeedRealtime`** | 原生音视频全双工 | 音+视+文流式 | 边看边听边说，视觉同音消歧与主动发言 |
| **Apple `AFM`（`2507.13575`）** | 封闭端云协同 | 端侧 + 私有云 | 无公开音频权重；研究侧发 SpeLangy/SALAD |
| **Hume AI `EVI 2/3`（已停服）** | 历史共情先驱 | 2026-11 永久停服 | 仅作历史架构与供应商锁定警示对照 |

读下方双榜单散点图前，先明确四个核心全模态评测基准分别考什么（完整定义见第 15 章）：

- **`MMAU`**（大规模通用音频理解与推理准确率）：测语音、音乐与环境声的深层听觉推理；
- **`VoiceBench`**（口语交互综合得分，0～100）：测口语指令遵循、抗噪与对话鲁棒性；
- **`WorldSense`**（真实世界视听联合问答准确率）：测画面与声音融合推理能力；
- **`Daily-Omni`**（音视频精细时序对齐准确率）：专测“听到的声音与看到的事件是否精准同拍”。

![图24 2026-12 开源与闭源全模态旗舰在音频理解交互及音视频同步基准上的双面板前沿格局](../figures/fig24_ch04_omni_model_landscape.png)

**三步读懂图 24**（两幅图均遵循 **`↗ 右上更优`**）：

1. **看左图 (a) `MMAU × VoiceBench`（音频理解与口语交互）**：闭源 `Qwen3.5-Omni-Plus` 居右上前沿，`Gemini 3.1 Pro` 与 `Qwen3.5-Omni-Flash` 紧随其后；开源权重 **`Qwen3-Omni-30B-Think`** 在 `VoiceBench` 达 `88.8` 逼近闭源 **`Gemini 2.5 Pro`**（`89.6`），而在 `MMAU` 直觉听觉题上呈现 `Instruct`（`77.5%`）→ `Think`（`75.4%`）的过度思考权衡（注：`77.6% / 89.5` 属闭源 `Qwen3-Omni-Flash`）。
2. **看右图 (b) `WorldSense × Daily-Omni`（音视频同步对齐）**：右上角前沿虚线连接 `Qwen3.5-Omni-Plus` 与 `Gemini 3.1 Pro`；端侧 9B 开源模型 `MiniCPM-o 4.5` 在 Daily-Omni 时序对齐上突破 `80%` 表现亮眼，但整体而言开源权重在精细音视频同步上仍落后闭源顶配一大截。
3. **提炼选型结论**：若你的业务聚焦语音理解与口语对话，自托管开源权重（如 Qwen3-Omni / MiniCPM-o 4.5）已具极高性价比；若涉及复杂实时音视频时空推理，前沿闭源 API 仍保有一代领先优势。

<a name="sec-6-5-2"></a>

### 6.5.2 工程选型边界与多约束可行性判定

面对琳琅满目的方案，工程选型应先用**硬约束可行域判别式**过滤候选集（对应 `E06-18`）：

$$\mathcal{F}(\mathrm{req}) = \Big\{ m \in \mathcal{M} \;\Big|\; V(m) \le V_{\max} \;\wedge\; L_{\mathrm{TTFA}}(m) \le L_{\max} \;\wedge\; H_{\mathrm{aud}}(m) \ge H_{\min} \;\wedge\; \mathrm{Lic}(m) \models \mathcal{C}_{\mathrm{biz}} \Big\} \tag{6-33}$$

四项门槛依次审核显存上限 $V_{\max}$、首包延迟 $L_{\max}$、连续音频时长 $H_{\min}$ 与许可合规 $\mathcal{C}_{\mathrm{biz}}$（锁表见 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)）：

| 工程场景画像 | 核心硬约束 | 推荐路线与代表模型 | 选型陷阱提醒 |
|---|---|---|---|
| **端侧离线全模态** | 内存 $<12\ \mathrm{GiB}$、商用开源、语音输出 | **MiniCPM-o 4.5**（Apache-2.0, 9B） | 避开仅科研许可的 Qwen2.5-Omni-3B |
| **私有化低延迟客服** | 80 GiB 卡、TTFA $<250\ \mathrm{ms}$、开源商用 | **Qwen3-Omni-30B-A3B**（Apache-2.0） | BF16 裸权重约 65.75 GiB，KV 与运行时额外峰值待测。超过 14.25 GiB 再考虑 FP8 或分卡 |
| **超长会议/视频（>2h）** | 连续音频 $\ge 10\ \mathrm{h}$、256K–1M | **Qwen3.5 / 3.8-Omni API** 或剪枝 | Qwen3.5/3.8 仅闭源 API，无公开权重 |
| **端侧短句理解转文本** | 显存 $<8\ \mathrm{GiB}$、短音频 $\le 30\ \mathrm{s}$、仅文本 | **Gemma 4 E2B/E4B**、**Phi-4-MM** | Gemma 4 单段上限 30 s；26B/31B 与 Llama 4 无音频 |

<a name="sec-6-5-3"></a>

### 6.5.3 失效边界

> **本节失效边界**：闭源全模态 API 虽免去了多卡运维，但在数据不出域、多麦阵列定制前端（第 18 章）或需规避云厂商停服与涨价风险（如 2026 年 11 月 Hume AI 永久停服）的场景下，存在不可转移的供应链风险。

<a id="omni-mini-5"></a>

> **🔧 Omni-Mini 零 GPU 贯通站 5 / 9（Day 7 · 多流合脑：RVQ Delay Pattern 因果调度与 3D TMRoPE）**
> 承接 [站 2–4](05_tts-speech-generation.md#omni-mini-4)，配合浏览器 [Lab 02](../assets/readme/lab/lab02_delay_pattern_tmrope.html) 可视化多码本阶梯错位，用纯 NumPy 实现零同帧偷看的 `Delay Pattern` 编排与三维时间旋转位置编码（代码包 `ch04`）。
>
> - **一键核验参考解**：`python3 -m codes.chapters.ch04.chapter04_experiments --exercise E06-02`
> - **零泄露动手填空**：在 `codes/chapters/ch04/student/stubs.py` 中补全 `todo_e04_02_delay_grid_and_causality` 与 `todo_e04_10_tmrope_3d_rotate`，运行 `--mode student --check-student`。
> - **下一站衔接**：模型已具备双脑多流读写能力，前往 [第 9 章 · 站 6](09_full-duplex-dialogue.md#omni-mini-6) 赋予它边听边说的实时全双工轮次控制。

---

<a name="sec-6-6"></a>

## 6.6 失效边界与 18 道练习（E06-01 ～ E06-18）

<a name="sec-6-6-1"></a>

### 6.6.1 全章核心机制失效边界总表

在动手跑练习前，先用一张速查表收束本章五组核心机制的一句话可证伪失效边界：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代/补救手段 |
|---|---|---|---|
| **线性延迟模式 $\Delta_q=q-1$** | 离线或中等延迟多码本生成（$Q \le 4$） | 当 $Q \ge 16$ 且 $f_r=12.5\ \mathrm{Hz}$ 时首帧延迟 $\ge 1.28\ \mathrm{s}$，超过实时对话 $300\ \mathrm{ms}$ 阈值 | 改用深度子网络（RQ-Transformer / 5 层 MTP） |
| **统一词表单流交错** | 具备大规模文本回放与稳定归一化 | 音频帧率远超文本且无 QK-Norm/z-loss 时，配分函数竞争引发文本损失漂移与“语音税” | 分离并行输出头（Kimi-Audio）或 Thinker–Talker 解耦 |
| **Thinker–Talker 与 40 ms TMRoPE** | 半双工或配状态同步的实时音视频交互 | Thinker 不感知 Talker 实际打断截断位置会导致声学反馈盲区；$40\ \mathrm{ms}$ 刻度无法分辨亚帧瞬态 | 增加打断截断回写机制（第 9～10 章）或提高时钟精度 |
| **稀疏 Top-$k$ MoE 与 3:1 DeltaNet** | 高并发云端 Serving 或 256k+ 超长上下文 | 单卡部署仍须全量 BF16 权重驻留；$B \ge 64$ 批次专家读取趋近饱和；线性态在超容量碰撞时弱于全注意力；MiMo 块编码存在 $160\ \mathrm{ms}$ 缓冲底限 | 保留 1/4 全注意力层周期刷新 + 异构量化（第 14 章） |
| **固定比例交错（如 1:2）** | 语种与 token 密度高度均匀的朗读语料 | 遇数字/代码密集段产生语音抢跑超调，遇慢语速产生长尾堆积 | 切换为 ARIA 自适应单调前缀速率交错 |

<a name="sec-6-6-2"></a>

### 6.6.2 18 道零 GPU 练习（E06-01 ～ E06-18）

以下 18 道练习均配有纯 NumPy 零 GPU 确定性实现，入口位于 [`chapter04_experiments.py`](../codes/chapters/ch04/chapter04_experiments.py)，底层核函数拆分为 [`delay_pattern.py`](../codes/chapters/ch04/core/delay_pattern.py)、[`rope_tmrope.py`](../codes/chapters/ch04/core/rope_tmrope.py) 与 [`attention_kv_cache.py`](../codes/chapters/ch04/core/attention_kv_cache.py)。在仓库根目录运行以下命令即可一次性验证全部 18 组数值结果（耗时低于 $0.05\ \mathrm{s}$），并可同步听觉核验本章双 WAV 演示：

```bash
.venv/bin/python -m codes.chapters.ch04.chapter04_experiments
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --check
```

为避免首题上手过猛，先看一张 **4 阶渐进练习路线图**——建议按由浅入深顺序推进，也可搭配交互实验 [`Lab 2`](../assets/readme/lab/lab02_delay_pattern_tmrope.html) 边拖滑块边验算：

| 学习阶梯 | 推荐题号 | 核心训练目标 | 建议方式 |
|---|---|---|---|
| **第 1 阶：多流与延迟直觉热身** | [E06-01](#e06-01)、[E06-02](#e06-02)、[E06-05](#e06-05)、[E06-06](#e06-06) | 算清步数、$Q$ 帧首包延迟、块编码倍率与 `13:26` 起播缓冲 | 先纸笔手算，再用 Lab 2 核对 |
| **第 2 阶：核心概率与对齐手算** | [E06-03](#e06-03)、[E06-07](#e06-07)、[E06-08](#e06-08)、[E06-09](#e06-09) | 互信息下界、谐频零漂移、Softmax 配分竞争与连续桥接 | 纸笔手算 + 运行脚本比对 |
| **第 3 阶：深度子网与三维时钟** | [E06-04](#e06-04)、[E06-10](#e06-10)、[E06-11](#e06-11)、[E06-12](#e06-12) | RQ 链式分解、3D TMRoPE 保范与平移不变性、双系统 KV 账本 | 结合代码实验 + 图 21/103 对照 |
| **第 4 阶：前沿稀疏与选型挑战** | [E06-13](#e06-13)～[E06-18](#e06-18) | Top-$k$ MoE、Code2Wav、DeltaNet 擦写与混合显存、ARIA 与选型审计 | 系统级手算 + 工程约束排查 |

> **动手前 10 秒热身**：如果一段 $12.5\ \mathrm{Hz}$ 语音有 $Q=8$ 层码本，单帧时长是 $1000/12.5=80\ \mathrm{ms}$。把 8 层码本逐层错开 1 帧排成阶梯，第 1 帧全部凑齐时共过去了 $8$ 帧还是 $7$ 帧？带着这个直觉进入 `E06-01`！

<a id="e06-01"></a>

#### E06-01：四种多流自回归步数、注意力开销与首帧延迟对比

**题目** `[纯手算 + 核验]`：给定一段 $D = 8\ \mathrm{s}$、帧率 $f_r = 12.5\ \mathrm{Hz}$（$T_a = 100$ 帧）、$Q = 8$ 个码本的离散语音流。依据式 (6-3)、式 (6-5) 与式 (6-10)，分别计算展平、并行、MusicGen 线性延迟（$\Delta_q = q - 1$）与 RQ-Transformer（声学延迟 $\Delta_{\mathrm{ac}} = 1$）的：

1. 全局自回归步数 $S$；
2. 全局因果注意力对数，以及线性延迟相对展平的占比；
3. 第 1 帧全部 $Q$ 个码本完整就绪的理论延迟。

<details>
<summary>💡 提示</summary>

- **步数口诀**：先算单帧物理时长 $1/f_r = 80\ \mathrm{ms}$；展平是 $Q T_a$，并行与 RQ 主干都是 $T_a$，线性延迟为 $T_a + Q - 1$。
- **高频易错点 1**：含自关注对角线的因果注意力对数是 $S(S+1)/2$，而不是 $S^2/2$。
- **高频易错点 2**：线性延迟第 1 帧虽然最大偏移是 $\Delta_Q = Q - 1 = 7$，但第 1 帧本身还要占第 1 步，因此全部码本就绪共需 $(1 + \Delta_Q) = Q = 8$ 帧，而非 $7$ 帧。

</details>

<details>
<summary>🔑 关键一步</summary>

每帧时长为 $1/f_r = 80.0\ \mathrm{ms}$，逐项代入核对：

- **全局步数**：展平需 $S_{\mathrm{flat}} = Q T_a = 800$ 步；并行与 RQ-Transformer 全局主干均为 $S = T_a = 100$ 步；线性延迟为 $S_{\mathrm{delay}} = T_a + Q - 1 = 107$ 步。

</details>

<details>
<summary>✅ 最终答案</summary>

- **因果注意力对数**：展平为 $800 \times 801 / 2 = 320{,}400$ 对，线性延迟为 $107 \times 108 / 2 = 5{,}778$ 对，占比仅 $5{,}778 / 320{,}400 = 0.018034$（约 $1.80\%$，二次注意力缩减约 $55.45\times$）。
- **首帧完整就绪延迟**：展平与并行为 $80.0\ \mathrm{ms}$；线性延迟须待最末码本到达，达 $8 \times 80.0 = 640.0\ \mathrm{ms}$；RQ-Transformer 为 $(1 + \Delta_{\mathrm{ac}})/f_r = 160.0\ \mathrm{ms}$。
- 命令行结果中的 `worked_example` 对应题面，其余字段保留 300 帧、16 层的扩展例。

</details>

<a id="e06-02"></a>

#### E06-02：广义延迟偏移 $\Delta_q$ 的帧内因果验证与 Moshi 声学延迟对比

**题目** `[纯手算 + 核验]`：设 $Q = 8$、$f_r = 12.5\ \mathrm{Hz}$。

1. 依据式 (6-6) 的因果充要条件 $\Delta_{q'} < \Delta_q$，核验 MusicGen 线性延迟 $\Delta_q = q - 1$ 与 Moshi 声学延迟 $\boldsymbol{\Delta} = (0, \Delta_{\mathrm{ac}}, \dots, \Delta_{\mathrm{ac}})$ 各能通过时间步覆盖多少对帧内因果关系；
2. 计算 MusicGen 与 Moshi 在 $\Delta_{\mathrm{ac}} = 1$ 和 $\Delta_{\mathrm{ac}} = 2$ 下的完整帧就绪延迟；
3. 在 $T_a = 4, Q = 4$ 线性延迟玩具网格中，写出网格维度与第 4 步（Python 零基索引 $s = 3$；对应图 101 一基步骤 $s = 4$）各码本输出的帧号。

<details>
<summary>💡 提示</summary>

- **总有序对数**：$Q = 8$ 层码本共有 $\binom{8}{2} = 8 \times 7 / 2 = 28$ 对 $(q', q)$（$q' < q$）。对 Moshi 而言，所有声学层偏移相等，故时间步只覆盖语义层与 7 层声学层之间的依赖。
- **易错点（0-based vs 1-based）**：图 101 与 §6.1.2 为方便阅读采用一基步号 $s=1\dots 7$，第 4 步输出一基帧号 $(4, 3, 2, 1)$；Python 脚本采用零基索引 $s=0\dots 6$，第 4 步对应 $s = 3$，由 $t = s - \Delta_q$ 得零基帧号 $(3, 2, 1, 0)$，两者指向完全相同的第 1 帧就绪时刻！

</details>

<details>
<summary>🔑 关键一步</summary>

总帧内有序码本对数为 $\binom{8}{2} = 28$ 对：

- **帧内因果覆盖**：MusicGen 满足严格递增，覆盖全部 $28$ 对（严格因果成立）；Moshi 仅在语义码本与 $7$ 个声学码本之间满足 $0 < \Delta_{\mathrm{ac}}$，故时间步仅覆盖 $7$ 对，其余 $21$ 对声学内部依赖须由 Depth Transformer 在帧内展开。

</details>

<details>
<summary>✅ 最终答案</summary>

- **首帧完整延迟**：按 $(1 + \max_q \Delta_q)/f_r$ 计算，MusicGen 为 $8 \times 80 = 640.0\ \mathrm{ms}$，Moshi 在 $\Delta_{\mathrm{ac}} = 1$ 时为 $160.0\ \mathrm{ms}$、$\Delta_{\mathrm{ac}} = 2$ 时为 $240.0\ \mathrm{ms}$，每增 1 帧语义前置就多付 $80.0\ \mathrm{ms}$ 延迟。
- **玩具调度网格**：总步数 $S = 4 + 3 = 7$，网格形状为 $7 \times 4$；零基 $s = 3$ 步四路帧号为 $(3, 2, 1, 0)$（对应图 101 一基 $s = 4$ 步的 $(4, 3, 2, 1)$），恰好凑齐首帧全部码本。

</details>

<a id="e06-03"></a>

#### E06-03：并行条件独立假设的不可消除互信息下界

**题目** `[纯手算 + 核验]`：构造强耦合双码本联合分布：$P(0, 0) = P(1, 1) = 0.45$，$P(0, 1) = P(1, 0) = 0.05$。分别计算：

1. 联合熵 $H(c_1, c_2)$ 及精确耦合模型（展平/延迟/RQ）的最优困惑度；
2. 并行独立头 $P(c_1)P(c_2)$ 的最小交叉熵与困惑度；
3. 依据式 (6-4) 求出不可消除的 KL 散度下界（比特）及困惑度膨胀倍率。

<details>
<summary>💡 提示</summary>

- **先求边缘分布**：把联合表按行、按列求和，得 $P(c_1=0) = 0.45 + 0.05 = 0.5$，同理两边缘皆为均匀分布 $(0.5, 0.5)$。
- **易错点（nats 与 bits 单位换算）**：困惑度 $\mathrm{PPL} = \exp(H_{\mathrm{nats}})$ 必须用自然对数（nats）求指数；但问“比特数”时需把 KL 散度除以 $\ln 2 \approx 0.693147$。

</details>

<details>
<summary>🔑 关键一步</summary>

由对称性得边缘分布均为 $P(c_1) = P(c_2) = (0.5, 0.5)$，乘积分布四格均为 $0.25$：

- **精确耦合下界**：联合熵 $H(c_1, c_2) = -2(0.45\ln 0.45 + 0.05\ln 0.05) = 1.018230\ \mathrm{nats}$，对应精确困惑度 $\exp(1.018230) = 2.7683$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **并行独立下界**：最优并行交叉熵等于边缘熵之和 $H(c_1) + H(c_2) = 2\ln 2 = 1.386294\ \mathrm{nats}$，对应困惑度 $\exp(2\ln 2) = 4.0000$。
- **互信息惩罚**：不可消除 KL 散度精确等于互信息 $I(c_1; c_2) = 1.386294 - 1.018230 = 0.368064\ \mathrm{nats}$，除以 $\ln 2$ 得 $0.531004\ \mathrm{bits}$；困惑度膨胀倍率为 $4.0000 / 2.7683 = 1.4449\times$。

</details>

<a id="e06-04"></a>

#### E06-04：RQ-Transformer 链式法则验证与深度独立权重膨胀

**题目** `[零 GPU 代码实验]`：

1. 运行 `chapter04_experiments.py` 中的微型时间–深度主干，取 $d_{\mathrm{temp}} = 8, d_{\mathrm{dep}} = 4, V_{\mathrm{txt}} = 6, V_{\mathrm{aud}} = 4, Q = 4$ 及脚本固定种子与目标序列 $(1, 0, 3, 2)$，核验式 (6-9) 的内心独白文本与四层残差码本条件对数概率之和是否严格等于帧联合对数概率；
2. 纸笔手算：对 6 层 $d = 1024$ 的 Depth Transformer（每层约 $12 d^2$ 参数），比较共享权重与 $K = 8$ 路深度独立权重的总参数规模。

<details>
<summary>💡 提示</summary>

- **第 (1) 问直觉**：式 (6-9) 本质上只是概率乘法链式法则取对数 $\ln P(a, b, c) = \ln P(a) + \ln P(b|a) + \ln P(c|a, b)$，只要每一步条件概率由同一套确定性网络依次给出，误差必为 $0.0$。
- **第 (2) 问易错点**：Depth Transformer 每层的标准参数估算 $12 d^2$ 来自注意力 $4 d^2$（Q/K/V/O 投影）加标准 FFN $8 d^2$（上下投影各 $4 d^2$）；乘以层数 $6$ 再乘独立路数 $8$ 即可，注意区分单步 FLOPs（不变）与总权重搬运量（翻 $8\times$）。

</details>

<details>
<summary>🔑 关键一步</summary>

在给定种子与目标文本及四路码元 $(1, 0, 3, 2)$ 下分步求值：

- **链式分解精确性**：文本条件对数概率与 4 步逐级深度条件对数概率累加得帧联合对数概率 $-6.825390$，分解误差严格为 $0.0$，证得两级自回归无近似损失。

</details>

<details>
<summary>✅ 最终答案</summary>

- **深度权重膨胀**：单套 6 层网络参数量为 $6 \times 12 \times 1024^2 = 75{,}497{,}472 \approx 75.50\ \mathrm{M}$；若为 8 个深度槽各配独立线性权重，总参数量升至 $8 \times 75.50\ \mathrm{M} \approx 603.98\ \mathrm{M}$。

</details>

<a id="e06-05"></a>

#### E06-05：MiMo-Audio 块编码 $P = 4$ 压缩率与二次注意力加速

**题目** `[纯手算 + 核验]`：一段 $8.0\ \mathrm{s}$ 音频经 $25\ \mathrm{Hz}$、$Q = 8$ 码本 RVQ 离散化后，输入 MiMo-Audio 块编码器（$P = 4$ 帧合并为 1 块，投影至 $d_{\mathrm{llm}} = 24$）。求：

1. 原始 token 速率、LLM 有效帧率与单块物理时长；
2. 总块数、每块承载码元数及输出张量维度；
3. 相对帧级与全展平方案的二次自注意力削减倍数。

<details>
<summary>💡 提示</summary>

- **先算总帧数**：$T = 8.0 \times 25 = 200$ 帧；再除以合并倍率 $P = 4$ 得总块数。
- **易错点**：二次注意力计算量与序列长度的**平方**成正比——序列缩短 $P$ 倍，注意力量缩减 $P^2$ 倍；对比全展平序列 $T \times Q$ 时，总压缩倍数是 $P Q$，二次加速是 $(P Q)^2$！

</details>

<details>
<summary>🔑 关键一步</summary>

$8.0\ \mathrm{s}$ 在 $25\ \mathrm{Hz}$ 下共 $T = 200$ 帧，代入块分组算术：

- **速率与块长**：输入速率为 $25 \times 8 = 200\ \mathrm{tokens/s}$；按 $P = 4$ 聚合后 LLM 速率降至 $25 / 4 = 6.25\ \mathrm{Hz}$，单块覆盖 $4 / 25 = 160.0\ \mathrm{ms}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **张量与容量**：$8.0\ \mathrm{s}$ 音频压缩为 $200 / 4 = 50$ 个块，每块聚合 $4 \times 8 = 32$ 个离散码元，投影输出形状为 $50 \times 24$。
- **注意力加速**：二次复杂度随序列长度平方缩放，故相对帧级 $200$ 步削减 $P^2 = 16.0\times$，相对全展平 $1{,}600$ 步削减 $(P Q)^2 = 32^2 = 1{,}024.0\times$。

</details>

<a id="e06-06"></a>

#### E06-06：GLM-4-Voice `13:26` 交错调度与 175 bps 起播缓冲

**题目** `[纯手算 + 核验]`：GLM-4-Voice 采用 $f_r = 12.5\ \mathrm{Hz}$、词表 $V_a = 16{,}384$ 的单码本语音流，并按 `13:26` 固定比例交错输出文本与语音。给定 $26$ 个文本 token 与 $52$ 个语音 token，依据式 (6-12) 与式 (6-13) 求：

1. 单语音 token 比特数与精确比特率；
2. 交错总序列长度；
3. 第 10 个语音 token 在全局生成流中的步数位置及 $10$ token 对应的起播音频时长。

<details>
<summary>💡 提示</summary>

- **二进制指数**：$16{,}384 = 2^{14}$，因此每个语音码元携带 $14\ \mathrm{bits}$。
- **易错点**：对照图 146 下排序列，第 1 轮先连续吐出 $13$ 个文本 token，才开始吐语音 token，因此第 10 个语音 token 绝不在全局第 10 步，而是在 $13 + 10 = 23$ 步；起播音频时长则只看已吐出的语音帧数除以 $12.5\ \mathrm{Hz}$。

</details>

<details>
<summary>🔑 关键一步</summary>

逐项核算比特率与交错时序：

- **极低码率**：单码元信息量为 $\log_2 16{,}384 = 14\ \mathrm{bits}$，总比特率 $R_{\mathrm{GLM}} = 12.5 \times 14 = 175.0\ \mathrm{bps}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **交错位置**：$26$ 文本与 $52$ 语音恰好组成两轮完整 `13:26` 块，总长 $26 + 52 = 78$ 步；首轮先产出 $13$ 个文本 token 再吐语音，故第 $10$ 个语音 token 落在全局第 $13 + 10 = 23$ 步。
- **起播缓冲**：$10$ 个语音 token 对应 $10 / 12.5 = 0.8\ \mathrm{s} = 800.0\ \mathrm{ms}$ 的有声内容，远小于等待单轮 26 个语音 token 块末尾的时长（$2{,}080.0\ \mathrm{ms}$）。

</details>

<a id="e06-07"></a>

#### E06-07：Step-Audio `2:3` 双码本谐频对齐与总码率核算

**题目** `[纯手算 + 核验]`。Step-Audio 将语言学码本（$V_{\mathrm{sem}} = 1{,}024$）与语义码本（$25\ \mathrm{Hz}$，$V_{\mathrm{ac}} = 4{,}096$）按 `2:3` 交错。按式 (6-14) 的下标约定完成以下核算。

1. 以精确谐频 $50/3\ \mathrm{Hz}$ 代入，验证单块周期与两流时间错位；
2. 以论文标称四舍五入值 $16.7\ \mathrm{Hz}$ 计算合并 token 速率；
3. 分别计算精确谐频与标称频率下的总比特率。

<details>
<summary>💡 提示</summary>

- **同步条件**。每 2 个语言学符号用时 $2 / f_{\mathrm{sem}}$ 秒，每 3 个语义符号用时 $3 / f_{\mathrm{ac}}$ 秒。令两者相等，得到 $f_{\mathrm{sem}} = 50/3\ \mathrm{Hz}$。
- **易错点**：计算比特率时别把两个词表大小混用——$1{,}024 = 2^{10}$（$10\ \mathrm{bits}$），$4{,}096 = 2^{12}$（$12\ \mathrm{bits}$），分别乘各自帧率后再相加。

</details>

<details>
<summary>🔑 关键一步</summary>

语言学与语义码元分别承载 $\log_2 1{,}024 = 10\ \mathrm{bits}$ 与 $\log_2 4{,}096 = 12\ \mathrm{bits}$：

- **谐频零错位**。语言学流的块周期 $\Delta T_{\mathrm{sem}} = 2 / (50/3) = 0.12\ \mathrm{s} = 120.0\ \mathrm{ms}$，语义流的块周期 $\Delta T_{\mathrm{ac}} = 3 / 25 = 120.0\ \mathrm{ms}$，两路相差 $0.0\ \mathrm{ms}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **合并速率**：在标称 $16.7\ \mathrm{Hz}$ 下，合并序列速率为 $16.7 + 25.0 = 41.7\ \mathrm{tokens/s}$。
- **总比特率**：精确谐频下为 $(50/3)\times 10 + 25 \times 12 = 166.67 + 300.0 = 466.67\ \mathrm{bps}$；按标称 $16.7\ \mathrm{Hz}$ 计算则为 $167.0 + 300.0 = 467.0\ \mathrm{bps}$。

</details>

<a id="e06-08"></a>

#### E06-08：统一词表 Softmax 配分竞争与跨模态梯度泄漏

**题目** `[纯手算 + 核验]`：设文本 logits 为 $[2.5, 1.0, 0.2, -0.5]$（真实标签为第 $0$ 项），音频 logits 为 $[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]$。对比分离并行头与统一词表头在以下两种情形下的文本负对数似然与音频概率泄漏，并验证式 (6-16) 的精确差值关系：

1. 音频 logits 零漂移；
2. 音频 logits 整体上漂 $+2.0$。

<details>
<summary>💡 提示</summary>

- **两步分解**：先分别算 $Z_T = \sum e^{\ell_T}$ 与 $Z_A = \sum e^{\ell_A}$；音频全部上漂 $+2.0$ 时，无需重算各项指数，只需把 $Z_A$ 直接乘以 $e^2 \approx 7.3891$！
- **易错点**：文本自身的 logits 完全没变，但分母变成了 $Z_T + Z_A$，导致损失多出精确惩罚项 $\ln(1 + Z_A / Z_T) = -\ln(1 - P_{\mathrm{leak}}^{\mathrm{aud}})$。

</details>

<details>
<summary>🔑 关键一步</summary>

先算文本配分函数 $Z_T = e^{2.5} + e^{1.0} + e^{0.2} + e^{-0.5} \approx 16.728709$：

- **分离并行头不变性**：文本损失恒为 $\mathcal{L}_{\mathrm{sep}} = -\ln(e^{2.5}/Z_T) = 0.317126\ \mathrm{nats}$，音频上漂前后差值严格为 $0.0$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **统一词表基准（无漂移）**：音频子空间吸走总概率的 $P_{\mathrm{leak}}^{\mathrm{aud}} = 0.366236$，文本损失按式 (6-16) 抬升至 $0.317126 - \ln(1 - 0.366236) = 0.773205\ \mathrm{nats}$。
- **音频上漂 $+2.0$ 劣化**：音频泄漏概率升至 $0.810245$，文本损失增至 $1.979147\ \mathrm{nats}$（为分离头的 $6.24\times$），且反向传播向音频维度灌入等量跨模态干扰梯度。
- `worked_example` 对应题面的 4 个文本与 6 个音频打分，其余字段为 3 个文本与 4 个音频打分的扩展例。

</details>

<a id="e06-09"></a>

#### E06-09：Thinker–Talker 连续隐状态桥接对比硬文本瓶颈

**题目** `[纯手算 + 核验]`：两条回复共享完全相同的文字嵌入 $\mathbf{e}_{\mathrm{txt}} = [1.0, 0.5, -0.5, 0.2]^\top$，但 Thinker 在真诚与反讽语境下的隐状态分别为 $\mathbf{h}_1 = [0.8, 0.6, 0.4, 0.2]^\top$ 与 $\mathbf{h}_2 = [-0.8, -0.6, 0.4, 0.2]^\top$。

按式 (6-18) 线性桥接 $\mathbf{c}_i = \alpha \mathbf{h}_i + (1 - \alpha)\mathbf{e}_{\mathrm{txt}}$，计算原始 Thinker 间距，并对比 $\alpha = 0$（硬文本级联）与 $\alpha = 0.5$（连续桥接）下 Talker 条件向量的欧氏距离。

<details>
<summary>💡 提示</summary>

- **做差消元**：求 $\|\mathbf{c}_1 - \mathbf{c}_2\|_2$ 时，相同的 $(1 - \alpha)\mathbf{e}_{\mathrm{txt}}$ 项会直接相消，留下 $\alpha \|\mathbf{h}_1 - \mathbf{h}_2\|_2$！
- **易错点**：注意 $(1.6, 1.2)$ 正是 $(4, 3)$ 勾股数的 $0.4$ 倍，不用计算器也能心算出欧氏长度 $2.0$；不要漏掉平方根而答成 $4.0$。

</details>

<details>
<summary>🔑 关键一步</summary>

计算两状态差分向量 $\mathbf{h}_1 - \mathbf{h}_2 = [1.6, 1.2, 0.0, 0.0]^\top$：

- **原始 Thinker 判别间距**：$\|\mathbf{h}_1 - \mathbf{h}_2\|_2 = \sqrt{1.6^2 + 1.2^2} = \sqrt{4.0} = 2.0$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **硬文本级联（$\alpha = 0$）**：$\mathbf{c}_1 = \mathbf{c}_2 = \mathbf{e}_{\mathrm{txt}}$，欧氏间距塌缩为 $0.0$，副语言与情绪信息在离散采样瓶颈处彻底归零。
- **连续隐状态桥接（$\alpha = 0.5$）**：$\mathbf{c}_1 - \mathbf{c}_2 = 0.5(\mathbf{h}_1 - \mathbf{h}_2)$，保留精确判别间距 $1.0$。

</details>

<a id="e06-10"></a>

#### E06-10：3D TMRoPE `[16, 24, 24]` 正交性、一维退化与三维平移不变性

**题目** `[零 GPU 代码实验]`：对 $d_h = 128$ 维查询向量 $\mathbf{q}$ 与键向量 $\mathbf{k}$ 施加 `[16, 24, 24]` 分裂三维旋转（式 (6-20) 至式 (6-22)）。从代数与数值两方面验证：

1. 纯文本坐标 $(37, 37, 37)$ 与标准 1D RoPE 位置 $37$ 的最大绝对误差；
2. 旋转前后向量欧氏范数变化；
3. 将 $\mathbf{p}_q = (10, 2, 3)$ 与 $\mathbf{p}_k = (25, 5, 1)$ 同步平移 $(+15, +4, +7)$ 后的内积误差。

<details>
<summary>💡 提示</summary>

- **几何本质**：每个 $2 \times 2$ 平面旋转矩阵只是把二维向量原地转一个角度，既不改变长度（正交矩阵 $\mathbf{R}^\top \mathbf{R} = \mathbf{I}$），且两向量同转相同角度时夹角不变，即 $\mathbf{R}(\theta_1)^\top \mathbf{R}(\theta_2) = \mathbf{R}(\theta_2 - \theta_1)$。
- **易错点**：`[16, 24, 24]` 指的是 **2D 旋转对数**（总计 $64$ 对），对应维度数是 $2 \times 64 = 128$ 维，千万别把它误当成总维度 $64$！

</details>

<details>
<summary>🔑 关键一步</summary>

$16 + 24 + 24 = 64$ 个二维旋转子空间恰好覆满 $128$ 维：

- **一维精确退化**：当 $p_t = p_h = p_w = 37$ 时，全部 $64$ 对频率统一乘以 $37$，与标准 1D RoPE 逐元等价，数值最大误差为 $0.0$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **正交保范性**：每个 $2\times 2$ 块矩阵满足 $\mathbf{R}^\top \mathbf{R} = \mathbf{I}_2$，故全局旋转矩阵正交，范数误差精确为 $0.0$。
- **三维相对平移不变性**：内积仅取决于相对偏移 $\Delta\mathbf{p} = \mathbf{p}_k - \mathbf{p}_q = (15, 3, -2)$，同步平移后双精度内积偏差仅为 $7.11 \times 10^{-15}$（机器浮点舍入极限）。

</details>

<a id="e06-11"></a>

#### E06-11：40 ms 物理时钟 2 秒音视频交错分块的对齐验证

**题目** `[纯手算 + 核验]`：一段 $4.0\ \mathrm{s}$ 音视频包含 $25\ \mathrm{Hz}$ 音频流与 $2\ \mathrm{fps}$、$16 \times 16$ 分块视频流，按 $2.0\ \mathrm{s}$ 时间块交错排布（每块先放视频后放音频），TMRoPE 时间步长为 $40.0\ \mathrm{ms}$。求：

1. 总块数、音频 token 数与视频 token 数；
2. 在 $t_{\mathrm{c}} = 1.0\ \mathrm{s}$ 处音画对应 token 的 TMRoPE 刻度与 1D 序号鸿沟；
3. 全段最大 1D 序号鸿沟与最大 TMRoPE 刻度错位。

<details>
<summary>💡 提示</summary>

- **对照图 103 下方条带**：先算单个 $2\ \mathrm{s}$ 块里有多少视频 token：$2\ \mathrm{s} \times 2\ \mathrm{fps} \times (16 \times 16) = 4 \times 256 = 1{,}024$ 个；音频则是 $2 \times 25 = 50$ 个。
- **易错点**：在 $t_{\mathrm{c}} = 1.0\ \mathrm{s}$ 时，视频处于该块的第 3 帧（零基第 2 帧），前面已排完 $2 \times 256 = 512$ 个视频 token；音频虽只过去了 $25$ 帧，但因排在全部 $1{,}024$ 视频 token 之后，其 1D 索引跳到了 $1{,}024 + 25 = 1{,}049$！

</details>

<details>
<summary>🔑 关键一步</summary>

逐块盘点多模态 token 排布：

- **token 规模**：$4.0\ \mathrm{s}$ 分为 $2$ 个 $2\ \mathrm{s}$ 块；音频共 $4 \times 25 = 100$ token，视频共 $8$ 帧 $\times 256$ 块 $= 2{,}048$ token（每块 $1{,}024$ 视频 + $50$ 音频）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **$t_{\mathrm{c}} = 1.0\ \mathrm{s}$ 处对比**：物理刻度为 $p_t = \lfloor 1{,}000 / 40 \rfloor = 25$。块 0 中第 $2$ 帧视频起于 1D 索引 $512$，对应第 $25$ 号音频 token 排在全部 $1{,}024$ 视频 token 之后（索引 $1{,}024 + 25 = 1{,}049$），1D 序号鸿沟高达 $537$ token。
- **全段极值**：在每块起点（如 $t_{\mathrm{c}} = 0.0\ \mathrm{s}$），音画 1D 间隔触达峰值 $1{,}024$ token，而 TMRoPE 最大时间刻度错位严格为 $0$。

</details>

<a id="e06-12"></a>

#### E06-12：双系统 Thinker + Talker + 流式编码器显存账本

**题目** `[纯手算 + 核验]`：在单路 BF16（$b = 2\ \mathrm{B}$）会话中，各子系统配置如下：

- **Thinker**：$48$ 层、$H_{\mathrm{kv}}=4$、$d_h=128$，接收 $12.5\ \mathrm{Hz}$ 音频与 $3.5\ \mathrm{Hz}$ 文本（合计 $16\ \mathrm{tok/s}$）；
- **Talker**：$24$ 层、$H_{\mathrm{kv}}=4$、$d_h=128$，以 $50\%$ 占空比发声（折合平均 $8\ \mathrm{tok/s}$）；
- **AuT 编码器**：$32$ 层、$H_{\mathrm{kv}}=16$、$d_h=80$，固定滑窗 $8.0\ \mathrm{s}$。

依据式 (6-23) 计算 $1\ \mathrm{min}$、$10\ \mathrm{min}$ 与 $60\ \mathrm{min}$ 总 KV 缓存，并核算 $60\ \mathrm{min}$ 时三模块显存占比。

<details>
<summary>💡 提示</summary>

- **单 token 字节公式**：式 (6-23) 里的系数 $2$ 代表同时缓存 **K 与 V** 两份张量，别漏乘这个 $2$！即单 token 字节数 $= 2 L H_{\mathrm{kv}} d_h b$。
- **易错点 1（滑窗封顶）**：AuT 编码器虽单 token 更贵，但受 $8\ \mathrm{s}$ 滑窗限制，总帧数永不超过 $8 \times 12.5 = 100$ 帧，因此无论聊 1 分钟还是 1 小时都锁死在常量 $15.62\ \mathrm{MiB}$。
- **易错点 2（MiB vs MB）**：二进制兆字节按 $1\ \mathrm{MiB} = 1{,}024^2 = 1{,}048{,}576\ \mathrm{B}$、$1\ \mathrm{GiB} = 1{,}024\ \mathrm{MiB}$ 换算。

</details>

<details>
<summary>🔑 关键一步</summary>

先算单 token 字节成本：Thinker 为 $98{,}304\ \mathrm{B/tok}$（$16\ \mathrm{tok/s}$），Talker 为 $49{,}152\ \mathrm{B/tok}$（平均 $8\ \mathrm{tok/s}$），编码器为 $163{,}840\ \mathrm{B/tok}$ 但受 $8\ \mathrm{s}$ 窗限死在 $100$ 帧，常驻 $16{,}384{,}000\ \mathrm{B} = 15.62\ \mathrm{MiB}$：

- **$1\ \mathrm{min}$**：Thinker $90.00\ \mathrm{MiB}$ + Talker $22.50\ \mathrm{MiB}$ + 编码器 $15.62\ \mathrm{MiB} = 128.12\ \mathrm{MiB}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **$10\ \mathrm{min}$**：Thinker $900.00\ \mathrm{MiB}$ + Talker $225.00\ \mathrm{MiB}$ + 编码器 $15.62\ \mathrm{MiB} = 1{,}140.62\ \mathrm{MiB}$。
- **$60\ \mathrm{min}$**：总计 $6{,}765.625\ \mathrm{MiB} = 6.6071\ \mathrm{GiB}$，其中 Thinker 占 $79.82\%$、Talker 占 $19.95\%$，有界滑窗编码器仅占 $0.23\%$。

</details>

<a id="e06-13"></a>

#### E06-13：★ 稀疏 Top-$k$ MoE 路由器前向与负载均衡损失界限

**题目** `[纯手算 + 核验]`：在 $E = 8$ 专家、$k = 1$、$N = 8$ token 的玩具 MoE 层中，依据式 (6-24) 与式 (6-25) 验证：

1. 当 $8$ 个 token 均匀路由至 $8$ 个不同专家（$f_e = P_e = 1/8$）时，辅助负载均衡损失 $\mathcal{L}_{\mathrm{aux}}$ 的精确数值；
2. 当全部 token 坍塌至第 $0$ 号专家（$f_0 = P_0 = 1$）时的 $\mathcal{L}_{\mathrm{aux}}$ 上界；
3. Top-$k$ 归一化门控权重和的守恒误差。

<details>
<summary>💡 提示</summary>

- **均匀参考值**：$f_e=P_e=1/8$ 时式 (6-25) 含八个相同的乘积。换一组分布后，先检查内积能否写成平方和。
- **易错点**：别把式 (6-25) 里的 $f_e$（硬派发计数比例，不可微）与 $P_e$（软 Softmax 概率均值，可微）混为一谈——训练梯度正是通过 $P_e$ 回传到路由器权重上的。

</details>

<details>
<summary>🔑 关键一步</summary>

代入 Switch 辅助损失定义 $\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e P_e$：

- **完全均衡**时得 $8\times8\times(1/64)=1$。作为反例，让前四名专家轮流胜出。每行胜者概率 0.2025，同组其余三人各 0.0005，后四人各 0.199。前四人各自的 $f_e=0.25$、$P_e=(0.2025+3\times0.0005)/4=0.051$，损失为 $8\times4\times0.25\times0.051=0.408$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **单专家集中极限**：损失趋于 $8\times1\times1=8$。固定派发至这一专家时，胜者打分的导数为 $(8/N)p(1-p)$，其中 $p$ 为该 token 的胜者概率。当 $p\to1$ 时导数趋零。
- **权重归一化守恒**：经式 (6-24) 局部重归一化后，各 token Top-$k$ 权重之和与 $1.0$ 的最大误差严格为 $0.0$。

</details>

<a id="e06-14"></a>

#### E06-14：★ 开源全模态 MoE 总参、活跃参与稀疏加速算术

**题目** `[纯手算 + 核验]`：设 Qwen3-Omni Thinker 为 $48$ 层、$d = 2048$、$E = 128$、Top-$8$、SwiGLU $d_{\mathrm{ff}} = 768$、$H_q = 32$、$H_{\mathrm{kv}} = 4$、$d_h = 128$ 且非绑定词表 $V = 151{,}936$。依据式 (6-26) 核算总参数量、活跃参数量与 FFN 稀疏加速比，并比较五款旗舰全模态 MoE 模型的活跃参数占比（参照 §6.4.2 与 §6.4.5 旗舰参数表及图 23）。

<details>
<summary>💡 提示</summary>

- **三块拆解**：先算单个 SwiGLU 专家参数 $3 d d_{\mathrm{ff}}$，乘 $128$ 得每层总专家参，乘 $8$ 得活跃专家参；再加上每层注意力（Q/O 各 $d H_q d_h$，K/V 各 $d H_{\mathrm{kv}} d_h$）与路由器 $d E$；最后加上非绑定词表 $2 V d$。
- **易错点 1**：SwiGLU 有 Gate/Up/Down **三个**矩阵，不是传统 FFN 的两个！
- **易错点 2**：非绑定（untied）词表同时包含输入嵌入与输出 LM Head，需乘以 $2$，且单步前向中两者虽都计入活跃参数表或查表，脚本按标准活跃口径把嵌入与 LM Head 计入。

</details>

<details>
<summary>🔑 关键一步</summary>

单个 SwiGLU 专家含 $3 \times 2048 \times 768 = 4.719\ \mathrm{M}$ 参数，每层 $128$ 个专家共 $603.98\ \mathrm{M}$、单 token 仅激活 $8$ 个专家（$37.75\ \mathrm{M}$）；叠加每层注意力与路由（约 $19.14\ \mathrm{M}$）及双端词表（$622.33\ \mathrm{M}$）：

- **Qwen3-Omni Thinker 核算**：总参数量为 $30.53\ \mathrm{B}$，单 token 活跃参数仅 $3.35\ \mathrm{B}$，FFN 相对同总参稠密模型的理论稀疏加速比为 $E / k = 128 / 8 = 16.0\times$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **旗舰活跃占比横向对比**：按官方圆整口径（如 Thinker $3.3\ \mathrm{B} / 30.5\ \mathrm{B}$），五款占比依次为 Qwen3-Omni Thinker $10.82\%$、Talker $10.00\%$、Ming-Flash-Omni-2.0 $6.10\%$、Qwen3.8-Omni-Flash $4.80\%$、LongCat-Flash-Omni $4.82\%$；若按上步结构公式 $3.35\ \mathrm{B} / 30.53\ \mathrm{B}$ 核算，Thinker 占比则为 $10.97\%$。

</details>

<a id="e06-15"></a>

#### E06-15：★ Code2Wav 严格因果上采样链对比滑窗 DiT 前瞻等待

**题目** `[纯手算 + 核验]`：

1. 核算 Qwen3-Omni Code2Wav 因果卷积解码器将 $12.5\ \mathrm{Hz}$ 语音码元经 `[8, 5, 4, 3]` 与 `[2, 2]` 两级上采样后的总倍率、输出采样率与最小起播延迟（式 (6-27)）；
2. 对比 Qwen2.5-Omni 滑窗 DiT（块长 $24$ token、后看 $2$ 块、前看 $1$ 块，按 $50\ \mathrm{Hz}$ 折算）的感受野块数与首块必等 token 数及延迟。

<details>
<summary>💡 提示</summary>

- **跨章螺旋回链**：本题承接[第 3 章 §3.5.4](03_neural-codecs-tokenizers.md#sec-3-5-4)的流式声码器延迟分解与[`E03-16`](03_neural-codecs-tokenizers.md#e03-16)因果反卷积起播核算，将其与全双工 DiT 前瞻等待同台对比；其中 Qwen2.5-Omni DiT 经 `repeats=2` 将 $25\ \mathrm{Hz}$ 展开为 $50\ \mathrm{Hz}$ 梅尔帧。
- **易错点**：计算滑窗 DiT 感受野是“后看 + 当前 + 前看 $= 2 + 1 + 1 = 4$ 块”，但**起播延迟**只需要等“当前块 + 前看块 $= 1 + 1 = 2$ 块”（后看的历史块已生成完毕，无需等待！）。

</details>

<details>
<summary>🔑 关键一步</summary>

分别核算两套声码器的算法起播门槛：

- **Code2Wav 因果流式解码**：总上采样倍率为 $(8 \times 5 \times 4 \times 3) \times (2 \times 2) = 480 \times 4 = 1{,}920\times$，输出采样率精确为 $12.5 \times 1{,}920 = 24{,}000.0\ \mathrm{Hz}$；因全链路因果，仅需 $1$ 帧（$80.0\ \mathrm{ms}$）即可输出首段波形。

</details>

<details>
<summary>✅ 最终答案</summary>

- **滑窗 DiT 前瞻代价**：有效感受野跨越 $2 + 1 + 1 = 4$ 块；生成首块必须凑齐当前块与 $1$ 个前瞻块，共等待 $24 \times 2 = 48$ 个 token，在 $50\ \mathrm{Hz}$ 下仅算法等待便达 $960.0\ \mathrm{ms}$。

</details>

<a id="e06-16"></a>

#### E06-16：★ Gated DeltaNet 单步擦写恒等式与 256k 混合显存削减

**题目** `[手算 + 代码核验]`：请完成 Gated DeltaNet 的三项数值核验：

1. 在 $\alpha_t = 0.9, \beta_t = 0.7$ 下检验式 (6-28) 与式 (6-29) 三项展开的等价误差；
2. 对单位键 $\mathbf{k} = [0.6, 0.8, 0, 0]^\top$ 先写 $\mathbf{v}_{\mathrm{old}} = [2, -1, 3, 0.5]^\top$ 再覆写 $\mathbf{v}_{\mathrm{new}} = [-0.5, 4, 1, -2]^\top$（$\alpha_t = \beta_t = 1$），对比加性线性注意力与 DeltaNet 的回读误差；
3. 按式 (6-30) 计算 $48$ 层模型（$H_{\mathrm{kv}}=4, d_h=128$, BF16）在 $256\mathrm{k}$（$262{,}144$）上下文下，3:1 混合注意力（12 层 GQA + 36 层 FP32 线性态，$H_k=16, d_k=d_v=128$）相对全 $48$ 层 GQA 的单路显存节省率。

<details>
<summary>💡 提示</summary>

- **第 (2) 问心算**：因为 $\mathbf{k}^\top \mathbf{k} = 0.6^2 + 0.8^2 = 1$，加性线性注意力回读结果是 $(\mathbf{v}_{\mathrm{old}} + \mathbf{v}_{\mathrm{new}})(\mathbf{k}^\top \mathbf{k}) = \mathbf{v}_{\mathrm{old}} + \mathbf{v}_{\mathrm{new}}$，减去真值 $\mathbf{v}_{\mathrm{new}}$ 后，残留误差恰为 $\|\mathbf{v}_{\mathrm{old}}\|_2$！
- **第 (3) 问易错点**：36 层线性状态以 **FP32（$4\ \mathrm{B}$）** 储存，大小与序列长度无关：$36 \times 16 \times 128 \times 128 \times 4\ \mathrm{B} = 36.00\ \mathrm{MiB} \approx 0.0352\ \mathrm{GiB}$，几乎可忽略不计，因此总节省率无限逼近 $36/48 = 75\%$。

</details>

<details>
<summary>🔑 关键一步</summary>

逐项校验代数恒等式与长上下文显存账本：

- **展开精确等价**：两种矩阵形式的最大元素误差为 $2.22 \times 10^{-16}$，严格处于双精度机器零级。

</details>

<details>
<summary>✅ 最终答案</summary>

- **精准覆写对比**：加性线性注意力直接叠加旧值与新值，回读误差恰为 $\|\mathbf{v}_{\mathrm{old}}\|_2 = \sqrt{14.25} = 3.774917$；本例取 $\alpha_t=\beta_t=1$，Gated DeltaNet 先减去 $\mathbf{v}_{\mathrm{old}}\mathbf{k}^\top$ 再写入新值，误差压至 $1.11 \times 10^{-16}$。
- **256k 显存账本**：全 $48$ 层 GQA 占用 $24.0000\ \mathrm{GiB}$；3:1 混合含 $12$ 层全 GQA（$6.0000\ \mathrm{GiB}$）与 $36$ 层 FP32 线性状态（$0.0352\ \mathrm{GiB}$），合计 $6.0352\ \mathrm{GiB}$，节省 $74.85\%$。

</details>

<a id="e06-17"></a>

#### E06-17：★ ARIA 自适应交错对比固定 `1:2` 交错鲁棒性

**题目** `[纯手算 + 核验]`：在数字密集流（$40$ 文本 / $50$ 语音，$R_{\mathrm{global}} = 1.25$）与慢速抒情流（$20$ 文本 / $85$ 语音，$R_{\mathrm{global}} = 4.25$）两种极端语速分布下，分别运行式 (6-31) 的 ARIA 调度器与固定 `1:2` 交错调度器。定量比较：

1. 数字密集段的前缀速率超调量（最大前缀比减去 $R_{\mathrm{global}}$）；
2. 慢速抒情段末尾未交错纯语音长尾帧数。

<details>
<summary>💡 提示</summary>

- **超调直觉**：固定 `1:2` 只要发出第 1 个文本就立刻跟 2 帧语音，瞬时前缀比冲到 $2/1 = 2.0$，对比 $R_{\mathrm{global}} = 1.25$ 立刻产生超调；而 ARIA 每次发语音前都先检验 $(N_{\mathrm{sp}} + 1)/N_{\mathrm{txt}} \le 1.25$，绝不允许超调。
- **慢速长尾计算**：固定 `1:2` 在前 $19$ 个文本后各放 $2$ 帧语音（消化 $38$ 帧），发出最后一个文本（第 $20$ 个）后，剩下的全部 $85 - 38 = 47$ 帧语音都只能堆在末尾；ARIA 在第 $19$ 个文本时已吐出 $\lfloor 19 \times 4.25 \rfloor = 80$ 帧，因此第 $20$ 个文本之后仅剩 $5$ 帧！

</details>

<details>
<summary>🔑 关键一步</summary>

按前缀速率不变量 $(N_{\mathrm{sp}} + 1)/N_{\mathrm{txt}} \le R_{\mathrm{global}}$ 逐步调度：

- **数字密集流（$R_{\mathrm{global}} = 1.25$）**：ARIA 全程严守前缀不变量，最大超调为 $0.0$；固定 `1:2` 首步便放出 $2$ 帧语音，瞬时前缀比达 $2.0$，语音抢跑超调 $+0.75$ 帧/token。

</details>

<details>
<summary>✅ 最终答案</summary>

- **慢速抒情流（$R_{\mathrm{global}} = 4.25$）**：固定 `1:2` 在前 $19$ 轮仅消化 $38$ 帧语音，第 $20$ 个文本耗尽后末尾堆积长达 $47$ 帧纯语音长尾；ARIA 按 $4.25$ 动态均摊，末尾仅余 $5$ 帧。

</details>

<a id="e06-18"></a>

#### E06-18：★ 多约束全模态架构选型审计

**题目** `[手算 + 系统审计]`。用式 (6-33) 的可行域判定准则为四个场景筛选模型。下表五行是练习假设，显存、首响和许可标记只用于演示筛选。真实部署需按目标硬件、并发数、模型版本和许可条款分别核对。

| 候选模型 | 显存 $V$ (GiB) | TTFA (ms) | 最长音频 $H_{\mathrm{aud}}$ (h) | 商用开源 | 语音输出 |
|---|---:|---:|---:|:---:|:---:|
| **MiniCPM-o-4.5** | $10.5$ | $320$ | $0.50$ | 是 | 是 |
| **Qwen3-Omni-30B-A3B** | $64.0$ | $234$ | $0.67$ | 是 | 是 |
| **Qwen3.5-Omni-Flash-API** | $0.0$（云端） | $235$ | $10.00$ | 否（闭源） | 是 |
| **Gemma-4-E4B** | $6.5$ | $200$ | $0.0083$ | 是 | 否 |
| **Qwen2.5-Omni-3B** | $7.5$ | $650$ | $0.50$ | 否（科研） | 是 |

四项业务画像约束如下：

- **画像 1（端侧笔记本）**：显存 $\le 12\ \mathrm{GiB}$、TTFA $\le 500\ \mathrm{ms}$、音频 $\ge 0.1\ \mathrm{h}$、可商用开源且支持语音输出；
- **画像 2（单卡自托管）**：显存 $\le 80\ \mathrm{GiB}$、TTFA $\le 250\ \mathrm{ms}$、音频 $\ge 0.5\ \mathrm{h}$、可商用开源且支持语音输出；
- **画像 3（10 小时分析）**：允许云端 API、TTFA $\le 1000\ \mathrm{ms}$、音频 $\ge 10\ \mathrm{h}$ 且支持语音输出；
- **画像 4（端侧短指令转写）**：显存 $\le 8\ \mathrm{GiB}$、TTFA $\le 400\ \mathrm{ms}$、短语音 $\ge 0.005\ \mathrm{h}$（$18\ \mathrm{s}$）、可商用开源且仅需文本输出。

<details>
<summary>💡 提示</summary>

- **逐维一票否决法**：按“许可合规 → 语音输出 → 显存 → TTFA → 音频时长”五关依次划掉不满足项，不要因为某模型“参数最小”就提前勾选。
- **高频易错点**：画像 1 很容易误选 `Qwen2.5-Omni-3B`（显存仅 $7.5\ \mathrm{GiB}$），但它既被 $650\ \mathrm{ms} > 500\ \mathrm{ms}$ 的 TTFA 否决，又被非商用许可一票否决！

</details>

<details>
<summary>🔑 关键一步</summary>

将显存、首包延迟、最长音频、商用许可与语音输出能力五维逐项交集过滤：

- **端侧笔记本（12 GiB）**：仅 **MiniCPM-o-4.5**（$10.5\ \mathrm{GiB}$、$320\ \mathrm{ms}$）通过；Qwen2.5-Omni-3B 虽仅占 $7.5\ \mathrm{GiB}$，但受限于 $650\ \mathrm{ms}$ 延迟与非商用科研许可被双票否决。

</details>

<details>
<summary>✅ 最终答案</summary>

- **单卡低延迟商用**：以 $64\ \mathrm{GiB}$ 量化占用、$234\ \mathrm{ms}$ 首包和 $0.67\ \mathrm{h}$ 输入上限为例，表中仅 **Qwen3-Omni-30B-A3B** 满足条件。
- **10 小时超长音频分析**：仅 **Qwen3.5-Omni-Flash-API**（首包 $235\ \mathrm{ms}$）覆盖 $10.0\ \mathrm{h}$ 连续上下文。
- **端侧短指令听觉理解**：仅 **Gemma-4-E4B**（$6.5\ \mathrm{GiB}$、$200\ \mathrm{ms}$、上限 $30\ \mathrm{s}$）同时过关。

</details>

---

## 延伸阅读与核心文献

1. **多流因子分解与早期统一架构**：Copet, J., Kreuk, F., Gat, I., et al. (2023). *Simple and Controllable Music Generation* (MusicGen). `arXiv:2306.05284`; Zhang, D., Li, S., Zhang, X., et al. (2023). *SpeechGPT*. `arXiv:2305.11000`; Lu, J., Clark, C., Lee, S., et al. (2023). *Unified-IO 2: Scaling Autoregressive Multimodal Models with Vision, Language, Audio, and Action*. `arXiv:2312.17172`; Zhan, J., Dai, J., Ye, J., et al. (2024). *AnyGPT*. `arXiv:2402.12226`; Chameleon Team (2024). *Chameleon: Mixed-Modal Early-Fusion Foundation Models*. `arXiv:2405.09818`; Wang, X., Zhang, X., Luo, Z., et al. (2024). *Emu3: Next-Token Prediction is All You Need*. `arXiv:2409.18869`; Défossez, A., Mazaré, L., Orsini, M., et al. (2024). *Moshi*. `arXiv:2410.00037`; Royer, A., Böhle, M., de Marmiesse, G., et al. (2025). *Vision-Speech Models (MoshiVis)*. `arXiv:2503.15633`.
2. **单流交错、混合双头与语音对齐**：Zeng, A., Du, Z., Liu, M., et al. (2024). *GLM-4-Voice*. `arXiv:2412.02612`; Huang, A., Wu, B., Wang, B., et al. (2025). *Step-Audio*. `arXiv:2502.11946`; Huang, A., Li, B., Wang, B., et al. (2025). *Step-Audio-AQAA*. `arXiv:2506.08967`; Wu, B., Yan, C., Hu, C., et al. (2025). *Step-Audio 2 Technical Report*. `arXiv:2507.16632`; Lin, B., Zhao, B., Zhang, B., et al. (2026). *StepAudio 3 Realtime Technical Report*. `arXiv:2609.14005`; KimiTeam, Ding, D., Ju, Z., et al. (2025). *Kimi-Audio Technical Report*. `arXiv:2504.18425`; Zhao, X., Xu, Z., Cheng, Q., et al. (2025). *MOSS-Speech*. `arXiv:2510.00499`.
3. **Thinker–Talker、TMRoPE 与渐进对齐架构**：Wang, P., Bai, S., Tan, S., et al. (2024). *Qwen2-VL (M-RoPE)*. `arXiv:2409.12191`; Wang, X., Li, Y., Fu, C., et al. (2024). *Freeze-Omni*. `arXiv:2411.00774`; Fu, C., Lin, H., Wang, X., et al. (2025). *VITA-1.5*. `arXiv:2501.01957`; Luo, R., Lin, T.-E., Zhang, H., et al. (2025). *OpenOmni*. `arXiv:2501.04561`; Liu, Z., Dong, Y., Wang, J., et al. (2025). *Ola*. `arXiv:2502.04328`; Xu, J., Guo, Z., He, J., et al. (2025). *Qwen2.5-Omni Technical Report*. `arXiv:2503.20215`; Fang, Q., Zhou, Y., Guo, S., et al. (2025). *LLaMA-Omni2*. `arXiv:2505.02625`; Wang, C., Zhong, Z., Peng, B., et al. (2025). *MGM-Omni*. `arXiv:2509.25131`; Xu, J., Guo, Z., Hu, H., et al. (2025). *Qwen3-Omni Technical Report*. `arXiv:2509.17765`; Tongyi Fun Team, Chen, Q., Cheng, L., et al. (2025). *Fun-Audio-Chat Technical Report*. `arXiv:2512.20156`; Cui, J., Xu, B., Wang, C., et al. (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
4. **稀疏 MoE、Gated DeltaNet 与多元开源全模态生态**：Yang, S., Kautz, J., & Hatamizadeh, A. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule*. `arXiv:2412.06464`; Li, Y., Liu, J., Zhang, T., et al. (2025). *Baichuan-Omni-1.5 Technical Report*. `arXiv:2501.15368`; Microsoft, Abouelenin, A., et al. (2025). *Phi-4-Mini Technical Report*. `arXiv:2503.01743`; Inclusion AI, Gong, B., Zou, C., et al. (2025). *Ming-Omni*. `arXiv:2506.09344`; Dinkel, H., Li, G., Liu, J., et al. (2025). *MiDashengLM*. `arXiv:2508.03983`; Inclusion AI, Ma, B., et al. (2025). *Ming-Flash-Omni*. `arXiv:2510.24821`; Meituan LongCat Team, Wang, B., et al. (2025). *LongCat-Flash-Omni Technical Report*. `arXiv:2511.00279`; Amini, A., Banaszak, A., Benoit, H., et al. (2025). *LFM2 Technical Report*. `arXiv:2511.23404`; Xiaomi MiMo Core Team, Zhang, D., Wang, G., et al. (2025). *MiMo-Audio*. `arXiv:2512.23808`; Qwen Team (2026). *Qwen3.5-Omni Technical Report*. `arXiv:2604.15804`; Gemma Team, Abd, S. E., Aggarwal, V., et al. (2026). *Gemma 4 Technical Report*. `arXiv:2607.02770`; Qwen Team (2026). *Qwen3.8-Omni: Towards Native Omni-Modal Agents*. `arXiv:2609.25611`; Meta AI (2025). *The Llama 4 Herd: The Beginning of a New Era of Natively Multimodal AI Innovation* (官方发布博客，开源权重不含原生音频：`https://ai.meta.com/blog/llama-4-multimodal-intelligence/`).
5. **闭源商业全模态前沿、广播同步与语音对齐研究**：Gemini Team, Georgiev, P., Lei, V. I., et al. (2024). *Gemini 1.5*. `arXiv:2403.05530`; OpenAI, Hurst, A., et al. (2024). *GPT-4o System Card*. `arXiv:2410.21276`; Comanici, G., Bieber, E., Schaekermann, M., et al. (2025). *Gemini 2.5*. `arXiv:2507.06261`; Li, E., Larsen, A. B. L., Zhang, C., et al. (2025). *Apple Intelligence Foundation Language Models: Tech Report 2025*. `arXiv:2507.13575`; Cuervo, S., Seto, S., de Seyssel, M., et al. (2025). *Closing the Gap Between Text and Speech Understanding in LLMs (SALAD)*. `arXiv:2510.13632`; Udandarao, V., Lu, Z., Chang, X., et al. (2025). *Data-Centric Lessons To Improve Speech-Language Pretraining (SpeLangy)*. `arXiv:2510.20860`; ITU-R Recommendation BT.1359-1 (1998) & EBU Recommendation R37 (2007).
