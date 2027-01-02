# 独立题解 · 第 13 章 · 全模态理解主干剖析（上）：双脑稀疏专家与前沿旗舰

🌐 **简体中文** ｜ [English](../exercises_en/ex13_omni-thinker-architectures-part1.md)

> 本分册归属《卷七 · 独立习题解析卷》，对应主干正文 [第 13 章 · 全模态理解主干剖析（上）：双脑稀疏专家与前沿旗舰](../chapters/22_omni-thinker-flagships-continuous-zero-forget.md)，收录全部 **11** 道零 GPU 习题（`E13-01`～`E13-11`），公式统一使用 `S13-k` 独立编号并经仓内标本与 `omni_lab.py` 实测核验。

| 题号 | 核心考点 | 难度 | CLI 路由 | 正文节 |
| :--- | :--- | :---: | :--- | :--- |
| [`E13-01`](#e13-01) | RQ-Transformer 链式分解与深度独立权重膨胀 | ★★★☆ | `E06-04` | §13.2 |
| [`E13-02`](#e13-02) | MiMo-Audio 块编码 $P=4$ 压缩率与注意力加速 | ★☆☆☆ | `E06-05` | §13.5 |
| [`E13-03`](#e13-03) | 统一词表 Softmax 配分竞争与跨模态梯度泄漏 | ★★☆☆ | `E06-08` | §13.4 |
| [`E13-04`](#e13-04) | Thinker–Talker 连续隐状态桥接对比硬文本瓶颈 | ★★☆☆ | `E06-09` | §13.2 |
| [`E13-05`](#e13-05) | 开源全模态 MoE 总参、活跃参与 Engram 账本 | ★★★★ | `E06-14` | §13.2 / §13.7 |
| [`E13-06`](#e13-06) | Qwen3-Omni vs Qwen2.5-Omni 仓内配置代际 Diff | ★☆☆☆ | `V3-E13-06` | §13.1 / §13.2 |
| [`E13-07`](#e13-07) | Audio Flamingo 3 vs Qwen2-Audio-7B 音频塔桥接 | ★★☆☆ | `V3-E13-07` | §13.3 |
| [`E13-08`](#e13-08) | MiMo-Audio-7B 仓内配置 `group_size=4` 分组核验 | ★★☆☆ | `V3-E13-08` | §13.5 |
| [`E13-09`](#e13-09) | Step-Audio-2 / Kimi-Audio / Fun-Audio-Chat 对照 | ★★☆☆ | `V3-E13-09` | §13.4 / §13.6 |
| [`E13-10`](#e13-10) | `masked_scatter` 槽位恒等与 4 阶段多轮 KV 账单 | ★★★☆ | `V3-E13-10` | §13.1 |
| [`E13-11`](#e13-11) | Spatial AuT FOA 4 通道早期融合与 3D 位置预算 | ★★★★ | `V3-E13-11` | §13.2 |

### 正文章尾思考题 ↔ 本册 CLI 题解双向导航

| 正文思考题锚点 | 本册对应题解 | 对应关系与说明 |
| :---: | :---: | :--- |
| [`q-e13-01`](../chapters/22_omni-thinker-flagships-continuous-zero-forget.md#sec-22-1) | [`E13-06`](#e13-06) | 同标本延伸算账（`96 vs 56 KiB/tok` 与 `15 min` 纯音比 `6/7`），见文末点拨 |
| [`q-e13-02`](../chapters/22_omni-thinker-flagships-continuous-zero-forget.md#sec-22-1) | [`E13-06`](#e13-06) / [`E13-07`](#e13-07) / [`E13-09`](#e13-09) | 对应三标本字段排雷（占位更名、`use_cache`、缺 `model_type`），见文末点拨 |
| [`q-e13-03`](../chapters/22_omni-thinker-flagships-continuous-zero-forget.md#sec-22-1) | [`E13-02`](#e13-02) / [`E13-08`](#e13-08) | 对应 `MiMo-Audio` `16×` 基线与 `8,192` 原生上限纠错，见文末点拨 |
| [`q-e13-04`](../chapters/22_omni-thinker-flagships-continuous-zero-forget.md#sec-22-1) | [`E13-03`](#e13-03) / [`E13-09`](#e13-09) | 对应词表增量计算与 `Step-Audio 2` `1:1` 均衡联训原理，见文末点拨 |
| [`q-e13-05`](../chapters/22_omni-thinker-flagships-continuous-zero-forget.md#sec-22-1) | [`E13-05`](#e13-05) / [`E13-06`](#e13-06) | 独立部署算账题（`1×A800-80GB` 12 路客服质检与 `W4A16`），见文末点拨 |
| [`q-e13-06`](../chapters/22_omni-thinker-flagships-continuous-zero-forget.md#sec-22-1) | [`E13-07`](#e13-07)（关联） | 独立边界审题（`45 min` 播客秒级定位与百万窗陷阱），见文末点拨 |

---

<a id="e13-01"></a>

### E13-01：RQ-Transformer 链式法则验证与深度独立权重膨胀

**题型与难度**：代码实验与参数算账 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run E06-04 --trace`

**题干**：在微型时间–深度主干（$d_{\mathrm{temp}} = 8, d_{\mathrm{dep}} = 4, Q = 4$，目标 `(1, 0, 3, 2)`）上验证链式分解误差；估算 6 层 $d = 1024$（每层 $12 d^2$）Depth Transformer 在共享权重与 8 路独立权重下的参数规模。

$$
\log P(\mathbf{c}_t \mid \mathbf{h}_t) = \sum_{q=1}^{Q} \log P(c_{t,q} \mid \mathbf{h}_t, c_{t,<q}), \qquad N_{\mathrm{ind}} = Q \cdot L_{\mathrm{dep}} \cdot 12 d^2 \tag{S13-1}
$$

式中，$\mathbf{h}_t$ 为时间主干隐态，$c_{t,q}$ 为第 $q$ 层码字，$Q$ 为码本层数，$L_{\mathrm{dep}} = 6$ 为深度层数，$d = 1024$ 为隐藏维，$N_{\mathrm{ind}}$ 为独立权重总参数量。

<details>
<summary>展开详解与数值验算</summary>

实测帧联合对数概率 **`-6.825390`**，链式分解误差严格为 **`0.0`**。单套 6 层参数 **`75.50 M`**，8 路独立权重膨胀 8 倍至 **`603.98 M`**，低并发自回归解码时显存带宽搬运同步翻 8 倍。

</details>

**易错点**：只看 Depth Transformer 单步算力小，忽视 8 路独立权重在低并发解码时受显存带宽瓶颈拖累。

---

<a id="e13-02"></a>

### E13-02：MiMo-Audio 块编码 $P=4$ 压缩率与二次注意力加速

**题型与难度**：纸笔推导与核验 · ★☆☆☆（Tier 1）｜**CLI**：`python3 scripts/omni_lab.py run E06-05 --trace`

**题干**：`8.0 s`、`25 Hz`、$Q = 8$ 音频输入块编码器（$P = 4$，投影维 `24`），求输入速率、块帧率、单块时长、总块数、输出形状，以及相对帧级与全展平基线的二次注意力加速比。

$$
f_{\mathrm{patch}} = \frac{f_r}{P}, \qquad R_{\mathrm{frame}} = P^2, \qquad R_{\mathrm{flat}} = (P Q)^2 \tag{S13-2}
$$

式中，$f_{\mathrm{patch}}$ 为聚合后块帧率，$f_r = 25\ \mathrm{Hz}$ 为原始帧率，$P = 4$ 为分组因子，$Q = 8$ 为码本数，$R_{\mathrm{frame}}$ 与 $R_{\mathrm{flat}}$ 分别为相对帧级与全展平的二次注意力加速比。

<details>
<summary>展开详解与数值验算</summary>

输入速率 `200 tok/s`，聚合后降至 **`6.25 Hz`**（单块 `160.0 ms`）；`8.0 s` 共 **`50`** 块、每块 `32` 码元、输出形状 **`50 × 24`**；相对帧级加速 **`16.0×`**，相对全展平加速 **`1,024.0×`**。

</details>

**易错点**：把 `1,024×` 误当作相对 `25 Hz` 连续特征编码器的加速比，混淆了全展平与帧级两种基线口径。

---

<a id="e13-03"></a>

### E13-03：统一词表 Softmax 配分竞争与跨模态梯度泄漏

**题型与难度**：概率推导与核验 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run E06-08 --trace`

**题干**：文本 logits `[2.5, 1.0, 0.2, -0.5]`（真值第 0 项），音频 logits `[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]`。对比分离头与统一词表头在零漂移与音频整体上漂 `+2.0` 下的文本损失与音频概率泄漏。

$$
P_{\mathrm{leak}}^{\mathrm{aud}} = \frac{Z_A}{Z_T + Z_A}, \qquad \mathcal{L}_{\mathrm{uni}} = \mathcal{L}_{\mathrm{sep}} - \ln\!\left(1 - P_{\mathrm{leak}}^{\mathrm{aud}}\right) \tag{S13-3}
$$

式中，$P_{\mathrm{leak}}^{\mathrm{aud}}$ 为音频域泄漏概率，$Z_T, Z_A$ 为文本与音频配分函数，$\mathcal{L}_{\mathrm{uni}}$ 与 $\mathcal{L}_{\mathrm{sep}}$ 为统一头与分离头文本交叉熵。

<details>
<summary>展开详解与数值验算</summary>

分离头文本损失恒为 **`0.317126 nats`**。统一头在零漂移时音频泄漏 **`36.62%`**（`0.366236`），损失升至 **`0.773205 nats`**；音频上漂 `+2.0` 后 $Z_A$ 扩大 $e^2$ 倍，泄漏骤增至 **`81.02%`**（`0.810245`），文本损失暴涨至 **`1.979147 nats`**（分离头的 **`6.24×`**）。

</details>

**易错点**：误以为文本 logits 不变则文本损失也不变，忽视统一 Softmax 分母耦合引发的跨模态梯度污染。

---

<a id="e13-04"></a>

### E13-04：Thinker–Talker 连续隐状态桥接对比硬文本瓶颈

**题型与难度**：向量几何核算 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run E06-09 --trace`

**题干**：同字面回答共享 $\mathbf{e}_{\mathrm{txt}} = [1.0, 0.5, -0.5, 0.2]^\top$，两语境 Thinker 隐态为 $[0.8, 0.6, 0.4, 0.2]^\top$ 与 $[-0.8, -0.6, 0.4, 0.2]^\top$。按 $\mathbf{c} = \mathbf{e}_{\mathrm{txt}} + \alpha \mathbf{h}$ 求原始间距及 $\alpha = 0, 0.5$ 条件间距。

$$
\|\mathbf{c}_1 - \mathbf{c}_2\|_2 = |\alpha|\,\|\mathbf{h}_1 - \mathbf{h}_2\|_2 \tag{S13-4}
$$

式中，$\mathbf{c}_1, \mathbf{c}_2$ 为输入 Talker 的条件向量，$\mathbf{h}_1, \mathbf{h}_2$ 为两语境 Thinker 隐态，$\alpha$ 为连续桥接系数。

<details>
<summary>展开详解与数值验算</summary>

原始隐态间距 $\sqrt{1.6^2 + 1.2^2} =$ **`2.0`**；硬文本瓶颈 $\alpha = 0$ 时条件间距塌缩为 **`0.0`**；连续桥接 $\alpha = 0.5$ 精确保留间距 **`1.0`**，完整传递副语言意图。

</details>

**易错点**：建立连续桥接时忘记对 Thinker 隐态执行 `detach()`，导致 Talker 声学梯度反冲破坏 Thinker 文本智商。

---

<a id="e13-05"></a>

### E13-05：开源全模态 MoE 总参、活跃参与 Engram 查表账本

**题型与难度**：系统参数核算 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run E06-14 --trace`

**题干**：核算 Qwen3-Omni Thinker（48L, $d = 2048, E = 128$, Top-8, SwiGLU $d_{\mathrm{ff}} = 768$, 非绑定词表 $V = 151{,}936$）总参、计算活跃参与 FFN 加速比；核对五旗舰主干活跃比，并拆解 Qwen3.8-Omni-Flash（125B 主干 / 6.0B 活跃 + 51.2B Engram）的 BF16 静态显存与计算活跃占比。

$$
N_{\mathrm{exp}} = 3 d d_{\mathrm{ff}}, \qquad S_{\mathrm{FFN}} = \frac{E}{k}, \qquad \rho_{\mathrm{act}} = \frac{N_{\mathrm{calc}}}{N_{\mathrm{backbone}} + N_{\mathrm{engram}}} \tag{S13-5}
$$

式中，$N_{\mathrm{exp}}$ 为 SwiGLU 单专家参数，$d, d_{\mathrm{ff}}$ 为模型维与专家内维，$S_{\mathrm{FFN}}$ 为 FFN 稀疏加速比，$E, k$ 为总专家数与单步激活专家数，$\rho_{\mathrm{act}}$ 为计算活跃占比，$N_{\mathrm{calc}}, N_{\mathrm{backbone}}, N_{\mathrm{engram}}$ 分别为计算活跃参、主干总参与外挂查表参。

<details>
<summary>展开详解与数值验算</summary>

Qwen3-Omni Thinker 总参 **`30.53 B`**、活跃 **`3.35 B`**、FFN 加速 **`16.0×`**。五旗舰活跃比（CLI 口径）：Thinker `10.82%`、Talker `10.00%`、Ming-Flash-Omni-2.0 `6.10%`、Qwen3.8-Omni-Flash `4.80%`、LongCat-Flash-Omni `4.82%`。Qwen3.8-Omni-Flash 总存 `176.2 B`（BF16 占 `232.83 + 95.37 = 328.20 GiB`），单步矩阵乘活跃参仅占总存 **`3.41%`**。

</details>

**易错点**：SwiGLU 漏算门控矩阵写成 $2 d d_{\mathrm{ff}}$，或把 O(1) 查表的 Engram 误计入稠密计算 FLOPs。

---

<a id="e13-06"></a>

### E13-06：Qwen3-Omni vs Qwen2.5-Omni 仓内配置代际 Diff

**题型与难度**：配置文件审计 · ★☆☆☆（Tier 1）｜**CLI**：`python3 scripts/omni_lab.py run V3-E13-06 --trace`

**题干**：解析仓内 `01_qwen3_omni_config.json` 与 `02_qwen2_5_omni_config.json`，核对 `mrope_section`、`interleaved`、稀疏 MoE 专家数与 AuT `n_window` 的代际演进。

$$
\Delta_{\mathrm{cfg}} = \bigl(\text{mrope\_section},\ \text{interleaved},\ (E, k),\ n_{\mathrm{window}}\bigr)_{\mathrm{v3}} - (\cdot)_{\mathrm{v2.5}} \tag{S13-6}
$$

式中，$\Delta_{\mathrm{cfg}}$ 为 `Qwen3-Omni` 相对 `Qwen2.5-Omni` 的配置差分，四元组依次为三维旋转通道分布、交错低频开关、稀疏专家配置 $(E, k)$ 与流式局部窗 $n_{\mathrm{window}}$。

<details>
<summary>展开详解与数值验算</summary>

实测演进：`mrope_section` 由 `[16, 24, 24]` 改为 **`[24, 20, 20]`**；`interleaved` 由 `false` 启为 **`true`**；Thinker 升级为 **`128` 专家 / Top-`8`**；AuT `n_window` 由 **`100`** 缩至 **`50`** 以压低流式起播等待。

</details>

**易错点**：加载 `Qwen3-Omni` 时沿用旧版连续分块 TMRoPE 代码而忽略 `interleaved: true`，引发长音视频静默错位。

---

<a id="e13-07"></a>

### E13-07：Audio Flamingo 3 vs Qwen2-Audio-7B 音频塔桥接 Diff

**题型与难度**：配置文件审计 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run V3-E13-07 --trace`

**题干**：解析 `10_audio_flamingo_3_config.json` 与 `11_qwen2_audio_7b_config.json`，对比音频塔隐维、语言主干隐维、最大上下文长度与词表规模。

$$
d_{\mathrm{aud}} \xrightarrow{\mathrm{Projector}} d_{\mathrm{llm}}, \qquad R_{\mathrm{ctx}} = \frac{L_{\max}^{(\mathrm{AF3})}}{L_{\max}^{(\mathrm{Q2A})}} = \frac{32{,}768}{8{,}192} = 4.0 \tag{S13-7}
$$

式中，$d_{\mathrm{aud}}, d_{\mathrm{llm}}$ 为音频编码器与语言主干隐维，$R_{\mathrm{ctx}}$ 为语境窗扩展倍数，$L_{\max}$ 为最大位置长度。

<details>
<summary>展开详解与数值验算</summary>

两者均采用 **`1,280 -> 3,584`** 桥接（`same_audio_encoder_dim = true`）；AF3 将语境窗扩展 **`4.0×`** 至 `32,768`，两词表分别为 **`151,672`** 与 **`156,032`**。

</details>

**易错点**：硬编码键名 `audio_config.d_model`，解析 AF3（键名为 `hidden_size`）时直接报错。

---

<a id="e13-08"></a>

### E13-08：MiMo-Audio-7B 仓内配置 `group_size=4` 分组核验

**题型与难度**：配置文件审计 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run V3-E13-08 --trace`

**题干**：解析 `15_mimo_audio_7b_config.json`，核验 `group_size`、`hidden_size`、`vocab_size` 与局部 Transformer 标志，并计算 `25 Hz` 码本折叠后的主干序列帧率。

$$
f_{\mathrm{llm}} = \frac{f_{\mathrm{codec}}}{G} = \frac{25.0}{4} = 6.25\ \mathrm{Hz} \tag{S13-8}
$$

式中，$f_{\mathrm{llm}}$ 为进入语言主干的等效帧率，$f_{\mathrm{codec}} = 25.0\ \mathrm{Hz}$ 为上游离散音频帧率，$G$ 为配置字段 `group_size`。

<details>
<summary>展开详解与数值验算</summary>

标本实读 `group_size = 4`、`hidden_size = 4,096`、`vocab_size = 151,680` 且 `add_input_local_transformer = true`，将 25 Hz 码本压缩至 **`6.25 Hz`** 进入主干。

</details>

**易错点**：误将 Tokenizer 标称的 131K 上限当作主干音频实测有效窗，忽略原生 8,192 窗口与分组压缩边界。

---

<a id="e13-09"></a>

### E13-09：Step-Audio-2-Mini、Kimi-Audio-7B 与 Fun-Audio-Chat-8B 三配置对照

**题型与难度**：多标本横向审计 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run V3-E13-09 --trace`

**题干**：对比标本 `#13`、`#14` 与 `#17` 的隐维、词表规模、Kimi 专用音频输出词表及 Fun-Audio-Chat 相对 Step-Audio-2-Mini 的语境窗扩展比。

$$
R_{\mathrm{fun/step}} = \frac{L_{\max}^{(\mathrm{Fun})}}{L_{\max}^{(\mathrm{Step2})}} = \frac{262{,}144}{16{,}384} = 16.0 \tag{S13-9}
$$

式中，$R_{\mathrm{fun/step}}$ 为两模型最大语境窗比值，$L_{\max}$ 为各模型声明的 `max_position_embeddings`。

<details>
<summary>展开详解与数值验算</summary>

三者隐维 / 词表依次为：Step-Audio-2-Mini `3,584 / 158,720`（`max_pos = 16,384`）、Kimi-Audio-7B `3,584 / 168,448`（专用 `kimia_audio_output_vocab = 16,896`）、Fun-Audio-Chat-8B `4,096 / 151,936`（`max_pos = 262,144`，为 Step2 的 **`16.0×`**）。

</details>

**易错点**：把 Kimi-Audio-7B 的 `168,448` 词表直接当作纯文本词表处理，未区分其独立的 `16,896` 音频输出槽位。

---

<a id="e13-10"></a>

### E13-10：`masked_scatter` 槽位恒等与 4 阶段多轮 KV 长度账单

**题型与难度**：张量索引验证 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run V3-E13-10 --trace`

**题干**：对含 4 个 `-1` 音频占位符的 8 长度序列执行 `masked_scatter`，验证音频替换误差与文本零篡改误差；核算 4 阶段增量 `(13, 6, 5, 8)` 的多轮累计 KV 长度。

$$
\mathbf{H}_{\mathrm{merged}}[i] = \begin{cases} \mathbf{E}_{\mathrm{aud}}[\mathrm{rank}(i)], & M_i = 1 \\ \mathbf{E}_{\mathrm{txt}}[i], & M_i = 0 \end{cases}, \qquad L_{\mathrm{KV}}^{(s)} = \sum_{r=1}^{s} \Delta L_r \tag{S13-10}
$$

式中，$\mathbf{H}_{\mathrm{merged}}$ 为拼接后输入嵌入，$\mathbf{E}_{\mathrm{aud}}, \mathbf{E}_{\mathrm{txt}}$ 为音频与文本嵌入表，$M_i$ 为音频占位掩码，$L_{\mathrm{KV}}^{(s)}$ 为第 $s$ 阶段累计 KV 长度，$\Delta L_r$ 为第 $r$ 阶段新增 token 数。

<details>
<summary>展开详解与数值验算</summary>

实测 `4` 处音频槽位拷贝最大误差 **`0.0`**，非音频文本槽位最大改动 **`0.0`**；4 阶段累计 KV 长度依次为 **`[13, 19, 24, 32]`**，终值 **`32`**。

</details>

**易错点**：音频编码器输出帧数与占位符个数未逐帧对拍，导致 `masked_scatter` 静默截断或越界崩溃。

---

<a id="e13-11"></a>

### E13-11：Spatial AuT FOA 4 通道早期融合与 3D 位置预算

**题型与难度**：空间音频序列预算 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run V3-E13-11 --trace`

**题干**：对 `10.0 s`、FOA 4 通道空间音频（主干帧率 `12.5 Hz`），对比早期融合与朴素四通道拼接的 token 占用及压缩比，并求下一轮 TMRoPE 起始位置 ID。

$$
N_{\mathrm{fused}} = f_r D, \qquad N_{\mathrm{naive}} = C f_r D, \qquad R_{\mathrm{comp}} = \frac{N_{\mathrm{naive}}}{N_{\mathrm{fused}}} = C \tag{S13-11}
$$

式中，$N_{\mathrm{fused}}$ 与 $N_{\mathrm{naive}}$ 为早期融合与朴素拼接的 token 数，$R_{\mathrm{comp}}$ 为压缩比，$C = 4$ 为 FOA 通道数，$f_r = 12.5\ \mathrm{Hz}$ 为主干帧率，$D = 10.0\ \mathrm{s}$ 为时长。

<details>
<summary>展开详解与数值验算</summary>

早期融合仅占 **`125`** token，朴素拼接占 **`500`** token，实现 **`4.0×`** 序列压缩；因融合帧占零基坐标 `0..124`，下一轮 TMRoPE 单射起点为 **`125`**。

</details>

**易错点**：将四通道声学特征串行拼接输入 Thinker，既让 KV 显存翻 4 倍，又破坏跨声道相位差同帧对齐。

---

## 正文章尾思考题补充点拨

<details>
<summary>展开正文章尾思考题补充点拨（变参与独立题手算要点）</summary>

- **`q-e13-01`（两代 Qwen-Omni 单 Token 与 `15 min` 纯音频 KV 算账）**：`Qwen3-Omni`（48L, 4 KV, 显式 `head_dim = 128`, BF16）单 token KV 为 $2\times 48\times 4\times 128\times 2 = \mathbf{96\ \mathrm{KiB/tok}}$，`15 min` @ `12.5 Hz` 共 `11,250` token，总 KV **`1,054.69 MiB`**；`Qwen2.5-Omni`（28L, 4 KV, $3584/28 = 128$, BF16）单 token 为 **`56 KiB/tok`**，`15 min` @ `25 Hz` 共 `22,500` token，总 KV **`1,230.47 MiB`**。两者纯音频总 KV 之比为 $(96\times 12.5)/(56\times 25) = \mathbf{6/7 \approx 0.8571}$，即 `Qwen3` 层数更深但因帧率减半反而省下 **`14.29%`** KV 显存。
- **`q-e13-02`（三类配置文件排雷定位与修复）**：① `Qwen3-Omni` 答非所问是因为沿用 `Qwen2.5` 的 `<|AUDIO|>`（`audio_token_index: 151646`）模板，未迁至 `audio_token_id: 151675`（`<|audio_pad|>`），音频特征被静默丢弃；改用官方 `processor.apply_chat_template` 即可修复。② `Audio Flamingo 3` 慢 `7×` 是因标本 `#10` 残留 `text_config.use_cache: false` 与 `dtype: float32`，加载时显式传 `use_cache=True, torch_dtype=torch.bfloat16`。③ `Kimi-Audio-7B` 报 `Unrecognized model` 是因标本 `#14` 顶层无 `model_type` 而依赖 `auto_map`，调用 `from_pretrained(..., trust_remote_code=True)` 即可。
- **`q-e13-03`（`MiMo-Audio` 评审报告两处纠错）**：① `32:1` 折叠是相对 `25 Hz × 8-RVQ` 全展平（`200 tok/s`）的 `1,024×`；相对 `Qwen2.5-Omni` 的 `25 Hz` 帧级连续特征仅折 `P = 4` 倍，二次注意力缩减比应为 $4^2 = \mathbf{16\times}$ 而非 `1,024×`。② 标本 `#15` 的主干原生 `max_position_embeddings = 8,192`（按 `6.25 Hz` 仅约 `21.8 min`），`tokenizer_config.json` 里的 `131,072` 不可视作实测可用单段 `5 h` 音频窗。
- **`q-e13-04`（词表增量与 `Step-Audio 2` `1:1` 均衡联训）**：相对 `Qwen2.5-7B` 基座 `152,064` 词表，`Step-Audio-2-mini`（`158,720`）新增 **`+6,656`** 音频槽位，`Kimi-Audio-7B`（`168,448`）新增 **`+16,384`** 输入槽位并另设 `kimia_audio_output_vocab = 16,896` 与 `512` 控制符。`Step-Audio 2` 在 Stage 2 用 `128B 文 + 128B 音` `1:1` 均衡联训是为防止扩词表梯度冲垮原有文本分布，同时全程冻结输入音频编码器可锁住声学特征空间不漂移。
- **`q-e13-05`（`1×A800-80GB` 12 路 `8 min` 客服质检部署边界）**：BF16 整机权重约 `70 GiB` 加瞬态激活 `4～6 GiB`，剩余不足 `6 GiB`；而 12 路 `8 min` @ `12.5 Hz` 纯音频 KV 即需 $12\times 480\times 12.5\times 96\ \mathrm{KiB} = \mathbf{6.75\ \mathrm{GiB}}$，必触发 OOM。必须同时启用：① 纯理解质检调用 `disable_talker()` 卸掉发声侧省约 `10 GiB`；② 对 Thinker 主干启用 **`W4A16 Marlin`** 量化将权重压至约 `19.5 GiB`（余 `> 54 GiB` 稳扛并发），且因 Ampere `sm_80` 无原生 FP8 张量核而不应强启原生 FP8。
- **`q-e13-06`（`45 min` 播客秒级广告定位审题）**：`Audio Flamingo Next` 公开长窗上限约 `30 min` 需分段；`Qwen3.5-Omni` 面向长视频/小时级理解；闭源 `Gemini 1.5/2.5` 百万窗虽可一次装下 `45 min`（约 `86k` 音频 token），但“能装下全段”不等价于“具备秒级精确时间边界校准”，长程注意力稀释、RoPE 刻度与缺乏显式帧级强对齐监督均会导致时间戳漂移，须配实测定位 IoU 基准或外部声学分段校核。

</details>
