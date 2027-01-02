# 独立题解 · 第 12 章 · 全模态主干底层机制

🌐 **简体中文** ｜ [English](../exercises_en/ex12_omni-backbone-tmrope-deltanet.md)

> 本分册归属《卷七 · 独立习题解析卷》，对应 [第 12 章 · 全模态主干底层机制](../chapters/18_omni-backbone-multicodebook-tmrope.md)，收录全部 **12** 道零 GPU 习题（`E12-01`～`E12-12`），公式采用 `S12-k` 独立编号并经 `omni_lab.py` 实跑核验。

| 题号 | 核心考点 | 难度 | CLI 路由 | 正文节 |
| :--- | :--- | :---: | :--- | :--- |
| [`E12-01`](#e12-01) | 多流自回归步数与首帧延迟 | ★☆☆☆ | `E06-01` | §12.1 |
| [`E12-02`](#e12-02) | 广义延迟偏移与 Moshi 对比 | ★☆☆☆ | `E06-02` | §12.1 |
| [`E12-03`](#e12-03) | 并行独立假设互信息下界 | ★★☆☆ | `E06-03` | §12.1 |
| [`E12-04`](#e12-04) | 3D TMRoPE 正交与平移不变 | ★★★☆ | `E06-10` | §12.3 |
| [`E12-05`](#e12-05) | 40 ms 时钟 2 s 音视频对齐 | ★★★☆ | `E06-11` | §12.3 |
| [`E12-06`](#e12-06) | Thinker/Talker/AuT 显存账 | ★★★☆ | `E06-12` | §12.2 |
| [`E12-07`](#e12-07) | Top-k MoE 均衡损失界限 | ★★★★ | `E06-13` | §12.4 |
| [`E12-08`](#e12-08) | DeltaNet 擦写与 256k 省显存 | ★★★★ | `E06-16` | §12.5 |
| [`E12-09`](#e12-09) | BBPE 词表偏移与分域掩码 | ★★☆☆ | `V3-E12-09` | §12.2 |
| [`E12-10`](#e12-10) | 交错 TMRoPE 波长与多轮起点 | ★★★☆ | `V3-E12-10` | §12.3 |
| [`E12-11`](#e12-11) | DeltaNet 擦写与 WY 块等价 | ★★★☆ | `V3-E12-11` | §12.5 |
| [`E12-12`](#e12-12) | MoE 90:10 跨模态坍塌诊断 | ★★★☆ | `V3-E12-12` | §12.4 |

### 正文章尾思考题 ↔ 本册 CLI 题解双向导航

| 正文思考题锚点 | 本册对应题解 | 对应关系与说明 |
| :---: | :---: | :--- |
| [`q-e12-01`](../chapters/18_omni-backbone-multicodebook-tmrope.md#sec-18-1) | [`E12-01`](#e12-01)（关联） | 独立前端形状题（`6.0 s` 多前端进入 Thinker 形状），见文末点拨 |
| [`q-e12-02`](../chapters/18_omni-backbone-multicodebook-tmrope.md#sec-18-1) | [`E12-09`](#e12-09) | 同公式不同参数（`(q=5, k=100)` 与 `156,080` 反解），见文末点拨 |
| [`q-e12-03`](../chapters/18_omni-backbone-multicodebook-tmrope.md#sec-18-1) | [`E12-06`](#e12-06)（关联） | 对应 `head_dim = 128` 10 分钟 KV 账与盲除偏差，见文末点拨 |
| [`q-e12-04`](../chapters/18_omni-backbone-multicodebook-tmrope.md#sec-18-1) | [`E12-04`](#e12-04) / [`E12-10`](#e12-10) | 完全对应连续 `6.40 s` vs 交错 `112.52 h / 108.19 h` 与 1D 退化 |
| [`q-e12-05`](../chapters/18_omni-backbone-multicodebook-tmrope.md#sec-18-1) | [`E12-10`](#e12-10) | 对应多轮单射推进，`0.4 s` `16×16` 撞车坐标对比见文末点拨 |
| [`q-e12-06`](../chapters/18_omni-backbone-multicodebook-tmrope.md#sec-18-1) | [`E12-12`](#e12-12) | 对应 90:10 坍塌，动态偏置不污染主梯度说明见文末点拨 |
| [`q-e12-07`](../chapters/18_omni-backbone-multicodebook-tmrope.md#sec-18-1) | [`E12-08`](#e12-08) / [`E12-11`](#e12-11) | 覆盖 DeltaNet 覆写，`96 MiB/路` 与 `32` 路总显存见文末点拨 |
| [`q-e12-08`](../chapters/18_omni-backbone-multicodebook-tmrope.md#sec-18-1) | [`E12-05`](#e12-05) / [`E12-08`](#e12-08) | 独立变参推演（`4.0 s` 音 + `8` 帧视 9 级走查），详见文末点拨 |

---

<a id="e12-01"></a>

### E12-01：多流自回归步数、注意力开销与首帧延迟

**题型与难度**：纸笔推导与核验 · ★☆☆☆（Tier 1）｜**CLI**：`python3 scripts/omni_lab.py run E06-01 --trace`

**题干**：给定 $D = 8\ \mathrm{s}$、$f_r = 12.5\ \mathrm{Hz}$（$T_a = 100$ 帧）、$Q = 8$ 层码本，核算展平、并行、线性延迟（$\Delta_q = q - 1$）与 RQ-Transformer（$\Delta_{\mathrm{ac}} = 1$）的全局步数 $S$、含对角线因果注意力对数与首帧完整延迟。

$$
N_{\mathrm{pairs}}(S) = \frac{S(S+1)}{2}, \qquad L_{\mathrm{first}} = (1 + \Delta_Q)\,\Delta t \tag{S12-1}
$$

式中，$N_{\mathrm{pairs}}(S)$ 为因果注意力对数，$S$ 为全局步数，$L_{\mathrm{first}}$ 为首帧完整延迟，$\Delta_Q$ 为末层偏移，$\Delta t = 80.0\ \mathrm{ms}$ 为单帧跨度。

<details>
<summary>展开详解与数值验算</summary>

展平 $S = 800$（`320,400` 对，`80.0 ms`）；并行与 RQ 主干 $S = 100$（`5,050` 对，`80.0 / 160.0 ms`）；线性延迟 $S = 107$（`5,778` 对，占展平 `0.018034` 约 `1.80%`，延迟 `640.0 ms`）。

</details>

**易错点**：计算线性延迟首帧延迟时常误算为 $7 \times 80 = 560\ \mathrm{ms}$，漏计首帧自身占用的第 1 步。

---

<a id="e12-02"></a>

### E12-02：广义延迟偏移帧内因果与 Moshi 延迟对比

**题型与难度**：纸笔推导与填空核验 · ★☆☆☆（Tier 1，填空 `E06-02`）｜**CLI**：`python3 scripts/omni_lab.py run E06-02 --trace` ｜ **填空验收**：`python3 scripts/omni_lab.py check E06-02`

**题干**：设 $Q = 8, f_r = 12.5\ \mathrm{Hz}$，核验线性延迟与 Moshi 延迟 $\boldsymbol{\Delta} = (0, \Delta_{\mathrm{ac}}, \dots, \Delta_{\mathrm{ac}})$ 的帧内有序因果覆盖数与 $\Delta_{\mathrm{ac}} \in \{1, 2\}$ 首帧延迟；写出 $T_a = 4, Q = 4$ 线性延迟网格形状与零基步 $s = 3$ 帧号。

$$
t + \Delta_{q_1} < t + \Delta_{q_2} \iff \Delta_{q_1} < \Delta_{q_2}, \qquad t_q(s) = s - \Delta_q \tag{S12-2}
$$

式中，$t$ 为帧号，$\Delta_q$ 为第 $q$ 层延迟偏移，$s$ 为零基步号，$t_q(s)$ 为步 $s$ 对应第 $q$ 层码本的帧索引。

<details>
<summary>展开详解与数值验算</summary>

$Q = 8$ 共 `28` 对：线性延迟全覆 `28` 对（`640.0 ms`）；Moshi 时间主干覆 `7` 对（余 `21` 对由 Depth 展开），$\Delta_{\mathrm{ac}} = 1/2$ 延迟 `160.0 / 240.0 ms`。$T_a = 4, Q = 4$ 网格 `7 × 4`，`s = 3` 帧号 `[3, 2, 1, 0]`。

</details>

**易错点**：误判 Moshi 破坏链式法则，忽略其帧内 Depth Transformer 补全了其余 21 对因果依赖。

---

<a id="e12-03"></a>

### E12-03：并行条件独立假设的不可消除互信息下界

**题型与难度**：信息论手算 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run E06-03 --trace`

**题干**：设 $P(0,0) = P(1,1) = 0.45$、$P(0,1) = P(1,0) = 0.05$，求联合熵、精确困惑度、并行头最小交叉熵与困惑度、不可消除 KL 下界（比特）及困惑度膨胀倍率。

$$
\min_{Q_1, Q_2} H(P, Q_1 Q_2) - H(P) = D_{\mathrm{KL}}(P \,\|\, P_1 P_2) = I(C_1; C_2) \tag{S12-3}
$$

式中，$P$ 为真实联合分布，$Q_1, Q_2$ 为并行预测边缘分布，$P_1, P_2$ 为真实边缘分布，$I(C_1; C_2)$ 为两层码本互信息。

<details>
<summary>展开详解与数值验算</summary>

精确联合熵 $H(P) = 1.018230\ \mathrm{nats}$（$\mathrm{PPL} = 2.7683$）；并行最小交叉熵 $2 \ln 2 = 1.386294\ \mathrm{nats}$（$\mathrm{PPL} = 4.0000$）；不可消除 KL 下界为 `0.368064 nats` = **`0.531004 bits`**，困惑度膨胀 **`1.4449×`**。

</details>

**易错点**：直接把自然对数 `nats` 报告为比特数，忘记除以 $\ln 2 \approx 0.693147$。

---

<a id="e12-04"></a>

### E12-04：3D TMRoPE `[16, 24, 24]` 正交性、一维退化与三维平移不变

**题型与难度**：矩阵旋转与填空核验 · ★★★☆（Tier 3，填空 `E06-10`）｜**CLI**：`python3 scripts/omni_lab.py run E06-10 --trace` ｜ **填空验收**：`python3 scripts/omni_lab.py check E06-10`

**题干**：对 $d_k = 128$ 单头向量施加 `[16, 24, 24]` 三维旋转，验证 `(37, 37, 37)` 与 1D RoPE(37) 退化误差、旋转保模误差，以及 `(10, 2, 3)` 与 `(25, 5, 1)` 同平移 `(+15, +4, +7)` 后的内积误差。

$$
\bigl(\mathbf{R}(\mathbf{p}_1 + \boldsymbol{\delta})\mathbf{q}\bigr)^\top \bigl(\mathbf{R}(\mathbf{p}_2 + \boldsymbol{\delta})\mathbf{k}\bigr) = \mathbf{q}^\top \mathbf{R}(\mathbf{p}_2 - \mathbf{p}_1)\mathbf{k} \tag{S12-4}
$$

式中，$\mathbf{R}(\mathbf{p})$ 为 64 组 $2 \times 2$ 正交旋转块，$\mathbf{p}_1, \mathbf{p}_2$ 为三维坐标，$\boldsymbol{\delta}$ 为公共平移，$\mathbf{q}, \mathbf{k}$ 为查询与键向量。

<details>
<summary>展开详解与数值验算</summary>

`16 + 24 + 24 = 64` 对频率对应 1D RoPE，`(37, 37, 37)` 退化误差与范数误差均严格 **`0.0`**；三维同步平移内积误差达到机器精度级（$< 10^{-12}$），仅依赖相对位移 `(15, 3, -2)`。

</details>

**易错点**：把通道对数 `[16, 24, 24]` 误当标量维度数去切分 `128` 维向量，导致后半段 64 维漏旋转。

---

<a id="e12-05"></a>

### E12-05：40 ms 物理时钟 2 秒音视频交错分块对齐

**题型与难度**：时序索引核算 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run E06-11 --trace`

**题干**：`4.0 s` 音视频含 `25 Hz` 音频与 `2 fps`、`16 × 16` 视频，按 `2.0 s` 块先视后音排布，时钟刻度 `40.0 ms`。求总块数与两模态 token 数、$t_c = 1.0\ \mathrm{s}$ 的时钟刻度与 1D 鸿沟，以及全段峰值 1D 鸿沟与最大 TMRoPE 错位。

$$
p_t(t_c) = \left\lfloor \frac{t_c}{\Delta_{\mathrm{clk}}} \right\rfloor, \qquad \Delta_{\mathrm{1D}}(t_c) = i_{\mathrm{aud}}(t_c) - i_{\mathrm{vid}}(t_c) \tag{S12-5}
$$

式中，$p_t(t_c)$ 为时刻 $t_c$ 的物理时钟刻度，$\Delta_{\mathrm{clk}} = 0.04\ \mathrm{s}$ 为时钟步长，$\Delta_{\mathrm{1D}}(t_c)$ 为一维序列位置差，$i_{\mathrm{aud}}, i_{\mathrm{vid}}$ 为展平下标。

<details>
<summary>展开详解与数值验算</summary>

全段 `2` 块、`100` 音频与 `2,048` 视频 token（每块 `1,024` 视 + `50` 音）。$t_c = 1.0\ \mathrm{s}$ 刻度 $p_t = 25$，1D 鸿沟 **`537`** 格；块首峰值鸿沟 **`1,024`** 格，TMRoPE 错位恒为 **`0`**。

</details>

**易错点**：漏乘视频帧率 `2 fps`，把单块 `2 s` 视频长度误算为 `512` 而非 `1,024`。

---

<a id="e12-06"></a>

### E12-06：双系统 Thinker、Talker 与流式编码器 KV 显存账本

**题型与难度**：显存容量核算 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run E06-12 --trace`

**题干**：单并发 BF16 部署 Thinker（48L, $n_{\mathrm{kv}} = 4, d_k = 128$, `16 tok/s`）、Talker（24L, $n_{\mathrm{kv}} = 4, d_k = 128$, `8 tok/s`）与 AuT（32L, $n_{\mathrm{kv}} = 16, d_k = 80$, 固定 `100` 帧滑窗）。求 `1 / 10 / 60 min` 总 KV 及 `60 min` 占比。

$$
B_{\mathrm{tok}} = 2 L n_{\mathrm{kv}} d_k b, \qquad \mathrm{VRAM}_{\mathrm{KV}}(T) = \bigl(B_{\mathrm{tok}}^{\mathrm{th}} r_{\mathrm{th}} + B_{\mathrm{tok}}^{\mathrm{tk}} r_{\mathrm{tk}}\bigr) T + M_{\mathrm{enc}}^{\mathrm{win}} \tag{S12-6}
$$

式中，$B_{\mathrm{tok}}$ 为单 token KV 字节数，$L, n_{\mathrm{kv}}, d_k$ 为层数、键值头与头维，$b = 2\ \mathrm{B}$ 为 BF16 字节数，$r_{\mathrm{th}}, r_{\mathrm{tk}}$ 为两路吞吐速率，$T$ 为时长，$M_{\mathrm{enc}}^{\mathrm{win}}$ 为流式编码器恒定滑窗缓存。

<details>
<summary>展开详解与数值验算</summary>

Thinker `96 KiB/tok`、Talker `48 KiB/tok`（共 `112.5 MiB/min`），AuT 滑窗恒占 `15.62 MiB`。`1 / 10 / 60 min` 总 KV 为 **`128.12 MiB` / `1,140.62 MiB` / `6.6071 GiB`**（60 min 占比 `79.82% / 19.95% / 0.23%`）；权重 `65.7514 GiB`，80 GiB 卡余 `14.2486 GiB`。

</details>

**易错点**：将流式编码器的固定滑窗缓存按 60 分钟线性累加，严重高估前端显存。

---

<a id="e12-07"></a>

### E12-07：稀疏 Top-k MoE 路由器前向与负载均衡损失界限

**题型与难度**：推导与反例分析 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run E06-13 --trace`

**题干**：$E = 8, k = 1, N = 8$ 玩具 MoE 中，验证均匀路由 $\mathcal{L}_{\mathrm{aux}}$、单专家塌缩上界、低于 `1.0` 的反例及局部重归一化权重和误差。

$$
\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e P_e, \qquad \tilde{w}_{i,e} = \frac{p_{i,e}}{\sum_{j \in \mathcal{S}_i} p_{i,j}} \tag{S12-7}
$$

式中，$E$ 为专家总数，$f_e$ 为硬派发频率，$P_e$ 为软概率均值，$p_{i,e}$ 为样本 $i$ 对专家 $e$ 的路由概率，$\mathcal{S}_i$ 为 Top-$k$ 专家集合，$\tilde{w}_{i,e}$ 为重归一化路由权重。

<details>
<summary>展开详解与数值验算</summary>

均匀派发时 $f_e = P_e = 1/8$ 得 **`1.0`**；单专家塌缩极限为 **`8.0`**；前 4 专家微弱胜出而软概率近乎平坦的反例实测得 **`0.408`**；重归一化权重和误差严格为 **`0.0`**。

</details>

**易错点**：误将 `1.0` 视为 $\mathcal{L}_{\mathrm{aux}}$ 数学全局下界，忽略硬计数 $f_e$ 与软概率 $P_e$ 解耦导致的次优退化点。

---

<a id="e12-08"></a>

### E12-08：Gated DeltaNet 擦写恒等式与 256k 混合显存削减

**题型与难度**：推导与填空核验 · ★★★★（Tier 4，填空 `E06-16`）｜**CLI**：`python3 scripts/omni_lab.py run E06-16 --trace` ｜ **填空验收**：`python3 scripts/omni_lab.py check E06-16`

**题干**：验证 $\alpha_t = 0.9, \beta_t = 0.7$ 两式等价性；单位键 $\mathbf{k} = [0.6, 0.8, 0, 0]^\top$、$\mathbf{v}_{\mathrm{old}} = [2, -1, 3, 0.5]^\top$ 覆写 $\mathbf{v}_{\mathrm{new}} = [-0.5, 4, 1, -2]^\top$ 下对比加性与 DeltaNet 误差；算 48L（$n_{\mathrm{kv}} = 4, d_k = 128$, BF16）在 `256k` 下 `3:1` 混合（12L GQA + 36L FP32 态）的省显存率。

$$
\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1}(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top = \alpha_t \mathbf{S}_{t-1} + \beta_t\bigl(\mathbf{v}_t - \alpha_t \mathbf{S}_{t-1}\mathbf{k}_t\bigr)\mathbf{k}_t^\top \tag{S12-8}
$$

式中，$\mathbf{S}_t$ 为第 $t$ 步线性状态矩阵，$\alpha_t, \beta_t$ 为遗忘门与写入步长，$\mathbf{k}_t, \mathbf{v}_t$ 为单位键与值向量，$\mathbf{I}$ 为单位阵。

<details>
<summary>展开详解与数值验算</summary>

等价误差为机器精度级（$< 10^{-12}$）；加性回读误差 **`3.774917`**，DeltaNet 误差为机器精度级（$< 10^{-12}$）。全 48L GQA 占 **`24.0000 GiB`**，`3:1` 混合占 **`6.0352 GiB`**，节省 **`74.85%`**。

</details>

**易错点**：忽略 36 层 FP32 线性状态仅占恒定 `36.00 MiB`（不随 `256k` 长度增长），或误把 FP32 按 2 字节计算。

---

<a id="e12-09"></a>

### E12-09：BBPE 多模态词表偏移拼接与分域掩码 Softmax

**题型与难度**：离散编码与稳定性 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run V3-E12-09 --trace`

**题干**：在 $V_{\mathrm{txt}} = 151{,}936, Q = 8, V_a = 2{,}048$ 下，求总词表大小与 `(q = 3, k = 42)` 的全局 ID 并逆解码，验证分域掩码下非活跃域概率与活跃域概率和。

$$
g(q, k) = V_{\mathrm{txt}} + q V_a + k, \qquad q = \left\lfloor \frac{g - V_{\mathrm{txt}}}{V_a} \right\rfloor, \qquad k = (g - V_{\mathrm{txt}}) \bmod V_a \tag{S12-9}
$$

式中，$g$ 为全局词表 ID，$V_{\mathrm{txt}}$ 为文本词表基址，$V_a$ 为单层音频码本大小，$q$ 为零基码本层号，$k$ 为层内码字号。

<details>
<summary>展开详解与数值验算</summary>

总词表 **`168,320`**；`151,936 + 3 × 2,048 + 42 =` **`158,122`**，逆解还原 `["audio", 3, 42]`。分域掩码仅在活跃域减 $z_{\max}$，非活跃域最大概率严格 **`0.0`**，活跃域和 **`1.0`**。

</details>

**易错点**：对全词表取 $z_{\max}$ 时未先屏蔽非活跃域，导致非活跃域大 logit 使活跃域指数下溢。

---

<a id="e12-10"></a>

### E12-10：交错 3D TMRoPE 波长刻度与多轮单射推进

**题型与难度**：旋转周期分析 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run V3-E12-10 --trace`

**题干**：在 $\theta_{\mathrm{base}} = 10^6, d_k = 128$ 下，对比连续分块 `[16, 24, 24]` 按 Qwen2.5-Omni **`25 Hz`（`0.04 s/tick`）** 计得的最大时间波长，与交错 `[24, 20, 20]` 按 **`12.5 Hz`（`0.08 s/tick`）** 及 **`13 Hz`** 计得的最大时间波长，并求上轮最大坐标 `(12, 8, 5)` 后的下轮单射起点。

$$
\lambda_i = 2\pi \theta_{\mathrm{base}}^{2i/d_k}, \qquad T_{\max} = \frac{\lambda_{i_{\max}}}{f_r}, \qquad p_0^{(\mathrm{next})} = 1 + \max_{(t,h,w)}\max(t, h, w) \tag{S12-10}
$$

式中，$\lambda_i$ 为第 $i$ 组旋转对的步长周期，$i_{\max}$ 为时间轴最高通道下标，$T_{\max}$ 为最大无折返时间波长，$f_r$ 为时间轴刻度频率，$p_0^{(\mathrm{next})}$ 为下轮三轴统一起点。

<details>
<summary>展开详解与数值验算</summary>

连续分块 `[16, 24, 24]` 困在 $i_{\max} = 15$（$\lambda_{15} \approx 160.1149$ ticks），按 Qwen2.5-Omni **`25 Hz`（`0.04 s/tick`）** 计得最大时间波长仅 **`6.4046 s`**；交错 `[24, 20, 20]` 延伸至 $i_{\max} = 63$（$\lambda_{63} \approx 5{,}063{,}255.79$ steps），按 **`12.5 Hz`（`0.08 s/tick`）** 计得 **`112.5168 h`**，按 **`13 Hz`** 计得 **`108.1892 h`**。上轮三轴最大值为 `12`，故下轮单射起点为 **`13`**。

</details>

**易错点**：跨轮只取 `1 + max(t)` 而不取三轴最大值 `1 + max(t, h, w)`，导致高分辨率图像宽/高索引与下轮文本撞车。

---

<a id="e12-11"></a>

### E12-11：Gated DeltaNet 定向擦写与 WY 块并行精确等价

**题型与难度**：状态更新与块并行验证 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run V3-E12-11 --trace`

**题干**：已知 $\mathbf{S}_0 = [10, 0]$、单位键 $\mathbf{k} = [0.6, 0.8]^\top$、目标值 $v = 10$（$\alpha = \beta = 1$），手算 $\mathbf{S}_1$ 与验读 $\mathbf{S}_1 \mathbf{k}$，核验 WY 块并行与串行递推误差。

$$
\mathbf{S}_1 = \mathbf{S}_0 + \bigl(v - \mathbf{S}_0 \mathbf{k}\bigr)\mathbf{k}^\top, \qquad \mathbf{S}_1 \mathbf{k} = \mathbf{S}_0 \mathbf{k} + (v - \mathbf{S}_0 \mathbf{k})\|\mathbf{k}\|_2^2 = v \tag{S12-11}
$$

式中，$\mathbf{S}_0, \mathbf{S}_1$ 为更新前后状态向量，$\mathbf{k}$ 为单位键，$v$ 为目标标量，$\|\mathbf{k}\|_2^2 = 1$ 保证单步精确覆写。

<details>
<summary>展开详解与数值验算</summary>

旧读出 $\mathbf{S}_0 \mathbf{k} = 6.0$，残差 $4.0$，故 $\mathbf{S}_1 = [10, 0] + 4.0[0.6, 0.8] =$ **`[12.4, 3.2]`**，验读 **`10.0`**。WY 块并行最大输出误差与状态误差均达到机器精度级（$< 10^{-12}$），与串行严格等价。

</details>

**易错点**：未对键向量做 $L_2$ 归一化直接套用 Delta 规则，导致 $\|\mathbf{k}\|_2^2 \ne 1$ 引发状态振荡。

---

<a id="e12-12"></a>

### E12-12：稀疏 MoE 跨模态负载均衡双病灶（90:10 坍塌）

**题型与难度**：跨模态路由诊断 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run V3-E12-12 --trace`

**题干**：$E = 4$ 专家收 `90` 个均匀视觉与 `10` 个全塌专家 0 的文本 token（$P_{\mathrm{txt}} = [0.90, 0.04, 0.03, 0.03]$），对比全局损失、视觉子损与文本子损。

$$
\mathcal{L}_{\mathrm{global}} = E \sum_{e=1}^{E} f_e^{\mathrm{all}} P_e^{\mathrm{all}}, \qquad \mathcal{L}_{\mathrm{mod}} = \sum_{m \in \{\mathrm{vis},\, \mathrm{txt}\}} E \sum_{e=1}^{E} f_e^{(m)} P_e^{(m)} \tag{S12-12}
$$

式中，$\mathcal{L}_{\mathrm{global}}$ 与 $\mathcal{L}_{\mathrm{mod}}$ 为全局与分模态均衡损失，$E$ 为专家数，$f_e^{\mathrm{all}}, P_e^{\mathrm{all}}$ 为混合统计量，$f_e^{(m)}, P_e^{(m)}$ 为单模态独立统计量。

<details>
<summary>展开详解与数值验算</summary>

混合统计得 $\mathcal{L}_{\mathrm{global}} =$ **`1.026`**（伪装健康）；分模态拆分后视觉子损 **`1.0`**，而文本子损高达 **`3.60`**（超全局值 `3.5×`，两者之和 `4.60`），暴露文本坍塌。

</details>

**易错点**：只监控全批全局均衡损失而未按音/视/文分模态统计专家利用率，放任低占比文本模态路由死锁。

---

## 正文章尾思考题补充点拨

<details>
<summary>展开正文章尾思考题补充点拨（变参与独立题手算要点）</summary>

- **`q-e12-01`（`6.0 s` 多帧率前端形状与两套基线）**：`6.0 s` 音频 `100 Hz` 梅尔谱共 `600` 帧。`Whisper-v3 (50 Hz) + 2×` 输出 `150` 步（`25 Hz`）；`AuT 8× / 16×` 依次输出 `75` 步（`12.5 Hz`）与 `37` 或 `38` 步（`6.25 Hz`）；`MiMo-Audio`（`25 Hz × 8-RVQ, P = 4`）聚合为 `37` 或 `38` 块（每块 `32` 码字）。注意 `1,024×` 是相对全展平 `200 tok/s`（$32^2 = 1{,}024$），相对 `25 Hz` 帧级压缩比仅为 $P^2 = \mathbf{16\times}$。
- **`q-e12-02`（BBPE 偏移变参手算）**：$(q=5, k=100)$ 对应全局 ID 为 $151{,}936 + 5\times 2{,}048 + 100 = \mathbf{162{,}276}$；`156,080` 减基址得 `4,144 = 2 × 2,048 + 48`，反解回 **`("audio", q = 2, k = 48)`**。分域掩码必须先屏蔽非活跃域再求活跃域 $z_{\max}$，否则非活跃域超大 logit 会使活跃域全部指数下溢为 `0/0`。
- **`q-e12-03`（`head_dim = 128` 10 分钟 KV 账）**：单 token KV 为 $2\times 48\times 4\times 128\times 2\ \mathrm{B} = \mathbf{96\ \mathrm{KiB}}$；10 分钟纯音 `7,500` token 占 **`703.125 MiB`**，叠 `2 fps × 256`（`307,200` 视 token）后总 KV 达 **`28.8116 GiB`**；盲除 `hidden_size/32 = 64` 会把单价与总显存全部低估 **`50%`**（与 `E14-11` 同口径）。
- **`q-e12-05`（`0.4 s` `16×16` 视频多轮撞车反例）**：`0.4 s` 视频时间轴最大 $t_{\mathrm{clk}} = 5$（`12.5 Hz`）或 `10`（`25 Hz`），而空间坐标 $h, w \in \{0,\dots,15\}$ 最大达 `15`。若误取 $1 + \max(t_{\mathrm{clk}})$ 起步，下轮前 5 文本词的 $(p, p, p)$ 会落入 `6..10` 或 `11..15`，与上轮视频的 $h, w$ 空间索引直接重叠；按式 `(12-11)` 取 $1 + \max(t, h, w) = \mathbf{16}$ 起始（`16..20`）方可严格单射防撞车。
- **`q-e12-06`（无辅助损失动态偏置为何不污染主梯度）**：动态偏置 $b_e$ 仅加在门控选路打分 $s_{i,e} + b_e$ 上决定 Top-$k$ 集合成员，不参与加权求和权重 $\tilde{w}_{i,e}$ 的计算，且按步长微调 $b_e$ 与主任务反向传播解耦，因此避免辅助损失与语言建模损失争抢梯度方向。
- **`q-e12-07`（`96 MiB/路` SSOT 核算）**：32 层 `3:1` 混合含 `24` 层 DeltaNet；每层 BF16 状态占 $16\times 128\times 128\times 2\ \mathrm{B} = \mathbf{512\ \mathrm{KiB}}$（`0.50 MiB`），24 层单快照占 **`12.0 MiB`**，每路保存 `8` 份环形快照共 **`96.0 MiB/路`**，32 路并发总状态显存仅 **`3.00 GiB`**（不随上下文长度增长）。
- **`q-e12-08`（`4.0 s` 音 + `8` 帧视 9 级走查变参推演）**：`L1` 梅尔谱 `(1, 128, 400)`；`L2` 音频 `(1, 50, 1280)`、视觉 `(8, 64, 1280)`；`L3` 音频 `(1, 50, 2048)`、视觉 `(1, 512, 2048)`；`L4` 拼 `16` 系统词 + `50` 音 + `512` 视 + `8` 控制符得 **`(1, 586, 2048)`**；`L5` 净模态记账下第 `2.0 s` 画面与第 `25` 音频帧同锁 $t_{\mathrm{clk}} = 16 + 25 = \mathbf{41}$；全 48L GQA KV 增量 `586 × 96 KiB ≈ 54.94 MiB`，`3:1` 混合降至 `13.73 MiB` + 线性定长态。

</details>
