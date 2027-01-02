# 独立题解 · 第 14 章 · 全模态理解主干剖析（下）：端侧轻量、防遗忘隔离与单流演进

🌐 **简体中文** ｜ [English](../exercises_en/ex14_omni-thinker-architectures-part2.md)

> 本分册归属《卷七 · 独立习题解析卷》，对应主干正文 [第 14 章 · 全模态理解主干剖析（下）：端侧轻量、防遗忘隔离与单流演进](../chapters/25_omni-thinker-flagships-edge-selection.md)，收录全部 **11** 道零 GPU 习题（`E14-01`～`E14-11`），公式统一使用 `S14-k` 独立编号并经端侧标本与 `omni_lab.py` 实测核验。

| 题号 | 核心考点 | 难度 | CLI 路由 | 正文节 |
| :--- | :--- | :---: | :--- | :--- |
| [`E14-01`](#e14-01) | GLM-4-Voice `13:26` 交错调度与 175 bps 起播缓冲 | ★☆☆☆ | `E06-06` | §14.5 |
| [`E14-02`](#e14-02) | Step-Audio `2:3` 双码本谐频对齐与总码率核算 | ★★☆☆ | `E06-07` | §14.5 |
| [`E14-03`](#e14-03) | Code2Wav 严格因果上采样对比滑窗 DiT 前瞻等待 | ★★★★ | `E06-15` | §14.2 |
| [`E14-04`](#e14-04) | ARIA 自适应交错对比固定 `1:2` 交错稳健性 | ★★★★ | `E06-17` | §14.5 |
| [`E14-05`](#e14-05) | 多约束全模态架构选型审计（四类业务画像） | ★★★★ | `E06-18` | §14.8 |
| [`E14-06`](#e14-06) | MiniCPM-o 4.5 仓内配置流式切片与池化核验 | ★☆☆☆ | `V3-E14-06` | §14.2 |
| [`E14-07`](#e14-07) | Phi-4-Multimodal 仓内配置大词表端侧显存账单 | ★☆☆☆ | `V3-E14-07` | §14.3 |
| [`E14-08`](#e14-08) | Voxtral-Mini 3B 离线版 vs 4B 实时版配置 Diff | ★★☆☆ | `V3-E14-08` | §14.7 |
| [`E14-09`](#e14-09) | 端侧 3B/4B/8B INT4 vs BF16 体积与带宽解码上限 | ★★☆☆ | `V3-E14-09` | §14.4 |
| [`E14-10`](#e14-10) | MoLoRA 模态隔离低秩适配器零文本漂移验证 | ★★★☆ | `V3-E14-10` | §14.3 |
| [`E14-11`](#e14-11) | `head_dim=128` GQA 解耦 KV 算账（纯音 vs 视频） | ★★★★ | `V3-E14-11` | §14.8 |

### 正文章尾思考题 ↔ 本册 CLI 题解双向导航

| 正文思考题锚点 | 本册对应题解 | 对应关系与说明 |
| :---: | :---: | :--- |
| [`q-e14-01`](../chapters/25_omni-thinker-flagships-edge-selection.md#sec-25-1) | [`E14-06`](#e14-06) | 延伸 `MiniCPM-o 4.5` TDM 单秒总 token、`9.23 min` 与前瞻核查，见文末点拨 |
| [`q-e14-02`](../chapters/25_omni-thinker-flagships-edge-selection.md#sec-25-1) | [`E14-07`](#e14-07) / [`E14-10`](#e14-10) | 对应 `Phi-4` $\alpha/r = 2.0$ vs `AF3` $0.25$ 与两阶段隔离解冻，见文末点拨 |
| [`q-e14-03`](../chapters/25_omni-thinker-flagships-edge-selection.md#sec-25-1) | [`E14-08`](#e14-08) | 延伸 `Voxtral` 离线 `40 min`、实时 `750 / 8192` 滑窗与 `832 MiB` 上界，见文末点拨 |
| [`q-e14-04`](../chapters/25_omni-thinker-flagships-edge-selection.md#sec-25-1) | [`E14-10`](#e14-10) | 独立防语音税三条路线四维权衡题，详见文末点拨 |
| [`q-e14-05`](../chapters/25_omni-thinker-flagships-edge-selection.md#sec-25-1) | [`E14-09`](#e14-09)（关联） | 独立手机端侧 `3 GiB NPU + 12 GiB RAM` 架构拆账题，详见文末点拨 |
| [`q-e14-06`](../chapters/25_omni-thinker-flagships-edge-selection.md#sec-25-1) | [`E14-05`](#e14-05) | 对应十五强综合选型，三类项目首选方案与许可核查见文末点拨 |

---

<a id="e14-01"></a>

### E14-01：GLM-4-Voice `13:26` 交错调度与 175 bps 起播缓冲

**题型与难度**：纸笔推导与核验 · ★☆☆☆（Tier 1）｜**CLI**：`python3 scripts/omni_lab.py run E06-06 --trace`

**题干**：设 $f_r = 12.5\ \mathrm{Hz}, V_a = 16{,}384$，采用 `13:26` 交错处理 `26` 文本与 `52` 语音 token。求单码比特数、码率、总步数、第 10 个语音 token 全局步数及起播音频时长。

$$
B_{\mathrm{tok}} = \log_2 V_a, \qquad R_{\mathrm{bit}} = f_r B_{\mathrm{tok}}, \qquad s_{\mathrm{start}}(k) = N_{\mathrm{txt,1}} + k \tag{S14-1}
$$

式中，$B_{\mathrm{tok}}$ 为单码比特数，$R_{\mathrm{bit}}$ 为音频码率（`bps`），$s_{\mathrm{start}}(k)$ 为第 $k$ 个语音 token 所在的全局步数，$V_a = 16{,}384$ 为码表大小，$f_r = 12.5\ \mathrm{Hz}$ 为语音帧率，$N_{\mathrm{txt,1}} = 13$ 为首块文本数，$k = 10$ 为起播缓冲帧数。

<details>
<summary>展开详解与数值验算</summary>

单码 **`14 bits`**，码率 **`175.0 bps`**，总长 **`78`** 步；第 10 个语音 token 位于第 **`23`** 步，起播缓冲 **`800.0 ms`**（远小于整块 `2,080.0 ms`）。

</details>

**易错点**：误将整块 `26` 语音 token 当作起播门槛，忽略流式声码器凑齐 `10` 帧即可发声。

---

<a id="e14-02"></a>

### E14-02：Step-Audio `2:3` 双码本谐频对齐与总码率核算

**题型与难度**：纸笔推导与核验 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run E06-07 --trace`

**题干**：语言学流（精确 $50/3\ \mathrm{Hz}$ / 标称 `16.7 Hz`, $V_1 = 1{,}024$）与语义流（`25 Hz`, $V_2 = 4{,}096$）按 `2:3` 交错。求块周期与错位、标称合并速率，以及精确与标称总码率。

$$
T_{\mathrm{blk}} = \frac{2}{50/3} = \frac{3}{25} = 0.12\ \mathrm{s}, \qquad R_{\mathrm{tot}} = f_1 \log_2 V_1 + f_2 \log_2 V_2 \tag{S14-2}
$$

式中，$T_{\mathrm{blk}}$ 为交错块周期，$R_{\mathrm{tot}}$ 为双流合并总码率，$f_1, f_2$ 为两流帧率，$V_1, V_2$ 为各自码本大小。

<details>
<summary>展开详解与数值验算</summary>

两流块周期均为 **`120.0 ms`**，错位严格 **`0.0 ms`**；合并速率 **`41.7 tok/s`**；总码率精确 **`466.67 bps`**、标称 **`467.0 bps`**。

</details>

**易错点**：用舍入值 `16.7 Hz` 推算对齐周期，误以为存在累计漂移而忽略有理帧率 $50/3\ \mathrm{Hz}$。

---

<a id="e14-03"></a>

### E14-03：Code2Wav 严格因果上采样链对比滑窗 DiT 前瞻等待

**题型与难度**：声码器延迟核算 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run E06-15 --trace`

**题干**：核算 Code2Wav 将 `12.5 Hz` 经 `[8, 5, 4, 3]` 与 `[2, 2]` 上采样的总倍率、采样率与起播延迟；对比滑窗 DiT（块长 `24`、后看 `2` 块、前看 `1` 块，`50 Hz`）的感受野与首块等待。

$$
U_{\mathrm{tot}} = \prod_{i} s_i, \qquad f_s = f_r U_{\mathrm{tot}}, \qquad L_{\mathrm{DiT}} = \frac{(1 + B_{\mathrm{look}}) C_{\mathrm{blk}}}{f_{\mathrm{in}}} \tag{S14-3}
$$

式中，$U_{\mathrm{tot}}$ 为总上采样倍率，$s_i$ 为各级步幅，$f_s$ 为输出采样率，$f_r = 12.5\ \mathrm{Hz}$ 为码本帧率，$L_{\mathrm{DiT}}$ 为滑窗 DiT 首块等待，$B_{\mathrm{look}} = 1$ 为前瞻块数，$C_{\mathrm{blk}} = 24$ 为单块长度，$f_{\mathrm{in}} = 50\ \mathrm{Hz}$ 为输入帧率。

<details>
<summary>展开详解与数值验算</summary>

Code2Wav 总倍率 **`1,920×`**、输出 **`24,000.0 Hz`**、零前瞻首帧 **`80.0 ms`** 即播；滑窗 DiT 感受野 **`4`** 块，首块须等当前加前瞻共 **`48`** token（**`960.0 ms`**）。

</details>

**易错点**：计算滑窗 DiT 起播延迟时漏算 `1` 个前瞻块的阻塞等待，少算了整整 `480 ms`。

---

<a id="e14-04"></a>

### E14-04：ARIA 自适应交错对比固定 `1:2` 交错稳健性

**题型与难度**：调度不变量分析 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run E06-17 --trace`

**题干**：在数字密集流（`40` 文 / `50` 音，$R = 1.25$）与慢速抒情流（`20` 文 / `85` 音，$R = 4.25$）下，对比 ARIA 与固定 `1:2` 交错的超调量与句末语音长尾。

$$
\text{emit speech iff}\quad \frac{N_{\mathrm{sp}} + 1}{N_{\mathrm{txt}}} \le R_{\mathrm{global}}, \qquad \Delta_{\mathrm{over}} = \max\!\left(0,\ \frac{N_{\mathrm{sp}}}{N_{\mathrm{txt}}} - R_{\mathrm{global}}\right) \tag{S14-4}
$$

式中，$N_{\mathrm{sp}}, N_{\mathrm{txt}}$ 为已吐语音与文本数，$R_{\mathrm{global}}$ 为目标音文比，$\Delta_{\mathrm{over}}$ 为语音超调量。

<details>
<summary>展开详解与数值验算</summary>

数字流中 ARIA 超调 **`0.0`**，固定 `1:2` 超调 **`+0.75`**；慢速流中固定 `1:2` 句末堆积 **`47`** 帧语音长尾，ARIA 仅余 **`5`** 帧。

</details>

**易错点**：把固定 `1:2` 交错套用于高密度数字串或慢速朗读，触发严重语音抢跑或句末延迟堆积。

---

<a id="e14-05"></a>

### E14-05：多约束全模态架构选型审计

**题型与难度**：系统架构选型 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run E06-18 --trace`

**题干**：在 `MiniCPM-o-4.5`、`Qwen3-Omni-30B-A3B`、`Qwen3.5-Omni-Flash-API`、`Gemma-4-E4B` 与 `Qwen2.5-Omni-3B` 中，为①端侧笔记本（$\le 12\ \mathrm{GiB}, \le 500\ \mathrm{ms}$）、②单卡自托管（$\le 80\ \mathrm{GiB}, \le 250\ \mathrm{ms}$）、③10 小时分析（允许 API）与④端侧短指令转写（$\le 8\ \mathrm{GiB}$，仅文本）筛选唯一可行解。

$$
\mathcal{F} = \left\{m \in \mathcal{M} \;\middle|\; V_m \le V_{\max} \land \mathrm{TTFA}_m \le L_{\max} \land H_m \ge H_{\min} \land \mathrm{Lic}_m \land \mathrm{Spk}_m\right\} \tag{S14-5}
$$

式中，$\mathcal{F}$ 为可行模型集，$\mathcal{M}$ 为候选集，$V_m, \mathrm{TTFA}_m, H_m$ 为显存、首声延迟与时长上限，$V_{\max}, L_{\max}, H_{\min}$ 为业务约束门限，$\mathrm{Lic}_m, \mathrm{Spk}_m$ 为许可与发声条件。

<details>
<summary>展开详解与数值验算</summary>

逐关过滤得四画像唯一解：① **`MiniCPM-o-4.5`**；② **`Qwen3-Omni-30B-A3B`**；③ **`Qwen3.5-Omni-Flash-API`**；④ **`Gemma-4-E4B`**（`Qwen2.5-Omni-3B` 被 `650 ms` 延迟与非商许可双否决）。

</details>

**易错点**：仅按显存达标错选 `Qwen2.5-Omni-3B`，忽略延迟门槛与许可边界。

---

<a id="e14-06"></a>

### E14-06：MiniCPM-o 4.5 仓内配置流式切片与池化核验

**题型与难度**：端侧配置审计 · ★☆☆☆（Tier 1）｜**CLI**：`python3 scripts/omni_lab.py run V3-E14-06 --trace`

**题干**：解析 `05_minicpm_o_4_5_config.json`，提取 `audio_chunk_length`、`audio_pool_step`、音频编码层数与梅尔维数，核算每 `1 s` 切片输出的音频 token 数。

$$
N_{\mathrm{tok/s}} = \frac{f_{\mathrm{mel}}}{2 \cdot s_{\mathrm{pool}}} \cdot T_{\mathrm{chunk}} = \frac{100}{2 \times 5} \times 1.0 = 10 \tag{S14-6}
$$

式中，$N_{\mathrm{tok/s}}$ 为单切片输出音频 token 数，$f_{\mathrm{mel}} = 100\ \mathrm{Hz}$ 为梅尔帧率，$s_{\mathrm{pool}} = 5$ 为池化步长，$T_{\mathrm{chunk}} = 1.0\ \mathrm{s}$ 为切片时长。

<details>
<summary>展开详解与数值验算</summary>

标本实读 `24` 层、`80` 维梅尔编码器，经前端 `2×` 卷积与 `5×` 池化后每秒仅输出 **`10 tok/s`** 进入主干。

</details>

**易错点**：漏算 Whisper 前端第 2 层步幅 2 的卷积下采样，误算出 `20 tok/s`。

---

<a id="e14-07"></a>

### E14-07：Phi-4-Multimodal 仓内配置大词表端侧显存账单

**题型与难度**：端侧内存预算 · ★☆☆☆（Tier 1）｜**CLI**：`python3 scripts/omni_lab.py run V3-E14-07 --trace`

**题干**：解析 `06_phi4_multimodal_config.json`，核算 `vocab_size` 与 `hidden_size` 决定的词嵌入参数量（`M`）及 BF16 静态显存（`MiB`）。

$$
N_{\mathrm{emb}} = V d, \qquad M_{\mathrm{emb}}^{\mathrm{BF16}} = \frac{2 V d}{2^{20}}\ \mathrm{MiB} \tag{S14-7}
$$

式中，$N_{\mathrm{emb}}$ 为词嵌入参数量，$M_{\mathrm{emb}}^{\mathrm{BF16}}$ 为 BF16 静态显存，$V = 200{,}064$ 为词表规模，$d = 3{,}072$ 为隐藏维，BF16 每参 `2 B`。

<details>
<summary>展开详解与数值验算</summary>

实测词嵌入参数量 **`614.5966 M`**，BF16 静态显存占 **`1,172.25 MiB`**（约 `1.14 GiB`），凸显端侧大词表需配合分片或主机内存卸载。

</details>

**易错点**：用十进制 `10^6` 替代二进制 `2^20` 换算 `MiB`，产生约 `4.86%` 系统偏差。

---

<a id="e14-08"></a>

### E14-08：Voxtral-Mini 3B 离线版 vs 4B 实时版仓内配置 Diff

**题型与难度**：配置对拍 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run V3-E14-08 --trace`

**题干**：对比标本 `07_voxtral_mini_3b_2507_config.json` 与 `18_voxtral_mini_4b_realtime_2602_config.json` 的文本层数、音频头数、文本词表一致性与新增实时延迟字段。

$$
\Delta_{\mathrm{vox}} = \bigl(L_{\mathrm{txt}},\ H_{\mathrm{aud}},\ d_{\mathrm{delay}}\bigr)_{\mathrm{4B\text{-}RT}} - \bigl(L_{\mathrm{txt}},\ H_{\mathrm{aud}},\ 0\bigr)_{\mathrm{3B\text{-}Off}} \tag{S14-8}
$$

式中，$\Delta_{\mathrm{vox}}$ 为实时版相对离线版的结构差分，$L_{\mathrm{txt}}$ 为文本层数，$H_{\mathrm{aud}}$ 为音频注意力头数，$d_{\mathrm{delay}}$ 为延迟 token 控制项。

<details>
<summary>展开详解与数值验算</summary>

实测 4B 实时版将文本层数由 **`30`** 减为 **`26`** 压低单步耗时、音频头数由 **`20`** 增至 **`32`** 强化声学流编码，并新增 **`default_num_delay_tokens = 6`**，同时保持文本词表与 Tokenizer 完全一致。

</details>

**易错点**：误认为 4B 参数更多就一定更深，忽略实时版“减深加宽 + 显式延迟槽”的低延迟架构改造。

---

<a id="e14-09"></a>

### E14-09：端侧 3B、4B、8B 模型 INT4 vs BF16 体积与带宽解码上限

**题型与难度**：Roofline 带宽算账 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run V3-E14-09 --trace`

**题干**：在 `100 GB/s` 端侧内存带宽下（BF16 按 `2.0 B/参`、INT4 含组元数据按 `0.55 B/参`，CLI 采用十进制 `10^9 B` 计价），核算 `3B / 4B / 8B` 的权重体积与单路理论解码速度上限（`tok/s`），判断 `8B` INT4 能否装入 `8 GiB` 端侧内存。

$$
M_{\mathrm{wt}} = N_{\mathrm{param}} b_{\mathrm{eff}}, \qquad \mathrm{TPS}_{\max} = \frac{\mathrm{BW}}{M_{\mathrm{wt}}} \tag{S14-9}
$$

式中，$M_{\mathrm{wt}}$ 为权重体积，$\mathrm{TPS}_{\max}$ 为单路带宽解码上限，$N_{\mathrm{param}}$ 为参数量，$b_{\mathrm{eff}} \in \{2.0, 0.55\}\ \mathrm{B}$ 为单参有效字节数，$\mathrm{BW} = 100\ \mathrm{GB/s}$ 为访存带宽。

<details>
<summary>展开详解与数值验算</summary>

| 档位 | BF16 (`10^9 B`) | BF16 上限 (tok/s) | INT4 (`10^9 B`) | INT4 上限 (tok/s) |
| :--- | :---: | :---: | :---: | :---: |
| `3B` | `6.00`（`5.59 GiB`） | `16.67` | `1.65`（`1.54 GiB`） | `60.61` |
| `4B` | `8.00`（`7.45 GiB`） | `12.50` | `2.20`（`2.05 GiB`） | `45.45` |
| `8B` | `16.00`（`14.90 GiB`） | `6.25` | `4.40`（`4.10 GiB`） | `22.73` |

`8B` INT4 约占 `4.10 GiB < 8 GiB`，可顺利装入端侧内存并留足 KV 与音频前端余量。

</details>

**易错点**：按纯 `0.50 B/参` 估算 INT4，漏算分组缩放与零点元数据约 `+10%` 的额外体积。

---

<a id="e14-10"></a>

### E14-10：MoLoRA 模态隔离低秩适配器零文本漂移验证

**题型与难度**：前向门控验证 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run V3-E14-10 --trace`

**题干**：在 $d = 8, r = 2$、缩放 `1.0` 的 MoLoRA 层中，对文本样本置门控 $g = 0$、音频样本置 $g = 1$，验证冻结底座下文本最大输出漂移与音频分支适配改变量。

$$
\mathbf{y}_i = \mathbf{x}_i \mathbf{W}_{\mathrm{base}}^\top + g_i \frac{\alpha}{r}\,\mathbf{x}_i \mathbf{A}_{\mathrm{aud}}^\top \mathbf{B}_{\mathrm{aud}}^\top \tag{S14-10}
$$

式中，$\mathbf{x}_i, \mathbf{y}_i$ 为第 $i$ 个 token 的输入与输出向量，$\mathbf{W}_{\mathrm{base}}$ 为冻结底座权重，$\mathbf{A}_{\mathrm{aud}}, \mathbf{B}_{\mathrm{aud}}$ 为音频低秩适配器，$\alpha$ 为 LoRA 缩放分子，$r$ 为低秩秩数（本例 $\alpha/r = 1.0$），$g_i \in \{0, 1\}$ 为逐 token 模态开关。

<details>
<summary>展开详解与数值验算</summary>

实测文本分支最大输出漂移严格 **`0.0`**（零语音税），音频分支最大改变量 **`1.099702`**（正常激活）。

</details>

**易错点**：在图文音混排批中误用整批标量开关而非逐 token 门控掩码，导致同批文本提示词遭音频 LoRA 污染。

---

<a id="e14-11"></a>

### E14-11：`head_dim=128` GQA 解耦 KV 算账（10 分钟纯音 vs 叠视频）

**题型与难度**：显存容量建模 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run V3-E14-11 --trace`

**题干**：对 48 层、4 KV 头、解耦 `head_dim = 128`（BF16）主干，核算单 token KV 字节数、`10 min` 纯音频（`12.5 Hz`）KV 显存，以及叠加 `2 fps × 256` 视频后的总 KV 与膨胀倍率。

$$
B_{\mathrm{tok}} = 2 L n_{\mathrm{kv}} d_{\mathrm{head}} b, \qquad M_{\mathrm{tot}} = \bigl(f_a D + f_v K_v D\bigr) B_{\mathrm{tok}} \tag{S14-11}
$$

式中，$B_{\mathrm{tok}}$ 为单 token KV 字节数，$M_{\mathrm{tot}}$ 为总 KV 显存，$L = 48, n_{\mathrm{kv}} = 4, d_{\mathrm{head}} = 128, b = 2\ \mathrm{B}$ 为层数、键值头、头维与字节数，$f_a = 12.5\ \mathrm{Hz}, f_v = 2\ \mathrm{fps}, K_v = 256, D = 600\ \mathrm{s}$ 为音视频速率与时长。

<details>
<summary>展开详解与数值验算</summary>

单 token 占 **`98,304 B`**（`96 KiB`）；`10 min` 纯音 `7,500` token 仅占 **`703.125 MiB`**；叠加 `307,200` 视频 token 后总 KV 飙升至 **`28.8116 GiB`**，膨胀 **`41.96×`**。

</details>

**易错点**：忽视解耦声明的 `head_dim = 128` 而盲算 `hidden_size / n_h = 64`，把真实 KV 缓存足足低估一半。

---

## 正文章尾思考题补充点拨

<details>
<summary>展开正文章尾思考题补充点拨（变参与独立题手算要点）</summary>

- **`q-e14-01`（`MiniCPM-o 4.5` TDM 单秒预算与前瞻）**：① 音频帧率为 `100/(2×5) = 10 tok/s`，叠加 `1 Hz` 视觉 `query_num = 64`，单秒音视频净模态合计 **`74 tok/s`**（另计少量控制符）。② 原生窗 `max_position_embeddings = 40,960` 最多承载 $40{,}960 / 74 \approx 553.5\ \mathrm{s} \approx \mathbf{9.23\ \mathrm{min}}$ 连续音视频流。③ 因 `tts_config.s3_stream_prelook_size = 3` 需显式前瞻 `3` 个未来码元，按音频红线 3 不得宣称为“零前瞻严格因果流式”。
- **`q-e14-02`（`Phi-4-Multimodal` LoRA 缩放与两阶段隔离）**：`Phi-4` `speech_lora` 的 $\alpha/r = 640/320 = \mathbf{2.0}$，而 `AF3` `think/` LoRA 仅 $16/64 = \mathbf{0.25}$，前者缩放步长是后者的 **`8.0×`**。Stage 1 冻结主干且不动 $\text{LoRA}_A$、仅训练因果 Conformer 与投影器，可防初始声学噪声把大秩 LoRA 扭曲为低级滤波补丁；待特征对齐文本语义空间后，Stage 2 再反过来冻结编码器专训 $\text{LoRA}_A$。
- **`q-e14-03`（`Voxtral` 双标本对拍）**：① 离线版 `12.5 Hz` 下 `40 min` 占 `30,000 < 32,768` token，理论 `32K` 窗上限约 `43.7 min`（工程预留提示与输出口径约 **`40 min`**）。② 实时版编码器 `sliding_window = 750` 帧（`50 Hz`）对应 **`15.0 s`** 因果历史；主干 `sliding_window = 8192`（`12.5 Hz`）对应 **`655.36 s`**（`~10.9 min`），满窗 BF16 KV 封顶 $2\times 26\times 8\times 128\times 2\ \mathrm{B}\times 8{,}192 = \mathbf{832.0\ \mathrm{MiB}}$（单 token `104 KiB`）。③ 单步 `80 ms`，将延迟由 `480 ms` 压至 `240 ms` 应设 `num_delay_tokens = 240/80 = 3`。
- **`q-e14-04`（三条防语音税路线权衡）**：① 全参微调（`LLaMA-Omni`）：纯文本遗忘显著、需大量标注且重训全参，跨模态耦合上限高但破坏已有法务/代码底座；② 冻结底座 + 模态专属 `MoLoRA`（`Phi-4`）：纯文本严格 **`0%`** 遗忘、仅存轻量适配器、成本中等，跨模态深推理略逊全参联训；③ 冻结底座自生成分布对齐（`DeSTA2.5-Audio`）：零人工语音指令标注、遗忘压至约 `-3.57%`，依赖底座自身生成质量且上限受限于文本分布。
- **`q-e14-05`（手机 `3 GiB NPU + 12 GiB RAM` 拆账）**：`USM 6.25 tok/s` 压低序列长度与 KV 带宽瓶颈；`PLE` 把大词表逐层嵌入表卸载至 `12 GiB` 主机 CPU RAM，直接替 `3 GiB` NPU 腾出活跃计算显存；`MatFormer` 将小/中/大子网嵌套在同一份权重里，当 `15 min` 连续运行触发热节流时可零重载瞬时切入窄子网，无需像多份静态权重那样额外占闪存并承受切换抖动。
- **`q-e14-06`（三类项目选型与护栏）**：① 金融合规质检（`24 GiB`、`35 min`、JSON、零商险）：首选 **`Voxtral-Mini-3B`**（Apache-2.0、`40 min` 长窗 + 原生 JSON），护栏为切句校验与规则二次审计（仅限理解版，避开 NC 的 TTS 版）；② 便携翻译耳机（`< 3 GiB`、`< 100 ms`）：首选 **`LFM3-Audio-2B`**（全因果 `50 ms` TTFT）或 `Gemma 3n/4` 轻量档，须核查 `LFM Open License v1.0` 年营收条款并保持声码层 FP16/BF16；③ 座舱多模态打断助手：首选 **`MiniCPM-o 4.5`**（`10 Hz + 1 Hz` TDM 全双工），配 AEC 回声消除、方言微调与打断阈值标定。

</details>
