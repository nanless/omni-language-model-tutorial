# 配套题解 · 第 23 章 · 双轨音频数据清洗流水线与全模态预训练

🌐 **简体中文** ｜ [English](../exercises_en/ex23_data-pipelines-omni-pretraining.md)

> 本分册归属《卷七》，为 [第 23 章](../chapters/20_data-pipelines-scaling-omni-pretraining.md) 的配套纯题解，收录全部 **11** 道零 GPU 练习（`E23-01`～`E23-11`），与章尾 [`q-e23-01`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1)～[`q-e23-08`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1) 逐项对应（独立分布式思考题详答见文末补充点拨）。统一复现入口：`python3 scripts/omni_lab.py run <CLI_ID> --trace`。

| 题号 | 难度与题型 | CLI ID | 正文思考题 | 核心能力 |
|---|---|---|---|---|
| [`E23-01`](#e23-01) | T1 · 手算+复核 | `E11-01` | [`q-e23-01`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1) | 信息密度、缩放律与 SALAD 前向 KL |
| [`E23-02`](#e23-02) | T2 · 手算+填空 | `E11-02` | [`q-e23-02`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1) | Emilia `S1–S6` 清洗漏斗与 DNSMOS 误删 |
| [`E23-03`](#e23-03) | T2 · 手算+填空 | `E11-03` | [`q-e23-03`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1) | 4-Gram Jaccard 与 MinHash LSH 碰撞 |
| [`E23-04`](#e23-04) | T2 · 手算+复核 | `E11-04` | [`q-e23-03`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1) | 六源四层许可与声纹防污染审计 |
| [`E23-05`](#e23-05) | T3 · 零 GPU 仿真 | `E11-05` | — | Synchformer 五时延音画对齐与 ITU 窗 |
| [`E23-06`](#e23-06) | T3 · 手算+填空 | `E11-06` | [`q-e23-04`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1) | 递归合成数据模型塌缩十代演化 |
| [`E23-07`](#e23-07) | T3 · 手算+复核 | `E11-07` | [`q-e23-01`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1)、[`q-e23-05`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1) | 四模态损失重加权、温度混合与回放膝点 |
| [`E23-08`](#e23-08) | T4 · 手算+复核 | `E11-08` | [`q-e23-06`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1) | ARIA 自适应交错与 WebDataset 吞吐 |
| [`E23-09`](#e23-09) | T3 · V3 内核 | `V3-E23-09` | [`q-e23-06`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1) | `G33` `cu_seqlens` 块对角掩码与零泄漏 |
| [`E23-10`](#e23-10) | T3 · V3 内核 | `V3-E23-10` | [`q-e23-05`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1)、[`q-e23-06`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1) | 3D TMRoPE 边界归零、回放稳态与可分性 |
| [`E23-11`](#e23-11) | T2 · V3 样本审计 | `V3-E23-11` | [`q-e23-02`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1)、[`q-e23-06`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1) | 双轨清洗阈值与 `SPEC-10` 打包校验 |

<a id="e23-01"></a>

### E23-01 · 语音信息密度、缩放律预算与 SALAD 前向 KL

`[T1 热身 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E11-01 --trace`

**题干**：以 1,000 小时口语（文本 `3.5 tok/s`、$H_{\mathrm{text}} = 30.0\ \mathrm{bit/s}$）为基准，按 [§23.1](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1) 式 `(23-1)` 对比 `12.5 Hz` 单码本（$V = 2048$）、`12.5 Hz` 8 码本 Mimi 与 `50 Hz` 8 码本 RVQ（$V = 1024$）的算力倍率；再在 $C = 10^{21}\ \mathrm{FLOPs}$ 下比较纯文本与纯语音最优损失，并核验 SALAD 批次梯度。

$$
R_{\mathrm{aud}} = Q_{\mathrm{eff}}\, f_r \log_2 V, \qquad \eta_{\mathrm{sem}} = \frac{H_{\mathrm{text}}}{R_{\mathrm{aud}}} \tag{S23-1}
$$

式中：$Q_{\mathrm{eff}}$ 为有效码本数，$f_r$ 为帧率，$V$ 为码本词表规模，$\eta_{\mathrm{sem}}$ 为语义比特效率。

<details><summary>展开详解与数值验算</summary>

1. 1,000 h 文本 `12.60M` token。`12.5 Hz` 单码本 `45.00M` token、倍率 **`4.5833×`**；Mimi `360.00M` token、倍率 **`36.6667×`**；`50 Hz` 8 码本 `1,440.00M` token、倍率 **`133.3333×`**（压缩比 **`29.09×`**）。
2. 纯文本最优 $N^* = \mathbf{1.8242\ \mathrm{B}}, D^* = \mathbf{91.3634\ \mathrm{B}}, L^* = \mathbf{2.32888}$，同算力 `50 Hz` 纯语音滞留 **`3.04426`**；SALAD 前向 KL **`0.17932`**、CE **`1.17729`**、总损失 **`0.47364`**、FD 误差 **`1.556e-12`**。

</details>

**易错点**：计算多码本音频比特率时不要漏乘 $Q_{\mathrm{eff}}$，否则会严重低估高帧率语音的算力税。

<a id="e23-02"></a>

### E23-02 · 10 片段 Emilia `S1–S6` 清洗漏斗与 DNSMOS 误差

`[T2 推导 · 手算与填空]` ｜ `python3 scripts/omni_lab.py run E11-02 --trace` ｜ 填空：`check E11-02`

**题干**：对 `180.0 s` 的 10 条野生片段执行 `S1–S6` 清洗，在 $\tau_{\mathrm{dns}} = 3.0$ 算留存率与精准/召回；按式 `(23-2)` 求真实质量 $q = 3.20$（$\sigma_q = 0.18$）在 `3.0` 与 `3.5` 下的误删率；另推算 `500,000 h` 经六级通过比 `(0.95, 0.97, 0.76, 0.75, 0.78, 0.88)` 的净产出。

$$
P_{\mathrm{drop}}(q, \tau_{\mathrm{dns}}) = 1 - \Phi\!\left(\frac{q - \tau_{\mathrm{dns}}}{\sigma_q}\right) \tag{S23-2}
$$

式中：$q$ 为真实质量，$\tau_{\mathrm{dns}}$ 为代理门限，$\sigma_q$ 为评分噪声标准差，$\Phi(\cdot)$ 为标准正态分布函数。

<details><summary>展开详解与数值验算</summary>

1. $\tau_{\mathrm{dns}} = 3.0$ 留存 `180.0 → 65.0 s`，总存活 **`36.1111%`**，精准/召回/F1 均为 **`1.0000`**。
2. 扫描 `2.0 / 2.5 / 3.0 / 3.5 / 4.0` 时，$q = 3.20$ 在 `3.0` 误删 **`13.33%`**，在 `3.5` 骤增至 **`95.22%`**；50 万小时产出 **`180,267.52 h`**。

</details>

**易错点**：Track-S 净音漏斗不宜直接用于 Track-T 理解数据，否则会滤掉警笛与多人重叠语音。

<a id="e23-03"></a>

### E23-03 · 音频 Token 4-Gram Jaccard 与 MinHash LSH

`[T2 推导 · 手算与填空]` ｜ `python3 scripts/omni_lab.py run E11-03 --trace` ｜ 填空：`check E11-03`

**题干**：计算 $A = (12,45,7,99,3,18,42,7,55,11)$、$B = (12,45,7,99,3,18,42,7,55,88)$ 与 $C = (91,4,62,18,42,7,55,33,8,19)$ 的 4-gram Jaccard，再按式 `(23-3)` 对比配置 A（$b = 16, r = 8$）与配置 B（$b = 32, r = 4$）在 $s \in \{0.85, 0.80, 0.75, 0.30\}$ 的碰撞概率。

$$
P_{\mathrm{hit}}(s; b, r) = 1 - (1 - s^r)^b, \qquad s^* \approx (1 / b)^{1 / r} \tag{S23-3}
$$

式中：$s$ 为 4-gram Jaccard 相似度，$b$ 为分带数，$r$ 为每带行数，$s^*$ 为召回拐点。

<details><summary>展开详解与数值验算</summary>

1. $s(A, B) = 6 / 8 = \mathbf{0.750000}$，$s(A, C) = 1 / 13 = \mathbf{0.076923}$；128 维实测 $\hat{J}(A, B) = \mathbf{0.7578}$。
2. 配置 A 拐点 **`0.707107`**，四点命中 **`99.3842% / 94.7049% / 81.5070% / 0.1049%`**；配置 B 拐点 **`0.420448`**，但在 $s = 0.30$ 误撞飙升至 **`22.9145%`**。

</details>

**易错点**：单纯减小 $r$ 会把无关样本误撞率放大逾两百倍，引发大规模错删。

<a id="e23-04"></a>

### E23-04 · 六源四层许可传染与独立切片防污染审计

`[T2 推导 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E11-04 --trace`

**题干**：核查总计 `128,522.3 h` 的 6 源语料四层许可留存，包括 LibriSpeech `960 h`、Emilia `101,654 h`、WenetSpeech 与 GigaSpeech 各 `10,000 h`、AudioSet `5,800 h`，以及洁净占 `78%` 的 FSD50K `108.3 h`；再对 6 条候选音频做 LSH 与声纹余弦 `0.75` 两级防污审计。

<details><summary>展开详解与数值验算</summary>

1. `naive_mix_commercial_safe = False`，洁净留存 `960.0 + 84.474 =` **`1,044.474 h`**（占 **`0.8127%`**）；五源扩展 `741,000 h` 保留 **`96,034 h`**（`12.96%`）。
2. 泄露率由原始 `2/6 = 33.33%` → 仅 LSH **`1/5 = 20.00%`** → 叠加声纹互斥降至 **`0.00%`**。

</details>

**易错点**：文本与声学 4-gram 无法拦截同说话人换台词的泄露，必须叠加声纹聚类互斥切分。

<a id="e23-05"></a>

### E23-05 · Synchformer 五时延音画对齐与 ITU 同步窗

`[T3 实验 · 零 GPU 仿真]` ｜ `python3 scripts/omni_lab.py run E11-05 --trace`

**题干**：按式 `(23-4)` 构造 `25 fps` 含滞后 $\tau_{\mathrm{lag}} \in \{-240, -120, 0, +80, +200\}\ \mathrm{ms}$ 的 5 条正面视频与 1 条离屏旁白，采用 ITU-R BT.1359 窗 `[-125, +45] ms` 与 `SyncMargin >= 0.20` 门控并核验路由。

<details><summary>展开详解与数值验算</summary>

5 条滞后 `100%` 精确恢复（最小边距 **`0.8986`**），仅 `0 ms` 与 `+80 ms` 入库（`n_passed = 2`）；离屏旁白峰值 `0.026`、**`SyncMargin = 0.0205 < 0.20`**，正确路由 **`ROUTE_AUDIO_ONLY`**。

</details>

**易错点**：人耳对音画提前与滞后的容忍区间不对称，同步窗不应写成对称区间。

<a id="e23-06"></a>

### E23-06 · 递归合成数据模型塌缩十代演化与稳态

`[T3 实验 · 手算与填空]` ｜ `python3 scripts/omni_lab.py run E11-06 --trace` ｜ 填空：`check E11-06`

**题干**：按式 `(23-5)` 取 $\sigma_0^2 = 1.0, \gamma_{\mathrm{dec}} = 0.85, n_{\mathrm{eff}} = 100$，追踪 $\rho_{\mathrm{real}} \in \{0, 0.25, 0.50\}$ 十代演化与稳态不动点，并核验 $\alpha_{\mathrm{eff}} = 0.82$ 工况的第 8 代与 $\rho_{\mathrm{real}} = 0.30$ 稳态。

$$
\alpha_{\mathrm{eff}} = \gamma_{\mathrm{dec}}\!\left(1 - \frac{1}{n_{\mathrm{eff}}}\right), \qquad \sigma_\infty^2 = \frac{\rho_{\mathrm{real}}\,\sigma_0^2}{1 - (1 - \rho_{\mathrm{real}})\,\alpha_{\mathrm{eff}}} \tag{S23-4}
$$

式中：$\alpha_{\mathrm{eff}}$ 为单代有效方差保留率，$\rho_{\mathrm{real}}$ 为真人锚定占比，$\sigma_\infty^2$ 为长期稳态方差。

<details><summary>展开详解与数值验算</summary>

1. $\alpha_{\mathrm{eff}} = \mathbf{0.8415}$。$\rho = 0$ 时 Gen 10 为 **`0.178050`**、稳态 **`0.0`**；$\rho = 0.25$ 时 Gen 10 **`0.680968`** / 稳态 **`0.677736`**；$\rho = 0.50$ 时 Gen 10 **`0.863209`** / 稳态 **`0.863185`**。
2. $\alpha_{\mathrm{eff}} = 0.82$ 下纯合成第 8 代余 **`20.4414%`**，$\rho = 0.30$ 稳态回升至 **`70.4225%`**。

</details>

**易错点**：单纯扩增合成语料体量而缺乏固定比例真人锚定样本，仍会导致多代递归韵律塌缩。

<a id="e23-07"></a>

### E23-07 · 四模态损失重加权、温度混合与回放膝点

`[T3 实验 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E11-07 --trace`

**题干**：按 [§23.2](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-2) 式 `(23-6)`、`(23-8)`～`(23-10)` 核算：① `35/0/125/5120` 与 `40/125/2560` 批在 $\gamma = 0, 0.5, 1.0$ 下的文音话语权；② 文本回放 $\rho_{\mathrm{txt}}$ 最优膝点；③ 五域 `[50%, 25%, 15%, 8%, 2%]` 在 $T_{\mathrm{mix}} = 2, 3$ 下稀缺方言倍率。

<details><summary>展开详解与数值验算</summary>

1. `35/0/125/5120` 剔除空模态 `img` 后，$\gamma = 0.5$ 使文音份额从 `3.03%` 跃至 **`19.29%`**；`40/125/2560` 从 `6.06%` 升至 **`25.70%`**（放大 **`4.2451×`**）。
2. $\rho_{\mathrm{txt}} = 0$ 文本跌至 **`34.35%`**；`0.50` 达调和 **`70.69%`**；最优膝点 $\rho_{\mathrm{txt}}^* = \mathbf{0.55}$（峰值 **`70.86%`**，MoLoRA 漂移 `0.0`）。方言 `2%` 在 $T_{\mathrm{mix}} = 2 / 3$ 放大 **`3.50× / 5.11×`**。

</details>

**易错点**：计算 $N_m^{-\gamma}$ 前须先过滤缺失模态，防止 $0^{-\gamma}$ 奇异。

<a id="e23-08"></a>

### E23-08 · ARIA 自适应交错与 WebDataset 吞吐计算器

`[T4 系统 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E11-08 --trace`

**题干**：按式 `(23-7)` 与 `(23-11)` 核算：① ARIA（$f_r = 12.5\ \mathrm{Hz}, n_{\mathrm{txt}} = 4$, `[2.0, 6.0]`, 语速 `(5.0, 3.5, 1.5, 8.0)`）各块音频 token；② `100,000` 条 `256 KiB` 音频对比 POSIX 与 WebDataset；③ 512 条重尾语料 `varlen` 补零浪费与加速比。

<details><summary>展开详解与数值验算</summary>

1. ARIA 分配 **`[10, 15, 24, 8]`**（总长 **`73`**），最大等待压至 **`1,920.0 ms`**。
2. WebDataset 将元数据 IOPS 降 **`3,000×`**，带宽由 `250.00` 升至 **`1,197.13 MiB/s`**（**`4.7885×`**）；512 条重尾语料浪费由 **`69.35%`** → 8 桶 **`17.13%`** → `varlen` **`2.15%`**（加速 **`6.57×`**，泄漏 `0.0`）。

</details>

**易错点**：多卡预训练直接随机读取海量零散小音频文件会迅速撞上元数据 IOPS 墙。

<a id="e23-09"></a>

### E23-09 · 变长打包 `cu_seqlens` 块对角掩码与零泄漏验证

`[T3 实验 · V3 内核实跑]` ｜ `python3 scripts/omni_lab.py run V3-E23-09 --trace`

**题干**：运行 [`g33_varlen_packing_tmrope_reset.py`](../codes/kernels/g33_varlen_packing_tmrope_reset.py) 验证 `cu_seqlens = [0, 4, 10]`（[§23.3](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-3) 式 `23-12`）的合法因果对数、拦截泄漏对数、打包与逐样本最大误差、漏设掩码污染漂移，以及 `[0, 3, 5, 9]` 合法对数。

$$
N_{\mathrm{valid}} = \sum_{s=0}^{B-1} \frac{L_s(L_s + 1)}{2}, \qquad N_{\mathrm{leak}} = \frac{L_{\mathrm{tot}}(L_{\mathrm{tot}} + 1)}{2} - N_{\mathrm{valid}} \tag{S23-5}
$$

式中：$L_s$ 为单样本长度，$L_{\mathrm{tot}}$ 为打包总长，$N_{\mathrm{valid}}$ 与 $N_{\mathrm{leak}}$ 分别为合法对数与被拦截的跨样本泄漏对数。

<details><summary>展开详解与数值验算</summary>

1. `[4, 6]` 合法对数 $10 + 21 = \mathbf{31}$、全局 **`55`**、拦截跨样本泄漏 **`24`** 对；`[3, 2, 4]` 合法对数 **`19`**。
2. 打包与逐样本前向最大差处于机器精度级（$< 10^{-12}$，`equivalence_passed = True`）；漏设掩码时跨样本污染漂移达 **`1.59171`**。

</details>

**易错点**：只拼接序列而不传 `cu_seqlens` 构建块对角掩码，会让相邻样本的音色与噪声跨界串味。

<a id="e23-10"></a>

### E23-10 · 3D TMRoPE 边界归零、回放稳态与合成可分性

`[T3 实验 · V3 内核实跑]` ｜ `python3 scripts/omni_lab.py run V3-E23-10 --trace`

**题干**：按式 `(23-9)` 与 `(23-13)` 验证：① `cu_seqlens = [0, 4, 10]` 样本 2 起始 3D TMRoPE（归零 vs 漂移）；② $\eta_{\mathrm{aud}} = 0.2, \eta_{\mathrm{txt}} = 0.4$ 下 $\rho_{\mathrm{txt}} = 0.5$ 与 `0.2` 稳态漂移；③ 真伪语音可分性 AUC 与捷径告警。

$$
\Delta_\infty(\rho_{\mathrm{txt}}) = \frac{\eta_{\mathrm{aud}}}{\eta_{\mathrm{txt}}} \cdot \frac{1 - \rho_{\mathrm{txt}}}{\rho_{\mathrm{txt}}} \tag{S23-6}
$$

式中：$\eta_{\mathrm{aud}}, \eta_{\mathrm{txt}}$ 为音频漂移与文本纠偏速率，$\rho_{\mathrm{txt}}$ 为纯文本回放占比，$\Delta_\infty$ 为稳态漂移。

<details><summary>展开详解与数值验算</summary>

1. 样本 2 起始坐标归零精确 **`[0, 0, 0]`**，漏归零则漂移为 **`[1, 1, 1]`**。
2. 稳态漂移由 `2.0000` 降至 **`0.5000`**（压低 **`4.0×`**）；真伪合成可分性 **`real_vs_synth_auc = 1.0000`**，触发 **`synthetic_shortcut_alarm = True`**。

</details>

**易错点**：打包时须同步开启掩码隔离与位置 ID 归零，缺一都会破坏 3D TMRoPE 时空相对距离。

<a id="e23-11"></a>

### E23-11 · 双轨清洗阈值与 `SPEC-10` WebDataset 打包校验

`[T2 推导 · V3 样本审计]` ｜ `python3 scripts/omni_lab.py run V3-E23-11 --trace`

**题干**：审计 [`10_wds_megatron_interleaved.jsonl`](../assets/annotations/specimens/10_wds_megatron_interleaved.jsonl)：核对音频时长与 `12.5 Hz` 占位符恒等式、音乐 `24 kHz` 豁免数、Track-T 重叠保留数、Megatron `cu_seqlens`、双复位标志及节省的填充浪费率。

$$
N_{\mathrm{aud}} = \mathrm{round}(D_{\mathrm{sec}} \cdot f_r), \qquad W_{\mathrm{saved}} = \frac{N_{\mathrm{naive}} - L_{\mathrm{packed}}}{N_{\mathrm{naive}}} \times 100\% \tag{S23-7}
$$

式中：$D_{\mathrm{sec}}$ 为时长，$f_r = 12.5\ \mathrm{Hz}$ 为帧率，$N_{\mathrm{naive}}$ 为朴素补零总数，$L_{\mathrm{packed}}$ 为变长打包总长。

<details><summary>展开详解与数值验算</summary>

1. 共 **`4`** 文档（`3` 音频 + `1` 文本回放），时长 `4.8 / 9.6 / 12.0 s` 精确对应 `60 / 120 / 150` 占位符；音乐豁免 **`1`** 条、重叠 `0.28` 保留 **`1`** 条。
2. `cu_seqlens = [0, 104, 352, 544, 760]` 校验通过，双复位标志全 `True`，相对 `992` 补零省浪费 **`23.39%`**。

</details>

**易错点**：音频占位符个数与帧率哪怕错配 1 帧，整段后续 3D TMRoPE 时空坐标都会集体偏移。

---

## 正文章尾思考题补充点拨

- **[`q-e23-05`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1)（多语温度混合与回放 ODE）**：4 语种 `[10000, 625, 16, 1]` 代入式 `(23-8)` 在 $T_{\mathrm{mix}} = 1 / 2 / 4$ 下占比依次为 `[93.967%, 5.873%, 0.150%, 0.009%]`、`[76.923%, 19.231%, 3.077%, 0.769%]` 与 `[55.556%, 27.778%, 11.111%, 5.556%]`（精确比 `10:5:2:1`）。在 $\eta_{\mathrm{aud}} = 1.2, \eta_{\mathrm{txt}} = 1.0$ 下，令 $\Delta_\infty = 1.2(1 - \rho_{\mathrm{txt}})/\rho_{\mathrm{txt}} \le 1.5$ 解得最小纯文本回放占比 $\rho_{\mathrm{txt}} \ge \mathbf{44.44\%}$（`4/9`）。
- **[`q-e23-06`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1)（`G33` `[3, 5, 4]` 打包核算与 `2×2` 视频复位坐标）**：矩形补零总格 `15`，有效 `12`，浪费率 **`20.0%`**；块对角合法因果对数 $6 + 15 + 10 = \mathbf{31}$，全局因果对数 `78`，漏传 `cu_seqlens` 将泄露 **`47`** 对跨样本注意力。参照 [`g33_varlen_packing_tmrope_reset.py`](../codes/kernels/g33_varlen_packing_tmrope_reset.py)（`grid_hw = (2, 2)`），第 3 条样本复位 $t_{\mathrm{cur}} = 0$ 后的精确 3D 坐标序列为 **`[(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1)]`**。
- **[`q-e23-07`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1)（`FSDP2` 显存账与 `USP` 长音频切分）**：对 `30B` 参数模型在 `8×A800-80GB` 上按式 `(23-14)` 核算，`ZeRO-2` 单卡静态模型状态 $2P + 14P/8 = 3.75P \approx \mathbf{104.77\ GiB}$（超过 `80 GiB` 显存墙），而 `FSDP2` 全切分 $16P/8 = 2P \approx \mathbf{55.88\ GiB}$ 稳落安全区。在 2 机 `16×A800` 上训练 $n_{\mathrm{kv}} = 4$ 的 `7B` 长音频（`45,000` Token），受 $P_u \le n_{\mathrm{kv}} = 4$ 约束，可取机内 `P_u = 4` 配机间 `P_r = 2`（总序列并行 `8`、外层 `N_dp = 2`，或 `P_u = 4, P_r = 4` 全 16 卡）；Ring 侧必须采用 Zig-Zag 折返配对，使各卡非零因果格数严格均等，消除末卡空等倾斜。
- **[`q-e23-08`](../chapters/20_data-pipelines-scaling-omni-pretraining.md#sec-20-1)（跨卡有效批换算与 BF16 吞梯度边界）**：单卡原 $B_{\mathrm{eff,base}} = 1 \times 2 \times 32 = 64$，扩至 `8×A800` 并将有效批翻倍至 `128`（保持 `micro = 2`），按式 `(23-16)` 得新梯度累积步数 $A_{\mathrm{accum}} = 128 / (8 \times 2) = \mathbf{8}$，平方根缩放学习率 $\eta_{\mathrm{new}} = 10^{-4}\sqrt{2} \approx \mathbf{1.414 \times 10^{-4}}$。BF16 仅 7 位尾数，在权重数量级 `1.0` 处的半 `ulp` 约 `0.0039`，`lr = 1e-5` 更新步长会被直接舍入归零而触发静默吞梯度，故必须保留 FP32 主权重与优化器状态。
