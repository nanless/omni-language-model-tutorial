# 配套题解 · 第 22 章 · 全模态流式推理服务、异构量化门禁与毫秒级回滚

🌐 **简体中文** ｜ [English](../exercises_en/ex22_streaming-serving-quant-rollback.md)

> 本分册归属《卷七》，为 [第 22 章](../chapters/41_streaming-serving-epd-cache-specdecode.md) 的配套纯题解，收录全部 **12** 道零 GPU 练习（`E22-01`～`E22-12`），与章尾 [`q-e22-01`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1)～[`q-e22-08`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) 逐项对应。统一复现入口：`python3 scripts/omni_lab.py run <CLI_ID> --trace`。

| 题号 | 难度与题型 | CLI ID | 正文思考题 | 核心能力 |
|---|---|---|---|---|
| [`E22-01`](#e22-01) | T1 · 手算+复核 | `E14-01` | [`q-e22-01`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) | Roofline 算术强度与跨硬件拐点 |
| [`E22-02`](#e22-02) | T2 · 手算+复核 | `E14-02` | [`q-e22-01`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1)、[`q-e22-05`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) | HBM3 带宽墙与单卡实时并发上限 |
| [`E22-03`](#e22-03) | T2 · 手算+复核 | `E14-03` | [`q-e22-05`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) | 双流 Thinker–Talker 二进制显存总账 |
| [`E22-04`](#e22-04) | T1 · 手算+填空 | `E14-04` | [`q-e22-02`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1)、[`q-e22-06`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) | 帧移 RTF、延迟雪球与 ASG 投机解码 |
| [`E22-05`](#e22-05) | T1 · 手算+复核 | `E14-05` | [`q-e22-03`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) | 解耦 Serving 提速与跨阶段 IPC 带宽 |
| [`E22-06`](#e22-06) | T2 · 手算+复核 | `E14-06` | [`q-e22-03`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) | `VoxServe` 132-SM 空间切分与吞吐 |
| [`E22-07`](#e22-07) | T3 · 仿真+填空 | `E14-07` | [`q-e22-07`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) | 均匀量化与逐通道离群通道挽救 |
| [`E22-08`](#e22-08) | T3 · 仿真+手算 | `E14-10` | [`q-e22-07`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) | 声码器 INT4 `Snake` 悬崖与 `T-Mimi` |
| [`E22-09`](#e22-09) | T4 · 零 GPU 优化 | `E14-11` | [`q-e22-07`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) | Hessian 灵敏度与动态规划混合精度 |
| [`E22-10`](#e22-10) | T3 · 仿真+手算 | `E14-17` | [`q-e22-08`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) | 端侧滑窗 KV 驱逐与 RoPE 后缀左移 |
| [`E22-11`](#e22-11) | T3 · V3 内核 | `V3-E22-11` | [`q-e22-04`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) | `G30` 安全在线 Softmax 与零 NaN 防护 |
| [`E22-12`](#e22-12) | T4 · V3 内核 | `V3-E22-12` | [`q-e22-05`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1)、[`q-e22-06`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) | `G31/G32` DeltaNet 快照与无损投机采样 |

<a id="e22-01"></a>

### E22-01 · Roofline 算术强度与跨硬件拐点核算

`[T1 热身 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E14-01 --trace`

**题干**：按 [§22.1](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1) 式 `(22-1)`～`(22-2)` 计算 `1×A800-80GB`（BF16 `312 TFLOPS / 2.039 TB/s`）、`H100 SXM`（FP16 `989` / FP8 `1979 TFLOPS`，`3.35 TB/s`）、`RTX 4090` 与 `M4 Max` 的拐点 $I^*$，再核算 $4096 \times 4096$ FP16 线性层在 $M \in \{1, 32, 2048\}$ 下的算术强度与利用率。

$$
I^* = \frac{P_{\max}}{B_{\mathrm{HBM}}}, \qquad I(M) = \frac{M}{1 + 2 M / d} \tag{S22-1}
$$

式中：$P_{\max}$ 为峰值算力，$B_{\mathrm{HBM}}$ 为显存带宽，$M = B \cdot S_{\mathrm{step}}$ 为单步总 token 数，$d = 4096$ 为方阵维数。

<details><summary>展开详解与数值验算</summary>

1. 拐点：`A800` BF16 `153.02 FLOP/B`；`H100` FP16/FP8 **`295.22 / 590.75 FLOP/B`**；脚本同测 `RTX 4090` **`163.89 / 327.68 FLOP/B`**、`M4 Max` **`59.34 FLOP/B`**。
2. 算术强度：$M = 1$ 得 **`0.9995 FLOP/B`**（`H100` 利用率 `0.339%`、`4090` **`0.61%`**、`M4 Max` **`1.684%`**，带宽受限）；$M = 32$ 得 **`31.508 FLOP/B`**；$M = 2048$ 得 **`1024.0 FLOP/B`**（利用率 **`100.0%`**，算力受限）。

</details>

**易错点**：计算线性层访存量时不要漏计权重读入与输出写回，否则 Prefill 强度会虚高一倍。

<a id="e22-02"></a>

### E22-02 · HBM3 带宽墙下的单卡实时并发上限

`[T2 推导 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E14-02 --trace`

**题干**：32 层、8 KV 头、$d_k = 128$ 主干跑在单卡 H100（$3.35\ \mathrm{TB/s}, \eta_{\mathrm{bw}} = 0.75$）。按式 `(22-3)` 与 `(22-8)` 求单 token FP16 KV，并算三工况的 $C = 1$ 单步耗时与带宽上限：① 7.6B FP16、`12.5 Hz`、8K；② 3.3B MoE FP8、`12.5 Hz`、8K；③ 7.6B FP16、`50 Hz` 双轨、60K。

$$
K_{\mathrm{tok}} = 2 L_{\mathrm{lyr}} n_{\mathrm{kv}} d_k b_{\mathrm{dtype}}, \qquad C_{\max}^{\mathrm{BW}} = \left\lfloor \frac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}} / f_r - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{S22-2}
$$

式中：$L_{\mathrm{lyr}}$ 为层数，$n_{\mathrm{kv}}$ 为 KV 头数，$b_{\mathrm{dtype}}$ 为元素字节数，$W_{\mathrm{bytes}}$ 为权重读取字节，$f_r$ 为帧率，$S$ 为上下文长。

<details><summary>展开详解与数值验算</summary>

1. 单 token KV 为 **`128.0 KiB`**（FP8 `64.0 KiB`），有效带宽 **`2512.5 GB/s`**。
2. ① 单步 **`6.477 ms`**、上限 **`173` 路**；② 单步 **`1.527 ms`**、纯带宽上限 **`368` 路**（80 GiB 容量先卡在约 `96` 路）；③ `20 ms` 周期叠加 60K 上下文，上限跌至 **`4` 路**。

</details>

**易错点**：实际并发上限须取带宽与容量两者的较小值，避免把纯带宽上限当作单卡实装路数。

<a id="e22-03"></a>

### E22-03 · 双流 Thinker–Talker 二进制显存总账

`[T2 推导 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E14-03 --trace`

**题干**：按二进制 `MiB / GiB` 核算 9B 端侧栈：Thinker 8B `Q4_K_M`（`0.56 B/param`，36L/8KV/$d_k=128$/$S=8192$），Talker 0.35B（20L/4KV/$d_k=64$/$S=2048$）、编码器 0.45B 与声码器 0.20B 保 FP16，FP16 KV，缓冲 `2560 MiB`；并算 10 分钟音频在 `12.5 Hz` 单双工及 `50 Hz` 单工下的 token 数。

<details><summary>展开详解与数值验算</summary>

1. Thinker 权重 `4.172 GiB` + 其余 FP16 `1.863 GiB` = **`6.035 GiB`**，声码器 `0.373 GiB` 仅占 **`6.17%`**。
2. Thinker KV **`1152.0 MiB`**（误差 `0.0`），Talker KV **`40.0 MiB`**，总显存 **`9.699 GiB`**（稳落 `12 GiB`）。10 分钟 token 数依次为 **`7,500 / 15,000 / 30,000`**。

</details>

**易错点**：显存容量核算不要混用十进制 `10^9 B` 与二进制 `2^30 B`，否则会产生超过 `7%` 的系统偏差。

<a id="e22-04"></a>

### E22-04 · 帧移归一化 RTF、WAV 头陷阱与 ASG 投机解码

`[T1 热身 · 手算与填空]` ｜ `python3 scripts/omni_lab.py run E14-04 --trace` ｜ 填空：`check E14-04`

**题干**：WAV 头 `14.0 ms` 抵达，首帧 PCM 实于 `218.0 ms` 抵达；8 块 $D_{\mathrm{hop}} = 80.0\ \mathrm{ms}$ 耗时 `[62, 68, 66, 146, 62, 60, 60, 60] ms`。按式 `(22-4)` 与 `(22-11)` 求静默差、RTF、$\mathrm{Jitter}_{\mathrm{MAD}}$、零/`45 ms` 缓冲迟到数，及 $K = 4, \gamma_{\mathrm{cost}} = 0.12$ 下精确（$\bar{\alpha}_{\mathrm{acc}} = 0.35$）与 ASG（`0.78`）加速比。

$$
S_{\mathrm{spec}} = \frac{1 - \bar{\alpha}_{\mathrm{acc}}^{K + 1}}{(1 - \bar{\alpha}_{\mathrm{acc}})(1 + K\,\gamma_{\mathrm{cost}})} \tag{S22-3}
$$

式中：$\bar{\alpha}_{\mathrm{acc}}$ 为平均接受率，$K$ 为草稿步数，$\gamma_{\mathrm{cost}}$ 为草稿相对验证的单步耗时比。

<details><summary>展开详解与数值验算</summary>

1. 虚假静默差 **`204.0 ms`**；均耗时 `73.0 ms`，$\mathrm{RTF} = \mathbf{0.9125}$、$\mathrm{RTFx} = \mathbf{1.096\times}$、$\mathrm{Jitter}_{\mathrm{MAD}} = \mathbf{20.408\ \mathrm{ms}}$。零缓冲下迟到 **`3` 块**（停顿 `1` 次共 **`40.0 ms`**），加 `45 ms` 缓冲全清零。
2. 验证分母 `1.48`；精确匹配加速 **`1.034×`**，ASG 归组校验跃升至 **`2.185×`**。

</details>

**易错点**：监控流式首包应统计首帧可播 PCM 的 `TTFA`，避免把 44 字节 WAV 头的 `TTFB` 当作真实响应。

<a id="e22-05"></a>

### E22-05 · 解耦 Serving 提速与跨阶段隐状态 IPC 带宽

`[T1 热身 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E14-05 --trace`

**题干**：核验 `vLLM-Omni` 首包 `426,078 → 1,164 ms` 降幅、Qwen3-TTS `15,513 → 64 ms` 提速与 `SGLang-Omni` $\mathrm{RTF} = 0.0513$ 的 RTFx；再按 [§22.2](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-2) 式 `(22-5)` 算 32 路 `12.5 Hz` 4096 维 FP16 隐状态与 `int32` ID 的带宽比（对照 64 路 `25 Hz` 3584 维 BF16）。

<details><summary>展开详解与数值验算</summary>

1. 首包降幅 **`99.73%`**、TTS 提速 **`242.39×`**、`SGLang-Omni` $\mathrm{RTFx} = \mathbf{19.49\times}$。
2. 32 路隐状态带宽 **`3.277 MB/s`** vs ID **`1.6 KB/s`**，膨胀比精确 **`2048.0×`**；64 路 `25 Hz` 3584 维 BF16 带宽为 `11.47 MB/s`（膨胀 `1792.0×`）。

</details>

**易错点**：跨阶段传递连续隐状态带宽高出三个数量级，需走共享内存或 RDMA 零拷贝通道。

<a id="e22-06"></a>

### E22-06 · `VoxServe` 132-SM 空间切分与 SLO 吞吐

`[T2 推导 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E14-06 --trace`

**题干**：按式 `(22-6)` 设 $S_{\mathrm{tot}} = 132, R_{\mathrm{LM}}^0 = 58.8, \beta_{\mathrm{LM}} = 0.55, R_{\mathrm{cod}}^0 = 160.0, \beta_{\mathrm{cod}} = 0.82$，异步/同步 $\eta_{\mathrm{host}} = 1.0 / 0.78$，$\eta_{\mathrm{urg}} = 0.97$（99% 为 90% 的 `0.917×`），对比 `132/0`、`116/16` 与 `100/32` 异步/同步吞吐。

<details><summary>展开详解与数值验算</summary>

1. `132/0` 为 **`42.00 / 30.24 req/s`**；`116/16` 因声码器 SM 饥饿跌至 **`27.50 req/s`**。
2. `100/32` 异步达最优 **`48.56 / 44.53 req/s`**（99% 较无切分升 **`47.3%`**）；同步宿主循环因气泡降至 **`37.87 / 34.73 req/s`**。

</details>

**易错点**：单卡 SM 切分受短板限制，过度倾斜语言主干而饿死声码器会导致整卡吞吐反低于串行。

<a id="e22-07"></a>

### E22-07 · 均匀量化与每通道离群通道挽救

`[T3 实验 · 仿真与填空]` ｜ `python3 scripts/omni_lab.py run E14-07 --trace` ｜ 填空：`check E14-07`

**题干**：按 [§22.4](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-4) 式 `(22-12)`（种子 `1207`）核验：① 4096 点正弦波 INT8/INT4 对照 $6.02 B + 1.76\ \mathrm{dB}$；② 2048 点 ReLU 对称与非对称 INT4；③ 含 `12×` 离群通道权重的逐张量与逐通道 INT4。

$$
\Delta_{\mathrm{sym}} = \frac{\max \lvert \mathbf{X} \rvert}{2^{B-1} - 1}, \qquad \mathrm{SQNR}_{\mathrm{dB}} = 10 \log_{10}\frac{\lVert \mathbf{X} \rVert_F^2}{\lVert \mathbf{X} - \widehat{\mathbf{X}} \rVert_F^2} \tag{S22-4}
$$

式中：$B$ 为位宽，$\Delta_{\mathrm{sym}}$ 为对称步长，$\widehat{\mathbf{X}}$ 为反量化张量。

<details><summary>展开详解与数值验算</summary>

1. 正弦波 INT8 理论 **`49.93 dB`**、实测 **`49.95 dB`**，INT4 **`25.09 dB`**。
2. ReLU 对称 `17.63 dB` → 非对称 **`24.31 dB`**（`+6.68 dB`）；离群权重逐张量 `7.25 dB` → 逐通道 **`18.92 dB`**（**`+11.66 dB`**）。

</details>

**易错点**：逐张量量化中单条离群通道即可把普通通道全部压进零死区，使语音高频擦音丢失。

<a id="e22-08"></a>

### E22-08 · 声码器全 INT4 `Snake` 悬崖与 `T-Mimi` 混合精度

`[T3 实验 · 仿真与手算]` ｜ `python3 scripts/omni_lab.py run E14-10 --trace`

**题干**：按式 `(22-14)` 对 $\alpha_{\mathrm{snk}} = 5.0$ 声码器对比内层 INT8 加尾层 FP32、全 INT8 与全 INT4 的 SI-SDR 及 $\ge 3.5\ \mathrm{kHz}$ 杂散比；另算 `T-Mimi` 每 `80 ms` 块 `4.4 ms`（CNN-Mimi `42.1 ms`）的 RTF 与提速比。

<details><summary>展开详解与数值验算</summary>

1. 内层 INT8 加末层 FP32 达 **`41.54 dB`** SI-SDR（高频杂散 **`-23.19 dB`**）；全 INT8 降为 **`37.33 dB`**；全 INT4 跌至 **`12.45 dB`**、杂散飙至 **`+6.37 dB`**（恶化 `+29.56 dB`）。
2. `T-Mimi` $\mathrm{RTF} = \mathbf{0.055}$（`18.2×` 实时），较 CNN-Mimi 提速 **`9.57×`**。

</details>

**易错点**：声码器权重占比极小，不应为节省少量显存对其强行实施全 INT4 量化。

<a id="e22-09"></a>

### E22-09 · 二阶 Hessian 灵敏度与动态规划混合精度分配

`[T4 系统 · 零 GPU 优化]` ｜ `python3 scripts/omni_lab.py run E14-11 --trace`

**题干**：按式 `(22-13)` 对 4 层等长网络（曲率 `[1, 2, 80, 2000]`）在平均位宽 `8.0 bit`、候选 `{4, 8, 16}` 下求最优混合精度组合，并与均匀 8-bit 对照总扰动。

<details><summary>展开详解与数值验算</summary>

32 组可行解中 **`[4, 4, 8, 16]`** 最优，总损失扰动 **`0.408216`**；均匀 8-bit 扰动 **`0.77091`**，同等体积下扰动降低 **`1.89×`**。

</details>

**易错点**：均匀 8-bit 会浪费低曲率层位宽，同时无法保护曲率高千倍的敏感尾部层。

<a id="e22-10"></a>

### E22-10 · 端侧滑窗 KV 滞回驱逐与 RoPE 后缀左移

`[T3 实验 · 仿真与手算]` ｜ `python3 scripts/omni_lab.py run E14-17 --trace`

**题干**：永久锚点 $N_{\mathrm{keep}} = 256$、水位 `4000 / 3500`，连续输入 45 个 100-token 单元，求驱逐次数、累计丢弃量与终态 $n_{\mathrm{past}}$；再以种子 `1217` 按 [§22.5](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-5) 式 `(22-17)` 验证 $m = 3850, n = 3610, N_{\mathrm{disc}} = 600$ 的平移误差与漏移畸变。

<details><summary>展开详解与数值验算</summary>

1. 第 38 与第 44 单元各触发 1 次驱逐（共 **`2` 次**，累计丢弃 **`1200`** token），第 45 单元后终态 $n_{\mathrm{past}} = \mathbf{3556}$。
2. 同步左移后内积误差处于机器精度级（$< 10^{-12}$）；漏移旋转角度则触发相位空洞畸变 **`2.6508`**。

</details>

**易错点**：滑窗驱逐后必须同步对幸存键做 `-N_disc` 逆旋转，否则相对距离错乱会引发长对话乱码。

<a id="e22-11"></a>

### E22-11 · FlashAttention 安全在线 Softmax 与全 `-inf` 零 NaN

`[T3 实验 · V3 内核实跑]` ｜ `python3 scripts/omni_lab.py run V3-E22-11 --trace`

**题干**：按 [§22.3](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-3) 式 `(22-7)` 对 $\mathbf{s} = [0, \ln 2, 0, \ln 4]$ 与 $\mathbf{v} = [10, 20, 30, 40]$ 按 `block_size = 2` 手算在线 Softmax 递推表，并运行 [`g30_flash_online_softmax.py`](../codes/kernels/g30_flash_online_softmax.py) 核验分块等价精度与全 `-inf` 掩码行零 NaN 防护。

$$
m_{\mathrm{new}} = \max(m_{\mathrm{prev}}, m_{\mathrm{blk}}), \qquad \alpha_{\mathrm{scale}} = e^{m_{\mathrm{prev}} - m_{\mathrm{new}}}, \qquad \ell_{\mathrm{new}} = \alpha_{\mathrm{scale}} \ell_{\mathrm{prev}} + \sum_{j \in \mathcal{B}} e^{s_j - m_{\mathrm{new}}} \tag{S22-5}
$$

式中：$m_{\mathrm{prev}}, m_{\mathrm{blk}}$ 为历史与当前块最大值，$\alpha_{\mathrm{scale}}$ 为缩放系数，$\ell_{\mathrm{new}}$ 为累积归一化分母。

<details><summary>展开详解与数值验算</summary>

1. **纯整数锚点**：块 1 得 $m_1 = \ln 2, \ell_1 = 1.5, \mathrm{acc}_1 = 25$；块 2 得 $m_2 = \ln 4, \alpha_{\mathrm{scale}} = 0.5$，更新 $\ell_2 = 0.75 + 1.25 = 2.0$、$\mathrm{acc}_2 = 12.5 + 47.5 = 60.0$，精确输出 $60.0 / 2.0 = \mathbf{30.0}$（`mental_math_abs_err = 0.0`）。
2. **分块与空行防护**：`(24, 16)` 分块与全量精确注意力最大差处于机器精度级（$< 10^{-12}$，`flash_exact_parity = True`）；全 `-inf` 掩码行经有限性守卫后 **`all_inf_row_nan_count = 0`**、`all_inf_row_norm = 0.0`。

</details>

**易错点**：遇到全 `-inf` 因果掩码行时直接计算 `m_prev - m_new` 会产生 NaN，须先判定有限性再做差。

<a id="e22-12"></a>

### E22-12 · Prefix KV、DeltaNet 8 快照回滚与投机解码无损边缘

`[T4 系统 · V3 内核实跑]` ｜ `python3 scripts/omni_lab.py run V3-E22-12 --trace`

**题干**：联合 [`g31_paged_prefix_async_prefill.py`](../codes/kernels/g31_paged_prefix_async_prefill.py) 与 [`g32_speculative_exact_sample.py`](../codes/kernels/g32_speculative_exact_sample.py) 核验：① Prefix KV 释放零泄漏；② `24L DeltaNet`（$H = 16, d = 128$, BF16）8 份快照显存与步 24 退回步 19 的状态误差；③ $p = [0.5, 0.3, 0.2], q = [0.2, 0.6, 0.2]$ 的无损投机采样（式 `(22-8)`～`(22-11)`）。

$$
\mathrm{VRAM}_{\mathrm{snap}} = N_{\mathrm{snap}} L_{\mathrm{lin}} H d^2 b_{\mathrm{dtype}}, \qquad P_{\mathrm{out}}(x) = \min(p(x), q(x)) + (1 - \bar{\alpha}_{\mathrm{acc}})\,p_{\mathrm{res}}(x) = p(x) \tag{S22-6}
$$

式中：$N_{\mathrm{snap}}$ 为每路快照数，$L_{\mathrm{lin}}$ 为线性层数，$H$ 为线性注意力头数，$d$ 为状态维度，$b_{\mathrm{dtype}}$ 为单元素字节数，$p, q$ 为目标与草稿分布，$\bar{\alpha}_{\mathrm{acc}}$ 为平均接受率，$p_{\mathrm{res}}$ 为归一残差分布。

<details><summary>展开详解与数值验算</summary>

1. **Prefix 与 DeltaNet 回滚**：`prefix_cache_zero_leak = True`；每路 8 份快照精确 **`96.0 MiB`**，32 路合计 **`3.00 GiB`**（改 FP32 则为 `6.00 GiB`）；从步 16 快照重放 3 步至步 19，实测 **`deltanet_rollback_max_err = 0.0`**。
2. **无损投机边缘**：总接受率 $\bar{\alpha}_{\mathrm{acc}} = \mathbf{0.7}$、$p_{\mathrm{res}} = [1, 0, 0]$，边缘误差 **`0.0`**；$\gamma = 4$ 期望每轮产出 **`2.7731`** token。

</details>

**易错点**：DeltaNet 遗忘门不可逆须靠定期快照回滚，投机拒绝后须从残差分布 $p_{\mathrm{res}}$ 重采才能保持无偏。

---

## 正文章尾思考题补充点拨

- **[`q-e22-02`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1)（延迟雪球与最小抖动缓冲增量）**：8 块 `80 ms` 帧移耗时 `[65, 70, 155, 62, 60, 58, 60, 60] ms`，均耗时 `73.75 ms`，平均 $\mathrm{RTF} = 73.75 / 80 = \mathbf{0.9219}$。按 `0`-based 零起播缓冲（第 `0` 块 `65 ms` 起播、第 $i$ 块死线 $65 + 80i\ \mathrm{ms}$），各块相对死线偏移为 `[0, -10, +65, +47, +27, +5, -15, -35] ms`，第 `2`～`5` 块连续迟到，最大迟到量为 **`+65 ms`**；故消除全部断音所需最小客户端抖动缓冲增量为 **`65 ms`**。
- **[`q-e22-04`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1)（`G30` 差异参数手算与零 `RuntimeWarning` 防护）**：对 $\mathbf{s} = [0, \ln 2, \ln 2, \ln 8], \mathbf{v} = [12, 24, 36, 48]$ 按 `block_size = 2` 分块递推：块 1 得 $m_1 = \ln 2, \ell_1 = 0.5 + 1 = 1.5, \mathrm{acc}_1 = 0.5 \times 12 + 24 = 30$；块 2 得 $m_2 = \ln 8, \alpha_{\mathrm{scale}} = e^{\ln 2 - \ln 8} = 0.25$，更新 $\ell_2 = 0.25 \times 1.5 + 0.25 + 1 = 1.625$（`13/8`）、$\mathrm{acc}_2 = 0.25 \times 30 + 0.25 \times 36 + 48 = 64.5$（`129/2`），最终精确输出 $64.5 / 1.625 = \mathbf{516 / 13 \approx 39.692}$。[`g30_flash_online_softmax.py`](../codes/kernels/g30_flash_online_softmax.py) 在减最大值前用 `np.isfinite` 拦截全 `-inf` 掩码行并将缩放与指数项置 `0.0`，从根源消除 `(-inf) - (-inf)` 触发的 `RuntimeWarning` 与 `NaN`。
- **[`q-e22-05`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1)（`G31` 32 路全 GQA 与 DeltaNet FP32 快照对账）**：32 层、$n_{\mathrm{kv}} = 8, d_k = 128$、FP8（`1 B`）单 Token KV 为 $2 \times 32 \times 8 \times 128 \times 1 = 64\ \mathrm{KiB}$，`49,152` Token 单路精确 $49{,}152 \times 64\ \mathrm{KiB} / 2^{20} = \mathbf{3.000\ GiB}$（32 路 `96.00 GiB`）；`24L DeltaNet`（$H = 16, d = 128$, BF16）8 份快照精确 **`96.00 MiB/路`**（32 路 `3.00 GiB`），若改 `FP32`（`4 B`）则翻倍为 **`192.00 MiB/路`**（32 路 **`6.00 GiB`**）。
- **[`q-e22-06`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1)（无损投机验证与最低接受率门槛）**：$p = [0.6, 0.2, 0.2], q = [0.3, 0.5, 0.2]$ 得 $\alpha(x) = [1.0, 0.4, 1.0]$、$\bar{\alpha}_{\mathrm{acc}} = \mathbf{0.7}$、$p_{\mathrm{res}} = [1, 0, 0]$，满足 $P_{\mathrm{out}} = p$。当 $\gamma = 4, \gamma_{\mathrm{cost}} = 0.15$ 时，令 $(1 + \bar{\alpha} + \bar{\alpha}^2 + \bar{\alpha}^3 + \bar{\alpha}^4) / 1.6 > 1$，解得净加速门槛 $\bar{\alpha}_{\mathrm{acc}} > \mathbf{0.380}$（精确 `0.37995`）。
- **[`q-e22-08`](../chapters/41_streaming-serving-epd-cache-specdecode.md#sec-41-1)（端侧选型与 RoPE 左移证明）**：`8 GiB` 统一内存笔记本推荐 `llama.cpp / MLX`（Thinker `Q4_K_M`、编码器与声码器保 FP16），Android 旗舰机推荐 `ExecuTorch / ONNX Runtime Mobile`（主干 `W4A16`、声码器 `FP16/INT8` 防金属音）。由旋转矩阵正交性 $\mathbf{R}_a^\top \mathbf{R}_b = \mathbf{R}_{b-a}$，同步左移 $N_{\mathrm{disc}} = 600$ 后新相对距离不变，注意力内积严格保真。
