# 独立纯题解 · 第 17 章 · 可插拔流式语音输出接口与神经音频编解码基础

🌐 **简体中文** ｜ [English](../exercises_en/ex17_pluggable-speech-output-codecs.md)

> 本册为 [第 17 章 · 可插拔流式语音输出接口与神经音频编解码基础](../chapters/06_discrete-quantization-neural-codecs-part1.md) 独立纯题解，收录全部 **12** 道零 GPU 练习（`E17-01`～`E17-12`），与章尾 [`q-e17-01`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1)～[`q-e17-08`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) 思考题配套（其中前两道思考题详答见文末补充点拨）。配套核：[`chapter03_experiments.py`](../codes/chapters/ch03/chapter03_experiments.py)、[`g24_vq_ste_ema_fsq.py`](../codes/kernels/g24_vq_ste_ema_fsq.py)、[`g25_griffin_lim_phase.py`](../codes/kernels/g25_griffin_lim_phase.py)、[`vol3_v3_exercises.py`](../codes/kernels/exercises/vol3_v3_exercises.py)。

| 题号 | 难度与题型 | CLI 复现 ID | 正文思考题 | 核心考点 |
|---|---|---|---|---|
| [`E17-01`](#e17-01) | T1 · 仿真 | `E03-01` | [`q-e17-03`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) | MR-STFT 相移 vs 包络畸变 |
| [`E17-02`](#e17-02) | T1 · 手算+仿真 | `E03-03` | [`q-e17-04`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) | VQ-VAE STE 与承诺梯度（含填空） |
| [`E17-03`](#e17-03) | T1 · 仿真 | `E03-04` | [`q-e17-04`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) | 码本坍缩与 EMA 死码复活 |
| [`E17-04`](#e17-04) | T2 · 仿真 | `E03-08` | — | 8 级 RVQ 递进与轴序桥接（含填空） |
| [`E17-05`](#e17-05) | T2 · 手算+仿真 | `E03-09` | [`q-e17-05`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) | FSQ、LFQ 熵与 BSQ 误差界 |
| [`E17-06`](#e17-06) | T3 · 实验 | `E03-10` | [`q-e17-06`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) | Mimi 感受野、Split-RVQ 与 WavLM 蒸馏 |
| [`E17-07`](#e17-07) | T3 · 算账 | `E03-11` | [`q-e17-06`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) | Mimi、Qwen 与单流码率（含填空） |
| [`E17-08`](#e17-08) | T4 · 推导+仿真 | `E03-13` | [`q-e17-07`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) | 转置卷积棋盘混叠与 Snake 单调性 |
| [`E17-09`](#e17-09) | T4 · 仿真 | `E03-15` | [`q-e17-08`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) | 块边界硬切 vs 互补 Hann OLA |
| [`E17-10`](#e17-10) | T4 · 核算 | `E03-16` | [`q-e17-08`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) | 上采样链与四类系统首包延迟 |
| [`E17-11`](#e17-11) | T3 · v3 内核 | `V3-E17-11` | [`q-e17-05`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) | `G24` FSQ 双射、EMA 与 Mimi/MOSS 码率 |
| [`E17-12`](#e17-12) | T3 · v3 内核 | `V3-E17-12` | [`q-e17-07`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) | `G25` Griffin-Lim 与 FGLA 相位收敛 |

---

<a id="e17-01"></a>

### E17-01 · 多分辨率 STFT 损失对相移与包络畸变的敏感度

**题型与难度**：`[T1 热身 · 零 GPU 仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E03-01 --trace`（对应 `§17.2.1`、[`q-e17-03`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1)）。

在 `16 kHz` 下构造 `2,048` 点参考双谐波 $0.6\sin(2\pi\cdot 220 t)+0.3\sin(2\pi\cdot 880 t)$，对比恒等信号、纯相移（$+0.8, -1.1\ \mathrm{rad}$）与高频包络畸变（改至 `0.12`, `1,200 Hz`）在窗长 `256/512/1,024` 下的谱收敛与对数幅度损失：

$$
\mathcal{L}_{\mathrm{sc}}(X,\hat{X}) = \frac{\lVert |X| - |\hat{X}| \rVert_F}{\lVert |X| \rVert_F}, \qquad \mathcal{L}_{\mathrm{mag}}(X,\hat{X}) = \frac{1}{N_{\mathrm{tf}}}\lVert \log(|X|+\varepsilon) - \log(|\hat{X}|+\varepsilon) \rVert_1 \tag{S17-1}
$$

式中 $X, \hat{X}$ 为参考与重建复数谱，$N_{\mathrm{tf}}$ 为时频格点数，$\varepsilon > 0$ 防零对数发散。

<details><summary>展开详解与实测数值验算</summary>

两项损失仅依赖幅度谱，纯相移仅因有限窗截断产生微弱基底，而包络畸变令谱收敛与对数项同步暴涨（如 [`q-e17-03`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) 中 `[20, 2]→[20, 0.5]` 时线性项约 `0.075`，对数项达 `0.693`）。实跑断言：恒等总损 `0.0`；纯相移谱收敛 `0.0021`、总损 `0.3490`；包络畸变谱收敛 `0.4814`（比值 `224.25×`）、总损 `1.3313`。

**易错点**：幅度谱损失归零不代表相位已对齐，重建清晰相位仍需对抗判别器配合。

</details>

<a id="e17-02"></a>

### E17-02 · VQ-VAE 直通估计前向等价与承诺损失解析梯度验证

**题型与难度**：`[T1 热身 · 纸笔与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E03-03 --trace` ｜ **填空自检**：`python3 scripts/omni_lab.py check E03-03`（对应 `§17.2.2`、[`q-e17-04`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1)）。

给定 $\mathbf{Z}_e = \begin{bmatrix}1.2 & -0.7\\ -0.8 & 0.9\end{bmatrix}$、码本 $\mathbf{E} = \begin{bmatrix}1.0 & -1.0\\ -1.0 & 1.0\\ 0.0 & 0.0\end{bmatrix}$ 与 $\beta_{\mathrm{cmt}} = 0.25$，按 STE 与对称损失求最近邻索引、前向偏差、码本损失及 $z_{e,0,0}$ 的承诺偏导：

$$
\mathbf{Z}_q^{\mathrm{STE}} = \mathbf{Z}_e + \mathrm{sg}(\mathbf{Z}_q - \mathbf{Z}_e), \qquad \mathcal{L}_{\mathrm{vq}} = \frac{1}{TD}\lVert \mathrm{sg}[\mathbf{Z}_e] - \mathbf{Z}_q \rVert_F^2 + \frac{\beta_{\mathrm{cmt}}}{TD}\lVert \mathbf{Z}_e - \mathrm{sg}[\mathbf{Z}_q] \rVert_F^2 \tag{S17-2}
$$

式中 $\mathrm{sg}[\cdot]$ 为梯度截断算子，$T = 2, D = 2$，$\mathbf{Z}_q$ 为逐帧最近邻码字矩阵。

<details><summary>展开详解与实测数值验算</summary>

第 0 帧距码字 `0` 平方差 $0.2^2+0.3^2 = 0.13$ 最小，第 1 帧距码字 `1` 平方差 $0.2^2+(-0.1)^2 = 0.05$ 最小，索引为 `[0, 1]`，前向 STE 偏差精确 `0.0`。按全张量均值（$TD = 4$），码本损失 $(0.13+0.05)/4 = 0.045$；解析偏导 $\frac{2\beta_{\mathrm{cmt}}}{TD}(1.2-1.0) = 0.025$，与中心有限差分偏差仅 `2.75 × 10^-12`。

**易错点**：漏除全张量元素数 $TD = 4$ 或漏乘平方求导因子 $2$ 会造成梯度缩放错误。

</details>

<a id="e17-03"></a>

### E17-03 · 码本坍缩与 EMA 加死码过期重启机制修复

**题型与难度**：`[T1 热身 · 零 GPU 仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E03-04 --trace`（对应 `§17.2.2`）。

设 $V = 32, D = 4$，输入 `160` 帧零均值高斯特征（标准差 `0.5`），将 `28` 个码字偏移 `+6.0` 模拟坍缩；在 $\gamma = 0.8, N_{\mathrm{dead}} = 1.5$ 下执行 `4` 轮 EMA 死码过期重启，对比修复前后利用率与困惑度。

<details><summary>展开详解与实测数值验算</summary>

远离流形的死码指示函数恒为零、无法靠常规反向传播游回数据区；EMA 监测平滑频次低于 $N_{\mathrm{dead}}$ 后将其重置为当前批次真实编码帧加微扰。实跑结果：重启前仅 `4/32` 活跃（利用率 `0.125`、困惑度 `3.595`）；经 `4` 轮累计 `33` 次重启后，利用率回满 `1.0`、困惑度升至 `29.021`。

**易错点**：单靠增大 $\beta_{\mathrm{cmt}}$ 救不活零命中死码，必须配合过期重启或重参数化。

</details>

<a id="e17-04"></a>

### E17-04 · 8 级 RVQ 残差信噪比递进、截断等价与轴序桥接

**题型与难度**：`[T2 推导 · 零 GPU 仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E03-08 --trace` ｜ **填空自检**：`python3 scripts/omni_lab.py check E03-08`（对应 `§17.2.3`）。

对 `128` 帧 `8` 维高斯潜态拟合 `8` 级 RVQ（每级 `8` 码字），统计 $Q \in \{1, 2, 4, 8\}$ 级累积 SNR（`dB`），核验前 `4` 级截断与全 `8` 级第 `4` 级的 MSE 等价性，并将 `(128, 8)` 转为码本优先布局。

<details><summary>展开详解与实测数值验算</summary>

每级引入 `3 bit` 在 8 维各向同性高斯上约增 `2.26 dB`。实跑累积 SNR 依次为 `2.256 / 4.482 / 8.975 / 18.116 dB`；因残差逐级线性求和，前 4 级截断与完整 8 级第 4 级严格等价（`truncation_q4_matches_full_stage4 = True`）；转置后轴序形状为 `(8, 128)`。

**易错点**：当分块帧数 $T = Q = 8$ 成方阵时，普通形状断言抓不到 `(T, Q)` 与 `(Q, T)` 静默转置。

</details>

<a id="e17-05"></a>

### E17-05 · 八维 FSQ、六维 LFQ 熵与十三维 BSQ 误差界

**题型与难度**：`[T2 推导 · 纸笔与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E03-09 --trace`（对应 `§17.2.3`）。

核验三类无码本量化器：（1）`[3]^8`、`[4]^8` 词表及 `NeuCodec 50 Hz` 码率与往返误差，并核对 `[8,5,5,5]`（`25 Hz`）与 `[7,5,5,5,5]`（`50 Hz`）；（2）13D/18D BSQ 实测最大平方误差对比上界 $2(1 - 1/\sqrt{L})$；（3）6D LFQ 均匀与坍缩熵损失。

<details><summary>展开详解与实测数值验算</summary>

词表 `[3]^8 = 6,561`、`[4]^8 = 65,536`（`16 bit`），`NeuCodec 50 Hz` 码率为 `800.0 bps`（往返误差 `0.0`）；`[8,5,5,5]` 词表 `1,000`（`249.1446 bps`），`[7,5,5,5,5]` 词表 `4,375`（`604.7534 bps`）。13D BSQ 实测最大误差 `0.665195 < 1.445300` 上界（18D 实测 `0.839749 < 1.528595`）；6D LFQ 均匀熵损 `-3.618314` 远低于坍缩态 `-4.44 × 10^-16`。

**易错点**：错用 `1,024` 换算音频码率会导致 `kbps` 偏低 `2.4%`，音频传输一律用十进制 `1,000`。

</details>

<a id="e17-06"></a>

### E17-06 · Mimi 注意力前十层感受野、并行 Split-RVQ 与 WavLM 蒸馏

**题型与难度**：`[T3 实验 · 纸笔与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E03-10 --trace`（对应 `§17.3.2`、[`q-e17-06`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1)）。

依据 `08_kyutai_mimi_config.json` 核算 `Mimi` 注意力前 SEANet 步幅与感受野（`24 kHz`），对照简化 5 层与 `EnCodec` 10 层；核验 64 帧并行 Split-RVQ 重构 MSE、WavLM 余弦蒸馏损及 `sliding_window = 250` 的真实秒数。

<details><summary>展开详解与实测数值验算</summary>

`Mimi` 注意力前步幅 `960`（`25.0 Hz`）、感受野 `4,280` 点（`178.33 ms`），因 8 层滑窗 Transformer 处于 `25 Hz` 侧，故 `sliding_window = 250` 对应 `250 / 25 = 10.0 s` 而非 `20.0 s`；再经 `2×` 步幅降至 `12.5 Hz`（总步幅 `1,920`）。对照简化 5 层 `4,944` 点、`EnCodec` 步幅 `320`（`75 Hz`）感受野 `1,438` 点（`59.9167 ms`）。实测 Split-RVQ MSE 为 `0.196548`，WavLM 余弦蒸馏损为 `0.208828`。

**易错点**：用出口帧率 `12.5 Hz` 去除 `sliding_window = 250` 会把注意力历史窗高估一倍。

</details>

<a id="e17-07"></a>

### E17-07 · Mimi、Qwen 与四款单流码率核算

**题型与难度**：`[T3 算账 · 纸笔与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E03-11 --trace` ｜ **填空自检**：`python3 scripts/omni_lab.py check E03-11`（对应 `§17.3.2`）。

按十进制比特率式 `(S17-3)` 核算 `Mimi`（`12.5 Hz`, $V=2{,}048$）6/8/16/32 码本、`Qwen3-TTS-12Hz`（16 码本）及四款单流 tokenizer 码率：

$$
R_{\mathrm{bps}} = f_r \sum_{q=1}^{Q} \log_2 V_q \tag{S17-3}
$$

式中 $f_r$ 为帧率（`Hz`），$Q$ 为码本层数，$V_q$ 为第 $q$ 层词表大小。

<details><summary>展开详解与实测数值验算</summary>

`Mimi` 每层为 $12.5 \times 11 = 137.5\ \mathrm{bps}$，故 6/8/16/32-cb 依次为 `0.825 / 1.10 / 2.20 / 4.40 kbps`（8/16/32-cb 对应 `137.5 / 275.0 / 550.0 B/s`，单语义层占比 `12.5% / 6.25% / 3.125%`）；`Qwen3-TTS-12Hz` 同为 `2,200.0 bps`。四款单流理论载荷为：`Single-Codec` `304.6875 bps`、`S3Tokenizer` `316.9925 bps`（13-bit 定长 `325.0 bps`）、`FocalCodec` `162.5 bps`、`TaDiCodec` `87.5 bps`。

**易错点**：将 `12.5 Hz` 误作整数 `12 Hz` 会造成 `4%` 码率偏差。

</details>

<a id="e17-08"></a>

### E17-08 · 转置卷积棋盘混叠与 BigVGAN Snake 周期激活单调性

**题型与难度**：`[T4 进阶 · 推导与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E03-13 --trace`（对应 `§17.4.2`、[`q-e17-07`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1)）。

在 $N_{\mathrm{in}} = 8, S = 2$ 的一维转置卷积上比较 $K = 5$ 与 $K = 4$ 的内部覆盖重数 $m[n]$；并在 `[-2, 2]` 网格验证 `Snake` 激活 $f_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x)$（$\alpha = 2.0$）原点值与非负导数单调性。

<details><summary>展开详解与实测数值验算</summary>

当且仅当 $S \mid K$ 时内部输出点覆盖重数恒定无棋盘涟漪。实跑测得 $K = 5, S = 2$ 重数在 `[2.0, 3.0]` 交替，$K = 4, S = 2$ 恒为 `[2.0, 2.0]`（同理 [`q-e17-07`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) 中 $S = 4$ 须取 $K = 8$）。`Snake` 导数 $f'_\alpha(x) = 1 + \sin(2\alpha x) \ge 0$ 且 $f_2(0) = 0.0$，9 点网格严格单调非减。

**易错点**：排查高频滋滋音时漏查声码器 `(stride, kernel_size)` 整除关系。

</details>

<a id="e17-09"></a>

### E17-09 · 块边界硬切 vs 互补 Hann 窗 OLA 交叉淡化压制咔哒声

**题型与难度**：`[T4 进阶 · 零 GPU 仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E03-15 --trace`（对应 `§17.4.2`、[`q-e17-08`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1)）。

对 `16 kHz` 下 4 段 `40 ms`、`240 Hz` 正弦块（奇数块相移 `0.75 rad`）对比硬切与 `8 ms`（128 点）互补 Hann 窗 OLA 的窗和误差、最大边界差分与咔哒压制倍率。

<details><summary>展开详解与实测数值验算</summary>

互补 Hann 窗满足 $\sin^2 + \cos^2 \equiv 1$，窗和误差精确 `0.0`。硬切最大边界台阶 `0.3435`，经 OLA 降至 `0.0677`，咔哒峰值压制 `5.08×`；工程上须权衡重叠率 $\rho$ 带来的 $\rho/(1-\rho)$ 冗余算力（如 [`q-e17-08`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) 中 $\rho = 0.40$ 增耗 `66.7%`）。

**易错点**：两块反相接近 $180^\circ$ 时线性交叉淡化会在中点出现振幅抵消凹陷，低延迟优先用严格因果环形缓存。

</details>

<a id="e17-10"></a>

### E17-10 · 流式声码器上采样链与四类旗舰系统首包延迟预算

**题型与难度**：`[T4 进阶 · 纸笔核算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E03-16 --trace`（对应 `§17.4.3`、[`q-e17-08`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1)）。

核对 `Code2Wav` `(8,5,4,3)` 叠 `(2,2)` 与 `Mimi` `(2,8,6,5,4)` 总上采样倍率，并核算 `Qwen3-TTS-12Hz`、`Mimi + Moshi`、`CosyVoice 2` 与 `Qwen2.5-Omni` 滑窗 DiT 四类系统的首包延迟。

<details><summary>展开详解与实测数值验算</summary>

两条步幅链连乘均为 `1,920`，乘以 `12.5 Hz` 精确还原 `24 kHz`。四套系统首包延迟：`Qwen3-TTS-12Hz / Code2Wav` 为 `97.0 ms`（`93 + 4 ms`）；`Mimi + Moshi` 与 `CosyVoice 2`（3-token 前瞻）算法下界均为 `160.0 ms`；`Qwen2.5-Omni` 滑窗 DiT（`48` 帧 `50 Hz` 梅尔块 `960 ms` 加 `80 ms` ODE）为 `1,040.0 ms`。

**易错点**：把声码器单次 GPU 耗时（`4 ms`）误当端到端 `TTFA`，漏计攒帧与上游首包等待。

</details>

<a id="e17-11"></a>

### E17-11 · VQ-STE、EMA 死码复活、FSQ 双射编码与 Mimi/MOSS 码率

**题型与难度**：`[T3 实验 · v3 内核核验]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run V3-E17-11 --trace`（`g24_vq_ste_ema_fsq.py`；对应 `§17.2.2`、[`q-e17-05`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1)）。

运行 `g24` 与 `08_kyutai_mimi_config.json` 标本，核验 FSQ `L = [5, 3], q = [1, 0]` 混合进制双射、偶级 `L = [4, 4]` 全覆盖、EMA 死码复活、2 级 RVQ MSE 及 Mimi/MOSS 码率。奇偶统一量化式为：

$$
q_j = \mathrm{round}\!\left(h_j \tanh(z_j) + \delta_j\right) - \delta_j, \qquad \mathrm{ID} = \sum_{j=0}^{d-1} \left(q_j + h_j\right)\prod_{m=j+1}^{d-1} L_m \tag{S17-4}
$$

式中 $L_j$ 为第 $j$ 维级数，$h_j = (L_j - 1)/2$ 为半宽，偶数级取 $\delta_j = 0.5$、奇数级取 $0$，$q_j$ 为中心格坐标。

<details><summary>展开详解与实测数值验算</summary>

`L = [5, 3]` 半宽 `[2, 1]`，平移坐标 `[3, 1]` 得 `ID = 3 × 3 + 1 = 10`，反解回 `[1.0, 0.0]`；偶级 `L = [4, 4]` 加半宽偏移后覆盖全部 `16/16` 个唯一 ID（若漏加 $\delta_j$ 仅覆 `9` 格）。实跑断言：`ema_revived_count = 4`、`rvq_stage_mse = [8.0, 0.0]`；码率 `Mimi 8-RVQ = 1.1 kbps`、`MOSS 32-RVQ = 4.0 kbps`。

**易错点**：偶数级 FSQ 漏写半整数偏移 $\delta_j = 0.5$ 会令隐式词表在零报错下悄然缩水。

</details>

<a id="e17-12"></a>

### E17-12 · Griffin-Lim 与 FGLA 相位恢复（3-4-5 锚点与双音收敛）

**题型与难度**：`[T3 实验 · v3 内核核验]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run V3-E17-12 --trace`（`g25_griffin_lim_phase.py`；对应 `§17.4.1`、[`q-e17-07`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1)）。

验证 3-4-5 幅度投影锚点（$Z = 1.5 + 2.0\mathrm{j}, A = 5.0$），并在 `16 kHz` `512` 点双音（`440 + 880 Hz`, $N_{\mathrm{fft}} = 256, H = 64$）上对比 15 步 GLA 与动量 `0.99` FGLA 谱收敛：

$$
\mathcal{P}_{A}(Z) = A \cdot \frac{Z}{|Z| + \varepsilon} \tag{S17-5}
$$

式中 $A \ge 0$ 为目标幅度，$Z \in \mathbb{C}$ 为当前复谱，$\varepsilon > 0$ 为防零分母稳定项。

<details><summary>展开详解与实测数值验算</summary>

$|1.5 + 2.0\mathrm{j}| = 2.5$，缩放 $5.0/2.5 = 2.0$ 输出精确 $3.0 + 4.0\mathrm{j}$（模长 `5.0`；同理 [`q-e17-07`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1) 中 $A=10, Z=3+4\mathrm{j}$ 输出 $6+8\mathrm{j}$）。双音初始谱收敛 `0.620413`，15 步 GLA 降至 `0.154352`，FGLA 降至 `0.051227`（`fgla_beats_gla = True`）。

**易错点**：$|Z| = 0$ 的静音点未加 $\varepsilon$ 保护会产生 `NaN` 污染整帧逆 STFT。

</details>

---

## 正文章尾思考题补充点拨

- **[`q-e17-01`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1)（Thinker–Talker 解耦与 `R:W = 5:15` 吞吐边界）**：多码本高频声学拟合梯度直接反传进语言主干会改写底层语义表示几何，从而在 `VoiceBench` 上引发显著“语音税”；采用 Thinker–Talker 解耦可把声学拟合隔离在下游。按式 `(17-1)` 以 `R:W = 5:15` 驱动 `25 Hz` 声学流，不断流的最低稳态吐字速率为 $r_{\mathrm{think}} \ge 25 \times (5/15) = 25/3 \approx \mathbf{8.33\ \mathrm{tok/s}}$；当后端拥塞跌破该下界时，即便首包起播很快，持续播报数秒后仍会因声学队列耗尽而出现周期性欠载卡顿、插入静音空拍或拉长机械停顿。
- **[`q-e17-02`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1)（双流卫生屏蔽重归一化与 `g2pW` 候选掩码）**：禁用排版符 `**`、`#`、`` ` `` 共占 $P_{\mathcal{F}} = 50\%$，按式 `(17-2)` 将其 logit 置 $-\infty$ 后剩余合法概率池为 $1 - 0.50 = 0.50$，重归一化得“方案” $30\% / 0.50 = \mathbf{60\%}$、“路线” $20\% / 0.50 = \mathbf{40\%}$，两者相对比例仍严格保持 `3:2`。结合式 `(17-3)`，`g2pW` 用示性掩码将归一化锁定在单字合法发音集 $\mathcal{C}(c_i)$ 内以杜绝越界读音；同理，语音卫生屏蔽只能施加在独立分叉的口语播报流上，不能在同时承载 JSON 工具调用的单一主干文本流中封禁 `{}`，否则会直接阻断结构化参数生成。
- **[`q-e17-08`](../chapters/06_discrete-quantization-neural-codecs-part1.md#sec-6-1)（因果环形缓存与 `TTFA <= 140 ms` 预算）**：4 层因果卷积（$K_l = 3, d_l \in \{1, 2, 4, 8\}$）总环形缓存帧数为 $\sum_l (K_l - 1)d_l = 2 \times (1 + 2 + 4 + 8) = \mathbf{30}$ 帧；非因果 `40%` 重叠 OLA 的冗余算力倍率为 $1 / (1 - 0.40) \approx \mathbf{1.67\times}$（增耗 `66.7%`）；目标 `TTFA <= 140 ms` 可按首词语义准备 `45 ms`、Talker 首块生成 `55 ms`、因果声码 `15 ms`、网络与播放缓冲 `20 ms` 分配（合计 `135 ms <= 140 ms`）。
