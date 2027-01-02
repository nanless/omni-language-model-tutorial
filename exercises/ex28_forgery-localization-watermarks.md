# 配套纯题解 · 第 28 章 · 局部深度伪造定位、主动音频水印、声纹匿名化与全球法规合规

🌐 **简体中文** ｜ [English](../exercises_en/ex28_forgery-localization-watermarks.md)

> [第 28 章](../chapters/33_deepfake-tfl-anonymization-watermarks.md)独立纯题解（《卷七》），收录全部 **11** 题（`E28-01` ～ `E28-11`），同步覆盖正文章尾 `q-e28-01` ～ `q-e28-08` 核验。统一复现：`python3 scripts/omni_lab.py run <cli_spec_id> --trace`。

| 题号 | CLI 规格 | 题型与难度 | 核心主题与正文对照 |
|---|---|---|---|
| [E28-01](#e28-01) | `E16-07` | `[T2 推导]` | 后置波形扩频水印与精确二项检验 · [`q-e28-05`](../chapters/33_deepfake-tfl-anonymization-watermarks.md#sec-33-1) |
| [E28-02](#e28-02) | `E16-08` | `[T3 实验]` | AudioMarkBench 神经 RVQ 重编码洗白实证 |
| [E28-03](#e28-03) | `E16-09` | `[T3 实验]` | 潜空间脏纸水印跨未见 RVQ 存活 · [`q-e28-06`](../chapters/33_deepfake-tfl-anonymization-watermarks.md#sec-33-1) |
| [E28-04](#e28-04) | `E16-10` | `[T4 系统] ★` | Redwing 图拉普拉斯离散 token 谱衰减定理 |
| [E28-05](#e28-05) | `E16-11` | `[T4 系统] ★` | 香农水印容量、Platt 校准与碎片归零 · [`q-e28-02`](../chapters/33_deepfake-tfl-anonymization-watermarks.md#sec-33-1) |
| [E28-06](#e28-06) | `E16-12` | `[T2 推导]` | PeakNetFP 抗变速三峰指纹 · [`q-e28-07`](../chapters/33_deepfake-tfl-anonymization-watermarks.md#sec-33-1) |
| [E28-07](#e28-07) | `E16-14` | `[T1 热身]` | 全球音频 AI 法规合规矩阵审计 · [`q-e28-08`](../chapters/33_deepfake-tfl-anonymization-watermarks.md#sec-33-1) |
| [E28-08](#e28-08) | `V3-E28-08` | `[T3 实验]` | ASVspoof 5 minDCF、min-tDCF 与 C_llr · [`q-e28-03`](../chapters/33_deepfake-tfl-anonymization-watermarks.md#sec-33-1) |
| [E28-09](#e28-09) | `V3-E28-09` | `[T3 实验]` | McAdams 共轭极角弯曲与潜水印 BER · [`q-e28-04`](../chapters/33_deepfake-tfl-anonymization-watermarks.md#sec-33-1) |
| [E28-10](#e28-10) | `V3-E28-10` | `[T2 推导]` | 全球 7 项音频 AI 法规（HB-06 §3.4）合规盘点 |
| [E28-11](#e28-11) | `V3-E28-11` | `[T2 推导]` | PartialSpoof 20 ms 帧定位与 144 语料红绿灯 · [`q-e28-01`](../chapters/33_deepfake-tfl-anonymization-watermarks.md#sec-33-1) |

<a id="e28-01"></a>

### E28-01：`[T2 推导 · 零 GPU 核验]` 后置波形扩频水印嵌入与精确二项显著性检验

- **CLI**：`python3 scripts/omni_lab.py run E16-07 --trace`
- **题干**：`16 kHz / 1.0 s` 语音以 $\alpha_{\mathrm{wm}} = 0.024$ 嵌 `K = 16` 比特波形扩频水印（密钥 `1607`）。核验 SNR、干净与 `15 dB AWGN + 6.8 kHz LPF` 下 BER，并手算全中（$M = 16$）与 `q-e28-05` 错半（$M = 8$）的精确单侧 $p$ 值。

$$
p_{\mathrm{val}}(M, K) = 2^{-K}\sum_{m=M}^{K}\binom{K}{m},
\qquad
z = \frac{M - K/2}{\sqrt{K/4}}
\tag{S28-1}
$$

式中 $K, M$ 为载荷总位数与正确命中位数，$p_{\mathrm{val}}$ 为单侧二项尾概率，$z$ 为正态近似统计量。

<details><summary>参考详解与数值验算</summary>

1. $M = 16$ 得 $p_{\mathrm{val}} = 2^{-16} = \mathbf{1.526\times 10^{-5}}$（$z = 4.0$）；`q-e28-05` $M = 8$ 得 $p_{\mathrm{val}} = (65536 + 12870)/131072 = \mathbf{0.598190}$，无显著性。
2. 实测嵌入 SNR `32.40 dB`，干净与 `15 dB AWGN + 6.8 kHz LPF` 均保持 `BER = 0.0`、$p_{\mathrm{val}} = 1.526\times 10^{-5}$。

</details>

- **一句话易错点**：只报 BER 不报位数 $K$ 与二项 $p$ 值缺乏统计效力——4 位全中随机误报高达 `6.25%`。

<a id="e28-02"></a>

### E28-02：`[T3 实验 · 零 GPU 仿真]` AudioMarkBench 神经 RVQ 编解码重编码洗白实证

- **CLI**：`python3 scripts/omni_lab.py run E16-08 --trace`
- **题干**：将 `32.40 dB` 波形水印语音穿过 4 码本、32 质心、16 维潜空间、`3.2 kHz` 带限 RVQ（种子 `1608`），记录重建 SNR、量化 MSE、错比特数、BER 与二项 $p$ 值。

<details><summary>参考详解与数值验算</summary>

1. 重建 SNR 仍达 `21.55 dB`、RVQ MSE 仅 `0.0006`，人耳听感清晰；但 16 比特翻转 `10` 位，`BER = 0.625`、$p_{\mathrm{val}} = 0.8949$，水印彻底洗白。
2. 神经声码器仅保感知主子空间而丢弃高频微幅相位残差，后置波形水印随冗余残差一同被抹除。

</details>

- **一句话易错点**：人声重建清晰（`21.55 dB`）并不意味着后置波形水印尚存，须以检测器 BER 与 $p$ 值为准。

<a id="e28-03"></a>

### E28-03：`[T3 实验 · 零 GPU 仿真]` 编解码潜空间脏纸水印跨未见 RVQ 编解码存活检验

- **CLI**：`python3 scripts/omni_lab.py run E16-09 --trace`
- **题干**：在低频感知 DCT 潜空间以 $\Delta = 1.20$ 嵌 16 比特脏纸水印（密钥 `1609`），过未见 4 层 RVQ（种子 `1699`）并加 `20 dB` 噪声，记 SNR、BER 与 $p$ 值；并算 `q-e28-06` 宿主 `+0.71`、目标 `+1`、$\Delta = 0.50$ 的修正量。

$$
\mathbf{z}_{\mathrm{wm}} = \mathbf{z} + \mathbf{P}^{\top}\!\bigl(\Delta\,\tilde{\mathbf{b}} - \mathbf{P}\mathbf{z}\bigr),
\qquad
\hat{\mathbf{s}} = \mathbf{P}\hat{\mathbf{z}} = \Delta\,\tilde{\mathbf{b}} + \mathbf{P}\boldsymbol{\eta}_{\mathrm{codec}}
\tag{S28-2}
$$

式中 $\mathbf{z}$ 为宿主潜向量，$\mathbf{P}$ 为密钥正交投影阵，$\tilde{\mathbf{b}}$ 为双极载荷，$\Delta$ 为裕量，$\boldsymbol{\eta}_{\mathrm{codec}}$ 为重编码噪声。

<details><summary>参考详解与数值验算</summary>

1. 嵌入 SNR `18.02 dB`、未见 RVQ 重建 `21.98 dB`；干净与纯未见 RVQ 均 `BER = 0.0`（$p = 1.526\times 10^{-5}$），叠 `20 dB` 白噪后仅翻 2 位（`BER = 0.125`, $p = 0.00209$）。
2. `q-e28-06`：修正量 $0.50 - 0.71 = \mathbf{-0.21}$ 精准擦除宿主干扰；叠 `-0.10` 噪声后接收投影 `+0.40 > 0`，符号零翻转。

</details>

- **一句话易错点**：跨编解码存活测试必须使用训练未见的独立码本种子，严防码本泄漏虚高存活率。

<a id="e28-04"></a>

### E28-04：`[T4 系统 · 零 GPU 仿真] ★` Redwing 图拉普拉斯离散 token 水印谱衰减定理核验

- **CLI**：`python3 scripts/omni_lab.py run E16-10 --trace`
- **题干**：$V = 32$、4 簇、簇内转移 `0.90`、驻留 `0.40`（$\gamma = 0.60$）、长 `240`、偏置 `1.6`、重分词 $r = 2$（种子 `1610`），核验 $\lambda_2$、两步衰减 $(1 - \gamma\lambda_2)^2$、狄利克雷能量及重分词后 $z$ 分数。

$$
\mathcal{E}(\mathbf{f}) = \mathbf{f}^{\top}\mathbf{L}_{\mathrm{rw}}\mathbf{f},
\qquad
\mathbf{T}^r \mathbf{f}_2 = (1 - \gamma\lambda_2)^r \mathbf{f}_2
\tag{S28-3}
$$

式中 $\mathbf{L}_{\mathrm{rw}}$ 为声学近邻图随机游走拉普拉斯阵，$\mathbf{f}_2, \lambda_2$ 为其 Fiedler 特征向量与特征值，$\gamma$ 为跳出概率，$r$ 为重分词步数。

<details><summary>参考详解与数值验算</summary>

1. $\lambda_2 = 0.06933$，两步理论衰减 `0.91854`，特征残差达到机器精度级（$< 10^{-12}$）；狄利克雷能量 Redwing 仅 `0.0947` 对随机哈希 `0.9766`。
2. `82.92%` token 改写下随机哈希 $z$ 从 `9.553` 塌至 `0.645`，Redwing 从 `8.779` 稳守 **`6.971`**。

</details>

- **一句话易错点**：将文本随机红绿表照搬到离散语音 token 上，一遇重分词近邻替换检测信号立刻归零。

<a id="e28-05"></a>

### E28-05：`[T4 系统 · 推导与实验] ★` 重编码香农水印容量对比与 PartialSpoof Platt 概率校准

- **CLI**：`python3 scripts/omni_lab.py run E16-11 --trace`
- **题干**：（1）对比波形信道（`2,000 Hz, -14 dB`）与潜空间信道（`1,200 Hz, +6 dB`）香农容量；（2）验前 4 句 Platt 校准在留出集 `[4:]` 的 ECE 降幅；（3）算 `q-e28-02` 碎片 IoU 与 6 帧 FSM 输出。

$$
C_{\mathrm{wm}} = B_{\mathrm{eff}}\log_2\!\bigl(1 + 10^{\mathrm{SNR}_{\mathrm{eff}}/10}\bigr),
\qquad
\hat{p}_t = \sigma_{\mathrm{sig}}(a\,z_t + b)
\tag{S28-4}
$$

式中 $B_{\mathrm{eff}}, \mathrm{SNR}_{\mathrm{eff}}$ 为有效带宽与重编码信噪比，$z_t$ 为原始 logit，$a, b$ 为 Platt 校准参数。

<details><summary>参考详解与数值验算</summary>

1. 波形信道 `112.64 bps` 对潜空间 `2,779.75 bps`，倍率 **`24.68×`**。前 4 句拟合 $a^\star = 7.079, b^\star = 14.893$，留出集 ECE 从 `0.2019` 降至 `0.0172`（`11.7×`）。
2. `q-e28-02`：`[0.40, 0.48]` 与 `[0.52, 0.60]` 相对 `[0.40, 0.60]` 的区间 IoU 均为 `0.40 < 0.50`，致 `Seg-F1@0.5` 归零；6 帧 `[0.12, 0.56, 0.85, 0.44, 0.88, 0.15]` 过滞回 FSM（`0.65 / 0.38 / L>=3`）输出 `[0, 0, 1, 1, 1, 0]`。

</details>

- **一句话易错点**：Platt 参数必须在独立验证集拟合并于留出集评估，不可在测试集上同源拟合自测。

<a id="e28-06"></a>

### E28-06：`[T2 推导 · 零 GPU 仿真]` PeakNetFP 稀疏频谱峰点云指纹抗变速检索验证

- **CLI**：`python3 scripts/omni_lab.py run E16-12 --trace`
- **题干**：三峰 `(1.0, 2.0, 5.0) s`（`q-e28-07` 为 `(1.2, 2.4, 6.0) s`）经 `1.35×` 拉伸，比对 Shazam $\Delta t_{12}$ 与 `PeakNetFP` 对数时间比 $\rho_{123}$，并在 5 首曲库加 `12 dB` 噪下核对 `0.75× / 1.00× / 1.35×` Top-1 命中率。

$$
\rho'_{ijk} = \ln\frac{t'_k - t'_i}{t'_j - t'_i} = \ln\frac{s(t_k - t_i)}{s(t_j - t_i)} = \rho_{ijk}
\tag{S28-5}
$$

式中 $t_i < t_j < t_k$ 为三峰时间戳，$s > 0$ 为变速倍率，$\rho_{ijk}$ 为对数间隔比不变量。

<details><summary>参考详解与数值验算</summary>

1. $\Delta t_{12}$ 由 `1.00 s` 变为 `1.35 s` 失配，而两组三峰的 $\rho_{123}$ 均恒定为 $\ln 4 = \mathbf{1.3863}$。
2. 第 0 首提 `15` 峰建 `270` 条三元组哈希：`1.00×` 均 `100.0%`，但 `0.75× / 1.35×` 下 Shazam 双跌 `0.0%`，`PeakNetFP` 三档全 `100.0%`。

</details>

- **一句话易错点**：依赖绝对时差的双峰指纹只需轻微变速就会彻底脱靶。

<a id="e28-07"></a>

### E28-07：`[T1 热身 · 合规矩阵]` 全球音频 AI 法规合规矩阵自动审计

- **CLI**：`python3 scripts/omni_lab.py run E16-14 --trace`
- **题干**：审计欧中美 5 套跨区音频配置及 `q-e28-08` 产品甲（5 万月活播客仅 C2PA 2.1）与产品乙（职场情绪打分并无释放存声纹）的违规项。

<details><summary>参考详解与数值验算</summary>

1. 5 场景裁定：欧盟职场情绪 `PROHIBITED`、单层 C2PA `HIGH_RISK_SINGLE_LAYER`、缺 `GB 45438-2025` 隐标 `NON_COMPLIANT`、美国外呼命中 `3` 项违规（TCPA / BIPA / ELVIS）且加州 8 万月活按 `CA SB 1000` 零门槛判 `NON_COMPLIANT`（`NO FAKES Act` 为 `PENDING_NOT_ENACTED`）、全配齐 `COMPLIANT`。
2. `q-e28-08`：产品甲违 `CA SB 1000` 缺公开检测器、缺抗洗白潜水印与缺中国隐标；产品乙触 EU Art. 5 绝对禁令与伊州 BIPA SB 2979 按人追偿，须下线情绪打分并补书面授权。

</details>

- **一句话易错点**：`CA SB 1000` 取消 100 万月活门槛后，中小体量产品同样须提供公开免费检测工具。

<a id="e28-08"></a>

### E28-08：`[T3 实验 · 零 GPU 核验]` ASVspoof 5 独立 minDCF（β=1.90）、串联 min-tDCF 与 C_llr 校准核验

- **CLI**：`python3 scripts/omni_lab.py run V3-E28-08 --trace`
- **题干**：按 $C_{\mathrm{miss}} = 1, C_{\mathrm{fa}} = 10, \pi_{\mathrm{spf}} = 0.05$ 算 $\beta_{\mathrm{dcf}}$，在 400 样本（种子 `20262808`）上验 `minDCF / min-tDCF / EER / C_llr`；并手算 `q-e28-03` 8 样本阈值 `0.0` vs `-0.5` 的归一化 DCF。

$$
\beta_{\mathrm{dcf}} = \frac{C_{\mathrm{miss}}(1 - \pi_{\mathrm{spf}})}{C_{\mathrm{fa}}\,\pi_{\mathrm{spf}}},
\qquad
C_{\mathrm{llr}} = \frac{1}{2\ln 2}\left(\frac{1}{N_+}\sum_{y_n=1}\ln(1 + e^{-\ell_n}) + \frac{1}{N_-}\sum_{y_n=0}\ln(1 + e^{+\ell_n})\right)
\tag{S28-6}
$$

式中 $\pi_{\mathrm{spf}}$ 为伪造先验，$\ell_n$ 为对数似然比得分，$N_+, N_-$ 为真假样本数。

<details><summary>参考详解与数值验算</summary>

1. $\beta_{\mathrm{dcf}} = 0.95 / 0.50 = \mathbf{1.90}$；全零弃权 $\ell_n \equiv 0$ 恒得 $C_{\mathrm{llr}}(0) = \mathbf{1.000000\ \mathrm{bit}}$。实测 `minDCF = 0.0335`、`min-tDCF = 0.0750`、`EER = 0.0150`、系统 $C_{\mathrm{llr}} = \mathbf{0.215972\ \mathrm{bit}}$。
2. `q-e28-03`：真 `[4.0, 3.0, 1.0, -0.5]`、假 `[0.5, -1.0, -2.0, -3.0]`，阈值 `0.0` 得 `DCF = 0.7250`，阈值 `-0.5` 降至 `0.2500`。

</details>

- **一句话易错点**：$C_{\mathrm{llr}} > 1\ \mathrm{bit}$ 意味着分数校准劣于无信息基线，即便 EER 低也须先校准。

<a id="e28-09"></a>

### E28-09：`[T3 实验 · 零 GPU 核验]` McAdams 共轭极角弯曲实系数恒等验证与潜空间扩频水印 BER 测试

- **CLI**：`python3 scripts/omni_lab.py run V3-E28-09 --trace`
- **题干**：三对共轭 LPC 极点（角 `[0.45, 1.15, 2.05]`、半径 `[0.92, 0.88, 0.85]`）验 $\alpha = 0.8$ 实系数残差与稳定性、$\alpha = 1.0$ 恒等误差（呼应 `q-e28-04`）；并在 512 维潜向量测 16 比特强度 `0.3` 扩频水印无噪与 $\sigma = 1.5$ 强噪 BER。

$$
\phi'_k = \operatorname{sign}(\phi_k)\,\lvert \phi_k \rvert^{\alpha},
\qquad
\tilde{A}(z) = \prod_{k=1}^{P}\bigl(1 - r_k e^{\mathrm{j}\phi'_k} z^{-1}\bigr)
\tag{S28-7}
$$

式中 $r_k < 1, \phi_k$ 为极点模长与辐角，$\alpha$ 为弯曲指数，$\tilde{A}(z)$ 为弯曲后声道多项式。

<details><summary>参考详解与数值验算</summary>

1. 共轭成对弯曲且 $r_k < 1$ 保实系数稳定：实测最大虚部残差 `0.0`、最大半径 `0.92`，$\alpha = 1.0$ 恒等误差达到机器精度级（$< 10^{-12}$）。
2. 潜空间扩频水印 SNR `9.5991 dB`，无噪 `BER = 0.0`，$\sigma = 1.5$ 强噪下 `BER = 0.1875`。

</details>

- **一句话易错点**：破坏共轭对称或令极点半径 $\ge 1$ 会导致复系数失真或滤波器发散啸叫。

<a id="e28-10"></a>

### E28-10：`[T2 推导 · 法规盘点]` 全球 7 项音频 AI 法规（含 EU AI Act / GB 45438 / CA SB 1000）合规盘点

- **CLI**：`python3 scripts/omni_lab.py run V3-E28-10 --trace`
- **题干**：解析 [HB-06 §3.4](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-4) 法规总表，核对 `REG-01` ～ `REG-07` 总数、生效/立法与审议中分布及三大锚点法规齐备性。

<details><summary>参考详解与数值验算</summary>

1. 精确解析 `7` 项（`REG-01..REG-07`）：已生效/已立法 `6` 项，立法审议中 `1` 项（联邦 `NO FAKES Act`）。
2. EU AI Act、中国 GB 45438-2025 与加州 SB 1000 三大锚点全齐备，可一键映射进发版门禁 $\mathcal{G}_{\mathrm{ship}}$。

</details>

- **一句话易错点**：审议中法案不可与已生效法规混记，审计表须按法域区分现行效力状态。

<a id="e28-11"></a>

### E28-11：`[T2 推导 · 标本审计]` PartialSpoof 20 ms 帧级篡改定位与 144 语料四层许可红绿灯审计

- **CLI**：`python3 scripts/omni_lab.py run V3-E28-11 --trace`
- **题干**：解析 `SPEC-15` `rt_partialspoof_004`（`3,420 ms / 20 ms`）核对总帧数、篡改帧区间与占比（呼应 `q-e28-01` 整句稀释）；并统计 SSOT 144 个活跃语料的许可红绿灯分布。

<details><summary>参考详解与数值验算</summary>

1. 总帧 `171` 帧，篡改帧闭区间 `56..92` 共 `37` 帧、占 `0.2164`（`21.64%`）。`q-e28-01` 中 `10 s` 改 `0.4 s` 会被全局池化稀释 25 倍，`SAL` 段内一致聚类可免边界接缝假设实现精准定位。
2. 144 活跃语料分布：绿灯 `35`、黄灯 `60`、红灯 `49`，合计 `144` 闭合。

</details>

- **一句话易错点**：闭区间帧数须加 1（`92 - 56 + 1 = 37`），少算一帧会令边界标签整体错移 `20 ms`。
