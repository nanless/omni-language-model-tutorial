# 卷七独立题解 · 第 37 章 · 空间声场、麦克风阵列与具身音视频交互专题

🌐 **简体中文** ｜ [English](../exercises_en/ex37_elective-spatial-arrays-avatars-embodied.md)

> 本册为[第 37 章 · 空间声场、麦克风阵列与具身音视频交互专题](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-01)独立纯题解，覆盖全部 **11** 题（`E37-01` ～ `E37-11`），对齐正文章尾 `q-e37-01` ～ `q-e37-11` 与 `E18 / E19 / V3-E37` CLI 核。
>
> - **返回正文**：[第 37 章正文](../chapters/37_elective-spatial-arrays-avatars-embodied.md) ｜ **实验入口**：`python3 scripts/omni_lab.py run <cli_spec_id> --trace`

## 题号与 CLI 复现索引

> **CLI 兼容映射注记**：下表 `E37-01` ～ `E37-09` 绑定的 `E18-*` / `E19-*` 为历史兼容 `cli_spec_id`，其 CLI 兼容读数来自 `schema/exercise_registry_v3.json` 绑定的冻结物理基线套件（保留向后兼容），手算推导与正文 `q-e37-01` ～ `q-e37-09` 一一对应；`E37-10` 与 `E37-11` 直接运行新版 `V3-E37-10` / `V3-E37-11` 内核。

| 题号 | 难度 / 题型 | CLI ID | 关联正文与核验核心 |
|---|---|---|---|
| [`E37-01`](#e37-01) | T1 · 互谱符号 | `E18-01` | [`q-e37-01`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-01) `GCC-PHAT` 符号与 4 麦 ULA |
| [`E37-02`](#e37-02) | T2 · 闭式推导 | `E18-03` | [`q-e37-02`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-02) 2 麦 MVDR 与相位破坏律 |
| [`E37-03`](#e37-03) | T3 · 群论证明 | `E18-04` | [`q-e37-03`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-03) AmbiX `SO(3)` 守恒与 OA |
| [`E37-04`](#e37-04) | T2 · 投影手算 | `E18-07` | [`q-e37-04`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-04) 3 维 OPD、OA 与 FOA 定位 |
| [`E37-05`](#e37-05) | T2 · 评测治理 | `E18-12` | [`q-e37-05`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-05) 音素幻觉、URGENT 与四层许可 |
| [`E37-06`](#e37-06) | T3 · 物理核算 | `E19-02` | [`q-e37-06`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-06) 混淆锥、伪扩散度与 `SING` |
| [`E37-07`](#e37-07) | T2 · 延迟双耳 | `E19-03` | [`q-e37-07`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-07) `5 ms` 梳状墙与共享双耳掩码 |
| [`E37-08`](#e37-08) | T3 · 多时钟 | `E19-08` | [`q-e37-08`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-08) 晶振漂移、重采样与 PTS 锁相 |
| [`E37-09`](#e37-09) | T2 · 稳态阻尼 | `E19-10` | [`q-e37-09`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-09) SyncNet 盲点、双锚点与收口 |
| [`E37-10`](#e37-10) | T3 · 门控实验 | `V3-E37-10` | [`q-e37-10`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-10) 抽帧节流、GUI 门控与 `G40` |
| [`E37-11`](#e37-11) | T3 · 急停实验 | `V3-E37-11` | [`q-e37-11`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-11) `Case-09` 急停、眼镜与 `G40` FOA |

---

> **CLI 兼容提示（`E37-01` ～ `E37-09`）**：以下 9 题的 CLI 兼容读数来自 `schema/exercise_registry_v3.json` 绑定的冻结物理基线套件（保留向后兼容），手算推导与正文 `q-e37-01` ～ `q-e37-09` 一一对应。

<a id="e37-01"></a>

### E37-01 · G40 GCC-PHAT 互谱符号与 $k_{\mathrm{lag}}$

- **题型**：T1 频域相位 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E18-01 --trace` ｜ **正文**：[`q-e37-01`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-01)
- **题干**：对 $x_2[n]=x_1[n-2]$ 比较 $X_2 X_1^*$ 与 $X_1 X_2^*$ 相关峰落点，核对 `G40` 的 `k_lag=+2`，说明为何不可裸用 $\tau$。

$$R_{21}(\omega_m) = \frac{X_2(\omega_m)X_1^*(\omega_m)}{|X_2 X_1^*|} = e^{-\mathrm{j}\omega_m k_0} \xrightarrow{\mathrm{IFFT}} \delta[k - k_0], \qquad R_{12}(\omega_m) \xrightarrow{\mathrm{IFFT}} \delta[k + k_0] \tag{S37-1}$$

式中 $X_1, X_2$ 为麦 1 与麦 2 信号的离散傅里叶频谱，$\omega_m$ 为第 $m$ 个离散角频率，$k_0 = +2$ 为麦 2 相对麦 1 的样点滞后，$R_{21}, R_{12}$ 为两种共轭顺序的归一化互谱，$\delta[\cdot]$ 为单位脉冲。

<details><summary>展开详解与数值验算</summary>

1. **符号落点与命名契约**：式 `(37-2)` 采用 $X_2 X_1^*$ 时，IFFT 正指数与 $e^{-\mathrm{j}\omega_m k_0}$ 在 $k=\mathbf{+2}$ 抵消出峰；误用 $X_1 X_2^*$ 则镜像翻转至 **`-2`** 令左右方位颠倒。全书 `N2` 已将裸 $\tau \in [0,1]$ 专留流匹配时间，故样点滞后须记为 $k_{\mathrm{lag}}$。
2. **CLI 兼容读数（`E18-01`，冻结基线套件）**：4 麦 ULA 原始单麦 SINR `-0.043 dB`、DSB `7.025 dB`、MVDR 干扰抑至 `-57.254 dB`、输出 SINR **`25.076 dB`**（胜 DSB `+18.051 dB`）。

</details>

**易错点**：互谱共轭位置写反只差一个负号，上线前须用正负已知延迟扫测双向校验。

---

<a id="e37-02"></a>

### E37-02 · 2 麦半波长 MVDR 与相位破坏律

- **题型**：T2 推导 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E18-03 --trace` ｜ **正文**：[`q-e37-02`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-02)
- **题干**：推 $\mathbf{a}_s=[1,1]^\top, \mathbf{a}_i=[1,-1]^\top$ 的 MVDR 权重 $[0.5, 0.5]^\top$ 并验零陷；求 $\sigma_\phi=60^\circ$ 相干保留率与漏能比，阐明“先阵列、后编码”。

$$\mathbf{w}_{\mathrm{MVDR}} = \frac{\mathbf{R}_{nn}^{-1}\mathbf{a}_s}{\mathbf{a}_s^H\mathbf{R}_{nn}^{-1}\mathbf{a}_s} = \frac{1}{2}\begin{bmatrix}1\\1\end{bmatrix}, \qquad \eta_{\mathrm{coh}}(\sigma_\phi) = \left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2}, \qquad \eta_{\mathrm{leak}} = 1 - \eta_{\mathrm{coh}} \tag{S37-2}$$

式中 $\mathbf{R}_{nn}$ 为干扰加白噪协方差阵，$\sigma_\phi$ 为通道相位抖动半宽（弧度），$\eta_{\mathrm{coh}}, \eta_{\mathrm{leak}}$ 为相干保留与漏能比。

<details><summary>展开详解与数值验算</summary>

1. **闭式与零陷**：因 $\mathbf{a}_s^H\mathbf{a}_i=0$，有 $\mathbf{R}_{nn}^{-1}\mathbf{a}_s=\sigma_w^{-2}\mathbf{a}_s$，得 $\mathbf{w}_{\mathrm{MVDR}}=[0.5,0.5]^\top$；目标响应 $\mathbf{w}^H\mathbf{a}_s=\mathbf{1.0}$，干扰响应 $\mathbf{w}^H\mathbf{a}_i=\mathbf{0.0}$。
2. **相位破坏**：$\sigma_\phi = \pi/3$ 时 $\eta_{\mathrm{coh}} = ((\sqrt{3}/2)/(\pi/3))^2 = \mathbf{68.39\%}$，漏能比 $\eta_{\mathrm{leak}} = \mathbf{31.61\%}$（零陷暴跌约 `14.7 dB`）。独立单路编解码会破坏通道相位差，故必须在同步 PCM 域先做阵列再编码。
3. **CLI 兼容读数（`E18-03`，冻结基线套件）**：线性 MVDR 伪影为 `0.0`（SDR = AB-SDR = `13.0302 dB`）；非线性单麦降噪 SDR `11.4455 dB` 而 AB-SDR 跌至 `2.1606 dB`。

</details>

**易错点**：计算 $\sin(\sigma_\phi)/\sigma_\phi$ 时角度必须先换弧度（$60^\circ = \pi/3$），误用度数会得到严重错误结果。

---

<a id="e37-03"></a>

### E37-03 · AmbiX FOA SO(3) 旋转守恒与声强等变证明

- **题型**：T3 证明 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E18-04 --trace` ｜ **正文**：[`q-e37-03`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-03)
- **题干**：据式 `(37-4)` 证任意 $\mathbf{R}\in\mathrm{SO}(3)$ 下 $W_{\mathrm{FOA}}$ 不变、逐帧能量守恒及声强等变 $\mathbf{I}'_{\mathrm{xyz}}=\mathbf{R}\mathbf{I}_{\mathrm{xyz}}$，并核 `G40` 误差（`< 1e-12`）。

$$\mathbf{D}_{\mathrm{AmbiX}}^\top \mathbf{D}_{\mathrm{AmbiX}} = \begin{bmatrix}1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{P}\mathbf{R}^\top\mathbf{R}\mathbf{P}^\top\end{bmatrix} = \mathbf{I}_4, \qquad \mathbf{I}'_{\mathrm{xyz}} = \operatorname{Re}\bigl(W_{\mathrm{FOA}}^{*\prime}(\mathbf{R}\mathbf{v}_{\mathrm{xyz}})\bigr) = \mathbf{R}\,\mathbf{I}_{\mathrm{xyz}} \tag{S37-3}$$

式中 $\mathbf{D}_{\mathrm{AmbiX}}$ 为 `4×4` 旋转阵，$\mathbf{P}$ 为 `[X,Y,Z] → [Y,Z,X]` 置换阵，$\mathbf{R}\in\mathrm{SO}(3)$，$\mathbf{I}_{\mathrm{xyz}}$ 为有功声强。

<details><summary>展开详解与数值验算</summary>

1. **三项证明**：首行 `[1,0,0,0]` 保证 $W'_{\mathrm{FOA}}\equiv W_{\mathrm{FOA}}$；正交性 $\mathbf{D}^\top\mathbf{D}=\mathbf{I}_4$ 保证 $\|\mathbf{b}'[n]\|_2^2=\|\mathbf{b}[n]\|_2^2$；反置换回笛卡尔序得 $\mathbf{v}'_{\mathrm{xyz}}=\mathbf{R}\mathbf{v}_{\mathrm{xyz}}$，实阵 $\mathbf{R}$ 可提至 $\operatorname{Re}$ 外即证 $\mathbf{I}'_{\mathrm{xyz}}=\mathbf{R}\mathbf{I}_{\mathrm{xyz}}$。
2. **实跑核验与 CLI 兼容读数（`E18-04`，冻结基线套件）**：`G40` 全向不变误差 `0.0`、逐帧能量误差 `1.78e-15`、声强等变 `1.39e-17`（均 `< 1e-12`）。冻结基线套件 `E18-04` 测得纯增强 WER `20.809%` 劣于原声 `17.81%`，对半回混 $\alpha=0.5$ 压至 **`13.094%`**。

</details>

**易错点**：AmbiX 通道顺序为 `[W, Y, Z, X]`，漏乘置换阵 $\mathbf{P}\mathbf{R}\mathbf{P}^\top$ 会导致左右前后轴全部错位。

---

<a id="e37-04"></a>

### E37-04 · OPD 分解与观测回混（OA）手算

- **题型**：T2 手算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E18-07 --trace` ｜ **正文**：[`q-e37-04`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-04)
- **题干**：复算 §37.2.1 三维例在 $\alpha=1.0$ 与 `0.5`（$\lambda_{\mathrm{art}}=10$）下的 SDR、$\mathrm{SAR}_{\mathrm{tgt}}$ 与 `AB-SDR`，说明竞争人声为何 OA 失效须转 TSE/PSE。其中 $\mathbf{s}=[1,0,0]^\top, \mathbf{n}=[0.2,1,0]^\top, \hat{\mathbf{s}}=[0.85,0.25,0.40]^\top$。

$$\mathrm{SDR} = 10\log_{10}\frac{y_x^2}{y_y^2+y_z^2}, \qquad \mathrm{SAR}_{\mathrm{tgt}} = 10\log_{10}\frac{y_x^2}{y_z^2}, \qquad \mathrm{AB\text{-}SDR}(10) = 10\log_{10}\frac{y_x^2}{y_y^2+10y_z^2} \tag{S37-4}$$

式中 $y_x, y_y, y_z$ 为回混向量 $\hat{\mathbf{y}}(\alpha)=\alpha\hat{\mathbf{s}}+(1-\alpha)(\mathbf{s}+\mathbf{n})$ 的三正交分量。

<details><summary>展开详解与数值验算</summary>

| $\alpha$ | $\hat{\mathbf{y}}(\alpha)$ | 能量 $(P_s, P_n, P_a)$ | SDR | $\mathrm{SAR}_{\mathrm{tgt}}$ | `AB-SDR(10)` |
|---:|---|---|---:|---:|---:|
| `1.0` | `[0.850, 0.250, 0.400]` | `(0.7225, 0.0625, 0.1600)` | `+5.12 dB` | `+6.55 dB` | **`-3.62 dB`** |
| `0.5` | `[1.025, 0.625, 0.200]` | `(1.0506, 0.3906, 0.0400)` | `+3.87 dB` | **`+14.19 dB`** | **`+1.23 dB`** |

1. **物理结论**：对半回混将正交伪影能量压降 `4×`，`AB-SDR` 净涨 `+4.85 dB`。但在竞争人声下，回混原观测会把清晰干扰人声送回 ASR 引发串词，须改用 TSE/PSE。
2. **CLI 兼容读数（`E18-07`，冻结基线套件）**：AmbiX FOA 三组自由场定位最大误差 `0.0°`，各向同性扩散场 $\psi = 0.9783$。

</details>

**易错点**：标准 SDR 上升并不保证 ASR 词错率下降，垂直伪影分量对识别器的破坏远大于平稳底噪。

---

<a id="e37-05"></a>

### E37-05 · 低 SNR 音素幻觉、URGENT 与四层许可

- **题型**：T2 诊断治理 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E18-12 --trace` ｜ **正文**：[`q-e37-05`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-05)
- **题干**：对比 `-5 dB` 判别式、`SELM`（`48.2%`）与 `LLaSE-G1`（`15.1%`）取舍，解释 SI-SDR 与 MOS 负相关（`-0.49`），指出商用 `LLaSE-G1` 须核查哪一层许可。

$$\mathcal{E}_{\mathrm{total}} = \mathcal{E}_{\mathrm{resid}} + \mathcal{E}_{\mathrm{halluc}}(\mathrm{SNR}), \qquad \mathrm{WER}_{\mathrm{SELM}}(-5\ \mathrm{dB}) = 48.2\% > \mathrm{WER}_{\mathrm{LLaSE\text{-}G1}} = 15.1\% \tag{S37-5}$$

式中 $\mathcal{E}_{\mathrm{resid}}$ 为残余噪声与截断误差，$\mathcal{E}_{\mathrm{halluc}}$ 为低信噪比下生成先验引入的音素幻觉误差。

<details><summary>展开详解与数值验算</summary>

1. **三路线与负相关**：`SELM` 在 `-5 dB` 靠离散语义先验脑补出听似干净却错误率高达 `48.2%` 的错词，不适用于转录或取证；`LLaSE-G1` 将错误率压至 `15.1%`；高忠实场景优先判别式加适度 OA。生成式模型重绘高频相位与原波形不对齐导致 SI-SDR 暴跌，但人耳给高 MOS，故相关系数低至 **`-0.49`**。
2. **许可核查与 CLI 兼容读数（`E18-12`，冻结基线套件）**：商用 `LLaSE-G1` 不能只看代码协议，须重点核查**权重层（及上游预训练编码器权重与语料层）**是否存在非商或门控限制。`E18-12` 测得 `1/2/5/12/80 ms` 延迟对应凹口 `4/7/19/44/296` 个，峰谷落差 `21.82 dB`。

</details>

**易错点**：只看无参考主观分（如 UTMOS）会漏掉低 SNR 下的严重语义篡改，必须联动 WER 验收。

---

<a id="e37-06"></a>

### E37-06 · 前后混淆锥、FOA 伪扩散度与 SING 宽带条件

- **题型**：T3 核算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E19-02 --trace` ｜ **正文**：[`q-e37-06`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-06)
- **题干**：算 $+45^\circ$ 与 $+135^\circ$ 的 $\tau_{\mathrm{ITD}}$；证 $\sigma_\phi=90^\circ$ 时 $\psi_{\mathrm{art}}=1-4/\pi^2 \approx 0.595$；说明 `8 kHz` 为何致 `SING` 失效。

$$\tau_{\mathrm{ITD}}(\phi) = \frac{a_{\mathrm{head}}}{c}\bigl(\alpha_{\mathrm{lat}} + \sin\alpha_{\mathrm{lat}}\bigr), \qquad \psi_{\mathrm{art}}(\sigma_\phi) = 1 - \left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2} \tag{S37-6}$$

式中 $a_{\mathrm{head}}=0.0875\ \mathrm{m}, c=343\ \mathrm{m/s}$，$\alpha_{\mathrm{lat}}=\arcsin(\sin\phi)$ 为折返角，$\psi_{\mathrm{art}}$ 为非保相伪扩散度。

<details><summary>展开详解与数值验算</summary>

1. **混淆锥与伪扩散度**：$\sin 135^\circ = \sin 45^\circ = \sqrt{2}/2 \implies \alpha_{\mathrm{lat}} = \pi/4$，两方位角给出完全相同的 $\tau_{\mathrm{ITD}} = (0.0875/343)(\pi/4+\sqrt{2}/2) = \mathbf{380.74\ \mu\mathrm{s}}$。取 $\sigma_\phi=\pi/2$ 得 $\psi_{\mathrm{art}} = 1 - 4/\pi^2 = \mathbf{0.5947}$（`59.5%`）。
2. **`SING` 宽带门槛与 CLI 兼容读数（`E19-02`，冻结基线套件）**：`SING` 依赖微腔在 `4～12 kHz` 产生的衍射凹口编码方位，`8 kHz` 窄带奈奎斯特上限仅 `4 kHz` 会切掉全部空间指纹。`E19-02` 滞后 3 帧恢复 `-119.83 ms`、`LSE-C` 仍达 `1.1015`（随机嘴型 `0.0313`）。

</details>

**易错点**：`8 kHz` 蓝牙 HFP 链路已在物理层抹除 `>4 kHz` 方位凹口，后端换再强模型也无法复原单麦方位。

---

<a id="e37-07"></a>

### E37-07 · 助听器 `≤ 5 ms` 延迟墙与共享双耳掩码

- **题型**：T2 核算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E19-03 --trace` ｜ **正文**：[`q-e37-07`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-07)
- **题干**：求 `2 ms` 与 `12 ms` 在 `[300, 4000] Hz` 凹口数；对比 `(0.6, 0.6)` 共享掩码与 `(0.9, 0.3)` 分耳掩码的 ILD 畸变。

$$f_{\mathrm{notch},m} = \frac{2m + 1}{2\tau_p}, \qquad \Delta\mathrm{ILD} = 20\log_{10}\frac{M_L}{M_R}\ \mathrm{dB} \tag{S37-7}$$

式中 $\tau_p$ 为助听器群延迟，$m\in\mathbb{N}$ 为凹口阶次，$M_L, M_R$ 为左右耳掩码增益。

<details><summary>展开详解与数值验算</summary>

1. **凹口与 ILD**：`2 ms` 间距 `500 Hz` 落入 `750..3750 Hz` 共 **`7` 个**凹口；`12 ms` 间距 `83.33 Hz` 密排 **`44` 个**凹口造成铁罐染色。共享掩码 `(0.6, 0.6)` 畸变为 **`0.00 dB`**，分耳 `(0.9, 0.3)` 畸变高达 $20\log_{10}3 = \mathbf{+9.54\ \mathrm{dB}}$（`E18-13` 实测 `5.24 dB`）。
2. **CLI 兼容读数（`E19-03`，冻结基线套件）**：`+100 ppm` 漂移 1 小时达 `360.0 ms`；`25 → 90 Hz` 重采样 RMSE 从 ZOH `0.1247`、FOH `0.0647` 降至前瞻线性 **`0.0125`**。

</details>

**易错点**：ILD 换算分贝须用幅值系数 `20 log10`，误用 `10 log10` 会将 `+9.54 dB` 错算成 `+4.77 dB`。

---

<a id="e37-08"></a>

### E37-08 · 晶振漂移、重采样与共享 PTS 锁相

- **题型**：T3 核算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E19-08 --trace` ｜ **正文**：[`q-e37-08`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-08)
- **题干**：算 `+100 ppm` 一小时漂移；手算 `[0.2, 0.8, 0.2]` 在 `60 ms` 的 ZOH/FOH/线性输出；复算 `E19-01` 最优持音 `250.0 ms` 与总首包 `405.0 ms`。

$$\delta_{\mathrm{drift}}(T) = 10^{-3}\,T\,\Delta\epsilon, \qquad \tau_{\mathrm{hold}}^* = \frac{L_{\mathrm{la}}}{f_v} + \tau_{\mathrm{ren}}, \qquad \mathrm{TTFA}_{\mathrm{AV}} = t_{\mathrm{aud}}^{(0)} + \tau_{\mathrm{hold}}^* + \tau_{\mathrm{net}} \tag{S37-8}$$

式中 $T$ 为时长（`s`），$\Delta\epsilon$ 为频偏（`ppm`），$L_{\mathrm{la}}, f_v, \tau_{\mathrm{ren}}, \tau_{\mathrm{net}}$ 为前瞻帧数、帧率、渲染与网络延迟。

<details><summary>展开详解与数值验算</summary>

1. **漂移与重采样**：1 小时漂移 $10^{-3}\times 3600\times 100 = \mathbf{360.0\ \mathrm{ms}}$（`+40 ms` 窗 `9×`）。`60 ms` 位于帧 1（`0.8`）与帧 2（`0.2`）中点（$\eta=0.5$）：ZOH 得 **`0.80`**，FOH 外推得 **`1.10`**（拐点过冲），前瞻线性内插得 **`0.50`**（多等 `40 ms`）。
2. **PTS 锁相与 CLI 兼容读数（`E19-08`，冻结基线套件）**：`E19-01` 取 $t_{\mathrm{aud}}^{(0)}=140, L_{\mathrm{la}}=3, f_v=25, \tau_{\mathrm{ren}}=130, \tau_{\mathrm{net}}=15$，得 $\tau_{\mathrm{hold}}^* = 120 + 130 = \mathbf{250.0\ \mathrm{ms}}$、总首包 **`405.0 ms`**。`E19-08` 未授权电汇自动阻塞，授权耗时 `2.6 s`，打断逆序回滚 `[步 2, 步 1]`。

</details>

**易错点**：音频就绪后直接裸发而不按 $\tau_{\mathrm{hold}}^*$ 持音，会立刻制造 `+250 ms` 严重声超前。

---

<a id="e37-09"></a>

### E37-09 · SyncNet 盲点、双锚点稳态漂移与升余弦阻尼

- **题型**：T2 核算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E19-10 --trace` ｜ **正文**：[`q-e37-09`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-09)
- **题干**：复算 `25 FPS` 下 $s^*=+3, d(2/3/4)=0.72/0.30/0.70$ 的 `-120.5 ms` 并解高 `LSE-C` 盲点；对比 `60 s` 开环与 $\alpha=0.18$ 双锚点稳态漂移；算 $K=3$ 收口三帧值。

$$\mathrm{RMSE}_{\mathrm{AR}}(t) = \sigma\sqrt{t}, \qquad \mathrm{RMSE}_{\mathrm{DA}}(\infty) = \frac{\sigma}{\sqrt{\alpha(2-\alpha)}}, \qquad w(u_k) = \frac{1-\cos(\pi u_k)}{2} \tag{S37-9}$$

式中 $\sigma=0.025$ 为单步扰动，$t=1{,}500$ 为 `60 s` 帧数，$\alpha=0.18$ 为锚点拉回系数，$u_k = k/(K+1)$。

<details><summary>展开详解与数值验算</summary>

1. **盲点与漂移**：$\delta^* = 0.02/1.64 = +0.0122$ 帧，$\hat{\Delta}_{\mathrm{sync}} = -(3.0122)\times 40 = \mathbf{-120.49\ \mathrm{ms}}$；高 `LSE-C` 只看最佳平移尖锐度而不罚恒定滞后。`60 s` 开环漂移 **`0.9682`**，双锚点稳态上界 **`0.0437`**（压降 **`22.17×`**）。
2. **阻尼收口与 CLI 兼容读数（`E19-10`，冻结基线套件）**：$K=3$ 权重 `{0.1464, 0.5000, 0.8536}`，张嘴 `0.80` 平滑收口为 **`[0.683, 0.400, 0.117]`**。`E19-10` 精确制动距离为 `4.725 cm / 50.925 cm`：本地急停 `65 ms` 下 Python 银行家舍入报 `4.72 cm`、正文四舍五入记 `4.73 cm`（安全臂速 `0.719 m/s`）；云端满块 `1,385 ms` 下 Python 银行家舍入报 `50.92 cm`、正文四舍五入记 `50.93 cm`（`0.107 m/s`）。

</details>

**易错点**：单报 `LSE-C` 会把恒定慢三帧的数字人错评为高分，必须同报零偏距离 $d(0)$ 与 $\hat{\Delta}_{\mathrm{sync}}$。

---

<a id="e37-10"></a>

### E37-10 · 自适应抽帧节流、GUI 三级门控与 G40 阵列对拍

- **题型**：T3 实验 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E37-10 --trace` ｜ **正文**：[`q-e37-10`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-10)
- **题干**：算 `1.0/0.3 FPS`、`25%` 活跃下 1 小时（$N_{\mathrm{tok}}=258$）的 $f_{\mathrm{eff}}$、token 与节约比；设计四步发票流三级门控与逆序回滚；实跑 `V3-E37-10` 核对 `G40`。

$$f_{\mathrm{eff}} = \rho_{\mathrm{act}}f_{\mathrm{act}} + (1-\rho_{\mathrm{act}})f_{\mathrm{idle}}, \qquad R_{\mathrm{save}} = 1 - \frac{f_{\mathrm{eff}}}{f_{\mathrm{fix}}}, \qquad N_{\mathrm{vis}} = T f_{\mathrm{eff}} N_{\mathrm{tok}} \tag{S37-10}$$

式中 $\rho_{\mathrm{act}}=0.25$ 为活跃占比，$f_{\mathrm{act}}, f_{\mathrm{idle}}$ 为动静态帧率，$T=3{,}600\ \mathrm{s}$，$N_{\mathrm{tok}}=258$ 为单帧视觉 token。

<details><summary>展开详解与数值验算</summary>

1. **抽帧账本与三级门控**：$f_{\mathrm{eff}} = \mathbf{0.475\ \mathrm{FPS}}$，`1` 小时 `1,710` 帧共 **`441,180`** token，较固定 `1 FPS` 省 **`52.5%`**（较 `5 FPS` 省 `90.5%`），拥塞时丢旧保新。发票流按 **L0 只读压栈 → L1 状态变更可插话逆序补偿 `[步 2 → 步 1]` → L2 不可逆电汇硬阻塞双因子确认**执行。
2. **`V3-E37-10`（`G40`）实测**：`GCC-PHAT` 扫描 `[-3, 0, +2, +5]` 精确还原 `[-3, 0, +2, +5]`（`k_lag=+2`）；2 麦 MVDR 权重 `[0.5, 0.5]`、目标响应 `1.0`、端射零陷幅值 **`0.0`**。

</details>

**易错点**：L2 不可逆操作不可先乐观提交再事后撤销，必须在提交前硬阻塞等待双因子确认。

---

<a id="e37-11"></a>

### E37-11 · Case-09 机械臂急停、眼镜热预算与 G40 FOA 验证

- **题型**：T3 实验 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E37-11 --trace` ｜ **正文**：[`q-e37-11`](../chapters/37_elective-spatial-arrays-avatars-embodied.md#q-e37-11)
- **题干**：复算 `E19-10` 与 `Case-09` 高速（$v_0=1.0\ \mathrm{m/s}, a_{\mathrm{brake}}=2.0\ \mathrm{m/s^2}, d_{\mathrm{clear}}=40\ \mathrm{cm}$）制动距离；结合 `770 mWh` 眼镜预算提炼门控原则；实跑 `V3-E37-11` 核 `G40` FOA。

$$d_{\mathrm{stop}}(v_0) = v_0\,t_{\mathrm{react}} + \frac{v_0^2}{2a_{\mathrm{brake}}}, \qquad T_{\mathrm{batt}} = \frac{60\,E_{\mathrm{batt}}}{P_{\mathrm{avg}}} \tag{S37-11}$$

式中 $v_0, a_{\mathrm{brake}}$ 为臂速与减速度，$t_{\mathrm{react}}$ 为反应时间，$E_{\mathrm{batt}}=770\ \mathrm{mWh}$ 为电池容量，$P_{\mathrm{avg}}$ 为平均功耗。

<details><summary>展开详解与数值验算</summary>

1. **双工况制动**：`E19-10` 减速段 `2.45 cm`，精确制动距离为 **`4.725 cm / 50.925 cm`**（本地 `65 ms` 正文四舍五入为 **`4.73 cm`**、Python 银行家舍入为 `4.72 cm`；云端满块 `1,385 ms` 正文四舍五入为 **`50.93 cm`**、Python 银行家舍入为 `50.92 cm`）。`Case-09` 高速减速段 `25.0 cm`：本地 `35 ms` 停 **`28.5 cm`**（余 `11.5 cm`）；云端加块 `730 ms` 于 **`400 ms`** 即撞穿 `40 cm` 红线，最终冲至 **`98.0 cm`**。
2. **眼镜预算与原则**：全时推流 `1,655 mW` 仅撑 `27.9 min` 且超 `800 mW` 温升墙；端侧唤醒将云端占空比压至 `8%`、功耗降至 `321 mW`，续航拉长 `5.16×` 至 **`143.9 min`**。核心原则：**安全急停、相干前端与唤醒门控常驻本地快回路，慢语义模型置于其后或旁路。**
3. **`V3-E37-11`（`G40`）实测**：FOA 总能量误差 `1.14e-13`、逐帧误差 `1.78e-15`、全向 $W_{\mathrm{FOA}}$ 误差 `0.0`、声强等变 `1.39e-17`、正交误差 `7.14e-17`。

</details>

**易错点**：高速工况制动距离由反应延迟线性主导，安全急停链路必须彻底绕开云端与动作块队列。
