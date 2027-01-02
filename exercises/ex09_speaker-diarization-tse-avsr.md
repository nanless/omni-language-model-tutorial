# 配套习题册 · 第 9 章 · 说话人智能、鸡尾酒会语音分离与视听唇读抗噪

🌐 **简体中文** ｜ [English](../exercises_en/ex09_speaker-diarization-tse-avsr.md)

> 本册为 [第 9 章 · 说话人智能、鸡尾酒会语音分离与视听唇读抗噪](../chapters/14_speaker-verification-diarization-mtasr.md) 的独立纯题解（《卷七》），收录全部 **12 道零 GPU 习题**（`E09-01`～`E09-12`），全部数值经纯 NumPy 与仓内标本实跑核验。

## 本章 12 题速查表

| 题号 | 难度 | CLI 规格 ID | 核心考点 |
| :---: | :---: | :--- | :--- |
| [`E09-01`](#e09-01) | T4 | `E04-15` | 声纹余弦、AAM-Softmax 与 EER/minDCF |
| [`E09-02`](#e09-02) | T4 | `E04-16` | 双人 PIT 置换不变损失对比固定顺序 |
| [`E09-03`](#e09-03) | T4 | `E04-17` | DER 三分解与单人聚类 `16.67%` 地板 |
| [`E09-04`](#e09-04) | T4 | `E04-18` | SOT 串行化与 `cpWER` vs `tcpWER` |
| [`E09-05`](#e09-05) | T3 | `E21-02` | Log-Mel 静音零点下溢与梯度爆炸 |
| [`E09-06`](#e09-06) | T3 | `E21-03` | HTK 与 Slaney 梅尔滤波器组混用偏移 |
| [`E09-07`](#e09-07) | T3 | `E20-04` | 干咳冲击与呼气哮鸣窄带谐波探针 |
| [`E09-08`](#e09-08) | T2 | `E20-08` | 高频奈奎斯特折叠与梅尔高频展宽 |
| [`E09-09`](#e09-09) | T2 | `V3-E09-09` | `G16` EER vs minDCF、AS-Norm 与 AAM |
| [`E09-10`](#e09-10) | T3 | `V3-E09-10` | `G17` Powerset 7 类、cpWER 与重叠 DER |
| [`E09-11`](#e09-11) | T3 | `V3-E09-11` | PSE 注册声纹余弦门控与 SIR 增益 |
| [`E09-12`](#e09-12) | T4 | `V3-E09-12` | `Whisper-Flamingo` 零初始化门控与 YAML |

### 正文章尾思考题 ↔ 本册 CLI 题解双向导航

| 正文思考题锚点 | 本册对应题解 | 对应关系与说明 |
| :---: | :---: | :--- |
| [`q-e09-01`](../chapters/14_speaker-verification-diarization-mtasr.md#sec-14-1) | [`E09-01`](#e09-01) / [`E09-09`](#e09-09) | 同主题不同角度参数（`30° / 75°` 二分类），详见文末点拨 |
| [`q-e09-02`](../chapters/14_speaker-verification-diarization-mtasr.md#sec-14-1) | [`E09-09`](#e09-09) | 完全对应 Top-2 `AS-Norm` 手算与离线缓存分析（含文末分步） |
| [`q-e09-03`](../chapters/14_speaker-verification-diarization-mtasr.md#sec-14-1) | [`E09-09`](#e09-09) | 完全对应 `EER = 25%` 处 `DCF = 1.25` 与 `minDCF = 0.25` |
| [`q-e09-04`](../chapters/14_speaker-verification-diarization-mtasr.md#sec-14-1) | [`E09-10`](#e09-10) | 对应 Powerset 7 类编码，7×3 矩阵与单行解码详见文末点拨 |
| [`q-e09-05`](../chapters/14_speaker-verification-diarization-mtasr.md#sec-14-1) | [`E09-03`](#e09-03) / [`E09-04`](#e09-04) / [`E09-10`](#e09-10) | 覆盖 `cpWER / tcpWER / DER`，`DER = 150%` 反例详见文末点拨 |
| [`q-e09-06`](../chapters/14_speaker-verification-diarization-mtasr.md#sec-14-1) | [`E09-03`](#e09-03)（关联） | 独立思考题（AOSC 排他纯净分与恒定显存），详见文末点拨 |
| [`q-e09-07`](../chapters/14_speaker-verification-diarization-mtasr.md#sec-14-1) | [`E09-11`](#e09-11)（关联） | 独立思考题（恒等 FiLM 与静音感知负损），详见文末点拨 |
| [`q-e09-08`](../chapters/14_speaker-verification-diarization-mtasr.md#sec-14-1) | [`E09-12`](#e09-12) | 覆盖零初始化门控梯度，三线客户选型要点详见文末点拨 |

---

<a id="e09-01"></a>

### E09-01：声纹余弦验证、AAM-Softmax 角度间隔与 EER/minDCF

**题型**：T4 系统 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E04-15 --trace`

**题干**：三类原型位于单位圆 `0° / 75° / 180°`，类 0 嵌入在 `35°`（$s = 16.0$）：（1）求自身余弦、$m = 0$ 与 $m = 0.2\ \mathrm{rad}$ 损失及净增量；（2）在种子 `515`（200 正 / 400 负，$P_{\mathrm{tgt}} = 0.01$）上核验 `EER`、阈值 $\eta^*$ 与归一化 `minDCF`。

$$
\mathcal{L}_{\mathrm{AAM}} = -\ln\frac{\exp\left(s\cos(\theta_y + m)\right)}{\exp\left(s\cos(\theta_y + m)\right) + \sum_{j \ne y}\exp(s\cos\theta_j)} \tag{S9-1}
$$

其中，$\theta_y$ 为样本与真实原型的夹角（弧度），$m \ge 0$ 为角度间隔，$s > 0$ 为缩放因子，$\theta_j$ 为冒认类夹角。

<details><summary>参考解答与数值验算</summary>

自身余弦 $\cos 35^\circ = \mathbf{0.819152}$，$m = 0$ 损失 **`0.355948`**；施加 $m = 0.2\ \mathrm{rad}$（`11.459°`）后目标 logit 跌至 `11.0219` 低于冒认类 `12.2567`，损失跃升至 **`1.490109`**（净增 **`+1.134160`**）。种子 `515` 扫描得 **`EER = 2.5%`**（$\eta^* = 0.5069$）、归一化 **`minDCF = 0.29`**。

</details>

**易错点**：角度间隔 $m$ 以弧度计；当 $\theta_y + m > \pi$ 时余弦单调性反转，实现时必须加线性尾保护防梯度反推。

---

<a id="e09-02"></a>

### E09-02：双说话人 PIT 置换不变损失对比固定顺序坍塌

**题型**：T4 系统 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E04-16 --trace` ｜ **填空验收**：`python3 scripts/omni_lab.py check E04-16`

**题干**：8 帧双人重叠片中人 0 活跃 `0～4`、人 1 活跃 `3～7`（重叠帧 `3, 4`），网络输出精准（`0.92 / 0.08`）但通道互换，计算固定顺序 BCE 与 PIT 置换不变损失之差。

$$
\mathcal{L}_{\mathrm{PIT}} = \min_{\pi \in \mathfrak{S}_S}\frac{1}{ST}\sum_{s=1}^{S}\sum_{t=1}^{T}\mathrm{BCE}\left(\hat{y}_{\pi(s),t},\,y_{s,t}\right) \tag{S9-2}
$$

其中，$\mathfrak{S}_S$ 为 $S$ 人全体置换群，$\hat{y}_{\pi(s),t}$ 与 $y_{s,t}$ 为置换对齐后的预测概率与真值标签。

<details><summary>参考解答与数值验算</summary>

固定顺序 16 格中 12 格相反，BCE 高达 **`1.915142`**；PIT 锁定置换 `[1, 0]` 后全匹配降至 $-\ln 0.92 = \mathbf{0.083382}$，损失差达 **`1.831760`**。

</details>

**易错点**：多说话人日志若强绑固定通道顺序而不引入 PIT、Powerset 或到达序编码，网络会因互换惩罚坍缩至 `0.5` 均值输出。

---

<a id="e09-03"></a>

### E09-03：DER 三项拆解与单人聚类不可突破的重叠地板

**题型**：T4 系统 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E04-17 --trace`

**题干**：`100` 帧双人会议中人 0 活跃 `0～59`、人 1 活跃 `40～99`（重叠 `20` 帧），比较理想单人聚类与通道互换 Powerset EEND 的三项误差及总 `DER`。

$$
\mathrm{DER} = \frac{D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}}}{D_{\mathrm{ref}}} \tag{S9-3}
$$

其中，$D_{\mathrm{miss}}, D_{\mathrm{fa}}, D_{\mathrm{conf}}$ 为漏检、虚警与混淆时长，$D_{\mathrm{ref}}$ 为所有参考说话人各自活跃时长之和。

<details><summary>参考解答与数值验算</summary>

参考总活跃时长 $D_{\mathrm{ref}} = 60 + 60 = \mathbf{120}$ 帧。理想单人聚类在 `20` 帧重叠区必漏 1 人，漏检率 $20/120 = \mathbf{16.67\%}$、虚警与混淆均 `0.0%`，触及不可突破的 **`16.67%`** 地板；Powerset EEND 最优映射后 `DER = 0.0%`。

</details>

**易错点**：DER 的分母是各说话人发言时长之和（`120` 帧）而非录音时钟总长（`100` 帧），不要误把地板算成 `20%`。

---

<a id="e09-04"></a>

### E09-04：SOT 起始时间串行化与 `cpWER` vs. `tcpWER` 容差审计

**题型**：T4 系统 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E04-18 --trace`

**题干**：（1）将 `(2.1 s, B, "sure okay")`、`(0.5 s, A, "hello please start")`、`(4.0 s, A, "thanks")` 按 SOT 串行化；（2）参考 A 在 `1.0 / 25.0 s` 说 `"yes" / "done"`、B 在 `10.0 / 11.0 s` 说 `"start now"`，假设 S1 在 `24.5 / 25.5 s` 输出 `"yes" / "done"`、S2 在 `10.1 / 11.2 s` 输出 `"start now"`，对比 `cpWER` 与 $\Delta = 5.0\ \mathrm{s}$ 的 `tcpWER`。

<details><summary>参考解答与数值验算</summary>

SOT 按起音升序输出 **`"hello please start <sc> sure okay <sc> thanks <eos>"`**。`cpWER` 忽略时间戳虚报 **`0.0%`**；`tcpWER`（`5.0 s` 容差）拦截漂移 `23.5 s` 的 `"yes"`（1 删 + 1 插），在 4 参考词上暴露真实 **`50.0%`** 错率。

</details>

**易错点**：长会议评测单报 `cpWER` 会放过几十秒级跨段漂移，必须配套 `tcpWER` 进行时间容差校核。

---

<a id="e09-05"></a>

### E09-05：Log-Mel 静音零点对数下溢与梯度爆炸

**题型**：T3 实验 · 数值探针 ｜ **CLI**：`python3 scripts/omni_lab.py run E21-02 --trace`

**题干**：设梅尔能量 $\mathbf{E} = [1.0, 0.25, 10^{-4}, 0.0]$，对比 $\ln E$、$\ln(E + 10^{-12})$ 与 $\ln\max(E, 10^{-5})$ 的静音对数值、$E = 0$ 处导数及前 3 帧 CMVN 的 $L_2$ 偏移。

$$
\frac{\mathrm{d}}{\mathrm{d}E}\ln(E + \varepsilon)\Big|_{E=0} = \frac{1}{\varepsilon}, \qquad \frac{\mathrm{d}}{\mathrm{d}E}\ln\max(E, \varepsilon_c)\Big|_{E < \varepsilon_c} = 0 \tag{S9-4}
$$

其中，$E$ 为梅尔能量，$\varepsilon = 10^{-12}$ 为加性常数，$\varepsilon_c = 10^{-5}$ 为能量下限钳位阈值。

<details><summary>参考解答与数值验算</summary>

直接 $\ln 0 = -\infty$；加 `1e-12` 静音值 **`-27.6310 nats`**、导数爆至 **`1.0e12`**，将有效语音 CMVN 拉偏 **`L2 = 0.825242`**；下限钳位 `max(E, 1e-5)` 静音值 **`-11.5129 nats`**、动态范围缩至约 `1/2.4` 且死区导数为 **`0.0`**。

</details>

**易错点**：加性平滑常数越小反而在数字静音处造出越大的梯度尖峰并拉偏整句 CMVN，声学前端应统一用下限钳位。

---

<a id="e09-06"></a>

### E09-06：HTK 与 Slaney 梅尔滤波器组混用偏移

**题型**：T3 实验 · 数值探针 ｜ **CLI**：`python3 scripts/omni_lab.py run E21-03 --trace`

**题干**：在 `16 kHz / 512 / 80-Mel` 下，对三共振峰（`700 / 1,200 / 2,500 Hz`、$f_0 = 140\ \mathrm{Hz}$）浊音帧比较 HTK 与 Slaney（含面积归一化）对数梅尔谱的频带中心偏移、$F_1$ 峰位与全谱 MAE。

<details><summary>参考解答与数值验算</summary>

第 10 频带中心由 HTK **`285.65 Hz`** 升至 Slaney **`409.63 Hz`**；最大中心频差在第 63 频带达 **`262.15 Hz`**；`700 Hz` $F_1$ 主峰由第 **21** 带滑至第 **18** 带，叠加面积归一化后全谱 MAE 高达 **`3.4452 nats`**。

</details>

**易错点**：对齐预训练声纹或前端模型时除了核对 `n_mels` 与 `n_fft`，还必须锁定 `htk` 标度与 `norm="slaney"` 开关。

---

<a id="e09-07"></a>

### E09-07：干咳冲击与呼气哮鸣音窄带谐波声学特征探针

**题型**：T3 实验 · 声学探针 ｜ **CLI**：`python3 scripts/omni_lab.py run E20-04 --trace`

**题干**：在 `16 kHz` 共享增益 `0.9171` 合成干咳与呼气哮鸣波形上，提取超额峰度 $\kappa_{\mathrm{ex}}$、波峰因数、谱平坦度与窄带峰中比（`dB`）区分两类物理机制。

<details><summary>参考解答与数值验算</summary>

干咳爆发呈强宽带瞬态：$\kappa_{\mathrm{ex}} = \mathbf{33.247}$、波峰因数 **`13.298`**、谱平坦度 **`0.4535`**、峰中比 `18.066 dB`；呼气哮鸣呈 `~450 Hz` 窄带持续振荡：$\kappa_{\mathrm{ex}} = \mathbf{-0.452}$、波峰因数 `2.442`、谱平坦度 **`0.0001`**、峰中比 **`75.659 dB`**。

</details>

**易错点**：对照声学探针必须采用同组共享导出增益，若逐条峰值归一化会抹平真实能量对比。

---

<a id="e09-08"></a>

### E09-08：高频鸟鸣/超声奈奎斯特折叠与 80 维梅尔带宽高频展宽定理

**题型**：T2 推导 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E20-08 --trace`

**题干**：（1）求 `80` 维 HTK 梅尔（`0～8 kHz`）在 `300 / 6,000 / 7,500 Hz` 的局部带宽及 `6 kHz` 对 `300 Hz` 展宽倍数，再对比 `256` 维 `32 kHz` 前端在 `6 kHz` 的带宽；（2）求 `6.2 kHz @ 8 kHz` 与 `45 kHz @ 16 kHz` 的混叠折叠频率。

$$
\Delta f(f) \approx \frac{\ln 10}{2595}(700 + f)\Delta m, \qquad f_{\mathrm{alias}}(f; f_s) = \left|f - f_s\cdot\mathrm{round}\!\left(\frac{f}{f_s}\right)\right| \tag{S9-5}
$$

其中，$f$ 为频率（`Hz`），$\Delta m$ 为梅尔步长，$f_s$ 为采样率，$f_{\mathrm{alias}}$ 为混叠后落入基带的伪频率。

<details><summary>参考解答与数值验算</summary>

80 维 HTK 梅尔（$\Delta m \approx 35.06\ \mathrm{mel}$）三点带宽依次为 `31.11 / 208.44 / 255.11 Hz`，展宽 **`6.70×`**；改用 `256` 维 `32 kHz` 前端缩至 **`82.70 Hz`**。折叠频率：$f_{\mathrm{alias}}(6200; 8000) = \mathbf{1{,}800.0\ \mathrm{Hz}}$，$f_{\mathrm{alias}}(45000; 16000) = \mathbf{3{,}000.0\ \mathrm{Hz}}$。

</details>

**易错点**：降采样前未做抗混叠低通滤波会把高频能量直接折回 `1.8～3.0 kHz` 人声敏感带制造永久伪谐波。

---

<a id="e09-09"></a>

### E09-09：声纹验证 `EER` vs `minDCF` 分离、`AS-Norm` 与 `AAM-Softmax`

**题型**：T2 推导 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E09-09 --trace`

**题干**：结合 `G16` 核验：（1）4 真 `[0.4, 0.6, 0.8, 0.9]` 与 4 假 `[0.1, 0.2, 0.3, 0.5]` 在 $P_{\mathrm{tgt}} = 0.2, C_{\mathrm{miss}} = C_{\mathrm{fa}} = 1.0$ 下的 `EER`、`DCF@EER` 与最优 `minDCF`；（2）Top-2 对称 `AS-Norm` 得分与 `AAM-Softmax` 损失单调性。

$$
\mathrm{DCF}_{\mathrm{norm}}(\eta) = \frac{C_{\mathrm{miss}}P_{\mathrm{tgt}}P_{\mathrm{miss}}(\eta) + C_{\mathrm{fa}}(1-P_{\mathrm{tgt}})P_{\mathrm{fa}}(\eta)}{\min\left(C_{\mathrm{miss}}P_{\mathrm{tgt}},\,C_{\mathrm{fa}}(1-P_{\mathrm{tgt}})\right)}, \qquad s_{\mathrm{AS}} = \frac{1}{2}\left(\frac{s-\mu_e}{\sigma_e} + \frac{s-\mu_t}{\sigma_t}\right) \tag{S9-6}
$$

其中，$\eta$ 为判定阈值，$P_{\mathrm{miss}}, P_{\mathrm{fa}}$ 为漏检与虚警率，$(\mu_e, \sigma_e), (\mu_t, \sigma_t)$ 为注册端与测试端 Top-$K$ 冒认队列统计量。

<details><summary>参考解答与数值验算</summary>

`EER = 25.0%` 处 `dcf_at_eer = 1.25`（差于全拒识 `1.0`）；阈值移至 **`0.55`** 后零虚警、漏检 `0.25`，得 **`minDCF = 0.25`**。Top-2 `AS-Norm` 精确输出 **`3.5`**，且 `AAM-Softmax` 角度间隔严格增大损失。

</details>

**易错点**：直接拿 `EER` 阈值上线低先验风控会让 `actDCF` 差于全部拒识，阈值必须基于独立开发集按业务代价标定。

---

<a id="e09-10"></a>

### E09-10：Powerset 7 类编码、Hungarian `cpWER` 与含重叠 `DER`

**题型**：T3 实验 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E09-10 --trace`

**题干**：结合 `G17` 核验：（1）$S = 3$ 槽位、最大同时重叠 $K = 2$ 的 Powerset 类数；（2）2 人标签反转样例的 Hungarian `cpWER`；（3）4 秒含 1 秒重叠录音的 `DER` 分解。

$$
C_{\mathrm{pow}}(S, K) = \sum_{r=0}^{K}\binom{S}{r} \tag{S9-7}
$$

其中，$S$ 为局部窗口最大说话人数，$K$ 为最大同时活跃人数，$C_{\mathrm{pow}}$ 为互斥多分类头总类数。

<details><summary>参考解答与数值验算</summary>

Powerset 类数 $\binom{3}{0}+\binom{3}{1}+\binom{3}{2} = \mathbf{7}$ 类；2 人反转经 Hungarian 排列后余 `1/4` 词错，得 **`cpWER = 0.25`**；4 秒录音中漏检 `1.0 s`、虚警 `1.0 s`、混淆 `1.0 s`，总 **`DER = 3.0/4.0 = 0.75`**。

</details>

**易错点**：不要把 Powerset 判为双人重叠的帧送入声纹池化，重叠帧混杂特征会污染下游 `VBx` 聚类中心。

---

<a id="e09-11"></a>

### E09-11：个性化语音增强 PSE 注册声纹余弦门控与 SIR 增益

**题型**：T3 实验 · 机理仿真 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E09-11 --trace`

**题干**：注册声纹 `[0.8, 0.6, 0, 0]` 对单位化目标嵌入与干扰嵌入分别过平滑门控 $\sigma(12(c - 0.45))$，求两者余弦、门控保留与单帧信干比增益 `SIR Gain`。

$$
g(c) = \frac{1}{1 + \exp\left(-\kappa(c - \tau)\right)}, \qquad \Delta\mathrm{SIR}_{\mathrm{dB}} = 20\log_{10}\!\left(\frac{g(c_{\mathrm{tgt}})}{g(c_{\mathrm{int}})}\right) \tag{S9-8}
$$

其中，$c$ 为声纹余弦相似度，$\tau = 0.45, \kappa = 12.0$ 为门控阈值和斜率，$g(c)$ 为幅度保留系数，$\Delta\mathrm{SIR}_{\mathrm{dB}}$ 为信干比增益。

<details><summary>参考解答与数值验算</summary>

目标余弦 **`0.997552`**、门控 **`0.998601`**（`> 95%` 保留）；干扰余弦 **`0.04`**、门控 **`0.007246`**；单帧信干比提升 **`42.7856 dB`**。

</details>

**易错点**：目标说话人静默段若只用纯 `SI-SDR` 训练会因目标能量为零而失效，PSE 必须配静音感知负损约束静默输出。

---

<a id="e09-12"></a>

### E09-12：AVSR `Whisper-Flamingo` 零初始化门控融合与 YAML 标本核验

**题型**：T4 系统 · 配置与梯度核验 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E09-12 --trace`

**题干**：核验 `Whisper-Flamingo` 在 $\alpha_0 = 0.0$ 时 $\tanh(\alpha_g)$ 的前向恒等误差与导数，并审计 [`20_whisper_flamingo_av_en_xlarge.yaml`](../assets/configs/specimens/20_whisper_flamingo_av_en_xlarge.yaml) 的底座与最大样点数。

$$
\mathbf{h}_{\mathrm{out}} = \mathbf{h}_a + \tanh(\alpha_g)\,\mathbf{h}_v, \qquad \frac{\partial\tanh(\alpha_g)}{\partial\alpha_g}\Big|_{\alpha_g=0} = \mathrm{sech}^2(0) = 1.0 \tag{S9-9}
$$

其中，$\mathbf{h}_a, \mathbf{h}_v$ 为音频与唇动视觉隐状态，$\alpha_g$ 为零初始化门控标量。

<details><summary>参考解答与数值验算</summary>

$\tanh(0) = \mathbf{0.0}$ 使初始融合输出与纯音频最大差 **`0.0`**，且导数 $\mathrm{sech}^2(0) = \mathbf{1.0}$ 反向畅通。YAML 标本：`yaml_backbone = large-v2`，`yaml_audio_max_length_samples = 240000`（`15.0 s` @ `16 kHz`）。

</details>

**易错点**：`sigmoid(0)=0.5` 会向底座注入未训练视觉噪声，$\alpha_g^2$ 则在零点导数为 `0` 锁死视觉分支。

---

## 正文章尾思考题补充点拨

<details>
<summary>展开正文章尾思考题补充点拨（变参与独立题手算要点）</summary>

- **`q-e09-01`（`30° / 75°` 二分类手算与尾保护）**：样本 1 偏角 $30^\circ$（冒认夹角 $60^\circ$），无间隔 logit `(13.8564, 8.0000)`、损失 `0.002857`；加 $m = 0.2\ \mathrm{rad}$ 后目标 logit 降至 `11.9908`、损失 `0.018315`。样本 2 偏角 $15^\circ$（冒认夹角 $75^\circ$），无间隔与加间隔损失依次为 `0.000012` 与 `0.000038`。两样本平均损失由 **`0.001435`** 升至 **`0.009177`**。当 $\theta + m > \pi$ 时 $\cos(\theta + m)$ 随 $\theta$ 增大反而上升，缺少单调线性尾保护会导致梯度将困难样本推离真实原型。
- **`q-e09-02`（Top-2 `AS-Norm` 分步手算）**：注册端 Top-2 为 `[0.00, 0.40]`，得 $\mu_e = 0.20, \sigma_e = 0.20, z_e = (0.80 - 0.20)/0.20 = \mathbf{3.0}$；测试端 Top-2 为 `[0.30, 0.50]`，得 $\mu_t = 0.40, \sigma_t = 0.10, z_t = (0.80 - 0.40)/0.10 = \mathbf{4.0}$；对称得分 $s_{\mathrm{AS}} = (3.0 + 4.0)/2 = \mathbf{3.5}$。注册声纹入库时离线缓存 $(\mu_e, \sigma_e)$，可在线上比对期直接省去注册端队列扫描开销。
- **`q-e09-04`（Powerset 7×3 矩阵与单行解码）**：7 类行序为 `(), (0,), (1,), (2,), (0,1), (0,2), (1,2)` 对应 7×3 指示矩阵。输入行主峰在类 4 `(0,1)`（概率 `0.76`），硬解码输出 **`[1, 1, 0]`**；软边缘概率按列求和得人 0 为 `0.08+0.76+0.04 = 0.88`、人 1 为 `0.07+0.76+0.02 = 0.85`、人 2 为 `0.02+0.04+0.02 = 0.08`；该帧为双人重叠帧，纯净单人掩码为 **`False`**，若误送入声纹池化会把两人混叠嵌入拉向折中均值，污染下游 `VBx` 聚类中心。
- **`q-e09-05`（`DER = 150%` 极简反例）**：因 DER 分子叠加漏检、虚警与混淆且分母仅为参考总发言时长，设 `3 s` 录音中仅人 0 在 `[0, 2) s` 发言（$D_{\mathrm{ref}} = 2\ \mathrm{s}$），系统却在 `[0, 2) s` 全部漏检（$D_{\mathrm{miss}} = 2\ \mathrm{s}$）并在静音段 `[2, 3) s` 误报有人说话（$D_{\mathrm{fa}} = 1\ \mathrm{s}$），总 $\mathrm{DER} = (2 + 1 + 0)/2 = \mathbf{150\%}$。
- **`q-e09-06`（AOSC 排他纯净分）**：由 $u_t(0) = \ln p_{t,0} + \sum_{j \ne 0}\ln(1 - p_{t,j})$，纯净独白帧 A 得 $\ln 0.92 + \ln 0.98 + 2\ln 0.99 \approx \mathbf{-0.1237}$，双人重叠帧 B 因 $\ln(1 - 0.88) = \ln 0.12 \approx -2.1203$ 骤跌至 **`-2.2237`**，故溢出时优先淘汰重叠帧并按配额 $m_s$ 保留单人高纯净代表帧，使 `FIFO + AOSC` 上下文恒定锁定在 `31.04 s` 的 $O(1)$ 显存预算并维持 `spk-0～spk-3` 到达序。
- **`q-e09-07`（恒等 FiLM 与静音感知负损）**：目标静默时参考波形 $\mathbf{s} = \mathbf{0}$，`SI-SDR` 分子投影与信噪比无定义导致梯度崩溃；静音感知负损加入 $\tau_{\mathrm{sil}}\|\mathbf{x}\|_2^2$ 项为分母设下界并直接压制纯干扰段残余能量。FiLM 以逐通道仿射 $(\mathbf{1}+\boldsymbol{\gamma})\odot\mathbf{H}+\boldsymbol{\beta}$ 调制特征且初始化 $\boldsymbol{\gamma}_0 = \boldsymbol{\beta}_0 = \mathbf{0}$ 保恒等，仅需单份静态注册向量无需额外 KV 缓存；帧级 Cross-Attention 则须在块因果 UDiT 中维护跨模态 KV 状态并增加访存带宽。
- **`q-e09-08`（三线客户选型要点）**：6 人圆桌离线纪要选 `Powerset EEND + VBx` 或 `DiariZen` 配 `tcpWER` 校核；车载强噪导航选低延迟因果声纹注册 PSE（如块因果 UDiT + 静音感知负损）；AI 教学平板若含前摄唇动可选 `Whisper-Flamingo` 等零初始化门控 AVSR，无摄像头时退回流式 PSE 并逐项核验底座与前端许可条款。

</details>
