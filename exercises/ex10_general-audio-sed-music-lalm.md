# 配套习题册 · 第 10 章 · 通用声景、声音事件检测、音乐理解与音频语言模型演进

🌐 **简体中文** ｜ [English](../exercises_en/ex10_general-audio-sed-music-lalm.md)

> 本册为 [第 10 章 · 通用声景、声音事件检测、音乐理解与音频语言模型演进](../chapters/10_general-audio-sed-music-lalm.md) 的独立纯题解（归属《卷七》），收录注册表全部 **11 道零 GPU 习题**（`E10-01`～`E10-11`，覆盖 CLAP 对比学习、SED 指标割裂、时序顺序盲、瞬态脉冲计数塌陷、SER 韵律物理量，以及 CQT、LALM 五大感知盲区、CLAP 倒序证明与弱监督 SED 四池化算子）。全部数值经纯 NumPy 离线实跑核验。

## 本章 11 题速查表

| 题号 | 难度 | CLI 复现（`python3 scripts/omni_lab.py run ... --trace`） | 核心考点 |
| :---: | :---: | :--- | :--- |
| [`E10-01`](#e10-01) | T1 | `E07-01` | CLAP 对称 InfoNCE 与正交退化极限 |
| [`E10-02`](#e10-02) | T3 | `E07-02` | CLAP 超球面切空间梯度与温度扫参 |
| [`E10-03`](#e10-03) | T3 | `E07-03` | 零样本六类声学检索与近义混淆边距 |
| [`E10-04`](#e10-04) | T1 | `E07-04` | 片段级 mAP 与帧级 SED 指标割裂 |
| [`E10-05`](#e10-05) | T3 | `E07-05` | 时序顺序盲诊断（$A\to B$ vs $B\to A$） |
| [`E10-06`](#e10-06) | T1 | `E07-06` | 高速瞬态脉冲在低帧率池化下计数塌陷 |
| [`E10-07`](#e10-07) | T3 | `E07-07` | 三段受控 SER 音轨韵律物理量提取 |
| [`E10-08`](#e10-08) | T1 | `V3-E10-08` | CQT 对数频率网格与半音分辨力校验 |
| [`E10-09`](#e10-09) | T2 | `V3-E10-09` | LALM 五大感知盲区诊断清单 |
| [`E10-10`](#e10-10) | T2 | `V3-E10-10` | CLAP 均值池化倒序盲与位置加权对比 |
| [`E10-11`](#e10-11) | T3 | `V3-E10-11` | 弱监督 SED 四种时序池化算子对比 |

### 正文章尾思考题 ↔ 本册 CLI 题解双向导航

| 正文思考题锚点 | 本册对应题解 | 对应关系与说明 |
| :---: | :---: | :--- |
| [`q-e10-01`](../chapters/10_general-audio-sed-music-lalm.md#q-e10-01) | 本册独立点拨 | 独立手算题（`AST` 分块与 `PaSST` Patchout 压缩比），详见文末点拨 |
| [`q-e10-02`](../chapters/10_general-audio-sed-music-lalm.md#q-e10-02) | [`E10-04`](#e10-04) / [`E10-11`](#e10-11) | 同主题不同参数（4 帧梯度符号与 `PSDS1` 归零反例），详见文末点拨 |
| [`q-e10-03`](../chapters/10_general-audio-sed-music-lalm.md#q-e10-03) | [`E10-01`](#e10-01) / [`E10-05`](#e10-05) / [`E10-10`](#e10-10) | 覆盖 CLAP 温度与倒序盲，$T = 1.0 / 0.1$ 数值见文末点拨 |
| [`q-e10-04`](../chapters/10_general-audio-sed-music-lalm.md#q-e10-04) | [`E10-06`](#e10-06) / [`E10-08`](#e10-08) | 覆盖 CQT 与计数奈奎斯特下界，A2/A4 窗长与 160 BPM 见文末点拨 |
| [`q-e10-05`](../chapters/10_general-audio-sed-music-lalm.md#q-e10-05) | [`E10-09`](#e10-09)（关联） | 独立工程诊断题（`Qwen2-Audio` 30 s 与无 3D 位置编码边界），见文末点拨 |

---

<a id="e10-01"></a>

### E10-01：CLAP 对称 InfoNCE 手算与正交退化极限

**题型**：T1 热身 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E07-01 --trace` ｜ **填空验收**：`python3 scripts/omni_lab.py check E07-01`

**题干**：设 Batch Size $B = 2$，单位化嵌入 $\hat{\mathbf{a}}_1=(1,0)^\top, \hat{\mathbf{a}}_2=(0,1)^\top$、$\hat{\mathbf{t}}_1=(0.8,0.6)^\top, \hat{\mathbf{t}}_2=(0.6,0.8)^\top$，温度 $T_{\mathrm{temp}} = 0.5$。手算双向损失、总损失及单批互信息估计 $\ln B - \mathcal{L}_{\mathrm{CLAP}}$；再求 $B = 4$ 严格正交（$S_{ij} \equiv 0, T_{\mathrm{temp}} = 0.07$）时的损失值。

$$
\mathcal{L}_{\mathrm{CLAP}} = \frac{1}{2}\left(\mathcal{L}_{a\to t} + \mathcal{L}_{t\to a}\right), \qquad \mathcal{L}_{a\to t} = -\frac{1}{B}\sum_{i=1}^{B}\ln\frac{\exp(S_{ii}/T_{\mathrm{temp}})}{\sum_{j=1}^{B}\exp(S_{ij}/T_{\mathrm{temp}})} \tag{S10-1}
$$

其中，$S_{ij} = \hat{\mathbf{a}}_i^\top \hat{\mathbf{t}}_j$ 为余弦相似度，$T_{\mathrm{temp}} > 0$ 为缩放温度，$B$ 为批量大小。

<details><summary>参考解答与数值验算</summary>

$B = 2$ 时 $S_{11}=S_{22}=0.8, S_{12}=S_{21}=0.6$，除以 $0.5$ 得对数几率差 `0.4`，故 $\mathcal{L}_{a\to t} = \mathcal{L}_{t\to a} = \mathcal{L}_{\mathrm{CLAP}} = \ln(1 + e^{-0.4}) \approx \mathbf{0.513015\ \mathrm{nats}}$，互信息估计 $\ln 2 - 0.513015 = \mathbf{0.180132\ \mathrm{nats}}$。$B = 4$ 正交时损失与温度无关，精确等于 $\ln 4 \approx \mathbf{1.386294\ \mathrm{nats}}$（误差 `0.0`）。

</details>

**易错点**：严格正交时损失锁死为常数 $\ln B$ 与温度无关；但只要正负边距为正，过小温度会让分布坍缩并令梯度饱和。

---

<a id="e10-02"></a>

### E10-02：CLAP 超球面解析梯度核验与温度锐度扫参

**题型**：T3 实验 · 数值核验 ｜ **CLI**：`python3 scripts/omni_lab.py run E07-02 --trace`

**题干**：在种子 `2026` 的 $5\times 6$ 随机矩阵与 $T_{\mathrm{temp}} = 0.07$ 上以步长 $10^{-6}$ 中心有限差分核验音频切空间梯度与温度梯度，并在对齐 $4\times 4$ 批上比较 $T_{\mathrm{temp}} \in \{0.02, 0.07, 0.50\}$ 的损失。

$$
\mathbf{g}_{\hat{\mathbf{a}},i}^{\mathrm{tan}} = \mathbf{g}_{\hat{\mathbf{a}},i} - \left(\mathbf{g}_{\hat{\mathbf{a}},i}^\top \hat{\mathbf{a}}_i\right)\hat{\mathbf{a}}_i \tag{S10-2}
$$

其中，$\mathbf{g}_{\hat{\mathbf{a}},i}$ 为欧氏梯度，$\mathbf{g}_{\hat{\mathbf{a}},i}^{\mathrm{tan}}$ 为扣除径向投影后的单位球面切向梯度。

<details><summary>参考解答与数值验算</summary>

音频嵌入切向梯度最大误差 **`1.62e-9`**，温度梯度误差 **`3.75e-8`**。三档温度损失依次为 $T_{\mathrm{temp}} = 0.02 \to \mathbf{0.000000}$、$0.07 \to \mathbf{0.000011}$、$0.50 \to \mathbf{0.364548\ \mathrm{nats}}$，训练中须对可学习温度设下界防梯度消失。

</details>

**易错点**：对单位向量做有限差分梯度检查时若漏做球面重投影，径向分量会造成看似解析梯度写错的假误差。

---

<a id="e10-03"></a>

### E10-03：零样本六类声学概念检索与近义混淆边距

**题型**：T3 实验 · 机理仿真 ｜ **CLI**：`python3 scripts/omni_lab.py run E07-03 --trace`

**题干**：在 $\mathbb{R}^{12}$ 构造 6 个声学原型（警笛混入警报方向 $\mathbf{t}_6 = 0.85\mathbf{q}_6 + 0.35\mathbf{q}_1$），音频叠标准差 `0.18` 高斯噪声（$T_{\mathrm{temp}} = 0.07$），求警笛-警报固有余弦与零样本检索边距。

<details><summary>参考解答与数值验算</summary>

固有余弦为 $0.35 / \sqrt{0.85^2 + 0.35^2} = 0.35 / \sqrt{0.845} \approx \mathbf{0.3808}$。加噪后零样本 Top-1 与双向 Recall@1 仍为 **`1.0000`**，六类平均边距 **`0.6341`**，而最小边距被近义对（警报 vs 警笛）压低至 **`0.3608`**。

</details>

**易错点**：零样本 Top-1 满分不等于鲁棒安全，上线前须单独盯紧低边距近义混淆对在强混响下的退化。

---

<a id="e10-04"></a>

### E10-04：片段级音频标签 mAP 与帧级事件检测 SED 的割裂

**题型**：T1 热身 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E07-04 --trace`

**题干**：6 段各 40 帧音频（前 4 段事件帧区间 `[6,14), [18,28), [24,30), [4,10)`，后 2 段负例），事件帧预测 `0.85`、其余 `0.12`（阈值 `0.5`）。对比逐帧预测与最大池化广播回帧的片段 `AP`、帧级 `F1` 与 `IoU`。

$$
\mathrm{F1} = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}, \qquad \mathrm{IoU} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP} + \mathrm{FN}} \tag{S10-3}
$$

其中，$\mathrm{TP}, \mathrm{FP}, \mathrm{FN}$ 为帧级真正例、假正例与假负例计数，分母均不含背景真负例。

<details><summary>参考解答与数值验算</summary>

真值正例共 `30` 帧。两者片段 `AP` 均为 **`1.0000`**；逐帧预测 `F1 = IoU = 1.0000`；最大池化广播后前 4 段全 `160` 帧判正（`TP=30, FP=130, FN=0`），帧级指标跌至 **`F1 = 60/190 ≈ 0.3158`**、**`IoU = 30/160 = 0.1875`**。

</details>

**易错点**：片段级 `mAP` 高只证明能判断“整段有没有”，工业告警与强标签 SED 必须同步监控 `PSDS1` 或帧级 `IoU`。

---

<a id="e10-05"></a>

### E10-05：时序顺序盲诊断（$A\to B$ 对比 $B\to A$）

**题型**：T3 实验 · 真实音频探针 ｜ **CLI**：`python3 scripts/omni_lab.py run E07-05 --trace`

**题干**：将 `ch07_temporal_order_ab_vs_ba.wav`（`2.4 s, 16 kHz`）拆为男→女与女→男两半段，在 STFT（窗 `400`、帧移 `160`）上核验全局均值池化余弦、保序展平余弦及高低频能量质心时差。

$$
\bar{\mathbf{x}}_{A\to B} = \frac{1}{T}\sum_{t=1}^{T}\mathbf{x}_t = \frac{1}{T}\sum_{t=1}^{T}\mathbf{x}_{\pi(t)} = \bar{\mathbf{x}}_{B\to A} \tag{S10-4}
$$

其中，$\mathbf{x}_t$ 为第 $t$ 帧谱特征，$\pi$ 为任意时间帧置换，加法交换律导致全局均值池化彻底丢失先后顺序。

<details><summary>参考解答与数值验算</summary>

全局均值池化余弦高达 **`1.000000`**，保序展平余弦骤降至 **`0.2757`**；低频（`350～1200 Hz`）减高频（`>=2000 Hz`）能量质心时差前半为 **`-0.1063 s`**、后半移至 **`-0.0154 s`**，从物理上证伪了“两段等价”。

</details>

**易错点**：无权全局池化构造的单向量嵌入本质上是“时间词袋”，无法区分“先敲门后狗叫”与“先狗叫后敲门”。

---

<a id="e10-06"></a>

### E10-06：高速重复瞬态脉冲在低帧率池化下的计数塌陷

**题型**：T1 热身 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E07-06 --trace`

**题干**：`100 Hz` 包络含 `5` 次高斯脉冲（间隔 $\Delta t = 110\ \mathrm{ms}$、脉宽 `35 ms`），均值池化至 `{100, 50, 12.5, 3} Hz` 后统计高于峰值 `35%` 的局部极大值数，并估算奈奎斯特下界帧率。

$$
f_{r,\min} = \frac{2}{\Delta t} \tag{S10-5}
$$

其中，$\Delta t$ 为相邻脉冲间隔（`s`），$f_{r,\min}$ 为每周期至少留出一峰一谷所需的最低特征帧率（`Hz`）。

<details><summary>参考解答与数值验算</summary>

最低分辨帧率 $f_{r,\min} = 2 / 0.110 \approx \mathbf{18.18\ \mathrm{Hz}}$（半周期 `55 ms`）。四档非重叠池化步长 `1, 2, 8, 33` 帧（`10 / 20 / 80 / 330 ms`）检出脉冲数依次为 **`5, 5, 2, 1`**（真值 `5`），步长超过 `55 ms` 后波谷被永久填平。

</details>

**易错点**：音频大模型数不清高速敲击或快拍音符，往往不是语言推理差，而是前端重度池化把特征帧率压穿了奈奎斯特下界。

---

<a id="e10-07"></a>

### E10-07：三段受控 SER 试听音轨的声学韵律物理量提取

**题型**：T3 实验 · 真实音频探针 ｜ **CLI**：`python3 scripts/omni_lab.py run E07-07 --trace`

**题干**：对共享导出增益（`0.55`）的激动、平静、犹豫三段真实人声 SER 音轨（窗 `512`、帧移 `160`、活跃门限 `-18 dB`）提取 $\bar{f}_0$、语速、停顿占比、谱质心与 $\mathrm{Jitter}_{\mathrm{rel}}$。

<details><summary>参考解答与数值验算</summary>

激动音轨：$\bar{f}_0 = \mathbf{197.03\ \mathrm{Hz}}$、语速 **`5.83 Hz`**、谱质心 **`685.3 Hz`**、停顿 `0.114`；平静音轨：`93.57 Hz / 2.92 Hz / 665.2 Hz / 0.342`；犹豫音轨：`97.52 Hz`、停顿占比 **`0.570`**、$\mathrm{Jitter}_{\mathrm{rel}} = \mathbf{0.0607}$。

</details>

**易错点**：制作情感试听对照时若逐条单独峰值归一化，会人为抹平“激动”与“平静”的真实声压和发声努力度差异。

---

<a id="e10-08"></a>

### E10-08：CQT 恒 Q 变换对数频率网格与半音分辨力校验

**题型**：T1 热身 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E10-08 --trace`

**题干**：构建自 `C1`（$f_{\min} = 32.7032\ \mathrm{Hz}$）起、每八度 $b = 12$ 半音、跨 `7` 八度的 CQT 对数频率网格，核验总频点数、最高频率、相邻半音频率比误差与品质因数 $Q$。

$$
f_k = f_{\min}\cdot 2^{k/b}, \qquad Q = \frac{f_k}{\Delta f_k} = \frac{1}{2^{1/b} - 1} \tag{S10-6}
$$

其中，$k$ 为频点索引，$b = 12$ 为每八度半音数，$Q$ 为中心频率与局部频宽的恒定比值。

<details><summary>参考解答与数值验算</summary>

总频点数 `n_bins = 84`，覆盖 `32.7032 Hz` 至 **`3951.0664 Hz`**；相邻半音比 $2^{1/12} \approx \mathbf{1.059463}$（最大数值偏差达到机器精度级 $< 10^{-12}$）；恒定品质因数 $Q \approx \mathbf{16.8172}$。低音区窗长自动拉长分辨紧密半音，高音区自动缩窗保住瞬态起音。

</details>

**易错点**：用固定短窗 STFT 做音乐和弦识别会让低音区相邻半音混入同一线性频点，必须改用变窗长的对数频栅 CQT。

---

<a id="e10-09"></a>

### E10-09：LALM 通用音频理解五大感知盲区诊断清单

**题型**：T2 推导 · 基准诊断 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E10-09 --trace`

**题干**：在时序倒序、多源计数、空间方位、节奏 BPM、微瞬态五维探针上对比听音准确率与纯文本先验猜测之差，以 `< 10.0 pp` 为盲区警报红线定位盲区维度。

<details><summary>参考解答与数值验算</summary>

五维相对先验净增益依次为：`temporal_reversal +1.0 pp`、`multi_source_count +19.0 pp`、`spatial_azimuth +6.0 pp`、`tempo_bpm +15.0 pp`、`micro_transient +2.0 pp`。共 **`3`** 维触发盲区警报：`["temporal_reversal", "spatial_azimuth", "micro_transient"]`。

</details>

**易错点**：评测 LALM 选择题时若不扣除“无音频纯文本盲猜基线”，会把只高出盲猜 `1～2 pp` 的真盲区误报成有效听觉理解。

---

<a id="e10-10"></a>

### E10-10：CLAP 均值池化时序倒序盲区证明与位置加权对比

**题型**：T2 推导 · 理论与实验 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E10-10 --trace`

**题干**：种子 `1010` 构造 8 帧事件 A（均值 `+1.5`）与 8 帧事件 B（均值 `-1.2`）的正倒序 16 帧序列，比较全局均值池化与线性递增位置加权池化（`0.1 → 1.0`）的正倒序余弦相似度。

$$
\mathbf{z}_{\mathrm{pos}} = \frac{\sum_{t=1}^{T} w_t\mathbf{h}_t}{\sum_{t=1}^{T} w_t}, \qquad w_t = 0.1 + 0.9\cdot\frac{t-1}{T-1} \tag{S10-7}
$$

其中，$\mathbf{h}_t$ 为第 $t$ 帧特征向量，$w_t$ 为递增位置权重，$\mathbf{z}_{\mathrm{pos}}$ 为破除置换不变性的加权表示。

<details><summary>参考解答与数值验算</summary>

全局均值池化正倒序余弦恒为 **`1.0`**（`mean_pool_is_order_blind = True`）；线性位置加权池化将正倒序余弦拉降至 **`-0.960406`**（`pos_pool_distinguishes_order = True`），以零额外参数打破倒序盲区。

</details>

**易错点**：即使底层编码器含位置编码，末尾若仍用无权全局均值池化也会在聚合步重新抹平先后顺序。

---

<a id="e10-11"></a>

### E10-11：弱监督 SED 四种时序池化算子对比（`Mean / Linear-Softmax / Exp / Max`）

**题型**：T3 实验 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E10-11 --trace`

**题干**：一段 10 帧弱监督音频仅 1 帧活跃、9 帧背景，帧预测概率为 $\mathbf{p} = [0.9, 0.1, \dots, 0.1]$。手算 `Mean`、`Exp-Softmax`、`Linear-Softmax` 与 `Max` 四种池化算子的片段聚合输出并核对大小顺序。

$$
\hat{y}_{\mathrm{mean}} = \frac{1}{T}\sum_{t=1}^{T} p_t, \qquad \hat{y}_{\mathrm{exp}} = \frac{\sum_{t=1}^{T} p_t e^{p_t}}{\sum_{t=1}^{T} e^{p_t}}, \qquad \hat{y}_{\mathrm{lin}} = \frac{\sum_{t=1}^{T} p_t^2}{\sum_{t=1}^{T} p_t}, \qquad \hat{y}_{\mathrm{max}} = \max_t p_t \tag{S10-8}
$$

其中，$p_t \in [0, 1]$ 为第 $t$ 帧事件概率，$T = 10$ 为总帧数；`Linear-Softmax` 以概率自身作权重，对高置信主峰聚焦并抑制背景帧。

<details><summary>参考解答与数值验算</summary>

| 池化算子 | 推导算式 | 精确结果 | 短瞬态与梯度特性 |
| :--- | :--- | :---: | :--- |
| `Mean` | $(0.9 + 0.9) / 10$ | **`0.18`** | 短事件被 9 帧背景严重稀释 |
| `Exp-Softmax` | $(0.9e^{0.9}+0.9e^{0.1})/(e^{0.9}+9e^{0.1})$ | **`0.258606`** | 指数权比仅 $e^{0.8}\approx 2.23\times$ |
| `Linear-Softmax` | $(0.81 + 0.09) / (0.9 + 0.9) = 0.90/1.80$ | **`0.50`** | 权比 $9\times$，兼顾聚焦与平滑梯度 |
| `Max` | $\max_t p_t$ | **`0.90`** | 仅单一峰值帧传回梯度 |

四者严格满足 **`0.18 < 0.258606 < 0.50 < 0.90`**（`ordering_valid = True`），`Linear-Softmax` 精确真值为 **`0.50`**。

</details>

**易错点**：容易误以为带指数的 `Exp-Softmax` 比 `Linear-Softmax` 更聚焦，但在 $[0, 1]$ 概率域上 $e^{0.9}/e^{0.1} \approx 2.23$ 远小于 $0.9/0.1 = 9$，不加低温缩放时 `Linear-Softmax`（`0.50`）反而远强于 `Exp-Softmax`（`0.2586`）。

---

## 正文章尾思考题补充点拨

<details>
<summary>展开正文章尾思考题补充点拨（变参与独立题手算要点）</summary>

- **`q-e10-01`（`AST` 分块与 `PaSST` Patchout）**：按 $N_F = \lfloor(128-16)/10\rfloor + 1 = 12$、$N_T = \lfloor(1000-16)/10\rfloor + 1 = 99$，得总分块数 $N_{\mathrm{patch}} = 12 \times 99 = \mathbf{1{,}188}$。整行丢弃 `4` 频带、整列丢弃 `33` 时间步后，保留比例 $\rho_{\mathrm{keep}} = (8/12)\times(66/99) = \mathbf{4/9 \approx 44.44\%}$，二次自注意力计算量按 $\rho_{\mathrm{keep}}^2 = 16/81 \approx \mathbf{19.75\%}$ 缩减（提速约 **`5.06×`**）。
- **`q-e10-02`（线性 Softmax 梯度聚焦与 `PSDS1` 反例）**：组 A `[0.5, 0.5, 0, 0]` 均值 `0.25`、线性 Softmax 为 **`0.50`**，偏导 $(2p_k - \hat{y})/S_1$ 为 **`[+0.50, +0.50, -0.50, -0.50]`**；组 B `[0.8, 0.2, 0, 0]` 均值仍 `0.25`，线性 Softmax 升至 **`0.68`**，偏导为 **`[+0.92, -0.28, -0.68, -0.68]`**，可见低置信帧 `0.2` 与静音帧均获负梯度压制、主峰 `0.8` 获正梯度强化。`PSDS1` 反例：真值 `[1.0, 3.0] s`（长 `2.0 s`），若单条预测外溢成 `[0.5, 3.5] s`（长 `3.0 s`），帧级 `F1 = 2×2.0/(2.0+3.0) = 0.80 > 0.70`，但检测容差 `DTC = 2.0/3.0 ≈ 0.667 < 0.70` 导致整框判无效，`PSDS1` 直接归 **`0`**。
- **`q-e10-03`（`CLAP` 温度边距与倒序不变）**：$B = 2$ 且余弦差 $\Delta = 0.2$ 时，正配对后验 $1/(1+e^{-\Delta/T})$ 在 $T_{\mathrm{temp}} = 1.0$ 时仅 **`0.5498`**，在 $T_{\mathrm{temp}} = 0.1$ 时跃升至 **`0.8808`**；温度须设下界以防分布塌缩成硬 one-hot 致梯度消失。全局均值池化满足加法交换律，对调“先狗吠后敲键盘”两段特征后均值向量完全相等，余弦恒为 **`1.0`**。
- **`q-e10-04`（CQT 变窗长与 160 BPM 计数下界）**：$b = 12$ 时 $Q = 1/(2^{1/12}-1) \approx \mathbf{16.82}$。低音 `A2 = 110 Hz` 需窗长 **`152.88 ms`**（`2,446` 采样点，频宽 `6.54 Hz`）；高音 `A4 = 440 Hz` 窗长缩为 1/4 即 **`38.22 ms`**（`612` 采样点，频宽 `26.16 Hz`）。`160 BPM` 三十二分音符时长约 `47 ms`（精确 `46.875 ms`），最低计数帧率 $f_{r,\min} = 2/0.047 \approx \mathbf{42.55\ \mathrm{Hz}}$（精确 `42.67 Hz`），故 `SALMONN (~3 Hz)` 与 `Qwen2-Audio (25 Hz)` 均低于奈奎斯特下界而无法可靠计数。
- **`q-e10-05`（`Qwen2-Audio` 工程边界诊断）**：标本 `11_qwen2_audio_7b_config.json` 中 `max_source_positions = 1500`（`50 Hz` 仅容 `30 s` 单窗）会截断 `90 s` 录音，且 `use_mrope = false` 缺乏物理时间坐标编码难以原生输出精确秒数。改造路径：① 按带重叠 `30 s` 滑窗切分并结合外部时间偏移/强标签 SED 后处理拼装时间戳；② 换用原生支持分钟级长窗与 3D 物理时钟位置编码的主干（如 `Audio Flamingo 3 / AF-Next` 或 `Qwen3-Omni`）。

</details>
