# 第 20 章 · 扩展专题 Ⅳ（跨学科选修）：无障碍临床病理、神经脑机语音与生物工业声学

🌐 **简体中文** ｜ [English](../chapters_en/20_clinical-neuro-and-scientific-acoustics.md)

> **实战手册与互动实验联动**：查阅 [HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md) 获取 `ch19` 临床与生物声学确定性 WAV 套件及纯 NumPy 核，在 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与 [生态与合规总库](../site/ecosystem.html) 核对领域完整模型谱系、数据集与许可条款；在 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html) 观察窄带与低比特率下的共振峰及基频 `f0` 退化，在 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html) 对比构音障碍或口吃停顿与固定 VAD 过早截断。

> **`[★★ 跨学科科学声学选修]` 与核心主线分工提示**：中文声调低码率 $f_0$ 坍塌与 `ToneUnit` 保调量化请查阅 **[第 3 章 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4)**，中英句内语码转换 BPE 膨胀与帧级 LAL 对齐请查阅 **[第 4 章 §4.2.5](04_asr-translation-speaker.md#sec-4-2-5)**。本章聚焦打破“流利青年成人空气可听语音”假设的**三大跨学科前沿**：（1）无障碍口吃/构音障碍与临床呼吸听诊去混杂；（2）皮层微电极瞬时合成、无声内心言语隐私解码、高密度 ECoG 与 SPARC 构音运动学编码；（3）宽带生态生物声学与 CWRU/DCASE 工业旋转轴承故障监测。

![图138 打破洁净成人语音 Tokenizer 归纳偏置的四条正交域偏移轴全景](../figures/fig138_concept_four_domain_shift_axes.png)

读 **图 138** 把握跨学科声学迁移的物理诊断主线：语音基础模型的跨界上限，取决于采样率 $f_s$、滤波频带、端点挂起窗与传感器载体是否与目标物理过程匹配。默认 `600 ms` VAD 会误截口吃静默阻塞，整句缓存会让脑机语音失去自然对话感，未经抗混叠滤波就采样到 `8 kHz` 会把 `6.2 kHz` 鸟鸣倒折进低频，而 `16 kHz / 80-Mel` 的高频通道过宽会糊平轴承调制边带。本章配套 11 道零 GPU 实验（[`chapter19_experiments.py`](../codes/chapters/ch19/chapter19_experiments.py)）与 10 段确定性试听 WAV（[`generate_ch19_audio.py`](../codes/chapters/ch19/examples/generate_ch19_audio.py)，其中 8 段源自真实人声/鸟鸣/轴承母源衍生，仅 2 段干咳与哮鸣为机理合成；另有 2 段普通话四声音频已在第 3 章 §3.3.4 联动试听）。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 口吃自适应挂起、构音 VSA/FCR 塌缩与临床去混杂（[§20.1](#sec-20-1)） | 式 (20-1) ～ 式 (20-5) | 图 138、图 20-SVG1、图 81 | [`E20-01`](#e20-01) ～ [`E20-04`](#e20-04) |
| 皮层微电极/ECoG 脑机语音、内心言语门控与 SPARC 反演（[§20.2](#sec-20-2)） | 式 (20-6) ～ 式 (20-10) | 图 20-SVG2、图 139、图 82(a) | [`E20-05`](#e20-05) ～ [`E20-07`](#e20-07) |
| 宽带生物声学迁移与 CWRU/DCASE 工业轴承异常检测（[§20.3](#sec-20-3)） | 式 (20-11) ～ 式 (20-15) | 图 82(b)、图 20-SVG3、图 82b | [`E20-08`](#e20-08) ～ [`E20-11`](#e20-11) |

---

<a name="sec-20-1"></a>

## 20.1 域偏移轴二：无障碍非典型语音、口吃/构音障碍与临床声学去混杂

即使说话人使用标准普通话或英语，当发声机制因口吃（Stuttering）、帕金森病/肌萎缩侧索硬化（ALS）/脑卒中引发的构音障碍（Dysarthria）、听障或高龄发声老化而偏离“流利青年成人”分布时，常规语音识别与实时 Voice Agent 会系统性失效。沿着生理声学轴再推进一步，咳嗽、呼吸与心肺听诊则构成了极具潜力却容易陷入混杂捷径的临床健康声学领域。

<a name="sec-20-1-1"></a>

### 20.1.1 物理与交互直觉：固定 VAD 与 30 s 编码窗如何排斥非典型说话人

第 9 章讨论的流利对话轮次间隔平均约 `200 ms`，生产级 Voice Agent 通常把静音挂起阈值（Hangover）定在 `500～800 ms`。但口吃用户在爆破音前常出现 `1.0～2.0 s` 的喉部紧绷**静默阻塞（Silent Block）**，在默认 `600 ms` 阈值下几乎每次句中卡顿都会触发抢话打断，而音节重复与拉长音（Prolongation）还易诱发自回归 ASR 陷入循环幻觉。

构音障碍则带来两类正交声学偏移：一是舌位与下颌活动范围受限，使 `/a/, /i/, /u/` 三个锚点元音在 $(F_1, F_2)$ 共振峰平面上向中性央元音塌缩；二是语速显著放缓，正常人 `15 s` 说完的 `35` 词句子，中重度构音障碍患者往往耗时超过 `40 s`，直接超出 Whisper 类编码器 `30 s` 固定窗口上限并造成尾段截断。

> **跨学科物理第一课：$(F_1, F_2)$ 共振峰与口腔“元音疆域”**
>
> 人类口腔如同可变形的声学共鸣管。第一共振峰 $F_1$ 反映**舌位高低与开口度**：张口越大、舌位越低，$F_1$ 越高（如 `/a/` 约 `730 Hz`，`/i/` 仅 `270 Hz`）。第二共振峰 $F_2$ 反映**舌位前后**：舌体越靠前，$F_2$ 越高（如 `/i/` 达 `2,290 Hz`，后元音 `/u/` 仅 `870 Hz`）。三点围成的三角形直接刻画舌头在口腔里的二维可活动疆域；舌肌无力时三点向中央收缩，不同元音便混成模糊一片。

<a name="sec-20-1-2"></a>

### 20.1.2 核心式 1：口吃阻塞截断概率与句法—障碍自适应挂起

记口吃用户的句中静默阻塞时长 $T_{\mathrm{block}} > 0$ 服从右偏对数正态分布 $\ln T_{\mathrm{block}} \sim \mathcal{N}(\mu_{\ln}, \sigma_{\ln}^2)$。对任意固定静音挂起阈值 $T_{\mathrm{hang}} > 0$，过早打断的概率由标准正态右尾互补误差函数给出：

$$P\bigl(T_{\mathrm{block}} > T_{\mathrm{hang}}\bigr) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln T_{\mathrm{hang}} - \mu_{\ln}}{\sqrt{2}\,\sigma_{\ln}}\right) \tag{20-1}$$

其中 $T_{\mathrm{block}} > 0$ 为阻塞时长、$T_{\mathrm{hang}} > 0$ 为固定静音阈值、$(\mu_{\ln}, \sigma_{\ln})$ 为对数正态分布参数。若全局无条件把挂起阈值放大到 `2,000 ms`，流利对话的轮次响应会变得迟钝。工程解法是在流式解码前缀 $y_{1:t}$ 上联合估计句法未完结度与口吃事件检测（SED）紧绷分，动态调制挂起窗：

$$T_{\mathrm{hang}}^{\mathrm{adapt}} = T_{\mathrm{base}} + \Delta T_{\mathrm{max}}\cdot \operatorname{clip}\!\Bigl(p_{\mathrm{cont}}(y_{1:t})\bigl(1 + \alpha_{\mathrm{sed}}\,s_{\mathrm{disf}}\bigr),\; 0,\; 1\Bigr) \tag{20-2}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $T_{\mathrm{block}},\ T_{\mathrm{hang}}$ | 输入/调控 | 句中静默阻塞持续时长与固定静音挂起阈值 | 单位 `ms`，均 $> 0$ |
| $\mu_{\ln},\ \sigma_{\ln}$ | 状态 | 对数阻塞时长分布的均值与标准差 | 无量纲（`E20-01` 取 `6.75` 与 `0.45`，中位数约 `854 ms`） |
| $T_{\mathrm{base}}$ | 调控 | 流利句尾对应的基础静音挂起时长 | 单位 `ms`（默认 `600 ms`） |
| $\Delta T_{\mathrm{max}}$ | 调控 | 句中阻塞时允许追加的最大宽容挂起增量 | 单位 `ms`（默认 `1,400 ms`，上限合共 `2,000 ms`） |
| $p_{\mathrm{cont}}(y_{1:t})$ | 输入 | 流式解码前缀 $y_{1:t}$ 尚未说完的语义未完结概率 | 标量 $\in [0, 1]$ |
| $s_{\mathrm{disf}},\ \alpha_{\mathrm{sed}}$ | 输入/调控 | 前端 SED 输出的口吃紧绷/延长置信分与门控增益系数 | $s_{\mathrm{disf}} \in [0, 1]$，$\alpha_{\mathrm{sed}} \ge 0$（默认 `0.5`） |
| $T_{\mathrm{hang}}^{\mathrm{adapt}}$ | 目标 | 动态输出的单次自适应静音等待门限 | 单位 `ms`，落在 $[T_{\mathrm{base}},\, T_{\mathrm{base}} + \Delta T_{\mathrm{max}}]$ |

> **30 秒代入验算**：取 $\mu_{\ln}=6.75, \sigma_{\ln}=0.45$。固定窄阈值 `550 ms` 对应标准化分位数 $z = (\ln 550 - 6.75)/0.45 \approx -0.978$，右尾截断率高达 **`83.60%`**；常规 `600 ms` 处理论截断率仍达 **`78.37%`**。启用式 `(20-2)` 并设 $p_{\mathrm{cont}}=0.90, s_{\mathrm{disf}}=0.80, \alpha_{\mathrm{sed}}=0.5$ 时，门控乘积 $0.90\times 1.40 = 1.26$ 经截断至 `1.0`，挂起窗自动放宽至 `2,000 ms`（在 `1,900 ms` 处 $z \approx +1.777$，右尾截断率已降至 **`3.78%`**）；而在流利句尾 $p_{\mathrm{cont}}=0.05, s_{\mathrm{disf}}=0$ 时，式 `(20-2)` 仅给 **`670.0 ms`**。

<details data-pdf-mode="open-compact"><summary>推导证明：对数正态尾积分换元、饱和拐点与 E20-01 实测对照</summary>

1. **尾积分换元**：令 $z = (\ln T_{\mathrm{hang}} - \mu_{\ln})/\sigma_{\ln}$，在标准正态尾积分 $\int_z^\infty \frac{1}{\sqrt{2\pi}}e^{-u^2/2}\,\mathrm{d}u$ 中代换 $v = u/\sqrt{2}$，得 $\frac{1}{\sqrt{\pi}}\int_{z/\sqrt{2}}^\infty e^{-v^2}\,\mathrm{d}v = \frac{1}{2}\operatorname{erfc}(z/\sqrt{2})$，即式 `(20-1)`。
2. **退化极限与饱和拐点**：当用户流利说完句子时 $p_{\mathrm{cont}} \to 0$，式 `(20-2)` 自动退化回 $T_{\mathrm{base}}$。句中门控在 $p_{\mathrm{cont}}^* = (1 + \alpha_{\mathrm{sed}} s_{\mathrm{disf}})^{-1}$ 处封顶（取 $\alpha_{\mathrm{sed}}=0.5, s_{\mathrm{disf}}=0.8$ 时仅需 $p_{\mathrm{cont}} \ge 0.714$ 即触达上限 `2,000 ms`）。
3. **零 GPU 核验（`E20-01`）**：在 `200` 次模拟阻塞中，固定 `600 ms` 实测截断 `150/200`（**`75.0%`**，理论 `78.3656%`），固定 `1,500 ms` 截断 `20/200`（`10.0%`，理论 `10.5358%`）；自适应门限均值 `1,989.18 ms`，实测仅截断 `9/200`（**`4.5%`**），成功挽救 **`94.0%`** 的过早打断。

</details>

> **失效边界**：当语义未完结估计 $p_{\mathrm{cont}}$ 在流利停顿上误触发时，单轮响应会多等至多 $\Delta T_{\mathrm{max}} = 1.4\ \mathrm{s}$；而在固定 $p_{\mathrm{cont}}$ 下，仅 SED 误报最多额外增加 $\frac{\alpha_{\mathrm{sed}}}{1+\alpha_{\mathrm{sed}}}\Delta T_{\mathrm{max}} \approx 0.47\ \mathrm{s}$（取 $\alpha_{\mathrm{sed}}=0.5$）。

<a name="sec-20-1-3"></a>

### 20.1.3 核心式 2：构音障碍元音空间面积（VSA）与共振峰中心化比率（FCR）

给定 `/a/, /i/, /u/` 三个锚点元音的一、二共振峰坐标，定义二维鞋带面积 **VSA** 与对男女老幼声道长度更稳健的无量纲 **FCR**：

$$\mathrm{VSA} = \frac{1}{2}\Big|F_{1i}(F_{2a}-F_{2u}) + F_{1a}(F_{2u}-F_{2i}) + F_{1u}(F_{2i}-F_{2a})\Big|, \qquad \mathrm{FCR} = \frac{F_{2u} + F_{2a} + F_{1i} + F_{1u}}{F_{2i} + F_{1a}} \tag{20-3}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $(F_{1a}, F_{2a})$ | 输入 | 低央元音 `/a/` 的第一、第二共振峰频率 | 单位 `Hz`（健康成人参考 `730, 1090 Hz`） |
| $(F_{1i}, F_{2i})$ | 输入 | 高前元音 `/i/` 的第一、第二共振峰频率 | 单位 `Hz`（健康成人参考 `270, 2290 Hz`） |
| $(F_{1u}, F_{2u})$ | 输入 | 高后元音 `/u/` 的第一、第二共振峰频率 | 单位 `Hz`（健康成人参考 `300, 870 Hz`） |
| $\mathrm{VSA}$ | 目标 | 三个锚点元音在 $(F_1, F_2)$ 平面围成的三角形面积 | 单位 $\mathrm{Hz}^2$，越大代表构音分化越清晰 |
| $\mathrm{FCR}$ | 目标 | 四个低值共振峰之和与两个极值共振峰之和的比值 | 无量纲，健康约 `0.84`，完全塌缩趋近 `2.0` |

> **30 秒代入验算**：取健康成人坐标 `/a/(730, 1090)`、`/i/(270, 2290)`、`/u/(300, 870)`，算得 $\mathrm{VSA}_{\mathrm{healthy}} = \frac{1}{2}|270(220) + 730(-1420) + 300(1200)| = \mathbf{308{,}600\ \mathrm{Hz}^2}$，$\mathrm{FCR} = (870+1090+270+300)/(2290+730) = \mathbf{0.8377}$。重度构音障碍收拢至 `/a/(560, 1280)`、`/i/(390, 1760)`、`/u/(410, 1160)` 时，面积塌缩 **`85.03%`** 至 `46,200 Hz^2`，$\mathrm{FCR} = (1160+1280+390+410)/(1760+560) = \mathbf{1.3966} \approx \mathbf{1.397}$（即下方图 20-SVG1 绘制的重度塌缩示例）；中度样例（`E20-02`：`/a/(580, 1260)`、`/i/(380, 1790)`、`/u/(400, 1140)`）则塌缩 **`80.65%`** 至 `59,700 Hz^2`，$\mathrm{FCR}$ 升至 **`1.3418`**。

<details data-pdf-mode="open-compact"><summary>推导证明：FCR 声道尺度不变性、央元音退化极限与 30 s 截断审计</summary>

1. **声道缩放不变性**：儿童与成人声道长度相差近 $1.4\times$，若所有共振峰同乘比例系数 $c > 0$，VSA 会放大 $c^2$ 倍，而式 `(20-3)` 中 FCR 分子分母同为频率一次齐次项，因子 $c$ 精确消去。
2. **退化极限**：当构音无力使三元音全部收缩至同一中性央元音 $(F_1^*, F_2^*)$ 时，鞋带公式三项差值归零故 $\mathrm{VSA} \to 0$，同时 $\mathrm{FCR} \to (2F_2^* + 2F_1^*)/(F_2^* + F_1^*) = \mathbf{2.0}$。
3. **慢语速截断（`E20-02`）**：`35` 词句子在 `140 WPM` 正常语速下需 `15.0 s`，在 `48 WPM` 慢语速下延展至 **`43.75 s`**，落入 Whisper 固定 `30 s` 编码窗时直接切掉 **`31.43%`** 的尾段内容。

</details>

> **失效边界**：VSA 与 FCR 高度依赖共振峰跟踪精度；对伴随强气声、失声或剧烈震颤的重度构音障碍录音，LPC 极点容易误追谐波或丢失 $F_2$，须联合人工复核转录与语义意图分（SemScore）评估系统可用性。

![图 20-SVG1 口腔矢状剖面与 VSA 元音三角塌缩](../figures/svg/svg_ch20_vocal_tract_vsa.svg)

**三问读懂图 20-SVG1**：

- **① 左栏口腔矢状剖面怎样映射到右栏的 $(F_1, F_2)$ 平面？** 舌体上下张合决定咽腔与口腔前部容积比，控制第一共振峰 $F_1$；舌体前后伸缩决定前腔有效管长，控制第二共振峰 $F_2$。`/i/`（高前）、`/a/`（低央）、`/u/`（高后）由此撑开健康成人的外圈青绿色大三角（`308,600 Hz^2`）。
- **② 为什么构音障碍会让三角形向中央塌缩而非整体平移？** 神经肌肉受限削弱了舌尖与下颌抵达极端位置的能力，原本偏低的四项频率齐升、偏高的两项齐降，外圈三角向央元音 `/ə/` 收缩为红色小三角（重度示例中面积骤减 `85.03%` 至 `46,200 Hz^2`，`FCR` 升至 `1.397` 并朝 `2.0` 攀升），令元音决策边界互相吞并。
- **③ 除了元音模糊，工程部署还要跨过哪一道隐藏门槛？** 语速降至 `48 WPM` 以下时，普通长句耗时超过 `40 s`，固定 `30 s` 音频编码窗与 `600 ms` 静音截断会双重截断语义，必须改用流式无界编码并结合个性化微调。

<a name="sec-20-1-4"></a>

### 20.1.4 临床声学混杂分解、精确 ROC-AUC 审计与合成试听对照

临床健康音频建模极易落入**设备混杂捷径**：设特征 $\mathbf{x} = [\mathbf{z}_{\mathrm{bio}};\; \mathbf{z}_{\mathrm{dev}}] \in \mathbb{R}^{D}$ 同时含微弱病理信号（效应量 $\delta_{\mathrm{bio}}$）与强录音设备特征（$\delta_{\mathrm{dev}} \gg \delta_{\mathrm{bio}}$）。当医院队列内疾病标签 $y \in \{0,1\}$ 与设备标签 $d \in \{0,1\}$ 以概率 $\rho_{\mathrm{conf}} > 0.5$ 绑定，任意打分头 $s(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} - b$ 的精确 ROC-AUC 为曼—惠特尼成对排序概率：

$$\mathrm{AUC}(s;\, y) = \frac{1}{N_+ N_-}\sum_{i:\,y_i=1}\sum_{j:\,y_j=0}\Bigl(\mathbb{I}\bigl[s(\mathbf{x}_i) > s(\mathbf{x}_j)\bigr] + \frac{1}{2}\mathbb{I}\bigl[s(\mathbf{x}_i) = s(\mathbf{x}_j)\bigr]\Bigr) \tag{20-4}$$

其中 $N_+, N_-$ 分别为阳性与阴性测试样本数，$s(\mathbf{x}_i)$ 为分类器对第 $i$ 条样本输出的连续打分，$\mathbb{I}[\cdot]$ 为示性函数。以极简 2 阳 2 阴手算为例：若阳性样本得分为 `[0.9, 0.5]`、阴性样本得分为 `[0.7, 0.2]`，在全部 $2\times 2 = 4$ 个阳—阴配对中，`(0.9, 0.7)`、`(0.9, 0.2)`、`(0.5, 0.2)` 三对排序正确而 `(0.5, 0.7)` 一对倒序，故精确 $\mathrm{AUC} = 3/4 = \mathbf{0.75}$。纯设备捷径打分 $s = d$ 在混杂测试集上期望 AUC 高达 $\rho_{\mathrm{conf}}$（如 `0.90`），在设备均衡集退至 `0.50`，在设备反转的新医院更会翻转为 $1 - \rho_{\mathrm{conf}} = 0.10$。为消去设备方向而不伤及病理信号，必须在**同病种内部**分别计算两类设备均值差再平均，构造类内正交消除投影：

$$\mathbf{v}_{\mathrm{within}} = \frac{1}{2}\sum_{c \in \{0, 1\}}\bigl(\boldsymbol{\mu}_{d=1,y=c} - \boldsymbol{\mu}_{d=0,y=c}\bigr), \qquad \hat{\mathbf{u}}_{\mathrm{dev}} = \frac{\mathbf{v}_{\mathrm{within}}}{\|\mathbf{v}_{\mathrm{within}}\|_2}, \qquad \tilde{\mathbf{x}} = \mathbf{P}_\perp \mathbf{x} \tag{20-5}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{x},\ \tilde{\mathbf{x}}$ | 输入/输出 | 原始临床声学特征与正交消除设备方向后的去混杂特征 | $\mathbb{R}^D$（`E20-03` 取 $D=8$） |
| $y,\ d$ | 标签 | 真实疾病标签与录音设备/医院站点标签 | 二值 $\{0, 1\}$ |
| $\rho_{\mathrm{conf}}$ | 调控 | 训练集内阳性患者与特定设备绑定的混杂相关概率 | 标量 $\in [0.5, 1)$（`E20-03` 取 `0.90`） |
| $\boldsymbol{\mu}_{d,y}$ | 状态 | 设备 $d$ 且疾病标签 $y$ 子群的样本特征均值向量 | $\mathbb{R}^D$，需保证四类子群均有样本 |
| $\mathbf{v}_{\mathrm{within}},\ \hat{\mathbf{u}}_{\mathrm{dev}}$ | 状态 | 类内平均设备偏移向量及其单位化方向向量 | $\Vert \hat{\mathbf{u}}_{\mathrm{dev}}\Vert _2 = 1$ |
| $\mathbf{P}_\perp$ | 调控 | 设备轴的正交补投影算子 $\mathbf{I} - \hat{\mathbf{u}}_{\mathrm{dev}}\hat{\mathbf{u}}_{\mathrm{dev}}^\top$ | $\mathbb{R}^{D\times D}$ 对称幂等阵 |

为何不能跨病种直接求全局设备均值差 $\boldsymbol{\mu}_{d=1} - \boldsymbol{\mu}_{d=0}$？代数展开可得该混合差等于 $\boldsymbol{\delta}_{\mathrm{dev}} + (2\rho_{\mathrm{conf}} - 1)\boldsymbol{\delta}_{\mathrm{bio}}$：在 $\rho_{\mathrm{conf}} = 0.90$ 时它会混入 `80%` 的真实病理信号，正交消除后会连病灶一起抹平；而式 `(20-5)` 在同病种内部相减则将病理分量精确抵消。实验 `E20-03` 表明：在 $\rho_{\mathrm{conf}}=0.90, \delta_{\mathrm{dev}}=3.2, \delta_{\mathrm{bio}}=0.55$ 下，朴素岭分类器在随机划分集拿到虚假 **`0.8646`**（设备泄漏 AUC 高达 **`0.9850`**），换至设备均衡集与反转集跌至 `0.4786` 与 `0.1067`；经式 `(20-5)` 投影后，设备泄漏压至 `0.5763`，均衡与反转两集均稳定回到随机线以上（`0.5879 / 0.5559`）。

![图81 口吃静默阻塞触发默认 VAD 提前打断与自适应救援曲线及临床声学混杂因素导致的虚高 AUC 对比](../figures/fig81_ch18_stutter_vad_and_clinical_confound.png)

**三步读图 81**：

1. 看左图 `(a)`（对应 `E20-01`）：蓝色直方图呈现右偏阻塞时长，锈红理论曲线在 `600 / 1,500 ms` 给出 `78.3656% / 10.5358%` 截断率（红点实测 `75.0% / 10.0%`）；绿点横坐标为逐次自适应门限均值 `1,989.18 ms`，实测误截率压至 **`4.5%`**。
2. 看右图 `(b)`（对应 `E20-03`）：以虚线 `AUC = 0.50` 为界，锈红朴素模型在左侧混杂集（`0.865`）和设备泄漏（`0.985`）虚高，到右侧均衡（`0.479`）与反转新医院（`0.107`）瞬间崩溃。
3. 对比青绿斜纹柱：类内正交投影把跨院均衡与反转表现双双拉回 `0.55+`（图中保留三位小数，`E20-03` 报告原始四位）。

> **即学即听 20-A `[真实衍生 + 机理合成听觉对照]`：Groups B & C 无障碍与呼吸声探针（各组共享导出增益，试听前请调低音量）**
>
> 本章音频套件共 10 段（`8` 段源自真实母源衍生 + 仅 `2` 段干咳与哮鸣为纯 NumPy 机理合成；另 `2` 段普通话四声音频已在第 3 章 §3.3.4 联动试听）。本章与 `E20-04`/`E20-10` 统一采用**超额峰度** $\kappa_{\mathrm{ex}} = \kappa_{\mathrm{raw}} - 3$（高斯白噪 $\kappa_{\mathrm{ex}} = 0$），区别于第 19 章式 `(19-18)` 的原始峰度 $\kappa_{\mathrm{raw}}$（高斯为 `3.0`）。Group B 两段基于真实人声母源衍生（共享增益 `1.0953`）；Group C 经听觉安全响度校准（共享增益 `0.9171`），干咳与哮鸣 RMS 仅差 **`4.22 dB`**：
>
> | 试听音频（`16 kHz` 单声道） | 来源与组别（共享增益） | RMS / Peak (dBFS) | 关键时间戳与声学量化要点 |
> |---|---|---:|---|
> | [`ch19_stutter_block_prolong.wav`](../codes/chapters/ch19/audio/ch19_stutter_block_prolong.wav) | 真实 `zh_male_clean.wav` 衍生 (`1.0953`) | $-19.29$ / $-1.41$ | `0.40 s` 起音后在 `0.46–1.71 s` 出现 `1.25 s` 静默阻塞（$-54.14\ \mathrm{dBFS}$），随后接 `0.80 s` 延长音 |
> | [`ch19_dysarthric_slurred.wav`](../codes/chapters/ch19/audio/ch19_dysarthric_slurred.wav) | 真实 `en_calm_slow.wav` 衍生 (`1.0953`) | $-22.94$ / $-2.54$ | `1.55×` 慢速、共振峰向央元音收拢并伴轻微气声震颤 |
> | [`ch19_respiratory_dry_cough.wav`](../codes/chapters/ch19/audio/ch19_respiratory_dry_cough.wav) | 机理合成 · 非临床 (`0.9171`) | $-23.89$ / $-1.41$ | `0.14 / 0.90 / 1.66 s` 三次干咳爆发：$\kappa_{\mathrm{ex}} = \mathbf{33.25}$、波峰因数 `13.30`、谱平坦度 `0.4535` |
> | [`ch19_respiratory_wheeze.wav`](../codes/chapters/ch19/audio/ch19_respiratory_wheeze.wav) | 机理合成 · 非临床 (`0.9171`) | $-19.67$ / $-11.91$ | `0.16–2.40 s` 约 `450 Hz` 持续窄带哮鸣：$\kappa_{\mathrm{ex}} = \mathbf{-0.45}$、窄带峰中比 **`75.66 dB`** |

<a name="sec-20-1-5"></a>

### 20.1.5 无障碍与临床健康声学 5 项里程碑支柱及合规边界

以下 5 行提炼无障碍与临床声学的核心架构支柱（完整开放语料 `SEP-28k / TORGO / UASpeech / AphasiaBank / ICBHI 2017`、心肺探针及许可细目请查阅 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与 [生态与合规总库](../site/ecosystem.html)）：

| 里程碑支柱 | 出处与年份 | 预训练数据与骨干设计 | 领域突破与工程边界 |
|---|---|---|---|
| **Project Euphonia & UIUC SAP** | `2409.09190` (2024) / `2507.22047` (2025) | 约 `2,000` 人 `120 万` 条非典型英语；SAP 涵盖 5 类病因 `415 h / 524` 人并纳入口吃 | 明确区分训练与复核参考变化；引入 **SemScore** 与 WER 并列评测语义意图；配合统一口吃 SED-LLM（`2505.22005`）降重复幻觉 |
| **Google HeAR** | `2403.02522` (2024) | 承接 Audio-MAE（`2207.06405`）范式，ViT-MAE 预训练于 **`3.13 亿` 段** `2 s` 咳嗽与呼吸声 | 支撑少标注结核与肺功能筛查；许可暗礁 `L25`：代码 Apache-2.0，权重受 **HAI-DEF** 条款门控 |
| **OPERA & RespLLM** | `2406.16148` / `2410.05361` (2024) | `OPERA` 汇总 `13.6 万` 条（`440 h`）呼吸音频；`RespLLM` 联合音频与人口学/症状病史 | 建立 `19+` 项呼吸基准；表 2 七源任务跨任务 `RespLLM` 平均 AUROC `0.8072` vs 单任务纯音频 `0.6597`（注意输入与训练协议不同） |
| **Bridge2AI-Voice & MARVEL** | `2508.20717` (2025) | NIH 多中心嗓音与电子病历语料；`MARVEL` 仅在派生声学特征上运行多任务主干 | 跨神经、呼吸与嗓音病变联合筛查，以不传原始波形的架构降低隐私暴露（仍须评估特征再识别风险） |
| **ElevenLabs Scribe v3 Live Medical** | 2026（商业 API） | `90+` 语种实时/批处理转写，带词级时间戳、说话人分离、非语音事件与医学术语专版 | 临床问诊实时记录商业标杆，落地前须核验 HIPAA BAA 协议与端侧脱敏边界 |

> **科学严谨性与非诊断合规警示（Coppock 等 2024 混杂审计）**：[Coppock 等（2024）](https://www.nature.com/articles/s42256-023-00773-8)分析英国 `67,842` 人录音与 PCR 结果发现，按年龄、性别和自报症状匹配后，音频分类器筛查性能显著滑坡且未优于简单症状问卷。工程评测必须坚持**说话人、设备、医院三隔离划分**，用式 `(20-4)`–`(20-5)` 审计设备泄漏并与非音频基线对照。本章全部临床仿真仅供教学研究，不可用于医学诊断或治疗；产品化转化须依适用法域评估医疗器械认定（如 FDA PCCP）及 HIPAA / GDPR 第 9 条生物健康数据合规要求。

> **本节失效边界**：默认 `500～800 ms` 静音阈值的常规 Voice Agent 面对超 `1 s` 口吃阻塞时误打断率逾 `70%`；固定 `30 s` 编码窗在低于 `60 WPM` 的构音障碍长句中会直接截断尾部语义；临床声学建模若未三隔离说话人、硬件与站点，超 `0.85` 的随机划分 AUC 往往源自混杂捷径而非真实病理规律。

---

<a name="sec-20-2"></a>

## 20.2 `[★★ 进阶选读]` 域偏移轴三：神经脑机瞬时语音、内心言语隐私门控与构音运动学编码

> **范围边界说明**：本节仅从信号处理、因果延迟预算与物理表征编码视角剖析神经/无声语音解码与构音反演，不涉及神经外科植入手术方案或临床医疗器械操作规程。

<a name="sec-20-2-1"></a>

### 20.2.1 物理与神经突破：10 ms 皮层微电极瞬时合成与内心言语密码词门控

空气声压以每秒数万次振荡传播，但其背后的物理发声引擎——舌尖、舌面、舌背、上下唇、下颌、软腭与声门——是一套受肌肉惯性约束的**低维平滑动力学系统**，机械运动带宽被自然限制在 **`5～15 Hz`**。这一物理事实把侵入式脑机语音接口与超低码率语音编码连成一体。

神经语音假体在 2023～2025 年跨越了三道里程碑，将脑机交流从“慢速拼字”推进到“零感知延迟自然发声与隐私可控思考”：

- **词表与速率坐标原点（2023–2024）**：Willett 等（*Nature* 2023，Utah 微电极 `62 WPM`）、Metzger 等（*Nature* 2023，高密度 ECoG `78.3 WPM` 兼驱动数字人）与 Card 等（*NEJM* 2024，首日 `30 min` 跑通 `50` 词、次日 `+1.4 h` 扩至 **`125,000` 词**，后期自由对话 WER 稳至 **`2.5%～3.7%`**、速率 `31.6 WPM`）确立了大词表微电极与皮层表面 ECoG 两条基准线。
- **突破词级延迟墙：UC Davis `Wairagkar et al.`（*Nature* 2025，`doi:10.1038/s41586-025-09127-3`）**：在 `n=1` 重度构音障碍 ALS 受试者左侧腹侧中央前回植入 `256` 通道皮层内微电极，不经文本中转而将神经脉冲以 **`10 ms` 帧移因果直出**声学特征并驱动神经声码器即时发声。系统无需等词或句子结束，可同步还原提问升调、重音强调，甚至让受试者即时哼唱简单三音阶旋律，使脑机对话迈向实时通话（当前仍属单病例侵入式植入队列，跨受试者泛化与跨日电极漂移校准尚未解决）。
- **破解隐私读心隐患：Stanford `Kunz et al.`（*Cell* 2025，`doi:10.1016/j.cell.2025.06.015`）**：在侵入式运动皮层微电极小样本队列（`n=4` 名瘫痪受试者）上证实，无需费力尝试肌肉发声，仅凭**无声内心言语（Inner Speech）**即可实时解码 `125,000` 词开放句。更关键的是，团队发现尝试发声与内心默念存在可分神经几何维度，并首创**密码词触发隐私解锁门控（Mental Password Gate）**——系统平时保持静默，仅当用户主动默念预设密码词才以 **`> 98%`** 准确率（论文实测 `98.75%`）解锁解码，阻断私密思绪被动外泄；但其手术侵入性与个体化校准仍是临床推广边界。
- **高密度 ECoG 与无创/肌电路线**：UCSF `Littlejohn et al.`（*Nature Neuroscience* 2025）用 `253` 通道高密度 ECoG 与循环神经换能器实现 **`80 ms` 增量流式个性化语音合成**；无创路线中 d'Ascoli 等（`2412.17829`）跨 `723` 人验证对数线性数据缩放，Brain2Qwerty（`2502.17480`、`2608.18114`）记录打字 MEG 平均 CER `32%`（最优 `19%`）、EEG `67%` 与自然句 MEG 平均 WER `39%`；表面肌电 `emg2speech`（`2510.23969`）与少通道丢弃训练（`2602.06460`）则探索面颈肌电的无声构音合成（对低声耳语脑电判别实验如 `arXiv:2612.21590`，须严格区分限定发声任务与无声连续开放解码）。

<details data-pdf-mode="open-compact"><summary>基线档案：Willett (2023)、Metzger (2023) 与 Card (2024) 八要素同口径临床试验对照</summary>

| 同口径维度 | Willett 等（*Nature*, 2023） | Metzger 等（*Nature*, 2023） | Card 等（*NEJM*, 2024） |
|---|---|---|---|
| **电极与脑区** | 左腹侧 `6v` 皮层内微电极（`4×64=256` 通道，句解码用 `128`） | 左感觉运动/颞叶表面高密度 `ECoG`（`253` 电极，`3 mm` 间距） | 左中央前回 `6v / 4 / 55b` 微电极（`4×64=256` 通道） |
| **受试者与校准** | `n=1`（ALS T12），`15` 天采 `10,850` 句（约 `16.8 h`） | `n=1`（卒中 `18` 年），`13` 天采约 `17.7 h` | `n=1`（ALS），首日 `30 min`（`213` 句）→次日 `+1.4 h`；`32` 周累计 `248.3 h` |
| **解码与语言模型** | `5` 层 GRU+CTC `39` 音素 → Kaldi `125k` `3-gram` | 1D-Conv+`4` 层 biGRU+CTC → KenLM `5-gram` + HuBERT 声码器 | `80 ms` 步 RNN 音素解码 → 开源两级语言模型重打分 |
| **词表与 WER** | `50` 词 `9.1%`；`125k` 词在线 `23.8%`（离线 `11.8%`；不重训约 `30%`） | `50` 短语 `4.92%`；`1,024` 词中位 `25.5%`（合成听写 `54.4%`）；`39,378` 词 `27.6%` | `50` 词 `0.44%→0%`；`125k` 词 `9.8%→2.5%`；自由对话 `3.7%` |
| **速率与延迟步** | **`62 WPM`**（手写 BCI `18 WPM` 的 `3.4×`）；`20 ms` 特征帧 / `80 ms` 音素步 | **`78.3 WPM`**（停 `300～500 ms`）；文本 `120 ms` 步、语音 `5 ms` 块、虚拟人 `50 ms` | **`31.6 WPM`**（残余构音 `6.8 WPM`）；`80 ms` 步，29 天仅重校准 3 次（约 `7.5 min`/次） |

注：硬膜下 ECoG 虽空间分辨率较粗，但冻结分类器跨 `61` 天停录仍保持 `96.8%` 稳定准确率；皮层内微电极单神经元信噪比极高，奠定了 2025 年 Wairagkar `10 ms` 合成与 Kunz 内心言语解码的物理底座。

</details>

![图 20-SVG2 人脑皮层 6v/4/55b 五类 BCI 传感器解剖与实时解码对照](../figures/svg/svg_ch20_bci_cortex_sensors.svg)

**三问读懂图 20-SVG2（左右两栏对照）**：

- **① 左栏 `(a)` 上半区为何重点标注大脑左半球 `6v`、`4` 与 `55b` 三个皮层区？** 腹侧运动前区（`6v`）、初级运动皮层口面部表征区（`4`）与喉部韵律控制区（`55b`）分别负责音素口型编码、唇舌下颌直接驱动与声带基频语调调制，正是侵入式微电极捕获高信噪比神经脉冲的核心解剖靶点。
- **② 左栏 `(a)` 下半区的五类传感器如何在侵入层级与空间分辨率上逐级跃升？** 由上至下依次为 `EEG` 头皮脑电（无创、`~10–30 mm`）、`MEG` 脑磁图（无创磁屏蔽、`~5–10 mm`）、`fMRI` 功能磁共振（无创但血氧滞后、`~1–3 mm`）、`ECoG` 硬膜下网格（半侵入皮层表面、`~1–3 mm`）与`犹他微电极阵列`（侵入皮层内、`~0.05–0.4 mm`），侵入越深则单神经元尺度越精细、信噪比越高。
- **③ 右栏 `(b)` 为何并列展示 `Wairagkar (2025)` 与 `Kunz (2025)` 两项 2025 侵入式里程碑？** 上方 `Wairagkar` 卡片用 `256` 通道微电极与 `10 ms` 因果解码直出声学帧，解决“实时发声且保留语调哼唱”的表达延迟问题；下方 `Kunz` 卡片在无声内心默想后前置密码词隐私门控，默念口令才解锁开放词解码，守住“阻断私密想法泄露”的伦理红线。

<a name="sec-20-2-2"></a>

### 20.2.2 因果流式脑机语音延迟分解与流水线实时率约束

记神经信号增量帧移为 $T_{\mathrm{inc}}$，编码器、因果换能器、流式声码器与播放缓冲的单步耗时分别为 $T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}, T_{\mathrm{buf}}$，整句时长为 $D_{\mathrm{utt}}$。增量流式首音延迟 $L_{\mathrm{stream}}$、整句批处理延迟 $L_{\mathrm{utt}}$ 与步级计算实时率 $\mathrm{RTF}_{\mathrm{causal}}$ 满足：

$$L_{\mathrm{stream}} = T_{\mathrm{inc}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}}, \qquad L_{\mathrm{utt}} = D_{\mathrm{utt}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}} \tag{20-6}$$

式中 $L_{\mathrm{stream}}$ 与 $L_{\mathrm{utt}}$（单位 `ms`）分别为增量流式起音延迟与整句批处理延迟，$T_{\mathrm{inc}}$ 为神经增量步长，$D_{\mathrm{utt}}$ 为整句总时长。为避免流式队列随时间无限积压，须进一步检验按新增帧移归一化的步级计算实时率：

$$\mathrm{RTF}_{\mathrm{causal}} = \frac{T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}}}{T_{\mathrm{inc}}} \tag{20-7}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $T_{\mathrm{inc}},\ D_{\mathrm{utt}}$ | 输入 | 因果流式采集增量帧移与整句尝试口语总时长 | 单位 `ms`（`E20-05` 取 `80 ms` 与 `3,500 ms`） |
| $T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}$ | 状态 | 神经编码器、因果换能器与流式声码器单步耗时 | 单位 `ms`（`E20-05` 取 `28 / 22 / 45 ms`） |
| $T_{\mathrm{buf}}$ | 状态 | 声卡输出与播放端固定缓冲延迟 | 单位 `ms`（`E20-05` 取 `35 ms`） |
| $L_{\mathrm{stream}},\ L_{\mathrm{utt}}$ | 目标 | 增量流式首音延迟与离线整句批处理首音延迟 | 单位 `ms`（越低交互越自然，对话门限 `< 1,000 ms`） |
| $\mathrm{RTF}_{\mathrm{causal}}$ | 目标 | 按新增帧移 $T_{\mathrm{inc}}$ 归一化的串行计算实时率 | 无量纲；$> 1$ 时须启用三级流水线并行防积压 |

在 `E20-05` 算例中，后段固定管线 $28+22+45+35 = 130\ \mathrm{ms}$：`3,500 ms` 整句批处理延迟高达 **`3,630 ms`**，`500 ms` 滑窗降至 `630 ms`，`80 ms` 因果 ECoG 压至 **`210 ms`**（较整句提速 **`17.29×`**，远低于 `1,000 ms` 自然对话门限，但仍为第 18 章助听器 `5 ms` 梳状滤波红线的 `42.0×`）。

当串行 $\mathrm{RTF}_{\mathrm{causal}} = 95/80 = 1.1875 > 1$ 时，须改用三级流水线并行，只要最慢单级 $\max(T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}) = 45\ \mathrm{ms} < 80\ \mathrm{ms}$ 即可无积压运行。反之，若任意单级耗时超过增量帧移（$\max(T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}) > T_{\mathrm{inc}}$，例如把帧移缩至 `40 ms` 而声码器仍需 `45 ms`），即便启用三级并行，队列每步也会净积压 `5 ms`，延迟随时间线性发散而失稳。相比之下，Wairagkar 等（*Nature* 2025）凭借单神经元高瞬时信噪比与轻量化因果网络，将整条端到端链路进一步压缩至 **`10 ms`** 帧移级（仅助听器红线的 `2.0×`），打破了 ECoG 因高伽马包络时窗信噪比受限（$\propto \sqrt{T_{\mathrm{win}}}$）而难以低于 `80 ms` 步长的物理瓶颈。

理解这三道延迟标尺时，须区分各自的实时听觉反馈回路：助听器 `5 ms` 红线约束的是开放耳道直达声与放大声叠加引发的梳状滤波染色；`210 ms` 流式 ECoG 约束的是双人自然对话轮次节奏（`< 1,000 ms`）；而 `10 ms` 微电极瞬时合成则让使用者能边发声边听见自身音高变化，首次实现脑机实时听觉调音与歌唱。

<a name="sec-20-2-3"></a>

### 20.2.3 核心式 3：SPARC 声学—构音运动学平滑反演（AAI）与 Sylber 2.0 音节压缩

UC Berkeley 提出的 **SPARC**（`2406.12998`）从语音中反演 `50 Hz`、`12` 路类似电磁构音仪（EMA）的声道运动轨迹与 `2` 路主声源特征（基频与响度，合共 `14` 维标准特征，可扩展至 `17` 通道）外加说话人嵌入；后续 **Sylber / Sylber 2.0**（`2410.07168`、`2601.22306`）沿音节边界进一步压缩至 `4.5 Hz`（`60 s` 语音仅 `270` 单元，较 `50 Hz` 压缩 **`11.11×`**，每单元 `12 bit` 折合 **`54.0 bps`**）。

由于不同舌唇组合可能产生相近声学共振峰，前向声道矩阵 $\mathbf{A}$ 往往病态。为此把构音器官的 `5～15 Hz` 惯性低通先验写成二阶时间差分加速度惩罚，极小化二次变分泛函：

$$\mathcal{L}_{\mathrm{AAI}}(\mathbf{U}) = \sum_{t=1}^{T}\big\|\mathbf{A}\mathbf{u}_t - \mathbf{y}_t\big\|_2^2 + \lambda_{\mathrm{kin}}\sum_{t=2}^{T-1}\big\|\mathbf{u}_{t+1} - 2\mathbf{u}_t + \mathbf{u}_{t-1}\big\|_2^2 = \big\|\mathbf{U}\mathbf{A}^\top - \mathbf{Y}\big\|_F^2 + \lambda_{\mathrm{kin}}\big\|\mathbf{D}_2\mathbf{U}\big\|_F^2 \tag{20-8}$$

其中 $\mathbf{U}\in\mathbb{R}^{T\times M}$ 为待求解构音轨迹、$\mathbf{Y}\in\mathbb{R}^{T\times D}$ 为声学观测、$\mathbf{D}_2$ 为二阶差分加速度算子、$\lambda_{\mathrm{kin}} \ge 0$ 为平滑权重。对 $\mathbf{U}$ 求导置零并记对称半正定平滑矩阵 $\mathbf{L} = \mathbf{D}_2^\top \mathbf{D}_2 \in \mathbb{R}^{T\times T}$，得到连续西尔维斯特（Sylvester）方程：

$$\begin{aligned}
\frac{1}{2}\nabla_{\mathbf{U}}\mathcal{L}_{\mathrm{AAI}}(\mathbf{U})
&= \bigl(\mathbf{U}\mathbf{A}^\top - \mathbf{Y}\bigr)\mathbf{A} + \lambda_{\mathrm{kin}}\,\mathbf{D}_2^\top \mathbf{D}_2\,\mathbf{U} = \mathbf{0} \\
&\iff \mathbf{U}\bigl(\mathbf{A}^\top\mathbf{A}\bigr) + \lambda_{\mathrm{kin}}\,\mathbf{L}\,\mathbf{U} = \mathbf{Y}\mathbf{A}
\end{aligned} \tag{20-9}$$

式中 $\mathbf{A}^\top\mathbf{A}$ 与 $\mathbf{L}$ 分别从右侧耦合构音通道、从左侧耦合时间帧。对 $\mathbf{L}$ 作正交特征分解 $\mathbf{L} = \mathbf{Q}\operatorname{diag}(\mu_1, \dots, \mu_T)\mathbf{Q}^\top$ 并左乘 $\mathbf{Q}^\top$，记频域矩阵 $\tilde{\mathbf{U}} = \mathbf{Q}^\top\mathbf{U}$、$\tilde{\mathbf{B}} = \mathbf{Q}^\top(\mathbf{Y}\mathbf{A})$，原大规模耦合系统便解耦为 $T$ 个独立的 $M \times M$ 小方程组：

$$\bigl(\mathbf{A}^\top\mathbf{A} + \lambda_{\mathrm{kin}}\,\mu_k\,\mathbf{I}_M\bigr)\,\tilde{\mathbf{u}}_k = \tilde{\mathbf{b}}_k, \qquad k = 1, \dots, T, \qquad \hat{\mathbf{U}} = \mathbf{Q}\tilde{\mathbf{U}} \tag{20-10}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{U},\ \mathbf{u}_t$ | 目标 | 整段与第 $t$ 帧的声道构音器官位置轨迹矩阵/向量 | $\mathbf{U}\in\mathbb{R}^{T\times M}$（`50 Hz` 下 `1 s` 取 $T=50$） |
| $\mathbf{Y},\ \mathbf{y}_t$ | 输入 | 整段与第 $t$ 帧的含噪声学观测特征矩阵/向量 | $\mathbf{Y}\in\mathbb{R}^{T\times D}$，满足 $\mathbf{y}_t = \mathbf{A}\mathbf{u}_t + \boldsymbol{\epsilon}_t$ |
| $\mathbf{A}$ | 状态 | 构音到声学的前向线性化映射矩阵（常具高条件数） | $\mathbf{A}\in\mathbb{R}^{D\times M}$（`E20-06` 条件数 $\kappa(\mathbf{A})=25.0$） |
| $\mathbf{D}_2,\ \mathbf{L}$ | 调控 | 二阶时间差分加速度算子与对称半正定平滑算子 $\mathbf{D}_2^\top\mathbf{D}_2$ | $\mathbf{D}_2\in\mathbb{R}^{(T-2)\times T}$，$\mathbf{L}\in\mathbb{R}^{T\times T}$ |
| $\lambda_{\mathrm{kin}}$ | 调控 | 运动学加速度平滑正则强度 | $\lambda_{\mathrm{kin}} \ge 0$（`E20-06` 取 `0.35`） |
| $\mathbf{Q},\ \mu_k$ | 状态 | $\mathbf{L}$ 的正交特征基与非负特征值（对应频率四次方 $\approx \omega_k^4$） | $\mathbf{Q}^\top\mathbf{Q}=\mathbf{I}_T$，$\mu_k \ge 0$（含两维零空间） |
| $\tilde{\mathbf{u}}_k,\ \tilde{\mathbf{b}}_k$ | 状态 | 频域变量 $\tilde{\mathbf{U}}$ 与右端项 $\tilde{\mathbf{B}}$ 的第 $k$ 行转置列向量 | $\mathbb{R}^M$，$k = 1,\dots,T$ |

> **30 秒代入验算**：若前向矩阵奇异值为 $(1.5, 0.9, 0.35, 0.06)$，条件数 $\kappa(\mathbf{A}) = 1.5/0.06 = \mathbf{25.0}$。幅度仅 `0.08` 的观测噪声沿最小奇异方向经伪逆 $\mathbf{A}^+$ 被放大 $1/0.06 \approx \mathbf{16.7\times}$，把光滑舌位撕成高频锯齿（无正则 $\lambda_{\mathrm{kin}}=0$ 时 `E20-06` RMSE 飙至 **`0.7590`**）。加入 $\lambda_{\mathrm{kin}}=0.35$ 求解式 `(20-10)` 后，高频模态获四阶托底，RMSE 骤降至 **`0.2640`**（降幅 **`2.88×`**），KKT 一阶梯度残差仅 **`8.56e-12`**。

<details data-pdf-mode="open-compact"><summary>推导证明：二阶差分频响四次方衰减、行方程转置解耦与过平滑极限</summary>

1. **行方程转置解耦**：对式 `(20-9)` 左乘 $\mathbf{Q}^\top$ 得 $\tilde{\mathbf{U}}(\mathbf{A}^\top\mathbf{A}) + \lambda_{\mathrm{kin}}\boldsymbol{\Lambda}\tilde{\mathbf{U}} = \tilde{\mathbf{B}}$。提取第 $k$ 行 $\tilde{\mathbf{u}}_k^\top(\mathbf{A}^\top\mathbf{A}) + \lambda_{\mathrm{kin}}\mu_k \tilde{\mathbf{u}}_k^\top = \tilde{\mathbf{b}}_k^\top$，利用 $\mathbf{A}^\top\mathbf{A}$ 对称性对等式两边整体转置，由此推出式 `(20-10)`，总复杂度由 $O(T^3 M^3)$ 降至 $O(T^2 M + T M^3)$。
2. **四阶低通与退化极限**：对复指数 $e^{\mathrm{j}\omega_k t}$ 施加二阶差分得特征值 $\mu_k = |1 - 2e^{-\mathrm{j}\omega_k} + e^{-2\mathrm{j}\omega_k}|^2 = 16\sin^4(\omega_k/2) \approx \omega_k^4$。常数与匀速斜坡落在 $\mathbf{L}$ 的二维零空间（$\mu_1=\mu_2=0$）中零失真放行；但若 $\lambda_{\mathrm{kin}} \to \infty$ 过度平滑，也会把 `2～4.5 Hz` 的真实音节舌动拉平成直线。

</details>

> **失效边界**：低频构音运动学编码（SPARC / Sylber 2.0）高度贴合人类声道物理，难以忠实重建非语音宽带环境音效、复调音乐或高频金属摩擦声；在跨语种齿龈/咽化辅音上也须补充对应声源辅助通道。

![图139 神经无声语音 ECoG/sEMG 解码、SPARC/Sylber 构音运动学编码与生物工业声学域偏移全景](../figures/fig139_concept_neuro_sparc_bioacoustics.png)

**三步读图 139（承上启下连接 §20.2 与 §20.3）**：

1. 看左栏 `(a)` 上部：SPARC 将声道与声源解耦为 `50 Hz` `14` 维构音轨迹，Sylber 2.0 沿音节边界再压 `11×` 至 `4.5 Hz`。
2. 看左栏 `(a)` 下部：对照 `80 ms` ECoG 步长加 `130 ms` 管线的 `210 ms` 算例与助听器 `5 ms` 声学反馈墙，衔接本节更新的 `10 ms` 微电极瞬时合成。
3. 向右过渡至右栏 `(b)`：预告 §20.3 如何打破 `0～8 kHz` 人声窄门，拓宽至 `32～96 kHz` 与逐通道能量归一化（PCEN），服务生态监测与工业诊断。

<a name="sec-20-2-4"></a>

### 20.2.4 神经脑机与构音编码 5 项里程碑支柱及失效边界

以下 5 行汇总神经语音与构音编码支柱（更多跨受试者评测与激活修补可解释性研究 `2602.01247 / 2609.31992`、LLM 综述 `2603.11877` 见 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与 [生态与合规总库](../site/ecosystem.html)）：

| 里程碑支柱 | 出处与年份 | 采集载体或编码范式 | 核心定量突破与工程边界 |
|---|---|---|---|
| **UC Davis `Wairagkar et al.`** | *Nature* 2025 (`doi:10.1038/s41586-025-09127-3`) | `256` 通道腹侧中央前回皮层内微电极、`10 ms` 帧移因果直出神经声码器 | **`10 ms` 帧移瞬时语音合成**，同步还原提问语调、词重音与简单歌唱；属 `n=1` ALS 微电极单病例队列，承接 Card (*NEJM* 2024) `125k` 词 `2.5%～3.7%` WER |
| **Stanford `Kunz et al.`** | *Cell* 2025 (`doi:10.1016/j.cell.2025.06.015`) | 运动皮层微电极解码**无声内心言语（Inner Speech）** | `n=4` 侵入式微电极小样本验证 `125k` 开放词表解码，首创**密码词触发隐私解锁门控**（准确率 `> 98%`）与意图维度滤波防思绪泄露 |
| **UCSF `Littlejohn et al.`** | *Nature Neuroscience* 2025 | 高密度硬膜下 `ECoG`（`253` 电极）+ 循环神经换能器 | 每 **`80 ms`** 增量连续合成个性化语音（`E20-05` 首音预算 `210 ms`），不穿刺皮层且跨 `61` 天停录分类稳健 |
| **无创 MEG/EEG 与 sEMG 路线** | `2412.17829` / `2502.17480` / `2608.18114` / `2510.23969` | 非侵入式脑磁/头皮脑电对齐；面颈表面肌电映射 S3 语音表征 | 跨 `723` 人验证对数线性缩放；打字 MEG 平均 CER `32%`（最优 `19%`）、EEG `67%`；自然句 MEG 平均 WER `39%`；`emg2speech` 配 `2602.06460` 少通道丢弃 |
| **SPARC 与 Sylber 2.0** | `2406.12998` / `2410.07168` / `2601.22306` | `50 Hz` `14` 维 EMA 物理声道轨迹 $\to$ `4.5 Hz` 音节级单元 | 物理可编辑、零样本跨人跨语种重建；较 `50 Hz` SSL 压缩 **`11.11×`**，等效仅 `54 bps` |

> **本节失效边界**：侵入式微电极与 ECoG 当前仍以 `n=1` 个体植入校准为主，缺乏跨人零样本迁移；无创头皮 EEG 受颅骨低通与容积传导制约（打字 CER 约 `67%`），难以直接支撑开放自然句实时解码；sEMG 对贴片位移与出汗阻抗漂移敏感；而 SPARC / Sylber 仅适用于人类构音压缩，无法替代宽带通用音效编解码。

---

<a name="sec-20-3"></a>

## 20.3 `[★★ 进阶选读]` 域偏移轴四：宽带生物声学与工业旋转轴承异常检测

把麦克风移出人类口腔，通用音频基础模型迎来最严苛的跨界试金石——**野外被动生物声学监测（Bioacoustics）**与**工业旋转机械无监督异常声检测（UASD）**。两者共享同一套频谱自编码与跨模态 Transformer 原语，但前提是先拆除语音前端设下的 `16 kHz / 80-Mel` 频带牢笼。

<a name="sec-20-3-1"></a>

### 20.3.1 物理直觉与梅尔高频展宽 / 奈奎斯特折叠定理

大象与蓝鲸次声低至 `< 20 Hz`，鸣禽快速调频扫频（FM Chirp）密集分布于 `3～12 kHz`，海豚哨声与蝙蝠超声更延伸至 `20～100 kHz`；而滚动轴承早期外圈剥落会以 `50～300 Hz` 的低频周期撞击，反复激振 `2～10+ kHz` 的金属外壳高频结构共振。直接套用语音前端会立即触发两项硬失真：

对第 0 章 HTK 梅尔映射 $m(f) = 2595\log_{10}(1 + f/700)$ 求导取倒数，乘以均匀步长 $\Delta m = (m(f_{\max}) - m(f_{\min}))/(M + 1)$，得到单个梅尔通道的局部物理带宽 $\Delta f(f)$ 与任意高频 $f$ 在采样率 $f_s$ 下的精确折叠频率：

$$\begin{aligned}
\Delta f(f) &= \left(\frac{\mathrm{d}m}{\mathrm{d}f}\right)^{-1}\Delta m = \frac{\ln 10}{2595}\bigl(700 + f\bigr)\,\Delta m, \\
f_{\mathrm{alias}}(f;\,f_s) &= \left|f - f_s\,\operatorname{round}\!\left(\frac{f}{f_s}\right)\right| \in \left[0,\; \frac{f_s}{2}\right]
\end{aligned} \tag{20-11}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $f,\ f_s$ | 输入 | 声源真实物理频率与模数采样率 | 单位 `Hz`（奈奎斯特折叠线为 $f_s / 2$） |
| $M,\ \Delta m$ | 调控 | 梅尔滤波器通道数与等距梅尔步长 $(m(f_{\max})-m(f_{\min}))/(M+1)$ | `80` 维语音梅尔步长约 `35.06 mel` |
| $\Delta f(f)$ | 目标 | 频率 $f$ 处单个梅尔通道覆盖的物理频率宽度 | 单位 `Hz`，严格随 $(700 + f)$ 线性展宽 |
| $f_{\mathrm{alias}}(f; f_s)$ | 目标 | 无抗混叠滤波时高频成分倒折落入基带的假频率 | 单位 `Hz`，落在 $[0, f_s/2]$ |

因为 $\Delta f(f) \propto (700 + f)$，标准 `80` 维语音梅尔（`0～8 kHz`）在 `6,000 Hz` 处的局部带宽（**`208.44 Hz`**）精确是 `300 Hz` 处（`31.11 Hz`）的 $(700+6000)/(700+300) = \mathbf{6.70\times}$（`7,500 Hz` 处达 `255.11 Hz`），足以把间隔 `107 Hz` 的轴承调制边带挤进同一通道；升级至 `32 kHz / 256-Mel` 后，`6,000 Hz` 带宽细化至 **`82.70 Hz`**。更危险的是在奇数奈奎斯特区 $\mathrm{d}f_{\mathrm{alias}}/\mathrm{d}f = -1$：若无抗混叠滤波，`8 kHz` 窄带采样会把 `6.2 kHz` 鸟鸣倒折为 `1,800 Hz` 幽灵降调，`16 kHz` 采样会把 `45 kHz` 蝙蝠超声折成 `3,000 Hz` 假人声擦音。

![图82 80 ms 因果流式 ECoG 脑机起音延迟对比及 8 kHz 高频鸟鸣奈奎斯特混叠折叠](../figures/fig82_ch18_neuro_bio_domain_shift.png)

**三步读图 82**：

1. 看左图 `(a)`（串联 §20.2 与 `E20-05`）：对比离线整句（`3,630 ms`）、`500 ms` 滑窗（`630 ms`）、`Littlejohn 2025` `80 ms` ECoG 算例（`210 ms`，降 `17.3×`）与最右侧紫色柱 **`Wairagkar 2025` `10 ms` 微电极瞬时合成**，直观看见流式脑机语音跨越 `1,000 ms` 自然对话红线并逼近零感知延迟的跃迁。
2. 看右图 `(b)`（对应 `E20-08`）：以 `4 kHz` 红虚线为镜面，上方青绿实线是 `32 kHz` 真值鸟鸣（`4.2～6.2 kHz`），下方锈红点划线则是 `8 kHz` 未滤混叠倒影（`1.8～3.8 kHz`）。
3. 结合底部蓝框：`BirdNET` / `Perch 2.0`（`32 kHz` 配 PCEN 压制野外风噪）与面向宽带海豚声学的 `DolphinGemma` 均从前端规避了窄带折叠与高频糊化。

<a name="sec-20-3-2"></a>

### 20.3.2 宽带生物声学前沿：Perch 2.0“麻鳽教训”、DolphinGemma 与生态 SSL 三支柱

野外生物声学在 2024～2026 年完成了从单物种分类器到跨类群基础模型的跃升：

- **Google `Perch 2.0`“麻鳽教训”与水下迁移**：`Perch 2.0`（`2508.04665`）在 **`14,597` 个陆生动物与鸟类物种**上联合细粒度监督、自蒸馏与原型学习预训练；后续研究（`2512.03219`）证实，尽管训练期几乎不含海洋哺乳动物，其嵌入仅配少量水下标注做线性探针就在多数水下任务上优于对照。实验 `E20-09` 用 `16` 维线性投影模拟该几何效应：设投影矩阵奇异值为 $\{\sigma_1,\dots,\sigma_D\}$，有效秩 $r_{\mathrm{eff}} = (\sum_j \sigma_j^2)^2 / \sum_j \sigma_j^4$ 在细粒度满秩谱下为 **`16.00`**，而在仅保留两维的粗粒度谱（两维为 `1`、其余十四维为 `0.08`）下塌缩至 **`2.18259`**（注意若误代输出协方差谱 $\sigma_j^2$ 只得 `2.00115`），导致未见海洋类群 `5-shot` 准确率从 **`98.67%`**（`148/150`）跌至 **`55.33%`**（`83/150`，差值 `43.33 pp`）。
- **Google `DolphinGemma`（2025）**：由 Google、佐治亚理工与 Wild Dolphin Project 联合推出的约 **`400M` 参数**轻量级开源海豚声学基础模型，借助 **SoundStream** 将宽带水下发声编码为离散音频单元，面向大西洋斑点海豚的签名哨声与突发脉冲序列进行序列建模与模式生成，并部署于 Google **Pixel** 手机驱动的 **CHAT** 水下系统，定位为海洋生物声学研究辅助模型（用于模式发现与受控声学信号生成，并非“海豚自然语言互译”）。
- **生态自监督与鸟声基准三支柱（`animal2vec`、`BirdMAE`、`AVEX`）**：**`animal2vec`**（`2406.01253`）直接对稀疏、强噪原始动物波形做自监督 Transformer 建模并开源 `MeerKAT` 陆生哺乳动物大型参考语料；**`BirdMAE`**（`2504.12880`）针对 **`BirdSet`**（`2403.10380`，逾 `52 万` 段焦距训练录音与 `8` 个野外远场声景测试集，涵盖远场 $1/r^2$ 衰减、风雨低噪与 `> 90%` 负帧漂移）定制域内 MAE 与原型探针，在多标签鸟声基准刷新表现；地球物种计划则通过 **`AVEX`**（`2508.11845`）在 `26` 项跨类群基准上系统厘清动物编码器缩放规律，并连同 **`NatureLM-audio`**（`2411.07186`）与 **`BEANS-Next`**（`2610.10663`，`45` 项任务、`37,718` 条样本）把动物声学推进至开放音频—语言问答时代。

<a name="sec-20-3-3"></a>

### 20.3.3 核心式 4：滚动轴承外圈故障频率 BPFO（接触角 $\alpha_c$）与希尔伯特包络解调

> **跨学科物理第一课：轴承 BPFO 的“AM 调幅收音机”类比与 $\mathrm{pAUC}_{0.1}$**
>
> 滚动轴承保持架公转频率约为主轴转频的一半，每颗滚珠滚过外圈剥落坑时，就像小锤敲响一只 `3.4 kHz` 金属钟，每秒敲击 `107.3` 下——高频共振是载波，周期敲击起伏是低频包络。直接对原始波形做低频 FFT 易被轴频与底噪淹没，必须先经高频带通滤出“钟声”，再用希尔伯特变换剥离包络，最后对去均值包络做 FFT 揪出故障谱线。工业监控则采用假阳性率 $\mathrm{FPR}\in[0,0.1]$ 内的标准化面积 $\mathrm{pAUC}_{0.1}$，因为误报超 `10%` 会让车间工人直接关闭报警。

由纯滚动运动学（静止外圈与旋转内圈线速度均值决定保持架公转频率，再乘滚珠数 $N_b$），滚动轴承外圈故障通过频率（Ball Pass Frequency Outer-race, **BPFO**）记为（轴承接触角统一记为 $\alpha_c$，避免与声道极点角/相位角 $\phi$ 冲突）：

$$\mathrm{BPFO} = \frac{N_b}{2}\,f_{\mathrm{shaft}}\left(1 - \frac{d_b}{D_p}\cos\alpha_c\right) \tag{20-12}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $N_b$ | 输入 | 轴承内滚动体（滚珠）总数 | 无量纲正整数（常见工业深沟球轴承取 `9`） |
| $f_{\mathrm{shaft}}$ | 输入 | 转轴机械旋转频率（转速 $\mathrm{RPM} / 60$） | 单位 `Hz`（`1,800 RPM` 对应 `30.0 Hz`） |
| $d_b,\ D_p$ | 输入 | 单颗滚珠直径与轴承节圆直径（滚珠中心圆直径） | 单位 `mm`，须满足 $0 < d_b < D_p$ |
| $\alpha_c$ | 输入 | 轴承滚珠与滚道的额定接触角（区别于相位角 $\phi$） | 单位度或弧度（深沟球轴承 $\alpha_c = 0^\circ$） |
| $\mathrm{BPFO}$ | 目标 | 滚珠每秒碾过外圈单点剥落缺陷的冲击频率 | 单位 `Hz`，受轻载打滑影响常有 `1%～3%` 实测偏移 |

对带通信号 $x_{\mathrm{bp}}[n]$ 构造希尔伯特解析信号 $z_a[n] = x_{\mathrm{bp}}[n] + \mathrm{j}\mathcal{H}\{x_{\mathrm{bp}}\}[n]$，取去均值包络 $e[n] = |z_a[n]| - \bar{e}$ 后做 FFT 提取 `1× / 2× BPFO` 信噪比，并配合时域**超额峰度** $\kappa_{\mathrm{ex}} = \frac{1}{N}\sum_{n}((x[n]-\bar{x})/\sigma_x)^4 - 3 = \kappa_{\mathrm{raw}} - 3$ 捕捉早期微冲击脉冲。

> **30 秒代入验算与 CWRU SKF 6205 实测呼应**：
>
> 1. **教学标准参数（`E20-10`）**：取 $N_b=9, f_{\mathrm{shaft}}=30.0\ \mathrm{Hz}\ (1{,}800\ \mathrm{RPM}), d_b=8.2\ \mathrm{mm}, D_p=40.0\ \mathrm{mm}, \alpha_c=0^\circ$，得 $\mathrm{BPFO} = 4.5\times 30.0\times(1 - 0.205) = \mathbf{107.325\ \mathrm{Hz}}$。经 `2～6.5 kHz` 希尔伯特包络解调，故障态在 **`107.422 Hz`** 精准命中，1 倍频信噪比从健康态 `6.52 dB` 飙升至 **`38.60 dB`**（2 倍频 `33.74 dB`），波形超额峰度 $\kappa_{\mathrm{ex}}$ 从 `-0.490` 抬升至 `+1.135`。
> 2. **真实工业实测（CWRU SKF 6205-2RS JEM 驱动端，0 HP / `1,796 RPM`）**：本仓已直接收录凯斯西储大学真实 `48 kHz` 驱动端振动数据（经线性相位抗混叠重采样至 `16 kHz` WAV，元数据见 `scene_sources.json`）。健康基线 **`97.mat`**（`ind_machine_healthy_real.wav`）呈近高斯平稳振动，原始峰度 $\kappa_{\mathrm{raw}} = \mathbf{2.79}$（超额峰度 $\kappa_{\mathrm{ex}} = -0.21$）、传感器原始 RMS 仅 `0.07269 g`；而 `0.007 in` 外圈故障 **`135.mat`**（`ind_machine_fault_real.wav`）的原始 RMS 放大 `17.31×` 至 `1.25792 g`，原始峰度飙升至 $\kappa_{\mathrm{raw}} = \mathbf{6.73}$（超额峰度 $\kappa_{\mathrm{ex}} = +3.73$），希尔伯特包络谱主峰 **`107.75 Hz`（约 `107.8 Hz`）** 严丝合缝命中 SKF 6205 在 `1,796 RPM` 下的理论值 **`BPFO = 107.3 Hz`**！

<details data-pdf-mode="open-compact"><summary>推导证明：纯滚动保持架公转运动学与单边解析滤波去直流机理</summary>

1. **纯滚动运动学**：外圈固定线速度 $v_{\mathrm{out}} = 0$，内圈滚道半径 $R_{\mathrm{in}} = (D_p - d_b\cos\alpha_c)/2$，接触点线速度 $v_{\mathrm{in}} = \pi f_{\mathrm{shaft}}(D_p - d_b\cos\alpha_c)$。无打滑条件下滚珠中心保持架线速度为内外接触点均值 $v_{\mathrm{cage}} = v_{\mathrm{in}}/2$，除以保持架周长 $\pi D_p$ 得公转频率 $f_{\mathrm{cage}} = \frac{f_{\mathrm{shaft}}}{2}(1 - \frac{d_b}{D_p}\cos\alpha_c)$，乘滚珠总数 $N_b$ 便可推出式 `(20-12)`。
2. **希尔伯特包络与去直流**：在频域保留正频率共振带 `[2.0, 6.5] kHz` 并加倍赋权、置零负频率，逆 FFT 直接得到解析信号 $z_a[n]$；对模值 $|z_a[n]|$ 减去均值 $\bar{e}$ 可避免 `0 Hz` 强直流分量经 Hann 窗旁瓣泄漏并淹没低频故障谱线。

</details>

> **失效边界**：当轴承处于极轻载打滑或主轴非平稳变速工况时，滚珠通过周期会出现 `1%～3%` 漂移并令定频包络峰展宽模糊，此时须改用角域重采样（阶次跟踪）或结合无监督深度学习表征检测。

![图 20-SVG3 滚动轴承外圈故障 BPFO 剖面与希尔伯特包络解调链](../figures/svg/svg_ch20_bearing_bpfo_envelope.svg)

**三问读懂图 20-SVG3（左右两栏对照）**：

- **① 左栏 `(a)` 的轴承外圈缺陷剖面与下方 CWRU 实测峰度卡片说明了什么？** SKF 6205 驱动端轴承含 $N_b = 9$ 颗滚珠，内圈旋转带动滚珠周期碾过 6 点钟外圈点蚀剥落坑并激发出 `2–6.5 kHz` 高频冲击（`1,796 rpm` 下理论 $\mathrm{BPFO} = 107.3\ \mathrm{Hz}$）；下方实测卡片直观对比 CWRU `97.mat`（健康平稳基线，原始峰度 `Kurt = 2.79`）与 `135.mat`（外圈故障强冲击，`Kurt = 6.73`，跃升 `2.41×`）。
- **② 右栏 `(b)` 的三阶包络解调链为什么要走“高频带通 → 希尔伯特包络 → 包络谱 FFT”，而不是直接对原信号做低频 FFT？** 原始频谱中 `107.3 Hz` 故障能量调制在 `2–6.5 kHz` 金属壳体共振载波上，低频段被轴频谐波与底噪掩盖；步骤 ① 先用高频带通隔离 `3.4 kHz`“钟声”冲击串（周期 $T \approx 9.28\ \mathrm{ms}$），步骤 ② 再借希尔伯特解析模值 $|z(t)|$ 剥离高频载波、留存纯周期冲击包络。
- **③ 右栏 `(b)` 步骤 ③ 包络谱给出了怎样的诊断证据？可控合成对照在哪里？** 在 `0–360 Hz` 包络谱中，红线 `135.mat` 在 **`107.8 Hz`** 精准命中理论 `BPFO = 107.3 Hz`（仅差 `0.5 Hz`）并清晰现出 `2× (215.6 Hz)` 与 `3× (323.4 Hz)` 谐波，而绿虚线 `97.mat` 贴近平坦底噪；若需可控调节损伤程度并验证纯 NumPy 算法核，可转至文末合成对照实验 [`E20-10`](#e20-10)。

<a name="sec-20-3-4"></a>

### 20.3.4 DCASE Task 2 工况域偏移膨胀分解、双中心适配与双麦噪声感知

工业产线极难在停机前攒齐故障样本，**DCASE Task 2** 因此将任务界定为仅用正常录音训练的**无监督异常声检测（UASD）**。现代系统通常借 `PANNs / Audio-MAE / BEATs / EAT` 提取帧聚合嵌入 $\mathbf{z} \in \mathbb{R}^{D}$，再在其上构建正则化马氏距离或 PCA 自编码器重构误差：

$$d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}) = (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})^\top \bigl(\boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon \mathbf{I}\bigr)^{-1} (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}}), \qquad e_{\mathrm{AE}}(\mathbf{z}) = \big\|(\mathbf{I} - \mathbf{V}_r\mathbf{V}_r^\top)(\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})\big\|_2^2 \tag{20-13}$$

其中 $\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}$ 为源域正常嵌入的均值与协方差矩阵，$\varepsilon > 0$ 为协方差正则项，$\mathbf{V}_r\in\mathbb{R}^{D\times r}$ 为源域主成分正交基矩阵。令 $\tilde{\boldsymbol{\Sigma}}_{\mathrm{src}} = \boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon \mathbf{I}$。当换负载或变速使目标域正常嵌入平移 $\boldsymbol{\delta}_{\mathrm{dom}}$ 时，可记目标正常样本为 $\mathbf{z}_{\mathrm{tgt}} = \boldsymbol{\mu}_{\mathrm{src}} + \boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta}$ 且 $\mathbb{E}[\boldsymbol{\eta}] = \mathbf{0}$，代入式 `(20-13)` 展开期望即可定位膨胀根源：

$$\begin{aligned}
\mathbb{E}\!\left[d_M^2(\mathbf{z}_{\mathrm{tgt}};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}})\right]
&= \mathbb{E}\!\left[(\boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta})^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1} (\boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta})\right] \\
&= \underbrace{\mathbb{E}\!\left[\boldsymbol{\eta}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\boldsymbol{\eta}\right]}_{d_{\mathrm{base}}^2} + 2\,\boldsymbol{\delta}_{\mathrm{dom}}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\underbrace{\mathbb{E}[\boldsymbol{\eta}]}_{\mathbf{0}} + \underbrace{\boldsymbol{\delta}_{\mathrm{dom}}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\boldsymbol{\delta}_{\mathrm{dom}}}_{\Delta_{\mathrm{shift}}}
\end{aligned} \tag{20-14}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{z},\ \mathbf{z}_{\mathrm{tgt}}$ | 输入 | 音频编码器提取的机器帧聚合嵌入与目标工况正常嵌入 | $\mathbb{R}^D$（`E20-11` 取 $D=12$） |
| $\boldsymbol{\mu}_{\mathrm{src}},\ \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}$ | 状态 | 源域正常嵌入均值与正则化协方差 $\boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon\mathbf{I}$ | $\varepsilon > 0$ 防逆协方差奇异 |
| $\mathbf{V}_r,\ e_{\mathrm{AE}}$ | 状态/目标 | 源域 $r$ 维主成分正交基与 PCA 自编码器重构误差分 | $e_{\mathrm{AE}} \ge 0$，越大越异常 |
| $\boldsymbol{\delta}_{\mathrm{dom}},\ \Delta_{\mathrm{shift}}$ | 状态/目标 | 负载/转速工况平移向量及其引发的马氏距离均值膨胀项 | 二次型 $\sum_j (\mathbf{u}_j^\top\boldsymbol{\delta}_{\mathrm{dom}})^2/(\lambda_j+\varepsilon)$ |
| $\hat{\boldsymbol{\mu}}_{\mathrm{tgt}},\ d_{\mathrm{adapt}}^2$ | 调控/目标 | 少样本目标工况正常均值与源/目标双中心最小马氏距离 | `E20-11` 仅用 `16` 条正常样本估计 $\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}$ |

由式 `(20-14)` 可见，二次型 $\Delta_{\mathrm{shift}}$ 按逆方差 $1/(\lambda_j + \varepsilon)$ 放大低方差静默轴上的任何工况平移：`E20-11` 中理论膨胀高达 **`62.58`**（实测 `60.17`），令未适配 $\mathrm{pAUC}_{0.1}$ 从 `1.0000` 骤跌至 **`0.6957`**。面对 **DCASE 2024–2025 First-Shot** 赛道，利用少量目标域正常样本估计目标中心 $\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}$ 并取双中心最小马氏距离即可消除平移偏置：

$$d_{\mathrm{adapt}}^2(\mathbf{z}) = \min\!\Bigl(d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}),\;\; d_M^2(\mathbf{z};\,\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}, \boldsymbol{\Sigma}_{\mathrm{src}})\Bigr) \tag{20-15}$$

式中 $\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}$ 为目标工况少样本正常嵌入均值（共享源域协方差 $\boldsymbol{\Sigma}_{\mathrm{src}}$）。`E20-11` 仅用 `16` 条目标正常样本便将马氏 $\mathrm{pAUC}_{0.1}$ 拉回 **`0.9997`**（PCA-AE AUC 回升至 `1.0000`）。进一步地，**DCASE 2026 噪声感知赛道**（`2606.01578`）引入近场目标麦与远场参考麦双通道录音，噪声感知骨干 **`NA-BEATs`** 在双通道基准上取得 **`70.24%`** 调和均值；`E20-11` 的双麦噪声参考抵消也将强车间突噪下崩溃的单麦 $\mathrm{pAUC}_{0.1}$（`0.5432`）拉升至 **`0.9937`**（落地时须警惕机器异常声串入远场参考麦导致的信号对消）。

![图82b DCASE 2025 轴承工况域偏移与 16 样本双中心适配及 DCASE 2026 双麦空间抵消 pAUC 对比](../figures/fig82b_ch18_industrial_dcase_shift.png)

**三步读图 82b**（均以虚线 `随机 0.50` 为底线，对应 `E20-11`）：

1. 左图 `(a)` 刻画工况域偏移：源域正常 `1.0000` 在未适配混合工况下净跌 `0.3043` 至 `0.6957`，加入 `16` 条目标域正常样本建双中心后回升至 **`0.9997`**。
2. 右图 `(b)` 刻画车间强噪声突袭：单麦 $\mathrm{pAUC}_{0.1}$ 崩至近随机的 `0.5432`，双麦参考抵消净救 `+0.4505` 至 **`0.9937`**。
3. 工程口诀：少样本双中心适配对付“机器自身变工况”，远场双麦参考抵消对付“车间环境突降强噪”。

> **即学即听 20-B `[真实实测 + 真实母源衍生对照]`：野生夜莺、CWRU SKF 6205 轴承实测与 Groups D/E 衍生音频（试听前请调低音量）**
>
> 注：工业振动文献通常报告原始峰度 $\kappa_{\mathrm{raw}}$（高斯白噪为 `3.0`），而本章纯 NumPy 算法核与音频清单统一报告超额峰度 $\kappa_{\mathrm{ex}} = \kappa_{\mathrm{raw}} - 3$（高斯白噪为 `0`）；下表在真实实测与衍生对照行间给出对应换算，便于跨表直读。
>
> | 试听音频（`16 kHz`） | 来源性质与口径 | 核心量化特征与听觉观察要点 |
> |---|---|---|
> | [`bio_birdsong_real.wav`](../assets/audio/real_voice/downloaded/bio_birdsong_real.wav) | 真实野生夜莺（CC0，44.1→16 kHz） | 频谱质心 `4,235.0 Hz`，`4–8 kHz` 能量占 **`62.66%`**，$\kappa_{\mathrm{raw}} = 8.99$（$\kappa_{\mathrm{ex}} = +5.99$），验证高频窄带能量分布 |
> | [`ind_machine_healthy_real.wav`](../assets/audio/real_voice/downloaded/ind_machine_healthy_real.wav) | **真实 CWRU `97.mat`**（SKF 6205 健康） | 0 HP / `1,796 RPM` 平稳振动：原始峰度 $\kappa_{\mathrm{raw}} = \mathbf{2.79}$（$\kappa_{\mathrm{ex}} = -0.21$），原始 RMS `0.07269 g` |
> | [`ind_machine_fault_real.wav`](../assets/audio/real_voice/downloaded/ind_machine_fault_real.wav) | **真实 CWRU `135.mat`**（外圈故障） | `0.007 in` 外圈剥落：原始峰度 $\kappa_{\mathrm{raw}} = \mathbf{6.73}$（$\kappa_{\mathrm{ex}} = +3.73$），包络主峰 **`107.8 Hz`** 命中理论 `BPFO = 107.3 Hz` |
> | [`ch19_birdsong_fm_chirp.wav`](../codes/chapters/ch19/audio/ch19_birdsong_fm_chirp.wav) / [`ch19_birdsong_aliased_8k.wav`](../codes/chapters/ch19/audio/ch19_birdsong_aliased_8k.wav) | 真实夜莺 `bio_birdsong_real.wav` 衍生（共享增益 `1.0000`） | 原声 `4 kHz+` 能量 **`90.01%`**（RMS `-18.27 dBFS`）；无抗混叠 `8 kHz` 降采后 `4 kHz+` 归 **`0.0%`**（RMS `-18.32 dBFS`），高频鸟鸣倒折为低频幽灵音 |
> | [`ch19_bearing_healthy.wav`](../codes/chapters/ch19/audio/ch19_bearing_healthy.wav) / [`ch19_bearing_fault_bpfo.wav`](../codes/chapters/ch19/audio/ch19_bearing_fault_bpfo.wav) | 真实 CWRU `97.mat` / `135.mat` 衍生（共享增益 `1.0366`） | 健康态 BPFO 1× SNR `8.03 dB`、$\kappa_{\mathrm{ex}} = -0.20$（RMS `-15.14 dBFS`）；故障态源自真实 CWRU 外圈剥落振动，自带 `107.3 Hz` 金属周期冲击特征，SNR 跃升至 **`51.97 dB`**、$\kappa_{\mathrm{ex}} = +3.70$（RMS `-15.26 dBFS`） |

<a name="sec-20-3-5"></a>

### 20.3.5 生物声学与工业异常检测 5 项里程碑支柱及失效边界

以下 5 行梳理生态与工业声学的核心支柱（`PANNs / BirdNET / BioLingual / EAT` 等全谱及许可细目 `L25` 见 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与 [生态与合规总库](../site/ecosystem.html)）：

| 里程碑支柱 | 出处与年份 | 核心架构与训练范式 | 领域突破与工程选型启示 |
|---|---|---|---|
| **Google `Perch 2.0` & `DolphinGemma`** | `2508.04665` / `2512.03219` / Google–WDP 2025 | `14,597` 物种细粒度监督＋自蒸馏原型学习；约 `400M` Gemma 配 SoundStream 建模海豚哨声与脉冲序列单元 | 陆生特征少样本迁移水下任务（“麻鳽教训”）；`DolphinGemma` 在 Pixel + CHAT 上辅助大西洋斑点海豚声学序列研究（非自然语言互译） |
| **`animal2vec`、`BirdMAE` & `AVEX`** | `2406.01253` / `2504.12880` / `2508.11845` | 稀疏波形 SSL（配 `MeerKAT`）、`BirdSet`（`52 万` 段）鸟声 MAE＋原型探针、26 基准跨类群编码框架 | 系统超越通用 AudioSet 预训练，解决远场声景低信噪比、多物种重叠与稀有事件漏检 |
| **`NatureLM-audio` & `BEANS-Next`** | `2411.07186` (2024) / `2610.10663` (2026) | 微调 BEATs + Llama-3.1-8B 开放问答；`BEANS-Next` 覆盖 `45` 任务、`37,718` 样本 | 打开未见物种音频—语言零样本问答（`BEANS-Zero`）；许可 `L25`：代码 MIT，权重 CC-BY-NC-SA-4.0 + Llama-3.1 |
| **DCASE 2024–2026 Task 2 & `NA-BEATs`** | `2406.07250` / `2506.10097` / `2606.01578` | First-Shot 跨域双中心适配 $\to$ 2026 近远场双通道噪声感知 UASD；**`NA-BEATs`** 双通道融合 | 淘汰逐机调参，噪声感知 **`NA-BEATs`** 达成 **`70.24%`** 调和均值；工业落地须联合工况重校准与双麦抑噪 |
| **`FD-LLM` / `AeroGPT` & CWRU SKF 6205** | `2412.01218` / `2506.16225` / CWRU 实测 | 频域振动对齐＋故障诊断大模型；实测 SKF 6205（`97.mat` vs `135.mat`）高频包络验证 | 从标量异常分迈向自然语言根因推理；真实轴承 `107.8 Hz` 包络主峰与 $\kappa_{\mathrm{raw}}$ `2.79 → 6.73` 印证物理前端不可替代 |

> **本节失效边界**：未经抗混叠滤波降采到 `8 kHz` 会把超 `4 kHz` 鸟鸣折回低频；即便在 `16 kHz` 下，`80` 维语音梅尔于 `6 kHz` 的 `6.7×` 展宽仍会糊平精细谐波与轴承边带。工业无监督异常检测若仅用单源域拟合协方差而缺乏少样本目标适配或远场参考麦，换载、变速与邻机突噪会击穿 $\mathrm{pAUC}_{0.1}$。

---

<a name="sec-20-4"></a>

## 20.4 全章域偏移选型总表与 11 道零 GPU 练习（E20-01 ～ E20-11）

<a name="sec-20-4-1"></a>

### 20.4.1 三大跨学科域偏移选型与失效边界总表

| 域偏移轴 | 打破的语音假设 | 一句话可证伪失效边界 | 工程对策与技术路线 |
|---|---|---|---|
| **轴二：无障碍与临床** | 流利语速、`600 ms` 静音即停、硬件无偏 | `600 ms` VAD 截断 `> 70%` 口吃阻塞；`30 s` 窗切尾慢速构音障碍；设备混杂致 `> 0.85` 虚高 AUC | 句法—SED 自适应挂起 + 个性化适配；人/机/院三隔离 + 类内正交去混杂 |
| **轴三：神经与构音** | 空气声压输入、可整句缓冲 | 整句 ECoG 延迟 `> 3.5 s` 阻断对话；无平滑反演放大噪声逾 `2.8×`；无门控内心言语泄密 | **`10 ms` 微电极直出** / `80 ms` ECoG + **密码词门控**；SPARC 二阶平滑与 `4.5 Hz` Sylber 2.0 |
| **轴四：生物与工业** | 能量居 `80 Hz～8 kHz`、平稳单麦 | `80-Mel` 于 `6 kHz` 展宽 `6.7×`、`8 kHz` 折返鸟鸣；未适配工况偏移令 DCASE $\mathrm{pAUC}_{0.1} < 0.70$ | `>= 32 kHz` + `Perch 2.0 / DolphinGemma / BirdMAE`；希尔伯特包络 + 双中心适配与 `NA-BEATs` 双麦抑噪 |

<a name="sec-20-4-2"></a>

### 20.4.2 11 道零 GPU 练习（E20-01 ～ E20-11：5 道核心必做 + 6 道拓展进阶）

11 道练习由纯 NumPy 核 [`tonal_clinical_bio_toy.py`](../codes/chapters/ch19/core/tonal_clinical_bio_toy.py) 驱动，统一入口为 [`chapter19_experiments.py`](../codes/chapters/ch19/chapter19_experiments.py)；仓库根目录运行下述命令可在 `0.1 s` 内复现结果并核验 10 段确定性 WAV（8 段真实母源衍生 + 2 段干咳/哮鸣机理合成；2 段普通话四声联动于第 3 章 §3.3.4）：

```bash
.venv/bin/python -m codes.chapters.ch19.chapter19_experiments
.venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio --check
```

| 练习阶梯 | 核心必做（5 题） | 拓展进阶（6 题） | 核心训练目标 |
|---|---|---|---|
| **[T1 热身]** | [E20-02](#e20-02)、[E20-05](#e20-05) | — | 构音 VSA/FCR 与 30 s 截断、脑机 80 ms ECoG / 10 ms 微电极延迟 |
| **[T2 推导]** | [E20-01](#e20-01) | [E20-07](#e20-07)、[E20-08](#e20-08) | 口吃 `erfc` 截断概率、Sylber 2.0 码率、梅尔展宽与奈奎斯特折叠 |
| **[T3 实验 ★]** | [E20-10](#e20-10) | [E20-03](#e20-03)、[E20-04](#e20-04)、[E20-09](#e20-09) | 设备混杂去投影、呼吸探针、Perch 迁移、BPFO 包络谱与 CWRU 对照 |
| **[T4 系统 ★]** | [E20-06](#e20-06) | [E20-11](#e20-11) | SPARC 病态 Sylvester 平滑反演、DCASE 双中心适配与双麦抑噪 |

> **图例**：11 道题按 `E20-01` ～ `E20-11` 单调排列，`★` 仅标 `[T3 实验]` 与 `[T4 系统]` 挑战题；建议先做 5 道核心必做题，再按需选做 6 道拓展题。

<a id="e20-01"></a>

#### E20-01：`[T2 推导 · 纸笔手算与脚本复核]` 口吃静默阻塞默认 VAD 误截 vs. 自适应宽容挂起救援

**题目**：口吃 `200` 次句中阻塞服从 $\ln T_{\mathrm{block}} \sim \mathcal{N}(6.75, 0.45^2)$（`ms`，中位数约 `854 ms`）。用式 `(20-1)` 算 `600 ms` 与 `1,800 ms` 理论截断率；再按式 `(20-2)` 取 $T_{\mathrm{base}}=600\ \mathrm{ms}$、$\Delta T_{\max}=1{,}400\ \mathrm{ms}$、$\alpha_{\mathrm{sed}}=0.5$，且句中 $p_{\mathrm{cont}}\in[0.68,0.96]$、$s_{\mathrm{disf}}\in[0.55,0.95]$，对比截断率与流利句尾挂起时长（$p_{\mathrm{cont}}=0.05, s_{\mathrm{disf}}=0$）。

<details><summary>参考解答</summary>

1. **理论尾概率**：`600 ms` 处 $(\ln 600 - 6.75)/(0.45\sqrt{2}) \approx -0.5548$，理论截断概率 **`78.37%`**（`1,500 ms` 为 `10.5358%`）；放宽至 `1,800 ms` 时自变量为 `+1.1715`，截断概率降至 **`4.88%`**。
2. **脚本核验**：`200` 次仿真中，固定 `600 ms` 误截 `150` 次（**`75.0%`**），固定 `1,500 ms` 误截 `20` 次（`10.0%`）；自适应门限均值 `1,989.18 ms`，实测仅误截 `9` 次（**`4.5%`**），挽救 **`94.0%`** 过早打断；流利句尾仅 $600 + 1400\times 0.05 = \mathbf{670.0\ \mathrm{ms}}$。

</details>

<a id="e20-02"></a>

#### E20-02：`[T1 热身 · 纸笔手算与脚本复核]` 构音障碍元音空间面积塌缩、FCR 抬升与 30 秒截断审计

**题目**：健康成人三元音共振峰为 `/a/(730, 1090)`、`/i/(270, 2290)`、`/u/(300, 870)`（`Hz`）；中度构音障碍收拢为 `/a/(580, 1260)`、`/i/(380, 1790)`、`/u/(400, 1140)`。（1）按式 `(20-3)` 计算两者的 VSA、塌缩百分比与 FCR；（2）对比 `35` 词句子在 `140 WPM` 与 `48 WPM` 下的时长及落入 `30 s` 固定窗的截断比例。

<details><summary>参考解答</summary>

1. **VSA 与 FCR**：健康态 $\mathrm{VSA} = \mathbf{308{,}600.0\ \mathrm{Hz}^2}$、$\mathrm{FCR} = 2530/3020 \approx \mathbf{0.8377}$；构音障碍态 $\mathrm{VSA} = \mathbf{59{,}700.0\ \mathrm{Hz}^2}$、$\mathrm{FCR} = 3180/2370 \approx \mathbf{1.3418}$，面积塌缩 **`80.65%`**（三点全退化到 `(500, 1500)` 时精确得 `VSA = 0, FCR = 2.0`）。
2. **30 秒窗审计**：`140 WPM` 需 `15.0 s` 完整保留；`48 WPM` 需 **`43.75 s`**，硬切 `30 s` 直接丢弃 **`31.43%`** 的尾段内容。

</details>

<a id="e20-03"></a>

#### E20-03：`[T3 实验 · 零 GPU 仿真]` ★ 临床设备混杂模拟与正交去混杂

**题目**：在 `400` 训练与 `400` 测试样本的临床呼吸声学仿真中，真实病理效应为 `0.55`，训练集设备与阳性标签以 `0.90` 概率绑定（设备偏移 `3.2`）。分别在随机混杂集、设备均衡集与设备反转医院测试集上，按式 `(20-4)` 评估朴素岭分类器与式 `(20-5)` 类内正交投影后的 AUC 及设备泄漏 AUC。

<details><summary>参考解答</summary>

| 模型方案 | 随机混杂 AUC | 设备泄漏 AUC | 设备均衡 AUC | 反转医院 AUC |
|---|---:|---:|---:|---:|
| 朴素岭分类器 | **`0.8646`** | **`0.9850`** | `0.4786` | `0.1067` |
| 类内正交去混杂投影 | `0.5343` | `0.5763` | **`0.5879`** | **`0.5559`** |

朴素模型依赖硬件捷径在反转站点跌成反向分类器（`0.1067`）；式 `(20-5)` 消去类内设备方向后，均衡集与反转集均回到随机线以上。

</details>

<a id="e20-04"></a>

#### E20-04：`[T3 实验 · 零 GPU 探针]` ★ 干咳冲击与呼气哮鸣音窄带谐波声学特征探针

**题目**：在 `16 kHz` 确定性合成且经听觉安全校准（共享增益 `0.9171`，RMS 仅差 `4.22 dB`）的干咳与呼气哮鸣波形上，提取时域超额峰度 $\kappa_{\mathrm{ex}}$、波峰因数、谱平坦度与窄带峰中比（`dB`），定量刻画两类物理分界。

<details><summary>参考解答</summary>

| 呼吸声学类型 | 超额峰度 $\kappa_{\mathrm{ex}}$ | 波峰因数 | 谱平坦度 | 窄带峰中比（`dB`） |
|---|---:|---:|---:|---:|
| 合成干咳爆发 | **`33.247`** | **`13.298`** | **`0.4535`** | `18.066 dB` |
| 合成呼气哮鸣 | **`-0.452`** | `2.442` | `0.0001` | **`75.659 dB`** |

干咳为宽带瞬态冲击（高 $\kappa_{\mathrm{ex}}$、高波峰因数与较高谱平坦度）；哮鸣为约 `450 Hz` 持续窄带振荡（负 $\kappa_{\mathrm{ex}}$、极低谱平坦度与极高峰中比）。

</details>

<a id="e20-05"></a>

#### E20-05：`[T1 热身 · 纸笔手算与脚本复核]` 80 ms 因果流式 ECoG 脑机语音 vs. 整句缓存与 10 ms 微电极端到端延迟预算

**题目**：某皮层脑电（ECoG）系统的固定后段管线含编码器 `28 ms`、换能器 `22 ms`、声码器 `45 ms` 与播放缓冲 `35 ms`。按式 `(20-6)` 与 `(20-7)` 对比 `80 ms` 因果流式、`500 ms` 滑窗准流式与 `3,500 ms` 整句批处理的起音延迟、加速倍数、串行 $\mathrm{RTF}_{\mathrm{causal}}$ 及与助听器 `5 ms` 红线的比值，并与 2025 年 **`10 ms` 微电极 BCI（Wairagkar 2025）** 并表对照。

<details><summary>参考解答</summary>

固定后段总耗时 $28+22+45+35 = \mathbf{130.0\ \mathrm{ms}}$（`chapter19_experiments.py` 核验主口径为 `80 ms ECoG` vs `3,500 ms` 批处理），三代流式前沿对照如下：

| 脑机语音模式 | 增量 / 整句等待 | 端到端首音延迟 | 相对整句提速 | 相对助听器 `5 ms` 红线 |
|---|---:|---:|---:|---:|
| 整句批处理（`3.5 s`） | `3,500 ms` | **`3,630.0 ms`** | `1.00×` | `726.0×` |
| `500 ms` 滑窗准流式 | `500 ms` | `630.0 ms` | `5.76×` | `126.0×` |
| `80 ms` 因果流式 ECoG（脚本主口径） | `80 ms` | **`210.0 ms`** | **`17.29×`** | **`42.0×`** |
| **`10 ms` 微电极 BCI（Wairagkar 2025）** | `10 ms` 帧移 | **`10 ms` 级（端到端）** | `~363×`（跨管线量级折算） | **`2.0×`**（可还原语调与歌唱） |

注：`80 ms` 模式下串行 $\mathrm{RTF}_{\mathrm{causal}} = (28+22+45)/80 = \mathbf{1.1875} > 1$，需三级流水线并行重叠（最慢级 `45 ms < 80 ms` 即可稳态无积压）；末行 `~363×` 系按 `3,630 ms / 10 ms` 端到端延迟量级折算，因为 `Wairagkar (2025)` 为轻量化微电极因果直出管线，不含上三行的 `130 ms` ECoG 固定后段，二者属跨架构量级对照。

</details>

<a id="e20-06"></a>

#### E20-06：`[T4 系统 · 推导与零 GPU 实验]` ★ SPARC 病态声学—构音反演（AAI）与二阶差分运动学平滑解

**题目**：在 `1.0 s`、`50 Hz`（$T=50$ 帧）的四通道光滑构音轨迹（`2～4.5 Hz`）上，前向映射矩阵 $\mathbf{A}\in\mathbb{R}^{6\times 4}$ 的奇异值为 `(1.5, 0.9, 0.35, 0.06)`，观测叠加标准差 `0.08` 的高斯噪声。按式 `(20-8)`～`(20-10)` 分别求解无正则最小二乘解（$\lambda_{\mathrm{kin}}=0$）与二阶差分平滑解（$\lambda_{\mathrm{kin}}=0.35$），核对条件数 $\kappa(\mathbf{A})$、RMSE 降幅与 KKT 梯度残差范数。

<details><summary>参考解答</summary>

1. **条件数与噪声放大**：$\kappa(\mathbf{A}) = 1.5/0.06 = \mathbf{25.0}$。无正则直接求逆沿最小奇异方向把噪声放大 `16.7×`，RMSE 高达 **`0.7590`**。
2. **谱解耦与 KKT 校验**：推导 `(20-9) → (20-10)` 时对行方程整体转置拆为 `50` 个 `4×4` 对称正定系统；取 $\lambda_{\mathrm{kin}}=0.35$ 后 KKT 梯度范数低至 **`8.56e-12`**，反演 RMSE 降至 **`0.2640`**，误差缩减 **`2.88×`**。

</details>

<a id="e20-07"></a>

#### E20-07：`[T2 推导 · 纸笔手算与脚本复核]` SPARC（50 Hz）vs. Sylber 2.0（4.5 Hz）60 秒序列长度与信息率账本

**题目**：对比 `60 s` 连续口语在 `50 Hz` HuBERT（`9 bits/帧`）、`50 Hz` SPARC（`14` 通道标准版各 `8 bits`，扩展版 `17` 通道）、`12.5 Hz` Mimi（`8` 码本、`1.10 kbps`）与 `4.5 Hz` Sylber 2.0（`12 bits/单元`）下的 60 秒总步数、相对 `50 Hz` 压缩比与有效码率。

<details><summary>参考解答</summary>

| 语音表征方案 | 帧率 / 单元率 | 60 秒步数 | 相对 `50 Hz` 压缩比 | 估算有效码率 |
|---|---:|---:|---:|---:|
| `50 Hz` SSL（HuBERT） | `50.0 Hz` | `3,000` | `1.00×` | `450.0 bps` |
| `50 Hz` SPARC（14ch / 17ch） | `50.0 Hz` | `3,000` | `1.00×` | `5,600.0 bps`（17ch `6,800.0 bps`） |
| `12.5 Hz` Mimi（8 码本） | `12.5 Hz` | `750` | `4.00×` | `1,100.0 bps` |
| `4.5 Hz` Sylber 2.0 | `4.5 Hz` | **`270`** | **`11.11×`** | **`54.0 bps`** |

</details>

<a id="e20-08"></a>

#### E20-08：`[T2 推导 · 纸笔手算与脚本复核]` 高频鸟鸣/超声奈奎斯特折叠与 80 维梅尔带宽高频展宽定理

**题目**：（1）按式 `(20-11)` 计算 `80` 维 HTK 梅尔（`0～8 kHz`）在 `300 / 6,000 / 7,500 Hz` 处的局部带宽 $\Delta f(f)$、`6 kHz` 对 `300 Hz` 的展宽倍数，并对比 `256` 维 `32 kHz` 前端（`f_max = 16 kHz`）在 `6,000 Hz` 处的带宽；（2）求 `6.2 kHz` 鸟鸣在 `8 kHz` 采样、`45 kHz` 蝙蝠超声在 `16 kHz` 采样下的折叠频率。

<details><summary>参考解答</summary>

1. **梅尔展宽**：$m(8000) \approx 2840.02\ \mathrm{mel}$，$\Delta m = 2840.02/81 \approx 35.06\ \mathrm{mel}$。`300 Hz` 处 `31.11 Hz`，`6,000 Hz` 处 **`208.44 Hz`**，`7,500 Hz` 处 `255.11 Hz`，精确展宽 **`6.70×`**；改用 `256` 维 `32 kHz` 前端后缩窄至 **`82.70 Hz`**。
2. **奈奎斯特折叠**：$f_{\mathrm{alias}}(6200; 8000) = |6200 - 8000| = \mathbf{1{,}800.0\ \mathrm{Hz}}$，$f_{\mathrm{alias}}(45000; 16000) = |45000 - 48000| = \mathbf{3{,}000.0\ \mathrm{Hz}}$。

</details>

<a id="e20-09"></a>

#### E20-09：`[T3 实验 · 零 GPU 仿真]` ★ Perch 2.0“麻鳽教训”细粒度多物种原型嵌入跨类群迁移仿真

**题目**：在 `16` 维空间中用两组投影模拟迁移：细粒度 `48` 物种监督的奇异值全部相等且非零，粗粒度监督仅两个奇异值为 `1`、其余十四个为 `0.08`。对 `6` 个未见海洋类群各用 `5` 支持与 `25` 查询样本做原型分类，报告投影有效秩、准确率与迁移增益。

<details><summary>参考解答</summary>

细粒度投影有效秩 **`16.00`**，未见海洋 `5-shot` 准确率 **`98.67%`**（`148/150`）；粗粒度投影有效秩 **`2.18`**（精确 `2.18259`），准确率仅 **`55.33%`**（`83/150`），细粒度净增益 **`+43.33 pp`**。

</details>

<a id="e20-10"></a>

#### E20-10：`[T3 实验 · 推导与零 GPU 实验]` ★ 滚动轴承外圈故障频率（BPFO）解析计算与希尔伯特包络谱检出

**题目**：某工业滚动轴承含 $N_b=9$ 颗滚珠，转轴频率 $f_{\mathrm{shaft}}=30.0\ \mathrm{Hz}$，滚珠直径 $d_b=8.2\ \mathrm{mm}$，节圆直径 $D_p=40.0\ \mathrm{mm}$，接触角 $\alpha_c=0^\circ$。按式 `(20-12)` 计算解析 $\mathrm{BPFO}$，在 `16 kHz` 合成健康与故障（损伤度 `0.72`）波形上执行 `2～6.5 kHz` 希尔伯特包络解调，对比峰值频率、`1× / 2× BPFO` 信噪比与超额峰度 $\kappa_{\mathrm{ex}}$，并与真实 CWRU SKF 6205 实测结果对照。

<details><summary>参考解答</summary>

1. **解析计算**：$\mathrm{BPFO} = \frac{9}{2}\times 30.0\times(1 - \frac{8.2}{40.0}\cos 0^\circ) = 135.0\times 0.795 = \mathbf{107.325\ \mathrm{Hz}}$。
2. **合成脚本核验**：健康态 1× SNR 为 `6.52 dB`、$\kappa_{\mathrm{ex}} = \mathbf{-0.490}$；故障态检出峰值 **`107.422 Hz`**（误差 `< 0.1 Hz`），1× SNR 跃升至 **`38.60 dB`**，2× 谐波 **`33.74 dB`**，$\kappa_{\mathrm{ex}} = \mathbf{+1.135}$。
3. **真实 CWRU 呼应**：真实 SKF 6205（`1,796 RPM`）中，健康 `97.mat` 原始峰度 $\kappa_{\mathrm{raw}} = 2.79$（$\kappa_{\mathrm{ex}}=-0.21$），外圈故障 `135.mat` 升至 $\kappa_{\mathrm{raw}} = 6.73$（$\kappa_{\mathrm{ex}}=+3.73$）且包络主峰 `107.8 Hz` 精准命中理论 `107.3 Hz`。

</details>

<a id="e20-11"></a>

#### E20-11：`[T4 系统 · 零 GPU 仿真]` ★ DCASE Task 2 域偏移异常检测与双麦噪声抵消

**题目**：在 `12` 维各向异性工业声学嵌入中，源域与目标域正常样本间存在工况偏移（范数 `3.4`），故障偏移位于低方差正交子空间（范数 `1.65`）。（1）按式 `(20-13)`～`(20-15)` 对比源域、未适配混合工况与 `16` 样本双中心适配后的马氏 $\mathrm{pAUC}_{0.1}$ 及 PCA-AE AUC，并核对理论与实测均值膨胀量；（2）对比 DCASE 2026 车间强噪声下的单麦与双麦参考抵消 $\mathrm{pAUC}_{0.1}$。

<details><summary>参考解答</summary>

1. **工况偏移与双中心适配**：源域马氏 $\mathrm{AUC} = 1.0000$、$\mathrm{pAUC}_{0.1} = \mathbf{1.0000}$；未适配混合工况下理论膨胀 **`62.58`**（实测 `60.17`），马氏 $\mathrm{pAUC}_{0.1}$ 跌至 **`0.6957`**（PCA-AE AUC `0.7175`）；经 `16` 样本双中心适配后回升至 **`0.9997`**（PCA-AE AUC **`1.0000`**）。
2. **DCASE 2026 双麦抵消**：强车间噪声下单麦 $\mathrm{pAUC}_{0.1}$ 跌至 **`0.5432`**，引入远场参考通道抵消环境噪声子空间后跃升至 **`0.9937`**。

</details>

---

## 延伸阅读与核心文献

1. **无障碍语音与临床健康声学**：Project Euphonia (`arXiv:2409.09190`); UIUC Speech Accessibility Project (`arXiv:2507.22047`); Unified Stuttering SED-LLM (`arXiv:2505.22005`) & SEP-28k (`arXiv:2102.12394`); Audio-MAE (`arXiv:2207.06405`); Google HeAR (`arXiv:2403.02522`); OPERA (`arXiv:2406.16148`); RespLLM (`arXiv:2410.05361`); Cardiopulmonary Foundation Probes (`arXiv:2504.18004`, `2505.20745`); Bridge2AI-Voice & MARVEL (`arXiv:2508.20717`); Coppock et al. (2024), *Nature Machine Intelligence*, 6, 229–242.
2. **神经脑机语音、内心言语与构音运动学编码**：Willett et al. (2023), *Nature*, 620, 1031–1036 (`doi:10.1038/s41586-023-06377-x`); Metzger et al. (2023), *Nature*, 620, 1037–1046 (`doi:10.1038/s41586-023-06443-4`); Card et al. (2024), *NEJM*, 391(7), 609–618; Littlejohn et al. (2025), *Nature Neuroscience*, 28, 902–912; **Wairagkar et al. (2025)**, *An instantaneous voice-synthesis neuroprosthesis*, *Nature*, 644, 145–152 (`doi:10.1038/s41586-025-09127-3`); **Kunz et al. (2025)**, *Inner speech in motor cortex and implications for speech neuroprostheses*, *Cell* (`doi:10.1016/j.cell.2025.06.015`); Non-invasive MEG/EEG Decoding (`arXiv:2412.17829`, `2502.17480`, `2608.18114`); Brain-to-Speech Mechanistic Probes (`arXiv:2602.01247`, `2609.31992`); Whispered-Speech EEG (`arXiv:2612.21590`); sEMG Silent Speech (`arXiv:2510.23969`, `2602.06460`, `2603.11877`); SPARC (`arXiv:2406.12998`, *IEEE JSTSP* 2024) & Sylber / 2.0 (`arXiv:2410.07168`, `2601.22306`).
3. **生物声学与生态基础模型**：BirdNET (*Ecological Informatics*, 2021) & BirdSet (`arXiv:2403.10380`); BEANS / AVES / BEANS-Next (`arXiv:2210.12300`, `2210.14493`, `2610.10663`); BioLingual & NatureLM-audio (`arXiv:2308.04978`, `2411.07186`); **animal2vec & MeerKAT** (`arXiv:2406.01253`); **Bird-MAE** (`arXiv:2504.12880`); **AVEX** (`arXiv:2508.11845`); **Google Perch 2.0** (`arXiv:2508.04665`, `2512.03219`); **Google DolphinGemma** (Google / Georgia Tech / Wild Dolphin Project, 2025).
4. **工业异常声检测与真实轴承基准**：PANNs (`arXiv:1912.10211`); BEATs (`arXiv:2212.09058`) & EAT (`arXiv:2401.03497`); **DCASE Task 2 (2024–2026)** First-Shot & Noise-Aware UASD (`arXiv:2406.07250`, `2506.10097`, `2606.01578`, 含 `NA-BEATs` 噪声感知双通道基线); FD-LLM (`arXiv:2412.01218`) & AeroGPT (`arXiv:2506.16225`); Case Western Reserve University (CWRU) Bearing Data Center (SKF 6205-2RS JEM `97.mat` & `135.mat`).
