# 第 20 章 · 扩展专题 Ⅳ（跨学科选修）：无障碍临床病理、神经脑机语音与生物工业声学

🌐 **简体中文** ｜ [English](../chapters_en/20_clinical-neuro-and-scientific-acoustics.md)

> **卷二定位与阅读建议**：本章属于**本书《卷二 · 跨学科选修专题》独立进阶章节（不影响卷一主干顺读，按研究/业务方向选修）**，预计精读耗时 **35～50 分钟**（资料截止：`2026-12-25`）。
>
> - **通用机制已同步收拢至卷一**：本章原先沉淀的两项通用工程机制——**口吃静默阻塞自适应挂起**与**设备混杂正交去偏审计**——已同步收拢至卷一[第 9 章](09_full-duplex-dialogue.md)全双工端点决策与[第 15 章](15_evaluation-benchmarks-selection.md)评测基准与安全防线；多语声调与语码转换（轴一）已前置[第 3 章 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4)与[第 4 章 §4.2.5](04_asr-translation-speaker.md#sec-4-2-5)。本章侧重跨学科物理直觉、极简手算核验与科研入门地图，三节（§20.1 无障碍/临床、§20.2 脑机/构音、§20.3 生物/工业）彼此独立，可按兴趣跳读。
> - **生态与商业分流**：三领域完整里程碑支柱表、商业医疗转写 API（如 ElevenLabs Scribe v3 Live Medical）及开源四层许可清册已统一迁入[生态与合规总库](../site/ecosystem.html#tab-repos)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)。
> - **代码与试听联动**：纯 NumPy 核与试听音频沿用历史编号 `ch19`（入口 [`chapter19_experiments.py`](../codes/chapters/ch19/chapter19_experiments.py)、音频 [`generate_ch19_audio.py`](../codes/chapters/ch19/examples/generate_ch19_audio.py)）；正文题号与统一 CLI 使用 `E20-01`～`E20-11`，联动 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html) 与 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html)。

当一套在标准录音棚里几乎满分的语音大模型走入真实世界、面对截然不同的发声主体时，常会接连失效：口吃用户在句中紧绷停顿 1 秒，默认静音门限立刻抢话打断；重度构音障碍患者说一句 40 秒的长话，固定 30 秒编码窗直接拦腰切尾；把 `16 kHz / 80-Mel` 语音前端拿去听野外鸣禽或旋转轴承，高频鸟鸣折成低频假音、轴承故障边带糊成一团。本章作为《卷二》收官之篇，梳理打破“流利健康成人空气可听语音”假设的四条正交域偏移轴（聚焦轴二～轴四）：

| 域偏移轴 | 打破的经典语音假设 | 全书归属位置 | 核心物理与工程手段 |
|---|---|---|---|
| **轴一：多语声调与语码转换** | 非声调单语种、固定词表分词 | 已前置[第 3 章 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4) / [第 4 章 §4.2.5](04_asr-translation-speaker.md#sec-4-2-5) | 中文声调 $f_0$ 保调量化与中英混读 BPE 膨胀治理 |
| **轴二：无障碍与临床病理声学** | 流利语速、`600 ms` 静音即停、硬件无偏 | **本章 [§20.1](#sec-20-1)**（通用机制已收拢卷一第 9/15 章） | 句法–SED 自适应挂起、构音 VSA/FCR 与设备去混杂 |
| **轴三：神经脑机与构音运动学** | 空气声压输入、允许整句缓存 | **本章 [§20.2](#sec-20-2)** | `10 ms` 微电极直出、密码词门控与 SPARC 平滑反演 |
| **轴四：宽带生物与工业轴承** | 能量居 `80 Hz～8 kHz`、平稳单麦 | **本章 [§20.3](#sec-20-3)** | `≥32 kHz` 防折叠、`Perch 2.0` 迁移、BPFO 包络与双麦抑噪 |

![图138 打破洁净成人语音 Tokenizer 归纳偏置的四条正交域偏移轴全景](../figures/fig138_concept_four_domain_shift_axes.png)

**图 138** 勾勒出语音基础模型跨界成败的底层分界：采样率 $f_s$、滤波频带、端点挂起窗与传感器载体必须和目标物理过程匹配，否则上游信息一旦被截断、折叠或混叠，再大的后端语言模型也无法凭空补救。

### 本章核心符号速查

| 符号 | 含义与物理直觉 | 首次出现 |
|---|---|---|
| $T_{\mathrm{block}},\ T_{\mathrm{hang}}^{\mathrm{adapt}}$ | 口吃静默阻塞时长与自适应静音挂起门限（句中卡顿自动宽容至 `2,000 ms`） | §20.1.2 |
| $\mathrm{VSA},\ \mathrm{FCR}$ | 三锚点元音空间面积与共振峰中心化比率（完全塌缩时 $\mathrm{VSA}\to 0,\ \mathrm{FCR}\to 2.0$） | §20.1.3 |
| $\rho_{\mathrm{conf}},\ \mathbf{P}_\perp$ | 临床设备混杂相关概率与类内正交去混杂投影（同病种消设备轴，不伤病理） | §20.1.4 |
| $L_{\mathrm{stream}},\ \mathrm{RTF}_{\mathrm{causal}}$ | 脑机增量流式首音延迟与按新增帧移归一化的步级计算实时率 | §20.2.2 |
| $\mathbf{A},\ \mathbf{D}_2,\ \lambda_{\mathrm{kin}}$ | 构音前向声道矩阵、二阶时间加速度算子与运动学平滑权重 | §20.2.3 |
| $\Delta f(f),\ f_{\mathrm{alias}}$ | 梅尔局部通道带宽（随 $700+f$ 线性展宽）与无抗混叠折叠假频率 | §20.3.1 |
| $\mathrm{BPFO},\ \alpha_c,\ \kappa_{\mathrm{ex}}$ | 滚动轴承外圈故障通过频率、接触角与超额峰度（高斯白噪为 `0`） | §20.3.3 |
| $d_M^2,\ \Delta_{\mathrm{shift}},\ d_{\mathrm{adapt}}^2$ | 正则化马氏距离、工况平移安静轴膨胀项与少样本双中心最小距离 | §20.3.4 |

---

<a name="sec-20-1"></a>

## 20.1 域偏移轴二：无障碍非典型语音、构音障碍与临床声学去混杂

即使说话人使用标准普通话或英语，当发声机制因口吃、帕金森病、肌萎缩侧索硬化（ALS）或脑卒中偏离“流利青年成人”分布时，常规语音识别与全双工助手会系统性失灵；沿着生理声学轴延伸至咳嗽与呼吸筛查，又极易坠入录音硬件混杂捷径。

![图 20-ARCH-1：临床健康、构音反演、10 ms 流式 BCI 与工业/生物声学四大域偏移闭环](../figures/svg/svg_arch_ch20_bci_sparc_bio_industrial.svg)

**图 20-ARCH-1** 将临床健康、构音反演、脑机接口与生物工业声学四类跨域任务收拢为同一条工程主线：按真实物理传感带宽定制前端表征、门控与去偏校验。上两行刻画人类发声机理偏移——临床侧借句法-SED 自适应挂起防固定 VAD 切尾口吃，并用 VSA/FCR 与设备正交去混杂守住非诊断合规红线；构音侧利用舌唇 `5～15 Hz` 肌肉惯性由 SPARC 反演 `50 Hz / 14` 维轨迹并经 Sylber 2.0 压至 `4.5 Hz / 54 bps`。下两行跨越非空气声压与非人声频带——脑机侧以 `10 ms` 因果微电极直出保住语调哼唱、配实测准率 `> 98%` 的密码词防内心言语泄密；生物与工业侧则靠 `>= 32 kHz` 破折叠、`Perch 2.0` 满秩迁移、希尔伯特包络脱载波与 DCASE 双中心适配破解安静轴膨胀。跨界落地前应逐项核查采样率、端点窗、设备混杂与伦理门控四道底线。

<a name="sec-20-1-1"></a>

### 20.1.1 物理与交互直觉：固定 VAD 与 30 s 编码窗的排斥效应

流利对话的轮次停顿平均仅约 `200 ms`，常规 Voice Agent 多把静音挂起阈值定在 `500～800 ms`。但口吃用户在爆破音前常出现 `1.0～2.0 s` 的喉部紧绷**静默阻塞（Silent Block）**，默认 `600 ms` 门限几乎每遇句中卡顿就会抢话打断，而音节重复与拉长音还易诱发自回归 ASR 循环幻觉。

构音障碍则同时带来两类偏移：一是舌肌与下颌活动受限，使 `/a/, /i/, /u/` 三个锚点元音在 $(F_1, F_2)$ 共振峰平面向中央收缩（第一共振峰 $F_1$ 反映舌位高低与开口度，第二共振峰 $F_2$ 反映舌位前后，三点围成的三角形直观刻画舌头二维可活动疆域）；二是语速显著放缓，正常人 `15 s` 说完的 `35` 词句子，中重度构音障碍患者往往超过 `40 s`（如 `48 WPM` 需 `43.8 s`），直接触碰 Whisper 固定 `30 s` 编码窗并截断尾部 **`31.4%`** 的内容（`E20-02`）。

<a name="sec-20-1-2"></a>

### 20.1.2 核心式 1：口吃阻塞截断概率与句法—障碍自适应挂起

口吃静默阻塞时长 $T_{\mathrm{block}} > 0$ 呈典型右偏长尾分布，适合用对数正态分布 $\ln T_{\mathrm{block}} \sim \mathcal{N}(\mu_{\ln}, \sigma_{\ln}^2)$ 建模（例如 $\mu_{\ln}=6.75, \sigma_{\ln}=0.45$ 对应中位数约 `854 ms`）。任意固定静音挂起门限 $T_{\mathrm{hang}}$ 的过早打断概率由互补误差函数给出：

$$P\bigl(T_{\mathrm{block}} > T_{\mathrm{hang}}\bigr) = 1 - \Phi\!\left(\frac{\ln T_{\mathrm{hang}} - \mu_{\ln}}{\sigma_{\ln}}\right) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln T_{\mathrm{hang}} - \mu_{\ln}}{\sqrt{2}\,\sigma_{\ln}}\right) \tag{20-1}$$

其中 $T_{\mathrm{block}}$ 为静默阻塞时长，$T_{\mathrm{hang}}$ 为固定静音门限，$\Phi(\cdot)$ 为标准正态累积分布，$\operatorname{erfc}(\cdot)$ 为互补误差函数，$(\mu_{\ln}, \sigma_{\ln})$ 为对数阻塞分布的均值与标准差。若一刀切把挂起窗放宽至 `2,000 ms` 会拖慢流利对话；衔接卷一[第 9 章](09_full-duplex-dialogue.md)全双工端点框架，工程上在流式前缀 $y_{1:t}$ 上联合语义未完结概率 $p_{\mathrm{cont}}(y_{1:t})$ 与前端口吃事件检测（SED）置信分 $s_{\mathrm{disf}}$ 动态伸缩门限（`E20-01`）：

$$T_{\mathrm{hang}}^{\mathrm{adapt}} = T_{\mathrm{base}} + \Delta T_{\mathrm{max}}\cdot \operatorname{clip}\!\Bigl(p_{\mathrm{cont}}(y_{1:t})\bigl(1 + \alpha_{\mathrm{sed}}\,s_{\mathrm{disf}}\bigr),\; 0,\; 1\Bigr) \tag{20-2}$$

其中 $T_{\mathrm{base}}$ 为流利句尾基础等待（默认 `600 ms`），$\Delta T_{\mathrm{max}}$ 为最大宽容增量（默认 `1,400 ms`，上限合共 `2,000 ms`），$\alpha_{\mathrm{sed}}$ 为门控增益（默认 `0.5`）。当用户流利说完句子时 $p_{\mathrm{cont}} \to 0$，式 `(20-2)` 自动退回 `600 ms` 敏捷门限；句中取 $p_{\mathrm{cont}}=0.90, s_{\mathrm{disf}}=0.80$ 时门控封顶并放宽至 `2,000 ms`。下表汇总 `E20-01`（`200` 次阻塞模拟，$\mu_{\ln}=6.75, \sigma_{\ln}=0.45$）四档策略对照：

| 静音挂起策略 | 标准化分位数 $z$ | 理论误截率（式 20-1） | `200` 次实测误截率（`E20-01`） |
|---|---:|---:|---:|
| 固定窄窗 `550 ms` | `-0.98` | **`83.6%`** | —（手算参考档） |
| 常规固定 `600 ms` | `-0.79` | **`78.4%`** | **`75.0%`**（`150 / 200`） |
| 宽松固定 `1,500 ms` | `+1.25` | `10.5%` | `10.0%`（`20 / 200`） |
| **自适应门限（均值 `1,989 ms`）** | `+1.88` | `3.0%` | **`4.5%`**（`9 / 200`，挽救 `94.0%`） |

而对流利句尾（$p_{\mathrm{cont}}=0.05, s_{\mathrm{disf}}=0$），自适应策略仅给 **`670 ms`** 等待，兼顾流畅度与无障碍容忍度。

> **失效边界**：语义未完结预测 $p_{\mathrm{cont}}$ 误触发时，单轮流利对话最多多等 $\Delta T_{\mathrm{max}} = 1.4\ \mathrm{s}$；仅 SED 误报最多额外增加约 `0.47 s`。

<a name="sec-20-1-3"></a>

### 20.1.3 核心式 2：构音障碍元音空间面积（VSA）与共振峰中心化比率（FCR）

给定 `/a/, /i/, /u/` 三个锚点元音的一、二共振峰坐标 $(F_1, F_2)$，用二维鞋带公式计算**元音空间面积（VSA）**，并用对男女老幼声道长度尺度不变的**共振峰中心化比率（FCR）**度量构音清晰度退化（`E20-02`）：

$$\mathrm{VSA} = \frac{1}{2}\Big|F_{1i}(F_{2a}-F_{2u}) + F_{1a}(F_{2u}-F_{2i}) + F_{1u}(F_{2i}-F_{2a})\Big|, \qquad \mathrm{FCR} = \frac{F_{2u} + F_{2a} + F_{1i} + F_{1u}}{F_{2i} + F_{1a}} \tag{20-3}$$

式中分母放两座口腔极值高峰（`/i/` 的 $F_2$ 与 `/a/` 的 $F_1$），分子放其余四处低谷；舌肌无力向中性央元音塌缩时，高峰变矮、低谷变高，VSA 趋近 `0` 而 FCR 逼近 **`2.0`**（由于分子分母均为频率一次齐次项，儿童与成人声道长度缩放因子精确约去）。

先用一组易记的整数坐标做口算热身：取健康清晰发音的三元音近似坐标 `/a/ = (800, 1200) Hz`、`/i/ = (300, 2300) Hz`、`/u/ = (300, 800) Hz`。其中 `/i/` 与 `/u/` 水平齐平于 $F_1 = 300\ \mathrm{Hz}$（底长 `1500 Hz`），顶点 `/a/` 高出底边 `500 Hz`，套用“底 × 高 ÷ 2”可得健康大三角 $\mathrm{VSA}_{\mathrm{int}} = \frac{1}{2}\times 1500\times 500 = \mathbf{375{,}000\ \mathrm{Hz}^2}$，对应 $\mathrm{FCR} = (800+1200+300+300)/(2300+800) = 2600/3100 \approx \mathbf{0.839}$。

当构音障碍把三元音向央元音 **`(500, 1400) Hz`** 剧烈收缩时，例如收成底 `240 Hz`、高 `120 Hz` 的小三角 `(580, 1360) / (460, 1520) / (460, 1280)`，面积骤塌至 **`14,400 Hz²`**（缩水 `96.2%`）；若彻底退化至同一点 `(500, 1400) Hz`，则面积归 `0` 且 $\mathrm{FCR} = (1400+1400+500+500)/(1400+500) = \mathbf{2.000}$。

进一步以标准健康成人参考坐标代入手算核对：

- **元音面积 VSA**：$\frac{1}{2}\lvert 270\times(1090-870) + 730\times(870-2290) + 300\times(2290-1090) \rvert = \frac{1}{2}\lvert 59{,}400 - 1{,}036{,}600 + 360{,}000 \rvert = \mathbf{308{,}600\ \mathrm{Hz}^2}$；
- **共振峰中心化 FCR**：$(870 + 1090 + 270 + 300)/(2290 + 730) = 2530 / 3020 \approx \mathbf{0.838}$。

三档典型坐标与退化程度对照如下：

| 构音状态 | 三元音坐标 `/a/`, `/i/`, `/u/`（`Hz`） | 元音面积 VSA（$\mathrm{Hz}^2$） | 面积塌缩率 | 共振峰中心化 FCR |
|---|---|---:|---:|---:|
| **健康成人参考** | `(730, 1090)`, `(270, 2290)`, `(300, 870)` | **`308,600`** | `0.0%` | **`0.838`** |
| **中度构音障碍（`E20-02`）** | `(580, 1260)`, `(380, 1790)`, `(400, 1140)` | `59,700` | **`80.7%`** | `1.342` |
| **重度构音障碍（图 20-SVG1）** | `(560, 1280)`, `(390, 1760)`, `(410, 1160)` | **`46,200`** | **`85.0%`** | **`1.397`** |

![图 20-SVG1 口腔矢状剖面与 VSA 元音三角塌缩](../figures/svg/svg_ch20_vocal_tract_vsa.svg)

**图 20-SVG1** 将解剖结构与声学指标直接连线：左栏口腔矢状面展示舌体上下决定 $F_1$、前后伸缩决定 $F_2$；右栏显示构音障碍并非让三角形整体平移，而是向央元音 `/ə/` 剧烈塌缩，使不同元音决策边界互相吞并。

从工程适配角度看，应对非典型语音不能只靠扩大通用预训练规模，而应同步落实三项改造：第一，取消固定 `30 s` 音频编码窗硬截断，改用流式分块或无界上下文编码承接慢语速长句；第二，在端到端识别或对话评估中并列报告 WER 与语义意图保持分（SemScore），避免把可懂但音素略偏的表达误判为完全失效；第三，对重度构音障碍用户提供少量个人句子的轻量适配器（LoRA）微调入口，通常数十句个性化校准即可显著缓解共振峰塌缩带来的识别落差。实务中若重度患者伴随强气声或失声，LPC 共振峰跟踪易误追谐波，更应联合人工复核转录评估系统可用性。

<a name="sec-20-1-4"></a>

### 20.1.4 临床声学混杂分解、精确 ROC-AUC 审计与试听对照

临床健康声学最常见的陷阱是**设备与医院混杂捷径**（通用审计流程已同步收拢至卷一[第 15 章](15_evaluation-benchmarks-selection.md)）。当训练集里疾病标签 $y \in \{0, 1\}$ 与录音硬件标签 $d \in \{0, 1\}$ 以概率 $\rho_{\mathrm{conf}} > 0.5$ 强绑定，且设备特征偏移 $\delta_{\mathrm{dev}}$ 远大于微弱病理偏移 $\delta_{\mathrm{bio}}$ 时，分类器会偷懒学会“认手机型号而非认病”。用曼—惠特尼成对排序精确定义打分头 $s(\mathbf{x})$ 的 ROC-AUC（$N_+, N_-$ 为阳阴性样本数）：

$$\mathrm{AUC}(s;\, y) = \frac{1}{N_+ N_-}\sum_{i:\,y_i=1}\sum_{j:\,y_j=0}\Bigl(\mathbb{I}\bigl[s(\mathbf{x}_i) > s(\mathbf{x}_j)\bigr] + \frac{1}{2}\mathbb{I}\bigl[s(\mathbf{x}_i) = s(\mathbf{x}_j)\bigr]\Bigr) \tag{20-4}$$

其中 $N_+, N_-$ 为阳阴性样本数，$s(\mathbf{x}_i)$ 为模型对第 $i$ 条样本输出的连续打分，$\mathbb{I}[\cdot]$ 为示性函数。以极简 2 阳 2 阴手算为例：若阳性样本得分为 `[0.9, 0.5]`、阴性样本得分为 `[0.7, 0.2]`，在全部 4 对阳—阴配对中有 3 对排序正确、仅 `(0.5, 0.7)` 一对倒序，故精确 $\mathrm{AUC} = 3/4 = \mathbf{0.75}$。一个只看设备标签 $s = d$ 的捷径模型，在混杂测试集上期望 AUC 高达 $\rho_{\mathrm{conf}}$（如 `0.90`），一旦换到设备均衡集便跌回随机线 `0.50`，到设备反转的新医院更直接反转为 `0.10`。

为抹去设备影子而不伤及病理信号，**不能跨病种做全局均值相减**。用二维玩具例直观检验：设横轴是病理（$\boldsymbol{\delta}_{\mathrm{bio}}=[1, 0]^\top$）、纵轴是设备（$\boldsymbol{\delta}_{\mathrm{dev}}=[0, 3]^\top$），若设备 1 里 `90%` 是患者而设备 0 里 `90%` 是健康人，跨病种全局相减会算出歪斜 `14.9°` 的向量 $[0.8, 3.0]^\top$；沿这条歪轴“抹影子”既会误伤病理横坐标，又会留下反向设备残留。正确做法是在**同病种内部**分别计算两类设备均值差再平均，构造纯设备轴的类内正交消除投影（`E20-03`）：

$$\mathbf{v}_{\mathrm{within}} = \frac{1}{2}\sum_{c \in \{0, 1\}}\bigl(\boldsymbol{\mu}_{d=1,y=c} - \boldsymbol{\mu}_{d=0,y=c}\bigr), \qquad \hat{\mathbf{u}}_{\mathrm{dev}} = \frac{\mathbf{v}_{\mathrm{within}}}{\|\mathbf{v}_{\mathrm{within}}\|_2}, \qquad \tilde{\mathbf{x}} = \mathbf{P}_\perp \mathbf{x} = \mathbf{x} - \bigl(\hat{\mathbf{u}}_{\mathrm{dev}}^\top \mathbf{x}\bigr)\hat{\mathbf{u}}_{\mathrm{dev}} \tag{20-5}$$

其中 $\boldsymbol{\mu}_{d,y}$ 为设备 $d$、病种 $y$ 子群的特征均值，$\hat{\mathbf{u}}_{\mathrm{dev}}$ 为纯设备方向单位向量，$\mathbf{P}_\perp$ 为正交补投影算子，$\tilde{\mathbf{x}}$ 为扣除设备投影后的去混杂特征。在 `E20-03`（$\rho_{\mathrm{conf}}=0.90, \delta_{\mathrm{dev}}=3.2, \delta_{\mathrm{bio}}=0.55$）中，朴素分类器在混杂集拿到虚高的 **`0.865`**（设备泄漏 AUC 高达 `0.985`），换到均衡集与反转新医院骤跌至 `0.479` 与 `0.107`；施加式 `(20-5)` 投影后，设备泄漏压回 `0.576`，均衡与反转两集双双稳回随机线上方（`0.588 / 0.556`）。

![图81 口吃静默阻塞触发默认 VAD 提前打断与自适应救援曲线及临床声学混杂因素导致的虚高 AUC 对比](../figures/fig81_ch18_stutter_vad_and_clinical_confound.png)

**图 81** 直观并列了上述两类失效与救援：左图展示固定 `600 ms` 门限下高达 `75%` 以上的误打断如何被自适应策略压至 `4.5%`；右图对比朴素分类器跨院崩溃（`0.865 → 0.107`）与类内正交投影的稳健回升。

在真实临床数据验收中，排查设备混杂可按三步操作清单快速完成（完整评测契约归口卷一[第 15 章](15_evaluation-benchmarks-selection.md)）：

| 临床去混杂审计步骤 | 实操检查动作 | 判定通过标准 |
|---|---|---|
| **1. 三隔离切分** | 强制按说话人、录音设备型号、采集医院三个维度做严格互斥划分 | 训练集与测试集零同一患者、零重叠院区 |
| **2. 设备泄漏探针** | 冻结声学特征，用线性探针预测“录音设备/院区”而非预测疾病标签 | 去偏后设备预测 AUC 须明显回落向 `0.50` 附近 |
| **3. 非音频基线对照** | 仅用年龄、性别与基础自报症状建表模型，与纯音频模型同集对比 | 音频模型须在匹配队列上提供可复现的增量增益 |

> **即学即听 20-A `[真实衍生 + 机理合成对照]`：无障碍与呼吸声探针（试听前请调低音量）**
>
> 本章与 `E20-04 / E20-10` 统一采用**超额峰度** $\kappa_{\mathrm{ex}} = \kappa_{\mathrm{raw}} - 3$（高斯白噪为 `0`，区别于第 19 章的原始峰度 `3.0`）。前两段由真实人声母源衍生（共享增益 `1.095`），后两段干咳与哮鸣为纯 NumPy 非临床机理合成（共享增益 `0.917`）：
>
> | 试听音频（`16 kHz` 单声道） | 来源与口径 | RMS / Peak (dBFS) | 听觉与量化诊断 |
> |---|---|---:|---|
> | [`ch19_stutter_block_prolong.wav`](../codes/chapters/ch19/audio/ch19_stutter_block_prolong.wav) | 真实 `zh_male_clean.wav` 衍生 | `-19.3` / `-1.4` | `0.46–1.71 s` 出现 `1.25 s` 静默阻塞，后接 `0.80 s` 延长音 |
> | [`ch19_dysarthric_slurred.wav`](../codes/chapters/ch19/audio/ch19_dysarthric_slurred.wav) | 真实 `en_calm_slow.wav` 衍生 | `-22.9` / `-2.5` | `1.55×` 慢速、共振峰向央元音收拢并伴气声震颤 |
> | [`ch19_respiratory_dry_cough.wav`](../codes/chapters/ch19/audio/ch19_respiratory_dry_cough.wav) | 机理合成 · 非临床 | `-23.9` / `-1.4` | 三次短促干咳：$\kappa_{\mathrm{ex}} = \mathbf{33.3}$、波峰因数 `13.3` |
> | [`ch19_respiratory_wheeze.wav`](../codes/chapters/ch19/audio/ch19_respiratory_wheeze.wav) | 机理合成 · 非临床 | `-19.7` / `-11.9` | 约 `450 Hz` 持续窄带哮鸣：$\kappa_{\mathrm{ex}} = \mathbf{-0.45}$、峰中比 `75.7 dB` |

<a name="sec-20-1-5"></a>

### 20.1.5 科研入门地图与非诊断合规红线

进入无障碍与临床声学研究，可按两条公开主线循序起步（完整支柱表、商业医疗转写 API 与四层许可清册见[生态与合规总库](../site/ecosystem.html#tab-repos)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)）：

- **无障碍非典型语音起步**：先跑通 `SEP-28k / TORGO / UASpeech` 公开基准，再精读 **Project Euphonia**（`2409.09190`）与 **UIUC SAP**（`2507.22047`），后者系统覆盖口吃与多病因构音障碍，并引入衡量语义意图是否被正确理解的 `SemScore` 补充传统字错率 WER。
- **临床呼吸与嗓音健康起步**：优先对标 **Google HeAR**（`2403.02522`，预训练于海量短咳嗽与呼吸片段，权重受 HAI-DEF 条款门控）、**OPERA / RespLLM**（多源呼吸基准与症状联合建模）以及仅在派生特征上建模以降低原始语音暴露的 **Bridge2AI-Voice / MARVEL**。

> **非诊断合规与混杂红线（Coppock 等 2024）**：[Coppock 等（2024）](https://www.nature.com/articles/s42256-023-00773-8)对英国 `67,842` 人队列的复核显示，按年龄、性别与自报症状严格匹配后，音频筛查器表现显著回落且未超越简单症状问卷。工程评测必须坚持**说话人、设备、医院三隔离划分**并同场对比非音频基线；本章全部仿真仅供教学研究，不作医疗诊断用途，产品化须依法评估医疗器械认定（如 FDA PCCP）及生物健康数据合规（HIPAA / GDPR 第 9 条）。

---

<a name="sec-20-2"></a>

## 20.2 `[★★ 进阶选读]` 域偏移轴三：神经脑机瞬时语音与构音运动学编码

> **范围说明**：本节仅从信号处理、因果延迟预算与物理表征视角剖析神经语音与构音反演，不涉及外科植入方案或临床医疗器械规程。

<a name="sec-20-2-1"></a>

### 20.2.1 传感器物理直觉：`10 ms` 瞬时发声与内心言语密码词门控

理解不同脑机接口（BCI）的信噪比鸿沟，只需想象窃听一间热闹会议室里谁在发言：**头皮脑电（EEG）**像隔着厚混凝土墙（颅骨）在走廊听声，所有信号混成模糊嗡鸣；**硬膜下皮层脑电（ECoG）**像把听诊器贴在门板上，能分辨局部脑区的宏观起伏；**皮层内微电极阵列**则像把数百支微型麦克风直接放进屋里贴近发言者嘴边，单神经元脉冲信噪比陡升。

![图 20-SVG2 人脑皮层 6v/4/55b 五类 BCI 传感器解剖与实时解码对照](../figures/svg/svg_ch20_bci_cortex_sensors.svg)

**图 20-SVG2** 将皮层定位与侵入式语音假体的两大突破合于一图：左栏标出左半球腹侧运动前区 `6v`（音素口型）、初级运动皮层 `4`（唇舌驱动）与喉部韵律区 `55b`（基频语调），并由浅入深排列 `EEG / MEG / fMRI / ECoG / 犹他微电极` 五类传感器的侵入深度与空间分辨率对照。

在临床演进上，早期工作（Willett、Metzger 与 Card 等人）先确立了 `125,000` 词大词表解码基线（自由对话 WER 低至 `2.5%～3.7%`）；随后图 20-SVG2 右栏的两项里程碑跨过了词级延迟墙与读心隐私墙：

- **瞬时发声与韵律还原（UC Davis `Wairagkar et al.`，*Nature*）**：在 `n=1` ALS 受试者植入 `256` 通道微电极，跳过文本中转以 **`10 ms` 帧移因果直出**神经声码器，首次支持实时提问升调、重音强调与三音阶哼唱。
- **内心言语解码与密码词门控（Stanford `Kunz et al.`，*Cell*）**：在 `n=4` 队列验证仅凭**无声内心言语**实时解码大词表，并首创**密码词隐私解锁门控（实测准确率 `> 98%`）**，仅在受试者默念解锁口令后才开启开放解码，守住私密思绪防泄露的伦理底线。

硬膜下高密度 `ECoG` 路线（UCSF `Littlejohn et al.`，`80 ms` 增量个性化发声）与无创 `MEG / EEG / sEMG` 路线的完整临床试验对照表已归口[生态与合规总库](../site/ecosystem.html#tab-repos)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)。

<a name="sec-20-2-2"></a>

### 20.2.2 因果流式脑机语音延迟分解与流水线实时率约束

设神经采集增量步长为 $T_{\mathrm{inc}}$，编码器、换能器、流式声码器与播放缓冲的单步耗时依次为 $T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}, T_{\mathrm{buf}}$，整句时长为 $D_{\mathrm{utt}}$。增量流式首音延迟 $L_{\mathrm{stream}}$、整句批处理延迟 $L_{\mathrm{utt}}$ 与步级计算实时率满足（`E20-05`）：

$$L_{\mathrm{stream}} = T_{\mathrm{inc}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}}, \qquad L_{\mathrm{utt}} = D_{\mathrm{utt}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}} \tag{20-6}$$

其中 $L_{\mathrm{stream}}$ 与 $L_{\mathrm{utt}}$ 分别为增量流式与离线整句的首音延迟（单位 `ms`），$T_{\mathrm{inc}}$ 为采集增量帧移，$D_{\mathrm{utt}}$ 为整句总时长。为避免流式队列随时间无限积压，须进一步检验按新增帧移归一化的步级计算实时率：

$$\mathrm{RTF}_{\mathrm{causal}} = \frac{T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}}}{T_{\mathrm{inc}}} \tag{20-7}$$

其中 $T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}$ 为编码器、换能器与流式声码器单步耗时。在 `E20-05`（后段固定管线 $28+22+45+35 = 130\ \mathrm{ms}$）中，`3,500 ms` 整句批处理延迟高达 **`3,630 ms`**，`500 ms` 滑窗降至 `630 ms`，`80 ms` 因果 ECoG 缩至 **`210 ms`**（提速 **`17.3×`**，远低于 `1,000 ms` 自然对话门限）。尽管此时串行 $\mathrm{RTF}_{\mathrm{causal}} = 95/80 = 1.19 > 1$，但按三级流水线接力（类似后厨洗菜、切菜、炒菜并行，稳态吞吐仅受最慢单级 `45 ms < 80 ms` 限制）仍可无积压运行；反之若步长缩至 `40 ms` 而声码器仍耗 `45 ms`，队列每步净积压 `5 ms` 而失稳。微电极 `10 ms` 瞬时合成则让使用者边发声边听见自身音高，突破了 ECoG 受高伽马（`70–150 Hz`）时窗信噪比制约的 `80 ms` 物理下限。

理解三道不同延迟标尺时，须区分各自的听觉反馈回路：第 18 章开放式助听器 `5 ms` 红线约束的是直达漏声与放大声的梳状滤波染色；`210 ms` 流式 ECoG 约束的是双人自然对话轮次节奏（`< 1,000 ms`）；`10 ms` 微电极瞬时合成则打通了“发声—自听—调音”闭环，使脑机接口首次支持实时哼唱。

<a name="sec-20-2-3"></a>

### 20.2.3 核心式 3：SPARC 构音运动学平滑反演与 Sylber 2.0 音节压缩

人类舌、唇、下颌与声门受肌肉惯性约束，机械运动带宽被自然限在 **`5～15 Hz`**。**SPARC**（`2406.12998`）据此把语音反演为 `50 Hz`、`14` 维物理构音与声源轨迹；后续 **Sylber / Sylber 2.0**（`2410.07168`、`2601.22306`）沿音节边界再压 **`11.1×`** 至 `4.5 Hz`（等效仅 **`54 bps`**）。

由于不同舌唇姿态可能发出相近共振峰，前向声道矩阵 $\mathbf{A}$ 往往呈高条件数**病态**（`E20-06` 最小奇异值仅 `0.06`，直接求逆会把微小声学噪声放大 `16.7×` 造成舌位高频锯齿狂震，无正则 RMSE 高达 `0.759`）。解决办法是在声学贴合项上叠加二阶时间差分（离散加速度）平方惩罚，在频域上按频率四次方（$\propto \omega_k^4$）放行平滑音节运动、专杀高频噪点：

$$\mathcal{L}_{\mathrm{AAI}}(\mathbf{U}) = \sum_{t=1}^{T}\big\|\mathbf{A}\mathbf{u}_t - \mathbf{y}_t\big\|_2^2 + \lambda_{\mathrm{kin}}\sum_{t=2}^{T-1}\big\|\mathbf{u}_{t+1} - 2\mathbf{u}_t + \mathbf{u}_{t-1}\big\|_2^2 = \big\|\mathbf{U}\mathbf{A}^\top - \mathbf{Y}\big\|_F^2 + \lambda_{\mathrm{kin}}\big\|\mathbf{D}_2\mathbf{U}\big\|_F^2 \tag{20-8}$$

式中 $\mathbf{U} \in \mathbb{R}^{T \times M}$ 为整段构音轨迹矩阵，$\mathbf{Y} \in \mathbb{R}^{T \times D}$ 为含噪声学观测，$\mathbf{D}_2$ 为二阶加速度算子，$\lambda_{\mathrm{kin}} \ge 0$ 为平滑权重（可通过时间模态特征分解把耦合矩阵方程解耦为 $T$ 个独立小方程高效求解，细节见 `E20-06`）。

平滑权重 $\lambda_{\mathrm{kin}}$ 的选取存在清晰的物理甜点：在时间频率域上，二阶加速度算子的特征值按频率四次方（$\mu_k \approx \omega_k^4$）急剧增长——常数位置与匀速滑移落在算子的零空间内零失真放行，正常 `2～4.5 Hz` 音节舌动几乎不受惩罚，而 `> 15 Hz` 的病态高频锯齿噪点被四阶压死。在 `E20-06` 中，无正则（$\lambda_{\mathrm{kin}} = 0$）反演 RMSE 高达 `0.759`；取 $\lambda_{\mathrm{kin}} = 0.35$ 后 RMSE 骤降至 **`0.264`**（降幅 **`2.88×`**）；反之若将 $\lambda_{\mathrm{kin}}$ 拉得过大，平滑项会把真实的快速音节舌动也拉平成直线而丢失辅音清晰度。

![图139 神经无声语音 ECoG/sEMG 解码、SPARC/Sylber 构音运动学编码与生物工业声学域偏移全景](../figures/fig139_concept_neuro_sparc_bioacoustics.png)

**图 139** 承上启下串联了 §20.2 与 §20.3：左栏展示 SPARC/Sylber 低频物理压缩与 `80 ms / 10 ms` 流式脑机延迟尺度，右栏预告如何打破 `0～8 kHz` 人声窄门走向宽带生态与工业监测。

<a name="sec-20-2-4"></a>

### 20.2.4 神经脑机科研入门地图与失效边界

神经语音与构音编码的详细文献指标、传感器参数表与跨受试者评测已收编至[生态与合规总库](../site/ecosystem.html#tab-repos)。对于希望切入该方向的语音算法研究者，以下对比表梳理了三类代表性信号载体在空间分辨率、延迟潜力与当前科研瓶颈上的直观差异：

| 传感与表征路线 | 代表载体 / 范式 | 典型解码延迟与词表形态 | 当前核心科研瓶颈 |
|---|---|---|---|
| **皮层内微电极** | 犹他阵列（`256` 通道） | **`10 ms`** 因果直出声码器 / `125k` 词表 | 需神经外科植入；受跨日神经元漂移制约，以 `n=1` 个体校准为主 |
| **硬膜下 ECoG** | 皮层表面高密度网格 | **`80 ms`** 增量步（首音约 `210 ms`） | 高伽马包络时窗制约更低延迟，但跨 `61` 天停录分类较稳健 |
| **无创脑电与肌电** | MEG / 头皮 EEG / 面颈 sEMG | 离线或受限短语（打字 MEG CER 约 `32%`、EEG 约 `67%`） | 颅骨低通衰减严重；sEMG 对贴片位移与出汗阻抗敏感 |
| **物理构音编码** | SPARC（`50 Hz`） / Sylber 2.0（`4.5 Hz`） | 超低码率 `54 bps` 物理可编辑声道轨迹 | 专精人类发声器官，无法忠实编码宽带环境音效或复调音乐 |

切入复现时，建议无硬件实验室优先从开源的 **SPARC / Sylber 2.0** 构音运动学编码与公开 **sEMG / MEG** 数据集上手，先掌握低频运动学平滑反演与因果流式延迟预算分析，再延伸至侵入式神经解码文献与隐私密码门控机制。

---

<a name="sec-20-3"></a>

## 20.3 `[★★ 进阶选读]` 域偏移轴四：宽带生物声学与工业旋转轴承异常检测

走出人类口腔后，被动生物声学与工业机械异常检测共享同一套频谱自编码与 Transformer 原语，但前提是先拆除语音前端的 `16 kHz / 80-Mel` 窄带牢笼。

<a name="sec-20-3-1"></a>

### 20.3.1 梅尔高频展宽与奈奎斯特折叠定理

鸣禽调频扫频密集落于 `3～12 kHz`，海豚与蝙蝠超声延伸至 `20～100 kHz`，滚动轴承剥落则以 `50～300 Hz` 周期撞击反复激振 `2～10 kHz` 壳体共振。对 HTK 梅尔映射求导取倒数，可得单个梅尔通道局部带宽 $\Delta f(f)$ 与无抗混叠滤波下任意高频 $f$ 在采样率 $f_s$ 下的折叠假频率（`E20-08`）：

$$\begin{aligned}
\Delta f(f) &= \left(\frac{\mathrm{d}m}{\mathrm{d}f}\right)^{-1}\Delta m = \frac{\ln 10}{2595}\bigl(700 + f\bigr)\,\Delta m, \\
f_{\mathrm{alias}}(f;\,f_s) &= \left|f - f_s\,\operatorname{round}\!\left(\frac{f}{f_s}\right)\right| \in \left[0,\; \frac{f_s}{2}\right]
\end{aligned} \tag{20-11}$$

式中 $\Delta m$ 为等距梅尔步长（`80` 维语音梅尔约 `35.1 mel`）。下表直观对照三组典型频率在语音窄带前端与宽带生物/工业前端上的分辨率差异与混叠落点：

| 目标声学现象 | 原始物理频率 $f$ | 语音前端（`16 kHz / 80-Mel`）表现 | 宽带前端（`>= 32 kHz / 256-Mel`）表现 |
|---|---|---|---|
| **语音基频 / 低频共振** | `300 Hz` | 局部带宽 `31.1 Hz`，精细分辨谐波 | 带宽更细，保留完整低频轮廓 |
| **鸣禽调频 / 轴承边带** | `6,000 Hz` | 带宽展宽 **`6.70×`** 至 **`208.4 Hz`**，糊平 `107 Hz` 边带 | 带宽细化至 **`82.7 Hz`**，清晰分辨调制边带 |
| **无抗混叠降采折叠** | `6.2 kHz`（`8 kHz` 采） / `45 kHz`（`16 kHz` 采） | 倒折成 **`1,800 Hz`** 假降调音 / **`3,000 Hz`** 假擦音 | 严格满足 $f < f_s / 2$，零频谱折叠伪影 |

采样率像一把手风琴折叠尺：频谱每越过半采样率 $f_s / 2$ 就会反向对折一次，且未加抗混叠低通滤波器时，倒折进基带的假频率与真实信号完全混叠、后续任何神经编码器都无法剥离。

![图82 80 ms 因果流式 ECoG 脑机起音延迟对比及 8 kHz 高频鸟鸣奈奎斯特混叠折叠](../figures/fig82_ch18_neuro_bio_domain_shift.png)

**图 82** 并列了两类物理约束：左图对照离线整句（`3,630 ms`）、`80 ms` ECoG（`210 ms`）与 `10 ms` 微电极瞬时合成；右图以 `4 kHz` 为镜面，直观展示 `32 kHz` 鸟鸣（`4.2～6.2 kHz`）如何在 `8 kHz` 未滤降采下倒折为 `1.8～3.8 kHz` 幽灵倒影。

<a name="sec-20-3-2"></a>

### 20.3.2 宽带生物声学直觉：Perch 2.0“麻鳽教训”与生态模型入门

野外生物声学近年完成从单物种分类器向跨类群基础模型的跃升。Google **`Perch 2.0`**（`2508.04665`、`2512.03219`）在 `14,597` 个陆生物种上联合细粒度监督与自蒸馏预训练，揭示了著名的**“麻鳽教训（Bittern Lesson）”**：把上万种陆生叫声分得足够细，会迫使网络撑开满维度的通用声学特征空间，迁移到从未见过的海洋鲸豚任务上反胜粗粒度模型。

为什么细粒度分类能撑开跨物种通用表征？可以用嵌入投影矩阵奇异值 $\sigma_j$ 的**有效秩** $r_{\mathrm{eff}} = (\sum_j \sigma_j^2)^2 / \sum_j \sigma_j^4$ 做直观手算验证（`E20-09`）：

- **细粒度满维表征**：`16` 个奇异值均等分布，代入公式得 $r_{\mathrm{eff}} = 16^2 / 16 = \mathbf{16.0}$ 维，特征空间在全部方向均保留分辨力，迁移至未见海洋类群时 `5-shot` 准确率高达 **`98.7%`**（`148 / 150`）；
- **粗粒度塌缩表征**：仅两根主轴奇异值为 `1.0`、其余 14 维萎缩为 `0.08`，有效秩急剧塌缩至 **`2.18`** 维，导致未见海洋类群 `5-shot` 准确率骤降至 **`55.3%`**（`83 / 150`，落差达 `43.3` 个百分点）。

其余生态主干——如 `DolphinGemma`（`400M` 海洋声学研究辅助模型，用于协助分析斑点海豚哨声与脉冲序列，并非“海豚自然语言互译”）、`animal2vec`、`BirdMAE / BirdSet`、`AVEX` 与开放问答 `NatureLM-audio / BEANS-Next`——的规格与许可清册详见[生态与合规总库（Repos 目录）](../site/ecosystem.html#tab-repos)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)。

<a name="sec-20-3-3"></a>

### 20.3.3 核心式 4：滚动轴承外圈故障频率 BPFO 与希尔伯特包络解调

把滚动轴承早期外圈剥落想象成一台**AM 调幅收音机**：滚珠每次碾过外圈剥落坑，就像小锤敲响一只 `3.4 kHz` 金属钟，高频壳体共振是“载波”，每秒固定次数的周期敲击起伏是“低频包络”。直接做低频 FFT 会被主轴谐波与底噪淹没，因此经典诊断遵循三步包络解调链：第一步用高频带通滤波（如 `2～6.5 kHz`）隔离被敲响的“钟声”载波 $x_{\mathrm{bp}}[n] \approx A(t)\cos(\omega_c t)$；第二步借希尔伯特变换构造相位滞后 $90^\circ$ 的正交分量并拼成解析复信号 $z_a[n] = x_{\mathrm{bp}}[n] + \mathrm{j}\mathcal{H}\{x_{\mathrm{bp}}\}[n]$，取模长 $\lvert z_a[n] \rvert = A(t)$ 便干净脱掉高频载波；第三步减去包络直流均值后做 FFT，即可在低频段揪出清晰的 `1× / 2×` 故障谱线。

由纯滚动运动学（保持架公转频率乘以滚珠数 $N_b$，接触角记为 $\alpha_c$），外圈故障通过频率（**BPFO**）为：

$$\mathrm{BPFO} = \frac{N_b}{2}\,f_{\mathrm{shaft}}\left(1 - \frac{d_b}{D_p}\cos\alpha_c\right) \tag{20-12}$$

其中 $N_b$ 为轴承滚珠总数，$f_{\mathrm{shaft}}$ 为主轴转频（$\mathrm{RPM}/60$），$d_b$ 与 $D_p$ 分别为滚珠直径和节圆直径，$\alpha_c$ 为轴承额定接触角。物理上滚珠公转频率略低于主轴转频的一半，乘以滚珠数即可算出每秒碾过外圈剥落坑的冲击次数。

代入工业深沟球轴承典型参数——滚珠数 $N_b=9$、主轴转频 $f_{\mathrm{shaft}}=30.0\ \mathrm{Hz}$（对应 `1,800 RPM`）、滚珠直径 $d_b=8.2\ \mathrm{mm}$、节圆直径 $D_p=40.0\ \mathrm{mm}$、接触角 $\alpha_c=0^\circ$——算得理论 $\mathrm{BPFO} = 4.5 \times 30.0 \times (1 - 0.205) = \mathbf{107.3\ \mathrm{Hz}}$。在教学核 `E20-10` 中，经 `2～6.5 kHz` 希尔伯特包络解调后，故障态 `1× BPFO` 信噪比由健康态 `6.5 dB` 飙升至 **`38.6 dB`**，超额峰度 $\kappa_{\mathrm{ex}}$ 由 `-0.49` 抬升至 `+1.14`。

这一模型与本仓收录的凯斯西储大学真实轴承振动实测（CWRU SKF 6205，`1,796 RPM`）高度吻合：健康基线 `97.mat` 呈平稳振动（原始峰度 $\kappa_{\mathrm{raw}} = \mathbf{2.79}$，RMS `0.073 g`）；`0.007 in` 外圈剥落 `135.mat` 的 RMS 放大 `17.3×` 至 `1.26 g`，原始峰度跃升至 **`6.73`**，包络主峰 **`107.8 Hz`** 精准命中理论 `BPFO = 107.3 Hz`。轻载打滑或变速工况会导致定频包络峰展宽，须改用角域阶次跟踪或深度学习检测。

![图 20-SVG3 滚动轴承外圈故障 BPFO 剖面与希尔伯特包络解调链](../figures/svg/svg_ch20_bearing_bpfo_envelope.svg)

**图 20-SVG3** 完整呈现了 SKF 6205 轴承剖面与“高频带通 $\to$ 希尔伯特包络 $\to$ 包络谱 FFT”三阶解调链：红线 `135.mat` 在 `107.8 Hz` 及 `2× / 3×` 谐波处尖峰林立，而健康绿虚线贴近平坦底噪。

#### Case-12：CWRU 轴承故障希尔伯特包络解调与临床口吃阻塞挂起双轨走查

为何取解析信号的模长就能一步脱掉高频金属共振载波？只需回忆高中三角恒等式 $\cos^2(\omega_c t) + \sin^2(\omega_c t) = 1$：把带通滤波后的壳体共振写成 $x_{\mathrm{bp}}(t) = A(t)\cos(\omega_c t)$，希尔伯特变换把余弦精准平移 $90^\circ$ 得到正交分支 $A(t)\sin(\omega_c t)$，二者取平方和再开根号便得到 $\sqrt{A^2(t)[\cos^2(\omega_c t)+\sin^2(\omega_c t)]} = \lvert A(t) \rvert$，高频载波 $\omega_c$ 瞬间消去，只留下每秒敲击 `107.3` 次的低频包络 $A(t)$。以 CWRU SKF 6205 轴承实测参数为例——主轴转频 $f_{\mathrm{shaft}} = 1796/60 = 29.93\ \mathrm{Hz}$、9 滚珠、$d_b/D_p \approx 0.2034$，代入式 `20-12` 算得理论 $\mathrm{BPFO} \approx \mathbf{107.3\ \mathrm{Hz}}$——下表将工业轴承外圈故障与临床口吃静默阻塞挂起并列走查：

| 走查阶段 | 轨道 A · 工业轴承外圈故障（CWRU `1,796 RPM` / 9 滚珠） | 轨道 B · 临床口吃静默阻塞挂起（式 20-2） |
|---|---|---|
| **阶段 1 · 原始输入** | 故障 `135.mat` RMS 达 `1.26 g`（健康 `97.mat` 为 `0.073 g`），直接低频 FFT 被主轴谐波淹没 | `0.00–0.46 s` 句首起音，流式语义判定未完结（$p_{\mathrm{cont}} = 0.90$） |
| **阶段 2 · 窄带/固定假设失效** | `16 kHz / 80-Mel` 在 `6 kHz` 展宽 `6.7×` 糊平 `107.3 Hz` 调制边带 | `0.46–1.71 s` 出现 `1.25 s` 静默阻塞，固定 `600 ms` VAD 在 `1.06 s` 抢话切尾 |
| **阶段 3 · 物理定制破局** | `2～6.5 kHz` 带通分离共振载波，凭 $\cos^2+\sin^2=1$ 希尔伯特包络脱去载波 | 句法未完结叠口吃 SED 置信分按式 `(20-2)` 将挂起窗动态展宽至 **`2,000 ms`** |
| **阶段 4 · 量化验收与闭环** | 去直流包络 FFT 在 **`107.8 Hz`** 锁定尖峰（吻合 `107.3 Hz`），`1× BPFO` SNR 由 `8.0 dB` 飙至 **`52.0 dB`**（CWRU 真实故障录音实测口径，区别于 `E20-10` 教学合成核的 `6.5 → 38.6 dB`） | 完整保住 `1.71–2.51 s` 延长音与后续词句，句尾 $p_{\mathrm{cont}}=0.05$ 回落 `670 ms` 交接 |

上述两类域偏移与宽带生物声学均可直接借本仓 9 段实存 WAV 听辨核验：工业轴承实测与衍生对照见 [`ind_machine_healthy_real.wav`](../assets/audio/real_voice/downloaded/ind_machine_healthy_real.wav)、[`ind_machine_fault_real.wav`](../assets/audio/real_voice/downloaded/ind_machine_fault_real.wav)、[`ch19_bearing_healthy.wav`](../codes/chapters/ch19/audio/ch19_bearing_healthy.wav) 与 [`ch19_bearing_fault_bpfo.wav`](../codes/chapters/ch19/audio/ch19_bearing_fault_bpfo.wav)；野生宽带鸟鸣参照见 [`bio_birdsong_real.wav`](../assets/audio/real_voice/downloaded/bio_birdsong_real.wav)；无障碍与呼吸声学探针见 [`ch19_stutter_block_prolong.wav`](../codes/chapters/ch19/audio/ch19_stutter_block_prolong.wav)、[`ch19_dysarthric_slurred.wav`](../codes/chapters/ch19/audio/ch19_dysarthric_slurred.wav)、[`ch19_respiratory_dry_cough.wav`](../codes/chapters/ch19/audio/ch19_respiratory_dry_cough.wav) 与 [`ch19_respiratory_wheeze.wav`](../codes/chapters/ch19/audio/ch19_respiratory_wheeze.wav)。

<a name="sec-20-3-4"></a>

### 20.3.4 DCASE Task 2 工况域偏移膨胀、双中心适配与双麦抑噪

工业产线极难在停机前攒齐故障录音，**DCASE Task 2** 因此要求仅用正常录音训练无监督异常声检测（UASD），在音频基础模型嵌入 $\mathbf{z} \in \mathbb{R}^D$ 上计算正则化马氏距离 $d_M^2$ 或 PCA 重构误差 $e_{\mathrm{AE}}$（工程上重点关注低误报区 $\mathrm{FPR} \in [0, 0.1]$ 内的标准化局部面积 $\mathrm{pAUC}_{0.1}$，随机基线 `0.50`、完美检测 `1.00`）：

$$d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}) = (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})^\top \bigl(\boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon \mathbf{I}\bigr)^{-1} (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}}), \qquad e_{\mathrm{AE}}(\mathbf{z}) = \big\|(\mathbf{I} - \mathbf{V}_r\mathbf{V}_r^\top)(\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})\big\|_2^2 \tag{20-13}$$

其中 $\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}$ 为源域正常嵌入均值与协方差，$\varepsilon > 0$ 为正则项，$\mathbf{V}_r$ 为前 $r$ 个主成分正交基。马氏距离相当于按各轴方差把正常数据云捏成标准圆球——谁敢在平时纹丝不动的**安静轴**（极小特征值 $\lambda_j \ll 1$）上挪动一点点，除以极小方差就会立刻报警。

用一个 2 维极简手算例看清工况域偏移为何让马氏距离剧烈膨胀：设正常数据沿第 1 轴方差 $\lambda_1 = 1.0$、沿安静第 2 轴方差仅 $\lambda_2 = 0.01$（无正则极限）。当产线换负载或变速使正常嵌入沿安静第 2 轴发生轻微平移 $\boldsymbol{\delta}_{\mathrm{dom}} = [0, 0.8]^\top$ 时，普通欧氏距离平方仅 $0.8^2 = 0.64$，但马氏距离平方直接除以小方差 `0.01`，原地放大 **`100×`** 飙升至 **`64.0`**。按特征谱分解，工况平移引起的距离均值膨胀项精确等于 $\Delta_{\mathrm{shift}} = \sum_j (\mathbf{u}_j^\top\boldsymbol{\delta}_{\mathrm{dom}})^2 / (\lambda_j + \varepsilon)$；在 `E20-11` 中，正是安静轴把工况平移膨胀推高至 `62.6`（实测 `60.2`），导致未适配 $\mathrm{pAUC}_{0.1}$ 从 `1.000` 骤跌至 **`0.696`**。

面对跨工况偏移（DCASE 2024–2025 First-Shot），仅用 `16` 条目标域正常样本估计目标中心 $\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}$ 并取源/目标双中心最小马氏距离即可消除平移偏置：

$$d_{\mathrm{adapt}}^2(\mathbf{z}) = \min\!\Bigl(d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}),\;\; d_M^2(\mathbf{z};\,\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}, \boldsymbol{\Sigma}_{\mathrm{src}})\Bigr) \tag{20-15}$$

其中 $\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}$ 为少量目标域正常样本估计出的新工况中心（共享源域协方差 $\boldsymbol{\Sigma}_{\mathrm{src}}$），取两中心距离较小值可同步兼容旧工况与新工况。在 `E20-11` 中，仅 `16` 条目标域正常样本即把混合工况 $\mathrm{pAUC}_{0.1}$ 拉回 **`0.9997`**（PCA-AE AUC 回升至 `1.000`）。针对车间邻机强突噪，**DCASE 2026 噪声感知赛道**（`2606.01578`）引入近场目标麦加远场参考麦双通道录音（代表骨干 `NA-BEATs` 取得 `70.2%` 调和均值），`E20-11` 的双麦参考抵消也将强突噪下崩溃的单麦 $\mathrm{pAUC}_{0.1}$（`0.543`）救回 **`0.994`**（须防本机故障声串入参考麦引起对消）。

![图82b DCASE 2025 轴承工况域偏移与 16 样本双中心适配及 DCASE 2026 双麦空间抵消 pAUC 对比](../figures/fig82b_ch18_industrial_dcase_shift.png)

**图 82b** 总结了工业声学落地口诀：少样本双中心适配专治“机器自身换工况”（左图），远场双麦参考抵消专治“车间环境突降强噪”（右图）。

> **即学即听 20-B `[真实实测 + 真实母源衍生对照]`：野生夜莺混叠折叠与 CWRU 轴承故障实测（试听前请调低音量）**
>
> 对比第 1、4、5 行感受 `8 kHz` 无抗混叠降采把清亮高频鸟鸣倒折成诡异低频幽灵音；对比第 2、3、6、7 行听辨健康轴承与外圈故障轴承每秒 `107.3` 下的细密金属哒哒冲击声：
>
> | 试听音频（`16 kHz`） | 来源与口径 | 核心量化与听觉观察 |
> |---|---|---|
> | [`bio_birdsong_real.wav`](../assets/audio/real_voice/downloaded/bio_birdsong_real.wav) | 真实野生夜莺（CC0） | 频谱质心 `4,235 Hz`，`4–8 kHz` 能量占 `62.7%` |
> | [`ind_machine_healthy_real.wav`](../assets/audio/real_voice/downloaded/ind_machine_healthy_real.wav) | 真实 CWRU `97.mat`（健康） | `1,796 RPM` 平稳运转：$\kappa_{\mathrm{raw}} = \mathbf{2.79}$，RMS `0.073 g` |
> | [`ind_machine_fault_real.wav`](../assets/audio/real_voice/downloaded/ind_machine_fault_real.wav) | 真实 CWRU `135.mat`（外圈故障） | $\kappa_{\mathrm{raw}} = \mathbf{6.73}$，包络主峰 **`107.8 Hz`** 命中 `BPFO = 107.3 Hz` |
> | [`ch19_birdsong_fm_chirp.wav`](../codes/chapters/ch19/audio/ch19_birdsong_fm_chirp.wav) | 夜莺衍生 · 宽带原声（增益 `1.0`） | `4 kHz+` 能量占 **`90.0%`**，清脆调频扫频完整保留 |
> | [`ch19_birdsong_aliased_8k.wav`](../codes/chapters/ch19/audio/ch19_birdsong_aliased_8k.wav) | 夜莺衍生 · `8 kHz` 无滤降采 | `4 kHz+` 能量归 **`0.0%`**，高频鸟鸣折为低频假降调音 |
> | [`ch19_bearing_healthy.wav`](../codes/chapters/ch19/audio/ch19_bearing_healthy.wav) | CWRU `97.mat` 衍生（增益 `1.037`） | BPFO 1× SNR `8.0 dB`、$\kappa_{\mathrm{ex}} = -0.20$ |
> | [`ch19_bearing_fault_bpfo.wav`](../codes/chapters/ch19/audio/ch19_bearing_fault_bpfo.wav) | CWRU `135.mat` 衍生（增益 `1.037`） | BPFO 1× SNR 飙至 **`52.0 dB`**、$\kappa_{\mathrm{ex}} = +3.70$ |

<a name="sec-20-3-5"></a>

### 20.3.5 生物与工业声学科研入门地图及失效边界

生态与工业方向的代表模型（`Perch 2.0`、`DolphinGemma`、`animal2vec`、`BirdMAE`、`AVEX`、`NatureLM-audio`、`DCASE NA-BEATs`、`FD-LLM / AeroGPT`）完整参数表与许可清册均已归口[生态与合规总库](../site/ecosystem.html#tab-repos)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)。科研入门可按两条实践路径展开并守住三条底线：

- **宽带生物声学路径**：先熟悉 `BirdSet` 与 `BEANS-Next` 远场多物种评测口径，前端务必配 `>= 32 kHz` 采样率与逐通道能量归一化（PCEN）压制风噪，避免套用 `16 kHz / 80-Mel` 窄带语音前端；跨类群少样本迁移优先选细粒度大物种预训练编码器。
- **工业旋转机械路径**：先在 `CWRU` 公开振动集上用希尔伯特包络核验 `BPFO` 物理主峰，再切入 `DCASE Task 2` 无监督异常声基准；产线部署不应单靠单源域协方差硬跑，须结合少样本双中心适配与远场参考麦抑噪。

下表把生物声学与工业异常检测最容易忽略的前端参数一次性对齐，便于从常规语音模型迁移时直接核对：

| 前端配置项 | 常规语音默认值 | 野外生物声学推荐配置 | 工业轴承异常检测推荐配置 |
|---|---|---|---|
| **采样率 $f_s$** | `16 kHz`（奈奎斯特 `8 kHz`） | `32～96 kHz`（防鸟鸣/鲸豚高频折叠） | `16～48 kHz`（完整覆盖 `2–10 kHz` 共振带） |
| **频谱与归一化** | `80-Mel` + 静态 CMVN | `128～256-Mel` 或线性谱 + PCEN 抑风噪 | 高频带通 + 希尔伯特包络谱 / 宽带精细梅尔 |
| **跨域适配策略** | 说话人自适应 | 细粒度大物种预训练 + 少样本原型探针 | 16 样本目标工况双中心适配 + 远场参考麦抑噪 |
| **核心验收指标** | WER / CER / UTMOS | 宏平均 mAP / 跨类群少样本准确率 | 低误报 $\mathrm{pAUC}_{0.1}$ / `1× BPFO` 包络信噪比 |

至此，全书《卷二 · 前沿扩展专题》的四篇独立进阶章节全部收官：第 17 章打破离散与单向自回归天花板，第 18 章接通物理麦克风阵列与三维空间声场，第 19 章打通多时钟视听交互与具身安全急停，第 20 章则把语音基础模型的适用边界拓展到临床无障碍、神经脑机接口与自然工业声学。读者可按自身方向进入《卷三》独立习题册动手复现，或查阅[生态与合规总库](../site/ecosystem.html#tab-sota)追踪最新开源模型与四层许可清单。

---

<a name="sec-20-4"></a>

## 20.4 全章域偏移选型总表与独立习题册

<a name="sec-20-4-1"></a>

### 20.4.1 三大跨学科域偏移选型与失效边界总表

| 域偏移轴 | 打破的语音假设 | 一句话可证伪失效边界 | 工程对策与技术路线 |
|---|---|---|---|
| **轴二：无障碍与临床** | 流利语速、`600 ms` 静音即停、硬件无偏 | `600 ms` VAD 截断 `> 70%` 口吃阻塞；`30 s` 窗切尾慢速构音障碍；设备混杂致 `> 0.85` 虚高 AUC | 句法—SED 自适应挂起（卷一第 9 章）+ 个性化适配；人/机/院三隔离 + 类内正交去混杂（卷一第 15 章） |
| **轴三：神经与构音** | 空气声压输入、可整句缓冲 | 整句 ECoG 延迟 `> 3.5 s` 阻断对话；无平滑反演放大噪声逾 `2.8×`；无门控内心言语泄密 | `10 ms` 微电极直出 / `80 ms` ECoG + 密码词隐私门控；SPARC 二阶平滑与 `4.5 Hz` Sylber 2.0 |
| **轴四：生物与工业** | 能量居 `80 Hz～8 kHz`、平稳单麦 | `80-Mel` 于 `6 kHz` 展宽 `6.7×`、`8 kHz` 折返鸟鸣；未适配工况偏移令 DCASE $\mathrm{pAUC}_{0.1} < 0.70$ | `>= 32 kHz` + `Perch 2.0 / BirdMAE`；希尔伯特包络 + 16 样本双中心适配与双麦抑噪 |

### 配套动手微玩具与独立习题册（E20-01 ～ E20-11，共 11 题）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **11 道零 GPU 分阶练习（E20-01 ～ E20-11）**收录于《卷三》配套习题册。
>
- **跨章复用微玩具（第 3 章 `toy03`，非本章专属）**：运行 `.venv/bin/python scripts/omni_lab.py toy 03` 仅用于跨章体验声学基频失真与四声量化塌缩（支持 `--in your_voice.wav`；附加 `--student` 时校验第 3 章 `E03-03` VQ-STE 填空）。本章无障碍、脑机与工业声学实测请直接试听上方专属 WAV 并运行下方 `check ch20`。
- **打开本章完整习题与分步解析**：[第 20 章 · 扩展专题 Ⅳ（跨学科选修）：无障碍临床病理、神经脑机语音与生物工业声学 · 配套习题册（11 题）](../exercises/ex20_clinical-neuro-and-scientific-acoustics.md)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E20-01` 或 `check ch20`

## 延伸阅读与核心文献

1. **无障碍语音与临床健康声学**：Project Euphonia (`arXiv:2409.09190`); UIUC SAP (`arXiv:2507.22047`); Google HeAR (`arXiv:2403.02522`); OPERA (`arXiv:2406.16148`); RespLLM (`arXiv:2410.05361`); Bridge2AI-Voice & MARVEL (`arXiv:2508.20717`); Coppock et al. (2024), *Nature Machine Intelligence*, 6, 229–242.
2. **神经脑机语音与构音编码**：Willett et al. (*Nature* 2023); Metzger et al. (*Nature* 2023); Card et al. (*NEJM* 2024); Littlejohn et al. (*Nature Neuroscience* 2025); Wairagkar et al. (*Nature* 2025, `doi:10.1038/s41586-025-09127-3`); Kunz et al. (*Cell* 2025, `doi:10.1016/j.cell.2025.06.015`); SPARC (`arXiv:2406.12998`); Sylber / 2.0 (`arXiv:2410.07168`, `2601.22306`).
3. **生物声学与工业异常声检测**：BirdSet (`arXiv:2403.10380`); animal2vec (`arXiv:2406.01253`); NatureLM-audio (`arXiv:2411.07186`); BirdMAE (`arXiv:2504.12880`); Google Perch 2.0 (`arXiv:2508.04665`, `2512.03219`); AVEX (`arXiv:2508.11845`); DCASE Task 2 (`arXiv:2406.07250`, `2506.10097`, `2606.01578`); CWRU Bearing Data Center (`97.mat` & `135.mat`); 完整支柱清册与许可详见[生态与合规总库](../site/ecosystem.html#tab-repos)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3).
