# 第 19 章 扩展专题 Ⅴ（跨学科选修）：无障碍临床病理、神经脑机语音与生物工业声学

🌐 **简体中文** ｜ [English](../chapters_en/19_clinical-neuro-and-scientific-acoustics.md)

> **`[★★ 跨学科科学声学选修]` 与核心主线分工提示**：原专题中的中文工程师核心必读模块——**声调语言低码率 $f_0$ 坍塌与 `ToneUnit` 保调量化**已前移归入 **[第 3 章 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4)**（图 80，`E03-19..20`），**中英句内语码转换 BPE 膨胀与帧级 LAL 对齐**已前移归入 **[第 5 章 §5.2.5](05_asr-translation-speaker.md#sec-5-2-5)**（图 80b，`E05-19..20`）。本章纯粹聚焦打破“流利青年成人空气可听语音”温室假设的**三大跨学科科学声学前沿**：（1）无障碍口吃/构音障碍与临床呼吸听诊去混杂；（2）侵入式皮层脑电（ECoG）与 SPARC 构音运动学神经语音假体；（3）高频鸟鸣超声生物声学与 DCASE 工业旋转轴承故障检测。

![图138 打破洁净成人语音 Tokenizer 归纳偏置的四条正交域偏移轴全景](../figures/fig138_concept_four_domain_shift_axes.png)

读图 138 把握跨学科声学迁移的物理诊断铁律：任何语音基础模型的跨界上限，取决于采样率 $f_s$、滤波频带、端点挂起窗与物理传感器载体是否同构——默认 `600 ms` VAD 会误截口吃静默阻塞，整句缓冲会令脑机语音失去对话交互感，而 `16 kHz / 80-Mel` 语音前端则会直接混叠高频鸟鸣并抹平轴承外圈冲击包络。本章包含 11 道零 GPU 实验（[`chapter19_experiments.py`](../codes/chapters/ch19/chapter19_experiments.py)）与配套合成试听 WAV（[`generate_ch19_audio.py`](../codes/chapters/ch19/examples/generate_ch19_audio.py)）。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 口吃自适应端点挂起、构音障碍 VSA 塌缩与临床设备混杂审计（[§19.1](#sec-19-1)） | 式 (19-1) ～ 式 (19-5) | 图 138、图 81 | [`E19-01`](#e19-01) ～ [`E19-04`](#e19-04) |
| 皮层脑机语音神经假体（ECoG/微电极）、肌电无声语音与构音反演（[§19.2](#sec-19-2)） | 式 (19-6) ～ 式 (19-10) | 图 139 | [`E19-05`](#e19-05) ～ [`E19-07`](#e19-07) |
| 野外被动生物声学监测与工业旋转机械无监督异常声检测（[§19.3](#sec-19-3)） | 式 (19-11) ～ 式 (19-15) | 图 82、图 82b | [`E19-08`](#e19-08) ～ [`E19-11`](#e19-11) |

---

<a name="sec-19-1"></a>

## 19.1 域偏移轴二：无障碍非典型语音、口吃/构音障碍与临床声学生物标志物

即使语音完全是标准普通话或英语，如果说话人患有口吃（Stuttering）、由帕金森病/肌萎缩侧索硬化（ALS）/脑卒中/脑瘫引发的构音障碍（Dysarthria）、听障言语，或是处于声道尚未发育完全的儿童期与声带老化的高龄期，面向“流利青年成人”调校的语音识别与实时 Voice Agent 依然会发生系统性失灵。沿着同一生理声学轴再向前推进一步，人类非语言发声（咳嗽、呼吸、心肺听诊）又引出了备受瞩目却陷阱密布的临床健康声学基础模型。

<a name="sec-19-1-1"></a>

### 19.1.1 物理与交互直觉：默认 VAD 与成人流利假设如何把特殊群体拒之门外

回顾第 11 章讨论的全双工轮次切换机制：人类流利对话的轮次间隔平均仅约 $200\ \mathrm{ms}$，因此生产级 Voice Agent 往往把静音端点检测（VAD / EOT）的宽容挂起时间（Hangover）设定在 **$500\sim 800\ \mathrm{ms}$**，以追求极致的响应速度。

然而，对一位存在**静默阻塞（Silent Block）**的口吃用户而言，在爆破音脱口之前出现 $1.0\sim 2.0\ \mathrm{s}$ 的喉部紧绷停顿是极为常见的生理现象。在默认 $600\ \mathrm{ms}$ 静音阈值面前，每一次句中卡顿都会被 Voice Agent 误判为“用户已说完”，导致助手在每一句话说了一半时就粗暴插话打断，使整个语音交互彻底不可用。与此同时，音节重复与拉长音（Prolongation）还极易诱发自回归 ASR 解码器陷入无限重复循环或离奇幻觉。

对于构音障碍用户，核心声学偏移体现在两个正交维度上：其一是**舌位与下颌活动范围受限**，致使 `/a/, /i/, /u/` 等极端元音在 $(F_1, F_2)$ 共振峰平面上向中性央元音塌缩，声学边界严重模糊；其二是**语速大幅放缓**，正常人 15 秒即可说完的 35 词句子，中重度构音障碍患者可能需要超过 40 秒，直接撞破 Whisper 类编码器固定的 $30\ \mathrm{s}$ 切片窗口上限，触发无声截断或尾段幻觉。

> **跨学科物理第一课：$(F_1, F_2)$ 共振峰与口腔“元音疆域”**
> 人类口腔像一根可变形的共鸣管。第一共振峰 $F_1$ 反映**舌位高低与张口度**：嘴巴越张开、舌位越低，$F_1$ 越高，如 `/a/` 约 $730\ \mathrm{Hz}$，`/i/` 仅 $270\ \mathrm{Hz}$。第二共振峰 $F_2$ 反映**舌位前后**：舌尖越靠前，$F_2$ 越高，如 `/i/` 高达 $2290\ \mathrm{Hz}$，后元音 `/u/` 仅 $870\ \mathrm{Hz}$。因此，`/a/, /i/, /u/` 三点在 $(F_1, F_2)$ 平面上围成的“元音三角形”，直接画出了舌头在口腔里的二维可活动疆域；舌肌无力时三点向中央塌缩，不同元音便混成含糊一片。

面向上述系统性排斥，学术界与工业界推动了三项里程碑式无障碍工程：

- **Google Project Euphonia（`arXiv:2409.09190`，Jiang 等）**：累计采集超过 **150 万条非典型语音、覆盖约 3,000 名言语障碍说话人**并扩展至西/日/法/印地语，实证证明仅需针对单名用户的轻量个性化微调（10～30 分钟个人语音与纠错回流），便能在重度构音障碍场景大幅压低词错率，远胜零样本通用大模型。
- **UIUC Speech Accessibility Project（SAP）与 Interspeech 2025 挑战赛（`arXiv:2507.22047`，Zheng 等）**：联合五大科技机构构建涵盖 **5 类病因的 415 小时、524 名说话人**共享语料（携手 AImpower.org 纳入口吃数据），并将 **SemScore（语义意图保留分）** 与逐字 WER 并列评测，衡量辅助沟通中的真实意图理解。
- **口吃识别与事件检测统一 LLM（`arXiv:2505.22005`）与经典临床评测语料**：前者在 AS-70 上融合 CTC 软提示与**口吃事件检测（SED）**分支，显著压低阻塞与重复幻觉；研究端常用开放评测底座还包括 **`SEP-28k`**（`arXiv:2102.12394`，2.8 万段口吃事件标注）、构音障碍基准 **`TORGO`** 与 **`UASpeech`**、失语症语料 **`AphasiaBank`**，以及呼吸肺音基准 **`ICBHI 2017`**。

<a name="sec-19-1-2"></a>

### 19.1.2 极小手算玩具例：口吃 VAD 误截、元音三角形塌缩与临床混杂快捷学习

通过三组紧凑算例，把无障碍交互失效与临床混杂陷阱的数学骨架彻底算清。

1. **口吃静默阻塞与自适应宽容挂起手算**：假设某口吃用户句中静默阻塞时长 $T_{\mathrm{block}}$ 服从对数正态分布 $\ln T_{\mathrm{block}} \sim \mathcal{N}(6.75,\; 0.45^2)$（中位数 $e^{6.75} \approx 854\ \mathrm{ms}$）。对偏紧的 $550\ \mathrm{ms}$ 静音阈值，标准化分位数 $z = (\ln 550 - 6.75)/0.45 \approx -0.978$，右尾截断概率高达 $83.60\%$（十次卡顿逾八次会被误打断）。若结合句法未完成度 $p_{\mathrm{cont}} = 0.90$ 与 SED 紧绷置信度 $s_{\mathrm{disf}} = 0.80$ 将宽容挂起动态扩展至 $1{,}900\ \mathrm{ms}$，标准化分位数跃升至 $z = (\ln 1900 - 6.75)/0.45 \approx +1.777$，右尾截断率骤降至 **$3.78\%$**。
2. **元音三角形面积（VSA）塌缩手算**：在 $(F_1, F_2)$ 共振峰平面上取健康成人三顶点 `/a/=(730, 1090)`、`/i/=(270, 2290)`、`/u/=(300, 870)`（单位 Hz）。用二维鞋带行列式公式计算面积：
   $$\mathrm{VSA}_{\mathrm{healthy}} = \frac{1}{2}\big|270(1090 - 870) + 730(870 - 2290) + 300(2290 - 1090)\big| = \frac{1}{2}|59{,}400 - 1{,}036{,}600 + 360{,}000| = 308{,}600\ \mathrm{Hz}^2$$
   当构音障碍使三顶点收缩至 `/a/=(560, 1280)`、`/i/=(390, 1760)`、`/u/=(410, 1160)`，同一公式算得 $\mathrm{VSA}_{\mathrm{dys}} = 46{,}200\ \mathrm{Hz}^2$，可用发音辨识空间骤缩 **$85.03\%$**。
3. **临床混杂捷径（Coppock 2024 机制）极简直观例**：设医院队列中 $85\%$ 的阳性患者使用诊室麦克风 A 录音（高频衰减、底噪高），而 $85\%$ 的健康对照在家使用手机 B 录音。即使两类人的咳嗽声本身毫无病理区别，一台只识别“是不是麦克风 A”的分类器在随机拆分测试集上依然能轻松拿走接近 $0.85$ 的高 ROC-AUC；一旦换到设备均衡或设备反转的新医院，该分类器瞬间失明。

<a name="sec-19-1-3"></a>

### 19.1.3 零跳步数学推导：自适应端点保持、构音中心化比率与混杂 AUC 审计

#### 1. 口吃阻塞截断概率与句法—障碍联合自适应挂起

记静音阻塞时长 $T_{\mathrm{block}} > 0$ 服从对数正态分布 $\ln T_{\mathrm{block}} \sim \mathcal{N}(\mu_{\ln}, \sigma_{\ln}^2)$——物理停顿必然为正且具有显著右偏长尾，多数卡顿落在 $0.5\sim 1.2\ \mathrm{s}$，少数可延伸至 $2\ \mathrm{s}$ 以上。

令标准化分位数 $z = (\ln T_{\mathrm{hang}} - \mu_{\ln}) / \sigma_{\ln}$，由互补误差函数 $\operatorname{erfc}(u) = \frac{2}{\sqrt{\pi}}\int_u^\infty e^{-v^2}\,\mathrm{d}v$ 与标准正态尾概率的关系 $1 - \Phi(z) = \frac{1}{2}\operatorname{erfc}(z / \sqrt{2})$，对任意固定阈值 $T_{\mathrm{hang}} > 0$，过早打断的解析概率为：

$$P\bigl(T_{\mathrm{block}} > T_{\mathrm{hang}}\bigr) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln T_{\mathrm{hang}} - \mu_{\ln}}{\sqrt{2}\,\sigma_{\ln}}\right) \tag{19-1}$$

若一味将所有场景的全局挂起时间硬改为 $2{,}000\ \mathrm{ms}$，流利对话的轮次延迟又会难以忍受。合理做法是构造**语义—障碍门控自适应挂起策略**：在流式解码前缀 $y_{1:t}$ 上联合估计语义未完结概率 $p_{\mathrm{cont}}(y_{1:t}) \in [0, 1]$ 与前端 SED 检出的口吃紧绷/延长分 $s_{\mathrm{disf}} \in [0, 1]$：

$$T_{\mathrm{hang}}^{\mathrm{adapt}} = T_{\mathrm{base}} + \Delta T_{\mathrm{max}}\cdot \operatorname{clip}\!\Bigl(p_{\mathrm{cont}}(y_{1:t})\bigl(1 + \alpha_{\mathrm{sed}}\,s_{\mathrm{disf}}\bigr),\; 0,\; 1\Bigr) \tag{19-2}$$

**退化极限自检**：当用户流利说完完整句子到达自然轮次边界时，$p_{\mathrm{cont}} \to 0$，式 `(19-2)` 自动收缩回基础响应阈值 $T_{\mathrm{base}}$（实验 `E19-01` 中流利句尾仅 $670.0\ \mathrm{ms}$）。

当用户在句中出现高未完结度并伴随阻塞征兆时，门控平滑打开至 $T_{\mathrm{base}} + \Delta T_{\mathrm{max}} = 2{,}000\ \mathrm{ms}$。实验 `E19-01` 显示，该机制将 200 次口吃阻塞的实测误截率从 **$75.0\%$** 压低至 **$4.5\%$**，成功挽救了 **$94.0\%$** 的过早打断。

#### 2. 构音障碍元音空间面积与中心化比率（VSA / FCR）

给定 `/a/, /i/, /u/` 三个锚点元音的一、二共振峰坐标 $(F_{1a}, F_{2a}), (F_{1i}, F_{2i}), (F_{1u}, F_{2u})$，定义**元音空间面积（VSA）**与对说话人声道长度更稳健的无量纲**共振峰中心化比率（Formant Centralization Ratio, FCR）**：

$$\mathrm{VSA} = \frac{1}{2}\Big|F_{1i}(F_{2a}-F_{2u}) + F_{1a}(F_{2u}-F_{2i}) + F_{1u}(F_{2i}-F_{2a})\Big|, \qquad \mathrm{FCR} = \frac{F_{2u} + F_{2a} + F_{1i} + F_{1u}}{F_{2i} + F_{1a}} \tag{19-3}$$

为何 FCR 把这四个频率放进分子、那两个放进分母？当构音肌群无力令元音向口腔中央塌缩时，原本偏低的四个极端值（$F_{2u}, F_{2a}, F_{1i}, F_{1u}$）齐齐升高，而原本最高的两个极端值（$F_{2i}, F_{1a}$）齐齐降低——分子升、分母降，把退化信号成倍放大，且分子分母同为频率量纲，自动抵消男女老幼声道长度的比例缩放。

**退化极限自检**：随着构音肌群无力加重，三个元音的舌位向中性央元音 $(F_1^*, F_2^*)$ 退化。此时式 `(19-3)` 分子中三组差值全趋于零，故 $\mathrm{VSA} \to 0$，同时 $\mathrm{FCR} \to (2 F_2^* + 2 F_1^*)/(F_2^* + F_1^*) = 2.0$。

实验 `E19-02` 核算了健康人（$\mathrm{FCR} = 0.8377$）向中重度构音障碍（$\mathrm{FCR} = 1.3418$）的恶化轨迹，并验证 35 词句子在 $48\ \mathrm{WPM}$ 慢语速下长达 $43.75\ \mathrm{s}$，致使 Whisper 固定 $30\ \mathrm{s}$ 窗口直接截断 **$31.43\%$** 的尾部内容。

#### 3. 临床声学分类器的混杂分解与精确 ROC-AUC 审计

设每条临床录音提取的特征 $\mathbf{x} = [\mathbf{z}_{\mathrm{bio}};\; \mathbf{z}_{\mathrm{dev}}] \in \mathbb{R}^{D}$ 同时包含微弱的真实生理生物标志物 $\mathbf{z}_{\mathrm{bio}}$（效应量 $\delta_{\mathrm{bio}}$）与强烈的设备/信噪比特征 $\mathbf{z}_{\mathrm{dev}}$，其硬件偏移满足 $\delta_{\mathrm{dev}} \gg \delta_{\mathrm{bio}}$。

记真实疾病标签为 $y \in \{0, 1\}$，设备或站点标签为 $d \in \{0, 1\}$。在存在招募或硬件偏置的训练与随机测试集中，有 $P(d = 1 \mid y = 1) = \rho_{\mathrm{conf}} > 0.5$ 且 $P(d = 1 \mid y = 0) = 1 - \rho_{\mathrm{conf}}$。对任意打分头 $s(\mathbf{x}) = \mathbf{w}^\top \mathbf{x} - b$，其精确 ROC-AUC 等于曼—惠特尼成对排序概率：

$$\mathrm{AUC}(s;\, y) = \frac{1}{N_+ N_-}\sum_{i:\,y_i=1}\sum_{j:\,y_j=0}\Bigl(\mathbb{I}\bigl[s(\mathbf{x}_i) > s(\mathbf{x}_j)\bigr] + \frac{1}{2}\mathbb{I}\bigl[s(\mathbf{x}_i) = s(\mathbf{x}_j)\bigr]\Bigr) \tag{19-4}$$

记列去均值后的训练特征矩阵为 $\mathbf{X}_c$。在混杂训练集上以正则最小二乘拟合 $\mathbf{w}_{\mathrm{naive}} = (\mathbf{X}_c^\top \mathbf{X}_c + \lambda \mathbf{I})^{-1}\mathbf{X}_c^\top (2\mathbf{y} - \mathbf{1})$ 时，因 $\delta_{\mathrm{dev}} \gg \delta_{\mathrm{bio}}$，权重能量几乎全部倾斜至 $\mathbf{z}_{\mathrm{dev}}$ 子空间。

为消除设备捷径，必须在**同病种内部**分别求设备均值差再平均，得到类内设备偏移方向 $\hat{\mathbf{u}}_{\mathrm{dev}}$，再构造正交投影矩阵 $\mathbf{P}_\perp = \mathbf{I} - \hat{\mathbf{u}}_{\mathrm{dev}}\hat{\mathbf{u}}_{\mathrm{dev}}^\top$ 剔除设备方向。如果跨病种直接拿全部设备 A 均值减设备 B 均值，由于 $d$ 与 $y$ 高度绑定，会把真实的病理方向 $\mathbf{z}_{\mathrm{bio}}$ 也一并投影擦除：

$$\mathbf{v}_{\mathrm{within}} = \frac{1}{2}\sum_{c \in \{0, 1\}}\bigl(\boldsymbol{\mu}_{d=1,y=c} - \boldsymbol{\mu}_{d=0,y=c}\bigr), \qquad \hat{\mathbf{u}}_{\mathrm{dev}} = \frac{\mathbf{v}_{\mathrm{within}}}{\|\mathbf{v}_{\mathrm{within}}\|_2}, \qquad \tilde{\mathbf{x}} = \mathbf{P}_\perp \mathbf{x} \tag{19-5}$$

实验 `E19-03` 复现了这一完整链条：当 $\rho_{\mathrm{conf}} = 0.90$、$\delta_{\mathrm{dev}} = 3.2$、$\delta_{\mathrm{bio}} = 0.55$ 时，朴素分类器在随机划分测试集上取得耀眼的虚假 **$\mathrm{AUC} = 0.8646$**，但其对设备标签本身的泄漏检测 AUC 高达 **$0.9850$**。

一旦移至设备均衡去混杂测试集，其 AUC 立刻跌至 **$0.4786$**，移至设备反转的新站点更跌至 **$0.1067$**。反观经式 `(19-5)` 去混杂正交投影后训练的分类器，虽然随机混杂集分数（$0.534$）与设备泄漏分数（$0.576$）因失去捷径而大幅回落，却在设备均衡（$0.5879$）与设备反转（$0.5559$）站点上均稳健守住了真实生理信号下限。

![图81 口吃静默阻塞触发默认 VAD 提前打断与自适应救援曲线及临床声学混杂因素导致的虚高 AUC 对比](../figures/fig81_ch18_stutter_vad_and_clinical_confound.png)

**三步读图 81**：

1. 先看左图 `(a)`（对应 `E19-01`）：左轴蓝色直方图呈现中位 $854\ \mathrm{ms}$ 的对数正态阻塞分布，右轴锈红曲线为理论误截断率——红虚线处的默认 $600\ \mathrm{ms}$ VAD 误截高达 $75.0\%$；若单纯延至 $1{,}500\ \mathrm{ms}$，曲线仍留存约 $8.2\%$ 截断风险；绿点划线处的自适应无障碍 EOT（均 $1{,}989\ \mathrm{ms}$）将误截压至 $4.5\%$（救援 $94.0\%$）。
2. 再看右图 `(b)`（对应 `E19-03`）：以虚线 $\mathrm{AUC} = 0.50$ 为随机基准对比四组柱子，锈红朴素模型在左侧混杂集（$0.865$）与设备泄漏（$0.985$）虚高，换到右侧均衡（$0.479$）与反转新医院（$0.107$）瞬间崩塌。
3. 最后留意四根斜纹青绿柱：正交投影在随机集降回 $0.534$（剪断麦克风捷径），却在反转新医院稳守 $0.556$，印证了去混杂的真实泛化价值。

> **试听对比（Groups B & C 机制验证合成音频，各组内共享导出增益，请先调低音量，勿开自动播放）**：以下四段 $16\ \mathrm{kHz}$ 音频均为纯 NumPy 确定性合成（不含任何真实患者录音）。需要说明的是，Group C 经听觉安全响度校准（共享增益 `0.9171`），将干咳（$-23.89\ \mathrm{dBFS}$）与呼气哮鸣（$-19.67\ \mathrm{dBFS}$）的 RMS 差值控制在仅 **`4.22 dB`** 的安全窗内，避免耳机连续试听时突发响度惊吓；另注本章与 `E19-04`/`E19-10` 统一采用**超额峰度** $\kappa - 3$（标准高斯为 $0.0$），与第 18 章式 `(18-18)` 的原始峰度（高斯为 $3.0$）相差常数 $3$。
>
> | 音频文件 | 组别与共享增益 | RMS / Peak (dBFS) | 关键时间戳、量化特征与听觉观察要点 |
> |---|---|---|---|
> | [`ch19_stutter_block_prolong.wav`](../codes/chapters/ch19/audio/ch19_stutter_block_prolong.wav) | 轴二无障碍 (`0.4516`) | $-23.83$ / $-6.34$ | `0.06–0.46 s` 起音后进入 **`0.46–1.71 s`（$1.25\ \mathrm{s}$）静默阻塞**（$-60.10\ \mathrm{dBFS}$），`1.71–2.50 s` 出现擦音与元音延长 |
> | [`ch19_dysarthric_slurred.wav`](../codes/chapters/ch19/audio/ch19_dysarthric_slurred.wav) | 轴二无障碍 (`0.4516`) | $-17.83$ / $-1.41$ | 全程 `0.12–2.44 s` 语速迟缓、共振峰向中性央元音收拢、基频单调并伴约 $5\ \mathrm{Hz}$ 轻度气声震颤 |
> | [`ch19_respiratory_dry_cough.wav`](../codes/chapters/ch19/audio/ch19_respiratory_dry_cough.wav) | 轴二呼吸机制 (`0.9171`) | $-23.89$ / $-1.41$ | `0.14 / 0.90 / 1.66 s` 三次短促干咳爆发：超额峰度 **$33.25$**、波峰因数 $13.30$、宽带谱平坦度 **$0.4535$**（见 `E19-04`） |
> | [`ch19_respiratory_wheeze.wav`](../codes/chapters/ch19/audio/ch19_respiratory_wheeze.wav) | 轴二呼吸机制 (`0.9171`) | $-19.67$ / $-11.91$ | `0.16–2.40 s` 连续呼气期约 $450\ \mathrm{Hz}$ 窄带单音哮鸣（与干咳仅差 `4.22 dB`）：超额峰度 **$-0.45$**、窄带峰中比 **$75.66\ \mathrm{dB}$** |
>
> **盲听自测**：试听 `ch19_stutter_block_prolong.wav` 时在心中默数 `0.46 s` 之后的静音时长——如果在 `0.6 s` 就抢话会打断哪一时刻才脱口的延长音？再对比干咳与哮鸣，体会“瞬态宽带冲击（高峰度）”与“持续窄带哨音（高峰中比）”的听觉分界。

<a name="sec-19-1-4"></a>

### 19.1.4 临床与呼吸健康声学基础模型前沿

与语音模型一样，掩码自编码器（MAE）、自监督对比预训练与音频—大语言模型融合也在 2024～2025 年迅速进入咳嗽、呼吸、心音图（PCG）与临床嗓音生物标志物领域：

| 模型或基准计划 | 年份与核验出处 | 预训练数据与骨干架构 | 临床研究目标与核心工程启发 |
|---|---|---|---|
| **Audio-MAE** | 2022, `arXiv:2207.06405` | 80% 高掩码率频谱图 ViT 掩码自编码器（NeurIPS 2022） | 奠定非语言健康与通用环境声频谱 MAE 范式，是 Google `HeAR` 等临床编码器的直接架构先驱 |
| **Google HeAR** | 2024, `arXiv:2403.02522` | ViT MAE，预训练于 **3.13 亿段** 2 秒非语言健康发声（咳嗽、呼吸、清嗓） | 面向结核病、肺功能等少标注呼吸筛查；许可暗礁 `L25`：代码 Apache-2.0，权重受 **HAI-DEF**（健康 AI 开发者基础条款）门控 |
| **OPERA** | 2024, `arXiv:2406.16148` | 开源预训练与统一评测套件（`OPERA-CT/CE/GT`），含 `ICBHI 2017` 等 **13.6 万条（440 h）** 呼吸音频 | 首次建立跨 19+ 项呼吸健康任务的可复现开放基准，降低临床声学研究门槛 |
| **RespLLM** | 2024, `arXiv:2410.05361` | 跨模态注意力＋指令微调临床音频 LLM，联合输入呼吸音频与患者人口学/症状病史 | 实证揭示**纯音频单独输入明显弱于“音频＋临床上下文”多模态联合推理** |
| **心肺声学基础模型探针** | 2025, `arXiv:2504.18004` / `2505.20745` | 在心音图（PCG）与肺部听诊上系统探测 HuBERT、wav2vec 2.0、WavLM、Whisper 等语音基础模型 | 定位哪些隐藏层最完整地保留心率周期、心脏杂音与哮鸣/湿啰音等心肺声学线索 |
| **Bridge2AI-Voice & MARVEL** | 2025, `arXiv:2508.20717` | NIH 多中心临床嗓音—电子病历联合数据集；`MARVEL` 多任务主干仅在派生声学特征上运行 | 探索神经、呼吸与嗓音病变联合筛查，通过**不传输原始语音波形**从架构层面降低隐私风险 |
| **ElevenLabs Scribe v3 Live Medical** | 2026（闭源商业 API） | 90+ 语种实时/批处理转写，带词级时间戳、说话人分离、非语音事件标定与临床医学专版 | 工业界医疗问诊记录与专有术语转写标杆，须评估 BAA（HIPAA 商业伙伴协议）合规与端侧脱敏需求 |

> **科学严谨性与医疗合规警示盒（Coppock 等 2024 混杂审计与非诊断声明）**：
>
> 1. **“聪明汉斯”混杂快捷学习陷阱（Coppock 等，*Nature Machine Intelligence*, 2024）**：对英国政府逾 **67,000 条**真实人群录音的大规模审计表明，此前文献中广受赞誉的 $>85\%$ AUC 咳嗽新冠分类器大多学到了**招募偏置、自报症状混杂、环境背景噪声与智能手机麦克风硬件指纹**，而非真正的呼吸道病毒声学病理特征。一旦严格控制上述混杂变量，音频分类器的筛查性能反而不如简单的症状问询表。任何临床声学研发都须强制执行**说话人隔离（Subject-Disjoint）、设备隔离（Device-Disjoint）与医疗机构隔离（Site-Disjoint）**测试划分，使用式 `(19-4)` 与 `(19-5)` 审计嵌入特征对设备/噪声的可预测性，并始终以非音频临床基线作对照。
> 2. **双重生物识别隐私边界（PII + PHI）**：原始人类语音乃至短促的咳嗽与呼吸声，同时具备**声纹身份重识别能力（PII）**与**受保护健康状态敏感属性（PHI）**，双重触及美国 HIPAA 与欧盟 GDPR 生物特征条款（合规与声纹脱敏机制详见第 17 章 §17.5）。工程系统应优先在端侧提取不可逆嵌入或采用 MARVEL 式的派生特征接口，避免云端明文留存原始呼吸录音。
> 3. **明确非诊断免责与 FDA SaMD 监管底线**：本章介绍的全部临床声学模型、统计探针与零 GPU 仿真代码**仅限学术研究、教学机理演示与早期筛查辅助探索，不构成任何医疗诊断、治疗建议或临床决策依据，不得替代执业医师的正式检查与诊断**。任何试图进入临床实践的产品均须通过医疗器械软件（如 FDA SaMD 与预设变更控制计划 PCCP）的多中心前瞻性临床试验、跨年龄/性别/口音/手机型号校准与监管审批，且应明确限定在临床医生辅助分诊定位之内。

<a name="sec-19-1-5"></a>

### 19.1.5 失效边界

> **本节失效边界**：固定 $500\sim 800\ \mathrm{ms}$ 静音阈值的常规 Voice Agent 在面对句中静默阻塞超过 $1\ \mathrm{s}$ 的口吃说话人时，误打断率可超过 $70\%$；固定 $30\ \mathrm{s}$ 编码窗口在语速低于 $60\ \mathrm{WPM}$ 的构音障碍长句中会直接截断尾部语义；而在临床呼吸音频建模中，只要训练与测试未严格隔离说话人、麦克风硬件与采集医院，超过 $0.85$ 的随机划分 AUC 往往反映的是设备混杂捷径而非真实病理规律。

---

<a name="sec-19-2"></a>

## 19.2 `[★★ 进阶选读]` 域偏移轴三：神经/无声语音解码与构音运动学编码

> **明确范围边界说明**：本节仅从信号处理、延迟建模与表征编码视角剖析神经/无声语音解码与构音运动学压缩原理，不涉及神经外科电极植入手术方案或临床医疗器械操作规程。

前两条轴处理的仍是空气传播的声压波形。如果发声通道因重度瘫痪或 ALS 受损，或在嘈杂机舱、私密办公区需要“默读无声交互”，输入信号就会发生彻底的物理载体偏移——从声压变成**大脑运动皮层神经电信号（ECoG / 皮层内微电极 / MEG / EEG）**或**面部与颈部构音肌肉的表面肌电（sEMG）**。奇妙的是，理解生物电语音解码的一把关键钥匙，恰恰在于反问一个经典声学问题：**为什么人类语音可以被压缩到远低于原始声学熵的极低码率而不失可懂度？**

<a name="sec-19-2-1"></a>

### 19.2.1 物理与信息论直觉：构音器官的 5～15 Hz 带宽与脑机语音的因果延迟墙

声压波形以每秒数万次的高频振荡充满空气，但其背后的物理发声引擎——舌尖、舌面、舌背、上下唇、下颌、软腭与声门——是一套受肌肉质量与惯性严格约束的**低维平滑物理动力学系统**。人类说话时，这些构音器官的机械运动轨迹带宽被天然限制在 **$5\sim 15\ \mathrm{Hz}$** 之内。声学波形的高频细节，本质上只是低频缓慢变化的声道几何形状调制声带激励或湍流噪声所产生的次生结果。

> **跨学科物理第一课：五类神经与无声语音信号载体速览**
>
> | 信号载体 | 传感器放置位置 | 侵入性 | 空间分辨率与信噪比 | 典型交互边界 |
> |---|---|---|---|---|
> | **皮层内微电极** | 植入运动皮层内部 | 有创开颅 | 极高（单神经元脉冲） | 支持 12.5 万词实时脑机解码 |
> | **高密度 ECoG** | 贴附于大脑皮层表面 | 有创开颅 | 高（毫米级皮层局部电位） | `80 ms` 流式发声首包 `~210 ms` |
> | **脑磁图（MEG）** | 头部外部超导磁屏蔽罩 | 无创 | 中高（不受颅骨电导衰减） | 打字式开放词表 MEG 平均 CER `32%`（最优 `19%`） |
> | **头皮脑电（EEG）** | 贴附于头皮外部 | 无创 | 低（颅骨低通与容积传导） | 成本最低，开放词表 CER 约 `67%` |
> | **表面肌电（sEMG）** | 贴附于面部与颈部皮肤 | 无创 | 中高（直测构音肌群电势） | 适于无声口型交互，怕出汗位移 |

这一物理事实直接连接了神经语音接口与下一代超低码率语音编码器两条前沿支线：

- **两条路线的共同原点（2023）**：Willett 等（*Nature* 620, 1031–1036, 2023）以 `doi:10.1038/s41586-023-06377-x` 存档在皮层内微电极上把瘫痪受试者的意图语音解码到 **62 词/分**，确立了"高信噪比单神经元 → 大词表文本"路线；同期的 Metzger 等（*Nature* 620, 1037–1046, 2023）以 `doi:10.1038/s41586-023-06443-4` 存档用高密度 ECoG 达到 **78 词/分**，并同时驱动口型与表情的数字人。两篇工作把"微电极 vs ECoG"作为后续所有神经语音系统必须交代的坐标原点，也给出了本节的速率参照。
- **有创神经假体突破流式延迟墙**：Card 等（*NEJM*, 2024）在重度 ALS 患者运动皮层植入微电极阵列，仅需约 $30\ \mathrm{min}$ 校准即支持 **125,000 词大词表、约 $32\ \mathrm{WPM}$** 的高精度文本解码。然而，早期脑机语音合成往往需要等待整句说完才能输出声音，带来长达数秒的交互停滞。2025 年，Littlejohn、Anumanchipalli、Chang 等（*Nature Neuroscience*, 2025）在高密度皮层脑电（ECoG）上引入**循环神经换能器（Recurrent Neural Transducer）**，以 **$80\ \mathrm{ms}$ 因果增量**把意图言语实时流式解码为连续、大词表、个性化的合成语音，首次将脑机发声延迟压入 **1 秒以内**，彻底打通了实时自然对话的可能。
- **无创脑磁/脑电与共享因果子空间**：Meta 团队 d'Ascoli 等（`arXiv:2412.17829`）在 **723 名受试者、逾 500 万词**的无创记录上验证了跨人群对数线性缩放规律，并证实 MEG 信息密度远高于头皮 EEG；随后 Lévy 等（`2502.17480`）的 Brain2Qwerty v1 打字式脑转文模型在 MEG 上取得平均 CER $32\%$（最优 $19\%$），EEG 为 $67\%$；Zhang 等（`2608.18114`）的 Brain2Qwerty v2 自然句解码（仅 MEG，9 名受试者）报告平均 WER $39\%$（最优 $22\%$），与 v1 的 CER 口径不同。2026 年的机理可解释性研究（`2602.01247`、`2609.31992`）进一步借跨模式激活修补证明，**有声朗读、无声口型默念与纯想象言语共享紧凑的连续因果流形**。
- **表面肌电（sEMG）无声语音接口**：相比头皮 EEG，贴附于面部和颈部的 sEMG 传感器无需开颅，却能以高得多的信噪比捕捉无声口型运动时的肌肉电势。**`emg2speech`**（Gowda 等，`2510.23969`）直接把 sEMG 映射到自监督语音表征（S3）实现端到端无声语音合成（已在 ALS 受试者上验证）；**`EMG-to-Speech with Fewer Channels`**（`2602.06460`）通过预训练期随机通道丢弃让极简穿戴阵列保持清晰可懂度；`arXiv:2603.11877` 则系统梳理了大语言模型如何借潜语义对齐弥补肌电信号稀疏性。
- **从构音物理出发的语音编码（SPARC 与 Sylber 2.0）**：UC Berkeley 团队提出的 **SPARC**（Cho 等，`arXiv:2406.12998`，*IEEE JSTSP* 2024）直接从原始语音反演 **12 路类似电磁构音仪（EMA）的物理声道运动轨迹**（$50\ \mathrm{Hz}$）外加 **2 路主声源特征**（基频与响度，合共 14 维标准构音特征，另可附周期性辅助声源）与解耦说话人嵌入，再用构音声码器零样本跨说话人、跨语种高保真重建语音。紧随其后的 **Sylber**（`2410.07168`）与 **Sylber 2.0**（`2601.22306`）进一步将构音平滑归纳偏置推进至**约 $4\sim 5\ \mathrm{Hz}$ 的音节级速率**，在不牺牲发音连贯性的前提下把语音 token 序列压缩了一个数量级。

<a name="sec-19-2-2"></a>

### 19.2.2 极小手算玩具例：80 ms 流式 ECoG 延迟预算与 SPARC/Sylber 速率对比

先用三组简洁算例把握本节的延迟、正则反演与码率直觉（分别对应实验 `E19-05`、`E19-06` 与 `E19-07`）。

1. **80 ms 流式 ECoG vs. 滑窗与整句缓存延迟手算**：设一条尝试口语句子总长 $D_{\mathrm{utt}} = 3{,}500\ \mathrm{ms}$，神经编码器耗时 $28\ \mathrm{ms}$、因果换能器耗时 $22\ \mathrm{ms}$、流式声码器耗时 $45\ \mathrm{ms}$、音频播放缓冲 $35\ \mathrm{ms}$（后段固定管线合计 $130\ \mathrm{ms}$）。传统整句批处理须等整句结束，首音总延迟高达 $3{,}500 + 130 = 3{,}630\ \mathrm{ms}$；采用 $500\ \mathrm{ms}$ 准流式滑窗降至 $500 + 130 = 630\ \mathrm{ms}$；而 $80\ \mathrm{ms}$ 因果流式增量更将首包起音压至 $80 + 130 = 210\ \mathrm{ms}$（较整句提速 **$17.29\times$**，稳稳落入 $<1\ \mathrm{s}$ 自然对话窗）。但也请对比[第 15 章 §15.4](15_spatial-array-enhancement-bridge.md#sec-15-4)的助听器 $<5\ \mathrm{ms}$ 梳状滤波墙：$210\ \mathrm{ms}$ 仍是助听器红线的 $42\times$，两者分属截然不同的生理反馈闭环。
2. **声学—构音病态反演直觉**：同一组声学共振峰有时可由略有不同的舌位与唇形组合产生（声道—声学多对一映射）。对前向矩阵作奇异值分解 $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$，则伪逆把观测噪声 $\boldsymbol{\epsilon}$ 映射为 $\mathbf{A}^+\boldsymbol{\epsilon} = \mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top\boldsymbol{\epsilon}$。当条件数 $\kappa(\mathbf{A}) = 1.5 / 0.06 = 25$ 时，幅度仅 $0.08$ 的噪声沿最小奇异方向会被放大 $1 / 0.06 \approx 16.7\times$，把平滑舌位撕成剧烈高频锯齿；加入 $5\sim 15\ \mathrm{Hz}$ 物理加速度平滑项后，高频抖动随即被滤平。
3. **60 秒语音序列压缩账本**：对一段 $60\ \mathrm{s}$ 连续口语，50 Hz SSL 编码器或 SPARC 轨迹输出 $3{,}000$ 帧，12.5 Hz Mimi 编解码器输出 $750$ 帧，而 $4.5\ \mathrm{Hz}$ 的 Sylber 2.0 音节级表征仅需 **$270$ 个单元**，较 50 Hz 压缩 **$11.11\times$**。按每音节单元约 12 bit 折算，其等效码率仅约 $54\ \mathrm{bps}$，极大缓解了长上下文语音语言模型的二次注意力负担。

<a name="sec-19-2-3"></a>

### 19.2.3 零跳步数学推导：因果流式脑机语音延迟分解与声学—构音平滑反演

#### 1. 因果流式脑机语音端到端延迟模型

记神经信号因果采集增量帧移为 $T_{\mathrm{inc}}$，神经编码器、因果换能器、流式声码器与扬声器播放缓冲的单步计算耗时分别为 $T_{\mathrm{enc}}, T_{\mathrm{dec}}, T_{\mathrm{voc}}, T_{\mathrm{buf}}$。对比整句批处理延迟 $L_{\mathrm{utt}}$ 与增量流式起音延迟 $L_{\mathrm{stream}}$，同时列出可持续不积压的实时率约束 $\mathrm{RTF}_{\mathrm{causal}}$（呼应第 14 章音频评测红线 #3，按新增帧移时长归一化）：

$$L_{\mathrm{stream}} = T_{\mathrm{inc}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}}, \qquad L_{\mathrm{utt}} = D_{\mathrm{utt}} + T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}} + T_{\mathrm{buf}} \tag{19-6}$$

$$\mathrm{RTF}_{\mathrm{causal}} = \frac{T_{\mathrm{enc}} + T_{\mathrm{dec}} + T_{\mathrm{voc}}}{T_{\mathrm{inc}}} \tag{19-7}$$

当 $\mathrm{RTF}_{\mathrm{causal}} > 1$ 时，例如实验 `E19-05` 中三模块串行总耗时 $95\ \mathrm{ms} > 80\ \mathrm{ms}$，系统须采用流水线并行策略，使编码器、换能器与声码器跨时间步重叠执行。只要最慢单级耗时 $45\ \mathrm{ms} < 80\ \mathrm{ms}$ 即可维持吞吐不积压，而首包起音延迟依然精确由式 `(19-6)` 决定。

#### 2. SPARC 声学—构音平滑反演（AAI）的变分闭式解

设在 $T$ 帧（如 $50\ \mathrm{Hz}$ 下 $1\ \mathrm{s}$ 取 $T=50$）内，真实构音轨迹矩阵为 $\mathbf{U} = [\mathbf{u}_1, \dots, \mathbf{u}_T]^\top \in \mathbb{R}^{T \times M}$，声学观测矩阵为 $\mathbf{Y} \in \mathbb{R}^{T \times D}$，前向声道模型为 $\mathbf{y}_t = \mathbf{A}\mathbf{u}_t + \boldsymbol{\epsilon}_t$。

为将构音器官的 $5\sim 15\ \mathrm{Hz}$ 惯性平滑先验编入反演过程，构造二阶时间差分算子 $\mathbf{D}_2 \in \mathbb{R}^{(T-2)\times T}$，其第 $t$ 行对应加速度 $\mathbf{u}_{t+1} - 2\mathbf{u}_t + \mathbf{u}_{t-1}$。以 $T = 5$ 帧为例，该矩阵具体写作：

$$\mathbf{D}_2 = \begin{bmatrix} 1 & -2 & 1 & 0 & 0 \\ 0 & 1 & -2 & 1 & 0 \\ 0 & 0 & 1 & -2 & 1 \end{bmatrix} \in \mathbb{R}^{3\times 5}$$

将逐帧拟合误差与加速度惩罚合写为矩阵弗罗贝尼乌斯范数，极小化如下二次变分泛函：

$$\mathcal{L}_{\mathrm{AAI}}(\mathbf{U}) = \sum_{t=1}^{T}\big\|\mathbf{A}\mathbf{u}_t - \mathbf{y}_t\big\|_2^2 + \lambda_{\mathrm{kin}}\sum_{t=2}^{T-1}\big\|\mathbf{u}_{t+1} - 2\mathbf{u}_t + \mathbf{u}_{t-1}\big\|_2^2 = \big\|\mathbf{U}\mathbf{A}^\top - \mathbf{Y}\big\|_F^2 + \lambda_{\mathrm{kin}}\big\|\mathbf{D}_2\mathbf{U}\big\|_F^2 \tag{19-8}$$

将弗罗贝尼乌斯范数展开为迹 $\operatorname{Tr}\bigl((\mathbf{U}\mathbf{A}^\top - \mathbf{Y})^\top(\mathbf{U}\mathbf{A}^\top - \mathbf{Y})\bigr) + \lambda_{\mathrm{kin}}\operatorname{Tr}(\mathbf{U}^\top \mathbf{D}_2^\top \mathbf{D}_2 \mathbf{U})$，令对称半正定平滑算子 $\mathbf{L} = \mathbf{D}_2^\top \mathbf{D}_2 \in \mathbb{R}^{T \times T}$，对 $\mathbf{U}$ 求导并置零：

$$\begin{aligned}
\frac{1}{2}\nabla_{\mathbf{U}}\mathcal{L}_{\mathrm{AAI}}(\mathbf{U})
&= \bigl(\mathbf{U}\mathbf{A}^\top - \mathbf{Y}\bigr)\mathbf{A} + \lambda_{\mathrm{kin}}\,\mathbf{D}_2^\top \mathbf{D}_2\,\mathbf{U} = \mathbf{0} \\
&\iff \mathbf{U}\bigl(\mathbf{A}^\top\mathbf{A}\bigr) + \lambda_{\mathrm{kin}}\,\mathbf{L}\,\mathbf{U} = \mathbf{Y}\mathbf{A}
\end{aligned} \tag{19-9}$$

这是一个标准的连续西尔维斯特（Sylvester）矩阵方程。对对称半正定矩阵 $\mathbf{L}$ 执行特征分解 $\mathbf{L} = \mathbf{Q}\operatorname{diag}(\mu_1, \dots, \mu_T)\mathbf{Q}^\top$，其中 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_T$ 且特征值 $\mu_k \ge 0$。

在式 `(19-9)` 左乘 $\mathbf{Q}^\top$ 并记频域变量 $\tilde{\mathbf{U}} = \mathbf{Q}^\top \mathbf{U}$、$\tilde{\mathbf{B}} = \mathbf{Q}^\top (\mathbf{Y}\mathbf{A})$，得到 $\tilde{\mathbf{U}}(\mathbf{A}^\top\mathbf{A}) + \lambda_{\mathrm{kin}}\boldsymbol{\Lambda}\tilde{\mathbf{U}} = \tilde{\mathbf{B}}$。

取出该矩阵方程的第 $k$ 行 $\tilde{\mathbf{u}}_k^\top(\mathbf{A}^\top\mathbf{A}) + \lambda_{\mathrm{kin}}\mu_k \tilde{\mathbf{u}}_k^\top = \tilde{\mathbf{b}}_k^\top$，再对两边取转置并利用 $\mathbf{A}^\top\mathbf{A}$ 的对称性，原耦合方程便解耦为 $T$ 个独立的 $M \times M$ 小规模线性方程组：

$$\bigl(\mathbf{A}^\top\mathbf{A} + \lambda_{\mathrm{kin}}\,\mu_k\,\mathbf{I}_M\bigr)\,\tilde{\mathbf{u}}_k = \tilde{\mathbf{b}}_k, \qquad k = 1, \dots, T, \qquad \hat{\mathbf{U}} = \mathbf{Q}\tilde{\mathbf{U}} \tag{19-10}$$

**物理灵魂与退化验证**：矩阵 $\mathbf{L} = \mathbf{D}_2^\top \mathbf{D}_2$ 的特征向量近似离散余弦基，对应角频率 $\omega_k$ 的特征值按四次方增长（$\mu_k \propto \omega_k^4$）。因此式 `(19-10)` 在频域扮演**四阶蒂霍诺夫低通滤波器**：在 $\mu_k = 0$ 的直流与匀速斜坡模态上零失真放行；在高频抖动模态上，$\lambda_{\mathrm{kin}}\mu_k \mathbf{I}_M$ 强力托底，彻底压住 $\mathbf{A}^\top \mathbf{A}$ 最小奇异值引发的噪声爆炸。

实验 `E19-06` 在条件数 $\kappa(\mathbf{A}) = 25.0$、观测噪声 $\sigma = 0.08$ 的四路构音轨迹上求解式 `(19-10)`：无正则反演（$\lambda_{\mathrm{kin}} = 0$）的 RMSE 高达 $0.7590$，引入 $\lambda_{\mathrm{kin}} = 0.35$ 后 RMSE 骤降至 **$0.2640$**（削减 $2.88\times$），KKT 梯度残差仅 $8.56\times 10^{-12}$。

![图139 神经无声语音 ECoG/sEMG 解码、SPARC/Sylber 构音运动学编码与生物工业声学域偏移全景](../figures/fig139_concept_neuro_sparc_bioacoustics.png)

**三步读图 139（承上启下总览 §19.2 与 §19.3）**：

1. 先看左栏 `(a)` 上部：SPARC 将声道与声源解耦为 $50\ \mathrm{Hz}$ 14 维构音轨迹，Sylber 2.0 进一步沿音节边界压缩 $11\times$ 至 $4.5\ \mathrm{Hz}$。
2. 再看左栏 `(a)` 下部与三色延迟尺：Littlejohn 2025 的 $80\ \mathrm{ms}$ 因果步进将首包压至 `~210 ms`（跨入 `<1 s` 对话窗，较整句快 `17×`），并与 `<5 ms` 助听器声学反馈墙严格区隔（相差 `~42×`，属不同生理闭环）。
3. 最后顺势向右过渡到右栏 `(b)`：预告下一节如何将 `0–8 kHz` 人声窄门拓宽至 `32–96 kHz`（辅以逐通道能量归一化 PCEN 抗野外风噪），分别支撑生物声学 Perch 2.0 与工业 DCASE 异常监测。

<a name="sec-19-2-4"></a>

### 19.2.4 神经语音、sEMG 与构音编码前沿对照表

| 信号载体或编码范式 | 代表工作与核验出处 | 采集与表征特性 | 关键定量里程碑与工程边界 |
|---|---|---|---|
| **皮层内微电极阵列** | Card 等（*NEJM*, 2024） | 有创高信噪比单神经元尖峰脉冲 | ALS 患者约 30 min 校准，支持 **125,000 词**词表与约 $32\ \mathrm{WPM}$ 对话速度 |
| **高密度 ECoG 流式脑机语音** | Littlejohn、Anumanchipalli、Chang 等（*Nature Neuroscience*, 2025） | 皮层表面高密度阵列＋循环神经换能器 | **$80\ \mathrm{ms}$ 因果增量**连续流式输出个性化语音，端到端延迟压至 **$<1\ \mathrm{s}$** |
| **无创 MEG / EEG 跨人群解码** | d'Ascoli 等（`2412.17829`）；Lévy 等（`2502.17480`）；Zhang 等（`2608.18114`） | 非侵入式脑磁/脑电对比对齐至语音、打字与自然句空间 | 跨 **723 名受试者**验证对数线性缩放；v1 打字 MEG 平均 CER $32\%$（最优 $19\%$）、EEG $67\%$；v2 自然句（MEG）平均 WER $39\%$（最优 $22\%$） |
| **表面肌电（sEMG）无声语音** | `emg2speech`（`2510.23969`）、少通道丢弃（`2602.06460`）、LLM 综述（`2603.11877`） | 非侵入式面颈肌肉电势，信噪比远高于头皮 EEG | 端到端映射至 S3 语音表征并在 ALS 受试者验证；受电极贴附漂移与跨人差异制约 |
| **构音运动学编码（SPARC）** | Cho 等（UC Berkeley, `2406.12998`, *IEEE JSTSP* 2024） | 12 维 EMA 声道轨迹＋2 维主声源（合共 14 维，$50\ \mathrm{Hz}$）＋说话人嵌入 | 连续、紧凑、物理可编辑（微调舌尖高度即改发音部位），零样本跨说话人/语种合成 |
| **音节级构音编码（Sylber / 2.0）** | Cho 等（`2410.07168`；`2601.22306`） | 将构音连续性先验压缩至 **$4\sim 5\ \mathrm{Hz}$ 音节级单元** | 较 $50\ \mathrm{Hz}$ SSL 缩减序列长度约 **$11\times$**，为超长语音对话语言模型提供紧凑物理原语 |

<a name="sec-19-2-5"></a>

### 19.2.5 失效边界

> **本节失效边界**：无创头皮 EEG 受到颅骨低通衰减与空间容积传导的物理制约，在开放词表连续自然发声上仍存在显著字符错率鸿沟（Brain2Qwerty 中 EEG 约 $67\%$ CER 远弱于 MEG 的 $32\%$）；sEMG 无声接口对电极位移、出汗阻抗变化高度敏感；而纯低频构音编码（如 SPARC/Sylber）虽擅长压缩人类发音，却无法忠实表达超出人类声道物理模型的非语音宽带音效与复调音乐。

---

<a name="sec-19-3"></a>

## 19.3 `[★★ 进阶选读]` 域偏移轴四：生物声学与工业旋转机械声学异常检测

把视野彻底移出人类口腔，我们迎来验证“通用音频基础模型”成色的终极试金石——**自然界生物声学（Bioacoustics / Ecoacoustics）**与**工业旋转机械无监督异常声检测（UASD）**。这两个看似遥远的领域，共享同一场物理革命：完全相同的频谱 patch 掩码自编码器、自监督 Transformer 与音频—语言跨模态对齐原语，既能听懂人类言语，也能听懂热带雨林里的鸟鸣、深海里的鲸歌，以及精密轴承外圈上刚裂开的一道微米级剥落坑。但前提是，工程师必须先打破语音前端强加给机器的采样率与梅尔频率牢笼。

<a name="sec-19-3-1"></a>

### 19.3.1 物理与信息论直觉：16 kHz / 80 维语音梅尔前端为何会混叠鸟鸣并抹平轴承故障

人类语音的绝大多数辨义能量集中在 $80\ \mathrm{Hz}\sim 8\ \mathrm{kHz}$，因此几乎所有语音基础模型（Whisper、HuBERT、WavLM、常规语音编解码器）都默认锁定 **$f_s = 16\ \mathrm{kHz}$** 与 **80 维梅尔滤波器组**。然而，非人类声学物理跨越了远超人耳听觉的极端尺度：

- **生物声学跨度**：大象与蓝鲸的远距离次声波通信低至 **$<20\ \mathrm{Hz}$**，鸣禽快速调频啼鸣（FM Chirp）密集分布于 **$3\sim 12\ \mathrm{kHz}$**，而蝙蝠回声定位与齿鲸咔嗒声更飙升至 **$>40\sim 100\ \mathrm{kHz}$** 的超声域。
- **工业旋转机械**：电机、齿轮箱、泵阀与滚动轴承的早期微弱磨损，表现为滚动体周期性撞击滚道缺陷产生的微秒级瞬态脉冲；这些冲击以较低的故障特征频率（如轴承外圈通过频率 BPFO，通常 $50\sim 300\ \mathrm{Hz}$）反复激振 **$2\sim 10+\ \mathrm{kHz}$** 的金属外壳高频结构共振带。

一旦把语音默认前端直接套在这两类信号上，立即触发两大硬物理失真：第一是**奈奎斯特频谱折叠（Aliasing）**——当信号频率超过 $f_s / 2$ 且缺少抗混叠滤波时，高频鸟鸣与超声波并不会安静消失，而是像折纸一样镜像倒折进低频带，制造出彻底错误的“幽灵降调”；第二是**梅尔标度高频带宽急剧展宽**——梅尔滤波器组模仿人耳对数听觉，在低频 $300\ \mathrm{Hz}$ 附近精雕细琢，到了 $6\sim 7.5\ \mathrm{kHz}$ 高频段，单个梅尔通道的物理带宽已膨胀近 $7\sim 8$ 倍，把原本清脆的鸟鸣高频颤音与轴承调制边带糊成一团不可分辨的宽带色块。

<a name="sec-19-3-2"></a>

### 19.3.2 极小手算玩具例：梅尔高频展宽、奈奎斯特折叠与轴承 BPFO 故障频率

先做三道手算题，直击非语音声学前端与工业异常检测的物理命门（对应实验 `E19-08`、`E19-10` 与 `E19-11`）。

1. **梅尔滤波器高频带宽展宽比手算**：由 HTK 梅尔公式 $m(f) = 2595\log_{10}(1 + f/700)$ 求导，局部频宽 $\Delta f(f)$ 严格正比于 $(700 + f)$。因此，同样在 80 维梅尔滤波器组中，高频 $6{,}000\ \mathrm{Hz}$ 与低频 $300\ \mathrm{Hz}$ 的单通道带宽之比无需查表即可口算：
   $$\frac{\Delta f(6000)}{\Delta f(300)} = \frac{700 + 6000}{700 + 300} = \frac{6700}{1000} = 6.70\times$$
   具体代入 $f_{\max} = 8{,}000\ \mathrm{Hz}$ 的 80 维梅尔组（实验 `E19-08`），$300\ \mathrm{Hz}$ 处带宽仅 $31.11\ \mathrm{Hz}$，而 $6{,}000\ \mathrm{Hz}$ 处暴涨至 **$208.44\ \mathrm{Hz}$**（$7{,}500\ \mathrm{Hz}$ 处达 $255.11\ \mathrm{Hz}$）——一对间隔 $107\ \mathrm{Hz}$ 的轴承边带在低频清晰分立，在高频却挤进同一通道。
2. **奈奎斯特高频折叠手算**：若一条 $6.2\ \mathrm{kHz}$ 鸟鸣被 $f_s = 8\ \mathrm{kHz}$ 窄带采样器直接捕获（无抗混叠滤除），其折叠频率为 $|6200 - 8000 \times \mathrm{round}(6200/8000)| = |6200 - 8000| = 1{,}800\ \mathrm{Hz}$；同理，$45\ \mathrm{kHz}$ 蝙蝠超声落在 $16\ \mathrm{kHz}$ 语音采样器下会折叠至 $|45000 - 16000 \times 3| = 3{,}000\ \mathrm{Hz}$，伪装成一段人声高频擦音。
3. **滚动轴承外圈故障频率（BPFO）手算**：取一台常见工业 9 滚珠轴承（$N_b = 9$），主轴转速 $1{,}800\ \mathrm{RPM}$（即 $f_{\mathrm{shaft}} = 30\ \mathrm{Hz}$），滚珠直径 $d_b = 8.2\ \mathrm{mm}$，节圆直径 $D_p = 40.0\ \mathrm{mm}$，接触角 $\phi = 0^\circ$。外圈剥落坑每秒被滚珠撞击的次数为：
   $$\mathrm{BPFO} = \frac{9}{2}\times 30 \times \left(1 - \frac{8.2}{40.0}\right) = 135 \times 0.795 = 107.325\ \mathrm{Hz}$$
   实验 `E19-10` 用纯 NumPy 希尔伯特包络谱直接从带噪波形中以 $107.422\ \mathrm{Hz}$ 精准锁定该峰值，故障态 1 倍频信噪比从健康态的 $6.52\ \mathrm{dB}$ 飙升至 **$38.60\ \mathrm{dB}$**。

<a name="sec-19-3-3"></a>

### 19.3.3 零跳步数学推导：梅尔分辨率定律、Perch 2.0 迁移几何与 DCASE 域偏移异常检测

#### 1. 梅尔高频分辨率衰减与奈奎斯特折叠公式

对第 0 章定义的 HTK 梅尔映射 $m(f) = 2595\log_{10}(1 + f/700)$ 两端关于物理频率 $f$ 求导，再取倒数乘以均匀梅尔步长 $\Delta m = \bigl(m(f_{\max}) - m(f_{\min})\bigr)/(M + 1)$，得到单个梅尔通道在频率 $f$ 处的解析局部物理频宽，并与任意高频 $f$ 在采样率 $f_s$ 下的精确折叠频率并列：

$$\begin{aligned}
\Delta f(f) &= \left(\frac{\mathrm{d}m}{\mathrm{d}f}\right)^{-1}\Delta m = \frac{\ln 10}{2595}\bigl(700 + f\bigr)\,\Delta m, \\
f_{\mathrm{alias}}(f;\,f_s) &= \left|f - f_s\,\operatorname{round}\!\left(\frac{f}{f_s}\right)\right| \in \left[0,\; \frac{f_s}{2}\right]
\end{aligned} \tag{19-11}$$

因此，现代生物声学基础模型（如 **BirdNET**、**Perch 2.0**）将前端提升至 $32\ \mathrm{kHz}$ 甚至更高采样率、加密频谱分辨率，并常配合**逐通道能量归一化（PCEN）**在每个频带上动态压制野外稳态风噪与雨噪（呼应**图 139(b)**），避免在第一层就永久丢失窄带鸟鸣与海洋动物调制结构。实验 `E19-08` 显示，升级为 $32\ \mathrm{kHz}$ / 256 维前端可将 $6\ \mathrm{kHz}$ 处局部带宽从 $208.44\ \mathrm{Hz}$ 细化至 $82.70\ \mathrm{Hz}$。

![图82 80 ms 因果流式 ECoG 脑机起音延迟对比及 8 kHz 高频鸟鸣奈奎斯特混叠折叠](../figures/fig82_ch18_neuro_bio_domain_shift.png)

**三步读图 82**：本图串联 §19.2 与 §19.3 的两道核心物理门槛。

1. 先看左图 `(a)`（对应 `E19-05`）：对照 $1{,}000\ \mathrm{ms}$ 亚秒级自然对话红虚线，离线整句批处理（$3{,}630\ \mathrm{ms}$）远超阈值，滑窗 $500\ \mathrm{ms}$ 准流式降至 $630\ \mathrm{ms}$，而 Littlejohn 2025 的 $80\ \mathrm{ms}$ 因果步进叠加 $130\ \mathrm{ms}$ 管线仅耗时 $210\ \mathrm{ms}$（较整句压低 $17.3\times$）。
2. 再看右图 `(b)`（对应 `E19-08`）：以 $4\ \mathrm{kHz}$ 折叠临界红虚线为镜面，上方青绿实线是 $32\ \mathrm{kHz}$ 真值鸟鸣（$4.2\sim 6.2\ \mathrm{kHz}$），下方灰带中的锈红点划线则是 $8\ \mathrm{kHz}$ 窄带采样折叠出的“幽灵倒影”（$1.8\sim 3.8\ \mathrm{kHz}$）。
3. 最后盯住红箭头：最高频点 $6.2\ \mathrm{kHz}$ 恰好镜像翻折为最低谷 $1.8\ \mathrm{kHz}$，叠加 80 维梅尔在 $6\ \mathrm{kHz}$ 处 $6.7\times$ 的带宽展宽，直接说明为何不能照搬人声前端做生态声学。

#### 2. Perch 2.0 “麻鳽教训”与细粒度原型跨类群迁移几何

为什么纯音频自监督表征在生物声学长尾物种上常常不及细粒度监督模型？Google 团队在 **Perch 2.0**（`arXiv:2508.04665` 与 `2512.03219`）中总结出了发人深省的**“麻鳽教训（The Bittern Lesson）”**——名称既致敬人工智能经典论述 *The Bitter Lesson*，又巧借隐蔽湿地鸟类麻鳽（Bittern）作双关。

将覆盖 **14,597 个物种**的多类群细粒度分类监督与自蒸馏、原型学习及声源预测结合后，模型学到的并非窄域鸟类标签，而是各向同性的通用声学流形——即便训练集中几乎不含海洋生物标签，冻结嵌入仍能零/少样本迁移至海洋哺乳动物与水下珊瑚礁声景并刷新记录。

从线性代数视角看，记表征投影协方差的奇异值为 $\{\sigma_1, \dots, \sigma_D\}$，可用参与率**有效秩（Effective Rank）** $r_{\mathrm{eff}} = \bigl(\sum_j \sigma_j^2\bigr)^2 / \sum_j \sigma_j^4$ 衡量嵌入空间的维度坍缩程度。

可快速核对两个极端边界：当全部 $D$ 个方向各向同性相等（$\sigma_1 = \dots = \sigma_D = 1$）时，$r_{\mathrm{eff}} = D^2 / D = D$（满秩铺开）；当表示完全塌缩到 1 维直线（$\sigma_1 = 1,\ \sigma_{j>1} = 0$）时，$r_{\mathrm{eff}} = 1$。粗粒度监督容易把表征压塌到低秩子空间（实验 `E19-09` 中 $r_{\mathrm{eff}} = 2.18$），使未知海洋物种互相重叠，少样本准确率仅 $55.33\%$。

而高基数细粒度物种监督迫使网络撑开全部正交方向（$r_{\mathrm{eff}} = 16.0$），未见海洋类群的 5-shot 原型分类准确率跃升至 **$98.67\%$**（净增 $+43.33\ \mathrm{pp}$）。

与之互补，地球物种计划推出的 **NatureLM-audio**（`arXiv:2411.07186`）把微调后的 BEATs 编码器接入 Llama-3.1-8B-Instruct，在生物声学、语音与音乐混合图文对上训练并发布 `BEANS-Zero`，证明人声与音乐知识向跨物种计数与生命阶段问答正向迁移；2026 年 10 月推出的 **`BEANS-Next`**（`arXiv:2610.10663`，**45 项任务 / 37,718 条样本**）与鸟类大规模开放评测集 **`BirdSet`**（`arXiv:2403.10380`，逾 52 万段焦距录音与 8 处声景）进一步统一了生物声学多模态评测标尺。

#### 3. 轴承 BPFO 域偏移反例与 DCASE Task 2 异常检测

工业旋转机械故障诊断的经典振动力学与包络解调全推导属于姊妹篇《麦克风阵列信号处理》（MASP 第 13 章）范畴；本节仅将其作为**高频窄带域偏移的物理反例**接入音频基础模型框架。工厂难以在停机前攒齐带标签故障录音，**DCASE Task 2** 因此界定为**无监督异常声检测（UASD）**：训练期仅给正常录音，测试期须在负载、转速或环境噪声**域偏移**下识别早期异常。

> **跨学科物理第一课：轴承 BPFO 的“AM 调幅收音机”类比与 $\mathrm{pAUC}_{0.1}$**
>
> - **为何需要高频带通 + 希尔伯特包络谱？** 滚珠保持架公转速度约为主轴转速一半（$\approx \frac{1}{2}f_{\mathrm{shaft}}$），$N_b$ 颗滚珠轮流碾过外圈剥落坑。每次撞击像小锤敲响一只 $3.4\ \mathrm{kHz}$ 金属钟，每秒敲 $107.3$ 下——$3.4\ \mathrm{kHz}$ 是高频载波，$107.3\ \mathrm{Hz}$ 是音量起伏包络（如同 AM 调幅广播）。直接对原始波形做 FFT 很难在低频看见它，必须先做 $2\sim 6.5\ \mathrm{kHz}$ 带通滤出“钟声”，再用希尔伯特变换剥出“音量包络”，最后对包络做 FFT 才能揪出清晰的 $107.3\ \mathrm{Hz}$ 故障线。
> - **为何工业界用 $\mathrm{pAUC}_{0.1}$ 而非普通 AUC？** $\mathrm{pAUC}_{0.1}$ 只计算假阳性率 $\mathrm{FPR} \in [0, 0.1]$ 区间内的标准化 ROC 面积。工厂监控每天持续运行，误报率一旦超过 $10\%$ 就会引发“狼来了”疲劳而被一线工人直接关闭报警，因此高误报区间的召回率没有工程价值。

滚动轴承外圈故障频率与高频结构共振包络分析由式 `(19-12)` 锚定（对应实验 `E19-10`）。现代 DCASE 系统则先借 **PANNs**（`1912.10211`）、**Audio-MAE**（`2207.06405`）、**BEATs**（`2212.09058`）与 **EAT**（`2401.03497`）等通用音频编码器抽取帧聚合嵌入 $\mathbf{z} \in \mathbb{R}^{D}$，再在其上构建正则化**马氏距离**或 **PCA-AE** 重构误差分（对应 `E19-11`）：

$$\mathrm{BPFO} = \frac{N_b}{2}\,f_{\mathrm{shaft}}\left(1 - \frac{d_b}{D_p}\cos\phi\right) \tag{19-12}$$

$$d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}) = (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})^\top \bigl(\boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon \mathbf{I}\bigr)^{-1} (\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}}), \qquad e_{\mathrm{AE}}(\mathbf{z}) = \big\|(\mathbf{I} - \mathbf{V}_r\mathbf{V}_r^\top)(\mathbf{z} - \boldsymbol{\mu}_{\mathrm{src}})\big\|_2^2 \tag{19-13}$$

下面一步步推导**域偏移为何会击穿未适配的马氏异常检测器**。几何上，马氏距离按 $1 / \sigma_j$ 放大正常工况下最安静、方差最小的维度；换负载或变速只要在该静默轴上轻微挪动一点，平方后便会把正常机器推成高异常分。

记正则化协方差 $\tilde{\boldsymbol{\Sigma}}_{\mathrm{src}} = \boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon \mathbf{I}$。

设目标工况使正常嵌入平移 $\boldsymbol{\delta}_{\mathrm{dom}}$，记 $\mathbf{z}_{\mathrm{tgt}} = \boldsymbol{\mu}_{\mathrm{src}} + \boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta}$，其中 $\mathbb{E}[\boldsymbol{\eta}] = \mathbf{0}$ 且 $\operatorname{Cov}(\boldsymbol{\eta}) = \boldsymbol{\Sigma}$。将其代入式 `(19-13)` 的源域正则化马氏距离展开期望：

$$\begin{aligned}
\mathbb{E}\!\left[d_M^2(\mathbf{z}_{\mathrm{tgt}};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}})\right]
&= \mathbb{E}\!\left[(\boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta})^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1} (\boldsymbol{\delta}_{\mathrm{dom}} + \boldsymbol{\eta})\right] \\
&= \underbrace{\mathbb{E}\!\left[\boldsymbol{\eta}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\boldsymbol{\eta}\right]}_{d_{\mathrm{base}}^2} + 2\,\boldsymbol{\delta}_{\mathrm{dom}}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\underbrace{\mathbb{E}[\boldsymbol{\eta}]}_{\mathbf{0}} + \underbrace{\boldsymbol{\delta}_{\mathrm{dom}}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\boldsymbol{\delta}_{\mathrm{dom}}}_{\Delta_{\mathrm{shift}}}
\end{aligned} \tag{19-14}$$

上式第一项 $d_{\mathrm{base}}^2$ 为源域正常基准分，第三项 $\Delta_{\mathrm{shift}} = \boldsymbol{\delta}_{\mathrm{dom}}^\top (\boldsymbol{\Sigma}_{\mathrm{src}} + \varepsilon \mathbf{I})^{-1}\boldsymbol{\delta}_{\mathrm{dom}}$ 则是域偏移膨胀惩罚项。只要工况偏移在正常方差较小的特征轴上具有非零分量，$\Delta_{\mathrm{shift}}$ 就会急剧放大，把大批目标域正常样本的异常分推高至源域故障样本之上，致使共享阈值下的 $\mathrm{pAUC}_{0.1}$ 严重崩盘。

针对这一痛点，**DCASE 2024–2025（`2406.07250`、`2506.10097`）“First-Shot”赛道**推动了无需针对单台机器人工调参的子簇/目标少样本双中心最小距离适配：

$$d_{\mathrm{adapt}}^2(\mathbf{z}) = \min\!\Bigl(d_M^2(\mathbf{z};\,\boldsymbol{\mu}_{\mathrm{src}}, \boldsymbol{\Sigma}_{\mathrm{src}}),\;\; d_M^2(\mathbf{z};\,\hat{\boldsymbol{\mu}}_{\mathrm{tgt}}, \boldsymbol{\Sigma}_{\mathrm{src}})\Bigr) \tag{19-15}$$

而 **DCASE 2026（`arXiv:2606.01578`）“噪声感知（Noise-Aware）”双通道赛道**更进一步引入了**近场目标麦＋远场车间环境参考麦**的同步采集架构。这恰与第 15 章的多麦克风阵列前端无缝呼应：利用远场参考麦抵消突发车间环境噪声子空间，即可从根源消除外部干扰引发的误报。

实验 `E19-11` 完整验证了式 `(19-14)` 与 `(19-15)`：源域马氏检测 $\mathrm{pAUC}_{0.1} = 1.0000$，在混合工况域偏移下因解析膨胀项 $\Delta_{\mathrm{shift}} = 62.58$（实测 $60.17$）骤跌至 **$0.6957$**，PCA-AE AUC 同步跌至 $0.7175$。

引入 16 条目标域正常参考执行双中心适配后，马氏 $\mathrm{pAUC}_{0.1}$ 立即回升至 **$0.9997$**，PCA-AE AUC 恢复 $1.0000$；在高强车间噪声突袭下，DCASE 2026 双麦噪声抵消更将单麦崩溃的 $\mathrm{pAUC}_{0.1}$ 由 **$0.5432$** 拉升至 **$0.9937$**。

![图82b DCASE 2025 轴承工况域偏移与 16 样本双中心适配及 DCASE 2026 双麦空间抵消 pAUC 对比](../figures/fig82b_ch18_industrial_dcase_shift.png)

**三步读图 82b**：本图独立聚焦工业轴承异常检测的两类现场失效（对应 `E19-11`，均以虚线 `随机 0.50` 为底线）。

1. 先看左图 `(a)`（DCASE 2025 工况偏移）：无偏移源域 $\mathrm{pAUC}_{0.1}$ 达 $1.0000$；混入负载/转速偏移且未适配时，检测率骤跌 $-0.3043$ 至 $0.6957$；仅用 $16$ 条目标正常样本建立双中心最小距离，即可拉回 $0.9997$。
2. 再看右图 `(b)`（DCASE 2026 强车间噪声）：强环境噪声下单一近场麦的 $\mathrm{pAUC}_{0.1}$ 崩塌至近乎随机的 $0.5432$；接入远场参考麦作空间噪声抵消后净救 $+0.4505$，跃升至 $0.9937$。
3. 最后综合左右两图得出工业落地铁律：少样本工况重校准解决“机器自身变工况”，双麦参考抵消解决“周围环境突降强噪”。

> **试听对比（Groups D & E 机制验证合成音频，各组内共享导出增益，请先调低音量，勿开自动播放）**：以下四段 $16\ \mathrm{kHz}$ 音频直观演示高频鸟鸣遭遇 $8\ \mathrm{kHz}$ 窄带采样混叠后的“幽灵降调折叠”，以及健康轴承与外圈剥落故障轴承在 $107.325\ \mathrm{Hz}$ 周期冲击谐波上的听觉剧变。
>
> | 音频文件 | 组别与共享增益 | RMS / Peak (dBFS) | 关键时间戳、量化特征与听觉观察要点 |
> |---|---|---|---|
> | [`ch19_birdsong_fm_chirp.wav`](../codes/chapters/ch19/audio/ch19_birdsong_fm_chirp.wav) | 轴四生物声学 (`0.9122`) | $-9.29$ / $-2.15$ | `0.12 / 0.76 / 1.40 / 2.04 s` 四声清脆高频鸟鸣扫频（$3.0\sim 7.5\ \mathrm{kHz}$），$4\ \mathrm{kHz}$ 以上能量占比 **$95.85\%$** |
> | [`ch19_birdsong_aliased_8k.wav`](../codes/chapters/ch19/audio/ch19_birdsong_aliased_8k.wav) | 轴四生物声学 (`0.9122`) | $-9.34$ / $-1.41$ | 相同四个时刻未经抗混叠降至 $8\ \mathrm{kHz}$：$4\ \mathrm{kHz}$ 以上能量归零（$0.0\%$），原本清亮上扫折叠为低沉下折幽灵音 |
> | [`ch19_bearing_healthy.wav`](../codes/chapters/ch19/audio/ch19_bearing_healthy.wav) | 轴四工业轴承 (`0.5847`) | $-17.86$ / $-7.88$ | 全程 `0.00–2.56 s` 平稳旋转轴基频（$30\ \mathrm{Hz}$）谐波与底噪，包络谱 BPFO 信噪比仅 $7.05\ \mathrm{dB}$、超额峰度 $-0.47$ |
> | [`ch19_bearing_fault_bpfo.wav`](../codes/chapters/ch19/audio/ch19_bearing_fault_bpfo.wav) | 轴四工业轴承 (`0.5847`) | $-16.16$ / $-1.41$ | 全程 `0.00–2.56 s` 叠加清晰金属哒哒冲击感（$107.325\ \mathrm{Hz}$ 激振 $3.4\ \mathrm{kHz}$ 共振），BPFO 信噪比飙升至 **$37.99\ \mathrm{dB}$** |
>
> **盲听自测**：对比 `ch19_birdsong_fm_chirp.wav` 与 `ch19_birdsong_aliased_8k.wav` 在 `0.12 s` 与 `0.76 s` 的音高走向——为什么原本一路向上的鸟鸣在降采样后反而听出“先降后升”的折纸怪声？再听工业轴承对，辨识故障录音中贴在低频轴鸣之上的高频金属哒哒脉冲。

<a name="sec-19-3-4"></a>

### 19.3.4 生物声学与工业异常检测基础模型演进表

| 模型或挑战赛 | 机构与核验出处 | 核心架构与训练范式 | 领域突破与工程选型启示 |
|---|---|---|---|
| **PANNs / Audio-MAE** | Kong 等（`1912.10211`） / Huang 等（`2207.06405`） | AudioSet 大规模 CNN14 / Wavegram-Logmel 与 80% 掩码 ViT 频谱自编码器 | 通用环境声与非人类声学迁移的两大经典底座，支撑临床、生物与工业下游表征抽取 |
| **BirdNET / 3.0+** | Cornell Lab / Chemnitz（*Ecol. Inform.*, 2021） | 高效轻量化频谱图 CNN 分类器（$32\ \mathrm{kHz}$ 前端） | 端侧生物多样性监测事实标准；许可暗礁 `L25`：**3.0+** 为 **Apache-2.0 + AUP**，旧版 $\le 2.4$ 为 **CC-BY-NC-SA-4.0** |
| **BirdSet** | Rauch 等（`2403.10380`） | 逾 **52 万段**焦距录音（$>6{,}800\ \mathrm{h}$ 训练 $+ >400\ \mathrm{h}$ 8 声景评测） | 鸟类生物声学最系统的跨区域开放基准，专门评测焦距训练向野外远场声景的域偏移 |
| **BEANS / AVES / BEANS-Next** | Earth Species Project（`2210.12300` / `2210.14493` / `2610.10663`） | 多类群基准＋HuBERT 动物 SSL $\to$ **BEANS-Next**（**45 任务 / 37,718 样本**） | 将动物声学从单标签分类推向跨物种音频—语言问答与开放指令评测 |
| **BioLingual** | Robinson 等 / ESP（`2308.04978`） | CLAP 风格对比声文预训练（*AnimalSpeak* 字幕语料） | 打开零样本文本提示驱动的野生动物物种检索与分类 |
| **NatureLM-audio** | Earth Species Project（`2411.07186`） | 微调 BEATs + Llama-3.1-8B-Instruct（生物＋语音＋音乐混合训练） | 首个生物声学音频 LLM，推出 `BEANS-Zero`；许可暗礁 `L25`：代码 MIT，权重 **CC-BY-NC-SA-4.0 + Llama-3.1**（限非商） |
| **Google Perch 2.0** | Google Research / DeepMind（`2508.04665` / `2512.03219`） | **14,597 物种**细粒度监督＋自蒸馏＋原型学习＋声源预测 | “麻鳽教训”：极细粒度监督表征在零/少样本水下珊瑚礁与海洋哺乳动物任务上显著领先 |
| **DCASE 2024–2026 Task 2** | Nishida、Harada 等（`2406.07250` / `2506.10097` / `2606.01578`） | 2024–2025 First-Shot 跨域 UASD $\to$ 2026 双通道噪声感知 UASD | 淘汰逐机调参，融合 BEATs/EAT 嵌入、马氏/KNN 密度评分与近远场双麦抑噪 |
| **FD-LLM & AeroGPT** | 工业诊断前沿（`2412.01218` / `2506.16225`） | 频域统计/振动信号对齐（VSA）＋生成式故障诊断 LLM | 从不透明标量异常分跃迁至自然语言根因推理与航空发动机轴承运维建议 |

<a name="sec-19-3-5"></a>

### 19.3.5 失效边界

> **本节失效边界**：对高于 $4\ \mathrm{kHz}$ 的高频鸟鸣、超声回声定位或工业金属高频共振信号，直接复用 $16\ \mathrm{kHz}$ / 80 维人声梅尔前端会引发不可逆混叠折叠或逾 $6.7\times$ 的高频带宽模糊；而在工业无监督异常检测中，若仅凭单一工况源域拟合马氏协方差且缺乏少样本目标域适配或远场环境参考通道，工厂换载、变速与邻机突噪造成的分布偏移将令 $\mathrm{pAUC}_{0.1}$ 迅速恶化。

---

<a name="sec-19-4"></a>

## 19.4 四轴域偏移失效边界总表与 11 道零 GPU 练习（E19-01 ～ E19-08）

<a name="sec-19-4-1"></a>

### 19.4.1 全章四轴域偏移工程选型与失效边界总表

在动手运行本章全部 11 道零 GPU 实验之前，先用一张速查表收束四条正交域偏移轴打破的洁净语音假设、一句话可证伪失效边界与经实证验证的工程对策：

| 域偏移轴 | 打破的洁净成人语音假设 | 一句话可证伪失效边界 | 工程对策与关键技术路线 |
|---|---|---|---|
| **轴二：无障碍与临床声学** | 成人流利语速、$600\ \mathrm{ms}$ 静音即轮次结束、录音硬件无偏 | 默认 $600\ \mathrm{ms}$ VAD 截断 $>70\%$ 口吃阻塞；$30\ \mathrm{s}$ 窗切尾慢速构音障碍；设备混杂制造 $>0.85$ 虚假临床 AUC | 句法—SED 门控自适应挂起 + 个性化 LoRA；**说话人/设备/医院三隔离验证** + 去混杂投影 + 仅作辅助研究声明 |
| **轴三：神经与构音语音** | 输入为空气传播宽带声压、允许整句缓冲 | 整句 ECoG 解码延迟 $>3.5\ \mathrm{s}$ 阻断实时交流；无平滑约束的声学—构音求逆在病态矩阵下放大噪声逾 $2.8\times$ | **$80\ \mathrm{ms}$ 因果流式换能器**；$5\sim 15\ \mathrm{Hz}$ 二阶差分平滑反演（**SPARC**）与 $4.5\ \mathrm{Hz}$ 音节编码（**Sylber 2.0**） |
| **轴四：生物与工业声学** | 能量位于 $80\ \mathrm{Hz}\sim 8\ \mathrm{kHz}$、分布平稳单麦采集 | 80 维语音梅尔在 $6\ \mathrm{kHz}$ 展宽 $6.7\times$、$8\ \mathrm{kHz}$ 采样折叠高频鸟鸣；未适配工况偏移使 DCASE $\mathrm{pAUC}_{0.1}$ 跌破 $0.70$ | 提升 $f_s \ge 32\ \mathrm{kHz}$ 细分辨频谱 + **Perch 2.0** 细粒度原型迁移；双中心目标域适配 + **DCASE 2026 双麦噪声感知** |

<a name="sec-19-4-2"></a>

### 19.4.2 11 道零 GPU 练习（E19-01 ～ E19-08）

本章全部 11 道练习由纯 NumPy 零 GPU 算法核 [`tonal_clinical_bio_toy.py`](../codes/chapters/ch19/core/tonal_clinical_bio_toy.py) 驱动，统一实验入口为 [`chapter19_experiments.py`](../codes/chapters/ch19/chapter19_experiments.py)，配套 10 段确定性合成 WAV 由 [`generate_ch19_audio.py`](../codes/chapters/ch19/examples/generate_ch19_audio.py) 导出并经共享增益清单校验。在仓库根目录运行以下命令即可在 $0.1\ \mathrm{s}$ 内完整复现所有数值结果并核验音频字节摘要：

```bash
.venv/bin/python -m codes.chapters.ch19.chapter19_experiments
.venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio --check
.venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio --guide
```

全部 11 道练习按难度与教学功能划分为四阶刷题路线（题号 `E19-01`～`E19-11` 保持稳定，每题均配折叠思路提示与参考答案，建议先独立演算再点击核对）：

| 练习阶梯 | 题号范围 | 核心训练目标与先修主题 |
|---|---|---|
| **[T1 热身] 热身直觉** | [E19-02](#e19-02)、[E19-05](#e19-05) | 跨说话人半音不变性、构音元音三角形与 30 s 截断、ECoG 流式延迟账本 |
| **[T2 推导] 手算推导** | [E19-01](#e19-01)、[E19-07](#e19-07)、[E19-08](#e19-08) | 语码转换 BPE/LAL 边际、口吃 `erfc` 截断概率、Sylber 2.0 码率账本、梅尔展宽与折叠 |
| **[T3 实验] 代码实验** | [E19-03](#e19-03)、[E19-04](#e19-04)、[E19-09](#e19-09)、[E19-10](#e19-10) | 语义 VQ 坍塌 vs ToneUnit、Coppock 混杂去偏、呼吸特征探针、Perch 2.0 迁移、BPFO 包络谱 |
| **[T4 系统] 系统设计** | [E19-06](#e19-06)、[E19-11](#e19-11) | SPARC 病态 Sylvester 平滑反演、DCASE 工况双中心适配与双麦噪声抵消 |

<a id="e19-01"></a>

#### E19-01：`[T2 推导]` 口吃静默阻塞默认 VAD 误截 vs. 自适应宽容挂起救援

**题目**：某口吃用户的 $200$ 次句中静默阻塞服从对数正态分布 $\ln T_{\mathrm{block}} \sim \mathcal{N}(6.75, 0.45^2)$（单位 $\mathrm{ms}$，中位数约 $854\ \mathrm{ms}$）。按式 `(19-1)` 计算默认挂起 $600\ \mathrm{ms}$ 与宽容挂起 $1{,}800\ \mathrm{ms}$ 的理论截断概率。

随后按式 `(19-2)` 启用句法–SED 自适应挂起，参数取 $T_{\mathrm{base}} = 600\ \mathrm{ms}$、$\Delta T_{\max} = 1{,}400\ \mathrm{ms}$、$\alpha_{\mathrm{sed}} = 0.5$，且句中 $p_{\mathrm{cont}} \in [0.68, 0.96]$、$s_{\mathrm{disf}} \in [0.55, 0.95]$。对比两者的截断率与流利句尾挂起时长（$p_{\mathrm{cont}} = 0.05$、$s_{\mathrm{disf}} = 0$）。

<details>
<summary>💡 提示</summary>

- **解题抓手**：先算自然对数 $\ln 600 \approx 6.3969$ 与 $\ln 1800 \approx 7.4955$，代入 $z = (\ln T_{\mathrm{hang}} - 6.75)/0.45$ 再用 $1 - \Phi(z) = \frac{1}{2}\operatorname{erfc}(z/\sqrt{2})$ 求右尾概率。
- **常见误区**：忘记 $\operatorname{erfc}$ 自变量自带分母 $\sqrt{2}$，导致求出的截断概率明显偏离 $78.37\%$ 与 $4.88\%$。
- **动手探究**：把固定阈值设为 $1{,}500\ \mathrm{ms}$ 复算式 `(19-1)`，核验其理论误截率是否恰好接近**图 81(a)** 曲线上的 $8.2\%$。

</details>

<details>
<summary>🔑 关键一步</summary>

由式 `(19-1)` 核算互补误差函数尾概率：在 $600\ \mathrm{ms}$ 处，$(\ln 600 - 6.75) / (0.45\sqrt{2}) \approx -0.5548$，理论截断概率高达 $78.37\%$；放宽至 $1{,}800\ \mathrm{ms}$ 时，自变量增至 $+1.1715$，截断概率骤降至 $4.88\%$。

</details>

<details>
<summary>✅ 最终答案</summary>

在 $200$ 次阻塞仿真中，固定 $600\ \mathrm{ms}$ VAD 实测误截率为 $75.0\%$（$150$ 次被打断）；启用自适应挂起后，句中未完结与 SED 信号共同推高容忍窗（均值 $1{,}989\ \mathrm{ms}$），实测误截率降至 $4.5\%$（仅 $9$ 次），成功挽救了 $94.0\%$ 的过早抢话。与此同时，在流利句尾处挂起时长为：

$$
T_{\mathrm{hang}}^{\mathrm{adapt}} = 600 + 1400 \times 0.05 = 670.0\ \mathrm{ms}.
$$

</details>

<a id="e19-02"></a>

#### E19-02：`[T1 热身]` 构音障碍元音空间面积塌缩、FCR 抬升与 30 秒截断审计

**题目**：健康成人三角元音 $(F_1, F_2)$ 共振峰取 `/a/(730, 1090)`、`/i/(270, 2290)` 与 `/u/(300, 870)`（单位 $\mathrm{Hz}$）；中重度构音障碍患者集中化为 `/a/(580, 1260)`、`/i/(380, 1790)` 与 `/u/(400, 1140)`（单位 $\mathrm{Hz}$）。

（1）按式 `(19-3)` 计算两者的元音空间面积（VSA）、塌缩百分比与共振峰集中化比率（FCR）。（2）对比 $35$ 词句子在健康语速 $140\ \mathrm{WPM}$ 与构音障碍语速 $48\ \mathrm{WPM}$ 下的耗时，以及落入 $30\ \mathrm{s}$ 固定编码窗时的截断比例。

<details>
<summary>💡 提示</summary>

- **解题抓手**：VSA 直接套用平面三角形鞋带行列式公式；FCR 的分母是两个最大值 $F_{2i} + F_{1a}$，分子是其余四个共振峰之和。
- **常见误区**：计算鞋带公式时漏掉绝对值前的系数 $\frac{1}{2}$，导致算出的面积正好大了一倍（仍不影响相对塌缩百分比）。
- **动手探究**：验证当三组元音完全退化至同一中性央元音 $(500, 1500)$ 时，VSA 是否精确归零且 FCR 是否恒等于 $2.0$。

</details>

<details>
<summary>🔑 关键一步</summary>

（1）将三元音共振峰坐标代入式 `(19-3)` 的三角形面积与 FCR 公式：

- **健康态**：$\mathrm{VSA} = \frac{1}{2}|270(1090 - 870) + 730(870 - 2290) + 300(2290 - 1090)| = 308{,}600.0\ \mathrm{Hz}^2$，$\mathrm{FCR} = (870 + 1090 + 270 + 300) / (2290 + 730) = 2530 / 3020 \approx 0.8377$。
- **构音障碍态**：$\mathrm{VSA} = \frac{1}{2}|380(1260 - 1140) + 580(1140 - 1790) + 400(1790 - 1260)| = 59{,}700.0\ \mathrm{Hz}^2$，$\mathrm{FCR} = (1140 + 1260 + 380 + 400) / (1790 + 580) = 3180 / 2370 \approx 1.3418$。

</details>

<details>
<summary>✅ 最终答案</summary>

元音空间面积相对健康基准塌缩了 $(1 - 59700 / 308600) \times 100\% \approx 80.65\%$，FCR 大幅跃升，反映出舌位与下颌活动范围严重受限。

（2）$35$ 词在 $140\ \mathrm{WPM}$ 下仅需 $35 / 140 \times 60 = 15.0\ \mathrm{s}$，可完整装入 $30\ \mathrm{s}$ 窗口；而在 $48\ \mathrm{WPM}$ 下持续 $35 / 48 \times 60 = 43.75\ \mathrm{s}$，硬切 $30\ \mathrm{s}$ 会丢弃 $(43.75 - 30) / 43.75 \approx 31.43\%$ 的句尾内容。无障碍语音识别必须解除刚性固定窗并适配个性化声学分布。

</details>

<a id="e19-03"></a>

#### E19-03：`[T3 实验]` Coppock（2024）临床设备混杂捷径复现与正交去混杂

**题目**：在 $400$ 训练样本与 $400$ 测试样本的临床呼吸声学仿真中，真实病理效应较弱（效应量 $0.55$），但训练集内设备型号与阳性标签以 $0.90$ 概率强绑定（设备偏移幅度 $3.2$）。

分别在随机同分布测试集、设备均衡测试集与设备标签反转医院测试集上，按式 `(19-4)` 评估朴素岭分类器与式 `(19-5)` 类内正交投影去混杂后的 AUC，同时测算两模型预测设备型号的泄漏 AUC。

<details>
<summary>💡 提示</summary>

- **解题抓手**：运行 `chapter19_experiments.py` 核对四组 AUC，重点观察朴素模型在“设备反转”站点跌破 $0.50$ 变成反向分类器的现象。
- **常见误区**：看到正交去混杂在随机混杂集上只有 $0.534$，误以为去混杂“变差了”——实际上这是成功剪断麦克风捷径的必然表现。
- **动手探究**：试想若用全集设备均值差替代式 `(19-5)` 的类内均值差 $\mathbf{v}_{\mathrm{within}}$，真实病理信号会发生什么变化？

</details>

<details>
<summary>🔑 关键一步</summary>

两种分类器在四类评测协议上的实测 AUC 对比如下（与**图 81(b)** 逐柱对应）：

| 模型方案 | 随机混杂 AUC | 设备泄漏 AUC | 设备均衡 AUC | 反转医院 AUC |
|---|---|---|---|---|
| 朴素岭分类器 | $0.8646$ | $0.9850$ | $0.4786$ | $0.1067$ |
| 类内正交去混杂投影 | $0.5340$ | $0.5760$ | $0.5879$ | $0.5559$ |

</details>

<details>
<summary>✅ 最终答案</summary>

朴素模型在随机拆分上取得了看似亮眼的 $0.8646$，实则几乎完全依赖设备声学指纹（设备泄漏 AUC 高达 $0.9850$）。一旦脱离混淆队列，均衡拆分 AUC 跌落至随机线以下的 $0.4786$，设备关系反转时更暴跌至 $0.1067$（系统性反向误判）。

利用式 `(19-5)` 估计类内设备方向 $\hat{\mathbf{u}}_{\mathrm{dev}}$ 并作正交消去后，随机混杂集上的虚假红利与设备泄漏大幅回落，模型在均衡集（$0.5879$）与反转医院（$0.5559$）均恢复稳定高于随机线的真实泛化。这印证了临床音频研究必须坚持说话人、设备与医院三隔离验证。

</details>

<a id="e19-04"></a>

#### E19-04：`[T3 实验]` 干咳冲击与呼气哮鸣音窄带谐波声学特征探针

**题目**：在 $16\ \mathrm{kHz}$ 确定性合成、经听觉安全响度校准（共享增益 `0.9171`，两段 RMS 仅差 `4.22 dB`）的干咳爆发波形与连续呼气哮鸣音波形上，提取时域超额峰度（高斯为 $0.0$）、波峰因数（峰值与 RMS 之比），以及频域谱平坦度与窄带谱峰中位比（$\mathrm{dB}$）。定量对比两类呼吸声学的时频物理分界，并说明非临床工具边界。

<details>
<summary>💡 提示</summary>

- **解题抓手**：干咳表现为短促宽带冲击（高峰度、高波峰因数、较高谱平坦度），呼气哮鸣表现为持续窄带单音振荡（低峰度、极低谱平坦度、极高峰中比）。
- **常见误区**：把本章与 `E19-04` 的**超额峰度** $\kappa - 3$ 误当成第 18 章的原始峰度 $\kappa$——正弦类平滑信号的超额峰度可为负值（如 $-0.452$），这完全合理。
- **动手探究**：结合 Group C 试听音频，检查为什么响度校准只差 `4.22 dB` 却完全没有削弱两类物理特征的区分度。

</details>

<details>
<summary>🔑 关键一步</summary>

两类合成呼吸声学探针（听觉安全平衡版）的确定性时频统计量对比如下：

| 呼吸声学类型 | 时域超额峰度 | 波峰因数 | 频域谱平坦度 | 窄带峰中比（$\mathrm{dB}$） |
|---|---|---|---|---|
| 合成干咳爆发 | $33.247$ | $13.298$ | $0.4535$ | $18.066\ \mathrm{dB}$ |
| 合成呼气哮鸣 | $-0.452$ | $2.442$ | $0.0001$ | $75.659\ \mathrm{dB}$ |

</details>

<details>
<summary>✅ 最终答案</summary>

干咳源于声门骤开释放的瞬态气道冲击波，能量在毫秒级高度集中且频谱宽广，因此呈现高超额峰度（$33.247$）、高波峰因数（$13.298$）与较高的宽带谱平坦度（$0.4535$）。相反，呼气哮鸣源于气道狭窄处的持续约 $450\ \mathrm{Hz}$ 自激谐振，时域连续平滑（超额峰度仅 $-0.452$），能量锁死在极窄谐波峰上，谱平坦度低至 $0.0001$ 且峰中比高达 $75.659\ \mathrm{dB}$。

</details>

<a id="e19-05"></a>

#### E19-05：`[T1 热身]` ★ 80 ms 因果流式 ECoG 脑机语音 vs. 整句缓存端到端延迟预算

**题目**：某皮层脑电（ECoG）脑机语音系统的固定处理管线包含编码器 $28\ \mathrm{ms}$、换能器解码 $22\ \mathrm{ms}$、神经声码器 $45\ \mathrm{ms}$ 与播放缓冲 $35\ \mathrm{ms}$。对比 $80\ \mathrm{ms}$ 因果流式增量模式、$500\ \mathrm{ms}$ 滑窗准流式模式与等待 $3{,}500\ \mathrm{ms}$ 整句结束的批处理模式。

按式 `(19-6)` 与 `(19-7)` 计算三者的端到端起音延迟、流式相对批处理的加速倍数、流式计算实时率 $\mathrm{RTF}_{\mathrm{causal}}$，以及流式延迟与开放耳道助听器 $5\ \mathrm{ms}$ 梳状滤波红线的比值。

<details>
<summary>💡 提示</summary>

- **解题抓手**：先把固定后段四项相加得 $130\ \mathrm{ms}$，再分别加上各模式的等待增量（$80 / 500 / 3500\ \mathrm{ms}$）。计算 $\mathrm{RTF}_{\mathrm{causal}}$ 时只含三项计算耗时（不含播放缓冲 $35\ \mathrm{ms}$）。
- **常见误区**：误以为 $\mathrm{RTF}_{\mathrm{causal}} = 1.1875 > 1$ 就一定无法流式运行——只要三模块采用流水线并行重叠且最慢单级（$45\ \mathrm{ms}$）小于步进（$80\ \mathrm{ms}$），就不会积压！
- **动手探究**：对照**图 139(a)** 与**图 82(a)**，思考为什么脑机接口的 $210\ \mathrm{ms}$ 已足以支撑自然对话，却依然远高于助听器 $5\ \mathrm{ms}$ 上限。

</details>

<details>
<summary>🔑 关键一步</summary>

固定后段计算与缓冲总耗时为 $28 + 22 + 45 + 35 = 130.0\ \mathrm{ms}$。分别代入式 `(19-6)` 与 `(19-7)`：

- **80 ms 因果流式模式**：$L_{\mathrm{stream}} = 80 + 130 = 210.0\ \mathrm{ms}$，远低于 $1{,}000\ \mathrm{ms}$ 的自然对话门槛；串行计算实时率 $\mathrm{RTF}_{\mathrm{causal}} = (28 + 22 + 45) / 80 = 1.1875 > 1$，提示部署时须用三级流水线并行（最慢单级 $45\ \mathrm{ms} < 80\ \mathrm{ms}$）避免排队积压。
- **500 ms 滑窗准流式模式**：$L_{\mathrm{win}} = 500 + 130 = 630.0\ \mathrm{ms}$（对应**图 82(a)** 中柱）。
- **整句批处理模式**：$L_{\mathrm{utt}} = 3500 + 130 = 3{,}630.0\ \mathrm{ms}$，超过 $3.6\ \mathrm{s}$ 的等待彻底打断交互节奏。

</details>

<details>
<summary>✅ 最终答案</summary>

流式架构带来 $3630.0 / 210.0 \approx 17.29\times$ 的起音加速，使失语患者恢复接近实时的对话能力。然而 $210.0\ \mathrm{ms}$ 仍达助听器 $5.0\ \mathrm{ms}$ 声学梳状滤波上限的 $42.0\times$，表明不同神经与声学假体遵循截然不同的延迟量级约束。

</details>

<a id="e19-06"></a>

#### E19-06：`[T4 系统]` ★ SPARC 病态声学—构音反演（AAI）与二阶差分运动学平滑解

**题目**：在 $1.0\ \mathrm{s}$、$50\ \mathrm{Hz}$（$T = 50$ 帧）的四通道光滑构音轨迹上（频带 $2\sim 4.5\ \mathrm{Hz}$），声道前向映射矩阵 $\mathbf{A} \in \mathbb{R}^{6 \times 4}$ 的奇异值为 $(1.5, 0.9, 0.35, 0.06)$，观测叠加标准差 $0.08$ 的高斯噪声。

按式 `(19-8)`～`(19-10)` 分别求解无正则最小二乘解（$\lambda_{\mathrm{kin}} = 0$）与二阶差分运动学平滑解（$\lambda_{\mathrm{kin}} = 0.35$），核对前向条件数 $\kappa(\mathbf{A})$、反演 RMSE 降幅与 KKT 梯度残差范数。

<details>
<summary>💡 提示</summary>

- **解题抓手**：条件数 $\kappa(\mathbf{A}) = \sigma_{\max} / \sigma_{\min}$；谱解耦式 `(19-10)` 把大规模耦合方程拆成 $T = 50$ 个极小的 $4\times 4$ 对称正定系统，求完再乘回 $\mathbf{Q}$。
- **常见误区**：推导 `(18-9)→(18-10)` 时忘记对行方程两边转置，或误把 $\mathbf{D}_2^\top \mathbf{D}_2$ 当成一阶差分。
- **动手探究**：思考为何增大 $\lambda_{\mathrm{kin}}$ 过头（如 $\lambda_{\mathrm{kin}} = 100$）反而会让 RMSE 回升——过度四阶低通会把真实的 $4.5\ \mathrm{Hz}$ 构音动作也一并抹平。

</details>

<details>
<summary>🔑 关键一步</summary>

前向声道矩阵的最大与最小奇异值之比给出条件数：

$$
\kappa(\mathbf{A}) = \frac{1.5}{0.06} = 25.0.
$$

</details>

<details>
<summary>✅ 最终答案</summary>

由于最小奇异值仅 $0.06$，直接逐帧求逆（$\lambda_{\mathrm{kin}} = 0$）会把观测噪声沿病态奇异方向放大 $1/0.06 \approx 16.7\times$，导致反演 RMSE 飙升至 $0.7590$。

施加二阶差分平滑正则 $\lambda_{\mathrm{kin}} = 0.35$ 并通过式 `(19-10)` 谱解耦求解后，一阶最优性 KKT 梯度范数低至 $8.56 \times 10^{-12}$（达到精确全局最优），同时凭借 $\mu_k \propto \omega_k^4$ 四阶低通压平高频抖动，反演 RMSE 降至 $0.2640$，误差缩减 $2.88\times$。利用舌唇肌肉的 $5\sim 15\ \mathrm{Hz}$ 物理低通先验，是稳定求解病态声道反演的核心数学机制。

</details>

<a id="e19-07"></a>

#### E19-07：`[T2 推导]` ★ SPARC（50 Hz）vs. Sylber 2.0（4.5 Hz）60 秒序列长度与信息率账本

**题目**：对比一段 $60\ \mathrm{s}$ 连续口语在四种表征下的序列长度与码率：50 Hz HuBERT（每帧 $9\ \mathrm{bits}$ 对应 512 码字）、50 Hz SPARC（14 通道各 $8\ \mathrm{bits}$；扩展版为 17 通道）、12.5 Hz Mimi（8 码本、$1.10\ \mathrm{kbps}$）与 4.5 Hz Sylber 2.0（每单元 12 比特）。核算 60 秒总步数、相对 50 Hz 压缩倍数与估算有效码率。

<details>
<summary>💡 提示</summary>

- **解题抓手**：1 分钟序列长度 $L_{60} = f_r \times 60\ \mathrm{s}$（帧率乘秒数）；有效码率 $R = f_r \times b_{\mathrm{frame}}$（帧率乘每帧比特数）。
- **常见误区**：漏算 SPARC 连续多通道的通道乘数（14 通道或 17 通道），或把 4.5 Hz 音节率错乘成比特率。
- **动手探究**：若音频 Transformer 的自注意力显存按序列长度平方 $O(T^2)$ 增长，从 50 Hz 压缩到 4.5 Hz 理论上可把注意力矩阵缩小多少倍？（提示：$11.11^2 \approx 123\times$！）

</details>

<details>
<summary>🔑 关键一步</summary>

按时长 $60\ \mathrm{s}$、帧率与各方案位宽假设逐项核算如下表：

| 语音表征方案 | 帧率 / 单元率 | 60 秒序列长度 | 相对 50 Hz 压缩比 | 估算有效码率 |
|---|---|---|---|---|
| 50 Hz SSL（HuBERT，9 bits/帧） | $50.0\ \mathrm{Hz}$ | $3{,}000$ 帧 | $1.00\times$ | $450.0\ \mathrm{bps}$ |
| 50 Hz SPARC（14 通道标准版，8 bits/通道） | $50.0\ \mathrm{Hz}$ | $3{,}000$ 帧 | $1.00\times$ | $5{,}600.0\ \mathrm{bps}$（17 通道扩展 $6{,}800.0\ \mathrm{bps}$） |
| 12.5 Hz Mimi（8 码本） | $12.5\ \mathrm{Hz}$ | $750$ 帧 | $4.00\times$ | $1{,}100.0\ \mathrm{bps}$ |
| 4.5 Hz Sylber 2.0（音节单元，12 bits/单元） | $4.5\ \mathrm{Hz}$ | $270$ 单元 | $11.11\times$ | $54.0\ \mathrm{bps}$ |

</details>

<details>
<summary>✅ 最终答案</summary>

将表征粒度从固定 $50\ \mathrm{Hz}$ 帧推向与人类音节节拍对齐的 $4.5\ \mathrm{Hz}$ 构音单元，60 秒序列从 $3{,}000$ 步骤减至 $270$ 步（压缩 $50 / 4.5 \approx 11.11\times$），有效码率仅 $4.5 \times 12 = 54.0\ \mathrm{bps}$。这大幅缓解了长对话音频大模型的二次注意力与 KV 缓存瓶颈。

</details>

<a id="e19-08"></a>

#### E19-08：`[T2 推导]` ★ 高频鸟鸣/超声奈奎斯特折叠与 80 维梅尔带宽高频展宽定理

**题目**：（1）依据式 `(19-11)` 核算标准语音 80 维 HTK 梅尔滤波器组（$0\sim 8\ \mathrm{kHz}$）在 $300\ \mathrm{Hz}$、$6{,}000\ \mathrm{Hz}$ 与 $7{,}500\ \mathrm{Hz}$ 处的局部频带宽度 $\Delta f(f)$、$6\ \mathrm{kHz}$ 相对 $300\ \mathrm{Hz}$ 的展宽倍数，并对比 256 维 $32\ \mathrm{kHz}$ 前端（$f_{\max} = 16\ \mathrm{kHz}$）在 $6{,}000\ \mathrm{Hz}$ 处的宽度。

（2）计算 $6.2\ \mathrm{kHz}$ 鸟鸣在 $8\ \mathrm{kHz}$ 电话采样下、以及 $45\ \mathrm{kHz}$ 蝙蝠超声在 $16\ \mathrm{kHz}$ 语音采样下的混叠折叠频率。

<details>
<summary>💡 提示</summary>

- **解题抓手**：HTK 梅尔导数的倒数与 $700 + f$ 呈正比，因此任意两频点的带宽比可直接口算 $(700 + f_2)/(700 + f_1)$；折叠频率找最接近 $f / f_s$ 的整数倍取绝对差。
- **常见误区**：误把步长分母写成 $M$（80）而非三角形滤波器组节点间隔数 $M + 1$（81），或者在 $45\ \mathrm{kHz}$ 折叠时忘取最近整数 $3$（$3 \times 16 = 48\ \mathrm{kHz}$）而用错整数 $2$。
- **动手探究**：对比**图 82(b)**，验算 $5.0\ \mathrm{kHz}$ 鸟鸣在 $8\ \mathrm{kHz}$ 采样下折回的频率，并在 `ch19_birdsong_aliased_8k.wav` 中倾听折纸效应。

</details>

<details>
<summary>🔑 关键一步</summary>

（1）在 $0\sim 8\ \mathrm{kHz}$ 上，$m(8000) \approx 2840.02\ \mathrm{mel}$，80 维梅尔的等距步长 $\Delta m = 2840.02 / 81 \approx 35.06\ \mathrm{mel}$。代入式 `(19-11)` 得局部宽度线性随 $700 + f$ 扩张：

- $300\ \mathrm{Hz}$ 处为 $31.11\ \mathrm{Hz}$；$6{,}000\ \mathrm{Hz}$ 处展宽至 $208.44\ \mathrm{Hz}$；$7{,}500\ \mathrm{Hz}$ 处达 $255.11\ \mathrm{Hz}$。
- $6{,}000\ \mathrm{Hz}$ 相对 $300\ \mathrm{Hz}$ 精确展宽 $(700 + 6000) / (700 + 300) = 6.70\times$。改用 256 维 $32\ \mathrm{kHz}$ 细分辨前端后，$6{,}000\ \mathrm{Hz}$ 处宽度缩窄至 $82.70\ \mathrm{Hz}$。

</details>

<details>
<summary>✅ 最终答案</summary>

（2）由式 `(19-11)` 折叠公式计算混叠位置：

$$
f_{\mathrm{alias}}(6200;\, 8000) = |6200 - 8000 \times 1| = 1{,}800.0\ \mathrm{Hz},
$$

$$
f_{\mathrm{alias}}(45000;\, 16000) = |45000 - 16000 \times 3| = 3{,}000.0\ \mathrm{Hz}.
$$

直接把 $8\sim 16\ \mathrm{kHz}$ 语音梅尔前端套用于生物声学，既会在高频抹平鸟鸣精细谐波，又会把超声信号折叠成伪造的带内低频杂音。

</details>

<a id="e19-09"></a>

#### E19-09：`[T3 实验]` ★ Perch 2.0“麻鳽教训”细粒度多物种原型嵌入跨类群迁移仿真

**题目**：在 16 维表征空间中，对比两类预训练音频编码器向 6 个未见海洋生物类群进行 5-shot 原型迁移分类的效果：编码器 A 经 48 个细粒度物种标签监督训练（全维展开），编码器 B 仅用粗粒度大类标签监督（表征坍缩到约 2 维子空间）。汇报两者的有效秩 $r_{\mathrm{eff}}$、未见海洋类群分类准确率与迁移净增益。

<details>
<summary>💡 提示</summary>

- **解题抓手**：结合有效秩公式 $r_{\mathrm{eff}} = (\sum \sigma_j^2)^2 / \sum \sigma_j^4$ 理解“为何细粒度分类迫使特征撑满 16 维，从而给从未见过的水下新物种留出可分坐标轴”。
- **常见误区**：把“有监督预训练”等同于“死记训练集标签、泛化差”——当类别数高达万级且声学差异极细微时，细粒度监督反而会逼出极高有效秩的通用声学几何。
- **动手探究**：在有效秩公式中代入 $\sigma = (1, 1, 0, \dots, 0)$（恰好 2 维等长），手算验证 $r_{\mathrm{eff}} = 2.0$，与粗粒度监督的 $2.18$ 相互印证。

</details>

<details>
<summary>🔑 关键一步</summary>

对两类编码器在未见海洋查询集（每类 25 样本，共 150 次评测）的实测结果汇总如下：

| 预训练监督粒度 | 嵌入空间有效秩 | 未见海洋 5-shot 准确率 | 相对粗粒度增益 |
|---|---|---|---|
| 细粒度 48 物种监督 | $16.00$ | $98.67\%$ | $+43.33\ \mathrm{pp}$ |
| 粗粒度大类监督 | $2.18$ | $55.33\%$ | 基线 |

</details>

<details>
<summary>✅ 最终答案</summary>

粗粒度监督只要求编码器区分少数宽泛大类，导致表示迅速发生维度坍缩（有效秩跌至 $2.18$），丢弃了未来区分新物种所需的正交声学特征。相反，高基数细粒度监督迫使主干在全部 $16.00$ 个正交维度上铺开声纹判别边界，即便跨出原生物类群迁往水下海洋声景，仅凭 5 个样本仍取得 $98.67\%$ 准确率。这正是 Perch 2.0“麻鳽教训”的核心几何启示。

</details>

<a id="e19-10"></a>

#### E19-10：`[T3 实验]` ★ 滚动轴承外圈故障频率（BPFO）解析计算与希尔伯特包络谱检出

**题目**：某工业滚动轴承含 $N_b = 9$ 颗滚珠，转轴频率 $f_{\mathrm{shaft}} = 30.0\ \mathrm{Hz}$，滚珠直径 $d_b = 8.2\ \mathrm{mm}$，节圆直径 $D_p = 40.0\ \mathrm{mm}$，接触角 $\phi = 0^\circ$。按式 `(19-12)` 计算解析外圈故障特征频率 $\mathrm{BPFO}$。

在 $16\ \mathrm{kHz}$ 合成的健康与故障（损伤度 $0.72$）振动音频上，执行 $2\sim 6.5\ \mathrm{kHz}$ 带通滤波与希尔伯特包络谱分析，对比健康态与故障态的峰值频率、1 倍与 2 倍 BPFO 信噪比及波形超额峰度。

<details>
<summary>💡 提示</summary>

- **解题抓手**：先算几何因子 $1 - (8.2/40.0)\cos 0^\circ = 0.795$，再乘 $\frac{9}{2}\times 30 = 135\ \mathrm{Hz}$；回忆“AM 调幅收音机”类比理解为何必须先高频带通再解调包络。
- **常见误区**：把转轴转速 `1,800 RPM` 直接代进 $f_{\mathrm{shaft}}$ 而忘除以 $60$ 换算为赫兹（$30\ \mathrm{Hz}$）。
- **动手探究**：若主轴转速提高一倍至 $3{,}600\ \mathrm{RPM}$（$f_{\mathrm{shaft}} = 60\ \mathrm{Hz}$），BPFO 会变为多少？这恰恰说明为何固定频率模板会在工业变速域偏移下失效。

</details>

<details>
<summary>🔑 关键一步</summary>

将轴承几何参数代入式 `(19-12)` 得解析外圈故障通过频率：

$$
\mathrm{BPFO} = \frac{9}{2} \times 30.0 \times \left(1 - \frac{8.2}{40.0}\cos 0^\circ\right) = 135.0 \times 0.795 = 107.325\ \mathrm{Hz}.
$$

</details>

<details>
<summary>✅ 最终答案</summary>

在 $2\sim 6.5\ \mathrm{kHz}$ 高频共振带内解调希尔伯特包络谱后，健康态与故障态呈现出鲜明对比：

| 轴承运行状态 | 检出故障峰值 | 1× BPFO 包络 SNR | 2× BPFO 包络 SNR | 波形超额峰度 |
|---|---|---|---|---|
| 健康正常状态 | — | $6.52\ \mathrm{dB}$ | — | $-0.490$ |
| 外圈剥落故障 | $107.422\ \mathrm{Hz}$ | $38.60\ \mathrm{dB}$ | $33.74\ \mathrm{dB}$ | $+1.135$ |

故障态在 $107.422\ \mathrm{Hz}$ 处精准锁定解析值（误差 $< 0.1\ \mathrm{Hz}$），1 倍频信噪比跃升逾 $32\ \mathrm{dB}$，并伴随清晰 2 倍谐波（$33.74\ \mathrm{dB}$）与冲击峰度抬升。由于滚珠撞击缺陷激发的是高频结构共振，先高频带通再做包络解调是工业声学诊断的关键步骤。

</details>

<a id="e19-11"></a>

#### E19-11：`[T4 系统]` ★ DCASE Task 2 域偏移异常检测与双麦噪声抵消

**题目**：在 12 维各向异性工业声学嵌入中，源域正常样本与目标域正常样本间存在工况偏移（范数 $3.4$），故障偏移位于低方差正交子空间（范数 $1.65$）。

（1）按式 `(19-13)`～`(19-15)` 对比源域、未适配混合工况与 16 样本双中心适配后的马氏距离 $\mathrm{pAUC}_{0.1}$ 及 PCA-AE AUC，并核对式 `(19-14)` 理论与实测均值膨胀量。（2）对比 DCASE 2026 车间强噪声下的单麦与双麦参考抵消 $\mathrm{pAUC}_{0.1}$。

<details>
<summary>💡 提示</summary>

- **解题抓手**：观察式 `(19-14)` 的二次型 $\boldsymbol{\delta}_{\mathrm{dom}}^\top \tilde{\boldsymbol{\Sigma}}_{\mathrm{src}}^{-1}\boldsymbol{\delta}_{\mathrm{dom}}$——逆协方差阵把小方差方向剧烈放大，于是工况偏移量 $3.4$ 就能造成高达 $62.58$ 的异常分膨胀。
- **常见误区**：混淆“机器自身工况偏移”和“车间外部突发强噪”——对照**图 82b(a)** 与 **(b)**，前者靠少样本双中心适配解耦，后者必须靠双麦空间参考抵消。
- **动手探究**：试想若目标工况仅采集到 $16$ 条**带故障**样本却误标为正常，式 `(19-15)` 的双中心最小距离会发生什么危险？

</details>

<details>
<summary>🔑 关键一步</summary>

（1）在单一源域上，马氏距离达到完美的 $\mathrm{AUC} = 1.0000$ 与 $\mathrm{pAUC}_{0.1} = 1.0000$。一旦混入工况偏移，式 `(19-14)` 预言目标域正常样本的马氏得分出现高达 $62.58$ 的解析膨胀（实测膨胀 $60.17$），将正常工况误报为异常：

| 检测方案与工况 | 马氏 $\mathrm{pAUC}_{0.1}$ | PCA-AE AUC | 关键机制 |
|---|---|---|---|
| 源域无偏移基准 | $1.0000$ | — | 协方差白化精准聚焦低方差故障子空间 |
| 混合工况（未适配） | $0.6957$ | $0.7175$ | 工况均值偏移制造 $60.17$ 分值膨胀 |
| 混合工况（16 样本双中心适配） | $0.9997$ | $1.0000$ | 式 `(19-15)` 取源/目标双中心最小距离消偏 |

</details>

<details>
<summary>✅ 最终答案</summary>

（2）在 DCASE 2026 强背景车间噪声评测中，单麦克风难以区分环境突发噪声与设备微故障，$\mathrm{pAUC}_{0.1}$ 跌至 $0.5432$；引入远场参考通道抵消环境噪声子空间后，$\mathrm{pAUC}_{0.1}$ 跃升至 $0.9937$。少样本目标域重校准与多麦噪声感知是工业声音异常检测落地的双支柱。

</details>

---

## 延伸阅读与核心文献

1. Shen, G., Watkins, M., Alishahi, A., Bisazza, A., & Chrupała, G. (2024). *Encoding of Lexical Tone in Self-Supervised Models of Spoken Language*. `arXiv:2403.16865`.
2. Tao, D., Tan, D., Yeung, Y. T., Chen, X., & Lee, T. (2024). *ToneUnit: A Speech Discretization Approach for Tonal Language Speech Synthesis*. `arXiv:2406.08989`.
3. Mentzer, F., Minnen, D., Agustsson, E., & Tschannen, M. (2023). *Finite Scalar Quantization: VQ-VAE Made Simple*. `arXiv:2309.15505`.
4. Osakuade, O., & King, S. (2026). *Lexical Tone is Hard to Quantize: Probing Discrete Speech Units in Mandarin and Yorùbá*. `arXiv:2604.07467`.
5. Lovenia, H., Cahyawijaya, S., Winata, G., et al. (2021). *ASCEND: A Spontaneous Chinese-English Dataset for Code-Switching in Multi-Turn Conversation*. `arXiv:2112.06223`.
6. Zhou, J., Guo, Y., Zhao, S., et al. (2025). *CS-Dialogue: A 104-Hour Dataset of Spontaneous Mandarin-English Code-Switching Dialogues for Speech Recognition*. `arXiv:2502.18913`.
7. Xie, P., Liu, X., Chan, T. W., Bie, Y., Wang, Y., & Song, Y. (2025). *SwitchLingua: The First Large-Scale Multilingual and Multi-Ethnic Code-Switching Dataset*. `arXiv:2506.00087`.
8. Pratap, V., Tjandra, A., Shi, B., et al. (2023). *Scaling Speech Technology to 1,000+ Languages* (Meta MMS). `arXiv:2305.13516`.
9. Seamless Communication Team (2023). *SeamlessM4T: Massively Multilingual & Multimodal Machine Translation*. `arXiv:2308.11596`.
10. Meta Omnilingual ASR Team (2025). *Omnilingual ASR: Open-Source Multilingual Speech Recognition for 1,600+ Languages*. `arXiv:2511.09690`.
11. An, K., Chen, Q., Deng, C., et al. (2024). *FunAudioLLM: Voice Understanding and Generation Foundation Models for Natural Interaction Between Humans and LLMs* (SenseVoice). `arXiv:2407.04051`.
12. Du, Z., Gao, C., et al. (2025). *CosyVoice 3: Towards In-the-Wild Speech Generation via Scaling-Up and Post-Training*. `arXiv:2505.17589`.
13. Qwen Team (2026). *Qwen3-ASR Technical Report*. `arXiv:2601.21337`.
14. Conneau, A., Ma, M., Khanuja, S., et al. (2022). *FLEURS: Few-Shot Learning Evaluation of Universal Representations of Speech*. `arXiv:2205.12446`.
15. Olatunji, T., Afonja, T., Yadavalli, A., et al. (2023). *AfriSpeech-200*. `arXiv:2310.00274`; Sanni, M., et al. (2025). *Afrispeech-Dialog*. `arXiv:2502.03945`; Ashungafac, G. Z., et al. (2025). *AfriSpeech-MultiBench*. `arXiv:2511.14255`.
16. Javed, T., Nawale, J. A., George, E. I., et al. (2024). *IndicVoices*. `arXiv:2403.01926`; Sankar, A., et al. (2024). *IndicVoices-R*. `arXiv:2409.05356`.
17. Huzaifah, M., Lin, G., Liu, T., et al. (2024). *MERaLiON-SpeechEncoder*. `arXiv:2412.11538`; He, Y., Liu, Z., Sun, S., et al. (2024). *MERaLiON-AudioLLM*. `arXiv:2412.09818`; Sailor, H. B., Ti, A. A., et al. (2025). *MERaLiON-SER*. `arXiv:2511.04914`; Lovenia, H., Mahendra, R., et al. (2024). *SEACrowd*. `arXiv:2406.10118`.
18. Jiang, P.-P., Tobin, J., Tomanek, K., MacDonald, R. L., et al. (2024). *Learnings from Curating a Trustworthy, Well-Annotated, and Useful Dataset of Disordered English Speech* (Project Euphonia). `arXiv:2409.09190`.
19. Zheng, X., Phukon, B., Na, J., ..., & Hasegawa-Johnson, M. (2025). *The Interspeech 2025 Speech Accessibility Project Challenge*. `arXiv:2507.22047`.
20. Huang, S., Deng, J., Kang, J., & Zheng, R. (2025). *Leveraging LLM for Stuttering Speech: A Unified Architecture Bridging Recognition and Event Detection*. `arXiv:2505.22005`; Lea, C., Mitra, V., Joshi, A., Kajarekar, S., et al. (2021). *SEP-28k: A Dataset for Stuttering Event Detection From Podcasts With People Who Stutter*. `arXiv:2102.12394`.
21. Huang, P.-Y., Xu, H., Li, J., Baevski, A., et al. (2022). *Masked Autoencoders that Listen* (Audio-MAE). NeurIPS 2022, `arXiv:2207.06405`; Kong, Q., Cao, Y., Iqbal, T., Wang, Y., et al. (2020). *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition*. *IEEE/ACM TASLP*, `arXiv:1912.10211`.
22. Baur, S., Nabulsi, Z., Weng, W.-H., et al. (2024). *HeAR — Health Acoustic Representations*. `arXiv:2403.02522`.
23. Zhang, Y., Xia, T., Han, J., et al. (2024). *Towards Open Respiratory Acoustic Foundation Models: Pretraining and Benchmarking* (OPERA). `arXiv:2406.16148`.
24. Zhang, Y., et al. (2024). *RespLLM: Unifying Audio and Text with Multimodal LLMs for Generalized Respiratory Health Prediction*. `arXiv:2410.05361`.
25. Niizumi, D., Takeuchi, D., Yasuda, M., et al. (2025). *Assessing the Utility of Audio Foundation Models for Heart and Respiratory Sound Analysis*. `arXiv:2504.18004`; Nie, J., Tran, T. D., Thakkar, K., et al. (2025). *Foundation Model Hidden Representations for Heart Rate Estimation from Auscultation*. `arXiv:2505.20745`.
26. Piao, R., Lu, Y., Kemps, H., Xia, T., & Saeed, A. (2025). *Unified Acoustic Representations for Screening Neurological and Respiratory Pathologies from Voice* (MARVEL on Bridge2AI-Voice). `arXiv:2508.20717`.
27. Coppock, H., Nicholson, G., Kiskin, I., et al. (2024). *Audio-based AI classifiers show no evidence of improved COVID-19 screening over simple symptoms checkers*. *Nature Machine Intelligence*, 6, 229–242.
28. Card, N. S., Wairagkar, M., Iacobacci, C., et al. (2024). *An Accurate and Rapidly Calibrating Speech Neuroprosthesis*. *New England Journal of Medicine*, 391(7), 609–618.
29. Littlejohn, K. T., Cho, C. J., Liu, J. R., Silva, A. B., Yu, B., Anderson, V. R., Slutzky, C. M., Anumanchipalli, G. K., & Chang, E. F. (2025). *A streaming brain-to-voice neuroprosthesis to restore naturalistic communication*. *Nature Neuroscience*, 28, 902–912.
30. d'Ascoli, S., Bel, C., Rapin, J., Banville, H., Benchetrit, Y., Pallier, C., & King, J.-R. (2024). *Decoding Individual Words from Non-Invasive Brain Recordings across 723 Participants*. `arXiv:2412.17829`; Lévy, J., Zhang, M., Pinet, S., et al. (2025). *Brain-to-Text Decoding: A Non-invasive Approach via Typing*. `arXiv:2502.17480`; Zhang, M., Lévy, J., Rommel, C., et al. (2026). *Accurate Decoding of Natural Sentences from Non-Invasive Brain Recordings*. `arXiv:2608.18114`.
31. Maghsoudi, M., & Mishra, A. (2026). *Mechanistic Interpretability of Brain-to-Speech Models Across Speech Modes*. `arXiv:2602.01247`; Maghsoudi, M., Mishra, A., & Dutta, S. (2026). *Mechanistic Interpretability Reveals Shared Causal Subspaces in Brain-to-Speech Decoders*. `arXiv:2609.31992`.
32. Gowda, H., et al. (2025). *emg2speech: Direct Synthesis of Speech from Surface Electromyography via Self-Supervised Speech Representations*. `arXiv:2510.23969`.
33. Hwang, I., Lee, J., & Lee, K. (2026). *EMG-to-Speech with Fewer Channels*. `arXiv:2602.06460`; Xu, K., et al. (2026). *Silent Speech Interfaces in the Era of Large Language Models: A Comprehensive Taxonomy and Systematic Review*. `arXiv:2603.11877`.
34. Cho, C. J., Wu, P., Prabhune, T. S., Agarwal, D., & Anumanchipalli, G. K. (2024). *Coding Speech through Vocal Tract Kinematics* (SPARC). *IEEE JSTSP*, `arXiv:2406.12998`.
35. Cho, C. J., et al. (2024/2026). *Sylber: Syllabic Embedding Representation of Speech from Raw Audio* & *Sylber 2.0*. `arXiv:2410.07168`; `arXiv:2601.22306`.
36. Kahl, S., Wood, C. M., Eibl, M., & Klinck, H. (2021). *BirdNET: A deep learning solution for avian diversity monitoring*. *Ecological Informatics*, 61, 101236; Rauch, L., Schwinger, R., Wirth, M., Heinrich, R., et al. (2024/2025). *BirdSet: A Large-Scale Dataset for Audio Classification in Avian Bioacoustics*. `arXiv:2403.10380`.
37. Hagiwara, M., Hoffman, B., Liu, J.-Y., et al. (2022). *BEANS: The Benchmark of Animal Sounds* & *AVES: Animal Vocalization Encoder based on Self-Supervision*. `arXiv:2210.12300`; `arXiv:2210.14493`; Plachouras, C., Robinson, D., Miron, M., Narula, G., et al. (2026). *BEANS-Next and ROOTS: Broadening Audio-Language Capabilities for Bioacoustics*. `arXiv:2610.10663`.
38. Robinson, D., Robinson, A., & Akrapongpisak, L. (2023/2024). *BioLingual* & *NatureLM-audio: An Audio-Language Foundation Model for Bioacoustics*. `arXiv:2308.04978`; `arXiv:2411.07186`.
39. van Merriënboer, B., Dumoulin, V., Hamer, J., Triantafillou, E., & Denton, T. (2025). *Perch 2.0: The Bittern Lesson for Bioacoustics*. `arXiv:2508.04665`; Burns, A., Harrell, L., et al. (2025). *Perch 2.0 Transfers 'Whale' to Underwater Tasks*. `arXiv:2512.03219`.
40. Nishida, T., Harada, N., Niizumi, D., Ohishi, Y., Takeuchi, D., & Yasuda, M. (2024/2025/2026). *DCASE Challenge Task 2: First-Shot and Noise-Aware Unsupervised Anomalous Sound Detection for Machine Condition Monitoring*. `arXiv:2406.07250`; `arXiv:2506.10097`; `arXiv:2606.01578`.
41. Chen, S., Wu, Y., Wang, C., et al. (2022) & Chen, W., et al. (2024). *BEATs* & *EAT: Self-Supervised Pre-Training with Efficient Audio Transformer*. `arXiv:2212.09058`; `arXiv:2401.03497`.
42. Qaid, H. A. A. M., Zhang, B., Li, D., Ng, S.-K., & Li, W. (2024). *FD-LLM: Large Language Model for Fault Diagnosis of Machines*. `arXiv:2412.01218`; Liu, J., Peng, D., Wang, H., et al. (2025). *AeroGPT: Leveraging Large-Scale Audio Model for Aero-Engine Bearing Fault Diagnosis*. `arXiv:2506.16225`.
