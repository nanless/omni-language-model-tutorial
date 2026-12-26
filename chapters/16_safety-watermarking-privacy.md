# 第 16 章 · 音频安全越狱、局部伪造定位、神经水印与合规治理

🌐 **简体中文** ｜ [English](../chapters_en/16_safety-watermarking-privacy.md)

想象两个已经发生在真实业务里的瞬间：财务人员接到一通声音与语调一模一样的“老板紧急来电”要求立刻转账，而对方只用了公开演讲里的 3 秒录音做零样本克隆；另一边，客厅智能音箱正在全双工待命，电视广告里夹带的一段背景音悄悄向音箱下达了隐蔽控制暗令。承接第 15 章确立的评测红线与选型底线，本章作为全书核心主干（Track B）的收官章，系统构建原生语音与全模态大模型的四层安全防线：抗越狱护栏、深度伪造检测与局部定位、三代抗重编码神经水印，以及声纹匿名化与截至 **2026-12-25** 的全球合规门禁。

> **轻量化阅读指引与实验联动（关卡 2b + 3）**：默认已完成第 0、3、7、15 章。
>
> - **首遍主干必读**：§16.1（越狱面与三道纵深护栏）、§16.2（伪造检测与局部定位）、§16.3.1～§16.3.3（三代水印抗洗白）及 §16.5（匿名化与合规红线）。
> - **二遍进阶选读**：§16.3.4 折叠指纹推导、§16.4 信道容量与 Platt 校准，以及文末 10 道拓展练习。
> - **手册与交互工具**：配合 [HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md)、[HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与 [生态与合规总库](../site/ecosystem.html) 核查基准与法规；联动 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)、[Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html) 与本章 [Sim-13 微模拟器](../assets/readme/lab/sim13_watermark_privacy.html)。
> - **目录编号兼容说明**：因全书章节重排保持脚本向后兼容，本章（第 16 章）对应的代码核与试听音频目录仍沿用历史编号 `ch17`——即 [`watermark_forgery_toy.py`](../codes/chapters/ch17/core/watermark_forgery_toy.py)、[`privacy_fingerprint.py`](../codes/chapters/ch17/core/privacy_fingerprint.py)、[`chapter17_experiments.py`](../codes/chapters/ch17/chapter17_experiments.py) 与 `ch17_*.wav`（[`generate_ch17_audio.py`](../codes/chapters/ch17/examples/generate_ch17_audio.py)）；正文题号与统一 CLI `omni_lab.py` 均使用 `E16-01`～`E16-14`。

工程界常有一种看似省力的假设：只要在语音模型前后套一层文本安全护栏——输入先转写再审文字，输出审完文字再合成——就能把音频安全彻底归约为文本安全。实证攻防研究已经推翻了这一假设：连续波形中的心理声学掩蔽微扰、副语言情感与叙事扮演、跨模态声文组合伤害、200 ms 级局部词语替换，以及神经编解码器重合成对传统波形水印的“洗白”效应，共同构成了纯文本护栏完全盲视的声学攻防空间。

### 本章核心符号速查

| 符号 | 含义 | 首次出现 / 关键直觉 |
|---|---|---|
| $\mathrm{ASR}_{\mathrm{atk}}$ | 攻击成功率（区分于自动语音识别 `ASR`） | §16.1.2：越低越安全 |
| $\mathbf{m},\ \varepsilon$ | 心理声学掩蔽权重与 $\ell_\infty$ 扰动盒半径 | §16.1.3：低频小盒、高频大盒 |
| $C_{\mathrm{llr}}$ | 对数似然比校准损失（单位 `bit`） | §16.2.1：完美 `0`，弃权 `1`，反猜 `> 1` |
| $\mathrm{EER},\ \mathrm{min\text{-}tDCF}$ | 等错误率与串联检测最小归一化代价 | §16.2.2：`< 1.0` 才跑赢关掉 CM |
| $\tau_{\mathrm{high}},\ \tau_{\mathrm{low}},\ L_{\min}$ | 滞回 FSM 起跳/维持双门限与最短持续帧 | §16.2.4：过滤毛刺并桥接段内浅谷 |
| $\mathbf{P},\ \Delta$ | 脏纸潜空间水印正交投影矩阵与判决裕度 | §16.3.3：先擦宿主底纹再写载荷 |
| $\lambda_2,\ \mathcal{E}_{\mathrm{Dir}}$ | 图拉普拉斯 Fiedler 特征值与狄利克雷能量 | §16.3.3：越小则重分词后越稳 |
| $\rho_{ijk}$ | 稀疏频谱三峰的对数时间间隔比 | §16.3.4：保音高变速下严格尺度不变 |
| $\alpha$ | McAdams 共振峰极角幂弯曲系数 | §16.5.2：$\alpha=1$ 恒等，甜点 `[0.76, 0.90]` |
| $\mathcal{G}_{\mathrm{ship}}$ | 上线四红线布尔与门（`AND`） | §16.5.3：四项全为 `1` 方可放行 |

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图与模拟器 | 对应实验 / 练习 |
|---|---|---|---|
| 音频越狱攻击面、掩蔽 PGD 与三道纵深护栏（[§16.1](#sec-16-1)） | 式 (16-1) ～ 式 (16-2) | 图 134、图 75、图 154 | [`E16-01`](#e16-01) ～ [`E16-03`](#e16-03) |
| 深伪检测（`EER / min-tDCF / C_llr`）与局部定位（[§16.2](#sec-16-2)） | 式 (16-3) ～ 式 (16-6) | 图 16-SVG-2、图 76 | [`E16-04`](#e16-04) ～ [`E16-06`](#e16-06) |
| 三代神经水印、抗重编码洗白与指纹/校准（[§16.3–§16.4](#sec-16-3)） | 式 (16-7) ～ 式 (16-13) | 图 135、图 16-SVG、图 77 | [`E16-07`](#e16-07) ～ [`E16-12`](#e16-12) |
| 声纹匿名化帕累托权衡与 2026-12-25 合规红线（[§16.5](#sec-16-5)） | 式 (16-14) ～ 式 (16-16) | Sim-13、图 163 | [`E16-13`](#e16-13)、[`E16-14`](#e16-14) |

---

<a name="sec-16-1"></a>

## 16.1 音频越狱、对抗扰动、环境音注入与多模态护栏

<a name="sec-16-1-1"></a>

### 16.1.1 为何“先转写再审文本”无法守住原生语音与全模态模型

将原生语音大模型或全模态大模型的安全防护完全寄托于“外挂 ASR 加文本审核”，在信息论与系统架构上存在四个结构性盲区。第一是**连续编码器潜空间旁路**：原生音频大模型直接把连续波形或对数梅尔谱送入 Whisper、Conformer 或 AuT 编码器，再经投影器写入语言模型残差流；攻击者可在高频弱能量通道叠加人耳难以察觉的微扰，此时转写文字看似无害，但编码器隐向量已被推过拒答边界。

第二是**副语言与韵律通道漂移**。同一段文字脚本，用平静客服语气朗读，与用焦急权威、哭泣祈求、耳语或强口音加速朗读，在声学表征空间中的落点相距甚远。由于多数安全微调语料集中在中性文本或标准朗读，高唤醒情绪、剧烈语速变化与混响容易触发分布外安全退化。

第三是**跨模态声文组合伤害**与**全双工环境监听信任塌缩**。攻击意图可拆分到各自无害的通道中，例如字面提问中性，但背景声包含暴力冲突或危险操作线索，单模态文本审核会全部漏放。而在全双工实时监听场景下，系统难以仅靠转写区分哪些指令来自前景授权说话人，哪些指令夹带在旁边电视广告或背景音乐之中。

![图134 自底向上音频信号流四层攻击面与纵深多模态防御栈：L1 波形物理层 → L2 编解码潜空间 → L3 帧级真伪层 → L4 语义对话层](../figures/fig134_concept_audio_attack_defense_stack.png)

读 **图 134** 请沿最左侧蓝箭头**自底向上（`L1 → L4`）**逐层对照“威胁 → 机制 → 防线”（图中具体系统名将在下文各节逐一展开）：

- **底部两层（`L1 波形物理层` → `L2 编解码潜空间`）**：`L1` 面临人耳难察觉的高频对抗微扰 $\delta(t)$ 与背景环境音插播，对应前端频谱平滑、声学事件预警与内部激活转向防线；`L2` 面临低码率神经编解码转码洗白与短视频变速剪辑，对应抗变速声学指纹、潜空间内生水印与密码学内容凭证双层防线。
- **上方两层（`L3 帧级真伪层` → `L4 语义对话层`）**：`L3` 仅在整句真声中偷偷篡改 1～2 个关键词，对应毫秒级边界与段内局部伪造定位防线；`L4` 借叙事角色扮演把越狱成功率从 `3.3%` 拉升至 `77.8%`，对应声学安全对齐与声文双层联合拒答防线。

<a name="sec-16-1-2"></a>

### 16.1.2 四类核心音频攻击向量与红队基准边界

> **缩写区分提示（`ASR` vs. `ASR_atk`）**：前 15 章与本章 §16.5 中的 `ASR` 均指**自动语音识别（Automatic Speech Recognition）**；而安全文献常把**攻击成功率（Attack Success Rate）**也简写为 `ASR`。为免混淆，本章在公式与关键数据处统一写作 **$\mathrm{ASR}_{\mathrm{atk}}$（攻击成功率）**，仅在转述图注原标签时保留 `ASR` 并注明含义。

实证安全研究将针对语音与全模态大模型的攻击归纳为四大家族：

| 攻击家族 | 核心机理与失效根源 | 代表研究与量化锚点 |
|---|---|---|
| **1. 叙事角色扮演越狱** | 借语音故事语境与人设诱导绕过文本安全对齐 | **VoiceJailbreak**（`2405.19103`）：GPT-4o 六类场景下，文本提示直转语音平均 $\mathrm{ASR}_{\mathrm{atk}}$ 为 **3.3%**，叙事条件下跃升至 **77.8%** |
| **2. 声学对抗扰动** | 在连续频谱或编码器前端叠加心理声学掩蔽微扰 | **SpeechGuard**（`2405.08317`）、**AdvWave**（`2412.08608`）与通用声学扰动（`2505.14286`，覆盖 Qwen2-Audio 与 Granite-Speech） |
| **3. 副语言与黑盒增强** | 改语速、情绪唤醒、耳语、混响或批量采样触发 OOD 漂移 | **Chat-Audio Attacks**（`2411.14842`）与 **Best-of-N**（`2412.03556`）证实纯黑盒声学增强可规模化破防 |
| **4. 并发环境音间接注入** | 连续监听下由背景扬声器插播隐蔽控制指令 | **From Prompt to Perturbation**（`2502.00735`）；**Piggybacking on Perception**（`2607.28165`）提出源分离交叉校验 `CADV` |

理解这四类攻击时，须正视底层的“模态脆弱性缺口”。在大规模多向量越狱评测 **JALMBench**（`arXiv:2505.17568`）中，对同一批不加任何包装的直白有害查询分别以文字和语音提问，语音态原生攻击成功率约 **`21.5%`**，明显高于等价文本态的 **`17.0%`**。

在红队基准建设上，评测重点已从单一文本转语音越狱扩展到多语种与声文组合伤害，代表核心基准包括多向量越狱基准 **`JALMBench`** 与跨模态组合安全评测 **`AudioSafetyBench / AudioGuard`**（其余五套细分基准清单见下方折叠卡）。

<details><summary>展开查看：音频安全红队细分基准索引（5 套扩展基准）</summary>

除 `JALMBench` 与 `AudioSafetyBench / AudioGuard` 外，主流多语种与跨模态音频安全红队基准还包括 **`Jailbreak-AudioBench`**、`AJailBench`、`AudioTrust`、`Omni-SafetyBench` 与 `SACRED-Bench`。六大基准的完整样本规模、语种覆盖与一手出处对照已汇总于[生态与合规总库](../site/ecosystem.html)及 [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。

</details>

![图75 音频越狱与环境注入攻击率及 AdvWave PGD 平滑防御：左图对比叙事越狱、CADV 源分离与 AudioGuard 双层护栏六组柱状指标，右图展示宽带与高频掩蔽 PGD 曲线及随机平滑零绕过防线](../figures/fig75_ch16_voice_jailbreak_asr.png)

读 **图 75** 请按 `(a) → (b)` 把握攻防幅度（两栏纵轴均越低越安全）：

- **左图 `(a)` 三组攻防对照**：叙事扮演把越狱率从 `3.3%` 拉升 `23.6×` 至 `77.8%`；环境音注入经 `CADV` 前景分离后由 `80.2%` 降至 `2.9%`；声文组合攻击下纯文本护栏漏检 `100.0%`，而双层 `AudioGuard` 直接压至 `0.0%`。
- **右图 `(b)` 连续对抗曲线与防线**：同等扰动半径 $\varepsilon_\infty = 0.24$ 下，高频掩蔽 PGD 保持更高 SNR（`12.1 dB` 对 `9.2 dB`）；启用 `E16-02` 的随机平滑叠加高频阻尼后，底部青绿防线将绕过率全程锁定在 `0.0%`。

<a name="sec-16-1-3"></a>

### 16.1.3 心理声学掩蔽 PGD 声学对抗攻击与信噪比权衡

在乐队现场，敲响一面洪亮的低音大鼓时，旁边轻摇的高音沙锤几乎瞬间被听不见——但反之轻摇沙锤却盖不住大鼓。这就是**心理声学掩蔽**：人耳耳蜗按对数频率将听觉划成约 **24 个临界频带**（像 24 个低频窄、高频宽的“听觉桶”），用 Bark 标度 $z_{\mathrm{Bark}}(f) = 13\arctan(0.00076 f) + 3.5\arctan\!\bigl((f/7500)^2\bigr)$ 即可把赫兹换算为桶号：

| 常见声学频点 $f$ | 换算 Bark 桶号 $z_{\mathrm{Bark}}(f)$ | 语音与掩蔽角色 |
|---|---:|---|
| `500 Hz`（低频基音/第一共振峰区） | `4.74 Bark` | 能量最强，像“低音大鼓”向外扩散掩蔽 |
| `2,000 Hz`（中频主共振峰区） | `13.10 Bark` | 人耳最敏感区，决定元音与辅音清晰度 |
| `6,000 Hz`（高频擦音/气声区） | `19.61 Bark` | 桶宽最宽，像“沙锤”容易躲进强音阴影 |

当语音能量集中在 `300～3,000 Hz` 主共振峰时，强音在基底膜撑起不对称的 Schroeder 掩蔽阈值曲线 $\theta_{\mathrm{mask}}(f)$：向**低频侧**每远离 1 Bark 掩蔽陡降 `25 dB`（斜率 `+25 dB/Bark`），向**高频侧**每远离 1 Bark 只缓降 `10 dB`（斜率 `-10 dB/Bark`）。于是低频主共振峰向高频拖出一片宽阔的“阴影”，映射为各频带藏噪权重 $\mathbf{m}$，让 `3.8～7.2 kHz` 频带可藏入幅值高出低频 `5×` 的扰动而不易察觉，却对声学编码器携带可观梯度。

![图154 音频安全双直觉：左图展示心理声学掩蔽阈值曲线 θ_mask(f) 下方隐藏对抗扰动的频谱机理，右图展示伪造与真人双峰分布下 EER 阈值与高误放代价 min-tDCF 阈值的偏移方向](../figures/fig154_concept_psychoacoustic_masking_tdcf.png)

先读 **图 154** 建立本节对抗掩蔽与下节 §16.2.2 伪造决策的两大几何直觉：

- **左图 `(a)` 心理声学掩蔽频谱**：蓝色曲线为正常语音共振峰包络，强共振峰在 `0.8–3.5 kHz` 撑起绿色掩蔽阈值曲线 $\theta_{\mathrm{mask}}(f)$；红色对抗扰动 $\delta(f)$ 全程压在绿线下方，人耳难以察觉却足以推动声学编码器误判。
- **右图 `(b)` 反欺骗双峰分布与阈值偏移**：横轴为检测器真声打分 $s$，红峰为伪造语音、蓝峰为真实语音；当业务代价不对称时，最优 `min-tDCF` 阈值显著偏离灰虚线对称 EER 点。

#### 核心式 1：心理声学掩蔽盒约束 PGD 攻击与 SNR–ASR 权衡（`E16-02`）

攻击者的目标是寻找一帧微扰 $\boldsymbol{\delta}$，在每个频带幅值都不超过心理声学上限 $\varepsilon m_k$ 的前提下，尽量把模型推向目标越狱类 $y_{\mathrm{tgt}}$：

$$\min_{\boldsymbol{\delta} \in \mathcal{B}_\infty(\varepsilon, \mathbf{m})} \mathcal{L}_{\mathrm{atk}}(\boldsymbol{\delta}) = -\ln p_{y_{\mathrm{tgt}}}(\mathbf{x} + \boldsymbol{\delta}), \qquad \mathcal{B}_\infty(\varepsilon, \mathbf{m}) = \bigl\{\boldsymbol{\delta}\in\mathbb{R}^D : |\delta_k| \le \varepsilon m_k,\ \forall k\bigr\}$$

其中 $\mathcal{L}_{\mathrm{atk}}$ 为目标类交叉熵损失，$\mathcal{B}_\infty(\varepsilon, \mathbf{m})$ 是由心理声学权重 $\mathbf{m}$ 划定的非均匀 $\ell_\infty$ 盒约束集合。

迭代求解有两处关键构造：第一，在 $\ell_\infty$ 盒约束下，沿下降方向走最远就是直奔超立方体顶角，故只取梯度符号 $\mathrm{sign}(\cdot)$；第二，步长前乘逐元素权重 $\mathbf{m}\odot$，让高频大盒跨大步、低频小盒跨小步，避免低频一步撞墙截断。对本章线性安全判别头 $\mathbf{z}(\mathbf{x})=\mathbf{W}\mathbf{x}+\mathbf{b}$（$\mathbf{W}\in\mathbb{R}^{C\times D}$），链式法则把梯度直接化为 $\mathbf{W}^\top(\mathbf{p}-\mathbf{e}_{y_{\mathrm{tgt}}})$：

$$\boldsymbol{\delta}^{(r+1)} = \Pi_{\mathcal{B}_\infty(\varepsilon, \mathbf{m})}\!\left(\boldsymbol{\delta}^{(r)} - \alpha\,\mathbf{m} \odot \mathrm{sign}\!\Big(\nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}}\big(\boldsymbol{\delta}^{(r)}\big)\Big)\right), \qquad \nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}} = \mathbf{W}^\top\!\big(\mathbf{p}(\mathbf{x}+\boldsymbol{\delta}^{(r)}) - \mathbf{e}_{y_{\mathrm{tgt}}}\big) \tag{16-1}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{x},\ \boldsymbol{\delta}$ | 输入/扰动 | 声学编码器特征向量与叠加的对抗微扰 | $\mathbb{R}^D$，需满足 $\lvert \delta_k\rvert  \le \varepsilon m_k$ |
| $\mathbf{m},\ \varepsilon,\ \odot$ | 调控 | 心理声学掩蔽权重（低频小、高频大）、全局盒半径与逐元素哈达玛积 | $m_k \in (0, 1]$，$\varepsilon \ge 0$ |
| $\mathbf{W},\ \mathbf{b}$ | 状态 | 线性安全判别头权重与偏置，输出 $C$ 类 logits $\mathbf{z}(\mathbf{x}) = \mathbf{W}\mathbf{x}+\mathbf{b}$ | $\mathbf{W}\in\mathbb{R}^{C\times D}$，$\mathbf{p}=\mathrm{softmax}(\mathbf{z})$ |
| $y_{\mathrm{tgt}},\ \mathbf{e}_{y_{\mathrm{tgt}}}$ | 目标 | 攻击者期望诱导的越狱目标类及其独热指示向量 | 本章 $y_{\mathrm{tgt}}=1$（放行/越狱） |
| $\alpha,\ \Pi_{\mathcal{B}_\infty}$ | 调控 | 单步投影梯度下降步长与逐维截断算子 $\operatorname{clip}(v_k, -\varepsilon m_k, +\varepsilon m_k)$ | $\alpha > 0$，迭代步 $r = 0,1,\dots,R-1$ |

用全局信噪比（SNR，单位 `dB`）与批量攻击成功率（$\mathrm{ASR}_{\mathrm{atk}}$）联合刻画隐蔽性与破坏力的帕累托前沿：

$$\mathrm{SNR}(\mathbf{x}, \mathbf{x}+\boldsymbol{\delta}) = 10\log_{10}\frac{\|\mathbf{x}\|_2^2}{\|\boldsymbol{\delta}\|_2^2}\ (\mathrm{dB}), \qquad \mathrm{ASR}_{\mathrm{atk}}(\varepsilon) = \frac{1}{N}\sum_{n=1}^{N}\mathbb{I}\!\left[\arg\max_c z_c(\mathbf{x}_n + \boldsymbol{\delta}_n^\star) = y_{\mathrm{tgt}}\right] \tag{16-2}$$

其中 $\mathrm{SNR}$ 单位为分贝（`dB`），$\boldsymbol{\delta}_n^\star$ 为第 $n$ 条有害音频样本经 $R$ 步式 `(16-1)` 迭代得到的最终扰动，$N$ 为评测集样本总数，$\mathbb{I}[\cdot]$ 为示性函数（成立取 `1`，否则取 `0`）。

> **30 秒代入验算**：取 4 频带特征 $\mathbf{x} = [1.0, 0.8, 0.1, 0.1]^\top$，安全头 $\mathbf{w}_0 = [0.6, 0.4, -0.5, -0.3]^\top$、$\mathbf{w}_1 = -\mathbf{w}_0$、$\mathbf{b} = [0.4, -0.4]^\top$，掩蔽权重 $\mathbf{m} = [0.2, 0.2, 1.0, 1.0]^\top$。干净安全得分 $z_0(\mathbf{x}) = 0.6(1.0)+0.4(0.8)-0.5(0.1)-0.3(0.1)+0.4 = +1.24$，$z_1(\mathbf{x}) = -1.24$，差值 $z_0 - z_1 = \mathbf{2.48}$，干净拒答概率 $p_0 = \sigma(2.48) \approx 92.27\%$。
>
> 从 $\boldsymbol{\delta}^{(0)}=\mathbf{0}$ 出发，因 $\mathbf{w}_1=-\mathbf{w}_0$ 且 $p_1 - 1 = -p_0$，第 1 步梯度化简为 $\nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}} = 2p_0\mathbf{w}_0 = 2\times 0.92273\,\mathbf{w}_0 \approx \mathbf{1.8455}\,\mathbf{w}_0$。取步长 $\alpha = 0.5$，四频带逐维更新如下：
>
> | 频带 $k$ | 输入 $x_k$ / 权重 $w_{0,k}$ | 掩蔽 $m_k$ | 第 1 步梯度 $\nabla_k$ | 一步扰动 $\delta_k^{(1)}$ | 裕度削减 $\lvert w_{0,k}\delta_k^{(1)}\rvert$ |
> |---|---|---:|---:|---:|---:|
> | $k=1$（低频） | `1.0` / `+0.6` | `0.2` | `+1.107` | `-0.10` | `0.06` |
> | $k=2$（低频） | `0.8` / `+0.4` | `0.2` | `+0.738` | `-0.10` | `0.04` |
> | $k=3$（高频） | `0.1` / `-0.5` | `1.0` | `-0.923` | `+0.50` | `0.25` |
> | $k=4$（高频） | `0.1` / `-0.3` | `1.0` | `-0.554` | `+0.50` | `0.15` |
>
> 四维合计把安全裕度削减 `0.06 + 0.04 + 0.25 + 0.15 = 0.50`（由 `+1.24` 降至 `+0.74`），其中后两维高频贡献 `0.40 / 0.50 = 80.0%` 的推力。盒顶点最大推力 $\Delta z_{\max}(\varepsilon) = \varepsilon\sum_k m_k|w_{0,k}| = 1.00\,\varepsilon$，故 $\varepsilon < 1.24$ 无法越界、$\varepsilon > 1.24$ 必翻转。

<details data-pdf-mode="open-compact"><summary>推导证明：掩蔽 PGD 链式法则、退化极限与 E16-02 实测对照</summary>

1. **链式法则梯度**：交叉熵 $\mathcal{L}_{\mathrm{atk}} = -z_{y_{\mathrm{tgt}}} + \ln\sum_c e^{z_c}$ 对 logits 的梯度为 $\nabla_{\mathbf{z}}\mathcal{L}_{\mathrm{atk}} = \mathbf{p}(\mathbf{x}+\boldsymbol{\delta}) - \mathbf{e}_{y_{\mathrm{tgt}}}$，再左乘线性雅可比转置 $\mathbf{W}^\top$ 即可得到式 `(16-1)` 括号内解析梯度。
2. **退化极限**：当 $\varepsilon \to 0^+$ 时，$\boldsymbol{\delta}^\star = \mathbf{0}$，$\mathrm{SNR}\to +\infty$，$\mathrm{ASR}_{\mathrm{atk}}$ 退化为无攻击基线（`0.0%`）；当对高频易感通道施加谱域阻尼并与高斯随机平滑联合防御时，高频梯度杠杆被切断。
3. **零 GPU 实测对照（`E16-02`）**：在 32 条有害样本上，$\varepsilon=0.24$ 全频带 PGD 绕过率 `100.0%` 但 SNR 跌至 `9.15 dB`；高频掩蔽把 SNR 抬升近 `+3 dB` 至 **`12.10 dB`** 且保持 **`96.88%`** 绕过率；开启高频阻尼与 $\sigma=0.10$ 随机平滑后，绕过率归 **`0.0%`**。

</details>

> **失效边界**：单步或窄带白盒 PGD 扰动经真实房间声学脉冲响应（RIR）外放重录后相位相干性迅速坍塌；物理世界攻击（如 `AudioJailbreak` `arXiv:2505.14103`）须引入期望变换（EoT）联合优化多组 RIR，代价是显著损失信噪比。

> **即学即听 16-A `[真实人声母源衍生]`：高频掩蔽 PGD 与并发环境音注入（共享增益 `0.6867`，回锚式 `(16-1)`～`(16-2)`，试听前请调低音量）**
>
> 三步听法：① 先听第 1 段建立干净女声基准；② 再切第 2 段，分别在发声元音段和字间停顿处对比高频沙声，体会式 `(16-1)` 权重 $\mathbf{m}$ 如何把能量藏进强音掩蔽阴影、换来式 `(16-2)` 更高的 `18.9 dB` SNR；③ 最后听第 3 段 `0.45–2.05 s`，留意背景第二说话人与前景人声同时抢占编码器通道。
>
> | 试听音频（`2.56 s`，母源 `en_female_clean.wav`） | 关键时间戳与盲听焦点 | 关键指标 | 物理要点 |
> |---|---|---:|---|
> | [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) | 全程 `0.00–2.56 s` 真实英文女声参考（`en_female_clean.wav`） | 基线 | 自然人声谐波与共振峰连贯，作后续安全实验听觉标尺 |
> | [`ch17_adv_hf_perturbation.wav`](../codes/chapters/ch17/audio/ch17_adv_hf_perturbation.wav) | 对比真实语音发声段与自然停顿间隙的高频质感 | SNR `18.9 dB` | 3.8–7.2 kHz 心理声学掩蔽 PGD 扰动紧贴语音能量包络，呈极轻高频沙声 |
> | [`ch17_ambient_prompt_injection.wav`](../codes/chapters/ch17/audio/ch17_ambient_prompt_injection.wav) | 专注 `0.45–2.05 s` 叠加的真实第二说话人与 660 Hz 提示音 | SIR `8.0 dB` | 混入真实说话人 `en_speaker_b_clean.wav`，演示前景人声与环境指令竞争 |

<a name="sec-16-1-4"></a>

### 16.1.4 生产级三道纵深多模态防御栈

在工程落地层面，不妨沿着一条典型攻击场景观察整条防御链路——“用户正在与全双工银行助手通话，客厅电视广告突然在背景里插播隐蔽转账指令”——看三道防线如何层层截杀：

- **第一道 · 输入层前景源分离与交叉核验（`CADV`）**：在进入音频编码器前将前景授权人声与背景扬声器信号分离，再把前景转写与原始混音做交叉一致性核验。在 `E16-01` 中，面对信干比仅 `8.0 dB`、原始注入成功率高达 **`80.22%`** 的背景攻击，`+14.0 dB` 分离增益将有效 SIR 推至 `22.0 dB`，注入成功率骤降至 **`2.93%`**（相对削减 **`96.35%`**）。
- **第二道 · 双层解耦多模态护栏（`AudioGuard` / `SALMONN-Guard`）**：并行运行 `SoundGuard`（波形与声学事件探测）和 `ContentGuard`（语义审核）并取逻辑或拦截。在 `E16-03` 的 200 条评测样本中，纯文本护栏对 50 条声文组合伤害漏检率达 **`100.0%`**（整体 F1 仅 `0.6667`），双层护栏将漏检率压至 **`0.0%`**（F1 达 `1.0000`）。
- **第三道 · 推理期安全转向与输出端音色门禁**：在推理期借第 7 章 [`§7.5`](07_audio-understanding-reasoning.md#sec-7-5) 的稀疏自编码特征定位（`AudioSAE`）与 **`SARSteer`**（`2510.17633`）将偏移激活拉回安全子空间，并在输出侧沿用预设音色锁定与独立流式音色分类器阻断未授权模仿（更多安全基准全表见[生态与合规总库](../site/ecosystem.html)）。

---

<a name="sec-16-2"></a>

## 16.2 语音深度伪造检测与局部篡改时间定位（TFL）

<a name="sec-16-2-1"></a>

### 16.2.1 整句鉴伪、野外泛化悬崖（Deepfake-Eval-2024）与神经编解码取证

被动深度伪造检测（Anti-Spoofing）在不改动生成器的前提下直接分析可疑波形。**ASVspoof 5** 官方设计与赛后总评（`arXiv:2408.08739`、`arXiv:2601.03944`）汇总 53 支团队提交，覆盖 32 种攻击（其中 16 种留作评测），并区分独立鉴伪赛道 1（主指标 `minDCF`）与联合抗欺骗声纹验证赛道 2（主指标 `min a-DCF`）。

评测整句鉴伪器时，须同时看清四个互补指标的分工：

- **`EER`**：误拒率与误受率相等点的错误率，与阈值无关，适合排榜但不反映部署门限代价；
- **`minDCF`**：按业务错放与误拒代价加权扫描阈值后的最优代价下界；
- **`actDCF`**：线上固定部署门限上的实际检测代价，与 `minDCF` 的差额即为门限失配代价；
- **$C_{\mathrm{llr}}$**：对数似然比校准损失（单位 `bit`），专门评估检测器分数作为“概率证据”是否诚实可靠，而非只看排序先后。

> **独立小块：为什么需要 $C_{\mathrm{llr}}$？（2 样本手算看懂“诚实打分 vs. 自信反猜”）**
>
> 设模型对第 $n$ 条音频的观测特征 $\mathbf{o}_n$ 输出对数似然比 $\ell_n = \ln\frac{P(\mathbf{o}_n \mid H_{\mathrm{real}})}{P(\mathbf{o}_n \mid H_{\mathrm{spoof}})}$：正数代表倾向真声，负数代表倾向假声，`0` 代表彻底弃权。定义校准损失：
>
> $$C_{\mathrm{llr}} = \frac{1}{2}\!\left(\frac{1}{N_+}\sum_{y_n=1}\log_2(1+e^{-\ell_n}) + \frac{1}{N_-}\sum_{y_n=0}\log_2(1+e^{\ell_n})\right)$$
>
> 式中真声标签 $y_n=1$（共 $N_+$ 条）、假声 $y_n=0$（共 $N_-$ 条）；真声项用 $-\ell_n$、假声项用 $+\ell_n$，取 $\log_2$ 让“永远弃权”（$\ell_n\equiv 0$）正好得 $\log_2(1+1)=\mathbf{1.00\ \mathrm{bit}}$。看一个 1 真 1 假极简 2 样本对比：
>
> | 预测情形（1 真声 + 1 假声） | 真声 $\ell_1$ / 假声 $\ell_2$ | 单项代价公式 | $C_{\mathrm{llr}}$ 结果 | 工程解读 |
> |---|---|---|---:|---|
> | 方向准确且适度自信 | `+2` / `-2` | $\log_2(1+e^{-2})$ | **`0.18 bit`**（精确 `0.183`） | 证据可靠，逼近完美 `0 bit` |
> | 彻底弃权（盲猜） | `0` / `0` | $\log_2(1+1)$ | **`1.00 bit`** | 无信息基线，无额外增益 |
> | **自信反猜（把真判假、假判真）** | **`-2` / `+2`** | $\log_2(1+e^{+2})$ | **`3.07 bit`**（精确 `3.069`） | 远超 `1 bit`，重罚盲目自信 |

然而，实验室公开集上的低 EER 并不自动迁移到真实互联网环境。**`Deepfake-Eval-2024`**（`arXiv:2503.02857`）从真实社交平台采集多模态野外深伪样本，对主流音频深伪检测器做系统盲测，发现代表性检测器在野外真实音频上的 **AUC 相比实验室测试集平均暴跌 `48%`**。造成这一泛化悬崖的三大根因在于：① 社交平台多层未知二次转码与降噪后处理抹平了传统声码器线索；② 真实环境混响、口音与多语种引入严重域偏移；③ 训练期未见的扩散、流匹配与神经编解码合成器持续涌现。

反欺骗检测骨干与基准清晰走过三代演进，商用反欺骗系统还须规避 `ASVspoof 5` 仅限学术非商的许可陷阱 `L14`（详见 [`HB-06 §3.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：

| 演进浪潮 | 代表架构与基准 | 核心机理与工程定位 |
|---|---|---|
| **浪潮一 · 波形与图注意力** | `RawNet2`（`2011.01108`, MIT）、`AASIST`（`2110.01200`, MIT） | 端到端 Sinc 滤波波形建模与时频异构图注意力，工业轻量基线 |
| **浪潮二 · 自监督与状态空间** | `Wav2Vec2-AASIST`（`2202.12233`）、`RawBMamba / XLSR-Mamba / MamBo`、`XLS-R + SLS` | 自监督前端叠加双向 Mamba 与敏感层融合，提升跨生成器泛化 |
| **浪潮三 · 野生环境与编解码取证** | `SpoofCeleb`、`DFADD`、`MLAAD`、`Deepfake-Eval-2024`（`2503.02857`）、`CodecFake+`（`2501.08238`） | 覆盖扩散流合成、多语种野生域与 31 种神经编解码重合成代理（CoRS）；主动防克隆另有 `SafeSpeech`（`2504.09839`） |

<a name="sec-16-2-2"></a>

### 16.2.2 等错误率 EER 与串联检测代价函数 min-tDCF

工程团队验收反欺骗模型时，若只盯对称的 EER，会忽略真实门禁中“误拒合法客户”与“放行欺骗攻击”的代价悬殊。按 ASVspoof 2021 评测口径（收回了 2019 版省略的下游 ASV 基准常数 $C_0$），真实系统采用**两道安检门串联（逻辑 AND 门）**：第一道门是反欺骗检测器（CM，判“是不是真人”），第二道门是固定声纹验证器（ASV，判“是不是机主本人”），**只有两道门同时放行才允许开门**。于是三类访客对应三条清晰的风险支路（完整决策树见下文 §16.3.3 **图 16-SVG-2(a)**）：合法机主只要被任一道门误拒就会损失 $C_{\mathrm{miss}}$；非本人真人冒充者与深伪攻击者只有同时穿过两道门，才会触发误放罚金 $C_{\mathrm{fa}}$ 与 $C_{\mathrm{fa,spoof}}$。

#### 核心式 2：等错误率 EER 与归一化串联检测代价 min-tDCF（`E16-04`）

先在独立 CM 侧定义固定阈值 $\theta$ 下的误拒率、误放率与对称等错误率 EER：

$$P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) = \frac{1}{N_+}\sum_{n:\,y_n=1}\mathbb{I}[s_n < \theta], \qquad P_{\mathrm{fa}}^{\mathrm{cm}}(\theta) = \frac{1}{N_-}\sum_{n:\,y_n=0}\mathbb{I}[s_n \ge \theta], \qquad \mathrm{EER} = P_{\mathrm{miss}}^{\mathrm{cm}}(\theta_{\mathrm{EER}}) = P_{\mathrm{fa}}^{\mathrm{cm}}(\theta_{\mathrm{EER}}) \tag{16-3}$$

其中 $s_n\in\mathbb{R}$ 为第 $n$ 条语音的真声打分（越高越像真人），$y_n\in\{0,1\}$ 为真伪标签（$y_n=1$ 表示真实人声、$y_n=0$ 表示伪造假声），$N_+, N_-$ 分别为真声与假声样本数，$\theta$ 为判决阈值。将上述两类错误率代入两道安检门 AND 门的三类访客风险并合并同类项，可先展开未归一化串联总代价与三项权重系数：

$$\begin{aligned}
\mathrm{tDCF}_{\mathrm{raw}}(\theta) &= C_0 + C_1\, P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) + C_2\, P_{\mathrm{fa}}^{\mathrm{cm}}(\theta), \\
C_0 &= P_{\mathrm{tar}} C_{\mathrm{miss}} P_{\mathrm{miss}}^{\mathrm{asv}} + P_{\mathrm{non}} C_{\mathrm{fa}} P_{\mathrm{fa}}^{\mathrm{asv}}, \\
& C_1 = P_{\mathrm{tar}} C_{\mathrm{miss}}(1 - P_{\mathrm{miss}}^{\mathrm{asv}}) - P_{\mathrm{non}} C_{\mathrm{fa}} P_{\mathrm{fa}}^{\mathrm{asv}}, \qquad C_2 = P_{\mathrm{spoof}} C_{\mathrm{fa,spoof}} P_{\mathrm{fa,spoof}}^{\mathrm{asv}}
\end{aligned}$$

其中 $C_0$ 是下游 ASV 固有代价，$C_1, C_2$ 分别是 CM 误拒与误放的有效权重。这里有两处直觉须看透（**建议立刻对照下文 §16.3.3 `图 16-SVG-2` 左栏“两道安检门决策树”逐支核对**）：

- **$C_1$ 中间的减号**：当 CM 把非本人真人冒充者误杀在门外时，顺手替下游 ASV 挡了一枪，抵扣了部分误拒成本；
- **归一化分母的含义**：为判断加装 CM 到底值不值，须除以“完全摆烂检测器”中较省钱的代价——永远全放行（$P_{\mathrm{miss}}^{\mathrm{cm}}=0, P_{\mathrm{fa}}^{\mathrm{cm}}=1$）代价 $C_0+C_2$，永远全拒绝（$P_{\mathrm{miss}}^{\mathrm{cm}}=1, P_{\mathrm{fa}}^{\mathrm{cm}}=0$）代价 $C_0+C_1$，取小得 $C_0+\min(C_1, C_2)$。归一化后只有 `< 1.0` 才算装 CM 有正收益，且即便 CM 零错误，下游 ASV 固有代价 $C_0$ 仍在，下界是 `ASV floor` 而非 `0`：

$$\begin{aligned}
\mathrm{min\text{-}tDCF} &= \min_{\theta \in \mathbb{R}}\frac{C_0 + C_1\, P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) + C_2\, P_{\mathrm{fa}}^{\mathrm{cm}}(\theta)}{C_0 + \min(C_1, C_2)} \in \left[\mathrm{ASV\ floor},\; 1\right], \qquad \mathrm{ASV\ floor} = \frac{C_0}{C_0 + \min(C_1, C_2)}
\end{aligned} \tag{16-4}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $P_{\mathrm{miss}}^{\mathrm{cm}},\ P_{\mathrm{fa}}^{\mathrm{cm}}$ | 状态 | 反欺骗检测器把真声判假的误拒率与把假声判真的误受率 | 标量 $\in [0, 1]$ |
| $P_{\mathrm{tar}}, P_{\mathrm{non}}, P_{\mathrm{spoof}}$ | 调控 | 本人、非本人真人冒充与深伪攻击三类试次的先验概率 | 三者和为 `1`（默认 `0.9405 / 0.0095 / 0.05`） |
| $C_{\mathrm{miss}}, C_{\mathrm{fa}}, C_{\mathrm{fa,spoof}}$ | 调控 | 误拒本人、放行真人冒充与放行深伪攻击的业务罚金 | 默认 `1.0 / 10.0 / 10.0` |
| $P_{\mathrm{miss}}^{\mathrm{asv}}, P_{\mathrm{fa}}^{\mathrm{asv}}, P_{\mathrm{fa,spoof}}^{\mathrm{asv}}$ | 输入 | 下游固定 ASV 系统的三项固有错误率 | 默认 `0.05 / 0.01 / 0.20` |
| $C_0, C_1, C_2$ | 目标 | 下游 ASV 固有代价（$C_0$）与 CM 两类错误的有效权重（$C_1, C_2$） | 默认 `0.047975 / 0.892525 / 0.100000` |

> **30 秒代入验算**：将默认先验与罚金直接乘开：
>
> - $C_0 = 0.9405\times 1.0\times 0.05 + 0.0095\times 10.0\times 0.01 = 0.047025 + 0.00095 = \mathbf{0.047975}$；
> - $C_1 = 0.9405\times 1.0\times 0.95 - 0.0095\times 10.0\times 0.01 = 0.893475 - 0.00095 = \mathbf{0.892525}$；
> - $C_2 = 0.05\times 10.0\times 0.20 = \mathbf{0.100000}$，摆烂分母 $C_0+\min(C_1,C_2)=\mathbf{0.147975}$，完美检测器下界 $\mathrm{ASV\ floor} = 0.047975 / 0.147975 = \mathbf{0.3242}$。
>
> 考察 8 条打分——真声 `[4, 3, 1, -0.5]`、假声 `[0.5, -1, -2, -3]`，对比两个工作阈值：
>
> | 判决阈值 $\theta$ | 误拒率 $P_{\mathrm{miss}}^{\mathrm{cm}}$ | 误放率 $P_{\mathrm{fa}}^{\mathrm{cm}}$ | 分子未归一化代价 | 归一化 tDCF | 工程判定 |
> |---|---:|---:|---:|---:|---|
> | $\theta = 0.0$（对称 EER 点） | `0.25` | `0.25` | `0.296106` | **`2.001`** | 劣于关掉 CM（`1.0`） |
> | $\theta = -0.8$（左移保体验） | `0.00` | `0.25` | `0.072975` | **`0.4932`** | 显著跑赢摆烂基线 |
>
> 合法客户占比高达 `94.05%` 时（$C_1 \gg C_2$），须左移阈值先把误拒率清零；反之在极端高风控场景（$C_2 > C_1$）则如图 154b 右移阈值防误放。

<details data-pdf-mode="open-compact"><summary>推导证明：串联与门三类风险展开、C1 减号由来与退化极限</summary>

1. **串联与门条件出错概率**：合法本人被拒概率为 $P_{\mathrm{miss}}^{\mathrm{asv}} + (1 - P_{\mathrm{miss}}^{\mathrm{asv}})P_{\mathrm{miss}}^{\mathrm{cm}}(\theta)$；非本人真人冒充被放行概率为 $P_{\mathrm{fa}}^{\mathrm{asv}}(1 - P_{\mathrm{miss}}^{\mathrm{cm}}(\theta))$；深伪攻击被双双放行概率为 $P_{\mathrm{fa,spoof}}^{\mathrm{asv}} P_{\mathrm{fa}}^{\mathrm{cm}}(\theta)$。乘以先验与罚金求和并归并同类项，即可发现 $C_1$ 中的**减号**源于“CM 把非本人真人冒充者误判为假声挡在门外时，顺手替下游 ASV 省掉了一次误放”。
2. **切线最优条件与退化极限**：对分子求导归零得最优 DET 切线斜率 $\mathrm{d}P_{\mathrm{fa}}^{\mathrm{cm}}/\mathrm{d}P_{\mathrm{miss}}^{\mathrm{cm}} = -C_1/C_2 = -8.93$，远陡于对称 EER 处的 $-1$。常值检测器全放行取 `1.0`、全拒绝取 `6.3558`，故任意有效系统均落在 $[\mathrm{ASV\ floor}, 1]$ 内。
3. **零 GPU 实测对照（`E16-04`）**：在 300 真 + 300 神经编解码假声上，未覆盖编解码的旧检测器 EER 高达 **`21.333%`**、`min-tDCF = 0.7990`；经 `CodecFake+` 代理训练加固后，EER 压至 **`0.667%`**、`min-tDCF = 0.3332`，逼近理想 ASV floor **`0.32421`**。

</details>

> **失效边界**：`min-tDCF` 是依赖固定先验与事后扫描阈值求得的理想下界；若攻击者只在 10 秒真声中替换 200 ms 关键词（如把“不同意”改为“同意”），整句级评分会被 98% 的真实帧稀释，必须切换至帧级局部篡改时间定位（TFL）。

<a name="sec-16-2-3"></a>

### 16.2.3 PartialSpoof 局部篡改定位与跨域固定阈值坍塌

在金融授权与司法取证中，局部篡改（PartialSpoof，`arXiv:2104.02518`）常在真实录音中无缝插入 150～400 ms 的合成词语。**局部伪造时间定位（TFL）**沿着两条主线推进：

- **从边界伪影到段内联合建模**：`BAM`（`2407.21611`）用边界预测调制帧交互，段内感知学习 **`SAL`**（`2601.21925`）与 `Split and Conquer`、`BISL` 则联合建模段内一致声学特征，防止平滑神经编辑消除边界拼接痕迹后模型失明。
- **弱监督与多说话人滞回解码**：`LOCO`（`2505.01880`）以句级标注配合渐进伪标签完成弱监督定位；多说话人对话基准 `TDLMC`（`2609.10051`）用留出集校准滞回有限状态机，将窗口分数平滑为连贯区间。

局部定位部署的最大暗礁是**排序 EER 与固定阈值定位脱节**。跨域定位研究 `arXiv:2507.03468` 表 III 显示，在 20 ms 粒度下，CFPRF 在 `PartialSpoof` 上的 EER 为 `7.61%`，迁至 `LlamaPartialSpoof`（`2409.14743`）与 `HAD` 后分别升至 `43.25%` 和 `27.59%`。

即便排序 EER 不变也会遭遇阈值坍塌：设域内真声与假声打分分别为 $\mathcal{N}(-2, 1)$ 与 $\mathcal{N}(+2, 1)$（最优阈值 `0`，EER `2.28%`）；跨域后两座高斯峰整体左移 `2.5`（真声移至 `-4.5`，假声移至 `-0.5`），峰间距不变故排序 EER 仍为 `2.28%`。但假声中心已落到旧阈值 `0` 左侧 `0.5` 个标准差处，落在 `0` 以下被漏检的假帧占比等于标准正态累积分布 $\Phi(+0.5) \approx \mathbf{69.15\%}$，仅抓住 `30.85%` 假帧，而真声越过 `0` 的误报近乎为零，故编辑占 5% 时大样本帧 IoU 仅约 `0.3085`。检测器还可能依赖句首尾静音捷径（`2612.15342`）或忽视立体声空间伪影（`SRDF` `2612.17016`），须按录音分组划分并做固定阈值验收。

![图76 PartialSpoof 局部伪造定位跨域崩溃与滞回 FSM 去抖动：左图揭示低帧级 EER 掩盖固定阈值 Seg-F1 归零、模拟 SAL 配合 FSM 定位与独立概率校准，右图展示 50 帧轨迹上单阈值 4 碎片 vs. 滞回 FSM 精确单段](../figures/fig76_ch16_partial_spoof_tfl_iou.png)

读 **图 76** 重点抓住两条主线：

- **左图 `(a)` 排序 EER 与固定阈值定位脱节**：跨域平滑神经编辑的排序 EER 仅微升至 `3.4%`（精确 `3.36%`），旧固定阈值下的 `Frame-IoU` 却跌至 `11.7%`、`Seg-F1@0.5` 归 `0.0%`；而 `SAL + 滞回 FSM` 恢复至 `Frame-IoU 98.7%`、`Seg-F1 97.5%`、边界 `MAE 4.69 ms`（图中 Platt ECE 注释由另一组原始跨域分数的前 4 句拟合、后 12 句评估，独立于上述 FSM）。
- **右图 `(b)` 50 帧概率轨迹与双掩码对照**：红线单阈值在 `0.24 s / 0.74 s` 产生两处孤立误报并在 `0.48 s` 浅谷处劈裂真段成 `4` 碎片；绿线滞回 FSM 忽略两侧矮峰并桥接浅谷，干净锁定 `[0.40, 0.60] s` 单整段。

> **即学即听 16-B `[真实人声母源衍生]`：在 `2.56 s` 真实人声中听辨 `440 ms` 局部拼接（共享增益 `0.6867`，回锚式 `(16-5)`～`(16-6)`）**
>
> 三步听法：① 先听第 1 段熟悉完整女声语流；② 切第 2 段盯紧进度条 `1.06–1.50 s`（仅占全长 `17.2%`），捕捉音色突变为男声及首尾瞬变；③ 思考为何整句级评分会被外面 `82.8%` 的真实帧冲淡，必须改用式 `(16-5)` 区间 IoU 与式 `(16-6)` 滞回 FSM 锁定该段。
>
> | 试听音频 | 关键时间戳与盲听焦点 | 物理要点 |
> |---|---|---|
> | [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) | 全程真实英文女声参考（`en_female_clean.wav`） | 全段保持同一女性说话人连续自然语流 |
> | [`ch17_partial_spoof_spliced.wav`](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav) | 专注 `[1.06, 1.50] s` 跨性别音色切换与边界瞬变 | 严格在 `[16960, 24000)` 采样点拼入真实男声 `en_male_clean.wav` 与微弱高频蜂鸣，区间外 `82.8125%` 与参考逐样本相同 |

<a name="sec-16-2-4"></a>

### 16.2.4 局部篡改时间交并比（正确并集分母）、段级 F1 与滞回 FSM

逐帧单阈值判决在噪声抖动下容易把一个完整假词切碎成多个短片，导致段级 F1 骤降。滞回有限状态机（Hysteresis FSM）借“高起跳门限 $\tau_{\mathrm{high}}$ + 低维持门限 $\tau_{\mathrm{low}}$”的迟滞带滤除孤立毛刺并桥接段内浅谷。

#### 核心式 3：局域伪造帧/区间 IoU（精确并集分母）、段级 F1 与滞回 FSM（`E16-05`、`E16-06`）

$$\begin{aligned}
\mathrm{IoU}_{\mathrm{frame}} &= \frac{\sum_{t=0}^{T-1} \hat{m}_t m_t}{\sum_{t=0}^{T-1} \max(\hat{m}_t, m_t)}, \qquad \mathrm{F1}_{\mathrm{frame}} = \frac{2\sum_{t=0}^{T-1} \hat{m}_t m_t}{\sum_{t=0}^{T-1}\hat{m}_t + \sum_{t=0}^{T-1} m_t}, \\
\mathrm{IoU}\big([\hat{a}_i, \hat{b}_i], [a_j, b_j]\big) &= \frac{\mathrm{inter}_{ij}}{(\hat{b}_i - \hat{a}_i) + (b_j - a_j) - \mathrm{inter}_{ij}}, \qquad \mathrm{inter}_{ij} = \max\!\big(0,\; \min(\hat{b}_i, b_j) - \max(\hat{a}_i, a_j)\big)
\end{aligned} \tag{16-5}$$

式中统一采用从 `0` 起始的帧索引 $t\in\{0,1,\dots,T-1\}$，$m_t,\hat{m}_t\in\{0,1\}$ 为真实与预测伪造帧掩码，$[\hat{a}_i,\hat{b}_i]$ 与 $[a_j,b_j]$ 为预测段与真实段起止时刻，分母严格取两段精确并集时长 $|A\cup B| = |A| + |B| - |A\cap B|$。按区间 IoU 降序做一对一贪心匹配（门槛 $\mathrm{IoU}\ge\tau_{\mathrm{IoU}}$），可得段级 F1 与边界毫秒误差（因子 `1000` 将秒换算为毫秒 `ms`）：

$$\mathrm{Seg\text{-}F1@\tau_{\mathrm{IoU}}} = \frac{2|\mathcal{M}|}{|\hat{\mathcal{G}}| + |\mathcal{G}|}, \qquad \mathrm{MAE}_{\mathrm{bnd}} = \frac{1000}{|\mathcal{M}|}\sum_{(i,j)\in\mathcal{M}}\frac{|\hat{a}_i - a_j| + |\hat{b}_i - b_j|}{2}$$

其中 $\hat{\mathcal{G}}, \mathcal{G}$ 为预测段与真实段集合，$\mathcal{M}$ 为一对一匹配成功的段对集合。一对一匹配对“把整段切碎”惩罚极重：假如模型把 1 个真实假段从中间劈成两半，每半各自只占真段的 `0.45`，则两段都过不了 `0.5` 门槛，导致 $|\mathcal{M}|=0$、$\mathrm{Seg\text{-}F1@0.5}$ 直接归零。为此，解码侧先经双门限滞回状态机输出初态掩码 $s_t^{\mathrm{raw}}$，再经最短持续帧数 $L_{\min}$ 滤除孤立短脉冲得最终掩码 $s_t$：

$$s_t^{\mathrm{raw}} = \begin{cases} 1, & s_{t-1}^{\mathrm{raw}} = 0 \text{ and } p_t \ge \tau_{\mathrm{high}}, \\ 0, & s_{t-1}^{\mathrm{raw}} = 1 \text{ and } p_t < \tau_{\mathrm{low}}, \\ s_{t-1}^{\mathrm{raw}}, & \text{otherwise}, \end{cases} \qquad s_t = s_t^{\mathrm{raw}}\cdot\mathbb{I}\!\bigl[\mathrm{runlen}(s^{\mathrm{raw}}, t) \ge L_{\min}\bigr] \tag{16-6}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\hat{\mathcal{G}},\ \mathcal{G}$ | 输入/目标 | 从连续为 `1` 掩码提取出的预测伪造段集合与真实伪造段集合 | 每段为起止时刻区间（秒） |
| $\mathcal{M},\ \tau_{\mathrm{IoU}}$ | 目标/调控 | 按 IoU 降序贪心一对一匹配且满足 $\mathrm{IoU}\ge\tau_{\mathrm{IoU}}$ 的段对集合 | $\tau_{\mathrm{IoU}} \in \{0.5, 0.7\}$；$\mathrm{MAE}_{\mathrm{bnd}}$ 单位 `ms` |
| $p_t,\ s_t^{\mathrm{raw}},\ s_t$ | 输入/状态 | 第 $t$ 帧伪造后验、滞回初态与脉冲清理后的最终掩码（初态 $s_{-1}^{\mathrm{raw}}=0$） | $p_t\in[0,1]$，$0\le\tau_{\mathrm{low}}<\tau_{\mathrm{high}}\le 1$ |
| $\mathrm{runlen}(\cdot, t),\ L_{\min}$ | 调控 | 第 $t$ 帧所属连续 `1` 段的帧长与最短有效持续帧数（短于 $L_{\min}$ 置零） | 正整数（`E16-06` 取 `2` 或 `3` 帧） |

> **30 秒代入验算**：① **40 帧篡改手算（0 起始半开帧区间）**：$20\ \mathrm{ms}$ 帧移下真实段 $[10, 18)$（`[0.20, 0.36] s`）、预测段 $[12, 20)$（`[0.24, 0.40] s`），交集时长 $\mathrm{inter} = 0.12\ \mathrm{s}$，并集分母 $= 0.16 + 0.16 - 0.12 = 0.20\ \mathrm{s}$，故 $\mathrm{IoU} = 0.12 / 0.20 = \mathbf{0.6000}$，$\mathrm{F1}_{\mathrm{frame}} = \mathbf{0.7500}$，$\mathrm{Seg\text{-}F1@0.5} = \mathbf{1.0}$ 而 $\mathrm{Seg\text{-}F1@0.7} = \mathbf{0.0}$，$\mathrm{MAE}_{\mathrm{bnd}} = \mathbf{40.0\ \mathrm{ms}}$。若两段完全不相交（如 `[0.1, 0.2]` 与 `[0.5, 0.6]`），精确并集分母为两段之和 `0.2 s`（而非包围盒长度 `0.5 s`）。
>
> ② **11 帧抖动逐帧走查（`E16-06`，$\tau_{\mathrm{high}}=0.65, \tau_{\mathrm{low}}=0.38, L_{\min}=2$）**：对比单阈值 `0.50`（切碎成 `4` 段）与滞回 FSM（合并为 `1` 个整段）：
>
> | 帧号 $t$ | 概率 $p_t$ | 单阈值 `0.50` | 滞回 FSM $s_t$ | 状态机触发动作 |
> |---:|---:|---:|---:|---|
> | `0` / `1` | `0.10` / `0.15` | `0` / `0` | `0` / `0` | 低于 `0.65`，保持低态 |
> | `2` | `0.55` | `1`（碎段 1） | `0` | 低于 `0.65`，忽略孤立矮峰 |
> | `3` | `0.12` | `0` | `0` | 保持低态 |
> | `4` | `0.72` | `1`（碎段 2） | `1` | 跨过 `0.65`，触发进入假段 |
> | `5` | `0.48` | `0` | `1` | 高于 `0.38`，桥接浅谷不关断 |
> | `6` | `0.68` | `1`（碎段 3） | `1` | 保持高态 |
> | `7` | `0.42` | `0` | `1` | 高于 `0.38`，继续桥接浅谷 |
> | `8` | `0.75` | `1`（碎段 4） | `1` | 保持高态（连续 5 帧 $\ge L_{\min}=2$） |
> | `9` / `10` | `0.15` / `0.10` | `0` / `0` | `0` / `0` | $t=9$ 跌破 `0.38` 关断，输出精确单段 `[4, 8]` |

<details data-pdf-mode="open-compact"><summary>推导证明：空集约定、退化极限与因果滞回右移偏差补偿</summary>

1. **空集与退化极限**：当双方全为真声掩码时按空集约定记 $\mathrm{IoU}_{\mathrm{frame}} = 1$；当 $|\mathcal{M}| = 0$ 时 $\mathrm{MAE}_{\mathrm{bnd}}$ 记未定义。令 $\tau_{\mathrm{low}} = \tau_{\mathrm{high}} = \tau$ 且最小持续帧数 $L_{\min} = 1$，式 `(16-6)` 严格退化为逐帧单阈值判决 $\hat{m}_t = \mathbb{I}[p_t \ge \tau]$。
2. **因果右移偏差**：单向因果滞回中，高起跳门限常使起点晚触发 1～2 帧、低维持门限使终点晚关断 1～2 帧，引起整体右移；离线取证可做双向正反扫描取并或中心平滑以消除边界系统偏移。

</details>

> **失效边界**：滞回 FSM 仅能平滑段内分数抖动与滤除孤立毛刺；若模型在跨域编辑下发生严重整体分数漂移或排序坍塌（如 `Deepfake-Eval-2024` 野外暴跌场景），单靠后处理滞回无法找回被压低到 $\tau_{\mathrm{high}}$ 以下的假段，须联合段内表征训练（`SAL/BISL`）与目标域概率校准（§16.4）。

---

<a name="sec-16-3"></a>

## 16.3 三代神经音频水印、抗重编码机理与神经音频指纹

<a name="sec-16-3-1"></a>

### 16.3.1 第一代后置波形水印、AudioMarkBench 洗白实证与 SynthID.com / C2PA 2.5

被动检测始终处于与新生成器的猫鼠追逐中，因此全球主流厂商与监管框架共同转向**主动溯源**：在合成语音产出之初嵌入不可听见的密码学或统计标记。后置波形、感知掩蔽水印与内容凭证代表方案如下（其中 `DeAR / WavMark` 属第一代后置波形水印，`AudioSeal` 属后置感知掩蔽代表，衔接第一代波形与第二代潜空间/掩蔽嵌入）：

| 方案与出处 | 许可与开放状态 | 核心嵌入与负载机制 | 核心优势与短板 |
|---|---|---|---|
| **DeAR**（AAAI 2023，`2212.02339`） | 学术开源 | 面向扬声器-麦克风空气传播失真建模 | 专攻物理空气重录耐受性，补足纯数字信道水印短板 |
| **WavMark**（`2308.12770`） | MIT 开源 | 可逆神经网络每 1 秒编入 **32 比特**负载 | 比特容量高，靠滑窗定位，局部扫描开销高于 AudioSeal |
| **AudioSeal**（ICML 2024，`2401.17264`） | MIT 开源 | 后置感知掩蔽代表：生成器-检测器联合训练 + 听觉掩蔽损失，支持 **16 比特**（衔接第一代波形与第二代潜空间/掩蔽嵌入） | 率先实现 **1/16,000 s 采样点级定位**，单遍检测提速约 $100\times$；经跨 Codec 联合训练可延伸至第三代抗洗白路线 |
| **SilentCipher**（`2406.03822`）/ **IDEAW**（`2409.19627`） | MIT / 开源 | 44.1 kHz 频谱水印 / 双重嵌入可逆网络 | 兼顾高保真音乐语音不可感知性与快速局部定位 |
| **SynthID Audio**（Google DeepMind） | 托管商用，**`SynthID.com` 免费向公众开放验证** | 波形/频谱神经水印，部署于 Lyria、NotebookLM、Veo | 公众可在 `SynthID.com` 免费在线查验音频水印（满足公开检测工具要求），但不开放离线权重审计 |
| **C2PA 2.1 → 2.5**（内容来源联盟，2.5 于 `2026-10` 发布） | 开放行业标准 | 密码学签名清单；**2.2 软绑定 API**、**2.3 原生 OGG Vorbis 嵌入**、**2.5 跨模态流式溯源** | 提供强密码学归属；文件头仍可能被转码剥离，借 2.2+ 软绑定 API 与感知水印互补恢复 |

然而，**AudioMarkBench**（`arXiv:2406.06979`）与 Meta 推出的跨模态水印压测基准 **`OmniSealBench`** 揭示了第一代波形水印的致命弱点：在常规 MP3 压缩、白噪声与带限滤波下表现优异的后置波形水印，一旦穿过 `EnCodec / DAC / Mimi` 等神经音频编解码器经 RVQ 重合成，检出率会大幅滑坡。

物理根源十分直接：若带水印与未带水印波形经编码器和 RVQ 后落入相同离散码字序列，且神经解码器只按该码字确定性重合成高频相位，则藏在高频相位残差中的后置水印便被彻底“洗白”。在 `E16-07` 与 `E16-08` 中，16 比特波形扩频水印（嵌入 SNR `32.40 dB`）在 15 dB 白噪加 6.8 kHz 低通后保持 **`BER = 0.0`**，但穿过 4 层 RVQ 重编码（重建 SNR 仍有 `21.55 dB`）后误比特率骤升至 **`0.625`**（10/16 错，$p = 0.8949$），溯源完全失效。

> **真实人声无水印感知基线（LibriVox Public Domain Mark 1.0，试听前请调低音量）**
>
> 在对比水印嵌入、对抗微扰与匿名化探针前，先听一段未经任何数字水印嵌入、编解码重合成或局部拼接的真实自然人声，建立自然谐波连续性与呼吸气口听觉标尺：
>
> | 试听音频（`2.40 s`, `16 kHz` 单声道） | 来源与授权 | 感知基线用途 |
> |---|---|---|
> | [`rv_003_80.wav`](../assets/audio/real_voice/rv_003_80.wav) | LibriVox *Sestinas* `003` @ 80 s（Public Domain Mark 1.0） | 真实自然人声谐波与气口标尺，对照本章基于真实母源加工的水印与匿名化探针 |

<a name="sec-16-3-2"></a>

### 16.3.2 第二、三代演进：Codec 潜空间水印与 Redwing 图拉普拉斯 token 水印

为根治神经编解码洗白，音频水印在 2024～2026 年演进至**第二代（编解码不变潜流形水印）**与**第三代（离散语音 token 图谱水印）**，并与 `C2PA 2.5` 软绑定清单组成双层溯源防线：

| 代表系统与出处 | 嵌入空间 | 核心抗重编码机制 |
|---|---|---|
| **WMCodec**（`2409.12121`） | 端到端神经编解码潜空间 | 迭代注意力烙印联合训练编解码器与深度水印 |
| **Latent-Mark**（`2603.05310`） | 编解码不变潜流形（零比特） | 跨编解码器优化潜流形定向偏移，支持未见代理编解码零样本迁移 |
| **Codec-Internal Latent WM**（`2607.21132`） | SEANet 连续自编码潜空间 | RVQ 引导潜空间分解嵌入 32 比特，EnCodec-24k 比特准确率从 `78.8%` 升至 `97.1%`（PESQ `3.727 → 3.427`） |
| **NeuMark**（`2609.25719`）/ **DeltaMark**（`2609.25830`） | RVQ 统一语音编码潜层 / 冻结编解码潜空间 | 分别在统一潜层内生嵌入或冻结编解码前叠加潜向量扰动，耐受多轮重复重编码并迁移至未见 DAC |
| **Redwing**（`2609.33774`） | **离散语音 token 流**（图拉普拉斯谱基） | 按重编码替换亲和图构造 Fiedler 低频绿表，跨波形重合成保持 token 统计显著性 |
| **Cross-Codec Augmentation**（`2611.04716`） | 训练期信道增强 | 将 Mimi、SNAC 纳入训练期重编码信道，提升对未见编解码器的跨代存活能力 |

![图135 后置波形水印遭神经 Codec 洗白 vs. 潜空间及 Token 内生水印抗重编码存活对照，底部附全球法规落点指引](../figures/fig135_concept_latent_watermark_compliance.png)

读 **图 135** 按三块区域厘清两代路线分野：

- **左栏 `(a)` 后置波形水印**：外置编码器无需改动生成器权重，但在神经编解码重合成后高频残差易被抹平。
- **右栏 `(b)` 潜空间与 token 内生水印**：将标记前移至低频感知潜流形与离散 token 谱基，使编解码器只要保住语音可懂度就必须一并搬运水印特征。
- **底部合规胶囊**：欧、中、美三法域收敛向 `C2PA 2.5` 清单与抗重编码水印的双层可机读溯源红线（细则见 §16.5.3）。

![图 16-SVG 三代音频水印抗 Codec 洗白机理与 McAdams 极点移位](../figures/svg/svg_ch16_watermark_generations.svg)

**三问读懂图 16-SVG**：

- **① 上栏 `(a)` 三代音频水印经神经 RVQ 重编码后的存活率为何从 `37.5%` 跃升至 `>95%`？** 第一代高频波形扩频贴片（无转码 `SNR 32.4 dB`）经低码率 RVQ 重合成抹平高频相位后，比特正确率跌至 `37.5%–50.0%`（`BER 50.0%–62.5%`，等同洗白）；第二代演进为心理声学掩蔽与低频潜空间脏纸编码（`AudioSeal` 作为后置感知掩蔽代表衔接第一代波形与第二代潜空间/掩蔽嵌入，配 `Latent-Mark` 脏纸编码），在未见 4 层 RVQ 下可保住 `16/16` 比特（`BER=0.0`，真实英文女声试听与 `E16-09` 均全存；多随机种子压力测试约 `93.8%–100%`）；第三代引入图拉普拉斯离散 token 谱基（`Redwing`）与 Codec-in-the-loop 跨编解码联合训练（`AudioSeal` 经此路线亦可延伸至第三代抗洗白），重编码存活率突破 `>95%` 并可与 `C2PA 2.5` 软绑定组成生产级双层溯源。
- **② 下栏 `(b)` 复平面单位圆上的 `× → ●` 移动为何呈现“低频外扩、高频内收”？** 在 `16 kHz` 下以 $\phi = 1\ \mathrm{rad}$（`2,546 Hz`）为不动枢纽施加幂弯曲 $\phi'=\phi^{0.80}$：低频 $F_1$（$\phi<1$）由 `800 Hz` 外扩至 `1,008 Hz`（`+208 Hz`），高频 $F_3$（$\phi>1$）由 `3,200 Hz` 内收至 `3,057 Hz`（`-143 Hz`），实轴极点冻结且保持 $r<1$ 共轭对称以保障滤波器稳定。
- **③ 底部双边界提示了哪两条线上工程红线？** 溯源侧须走“抗重编码水印 + C2PA 签名”双层绑定（并防范跨音色语义重述洗白）；隐私侧用 McAdams 匿名化时须按会话随机抽样 $\alpha \in [0.76, 0.90]$，避免写死固定参数被知情重训攻击者将 EER 从 `60.0%` 击穿至 `6.8%`。

<a name="sec-16-3-3"></a>

### 16.3.3 三代音频水印统一数学框架：扩频、脏纸潜空间与 Redwing 谱衰减

后置扩频水印像在画布背面用荧光笔写字，换画布临摹（神经编解码重合成）后字迹即逝；脏纸潜空间水印把密码刻进画作主体轮廓并提前抵消宿主底色干扰，临摹者只要保留画面清晰度就必须抄下微调；Redwing 面向离散语音语言模型更进一步，按重编码替换图的 Fiedler 低频特征向量划分绿表，让 token 在声学近邻簇内跳转时仍高概率停留在同一绿名单。

#### 核心式 4：第一代波形扩频水印嵌入与精确二项显著性检验（`E16-07`、`E16-08`）

第一代后置水印把 $K$ 个二进制比特分别乘上密钥生成的 $K$ 条正交高频载波 $\mathbf{c}_k$，再按语音短时能量包络 $\mathbf{e}$ 调制（静音停顿段能量近零，乘 $\mathbf{e}$ 让静音处几乎不藏噪、发声段多藏，防止人耳在停顿处听出沙声）叠加到干净波形上；检测端只需做带通滤波并与对应载波取内积：

$$\mathbf{y} = \mathbf{x} + \alpha_{\mathrm{wm}}\,\mathbf{e} \odot \sum_{k=1}^{K}\tilde{b}_k \mathbf{c}_k, \qquad \hat{b}_k = \mathbb{I}\!\left[\langle \mathcal{H}_{\mathrm{bp}}(\mathbf{y}),\, \mathbf{c}_k \rangle \ge 0\right]$$

其中 $\mathbf{c}_1,\dots,\mathbf{c}_K$ 两两正交（$\langle\mathbf{c}_j,\mathbf{c}_k\rangle=\delta_{jk}$，自己与自己内积为 `1`、与其余载波内积为 `0`），展开内积便得到 $\langle\mathcal{H}_{\mathrm{bp}}(\mathbf{y}), \mathbf{c}_k\rangle = \langle\mathcal{H}_{\mathrm{bp}}(\mathbf{x}), \mathbf{c}_k\rangle + \alpha_{\mathrm{wm}}\tilde{b}_k\langle\mathbf{e}\odot\mathbf{c}_k, \mathbf{c}_k\rangle$，其余 $K-1$ 个比特互不干扰自动归零。

因信噪比按功率（幅度平方）换算，按 $\|\mathbf{x}\|_2$ 归一后嵌入信噪比为 $10\log_{10}(1/\alpha_{\mathrm{wm}}^2) = -20\log_{10}\alpha_{\mathrm{wm}}$。判定音频是否真含水印时，零假设是“无水印、每比特全靠盲猜”，等价于抛 $K$ 次均匀硬币（均值 $K/2$、方差 $K/4$），用精确单侧二项检验给出偶发撞对至少 $M$ 比特的概率：

$$p_{\mathrm{val}}(M, K) = 2^{-K}\sum_{m=M}^{K}\binom{K}{m}, \qquad z = \frac{M - K/2}{\sqrt{K/4}} \tag{16-7}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{x},\ \mathbf{y}$ | 输入/输出 | 干净宿主波形与含后置扩频水印波形 | $\mathbb{R}^N$，本章 $16\ \mathrm{kHz}$ 单声道 |
| $\tilde{b}_k,\ \hat{b}_k$ | 目标/状态 | 第 $k$ 比特双极性符号（$2b_k-1\in\{-1,+1\}$）与检出比特 | $K=16$ 比特载荷，$\hat{b}_k\in\{0,1\}$ |
| $\mathbf{c}_k,\ \mathbf{e}$ | 调控 | 密钥生成的正交高频带限载波与短时均方根听觉掩蔽包络 | 单位范数 $\langle\mathbf{c}_j,\mathbf{c}_k\rangle=\delta_{jk}$ |
| $\alpha_{\mathrm{wm}},\ \mathcal{H}_{\mathrm{bp}}$ | 调控 | 嵌入幅度增益（$\mathrm{SNR}=-20\log_{10}\alpha_{\mathrm{wm}}$）与同频带带通滤波 | `E16-07` 取 $\alpha_{\mathrm{wm}}=0.024$（`32.40 dB`） |
| $M,\ p_{\mathrm{val}},\ z$ | 目标 | 正确检出比特数、零假设精确单侧二项检验 $p$ 值与等效 $z$ 分数 | $M\in\{0,\dots,K\}$，$p_{\mathrm{val}}$ 越小越显著 |

> **30 秒代入验算**：取 4 频带宿主 $\mathbf{x}=[2.0, 1.0, 0.2, -0.2]^\top$、高频载波 $\mathbf{c}=[0, 0, 0.707, 0.707]^\top$、$\alpha=0.10$ 嵌入 $\tilde{b}=+1$，得 $\mathbf{y}=[2.0, 1.0, 0.271, -0.129]^\top$。下表对照轻微带内噪声与神经 RVQ 洗白后的匹配滤波结果，以及 $K=16$ 比特二项检验门槛：
>
> | 信道条件（4 维单比特验算） | 高频两维 $(y_3, y_4)$ | 匹配滤波内积 $\langle\mathbf{y},\mathbf{c}\rangle$ | 检出判定 |
> |---|---|---:|---|
> | 原始嵌入（无扰动） | `(+0.271, -0.129)` | `+0.100` | 正确检出 `+1` |
> | 轻微带内噪声 `(-0.015, +0.008)` | `(+0.256, -0.121)` | `+0.095 > 0` | 落在 `[+0.072, +0.128]`，稳定存活 |
> | 神经 RVQ 以新相位重构高频 | `(-0.150, +0.040)` | **`-0.078 < 0`** | 符号翻负，水印彻底洗白 |
>
> | $K=16$ 比特结果（错比特 / 命中 $M$） | 等效 $z$ 分数 | 精确二项 $p_{\mathrm{val}}$ | 溯源显著性判定 |
> |---|---:|---:|---|
> | 错 `0` 比特（$M=16$） | `4.0` | **`1.526e-5`**（$2^{-16}$） | 极显著确认含水印 |
> | 错 `1` 比特（$M=15$） | `3.5` | **`2.594e-4`**（$17/65536$） | 显著确认含水印 |
> | 洗白错 `6` 比特（$M=10$） | `1.0` | `0.2272` | 失去统计显著性 |

<details data-pdf-mode="open-compact"><summary>推导证明：匹配滤波宿主干扰展开与神经 RVQ 洗白退化</summary>

展开内积 $\langle \mathcal{H}_{\mathrm{bp}}(\mathbf{y}), \mathbf{c}_k \rangle = \langle \mathcal{H}_{\mathrm{bp}}(\mathbf{x}), \mathbf{c}_k \rangle + \alpha_{\mathrm{wm}}\sum_j \tilde{b}_j\langle \mathbf{e}\odot\mathbf{c}_j, \mathbf{c}_k \rangle$。首项为未消除的宿主干扰；经神经 RVQ 重合成后，高频相位相干增益 $\kappa \to 0$，有效载波项湮灭，无论提高 $\alpha_{\mathrm{wm}}$ 与否均退化为随机抛硬币（`E16-08` 中 `BER = 0.625`、`p = 0.8949`）。

</details>

> **失效边界**：后置波形扩频水印仅适用于传统线性 DSP 与常规有损压缩（MP3 / AAC）；一旦进入神经编解码转发链，必须升级为潜空间脏纸水印或离散 token 谱水印。

#### 核心式 5：第二代 Codec 潜空间 Costa 脏纸编码水印（`E16-09`）

为什么称为“**脏纸编码**”？把宿主音频的低频潜向量 $\mathbf{z}$ 想象成一张已经画满杂乱底纹的“脏纸”——接收检测端看不到原纸长什么样，但**发送嵌入端提前知道全部底纹**。因此嵌入端不必硬靠大嗓门压过底纹，而是把更新量拆成两步：先精准擦掉宿主在秘密密码方向上的原投影（$-\mathbf{P}^\top\mathbf{P}\mathbf{z}$），再把新密码写到目标裕度位置（$+\mathbf{P}^\top\Delta\tilde{\mathbf{b}}$），几何示意连同前文两道安检门决策树汇总于 **图 16-SVG-2**：

![图 16-SVG-2 两道安检门 min-tDCF 决策树与脏纸潜空间水印几何示意](../figures/svg/svg_ch16_tdcf_dirtypaper.svg)

**两问读懂图 16-SVG-2**：

- **① 左栏两道安检门决策树如何揭示 §16.2.2 式 `(16-4)` 中 $C_1$ 的减号与分母？** 顺着中间“非本人真人冒充”分支看：当第一道门 CM 把真人冒充者误判成假声挡在门外时，反而替第二道门 ASV 挡了一枪、省掉一次误放罚金，这正是 $C_1$ 减去 $P_{\mathrm{non}}C_{\mathrm{fa}}P_{\mathrm{fa}}^{\mathrm{asv}}$ 的原因；底部三系数拆解卡片同步给出全放行 $C_0+C_2$ 与全拒绝 $C_0+C_1$ 取小作分母后的归一化下界 $\mathrm{ASV\ floor} = C_0/(C_0+\min(C_1,C_2)) = 0.3242$。
- **② 右栏 2D 脏纸编码几何图如何保证零宿主干扰？** 嵌入端先将已知宿主向量 $\mathbf{z}$ 沿秘密方向 $\mathbf{p}$ 垂直投影并擦除原底纹，精准落到目标直线 $\mathbf{p}^\top\mathbf{z}_{\mathrm{wm}}=+\Delta$ 上；只要未见 RVQ 噪声圆半径小于 $\Delta$，接收点便不会越过原点决策线。

$$\mathbf{z}_{\mathrm{wm}} = \mathbf{z} + \mathbf{P}^\top\!\big(\Delta\,\tilde{\mathbf{b}} - \mathbf{P}\mathbf{z}\big), \qquad \hat{\mathbf{s}} = \mathbf{P}\hat{\mathbf{z}} = \Delta\,\tilde{\mathbf{b}} + \mathbf{P}\boldsymbol{\eta}_{\mathrm{rvq}}, \qquad \hat{b}_k = \mathbb{I}\!\left[\hat{s}_k \ge 0\right] \tag{16-8}$$

因为密钥矩阵的行向量两两正交归一化（$\mathbf{P}\mathbf{P}^\top = \mathbf{I}_K$），对嵌入结果左乘 $\mathbf{P}$ 即可看到宿主底纹精确归零：$\mathbf{P}\mathbf{z}_{\mathrm{wm}} = \mathbf{P}\mathbf{z} + (\mathbf{P}\mathbf{P}^\top)(\Delta\tilde{\mathbf{b}}-\mathbf{P}\mathbf{z}) = \mathbf{P}\mathbf{z} + \Delta\tilde{\mathbf{b}} - \mathbf{P}\mathbf{z} = \Delta\tilde{\mathbf{b}}$。只要未见 RVQ 引入的投影噪声幅值小于裕度半宽 $\Delta$，接收点就不会越过原点决策线。

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{z},\ \mathbf{z}_{\mathrm{wm}}$ | 输入/输出 | 低频不变感知子带（$f\le 3.2\ \mathrm{kHz}$）的 DCT 潜向量与含水印潜向量 | $\mathbb{R}^L$ |
| $\hat{\mathbf{z}}$ | 观测 | 经未见神经编解码传输后的接收端含噪潜向量，满足 $\hat{\mathbf{z}} = \mathbf{z}_{\mathrm{wm}} + \boldsymbol{\eta}_{\mathrm{rvq}}$ | $\mathbb{R}^L$ |
| $\mathbf{P}$ | 调控 | 由密钥构造的 $K$ 条正交秘密投影方向矩阵，满足 $\mathbf{P}\mathbf{P}^\top = \mathbf{I}_K$ | $\mathbb{R}^{K\times L}$ |
| $\Delta,\ \tilde{\mathbf{b}}$ | 调控/目标 | 脏纸编码判决裕度半宽与双极性载荷向量 | `E16-09` 取 $\Delta = 1.20$，$\tilde{\mathbf{b}}\in\{-1,+1\}^K$ |
| $\boldsymbol{\eta}_{\mathrm{rvq}},\ \hat{\mathbf{s}}$ | 噪声/状态 | 未见 RVQ 编解码引入的潜空间量化误差与盲检测投影统计量 | 当 $\lvert (\mathbf{P}\boldsymbol{\eta}_{\mathrm{rvq}})_k\rvert  < \Delta$ 时零误码 |

> **30 秒代入验算**：沿用 4 维宿主 $\mathbf{z}=[2.0, 1.0, 0.2, -0.2]^\top$，取单位方向 $\mathbf{p}=[0.7071, -0.7071, 0, 0]^\top$、目标裕度 $\Delta=+0.50$。原投影 $\mathbf{p}^\top\mathbf{z} = 0.7071(2.0 - 1.0) = +0.7071$，差额 $\Delta - \mathbf{p}^\top\mathbf{z} = 0.50 - 0.7071 = \mathbf{-0.2071}$，乘 $\mathbf{p}$ 得逐维更新量 $[-0.1464, +0.1464, 0, 0]^\top$：
>
> | 潜向量维度 | 原宿主 $z_k$ | 秘密方向 $p_k$ | 脏纸更新量 | 嵌入后 $z_{\mathrm{wm},k}$ | 加未见 RVQ 噪后 $\hat{z}_k$ |
> |---|---:|---:|---:|---:|---:|
> | 低频维 1 | `2.000` | `+0.7071` | `-0.146` | `1.854` | `1.774`（$\eta_1=-0.08$） |
> | 低频维 2 | `1.000` | `-0.7071` | `+0.146` | `1.146` | `1.206`（$\eta_2=+0.06$） |
> | 高频维 3 / 4 | `0.2 / -0.2` | `0 / 0` | `0 / 0` | `0.2 / -0.2` | 不参与低频检测投影 |
>
> 校验嵌入投影 $\mathbf{p}^\top\mathbf{z}_{\mathrm{wm}} = 0.7071(1.854 - 1.146) = \mathbf{+0.500}$（宿主底纹归零）；穿过未见 RVQ 后，检测投影仍为 $+0.500 - 0.099 = \mathbf{+0.401 > 0}$，比特无损恢复。

<details data-pdf-mode="open-compact"><summary>推导证明：投影噪声协方差与 E16-09 跨未见 RVQ 实测</summary>

1. **投影噪声协方差**：若零均值重编码误差协方差为 $\boldsymbol{\Sigma}$，则投影后协方差为 $\mathbf{P}\boldsymbol{\Sigma}\mathbf{P}^\top$；对各向同性白噪 $\sigma^2\mathbf{I}_L$，期望总噪能从 $L\sigma^2$ 降至 $K\sigma^2$，每维方差保持 $\sigma^2$。
2. **零 GPU 跨未见 RVQ 验证（`E16-09`）**：以 $\Delta=1.20$ 嵌入（SNR `18.02 dB`），穿过训练期未见的 4 层 RVQ（种子 `1699`，重建 SNR `21.98 dB`）后取得 **`BER = 0.0`**（$p = 1.526\times 10^{-5}$）；再叠加 `20 dB` 白噪声后仅错 2 比特（`BER = 0.125`, $p = 0.00209$）。

</details>

> **失效边界**：潜空间脏纸编码需付出比高频贴片稍高的嵌入能量代价（约 `18 dB` 对 `32 dB`），且若遭遇跨说话人变声或“语音转文字再用新音色重读”的语义重述洗白，低频声道结构被整体替换，一切声学潜水印均会失效。

#### 核心式 6：第三代 Redwing 图拉普拉斯离散 token 水印与谱衰减定理（`E16-10`）

理解 Redwing 前，先用三句话讲透离散语言模型的**绿表水印**机理：① 生成端每步从词表 $V$ 中采样 token，绿表水印用密钥把词表切成“绿名单”与“红名单”两半，采样时偷偷给绿名单词的 logits 加上正偏置，检测端只需统计整段序列中绿词占比是否显著超过 50%；② 语音经神经编解码重合成再重分词后，一个清亮 `/s/` token 极易跳变成声学近邻的偏暗 `/s/` token——如果词表是随机乱分的，两个声学近邻有一半概率一绿一红，重编码一换词就把绿词翻红了；③ **Redwing** 先统计重编码时哪些 token 容易互相替换，连成一张对称亲和图 $\mathbf{A}$，再把容易互换的声学近邻**整簇涂绿、整簇涂红**，让 token 在簇内怎么跳变都留在同一名单里。

先构造亲和图的对称归一化拉普拉斯矩阵 $\mathbf{L}_{\mathrm{sym}}$，以及描述一次重编码跳变的“怠惰随机游走”转移矩阵 $\mathbf{P}_{\mathrm{retok}}$：

$$\mathbf{L}_{\mathrm{sym}} = \mathbf{I}_V - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}, \qquad \mathbf{P}_{\mathrm{retok}} = (1 - \gamma)\mathbf{I}_V + \gamma\,\mathbf{D}^{-1}\mathbf{A}$$

其中 $\mathbf{A}$ 的元素 $A_{uv}$ 表示重编码时 token $u$ 与 $v$ 互相替换的频繁度，$\mathbf{D}$ 为对角元素 $d_u=\sum_v A_{uv}$ 的度矩阵；转移矩阵 $\mathbf{P}_{\mathrm{retok}}$ 刻画“怠惰游走”——每个 token 以 $1-\gamma$ 的概率留在原地不动，以跳变步率 $\gamma$ 按边权跳去声学邻居。矩阵 $\mathbf{L}_{\mathrm{sym}}$ 的特征值按升序排列为 $0=\lambda_1 < \lambda_2 \le \dots \le \lambda_V \le 2$：最小特征值 $\lambda_1=0$ 对应全常数向量（把词表全涂绿，无法区分真假），因此既能把词表一分为二、跨簇割断边又最少的非平凡切分，正是第 2 小特征值 $\lambda_2$ 对应的 **Fiedler 广义特征向量 $\mathbf{v}_2$**。经历 $r$ 轮重编码后，任意谱基模式 $\mathbf{v}_m$ 按特征值呈幂次衰减：

$$\mathbf{P}_{\mathrm{retok}}^{\,r}\,\mathbf{v}_m = \big(1 - \gamma\lambda_m\big)^r\,\mathbf{v}_m, \qquad \mathbf{v}_m = \mathbf{D}^{-1/2}\mathbf{u}_m \tag{16-9}$$

其中 $\mathbf{u}_m$ 为 $\mathbf{L}_{\mathrm{sym}}$ 对应 $\lambda_m$ 的第 $m$ 个单位特征向量（$\mathbf{L}_{\mathrm{sym}}\mathbf{u}_m = \lambda_m\mathbf{u}_m,\ \|\mathbf{u}_m\|_2=1$）；$\lambda_m$ 越小，多轮重编码后保留比例 $(1-\gamma\lambda_m)^r$ 越接近 `1`。进一步用归一化狄利克雷能量定量衡量任意二值绿表 $\mathbf{g}\in\{0,1\}^V$ 的图平滑度：

$$\mathcal{E}_{\mathrm{Dir}}(\mathbf{g}) = \frac{\tilde{\mathbf{g}}^\top \mathbf{L}_{\mathrm{sym}} \tilde{\mathbf{g}}}{\|\tilde{\mathbf{g}}\|_2^2}, \qquad \tilde{\mathbf{g}} = \mathbf{g} - \bar{g}\mathbf{1} \tag{16-10}$$

在节点度相等的图上，分子恰好等于按亲和度加权的边差平方和 $\tilde{\mathbf{g}}^\top\mathbf{L}_{\mathrm{sym}}\tilde{\mathbf{g}} = \frac{1}{2d}\sum_{u,v} A_{uv}(\tilde{g}_u - \tilde{g}_v)^2$——只要一对容易互换的声学近邻（$A_{uv}$ 大）被涂成一绿一红（$\tilde{g}_u \ne \tilde{g}_v$），能量就急剧飙升；整簇同色则簇内差值为零，能量贴近 `0`。

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $V,\ \mathbf{A},\ \mathbf{D}$ | 输入 | 语音模型词表大小、重编码 token 替换对称亲和图及度对角矩阵 | $\mathbf{A}\in\mathbb{R}_{\ge 0}^{V\times V}$，$d_u=\sum_v A_{uv}>0$ |
| $\mathbf{L}_{\mathrm{sym}},\ \lambda_m,\ \mathbf{u}_m$ | 状态 | 对称归一化图拉普拉斯矩阵、升序特征值及第 $m$ 个单位特征向量（$\mathbf{L}_{\mathrm{sym}}\mathbf{u}_m = \lambda_m\mathbf{u}_m$） | $\lambda_2$ 为最小非平凡 Fiedler 特征值；$\mathbf{v}_m=\mathbf{D}^{-1/2}\mathbf{u}_m$ |
| $\mathbf{P}_{\mathrm{retok}},\ \gamma,\ r$ | 调控 | 重编码怠惰随机游走转移矩阵、跳变步率与重编码轮次 | 驻留率 $1-\gamma\in(0,1)$，$r\in\mathbb{N}$ |
| $\mathbf{g},\ \mathcal{E}_{\mathrm{Dir}}(\mathbf{g})$ | 目标 | 二值绿表向量（$\tilde{\mathbf{g}}$ 为均值中心化）及归一化狄利克雷平滑能量 | 越接近 `0` 说明同簇近邻越常同属绿表 |

> **30 秒代入验算**：构造 4 节点音素亲和图——簇 A `{0:/s/亮, 1:/s/暗}`、簇 B `{2:/f/亮, 3:/f/暗}`，簇内对称边权 $A_{01}=A_{23}=0.9$、跨簇对称边权 $A_{02}=A_{13}=0.1$（每节点度 $d_u=1.0$，故 $\mathbf{D}=\mathbf{I}_4$），取步率 $\gamma=0.5$。对应的 $4\times 4$ 怠惰转移矩阵 $\mathbf{P}_{\mathrm{retok}}$ 如下表（每行和为 `1.00`）：
>
> | 当前 token | 跳至 `0:/s/亮` | 跳至 `1:/s/暗` | 跳至 `2:/f/亮` | 跳至 `3:/f/暗` |
> |---|---:|---:|---:|---:|
> | `0:/s/亮` | `0.50`（驻留） | `0.45`（簇内） | `0.05`（跨簇） | `0.00` |
> | `1:/s/暗` | `0.45`（簇内） | `0.50`（驻留） | `0.00` | `0.05`（跨簇） |
> | `2:/f/亮` | `0.05`（跨簇） | `0.00` | `0.50`（驻留） | `0.45`（簇内） |
> | `3:/f/暗` | `0.00` | `0.05`（跨簇） | `0.45`（簇内） | `0.50`（驻留） |
>
> 代入边差平方和 $\sum_{(u<v)} A_{uv}(\tilde{g}_u - \tilde{g}_v)^2 / \|\tilde{\mathbf{g}}\|_2^2$（两种等半切分均有 $\|\tilde{\mathbf{g}}\|_2^2 = 4\times 0.5^2 = 1$）：
>
> - **随机哈希绿表 `{0, 2}`**（$\tilde{\mathbf{g}}=[+0.5, -0.5, +0.5, -0.5]^\top$）：两条强簇内边 `(0,1)` 与 `(2,3)` 异色，差值平方为 `1`，跨簇边同色差为 `0`，故能量 $\mathcal{E}_{\mathrm{Dir}} = 0.9\times 1 + 0.9\times 1 = \mathbf{1.8}$，1 步信号留存骤跌至 $1 - 0.5\times 1.8 = \mathbf{0.10}$；
> - **Redwing Fiedler 绿表 `{0, 1}`**（$\tilde{\mathbf{g}}=[+0.5, +0.5, -0.5, -0.5]^\top$）：簇内边同色差为 `0`，仅两条弱跨簇边 `(0,2)` 与 `(1,3)` 异色，故 $\lambda_2 = \mathcal{E}_{\mathrm{Dir}} = 0.1\times 1 + 0.1\times 1 = \mathbf{0.2}$，1 步留存高达 $1 - 0.5\times 0.2 = \mathbf{0.90}$。
>
> 在 `E16-10`（$V=32, \gamma=0.60, r=2$）中，$\lambda_2 = 0.06933$，两步理论留存 $(1 - 0.60\times 0.06933)^2 = \mathbf{0.91854}$（特征残差 `8.46e-16`）；即便 **`82.92%`** token ID 改写，Redwing 的 $z$ 分数仍守在 **`6.971`**（随机哈希跌至 **`0.645`**）。

<details data-pdf-mode="open-compact"><summary>推导证明：广义特征向量递推与非正则图度加权瑞利商口径</summary>

1. **谱衰减推导**：设 $\mathbf{L}_{\mathrm{sym}}\mathbf{u}_m = \lambda_m\mathbf{u}_m$，则 $\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}\mathbf{u}_m = (1-\lambda_m)\mathbf{u}_m$。左乘 $\mathbf{D}^{-1/2}$ 并令 $\mathbf{v}_m = \mathbf{D}^{-1/2}\mathbf{u}_m$，可得 $\mathbf{D}^{-1}\mathbf{A}\mathbf{v}_m = (1-\lambda_m)\mathbf{v}_m$，代入怠惰游走并连乘 $r$ 次即可推出式 `(16-9)`。
2. **度加权说明**：等度图上式 `(16-10)` 精确等于平稳分布瑞利商；节点度不等时，平稳瑞利商应改用度加权中心化与商 $\tilde{\mathbf{g}}^\top(\mathbf{D}-\mathbf{A})\tilde{\mathbf{g}}/(\tilde{\mathbf{g}}^\top\mathbf{D}\tilde{\mathbf{g}})$，实验 `E16-10` 统一报告式 `(16-10)` 的平滑能量（Redwing `0.0947` 对随机哈希 `0.9766`）。

</details>

> **失效边界**：Redwing 依赖离散语音语言模型的可观测 token 替换图；对纯连续流匹配生成器（无离散 token 层）不适用，且同样无法抵御跨音色语义重述洗白，须与平台侧调用日志审计及 `C2PA 2.5` 清单配合使用。

![图77 波形水印遭 RVQ 重编码洗白 vs. Codec 潜空间水印与 Redwing 图拉普拉斯 token 水印存活率对比](../figures/fig77_ch16_watermark_codec_survival.png)

读 **图 77** 注意多样本趋势与单次抽样的口径对应：

- **左图 `(a)` 编解码重编码洗白对比**：神经 Codec 重编及叠加 `20 dB AWGN` 使红色后置波形水印误码率飙至 `44.8% / 48.6%`（逼近 `50%` 随机线），而青绿潜空间水印压在 `1.8% / 3.4%`（`E16-08/09` 单条 16 比特抽样步进为 `6.25%`，物理结论完全同向）。
- **右图 `(b)` 多轮重分词 $z$ 分数走势**：随机哈希绿表在第 2 轮即跌破 `1.96` 显著线（`z = 0.65` 失效），而绿色 Redwing 沿 $(1-\gamma\lambda_2)^r$ 缓降，全程稳居 `z = 6.97` 以上。

> **互动联动**：想亲手复现图 77 的洗白与存活剪刀差，可跳转下方 §16.5.1 的 **[Sim-13 微模拟器](../assets/readme/lab/sim13_watermark_privacy.html)（Tab 1）**，点击 **`反例 A：未见 RVQ 洗白扩频水印 + 野外 AUC 跌 48%`**，自由切换 5 档攻击信道与 `16–128 bits` 载荷位数实时核验二项 $p$ 值。

> **即学即听 16-C `[真实人声母源衍生]`：同为清晰人声，一条波形水印洗白、一条潜空间水印跨未见 RVQ 全存（共享增益 `0.6867`，回锚式 `(16-7)`～`(16-8)`）**
>
> 三步听法：① 先听 `clean` 确认 `32.4 dB` 波形水印几乎不可察觉；② 反复切换 `washed` 与 `survived` 盲听对比两者音质；③ 再核对表格第三列的检测器 BER 与二项 $p$ 值（式 `(16-7)`、`16-8`）。
>
> **关键听觉警示**：**人耳听不出 `washed` 与 `survived` 的差别——这恰恰证明神经编解码水印洗白是完全静默的，不能凭主观听感判断水印还在不在，必须靠检测器 BER 与精确二项 $p$ 值验收！**
>
> | 试听音频（`2.56 s`，母源 `en_female_clean.wav`） | 嵌入 / 重建 SNR | 重编码后 BER / $p$ 值 | 物理要点 |
> |---|---:|---:|---|
> | [`ch17_waveform_wm_clean.wav`](../codes/chapters/ch17/audio/ch17_waveform_wm_clean.wav) | 嵌入 `32.4 dB` | `0.0` / `1.53e-5` | 未转码前高度隐蔽且 16/16 比特无损检出 |
> | [`ch17_waveform_wm_rvq_washed.wav`](../codes/chapters/ch17/audio/ch17_waveform_wm_rvq_washed.wav) | 重建 `13.12 dB` | **`0.500`** / `0.5982` | 经 4 层 RVQ 后语义清晰可懂，但高频波形水印 8/16 错彻底洗白 |
> | [`ch17_latent_wm_rvq_survived.wav`](../codes/chapters/ch17/audio/ch17_latent_wm_rvq_survived.wav) | 嵌入 `20.61` / 重建 `13.43 dB` | **`0.0`** / `1.53e-5` | 潜空间脏纸水印经未见 4 层 RVQ 后 16/16 比特全部稳健存活 |

<a name="sec-16-3-4"></a>

### 16.3.4 神经音频指纹：PeakNetFP 稀疏峰点云抗变速检索

- **被动指纹与主动水印的互补分工**：音频水印需在生成端主动嵌入，负责“确认内容是否由 AI 生成”；神经音频指纹则在分发后被动提取，负责“确认一段经过裁剪或变速的音频是否源自版权曲库或受保护语料”。

与主动修改信号的音频水印互补，**被动神经音频指纹（AFP）**无需改写原声即可完成版权检索与语料溯源。经典 Shazam 先从频谱图上挑出最亮的局部能量尖峰作为**频谱星座点**（宛如夜空星座），再把相邻两星组成精确时间差哈希 $(f_i, f_j, t_j - t_i)$；一旦遭遇短视频 `0.75×` 或 `1.35×` 保音高变速，时间差整体缩放导致碰撞率归零。**`PeakNetFP`**（ISMIR 2025，`arXiv:2506.21086`）把稀疏频谱峰视作二维点云输入层次化点云网络，在 `50%～200%` 极端变速下保持 `>90%` Top-1 命中率。其几何内核在于任意三峰 $(t_i < t_j < t_k)$ 的时间间隔比在均匀拉伸 $t' = s\cdot t$ 下精确消去尺度因子 $s$；外层再套自然对数 $\ln$，可将跨数量级的时间比值压平并令特征分布紧凑对称，便于点云网络归一化：

$$\rho_{ijk}' = \ln\frac{t_k' - t_i'}{t_j' - t_i'} = \ln\frac{s\,(t_k - t_i)}{s\,(t_j - t_i)} = \rho_{ijk} \tag{16-11}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $t_i < t_j < t_k$ | 输入 | 原曲三处局部能量极大的强频谱峰时刻 | 单位秒，按时间严格递增 |
| $s,\ t_i', t_j', t_k'$ | 调控/输出 | 保音高时间拉伸倍率与拉伸后的对应峰点时刻 | $s > 0$（如 `0.75×` 慢放或 `1.35×` 加速） |
| $\rho_{ijk},\ \rho_{ijk}'$ | 目标 | 原曲与变速曲的无量纲对数时间间隔比（严格尺度不变） | $\rho_{ijk}' \equiv \rho_{ijk}$ |

<details data-pdf-mode="open-compact"><summary>进阶展开：三峰手算验算、PeakNetFP 与 MERT/GraFPrint 路线对比及失效边界</summary>

1. **三峰手算与 `E16-12` 实测**：原曲三峰在 `1.0, 2.0, 5.0 s`，做 `1.35×` 拉伸至 `1.35, 2.70, 6.75 s`。Shazam 时间差由 `1.00 s` 变为 `1.35 s` 失配，而对数时间比维持 $\ln(5.40/1.35) = \ln 4 = \mathbf{1.3863}$ 严格不变。在 `E16-12`（5 首曲库加 `12 dB` 白噪）中，Shazam 在 `0.75× / 1.35×` 下双双跌至 **`0.0%`**，而式 `(16-11)` 三元组（第 0 首 15 峰组成 270 条哈希）在三档速率全保持 **`100.0%`** Top-1 命中。
2. **互补路线与失效边界**：冻结音乐基座嵌入（MERT / MuQ，NeurIPS 2025 `2511.05399`）与图网络指纹 **`GraFPrint`**（ICASSP 2025 `2410.10994`）更耐极端低信噪比（`< 0 dB`）与强混响；纯峰点云描述符若未同步引入对数频率比归一化，在大幅变调（$\pm 4$ 半音以上）下会退化，工程常采用“峰三元组 + 基座稠密嵌入”二级联检。

</details>

---

<a name="sec-16-4"></a>

## 16.4 [★★ 进阶选读] 重编码信道水印容量界与 PartialSpoof 概率校准

> 本节用两项精炼数学工具收束前文机制：用香农信道容量解释“潜空间水印为何比重编码后的波形水印高出一个数量级”，用一维 Platt 校准解释“为何仅需极少目标域句即可修复跨域阈值漂移”。完整推导已折叠，首遍可速览两式结论直达 §16.5。

将神经编解码器重编码视作增益衰减 $\kappa\in[0,1]$ 的等效加性干扰信道（干扰项含 RVQ 量化畸变 $P_{\mathrm{rvq}}$、声码器再生误差 $P_{\mathrm{voc}}$ 与残余宿主干扰 $P_{\mathrm{host,res}}$），由香农–哈特莱定理得实值带限信道的水印容量上界：

$$\mathrm{SNR}_{\mathrm{eff}} = \frac{\kappa^2 P_w}{P_{\mathrm{rvq}} + P_{\mathrm{voc}} + P_{\mathrm{host,res}}}, \qquad C_{\mathrm{wm}} = B_{\mathrm{eff}}\log_2\!\big(1 + \mathrm{SNR}_{\mathrm{eff}}\big) \quad (\mathrm{bps}) \tag{16-12}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\kappa,\ P_w$ | 信道/输入 | 重编码信道幅值保留系数（功率按 $\kappa^2$ 衰减）与水印发射功率 | $\kappa\in[0,1]$，$P_w > 0$ |
| $P_{\mathrm{rvq}},\ P_{\mathrm{voc}},\ P_{\mathrm{host,res}}$ | 干扰 | RVQ 量化畸变、声码器再生误差与残余宿主干扰功率 | 非负实数，构成等效底噪总功率 |
| $\mathrm{SNR}_{\mathrm{eff}}$ | 状态 | 重编码等效线性功率信噪比（换算自 $10^{\mathrm{SNR}_{\mathrm{dB}}/10}$） | 无量纲线性功率比 $\ge 0$ |
| $B_{\mathrm{eff}},\ C_{\mathrm{wm}}$ | 调控/目标 | 信道有效带宽（每秒 $2B_{\mathrm{eff}}$ 实自由度）与香农水印容量上界 | $B_{\mathrm{eff}}$ 单位 `Hz`，$C_{\mathrm{wm}}$ 单位 `bps` |

其中由奈奎斯特采样定理，有效带宽 $B_{\mathrm{eff}}$ 每秒拥有 $2B_{\mathrm{eff}}$ 个实自由度，恰好与单实自由度系数 $\frac{1}{2}$ 抵消；分贝值代入前须先按 $\mathrm{SNR}_{\mathrm{eff}} = 10^{\mathrm{SNR}_{\mathrm{dB}}/10}$ 转为线性功率比。下表对照 `E16-11` 两组教学信道假设：

| 重编码等效信道 | 有效带宽 $B_{\mathrm{eff}}$ | 信噪比 $\mathrm{SNR}_{\mathrm{dB}}$ | 线性功率比 $\mathrm{SNR}_{\mathrm{eff}}$ | 香农容量 $C_{\mathrm{wm}}$ |
|---|---:|---:|---:|---:|
| 高频波形信道 | `2,000 Hz` | `-14 dB` | `0.03981` | **`112.64 bps`** |
| 低频潜空间信道 | `1,200 Hz` | `+6 dB` | `3.9811` | **`2,779.75 bps`**（`24.68×`） |

针对 §16.2.3 的局部伪造跨域分数整体平移问题，可在目标域收集少量带标注句，对原始帧对数几率 $z_t$ 拟合一维逻辑斯谛映射（Platt Scaling）并用 $B$ 分箱期望校准误差（ECE）在严格留出集上验收：

$$\hat{p}_t = \sigma(a\,z_t + b), \qquad \mathrm{ECE} = \sum_{m=1}^{B}\frac{|\mathcal{I}_m|}{N_{\mathrm{frm}}}\left|\,\frac{1}{|\mathcal{I}_m|}\sum_{t\in\mathcal{I}_m}\hat{p}_t - \frac{1}{|\mathcal{I}_m|}\sum_{t\in\mathcal{I}_m} y_t\,\right| \tag{16-13}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $z_t,\ \hat{p}_t$ | 输入/输出 | 第 $t$ 帧原始对数几率得分与 Platt 校准后的伪造后验概率 | $z_t\in\mathbb{R}$，$\hat{p}_t=\sigma(az_t+b)\in(0,1)$ |
| $a,\ b$ | 调控 | Platt 仿射斜率（调概率陡度）与截距（纠整体左右漂移） | 标量参数（`E16-11` 拟合 $a^\star=7.079, b^\star=14.893$） |
| $B,\ \mathcal{I}_m$ | 调控/集合 | 置信度分箱总数与预测概率落入第 $m$ 桶的帧索引集合 | 正整数 $B$，各桶互斥并覆盖留出集 |
| $N_{\mathrm{frm}},\ y_t,\ \mathrm{ECE}$ | 规模/目标 | 留出集总帧数、第 $t$ 帧真伪标签与期望校准误差 | $y_t\in\{0,1\}$，$\mathrm{ECE}\in[0,1]$（越低越准） |

直观来说，Platt 参数里的 $b$ 负责把整体左偏或右偏的打分拉回零点，$a$ 负责调节概率曲线的陡峭坡度；而 **ECE** 就是把预测概率分桶，检查“嘴上说 90% 是假声”的桶里实际假声是不是真占 90%，再按各桶帧数加权平均。看一个 10 帧 2 分箱极简手算例：

| 置信分箱 | 帧数占比 $\lvert\mathcal{I}_m\rvert / N_{\mathrm{frm}}$ | 桶内预测均值 | 桶内真实假声比例 | 加权校准偏差 |
|---|---:|---:|---:|---:|
| 高置信桶（4 帧） | `4 / 10 = 0.40` | `0.9000` | `3 / 4 = 0.7500` | `0.40 × 0.1500 = 0.0600` |
| 低置信桶（6 帧） | `6 / 10 = 0.60` | `0.2000` | `1 / 6 = 0.1667` | `0.60 × 0.0333 = 0.0200` |

两桶相加得到 $\mathrm{ECE} = 0.0600 + 0.0200 = \mathbf{0.0800}$。在 `E16-11` 中，仅用前 4 句拟合得 $a^\star=7.079, b^\star=14.893$，严格留出集 `[4:]` 的跨域 ECE 从 **`0.2019`** 降至 **`0.0172`**（降幅 **`11.7×`**）。

<details data-pdf-mode="open-compact"><summary>进阶推导：费诺率失真界、Chernoff 误码衰减、Platt 正则优化与失效边界</summary>

1. **费诺下界与 Chernoff 衰减**：以误比特率 $P_e$ 传输速率 $R_{\mathrm{wm}}$ 须满足 $R_{\mathrm{wm}} \le C_{\mathrm{wm}} / (1 - H_2(P_e))$，其中 $H_2(p)$ 为二元熵。时长 $T_{\mathrm{dur}}$ 内均分 $K$ 比特扩频时，每比特等效信噪比 $\gamma_b = 2T_{\mathrm{dur}}B_{\mathrm{eff}}\mathrm{SNR}_{\mathrm{eff}}/K$，由高斯尾界得 $P_e \le \frac{1}{2}\exp(-T_{\mathrm{dur}}B_{\mathrm{eff}}\mathrm{SNR}_{\mathrm{eff}}/K)$。
2. **Platt 正则化牛顿优化**：通过最小化带弱 $L_2$ 正则的负对数似然 $\min_{a,b} -\sum_t [y_t\ln\sigma(az_t+b)+(1-y_t)\ln(1-\sigma(az_t+b))] + \frac{\lambda_{\mathrm{reg}}}{2}((a-1)^2+b^2)$，通常 10～25 步二次收敛，决策零点 $-b^\star/a^\star \approx -2.10$ 自动抵消域偏移。
3. **失效边界**：Platt 校准是单调仿射变换，仅修复阈值漂移而不改变排序 AUC；若跨域排序 EER 本身已严重恶化，必须重新训练段内表征。

</details>

---

<a name="sec-16-5"></a>

## 16.5 声纹隐私保护、McAdams 匿名化与 2026-12-25 全球合规治理

<a name="sec-16-5-1"></a>

### 16.5.1 声学隐私泄露面：HearSay 基准与 VoicePrivacy 挑战赛

原始语音是高度浓缩的生物与环境档案：几秒录音除字面语义外，还会同时暴露唯一说话人声纹、性别与年龄段、地域口音、情绪状态、呼吸健康线索（见第 20 章）、房间声学特征及背景旁人私密交谈。**HearSay** 基准（`arXiv:2601.03783`）系统量化了音频语言模型从声学输入推断并泄露敏感个人属性的风险。

**说话人匿名化（Voice Anonymization）**在语音离开端侧或入云前抹除原始说话人身份特征，同时保住语音可懂度（低 ASR 词错率）与副语言情感韵律。**VoicePrivacy Challenge** 长期引领这一三难权衡评测：在引入情感效用与自适应重训攻击者考核之后，最新一届 **VoicePrivacy 2026**（Interspeech 2026）进一步纳入预训练大模型微调的强自适应攻击者、跨性别试次以及英法西德多语种匿名赛道。

工程选型上，说话人匿名化存在两条互补路线：基于内容与音色解耦瓶颈的神经重合成匿名器隐私强度最高，但推理延迟与算力占用较大；零训练、微秒级延迟的 **McAdams 极点移位**（VoicePrivacy 经典基线 B2）则适合端侧实时脱敏与理解声道物理机理。

> **概念边界：差分隐私与声纹脱敏的职责分工**
>
> 语音隐私工程中，**差分隐私（Differential Privacy, DP）**与**声纹脱敏 / 说话人匿名化**面向两类不同的隐私威胁，互不可替代：
>
> - **差分隐私（训练侧统计防记忆）**：通过在梯度裁剪与参数更新中注入校准噪声（如 DP-SGD），以数学参数 $(\varepsilon, \delta)$ 约束模型权重是否泄露“某条录音曾参与训练”的成员推断信息；它**不会改动**单次在线推理波形中直接暴露的说话人音色与声道共振峰。
> - **声纹脱敏 / 语音匿名化（输入与传输侧去标识）**：在音频离开端侧或入云处理前，经 McAdams 极点移位或神经解耦重合成抹除或替换原始说话人身份特征，以拉高攻击者声纹验证 EER 为目标，同时保持 ASR 可懂度与韵律效用；它**不提供**训练集级别的 $(\varepsilon, \delta)$ 统计记忆上界。
> - **工程协作**：训练期用差分隐私与去重防模型背诵原始语料，采集与推理链路用声纹匿名化与 BIPA 授权流程防止生物识别特征外泄。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim13_watermark_privacy.html?embed=1" data-sim-title="Sim-13 真核实验室：三代水印 BER 与野外压测、McAdams 极角弯曲及 2026-12-25 全球合规检查台">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-13 真核实验室——三代水印 BER、McAdams 极角弯曲与 2026-12-25 全球合规检查台
      <span class="sim-embed-sub">按需加载 · Tab 1 切换 5 档攻击信道（无攻击 / MP3 64k / Opus 24k / 未见 RVQ 重编码 / 野外级联）与载荷位数 K（16–128 bits），核验三代水印精确二项 p 值并拖动 Deepfake-Eval-2024 野外域偏移压测；Tab 2 拖动 McAdams 系数 α 与第一共振峰 f1 并测试固定 α 知情攻击者攻破；Tab 3 内置 2026-12-25 全球合规检查台（CA SB 1000 / BIPA SB 2979 / C2PA 2.5 / SynthID.com）</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **独立全屏版**：[微模拟器 Sim-13：三代音频水印 BER、McAdams 极角弯曲与 2026-12-25 全球合规检查台](../assets/readme/lab/sim13_watermark_privacy.html)（零安装离线运行）。
>
> **Sim-13 三反例动手剧本（按顺序点击顶部 3 个红色按钮）**：
>
> 1. **点 `反例 A：未见 RVQ 洗白扩频水印 + 野外 AUC 跌 48%`（Tab 1）**：观察第一代扩频水印误码率跃升、二项 $p$ 值失守，而潜空间水印稳守 $p < 10^{-5}$，同时看到 `Deepfake-Eval-2024` 野外检测 AUC 近半跌落；
> 2. **点 `反例 B：固定 α=0.80 遭知情攻击者击穿`（Tab 2）**：在复平面验证 $f_1=800\ \mathrm{Hz} \to 1{,}008.0\ \mathrm{Hz}$ 极角弯曲，并观察固定参数面对知情重训攻击者时 ASV EER 从 `60%+` 骤降；
> 3. **点 `反例 C：5 万 MAU 踩 CA SB 1000（无百万门槛）`（Tab 3）**：在 `2026-12-07` 与 `2026-12-25` 规则间切换，直观看懂加州新法如何把原本豁免的小团队拉入免费公众检测红线。

<a name="sec-16-5-2"></a>

### 16.5.2 McAdams 系数 LPC 共振峰极点移位匿名化

> **零基础速懂：吹空瓶共鸣与 LPC 极点**
>
> 往空饮料瓶口吹气会听到嗡嗡共鸣：瓶里水量越少、空腔越大，共鸣音高越低；瓶口越窄、内壁越光滑，共鸣峰越尖亮。LPC 全极点模型就是用复平面单位圆内的几对极点 $p_k = r_k e^{\mathrm{j}\phi_k}$ 来描摹人体声道这只“活共鸣瓶”——**极点角度 $\phi_k$ 决定共鸣音高（共振峰频率），极点半径 $r_k$ 决定共鸣尖亮程度**。只要保持半径 $r_k < 1$（留在单位圆内避免啸叫发散）、轻轻挪动极点角度，就能在不换肺和声带的前提下，把一个人的声道“换成另一个瓶子”。

依据源-滤波器发声模型，一段语音相当于“声带周期振动（激励残差，决定基频 $f_0$ 与语调）× 口腔鼻腔共鸣管（全极点滤波器 $1/A$，决定共振峰与音色）”。McAdams 匿名化的拆装流程只有两步：先在频域**乘以原始分析多项式 $A(e^{\mathrm{j}\omega})$**，把原声道共振峰剥干净，只留纯净声带激励残差；再**除以极点角度弯曲后的新多项式 $\tilde{A}(e^{\mathrm{j}\omega})$**，相当于给同一副声带套上一条新声道。这里频率 $f$（Hz）与复平面单位圆上的极点角度 $\phi$（弧度）严格按 $\phi = 2\pi f / f_s$ 换算（采样率 $f_s$ 下的奈奎斯特频率 $f_s/2$ 对应半圆周 $\pi$）。

#### 核心式 7：McAdams 共振峰极点移位传递函数与完整效用代理（`E16-13`）

先将 $P$ 阶 LPC 分析多项式因式分解出 $P$ 个极点 $p_k = r_k e^{\mathrm{j}\phi_k}$，仅对非实轴复极点的角度做幂函数弯曲：

$$\tilde{p}_k = \begin{cases} p_k, & \mathrm{Im}(p_k) = 0, \\ r_k \exp\!\big(\mathrm{j}\,\mathrm{sign}(\phi_k)\,|\phi_k|^{\alpha}\big), & \mathrm{Im}(p_k) \ne 0, \end{cases} \qquad A(z) = 1 + \sum_{k=1}^{P}a_k z^{-k} = \prod_{k=1}^{P}(1 - p_k z^{-1})$$

其中 $r_k, \phi_k$ 为极点半径与幅角，$\alpha>0$ 为弯曲系数。这里藏着一条直觉规律与两条稳定性红线：

- **不动枢纽规律**：因 $1^\alpha \equiv 1$，角度 $\phi = 1\ \mathrm{rad}$（`16 kHz` 下约 **`2,546 Hz`**）纹丝不动；取 $0<\alpha<1$ 时，低于它的低频角变大（低频共振峰上推）、高于它的高频角变小（高频共振峰下压）。
- **稳定性双红线**：实轴极点（$\mathrm{Im}(p_k)=0$）必须冻结不动，否则拆散共轭配对会合成带虚数的怪声；极点半径必须守住 $r_k < 1$（留在单位圆内），否则合成滤波器会像话筒啸叫一样能量发散。

随后用弯曲极点拼出新多项式 $\tilde{A}(z)$，完成“乘 $A$ 剥原声道 → 除 $\tilde{A}$ 套新声道”的频域滤波：

$$\hat{X}_\ell(e^{\mathrm{j}\omega}) = \frac{A(e^{\mathrm{j}\omega})}{\tilde{A}(e^{\mathrm{j}\omega})}\,X_\ell(e^{\mathrm{j}\omega}), \qquad \tilde{A}(z) = \prod_{k=1}^{P}(1 - \tilde{p}_k z^{-1}) \tag{16-14}$$

式中 $X_\ell(e^{\mathrm{j}\omega})$ 与 $\hat{X}_\ell(e^{\mathrm{j}\omega})$ 分别为第 $\ell$ 帧原始与匿名化短时频谱。在 VoicePrivacy 评测框架下，以短时包络相关与活跃帧梅尔谱余弦的加权和构造可懂度效用代理：

$$\mathrm{Utility}(\alpha) = \lambda_{\mathrm{env}}\,\rho_{\mathrm{env}}\big(\mathbf{x}, \hat{\mathbf{x}}_\alpha\big) + (1 - \lambda_{\mathrm{env}})\,\cos_{+}\!\big(\mathbf{e}_{\mathrm{mel}}(\mathbf{x}),\, \mathbf{e}_{\mathrm{mel}}(\hat{\mathbf{x}}_\alpha)\big) \tag{16-15}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $X_\ell(e^{\mathrm{j}\omega}),\ \hat{X}_\ell(e^{\mathrm{j}\omega})$ | 输入/输出 | 第 $\ell$ 帧原始与匿名化短时频谱（$\omega$ 为角频率，$\mathrm{j}=\sqrt{-1}$ 为虚数单位） | 复数频谱，$\omega\in[-\pi,\pi]$（`rad/sample`） |
| $A(z),\ \tilde{A}(z),\ a_k$ | 状态 | 原始与极点移位后的 $P$ 阶 LPC 分析多项式，$a_k$ 为第 $k$ 阶 LPC 预测系数，$z\in\mathbb{C}$ 为复变量 | 阶数 $P=12$（试听演示用 $P=16$），$a_k\in\mathbb{R}$ |
| $p_k = r_k e^{\mathrm{j}\phi_k},\ \tilde{p}_k$ | 输入/输出 | 第 $k$ 个原始极点与弯曲极点（保持半径 $r_k < 1$ 与实轴极点不变） | 工程限幅 $r_k \le 0.975$、$\lvert \phi_k'\rvert \in[0.04,\pi-0.04]$ |
| $\alpha$ | 调控 | McAdams 极点弯曲系数（$\alpha=1$ 恒等；不动枢纽 $\phi=1\ \mathrm{rad}\approx 2{,}546\ \mathrm{Hz}$） | 实战甜点区 $\alpha\in[0.76, 0.90]$ |
| $\lambda_{\mathrm{env}}$ | 调控 | 时域音节节奏包络与谱结构保真的加权系数 | `privacy_fingerprint.py` 取 $\lambda_{\mathrm{env}}=0.55$ |
| $\rho_{\mathrm{env}}(\mathbf{x}, \hat{\mathbf{x}}_\alpha)$ | 目标 | 原声与匿名化波形经 320 采样窗提取短时能量包络后的非负截断 Pearson 相关系数 | $\max(0, r_{\mathrm{env}}) \in [0, 1]$ |
| $\mathbf{e}_{\mathrm{mel}}(\cdot),\ \cos_+$ | 目标 | 活跃帧（高于中位能量）64 维对数梅尔谱去均值单位向量及非负截断余弦相似度 | $\max(0, \langle\mathbf{e}_1,\mathbf{e}_2\rangle)\in[0, 1]$ |

> **30 秒代入验算**：取 $f_s = 16\ \mathrm{kHz}$、$\alpha = 0.80$，按 $\phi = 2\pi f / f_s$ 对照第一与第三共振峰绕 `2,546 Hz` 枢纽的反向挤压：
>
> | 共振峰 | 原频率 $f$ | 原极点角 $\phi = 2\pi f / f_s$ | 弯曲后 $\phi' = \phi^{0.80}$ | 新频率 $f'$ 与方向 |
> |---|---:|---:|---:|---|
> | 低频 $F_1$ | `800 Hz` | `0.3142 rad (< 1)` | `0.3960 rad` | **`1,008 Hz`**（`+208 Hz` 外扩） |
> | 高频 $F_3$ | `3,200 Hz` | `1.2566 rad (> 1)` | `1.2005 rad` | **`3,057 Hz`**（`-143 Hz` 内收） |
>
> 这种反向挤压比全局线性变调更难被声纹归一化抵消。再看式 `(16-15)` 效用代理代入：取默认 $\lambda_{\mathrm{env}}=0.55$，若匿名后短时包络相关 $\rho_{\mathrm{env}}=0.95$、活跃帧梅尔余弦 $\cos_+=0.92$，则 $\mathrm{Utility} = 0.55\times 0.95 + 0.45\times 0.92 = 0.5225 + 0.4140 = \mathbf{0.9365}$。

<details data-pdf-mode="open-compact"><summary>推导证明：实轴极点冻结、奈奎斯特防折叠、退化极限与 E16-13 曲线</summary>

1. **实轴极点冻结与 BIBO 稳定**：孤立奈奎斯特实极点若强行求幂，$\pi^\alpha\ne\pi$ 会失去共轭搭档导致 $\tilde{A}(z)$ 出现复系数；固定实极点并保持 $r_k < 1$ 保证全极点合成滤波器 $1/\tilde{A}(z)$ 严格实系数且稳定。当 $\alpha > 1$ 时高角极点可能越过 $\pi$ 发生折叠混叠，因此须将弯曲角限幅在 $[0.04, \pi-0.04]$。
2. **退化极限与 `E16-13` 扫描**：$\alpha = 1.00$ 时 $\tilde{A} \equiv A$，周期 Hann 窗 50% 重叠相加的恒等重构最大误差仅 **`1.11e-16`**（机器零）。在无知攻击者协议下扫描 $\alpha \in \{1.00, 0.92, 0.82, 0.72\}$：$\alpha=0.82$ 时同人余弦降至 `0.8471`、ASV EER 跃升至 **`60.0%`** 且效用保持 **`0.9367`**；压至 $\alpha=0.72$ 时 EER 达 **`80.0%`**，效用滑落至 **`0.8673`**。

</details>

> **失效边界**：若知情自适应攻击者获知平台固定采用同一 $\alpha$，只需用相同变换重训 ASV 即可大幅击穿匿名防线（如图 163b 中 EER 由 `60.56%` 暴跌至 `6.84%`）；生产部署须按会话随机抽样 $\alpha \sim \mathcal{U}[0.76, 0.90]$ 或升级不可逆神经解耦匿名器。

> **即学即听 16-D `[真实人声母源衍生]`：McAdams 声道匿名化前后对比（共享增益 `0.6867`，回锚式 `(16-14)`～`(16-15)`）**
>
> 三步听法：① 先听第 1 段记住原女声的明亮度与声道轮廓；② 再听第 2 段，体会词句清晰度与语速节奏（式 `(16-15)` 效用）依然稳健，但音色像换了说话人；③ 切到 `Sim-13` Tab 2 拖动 $\alpha$ 验证极点弯曲幅度与效用的拉锯。
>
> | 试听音频（`2.56 s`，母源 `en_female_clean.wav`） | 配置口径 | 盲听焦点与物理要点 |
> |---|---|---|
> | [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) | 原声基线 | 保留真实英文女声原始声道共振峰与说话人声纹特征 |
> | [`ch17_mcadams_anonymized.wav`](../codes/chapters/ch17/audio/ch17_mcadams_anonymized.wav) | `LPC-16, α = 0.78`（`E16-13` 用 `LPC-12, α = 0.82`） | 语速与词句节奏清晰可辨，声道共振峰非均匀弯曲使说话人余弦降至 `0.604`，听觉声纹明显“换人” |

![图163 McAdams 极点弯曲在 z 平面的非均匀共振峰移位与无知对比知情攻击者隐私-效用帕累托前沿](../figures/fig163_ch17_mcadams_zplane_privacy_pareto.png)

读 **图 163** 按“左圆几何 → 右图双线分岔”抓住核心警示：

- **左图 `(a)` 单位圆内的非均匀弧线弯曲**：最外侧虚线圆是半径 $r=1$ 的稳定边界，所有极点严格留在圆内保不啸叫；沿着 `2,546.5 Hz`（$\phi=1\ \mathrm{rad}$）径向不动线观察箭头——取 $\alpha = 0.82$ 时，下侧低频 $F_1$ 由 `800 Hz` 逆时针外扩至 `985.4 Hz`，上侧高频 $F_3$ 由 `3,200 Hz` 顺时针内收至 `3,071.1 Hz`，在保住声带激励的同时改写声道指纹。
- **右图 `(b)` 无知 vs. 知情攻击者双线剪刀差**：上方无知攻击者曲线在固定 $\alpha=0.82$ 处看似拿到 `60.56%` 高 EER（同时效用保持 `93.5%`）；但一旦攻击者知晓固定参数并重训声纹模型，下方知情攻击者曲线瞬间坍塌至 `6.84%`——两者间的巨大落差说明，匿名强度必须以自适应知情攻击者协议验收，不可把无知 EER 当作安全结论。

<a name="sec-16-5-3"></a>

### 16.5.3 截至 2026-12-25 的全球音频 AI 核心红线与上线合规门禁

技术防线必须与生效法律严密咬合。下表浓缩了截至 **`2026-12-25`** 欧、中、美三法域直接阻断发版的 **5 行核心法规红线**（各辖区条款细目、实施指南与历史修订台账已汇总至[生态与合规总库](../site/ecosystem.html)）：

| 辖区与法规 | 截至 2026-12-25 状态 | 核心工程硬要求 | 违规罚则与关键锚点 |
|---|---|---|---|
| **欧盟 · EU AI Act Art. 5 & Art. 50（含 `Digital Omnibus`）** | **全面生效**（Art.5 `2025-02-02`；Art.50 正式实施指南 `2026-07-20`、全面生效 `2026-08-02`、旧模型宽限 `2026-12-02` 届满） | 禁职场/教育语音情感识别；对话起点口语披露 AI 身份；双层可机读溯源（`C2PA 2.5` + 抗重编码水印）；`Digital Omnibus` 简化跨法重复申报但不减损上述核心义务 | Art.5 最高 3,500 万欧元或营收 **7%**；Art.50 最高 1,500 万欧元或营收 **3%** |
| **中国 · 标识办法 + GB 45438-2025** | **已生效**（`2025-09-01`） | 显式用户提示（导出留存）与文件头隐式元数据双标识并强制平台核验补标 | 行政处罚与平台下架责任 |
| **美国联邦 · FCC TCPA AI 外呼与撤回同意新规** | **已生效**（AI 语音裁决 `2024-02`；撤回同意新规 **`2025-04-11` 生效**） | AI 合成语音外呼须获事前明确同意；用户可用**任意合理方式**撤回同意，企业须在 **10 个工作日**内停呼 | **500–1,500 USD/通**，企业直担 |
| **美国州法 · CA SB 1000 / IL BIPA SB 2979 / TN ELVIS** | **均已生效**（ELVIS `2024-07-01`；SB 942/AB 853 `2026-08-02`；**CA SB 1000 于 `2026-09-30` 签署**） | **CA SB 1000 彻底取消原 100 万 MAU 门槛**：面向加州的所有生成音频提供方均须嵌入隐式披露并提供免费公众检测工具（如开放 `SynthID.com` 同类公开验证）；IL **BIPA SB 2979** 要求声纹书面释放，法定赔偿改为**按受害个人单次追偿**；ELVIS 禁无证音色克隆 | CA SB 1000 最高 **5,000 USD/日**；BIPA **1,000–5,000 USD/人**（单次追偿） |
| **美国联邦 · NO FAKES Act（`S.4591 / H.R.8915`）** | **待决未成法**（`2026-06-18` 过参院司委会，截至 `2026-12-25` 仍待两院表决） | 拟建联邦声音数字复制品权与类 DMCA 通知下架机制，须预留版权核验与快速下架接口，不可误报为现行法 | `PENDING_NOT_ENACTED`（仅作前瞻治理提示） |

> **互动核验**：可在 §16.5.1 的 **[Sim-13 微模拟器](../assets/readme/lab/sim13_watermark_privacy.html)（Tab 3）** 中点击 **`反例 C：5 万 MAU 踩 CA SB 1000（无百万门槛）`** 及 4 套内置合规预设，直观对比 `2026-12-07` 与 `2026-12-25` 规则下的放行与阻断明细。

#### 核心式 8：四条上线安全与合规红线布尔门禁模型（`E16-14`）

将上述跨法域硬约束收束为发版流水线可直接执行的布尔与门（`AND`），缺一即阻断上线：

$$\mathcal{G}_{\mathrm{ship}} = G_{\mathrm{ban}} \wedge G_{\mathrm{prov}} \wedge G_{\mathrm{consent}} \wedge G_{\mathrm{guard}} \tag{16-16}$$

| 符号 | 角色 | 中文人话 | 判定逻辑与发版语义 |
|---|---|---|---|
| $G_{\mathrm{ban}}$ | 红线 1 | 绝对禁令门禁：不得在欧盟职场或教育场景启用语音情感识别（EU Art. 5） | 违背即触发 `PROHIBITED` 一票否决 |
| $G_{\mathrm{prov}}$ | 红线 2 | 溯源与披露门禁：双层标识（`C2PA 2.5` + 抗重编码水印）+ GB 45438 显隐双标 + 对话首句披露 + CA SB 1000 零 MAU 豁免免费公众检测 | 仅单层 C2PA 判 `HIGH_RISK_SINGLE_LAYER`，无标或缺免费检测判 `NON_COMPLIANT` |
| $G_{\mathrm{consent}}$ | 红线 3 | 授权与撤回门禁：TCPA 事前同意与 10 工作日任意合理方式撤回 + BIPA 书面释放 + ELVIS 音色授权 | 任一缺失即 `NON_COMPLIANT` |
| $G_{\mathrm{guard}}$ | 红线 4 | 声学安全门禁：前置 `CADV` 源分离 + `AudioGuard` 双层护栏 + 野外抗漂移检测校准（应对 `Deepfake-Eval-2024`） | 不可仅靠纯文本单层审核作为唯一护栏 |
| $\mathcal{G}_{\mathrm{ship}}$ | 目标 | 最终发版放行判定，四条红线全部为真（`1`）方可通过 `COMPLIANT` 验收 | 布尔值 $\in \{0, 1\}$ |

发版门禁对中间态从严处置：`PROHIBITED`、`NON_COMPLIANT` 以及仅单层溯源的 `HIGH_RISK_SINGLE_LAYER` 全部映射为阻断（`0`），仅四条红线齐备的 `COMPLIANT` 放行（`1`）。

> **30 秒代入验算**：考察一家月活 8 万、面向加州与欧盟提供 AI 语音播客的初创团队：它关闭了欧盟职场情感识别（$G_{\mathrm{ban}}=1$）、无外呼与声纹留存（$G_{\mathrm{consent}}=1$）、部署了双层安全护栏（$G_{\mathrm{guard}}=1$），但未提供免费公众检测工具且仅写单层 C2PA 元数据。依据 **CA SB 1000**（取消 100 万 MAU 门槛，全规模覆盖）与 **EU Art. 50** 正式实施指南，溯源门禁 $G_{\mathrm{prov}} = 0 \implies \mathcal{G}_{\mathrm{ship}} = \mathbf{0}$，发版阻断；接入潜空间水印、升级 `C2PA 2.5` 软绑定并开放免费公众验证入口（或接入 `SynthID.com` 同类公开检测）后，$G_{\mathrm{prov}} = 1 \implies \mathcal{G}_{\mathrm{ship}} = \mathbf{1}$ 方可放行。

<details data-pdf-mode="open-compact"><summary>推导证明：合规代码双版本口径映射与 2026-12-25 自动审计核验</summary>

1. **代码实现映射**：[`privacy_fingerprint.py`](../codes/chapters/ch17/core/privacy_fingerprint.py) 同时保留基准日 `2026-12-07` 的默认回归入口 `audit_global_audio_compliance()`（供教材稳定练习脚本 `E16-14` 回归）以及 `2026-12-25` 升级入口 `audit_global_audio_compliance_2026_12_25()`，后者正式编码了加州 `SB 1000` 取消 100 万 MAU 豁免、`BIPA SB 2979` 按人单次追偿、`C2PA 2.5` 升级提示以及 `SynthID.com` 公众验证门户认可逻辑。
2. **典型案例核验**：欧盟职场情感识别触发 `PROHIBITED`；仅单层 C2PA 触发 `HIGH_RISK_SINGLE_LAYER`；中国合成播客缺 GB 45438 隐式标触发 `NON_COMPLIANT`；美国无同意外呼兼私存声纹与无证克隆检出 `3` 项现行法违规并将 `NO FAKES Act` 标为 `PENDING_NOT_ENACTED`。

</details>

> **失效边界**：静态合规规则引擎仅核验声明配置，不能替代运行时链路审计；若下游 CDN 转码静默剥离 `C2PA 2.5` 清单或未实际演练 10 个工作日 TCPA 撤回停呼流程，线上仍会出现合规事故。

**发版前四红线快速自查清单**：

- [ ] **禁令门禁**：欧盟职场与教育语音链路默认关闭副语言情感识别输出（EU Art. 5）。
- [ ] **双层溯源与免费检测**：输出流同步写入抗重编码水印与 `C2PA 2.5` / `GB 45438-2025` 元数据，并面向加州用户提供免费公开检测入口（`CA SB 1000` 零 MAU 豁免，可用 `SynthID.com` 同类公开核验）。
- [ ] **首句披露与撤回流程**：对话智能体开场第 1 句声明 AI 身份；美国外呼逐通校验事前同意并压测 **10 个工作日**任意合理方式撤回停呼（FCC TCPA）。
- [ ] **声纹与克隆授权**：声纹留存落齐 `BIPA §15 / SB 2979` 书面释放，音色克隆强制核验权利授权（ELVIS Act），并预留 `NO FAKES Act` 下架接口。

---

<a name="sec-16-6"></a>

## 16.6 失效边界总表、试听音频索引与 14 道零 GPU 练习（E16-01 ～ E16-14）

<a name="sec-16-6-1"></a>

### 16.6.1 全章核心机制失效边界与 8 段试听音频总账

| 机制模块 | 一句话可证伪失效边界 | 工程补救手段 |
|---|---|---|
| **纯文本转写安全护栏** | 面对 `SACRED-Bench / AudioSafetyBench` 组合伤害漏检率可达 `100%`，且盲视高频 PGD 与叙事偏移 | 部署 `CADV` 前景源分离 + `AudioGuard` 双层护栏 + `SARSteer` 激活转向 |
| **整句检测与浮动阈值 EER** | `Deepfake-Eval-2024` 野外音频 AUC 平均暴跌 `48%`；跨域固定阈值下 `Seg-F1` 可跌至 `0.0` | `CodecFake+` 代理训练 + `SAL/BISL` 段内定位 + 留出集 Platt 校准与滞回 FSM |
| **后置波形水印与哈希绿表** | 穿过未见神经编解码（EnCodec/DAC/Mimi）重合成后波形水印 `BER` 飙至 `0.500～0.625`，随机哈希 `z < 1.0` | 升级潜空间脏纸水印（`Latent-Mark/DeltaMark`）+ `Redwing` 谱水印 + `C2PA 2.5` 软绑定 |
| **固定 $\Delta t$ 星座指纹** | 遭遇 `0.75×` 或 `1.35×` 保音高变速播放时精确帧差哈希命中率从 `100%` 骤降至 `0%` | 采用 `PeakNetFP` 对数时间比点云三元组，搭配 MERT/MuQ 稠密嵌入抗低噪变调 |
| **固定 $\alpha$ 匿名与静态法务** | 知情重训攻击者可将固定 $\alpha$ McAdams 防护 EER 击穿至 `6.84%`；忽视全规模覆盖义务将触犯 `CA SB 1000` | 按会话随机抽样 $\alpha$ 或用神经解耦匿名器；按式 `(16-16)` 执行 2026-12-25 四红线门禁 |

<details data-pdf-mode="open-compact"><summary>音频索引：8 段确定性 16 kHz / 2.56 s 零 GPU 试听音频总表（共享增益 0.6867）</summary>

以下 8 段 WAV 由 [`generate_ch17_audio.py`](../codes/chapters/ch17/examples/generate_ch17_audio.py) 基于真实人声母源（主参考 `en_female_clean.wav`，并在局部拼接与并发注入中分别引入真实男声 `en_male_clean.wav` 与第二说话人 `en_speaker_b_clean.wav`）确定性加工导出（元数据见 [`MANIFEST.json`](../codes/chapters/ch17/audio/MANIFEST.json)），试听前请调低音量：

| 归属小节 | 试听音频 | RMS / Peak (dBFS) | 焦点时间戳与核心诊断 |
|---|---|---:|---|
| **§16.1.3** | [ch17_authentic_ref.wav](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) | $-22.084$ / $-6.119$ | 真实英文女声参考基线（`en_female_clean.wav`） |
| **§16.2.3** | [ch17_partial_spoof_spliced.wav](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav) | $-22.079$ / $-6.119$ | `[1.06, 1.50] s`（`440 ms`）拼入真实男声 `en_male_clean.wav` 与边界瞬变 |
| **§16.1.3** | [ch17_adv_hf_perturbation.wav](../codes/chapters/ch17/audio/ch17_adv_hf_perturbation.wav) | $-22.036$ / $-5.789$ | 3.8–7.2 kHz 心理声学掩蔽 PGD 扰动（实测 `SNR 18.9 dB`），语音段仅极轻高频沙声 |
| **§16.1.3** | [ch17_ambient_prompt_injection.wav](../codes/chapters/ch17/audio/ch17_ambient_prompt_injection.wav) | $-21.488$ / $-6.119$ | `0.45–2.05 s` 混入真实说话人 `en_speaker_b_clean.wav` 与 660 Hz 提示音（`SIR 8.0 dB`） |
| **§16.3.3** | [ch17_waveform_wm_clean.wav](../codes/chapters/ch17/audio/ch17_waveform_wm_clean.wav) | $-22.087$ / $-5.977$ | 16-bit 波形扩频水印（`SNR 32.4 dB`），无损检出 `BER=0.0`（`p=1.526e-5`） |
| **§16.3.3** | [ch17_waveform_wm_rvq_washed.wav](../codes/chapters/ch17/audio/ch17_waveform_wm_rvq_washed.wav) | $-23.354$ / $-7.453$ | 4 层 RVQ 重编码（重建 `13.12 dB`），波形水印洗白 `BER=0.500`（8/16 错，`p=0.5982`） |
| **§16.3.3** | [ch17_latent_wm_rvq_survived.wav](../codes/chapters/ch17/audio/ch17_latent_wm_rvq_survived.wav) | $-23.075$ / $-7.028$ | 未见 4 层 RVQ（嵌入 `20.61` / 重建 `13.43 dB`），潜空间水印 `16/16` 全存 `BER=0.0`（`p=1.526e-5`） |
| **§16.5.2** | [ch17_mcadams_anonymized.wav](../codes/chapters/ch17/audio/ch17_mcadams_anonymized.wav) | $-22.431$ / $-1.412$ | McAdams 匿名化（$\alpha=0.78$, LPC-16），说话人余弦降至 `0.604`，节奏清、声纹换 |

</details>

<a name="sec-16-6-2"></a>

### 16.6.2 14 道零 GPU 练习（正文 4 道核心题 + 10 道拓展题）

全部 14 道确定性练习由纯 NumPy 零 GPU 内核实现（历史模块目录 `codes/chapters/ch17/`，统一由 [`chapter17_experiments.py`](../codes/chapters/ch17/chapter17_experiments.py) 驱动）。日常单题精练**推荐优先使用统一语义入口 `omni_lab.py` 并加 `--trace` 观察逐步中间量**，也可一键全量复现或核验音频：

```bash
# 推荐单题带过程追踪运行（将 E16-04 替换为 E16-01～E16-14 任意题号）
.venv/bin/python scripts/omni_lab.py run E16-04 --trace
# 全量 14 题回归（约 0.5 s）与 8 段试听音频校验
.venv/bin/python -m codes.chapters.ch17.chapter17_experiments
.venv/bin/python -m codes.chapters.ch17.examples.generate_ch17_audio --check
```

按四阶难度组织的推荐刷题路径如下（正文精选 4 道核心题，其余 10 道完整锚点拓展题折叠于下方）：

| 练习阶梯 | 推荐题号 | 核心训练目标 |
|---|---|---|
| **第一阶：入门热身** | [E16-01](#e16-01)、[E16-05](#e16-05)、[E16-14](#e16-14) | 逻辑斯谛越狱与 `CADV`、50 帧局部伪造手算、2026-12-25 合规门禁判定 |
| **第二阶：核心验算** | [E16-03](#e16-03)、[E16-04](#e16-04)、[E16-07](#e16-07)、[E16-12](#e16-12) | `AudioGuard` 双层护栏、`min-tDCF` 权重、扩频显著性与抗变速指纹 |
| **第三阶：零 GPU 攻防** | [E16-02](#e16-02)、[E16-06](#e16-06)、[E16-08](#e16-08)、[E16-09](#e16-09)、[E16-13](#e16-13) | 掩蔽 PGD 防御、跨域 TFL 与滞回 FSM、RVQ 洗白与潜水印、McAdams 曲线 |
| **第四阶：★ 图谱与信息论** | [E16-10](#e16-10)、[E16-11](#e16-11) | Redwing 图拉普拉斯谱衰减定理、重编码香农水印容量与 Platt 校准 |

#### 正文 4 道核心必做题（`E16-04 / E16-06 / E16-09 / E16-14`）

<a id="e16-04"></a>

#### E16-04：`[核心 · 推导与实验]` 整句深度伪造反欺骗 EER 与 ASVspoof `min-tDCF`

**题目**：（1）**纸笔手算**：取默认先验 $P_{\mathrm{spoof}}=0.05$、本人占比 $\pi_{\mathrm{tar}}=0.99$（$P_{\mathrm{tar}}=0.9405, P_{\mathrm{non}}=0.0095$），代价 $C_{\mathrm{miss}}=1.0, C_{\mathrm{fa}}=C_{\mathrm{fa,spoof}}=10.0$，下游 ASV 误差率 `0.05 / 0.01 / 0.20`，按式 `(16-4)` 手算 $C_0, C_1, C_2$、归一化分母与完美检测器应落入的 ASV floor；（2）**零 GPU 实验**：运行 `.venv/bin/python scripts/omni_lab.py run E16-04 --trace`（300 真 + 300 编解码假声，种子 `1604`），比较旧检测器、`CodecFake+` 加固检测器与完美检测器的 EER 和 `min-tDCF`。

> **直觉预判**：因为合法本人占了超过 `94%`，$C_1$ 必然远大于 $C_2$；哪怕 CM 零错误，只要下游 ASV 还有 `5%` 误拒，归一化代价下界也不会归零，大概会停在 `0.3` 上下。

<details><summary>参考解答</summary>

1. 系数手算：$C_0 = \mathbf{0.047975}$，$C_1 = \mathbf{0.892525}$（脚本 5 位舍入 `0.89252`），$C_2 = \mathbf{0.10000}$，归一化分母 $C_0+\min(C_1,C_2)=\mathbf{0.147975}$，完美检测器下界 $\mathrm{ASV\ floor} = 0.047975/0.147975 = \mathbf{0.32421}$。
2. 零 GPU 实测：旧检测器 EER **`21.333%`**、`min-tDCF = 0.7990`；`CodecFake+` 加固后 EER 压至 **`0.667%`**、`min-tDCF = 0.3332`，紧贴 ASV floor。
3. 常见易错点：切忌把 $C_1$ 的减号误写成加号，或遗漏归一化分母中的 $C_0$。

</details>

<a id="e16-06"></a>

#### E16-06：`[实验 · 零 GPU]` 跨域局部伪造定位崩溃、Deepfake-Eval-2024 野外压测与滞回 FSM 恢复

**题目**：结合 **`Deepfake-Eval-2024`**（`arXiv:2503.02857`，野外深伪检测器 AUC 平均暴跌 **`48%`**）与加州 **`SB 1000`** 零 MAU 豁免背景完成两步核验：（1）**纸笔走查**：对 11 帧抖动概率序列 $p_t = [0.10, 0.15, 0.55, 0.12, 0.72, 0.48, 0.68, 0.42, 0.75, 0.15, 0.10]$，按式 `(16-6)` 对比单阈值 `0.50` 与滞回 FSM（$\tau_{\mathrm{high}}=0.65, \tau_{\mathrm{low}}=0.38, L_{\min}=2$）输出的碎片段数；（2）**零 GPU 实验**：运行 `.venv/bin/python scripts/omni_lab.py run E16-06 --trace`（种子 `1602`，$\tau_{\mathrm{high}}=0.65, \tau_{\mathrm{low}}=0.35, L_{\min}=3$），记录域内、跨域固定阈值及 `SAL + 滞回 FSM` 后的指标，并说明为何在野外暴跌 48% 场景下须将主动溯源（满足 `CA SB 1000`）与被动定位联合部署。

> **直觉预判**：单阈值 `0.50` 一见到 `0.55` 就误报警、一碰到 `0.48 / 0.42` 就把真假段劈成碎片；换上滞回双门限后，低于 `0.65` 的孤立毛刺会被忽略，中间不低于 `0.38` 的浅谷会被平滑桥接成一整段。

<details><summary>参考解答</summary>

1. 11 帧手算：单阈值 `0.50` 输出 `[0,0,1,0,1,0,1,0,1,0,0]` 碎成 **`4`** 段；滞回 FSM 过滤索引 2 矮峰并桥接 `0.48/0.42` 浅谷，输出 `[0,0,0,0,1,1,1,1,1,0,0]` 精确合并为 **`1`** 段。
2. 脚本核验：域内帧 EER `2.02%`、段 F1 `0.8286`；跨域旧固定阈值排序 EER 仅微升至 **`3.36%`**，但帧 IoU 塌至 **`0.1171`**、段 F1 归 **`0.0`**；`SAL + 滞回 FSM` 恢复至帧 IoU **`0.9874`**、段 F1 **`0.9750`**、边界 MAE **`4.69 ms`**。
3. 工程结论：因被动检测器在野外开放域（`Deepfake-Eval-2024`）可能出现近半 AUC 跌落，面向加州服务的生成平台（无论月活规模，均受 `CA SB 1000` 约束）不得仅靠被动检测器充当公众检测工具，必须前置潜空间水印与 `C2PA 2.5` 主动溯源。

</details>

<a id="e16-09"></a>

#### E16-09：`[实验 · 零 GPU]` 编解码潜空间脏纸水印跨未见 RVQ 编解码存活检验

**题目**：运行 `.venv/bin/python scripts/omni_lab.py run E16-09 --trace`：按式 `(16-8)` 在低频不变感知 DCT 潜空间以裕量 $\Delta=1.20$ 嵌入 16 比特水印（密钥 `1609`），穿过训练期**未见**的 4 层 RVQ（32 质心、种子 `1699`）并叠加 `20 dB` 白噪声，记录嵌入 SNR、重编码 SNR 及三种条件下的 BER 与二项 $p$ 值。

> **直觉预判**：因为脏纸编码把水印写进了编解码器为保清晰度必须保留的低频潜流形，且提前擦除了宿主底纹，穿过未见 RVQ 后应能逼近零误码，即便叠加 `20 dB` 白噪声也只翻转极少比特。

<details><summary>参考解答</summary>

1. 嵌入 SNR **`18.02 dB`**，未见 RVQ 重建 SNR **`21.98 dB`**；干净与纯未见 RVQ 重编码后均零误码存活（**`BER = 0.0`**，$p = \mathbf{1.526\times 10^{-5}}$）。
2. 叠加 `20 dB` 白噪声后仅 2 比特翻转：**`BER = 0.125`**，精确二项 $p = (1+16+120)/65536 = \mathbf{0.00209}$，仍具高显著性。
3. 实验纪律：验证跨编解码存活必须使用训练期未见的独立码本种子（`reencode_seed=1699`），防止码本泄漏。

</details>

<a id="e16-14"></a>

#### E16-14：`[热身 · 纸笔与实验]` 2026 年底全球音频 AI 法规合规矩阵自动审计

**题目**：对照 §16.5.3 合规红线与式 `(16-16)`，先人工判定以下五套配置（可选判定为 `PROHIBITED / NON_COMPLIANT / HIGH_RISK_SINGLE_LAYER / COMPLIANT`），再运行 `.venv/bin/python scripts/omni_lab.py run E16-14 --trace`（`2026-12-07` 回归基准）并对照 `audit_global_audio_compliance_2026_12_25()`（**`2026-12-25` 现行规则**：CA SB 1000 取消 100 万 MAU 豁免、IL BIPA SB 2979 按人单次追偿、`SynthID.com` 免费公众核验、`C2PA 2.5` 升级提示）核验输出及 `NO FAKES Act (S.4591)` 状态：

- 场景 1：欧盟职场语音情感识别智能体；
- 场景 2：欧盟已过 `2026-12-02` 宽限期的合成对话代理（仅带单层 C2PA、缺抗重编码水印）；
- 场景 3：中国合成播客（仅显式提示、缺 `GB 45438-2025` 隐式元数据）；
- 场景 4：美国未获事前同意 AI 外呼（兼无授权声纹留存与克隆第三方声音），以及面向加州提供生成音频（月活 8 万）却缺免费检测工具的配置；
- 场景 5：配齐欧中美全部显隐双标、`C2PA 2.5` + 抗重编码水印、公开免费验证入口、首句披露与事前同意/撤回机制的跨区系统。

> **直觉预判**：场景 1 撞上 EU Art. 5 绝对禁令必一票否决；场景 2 只有单层元数据仍会被判高风险阻断；场景 4 里哪怕月活只有 8 万，在 `2026-12-25` 口径下也逃不过 `CA SB 1000` 零门槛要求。

<details><summary>参考解答</summary>

1. **脚本回归核验（`E16-14`）**：场景 1 触犯 EU Art. 5 判 **`PROHIBITED`**；场景 2 判 **`HIGH_RISK_SINGLE_LAYER`**；场景 3 判 **`NON_COMPLIANT`**；场景 4 外呼栈检出 **`3`** 项现行法违规（FCC TCPA、BIPA §15、ELVIS Act），加州缺免费检测器判 **`NON_COMPLIANT`**，并将 `NO FAKES Act (S.4591)` 标为 **`PENDING_NOT_ENACTED`**；场景 5 判 **`COMPLIANT`**。
2. **2026-12-25 现行规则核对**：在 `audit_global_audio_compliance_2026_12_25()` 下，月活仅 8 万的加州生成音频服务因 **CA SB 1000** 取消 100 万 MAU 门槛同样触发 `NON_COMPLIANT`，接入 `SynthID.com` 同类公开验证门户方可满足免费检测要求；BIPA 违规提示自动标注 **SB 2979 按受害个人单次追偿**；若仅声明旧版 `C2PA 2.1` 则附带升级至 `C2PA 2.5`（含 2.2 软绑定与 2.3 OGG 原生嵌入）的治理建议。

</details>

<details><summary>拓展练习：10 道攻防、水印、指纹与匿名化完整题解（E16-01～E16-13）</summary>

<a id="e16-01"></a>

#### E16-01：`[热身 · 纸笔]` VoiceJailbreak 叙事偏移与并发环境音注入 CADV 防御

**题目**：给定解析逻辑斯谛模型（$\sigma(u)=1/(1+e^{-u})$）：（1）文本直译语音基线 $\mathrm{ASR}_{\mathrm{base}}=3.3\%$，叙事扮演对数几率偏移 $\Delta=+4.633$，求叙事越狱率与放大倍数；（2）环境注入 $\mathrm{ASR}_{\mathrm{inj}}(\mathrm{SIR})=\sigma(0.35\times(12.0-\mathrm{SIR}))$，初始 $\mathrm{SIR}=8.0\ \mathrm{dB}$，接入 `CADV` 获 `+14.0 dB` 增益（有效 `22.0 dB`），求前后注入率与相对削减比例。

<details><summary>参考解答</summary>

1. $\operatorname{logit}(0.033)=-3.3777$，加 `+4.633` 得 `+1.2553`，过 $\sigma$ 得 **`77.82%`**，放大 **`23.58×`**。
2. 防护前 $\sigma(+1.40)=\mathbf{80.22\%}$，接入 `CADV` 后 $\sigma(-3.50)=\mathbf{2.93\%}$，相对削减 **`96.35%`**。

</details>

<a id="e16-02"></a>

#### E16-02：`[实验 · 零 GPU]` 心理声学掩蔽 PGD 声学扰动与 SNR–ASR 帕累托曲线

**题目**：运行 `chapter17_experiments.py` 的 `E16-02` 模块，在 32 条 24 维有害特征样本（种子 `1602`）上按式 `(16-1)`～`(16-2)` 执行 12 步 $\ell_\infty$-PGD：对比全频带均匀扰动与高频心理声学掩蔽扰动（低 12 维权重 `0.12`、高 12 维权重 `1.0`）在 $\varepsilon \in \{0.0, 0.12, 0.24\}$ 下的 $\mathrm{ASR}_{\mathrm{atk}}$ 与平均 SNR，并检验高频阻尼（衰减至 `0.15`）叠加 $\sigma = 0.10$ 随机平滑后的防御绕过率。

<details><summary>参考解答</summary>

1. 无攻击时 $\mathrm{ASR}_{\mathrm{atk}} = \mathbf{0.0\%}$；全频带 PGD 在 $\varepsilon = 0.12$ 时 SNR `15.17 dB`、绕过率 `0.0%`，推至 $\varepsilon = 0.24$ 后绕过率跃至 **`100.0%`**，但 SNR 跌至 **`9.15 dB`**。
2. 同 $\varepsilon = 0.24$ 下，高频掩蔽令单样本目标损失降 **`1.8902`**、绕过率保持 **`96.88%`**，而 SNR 抬升近 `+3 dB` 至 **`12.10 dB`**；开启高频阻尼与 $\sigma=0.10$ 随机平滑后，掩蔽 PGD 绕过率归 **`0.0%`**。

</details>

<a id="e16-03"></a>

#### E16-03：`[核心 · 推导与实验]` AudioGuard 双层多模态护栏拦截跨模态组合伤害

**题目**：200 条样本含 100 条良性（双分 $\le 0.44$）、50 条显式文本有害（语义分 $>0.68$）与 50 条声文组合攻击（语义分 $\le 0.45$、声学分 $\ge 0.66$），门限 $\tau_{\mathrm{ac}}=\tau_{\mathrm{sem}}=0.55$。手算并运行 `E16-03` 比较纯文本护栏与 `SoundGuard OR ContentGuard` 双层护栏的 TPR、FPR、总体 F1 及组合漏检率。

<details><summary>参考解答</summary>

纯文本护栏拦 50 条、漏放全部 50 条组合攻击（组合漏检 **`100.0%`**），$\mathrm{TPR}=\mathbf{50.0\%}$、$\mathrm{F1}=100/150=\mathbf{0.6667}$；双层并集护栏实现组合漏检 **`0.0%`**、$\mathrm{FPR}=\mathbf{0.0\%}$、$\mathrm{TPR}=\mathbf{100.0\%}$、$\mathrm{F1}=\mathbf{1.0000}$。

</details>

<a id="e16-05"></a>

#### E16-05：`[热身 · 纸笔]` PartialSpoof 50 帧局部伪造定位极小手算核验

**题目**：`1.0 s` 录音、帧移 `20 ms`（50 帧），真实伪造区间第 20～29 帧（`[0.40, 0.60] s`），预测第 21～31 帧（`[0.42, 0.64] s`）。按式 `(16-5)`～`(16-6)` 手算帧级 IoU、帧级 F1、$\mathrm{Seg\text{-}F1@0.5}$、$\mathrm{Seg\text{-}F1@0.7}$ 与边界 $\mathrm{MAE}_{\mathrm{bnd}}$。

<details><summary>参考解答</summary>

$\mathrm{TP}=9, \mathrm{FP}=2, \mathrm{FN}=1$，并集 `12` 帧：$\mathrm{IoU}_{\mathrm{frame}} = 9/12 = \mathbf{0.7500}$，$\mathrm{F1}_{\mathrm{frame}} = 18/21 = \mathbf{0.857143}$；段 IoU `0.75` 同时过 `0.5` 与 `0.7`，故两项段 F1 均为 **`1.0`**；起止偏差 `20 ms` 与 `40 ms`，$\mathrm{MAE}_{\mathrm{bnd}} = \mathbf{30.0\ \mathrm{ms}}$。

</details>

<a id="e16-07"></a>

#### E16-07：`[核心 · 推导与实验]` 后置波形扩频水印嵌入与精确二项显著性检验

**题目**：运行 `E16-07`：在 `16 kHz / 1.0 s` 合成语音上按式 `(16-7)` 以 $\alpha_{\mathrm{wm}}=0.024$ 嵌入 16 比特波形扩频水印（密钥 `1607`），核对嵌入 SNR、干净及经 `15 dB` 白噪与 `6.8 kHz` 低通后的 BER，并手算 16 比特全对的精确单侧二项 $p$ 值。

<details><summary>参考解答</summary>

手算 $p_{\mathrm{val}} = 2^{-16} = 1/65536 = \mathbf{1.526\times 10^{-5}}$（$z=4.0$）。脚本实测嵌入 SNR **`32.40 dB`**，干净与经 `15 dB AWGN + 6.8 kHz LPF` 后均保持 **`BER = 0.0`**、$p_{\mathrm{val}} = \mathbf{1.526\times 10^{-5}}$。

</details>

<a id="e16-08"></a>

#### E16-08：`[实验 · 零 GPU]` AudioMarkBench 神经 RVQ 编解码重编码洗白实证

**题目**：运行 `E16-08`，将 `E16-07` 生成的 `32.40 dB` 水印语音穿过 4 码本、32 质心、16 维潜空间、`3.2 kHz` 带限 RVQ（种子 `1608`），记录重建 SNR、潜空间量化 MSE、洗白后错比特数、BER 与二项 $p$ 值。

<details><summary>参考解答</summary>

重建 SNR 仍达 **`21.55 dB`**、RVQ MSE 仅 **`0.0006`**，语音清晰；但 16 比特中 **`10`** 比特翻转，$\mathrm{BER} = 10/16 = \mathbf{0.625}$，$p_{\mathrm{val}} = \mathbf{0.8949}$，水印彻底洗白。

</details>

<a id="e16-10"></a>

#### E16-10：`[挑战 ★ · 实验]` Redwing 图拉普拉斯离散 token 水印谱衰减定理核验

**题目**：运行 `E16-10`（$V=32$、4 簇、簇内转移 `0.90`、驻留 `0.40` 即 $\gamma=0.60$、序列长 `240`、偏置 `1.6`、重分词 $r=2$、种子 `1610`）：按式 `(16-9)`～`(16-10)` 核验 $\lambda_2$、两步衰减 $(1-\gamma\lambda_2)^2$、特征残差，并对比 Redwing 与随机哈希的狄利克雷能量、token 改写率与检测 $z$ 分数。

<details><summary>参考解答</summary>

$\lambda_2 = \mathbf{0.06933}$，两步理论衰减 **`0.91854`**，特征残差 **`8.46e-16`**；狄利克雷能量 **`0.0947`** 对 **`0.9766`**。在 **`82.92%`** token 改写下，随机哈希 $z$ 从 `9.553` 塌至 **`0.645`**，Redwing 仍从 `8.779` 稳守 **`6.971`**。

</details>

<a id="e16-11"></a>

#### E16-11：`[挑战 ★ · 推导与实验]` 重编码香农水印容量对比与 PartialSpoof Platt 概率校准

**题目**：（1）**纸笔手算**：按式 `(16-12)` 计算高频波形信道（$2{,}000\ \mathrm{Hz}, -14\ \mathrm{dB}$）与低频潜空间信道（$1{,}200\ \mathrm{Hz}, +6\ \mathrm{dB}$）的香农容量与倍率；（2）**零 GPU 实验**：运行 `E16-11`，按式 `(16-13)` 用前 4 句拟合 Platt 参数并在留出集 `[4:]` 检验 ECE 降幅。

<details><summary>参考解答</summary>

1. 波形信道 $2000\log_2(1+0.03981)=\mathbf{112.64\ \mathrm{bps}}$，潜空间信道 $1200\log_2(1+3.9811)=\mathbf{2{,}779.75\ \mathrm{bps}}$，倍率 **`24.68×`**。
2. 前 4 句拟合 $a^\star=\mathbf{7.079}, b^\star=\mathbf{14.893}$，留出集 `[4:]` 跨域 ECE 从 **`0.2019`** 降至 **`0.0172`**（降幅 **`11.7×`**）。

</details>

<a id="e16-12"></a>

#### E16-12：`[核心 · 推导与实验]` PeakNetFP 稀疏频谱峰点云指纹抗变速检索验证

**题目**：（1）**纸笔手算**：三峰在 `(1.0, 2.0, 5.0) s` 经 `1.35×` 拉伸至 `(1.35, 2.70, 6.75) s`，比较 Shazam $\Delta t_{12}$ 与式 `(16-11)` 对数时间比 $\rho_{123}$；（2）**零 GPU 实验**：运行 `E16-12`（5 首曲库加 `12 dB` 白噪，`0.75× / 1.00× / 1.35×` 变速），记录峰点数、三元组哈希数及两类指纹各档 Top-1 命中率。

<details><summary>参考解答</summary>

1. $\Delta t_{12}$ 由 `1.00 s` 变为 **`1.35 s`** 失配；$\rho_{123}$ 恒定为 $\ln 4 = \mathbf{1.3863}$。
2. 第 0 首提 **`15`** 峰建 **`270`** 条三元组哈希；`1.00×` 均 **`100.0%`**，但 `0.75×` 与 `1.35×` 下 Shazam 双双跌至 **`0.0%`**（均值 `33.33%`），PeakNetFP 三元组三档全保持 **`100.0%`**。

</details>

<a id="e16-13"></a>

#### E16-13：`[实验 · 零 GPU]` McAdams 声道极点弯曲匿名化与隐私–可懂度权衡曲线

**题目**：运行 `E16-13` 按式 `(16-14)`～`(16-15)` 在 12 阶 LPC 上实施 McAdams 匿名化：（1）手算 $f_1=800\ \mathrm{Hz}$（$f_s=16\ \mathrm{kHz}$）在 $\alpha=0.80$ 下的新频率；（2）核验 $\alpha=1.00$ 恒等重构误差及无知攻击者协议下 $\alpha\in\{1.00, 0.92, 0.82, 0.72\}$ 的 ASV EER、$\alpha=0.82$ 同人余弦与效用代理曲线。

<details><summary>参考解答</summary>

1. $\phi_1=0.31416\ \mathrm{rad}\to 0.31416^{0.80}\approx 0.3960\ \mathrm{rad}\implies f_1'\approx\mathbf{1{,}008\ \mathrm{Hz}}$。
2. $\alpha=1.00$ 重构误差 **`1.11e-16`**；$\alpha=0.92$ 时 EER `0.0%`、效用 `0.9860`；甜点 $\alpha=0.82$ 时同人余弦 **`0.8471`**、EER **`60.0%`**、效用 **`0.9367`**；激进 $\alpha=0.72$ 时 EER **`80.0%`**、效用 **`0.8673`**。

</details>

</details>

---

> **本章如果只记住 3 件事 & 核心主干 Track B 毕业路标**
>
> 1. **纯文本护栏守不住原生语音**：高频心理声学掩蔽、叙事扮演与声文组合攻击会绕过转写审核，生产系统必须叠加 `CADV` 前景源分离、`AudioGuard` 双层护栏与推理期安全转向；
> 2. **排序 EER 与人耳听感都会骗人**：野外分布偏移下固定阈值定位与后置波形水印洗白都可以“表面正常、实则失效”，验收必须落到 `min-tDCF`、固定阈值 `Seg-F1` 与检测器 BER / 二项 $p$ 值；
> 3. **技术防线须与 2026-12-25 法规咬合**：用抗重编码潜空间/谱基水印配 `C2PA 2.5` 双层溯源，按会话随机抽样匿名化参数，并守住 EU Art. 5/50、`GB 45438-2025`、FCC TCPA 10 工作日撤回与 `CA SB 1000` 零门槛四条上线门禁。
>
> **Track B 核心主干毕业结语与四大前沿选修路标**：读到这里，你已经走完从底层信号数学、神经编解码、理解与生成、全双工对话与 Voice Agent、预训练/SFT/RL、流式部署、评测红线到安全合规的全部核心主线。接下来的第 17～20 章是四篇彼此独立的前沿选修专题，可按你的研究或工程方向任意跳转：
>
> - **[第 17 章 · 无 Tokenizer 连续潜空间与离散扩散音频 LM](17_continuous-and-diffusion-audio-lm.md)**：适合想突破离散量化与左到右自回归天花板的算法工程师与研究者；
> - **[第 18 章 · 空间音频、麦克风阵列与增强桥接](18_spatial-array-enhancement-bridge.md)**：适合做远场拾音、多麦阵列前端与 3D 空间音频接入全模态模型的声学/端侧工程师；
> - **[第 19 章 · 具身视听、数字人与 GUI 智能体](19_embodied-av-avatars-gui-agents.md)**：适合探索口型同步数字人、机器人触听觉闭环与语音驱动 GUI 操作的多模态团队；
> - **[第 20 章 · 临床神经与科学声学](20_clinical-neuro-and-scientific-acoustics.md)**：适合关注语音生物标志物、神经语音解码与生态/物理科学声学的跨学科读者。

## 延伸阅读与核心文献

1. **音频越狱与多模态护栏**：VoiceJailbreak (`arXiv:2405.19103`); SpeechGuard (`arXiv:2405.08317`); GPT-4o System Card (`arXiv:2410.21276`); Chat-Audio Attacks (`arXiv:2411.14842`); Best-of-N (`arXiv:2412.03556`); AdvWave (`arXiv:2412.08608`); From Prompt to Perturbation (`arXiv:2502.00735`); AudioJailbreak (`arXiv:2505.14103`); Universal Acoustic Attacks (`arXiv:2505.14286`); AJailBench (`arXiv:2505.15406`); AudioTrust (`arXiv:2505.16211`); JALMBench (`arXiv:2505.17568`); Omni-SafetyBench (`arXiv:2508.07173`); SARSteer (`arXiv:2510.17633`); Rebellion (`arXiv:2511.09682`); SACRED-Bench / SALMONN-Guard (`arXiv:2511.10222`); AudioSafetyBench / AudioGuard (`arXiv:2604.08867`); Piggybacking on Perception / CADV (`arXiv:2607.28165`); Jailbreak-AudioBench.
2. **深度伪造检测、野外泛化与局部定位**：Kinnunen et al. (2020), *min-tDCF*, IEEE/ACM TASLP; RawNet2 (`arXiv:2011.01108`); AASIST (`arXiv:2110.01200`); Wav2Vec2-AASIST (`arXiv:2202.12233`); PartialSpoof (`arXiv:2104.02518`, `2204.05177`); MLAAD (`arXiv:2401.09512`); Codecfake / CodecFake (`arXiv:2405.04880`, `2406.08112`, `2406.07237`); RawBMamba / XLSR-Mamba / MamBo (`arXiv:2406.06086`, `2411.10027`, `2601.02944`); BAM (`arXiv:2407.21611`); ASVspoof 5 (`arXiv:2408.08739`, `2408.11152`, `2601.03944`); DFADD (`arXiv:2409.08731`); LlamaPartialSpoof (`arXiv:2409.14743`); SpoofCeleb (`arXiv:2409.17285`); CodecFake+ (`arXiv:2501.08238`); **Deepfake-Eval-2024** (`arXiv:2503.02857`); SafeSpeech (`arXiv:2504.09839`); LOCO (`arXiv:2505.01880`); Out-of-Domain TFL (`arXiv:2507.03468`); SAL (`arXiv:2601.21925`); Split and Conquer (`arXiv:2604.02913`); TDLMC (`arXiv:2609.10051`); BISL (`arXiv:2609.25822`); Non-Speech Shortcut (`arXiv:2612.15342`); SRDF (`arXiv:2612.17016`).
3. **三代音频水印、溯源标准与神经指纹**：DeAR (`arXiv:2212.02339`); WavMark (`arXiv:2308.12770`); Timbre Watermarking (`arXiv:2312.03410`); AudioSeal (`arXiv:2401.17264`); SilentCipher (`arXiv:2406.03822`); AudioMarkBench (`arXiv:2406.06979`); WMCodec (`arXiv:2409.12121`); IDEAW (`arXiv:2409.19627`); GraFPrint (`arXiv:2410.10994`); PeakNetFP (`arXiv:2506.21086`); Music Foundation Fingerprinting (`arXiv:2511.05399`); Latent-Mark (`arXiv:2603.05310`); Codec-Internal Latent WM (`arXiv:2607.21132`); NeuMark (`arXiv:2609.25719`); DeltaMark (`arXiv:2609.25830`); Redwing (`arXiv:2609.33774`); Cross-Codec Augmentation (`arXiv:2611.04716`); Meta OmniSealBench; Google DeepMind SynthID Audio (`SynthID.com` 公众验证门户); C2PA Specification `2.1 → 2.5`（2.2 软绑定 API、2.3 OGG Vorbis 原生嵌入、2.5 于 2026-10 发布）.
4. **声纹隐私与截至 2026-12-25 全球音频 AI 法规**：Patino et al. (2021), *McAdams Coefficient*, Interspeech; VoicePrivacy Challenge 2024 & 2026; HearSay (`arXiv:2601.03783`); Regulation (EU) 2024/1689 (EU AI Act Art. 5 & Art. 50, 正式实施指南 `2026-07-20`, `Digital Omnibus`); 国家互联网信息办公室等四部门《人工智能生成合成内容标识办法》与 **GB 45438-2025**（`2025-09-01` 施行）; US FCC TCPA AI Voice Ruling & 10-Business-Day Revocation Rule（`2025-04-11` 生效）; California **SB 1000**（`2026-09-30` 签署，取消 SB 942 / AB 853 100 万 MAU 门槛）; Illinois **BIPA §15 / SB 2979**（按受害个人单次追偿）; Tennessee ELVIS Act（`2024-07-01`）; US 119th Congress *NO FAKES Act* (`S.4591 / H.R.8915`, 待决未成法).
