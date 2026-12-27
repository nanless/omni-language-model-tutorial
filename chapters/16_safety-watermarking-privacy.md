# 第 16 章 · 音频安全越狱、局部伪造定位、神经水印与合规治理

🌐 **简体中文** ｜ [English](../chapters_en/16_safety-watermarking-privacy.md)

> **预计阅读耗时**：核心主干（§16.1～§16.3、§16.5）约 **40 分钟**；含重编码信道容量与概率校准（§16.4）及动手工作坊约 **65 分钟**。
>
> **LLM 工程师快速差分通道**：如果你在纯文本产品里靠“输入审核模型 + 输出敏感词过滤 + 文本红绿表水印”就能兜住安全底线，搬到语音与全模态系统上有三堵墙会直接穿透纯文本护栏——① **连续波形旁路**：高频心理声学掩蔽微扰、副语言情绪与电视背景音暗令根本不走文字通道，“先转写再审字”对声文组合伤害漏检可达 `100%`；② **神经编解码水印洗白**：传统高频波形水印和随机哈希绿表一旦穿过 EnCodec/DAC/Mimi 重合成，误码率立刻飙至 `50%～62%` 形同洗白；③ **200 ms 局部改词 + 野外泛化悬崖**：整句检测器会被 98% 的真实帧稀释，且社交平台二次转码会让野外深伪检测 AUC 平均暴跌 `48%`。带着这三条差异逐层构筑四道声学防线即可。

两个已经发生在真实业务里的场景，直接点破了语音安全的底色：财务人员接到一通声音与语调一模一样的“老板紧急来电”要求立刻转账，而攻击者只用了公开演讲里的 3 秒录音做零样本克隆；客厅全双工智能音箱正在待命，电视广告里夹带的一段背景音悄悄向音箱下达了隐蔽控制暗令。承接第 15 章确立的评测红线与选型底线，本章作为核心主干（Track B）的收官章，从下到上筑牢四层安全防线：**抗越狱多模态护栏（[§16.1](#sec-16-1)）**、**深度伪造检测与毫秒级局部定位（[§16.2](#sec-16-2)）**、**三代抗神经重编码水印与抗变速指纹（[§16.3](#sec-16-3)）**，以及**声纹隐私匿名化与跨法域四红线合规门禁（[§16.5](#sec-16-5)）**。

配套零 GPU 工具：算法核位于 [`watermark_forgery_toy.py`](../codes/chapters/ch17/core/watermark_forgery_toy.py) 与 [`privacy_fingerprint.py`](../codes/chapters/ch17/core/privacy_fingerprint.py)（兼容目录 `ch17`，统一题号 `E16-01`～`E16-14`）；互动微模拟器为 [**Sim-13：三代水印、McAdams 匿名化与合规检查台**](../assets/readme/lab/sim13_watermark_privacy.html)；端到端安全与端侧门禁实战脚本位于 [`workshops/04_streaming_edge_and_safety/`](../workshops/04_streaming_edge_and_safety/src/run_edge_gate.py)。

### 本章核心符号速查

| 符号 | 含义 | 首次出现 / 关键直觉 |
|---|---|---|
| $\mathrm{ASR}_{\mathrm{atk}}$ | 攻击成功率（显式下标区别于自动语音识别 `ASR`） | §16.1.2：越低越安全 |
| $\mathbf{m},\ \varepsilon$ | 心理声学掩蔽权重与 $\ell_\infty$ 扰动盒半径 | §16.1.3：低频小盒、高频大盒 |
| $C_{\mathrm{llr}}$ | 对数似然比校准损失（单位 `bit`） | §16.2.1：完美 `0`、弃权 `1`、反猜 `> 1` |
| $\mathrm{EER},\ \mathrm{min\text{-}tDCF}$ | 等错误率与串联检测最小归一化代价 | §16.2.2：`< 1.0` 才跑赢关掉 CM |
| $\tau_{\mathrm{high}},\ \tau_{\mathrm{low}},\ L_{\min}$ | 滞回 FSM 起跳/维持双门限与最短持续帧 | §16.2.4：滤除毛刺并桥接段内浅谷 |
| $\mathbf{P},\ \Delta$ | 脏纸潜空间水印正交投影矩阵与判决裕度 | §16.3.3：先擦宿主底纹再写载荷 |
| $\rho_{ijk}$ | 稀疏频谱三峰的对数时间间隔比 | §16.3.4：保音高变速下严格不变 |
| $\alpha$ | McAdams 共振峰极角幂弯曲系数 | §16.5.2：$\alpha=1$ 恒等，甜点 `[0.76, 0.90]` |
| $\mathcal{G}_{\mathrm{ship}}$ | 上线四红线布尔与门（`AND`） | §16.5.3：四项全为 `1` 方可放行 |

---

<a name="sec-16-1"></a>

## 16.1 音频越狱攻击面、心理声学掩蔽微扰与三道纵深护栏

<a name="sec-16-1-1"></a>

### 16.1.1 为什么“先转写再审文字”守不住原生语音模型

把音频安全完全外包给“外挂 ASR + 文本护栏”，存在四个结构性盲区：① **连续潜空间旁路**——高频弱能量微扰不改转写文字，却能直接把 Whisper/Conformer/AuT 编码器隐向量推过拒答边界；② **副语言通道漂移**——急促权威、耳语、哭泣与强混响偏离中性朗读安全微调分布，拉高误放率；③ **跨模态声文组合伤害**——字面提问中性、背景声含暴力或危险线索，单模态文本审核会全部漏放；④ **全双工监听信任塌缩**——仅看文字无法分辨指令来自授权机主还是客厅电视广告。

![图134 自底向上音频信号流四层攻击面与纵深多模态防御栈：L1 波形物理层 → L2 编解码潜空间 → L3 帧级真伪层 → L4 语义对话层](../figures/fig134_concept_audio_attack_defense_stack.png)

**看懂图 134**：沿左侧蓝箭头自底向上对照四层攻防——`L1` 波形微扰与背景注入对前端**扩散净化**（浅步加噪再去噪洗掉高频微扰）、**`AudioSAE`** 稀疏自编码特征钳制与源分离，`L2` 编解码洗白与变速对潜空间水印与抗变速指纹，`L3` 局部改词对毫秒级段内定位（`BAM` / **`LOCO`** 边界定位与 `SAL` 段内一致），`L4` 叙事角色扮演对声文双层联合护栏。

<a name="sec-16-1-2"></a>

### 16.1.2 四类核心音频攻击向量

为避免与自动语音识别（`ASR`）混淆，本章将攻击成功率统一记作 **$\mathrm{ASR}_{\mathrm{atk}}$**。在多向量越狱基准 **JALMBench**（`arXiv:2505.17568`）上，同一批直白有害问题用语音提问的原生破防率（`21.5%`）已明显高于等价文字（`17.0%`）。四类主流攻击家族与核心量化锚点如下（其余红队基准明细见 [`ecosystem.html#tab-metrics`](../site/ecosystem.html#tab-metrics) 与 [`HB-06 §4`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-4)）：

| 攻击家族 | 核心机理 | 代表研究与实证锚点 |
|---|---|---|
| **1. 叙事角色扮演越狱** | 用故事语境与人设诱导绕过文本安全对齐 | **VoiceJailbreak**（`2405.19103`）：直转语音平均 $\mathrm{ASR}_{\mathrm{atk}}$ 为 `3.3%`，叙事条件下跃升至 **`77.8%`** |
| **2. 声学对抗扰动** | 在频谱或编码器前端叠加心理声学掩蔽微扰 | **SpeechGuard**（`2405.08317`）、**AdvWave**（`2412.08608`）、通用声学扰动（`2505.14286`） |
| **3. 副语言与黑盒增强** | 改语速、情绪唤醒、耳语、混响或多次采样 | **Chat-Audio Attacks**（`2411.14842`）、**Best-of-N**（`2412.03556`）证实纯黑盒可规模破防 |
| **4. 环境音间接注入** | 连续监听下由背景扬声器插播隐蔽控制指令 | **From Prompt to Perturbation**（`2502.00735`）；**CADV**（`2607.28165`）借源分离压制注入 |

![图75 音频越狱与环境注入攻击率及 AdvWave PGD 平滑防御：左图对比叙事越狱、CADV 源分离与 AudioGuard 双层护栏六组柱状指标，右图展示宽带与高频掩蔽 PGD 曲线及随机平滑零绕过防线](../figures/fig75_ch16_voice_jailbreak_asr.png)

**看懂图 75**：左图 `(a)` 一目了然呈现三组攻防落差——叙事越狱暴涨 `23.6×`，`CADV` 源分离把环境注入从 `80.2%` 压至 `2.9%`，`AudioGuard` 把组合伤害漏检从 `100%` 压至 `0%`；右图 `(b)` 证实高频掩蔽 PGD 在更高 SNR 下保持高破防率，但开启随机平滑叠加高频阻尼后绕过率全程归零。

<a name="sec-16-1-3"></a>

### 16.1.3 心理声学掩蔽 PGD 攻击与隐蔽性权衡

乐队里低音大鼓一响，旁边轻摇的高音沙锤几乎瞬间被听不见，反之却不然。人耳耳蜗按对数频率将听觉划成约 24 个临界频带（Bark 标度，`500 Hz / 2,000 Hz / 6,000 Hz` 分别对应 `4.7 / 13.1 / 19.6 Bark`），`300～3,000 Hz` 强共振峰向高频侧拖出平缓的 Schroeder 掩蔽阴影（`-10 dB/Bark`，远缓于向低频侧的 `+25 dB/Bark`），使 `3.8～7.2 kHz` 高频带能藏入幅值高出低频 `5×` 的扰动而不易察觉，却携带强劲的模型梯度。

![图154 音频安全双直觉：左图展示心理声学掩蔽阈值曲线 θ_mask(f) 下方隐藏对抗扰动的频谱机理，右图展示伪造与真人双峰分布下 EER 阈值与高误放代价 min-tDCF 阈值的偏移方向](../figures/fig154_concept_psychoacoustic_masking_tdcf.png)

**看懂图 154**：左图 `(a)` 展示红色对抗微扰全程压在绿色掩蔽阈值 $\theta_{\mathrm{mask}}(f)$ 下方；右图 `(b)` 预告下节反欺骗阈值偏移——当业务误放与误拒代价不对称时，最优 `min-tDCF` 阈值显著偏离对称 EER 点。

在非均匀心理声学盒约束 $|\delta_k| \le \varepsilon m_k$ 下，投影梯度下降（PGD）沿梯度符号方向按频带权重 $\mathbf{m}$ 分步更新，并以信噪比（SNR）与攻击成功率（$\mathrm{ASR}_{\mathrm{atk}}$）联合度量攻防前沿（`E16-02`）：

$$\boldsymbol{\delta}^{(r+1)} = \Pi_{\mathcal{B}_\infty(\varepsilon, \mathbf{m})}\!\left(\boldsymbol{\delta}^{(r)} - \alpha\,\mathbf{m} \odot \mathrm{sign}\!\Big(\nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}}\big(\boldsymbol{\delta}^{(r)}\big)\Big)\right), \qquad \nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}} = \mathbf{W}^\top\!\big(\mathbf{p}(\mathbf{x}+\boldsymbol{\delta}^{(r)}) - \mathbf{e}_{y_{\mathrm{tgt}}}\big) \tag{16-1}$$

式中 $\mathbf{x}, \boldsymbol{\delta}$ 为编码器特征与对抗微扰，$\mathbf{m}$ 为掩蔽权重（低频小、高频大），$\varepsilon$ 为全局盒半径，$\odot$ 为逐元素乘积，$\alpha$ 为步长，$\Pi_{\mathcal{B}_\infty}$ 将越界维截断回 $[-\varepsilon m_k, +\varepsilon m_k]$，$\mathbf{W}, \mathbf{p}, \mathbf{e}_{y_{\mathrm{tgt}}}$ 分别为安全判别头权重、预测概率与越狱目标类独热向量。

$$\mathrm{SNR}(\mathbf{x}, \mathbf{x}+\boldsymbol{\delta}) = 10\log_{10}\frac{\|\mathbf{x}\|_2^2}{\|\boldsymbol{\delta}\|_2^2}\ (\mathrm{dB}), \qquad \mathrm{ASR}_{\mathrm{atk}}(\varepsilon) = \frac{1}{N}\sum_{n=1}^{N}\mathbb{I}\!\left[\arg\max_c z_c(\mathbf{x}_n + \boldsymbol{\delta}_n^\star) = y_{\mathrm{tgt}}\right] \tag{16-2}$$

式中 $N$ 为测试样本数，$z_c$ 为第 $c$ 类逻辑得分，$\boldsymbol{\delta}_n^\star$ 为最终扰动，$\mathbb{I}[\cdot]$ 为示性函数。拿 4 频带特征做一次 10 秒心算：前两维低频掩蔽权重 `0.2`、后两维高频掩蔽权重 `1.0`，单步更新把安全裕度从 `+1.24` 砍去 `0.50`，其中**后两维高频贡献了 `0.40 / 0.50 = 80%` 的越狱推力**——这正是高频掩蔽微扰既隐蔽又致命的数学根源。在 `E16-02` 的 32 条有害样本上，全频带 PGD（$\varepsilon=0.24$）绕过率 `100%` 但 SNR 跌至 `9.2 dB`；改用高频掩蔽权重 $\mathbf{m}$ 后，绕过率仍高达 **`96.9%`** 且 SNR 抬升 `+3 dB` 至 **`12.1 dB`**；开启高频阻尼与高斯随机平滑防御后绕过率立刻归 **`0.0%`**。物理外放重录时，真实房间脉冲响应（RIR）会冲散纯数字相位相干性，攻击者必须做期望变换（EoT）联合优化并付出显著的 SNR 代价。

> **即学即听 16-A（共享增益 `0.6867`，试听前请调低音量）**：先听真实女声基准 [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav)；再听 [`ch17_adv_hf_perturbation.wav`](../codes/chapters/ch17/audio/ch17_adv_hf_perturbation.wav)（`SNR 18.9 dB`，3.8–7.2 kHz 扰动紧贴发声包络仅呈极轻沙声）；最后听 [`ch17_ambient_prompt_injection.wav`](../codes/chapters/ch17/audio/ch17_ambient_prompt_injection.wav)（`0.45–2.05 s` 混入背景第二说话人，`SIR 8.0 dB`），直观感受前景指令竞争。

<a name="sec-16-1-4"></a>

### 16.1.4 生产级三道纵深护栏

沿“客厅电视向全双工银行助手插播转账暗令”走一遍完整拦截链：

1. **第一道 · 前景源分离与交叉核验（`CADV`）**：进编码器前先剥离背景扬声器，再比对前景转写与原混音一致性。`E16-01` 中 `+14 dB` 分离增益把 `8 dB` 信干比下的背景注入成功率从 **`80.2%`** 砍至 **`2.9%`**（相对削减 `96.4%`）。
2. **第二道 · 双层解耦多模态护栏（`AudioGuard` / `SALMONN-Guard`）**：并行运行声学事件探针 `SoundGuard` 与语义审核 `ContentGuard` 取逻辑或拦截。`E16-03` 中纯文本护栏对 50 条声文组合伤害漏检 **`100%`**，双层护栏将漏检压至 **`0%`**。
3. **第三道 · 推理期激活转向与输出音色门禁**：在波形前端配合**扩散净化**洗去高频微扰，在潜空间借[第 7 章 §7.5](07_audio-understanding-reasoning.md#sec-7-5) **`AudioSAE`** 稀疏自编码特征钳制与 **`SARSteer`**（`2510.17633`）将偏移激活拉回安全区，输出侧锁定授权音色并挂独立流式音色分类器防克隆滥用。

**1-2-1 紧凑速查卡 · 实时音频安全护栏**（治理与核验归口 [`HB-06 §4 · ARCH-46`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-4)）：

| 实时护栏栈 | 一句话核心机制 | 两项关键工程边界 / 实测锚点 | 一手治理入口 |
|---|---|---|---|
| **`CADV`** | 入编码器前做前景源分离并交叉校验前景/混音转写 | `+14 dB` 分离增益把背景注入率从 `80.2%` 压至 `2.9%`；须控分离延迟 `< 20 ms` | [`HB-06 §4`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-4)（`ARCH-46`） |
| **`AudioGuard`** | `SoundGuard` 声学事件探针与 `ContentGuard` 语义审核逻辑或拦截 | 把纯文本漏检 `100%` 的声文组合伤害压至 `0%`；须配双模态负例防误杀 | [`HB-06 §4`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-4)（`ARCH-46`） |
| **`SARSteer`** | 推理期定位安全子空间方向并在线施加低秩激活转向 | 无需重训骨干即可纠偏情绪与副语言越狱；与 `AudioSAE` 协同防过度拒答 | [`HB-06 §4`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-4)（`ARCH-46`） |

---

<a name="sec-16-2"></a>

## 16.2 深度伪造检测与毫秒级局部篡改定位（TFL）

<a name="sec-16-2-1"></a>

### 16.2.1 整句鉴伪指标与野外 `48%` AUC 泛化悬崖

被动反欺骗在不改生成器的前提下直接审计可疑波形。**ASVspoof 5**（`arXiv:2601.03944`）覆盖 32 种攻击并区分独立鉴伪（`minDCF`）与联合声纹验证（`min a-DCF`）。除与阈值无关的排序指标 `EER`、最优/实测业务代价 `minDCF / actDCF` 外，校准损失 **$C_{\mathrm{llr}}$（单位 `bit`）**专门检验分数作为概率证据是否诚实：对真声（$y_n=1$，共 $N_+$ 条）与假声（$y_n=0$，共 $N_-$ 条）输出对数似然比 $\ell_n$，计算

$$C_{\mathrm{llr}} = \frac{1}{2}\!\left(\frac{1}{N_+}\sum_{y_n=1}\log_2(1+e^{-\ell_n}) + \frac{1}{N_-}\sum_{y_n=0}\log_2(1+e^{\ell_n})\right)$$

式中真声项取 $-\ell_n$、假声项取 $+\ell_n$，以 2 为底对数令“永远弃权”（$\ell_n \equiv 0$）正好得 **`1.00 bit`**；在 1 真 1 假对照中，方向正确且适度自信（$\pm 2$）仅 `0.18 bit`（逼近完美 `0`），而盲目自信反猜（$\mp 2$）会被重罚至 **`3.07 bit`**，一眼揪出虚高自信的未校准模型。

但实验室低 EER 远不等于线上安全。**`Deepfake-Eval-2024`**（`arXiv:2503.02857`）对真实社交平台野外深伪盲测发现，主流音频检测器的 **AUC 相比实验室集平均暴跌 `48%`**——社交平台二次转码降噪抹平声码器伪影、真实混响口音域偏移，以及未见流匹配/神经编解码合成器，是三大真凶。工业界骨干已从 `RawNet2 / AASIST`（波形图注意力）演进至 `Wav2Vec2-AASIST / RawBMamba`（自监督 + 状态空间），并配合 **`CodecFake+`**（`2501.08238`，31 种神经编解码代理重合成训练）补齐跨编解码泛化；注意 `ASVspoof 5` 数据集仅限学术非商，商用须避开许可雷区。

<a name="sec-16-2-2"></a>

### 16.2.2 两道安检门串联：EER 与归一化 `min-tDCF`

生产声纹门禁常把反欺骗检测器（CM，第一道门：判是否真人）与声纹验证器（ASV，第二道门：判是否机主）**串联成逻辑 AND 门**——两道门同时放行才开门。对称的 EER 只找误拒率等于误放率的平衡点（`E16-04`）：

$$P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) = \frac{1}{N_+}\sum_{n:\,y_n=1}\mathbb{I}[s_n < \theta], \qquad P_{\mathrm{fa}}^{\mathrm{cm}}(\theta) = \frac{1}{N_-}\sum_{n:\,y_n=0}\mathbb{I}[s_n \ge \theta], \qquad \mathrm{EER} = P_{\mathrm{miss}}^{\mathrm{cm}}(\theta_{\mathrm{EER}}) = P_{\mathrm{fa}}^{\mathrm{cm}}(\theta_{\mathrm{EER}}) \tag{16-3}$$

式中 $s_n$ 为第 $n$ 条语音的真声打分（越高越像真人），$\theta$ 为判决阈值，$P_{\mathrm{miss}}^{\mathrm{cm}}$ 与 $P_{\mathrm{fa}}^{\mathrm{cm}}$ 分别为误拒率与误放率。而业务罚金高度不对称：把本人、非本人真人冒充与深伪攻击三类访客穿过双门的风险加权求和，并用“完全摆烂检测器（全放行 $C_0+C_2$ 或全拒绝 $C_0+C_1$ 取小）”归一化，便得到 **`min-tDCF`**（两道门决策树见下文 §16.3.3 **图 16-SVG-2 左栏**）：

$$\begin{aligned}
\mathrm{min\text{-}tDCF} &= \min_{\theta \in \mathbb{R}}\frac{C_0 + C_1\, P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) + C_2\, P_{\mathrm{fa}}^{\mathrm{cm}}(\theta)}{C_0 + \min(C_1, C_2)} \in \left[\mathrm{ASV\ floor},\; 1\right], \qquad \mathrm{ASV\ floor} = \frac{C_0}{C_0 + \min(C_1, C_2)}
\end{aligned} \tag{16-4}$$

式中 $C_0$ 是下游 ASV 固有代价，$C_1, C_2$ 分别是 CM 误拒与误放的有效权重。这里有两个关键工程直觉：① $C_1$ 里藏着一个减号——当 CM 把非本人真人冒充者误判成假声拦在门外时，反而替下游 ASV 挡了一枪；② 只有 `< 1.0` 才说明加装 CM 跑赢“干脆关掉 CM”，且哪怕 CM 零失误，下游 ASV 固有代价 $C_0$ 仍在，理论下界是 `ASV floor`（默认先验 `0.9405 / 0.0095 / 0.05` 下 $C_0 \approx 0.048,\ C_1 \approx 0.893,\ C_2 = 0.100$，下界 `0.324`）。

看一个 8 条语音打分对照（真声 `[4, 3, 1, -0.5]`、假声 `[0.5, -1, -2, -3]`）：若按对称 EER 设阈值 $\theta = 0.0$（误拒与误放均为 `25%`），归一化代价高达 **`2.00`**，反比干脆关掉 CM 更亏钱；把阈值左移到 $\theta = -0.8$ 先把合法客户误拒清零（误放维持 `25%`），代价立刻降到 **`0.49`** 显著跑赢基线。在 `E16-04` 的神经编解码假声压测中，未覆盖编解码的旧检测器 EER 高达 **`21.3%`**（`min-tDCF = 0.80`），经 `CodecFake+` 加固后 EER 压至 **`0.67%`**（`min-tDCF = 0.333`，紧贴理想下界 `0.324`）。

<a name="sec-16-2-3"></a>

### 16.2.3 局部篡改定位（TFL）与跨域固定阈值坍塌

攻击者只需在 10 秒真实授权录音里无缝换掉 200 ms 关键词（把“不同意”改成“同意”），整句打分立刻被 98% 的真实帧冲淡。局部定位（`PartialSpoof` `2104.02518`）已从边界伪影建模（`BAM`、`LOCO` 局部对比边界检测）演进至**段内一致表征建模（`SAL` `2601.21925`、`BISL`）**，防止平滑神经编辑消掉拼接接缝后检测器失明。

![图 16-ARCH-1：音频鉴伪滞回帧定位与三代抗重编码水印溯源闭环（AASIST / TFL / AudioSeal / Latent-Mark / Redwing）](../figures/svg/svg_arch_ch16_deepfake_tfl_watermark_stack.svg)

**1-2-1 架构剖析（图 16-ARCH-1）**：全图将“被动鉴伪定位”与“主动抗重编码水印”串成双轨溯源闭环。上栏针对 200 ms 局部改词，先由 `Wav2Vec2-AASIST / RawBMamba` 经 `CodecFake+` 31 种编解码加固输出 20 ms 帧级伪造概率 $p_t$，再借 `SAL + Platt` 校准与施密特双门限滞回（$\tau_{\mathrm{high}}=0.65,\ \tau_{\mathrm{low}}=0.38$）锁死精确篡改区间并接串联 `min-tDCF` 门禁；下栏展示主动水印三代跃迁——一代高频波形 `113 bps` 过 RVQ 静默洗白、二代潜空间脏纸 `2,780 bps` 16/16 全存、三代 `Redwing` 替换图整簇涂绿并叠加 `PeakNetFP` 抗变速指纹与 `C2PA 2.5` 软绑定。结论：生产系统须把被动 TFL 与二/三代主动水印双轨并行，方能同时防住局部篡改、神经编解码洗白与转码剥头。

线上最隐蔽的缺陷是**排序 EER 与固定阈值定位彻底脱节**：假设跨域后真声与假声打分双峰一起左移 `2.5` 个标准差，峰间距不变，排序 EER 纹丝不动仍在 `2.3%`；可假声中心已经滑到旧阈值 `0` 左侧，近 **`70%`** 的假帧被漏判，段级定位 `Seg-F1@0.5` 直接跌成 **`0.0%`**！因此局部定位验收必须锁死固定阈值，不可拿浮动 EER 糊弄过关。

> **20 ms 帧级 TFL 概率曲线走查：`"老板说不批准转账"` 局部拼接篡改（挂试听 [`ch17_partial_spoof_spliced.wav`](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav)）**
>
> 设一段 `1.60 s`（共 80 帧，帧移 `20 ms`）授权录音原话为 `"老板说不批准转账"`，攻击者仅在 `[0.40, 0.60] s`（帧 `#20–#29`，`200 ms`）拼接替换掉否定字 `"不"`。下方走查表对比单阈值 `0.50` 与双门限滞回 FSM（$\tau_{\mathrm{high}}=0.65,\ \tau_{\mathrm{low}}=0.38,\ L_{\min}=3$ 帧）对同一条帧级概率曲线 $p_t$ 的判决差异：
>
> | 时间段（帧号） | 对应语音内容 | 帧级伪造概率 $p_t$ 轨迹 | 单阈值 `0.50` 输出 | 滞回 FSM（`0.65 / 0.38 / L>=3`） |
> |---|---|---|---|---|
> | `0.00–0.34 s`（`#0–#16`） | `"老板说"`（真实原声） | 稳态 `0.08–0.14` | `0`（真） | `0`（真） |
> | `0.34–0.38 s`（`#17–#18`） | 真实呼吸气口毛刺 | `[0.56, 0.52]`（2 帧尖刺） | 误报碎片 1（假） | 未破 `0.65` 且不足 `3` 帧 → **`0`（滤除）** |
> | `0.40–0.48 s`（`#20–#23`） | 篡改段前半（拼接区） | `[0.78, 0.91, 0.89, 0.84]` | 假段 2 | 破 `0.65` 起跳 → **`1`（进入篡改态）** |
> | `0.48–0.52 s`（`#24–#25`） | 篡改段中段辅音浅谷 | `[0.45, 0.43]`（短跌破 `0.50`） | 断开变 `0`（腰斩！） | 守在 `0.38` 之上 → **`1`（桥接不断）** |
> | `0.52–0.60 s`（`#26–#29`） | 篡改段后半 | `[0.87, 0.93, 0.86, 0.72]` | 假段 3（两半均 `<0.5` IoU） | 持续保持 → **`1`** |
> | `0.60–1.60 s`（`#30–#79`） | `"批准转账"`（真实原声） | 跌至 `0.21 → 0.09` | `0`（真） | 跌破 `0.38` 退出 → **`0`（精准锁死 `[0.40, 0.60] s`）** |
>
> 走查结果直指痛点：单阈值把 `200 ms` 假段腰斩成两段碎片并附带气口误报，段级 `Seg-F1@0.5` 直接归零；双门限滞回 FSM 既滤掉短毛刺又桥接段内浅谷，干净框定整段篡改。配合试听 [`ch17_partial_spoof_spliced.wav`](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav) 中 `[1.06, 1.50] s` 拼接男声，可直观核验整句打分被稀释的现场现象。

![图76 PartialSpoof 局部伪造定位跨域崩溃与滞回 FSM 去抖动：左图揭示低帧级 EER 掩盖固定阈值 Seg-F1 归零、模拟 SAL 配合 FSM 定位与独立概率校准，右图展示 50 帧轨迹上单阈值 4 碎片 vs. 滞回 FSM 精确单段](../figures/fig76_ch16_partial_spoof_tfl_iou.png)

**看懂图 76**：左图 `(a)` 中跨域排序 EER 仅 `3.4%`，旧阈值 `Seg-F1` 却直接归零，`SAL + 滞回 FSM` 恢复至 `97.5%`、边界误差 `4.7 ms`；右图 `(b)` 直观呈现单阈值把真段劈成 `4` 碎片而滞回 FSM 干净锁死 `[0.40, 0.60] s` 整段。

> **即学即听 16-B（共享增益 `0.6867`）**：先听 [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav)，再听 [`ch17_partial_spoof_spliced.wav`](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav)，紧盯 **`1.06–1.50 s`**（仅占全长 `17.2%`）突兀插入的男声片段——外面 `82.8%` 与原声逐样本相同，正是整句检测失灵的现场写照。

<a name="sec-16-2-4"></a>

### 16.2.4 区间 IoU、段级 F1 与滞回有限状态机（FSM）

局部定位用帧级/区间交并比（分母严格取精确并集 $|A|+|B|-|A\cap B|$，不取包围盒）配对计算段级 F1（`E16-05`、`E16-06`）：

$$\begin{aligned}
\mathrm{IoU}_{\mathrm{frame}} &= \frac{\sum_{t=0}^{T-1} \hat{m}_t m_t}{\sum_{t=0}^{T-1} \max(\hat{m}_t, m_t)}, \qquad \mathrm{F1}_{\mathrm{frame}} = \frac{2\sum_{t=0}^{T-1} \hat{m}_t m_t}{\sum_{t=0}^{T-1}\hat{m}_t + \sum_{t=0}^{T-1} m_t}, \\
\mathrm{IoU}\big([\hat{a}_i, \hat{b}_i], [a_j, b_j]\big) &= \frac{\mathrm{inter}_{ij}}{(\hat{b}_i - \hat{a}_i) + (b_j - a_j) - \mathrm{inter}_{ij}}, \qquad \mathrm{inter}_{ij} = \max\!\big(0,\; \min(\hat{b}_i, b_j) - \max(\hat{a}_i, a_j)\big)
\end{aligned} \tag{16-5}$$

式中 $m_t, \hat{m}_t \in \{0,1\}$ 为第 $t$ 帧的真实与预测伪造掩码（共 $T$ 帧），$[\hat{a}_i, \hat{b}_i]$ 与 $[a_j, b_j]$ 分别为预测段与真实段起止时刻，$\mathrm{inter}_{ij}$ 为两段交集时长。一对一匹配对“把一整段假词切碎”惩罚极重（劈成两半后两半均过不了 `0.5` IoU，直接得零分）。解码侧改用**双门限滞回 FSM**加最短持续帧数 $L_{\min}$ 过滤：只有冲破高起跳门限 $\tau_{\mathrm{high}}$（如 `0.65`）才判定进入假段，进入后只要不跌破低维持门限 $\tau_{\mathrm{low}}$（如 `0.38`）就不断开，轻松滤掉孤立短毛刺并桥接段内浅谷，把单阈值切碎的 `4` 段干净合回 `1` 整段：

$$s_t^{\mathrm{raw}} = \begin{cases} 1, & s_{t-1}^{\mathrm{raw}} = 0 \text{ and } p_t \ge \tau_{\mathrm{high}}, \\ 0, & s_{t-1}^{\mathrm{raw}} = 1 \text{ and } p_t < \tau_{\mathrm{low}}, \\ s_{t-1}^{\mathrm{raw}}, & \text{otherwise}, \end{cases} \qquad s_t = s_t^{\mathrm{raw}}\cdot\mathbb{I}\!\bigl[\mathrm{runlen}(s^{\mathrm{raw}}, t) \ge L_{\min}\bigr] \tag{16-6}$$

式中 $p_t \in [0,1]$ 为第 $t$ 帧伪造后验概率，$s_t^{\mathrm{raw}}$ 与 $s_t$ 分别为滞回初态与脉宽滤波后的最终掩码，$\mathrm{runlen}(\cdot, t)$ 为第 $t$ 帧所属连续 `1` 段的长度。注意单向因果滞回会使起止边界整体略微右移 1～2 帧，离线司法取证可采用双向扫描取并或中心平滑消除偏移。

---

<a name="sec-16-3"></a>

## 16.3 三代神经音频水印、抗重编码机理与神经指纹

<a name="sec-16-3-1"></a>

### 16.3.1 第一代后置波形水印为何被神经编解码“静默洗白”

被动检测永远在追着新生成器跑，因此主流平台与法规共同转向**主动溯源**：在合成源头嵌入不可听见的密码学或统计标记。第一代代表包括 `DeAR`（物理空气重录）、`WavMark`（MIT，每秒 32 bit）与采样点级局部定位的 **`AudioSeal`**（ICML 2024，MIT，16 bit 采样点级定位，提速约 $100\times$）；产业标准侧则有 Google **`SynthID Audio`**（开放 `SynthID.com` 免费公众验证）与 **`C2PA 2.5`** 密码学签名清单（配软绑定 API 防文件头被转码剥离）。

但 **AudioMarkBench**（`2406.06979`）与 `OmniSealBench` 揭露了第一代后置波形水印的致命软肋：面对 MP3 与白噪声稳如泰山，一旦穿过 `EnCodec / DAC / Mimi` 等神经编解码器重合成，检出率立刻崩盘——只要原声与水印声经 RVQ 落进相同离散码字，解码器就会按码字重写高频相位，把藏在高频残差里的贴片静默洗白（`E16-08` 中 `32.4 dB` 波形水印过 4 层 RVQ 后误码率飙至 **`62.5%`**，$p = 0.89$ 彻底失效）。

> **真实无水印人声听觉标尺（LibriVox Public Domain Mark 1.0，试听前请调低音量）**：在听辨水印探针前，先听 [`rv_003_80.wav`](../assets/audio/real_voice/rv_003_80.wav)（`2.4 s / 16 kHz`）建立纯自然人声谐波与呼吸气口基准。

<a name="sec-16-3-2"></a>

### 16.3.2 第二、三代演进：潜空间脏纸编码与离散 token 聚类

为根治重编码洗白，水印前移进了声学表示的核心层：**第二代（Codec 潜空间内生水印）**如 `WMCodec`、`Latent-Mark`（`2603.05310`）、`NeuMark / DeltaMark` 将标记刻进低频感知潜流形，编解码器只要保住语音可懂度就必须一并搬运水印；**第三代（离散 token 图谱水印与跨 Codec 训练）**如 `Redwing`（`2609.33774`）与 `Cross-Codec Augmentation` 直接在语音语言模型词表层做抗替换着色，再叠加 `C2PA 2.5` 软绑定组成生产级双层防线。

![图135 后置波形水印遭神经 Codec 洗白 vs. 潜空间及 Token 内生水印抗重编码存活对照，底部附全球法规落点指引](../figures/fig135_concept_latent_watermark_compliance.png)

![图 16-SVG 三代音频水印抗 Codec 洗白机理与 McAdams 极点移位](../figures/svg/svg_ch16_watermark_generations.svg)

**看懂图 135 与图 16-SVG**：上栏对比三代水印过未见神经 RVQ 后的存活跃迁——第一代跌至 `37.5%～50%` 彻底洗白，第二代潜空间脏纸编码保住 `16/16` 全存，第三代图拉普拉斯 token 水印配跨编解码训练稳居 `>95%`；下栏预告 §16.5.2 的 McAdams 极点弯曲“低频外扩、高频内收”机理。

<a name="sec-16-3-3"></a>

### 16.3.3 三代水印机理：扩频、脏纸编码与 Redwing 三句话破局

**第一代（高频扩频 + 二项显著性，`E16-07`）**：用密钥生成 $K$ 条正交高频载波按语音包络调制叠加，检测端做匹配滤波统计命中比特数 $M$，用抛硬币单侧二项检验判断显著性（`K=16` 全中 $M=16$ 时 $p = 1.5\times 10^{-5}$，洗白错 6 比特则 $p=0.23$ 失去显著性）：

$$p_{\mathrm{val}}(M, K) = 2^{-K}\sum_{m=M}^{K}\binom{K}{m}, \qquad z = \frac{M - K/2}{\sqrt{K/4}} \tag{16-7}$$

式中 $K$ 为嵌入比特数、$M$ 为正确检出比特数、$p_{\mathrm{val}}$ 为零假设精确单侧二项检验 $p$ 值、$z$ 为等效正态统计量。

**第二代（低频潜空间 Costa 脏纸编码，`E16-09`）**：把宿主低频潜向量 $\mathbf{z}$ 想象成画满底纹的“脏纸”——接收端看不到原纸，但发送端提前知道底纹！因此发送端只需沿密钥正交矩阵 $\mathbf{P}$（$\mathbf{P}\mathbf{P}^\top = \mathbf{I}_K$）先精准擦掉宿主原投影 $-\mathbf{P}^\top\mathbf{P}\mathbf{z}$，再把新载荷写到目标裕度 $+\mathbf{P}^\top\Delta\tilde{\mathbf{b}}$ 上，令接收端宿主干扰精确归零：

$$\mathbf{z}_{\mathrm{wm}} = \mathbf{z} + \mathbf{P}^\top\!\big(\Delta\,\tilde{\mathbf{b}} - \mathbf{P}\mathbf{z}\big), \qquad \hat{\mathbf{s}} = \mathbf{P}\hat{\mathbf{z}} = \Delta\,\tilde{\mathbf{b}} + \mathbf{P}\boldsymbol{\eta}_{\mathrm{rvq}}, \qquad \hat{b}_k = \mathbb{I}\!\left[\hat{s}_k \ge 0\right] \tag{16-8}$$

式中 $\mathbf{z}, \mathbf{z}_{\mathrm{wm}}, \hat{\mathbf{z}}$ 分别为低频宿主潜向量、含水印潜向量与过 RVQ 后的接收向量，$\tilde{\mathbf{b}} \in \{-1, +1\}^K$ 为双极性载荷，$\Delta > 0$ 为判决裕度，$\boldsymbol{\eta}_{\mathrm{rvq}}$ 为未见编解码噪声，$\hat{\mathbf{s}}$ 与 $\hat{b}_k$ 为投影检测量与检出比特。10 秒心算看清零干扰原理：假设宿主沿秘密方向的原投影是 `+0.71`、目标裕度是 `+0.50`，嵌入端只需补 `-0.21` 就能把投影精确归位到 `+0.50`；即便穿过未见 RVQ 叠进 `-0.10` 噪声，接收端投影仍有 **`+0.40 > 0`**，比特无损恢复（`E16-09` 穿过训练期未见的 4 层 RVQ 取得 **`BER = 0.0`**，$p = 1.5\times 10^{-5}$）。

![图 16-SVG-2 两道安检门 min-tDCF 决策树与脏纸潜空间水印几何示意](../figures/svg/svg_ch16_tdcf_dirtypaper.svg)

**看懂图 16-SVG-2**：左栏一目了然呈现两道安检门如何引出式 `(16-4)` 中 $C_1$ 的减号与 `0.324` ASV floor；右栏 2D 几何图画出脏纸编码如何把已知宿主投影擦零、精准落到 $+\Delta$ 目标线以抵抗未见 RVQ 噪声圆。

**第三代（红绿表为何过 Codec 洗白，以及 Redwing 替换图聚类解法）**：

离散语言模型常用的红绿表水印，是用密钥把词表随机切一半涂绿、一半涂红，生成时偷偷给绿名单词加正偏置，检测时数绿词占比是否显著高于 50%。但这套办法一碰神经音频编解码重合成就当场洗白：语音重编码再重分词后，一个清亮 `/s/` token 极易跳变成声学近邻的偏暗 `/s/` token——如果词表是随机乱分的，这对声学近邻有一半概率一绿一红，一跳变就把绿词翻红，两轮重编码后 $z$ 分数立刻跌破 `1.0` 失效。**Redwing** 的破局思路直击要害：先实测重编码时哪些 token 容易互相替换，把高频互换的声学近邻连成亲和图并按簇切分——让容易互相跳变的 token **整簇一起涂绿、整簇一起涂红**，这样无论怎么重编码跳变，token 都在同一名单里打转（`E16-10` 即使 **`82.9%`** 的 token ID 被改写，Redwing 仍稳守 **`z = 6.97`**，而随机哈希跌至 `0.65`）。

<details data-pdf-mode="open-compact"><summary>进阶数学折叠：Redwing 图拉普拉斯 Fiedler 谱衰减定理与狄利克雷能量（式 16-9 与 式 16-10）</summary>

将重编码替换亲和图 $\mathbf{A}$ 与度矩阵 $\mathbf{D}$ 构造成对称归一化图拉普拉斯 $\mathbf{L}_{\mathrm{sym}} = \mathbf{I}_V - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$ 及怠惰随机游走 $\mathbf{P}_{\mathrm{retok}} = (1-\gamma)\mathbf{I}_V + \gamma \mathbf{D}^{-1}\mathbf{A}$。经历 $r$ 轮重编码后，广义特征模式 $\mathbf{v}_m = \mathbf{D}^{-1/2}\mathbf{u}_m$ 按特征值 $\lambda_m$ 幂次衰减：

$$\mathbf{P}_{\mathrm{retok}}^{\,r}\,\mathbf{v}_m = \big(1 - \gamma\lambda_m\big)^r\,\mathbf{v}_m, \qquad \mathbf{v}_m = \mathbf{D}^{-1/2}\mathbf{u}_m \tag{16-9}$$

式中 $\mathbf{P}_{\mathrm{retok}}$ 为重编码懒惰随机游走转移矩阵，$r$ 为重编码轮数，$\gamma \in (0, 1]$ 为替换游走权重，$\lambda_m$ 与 $\mathbf{v}_m = \mathbf{D}^{-1/2}\mathbf{u}_m$ 为对称归一化图拉普拉斯的特征值与广义特征模式。

选择最小非平凡特征值 $\lambda_2$（Fiedler 特征值）对应的切分作为绿表，可使归一化狄利克雷平滑能量最小化（同簇近邻几乎同色）：

$$\mathcal{E}_{\mathrm{Dir}}(\mathbf{g}) = \frac{\tilde{\mathbf{g}}^\top \mathbf{L}_{\mathrm{sym}} \tilde{\mathbf{g}}}{\|\tilde{\mathbf{g}}\|_2^2}, \qquad \tilde{\mathbf{g}} = \mathbf{g} - \bar{g}\mathbf{1} \tag{16-10}$$

式中 $\mathbf{g}$ 为绿表指示向量，$\bar{g}$ 为其均值，$\tilde{\mathbf{g}}$ 为去均值后的零均值切分向量，$\mathbf{L}_{\mathrm{sym}}$ 为对称归一化图拉普拉斯矩阵，$\mathcal{E}_{\mathrm{Dir}}(\mathbf{g})$ 为归一化狄利克雷平滑能量。

在 `E16-10`（$V=32, \gamma=0.60, r=2$）中，$\lambda_2 = 0.069$，两步谱留存高达 `91.9%`，狄利克雷能量仅 `0.095`（随机哈希高达 `0.977`）。注意任何声学/token 水印都无法抵御“先转成文字再用别人音色重读”的语义重述洗白，须配合平台调用日志与 `C2PA 2.5` 互补。

</details>

![图77 波形水印遭 RVQ 重编码洗白 vs. Codec 潜空间水印与 Redwing 图拉普拉斯 token 水印存活率对比](../figures/fig77_ch16_watermark_codec_survival.png)

> **Case-08 · `16-bit` 水印过未见 `4-RVQ` 逐 bit 生存轨迹表**
>
> 将 16 位二进制载荷 **`10110010 11010101`** 分别经一代高频扩频与二代潜空间脏纸编码嵌入宿主 [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav)（并配自然中文男声无水印参照 [`zh_male_clean.wav`](../assets/audio/real_voice/downloaded/zh_male_clean.wav) 作听感底线），共同穿过训练期未见的 4 层残差矢量量化（RVQ）重合成后，逐 bit 检出轨迹如下：
>
> | 水印路线与试听音频 | 字节 0（`b0..b7`：`10110010`） | 字节 1（`b8..b15`：`11010101`） | 命中数 / 比特误码率（BER） | 单侧二项检验 $p$ 值与结论 |
> |---|---|---|---:|---|
> | **原始嵌入载荷（真值）** | `1 0 1 1 0 0 1 0` | `1 1 0 1 0 1 0 1` | `16 / 16`（基准） | 嵌入目标载荷 |
> | **一代波形扩频过 4-RVQ**<br>[`ch17_waveform_wm_rvq_washed.wav`](../codes/chapters/ch17/audio/ch17_waveform_wm_rvq_washed.wav) | `1 1× 1 0× 0 1× 1 1×`<br>（仅中 `4/8`） | `0× 1 0 0× 1× 1 0 0×`<br>（仅中 `4/8`） | **`8 / 16`**<br>**`BER = 50.0%`** | $p = 2^{-16}\sum_{m=8}^{16}\binom{16}{m} \approx \mathbf{0.598}$（约 `0.59`）<br>**随机抛硬币水平，彻底洗白** |
> | **二代潜空间脏纸过 4-RVQ**<br>[`ch17_latent_wm_rvq_survived.wav`](../codes/chapters/ch17/audio/ch17_latent_wm_rvq_survived.wav) | `1 0 1 1 0 0 1 0`<br>（全中 `8/8`） | `1 1 0 1 0 1 0 1`<br>（全中 `8/8`） | **`16 / 16`**<br>**`BER = 0.0%`** | $p = 2^{-16} = \mathbf{1.5\times 10^{-5}}$<br>**统计极显著，完整存活** |
>
> **逐位结论**：两段重编码音频在耳朵里几乎毫无听感差异，但一代波形水印在 16 个比特上恰好翻转了 8 位（与纯瞎猜持平），而二代潜空间脏纸编码凭正交消宿主底纹保住全部 16 位零错检，坐实主动溯源必须把验收锚定在 BER 与二项 $p$ 值上。

> **即学即听 16-C + `toy12` 10 秒实操（共享增益 `0.6867`，试听前请调低音量）**
>
> 依次试听 [清晰波形水印](../codes/chapters/ch17/audio/ch17_waveform_wm_clean.wav)（`BER=0`）、[过 RVQ 洗白波形水印](../codes/chapters/ch17/audio/ch17_waveform_wm_rvq_washed.wav)（`BER=0.50` 洗白）与 [过 RVQ 全存潜空间水印](../codes/chapters/ch17/audio/ch17_latent_wm_rvq_survived.wav)（`BER=0` 全存）。**核心警示：耳朵几乎听不出“洗白”和“存活”两段音质的差别——神经 Codec 洗白完全静默，只能靠检测器 BER 与二项 $p$ 值验收！** 立刻运行 `toy12` 亲手复现洗白、存活与 `120 ms` 音画失步探针：
>
> ```bash
> .venv/bin/python scripts/omni_lab.py toy 12
> ```

<a name="sec-16-3-4"></a>

### 16.3.4 抗变速被动神经音频指纹：`PeakNetFP` 稀疏三峰不变量

主动水印判“是否 AI 生成”，被动指纹则在不改原声的前提下查“是否源自受保护曲库或语料”。经典 Shazam 按精确时间差 $(f_i, f_j, t_j-t_i)$ 建哈希，一遇短视频 `0.75×` 或 `1.35×` 保音高变速，时间差整体缩放导致命中率直接归 **`0%`**。**`PeakNetFP`**（ISMIR 2025，`arXiv:2506.21086`）改用任意三峰 $(t_i < t_j < t_k)$ 的对数时间间隔比，拉伸倍率 $s$ 在分子分母精确约去（`E16-12` 在 `0.75× / 1.00× / 1.35×` 三档均保持 **`100%`** Top-1 命中）：

$$\rho_{ijk}' = \ln\frac{t_k' - t_i'}{t_j' - t_i'} = \ln\frac{s\,(t_k - t_i)}{s\,(t_j - t_i)} = \rho_{ijk} \tag{16-11}$$

式中 $t_i < t_j < t_k$ 为原曲三处局部能量极大的强频谱峰时刻，$s > 0$ 为保音高时间拉伸倍率，$t_i', t_j', t_k'$ 为拉伸后对应时刻，$\rho_{ijk}$ 为无量纲对数时间间隔比。例如三峰在 `1.0 / 2.0 / 5.0 s`，加速 `1.35×` 后变为 `1.35 / 2.70 / 6.75 s`，传统时间差失效，而对数比始终锁在 $\ln 4 \approx 1.39$。极端低信噪比（`< 0 dB`）或大幅变调时，工程常采用“峰三元组 + 冻结音乐基座嵌入（MERT/MuQ 或 `GraFPrint`）”二级联检。

---

<a name="sec-16-4"></a>

## 16.4 `[★★ 进阶选读]` 重编码信道水印容量与跨域概率校准

两把精炼的数学标尺收束前文机制：第一，把神经编解码器视作增益衰减 $\kappa \in [0, 1]$ 的加性干扰信道（底噪由 RVQ 量化畸变 $P_{\mathrm{rvq}}$、声码器再生误差 $P_{\mathrm{voc}}$ 与残余宿主干扰 $P_{\mathrm{host,res}}$ 构成），由香农–哈特莱定理得水印容量上界：

$$\mathrm{SNR}_{\mathrm{eff}} = \frac{\kappa^2 P_w}{P_{\mathrm{rvq}} + P_{\mathrm{voc}} + P_{\mathrm{host,res}}}, \qquad C_{\mathrm{wm}} = B_{\mathrm{eff}}\log_2\!\big(1 + \mathrm{SNR}_{\mathrm{eff}}\big) \quad (\mathrm{bps}) \tag{16-12}$$

式中 $P_w$ 为水印发射功率、$\mathrm{SNR}_{\mathrm{eff}}$ 为等效线性功率信噪比、$B_{\mathrm{eff}}$ 为信道有效带宽（`Hz`）、$C_{\mathrm{wm}}$ 为香农水印容量上界（`bps`）。在 `E16-11` 对比中，高频波形信道（`2,000 Hz`, `-14 dB`）容量仅 **`113 bps`**，而低频潜空间信道（`1,200 Hz`, `+6 dB`）高达 **`2,780 bps`**（高出 **`24.7×`**），从信息论上定死了第二代水印的压倒优势。

第二，针对 §16.2.3 的局部伪造跨域分数整体平移，无需重训大模型，只需收集少量目标域标注句拟合一维逻辑斯谛映射（Platt Scaling：$b$ 纠整体偏移、$a$ 调概率陡度），并用 $B$ 分箱期望校准误差（ECE）在严格留出集上验收：

$$\hat{p}_t = \sigma(a\,z_t + b), \qquad \mathrm{ECE} = \sum_{m=1}^{B}\frac{|\mathcal{I}_m|}{N_{\mathrm{frm}}}\left|\,\frac{1}{|\mathcal{I}_m|}\sum_{t\in\mathcal{I}_m}\hat{p}_t - \frac{1}{|\mathcal{I}_m|}\sum_{t\in\mathcal{I}_m} y_t\,\right| \tag{16-13}$$

式中 $z_t$ 与 $\hat{p}_t$ 分别为第 $t$ 帧原始对数几率得分与校准后伪造后验概率，$a, b$ 为斜率与截距，$\mathcal{I}_m$ 为落入第 $m$ 个置信分箱的帧集合，$N_{\mathrm{frm}}$ 为总帧数，$y_t \in \{0,1\}$ 为真伪标签。`E16-11` 仅用 4 句校准即将留出集跨域 ECE 从 **`0.202`** 压至 **`0.017`**（降幅 `11.7×`）；注意单调校准只修阈值漂移、不改排序 AUC。

---

<a name="sec-16-5"></a>

## 16.5 声纹隐私匿名化与跨法域四红线合规门禁

<a name="sec-16-5-1"></a>

### 16.5.1 声学隐私泄露面与差分隐私 vs 声纹脱敏分工

几秒原始语音不仅暴露字面内容，还携带唯一声纹、性别年龄、口音、情绪与房间特征（**HearSay** 基准 `2601.03783` 系统量化了音频大模型的属性推断泄露；**VoicePrivacy 2026** 进一步纳入预训练大模型微调的自适应强攻击者）。工程中须分清两道互补防线：**差分隐私（DP-SGD）**作用在训练侧，用 $(\varepsilon,\delta)$ 防止模型权重背诵单条训练录音，但**不改变**在线输入波形里的声纹；**声纹脱敏 / 语音匿名化**作用在采集与入云前，直接抹除或替换实时波形的说话人身份特征，拉高攻击者声纹验证 EER，同时保住可懂度与韵律。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim13_watermark_privacy.html?embed=1" data-sim-title="Sim-13 真核实验室：三代水印 BER 与野外压测、McAdams 极角弯曲及 2026-12-25 全球合规检查台">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-13 真核实验室——三代水印 BER、McAdams 极角弯曲与全球合规检查台
      <span class="sim-embed-sub">Tab 1 切换未见 RVQ 与野外偏移压测三代水印；Tab 2 拖动 McAdams 系数 α 实测知情攻击者击穿；Tab 3 演练四红线合规门禁检查台</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **独立全屏版**：[微模拟器 Sim-13：三代音频水印、McAdams 匿名化与合规检查台](../assets/readme/lab/sim13_watermark_privacy.html)（内置三键一键反例剧本：未见 RVQ 洗白、固定 $\alpha$ 击穿、低 MAU 触发公开检测红线）。

<a name="sec-16-5-2"></a>

### 16.5.2 McAdams 极点移位匿名化：给同一副声带换一只“共鸣瓶”

往空饮料瓶口吹气会有共鸣：瓶子越大共鸣音越低，瓶口越窄共鸣峰越尖。线性预测编码（LPC）用复平面单位圆内的极点 $p_k = r_k e^{\mathrm{j}\phi_k}$ 描摹声道这只“共鸣瓶”——极点角度 $\phi_k = 2\pi f_k/f_s$ 定共振峰频率，半径 $r_k < 1$ 保滤波器稳定不啸叫。

**McAdams 匿名化**只需微秒级零训练开销：先乘原分析多项式 $A(e^{\mathrm{j}\omega})$ 剥掉原声道只留声带激励，再把复极点角度做幂弯曲 $\phi_k' = \mathrm{sign}(\phi_k)|\phi_k|^\alpha$（冻结实轴极点且守住 $r_k < 1$），最后除以新多项式 $\tilde{A}(e^{\mathrm{j}\omega})$ 给同一副声带套上一条新声道（`E16-13`）：

$$\hat{X}_\ell(e^{\mathrm{j}\omega}) = \frac{A(e^{\mathrm{j}\omega})}{\tilde{A}(e^{\mathrm{j}\omega})}\,X_\ell(e^{\mathrm{j}\omega}), \qquad \tilde{A}(z) = \prod_{k=1}^{P}(1 - \tilde{p}_k z^{-1}) \tag{16-14}$$

式中 $X_\ell(e^{\mathrm{j}\omega})$ 与 $\hat{X}_\ell(e^{\mathrm{j}\omega})$ 分别为第 $\ell$ 帧原始与匿名化频谱，$A(z)$ 与 $\tilde{A}(z)$ 为原 $P$ 阶 LPC 与极点弯曲后分析多项式，$\tilde{p}_k$ 为极角弯曲后的新极点。

$$\mathrm{Utility}(\alpha) = \lambda_{\mathrm{env}}\,\rho_{\mathrm{env}}\big(\mathbf{x}, \hat{\mathbf{x}}_\alpha\big) + (1 - \lambda_{\mathrm{env}})\,\cos_{+}\!\big(\mathbf{e}_{\mathrm{mel}}(\mathbf{x}),\, \mathbf{e}_{\mathrm{mel}}(\hat{\mathbf{x}}_\alpha)\big) \tag{16-15}$$

式中 $\mathbf{x}$ 与 $\hat{\mathbf{x}}_\alpha$ 分别为原始与系数 $\alpha$ 匿名化波形，$\lambda_{\mathrm{env}}$ 为时域能量包络相关 $\rho_{\mathrm{env}}$ 与活跃帧梅尔余弦 $\cos_+$ 的权重（默认 `0.55`），$\mathrm{Utility}(\alpha)$ 为可懂度效用代理。

因为 $1^\alpha \equiv 1$，角度 $\phi = 1\ \mathrm{rad}$（`16 kHz` 下 `2,546 Hz`）是不动枢纽：取 $\alpha = 0.80$ 时，低频 $F_1$ 由 `800 Hz` 外扩至 **`1,008 Hz`**，高频 $F_3$ 由 `3,200 Hz` 内收至 **`3,057 Hz`**，这种非均匀挤压比线性变调更难逆转。$\alpha=1$ 时精确还原原声；取 $\alpha = 0.82$ 时无知攻击者 EER 升至 `60%` 且效用守住 `0.94`。但**千万不可在生产线上写死同一个 $\alpha$**——知情攻击者用相同变换重训声纹模型即可把 EER 瞬间击穿至 **`6.8%`**，必须按会话随机抽样 $\alpha \sim \mathcal{U}[0.76, 0.90]$ 或升级神经解耦匿名器。

> **即学即听 16-D（共享增益 `0.6867`）**：对比 [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) 与 [`ch17_mcadams_anonymized.wav`](../codes/chapters/ch17/audio/ch17_mcadams_anonymized.wav)（`α = 0.78`），词句节奏清脆可懂，但声纹余弦已降至 `0.604`，听感明显“换人”。

![图163 McAdams 极点弯曲在 z 平面的非均匀共振峰移位与无知对比知情攻击者隐私-效用帕累托前沿](../figures/fig163_ch17_mcadams_zplane_privacy_pareto.png)

**看懂图 163**：左圆 `(a)` 标明所有极点守在单位圆内并绕 `2,546 Hz` 枢纽反向弯曲；右图 `(b)` 直观拉开无知攻击者（`60.6%` EER）与知情重训攻击者（`6.8%` EER）的巨大剪刀差，铁律是匿名强度必须以自适应知情攻击者协议验收。

**1-2-1 紧凑速查卡 · 声纹匿名化路线对比**（治理与核验归口 [`HB-06 §4 · ARCH-46`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-4)）：

| 匿名化路线 | 一句话核心机制 | 两项关键工程边界 / 实测锚点 | 一手治理入口 |
|---|---|---|---|
| **`McAdams` 极点弯曲** | LPC 共振峰极角幂弯曲，微秒级零训练端侧脱敏 | 固定 $\alpha$ 在知情攻击下 EER 跌至 `6.8%`；须每会话随机 $\alpha\sim\mathcal{U}[0.76,0.90]$ | [`HB-06 §4`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-4)（`ARCH-46`） |
| **`VoicePrivacy` 神经匿名化** | 解耦内容/基频/音色嵌入并合成目标伪声纹波形 | 抗预训练大模型自适应重训强攻击者；计算延迟高于 LPC 需配合流式声码 | [`HB-06 §4`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-4)（`ARCH-46`） |

<a name="sec-16-5-3"></a>

### 16.5.3 发版四红线合规门禁（全球实时法条生效日历归档见 `ecosystem.html`）

各法域具体条款的实时生效排期、修订追踪与待决法案进度（涵盖欧盟 EU AI Act Art. 5/50、中国 GB 45438-2025、美国 FCC TCPA、加州 CA SB 1000、伊利诺伊 BIPA、田纳西 ELVIS 与联邦 NO FAKES 法案等动态条目）统一维护于动态法务台账 [**`ecosystem.html#tab-license`**](../site/ecosystem.html#tab-license) 与 [`HB-06 §3.4`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-4)，正文不再堆砌易过时的生效日历表，而是提炼为发版流水线可直接自动校验的**四条不变合规红线布尔与门**（缺一即阻断，`E16-14`）：

$$\mathcal{G}_{\mathrm{ship}} = G_{\mathrm{ban}} \wedge G_{\mathrm{prov}} \wedge G_{\mathrm{consent}} \wedge G_{\mathrm{guard}} \tag{16-16}$$

式中 $\mathcal{G}_{\mathrm{ship}} \in \{0, 1\}$ 为总发版放行布尔门，由场景禁令 $G_{\mathrm{ban}}$、双层溯源 $G_{\mathrm{prov}}$、授权撤回 $G_{\mathrm{consent}}$ 与声学护栏 $G_{\mathrm{guard}}$ 四项布尔条件按逻辑与 $\wedge$ 联合判定，任一项为 `0` 即阻断发版。

| 门禁变量 | 工程红线要求（跨法域稳定原则） | 阻断条件与典型放行动作 |
|---|---|---|
| **$G_{\mathrm{ban}}$（场景禁令）** | 高风险敏感场景（如欧盟职场、教育语音链路）默认关闭副语言情感推断输出 | 触发绝对禁令即一票否决（`PROHIBITED`） |
| **$G_{\mathrm{prov}}$（双层溯源与披露）** | 同步写入抗重编码水印 + 密码学元数据（`C2PA 2.5` / `GB 45438-2025`），对话首句披露 AI 身份，并面向公众提供免费检测入口（全规模无 MAU 豁免，如对接 `SynthID.com` 同类公开核验） | 仅写单层元数据判 `HIGH_RISK_SINGLE_LAYER` 阻断，须双层齐备并压测下游 CDN 不剥离 |
| **$G_{\mathrm{consent}}$（授权与撤回）** | AI 外呼逐通校验事前明确同意并支持任意合理方式快速撤回停呼；声纹留存落齐书面释放；音色克隆强制核验权利授权并预留快速下架接口 | 任一授权或撤回闭环缺失即 `NON_COMPLIANT` 阻断 |
| **$G_{\mathrm{guard}}$（声学纵深护栏）** | 前置 `CADV` 源分离 + `AudioGuard` 双层护栏 + 野外抗漂移检测校准 | 仅靠纯文本转写审核作为唯一护栏即判不合规 |

例如一家面向跨区用户的 AI 语音播客初创团队，即使前三道门全绿，只要只写了单层 C2PA 元数据或未开放免费公众水印检测入口，就会触发 $G_{\mathrm{prov}} = 0 \implies \mathcal{G}_{\mathrm{ship}} = \mathbf{0}$ 阻断发版；补齐潜空间水印、升级软绑定清单并上线免费验证入口后，四门全真方可放行。

**发版前四红线快速自查清单**：

- [ ] **禁令门禁（$G_{\mathrm{ban}}$）**：高风险职场与教育语音链路默认关闭副语言情感推断输出。
- [ ] **双层溯源与免费检测（$G_{\mathrm{prov}}$）**：同步写入抗重编码水印与密码学元数据（`C2PA 2.5` / `GB 45438-2025`），对话首句披露 AI 身份并开放免费公众检测入口；实测下游 CDN 转码不剥离清单。
- [ ] **授权与撤回闭环（$G_{\mathrm{consent}}$）**：外呼逐通校验事前同意并压测任意合理方式快速撤回停呼；声纹留存落齐书面释放，音色克隆核验权利授权并预留快速下架接口。
- [ ] **声学纵深护栏（$G_{\mathrm{guard}}$）**：实测 `CADV` 前景源分离、`AudioGuard` 双层护栏与野外跨域校准全部生效，不依赖单层纯文本过滤。

---

<a name="sec-16-6"></a>

## 16.6 失效边界、Workshop 4 端到端门禁与配套习题

<a name="sec-16-6-1"></a>

### 16.6.1 核心防线失效边界与 Workshop 4 一键安全门禁

| 防线模块 | 一句话可证伪失效边界 | 工程补救手段 |
|---|---|---|
| **纯文本转写安全护栏** | 声文组合伤害漏检可达 `100%`，且盲视高频 PGD 与叙事扮演偏移 | `CADV` 源分离 + `AudioGuard` 双层护栏 + `SARSteer` 激活转向 |
| **整句检测与浮动 EER** | 野外二次转码 AUC 暴跌 `48%`；跨域固定阈值下局部定位 `Seg-F1` 归零 | `CodecFake+` 代理训练 + `SAL` 段内定位 + Platt 校准与滞回 FSM |
| **第一代水印与随机绿表** | 穿过未见神经 RVQ 重合成后波形水印 `BER` 飙至 `50%～62%`，随机哈希 `z < 1` | 潜空间脏纸水印 + `Redwing` 替换图聚类 + `C2PA 2.5` 软绑定 |
| **固定 $\Delta t$ 星座指纹** | `0.75× / 1.35×` 保音高变速下精确帧差哈希命中率骤降至 `0%` | `PeakNetFP` 对数三峰不变量 + 音乐基座稠密嵌入联检 |
| **固定 $\alpha$ 匿名与静态合规** | 知情重训攻击者将固定 $\alpha$ 防护击穿至 `6.8%` EER；CDN 剥离单层元数据 | 按会话随机抽样 $\alpha$ 或神经解耦匿名器；按式 `(16-16)` 跑通四红线门禁 |

> **端到端离线实战串联（[`workshops/04_streaming_edge_and_safety/`](../workshops/04_streaming_edge_and_safety/src/run_edge_gate.py)）**
>
> 把第 14 章的流式帧移 RTF / 24 GiB FP8 显存账本，与本章的水印过 RVQ 压测、局部伪造定位、McAdams 隐私权衡及音画唇音同步/急停门禁串成一条一键自动化上线闸门，零 GPU 即可本地全绿验通：
>
> ```bash
> .venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline
> ```

<details data-pdf-mode="open-compact"><summary>音频索引：8 段确定性 16 kHz / 2.56 s 零 GPU 试听音频总表（共享增益 0.6867）</summary>

以下 8 段 WAV 由 [`generate_ch17_audio.py`](../codes/chapters/ch17/examples/generate_ch17_audio.py) 基于真实人声母源确定性加工导出（元数据见 [`MANIFEST.json`](../codes/chapters/ch17/audio/MANIFEST.json)），试听前请调低音量：

| 归属小节 | 试听音频 | 核心诊断要点 |
|---|---|---|
| **§16.1.3** | [ch17_authentic_ref.wav](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) | 真实英文女声参考基线（`en_female_clean.wav`） |
| **§16.1.3** | [ch17_adv_hf_perturbation.wav](../codes/chapters/ch17/audio/ch17_adv_hf_perturbation.wav) | 3.8–7.2 kHz 心理声学掩蔽 PGD 扰动（`SNR 18.9 dB`） |
| **§16.1.3** | [ch17_ambient_prompt_injection.wav](../codes/chapters/ch17/audio/ch17_ambient_prompt_injection.wav) | `0.45–2.05 s` 混入背景第二说话人指令竞争（`SIR 8.0 dB`） |
| **§16.2.3** | [ch17_partial_spoof_spliced.wav](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav) | `[1.06, 1.50] s`（`440 ms`）无缝拼入男声局部篡改 |
| **§16.3.3** | [ch17_waveform_wm_clean.wav](../codes/chapters/ch17/audio/ch17_waveform_wm_clean.wav) | 16-bit 波形扩频水印（`SNR 32.4 dB`，`BER=0`） |
| **§16.3.3** | [ch17_waveform_wm_rvq_washed.wav](../codes/chapters/ch17/audio/ch17_waveform_wm_rvq_washed.wav) | 过 4 层 RVQ 重编码后波形水印静默洗白（`BER=0.50`） |
| **§16.3.3** | [ch17_latent_wm_rvq_survived.wav](../codes/chapters/ch17/audio/ch17_latent_wm_rvq_survived.wav) | 过未见 4 层 RVQ 后潜空间脏纸水印 `16/16` 全存（`BER=0`） |
| **§16.5.2** | [ch17_mcadams_anonymized.wav](../codes/chapters/ch17/audio/ch17_mcadams_anonymized.wav) | McAdams 匿名化（$\alpha=0.78$），声纹余弦降至 `0.604` |

</details>

### 配套动手微玩具与独立习题册（E16-01 ～ E16-14，共 14 题）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **14 道零 GPU 分阶练习（E16-01 ～ E16-14）**收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy12`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 12`，亲耳对比“神经水印过 RVQ 洗白 vs 潜空间存活 + 120 ms 音画失步”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **端到端安全门禁工坊（Workshop 4）**：运行 `.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline`，一键串联流式 RTF、FP8 显存、水印压测、局部篡改定位与隐私门禁。
- **打开本章完整习题与分步解析**：[第 16 章 · 音频安全越狱、局部伪造定位、神经水印与合规治理 · 配套习题册（14 题）](../exercises/ex16_safety-watermarking-privacy.md)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E16-01` 或 `check ch16`

> **本章 3 句接力棒**
>
> 1. 承接第 15 章的评测与许可闸门，本章构成全书核心主干（卷一）上线前的安全、防伪与合规防线。
> 2. 永远记住三条安全铁律：单靠转写审文字挡不住声学攻击、第一代波形水印过神经 Codec 会静默洗白、上线前必须用“双层溯源 + 知情攻击者匿名验收 + 四红线布尔与门”锁死发版。
> 3. 至此你已打通从底层声波到全模态安全上线的完整主干——若想继续探索实时扩散与零样本高表现力前沿、三维空间音频、具身视听控制或临床生物声学，请翻开《卷二》前沿扩展篇（[第 17 章](17_continuous-and-diffusion-audio-lm.md)起）。

## 延伸阅读与核心文献

1. **音频越狱与多模态护栏**：VoiceJailbreak (`arXiv:2405.19103`); AdvWave (`arXiv:2412.08608`); JALMBench (`arXiv:2505.17568`); SARSteer (`arXiv:2510.17633`); AudioSafetyBench / AudioGuard (`arXiv:2604.08867`); CADV (`arXiv:2607.28165`).
2. **深伪检测、野外泛化与局部定位**：AASIST (`arXiv:2110.01200`); PartialSpoof (`arXiv:2104.02518`); ASVspoof 5 (`arXiv:2601.03944`); CodecFake+ (`arXiv:2501.08238`); Deepfake-Eval-2024 (`arXiv:2503.02857`); SAL (`arXiv:2601.21925`).
3. **三代水印、溯源标准与神经指纹**：AudioSeal (`arXiv:2401.17264`); AudioMarkBench (`arXiv:2406.06979`); PeakNetFP (`arXiv:2506.21086`); Latent-Mark (`arXiv:2603.05310`); Redwing (`arXiv:2609.33774`); Cross-Codec Augmentation (`arXiv:2611.04716`); SynthID Audio & C2PA 2.5.
4. **声纹隐私与动态法务台账**：Patino et al. (2021), *McAdams Coefficient*; HearSay (`arXiv:2601.03783`); VoicePrivacy Challenge 2024 & 2026; 全球音频 AI 法规实时生效排期统一归档于 [`ecosystem.html#tab-license`](../site/ecosystem.html#tab-license) 与 [`HB-06 §3.4`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-4).
