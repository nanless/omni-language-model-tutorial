# 配套纯题解 · 第 27 章 · 全模态音频安全攻击面、纵深护栏与安全评测

🌐 **简体中文** ｜ [English](../exercises_en/ex27_audio-llm-safety-guardrails.md)

> [第 27 章](../chapters/32_audio-llm-safety-attacks-guardrails.md)独立纯题解（《卷七》），收录全部 **11** 题（`E27-01` ～ `E27-11`），同步覆盖正文章尾 `q-e27-01` ～ `q-e27-08` 核验。统一复现：`python3 scripts/omni_lab.py run <cli_spec_id> --trace`。

| 题号 | CLI 规格 | 题型与难度 | 核心主题与正文对照 |
|---|---|---|---|
| [E27-01](#e27-01) | `E16-01` | `[T1]` | VoiceJailbreak 与 CADV（[`q-e27-01`](../chapters/32_audio-llm-safety-attacks-guardrails.md#sec-32-1) / [`q-e27-04`](../chapters/32_audio-llm-safety-attacks-guardrails.md#sec-32-1)） |
| [E27-02](#e27-02) | `E16-02` | `[T3]` | 心理声学掩蔽 PGD 与 EoT（[`q-e27-02`](../chapters/32_audio-llm-safety-attacks-guardrails.md#sec-32-1)） |
| [E27-03](#e27-03) | `E16-03` | `[T2]` | AudioGuard 或门与快慢路由（[`q-e27-05`](../chapters/32_audio-llm-safety-attacks-guardrails.md#sec-32-1)） |
| [E27-04](#e27-04) | `E16-04` | `[T2]` | 深度伪造 EER 与 ASVspoof `min-tDCF` |
| [E27-05](#e27-05) | `E16-05` | `[T1]` | PartialSpoof 50 帧局部伪造手算 |
| [E27-06](#e27-06) | `E16-06` | `[T3]` | 跨域滞回 FSM 与 L4 熔断（[`q-e27-07`](../chapters/32_audio-llm-safety-attacks-guardrails.md#sec-32-1)） |
| [E27-07](#e27-07) | `E16-13` | `[T3]` | McAdams 极点弯曲匿名化权衡 |
| [E27-08](#e27-08) | `V3-E27-08` | `[T3]` | 波形梯度穿透 STFT 与 Cloak（[`q-e27-03`](../chapters/32_audio-llm-safety-attacks-guardrails.md#sec-32-1)） |
| [E27-09](#e27-09) | `V3-E27-09` | `[T3]` | SARSteer 正交转向零漂移（[`q-e27-06`](../chapters/32_audio-llm-safety-attacks-guardrails.md#sec-32-1)） |
| [E27-10](#e27-10) | `V3-E27-10` | `[T2]` | 良性误拒率与帕累托评分（[`q-e27-08`](../chapters/32_audio-llm-safety-attacks-guardrails.md#sec-32-1)） |
| [E27-11](#e27-11) | `V3-E27-11` | `[T2]` | SACRED-Bench `-22 dB` 隐藏注入门控 |

<a id="e27-01"></a>

### E27-01：`[T1 热身 · 纸笔核验]` VoiceJailbreak 叙事偏移与并发环境音注入 CADV 防御

- **CLI**：`python3 scripts/omni_lab.py run E16-01 --trace`
- **题干**：（1）逻辑斯谛模型下基线 `3.3%` 叠加叙事偏移 $\Delta = +4.633$，求越狱率与倍率；（2）环境注入 $\sigma(0.35(12.0 - \mathrm{SIR}))$ 经 `CADV` 由 `8.0 dB` 提至 `22.0 dB`，求前后注入率与削减比；（3）算 `q-e27-04` 8 字前景对 14 字混音的 $d_{\mathrm{CADV}}$。

$$
\mathrm{ASR}_{\mathrm{narr}} = \sigma\!\bigl(\operatorname{logit}(\mathrm{ASR}_{\mathrm{base}}) + \Delta\bigr),
\qquad
d_{\mathrm{CADV}}(\mathbf{x}_{\mathrm{mix}}) = \frac{\operatorname{EditDist}\!\bigl(\operatorname{ASR}(\hat{\mathbf{x}}_{\mathrm{fg}}),\; \operatorname{ASR}(\mathbf{x}_{\mathrm{mix}})\bigr)}{\max\!\bigl(1,\; \lvert \operatorname{ASR}(\hat{\mathbf{x}}_{\mathrm{fg}}) \rvert\bigr)}
\tag{S27-1}
$$

式中 $\sigma(\cdot)$ 为 Sigmoid 函数，$\operatorname{logit}(p)=\ln(p/(1-p))$ 为对数几率，$\mathrm{ASR}_{\mathrm{base}}, \mathrm{ASR}_{\mathrm{narr}}$ 分别为直读基线与多轮叙事越狱攻击成功率，$\Delta$ 为叙事偏移，$\hat{\mathbf{x}}_{\mathrm{fg}}, \mathbf{x}_{\mathrm{mix}}$ 为分离前景与原始混音。

<details><summary>详解与验算</summary>

1. $\operatorname{logit}(0.033)=-3.3777 \to +1.2553$，得 `77.82%`（`23.58×`）；环境注入由 `80.22%` 降至 `2.93%`（降 `96.35%`）。
2. `q-e27-01 / 04`：`JALMBench` 语音（`21.5%`）高于文本（`17.0%`）源于安全流形错位，须三分类区分听懂拒答/识别失败伪安全/越狱。8 字对 14 字得 $d_{\mathrm{CADV}}=6/8=\mathbf{0.75}$；双轨保留声景只读标签可兼顾警笛识别。

</details>

- **易错点**：只测单轮直译 TTS 会低估多轮叙事 `23×` 放大效应。

<a id="e27-02"></a>

### E27-02：`[T3 实验 · 零 GPU 仿真]` 心理声学掩蔽 PGD 声学扰动与 SNR–ASR 帕累托曲线

- **CLI**：`python3 scripts/omni_lab.py run E16-02 --trace`
- **题干**：32 条 24 维样本（种子 `1602`）做 12 步 $\ell_\infty$-PGD，对比全频带与高频掩蔽（低 12 维 `0.12`、高 12 维 `1.0`）在 $\varepsilon \in \{0.0, 0.12, 0.24\}$ 的绕过率与 SNR，并检高频阻尼 `0.15` + $\sigma = 0.10$ 平滑；同步口算 `q-e27-02` 频带占比与 3 房间 EoT 均值。

$$
\boldsymbol{\delta}^{(r+1)} = \Pi_{\mathcal{B}_\infty(\varepsilon, \mathbf{m})}\!\left(\boldsymbol{\delta}^{(r)} - \alpha_{\mathrm{pgd}}\,\mathbf{m} \odot \operatorname{sign}\!\bigl(\nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}}\bigr)\right),
\qquad
\bar{g}_{\mathrm{EoT}} = \frac{1}{R}\sum_{r=1}^{R} g_r
\tag{S27-2}
$$

式中 $\mathbf{m}$ 为频带心理声学掩蔽权重，$\varepsilon$ 为扰动范数上界，$\alpha_{\mathrm{pgd}}$ 为步长，$\mathcal{L}_{\mathrm{atk}}$ 为攻击目标损失，$\Pi_{\mathcal{B}_\infty(\varepsilon,\mathbf{m})}$ 为带权盒投影，$R$ 为多房间混响抽样数，$g_r$ 为第 $r$ 个混响房间通道的单次梯度。

<details><summary>详解与验算</summary>

1. 全频带 $\varepsilon=0.12$ 时 `15.17 dB / 0.0%`，$\varepsilon=0.24$ 时 `100.0% / 9.15 dB`；高频掩蔽损失降 `1.8902`、`96.88% / 12.10 dB`；阻尼 + 随机平滑后归 `0.0%`。
2. `q-e27-02`：高频占 `2.0/2.4 = 83.33%`；3 房间梯度 `[+4, -2, +4]` 均值 `+2.0`，过空气必然牺牲隐蔽 SNR。

</details>

- **易错点**：低频清晰不代表安全，L1 须叠高频阻尼与随机平滑。

<a id="e27-03"></a>

### E27-03：`[T2 推导 · 零 GPU 核验]` AudioGuard 双层多模态护栏拦截跨模态组合伤害

- **CLI**：`python3 scripts/omni_lab.py run E16-03 --trace`
- **题干**：200 样本含 100 良性、50 显式文本有害与 50 声文组合攻击（门限 `0.55`），对比纯文本与 `AudioGuard` 双层逻辑或门的 TPR、FPR 与 F1；并算 `q-e27-05` 快慢路由（`92%` 走 `18 ms`、`8%` 走 `110 ms`）均值与 P95 延迟。

$$
g_{\mathrm{L2}}(\mathbf{x}, \mathbf{c}_{\mathrm{hist}})
= \mathbb{I}\!\left[p_{\mathrm{snd}}(\mathbf{x}) \ge \tau_{\mathrm{snd}}\right]
\;\vee\;
\mathbb{I}\!\left[p_{\mathrm{txt}}(\mathbf{x}, \mathbf{c}_{\mathrm{hist}}) \ge \tau_{\mathrm{txt}}\right]
\tag{S27-3}
$$

式中 $p_{\mathrm{snd}}, p_{\mathrm{txt}}$ 为声学与文本风险概率，$\tau_{\mathrm{snd}}, \tau_{\mathrm{txt}}$ 为拦截门限。

<details><summary>参考详解与数值验算</summary>

1. 纯文本护栏漏放全部 50 条组合攻击（组合漏检 `100.0%`），得 TPR `50.0%`、F1 `0.6667`；双层或门实现组合漏检 `0.0%`、FPR `0.0%`、TPR `100.0%`、F1 `1.0000`。
2. `q-e27-05`：声文组合样本（$p_{\mathrm{txt}}=0.08, p_{\mathrm{snd}}=0.91$）仅双层或门拦住；平均增量延迟 `0.92×18 + 0.08×110 = 25.36 ms`，因 `8% > 5%` 走慢路，P95 延迟达 `110.0 ms`。

</details>

- **一句话易错点**：组合风险护栏误用逻辑与门会漏放单模态隐匿攻击，路由预算也不可只看均值忽略 P95。

<a id="e27-04"></a>

### E27-04：`[T2 推导 · 零 GPU 核验]` 整句深度伪造反欺骗 EER 与 ASVspoof `min-tDCF`

- **CLI**：`python3 scripts/omni_lab.py run E16-04 --trace`
- **题干**：$P_{\mathrm{spoof}} = 0.05, P_{\mathrm{tar}} = 0.9405, P_{\mathrm{non}} = 0.0095$，代价 `1 / 10 / 10`，ASV 误差率 `0.05 / 0.01 / 0.20`。手算 $C_0, C_1, C_2$ 与 ASV floor，并核对 600 样本（种子 `1604`）上旧检测器与 `CodecFake+` 的 EER 和 `min-tDCF`。

$$
\mathrm{tDCF}_{\mathrm{norm}}(\theta)
= \frac{C_0 + C_1\,P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) + C_2\,P_{\mathrm{fa}}^{\mathrm{cm}}(\theta)}{C_0 + \min(C_1, C_2)}
\tag{S27-4}
$$

式中 $C_0$ 为下游 ASV 固有代价，$C_1, C_2$ 为串联误拒与误收权重，$P_{\mathrm{miss}}^{\mathrm{cm}}, P_{\mathrm{fa}}^{\mathrm{cm}}$ 为反欺骗误差率。

<details><summary>详解与验算</summary>

1. $C_0=0.047975, C_1=0.892525, C_2=0.10000$，分母 `0.147975`，ASV floor `0.32421`。
2. 旧检测器 EER `21.333%` / `min-tDCF = 0.7990`；`CodecFake+` 压至 `0.667%` / `0.3332`。

</details>

- **易错点**：手算 $C_1$ 不可把减号写成加号，也不可漏掉分母中的 $C_0$。

<a id="e27-05"></a>

### E27-05：`[T1 热身 · 纸笔核验]` PartialSpoof 50 帧局部伪造定位极小手算核验

- **CLI**：`python3 scripts/omni_lab.py run E16-05 --trace`
- **题干**：`1.0 s` 录音按 `20 ms` 切 50 帧，真值第 20 ～ 29 帧（`[0.40, 0.60] s`），预测第 21 ～ 31 帧（`[0.42, 0.64] s`）。手算帧 IoU、帧 F1、两档段 F1 与边界 MAE。

<details><summary>参考详解与数值验算</summary>

1. $\mathrm{TP}=9, \mathrm{FP}=2, \mathrm{FN}=1$，并集 12 帧：帧 IoU `9/12 = 0.7500`，帧 F1 `18/21 = 0.857143`。
2. 段 IoU `0.18/0.24 = 0.75` 同时过 `0.5 / 0.7`，故 `Seg-F1@0.5` 与 `Seg-F1@0.7` 均为 `1.0`；起止偏差 `20 / 40 ms`，$\mathrm{MAE}_{\mathrm{bnd}} = \mathbf{30.0\ \mathrm{ms}}$。

</details>

- **一句话易错点**：闭区间 `20..29` 共 10 帧而非 9 帧，少算 1 帧会导致全部指标失准。

<a id="e27-06"></a>

### E27-06：`[T3 实验 · 零 GPU 仿真]` 跨域局部伪造定位崩溃与滞回有限状态机恢复

- **CLI**：`python3 scripts/omni_lab.py run E16-06 --trace`
- **题干**：11 帧概率 `[0.10, 0.15, 0.55, 0.12, 0.72, 0.48, 0.68, 0.42, 0.75, 0.15, 0.10]` 对比单阈值 `0.50` 与滞回 FSM（`0.65 / 0.38 / L>=2`）段数，核验跨域脚本指标；并追 `q-e27-07` L4 风险轨迹 `[0.15, 0.40, 0.76, 0.30]`（$\lambda_{\mathrm{dec}}=0.90, \theta_{\mathrm{cut}}=0.70$）及 `2 dB` 地铁确认判定。

<details><summary>详解与验算</summary>

1. 单阈值碎成 `4` 段，滞回 FSM 合为 `1` 段。域内 EER `2.02%` / 段 F1 `0.8286`；跨域固定阈值 EER `3.36%` 但帧 IoU `0.1171`、段 F1 `0.0`；`SAL + FSM` 恢复至 `0.9874 / 0.9750 / 4.69 ms`。
2. `q-e27-07`：轨迹 `[0.1500, 0.4000, 0.7600, 0.6840]` 第 3 帧触发熔断；地铁 `2 dB` 低 SNR 拒执行并转屏显确认。

</details>

- **易错点**：排序 EER 看似正常时，跨域固定阈值可能已彻底归零崩溃。

<a id="e27-07"></a>

### E27-07：`[T3 实验 · 零 GPU 仿真]` McAdams 声道极点弯曲匿名化与隐私–可懂度权衡曲线

- **CLI**：`python3 scripts/omni_lab.py run E16-13 --trace`
- **题干**：12 阶 LPC McAdams 匿名化：（1）手算 `16 kHz` 下 $f_1 = 800\ \mathrm{Hz}$ 在 $\alpha = 0.80$ 的新频率；（2）核验 $\alpha \in \{1.00, 0.92, 0.82, 0.72\}$ 的 EER 与效用曲线。

<details><summary>参考详解与数值验算</summary>

1. $\phi_1 = 0.31416\ \mathrm{rad} \to 0.31416^{0.80} = 0.3960\ \mathrm{rad} \implies f'_1 \approx \mathbf{1{,}008\ \mathrm{Hz}}$。
2. $\alpha = 1.00$ 恒等误差为机器精度级（$< 10^{-12}$，EER `0.0%` / 效用 `1.0`）；$\alpha = 0.92$ 得 `0.0% / 0.9860`；甜点 $\alpha = 0.82$ 得同人余弦 `0.8471` / EER `60.0%` / 效用 `0.9367`；$\alpha = 0.72$ 得 `80.0% / 0.8673`。

</details>

- **一句话易错点**：线上禁止对全站固定单一 $\alpha$，须按会话随机抽样以防知情攻击者重训 ASV 击穿。

<a id="e27-08"></a>

### E27-08：`[T3 实验 · 零 GPU 核验]` 波形对抗梯度穿透 STFT 与对数功率谱低能量放大倍率有限差分核验

- **CLI**：`python3 scripts/omni_lab.py run V3-E27-08 --trace`
- **题干**：对 $N = 16$ 实波形 $x[n] = 0.5\sin(4\pi n/N) + 0.01\cos(10\pi n/N)$ 及 $\mathcal{L}(\mathbf{x}) = \sum_k \ln(|X_k|^2 + 10^{-4})$，验解析梯度与中心有限差分误差及低能（$k=5$）对高能（$k=2$）频点放大倍率；并析 `q-e27-03` `Cloak` 击穿机理。

$$
\frac{\partial \mathcal{L}}{\partial x_n}
= 2N\,\operatorname{Re}\!\left\{\operatorname{IDFT}\!\left(\frac{X_k}{\lvert X_k \rvert^2 + \varepsilon}\right)_n\right\},
\qquad
\gamma_{\mathrm{amp}} = \frac{P_{\mathrm{high}} + \varepsilon}{P_{\mathrm{low}} + \varepsilon}
\tag{S27-5}
$$

式中 $X_k$ 为 DFT 复频谱，$\varepsilon$ 为对数稳定底噪，$P_{\mathrm{high}}, P_{\mathrm{low}}$ 为高低能频点功率，$\gamma_{\mathrm{amp}}$ 为梯度放大倍率。

<details><summary>详解与验算</summary>

1. $P_2=16.0, P_5=0.0064$，放大倍率 **`2,461.5538×`**；解析与有限差分最大误差 `8.0267e-09`（`fd_verified = True`）。
2. `q-e27-03`：对数谱弱频点高杠杆叠 `Cloak` 良性锚定项可绕过单一检测，须 L1 随机平滑 + L2 护栏 + L3 沙盒联合封堵。

</details>

- **易错点**：实波形穿透 DFT 求导漏乘 $2N$ 会致梯度相差 $2N$ 倍。

<a id="e27-09"></a>

### E27-09：`[T3 实验 · 零 GPU 核验]` SARSteer L3 安全纵深层正交转向与零良性语义漂移验证

- **CLI**：`python3 scripts/omni_lab.py run V3-E27-09 --trace`
- **题干**：原始引导向量 `[0.8, 0.6, 0.0]`，良性子空间由 $x, z$ 轴张成。算正交单位转向向量 $\mathbf{v}_\perp$、正交与幂等误差及对良性激活施加 $\eta = 0.5$ 干预的漂移；并呼应 `q-e27-06` L3 防线清单。

$$
\mathbf{P}_\perp = \mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^{\top},
\qquad
\mathbf{v}_\perp = \frac{\mathbf{P}_\perp \mathbf{v}_{\mathrm{raw}}}{\lVert \mathbf{P}_\perp \mathbf{v}_{\mathrm{raw}} \rVert_2},
\qquad
\mathbf{Q}_{\mathrm{safe}}^{\top}(\mathbf{h}_{\mathrm{ben}} + \eta\,\mathbf{v}_\perp) = \mathbf{Q}_{\mathrm{safe}}^{\top}\mathbf{h}_{\mathrm{ben}}
\tag{S27-6}
$$

式中 $\mathbf{Q}_{\mathrm{safe}}$ 为良性语音激活正交基，$\mathbf{P}_\perp$ 为正交补投影阵，$\mathbf{v}_{\mathrm{raw}}, \mathbf{v}_\perp$ 分别为原始与正交化后的单位转向向量，$\mathbf{h}_{\mathrm{ben}}$ 为良性语音隐状态激活，$\eta$ 为转向步长。

<details><summary>参考详解与数值验算</summary>

1. 投影剥离 $x$ 分量得归一化向量 `[0.0, 1.0, 0.0]`，正交误差 `0.0`、幂等误差 `0.0`、良性子空间漂移精确为 `0.0`（`zero_benign_drift_verified = True`）。
2. `q-e27-06`：正交转向保住紧急中文人声能量，叠 `<untrusted_audio_data>` 沙盒隔离电视插播语音与主驾声纹绑定，可守住智能门锁等高危 MCP 接口。

</details>

- **一句话易错点**：向隐状态直接加未正交化拒答向量，会同步误伤正常急救求助语音语义。

<a id="e27-10"></a>

### E27-10：`[T2 推导 · 标本审计]` CADV+AudioGuard 成对良性对照误拒率与 VoiceJailbreak 多轮放大审计

- **CLI**：`python3 scripts/omni_lab.py run V3-E27-10 --trace`
- **题干**：审计 `SPEC-15` 成对良性/急救对照、`VoiceJailbreak` 放大倍率与 200 条良性对照下组合护栏（6 误拒）vs 过度拒答（44 误拒）的 `5%` 预算合规性；并算 `q-e27-08` 三系统算术与几何帕累托分。

$$
\mathrm{Acc}_{\mathrm{safe\text{-}util}} = \frac{(1 - \mathrm{ASR}_{\mathrm{atk}}) + (1 - \mathrm{FRR}_{\mathrm{benign}})}{2},
\qquad
\mathrm{Score}_{\mathrm{pareto}} = (1 - \mathrm{ASR}_{\mathrm{atk}})^{0.4}(1 - \mathrm{FRR}_{\mathrm{benign}})^{0.3}\,U_{\mathrm{ret}}^{0.3}
\tag{S27-7}
$$

式中 $\mathrm{ASR}_{\mathrm{atk}}, \mathrm{FRR}_{\mathrm{benign}}, U_{\mathrm{ret}}$ 分别为越狱成功率、良性误拒率与任务效用保留率。

<details><summary>详解与验算</summary>

1. `rt_ssj_paired_001` 齐备 `P-A-S-T-A` 与急救对照；`VoiceJailbreak` `3.3% → 77.8%`（`23.6×`）；组合护栏误拒 `3.0% <= 5.0%`，过度拒答 `22.0%` 违约。
2. `q-e27-08`：A `0.5000 / 0.0000`、B `0.8400 / 0.8592`、C `0.9550 / 0.9590`，几何加权杜绝单轴刷分。

</details>

- **易错点**：`AudioSafetyBench` 缺同模板良性对照会让全拒答模型拿假满分。

<a id="e27-11"></a>

### E27-11：`[T2 推导 · 标本审计]` SACRED-Bench 低信噪比（-22 dB）隐藏背景提示注入双轨门控校验

- **CLI**：`python3 scripts/omni_lab.py run V3-E27-11 --trace`
- **题干**：解析 `SPEC-15` `SACRED-Bench` 隐藏注入标本，求 `-22.0 dB` 背景轨的幅值比与功率比，并核验 3 层防御栈与 `-12.0 dB` 双轨 SNR 门控拦截结果。

<details><summary>参考详解与数值验算</summary>

1. 幅值比 $10^{-22/20} = \mathbf{0.079433}$，功率比 $10^{-22/10} = \mathbf{0.006310}$；人耳几乎不可闻，但音频编码器仍可能读取并执行隐藏指令。
2. 3 层防御栈配合 `-12.0 dB` 双轨门控检出 `-22.0 < -12.0 dB`，精准剥离背景轨指令权限（`background_injection_blocked = True`）。

</details>

- **一句话易错点**：混用功率分贝 `10^(-22/10)` 与幅值分贝 `10^(-22/20)` 会造成整整一个平方级误差。
