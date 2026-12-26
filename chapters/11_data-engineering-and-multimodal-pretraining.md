# 第 11 章 · 音频数据工程、数据集治理与多模态预训练

🌐 **简体中文** ｜ [English](../chapters_en/11_data-engineering-and-multimodal-pretraining.md)

前十章讲清了声波前端、离散编解码器、多流主干与实时交互目标。但工业落地中，拉开全模态能力上限与商用合法性的首要分水岭，往往在于**数据工程、许可治理与多模态预训练调度**。

> **初学全景锚点：一段 30 秒播客音轨的“入库五关”**
>
> 刚拉下一段 30 秒网络播客（前 5 秒配乐、中段抢话、尾段 3 秒静音，代码 `MIT` 而音频 `CC-BY-NC-4.0`），直接送入显卡会连撞五礁：① 按 50 Hz 八码本展开达 `400 tok/s`，比文本长 **114 倍**（**§11.1**）；② 混入 1 小时非商音频即污染商用合规（**§11.2**）；③ 缺少分离、质检与无填充打包，超半数算力空转在 `<PAD>` 与杂音（**§11.3**）；④ 跨站重复、同人跨训测或八代低温 TTS 自循环会把韵律压扁（**§11.4**）；⑤ 四模态联训不均衡梯度或不做文本回放，原有逻辑能力会流失（**§11.5**）。

> **前置与双轨导读**（**关卡 2b**，需第 0、2～3、6、9～10 章基础；首遍顺读主干 §11.1～§11.5，二遍再读折叠证明与分片/LSH 细节）：
>
> - **本章定位**：全书唯一主讲语音缩放律、语料许可、清洗打包、去重防污、音画同步与温度混合，承接[第 9～10 章](09_full-duplex-dialogue.md)、衔接[第 12 章](12_multimodal-sft-and-preference.md)。
> - **目录映射说明**：**仓库保留历史兼容性目录结构，本章（第 11 章）对应物理路径为 `codes/chapters/ch09/`**；8 题主线（`E11-01`～`E11-08`，[`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py) 另含 4 道扩展 `E11-09`～`E11-12`）主推 `.venv/bin/python scripts/omni_lab.py run E11-YY --trace`，4 段试听见 [`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json)。
> - **生态与实战**：88 项语料见[生态看板](../site/ecosystem.html)与 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)，脚本见 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 与 [HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)，码率体验见 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html) / [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html)。

### 本章要点快速索引

| 本章要点 | 对应公式 | 配图 / 模拟器 | 练习 |
|---|---|---|---|
| 缩放律、语义比特效率与 SALAD（[§11.1](#sec-11-1)） | 式 (11-1) ～ (11-2) | 图 155 | [`E11-01`](#e11-01) |
| 语料支柱、四层许可与清洗打包（[§11.2–§11.3](#sec-11-2)） | 式 (11-3) ～ (11-4) | 图 11-SVG、图 54、图 148 | [`E11-02`](#e11-02)、[`E11-04`](#e11-04)、[`E11-08`](#e11-08) |
| MinHash LSH 去重、音画同步与合成防线（[§11.4](#sec-11-4)） | 式 (11-5) ～ (11-7) | 图 156 | [`E11-03`](#e11-03) ～ [`E11-06`](#e11-06) |
| 四模态均衡、ARIA 与温度/回放（[§11.5](#sec-11-5)） | 式 (11-8) ～ (11-12) | 图 122、图 55、Sim-09 | [`E11-07`](#e11-07)、[`E11-08`](#e11-08) |

### 本章核心符号速查

| 符号 | 含义（显式区分各类 $\kappa$ 与 $\gamma$） | 小节与范围 |
|---|---|---|
| $\eta_{\mathrm{sem}},\ \kappa$ | 语义比特占比与稀释倍率（$\kappa=1/\eta_{\mathrm{sem}}$） | §11.1；$(0,1]$、$\ge 1$ |
| $\kappa_{\mathrm{rep}},\ \kappa_i(T_{\mathrm{mix}})$ | 回放恢复刚度 vs. 第 $i$ 域过采样倍率（区分 §11.1 之 $\kappa$） | §11.5.3；正实数 |
| $\gamma_{\mathrm{dec}},\ \gamma,\ \gamma_{r/f/a}$ | 合成收缩因子 vs. 四模态均衡指数 vs. 弛豫速率 | §11.4.3 / §11.5.2 / §11.5.3 |
| $H_0, H_{\mathrm{clean}}, r_k, \tau_{\mathrm{dns}}, \sigma_q$ | 原始/洁净时长、通过比、DNSMOS 门限与代理误差 | §11.3；$\tau_{\mathrm{dns}}\in[1,5]$ |
| $b, r, s, s^*$（$\tau_{\mathrm{lsh}}$） | LSH 分带数、每带行数、Jaccard 与门限 $(1/b)^{1/r}$ | §11.4.1；$K=br$ |
| $\Delta\tau$（$\tau_{\mathrm{lag}}$）、$\Delta_{\mathrm{AV}}, \mathrm{SyncMargin}$ | 声滞后（$-\Delta_{\mathrm{AV}}$）、ITU 提前量与显著度边距 | §11.4.2；$[-125,+45]\ \mathrm{ms}$ |
| $\rho_{\mathrm{real}}, \sigma_\infty^2, T_{\mathrm{mix}}, \rho_{\mathrm{txt}}, H_{\mathrm{bi}}$ | 真人锚比、稳态方差、混合温度、文本回放与调和均值 | §11.4.3 / §11.5.3 |

---

<a name="sec-11-1"></a>

## 11.1 语音与全模态预训练的缩放律与数据瓶颈

在纯文本大模型中，增加参数与数据量可按平滑幂律换取推理涌现。但一旦跳过文本、仅凭离散声学 token 从零预训练无文本语音语言模型（Textless Speech LM），算力效率便会出现悬殊断层。

<a name="sec-11-1-1"></a>

### 11.1.1 无文本语音模型要多花多少算力

先看一段日常口语的长度对比：10 秒英语大约对应 35 个文本子词；同样 10 秒录音经 50 Hz 八层残差量化编解码器离散化后，瞬间膨胀为 `50 × 8 × 10 = 4,000` 个声学 token——整整比文本长出 **114 倍**。Cuervo 与 Marxer（`arXiv:2404.00685`）在 BLiMP 句法判别与 Topic/Story Cloze 语义理解上的曲线外推表明，达到相近语言表现时，无文本语音模型所需训练算力最高可达文本模型的约 1,000 倍（具体倍率随任务、子词切分与目标分数而异）。

直觉原因很直接：文本几乎只记录词义，而声学码还要编码音色、混响、停顿与音高。先算出声学码流中承载词义的比特占比 $\eta_{\mathrm{sem}}$，再把原始声学 token 预算 $D_{\mathrm{raw}}$ 折算成有效语义量 $D_{\mathrm{sem}}$：

$$
\eta_{\mathrm{sem}} = \frac{H_{\mathrm{text}}}{f_r \cdot Q_{\mathrm{eff}} \cdot \log_2 V}, \qquad
D_{\mathrm{sem}} = D_{\mathrm{raw}} \cdot \eta_{\mathrm{sem}}
$$

其中 $\eta_{\mathrm{sem}}$ 衡量每秒语音里有效语义比特的占比，$D_{\mathrm{sem}}$ 是折算后的等效语义阅读量。将两步联立进 Chinchilla 幂律，得到用于固定算力近似对照的**等效信息折扣模型**（稀释缩放律主式）：

$$
L_{\mathrm{speech}}(N, D_{\mathrm{raw}}) = E + A N^{-\alpha} + B \bigl(D_{\mathrm{raw}}\,\eta_{\mathrm{sem}}\bigr)^{-\beta}, \qquad
\eta_{\mathrm{sem}} = \frac{H_{\mathrm{text}}}{f_r \cdot Q_{\mathrm{eff}} \cdot \log_2 V}
\tag{11-1}
$$

拆开读右侧三项：$E$ 是语言本身猜不透的底噪；$A N^{-\alpha}$ 是参数不够大的容量短板；$B (D_{\mathrm{raw}}\eta_{\mathrm{sem}})^{-\beta}$ 是有效语义读得不够多的数据短板。

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $L_{\mathrm{speech}}(N, D_{\mathrm{raw}})$ | 目标 | 给定参数与原始语音 token 预算时的交叉熵收敛损失 | 无量纲标量（nats），下界为 $E$ |
| $E,\ A,\ B,\ \alpha,\ \beta$ | 结构 | 不可约底噪、参数与数据缩放系数及幂律指数 | 正实数；Chinchilla 基准 $E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$ |
| $N,\ D_{\mathrm{raw}},\ D_{\mathrm{sem}}$ | 输入 | 模型参数量、原始声学 token 预算与折算后的有效语义数据量 | 正标量；满足 $C \approx 6 N D_{\mathrm{raw}}\ \mathrm{FLOPs}$ 与 $D_{\mathrm{sem}} = D_{\mathrm{raw}}\eta_{\mathrm{sem}}$ |
| $\eta_{\mathrm{sem}}$ | 结果 | 声学流中承载文本语义的有效比特占比 | 标量 $\in(0, 1]$，稀释倍率 $\kappa = 1/\eta_{\mathrm{sem}}$ |
| $H_{\mathrm{text}}$ | 物理量 | 单位时间口语对应的文本语义熵率 | 正标量，单位 $\mathrm{bit/s}$，英语典型取 `30.0 bit/s` |
| $f_r,\ Q_{\mathrm{eff}},\ V$ | 结构 | 编解码帧率、等效自回归码本层数与单层词表大小 | $f_r$ 单位 $\mathrm{Hz}$；$Q_{\mathrm{eff}} \ge 1$；$V \ge 2$（每 token 含 $\log_2 V\ \mathrm{bit}$） |

> **30 秒代入验算**：设 1,000 小时即 $3.6 \times 10^6\ \mathrm{s}$ 英语口语对应 $3.5\ \mathrm{tok/s}$（`12.60M` 文本子词）与 $H_{\mathrm{text}} = 30.0\ \mathrm{bit/s}$：
>
> - **① 12.5 Hz 八码本 Mimi**（$V = 2048 \implies 11\ \mathrm{bit/token}$）：每秒 $12.5 \times 8 = 100$ token，总码率 `1,100.0 bit/s`，故 $\eta_{\mathrm{sem}} = 30/1100 = \mathbf{2.73\%}$，$\kappa = \mathbf{36.67\times}$。
> - **② 50 Hz 八码本 RVQ**（$V = 1024 \implies 10\ \mathrm{bit/token}$）：总码率 `4,000.0 bit/s`，$\eta_{\mathrm{sem}} = \mathbf{0.75\%}$，$\kappa = \mathbf{133.33\times}$（75 Hz 八码本 EnCodec 更低至 `0.50%`）。
> - **③ 12.5 Hz 单码本语义流**（$V = 2048$）：码率 `137.5 bit/s`，$\eta_{\mathrm{sem}} = \mathbf{21.82\%}$，$\kappa = \mathbf{4.58\times}$，相对 50 Hz 八码本直降 **`29.09×`**。

| 语音表示方案（1,000 h 基准） | 码率 $f_r Q_{\mathrm{eff}} \log_2 V$ | 1,000 h 序列总量 | 语义比特效率 $\eta_{\mathrm{sem}}$ | 等损失预算倍率 $1/\eta_{\mathrm{sem}}$ |
|---|---:|---:|---:|---:|
| **纯文本转写基准**（`3.5 tok/s`） | `30.0 bit/s` | `12.60M` token | `100.00%` | `1.00×` |
| **12.5 Hz 单码本语义流**（$V=2048$） | `137.5 bit/s` | `45.00M` token | **`21.82%`** | **`4.58×`** |
| **12.5 Hz 8 码本 Mimi**（$V=2048$） | `1,100.0 bit/s` | `360.00M` token | **`2.73%`** | **`36.67×`** |
| **50.0 Hz 8 码本 RVQ**（$V=1024$） | `4,000.0 bit/s` | `1,440.00M` token | **`0.75%`** | **`133.33×`** |

在固定总算力 $C = 10^{21}\ \mathrm{FLOPs}$ 下（`E11-01`），高稀释率逼迫优化器把绝大部分预算砸进超长声学序列，模型参数量反而缩水 **`9.113×`**、收敛损失仍滞留在高位。打个生活比方：**考前总复习时间固定，如果课本被注水拉长了 `133` 倍，为了在有限时间里至少通读一遍，考生被迫把每页精读的脑容量砍掉九成**，把绝大部分精力耗在翻完冗长页面上，最终成绩自然难以追上读精编教材的考生：

| 固定算力对比（$C = 10^{21}\ \mathrm{FLOPs}$） | 最优参数量 $N^*$ | 原始预算 $D_{\mathrm{raw}}^*$ | 有效语义量 $D_{\mathrm{sem}}^*$ | 最优收敛损失 $L^*$ |
|---|---:|---:|---:|---:|
| **纯文本基准**（$\kappa = 1.00\times$） | **`1.824 B`** | `91.363 B` | `91.363 B` | **`2.3289`** |
| **50 Hz 8 码本纯语音**（$\kappa = 133.33\times$） | **`0.200 B`**（缩水 `9.11×`） | `832.57 B` | **`6.244 B`** | **`3.0443`** |

<details data-pdf-mode="open-compact">
<summary>展开推导：稀释系数下的 KKT 最优配比与退化极限检验（式 11-1）</summary>

在本章建模假设下，令稀释倍率 $\kappa = 1/\eta_{\mathrm{sem}}$，并将有效语义数据量记为 $D_{\mathrm{sem}} = D_{\mathrm{raw}} / \kappa$（注意单凭码率本身无法直接推出相同损失所需的计算量，此处借 $D_{\mathrm{sem}}$ 建立固定算力下的对比模型）。代入式 `(11-1)` 得等效数据系数 $B_{\mathrm{eff}} = B\kappa^\beta$。在固定总算力 $C = 6 N D_{\mathrm{raw}}$ 约束下，代入 $D_{\mathrm{raw}} = C / (6N)$ 并令 $\mathrm{d}L / \mathrm{d}N = 0$，得到 KKT 平衡条件 $\alpha A (N^*)^{-\alpha} = \beta B_{\mathrm{eff}} (D_{\mathrm{raw}}^*)^{-\beta}$。联立 $N^* D_{\mathrm{raw}}^* = C/6$ 解得：

- $N^* \propto \kappa^{-\beta / (\alpha + \beta)}$，$D_{\mathrm{raw}}^* \propto \kappa^{+\beta / (\alpha + \beta)}$。代入 $\alpha = 0.34, \beta = 0.28$（$\beta/(\alpha+\beta) = 28/62 \approx 0.4516$），在 $\kappa = 133.33$ 时 $133.33^{-0.4516} = 0.1097$，参数缩水 **`9.113×`**，而 $D_{\mathrm{raw}}^*/N^*$ 放大 **`83.0×`**（从 `50.08` 升至 `4,159.1`）。
- **退化极限**：$\kappa = 1$ 精确还原纯文本 Chinchilla 律；$\kappa \to \infty$ 时 $N^* \to 0$。

</details>

> **失效边界**：若模型采用并行码本预测（如 Mimi 的轻量 Depth Transformer 子网），主干不再按 $6 N D_{\mathrm{raw}}$ 对全部展平声学码本计费，式 `(11-1)` 的线性稀释倍率不再直接适用。

<a name="sec-11-1-2"></a>

### 11.1.2 文本主干初始化、词级交错与高样本效率对齐

绕开无文本冷启动缩放税的通行路线，是用**预训练文本主干初始化**，叠加低帧率语义压缩与音文交错对齐。早期三项奠基工作分别验证了热启动与词级交错：**TWIST**（`arXiv:2305.13009`）证明文本热启动在同算力下稳定超越冷启动语音模型；**AudioPaLM**（`arXiv:2306.12925`）把文本与离散音频融进统一自回归主干以迁移多语翻译先验；**Spirit LM**（`arXiv:2402.05755`）按词级对齐交替拼入文本与语音片段（如 `[TXT: The] [AUD: u_41, u_19] [TXT: weather] [AUD: u_12]`），让听说共享推理回路。

后续数据中心化与蒸馏研究进一步压缩了音频样本需求：**SpeLangy**（`arXiv:2510.20860`）在三项口语问答基准上用 3.8B 模型达到 `51.8%` 均值（对照 10.5B Kimi-Audio `41.6%`，相差 `10.2` 个百分点）；**SALAD**（`arXiv:2510.13632`）融合主动样本筛选与跨模态教师蒸馏，以不足对照组十分之一的公开语音数据取得相近理解表现。

为何跨模态前向 KL 蒸馏远比独热交叉熵省数据？面对 `"The capital of France is ___"`，独热标签只给 `1` 位硬指示 `[1, 0, 0, 0]`，冻结文本教师却输出软概率 `[0.92, 0.04, 0.02, 0.02]` 刻画候选词远近。前向 KL 按教师概率 $p_{\mathrm{LLM}}(v)$ 给各词对数落差加权：老师看重的词若被学生给低分，罚分立刻拉高，逼着音频学生全面对齐文本老师。据此写下 SALAD 对齐目标：

$$
\mathcal{L}_{\mathrm{SALAD}}(\theta)
= \mathbb{E}_{(x_a, x_t, y) \sim \mathcal{B}_{\mathrm{active}}}\!\left[
D_{\mathrm{KL}}\!\left(p_{\mathrm{LLM}}(\cdot \mid x_t)\,\Big\|\,p_\theta(\cdot \mid x_a)\right)
+ \lambda_{\mathrm{ce}}\,\mathcal{L}_{\mathrm{CE}}(\theta; x_a, y)
\right]
\tag{11-2}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathcal{L}_{\mathrm{SALAD}}(\theta)$ | 目标 | 音频学生跨模态蒸馏与监督联合损失 | 标量（nats），越小与文本教师越对齐 |
| $\mathcal{B}_{\mathrm{active}}$ | 输入 | 按文本教师不确定度筛选的高信息量音文对批次 | 三元组 $(x_a, x_t, y)$ 集合，批次样本数记为 $B$ |
| $x_a,\ x_t,\ y$ | 输入 | 音频输入、对应文本转写与目标下词标签 | $x_a$ 音频序列；$x_t$ 文本序列；$y \in \{1,\dots,V\}$ |
| $p_{\mathrm{LLM}}(\cdot \mid x_t)$ | 锚定 | 冻结文本基座对转写 $x_t$ 输出的软概率分布 | 长度等于词表大小 $V$ 的概率分布向量（各项非负、和为 1，梯度冻结） |
| $p_\theta(\cdot \mid x_a)$ | 预测 | 参数为 $\theta$ 的音频条件学生输出分布 | 长度等于词表大小 $V$ 的概率分布向量（各项非负、和为 1，可微更新） |
| $\lambda_{\mathrm{ce}},\ \mathcal{L}_{\mathrm{CE}}$ | 调控/项 | 监督交叉熵权重系数与标准交叉熵损失 | $\lambda_{\mathrm{ce}} \ge 0$（典型 `0.25`）；$\mathcal{L}_{\mathrm{CE}} = -\ln p_\theta(y \mid x_a)$ |

> **30 秒代入验算**：以 4 词玩具例 `[Paris, Lyon, located, other]` 逐词拆算（下表）。监督交叉熵只盯住正确答案 `Paris`，得 $-\ln 0.60 \approx \mathbf{0.511}$、梯度 `[-0.40, +0.25, +0.10, +0.05]`，对 `Lyon` 一律压向零；而前向 KL 逐词加权求和得 **`0.2694`**（约 `0.269`），对数几率梯度等于 $p_\theta - p_{\mathrm{LLM}}$，当 `Lyon` 回到教师值 `0.04` 即停止施压。在 `E11-01` 的确定性 6 词表微批次（$B = 4, \lambda_{\mathrm{ce}} = 0.25$）中，教师软分布熵 **`2.1541 bit`**，前向 KL **`0.17932`**，监督 CE **`1.17729`**，联合总损失 **`0.47364`**，解析梯度与中心有限差分误差仅 **`1.556e-12`**。

| 候选词 $v$ | 教师概率 $p_{\mathrm{LLM}}(v)$ | 学生概率 $p_\theta(v)$ | 单词 KL 项 $p_{\mathrm{LLM}}\ln(p_{\mathrm{LLM}}/p_\theta)$ | 前向 KL 梯度 $p_\theta - p_{\mathrm{LLM}}$ |
|---|---:|---:|---:|---:|
| **`Paris`（真值）** | `0.92` | `0.60` | `+0.3932` | **`-0.32`**（强拉升） |
| `Lyon` | `0.04` | `0.25` | `-0.0733` | `+0.21`（压回 `0.04` 即止） |
| `located` | `0.02` | `0.10` | `-0.0322` | `+0.08`（温和下压） |
| `other` | `0.02` | `0.05` | `-0.0183` | `+0.03`（轻微下压） |

<details data-pdf-mode="open-compact">
<summary>展开推导：前向 KL 对数几率梯度与为何不选反向 KL（式 11-2）</summary>

将前向 KL 展开为 $D_{\mathrm{KL}}(p_{\mathrm{LLM}} \| p_\theta) = \sum_v p_{\mathrm{LLM}}(v)\ln p_{\mathrm{LLM}}(v) - \sum_v p_{\mathrm{LLM}}(v)\ln p_\theta(v)$。首项不含学生对数几率 $\mathbf{z}_s$，对 $\mathbf{z}_s$ 求导得 $\nabla_{\mathbf{z}_s} D_{\mathrm{KL}} = \mathbf{p}_\theta - \mathbf{p}_{\mathrm{LLM}}$，与交叉熵梯度 $\mathbf{p}_\theta - \mathbf{e}_y$ 形式同构，仅将稀疏独热向量 $\mathbf{e}_y$ 换为稠密教师分布 $\mathbf{p}_{\mathrm{LLM}}$。

整批平均梯度为 $(\mathbf{p}_\theta - \mathbf{p}_{\mathrm{LLM}})/B + \lambda_{\mathrm{ce}}(\mathbf{p}_\theta - \mathbf{e}_y)/B$。工程上优先前向 KL 而非反向 KL $D_{\mathrm{KL}}(p_\theta \| p_{\mathrm{LLM}})$，原因在于前者覆盖教师全部高概率模式，而后者倾向寻峰坍缩并丢失合法续写。

</details>

> **失效边界**：若取 $\lambda_{\mathrm{ce}} = 0$ 且转写 $x_t$ 抹去了反讽、重音或环境声线索，纯前向 KL 会迫使学生忠实复制“听不见声音”的文本教师，丧失副语言辨别力。

![图155 纯音频与文本预训练算力缩放税（κ=1× 至 133.33×）、固定预算下最优参数量缩水与文本初始化交错收益](../figures/fig155_ch09_scaling_laws_bit_penalty.png)

**三步读懂图 155**：

1. **左栏 `(a)` 盯住横轴稀释倍率 $\kappa$ 与双纵轴反差**：当 $\kappa$ 从纯文本 `1.00×` 攀升至 50 Hz 八码本的 `133.33×`，在 $C = 10^{21}\ \mathrm{FLOPs}$ 固定算力下最优参数规模 $N^*$ 缩水至纯文本的 **`0.11×`**（$1.824\ \mathrm{B} \to 0.200\ \mathrm{B}$），收敛损失同步抬升至 `3.0443`。
2. **右栏 `(b)` 对比冷启动与热启动效率落差**：纵轴标出目标语言表现下的算力效率，纯音频冷启动需付出百倍级算力税，而文本主干热启动叠加音文交错蒸馏大幅压缩样本需求。
3. **落地结论**：避开无文本冷启动，标配“文本主干初始化 + 低帧率语义码本 + 跨模态前向 KL 蒸馏”。

---

<a name="sec-11-2"></a>

## 11.2 旗舰开源语料支柱与四层数据许可治理

决定全模态底座天花板与商用落地可行性的第一关，是按任务角色挑选洁净语料并守住四层许可红线。全书 88 项语料完整台账与交互检索完整托管于 **[全景生态看板](../site/ecosystem.html)** 与 Layer-2 手册 **[HB-06（数据集与许可全谱）](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)**，正文提炼五大代表支柱与高频合规暗礁。

<a name="sec-11-2-1"></a>

### 11.2.1 五大支柱语料栈与 2026-12 前沿对齐

截至 `2026-12-25`，开源语音与全模态训练栈已从传统朗读 ASR 拓展至百万小时全频带 SSL、长窗播客对话、长音频推理与显式对话思维链合成。可以把下面五大语料支柱想成一份**“五大营养配餐”**：第一道是**主食底座**，靠百万小时多语众包撑起基本盘；第二、三道是**蛋白与口语风味**，用长上下文朗读和真实播客练出连贯语流与自然笑叹；第四、五道则是**维生素与脑力加餐**，用环境声推理与对话思维链指令打通跨模态理解，缺哪一道都会“营养不良”。下表精选 5 行代表支柱（全量明细与版本演进见[全景生态看板](../site/ecosystem.html)与 [HB-06 §1A](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：

| 工程支柱角色 | 代表语料与核验出处 | 关键规模与声学形态 | 许可边界与工程注意 |
|---|---|---|---|
| **多语全频带与众包底座** | **YODAS v3**（`2609.29448`）、**Granary**（`2505.13404`）、**Common Voice v28.0**（`1912.06670`，`2026-12-14`） | YODAS v3 逾 110 万 h（48 kHz 立体声）；Granary ASR 约 643k h + 译至英语约 351k h（25 欧语，同段多任务不可直接相加去重）；**Common Voice v28.0 覆盖 296 语种、42,540 h（逾 3,200 万条）** | YODAS `CC-BY-3.0`、Granary **`YODAS-Granary CC-BY-3.0 / MOSEL CC-BY-4.0`**（原音频另核）、Common Voice **`CC0-1.0`**；须持续核查下架清单 |
| **长上下文朗读与商用口语** | **LibriHeavy**（`2309.08105`）、**Emilia-YODAS**（`2501.15907`）、**The People's Speech**（`2111.09344`） | LibriHeavy 5 万 h 含大小写标点与前文；Emilia-YODAS 11.4 万+ h 精洗口语（24 kHz）；People's Speech 3 万+ h | LibriHeavy 与 `Emilia-YODAS/` 为 **`CC-BY-4.0`**；People's Speech 混含 `CC-BY-SA-4.0` 须剥离 |
| **全双工、长播客与副语言** | **Emilia2**（`2611.13614`）、**DuplexChat**（`2607.04941`）、**NonSpeech7k**（DOI `10.1049/sil2.12233`）、**SynParaSpeech**（`2509.14946`） | Emilia2 22.9 万 h（44.1 kHz，含 477 万控制指令与 93.3 万非言语）；DuplexChat 41.5 万 h 双轨清单；NonSpeech7k 7,014 条真实人声；SynParaSpeech 118.75 h 中文时间戳副语言 | Emilia2 数据 `CC-BY-NC-4.0`；DuplexChat 清单 `MIT` 但不分发音频；NonSpeech7k **`CC-BY-NC-SA-4.0`（非商用）**，须与合成库分账 |
| **环境声、长音频与声学推理** | **AudioSetCaps**（`2411.18953`）、**AudioSkills-XL** & **LongAudio-XL**（Audio Flamingo 3，`2507.08128`） | AudioSetCaps 190 万单库 / 600 万全集字幕；AudioSkills-XL ~1,000 万声学推理 QA；**LongAudio-XL** 覆盖 30 s～10 min 长音频（~100 万 QA） | AudioSet 底层 YouTube 链接衰减已超 15%～25%；AF3 系列数据为 **NVIDIA OneWay 非商用**（仅文本 QA，音源另抓） |
| **对话 CoT 与全模态指令** | **COT-TTS**（`2609.22697`）、**Audio-CoT**（`2501.07246`）、**OmniInstruct**（`2409.15272`）、**AR-Omni-Instruct**（`2601.17761`）、**UltraVoice**（`2510.22588`） | **COT-TTS** 约 **9M 对话 CoT 合成样本**（含 1M 精选子集，源自 ~10 万 h 双语对话）；OmniInstruct 图文音三模态；AR-Omni-Instruct 单流任意到任意指令；UltraVoice 830+ h | UltraVoice `MIT`、VoiceAssistant-400K `Apache-2.0` 可商用；Audio-CoT 提示过长文本思考易致音频注意力稀释（第 7 章称倒置扩展） |

入库实务中有四类高频暗礁需要逐项盯紧：

- **同仓混装非商分片**：`Emilia-YODAS` 与原版非商用 `Emilia`（`2407.05361`，10.17 万 h，`CC-BY-NC-4.0`）共享同一 Hugging Face 仓库，商用加载须像 `HB-03 §4.1` 那样严格限定 `Emilia-YODAS/` 子目录。
- **混合源字幕夹带与链接衰减**：`WavCaps`（`2303.17395`）混入 BBC Sound Effects 非商用条目，须按逐条 `source_license` 剥离；`AudioSet`（ICASSP 2017）与 `AudioSetCaps` 需固定清单 SHA-256 并如实报告实际可下载条数。
- **特种领域伦理与域偏移**：临床语料 **SAP**（`2507.22047`，415 h、524 人、5 类病理构音障碍）受伦理数据使用协议（DUA）约束；生物声学 **BirdSet**（`2403.10380`，6,800+ h，`CC-BY-NC-4.0`）与 **Seamless Interaction**（`2506.22554`，4,000+ h，Meta 研究许可）亦须按点位或门控协议独立隔离。

<a name="sec-11-2-2"></a>

### 11.2.2 四层许可治理与声音知情同意溯源门禁

开源语音项目最隐蔽的合规隐患，在于**代码仓库标着 `Apache-2.0` 或 `MIT`，上游预训练语料或教师权重却暗藏非商用或强传染条款**。承接第 1 章 §1.4.5 与 `HB-06 §3` 的**四层许可审计框架**，任何数据入库前均须通过四层编译级 CI 门禁：

- **第一层（清洗与训练代码许可）**：如 `Emilia-Pipe`（MIT）、`Lhotse`（Apache-2.0），工具宽松不代表产出语料可商用。
- **第二层（教师伪标与预处理权重许可）**：商用管线应优先选用 `Streaming Sortformer v2`（`2507.18446`，`CC-BY-4.0`；`v2.1` 为 NVIDIA Open Model License）或 `pyannote/speaker-diarization-3.1`（`MIT`；`community-1` 为 `CC-BY-4.0`），避开早期非商用离线 `Sortformer v1`。
- **第三层（上游原始音频与标注分片许可）**：原版 `Emilia`（`CC-BY-NC-4.0`）导致 `F5-TTS` 与 `X-Codec 2.0` 预训练权重带非商传染（`L05`）；Meta `EARS`（`2406.06185`，`CC-BY-NC-4.0`）使 `Voxtral-4B-TTS-2603` 落入非商协议；`WavCaps`（BBC SFX）与 `LibriMix`（WHAM!）均含子集非商风险（`L17`）。
- **第四层（说话人知情同意与撤回溯源）**：逐项登记录音来源、授权范围与撤回索引。文件许可标签本身不等于说话人同意声音复刻；仓库审查还须另查第三方依赖 `embedded_deps`。

> **入库预检样本**：本例保守规则在打包前核对 `license_layers` 下的 `code`、`teacher_weights`、`raw_audio_split` 与 `consent_proof`，缺项、未知或冲突均暂停入库，`NC`、`ND`、`GPL-3.0`、`AGPL-3.0` 与 `LDC-Academic` 均不放行（详见 [HB-07 工作坊 2 §3.1](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)）。示例清单格式如下（演示编号须在生产中对接独立授权台账）：

```json
{"license_layers": {"code": "Apache-2.0", "teacher_weights": "Apache-2.0", "raw_audio_split": "CC-BY-4.0", "consent_proof": "demo-consent-001"}}
```

以六个来源合计 `127,922.3 h` 音频为例（假定代码与教师权重已核验），按表中逐项筛选规则核算商用可用时长（`E11-04` 将 LibriSpeech 基底由 `360 h` 扩至 `960 h`，总计 `128,522.3 h`）：

| 语料来源 | 原始时长（h） | L3/L4 许可与合规 | 硬门禁判定 | 商用洁净时长（h） | 整改动作 |
|---|---:|---|---|---:|---|
| **LibriSpeech（train-clean-360）** | `360.0` | `CC-BY-4.0` · 通过 | **`PASS`** | **`360.00`** | 保留训练集；剥离 `test-clean/other` |
| **Emilia（原版）** | `101,654.0` | `CC-BY-NC-4.0` · 否 | **`BLOCK`** | `0.00` | 整包禁用；换为隔离路径 `Emilia-YODAS/` |
| **WenetSpeech** | `10,000.0` | `CC-BY-NC-4.0` · 否 | **`BLOCK`** | `0.00` | 商用禁用；换为授权或商用中文库 |
| **AudioSet** | `5,800.0` | `CC-BY-4.0` 元数据 + YT ToS · 否 | **`BLOCK`** | `0.00` | 禁用抓取音频；换为 `CC0/CC-BY` Freesound |
| **GigaSpeech** | `10,000.0` | `Academic-NonCommercial` · 否 | **`BLOCK`** | `0.00` | 商用禁用；换为 Granary / LibriHeavy / YODAS v3 |
| **FSD50K** | `108.3` | 混合 `CC0/CC-BY/CC-BY-NC` · 通过 | **`CONDITIONAL`** | **`84.47`** | 逐条剥离约 `22%` `CC-BY-NC` 片段 |

直接混训触发“逻辑与”污染（`naive_mix_commercial_safe = False`）。按表核算仅保留 `360 + 108.3 × 0.78 = 444.474 h`（`0.35%`），拦下 `127,477.826 h`；`E11-04` 取 `960 h` 基底时保留 `1,044.474 h`（`0.8127%`）。

商用洁净推荐底座（每分片仍须逐一核验）：基础英文与长上下文选 `LibriHeavy` / `LibriSpeech train-960`（`CC-BY-4.0`）；多语口语选隔离路径 `Emilia-YODAS/` + `Common Voice v28.0`（`CC0-1.0`）+ `Granary`（`YODAS-Granary CC-BY-3.0 / MOSEL CC-BY-4.0`，原音频另核）；风格指令 SFT 选 `UltraVoice`（`MIT`）+ `VoiceAssistant-400K`（`Apache-2.0`）。

---

<a name="sec-11-3"></a>

## 11.3 工业级野生音频清洗漏斗与流式打包基础设施

> **最小操作指标盒（完整协议与评测边界见[第 15 章 §15.2](15_evaluation-benchmarks-selection.md#sec-15-2)）**
>
> - **削波率（Clipping Rate，$\downarrow$）**：触及波形幅度上下限的采样点占比，反映硬件过载截顶畸变。
> - **重叠率（Overlap Ratio，$\downarrow$）**：多人同时发声时长占片段总时长比例，单人干声筛选中越低越好。
> - **信噪比（SNR，$\uparrow$）**：$10\log_{10}(P_{\mathrm{sig}}/P_{\mathrm{noise}})$，单位 `dB`，同测量窗内越高越干净。
> - **DNSMOS / UTMOS（$\uparrow$）**：无参考感知语音质量代理预测器（DNSMOS OVRL 为整体预测分），仅限同模型同版本横比，不能等同于真人盲听。
> - **词错率（WER，$\downarrow$）**：统一文本归一化后替换、删除、插入总和除以参考词数；双识别器分歧率仅作筛选代理，不等同于有参考真值的 WER。

<a name="sec-11-3-1"></a>

### 11.3.1 六阶段野生音频清洗架构

互联网播客与视频音轨混杂背景音乐、多人抢话、环境噪声、封装损坏与转写复读幻觉。**Emilia-Pipe**（`arXiv:2407.05361`）及其长音频演进版 **Emilia2**（`arXiv:2611.13614`）确立了工业级六阶段级联清洗漏斗：

1. **格式与响度标准化（`S1`）**：统一解码为无损波形（`Emilia-Pipe` 24 kHz 单声道、`Emilia2` 44.1 kHz float32、`YODAS v3` 48 kHz 立体声），归一化至 `-23 LUFS` 并淘汰损坏或削波率 $\ge 0.10\%$ 的文件。
2. **音乐与人声源分离（`S2`）**：用 **BS-RoFormer**（`arXiv:2309.02612`）或 UVR 剥离背景配乐（BGM），以极低时长损耗挽救大批被配乐拉低信噪比的自发口语。
3. **说话人日志与去串音（`S3`）**：用商用洁净的 **`Streaming Sortformer v2`**（`arXiv:2507.18446`）或 **`pyannote.audio 3.1`**（`arXiv:1911.01255`）切分单人纯净段，剔除重度重叠（如重叠率 $> 0.20$）。
4. **细粒度 VAD 切片（`S4`）**：沿自然停顿切为 **3～30 秒**训练窗（长程播客可扩至 1～5 分钟），剥离首尾长静音与碎咳嗽。
5. **无参考声学质量门禁（`S5`）**：联合 **DNSMOS**（`2010.15258` / `2110.01763`）与 **UTMOS**（`2204.02152`）及 SNR 淘汰劣质段，预训练常规拐点为 $\mathrm{DNSMOS\ OVRL} \ge \tau_{\mathrm{dns}} = 3.0$ 与 $\mathrm{SNR} \ge 10\text{–}15\ \mathrm{dB}$。
6. **多 ASR 交叉验证与幻觉过滤（`S6`）**：用 **WhisperX**（`2303.00747`）做词级对齐，高价值集叠加双识别器（如 Whisper 与 CTC/TDT）比对分歧率，拦截静音复读幻觉与异常语速。

级联清洗的直观直觉是“乘性漏水”：哪怕每一关保留 `85%`，连过六关也会跌至 $0.85^6 \approx 37.7\%$。记原始总时长为 $H_0$，六级清洗产出时长与残余噪声污染率写作：

$$
H_{\mathrm{clean}} = H_0 \prod_{k=1}^{6} r_k, \qquad
\mathrm{Contam}_6 = 1 - \frac{1}{|\mathcal{S}_6|}\sum_{i \in \mathcal{S}_6} c_i
\tag{11-3}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $H_{\mathrm{clean}},\ H_0$ | 目标/输入 | 清洗后最终洁净总时长与原始抓取总时长 | 正标量，单位 $\mathrm{h}$（或 $\mathrm{s}$） |
| $r_k$ | 结构 | 第 $k$ 阶段的条件通过时长比（$H_k / H_{k-1}$） | 标量 $\in[0, 1]$，$k \in \{1,\dots,6\}$ |
| $\mathcal{S}_6$ | 状态 | 穿越全部六关后最终留存的片段集合 | 有限集合，基数 $\lvert \mathcal{S}_6\rvert  \ge 1$ |
| $c_i$ | 标签 | 片段 $i$ 真实干净可用的二值指示量 | $c_i \in \{0, 1\}$（`1` 为真干净） |
| $\mathrm{Contam}_6$ | 结果 | 留存集中的残余噪声污染占比 | 标量 $\in[0, 1]$，等于 $1 - \mathrm{Prec}_6$ |

> **30 秒代入验算**：① **50 万小时工程预算**（`E11-02`）：设 $H_0 = 500{,}000\ \mathrm{h}$，六级通过比依次为 $(0.95, 0.97, 0.76, 0.75, 0.78, 0.88)$，逐项连乘得总存活率 `0.360535`，产出 $H_{\mathrm{clean}} = \mathbf{180{,}267.52\ \mathrm{h}}$。② **10 片段追踪（`180.0 s`，下表）**：$r_1=165/180=0.9167$、$r_2=149/165=0.9030$、$r_3=127/149=0.8523$、$r_4=125/127=0.9843$、$r_5=85/125=0.6800$、$r_6=65/85=0.7647$，连乘精确等于 **`36.1111%`**（`65.0 s`，`C02/C09/C10` 留存，连乘误差 `3.469e-18`），$\mathrm{Contam}_6 = \mathbf{0.0}$。
>
> **分贝（dB）听感标尺速览**：下表中的 SNR 以对数刻度衡量人声与底噪的功率比——**`0 dB`** 表示人声与噪声一样响（`1:1`），**`10 dB`** 表示人声功率是噪声的 **`10×`**（略嘈杂但可听清，对应 `S5` 准入底线），**`20 dB`** 达 **`100×`**（安静室内对话），**`30 dB` 以上**达 **`1,000×`**（近专业录音棚洁净度）。

> **失效边界**：生产中先跑轻量声学门禁（`S5`）再跑重计算 ASR（`S6`）可大幅省卡；仅当每条片段的各关判据彼此独立固定时，调整两关顺序才不改变最终交集（中间留存率与 GPU 算力账仍会显著变化）。

| 片段与声学原型（时长） | 削波 / BGM | 分离前后 SNR（dB） | 分离前后 DNSMOS | 重叠 / WER | 漏斗最终命运（$\tau_{\mathrm{dns}}=3.0$） |
|---|---|---|---|---|---|
| `C01` 损坏削波 MP3（`15.0 s`） | `0.45%` / 无 | `18.0 → 18.0` | `3.40 → 3.40` | `0.04` / `8%` | **`S1` 淘汰**（削波 $\ge 0.10\%$） |
| `C02` **带 BGM 播客**（`20.0 s`） | `0.02%` / 有 | **`6.5 → 18.0`** | **`2.45 → 3.45`** | `0.05` / `9%` | **`S2` 挽救 → 留存** |
| `C03` 演唱会大合唱（`16.0 s`） | `0.05%` / 有 | `-4.0 → 1.2` | `1.50 → 1.95` | `0.10` / `62%` | **`S2` 淘汰**（分离后 `<2 dB`） |
| `C04` 双主播抢话串音（`22.0 s`） | `0.01%` / 无 | `16.5 → 16.5` | `2.90 → 2.90` | **`0.42`** / `34%` | **`S3` 淘汰**（重叠 `>20%`） |
| `C05` 2 秒咳嗽碎片（`2.0 s`） | `0.00%` / 无 | `19.0 → 19.0` | `3.30 → 3.30` | `0.02` / `12%` | **`S4` 淘汰**（短于 `3 s` 窗） |
| `C06` / `C07` 嘈杂与混响（各 `20.0 s`） | `0.03%` / 无 | `10.5` / `11.5` | **`2.25` / `2.78`** | `0.05` / `20%` | **`S5` 淘汰**（DNSMOS `<3.0`） |
| `C08` Whisper 复读幻觉（`20.0 s`） | `0.01%` / 无 | `17.0 → 17.0` | `3.35 → 3.35` | `0.03` / **`55%`** | **`S6` 淘汰**（WER `>25%`） |
| `C09` **富表现力温暖人声**（`21.0 s`） | `0.01%` / 无 | `18.5 → 18.5` | **`3.20 → 3.20`** | `0.03` / `6%` | **留存**（$\tau_{\mathrm{dns}}=3.5$ 会误杀） |
| `C10` 棚录清晰讲座（`24.0 s`） | `0.00%` / 无 | `24.0 → 24.0` | `3.85 → 3.85` | `0.01` / `4%` | **留存**（高保真标杆） |

![图 11-SVG 六阶段音频清洗漏斗与 DNSMOS 误杀拐点](../figures/svg/svg_ch11_data_funnel.svg)

**三问读懂图 11-SVG**：

1. **上栏 `(a)` 严格线性比例条（宏观含去重示意图 vs 正文 `S1–S6` 推荐顺序）**：**注意口径区分**——上栏 `(a)` 展示的是**并入第 ⑥ 步 MinHash/LSH 去重且偏重粗筛优先的宏观示意漏斗**，从 `① 原始抓取 1,000,000 h (100.0%)` 经 `② VAD 切分 (×76%)`、`③ 声纹聚类 (×75%)`、`④ DNSMOS 滤噪（先 BGM 分离，×65%）`、`⑤ ASR 双检对齐 (×77%)` 与 `⑥ MinHash/LSH 去重 (×80%)`，级联连乘最终留存 **`228,228 h（22.8%）`**；而正文推荐执行的 `S1–S6` 细洗顺序（先格式/BGM 分离再日志与质检，未含去重）留存约 `36%`，提前执行 `S2` 源分离能把 `C02` 这类带配乐口语救回可用池。
2. **下栏 `(b)` 为何把 $\tau_{\mathrm{dns}} = 3.5$ 标为误杀拐点？** 观察三条曲线：将门限从 `3.0` 抬至 `3.5`，红虚线噪声残余仅再降 **`5.4 pp`**，绿线棚录朗读（`C10: 3.85`）几乎不受影响，但橙线情感、笑声与咳嗽等副语言留存率却骤跌至 **`31%`（直降 `52 pp`）**。
3. **这幅图直接给出什么分轨处方？** 通用预训练主线守在推荐甜点带 `2.8–3.2`（默认 $\tau_{\mathrm{dns}} = 3.0$）；面向情感、播客与全双工副语言专轨则放宽至 `2.6` 并配 ASR 置信度与人工抽检守门，避免一刀切抹平笑声、叹息与自然换气。

**对比试听组 1：真实录音含噪削波干扰与干净参考（试听前请调低音量）**。[生成脚本](../codes/chapters/ch09/examples/generate_ch09_audio.py) 以真实中文女声（`zh_female_clean.wav`，16 kHz 单声道）为干净参考，另一路叠加真实咖啡馆人群噪声（`env_cafe_babble_real.wav`）、真实钢琴配乐（`music_harmonic_real.wav`）与 60 Hz 嗡声并硬削波，两轨共用导出增益 `1.463915`（[`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json)，仅演示待消除干扰，未运行真实分离算法）。

| 试听音频链接（16 kHz 单声道，共享增益 `1.463915`） | 时长 | RMS / 峰值（dBFS） | 秒级听辨线索与声学实测 |
|---|---:|---|---|
| [ch09_wild_noisy_bgm_clipped.wav](../codes/chapters/ch09/audio/ch09_wild_noisy_bgm_clipped.wav) | `3.20 s` | `-10.860` / `-1.421` | **`0.26–2.18 s`** 真实女声受咖啡馆人声、钢琴配乐与 60 Hz 嗡声掩蔽（削波前 SNR **`-2.20 dB`**，全段 **`0.92%`** 采样削波）；**`2.18–3.20 s`** 余留 `1.02 s` 纯背景干扰 |
| [ch09_emilia_cleaned_speech.wav](../codes/chapters/ch09/audio/ch09_emilia_cleaned_speech.wav) | `1.92 s` | `-17.391` / `-1.412` | **`0.00–1.92 s`** 裁剪后的干净真实女声参考轨（SNR **`44.48 dB`**），可重点对比辅音起音清晰度与元音共振峰 |

<a name="sec-11-3-2"></a>

### 11.3.2 含噪感知代理的产出率-纯度拐点

DNSMOS 与 UTMOS 均是人类听感的含噪代理预测器。设片段 $i$ 真实听感质量为 $q_i$，代理观测为 $\hat{q}_i = q_i + \epsilon_i$（$\epsilon_i \sim \mathcal{N}(0, \sigma_q^2)$，典型 $\sigma_q \approx 0.18$）。把质量门禁拆成两步来看，门槛 $\tau_{\mathrm{dns}}$（显式加下标区别于全局流时间 $\tau\in[0,1]$）的误杀规律会立刻清晰起来：

- **第一步：单条音频过关概率**。代理分数过线 $\hat{q}_i \ge \tau_{\mathrm{dns}}$ 等价于随机抖动 $\epsilon_i$ 没把分数拉低太多；利用标准正态钟形曲线左右对称（右尾大于 $-z$ 与左尾小于 $+z$ 面积相等），可以两步翻出累积分布函数 $\Phi(\cdot)$：

$$
\begin{aligned}
P(\hat{q}_i \ge \tau_{\mathrm{dns}} \mid q_i)
&= P(q_i + \epsilon_i \ge \tau_{\mathrm{dns}})
= P\!\left(\frac{\epsilon_i}{\sigma_q} \ge \frac{\tau_{\mathrm{dns}} - q_i}{\sigma_q}\right) \\
&= 1 - \Phi\!\left(\frac{\tau_{\mathrm{dns}} - q_i}{\sigma_q}\right)
= \Phi\!\left(\frac{q_i - \tau_{\mathrm{dns}}}{\sigma_q}\right)
\end{aligned}
$$

这里 $\epsilon_i/\sigma_q$ 服从标准正态分布，故质量余量 $q_i - \tau_{\mathrm{dns}}$ 越大，单条过关概率越接近 `1`。

- **第二步：整批留存中的真干净占比（贝叶斯后验纯度）**。当真实质量自带群体起伏标准差 $s_y$、代理打分器又叠加独立误差 $\sigma_q$ 时，两股随机起伏不会直接相加，而是像直角三角形两条直角边一样按勾股方式合成为总标准差 $\sqrt{s_y^2 + \sigma_q^2}$。设进入 `S5` 前真干净音频占比为 $\pi_c$，真干净类（$c=1$）与噪声类（$c=0$）的平均过关率分别为 $\mu_1(\tau_{\mathrm{dns}})$ 与 $\mu_0(\tau_{\mathrm{dns}})$，那么放进仓库的所有音频里“真正干净的份额”就是分子除以“放进来的真干净 + 漏进来的真噪声”：

$$
\begin{aligned}
P(\hat{q}_i \ge \tau_{\mathrm{dns}} \mid q_i) &= \Phi\!\left(\frac{q_i - \tau_{\mathrm{dns}}}{\sigma_q}\right), \quad
\mu_y(\tau_{\mathrm{dns}}) \triangleq \mathbb{E}\!\left[\Phi\!\left((q - \tau_{\mathrm{dns}})/\sigma_q\right) \mid c = y\right],\ y \in \{0, 1\}, \\
\mathrm{Prec}(\tau_{\mathrm{dns}}) &= \frac{\pi_c\,\mu_1(\tau_{\mathrm{dns}})}{\pi_c\,\mu_1(\tau_{\mathrm{dns}}) + (1 - \pi_c)\,\mu_0(\tau_{\mathrm{dns}})}
\end{aligned}
\tag{11-4}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $q_i,\ \hat{q}_i$ | 物理量/输入 | 片段 $i$ 的真实听感质量与代理打分观测值 | 实标量（MOS 量表 `1～5`），满足 $\hat{q}_i = q_i + \epsilon_i$ |
| $\tau_{\mathrm{dns}}$ | 调控 | `S5` 阶段 DNSMOS 准入门限 | 实标量（`1～5`），预训练常规拐点 `3.0` |
| $\sigma_q$ | 物理量 | 代理打分器的零均值高斯随机抖动标准差 | 正标量（MOS 单位），典型约 `0.18` |
| $\Phi(\cdot)$ | 结构 | 标准正态累积分布函数 | $\Phi(z) \in (0, 1)$，单调递增 |
| $\pi_c,\ \mu_y(\tau_{\mathrm{dns}})$ | 状态 | 进入 `S5` 前真干净先验占比与第 $y$ 类期望通过率 | 均 $\in [0, 1]$；$y=1$ 真干净，$y=0$ 噪声 |
| $m_1, s_1;\ m_0, s_0$ | 群体参数 | 真干净类（$c=1$）与噪声类（$c=0$）真实质量分布的均值与标准差 | MOS 单位；算例取 $(3.55, 0.28)$ 与 $(2.45, 0.32)$ |
| $\mathrm{Prec}(\tau_{\mathrm{dns}})$ | 结果 | 过闸后留存集合的后验纯度（精确度） | 标量 $\in [0, 1]$ |

> **30 秒代入验算**：拆成两张极简小表分别核对单条误杀与整批纯度。单条看情绪人声 `C09`（真实质量 $q_i = 3.20$，代理抖动 $\sigma_q = 0.18$）；整批假设进入 `S5` 前真干净占比 $\pi_c = 0.65$，真干净音频的真实质量均值与标准差为 $m_1 = 3.55, s_1 = 0.28$，噪声音频为 $m_0 = 2.45, s_0 = 0.32$（下述群体通过率用 $\Phi((m_y - \tau_{\mathrm{dns}})/\sqrt{s_y^2 + \sigma_q^2})$ 直接算出）：

| 单条追踪：`C09` 情绪人声（$q_i=3.20, \sigma_q=0.18$） | 标准化余量 $z = (q_i - \tau_{\mathrm{dns}})/\sigma_q$ | 过关概率 $\Phi(z)$ | 误删率 $1 - \Phi(z)$ | `E11-02` 10 片段召回 |
|---|---:|---:|---:|---:|
| **推荐拐点 $\tau_{\mathrm{dns}} = 3.0$** | `+1.111` | **`86.67%`** | **`13.33%`** | `100.00%` |
| **过严门限 $\tau_{\mathrm{dns}} = 3.5$** | `-1.667` | **`4.78%`** | **`95.22%`** | **`33.33%`** |

| 整批贝叶斯纯度（$\pi_c=0.65$，真净 $3.55\pm 0.28$，噪声 $2.45\pm 0.32$） | 真干净召回率 $\mu_1$ | 噪声漏放率 $\mu_0$ | 后验纯度 $\mathrm{Prec}$ | 相对 `3.0` 的代价 |
|---|---:|---:|---:|---|
| **推荐拐点 $\tau_{\mathrm{dns}} = 3.0$** | **`95.08%`** | `6.71%` | **`96.34%`** | 产出与纯度甜点 |
| **过严门限 $\tau_{\mathrm{dns}} = 3.5$** | **`55.97%`** | `0.21%` | `99.80%` | 召回猛跌 `39.11 pp`，纯度仅增 `+3.46 pp` |

<details data-pdf-mode="open-compact">
<summary>展开推导：高斯群体边际化闭式解与退化极限（式 11-4）</summary>

当两类真实质量服从 $q \mid (c=y) \sim \mathcal{N}(m_y, s_y^2)$ 且代理噪声 $\epsilon \sim \mathcal{N}(0, \sigma_q^2)$ 独立时，观测分布满足 $\hat{q} \mid (c=y) \sim \mathcal{N}(m_y, s_y^2 + \sigma_q^2)$，式 `(11-4)` 期望项闭式化为 $\mu_y(\tau_{\mathrm{dns}}) = \Phi\bigl((m_y - \tau_{\mathrm{dns}})/\sqrt{s_y^2 + \sigma_q^2}\bigr)$。代理抖动 $\sigma_q$ 会拉宽等效方差并扩大两类重叠区。退化极限：$\sigma_q \to 0^+$ 还原无误差硬门限；$\sigma_q \to \infty$ 时 $\mu_1 = \mu_0 = 0.5$，使 $\mathrm{Prec}(\tau_{\mathrm{dns}}) \equiv \pi_c$，提纯失效。

</details>

> **失效边界**：若代理打分器对耳语、低沉男声或重口音存在系统性负偏置 $\mathbb{E}[\epsilon_i] < 0$，总体纯度指标会掩盖少数声学群体的整片误删，须按声线与情绪抽检被拒样本。

![图54 Emilia-Pipe 六阶段野生音频清洗漏斗存活率、残余噪声衰减与 DNSMOS 阈值扫描曲线](../figures/fig54_ch11_emilia_data_funnel.png)

**三步读懂图 54**（种子 `2026`，与第 12 章 `E12-04/05` 共用 `4,000` 条、约 `15.22 h` 模拟集）：

1. **左栏 `(a)` 扫视横轴六阶段与双指标演化**：从 `S1` 到 `S2` 留存由 `95.42%` 降至 `92.47%`（`3,702` 条），污染率同步由 `47.00%` 降至 `45.11%`，平均 SNR 从 `13.1 dB` 抬升至 `16.3 dB`。
2. **右栏 `(b)` 读横轴门限 $\tau_{\mathrm{dns}}$ 与左右双纵轴甜点**：门限从 `2.5` 提至 `3.0` 时，留存仅由 `39.76%` 缓降至 `36.24%`，纯度却由 `93.89%` 跃升至 `98.57%`（双纵轴交点无最优性含义）。
3. **盯住右侧 `3.5～4.0` 悬崖区**：门限推至 `3.5` 后纯度虽达 `100%`，但推至 `3.9` 与 `4.0` 时全集仅剩 `311` 与 `188` 条（时长留存崩至 `6.95%` 与 `4.15%`），印证 $\tau_{\mathrm{dns}}=3.0$ 拐点。

<a name="sec-11-3-3"></a>

### 11.3.3 顺序分片流式加载、动态分桶与无填充序列打包

清洗后的百万小时音频体积达数十至数百 TiB。直接把百万散 `.wav` 送入 `DataLoader` 会立刻撞上两道系统墙：**POSIX 随机元数据 IOPS 枯竭**，以及长短语音混批引发的**二次方自注意力补零浪费**。

**（1）顺序 `.tar` 分片打破 IOPS 墙（`E11-08`）**：设 `100,000` 条平均 `256 KiB` 音频（总计 `25,000 MiB ≈ 24.41 GiB`），吞吐耗时满足 $t_{\mathrm{POSIX}} = \max(N_{\mathrm{clip}}\cdot\mathrm{IOPS}_{\mathrm{file}}/\mathrm{IOPS}_{\max},\, V_{\mathrm{tot}}/B_{\mathrm{seq}})$。每文件 `3` 次随机元数据操作在 `3,000 IOPS` 上限下需耗时 `100 s`，有效带宽被锁死在 **`250.00 MiB/s`**。

改用 **WebDataset / Lhotse Shar**（`arXiv:2110.12561`）将每 `1,000` 条音频与 JSON 元数据打包为一个顺序分片（共 `100` 片，每片打开 `0.5 ms`），耗时 $t_{\mathrm{WDS}} = V_{\mathrm{tot}}/B_{\mathrm{seq}} + (N_{\mathrm{clip}}/S_{\mathrm{shard}})t_{\mathrm{open}} = 25{,}000/1{,}200 + 0.05 = \mathbf{20.8833\ \mathrm{s}}$，元数据操作锐减 **`3,000×`**，有效带宽升至 **`1,197.13 MiB/s`**（提速 **`4.79×`**）。分片过小（$S_{\mathrm{shard}} < 10$）会退回 IOPS 瓶颈，过大（数 GiB）又削弱多卡分片打散随机性。

| 存储加载方案（`100,000` 条、`25,000 MiB`） | 元数据操作次数 | 总加载耗时 | 有效吞吐带宽 | 相对 POSIX 提速 |
|---|---:|---:|---:|---:|
| **散落 `.wav` 文件（POSIX）** | `300,000` 次 | `100.00 s` | `250.00 MiB/s` | `1.00×`（卡在 IOPS 墙） |
| **WebDataset / Shar 顺序分片（`100` 片）** | **`100` 次**（减 `3,000×`） | **`20.88 s`** | **`1,197.13 MiB/s`** | **`4.79×`**（接近顺序带宽） |

**（2）动态分桶与无填充 `varlen` 序列打包**：取 4 条时长悬殊样本 `[4 s, 6 s, 5 s, 40 s]`（`12.5 Hz` 下长为 `[50, 75, 63, 500]`，有效共 `688` token）。朴素 Padding 全部补齐至 `500`（总 `2,000` token），补零浪费达 **`65.60%`**，自注意力计算量达 $4 \times 500^2 = 1{,}000{,}000$，较真实块内 $50^2+75^2+63^2+500^2 = 262{,}094$ 虚耗 **`3.82×`**。

采用 **Lhotse `DynamicCutSampler`**（8 桶分桶）与 **FlashAttention `varlen` 无填充打包**（传入 `cu_seqlens = [0, 500, 575, 638, 688]`、每段重置 RoPE 且仅在 $\mathrm{doc}(u) = \mathrm{doc}(v) \land u \ge v$ 处放行），在 `E11-08` 的 512 条重尾语料上的收益如下表所示（第 12 章 `E12-07` 同类实测 `0.90%`）。若漏传 `cu_seqlens`，在拼接序列 `[A(4), B(3), C(3)]` 且注意力对数几率均匀时，`B0` 看见自身 1 位加 `A` 的 4 位共 5 位，会将 **`4 / 5 = 80.0%`** 权重错分给 `A`；`C0` 看见自身 1 位加 `A+B` 共 7 位，跨样本泄漏高达 **`7 / 8 = 87.5%`**。

| 组批与打包策略（`E11-08`，512 条重尾语料） | 补零浪费率 | 相对朴素算力加速 | 跨样本注意力泄漏 |
|---|---:|---:|---:|
| **朴素固定补零（Padding）** | `69.35%` | `1.00×` | `0.0`（各自独立） |
| **Lhotse 8 桶动态分桶** | `17.13%` | `4.40×` | `0.0` |
| **FlashAttention `varlen` 无填充打包（带 `cu_seqlens`）** | **`2.15%`**（净降 `67.21 pp`） | **`6.57×`** | **`0.0`**（漏传则升至 `80.0%～87.5%`） |

![图148 无填充序列打包（Packing）与 cu_seqlens 块对角因果注意力掩码防串音原理图](../figures/fig148_concept_packing_block_diag_mask.png)

读图 148 三步走：① 左上 `(a)` 看长尾批内灰色 `<PAD>` 吞噬近七成算力；② 左下 `(b)` 看三条语段紧致拼成 1D 序列，仅靠短整数数组 `cu_seqlens = [0, 4, 7, 10]` 即可满载并分段重置 RoPE；③ 右栏 `(c)` 盯住 `10×10` 块对角掩码——绿色下三角放行同段历史，红色跨段区全置 $-\infty$，漏传 `cu_seqlens` 将直接导致陌生人音色串味。

---

<a name="sec-11-4"></a>

## 11.4 声学去重、基准防污染、音画同步与合成退化防线

音频预训练中存在四类极具隐蔽性的数据病理：跨平台重编码近重复、同说话人跨训测集泄露、音画错位污染，以及多代合成语音诱发的韵律塌缩。本节逐一建立可计算的定量防线。

<a name="sec-11-4-1"></a>

### 11.4.1 大规模声学 MinHash LSH 去重与说话人互斥防污染

播客与短视频搬运时常经 MP3/Opus 重编码、轻微变速或截头去尾，波形 MD5 与转写精确匹配几乎全面失效。工业管线在抗压缩的声学表示层双轨去重：一路用频谱峰值指纹捉精确搬运，另一路将 12.5～25 Hz 首层语义 token 切为重叠 $n$-gram 切片（常用 $n = 4$），施加 **MinHash 局部敏感哈希（LSH）** 分带索引。

用 10 token 极小流（`E11-03`）建立直觉：原序列 $A = (12, 45, 7, 99, 3, 18, 42, 7, 55, 11)$ 重编码后末位漂移为 $B = (\dots, 55, 88)$，无关序列为 $C = (91, 4, 62, 18, 42, 7, 55, 33, 8, 19)$。$A$ 与 $B$ 各有 7 个 4-gram，前 6 个完全重合、并集为 8，故精确 Jaccard 相似度 $s(A, B) = 6/8 = 0.7500$（$s(A, C) = 1/13 \approx 0.0769$）。

**为什么 MinHash 单行碰撞概率恰好等于 $s$？（洗牌抽排头兵）** 把所有 4-gram 印成扑克牌并随机洗牌，依次翻牌并记下 $A$ 与 $B$ 各自最先现身的“排头兵”牌号。真正角逐头名的只有并集 $A \cup B$；洗牌随机时，最靠前的那张牌落在交集 $A \cap B$ 的概率恰为 $\lvert A \cap B \rvert / \lvert A \cup B \rvert = s$。

把 $K = b \cdot r$ 行独立签名分为 $b$ 个频带、每带 $r$ 行，沿四步短链可推出 S 形碰撞曲线：

$$
p_{\mathrm{row}} = s \;\longrightarrow\;
p_{\mathrm{band}} = s^r \;\longrightarrow\;
p_{\mathrm{miss\_all}} = (1 - s^r)^b \;\longrightarrow\;
P_{\mathrm{hit}} = 1 - (1 - s^r)^b
$$

其中 $p_{\mathrm{row}}$ 是单行命中率，$p_{\mathrm{band}}$ 是带内 $r$ 行全中概率（AND），$p_{\mathrm{miss\_all}}$ 是 $b$ 带全落空概率，取补就得到至少一带命中概率 $P_{\mathrm{hit}}$（OR）。令单带命中 $s^r = 1/b$ 解出门限 $s^* = (1/b)^{1/r}$；此处 $P_{\mathrm{hit}}(s^*) = 1 - (1 - 1/b)^b$，随 $b$ 增大逼近 $1 - e^{-1} \approx \mathbf{63.2\%}$（$b=16$ 实为 `64.39%`，非 `50%`）。汇总主式如下（门限亦记 $\tau_{\mathrm{lsh}} \equiv s^*$）：

$$
P_{\mathrm{hit}}(s; b, r) = 1 - \left(1 - s^r\right)^b, \qquad
s^* \approx \left(\frac{1}{b}\right)^{1/r}
\tag{11-5}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $P_{\mathrm{hit}}(s; b, r)$ | 目标 | 两段音频被 LSH 判为疑似重复的碰撞召回概率 | 标量 $\in [0, 1]$，漏检率 $\mathrm{FNR} = 1 - P_{\mathrm{hit}}$ |
| $s$ | 输入 | 两段语义 token 4-gram 集合的精确 Jaccard 相似度 | 标量 $\in [0, 1]$，$s = \lvert A \cap B \rvert / \lvert A \cup B \rvert$ |
| $b,\ r$ | 调控 | LSH 分带数量（带间 OR）与每带哈希行数（带内 AND） | 正整数，总签名维数 $K = b \cdot r$（常取 `128`） |
| $s^*$（$\tau_{\mathrm{lsh}}$） | 结构 | 碰撞 S 曲线的近似跃迁门限阈值（该处召回约 `63.2%`） | 标量 $\in (0, 1)$，与全局流时间 $\tau$ 区分 |

> **30 秒代入验算**：固定 $K = 128$ 维对比两组生产配置（`E11-03`）——配置 A（$b=16, r=8$，$s^* = 16^{-1/8} = \mathbf{0.7071}$，$P_{\mathrm{hit}}(s^*) = 64.39\%$；真正半高点在 `0.6736`，精确拐点在 `0.6961`）与配置 B（$b=32, r=4$，$s^* = \mathbf{0.4204}$）。在重编码对 $s = 0.75$ 上，128 维实测估得 `0.7578`（撞中 `1/16` 带）；配置 B 虽把漏检压到极低，却把无关语音 $s = 0.30$ 的误撞推高至 **`22.91%`**，会误删超两成无辜语料：

| 音频对类型与 Jaccard $s$ | 配置 A（$b=16, r=8, s^*=0.7071$） | 配置 B（$b=32, r=4, s^*=0.4204$） | 工程解读 |
|---|---:|---:|---|
| 强近重复（$s = 0.85$） | **`99.38%`**（漏检 `0.62%`） | `100.00%` | 两组均稳定捕获 |
| 常规近重复（$s = 0.80$） | **`94.70%`**（漏检 `5.30%`） | `100.00%` | 配置 A 仅漏半成 |
| 重编码边界对（$s = 0.75$） | **`81.51%`**（漏检 `18.49%`） | `99.9995%` | 配置 A 略放过边缘重编码 |
| 无关语音（$s = 0.30$） | **`0.105%`**（几乎零误删） | **`22.91%`**（严重误删） | 配置 B 误杀超两成洁净音频 |

> **失效边界**：切片长度 $n \le 2$ 会在高频音素上大面积误撞，$n \ge 8$ 则单比特翻转即连带破坏 $n$ 个切片，工业常取 $n = 4$；但当跨平台剪辑引入超过 `5%` 变速拉伸且未先做 CTC 重复帧折叠时，固定步长切片会系统性错位漏检。

**基准防污染须两级布防**：第一级将 `LibriSpeech`、`VoxPopuli`、`GigaSpeech test`、`Seed-TTS-Eval`、`MMAU`、`VoiceBench` 与 `AudioSet` 评测集写入只读 LSH 频带表拦截搬运；第二级执行**说话人互斥切分（Speaker-Disjoint Splitting）**。在 `E11-04` 的 6 条候选对照中（2 条泄露，原始泄露率 `33.33%`），1 条为搬运，另 1 条为同说话人念不同句（声纹余弦 `0.999` 但 4-gram 零重合）。仅靠 LSH 只能剔出搬运项，剩余 5 条仍含 **`20.00%`** 同源说话人泄露；叠加 WavLM / ECAPA-TDNN 声纹聚类（余弦 $\ge 0.75$ 连边剔除）后，残余泄露率降至 **`0.00%`**。

<a name="sec-11-4-2"></a>

### 11.4.2 音画时空同步过滤与通用音频再标注

抓取的网页视频常出现配音口型错位、离屏画外旁白或跨镜头硬切。**符号先定死、防正负号混战**：本小节主用互相关滞后量 $\Delta\tau = t_{\mathrm{audio}} - t_{\mathrm{video}}$（正值表示“声音晚于画面到达”，负值表示“声音提前”）；仅在对照 ITU-R BT.1359-1 广播标准文档时换算为音频提前量 $\Delta_{\mathrm{AV}} = -\Delta\tau$。工业管线先以 `PySceneDetect` 按镜头切分，再用 **SyncNet** 或面向通用稀疏线索的 **Synchformer**（`arXiv:2401.16423`）在检索窗 $[-\tau_{\max}, \tau_{\max}]$ 内搜索互相关滞后峰值 $\Delta\hat{\tau}$ 与同步显著度边距：

$$
\begin{aligned}
S(\Delta\tau) &= \frac{1}{T}\sum_{t=1}^{T} \frac{\langle \mathbf{v}_t, \mathbf{a}_{t+\Delta\tau}\rangle}{\|\mathbf{v}_t\|_2\,\|\mathbf{a}_{t+\Delta\tau}\|_2}, \\
\Delta\hat{\tau} &= \arg\max_{\Delta\tau \in [-\tau_{\max}, \tau_{\max}]} S(\Delta\tau), \qquad
\mathrm{SyncMargin} = S(\Delta\hat{\tau}) - \operatorname{median}_{\Delta\tau} S(\Delta\tau)
\end{aligned}
\tag{11-6}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\Delta\tau$（$\tau_{\mathrm{lag}}$） | 输入 | 互相关检索滞后量 $t_{\mathrm{audio}} - t_{\mathrm{video}}$（正为声滞后） | 离散偏移，单位 $\mathrm{ms}$；等于 $-\Delta_{\mathrm{AV}}$，区别于流时间 $\tau\in[0,1]$ |
| $\mathbf{v}_t,\ \mathbf{a}_{t+\Delta\tau}$ | 输入 | 第 $t$ 帧视觉同步特征与平移 $\Delta\tau$ 后的音频特征 | $d$ 维实向量（`E11-05` 取 $d = 16$），非零范数 |
| $T,\ \tau_{\max}$ | 结构 | 有效重叠帧数与最大搜索时延半径 | $T$ 按 $T_{\mathrm{tot}} - \lvert \Delta k\rvert $ 计；`25 fps` 下每帧 `40 ms`（帧移 $\Delta k = \Delta\tau / 40\ \mathrm{ms}$） |
| $S(\Delta\tau),\ \Delta\hat{\tau}$ | 目标 | 时延 $\Delta\tau$ 处平均余弦相似度与峰值检出滞后 | $S \in [-1, 1]$；$\Delta\hat{\tau} \in [-\tau_{\max}, \tau_{\max}]$ |
| $\mathrm{SyncMargin}$ | 门控 | 峰值高于全域中位基线的显著度边距 | 标量 $\in [0, 2]$，常规门限 $\ge 0.20$（用中位数抗周期旁瓣） |

> **30 秒代入验算**：
>
> - **物理方向与 ITU 窗换算**：按全书统一 **ITU-R BT.1359-1** 广播同步窗，人类因“光速瞬达、声速 `340 m/s` 晚到”而天然宽容声音晚到 `125 ms`、反感早到超 `45 ms`，故音频提前量 $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \in [-125, +45]\ \mathrm{ms}$，等价互相关滞后窗 $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}} \in [-45, +125]\ \mathrm{ms}$（`25 fps` 对应帧移 `{-1, 0, +1, +2, +3}`，即 `-40..+120 ms`）。
> - **正面说话人检出（`E11-05`，$T=80, d=16$）**：5 条滞后 `[-240, -120, 0, +80, +200] ms` 全部 100% 精确检出（最小边距 `0.8986`），仅音画对齐 `0 ms`（峰值 `0.9383`）与声音晚到 `80 ms`（$\Delta_{\mathrm{AV}}=-80\ \mathrm{ms}$，峰值 `0.9416`）入库强同步集。
> - **离屏旁白拦截**：无画外音对应时随机噪底约 $1/\sqrt{80 \times 16} = 0.028$，即便假峰碰巧落在 `+80 ms`（峰值 `0.026`），其 `SyncMargin = 0.0205 < 0.20` 仍将其准确分流至纯音频库。

| 物理方向直觉（`E11-05`，`25 fps`） | 滞后 $\tau_{\mathrm{lag}}$（第 8 章 $\Delta_{\mathrm{AV}}$） | 检出峰值 $\Delta\hat{\tau}$ | 峰值 $S(\Delta\hat{\tau})$ | $\mathrm{SyncMargin}$ | 管线最终路由 |
|---|---:|---:|---:|---:|---|
| **声音早到 `240 ms` / 声音早到 `120 ms`** | `-240` / `-120 ms`（`+240` / `+120 ms`） | `-240` / `-120 ms` | `0.943` / `0.939` | `0.899` / `0.944` | **`REJECT_OR_RESYNC`**（超 `+45 ms` 早到红线） |
| **音画对齐 `0 ms` / 声音晚到 `80 ms`** | **`0` / `+80 ms`**（`0` / `-80 ms`） | **`0` / `+80 ms`** | **`0.938` / `0.942`** | `0.924` / `0.949` | **`KEEP_AV_SYNC`**（落入 ITU 同步窗） |
| **声音晚到 `200 ms`** | `+200 ms`（`-200 ms`） | `+200 ms` | `0.941` | `0.937` | **`REJECT_OR_RESYNC`**（超 `-125 ms` 滞后红线） |
| **离屏画外旁白**（声画无对应） | 无对应 | `+80 ms`（假峰） | `0.026` | **`0.021`** | **`ROUTE_AUDIO_ONLY`**（边距不足分流） |

> **失效边界**：对话镜头切到沉默倾听者（有效人声被分出强同步集）或强周期打击乐（等高多峰压扁 `SyncMargin`）都会诱发误路由，须叠加人脸说话检测复核。

环境声再标注可采用 `AudioSetCaps`（`2411.18953`）与 `Qwen3-Omni-Captioner`；面向长录音的跨窗去重，[Qwen-Audio-3.1-Captioner](https://arxiv.org/html/2612.14740v1) 将语音、声事件与背景独立分段并共用 `160 ms` 刻度，跨窗事件仅归属结束所在窗（例如第二窗起于 `60 s`，局部区间 `[-0.32, 0.48] s` 平移得 `[59.68, 60.48] s`，若将负起点截零会丢失前 `0.32 s`；刻度本身不保证定位误差小于一格）。

<a name="sec-11-4-3"></a>

### 11.4.3 递归合成数据模型塌缩与韵律同质化防线

由于真实世界缺乏大规模多轮语音助手问答、显式对话韵律思维链（如 `COT-TTS` 9M 样本）与自然打断录音，后训练与持续预训练广泛引入 TTS 合成语音。但 Shumailov 等人（*Nature* 2024，DOI `10.1038/s41586-024-07566-y`）揭示的**递归合成模型塌缩（Model Collapse）**在声学韵律维度尤为剧烈。两股收紧力量逐代叠加：一是低温或截断采样削掉罕见抑扬（收缩因子 $\gamma_{\mathrm{dec}} \in (0, 1)$）；二是有限样本方差的**抱团效应**——每代只抽 $n_{\mathrm{eff}}$ 条合成样本算方差时，样本均值会往这批样本自身靠拢，导致相对样本均值的离散度系统性缩水 $(1 - 1/n_{\mathrm{eff}})$。两者合并为单代综合衰减 $\alpha \triangleq \gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}}) < 1$。

上述建模对 $n > 1$ 个样本以 $n$ 计方差，并以 $n_{\mathrm{eff}}$ 替代 $n$。在真人与合成均值相等前提下（不等则加组间项 $\rho_{\mathrm{real}}(1-\rho_{\mathrm{real}})(m_1 - m_2)^2$），每代混入比例 $\rho_{\mathrm{real}}$ 的真人锚定语音；令稳态满足 $\mathbb{E}[\sigma_g^2] = \mathbb{E}[\sigma_{g-1}^2] = \sigma_\infty^2$，将右侧含 $\sigma_\infty^2$ 项移至左侧合并得 $[1 - (1-\rho_{\mathrm{real}})\alpha]\sigma_\infty^2 = \rho_{\mathrm{real}}\sigma_0^2$，同除括号解出不动点：

$$
\begin{aligned}
\mathbb{E}\!\left[\sigma_g^2\right] &= \rho_{\mathrm{real}}\,\sigma_0^2 + (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - \frac{1}{n_{\mathrm{eff}}}\right)\mathbb{E}\!\left[\sigma_{g-1}^2\right], \\
\sigma_\infty^2 &= \frac{\rho_{\mathrm{real}}}{1 - (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - 1/n_{\mathrm{eff}}\right)}\,\sigma_0^2
\end{aligned}
\tag{11-7}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbb{E}[\sigma_g^2],\ \sigma_0^2$ | 目标/基准 | 第 $g$ 代合成训练后的期望韵律方差与原始真人方差 | 正标量（归一化常取 $\sigma_0^2 = 1.0$），$g \in \mathbb{N}$ |
| $\rho_{\mathrm{real}}$ | 调控 | 每代训练集中混入原始真人锚定语音的占比 | 标量 $\in [0, 1]$，工程底线常取 $\ge 0.25$ |
| $\gamma_{\mathrm{dec}}$ | 物理量 | 单代 TTS 低温/核采样导致的韵律方差收缩因子 | 标量 $\in (0, 1)$，典型取 `0.85` |
| $n_{\mathrm{eff}}$ | 结构 | 单代合成抽样的有效独立样本量 | 标量 $> 1$（算例取 `100`）；$\alpha = \gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}})$ |
| $\sigma_\infty^2$ | 结果 | 无限多代递归后的渐近稳态韵律方差下界 | 标量 $\in [0, \sigma_0^2]$，$\rho_{\mathrm{real}} = 0$ 时归零 |

> **30 秒代入验算**：① 取 `E11-06` 参数 $\sigma_0^2 = 1.0, \gamma_{\mathrm{dec}} = 0.85, n_{\mathrm{eff}} = 100 \implies \alpha = 0.85 \times 0.99 = \mathbf{0.8415}$：纯合成自反馈循环（$\rho_{\mathrm{real}} = 0$）半衰期仅 $g_{1/2} = \ln(0.5)/\ln(0.8415) = \mathbf{4.02}$ 代，Gen 8 跌至 **`25.14%`**，Gen 10 仅余 **`17.80%`** 且稳态归零；仅混入 **`25%`** 真人语音即可借强凹杠杆把稳态锁在 **`67.77%`**（Gen 10 `68.10%`），混入 **`50%`** 则稳守 **`86.32%`**（逐代演化见下表）。② 另验 $\alpha = 0.82$ 工况（`E11-06` 拓展）：$\rho_{\mathrm{real}} = 0$ 第 8 代仅余 $0.82^8 = \mathbf{20.44\%}$；混入 $\rho_{\mathrm{real}} = 0.30$ 真人锚点后，稳态不动点跃升至 $0.30/(1 - 0.70 \times 0.82) = 0.30/0.426 = \mathbf{70.42\%}$。

| 递归代数 $g$（$\alpha=0.8415$） | $\rho_{\mathrm{real}} = 0.00$（纯合成） | $\rho_{\mathrm{real}} = 0.25$（25% 真人） | $\rho_{\mathrm{real}} = 0.50$（50% 真人） |
|---|---:|---:|---:|
| **Gen 0** | `1.0000` | `1.0000` | `1.0000` |
| **Gen 2** | `0.7081` | `0.8061` | `0.8874` |
| **Gen 5** | `0.4220` | `0.7100` | `0.8650` |
| **Gen 8** | **`0.2514`** | `0.6858` | `0.8633` |
| **Gen 10** | **`0.1780`** | **`0.6810`** | **`0.8632`** |
| **稳态不动点 $\sigma_\infty^2$** | **`0.0000`** | **`0.6777`** | **`0.8632`** |

<details data-pdf-mode="open-compact">
<summary>展开推导：第 g 代闭式几何级数解与衰减主因拆分（式 11-7）</summary>

令收缩比 $q \triangleq (1 - \rho_{\mathrm{real}})\alpha$，定义差值 $\Delta_g \triangleq \mathbb{E}[\sigma_g^2] - \sigma_\infty^2$。将不动点恒等式 $\sigma_\infty^2 = \rho_{\mathrm{real}}\sigma_0^2 + q\sigma_\infty^2$ 从式 `(11-7)` 首行两端相减，常数项相消得 $\Delta_g = q\Delta_{g-1} = q^g\Delta_0$，故任意第 $g$ 代闭式解为 $\mathbb{E}[\sigma_g^2] = \sigma_\infty^2 + (\sigma_0^2 - \sigma_\infty^2)[(1-\rho_{\mathrm{real}})\alpha]^g$（与逐代递推最大浮点误差 `1.11e-16`）。即便 $n_{\mathrm{eff}} \to \infty$，解码收缩 $\gamma_{\mathrm{dec}} = 0.85$ 仍贡献约 `94%` 的单代衰减。

</details>

> **失效边界**：总体方差保持为正，并不能自动保证罕见方言、极端情绪或非言语叹息不被长尾截断抹平；混合合成语料（如 `COT-TTS`）时除守住真人锚定比例外，仍需分域监测尾部表现力与真实/合成可分性。

**对比试听组 2：真实语音 8 轮递归退化对照（试听前请调低音量）**。两段 16 kHz 单声道音频源于同一段真实英文生动语音（`en_expressive_fast.wav`），共用导出增益 `1.089744`（[`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json)）。**预期校正**：此处 `Gen 8` 采用离线确定性低通滚降、动态压缩与 STFT 时频涂抹做**夸张教学演示**（听感偏闷发糊，方差留存 $(0.79/44.15)^2 \approx 0.032\%$，须与图 156 递推预测分开阅读），而真实多代 TTS 递归退化通常仍保持吐字清晰，但会逐步塌缩为毫无抑扬起伏的**机械播音腔**。

| 试听音频链接（16 kHz 单声道，共享增益 `1.089744`） | 时长 | RMS / 峰值（dBFS） | 秒级听辨线索与声学实测 |
|---|---:|---|---|
| [ch09_collapse_gen0_natural_prosody.wav](../codes/chapters/ch09/audio/ch09_collapse_gen0_natural_prosody.wav) | `2.56 s` | `-16.179` / `-1.412` | **`0.00–2.56 s`** 真实生动英语语流（$f_0$ 标准差 **`44.15 Hz`**），保留完整语调起伏与 `>3 kHz` 高频辅音占比 **`0.59%`** |
| [ch09_collapse_gen8_monotone.wav](../codes/chapters/ch09/audio/ch09_collapse_gen8_monotone.wav) | `2.56 s` | `-16.534` / `-5.024` | **`0.00–2.56 s`** 经 8 轮递归低通与涂抹后音高塌缩为单调发闷（$f_0$ 标准差跌至 **`0.79 Hz`**，方差下降 **`99.97%`**），`>3 kHz` 能量占比跌至 **`0.0%`** |

![图156 声学 MinHash LSH 碰撞 S 曲线阈值拐点与纯合成迭代 8 代基频方差塌缩及真人锚点稳态曲线](../figures/fig156_ch09_lsh_scurve_synthetic_collapse.png)

**三步读懂图 156**：

1. **左栏 `(a)` 扫视横轴相似度 $s$ 与纵轴碰撞概率 $P_{\mathrm{hit}}$**：在 $b=16, r=8$ 曲线上，标称门限 $s^* = 0.7071$ 处召回率仅 **`64.39%`**（仍会漏放超三分之一近重复），选型时须按目标召回率把配置前移。
2. **右栏 `(b)` 追踪横轴迭代代数 `Gen 0–8` 与纵轴方差留存**：按式 `(11-7)` 演化，纯合成红线 8 代即跌至 **`25.14%`**（$2\sigma$ 尾部仅留 `0.15%`），而混入 `20%` 与 `50%` 真人锚点的绿/蓝线稳稳托在 **`61.2%`** 与 **`86.32%`** 稳态下界。
3. **两条数据防线合一**：去重前移 LSH 召回门限，合成语料常留 `25%～50%` 真人锚点。

---

<a name="sec-11-5"></a>

## 11.5 四模态全模态联合预训练、温度混合与防遗忘调度

语料洁净合规入库后，最后一道核心工程命题是**多阶段冻/训课程、跨模态梯度平衡与数据配比调度**：如何让文本、图像、音频与视频四条速率相差两个数量级的流共存于同一主干，既涌现听觉与发声能力，又守住原生文本推理智商。

<a name="sec-11-5-1"></a>

### 11.5.1 五阶段渐进预训练课程与旗舰全模态蓝图

2024～2026 年的工业全模态训练普遍收敛为“逐级解冻、先理解后发声、先似然后对齐”的五阶段课程（本章主讲阶段 1～3 预训练，阶段 4 多流 SFT 掩码与五大反遗忘展开见[第 12 章图 166](12_multimodal-sft-and-preference.md#sec-12-2-2)）。下表先给出各阶段模块冻/训与学习率速查：

| 训练阶段 | 音/视编码器 | 跨模态投影器 | 文本主干（Thinker） | 语音发声头（Talker） | 纯文本回放与主力学习率 |
|---|---|---|---|---|---|
| **阶段 1：编码对齐** | 冻或低 LR | **全训**（`2e-4`） | **完全冻结** | 未接入 | 纯跨模态对齐（`0%` 文本） |
| **阶段 2：交错续训** | 低 LR 解冻 | 中 LR 解冻 | **解冻**（`3e-5`） | 未接入或仅语义 | **45%～55% 纯文本回放** |
| **阶段 3：发声预训** | 冻结 | 冻结 | **冻结**（防回冲） | **全训**（多码本/流匹配） | 保护 Thinker 零掉分 |
| **阶段 4：多模态 SFT** | 冻或 LoRA | 微调 | **LoRA / 轻量解冻** | 联合指令与节拍微调 | 混入 20%～50% 文本指令 |
| **阶段 5：偏好与 RL** | 冻结 | 冻结 | **DPO/GRPO/GSPO** | **DiffRO / Flow-GRPO** | KL 锚定 + 声学护栏 |

下表浓缩六类代表性旗舰全模态系统的经核验预训练配方（完整 11 家系统架构与更多模型详见[第 6 章](06_multistream-omni-architectures.md)与[全景生态看板](../site/ecosystem.html)）：

| 代表系统与核验出处 | 预训练规模与阶段 1～3 课程 | 多模态交错与防遗忘机制 |
|---|---|---|
| **Moshi / GLM-4-Voice**（`2410.00037` / `2412.02612`） | Moshi 700 万 h 音频 + 50% 纯文本；GLM-4-Voice 续训至 1T token | 内部独白时间对齐文本前缀；轻合成器直出离散语音流 |
| **Phi-4-Multimodal**（`2503.01743`） | 冻结 3.8B 文本主干，约 200 万 h 八语种 ASR 预训编码器与投影器 | **MoLoRA** 按模态路由，纯文本通路严格零漂移 |
| **Kimi-Audio / MiMo-Audio**（`2504.18425` / `2512.23808`） | Kimi 逾 1,300 万 h；MiMo 跨 **1 亿 h**（阶段 2 约 5T：2.6T 文本 / 2.4T 音频） | 12.5 Hz 混合表示或 5～6.25 Hz 低帧率跨越亿小时涌现音频 ICL |
| **Qwen2.5 / 3 / 3.5-Omni**（`2503.20215` / `2509.17765` / `2604.15804`） | Qwen2.5 逾 1.2T 多模态 token；Qwen3 30B-A3B MoE；Qwen3.5 `3:1 Gated DeltaNet` 256K 长窗 | Thinker–Talker 梯度隔离、稀疏专家分离容量与 **ARIA 自适应速率交错** |
| **Gemini 1.5 / 2.5**（`2403.05530` / `2507.06261`） | 原生四模态稀疏 MoE 联合预训练，支持 **1M～2M** 长上下文（约 11～19 h 音频） | 端到端原生音频 token 入出，单窗音频大海捞针检索 `>99%` |
| **MiniCPM-o 4.5**（`2604.27393`） | 9B 端侧视听全双工联合训练（SigLIP2 + Whisper-medium + Qwen3-8B + CosyVoice2） | `1 Hz` 视听时分复用分片（TDM）统一实时看听双工时钟 |

![图122 Emilia-Pipe 清洗输入到五阶段全模态训练冻/训状态矩阵与多模态数据配比概念图](../figures/fig122_concept_five_stage_training.png)

读图 122 三步走：① 顶栏 `(a)` 串联 `S1 → S6` 野生清洗漏斗（约 `36%` 乘性留存）；② 主区 `(b)` 沿左向右展开五阶段冻/训切换——**阶段 1（编码对齐）**冻 LLM 只训投影器防初期大梯度震碎语言主干，**阶段 2（四模态交错续训）**解冻主干并维持 `45%～55%` 纯文本回放、扩展上下文至 32k～1M，**阶段 3（发声预训）**冻 Thinker 专训 Talker 或深度声学头，随后交棒第 12～13 章的**阶段 4（多模态 SFT，接入 `OmniInstruct / AR-Omni-Instruct / LongAudio-XL / COT-TTS` 等指令与长音频语料）**与**阶段 5（偏好与强化对齐）**；③ 底部对照文本与音频数据配比变化。

<a name="sec-11-5-2"></a>

### 11.5.2 四模态 token 预算、损失重加权与 ARIA 自适应速率交错

在图文音视四模态联合批次中，一段 10 秒对话视频（不含静态图）的文本转写仅约 `35` token，12.5 Hz 音频占 `125` token，而 2 fps 视频（每帧 256 视觉 token）会独占 `5,120` token——高达整条序列（`5,280` token）的 **`96.97%`**。若按全局 token 等权平均交叉熵，静态背景 patch 将彻底淹没文本逻辑与稀疏声学事件。

现代全模态预训练因此引入**活跃模态均衡重加权**：先过滤出当前批非空活跃模态 $\mathcal{M}_{\mathrm{act}}$（防缺失模态如 `img = 0` 触发 $0^{-\gamma}$ 奇异），再给模态 $m$ 的每个 token 除以 $N_m^\gamma$。为何归一化分母 $Z_{\mathrm{omni}}$ 中会出现 $N_m^{1-\gamma}$？记该模态单 token 损失 $\ell_t \triangleq -\ln\pi_\theta(x_t \mid x_{<t})$ 及其模态均值 $\bar{\mathcal{L}}_m = \frac{1}{N_m}\sum_{t\in\mathcal{I}_m}\ell_t$，做一步乘除 $N_m$ 的恒等变形就能看透：

$$
\frac{1}{N_m^{\gamma}}\sum_{t \in \mathcal{I}_m} \ell_t
= \frac{N_m}{N_m^{\gamma}}\!\left(\frac{1}{N_m}\sum_{t \in \mathcal{I}_m} \ell_t\right)
= N_m^{1 - \gamma}\,\bar{\mathcal{L}}_m
$$

式中每个 token 分得权重 $1/N_m^{\gamma}$，该模态共 $N_m$ 个 token，合起来总话语权正好是 $N_m \cdot N_m^{-\gamma} = N_m^{1-\gamma}$：$\gamma = 0$ 按 $N_m$ 拼人头，$\gamma = 0.5$ 按 $\sqrt{N_m}$ 折中，$\gamma = 1$ 按 $N_m^0 = 1$ 各模态平权。由此得到四模态均衡损失主式：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{omni}}(\theta) &= \sum_{m \in \mathcal{M}_{\mathrm{act}}} \frac{\omega_m}{Z_{\mathrm{omni}}\, N_m^{\gamma}} \sum_{t \in \mathcal{I}_m}\bigl(-\ln \pi_\theta(x_t \mid x_{<t})\bigr), \\
\mathcal{M}_{\mathrm{act}} &= \{m \in \{\mathrm{txt}, \mathrm{img}, \mathrm{aud}, \mathrm{vid}\} : N_m > 0\}, \quad
Z_{\mathrm{omni}} = \sum_{m \in \mathcal{M}_{\mathrm{act}}} \omega_m\, N_m^{1 - \gamma}
\end{aligned}
\tag{11-8}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathcal{L}_{\mathrm{omni}}(\theta)$ | 目标 | 四模态均衡加权后的单步交叉熵总损失 | 非负标量（nats），可写成模态均损 $\bar{\mathcal{L}}_m$ 的凸组合 |
| $\mathcal{M}_{\mathrm{act}},\ \mathcal{I}_m,\ N_m$ | 状态 | 当前批活跃模态集、模态 $m$ 的位置集与 token 数 | $N_m = \lvert \mathcal{I}_m\rvert \ge 1$（仅计入活跃模态） |
| $\omega_m$ | 调控 | 模态 $m$ 的业务先验优先级权重 | 正标量（默认 $\omega_m = 1$） |
| $\gamma$ | 调控 | 长度衰减均衡指数（`0` 等权、`0.5` 平方根、`1` 均权） | 标量 $\in [0, 1]$，工程主力常取 `0.5` |
| $Z_{\mathrm{omni}}$ | 结构 | 保证各模态总权重之和恒为 `1` 的归一化分母 | 正标量，模态份额 $s_m(\gamma) = \omega_m N_m^{1-\gamma}/Z_{\mathrm{omni}}$ |
| $\pi_\theta(x_t \mid x_{<t})$ | 预测 | 自回归模型在第 $t$ 步对真实 token 的预测概率 | 标量 $\in (0, 1]$ |

> **30 秒代入验算**：对比 `E11-07` 中两批 10 秒对话视频（均取 $\omega_m = 1$，缺失静态图 `img = 0` 不入 $\mathcal{M}_{\mathrm{act}}$）。在 $\gamma = 0.5$ 下，批 1 的 $\sqrt{N_m}$ 为 `5.92 / 11.18 / 71.55`（和 `88.65`），批 2 为 `6.325 / 11.180 / 50.596`（和 `68.101`）；完整份额对比见下表（批 1 单 token 文本对视频权比达 `12.1×`）：

| 10 秒视频批（`txt / img / aud / vid`） | $\gamma = 0$（视频 / 文+音） | $\gamma = 0.5$（视频 / 文+音） | $\gamma = 1.0$（各活跃模态） | 文+音抬升（`0 → 0.5`） |
|---|---:|---:|---:|---:|
| **批 1：`35 / 0 / 125 / 5120`** | `96.97%` / `3.03%` | `80.71%` / **`19.29%`** | `33.33%` 均分 | **`6.4×`** |
| **批 2：`40 / 0 / 125 / 2560`** | `93.94%` / `6.06%` | `74.30%` / **`25.70%`** | `33.33%` 均分 | **`4.25×`** |

> **失效边界**：当 $\gamma = 1.0$ 且某批恰含 `2` 个带噪文本 token 配 `5,120` 个视频 token 时，单条文本 token 梯度会被放大 **`2,560×`** 诱发训练震荡；工程上多取 $\gamma = 0.5$ 并配合跨批梯度累积与视频空间池化。

在音文流式交错对齐上，**Qwen3.5-Omni**（`arXiv:2604.15804`）提出**自适应速率交错对齐（ARIA）**，修复固定比例交错在快慢语速切换时诱发的吞字与长停顿阻塞。核心直觉是按说话人瞬时语速动态伸缩声学块长，再用上下界钳位锁死最大单块等待与最低声学分辨率：

$$
\begin{aligned}
\rho_{\mathrm{interleave}}(k) &= \operatorname{clip}\!\left(\frac{f_r}{r_{\mathrm{spk}}(k)},\, \rho_{\min},\, \rho_{\max}\right), \\
n_{\mathrm{aud}}(k) &= \left\lceil \rho_{\mathrm{interleave}}(k)\, n_{\mathrm{txt}}(k) \right\rceil, \qquad n_{\mathrm{txt}}(k) \triangleq \Delta w_k
\end{aligned}
\tag{11-9}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\rho_{\mathrm{interleave}}(k)$ | 中间量 | 第 $k$ 语速块裁剪后的安全音文交错比 | 实标量 $\in [\rho_{\min}, \rho_{\max}]$（单位：音频 token / 文本子词） |
| $f_r,\ r_{\mathrm{spk}}(k)$ | 物理量 | 音频编解码帧率与第 $k$ 块瞬时语速 | $f_r$ 单位 $\mathrm{Hz}$（如 `12.5 Hz`）；$r_{\mathrm{spk}}$ 单位 $\mathrm{tok/s}$ |
| $\rho_{\min},\ \rho_{\max}$ | 调控 | 防急促吞字下限与防慢停顿超时上限 | 正实数，常规取 `[2.0, 6.0]` |
| $n_{\mathrm{txt}}(k),\ n_{\mathrm{aud}}(k)$ | 输入/结果 | 第 $k$ 块文本子词数（$\Delta w_k$）与分配的音频 token 数 | 正整数；$\lceil \cdot \rceil$ 为向上取整 |

> **30 秒代入验算**：取 $f_r = 12.5\ \mathrm{Hz}$（每音频 token 占 `80 ms`）、每块文本 $n_{\mathrm{txt}} = 4$、安全区间 `[2.0, 6.0]`，4 块瞬时语速依次为 `(5.0, 3.5, 1.5, 8.0) tok/s`（`E11-08`），整句合计 `16 + 57 = 73` token（无上限裁剪时块 3 会拖至 `34` token / `2,720 ms`）：

| 语速块 $k$（$n_{\mathrm{txt}}=4$） | 瞬时语速 $r_{\mathrm{spk}}$ | 原始比 $f_r / r_{\mathrm{spk}}$ | 钳位后 $\rho_{\mathrm{interleave}}$ | 分配音频 token $n_{\mathrm{aud}}$ | 块等待时长与保护作用 |
|---|---:|---:|---:|---:|---|
| 块 1（偏快正常） | `5.0 tok/s` | `2.50` | `2.50` | **`10`** | `800 ms`（区间内直通） |
| 块 2（标准语速） | `3.5 tok/s` | `3.57` | `3.57` | **`15`**（$\lceil 14.29 \rceil$） | `1,200 ms`（区间内直通） |
| 块 3（极慢停顿） | `1.5 tok/s` | `8.33` | **`6.00`**（触顶） | **`24`** | **`1,920 ms`**（免去 `2,720 ms` 卡顿） |
| 块 4（急促连读） | `8.0 tok/s` | `1.56` | **`2.00`**（触底） | **`8`** | **`640 ms`**（保底分辨率防吞字） |

> **失效边界**：若在停顿极长（如沉思 `5 s` 无词）的录音上仅依赖局部语速裁剪而不插入显式静音标记，上界钳位后的残余音频帧会被迫向后错位挤压下一语义块。

<a name="sec-11-5-3"></a>

### 11.5.3 温度缩放多域混合、双模态调和均值与防遗忘上界

本章是全书**温度缩放多域混合与双模态文本回放膝点**的唯一主讲章节（第 12 章 §12.1 仅承接阶段 4 指令微调的线性弛豫动力学延伸，不再重复多域混合主讲）。进入阶段 2 全参数持续预训练后，团队须拍板三项核心调度数学关系：回放与结构隔离的漂移上界、多域混合温度 $T_{\mathrm{mix}}$，以及纯文本回放占比 $\rho_{\mathrm{txt}}$ 的双模态帕累托膝点。

**（1）文本回放与结构隔离的防遗忘上界（教学启发式上界模型）**：可以用“二阶弹簧刚度-位移能量模型”直觉理解下式。在原文本最优权重 $\theta_0$ 附近，文本回放与结构隔离护栏合起来像一根等效刚度为 $k_{\mathrm{eff}} = \rho_{\mathrm{txt}}\kappa_{\mathrm{rep}} + \mu_{\mathrm{iso}}$ 的弹簧；占比 $1 - \rho_{\mathrm{txt}}$ 的音频更新则像外力 $F \propto \sqrt{1 - \rho_{\mathrm{txt}}}\,\bar{g}_{a\to t}$ 把权重往外拽。

按胡克定律，平衡位移 $\Delta\theta \approx F / k_{\mathrm{eff}}$，权重偏离谷底产生的弹性势能（即文本损失增量）正比于 $\frac{1}{2}k_{\mathrm{eff}}(\Delta\theta)^2 \propto F^2 / k_{\mathrm{eff}} = \frac{1 - \rho_{\mathrm{txt}}}{\rho_{\mathrm{txt}}\kappa_{\mathrm{rep}} + \mu_{\mathrm{iso}}}\bar{g}_{a\to t}^2$。叠加显式 KL 锚定项后，便得到指导调参的**教学启发式防遗忘上界模型（量级趋势口径：用于比较不同回放占比与隔离刚度下的相对降幅趋势，非特定基准的 1:1 绝对误差预报）**：

$$
\Delta \mathcal{L}_{\mathrm{txt}}
\le \frac{1 - \rho_{\mathrm{txt}}}{\rho_{\mathrm{txt}}\,\kappa_{\mathrm{rep}} + \mu_{\mathrm{iso}}}\,\bar{g}_{a\to t}^{2}
+ \beta_{\mathrm{anchor}}\, D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid \mathbf{X}_t)\,\|\,\pi_0(\cdot \mid \mathbf{X}_t)\right)
\tag{11-10}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\Delta \mathcal{L}_{\mathrm{txt}}$ | 目标 | 持续预训练后纯文本基准交叉熵损失漂移量 | 非负标量（nats），越小遗忘越轻 |
| $\rho_{\mathrm{txt}},\ \kappa_{\mathrm{rep}}$ | 调控/物理量 | 纯文本回放占比与回放恢复刚度系数 | $\rho_{\mathrm{txt}} \in [0, 1]$；$\kappa_{\mathrm{rep}} > 0$（算例 `4.0`） |
| $\mu_{\mathrm{iso}}$ | 架构 | 参数结构隔离刚度（全参 `0`，MoLoRA 冻结 $\to\infty$） | 非负标量 $\in [0, +\infty]$ |
| $\bar{g}_{a\to t}^{2}$ | 物理量 | 音频更新对文本子空间的平均梯度干扰能量 | 非负标量（算例 `0.64`） |
| $\beta_{\mathrm{anchor}},\ D_{\mathrm{KL}}$ | 调控/正则 | KL 锚定系数及当前策略 $\pi_\theta$ 相对初始冻结基座 $\pi_0$ 的文本批 $\mathbf{X}_t$ 散度 | $\beta_{\mathrm{anchor}} \ge 0$（算例 `0.10`）；$D_{\mathrm{KL}} \ge 0$（nats） |

> **30 秒代入验算**：代入 `E11-07` 参数：$\kappa_{\mathrm{rep}} = 4.0$、$\bar{g}_{a\to t}^2 = 0.64$、$\beta_{\mathrm{anchor}} = 0.10$，KL 项按 $0.05(1-\rho_{\mathrm{txt}})$ 缩放，四种配置的漂移上界见下表。需要全参涌现时，可辅以 **DiVA**（`2410.02678`）与 **DeSTA2.5-Audio**（`2507.02768`）自生成蒸馏压低第二项 KL 漂移。

| 调度配置（`E11-07`） | 隔离刚度 $\mu_{\mathrm{iso}}$ | 首项干扰能量项 | KL 锚定项 | 文本漂移上界 $\Delta\mathcal{L}_{\mathrm{txt}}$ |
|---|---:|---:|---:|---:|
| 全参零回放（$\rho_{\mathrm{txt}} = 0.00$） | `0` | $+\infty$（无弹簧拉回） | `0.0050` | **`+∞`**（严重遗忘） |
| 全参低回放（$\rho_{\mathrm{txt}} = 0.10$） | `0` | `0.90×0.64/0.40 = 1.4400` | `0.0045` | **`1.4445`** |
| **全参半回放（$\rho_{\mathrm{txt}} = 0.50$）** | `0` | `0.50×0.64/2.00 = 0.1600` | `0.0025` | **`0.1625`**（直降近 9 倍） |
| **MoLoRA 冻结主干（如 Phi-4）** | $+\infty$ | **`0.0000`** | `0.0000` | **`0.0000`**（零漂移） |

> **失效边界**：式 `(11-10)` 属于局部二阶光滑邻域内的教学上界模型；若阶段 2 初期学习率过高触发梯度爆炸，即使维持 `50%` 纯文本回放也无法阻止文本能力坍塌。

**（2）温度缩放多域语料混合（全书主讲）**：想象从五个大小悬殊的语料水池舀水配制训练批——英语占 `50%` 而稀缺方言仅占 `2%`。按自然容积采样，稀缺方言几乎学不到；若强行五池均分，小池很快被反复舀干导致死记硬背。温度缩放 $p_i \propto D_i^{1/T_{\mathrm{mix}}}$ 用单个平滑旋钮在“自然占比”与“完全均匀”间连续折中，并采用对数平移防万亿级规模浮点上溢：

$$
p_i(T_{\mathrm{mix}}) = \frac{D_i^{1/T_{\mathrm{mix}}}}{\sum_{j=1}^{M} D_j^{1/T_{\mathrm{mix}}}} = \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln D_i - \ln D_{\max})\right)}{\sum_{j=1}^{M}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln D_j - \ln D_{\max})\right)}, \qquad
\kappa_i(T_{\mathrm{mix}}) = \frac{p_i(T_{\mathrm{mix}})}{D_i / \sum_{j=1}^{M} D_j}
\tag{11-11}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $p_i(T_{\mathrm{mix}})$ | 目标 | 温度重加权后第 $i$ 语料域的采样概率 | 标量 $\in (0, 1)$，满足 $\sum_{i=1}^{M} p_i = 1$ |
| $D_i,\ D_{\max}$ | 输入 | 第 $i$ 语料域原始规模及全池最大域规模 | 正标量（token 数或小时数），$D_{\max} = \max_j D_j$ |
| $M$ | 结构 | 参与联合预训练的语料域总数 | 正整数（图 55(a) 取 $M = 5$） |
| $T_{\mathrm{mix}}$ | 调控 | 语料混合温度（`1` 为自然占比，$\to\infty$ 趋于均匀） | 正标量，工业预训练常规取 `1.5～3.0` |
| $\kappa_i(T_{\mathrm{mix}})$ | 结果 | 第 $i$ 域相对自然占比的过采样倍率 | 正标量；稀缺域 $> 1$，高资源主域 $< 1$ |

> **30 秒代入验算**：将图 55(a) 与 `E11-07` 的五域自然占比 `[50%, 25%, 15%, 8%, 2%]` 代入式 `(11-11)`（$T_{\mathrm{mix}}=2$ 平方根为 `7.071, 5.000, 3.873, 2.828, 1.414`，和 `20.186`），给定预算 $B$ 时遍历轮次 $E_i = B p_i / D_i$（`E11-10` 复核）：

| 混合温度 $T_{\mathrm{mix}}$ | 英语主域占比 | 稀缺方言占比 | 稀缺过采样倍率 $\kappa_5$ | 稀缺遍历轮次与状态（`E11-10`） |
|---|---:|---:|---:|---|
| `1.0`（自然原比） | `50.00%` | `2.00%` | `1.00×` | 稀缺域曝光严重不足 |
| **`2.0`（平方根）** | `35.03%` | **`7.01%`** | **`3.50×`** | 平衡甜点，安全区内 |
| **`3.0`（常用上限）** | `29.87%` | **`10.21%`** | **`5.11×`** | `3.83` 轮（守在 4 轮红线内） |
| `5.0`（过热警戒） | `25.8%` | `13.6%` | `6.8×` | **`5.08` 轮**（超 4 轮易死记） |

> **失效边界**：当温度 $T_{\mathrm{mix}}$ 调得过高导致稀缺域遍历轮次 $E_i > 4$ 轮时，模型会转向逐句死记小语料而非泛化跨语种表征；另一方面 $T_{\mathrm{mix}} \to 0^+$ 时全池坍缩至最大单域（若有 $m$ 个并列最大域则等分 $1/m$）。

![图55 温度缩放多域语料混合比例、稀缺方言过采样倍率与文本回放防语音税帕累托膝点曲线](../figures/fig55_ch11_multistage_curriculum_mix.png)

读图 55 两栏联动：① 左栏 `(a)` 直观呈现式 `(11-11)` 对五域 `[50%, 25%, 15%, 8%, 2%]` 的重加权，顶带红虚线标出稀缺方言过采样倍率从 `1.0×`（$T_{\mathrm{mix}}=1$）依次抬至 `3.5×`（$T_{\mathrm{mix}}=2$）、`5.1×`（$T_{\mathrm{mix}}=3$）与 `6.8×`（$T_{\mathrm{mix}}=5$）；② 右栏 `(b)` 对应下方双模态回放曲线，深绿调和均值在 **`0.45–0.60`** 绿色阴影带隆起拱顶并在 **`ρ_txt = 0.55`** 达峰 **`70.86%`**，顶部紫色点线（`MoLoRA 78.0%`）对应业务要求文本严格零掉分的参数隔离路线。

**（3）双模态调和均值与纯文本回放帕累托膝点（全书主讲）**：纯文本回放占比 $\rho_{\mathrm{txt}} \in [0, 1]$ 面临天然拉锯——零回放时文本发生严重“语音税”掉分，满回放时音频能力归零。为何用**调和均值**而非算术平均来锁定最优回放膝点？因为算术平均允许“一项满分、一项归零仍拿 50 分”，而调和均值对短板施加严厉惩罚，任一模态崩塌都会把总分拉向零：

$$
H_{\mathrm{bi}}(\rho_{\mathrm{txt}}) = \frac{2\,\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}})\,\mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})}{\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}}) + \mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})}, \qquad
\rho_{\mathrm{txt}}^{*} = \arg\max_{\rho_{\mathrm{txt}} \in [0, 1]} H_{\mathrm{bi}}(\rho_{\mathrm{txt}})
\tag{11-12}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $H_{\mathrm{bi}}(\rho_{\mathrm{txt}})$ | 目标 | 给定文本回放占比时的文本-音频双模态调和均值 | 标量 $\in [0, 1]$（或 `%`），双项皆零时约定为 `0` |
| $\rho_{\mathrm{txt}},\ \rho_{\mathrm{txt}}^{*}$ | 调控/结果 | 阶段 2 纯文本回放占比与最优帕累托膝点占比 | 标量 $\in [0, 1]$，工业实测共识落在 `0.45～0.55` |
| $\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}})$ | 状态 | 经 $S$ 步续训后保留的纯文本基准准确率 | 标量 $\in [0, 1]$，随 $\rho_{\mathrm{txt}}$ 单调凹增 |
| $\mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})$ | 状态 | 经 $S$ 步续训后习得的音频理解基准准确率 | 标量 $\in [0, 1]$，随 $1 - \rho_{\mathrm{txt}}$ 单调增 |

> **30 秒代入验算**：代入图 55(b) 与 `E11-07` 的 1,000 步续训轨迹（纯文本基线 `78.00%`），四档回放占比的权衡清晰可见（最优膝点 `0.55` 契合 Moshi `50%` 与 MiMo-Audio `52%` 工业实测）：

| 纯文本回放占比 $\rho_{\mathrm{txt}}$ | 文本准确率 $\mathrm{Acc}_{\mathrm{txt}}$ | 音频准确率 $\mathrm{Acc}_{\mathrm{aud}}$ | 双模态调和均值 $H_{\mathrm{bi}}$ | 工程状态 |
|---|---:|---:|---:|---|
| `0.00`（纯音频） | `34.35%`（掉 `43.65 pp`） | `85.29%` | `48.98%` | 严重语音税遗忘 |
| **`0.50`（半回放）** | **`64.49%`** | **`78.20%`** | **`70.69%`** | 紧贴最优高原 |
| **`0.55`（精细最优 $\rho_{\mathrm{txt}}^*$）** | `66.31%` | `76.08%` | **`70.86%`** | **帕累托调和峰值** |
| `1.00`（纯文本） | `78.00%` | `0.00%` | **`0.00%`** | 音频能力归零 |

<details data-pdf-mode="open-compact">
<summary>展开机理：为何纯文本回放曲线在 0.45 到 0.60 区间自然托出平滑拱顶（式 11-12）</summary>

当纯文本恢复速率快于遗忘速率（如 `E11-07` 与第 12 章共用的线性弛豫参数 $\gamma_r = 0.0060 > \gamma_f = 0.0024$，比值 $\eta_r = 2.5$）时，文本稳态保留率对 $\rho_{\mathrm{txt}}$ 呈严格凹曲线：前 `30%～50%` 回放即可收回大部分文本掉分，而音频习得率按 $1 - e^{-\gamma_a(1-\rho_{\mathrm{txt}})S}$ 仅在高回放区才急剧滑坡。两条单调方向相反的凹曲线经式 `(11-12)` 调和组合后，在 `0.45～0.60` 形成宽阔平滑的高原膝点，工程对回放比例小幅波动并不敏感（线性弛豫常微分完整闭式推导详见[第 12 章 §12.1.3](12_multimodal-sft-and-preference.md#sec-12-1-3)）。

</details>

> **失效边界**：若两项基准的满分区间或随机猜测底线悬殊（如 4 选 1 选择题对比开放数学题），直接对原始准确率求调和均值会偏向基线更高的指标；生产选型须先做归一化或附加硬底线约束（如纯文本掉分 $\le 1.5\ \mathrm{pp}$）。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim09_data_mix_replay.html?embed=1" data-sim-title="Sim-09 互动微模拟器：温度缩放多域混合与纯文本回放防遗忘调度">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-09 多域温度混合与纯文本回放防遗忘实验室
      <span class="sim-embed-sub">动手拖动混合温度 T_mix、低资源域规模 D_5 与文本回放占比 ρ_txt（步数 S 100–2000），实时观测有效香农熵 H(p)、低资源提升倍率与 L_1 距离，以及双模态调和均值拱顶与冻结骨干（μ_iso = ∞）零漂移对照</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim09_data_mix_replay.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Sim-09 反例 A 动手剧本（过热温度 + 零回放双崩塌）**：先将混合温度 $T_{\mathrm{mix}}$ 推至 `5.0`，观察稀缺域过采样倍率飙至 `6.8×`、撞穿 4 轮过拟合警戒线；再把纯文本回放占比 $\rho_{\mathrm{txt}}$ 拖到 `0.00`，看文本准确率骤降 `43.65 pp` 触发严重语音税，随后拉回 `0.50–0.55` 核验双模态调和均值拱顶峰值（`70.86%`）并与冻结骨干（$\mu_{\mathrm{iso}}=\infty$）零漂移对照。

---

<a name="sec-11-6"></a>

## 11.6 失效边界总账与 8 道零 GPU 动手练习

<a name="sec-11-6-1"></a>

### 11.6.1 本章数据工程与预训练失效边界总账

| 失效模式 | 触发条件（可证伪边界） | 典型工程后果 | 标准化防御动作 |
|---|---|---|---|
| **纯语音冷启动算力税** | 以 $> 25\ \mathrm{Hz}$ 多码本从零预训语言能力 | `50 Hz` 八码本按码率估算约为文本预算 `133×`，参数缩水 `9.1×` | 固定任务比较低帧率语义码本、文本初始化与音文交错 |
| **混合仓库 NC / SA 传染** | 整包加载 `Emilia-Dataset`、`People's Speech` 或 `WavCaps` 未按分片过滤 | 商用模型权重遭 `CC-BY-NC` / `SA` / BBC SFX 污染 | 编入四层许可硬 CI 门禁，严格限定 `Emilia-YODAS/` 与 `CC-BY` 子集 |
| **DNSMOS 过严误杀多样性** | 预训练门限抬至 $\tau_{\mathrm{dns}} \ge 3.5\text{–}4.0$ | 时长存活跌至 `4%～22%`，`q=3.20` 温暖情绪声误删 `95.22%` | 预训练守 $\tau_{\mathrm{dns}} = 3.0$ 拐点，按声线抽检被拒样本 |
| **声学近重复与说话人泄露** | 仅靠文件名或转写去重而缺声学 LSH 与声纹聚类 | 评测集虚高，零样本克隆在陌生人上掉分 | 部署 $b=16, r=8$ 4-gram MinHash + 声纹余弦 $\ge 0.75$ 互斥切分 |
| **音画错位与离屏旁白污染** | 未按镜头切分与 ITU-R BT.1359-1（$\Delta_{\mathrm{AV}} \in [-125, +45]\ \mathrm{ms}$）门控 | 模型学会忽略声画对应或生成口型漂移视频 | `PySceneDetect` + `Synchformer` 同步边距 $\ge 0.20$ 分流 |
| **递归合成语音韵律塌缩** | 纯合成自反馈递归迭代（$\rho_{\mathrm{real}} = 0, 0 < \alpha < 1$） | 韵律方差按 $\alpha^g$ 趋零（`8` 代跌至 `25.14%`），丧失抑扬换气 | 混入 $\ge 25\%\text{–}50\%$ 真人锚点并按域核查尾部多样性 |
| **温度过拟合与文本遗忘** | $T_{\mathrm{mix}} \ge 5$ 使稀缺域超 4 轮，或全参续训仅留 `5%` 文本回放 | 稀缺域死记原句；`1,000` 步文本掉分 `39.20 pp` | 温度守 `1.5～3.0`，全参续训配 `45%～55%` 文本回放或切 MoLoRA |

> **开训前核查**：逐片核对授权台账与撤回索引；抽查打包批次是否传入 `cu_seqlens` 并按段重置 RoPE；用精确搬运片段与同说话人不同句双测防污染；统计实际抽到的纯文本与真人语音比例，结合验证集结果微调。

<a name="sec-11-6-2"></a>

### 11.6.2 本章 8 道零 GPU 动手练习（`E11-01` ～ `E11-08`）

本章纯 NumPy 零 GPU 实验核位于 [`data_pretraining.py`](../codes/chapters/ch09/core/data_pretraining.py)，统一入口位于 [`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py)（正文覆盖 `E11-01`～`E11-08`，另附 `E11-09`～`E11-12` 四道 CLI 扩展题，可用 `--list` 查看）。推荐优先使用统一语义入口 `omni_lab.py` 按现行题号运行：

```bash
# 主推：按现行题号单题运行并打印每一步中间变量追踪（自动映射至 ch09 代码包）
.venv/bin/python scripts/omni_lab.py run E11-01 --trace
# 全章 12 题一键汇总（8 道正文题 + 4 道 CLI 扩展题）
.venv/bin/python scripts/omni_lab.py run ch11
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --tier 2 --trace
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --json
```

正文展开 5 道核心生产练习（`E11-01`、`E11-02`、`E11-04`、`E11-07`、`E11-08`），其余 3 道专题练习（`E11-03`、`E11-05`、`E11-06`）折叠于下方拓展抽屉中。

| 练习层级 | 题号范围 | 对应小节与核心公式 | 能力目标与先修定位 |
|---|---|---|---|
| **T1 热身入门** | `E11-01` | §11.1，式 `(11-1)`～`(11-2)` | 算清语音比特效率、Chinchilla 缩放税与 SALAD 蒸馏梯度 |
| **T2 手推精算** | `E11-02`～`E11-04` | §11.2～§11.4.1，式 `(11-3)`～`(11-5)` | 手推 10 片段清洗漏斗、4-gram MinHash LSH 与四层许可门禁 |
| **T3 机理实验** | `E11-05`～`E11-07` | §11.4.2～§11.5，式 `(11-6)`～`(11-12)` | 验证音画同步窗、十代合成塌缩、四模态均衡与温度/回放膝点 |
| **T4 系统设计** | `E11-08` | §11.3.3、§11.5.2，式 `(11-9)` | 核算 ARIA 语速交错边界、WebDataset 吞吐与 `varlen` 打包 |

<a id="e11-01"></a>

#### E11-01：`[T1 热身 · 纸笔手算+脚本复核]` 语音与文本信息密度、缩放律预算与 SALAD 前向 KL 对齐

以 1,000 小时英语口语为基准（文本 `3.5 tok/s`、$H_{\mathrm{text}} = 30.0\ \mathrm{bit/s}$），按式 `(11-1)` 与 `(11-2)` 完成：① 对比 12.5 Hz 单码本（$V=2048$）、12.5 Hz 8 码本 Mimi（$V=2048$）与 50.0 Hz 8 码本 RVQ（$V=1024$）的 $\eta_{\mathrm{sem}}$、总 token 量与等损失算力倍率；② 在 $C = 6 N D = 10^{21}\ \mathrm{FLOPs}$（Chinchilla $E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$）下对比纯文本最优 $(N^*, D^*, L^*)$ 与 50 Hz 8 码本纯语音的最优损失；③ 在确定性 `(B=4, V=6)` 批次（$\lambda_{\mathrm{ce}} = 0.25$）核验 SALAD 损失与解析梯度误差。复现命令：`.venv/bin/python scripts/omni_lab.py run E11-01 --trace`。

> **做前直觉预判**：把 50 Hz 8 码本压成 12.5 Hz 单码本，码率缩减近 `30×`；固定算力下高稀释纯语音应把最优参数规模砍到纯文本的约十分之一。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示**：1,000 h 折合 $3.6 \times 10^6\ \mathrm{s}$（文本 `12.60M` token）；$V = 2048 \Rightarrow 11\ \mathrm{bit/token}$，$V = 1024 \Rightarrow 10\ \mathrm{bit/token}$，勿漏乘 $Q_{\mathrm{eff}}$。
- **信息密度总表**：12.5 Hz 单码本 `137.5 bit/s`、`45.00M` token、$\eta_{\mathrm{sem}} = 21.82\%$（**`4.5833×`**）；12.5 Hz Mimi `1,100.0 bit/s`、`360.00M` token、$\eta_{\mathrm{sem}} = 2.73\%$（**`36.6667×`**）；50 Hz 8 码本 `4,000.0 bit/s`、`1,440.00M` token、$\eta_{\mathrm{sem}} = 0.75\%$（**`133.3333×`**），由 50 Hz 8 码本压至 12.5 Hz 单码本降幅 **`29.09×`**。
- **最终答案**：$C = 10^{21}\ \mathrm{FLOPs}$ 下纯文本最优 $N^* = \mathbf{1.8242\ \mathrm{B}}, D^* = \mathbf{91.3634\ \mathrm{B}}, L^* = \mathbf{2.32888}$，50 Hz 纯语音最优损失滞留 **`3.04426`**（有效语义 `6.244 B`）；SALAD 教师熵 **`2.1541 bit`**，前向 KL **`0.17932`**，CE **`1.17729`**，总损失 **`0.47364`**，解析梯度与中心差分误差 **`1.556e-12`**。

</details>

<a id="e11-02"></a>

#### E11-02：`[T2 手推 · 纸笔手算+脚本复核]` 10 片段 Emilia `S1–S6` 野生音频清洗漏斗与 DNSMOS 代理误差

对 §11.3.1 表中 10 条总时长 `180.0 s`（`0.0500 h`）的模拟片段 `C01`～`C10` 执行 `S1–S6`（削波 `<0.10%`、分离后 `SNR >= 2 dB`、重叠 `<= 0.20`、时长 `3–30 s`、`DNSMOS >= tau_dns` 且 `SNR >= 10 dB`、`WER <= 0.25`）：① 在 $\tau_{\mathrm{dns}} = 3.0$ 列出逐级留存、$r_k$ 与式 `(11-3)` 连乘恒等式，求精确度/召回率/F1；② 扫描 $\tau_{\mathrm{dns}} \in \{2.0, 2.5, 3.0, 3.5, 4.0\}$，并按式 `(11-4)` 计算 $q = 3.20$（$\sigma_q = 0.18$）在 `3.0` 与 `3.5` 下的误删率；③ 核验 `500,000 h` 原始音频在六级通过比 `(0.95, 0.97, 0.76, 0.75, 0.78, 0.88)` 下的产出时长。复现命令：`.venv/bin/python scripts/omni_lab.py run E11-02 --trace`。

> **做前直觉预判**：六关连乘后约剩三分之一强；当门限从 `3.0` 抬至 `3.5`，`q=3.20` 温暖情绪人声的误删率应从约一成飙升至九成五以上。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示**：先分离再打分（`C02` 经 `S2` 由 `2.45` 升至 `3.45`）；误删率为 $1 - \Phi((q - \tau_{\mathrm{dns}})/\sigma_q)$。
- **关键一步**：$\tau_{\mathrm{dns}} = 3.0$ 逐级留存 `180.0 → 165.0 → 149.0 → 127.0 → 125.0 → 85.0 → 65.0 s`（`0.018056 h`，留存 `C02/C09/C10`），总存活率 **`36.1111%`**（连乘误差 `3.469e-18`），最终精确度/召回率/F1 均为 **`1.0000`**。
- **最终答案**：门槛扫描精确度/召回率依次为 `2.0`（`60.0%/100.0%`）、`2.5`（`75.0%/100.0%`）、**`3.0`（`100.0%/100.0%`，`q=3.20` 误删 `13.33%`）**、`3.5`（`100.0%/33.33%`，`C02/C09` 误删，式 11-4 误删 **`95.22%`**）、`4.0`（`0.0%/0.0%`）；50 万小时产出 **`180,267.52 h`**。

</details>

<a id="e11-04"></a>

#### E11-04：`[T2 手推 · 纸笔手算+脚本复核]` 六源多模态预训练四层数据许可传染与评测防污审计

沿用 §11.2.2 筛选规则并将 LibriSpeech 扩至 `960 h`，六源合计 `128,522.3 h`（`LibriSpeech 960`、`Emilia 101,654`、`WenetSpeech 10,000`、`AudioSet 5,800`、`GigaSpeech 10,000`、`FSD50K 108.3 h` 洁净占比 `78%`）；另对 6 条候选训练音频做防污审计（1 条搬运 + 1 条同说话人不同句，声纹余弦 `0.999`，门槛 `0.75`）。核算直接混训商用安全性、过滤后洁净时长占比及两级防污残余泄露率。复现命令：`.venv/bin/python scripts/omni_lab.py run E11-04 --trace`。

> **做前直觉预判**：逾十万小时大库多为非商用协议，严格过闸后商用洁净占比应不足 `1%`；只跑 4-gram 去重挡不住“同人念不同句”，须靠声纹聚类才清零泄露。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示**：许可传染是逻辑与；LSH 剔除搬运项后剩余分母缩为 `5`（`1/5 = 20.00%` 而非 `1/6`）。
- **关键一步**：`naive_mix_commercial_safe = False`（1 `PASS`、1 `CONDITIONAL_FILTER`、4 `BLOCK`）；免过滤洁净 `960.0 h`，叠加 `FSD50K` 过滤后 `84.474 h` 共 **`1,044.474 h`**（占比 **`0.8127%`**，拦截 `127,477.826 h`）。脚本 `extension_five_sources` 另含五源 `741,000 h` 保留 `96,034 h`（`12.96%`）。
- **最终答案**：原始泄露率 `2/6 = 33.33%` → 仅 LSH 后 **`1/5 = 20.00%`** → 叠加声纹门槛 `0.75` 后残余 4 条泄露率 **`0.00%`**（门槛抬至 `1.0` 则同说话人漏过仍为 `20.00%`）。

</details>

<a id="e11-07"></a>

#### E11-07：`[T3 实验 · 纸笔手算+脚本复核]` 四模态损失重加权、温度混合与文本回放帕累托膝点

围绕式 `(11-8)`、`(11-10)`、`(11-11)` 与 `(11-12)` 完成联合核算：① 对比 `35/0/125/5120` 与 `40/125/2560` 两批次在 $\gamma = 0, 0.5, 1.0$ 下的文本+音频梯度份额与放大倍率；② 扫描 $\rho_{\mathrm{txt}} \in \{0.00, 0.10, 0.25, 0.50, 0.75, 1.00\}$ 的文本准确率、语音税、双模态调和均值与式 `(11-10)` 漂移上界（对照 MoLoRA $\mu_{\mathrm{iso}} \to \infty$）；③ 核算五域 `[50%, 25%, 15%, 8%, 2%]` 在 $T_{\mathrm{mix}} = 2, 3$ 下稀缺方言的过采样倍率。复现命令：`.venv/bin/python scripts/omni_lab.py run E11-07 --trace`。

> **做前直觉预判**：$\gamma = 0.5$ 按平方根压低高帧率视频后，文本与音频话语权应抬升 4～6 倍；纯文本回放占比在 `50%～55%` 附近应托出双模态调和均值最高峰。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示**：缺失模态 `img = 0` 须先剔除出 $\mathcal{M}_{\mathrm{act}}$ 防 $0^{-\gamma}$ 奇异；$\omega_m \equiv 1$ 时模态份额正比于 $N_m^{1-\gamma}$。
- **关键一步**：`35/0/125/5120` 批在 $\gamma=0$ 时视频占 `96.97%`（文本+音频 `3.03%`），$\gamma=0.5$ 时文本+音频跃升至 **`19.29%`**（$\gamma=1.0$ 三活跃模态各 `33.33%`）；`40/125/2560` 批文本+音频由 `6.06%` 升至 **`25.70%`**（放大 **`4.2451×`**）。
- **最终答案**：$\rho_{\mathrm{txt}} = 0$ 时文本跌至 **`34.35%`**（语音税 `-43.65 pp`）、上界发散；`0.10` 上界 **`1.4445`**；`0.50` 文本 **`64.49%`**、音频 **`78.20%`**、调和均值 **`70.69%`**、上界 **`0.1625`**；精细最优膝点 **$\rho_{\mathrm{txt}}^* = 0.55$**（峰值调和 **`70.86%`**），MoLoRA 漂移严格 **`0.0`**。五域稀缺方言 `2%` 在 $T_{\mathrm{mix}} = 2$ 放大 **`3.50×`**（`7.01%`），在 $T_{\mathrm{mix}} = 3$ 放大 **`5.11×`**（`10.21%`）。

</details>

<a id="e11-08"></a>

#### E11-08：`[T4 系统 · 纸笔手算+脚本复核]` ARIA 自适应速率交错与 WebDataset / `varlen` 打包计算器

综合核算三项系统指标：① **ARIA（式 `11-9`）**：$f_r = 12.5\ \mathrm{Hz}$、4 块 $n_{\mathrm{txt}}=4$、`[2.0, 6.0]`、语速 `(5.0, 3.5, 1.5, 8.0) tok/s`，求各块音频 token、总长与最大等待；② **存储吞吐**：`100,000` 条 `256 KiB` 音频对比 POSIX（3 IOPS/文件、上限 `3,000 IOPS`）与 WebDataset（1,000 条/片、`1,200 MiB/s`、开片 `0.5 ms`）；③ **`varlen` 打包**：核算 `[4, 6, 5, 40] s`（`12.5 Hz`）与 512 条重尾语料（2048 容器）的补零浪费、加速比与跨样本泄漏。复现命令：`.venv/bin/python scripts/omni_lab.py run E11-08 --trace`。

> **做前直觉预判**：顺序分片应把元数据请求砍掉数千倍、让带宽贴近 `1,200 MiB/s` 上限；`varlen` 无填充打包应把近七成补零浪费压到约 `2%` 且跨样本零泄漏。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示**：ARIA 向上取整 $\lceil \cdot \rceil$（块 2 得 `15`）；降序打包 `[500, 75, 63, 50]` 得前缀和 `cu_seqlens`。
- **最终答案**：① ARIA 分配 **`[10, 15, 24, 8]`**（总长 **`73`** token），上限钳位将最大单块等待由 **`2,720.0 ms`** 压至 **`1,920.0 ms`**；② WebDataset 将元数据操作由 `300,000` 压至 `100`（减 **`3,000×`**），有效带宽由 **`250.00 MiB/s`** 升至 **`1,197.13 MiB/s`**（提速 **`4.7885×`**）；③ 4 片段玩具例朴素浪费 **`65.60%`**，`cu_seqlens = [0, 500, 575, 638, 688]`，注意力加速 **`3.8154×`**；512 条重尾语料浪费由 **`69.35%`** → 8 桶 **`17.13%`**（`4.40×`）→ `varlen` **`2.15%`**（净降 `67.21 pp`，加速 **`6.57×`**），跨样本泄漏严格 **`0.0`**。

</details>

<details>
<summary>拓展练习：声学去重、音画同步与递归合成塌缩（共 3 题：E11-03、E11-05、E11-06）</summary>

<a id="e11-03"></a>

#### E11-03：`[T2 手推 · 纸笔手算+脚本复核]` 音频 Token 4-Gram 切片 Jaccard 与 MinHash LSH 分带召回曲线

给定 $A = (12, 45, 7, 99, 3, 18, 42, 7, 55, 11)$、$B = (12, 45, 7, 99, 3, 18, 42, 7, 55, 88)$ 与 $C = (91, 4, 62, 18, 42, 7, 55, 33, 8, 19)$，手算 4-gram Jaccard 并按式 `(11-5)` 对比配置 A（$b=16, r=8$）与配置 B（$b=32, r=4$）在 $s \in \{0.85, 0.80, 0.75, 0.30\}$ 的碰撞概率。复现命令：`.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-03 --trace`。

- **参考答案**：$s(A, B) = 6/8 = \mathbf{0.750000}$，$s(A, C) = 1/13 = \mathbf{0.076923}$；128 维实测 $\hat{J}(A, B) = \mathbf{0.7578}$（命中 `1/16` 带），$\hat{J}(A, C) = 0.0625$（`0/16` 带）。配置 A：$s^* = \mathbf{0.707107}$，$P_{\mathrm{hit}} = \mathbf{99.3842\% / 94.7049\% / 81.5070\% / 0.1049\%}$；配置 B：$s^* = \mathbf{0.420448}$，$P_{\mathrm{hit}} = 0.999999999945 / 0.9999999525 / 0.9999948294$，但在 $s = 0.30$ 误撞飙升至 **`22.9145%`**。

<a id="e11-05"></a>

#### E11-05：`[T3 实验 · 脚本复核]` Synchformer 5 时延音画对齐过滤与 ITU-R BT.1359 同步窗

按式 `(11-6)` 构造 `25 fps`、80 帧 16 维音画序列，含滞后量 $\tau_{\mathrm{lag}} \in \{-240, -120, 0, +80, +200\}\ \mathrm{ms}$（对应 $\Delta_{\mathrm{AV}} \in \{+240, +120, 0, -80, -200\}\ \mathrm{ms}$，噪声标准差 `0.35`）的 5 条正面说话人视频与 1 条离屏旁白，以 $\Delta_{\mathrm{AV}} \in [-125, +45]\ \mathrm{ms}$ 及 `SyncMargin >= 0.20` 门控。复现命令：`.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-05 --trace`。

- **参考答案**：5 个真实滞后 100% 精确恢复（最小边距 **`0.8986`**，`0 ms` 峰值 `0.9383`，`+80 ms` 峰值 `0.9416`）；ITU 掩码 `[False, False, True, True, False]`，仅 `0 ms` 与 `+80 ms` 滞后入库（`n_passed = 2`）；离屏旁白随机假峰落于 `+80 ms` 但峰值 `0.026`、**`SyncMargin = 0.0205 < 0.20`**，正确路由 **`ROUTE_AUDIO_ONLY`**。

<a id="e11-06"></a>

#### E11-06：`[T3 实验 · 纸笔手算+脚本复核]` 递归合成数据模型塌缩 Gen 0→Gen 10 演化与稳态不动点

按式 `(11-7)` 设 $\sigma_0^2 = 1.0, \gamma_{\mathrm{dec}} = 0.85, n_{\mathrm{eff}} = 100$，追踪 $\rho_{\mathrm{real}} \in \{0.00, 0.25, 0.50\}$ 的十代演化与稳态不动点，并核验 $\alpha = 0.82$ 工况下 $\rho = 0$ 第 8 代与 $\rho = 0.30$ 稳态。复现命令：`.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-06 --trace`。

- **参考答案**：$\alpha_{\mathrm{eff}} = \mathbf{0.8415}$；$\rho = 0.00$ 时 Gen 10 **`0.178050`**、稳态 **`0.000000`**；$\rho = 0.25$ 时 Gen 10 **`0.680968`**、稳态 **`0.677736`**（差 `0.003231`）；$\rho = 0.50$ 时 Gen 10 **`0.863209`**、稳态 **`0.863185`**（差 `2.40e-05`）；闭式与递推最大误差 **`1.11e-16`**。$\alpha = 0.82$ 时 $\rho=0$ 第 8 代为 **`20.4414%`**，$\rho=0.30$ 稳态为 **`70.4225%`**。

</details>

> **本章如果只记住 3 件事 & 下一章阅读导航**
>
> 1. **避开纯语音冷启动百倍缩放税**：用预训练文本主干初始化 + 低帧率语义码本 + 跨模态前向 KL 蒸馏，才能把算力效率拉回文本量级。
> 2. **入库先过四层许可、清洗拐点与两级防污**：商用必须严守“代码/教师权重/原音频分片/同意溯源”四层门禁，DNSMOS 守在 `3.0` 拐点防误杀情感副语言，去重配 `MinHash LSH + 声纹互斥`，合成语料常留 `25%～50%` 真人锚点防韵律塌缩。
> 3. **多模态联训靠 `varlen` 打包、均衡损失与半回放防遗忘**：用顺序分片和带 `cu_seqlens` 的无填充打包消灭七成补零浪费，用 $\gamma=0.5$ 压住视频淹没、用 $T_{\mathrm{mix}}\in[1.5,3.0]$ 调度稀缺域，并在阶段 2 全参续训保持 `45%～55%` 纯文本回放（或改 MoLoRA 零漂移）。
>
> **实战手册衔接与下一章导航**：端到端双语清洗、声学 MinHash、四层许可与 `ms-swift` LoRA 实操见 **[HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)**，88 项语料台账见 **[全景生态看板](../site/ecosystem.html)** 与 **[HB-06 §1A](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)**，分布式脚本见 **[HB-03 §4](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)**。下一站进入 **[第 12 章：多模态指令微调、反遗忘防线与离线偏好优化](12_multimodal-sft-and-preference.md)**，随后在 **[第 13 章](13_audio-reinforcement-learning.md)** 深入在线音频强化学习与全双工 `DuplexPO`。

---

## 原始资料与延伸阅读

1. **语音缩放律与样本高效对齐**：Cuervo, S. & Marxer, R. (2024), *Scaling Properties of Speech Language Models* ([arXiv:2404.00685](https://arxiv.org/abs/2404.00685)); Hassid, M. et al. (2023), *TWIST* ([arXiv:2305.13009](https://arxiv.org/abs/2305.13009)); Rubenstein, P. K. et al. (2023), *AudioPaLM* ([arXiv:2306.12925](https://arxiv.org/abs/2306.12925)); Nguyen, T. A. et al. (2024), *Spirit LM* ([arXiv:2402.05755](https://arxiv.org/abs/2402.05755)); Udandarao, V. et al. (2025), *SpeLangy* ([arXiv:2510.20860](https://arxiv.org/abs/2510.20860)); Cuervo, S. et al. (2025), *SALAD* ([arXiv:2510.13632](https://arxiv.org/abs/2510.13632))。
2. **旗舰开源语音、对话、长音频、CoT 与指令语料**：Gemmeke, J. F. et al. (2017), *Audio Set* (ICASSP 2017); Ardila, R. et al. (2019), *Common Voice* ([arXiv:1912.06670](https://arxiv.org/abs/1912.06670), v28.0 released 2026-12-14 on Mozilla Data Collective); Wang, C. et al. (2020), *CoVoST 2* ([arXiv:2007.10310](https://arxiv.org/abs/2007.10310)); Zhang, B. et al. (2021), *WenetSpeech* ([arXiv:2110.03370](https://arxiv.org/abs/2110.03370)); Galvez, D. et al. (2021), *The People's Speech* ([arXiv:2111.09344](https://arxiv.org/abs/2111.09344)); Mei, X. et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Kang, W. et al. (2023), *Libriheavy* ([arXiv:2309.08105](https://arxiv.org/abs/2309.08105)); Rashid, M. M. et al. (2023), *NonSpeech7k*, *IET Signal Processing* ([DOI:10.1049/sil2.12233](https://doi.org/10.1049/sil2.12233)); Rauch, L. et al. (2024), *BirdSet* ([arXiv:2403.10380](https://arxiv.org/abs/2403.10380)); Ma, L. et al. (2024), *WenetSpeech4TTS* ([arXiv:2406.05763](https://arxiv.org/abs/2406.05763)); Richter, J. et al. (2024), *EARS* ([arXiv:2406.06185](https://arxiv.org/abs/2406.06185)); He, H. et al. (2024/2025), *Emilia & Emilia-YODAS* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907)); Xie, Z. & Wu, C. (2024), *VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Li, Y. et al. (2024), *OmniBench & OmniInstruct* ([arXiv:2409.15272](https://arxiv.org/abs/2409.15272)); Bai, J. et al. (2024), *AudioSetCaps* ([arXiv:2411.18953](https://arxiv.org/abs/2411.18953)); Ma, Z. et al. (2025), *Audio-CoT* ([arXiv:2501.07246](https://arxiv.org/abs/2501.07246)); Koluguri, N. R. et al. (2025), *Granary* ([arXiv:2505.13404](https://arxiv.org/abs/2505.13404)); Agrawal, V. et al. (2025), *Seamless Interaction* ([arXiv:2506.22554](https://arxiv.org/abs/2506.22554)); Goel, A. et al. (2025), *Audio Flamingo 3 / AudioSkills-XL / LongAudio-XL* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); Zheng, X. et al. (2025), *SAP* ([arXiv:2507.22047](https://arxiv.org/abs/2507.22047)); Bai, B. et al. (2025), *SynParaSpeech* ([arXiv:2509.14946](https://arxiv.org/abs/2509.14946)); Tu, W. et al. (2025), *UltraVoice* ([arXiv:2510.22588](https://arxiv.org/abs/2510.22588)); Cheng, D. et al. (2026), *AR-Omni & AR-Omni-Instruct* ([arXiv:2601.17761](https://arxiv.org/abs/2601.17761)); Nakata, W. et al. (2026), *DuplexChat* ([arXiv:2607.04941](https://arxiv.org/abs/2607.04941)); HKUSTAudio (2026), *COT-TTS* ([arXiv:2609.22697](https://arxiv.org/abs/2609.22697)); Chen, W. et al. (2026), *YODAS v3* ([arXiv:2609.29448](https://arxiv.org/abs/2609.29448)); Ni, Q. et al. (2026), *Emilia2* ([arXiv:2611.13614](https://arxiv.org/abs/2611.13614))。
3. **清洗漏斗、流式加载、音画同步与模型塌缩**：Chung, J. S. & Zisserman, A. (2016), *SyncNet* (ACCV 2016); Bredin, H. et al. (2019), *pyannote.audio* ([arXiv:1911.01255](https://arxiv.org/abs/1911.01255)); Reddy, C. K. A. et al. (2020/2021), *DNSMOS* ([arXiv:2010.15258](https://arxiv.org/abs/2010.15258), [arXiv:2110.01763](https://arxiv.org/abs/2110.01763)); Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Saeki, T. et al. (2022), *UTMOS* ([arXiv:2204.02152](https://arxiv.org/abs/2204.02152)); Bain, M. et al. (2023), *WhisperX* ([arXiv:2303.00747](https://arxiv.org/abs/2303.00747)); Lu, W.-T. et al. (2023), *BS-RoFormer* ([arXiv:2309.02612](https://arxiv.org/abs/2309.02612)); Iashin, V. et al. (2024), *Synchformer* ([arXiv:2401.16423](https://arxiv.org/abs/2401.16423)); Shumailov, I. et al. (2024), *AI models collapse when trained on recursively generated data*, *Nature* 631:755–759 ([DOI:10.1038/s41586-024-07566-y](https://doi.org/10.1038/s41586-024-07566-y)); Medennikov, I. et al. (2025), *Streaming Sortformer* ([arXiv:2507.18446](https://arxiv.org/abs/2507.18446)); Qwen-Audio-3.1-Captioner (2026, [arXiv:2612.14740](https://arxiv.org/abs/2612.14740))。
4. **四模态联合预训练课程与防遗忘旗舰系统**：Gemini Team (2024/2025), *Gemini 1.5 / 2.5* ([arXiv:2403.05530](https://arxiv.org/abs/2403.05530), [arXiv:2507.06261](https://arxiv.org/abs/2507.06261)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Zeng, A. et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025), *Qwen2.5-Omni / Qwen3-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215), [arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); KimiTeam (2025), *Kimi-Audio* ([arXiv:2504.18425](https://arxiv.org/abs/2504.18425)); Lu, K.-H. et al. (2025), *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Xiaomi MiMo-Audio Core Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Qwen Team (2026), *Qwen3.5-Omni* ([arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393))。
