# 第 7 章 · 通用音频理解、情感副语言、声学推理与机理可解释性

🌐 **简体中文** ｜ [English](../chapters_en/07_audio-understanding-reasoning.md)

想象一段十秒的街头录音：由远及近的警笛声压着渐密的雨点，背景里有人拖长语调冷笑一句“做得真棒啊”。如果系统只把人声压成纯文字，语调里的反讽、背景里的因果线索与精确的事件先后顺序都会在文本瓶颈处彻底流失。

前几章已经搭好语音与全模态底座：[第 4 章](04_asr-translation-speaker.md)解决“听写转写”，[第 5 章](05_tts-speech-generation.md)解决“语音合成”，[第 6 章](06_multistream-omni-architectures.md)则通过多流自回归、Thinker–Talker 双脑解耦与稀疏混合专家（MoE）完成“听说合脑”的统一全模态主干。本章紧接第 6 章，回答全模态智能的下一道核心命题：如何让模型真正听懂万千环境音与音乐结构、识别字面之外的情感副语言、在长思维链中守住声学证据而不被文本先验带偏，并打开黑箱定位幻觉回路。

> **前置门槛与阅读指引**：本章属于 **关卡 2b（Gate 2b）**，默认读者已掌握第 0 章余弦相似度、Softmax、交叉熵与线性代数，并了解第 2 章听觉前端与第 6 章全模态主干。首遍主干顺读 **§7.1～§7.4** 与 **§7.6**，标有 `[★★ 进阶选读]` 的 **§7.5**（机理可解释性与 AudioSAE）及各节折叠推导可留待二遍精读。凡涉及可验证奖励强化学习（RLVR）或组相对策略优化（GRPO）之处均作为黑箱接口归口[第 13 章 §13.2](13_audio-reinforcement-learning.md#sec-13-2) 与附录 C §23.1。零 GPU 验证代码位于 [`chapter07_experiments.py`](../codes/chapters/ch07/chapter07_experiments.py)，全量模型榜单与许可核查见[全景生态看板](../site/ecosystem.html)、[HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) 与 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)，配套互动实验见 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html) 与 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html)。

### 本章核心符号速查

| 符号 | 中文含义与工程角色 | 维度 / 单位 / 索引约定 |
|---|---|---|
| $\hat{\mathbf{a}}_i,\ \hat{\mathbf{t}}_j,\ T_{\mathrm{temp}}$ | 单位化音频/文本嵌入、对比温度 | $\in\mathbb{R}^d$（$\Vert \cdot\Vert _2=1$），$T_{\mathrm{temp}}>0$（CLAP 经典取 $0.07$） |
| $S_{ij},\ L_{ij},\ \mathcal{L}_{\mathrm{CLAP}}$ | 余弦相似度、温度缩放对数几率、对称损失 | $S_{ij}\in[-1,1]$，$L_{ij}=S_{ij}/T_{\mathrm{temp}}$，单位 $\mathrm{nats}$ |
| $\mathbf{x}[\ell],\ \bar{\mathbf{x}},\ f_r$ | 第 $\ell$ 帧声学特征、全局均值谱、输出帧率 | 帧索引 $\ell\in\{1,\dots,T\}$，帧率单位 $\mathrm{Hz}$ |
| $f_0[\ell],\ \mathrm{Jitter}_{\mathrm{rel}},\ f_{\mathrm{cent}}[\ell]$ | 基频、相对基频微扰、活跃帧谱质心 | $f_0, f_{\mathrm{cent}}$ 单位 $\mathrm{Hz}$；微扰无量纲 |
| $\alpha^*,\ \Delta_a,\ \Delta_t$ | 文本捷径翻转阈值、声学与文本领先边距 | $\alpha^*\in(0,1)$，$\Delta_a,\Delta_t>0$ |
| $T_a,\ s,\ L_{\mathrm{cot}},\ A_{\mathrm{aud}}(s)$ | 音频键数、解码步、思维链长度、单步音频注意力 | 统一标定 $T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$ |
| $\tilde{\mathbf{H}}^{(l)},\ \mathrm{IE}(l),\ \gamma$ | 第 $l$ 层中心化隐藏态、因果间接效应、SAE 抑制强度 | 网络层用 $l\in\{1,\dots,L\}$（避让帧号 $\ell$）；$\gamma=1-\alpha$ |

---

<a name="sec-7-1"></a>

## 7.1 广义声学感知与 CLAP 对比对齐

在大型音频语言模型出现之前，通用音频理解由四类时间粒度各异的基础任务支撑：**音频标签分类（Audio Tagging）**只回答片段里有哪些声音（如 527 类 AudioSet 的片段级 mAP）；**声音事件检测（SED）**要求精确输出起止时间戳（帧级 F1 与 IoU）；**声学场景分类（ASC）**判别整体录音场所；**音频文本检索与自动音频字幕（AAC）**则在声波与自由描述之间建立跨模态映射（代表语料包括 AudioCaps、Clotho 与 WavCaps）。

主流通用声学编码器沿着“分块自注意力与自监督掩码”完成奠基：**AST**（`arXiv:2104.01778`）把梅尔声谱图切成 $16\times 16$ 二维小块排成序列送入纯 Transformer；**PaSST**（`arXiv:2110.05069`）在训练时随机整行或整列丢弃频带与时间帧（Patchout），大幅削减计算开销；**BEATs**（`arXiv:2212.09058`）以迭代声学离散器生成离散标签做掩码预测，擅长非人声语义；**EAT**（`arXiv:2401.03497`）联合句级与帧级目标实现高效预训练。

为了打破封闭类别表，**对比语言音频预训练（CLAP）**家族把声音与文字共同投影到单位超球面，将零样本分类与跨模态检索统一为一次内积查询。该谱系从初代 CLAP（`2206.04769`）起步，经采用 HTSAT 与变长特征融合的 **LAION-CLAP**（`2211.06687`），扩展至 460 万音文对规模的 **MS-CLAP**（`2309.05767`）。

<a name="sec-7-1-1"></a>

### 7.1.1 批内对称 InfoNCE 损失、超球面梯度与零样本查询

> **直觉锚点**：把一个批次想象成装满 $B$ 张黑胶唱片与 $B$ 张说明卡片的房间。对称对比学习同时朝两个方向施力——拿每段声音在全部卡片里把唯一真配对拉近、其余 $B-1$ 张推远；再反过来拿每张文字卡片在全部声音里做同样操作。先归一化到半径为 $1$ 的单位超球面，语义远近就纯粹由夹角余弦决定。

给定批内 $B$ 对音频嵌入 $\{\mathbf{a}_i\}_{i=1}^B\subset\mathbb{R}^d$ 与文本嵌入 $\{\mathbf{t}_j\}_{j=1}^B\subset\mathbb{R}^d$，先做 $L_2$ 单位球面归一化并按温度 $T_{\mathrm{temp}}>0$ 缩放余弦矩阵，再分别沿行（音到文）与沿列（文到音）施加 Softmax，得到批内对称 InfoNCE 损失：

$$
\begin{aligned}
\hat{\mathbf{a}}_i &= \frac{\mathbf{a}_i}{\|\mathbf{a}_i\|_2}, \qquad
\hat{\mathbf{t}}_j = \frac{\mathbf{t}_j}{\|\mathbf{t}_j\|_2}, \qquad
S_{ij} = \hat{\mathbf{a}}_i^\top \hat{\mathbf{t}}_j, \qquad
L_{ij} = \frac{S_{ij}}{T_{\mathrm{temp}}}, \\
P^{(a\to t)}_{ij} &= \frac{\exp(L_{ij})}{\sum_{k=1}^{B}\exp(L_{ik})}, \qquad
P^{(t\to a)}_{ij} = \frac{\exp(L_{ji})}{\sum_{k=1}^{B}\exp(L_{ki})}, \\
\mathcal{L}_{\mathrm{CLAP}} &= \frac{1}{2}\left(
-\frac{1}{B}\sum_{i=1}^{B}\ln P^{(a\to t)}_{ii}
-\frac{1}{B}\sum_{i=1}^{B}\ln P^{(t\to a)}_{ii}
\right)
\end{aligned}
\tag{7-1}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\hat{\mathbf{a}}_i,\ \hat{\mathbf{t}}_j$ | 输入 | 第 $i$ 段音频与第 $j$ 条文本的单位球面嵌入 | $\in\mathbb{R}^d$，$\Vert \hat{\mathbf{a}}_i\Vert _2=\Vert \hat{\mathbf{t}}_j\Vert _2=1$ |
| $S_{ij},\ L_{ij}$ | 状态 | 音文夹角余弦相似度与温度缩放后的对数几率 | $S_{ij}\in[-1,1]$，$L_{ij}\in\mathbb{R}$ |
| $T_{\mathrm{temp}}$ | 调控 | 控制 Softmax 尖锐程度的对比温度标量 | $T_{\mathrm{temp}}>0$；CLAP 经典值为 $0.07$ |
| $P^{(a\to t)}_{ij},\ P^{(t\to a)}_{ij}$ | 状态 | 行方向（音检文）与列方向（文检音）匹配概率 | $\in(0,1)$，各自沿检索维求和为 $1$ |
| $\mathcal{L}_{\mathrm{CLAP}}$ | 目标 | 双向对称交叉熵均值，越小表示跨模态越对齐 | 非负标量，单位 $\mathrm{nats}$；随机基准为 $\ln B$ |

> **30 秒代入验算与退化极限**：设 $B=2$，$\hat{\mathbf{a}}_1=(1,0)^\top,\ \hat{\mathbf{a}}_2=(0,1)^\top$，$\hat{\mathbf{t}}_1=(0.8,0.6)^\top,\ \hat{\mathbf{t}}_2=(0.6,0.8)^\top$，则正对角 $S_{11}=S_{22}=0.8$、难负例 $S_{12}=S_{21}=0.6$（正负边距 $\Delta S=0.20$）。因矩阵对称，单行交叉熵化为 $\ln(1+e^{-\Delta S/T_{\mathrm{temp}}})$：
>
> - 当 $T_{\mathrm{temp}}=1.00$（过平缓）：正配对概率 $0.5498$，损失 `0.5981 nats`，难负例推力 $P_{12}/T_{\mathrm{temp}}=0.450$；
> - 当 $T_{\mathrm{temp}}=0.35$（中等温度）：对数几率差 $4/7$，正配对概率 $0.6391$，损失 **`0.447706 nats`**，推力 `1.031`；
> - 当 $T_{\mathrm{temp}}=0.07$（CLAP 经典）：对数几率差 $2.857$，正配对概率 `0.9457`，损失骤降至 **`0.0558 nats`**（两候选推力峰温位于 $T_{\mathrm{temp}}\approx 0.15644$）。
> - **退化检验（`E07-01`）**：当音文严格正交（$S_{ij}\equiv 0$）或 $T_{\mathrm{temp}}\to\infty$ 时，Softmax 退化为均匀分布 $1/B$，损失精确等于 $\ln B$（$B=4$ 实测 `1.386294 nats`，误差 `0.0`）。在期望意义下，InfoNCE 满足互信息下界 $I(A;T)\ge \ln B - \mathbb{E}[\mathcal{L}_{\mathrm{CLAP}}]$（详见附录 C §23.3）。

对式 (7-1) 逐元素求偏导，再沿单位球面投影的雅可比矩阵 $\frac{1}{\|\mathbf{a}_i\|_2}(\mathbf{I}-\hat{\mathbf{a}}_i\hat{\mathbf{a}}_i^\top)$ 回传，可得对数几率梯度、原始音频嵌入切空间梯度与温度梯度：

$$
\begin{aligned}
\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{mn}}
&= \frac{1}{2B}\left(P^{(a\to t)}_{mn} + P^{(t\to a)}_{nm} - 2\delta_{mn}\right), \\
\mathbf{g}_{\hat{\mathbf{a}}, i} &= \frac{1}{T_{\mathrm{temp}}}\sum_{j=1}^{B}\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{ij}}\,\hat{\mathbf{t}}_j, \qquad
\nabla_{\mathbf{a}_i}\mathcal{L}_{\mathrm{CLAP}} = \frac{\mathbf{g}_{\hat{\mathbf{a}}, i} - (\mathbf{g}_{\hat{\mathbf{a}}, i}^\top \hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i}{\|\mathbf{a}_i\|_2}, \\
\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial T_{\mathrm{temp}}} &= -\frac{1}{T_{\mathrm{temp}}^2}\sum_{i=1}^{B}\sum_{j=1}^{B}\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{ij}}\, S_{ij}
\end{aligned}
\tag{7-2}
$$

> **符号速译**：$\delta_{mn}$ 为克罗内克符号（$m=n$ 取 $1$，否则取 $0$）；$\mathbf{g}_{\hat{\mathbf{a}},i}\in\mathbb{R}^d$ 为对单位向量的回传梯度；减项 $(\mathbf{g}_{\hat{\mathbf{a}},i}^\top\hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i$ 将径向分量精确清零，迫使更新向量严格相切于单位球面，只旋转夹角而不拉伸模长。在 `E07-02` 中，式 (7-2) 与中心有限差分的逐元素最大误差仅 $1.62\times 10^{-9}$（音频）与 $3.75\times 10^{-8}$（温度）。

<details data-pdf-mode="open-compact">
<summary>推导证明：难负例 72.7 倍排斥聚焦与可学习温度下界截断</summary>

按链式法则除以 $T_{\mathrm{temp}}$，同批任意两负例的排斥权重比为 $P^{(a\to t)}_{ij}/P^{(a\to t)}_{ik}=\exp((S_{ij}-S_{ik})/T_{\mathrm{temp}})$。在 $T_{\mathrm{temp}}=0.07$ 下，难负例 $S_{ij}=0.35$ 相对易负例 $S_{ik}=0.05$ 承受 $e^{0.30/0.07}\approx 72.7\times$ 的排斥力。

将第一行代入温度导数可得 $\frac{\partial\mathcal{L}_{\mathrm{CLAP}}}{\partial T_{\mathrm{temp}}}=\frac{1}{B T_{\mathrm{temp}}^2}\sum_{i=1}^{B}\bigl(S_{ii}-\frac{1}{2}\mathbb{E}_{P^{(a\to t)}_i}[S_{ij}]-\frac{1}{2}\mathbb{E}_{P^{(t\to a)}_i}[S_{ji}]\bigr)$。只要正配对相似度高于 Softmax 加权均值，该导数便严格为正，梯度下降会不断把 $T_{\mathrm{temp}}$ 压向 $0^+$。在 `E07-02` 中，$T_{\mathrm{temp}}$ 从 `0.50` 降至 `0.07` 再到 `0.02`，损失由 `0.364548` 跌至 `1.1e-5` 乃至趋零；工程中通常学习 $\ln(1/T_{\mathrm{temp}})$ 并截断上限（如 $\le \ln 100$），避免梯度过度集中在极少数样本引发震荡。

</details>

推理阶段，CLAP 无需微调即可对 $C$ 个候选声音提示原型 $\{\hat{\mathbf{t}}_c\}_{c=1}^{C}$ 执行零样本分类：

$$
P(c \mid \mathbf{a}) = \frac{\exp\!\left(\hat{\mathbf{a}}^\top \hat{\mathbf{t}}_c / T_{\mathrm{temp}}\right)}{\sum_{c'=1}^{C}\exp\!\left(\hat{\mathbf{a}}^\top \hat{\mathbf{t}}_{c'} / T_{\mathrm{temp}}\right)}
\tag{7-3}
$$

> **符号速译**：$c\in\{1,\dots,C\}$ 为候选声音类别索引；$\hat{\mathbf{t}}_c\in\mathbb{R}^d$ 为第 $c$ 类文本提示原型（如 `"a sound of {class}"`）；$P(c\mid\mathbf{a})$ 为音频嵌入 $\hat{\mathbf{a}}$ 归属第 $c$ 类的零样本后验概率。在 `E07-03` 的 6 类合成检索中，尽管 Top-1 准确率达 `1.0000`，共享频谱线索的“警报”与“警笛”最小余弦边距被压窄至 `0.3608`（六类均值 `0.6341`），提示工程须用更细致的声学形态描述拉开近义词距。

![图35 CLAP 批内音文余弦相似度矩阵与训练中段/后期 InfoNCE 温度梯度调控](../figures/fig35_ch07_clap_infonce_matrix.png)

**三步读懂图 35**：① 左图 (a) 主对角线（`0.84～0.91`）代表正配对被拉近，4 个红框标出决定分类边界的难负例（雨声与脚步 `0.34/0.33`、狗吠与警笛 `0.31/0.30`）；② 右图 (b) 在 6 候选与 120 个对数等距温度点上，训练中段（正例 `0.55` / 难负例 `0.35`）的难负例梯度权重在 $T_{\mathrm{temp}}\approx 0.118$ 达峰，而收敛后期（`0.85` / `0.34`）在 $T_{\mathrm{temp}}=0.07$ 处推力趋零；③ 部署零样本检索时应同步核查近义类最小余弦边距而非只看 Top-1。

<a name="sec-7-1-2"></a>

### 7.1.2 片段标签与帧级事件检测的分辨率裂痕

片段级对比检索无法替代声音事件检测（SED），根源在于编码器末端的**全局时间池化**永久抹去了时间坐标。实验 `E07-04` 在 6 段各含 40 帧的测试音频上量化了这道裂痕：逐帧预测器同时取得片段 `AP = 1.0000`、帧级 `F1 = 1.0000` 与 `IoU = 1.0000`；一旦改为全局最大池化再广播回帧级，片段 `AP` 仍稳居 `1.0000`，帧级 `F1` 却腰斩至 **`0.3158`**，`IoU` 暴跌至 **`0.1875`**。同样，双塔对比还会诱发**双端词袋坍缩**，难以区分“狗吠后响铃”与“响铃后狗吠”（见 CompA 基准，[`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) `D68`）。

> **本节失效边界**：将全局池化型 CLAP 向量直接用于事件起止定位，或令 batch size $B$ 远小于目标声学类别数时，片段级 mAP 虽能维持高位，但帧级 IoU 与近义声学类边距会出现系统性坍塌。

---

<a name="sec-7-2"></a>

## 7.2 大型音频语言模型、音乐理解与三大感知盲区

CLAP 将整段声波压成单点向量，难以支撑开放式多轮对话与长篇音频问答（AQA）。**大型音频语言模型（LALMs）**将听觉编码器、保序投影器与指令语言主干串联，使音频帧像普通词向量一样进入自回归推理流。

![图110 大型音频语言模型执行音频字幕与音频问答的典型架构流与感知瓶颈](../figures/fig110_concept_lalm_caption_aqa.png)

**四步读懂图 110**：以一段 10 秒 16 kHz“警笛伴随人声抱怨”录音为例，① 多源声波在同一通道内线性叠加人声、环境音与音乐；② 编码器从双塔拼接（Whisper 听人声 + BEATs 听环境音）演进至统一单塔（AF-Whisper / AuT），产出 500 帧（50 Hz）声学特征；③ 保序投影器将相邻 4 帧拼接压成 125 帧（12.5 Hz），缩短序列 $4\times$ 且保留时间先后位置；④ 这 125 个音频向量嵌入文本提示，由指令主干输出字幕、情绪或起止时间戳。

<a name="sec-7-2-1"></a>

### 7.2.1 由点及面：四类代表架构里程碑与 2026-12 主流格局

2023～2026 年的音频理解主干围绕**“听不全、听不顺、听不长、忘文本”**四个工程痛点依次破局（早期先驱 LTU/Pengi 与全量 20+ 模型部署清单见[全景生态看板](../site/ecosystem.html)与 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)）：

- **双塔互补与激活微调（SALMONN，`2310.13289`）**：首次帧级拼接 Whisper 与 BEATs 经窗口 Q-Former（约 $0.33\ \mathrm{s}$/窗，50 Hz 下 17 帧合 $0.34\ \mathrm{s}$）送入主干，并发现仅补入少量长故事与跨模态样本做激活微调，即可解除常规多任务 SFT 导致的“任务过拟合”。
- **统一自然指令与细粒度字幕（Qwen2-Audio / Qwen3-Omni-Captioner，`2407.10759` / `2509.17765`）**：取消手工任务标签；开源 Apache-2.0 的 `Qwen3-Omni-30B-A3B-Captioner` 专攻低幻觉细粒度音频字幕，成为第 11～12 章数据标注核心教师。
- **超长窗时间锚定（Audio Flamingo 3 / AF-Next，`2507.08128` / `2604.10905`）**：统一单塔 AF-Whisper + 轻量 MLP，**AF3**（有效总参约 **`8.2B`**，含 AF-Whisper 与 7B 语言主干）引入长音频推理，**AF-Next** 将连续窗扩至 **30 分钟**并区分 **Captioner / Think / Instruct** 三变体（须留意其 NVIDIA OneWay 非商权重许可 `L12`）。
- **防遗忘与高效 5 Hz 开源路线（DeSTA2.5-Audio / MiDashengLM-7B / Fun-Audio-Chat）**：**DeSTA2.5-Audio**（`2507.02768`）用基座自生成 500 万条对齐数据守住文本能力；**MiDashengLM-7B**（`2508.03983`，Apache-2.0）将音频帧率压至 5 Hz，同批量 8 下吞吐达对照 Qwen2.5-Omni-7B 的 $3.2\times$、首词延迟最高加速 $4\times$；**Fun-Audio-Chat**（`2512.20156`，Apache-2.0）以 5 Hz 双分辨率兼顾理解与对话。
- **2026 年底企业级全模态理解接口**：**Amazon Nova 2 Omni** 提供 1M 上下文窗口，原生联合理解 10 语种语音、视频与文档（定位区别于实时双向通话接口 Nova 2.5 Sonic）；**Gemini 3.7 Flash**（2026-08）以 1M 上下文与可调思考深度（`low/medium/high`）覆盖中档多模态推理；**AGIBOT WITA-Omni 1.0** 在日常视听同步基准 **Daily-Omni** 取得 **`86.22%`**（领先 `Qwen3.8-Omni-Flash` `85.1%` 与 `Qwen3.5-Omni-Plus` `84.68%`）。

<a name="sec-7-2-2"></a>

### 7.2.2 同口径代表帕累托切片与 MMAU 评测对齐要点（2026-12-25）

读取通用音频理解榜单须严格对齐**划分版本**、**子集与总分**以及**变体模式**：

- **子集不可冒充总分**：`MiMo-Audio-7B-Instruct`（`2512.23808` 表 8）在 MMAU `v05.15.25` test-mini 上的**总分为 `74.7%`**（论文 v1 报 **`74.90%`**，完整 test `72.59%`），`81.68%` 仅为 Sound 单子集而非总分；其 `MMAU-Pro` 为 **`53.35%`**，`Big-Bench Audio (S2T)` 为 **`72.9%`**。
- **闭源基线同口径参考**：`GPT-4o Audio (2412)` 在 MMAU `v05.15.25` 为 **`62.5%`**（Qwen3-Omni 表 7）、`MMAU-Pro` 为 **`52.5%`**、`MMAR` 为 **`63.5%`**、`Big-Bench Audio (S2T)` 为 **`70.2%`**。
- **三变体严格拆分**：`Audio Flamingo Next` 须按变体分列——`AF-Next-Captioner`（MMAU `75.76%` / MMAR `63.0%` / MMSU `63.3%`，无 MMAU-Pro）、`AF-Next-Think`（`MMAU-Pro 58.7%`，RoTE 推理变体）与 `AF-Next-Instruct`（MMAU `74.2%` / MMAU-Pro `56.9%` / MMAR `59.7%`）；`Audio Flamingo 3 (8.2B, +Think)` 则为 MMAU `74.26%` / MMAR `60.1%`（复测 MMAU-Pro `51.7%`）。

下表仅保留 5 个核心帕累托代表行；完整 20+ 模型 Matrix 4 明细、子集拆分与许可核查已归口[全景生态看板](../site/ecosystem.html)（真源 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)）与 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)：

| 代表模型（开放度，2026-12-25） | MMAU (%) $\uparrow$ | MMAU-Pro (%) $\uparrow$ | MMAR (%) $\uparrow$ | 口径与核心定位 |
|---|---|---|---|---|
| **Qwen3.5-Omni-Plus**（闭源） | **82.2**（test-mini） | — | 80.0 | `2604.15804`；VoiceBench `93.1`，MMSU `82.8` |
| **Gemini 3.1 Pro**（闭源） | 81.1（test-mini） | **72.2** | **83.7** | `2604.15804`；深层多跳推理与抗捷径领先 |
| **Audio-DeepThinker**（开源） | **78.5**（v05.15） | — | **74.0** | `2604.18187`；Interspeech 2026 优胜，两阶段音频推理 |
| **Fun-Audio-Chat-30B-A3B**（开源） | 77.9 | 59.9 | — | `2512.20156`（Apache-2.0）；5 Hz 双分辨率主力 |
| **Step-Audio-R1**（32B 开源） | 77.7 | — | — | `2511.15848`；MGRD 模态锚定，`Big-Bench Audio 98.7%` |

![图36 2025～2026 主流音频语言模型在 MMAU 与 MMAR 上的能力对比及 Step-Audio-R1 五项推理跃升](../figures/fig36_ch07_mmau_mmar_leaderboard.png)

**两步读懂图 36**：① 左图 (a) 对比综合理解 MMAU（蓝）与千题多跳推理 MMAR（棕，`2505.13032`），`AF3`（`74.3%` vs `60.1%`）与 `Qwen2.5-Omni-7B`（`65.6%` vs `56.7%`）均出现显著多跳滑坡，而 `Gemini 3.1 Pro`（`83.7%`）与 `Qwen3.5-Omni-Plus`（`80.0%`）稳站 `80%` 线上；② 右图 (b) 在统一 S2T 套件上预告声学锚定蒸馏的跨任务跃升——`Step-Audio-R1` 在 `Big-Bench Audio` 暴涨 **`+39.6 pp`**（`59.1% → 98.7%`），五项均分升至 **`83.6%`**。

<a name="sec-7-2-3"></a>

### 7.2.3 三大结构性感知盲区：时序盲、计数塌陷与复调幻觉

即便 MMAU 总分超过 75%，模型仍须接受时间顺序（如 `TEMPO` `2608.29999`、`TAG-Bench` `2609.01542`）、重复计数与复调叠加三项专测。

> **直觉锚点**：把“先响警报后响风铃”与“先响风铃后响警报”两段录音各自按时间求平均，就像把两盘先后顺序相反的菜倒进同一个搅拌机打成泥——食材总比例分毫不差，先后次序却彻底归零。

对任意包含事件 $A, B$ 的声谱帧序列 $\mathbf{x}[\ell]$（$\ell=1,\dots,T$），只要末端做全局时间平均池化，加法交换律直接导致顺序反转的两段音频产出完全相等的向量：

$$
\bar{\mathbf{x}}_{A\to B} = \frac{1}{T}\sum_{\ell=1}^{T}\mathbf{x}_{A\to B}[\ell]
= \frac{1}{T}\sum_{\ell=1}^{T}\mathbf{x}_{B\to A}[\ell] = \bar{\mathbf{x}}_{B\to A}
\tag{7-4}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{x}_{A\to B}[\ell],\ \mathbf{x}_{B\to A}[\ell]$ | 输入 | 顺序相反两段录音在第 $\ell$ 帧的声谱特征向量 | $\in\mathbb{R}^F$，帧索引 $\ell\in\{1,\dots,T\}$ |
| $T$ | 结构 | 片段总时间帧数 | 正整数（100 Hz 下 $1.2\ \mathrm{s}$ 约 120 帧） |
| $\bar{\mathbf{x}}_{A\to B},\ \bar{\mathbf{x}}_{B\to A}$ | 目标 | 全局时间平均池化后的“声学词袋”向量 | $\in\mathbb{R}^F$，两者夹角余弦恒为 $1$ |

> **30 秒代入验算与实测**：取 2 帧玩具谱——段 1 为 $[A=(2,0)^\top, B=(0,2)^\top]$，段 2 为 $[B=(0,2)^\top, A=(2,0)^\top]$，两段均值同为 $(1,1)^\top$（余弦 `1.0`），而保序展平为 $(2,0,0,2)^\top$ 与 $(0,2,2,0)^\top$，余弦骤降为 `0.0`。实验 `E07-05` 在真实人声试听音频 `ch07_temporal_order_ab_vs_ba.wav`（前半男声后女声 vs 后半女声后男声）两半段上复现该退化：池化余弦仍高达 **`1.000000`**（完全时序失明），保序展平余弦骤降至 **`0.2757`**，高低频能量质心时差发生显著位移（**`-0.1063 s`** 对比 **`-0.0154 s`**）。

第二重盲区是**高频瞬态计数塌陷**。当 5 次敲击或警报脉冲以 $\Delta t=110\ \mathrm{ms}$ 间隔连续出现（脉宽 $35\ \mathrm{ms}$）时，按每峰谷周期至少两帧的经验分辨率尺估算，需要 $f_r \ge 2/\Delta t \approx 18.2\ \mathrm{Hz}$ 才能保住波谷。降采至 $12.5\ \mathrm{Hz}$（步长 $80\ \mathrm{ms}$）或 $3\ \mathrm{Hz}$（$330\ \mathrm{ms}$）会把相邻波峰糊成一团（`E07-06` 实测 100/50/12.5/3 Hz 检出数依次为 `5, 5, 2, 1`）。第三重盲区源于声波在振膜上的**线性叠加** $x(t)=\sum_m s_m(t)$（无视觉遮挡），模型易在宽带雨声中漏听背景风铃或凭语言常识脑补雷声。

![图161 高频脉冲多帧率时间池化合并曲线与多事件复调场景二维计数准确率塌陷热图](../figures/fig161_ch07_event_counting_polyphonic_blindspot.png)

**两步读懂图 161**：① 左图 (a) 中 100 Hz 与 50 Hz 包络清晰分开全部 5 峰，降采至 12.5 Hz（8 帧均值）与 3 Hz（33 帧均值）后波谷被填平，检出数跌至 2 与 1；② 右图 (b) 切入复调叠加，单轨 $K=1$ 时事件数 $N=2\to 8$ 准确率由 `100.0%` 降至 `60.0%`，四轨叠加 $K=4$ 时更塌陷至 `17.22%` 与 `27.78%`。

> **盲听对照（试听前请调低音量）**：下表三段 2.400 s 真实录音混合音轨共用导出增益 `0.55`（不做逐文件峰值归一化），先在各场景内辨认重叠事件，再对比第三段前后半段次序：

| 试听音频（16 kHz，共享增益 `0.55`） | 有效 / 峰值（dBFS） | 真实母源与聚焦听点 | 对应机制结论 |
|---|---|---|---|
| [ch07_scene_alarm_plus_voice.wav](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav) | $-13.14$ / $-1.56$ | 真实警笛声持续扫频叠加真实英语男声语音 | 声波线性叠加，整段标签易漏时间戳、低帧率易漏报瞬态变化 |
| [ch07_scene_rain_plus_chime.wav](../codes/chapters/ch07/audio/ch07_scene_rain_plus_chime.wav) | $-19.64$ / $-6.30$ | 真实自然雨声背景叠加真实巴赫大钢琴乐声 | 宽带底噪易诱发语言先验脑补或掩蔽柔和乐音 |
| [ch07_temporal_order_ab_vs_ba.wav](../codes/chapters/ch07/audio/ch07_temporal_order_ab_vs_ba.wav) | $-18.28$ / $-4.20$ | 前半真实男声 `0.10–0.55 s` → 女声 `0.65–1.10 s`；后半 `1.30–1.75 s` 女声 → `1.85–2.30 s` 男声 | 顺序全反但式 (7-4) 池化余弦仍为 `1.000000` |

<a name="sec-7-2-4"></a>

### 7.2.4 音乐理解专向延伸：Music-Flamingo 与符号乐谱 ChatMusician 的感知断层

音乐理解要求识别和弦进行、转调、复调对位与曲式结构，远超一般语音编码器的音素偏置，因此依赖专用音乐自监督前端——例如采用 RVQ 声学教师与恒定 Q 变换（CQT）音高教师双蒸馏的 **MERT**（`arXiv:2306.00107`），以及基于梅尔残差量化的 **MuQ / MuQ-MuLan**（`arXiv:2501.01108`）。

将纯文本符号乐理模型 **ChatMusician**（`arXiv:2402.16153`，在 LLaMA-2 上以 ABC 记谱法做符号乐理问答与作曲）与原始音频音乐推理旗舰 **Music-Flamingo**（`arXiv:2511.10289`，在 AF3 统一主干上加入旋转时间编码、以 `MF-Skills`/`MF-Think` 乐理思维链冷启动并辅以 GRPO 后训练）并列对照，能看清音乐理解的一道结构断层：

| 对比维度 | 符号音乐 LM（ABC / MIDI，如 ChatMusician） | 原始音频 MLLM（如 Music-Flamingo） |
|---|---|---|
| **音高、和弦与拍位精度** | 离散符号零误差（大三度精确 4 半音，无拍位模糊） | 隐式频谱推断，密集复调或失真乐器易误判转位；12.5 Hz（80 ms）帧网格在 160 BPM 三十二分音符（46.9 ms）下发生帧碰撞 |
| **音色、唱腔与混音质感** | **完全盲视**：看不见气声、混响空间与演奏微律动 | **核心强项**：直接听懂音色层次、演唱情绪与母带风格 |

工程上若需同时兼顾精细乐理分析与真实演奏鉴赏，可把符号乐谱条件与音频帧表示互补结合（音乐生成、母带后处理与帧碰撞手算 `E08-09` 详见[第 8 章 §8.2](08_music-sfx-av-generation.md)）。

> **本节失效边界**：凡音频语言模型采用时间步长大于事件间隔的池化适配器（$f_r < 2/\Delta t_{\mathrm{event}}$），即便片段字幕流畅，也必然在子秒级先后排序、快速脉冲计数与快节奏乐句音符分辨上系统性失准。

---

<a name="sec-7-3"></a>

## 7.3 语音情感理解与副语言感知（Emotion2Vec、SECap 与 Omni-Emotion）

同一句“我没事”，夹杂微颤与长停顿时传递的是隐忍焦虑。独立于文字字面之外的情绪、反讽、非言语发声（笑声、叹气、抽泣）及韵律动力学统称为**副语言（Paralinguistics）**。

<a name="sec-7-3-1"></a>

### 7.3.1 情感标注体系、核心声学物理量与评测口径

情感标注并行使用**离散类别体系**（如 IEMOCAP 四类：中性、高兴、愤怒、悲伤）与**三维连续维度空间（Valence 效价 / Arousal 唤醒度 / Dominance 支配度，注：此处 VAD 指情感三维而非端点检测）**。在二维效价—唤醒度平面上，愤怒（高支配、高响度、声门紧绷）与恐惧（低支配、气息颤抖）落在同一象限，须靠支配度拆开。

> **直觉锚点**：呼吸气流压力、声带张力与声道紧张度直接刻录在声音波形上——情绪高涨时声带绷紧拉高基频 $f_0$ 并把能量推向高频泛音（音色变亮），紧张犹豫时则表现为大段静音停顿与相邻有声帧间的基频微抖动。

五组可测物理量中，最直观刻画发声稳定性与音色明亮度的是相邻有声帧的**相对基频微扰（Jitter）**与功率加权**频谱质心**：

$$
\mathrm{Jitter}_{\mathrm{rel}} = \frac{1}{|\mathcal{V}_{\mathrm{pair}}|\,\bar{f}_0}\sum_{\ell \in \mathcal{V}_{\mathrm{pair}}} \left|f_0[\ell+1] - f_0[\ell]\right|, \qquad
f_{\mathrm{cent}}[\ell] = \frac{\sum_{k=0}^{N_{\mathrm{fft}}/2} f_k\, |X[k, \ell]|^2}{\sum_{k=0}^{N_{\mathrm{fft}}/2} |X[k, \ell]|^2 + \epsilon}
\tag{7-5}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathrm{Jitter}_{\mathrm{rel}}$ | 目标 | 相对基频微扰，度量相邻有声帧的基频抖动幅度 | 无量纲非负标量；$10\ \mathrm{ms}$ 帧移下同时反映快滑音与颤抖 |
| $f_0[\ell],\ \bar{f}_0$ | 输入 | 第 $\ell$ 帧基频与有声帧平均基频 | 单位 $\mathrm{Hz}$（成人常见 $80\sim 350\ \mathrm{Hz}$） |
| $\mathcal{V}_{\mathrm{pair}},\ \lvert \mathcal{V}_{\mathrm{pair}}\rvert $ | 结构 | 相邻两帧同时有声的帧索引集合及其元素个数 | 整数索引集，$\lvert \mathcal{V}_{\mathrm{pair}}\rvert \in\mathbb{Z}_{>0}$ |
| $X[k,\ell],\ f_k,\ N_{\mathrm{fft}},\ f_s$ | 输入/结构 | 第 $k$ 频点复谱、对应频率、FFT 点数与采样率 | $f_k=k f_s/N_{\mathrm{fft}}\in[0, f_s/2]$（$\mathrm{Hz}$），$\lvert X[k,\ell]\rvert ^2$ 为功率谱 |
| $f_{\mathrm{cent}}[\ell],\ \epsilon$ | 目标/保护 | 第 $\ell$ 帧频谱能量重心与防除零极小常数 | $f_{\mathrm{cent}}\in[0,f_s/2]\ \mathrm{Hz}$，$\epsilon=10^{-12}$ |

> **30 秒代入验算与真实人声试听对照**：① 两音组（$500\ \mathrm{Hz}$ 与 $1500\ \mathrm{Hz}$）功率比 `3:1` 时谱质心为 $(3\times 500+1\times 1500)/4=\mathbf{750\ \mathrm{Hz}}$，翻转为 `1:3` 时跃升至 **`1250 Hz`**（$16\ \mathrm{kHz}$ 均匀白噪声质心恰为 $f_s/4=4000\ \mathrm{Hz}$）；② 下表三段 $2.400\ \mathrm{s}$ 音轨基于真实英语人声母源制作并采用共享导出增益 `0.55`（`E07-07` 实测，附停顿占比 $r_{\mathrm{pause}}$ 与音节峰语速）：

| 试听音轨（16 kHz，共享增益 `0.55`） | 有效 / 峰值（dBFS） | $\bar{f}_0$ / 谱质心（Hz） | 语速 / 停顿比 / $\mathrm{Jitter}_{\mathrm{rel}}$ | 听辨定位与副语言特征 |
|---|---|---|---|---|
| [ch07_ser_excited_fast.wav](../codes/chapters/ch07/audio/ch07_ser_excited_fast.wav) | $-17.93$ / $-3.26$ | $197.0$ / $685.3$ | $5.83\ \mathrm{Hz}$ / $0.114$ / — | 真实高唤醒快语速人声，宽音域高基频且停顿极短 |
| [ch07_ser_calm_slow.wav](../codes/chapters/ch07/audio/ch07_ser_calm_slow.wav) | $-21.79$ / $-5.92$ | $93.6$ / $665.2$ | $2.92\ \mathrm{Hz}$ / $0.342$ / — | 真实低唤醒慢语速人声，低稳基频、呼吸隙清晰 |
| [ch07_ser_hesitant_pause.wav](../codes/chapters/ch07/audio/ch07_ser_hesitant_pause.wav) | $-24.85$ / $-5.92$ | $97.5$ / — | 明显句间停顿 / $0.570$ / `0.0607` | 真实犹豫停顿人声，静默占比超半数伴基频微颤 |

> **最小操作指标盒（SER 评测口径，完整定义见第 15 章）**：情感语料中性类常占半数以上。**加权准确率（WA）**为总样本微平均，易被多数类虚高；**非加权准确率（UA）**为各类召回率宏平均 $\frac{1}{C}\sum_c \mathrm{TP}_c/N_c$；跨语料评测必须同步报告 UA 与 Macro-F1。连续情感回归使用**一致性相关系数（CCC）** $\frac{2\rho\sigma_y\sigma_{\hat{y}}}{\sigma_y^2+\sigma_{\hat{y}}^2+(\mu_y-\mu_{\hat{y}})^2}$，同时惩罚均值偏移与方差失真。

<a name="sec-7-3-2"></a>

### 7.3.2 代表系统演进：从自监督情感底座到多模态副语言推理

现代副语言理解已从手工特征转向自监督表征与多模态情感推理两阶段。在纯音频底座侧，**emotion2vec / emotion2vec+**（`2312.15185`）通过在线师生掩码蒸馏同时约束整句情绪与逐帧局部特征，成为情绪与笑声检测通用底座；**SECap**（`2312.10381`）则在 HuBERT 与 LLaMA 间引入 Q-Former 桥接并最小化与文本词义的互信息上界，专攻去词义化的自然语言情感描述。

在视听联合推理侧，**Emotion-LLaMA v1/v2**（`2406.11161`、`2601.16449`）与 **Omni-Emotion**（`2501.09502`）进一步融合 Whisper/HuBERT 声学特征与面部细粒度视觉编码，实现视听联合情感推理与归因。全模态主干（SenseVoice、OSUM、Step-Audio 等）对富文本副语言标签的支持详见 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)。

<a name="sec-7-3-3"></a>

### 7.3.3 两大核心工程陷阱：跨语料域漂移与反讽文本捷径

**陷阱一：跨语料域漂移（Cross-Corpus Domain Gap）**。演播室表演（IEMOCAP）、情景喜剧（MELD）与自然播客（MSP-Podcast）的基准音高与增益截然不同，裸迁移常致 UA 暴跌 15～30 个百分点。若男声平静基频为 `100±20 Hz`（愤怒 `140 Hz`）、女声平静基准为 `200±20 Hz`，绝对阈值 `150 Hz` 会双向误判；按说话人做零均值单位方差标准化（z-normalization，$z=(x-\mu)/\sigma$）后，愤怒男声变为 `+2.0σ`、平静女声回到 `0.0σ`。实验 `E07-08` 在类别不平衡（中性 180 条）的 4 维韵律空间复现了这一修复：域内 `UA = 0.8875`，裸迁移跌至 `0.7042`，仅做域内 z-norm 即免重训恢复至 **`0.8819`**（`WA = 0.9152`）。

**陷阱二：反讽场景下的文本捷径主导与互信息解耦**。

> **直觉锚点**：听到愤怒冷笑说出“做得真棒啊”时，文字信号把模型拉向“高兴”，声学韵律把模型拉向“愤怒”。如果只把转写文字送入分类器，字面正负各半而反讽独立翻转真实意图，此时文字对真实情绪几乎不提供信息，条件熵居高不下；融合双模态时，只要文本先验权重越过两模态边距的平衡点，模型就会被字面劫持。

记综合对数几率为声学证据 $\mathbf{z}_{\mathrm{aud}}$ 与文本先验 $\mathbf{z}_{\mathrm{txt}}$ 的凸组合 $\mathbf{z}(\alpha)=(1-\alpha)\mathbf{z}_{\mathrm{aud}}+\alpha\mathbf{z}_{\mathrm{txt}}$，设声学真实类 $c_a$ 与文本捷径类 $c_t$ 在各自模态上的领先边距为 $\Delta_a = z_{\mathrm{aud},c_a}-z_{\mathrm{aud},c_t}>0$ 与 $\Delta_t = z_{\mathrm{txt},c_t}-z_{\mathrm{txt},c_a}>0$。令 $z_{c_a}(\alpha)=z_{c_t}(\alpha)$ 得文本捷径反超声音的临界权重 $\alpha^*$；同时记桥接情感表征为 $\mathbf{z}_{\mathrm{emo}}$、词义表征为 $\mathbf{w}$，防文本偷看的信息论目标是在保持真实情绪互信息 $I(\mathbf{z}_{\mathrm{emo}}; Y)$ 的前提下压低词义互信息 $I(\mathbf{z}_{\mathrm{emo}}; \mathbf{w})$：

$$
\alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t}, \qquad
\min_{\phi}\; H(Y \mid \mathbf{z}_{\mathrm{emo}}) + \lambda_{\mathrm{mi}}\, I(\mathbf{z}_{\mathrm{emo}};\, \mathbf{w})
\tag{7-6}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{z}_{\mathrm{aud}},\ \mathbf{z}_{\mathrm{txt}}$ | 输入 | 声学与文本分支输出的情感类别对数几率向量 | $\in\mathbb{R}^C$，凸组合为 $\mathbf{z}(\alpha)=(1-\alpha)\mathbf{z}_{\mathrm{aud}}+\alpha\mathbf{z}_{\mathrm{txt}}$ |
| $\Delta_a,\ \Delta_t$ | 输入 | 声学模态与文本模态各自的领先对数几率边距 | 正实数标量（$\Delta_a,\Delta_t>0$） |
| $\alpha,\ \alpha^*$ | 调控/目标 | 文本分支融合权重及其压倒声音真相的临界翻转点 | $\alpha,\alpha^*\in(0,1)$；$\alpha>\alpha^*$ 时发生反讽误判 |
| $\phi,\ Y,\ \mathbf{z}_{\mathrm{emo}},\ \mathbf{w}$ | 参数/变量 | 桥接编码器参数、离散真实情绪标签、情感表征与词义表征 | $Y\in\{1,\dots,C\}$，$\mathbf{z}_{\mathrm{emo}}\in\mathbb{R}^{d_e}$，$\mathbf{w}\in\mathbb{R}^{d_w}$ |
| $H(Y\mid \mathbf{z}_{\mathrm{emo}})$ | 目标 | 给定声学情感表征后真实情绪标签的条件熵 | 非负标量（单位 $\mathrm{nats}$），越小分类越准 |
| $I(\mathbf{z}_{\mathrm{emo}};\mathbf{w}),\ \lambda_{\mathrm{mi}}$ | 约束/调控 | 情感表征与词义间的互信息及其解耦惩罚权重 | $I\ge 0$（单位 $\mathrm{nats}$），$\lambda_{\mathrm{mi}}>0$；SECap 最小化其变分上界 |

> **30 秒代入验算（`E07-09`）**：设愤怒语气 $\mathbf{z}_{\mathrm{aud}}=(2.4,-0.8,0.2)^\top$（$\Delta_a=3.2$）、褒义字面 $\mathbf{z}_{\mathrm{txt}}=(-1.0,3.0,0.1)^\top$（$\Delta_t=4.0$），代入式 (7-6) 得精确翻转点 $\alpha^*=3.2/(3.2+4.0)=\mathbf{4/9\approx 0.4444}$。当 $\alpha=0.35<\alpha^*$ 时融合得分 `(1.21, 0.53, 0.165)` 正确判为愤怒反讽；当 $\alpha=0.50>\alpha^*$ 时得分 `(0.70, 1.10, 0.15)` 立刻被字面劫持为高兴。退化极限：若完全丢弃声学（$\Delta_a\to 0$），则 $\alpha^*\to 0$，模型必然盲从文本。

![图37 仅看转写文本的情感中性坍塌、联合声学韵律后的混淆矩阵恢复与效价—唤醒度连续情感空间（机理仿真）](../figures/fig37_ch07_ser_prosody_confusion.png)

**三步读懂图 37（机理仿真）**：① 左图 (a) 剥离声学仅靠文字时，`41%` 喜悦、`36%` 愤怒与 `44%` 悲伤坍塌进“中性黑洞”；② 中图 (b) 引入 $f_0$、能量与语速后，四类行归一化召回率跃升至 `84%～87%`；③ 右图 (c) 纵轴唤醒度紧贴声学物理量，横轴效价则需联合语义上下文，说明只有声文互补且防止文本捷径才能兼顾两轴。

> **本节失效边界**：跨语料或开放麦部署若省略说话人级 z-normalization，且训练缺少“同文异情”反讽对比样本，模型在陌生说话人上 UA 将滑坡超 15 个百分点，并在 $\alpha > \alpha^*$ 时高置信度误判反讽。

---

<a name="sec-7-4"></a>

## 7.4 声学推理、长思维链倒置扩展与测试时计算

纯文本推理建立在离散无歧义符号串上，而声学推理必须将逻辑钉在连续、重叠且含噪的物理声场上，直面亚秒先后锚定、瞬态计数、复调分离、物理因果推断（如混响估房间体积、多普勒判车向）与副语言乐理五重挑战。

> **强化学习黑盒接口微桥**：本节涉及的三个后训练工具统一归口[第 13 章](13_audio-reinforcement-learning.md)，首遍仅按黑箱理解：① **RLVR** 直接比对标准答案或时间戳 IoU 给 `1/0` 硬分；② **GRPO** 对同段音频并行采样多条推理链，仅强化高于组内均值者（见 §13.2.1）；③ **MGRD**（声学锚定拒绝采样蒸馏）在自蒸馏前执行双门控安检，即使答对选项只要中间听觉描述违背音频证据即予剔除（见 §13.3.2）。

<a name="sec-7-4-1"></a>

### 7.4.1 从早期 Audio-CoT 到“倒置扩展”反常

2025 年上半叶的第一波探索（`Audio-CoT`、`Audio-Reasoner`、`R1-AQA` `2503.11197` MMAU `64.5%`、`Audio-Thinker` 与 `Omni-R1`）共同揭示了一个纯文本少见的反常：**放任音频大模型写下更长的 `<think>` 思维链，准确率往往不升反降**——**Step-Audio-R1**（`2511.15848`）将其命名为**倒置扩展（Inverted Scaling）**，并将病灶归因于**文本替代思考（TSR，Textual Surrogate Reasoning**；原论文简称避让语音转文本 `STT`，全书统一记为 **`TSR`**），与之相对的解方称为**声学锚定思考（ATT，Acoustic-Driven Thinking）**。

<a name="sec-7-4-2"></a>

### 7.4.2 长思维链音频注意力稀释唯一主方程与倒置拐点

> **直觉锚点**：把原始音频前缀想成桌上 $T_a$ 张略显模糊的声谱证据卡，模型每生成一个 `<think>` 文字 token，就在桌上新叠一张字迹清晰、与语言主干高度亲和的文字笔记卡。笔记越堆越高且彼此同源“自回声”加强，模型回看原始声谱卡片的比例被迅速稀释，最终在自己编造的文本剧本里自圆其说。

本章全篇正文、原理矢量图与零 GPU 实验 `E07-10`/`E07-11` 严格统一采用以下唯一主方程与标定参数。设解码器面对 $T_a$ 个音频键（基准对数几率为 $0$）与第 $s$ 步已生成的 $s$ 个文本键（相对音频的模态亲和优势与自回声漂移合为 $\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s$），第 $s$ 步音频注意力总占比 $A_{\mathrm{aud}}(s)$ 及长度为 $L_{\mathrm{cot}}$ 的全链平均声学锚定强度 $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$ 写为：

$$
A_{\mathrm{aud}}(s) = \frac{T_a}{T_a + s\,\exp\!\left(\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s\right)}, \qquad
\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{1}{L_{\mathrm{cot}}}\sum_{s=1}^{L_{\mathrm{cot}}} A_{\mathrm{aud}}(s)
\tag{7-7}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・统一标定真源 |
|---|---|---|---|
| $T_a$ | 结构 | 输入音频前缀的声学键总数（16 s @ 12.5 Hz） | 正整数，全章统一标定 **$T_a = 200$** |
| $s,\ L_{\mathrm{cot}}$ | 变量 | 当前解码步序号与整条思维链总长度 | 非负整数 token 步；$L_{\mathrm{cot}}=0$ 时 $\bar{A}_{\mathrm{aud}}=1$ |
| $\Delta_{\mathrm{mod}}$ | 参数 | 文本键相对音频键的跨模态对数几率优势 | 实数，全章统一标定 **$\Delta_{\mathrm{mod}} = 1.6$** |
| $\lambda_{\mathrm{echo}}$ | 参数 | 随文本自回归拉长触发的自回声漂移斜率 | 实数，全章统一标定 **$\lambda_{\mathrm{echo}} = 0.004$** |
| $A_{\mathrm{aud}}(s),\ \bar{A}_{\mathrm{aud}}$ | 目标 | 单步与全链平均分配给音频前缀的注意力份额 | $\in(0,1]$，无量纲概率质量 |

> **30 秒代入验算与反事实核对（与 `E07-10` 100% 一致）**：代入统一参数 $T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$：
>
> - $s=1$：文本项 $1\cdot e^{1.604}\approx 4.97$，$A_{\mathrm{aud}}(1)=200/204.97\approx\mathbf{97.57\%}$；
> - $s=20$：文本项 $20\cdot e^{1.68}\approx 107.31$，单步 $A_{\mathrm{aud}}(20)=\mathbf{65.08\%}$，全链均值 $\bar{A}_{\mathrm{aud}}(20)=\mathbf{79.64\%}$；
> - $s=60$：文本项 $60\cdot e^{1.84}\approx 377.8$，单步 $A_{\mathrm{aud}}(60)=\mathbf{34.61\%}$，全链均值 $\bar{A}_{\mathrm{aud}}(60)=\mathbf{57.91\%}$；
> - $s=500$：文本项 $500\cdot e^{3.6}\approx 18{,}299$，单步 $A_{\mathrm{aud}}(500)$ 彻底坍缩至 **`1.08%`**（全链均值 `13.81%`）。反事实检验：关闭自回声（$\lambda_{\mathrm{echo}}=0$）时 $s=500$ 处尚留 `7.5%`，可见指数坍缩源于自回声叠加；若组内打分各异，应以对数求和指数均值 $m_G=\ln(\sum_{j\in G}e^{z_j})-\ln|G|$ 替代算术均值（如音频 `(0,0)` 对文本 `(-2,2)` 的真实份额为 `0.2100` 而非 `0.5`）。

![图 7-SVG 长思维链音频注意力稀释与平均池化时序盲区](../figures/svg/svg_ch07_attn_dilution.svg)

**三问读懂图 7-SVG**：

1. **左面板在看什么？** 在式 (7-7) 统一参数（$T_a=200,\ \Delta_{\mathrm{mod}}=1.6$）下并列对比三条注意力轨迹：有自回声（$\lambda_{\mathrm{echo}}=0.004$）红线呈指数坍缩，无自回声（$\lambda_{\mathrm{echo}}=0$）橙虚线按 $O(1/s)$ 缓降、至 $s=500$ 尚留 `7.5%`，而 ATT 声学重锚定绿线将单步音频注意力稳守在 $\ge 45\%$ 保底线上（图中阴影区 `L* ≈ 40` 对应粗网格采样峰 `40`、式 (7-8) 离散解析峰为 `44`）；下方 `s=1 / 60 / 500` 三组线性占比条进一步展示音频份额如何由 `97.6%` 滑落至 `34.6%` 再跌至 `1.08%`，最终让反讽句在 `98.9%` 的自生成文本回声中脱离原声。
2. **右面板如何呼应式 (7-4) 的时序盲区？** 右面板以帧序列 $\mathbf{x}[\ell]$ 的时间平均池化为例，并排对照两段含义相反的 6 秒录音：样本 A“先笑后骂”情绪轨迹由 `+0.85` 骤降至 `-0.85`，样本 B“先骂后笑”由 `-0.85` 转为 `+0.85`。由于平均池化满足加法交换律，两段轨迹正负相消，最终同时塌缩为相同的 `0.00` 中性向量，直观说明只留全局均值会抹平情绪转折与事件先后，必须保留帧级序列与时间位置编码。
3. **整幅矢量图共同支撑哪条工程底线？** 无论是输入端的全局池化抹序，还是解码端的长链 TSR 注意力稀释，只要切断推理步与原始时序声学帧的因果绑定，模型就会退化为凭字面先验猜题。

将式 (7-7) 的声学锚定度 $g(L_{\mathrm{cot}})$ 与边际递减的逻辑增益 $G(L_{\mathrm{cot}})=1-\exp(-L_{\mathrm{cot}}/L_0)$ 结合：充分锚定声音时理想准确率为 $p_{\mathrm{ideal}}(L_{\mathrm{cot}})=p_0+\Delta p_{\mathrm{reason}}\,G(L_{\mathrm{cot}})$，完全脱离声音时退化至纯文本猜测 $p_{\mathrm{surr}}<p_0$，则期望问答准确率写为：

$$
\mathrm{Acc}(L_{\mathrm{cot}}) = g(L_{\mathrm{cot}})\, p_{\mathrm{ideal}}(L_{\mathrm{cot}}) + \left(1 - g(L_{\mathrm{cot}})\right) p_{\mathrm{surr}}
\tag{7-8}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・标定参数（`E07-11`） |
|---|---|---|---|
| $g(L_{\mathrm{cot}})$ | 状态 | 长度为 $L_{\mathrm{cot}}$ 时的有效声学锚定概率 | 朴素 TSR 取 $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$；MGRD 取 $\max(\bar{A}_{\mathrm{aud}}, 0.78)$ |
| $p_{\mathrm{ideal}}(L_{\mathrm{cot}})$ | 状态 | 充分听清声音时的多跳逻辑推理上限准确率 | $p_0=0.58,\ \Delta p_{\mathrm{reason}}=0.34,\ L_0=45\ \mathrm{tok}$ |
| $p_{\mathrm{surr}}$ | 基线 | 彻底脱离声音、仅靠文本先验猜测的准确率 | $p_{\mathrm{surr}}=0.42 < p_0$ |
| $\mathrm{Acc}(L_{\mathrm{cot}})$ | 目标 | 随思维链长度变化的综合问答期望准确率 | $\in[0,1]$，朴素链呈倒 U 形，锚定链单调上升 |

> **30 秒代入验算与拐点自检（与 `E07-11` 对齐）**：在统一标定参数下，式 (7-8) 的离散解析峰值位于 **$L^* = 44$ token**（准确率 **`0.6617`**；连续积分近似峰约 `43.9 token`），而练习 `E07-11` 粗网格 $\{0,20,40,60,100,200,400\}$ 上的最大采样点落在 $L = 40$（**`0.6613`**，在 $[40,44]$ 上仍有微弱增量 `0.0004`）。越过峰值后遗忘代价反超逻辑增益，到 $L=400$ 时跌至 **`0.5044`**（较粗网格采样峰倒置下跌 **`-15.69 pp`**）。引入 MGRD 锚定下限 $g_{\mathrm{floor}}=0.78$ 后，$L=400$ 处 $p_{\mathrm{ideal}}(400)=0.58+0.34(1-e^{-400/45})\approx 0.9200$，代入式 (7-8) 得 $0.78\times 0.9200 + 0.22\times 0.42 = \mathbf{0.8100}$，相对朴素长链净胜 **`+30.55 pp`**（按未舍入原值）。

<details data-pdf-mode="open-compact">
<summary>推导证明：倒置拐点一阶驻点条件与两区极限行为</summary>

对式 (7-8) 关于链长 $L$ 求导并令其为零：$\frac{\mathrm{d}\mathrm{Acc}}{\mathrm{d}L}=g(L)\,p'_{\mathrm{ideal}}(L)+g'(L)\bigl(p_{\mathrm{ideal}}(L)-p_{\mathrm{surr}}\bigr)=0$。首项含边际逻辑增益 $p'_{\mathrm{ideal}}(L)=\frac{\Delta p_{\mathrm{reason}}}{L_0}e^{-L/L_0}>0$，随 $L$ 指数衰减；次项因 $g'(L)<0$ 且乘以递增的声文落差 $p_{\mathrm{ideal}}(L)-p_{\mathrm{surr}}>0$ 而为负。

短链区（$L\ll L_0$）首项主导，准确率上升；越过精确离散峰 $L^*=44$（粗网格 `{0,20,40,60,100,200,400}` 的最大采样点为 $L=40$）后次项主导，准确率单调滑向 $p_{\mathrm{surr}}=0.42$。若施加 $g_{\mathrm{MGRD}}(L)\ge g_{\mathrm{floor}}$，长链区 $g'(L)=0$，准确率单调逼近高位上限 $g_{\mathrm{floor}}(p_0+\Delta p_{\mathrm{reason}})+(1-g_{\mathrm{floor}})p_{\mathrm{surr}}=0.8100$。

</details>

![图38 音频思维链倒置扩展拐点对比声学锚定扩展及长链音频注意力稀释机理仿真](../figures/fig38_ch07_audio_cot_inverted_scaling.png)

**两步读懂图 38**：① 左图 (a) 为独立标定的准确率仿真曲线，无锚定 TSR 在约 `50 token`（离散采样 `48 tok`）处出现倒置拐点并持续走低，与式 (7-8) 的解析峰 $L^*=44$ 趋势一致，而 MGRD 锚定曲线单调正向扩展；② 右图 (b) 的 TSR 红虚线精确由式 (7-7) 在 $T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$ 下算出——单步音频注意力 $A_{\mathrm{aud}}(s)$ 在 $s=20 / 150 / 400$ 处依次跌至 `65.1% / 12.9% / 2.0%`，并于第 `179` 步跌破 `10%` 参考线。阅读时须区分右图的单步占比 $A_{\mathrm{aud}}(s)$ 与式 (7-8) 的全链均值 $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$：右图 ATT 绿线展示单步重锚定保底 $\ge 45\%$，对应式 (7-8) 在全链均值口径下的 $g_{\mathrm{floor}}=0.78$ 锚定下限。

<a name="sec-7-4-3"></a>

### 7.4.3 2025～2026 破解倒置扩展的四条代表路线

- **模态锚定拒绝采样蒸馏（Step-Audio-R1 / R1.5，`2511.15848` / `2604.25719`）**：R1（32B 开源）用 MGRD 双门控剔除“答对但脱离声音”的文本捷径（`E07-12` 中剔除 5/12 条捷径后保留轨迹平均锚定度由 `0.5967` 升至 **`0.8171`**），在同套件 5 项 S2T 推理上由基线 `68.3%` 跃升至 **`83.6%`**（`Big-Bench Audio 98.7%`），逼近 Gemini 3 Pro（`85.1%`）；后继 **R1.1** 拆出双脑流式架构，**R1.5**（闭源权重）则转向基于评分细则的生成式裁判音频 RLHF 以摆脱“机械答题腔”（8 榜均分 `77.97`，`Audio MultiChallenge 41.15%`，与 5 榜口径独立）。
- **两阶段自我涌现与认知重塑（Audio-DeepThinker / Audio-Cogito）**：**Audio-DeepThinker**（`2604.18187`，Interspeech 2026 优胜）免除长链 SFT 冷启动，两阶段激励推理涌现，达 MMAU **`78.5%`** 与 MMAR **`74.0%`**（主要路由变化集中在高层 MoE 专家）；**Audio-Cogito**（`2604.12527`）通过反思与声学校验在 MMAR 达 **`71.7%`**。
- **波形级动态评分细则（AudioRubrics-7B，`2608.02831`）**：直接依据原始波形构造逐样本细则并在组内动态调整权重，在 7B 规模即取得 MMAU **`78.0%`** 与 MMAR **`65.8%`**。
- **零标注自监督免费可验证奖励（Audio-R1，`2610.34609`）**：把声音身份辨别、掩码声学区域修复与片段时序重排转化为零人工标注的硬奖励任务，在 MMAR 达 **`70.3%`** 并零样本泛化至开放问答。

![图111 反讽声学实例下的文本替代思考病灶与 Step-Audio-R1 MGRD 三步迭代蒸馏闭环](../figures/fig111_concept_inverted_scaling_mgrd.png)

**两步读懂图 111**：① 上方红框演示反讽句“太棒了，又加班”在无锚定 TSR 长链下被字面词劫持误判为开心，柱状图中的 `65% / 13% / 2%` 精确取自式 (7-7) 在 $s=20 / 150 / 400$ 处的单步音频注意力 $A_{\mathrm{aud}}(s)$（`65.1% / 12.9% / 2.0%` 取整）；② 下方绿框走通 **`① 冷启动 SFT → ② 双门控声学锚定筛选 → ③ 迭代 SFT + GRPO`** 的 MGRD 循环，以单步 $\ge 45\%$ 的 ATT 声学重锚定保底守住听觉证据，将测试期表现从 `59.1%` 倒置基线拉升至 `98.7%` 正向扩展。

<a name="sec-7-4-4"></a>

### 7.4.4 长时序多跳、音视频冲突与 MISHAP-Bench 开放幻觉

将声学推理推向半小时以上长录音或三模态音视频流时，模型面临三类新壁垒（BLAB、AudioMarathon、VoiceGiraffe、SAKURA、HalluAudio、WorldSense、OmniVideoBench 等 15 项基准全景检索见[全景生态看板](../site/ecosystem.html)与 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：

- **长窗锚定与多跳断链**：**AF-Next**（30 min Temporal Audio CoT）用 `[t_start, t_end]` 时间坐标把推理钉回音频区间；小时级测试 **VoiceGiraffe**（`2605.27976`，均长 55.2 min）与单/多跳拆分基准 **SAKURA**（`2505.13237`）表明，模型常能单跳听出属性却在第二步世界知识传导中失配。
- **视觉劫持音频**：1 秒 2 FPS 画面可产数百视觉 token，而音频常仅占 12.5～25 token。类比式 (7-6)，当视觉与文本误导边距之和满足 $\beta_{\mathrm{vis}}\Delta_v + \beta_{\mathrm{txt}}\Delta_t > \beta_{\mathrm{aud}}\Delta_a$ 时模型便会“看画编声”。日常视听同步基准 **Daily-Omni**（`2505.17862`）前沿已由 **AGIBOT WITA-Omni 1.0** 推至 **`86.22%`**，但复杂协同基准 **WorldSense** 仍徘徊在 `62.8%～65.5%`。
- **开放式音频幻觉仍未解决（MISHAP-Bench）**：多项选择题容易掩盖模型“蒙对选项却胡编声学细节”的隐患。**MISHAP-Bench** 以 12,000 条开放式音问对配人工参考细则，拆解**上下文幻觉**（音频中不存在的声响）与**知识幻觉**（违背外部事实的推论）；即便是具备 1M 上下文与可调思考深度的前沿模型 **Gemini 3.7 Flash**，开放式幻觉率仍高达 **`36.5%`**。

<a name="sec-7-4-5"></a>

### 7.4.5 测试时计算扩展：反事实验证器、工具回听与流式边想边说

突破单链 TSR 稀释的 2026 测试时扩展沿三条正交路径展开：① **声学反事实验证器**：相比简单 Best-of-$N$ 多数投票，通过遮蔽目标声段与等长无关段对比正确选项概率变化，测算真实**音频贡献增益**（[Not All Audio Counts，`2612.13543v1`](https://arxiv.org/html/2612.13543v1) 表 3 实证，即便屏蔽音频，部分 LoRA 适配增益仍来自纯文本偏置）；② **工具增强 Audio CoT**：保留原始波形，先以低帧率全局粗扫，再调用 `replay_segment(t1, t2, fps=100)`、`spectrogram_crop` 或第 8 章分离器对疑似区间做高帧率局部重检，根治 `E07-06` 的脉冲计数塌陷；③ **流式边想边说**：`Step-Audio-R1.1`、`StepAudio 3 Realtime`（`2609.14005`）与 `Gemini 3.8 / 4 Live` 通过双脑解耦或分级 `thinking_level` 实现低首包延迟与后台异步推理兼顾（详见第 9～10 章）。

> **本节失效边界**：固定模型、题目与采样预算，若长思维链仅在原题提分，但在替换或遮蔽关键声段后仍坚持原答案，则该扩展收益源于文本或视觉捷径而非真实听觉推理。

---

<a name="sec-7-5"></a>

## 7.5 [★★ 进阶选读] 音频语言模型的机理可解释性：探针、因果修补与 AudioSAE

前四节从外部行为诊断了音频大模型的盲区与幻觉。本节打开黑箱，借助**层级线性探针、Logit/LatentLens、因果激活修补与音频稀疏自编码器（AudioSAE）**定位内部电路并实施免重训推理期干预（各公式的完整矩阵求导与进阶对比表均收纳于折叠抽屉中）。

<a name="sec-7-5-1"></a>

### 7.5.1 层级岭回归线性探针与深层说话人重现

> **直觉锚点**：想知道 $L$ 层音频编码器每一层究竟把哪些特征“摊平到肉眼可分”，就冻结主干，只在第 $l$ 层隐藏态上配一把极简线性直尺（岭回归分类器）；同时用随机乱序标签跑一遍对照，减去死记硬背的虚高分，才是该层真正的线性解耦度。

对第 $l$ 层中心化隐藏矩阵 $\tilde{\mathbf{H}}^{(l)}\in\mathbb{R}^{N\times d}$ 与中心化独热标签 $\tilde{\mathbf{Y}}\in\mathbb{R}^{N\times C}$，加入正则系数 $\lambda>0$ 后岭回归拥有唯一对称正定闭式解，配合随机标签控制任务定义探针选择性 $S_{\mathrm{sel}}(l)$：

$$
\mathbf{W}^{*(l)} = \left(\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{H}}^{(l)} + \lambda \mathbf{I}_d\right)^{-1} \tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{Y}}, \qquad
S_{\mathrm{sel}}(l) = \mathrm{Acc}_{\mathrm{task}}(l) - \mathrm{Acc}_{\mathrm{ctrl}}(l)
\tag{7-9}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tilde{\mathbf{H}}^{(l)},\ \tilde{\mathbf{Y}}$ | 输入 | 第 $l$ 层去均值隐藏特征矩阵与去均值独热标签 | $\in\mathbb{R}^{N\times d}$，$\in\mathbb{R}^{N\times C}$；$N$ 为样本数、$d$ 为特征维、$C$ 为类别数 |
| $\lambda,\ \mathbf{I}_d,\ \mathbf{W}^{*(l)}$ | 调控/目标 | $L_2$ 正则强度、$d\times d$ 单位矩阵与唯一闭式探针权重 | $\lambda>0$ 保证求逆非奇异；$\mathbf{W}^{*(l)}\in\mathbb{R}^{d\times C}$ |
| $\mathrm{Acc}_{\mathrm{task}}(l),\ \mathrm{Acc}_{\mathrm{ctrl}}(l)$ | 状态 | 第 $l$ 层真实任务探针准确率与随机标签对照准确率 | $\in[0,1]$，后者度量高维特征记忆随机标签的虚高分 |
| $S_{\mathrm{sel}}(l)$ | 目标 | 扣除随机标签记忆后的真实线性解耦选择性 | $\in[-1,1]$，高准确率须同步高选择性 |

> **30 秒核对与 12 层分层梯度（`E07-13` 与图 39a）**：经典研究（Pasad 等，`2107.04734`）与 2025～2026 新探针（含 LoRA-Whisper 延迟特化 `2509.08454`）共同确立音频编码器的“浅层声学 → 中层韵律与音素 → 深层语义”分层梯度，并指出说话人音色并非单调消失，而是在中间音素层骤降后于最深层**重现**。在 `E07-13` 的 12 层基准（$\lambda=0.5$）与图 39a 中，声学峰在第 2 层、音素峰在第 7 层、语义峰均落在**第 11 层**（$l=11$，`E07-13` 另含第 6 层韵律峰），说话人准确率呈 U 形重现：`L1 0.8452 → L7 0.2262 → L12 0.6429`（回升 **`+0.4167`**）。

<details data-pdf-mode="open-compact">
<summary>推导证明：岭回归截距解耦、正定可逆性与正则两极退化</summary>

对未中心化目标 $\min_{\mathbf{W},\mathbf{b}}\|\mathbf{H}^{(l)}\mathbf{W}+\mathbf{1}\mathbf{b}^\top-\mathbf{Y}\|_F^2+\lambda\|\mathbf{W}\|_F^2$ 关于 $\mathbf{b}$ 求偏导置零，得 $\mathbf{b}^{*(l)}=\bar{\mathbf{y}}-\mathbf{W}^{*(l)\top}\bar{\mathbf{h}}^{(l)}$，代回即化为去均值形式并解得式 (7-9)。

对任意非零 $\mathbf{v}\in\mathbb{R}^d$，有 $\mathbf{v}^\top(\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{H}}^{(l)}+\lambda\mathbf{I}_d)\mathbf{v}=\|\tilde{\mathbf{H}}^{(l)}\mathbf{v}\|_2^2+\lambda\|\mathbf{v}\|_2^2\ge\lambda\|\mathbf{v}\|_2^2>0$，故严格正定必可逆。极限检验：$\lambda\to 0^+$ 且 $d\ge N$ 时最小二乘死记随机标签；$\lambda\to\infty$ 时 $\mathbf{W}^{*(l)}\to\mathbf{0}$，预测坍缩至类别先验 $\bar{\mathbf{y}}$。

</details>

<a name="sec-7-5-2"></a>

### 7.5.2 Logit Lens 与 `LatentLens`：看清“看对了位置却乱说”

**Logit Lens** 将第 $l$ 层隐态经 RMSNorm 直接乘以共享解嵌入矩阵 $\mathbf{W}_U\in\mathbb{R}^{V\times d}$，提前窥探词汇分布及距终层的 KL 散度收敛：

$$
\mathbf{p}^{(l)} = \operatorname{Softmax}\!\left(\mathbf{W}_U\,\operatorname{RMSNorm}\!\left(\mathbf{h}^{(l)}\right)\right), \qquad
d_{\mathrm{KL}}^{(l)} = D_{\mathrm{KL}}\!\left(\mathbf{p}^{(L)} \,\|\, \mathbf{p}^{(l)}\right)
\tag{7-10}
$$

> **符号速译**：$V$ 为词表规模，$L$ 为解码器总层数（层索引 $l\in\{1,\dots,L\}$）；$\mathbf{h}^{(l)}\in\mathbb{R}^d$ 为第 $l$ 层残差流向量；$\mathbf{W}_U\in\mathbb{R}^{V\times d}$ 为共享解嵌入矩阵；$\mathbf{p}^{(l)}\in\Delta^{V-1}$（$V$ 维概率单纯形，各分量非负且和为 $1$）为第 $l$ 层提前投射的词表分布；$d_{\mathrm{KL}}^{(l)}\ge 0$（单位 `nats`）度量第 $l$ 层与终层分布 $\mathbf{p}^{(L)}$ 的 KL 散度收敛差距（`E07-14` 由 L1 的 `4.1672 nats` 降至 L6 的 `0.0`）。Sun 等人（`2611.25789`）将 **LatentLens**（`2602.00462`）迁移至 AF3 与 Qwen2.5-Omni 后发现：幻觉事件与真实事件分到的音频注意力总量可能相近，但注意力加权概念分布 $\mathbf{q}_{\mathrm{att}}=\sum_t\alpha_t\mathbf{q}_t$ 与解码分布 $\mathbf{p}_{\mathrm{dec}}$ 严重脱节（`E07-14` 警报帧注意力达 `0.8000`，余弦对齐却仅 `0.1848`，JSD 高达 `0.3642 nats`）。

<a name="sec-7-5-3"></a>

### 7.5.3 因果激活修补与间接效应 $\mathrm{IE}(l)$

> **直觉锚点**：线性探针只证明第 $l$ 层“存着”该信息，不证明决策“用了”它。因果激活修补像修电路板：先喂受损对照音频让模型出错，再单独把第 $l$ 层芯片换成干净音频的缓存状态；若输出瞬间起死回生，该层就是真正的跨模态因果枢纽。

记目标类与干扰类的输出对数几率差为 $m=\operatorname{logit}(y_{\mathrm{true}})-\operatorname{logit}(y_{\mathrm{foil}})$，将受损前向第 $l$ 层覆写为干净激活 $\mathbf{h}_{\mathrm{clean}}^{(l)}$ 得 $m_{\mathrm{patch}}^{(l)}$，定义因果间接效应、归一化恢复度与逐层边际写入量：

$$
\mathrm{IE}(l) = m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}, \qquad
\mathrm{IE}_{\mathrm{norm}}(l) = \frac{m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}}{m_{\mathrm{clean}} - m_{\mathrm{corrupt}}}, \qquad
\Delta\mathrm{IE}(l) = \mathrm{IE}(l) - \mathrm{IE}(l - 1)
\tag{7-11}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $m_{\mathrm{clean}},\ m_{\mathrm{corrupt}}$ | 基线 | 干净音频与受损音频的输出对数几率差 | 实数标量，通常 $m_{\mathrm{clean}}>0>m_{\mathrm{corrupt}}$ |
| $m_{\mathrm{patch}}^{(l)}$ | 状态 | 受损前向在第 $l$ 层覆写干净激活后的对数几率差 | 实数标量 |
| $\mathrm{IE}(l),\ \mathrm{IE}(0)$ | 目标/边界 | 第 $l$ 层未归一化因果间接效应与第 0 层边界基线 | 实数标量，约定 $\mathrm{IE}(0)=0$ |
| $\mathrm{IE}_{\mathrm{norm}}(l),\ \Delta\mathrm{IE}(l)$ | 目标 | 累积归一化恢复比例与第 $l$ 层单层边际注入量 | $\mathrm{IE}_{\mathrm{norm}}(L)=1$；对应归一化增量为 $\Delta\mathrm{IE}_{\mathrm{norm}}(l)=\mathrm{IE}_{\mathrm{norm}}(l)-\mathrm{IE}_{\mathrm{norm}}(l-1)$ |

> **30 秒代入验算与退化边界**：3 层网络 $m_{\mathrm{clean}}=+2.0,\ m_{\mathrm{corrupt}}=-1.0$（总效应 `3.0`），覆写第 1/2/3 层分别得 $-0.9,\ +1.7,\ +2.0$，归一化恢复度 $\mathrm{IE}_{\mathrm{norm}}(l)$ 依次为 `3.3% / 90.0% / 100.0%`，第 2 层归一化增量 $\Delta\mathrm{IE}_{\mathrm{norm}}(2)$ 骤跳 `+86.7%` 锁定为核心枢纽。在 `E07-15` 的 6 层电路中，第 3 层归一化增量 $\Delta\mathrm{IE}_{\mathrm{norm}}(3)$ 边际骤跳 **`+0.6645`**（`0.0546 → 0.7191`）；当干净等于受损时 $\mathrm{IE}(l)\equiv 0$（误差 `0.0`）。

<details data-pdf-mode="open-compact">
<summary>推导证明：去噪修补（充分性）vs 加噪修补（必要性）与九头蛇代偿</summary>

因 Transformer 残差流逐层累加 $\mathbf{h}^{(l)}=\mathbf{h}^{(l-1)}+\Delta\mathbf{h}_{\mathrm{attn}}^{(l)}+\Delta\mathbf{h}_{\mathrm{mlp}}^{(l)}$，覆写整层会打包前 $l$ 层累计写入，须借差分 $\Delta\mathrm{IE}(l)$ 或单头修补定位单层贡献。将干净激活注入受损前向（去噪修补）度量因果**充分性**，反向把受损激活注入干净前向（加噪修补）度量因果**必要性**；在含并行“替补头”的 OR 门回路中，单头加噪因替补代偿会低估作用。类似跨模式因果子空间亦见于神经语音解码研究（`2602.01247`、`2609.31992`）。

</details>

<a name="sec-7-5-4"></a>

### 7.5.4 `AudioSAE` 特征解耦与免重训表征干预

> **直觉锚点**：单个神经元常呈**多义叠加**——像在 2 维平面里按 $120^\circ$ 硬塞进 3 个稀疏概念，直接把某维清零会误伤正常语音。过完备稀疏自编码器（SAE）把激活摊开到高维字典（$d_{\mathrm{sae}}\gg d_{\mathrm{model}}$），给笑声、耳语、非人声幻觉各配独立抽屉，从而精准拔除幻觉而不伤主干。

对隐藏激活 $\mathbf{x}\in\mathbb{R}^{d_{\mathrm{model}}}$，过完备 ReLU SAE 的编解码与 $L_1$ 稀疏目标写为：

$$
\begin{aligned}
\mathbf{z} &= \operatorname{ReLU}\!\left(\mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{enc}}\right) \in \mathbb{R}_{\ge 0}^{d_{\mathrm{sae}}}, \qquad
\hat{\mathbf{x}} = \mathbf{W}_{\mathrm{dec}}\mathbf{z} + \mathbf{b}_{\mathrm{dec}}, \\
\mathcal{L}_{\mathrm{SAE}}(\mathbf{x}) &= \|\mathbf{x} - \hat{\mathbf{x}}\|_2^2 + \lambda_1 \|\mathbf{z}\|_1, \qquad
\|\mathbf{W}_{\mathrm{dec}, :, j}\|_2 = 1 \;\;\forall j
\end{aligned}
\tag{7-12}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{x},\ \hat{\mathbf{x}},\ d_{\mathrm{model}}$ | 输入/结构 | 原始隐藏激活、SAE 重构向量与主干隐藏维度 | $\mathbf{x},\hat{\mathbf{x}}\in\mathbb{R}^{d_{\mathrm{model}}}$，差值 $\mathbf{x}-\hat{\mathbf{x}}$ 为未重构残差 |
| $\mathbf{z},\ d_{\mathrm{sae}}$ | 目标/结构 | 稀疏非负单义潜变量与过完备字典维度 | $\mathbf{z}\in\mathbb{R}_{\ge 0}^{d_{\mathrm{sae}}}$，常取 $d_{\mathrm{sae}}=4\times\sim 16\times d_{\mathrm{model}}$ |
| $\mathbf{W}_{\mathrm{enc}},\ \mathbf{b}_{\mathrm{enc}}$ | 参数 | 编码投影矩阵与编码偏置向量 | $\mathbf{W}_{\mathrm{enc}}\in\mathbb{R}^{d_{\mathrm{sae}}\times d_{\mathrm{model}}}$，$\mathbf{b}_{\mathrm{enc}}\in\mathbb{R}^{d_{\mathrm{sae}}}$ |
| $\mathbf{W}_{\mathrm{dec}},\ \mathbf{b}_{\mathrm{dec}}$ | 参数 | 解码字典矩阵与中心化解码偏置 | $\mathbf{W}_{\mathrm{dec}}\in\mathbb{R}^{d_{\mathrm{model}}\times d_{\mathrm{sae}}}$，$\mathbf{b}_{\mathrm{dec}}\in\mathbb{R}^{d_{\mathrm{model}}}$；每列 $\Vert \mathbf{W}_{\mathrm{dec},:,j}\Vert _2=1$ 防缩尺作弊 |
| $\mathcal{L}_{\mathrm{SAE}}(\mathbf{x}),\ \lambda_1$ | 目标/调控 | 重构误差与 $L_1$ 稀疏惩罚之和及惩罚系数 | 非负标量，$\lambda_1>0$ |

推理期执行 **AudioSAE 残差保留干预**（记抑制强度 $\gamma\triangleq 1-\alpha$），将幻觉潜元 $z_{j^*}$ 缩放为 $\alpha z_{j^*}$ 并保住未重构残差；而在多模态安全拒答干预中，**`SARSteer`**（`2510.17633`）先把纯文本拒答向量 $\mathbf{v}_{\mathrm{ref}}$ 沿良性安全子空间正交基 $\mathbf{Q}_{\mathrm{safe}}$ 消融投影，消除过拒答偏移：

$$
\tilde{\mathbf{x}} = \mathbf{x} - \gamma\, z_{j^*}\, \mathbf{W}_{\mathrm{dec}, :, j^*}, \qquad
\mathbf{v}_{\perp} = \frac{\left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}}{\left\|\left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}\right\|_2}, \qquad
\mathbf{h}' = \mathbf{h} + \eta\,\mathbf{v}_{\perp}
\tag{7-13}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tilde{\mathbf{x}},\ j^*,\ z_{j^*}$ | 目标/索引 | SAE 残差保留干预后激活、目标幻觉潜元下标与激活值 | $\tilde{\mathbf{x}}\in\mathbb{R}^{d_{\mathrm{model}}}$，$j^*\in\{1,\dots,d_{\mathrm{sae}}\}$，$z_{j^*}\ge 0$ |
| $\alpha,\ \gamma=1-\alpha$ | 调控 | 目标潜元保留系数与等效抑制强度 | $\gamma=0$ 无干预（$\alpha=1$）、$\gamma=1$ 硬置零（$\alpha=0$）；工程甜点 $\gamma\in[1.15,1.25]$ |
| $\mathbf{I},\ \mathbf{Q}_{\mathrm{safe}}$ | 结构 | $d_{\mathrm{model}}\times d_{\mathrm{model}}$ 单位矩阵与良性安全子空间正交基 | $\mathbf{Q}_{\mathrm{safe}}\in\mathbb{R}^{d_{\mathrm{model}}\times r}$（$r$ 为子空间维数，$\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{Q}_{\mathrm{safe}}=\mathbf{I}_r$） |
| $\mathbf{v}_{\mathrm{ref}},\ \mathbf{v}_{\perp}$ | 输入/目标 | 原始文本拒答方向与正交消融后的纯拒答单位方向 | $\in\mathbb{R}^{d_{\mathrm{model}}}$，$\Vert \mathbf{v}_{\perp}\Vert _2=1$ 且 $\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}_{\perp}=\mathbf{0}$ |
| $\mathbf{h},\ \mathbf{h}',\ \eta$ | 输入/目标/调控 | 安全干预前后的同层残差隐藏态（与 $\mathbf{x}$ 同属 $\mathbb{R}^{d_{\mathrm{model}}}$）及转向步长 | $\mathbf{h},\mathbf{h}'\in\mathbb{R}^{d_{\mathrm{model}}}$，$\eta\ge 0$ |

> **30 秒代入验算（2 维 $L_1$ 收缩补偿与 `E07-16`）**：设 $\mathbf{x}=(1.0,2.0)^\top$ 混有正交幻觉方向 $(1,0)^\top$ 与人声方向 $(0,1)^\top$；因 $L_1$ 软阈值收缩 `0.2`，SAE 编出 $z_{j^*}=0.8,\ z_1=1.8$。硬置零（$\gamma=1.0$）得 $(0.2,2.0)^\top$，残差虽保住人声 `2.0` 却留有 `0.2` 幻觉残余；取轻度过减 **$\gamma=1.25$（$\alpha=-0.25$，对应图 39b 工作点）**，得 $(1.0,2.0)^\top-1.25\times 0.8(1,0)^\top=\mathbf{(0.0,2.0)^\top}$，幻觉归零且人声毫发无损。在 `E07-16`（20 维 SAE，$R^2=0.9628,\ \mathrm{MCC}=0.9660$）中，取 $\gamma=1.15$（$\alpha=-0.15$）将幻觉触发率由 `1.000` 压至 **`0.050`**（降 **`95.0%`**）且干净语音 `1.000` 零损伤；`SARSteer` 将良性安全子空间漂移由 `0.6802` 精确归零至 **`0.000000`**。

<details data-pdf-mode="open-compact">
<summary>扩展细节：L1 收缩偏置、死亡特征与 2025～2026 音频 SAE 代表工作</summary>

若取消式 (7-12) 的单位列模长约束，将字典列与潜元同步缩放为 $(c\mathbf{W}_{\mathrm{dec},:,j}, z_j/c)$（$c\to\infty$）可使稀疏惩罚趋零而重构不变。在正交原子下求导得软阈值编码 $z_j^*=\max(0,\mathbf{W}_{\mathrm{dec},:,j}^\top(\mathbf{x}-\mathbf{b}_{\mathrm{dec}})-\lambda_1/2)$，直接证明活跃潜元被压短 $\lambda_1/2$。过强 $L_1$ 还会把部分 ReLU 半空间推离样本云形成死亡特征（`E07-16` 中 `dead_frac = 0.05`），大规模训练常改用 Top-$K$ 或 JumpReLU SAE。

- **AudioSAE**（Aparin 等，EACL 2026，`2602.05027`）：压制 Whisper 非人声幻觉约 **70%** 且 WER 几乎无损，HuBERT 潜元与人脑听觉 EEG 显著相关；
- **Whisper SAE Steering**（`2606.07473`）与 **Pluth 等**（`2605.12225`）：验证帧级幻觉与跨语种音素潜元均可线性解耦并免重训干预；
- **Mariotte 等**（`2509.24793`）与 **Steering Where to Listen**（`2606.11400`）：分别用于声乐属性压缩分析与免训练重定向时间注意力。

</details>

![图39 12 层音频编码器表征探测梯度与 AudioSAE 式 7-12/7-13 推理期去幻觉干预权衡](../figures/fig39_ch07_mech_interp_probing_sae.png)

![图112 音频大模型机理可解释性闭环：逐层探测、激活因果修补与 AudioSAE 单义干预](../figures/fig112_concept_audio_sae_patching.png)

**三步串读图 39 与图 112**：① 图 39(a) 展示 12 层浅层声学（$l=2$ 峰）→中层音素（$l=7$ 峰）→深层语义（$l=11$ 峰，与 `E07-13` 一致）的分层梯度；② 图 39(b) 对照式 (7-13) 抑制强度 $\gamma=1-\alpha$，工作点 `γ = 1.25` 抵消 $L_1$ 收缩残余实现约 `70%` 幻觉压降且几乎不损 WER，过度拉高至 `γ > 1.8` 则反噬干净语音；③ 图 112 将“探针/Logit Lens 定位 → 因果修补证因 → AudioSAE 与 SARSteer 低副作用干预”串成完整诊断手术链。

> **本节失效边界**：未经因果激活修补确认 $\mathrm{IE}(l)>0$ 就直接修改高探针层隐状态，或在严重 $L_1$ 收缩与死亡特征下做硬置零干预，会同时破坏正常音素与副语言保真度。

---

<a name="sec-7-6"></a>

## 7.6 失效边界、工程选型与 16 道零 GPU 练习（E07-01 ～ E07-16）

<a name="sec-7-6-1"></a>

### 7.6.1 本章核心机制的一句话可证伪失效边界总账

- **CLAP 全局池化时间盲**：不含时序保留的全局池化向量用于起止定位时，片段 mAP 虽近 `1.0`，帧级 IoU 常跌破 `0.25`，倒序对 $A\to B$ vs $B\to A$ 余弦逼近 `1.0`。
- **高频脉冲与快音符池化塌陷**：事件间隔短于两倍帧移（$f_r < 2/\Delta t_{\mathrm{event}}$）时，低帧率均值池化填平波谷，导致计数与快节奏音符系统性漏计。
- **MMAU 版本、子集与变体混比**：混用原 test-mini 与 `v05.15.25`、拿 Sound 单子集冒充总分，或混淆 `AF-Next` 三变体，会产生超 5～7 个百分点的虚假分差。
- **跨语料情感失校准与反讽劫持**：跨语料部署 SER 未做说话人 z-norm 时 UA 滑坡超 15 pp；融合权重 $\alpha>\Delta_a/(\Delta_a+\Delta_t)$ 且缺同文异情样本时，模型按字面误判反讽。
- **无锚定长链 TSR 倒置与开放幻觉**：未加声学锚定的长 `<think>` 越过 $L^*=44$ token 后准确率反低于短链；仅看选择题易漏检开放式音频幻觉（MISHAP-Bench）。
- **相关性冒充因果性与安全过拒答**：未经 $\mathrm{IE}(l)>0$ 验证即修改高探针层，或未做良性子空间正交消融即注入拒答向量，会显著损伤正常音频理解。

<a name="sec-7-6-2"></a>

### 7.6.2 工程选型速查矩阵（截至 2026-12-25）

| 业务需求与核心约束 | 推荐起点模型或路线 | 关键配置与防失效要点 | 跨章衔接 |
|---|---|---|---|
| **零样本声学检索与打分** | LAION-CLAP / MS-CLAP | 维持大批量负例与截断温度；近义事件细化提示模板 | 第 8 章生成重排 |
| **开放字幕、长录音与音乐理解** | MiDashengLM-7B / Qwen3-Omni-Captioner（Apache-2.0）/ AF-Next（NC）/ Music-Flamingo / Nova 2 Omni | 计数与定位保 $\ge 12.5\ \mathrm{Hz}$ 与时间戳；商用规避 NC 权重 `L12` | 第 8 章音乐生成；[生态看板](../site/ecosystem.html) |
| **语音情感与副语言分析** | emotion2vec+ + SECap / Emotion-LLaMA v2 / Omni-Emotion | 同步监控 UA 与 Macro-F1；部署期开说话人滑动 z-norm | 第 4 章富文本 ASR；第 15 章 |
| **多跳声学推理与流式思考** | Step-Audio-R1 / Audio-DeepThinker / AudioRubrics-7B / Audio-R1 / Gemini 4 Live | 用 MGRD、反事实验证或局部高帧率重放工具防 TSR | 第 9～10 章双工；第 13 章 RL |
| **幻觉审计与免重训治理** | 岭回归探针 + LatentLens + 因果修补 + AudioSAE + SARSteer | 先证因（$\Delta\mathrm{IE}$），再保留残差做 $\gamma\in[1.15,1.25]$ 干预 | 第 4 章幻觉；第 16 章安全 |

<a name="sec-7-6-3"></a>

### 7.6.3 本章 16 道零 GPU 动手练习（核心 5 题 + 拓展 11 题）

在仓库根目录执行以下命令，可在普通笔记本 CPU 上约 `0.36 s` 内一次性复现全部 16 道确定性实验（算法核位于 `codes/chapters/ch07/core/`）并完成 6 段试听音频的字节级核验：

```bash
.venv/bin/python -m codes.chapters.ch07.chapter07_experiments
.venv/bin/python -m codes.chapters.ch07.examples.generate_ch07_audio --check
```

正文展开覆盖五大主干公式的 **5 道核心练习**（`E07-01`、`E07-05`、`E07-09`、`E07-10`、`E07-11`），其余 **11 道拓展与前沿挑战题**按顺排编号分组折叠，全部 16 个锚点与 CLI 命令一一对应。

<a id="e07-01"></a>

#### E07-01 `[核心 · 纸笔]`：CLAP 对称 InfoNCE 手算与正交退化极限

设 $B=2$，单位化音频嵌入 $\hat{\mathbf{a}}_1=(1,0)^\top,\ \hat{\mathbf{a}}_2=(0,1)^\top$，单位化文本嵌入 $\hat{\mathbf{t}}_1=(0.8,0.6)^\top,\ \hat{\mathbf{t}}_2=(0.6,0.8)^\top$，温度 $T_{\mathrm{temp}}=0.5$。按式 (7-1) 手算音到文损失、文到音损失、总损失 $\mathcal{L}_{\mathrm{CLAP}}$ 及单批估计值 $\ln B-\mathcal{L}_{\mathrm{CLAP}}$；并求 $B=4$ 严格正交（$S_{ij}\equiv 0,\ T_{\mathrm{temp}}=0.07$）时的精确损失值。

<details>
<summary>提示</summary>

先算 $2\times 2$ 余弦矩阵 $\mathbf{S}=\hat{\mathbf{A}}\hat{\mathbf{T}}^\top$；化简 $-\ln\frac{e^a}{e^a+e^b}=\ln(1+e^{-(a-b)})$ 只依赖对数几率差。

</details>

<details>
<summary>关键一步</summary>

内积得 $S_{11}=S_{22}=0.8,\ S_{12}=S_{21}=0.6$；除以 $T_{\mathrm{temp}}=0.5$ 得 $L_{11}=1.6,\ L_{12}=1.2$（差 `0.4`）。

</details>

<details>
<summary>最终答案</summary>

双向损失相等：$\mathcal{L}_{a\to t}=\mathcal{L}_{t\to a}=\mathcal{L}_{\mathrm{CLAP}}=\ln(1+e^{-0.4})\approx\mathbf{0.513015\ \mathrm{nats}}$，单批互信息估计为 $\ln 2-0.513015=\mathbf{0.180132\ \mathrm{nats}}$。正交 $B=4$ 时所有 $L_{ij}=0$，损失精确等于 $\ln 4\approx\mathbf{1.386294\ \mathrm{nats}}$（误差 `0.0`）。

</details>

<details>
<summary>拓展练习：E07-02 ～ E07-04（CLAP 超球面梯度、零样本近义边距与 SED 池化裂痕）</summary>

<a id="e07-02"></a>

#### E07-02 `[拓展 · 零 GPU]`：CLAP 超球面解析梯度核验与温度锐度扫参

在 `chapter07_experiments.py`（种子 `2026`，$5\times 6$ 随机矩阵，$T_{\mathrm{temp}}=0.07$）上按式 (7-2) 以步长 $10^{-6}$ 中心有限差分核验音频嵌入切空间梯度与温度梯度，并在对齐 $4\times 4$ 批上比较 $T_{\mathrm{temp}}\in\{0.02,0.07,0.50\}$ 的损失。

<details>
<summary>提示</summary>

球面切向梯度与单位向量 $\hat{\mathbf{a}}_i$ 内积必为零，因此须减去径向投影 $(\mathbf{g}^\top\hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i$。

</details>

<details>
<summary>关键一步</summary>

验证 $(\mathbf{g}_{\hat{\mathbf{a}},i}-(\mathbf{g}_{\hat{\mathbf{a}},i}^\top\hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i)^\top\hat{\mathbf{a}}_i\equiv 0$。

</details>

<details>
<summary>最终答案</summary>

音频嵌入梯度最大误差 **`1.62e-9`**，温度标量梯度误差 **`3.75e-8`**；三档温度损失依次为 $T_{\mathrm{temp}}=0.02\to\mathbf{0.000000}$、$0.07\to\mathbf{0.000011}$、$0.50\to\mathbf{0.364548}\ \mathrm{nats}$。

</details>

<a id="e07-03"></a>

#### E07-03 `[拓展 · 零 GPU]`：零样本六类声学概念检索与近义混淆边距

在 $\mathbb{R}^{12}$ 构造 6 个声学原型（其中警笛混入警报方向 $\mathbf{t}_6=0.85\mathbf{q}_6+0.35\mathbf{q}_1$），音频叠标准差 `0.18` 高斯噪声（$T_{\mathrm{temp}}=0.07$）。手算无噪时警笛与警报原型余弦，并按式 (7-3) 核验零样本 Top-1、双向 Recall@1 与最小/平均边距。

<details>
<summary>提示</summary>

正交基满足 $\mathbf{q}_1\perp\mathbf{q}_6$，故 $\|\mathbf{t}_6\|_2=\sqrt{0.85^2+0.35^2}$。

</details>

<details>
<summary>关键一步</summary>

无噪固有余弦为 $0.35/\sqrt{0.845}\approx\mathbf{0.3808}$。

</details>

<details>
<summary>最终答案</summary>

Top-1 与双向 Recall@1 均为 **`1.0000`**；六类平均边距 **`0.6341`**，最小边距被警报与警笛压低至 **`0.3608`**。

</details>

<a id="e07-04"></a>

#### E07-04 `[拓展 · 纸笔]`：片段级音频标签 mAP 与帧级事件检测 SED 的割裂

6 段各 40 帧音频（前 4 段事件区间 $[6,14),[18,28),[24,30),[4,10)$，后 2 段负例），帧级模型在事件帧输出 `0.85`、其余 `0.12`（阈值 `0.5`）。对比逐帧预测与全局最大池化再广播回帧级的片段 AP、帧级 F1 与帧级 IoU。

<details>
<summary>提示</summary>

F1 与 IoU 的分母均不包含真负例 `TN`。

</details>

<details>
<summary>关键一步</summary>

真实正例总帧数 $8+10+6+6=\mathbf{30}$；广播后 4 段全判正例共 `160` 帧（`TP=30, FP=130, FN=0`）。

</details>

<details>
<summary>最终答案</summary>

两者片段 `AP` 均为 **`1.0000`**；逐帧预测 F1 与 IoU 为 `1.0000`，全局最大池化广播后跌至 $\mathrm{F1}=60/190\approx\mathbf{0.3158}$、$\mathrm{IoU}=30/160=\mathbf{0.1875}$。

</details>

</details>

<a id="e07-05"></a>

#### E07-05 `[核心 · 零 GPU]`：时序顺序盲诊断（$A\to B$ 对比 $B\to A$）

将配套音轨 `ch07_temporal_order_ab_vs_ba.wav`（$2.4\ \mathrm{s}, 16\ \mathrm{kHz}$）沿中点拆为前半段（`0.10–0.55 s` 真实男声→`0.65–1.10 s` 真实女声）与后半段（`1.30–1.75 s` 女声→`1.85–2.30 s` 男声）。依据式 (7-4) 解释全局均值池化余弦为何趋近 `1.0`，并在 STFT（窗长 `400`、帧移 `160`）上核验池化余弦、保序展平余弦及低频（`350–1200 Hz`）减高频（`>=2000 Hz`）的能量质心时差。

<details>
<summary>提示</summary>

沿时间求和再求均值满足加法交换律，两半段只是帧序列顺序置换。

</details>

<details>
<summary>关键一步</summary>

由式 (7-4) $\bar{\mathbf{x}}_{A\to B}=\bar{\mathbf{x}}_{B\to A}$，全局池化抹去帧下标。

</details>

<details>
<summary>最终答案</summary>

全局均值池化余弦高达 **`1.000000`**，保序展平余弦骤降至 **`0.2757`**；男女声先后对调后两频带质心时差发生显著偏移：前半 **`-0.1063 s`**、后半 **`-0.0154 s`**。

</details>

<details>
<summary>拓展练习：E07-06 ～ E07-08（脉冲计数塌陷、SER 韵律提取与跨语料 z-norm）</summary>

<a id="e07-06"></a>

#### E07-06 `[拓展 · 纸笔]`：高速重复瞬态脉冲在低帧率池化下的计数塌陷

100 Hz 包络含 5 次高斯脉冲（间隔 $\Delta t=110\ \mathrm{ms}$，脉宽 $35\ \mathrm{ms}$），平均池化至 $\{100,50,12.5,3\}\ \mathrm{Hz}$ 后统计高于峰值 `35%` 的局部极大值个数。估算每峰谷周期两帧的参考帧率，并核验四档检出数。

<details>
<summary>提示</summary>

参考帧移 $\Delta t/2=55\ \mathrm{ms}$，对应帧率 $2/0.110\approx 18.18\ \mathrm{Hz}$。

</details>

<details>
<summary>关键一步</summary>

四档非重叠均值池化步长依次为 `1, 2, 8, 33` 帧（`10 / 20 / 80 / 330 ms`）。

</details>

<details>
<summary>最终答案</summary>

四档检出脉冲数依次为 **`5, 5, 2, 1`**（真值 `5`）；一旦步长超半周期 `55 ms`，波谷被填平且下游大模型无法复原。

</details>

<a id="e07-07"></a>

#### E07-07 `[拓展 · 零 GPU]`：三段受控 SER 试听音轨的声学韵律物理量提取

对共享导出增益（`0.55`）的三段真实人声 SER 音轨按式 (7-5) 提取 $\bar{f}_0$、语速、停顿占比、活跃帧谱质心与 $\mathrm{Jitter}_{\mathrm{rel}}$（窗 `512`、帧移 `160`、活跃门限 `-18 dB`），核对三者物理指纹差异。

<details>
<summary>提示</summary>

高唤醒对应高 $\bar{f}_0$、高语速与高谱质心；犹豫态对应高停顿占比。

</details>

<details>
<summary>关键一步</summary>

运行 `chapter07_experiments.py` 核对 `E07-07` 与 §7.3.1 表格。

</details>

<details>
<summary>最终答案</summary>

激动音轨 $\bar{f}_0=\mathbf{197.03\ \mathrm{Hz}}$、语速 `5.83 Hz`、谱质心 `685.3 Hz`、停顿 `0.114`；平静音轨 `93.57 Hz` / `2.92 Hz` / `665.2 Hz` / `0.342`；犹豫音轨 `97.52 Hz`、停顿占比 **`0.570`**、$\mathrm{Jitter}_{\mathrm{rel}}=\mathbf{0.0607}$。

</details>

<a id="e07-08"></a>

#### E07-08 `[拓展 · 零 GPU]`：SER 类别不平衡下的跨语料偏移与说话人 z-norm 修复

4 类情感不平衡测试集（中性 `180`、高兴 `60`、愤怒 `45`、悲伤 `45`，共 `330` 条）施加仿射域偏移后运行 `E07-08`。手算全猜中性的 WA 与 UA，并对比源域、裸迁移与域内 z-norm 后的 WA 与 UA。

<details>
<summary>提示</summary>

仿射变换 $x'=sx+b$（$s>0$）经 z-norm 后精确还原为 $(x-\mu)/\sigma$。

</details>

<details>
<summary>关键一步</summary>

全猜中性得 $\mathrm{WA}=180/330\approx\mathbf{0.5455}$，而 $\mathrm{UA}=1/4=\mathbf{0.2500}$。

</details>

<details>
<summary>最终答案</summary>

源域 `WA=0.9152, UA=0.8875`；裸迁移跌至 `WA=0.6970, UA=0.7042`（UA 降 `18.33 pp`）；域内 z-norm 免重训恢复至 **`WA=0.9152, UA=0.8819`**。

</details>

</details>

<a id="e07-09"></a>

#### E07-09 `[核心 · 纸笔]`：反讽语音中文本捷径翻转的临界权重阈值

设愤怒反讽三分类（`0` 愤怒、`1` 高兴、`2` 中性）的声学对数几率为 $\mathbf{z}_{\mathrm{aud}}=(2.4,-0.8,0.2)^\top$，文本字面为 $\mathbf{z}_{\mathrm{txt}}=(-1.0,3.0,0.1)^\top$，融合为 $\mathbf{z}(\alpha)=(1-\alpha)\mathbf{z}_{\mathrm{aud}}+\alpha\mathbf{z}_{\mathrm{txt}}$。按式 (7-6) 手算临界翻转权重 $\alpha^*$，并给出 $\alpha\in\{0.35,0.50,0.70\}$ 时的融合向量与预测类别。

<details>
<summary>提示</summary>

分别算出声学类 0 领先类 1 的边距 $\Delta_a$ 与文本类 1 反超类 0 的边距 $\Delta_t$。

</details>

<details>
<summary>关键一步</summary>

$\Delta_a=2.4-(-0.8)=3.2$，$\Delta_t=3.0-(-1.0)=4.0$。

</details>

<details>
<summary>最终答案</summary>

临界翻转点 $\alpha^*=3.2/7.2=\mathbf{4/9\approx 0.4444}$。$\alpha=0.35$ 得 $(\mathbf{1.21},\ 0.53,\ 0.165)$ 判类 `0`（正确）；$\alpha=0.50$ 得 $(0.70,\ \mathbf{1.10},\ 0.15)$ 误判类 `1`；$\alpha=0.70$ 得 $(0.02,\ \mathbf{1.86},\ 0.13)$ 高置信误判类 `1`。

</details>

<a id="e07-10"></a>

#### E07-10 `[核心 · 推导]`：长声学思维链中的音频注意力质量衰减

采用本章统一标定参数 $T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$，按式 (7-7) 手算 $s=20$ 与 $s=500$ 的单步音频注意力 $A_{\mathrm{aud}}(s)$，并对照脚本核验 $L_{\mathrm{cot}}\in\{0,20,60,120,250,500\}$ 上的全链平均 $\bar{A}_{\mathrm{aud}}$ 与末端单步 $A_{\mathrm{aud}}$。

<details>
<summary>提示</summary>

分母竞争项为 $s\exp(1.6+0.004s)$；$s=500$ 时 $e^{3.6}\approx 36.5982$。

</details>

<details>
<summary>关键一步</summary>

$s=20$ 时竞争项 $20 e^{1.68}\approx 107.31\Rightarrow A_{\mathrm{aud}}(20)\approx\mathbf{0.6508}$；$s=500$ 时竞争项 $500 e^{3.6}\approx 18{,}299.1\Rightarrow A_{\mathrm{aud}}(500)\approx\mathbf{0.0108}$。

</details>

<details>
<summary>最终答案</summary>

随 $L_{\mathrm{cot}}\in\{0,20,60,120,250,500\}$ 递增，全链均值 $\bar{A}_{\mathrm{aud}}$ 为 `[1.0000, 0.7964, 0.5791, 0.4114, 0.2496, 0.1381]`，末端单步 $A_{\mathrm{aud}}$ 为 `[1.0000, 0.6508, 0.3461, 0.1723, 0.0561, 0.0108]`——末端仅剩 `1.08%` 时，结论已完全脱离声音。

</details>

<a id="e07-11"></a>

#### E07-11 `[核心 · 推导]`：朴素长思维链倒置扩展对比 MGRD 正向扩展

严格沿用 `E07-10` 与式 (7-7) 的同一组标定参数（$T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$），按式 (7-8) 取 $p_{\mathrm{ideal}}(L)=0.58+0.34(1-e^{-L/45})$、$p_{\mathrm{surr}}=0.42$ 与 MGRD 保底 $g_{\mathrm{MGRD}}(L)=\max(\bar{A}_{\mathrm{aud}}(L),0.78)$，在 $L_{\mathrm{cot}}\in\{0,20,40,60,100,200,400\}$ 上评估准确率。手算 $L=400$ 处 MGRD 准确率，并求出朴素 TSR 峰值位置 $L^*$、倒置跌落幅度与 MGRD 净增益。

<details>
<summary>提示</summary>

在 $L=400$ 处 $e^{-400/45}\approx 0.000138$，且 $\bar{A}_{\mathrm{aud}}(400)<0.78$，故 $g_{\mathrm{MGRD}}(400)=0.78$。

</details>

<details>
<summary>关键一步</summary>

$p_{\mathrm{ideal}}(400)\approx 0.91995$，代入式 (7-8) 得 $0.78\times 0.91995+0.22\times 0.42=\mathbf{0.8100}$。

</details>

<details>
<summary>最终答案</summary>

朴素 TSR 链在粗网格采样点 **$L=40$ token** 取最大采样值 **`0.6613`**（式 (7-8) 精确离散解析峰位于 $L^*=44$，`0.6617`），至 $L=400$ 反跌至 **`0.5044`**（较粗网格采样峰倒置下跌 **`-15.69 pp`**）；MGRD 稳定爬升至 **`0.8100`**，相对朴素长链净胜 **`+30.55 pp`**（按未舍入原值）。

</details>

<details>
<summary>拓展练习：E07-12 ～ E07-16（MGRD 双门控过滤与 §7.5 机理可解释性挑战）</summary>

<a id="e07-12"></a>

#### E07-12 `[拓展 · 纸笔]`：★ 概念级 MGRD 声学锚定轨迹过滤器

20 条候选思维链中 12 条答对（含 7 条高锚定 `0.88,0.84,0.79,0.76,0.91,0.72,0.82` 与 5 条低锚定捷径 `0.21,0.34,0.18,0.42,0.29`）、8 条答错。门限 $\theta_g=0.65$ 时对比朴素筛选与 MGRD 双门控的保留数与平均锚定度。

<details>
<summary>提示</summary>

MGRD 为“答对且 $g\ge 0.65$”的与门过滤。

</details>

<details>
<summary>关键一步</summary>

7 条高锚定之和 `5.72`，5 条捷径之和 `1.44`。

</details>

<details>
<summary>最终答案</summary>

朴素保留 12 条、均值 `7.16/12 = 0.5967`；MGRD 剔除 5 条捷径保留 7 条、均值跃升至 `5.72/7 =` **`0.8171`**（净升 **`+0.2204`**）。

</details>

<a id="e07-13"></a>

#### E07-13 `[挑战 ★ · 机理实验]`：12 层岭回归线性探针与深层说话人重现

在 12 层合成特征（$N=240, d=24, \lambda=0.5$）上按式 (7-9) 运行 `E07-13`，找出声学、韵律、音素与语义峰值层并核验说话人 U 形重现幅度。

<details>
<summary>提示</summary>

格拉姆矩阵加 $\lambda\mathbf{I}_d$ 后特征值严格 $\ge\lambda>0$，保证闭式解唯一。

</details>

<details>
<summary>关键一步</summary>

运行 `chapter07_experiments.py` 读取 5 条逐层曲线峰值。

</details>

<details>
<summary>最终答案</summary>

峰值层依次为声学 **L2**、韵律 **L6**、音素 **L7**、语义 **L11**；说话人呈 U 形重现：`L1 0.8452 → L7 0.2262 → L12 0.6429`（回升 **`+0.4167`**）。

</details>

<a id="e07-14"></a>

#### E07-14 `[挑战 ★ · 机理实验]`：Logit Lens 收敛与 LatentLens 声音幻觉诊断

① 按式 (7-10) 运行 6 层 Logit Lens 核验 Top-1 轨迹与 KL 收敛；② 8 帧音频仅第 2～4 帧（0-based）为警报 `(0.88,0.04,0.04,0.04)`，余 5 帧为背景 `(0.10,0.10,0.10,0.70)`，注意力权重 `(0.04,0.06,0.28,0.32,0.20,0.05,0.03,0.02)`，幻觉输出 $\mathbf{p}_{\mathrm{dec}}=(0.08,0.07,0.80,0.05)$，手算警报帧注意力总量、$\mathbf{q}_{\mathrm{att}}$ 及与 $\mathbf{p}_{\mathrm{dec}}$ 的余弦并核验 JSD。

<details>
<summary>提示</summary>

索引 2～4 帧注意力之和为 `0.80`，其余 5 帧之和为 `0.20`。

</details>

<details>
<summary>关键一步</summary>

$\mathbf{q}_{\mathrm{att}}=0.80(0.88,0.04,0.04,0.04)+0.20(0.10,0.10,0.10,0.70)=(0.724,0.052,0.052,0.172)$。

</details>

<details>
<summary>最终答案</summary>

Logit Lens Top-1 为 `[1,1,0,0,0,0]`，KL 由 `4.1672` 降至 `0.0`；LatentLens 真实帧注意力 **`0.8000`**，但对齐余弦仅 **`0.1848`**、JSD 高达 **`0.3642 nats`**。

</details>

<a id="e07-15"></a>

#### E07-15 `[挑战 ★ · 机理实验]`：因果激活修补与精确间接效应 $\mathrm{IE}(l)$ 定位

在 6 层音频残差回路上按式 (7-11) 运行 `E07-15`，证明干净等于受损时 $\mathrm{IE}(l)\equiv 0$、末层覆写 $\mathrm{IE}_{\mathrm{norm}}(L)=1$，并用差分 $\Delta\mathrm{IE}_{\mathrm{norm}}(l)$ 锁定核心因果写入层。

<details>
<summary>提示</summary>

累积曲线末层必然为 `1.0`，真实写入层对应相邻层最大跳变。

</details>

<details>
<summary>关键一步</summary>

$m_{\mathrm{clean}}=+1.9693,\ m_{\mathrm{corrupt}}=-1.3541$（总差 `3.3234`）。

</details>

<details>
<summary>最终答案</summary>

归一化恢复度为 `[0.0246, 0.0546, 0.7191, 0.9346, 0.9646, 1.0000]`，第 3 层边际骤跳 **`+0.6645`** 锁定为核心写入层；退化自检误差 `0.0`。

</details>

<a id="e07-16"></a>

#### E07-16 `[挑战 ★ · 机理实验]`：AudioSAE 幻觉钳制与 SARSteer 正交安全投影

① 按式 (7-12)～(7-13) 在 8 维空间训练 20 维 SAE 并以 $\alpha=-0.15$（$\gamma=1.15$）钳制幻觉潜元；② 设良性安全子空间 $\mathbf{Q}_{\mathrm{safe}}=\mathbf{I}_{8\times 3}$，原始拒答向量 $\mathbf{v}_{\mathrm{ref}}=(0.55,0.35,0.20,0.70,0.20,0.10,0,0)^\top$，手算朴素单位引导与 SARSteer 正交投影在良性子空间的漂移。

<details>
<summary>提示</summary>

$\|\mathbf{v}_{\mathrm{ref}}\|_2=\sqrt{1.005}\approx 1.0025$，前 3 维模长 $\sqrt{0.465}\approx 0.6819$。

</details>

<details>
<summary>关键一步</summary>

$(\mathbf{I}-\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top)\mathbf{v}_{\mathrm{ref}}$ 直接将前 3 维安全分量归零。

</details>

<details>
<summary>最终答案</summary>

AudioSAE 达 $R^2=\mathbf{0.9628},\ L_0=\mathbf{3.638},\ \mathrm{MCC}=\mathbf{0.9660}$，幻觉触发率由 `1.000` 降至 **`0.050`**（降 **`95.0%`**）且干净语音 `1.000` 零损；SARSteer 将良性子空间漂移从 `0.6819/1.0025=` **`0.6802`** 精确归零至 **`0.000000`**。

</details>

</details>

---

## 原始资料与延伸阅读

1. **声学编码器、语料与 CLAP 家族**：Gemmeke et al. (2017), *AudioSet* (ICASSP); Kim et al. (2019), *AudioCaps* (`N19-1011`); Drossos et al. (2020), *Clotho* ([arXiv:1910.09387](https://arxiv.org/abs/1910.09387)); Mei et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Gong et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Koutini et al. (2021), *PaSST* ([arXiv:2110.05069](https://arxiv.org/abs/2110.05069)); Chen et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Chen et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Elizalde et al. (2022/2023), *CLAP & MS-CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2309.05767](https://arxiv.org/abs/2309.05767)); Wu et al. (2022), *LAION-CLAP* ([arXiv:2211.06687](https://arxiv.org/abs/2211.06687)).
2. **LALMs、音乐理解与基准**：Tang et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chu et al. (2024), *Qwen2-Audio* ([arXiv:2407.10759](https://arxiv.org/abs/2407.10759)); Xu et al. (2025) / Qwen Team (2026), *Qwen3-Omni & Qwen3.5-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765), [arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Goel et al. (2025) / Ghosh et al. (2025/2026), *Audio Flamingo 3, Music-Flamingo & AF-Next* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128), [arXiv:2511.10289](https://arxiv.org/abs/2511.10289), [arXiv:2604.10905](https://arxiv.org/abs/2604.10905)); Li et al. (2023), *MERT* ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); Yuan et al. (2024), *ChatMusician* ([arXiv:2402.16153](https://arxiv.org/abs/2402.16153)); Zhu et al. (2025), *MuQ* ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108)); Lu et al. (2025), *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Dinkel et al. (2025), *MiDashengLM* ([arXiv:2508.03983](https://arxiv.org/abs/2508.03983)); Tongyi Fun Team (2025), *Fun-Audio-Chat* ([arXiv:2512.20156](https://arxiv.org/abs/2512.20156)); Xiaomi MiMo Core Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Sakshi et al. (2024), *MMAU* ([arXiv:2410.19168](https://arxiv.org/abs/2410.19168)); Ma et al. (2025), *MMAR* ([arXiv:2505.13032](https://arxiv.org/abs/2505.13032)); Kumar et al. (2025), *MMAU-Pro* ([arXiv:2508.13992](https://arxiv.org/abs/2508.13992)); Kulkarni et al. (2026), *TEMPO* ([arXiv:2608.29999](https://arxiv.org/abs/2608.29999)); Dai et al. (2026), *TAG-Bench* ([arXiv:2609.01542](https://arxiv.org/abs/2609.01542)); AWS *Amazon Nova 2 Omni* & Google DeepMind *Gemini 3.7 Flash* / *MISHAP-Bench* (2026).
3. **情感副语言与声学推理**：Ma et al. (2023), *emotion2vec* ([arXiv:2312.15185](https://arxiv.org/abs/2312.15185)); Xu et al. (2023), *SECap* ([arXiv:2312.10381](https://arxiv.org/abs/2312.10381)); Cheng et al. (2024) / Peng et al. (2026), *Emotion-LLaMA v1/v2* ([arXiv:2406.11161](https://arxiv.org/abs/2406.11161), [arXiv:2601.16449](https://arxiv.org/abs/2601.16449)); Yang et al. (2025), *Omni-Emotion* ([arXiv:2501.09502](https://arxiv.org/abs/2501.09502)); Li et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Tian et al. (2025) / Zhang et al. (2026), *Step-Audio-R1 & R1.5* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848), [arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin et al. (2026), *StepAudio 3 Realtime* ([arXiv:2609.14005](https://arxiv.org/abs/2609.14005)); He et al. (2026), *Audio-DeepThinker* ([arXiv:2604.18187](https://arxiv.org/abs/2604.18187)); *Audio-Cogito* ([arXiv:2604.12527](https://arxiv.org/abs/2604.12527)); Yu et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831)); Jeong et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)); Yang et al. (2025), *SAKURA* ([arXiv:2505.13237](https://arxiv.org/abs/2505.13237)); Zhou et al. (2025), *Daily-Omni* ([arXiv:2505.17862](https://arxiv.org/abs/2505.17862)); Ye et al. (2026), *VoiceGiraffe* ([arXiv:2605.27976](https://arxiv.org/abs/2605.27976)); *Not All Audio Counts* ([arXiv:2612.13543](https://arxiv.org/abs/2612.13543)).
4. **机理可解释性、AudioSAE 与干预**：Pasad et al. (2021), *Layer-wise Analysis of SSL Speech* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734)); Ma et al. (2025), *LoRA-Whisper SER Interpretability* ([arXiv:2509.08454](https://arxiv.org/abs/2509.08454)); Mariotte et al. (2025), *Audio Foundation Model SAEs* ([arXiv:2509.24793](https://arxiv.org/abs/2509.24793)); Lin et al. (2025), *SARSteer* ([arXiv:2510.17633](https://arxiv.org/abs/2510.17633)); Krojer et al. (2026), *LatentLens* ([arXiv:2602.00462](https://arxiv.org/abs/2602.00462)); Sun et al. (2026), *From Attention to Semantics* ([arXiv:2611.25789](https://arxiv.org/abs/2611.25789)); Maghsoudi et al. (2026), *Causal Subspaces in Brain-to-Speech* ([arXiv:2602.01247](https://arxiv.org/abs/2602.01247), [arXiv:2609.31992](https://arxiv.org/abs/2609.31992)); Aparin et al. (2026), *AudioSAE & Whisper Steering* ([arXiv:2602.05027](https://arxiv.org/abs/2602.05027), [arXiv:2606.07473](https://arxiv.org/abs/2606.07473)); Pluth et al. (2026), *Whisper SAEs* ([arXiv:2605.12225](https://arxiv.org/abs/2605.12225)); Lin & Lee (2026), *Steering Where to Listen* ([arXiv:2606.11400](https://arxiv.org/abs/2606.11400)).
