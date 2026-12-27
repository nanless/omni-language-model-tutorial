# 第 7 章 · 通用音频理解、情感副语言、声学推理与机理可解释性

🌐 **简体中文** ｜ [English](../chapters_en/07_audio-understanding-reasoning.md)

> **预计精读耗时**：约 40 分钟（速览核心主干约 16 分钟）｜**前置门槛**：[第 0 章](00_math-foundations.md)（余弦相似度、Softmax、交叉熵）、[第 2 章](02_acoustic-frontends-ssl.md)听觉前端层级演化律及[第 6 章](06_multistream-omni-architectures.md)全模态主干。
>
> **LLM 工程师快速差分通道**
>
> - **可快速略过（与文本/视觉模型同构）**：基础双塔对比 InfoNCE 框架、常规指令微调与通用线性探针概念。
> - **本章真正新增的听觉认知壁垒**：① 声波按**线性相加**而非视觉遮挡叠加，全局时间池化会触发**时序全盲**，低帧率则引发**脉冲计数塌陷**（§7.1–§7.2）；② 同句字面下的**反讽文本捷径**——一旦文本融合权重越过临界点 $\alpha^* = \Delta_a/(\Delta_a+\Delta_t)$，模型立刻被字面词义劫持（§7.3）；③ 纯文本少见的 **Audio-CoT 倒置扩展**——无锚定长 `<think>` 在自回声效应下把音频注意力压至 `1%`，准确率越想越低（§7.4）；④ 层级表征 U 形律与免重训表征去幻觉直觉（§7.5）。

想象一段街头录音：警笛压着雨点由远及近，背景里有人拖长语调冷笑一句“行啊，那你可真棒！”。如果只把人声转成纯文字，反讽语气、背景因果线索与事件先后会在文本瓶颈处彻底蒸发。承接[第 6 章](06_multistream-omni-architectures.md)搭好的统一全模态主干，本章依次回答四道命题：怎样把非人声环境音与文本拉齐到同一球面（§7.1）、通用音频大模型存在哪三大结构性感知盲区（§7.2）、如何借助同句反讽实听打破副语言字面劫持（§7.3），以及如何根治长思维链倒置扩展并用机理探针做免重训去幻觉（§7.4–§7.5）。凡涉及强化学习（RLVR / GRPO）均作黑箱接口归口[第 13 章 §13.2](13_audio-reinforcement-learning.md#sec-13-2)，全量 MMAU/MMAR 榜单、企业接口与许可细目见课程站 [`ecosystem.html#tab-sota`](../site/ecosystem.html#tab-sota) 与 [HB-06 §2.1](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-1)。

---

<a name="sec-7-1"></a>

## 7.1 广义声学感知与 CLAP 对比对齐

为什么不能直接拿第 4 章的 Whisper 编码器听懂万千环境音？语音识别编码器在训练期只盯人声共振峰与音素边界，往往把狗吠、雨声与乐器当成待滤除的“底噪”丢弃。开放世界听觉依赖四类粒度各异的基础任务：**音频标签分类（Audio Tagging）**判别片段里有什么声音（如 527 类 AudioSet）；**声音事件检测（SED）**要求输出精确起止时间戳；**声学场景分类（ASC）**判断整体场所；**音频文本检索与字幕（AAC）**在声波与自然语言间建桥（语料含 AudioCaps、Clotho、WavCaps）。

通用声学编码器沿着分块自注意力与自监督掩码两条主线奠基：**AST**（`2104.01778`）把声谱切成 $16\times 16$ 块送入 Transformer；**PaSST** 用 Patchout 随机丢弃频带与时间帧加速训练；**BEATs**（`2212.09058`）以迭代离散标签强化非人声语义；**EAT** 联合句级与帧级目标提升预训练效率。

为了打破封闭类别表的束缚，**对比语言音频预训练（CLAP）**家族（初代 `2206.04769`、**LAION-CLAP** `2211.06687` 与 460 万对规模的 **MS-CLAP** `2309.05767`）将音频与文本共同投影到单位超球面，把零样本分类统一为一次内积查询。

<a name="sec-7-1-1"></a>

### 7.1.1 批内对称 InfoNCE 损失、超球面梯度与零样本查询

把批内 $B$ 段音频嵌入 $\{\mathbf{a}_i\}$ 与 $B$ 条文本嵌入 $\{\mathbf{t}_j\}$ 想象成房间里 $B$ 张黑胶唱片与 $B$ 张说明卡。对称对比学习做三件事：① 单位化到半径为 1 的超球面只比方向夹角 $S_{ij}$；② 除以温度 $T_{\mathrm{temp}}$（CLAP 经典取 `0.07`，即约 **`14×`** 放大）拉开微弱余弦边距；③ 沿行（音找文）与沿列（文找音）双向做 Softmax 交叉熵再取平均，防止单向偷懒：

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

式中 $\hat{\mathbf{a}}_i,\hat{\mathbf{t}}_j$ 分别为第 $i$ 段音频与第 $j$ 条文本的单位化嵌入，$S_{ij}$ 为余弦相似度，$T_{\mathrm{temp}}$ 为温度系数，$P^{(a\to t)}_{ij}$ 与 $P^{(t\to a)}_{ij}$ 为双向匹配后验概率。**15 秒心算直觉**：取 $B=2$，正配对相似度 `0.8`、难负例 `0.6`（边距 `0.2`）。当 $T_{\mathrm{temp}} = 1.0$ 时放大边距仅 `0.2`，正配对概率只比抛硬币略高（`55%`）；把温度降到 `0.1`（放大 `10×`），边距变成 **`2.0`**，正配对概率立刻飙至 $e^2/(1+e^2) \approx \mathbf{88\%}$（CLAP 经典 `0.07` 下达 `95%`，`E07-01`）。退化检验：当音文完全正交（$S_{ij} \equiv 0$）时损失精确等于随机猜测上限 $\ln B$。

对式 `(7-1)` 求偏导并穿过 $L_2$ 归一化层，可得到两条关键工程铁律（`E07-02`）：① **梯度严格沿球面切线转动夹角**，不浪费在拉伸向量模长上（例如单位向量 $\hat{\mathbf{a}}=(1,0)^\top$ 收到梯度 $(3,4)^\top$，减去径向投影 $(3,0)^\top$ 后只剩纯切向 $(0,4)^\top$）；② 只要正配对高于均值，温度导数恒为正，梯度下降会把可学习温度不断压向 $0^+$，因此工程实现**必须截断温度下限**（如 $\ln(1/T_{\mathrm{temp}}) \le \ln 100$）以防梯度爆炸：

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

其中 $L_{mn} = S_{mn}/T_{\mathrm{temp}}$ 为缩放对数几率，$\delta_{mn}$ 为克罗内克指示符（$m=n$ 时为 `1`），$\mathbf{g}_{\hat{\mathbf{a}},i}$ 为单位向量接收的上游梯度，$\nabla_{\mathbf{a}_i}\mathcal{L}_{\mathrm{CLAP}}$ 为扣除径向投影后的纯球面切向梯度。

<details data-pdf-mode="open-compact">
<summary>推导证明：难负例 73 倍排斥聚焦与温度下界截断</summary>

同批两负例排斥权重比为 $\exp((S_{ij}-S_{ik})/T_{\mathrm{temp}})$：在 $T_{\mathrm{temp}}=0.07$ 下，难负例 `0.35` 相对易负例 `0.05` 承受 $e^{0.30/0.07} \approx 73\times$ 排斥力。而 $\frac{\partial\mathcal{L}_{\mathrm{CLAP}}}{\partial T_{\mathrm{temp}}} = \frac{1}{B T_{\mathrm{temp}}^2}\sum_{i=1}^{B}\bigl(S_{ii} - \frac{1}{2}\mathbb{E}_{P^{(a\to t)}_i}[S_{ij}] - \frac{1}{2}\mathbb{E}_{P^{(t\to a)}_i}[S_{ji}]\bigr) > 0$，证实不设下界时温度会持续滑向 $0^+$。

</details>

推理时，CLAP 将候选类别短语（如 `"a sound of a dog barking"`）编码为球面固定路标 $\hat{\mathbf{t}}_c$，零样本分类即为一次余弦 Softmax（`E07-03` 提示部署须查近义类如“警报/警笛”的最小余弦边距而非只看 Top-1）：

$$
P(c \mid \mathbf{a}) = \frac{\exp\!\left(\hat{\mathbf{a}}^\top \hat{\mathbf{t}}_c / T_{\mathrm{temp}}\right)}{\sum_{c'=1}^{C}\exp\!\left(\hat{\mathbf{a}}^\top \hat{\mathbf{t}}_{c'} / T_{\mathrm{temp}}\right)}
\tag{7-3}
$$

这里 $\hat{\mathbf{t}}_c$ 为第 $c$ 条候选类别描述的单位文本嵌入，$C$ 为开放类别总数，$P(c\mid\mathbf{a})$ 为单次内积给出的零样本分类概率。

![图35 CLAP 批内音文余弦相似度矩阵与训练中段/后期 InfoNCE 温度梯度调控](../figures/fig35_ch07_clap_infonce_matrix.png)

图 35 左栏红框标出决定分类边界的难负例（雨声/脚步、狗吠/警笛），右栏显示训练中段难负例推力在 $T_{\mathrm{temp}} \approx 0.12$ 达峰而收敛后期在 `0.07` 处趋平。

<a name="sec-7-1-2"></a>

### 7.1.2 片段标签与帧级事件检测的分辨率裂痕

片段级对比检索无法替代声音事件检测（SED），根源在于末端**全局时间池化**永久抹掉了时间坐标。

**15 秒纯整数心算**：一段 `40` 帧录音里只有 `8` 帧响起目标声，其余 `32` 帧为静音。若只判“整段有声”并广播回全段 `40` 帧，虽然 `8` 帧真声零漏报，但 `32` 帧静音全变误报——帧级精确率直跌 `8/40 = 20%`、帧级 `IoU` 仅 `0.20`、`F1` 仅 `16/48 = 0.33`（`E07-04` 在 6 段录音上片段 `AP = 1.00`，帧级 `IoU` 却暴跌至 `0.19`）。双塔对比还会诱发**词袋坍缩**，分不清“先狗吠后响铃”与“先响铃后狗吠”。

站在 CLAP 的全局池化天花板往前看，整个音频理解与副语言感知领域分化出四条互补的系统拓扑——先看全景框图建立整机直觉，再在 §7.2–§7.3 逐项拆解每条路线的盲区与副语言实听：

![图 7-ARCH-1：音频理解与副语言感知四路线架构对照（CLAP / SALMONN-Qwen2-Audio / Audio Flamingo 3 / Emotion2Vec-MiDashengLM）](../figures/svg/svg_arch_ch07_lalm_clap_af3_emotion2vec.svg)

顺着图 7-ARCH-1 从左到右做 1-2-1 紧凑解剖：① **CLAP 双塔对比**用层次化音频变换器（HTSAT）与 RoBERTa 文本塔各自编码后投影至 $L_2$ 单位超球面，靠式 `(7-1)` 对称 InfoNCE 实现毫秒级零样本检索，但全局池化决定了它只适合片段级对齐；② **SALMONN & Qwen2-Audio**把 Whisper（人声）与 BEATs（环境音）帧级拼接，经窗口 Q-Former 或保序投影器接入大语言模型（LLM）词嵌入空间（Qwen2-Audio 进一步去掉手工任务标签），借助 LoRA 激活微调兼顾自然对话与开放字幕；③ **Audio Flamingo 3 / AF-Next**以统一单塔 AF-Whisper（保 $\ge 12.5\ \mathrm{Hz}$）叠加长上下文滑窗将连续窗推至 **30 分钟**，并拆出 Caption / Think / Instruct 三专长变体破解长录音定位与计数盲区；④ **Emotion2Vec & MiDashengLM**分别代表“帧级+句级双粒在线师生蒸馏”（同步捕捉笑声叹气瞬态与全局情绪，配合 SECap 切断文字捷径）与“5 Hz 高效开源编码”（`Apache-2.0` 商用洁净，配方见 [HB-02 §4.4](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-4-4)）。

---

<a name="sec-7-2"></a>

## 7.2 大型音频语言模型、音乐理解与三大感知盲区

CLAP 把整段录音压成单点向量，难以支撑开放问答。**大型音频语言模型（LALMs）**将听觉编码器、保序降采样投影器与指令语言主干串联，使音频帧直接进入自回归推理流。

![图110 大型音频语言模型执行音频字幕与音频问答的典型架构流与感知瓶颈](../figures/fig110_concept_lalm_caption_aqa.png)

图 110 展示了一条 10 秒录音怎样经统一单塔编码器（`50 Hz` 500 帧）与保序 4 帧拼接投影器（压至 `12.5 Hz` 125 帧）保留先后位置并汇入指令主干。

<a name="sec-7-2-1"></a>

### 7.2.1 架构演进四步与评测口径三底线

2023～2026 年的通用音频理解主干沿着**“听不全、听不顺、听不长、忘文本”**四道瓶颈依次破局：

- **双塔互补与激活微调（SALMONN，`2310.13289`）**：帧级拼接 Whisper（人声）与 BEATs（环境音）经窗口 Q-Former 入主干，以少量跨模态激活微调解除多任务过拟合。
- **自然指令与低幻觉字幕（Qwen2-Audio / Qwen3-Omni-Captioner，`2407.10759` / `2509.17765`）**：取消手工任务标签；开源 Apache-2.0 的 `Qwen3-Omni-30B-A3B-Captioner` 成为第 11～12 章音频字幕核心教师。
- **超长窗时间锚定（Audio Flamingo 3 / AF-Next，`2507.08128` / `2604.10905`）**：统一单塔 AF-Whisper（`AF3` 约 `8.2B`），`AF-Next` 将连续窗扩至 **30 分钟**并拆出 Captioner / Think / Instruct 三变体（留意 NVIDIA OneWay 非商权重 `L12`）。
- **防遗忘与高效 5 Hz 开源路线（DeSTA2.5-Audio / MiDashengLM-7B / Fun-Audio-Chat）**：`DeSTA2.5-Audio`（`2507.02768`）以基座自生成数据守住文本能力；`MiDashengLM-7B`（`2508.03983`，Apache-2.0）压至 `5 Hz` 使吞吐达对照 `3.2×`；`Fun-Audio-Chat`（`2512.20156`，Apache-2.0）以 `5 Hz` 双分辨率兼顾理解与对话。

<a name="sec-7-2-2"></a>

### 7.2.2 MMAU / MMAR 评测方法论底线与前沿图导读

跨章常用的三项理解榜中，**MMAU** 测语音/环境音/音乐三域基础理解，**MMAU-Pro** 剔除纯靠文字猜题的捷径样本，**MMAR** 测千题多跳深度声学推理。读取任意榜单必须守住三条硬底线：① **严格对齐划分版本**（原 `test-mini` 与修复版 `v05.15.25` 不可混排）；② **不可拿单子集冒充总分**（例如只报 Sound 单子集而非三域总分）；③ **严格拆开同家族变体**（Captioner、Instruct 与 Think 各有独立定位，不可混列）。完整 MMAU / MMAU-Pro / MMAR / Daily-Omni 榜单、企业接口参数（含 Nova 2 Omni、Gemini 3.7 Flash 等）及勘误明细已统一迁至课程站 [`ecosystem.html#tab-sota`](../site/ecosystem.html#tab-sota) 与 [HB-06 §2.1](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-1) 集中维护。

![图36 2025～2026 主流音频语言模型在 MMAU 与 MMAR 上的能力对比及 Step-Audio-R1 五项推理跃升](../figures/fig36_ch07_mmau_mmar_leaderboard.png)

图 36 揭示了两条跨代规律：左栏显示多数通用模型在多跳推理 `MMAR`（赭黄斜线柱）上显著低于单跳理解 `MMAU`（蓝柱）；右栏则标明引入声学锚定蒸馏 `MGRD`（详拆见 §7.4）后，`Step-Audio-R1` 在 `Big-Bench Audio` 一举跃升 `+39.6 pp`（`59.1% → 98.7%`）。

<a name="sec-7-2-3"></a>

### 7.2.3 三大结构性感知盲区：时序盲、计数塌陷与复调幻觉

即便基础理解总分过 75%，模型仍须过时间顺序（`TEMPO` `2608.29999`、`TAG-Bench` `2609.01542`）、高频脉冲计数与复调叠加三道硬考。

第一重盲区是**全局平均池化时序盲**：把“先警报后风铃”与“先风铃后警报”按时间求平均，如同把两盘先后颠倒的菜倒进搅拌机打泥——加法交换律令两段顺序相反的帧序列产出**完全相同的均值向量**：

$$
\bar{\mathbf{x}}_{A\to B} = \frac{1}{T}\sum_{\ell=1}^{T}\mathbf{x}_{A\to B}[\ell]
= \frac{1}{T}\sum_{\ell=1}^{T}\mathbf{x}_{B\to A}[\ell] = \bar{\mathbf{x}}_{B\to A}
\tag{7-4}
$$

式中 $\mathbf{x}_{A\to B}[\ell]$ 与 $\mathbf{x}_{B\to A}[\ell]$ 分别为两段倒序音频在第 $\ell$ 帧的声学特征，$T$ 为帧总数，$\bar{\mathbf{x}}$ 为时间平均池化向量。**15 秒纯整数心算**：设 2 帧声谱——段 1 先响 `(2, 0)` 后响 `(0, 2)`，段 2 先响 `(0, 2)` 后响 `(2, 0)`。全局平均后两者全是 **`(1, 1)`**（余弦 `1.0` 完全盲序）；改做保序展平为 `(2,0,0,2)` 与 `(0,2,2,0)` 后点积立刻变 **`0`**（完全正交可分）。在真实人声 `ch07_temporal_order_ab_vs_ba.wav` 上复现同样结论：池化余弦仍为 `1.00`，保序展平才拉开到 `0.28`（`E07-05`）。

第二重盲区是**高频脉冲计数塌陷**。数清连续 5 次间隔 `110 ms` 的敲击，每轮“1 峰 + 1 谷”至少需要 `2` 帧才能切开波谷，最低帧率须满足 $f_r \ge 2/\Delta t \approx 18.2\ \mathrm{Hz}$；一旦降到 `12.5 Hz` 或 `3 Hz`，波谷被彻底填平，5 次敲击仅检出 `2` 次乃至 `1` 次（`E07-06`）。

第三重盲区源于物理差异：**图像靠“遮挡”叠加，声波靠“线性相加”叠加**。麦克风振膜在同一时刻只记录总气压 $x(t) = \sum_m s_m(t)$，多声源在频谱里彼此穿透混杂，宽带雨声极易掩蔽风铃或诱发模型凭常识脑补雷声。

![图161 高频脉冲多帧率时间池化合并曲线与多事件复调场景二维计数准确率塌陷热图](../figures/fig161_ch07_event_counting_polyphonic_blindspot.png)

图 161 左栏直观展示了低帧率池化填平波谷的过程，右栏热图则显示当复调声源数 $K$ 从 1 增至 4 时，计数准确率出现断崖塌陷。

> **盲听对照（共享增益 `0.55`，试听前请调低音量）**：三段 `2.4 s` 真实混音轨集中演示多源线性叠加与倒序时序盲区——请重点在第三段 `1.20 s` 中点对比“前半男→女”与“后半女→男”，人耳一听即分，式 `(7-4)` 池化余弦却恒为 `1.00`：

| 试听音频（16 kHz，共享增益 `0.55`） | RMS / Peak（dBFS） | 真实母源与聚焦听点 | 对应机制结论 |
|---|---|---|---|
| [ch07_scene_alarm_plus_voice.wav](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav) | $-13.14$ / $-1.56$ | 真实警笛扫频叠加英语男声 | 声波线性叠加，片段标签丢时间戳 |
| [ch07_scene_rain_plus_chime.wav](../codes/chapters/ch07/audio/ch07_scene_rain_plus_chime.wav) | $-19.64$ / $-6.30$ | 真实雨声底噪叠加巴赫钢琴声 | 宽带底噪掩蔽柔和乐音、诱发脑补 |
| [ch07_temporal_order_ab_vs_ba.wav](../codes/chapters/ch07/audio/ch07_temporal_order_ab_vs_ba.wav) | $-18.28$ / $-4.20$ | 前半男→女；后半女→男 | 顺序全反但式 `(7-4)` 池化余弦为 `1.00` |

<a name="sec-7-2-4"></a>

### 7.2.4 音乐理解专向延伸：原始音频 vs. 符号乐谱的感知断层

音乐理解涉及和弦转位与复调对位，常配专用音乐自监督前端（如 CQT 对数音高蒸馏的 **MERT** `2306.00107`、梅尔残差量化的 **MuQ** `2501.01108`）。对比符号乐理模型 **ChatMusician**（`2402.16153`，ABC 记谱法）与原始音频旗舰 **Music-Flamingo**（`2511.10289`），能看清两者的结构互补：符号模型在音高半音与拍位上零误差，却完全看不见唱腔气声与混响质感；原始音频模型擅长听辨音色情绪与母带风格，但 `12.5 Hz`（`80 ms`/帧）网格遇到 `160 BPM` 三十二分音符（约 `47 ms`）必然发生帧碰撞（手算 `E08-09` 详见[第 8 章 §8.2](08_music-sfx-av-generation.md)）。

---

<a name="sec-7-3"></a>

## 7.3 语音情感理解与副语言感知（Emotion2Vec、SECap 与反讽实听）

独立于文字字面之外的情绪、反讽、笑声叹气与韵律动力学统称为**副语言（Paralinguistics）**。

<a name="sec-7-3-1"></a>

### 7.3.1 情感标注体系、核心声学物理量与评测口径

情感标注并行使用**离散类别**（如 IEMOCAP 中性/高兴/愤怒/悲伤）与**三维连续空间（效价 Valence / 唤醒度 Arousal / 支配度 Dominance）**——愤怒（高支配、声门紧绷）与恐惧（低支配、气息发颤）在二维平面重叠，须靠支配度拆开。

呼吸气流与声带张力直接刻录在两项最直观的物理量里：**相对基频微扰（Jitter）**用相邻有声帧音高跳动均值除以说话人平均基频 $\bar{f}_0$，消去男女声天生音域差后专测声带是否发颤；**频谱质心**把每个频点 $f_k$ 当作频率尺刻度、功率 $\lvert X[k,\ell]\rvert^2$ 当作砝码，计算能量重心（高频越重支点越右移，音色越尖亮）：

$$
\mathrm{Jitter}_{\mathrm{rel}} = \frac{1}{|\mathcal{V}_{\mathrm{pair}}|\,\bar{f}_0}\sum_{\ell \in \mathcal{V}_{\mathrm{pair}}} \left|f_0[\ell+1] - f_0[\ell]\right|, \qquad
f_{\mathrm{cent}}[\ell] = \frac{\sum_{k=0}^{N_{\mathrm{fft}}/2} f_k\, |X[k, \ell]|^2}{\sum_{k=0}^{N_{\mathrm{fft}}/2} |X[k, \ell]|^2 + \epsilon}
\tag{7-5}
$$

其中 $\mathcal{V}_{\mathrm{pair}}$ 为连续有声帧索引集合、$\bar{f}_0$ 为说话人平均基频，$f_k$ 与 $|X[k,\ell]|^2$ 分别为第 $k$ 频点的物理频率与第 $\ell$ 帧功率谱（$\epsilon$ 为防除零小常数）。**15 秒纯整数心算**：① 连续 3 帧基频 `[100, 106, 100] Hz`（均频约 `102 Hz`），相邻跳动均为 `6 Hz`，微扰约 `6 / 102 ≈ 6%`；② `500 Hz` 与 `1500 Hz` 两砝码功率比 `3:1` 时重心落在 `(1500 + 1500) / 4 = 750 Hz`，翻为 `1:3` 时右移至 **`1250 Hz`**。下表三段 `2.4 s` 真实英语人声对照（共享增益 `0.55`，`E07-07`）直示高唤醒快语速、低唤醒慢语速与犹豫高停顿（`57%` 静音 + `0.061` 微颤）的物理指纹：

| 试听音轨（16 kHz，共享增益 `0.55`） | RMS / Peak（dBFS） | $\bar{f}_0$ / 谱质心（Hz） | 语速 / 停顿比 / 微扰 | 副语言特征 |
|---|---|---|---|---|
| [ch07_ser_excited_fast.wav](../codes/chapters/ch07/audio/ch07_ser_excited_fast.wav) | $-17.93$ / $-3.26$ | $197$ / $685$ | `5.8 Hz` / `11%` / — | 高唤醒快语速、极短换气隙 |
| [ch07_ser_calm_slow.wav](../codes/chapters/ch07/audio/ch07_ser_calm_slow.wav) | $-21.79$ / $-5.92$ | $94$ / $665$ | `2.9 Hz` / `34%` / — | 低唤醒慢语速、呼吸隙清晰 |
| [ch07_ser_hesitant_pause.wav](../codes/chapters/ch07/audio/ch07_ser_hesitant_pause.wav) | $-24.85$ / $-5.92$ | $98$ / — | 断续 / **`57%`** / **`0.061`** | 犹豫停顿超半数伴基频微颤 |

> **最小操作指标盒（SER 防错）**：中性类常占半数以上，只报微平均 **WA** 易虚高，必须同报各类召回率等权宏平均 **UA** 与 Macro-F1；连续维度必用 **CCC** $\frac{2\rho\sigma_y\sigma_{\hat{y}}}{\sigma_y^2+\sigma_{\hat{y}}^2+(\mu_y-\mu_{\hat{y}})^2}$（分母含均值差平方，全体偏移立刻扣分）。

<a name="sec-7-3-2"></a>

### 7.3.2 代表系统演进：从自监督情感底座到视听联合归因

纯音频情感底座由在线师生蒸馏的 **emotion2vec / emotion2vec+**（`2312.15185`）与最小化词义互信息上界的 **SECap**（`2312.10381`）奠基。前者用逐帧加整句双目标捕捉笑声与叹气，后者专门切断文字捷径、只输出韵律情绪描述。

视听联合侧则由 **Emotion-LLaMA v1/v2**（`2406.11161`、`2601.16449`）与 **Omni-Emotion**（`2501.09502`）进一步融合声学表征与面部微表情编码，把情绪识别推进到跨模态归因。

<a name="sec-7-3-3"></a>

### 7.3.3 两大工程陷阱：跨语料域漂移与 Audio Pack v2 同句反讽字面盲点

**陷阱一：跨语料域漂移**。演播室（IEMOCAP）与自然播客（MSP-Podcast）音高基准迥异：愤怒男声 `140 Hz` 仍低于平静女声 `200 Hz`，裸迁移常致 UA 暴跌 15～30 个百分点。仅按说话人做 z-normalization（$z=(x-\mu)/\sigma$），就能把愤怒男声归一到 `+2σ`、平静女声拉回 `0σ`，`E07-08` 中免重训即可把裸迁移 `UA 0.70` 恢复至 **`0.88`**。

**陷阱二：同句反讽的文本捷径劫持**。请先亲耳试听下方 Audio Pack v2 严格同人同句反讽对照——**两段音频的文字一字不差，都是“行啊，那你可真棒！”**，但声学副语言把真实意图翻转了 180 度：

> **Audio Pack v2 同句反讽对照试听（同一说话人、完全相同文字、严格共享 `export_gain = 1.007`）**：两段 `16 kHz` WAV 来自 `omni_audio_pack_v2`（`controlled_tts_demo` 离线受控合成教学对照，按真实来源如实标注）。请先播真诚版、再播反讽版，紧盯三处声学反差——**时长拉长 `2.58×`**（`1.22 s → 3.14 s`）、**中位基频骤降 `164 Hz`**（`303 Hz → 139 Hz`）、**音高动态收窄超 `5×`**（IQR `158 Hz → 30 Hz`，伴前导轻叹与 `360 ms` 冷漠停顿）：

| 试听音轨（16 kHz，同句：“行啊，那你可真棒！”） | 时长 | 中位 $f_0$ / $f_0$ IQR | RMS（dBFS） | 听辨焦点（字面完全相同） |
|---|---:|---:|---:|---|
| [sarcasm_zh_sincere.wav](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav) | `1.22 s` | **`303 Hz` / `158 Hz`** | `-18.0` | 短促明快、音调高扬活泼——**真诚夸赞** |
| [sarcasm_zh_ironic.wav](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav) | **`3.14 s`** | **`139 Hz` / `30 Hz`** | `-18.0` | 前导轻叹 + `360 ms` 拖长低平降调——**冷漠反讽** |

如果模型过度迷信转写文字，就会在反讽句上全军覆没。记综合打分为声学与文本的凸组合 $\mathbf{z}(\alpha)=(1-\alpha)\mathbf{z}_{\mathrm{aud}}+\alpha\mathbf{z}_{\mathrm{txt}}$，设声学真实类与文本误导类各自领先边距为 $\Delta_a, \Delta_t > 0$。令两类融合得分打平 $(1-\alpha)\Delta_a = \alpha\Delta_t$ 即可解出**文本捷径翻转临界点 $\alpha^*$**；右侧同时给出 SECap 去词义信息瓶颈目标——压低情绪条件熵 $H(Y\mid\mathbf{z}_{\mathrm{emo}})$，并惩罚与词义 $\mathbf{w}$ 的互信息 $I(\mathbf{z}_{\mathrm{emo}}; \mathbf{w})$ 逼模型只靠语调断案：

$$
\alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t}, \qquad
\min_{\phi}\; H(Y \mid \mathbf{z}_{\mathrm{emo}}) + \lambda_{\mathrm{mi}}\, I(\mathbf{z}_{\mathrm{emo}};\, \mathbf{w})
\tag{7-6}
$$

式中 $\alpha^*$ 为声文融合的文本捷径翻转临界权重，$\Delta_a,\Delta_t$ 分别为声学与文本的领先边距，$H(Y\mid\mathbf{z}_{\mathrm{emo}})$ 为情绪条件熵，$I(\mathbf{z}_{\mathrm{emo}};\mathbf{w})$ 为情感表征与词义的互信息（$\lambda_{\mathrm{mi}}$ 为去词义惩罚系数）。**15 秒纯整数心算**：设反讽音频声学领先边距 $\Delta_a = 4$（愤怒比高兴高 4 分），褒义字面“行啊，那你可真棒！”文本领先边距 $\Delta_t = 6$（高兴比愤怒高 6 分）。套入式 `(7-6)` 立刻算出临界翻转点 $\alpha^* = 4 / (4 + 6) = \mathbf{0.40}$，五档权重扫描清晰暴露字面劫持如何发生（`E07-09` 实测 $\Delta_a=3.2, \Delta_t=4.0 \Rightarrow \alpha^* = 4/9 \approx 0.44$）：

| 文本权重 $\alpha$ | 声学贡献 $(1-\alpha)\Delta_a$ | 文本误导 $-\alpha\Delta_t$ | 净余量（愤怒 − 高兴） | 模型最终判定 |
|---:|---:|---:|---:|---|
| `0.00`（纯听声音） | `+4.0` | `0.0` | **`+4.0`** | 准确听出冷漠反讽 |
| `0.25`（声学主导） | `+3.0` | `-1.5` | `+1.5` | 仍正确判为反讽 |
| **`0.40`（临界翻转）** | `+2.4` | `-2.4` | **`0.0`** | 声文完全打平的翻盘线 |
| `0.50`（平权融合） | `+2.0` | `-3.0` | **`-1.0`** | **字面劫持，误判真诚夸赞** |
| `0.75`（文本主导） | `+1.0` | `-4.5` | **`-3.5`** | 高置信度彻底误判 |

这一简单临界点揭示了工业情感与对话系统的第一道暗礁：哪怕前端编码器已经清晰捕获了 `sarcasm_zh_ironic.wav` 里长达 `360 ms` 的冷漠停顿与 `164 Hz` 的中位基频骤降，只要后端语言主干的文本权重越过 `0.40`，声学证据就会在融合层被字面褒义一票否决。接下来 §7.4 将看到，当模型打开长思维链 `<think>` 时，这道劫持会以更隐蔽的“注意力自我稀释”卷土重来。

![图37 仅看转写文本的情感中性坍塌、联合声学韵律后的混淆矩阵恢复与效价—唤醒度连续情感空间（机理仿真）](../figures/fig37_ch07_ser_prosody_confusion.png)

图 37 印证了上述听觉实验：剥离声学只看文字时，约四成喜、怒、悲全塌进“中性黑洞”；补回基频、能量与语速后四类召回率跃至 `84%～87%`。

---

<a name="sec-7-4"></a>

## 7.4 声学推理、长思维链倒置扩展与测试时计算

纯文本推理建立在离散无歧义符号串上，声学推理却须将逻辑钉在连续、重叠且含噪的物理声场上。

> **强化学习黑盒接口微桥（详推归口[第 13 章](13_audio-reinforcement-learning.md)）**：① **RLVR** 按标准答案或时间戳 IoU 给 `1/0` 硬分；② **GRPO** 同音采多条链、仅强化高于组均值者（§13.2.1）；③ **MGRD**（声学锚定拒绝采样蒸馏）在自蒸馏前执行双门控安检，即便答对选项只要中间推理违背原声即予剔除（§13.3.2）。

<a name="sec-7-4-1"></a>

### 7.4.1 从 Audio-CoT 到“倒置扩展”反常：亲眼看反讽句如何越想越错

第一波声学推理探索（`Audio-CoT`、`Audio-Reasoner`、`R1-AQA` `2503.11197`、`Omni-R1`）揭示了一个纯文本罕见的反常：**放任音频大模型写下更长的 `<think>` 思维链，准确率往往不升反降**。**Step-Audio-R1**（`2511.15848`）称之为**倒置扩展（Inverted Scaling）**，病灶在于**文本替代思考（TSR，Textual Surrogate Reasoning）**，对应解方为**声学锚定思考（ATT，Acoustic-Driven Thinking）**。

紧接你刚在 §7.3.3 试听过的 [`sarcasm_zh_ironic.wav`](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav)（“行啊，那你可真棒！”——`3.14 s` 前导轻叹 + `139 Hz` 低平降调 + `360 ms` 冷漠停顿），并排对比两条 `<think>` 轨迹，亲眼看清长链怎样把声音真相一步步洗掉：

```text
输入音频：sarcasm_zh_ironic.wav（3.14 s，f0中位 139 Hz，IQR 30 Hz，前导轻叹 + 360 ms 停顿）
============================================================================================
【左：TSR 跑偏 <think>（越想越偏）】          | 【右：ATT 声学锚定 <think>（死盯原声）】
1. 转写台词：“行啊，那你可真棒！”             | 1. [0.0-3.1s] 听清台词：“行啊，那你可真棒！”
2. “行啊”表示认可，“真棒”是强烈褒义词。        | 2. [0.0-0.5s] 检出前导轻叹气声，语速极慢（3.14 s，
3. 句末带感叹号，中文语境下多用于热情赞扬。    |    比正常真诚赞扬拉长 2.58 倍）。
4. (第 150 步：音频注意力已跌破 13%！)         | 3. [0.6-3.1s] 基频压低至 139 Hz 且曲线死平（IQR
5. 顺着自己刚写的“认可/褒义/热情”继续自我强化… |    仅 30 Hz），句中夹带 360 ms 冷漠停顿。
6. (第 500 步：音频注意力仅剩 1%！)            | 4. (全程保持单步音频注意力 >= 45% 锚定原声)
7. 结论：说话人真诚表扬、情绪开心。  [× 误判]  | 5. 声学与字面严重冲突 -> 判定为反讽！ [✓ 正确]
```

<a name="sec-7-4-2"></a>

### 7.4.2 长思维链音频注意力稀释主方程与倒置拐点

把原始音频前缀想成桌上 $T_a$ 张声谱证据卡；模型每写 1 个 `<think>` 文本 token，就在桌上新叠一张与语言主干高度亲和的文字笔记卡，且笔记越堆越会产生同源**自回声（$\lambda_{\mathrm{echo}} s$）**。第 $s$ 步中，$T_a$ 个音频键（基准打分 `0`）与 $s$ 个文本键（跨模态亲和优势 $\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s$）竞争 Softmax 总和，单步音频注意力 $A_{\mathrm{aud}}(s)$ 与全链均值 $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$ 严格写为（全章统一标定 $T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$，`E07-10`）：

$$
A_{\mathrm{aud}}(s) = \frac{T_a}{T_a + s\,\exp\!\left(\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s\right)}, \qquad
\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{1}{L_{\mathrm{cot}}}\sum_{s=1}^{L_{\mathrm{cot}}} A_{\mathrm{aud}}(s)
\tag{7-7}
$$

式中 $T_a$ 为音频前缀键数量，$s$ 为当前解码步数，$\Delta_{\mathrm{mod}}$ 为文本跨模态亲和优势，$\lambda_{\mathrm{echo}}$ 为自回声增长率，$A_{\mathrm{aud}}(s)$ 与 $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$ 分别为单步与全链音频注意力占比。**15 秒整数心算与稀释步进表**：按 $e^{1.6} \approx 5$ 估算（$T_a = 200$）：刚开口第 `1` 步，文本竞争项仅 `1 × 5 = 5`，音频稳占 `200 / 205 ≈ 98%`；写到第 `60` 步，竞争项涨到约 `378`，音频跌至 `35%`；拖到第 `500` 步，自回声把指数推到 $e^{3.6} \approx 37$，竞争项暴涨至 `18,300`，音频注意力惨剩 **`1.1%`**。反事实对照显示，关闭自回声（$\lambda_{\mathrm{echo}}=0$）时第 `500` 步尚留 `7.5%`，可见断崖式坍缩源于自回声叠加（`E07-10`）：

| 解码步 $s$ | 指数倍率 $e^{1.6+0.004s}$ | 文本竞争项 $s\,e^{1.6+0.004s}$ | 单步音频占比 $A_{\mathrm{aud}}(s)$ | 全链均值 $\bar{A}_{\mathrm{aud}}(s)$ |
|---:|---:|---:|---:|---:|
| `1` | `5.0` | `5` | **`97.6%`** | `97.6%` |
| `20` | `5.4` | `107` | `65.1%` | `79.6%` |
| `60` | `6.3` | `378` | `34.6%` | `57.9%` |
| `150` | `9.0` | `1,354` | `12.9%` | `35.9%` |
| **`500`** | **`36.6`** | **`18,299`** | **`1.1%`** | **`13.8%`** |

![图 7-SVG 长思维链音频注意力稀释与平均池化时序盲区](../figures/svg/svg_ch07_attn_dilution.svg)

图 7-SVG 左面板把式 `(7-7)` 的指数坍缩（红线）、无自回声缓降（橙虚线）与 ATT 保底线（绿线 $\ge 45\%$）同图对照；右面板则用“先笑后骂 vs 先骂后笑”呼应式 `(7-4)` 的平均池化归零盲区。

将声学锚定度 $g(L_{\mathrm{cot}})$ 与边际递减的逻辑增益 $p_{\mathrm{ideal}}(L_{\mathrm{cot}}) = p_0 + \Delta p_{\mathrm{reason}}(1 - e^{-L_{\mathrm{cot}}/L_0})$（脱离原声则退化至纯文本猜测 $p_{\mathrm{surr}} < p_0$）组合，由此得到期望准确率公式（标定 $p_0=0.58,\ \Delta p_{\mathrm{reason}}=0.34,\ L_0=45,\ p_{\mathrm{surr}}=0.42$，`E07-11`）：

$$
\mathrm{Acc}(L_{\mathrm{cot}}) = g(L_{\mathrm{cot}})\, p_{\mathrm{ideal}}(L_{\mathrm{cot}}) + \left(1 - g(L_{\mathrm{cot}})\right) p_{\mathrm{surr}}
\tag{7-8}
$$

其中 $g(L_{\mathrm{cot}})$ 为链长 $L_{\mathrm{cot}}$ 下的声学锚定度，$p_{\mathrm{ideal}}(L_{\mathrm{cot}})$ 为充分听清声音时的逻辑推理上限，$p_{\mathrm{surr}}$ 为脱离原声后的纯文本猜测基线。下表对照朴素 TSR 与 MGRD 锚定在关键链长下的准确走势：朴素长链在精确拐点 **`L* = 44`** 触顶 **`66.2%`** 后被注意力稀释反噬，写到 `L = 400` 跌回 **`50.4%`**；而施加全链锚定下限 $g_{\mathrm{MGRD}} \ge 0.78$（对应单步 ATT 保底 $\ge 45\%$）后，`L = 400` 稳步攀至 **`81.0%`**，净胜 **`+30.6 pp`**。

| 链长 $L_{\mathrm{cot}}$ | 全链音频均值 $\bar{A}_{\mathrm{aud}}$ | 充分听清上限 $p_{\mathrm{ideal}}$ | 朴素 TSR 准确率 | MGRD 锚定准确率（下限 `0.78`） |
|---:|---:|---:|---:|---:|
| `0` | `100.0%` | `58.0%` | `58.0%` | `58.0%` |
| `20` | `79.6%` | `70.2%` | `64.5%` | `64.5%` |
| **`44`（精确拐点 $L^*$）** | `65.0%` | `79.2%` | **`66.2%`** | `71.0%` |
| **`400`（长思维链）** | `16.9%` | `92.0%` | **`50.4%`（-15.7 pp）** | **`81.0%`（+30.6 pp）** |

<details data-pdf-mode="open-compact">
<summary>推导证明：倒置拐点一阶驻点条件与两区极限行为</summary>

令 $\frac{\mathrm{d}\mathrm{Acc}}{\mathrm{d}L} = g(L)p'_{\mathrm{ideal}}(L) + g'(L)(p_{\mathrm{ideal}}(L) - p_{\mathrm{surr}}) = 0$。短链区首项正逻辑增益主导；越过解析峰 $L^*=44$（`E07-11` 粗网格采样点在 `40`，图 38a 独立仿真峰在 `48–50`）后负稀释项主导，滑向纯文本先验 $0.42$；施加 $g_{\mathrm{floor}}=0.78$ 锁定长链区 $g'(L)=0$，准确率单调逼近 $0.78 \times 0.92 + 0.22 \times 0.42 = 0.81$。

</details>

![图38 音频思维链倒置扩展拐点对比声学锚定扩展及长链音频注意力稀释机理仿真](../figures/fig38_ch07_audio_cot_inverted_scaling.png)

图 38 左栏展现无锚定倒置拐点与 MGRD 单调正扩展，右栏标出单步音频注意力 $A_{\mathrm{aud}}(s)$ 在第 `179` 步跌破 `10%` 警戒线。

<a name="sec-7-4-3"></a>

### 7.4.3 破解倒置扩展的四条代表路线

为防止长 `<think>` 链脱离原声，研究界收敛出四条互补路线：

| 破局路线与代表系统 | 核心锚定机理 | 关键实测锚点与工程边界 |
|---|---|---|
| **模态锚定拒绝采样蒸馏**<br>**Step-Audio-R1 / R1.5**（`2511.15848` / `2604.25719`） | MGRD 双门控剔除“答对但脱离原声”的捷径（`E07-12` 剔除 5/12 条后锚定均值由 `0.60` 升至 **`0.82`**） | R1（32B 开源）5 项 S2T 均分由 `68.3%` 跃至 **`83.6%`**；R1.5 改用细则生成式裁判摆脱机械答题腔 |
| **两阶段自我涌现与反思**<br>**Audio-DeepThinker** / **Audio-Cogito**（`2604.18187` / `2604.12527`） | 免人工长链 SFT 冷启动，两阶段激励推理涌现与反思声学校验 | DeepThinker（Interspeech 2026 优胜）达 MMAU `78.5%`、MMAR `74.0%`；路由变化集中于高层 MoE |
| **波形级动态评分细则**<br>**AudioRubrics-7B**（`2608.02831`） | 直接依据原始波形构造逐样本细则并在组内动态加权 | 7B 小规模即取得 MMAU `78.0%`、MMAR `65.8%` |
| **零标注自监督硬奖励**<br>**Audio-R1**（`2610.34609`） | 将声音辨别、掩码声学修复与片段重排转化为零人工标注硬奖励 | MMAR 达 `70.3%` 并零样本泛化至开放问答 |

![图111 反讽声学实例下的文本替代思考病灶与 Step-Audio-R1 MGRD 三步迭代蒸馏流程](../figures/fig111_concept_inverted_scaling_mgrd.png)

图 111 把“反讽句 TSR 误判（音频注意力 `65% → 13% → 2%`）”与“MGRD 三步迭代蒸馏（冷启动 → 双门控锚定筛选 → 迭代 SFT+GRPO）”直观串成闭环。把前端声学证据、反例长链失明、Step-Audio-R1/R1.5 锚定推理、`replay_segment` 回听与 §7.5 的 AudioSAE/SARSteer 推理期手术连成一张整机闭环图，就能一眼看清防失明系统的上下两条轨道：

![图 7-ARCH-2：声学推理防失明与可解释干预闭环（Audio-Reasoner / Step-Audio-R1 / AudioSAE-SARSteer）](../figures/svg/svg_arch_ch07_audio_reasoning_r1_audiosae.svg)

对照图 7-ARCH-2 的下轨防失明闭环，拿仓内两段实存音频——反讽对白 [`sarcasm_zh_ironic.wav`](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav) 与复合场景 [`ch07_scene_alarm_plus_voice.wav`](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav)——做一张 **3 步 Audio-CoT 完整输入 → 思考 → 答案走查卡**，亲眼核对系统如何一步步锁死声学证据（Step-Audio-R1 开源复现配方见 [HB-02 §4.6](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-4-6)）：

| 推理步骤 | 实例 A：[`sarcasm_zh_ironic.wav`](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav)（反讽判定） | 实例 B：[`ch07_scene_alarm_plus_voice.wav`](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav)（声景事件定位） | 对应防失明模块与红线 |
|---|---|---|---|
| **输入帧流** | `16 kHz → 25 Hz` 声学帧（`3.14 s`）+ 保留原波形；问“说话人是否在真诚夸赞？” | `16 kHz → 25 Hz` 声学帧（`2.40 s`，警笛叠加男声）+ 保留原波形；问“警笛与人声谁先起音、是否重叠？” | 禁止末端全局平均池化（防式 `7-4` 盲序） |
| **Step 1 · 粗扫锚定** | 提取词面“行啊，那你可真棒！”并同步写下声学标尺：`3.14 s` 慢语速、`[0.0–0.5 s]` 前导轻叹 | 粗扫检出宽带扫频警笛与英语男声同时活跃，标记疑似重叠区间 `[0.2–2.2 s]` | ATT 强制把单步音频注意力稳在 `>=45%` |
| **Step 2 · 局部重听与反事实核验** | 调用 `replay_segment(0.6, 3.1, fps=100)` 核验中位 $f_0 = 139\ \mathrm{Hz}$、IQR `30 Hz` 与 `360 ms` 冷漠停顿；MGRD 反事实遮音后确认若遮掉声学线索则翻回褒义 | 调用 `replay_segment(0.0, 1.0, fps=100)` 细查起音时序与频谱分离度，避免 `12.5 Hz` 低帧率把快速扫频与人声起音混糊 | 破除传统 `Audio-Reasoner` 在 $L^*=44$ 后的 TSR 失明与开放幻觉 |
| **Step 3 · 干预与最终答案** | 过 AudioSAE（$\gamma \in [1.15, 1.25]$）抑非人声幻觉；结论：**声学与字面严重冲突，判定为冷漠反讽**（L=400 锚定准率 `81.0%`） | 过 AudioSAE 抑制背景脑补；结论：**警笛扫频与男声在线性混音中持续重叠，给出精确起止时间戳** | $\gamma$ 不越 `1.8`、SARSteer 必做良性正交消融 |

<a name="sec-7-4-4"></a>

### 7.4.4 长时序多跳、音视频冲突与开放式音频幻觉

推向半小时以上录音或音视频流时，模型面临三类新壁垒（完整基准检索见 [`ecosystem.html#tab-sota`](../site/ecosystem.html#tab-sota) 与 [HB-06 §1](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-1)）：① **长窗多跳断链**：`AF-Next` 用 `[t_start, t_end]` 坐标钉回 30 min 录音，而小时级 **VoiceGiraffe**（`2605.27976`）与 **SAKURA**（`2505.13237`）表明模型常单跳听对却在第二步常识传导断链；② **视觉劫持音频**：2 FPS 视频 token 数常是音频的十倍以上，当视觉加文本误导边距之和压过声学边距时便会“看画编声”（`Daily-Omni` 前沿已过 `85%`，复杂协同 `WorldSense` 仍徘徊 `63%～65%`）；③ **开放式音频幻觉**：选择题易掩盖胡编细节，**MISHAP-Bench**（12,000 条开放式细则评测）显示即便是前沿长上下文闭源模型，开放式幻觉率仍超过三成。

<a name="sec-7-4-5"></a>

### 7.4.5 测试时计算扩展：反事实验证、工具回听与边想边说

突破单链稀释的测试时扩展沿三条正交路径展开：① **声学反事实验证器**：遮蔽目标声段对比答案概率变化，剔除“遮掉声音照样猜对”的纯文本偏置（[Not All Audio Counts，`2612.13543v1`](https://arxiv.org/html/2612.13543v1)）；② **工具增强 Audio CoT**：保留原波形，低帧率粗扫后调用 `replay_segment(t1, t2, fps=100)` 或第 8 章分离器局部重听，根治 `E07-06` 计数塌陷；③ **流式边想边说**：`Step-Audio-R1.1`、`StepAudio 3 Realtime`（`2609.14005`）与 `Gemini Live 1`（`gemini-live-1`）借双脑解耦或分级 `thinking_level` 兼顾低首包与后台深思（见第 9～10 章）。

---

<a name="sec-7-5"></a>

## 7.5 [★★ 进阶选读] 机理可解释性：层级 U 形律与免重训表征去幻觉

<a name="sec-7-5-1"></a>

### 7.5.1 层级表征 U 形律与“看对了却乱说”的因果诊断

在[第 2 章](02_acoustic-frontends-ssl.md)已揭示自监督音频编码器从浅到深的“声学 → 音素 → 语义”逐层抽象律，此处不再重复展开。针对全模态理解与幻觉诊断，**层级探针**补出了一个容易忽略的副语言规律——**说话人与韵律信息呈“U 形重现”**：以 12 层编码器为例（Pasad 等 `2107.04734`、LoRA-Whisper `2509.08454` 与 `E07-13`），说话人线性可分度在浅层极高（`L1: 85%`），进入中层因音素归一化骤降（`L7: 23%`），到深层为了重建或任务输出又重新抬升（`L12: 64%`）。

但“某层能被线性探针读出”只代表信息存在，不证明决策用了它。工程审计还须叠加两把手术刀：**Logit / LatentLens**（`2602.00462`、`2611.25789`）把中间层隐态直接投影到词表，常抓出“80% 注意力明明盯着真实警报帧，嘴里却报出幻觉类”的背离（`E07-14`）；**因果激活修补**则像修电路板，把干净音频的第 $l$ 层激活覆写进受损前向，只有令输出对数几率差骤然恢复（单层边际增量 $\Delta\mathrm{IE}(l) > 0$，`E07-15`）的层才是真正的跨模态因果枢纽。

<a name="sec-7-5-2"></a>

### 7.5.2 免重训表征去幻觉与安全转向直觉（AudioSAE & SARSteer）

找到因果枢纽后，为何不能直接把某个异常神经元清零？因为单个神经元往往**多义叠加**（同时承载多种稀疏声学概念），硬置零会误伤正常语音。**AudioSAE**（EACL 2026，`2602.05027`；及 `2606.07473`、`2605.12225`）用过完备稀疏自编码器把隐态摊开到高维单义字典，为非人声幻觉、耳语、笑声各分配独立抽屉；推理期发现幻觉抽屉亮灯时，采用**残差保留减法**——只在原始激活上精准减去该单义字典方向（同时原样保留未重构残差以无损音质），并将抑制强度略高于 1（如 $\gamma \in [1.15, 1.25]$）以抵消 $L_1$ 稀疏训练带来的幅值收缩，从而免重训压制约 **70%** 的非人声幻觉且几乎不损 WER。同理，**SARSteer**（`2510.17633`）在注入安全拒答方向前，先减去其在良性语音安全子空间上的投影影子，使安全转向与良性语音严格正交，把过拒答漂移清零。

![图39 12 层音频编码器表征探测梯度与 AudioSAE 式 7-12/7-13 推理期去幻觉干预权衡](../figures/fig39_ch07_mech_interp_probing_sae.png)

![图112 音频大模型机理可解释性流程：逐层探测、激活因果修补与 AudioSAE 单义干预](../figures/fig112_concept_audio_sae_patching.png)

图 39 与图 112 串起“探测分层 → 因果修补证因 → AudioSAE 单义手术”三步闭环：图 39(b) 标明 $\gamma = 1.25$ 处于幻觉大幅压降与干净语音零损的甜点，而拉过 `1.8` 会反噬正常识别。完整矩阵推导与实现细节归卷二与下方选读抽屉。

<details data-pdf-mode="open-compact">
<summary>进阶数学选读（归卷二详查）：岭回归探针、Logit Lens、因果间接效应与 AudioSAE / SARSteer 矩阵式（式 7-9 ～ 7-13，E07-13 ～ E07-16）</summary>

**（1）层级岭回归探针与选择性（式 7-9，`E07-13`）**：对第 $l$ 层中心化隐藏矩阵 $\tilde{\mathbf{H}}^{(l)}\in\mathbb{R}^{N\times d}$ 与中心化标签 $\tilde{\mathbf{Y}}\in\mathbb{R}^{N\times C}$（正则 $\lambda>0$），扣除随机标签记忆得分 $\mathrm{Acc}_{\mathrm{ctrl}}(l)$ 得真实选择性 $S_{\mathrm{sel}}(l)$：

$$
\mathbf{W}^{*(l)} = \left(\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{H}}^{(l)} + \lambda \mathbf{I}_d\right)^{-1} \tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{Y}}, \qquad
S_{\mathrm{sel}}(l) = \mathrm{Acc}_{\mathrm{task}}(l) - \mathrm{Acc}_{\mathrm{ctrl}}(l)
\tag{7-9}
$$

**（2）Logit Lens 中间层投影与 KL 收敛（式 7-10，`E07-14`）**：经 `RMSNorm` 乘末层解嵌入矩阵 $\mathbf{W}_U \in \mathbb{R}^{V\times d}$ 提前读取词表分布并度量距终层差距：

$$
\mathbf{p}^{(l)} = \operatorname{Softmax}\!\left(\mathbf{W}_U\,\operatorname{RMSNorm}\!\left(\mathbf{h}^{(l)}\right)\right), \qquad
d_{\mathrm{KL}}^{(l)} = D_{\mathrm{KL}}\!\left(\mathbf{p}^{(L)} \,\|\, \mathbf{p}^{(l)}\right)
\tag{7-10}
$$

**（3）因果激活修补与单层边际写入（式 7-11，`E07-15`）**：记目标与干扰类对数几率差 $m$，受损前向覆写干净第 $l$ 层激活得 $m_{\mathrm{patch}}^{(l)}$：

$$
\mathrm{IE}(l) = m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}, \qquad
\mathrm{IE}_{\mathrm{norm}}(l) = \frac{m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}}{m_{\mathrm{clean}} - m_{\mathrm{corrupt}}}, \qquad
\Delta\mathrm{IE}(l) = \mathrm{IE}(l) - \mathrm{IE}(l - 1)
\tag{7-11}
$$

**（4）过完备 AudioSAE 目标与残差保留 / SARSteer 正交干预（式 7-12、7-13，`E07-16`）**：解码字典列单位化防缩尺作弊；推理期保留未重构残差 $(\mathbf{x}-\hat{\mathbf{x}})$，取 $\gamma = 1-\alpha \in [1.15, 1.25]$ 抵消 $L_1$ 收缩；`SARSteer` 对良性正交基 $\mathbf{Q}_{\mathrm{safe}}$ 做正交投影消融：

$$
\begin{aligned}
\mathbf{z} &= \operatorname{ReLU}\!\left(\mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{enc}}\right) \in \mathbb{R}_{\ge 0}^{d_{\mathrm{sae}}}, \qquad
\hat{\mathbf{x}} = \mathbf{W}_{\mathrm{dec}}\mathbf{z} + \mathbf{b}_{\mathrm{dec}}, \\
\mathcal{L}_{\mathrm{SAE}}(\mathbf{x}) &= \|\mathbf{x} - \hat{\mathbf{x}}\|_2^2 + \lambda_1 \|\mathbf{z}\|_1, \qquad
\|\mathbf{W}_{\mathrm{dec}, :, j}\|_2 = 1 \;\;\forall j
\end{aligned}
\tag{7-12}
$$

$$
\tilde{\mathbf{x}} = \mathbf{x} - \gamma\, z_{j^*}\, \mathbf{W}_{\mathrm{dec}, :, j^*}, \qquad
\mathbf{v}_{\perp} = \frac{\left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}}{\left\|\left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}\right\|_2}, \qquad
\mathbf{h}' = \mathbf{h} + \eta\,\mathbf{v}_{\perp}
\tag{7-13}
$$

在 `E07-16` 中，$\gamma = 1.15$ 将幻觉触发率削减 `95%` 且干净语音零损伤；`SARSteer` 将良性安全子空间漂移精确清零。大规模训练为防死亡特征常改用 Top-$K$ 或 JumpReLU SAE（另见 `2509.24793`、`2606.11400`、`2602.01247`）。

</details>

---

<a name="sec-7-6"></a>

## 7.6 失效边界、工程选型与独立习题册（E07-01 ～ E07-16）

<a name="sec-7-6-1"></a>

### 7.6.1 全章核心机制可证伪失效边界总账

- **CLAP 全局池化时间盲**：不含时序保留的向量用于事件定位时，片段 `AP` 虽近 `1.0`，帧级 `IoU` 常跌破 `0.25`，倒序对 $A\to B$ vs $B\to A$ 余弦恒为 `1.0`。
- **低帧率脉冲与快音符塌陷**：池化帧率低于 $2/\Delta t_{\mathrm{event}}$ 时填平波谷，导致计数与快节奏音符系统性漏计。
- **跨语料情感失校准与反讽劫持**：省略说话人 z-norm 时跨语料 UA 滑坡超 `15 pp`；融合权重 $\alpha > \Delta_a/(\Delta_a+\Delta_t)$ 且缺同句反讽对照时，模型高置信度按字面误判。
- **无锚定长链 TSR 倒置与开放幻觉**：未加声学锚定的 `<think>` 越过 $L^*=44$ 后准确率反低于短链；单看选择题会漏检开放式幻觉（MISHAP-Bench）。
- **相关性冒充因果性与安全过拒答**：未经 $\mathrm{IE}(l) > 0$ 验证即干预高探针层，或未对良性子空间正交消融即注入拒答方向，均会损伤正常听觉识别。

<a name="sec-7-6-2"></a>

### 7.6.2 工程选型速查矩阵

| 业务需求与核心约束 | 推荐起点路线 | 关键配置与防失效要点 | 跨章衔接 |
|---|---|---|---|
| **零样本声学检索与打分** | LAION-CLAP / MS-CLAP | 维持大批量负例与温度下界截断；细化近义提示 | 第 8 章生成重排 |
| **开放字幕、长录音与音乐理解** | MiDashengLM-7B / Qwen3-Omni-Captioner / AF-Next（NC）/ Music-Flamingo | 计数与定位保 $\ge 12.5\ \mathrm{Hz}$；商用规避 NC 权重 `L12` | 第 8 章音乐生成；[`ecosystem.html#tab-license`](../site/ecosystem.html#tab-license) |
| **语音情感与反讽识别** | emotion2vec+ + SECap / Emotion-LLaMA v2 / Omni-Emotion | 同报 UA 与 Macro-F1；上线开说话人 z-norm 并补同句反讽对 | 第 4 章富文本 ASR；第 15 章 |
| **多跳声学推理与流式思考** | Step-Audio-R1 / Audio-DeepThinker / AudioRubrics-7B / Audio-R1 | 用 MGRD、反事实验证或局部高帧率回放工具防 TSR | 第 9～10 章双工；第 13 章 RL |
| **幻觉审计与免重训治理** | 岭回归探针 + LatentLens + 因果修补 + AudioSAE + SARSteer | 先证因（$\Delta\mathrm{IE}$），再保留残差做 $\gamma\in[1.15,1.25]$ 干预 | 第 4 章幻觉；第 16 章安全 |

> **下一章接力棒（`Ch 7 → Ch 8`）**：到这里，你已经走完“听懂万千环境音、识别反讽副语言、守住长链声学证据并打开黑箱去幻觉”的完整理解链路。理解世界的尽头，是亲手创造世界——下一章[第 8 章 · 音乐、音效与音视频统一生成](08_music-sfx-av-generation.md)将把视角从“听懂”彻底翻向“生成”，拆解扩散 Transformer（DiT）如何合成复杂多轨乐曲、空间环境音效与毫秒级音画同步视频。本章学过的 CLAP 对比打分与音乐帧率边界，也将直接化身第 8 章的生成重排与质量标尺。

### 配套动手微玩具与独立习题册（E07-01 ～ E07-16，含 CAP-07）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **16 道零 GPU 分阶练习（E07-01 ～ E07-16）**及独立系统设计大题 **`CAP-07`** 收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy13`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 13`，亲耳对比同句“行啊，那你可真棒！”在纯文本失明（Audio-Blind）与声学副语言特征（基频 $f_0$、停顿占比与 4–8 kHz 气声比）下的反讽判定反转（支持 `--in your_voice.wav` 与 `--student` 验通 `E07-01`）。
- **打开本章完整习题与分步解析**：[第 7 章 · 通用音频理解、情感副语言、声学推理与机理可解释性 · 配套习题册（16 题 + CAP-07）](../exercises/ex07_audio-understanding-reasoning.md) ｜ 直达 [CAP-07 系统设计大题](../exercises/ex07_audio-understanding-reasoning.md#cap-07)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E07-01` 或 `check ch07`

## 原始资料与延伸阅读

1. **声学编码器、语料与 CLAP 家族**：Gemmeke et al. (2017), *AudioSet* (ICASSP); Kim et al. (2019), *AudioCaps* (`N19-1011`); Drossos et al. (2020), *Clotho* ([arXiv:1910.09387](https://arxiv.org/abs/1910.09387)); Mei et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Gong et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Koutini et al. (2021), *PaSST* ([arXiv:2110.05069](https://arxiv.org/abs/2110.05069)); Chen et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Chen et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Elizalde et al. (2022/2023), *CLAP & MS-CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2309.05767](https://arxiv.org/abs/2309.05767)); Wu et al. (2022), *LAION-CLAP* ([arXiv:2211.06687](https://arxiv.org/abs/2211.06687)).
2. **LALMs、音乐理解与基准**：Tang et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chu et al. (2024), *Qwen2-Audio* ([arXiv:2407.10759](https://arxiv.org/abs/2407.10759)); Xu et al. (2025) / Qwen Team (2026), *Qwen3-Omni & Qwen3.5-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765), [arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Goel et al. (2025) / Ghosh et al. (2025/2026), *Audio Flamingo 3, Music-Flamingo & AF-Next* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128), [arXiv:2511.10289](https://arxiv.org/abs/2511.10289), [arXiv:2604.10905](https://arxiv.org/abs/2604.10905)); Li et al. (2023), *MERT* ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); Yuan et al. (2024), *ChatMusician* ([arXiv:2402.16153](https://arxiv.org/abs/2402.16153)); Zhu et al. (2025), *MuQ* ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108)); Lu et al. (2025), *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Dinkel et al. (2025), *MiDashengLM* ([arXiv:2508.03983](https://arxiv.org/abs/2508.03983)); Tongyi Fun Team (2025), *Fun-Audio-Chat* ([arXiv:2512.20156](https://arxiv.org/abs/2512.20156)); Sakshi et al. (2024), *MMAU* ([arXiv:2410.19168](https://arxiv.org/abs/2410.19168)); Ma et al. (2025), *MMAR* ([arXiv:2505.13032](https://arxiv.org/abs/2505.13032)); Kumar et al. (2025), *MMAU-Pro* ([arXiv:2508.13992](https://arxiv.org/abs/2508.13992)); Kulkarni et al. (2026), *TEMPO* ([arXiv:2608.29999](https://arxiv.org/abs/2608.29999)); Dai et al. (2026), *TAG-Bench* ([arXiv:2609.01542](https://arxiv.org/abs/2609.01542)); Google DeepMind *MISHAP-Bench* (2026).
3. **情感副语言与声学推理**：Ma et al. (2023), *emotion2vec* ([arXiv:2312.15185](https://arxiv.org/abs/2312.15185)); Xu et al. (2023), *SECap* ([arXiv:2312.10381](https://arxiv.org/abs/2312.10381)); Cheng et al. (2024) / Peng et al. (2026), *Emotion-LLaMA v1/v2* ([arXiv:2406.11161](https://arxiv.org/abs/2406.11161), [arXiv:2601.16449](https://arxiv.org/abs/2601.16449)); Yang et al. (2025), *Omni-Emotion* ([arXiv:2501.09502](https://arxiv.org/abs/2501.09502)); Li et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Tian et al. (2025) / Zhang et al. (2026), *Step-Audio-R1 & R1.5* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848), [arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin et al. (2026), *StepAudio 3 Realtime* ([arXiv:2609.14005](https://arxiv.org/abs/2609.14005)); He et al. (2026), *Audio-DeepThinker* ([arXiv:2604.18187](https://arxiv.org/abs/2604.18187)); *Audio-Cogito* ([arXiv:2604.12527](https://arxiv.org/abs/2604.12527)); Yu et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831)); Jeong et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)); Yang et al. (2025), *SAKURA* ([arXiv:2505.13237](https://arxiv.org/abs/2505.13237)); Zhou et al. (2025), *Daily-Omni* ([arXiv:2505.17862](https://arxiv.org/abs/2505.17862)); Ye et al. (2026), *VoiceGiraffe* ([arXiv:2605.27976](https://arxiv.org/abs/2605.27976)); *Not All Audio Counts* ([arXiv:2612.13543](https://arxiv.org/abs/2612.13543)).
4. **机理可解释性、AudioSAE 与干预**：Pasad et al. (2021), *Layer-wise Analysis of SSL Speech* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734)); Ma et al. (2025), *LoRA-Whisper SER Interpretability* ([arXiv:2509.08454](https://arxiv.org/abs/2509.08454)); Mariotte et al. (2025), *Audio Foundation Model SAEs* ([arXiv:2509.24793](https://arxiv.org/abs/2509.24793)); Lin et al. (2025), *SARSteer* ([arXiv:2510.17633](https://arxiv.org/abs/2510.17633)); Krojer et al. (2026), *LatentLens* ([arXiv:2602.00462](https://arxiv.org/abs/2602.00462)); Sun et al. (2026), *From Attention to Semantics* ([arXiv:2611.25789](https://arxiv.org/abs/2611.25789)); Maghsoudi et al. (2026), *Causal Subspaces in Brain-to-Speech* ([arXiv:2602.01247](https://arxiv.org/abs/2602.01247)); Aparin et al. (2026), *AudioSAE & Whisper Steering* ([arXiv:2602.05027](https://arxiv.org/abs/2602.05027), [arXiv:2606.07473](https://arxiv.org/abs/2606.07473)); Pluth et al. (2026), *Whisper SAEs* ([arXiv:2605.12225](https://arxiv.org/abs/2605.12225)); Lin & Lee (2026), *Steering Where to Listen* ([arXiv:2606.11400](https://arxiv.org/abs/2606.11400)).
