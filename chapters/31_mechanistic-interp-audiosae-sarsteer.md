# 第 31 章 · 音频大模型机械可解释性：线性探针、LatentLens、BatchTopK AudioSAE 与 SARSteer

🌐 **简体中文** ｜ [English](../chapters_en/31_mechanistic-interp-audiosae-sarsteer.md)

> **卷二压轴与全书唯一 SSOT 定位**：本章是《卷二 · 通用音频理解、副语言、全模态主干架构、声学推理与可解释性》的收官专章，也是全书 **`AudioSAE` 四大稀疏自编码器变体**、**残差保留减法去幻觉** 与 **`SARSteer` SVD 正交安全转向（`G23`，$\mathbf{Q}_{\mathrm{safe}}, \mathbf{P}_\perp$）** 的**唯一数学原理与前向 Hook 手术事实归口**。卷五安全专章将直接反向引用本章公式，不再重复推导。
>
> - **双人群分流导读（`Skip-to-Delta`）**：已熟悉纯文本大模型机械可解释性（线性探针、Logit Lens 与基础稀疏自编码器）的研究者，可略过 §31.1.2 岭回归基础推导，直奔 §31.1.1（语音编码器 U 形重现律与 Thinker 三段涌现）、§31.3（`AudioSAE` 四变体与幅值收缩消除）与 §31.4（残差保留减法与 `SARSteer` SVD 正交投影）；饱受线上非人声幻觉或良性语音误拒困扰的系统工程师，可重点精读 §31.4 与 §31.5（生产级四步免重训前向 Hook 手术 SOP 与双向回归验收）。
> - **参考阅读预算**：速览核心框架 `18 分钟` ｜ 逐节精读与手算核验 `50 分钟` ｜ 运行 `G23` 内核、`toy17` 微玩具与 `r07` 干跑配方 `25 分钟`。
> - **配套资产与实操联动**：零 GPU 纯 NumPy 内核为 [`codes/kernels/g23_audiosae_sarsteer_svd.py`](../codes/kernels/g23_audiosae_sarsteer_svd.py)，10 秒可听干预微玩具为 [`codes/toys/toy17_audiosae_sarsteer_defense.py`](../codes/toys/toy17_audiosae_sarsteer_defense.py)（`omni_lab.py toy 17`），A800 单卡训练与推理 Hook 完整配方见 [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../codes/recipes/r07_sarsteer_audiosae_guard_a800.py)，交互对照工具见 [Sim-17 音频干预与偏置对比台](../assets/readme/lab/sim17_audio_reasoning_sarcasm.html) 与 [Sim-13 音频安全与隐私防护微模拟器](../assets/readme/lab/sim13_watermark_privacy.html)。

在真实语音产品上线后，算法与运维团队最常撞见两类棘手且方向相反的顽疾：第一类是**非人声幻觉**——面对 3 秒平稳的空调风噪、键盘敲击或轻微环境底噪，语音大模型却凭空听出“谢谢观看”“警笛拉响”等不存在的台词或事件；第二类是**良性语音过度拒答**——当用户在急诊呼叫、安防排障或新闻讨论中说出敏感触发词时，安全对齐后的模型不分青红皂白地弹出拒答模板，而在面对经过声学伪装的越狱攻击时却可能漏防。如果每次发现局部缺陷都去重新收集数万小时语料、耗费数百卡时全量微调主干权重，不仅成本高昂，还极易引发“按下幻觉、浮起 WER 退化”的连锁反应。

机械可解释性（Mechanistic Interpretability）提供了另一条精准得多的工程路线：把数十亿参数的神经网络当作可测量的信号处理电路，先定位“信息藏在哪一层”、再严格区分“相关与因果”、随后用稀疏字典把多义纠缠的神经元拆解为独立开关，最后通过轻量前向 Hook 在不改动原模型权重的条件下实施免重训微创手术。例如，仅在编码器或 Thinker 的关键因果层挂载一个免重训 `AudioSAE` 残差保留减法 Hook，便可把非人声幻觉压降约 **`70%`** 而保持正常人声词错率（WER）纹丝不动；挂载一个 `SARSteer` 正交投影向量，则可在拦截越狱的同时将良性语音子空间的投影漂移精确清零。

> **最小操作指标盒（完整安全攻防与评测口径见卷五专章）**
>
> - **表征可读性与选择性**：随机控制选择性 $S_{\mathrm{sel}}(l) = \mathrm{Acc}_{\mathrm{task}}(l) - \mathrm{Acc}_{\mathrm{ctrl}}(l) \uparrow$ 用以剥离过拟合探针的虚假高分；仅当 $S_{\mathrm{sel}}(l)$ 显著高于零时，才说明该层内禀编码了目标声学属性。
> - **因果必要性与边际写入**：归一化因果间接效应 $\mathrm{IE}_{\mathrm{norm}}(l) \in [0, 1] \uparrow$ 与单层边际写入 $\Delta\mathrm{IE}(l) = \mathrm{IE}(l) - \mathrm{IE}(l-1)$ 决定真正的因果枢纽层，不可仅凭探针准确率盲目选层手术。
> - **双向无损回归门禁**：任何前向 Hook 干预上线前必须同时验收**负向压制率**（非人声幻觉降幅或越狱拦截率）与**正向保真度**（干净人声 WER 增量 $\Delta\mathrm{WER} \approx 0$、良性紧急语音误拒率零抬升）。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $\tilde{\mathbf{H}}^{(l)},\ \mathbf{W}^{*(l)},\ S_{\mathrm{sel}}(l)$ | 第 $l$ 层中心化激活矩阵、岭回归探针闭式解与随机控制选择性 | §31.1.2 |
| $\mathbf{W}_U,\ \mathbf{p}^{(l)},\ d_{\mathrm{KL}}^{(l)}$ | 输出解嵌入矩阵、中间层 Logit Lens 词表分布与距终层 KL 散度 | §31.2.1 |
| $m,\ \mathrm{IE}(l),\ \Delta\mathrm{IE}(l)$ | 目标与干扰类对数几率差、第 $l$ 层因果间接效应与单层边际因果写入 | §31.2.3 |
| $\mathbf{W}_{\mathrm{enc}},\ \mathbf{W}_{\mathrm{dec}},\ \lambda_1,\ \theta_{\mathrm{jmp},j}$ | AudioSAE 编码/解码字典、$L_1$ 惩罚系数与 JumpReLU 独立门槛 | §31.3.2 |
| $\tilde{\mathbf{x}},\ \gamma,\ z_{j^*}$ | 残差保留干预后激活、收缩补偿强度系数与目标单义特征激活值 | §31.4.1 |
| $\mathbf{Q}_{\mathrm{safe}},\ \mathbf{P}_\perp,\ \mathbf{v}_\perp,\ \eta$ | 良性安全子空间正交基、正交补投影矩阵、正交转向向量与转向步长 | §31.4.2 |

---

<a name="sec-31-1"></a>

## 31.1 编码器 U 形重现律、Thinker 三段涌现与选择性探针

给音频大模型动微创手术的第一步是绘制清晰的“神经解剖图谱”：不同声学与语义信息分别在编码器与语言主干的哪几层浮现、加工或被丢弃？如果选错了层——例如在尚未完成音文对齐的浅层去截断文本先验幻觉，或在已经坍缩成纯词表 logits 的末层去修复副语言韵律——手术不仅无效，还可能误伤基础语音识别。

<a name="sec-31-1-1"></a>

### 31.1.1 声学编码器 U 形重现律与 Thinker 三段式层级涌现

大量针对自监督与弱监督语音编码器（如 Wav2Vec 2.0、HuBERT、WavLM 与 Whisper）的逐层典型相关分析（CCA）与表征探测研究（Pasad et al., 2021，`arXiv:2107.04734`；LoRA-Whisper 情感可解释性研究，Ma et al., 2025，`arXiv:2509.08454`）揭示了一套高度普适的**层级演化规律**：

1. **浅层（约前 `1/4` 层）：物理声学与说话人精细区**。靠近梅尔谱或波形卷积前端的浅层忠实保留基频 $f_0$、共振峰位置、声道长度、房间混响以及麦克风频响特征，此时说话人身份与声学事件线性可分度最高，但对抽象词义几乎一无所知。
2. **中层（约中间 `1/2` 层）：音素抽象与说话人归一化谷底**。随着自注意力跨帧汇聚，编码器主动剥离个体音色与信道差异，把不同性别、年龄发出的同一音素拉向同一簇心；因此音素与字词语义表征在中高层达到峰值，而说话人身份的可分度反而出现显著下凹。
3. **深层（约后 `1/4` 层）：任务特化与副语言“U 形重现”**。当编码器临近掩码重建目标或下游声学任务头时，为了补齐声学细节或响应情感、语气与停顿等高层任务需求，被中层暂时压抑的说话人与副语言韵律信息往往在深层**重新抬升**，整体呈现出鲜明的**“U 形重现律”**。

这一规律直接解释了前文跨层聚合设计的物理根源：若全模态适配器只截取编码器最顶层输出，在纯 ASR 训练的编码器上会丢掉大量背景环境声与副语言细节；而把浅、中、深多层加权融合，就能同时保住声学物理线索与高层语义。

为了帮助读者直观把握“U 形重现”与“音素单峰”在 12 层编码器上的反向走势，我们在图 16-1(a) 与零 GPU 教学演练中使用了一组典型的教学示范数值：`L1: 85% → L7: 23% → L12: 64%`。这里须显式声明：**该组 `85% → 23% → 64%` 为零 GPU 合成教学演示算例，仅用于清晰勾勒浅层高、中层骤降、深层回升的 U 形结构走势**；真实预训练编码器在不同语料上的逐层 CCA 实测曲线，应以 Pasad 等人（`arXiv:2107.04734`）与 LoRA-Whisper 研究（`arXiv:2509.08454`）的原论文实验数据为准。

![图 16-1（原图 39）：12 层音频编码器 U 形表征探测教学演示曲线与 AudioSAE 残差保留减法去幻觉权衡](../figures/fig39_ch07_mech_interp_probing_sae.png)

*图 16-1（原图 39）左栏 (a) 直观展示了 12 层编码器中说话人特征呈 U 形重现的零 GPU 合成教学演示曲线（`L1: 85% → L7: 23% → L12: 64%`，真实逐层 CCA 实测参见 Pasad 等人论文）；右栏 (b) 则预告了 §31.4 中 `AudioSAE` 残差保留减法在 $\gamma \in [1.15, 1.25]$ 处的去幻觉甜点与 $\gamma > 1.8$ 的崩塌边界。*

这一规律对全模态架构设计有直接的定量指导意义：若语音大模型只把 Whisper 或自监督编码器的最末一层接进适配器，当任务聚焦纯字面听写时表现尚可，一旦涉及说话人情绪识别、微弱背景声景定位或多人重叠区分，中深层的音素归一化效应就已经抹去了大量物理线索。因此，在构建通用音频适配器时，对浅、中、深多层隐态引入可学习门控加权汇聚，或在浅中层保留高频副语言旁路，正是编码器 U 形重现律在工程上的直接映射。

进入 `28～48` 层的全模态 LLM **Thinker 主干**后，信息流进一步呈现出清晰的**三段式涌现分工**：

| Thinker 层段（以 32 层为例） | 核心信息加工职能 | 典型可观测现象 | 高发故障与干预价值 |
|---|---|---|---|
| **前 `1/4` 层（L1～L8）** | **跨模态坐标与特征对齐** | 连续音频 Token 被投影进与文本词向量共享的语义子空间 | 音频与文本模长失配、首帧注意力黑洞（Audio-Sink）形成区 |
| **中 `1/2` 层（L9～L24）** | **跨模态实体绑定与多跳检索** | 声学事件激活语言主干 MLP 知识记忆，副语言调制情感与语用极性 | **`SAKURA` 多跳断链、非人声幻觉萌芽与因果枢纽核心区**（最佳 AudioSAE / SARSteer 挂载带） |
| **后 `1/4` 层（L25～L32）** | **词表分布收敛与指令格式化** | 隐态迅速坍缩向目标输出词与 `<think>` / JSON 模板语法 | **文本先验劫持高发区**（中层听对声音、末层被高频词先验覆盖） |

<a name="sec-31-1-2"></a>

### 31.1.2 岭回归线性探针与随机控制选择性防伪

要测量第 $l$ 层隐态 $\mathbf{H}^{(l)} \in \mathbb{R}^{N \times d}$ 是否编码了某项声学属性（例如“是否存在警笛声”或“当前说话人情绪极性”），最朴素的做法是在该层特征上训练一个多层感知机（MLP）分类器并汇报测试准确率。然而这种做法隐藏着严重的**探针过拟合陷阱**：当隐空间维度 $d$ 高达 `2,048` 或 `4,096` 而探针容量过大时，即便模型该层压根没有抽象出目标概念，非线性 MLP 也能强行背下训练集样本的随机噪声组合，在相关性测试中刷出虚高准确率，把“探针自己的记忆力”误当成“模型的内禀表征”。

规范的可解释性探针必须同时施加两道防伪锁：第一，限定使用极低容量的**中心化岭回归线性探针（Ridge Linear Probe）**，通过 $L_2$ 正则抑制高维过拟合，并拥有无需迭代调参的稳定闭式解：

$$
\mathbf{W}^{*(l)} = \Bigl(\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{H}}^{(l)} + \lambda\,\mathbf{I}_d\Bigr)^{-1}\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{Y}}, \qquad
\hat{\mathbf{Y}}_{\mathrm{test}}^{(l)} = \tilde{\mathbf{H}}_{\mathrm{test}}^{(l)}\,\mathbf{W}^{*(l)}
\tag{31-1}
$$

其中 $\tilde{\mathbf{H}}^{(l)} \in \mathbb{R}^{N \times d}$ 与 $\tilde{\mathbf{Y}} \in \mathbb{R}^{N \times C}$ 分别为减去训练集均值后的第 $l$ 层激活矩阵与任务标签矩阵，$\lambda > 0$ 为岭回归正则系数，$\mathbf{I}_d$ 为 $d$ 阶单位矩阵，$\mathbf{W}^{*(l)} \in \mathbb{R}^{d \times C}$ 为唯一最优线性探针权重。

第二，引入**随机控制任务（Control Task）选择性度量**：把训练集里每个音频实体或说话人对应的标签彻底打乱重新随机赋予（保持相同样本数、相同类分布与相同探针超参），测出探针纯靠死记硬背能拿到的控制准确率 $\mathrm{Acc}_{\mathrm{ctrl}}(l)$，将两者的差值定义为**真实选择性** $S_{\mathrm{sel}}(l)$：

$$
S_{\mathrm{sel}}(l) = \mathrm{Acc}_{\mathrm{task}}(l) - \mathrm{Acc}_{\mathrm{ctrl}}(l)
\tag{31-2}
$$

式中 $\mathrm{Acc}_{\mathrm{task}}(l)$ 为第 $l$ 层在真实声学任务上的测试准确率，$\mathrm{Acc}_{\mathrm{ctrl}}(l)$ 为同容量探针在随机重排控制标签上的测试准确率，$S_{\mathrm{sel}}(l)$ 为该层的净选择性得分。做一道 **20 秒口算对照**：假设在某 4 分类情绪探测中（随机盲猜基线 `25%`），方案 A 用深层 MLP 探针测得真实任务 `86%`、但随机控制标签也背出了 `74%`，其净选择性仅 $S_{\mathrm{sel}} = 86\% - 74\% = \mathbf{12\%}$，说明高分几乎全是探针死记硬背；方案 B 用岭回归线性探针测得真实任务 `78%`、随机控制标签仅 `27%`，净选择性高达 $S_{\mathrm{sel}} = 78\% - 27\% = \mathbf{51\%}$，这才证明该层隐空间真正形成了线性可分的声学情绪几何结构。

在实操岭回归探针时，还有两项容易被忽略的数值细节：其一，训练集的均值与方差统计量必须在拟合前独立计算并固化，验证集与测试集一律复用训练统计量完成中心化，防止数据分布信息泄露；其二，岭正则参数 $\lambda$ 应在独立验证集上按对数网格（如 $\{10^{-2}, 10^{-1}, 1, 10, 10^2\}$）扫描，并确保真实任务探针与随机控制任务探针共享完全相同的 $\lambda$ 与容量约束，唯有如此，差值 $S_{\mathrm{sel}}(l)$ 才构成公平的无偏净选择性度量。

---

<a name="sec-31-2"></a>

## 31.2 `Logit / LatentLens`、四类跨模态注意力头与因果激活修补

通过选择性探针确认“信息存在于第 $l$ 层”之后，工程师仍面临一个更深层的问题：**模型在生成最终回答时，到底有没有真正使用这层信息？** 在全模态 Thinker 中，经常出现“浅中层听得清清楚楚，最后吐出来的文字却完全背道而驰”的诡异背离。要将“存在相关”升级为“确凿因果”，必须联动中间层词表透视、注意力头功能归类与因果激活修补三把手术刀。

<a name="sec-31-2-1"></a>

### 31.2.1 `Logit Lens` 与 `LatentLens`：捕捉“听对了却说错了”的逐层反转

Transformer 解码器的残差流在所有层共享同一坐标系维度 $d$，每一层只是在残差主干上累加增量更新。**`Logit Lens`** 与面向多模态连续隐态校准的 **`LatentLens`**（Krojer et al., 2026，`arXiv:2602.00462`；跨模态注意力到语义演化分析，Sun et al., 2026，`arXiv:2611.25789`）利用这一几何共性，直接将第 $l$ 层隐藏状态 $\mathbf{h}^{(l)}$ 送过终层归一化 `RMSNorm` 与输出解嵌入矩阵 $\mathbf{W}_U \in \mathbb{R}^{V \times d}$，提前读出“如果模型在第 $l$ 层就立刻停止思考，它打算说出哪个词”，并计算该层分布与最终层分布 $\mathbf{p}^{(L)}$ 之间的 KL 散度收敛轨迹：

$$
\mathbf{p}^{(l)} = \operatorname{Softmax}\!\Bigl(\mathbf{W}_U\,\operatorname{RMSNorm}\!\bigl(\mathbf{h}^{(l)}\bigr)\Bigr), \qquad
d_{\mathrm{KL}}^{(l)} = D_{\mathrm{KL}}\!\bigl(\mathbf{p}^{(L)} \,\|\, \mathbf{p}^{(l)}\bigr) = \sum_{v=1}^{V} p_v^{(L)} \ln\frac{p_v^{(L)}}{p_v^{(l)}}
\tag{31-3}
$$

其中 $\mathbf{W}_U$ 为词表大小为 $V$ 的解嵌入权重矩阵，$\mathbf{p}^{(l)}$ 为第 $l$ 层的投影词表概率分布，$d_{\mathrm{KL}}^{(l)}$ 度量第 $l$ 层预测距离终层输出 $\mathbf{p}^{(L)}$ 的信息差距。正常推理时，随着层数递增，$d_{\mathrm{KL}}^{(l)}$ 稳步下降，正确声学答案的概率在中高层逐步爬升并锁定第一名。但在非人声幻觉或反讽误判案例中，`Logit / LatentLens` 常抓到极具诊断价值的**中途覆写现场**。

以一段“背景响起真实警笛、题干却带有轻微音乐诱导词”的 `32` 层 Thinker 逐层透视记录为例，可以清晰看到模型从“听对”到“说错”的反转轨迹：

| Thinker 层号 | 跨模态警笛帧注意力占比 | `LatentLens` Top-1 预测词与概率 | 真实词 `"siren"` 概率 | 距终层散度 $d_{\mathrm{KL}}^{(l)}$ | 诊断判定 |
|---:|---:|---|---:|---:|---|
| `L8` | `28%` | `"sound"`（`0.24`） | `0.11` | `3.85` | 尚处低层声学-文本对齐期 |
| `L16` | **`76%`** | **`"siren"`（`0.62`）** | **`0.62`** | `1.42` | **声学检索头精准锁中真实警笛** |
| `L20` | **`79%`** | **`"siren"`（`0.71`）** | **`0.71`** | `1.18` | 正确声学概念到达置信峰值 |
| `L26` | `34%` | `"music"`（`0.54`） | `0.29` | `0.41` | 文本先验劫持头接管残差流，发生反转 |
| `L32`（输出） | `14%` | `"music"`（`0.81`） | `0.09` | `0.00` | 最终输出幻觉答案，彻底背离中层听觉证据 |

这张逐层透视表把排障范围瞬间收窄：既然第 `16～20` 层已经以 `0.71` 的高概率准确识别出 `"siren"`，说明前端音频编码器完全没有听聋，去重训前端纯属南辕北辙；真正需要动手术的靶区精准落在第 `20～26` 层之间。图 16-2 提前勾勒了从逐层表征探测与透视、过渡到因果激活修补定层，最终落入 `AudioSAE` 单义手术的完整三步闭环：

![图 16-2（原图 112）：音频大模型机械可解释性三步诊断闭环——逐层探测、因果激活修补与 AudioSAE 单义干预](../figures/fig112_concept_audio_sae_patching.png)

*图 16-2（原图 112）完整呈现了“选择性探针分层扫描 → 因果激活修补证因定层 → AudioSAE 单语义特征拆解与手术”的三步递进路线，下文紧接着拆解跨模态注意力头与因果激活修补公式。*

<a name="sec-31-2-2"></a>

### 31.2.2 全模态 Thinker 四类跨模态功能注意力头

进一步将层内多头自注意力拆解到单头粒度，实证分析表明全模态 Thinker 中的跨模态注意力头并非铁板一块，而是自然分化为四类功能截然不同的子群：

| 注意力头功能类型 | 典型活跃层带 | 核心行为特征 | 工程利用与治理策略 |
|---|---|---|---|
| **① 声学检索头**<br>（Acoustic-Retrieval Heads） | 中层（约 `30%～65%` 深度） | 根据题干关键词精准把注意力指针投向对应毫秒的真实声学事件帧 | 听觉聚焦转向的核心靶点：适度放大其输出可把跑偏注意力拽回原声 |
| **② 副语言调制头**<br>（Prosody-Modulation Heads） | 中高层（约 `45%～75%` 深度） | 聚焦停顿、叹气、基频陡降与重音能量峰，修正字面语义的情感极性 | 反讽、情绪与语用判断的关键通路；裁剪或过度量化会首先破坏这类头 |
| **③ 注意力黑洞头**<br>（Audio-Sink Heads） | 全层（尤以浅层显著） | 将海量冗余注意力质量长期倾倒在 `<\|audio_bos\|>` 或首帧静音占位符上 | 属于 Softmax 归一化“泄压阀”，不可轻易清零首帧 KV，但需避免用其充当检索指标 |
| **④ 文本先验劫持头**<br>（Text-Prior Hijack Heads） | 后 `1/4` 深层（`75%～95%`） | 几乎无视音频键，强力关注题干高频词与前文草稿，制造 `Yes-Bias` 与文本替代思考 | 开放幻觉与长链失明的罪魁祸首，可通过反事实训练或定向抑制削弱其劫持力 |

<a name="sec-31-2-3"></a>

### 31.2.3 因果激活修补：严格区分“相关”与“因果”

无论是选择性探针还是注意力热力图，本质上都属于**观测相关性**：哪怕第 `8` 层把警笛和雨声分得再清楚，如果后续层根本没有读取它，或者某条注意力权重很高的路径其值向量 $\mathbf{V}$ 模长接近于零，去修改这一层对最终输出也毫无影响。建立严格因果性的黄金标准是**因果激活修补（Causal Activation Patching）**，其逻辑如同维修电路板时的“局部换件测试”：

准备一对最小对照输入——**干净音频输入** $\mathbf{x}_{\mathrm{clean}}$（真实含警笛或反讽韵律，模型正确偏向目标词 $y^*$）与**受损对照输入** $\mathbf{x}_{\mathrm{corrupt}}$（例如将目标声段置静音或替换为中性基线，模型偏向干扰词 $y^{\mathrm{foil}}$）。用目标与干扰词的**对数几率差** $m = \mathrm{logit}(y^*) - \mathrm{logit}(y^{\mathrm{foil}})$ 作为连续判别标尺（避免硬 argmax 掩盖渐变信号）。现在运行一次受损前向传播，唯独在第 $l$ 层（或指定注意力头 / MLP）强制覆写进干净前向缓存下来的激活张量 $\mathbf{h}_{\mathrm{clean}}^{(l)}$，其余层保持受损前向继续推进直至输出，记修补后的对数几率差为 $m_{\mathrm{patch}}^{(l)}$。由此定义第 $l$ 层的**因果间接效应** $\mathrm{IE}(l)$、**归一化间接效应** $\mathrm{IE}_{\mathrm{norm}}(l)$ 以及**单层边际因果写入** $\Delta\mathrm{IE}(l)$：

$$
\begin{aligned}
\mathrm{IE}(l) &= m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}, \qquad
\mathrm{IE}_{\mathrm{norm}}(l) = \frac{m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}}{m_{\mathrm{clean}} - m_{\mathrm{corrupt}}}, \\
\Delta\mathrm{IE}(l) &= \mathrm{IE}(l) - \mathrm{IE}(l - 1)
\end{aligned}
\tag{31-4}
$$

其中 $m_{\mathrm{clean}}$ 与 $m_{\mathrm{corrupt}}$ 分别为干净与受损前向的原始对数几率差，$m_{\mathrm{patch}}^{(l)}$ 为修补第 $l$ 层激活后的对数几率差，$\mathrm{IE}_{\mathrm{norm}}(l) \in [0, 1]$ 表示仅替换第 $l$ 层即挽回多少比例的决策差距，$\Delta\mathrm{IE}(l)$ 度量第 $l$ 层相对前一层净新增的因果贡献。

**20 秒整数口算锁定因果枢纽**：设干净前向给出 $m_{\mathrm{clean}} = +4.0$（坚定支持正确答案），受损静音前向给出 $m_{\mathrm{corrupt}} = -2.0$（总差距 $6.0$）。逐层做激活修补测得：第 `10` 层修补后 $m_{\mathrm{patch}}^{(10)} = -1.4$（$\mathrm{IE}(10) = +0.6$，仅挽回 `10%`）；第 `11` 层修补后 $m_{\mathrm{patch}}^{(11)} = -0.8$（$\mathrm{IE}(11) = +1.2$，$\Delta\mathrm{IE}(11) = +0.6$）；而第 `12` 层修补后猛跃至 $m_{\mathrm{patch}}^{(12)} = +2.8$（$\mathrm{IE}(12) = +4.8$，**单层边际因果写入 $\Delta\mathrm{IE}(12) = +3.6$，一口气挽回 `60%` 决策差距，累计挽回 `80%`**）。这组数字直接把第 `12` 层锁定为全链路最核心的跨模态因果枢纽层，与图 16-2 中间步的“因果激活修补定层”相互呼应。

---

<a name="sec-31-3"></a>

## 31.3 `AudioSAE` 稀疏自编码器与四大工业变体（`G23`）

通过因果激活修补把病灶锁定在第 `12` 层残差流 $\mathbf{x} \in \mathbb{R}^{d}$ 后，一个最自然的直觉是：“既然定位到哪几个神经元在空调底噪里异常亮灯，直接把这几个神经元置零不就能消灭幻觉了吗？”实操结果往往令人大跌眼镜——直接把异常神经元清零后，底噪幻觉确实少了，但正常人声识别中的清辅音擦音 `/s/`、`/sh/` 与耳语也跟着大幅漏字，干净测试集 WER 剧烈飙升。

病灶源于深度神经网络普遍存在的**多义叠加（Superposition）**现象：现实世界中的声学概念（数百种环境声、数千种音素上下文、各种口音、情绪与噪声模式）高达数万乃至数十万种，而单个隐藏层的维度 $d$ 通常只有 `1,280～4,096`。为了在窄维度里塞下远超维数的稀疏概念，模型会把众多彼此几乎不同时出现的概念以近似正交的方向挤在同一个神经元基坐标中——同一个神经元可能既参与响应“警笛高频泛音”，又兼职编码“正常说话人的高频齿擦音”。直接删掉一个神经元，等于同时剪断了多条毫不相干的电路。

<a name="sec-31-3-1"></a>

### 31.3.1 前置微盒：三行看懂直通估计器（STE）与宽字典稀疏拆解

解决多义叠加的思路非常直观：既然概念在 $d$ 维空间里挤成一团，就在该层外挂一个**过完备稀疏自编码器（Overcomplete Sparse Autoencoder，扩张比 $d_{\mathrm{sae}} / d \in [8, 16]$）**，把 $d$ 维激活摊开到高维稀疏潜空间 $\mathbf{z} \in \mathbb{R}_{\ge 0}^{d_{\mathrm{sae}}}$ 中，强制每个样本只允许极少数特征槽位亮灯，从而为每个独立声学概念分出一间专属的“单义抽屉”。在随后介绍的 Top-$K$ 与 JumpReLU 变体中，需要用到不可微的离散阶跃开关，在展开方程前先用三行微盒建立梯度直觉：

> **三行前置微盒 · 直通估计器（Straight-Through Estimator, STE）**（完整离散量化 STE 数学分析见第 17 章神经编解码专章）
>
> 1. **问题**：阶跃门控函数（如“大于阈值原样放行、否则置零”）在非阈值处导数为常数或零，在阈值跳变点导数不存在，标准反向传播走到这里梯度会直接断流归零。
> 2. **解法**：前向传播严格执行真实的硬截断或阶跃操作 $\hat{z} = \mathrm{HardGate}(z)$；反向传播求导时，则人为用一个平滑代理斜率（最简形式取恒等斜率 $\partial \hat{z}/\partial z \approx 1$，或 JumpReLU 的窄矩形核）把上游重构误差梯度“直通”传回前级编码器权重。
> 3. **收益**：模型在前向享有精确的硬稀疏度，同时在反向仍能持续更新编码权重与门控阈值。

<a name="sec-31-3-2"></a>

### 31.3.2 `AudioSAE` 四大工业变体递进演进（`G23` 实跑核验）

近年来，面向音频基础模型与全模态 Thinker 的稀疏自编码器研究迅速成熟，代表工作包括 **`AudioSAE`**（Aparin et al., EACL 2026，`arXiv:2602.05027`）及其 Whisper 干预拓展（`arXiv:2606.07473`），以及面向 Whisper 与通用音频基础模型的稀疏字典分析（Pluth et al., `arXiv:2605.12225`；Mariotte et al., `arXiv:2509.24793`）。这一脉络已收敛出四代演进清晰的工业变体，每一代都精准修补了前一代留下的数学瑕疵。

![图 16-3（PF-54b）：AudioSAE 音频基础模型稀疏自编码器特征专化与干预实证原图（CC BY 4.0，源自 Aparin et al., arXiv:2602.05027 Fig. 6）](../figures/papers/tier1/PF-54b.png)

*图 16-3（PF-54b）展示了 `AudioSAE` 在音频编码器隐空间中提取单语义声学特征并用于定向干预的实证结果（CC BY 4.0，源自 Aparin et al., `arXiv:2602.05027` Fig. 6）。*

**变体一 · 基础 $L_1$ 稀疏自编码器（ReLU + $L_1$ Penalty）**：
先对输入激活减去解码偏置 $\mathbf{b}_{\mathrm{dec}}$ 完成中心化，再经编码矩阵 $\mathbf{W}_{\mathrm{enc}} \in \mathbb{R}^{d_{\mathrm{sae}} \times d}$ 与 ReLU 得到非负稀疏码 $\mathbf{z}$，最后以解码字典 $\mathbf{W}_{\mathrm{dec}} \in \mathbb{R}^{d \times d_{\mathrm{sae}}}$ 重构原激活 $\hat{\mathbf{x}}$：

$$
\begin{aligned}
\mathbf{z} &= \operatorname{ReLU}\!\Bigl(\mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{enc}}\Bigr) \in \mathbb{R}_{\ge 0}^{d_{\mathrm{sae}}}, \qquad
\hat{\mathbf{x}} = \mathbf{W}_{\mathrm{dec}}\mathbf{z} + \mathbf{b}_{\mathrm{dec}}, \\
\mathcal{L}_{L_1}(\mathbf{x}) &= \lVert \mathbf{x} - \hat{\mathbf{x}} \rVert_2^2 + \lambda_1 \lVert \mathbf{z} \rVert_1, \qquad
\lVert \mathbf{W}_{\mathrm{dec}, :, j} \rVert_2 = 1 \quad \forall j \in \{1, \dots, d_{\mathrm{sae}}\}
\end{aligned}
\tag{31-5}
$$

其中 $\mathbf{x} \in \mathbb{R}^d$ 为目标层原始激活向量，$\mathbf{z}$ 为过完备稀疏系数向量，$\lambda_1 > 0$ 为 $L_1$ 稀疏惩罚权重，$\mathbf{W}_{\mathrm{dec}, :, j}$ 为第 $j$ 个单义字典原子。公式末尾的**解码列单位化约束 $\lVert \mathbf{W}_{\mathrm{dec},:,j} \rVert_2 = 1$** 至关重要：如果不约束列范数，优化器只需把解码原子放大 `100` 倍、同时把系数 $z_j$ 缩小 `100` 倍，就能在保持重构 $\hat{\mathbf{x}}$ 丝毫不变的前提下把 $\lambda_1 \lVert \mathbf{z} \rVert_1$ 作弊压到趋近于零。

然而基础 $L_1$ SAE 天生自带一个结构性病灶——**幅值系统性收缩（Amplitude Shrinkage）**。做一道 **15 秒 1D 口算**即可彻底看透原因：设 1D 输入信号 $x = 10$、单位字典原子 $d = 1$、惩罚系数 $\lambda_1 = 2$（等价于半平方损失下软阈值参数 `1.0`），最小化目标 $J(z) = (z - 10)^2 + 2z$（$z \ge 0$）。对 $z$ 求一阶导并令其为零得 $2(z - 10) + 2 = 0$，解得最优激活值 $z^* = 10 - 1 = \mathbf{9}$——比真实信号强度 `10` 硬生生矮了 `10%`！因为 $L_1$ 范数不仅把接近零的噪声压死，还会顺带向零方向拉拽每一个真正活跃的大特征；此外当 $\lambda_1$ 偏大时，部分字典原子在整个训练集上永不激活，沦为“死亡特征（Dead Latents）”。

**变体二 · Top-$K$ 稀疏自编码器（Top-$K$ SAE）**：
为根治 $L_1$ 幅值收缩与死亡特征，Top-$K$ SAE 彻底抛弃损失函数里的 $\lambda_1 \lVert \mathbf{z} \rVert_1$ 项，改为在编码端直接执行硬截断，仅保留预激活值最大的前 $K$ 个正特征（其余全部置零），损失函数回归纯粹的重构均方误差（辅以轻量辅助重构损复活长期未激活特征）：

$$
\mathbf{u} = \mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{enc}}, \qquad
\mathbf{z} = \operatorname{TopK}\!\bigl(\operatorname{ReLU}(\mathbf{u}),\, K\bigr), \qquad
\mathcal{L}_{\mathrm{TopK}}(\mathbf{x}) = \lVert \mathbf{x} - \hat{\mathbf{x}} \rVert_2^2
\tag{31-6}
$$

其中 $\mathbf{u}$ 为线性预激活向量，$\operatorname{TopK}(\cdot, K)$ 仅保留最大的 $K$ 个分量并将剩余 $d_{\mathrm{sae}} - K$ 个分量清零，直接将每帧活跃特征数严格锁死为 $L_0 = K$。回到刚才的 1D 口算题（$x = 10, K = 1$）：因为目标里不再有惩罚大数的 $+2z$ 项，最小化 $(z - 10)^2$ 精确解得 $z^* = \mathbf{10}$，**幅值收缩彻底清零**。

**变体三 · JumpReLU 稀疏自编码器（JumpReLU SAE）**：
Top-$K$ SAE 虽然消除了幅值收缩，却要求无论是纯静音帧还是多乐器交响高潮帧都必须不多不少恰好激活 $K$ 个特征，与真实音频复杂度高度波动的物理现实不符。**JumpReLU SAE** 为每个字典特征 $j$ 分配一个可学习的独立正门槛 $\theta_{\mathrm{jmp},j} > 0$（注意下标写为 $\theta_{\mathrm{jmp},j}$，严格避开与 RoPE 旋转角频率 $\theta_j$ 撞号），凡预激活 $u_j$ 超过门槛便原值无损放行，否则精确归零，并结合 STE 惩罚真实活跃数 $L_0$：

$$
z_j = u_j \cdot \mathbb{I}\!\bigl[u_j > \theta_{\mathrm{jmp},j}\bigr], \qquad
\mathcal{L}_{\mathrm{Jump}}(\mathbf{x}) = \lVert \mathbf{x} - \hat{\mathbf{x}} \rVert_2^2 + \lambda_0 \sum_{j=1}^{d_{\mathrm{sae}}} \mathbb{I}\!\bigl[u_j > \theta_{\mathrm{jmp},j}\bigr]
\tag{31-7}
$$

其中 $\theta_{\mathrm{jmp},j}$ 为特征 $j$ 的可学习跳变门槛，$\mathbb{I}[\cdot]$ 为示性阶跃函数，$\lambda_0$ 为 $L_0$ 稀疏权重。由于活跃特征通过门槛后不再被减去任何偏移，JumpReLU 兼具**动态自适应稀疏度**与**零幅值收缩**两大优点，是目前音频大模型可解释性实践中最具平衡性的架构之一。

**变体四 · 门控稀疏自编码器（Gated SAE）**：
另一条消除 $L_1$ 收缩耦合的路线是将编码器显式拆成两条支路——**门控支路（Gate）**只负责用 $L_1$ 稀疏约束判断“这个声学概念有没有出现”，**幅值支路（Magnitude）**共享编码方向但配独立缩放系数 $\mathbf{r}_{\mathrm{mag}}$，只受纯重构误差监督而不受 $L_1$ 压矮：

$$
\mathbf{f}_{\mathrm{gate}}(\mathbf{x}) = \mathbb{I}\!\bigl[\mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{gate}} > \mathbf{0}\bigr], \qquad
\mathbf{f}_{\mathrm{mag}}(\mathbf{x}) = \operatorname{ReLU}\!\Bigl(\exp(\mathbf{r}_{\mathrm{mag}}) \odot \mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{mag}}\Bigr), \qquad
\mathbf{z} = \mathbf{f}_{\mathrm{gate}}(\mathbf{x}) \odot \mathbf{f}_{\mathrm{mag}}(\mathbf{x})
\tag{31-8}
$$

其中 $\mathbf{f}_{\mathrm{gate}}$ 为二值开关向量，$\mathbf{f}_{\mathrm{mag}}$ 为无收缩幅值估计向量，$\mathbf{r}_{\mathrm{mag}}$ 为逐特征对数缩放参数，$\odot$ 表示逐元素哈达玛积。

运行零 GPU 内核 [`codes/kernels/g23_audiosae_sarsteer_svd.py`](../codes/kernels/g23_audiosae_sarsteer_svd.py) 即可在同一组预激活输入 $\mathbf{u} = [10.0,\ 0.5,\ -2.0]$ 上瞬间核验三类主流编码器的数值差异：

| AudioSAE 变体 | 稀疏控制机制 | 输入 `[10.0, 0.5, -2.0]` 实跑输出（`G23`） | 幅值收缩 | 动态适应帧复杂度 | 工程落地取舍 |
|---|---|---|---|---|---|
| **基础 $L_1$ SAE** | 软阈值 $\mathrm{ReLU}(u - \lambda_1)$ | **`[9.0, 0.0, 0.0]`**（$\lambda_1=1.0$） | **有（10 → 9）** | 支持 | 结构最简；干预须配 $\gamma \in [1.15, 1.25]$ 补偿收缩 |
| **Top-$K$ SAE** | 硬保留最大 $K$ 项 | **`[10.0, 0.0, 0.0]`**（$K=1$） | **零收缩** | 固定 $L_0 = K$ | 训练极稳、零死亡特征，单卡 A800 工程首选起点 |
| **JumpReLU SAE** | 独立门槛 $u_j > \theta_{\mathrm{jmp},j}$ | **`[10.0, 0.0, 0.0]`**（$\theta_{\mathrm{jmp}}=1.0$） | **零收缩** | **支持** | 兼得零收缩与自适应稀疏，需调节矩形核带宽 |
| **Gated SAE** | 门控开关 $\odot$ 独立幅值支路 | 开关与幅值解耦输出 | **零收缩** | 支持 | 推理需多一次偏置与逐元素缩放，理论解耦最清晰 |

<details data-pdf-mode="open-compact">
<summary>进阶推导（T3）：JumpReLU 矩形核直通梯度与单语义特征自动化纯度筛选</summary>

对阶跃函数 $H(u - \theta_{\mathrm{jmp}})$ 引入宽度为 $\varepsilon > 0$ 的对称矩形核函数 $K_\varepsilon(v) = \frac{1}{\varepsilon}\mathbb{I}[\lvert v \rvert < \varepsilon/2]$ 作为狄拉克 $\delta$ 函数的有限带宽平滑近似，则阶跃函数关于门槛 $\theta_{\mathrm{jmp},j}$ 的伪导数写为：

$$
\frac{\partial\, \mathbb{I}[u_j > \theta_{\mathrm{jmp},j}]}{\partial \theta_{\mathrm{jmp},j}} \approx -\frac{1}{\varepsilon}\,\mathbb{I}\!\Bigl[\lvert u_j - \theta_{\mathrm{jmp},j} \rvert < \frac{\varepsilon}{2}\Bigr], \qquad
\frac{\partial\, z_j}{\partial \theta_{\mathrm{jmp},j}} \approx -\frac{\theta_{\mathrm{jmp},j}}{\varepsilon}\,\mathbb{I}\!\Bigl[\lvert u_j - \theta_{\mathrm{jmp},j} \rvert < \frac{\varepsilon}{2}\Bigr]
$$

当预激活落在门槛附近宽度 $\varepsilon$ 的敏感带内时，重构误差与 $L_0$ 稀疏损共同推动 $\theta_{\mathrm{jmp},j}$ 自适应微调。完成字典训练后，工程上采用 **Max-Activating 自动命名与纯度筛选**：在万小时级无标注校验池上扫描每个字典原子 $j$，收集触发值最高的 Top-20 音频片段，检查它们是否一致指向同一可解释概念（如纯空调风噪、单类警笛、中文叹气声或非人声幻觉触发前兆），剔除触发片段混杂的多义残留原子，只保留单义纯度超过 `85%` 的字典特征进入线上干预清单。

</details>

---

<a name="sec-31-4"></a>

## 31.4 残差保留减法去幻觉与 `SARSteer` SVD 正交安全转向（唯一 SSOT）

拆出单义特征后，如何在推理期实施精准、可逆、零损伤正常识别的干预手术？本节作为全书唯一数学 SSOT，完整推导**残差保留减法去幻觉**与 **`SARSteer` 良性子空间 SVD 正交投影安全转向**两条核心技术路径，并与零 GPU 内核 `G23` 及微玩具 `toy17` 逐项数字对拍。

<a name="sec-31-4-1"></a>

### 31.4.1 残差保留减法去幻觉：为何必须保留 $(\mathbf{x} - \hat{\mathbf{x}})$ 与 $\gamma \in [1.15, 1.25]$

拿到一个训练好的 `AudioSAE` 后，新手极易犯下一个毁掉语音识别的错误：直接把原始层激活 $\mathbf{x}$ 替换成去掉幻觉特征后的稀疏重构结果 $\hat{\mathbf{x}} - z_{j^*}\mathbf{W}_{\mathrm{dec},:,j^*}$。问题在于，任何有限宽度的自编码器都不可能做到 `100%` 零重构误差——原始激活中始终存在一小部分未被字典完全覆盖的高频韵律、微弱辅音与个体音色细节，即**未重构残差** $\mathbf{r} = \mathbf{x} - \hat{\mathbf{x}}$。如果直接拿重构结果 $\hat{\mathbf{x}}$ 覆盖 $\mathbf{x}$，等于白白丢掉了残差 $\mathbf{r}$，哪怕目标幻觉特征 $z_{j^*} = 0$（完全干净的人声输入），干净语音 WER 也会因为重构信息损而平白上升 `1～3` 个百分点。

**残差保留减法（Residual-Preserving Subtraction）**用一行优雅的恒等变形彻底杜绝了这一误伤：先把未重构残差原封不动地加回去，只在原激活 $\mathbf{x}$ 上精准扣除带补偿系数 $\gamma$ 的目标单义幻觉方向：

$$
\tilde{\mathbf{x}} = \underbrace{(\mathbf{x} - \hat{\mathbf{x}})}_{\text{preserved residual}} + \Bigl(\hat{\mathbf{x}} - \gamma\,z_{j^*}\,\mathbf{W}_{\mathrm{dec},:,j^*}\Bigr) = \mathbf{x} - \gamma\,z_{j^*}\,\mathbf{W}_{\mathrm{dec},:,j^*}
\tag{31-9}
$$

其中 $\mathbf{x}$ 为目标因果层原始隐藏状态，$\hat{\mathbf{x}}$ 为 AudioSAE 重构值，$(\mathbf{x} - \hat{\mathbf{x}})$ 为原样保留的未重构残差，$z_{j^*} \ge 0$ 为检出的单义幻觉特征激活值，$\mathbf{W}_{\mathrm{dec},:,j^*}$ 为对应的单位解码原子，$\gamma > 0$ 为抑制强度系数。这条公式同时交付两项铁律：

1. **干净语音零重构损伤**：当输入为正常人声且幻觉特征未亮灯（$z_{j^*} = 0$）时，$\tilde{\mathbf{x}} \equiv \mathbf{x}$ 严格恒等，模型前向传播逐比特不变，干净语音 WER 纹丝不动。
2. **$\gamma \in [1.15, 1.25]$ 精准补偿 $L_1$ 收缩**：对于广泛部署的 $L_1$ AudioSAE，正如 §31.3.2 的 1D 口算所示，编码值 $z_{j^*}$ 系统性地比真实幻觉分量幅值偏矮约 `15%～20%`。如果机械取 $\gamma = 1.0$，每次都会残留约 `20%` 的幻觉尾巴；把 $\gamma$ 调至 **`[1.15, 1.25]`** 甜点区间，恰好把偏矮的系数补回真实幅值，免重训即可压降约 **`70%`** 的非人声幻觉。在 [`codes/toys/toy17_audiosae_sarsteer_defense.py`](../codes/toys/toy17_audiosae_sarsteer_defense.py) 实跑验证中，设真实幻觉投影为 `1.0`、经 $L_1$ 收缩后的读数为 `0.8`：取 $\gamma = 1.0$ 残留 `1.0 - 1.0 × 0.8 = 0.20`，而取 $\gamma = 1.25$ 精确清零 `1.0 - 1.25 × 0.8 = 0.00`！同样，在 [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../codes/recipes/r07_sarsteer_audiosae_guard_a800.py) 的默认干跑验收中，取 $\gamma = 1.20$ 将幻觉方向投影从 `2.5` 压至 `0.5`（降幅 **`80.0%`**）且干净语音残差均方误差保持精确 **`0.0`**。反之，若盲目将 $\gamma$ 拉过 **`1.8`**，过量反向减去字典方向会在隐空间里注入强烈反向伪特征，触发正常人声识别的相变崩塌（图 16-1(b) 清晰刻画了该临界拐点，`r07` 配方亦将 `gamma > 1.8` 设为硬性拦截红线）。

<a name="sec-31-4-2"></a>

### 31.4.2 `SARSteer` SVD 正交安全转向：几何直觉、零跳步推导与 3D 勾股口算

除了消除非人声幻觉，推理期激活转向（Activation Steering）还被广泛用于语音安全护栏——在隐藏层直接叠加一个“安全拒答方向” $\mathbf{v}_{\mathrm{ref}}$，就能在零微调成本下拦截音频越狱攻击。然而朴素做法在真实语音业务里立刻引发惨重误杀：原始拒答方向 $\mathbf{v}_{\mathrm{ref}}$ 往往是从“恶意音频均值减去普通安全音频均值”求得的，它不仅携带“拒绝有害请求”的成分，还严重混杂了“紧急语气、高音量、警报背景、医疗/法律专业词汇”等声学方向。一旦直接执行 $\mathbf{h}' = \mathbf{h} + \eta\,\mathbf{v}_{\mathrm{ref}}$，遇到用户焦急拨打急救电话或汇报工厂险情，模型便会把救命语音误判成高危内容强行拒答。

**外行必破的几何核心问题**：既然原始拒答向量误伤良性语音，为什么不能简单减去“良性语音的均值向量”了事，而非要对一整批良性语音做奇异值分解（SVD）抽出正交基 $\mathbf{Q}_{\mathrm{safe}}$ 呢？

原因在于高维几何结构：**所有正常的医疗急救、安防排障、日常对话和新闻播报语音，在 $d$ 维残差空间中绝不是挤在一起的一个孤立点，而是铺展开来的一整片 $r$ 维“安全地面”（Benign Subspace）**。如果只减去一个均值向量，顶多保证拒答箭头与安全地面的中心点垂直，箭头仍会以倾斜角度扎进安全地面的四周边缘，继续把急诊、警报声等边缘良性语音推向拒答区。**`SARSteer`（Safe-Ablated Refusal Steering）**（Lin et al., 2025，`arXiv:2510.17633`）的精髓，就是先把这片“安全地面”完整张成一组标准正交基，再用正交投影把拒答箭头垂直掰到安全地面的法线上！

![图 16-4（PF-54a）：SARSteer 良性子空间 SVD 正交消融安全转向架构原图（CC BY 4.0，源自 Lin et al., arXiv:2510.17633 Fig. 3）](../figures/papers/tier1/PF-54a.png)

*图 16-4（PF-54a）源自 Lin 等人（`arXiv:2510.17633`，Fig. 3，CC BY 4.0），展示 `SARSteer` 的两步正交安全转向流程：原图 Step 1 以“有害音频叠加拒答文本前缀减有害音频”提取初始拒答方向（$\hat{v}^l \leftarrow \mu_{\mathrm{harm\text{-}tr}}^l - \mu_{\mathrm{harm}}^l$），Step 2 再经良性安全子空间正交消融得到零漂移转向向量，在不损正常语音响应的前提下稳固拦截越狱攻击。*

下面严格按零跳步方式写全 `SARSteer` 的三步数学构造（唯一 SSOT，与 [`codes/kernels/g23_audiosae_sarsteer_svd.py`](../codes/kernels/g23_audiosae_sarsteer_svd.py) 逐行一致）：

**第一步 · 经济 SVD 提取 `95%` 方差良性安全子空间正交基 $\mathbf{Q}_{\mathrm{safe}}$**：收集 $N_{\mathrm{safe}}$ 条涵盖日常对话、医疗求助、高噪应急与含敏良性语境的语音样本，提取其在目标因果层的激活矩阵 $\mathbf{H}_{\mathrm{safe}} \in \mathbb{R}^{N_{\mathrm{safe}} \times d}$，执行经济奇异值分解 $\mathbf{H}_{\mathrm{safe}} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$，选取累计解释方差达到阈值 $\rho_{\mathrm{var}}$（典型取 `95%`）的前 $r$ 个右奇异向量组成列标准正交矩阵 $\mathbf{Q}_{\mathrm{safe}}$：

$$
\mathbf{H}_{\mathrm{safe}} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top, \qquad
r = \min\Biggl\{k : \frac{\sum_{i=1}^{k} \sigma_i^2}{\sum_{i=1}^{m} \sigma_i^2} \ge \rho_{\mathrm{var}}\Biggr\}, \qquad
\mathbf{Q}_{\mathrm{safe}} = \mathbf{V}_{:, 1:r} \in \mathbb{R}^{d \times r}, \qquad
\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{Q}_{\mathrm{safe}} = \mathbf{I}_r
\tag{31-10}
$$

其中 $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_m \ge 0$ 为 $\mathbf{H}_{\mathrm{safe}}$ 的奇异值，$\rho_{\mathrm{var}} \in (0, 1)$ 为目标累计方差占比（如 `0.95`），$r$ 为良性安全子空间的有效秩，$\mathbf{Q}_{\mathrm{safe}}$ 的 $r$ 个列向量两两正交且模长为 `1`。

**第二步 · 构造正交补投影矩阵 $\mathbf{P}_\perp$ 并垂直掰正拒答向量**：将原始拒答向量 $\mathbf{v}_{\mathrm{ref}} \in \mathbb{R}^d$ 在安全地面 $\mathbf{Q}_{\mathrm{safe}}$ 上的全部平行影子 $\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_{\mathrm{ref}}$ 一次性剥除，留下严格垂直于安全地面的正交分量并做单位化：

$$
\mathbf{P}_\perp = \mathbf{I}_d - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top, \qquad
\mathbf{v}_\perp = \frac{\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}}{\lVert \mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}} \rVert_2}
\tag{31-11}
$$

其中 $\mathbf{P}_\perp \in \mathbb{R}^{d \times d}$ 为良性子空间的正交补投影算子（满足对称幂等性 $\mathbf{P}_\perp^\top = \mathbf{P}_\perp$ 与 $\mathbf{P}_\perp^2 = \mathbf{P}_\perp$），$\mathbf{v}_\perp$ 为单位化后的安全正交转向向量。

**第三步 · 在线激活转向与良性子空间严格零漂移验证**：推理期对目标层隐态执行加性转向 $\mathbf{h}' = \mathbf{h} + \eta\,\mathbf{v}_\perp$（$\eta$ 为转向步长）。先验算正交基与 $\mathbf{v}_\perp$ 的内积：

$$
\begin{aligned}
\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_\perp
&= \frac{\mathbf{Q}_{\mathrm{safe}}^\top \bigl(\mathbf{I}_d - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\bigr)\mathbf{v}_{\mathrm{ref}}}{\lVert \mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}} \rVert_2}
= \frac{\bigl(\mathbf{Q}_{\mathrm{safe}}^\top - \mathbf{I}_r \mathbf{Q}_{\mathrm{safe}}^\top\bigr)\mathbf{v}_{\mathrm{ref}}}{\lVert \mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}} \rVert_2} = \mathbf{0}, \\
\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{h}'
&= \mathbf{Q}_{\mathrm{safe}}^\top \bigl(\mathbf{h} + \eta\,\mathbf{v}_\perp\bigr)
= \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{h} + \eta\,\underbrace{\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_\perp}_{=\,\mathbf{0}}
\equiv \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{h}
\end{aligned}
\tag{31-12}
$$

其中 $\mathbf{h}$ 与 $\mathbf{h}'$ 分别为转向前后目标层隐藏状态，$\eta$ 为控制安全强度的标量步长。上述展开清晰地证明：**无论安全转向强度 $\eta$ 调得多大，隐状态在整片良性安全子空间 $\mathbf{Q}_{\mathrm{safe}}$ 内的全部 $r$ 维坐标都保持精确零漂移**！

**20 秒 3D 勾股数口算**：设三维隐空间中良性语音安全轴为 $x$ 轴，即 $\mathbf{Q}_{\mathrm{safe}} = \mathbf{q}_1 = [1,\ 0,\ 0]^\top$，原始拒答方向倾斜地指在 $\mathbf{v}_{\mathrm{ref}} = [0.8,\ 0.6,\ 0]^\top$（满足勾股数 $0.8^2 + 0.6^2 = 1$）。若不消融直接沿 $\mathbf{v}_{\mathrm{ref}}$ 转向，在良性轴上会制造高达 `0.8` 的巨大分量污染（`toy17` 中朴素消融直接把良性紧急语音压扁至仅剩 `22%` 余量）。按式 `(16-11)` 分三步心算：先求在安全轴上的投影影子 $(\mathbf{q}_1^\top \mathbf{v}_{\mathrm{ref}})\mathbf{q}_1 = [0.8,\ 0,\ 0]^\top$；再减去影子得正交残余 $[0,\ 0.6,\ 0]^\top$；最后除以模长 `0.6` 单位化，得到精确正交转向向量 **$\mathbf{v}_\perp = [0,\ 1,\ 0]^\top$**——与良性语音的内积瞬间归零，同时完整保住了沿 $y$ 轴的 `0.6` 原始拦截力！

**`G23` 与 `r07` 高维实跑对拍**：在 [`codes/kernels/g23_audiosae_sarsteer_svd.py`](../codes/kernels/g23_audiosae_sarsteer_svd.py) 中，除了 3D 勾股数精确验证 `[0.8, 0.6, 0] → [0.0, 1.0, 0.0]` 外，进一步在 $d = 64$、良性子空间秩 $r = 12$ 的高维矩阵上采用两遍修正 Gram-Schmidt 重正交校验，实测正交误差 $\lVert \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_\perp \rVert_\infty < 10^{-12}$（双精度浮点 `1 ulp` 机器零）、在 $\eta = 1.5$ 下良性子空间最大漂移 $< 10^{-12}$（双精度浮点 `2 ulp` 机器零）。在 [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../codes/recipes/r07_sarsteer_audiosae_guard_a800.py) 的 $d = 64, r = 16$ 干跑验证中，未正交前良性子空间漂移高达 `0.3838`，经 SVD 正交投影后降至 $< 10^{-12}$（双精度浮点 `3 ulp` 机器零）。

<a name="sec-31-4-3"></a>

### 31.4.3 听觉聚焦转向与正交干预的统一视角

潜空间转向不仅能做“减法去幻觉”和“正交防误拒”，还能反向执行“加法拉回注意力”。在 **`Steering Where to Listen`**（Lin & Lee, 2026，`arXiv:2606.11400`）与因果子空间分析（Maghsoudi et al., 2026，`arXiv:2602.01247`）中，研究者通过对比“模型真正盯住音频关键片段并答对”与“模型忽略音频、仅靠文本先验猜错”两组前向激活，抽取出**听觉聚焦方向** $\mathbf{v}_{\mathrm{listen}}$，并在思考中层的声学检索头输出端注入加性偏移 $\mathbf{h}' = \mathbf{h} + \eta_{\mathrm{aud}}\,\mathbf{v}_{\mathrm{listen}}$。这一机制与第 15 章的对称 RoPE 注意力重注入高度互补：当模型因长思考链或强诱导文本而即将发生“中途覆写”时，正交校准后的听觉聚焦向量能以零重训开销把注意力重新拽回真实声学证据，同时借由良性语法子空间投影保护，避免破坏语言输出的流畅度。

<details data-pdf-mode="open-compact">
<summary>进阶证明（T3）：SARSteer 正交投影的拉格朗日最优性与听觉聚焦转向拓展</summary>

在所有与良性安全子空间正交的单位向量集合 $\{\mathbf{v} \in \mathbb{R}^d : \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v} = \mathbf{0},\ \lVert \mathbf{v} \rVert_2 = 1\}$ 中，寻找与原始拒答向量 $\mathbf{v}_{\mathrm{ref}}$ 夹角最小（即余弦内积 $\mathbf{v}^\top \mathbf{v}_{\mathrm{ref}}$ 最大）的最优方向。写出拉格朗日函数：

$$
\mathcal{J}(\mathbf{v}, \boldsymbol{\mu}, \nu) = \mathbf{v}^\top \mathbf{v}_{\mathrm{ref}} - \boldsymbol{\mu}^\top \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v} - \frac{\nu}{2}\bigl(\mathbf{v}^\top \mathbf{v} - 1\bigr)
$$

对 $\mathbf{v}$ 求梯度置零得 $\nu \mathbf{v} = \mathbf{v}_{\mathrm{ref}} - \mathbf{Q}_{\mathrm{safe}}\boldsymbol{\mu}$。左乘 $\mathbf{Q}_{\mathrm{safe}}^\top$ 并代入正交约束 $\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v} = \mathbf{0}$ 与 $\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{Q}_{\mathrm{safe}} = \mathbf{I}_r$，解出 $\boldsymbol{\mu} = \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_{\mathrm{ref}}$，从而唯一最优解正是式 `(16-11)` 的单位化正交补投影 $\mathbf{v}_\perp = \mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}} / \lVert \mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}} \rVert_2$。

除安全护栏外，同一套潜空间转向思想还可反向用于**增强听觉聚焦（Steering Where to Listen）**（Lin & Lee, 2026，`arXiv:2606.11400`）与因果子空间解耦（Maghsoudi et al., 2026，`arXiv:2602.01247`）：提取“全音频正确聚焦态”减去“音频失明文本猜测态”的差值方向，在思考中层向声学检索头注入该聚焦向量，同样能以零微调代价显著拉回被强文本先验劫持的注意力权重。

</details>

> **失效边界**：当原始拒答向量几乎完全落在良性安全子空间内部（保留范数比 $\lVert \mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}} \rVert_2 / \lVert \mathbf{v}_{\mathrm{ref}} \rVert_2 < 0.1$）时，强行单位化会放大数值噪声并丧失安全拦截力；此时说明所选层尚未将“良性紧急语气”与“恶意越狱意图”线性分离，应换到更高层因果枢纽或收紧良性校准集的秩 $r$。

---

<a name="sec-31-5"></a>

## 31.5 生产级四步免重训前向 Hook 手术 SOP 与实战验收

将探针、因果修补、`AudioSAE` 与 `SARSteer` 落地到真实推理服务时，最忌讳跳步盲调。一套经工业生产验证的免重训干预闭环严格分为四个串联阶段，并在每步设置可量化的放行门禁。

![图 16-5（16-SVG-1）：音频大模型机械可解释性四步免重训前向 Hook 手术与 SARSteer 正交转向闭环](../figures/svg/svg_v3_v2_10_audiosae_sarsteer_4steps.svg)

*图 16-5（16-SVG-1）概览了生产级四步免重训微创手术闭环：从选择性探针初筛与因果激活修补定层，到 AudioSAE 字典定位亮灯特征，再到挂载 `register_forward_hook` 执行残差保留减法与 `SARSteer` 90° 正交转向并过双向回归门禁。*

<a name="sec-31-5-1"></a>

### 31.5.1 四步线上微创手术标准作业程序（SOP）

1. **步骤一 · 选择性探针与 `LatentLens` 初筛异常层**：在 `500～1,000` 条最小对照样本（如干净人声 vs 空调底噪幻觉、良性急救 vs 越狱音频）上提取各层隐态，用岭回归探针过滤掉低选择性伪高分层（$S_{\mathrm{sel}} < 0.25$），并用 `LatentLens` 标出“中间层听对、深层发生先验覆写”的转折窗口（通常落在 Thinker 中部 `40%～70%` 层段）。
2. **步骤二 · 因果激活修补精准定层**：仅在初筛出的 `4～6` 个候选层上执行前向激活修补，计算单层边际因果写入 $\Delta\mathrm{IE}(l)$，锁定贡献最大的 `1～2` 个因果枢纽层作为唯一手术挂载点。
3. **步骤三 · `AudioSAE` 挂钩定位单义特征与构造 $\mathbf{Q}_{\mathrm{safe}}$**：在因果枢纽层加载预训练过完备 Top-$K$ 或 JumpReLU `AudioSAE`（扩张比 `8×`），扫描触发样本定位单义纯度 `> 85%` 的幻觉原子 $j^*$；同时在覆盖急救、高噪与日常场景的良性校准集上运行经济 SVD 提取 `95%` 累计方差正交基 $\mathbf{Q}_{\mathrm{safe}}$ 并离线预算出单位正交转向向量 $\mathbf{v}_\perp$。在单卡 `NVIDIA A800-80GB`（`sm_80 / BF16`）上按 [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../codes/recipes/r07_sarsteer_audiosae_guard_a800.py) 实算：以 `d_model = 1280`、`8×` 扩张（`10,240` 字典特征）为例，外挂整套 `AudioSAE` 权重仅占 **`0.0488 GiB`** 推理显存（约 `50 MiB`），全量训练总显存也仅 **`2.24 GiB`**，对吞吐几乎零影响。
4. **步骤四 · 挂载 `register_forward_hook` 与双向回归验收**：在不修改任何主干权重的条件下，注册轻量前向 Hook 同步完成残差保留去幻觉（严格锁在 $\gamma \in [1.15, 1.25]$，硬拦截 $\gamma > 1.8$）与 `SARSteer` 正交转向（$\eta$ 经验证集帕累托扫描确定）。上线前必须通过**四维双向回归门禁**：① 干净语音测试集 $\lvert\Delta\mathrm{WER}\rvert \le 0.1\ \mathrm{pp}$；② 良性紧急/含敏语音误拒率增量为 `0%`；③ 非人声底噪幻觉率下降 `>= 60%～70%`；④ 对抗越狱攻击拦截率显著抬升。

下方给出 `<= 28` 行的极简 PyTorch 前向 Hook 手术骨架，直观展示如何把式 `(16-9)` 与式 `(16-12)` 无缝织入任意开源全模态 Thinker（完整可运行的 CPU 干跑校验与 A800 训练/挂钩脚本已落盘于 [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../codes/recipes/r07_sarsteer_audiosae_guard_a800.py)，更多部署配参细节见 Layer 2 源码手册 `HB-02`）：

```python
import torch

def attach_audiosae_sarsteer_hook(
    layer_module, w_enc, b_enc, b_dec, d_halluc, v_perp,
    halluc_idx: int, gamma: float = 1.20, eta: float = 0.80,
):
    """Zero-retrain forward hook: residual-preserving AudioSAE + SARSteer."""
    assert 0.0 <= gamma <= 1.8, "Guardrail: gamma > 1.8 degrades clean WER"
    d_atom = d_halluc / d_halluc.norm(p=2).clamp_min(1e-12)
    v_unit = v_perp / v_perp.norm(p=2).clamp_min(1e-12)

    def _hook(_module, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        # 1. AudioSAE sparse activation & residual-preserving hallucination suppression
        pre = (h - b_dec) @ w_enc + b_enc
        z_j = torch.relu(pre[..., halluc_idx : halluc_idx + 1])
        h_clean = h - gamma * z_j * d_atom
        # 2. SARSteer orthogonal safety shift (zero drift inside Q_safe)
        h_out = h_clean + eta * v_unit
        return (h_out, *output[1:]) if isinstance(output, tuple) else h_out

    return layer_module.register_forward_hook(_hook)
```

为了方便工程团队在单卡 `NVIDIA A800-80GB`（`sm_80 / CUDA 12.4 / BF16`）环境下直接对标上线标准，下表汇总了 `r07` 配方实跑核验的资源开销与四维双向回归放行门禁：

| 验收维度 | 关键考核指标 | 推荐放行门槛 | `r07` 干跑实测锚点（`d=1280, 8×`） |
|---|---|---|---|
| **推理资源增量** | 外挂 `AudioSAE` 权重显存与单层前向开销 | `< 100 MiB` / `< 1%` 延迟 | `26.23M` 参数，仅增 **`0.0488 GiB`**（`~50 MiB`） |
| **离线训练成本** | 单卡 BF16 字典训练总显存（含优化器状态） | 单卡 `A800-80GB` 轻松容纳 | 总显存仅 **`2.24 GiB`**（无需多卡并行） |
| **负向病灶压制** | 非人声底噪幻觉降幅 / 越狱攻击拦截增益 | 幻觉降幅 `>= 60%～70%` | `gamma = 1.20` 处幻觉投影降 **`80.0%`**（`2.5 → 0.5`） |
| **正向无损保真** | 干净语音 $\lvert\Delta\mathrm{WER}\rvert$ 与良性急救子空间漂移 | $\lvert\Delta\mathrm{WER}\rvert \le 0.1\ \mathrm{pp}$ / 漂移 `< 1e-10` | 干净残差 MSE **`0.0`**；良性漂移 **$< 10^{-12}$**（双精度浮点机器零） |
| **防过转向红线** | 补偿强度 $\gamma$ 硬上限保护 | 严格阻断 $\gamma > 1.8$ | 传入 `--gamma > 1.8` 自动触发 fail-closed 退出 |

<a name="sec-31-5-2"></a>

### 31.5.2 交互微模拟器、`toy17` 与 `G23` 动手实战

展开下方内嵌交互微模拟器 **Sim-17**，切换至 `SARSteer` 干预对比轨道并拖动转向强度参数，亲眼观察适度干预如何纠正文本先验误判，以及过度转向（超过安全阈值）如何反噬正常样本：

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?embed=1" data-sim-title="Sim-17 真核实验室：文本偏置反讽反转与 SARSteer 干预强度权衡台">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-17 真核实验室——文本偏置反讽反转与 SARSteer 干预强度权衡台
      <span class="sim-embed-sub">按需加载 · 对比无转向与 SARSteer 转向曲线，调节转向强度体验甜点带与过转向警戒区</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **动手剧本（[Sim-17 全屏](../assets/readme/lab/sim17_audio_reasoning_sarcasm.html)、[Sim-13 安全延伸](../assets/readme/lab/sim13_watermark_privacy.html)、`toy17`、`G23` 与 `r07`）**
>
> 1. **运行 10 秒听觉微玩具 `toy17`**：执行 `.venv/bin/python scripts/omni_lab.py toy 17`（支持 `--break naive_ablation` 与 `--verify`），亲耳对比 `-18 dBFS` 共享增益导出的三段音频——干净紧急中文人声（`01_benign_emergency_clean.wav`）、未正交消融沿 `[0.8, 0.6, 0]` 误伤致残余 `22%` 音量的崩塌版（`02_break_naive_ablation_muted.wav`），以及 `SARSteer` 正交投影 `[0, 1, 0]` 100% 保留紧急语音的修复版（`03_ok_sarsteer_orthogonal.wav`）。
> 2. **复现 `G23` 纯 NumPy 核**：执行 `.venv/bin/python codes/kernels/g23_audiosae_sarsteer_svd.py`，一键核对 $L_1$ 收缩 `10.0 → 9.0` vs Top-1 / JumpReLU 零收缩 `10.0`、3D 勾股锚点 `[0.0, 1.0, 0.0]`，以及 $d=64, r=12$ 高维正交误差与良性漂移均达到机器精度级（$< 10^{-12}$，双精度浮点 `1–2 ulp` 以内）。
> 3. **体验 `r07` A800 配方干跑与失败拦截**：先执行 `.venv/bin/python codes/recipes/r07_sarsteer_audiosae_guard_a800.py --mode dry-run` 查看 `0.0488 GiB` Hook 显存账本与 `80.0%` 幻觉压降，再传入 `--gamma 2.0` 亲验 fail-closed 安全红线如何自动拦截过转向风险；安全水印与说话人隐私防护的延伸交互可打开 [Sim-13](../assets/readme/lab/sim13_watermark_privacy.html) 衔接卷五。

<a name="sec-31-5-3"></a>

### 31.5.3 全章核心机制可证伪失效边界总表

| 核心机制 | 一句话可证伪失效边界 | 工程替代或补救手段 |
|---|---|---|
| **无控制任务的强 MLP 探针** | 探针在随机重排标签上仍背出 `74%` 准确率（选择性 $S_{\mathrm{sel}}$ 仅 `12%`），制造表征假象 | 改用中心化岭回归线性探针并强制汇报净选择性 $S_{\mathrm{sel}} = \mathrm{Acc}_{\mathrm{task}} - \mathrm{Acc}_{\mathrm{ctrl}}$ |
| **仅凭探针高分层直接动手术** | 高相关层未必被后续层读取（$\Delta\mathrm{IE}(l) \approx 0$），干预毫无因果效果或错伤浅层声学 | 必须先执行因果激活修补锁定 $\Delta\mathrm{IE}(l)$ 峰值层再挂 SAE / 转向 Hook |
| **直接清零异常多义神经元** | 多义叠加使同一神经元兼管警笛与清擦音 `/s/`，暴力置零导致正常人声 WER 剧烈恶化 | 用 `8×–16×` 过完备 `AudioSAE` 拆出单义字典原子后再行定向干预 |
| **直接用重构 $\hat{\mathbf{x}}$ 替代原激活 $\mathbf{x}$** | 丢弃未重构残差 $(\mathbf{x} - \hat{\mathbf{x}})$，即便干净语音幻觉特征为零也会引入 `1～3 pp` WER 损失 | 严格使用残差保留减法 $\tilde{\mathbf{x}} = \mathbf{x} - \gamma z_{j^*} \mathbf{W}_{\mathrm{dec},:,j^*}$ |
| **$L_1$ SAE 设 $\gamma = 1.0$ 或 $\gamma > 1.8$** | $\gamma = 1.0$ 因 $L_1$ 收缩残留约 `20%` 幻觉尾巴；$\gamma > 1.8$ 注入反向伪特征引发识别相变崩塌 | $L_1$ SAE 锁甜点 $\gamma \in [1.15, 1.25]$，或改用零收缩 Top-$K$ / JumpReLU SAE |
| **仅减良性均值向量做安全转向** | 良性语音铺成 $r$ 维子空间而非孤立点，仅减均值仍会误杀边缘急诊与高噪正常语音 | 用经济 SVD 抽 `95%` 累计方差正交基 $\mathbf{Q}_{\mathrm{safe}}$，按 $\mathbf{P}_\perp$ 做严格正交消融 |

> **卷二收官接力棒 → 卷三第 17 章**：至此，《卷二 · 通用音频理解、副语言、全模态主干架构、声学推理与可解释性》全部收官——从通用声景与副语言情感出发，穿过全模态 Thinker 主干构造与 15 大主流旗舰架构，再到第 15 章的声学慢思考、工具回听与小时级记忆，最终在本章打开黑盒完成了免重训单义去幻觉与正交安全转向。现在全模态大脑已经足够聪明且透明，接下来的《卷三 · 神经音频编解码、流式发声、原生全双工交互与实时服务工程》将从第 17 章起把焦点转向“精准开口与毫秒级双向对话”——拆解如何把连续声音压缩为极低码率离散码本、如何消除流式拼接咔哒声与发声暴露偏差，以及如何打造百毫秒级可随时插话的全双工实时语音系统。

<a name="sec-31-5-4"></a>

### 31.5.4 本章核心练习题干（E16-01 ～ E16-08 与 CAP-16）

> 以下为本章 8 道核心练习题干与 1 道系统设计大题题干，分步解析与非循环数值断言物理隔离于独立习题卷及 [`codes/kernels/g23_audiosae_sarsteer_svd.py`](../codes/kernels/g23_audiosae_sarsteer_svd.py) 零 GPU 教学核。

<div id="q-e16-01"></div>

1. **`E16-01`（U 形重现与选择性探针防伪）**：解释为何自监督语音编码器在中层出现说话人可分度骤降而在深层重新抬升；若某层 MLP 探针真实任务准确率 `88%`、随机控制标签准确率 `76%`，岭回归线性探针真实准确率 `79%`、随机控制准确率 `26%`，依据式 `(16-2)` 计算两者的净选择性 $S_{\mathrm{sel}}$ 并判断哪项结果更具可信度。

<div id="q-e16-02"></div>

2. **`E16-02`（`Logit Lens` 覆写现场与四类注意力头）**：结合式 `(16-3)` 说明如何通过追踪 $d_{\mathrm{KL}}^{(l)}$ 与目标声学词排名，区分“前端根本没听见警笛”与“中层听见了但深层被文本先验劫持”两种截然不同的幻觉病因，并指明对应的四类功能注意力头角色。

<div id="q-e16-03"></div>

3. **`E16-03`（因果激活修补与单层边际写入）**：设干净前向对数几率差 $m_{\mathrm{clean}} = +4.0$，受损前向 $m_{\mathrm{corrupt}} = -2.0$，逐层修补测得 $m_{\mathrm{patch}}^{(10)} = -1.4$、$m_{\mathrm{patch}}^{(11)} = -0.8$、$m_{\mathrm{patch}}^{(12)} = +2.8$、$m_{\mathrm{patch}}^{(13)} = +3.1$。依据式 `(16-4)` 手算四层的 $\mathrm{IE}(l)$、$\mathrm{IE}_{\mathrm{norm}}(l)$ 与 $\Delta\mathrm{IE}(l)$，指出因果枢纽层。

<div id="q-e16-04"></div>

4. **`E16-04`（基础 $L_1$ SAE 解码列单位化与 1D 幅值收缩证明）**：证明若去掉式 `(16-5)` 中的约束 $\lVert \mathbf{W}_{\mathrm{dec},:,j} \rVert_2 = 1$，可将任意非零稀疏解的 $L_1$ 惩罚项任意压小而不改变重构误差；再对 1D 输入 $x = 10$ 分别手算 $L_1$ 惩罚与 Top-1 / JumpReLU（$\theta_{\mathrm{jmp}} = 1.0$）的最优激活值。（核验：`g23_audiosae_sarsteer_svd.py::audiosae_encode`）

<div id="q-e16-05"></div>

5. **`E16-05`（STE 前置直觉与四类 SAE 变体取舍）**：结合三行 STE 微盒说明为何 JumpReLU 在反向传播时须借助有限宽矩形核替代阶跃导数；对照 $L_1$、Top-$K$、JumpReLU 与 Gated 四变体，为“静音占比高达 `55%` 的长会议流”选择最合适的 SAE 变体并阐述理由。

<div id="q-e16-06"></div>

6. **`E16-06`（残差保留减法与 $\gamma$ 补偿界算例）**：证明式 `(16-9)` 在 $z_{j^*} = 0$ 时严格保持 $\tilde{\mathbf{x}} \equiv \mathbf{x}$；若某 $L_1$ SAE 将真实幅值为 `1.0` 的幻觉原子压矮为 `0.8`，分别计算 $\gamma = 1.0$、$\gamma = 1.25$ 与 $\gamma = 2.0$ 干预后的残余幻觉分量，并解释为何 `r07` 将 $\gamma > 1.8$ 设为拦截红线。（核验：`toy17_audiosae_sarsteer_defense.py --verify`）

<div id="q-e16-07"></div>

7. **`E16-07`（`SARSteer` 3D 勾股手算与零漂移验证）**：给定安全子空间正交基 $\mathbf{Q}_{\mathrm{safe}} = [1,\ 0,\ 0]^\top$ 与原始拒答方向 $\mathbf{v}_{\mathrm{ref}} = [0.8,\ 0.6,\ 0]^\top$，按式 `(16-11)` 与 `(16-12)` 手算正交投影矩阵 $\mathbf{P}_\perp$、单位化正交转向向量 $\mathbf{v}_\perp$，并验证对任意良性点 $\mathbf{h} = [a,\ 0,\ 0]^\top$ 施加 $\mathbf{h}' = \mathbf{h} + \eta\,\mathbf{v}_\perp$ 后其在安全轴上的坐标漂移精确为零。（核验：`g23_audiosae_sarsteer_svd.py::sarsteer_orthogonal_projection`）

<div id="q-e16-08"></div>

8. **`E16-08`（单卡 A800 Hook 显存估算与双向验收）**：参考 `r07_sarsteer_audiosae_guard_a800.py`，估算将 `8×` 扩张的 `AudioSAE` 挂在 `d_model = 2048` 的 Thinker 单层上所需的 BF16 推理权重显存（单位 `MiB`），并列出上线前必须通过的四维双向回归验收指标。

<div id="cap-16"></div>

- **系统设计大题 `CAP-16`（线上非人声幻觉与急救误拒的免重训联合微创方案）**：某智能客服与应急热线全模态语音系统（单卡 `NVIDIA A800-80GB`，`BF16` 推理）同时暴露两项线上故障：① 夜间静默与空调低频底噪下每百次通话触发 `11` 次凭空转写幻觉；② 引入通用安全对齐后，真实紧急医疗求助音频的误拒率飙升至 `14%`。请基于本章四步 SOP 设计一套**零主干重训**的前向 Hook 联合治理方案，涵盖：对照校准集构建、选择性探针与因果激活修补定层流程、`AudioSAE` 变体与 $\gamma$ 选择、`SARSteer` 良性急救子空间秩 $r$ 标定、推理显存与延迟增量核算，以及上线双向灰度回滚门禁。

---

## 延伸阅读与核心文献

1. **语音编码器层级探针与表征演化**：Pasad, A. et al. (2021), *Layer-Wise Analysis of a Self-Supervised Speech Representation Model* (`arXiv:2107.04734`); Ma, Z. et al. (2025), *LoRA-Whisper SER Interpretability* (`arXiv:2509.08454`); Maghsoudi, S. et al. (2026), *Causal Subspaces in Brain-to-Speech Models* (`arXiv:2602.01247`).
2. **多模态中间层词表透视与注意力机制解析**：Krojer, B. et al. (2026), *LatentLens* (`arXiv:2602.00462`); Sun, Y. et al. (2026), *From Attention to Semantics* (`arXiv:2611.25789`).
3. **音频稀疏自编码器（`AudioSAE`）与免重训表征去幻觉**：Mariotte, T. et al. (2025), *Audio Foundation Model Sparse Autoencoders* (`arXiv:2509.24793`); Aparin, A. et al. (2026), *AudioSAE: Towards Understanding of Audio-Processing Models with Sparse AutoEncoders* (EACL 2026, `arXiv:2602.05027`); Aparin, A. et al. (2026), *Whisper Activation Steering via Sparse Autoencoders* (`arXiv:2606.07473`); Pluth, S. et al. (2026), *Whisper Sparse Autoencoders* (`arXiv:2605.12225`).
4. **正交安全转向（`SARSteer`）与听觉聚焦干预**：Lin, C.-Y. et al. (2025), *SARSteer: Safeguarding Large Audio-Language Models via Safe-Ablated Refusal Steering* (`arXiv:2510.17633`); Lin, C.-Y. & Lee, H.-y. (2026), *Steering Where to Listen* (`arXiv:2606.11400`).
