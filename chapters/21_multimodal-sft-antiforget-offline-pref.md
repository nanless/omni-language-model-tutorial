# 第 21 章 · 多模态监督微调（SFT）、防语音税隔离与离线偏好优化

🌐 **简体中文** ｜ [English](../chapters_en/21_multimodal-sft-antiforget-offline-pref.md)

> **卷四后训练承接定位与阅读导航**：第 23 章交付了一颗经过双轨清洗、无跨样本串话打包且由半数纯文本回放护航的全模态预训练底座。然而，预训练模型刚走出阶段 2 时既不会遵守复杂口语工具协议，也极易在业务微调中被几百步音频梯度冲垮原生智力。本章严格遵循 Thinker 优先路线，系统展开“语音税”根治与 500 条小样本防遗忘阶梯（§21.1）、`G34` 参数高效微调 LoRA 与模态隔离 MoLoRA 路由（§21.2）、多模态指令黄金配比与 `labels = -100` 致命误解彻底澄清（§21.3）、单卡 `1×A800`（`80 GiB` 显存，`sm_80`）四账闭合算账与 `R01 / R02` 配方对拍（§21.4）、四大离线偏好算法 `DPO / ORPO / SimPO / KTO` 完整推导与分布漂移边界（§21.5），以及严格控制在极简篇幅内的 Talker 侧声学微调边界专栏（§21.6）。
>
> - **双人群分流（`Skip-to-Delta`）**：熟悉纯文本 LoRA 与基础 DPO/SimPO 公式的工程师，可速览 §21.1.1 的小样本阶梯后直奔 §21.2.2 的 MoLoRA 路由与 `G34` 破冰对拍、§21.3.2 的 `labels = -100` Forward/Backward 隔离机理与 `<|audio_pad|>` 变聋陷阱，以及 §21.4 的 `1×A800` `27.1–33.7 GiB` 四账对拍；手里仅有数百条业务客服录音准备立刻动手的团队，建议先读 §21.1.1 与 §21.7 的五分钟排障清单。
> - **前置自检（3 问）**：① 为什么全参解冻续训通常需要维持约 `50%` 纯文本回放来稳住双模态调和均值高原（[第 23 章 §23.2.3](20_data-pipelines-scaling-omni-pretraining.md#sec-20-2-3)）？② `cu_seqlens` 块对角掩码如何阻断变长打包中的跨样本注意力串话（[第 23 章 §23.3.1](20_data-pipelines-scaling-omni-pretraining.md#sec-20-3-1)）？③ 为什么单卡 `1×A800-80GB (sm_80)` 训练必须守住 `BF16` 混合精度加 FP32 主权重？
> - **时间预算**：速览语音税防线、`labels = -100` 澄清与单卡显存账 **25 分钟** ｜ 完整精读 MoLoRA 与四大离线偏好推导 **75 分钟** ｜ 实跑 `G34`、`R01 / R02` 与 `Sim-09 / Sim-21` **35 分钟**。
> - **代码核、配方与交互联动**：内置纯 NumPy 教学核 [`g34_lora_molora_routing.py`](../codes/kernels/g34_lora_molora_routing.py)（`G34`）与两条单卡 A800 实跑配方 [`r01_whisper_lora_sft_a800.py`](../codes/recipes/r01_whisper_lora_sft_a800.py)（`R01`）、[`r02_qwen_omni_thinker_sft_a800.py`](../codes/recipes/r02_qwen_omni_thinker_sft_a800.py)（`R02`），联动离线交互实验室 [Sim-21 变长打包与标签掩码沙盒](../assets/readme/lab/sim21_token_packing_mask_formats.html?tab=labels) 与 [Sim-09 多域混合与离线偏好实验室](../assets/readme/lab/sim09_data_mix_replay.html?tab=dpo)。

同一颗经过千亿文本锤炼的 `LLaMA-3.1-8B` 语言底座，在接入音频编码器并做完常规语音指令微调后，常常出现令人大跌眼镜的智力滑坡：在 **`VoiceBench`（`arXiv:2410.17196`）** 评测中，`LLaMA-Omni` 的指令遵循指标 `IFEval` 从纯文本的 `69.53` 暴跌至 `14.87`（净降 **`-54.66 pp`**），安全拒答指标 `AdvBench` 从 `98.08` 跌至 `11.35`（净降 **`-86.73 pp`**）；在 **`VERA`（`arXiv:2509.26542`）** 评测中，同一组竞赛数学题打字输入准确率高达 `74.8%`，换作口语音频念给模型听却断崖掉至 `6.1%`（净降 **`-68.7 pp`**）。业界把这种“加上耳朵后反而变笨、不再听从格式约束”的现象统称为**语音税（Voice Tax）**。

更棘手的是，语音税不仅来自听觉前端与语言主干的分布错位，还常常被工程师自己的微调脚本成倍放大——比如拿 500 条客服录音全参跑了 10 轮把 7B 大脑训成只会背套话的复读机，或是误以为 `labels = -100` 会挡住注意力而把用户输入整段放进交叉熵损失，或是用未经长度归一化的 DPO 把自然换气的长回答翻号压成了急促机械腔。本章把多模态 SFT 与离线偏好对齐中的每一处机制、显存细账和隐蔽陷阱彻底拆透。

> **最小操作指标盒（完整口径与四条音频评测红线见卷五评测专章）**
>
> - **语音税双源口径隔离**：引用 `VoiceBench`（`2410.17196`）的指令/安全掉分与 `VERA`（`2509.26542`）的推理掉分须严格注明各自测试集与模型底座，不可拼凑混用；评估口语指令遵循须同时考核内容正确率与格式约束率（`IFEval-Audio 2505.16774` 定义的总体成功率 $\mathrm{OSR} = \mathrm{IFR} \land \mathrm{SCR}$）。
> - **单卡微调显存口径（`N7`）**：模型权重、梯度、优化器状态与激活显存一律按二进制 `GiB`（$2^{30}\ \mathrm{B}$）核算，并注明是否包含 FP32 Logits 峰值与 `gradient_checkpointing` 状态。
> - **离线偏好上线必测变速与反讽**：离线偏好对（DPO / ORPO / SimPO / KTO）验收不可只看训练集损失下降，必须在同文本不同语速与同字面反讽对照音频上验证停顿分布与语义排序未被扭曲。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $D_{\mathrm{KL}}(p \,\|\, q),\ p_{\mathrm{ref}},\ p_\theta$ | 非对称 KL 散度（前向盖峰 vs 反向挑峰）、冻结教师分布与可训学生分布 | §21.1.2 |
| $\mathbf{W}_0,\ \mathbf{A},\ \mathbf{B},\ r,\ \alpha$ | 冻结基座矩阵、LoRA 降维/升维低秩矩阵、秩与缩放分子 | §21.2.1 |
| $\mathbb{I}[m \neq \mathrm{txt}],\ \Delta_{\mathrm{blind}}$ | MoLoRA 非文本模态路由门控指示符与反事实遮音净依赖度 | §21.2.2 |
| $y_t,\ \mathcal{V}_{\mathrm{sup}},\ \mathrm{ignore\_index}$ | 第 $t$ 步标签、有效监督位置集合与交叉熵忽略标记 `-100` | §21.3.2 |
| $M_{\mathrm{w}},\ M_{\mathrm{opt}},\ M_{\mathrm{act}},\ M_{\mathrm{logits}}$ | 权重、梯度与优化器态、检查点激活、FP32 Logits 四项显存科目 | §21.4.2 |
| $y_w,\ y_l,\ h_\theta,\ \sigma_{\mathrm{sig}}$ | 偏好胜出回答、落败回答、对数似然比与 Sigmoid 激活函数 | §21.5.1 |
| $\beta_{\mathrm{DPO}},\ \beta_{\mathrm{SimPO}},\ \gamma_{\mathrm{sim}},\ \mathrm{OR}_\theta$ | DPO/SimPO 温度系数、SimPO 安全间隔与 ORPO 赔率比 | §21.5.1 |
| $z_0,\ \lambda_D,\ \lambda_U,\ \mathcal{L}_{\mathrm{ms}}$ | KTO 停梯度基准线、正/负前景权重与多流声学微调损失 | §21.5.4 |

---

<a name="sec-21-1"></a>

## 21.1 根治“语音税”：小样本微调阶梯、自生成对齐与防遗忘防线

无论是大厂打磨通用全模态助手，还是垂直团队拿几百条行业客服录音做领域适配，面对的第一道难题都相同：如何在把听觉能力写进模型的同时，守住语言底座原本的逻辑推理、安全边界与指令遵循能力？

<a name="sec-21-1-1"></a>

### 21.1.1 直答一线高频问题：手里只有 500 条客服录音够不够微调？

工程团队最常提出的一线问题是：“我们手头只有 `500` 条（大约 `1` 小时）真实业务客服录音，直接拿去微调 `7B` 全模态 Thinker 够不够？会不会把模型训坏？”答案不能简单说“够”或“不够”，而取决于**先做零训练基线，再按严格的小样本防遗忘五原则控制更新自由度**。

**第 0 步永远是零训练基线**：在动用任何一块 GPU 训练之前，先用系统提示词注入业务术语表、在 ASR 或 Thinker 解码侧挂载热词偏置（Contextual Biasing）并配合确定性后处理规则跑一遍验证集。大量行业术语错读和固定格式问题，在第 0 步就能解决六到七成，完全不需要冒险改写模型权重。

当零训练基线确实遇到特定口音、高频专业缩略词或行业声学事件瓶颈时，`500` 条高质量双检录音完全可以做轻量适配，但必须严格执行**500 条防遗忘五原则**：① **永久冻结音频编码器与主干基座**，不碰底层声学表征；② **仅开低秩 LoRA（`r = 8～16`）**，将可训练参数压缩在基座的 `0.3%～1%` 以内；③ **采用保守学习率（`5e-5 ～ 1e-4`）并严控 `1～2 epochs`**，防止模型把 500 条样本死记硬背成固定模板；④ **按 `1:1 ～ 1:2` 混入通用开源口语与纯文本指令回放**，稳住通用对话分布；⑤ **每 `50` 步双集探针验收**（业务验证集 + 通用数学/指令回归集），一旦通用回归集掉分超过 **`1.0 pp`** 立即触发早停。下表给出不同业务数据量级对应的工程落位阶梯：

| 业务可用标注录音规模 | 推荐微调策略与可训模块 | 回放与防遗忘配比 | 预期收益与主要风险 |
|---|---|---|---|
| **`< 100` 条（`< 15 min`）** | **不微调权重**；纯走系统提示词、少样本音频上下文示例与热词偏置 | 无需训练回放 | 零灾难遗忘风险；若强行微调几乎必发严重过拟合 |
| **`500～2,000` 条（`1～4 h`）** | 冻结编码器 + 轻量 LoRA（`r = 8～16`），`1～2 epochs`，低 LR | 按 `1:1～1:2` 混入通用口语与纯文本指令 | 显著修正领域词汇与业务回复格式；须每 50 步盯紧通用回归集防早崩 |
| **`10,000～50,000` 条（`20～100 h`）** | 解冻音频投影器 + 全 7 线性层 LoRA（`r = 32`），`2～3 epochs` | 混入 `20%～30%` 纯文本推理与多任务通用音频 | 深度适配强口音、复杂多轮改口与垂直工具调用 |
| **`> 100,000` 条（`> 200 h`）** | 渐进三阶段解锁（投影器 → LoRA/全参 → 离线偏好 / 在线 RL） | 全参阶段锁定 `45%～55%` 纯文本回放（见第 23 章） | 全面重塑领域听觉推理上限；须配完整多集评估探针与版本回滚 |

![图 24-1：多模态防遗忘 SFT 标签掩码、MoLoRA 参数隔离与 DPO / SimPO / KTO 离线偏好对齐全景路线](../figures/svg/svg_arch_ch12_sft_dpo_simpo_stack.svg)

*图 24-1 鸟瞰全章技术栈：左半展示多轮视听语料经 `labels = -100` 掩码、MoLoRA 模态路由与文本回放守住语言智商；右半承接 SFT 策略起点，按数据形态分叉进入 DPO、SimPO、ORPO 与 KTO 离线偏好对齐轨道。*

<a name="sec-21-1-2"></a>

### 21.1.2 非对称 KL 散度、自生成跨模态蒸馏（`DeSTA2.5-Audio`）与三阶段解锁

要从数学本质上根治语音税，必须先搞清一个基础却常被忽略的不对称性：**前向 KL 散度（Forward KL）与反向 KL 散度（Reverse KL）对概率分布的塑形行为完全相反**。设冻结纯文本教师模型给出的真实下一词分布为 $p_{\mathrm{ref}}$，可训练的音频学生模型给出的分布为 $p_\theta$，两者定义如下：

$$
D_{\mathrm{KL}}(p_{\mathrm{ref}} \,\|\, p_\theta) = \sum_{v \in \mathcal{V}} p_{\mathrm{ref}}(v) \ln\frac{p_{\mathrm{ref}}(v)}{p_\theta(v)} \ge 0, \qquad
D_{\mathrm{KL}}(p_\theta \,\|\, p_{\mathrm{ref}}) = \sum_{v \in \mathcal{V}} p_\theta(v) \ln\frac{p_\theta(v)}{p_{\mathrm{ref}}(v)} \ge 0
\tag{21-1}
$$

式中 $\mathcal{V}$ 为输出词表，$p_{\mathrm{ref}}(v)$ 与 $p_\theta(v)$ 分别为教师与学生在词 $v$ 上的概率，非负性由吉布斯不等式保证（当且仅当两分布处处相等时取 `0`）。

**直观区分“盖峰”与“挑峰”**：假设教师分布是双峰 `[0.5, 0.5]`（两种合理口语表达均可）。如果优化**前向 KL** $D_{\mathrm{KL}}(p_{\mathrm{ref}} \,\|\, p_\theta)$，只要在教师有概率的位置 $p_{\mathrm{ref}}(v) = 0.5$ 上学生敢给 $p_\theta(v) \to 0$，惩罚项 $0.5 \ln(0.5 / 0) \to +\infty$ 会立刻炸穿，迫使学生必须把教师的全部概率峰都完整覆盖（**Mean-Seeking / 盖峰**）；反之，优化**反向 KL** $D_{\mathrm{KL}}(p_\theta \,\|\, p_{\mathrm{ref}})$ 时，学生只需把全部概率押在其中一个峰 `[1.0, 0.0]` 上，在空峰处 $0 \cdot \ln(0 / 0.5) = 0$，总散度仅为 $\ln 2 \approx 0.693\ \mathrm{nats}$，不会触发无穷惩罚（**Mode-Seeking / 挑峰**）。正因如此，**跨模态防遗忘蒸馏选择前向 KL**，逼迫音频通路完整复刻纯文本基座原本的宽广思维习惯与全部次优候选，而不被狭窄的人工硬标签掰弯。

传统多模态 SFT 之所以爆发严重语音税，一大根源正是**外部人工标注文本与语言基座原生习惯之间的风格冲突**：拿第三方撰写的简短硬标签去强行做交叉熵微调，相当于用外部标尺覆盖了原大脑精细校准过的词表软分布。**DeSTA2.5-Audio（`arXiv:2507.02768`）** 给出了极具启发性的解法——**自生成跨模态对齐（Self-Generated Cross-Modal Alignment）**：先将音频的转写与声学属性提示送入冻结的纯文本 LLM 自身，让它用自己原本的语言风格“自生成”高质量回答分布 $p_{\mathrm{ref}}(\cdot \mid \mathbf{X}_t, y_{<i})$，再训练音频通路以前向 KL 追齐这份自生成软分布，并配合模态随机丢弃正则项防止过度依赖文字提示：

$$
\mathcal{L}_{\mathrm{align}}(\theta)
= \frac{1}{L}\sum_{i=1}^{L} D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}\!\left(\cdot \mid \mathbf{X}_t, y_{<i}\right) \,\Big\|\, p_\theta\!\left(\cdot \mid \mathbf{X}_a, y_{<i}\right)\right)
+ \lambda_{\mathrm{drop}}\,\mathcal{L}_{\mathrm{ModDrop}}(\theta)
\tag{21-2}
$$

式中 $\mathbf{X}_t, \mathbf{X}_a$ 分别为同句音频对应的文本提示嵌入与真实音频特征，$y_{<i}$ 为已生成的回答前缀，$L$ 为回答长度，$\lambda_{\mathrm{drop}} \ge 0$ 为模态丢弃正则权重，$\mathcal{L}_{\mathrm{ModDrop}}$ 用于随机遮蔽部分文本辅助条件以强迫模型依赖真实声学特征。

> **15 秒手算看清为何软概率蒸馏不伤智力**：假设天气问答仅含 3 个候选词 `["晴", "阴", "雨"]`，冻结文本基座给出软分布 `[0.7, 0.2, 0.1]`，音频学生当前输出 `[0.5, 0.3, 0.2]`。代入前向 KL 得 $0.7\ln(0.7/0.5) + 0.2\ln(0.2/0.3) + 0.1\ln(0.1/0.2) \approx 0.2355 - 0.0811 - 0.0693 = \mathbf{0.085\ nats}$。如果改用传统 one-hot 硬标签 `[1, 0, 0]`，优化器会粗暴地把 `"晴"` 推向 `1.0`、把原本合理的次选 `"阴"` 和 `"雨"` 全压成 `0`，顺手抹平了原底座校准过的概率校准度；而前向 KL 只要求耳朵的输出分布贴合大脑自己的软分布，语言主干几乎纹丝不动。正因如此，**DeSTA2.5-Audio** 仅依赖通用语音描述与自生成对齐，就将语音接入后的指令遵循退化（语音税）大幅压低至 **`-3.57%`**（相比同期外部标注方案降幅显著），成为零人工问答构造的高性价比范式。

![图 24-2：DeSTA2.5-Audio 自生成跨模态对齐与防遗忘架构原图（出处：Lu et al., 2025, arXiv:2507.02768, Fig. 2，许可协议：CC BY 4.0）](../figures/papers/tier1/PF-69.png)

*图 24-2 展示了 DeSTA2.5-Audio 如何利用冻结纯文本 LLM 自身根据音频元数据生成对齐目标，再通过 Q-Former / 投影器将真实音频输入映射到同一回答分布空间，绕开外部标注风格冲突引发的灾难性遗忘。*

在完整 SFT 工程落地中，**三阶段渐进解锁策略**与**三套强制回归评估探针**共同构成防遗忘底线。下表给出各解锁阶段的学习率、纯文本回放配比与门禁放行门槛（全参回放 ODE 动力学与调和均值高原详见 [第 23 章 §23.2.3](20_data-pipelines-scaling-omni-pretraining.md#sec-20-2-3)，本章不再重复推导）：

| 渐进解锁阶段 | 解冻模块与参数范围 | 推荐学习率与回放比 | 必跑三套评估探针与早停红线 |
|---|---|---|---|
| **阶段 1 · 投影对齐** | 仅解冻跨模态投影器（编码器与 LLM 全冻） | `2e-4 ～ 5e-4`，无须文本回放 | 探针 A：听觉事件与短句转写收敛；纯文本基准天然保持 `0.0 pp` 零退化 |
| **阶段 2 · 模态隔离指令微调** | 保持主干冻结，接入 `MoLoRA` 或前向 KL 自蒸馏 | `5e-5 ～ 2e-4`，混入 `15%～25%` 通用口语 | 探针 B：`IFEval-Audio` 总体成功率 `OSR` 稳步上升且纯文本数学/代码掉分 `<= 0.5 pp` |
| **阶段 3 · 深层推理轻量解冻** | 仅当数据 `> 10 万` 条时轻量解冻主干或高秩 LoRA | `1e-5 ～ 3e-5`，**锁定 `45%～55%` 纯文本回放** | 探针 C：音频反讽/多轮改口收益 `>= +5 pp`，同时纯文本回归集掉分严格控制在 `<= 1.0 pp` |

下表进一步汇总五道互补防遗忘防线在配套线性防遗忘评估探针（见卷七 `ex24`）上的同场对照，纯文本初始基线为 `100.0%`：

| 防遗忘防线与工程方案（配套线性防遗忘评估探针实测） | 文本保留率 | 音频准确率 | 工程选型与适用前提 |
|---|---:|---:|---|
| 朴素全参微调（无任何防线） | `67.5%` | `79.4%` | 语音税最重，不应在生产裸训 |
| **防线 1 · MoLoRA 冻结文本主干**（`Phi-4-Multimodal 2503.01743`） | **`100.0%`** | `73.8%` | 纯文本零退化硬红线场景首选 |
| **防线 2 · SALMONN 12 步激活微调**（`2310.13289`） | `76.9%` | `74.4%` | 专治短转写过拟合引发的跨模态涌现休眠 |
| **防线 3 · 自生成跨模态前向 KL 蒸馏**（`DeSTA2.5 / DiVA 2410.02678`） | **`100.0%`** | **`84.4%`** | 兼顾极低语音税与高听觉迁移精度 |
| **防线 4 · `50%` 纯文本回放**（[第 23 章 §23.2.3](20_data-pipelines-scaling-omni-pretraining.md#sec-20-2-3)） | `84.4%` | `68.1%` | 需全参解冻换取深层听觉推理时的配比底线 |
| **防线 5 · Thinker–Talker 梯度隔离**（`Qwen2.5/3-Omni`） | 隔离零回冲 | 高发声保真 | 端到端语音交互大模型的架构标配 |

![图 24-3：纯文本回放遗忘动力学帕累托膝点与五大防遗忘防线网络落点示意图](../figures/svg/svg_ch12_replay_ode_knee.svg)

*图 24-3（左）回顾了全参微调中纯文本回放比例的帕累托膝点（$\rho_{\mathrm{txt}} \approx 0.55$）与低回放长步数断崖；（右）直观标定五道防线各自作用在投影器、低秩旁路、损失目标、数据批次与双脑解耦的精确位置。*

---

<a name="sec-21-2"></a>

## 21.2 参数高效微调：`G34` LoRA 低秩分解与模态隔离 MoLoRA 路由

当业务要求在单卡 `1×A800-80GB` 上微调 7B～30B 全模态 Thinker，并且希望彻底杜绝音频梯度污染纯文本权重时，**低秩适配（LoRA，Hu et al., 2022）** 及其多模态演进形态 **模态路由低秩适配（MoLoRA，代表 `Phi-4-Multimodal 2503.01743`）** 是最干净的代数防线。

<a name="sec-21-2-1"></a>

### 21.2.1 LoRA 低秩分解、缩放因子 $\alpha/r$ 与非对称零初始化破冰机制

全参数微调一个 $d_{\mathrm{out}} \times d_{\mathrm{in}}$ 的线性投影矩阵 $\mathbf{W}_0$（例如 7B 模型中 $3584 \times 3584$），需要为全部 $d_{\mathrm{out}} d_{\mathrm{in}}$ 个参数保存梯度与 FP32 AdamW 一/二阶矩，既耗显存又会直接改写基座的原始子空间。LoRA 冻结原矩阵 $\mathbf{W}_0$，只在旁路挂接两枚瘦长低秩矩阵 $\mathbf{A} \in \mathbb{R}^{r \times d_{\mathrm{in}}}$ 与 $\mathbf{B} \in \mathbb{R}^{d_{\mathrm{out}} \times r}$（秩 $r \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$，常见 `r = 8, 16, 32`），以固定比例 $\alpha / r$ 缩放旁路增量：

$$
\mathbf{h} = \mathbf{W}_0 \mathbf{x} + \frac{\alpha}{r}\,\mathbf{B}\mathbf{A}\mathbf{x}, \qquad
\rho_{\mathrm{param}} = \frac{r(d_{\mathrm{in}} + d_{\mathrm{out}})}{d_{\mathrm{in}}\, d_{\mathrm{out}}}
\tag{21-3}
$$

式中 $\mathbf{x} \in \mathbb{R}^{d_{\mathrm{in}}}$ 为输入激活，$\mathbf{W}_0$ 为冻结原权重，$\mathbf{A}, \mathbf{B}$ 为可训练降维与升维低秩矩阵，$r$ 为低秩维度，$\alpha$ 为缩放超参，$\rho_{\mathrm{param}}$ 为单层可训练参数压缩比。以 $d_{\mathrm{in}} = d_{\mathrm{out}} = 4096, r = 32$ 为例，单层可训练参数仅为原矩阵的 $(32 \times 8192) / 4096^2 = \mathbf{1.56\%}$，优化器与梯度显存瞬间削减近两个数量级。

**底层必考机制：初始化时为什么必须设 $\mathbf{B}_0 = \mathbf{0}$ 且 $\mathbf{A}_0 \neq \mathbf{0}$，而不能把两者同时置零？**

1. **为何必须至少有一方为零？** 为了保证训练第 `0` 步时旁路增量 $\Delta\mathbf{h}_0 = \frac{\alpha}{r}\mathbf{B}_0\mathbf{A}_0\mathbf{x} \equiv \mathbf{0}$，让微调严格从原预训练模型无损起步，避免随机噪声在第一步就冲乱注意力分布；
2. **为何不能 $\mathbf{A}_0, \mathbf{B}_0$ 全置零？** 由链式法则，$\frac{\partial\mathcal{L}}{\partial\mathbf{B}} = \frac{\alpha}{r}\mathbf{g}(\mathbf{A}\mathbf{x})^\top$、$\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \frac{\alpha}{r}(\mathbf{B}^\top\mathbf{g})\mathbf{x}^\top$（记上游梯度 $\mathbf{g} = \partial\mathcal{L}/\partial\mathbf{h}$）。若两者全为零，第 `0` 步的 $\partial\mathcal{L}/\partial\mathbf{B}$ 与 $\partial\mathcal{L}/\partial\mathbf{A}$ 会双双精确等于 `0`，网络永远陷在鞍点里一动不动；
3. **非对称零初始化的“两步破冰”**：设 $\mathbf{B}_0 = \mathbf{0}$ 且 $\mathbf{A}_0$ 随机高斯初始化。第 `0` 步前向零扰动，反向虽然 $\partial\mathcal{L}/\partial\mathbf{A}_0 = \mathbf{0}$，但因 $\mathbf{A}_0\mathbf{x} \neq \mathbf{0}$，$\mathbf{B}$ 收到非零梯度并更新为 $\mathbf{B}_1 \neq \mathbf{0}$；紧接着第 `1` 步反向传播时，非零的 $\mathbf{B}_1^\top\mathbf{g}$ 立即把 $\mathbf{A}$ 彻底解锁激活。

<a name="sec-21-2-2"></a>

### 21.2.2 模态隔离 MoLoRA 路由门控与 `G34` 实跑对拍

普通 LoRA 仍有一个隐患：如果同一套 $(\mathbf{A}, \mathbf{B})$ 同时服务文本 Token 和音频 Token，大量高熵音频梯度依然会经共享低秩旁路拉偏纯文本输出分布。**MoLoRA（Modality-Gated LoRA）** 在前向计算中引入逐 Token 的硬模态指示门控 $g_i = \mathbb{I}[m_i \neq \mathrm{txt}] \in \{0, 1\}$——只有音频或视觉 Token 才激活音频低秩旁路，纯文本 Token 严格旁路直通冻结的 $\mathbf{W}_0$：

$$
\begin{aligned}
\mathbf{h}_i &= \mathbf{W}_0 \mathbf{x}_i + \mathbb{I}[m_i \neq \mathrm{txt}]\,\frac{\alpha}{r}\,\mathbf{B}\mathbf{A}\mathbf{x}_i, \\
\frac{\partial\mathcal{L}}{\partial\mathbf{B}} &= \frac{\alpha}{r}\sum_{i:\, m_i \neq \mathrm{txt}} \mathbf{g}_i\,(\mathbf{A}\mathbf{x}_i)^\top, \qquad
\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \frac{\alpha}{r}\sum_{i:\, m_i \neq \mathrm{txt}} (\mathbf{B}^\top \mathbf{g}_i)\,\mathbf{x}_i^\top
\end{aligned}
\tag{21-4}
$$

式中 $m_i$ 为第 $i$ 个 Token 的模态类型，$\mathbb{I}[m_i \neq \mathrm{txt}]$ 为非文本门控指示符，$\mathbf{g}_i = \partial\mathcal{L}/\partial\mathbf{h}_i$ 为第 $i$ 个位置的上游损失梯度。从式 `(24-4)` 直观可见两项代数硬保障：前向时所有纯文本 Token 的增量精确为零（纯文本基准 **0% 漂移**），反向时只有非文本 Token 的梯度汇入 $(\mathbf{A}, \mathbf{B})$，从根源切断音频梯度污染文本权重的通道。此外，如果传统 LoRA 因过量短转写微调导致跨模态涌现休眠，**SALMONN（`2310.13289`）** 提出的**激活微调（Activation Tuning）**给出了一剂轻量急救药：先在推理期把 LoRA 缩放旋钮 $\alpha / r$ 临时回拧至约 `2.0` 唤醒长篇回答能力，再以自生成长回答微调约 `12` 步即可永久解除短转写抑制。

**实跑 `codes/kernels/g34_lora_molora_routing.py` 精确对拍**：执行 `.venv/bin/python codes/kernels/g34_lora_molora_routing.py`，内核在极小可手算维度 $d = 2, r = 1, \alpha = 2$（等效缩放 $\alpha/r = 2.0$）、$\mathbf{B}_0 = [0, 0]^\top$、$\mathbf{A}_0 = [1, -1]$ 上构造包含 `1` 个纯文本 Token（`[2, 1]`）与 `1` 个音频 Token（`[3, 1]`）的微批，验证结果与解析推导完全吻合：

- **第 `0` 步零扰动与破冰启动**：音频投影中间量 $u_1 = \mathbf{A}_0\mathbf{x}_1 = 3 - 1 = 2$；前向增量范数 `step0_delta_h_norm = 0.0`；反向 $\mathbf{A}$ 梯度范数 `step0_grad_A_norm = 0.0`，而 $\mathbf{B}$ 收到有效破冰梯度 $\partial\mathcal{L}/\partial\mathbf{B} = 2 \times [1, -2]^\top \times 2 = [4, -8]^\top$，范数精确等于 $\sqrt{4^2 + (-8)^2} = \sqrt{80} \approx \mathbf{8.944}$；
- **第 `1` 步解锁与纯文本零漂移**：经学习率 `0.1` 更新得 $\mathbf{B}_1 = [-0.4, 0.8]^\top$ 后，第 `1` 步 $\mathbf{A}$ 立即破冰激活，梯度范数跃升至 **`12.649`**（$\sqrt{160}$）；与此同时，无论音频旁路更新多少步，纯文本 Token 经门控隔离后的输出最大漂移 `step1_text_max_drift` 始终精确等于 **`0.0`**。

![图 24-4：多模态 SFT 模态隔离 MoLoRA 路由、`labels = -100` 前反向分离与四大离线偏好优化全景架构图](../figures/svg/svg_v3_v4_02_sft_molora_mask_dpo.svg)

*图 24-4 以两栏四象限串联本章四大核心模块：左上拆解 `labels = -100` 矩阵在 Forward 注意力与 Backward 交叉熵中的彻底分离，左下呈现 `G34` MoLoRA 按模态门控阻断文本漂移，右上对照 `DPO / ORPO / SimPO / KTO` 四大离线偏好，右下闭合单卡 `1×A800` SFT 显存分项账本。*

---

<a name="sec-21-3"></a>

## 21.3 多模态指令黄金配比、反事实过滤与 `labels = -100` 致命误解澄清

选好了参数高效结构，下一步就是准备高质量多模态 SFT 数据并写出正确的训练掩码。这一步里藏着两个最容易让模型“表面 Loss 降得飞快、实测却完全听不懂声音”的隐蔽失误：**文本捷径伪思维链**与对 **`labels = -100` 掩码机制的根本误解**。

<a name="sec-21-3-1"></a>

### 21.3.1 七维 Thinker 指令黄金配比与反事实遮音滤网

如果 SFT 语料里 `80%` 都是“请把下面语音转写成文字”，7B Thinker 很快就会退化成一个昂贵的 ASR 转写器，再问它“说话人是在真心夸奖还是阴阳怪气”，它只会机械地把原话复述一遍。成熟的通用 Thinker SFT 须维持七维任务配比，尤其要把纯 ASR 占比死死压在 **`<= 25%`** 上限内，同时为大 LR 全参期保留至少 `20%～30%` 纯文本推理回放：

| 指令任务维度 | 推荐配比 | 核心训练目标与防退化红线 |
|---|---:|---|
| **1. 语音识别与抗噪转写（ASR）** | `15%～20%` | 守住词级感知底座；**占比上限 `<= 25%`**，过高会诱发复读退化 |
| **2. 通用声景事件与音乐理解** | `15%～20%` | 覆盖警报、动物、乐器、节拍与多事件时序定位 |
| **3. 副语言情绪、口音与反讽** | `10%～12%` | 区分字面相同但语调相反的真实意图（防纯字面捷径） |
| **4. 声学思维链与直答混排（`1:1`）** | `10%～15%` | 采 `CoTA`（`2503.02318`）四段推理并配 `50%` 空 `<think></think>` 控首词延迟 |
| **5. 多轮口语自纠与诚实拒答** | `15%～18%` | 覆盖口语中途改口、跨轮回指及低 SNR / 虚假前提拒答（`HalluAudio 2604.19300`） |
| **6. 语音到工具调用（Voice-to-Tool）** | `10%～12%` | 噪底口语抽取结构化 JSON 参数，严控 `role: tool` 段掩码 |
| **7. 纯文本推理与格式回放** | `20%～30%` | 维持数学、代码与复杂格式约束能力（全参大 LR 期抬至 `33%～50%`） |

在构造第 4 维 Audio-CoT（声学思维链）数据时，必须增设一道**反事实遮音滤网（Counterfactual Audio-Blind Filter）**。很多合成思维链看似头头是道，实则单凭文字问题就能猜出正确答案，模型根本不需要听声音。定义样本的**声学净依赖度 $\Delta_{\mathrm{blind}}$** 为“听完整音频答对概率”减去“把音频输入置零（静音盲测）答对概率”：

$$
\Delta_{\mathrm{blind}}(\mathbf{X}_a, q, y^*) = P_{\mathrm{ref}}\!\left(y^* \mid \mathbf{X}_a, q\right) - P_{\mathrm{ref}}\!\left(y^* \mid \mathbf{0}, q\right)
\tag{21-5}
$$

式中 $\mathbf{X}_a$ 为真实音频特征，$\mathbf{0}$ 为置零静音占位，$q$ 为文本问题，$y^*$ 为标准答案，$P_{\mathrm{ref}}$ 为参考推理模型给出的答案概率。凡 $\Delta_{\mathrm{blind}} < 0.25$ 的样本，意味着仅靠文字常识就能猜中，应直接判定为“文本捷径伪思维链”予以剔除或重写问题，逼迫 Thinker 真正把注意力落回声音证据上。

<a name="sec-21-3-2"></a>

### 21.3.2 高频致命误解澄清：`labels = -100` 只掩盖交叉熵 Loss，绝不阻断因果自注意力

在多模态 SFT 工程落地中，有一个流传极广却后果惨重的概念混淆：不少初学者看到数据预处理脚本把系统提示、用户输入和 `<|audio_pad|>` 对应的标签全部设为 `labels = -100`，便误以为“模型在前向计算时被遮住了耳朵，根本看不见前面的音频和提示词”，于是手忙脚乱地把 `labels = -100` 删掉，结果模型立刻开始疯狂拟合环境底噪和复读用户输入！

**彻底澄清：前向注意力可见性（`attention_mask`）与反向监督损失掩码（`labels = -100`）是两条完全正交的电路！**
- **Forward 阶段（看什么由 `attention_mask` 与因果下三角决定）**：模型执行前向自注意力时，根本不读取 `labels` 张量！只要 `attention_mask = 1` 且满足因果顺序 $j \le i$（变长打包时叠加 `cu_seqlens` 块对角约束），助手回复段的每一个生成词都能**完整 Attend 到前面全部的系统提示、音频帧 `<|audio_pad|>`、用户提问以及历史工具返回的 JSON 键值**；
- **Backward 阶段（算谁的 Next-Token 预测误差由 `labels != -100` 决定）**：PyTorch 交叉熵损失默认 `ignore_index = -100`，设有效监督位置集合为 $\mathcal{V}_{\mathrm{sup}} = \{t : y_t \neq -100\}$，总损失与逐位置 Logits 梯度为：

$$
\mathcal{L}_{\mathrm{SFT}}(\theta) = -\frac{1}{\lvert \mathcal{V}_{\mathrm{sup}} \rvert}\sum_{t \in \mathcal{V}_{\mathrm{sup}}} \ln\frac{\exp(z_{t, y_t})}{\sum_{v=1}^{V}\exp(z_{t, v})}, \qquad
\frac{\partial \mathcal{L}_{\mathrm{SFT}}}{\partial z_{t, v}} = \begin{cases}
\dfrac{p_{t, v} - \mathbb{I}[v = y_t]}{\lvert \mathcal{V}_{\mathrm{sup}} \rvert}, & t \in \mathcal{V}_{\mathrm{sup}}, \\
0, & y_t = -100
\end{cases}
\tag{21-6}
$$

式中 $z_{t, v}$ 为第 $t$ 个位置在词表第 $v$ 维的 Logit，$p_{t, v} = \operatorname{softmax}(\mathbf{z}_t)_v$ 为预测概率，$y_t$ 为目标词编号。

请紧盯这两条梯度路径的精妙差异：对于 `y_t = -100` 的音频输入位，**它的输出头 Logits 自身梯度精确为 `0`**（不强迫模型去预测下一帧音频占位符或用户口误，也不会逼模型背诵外部 API 返回的随机订单号）；**但是**，助手回复位（$t \in \mathcal{V}_{\mathrm{sup}}$）产生的监督误差梯度，依然会沿着多头自注意力的 **Key / Value 投影矩阵与残差连接，毫无阻拦地反传回所有被关注的音频输入位，持续精确地更新音频投影器与 LoRA 权重**！

下面用一条真实的“咖啡馆噪底改口转账”多轮 Voice-to-Tool-Calling 样本，逐段对照 `attention_mask` 与 `labels` 的精确落位：

```json
{"messages": [
  {"role": "system",    "content": "你是严谨的语音财务助手，须调用工具核实余额后再确认。"},
  {"role": "user",      "audio": "cafe_transfer_edit.wav", "content": "<|audio_pad|>给张三转五百……哦不对，转三百。"},
  {"role": "assistant", "tool_calls": [{"name": "check_balance", "arguments": {"payee": "张三", "amount": 300}}]},
  {"role": "tool",      "content": "{\"balance\": 1280.50, \"daily_limit_ok\": true}"},
  {"role": "assistant", "content": "您的余额充足，确认现在向张三转账三百元吗？"}
]}
```

| 序列区段 | Forward `attention_mask` 可见性 | `labels` 设置 | Backward 梯度流向与工程原因 |
|---|---|---|---|
| **System 提示段** | `1`（被后续所有词完整 Attend） | 全置 `-100` | 自身不计 Next-Token Loss，防浪费容量背诵固定系统词 |
| **User 音频 `<|audio_pad|>` 与口语段** | `1`（助手精准听见“改口三百”与噪底） | 全置 `-100` | 自身 Logits 梯度为 `0`；助手回复误差经 Attention K/V 完整反传更新音频投影器与 LoRA |
| **Assistant 第 1 次工具调用 JSON** | `1`（因果可见前文） | **真实 Token ID** | **计入交叉熵 Loss**：监督模型从改口口语中精准抽出 `amount=300` 与合法 JSON |
| **`role: tool` 外部返回 JSON 段** | `1`（后续回复读取 `1280.50` 与 `true`） | **必须全置 `-100`** | 外部数据库返回值不可预测；若不屏蔽，模型会学会编造虚假余额与虚构 API 返回！ |
| **Assistant 最终口语确认回复** | `1`（综合听觉与工具结果） | **真实 Token ID** | **计入交叉熵 Loss**：监督自然、安全、无 Markdown 噪音的口语追问 |

**实跑 `codes/kernels/g34_lora_molora_routing.py` 与高频静默变聋坑核对**：

- 在 `G34` 内核的 `masked_ce_loss_grad` 函数实跑中，构造长度 `4`、词表 `3` 的测试 Logits 与标签 `[-100, -100, 2, 0]`（前 2 步为输入占位、后 2 步为有效助手监督）：实测有效平均交叉熵 `masked_ce_loss = 0.4205`，而被屏蔽的前 2 行梯度最大绝对值 `ignored_grad_norm` 精确等于 **`0.0`**；
- **跨代占位符静默变聋红线**：微调 `Qwen2.5-Omni` 时音频占位 Token ID 为 **`151646`**（对应模板占位 `<|AUDIO|>`），而迁移至 `Qwen3-Omni` 时占位 ID 变更为 **`151675`**（统一采用 `<|audio_pad|>`），详见 §21.4 的 `R02` 实跑核验。如果沿用旧模板字符串导致 Tokenizer 找不到特殊 ID，音频特征会被静默丢弃、模型退化为纯文本瞎猜，且训练脚本全程不会报错。上线前必须在首步打印 `total_audio_pad_tokens > 0` 与 `audio_pad_masked_with_neg100 == True` 双断言。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim21_token_packing_mask_formats.html?embed=1&amp;tab=labels" data-sim-title="Sim-21 互动微模拟器：labels=-100 掩码与因果自注意力正交分离沙盒">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-21 labels = -100 损失掩码与因果自注意力分离沙盒（默认 labels 页签）
      <span class="sim-embed-sub">逐 Token 对比 Forward 注意力可见矩阵与 Backward 交叉熵梯度开关，直观验证音频输入与 tool 返回段如何既被完整 Attend 又保持自身零 Loss</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim21_token_packing_mask_formats.html?tab=labels">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-21-4"></a>

## 21.4 单卡 `1×A800-80GB`（`80 GiB` 显存，`sm_80`）精确微调算账与 `R01 / R02` 对拍

很多团队在单卡 `80 GiB` 上启动全模态微调时，看着 `7B` 模型权重才占十几 GiB，一跑 `Batch Size = 2` 却莫名其妙爆出 `CUDA OOM`。本节彻底把 `1×A800-80GB (sm_80)` 上微调的四笔显存账逐字节算平，并与两条随仓可运行配方脚本的真实 `--mode dry-run` 输出逐项对拍。

<a name="sec-21-4-1"></a>

### 21.4.1 `sm_80` 硬件精度红线与 `Liger Kernel` 分块融合交叉熵机理

首先锁定单卡开发与训练机的硬件红线：**`1×A800-80GB` 属于 Ampere 架构（`sm_80`，宿主机驱动基线 `CUDA 12.4`）**，微调与全参训练一律走 **`BF16` 混合精度（配 FP32 AdamW 主权重）**——**不得强启原生 `FP8` 张量核**（`sm_80` 无硬件原生 FP8 单元，强启只会触发软件反量化掉速或报错），也**不得强装 `cu130` 轮子**导致 ABI 冲突；硬件原生 FP8 仅面向 `RTX 4090 / H100 (sm_89 / sm_90)`，原生 NVFP4 仅面向 `Blackwell (sm_120)`。

其次揭开单卡 SFT 最容易被忽略的**显存核爆点——大词表 FP32 Logits 峰值**。`Qwen2.5 / Qwen3` 的词表高达 $V = 152{,}064$。当单步打包总长 $N_{\mathrm{pack}} = 4{,}096$ Token（例如 `B = 1, L = 4096` 或 `B = 2, L = 2048`）时，仅物化一份 FP32 Logits 矩阵 `(4096, 152064)` 就要占 $4096 \times 152064 \times 4 / 2^{30} = \mathbf{2.32\ GiB}$；若 `B = 2, L = 4096`（`8,192` Token），单份 Logits 立刻飙到 **`4.64 GiB`**，前反向并存瞬态峰值高达 **`9.28 GiB`**！

**`Liger Kernel` 分块融合线性交叉熵（Fused Linear Cross-Entropy）** 从根源拆掉了这颗炸弹：它根本不在 HBM 显存中分配完整的 `(N_pack, V)` Logits 大矩阵，而是把末层隐藏态 $\mathbf{H} \in \mathbb{R}^{N_{\mathrm{pack}} \times d}$ 沿 Token 维切成微块（如每块 `1,024` 个 Token），在 Triton 核内逐块完成 `logits_c = H_c @ W_lm^T` → 仅对 `labels_c != -100` 计算在线 `logsumexp` 损失 → 当场反传算出该块梯度 `dH_c` 并累加至 `dW_lm` → 立刻释放并复用同一块显存，将大词表峰值从 `4.6～9.3 GiB` 狠狠压回 **`< 1.0 GiB`**！

<a name="sec-21-4-2"></a>

### 21.4.2 四账全闭合显存方程与 `R01 / R02` 实跑精确对拍

单卡 `1×A800-80GB` 上执行 BF16 LoRA / 投影器微调（开启梯度检查点与 `varlen` 打包），峰值显存严格由四笔主账加 CUDA 分配器余量闭合：

$$
M_{\mathrm{peak}} = \underbrace{\frac{2\,P_{\mathrm{base}}}{2^{30}}}_{M_{\mathrm{w}}} + \underbrace{\frac{16\,P_{\mathrm{train}}}{2^{30}}}_{M_{\mathrm{opt}}} + \underbrace{M_{\mathrm{act}}^{\mathrm{ckpt}}(N_{\mathrm{pack}})}_{M_{\mathrm{act}}} + \underbrace{M_{\mathrm{logits}}(N_{\mathrm{pack}}, V)}_{M_{\mathrm{logits}}} + M_{\mathrm{cuda}}
\tag{21-7}
$$

式中 $P_{\mathrm{base}}$ 为加载进显存的基座总参数量（BF16 每参数占 `2 B`），$P_{\mathrm{train}}$ 为可训练参数量（LoRA 与解冻投影器：每参数占 `2 B` BF16 梯度 + `4 B` FP32 主权重 + `8 B` FP32 AdamW 一/二阶矩 + `2 B` 权重备份 = `16 B`），$M_{\mathrm{act}}^{\mathrm{ckpt}}$ 为开启梯度检查点后的层间入口残差与当前层 SwiGLU 重算激活显存，$M_{\mathrm{logits}}$ 为前反向 FP32 Logits 瞬态占用，$M_{\mathrm{cuda}}$ 为 FlashAttention 工作区与 PyTorch 缓存分配器余量（典型 `1.6～3.5 GiB`）。

我们直接实跑随仓两条标准 `1×A800-80GB (sm_80, CUDA 12.4, BF16)` 配方脚本——[`codes/recipes/r01_whisper_lora_sft_a800.py`](../codes/recipes/r01_whisper_lora_sft_a800.py) 与 [`codes/recipes/r02_qwen_omni_thinker_sft_a800.py`](../codes/recipes/r02_qwen_omni_thinker_sft_a800.py)（均以 `--mode dry-run` 纯 CPU 零依赖实跑）——并将四账实算结果与纯 LoRA 冻结基线并排核对：

| 显存科目与关键指标 | **`R01` · `Whisper-Large-v3-Turbo`**（实跑：`r=16`, `B_micro=16, 30 s`） | **`R02` · `Qwen2.5-Omni-7B Thinker`**（实跑：`r=32`+解冻投影器, `4096 tok`） | **纯 LoRA 冻结编码基线**（`Qwen2.5-Omni-7B`, `r=32`, `B=2×4096`） | **`R02` · `Qwen3-Omni-30B-A3B`**（实跑 MoE 扩展：`r=32`, `4096 tok`） |
|---|---:|---:|---:|---:|
| **基座总参 / 可训参数** | `807.72M` / `6.554M` (`0.811%`) | `8.9B` / `183.24M` | `8.2B` / `80.74M` | `31.0B` / `127.27M` |
| **1. 基座与 LoRA 权重（BF16）** | `1.516 GiB` | `16.578 GiB` | `15.3 GiB` | `57.742 GiB` |
| **2. 梯度与 FP32 AdamW 优化器** | `0.098 GiB` | `2.730 GiB` | `1.2 GiB` | `1.896 GiB` |
| **3. 检查点激活（含编码器）** | `2.041 GiB`（含解码 Logits） | `1.631 GiB` | `2.46–4.4 GiB` | `1.056 GiB` |
| **4. FP32 Logits 与 Loss 峰值** | 已并入上项 | `4.641 GiB` | `4.6–9.3 GiB`（开 Liger `< 1.0`） | `4.641 GiB` |
| **5. CUDA 上下文与分配器余量** | `1.600 GiB` | `3.400 GiB` | `3.5 GiB` | `3.400 GiB` |
| **单卡峰值合计（`80 GiB` 安全线）** | **`5.255 GiB`**（极宽松） | **`28.98 GiB`**（稳落 `27.1–33.7`） | **`27.1–33.7 GiB`** | **`68.73 GiB`**（单卡仍可装入） |

**`R01` 与 `R02` 实跑契约逐项核验**：

1. **`R01`（Whisper-Large-v3-Turbo 单卡微调）**：32 层编码器与 4 层解码器协同，完整 `30 s` Mel 输入形状 `[16, 128, 3000]`、经 stride-2 卷积压至 `50 Hz` 编码隐态 `[16, 1500, 1280]`；实跑确认 `step 0` LoRA 增量 `0.0`、prompt 前 4 词全置 `-100`，`100 h` 语料在全局批 `64`（`micro=16 × accum=4`）下每轮 `703` 步、3 轮共 `2,109` 步，总显存仅 **`5.255 GiB`**；
2. **`R02`（Qwen2.5/3-Omni Thinker `varlen` 打包与 `labels = -100` 实跑）**：打包 4 条真实变长语段 `[2.4, 6.0, 14.8, 3.2] s`（`25 Hz` 音频帧加前后提示与回复，长度分别为 `[102, 220, 482, 132]`），累计边界精确为 `cu_seqlens = [0, 102, 322, 804, 936]`，总长 `936` Token——相比朴素矩形补零将浪费率从 **`51.45%`** 直压至 **`0.0%`**。全部 **`660`** 个 `<|audio_pad|>` 占位 Token（`Qwen2.5-Omni` 为 `151646`，`Qwen3-Omni` 为 `151675`）`100%` 置为 `-100`，仅 `200` 个助手回复 Token 参与交叉熵，分段 RoPE 起点全归零且跨样本泄露 `cross_sample_leakage = 0`。单卡 `Qwen2.5-Omni-7B` 峰值精确闭合于 **`28.98 GiB`**（稳居 **`27.1–33.7 GiB`** 黄金包络，距 `80 GiB` 尚留 `51 GiB` 充裕余量），即便切换 `Qwen3-Omni-30B-A3B` MoE Thinker，峰值 **`68.73 GiB`** 依然能稳稳装入单卡 `1×A800`（`80 GiB` 显存，开启 `ENABLE_AUDIO_OUTPUT=0` 卸载 Talker 权重）。

**工程框架调度与单卡 OOM 五步排雷指南**：在实际落地上述单卡与多卡配方时，`ms-swift` 与 `HuggingFace TRL` 各有明确分工与音频专属防雷要点。`ms-swift` 原生支持 `Qwen2.5/3-Omni` 模板、`--use_liger_kernel true` 与 `--padding_free true`，适合工业快速起跑；而科研团队若使用 `TRL` 的 `SFTTrainer / DPOTrainer`，必须补齐三处音频胶水代码——① 自定义 `AudioDataCollator` 显式保留 `input_features` 与 `feature_attention_mask`（避免默认文本整理器静默丢弃音频字段）；② 开启梯度累积时务必使用 `TRL >= 0.12` 的 `num_items_in_batch` 全局有效 Token 归一化，防止短音频微批与长音频微批因各自取均值而产生失衡梯度权重；③ 在 `ENABLE_AUDIO_OUTPUT=0` 下完成 Thinker LoRA 合并后，若最终仍需挂载原版 Talker 推理，须显式将冻结的 Talker 权重分片回拼进发布目录。

若单卡微调中途意外触发 OOM，可按五步二分手术单依次排查：第一步设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 消除变长音频带来的显存碎片；第二步开启 `Liger Kernel` 分块融合交叉熵砍掉大词表 Logits 瞬态尖峰；第三步开启 `gradient_checkpointing`（`use_reentrant=False`）并在数据侧硬截 `max_audio_seconds` 拦截个别超长离群录音；第四步确认 `ENABLE_AUDIO_OUTPUT=0` 并将 `micro_batch_size` 降至 `1`、靠加大梯度累积维持全局有效批；第五步若超长窗仍触顶，再切入第 23 章 §23.3.2 的 `FSDP2` 与 `USP` 序列并行。

---

<a name="sec-21-5"></a>

## 21.5 四大离线偏好优化算法完整推导与声学反例：`DPO`、`ORPO`、`SimPO`、`KTO`

监督微调教会了模型“按格式开口说话”，但自回归解码始终受困于**暴露偏差（Exposure Bias）**：训练时每一步输入的都是人类标准前缀，推理时只要某一帧声学判断偏了一格，错误就会滚雪球变成幻觉编造、答非所问或冗长书面废话。离线偏好优化无需部署昂贵的在线采样集群与实时裁判，就能直接利用静态偏好日志拉大好坏回答的概率鸿沟。

本节统一记多模态输入为 $x = (\mathbf{X}_a, q)$，偏好胜出回答为 $y_w$（长 $\lvert y_w \rvert$），落败回答为 $y_l$（长 $\lvert y_l \rvert$），当前策略对参考策略的对数似然比为 $h_\theta(x, y) \triangleq \ln\frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$，Sigmoid 函数统一记为 $\sigma_{\mathrm{sig}}(u) = (1 + e^{-u})^{-1}$（与组奖励标准差 $\sigma_R$ 严格隔离）。

<a name="sec-21-5-1"></a>

### 21.5.1 `DPO`（+ NLL 锚定）：隐式奖励消元、似然位移与长语音翻号陷阱

**直接偏好优化（DPO，Rafailov et al., `arXiv:2305.18290`）** 的精髓，是把“最大化奖励同时不远离参考模型 $\pi_{\mathrm{ref}}$”的 KL 正则化强化学习问题，直接闭式化为监督排序交叉熵。设最优策略 $\pi^*$ 满足吉布斯重加权解 $\pi^*(y \mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y \mid x)\exp\bigl(r(x, y)/\beta_{\mathrm{DPO}}\bigr)$，两边取对数反解出隐式奖励 $r(x, y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta_{\mathrm{DPO}}\ln Z(x)$。代入 Bradley–Terry 胜率模型 $\sigma_{\mathrm{sig}}\bigl(r(x, y_w) - r(x, y_l)\bigr)$ 时，原本无法计算的词表配分函数 $\beta_{\mathrm{DPO}}\ln Z(x)$ 在同一输入 $x$ 下胜败相减恰好**精确抵消**！

为了防止纯 DPO 在高相似正负对上触发**似然位移（Likelihood Displacement）**——即优化器为了拉大差值，把胜出句对数概率从 `-2` 压到 `-5`、顺手把落败句从 `-2` 压到 `-7`（差值虽然扩大为 `+2`，但正确回答本身的生成概率反而暴跌）——生产级音频 DPO 通常叠加轻量胜者长度均值 NLL 锚定项 $\alpha_{\mathrm{nll}}$：

$$
\begin{aligned}
\Delta_{\mathrm{DPO}}(\theta) &= \beta_{\mathrm{DPO}}\!\left(h_\theta(x, y_w) - h_\theta(x, y_l)\right), \\
\mathcal{L}_{\mathrm{DPO+NLL}}(\theta) &= -\mathbb{E}_{(x, y_w, y_l)}\!\left[\ln\sigma_{\mathrm{sig}}\!\left(\Delta_{\mathrm{DPO}}(\theta)\right)\right] - \alpha_{\mathrm{nll}}\,\mathbb{E}\!\left[\frac{\ln\pi_\theta(y_w \mid x)}{\lvert y_w \rvert}\right]
\end{aligned}
\tag{21-8}
$$

式中 $\beta_{\mathrm{DPO}} > 0$（典型 `0.1～0.5`）控制紧贴参考策略 $\pi_{\mathrm{ref}}$ 的惩罚力度，$\Delta_{\mathrm{DPO}}$ 为隐式奖励边距，$\alpha_{\mathrm{nll}} \ge 0$（典型 `0.1～0.2`）为胜者 NLL 锚定权重（$\alpha_{\mathrm{nll}} = 0$ 时退化为原版 DPO）。对整句对数似然求导可得清晰自适应梯度：

$$
\frac{\partial \mathcal{L}_{\mathrm{DPO+NLL}}}{\partial \ln\pi_\theta(y_w \mid x)} = -\beta_{\mathrm{DPO}}\,\sigma_{\mathrm{sig}}(-\Delta_{\mathrm{DPO}}) - \frac{\alpha_{\mathrm{nll}}}{\lvert y_w \rvert}, \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO+NLL}}}{\partial \ln\pi_\theta(y_l \mid x)} = +\beta_{\mathrm{DPO}}\,\sigma_{\mathrm{sig}}(-\Delta_{\mathrm{DPO}})
\tag{21-9}
$$

式中自适应系数 $\sigma_{\mathrm{sig}}(-\Delta_{\mathrm{DPO}}) \in (0, 1)$ 随错排程度动态放大纠错推力，而第二项 $-\alpha_{\mathrm{nll}}/\lvert y_w \rvert$ 像锚绳一样持续拉高胜出句的绝对生成概率，根除似然位移。

**Thinker 声学幻觉硬负例构造与音频 DPO 长语音翻号陷阱**：要让 DPO 真正提升听觉理解而非沦为润色文风，负样本 $y_l$ 必须精准瞄准音频专属错误——包括四类高频声学幻觉（**遗漏关键背景声源**、**错判说话人性别或身份**、**颠倒多事件先后时序**、**虚构音频中不存在的时长或数字**）以及字面完全一致却语调相反的**冷笑反讽误读**。与此同时，音频 DPO 潜伏着一条头号算法反例：**长语音时长翻号陷阱**。因为整句对数似然等于逐 Token 对数概率的累加和，当胜出句因自然换气、完整解释或保留副语言细节而比急促落败句更长时，如果胜败两句的逐帧对数偏移同时为负，未做长度归一化的总和就会发生排序反转。

#### Case-04：真实长短语音与反讽听辨实测（DPO `-10` 翻号 → SimPO `+0.3` 扶正）

试听以下 7 段随仓真实音频对照（试听前请调低音量），直观体会同一句台词因情绪缓急造成的 `2.4×` 时长反差，以及字面完全一致却语义截然相反的冷笑反讽：

| 试听对照音频（`16 kHz`） | 时长 | 角色定位与离线偏好观察点 |
|---|---:|---|
| [emo_same_text_sad.wav](../assets/audio/v2/scenes/emo_same_text_sad.wav) | **`4.99 s`** | **长缓胜句对照**：同台词低缓悲伤表达，自然停顿拉长，帧数约为短急版的 `2.4×` |
| [emo_same_text_angry.wav](../assets/audio/v2/scenes/emo_same_text_angry.wav) | **`2.09 s`** | **短急败句对照**：同台词急促硬冲，帧数不到长缓版一半，单帧质感更粗糙 |
| [emo_same_text_neutral.wav](../assets/audio/v2/scenes/emo_same_text_neutral.wav) | `3.24 s` | **中性锚定对照**：标准语速基线，供上线前语速分布回归核验 |
| [sarcasm_zh_ironic.wav](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav) / [sarcasm_zh_sincere.wav](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav) | `2.6～3.0 s` | **中文反讽硬负例对**：字面一字不差，用反讽录音作输入、字面误读作 $y_l$、精准识破讽刺作 $y_w$ |
| [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav) | `2.20 s` | **自然流畅胜例**：保留完整语调起伏（$f_0$ 标准差 `54.7 Hz`） |
| [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav) | `3.20 s` | **机械顿读败例**：平调发僵（$f_0$ 标准差跌至 `16.9 Hz`） |

> **15 秒纯口算整数走查（`40` 帧长缓胜句 vs `20` 帧短急败句）**：取时长比 `2:1` 的胜败对——自然长缓胜句 $y_w$ 占 `40` 帧、单帧对数偏移 `-1.0`；急促短败句 $y_l$ 占 `20` 帧、单帧对数偏移仅 `-1.5`（单帧明显更差）：
>
> - **DPO 累加翻号**（$\beta_{\mathrm{DPO}} = 1$）：胜句总分 $40 \times (-1.0) = \mathbf{-40}$，败句总分 $20 \times (-1.5) = \mathbf{-30}$，净边距 $\Delta_{\mathrm{DPO}} = (-40) - (-30) = \mathbf{-10 < 0}$！DPO 不仅没奖励更优长句，反而重罚自然长缓表达、把模型推向急促快读腔；
> - **反手看下方 SimPO 扶正**（取 $\beta_{\mathrm{SimPO}} = 1, \gamma_{\mathrm{sim}} = 0.2$）：胜句均分 $-40/40 = \mathbf{-1.0}$，败句均分 $-30/20 = \mathbf{-1.5}$，均分差 `+0.5` 扣除安全间隔 `0.2` 得净边距 **`+0.3 > 0`**，长短翻号瞬间归正！

![图 24-5：音频 DPO 长度偏置翻号陷阱与 SimPO 长度均值归一化校正对比图](../figures/svg/svg_ch12_dpo_vs_simpo.svg)

*图 24-5（左）呈现 `25 Hz` 下 30 秒好语音（`750` Token）与 15 秒差语音（`375` Token）在 DPO 累加标尺下发生深度负边距翻号；（右）展示 SimPO 各自除以长度并扣除安全线 $\gamma = 0.3$ 后将边距稳稳扶正至 `+0.20`。*

<a name="sec-21-5-2"></a>

### 21.5.2 `SimPO`：免参考模型与长度均值归一化校正

**简单偏好优化（SimPO，Meng et al., `arXiv:2405.14734`）** 一举解决 DPO 的两大工程痛点：第一，直接拿**按序列长度归一化的平均对数似然**充当隐式奖励，让推理期按长度归一化的解码打分与训练目标完全一致，彻底根治长短句翻号；第二，**彻底移除冻结参考模型 $\pi_{\mathrm{ref}}$**（单卡微调显存立省约三分之一），改用显式目标安全间隔 $\gamma_{\mathrm{sim}} > 0$ 拉开胜败差距：

$$
\mathcal{L}_{\mathrm{SimPO}}(\theta)
= -\mathbb{E}_{(x, y_w, y_l)}\!\left[
\ln\sigma_{\mathrm{sig}}\!\left(
\frac{\beta_{\mathrm{SimPO}}}{\lvert y_w \rvert}\ln\pi_\theta(y_w \mid x)
- \frac{\beta_{\mathrm{SimPO}}}{\lvert y_l \rvert}\ln\pi_\theta(y_l \mid x)
- \gamma_{\mathrm{sim}}
\right)
\right]
\tag{21-10}
$$

式中 $\lvert y_w \rvert, \lvert y_l \rvert$ 为胜败回答的 Token 长度，$\beta_{\mathrm{SimPO}} > 0$（典型 `2.0～2.5`）控制边距斜率，$\gamma_{\mathrm{sim}} > 0$（典型 `0.3～1.0`）为目标安全间隔。**退化极限与工程边界**：当 $\lvert y_w \rvert = \lvert y_l \rvert$ 且 $\gamma_{\mathrm{sim}} = 0$ 时，SimPO 退化为无参考模型的等长排序；因为拿掉了 $\pi_{\mathrm{ref}}$ 的 KL 约束，学习率偏大或训练过久更容易引发口语风格漂移，生产中须配保守学习率（如 `5e-7 ～ 1e-6`）并严格早停。此外，在构造 Thinker 反书面废话偏好对时（例如 $y_w$ 为 `10` 词自然口语、$y_l$ 为 `40` 词冗长 Markdown 列表），SimPO 的均值标尺能精准识别出单步更凝练的口语优解。

<a name="sec-21-5-3"></a>

### 21.5.3 `ORPO`：单阶段赔率比偏好优化与 `OR = 4.0` 解析对拍

传统离线对齐必须跑两阶段（先跑完整 SFT 得到 $\pi_{\mathrm{ref}}$，再跑 DPO/SimPO），不仅双倍消耗算力，而且在阶段 1 纯 SFT 时模型会同时把落败回答里的常见词概率一并抬高。**赔率比偏好优化（ORPO，Hong et al., 2024）** 把 SFT 负对数似然与**赔率比惩罚（Odds Ratio Penalty）**融进同一个单阶段目标，既省去独立 SFT 阶段，也无需参考模型 $\pi_{\mathrm{ref}}$。

先定义序列的几何平均单步概率 $p_\theta(y \mid x) = \exp\!\bigl(\frac{1}{\lvert y \rvert}\ln\pi_\theta(y \mid x)\bigr) \in (0, 1)$，及其对应发生赔率（成功概率除以失败概率）$\mathrm{odds}_\theta(y \mid x)$ 与胜败赔率比 $\mathrm{OR}_\theta(y_w, y_l)$：

$$
\mathrm{odds}_\theta(y \mid x) = \frac{p_\theta(y \mid x)}{1 - p_\theta(y \mid x)}, \qquad
\mathrm{OR}_\theta(y_w, y_l) = \frac{\mathrm{odds}_\theta(y_w \mid x)}{\mathrm{odds}_\theta(y_l \mid x)}
\tag{21-11}
$$

式中 $p_\theta(y \mid x)$ 为长度归一化后的几何平均概率，$\mathrm{odds}_\theta \in (0, +\infty)$ 衡量生成该回答相对不生成它的胜算倍率。将对数赔率比接入 Sigmoid 惩罚项并与胜出句 NLL 联合，由此写出 ORPO 单阶段目标：

$$
\mathcal{L}_{\mathrm{ORPO}}(\theta) = \mathbb{E}_{(x, y_w, y_l)}\!\left[
-\frac{1}{\lvert y_w \rvert}\ln\pi_\theta(y_w \mid x)
- \lambda_{\mathrm{or}}\,\ln\sigma_{\mathrm{sig}}\!\left(\ln\mathrm{OR}_\theta(y_w, y_l)\right)
\right]
\tag{21-12}
$$

式中 $\lambda_{\mathrm{or}} > 0$（典型 `0.1～0.2`）为赔率比惩罚权重（$\lambda_{\mathrm{or}} = 0$ 时精确退化为标准 SFT）。为什么赔率比比普通对数似然差更具边界敏感性？对 $\ln\mathrm{odds}_\theta = \ln p_\theta - \ln(1 - p_\theta)$ 关于平均对数似然 $\bar{\ell} = \ln p_\theta$ 求导可得精确倍率 $\frac{d(\ln\mathrm{odds}_\theta)}{d\bar{\ell}} = \frac{1}{1 - p_\theta}$：当高概率回答逼近 $p_\theta = 0.7$ 时，赔率比会把梯度自动放大 **`3.3×`**，有力压制与正答高度相似的近似错答或幻觉变体。

**15 秒精确口算与 `G34` 四法实跑对拍**：设单步胜出平均概率 $p_w = 0.5$（$\ln p_w \approx -0.6931$）、落败平均概率 $p_l = 0.2$（$\ln p_l \approx -1.6094$），参考策略 $p_{\mathrm{ref},w} = 0.4, p_{\mathrm{ref},l} = 0.3$，取 $\beta = 0.1, \alpha_{\mathrm{nll}} = 0.2, \gamma_{\mathrm{sim}} = 0.5, \lambda_{\mathrm{or}} = 0.1$：

- 手算 ORPO 赔率：$\mathrm{odds}_w = 0.5 / (1 - 0.5) = \mathbf{1.0}$，$\mathrm{odds}_l = 0.2 / (1 - 0.2) = \mathbf{0.25}$，胜败赔率比精确等于 $\mathrm{OR} = 1.0 / 0.25 = \mathbf{4.0}$，赔率惩罚 $-\ln\sigma_{\mathrm{sig}}(\ln 4) = \ln(1 + 1/4) = \ln 1.25 \approx 0.2231$，叠加 NLL 项得 `0.6931 + 0.1 × 0.2231 = 0.7155`；
- 实跑 `.venv/bin/python codes/kernels/g34_lora_molora_routing.py` 输出与手算逐位闭合：**`orpo_odds_ratio = 4.0`**、**`orpo_loss = 0.7155`**、**`dpo_nll_loss = 0.8008`**、**`simpo_loss = 0.9180`**、**`kto_loss = 0.4921`**。

<a name="sec-21-5-4"></a>

### 21.5.4 `KTO`：面向线上孤立点踩与打断日志的前景理论优化

真实线上语音客服系统里，最容易沉淀的是海量**非配对孤立反馈**——用户对一次听错命令发火打断、重复追问或点了踩（$s = -1$），或者顺畅挂断并点了赞（$s = +1$）——很难凑齐同一段录音的一正一负双版本。**卡尼曼-特沃斯基优化（KTO，Ethayarajh et al., `arXiv:2402.01306`）** 借鉴前景理论的**损失厌恶（Loss Aversion）**——人类对一次刺耳误听的反感远大于对一次正常回答的愉悦——直接消费孤立单条日志 $(x, y, s \in \{+1, -1\})$：

$$
\mathcal{L}_{\mathrm{KTO}}(\theta)
= \mathbb{E}_{(x, y, s)}\!\left[
\mathbb{I}[s=+1]\,\lambda_D\!\left(1 - \sigma_{\mathrm{sig}}\!\left(\beta_{\mathrm{KTO}}(h_\theta(x, y) - z_0)\right)\right)
+ \mathbb{I}[s=-1]\,\lambda_U\!\left(1 - \sigma_{\mathrm{sig}}\!\left(\beta_{\mathrm{KTO}}(z_0 - h_\theta(x, y))\right)\right)
\right]
\tag{21-13}
$$

式中 $h_\theta(x, y) = \ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$ 为单条对数似然比，$z_0 = \max\bigl(0, \operatorname{sg}(\mathbb{E}[h_\theta])\bigr)$ 为带停梯度（`sg`）的同批动态及格线，$\beta_{\mathrm{KTO}} \in [0.1, 0.5]$ 为温控系数，$\lambda_D, \lambda_U$ 为正例增益与负例厌恶权重（经典取 $\lambda_U / \lambda_D \approx 1.33$，对破音或误听施加多出三分之一的惩罚）。KTO 落地须守两条红线：① **$z_0$ 必须停梯度**，否则优化器会通过虚抬 $z_0$ 偷懒；② 批次内有效正负权重比 $\frac{\lambda_D n_D}{\lambda_U n_U}$ 须锁在 **`[1, 4/3]`** 安全带内防单边概率塌缩。

![图 24-6：DPO 音频时长缩放翻号陷阱对比 SimPO 长度不变边界与 KTO 损失厌恶非对称曲线](../figures/fig157_ch10_dpo_duration_bias_simpo_kto.png)

*图 24-6（左）直观标定 DPO 边距在胜/败长度比刚超 `1.23×` 即跌穿零线翻号，而 SimPO 稳守水平正边距 `+0.20`；（右）呈现 KTO 负例惩罚曲线（$\lambda_U = 1.33$）在同等偏离下始终高于正例曲线，体现损失厌恶特性。*

下表将四大离线偏好优化算法放在同一工程坐标系下收束选型：

| 离线偏好算法 | 数据形态 | 是否需 $\pi_{\mathrm{ref}}$ | 长度偏置与关键红线 | 核心优点 | 最佳音频落地场景 |
|---|---|---|---|---|---|
| **`DPO` (+NLL)**（式 `24-8`） | 成对胜负 $(x, y_w, y_l)$ | 需要（显存翻倍） | 时长差 `> 1.25×` 易翻号；须配等长采样与胜者 NLL 防似然位移 | 理论简洁、KL 锚定最稳健 | 声学幻觉硬负例、冷笑反讽对与等长情感排序 |
| **`SimPO`**（式 `24-10`） | 成对胜负 $(x, y_w, y_l)$ | **免 $\pi_{\mathrm{ref}}$**（省约 `33%` 显存） | **零长度偏置**；无 KL 锚定，须小 LR 早停防漂移 | 彻底治好长短语音翻号与书面废话 | 时长跨度大（`> 1.5×`）口语对话、单卡显存吃紧场景 |
| **`ORPO`**（式 `24-12`） | 成对胜负 $(x, y_w, y_l)$ | **免 $\pi_{\mathrm{ref}}$** 且省独立 SFT | $\lambda_{\mathrm{or}}$ 过大易破坏基础流畅度，常规守 `0.1～0.2` | 单阶段 SFT + 偏好合一，边界梯度放大 | 中小算力从预训基座一步到位微调与对齐 |
| **`KTO`**（式 `24-13`） | 孤立单条 $(x, y, \pm 1)$ | 需要 | $z_0$ 必停梯度；锁 $\frac{\lambda_D n_D}{\lambda_U n_U} \in [1, 4/3]$ | 有界损失抗误标，`1.33×` 重罚破音误听 | 线上语音客服海量零散点赞/重问/打断日志修复 |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim09_data_mix_replay.html?embed=1&amp;tab=dpo" data-sim-title="Sim-09 互动微模拟器：长语音 DPO 长度偏置翻号与 SimPO 校正实验台">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-09 长语音 DPO 翻号 vs SimPO 长度校正实验室（默认 Tab 3）
      <span class="sim-embed-sub">点击“反例 C：2× 长语音 DPO 翻号”，拖动胜败回答长度比 |y_w| / |y_l| 与安全间隔 γ，亲眼验证 DPO 边距翻负而 SimPO 稳守正边距</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim09_data_mix_replay.html?tab=dpo">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-21-5-5"></a>

### 21.5.5 为何离线偏好在音频长推理中必然遭遇分布漂移？（引出第 25 章在线 RL）

尽管 `DPO / ORPO / SimPO / KTO` 已经能以极低成本修正大量单步口语偏好与声学幻觉，但它们共享同一块无法绕过的天花板：**所有训练样本都冻结在离线静态数据集 $\mathcal{D}_{\mathrm{off}}$ 里**。随着梯度更新推进，当前策略 $\pi_\theta$ 逐渐离开采集静态日志时的旧策略 $\pi_{\mathrm{old}}$，在复杂多步音频推理（例如听完一段 3 分钟多人争论音频后分步推理谁在何时改了口）中，长轨迹联合分布产生急剧的**支撑集偏移（Support Shift）**。

具体后果有二：第一，静态负样本 $y_l$ 早在几百步前就被压低了概率，优化器无法针对 $\pi_\theta$ 刚刚探索出的新型隐蔽推理错误（如“推理过程把男声听成女声，却瞎蒙对了结尾选项”）给出任何在线纠偏信号；第二，对于可精确验证的声学任务（如准确数出警笛响了几次、转写词错率 WER 达标、严格遵守工具参数约束），离线构造覆盖所有错误分支的负样本代价高到不可接受。要让 Thinker 在真实自我探索中靠可验证声学裁判持续变强，就必须跨入第 25 章的**无价值网络在线强化学习（GRPO / GSPO / DAPO）**。

---

<a name="sec-21-6"></a>

## 21.6 极简专栏：Talker 侧声学微调边界

> **阅读边界提示**：本专栏严格服务于采用端到端联合发声主干（如 `Moshi`、`MiMo-Audio`）的读者；采用主流“原生 Thinker + 可插拔流式 TTS”架构的团队可直接跳过本节。核心智能、多轮推理与工具准确度完全由 Thinker 决定，下游 Talker 仅承担音色定制、情感韵律与静音停顿微调，两者须保持梯度物理隔离。

当端到端模型需要同时在文本流与多码本语音流上做监督微调时，直接套用等权交叉熵会遭遇梯度淹没。必须同时落实三条声学掩码规则：① **用户话筒流 $U_t$ 权重恒置 `0`**（避免浪费容量拟合用户环境噪声）；② **助手 `<PAD>` 静音帧权重折半设为 `0.5`**（置 `0` 会导致模型不会停顿而疯狂抢话，置 `1` 则大量静音帧稀释实词梯度）；③ **8 层 RVQ 码本中第 1 层语义码本对其余 $Q-1$ 层声学残差显著提权**，通用多流 SFT 教学示意取 `10 : 1`（原版 `Moshi` Stage 3 进一步拉高至 `100 : 1`，见第 19 章式 `19-6`）：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{ms}}(\theta)
&= -\frac{1}{Z_w}\sum_{t=1}^{T}\Biggl[
\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}}\ln \pi_\theta\!\left(W_t \mid \mathcal{H}_{<t}\right) \\
&\qquad + \mathbb{I}_{\mathrm{aud}}\Biggl(
\alpha_{\mathrm{sem}}\ln \pi_\theta\!\left(\tilde{V}_{t,1}\mid \mathcal{H}_{<t}, W_t\right)
+ \sum_{q=2}^{Q}\alpha_{\mathrm{aco}}\ln \pi_\theta\!\left(\tilde{V}_{t,q}\mid \mathcal{H}_{<t}, W_t, \tilde{V}_{t,<q}\right)
\Biggr)\Biggr], \\
Z_w &= \sum_{t=1}^{T}\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}} + \mathbb{I}_{\mathrm{aud}}\, T\!\left(\alpha_{\mathrm{sem}} + (Q - 1)\alpha_{\mathrm{aco}}\right)
\end{aligned}
\tag{21-14}
$$

式中 $\mathcal{H}_{<t}$ 为多流因果历史，$W_t$ 为助手文本词，$m_t^{\mathrm{txt}} \in \{0, 0.5, 1\}$ 为文本静音掩码，$\tilde{V}_{t,1}$ 与 $\tilde{V}_{t,2..Q}$ 分别为第 1 层语义码本与后续声学残差码本，$\mathbb{I}_{\mathrm{aud}} \in \{0, 1\}$ 为音频流开关，通用多流 SFT 教学示意取 $\alpha_{\mathrm{txt}} : \alpha_{\mathrm{sem}} : \alpha_{\mathrm{aco}} = 1 : 10 : 1$（原版 `Moshi` Stage 3 进一步拉高至 `100:1`，见第 19 章式 `19-6`），$Z_w$ 为有效权重总和。**15 秒心算为何必做语义提权**：8 层码本等权平均时，7 层高熵声学残差霸占了 **`87.5%`（7/8）** 的音频梯度，导致模型忙着雕琢高频细节却频频漏词；按教学示意 `10:1` 提权后，第 1 层语义码本独享 $10 / (10 + 7) \approx \mathbf{58.8\%}$ 的梯度话语权，把词义清晰度牢牢钉在第一位。

![图 24-7：多流 Talker 损失权重矩阵（式 24-14）与五道防遗忘防线全局对照示意](../figures/fig166_concept_multistream_sft_mask_antiforget.png)

*图 24-7 上半区标示了用户流全置 `0.0` 与第 1 层语义码本提权的梯度分布，下半区与 Thinker 侧五道防遗忘防线形成完整呼应。*

<a id="omni-mini-8a"></a>

> **Omni-Mini 贯通站 8a**：可运行 `.venv/bin/python codes/kernels/g34_lora_molora_routing.py` 与 `.venv/bin/python codes/recipes/r02_qwen_omni_thinker_sft_a800.py --mode dry-run` 同步完成 MoLoRA、掩码隔离与单卡显存核验，随后衔接第 25 章在线强化学习引擎。

---

<a name="sec-21-7"></a>

## 21.7 损失下降但听感变差五分钟自查、失效边界与核心练习题干

<a name="sec-21-7-1"></a>

### 21.7.1 “训练 Loss 一路下降，上线听感却越来越差”五分钟自查清单

一线微调中最令人困惑的现象是 `train_loss` 曲线漂亮地从 `2.4` 跌到 `0.3`，可一上真音频测试就答非所问或复读错乱。按以下五步在 5 分钟内逐项排除：

1. **查 `labels = -100` 是否漏设或误全屏蔽**：打印首批 `valid_token_ratio`（`labels != -100` 占比）；若高达 `90%+`，说明把系统提示、音频帧和 `role: tool` 全算进了 Loss，模型靠背固定提示把 Loss 刷低；若接近 `0%`，则说明助手段被误屏蔽。
2. **查反事实遮音净依赖度（Audio-Blind 过拟合）**：把验证集音频输入全部置零重跑一次，若准确率几乎没掉，说明模型只是在背文本问题模板，或因 `<|audio_pad|>` 占位符 ID 错配（`151646` vs `151675`）导致静默变聋。
3. **查说话人与设备切分泄露**：验证 Loss 极低但换新人录音就崩，排查是否同一批录音员或同一支麦克风同时出现在训练集与验证集。
4. **查前端采样率与归一化失配**：训练期抽特征用 `16 kHz`、推理上线网关传了未重采样的 `24 kHz` 或 `8 kHz` 原始流，导致梅尔频谱整体频率偏移，识别与理解双双坍塌。
5. **查是否触发 DPO 似然位移或纯文本遗忘**：检查胜出句绝对平均对数似然 $\frac{1}{\lvert y_w \rvert}\ln\pi_\theta(y_w\mid x)$ 是否随步数同步下滑，并用纯文本数学与格式遵循回归集核验语音税是否突破 `1.0 pp` 警戒线。

**离线偏好对齐上线前三项最小验收抽检**：模型准备发布上线前，除常规准确率外还应补跑三项低成本实听与分布回归。一是**同内容变速对照**，准备 20 句同文本的“自然换气长句”与“急促快读短句”对照音频，检查模型给自然长句的平均对数似然与抽样时长分布，确认未因长度偏置退化成快进播报腔；二是**反讽与声学幻觉双探针**，在 `sarcasm_zh_ironic.wav` 等冷笑反讽对及四类声学幻觉硬负例上抽检排序胜率；三是**纯文本逻辑与格式回归**，每个检查点同步跑纯文本数学、代码与结构化 JSON 格式校验，确认语言底座零隐性滑坡。

<a name="sec-21-7-2"></a>

### 21.7.2 本章核心机制失效边界速查表

| 核心机制 | 一句话可证伪失效边界 | 工程补救或替代路径 |
|---|---|---|
| **小样本直接全参长轮数微调** | `500` 条录音全参跑 `10` 轮令纯文本指令遵循与数学回归断崖下跌超 `30 pp` | 先跑零训练基线；微调用冻结编码器 + 低秩 LoRA（`r=8–16`）+ `1:1` 回放 + 每 50 步早停 |
| **LoRA 双矩阵同时零初始化** | $\mathbf{A}_0 = \mathbf{0}, \mathbf{B}_0 = \mathbf{0}$ 令首步双方梯度精确归零，参数永久锁死在鞍点 | 严格采用非对称初始化 $\mathbf{B}_0 = \mathbf{0}, \mathbf{A}_0 \sim \mathcal{N}(0, \sigma^2)$ 两步破冰 |
| **把 `labels = -100` 当作阻断注意力** | 误删输入与 `role: tool` 的 `-100` 掩码会逼模型拟合背景底噪并编造虚假工具返回 | 牢记 Forward 看 `attention_mask`、Backward 算 `labels != -100`，仅监督助手回复 |
| **跨代复用旧音频占位符 ID** | `Qwen2.5-Omni`（`151646`）与 `Qwen3-Omni`（`151675`）占位符错配会令音频特征静默丢失且不报错 | 首步打印 `total_audio_pad_tokens > 0` 与 `100%` `-100` 掩码断言 |
| **单卡 `sm_80` 忽略词表 Logits 峰值** | `152,064` 词表 FP32 Logits 前反向瞬态占 `4.6～9.3 GiB`，叠加长批易触发意外 OOM | 开 `Liger Kernel` 分块融合 CE 压至 `< 1.0 GiB`；`sm_80` 守 `BF16`，禁原生 `FP8` 与 `cu130` |
| **未归一 DPO 训长短悬殊语音** | 胜/败长度比超过 `1.23×` 即发生边距翻号（如 `-10 < 0`），把模型压成快进机械腔 | 改用 `SimPO` 长度均值归一化，或 DPO 配等长采样加胜者 NLL 锚定 |
| **离线偏好直接硬攻多步音频推理** | 策略演进后脱离离线静态数据支撑集，无法对新探索出的隐蔽推理错误给出实时反馈 | 转入第 25 章无价值网络在线强化学习（GRPO / GSPO / DAPO） |

<a name="sec-21-7-3"></a>

### 21.7.3 零 GPU 内核与单卡配方一键复现剧本及核心练习题干（E24-01 ～ E24-08）

> **一键实跑核验（全部纯 CPU 秒级跑通，与本章正文数字 100% 对拍）**：
>
> ```bash
> # 1. 实跑 G34：验证 MoLoRA 两步破冰、纯文本 0.0 漂移、labels=-100 梯度归零与 ORPO 精确 OR=4.0
> .venv/bin/python codes/kernels/g34_lora_molora_routing.py
>
> # 2. 实跑 R01 与 R02 单卡 1xA800-80GB (sm_80, CUDA 12.4, BF16) 四账闭合显存与 varlen 打包契约
> .venv/bin/python codes/recipes/r01_whisper_lora_sft_a800.py --mode dry-run
> .venv/bin/python codes/recipes/r02_qwen_omni_thinker_sft_a800.py --mode dry-run --variant qwen2_5_omni_7b
> .venv/bin/python codes/recipes/r02_qwen_omni_thinker_sft_a800.py --mode dry-run --variant qwen3_omni_30b_a3b
> ```
>
> 本章完整习题分步解析与非循环验证断言独立收编于配套独立习题册 `ex24`，端到端轻量微调实操工作坊见 [`workshops/03_omni_sft_data_and_lora/`](../workshops/README.md)，多卡 YAML 配方索引见 `HB-03`。

<div id="q-e24-01"></div>

1. **`E24-01`（非对称 KL 盖峰与挑峰手算）**：设冻结文本教师分布在 3 个候选词上为 `[0.6, 0.3, 0.1]`，音频学生分布为 `[0.4, 0.4, 0.2]`，分别按式 `(24-1)` 计算前向 KL 与反向 KL 数值；再说明若学生误把第 3 词概率压成 `0.001`，两种 KL 惩罚如何截然不同。

<div id="q-e24-02"></div>

2. **`E24-02`（500 条客服录音防遗忘）**：某金融客服团队仅有 `600` 条带方言的转人工录音，同时要求纯文本财务计算精度掉分不得超过 `0.5 pp`。按 §21.1 阶梯写出第 0 步基线与微调配置（冻结范围、LoRA 秩、学习率、回放比与早停触发器）。

<div id="q-e24-03"></div>

3. **`E24-03`（`G34` MoLoRA 两步破冰与文本零漂移手算）**：给定 $d = 2, r = 1, \alpha = 2$，$\mathbf{A}_0 = [1, -1]$、$\mathbf{B}_0 = [0, 0]^\top$，输入音频向量 $\mathbf{x}_1 = [3, 1]^\top$ 且上游梯度 $\mathbf{g}_1 = [1, -2]^\top$，手算第 `0` 步与第 `1` 步（$\eta = 0.1$）的梯度范数，并与 [`g34_lora_molora_routing.py`](../codes/kernels/g34_lora_molora_routing.py) 实跑结果（`8.944` 与 `12.649`）对拍。

<div id="q-e24-04"></div>

4. **`E24-04`（`labels = -100` 正交电路与反事实遮音滤网）**：画出一段含 `System → User Audio → Assistant Tool Call → Tool JSON → Assistant Reply` 五段的序列，标注每段的 `attention_mask` 与 `labels` 值，解释为何音频投影器在对应位置 `labels = -100` 时仍能收到反向梯度；并用式 `(24-5)` 判定一条 $P(y^* \mid \mathbf{X}_a, q) = 0.88, P(y^* \mid \mathbf{0}, q) = 0.72$ 的思维链样本是否应剔除。

<div id="q-e24-05"></div>

5. **`E24-05`（单卡 `1×A800-80GB` 四账闭合核算）**：利用式 `(24-7)` 复算 `R02` 中 `Qwen2.5-Omni-7B Thinker`（`8.9B` 基座、`183.24M` 可训参数、词表 `152,064`、`pack_max_tokens = 4096`）的权重、优化器态与 FP32 Logits 显存，并估算启用 `Liger Kernel` 分块融合交叉熵后可净省多少 `GiB`。

<div id="q-e24-06"></div>

6. **`E24-06`（DPO 翻号陷阱与 SimPO 扶正）**：设胜出语音长 `60` 帧（逐帧对数似然 `-0.9`）、落败语音长 `25` 帧（逐帧对数似然 `-1.6`），在参考基线对齐且 $\beta_{\mathrm{DPO}} = \beta_{\mathrm{SimPO}} = 1.0, \gamma_{\mathrm{sim}} = 0.3$ 条件下，分别按式 `(24-8)` 与 `(24-10)` 计算 DPO 与 SimPO 净边距。

<div id="q-e24-07"></div>

7. **`E24-07`（ORPO 赔率比解析与 KTO 权重带校验）**：当胜出句平均概率 $p_w = 0.6$、落败句 $p_l = 0.25$ 时，按式 `(24-11)` 与 `(24-12)` 计算胜败赔率比 $\mathrm{OR}_\theta$ 与赔率惩罚项；若某线上客服日志中点赞 `400` 条、点踩 `300` 条，取 $\lambda_D = 1.0, \lambda_U = 1.33$，检验是否落在 KTO 安全带 $\frac{\lambda_D n_D}{\lambda_U n_U} \in [1, 4/3]$ 内。

<div id="q-e24-08"></div>

8. **`E24-08`（Talker 专栏边界与五分钟排障诊断）**：按式 `(24-14)` 计算 8 码本 RVQ 在等权、通用多流 SFT 教学示意 `10:1` 与原版 `Moshi` Stage 3 `100:1`（见第 19 章式 `19-6`）提权下第 1 层语义码本的梯度占比；某次微调出现 `train_loss` 骤降至 `0.15` 但静音验证准确率与原音频完全相同，请给出根因排查步骤。

> **接力棒 → 第 25 章（音频理解模型的在线强化学习与无价值网络优化器）**：本章用 MoLoRA、自生成蒸馏、精确 `labels = -100` 掩码、单卡 `28.98 GiB` 四账配方与四大离线偏好算法，把预训练底座调教成了稳定可用的策略起点 $\pi_{\mathrm{ref}}$。当我们需要突破静态离线日志的分布漂移、直接让 Thinker 在多步声学思维链与可验证音频裁判下自我进化时，下一章将全面掀开无价值网络在线强化学习（GRPO / GSPO / DAPO / Dr.GRPO）与异步采样引擎的底层面纱。

---

## 原始资料与延伸阅读

1. **语音税实证、防遗忘与自生成跨模态对齐**：Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal (MoLoRA)* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Gao, Y. et al. (2025), *IFEval-Audio* ([arXiv:2505.16774](https://arxiv.org/abs/2505.16774)); Lu, K.-H. et al. (2025), *DeSTA2.5-Audio: Self-Generated Cross-Modal Alignment* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Lin, Y. et al. (2025), *VERA* ([arXiv:2509.26542](https://arxiv.org/abs/2509.26542)).
2. **多模态思维链、声学幻觉与低秩适配底座**：Hu, E. J. et al. (2022), *LoRA: Low-Rank Adaptation of Large Language Models* (ICLR 2022); Xie, Z. et al. (2025), *Audio-Reasoner (CoTA)* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Xu, J. et al. (2025), *Qwen2.5-Omni & Qwen3-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215), [arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); *HalluAudio* ([arXiv:2604.19300](https://arxiv.org/abs/2604.19300)); Hsu, P.-L. et al. (2024), *Liger Kernel: Efficient Triton Kernels for LLM Training*.
3. **四大离线偏好优化算法与音频对齐变体**：Rafailov, R. et al. (2023), *Direct Preference Optimization (DPO)* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Ethayarajh, K. et al. (2024), *KTO: Model Alignment as Prospect Theoretic Optimization* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)); Hong, J., Lee, N., & Thorne, J. (2024), *ORPO: Monolithic Preference Optimization without Reference Model* (EMNLP 2024); Meng, Y., Xia, M., & Chen, D. (2024), *SimPO: Simple Preference Optimization with a Reference-Free Reward* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)); Gao, X. et al. (2024), *Emo-DPO* ([arXiv:2409.10157](https://arxiv.org/abs/2409.10157)); Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)).
