# 第 12 章 · 多模态指令微调、反遗忘防线与离线偏好优化

🌐 **简体中文** ｜ [English](../chapters_en/12_multimodal-sft-and-preference.md)

> **前置门槛与双轨阅读指引（资料截止：2026-12-25）**：本章属于 **关卡 2b（Gate 2b）**，紧接 [第 11 章（音频数据工程、数据集治理与多模态预训练）](11_data-engineering-and-multimodal-pretraining.md)，默认读者已掌握第 0 章的对数似然、KL 散度与交叉熵基础，以及第 6 章多流全模态主干、第 9 章全双工话轮与第 11 章阶段 1～3 预训练课程。本章聚焦无需在线采样的**多模态 SFT、防遗忘文本回放、无填充变长打包与离线偏好对齐（DPO / SimPO / KTO）**，配套 **10 道纯 NumPy 零 GPU 练习（`E12-01`～`E12-10`）**（统一归口 [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py)）；多卡微调配置与双语 LoRA 实战流程见 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 与 [HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

| 阅读轨道 | 建议覆盖范围 | 配套练习与衔接指引 |
|---|---|---|
| **首遍主干轨（Track A / B 必修）** | §12.1 五大反遗忘防线与文本回放 ODE → §12.2 多流掩码与 `varlen` 打包 → §12.3 离线 DPO / SimPO / KTO → §12.4 | 优先完成 5 道核心题，联动 [Sim-09](../assets/readme/lab/sim09_data_mix_replay.html)，读完衔接 [第 13 章 §13.1](13_audio-reinforcement-learning.md#sec-13-1) |
| **二遍深潜与实战轨（Track B 进阶 / D）** | 展开全章折叠推导证明 + 离线框架 `ms-swift` / `LLaMA-Factory` 对照与实操 | 完成全部 10 道题，联动 [附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)、[HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 与 [HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) |

> **开篇小剧场：走出预训练后的两盆冷水**
>
> - **同一道小学奥数题**：打字输入时模型以 **`74.8%`** 的准确率稳稳答对；换成语音念出来，同一颗大脑的准确率却暴跌至 **`6.1%`**（VERA 实测“语音税”）。
> - **同一条格式指令**：你开口说“用 15 个字以内、按 JSON 槽位回复今天天气”，它却滔滔不绝唠叨 80 个字，还把右花括号忘得一干二净。
> - **问题不在听不见，而在后训练没守住底盘**：如何既把听觉与口语交互练出来，又不把原文本智力冲垮，正是本章要解决的核心难题。

走下 [第 11 章](11_data-engineering-and-multimodal-pretraining.md) 预训练流水线的音频基座，离可用语音助手还隔着第一道后训练关卡——**SFT 灾难性遗忘与离线偏好失配**。直接灌入语音指令会放大“语音税”，冲刷原文本推理能力；未归一化成对似然又会在长短语音上诱发翻号。本章按“守住原文本智力（§12.1）→ 无泄漏多流打包（§12.2）→ 离线偏好对齐（§12.3）→ 选型与练习（§12.4）”推进。

### 本章核心看点速查（看点 → 公式 / 配图 / 代码实验）

| 本章要点 | 对应公式 | 对应配图 / 微模拟器 | 对应实验 / 练习 |
|---|---|---|---|
| 指令遵循评估、五大反遗忘防线与文本回放 ODE（[§12.1](#sec-12-1)） | 式 (12-1)、(12-4)～(12-5) | [Sim-09](../assets/readme/lab/sim09_data_mix_replay.html)（衔接图 55） | [`E12-01`](#e12-01) ～ [`E12-03`](#e12-03) |
| 合成口语对话、多流损失掩码与 `varlen` 打包（[§12.2](#sec-12-2)） | 式 (12-6)～(12-8) | 图 166（衔接图 54、148） | [`E12-04`](#e12-04) ～ [`E12-07`](#e12-07) |
| 离线偏好对齐：DPO 翻号陷阱、SimPO 校正与 KTO（[§12.3](#sec-12-3)） | 式 (12-9)～(12-12) | 图 12-SVG、图 157 | [`E12-08`](#e12-08) ～ [`E12-10`](#e12-10) |

### 本章核心符号速查

| 符号 | 含义与工程角色 | 单位 / 取值范围 |
|---|---|---|
| $p_{\mathrm{ref}},\; p_\theta$（或 $\pi_\theta$） | 冻结参考/教师分布与可训练学生/策略分布 | 词表单纯形或序列条件概率 |
| $\rho,\; \gamma_f,\; \gamma_r,\; r_{\mathrm{txt}}$ | 纯文本回放比例、遗忘速率、恢复速率与文本保留率 | $\rho \in [0,1]$；$\gamma_f,\gamma_r>0$；$r_{\mathrm{txt}}\in[r_{\min},1]$ |
| $m_t^{\mathrm{txt}},\; \alpha_{\mathrm{sem}},\; \alpha_{\mathrm{aco}},\; \mathbb{I}_{\mathrm{aud}}$ | 文本静音掩码、语义/残差码本权重与阶段音频开关 | $m_t^{\mathrm{txt}}\in\{0,0.5,1\}$；典型 `1:10:1`；$\mathbb{I}_{\mathrm{aud}}\in\{0,1\}$ |
| $W_{\mathrm{pad}},\; \mathrm{Speedup}_{\mathrm{attn}}$ | 常规补零填充浪费率与 `varlen` 块对角自注意力加速比 | $W_{\mathrm{pad}}\in[0,1)$；$\mathrm{Speedup}_{\mathrm{attn}}\ge 1$ |
| $\beta_{\mathrm{DPO}},\; \Delta_{\mathrm{DPO}},\; \beta_{\mathrm{SimPO}},\; \gamma$ | DPO 温控与隐式奖励边距；SimPO 缩放因子与显式安全边距 | $\beta>0$；$\gamma>0$；边距以 `nats` 计 |
| $r_{\mathrm{KL}},\; z_0,\; \lambda_D,\; \lambda_U$ | KTO 单样本对数似然比、停梯度基线与正负例权重 | $z_0\ge 0$；典型 $\lambda_D=1.0,\; \lambda_U=1.33$ |

---

<a name="sec-12-1"></a>

## 12.1 多模态指令微调、遵循评估与反遗忘防线

<a name="sec-12-1-1"></a>

### 12.1.1 承接预训练课程与多模态指令遵循诊断

[第 11 章 §11.5（含图 122）](11_data-engineering-and-multimodal-pretraining.md) 已展开五阶段训练课程中的阶段 1～3 预训练蓝图。进入阶段 4 多模态指令微调（SFT）后，评测基准揭示了一项常见病理：在 ASR 与音频选择题上表现优异的模型，面对带字数限制、JSON 槽位或人设切换的口语复杂指令时，遵循率往往明显下滑。

业界据此建立了两条排查与对齐主线：一是用配对音频-文字评测标尺把遵循率退化量出来；二是用自蒸馏或 1 Hz 视听时分模板减少外部风格冲突，以更少语音数据收窄听觉与文本的能力落差。具体基准名称与代表系统速查收入下方折叠卡片，主文优先讲清背后的机制。

<details data-pdf-mode="open-compact"><summary>文献速查：指令遵循标尺与高效率 SFT 代表系统（arXiv 索引）</summary>

- **指令遵循与遗忘定量标尺**：**IFEval-Audio**（Gao et al., `arXiv:2505.16774`）将音频与文字指令配对，检验输出的格式与长度约束；**Speech-IFEval**（Lu et al., `arXiv:2505.19037`）则比较端到端语音模型与原文本级联系统，以遵循率相对差值量化遗忘。
- **高样本效率自蒸馏与全双工微调**：**SALAD**（Cuervo et al., `arXiv:2510.13632`）挑选高不确定度样本配合跨模态教师蒸馏，以逾 10 倍更少的语音数据收窄语音与文本推理落差；**DeSTA2.5-Audio**（Lu et al., `arXiv:2507.02768`）利用 500 万条基座自生成音频问答对消除外部风格冲突；端侧模型 **MiniCPM-o 4.5**（Cui et al., `arXiv:2604.27393`）则在 1 Hz 视听时分复用模板上联合微调听看说三流交互。

</details>

<a name="sec-12-1-2"></a>

### 12.1.2 “语音税”与灾难性遗忘的五大工程防线

把听觉能力注入文本大语言模型时，会同时遇到三类耦合退化：**语音税（Voice Tax）**（同题语音提问准确率远低于文本提问，例如开篇小剧场引用的 VERA 实测 `74.8% → 6.1%`）、**灾难性遗忘**（全参更新语音数据冲刷原有知识与安全边界）以及**任务过拟合**（长时训练短转写会压制长篇推理涌现）。

工程实践沉淀出五道互补的反遗忘防线，分别落在参数隔离、缩放正则、目标分布、数据配比与模块拓扑五个层面（各防线对应的论文 arXiv 出处见下方折叠索引）：

1. **冻结骨干加模态专属适配器（MoLoRA）**：把文本主干 100% 锁定，仅在音频通路激活独立低秩矩阵 $\mathrm{LoRA}_A$ 与投影器；纯文本请求绕过音频支路，从代数结构上保证纯文本分布漂移精确为零（代表：Phi-4-Multimodal、Freeze-Omni）。
2. **SALMONN 激活微调（Activation Tuning）**：LoRA 的等效权重为 $\mathbf{W}' = \mathbf{W} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$——把原主干 $\mathbf{W}$ 想成播音员原声，低秩插件 $\mathbf{B}\mathbf{A}$ 想成外挂音频小喇叭，$\alpha / r$ 就是这块插件的**外挂音量旋钮**。短转写过拟合只是旋钮开太大盖住了原主干：推理期把 $\alpha / r$ 临时拧回约 `2.0` 就能重新听见跨模态涌现，再自生成少量长回答以全缩放微调约 12 步，即可解除抑制。
3. **自生成跨模态上下文蒸馏**：外部人工答案与基座原生语言分布存在偏移。把音频对应转写输入冻结文本基座得到教师分布，用前向 KL 散度拉齐音频学生分布，仅约 3,500 小时通用语料便能以不足百分之一算力超过早期全参模型（代表：DiVA、DeSTA2.5-Audio 与 `DeSTA-AQA5M`）。
4. **约 50% 纯文本回放**：需要全参解冻以获取深度声学推理时，每批梯度须保持半数左右纯文本回放——例如 Moshi 阶段 1 保持 50% 纯文本，MiMo-Audio 采用 2.6T 文本对 2.4T 音频（约 52% 文本），GLM-4-Voice 则从网页文本合成音文交错流。
5. **Thinker–Talker 解耦与稀疏 MoE**：把语义规划留在 Thinker，将高频声学码本预测隔离到独立 Talker，阻断声学残差梯度反向冲刷核心语言表征（代表：Qwen2.5-Omni、Qwen3-Omni）。

<details data-pdf-mode="open-compact"><summary>文献速查：语音税评测与五大反遗忘防线代表论文（arXiv 索引）</summary>

- **语音税评测**：VERA（`arXiv:2509.26542`，原生语音数学准确率 `74.8% → 6.1%`）、VoiceBench（`arXiv:2410.17196`）。
- **五大防线出处**：防线 1 为 Phi-4-Multimodal（`arXiv:2503.01743`）与 Freeze-Omni（`arXiv:2411.00774`）；防线 2 为 SALMONN（`arXiv:2310.13289`）；防线 3 为 DiVA（`arXiv:2410.02678`）与 DeSTA2.5-Audio（`arXiv:2507.02768`）；防线 4 为 Moshi（`arXiv:2410.00037`）、MiMo-Audio（`arXiv:2512.23808`）与 GLM-4-Voice（`arXiv:2412.02612`）；防线 5 为 Qwen2.5-Omni（`arXiv:2503.20215`）与 Qwen3-Omni（`arXiv:2509.17765`）。

</details>

防线三（自生成跨模态上下文蒸馏）的逐 token 前向 KL 损失目标写作：

$$
\mathcal{L}_{\mathrm{distill}}(\theta)
= \frac{1}{L}\sum_{i=1}^{L} D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}\!\left(\cdot \mid \mathbf{X}_t, y_{<i}\right) \,\Big\|\, p_\theta\!\left(\cdot \mid \mathbf{X}_a, y_{<i}\right)\right)
\tag{12-1}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\theta$ | 参数 | 学生侧可训练参数（音频投影器、适配器或解冻权重） | 实参数向量 $\theta \in \mathbb{R}^{P}$ |
| $\mathbf{X}_a,\ \mathbf{X}_t$ | 输入 | 音频编码特征序列与同一条语音对应的文本转写嵌入序列 | $\mathbf{X}_a \in \mathbb{R}^{T_a \times d_{\mathrm{model}}}$，$\mathbf{X}_t \in \mathbb{R}^{T_t \times d_{\mathrm{model}}}$ |
| $y_{<i},\ \cdot,\ \mathcal{V}$ | 条件 | 第 $i$ 步前的回复前缀 $(y_1,\dots,y_{i-1})$、下一 token 占位符与共享词表 | $y_{<i} \in \mathcal{V}^{i-1}$，词表大小 $\lvert \mathcal{V} \rvert$ |
| $p_{\mathrm{ref}}(\cdot \mid \mathbf{X}_t, y_{<i})$ | 基准 | 冻结文本基座在第 $i$ 步输出的下一 token 教师概率分布 | 词表单纯形 $\Delta^{\lvert \mathcal{V} \rvert - 1}$ |
| $p_\theta(\cdot \mid \mathbf{X}_a, y_{<i})$ | 目标 | 参数为 $\theta$ 的音频学生在第 $i$ 步输出的下一 token 概率分布 | 词表单纯形 $\Delta^{\lvert \mathcal{V} \rvert - 1}$ |
| $L,\ D_{\mathrm{KL}}$ | 损失 | 目标回复长度与自然对数前向 KL 散度（分布重合时归零） | $L \in \mathbb{Z}_{\ge 1}$（token）；$D_{\mathrm{KL}}, \mathcal{L}_{\mathrm{distill}} \ge 0$（单位：`nats`） |

> **3 词手算式 `(12-1)`**：假设天气回复下一词表只有 3 个候选 `["晴", "阴", "雨"]`，冻结文本教师给出软概率 $p_{\mathrm{ref}} = [0.7, 0.2, 0.1]$，听完语音的学生给出 $p_\theta = [0.5, 0.3, 0.2]$。逐词代入 $D_{\mathrm{KL}}(p_{\mathrm{ref}} \parallel p_\theta) = \sum p_{\mathrm{ref}} \ln(p_{\mathrm{ref}} / p_\theta)$：
> $$0.7\ln\!\frac{0.7}{0.5} + 0.2\ln\!\frac{0.2}{0.3} + 0.1\ln\!\frac{0.1}{0.2} = +0.2355 - 0.0811 - 0.0693 = \mathbf{0.0851\ \mathrm{nats}}$$
> **为何软概率不伤原文本智力？** 传统硬标签强制把 `"晴"` 推向 `1.0`、把次优合理词 `"阴/雨"` 压成 `0`，会粗暴改写语言主干的语感与知识边界；而前向 KL 只逼着音频分支去照抄冻结教师原本的整条软概率曲线，主干权重纹丝不动就能学会用耳朵对齐原有大脑。

当投影器把声学特征准确映射到等效文本隐空间时，$\mathcal{L}_{\mathrm{distill}}$ 趋近于零，原语言主干无需改动。下表汇总 `E12-03` 8 维线性探针（文本基线 `1.0000`）对五条路线的同场实测：

| 反遗忘方案（`E12-03` 同场实测） | 文本准确率 | 音频准确率 | 分布漂移指标 | 工程特点 |
|---|---:|---:|---:|---|
| 朴素全参微调（无防线） | `0.6750` | `0.7937` | 严重文本掉分 | 语音税最重 |
| `50%` 纯文本回放 | `0.8438` | `0.6813` | 显著缓释掉分 | 适合全参深度续训 |
| SALMONN 12 步激活微调 | `0.7688` | `0.7438` | 轻度回调 | 解除短转写过拟合 |
| **MoLoRA 冻结文本主干** | **`1.0000`** | `0.7375` | 文本 KL 漂移 **`0.0`** | 纯文本零退化硬保证 |
| **自生成 KL 蒸馏（式 `12-1`）** | **`1.0000`** | **`0.8438`** | 跨模态 KL `0.0774` | 兼顾零文本掉分与高音频精度 |

<a name="sec-12-1-3"></a>

### 12.1.3 文本回放遗忘动力学（ODE）与帕累托膝点

多语料域的温度缩放混合调度（$p_d \propto N_d^{1/T_{\mathrm{mix}}}$）及其过采样倍率权衡已在 [第 11 章 §11.5.3（含图 55）](11_data-engineering-and-multimodal-pretraining.md#sec-11-5-3) 完整推导，本节不再重复（公式复核见下方折叠卡片）。进入阶段 4 全参微调后，决定模型成败的核心旋钮是**纯文本回放比例 $\rho \in [0, 1]$**。

<details data-pdf-mode="open-compact"><summary>公式复核：温度缩放多域混合采样与过采样倍率（衔接第 11 章，供 E12-01 核验）</summary>

设有 $D$ 个语料域、规模 $\{N_d\}_{d=1}^{D} > 0$，在混合温度 $T_{\mathrm{mix}} > 0$ 下，对数稳定混合分布与相对过采样倍率、采样香农熵定义为（数值演示见 `E12-01`）：

$$
p_d(T_{\mathrm{mix}})
= \frac{N_d^{1/T_{\mathrm{mix}}}}{\sum_{d'=1}^{D} N_{d'}^{1/T_{\mathrm{mix}}}}
= \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_d - \ln N_{\max})\right)}{\sum_{d'=1}^{D}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_{d'} - \ln N_{\max})\right)}
\tag{12-2}
$$

$$
\kappa_d(T_{\mathrm{mix}}) = \frac{p_d(T_{\mathrm{mix}})}{N_d / \sum_{d'=1}^{D} N_{d'}}, \qquad
H(p) = -\sum_{d=1}^{D} p_d(T_{\mathrm{mix}})\ln p_d(T_{\mathrm{mix}})
\tag{12-3}
$$

其中，$N_d > 0$ 为第 $d$ 个语料域的原始规模（单位：token 或小时，各域同口径），$N_{\max} = \max_{d' \in \{1,\dots,D\}} N_{d'}$ 为最大域规模（用于 log-sum-exp 防上溢），混合温度 $T_{\mathrm{mix}} > 0$（无量纲）；采样概率 $p_d(T_{\mathrm{mix}}) \in (0, 1)$ 且 $\sum_{d=1}^{D} p_d = 1$（无量纲），相对自然占比的过采样倍率 $\kappa_d(T_{\mathrm{mix}}) > 0$（无量纲倍率，$\kappa_d = 1$ 表示不重加权），采样分布香农熵 $H(p) \in [0, \ln D]$（自然对数，单位：`nats`）。

两域手算例 $N = [100, 1]$ 在 $T_{\mathrm{mix}} = 2$ 下得 $p_2 = 1/11 \approx 0.090909$、倍率 $\kappa_2 = 101/11 \approx 9.1818\times$；四域（`2600B / 1800B / 400B / 50B`）在 $T_{\mathrm{mix}} \in \{1, 2, 5\}$ 时方言份额为 `1.031% / 5.869% / 14.777%`，$T_{\mathrm{mix}} = 1000$ 距均匀分布 $L_1 = 0.001364$。训练预算为 $B$ 时，第 $d$ 域平均遍历 $E_d = B p_d / N_d$ 轮。

</details>

**直觉比喻**：全参微调像一场拔河——每步右侧分成**扣分项** $-\gamma_f(1-\rho)(r_{\mathrm{txt}} - r_{\min})$（音频占比 $1-\rho$ 越大、离底线 $r_{\min}$ 越远，往低处拽得越狠）与**补血项** $+\gamma_r\rho(1 - r_{\mathrm{txt}})$（文本回放占比 $\rho$ 越大、离满血 `1` 越远，往回拉得越快）。当扣分等于补血（$\frac{dr_{\mathrm{txt}}}{ds} = 0$）时，解出动态平衡点 $r_{\mathrm{txt}}^{\infty}(\rho)$。

**两行离散第一步手算直觉**（代入下方 $\rho = 0.50,\ \gamma_f = 0.0024,\ \gamma_r = 0.0060,\ r_{\min} \approx 0.3846$）：第 1 步刚从满血 $r_{\mathrm{txt}} = 1.0$ 出发时，补血项为 `0`，扣分项 $-0.0024 \times 0.50 \times (1 - 0.3846) = \mathbf{-0.000738}$，文本保留率开始下滑；等它一路滑到 **`0.8242`** 时，扣分缩为 $-0.0012 \times (0.8242 - 0.3846) = \mathbf{-0.000527}$，补血恰好涨到 $+0.0030 \times (1 - 0.8242) = \mathbf{+0.000527}$，两股力精确抵消、把曲线稳稳锁死在稳态 `0.8242`。

#### 核心式 1：文本回放防遗忘一阶线性 ODE 与双模态闭式解（`E12-02`）

$$
\frac{d r_{\mathrm{txt}}}{ds} = -\gamma_f (1 - \rho)\left(r_{\mathrm{txt}} - r_{\min}\right) + \gamma_r \rho \left(1 - r_{\mathrm{txt}}\right)
\tag{12-4}
$$

其中 $r_{\mathrm{txt}}(s)$ 为第 $s$ 步的归一化文本能力保留率，$\rho \in [0, 1]$ 为纯文本回放比例，$\gamma_f, \gamma_r > 0$ 分别为遗忘率与恢复率。令总弛豫速率 $\lambda_{\mathrm{tot}} = \gamma_f(1 - \rho) + \gamma_r\rho$，按距平衡点偏差指数衰减解出闭式解，并叠加音频习得曲线：

$$
\begin{aligned}
r_{\mathrm{txt}}^{\infty}(\rho) &= \frac{\gamma_r \rho + \gamma_f (1 - \rho) r_{\min}}{\gamma_f (1 - \rho) + \gamma_r \rho}, \qquad
r_{\mathrm{txt}}(S) = r_{\mathrm{txt}}^{\infty}(\rho) + \left(1 - r_{\mathrm{txt}}^{\infty}(\rho)\right) e^{-\lambda_{\mathrm{tot}} S}, \\
\mathrm{Acc}_{\mathrm{txt}}(\rho, S) &= \mathrm{Acc}_{\mathrm{base}}\, r_{\mathrm{txt}}(S), \qquad
\mathrm{Acc}_{\mathrm{aud}}(\rho, S) = \mathrm{Acc}_{\mathrm{ceil}}\left(1 - e^{-\gamma_a (1 - \rho) S}\right)
\end{aligned}
\tag{12-5}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $s,\ S$ | 步数 | 当前训练步与阶段 4 微调总优化步数 | $s \in [0, S]$，$S \in \mathbb{Z}_{\ge 1}$（单位：优化步） |
| $r_{\mathrm{txt}}(s)$ | 状态 | 第 $s$ 步时的归一化文本能力保留率（初值 $r_{\mathrm{txt}}(0) = 1$） | 无量纲 $\in [r_{\min}, 1]$ |
| $\rho$ | 调控 | 每批训练中纯文本回放样本所占比例 | 标量 $\in [0, 1]$ |
| $\gamma_f,\ \gamma_r,\ \gamma_a$ | 系数 | 音频遗忘速率、文本恢复速率与音频技能习得速率 | 正标量（单位：每优化步） |
| $\lambda_{\mathrm{tot}}$ | 中间量 | 总弛豫速率 $\lambda_{\mathrm{tot}} = \gamma_f(1 - \rho) + \gamma_r\rho$ | 正标量（单位：每优化步），控制趋近稳态 $r_{\mathrm{txt}}^{\infty}$ 的快慢 |
| $r_{\min},\ \mathrm{Acc}_{\mathrm{floor}}$ | 边界 | 纯音频长训文本遗忘底线比率 $r_{\min} = \mathrm{Acc}_{\mathrm{floor}} / \mathrm{Acc}_{\mathrm{base}}$ 及对应底线准确率 | $r_{\min} \in (0, 1)$，$\mathrm{Acc}_{\mathrm{floor}} \in (0, \mathrm{Acc}_{\mathrm{base}})$ |
| $\mathrm{Acc}_{\mathrm{base}},\ \mathrm{Acc}_{\mathrm{ceil}}$ | 基准 | 原始纯文本基线准确率与目标音频任务理论上限 | 无量纲比率 $\in (0, 1]$ |
| $\mathrm{Acc}_{\mathrm{txt}},\ \mathrm{Acc}_{\mathrm{aud}}$ | 输出 | 经 $S$ 步回放微调后的文本准确率与音频准确率 | 无量纲比率，$\mathrm{Acc}_{\mathrm{txt}} \in [\mathrm{Acc}_{\mathrm{floor}}, \mathrm{Acc}_{\mathrm{base}}]$，$\mathrm{Acc}_{\mathrm{aud}} \in [0, \mathrm{Acc}_{\mathrm{ceil}})$ |

> **30 秒代入验算**（`E12-02`）：取 $\mathrm{Acc}_{\mathrm{base}} = 0.78$、$\mathrm{Acc}_{\mathrm{floor}} = 0.30$（$r_{\min} \approx 0.3846$）、$\mathrm{Acc}_{\mathrm{ceil}} = 0.86$，$\gamma_f = 0.0024, \gamma_r = 0.0060, \gamma_a = 0.0048, S = 1000$，四档工况见下表（最优膝点 **`ρ* = 0.55`** 吻合 Moshi `50%` 与 MiMo-Audio `52%` 实测）：

| 纯文本回放 $\rho$ | 弛豫速率 $\lambda_{\mathrm{tot}}$ | 平衡点 $r_{\mathrm{txt}}^{\infty}$ | 文本准确率 $\mathrm{Acc}_{\mathrm{txt}}$ | 音频准确率 $\mathrm{Acc}_{\mathrm{aud}}$ | 双模态调和均值 |
|---|---:|---:|---:|---:|---:|
| `0.00`（纯音频） | `0.00240` | `0.3846` | **`0.3435`**（掉 `0.4365`） | `0.8529` | `0.4898` |
| `0.50`（半回放） | `0.00420` | `0.8242` | **`0.6449`** | **`0.7820`** | `0.7069` |
| **`0.55`（最优膝点）** | `0.00438` | `0.8483` | **`0.6631`** | **`0.7608`** | **`0.7086`** |
| `1.00`（纯文本） | `0.00600` | `1.0000` | `0.7800` | `0.0000` | `0.0000` |

<details data-pdf-mode="open-compact"><summary>推导证明：偏差换元求解式 12-4 与严格凹性形成帕累托膝点的机理</summary>

1. **直观换元求解（免积分因子）**：把式 `(12-4)` 右侧按 $r_{\mathrm{txt}}$ 合并，写成 $\frac{d r_{\mathrm{txt}}}{ds} = -\lambda_{\mathrm{tot}}\bigl(r_{\mathrm{txt}} - r_{\mathrm{txt}}^{\infty}(\rho)\bigr)$。定义距稳态的偏差 $u(s) \triangleq r_{\mathrm{txt}}(s) - r_{\mathrm{txt}}^{\infty}(\rho)$，因 $r_{\mathrm{txt}}^{\infty}(\rho)$ 为常数，方程瞬间化为最基础的指数衰减 $\frac{du}{ds} = -\lambda_{\mathrm{tot}} u$，直接解出 $u(S) = u(0) e^{-\lambda_{\mathrm{tot}} S}$。代回初值 $u(0) = 1 - r_{\mathrm{txt}}^{\infty}(\rho)$ 与 $r_{\mathrm{txt}}(S) = r_{\mathrm{txt}}^{\infty}(\rho) + u(S)$，便得到式 `(12-5)`。
2. **严格凹性与膝点来源**：令恢复遗忘比 $\eta_r = \gamma_r / \gamma_f$，改写稳态解为 $r_{\mathrm{txt}}^{\infty}(\rho) = r_{\min} + (1 - r_{\min})\frac{\eta_r \rho}{(1 - \rho) + \eta_r \rho}$。求二阶导得 $\frac{d^2 r_{\mathrm{txt}}^{\infty}}{d\rho^2} = (1 - r_{\min})\frac{-2\eta_r(\eta_r - 1)}{[1 + (\eta_r - 1)\rho]^3}$。只要恢复快于遗忘（$\eta_r > 1$，`E12-02` 中 $\eta_r = 2.5$），二阶导恒为负——文本保留率在低 $\rho$ 段陡升、越过 `0.50` 后迅速趋平，因此双模态调和均值自然在 `0.45～0.60` 间隆起平滑膝点（曲线形态参见 [第 11 章图 55](11_data-engineering-and-multimodal-pretraining.md#sec-11-5-3)）。

</details>

> **失效边界**：固定 5% 文本回放并沿用 `E12-02` 速率，式 `(12-5)` 给出 100 步文本降幅 9.65 个百分点、1000 步降幅 39.20 个百分点；是否触发严重遗忘取决于训练步数、学习率与参数是否隔离，不能仅凭回放比例低于 10% 推断掉分必超 15 个百分点。

![图 12-SVG-2：文本回放遗忘动力学帕累托膝点与五大防遗忘防线作用位置示意](../figures/svg/svg_ch12_replay_ode_knee.svg)

*图 12-SVG-2 导读（三步读懂遗忘膝点）*：① **先看左栏两条对抗曲线**：横轴为纯文本回放占比 $\rho$，随 $\rho$ 增大，文本保留率陡升后趋平、音频习得率缓慢下降，双模态调和均值在 $\rho^* \approx 0.55$ 形成帕累托膝点；② **再盯步数陷阱**：`5%` 低回放在 `100` 步内看似无事，拉长到 `1,000` 步就会触发近 `40 pp` 断崖遗忘；③ **最后看右栏五道防线**：从冻结主干、MoLoRA 隔离、文本回放到 KL 蒸馏，逐层把遗忘风险锁死在上线前。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim09_data_mix_replay.html?embed=1" data-sim-title="Sim-09 真核实验室：多域温度配比与文本回放防遗忘 ODE 帕累托膝点">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-09 真核实验室——多域温度混合与文本回放防遗忘帕累托膝点
      <span class="sim-embed-sub">按需加载 · 实时拖动混合温度 T_mix、文本回放比 ρ_txt 与继续预训练步数 S（100–2000，固定 η_r = 2.5），切换冻结骨干（μ_iso = ∞，见第 11 章式 11-10）开关并在 Tab 3 实时演练长语音 DPO vs SimPO 长度偏置翻号</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim09_data_mix_replay.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Sim-09 三步互动剧本（先看遗忘崩塌，再找黄金膝点）**：① 打开上方微模拟器，直接点击 **`反例 B：零文本回放 ρ_txt=0`**（自动切至 Tab 2），亲眼看到文本保留率在 1,000 步内断崖掉至 `34.35%`（净掉分 `43.65 pp`）；② 把 $\rho_{\mathrm{txt}}$ 滑块缓慢向右拖到 **`0.55`**，观察双模态调和均值拱起峰值 **`70.86%`**；③ 勾选 **`冻结骨干 μ_iso`** 开关，确认纯文本掉分瞬间归零（随后在 §12.3.1 学完 DPO 后，切到 Tab 3 点击 **`反例 C`** 复现长语音翻号 `-1.84`）。
>
> **独立全屏版**：[微模拟器 Sim-09：多域混合温度与文本回放防遗忘实验室](../assets/readme/lab/sim09_data_mix_replay.html)（零安装离线运行）。

---

<a name="sec-12-2"></a>

## 12.2 合成口语对话、多流掩码与无填充序列打包

<a name="sec-12-2-1"></a>

### 12.2.1 野生语料质量门禁衔接（回引第 11 章）

大规模野生音频的六阶段清洗漏斗（Emilia-Pipe、Emilia2、YODAS v3、DuplexChat）、声学去重与四层商业许可门禁已在 [第 11 章 §11.2–§11.4（含图 54）](11_data-engineering-and-multimodal-pretraining.md) 完整展开。进入阶段 4 微调前，只需对入库分片复核时长留存率与干净纯度（质量指标公式与 4,000 条门槛扫描详情收入下方折叠卡片，免与第 11 章重复铺陈）。

<details data-pdf-mode="open-compact"><summary>扩展复核：SFT 入库质量门禁指标与 DNSMOS 阈值扫描（衔接第 11 章图 54，供 E12-04 与 E12-05 核验）</summary>

记清洗前的原始入库片段集合为 $\mathcal{S}_0$，第 $k$ 级清洗闸门（$k = 1, \dots, 6$，对照 Emilia-Pipe `arXiv:2407.05361`）留存的片段集合为 $\mathcal{S}_k \subseteq \mathcal{S}_{k-1}$、留存条数为 $|\mathcal{S}_k| \ge 1$，第 $i$ 条片段时长为 $d_i > 0$（单位：`s`），干净指示量为 $c_i \in \{0, 1\}$（`1` 为干净、`0` 为污染）。时长留存率 $\eta_k \in [0, 1]$、有效纯度 $\mathrm{Prec}_k \in [0, 1]$ 与残余污染率 $\mathrm{Contam}_k \in [0, 1]$ 定义为：

$$
\eta_k = \frac{\sum_{i \in \mathcal{S}_k} d_i}{\sum_{i \in \mathcal{S}_0} d_i}, \qquad
\mathrm{Prec}_k = \frac{1}{|\mathcal{S}_k|}\sum_{i \in \mathcal{S}_k} c_i, \qquad
\mathrm{Contam}_k = 1 - \mathrm{Prec}_k
\tag{12-6}
$$

在 `E12-04` 与 `E12-05` 的 4,000 条模拟质量记录（原始总时长 `15.22 h`）上，六阶段筛后留存 `5.52 h`（时长留存率 `36.24%`），污染率从 `49.20%` 压至 `1.43%`（纯度 `98.57%`），留存平均 DNSMOS 升至 `3.598`、平均 WER 降至 `9.54%`。DNSMOS 门槛从 `2.5` 提到 `3.0` 仅损失 `3.52` 个百分点时长就将纯度从 `93.89%` 拉高至 `98.57%`；若继续抬至 `3.5` 或 `4.0`，留存时长骤降至 `21.65%` 与 `4.15%`，选门槛前须抽听被拒样本，防止误删方言与轻声语音。

</details>

<a name="sec-12-2-2"></a>

### 12.2.2 合成口语对话引擎与多流标签损失掩码

真实世界很难直接收集大规模“助手多轮口语问答”、“中途打断恢复”与“声学思维链”双轨录音，当前 SFT 语料普遍依赖四步合成管线：① **口语化改写**（去除 Markdown 表格与代码块，注入停顿与回馈词，如 **VoiceAssistant-400K** `arXiv:2408.16725`、**InstructS2S-200K** `arXiv:2409.06666`）；② **多音色渲染或纯 token 捷径**（用户轮次用多样零样本克隆音色，助手固定人设音色；**GLM-4-Voice** 则直接用轻量模型从文本生成离散语音 token，跳过昂贵声码器）；③ **双轨全双工混音**（在统一时钟上对齐用户声道 $U(t)$ 与助手声道 $A(t)$，注入插话截断、短回馈与随机房间冲激响应 RIR 增强抗噪稳健性）；④ **声学思维链与难例偏好对构造**（如 **Audio-Reasoner** `arXiv:2503.02318` 的 120 万条 `CoTA` 与 **Step-Audio-EditX** `arXiv:2511.03601` 情感编辑对）。

当双流、多码本数据进入自回归主干计算交叉熵时，**损失掩码与码本加权**直接决定梯度是否被静音与残差淹没。先看**一行三块骨架**，心里就有底：

> **三块骨架**：`总损失 = -(1 / 总有效权重) × 逐帧累加 [ ① 助手文本块 + 音频开关 × ( ② 第1层语义块 + ③ 第2..Q层残差声学块 ) ]`

读懂两条设计细节就全通了：第一，**同一帧内遵循“先词 → 再语义 → 最后残差”的严格条件顺序**——先看历史 $\mathcal{H}_{<t}$ 猜本帧文字 $W_t$，再把刚定好的 $W_t$ 塞进条件预测第 1 层语义码本 $\tilde{V}_{t,1}$，最后带着前 $q-1$ 层补齐高频声学细节 $\tilde{V}_{t,q}$；第二，**`<PAD>` 静音帧为何给 `0.5` 而不是 `0` 或 `1`？** 给 `0` 会让模型学不会闭嘴停顿而一直抢话，给 `1` 又会让对话中大量静音帧稀释实词梯度，按 Moshi 经验折半给 `0.5` 刚好兼顾节拍与语义（用户话筒 $U_t$ 恒置 `0` 屏蔽）。

#### 核心式 2：多流标签损失掩码与阶段音频开关（`E12-06`）

记多流自回归模型的策略条件概率为 $\pi_\theta$（与式 `12-1` 的学生分布 $p_\theta$ 同义，按全局规范 `N5` 统一记作 $\pi_\theta$），序列总步长为 $T$，顶部波浪号 `~` 表示沿码本层级施加固定时间延迟对齐后的音频 token 流（见第 6 章延迟模式）：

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
\tag{12-7}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\pi_\theta$ | 策略 | 多流自回归模型的策略条件概率（与式 `12-1` 的 $p_\theta$ 同义） | 概率值 $\in (0, 1]$，取自然对数 $\ln\pi_\theta \le 0$（`nats`） |
| $T,\ Q$ | 维度 | 对话序列总时间步与音频码本总层数 | 正整数 $T \ge 1$，$Q \ge 1$ |
| $W_t,\ \tilde{V}_{t,q},\ \tilde{V}_{t,<q}$ | 目标 | 第 $t$ 步助手文本 token、第 $q$ 层延迟（`~`）音频码本 token 与前 $q - 1$ 层音频前缀 $(\tilde{V}_{t,1},\dots,\tilde{V}_{t,q-1})$ | 离散索引，$q \in \{1,\dots,Q\}$；用户话筒 $U_t$ 掩码恒为 `0` |
| $\mathcal{H}_{<t}$ | 输入 | 第 $t$ 步之前的多流历史上下文（含用户话筒、助手文本与音频历史） | 严格因果上下文前缀 |
| $m_t^{\mathrm{txt}}$ | 调控 | 助手文本步掩码，正文词取 `1.0`，静音填充 `<PAD>` 折半取 `0.5` | 标量 $\in \{0, 0.5, 1.0\}$ |
| $\alpha_{\mathrm{txt}},\ \alpha_{\mathrm{sem}},\ \alpha_{\mathrm{aco}}$ | 调控 | 文本流、第 1 层语义码本与第 $2..Q$ 层声学残差码本权重 | 正标量，典型 `1 : 10 : 1` |
| $\mathbb{I}_{\mathrm{aud}}$ | 开关 | 阶段音频损失总开关（MiMo-Audio 阶段 1 取 `0`，阶段 2 起取 `1`） | 二值指示量 $\in \{0, 1\}$ |
| $Z_w$ | 归一 | 联合有效权重分母，统一标定文本与激活音频流的梯度总尺度 | 正标量 |

> **30 秒代入验算**：先看下表 4 步极小玩具例（$T = 4, Q = 3, \alpha_{\mathrm{txt}}=1, \alpha_{\mathrm{sem}}=10, \alpha_{\mathrm{aco}}=1, \mathbb{I}_{\mathrm{aud}}=1$）：联合分母 $Z_w = (1.0 + 0.5 + 1.0 + 0.5) + 4 \times (10 + 2 \times 1) = 3.0 + 48.0 = \mathbf{51.0}$，第 1 层语义码本独享音频内 $10 / 12 = \mathbf{83.33\%}$ 权重。再核 `E12-06` 的 8 码本算例（$Q = 8, T = 20$）：阶段 1 音频损精确为 **`0.0`**（文本损 `3.7085`）；阶段 2 开启后语义层占 $10 / (10 + 7) = \mathbf{58.82\%}$ 音频权重，将加权音频损从等权 `4.50774` 压低至 `3.72934`，联合总损失精确为 **`3.72846`**。

| 时间步 $t$ | 用户话筒流 $U_t$ | 助手文本流 $W_t$（$m_t^{\mathrm{txt}}$） | 语义码本 $\tilde{V}_{t,1}$（$\alpha_{\mathrm{sem}}$） | 声学残差 $\tilde{V}_{t,2..3}$（$\alpha_{\mathrm{aco}}$） |
|---|---|---|---|---|
| `t = 1` | 话筒音频（`0` 屏蔽） | `"你好"`（`1.0`） | 语义 token（`10.0`） | 2 层残差（各 `1.0`） |
| `t = 2` | 话筒音频（`0` 屏蔽） | `<PAD>`（`0.5` 降权） | 语义 token（`10.0`） | 2 层残差（各 `1.0`） |
| `t = 3` | 话筒音频（`0` 屏蔽） | `"请问"`（`1.0`） | 语义 token（`10.0`） | 2 层残差（各 `1.0`） |
| `t = 4` | 话筒音频（`0` 屏蔽） | `<PAD>`（`0.5` 降权） | 语义 token（`10.0`） | 2 层残差（各 `1.0`） |

**10:1 语义话语权一句话算术对比**：拿 8 码本单步损失直观算一笔账——假设第 1 层语义码本交叉熵已学到 `3.0`，其余 7 层高熵声学残差均值仍高达 `5.0`。如果 8 层等权平均，音频总损高达 $(3.0 + 7\times 5.0)/8 = \mathbf{4.75}$，梯度几乎全被 7 层声学细节牵着走；改按 `10 : 1` 加权后，音频总损立降至 $(10\times 3.0 + 7\times 5.0)/(10 + 7) = 65/17 \approx \mathbf{3.82}$，把逾半数（`58.82%`）梯度话语权交回决定“说什么词”的语义层。

<details data-pdf-mode="open-compact"><summary>推导证明：联合分母与分支诊断口径的拆分关系</summary>

单分支诊断值分别按 $\sum_t m_t^{\mathrm{txt}}$ 与 $T(\alpha_{\mathrm{sem}} + (Q-1)\alpha_{\mathrm{aco}})$ 独立归一化，因此总损失 $\mathcal{L}_{\mathrm{ms}}$ 正是两分支损失按各自有效权重占比的凸组合：文本分支权重占 $\frac{\sum_t \alpha_{\mathrm{txt}} m_t^{\mathrm{txt}}}{Z_w}$，音频分支占 $\frac{\mathbb{I}_{\mathrm{aud}} T(\alpha_{\mathrm{sem}} + (Q-1)\alpha_{\mathrm{aco}})}{Z_w}$。

</details>

> **失效边界**：若在 8 层以上 RVQ 多流模型中令所有码本等权（$\alpha_{\mathrm{sem}} = \alpha_{\mathrm{aco}} = 1$），其余 7 层高熵声学残差将占据 `87.5%` 音频梯度，导致词义连贯度退化与漏词频发。

![图166 多流 SFT 损失权重矩阵（式 12-7）与抑制语音税的五大反遗忘防线全局示意](../figures/fig166_concept_multistream_sft_mask_antiforget.png)

**三问读懂图 166**：① **上半区 `(a)` 为什么把用户话筒行全部标灰为 `0.0`？** 因为用户音频是外部条件输入而非模型要预测的目标，置零可防模型白耗容量去拟合用户端背景噪声；② **同在音频流内，为何第 1 层语义行权重远高于下方残差层？** 语义层掌管词义与韵律骨架，残差层熵高且多为高频细节，高权聚焦语义层才能保住可懂度；③ **下半区 `(b)` 五道防线如何选型？** 追求纯文本零掉分选 `MoLoRA` 或 `DeSTA` 自蒸馏，需要全参解冻换深层听觉推理则用 `50%` 文本回放加 `Thinker–Talker` 解耦。

<a name="sec-12-2-3"></a>

### 12.2.3 变长打包 `varlen` 块对角注意力与算力节约

顺序 `.tar` 流式分片（WebDataset / Lhotse Shar `arXiv:2110.12561`）与 `cu_seqlens` 块对角无泄漏掩码矩阵的存储 I/O 结构已在 [第 11 章 §11.3.3（含图 148）](11_data-engineering-and-multimodal-pretraining.md#sec-11-3-3) 详述。进入阶段 4 变长口语对话微调，同一批次内常混杂 2 秒短回应与 40 秒长独白；若朴素补零对齐到最长样本，自注意力的二次复杂度 $O(L^2)$ 会把空填充放大成成倍的算力黑洞。

**直觉比喻**：把常规随机补零批想象成用 4 辆 100 座大巴去拉 `[10, 12, 15, 100]` 位乘客，3 辆大巴几乎空跑；而 FlashAttention `varlen` 打包是把所有乘客紧致坐进同一列车厢，再用隐形隔板（`cu_seqlens` 块对角掩码）隔开不同家庭，既满座又不串座。

#### 核心式 3：变长音频批填充浪费率与二次自注意力算力冗余比（`E12-07`）

每条时长为 $d_i$ 秒的音频经帧率 $f_r$ 离散化后，向上取整（不漏尾帧）得真实长度 $L_i = \lceil d_i f_r \rceil$，由此给出常规补零浪费与无填充打包的理论加速比：

$$
W_{\mathrm{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot L_{\max}}, \qquad
\mathrm{Speedup}_{\mathrm{attn}} = \frac{\sum_{b} B_b L_{\max, b}^{2}}{\sum_{i} L_i^{2}}
\tag{12-8}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $d_i,\ f_r$ | 输入 | 第 $i$ 条音频时长与音频编解码离散帧率 | $d_i > 0$（单位：`s`），$f_r > 0$（单位：`Hz`，典型 `12.5` 或 `25`） |
| $L_i$ | 输入 | 第 $i$ 条音频对话经帧率 $f_r$ 离散化后的真实 token 长度 $\lceil d_i f_r \rceil$ | 正整数（token） |
| $B,\ B_b$ | 调控 | 常规固定批次样本数与第 $b$ 个动态批次包含的样本数 | 正整数 |
| $L_{\max},\ L_{\max, b}$ | 状态 | 当前批次内最长样本的长度（补零基准） | 正整数（token） |
| $W_{\mathrm{pad}}$ | 指标 | 常规填充批中被无效 `<PAD>` 占用的 token 比例 | 无量纲 $\in [0, 1)$ |
| $\mathrm{Speedup}_{\mathrm{attn}}$ | 指标 | 块对角无填充打包相对补零批释放的理论自注意力 FLOP 加速比 | 标量 $\ge 1$ |

> **30 秒代入验算**：4 条对话长度 `[10, 12, 15, 100]`（真实共 `137` token），补零膨胀至 `400` token，浪费 $W_{\mathrm{pad}} = 1 - 137/400 = \mathbf{65.75\%}$；注意力计算量由 $10^2 + 12^2 + 15^2 + 100^2 = 10{,}469$ 暴涨至 $4 \times 100^2 = 40{,}000$（冗余 **`3.82×`**）。`E12-07` 的 512 条重尾语料（1～45 s，`12.5 Hz`）三路线对比如下：

| 组批策略（`E12-07`，512 条 `1–45 s` 语料） | 填充浪费 $W_{\mathrm{pad}}$ | 有效利用率 | 注意力 FLOP 加速 | 跨样本泄漏 |
|---|---:|---:|---:|---:|
| 固定 16 条补零批（基线） | `68.49%` | `31.51%` | `1.00×` | `0.0` |
| Lhotse 8 桶动态分桶 | `20.21%` | `79.79%` | `3.87×` | `0.0` |
| **FlashAttention `varlen`（`2048` 容器）** | **`0.90%`** | **`99.10%`** | **`6.53×`** | **`0.0`** |

<details data-pdf-mode="open-compact"><summary>推导证明：块对角因果注意力掩码防跨话语串味的条件</summary>

将多条音频拼接为长度为 $L_{\mathrm{pack}} = \sum_{m=1}^{M} L_m$ 的 1D 序列后，须同步传递累积边界数组 $\mathrm{cu\_seqlens} = [0, L_1, L_1 + L_2, \dots, L_{\mathrm{pack}}]$ 与分段重置的位置索引（每条样本均从位置 $0$ 重新计数 RoPE 相位）。块对角掩码满足 $M_{p,q} = 1$ 当且仅当索引 $p, q$ 属于同一样本区间 $[c_{m-1}, c_m)$ 且 $q \le p$；其余跨样本位置在 Softmax 前置为 $-\infty$，从而保证不同对话间注意力权重之和精确为 `0.0`。

</details>

> **失效边界**：若在未正确传递 `cu_seqlens` 块对角掩码与分段位置编码重置的前提下直接拼接多条音频，跨样本注意力泄漏会把前一段无关录音的音色或底噪混入当前样本，引发严重的跨话语串味幻觉。

---

<a name="sec-12-3"></a>

## 12.3 离线偏好对齐：DPO 翻号陷阱、SimPO 校正与 KTO

经过阶段 4 监督微调后，自回归语音模型仍会受困于**暴露偏差（Exposure Bias）**：训练期教师强制始终提供真值前缀，推理期一旦某一帧声学 token 采样略偏，误差就会滚雪球放大为漏词、复读或干瘪语调。离线偏好优化无需部署昂贵的在线采样与实时裁判，就能直接从静态偏好数据中把模型推向更清晰、自然的发声分布。若需让模型在自主在线采样中探索更优的声学推理链，或把不可微的词错率与全双工插话延迟直接纳入策略梯度优化，请见下一章 [第 13 章 §13.1](13_audio-reinforcement-learning.md#sec-13-1) 的统一在线强化学习框架与算法图谱。

<a name="sec-12-3-1"></a>

### 12.3.1 DPO 闭式隐式奖励与 30 秒长语音时长翻号陷阱

**直接偏好优化（DPO，Rafailov et al., `arXiv:2305.18290`）** 把成对离线偏好 $(x, y_w, y_l)$ 直接转化为监督式二元分类损失，其中偏好序符号 **$y_w \succ y_l$** 精确定义为“在给定同一提示 $x$ 的条件下，人工或裁判判定候选输出 $y_w$（胜出）严格优于 $y_l$（落败）”。音频领域已涌现多条面向语音合成、音效与情感控制的 DPO 变体，次要分支汇总于下方折叠卡片。

<details data-pdf-mode="open-compact"><summary>扩展阅读：音频领域 6 条典型 DPO 变体与应用谱系</summary>

1. **SpeechAlign**（`arXiv:2404.05600`）：以真实语音编码单元为 $y_w$、模型合成序列为 $y_l$，通过迭代偏好优化缩小训推分布差距。
2. **Tango 2 / Diffusion-DPO**（`arXiv:2404.09956`）：在合成 `Audio-alpaca` 偏好对上修复文本到音频扩散模型的声音事件缺失与顺序倒置。
3. **Emo-DPO**（`arXiv:2409.10157`）：构造目标情感演绎与中性演绎偏好对，实现比离散标签更细腻的副语言强弱控制。
4. **INTP 与 FPO**（`arXiv:2505.04113`、`arXiv:2502.02950`）：前者专攻绕口令与语码转换难例；后者针对“整句大多良好、唯独一词读错”改做词/片段级偏好优化。
5. **Qwen2.5/3-Omni Talker 与 ARDM-DPO**（`arXiv:2509.18928`）：前者将 DPO 用于 Talker 韵律稳态对齐，后者推广至自回归扩散混合轨迹。
6. **表达力与风格可控偏好对齐**：**OpenOmni**（`arXiv:2501.04561`）、**Step-Audio-AQAA**（`arXiv:2506.08967`）与 **UltraVoice**（`arXiv:2510.22588`）面向情绪、语速、音量与口音构建多风格口语偏好语料。

</details>

**三行隐式奖励白话顿悟（为何能直接省掉裁判模型）**：
1. 传统 RLHF 先训一个裁判模型打分 $r(x, y)$，再解 KL 正则最优策略，解出 $\pi^*(y\mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp(r(x, y)/\beta_{\mathrm{DPO}})$；
2. 反过来把 $r(x, y)$ 用 $\pi^*$ 表达出来，就得到 $r(x, y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x)$——唯独配分常数 $\ln Z(x)$ 难算，因为它要对全词表所有可能句子求和；
3. DPO 的神来之笔在于**只比同一提示 $x$ 下胜句与败句之差**：两句的 $\beta_{\mathrm{DPO}}\ln Z(x)$ 完全相同、一减恰好精确抵消，于是策略新旧概率比自己就能充当“隐式裁判”，彻底省掉独立奖励模型。

**三句人话读懂 DPO 灵魂**：① **相对增幅（隐式奖励）**：$\ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$ 算的不是绝对好坏，而是新模型比冻结老参考模型“多喜欢这句话多少”；② **二分类交叉熵**：把胜者相对增幅减去败者相对增幅得到边距 $\Delta_{\mathrm{DPO}}$，塞进 $-\ln\sigma(\Delta_{\mathrm{DPO}})$ 做逻辑回归，逼着差值越拉越正；③ **排反推力 $\sigma(-\Delta_{\mathrm{DPO}})$**：梯度里乘着权重 $\sigma(-\Delta_{\mathrm{DPO}})$，一旦把胜败排反（$\Delta_{\mathrm{DPO}} < 0$），推力逼近满额 `1` 猛踩纠错，排对且拉开安全距后自动滑向 `0` 收手。实践里常出现胜败两句相对参考的偏移**同时为负**（称为**似然位移**），这是因为优化器为了迅速压低落败句概率，顺带也把相似词面上的胜出句绝对概率一起拉低了——只要败者跌得比胜者更深，差值仍为正，但长短不等时这一同负偏移正是下文时长翻号的导火索。

#### 核心式 4：DPO 闭式隐式奖励边距、损失函数与自适应梯度（`E12-08`）

$$
\begin{aligned}
\Delta_{\mathrm{DPO}}(\theta; x, y_w, y_l)
&= \beta_{\mathrm{DPO}} \ln\frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)}
 - \beta_{\mathrm{DPO}} \ln\frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}, \\
\mathcal{L}_{\mathrm{DPO}}(\theta)
&= -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[\ln \sigma\!\left(\Delta_{\mathrm{DPO}}(\theta; x, y_w, y_l)\right)\right]
\end{aligned}
\tag{12-9}
$$

式中定义隐式奖励 $r_\theta(x, y) = \beta_{\mathrm{DPO}} \ln\frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$（相差与 $y$ 无关的配分常数），$\Delta_{\mathrm{DPO}} = r_\theta(x, y_w) - r_\theta(x, y_l)$ 为胜出与落败语音的隐式奖励边距，$\mathcal{D}$ 为离线偏好数据分布，$\mathbb{E}[\cdot]$ 为对 $\mathcal{D}$ 取数学期望，$\sigma(u) = \frac{1}{1+e^{-u}}$ 为逻辑斯蒂 Sigmoid 函数。对当前策略的对数似然逐项求偏导，得到自适应加权梯度：

$$
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w \mid x)} = -\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}}), \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_l \mid x)} = +\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}})
\tag{12-10}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathcal{D},\ \mathbb{E}[\cdot]$ | 数据 | 离线成对偏好三元组 $(x, y_w, y_l)$ 的分布与对应数学期望算子 | 静态离线偏好数据集 |
| $y_w \succ y_l$ | 输入 | 严格偏好序关系：给定提示 $x$ 时，胜出语音 $y_w$ 严格优于落败语音 $y_l$ | 成对离散语音或文本序列 |
| $\pi_\theta,\ \pi_{\mathrm{ref}}$ | 策略 | 当前可训练策略与冻结的 SFT 参考策略的条件序列概率 | 序列联合概率，取对数 $\ln\pi \le 0$（`nats`） |
| $\beta_{\mathrm{DPO}}$ | 调控 | KL 锚定温控系数，越大越贴紧参考策略 | 正标量，典型 $0.1 \sim 0.5$ |
| $r_\theta(x, y)$ | 奖励 | 策略隐式奖励 $r_\theta(x, y) = \beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$（略去与 $y$ 无关的配分项） | 实标量（`nats` 尺度） |
| $\Delta_{\mathrm{DPO}}$ | 状态 | 胜败隐式奖励边距 $r_\theta(x, y_w) - r_\theta(x, y_l)$，正值表示当前排序正确 | 实标量（`nats` 尺度） |
| $\sigma(u),\ \sigma(-\Delta_{\mathrm{DPO}})$ | 函数 | 逻辑斯蒂 Sigmoid $\sigma(u) = \frac{1}{1 + e^{-u}}$ 与自适应梯度倍率（排反趋近 `1`，大边距趋近 `0`） | $\sigma(\cdot) \in (0, 1)$，满足 $1 - \sigma(u) = \sigma(-u)$ |

> **30 秒代入验算（基础例 + 纯净长度比例触发的 30 秒翻号）**：
>
> 1. **基础验算**：设 $\beta_{\mathrm{DPO}} = 0.25$，$\ln\pi_\theta(y_w) = -8.0$、$\ln\pi_{\mathrm{ref}}(y_w) = -9.5$、$\ln\pi_\theta(y_l) = -11.0$、$\ln\pi_{\mathrm{ref}}(y_l) = -10.5$，则隐式奖励为 $+0.375$ 与 $-0.125$，边距 $\Delta_{\mathrm{DPO}} = +0.50$，损失 $\ln(1 + e^{-0.50}) \approx \mathbf{0.474077}$，胜者梯度 $-0.25\,\sigma(-0.50) \approx \mathbf{-0.094385}$（`E12-08` 解析梯度与差分误差 `7.18e-11`，初始 $\pi_\theta = \pi_{\mathrm{ref}}$ 时损失精确等于 $\ln 2 \approx 0.693147$）。
> 2. **30 秒纯净长度翻号手算（`25 Hz` 语义流，$\beta_{\mathrm{DPO}} = 0.1$）**：取胜出句当前均似然 `-1.10`、参考 `-1.02`（每 token 相对参考偏移 **`-0.08`**），落败句当前 `-1.35`、参考 `-1.25`（每 token 偏移 **`-0.10`**，跌得更深）。**当两者等长（15 s 对 15 s，`375 vs 375`）时**，胜者总偏移 `-30.00` 优于败者 `-37.50`，边距 $\Delta_{\mathrm{DPO}} = 0.1 \times (-30.00 - (-37.50)) = \mathbf{+0.75 > 0}$（损失 `0.3869`），排序完全正确！但只要**把胜者自然停顿拉长至 30 s（`750 vs 375`，长度比 `2.0×`）**：① 未归一化总似然 `-825.00` 反比败者 `-506.25` 低 `318.75 nats`；② 胜者总偏移被长度拉大成 `-60.00`，边距越零翻号至 $\Delta_{\mathrm{DPO}} = 0.1 \times (-60.00 - (-37.50)) = \mathbf{-2.25 < 0}$（损失飙至 `2.3502`）！只要长度比超过临界值 $|-0.10|/|-0.08| = \mathbf{1.25\times}$，原本完全正确的排序就纯粹因长度比例越零翻号（与图 157 `>1.227×` 越零翻号同源）。
> 3. **三组翻号读数显式口径锚定（彻底防混）**：本章正文与图表里出现的三组负边距均取 $\beta_{\mathrm{DPO}}=0.1$、长度比 `2.0×`，差异仅在长度基数与参考偏移方向——① **`-2.25`** 为本表纯净同向偏移（`750 vs 375 tok`，每 token 偏移 `-0.08` 对 `-0.10`，纯由长度比翻号）；② **`-8.625`** 为下方图 12-SVG 左栏的极端参考反向偏移（同为 `750 vs 375 tok`，胜者偏移 `-0.08` 总 `-60.00` 对败者反向偏移 `+0.07` 总 `+26.25`）；③ **`-1.84`** 为 `E12-08` 与图 157 的短序列反向偏移算例（`160 vs 80 tok`，同取 `-0.08` 对 `+0.07`，总偏移 `-12.8` 对 `+5.6`）。读完本节即可直达 **[Sim-09 Tab 3](../assets/readme/lab/sim09_data_mix_replay.html)**，点击 **`反例 C：2× 长语音 DPO 翻号（Δ=-1.84 < 0）`** 实时拖动长度滑块亲手验算。

| 30 秒 vs 15 秒语音对（`25 Hz`，$\beta_{\mathrm{DPO}}=0.1$） | 长度（token） | 当前均似然 / 总似然 | 参考均似然 / 每 token 偏移 | 相对参考总偏移 | DPO 边距 $\Delta_{\mathrm{DPO}}$ |
|---|---:|---:|---:|---:|---:|
| 等长对照：胜 $y_w$ / 败 $y_l$（15 s vs 15 s） | `375` / `375` | `-1.10` / `-1.35` | `-1.02` (`-0.08`) / `-1.25` (`-0.10`) | `-30.00` / `-37.50` | **`+0.75`**（排序正确） |
| **胜出长句 $y_w$（30 s 自然停顿）** | **`750`** | `-1.10` / **`-825.00`** | `-1.02` / **`-0.08`** | **`-60.00`** | **`-2.25`**（`2.0× > 1.25×` 翻号） |
| **落败短句 $y_l$（15 s 急促抢读）** | `375` | `-1.35` / `-506.25` | `-1.25` / `-0.10` | `-37.50` | 损失升至 `2.3502` |

<details data-pdf-mode="open-compact"><summary>推导证明：吉布斯最优策略反解、梯度链式求导与似然位移防护</summary>

1. **最优策略反解与配分抵消**：令配分函数 $Z(x) = \sum_y \pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})$ 与吉布斯倾斜分布 $\pi^*(y\mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})$。KL 正则目标可改写为 $-\beta_{\mathrm{DPO}} D_{\mathrm{KL}}(\pi \| \pi^*) + \beta_{\mathrm{DPO}}\ln Z(x)$，由 KL 非负性知全局唯一最优策略即 $\pi^*$。两边取对数解得 $r(x,y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x)$；代入布拉德利-特里胜率模型 $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$ 时，$\beta_{\mathrm{DPO}}\ln Z(x)$ 精确相消（完整变分推导见 [附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)）。
2. **梯度求导**：因 $-\ln\sigma(u) = \ln(1 + e^{-u})$，求导得 $\frac{d}{du}(-\ln\sigma(u)) = -\frac{e^{-u}}{1 + e^{-u}} = -\sigma(-u)$，再乘 $\Delta_{\mathrm{DPO}}$ 对 $\ln\pi_\theta(y_w\mid x)$ 与 $\ln\pi_\theta(y_l\mid x)$ 的偏导 $\pm\beta_{\mathrm{DPO}}$，从而导出式 `(12-10)`。
3. **似然位移防护**：式 `(12-9)` 只约束胜败对数似然之差，可能同时拉低胜者与败者的绝对概率并诱发发声劣化。工程上常在 $\mathcal{L}_{\mathrm{DPO}}$ 中叠加轻量胜者 NLL 锚定项 $-\lambda_{\mathrm{NLL}}\frac{1}{|y_w|}\ln\pi_\theta(y_w\mid x)$ 锁住绝对似然下限。

</details>

> **失效边界**：当音频偏好对存在显著时长差异且标注噪声或语速偏置使短句偏多时，未归一化的 DPO 总对数似然会放大长度偏差并压低长句绝对概率，训练后须用同内容不同语速对照组实测停顿与时长分布。

<a name="sec-12-3-2"></a>

### 12.3.2 SimPO 长度均值归一化校正与术语辨析

为了根治上述 30 秒长语音的时长翻号，同时省去把冻结参考模型 $\pi_{\mathrm{ref}}$ 常驻显存的高昂开销，**简单偏好优化（SimPO，Meng et al., `arXiv:2405.14734`）** 直接用**按长度平均的对数似然**充当隐式奖励，并设置显式正目标边距 $\gamma > 0$。

**直觉比喻**：比较一篇 30 秒朗诵和一段 15 秒抢读，如果把整段所有字的扣分加总，长朗诵天然吃亏；SimPO 改为比较“平均每个 token 的发声质量分”，再要求好语音至少比差语音高出一条明确的安全及格线 $\gamma$。

#### 核心式 5：SimPO 长度均值归一化无参考偏好目标（`E12-09`）

$$
\mathcal{L}_{\mathrm{SimPO}}(\theta)
= -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[
\ln\sigma\!\left(
\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w \mid x)
- \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l \mid x)
- \gamma
\right)
\right]
\tag{12-11}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\lvert y_w \rvert,\ \lvert y_l \rvert$ | 归一 | 胜出与落败语音各自的离散 token 序列长度 | 正整数（token） |
| $\frac{1}{\lvert y \rvert}\ln\pi_\theta(y\mid x)$ | 状态 | 序列长度归一化平均对数似然（与推理期逐 token 困惑度直接对齐） | 负实数（nats/token） |
| $\beta_{\mathrm{SimPO}}$ | 调控 | 奖励缩放因子，控制 Sigmoid 斜率与有效梯度幅值 | 正标量，典型 $2.0 \sim 2.5$ |
| $\gamma$ | 调控 | 显式目标安全边距，防止胜败仅靠微小噪声勉强过线就提前衰减梯度 | 正标量 $\gamma > 0$，典型 $0.3 \sim 1.0$ |
| $\Delta_{\mathrm{SimPO}}$ | 状态 | 括号内净边距 $\frac{\beta_{\mathrm{SimPO}}}{\lvert y_w \rvert}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{\lvert y_l \rvert}\ln\pi_\theta(y_l\mid x) - \gamma$ | 实标量 |

> **30 秒代入验算（同一 30 秒长语音 SimPO 校正）**：将上节因长度比翻号的 30 秒长语音（`|y_w| = 750`，总似然 `-825.0`）与 15 秒短语音（`|y_l| = 375`，总似然 `-506.25`）代入式 `(12-11)`（$\beta_{\mathrm{SimPO}} = 2.0, \gamma = 0.3$），与 `E12-09` 的 `160 vs 80` 及 `320 vs 160` 结果严格恒等（缩放不变误差精确 **`0.0`**）：

| 对齐算法（同一 30 s vs 15 s 语音对） | 胜者 $y_w$ 奖励项 | 败者 $y_l$ 奖励项 | 最终净边距 $\Delta$ | 单对损失与排序 |
|---|---:|---:|---:|---|
| **DPO（未归一化求和，$\beta=0.1$）** | `-6.00`（总偏移 `-60.0`） | `-3.75`（总偏移 `-37.5`） | **`-2.25`**（翻号） | `2.3502`（错罚长优解） |
| **SimPO（长度均值，$\beta=2.0, \gamma=0.3$）** | **`-2.20`**（`-825/750×2`） | `-2.70`（`-506.25/375×2`） | **`+0.2000`**（扶正） | **`0.598139`**（排序正确） |

<details data-pdf-mode="open-compact"><summary>推导证明：SimPO 长度均衡梯度、边距阈值与同传术语辨析</summary>

1. **逐 token 尺度对齐的解析梯度**：由 $\frac{d}{du}(-\ln\sigma(u)) = -\sigma(-u)$ 求偏导，胜出侧与落败侧对整句对数似然的偏导分别为 $-\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\sigma(-\Delta_{\mathrm{SimPO}})$ 与 $+\frac{\beta_{\mathrm{SimPO}}}{|y_l|}\sigma(-\Delta_{\mathrm{SimPO}})$，各自除以自身长度使长短语音的单 token 梯度幅值严格对齐。
2. **为何 $\gamma > 0$ 不可省略**：去掉参考模型 $\pi_{\mathrm{ref}}$ 后，若取 $\gamma = 0$，胜者均对数似然仅高出 `0.01` 就会使边距转正并衰减更新推力；设 $\gamma > 0$ 可强迫模型至少拉开 $\gamma / \beta_{\mathrm{SimPO}}$ 的逐 token 质量安全间隔。
3. **术语辨析（SimPO vs SimEvolve）**：本节的 **SimPO**（`arXiv:2405.14734`）是无参考离线偏好优化算法；Tan 等人的同声传译两阶段强化学习论文初版名为 `SimPOTrans`（`arXiv:2610.35042v1`），第二版已更名为 **SimEvolve**（详见第 4 章 §4.3.4），两者属于完全不同的算法体系。

</details>

> **失效边界**：SimPO 移除了参考模型 $\pi_{\mathrm{ref}}$ 的 KL 锚定，在训练步数过长、学习率偏大或偏好数据覆盖面过窄时，更容易发生语调漂移与通用能力退化，生产中需配合早停与较小学习率。

![图 12-SVG 音频 DPO 长度偏置翻号与 SimPO 均值归一化对比](../figures/svg/svg_ch12_dpo_vs_simpo.svg)

**三问读懂图 12-SVG**：

1. **左栏 DPO 为何把 30 秒长优解判成 `-8.625` 负边距？** `25 Hz` 下长优解 $y_w$（`750 tok`）总似然 `-825.00` 比短劣解 $y_l$（`375 tok`、`-506.25`）低 `-318.75 nats`。**口径锚定**：图 12-SVG 左栏采用 `750 vs 375` 的参考反向偏移场景（胜者 `-0.08` 总 `-60.00` 对败者 `+0.07` 总 `+26.25`，$\beta_{\mathrm{DPO}}=0.1$ 放大至 **`-8.625`**），与 §12.3.1 表格同向偏移翻号 **`-2.25`** 及 `E12-08` `160 vs 80` 短例 **`-1.84`** 共指同一长度累加根因。
2. **右栏 SimPO 如何扶正排序？** 先除以各自长度将均值奖励拉回同一标尺（`-2.20` 对 `-2.70`），再扣 $\gamma = 0.30$ 得 $\Delta_{\mathrm{SimPO}} = +0.2000$。
3. **何时改用 SimPO？** 语音时长跨度超 `1.5×` 或显存紧张无法常驻 $\pi_{\mathrm{ref}}$ 时优先选用，也可在 **[Sim-09 Tab 3](../assets/readme/lab/sim09_data_mix_replay.html)** 实时拖动长度交互试算。

<a name="sec-12-3-3"></a>

### 12.3.3 KTO 非配对前景理论偏好与损失厌恶

线上语音客服与 TTS 生产日志里，最容易获取的是海量**孤立二元反馈**（用户对某条破音或错读点踩，或对某条回复点赞），却很难凑齐同一句提示的胜负两版音频。**卡尼曼-特沃斯基优化（KTO，Ethayarajh et al., `arXiv:2402.01306`）** 借鉴前景理论的**损失厌恶**原理——听众对一次刺耳破音的反感远大于对一次正常发音的愉悦——直接用单条标签 $(x, y, s \in \{+1, -1\})$ 完成策略对齐。

**三句人话拆解 KTO 灵魂**：① **$z_0$ 动态及格线**：用同批次平均对数似然比 $\max(0, \operatorname{sg}(\mathbb{E}[r_{\mathrm{KL}}]))$ 充当基准线，看单条语音比本批平均进步高出还是落后；② **$1 - \sigma(\cdot)$ 前景理论有界损失**：损失天然封顶在 $[0, \lambda]$，离群误标日志的导数自动滑向零，且对点踩负例挂 `1.33×` 厌恶重罚；③ **括号反减统一方向**：正例填 $r_{\mathrm{KL}} - z_0$（越高分损失越小），负例反过来填 $z_0 - r_{\mathrm{KL}}$（越低分损失越小），把“推高好音频、压低坏音频”统一成同一个递减损失。

#### 核心式 6：KTO 非配对前景理论非对称损失函数（`E12-10`）

$$
\mathcal{L}_{\mathrm{KTO}}(\theta)
= \mathbb{E}_{(x, y, s)}\!\left[
\mathbb{I}[s=+1]\,\lambda_D\!\left(1 - \sigma\!\left(\beta_{\mathrm{KTO}}(r_{\mathrm{KL}} - z_0)\right)\right)
+ \mathbb{I}[s=-1]\,\lambda_U\!\left(1 - \sigma\!\left(\beta_{\mathrm{KTO}}(z_0 - r_{\mathrm{KL}})\right)\right)
\right]
\tag{12-12}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $s \in \{+1, -1\}$ | 输入 | 单条语音的二元好坏反馈标签（`+1` 获赞正例，`-1` 点踩负例） | 非配对孤立标签 |
| $\mathbb{I}[\cdot]$ | 算子 | 示性函数（条件成立取 `1`，不成立取 `0`），按标签分流正负损失项 | 二值标量 $\in \{0, 1\}$ |
| $r_{\mathrm{KL}}$ | 状态 | 单条样本相对参考策略的对数似然比 $\ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$ | 实标量（`nats`） |
| $\operatorname{sg}(\cdot)$ | 算子 | 停梯度算子（stop-gradient）：前向保持原值，反向传播梯度恒置 `0` | 保持输入维度，阻断梯度回传 |
| $z_0$ | 基准 | 批次停梯度 KL 参考基线 $\max(0, \operatorname{sg}(\mathbb{E}[r_{\mathrm{KL}}]))$ | 非负标量（`nats`），反向传播视为常数 |
| $\lambda_D,\ \lambda_U$ | 调控 | 正例增益权重与负例损失厌恶权重（满足 $\lambda_U > \lambda_D$） | 典型 $\lambda_D = 1.0, \lambda_U = 1.33$ |
| $\beta_{\mathrm{KTO}}$ | 调控 | 价值函数曲率温控系数 | 正标量，典型 $0.1 \sim 0.5$ |

> **30 秒代入验算**：取 $\beta_{\mathrm{KTO}} = 0.2, z_0 = 0.25, \lambda_D = 1.0, \lambda_U = 1.33$，下表拆解 1 条获赞音频与 1 条点踩破音的单条手算（损失厌恶将负例梯度放大 `33%`）。在 `E12-10` 的 6 条不平衡样本（2 正 4 负）上，正例均损 `0.487534`、负例均损 `0.631881`、全批均损 **`0.583765`**，固定 $z_0$ 停梯度后的解析梯度与有限差分误差仅 **`3.70e-11`**。

| 孤立日志样本（$\beta_{\mathrm{KTO}}=0.2, z_0=0.25$） | 对数比 $r_{\mathrm{KL}}$ | 括号方向项 | 厌恶权重 $\lambda$ | 单条 KTO 损失 |
|---|---:|---:|---:|---:|
| **获赞正例（$s = +1$）** | `+1.0` | $0.2\times(1.0 - 0.25) = +0.15$ | `1.00` | **`0.4626`**（推高似然） |
| **点踩破音（$s = -1$）** | `-1.0` | $0.2\times(0.25 - (-1.0)) = +0.25$ | **`1.33`** | **`0.5823`**（加权 `33%` 抑制） |

<details data-pdf-mode="open-compact"><summary>推导证明：KTO 有界抗噪梯度、类失衡区间与音频衍生路线</summary>

1. **有界抗噪导数与 $z_0$ 停止梯度**：令 $u_i = \beta_{\mathrm{KTO}} s_i (r_{\mathrm{KL}} - z_0)$、$\lambda_i \in \{\lambda_D, \lambda_U\}$，固定 $z_0$ 求偏导得 $\frac{\partial\mathcal{L}_{\mathrm{KTO}}}{\partial\ln\pi_\theta(y_i\mid x_i)} = -\lambda_i \beta_{\mathrm{KTO}} s_i\,\sigma(u_i)(1 - \sigma(u_i))$。因为 $\sigma(u_i)(1 - \sigma(u_i)) \le 0.25$ 且在 $|u_i| \to \infty$ 时指数衰减，KTO 天然压制极端误标离群样本；若不对 $z_0$ 停止梯度，优化器会靠虚抬 $z_0$ 来压低负例损失。
2. **类失衡安全带**：当批次中正负样本数分别为 $n_D, n_U$ 时，有效权重比须保持在 $\frac{\lambda_D n_D}{\lambda_U n_U} \in [1,\, 4/3]$，否则多数类会淹没更新诱发塌缩。
3. **音频扩展代表**：**TKTO**（`arXiv:2510.05799`）从非配对数据估计 token 级权重，在日语歧义发音实验中报告字符错误率相对下降 54%；针对主观评分方差与多目标平衡还有 **UNO**（`arXiv:2406.00654`）、**RIO**（`arXiv:2407.02243`）、**MPO**（`arXiv:2509.00685`）以及更早期的 **MusicRL**（`arXiv:2402.04229`）与 **Seed-TTS**（`arXiv:2406.02430`）。

</details>

> **失效边界**：若非配对日志的正负样本比严重偏离 $\frac{\lambda_D n_D}{\lambda_U n_U} \in [1, 4/3]$ 而未同步重调 $\lambda_D / \lambda_U$，或忘记对基线 $z_0$ 施加停止梯度，KTO 训练会出现单边塌缩与发声失真。

![图157 DPO 音频时长缩放导致隐式奖励边界翻号陷阱对比 SimPO 长度不变边界与 KTO 损失厌恶曲线](../figures/fig157_ch10_dpo_duration_bias_simpo_kto.png)

**三问读懂图 157**：① **左栏 `(a)` 曲线在哪一处越过零线进入危险区？** 红实线（未归一化总似然差）在时长比超过 `1.227×` 后跌破零线、至 `2.0×` 达 `-6.80`；**口径锚定**：棕虚线严格对应 `E12-08` 与 `Sim-09 Tab 3` 的 `160 vs 80` 短序列反向偏移场景（$\beta_{\mathrm{DPO}}=0.1$，在 `2.0×` 处跌至 **`-1.84`**，区别于 `750 vs 375` 同向偏移的 `-2.25` 与反向偏移的 `-8.625`）；② **绿线 SimPO 为何保持水平直线？** 长度归一化完全消去了序列步数因子，边距恒稳在 `+0.20`；③ **右栏 `(b)` 如何体现前景理论损失厌恶？** 在相同偏离幅度下，红线（负例 $\lambda_U = 1.33$）始终高于蓝线（正例 $\lambda_D = 1.0$），精确对应正例 `0.4626` 与负例 `0.5823` 的手算差值。

#### 一页横向选型速查表：`DPO / SimPO / KTO` 离线偏好算法对比

| 算法 | 数据形态 | 是否需常驻 $\pi_{\mathrm{ref}}$ | 长度偏置风险与防护 | 最适音频落地场景 |
|---|---|---|---|---|
| **DPO**（式 `12-9`） | 成对胜负 $(x, y_w, y_l)$ | **需要**（显存翻倍） | 高（时长差超 `1.25×` 易翻号）；须配等长采样或胜者 NLL 锚定 | 时长相近的韵律稳态微调、情感强弱对照排序 |
| **SimPO**（式 `12-11`） | 成对胜负 $(x, y_w, y_l)$ | **免 $\pi_{\mathrm{ref}}$**（省半显存） | **零长度偏置**（逐 token 均值缩放不变），须控学习率早停 | 30 s vs 15 s 长短对话、显存吃紧的多模态离线对齐 |
| **KTO**（式 `12-12`） | 孤立单条 $(x, y, \pm 1)$ | **需要**（锚定 $r_{\mathrm{KL}}$） | 中（抗离群误标强）；须对 $z_0$ 停梯度并锁 $\frac{\lambda_D n_D}{\lambda_U n_U}\in[1, 4/3]$ | 线上客服/TTS 零散点赞点踩日志的破音与错读修复 |
| **选型速断** | 有成对看时长，无成对选 KTO | 单卡省显存优先 SimPO | 上线前必测同内容不同语速对照停顿分布 | 需要自主探索不可微 WER/打断时机则转下一章在线 RL |

<a id="omni-mini-8a"></a>

> **Omni-Mini 零 GPU 贯通站 8a / 9（Day 12 · 防语音税文本回放膝点与离线 DPO 梯度）**
> 承接 [站 7](10_voice-agent-engineering.md#omni-mini-7)，本站用纯 NumPy 求解多模态微调期的纯文本回放帕累托膝点，并推算离线成对偏好 `DPO` 的隐式奖励边距与解析梯度（与第 13 章共享代码包 `ch10`）。
>
> - **一键核验参考解**：`python3 -m codes.chapters.ch10.chapter10_experiments --exercise E12-02` 与 `--exercise E12-08`
> - **零泄露动手填空**：在 `codes/chapters/ch10/student/stubs.py` 中完成 `todo_e10_02_text_replay_pareto` 与 `todo_e10_08_dpo_margin_and_grad`，运行 `--mode student --check-student`。
> - **下一站衔接**：当目标变为不可微的 `WER` 或全双工打断窗口时，前往 [第 13 章 · 站 8b](13_audio-reinforcement-learning.md#omni-mini-8b) 切换至在线组采样强化学习。

---

<a name="sec-12-4"></a>

## 12.4 失效边界、选型与框架对照及零 GPU 练习（`E12-01` ～ `E12-10`）

<a name="sec-12-4-1"></a>

### 12.4.1 本章核心机制的一句话可证伪失效边界总账

把多模态 SFT、变长打包与离线偏好对齐推向多卡训练前，按以下五条可证伪判据逐一核查：

1. **文本回放与遗忘**：按相同更新步数比较回放比例与参数隔离方案，分别报告数学、指令遵循与音频任务分数变化；`E12-02` 的遗忘速率仅用于教学建模。
2. **稀缺域重复暴露**：结合训练预算与采样概率核算遍历轮数；若重复暴露增加而留出集指标下降，须排查训测模板重叠。
3. **无块对角掩码的序列打包串味**：把多条音频对话拼入同一长上下文而未正确传入 `cu_seqlens` 块对角掩码与分段位置重置时，跨样本注意力泄漏会引发跨话语音色与噪声串味。
4. **DNSMOS 高门槛误杀**：图 54 在 3.9 时仅留存 6.95% 时长、4.0 时仅留 4.15%，高门槛后须按声线、方言与情感分别核查多样性。
5. **DPO 长度风险与 KTO 失衡**：负边距提示当前排序失配，须用同内容不同语速样本检验训练后时长分布；KTO 批次有效权重比须锁在 `[1, 4/3]` 且对 $z_0$ 停止梯度。

<a name="sec-12-4-2"></a>

### 12.4.2 工程选型矩阵与离线微调框架对照（含 `LLaMA-Factory`）

| 业务场景与核心约束 | 推荐起点路线 | 关键配置与防失效要点 | 跨章与手册衔接 |
|---|---|---|---|
| **零文本掉分语音理解与 SFT** | 冻结主干 + MoLoRA 或自蒸馏（DiVA / DeSTA2.5 / SALAD） | 纯文本请求绕过音频适配器；用 `IFEval-Audio` / `Speech-IFEval` 审计遗忘 | 第 11 章 §11.1；[HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) |
| **全参多模态 SFT 与发声训练** | 约 50% 纯文本回放 + 多流掩码（式 `12-7`）+ `varlen` 打包 | 语义码本加权、`PAD` 折半、强制传 `cu_seqlens` 防跨话语串味 | 第 11 章 §11.5；[HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) |
| **离线 TTS 与风格对话偏好对齐** | 长短差大或省显存选 **SimPO**；孤立日志选 **KTO / TKTO** | 核对同内容语速分布；DPO 加轻量胜者 NLL 锚定防似然位移 | 第 5 章四维奖励；第 13 章在线 RL |

下表汇总离线微调与偏好对齐阶段常用开源框架的分工定位；多卡安装、YAML 配方与端到端双语 LoRA 实操详见 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 与 [HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)：

| 离线训练框架 | 原生音频与全模态覆盖 | 核心离线微调与偏好能力 | 典型选型边界 |
|---|---|---|---|
| **`ms-swift`** | 原生支持 Qwen2-Audio、Qwen2.5/3-Omni、MiniCPM-o 等家族 | 全参/LoRA SFT、DPO / SimPO / KTO、多流打包 | 全模态多卡 SFT 与双语对齐落地最快 |
| **`LLaMA-Factory`** | 面向多模态与语音适配器模型的低门槛 YAML 统一入口 | 单卡/多卡 LoRA、QLoRA、DPO / SimPO / KTO、WebUI | 中小算力科研复现、单卡快速原型与离线偏好消融首选 |
| **`TRL`** | Hugging Face 轻量后训练组件，易与自定义音频编码器拼接 | `SFTTrainer`、`DPOTrainer`、`CPO/SimPO`、`KTOTrainer` | 自定义损失掩码或小规模可控实验验证 |
| **`Lhotse` + `SLAM-LLM`** | 海量音频 Shar 分片、动态分桶与模块化 SpeechLM 编码器套件 | `DynamicCutSampler`、编码器 + 投影器快速消融 | 百万小时数据预处理层与轻量化学术实验 |

<a name="sec-12-4-3"></a>

### 12.4.3 本章 10 道零 GPU 动手练习（`E12-01` ～ `E12-10`）

在仓库根目录执行统一教学入口 `scripts/omni_lab.py`，可在笔记本 CPU 上秒级确定性复现本章全部 10 道实验并输出分步追踪（`--trace`）；底层实现位于 `codes/chapters/ch10/`（等效直调 `.venv/bin/python -m codes.chapters.ch10.chapter10_experiments --exercise E12-02`）：

```bash
.venv/bin/python scripts/omni_lab.py run E12-02 --trace
.venv/bin/python scripts/omni_lab.py run ch12 --list
```

正文保留 5 道紧扣核心公式的主干练习（`E12-02`、`E12-06`、`E12-08`、`E12-09`、`E12-10`），其余 5 道分阶实验收于末段“拓展练习”折叠区。建议先手算或改参预测，再展开各题的提示与答案核对。

<a id="e12-02"></a>

#### E12-02：`[T1 热身 · 脚本复核]` “语音税”文本回放动力学与帕累托膝点

利用式 `(12-4)`～`(12-5)` 的闭式动力学模型，取基础文本准确率 $0.78$、遗忘下限 $0.30$、音频上限 $0.86$，速率 $\gamma_f = 0.0024$、$\gamma_r = 0.0060$、$\gamma_a = 0.0048$，总步数 $S = 1000$。计算纯文本回放比 $\rho \in \{0, 0.50, 1.0\}$ 下的文本准确率、语音税掉分与音频准确率，并在细网格上定位调和均值最优回放比 $\rho^*$。

**动手改参数预测**：在 `voice_tax_replay_retention()` 中将总步数 $S$ 延长至 `5000`（或在 [Sim-09](../assets/readme/lab/sim09_data_mix_replay.html) Tab 2 中将步数滑块拉至上限 `2000`），观察 $\rho = 0$ 的文本准确率如何逼近遗忘底线 `0.30`。

<details><summary>提示</summary>

先换算归一化下限 $r_{\min} = 0.30 / 0.78 \approx 0.3846$，算完保留率 $r_{\mathrm{txt}}(S)$ 再乘回 $0.78$；调和均值 $2ab/(a+b)$ 在任一模态归零时精确塌陷至 `0`。

</details>
<details><summary>关键一步</summary>

代入 $\lambda_{\mathrm{tot}} = \gamma_f(1 - \rho) + \gamma_r\rho$ 与 $S = 1000$ 得三点对照：$\rho = 0$ 时文本 `0.3435`（掉分 `0.4365`）、音频 `0.8529`；$\rho = 0.50$ 时文本 `0.6449`（掉分 `0.1351`）、音频 `0.7820`；$\rho = 1.0$ 时文本 `0.7800`（掉分 `0.0000`）、音频 `0.0000`。

</details>
<details><summary>最终答案</summary>

在步长 `0.01` 的细网格上最大化双模态调和均值，最优帕累托膝点落在 **`ρ* = 0.55`**，联合调和得分达到峰值 **`0.7086`**。

</details>

<a id="e12-06"></a>

#### E12-06：`[T2 手推 · 纸笔手算+脚本复核]` 多流掩码交叉熵（Moshi 降权与 MiMo 阶段切换）

考虑 8 码本多流模型（步长 $T = 20$，文本词表 $32$，音频词表 $64$），其中 $50\%$ 文本步为静音填充并按 $0.5$ 降权；第 1 层语义码本权重 $\alpha_{\mathrm{sem}} = 10.0$，其余 7 层残差码本权重 $\alpha_{\mathrm{aco}} = 1.0$。按式 `(12-7)` 对比阶段 1（关闭音频）与阶段 2（开启音频），并比较加权与等权（$\alpha_{\mathrm{sem}} = 1.0$）下的音频损失及语义权重占比。

**动手改参数预测**：在 `multistream_ce_loss_masked()` 中把 $\alpha_{\mathrm{sem}}$ 提高到 `100.0`，手算第 1 层语义码本在音频梯度中的权重占比。

<details><summary>提示</summary>

单步音频总权重为 $10 + 7 \times 1 = 17$，语义占比即 $10/17$；阶段 2 总损失按联合分母 $Z_w$ 汇总，分支诊断值则按各自分支总权重归一化。

</details>
<details><summary>关键一步</summary>

阶段 1 文本加权损失为 `3.7085`，音频损失精确为 `0.0`；阶段 2 原始语义层损失 `3.03742`，其余 7 层平均 `4.71779`，语义层占音频权重 $10/17 = \mathbf{58.82\%}$。

</details>
<details><summary>最终答案</summary>

阶段 2 加权音频损失降至 **`3.72934`**（等权时抬高至 **`4.50774`**），按式 `(12-7)` 联合分母 $Z_w$ 核算的阶段 2 总损失精确为 **`3.72846`**。

</details>

<a id="e12-08"></a>

#### E12-08：`[T2 手推 · 纸笔手算+脚本复核]` DPO 解析梯度检验与音频时长偏差陷阱

考虑式 `(12-9)`～`(12-10)`，取 $\beta_{\mathrm{DPO}} = 0.2$，$\ln\pi_\theta(y_w) = -10.0$、$\ln\pi_\theta(y_l) = -14.0$、$\ln\pi_{\mathrm{ref}}(y_w) = -12.0$、$\ln\pi_{\mathrm{ref}}(y_l) = -13.0$，手算边距、损失与关于 $\ln\pi_\theta(y_w)$ 的梯度，并验算 $\pi_\theta = \pi_{\mathrm{ref}}$ 的精确损失。再考察 $2:1$ 时长对：长句 $160$ token（当前均似然 $-1.10$、参考 $-1.02$）对短句 $80$ token（当前 $-1.35$、参考 $-1.42$），取 $\beta_{\mathrm{DPO}} = 0.1$，核算未归一化总似然差与失配参考下的 DPO 边距与梯度。

**动手改参数预测**：在 `dpo_loss_and_grad()` 中将 $\beta_{\mathrm{DPO}}$ 从 `0.2` 放大到 `2.0`，观察边距放大 10 倍后梯度权重 $\sigma(-\Delta_{\mathrm{DPO}})$ 如何迅速趋零。

<details><summary>提示</summary>

隐式奖励差为 $(\ln\pi_\theta(y_w) - \ln\pi_{\mathrm{ref}}(y_w)) - (\ln\pi_\theta(y_l) - \ln\pi_{\mathrm{ref}}(y_l))$，注意不要把 $y_l$ 的两个负数减反；整句对数似然等于“长度乘以均对数似然”。

</details>
<details><summary>关键一步</summary>

基础例边距 $\Delta_{\mathrm{DPO}} = 0.2 \times [(-10.0 - (-12.0)) - (-14.0 - (-13.0))] = \mathbf{0.600000}$；长短音频对当前总似然为 `-176.0` 对 `-108.0`（总似然反低 `68.0 nats`），参考总似然为 `-163.2` 对 `-113.6`。

</details>
<details><summary>最终答案</summary>

基础例 DPO 损失 **`0.437488`**，解析梯度 $-0.2\,\sigma(-0.6) = \mathbf{-0.070869}$（与中心有限差分误差 `7.18e-11`）；$\pi_\theta = \pi_{\mathrm{ref}}$ 时损失精确等于 $\ln 2 = \mathbf{0.693147}$（误差 `0.0`）。长短对在参考失配下边距翻号至 **`-1.84`**，两偏导为 **`-0.086295`** 与 **`+0.086295`**。

</details>

<a id="e12-09"></a>

#### E12-09：`[T2 手推 · 纸笔手算+脚本复核]` SimPO 长度归一化奖励与精确缩放不变性

针对 `E12-08` 倒挂的长短音频对（$|y_w| = 160$ 总似然 $-176.0$，$|y_l| = 80$ 总似然 $-108.0$），按式 `(12-11)` 取 $\beta_{\mathrm{SimPO}} = 2.0, \gamma = 0.3$，计算长度归一化奖励、边距与损失，并验证长度与对数似然同步倍增后损失是否严格不变。

**动手改参数预测**：在 `simpo_loss_and_grad()` 中将目标边距 $\gamma$ 从 `0.3` 提高到 `0.8`，预测 $\Delta_{\mathrm{SimPO}}$ 是否变负并加大梯度推力。

<details><summary>提示</summary>

先分别除以各自长度 $|y_w|$ 与 $|y_l|$ 再乘 $\beta_{\mathrm{SimPO}}$，最后减去目标边距 $\gamma$。

</details>
<details><summary>关键一步</summary>

长度归一化奖励 $\hat{r}_w = 2.0 \times (-176.0 / 160) = \mathbf{-2.20}$，$\hat{r}_l = 2.0 \times (-108.0 / 80) = \mathbf{-2.70}$。

</details>
<details><summary>最终答案</summary>

SimPO 净边距扶正为 **`+0.200000`**，损失 $\ln(1 + e^{-0.2}) = \mathbf{0.598139}$；长度与对数似然同步倍增（`-352.0 / 320` 对 `-216.0 / 160`）后逐 token 均值恒等，缩放不变误差精确为 **`0.0`**。

</details>

<a id="e12-10"></a>

#### E12-10：`[T2 手推 · 纸笔手算+脚本复核]` KTO 非成对偏好优化与前景理论损失厌恶梯度

现有 6 条非成对语音（前 2 条正例、后 4 条负例），策略对数似然 $[-8.0, -9.5, -11.0, -10.5, -13.0, -12.0]$，参考对数似然 $[-9.0, -9.5, -10.5, -11.5, -12.0, -11.5]$。按式 `(12-12)` 取 $\beta_{\mathrm{KTO}} = 0.2$、$\lambda_D = 1.0$、$\lambda_U = 1.33$、$z_0 = 0.25$，计算总损失、正负例均损，并校验解析梯度精度。

**动手改参数预测**：在 `kto_loss_and_grad()` 中将 $\lambda_U$ 改为对称的 `1.0`，预测负例均损与总均损的下降幅度。

<details><summary>提示</summary>

正例在 Sigmoid 内填 $\beta_{\mathrm{KTO}}(r_i - z_0)$，负例填 $\beta_{\mathrm{KTO}}(z_0 - r_i)$；求偏导时基线 $z_0$ 停止梯度视为常数。

</details>
<details><summary>关键一步</summary>

对数似然比 $r_i = [+1.0, 0.0, -0.5, +1.0, -1.0, -0.5]$，2 条正例（$\lambda_D = 1.0$）平均损失为 **`0.487534`**。

</details>
<details><summary>最终答案</summary>

4 条负例（$\lambda_U = 1.33$）平均损失抬升至 **`0.631881`**，6 条总平均 KTO 损失为 **`0.583765`**；固定 $z_0$ 停止梯度后，解析梯度与中心有限差分的最大误差仅 **`3.70e-11`**。

</details>

<details><summary>拓展练习：其余 5 道分阶实验与参考解答（E12-01、E12-03、E12-04、E12-05、E12-07）</summary>

<a id="e12-01"></a>

#### E12-01：`[T1 热身 · 纸笔手算+脚本复核]` 温度缩放多域混合与稀缺方言过采样极限

按式 `(12-2)`～`(12-3)` 完成两项核算：① 二域手算例 $N = [100, 1]$ 在 $T_{\mathrm{mix}} = 2$ 下稀缺域占比与过采样倍数；② 四域语料（`2600B / 1800B / 400B / 50B`）在 $T_{\mathrm{mix}} \in \{1, 2, 5\}$ 下方言占比与倍率，及 $T_{\mathrm{mix}} = 1000$ 距均匀分布的 $L_1$ 误差（在 `temperature_scaled_mix()` 中调至 `0.5` 可观察头部集中）。

<details><summary>最终答案</summary>

二域稀缺占比 `1/11 = 0.090909`，相对过采样倍率 `101/11 = 9.181818×`。四域方言占比依次为 `1.031%`（`1.0000×`）、`5.869%`（`5.6926×`）、`14.777%`（`14.3336×`）；$T_{\mathrm{mix}} = 1000$ 距均匀分布 $L_1$ 误差缩至 `0.001364`。

</details>

<a id="e12-03"></a>

#### E12-03：`[T1 热身 · 脚本复核]` 五大反遗忘防线的同场定量对照

在 160 个 8 维 4 分类模拟样本上（基础学习率 `0.15`，80 步；MoLoRA 秩 2 乘 `1.4`；SALMONN 折减 `0.35` 后 `3.5×` 速率追加 12 步；式 `(12-1)` KL 蒸馏分支乘 `0.85 × 0.45`）比较五种防线的样本内表现（在 `molora_activation_distill_compare()` 中提高秩至 `4` 可观察拟合变化）。

<details><summary>最终答案</summary>

朴素全参微调：文本 `0.6750` / 音频 `0.7937`；50% 文本回放：`0.8438` / `0.6813`；SALMONN 激活微调：`0.7688` / `0.7438`；MoLoRA 冻结主干：`1.0000` / `0.7375`（文本 KL 漂移精确 `0.0`）；自生成 KL 蒸馏：`1.0000` / `0.8438`（跨模态 KL `0.0774`）。

</details>

<a id="e12-04"></a>

#### E12-04：`[T1 热身 · 脚本复核]` Emilia-Pipe 六阶段野生音频清洗漏斗审计

在 4,000 条模拟质量记录（总时长 `15.22 h`）上按式 `(12-6)` 模拟六阶段筛选（说话人纯度 `>= 0.80`、时长 `3～30 s`、`WER <= 25%`、`DNSMOS >= 3.0`、`SNR >= 10 dB`），核对留存率、纯度、污染率与声学指标（在 `emilia_quality_funnel_sim()` 中跳过 `S2` 可检验源分离收益）。

<details><summary>最终答案</summary>

总时长由 `15.22 h` 精炼至 `5.52 h`（时长留存率 `36.24%`）；干净纯度从 `50.80%` 升至 `98.57%`，残余污染率从 `49.20%` 压至 `1.43%`；平均 DNSMOS 由 `2.932` 升至 `3.598`，留存平均 WER 为 `9.54%`。

</details>

<a id="e12-05"></a>

#### E12-05：`[T1 热身 · 脚本复核]` DNSMOS 质量门槛的产出率-纯度帕累托扫描

在 `E12-04` 同一批 4,000 条记录上将第 6 阶段 DNSMOS 门槛依次扫描为 `2.0 / 2.5 / 3.0 / 3.5 / 4.0`，对比留存率、纯度与平均 DNSMOS（用 `emilia_threshold_sweep()` 核算 `3.0 → 3.5` 边际代价）。

<details><summary>最终答案</summary>

五档（时长留存率 / 干净纯度 / 平均 DNSMOS）依次为：`2.0` → `40.11% / 93.03% / 3.520`；`2.5` → `39.76% / 93.89% / 3.531`；`3.0` → **`36.24% / 98.57% / 3.598`**（拐点）；`3.5` → `21.65% / 100.00% / 3.806`；`4.0` → `4.15% / 100.00% / 4.155`。

</details>

<a id="e12-07"></a>

#### E12-07：`[T2 手推 · 纸笔手算+脚本复核]` Lhotse 动态分桶与 FlashAttention `varlen` 序列打包

在 512 条重尾对数正态音频（`1～45 s`，`12.5 Hz`）上按式 `(12-8)` 对比固定 16 条补零批、Lhotse 8 桶动态分桶（单批上限 `120 s`）与 FlashAttention `varlen` 打包（`2048` token 容器 + `cu_seqlens` 块对角掩码），核算填充浪费率、自注意力 FLOP 加速比与跨样本泄漏（在 `lhotse_dynamic_bucket_and_varlen()` 中将桶数减为 `2` 可观察浪费回升）。

<details><summary>最终答案</summary>

朴素固定批：浪费 `68.49%`、有效率 `31.51%`、基准 `1.00×`；Lhotse 8 桶：浪费 `20.21%`、有效率 `79.79%`、提速 `3.87×`；FlashAttention `varlen` 打包：浪费 **`0.90%`**、有效率 **`99.10%`**、提速 **`6.53×`**，块对角掩码下跨样本注意力权重之和精确为 **`0.0`**。

</details>

</details>

---

> **本章如果只记住 3 件事**
> 1. **防语音税与遗忘先选隔离再选回放**：追求纯文本零退化优先冻结主干（MoLoRA）或用冻结教师软概率做前向 KL 自蒸馏（式 `12-1`）；必须全参解冻时，用约 `50%～55%` 纯文本回放守住帕累托膝点（式 `12-4`～`12-5`）。
> 2. **多流 SFT 靠权重防淹没、靠 `cu_seqlens` 防串味**：用户话筒置 `0`、文本 `<PAD>` 折半 `0.5`、语义码本相对残差层给 `10 : 1` 话语权（式 `12-7`）；长短音频混批一律用 FlashAttention `varlen` 加分段位置重置（式 `12-8`）。
> 3. **离线偏好按数据形态与时长差三选一**：长短音频差异超 `1.25×` 时未归一化 DPO 会把好长句翻号错罚，优先换无参考长度归一化的 **SimPO**（式 `12-11`）；线上只有孤立点赞点踩日志时改用停梯度基线的 **KTO**（式 `12-12`）。

**实战手册衔接与下一章导航**：

- **多卡 SFT 与离线偏好实战**：完整 `ms-swift` / `LLaMA-Factory` 微调配置见 **[HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)**，500 条双语 `Qwen2.5-Omni` LoRA 端到端全流程见 **[HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)**；KL 正则变分最优策略证明归口 **[附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)**。
- **下一章导航**：离线偏好对齐简洁稳健，但上限受限于静态日志，模型无法自主采样探索更优的声学推理链或全双工插话时机。下一章进入 **[第 13 章：在线音频强化学习、流匹配策略优化与全双工对齐](13_audio-reinforcement-learning.md)**，从三页极简 MDP 与统一在线策略方程起步（§13.1），系统攻克 GRPO / GSPO、音频原生流匹配与扩散 RL（`FlowTTS-GRPO`、`DiffusionNFT`）、DiffRO 与关键窗口全双工对齐 DuplexPO，并可联动离线浏览器实验室 **[Lab 5（GRPO/GSPO、DiffRO 与 WER 韵律对齐实验室）](../assets/readme/lab/lab05_grpo_diffro_alignment.html)** 直观对比离线与在线对齐行为。

---

## 原始资料与延伸阅读

1. **多模态 SFT、指令遵循、防遗忘与流式打包**：Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); He, H. et al. (2024), *Emilia* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361)); Xie, Z. & Wu, C. (2024), *Mini-Omni & VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Fang, Q. et al. (2024), *LLaMA-Omni & InstructS2S-200K* ([arXiv:2409.06666](https://arxiv.org/abs/2409.06666)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)); Wang, X. et al. (2024), *Freeze-Omni* ([arXiv:2411.00774](https://arxiv.org/abs/2411.00774)); Zeng, A. et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025), *Qwen2.5-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)) & *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Gao, Y. et al. (2025), *IFEval-Audio* ([arXiv:2505.16774](https://arxiv.org/abs/2505.16774)); Lu, K.-H. et al. (2025), *Speech-IFEval* ([arXiv:2505.19037](https://arxiv.org/abs/2505.19037)) & *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Lin, Y. et al. (2025), *VERA* ([arXiv:2509.26542](https://arxiv.org/abs/2509.26542)); Cuervo, S. et al. (2025), *SALAD* ([arXiv:2510.13632](https://arxiv.org/abs/2510.13632)); Xiaomi MiMo-Audio Core Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393))。
2. **离线偏好优化与音频生成对齐（DPO / SimPO / KTO）**：Rafailov, R. et al. (2023), *Direct Preference Optimization* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Ethayarajh, K. et al. (2024), *KTO* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)); Cideron, G. et al. (2024), *MusicRL* ([arXiv:2402.04229](https://arxiv.org/abs/2402.04229)); Zhang, D. et al. (2024), *SpeechAlign* ([arXiv:2404.05600](https://arxiv.org/abs/2404.05600)); Majumder, N. et al. (2024), *Tango 2* ([arXiv:2404.09956](https://arxiv.org/abs/2404.09956)); Meng, Y. et al. (2024), *SimPO* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)); Chen, C. et al. (2024), *UNO* ([arXiv:2406.00654](https://arxiv.org/abs/2406.00654)); Anastassiou, P. et al. (2024), *Seed-TTS* ([arXiv:2406.02430](https://arxiv.org/abs/2406.02430)); Hu, Y. et al. (2024), *RIO* ([arXiv:2407.02243](https://arxiv.org/abs/2407.02243)); Gao, X. et al. (2024), *Emo-DPO* ([arXiv:2409.10157](https://arxiv.org/abs/2409.10157)); Luo, R. et al. (2025), *OpenOmni* ([arXiv:2501.04561](https://arxiv.org/abs/2501.04561)); *FPO* ([arXiv:2502.02950](https://arxiv.org/abs/2502.02950)); *INTP* ([arXiv:2505.04113](https://arxiv.org/abs/2505.04113)); Huang, A. et al. (2025), *Step-Audio-AQAA* ([arXiv:2506.08967](https://arxiv.org/abs/2506.08967)); Xia, K. et al. (2025), *MPO* ([arXiv:2509.00685](https://arxiv.org/abs/2509.00685)); *ARDM-DPO* ([arXiv:2509.18928](https://arxiv.org/abs/2509.18928)); Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799)); Tu, W. et al. (2025), *UltraVoice* ([arXiv:2510.22588](https://arxiv.org/abs/2510.22588)); *Step-Audio-EditX* ([arXiv:2511.03601](https://arxiv.org/abs/2511.03601)); Tan, H. et al. (2026), *SimEvolve*（原名 `SimPOTrans`，同声传译两阶段强化学习，区别于 SimPO，[arXiv:2610.35042](https://arxiv.org/abs/2610.35042)）。
