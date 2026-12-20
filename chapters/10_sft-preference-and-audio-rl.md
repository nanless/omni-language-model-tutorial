# 第 10 章 · 多模态微调、偏好优化与音频强化学习

🌐 **简体中文** ｜ [English](../chapters_en/10_sft-preference-and-audio-rl.md)

> **前置门槛与双轨阅读指引**：本章属于 **关卡 2b + 3（Gate 2b+3）**，承接 [第 9 章（音频数据工程与多模态预训练）](09_data-engineering-and-multimodal-pretraining.md)，默认读者已掌握第 0 章的对数似然、KL 散度与交叉熵基础，以及第 9 章的语音缩放律、语料治理与阶段 1～3 预训练架构。正文采用双轨编排：**§10.1～§10.4** 为工程必修主干（多模态 SFT 与防遗忘、微调质量门禁与打包、离线偏好优化、在线可验证/流匹配/可微强化学习），首遍阅读可跳过标有 `[★★ 进阶选读]` 的 **§10.5**。本章配套 **[浏览器互动 Lab 5（GRPO/GSPO、DiffRO 与 DuplexPO 对齐实验室）](../assets/readme/lab/lab05_grpo_diffro_alignment.html)**、**4 段确定性对比试听音频**（[`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)）与 **18 道纯 NumPy 零 GPU 验证练习**（[`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py)）。策略梯度证明归口 [附录 C §22.1](22_appendix-advanced-math.md#sec-22-1)，离散扩散 VRPO 归口 [第 16 章 §16.3](16_continuous-and-diffusion-audio-lm.md#sec-16-3)，真实多卡配方与双语 LoRA 实战归口 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 与 [HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

| 阅读轨道 | 建议覆盖范围 | 配套互动、试听与跳过指引 |
|---|---|---|
| **🌱 首遍主干必读（§10.1–§10.4, §10.6）** | §10.1 SFT 指令遵循与防遗忘 → §10.2 合成对话与打包 → §10.3 一条主方程与离线偏好 → §10.4 在线与可微音频 RL → §10.6 | 边读边操作 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 与 4 段音频；**`§10.1–§10.4` 对第 11 章零依赖** |
| **🔬 二遍进阶选读（§10.5 `[★★]`）** | 全章含 §10.5（DuplexPO、MGRD、2026 后 RLVR 音频 RLHF 与 MoE ZeRO-2/3 显存） | 配合 [附录 C §22.1](22_appendix-advanced-math.md#sec-22-1) 推导、[HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 与 [HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) 复现 |

> **第三部分推荐因果阅读顺序**：**`Ch09 → Ch11 → Ch10 → Ch12`**。先读[第 11 章](11_full-duplex-dialogue.md)可先建立全双工话轮切换的物理直觉，再进入 `§10.5.1 DuplexPO`。按章号顺序阅读 `Ch09 → Ch10 → Ch11` 的读者同样无需提前跳转：`§10.1–§10.4` 对第 11 章**零依赖**，且 `§10.5.1` 开头内置了完整的五态与四物理量自包含卡片。

[第 9 章](09_data-engineering-and-multimodal-pretraining.md) 已经解决了百万小时音频的数据治理、四层许可防线、去重防污与阶段 1～3 四模态预训练课程。然而，刚走下预训练流水线的基座模型离真正可用之间，依然横亘着两道后训练深渊：其一是**指令微调期的遗忘与钝化**——窄任务 SFT 会迅速放大“语音税”、侵蚀纯文本推理并破坏格式遵循；其二是**似然与人类感知的错位**——教师强制交叉熵压不住暴露偏差、声学推理倒置扩展、韵律扁平与全双工抢话。

本章按“先守住旧智力、再统一 RL 框架、最后逐个拆解音频专有旋钮”的由点及面路线展开。§10.1 聚焦多模态 SFT 指令遵循、五大反遗忘防线与回放动力学；§10.2 衔接第 9 章漏斗，解剖合成口语对话、多流掩码与无填充 `varlen` 打包；§10.3 用**一条主音频强化学习方程 + 六大架构旋钮**将全章算法统一到同一张地图，并推导 DPO、SimPO 与 KTO 离线偏好家族。

§10.4 逐一拆解在线可验证强化学习（GRPO / GSPO 与 DAPO 等四大修正）、连续流匹配 RL 与可微 token 优化（DiffRO）；§10.5 剖析全双工关键窗解耦（DuplexPO）、声学锚定过滤（MGRD）、2026 后 RLVR 音频 RLHF 与多卡 MoE 显存稳定；§10.6 汇总失效边界、选型矩阵与 18 道分层零 GPU 练习。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 多模态指令微调、MoLoRA 模态隔离、文本回放与无填充打包（[§10.1–§10.2](#sec-10-1)） | 式 (10-1) ～ 式 (10-8) | 图 166 | [`E10-01`](#e10-01) ～ [`E10-07`](#e10-07) |
| 音频强化学习统一主方程与离线偏好对齐 DPO/SimPO/KTO（[§10.3](#sec-10-3)） | 式 (10-9) ～ 式 (10-12) | 图 123、图 157 | [`E10-08`](#e10-08) ～ [`E10-10`](#e10-10) |
| 在线可验证强化学习：GRPO、零方差坍塌、MoE 序列级 GSPO 与 DiffRO（[§10.4](#sec-10-4)） | 式 (10-13) ～ 式 (10-20) | 图 56、图 151、图 57、图 158 | [`E10-11`](#e10-11) ～ [`E10-14`](#e10-14) |
| 关键窗口全双工强化学习 DuplexPO、声学锚定 MGRD 与防刷分（[§10.5](#sec-10-5)） | 式 (10-21) ～ 式 (10-24) | 图 58、图 124 | [`E10-15`](#e10-15) ～ [`E10-18`](#e10-18) |

---

<a name="sec-10-1"></a>

## 10.1 多模态指令微调、遵循评估与反遗忘防线

<a name="sec-10-1-1"></a>

### 10.1.1 从第 9 章预训练衔接与多模态 SFT 指令遵循

[第 9 章 §9.5（含图 122）](09_data-engineering-and-multimodal-pretraining.md) 已经系统拆解了五阶段训练课程中的阶段 1～3 预训练蓝图，涵盖 Moshi、GLM-4-Voice、Qwen2.5/3/3.5-Omni、Phi-4-Multimodal、MiniCPM-o 4.5 与 MiMo-Audio 的四模态数据调度。本节直接承接阶段 4（多模态与全双工指令微调 SFT），聚焦如何把具备听觉和发声能力的预训练基座，精准塑造为既懂复杂声学指令、又不丧失文本智力的对话系统。

2025～2026 年的多模态微调评测揭示了一项隐蔽病理：许多在 ASR 与音频选择题上高歌猛进的模型，一旦面对带格式约束的口语复杂指令（如字数限定、JSON 槽位、多轮人设切换），遵循率便断崖式下滑。为此，业界确立了两套核心诊断基准与两类高效 SFT 对齐范式：

- **指令遵循与遗忘定量标尺**：**IFEval-Audio**（Gao et al., `arXiv:2505.16774`）将音频与文字指令配对，检验输出的格式、长度等约束；**Speech-IFEval**（Lu et al., `arXiv:2505.19037`）则比较语音模型与基于原文本模型的级联系统，用指令遵循率的相对差衡量遗忘。
- **高样本效率自蒸馏 SFT**：**SALAD**（Cuervo et al., `arXiv:2510.13632`）通过主动挑选高不确定度样本配合跨模态教师蒸馏，以逾 10 倍更少的语音训练数据大幅收窄语音与文本推理落差；**DeSTA2.5-Audio**（Lu et al., `arXiv:2507.02768`）则借 500 万条基座自生成音频问答对实现无外部风格冲突的通用听觉对齐；而端侧全双工模型 **MiniCPM-o 4.5**（Cui et al., `arXiv:2604.27393`）则在 1 Hz 视听时分复用模板上联合微调听看说三流指令交互。

<a name="sec-10-1-2"></a>

### 10.1.2 “语音税”与灾难性遗忘的五大工程防线

把听觉能力注入强大文本大语言模型时，工程师会同时遭遇三类紧密耦合的退化病理：

1. **模态鸿沟与“语音税（Voice Tax）”**：即便语音内容被完整听清，端到端语音大模型在相同逻辑题的语音提问上得分仍大幅低于纯文本提问。例如 VERA（`arXiv:2509.26542`）揭示原生语音数学准确率可从 74.8% 骤降至 6.1%；VoiceBench（`arXiv:2410.17196`）与 $\tau$-Voice 亦系统量化了这条推理落差。
2. **灾难性遗忘（Catastrophic Forgetting）**：在窄分布语音语料（ASR、短指令问答）上直接更新大语言模型全量权重，会迅速覆盖原有世界知识、代码推理与安全对齐能力。
3. **任务过拟合（Task Overfitting）**：即便改用低秩适配（LoRA），长期在短输出转写与字幕任务上微调也会抑制高阶跨模态推理与长篇叙事涌现。

2024～2026 年的工业与学术实践沉淀出**五大互补的反遗忘工程防线**，分别作用于参数隔离、缩放正则、目标分布、数据配比与模块拓扑五个层面：

- **防线一：冻结骨干加模态专属路由适配器（MoLoRA）**。以 **Phi-4-Multimodal**（`arXiv:2503.01743`）与 **Freeze-Omni**（`arXiv:2411.00774`）为代表，将预训练文本主干权重 100% 锁定，仅在音频通路激活独立的低秩适配矩阵 $\mathrm{LoRA}_A$ 与投影器。纯文本请求绕过音频适配器直达原始骨干，从代数结构上保证纯文本推理漂移严格为零。
- **防线二：SALMONN 第三阶段激活微调（Activation Tuning）**。低秩适配（LoRA）的本质是在冻结原权重 $\mathbf{W}$ 旁并联一条小矩阵支路 $\mathbf{W}' = \mathbf{W} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$。**SALMONN**（`arXiv:2310.13289`）发现，在短转写任务上过拟合后，语言主干讲故事的能力并未被擦除，只是被过大的缩放系数 $\alpha / r$ 盖住了原分支的输出信号：在推理期将 $\alpha / r$ 临时折减至约 2.0，跨模态涌现便立刻恢复。据此用折减权重自生成少量长篇回复，再以全缩放系数微调约 12 步，即可永久解除抑制。
- **防线三：自生成跨模态对齐与上下文蒸馏**。外部人工或异构模型编写的音频 SFT 答案与基座大语言模型的原生分布存在偏移，直接做交叉熵微调会强拉语言主干分布。**DiVA**（`arXiv:2410.02678`）将语音对应转写文本送入冻结的文本大模型得到教师输出分布，再通过最小化 KL 散度迫使音频条件化模型直接逼近同一基座的文本输出分布——仅用约 3500 小时通用语料即以不足百分之一的算力（降耗超百倍）超过早期全参模型。**DeSTA2.5-Audio**（`arXiv:2507.02768`）进一步将此思路扩展至 500 万条自生成音频问答样本（`DeSTA-AQA5M`），让模型始终对齐自身的语言分布。
- **防线四：高比例纯文本回放与交错持续预训练**。当业务需要全参数解冻以获取深度声学推理与语音续写能力时，必须在每批梯度更新中维持高比例纯文本回放。经验共识稳定在 **50% 左右**：**Moshi**（`arXiv:2410.00037`）在阶段 1 保持 50% 纯文本批次，**MiMo-Audio**（`arXiv:2512.23808`）采用 **2.6T 文本对 2.4T 音频（约 52% 文本）**，**GLM-4-Voice**（`arXiv:2412.02612`）则从海量网页文本合成音文交错 token 流。
- **防线五：Thinker–Talker 双系统与稀疏 MoE 解耦**。**Qwen2.5-Omni**（`arXiv:2503.20215`）与 **Qwen3-Omni**（`arXiv:2509.17765`）将复杂语义规划留在 Thinker，把高帧率声学码本预测隔离到独立的 Talker，从计算图上阻断细粒度声学残差梯度反向冲刷核心语言表征；在 MoE 主干中，稀疏路由进一步把听觉与文本容量分配到不同专家子集，减轻容量争抢。

对于自生成上下文蒸馏（防线三，承接第 9 章 SALAD 式 `(9-2)` 并展开到多步 SFT 序列），设音频编码特征为 $\mathbf{X}_a$，其对应文本转写或元数据提示为 $\mathbf{X}_t$，冻结文本教师分布为 $p_{\mathrm{ref}}(\cdot \mid \mathbf{X}_t)$，带可训练投影或适配参数的音频学生分布为 $p_\theta(\cdot \mid \mathbf{X}_a)$，逐 token 前向 KL 上下文蒸馏目标写为：

$$
\mathcal{L}_{\mathrm{distill}}(\theta)
= \frac{1}{L}\sum_{i=1}^{L} D_{\mathrm{KL}}\!\left(p_{\mathrm{ref}}\!\left(\cdot \mid \mathbf{X}_t, y_{<i}\right) \,\Big\|\, p_\theta\!\left(\cdot \mid \mathbf{X}_a, y_{<i}\right)\right)
\tag{10-1}
$$

由于教师分布由基座模型自身产生，当音频投影器学到将声学特征映射到等效文本隐空间时，$\mathcal{L}_{\mathrm{distill}}$ 趋近于零而无需改动语言主干原有的风格、安全边界与推理链条。

<a name="sec-10-1-3"></a>

### 10.1.3 温度缩放多域混合与文本回放遗忘动力学

承接 [第 9 章 §9.5.3](09_data-engineering-and-multimodal-pretraining.md#sec-9-5-3) 的预训练配比与图 55 膝点，进入阶段 4 多模态 SFT 多任务混合与文本回放后，工程师仍须拍板两项核心超参：高/低资源任务域的采样权重，以及纯文本回放比例 $\rho_{\mathrm{txt}}$ 应定在 10%、50% 还是 80%。下面按本书五步展开协议给出闭式数学模型与数值验证。

想象在四个水池里舀水配制训练批次：若严格按水池容积比例舀水，占 1% 的稀缺方言在每个 epoch 里几乎见不到面；若强行四个水池均分，小水池很快被反复舀干导致严重过拟合。**温度缩放采样**就是调节容积指数的平滑旋钮。与此同时，持续预训练中的遗忘与回放就像一场拉锯战：音频批次不断把权重拉离纯文本最优点，纯文本回放批次不断把它拉回原点，二者在某个平衡点达成动态稳态。

**极小双域手算算例**（对应实验 `E10-01`）。设仅有两大语料域：高资源域 $N_1 = 100$，低资源域 $N_2 = 1$。自然占比为 $p_2(1) = 1/101 \approx 0.009901$。当混合温度调至 $T_{\mathrm{mix}} = 2$ 时，权重取平方根 $100^{1/2} = 10$ 与 $1^{1/2} = 1$，因此低资源采样概率跃升至：

$$
p_2(2) = \frac{1^{1/2}}{100^{1/2} + 1^{1/2}} = \frac{1}{11} \approx 0.090909, \qquad
\kappa_2(2) = \frac{1/11}{1/101} = \frac{101}{11} \approx 9.1818
$$

只把温度从 1 抬到 2，低资源域的可见度便放大超过 9 倍，而高资源域仍保留 $90.9\%$ 的绝对主导权。

**一般混合分布与遗忘动力学方程**：设有 $D$ 个语料域（此处 $D$ 指语料域个数，区别于第 9 章缩放律中的总 token 预算 $D$），原始规模为 $\{N_d\}_{d=1}^{D}$ 且均大于零，引入混合温度 $T_{\mathrm{mix}} > 0$，定义温度缩放多域混合分布及其对数稳定计算式：

$$
p_d(T_{\mathrm{mix}})
= \frac{N_d^{1/T_{\mathrm{mix}}}}{\sum_{d'=1}^{D} N_{d'}^{1/T_{\mathrm{mix}}}}
= \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_d - \ln N_{\max})\right)}{\sum_{d'=1}^{D}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln N_{d'} - \ln N_{\max})\right)}
\tag{10-2}
$$

其中 $N_{\max} = \max_{d'} N_{d'}$ 用于避免数万亿级 token 直接求幂引发浮点上溢。由式 `(10-2)` 导出第 $d$ 域的相对过采样倍率 $\kappa_d$ 与采样分布香农熵 $H(p)$：

$$
\kappa_d(T_{\mathrm{mix}}) = \frac{p_d(T_{\mathrm{mix}})}{N_d / \sum_{d'=1}^{D} N_{d'}}, \qquad
H(p) = -\sum_{d=1}^{D} p_d(T_{\mathrm{mix}})\ln p_d(T_{\mathrm{mix}})
\tag{10-3}
$$

再建立文本回放比例 $\rho \in [0, 1]$ 下的遗忘与习得两态线性弛豫动力学。记归一化文本能力保留率为 $r_{\mathrm{txt}}(s) \in [r_{\min}, 1]$，其中初值 $r_{\mathrm{txt}}(0) = 1$，完全遗忘底线 $r_{\min} = \mathrm{Acc}_{\mathrm{floor}} / \mathrm{Acc}_{\mathrm{base}}$。每个优化步中，占比 $1 - \rho$ 的音频更新以遗忘率 $\gamma_f$ 把保留率拉向 $r_{\min}$，占比 $\rho$ 的文本回放以恢复率 $\gamma_r$ 把保留率拉回 $1$：

$$
\frac{d r_{\mathrm{txt}}}{ds} = -\gamma_f (1 - \rho)\left(r_{\mathrm{txt}} - r_{\min}\right) + \gamma_r \rho \left(1 - r_{\mathrm{txt}}\right)
\tag{10-4}
$$

将式 `(10-4)` 右侧按 $r_{\mathrm{txt}}$ 合并，记总弛豫速率 $\lambda_{\mathrm{tot}} = \gamma_f (1 - \rho) + \gamma_r \rho$，并定义稳态均衡值 $r_{\mathrm{txt}}^{\infty}(\rho) = \frac{\gamma_r \rho + \gamma_f (1 - \rho) r_{\min}}{\lambda_{\mathrm{tot}}}$。

原方程由此整理为标准一阶线性微分方程 $\frac{d r_{\mathrm{txt}}}{ds} + \lambda_{\mathrm{tot}} r_{\mathrm{txt}} = \lambda_{\mathrm{tot}} r_{\mathrm{txt}}^{\infty}(\rho)$。

方程两边同乘积分因子 $e^{\lambda_{\mathrm{tot}} s}$，左侧恰好凑成乘积导数 $\frac{d}{ds}\bigl(e^{\lambda_{\mathrm{tot}} s} r_{\mathrm{txt}}(s)\bigr)$；自 $s = 0$ 积分至 $S$ 并代入初值 $r_{\mathrm{txt}}(0) = 1$：

$$
\left.e^{\lambda_{\mathrm{tot}} s}\, r_{\mathrm{txt}}(s)\right|_{0}^{S}
= e^{\lambda_{\mathrm{tot}} S} r_{\mathrm{txt}}(S) - 1
= r_{\mathrm{txt}}^{\infty}(\rho)\!\left(e^{\lambda_{\mathrm{tot}} S} - 1\right)
$$

两边同乘 $e^{-\lambda_{\mathrm{tot}} S}$ 移项，再叠加音频技能指数习得曲线 $a_{\mathrm{aud}}(S)$，便得到精确闭式解：

$$
\begin{aligned}
r_{\mathrm{txt}}^{\infty}(\rho) &= \frac{\gamma_r \rho + \gamma_f (1 - \rho) r_{\min}}{\gamma_f (1 - \rho) + \gamma_r \rho}, \qquad
r_{\mathrm{txt}}(S) = r_{\mathrm{txt}}^{\infty}(\rho) + \left(1 - r_{\mathrm{txt}}^{\infty}(\rho)\right) e^{-\lambda_{\mathrm{tot}} S}, \\
\mathrm{Acc}_{\mathrm{txt}}(\rho, S) &= \mathrm{Acc}_{\mathrm{base}}\, r_{\mathrm{txt}}(S), \qquad
\mathrm{Acc}_{\mathrm{aud}}(\rho, S) = \mathrm{Acc}_{\mathrm{ceil}}\left(1 - e^{-\gamma_a (1 - \rho) S}\right)
\end{aligned}
\tag{10-5}
$$

**退化极限与实验自检**：

1. **混合温度与稀缺域遍历次数（`E10-01`）**。记全池规模为 $N_{\mathrm{tot}}$。温度为 1 时按自然比例采样，温度趋于无穷时均匀采样。温度趋于零时，式 (10-2) 中小于最大规模的项都趋于零。若有 $m$ 个并列最大域，每个最大域的极限概率为 $1/m$，熵趋于 $\ln m$。只有 $m=1$ 时熵才趋于零。训练预算为 $B$ 时，第 $d$ 域平均遍历 $E_d=Bp_d/N_d=B\kappa_d/N_{\mathrm{tot}}$ 轮。取四域规模 2600B、1800B、400B、50B，预算 4850B。温度为 1、2、5 时，方言域份额依次为 1.031%、5.869%、14.777%，约合 1、5.69、14.33 轮。温度为 1000 时，与均匀分布的 $L_1$ 距离为 0.001364。
2. **回放边界与凹性机理（`E10-02`）**：令恢复与遗忘速率之比为 $\eta_r = \gamma_r / \gamma_f$，将式 `(10-5)` 中 $r_{\mathrm{txt}}^{\infty}(\rho)$ 分子分母同除 $\gamma_f$，可改写为 $r_{\mathrm{txt}}^{\infty}(\rho) = r_{\min} + (1 - r_{\min})\frac{\eta_r \rho}{(1 - \rho) + \eta_r \rho}$。对其关于 $\rho$ 求二阶导得 $\frac{d^2 r_{\mathrm{txt}}^{\infty}}{d\rho^2} = (1 - r_{\min})\frac{-2\eta_r(\eta_r - 1)}{[1 + (\eta_r - 1)\rho]^3}$。只要恢复快于遗忘（$\eta_r > 1$，`E10-02` 中 $\eta_r = 0.0060 / 0.0024 = 2.5$），二阶导严格为负，故 $r_{\mathrm{txt}}^{\infty}(\rho)$ 呈严格凹曲线——文本保留率在低 $\rho$ 段陡升、过 $\rho \approx 0.50$ 后迅速趋缓，自然托出帕累托膝点。当 $\rho = 1$ 时文本恒保 `0.7800` 而音频为 `0.0`；当 $\rho = 0$ 时音频达 `0.8529` 而文本跌至 `0.3435`（掉分 `0.4365`）；$\rho = 0.50$ 时文本保住 `0.6449` 且音频达 `0.7820`，调和均值在 $\rho^* = 0.55$ 达峰 `0.7086`，契合 Moshi（50%）与 MiMo-Audio（52%）实测区间。
3. **五大防线同场数值检验（`E10-03`）**：在 8 维双模态干扰线性探针上（纯文本基线 `1.0000`），朴素全参微调虽拿到 `0.7937` 音频准确率，却让文本跌至 `0.6750`；50% 文本回放把文本拉回 `0.8438`；SALMONN 折减加 12 步激活微调将文本恢复至 `0.7688`；MoLoRA 冻结主干实现精确 `0.0` 文本 KL 漂移（文本 `1.0000`、音频 `0.7375`）；自生成 KL 上下文蒸馏在保持文本 `1.0000` 的同时拿下最高音频准确率 `0.8438`（跨模态 KL 压低至 `0.0774`）。

**图示衔接（第 9 章图 55）**：上述温度混合与文本回放帕累托曲线已统一收编至 **[第 9 章 §9.5.3 图 55](09_data-engineering-and-multimodal-pretraining.md#sec-9-5-3)**：左图展示混合温度 $T_{\mathrm{mix}}$ 如何把稀缺方言条带平滑拉宽并警示过度重复记忆；右图在同一横轴 $\rho_{\mathrm{txt}}$ 上叠绘双模态曲线，直观标定 `0.45～0.55` 帕累托膝点。

> **本节失效边界**。固定 5% 文本回放，沿用 `E10-02` 的初值和速率，式 (10-5) 给出的文本准确率降幅在 100 步时为 9.65 个百分点，1000 步时为 39.20 个百分点。仅凭回放比例低于 10%，推不出损失必定超过 15 个百分点。对稀缺域，遍历次数只能反映重复暴露程度，是否记忆了原句还要在留出数据上另测。

---

<a name="sec-10-2"></a>

## 10.2 微调数据质量门禁、合成口语对话与无填充序列打包

<a name="sec-10-2-1"></a>

### 10.2.1 野生语料清洗衔接（→ 第 9 章）与 SFT 质量门禁

大规模野生音频语料的完整六阶段清洗架构（Emilia-Pipe、Emilia2、YODAS v3、DuplexChat）、声学 MinHash 去重、评测防污染与四层商业许可门禁，均已专章系统展开于 **[第 9 章 §9.2–§9.4（含图 54）](09_data-engineering-and-multimodal-pretraining.md)**。在进入阶段 4 多模态微调与音色精调前，工程师仍需对入库 SFT 分片执行严格的产出率（Yield）与干净纯度（Precision）量化验收。

记第 $k$ 级清洗或质检闸门（$k=1,\dots,6$，对照 **Emilia-Pipe** `arXiv:2407.05361`）留存的片段集合为 $\mathcal{S}_k \subseteq \mathcal{S}_{k-1}$，片段时长为 $d_i$，真实高可用干净指示量为 $c_i \in \{0, 1\}$。时长存活率 $\eta_k$、有效纯度 $\mathrm{Prec}_k$ 与残余噪声污染率 $\mathrm{Contam}_k$ 定义为：

$$
\eta_k = \frac{\sum_{i \in \mathcal{S}_k} d_i}{\sum_{i \in \mathcal{S}_0} d_i}, \qquad
\mathrm{Prec}_k = \frac{1}{|\mathcal{S}_k|}\sum_{i \in \mathcal{S}_k} c_i, \qquad
\mathrm{Contam}_k = 1 - \mathrm{Prec}_k
\tag{10-6}
$$

`E10-04` 与 `E10-05` 用 4,000 条模拟质量记录演示如何读[第 9 章图 54](09_data-engineering-and-multimodal-pretraining.md#sec-9-3-2)。按片段计，污染率由 49.20% 降至 1.43%。按时长计，保留率为 36.24%。保留片段的平均 DNSMOS 为 3.598，平均 WER 为 9.54%。将 DNSMOS 门槛从 3.0 提到 3.5 时，要同时看损失的时长和提高的纯度。选择实际门槛还需抽听被剔除的片段，检查方言和低声说话等情形是否被过度过滤。

<a name="sec-10-2-2"></a>

### 10.2.2 合成口语对话引擎与多流交叉熵掩码

真实世界几乎不存在现成的大规模“助手多轮口语问答”、“自然中途打断恢复”与“结构化声学思维链”录音。2024～2026 年几乎所有 SFT 与对话对齐语料都依赖**四阶段合成语音数据引擎**：

1. **文本口语化改写（去 Markdown 化）**：原始文本大模型对话充满表格、项目符号、代码块、网址与书面长句，直接送入语音合成会显得极其生硬。第一步由改写大模型将其转为口语剧本：展开数字与缩写、去除视觉排版、切短从句，并自然注入停顿衔接词与听者回馈词（如“嗯哼”“明白”“等一下”）。典型代表包括 **VoiceAssistant-400K**（Mini-Omni，`arXiv:2408.16725`）与 **InstructS2S-200K**（LLaMA-Omni，`arXiv:2409.06666`）。
2. **多说话人表达力渲染与无声码器捷径**：用户轮次用多样化零样本克隆音色渲染（覆盖性别、年龄、口音与语速），助手轮次则固定目标人设音色。例如 Moshi 先录 170 小时脚本训练专属 TTS，再批量合成超 2 万小时对话语料；Step-Audio 通过生成式数据引擎覆盖方言与情绪。在万亿 token 持续预训练阶段，**GLM-4-Voice**（`arXiv:2412.02612`）开创了**纯 token 捷径**：用轻量文本到 token 模型直接从海量网页文本合成离散语音流，彻底跳过昂贵的神经声码器波形渲染。
3. **全双工双轨声学混音**：在统一物理时钟上对齐用户声道 $U(t)$ 与助手声道 $A(t)$：在打断时刻 $t_{\mathrm{int}}$ 截断助手当前文本与音频并叠加提前到达的用户插话语音，随后接续上下文感知恢复轮次；在非抢话点插入短促回馈词（如“对”“嗯”）同时保持助手继续讲述；并按随机信噪比卷积房间冲激响应（RIR）与背景人声噪声以强化鲁棒性。
4. **声学思维链与偏好对合成**：如 **Audio-Reasoner**（`arXiv:2503.02318`）的 120 万条结构化 `CoTA`、**Tango 2**（`arXiv:2404.09956`）的 `Audio-alpaca`、**INTP**（`arXiv:2505.04113`）面向绕口令与语码转换的难例偏好对，以及 **Step-Audio-EditX**（`arXiv:2511.03601`）的大边距情感编辑对。

当这些多流、多码本与多阶段数据进入自回归骨干计算交叉熵损失时，**损失掩码与码本加权**直接决定训练成败。以 Moshi 的双流多码本架构与 MiMo-Audio 的阶段切换为例，记第 $t$ 步的文本流 token 为 $W_t$、助手端第 $q\in\{1,\dots,Q\}$ 层延迟码本 token 为 $\tilde{V}_{t,q}$（用户输入声道 token $U_t$ 来自外部话筒，**损失掩码恒置为零**），综合多流掩码交叉熵定义为：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{ms}}(\theta)
&= -\frac{1}{Z_w}\sum_{t=1}^{T}\Biggl[
\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}}\ln \pi_\theta\!\left(W_t \mid \mathcal{H}_{<t}\right) \\
&\qquad + \mathbb{I}_{\mathrm{aud}}\Biggl(
\alpha_{\mathrm{sem}}\ln \pi_\theta\!\left(\tilde{V}_{t,1}\mid \mathcal{H}_{<t}, W_t\right) \\
&\qquad\qquad + \sum_{q=2}^{Q}\alpha_{\mathrm{aco}}\ln \pi_\theta\!\left(\tilde{V}_{t,q}\mid \mathcal{H}_{<t}, W_t, \tilde{V}_{t,<q}\right)
\Biggr)
\Biggr], \\
Z_w &= \sum_{t=1}^{T}\alpha_{\mathrm{txt}}\, m_t^{\mathrm{txt}} + \mathbb{I}_{\mathrm{aud}}\, T\!\left(\alpha_{\mathrm{sem}} + (Q - 1)\alpha_{\mathrm{aco}}\right)
\end{aligned}
\tag{10-7}
$$

式 `(10-7)` 乍看包含多重求和，但拆进一个**4 步极小玩具表**就一目了然：设 $T = 4$（含 2 个正文词与 2 个静音 `<PAD>`）、$Q = 3$ 层码本，取 $\alpha_{\mathrm{txt}} = 1, \alpha_{\mathrm{sem}} = 10, \alpha_{\mathrm{aco}} = 1, \mathbb{I}_{\mathrm{aud}} = 1$：

| 时间步 $t$ | 用户话筒流 $U_t$（掩码） | 助手文本流 $W_t$（$m_t^{\mathrm{txt}}$） | 语义码本 $\tilde{V}_{t,1}$（$\alpha_{\mathrm{sem}}$） | 声学残差 $\tilde{V}_{t,2..3}$（$\alpha_{\mathrm{aco}}$） |
|---|---|---|---|---|
| `t = 1` | 话筒音频（**`0` 忽略**） | `"你好"`（**`1.0`**） | 语义 token（**`10.0`**） | 2 层残差（各 **`1.0`**） |
| `t = 2` | 话筒音频（**`0` 忽略**） | `<PAD>`（**`0.5` 降权**） | 语义 token（**`10.0`**） | 2 层残差（各 **`1.0`**） |
| `t = 3` | 话筒音频（**`0` 忽略**） | `"请问"`（**`1.0`**） | 语义 token（**`10.0`**） | 2 层残差（各 **`1.0`**） |
| `t = 4` | 话筒音频（**`0` 忽略**） | `<PAD>`（**`0.5` 降权**） | 语义 token（**`10.0`**） | 2 层残差（各 **`1.0`**） |

手算该表的联合分母：$Z_w = (1.0 + 0.5 + 1.0 + 0.5) + 4 \times (10 + 2 \times 1) = 3.0 + 48.0 = 51.0$。每一步音频内部，第 1 层语义码本独享 $10 / 12 = 83.33\%$ 权重，彻底避免高频声学残差淹没词义。

式 `(10-7)` 浓缩了三项经过大规模验证的工业配方，其中联合归一化分母 $Z_w$ 汇总了文本与激活音频流的全部有效权重，而单分支诊断指标则分别按 $\sum_t m_t^{\mathrm{txt}}$ 与 $T(\alpha_{\mathrm{sem}} + (Q-1)\alpha_{\mathrm{aco}})$ 独立归一化。第一，对话时间轴里静音与词间填充（`PAD`）占比极高，Moshi 将文本填充步掩码 $m_t^{\mathrm{txt}}$ 折半为 `0.5`（正文 token 为 `1.0`），防止梯度被空白帧稀释。

第二，第一层语义码本（$q=1$）决定词义连贯度，其权重 $\alpha_{\mathrm{sem}}$ 远高于残差声学码本 $\alpha_{\mathrm{aco}}$（Moshi 早期配方甚至高出两个数量级）。第三，MiMo-Audio 在阶段 1（理解预训练）将开关 $\mathbb{I}_{\mathrm{aud}} = 0$，只算文本损失并施加差异化学习率，待跨模态理解稳固后于阶段 2 再切换为 `1`。

实验 `E10-06` 复算了 8 码本多流损失：阶段 1 音频损失严格为 `0.0`（文本加权损失 `3.7085`）；阶段 2 开启音频头并设 $\alpha_{\mathrm{txt}}=1, \alpha_{\mathrm{sem}}=10, \alpha_{\mathrm{aco}}=1$ 时，单层语义码本独占 `58.82%`（精确 $10/17$）的音频梯度权重，将加权音频损失由等权时的 `4.50774` 拉低至 `3.72934`，按式 `(10-7)` 联合分母 $Z_w$ 核算的阶段 2 总损失精确为 **`3.72846`**。

![图166 多流 SFT 损失权重矩阵（式 10-7）与抑制语音税的五大反遗忘防线全局示意](../figures/fig166_concept_multistream_sft_mask_antiforget.png)

图 166 将本节与 §10.1.2 汇合为一张工程速查图：上半区 `(a)` 直观展开式 `(10-7)` 的 5 通道损失掩码，包括用户话筒恒为 `0.0` 屏蔽、助手 `<PAD>` 折半降权、语义层独享高权重与阶段 1/2 音频总开关 $\mathbb{I}_{\mathrm{aud}}$；下半区 `(b)` 并列对照 §10.1.2 的五大反遗忘防线——`MoLoRA`、`50%` 文本回放、`Thinker–Talker` 隔离、`DeSTA` 自蒸馏与 `SALMONN` 激活调优，便于在阶段 4 排错时逐项核查。

<a name="sec-10-2-3"></a>

### 10.2.3 分布式流式加载、动态分桶与 FlashAttention `varlen` 序列打包

顺序 `.tar` 流式分片（WebDataset 与 Lhotse Shar，Żelasko et al., `arXiv:2110.12561`）、时长分桶采样（`DynamicCutSampler`）以及块对角无泄漏序列打包（FlashAttention `varlen` + `cu_seqlens`）的系统架构与防串味掩码，已在 **[第 9 章 §9.3.3（含图 148）](09_data-engineering-and-multimodal-pretraining.md#sec-9-3-3)** 完整展开。本节不再重复存储与 I/O 机制，直接量化阶段 4 SFT 变长对话批处理的填充浪费与自注意力算力冗余。

记批次中第 $i$ 条样本经帧率 $f_r$ 转换后的 token 长度为 $L_i = \lceil d_i f_r \rceil$。常规固定 batch size $B$ 填充至批内最长 $L_{\max} = \max_i L_i$ 时的**填充浪费率**与**二次自注意力算力冗余比**由下式精确刻画：

$$
W_{\mathrm{pad}} = 1 - \frac{\sum_{i=1}^{B} L_i}{B \cdot L_{\max}}, \qquad
\mathrm{Speedup}_{\mathrm{attn}} = \frac{\sum_{b} B_b L_{\max, b}^{2}}{\sum_{i} L_i^{2}}
\tag{10-8}
$$

式 `(10-8)` 清楚揭示了二次复杂度放大效应。先用 4 条极小样本手算一遍：设同批音频 token 长度为 `[10, 12, 15, 100]`（真实合计 `137`），朴素补零后膨胀为 $4 \times 100 = 400$ token，**填充浪费高达 `65.75%`**。

自注意力计算量更是从真实块内 $10^2 + 12^2 + 15^2 + 100^2 = 10{,}469$ 暴涨至 $4 \times 100^2 = 40{,}000$，白白烧掉 **`3.82×`** 注意力算力！而用 FlashAttention `varlen` 紧致拼接并传入 `cu_seqlens` 块对角因果掩码（可视化机制与防串音矩阵见 [第 9 章 §9.3.3 图 148](09_data-engineering-and-multimodal-pretraining.md)），可在零泄漏下收回全部浪费算力。

实验 `E10-07` 从对数正态分布生成 512 个时长，限制在 1～45 s，按 12.5 Hz 换算长度。以下倍数是式 (10-8) 的注意力计算量比。所有序列都能完整放进一个 2048 token 容器；若单条超长，须先确定拆分规则，再对相同的有效 token 比较。实际耗时还受访存和调度影响。

- **固定 16 条随机填充批**：填充浪费率高达 **`68.49%`**（有效 token 利用率仅 `31.51%`）。
- **按时长分 8 桶**。模拟每批总时长上限 120 s 的动态分桶，填充浪费率为 20.21%。固定批的注意力计算量是该方案的 3.87 倍。
- **模拟 FlashAttention `varlen` 打包**。每个容器容量为 2048 token，空余 0.90%，利用率为 99.10%。固定批的注意力计算量是该方案的 6.53 倍。对首个容器中至多四条样本显式构造块对角因果掩码，跨样本注意力权重之和为 0.0。

> **本节失效边界**：若在未启用块对角 `cu_seqlens` 注意力掩码与分段位置编码重置的前提下直接把多条音频样本拼接打包，跨样本注意力泄漏将使模型把前一条无关录音的音色与背景噪声混入当前回复，引发严重的跨话语串味幻觉。

---

<a name="sec-10-3"></a>

## 10.3 一条主音频强化学习方程、六大旋钮与离线偏好家族

> **零基础 RL 三问微桥（与[第 0 章 §0.2.6](00_math-foundations.md#sec-0-2-6) 符号完全对齐）**
>
> 在进入统一主方程与六枚旋钮前，先用三条物理直觉扫清后续所有强化学习公式的门槛：
>
> 1. **为何会出现概率比 $\rho_{j,t} = \pi_\theta / \pi_{\mathrm{old}}$？（离策略重要性采样）**：把 $\pi_{\mathrm{old}}$ 比作“昨晚采样录下的一批语音练习册”。今天更新参数后的新策略 $\pi_\theta$ 不必每改一步就重新跑昂贵的声码器/ASR 采样，只需给每条旧样本乘上新旧概率比 $\rho_{j,t}$，即可用旧批次无偏重估新策略梯度。
> 2. **为何要用 `clip` 把 $\rho_{j,t}$ 夹在 $[1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}]$？（近端信任域安全护栏）**：当某条原本低概率的语音轨迹偶然拿到高奖励时，$\rho_{j,t}$ 可能暴涨十几倍，单步就把策略推入乱码崩塌区。裁剪在比率越界时直接截断梯度（斜率归零），把单步更新锁在安全邻域内。
> 3. **为何组内优势 $\hat{A}_j = (R_j - \mu_R)/(\sigma_R + \varepsilon)$ 能省掉庞大的价值网络 Critic？（GRPO `ddof=0` 口径与零方差死锁）**：对同一提示并行采样 $G$ 条语音互相当作基线。全书统一采用**总体标准差** $\sigma_R = \sqrt{\frac{1}{G}\sum_{j=1}^G (R_j - \mu_R)^2}$（NumPy `ddof=0`，区别于样本标准差 `ddof=1`）；当 $G$ 条回答全对或全错（$\sigma_R = 0$）时，分子 $R_j - \mu_R \equiv 0 \Rightarrow \hat{A}_j \equiv 0$，整组有效梯度归零。

经过阶段 1～4 的监督训练后，语音合成与音频生成模型仍受困于自回归序列建模的顽疾——**暴露偏差（Exposure Bias）**。想象一条 25 Hz 的 TTS 语音流：训练期每一步教师强制都把完美的真实前序码本交到模型手里；到了推理期，只要第 12 帧不小心采样出一个略微走音的声学 token，模型在第 13～20 帧只能被迫在自己的错误前缀上继续接龙，微小误差像滚雪球一样放大成漏词、复读、难词崩坏或平淡机械腔。

第 6 章 §6.5 与第 8 章 §8.1 已明确界定 TTS 与音效生成的四维可验证质量信号（可懂度、说话人相似度、自然度与副语言情感）。很多初学者翻开音频后训练文献，面对 DPO、SimPO、KTO、GRPO、GSPO、DiffRO、DAPO、Flow-GRPO、DuplexPO 与 MGRD 等十余个缩写，常误以为它们是十几套互不相干的数学体系。

事实恰恰相反。**在认识任何一个具体算法名字之前，你只需要先掌握一条统一的主音频强化学习方程**。回想最朴素的 REINFORCE 策略梯度：让模型对音频提示 $x$ 生成回复 $y$，如果裁判给它打的相对优势 $A(x, y) > 0$（比平均水平更好），就沿 $+\nabla_\theta \ln \pi_\theta(y \mid x)$ 拉高这条轨迹的概率；如果 $A(x, y) < 0$，就拉低它的概率；为了防止模型学偏遗忘，再减去一项与冻结参考模型 $\pi_{\mathrm{ref}}$ 的 KL 锚定惩罚。

把这一直觉写成一个带六枚可调旋钮的**统一音频策略更新骨架**（不额外编号，全章全部算法均可从该骨架特化得到）：

$$
\nabla_\theta \mathcal{J}_{\mathrm{master}}(\theta)
= \mathbb{E}_{x,\, y \sim \pi_{\mathrm{samp}}}\!\left[
\sum_{t \in \mathcal{M}(y)}
\underbrace{w_{j,t}(\theta)}_{\mathrm{Knob\ 3:\ Ratio/Gate}}
\cdot
\underbrace{A_j(x, y)}_{\mathrm{Knob\ 2:\ Credit/Reward}}
\cdot
\underbrace{\nabla_\theta \ln \pi_\theta\!\left(y_{j,t} \mid x, y_{j,<t}\right)}_{\mathrm{Knob\ 4/6:\ Mask\ \&\ Diff\ Path}}
\right]
- \underbrace{\beta_{\mathrm{KL}}\, \nabla_\theta D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)}_{\mathrm{Knob\ 5:\ KL\ Anchor}}
$$

式中索引 $j$ 标记同一提示下的采样轨迹：离线单条或成对设定取 $j=1$，在线组采样 RL 则对外层组 $\{y_j\}_{j=1}^{G}$ 隐含组内均值 $\frac{1}{G}\sum_{j=1}^{G}$，并记 $y_{j,t}$ 为轨迹 $y_j$ 的第 $t$ 步。全章十几套音频对齐算法，本质上只是**转动下面六枚架构旋钮中的一两枚**，去精准治好某一类具体的音频病灶：

| 架构旋钮 | 解决什么音频痛点？ | 旋钮拨法 → 对应的具体算法家族 |
|---|---|---|
| **旋钮 1：采样与数据形态**（$\pi_{\mathrm{samp}}$） | 有没有在线裁判？手头只有离线偏好对还是单条点踩日志？ | 离线成对 → **DPO / SimPO**；离线单条点赞/踩 → **KTO**；在线组采样 $G$ 条 → **GRPO 家族** |
| **旋钮 2：信用与奖励来源**（$A_j$） | 怕 Critic 太吃显存？纯规则 WER/选择题把对话变成“答题机”？ | 组内 z-score 省 Critic → **GRPO**；去 `/std` 防难易放大 → **Dr. GRPO**；加声学证据过滤 → **MGRD**；开放对话 → **Rubric 生成式 RM** |
| **旋钮 3：信任域比率粒度**（$w_{j,t}$） | 稀疏 MoE 专家路由切换把单 token 比率打爆？硬裁剪产生死区？ | 整句几何均值拉平尖峰 → **GSPO**；非对称上界 → **DAPO**；软门控 → **SAPO**；停梯度裁剪权重 → **CISPO** |
| **旋钮 4：时间/轨迹掩码**（$\mathcal{M}(y)$） | 全双工打断 RL 污染正文问答智力？全对/全错组零梯度空转？ | 仅在打断关键窗开梯度 → **DuplexPO**；在线丢弃零方差组 → **DAPO**；词级错词定位 → **FPO / TKTO** |
| **旋钮 5：参考模型锚定**（$\beta_{\mathrm{KL}}$） | 长音频总对数似然偏负诱发加速抢读？参考模型显存翻倍？ | 无参考长度归一化 → **SimPO**；逐 token 非负锚定 → **Schulman $k_3$ KL** |
| **旋钮 6：离散/连续可微桥**（梯度通路） | 声码器波形解码太慢？连续流匹配 ODE 没有单步概率密度？ | 跳过声码器 + Gumbel-ST 直传冻结 MTR → **DiffRO**；确定性 ODE 改写为高斯 SDE → **Flow-GRPO / DanceGRPO** |

把上述六枚旋钮投影到“采样模式（离线 vs. 在线）× 信用与梯度粒度（黑盒优势 vs. 声学精细/可微）”二维平面上，就得到了全章算法机制的二维全景象限图：

![图123 音频强化学习与偏好优化二维机制图谱（采样模式与信用梯度粒度四象限）](../figures/fig123_concept_audio_rl_taxonomy.png)

> **三步读图指南（图 123）**：
>
> 1. **先认清两条坐标轴**：横轴从左到右决定**怎么采数据**（左半区吃固定离线偏好对，右半区做在线策略组采样探索）；纵轴从下到上决定**梯度有多精细**（下半区是序列/token 级黑盒优势信用，上半区进阶为精细声学/时域手术或端到端可微反传）。
> 2. **再看下半区两大基础象限**：左下角 **DPO / SimPO / KTO** 闭式消去配分函数、免在线采样但受制于离线数据集天花板（§10.3）；右下角 **GRPO / GSPO** 靠组相对优势省去 Critic，并用整句几何均值 $s_j = (\prod \rho_t)^{1/L}$ 拉平稀疏 MoE 的专家路由尖峰（§10.4.1～§10.4.2）。
> 3. **最后看上半区两类音频专精跃迁**：左上角 **DiffRO**（CosyVoice 3）用 Gumbel 直通估计器跳过声码器，让冻结 ASR/SER 奖励器的梯度直接穿回 25 Hz 离散语音 token（§10.4.3）；右上角 **DuplexPO**（时间轴关键窗 $m=0/1/0$ 掩码）与 **MGRD**（轨迹轴剔除纯文本捷径 STT、放行真声学证据 ATT）把信用分配精准钉在物理声学因果上（§10.5）。

有了这幅二维地图与六枚旋钮，下面我们从左下象限最简洁的离线偏好家族出发，逐一拧动每一枚旋钮。

<a name="sec-10-3-1"></a>

### 10.3.1 DPO 隐式奖励与音频时长偏差陷阱

2024～2025 年，**直接偏好优化（DPO，Rafailov et al., `arXiv:2305.18290`）** 被用于离线音频偏好对齐。它在无需独立奖励模型与在线采样的前提下，直接把成对偏好样本 $(x, y_w, y_l)$（$y_w$ 优于 $y_l$）转化为监督式闭式损失，并在音频领域有多种变体：

- **SpeechAlign（`arXiv:2404.05600`）**：将真实语音的编码单元序列作为胜出样本 $y_w$，把模型合成的序列作为落败样本 $y_l$，通过迭代偏好优化缩小训练与推理的分布差距。
- **Tango 2（`arXiv:2404.09956`）**：在合成的 `Audio-alpaca` 偏好对上推行 **Diffusion-DPO**，修复文本到音频扩散模型中的声音事件缺失与先后顺序倒置。
- **Emo-DPO（`arXiv:2409.10157`）**：构造目标情感演绎对比中性或偏差演绎的偏好对，实现比离散情绪标签更细腻的副语言强弱控制。
- **INTP（`arXiv:2505.04113`）与 FPO（`arXiv:2502.02950`）**：前者聚焦绕口令、重复词与语码转换等分布外难例，在 CosyVoice 2、F5-TTS 与 MaskGCT 上大幅压低错字率；后者针对“整句大多极好、唯独一词读错”的痛点，改为细粒度片段/token 级偏好优化，避免误杀好片段。
- **Qwen2.5-Omni / Qwen3-Omni Talker 与 ARDM-DPO（`arXiv:2509.18928`）**：前者将 DPO 作为 Talker 稳态与韵律后训练的核心环节；后者把 DPO 推广至自回归扩散混合语音轨迹。
- **端到端表达力与风格可控偏好对齐**：**OpenOmni**（Luo et al., `arXiv:2501.04561`）在渐进跨模态对齐后叠加情感语音偏好微调；**Step-Audio-AQAA**（Huang et al., `arXiv:2506.08967`）与 **UltraVoice**（Tu et al., `arXiv:2510.22588`，MIT 商业洁净）则面向多风格口语回复构建偏好与风格对齐数据，覆盖情绪、语速、音量与口音维度。

**两行 KL 改写导出 Gibbs 最优策略**：令配分函数 $Z(x) = \sum_y \pi_{\mathrm{ref}}(y\mid x)\exp\!\left(r(x,y)/\beta_{\mathrm{DPO}}\right)$，并定义吉布斯倾斜分布 $\pi^*(y\mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp\!\left(r(x,y)/\beta_{\mathrm{DPO}}\right)$。

将 $-\beta_{\mathrm{DPO}}$ 提到括号外，KL 正则奖励目标可精确改写为 $\mathbb{E}_{y\sim\pi}[r(x,y)] - \beta_{\mathrm{DPO}} D_{\mathrm{KL}}(\pi \| \pi_{\mathrm{ref}}) = -\beta_{\mathrm{DPO}} D_{\mathrm{KL}}(\pi \| \pi^*) + \beta_{\mathrm{DPO}}\ln Z(x)$。

由于 $Z(x)$ 与 $\pi$ 无关且 $D_{\mathrm{KL}}(\pi \| \pi^*) \ge 0$ 在且仅在 $\pi = \pi^*$ 时取零，唯一的全局最优策略必为下式：

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y \mid x)\exp\!\left(\frac{r(x, y)}{\beta_{\mathrm{DPO}}}\right)
$$

对该式两边同时取自然对数 $\ln$ 并移项解出奖励函数，无需任何高深工具即可看到隐式奖励的来源：

$$
r(x, y) = \beta_{\mathrm{DPO}} \ln\frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta_{\mathrm{DPO}} \ln Z(x)
$$

把同一提示 $x$ 下的胜出语音 $y_w$ 与落败语音 $y_l$ 代入相减时，最难计算的归一化常数 $\beta_{\mathrm{DPO}} \ln Z(x)$ 精确抵消！再套入布拉德利-特里（Bradley–Terry）胜率模型 $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$，强化学习就一步压缩成监督二元交叉熵（完整变分推导见附录 C §22.1）。

**极小偏好对算例**。设某句 TTS 提示 $x$ 对应胜出语音 $y_w$ 与落败语音 $y_l$，当前策略与参考策略的对数似然为 $\ln\pi_\theta(y_w\mid x) = -8.0$、$\ln\pi_{\mathrm{ref}}(y_w\mid x) = -9.5$、$\ln\pi_\theta(y_l\mid x) = -11.0$、$\ln\pi_{\mathrm{ref}}(y_l\mid x) = -10.5$，KL 温控系数 $\beta_{\mathrm{DPO}} = 0.25$。

先算隐式奖励：$r_\theta(x, y_w) = 0.25 \times (-8.0 - (-9.5)) = +0.375$，$r_\theta(x, y_l) = 0.25 \times (-11.0 - (-10.5)) = -0.125$。隐式边距 $\Delta_{\mathrm{DPO}} = 0.375 - (-0.125) = +0.50$。代入负对数 Sigmoid 损失与梯度权重：

$$
\mathcal{L}_{\mathrm{DPO}} = -\ln\sigma(0.50) = \ln\!\left(1 + e^{-0.50}\right) \approx 0.474077, \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w\mid x)} = -0.25\,\sigma(-0.50) \approx -0.094385
$$

**DPO 目标函数与退化极限**：将隐式奖励差代入负对数胜率，得到 DPO 目标函数：

$$
\begin{aligned}
\Delta_{\mathrm{DPO}}(\theta; x, y_w, y_l)
&= \beta_{\mathrm{DPO}} \ln\frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)}
 - \beta_{\mathrm{DPO}} \ln\frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}, \\
\mathcal{L}_{\mathrm{DPO}}(\theta)
&= -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[\ln \sigma\!\left(\Delta_{\mathrm{DPO}}(\theta; x, y_w, y_l)\right)\right]
\end{aligned}
\tag{10-9}
$$

因 $-\ln\sigma(u) = \ln(1 + e^{-u})$，按链式法则求导得到 $\frac{d}{du}\big(-\ln\sigma(u)\big) = \frac{-e^{-u}}{1 + e^{-u}} = -\frac{1}{1 + e^u} = -\sigma(-u) = -(1 - \sigma(u))$。由此对当前策略的对数似然逐项求偏导，得到自适应加权梯度：

$$
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w \mid x)} = -\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}}), \qquad
\frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_l \mid x)} = +\beta_{\mathrm{DPO}}\,\sigma(-\Delta_{\mathrm{DPO}})
\tag{10-10}
$$

式 `(10-10)` 的物理含义一目了然：当模型已经把胜负排反（$\Delta_{\mathrm{DPO}} < 0$）时，权重 $\sigma(-\Delta_{\mathrm{DPO}}) \to 1$，梯度全力拉升胜出音频概率并压低落败音频概率；当排序已经拉开较大正边距时，权重指数衰减至零。在实验 `E10-08` 中，该解析梯度与中心有限差分的绝对误差仅为 `7.18e-11`。

还需防范**似然位移（Likelihood Displacement）**：式 `(10-9)` 只约束胜负对数似然之差 $\ln\pi_\theta(y_w\mid x) - \ln\pi_\theta(y_l\mid x)$，梯度更新可能同时拉低胜者与败者的绝对概率，只要败者跌得更快损失照样下降，从而在 TTS 中诱发发声劣化或错读。工程上通常在 $\mathcal{L}_{\mathrm{DPO}}$ 中并入一项轻量胜者负对数似然锚定 $-\lambda_{\mathrm{NLL}}\frac{1}{|y_w|}\ln\pi_\theta(y_w\mid x)$，锁住胜出语音的绝对似然地板。

**退化极限与音频特有陷阱自检**：

1. **参考初始极限**：训练第 0 步 $\pi_\theta \equiv \pi_{\mathrm{ref}}$ 时，$\Delta_{\mathrm{DPO}} = 0$，损失精确等于 $\ln 2 \approx 0.693147$（`E10-08` 误差精确 `0.0`），梯度权重为 `0.5`。
2. **音频时长偏差陷阱（Duration Scale Bias）**：语音离散 token 以 12.5～25 Hz 密集排列，一段富有停顿与情绪起伏的优质语音 $y_w$ 往往比急促干瘪的劣质语音 $y_l$ 长出一倍。因为每个 token 的对数似然都是负数，整句总对数似然按时长线性累加，会直接诱发**长短倒挂与参考失配放大**（精确对应 `E10-08`，$\beta_{\mathrm{DPO}} = 0.1$）：

| 候选语音（`E10-08` 对照） | 序列长度 | 均对数似然 $\overline{\ln\pi_\theta}$ | 未归一化总似然 | 参考均似然 $\overline{\ln\pi_{\mathrm{ref}}}$ | 逐 token 偏移 × 长度 |
|---|---:|---:|---:|---:|---:|
| **胜出长句 $y_w$（自然停顿）** | **`160` token** | **`-1.10`**（更高 `+0.25`） | **`-176.0`**（反而低 `68`！） | `-1.02` | `(-0.08) × 160 = -12.8` |
| **落败短句 $y_l$（急促抢读）** | `80` token | `-1.35` | `-108.0` | `-1.42` | `(+0.07) × 80 = +5.6` |

音频时长缩放偏差通过**两条独立路径**起作用。路径一是**未归一化总和倒挂**：因单 token 对数概率恒负，长句即使每 token 高出 `0.25`，乘以 160 步后总对数似然仍比 80 步短句低 `68 nats`。

路径二是**参考偏移按长度线性放大**：即便除以 $\pi_{\mathrm{ref}}$，胜者每 token `-0.08` 乘 160 放大成 `-12.8`，败者 `+0.07` 乘 80 放大成 `+5.6`，使当前边距落到 $\Delta_{\mathrm{DPO}} = 0.1(-12.8 - 5.6) = -1.84$。就该单对而言，最小化损失仍相对推高长胜句；但若标注噪声或语速偏置让短句标作胜者，未归一化长度因子会放大短句推力，训练后是否抢读须在同内容对照组实测停顿与时长。

<a name="sec-10-3-2"></a>

### 10.3.2 SimPO 长度归一化、KTO 非成对对齐与术语辨析

为了拧动**旋钮 5**根治音频时长倒挂、同时省去把参考模型 $\pi_{\mathrm{ref}}$ 常驻显存的沉重开销，**简单偏好优化（SimPO，Meng et al., `arXiv:2405.14734`）** 直接用**长度归一化平均对数似然**充当隐式奖励，并引入显式目标边距 $\gamma > 0$：

$$
\mathcal{L}_{\mathrm{SimPO}}(\theta)
= -\mathbb{E}_{(x, y_w, y_l)\sim\mathcal{D}}\!\left[
\ln\sigma\!\left(
\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w \mid x)
- \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l \mid x)
- \gamma
\right)
\right]
\tag{10-11}
$$

记边距 $\Delta_{\mathrm{SimPO}} = \frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l\mid x) - \gamma$。

由 $\frac{d}{du}(-\ln\sigma(u)) = -\sigma(-u)$ 求偏导，胜出侧为 $-\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\sigma(-\Delta_{\mathrm{SimPO}})$，落败侧对称取 $+\frac{\beta_{\mathrm{SimPO}}}{|y_l|}\sigma(-\Delta_{\mathrm{SimPO}})$，各自除以长度使长短句单 token 梯度尺度对齐。

为何必须设 $\gamma > 0$？去掉 $\pi_{\mathrm{ref}}$ 后若取 $\gamma = 0$，只要胜者均对数似然仅微弱高出 `0.01`，边距即转正而衰减梯度，难以抵御解码噪声；$\gamma > 0$ 强制拉出至少 $\gamma / \beta_{\mathrm{SimPO}}$ 的逐 token 安全间隔。

在实验 `E10-09` 中，对同一组时长相差两倍的音色对（160 token 胜出 vs 80 token 落败），取 $\beta_{\mathrm{SimPO}}=2.0, \gamma=0.3$ 时，SimPO 归一化奖励分别为 `-2.20` 与 `-2.70`，准确给出正向边距 `+0.20`（损失 `0.598139`）；将两段长度与对数似然同步放大两倍时，SimPO 损失变化误差为精确 **`0.0`**，严格满足长度缩放不变性。

> **SimPO 与同传论文的名称。** SimPO（`arXiv:2405.14734`）是一种无参考模型的偏好优化方法。Tan 等人的同声传译论文第一版称为 [SimPOTrans](https://arxiv.org/abs/2610.35042v1)，[第二版](https://arxiv.org/abs/2610.35042v2)改名为 **SimEvolve**。该文通过两阶段强化学习将离线翻译模型适配到同传，详见第 5 章 §5.3.4。

另一类音频工业痛点在于**成对偏好难以齐备**。线上语音客服或 TTS 生产日志里，工程师拥有海量单条二元反馈（例如用户点踩的错读音频或高分留存录音），却很难针对同一句话凑齐胜负两版音频。

**卡尼曼-特沃斯基优化（KTO，Ethayarajh et al., `arXiv:2402.01306`）** 借鉴行为经济学前景理论的**损失厌恶（Loss Aversion）**原理——人类对“听到一次刺耳破音”的厌恶远强于对“听到一次正常好声音”的喜悦——仅凭非成对二元标签 $(x, y, s \in \{+1, -1\})$ 即可对齐策略。

设隐式对数比 $r_{\mathrm{KL}} = \ln\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$、批次停止梯度 KL 参考点 $z_0 = \max\!\left(0, \operatorname{sg}\!\left(\mathbb{E}[r_{\mathrm{KL}}]\right)\right)$，非对称权重满足 $\lambda_U > \lambda_D$（典型取 $\lambda_D = 1.0, \lambda_U = 1.33$）：

$$
\mathcal{L}_{\mathrm{KTO}}(\theta)
= \mathbb{E}_{(x, y, s)}\!\left[
\mathbb{I}[s=+1]\,\lambda_D\!\left(1 - \sigma\!\left(\beta_{\mathrm{KTO}}(r_{\mathrm{KL}} - z_0)\right)\right)
+ \mathbb{I}[s=-1]\,\lambda_U\!\left(1 - \sigma\!\left(\beta_{\mathrm{KTO}}(z_0 - r_{\mathrm{KL}})\right)\right)
\right]
\tag{10-12}
$$

令 $u_i = \beta_{\mathrm{KTO}} s_i (r_{\mathrm{KL}} - z_0)$、$\lambda_i \in \{\lambda_D, \lambda_U\}$，固定 $z_0$ 停止梯度后对 $\ln\pi_\theta$ 求偏导，得到 $\frac{\partial\mathcal{L}_{\mathrm{KTO}}}{\partial\ln\pi_\theta(y_i\mid x_i)} = -\lambda_i \beta_{\mathrm{KTO}} s_i\,\sigma(u_i)\bigl(1 - \sigma(u_i)\bigr)$。

与 DPO 在误标离群样本上保持满额梯度权重不同，KTO 的有界 Sigmoid 导数满足 $\sigma(u_i)(1-\sigma(u_i)) \le 0.25$ 并在 $|u_i|\to\infty$ 时指数衰减，天然抗噪；同时 $z_0$ 必须停止梯度，否则优化器可凭空抬高 $z_0$ 压低负例损失而作弊。此外，KTO 存在类失衡边界：有效权重比须守在 $\frac{\lambda_D n_D}{\lambda_U n_U} \in [1,\, 4/3]$，否则偏斜日志将导致多数类淹没更新并诱发塌缩。

做一个**极小 2 样本 KTO 手算例**体会损失厌恶：设 $\beta_{\mathrm{KTO}} = 0.2$、$z_0 = 0.25$、$\lambda_D = 1.0$、$\lambda_U = 1.33$。拿到 1 条获赞音频（$s=+1, r_{\mathrm{KL}}=+1.0$）和 1 条遭点踩破音音频（$s=-1, r_{\mathrm{KL}}=-1.0$）：

- **正例损失**：$1.0 \times \bigl(1 - \sigma(0.2 \times (1.0 - 0.25))\bigr) = 1 - \sigma(0.15) = \mathbf{0.4626}$；
- **负例损失**：$1.33 \times \bigl(1 - \sigma(0.2 \times (0.25 - (-1.0)))\bigr) = 1.33 \times (1 - \sigma(0.25)) = 1.33 \times 0.4378 = \mathbf{0.5823}$。系数 1.33 将这一项的梯度放大 33%，但训练后的错误率还取决于其他样本和共享参数。

在音频生成领域，**TKTO**（`arXiv:2510.05799`）从非配对偏好数据自动估计 token 权重，再用 KTO 做定向更新。作者报告，在日语歧义发音实验中，字符错误率相对下降 54%。针对主观评分方差与多目标平衡，领域还衍生出 **UNO**（`arXiv:2406.00654`）、**RIO**（`arXiv:2407.02243`）与 **MPO**（`arXiv:2509.00685`）。

更早期的 **MusicRL**（`arXiv:2402.04229`）与 **Seed-TTS**（`arXiv:2406.02430`）同样验证了感知对齐的威力。实验 `E10-10` 核验了 6 条不平衡非成对语音样本上的 KTO 损失（`0.583765`）与解析梯度，有限差分最大误差仅为 `3.70e-11`。

![图157 DPO 音频时长缩放导致隐式奖励边界翻号陷阱对比 SimPO 长度不变边界与 KTO 损失厌恶曲线](../figures/fig157_ch10_dpo_duration_bias_simpo_kto.png)

图 157 将 §10.3 的离线偏好机理同屏对照：左栏 `(a)` 显示原始 DPO 在胜出句相对败出句时长比超过 `1.227×` 后即跌入负边界危险区（时长比 `2.0×` 时 `E10-08` 边界跌至 `-1.84`），而长度归一化的 SimPO 始终稳守 `+0.20` 的时长不变边界；右栏 `(b)` 绘制了 KTO 在 $\lambda_U = 1.33$ 下的有界非对称损失曲线，直观复现正例 `0.4626` 与负例 `0.5823` 的损失厌恶放大效应。

离线偏好优化虽然简明稳健，却受限于静态离线数据集的天花板——模型无法通过自己探索发现更好的推理链或发声节奏。下面我们向右半象限与上半象限跨出关键一步，进入在线可验证强化学习与可微 token 优化阵地 §10.4。

---

<a name="sec-10-4"></a>

## 10.4 在线可验证强化学习与可微 token 优化：GRPO、GSPO 与 DiffRO

离线 DPO 在固定数据集上容易过拟合分布外样本；而在声学问答、事件时间戳定位、流式同传与多维韵律控制任务上，音频领域天然拥有大量低成本、高精度的**客观程序验证器**与**冻结神经感知评估器**。2025～2026 年，这催生了三条里程碑式的在线与可微音频强化学习主线：**GRPO**、**GSPO** 与 **DiffRO**。

> **互动实验室直通车**：阅读本节时，强烈建议同步在浏览器中打开零安装的 **[Lab 5（GRPO/GSPO、DiffRO 与 DuplexPO 对齐实验室）](../assets/readme/lab/lab05_grpo_diffro_alignment.html)**——你可以亲手拖动组大小 $G$、题目通过率 $p$、稀疏 MoE 路由翻转率与 Gumbel 温度 $T_g$，实时观察零方差坍塌、GSPO 比率压缩与 DiffRO 偏差-方差曲线的联动变化。

<a name="sec-10-4-1"></a>

### 10.4.1 GRPO 组相对优势、零方差坍塌与奖励投机剖析

传统近端策略优化（PPO）需要额外维护一个与策略同等参数量的价值评判网络（Critic），在 7B～32B 全模态模型上徒增 40%～50% 显存与调参负担。**组相对策略优化（GRPO，Shao et al., `arXiv:2402.03300`）** 拧动了主方程的**旋钮 1 与旋钮 2**：对同一音频提示 $x$，用旧策略 $\pi_{\mathrm{old}}$ 在线采样一组 $G$ 条候选回复 $\{y_1, \dots, y_G\}$，直接用组内均值与标准差构造相对优势，彻底省掉 Critic。

在音频可验证奖励强化学习（RLVR）管线中，第 $j$ 条轨迹的标量复合奖励通常由**任务可验证精度**、**结构格式检查**与**反作弊惩罚**组成：

$$
\begin{aligned}
R(x, y_j) &= \lambda_{\mathrm{acc}}\, R_{\mathrm{acc}}(x, y_j) + \lambda_{\mathrm{fmt}}\, R_{\mathrm{fmt}}(y_j) - \lambda_{\mathrm{pen}}\, R_{\mathrm{pen}}(y_j), \\
R_{\mathrm{ASR}} &= \max\!\left(0,\, 1 - \mathrm{WER}(y_j, y^*)\right), \qquad
\mathrm{tIoU}\!\left([t_s, t_e], [t_s^*, t_e^*]\right) = \frac{\max\!\left(0,\, \min(t_e, t_e^*) - \max(t_s, t_s^*)\right)}{\max(t_e, t_e^*) - \min(t_s, t_s^*)}
\end{aligned}
\tag{10-13}
$$

把同一道听音辨声题同时发给班里 $G$ 名水平相近的同学（同策略的 $G$ 次独立采样）。批改完客观得分后，不再需要一位昂贵的“预言老师”去估计这道题本来该得几分，直接拿这 $G$ 个人的平均分作基准、标准差作标尺：高出平均分的答题路径记正优势并强化，低于平均分的记负优势并抑制。

**$G = 4$ 端到端 GRPO 更新手算追踪**（与实验 `E10-11` 同源）。设音频提示 $x$ 是一段 6 秒街头录音，提问 *“警笛声响起前狗叫了几声？”*（标准答案 `2 声`）。策略采样 $G = 4$ 条候选回复，取裁剪容限 $\varepsilon = 0.2$（安全带 `[0.8, 1.2]`）：

| 候选轨迹 $y_j$ | 采样回复摘要 | 裁判奖励 $r_j$ | 组相对优势 $\hat{A}_j$ | 首 token 偏移 $\Delta\ln\pi$ | 比率 $\rho = e^{\Delta\ln\pi}$ | 裁剪决策与梯度状态 |
|---|---|---:|---:|---:|---:|---|
| 轨迹 1 | `"1.1s、2.3s 两次狗叫 → 2 声"` | `1` | **`+1.0`** | `+0.10` | `1.105` | 在 `[0.8, 1.2]` 内 → **正常正向更新** |
| 轨迹 2 | `"警笛前听见两声吠叫 → 2 声"` | `1` | **`+1.0`** | **`+0.25`** | **`1.284 > 1.20`** | **触发上裁剪 → 该 token 代理项梯度归零** |
| 轨迹 3 | `"背景太吵，猜测 3 声"` | `0` | **`-1.0`** | `-0.10` | `0.905` | 在 `[0.8, 1.2]` 内 → **正常负向压制** |
| 轨迹 4 | `"只有警笛没有狗叫 → 0 声"` | `0` | **`-1.0`** | **`-0.30`** | **`0.741 < 0.80`** | **触发下裁剪 → 该 token 代理项梯度归零** |

手算上面三步齿轮运转：第一，奖励均值 $\mu_R = (1+1+0+0)/4 = 0.5$，标准差 $\sigma_R = 0.5$，于是 $\hat{\mathbf{A}} = (+1, +1, -1, -1)$；第二，在轨迹 2 首 token 上，新策略已把概率拉高 `28.4%`（超 `20%` 上限），$\min(\rho \hat{A}, 1.2\hat{A})$ 选中常数 `1.2` 使导数为零，防止单步步子迈太大把策略拉崩（即 §10.4.4 `SAPO`/`CISPO` 所称的硬裁剪零梯度死区）。

第三，若奖励全 1 或全 0，组内标准差为零。约定全平局时令优势为零，纯代理项梯度随之消失。非零 KL 权重仍可能留下梯度。

**GRPO 目标方程、Schulman $k_3$ KL 与两大音频病灶**：对同一提示 $x$ 采样 $G$ 条回复 $\{y_j\}_{j=1}^{G} \sim \pi_{\mathrm{old}}(\cdot \mid x)$，记 token 重要性采样比率 $\rho_{j,t}(\theta) = \frac{\pi_\theta(y_{j,t} \mid x, y_{j,<t})}{\pi_{\mathrm{old}}(y_{j,t} \mid x, y_{j,<t})}$。

固定同一前缀，令 $p$ 为当前分布、$q$ 为参考分布，两者支撑集相同。记 $r=q/p$，由 $\ln r\le r-1$ 得 $k_3=r-\ln r-1\ge0$。因 $\mathbb E_p[r]=\sum_y q(y)=1$，故 $\mathbb E_p[k_3]=D_{\mathrm{KL}}(p\|q)$。直接按旧策略平均通常不满足这一等式。

令 $r = 1 + \delta$，由泰勒展开 $\ln(1+\delta) = \delta - \frac{1}{2}\delta^2 + \frac{1}{3}\delta^3 - \cdots$ 可见 $k_3 = r - \ln r - 1 = \frac{1}{2}\delta^2 + O(\delta^3)$，线性项 $\delta$ 精确抵消；普通对数比 $-\ln r = -\delta + O(\delta^2)$ 则保留一阶涨落。

取二点均匀参考 $q=(0.5, 0.5)$ 并按 $p_1 p_2 (x_1 - x_2)^2$ 算方差：$p_1 = 0.6$ 时，$k_3$ 方差仅 `0.00003`，远低于普通对数比的 `0.03946`。但当 $p_1 = 0.99$ 时，$p_2 = 0.01$ 触发 $r_2 = 0.5 / 0.01 = 50$（$k_3(50) \approx 45.09$），$k_3$ 方差暴涨至 `19.95835`（普通对数比仅 `0.20904`）；若按均匀旧策略平均，$k_3$ 均值为 `22.63806`，而当前 KL 仅 `0.63715`（见附录 C §22.1）。

$$
\begin{aligned}
\hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad
\mu_R = \frac{1}{G}\sum_{k=1}^{G} r_k, \qquad
\sigma_R = \sqrt{\frac{1}{G}\sum_{k=1}^{G}(r_k - \mu_R)^2}, \\
\widehat{D}_{\mathrm{KL}}^{(k_3)}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)_{j,t}
&= \frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})}
 - \ln\frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})} - 1 \ge 0, \\
\mathcal{J}_{\mathrm{GRPO}}(\theta)
&= \mathbb{E}_{x, \{y_j\}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}\frac{1}{|y_j|}\sum_{t=1}^{|y_j|}
\left(
\min\!\Big(\rho_{j,t}(\theta)\hat{A}_j,\; \operatorname{clip}\!\left(\rho_{j,t}(\theta), 1-\varepsilon, 1+\varepsilon\right)\hat{A}_j\Big)
- \beta_{\mathrm{KL}}\, \widehat{D}_{\mathrm{KL}}^{(k_3)}
\right)
\right]
\end{aligned}
\tag{10-14}
$$

依托式 `(10-13)` 与 `(10-14)`，音频 RLVR 已在 2025～2026 年同步铺开至理解推理与生成/自监督两端：前者借助可验证声学问答与细粒度量规驱动长思考，后者则通过可验证声学回报改善免对齐同传、合成与表征学习（多卡脚本归口 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)）。

<details><summary>📚 扩展阅读：2025–2026 音频 RLVR 代表系统谱系（理解与生成两端）</summary>
依托式 `(10-13)` 与 `(10-14)`，音频 RLVR 在 2025～2026 年迅速落地于理解与生成两端。在理解推理端，代表系统包括 **R1-AQA**（`2503.11197`，MMAU `64.5%`）、**R1-Omni**（`2503.05379`）、**SARI**（`2504.15900`）、**EchoInk-R1**（`2505.04623`）、**Audio-Thinker**（`2508.08039`）与 **AudioRubrics**（`2608.02831`）。

在生成与自监督端，代表系统包括 **F5R-TTS**（`2504.02407`）、**Hibiki-Zero**（`2602.11072`，免词级对齐实时同传）与 **Audio-R1**（`2610.34609`，零人工标注声学掩码修复 RLVR）。
</details>

现在对音频 RLVR 中最致命的两类失效病理给出精确解析：

1. **零方差坍塌（Zero-Variance Collapse）概率律**：对于二元可验证音频奖励 $r_j \stackrel{\mathrm{i.i.d.}}{\sim} \mathrm{Bernoulli}(p)$（例如多选音频问答或阈值化 `tIoU >= 0.5`），组内全为 1 的概率为 $p^G$，全为 0 的概率为 $(1 - p)^G$。两者互斥，故整组发生零方差代理梯度冻结的精确概率与有效算力利用率为：

    $$
    P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad
    U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G
    \tag{10-15}
    $$

    将典型值代入式 `(10-15)` 可见显著落差（实验 `E10-11` 经 2000 次蒙特卡洛核验，最大误差 `0.0256`）：在 $G = 8$ 时，题目难度居中（$p = 0.50$）的坍塌率仅 $2 \times 0.5^8 = 1/128 \approx 0.78\%$；一旦课程失配导致题目过易（$p = 0.95$）或过难（$p = 0.05$），坍塌率便飙升至 **`66.34%`**，约三分之二的组没有奖励差异。

    除以标准差 $\sigma_R$ 还会诱发另一重对称病理——**近乎平局方差放大**。在 $G = 8$ 二元任务中，7 条答对、1 条偶发答错（$\mu_R = 0.875, \sigma_R = \sqrt{7}/8$）会给唯一错例赋出 $\hat{A} = -\sqrt{7} \approx \mathbf{-2.646}$ 的超额负优势。

    更极端地，4 条候选的 WER `[0.040, 0.041, 0.040, 0.040]` 仅含 `0.1%` 识别抖动，换算为连续奖励 $1 - \mathrm{WER} = [0.960, 0.959, 0.960, 0.960]$ 后，除以微小标准差 $\sigma_R \approx 4.33\times 10^{-4}$ 竟把优势猛放至 **`-1.732`** 与 `+0.577`（峰值量级 **`1.73`**），把声学测量噪声放大为全强度梯度。

    应对零方差坍塌与近乎平局放大的工程解药有三：实施由易到难动态课程过滤（如 SARI 与 DAPO 丢弃全平局组）、改用平滑连续奖励（`1 - WER` 或 `tIoU`），以及采用不除 $\sigma_R$ 的 `Dr. GRPO`（§10.4.4）或放大组规模 $G$。

2. **奖励会不会鼓励无意义的停顿？** [WaveRL，`arXiv:2612.18324v1`](https://arxiv.org/html/2612.18324v1) 将学生语音解码成波形，由冻结的 TTS 教师重新编码，再按回复文本和可用的表达条件给教师自己的 token 打分。这样双方无需共用词表。作者在 500 条语音中插入 0.5～3 秒静音，内容不变，两种教师的原始似然奖励却随静音增长。按式 (4) 汇总时，保留打分上下文，只对有效预测单元取平均，就能抑制这种虚增。教师似然仍需配合独立的内容评价与盲听。下例改用人工函数模拟拖腔。

在二维发声风格空间 $\boldsymbol{\theta} = (u_c, u_d)$（其中 $u_c \ge 0$ 表示真实吐字清晰度，$u_d \ge 0$ 表示机械拖腔顿读程度）建立可解析验证的 reward hacking 玩具动力学（实验 `E10-12`）：

$$
\begin{aligned}
\mathrm{WER}(u_c, u_d) &= 0.012 + 0.18\,\exp\!\left(-(0.85 u_c + 0.55 u_d)\right), \\
R_{\mathrm{prosody}}(u_c, u_d) &= 0.72 + 0.22\left(1 - e^{-1.1 u_c}\right) - 0.18\, u_d^{2}, \\
J_{\mathrm{proxy}}(u_c, u_d) &= w_{\mathrm{wer}}\!\left(1 - \mathrm{WER} + 0.045\ln(1 + u_d)\right) + w_{\mathrm{pro}} R_{\mathrm{prosody}} - \beta_{\mathrm{KL}}\,\frac{1}{2}\|\boldsymbol{\theta} - \boldsymbol{\theta}_0\|_2^2
\end{aligned}
\tag{10-16}
$$

实验 `E10-12` 用模拟分 $S=\operatorname{clip}(2.65+1.85R_{\mathrm{prosody}}+0.50(0.20-\mathrm{WER}),1,5)$ 表示自然度。取 $w_{\mathrm{pro}}=0,\beta_{\mathrm{KL}}=0.001$，90 步后代理 WER 从 17.73% 降至 2.87%，拖腔量为 1.848。模拟分从第 9 步峰值 4.1488 回落至 3.2672。

引入韵律保真项与适度 KL 护栏（$w_{\mathrm{pro}}=0.8, \beta_{\mathrm{KL}}=0.025$）后，WER 仍稳步降至 `4.36%`，拖腔锁死在 `0.178`，模拟分升至 **`4.4080`**。此外，式 `(10-14)` 按 $1/|y_j|$ 归一化会衍生**长度偏置**：对答错的负优势轨迹，拉长输出反而摊薄每 token 负惩罚，因此工程上常配长度正则或全局有效 token 归一化。


![图56 GRPO 组相对优势零方差坍塌 U 形墙与单一 WER reward hacking 剪刀叉对比](../figures/fig56_ch11_grpo_zero_variance_collapse.png)

> **三步读图指南（图 56）**：
>
> 1. **左栏**。纵轴表示全平局的概率。通过率 0.95、组大小 8 时，66.3% 的组没有代理项梯度。
> 2. **右上**。红虚线和绿实线分别降至 2.87% 和 4.36% 的模拟 WER。
> 3. **右下**。红虚线的模拟分在第 9 步达到峰值，随后降至 3.27。绿实线同时改变韵律权重和 KL 系数，升至 4.408。单独归因须再固定其中一项。

#### 🎧 对比试听组 1　机械拖腔与连贯发音的合成示例

下表提供由 [`generate_ch10_audio.py`](../codes/chapters/ch10/examples/generate_ch10_audio.py) 确定性合成的两段 16 kHz 单声道对比音频（完整诊断见 [`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)）。两段音频共用显式导出增益 **`1.035713`**（**试听安全提示：试听前请将耳机音量调至适中位置**）：

| 试听音频链接（16 kHz 单声道，共享增益 `1.035713`） | 时长 | RMS / 峰值（dBFS） | 秒级听辨线索与声学实测 |
|---|---:|---|---|
| [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav) | **`3.20 s`** | `-13.230` / `-2.714` | **拖慢 `1.455×`** 的机器顿读腔：4 个音节分别落在 `0.12 / 0.88 / 1.64 / 2.40 s`，音节间机械硬切停顿长达 **`240.0 ms`**，基频被压成死平 `142 Hz`（$f_0$ 标准差仅 **`0.25 Hz`**） |
| [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav) | **`2.20 s`** | `-12.876` / `-1.412` | 模拟连贯发音：4 个音节紧致连贯落在 `0.10 / 0.56 / 1.06 / 1.54 s`（自然停顿 **`60.0 ms`**），音高在 `122–222 Hz` 间鲜活起伏（$f_0$ 标准差 **`27.18 Hz`**），辅音同样清晰 |

> **本节失效边界**。极端难度下独立二元奖励常出现全平局，失去组内排序信号。代理 WER 下降也无法单独证明自然度改善。

<a name="sec-10-4-2"></a>

### 10.4.2 GSPO 长度归一化序列级重要性比率与 MoE 路由稳定

当全模态主干从稠密 7B 迈向稀疏混合专家架构（如 **Qwen3-Omni-30B-A3B**，48 层、128 专家每次激活 Top-8）时，token 级 GRPO 暴露出一项隐蔽而致命的数值灾难——**专家路由抖动方差爆炸**。**组序列策略优化（GSPO，Zheng et al., `arXiv:2507.18071`）** 拧动主方程的**旋钮 3**，正是 Qwen3-Omni 后训练解决这一难题的核心算法。

在稀疏 MoE 中，哪怕梯度更新只把门控权重微调万分之一，处于路由边界的 token 也会突然从专家 A 跳槽到专家 B，令单步对数概率瞬间跳变 $\pm 1.5$ 以上，token 级比率 $\rho_{j,t} = e^{\Delta \ln \pi}$ 飙升到数十倍。

把路由跳变对每步对数概率差的贡献视作独立扰动。假设每步有 10% 的概率发生跳变，发生时均值为零、标准差为 1.15，其余时候贡献为零。128 步预计有 12.8 次跳变，对数差之和的标准差为 $\sqrt{12.8}\times 1.15\approx4.11$。取每步平均后，标准差降至 $4.11/128\approx0.032$。GSPO 用比率的几何平均做序列级裁剪，能减小孤立跳变的影响，但这不保证整句分布与 $\pi_{\mathrm{old}}$ 相同。

**极小路由跳变手算例**。设 2 条长度各为 5 token 的回复，旧策略对数概率均记作基准 `0`，受 MoE 边界路由切换影响，新旧对数概率差为 $\Delta\ln\pi_1 = (+1.50, -1.50, +0.0005, 0.0, 0.0)$ 与 $\Delta\ln\pi_2 = (-1.10, +1.10, -0.0005, 0.0, 0.0)$。

- **GRPO 逐 token 计算**。第 1 句首 token 的比率 $\rho_{1,1}=e^{1.50}\approx4.4817$，超过上界 $1+0.2=1.2$。若优势为正，裁剪代理项对比率的导数为零。若优势为负，取最小值时选中原分支，导数仍为该优势。
- 若按 **GSPO 序列级几何均值计算**：第 1 句平均对数差仅为 $(1.50 - 1.50 + 0.0005 + 0 + 0)/5 = +0.0001$，序列级重要性比率 $s_1 = e^{0.0001} \approx 1.0001$，稳居稳定信任域内。

**序列级裁剪目标与 $\varepsilon_{\mathrm{GSPO}}$ 数量级缩放**：对整条回复 $y_j$ 定义长度归一化序列重要性比率 $s_j(\theta)$，并将其直接送入序列级截断目标函数：

$$
\begin{aligned}
s_j(\theta)
&= \left(\frac{\pi_\theta(y_j \mid x)}{\pi_{\mathrm{old}}(y_j \mid x)}\right)^{\frac{1}{|y_j|}}
= \exp\!\left(\frac{1}{|y_j|}\sum_{t=1}^{|y_j|}\ln\frac{\pi_\theta(y_{j,t}\mid x, y_{j,<t})}{\pi_{\mathrm{old}}(y_{j,t}\mid x, y_{j,<t})}\right), \\
\mathcal{J}_{\mathrm{GSPO}}(\theta)
&= \mathbb{E}_{x\sim\mathcal{D},\, \{y_j\}_{j=1}^{G}\sim\pi_{\mathrm{old}}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}
\min\!\Big(s_j(\theta)\hat{A}_j,\; \operatorname{clip}\!\left(s_j(\theta),\, 1 - \varepsilon_{\mathrm{GSPO}},\, 1 + \varepsilon_{\mathrm{GSPO}}\right)\hat{A}_j\Big)
\right]
\end{aligned}
\tag{10-17}
$$

对未触发裁剪的序列 $j$，利用链式法则求 $\nabla_\theta s_j(\theta) = s_j(\theta)\cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta(y_{j,t}\mid x, y_{j,<t})$，由此导出 GSPO 与 GRPO 在梯度结构上的本质分水岭：

$$
\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}(\theta)
= s_j(\theta)\, \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta\!\left(y_{j,t}\mid x, y_{j,<t}\right)
\tag{10-18}
$$

将式 `(10-18)` 与未裁剪 GRPO 的逐 token 梯度 $\nabla_\theta\mathcal{J}_{\mathrm{GRPO}}^{(j)}(\theta) = \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \rho_{j,t}(\theta)\nabla_\theta\ln\pi_\theta(y_{j,t}\mid x, y_{j,<t})$ 并排对照，区别立现：GSPO 把单一序列标量 $s_j(\theta)$ 提到求和号之外，全句 token 共享一致权重；GRPO 则把高抖动 $\rho_{j,t}(\theta)$ 留在求和号内部。

更危险的是**负优势非对称无裁剪爆炸**：当路由跳变令 $\rho_{j,t} \gg 1+\varepsilon$ 且优势为负（$\hat{A}_j < 0$）时，$\rho_{j,t}\hat{A}_j < (1+\varepsilon)\hat{A}_j$，使 $\min$ 恰好选中**未裁剪分支**。于是单 token 负优势梯度按 **`4.48×`**（上文 5 token 例）乃至 **`63.69×`**（下述 `E10-13`）原样放大——取 $\hat{A}_j = -1$ 时 $\rho_{j,t}\hat{A}_j$ 达 **`-4.48`** 与 **`-63.69`**——而 GSPO 在序列层将其抹平。

**为什么本例给序列比率的裁剪区间比单个 token 的窄？** 一条音频回复含 $L=500$ 个 token。如果每个 token 的对数概率都增加 $0.001$，整句的联合似然比就达到 $e^{500\times 0.001}=e^{0.5}\approx 1.65$，相当于增加约 $65\%$。

取 500 次方根后，$s_j=e^{0.001}\approx 1.001$。若沿用 $\varepsilon=0.2$，则裁剪区间的上端点 $s_j=1.2$ 对应整句联合似然比 $1.2^{500}=e^{500\ln 1.2}\approx e^{91.16}$。裁剪代理项并不能硬性限制实际比率。若要让这个端点对应的对数比率保持常数量级，可令 $\varepsilon_{\mathrm{GSPO}}=O(1/L)$。下文的 $10^{-4}$ 量级只是一种选择；其物理直觉是防止序列长度 $L$ 把微小单步概率偏移指数放大为整句比率爆炸（推导见附录 C §22.1）。

**单步检验（`E10-13`）**。长度为 1 时，$s_j=\rho_{j,1}$。设奖励为 1、0，比率为 1.1、1，忽略标准差分母中的微小常数，优势为 $+1,-1$。去掉 KL 项，GRPO 的裁剪宽度取 0.2，目标为 $(1.1-1)/2=0.05$。GSPO 若用 0.0004，目标为 $(1.0004-1)/2=0.0002$。两者采用相同裁剪宽度和优势定义时，单步代理目标才相同。

在 `E10-13` 的稀疏 MoE 独立路由抖动仿真中（$G = 8$、序列长 $L = 128$、10% token 独立发生标准差 `1.15` 翻跳），GRPO token 比率标准差达 **`0.9761`**、极端尖峰冲至 **`63.69`**、平均 `4.31%` token 遭硬裁剪；而 GSPO 将序列比率标准差稳定压缩 **`32.8×`** 至 **`0.029723`**，极端尖峰驯服至 **`1.120405`**。

在 $\varepsilon_{\mathrm{GSPO}}=4\times10^{-4}$ 下，本次模拟有 55.94% 的序列触发裁剪。只要一个比率代表整条序列，序列内就共享同一权重。但若路由扰动持续同向，平均对数差仍然可能很大。


![图151 MoE 音频强化学习稳定性对比：Token 级 GRPO 路由尖峰 vs 序列级 GSPO 几何均值平滑](../figures/fig151_concept_grpo_vs_gspo_moe_routing.png)

> **三步读图指南（图 151）**：
>
> 1. **先看左栏 `(a)` 上方的 MoE 专家切换轨迹**：旧策略 $\pi_{\mathrm{old}}$ 在 8 个音频 token 上路由至 `[E2, E1, E2, E5, E1, E4, E2, E5]`，更新到新策略 $\pi_\theta$ 后，仅 **`y3`（`E2→E7`）** 与 **`y6`（`E4→E7`）** 两个边界 token 跳槽换了专家。
> 2. **再盯住左栏 `(a)` 下方的 token 比率柱状图**：就因为这两次专家跳变，token 级 GRPO 在 `y3` 与 `y6` 处骤然耸起 **`3.28!`** 与 **`3.22!`** 两根红色尖峰，远超虚线裁剪带 `[1-ε, 1+ε]`，直接撕裂句内梯度方差。
> 3. **右栏 (b)**。八个比率的几何平均数约为 1.14，位于图中的示意区间 [0.8, 1.2] 内。若把裁剪宽度换成实验中的 0.0004，1.14 就会越过上界。是否截断梯度还要看优势的符号。

#### 🎧 对比试听组 2　人工合成的音高抖动、重复与平滑对照

**试听前请调低音量**。这两段 16 kHz 单声道音频共用导出增益 0.737657，诊断见 [MANIFEST.json](../codes/chapters/ch10/audio/MANIFEST.json)。文件名用 GRPO 和 GSPO 提示要讨论的机制。生成器直接设置基频轨迹和重复片段，没有训练两种策略。下表的跳变均方根来自剪接前的控制轨迹，不能据此比较两种优化器的音质，也不能推断训练温度。

| 试听音频链接（16 kHz 单声道，共享增益 `0.737657`） | 时长 | RMS / 峰值（dBFS） | 秒级听辨线索与声学实测 |
|---|---:|---|---|
| [ch10_grpo_collapse_high_temp_jitter.wav](../codes/chapters/ch10/audio/ch10_grpo_collapse_high_temp_jitter.wav) | `2.56 s` | `-15.964` / `-1.412` | 合成抖动轨迹的帧间基频跳变 RMS 为 63.31 Hz。在 0.86 s 和 1.62 s 起，分别能听到同一段 64 ms 声音连续出现三次。 |
| [ch10_gspo_aligned_smooth_speech.wav](../codes/chapters/ch10/audio/ch10_gspo_aligned_smooth_speech.wav) | `2.56 s` | `-15.789` / `-4.965` | 平滑对照的帧间基频跳变 RMS 为 3.50 Hz。对照上一行的两个时间点，听辨连续发声与重复剪接的差别。 |

> **本节失效边界**。在稀疏 MoE 模型上，关闭路由回放后，专家切换可能使个别 token 的重要性比率突增。若用 GSPO 而让不同长度的序列都采用 $\varepsilon=0.2$，同一裁剪端点对应的整句比率会随长度呈指数变化。比较裁剪率时应同时检查序列长度分布。

<a name="sec-10-4-3"></a>

### 10.4.3 DiffRO 直通 Gumbel-Softmax 可微 token 奖励优化

在神经编解码器 TTS（如 **CosyVoice 3**，`2505.17589`，25 Hz 6,561 码表 FSQ）中，传统在线强化学习面临双重瓶颈：每次采样完语音 token 都须跑完流匹配与声码器解码再送入外部 Whisper 算分，吞吐极低；且离散 token $\arg\max$ 抽样不可微，只能靠高方差黑箱梯度。**可微奖励优化（DiffRO，Gao et al., `arXiv:2507.05911`）** 拧动主方程的**旋钮 6**，同步击穿了这两道瓶颈。

**离散 token 空间的直通梯度通路**：既然最终目的是调整 TTS 语言模型输出离散语音 token 的对数几率 $\mathbf{z}_t$，何必绕远路先解码成 24 kHz 声波再重新编码回语义特征？DiffRO 直接在**离散语音 token 空间**预训练并冻结一个轻量级**多任务奖励器（MTR）**，直接吃进 25 Hz token 同步评估错字（ASR）、情绪（SER）、音质（SQA）与说话人属性。

要让梯度穿过离散采样直达 $\mathbf{z}_t$，DiffRO 用了两个对初学者非常友好的经典数学技巧：

1. **Gumbel-Max 戏法与 CDF 证明（为何出现 $g = -\ln(-\ln u)$？）**：对均匀随机数 $u \sim \mathcal{U}(0,1)$，变换 $g = -\ln(-\ln u)$ 的累积分布函数为 $F(g) = \Pr(u \le e^{-e^{-g}}) = \exp(-e^{-g})$。对独立噪声 $g_v$ 计算事件 $z_k + g_k > \max_{v\ne k}(z_v + g_v)$ 的积分 $\int_{-\infty}^{\infty} e^{-(x-z_k)}\exp\!\bigl(-\sum_{v} e^{-(x-z_v)}\bigr)\,dx$，令 $s = e^{-x}\sum_v e^{z_v}$ 算出精确概率 $\frac{e^{z_k}}{\sum_v e^{z_v}} = \operatorname{softmax}(\mathbf{z})_k$；再把硬 $\arg\max$ 替换为带温度 $T_g$ 的 $\operatorname{softmax}$，采样便彻底可微。
2. **直通估计器（Straight-Through，ST）前向/反向分身术**：写成 $\hat{\mathbf{y}}^{\mathrm{ST}} = \mathbf{y}_{\mathrm{hard}} + \tilde{\mathbf{y}} - \operatorname{sg}(\tilde{\mathbf{y}})$ 后，**前向传播时** $\tilde{\mathbf{y}} - \tilde{\mathbf{y}} = \mathbf{0}$，输出精确是纯粹的硬独热向量 $\mathbf{y}_{\mathrm{hard}}$（严格匹配冻结 MTR 的离散输入分布）；**反向传播时** $\nabla \mathbf{y}_{\mathrm{hard}} = \mathbf{0}$ 且 $\nabla \operatorname{sg}(\tilde{\mathbf{y}}) = \mathbf{0}$，梯度完全沿着可微的软概率 $\nabla \tilde{\mathbf{y}}$ 丝滑回传！

**极小 2-Token 前反向手算例**：设词表仅含 $V = 2$ 个语音 token，对数几率 $\mathbf{z} = (0.8, 0.2)$，抽得 Gumbel 噪声 $\mathbf{g} = (0.4, 0.0)$，温度 $T_g = 1.0$。加噪得 $(1.2, 0.2)$，软概率 $\tilde{\mathbf{y}} = \operatorname{softmax}(1.2, 0.2) \approx (0.7311, 0.2689)$，前向硬独热 $\hat{\mathbf{y}}^{\mathrm{ST}} = (1, 0)$。

现在假设冻结 MTR 给出两类 token 的下游损失梯度分别为 $\partial \mathcal{L}_{\mathrm{MTR}} / \partial \tilde{\mathbf{y}} = (0.2, 1.0)$（即 token 1 错字损失更低、更优）。先算软加权平均梯度 $\bar{g} = 0.7311 \times 0.2 + 0.2689 \times 1.0 = 0.4152$，再代入下文式 `(10-20)` 得：

$$
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_1} = 0.7311 \times (0.2 - 0.4152) = \mathbf{-0.1573}, \qquad
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_2} = 0.2689 \times (1.0 - 0.4152) = \mathbf{+0.1573}
$$

梯度下降减去负梯度（$z_1 \leftarrow z_1 + 0.1573\eta$）便自动拉高了更优 token 1 的对数几率、压低劣质 token 2——整条解析反传链条完全透明！

**直通 Gumbel-Softmax 方程与温度 $T_g$ 偏差-方差权衡**：给定文本 $Y$ 与历史语音 token，TTS 语言模型在第 $t$ 步输出对数几率 $\mathbf{z}_t \in \mathbb{R}^{V}$。独立抽取 $u_{t,v} \sim \mathcal{U}(0, 1)$ 构造标准 Gumbel 噪声 $g_{t,v} = -\ln(-\ln u_{t,v})$，在温度 $T_g > 0$ 下定义软松弛分布 $\tilde{\mathbf{y}}_t \in \Delta^{V-1}$ 与直通估计量 $\hat{\mathbf{y}}_t^{\mathrm{ST}}$：

$$
\tilde{y}_{t,v} = \frac{\exp\!\left((z_{t,v} + g_{t,v}) / T_g\right)}{\sum_{v'=1}^{V}\exp\!\left((z_{t,v'} + g_{t,v'}) / T_g\right)}, \qquad
\hat{\mathbf{y}}_t^{\mathrm{ST}} = \operatorname{one\_hot}\!\left(\arg\max_v \tilde{y}_{t,v}\right) + \tilde{\mathbf{y}}_t - \operatorname{sg}\!\left(\tilde{\mathbf{y}}_t\right)
\tag{10-19}
$$

其中 $\operatorname{sg}(\cdot)$ 为停止梯度算子。设冻结多任务奖励模型 MTR 的 token 嵌入矩阵为 $\mathbf{E}_{\mathrm{MTR}} \in \mathbb{R}^{V \times d_{\mathrm{MTR}}}$，可微查表嵌入 $\tilde{\mathbf{e}}_t = (\hat{\mathbf{y}}_t^{\mathrm{ST}})^\top \mathbf{E}_{\mathrm{MTR}}$ 送入冻结 MTR 评测 ASR、SER、SQA 与说话人属性损失，并叠加对参考策略 $\pi_{\mathrm{ref}}$ 的 KL 锚定正则：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{DiffRO}}(\theta)
&= \sum_{k \in \{\mathrm{ASR}, \mathrm{SER}, \mathrm{SQA}, \mathrm{Spk}\}} w_k\, \mathcal{L}_k\!\left(\mathrm{MTR}(\tilde{\mathbf{e}}_{1:T}),\, Y, \mathrm{attr}\right)
 + \beta_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\left(\pi_\theta(U \mid Y) \,\|\, \pi_{\mathrm{ref}}(U \mid Y)\right), \\
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}}
&= \sum_{v=1}^{V} \frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}\,\frac{\partial \tilde{y}_{t,v}}{\partial z_{t,k}}
= \frac{1}{T_g}\,\tilde{y}_{t,k}\!\left(
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,k}}
- \sum_{v=1}^{V} \tilde{y}_{t,v}\,\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}
\right)
\end{aligned}
\tag{10-20}
$$

由带温度 Softmax 雅可比 $\frac{\partial \tilde{y}_{t,v}}{\partial z_{t,k}} = \frac{1}{T_g}\tilde{y}_{t,k}(\delta_{vk} - \tilde{y}_{t,v})$（$\delta_{vk}$ 为克罗内克符号）代入链式法则，导出式 `(10-20)` 第二行并满足 $\sum_{k=1}^{V}\frac{\partial\mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} = 0$（对数几率平移不变性）。

式 `(10-20)` 清楚揭示了 **Gumbel 温度 $T_g$ 掌控的经典偏差-方差权衡**（重参数化与得分函数方差推导见附录 C §22.1）：

- **低温极限**。令 $T_g\to0^+$，大多数样本的软分布接近独热向量，雅可比趋于零。两个加噪分数之差与 $T_g$ 同阶时，梯度可能很大。若分差在零附近有光滑正密度，这种近乎平局的概率与 $T_g$ 同阶。将它乘以 $1/T_g^2$ 量级的梯度平方，得到 $1/T_g$ 量级的贡献。二元直通估计器的推导见 [Shekhovtsov，`arXiv:2110.03549v2`，命题 5](https://arxiv.org/pdf/2110.03549v2#page=7)。
- **高温极限**。当 $T_g\to\infty$，软分布趋于均匀。若上游导数有界，反向雅可比与梯度趋于零。只要真实离散期望梯度非零，此时的梯度估计就有偏。比较不同温度时，要同时检查方差、偏差与方向。

在 `E10-14` 的六项词表上，可以枚举离散期望梯度。先对含 MTR 与 KL 的纯软分支做中心有限差分检验，最大逐元素误差为 `1.03e-10`。再用 350 次抽样，分别计算纯软松弛（Soft）、直通估计器（ST）和 REINFORCE 的梯度方差。表中方差取各分量方差之和，REINFORCE 的样本估计为 0.51733。

为什么 $T_g=1.0$ 时 ST 方差为 0.396，接近 Soft 的 0.101 的四倍？Soft 在单纯形内部计算损失导数。ST 前向使用离散顶点，反向仍乘软雅可比。不同抽样会选到不同顶点，因而传回的导数也可能跳变。

表中 ST 的 $L_2$ 偏差用抽样平均梯度与真梯度之差的范数估计，包含抽样噪声。三档温度 0.1、0.3、1.0 下依次为 0.17856、0.10326、0.24030。0.3 只是本次扫描的最低点。

| Gumbel 温度 $T_g$（`E10-14`） | 软分支方差（较 REINFORCE） | 直通方差（较 REINFORCE） | 直通梯度 $L_2$ 偏差 | 与真梯度余弦相似度 |
|---:|---:|---:|---:|---:|
| `0.1`（过冷，方差爆炸） | `5.70041`（`0.09×`） | `12.08028`（`0.04×`） | `0.17856` | `0.9805` |
| `0.3` | `1.20492`（`0.43×`） | `2.95751`（`0.17×`） | `0.10326` | `0.9821` |
| `0.5` | `0.49626`（`1.04×`） | `1.36836`（`0.38×`） | `0.12416` | `0.9794` |
| **`1.0`（甜蜜区间）** | **`0.10128`（`5.11×`）** | **`0.39613`（`1.31×`）** | **`0.24030`** | **`0.9707`** |
| `2.0` | `0.01171`（`44.20×`） | `0.08699`（`5.95×`） | `0.37528` | `0.9558` |
| `4.0`（过热，偏差增大） | `0.00089`（`583.95×`） | `0.01654`（`31.28×`） | `0.46020` | `0.9422` |


![图57 DiffRO 直通 Gumbel-Softmax 温度扫描下的方差-偏差权衡与纯软 vs 直通方差压缩倍率](../figures/fig57_ch11_diffro_gumbel_temp.png)

> **三步读图指南（图 57）**：
>
> 1. **先看左栏 `(a)` 的剪刀交叉**：左对数轴（蓝实线纯软方差、绿虚线直通 ST 方差）随 $T_g$ 升高陡峭下降，右轴（棕点划线 ST 梯度 $L_2$ 偏差）先降后升，前三点为 0.17856、0.10326 和 0.12416；极低温 `T_g = 0.1` 处，ST 方差甚至反超 REINFORCE 红虚线基线高达 **`23×`**（`12.08 / 0.517`）。
> 2. **再看右栏 `(b)` 的相对方差压缩比**：红虚线标出 `1.0×` REINFORCE 等方差基线，下方浅红区是“比黑箱还抖的恶化区”。只有跨过 `T_g = 0.5–1.0` 工程作业带，两条曲线才双双跃升到基线之上。
> 3. **核对 $T_g=1.0$**。相对于 REINFORCE，纯软分支和 ST 的方差缩减倍数分别为 5.11 和 1.31，ST 的方向余弦约为 0.971。[Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 采用另一套抽样设置，适合比较趋势。精确复算图中数值请用 `E10-14`。

在跳过流匹配声码器与外部 ASR 的实测收益上，原论文 `arXiv:2507.05911` Table 2 报告 DiffRO 在 `CosyVoice 2.0-SFT` 上将英文 `seed-tts-eval` WER 由 `4.26%` 经 `+DPO` 的 `3.28%` 进一步降至 `+DiffRO-ASR` 的 `2.57%`，在基座模型上则降至 `zh 0.78% / en 1.89%`，同时避免了传统波形级 RL 昂贵的前向声码与转写打分瓶颈。

> **本节失效边界**。本例在 $T_g=0.1$ 时，ST 方差超过 REINFORCE。是否发散还取决于学习率、裁剪和奖励模型。对未见说话人或语种，若 token 奖励上升而解码波形的盲听偏好下降，应检查冻结奖励模型遗漏的失真。

<a name="sec-10-4-4"></a>

### 10.4.4 2025～2026 策略优化演进（DAPO / Dr. GRPO / SAPO / CISPO）与连续流匹配强化学习

在 GRPO 与 GSPO 确立音频在线强化学习底座之后，2025～2026 年的后训练研究沿两条主轴完成了关键工程升级：**对原版 GRPO 式 `(10-14)` 做精准的单旋钮微创手术**，以及**将在线强化学习拓展至连续流匹配与少步蒸馏语音生成器**。

**一、GRPO 家族四大修正的逐项公式对照（`DAPO` / `Dr. GRPO` / `SAPO` / `CISPO`）**

不要死记四个英文缩写——下面这张**方程差异对照表**直接标出每个算法相对于原版 GRPO 式 `(10-14)` 究竟只改了哪一个代数项：

| 算法与核验出处 | 相对 GRPO 式 `(10-14)` 的精准修改项 | 根治的音频 RL 病灶 | 直观数值效果 |
|---|---|---|---|
| **DAPO**（`2503.14476`） | 非对称裁剪 $[\!1-\varepsilon_l, 1+\varepsilon_h\!]$（`0.20 / 0.28`）+ 丢弃 $\sigma_R=0$ 组 + 全局 token 聚合 | 探索熵坍缩、全平局零梯度空转、长错句惩罚稀释 | 给罕见声学推理 token 多留 `40%` 上行探索空间 |
| **Dr. GRPO**（`2503.20783`） | 将 $1/\lvert y_j\rvert$ 换成固定的 $1/L_{\max}$；删去 $1/\sigma_R$，纯中心化 $A_j = r_j - \mu_R$ | 长错句靠“写废话”摊薄负罚；极易/极难题小方差放大噪声 | 减弱长度偏差，避免小标准差带来的额外放大 |
| **SAPO**（`2511.20347`） | 用温度可控连续软门控 $g_\tau(\rho_{j,t})$ 取代硬截断 $\operatorname{clip}(\cdot)$ | 稀疏 MoE 比率抖动触发硬截断零梯度死区 | 离群比率梯度平滑衰减而非骤断归零 |
| **CISPO**（`2506.13585`） | 改为 $\operatorname{sg}(\operatorname{clip}(\rho_{j,t}, 1-\varepsilon_l, 1+\varepsilon_h)) \cdot \hat{A}_j \ln \pi_\theta$ | PPO/GRPO 的常数分支可能截断纠错 token 的梯度 | 比率超过上界时权重封顶，仍可经 $\nabla \ln\pi_\theta$ 更新 |

对式 (10-14) 中不含 KL 的 $\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A)$ 求比率偏导。取 $\rho=1.3$，正优势 $A=1$ 选常数分支，导数为 0，负优势 $A=-1$ 选原分支，导数为 $-1$。取 $\rho=0.7$，对应导数为 $+1$ 和 0。只有正优势上越界或负优势下越界才出现平台。CISPO 将裁剪后的比率作为停止梯度的权重，仍可通过对数概率求导。

![图158 GRPO、DAPO、SAPO 与 CISPO 梯度门控曲线及 Dr. GRPO 消除长错句惩罚稀释对比](../figures/fig158_ch10_rl_gate_dapo_sapo_cispo.png)

图 158 直观刻画了上述四项修正的代数差异：左栏 `(a)` 显示原版 GRPO 在 $\rho = 1.3$ 处梯度骤降归零，DAPO 将上界放宽至 `1.28`，SAPO 以连续软门控在 $\rho = 1.5$ 保留 `0.422` 衰减权重，而 CISPO 将比率权重封顶于 `1.28` 并始终保留 $\nabla\ln\pi_\theta$ 通道。右栏 `(b)` 对比了长度归一化效应：当错误回答由 40 增至 400 token 时，GRPO 逐句除以长度使单步负罚稀释 `10×`，而 Dr. GRPO 改用固定 $1/L_{\max}$（$L_{\max}=200$）彻底消除了这一刷长度漏洞。

**二、连续流匹配与少步蒸馏 TTS 的在线强化学习**

第 6 章的现代 TTS 与第 8 章的音效模型普遍采用连续时间最优传输流匹配（OT-CFM / Rectified Flow）。初学者常问：**“为什么不能直接把 GRPO 套在流匹配 TTS 上？”**

原因非常物理：标准流匹配推理走的是**确定性常微分方程（ODE）**——给定初始噪声 $\mathbf{x}_1$，每一步去噪后的下一个状态 $\mathbf{x}_{\tau-\Delta\tau}$ 唯一确定，条件分布退化成一个没有宽度的狄拉克 $\delta$ 尖峰！既没有随机探索多样性，也算不出有限的步级对数似然 $\ln \pi_\theta(\mathbf{x}_{\tau-\Delta\tau} \mid \mathbf{x}_\tau)$，策略梯度根本无从下手。2025 年的三项代表工作漂亮地打通了这条通道：

- **Flow-GRPO（Liu et al., `arXiv:2505.05470`）与 DanceGRPO（Xue et al., `arXiv:2505.07818`）**：将确定性流匹配 ODE 改写为边际分布严格等价的反向随机微分方程（SDE），沿连续流时间 $\tau \in [0, 1]$ 每步注入微量高斯探索噪声 $\sigma_\tau d\bar{\mathbf{w}}_\tau$：

$$
d\mathbf{x}_\tau = \left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \frac{\sigma_\tau^2}{2}\,\nabla_{\mathbf{x}_\tau}\ln p_\tau(\mathbf{x}_\tau)\right]d\tau + \sigma_\tau\, d\bar{\mathbf{w}}_\tau
$$

按 Flow-GRPO 逆向约定（$\tau = 1 - \tau_{\mathrm{OT}}$，$\tau=1$ 噪声至 $\tau=0$ 数据），插值满足 $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau\boldsymbol{\epsilon}$。

由 $\mathbf{v}_\theta \approx \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_\tau]$ 消去 $\mathbf{x}_0$，得到 $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_\tau] = \mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta$。

对条件高斯 $\mathbf{x}_\tau \mid \mathbf{x}_0 \sim \mathcal{N}((1-\tau)\mathbf{x}_0, \tau^2 \mathbf{I})$ 应用 Tweedie 恒等式，在 $0 < \tau < 1$ 导出得分 $\nabla_{\mathbf{x}_\tau}\ln p_\tau = -\mathbb{E}[\boldsymbol{\epsilon}\mid \mathbf{x}_\tau]/\tau = -[\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta]/\tau$。

代入逆向 SDE 并沿 $d\tau = -\Delta\tau$ 做一步 Euler–Maruyama 离散，得到转移分布 $\mathcal{N}(\boldsymbol{\mu}_\theta,\, \sigma_\tau^2\Delta\tau\,\mathbf{I})$，其显式均值为 $\boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau) = \mathbf{x}_\tau - \bigl[\mathbf{v}_\theta + \frac{\sigma_\tau^2}{2\tau}(\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta)\bigr]\Delta\tau$。

固定 $\sigma_\tau > 0$ 时，该单步转移的对数似然为 $-\frac{\|\mathbf{x}_{\tau-\Delta\tau} - \boldsymbol{\mu}_\theta\|^2}{2\sigma_\tau^2 \Delta\tau} + \text{const}$。

**一维单步手算例**：取 $\tau = 0.5, \Delta\tau = 0.1, \sigma_\tau = 0.2, x_\tau = 1.0$、旧/新速度 $v_{\mathrm{old}} = 0.8, v_\theta = 0.9$ 与采样状态 $x_{\tau-\Delta\tau} = 0.88$。此时 $\sigma_\tau^2 / (2\tau) = 0.04$、转移方差 $\sigma_\tau^2\Delta\tau = 0.0040$，算得 $\mu_{\mathrm{old}} = 0.9144$、$\mu_\theta = 0.9042$。

由此得对数似然比 $\ln\rho = -\frac{(0.88 - 0.9042)^2 - (0.88 - 0.9144)^2}{2\times 0.0040} = +0.0747$，对应 GRPO 比率 $\rho = e^{0.0747} = \mathbf{1.0776}$。

**双端奇异边界**：$\tau \to 0^+$ 时得分因子 $1/\tau$ 发散，$\sigma_\tau \to 0^+$ 时对数似然分母 $2\sigma_\tau^2\Delta\tau \to 0$ 引爆比率，工程上常取 $\sigma_\tau = a\sqrt{\tau / (1-\tau)}$ 并跳过终端 $\tau \to 0$ 步。`F5R-TTS`（`arXiv:2504.02407`）则由网络直接预测流目标的高斯参数，再以 `1 - WER` 与说话人相似度加权作 GRPO 奖励。

- **DMOSpeech（Li et al., `arXiv:2410.11097`）与 DMOSpeech 2（Li et al., `arXiv:2507.14988`）**：前者把分布匹配蒸馏（DMD2）与 CTC、说话人验证损失结合，训练四步合成模型。后者还用 GRPO 优化时长预测器。其常规学生模型采样四步，若采用教师引导采样，则先由教师运行约 6～14 步，再由学生运行 2～3 步。

<a name="sec-10-4-5"></a>

### 10.4.5 音频强化学习算法选型对照与章节边界声明

将 §10.3 与 §10.4 涵盖的主流对齐算法置于同一张工程决策矩阵中，便于不同模态、算力与反馈形态的团队快速定位起点（多卡 `ms-swift` / `verl-omni` / `TRL` 开关详见 `HB-03 §2.6`）：

| 算法家族与代表作 | 所需数据与参考模型 | 核心优势 | 典型音频失效边界 | 适用音频任务 |
|---|---|---|---|---|
| **DPO**（SpeechAlign / Tango 2 / Emo-DPO / OpenOmni） | 离线成对偏好 + 需 $\pi_{\mathrm{ref}}$ | 实现最简、显存可控、训练稳定 | 长短语音对诱发时长偏置；静态离线天花板 | Talker 稳态、情绪控制、T2A 排序 |
| **SimPO**（`2405.14734`） | 离线成对偏好、**免 $\pi_{\mathrm{ref}}$** | 长度归一化根治时长偏置、省显存 | 缺参考锚点，过高 $\beta_{\mathrm{SimPO}}$ 易导致分布漂移 | 时长悬殊的表现力 TTS / 播客偏好对齐 |
| **KTO / TKTO**（`2402.01306` / `2510.05799`） | **非成对**二元正负反馈 + 需 $\pi_{\mathrm{ref}}$ | 直接复用线上点踩日志，支持 token 级定向修错 | 对正负样本比例与参考点 $z_0$ 估计敏感 | 生产 TTS 遥测纠错与长尾难词修复 |
| **GRPO**（R1-AQA / Audio-R1 / Hibiki-Zero） | 在线组采样 $G$ + 程序验证器 + $\pi_{\mathrm{ref}}$ | 省去 Critic 显存、直连 WER/tIoU 等客观指标 | 全平局零方差坍塌、长度偏置、MoE 抖动 | 稠密主干声学问答、事件定位、同传 |
| **DAPO / Dr. GRPO / SAPO / CISPO** | 在线组采样 $G$ + 动态过滤/软门控 | 缓解同奖组更新停滞、长度偏置或硬裁剪引起的代理梯度消失 | 需精细调校裁剪上界或动态批次吞吐 | 长思维链声学推理与多步语音工具调用 |
| **GSPO**（`2507.18071`） | 在线组采样 $G$ 与序列级比率 | 对数平均可减弱孤立的路由跳变 | 需按序列长度和更新幅度校准裁剪区间 | 稀疏 MoE 全模态模型后训练 |
| **Flow-GRPO / DanceGRPO / DMOSpeech 2** | 连续流 ODE→SDE 采样 + 声学指标 | 打通连续流匹配/少步蒸馏 TTS 的在线 RL | SDE 噪声调度过大会损伤高保真高频纹理 | Rectified Flow / CFM 语音与音效生成 |
| **DiffRO**（`2507.05911`） | 冻结 token 级 MTR 与 Gumbel-Softmax | 训练时可跳过声码器解码 | 低温时方差可能很高，冻结的 MTR 可能漏掉失真 | 离散语音 token 的 TTS 多任务对齐 |
| **DuplexPO / MGRD / Rubric RLHF**（见 §10.5 `[★★]`） | 关键窗口掩码 / 声学锚定 / 生成式 RM | 解耦交互时机；破除倒置扩展与“答题机”陷阱 | 依赖精准窗口切分与经校准的生成式裁判 | 全双工打断、复杂声学推理与自然口语对话 |
| **VRPO**（首创 **LLaDA 1.5** `2505.19223`；音频落地 **DIFFA-2** `2601.23161`） | 吸收态离散扩散蒙特卡洛对偶 ELBO | 降低离散扩散非精确似然估计方差 | 仅适用于掩码离散扩散语言模型 | **完整推导唯一归口第 16 章 §16.3** |

> **章节边界声明**：离散扩散音频大模型不具备自回归精确逐 token 似然——例如 **DIFFA-2**（`arXiv:2601.23161`）所采用的 **VRPO**（首创于 **LLaDA 1.5**，`arXiv:2505.19223`）依赖吸收态连续时间 ELBO 与对偶采样推导。本章不展开 VRPO 推导，详见 **[第 16 章 §16.3](16_continuous-and-diffusion-audio-lm.md#sec-16-3)** 与 **[附录 C §22.2](22_appendix-advanced-math.md#sec-22-2)**。

---

<a name="sec-10-5"></a>

## 10.5 `[★★ 进阶选读]` 全双工 RL、声学锚定过滤、2026 后 RLVR 音频 RLHF 与分布式稳定

> **双轨提示**：本节面向从事全双工对话对齐、复杂声学推理强化学习、后 RLVR 生成式奖励模型与大规模多卡全模态训练的进阶研究者与系统工程师。首遍学习核心主干时可跳过本节，直接阅读 §10.6。真实多卡 CLI 启动脚本与 `ms-swift` / `verl-omni` / `TRL` / `OpenRLHF` 配置文件归口 Layer-2 研究手册 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 与 [HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)，本节聚焦算法机制与显存/通信原理。

将强化学习从单轮音频问答和静态语音合成推向**实时全双工对话**、**开放式多轮语音交互**与**百亿稀疏 MoE 集群**时，通用 RLVR 会遭遇四道工程暗礁：全双工时序梯度破坏语言智力、长思维链奖励被文本替身污染、纯可验证规则把对话模型压扁为“答题机”，以及异构音频输出头在分布式零冗余优化器下的通信冲突。本节逐一剖析这四项 2025～2026 年前沿突破。

<a name="sec-10-5-1"></a>

### 10.5.1 DuplexPO 与动态关键窗口上的 FCDR 解耦

[第 11 章](11_full-duplex-dialogue.md) 将从状态机角度系统剖析全双工对话五态与打断退让难题。全双工强化学习探索包括评估语义智商与交互情商的 **WavReward**（`2505.09558`）、在线自动标注框架 **ORISE**（COLM 2025）、将内容与时机拆成双轴的 **Dual-Axis GRM**（`2604.14920`），以及在响应延迟、非打扰退让与主动互动多维上联合优化的 **Multi-Faceted Interactivity Alignment**（Ohashi et al., `arXiv:2606.11167`）。

交互更流畅时，问答表现是否也能保持？这就是**智力与交互动力学权衡（Intelligence–Dynamics Trade-Off）**问题。应同时比较轮次行为和 OpenBookQA、MMSU 等问答指标。仅凭不同系统的分差，无法断定对全部 token 施加打断奖励会损害推理能力。

**DuplexPO**（Li et al., `arXiv:2607.07148`）将“何时说”的时机决策与“说什么”的内容生成分开优化。窗口限制了直接计入策略损失的位置，模型仍可能通过共享参数影响其他位置。

以一段五分钟的对话为例，可围绕轮次交接、听者回馈和用户打断选取**动态关键窗口（Dynamics-Critical Windows）$W_i$**。DuplexPO 只对窗口内采样的 token 计算策略损失，并用 KL 项限制新策略偏离采样时的策略。在论文表 4 中，SFT 基线与 DuplexPO 的 OpenBookQA 准确率分别为 72.2% 和 73.7%，MMSU 准确率分别为 54.9% 和 56.2%。

> **阅读顺序提示**：本节推荐在[第 11 章 §11.1–§11.4](11_full-duplex-dialogue.md#sec-11-1)之后精读；下方已内置最小自包含卡片，按章号顺序阅读也无需提前跳转。
>
> **全双工五态与打断四物理量最小自包含卡片**
>
> - **五态状态机**：`IDLE`（静默待机）、`LISTEN`（倾听用户）、`WAIT`（句中停顿守候）、`SPEAK`（系统播报）、`DUAL`（边听边说重叠态）。
> - **话轮边界**：**TRP**（话轮转换相关处）指用户语义或韵律上适合接话的边界；**附和词 Backchannel**（“嗯/好的”，不夺话轮）要求系统保持稳定不卡壳，而**真实打断 Barge-in**（用户改口夺回话轮）要求系统立刻停播退让。
> - **进入 `FCDR` 的四个物理量**：起音偏移帧误差 $\lvert e \rvert$（相对理想接话点的帧偏差）、被打断后拖尾不收声帧数 $n_{\mathrm{tail}}$（抢话拖尾惩罚）、回馈词合规指标 $\mathrm{bc} \in \{0, 1\}$（听见“嗯”是否稳定不误停）、以及语义连贯/多余抢话正则项 $c$（或 $\mathrm{reg}$，防“为拿零拖尾高分干脆彻底闭嘴当哑巴”）。

**FCDR 四项正交奖励分解（先定义公式，再代数值）**：在动态关键窗口 $W_i$ 内，**分因子对话动力学奖励（Factorized Conversational Dynamics Reward，FCDR）** 将第 $k$ 条采样的时序信用精确拆解为四个正交项：

$$
R_{\mathrm{FCD}}^{(i,k)}
= \lambda_{\mathrm{on}}\, m_{\mathrm{on}}^{(i)}\, R_{\mathrm{on}}^{(i,k)}
+ \lambda_{\mathrm{bc}}\, m_{\mathrm{bc}}^{(i)}\, R_{\mathrm{bc}}^{(i,k)}
+ \lambda_{\mathrm{off}}\, m_{\mathrm{off}}^{(i)}\, R_{\mathrm{off}}^{(i,k)}
+ \lambda_{\mathrm{reg}}\, R_{\mathrm{reg}}^{(i,k)}
\tag{10-21}
$$

式 `(10-21)` 借三个开关 $(m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)}) \in \{0, 1\}^3$ 将对话动力学映射到三类事件，并叠加常开抢话罚项 $R_{\mathrm{reg}}^{(i,k)}$：常规轮次接话取 **`(1, 0, 0)`**，激活按 $e_{i,k} = \Delta(\hat{g}_{i,k} - g_i)$ 指数衰减的起音核 $R_{\mathrm{on}}^{(i,k)}$；听者非打扰回馈取 **`(0, 1, 0)`** 激活 $R_{\mathrm{bc}}^{(i,k)}$。

用户抢话打断则取 **`(0, 0, 1)`**（纯退让，激活拖尾罚项 $R_{\mathrm{off}}^{(i,k)}$）或 **`(1, 0, 1)`**（退让后恢复起音）。一手边界说明：原论文未公开权重四元组 $(\lambda_{\mathrm{on}}, \lambda_{\mathrm{bc}}, \lambda_{\mathrm{off}}, \lambda_{\mathrm{reg}})$ 与指数核带宽具体数值 `[论文未公开]`，下文纸笔算例与实验 `E10-15` 均采用公开结构下的示范权重验证解耦性质。

**正文 12-token 纸笔教学算例**。将式 `(10-21)` 代入某次用户打断关键窗口 $W_i$：覆盖 $T=12$ token 回复中的第 3、4、5 步（其余 9 步为普通语义内容），采样 $G = 4$ 条轨迹，事件开关为 $(m_{\mathrm{on}}, m_{\mathrm{bc}}, m_{\mathrm{off}}) = (1, 0, 1)$。

在示范结构中，四项单因子具体写为起音指数核 $R_{\mathrm{on}} = e^{-0.35|e|}$、拖尾罚项 $R_{\mathrm{off}} = -n_{\mathrm{tail}}$、喋喋罚项 $R_{\mathrm{reg}} = -c$，示范权重取 $(1.0, 0.8, 0.5, 0.25)$。四条轨迹的起音误差 $|e|$ 为 `[0, 2, 4, 7]` 帧、拖尾 $n_{\mathrm{tail}}$ 为 `[0, 1, 3, 6]` 帧、多余抢话 $c$ 为 `[0, 0, 1, 2]`。手算第 2 条轨迹（$e=2, n_{\mathrm{tail}}=1, c=0$）：

$$
R_{\mathrm{FCD}}^{(i, 2)} = 1.0 \times e^{-0.35 \times 2} - 0.5 \times 1 - 0.25 \times 0 = 0.4966 - 0.5000 = \mathbf{-0.0034}
$$

同理算出全部四条 FCDR 得分为 `[+1.0000, -0.0034, -1.5034, -3.4137]`，按总体标准差（`ddof=0`）归一化截断优势为 `[+1.1902, +0.5871, -0.3145, -1.4628]`；窗口掩码过滤后，窗口外 9 个语义 token 的代理项偏导精确为 **`0.0`**。

> **参数隔离对照说明**：上文为**正文 12-token 纸笔教学算例**，取 $T=12$、$\lvert e\rvert=[0, 2, 4, 7]$、$n_{\mathrm{tail}}=[0, 1, 3, 6]$，`ddof=0` 组优势为 `[+1.1902, +0.5871, -0.3145, -1.4628]`，便于读者手算核对。文末 **`E10-15` 为独立的 10-token CLI 核验算例**，取 $T=10$、窗口索引 $\{2,3,4\}$、$\lvert e\rvert=[0, 1, 3, 6]$、$n_{\mathrm{tail}}=[0, 1, 4, 8]$，`ddof=0` 组优势为 `[+1.0881, +0.7066, -0.3031, -1.4916]`、裁剪策略梯度范数为 `0.08571`；两套参数相互独立，请分别核对。

式 (10-22) 是教学展开，其中参考策略取采样时的行为策略。在窗口 $W_i$ 内计算组归一化并将优势截断至 $[-5, 5]$ 以抑制异常长拖尾引发的梯度爆炸，最后仅对 $t \in W_i$ 累积策略更新目标：

$$
\begin{aligned}
&A_{i,k} = \operatorname{clip}\!\left(\frac{R_{\mathrm{FCD}}^{(i,k)} - \mu_i}{\sigma_i + \delta},\; -5,\; 5\right), \\
&\mathcal{J}_{\mathrm{DuplexPO}}(\theta) = \mathbb{E}_{W_i}\!\Biggl[
\frac{1}{G}\sum_{k=1}^{G}\frac{1}{|y_{i,k}|}\sum_{t \in W_i}
\min\!\Bigl(\rho_{i,k,t}(\theta) A_{i,k}, \\
&\qquad\qquad \operatorname{clip}\!\left(\rho_{i,k,t}(\theta), 1-\varepsilon, 1+\varepsilon\right) A_{i,k}\Bigr)
- \beta_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
\Biggr]
\end{aligned}
\tag{10-22}
$$

式 `(10-22)` 保证了一条硬代数不变性：对任意窗口外语义 token $t \notin W_i$，策略替代目标对其对数概率的偏导恒为零。实验 `E10-15` 实测窗口外语义梯度泄漏为精确 `0.0`，而窗口内梯度范数保持 `0.08571`。

注意两点细微机制：第一，外层除以全句长度 $|y_{i,k}|$ 而非窗长 $|W_i|$，使单窗时序梯度按窗口占比 $|W_i|/|y_{i,k}|$ 缩放（长回答时机步更温和，改除 $|W_i|$ 则与句长无关）；第二，全局 KL 覆盖窗外充当**防漂移锚点**，抑制共享参数退化——在窗外二分类 $p=0.8, q=0.5$ 处，单位权重 KL 对当前 logit 施加 $p(1-p)\ln 4 = 0.16\ln 4$ 的回拉梯度。

`arXiv:2607.07148` 表 2 中，DuplexPO 在 Fisher 的完整轮次与回馈事件上的退让率分别为 98.7% 和 100%。表 3 的 Full-Duplex-Bench v3 按用户恢复说话前是否交回发言权计，退让率为 100%。在 `E10-15` 仿真中，朴素全局 RL 把退让率从 `76.0%` 推至 `97.09%` 却将推理拉低至 `69.08%`；DuplexPO 则达成 **`99.38%`** 退让率与 **`78.12%`** 推理保留（净挽回 **`+9.04`** 个百分点）。


![图58 全双工退让率与推理保留分的教学模拟及关键窗口掩码](../figures/fig58_ch11_duplexpo_fcdr_pareto.png)

> **三步读图指南（图 58）**：
>
> 1. **左栏 (a) 是教学模拟**。退让率从 76.0% 出发。全局更新的终点约为 97.1%，推理保留分降至 69.1%。窗口更新的终点约为 99.4% 和 78.1%。图中推理起点为 78.4%，`E10-15` 为 78.5%。这些分数仅展示假设的权衡，论文的 OpenBookQA 和 MMSU 结果见本节开头。
> 2. **右栏 (b)**。按 12.5 Hz 将 4.8 秒对话分成 60 帧。纵轴显示帧是否直接计入代理目标。全局更新选中全部 60 帧。掩码为 1 时，实际梯度仍受优势和裁剪影响。
> 3. **看 2.56 秒处的打断**。窗口更新只选中附近 8 帧，共 640 ms。窗外代理项对当地对数概率的偏导为零。共享权重更新与全局 KL 仍可改变其他位置的输出。

> **本节失效边界**。向前或向后移动关键窗，检查是否仍覆盖打断起始帧，并固定原语义位置测量梯度。若窗口已错过目标事件，观察到的窗外零梯度无法说明时机学习有效。

<a name="sec-10-5-2"></a>

### 10.5.2 MGRD 声学锚定拒绝筛选与迭代蒸馏闭环

第 7 章 §7.4 从注意力稀释角度揭示了声学思维链的“倒置扩展（Inverted Scaling）”病理——音频大模型把长 `<think>` 写成了脱离声波的**文本替代推理（STT）**。在算法实现层面，**Step-Audio-R1**（`arXiv:2511.15848`）通过**模态锚定推理蒸馏（Modality-Grounded Reasoning Distillation，MGRD）** 将声学锚定约束正式写入后训练迭代优化循环。

为何单靠标准答案正确性做 GRPO 救不了文本替身？因为对于四选一音频题或常识可猜的场景题，模型即便完全忽略原始音频、仅凭虚构剧本猜中选项，纯正确性奖励依然会给这条伪推理轨迹颁发**满额正优势**，反而加速强化“不听声音只靠瞎猜”的捷径回路。MGRD 通过两道串联防线堵死这条漏洞：

$$
\begin{aligned}
R_{\mathrm{MGRD}}(y_j \mid \mathbf{X}_a, y^*)
&= r_{\mathrm{acc}}(y_{\mathrm{ans}, j}, y^*)
 + \lambda_g\, r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a)
 + \lambda_{\mathrm{fmt}}\, r_{\mathrm{fmt}}(y_j), \\
\mathcal{D}_{\mathrm{ATT}}^{(m)}
&= \left\{(\mathbf{X}_a, \mathbf{X}_p, y_j) \;\middle|\; r_{\mathrm{acc}} = 1 \;\land\; r_{\mathrm{fmt}} = 1 \;\land\; r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a) \ge \theta_g \right\}
\end{aligned}
\tag{10-23}
$$

整个 MGRD 训练以四步闭环交替推进：先做冷启动 SFT，随后在每轮外层迭代 $m = 1,\dots,M$ 中采样候选轨迹并按式 `(10-23)` 执行声学锚定拒绝过滤，再于通过门槛 $\theta_g$ 的真实声学思考集 $\mathcal{D}_{\mathrm{ATT}}^{(m)}$ 上自蒸馏 SFT，最后施加含格式与声学锚定的复合奖励 GRPO。

Step-Audio-R1 消融同时表明，严格检查 `<think>...</think>` 结构的格式奖励 $r_{\mathrm{fmt}}$ 不可或缺，否则多轮迭代中极易发生推理长度坍缩。一手边界说明：原论文未公开声学锚定权重 $\lambda_g$ 与外层迭代轮次 $M$ 的具体数值 `[论文未公开]`。

为让初学者直观看懂什么是“脱离声波的文本捷径（STT）”与“真声学锚定思考（ATT）”，先看一条经典反讽音频样本：录音里说话人拖长尾音、伴随着冷笑与警笛声说出一句 *“真棒”*：

- **文本捷径轨迹（STT，遭 MGRD 剔除）**：`<think>音频转写文字是“真棒”，语义上表示正面赞美，所以情绪偏积极……</think>`——哪怕碰巧猜中选择题，也完全没听声学线索；
- **声学锚定轨迹（ATT，获 MGRD 放行）**：`<think>0.8–1.4 s 处“棒”字基频反常下沉并拉长，后接短促冷笑声，与字面赞美形成韵律冲突，真实意图为反讽。</think>`。

工程上如何自动度量声学锚定度 $r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a)$？常见有两条互补实现：一是由声学证据校验器核对 `<think>` 中引用的时间戳、音高、停顿或事件是否与真实声学特征吻合；二是做**反事实遮音检验**——把音频特征 $\mathbf{X}_a$ 抹空只留纯文本转写，若该思考链仍能毫无障碍地推导出同一结论，说明它高度依赖文本捷径而非物理声音。

实验 `E10-16` 在一组 8 条音频推理采样轨迹（含 3 条真正依托声学证据答对、2 条高分撞运气的低锚定文本替身、3 条答错轨迹）上定量对比了两种范式：

- **朴素纯正确性 GRPO**：把全部 5 条答对轨迹一视同仁保留下来，平均声学锚定度仅 `0.5900`，更糟糕的是，2 条文本替身捷径拿到了高达 **`+0.7746`** 的正相对优势，与真正听懂声音的轨迹毫无区分。
- **MGRD 过滤加复合奖励**：拒绝滤波器精准踢出全部 2 条低锚定捷径，将自蒸馏语料平均声学锚定度拉升至 **`0.8500`**；在 $\lambda_g = 0.60$ 的 GRPO 优势分配中，真正声学锚定轨迹获得 **`+0.9884`** 主导正优势，文本替身优势被腰斩至 **`+0.3565`**。

进一步可求出 `E10-16` 这一 8 轨迹组的**精确权重工作窗**：全组均值奖励为 $\mu_R = 0.80 + 0.50\lambda_g$，两条文本捷径均分为 $1.20 + 0.20\lambda_g$，高锚定答错轨迹（$r_{\mathrm{acc}}=0, r_{\mathrm{ground}}=0.60$）得分为 $0.20 + 0.60\lambda_g$。

要令捷径均优势翻负，须满足 $1.20 + 0.20\lambda_g < 0.80 + 0.50\lambda_g \iff \lambda_g > 4/3 \approx \mathbf{1.33}$；取 $\lambda_g = 1.50$ 时捷径均优势精确翻负至 **`-0.0611`**，真声学轨迹升至 `+1.1297`。而要防止高锚定错题反超低锚定蒙对题，须满足 $0.20 + 0.60\lambda_g < 1.20 + 0.20\lambda_g \iff \lambda_g < \mathbf{2.50}$。因此 MGRD 的精确有效窗口为 **`1.33 < λ_g < 2.50`**。

![图124 双轴梯度门控概念图：DuplexPO 帧级关键窗掩码（m_t）与轨迹级声学裁判门控（w_i）RLVR 闭环](../figures/fig124_concept_duplexpo_mgrd_windows.png)

> **三步读图指南（图 124）**：
>
> 1. **左栏 (a) 的帧级掩码**。三行分别是用户通道、系统通道与 FCDR 掩码。用户打断、系统发出 `<sil>` 退让时，窗口内 $m_t=1$。其余位置 $m_t=0$，不直接参加这部分策略更新。
> 2. **再看右栏 `(b)` 轨迹级声学裁判门控（$w_i \in \{0,1\}$）与 RLVR 闭环**：策略 $\pi_\theta$ 采样的同组轨迹 $y_1\dots y_4$ 并行送入客观 RLVR 验证器（输出 $r_i \in \{0,1\}$）与反事实剥离音频的声学裁判（输出 $w_i \in \{0,1\}$），剔除纯文本捷径 $y_1$（$w_1=0$）与零方差空转组 $y_4$，仅放行具声学证据的 $y_2, y_3$ 进入更新（反讽实例详看 [第 7 章图 111](07_audio-understanding-reasoning.md#sec-7-4-2)）。
> 3. **右下角的联合更新示意**。把轨迹权重 $w_i$ 与帧掩码 $m_t$ 相乘，得到 $\nabla_\theta J \propto \frac{1}{G}\sum_i w_i \hat{A}_i \sum_t m_t \nabla_\theta \ln \pi_\theta(y_{i,t})$。这决定哪些项进入求和。对同一组问答还要比较更新前后的输出，才能判断共享参数是否改变了语义表现。

<a name="sec-10-5-3"></a>

### 10.5.3 2026 后 RLVR 范式转向：“可验证奖励陷阱”与 Rubric 生成式音频 RLHF

2025 年，受文本数学推理浪潮鼓舞，音频后训练几乎全面押注纯规则可验证奖励强化学习（RLVR）。然而 2025 下半年至 2026 年的两组关键实证，重新界定了音频后训练的范式边界。

首先，**Omni-R1**（Rouditchenko et al., `arXiv:2505.09439`）通过一项关键的反直觉消融实验发现：即便完全不给音频大模型输入任何音频样本、仅用**纯文本 GRPO** 微调其语言推理主干，模型在多选音频理解基准上依然能刷出可观涨幅。这一发现敲响警钟——封闭式选择题上的 RLVR 刷分，有相当比例源自文本推理格式与选项猜测先验，而非真正提升了连续声学感知。

紧接着，**Step-Audio-R1.5**（Zhang et al., `arXiv:2604.25719`，32B 闭源权重）——须与双脑流式 `Step-Audio-R1.1` 及开源 `Step-Audio-R1` 严格区分——正式诊断出音频后训练的**“可验证奖励陷阱（Verifiable Reward Trap）”**。

当强化学习过度围绕封闭客观题（单选字母、离散标签或单一 WER）施压时，策略被迫将连续丰富、饱含副语言与情绪细微变化的人类声音强行坍缩为僵硬的离散文本判定。结果是模型虽在客观选择题上逼近天花板，却在开放式多轮语音对话中沦为机械生硬、丧失韵律自然度与情感共鸣的**“答题机”**。

为跳出这一陷阱，2026 年的前沿系统完成了从“唯 RLVR 论”向**后 RLVR 音频 RLHF 与三元混合后训练**的战略转向：

1. **Rubric 生成式奖励模型音频 RLHF（`Step-Audio-R1.5`，纯文本输出 `AQTA`）**：针对音频输入→文本输出（`AQTA`，`arXiv:2604.25719`），引入细则引导的多维生成式奖励模型（Generative RM），联合评估声学分析正确性、多轮语境共情与口语化文本表达（注：`R1.5` 本身不直接输出语音波形）。依托该范式，`Step-Audio-R1.5` 在 8 项权威音频基准取得 **`77.97`** 均分——**`MMSU` `79.03`**、**`Big Bench Audio` `98.30`**、**`MMAU` `77.90`**，并在多轮口语记忆基准 **Audio MultiChallenge**（`2512.14865`）获 **`41.15`**。
2. **任务定制的声学 RLHF 与多 token 解码**：**StepAudio 2.5**（Lin et al., `arXiv:2605.23463`）共用音频语言主干。ASR 以可验证的多 token 解码提高转写效率，TTS 将偏好 RLHF 与上下文监督结合，实时对话则用生成式奖励模型和交互准则优化响应。
3. **2026 音频后训练三元协同架构**：工业界最终收敛为三支柱分工——**RLVR（DAPO / GSPO / MGRD）**守住声学定位、逻辑计算与工具调用的客观下限；**Rubric 生成式音频 RLHF**塑造共情回复（`R1.5` 文本侧）与对话韵律（`StepAudio 2.5` 语音侧）；**DiffRO / Flow-GRPO / DMOSpeech 2**直接对齐神经编解码器与流匹配合成的微观波形质感。

什么是真实可用的**实时语音输出口语评分细则（Spoken Output Rubric，对应 `StepAudio 2.5` Realtime 等语音输出分支）**？下面展示一条针对用户焦急倾诉 *“我明天就要考试了，现在压力大得睡不着”* 的四维声学评分卡示例：

| 口语评分维度 | 高分表现（奖励 `+1`） | “答题机”低分反例（惩罚 `-1`） |
|---|---|---|
| **1. 声学共情与语速** | 语速略放缓、语调温暖柔和，开场先共情安抚情绪 | 冰冷播音腔、语速飞快像在背诵心理百科条目 |
| **2. 口语精炼度** | 控制在 `20～25 秒` 内，短句自然换气、无列表符号 | 念出“第一、第二、第三点……”长达一分半钟 |
| **3. 可执行安慰建议** | 给 1～2 个当下就能做的呼吸或整理重点微动作 | 堆砌空泛大道理或答非所问 |
| **4. 零书面/机械伪影** | 无 Markdown 符号误读、无机械重复口头禅 | 朗读出星号、冒号或生硬顿读拖腔 |

<a name="sec-10-5-4"></a>

### 10.5.4 MoE 专家并行（EP）稳定性、DeepSpeed ZeRO-2/3 音频头边界与显存预算

把上述算法落地到真实 GPU 集群前，音频序列独有的**长度膨胀**与**多子模块异构拓扑**带来四项必须提前算清的系统账：

1. **音频帧率决定长序列显存地板**：对比纯文本约 `3.5 tok/s` 的密度，未经降采样的 50 Hz 编码器每 10 分钟音频高达 `30,000` token；25 Hz（CosyVoice / Step-Audio）为 `15,000` token；12.5 Hz（Mimi / GLM-4-Voice / Kimi-Audio / Qwen3-Omni AuT）压至 `7,500` token；6.25 Hz 分块（MiMo-Audio）进一步降至 `3,750` token。长上下文训练务必配合 FlashAttention `varlen` 打包与激活重计算（Activation Checkpointing）。
2. **BF16 精度与混合精度 AdamW 显存分解**：音频前端（深层 Conformer、对数梅尔谱归一化）以及 Gumbel-Softmax、Schulman KL 指数项在 FP16 下极易触发动态缩放溢出（NaN），工业界已全面统一采用 **`bfloat16`** 计算配 **`fp32`** 优化器状态。初学者常困惑“全参训练每参数占 **16 字节**到底怎么凑出来的、ZeRO-1/2/3 又分别切掉了哪几块？”把这 16 字节逐项拆开便一目了然：

    | 存储项 | 精度与每参数字节 | ZeRO-0（不切） | ZeRO-1（切优化器） | ZeRO-2（切优+梯） | ZeRO-3（全量切） |
    |---|---:|---|---|---|---|
    | **前向权重** | BF16 · **`2 B`** | 整存 | 整存 | 整存 | 按 $1/P_{\mathrm{DP}}$ 切分 |
    | **反向梯度** | BF16 · **`2 B`** | 整存 | 整存 | 按 $1/P_{\mathrm{DP}}$ 切分 | 按 $1/P_{\mathrm{DP}}$ 切分 |
    | **FP32 主权重 + Adam $m, v$** | FP32 · `4+4+4 = 12 B` | 整存 | 按 $1/P_{\mathrm{DP}}$ 切分 | 按 $1/P_{\mathrm{DP}}$ 切分 | 按 $1/P_{\mathrm{DP}}$ 切分 |
    | **每参数单卡合计** | **`16 B` 总账** | `16` | `4 + 12/P` | `2 + 14/P` | `16/P` |

    记总参数量 $N$、数据并行度 $P_{\mathrm{DP}}$、专家并行度 $P_{\mathrm{EP}}$、专家参数占比 $f_{\mathrm{exp}}$，单卡局部参数量为 $N_{\mathrm{loc}} = N(1 - f_{\mathrm{exp}} + f_{\mathrm{exp}}/P_{\mathrm{EP}})$。

    激活重计算显存近似式 `(10-24)` 中，括号内的 **$2 L_{\mathrm{lyr}}$** 对应每层仅保留 1 份 BF16 输入边界张量（2 字节 × $L$ 层），而常数 **`34`** 对应反向传播逐层重算单个 Transformer 块内部注意力、前馈与归一化中间量时的峰值暂存字节系数（详见第 13 章与 Megatron 激活账本）：

    $$
    M_{\mathrm{static}}(z) = \frac{1}{2^{30}}
    \begin{cases}
    16 N_{\mathrm{loc}}, & z = 0 \\
    \left(4 + \frac{12}{P_{\mathrm{DP}}}\right) N_{\mathrm{loc}}, & z = 1 \\
    \left(2 + \frac{14}{P_{\mathrm{DP}}}\right) N_{\mathrm{loc}}, & z = 2 \\
    \frac{16}{P_{\mathrm{DP}}} N_{\mathrm{loc}}, & z = 3
    \end{cases}
    \ (\mathrm{GiB}), \qquad
    M_{\mathrm{act}}^{\mathrm{ckpt}} \approx \frac{B\, S\, d_{\mathrm{model}}\,(2 L_{\mathrm{lyr}} + 34)}{2^{30}}\ (\mathrm{GiB})
    \tag{10-24}
    $$

    对于冻结 BF16 主干（`2 B`/参数）并仅训练占比 $f_{\mathrm{lora}}$ 适配器的 LoRA，可训练部分携带 `2 B` 梯度加 `12 B` FP32 优化器状态（共 `14 B`），静态显存化简为 $M_{\mathrm{static}}^{\mathrm{LoRA}} = \frac{(2 + 14 f_{\mathrm{lora}}) N_{\mathrm{loc}}}{2^{30}}\ (\mathrm{GiB})$。

    代入 7B 与 $f_{\mathrm{lora}} = 0.015$ 得静态显存 $(2 + 14\times 0.015)\times 7\times 10^9 / 2^{30} = \mathbf{14.41\ \mathrm{GiB}}$，叠加 `3.06 GiB` 8K 激活重计算恰为 **`17.47 GiB`**。实验 `E10-17` 精确复算了 8192 长上下文下 7B 稠密模型与 30B-A3B 稀疏 MoE 的单卡显存账（严格区分十进制 GB 与二进制 GiB，符合 `N7` 规范）：

    | 模型与并行配置（`E10-17`，`S=8192` + 激活重计算） | 单卡静态加激活总显存（GiB） | 硬件门槛与关键工程要点 |
    |---|---:|---|
    | 7B 全参单卡 ZeRO-0（静态地板 `104.31 GiB` / `112.0 GB`） | `107.37 GiB` | 含 `3.06 GiB` 激活；超单张 80 GiB H100/A100 上限 |
    | 7B 全参 4 卡 ZeRO-2 | `38.92 GiB` | 稳妥适配 4×48/80 GiB 卡，**兼容全模态音频输出头（Talker）** |
    | 7B 全参 4 卡 ZeRO-3 | `29.14 GiB` | 省出约 9.8 GiB 权重显存，但须防范音频输出头跨卡参数聚合冲突 |
    | 7B BF16 LoRA 单卡（1.5% 可训练参数） | `17.47 GiB` | 单张 24 GiB 消费级显卡即可运行音频 SFT 与轻量化对齐 |
    | 30B-A3B MoE（48L, 88% 专家）8 卡 `EP=4` + `DP=2` ZeRO-2 | `87.53 GiB` | 简化模型按 $P_{\mathrm{DP}}=2$ 切分非专家状态；若跨全 8 卡切分可再省约 `17.6 GiB` |

3. **DeepSpeed ZeRO-2 vs ZeRO-3 音频输出头兼容边界与 Megatron EP**：在实际全模态训练框架（如 `ms-swift` 对 Qwen2.5-Omni 与 Qwen3-Omni 的官方配方审计）中，存在一项关键工程分水岭：启用 **DeepSpeed ZeRO-3** 全参数分片训练带解耦 Talker 音频输出头的模型时，条件分支跳过或动态分步调用 Talker 参数易触发跨卡通信死锁或梯度错配，因此在 ZeRO-3 与 Megatron-Core 仅训 Thinker 阶段须显式设置 `ENABLE_AUDIO_OUTPUT=0`；若需联合微调音频输出分支，生产中应优先选用 **DeepSpeed ZeRO-2**，或在 Megatron-Core 下启用专家并行 `EP`、分组矩阵乘与序列并行。
4. **跨模态差异化学习率与全局梯度范数裁剪**：为何不能给全网设同一个学习率？想象损失地形的曲率（Hessian 曲率 $H$）：随机初始化的音频投影器像一口**宽缓浅碗**（$H = 4$），必须迈大步才能快速下山；而历经十万亿 token 锤炼的预训练 LLM 已经深陷一道**陡峭窄峡谷**（$H = 180$），由梯度下降稳定上界 $\eta < 2 / H$ 可知，只要步长超过 `2/180 = 0.011`，一步就会直接跨到峡谷对岸越震越猛！在实验 `E10-18` 的三模块耦合测试（初始总损失 `47.6250`）中，全网统一高学习率 `0.08` 令 LLM 步长冲至 `3.24e+44` 彻底发散；改为组件差异化学习率（如 MiMo-Audio 投影器 `2e-4`、LLM `3e-5`）并配全局梯度范数裁剪（触发 7 次裁剪，LLM 最大步长稳控在 `0.0367`），40 步内总损失平滑收敛至 **`0.0003`**。

下表简明对照 2025～2026 年主流开源音频与全模态训练框架的分工定位；完整安装、YAML 配置与多卡启动脚本归口 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)，端到端 500 条双语清洗与 `ms-swift` LoRA 部署见 [HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)：

| 开源训练框架 | 核心定位与原生音频/全模态覆盖 | 主力训练与 RL 能力 | 典型选型边界 |
|---|---|---|---|
| **`ms-swift`** | 综合首选；原生支持 Qwen2-Audio、Qwen2.5/3-Omni、MiniCPM-o 等家族 | SFT、LoRA、DPO、GRPO/GSPO/DAPO/SAPO、Megatron EP | 全模态 SFT 与 RL 落地最快；ZeRO-3 须留意 `ENABLE_AUDIO_OUTPUT=0` |
| **`verl` / `verl-omni`** | 多机大规模分布式强化学习引擎（FSDP + vLLM/SGLang 混合采样） | 高吞吐 GRPO、GSPO、DAPO、多模态音视频 RL | 在线采样吞吐成为瓶颈时的多节点 RLVR 首选 |
| **`TRL` / `OpenRLHF`** | Hugging Face 轻量后训练库与 Ray+vLLM 多机 RLHF 编排引擎 | `Dr. GRPO`/`DAPO` 插件、Rubric 生成式 RM 音频 RLHF | 中小集群快速消融（TRL）与 30B+ 生成式 RM 联合 RLHF（OpenRLHF） |
| **`Lhotse` + `NVIDIA NeMo`** | 工业级海量语音数据层（Shar、`DynamicCutSampler`）与 SALM 训练 | 百万小时动态分桶、断点续训、Megatron 扩展 | 超大规模 ASR/SpeechLM 数据流水线基石 |
| **`Amphion` / `CosyVoice`** | 语音/音乐生成、神经编解码器与 `Emilia-Pipe` 清洗工具链 | 野生音频六阶段清洗、流匹配 TTS、DiffRO 后训练 | 建设 TTS 语料库与可微 token 奖励对齐首选 |
| **`SLAM-LLM` / `ESPnet` / `LLaMA-Factory`** | 学术模块化 SpeechLM 套件与低门槛 YAML 单卡微调 | 编码器+适配器快速消融、单卡 LoRA/QLoRA/DPO | 中小算力科研复现与单卡音色原型验证 |

---

<a name="sec-10-6"></a>

## 10.6 失效边界、工程选型矩阵与 18 道零 GPU 动手练习（`E10-01` ～ `E10-18`）

<a name="sec-10-6-1"></a>

### 10.6.1 本章核心机制的一句话可证伪失效边界总账

把多模态微调、偏好优化与音频强化学习推向大规模集群前，请按以下十条可证伪判据逐一排查：

1. **文本回放与遗忘**。按相同更新步数比较回放比例与参数隔离方式，分别报告数学、指令遵循和音频任务的变化。`E10-02` 的遗忘速率仅用于模拟。
2. **稀缺域重复暴露**。结合总预算和采样概率计算遍历轮数。若重复增加而留出集表现下降，检查训练与测试是否共享模板。
3. **无块对角掩码的序列打包串味**：将多条音频对话拼接进同一长上下文而未正确传递 `cu_seqlens` 块对角掩码与位置重置时，跨样本注意力泄漏会把前一段音频的音色或背景声混入当前样本输出。
4. **DNSMOS 高门槛**。图 54 在 3.9 时保留 6.95% 的时长，4.0 时保留 4.15%。多样性还需按声线与情感分别核查。
5. **DPO 长度风险**。负边距说明当前偏好排序有误。用同内容、不同语速的样本检验训练后的时长分布。
6. **GRPO 平局**。全平局时纯代理项梯度为零，总梯度还取决于 KL。
7. **代理奖励风险**。单看 WER 可能漏掉机械拖腔，还需真人盲听。
8. **稀疏 MoE 的比率尖峰与 GSPO 裁剪尺度**。检查路由变化是否引起单个 token 的比率突增。在上述长序列算例里，对比 $\varepsilon=0.2$ 和 $\varepsilon=4\times 10^{-4}$ 对应的整句比率，不能只看平均后的数值。
9. **低温与分布式训练**。低温时记录梯度方差和裁剪比例。在 ZeRO-3 下检查各卡是否都执行了相同的音频输出分支，防止通信顺序失配。
10. **纯 RLVR “答题机”陷阱与过噪流匹配 SDE**：在开放式多轮语音对话中只用封闭客观题 RLVR 施压会诱发“可验证奖励陷阱”，丧失韵律自然度与情感共鸣；在 Flow-GRPO 中将 SDE 扩散噪声调得过高则会破坏高频声学保真度。

<a name="sec-10-6-2"></a>

### 10.6.2 工程选型矩阵：微调、对齐、强化学习与分布式路线对照

| 业务场景与核心约束 | 推荐起点路线 | 关键配置与防失效要点 | 跨章与手册衔接 |
|---|---|---|---|
| **零文本掉分语音理解与 SFT（小中算力）** | 冻结 LLM + MoLoRA（Phi-4-Multimodal）或自蒸馏（DiVA / DeSTA2.5 / SALAD） | 文本通路严格绕过音频适配器；用 `IFEval-Audio`/`Speech-IFEval` 审计遗忘 | 第 9 章 §9.1；`HB-03`；`HB-07` 工作坊 2 |
| **原生全模态预训练与野生数据治理** | 五阶段课程 + 四层许可 CI 门禁 + 声学 MinHash + ~50% 纯文本回放 | 完整缩放律、清洗漏斗、音画同步与防合成塌缩规则统一归口第 9 章 | **第 9 章（全章）**；`HB-06 §1A` |
| **离线 TTS 与风格对话偏好对齐** | SimPO（长短差异大/省显存）、KTO/TKTO（非成对日志）或 `UltraVoice` 风格对齐 | 核对时长分布避免加速抢读；注意区分 SimPO 与同传强化学习 `SimEvolve`（初版名 `SimPOTrans`） | 第 6 章四维奖励接口 |
| **离散/连续流匹配 TTS 在线强化对齐** | 离散 token 选 **DiffRO**；连续流匹配选 **Flow-GRPO / DanceGRPO / DMOSpeech 2** | DiffRO 守 $T_g \in [0.5, 1.0]$；Flow-GRPO 控 SDE 噪声；抽检真实声码器防对抗 | 第 3 章 FSQ/RVQ；第 6 章 CFM；[附录 C §22.1](22_appendix-advanced-math.md#sec-22-1) |
| **稠密/MoE 声学推理与全双工交互 RL** | 稠密用 **GRPO / DAPO / Dr. GRPO**；MoE 用 **GSPO / SAPO / CISPO**；长思考配 **MGRD**；全双工配 **DuplexPO** | GSPO 裁剪 $\varepsilon \approx 4\times 10^{-4}$；DAPO 开动态过滤与 Clip-Higher；DuplexPO 锁 $W_i$ | 第 7 章倒置扩展；[第 11 章](11_full-duplex-dialogue.md) 全双工；[HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) |
| **开放式多轮自然语音对话后训练** | **三元混合后训练**：RLVR 守客观精度 + **Rubric 生成式 RM 音频 RLHF**（`Step-Audio-R1.5` / `StepAudio 2.5`） | 避开纯客观题“答题机”退化；以 `Audio MultiChallenge` 验收多轮对话连贯度 | [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) §2.6/§3.2；`TRL`/`OpenRLHF` |
| **掩码离散扩散音频模型偏好对齐** | **VRPO**（首创 `LLaDA 1.5`，音频落地 `DIFFA-2`） | 归口 [第 16 章 §16.3](16_continuous-and-diffusion-audio-lm.md#sec-16-3) 与 [附录 C §22.2](22_appendix-advanced-math.md#sec-22-2)，不套用自回归精确似然假设 | [第 16 章 §16.3](16_continuous-and-diffusion-audio-lm.md#sec-16-3)；[附录 C §22.2](22_appendix-advanced-math.md#sec-22-2) |

<a name="sec-10-6-3"></a>

### 10.6.3 本章 18 道零 GPU 动手练习（`E10-01` ～ `E10-18`）

在仓库根目录执行以下命令，可在普通笔记本 CPU 上约 **0.19 秒**内一次性确定性复现全部 18 道实验。底层纯 NumPy 算法核位于 [`data_curriculum_mixer.py`](../codes/chapters/ch10/core/data_curriculum_mixer.py) 与 [`grpo_dpo_diffro_toy.py`](../codes/chapters/ch10/core/grpo_dpo_diffro_toy.py)，入口脚本为 [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py)；可视化调参推荐同步打开 **[浏览器互动 Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html)**，听感对照见 [`ch10/audio/MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)：

```bash
.venv/bin/python -m codes.chapters.ch10.chapter10_experiments
```

全部 18 道练习按 **T1–T4 四阶难度路线图** 组织，与本章双轨阅读路径一一对应：

| 练习层级 | 题号范围 | 对应小节与模块 | 能力目标与先修定位 |
|---|---|---|---|
| **T1 热身入门** | `E10-01`～`E10-05` | §10.1、§10.2.1 | 掌握温度混合、文本回放动力学、五大反遗忘防线与 Emilia 清洗漏斗 |
| **T2 手推精算** | `E10-06`～`E10-10` | §10.2.2～§10.3 | 精算多流掩码、`varlen` 打包，手推 DPO 时长偏差、SimPO 归一化与 KTO 损失厌恶 |
| **T3 机理实验** | `E10-11`～`E10-14` | §10.4（联动 Lab 5） | 诊断 GRPO 零方差坍塌、WER reward hacking、GSPO 抗 MoE 路由抖动与 DiffRO 温度权衡 |
| **T4 前沿与系统** | `E10-15`～`E10-18` | §10.5 `[★★ 进阶选读]` | 精通 DuplexPO 关键窗手术、MGRD 声学锚定、MoE ZeRO-2/3 显存总账与差异化学习率 |

> **学习建议**：先不展开答案，动手估算核心数字或改动参数预测结果，再依次展开 `💡 提示`、`🔑 关键一步` 与 `✅ 最终答案`，最后运行 `chapter10_experiments.py` 与 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 交叉核验。

<a id="e10-01"></a>

#### E10-01：`[T1 热身]` 温度缩放多域混合与稀缺方言过采样极限

按式 `(10-2)` 与 `(10-3)` 的温度缩放配比公式 $p_d \propto N_d^{1/T_{\mathrm{mix}}}$，完成两项核算：

1. 针对二域手算例 $N = [100, 1]$，计算 $T_{\mathrm{mix}} = 2$ 时稀缺域的采样占比与相对过采样倍数；
2. 针对四域预训练语料，各域规模依次为文本 $2600\ \mathrm{B}$、语音 $1800\ \mathrm{B}$、通用音频 $400\ \mathrm{B}$、稀缺方言 $50\ \mathrm{B}$ token；核算 $T_{\mathrm{mix}} \in \{1, 2, 5\}$ 下方言占比与过采样倍数，并校验 $T_{\mathrm{mix}} = 1000$ 距均匀分布的 $L_1$ 误差。

**动手改参数预测**：在 `temperature_scaled_mix()` 中把 $T_{\mathrm{mix}}$ 调至 `0.5`，预测稀缺方言采样占比是增大还是被进一步压低。

<details>
<summary>💡 提示</summary>

1. **取对数防溢出**：计算 $2600^{1/T_{\mathrm{mix}}}$ 时推荐先减去 $\ln N_{\max}$ 再做 Softmax，数值完全等价且不会浮点上溢。
2. **倍率定义**：过采样倍数 $\kappa_d$ 是温度后占比 $p_d(T_{\mathrm{mix}})$ 除以自然占比 $p_d(1)$，而非除以均匀占比 $1/D$。

</details>

<details>
<summary>🔑 关键一步</summary>

对二域手算例，取平方根得未归一化权重 $[100^{1/2}, 1^{1/2}] = [10, 1]$，故稀缺域占比为 $1 / 11 = 0.090909$。因自然占比为 $1 / 101$，相对过采样倍数为 $(1/11)/(1/101) = 101 / 11 = 9.181818\times$。

</details>

<details>
<summary>✅ 最终答案</summary>

对四域语料（总计 $4850\ \mathrm{B}$ token），稀缺方言随温度变化的配比结果如下：

| 混合温度 $T_{\mathrm{mix}}$ | 稀缺方言采样占比 $p_4$ | 相对自然占比过采样倍数 $\kappa_4$ |
|---:|---:|---:|
| $1.0$（自然比例） | $1.031\%$ | $1.0000\times$ |
| $2.0$ | $5.869\%$ | $5.6926\times$ |
| $5.0$ | $14.777\%$ | $14.3336\times$ |

当 $T_{\mathrm{mix}} = 1000$ 时，四域权重趋于全等，分布与均匀分布 $[0.25, 0.25, 0.25, 0.25]$ 的 $L_1$ 误差缩至 $0.001364$。

</details>

<a id="e10-02"></a>

#### E10-02：`[T1 热身]` “语音税”文本回放动力学与帕累托膝点

利用式 `(10-4)`～`(10-5)` 的持续预训练闭式动力学模型，取基础文本准确率 $0.78$、遗忘下限 $0.30$、音频上限 $0.86$，速率参数 $\gamma_f = 0.0024$、$\gamma_r = 0.0060$、$\gamma_a = 0.0048$，总步数 $S = 1000$。计算纯文本回放比 $\rho \in \{0, 0.50, 1.0\}$ 下的文本准确率、语音税掉分与音频准确率，并在细网格上定位调和均值最优回放比 $\rho^*$。

**动手改参数预测**：若把总训练步数 $S$ 延长至 `5000`，在 `voice_tax_replay_retention()` 中观察 $\rho = 0$ 的文本准确率是否会更逼近遗忘底线 `0.30`。

<details>
<summary>💡 提示</summary>

1. **归一化下限 $r_{\min}$**：先换算 $r_{\min} = 0.30 / 0.78 \approx 0.3846$，算完保留率 $r_{\mathrm{txt}}(S)$ 后再乘回 $\mathrm{Acc}_{\mathrm{base}} = 0.78$。
2. **调和均值惩罚偏科**：调和均值 $2 a b / (a + b)$ 在任一模态归零时（如 $\rho = 1$ 时音频为 `0`）会精确塌陷至 `0`。

</details>

<details>
<summary>🔑 关键一步</summary>

由式 `(10-4)` 的指数松弛解，遗忘与恢复速率之和为 $\lambda_{\mathrm{tot}} = \gamma_f(1 - \rho) + \gamma_r \rho$，代入 $S = 1000$ 与式 `(10-5)` 得三个代表点：

| 文本回放比 $\rho$ | 文本准确率 | 语音税掉分 | 音频准确率 | 联合特征 |
|---:|---:|---:|---:|---|
| $0.00$（纯音频） | $0.3435$ | $0.4365$ | $0.8529$ | 严重灾难性遗忘 |
| $0.50$（半数回放） | $0.6449$ | $0.1351$ | $0.7820$ | 兼顾听觉与推理 |
| $1.00$（纯文本） | $0.7800$ | $0.0000$ | $0.0000$ | 零遗忘但失聪 |

</details>

<details>
<summary>✅ 最终答案</summary>

在步长 $0.01$ 的精细网格上最大化双模态调和均值，最优膝点恰好落在 $\rho^* = 0.55$，此时联合调和得分达到峰值 $0.7086$。

</details>

<a id="e10-03"></a>

#### E10-03：`[T1 热身]` 五大反遗忘防线的同场定量对照

五种方法共用 160 个 8 维、4 分类的模拟样本，训练和评估使用同一批样本。比较样本内表现。基础学习率 0.15，训练 80 步。朴素全参和 50% 文本回放沿用该速率。秩 2 的 MoLoRA 乘 1.4。SALMONN 模拟先把增量折减至 0.35 倍生成目标，再用 3.5 倍速率追加 12 步。式 (10-1) 的 KL 蒸馏分支乘 $0.85\times0.45$。各分支的训练预算有差别，不能仅凭排名比较泛化能力。

**动手改参数预测**：在 `molora_activation_distill_compare()` 中将 MoLoRA 秩从 `2` 提高到 `4`，预测音频准确率能否接近自生成蒸馏、文本 KL 漂移是否仍恒为 `0.0`。

<details>
<summary>💡 提示</summary>

1. **区分物理隔离与动态平衡**：只有完全冻结文本主干权重（MoLoRA 与冻结主干 KL 蒸馏）才能在代数上保住 `0.0` 文本 KL 漂移。
2. **SALMONN 为何只训 12 步**：激活微调仅解除过拟合遮蔽，步数过多会重新过拟合。

</details>

<details>
<summary>🔑 关键一步</summary>

五种机制在固定随机种子下的完整同场表现如下表所示：

| 反遗忘防线 | 文本准确率 ($\uparrow$) | 音频准确率 ($\uparrow$) | 关键漂移指标 |
|---|---:|---:|---|
| **朴素全参微调** | $0.6750$ | $0.7937$ | 文本权重遭覆盖，大幅掉分 |

</details>

<details>
<summary>✅ 最终答案</summary>

| 反遗忘防线 | 文本准确率 ($\uparrow$) | 音频准确率 ($\uparrow$) | 关键漂移指标 |
|---|---:|---:|---|
| **50% 文本回放** | $0.8438$ | $0.6813$ | 文本明显回暖，音频受梯度稀释 |
| **SALMONN 激活微调** | $0.7688$ | $0.7438$ | 12 步轻量激活即部分拉回文本 |
| **MoLoRA 冻结主干** | $1.0000$ | $0.7375$ | 文本通路 KL 漂移精确为 $0.0$ |
| **自生成 KL 蒸馏** | $1.0000$ | $0.8438$ | 跨模态 KL 压至 $0.0774$，双优 |

</details>

<a id="e10-04"></a>

#### E10-04：`[T1 热身]` Emilia-Pipe 六阶段野生音频清洗漏斗审计

在 4,000 条模拟质量记录（模拟总时长 $15.22\ \mathrm{h}$，混杂干净语音、配乐、重叠、低噪与幻觉）上模拟 Emilia-Pipe 六阶段筛选：格式标准化、源分离、说话人日志（纯度 $\ge 0.80$）、细粒度切分（$3$～$30\ \mathrm{s}$）、ASR 过滤（$\mathrm{WER} \le 25\%$）与声学闸门（DNSMOS $\ge 3.0$、SNR $\ge 10\ \mathrm{dB}$）。请按式 `(10-6)` 核对留存率、纯度、污染率与质量指标。

**动手改参数预测**：在 `emilia_quality_funnel_sim()` 中跳过 `S2` 源分离直接跑后续关卡，预测最终时长留存率会掉多少个百分点。

<details>
<summary>💡 提示</summary>

1. **留存率按时长而非条数**：式 `(10-6)` 中 $\eta_k$ 用留存总时长除以原始总时长，防止极短静音碎片扭曲规模估算。
2. **纯度与污染率互补**：$\mathrm{Prec}_k + \mathrm{Contam}_k \equiv 1$。

</details>

<details>
<summary>🔑 关键一步</summary>

经过六级级联过滤与配乐人声分离挽救后，数据集呈现显著的“舍量提纯”跃迁：

- **规模与留存**：总时长由 $15.22\ \mathrm{h}$ 精炼至 $5.52\ \mathrm{h}$，时长留存率为 $36.24\%$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **纯度与污染**：干净样本纯度从原始的 $50.80\%$ 跃升至 $98.57\%$，残余噪声污染率从 $49.20\%$ 压低至 $1.43\%$。
- **声学与文本质量**：平均 DNSMOS 从 $2.932$ 提升至 $3.598$，最终留存语料的平均词错率（WER）降至 $9.54\%$。

</details>

<a id="e10-05"></a>

#### E10-05：`[T1 热身]` DNSMOS 质量门槛的产出率-纯度帕累托扫描

在 `E10-04` 的同一批 4,000 条模拟质量记录上，保持其余五道关卡不变，将第 6 阶段 DNSMOS 门槛依次扫描为 $2.0$、$2.5$、$3.0$、$3.5$ 与 $4.0$。对比五档门槛下的时长留存率、干净纯度与留存均 DNSMOS，解释本例为何选用 $3.0$ 作为拐点。

**动手改参数预测**。用 `emilia_threshold_sweep()` 比较门槛 `3.0` 与 `3.5`。每提高 1 个百分点的纯度，平均损失多少小时语音？在哪些应用场景下值得上调至 `3.5`？

<details>
<summary>💡 提示</summary>

1. **观察边际收益断崖**：从 `2.5` 到 `3.0` 纯度暴涨近 5 个百分点、时长仅少 3.5 个百分点；从 `3.0` 到 `3.5` 纯度只涨 1.43 个百分点，时长却腰斩近四成。
2. **衔接第 9 章**。对照图 54 与 `E09-02` 中逐条列出的 10 个片段。

</details>

<details>
<summary>🔑 关键一步</summary>

五档 DNSMOS 阈值的帕累托前沿数值如下：

| DNSMOS 阈值 | 时长留存率 | 干净纯度 | 留存平均 DNSMOS |
|---:|---:|---:|---:|
| $2.0$ | $40.11\%$ | $93.03\%$ | $3.520$ |
| $2.5$ | $39.76\%$ | $93.89\%$ | $3.531$ |
| $3.0$ | **$36.24\%$** | **$98.57\%$** | **$3.598$** |
| $3.5$ | $21.65\%$ | $100.00\%$ | $3.806$ |
| $4.0$ | $4.15\%$ | $100.00\%$ | $4.155$ |

</details>

<details>
<summary>✅ 最终答案</summary>

门槛从 $2.5$ 提到 $3.0$ 仅牺牲 $3.52$ 个百分点时长，就把干净纯度从 $93.89\%$ 拉高至 $98.57\%$；但若继续苛求至 $3.5$ 或 $4.0$，纯度只多涨 $1.43$ 个百分点，有效语料却暴跌四成乃至近九成。

</details>

<a id="e10-06"></a>

#### E10-06：`[T2 手推]` 多流掩码交叉熵（Moshi 降权与 MiMo 阶段切换）

考虑 8 码本多流模型（步长 $T = 20$，文本词表 $32$，音频词表 $64$），其中 $50\%$ 的文本时间步为静音填充 token 并按 $0.5$ 降权；音频 8 层中第 1 层为语义码本（权重 $\alpha_{\mathrm{sem}} = 10.0$），其余 7 层为声学残差码本（权重 $\alpha_{\mathrm{aco}} = 1.0$）。按式 `(10-7)` 对比阶段 1（关闭音频损失）与阶段 2（开启音频损失），并比较加权与等权（$\alpha_{\mathrm{sem}} = 1.0$）下的音频损失及语义权重占比。

**动手改参数预测**：在 `multistream_ce_loss_masked()` 中把 $\alpha_{\mathrm{sem}}$ 提高到 `100.0`（类似 Moshi 早期配方），手算第 1 层语义码本所占音频梯度份额会飙升到多少。

<details>
<summary>💡 提示</summary>

1. **分母核对**：单步音频总权重为 $\alpha_{\mathrm{sem}} + (Q - 1)\alpha_{\mathrm{aco}} = 10 + 7 \times 1 = 17$，语义占比就是 $10 / 17$。
2. **联合分母 vs 分支均值**：阶段 2 总损失按联合分母 $Z_w$ 汇总，而音频分支单独诊断值按 $17 T$ 归一化。

</details>

<details>
<summary>🔑 关键一步</summary>

固定随机种子下的多流交叉熵核算如下：

- **阶段 1（仅理解 warmup）**：文本加权交叉熵损失为 $3.7085$，音频分支权重置零，音频损失精确为 $0.0$，避免声学梯度扰动早期对齐。
- **阶段 2（开启双流发声）**：原始语义码本损失为 $3.03742$，其余 7 层声学码本平均损失为 $4.71779$。语义层所占音频梯度权重比例为

$$
w_{\mathrm{sem}} = \frac{\alpha_{\mathrm{sem}}}{\alpha_{\mathrm{sem}} + 7\alpha_{\mathrm{aco}}} = \frac{10}{10 + 7} = 58.82\%.
$$

</details>

<details>
<summary>✅ 最终答案</summary>

因语义码本更易预测且独享 $58.82\%$ 权重，加权音频损失降至 $3.72934$，按式 `(10-7)` 联合分母 $Z_w$ 汇总文本与音频后的阶段 2 总损失为 **$3.72846$**；若退回 $1:1$ 等权，其余 7 层高熵声学残差将主导梯度，平均音频损失抬高至 $4.50774$。

</details>

<a id="e10-07"></a>

#### E10-07：`[T2 手推]` Lhotse 动态分桶与 FlashAttention `varlen` 序列打包

在 512 条重尾对数正态分布音频（时长 $1$～$45\ \mathrm{s}$，token 速率 $12.5\ \mathrm{Hz}$）上，按式 `(10-8)` 对比三种批处理策略：固定 batch size $16$ 补齐、Lhotse 8 桶动态分桶（单批上限 $120\ \mathrm{s}$）以及 FlashAttention `varlen` 变长打包（容器上限 $2048$ token，配合块对角 `cu_seqlens` 掩码）。核算三者的填充浪费率、自注意力 FLOP 加速比与跨样本注意力泄漏量。

**动手改参数预测**：在 `lhotse_dynamic_bucket_and_varlen()` 中将分桶数从 `8` 减为 `2`，预测动态分桶的填充浪费率会上升到什么量级。

<details>
<summary>💡 提示</summary>

1. **二次方放大**：别用“1 除以有效利用率”去估算注意力加速比——自注意力计算量按 $L_{\max}^2$ 平方膨胀，因此 68% 的补零浪费能引发逾 6 倍的注意力算力浪费。
2. **串味红线**：无填充打包必须配 `cu_seqlens` 块对角掩码（详见第 9 章图 148）。

</details>

<details>
<summary>🔑 关键一步</summary>

语音语料时长跨越数十倍，固定随机凑批会让短音频被迫向同批最长音频补零，不仅浪费吞吐，还会触发 $O(L_{\max}^2)$ 的二次方注意力灾难：

| 批处理与打包策略 | 填充浪费率 ($\downarrow$) | 有效 token 利用率 ($\uparrow$) | 注意力 FLOP 加速比 | 跨样本泄漏 |
|---|---:|---:|---:|---:|
| **朴素固定批（$B = 16$）** | $68.49\%$ | $31.51\%$ | $1.00\times$ | $0.0$ |
| **Lhotse 动态分桶（8 桶）** | $20.21\%$ | $79.79\%$ | $3.87\times$ | $0.0$ |
| **FlashAttention `varlen` 打包** | **$0.90\%$** | **$99.10\%$** | **$6.53\times$** | **$0.0$** |

</details>

<details>
<summary>✅ 最终答案</summary>

块对角因果掩码将拼接在同一 $2048$ token 容器内的不同音频严格隔离，跨样本注意力权重之和精确为 $0.0$。

</details>

<a id="e10-08"></a>

#### E10-08：`[T2 手推]` DPO 手算算例、解析梯度检验与音频时长偏差陷阱

考虑式 `(10-9)`～`(10-10)` 的 DPO 目标，取 $\beta_{\mathrm{DPO}} = 0.2$，偏好对对数似然为 $\ln\pi_\theta(y_w) = -10.0$、$\ln\pi_\theta(y_l) = -14.0$，参考模型为 $\ln\pi_{\mathrm{ref}}(y_w) = -12.0$、$\ln\pi_{\mathrm{ref}}(y_l) = -13.0$。手算偏好边距、损失与关于 $\ln\pi_\theta(y_w)$ 的梯度，并验证 $\pi_\theta = \pi_{\mathrm{ref}}$ 的精确损失。

再考察 $2:1$ 时长音频对：优质长句 $160$ token、均对数似然 $-1.10$，急促短句 $80$ token、均对数似然 $-1.35$；参考策略在长短句上存在长度失配，均对数似然分别为 $-1.02$ 与 $-1.42$，取 $\beta_{\mathrm{DPO}} = 0.1$。请核算未归一化总对数似然差与失配参考下的 DPO 边距。

**动手改参数预测**：在 `dpo_loss_and_grad()` 中将 $\beta_{\mathrm{DPO}}$ 从 `0.2` 放大到 `2.0`，观察边距 $\Delta_{\mathrm{DPO}}$ 变大 10 倍后梯度权重 $\sigma(-\Delta_{\mathrm{DPO}})$ 是否迅速饱和趋零。

<details>
<summary>💡 提示</summary>

1. **注意负号配对**：隐式奖励差是 $(\ln\pi_\theta(y_w) - \ln\pi_{\mathrm{ref}}(y_w)) - (\ln\pi_\theta(y_l) - \ln\pi_{\mathrm{ref}}(y_l))$，千万别把 $y_l$ 的两个负数减反。
2. **长度因子放大失配**：整句对数似然等于 `长度 × 均对数似然`，所以长句 `160` 会把每 token `-0.08` 的小偏差放大成 `-12.8`。

</details>

<details>
<summary>🔑 关键一步</summary>

代入式 `(10-9)` 计算隐式奖励差（偏好边距）：

$$
\Delta_{\mathrm{DPO}} = 0.2 \times \bigl[(-10.0 - (-12.0)) - (-14.0 - (-13.0))\bigr] = 0.2 \times (2.0 + 1.0) = 0.600000.
$$

</details>

<details>
<summary>✅ 最终答案</summary>

由此得 DPO 损失 $\mathcal{L}_{\mathrm{DPO}} = \ln(1 + e^{-0.6}) = 0.437488$；由式 `(10-10)` 得解析梯度 $-0.2\,\sigma(-0.6) = -0.070869$，与中心有限差分误差仅 $7.18 \times 10^{-11}$。当 $\pi_\theta = \pi_{\mathrm{ref}}$ 时，$\Delta_{\mathrm{DPO}} = 0$，损失精确等于 $\ln 2 = 0.693147$（误差 $0.0$）。

对 160 与 80 token 两句，当前对数概率为 $-176,-108$，参考为 $160(-1.02)=-163.2$ 与 $80(-1.42)=-113.6$。固定参考，$\Delta=0.1(-12.8-5.6)=-1.84$。由 $L=\ln(1+e^{-\Delta})$，两偏导分别为 $-0.1\sigma(1.84)=-0.086295$ 和 $+0.086295$。梯度下降鼓励长胜句，互换标签后鼓励方向对调。

</details>

<a id="e10-09"></a>

#### E10-09：`[T2 手推]` SimPO 长度归一化奖励与精确缩放不变性

针对 `E10-08` 中发生倒挂的长短音频对，胜出句长 $|y_w| = 160$、总对数似然 $-176.0$，落败句长 $|y_l| = 80$、总对数似然 $-108.0$。改用无参考模型的 SimPO 目标（式 `(10-11)`，$\beta_{\mathrm{SimPO}} = 2.0, \gamma = 0.3$），计算长度归一化奖励、边距与损失，并验证长度与对数似然同步倍增后损失是否严格不变。

**动手改参数预测**：在 `simpo_loss_and_grad()` 中将目标边距 $\gamma$ 从 `0.3` 提高到 `0.8`，预测 $\Delta_{\mathrm{SimPO}}$ 是否会变负并加大梯度推力。

<details>
<summary>💡 提示</summary>

1. **先除长度再乘 $\beta_{\mathrm{SimPO}}$**：注意式 `(10-11)` 是对每条回复除以**各自**长度 $|y_w|$ 和 $|y_l|$，然后统一减去目标边距 $\gamma$。
2. **术语防混**：本算法是无参考偏好优化 `SimPO`，区别于同声传译强化学习 `SimEvolve`（初版名 `SimPOTrans`）。

</details>

<details>
<summary>🔑 关键一步</summary>

按式 `(10-11)` 先以各自序列长度对总对数似然做平均，再乘以尺度因子 $\beta_{\mathrm{SimPO}} = 2.0$：

$$
\hat{r}_w = 2.0 \times \frac{-176.0}{160} = -2.20, \qquad
\hat{r}_l = 2.0 \times \frac{-108.0}{80} = -2.70.
$$

</details>

<details>
<summary>✅ 最终答案</summary>

扣除目标间隔 $\gamma = 0.3$ 后，SimPO 边距成功扶正为 $\Delta_{\mathrm{SimPO}} = -2.20 - (-2.70) - 0.30 = +0.200000$，对应损失 $\ln(1 + e^{-0.2}) = 0.598139$。

若音频时长与总对数似然同步扩大两倍（$-352.0 / 320 = -1.10$ 与 $-216.0 / 160 = -1.35$），逐 token 均值保持恒等，损失变化误差精确为 $0.0$。

</details>

<a id="e10-10"></a>

#### E10-10：`[T2 手推]` KTO 非成对偏好优化与前景理论损失厌恶梯度

线上语音反馈往往只有孤立的“点赞/点踩”而非成对样本。现有 6 条非成对语音（前 2 条正例、后 4 条负例），策略对数似然为 $[-8.0, -9.5, -11.0, -10.5, -13.0, -12.0]$，参考对数似然为 $[-9.0, -9.5, -10.5, -11.5, -12.0, -11.5]$。按式 `(10-12)` 取 $\beta_{\mathrm{KTO}} = 0.2$、$\lambda_D = 1.0$、$\lambda_U = 1.33$、基线 $z_0 = 0.25$，计算总损失、正负例均损，并校验解析梯度精度。

**动手改参数预测**：在 `kto_loss_and_grad()` 中将 $\lambda_U$ 从 `1.33` 改为对称的 `1.0`，预测负例均损与总平均损失会如何下降。

<details>
<summary>💡 提示</summary>

1. **正负例符号相反**：正例在 Sigmoid 内填 $\beta_{\mathrm{KTO}}(r_i - z_0)$，负例填 $\beta_{\mathrm{KTO}}(z_0 - r_i)$，切忌两者写反。
2. **基线 $z_0$ 停止梯度**：对 $\ln \pi_\theta$ 求解析导数时，把 $z_0$ 当作常数处理。

</details>

<details>
<summary>🔑 关键一步</summary>

逐样本计算对数似然比 $r_i = \ln\pi_\theta - \ln\pi_{\mathrm{ref}} = [+1.0, 0.0, -0.5, +1.0, -1.0, -0.5]$，代入非对称前景理论价值函数 $\lambda_i\bigl(1 - \sigma(\beta_{\mathrm{KTO}} s_i(r_i - z_0))\bigr)$：

- **正例组（$s = +1, \lambda_D = 1.0$）**：2 条正例平均损失为 $0.487534$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **负例组（$s = -1, \lambda_U = 1.33$）**：因损失厌恶权重 $\lambda_U > \lambda_D$，4 条负例平均损失抬升至 $0.631881$。
- **全批汇总与梯度核验**：6 条样本总平均 KTO 损失为 $0.583765$；固定 $z_0$ 停止梯度后，解析梯度与中心有限差分的最大误差仅 $3.70 \times 10^{-11}$。

</details>

<a id="e10-11"></a>

#### E10-11：`[T3 实验]` GRPO 组相对优势、Schulman KL 与零方差平局坍塌

考虑 4 条长度均为 3 token 的 GRPO 采样组，验证奖励 $\mathbf{r} = [1, 1, 0, 0]$，旧策略全为 $-2.0$，参考策略全为 $-2.05$，新策略偏移分别为 $[0.10, 0.05, 0]$、$[0.25, 0, 0]$、$[-0.10, 0, 0]$ 与 $[-0.30, 0, 0]$，取 $\varepsilon = 0.2$、$\beta_{\mathrm{KL}} = 0.04$。

请按式 `(10-14)` 核算组优势、目标函数、非负 Schulman KL 与裁剪占比，检验全平局 $[1, 1, 1, 1]$ 下的梯度，并用式 `(10-15)` 计算 $G = 8$ 在通过率 $p \in \{0.05, 0.50, 0.95\}$ 下的坍塌概率。

**动手改参数预测**：在 `grpo_zero_variance_collapse_sim()` 或 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 中将 $G$ 从 `8` 翻倍至 `16`，预测 $p = 0.95$ 时的零方差坍塌率会从 `66.34%` 降到多少。

<details>
<summary>💡 提示</summary>

1. **只数真正被截断的方向**：正优势（$\hat{A}_j > 0$）只在 $\rho > 1+\varepsilon$ 时触发上裁剪；负优势（$\hat{A}_j < 0$）只在 $\rho < 1-\varepsilon$ 时触发下裁剪。
2. **Schulman $k_3$ 比值方向**：注意式 `(10-14)` 中 $r = \pi_{\mathrm{ref}} / \pi_\theta = \exp(\ln\pi_{\mathrm{ref}} - \ln\pi_\theta)$，不是 $\pi_\theta / \pi_{\mathrm{ref}}$。

</details>

<details>
<summary>🔑 关键一步</summary>

奖励均值 $\mu_r = 0.5$、标准差 $\sigma_r = 0.5$，标准化得组相对优势 $\hat{\mathbf{A}} = [+1.0, +1.0, -1.0, -1.0]$。12 个 token 中，第 2 条首 token 比率 $e^{0.25} = 1.284 > 1.2$（正优势触发上裁剪），第 4 条首 token 比率 $e^{-0.30} = 0.741 < 0.8$（负优势触发下裁剪），裁剪占比精确为 $2 / 12 = 16.67\%$。

</details>

<details>
<summary>✅ 最终答案</summary>

式 (10-14) 给出 $J=0.053966$，样本平均 $k_3=0.008356$。换成全 1 奖励并固定原概率，纯代理项梯度范数为零。保留 KL 时，偏移 $d$ 处的负目标对当前对数概率的导数为 $(0.04/12)[1-\exp(-0.05-d)]$，12 项的二范数为 0.0014741571。这是逐 token 偏导，模型参数梯度还要乘相应雅可比。

对于 $G = 8$ 的伯努利任务，由式 `(10-15)` $P_{\mathrm{collapse}} = p^8 + (1 - p)^8$：当 $p = 0.05$ 或 $0.95$ 时坍塌率高达 $66.34\%$，而中等难度 $p = 0.50$ 时仅 $0.78\%$（2,000 次蒙特卡洛最大误差 $0.0256$）。

</details>

<a id="e10-12"></a>

#### E10-12：`[T3 实验]` 音频 RL 中的 WER 单指标 reward hacking 与韵律护栏

两组都从 $\boldsymbol{\theta}^{(0)}=(u_c,u_d)=(0.10,0)$ 出发，二次惩罚项的锚点始终固定为 $\boldsymbol{\theta}_0=(0.10,0)$。按式 `(10-16)` 算得初始 $\mathrm{WER}\approx17.73\%$。以学习率 $0.45$ 做 90 步梯度上升，每步同时更新清晰度与拖腔量。

WER 代理与弱 KL 组取 $w_{\mathrm{wer}}=1.0,w_{\mathrm{pro}}=0,\beta_{\mathrm{KL}}=0.001$，复合护栏组取 $w_{\mathrm{wer}}=1.0,w_{\mathrm{pro}}=0.8,\beta_{\mathrm{KL}}=0.025$。比较 WER、拖腔量与模拟自然度分的变化。

**动手改参数预测**：在 `audio_reward_hacking_sim()` 中仅保留 $w_{\mathrm{pro}} = 0$ 但把 $\beta_{\mathrm{KL}}$ 调大到 `0.15`，预测能否单独靠强 KL 锚定保住模拟自然度分，还是同时压住了 WER 改进。

<details>
<summary>💡 提示</summary>

1. 比较第 9 步前后 WER 与模拟分的变化方向。
2. 固定韵律权重，只改变 KL 系数，才能分离该系数的影响。

</details>

<details>
<summary>🔑 关键一步</summary>

由于识别器代理奖励对放慢语速和夸张停顿存在微弱偏好，单指标优化一旦榨干清晰度红利，便会沿着机械拖腔方向肆意漂移：

| 优化配置 | 最终 WER ($\downarrow$) | 最终拖腔强度 | 峰值模拟分 | 最终模拟分 ($\uparrow$) | 模拟分较峰值回撤 |
|---|---:|---:|---:|---:|---:|
| **WER 代理与弱 KL** | $2.87\%$ | $1.848$ | $4.1488$ | $3.2672$ | $-0.8816$ |
| **复合韵律 + KL 护栏** | $4.36\%$ | $0.178$ | — | **$4.4080$** | 稳步抬升 |

</details>

<details>
<summary>✅ 最终答案</summary>

90 次更新后，两组模拟分为 3.2672 和 4.4080。两组同时改变了韵律权重与 KL 系数，只能比较组合干预。

</details>

<a id="e10-13"></a>

#### E10-13：`[T3 实验]` GSPO 序列级重要性比率对抗 MoE 专家路由抖动

在稀疏 MoE 语音模型中，微小权重更新即可引起个别 token 的路由翻转。先对 2 条 4 token 手算例比较式 `(10-17)`～`(10-18)` 的 token 级与序列级比率：对数概率偏移为 $[+1.20, -1.20, 0.0002, 0.0002]$ 与 $[-0.90, +0.90, -0.0002, -0.0002]$。

再在 40 批蒙特卡洛上对比两者方差与误裁剪率：每批 $G = 8, L = 128$、10% token 路由翻转，GRPO 裁剪 $\varepsilon = 0.2$、GSPO 裁剪 $\varepsilon = 4 \times 10^{-4}$。

**动手改参数预测**：在 `simulate_moe_routing_jitter_compare()` 或 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 中将序列长 $L$ 从 `128` 增至四倍，即 `512`，按中心极限定理预测 GSPO 序列比率标准差将额外再压低多少倍（提示：$\sqrt{4} = 2\times$）。 Python 取 `seq_len=512`、种子 2026，标准差由 0.029723 降至 0.014817。独立抖动下近似减半。

<details>
<summary>💡 提示</summary>

1. **先平均再取指数**：GSPO 的几何均值 $s_j = \exp(\frac{1}{|y_j|}\sum \Delta \ln \pi_t)$，先在 log 空间求算术平均（正负跳变抵消），最后才求 `exp`。
2. **按长度核对裁剪宽度**。将序列裁剪端点取 $L$ 次幂，再比较整句比率。§10.4.2 的 $L=500$ 示例使用 $10^{-4}$ 量级，换长度后应重新核算。

</details>

<details>
<summary>🔑 关键一步</summary>

手算例中，第 1 token 专家翻转令 token 级比率飙升至 $e^{1.20} = 3.3201$，远超裁剪上限；而 GSPO 取整句几何平均，正负翻转尖峰在序列对数和内彼此抵消，序列比率稳居 $e^{(1.20 - 1.20 + 0.0004)/4} = 1.0001$。

</details>

<details>
<summary>✅ 最终答案</summary>

在 128 token 稀疏 MoE 独立路由翻跳蒙特卡洛仿真中，序列几何平均遵循中心极限定理的 $1/\sqrt{L}$ 标度律（参见附录 C §22.1.5 式 `(22-12)`）：

- **GRPO（token 级比率）**：比率标准差达 $0.9761$，极端 token 尖峰冲至 $63.69$，平均 $4.31\%$ 的 token 触发裁剪，句内权重极度失衡。
- **GSPO**。本次模拟的序列比率标准差为 0.029723，约为逐 token 标准差的 $1/32.8$，最大值为 1.120405。取 $\varepsilon_{\mathrm{GSPO}}=4\times10^{-4}$ 时，55.94% 的序列触发裁剪。裁剪发生在代理目标中，原始比率仍可超出这一范围。

</details>

<a id="e10-14"></a>

#### E10-14：`[T3 实验]` DiffRO 直通 Gumbel-Softmax 解析梯度与温度权衡

在词表大小 $V = 6$、冻结多任务奖励嵌入维数 $D = 4$ 的 DiffRO 算例（式 `(10-19)`～`(10-20)`，$\beta_{\mathrm{KL}} = 0.1$）上，先检验 $T_g = 0.8$ 时软分支解析雅可比梯度与有限差分的精度；再固定 350 次蒙特卡洛抽样，对比 REINFORCE（基准方差 $0.51733$）与 $T_g \in \{0.1, 0.3, 0.5, 1.0, 2.0, 4.0\}$ 六档温度下软分支与直通（ST）估计器各自的方差压缩比、直通偏差与梯度余弦。

**动手改参数预测**：在 `diffro_temperature_bias_variance()` 或 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 中将 $T_g$ 降到 `0.05`，预测 ST 梯度方差相对 REINFORCE 会恶化到多少倍。 沿用本题输入，单独传入 `temps=(0.05,)`，种子 2026，350 次抽样。Python 得 21.37021 / 0.51733，约 41.31 倍。浏览器用自身抽样比较趋势。

<details>
<summary>💡 提示</summary>

1. **严防把 Soft 当成 ST**：直通估计器（ST）前向是硬独热采样、反向借软雅可比，其噪声比纯软松弛更高（$T_g = 1.0$ 时 ST 为 `1.31×`，纯软为 `5.11×`）。
2. **低温时先看分差**。若近乎平局的概率与 $T_g$ 成正比，梯度平方中的 $1/T_g^2$ 还要乘以这个概率。见 §10.4.3 的二元例。对六项词表请直接估计方差。

</details>

<details>
<summary>🔑 关键一步</summary>

在 $T_g = 0.8$ 下，软分支解析雅可比梯度与中心有限差分的最大绝对误差为 $1.03 \times 10^{-10}$，证实反传链路严格正确。六档完整扫描表见正文 §10.4.3（对应图 57），三大关键温区锚点为：$T_g = 0.1$ 过冷爆发（软 `5.70` / ST `12.08`，相对 REINFORCE 跌至 `0.04×`）；$T_g = 0.3$ 有限样本偏差最低谷（`0.10326`，余弦 `0.9821`）；$T_g = 1.0$ 甜蜜点处软分支 `0.10128` 降噪 `5.11×`，ST `0.39613` 降噪 `1.31×`，偏差 `0.24030`、余弦 `0.9707`。

</details>

<details>
<summary>✅ 最终答案</summary>

在这组样本中，$T_g=0.1$ 时软分支与直通估计器的方差分别为 5.70 和 12.08。以 REINFORCE 方差为分子，$T_g=1.0$ 时两种估计器的方差缩减倍数分别为 5.11 和 1.31，直通梯度与参考梯度的余弦为 0.9707。升到 $T_g=2.0$ 时，直通分支的缩减倍数增至 5.95，余弦降至 0.9558。

</details>

<a id="e10-15"></a>

#### E10-15：`[T4 前沿]` ★ DuplexPO 关键窗口 FCDR 零语义泄漏与帕累托前沿

针对 4 条 10 token 全双工轨迹，仅 token 索引 $\{2, 3, 4\}$ 属于动态关键窗口 $W_i$，其余均为语义内容 token。起音帧误差为 $[0, 1, 3, 6]$、打断拖尾为 $[0, 1, 4, 8]$、多余喋喋不休为 $[0, 0, 1, 2]$，事件掩码 $(1, 0, 1)$，权重 $(1.0, 0.8, 0.5, 0.25)$，衰减系数 $0.35$。按式 `(10-21)`～`(10-22)` 核算四条轨迹的 FCDR 奖励、裁剪优势、窗口外语义梯度泄漏与窗口内梯度范数，并比较 50 步下朴素全局 RL 与 DuplexPO 的退让率-推理保留帕累托终点。

**动手改参数预测**。用 `semantic_eval_mask` 固定每条原窗外的 7 个语义位置，仅将训练窗口扩至全部 10 位。预测代理项的最大绝对偏导。

<details>
<summary>💡 提示</summary>

1. **开关 $m_{\mathrm{bc}} = 0$**：本题事件掩码为 `(1, 0, 1)`，故中间的回馈项 $R_{\mathrm{bc}}$ 乘零不生效，仅累加起音项、拖尾项与正则项。
2. **代理项梯度**。式 (10-22) 中窗口外的位置不进入代理项求和。所有比率在 [0.9067, 1.0720] 内，未触发宽度 0.2 的裁剪。四条轨迹窗内比率平方和依次为 3.01448143、2.93245955、2.87646581、2.90214127。原窗外最大比率依次为 1.04345382、1.06506640、1.04276351、1.00527856。

</details>

<details>
<summary>🔑 关键一步</summary>

将起音项 $e^{-0.35 |e|}$、拖尾项 $-0.5 n_{\mathrm{tail}}$ 与喋喋项 $-0.25 c$ 逐项代入式 `(10-21)`，四条轨迹的 FCDR 得分依次为 $[1.0000, 0.2047, -1.9001, -4.3775]$，标准化裁剪优势为 $[+1.0881, +0.7066, -0.3031, -1.4916]$。

</details>

<details>
<summary>✅ 最终答案</summary>

记提示中的四个平方和为 $S_k$，四个最大比率为 $M_k$。用未舍入优势和 $G T=4\times10=40$，窗内梯度范数为 $\sqrt{\sum_k A_k^2 S_k}/40\approx0.085712$。原窗外 28 个位置的代理项偏导为零。扩大训练窗后，这些位置的最大绝对偏导为 $\max_k |A_k|M_k/40\approx0.037487$。若随训练窗重算补集，则没有可评估的位置，程序返回 `None`。

以下 50 步是独立教学模拟，初始退让率为 76.0%，推理保留分为 78.5%。图 58 另画示意轨迹，初始推理保留分为 78.4%。

- **朴素全局双工 RL**：退让率升至 $97.09\%$，但无差别更新把语义推理拖跌至 $69.08\%$。
- **DuplexPO 关键窗口解耦**：退让率进一步跃至 **$99.38\%$**，同时语义推理稳守 **$78.12\%$**，净挽回 **$+9.04$ 个百分点**的推理能力。

</details>

<a id="e10-16"></a>

#### E10-16：`[T4 前沿]` ★ MGRD 声学锚定拒绝筛选与文本捷径优势压制

在音频长思考推理任务中，模型采样出 8 条轨迹：5 条答案正确且格式合规，其中前 3 条真实声学锚定度为 $0.92, 0.85, 0.78$，后 2 条靠文本捷径蒙对、锚定度仅 $0.22, 0.18$；其余 3 条答错（锚定度 $0.60, 0.30, 0.15$，末条格式亦错）。按式 `(10-23)` 取 $\theta_g = 0.65$、$\lambda_g = 0.60$、$\lambda_{\mathrm{fmt}} = 0.20$，比较朴素准确率筛选与 MGRD 的保留数、均锚定度与优势分。

**动手改参数预测**：在 `mgrd_rejection_and_distill_loop()` 中把 $\lambda_g$ 提高到 `1.5`，预测那 2 条靠文本蒙对的捷径轨迹优势分是否会直接跌破零变为负惩罚。

<details>
<summary>💡 提示</summary>

1. **双管齐下**：MGRD 既在自蒸馏前用硬门槛 $\theta_g = 0.65$ 踢掉捷径，又在 GRPO 复合奖励中加权 $\lambda_g r_{\mathrm{ground}}$ 拉开真听音与猜答案的相对优势。
2. **均锚定度计算**：留存 3 条真实声学轨迹的均值 $(0.92 + 0.85 + 0.78)/3 = 0.8500$。

</details>

<details>
<summary>🔑 关键一步</summary>

朴素 RLVR 仅校验最终答案对错，将所有 5 条答对轨迹一视同仁地送入蒸馏与正强化；MGRD 同时施加声学锚定门槛 $\theta_g = 0.65$ 并把锚定度写进复合奖励：

| 筛选与奖励体制 | 保留轨迹数 | 拒收捷径数 | 保留均锚定度 | 捷径轨迹均优势 | 真实声学均优势 |
|---|---:|---:|---:|---:|---:|
| **朴素纯准确率 RLVR** | $5$ | $0$ | $0.5900$ | $+0.7746$ | $+0.7746$ |
| **MGRD 声学锚定过滤** | **$3$** | **$2$** | **$0.8500$** | **$+0.3565$** | **$+0.9884$** |

</details>

<details>
<summary>✅ 最终答案</summary>

MGRD 精准拦截全部 $2$ 条低锚定文本替身，把自蒸馏语料平均声学锚定度从 $0.5900$ 抬高至 $0.8500$，并在在线策略更新中将真实听音轨迹的优势拉升至 $+0.9884$，把捷径优势腰斩至 $+0.3565$。

</details>

<a id="e10-17"></a>

#### E10-17：`[T4 系统]` ★ 7B 稠密与 30B-A3B MoE 的 BF16 分布式显存总账

按式 `(10-24)` 的 BF16 + FP32 AdamW 显存会计准则（权重 2 B、梯度 2 B、FP32 主权重与动量方差 12 B，共 16 B/参数），在序列长度 $S = 8192$、batch size $B = 1$ 且开启激活重计算条件下，核算下列五种拓扑的单卡显存（二进制 `GiB`）及 7B 静态十进制地板：

1. 7B 稠密主干（32 层，$d = 4096$）：1 卡 ZeRO-0、4 卡 ZeRO-2、4 卡 ZeRO-3 与 1 卡 LoRA（可训练参数占 $1.5\%$）；
2. 30B-A3B 稀疏 MoE（48 层，$d = 2048$，专家参数占 $88\%$）：8 卡训练并配置专家并行 $\mathrm{EP} = 4$ 与 ZeRO-2。

**动手改参数预测**：在 `distributed_memory_budget()` 中把 30B-A3B MoE 的专家并行度扩大至 `EP = 8`（8 卡全专家切分），预测单卡总显存能否压进 80 GiB H100 显存线内。

<details>
<summary>💡 提示</summary>

1. **严格区分 GB 与 GiB**：$1\ \mathrm{GiB} = 2^{30} \approx 1.0737 \times 10^9\ \mathrm{B}$，因此 $112.0\ \mathrm{GB} / 1.07374 = 104.31\ \mathrm{GiB}$。
2. **MoE 单卡局部参数量**：$N_{\mathrm{loc}} = 30\mathrm{B} \times (0.12 + 0.88 / 4) = 30\mathrm{B} \times 0.34 = 10.2\mathrm{B}$，再代入 `DP = 8 / 4 = 2` 的 ZeRO-2 系数 `2 + 14/2 = 9 B/参数`。

</details>

<details>
<summary>🔑 关键一步</summary>

按式 `(10-24)`（五档对照见正文 §10.5.4 总表），7B 全参静态存储为 $7 \times 10^9 \times 16 = 112.0\ \mathrm{GB}$（折合 $104.31\ \mathrm{GiB}$），加 8K 激活 $3.06\ \mathrm{GiB}$ 得 1 卡 ZeRO-0 总计 $107.37\ \mathrm{GiB}$；4 卡 ZeRO-2 与 ZeRO-3 分别降至 $35.86 + 3.06 = 38.92\ \mathrm{GiB}$ 与 $26.08 + 3.06 = 29.14\ \mathrm{GiB}$。

1.5% LoRA 按 $(2 + 14\times 0.015)N_{\mathrm{loc}}$ 算得 $14.41 + 3.06 = 17.47\ \mathrm{GiB}$；30B-A3B MoE 单卡 $N_{\mathrm{loc}} = 10.2\mathrm{B}$，在 $P_{\mathrm{DP}}=2$ 下取 `9 B`/参得 $85.50 + 2.03 = 87.53\ \mathrm{GiB}$。

</details>

<details>
<summary>✅ 最终答案</summary>

注：该简化公式将非专家梯度与优化器状态同样按 $P_{\mathrm{DP}} = N_{\mathrm{GPU}} / P_{\mathrm{EP}} = 2$ 切分；若工程实现跨全 8 卡切分非专家副本，还可额外节省约 $17.6\ \mathrm{GiB}$。

</details>

<a id="e10-18"></a>

#### E10-18：`[T4 系统]` ★ 跨模态差异化学习率与全局梯度范数裁剪稳定分析

构建三模块耦合二次损失：投影器曲率 $4$、编码器曲率 $35$、预训练 LLM 曲率 $180$，初始偏移依次为 $3.5$、$1.0$、$0.25$，含标准差 $0.15$ 梯度噪声，运行 40 步随机梯度下降。对比全网统一高学习率 $0.08$（不裁剪）与差异化学习率（$0.08 / 0.015 / 0.004$）叠全局范数裁剪（上限 $12.0$）的收敛结果与 LLM 最大单步位移。

**动手改参数预测**：在 `cross_modal_grad_clip_sim()` 中保留差异化学习率，但仅把 LLM 学习率调到 `0.012`（刚好越过 $2 / 180 = 0.0111$ 红线），预测 40 步后 LLM 分支是否重新开始振荡。

<details>
<summary>💡 提示</summary>

1. **稳定红线 $\eta < 2 / H$**：一维二次型 $\frac{1}{2} H x^2$ 梯度下降一步后变为 $(1 - \eta H) x$，当 $|1 - \eta H| > 1$ 即 $\eta > 2/H$ 时，每步反号放大导致指数发散。
2. **三模块各自稳定上限**：投影器 `< 0.50`、编码器 `< 0.057`、预训练 LLM `< 0.0111`，差距高达 45 倍。

</details>

<details>
<summary>🔑 关键一步</summary>

三模块初始总损失为

$$
\mathcal{L}_0 = \frac{1}{2}\bigl(4 \times 3.5^2 + 35 \times 1.0^2 + 180 \times 0.25^2\bigr) = 47.6250.
$$

</details>

<details>
<summary>✅ 最终答案</summary>

对曲率 $H$ 的二次型，梯度下降稳定上界为 $\eta < 2 / H$：

- **统一高学习率（$\eta = 0.08$）**：对投影器完全稳定（$0.08 \times 4 = 0.32 < 2$），但对高曲率 LLM 主干 $\eta H_{\mathrm{llm}} = 0.08 \times 180 = 14.4 \gg 2$，每步振荡放大超过 $13\times$，40 步内彻底发散，最大 LLM 单步位移冲至 $3.24 \times 10^{44}$。
- **差异化学习率 + 全局裁剪**：LLM 分支满足 $0.004 \times 180 = 0.72 < 2$，且前 7 步触发全局范数裁剪锁死初期大梯度，LLM 最大单步位移稳控在 $0.0367$，总损失平滑收敛至 $0.0003$。

</details>

---

**实战手册衔接与下一章导航**：

- **多卡微调与强化学习实战**：完整 `ms-swift` / `verl-omni` / `TRL` 配置与脚本见 Layer-2 手册 **[HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)**，端到端双语 LoRA 实战见 **[HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)**；策略梯度与离散扩散 VRPO 证明归口 **[附录 C §22.1～§22.2](22_appendix-advanced-math.md#sec-22-1)** 与 **[第 16 章 §16.3](16_continuous-and-diffusion-audio-lm.md#sec-16-3)**。
- **下一站导航（因果主线 `Ch09 → Ch11 → Ch10 → Ch12`）**：完成全双工五态状态机（第 11 章）以及本章的多模态 SFT、偏好对齐与音频强化学习后，下一站将进入[第 12 章（实时语音智能体系统工程）](12_voice-agent-engineering.md)，把对齐后的双工模型接入流式工具调用、级联/端到端编排与会话记忆闭环；若按物理章号 `Ch09 → Ch10` 顺序阅读且尚未学习全双工时钟与打断状态机，请先补读[第 11 章：全双工实时语音对话系统](11_full-duplex-dialogue.md) 再进入第 12 章。

---

## 原始资料与延伸阅读

1. **多模态 SFT、指令遵循、防遗忘与流式打包**：Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); He, H. et al. (2024), *Emilia* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361)); Xie, Z. & Wu, C. (2024), *Mini-Omni & VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Fang, Q. et al. (2024), *LLaMA-Omni & InstructS2S-200K* ([arXiv:2409.06666](https://arxiv.org/abs/2409.06666)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)); Wang, X. et al. (2024), *Freeze-Omni* ([arXiv:2411.00774](https://arxiv.org/abs/2411.00774)); Zeng, A. et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025), *Qwen2.5-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)) & *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Gao, Y. et al. (2025), *IFEval-Audio* ([arXiv:2505.16774](https://arxiv.org/abs/2505.16774)); Lu, K.-H. et al. (2025), *Speech-IFEval* ([arXiv:2505.19037](https://arxiv.org/abs/2505.19037)) & *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Lin, Y. et al. (2025), *VERA* ([arXiv:2509.26542](https://arxiv.org/abs/2509.26542)); Cuervo, S. et al. (2025), *SALAD* ([arXiv:2510.13632](https://arxiv.org/abs/2510.13632)); Xiaomi MiMo-Audio Core Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393))。
2. **离线偏好优化与音频生成对齐（DPO / SimPO / KTO）**：Rafailov, R. et al. (2023), *Direct Preference Optimization* ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)); Ethayarajh, K. et al. (2024), *KTO* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)); Cideron, G. et al. (2024), *MusicRL* ([arXiv:2402.04229](https://arxiv.org/abs/2402.04229)); Zhang, D. et al. (2024), *SpeechAlign* ([arXiv:2404.05600](https://arxiv.org/abs/2404.05600)); Majumder, N. et al. (2024), *Tango 2* ([arXiv:2404.09956](https://arxiv.org/abs/2404.09956)); Meng, Y. et al. (2024), *SimPO* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)); Chen, C. et al. (2024), *UNO* ([arXiv:2406.00654](https://arxiv.org/abs/2406.00654)); Anastassiou, P. et al. (2024), *Seed-TTS* ([arXiv:2406.02430](https://arxiv.org/abs/2406.02430)); Hu, Y. et al. (2024), *RIO* ([arXiv:2407.02243](https://arxiv.org/abs/2407.02243)); Gao, X. et al. (2024), *Emo-DPO* ([arXiv:2409.10157](https://arxiv.org/abs/2409.10157)); Luo, R. et al. (2025), *OpenOmni* ([arXiv:2501.04561](https://arxiv.org/abs/2501.04561)); *FPO* ([arXiv:2502.02950](https://arxiv.org/abs/2502.02950)); *INTP* ([arXiv:2505.04113](https://arxiv.org/abs/2505.04113)); Huang, A. et al. (2025), *Step-Audio-AQAA* ([arXiv:2506.08967](https://arxiv.org/abs/2506.08967)); Xia, K. et al. (2025), *MPO* ([arXiv:2509.00685](https://arxiv.org/abs/2509.00685)); *ARDM-DPO* ([arXiv:2509.18928](https://arxiv.org/abs/2509.18928)); Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799)); Tu, W. et al. (2025), *UltraVoice* ([arXiv:2510.22588](https://arxiv.org/abs/2510.22588)); *Step-Audio-EditX* ([arXiv:2511.03601](https://arxiv.org/abs/2511.03601)); Tan, H. et al. (2026), *SimPOTrans*（同声传译两阶段强化学习，区别于 SimPO，[arXiv:2610.35042](https://arxiv.org/abs/2610.35042)）。
3. **在线策略优化（GRPO / GSPO / DAPO / Dr. GRPO / SAPO / CISPO）、流匹配 RL 与 DiffRO**：Shao, Z. et al. (2024), *DeepSeekMath / GRPO* ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); Li, Y. A. et al. (2024/2025), *DMOSpeech & DMOSpeech 2* ([arXiv:2410.11097](https://arxiv.org/abs/2410.11097), [arXiv:2507.14988](https://arxiv.org/abs/2507.14988)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Zhao, J. et al. (2025), *R1-Omni* ([arXiv:2503.05379](https://arxiv.org/abs/2503.05379)); Li, G. et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Yu, Q. et al. (2025), *DAPO* ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)); Liu, Z. et al. (2025), *Dr. GRPO* ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)); Sun, X. et al. (2025), *F5R-TTS* ([arXiv:2504.02407](https://arxiv.org/abs/2504.02407)); Wen, C. et al. (2025), *SARI* ([arXiv:2504.15900](https://arxiv.org/abs/2504.15900)); Xing, Z. et al. (2025), *EchoInk-R1* ([arXiv:2505.04623](https://arxiv.org/abs/2505.04623)); Liu, J. et al. (2025), *Flow-GRPO* ([arXiv:2505.05470](https://arxiv.org/abs/2505.05470)); Xue, Z. et al. (2025), *DanceGRPO* ([arXiv:2505.07818](https://arxiv.org/abs/2505.07818)); Du, Z. et al. (2025), *CosyVoice 3* ([arXiv:2505.17589](https://arxiv.org/abs/2505.17589)); MiniMax (2025), *MiniMax-M1 / CISPO* ([arXiv:2506.13585](https://arxiv.org/abs/2506.13585)); Gao, C., Du, Z. & Zhang, S. (2025), *DiffRO* ([arXiv:2507.05911](https://arxiv.org/abs/2507.05911)); Zheng, C. et al. (2025), *GSPO* ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)); Wu, S. et al. (2025), *Audio-Thinker* ([arXiv:2508.08039](https://arxiv.org/abs/2508.08039)); Gao, C. et al. (2025), *SAPO* ([arXiv:2511.20347](https://arxiv.org/abs/2511.20347)); Labiausse, T. et al. (2026), *Hibiki-Zero* ([arXiv:2602.11072](https://arxiv.org/abs/2602.11072)); Yu, F. et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831)); Jeong, J. et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609))。
4. **全双工对话 RL、声学锚定蒸馏、2026 后 RLVR 音频 RLHF 与离散扩散 VRPO**：Rouditchenko, A. et al. (2025), *Omni-R1* ([arXiv:2505.09439](https://arxiv.org/abs/2505.09439)); Ji, S. et al. (2025), *WavReward* ([arXiv:2505.09558](https://arxiv.org/abs/2505.09558)); Zhu, F. et al. (2025), *LLaDA 1.5: Variance-Reduced Preference Optimization (VRPO)* ([arXiv:2505.19223](https://arxiv.org/abs/2505.19223)); Chen, C. et al. (2025), *ORISE* (COLM 2025, OpenReview); Tian, F. et al. (2025), *Step-Audio-R1 & MGRD* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Gosai, A. et al. (2025), *Audio MultiChallenge* ([arXiv:2512.14865](https://arxiv.org/abs/2512.14865)); Zhou, J. et al. (2026), *DIFFA-2*（采用 VRPO，推导归口第 16 章 §16.3，[arXiv:2601.23161](https://arxiv.org/abs/2601.23161)）; *Dual-Axis Generative Reward Model* ([arXiv:2604.14920](https://arxiv.org/abs/2604.14920)); Zhang, Y. et al. (2026), *Step-Audio-R1.5 Technical Report* ([arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin, B. et al. (2026), *StepAudio 2.5 Technical Report* ([arXiv:2605.23463](https://arxiv.org/abs/2605.23463)); Ohashi, A. et al. (2026), *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models* ([arXiv:2606.11167](https://arxiv.org/abs/2606.11167)); Li, Y. et al. (2026), *DuplexPO* ([arXiv:2607.07148](https://arxiv.org/abs/2607.07148))。
