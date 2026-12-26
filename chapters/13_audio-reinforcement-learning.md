# 第 13 章 · 在线音频强化学习、流匹配策略优化与全双工对齐

🌐 **简体中文** ｜ [English](../chapters_en/13_audio-reinforcement-learning.md)

> **前置门槛与双轨阅读指引（资料截止：2026-12-25）**：本章属于 **关卡 2b + 3（Gate 2b+3）**，承接[第 12 章（多模态指令微调、反遗忘防线与离线偏好优化）](12_multimodal-sft-and-preference.md)，并联动[第 5 章 §5.2、§5.5](05_tts-speech-generation.md#sec-5-2)流匹配与四维奖励接口、[第 7 章 §7.4](07_audio-understanding-reasoning.md#sec-7-4)声学思维链以及[第 9 章](09_full-duplex-dialogue.md)五态全双工状态机。**零强化学习背景的读者无需折返补课**：**§13.1** 就地建立在线 RL 统一主方程、极简序列决策 MDP、裁剪重要性采样与无 Critic 组内相对优势；首遍主干读者精读 **§13.1～§13.2** 与 **§13.3.4** 即可掌握 GRPO/GSPO、`FlowTTS-GRPO`/`DiffusionNFT`、DiffRO 与多卡显存账，标有 `[★★ 进阶选读]` 的 **§13.3.1～§13.3.3** 留待二遍展开。推荐同步打开 **[浏览器互动实验室 Lab 5（GRPO/GSPO、DiffRO 与 WER 韵律对齐实验室）](../assets/readme/lab/lab05_grpo_diffro_alignment.html)**，试听 **4 段确定性对照音频**（[`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)），并运行 **8 道纯 NumPy 零 GPU 练习（`E13-01`～`E13-08`）**（统一归口 [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py)）。

| 阅读轨道 | 建议覆盖范围 | 配套互动、试听与跳过指引 |
|---|---|---|
| **首遍主干轨（Track A 概览 / Track B 核心）** | §13.1 统一主方程、MDP 与组优势 → §13.2 GRPO/GSPO、DiffRO 与音频原生流匹配 RL → §13.3.4 显存账与 §13.4 | 联动 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 与 4 段 `ch10` 对照音频；Track A 读者花 30 分钟读通 `§13.1–§13.2.1` 即可 |
| **二遍进阶轨（Track B 进阶 / Track D，`§13.3.1–§13.3.3 [★★]`）** | 全章含 §13.3.1–§13.3.3 折叠推导（DuplexPO、MGRD、后 RLVR 音频 RLHF）与拓展练习 `E13-05`、`E13-06`、`E13-08` | 联动[附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)方差证明、[HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)多卡 RL 配方与[HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) |

[第 12 章 §12.3](12_multimodal-sft-and-preference.md#sec-12-3) 已经推导了基于静态偏好日志的离线偏好优化家族（DPO 式 `12-9`～`12-10`、SimPO 与 KTO）。离线偏好虽然显存可控，但始终受限于静态数据集上限：模型无法主动采样探索未见过的高分推理轨迹，也无法直接把不可微的词错率（WER）、说话人余弦相似度 `SIM-o` 或全双工插话退让延迟转化为实时探索动力。

本章沿着“先用统一主方程与极简 MDP 搭好在线 RL 底座，再打通离散/连续音频在线优化，最后落地全双工关键窗手术与多卡分布式显存总账”三条主线展开：**§13.1** 建立统摄第 12～13 章全部对齐算法的在线 RL 统一主方程、六大旋钮与图 123 二维机制图谱，并零门槛推演序列决策 MDP、裁剪重要性采样与组内相对优势；**§13.2** 拆解 GRPO 零方差坍塌、稀疏 MoE 序列级 GSPO、DiffRO 直通旁路、策略门控升级（`DAPO`、`Dr. GRPO`、`SAPO`、`CISPO`）以及两条音频原生流匹配/扩散 RL 路线（`FlowTTS-GRPO` 与 `DiffusionNFT`）；**§13.3** 在正文中保留多卡显存总账与 DeepSpeed ZeRO-2/3 音频头边界，并将 DuplexPO、MGRD 与后 RLVR 生成式音频 RLHF 的细部推导按需折叠；**§13.4** 收束可证伪失效边界、工程选型矩阵与 8 道零 GPU 练习。

### 本章核心看点速查

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 在线 RL 统一主方程、MDP 策略梯度、裁剪比率与组相对优势（[§13.1](#sec-13-1)） | 主方程、式 (13-1) ～ 式 (13-3) | 图 123、图 13-SVG | [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html)、[`E13-01`](#e13-01) |
| 在线 GRPO 坍塌、MoE 序列级 GSPO、DiffRO 与音频原生流匹配 RL（[§13.2](#sec-13-2)） | 式 (13-4) ～ 式 (13-11b) | 图 56、图 151、图 57、图 158 | [`E13-01`](#e13-01) ～ [`E13-04`](#e13-04) |
| 全双工 DuplexPO、声学锚定 MGRD、后 RLVR RLHF 与分布式显存总账（[§13.3](#sec-13-3)） | 式 (13-12) ～ 式 (13-15) | 图 58、图 124、图 13-SVG-2 | [`E13-05`](#e13-05) ～ [`E13-08`](#e13-08) |

### 本章核心符号速查（消歧约定）

| 符号 | 含义与工程角色 | 单位 / 取值范围 |
|---|---|---|
| $\rho_{j,t},\; s_j(\theta)$ | token 级与序列几何平均重要性采样比率 | 正实数，同策略时等于 $1$ |
| $\hat{A}_j,\; \mu_R,\; \sigma_R,\; \delta_r$ | 组相对优势、组均值、总体标准差（`ddof=0`）与奖励标准差防零微项 | 无量纲；$\delta_r \approx 10^{-8}$ |
| $\Delta_\rho,\; \varepsilon_{\mathrm{clip}},\; \varepsilon_{\mathrm{GSPO}}$ | Schulman $k_3$ 比率偏移 $\rho_{\mathrm{ref}}-1$；token/序列裁剪容限 | 标量；典型 `0.20` 与 $4\times 10^{-4}$ |
| $T_g,\; \tau_{\mathrm{sapo}},\; \tau$ | Gumbel-Softmax 温度；SAPO 软门控温度；连续流匹配时间 | $T_g > 0$；$\tau_{\mathrm{sapo}} > 0$；$\tau \in [0, 1]$ |
| $N_{\mathrm{loc}},\; P_{\mathrm{DP}},\; P_{\mathrm{EP}}$ | 单卡局部参数量、数据并行度与 MoE 专家并行度 | 参数个数、正整数、正整数 |

---

<a name="sec-13-1"></a>

## 13.1 在线 RL 统一主方程、极简序列决策与裁剪重要性采样

第 12 章的监督微调与离线偏好优化已经让模型学会听懂指令并贴近离线优质样本，但真实语音业务仍受困于**暴露偏差（Exposure Bias）**与**不可微指标瓶颈**：训练时模型每步看到的都是标准答案前缀，推理时一旦某个早期声学 token 猜偏，误差便逐帧滚雪球放大；而 WER、音色余弦相似度 `SIM-o` 与全双工打断延迟都无法直接求导。在线强化学习通过让策略自主生成轨迹、再用外部可验证打分器回传信用，正面解决这两大难题。

> **零基础 30 秒热身：先用 3 个数手算看懂“策略梯度”再看全景图**
>
> 还没学过强化学习？只需抓住一句话：**“好动作把打分往高推，差动作把打分往低压”**。假设语音助手只有两个候选回复动作 $a_1$（清晰应答）与 $a_2$（漏词错答），当前模型输出的对数几率（logits）为 $\mathbf{z} = [0,\; 0]$，经 Softmax 得均等采样概率 $\boldsymbol{\pi} = [0.5,\; 0.5]$，外部裁判给两动作分别打回报 $\mathbf{R} = [+1,\; -1]$：
>
> - **抽中好动作 $a_1$（回报 $+1$）**：Softmax 对自身对数几率的对数导数 $\frac{\partial \ln \pi(a_1)}{\partial z_1} = 1 - \pi(a_1) = 1 - 0.5 = \mathbf{+0.5}$；乘上回报 $+1$ 得更新推力 **`+0.5`**（同时压低 $z_2$ 推力 $-0.5$），下一步 $a_1$ 的概率就会涨过 `50%`；
> - **抽中差动作 $a_2$（回报 $-1$）**：对自身导数同样是 $1 - 0.5 = +0.5$，乘上负回报 $-1$ 后方向反转，得更新推力 **`-0.5`**，直接把 $z_2$ 往下压、让坏回复越来越少出现。
>
> **整个在线强化学习的核心就这么简单**：外部裁判哪怕是个无法求导的黑盒（如 WER 计数），只要把裁判给的标量回报乘在对数概率梯度 $\nabla_\theta \ln \pi_\theta$ 上，就能告诉参数该往哪边挪步。下面我们先用这张“整章导航图”俯瞰六枚旋钮如何把十余种算法统一成一张蓝图，再在 §13.1.2～§13.1.3 正式写严 MDP、防步幅爆炸的裁剪比率与省掉 Critic 的组内相对优势。

<a name="sec-13-1-1"></a>

### 13.1.1 音频强化学习统一主方程、六大旋钮与图 123 二维机制图谱

面对 DPO、SimPO、KTO、GRPO、GSPO、DAPO、SAPO、CISPO、DiffRO、`FlowTTS-GRPO`、`DiffusionNFT`、DuplexPO 与 MGRD 等十余个算法名称，不必把它们当成彼此割裂的数学体系。先抓一条大白话骨架，再看下方**整章导航图**：

> **整章导航图（先看骨架，下两节逐零件拆解）**：`策略更新方向 = 在采样回复上取平均 [ 信任域门控 × 相对优势（好推差压） × 有效位置对数概率梯度 ] − KL 锚定回拉`

按这一直觉，给提示词 $x$ 采样语音回复 $y$，相对优势 $A_j > 0$ 时沿 $+\nabla_\theta \ln \pi_\theta$ 抬高该轨迹概率，$A_j < 0$ 时压低概率，同时减去与参考策略 $\pi_{\mathrm{ref}}$ 的 KL 锚定防止遗忘，由此凝练为贯穿第 12～13 章的**在线音频强化学习统一主方程**（下文 §13.1.2～§13.2 将逐一拆解其中每个零件）：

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

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\pi_{\mathrm{samp}}$ | 旋钮 1 | 产生训练样本的采样策略（离线静态日志或在线旧策略 $\pi_{\mathrm{old}}$） | 条件概率分布；在线组采样隐含组均值 $\frac{1}{G}\sum_{j=1}^{G}$ |
| $A_j(x, y)$ | 旋钮 2 | 第 $j$ 条轨迹的相对优势或信用打分（决定推高还是压低概率） | 无量纲标量；正值强化、负值抑制 |
| $w_{j,t}(\theta)$ | 旋钮 3 | 信任域权重或软硬门控（抑制离策略比率尖峰或 MoE 抖动） | 非负标量；同策略未裁剪时等于 $1$ |
| $\mathcal{M}(y)$ | 旋钮 4 | 允许回传梯度的有效位置掩码（如打断关键窗或非平局组） | 时间步索引子集 $\subseteq \{1,\dots,\lvert y\rvert \}$ |
| $\beta_{\mathrm{KL}},\; \pi_{\mathrm{ref}}$ | 旋钮 5 | KL 惩罚系数与冻结参考策略（防止策略漂移或音质崩坏） | $\beta_{\mathrm{KL}} \ge 0$；参考条件分布 |
| $\nabla_\theta \ln \pi_\theta$ | 旋钮 6 | 参数更新梯度通道（黑盒对数导数、Gumbel-ST 或连续速度场梯度） | 与模型参数 $\theta$ 同维向量 |

> **导航图定性速查（零超前计算）**：只需拨动上方几枚旋钮，同一主方程就能切换成全书四大主力算法（具体公式与数值算例留待对应小节展开）：

| 目标算法 | 旋钮 1：样本来源 | 旋钮 2：信用信号 | 旋钮 3/4/6：门控与梯度通道 | 对应小节 |
|---|---|---|---|---|
| **DPO** | 离线静态胜负对 | 胜者拉高、败者压低 | 按排反程度加权、全句更新 | 第 12 章 §12.3.1 |
| **GRPO** | 在线同题采样一组 | 组内相对高分推、低分压 | 逐 token 概率比裁剪 + KL 锚定 | 本章 §13.2.1 |
| **GSPO** | 在线同题采样一组 | 同 GRPO 组内相对优势 | 整句几何平均比率抹平 MoE 尖峰 | 本章 §13.2.2 |
| **DiffRO** | 策略直出软/硬 token | 冻结多任务感知器直打分 | Gumbel-ST 直通梯度跳过声码器 | 本章 §13.2.3 |

> **失效边界**：统一主方程假设每一步具备显式或可微的概率/速度密度；对于掩码离散扩散音频模型（如 `DIFFA-2`），单步似然不可精确求值，须改用吸收态变分下界与对偶采样（VRPO，归口[第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)）。

下表汇总六枚架构旋钮对应的音频病灶与算法归属：

| 架构旋钮 | 应对的音频难题 | 典型拨法与代表算法 |
|---|---|---|
| **旋钮 1：采样形态**（$\pi_{\mathrm{samp}}$） | 仅有静态日志还是具备在线验证器 | 离线成对 → **DPO / SimPO**；离线单条 → **KTO**；在线组采样 → **GRPO 家族** |
| **旋钮 2：信用来源**（$A_j$） | Critic 显存翻倍或纯规则题催生“答题机” | 组内标准化 → **GRPO**；去分母标准差 → **Dr. GRPO**；声学锚定 → **MGRD**；开放对话 → **AudioRubrics / Rubric RM** |
| **旋钮 3：信任域门控**（$w_{j,t}$） | MoE 路由翻转抬高比率尖峰或硬裁剪零梯度死区 | 整句几何均值 → **GSPO**；非对称裁剪 → **DAPO**；软门控 → **SAPO**；停梯度裁剪 → **CISPO** |
| **旋钮 4：时域/组掩码**（$\mathcal{M}$） | 全双工打断梯度损伤正文问答或全平局空转 | 仅打断窗开梯度 → **DuplexPO**；丢弃全平局组 → **DAPO**；词级修错 → **FPO / TKTO** |
| **旋钮 5：参考锚定**（$\beta_{\mathrm{KL}}$） | 长音频对数似然偏负或无护栏诱发机械拖腔 | 无参考长度归一 → **SimPO**；非负逐 token 锚定 → **Schulman $k_3$ KL** |
| **旋钮 6：可微与连续桥**（梯度通路） | 声码器前向慢或连续流匹配 ODE 无步级密度 | Gumbel-ST 直传冻结 MTR → **DiffRO**；音频原生连续流/扩散对齐 → **FlowTTS-GRPO / DiffusionNFT** |

将六枚旋钮投影到“采样模式（离线 vs. 在线）× 信用与梯度粒度（黑盒优势 vs. 声学精细/可微）”二维平面，由此得到全书后训练算法的二维机制图谱：

![图123 音频强化学习与偏好优化二维机制图谱（采样模式与信用梯度粒度四象限）](../figures/fig123_concept_audio_rl_taxonomy.png)

**三步读懂图 123**：

1. **先认清两条坐标轴**：横轴从左到右决定**怎么拿样本**（左侧吃静态离线偏好对，右侧做在线组采样主动探索）；纵轴从下到上决定**梯度有多精细**（下方是序列/token 级黑盒优势，上方进阶为时域掩码手术、细粒度声学评分或连续流/直通可微反传）。
2. **再看下半区两块基座**：左下角 **DPO / SimPO / KTO** 闭式消去配分函数 $Z(x)$、免在线采样但受限静态语料天花板（第 12 章 §12.3）；右下角 **GRPO** 靠组相对优势省去 Critic，**GSPO** 用整句几何均值 $s_j = (\prod \rho_t)^{1/L}$ 拉平稀疏 MoE 路由尖峰（§13.2.1～§13.2.2）。
3. **最后看上半区两类音频专精跃迁**：左上角 **DiffRO**（CosyVoice 3）经 Gumbel-ST 跳过声码器把冻结 ASR/SER 梯度直接穿回 `25 Hz` 离散语音 token（§13.2.3）；右上象限分两排汇聚在线精细路线——顶排为音频原生流匹配/扩散 RL（**`FlowTTS-GRPO` + `DiffusionNFT`**，直接对齐连续速度场与 WER / `SIM-o` / 韵律，取代跨模态视觉 `Flow-GRPO`），底排为 **`DuplexPO`**（打断关键窗掩码 `m=1` 护语义）与 **`MGRD / AudioRubrics`**（声学锚定裁判门控，`Audio-DeepThinker` 达 `MMAR 74.0%`）。

<a name="sec-13-1-2"></a>

### 13.1.2 极简序列决策 MDP、离策略重要性比率与 PPO 裁剪（式 `13-1`、`13-2`）

为了把自回归语音生成严谨地接进在线策略更新，先把“给定提示词 $x$、逐帧吐出长度为 $T$ 的回复 token 序列 $y = a_{1:T}$”写成有限步确定性转移的马尔可夫决策过程（MDP）：状态 $s_t = (x, a_{1:t-1})$ 为历史前缀，动作 $a_t \in \mathcal{V}$ 为当前采样的离散 token，策略 $\pi_\theta(a_t \mid s_t)$ 就是 Transformer 输出层的 Softmax 分布，整句生成结束后由外部验证器一次性发放标量回报 $R(x, a_{1:T})$。

虽然“按概率随机抽样离散 token”本身不可微，但利用对数求导恒等式可以把期望回报的梯度写成标准策略梯度（REINFORCE）：

$$
\pi_\theta(a_{1:T}\mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t),
\qquad
\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\right]
= \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\sum_{t=1}^{T}\nabla_\theta \ln \pi_\theta(a_t \mid s_t)\right]
\tag{13-1}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $x$ | 提示输入 | 送入模型的音频特征或文本指令 | 条件上下文序列 |
| $a_{1:T},\; T$ | 采样轨迹 | 模型逐帧生成的长度为 $T$ 的离散回复序列 $y$ | 动作序列 $a_t \in \mathcal{V}$，$T \in \mathbb{Z}_{\ge 1}$ |
| $s_t$ | 前缀状态 | 第 $t$ 步之前已生成的历史上下文 $(x, a_{1:t-1})$ | 确定性拼接前缀 |
| $\pi_\theta(a_t \mid s_t)$ | 策略概率 | Transformer 输出层在第 $t$ 步给动作 $a_t$ 的 Softmax 概率 | 标量 $\in (0, 1]$ |
| $R(x, y)$ | 整句回报 | 外部验证器在生成结束后发放的可验证标量总分 | 实数标量（不显式依赖 $\theta$） |

实际音频训练中，采样一批完整语音轨迹耗时远大于反向传播，不能采一次就只更新一步。要复用旧快照 $\pi_{\mathrm{old}}$ 采好的样本连训多步，需拆成两步直觉：

- **第一步：重要性采样（老菜单试吃重加权）**。昨天按老菜单概率 $\pi_{\mathrm{old}}$ 抽样试吃了一批菜，今天新策略 $\pi_\theta$ 调了各道菜的点单概率；不必重做一遍菜，只需把每条旧样本乘上新旧概率比 $\rho_t = \pi_\theta / \pi_{\mathrm{old}}$ 重加权，就能无偏估算新策略的期望。
- **第二步：PPO 悲观下界裁剪**。如果某道冷门高分菜新旧比率冲到 `15×`，直接重加权会把参数一步拉飞。PPO 同时算出原始收益 $\rho_t \hat{A}$ 与把比率锁死在 $[1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}]$ 里的保守收益，两者取较小值 $\min$——相当于“宁可少赚一点，也不冒着训崩的风险一步迈太远”：

$$
\mathbb{E}_{y\sim\pi_\theta}[f(y)]
= \mathbb{E}_{y\sim\pi_{\mathrm{old}}}\!\left[\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{old}}(y\mid x)}\,f(y)\right],
\qquad
\rho_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)},
\qquad
L^{\mathrm{clip}}_t(\theta) = \min\!\Bigl(\rho_t\hat{A},\;\operatorname{clip}(\rho_t,\,1-\varepsilon_{\mathrm{clip}},\,1+\varepsilon_{\mathrm{clip}})\hat{A}\Bigr)
\tag{13-2}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\pi_{\mathrm{old}}$ | 参考分布 | 生成本批训练轨迹时的冻结旧策略快照 | 条件概率分布，支撑集覆盖 $\pi_\theta$ |
| $\rho_t(\theta)$ | 重要性比率 | 新旧策略在同一动作 $a_t$ 上的概率比值 | 正实数；同策略第一步精确等于 $1$ |
| $\hat{A}$ | 信用信号 | 当前轨迹的标准化优势（正奖励拉高、负奖励压低） | 无量纲标量 |
| $\varepsilon_{\mathrm{clip}}$ | 信任域超参 | 对称裁剪半宽，把单步概率缩放锁在安全带内 | 正实数，常见取 `0.20`（安全带 `[0.80, 1.20]`） |
| $L^{\mathrm{clip}}_t(\theta)$ | 代理目标 | 取未裁剪与裁剪分支的悲观下界，防止步幅过大 | 实数标量，最大化目标 |

> **30 秒代入验算**：① **三动作比率爆炸与裁剪**：设词表仅 3 个 token，$\pi_{\mathrm{old}} = [0.70, 0.28, 0.02]^\top$ 且采中冷门动作 $a=3$（概率 `0.02`）。两步更新后 $\pi_\theta = [0.50, 0.20, 0.30]^\top$，原始比率飙至 $\rho = 0.30 / 0.02 = \mathbf{15.0}$。取正优势 $\hat{A}=+1$ 与 $\varepsilon_{\mathrm{clip}}=0.20$，裁剪后 $\operatorname{clip}(15.0, 0.80, 1.20) = \mathbf{1.20}$，悲观下界 $\min(15.0, 1.20) = \mathbf{1.20}$，梯度截断为零避免训崩。② **200 步长音频连乘预警**：哪怕每 token 仅微偏 `5%`（$\rho_t = 1.05$），200 步连乘比率高达 $1.05^{200} \approx \mathbf{17{,}292.58}$；若每步为 $0.95$，连乘则萎缩至 $0.95^{200} \approx \mathbf{0.000035}$。这也是下文 GSPO 必须改为整句几何平均的直接动因。

| 优势符号 | 比率落区（设 $\varepsilon_{\mathrm{clip}}=0.20$） | $\min(\rho_t\hat{A}, \operatorname{clip}(\rho_t)\hat{A})$ 取值 | 梯度是否截断与工程含义 |
|---|---|---|---|
| $\hat{A} > 0$（好动作） | $\rho_t > 1.20$ | $1.20\,\hat{A}$（常数） | **截断为 0**：禁止过度猛拉高奖励概率 |
| $\hat{A} > 0$（好动作） | $\rho_t < 0.80$ | $\rho_t\,\hat{A}$（未截断） | **保留梯度**：允许把偏低的好动作拉回来 |
| $\hat{A} < 0$（差动作） | $\rho_t < 0.80$ | $0.80\,\hat{A}$（常数） | **截断为 0**：防止把动作概率彻底压成 `0` |
| $\hat{A} < 0$（差动作） | $\rho_t > 1.20$ | $\rho_t\,\hat{A}$（未截断） | **保留梯度**：允许把误升高的差动作打压下去 |

<details data-pdf-mode="open-compact"><summary>推导证明：REINFORCE 对数导数恒等式与基线无偏降方差（式 13-1）</summary>

对有限词表 $\mathcal{V}$ 上的轨迹集合求和，将梯度算子移入求和号（$R(x,y)$ 不依赖 $\theta$）：

$$
\nabla_\theta \sum_y \pi_\theta(y\mid x) R(x,y)
= \sum_y R(x,y)\nabla_\theta \pi_\theta(y\mid x)
= \sum_y \pi_\theta(y\mid x) R(x,y)\nabla_\theta \ln \pi_\theta(y\mid x)
$$

再代入 $\ln \prod_{t=1}^T \pi_\theta(a_t\mid s_t) = \sum_{t=1}^T \ln \pi_\theta(a_t\mid s_t)$ 便导出式 `(13-1)`。若 $R(x,y)\equiv c$ 为常数，则 $\sum_y c\,\nabla_\theta \pi_\theta(y\mid x) = c\,\nabla_\theta 1 = 0$，证明从回报中减去任意不依赖动作 $y$ 的基线 $b(x)$ 保持梯度严格无偏。数字直觉：若两条回复原始回报为 `100` 与 `101`，平方均值达 `(100^2+101^2)/2 = 10,100.5`；减去均值基线 `100.5` 后变为 `-0.5` 与 `+0.5`，平方均值骤降至 `0.25`，信噪比提升超过 **`40,402×`**。

</details>

> **失效边界**：当负优势动作因稀疏 MoE 专家路由切换出现极端上漂（$\rho_t \gg 1+\varepsilon_{\mathrm{clip}}$）时，式 `(13-2)` 的 $\min$ 恰好选中**未裁剪分支** $\rho_t\hat{A}$，导致单步负梯度反向放大数十倍；此外若缺少参考策略 KL 锚定，策略易在多步离策略迭代后偏离自然语音分布。

<a name="sec-13-1-3"></a>

### 13.1.3 无需 Critic 的组内相对优势与总体标准差 `ddof=0`（式 `13-3`）

传统 PPO 须额外维护与策略同等规模的价值网络（Critic）充当基线 $b(x)$，在 7B～32B 全模态模型上徒增 `40%～50%` 显存。**组相对策略优化（GRPO）** 用极简做法省掉整个 Critic：对同一提示词 $x$ 并行采样 $G$ 条语音回复 $\{y_1, \dots, y_G\}$，用同组均值替代基线，再除以组内总体标准差 $\sigma_R$ 标准化为相对优势。

为何还要**除以 $\sigma_R$** 且明确使用 **`ddof=0`**（分母除 $G$ 而非 $G-1$）？除以 $\sigma_R$ 是为了抹平不同裁判的打分量纲（如 `0–1` 准确分与 `0–100` 韵律分），把所有题目的梯度拉回同一标尺；选 `ddof=0` 是因为这 $G$ 条采样就是当前一步更新的完整有限集合（而非推估更大总体的样本方差），除 $G$ 使组内方差严格为 `1` 并与 DeepSeek-R1/GRPO 官方实现一致：

$$
\mu_R = \frac{1}{G}\sum_{j=1}^{G} r_j,
\qquad
\sigma_R = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_j - \mu_R)^2},
\qquad
\hat{A}_j = \frac{r_j - \mu_R}{\sigma_R + \delta_r}
\tag{13-3}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $G$ | 组规模 | 对同一提示词并行采样的候选语音条数 | 正整数，音频任务常用 `4 / 8 / 16` |
| $r_j$ | 轨迹回报 | 第 $j$ 条候选轨迹的可验证复合标量分 | 实数标量（如 `0/1` 或 `1 - WER`） |
| $\mu_R,\; \sigma_R$ | 组统计量 | 组内算术均值与总体标准差（除以 $G$，即 `ddof=0`） | 实数标量与非负实数 |
| $\delta_r$ | 防零微项 | 防止全平局 $\sigma_R=0$ 时除零的极小常数 | 正小数，工程常取 $10^{-8}$（手算极限取 $0$） |
| $\hat{A}_j$ | 相对优势 | 第 $j$ 条轨迹相对同组均值的标准化 z-score | 实数标量，全组之和精确为 `0` |

> **30 秒代入验算**：取 `G = 4` 条语音助手回复（提示：“把明天下午三点的会议推迟半小时”），可验证奖励为 $\mathbf{r} = [1.0, 0.8, 0.6, 0.0]^\top$（取 $\delta_r \to 0$）。先算均值 $\mu_R = (1.0+0.8+0.6+0.0)/4 = \mathbf{0.60}$；再按 `ddof=0`（除以 `4`）算总体方差 $\sigma_R^2 = (0.4^2+0.2^2+0^2+(-0.6)^2)/4 = 0.56/4 = \mathbf{0.14}$，得 $\sigma_R = \sqrt{0.14} \approx \mathbf{0.374166}$；逐项标准化得 $\hat{\mathbf{A}} \approx \mathbf{[+1.0690,\; +0.5345,\; 0.0000,\; -1.6036]^\top}$，四项之和精确为 `0`。对照纠偏：若代码中误用无偏样本标准差 `ddof=1`（除以 `3`），标准差变为 `0.432049`，全部优势幅值会整体缩水至 `[+0.9258, +0.4629, 0.0000, -1.3887]`。

| 轨迹编号 | 语音生成结果示意 | 可验证奖励 $r_j$ | 相对偏差 $r_j - 0.60$ | 标准化优势 $\hat{A}_j$（`ddof=0`） |
|---|---|---:|---:|---:|
| $y_1$ | 清晰准确：“已将会议改至明天下午三点半。” | `1.0` | `+0.40` | **`+1.0690`**（强正强化） |
| $y_2$ | 语义正确但含轻微口癖：“嗯，已改到明天三点半。” | `0.8` | `+0.20` | **`+0.5345`**（轻正强化） |
| $y_3$ | 信息正确但尾音截断半拍 | `0.6` | `0.00` | `0.0000`（中性不推动） |
| $y_4$ | 听错时间：“已将会议改至明天下午两点半。” | `0.0` | `-0.60` | **`-1.6036`**（强负抑制） |

> **失效边界**：当同组 $G$ 条轨迹在二值奖励下全对（`[1,1,1,1]`）或全错（`[0,0,0,0]`）时，$\sigma_R = 0$ 且分子 $r_j - \mu_R \equiv 0$，导致整组优势 $\hat{A}_j \equiv 0$、纯代理策略梯度彻底归零。

下图三栏并排对照了本章最核心的在线音频优化机制：左栏 `(a)` 组内相对优势（GRPO）、中栏 `(b)` `1±ε` 概率比裁剪安全窗（PPO），以及右栏 `(c)` DiffRO Gumbel-ST 直通梯度旁路与底部连续流匹配路线锚点（`FlowTTS-GRPO / DiffusionNFT`）：

![图 13-SVG 音频在线强化学习三核心机制：GRPO 组相对优势、1±ε 概率比裁剪窗与 DiffRO 直通梯度旁路及连续流路线](../figures/svg/svg_ch13_grpo_diffro.svg)

**三问读懂图 13-SVG**：

1. **左栏 `(a)` GRPO 为什么不用 Critic 也能做信用分配？** 对同一音频提示并行展开 $G=4$ 条候选轨迹，经外部黑盒裁判（WER / `SIM-o` / 规则）打分后在组内按总体标准差 `ddof=0` 直接做 z-score 标准化，同组均值自动替代价值网络充当基线，可省约 `40–50%` 显存；同时提示全对或全错时的零方差坍塌风险。
2. **中栏 `(b)` PPO 的 `1±ε` 概率比裁剪安全窗在什么区间截断梯度？** 曲线标出安全窗 $\rho \in [0.80, 1.20]$（$\varepsilon=0.20$）：正优势在 $\rho > 1.20$、负优势在 $\rho < 0.80$ 时代理目标锁为水平平台（导数为 `0`），防止单步过推或过压；而负优势上越界仍沿未裁剪斜率放行，且硬截断在 MoE 路由抖动下易成死区，引出下文 GSPO、DAPO 与 SAPO 升级。
3. **右栏 `(c)` DiffRO 直通梯度旁路与底部连续流路线锚点各解决什么问题？** 上半区用 Gumbel-ST 直通梯度旁路（`T_g = 0.5–1.0`）在前向送出硬独热 token 直查冻结 MTR、反向沿软概率雅可比回传至 `z_t`，彻底跳过声码器解码与外部 ASR 转写；底部绿色路线锚点将离散优化衔接至连续流匹配 TTS，分别指向 `FlowTTS-GRPO`（ODE 改写等价反向 SDE 获取步级似然）与 `DiffusionNFT`（直接在去噪速度场做正负样本隐式微调）。

---

<a name="sec-13-2"></a>

## 13.2 在线可验证强化学习、音频原生流匹配 RL 与可微 DiffRO

离线偏好受限静态语料上限；而在声学问答、事件时间戳定位、流式同传与多维韵律合成中，音频领域天然拥有大量低成本的客观程序验证器与冻结神经感知器。本节逐一剖析 **GRPO**、**GSPO**、**DiffRO**、四大门控演进以及两套音频原生流匹配/扩散强化学习方案（**`FlowTTS-GRPO`** 与 **`DiffusionNFT`**）。读完 §13.2.1～§13.2.2 后，即可在嵌入式 **Lab 5** 中按三步剧本亲手听辨 WER 投机平调、触发零方差坍塌并验证 GSPO 与 DiffRO 甜蜜点。

<a name="sec-13-2-1"></a>

### 13.2.1 GRPO 目标、Schulman $k_3$ KL、零方差坍塌与 WER 投机（式 `13-4`～`13-7`）

在音频可验证奖励强化学习（RLVR）中，每条采样轨迹 $y_j$ 的标量回报由**任务精度**、**结构格式检查**与**反作弊惩罚**加权构成（Shao et al., `arXiv:2402.03300`）：

$$
\begin{aligned}
R(x, y_j) &= \lambda_{\mathrm{acc}}\, R_{\mathrm{acc}}(x, y_j) + \lambda_{\mathrm{fmt}}\, R_{\mathrm{fmt}}(y_j) - \lambda_{\mathrm{pen}}\, R_{\mathrm{pen}}(y_j), \\
R_{\mathrm{ASR}} &= \max\!\left(0,\, 1 - \mathrm{WER}(y_j, y^*)\right), \qquad
\mathrm{tIoU}\!\left([t_s, t_e], [t_s^*, t_e^*]\right) = \frac{\max\!\left(0,\, \min(t_e, t_e^*) - \max(t_s, t_s^*)\right)}{\max(t_e, t_e^*) - \min(t_s, t_s^*)}
\end{aligned}
\tag{13-4}
$$

> **符号速译**：$\lambda_{\mathrm{acc}}, \lambda_{\mathrm{fmt}}, \lambda_{\mathrm{pen}}$ 为非负权重；$R_{\mathrm{ASR}} \in [0, 1]$ 将转写词错率转化为单调递增回报；$\mathrm{tIoU} \in [0, 1]$ 为预测事件时间窗 $[t_s, t_e]$ 与真值窗 $[t_s^*, t_e^*]$ 的交并比。

在写完整 GRPO 目标前，先单独拆清 **Schulman $k_3$ 非负散度估计**。普通逐 token 近似 $-\ln(\pi_{\mathrm{ref}}/\pi_\theta)$ 单步可能出现负值、涨落很大；记比值 $x = \pi_{\mathrm{ref}}/\pi_\theta > 0$，利用对数曲线 $\ln x$ 永远弯在切线 $x - 1$ 下方的凸性不等式（$x - 1 \ge \ln x$），两者之差永不为负且仅在 $x = 1$（新旧分布重合）时归零：

$$
k_3(x) = x - \ln x - 1 \ge 0, \qquad
x \triangleq \frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})}
$$

其中 $x$ 表示参考策略与当前策略在同一步动作上的概率比，$k_3(x)$ 保证单步估计恒非负且在 $x = 1$ 处精确归零，看三点手算对比即可分明：

| 概率比 $x = \pi_{\mathrm{ref}} / \pi_\theta$ | 对数值 $\ln x$ | $k_3(x) = x - \ln x - 1$ | 几何与工程含义 |
|---:|---:|---:|---|
| `0.5`（当前概率翻倍） | `-0.6931` | **`+0.1931`** | 偏离参考，施加正向 KL 罚分 |
| **`1.0`（与参考重合）** | `0.0000` | **`0.0000`** | 精确切点，零罚分 |
| `2.0`（当前概率减半） | `+0.6931` | **`+0.3069`** | 偏离参考，同样施加正向罚分 |

现在直接沿用式 `(13-3)` 算好的组相对优势 $\hat{A}_j$（不再重复展开），把逐 token 裁剪代理与 $k_3$ KL 锚定合在一起，得到完整的 GRPO 优化目标：

$$
\begin{aligned}
\widehat{D}_{\mathrm{KL}}^{(k_3)}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)_{j,t}
&= \frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})}
 - \ln\frac{\pi_{\mathrm{ref}}(y_{j,t}\mid x, y_{j,<t})}{\pi_\theta(y_{j,t}\mid x, y_{j,<t})} - 1 \ge 0, \\
\mathcal{J}_{\mathrm{GRPO}}(\theta)
&= \mathbb{E}_{x, \{y_j\}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}\frac{1}{|y_j|}\sum_{t=1}^{|y_j|}
\left(
\min\!\Big(\rho_{j,t}(\theta)\hat{A}_j,\; \operatorname{clip}\!\left(\rho_{j,t}(\theta), 1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}\right)\hat{A}_j\Big)
- \beta_{\mathrm{KL}}\, \widehat{D}_{\mathrm{KL}}^{(k_3)}
\right)
\right]
\end{aligned}
\tag{13-5}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\rho_{j,t}(\theta)$ | 重要性比率 | 第 $j$ 条轨迹第 $t$ 步的新旧概率比 $\pi_\theta/\pi_{\mathrm{old}}$ | 正实数标量 |
| $\widehat{D}_{\mathrm{KL}}^{(k_3)}$ | 正则估计量 | 恒非负的 Schulman $k_3$ 逐 token 散度估计（比值方向 $\pi_{\mathrm{ref}}/\pi_\theta$） | 非负实数，当 $\pi_\theta = \pi_{\mathrm{ref}}$ 时为 `0` |
| $\lvert y_j\rvert $ | 轨迹长度 | 第 $j$ 条采样回复的 token 总数，用于句内归一化 | 正整数 |
| $\varepsilon_{\mathrm{clip}},\; \beta_{\mathrm{KL}}$ | 稳定超参 | 对称裁剪半宽与 KL 锚定权重 | $\varepsilon_{\mathrm{clip}} \approx 0.20$；$\beta_{\mathrm{KL}} \ge 0$ |

> **30 秒代入验算**：承接 `E13-01`（6 秒街头录音问“警笛声响起前狗叫了几声？”），设定 4 条各 3 token 轨迹、奖励 $\mathbf{r}=[1,1,0,0]$、$\varepsilon_{\mathrm{clip}}=0.20$（`20%` 上下限）与 $\beta_{\mathrm{KL}}=0.04$。均值 $\mu_R=0.5$、总体标准差 $\sigma_R=0.5$，得 $\hat{\mathbf{A}}=[+1, +1, -1, -1]$。12 个 token 中，轨迹 2 首 token 对数差 `+0.25` 对应 $\rho=e^{0.25}=\mathbf{1.284 > 1.20}$（概率拉高 `28.4%`，正优势触发上裁剪），轨迹 4 首 token 对数差 `-0.30` 对应 $\rho=e^{-0.30}=\mathbf{0.741 < 0.80}$（负优势触发下裁剪），裁剪占比精确为 $2/12 = \mathbf{16.67\%}$；整组得 $\mathcal{J}_{\mathrm{GRPO}} = \mathbf{0.053966}$、平均 $k_3 = \mathbf{0.008356}$。若四条全对（`[1,1,1,1]`），纯代理梯度范数严格归 `0.0`，保留 KL 项时 12 个 token 的逐对数概率偏导二范数仅余 `0.001474`。

| 候选轨迹 $y_j$ | 采样回复摘要 | 奖励 $r_j$ | 优势 $\hat{A}_j$ | 首步 $\Delta\ln\pi$ / 比率 $\rho$ | 裁剪决策与梯度状态 |
|---|---|---:|---:|---:|---|
| 轨迹 1 | “1.1s、2.3s 两次狗叫 → 2 声” | `1` | **`+1.0`** | `+0.10` / `1.105` | 在 `[0.8, 1.2]` 内 → 正常正向更新 |
| 轨迹 2 | “警笛前听见两声吠叫 → 2 声” | `1` | **`+1.0`** | `+0.25` / **`1.284`** | 触发上裁剪 → 代理项梯度归零 |
| 轨迹 3 | “背景太吵，猜测 3 声” | `0` | **`-1.0`** | `-0.10` / `0.905` | 在 `[0.8, 1.2]` 内 → 正常负向压制 |
| 轨迹 4 | “只有警笛没有狗叫 → 0 声” | `0` | **`-1.0`** | `-0.30` / **`0.741`** | 触发下裁剪 → 代理项梯度归零 |

<details data-pdf-mode="open-compact"><summary>推导证明：Schulman k3 无偏非负性、方差对比与 2025-2026 音频 RLVR 系统谱系</summary>

**1. Schulman $k_3$ 恒非负与泰勒展开**：固定前缀，令 $p=\pi_\theta, q=\pi_{\mathrm{ref}}$ 同支撑集，$\rho_{\mathrm{ref}}=q/p$。由不等式 $\ln\rho_{\mathrm{ref}} \le \rho_{\mathrm{ref}} - 1$ 保证 $k_3 = \rho_{\mathrm{ref}} - \ln\rho_{\mathrm{ref}} - 1 \ge 0$；因 $\mathbb{E}_p[\rho_{\mathrm{ref}}] = \sum_y q(y) = 1$，故 $\mathbb{E}_p[k_3] = D_{\mathrm{KL}}(p\|q)$（按旧策略 $\pi_{\mathrm{old}}$ 平均不满足该等式）。

令比率偏移 $\Delta_\rho = \rho_{\mathrm{ref}} - 1$（区别于奖励微项 $\delta_r$），由 $\ln(1+\Delta_\rho) = \Delta_\rho - \frac{1}{2}\Delta_\rho^2 + \frac{1}{3}\Delta_\rho^3 - \cdots$ 可见 $k_3 = \frac{1}{2}\Delta_\rho^2 + O(\Delta_\rho^3)$，一阶涨落精确抵消；普通对数比 $-\ln\rho_{\mathrm{ref}} = -\Delta_\rho + O(\Delta_\rho^2)$ 则保留一阶项。

**2. 二点参考分布方差核验**：取均匀参考 $q=(0.5, 0.5)$ 按 $p_1 p_2 (x_1 - x_2)^2$ 核算：$p_1 = 0.6$ 时，$k_3$ 方差仅 `0.00003`，远低于普通对数比 `0.03946`。但 $p_1 = 0.99$ 时 $p_2 = 0.01$ 触发 $\rho_{\mathrm{ref},2} = 50$（$k_3(50)\approx 45.09$），$k_3$ 方差跳升至 `19.95835`（普通对数比 `0.20904`）；若误按均匀旧策略平均，$k_3$ 均值达 `22.63806`，而当前真 KL 仅 `0.63715`（完整证明见[附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)）。

**3. 2025–2026 音频 RLVR 代表系统谱系**（多卡训练脚本归口 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)）：

| 方向 | 代表系统与一手出处 | 核心机制或关键实测 |
|---|---|---|
| **理解与推理** | **R1-AQA**（`2503.11197`）/ **R1-Omni**（`2503.05379`）/ **SARI**（`2504.15900`） | 客观声学问答与课程过滤（R1-AQA MMAU `64.5%`） |
| **长思考与细则** | **EchoInk-R1**（`2505.04623`）/ **Audio-Thinker**（`2508.08039`）/ **Audio-DeepThinker**（`2604.18187`）/ **AudioRubrics-7B**（`2608.02831`） | 声学长思维链与动态细则（DeepThinker MMAR `74.0%`、MMAU `78.5%`；AudioRubrics MMAU `78.00%`、MMAR `65.80%`） |
| **生成与自监督** | **GRPO for LLM-TTS** / **F5R-TTS**（`2504.02407`）/ **Hibiki-Zero**（`2602.11072`）/ **Audio-R1**（`2610.34609`） | 离散 LLM-TTS 组奖励对齐、免词级对齐实时同传、零人工标注掩码修复（Audio-R1 MMAR `70.3%`） |

</details>

音频 RLVR 在工程落地中最常遭遇两类致命病理：**零方差组坍塌**与**单指标奖励投机（Reward Hacking）**。

先看**零方差坍塌概率律与动态采样**：对二元可验证音频任务（如多选音频问答或阈值化 `tIoU >= 0.5`），设独立通过概率 $r_j \sim \mathrm{Bernoulli}(p)$。整组全为 1 的概率为 $p^G$、全为 0 的概率为 $(1-p)^G$，两者互斥，故代理梯度冻结概率与有效算力利用率为：

$$
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G,
\qquad
U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G
\tag{13-6}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $p$ | 题目难度 | 当前策略在单次采样中答对本题的通过率 | 无量纲概率，$[0, 1]$ |
| $G$ | 组规模 | 每道题并行采样的轨迹条数 | 正整数 |
| $P_{\mathrm{collapse}}$ | 坍塌率 | 整组全对或全错、失去组内排序信号的概率 | 概率，$[0, 1]$ |
| $U_{\mathrm{eff}}$ | 有效利用率 | 实际能产生非零相对优势的采样组占比 | 概率，$[0, 1]$ |

> **30 秒代入验算**：拆成两张小表分别看清“全平局空转”与“近乎平局方差放大”（`E13-01` 经 2,000 次蒙特卡洛核验，最大误差 `0.0256`）。工程解药是**动态采样过滤**（DAPO / SARI 丢弃 $\sigma_R=0$ 组）、改用平滑连续奖励或采用不除 $\sigma_R$ 的 `Dr. GRPO`（§13.2.4）。

| 题目通过率 $p$（$G = 8$） | 全平局坍塌率 $P_{\mathrm{collapse}}$ | 有效算力利用率 $U_{\mathrm{eff}}$ | 课程状态 |
|---:|---:|---:|---|
| **`0.50`（中等难度）** | **`0.78%`**（$2 \times 0.5^8$） | **`99.22%`** | 黄金学习区 |
| `0.95`（题目过易）或 `0.05`（过难） | **`66.34%`**（$0.95^8 + 0.05^8$） | **`33.66%`** | 近三分之二 Rollout 空转 |

| 近乎平局场景 | 组内原始奖励 $\mathbf{r}$ | 总体标准差 $\sigma_R$ | 放大后的极端优势 $\hat{A}$ | 工程风险 |
|---|---|---:|---:|---|
| 7 对 1 错（$G=8$） | `[1,1,1,1,1,1,1,0]` | `0.3307`（$\sqrt{7}/8$） | 错例 **`-2.646`**（$-\sqrt{7}$） | 单例负梯度过冲 |
| 4 条 WER 仅差 `0.1%` | `1 - WER = [0.960,0.959,0.960,0.960]` | `4.33e-4` | **`-1.732`** / `+0.577` | 噪声被放大成满额梯度 |

再看**单指标奖励投机（WER Reward Hacking）**。先听一幕真实业务里的听觉反差：
- 想象你在赶航班，机场广播突然用极慢的机械平调一字一顿地念道：“请——乘——坐——前——往——上——海——的——旅——客……”
- 语音识别裁判（Whisper）给这段声音打出了几乎满分的极低 WER，因为每个字之间被硬生生拉出 240 ms 停顿、连音和感情全被削平，机器听得一清二楚；
- 可真人听众只听两秒就会觉得刺耳僵硬——模型并没有学会“把话说自然”，而是钻了单一 WER 奖励的空子，靠拉长停顿与压平语调去迎合转写器（建议立刻配合下方**对比试听组 1**的两段音频切身感受这种反差）。

在学术实证上，[WaveRL（`arXiv:2612.18324v1`）](https://arxiv.org/html/2612.18324v1) 将学生语音解码为波形后交由冻结 TTS 教师重编码打分，以跨词表评估质量；实测在 500 条语音中插入 `0.5～3 s` 静音、内容不变时，教师原始似然奖励却随静音虚增，必须仅对有效预测单元取平均并配合独立盲听。为定量复现单一 WER 奖励把自然语音逼成“机械拖腔顿读”的剪刀叉，实验 `E13-02` 在二维风格空间 $\boldsymbol{\theta} = (u_c, u_d)$ 构造了**教学合成代理函数**（用于解析演示机理，非真实声学物理定律）：

$$
\begin{aligned}
\mathrm{WER}(u_c, u_d) &= 0.012 + 0.18\,\exp\!\left(-(0.85 u_c + 0.55 u_d)\right), \\
R_{\mathrm{prosody}}(u_c, u_d) &= 0.72 + 0.22\left(1 - e^{-1.1 u_c}\right) - 0.18\, u_d^{2}, \\
J_{\mathrm{proxy}}(u_c, u_d) &= w_{\mathrm{wer}}\!\left(1 - \mathrm{WER} + 0.045\ln(1 + u_d)\right) + w_{\mathrm{pro}} R_{\mathrm{prosody}} - \beta_{\mathrm{KL}}\,\frac{1}{2}\|\boldsymbol{\theta} - \boldsymbol{\theta}_0\|_2^2
\end{aligned}
\tag{13-7}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $u_c,\; u_d$ | 优化变量 | 真实吐字清晰度与机械拖腔顿读程度 | 非负实数，$u_c, u_d \ge 0$ |
| $\boldsymbol{\theta}_0$ | 参考锚点 | 冻结初始策略的风格坐标（算例取 $(0.10, 0)$） | 二维实向量 |
| $\mathrm{WER},\; R_{\mathrm{prosody}}$ | 合成代理 | 模拟词错率（拖腔也能降 WER）与模拟韵律分（拖腔按 $-u_d^2$ 急跌） | 无量纲标量 |
| $w_{\mathrm{wer}},\; w_{\mathrm{pro}},\; \beta_{\mathrm{KL}}$ | 权重超参 | 可懂度权重、韵律护栏权重与参考策略回拉强度 | 非负实数 |
| $J_{\mathrm{proxy}}$ | 教学目标 | 合成代理总收益（配套模拟自然度 $S = \operatorname{clip}(2.65 + 1.85 R_{\mathrm{prosody}} + 0.50(0.20 - \mathrm{WER}), 1, 5)$） | 实数标量 |

在 `E13-02` 的 90 步梯度上升中，单指标弱护栏组（$w_{\mathrm{pro}}=0, \beta_{\mathrm{KL}}=0.001$）把 WER 从 `17.73%` 压至 `2.87%`，却让拖腔膨胀到 `1.848`，模拟自然度分从第 9 步峰值 `4.1488` 回撤 `-0.8816` 跌至 `3.2672`；开启韵律护栏与适度 KL（$w_{\mathrm{pro}}=0.8, \beta_{\mathrm{KL}}=0.025$）后，WER 稳降至 `4.36%`，拖腔锁死在 `0.178`，模拟自然度分抬升至 **`4.4080`**。此外，式 `(13-5)` 按 $1/|y_j|$ 归一化会在负优势错句上诱发长度偏置（拉长废话摊薄每步惩罚），需配合全局有效 token 归一化或 `Dr. GRPO` 化解。

> **失效边界**：极端难度下二元可验证奖励极易全平局停滞；代理 WER 下降或模拟分升高不能单独证明真实听感改善，必须抽样做同组真人盲听与多维短板监控。

![图56 GRPO 组相对优势零方差坍塌 U 形墙与单一 WER reward hacking 剪刀叉对比](../figures/fig56_ch11_grpo_zero_variance_collapse.png)

**三步读懂图 56**：

1. **左栏看 U 形墙**：纵轴是全平局概率。当通过率 $p=0.95$、组规模 $G=8$ 时，高达 `66.3%` 的样本组失去代理项梯度。
2. **右上看 WER 收敛**：红虚线（单 WER 代理）与绿实线（复合护栏）分别降至 `2.87%` 与 `4.36%` 的模拟 WER。
3. **右下看自然度剪刀叉**：红虚线模拟分在第 9 步见顶 `4.15` 后滑落至 `3.27`；绿实线同时开启韵律权重与适度 KL，稳升至 `4.408`（单独归因须固定其中一项做单因素消融）。

**对比试听组 1：真实录音机械拖腔与自然流畅对照**。两段音频由 [`generate_ch10_audio.py`](../codes/chapters/ch10/examples/generate_ch10_audio.py) 基于同一真实中文女声 `zh_female_clean.wav` 确定性声学处理导出，共享增益 **`1.0625`**，完整诊断见 [`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)（**试听前请调低耳机音量**）：

| 试听音频链接（16 kHz 单声道，共享增益 `1.0625`） | 时长 | RMS / 峰值（dBFS） | 秒级听辨线索与声学实测 |
|---|---:|---|---|
| [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav) | `3.20 s` | `-17.371` / `-4.054` | 拖慢 `1.455×` 的机器顿读腔：4 段落在 `0.12 / 0.88 / 1.64 / 2.40 s`，硬切停顿 `240.0 ms`，经 `175 Hz` 平调声码器压平后自相关 $f_0$ 标准差 **`16.90 Hz`** |
| [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav) | `2.20 s` | `-17.017` / `-1.412` | 连续流畅的真实中文女声对照（标称自然停顿 `60.0 ms`），保留自然起伏语调，自相关 $f_0$ 标准差 **`54.69 Hz`** |

<a name="sec-13-2-2"></a>

### 13.2.2 GSPO 序列级重要性比率与 MoE 路由稳定（式 `13-8`、`13-9`）

当全模态主干从稠密 7B 迈向稀疏混合专家架构（如 `Qwen3-Omni-30B-A3B`，48 层、128 专家每次激活 Top-8）时，token 级 GRPO 会触发**专家路由抖动方差爆炸**：哪怕门控权重仅微调万分之一，边界 token 也可能突然从专家 A 跳槽到专家 B，令单步对数概率瞬变 $\pm 1.5$ 以上、token 比率 $\rho_{j,t}$ 飙升至数十倍。**组序列策略优化（GSPO，Zheng et al., `arXiv:2507.18071`）** 改用整句长度归一化的**序列级几何平均比率 $s_j(\theta)$**，把孤立路由跳变在句内平均抹平：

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
\tag{13-8}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $s_j(\theta)$ | 序列比率 | 第 $j$ 条完整回复逐 token 比率的几何均值 | 正实数，同策略时等于 $1$ |
| $\lvert y_j\rvert $ | 序列长度 | 用于把整句联合似然比拉回 token 尺度的开方次数 | 正整数 |
| $\varepsilon_{\mathrm{GSPO}}$ | 序列裁剪半宽 | 远窄于 token 级裁剪的信任域阈值（量级约 $O(1/L)$） | 正实数，长句典型取 $4\times 10^{-4}$ |
| $\hat{A}_j$ | 组相对优势 | 同式 `(13-3)` 计算的第 $j$ 条轨迹优势 | 无量纲标量 |

**为什么必须用几何平均而非算术平均？（杀手锏对比）** 假设一句语音里相邻两步因 MoE 专家跳槽出现一对正负抵消的对数偏移 $\Delta\ln\pi = (+1.50, -1.50)$，对应两个 token 比率为 $e^{+1.50} = \mathbf{4.4817}$ 与 $e^{-1.50} = \mathbf{0.2231}$。若取普通算术平均，结果高达 $(4.4817 + 0.2231)/2 = \mathbf{2.3524}$——高尖峰丝毫没被负偏移抵消，反把整句权重拉爆；而取**几何平均**得 $\sqrt{4.4817 \times 0.2231} = e^{(+1.50 - 1.50)/2} = \mathbf{1.0000}$，正负路由跳变在指数内精确抵消！

对未触发裁剪的序列 $j$ 施加一行指数链式求导——记 $u_j(\theta) = \frac{1}{|y_j|}\sum_t (\ln\pi_\theta - \ln\pi_{\mathrm{old}})$，因为 $\pi_{\mathrm{old}}$ 冻结求导为零，由 $\nabla_\theta e^{u_j(\theta)} = e^{u_j(\theta)}\nabla_\theta u_j(\theta)$ 即可把单一序列标量 $s_j(\theta)$ 完整提到求和号之外，让整句所有 token 共享一致权重：

$$
\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}(\theta)
= s_j(\theta)\, \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta\!\left(y_{j,t}\mid x, y_{j,<t}\right)
\tag{13-9}
$$

> **符号速译**：$\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}$ 为第 $j$ 条未裁剪轨迹的参数梯度；句内每个位置 $t$ 仅以相同权重 $s_j(\theta)\hat{A}_j/|y_j|$ 累加对数似然梯度 $\nabla_\theta \ln\pi_\theta$，彻底消除负优势下的单 token 比率无裁剪放大。

| 对比维度 | Token 级 GRPO（式 `13-5`） | 序列级 GSPO（式 `13-8`～`13-9`） |
|---|---|---|
| 重要性比率粒度 | 逐 token 独立比率 $\rho_{j,t}$ | 整句几何平均 $s_j = (\prod_t \rho_{j,t})^{1/\lvert y_j\rvert}$ |
| `+1.50 / -1.50` 跳变平均 | 算术平均 **`2.3524`**（尖峰未消） | 几何平均 **`1.0000`**（精确抵消） |
| 句内各步梯度权重 | 随 $\rho_{j,t}$ 剧烈波动，负优势下可放大 `63×` | 整句共享统一标量 $s_j(\theta)\hat{A}_j/\lvert y_j\rvert$ |
| 裁剪阈值与最适架构 | $\varepsilon_{\mathrm{clip}} \approx 0.20$，适配稠密模型 | $\varepsilon_{\mathrm{GSPO}} \approx 4\times 10^{-4}$（$O(1/L)$），专为稀疏 MoE 护航 |

> **30 秒代入验算**：① **5-token 路由跳变手算**：设 2 条 5-token 回复受 MoE 边界切换影响，对数概率差为 $\Delta\ln\pi_1 = (+1.50, -1.50, +0.0005, 0, 0)$ 与 $\Delta\ln\pi_2 = (-1.10, +1.10, -0.0005, 0, 0)$。按 token 级 GRPO，第 1 句首 token 比率飙至 $\rho_{1,1}=e^{1.50}\approx \mathbf{4.4817}$，若 $\hat{A}_1=-1$ 则 $\min$ 选中未裁剪分支，把单步负梯度放大 **`4.48×`**；改按 GSPO，整句平均对数差仅 $+0.0001$，序列比率 $s_1 = e^{0.0001} \approx \mathbf{1.0001}$。② **`E13-03` 稀疏 MoE 仿真（$G=8, L=128$，10% 翻转标准差 `1.15`）**：GRPO token 比率标准差高达 **`0.9761`**、极端尖峰冲至 **`63.69`**（负优势下未裁剪放大达 **`63.69×`**，裁剪占比 `4.31%`）；GSPO 将序列比率标准差压缩 **`32.8×`** 至 **`0.029723`**、峰值驯服至 **`1.120405`**（在 $\varepsilon_{\mathrm{GSPO}}=4\times 10^{-4}$ 下 `55.94%` 序列触发裁剪）。

<details data-pdf-mode="open-compact"><summary>推导证明：128 步路由扰动标度律、序列裁剪尺度 O(1/L) 与单步退化检验（E13-03）</summary>

将每步路由跳变视作独立零均值扰动（10% 概率触发、标准差 `1.15`），$L=128$ 步期望触发 `12.8` 次，对数差之和标准差为 $\sqrt{12.8}\times 1.15 \approx 4.11$，取每步算术平均后降至 $4.11/128 \approx \mathbf{0.032}$（按 $1/\sqrt{L}$ 标度律，当 $L$ 增至四倍即 `512` 时，`E13-03` 实测标准差进一步减半至 `0.014817`）。

为何 $\varepsilon_{\mathrm{GSPO}}$ 须远小于 `0.20`？对长度 $L=500$ 的音频回复，每 token 对数概率若均增加 `0.001`，整句联合似然比已达 $e^{0.5}\approx 1.65$，而其 500 次方根 $s_j = e^{0.001}\approx 1.001$；若仍用 `0.20`，端点 $s_j=1.2$ 对应的整句联合似然比会膨胀至 $1.2^{500} \approx e^{91.16}$。令 $\varepsilon_{\mathrm{GSPO}} = O(1/L)$ 方可将端点联合似然比锁在常数量级（详见[附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)）。单步退化检验：当 $L=1$ 时 $s_j = \rho_{j,1}$，若奖励 `[1, 0]`、比率 `[1.1, 1.0]` 且去掉 KL，GRPO（$\varepsilon=0.2$）得目标 `(1.1-1)/2 = 0.05`，GSPO（$\varepsilon=0.0004$）得 `(1.0004-1)/2 = 0.0002`；仅当两者裁剪宽度与优势口径一致时，单步目标严格相等。

</details>

> **失效边界**：GSPO 依赖路由跳变正负近似抵消的统计假设；若整句持续发生同向路由漂移，序列平均对数差依然可能超界，且不同序列长度共享固定 $\varepsilon_{\mathrm{GSPO}}$ 时，整句联合比率对应的裁剪严格度会随长度变化，须同步监控长度分布。

![图151 MoE 音频强化学习稳定性对比：Token 级 GRPO 路由尖峰 vs 序列级 GSPO 几何均值平滑](../figures/fig151_concept_grpo_vs_gspo_moe_routing.png)

**三步读懂图 151**：

1. **看左栏 `(a)` 顶部专家切换轨迹**：新旧策略在 8 个音频 token 中仅 `y3`（`E2→E7`）与 `y6`（`E4→E7`）两处边界发生专家跳槽。
2. **盯住左栏 `(a)` 下方比率柱状图**：仅两次跳槽便让 token 级 GRPO 在 `y3`、`y6` 耸起 `3.28!` 与 `3.22!` 红色尖峰，远超裁剪带撕裂句内权重。
3. **对照右栏 `(b)` 几何平均**：8 步几何平均压缩至约 `1.14`，落在示意带 `[0.8, 1.2]` 内；若切换为实测窄阈值 `0.0004` 则会越界，最终是否截断取决于优势符号。

**对比试听组 2：真实录音帧级抖动、三连重复与平滑对照**（基于真实英文生动语音 `en_expressive_fast.wav` 确定性处理，共享导出增益 **`0.844665`**，见 [`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)；**试听前请调低音量**；文件名用于提示机制对照，并非训练两套策略的真实采样）：

| 试听音频链接（16 kHz 单声道，共享增益 `0.844665`） | 时长 | RMS / 峰值（dBFS） | 秒级听辨线索与声学实测 |
|---|---:|---|---|
| [ch10_grpo_collapse_high_temp_jitter.wav](../codes/chapters/ch10/audio/ch10_grpo_collapse_high_temp_jitter.wav) | `2.56 s` | `-18.348` / `-1.412` | 叠加 `40 ms` 帧级音高/语速颤振、`15.5 Hz` 振幅抖动及 `0.86–1.06 s`、`1.62–1.82 s` 两处 `64 ms` 三连重复（自相关帧间 $f_0$ 跳变 RMS **`105.04 Hz`**） |
| [ch10_gspo_aligned_smooth_speech.wav](../codes/chapters/ch10/audio/ch10_gspo_aligned_smooth_speech.wav) | `2.56 s` | `-18.172` / `-3.405` | 原始平滑真实英语对照（因快语速清浊音切换，同口径自相关帧间跳变 RMS 为 **`99.89 Hz`**，比值 `1.05×`），听辨重点在两处时间窗的连续发声与颤振/卡顿反差 |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?embed=1" data-sim-title="Lab 5 互动微模拟器：GRPO/GSPO、DiffRO 温度权衡与 WER 韵律对齐">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 5 GRPO/GSPO、DiffRO 与 WER 韵律对齐实验室
      <span class="sim-embed-sub">按三步剧本联动 §13.2.1–§13.2.3：亲手听辨 WER 投机平调、触发 GRPO 零方差坍塌、对比 GSPO 路由平滑与 DiffRO 温度甜蜜点</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 5 三步实操剧本（紧扣 §13.2.1–§13.2.3）**：
> 1. **体验 WER 投机平调**：展开 Lab 5 后点击快捷触发器 **`反例 B：WER Reward Hacking 机器人平调`**（自动切 Tab 1），先听“自然表现力参考音”，再切到当前策略音，亲耳感受关闭韵律护栏后退化成 `142 Hz` 机器人平调的反差；
> 2. **触发零方差坍塌与 MoE 对比**：点击 **`反例 A：全相同奖励组 GRPO 零方差坍塌`**（自动切 Tab 2），观察同组全对/全错时优势与纯代理梯度同时归零，再切 Tab 3 对比 MoE 路由跳变下 GRPO 尖峰与 GSPO 几何均值平滑；
> 3. **锁定 DiffRO 温度甜蜜点**：读完下一节 §13.2.3 后切到 **Tab 4**，将 Gumbel 温度 $T_g$ 从 `0.1` 拖至 `1.0` 再到 `4.0`，实时验证图 57 的剪刀叉与 `T_g ∈ [0.5, 1.0]` 作业甜点。

<a name="sec-13-2-3"></a>

### 13.2.3 DiffRO 直通 Gumbel-Softmax 可微 token 奖励优化（式 `13-10`、`13-11`）

在神经编解码器 TTS（如 `CosyVoice 3`，`2505.17589`，25 Hz 6,561 码表 FSQ）中，传统在线 RL 每次采样都须先解码回 `24 kHz` 声波再送入外部 Whisper 打分，吞吐极低且离散采样高方差。**可微奖励优化（DiffRO，Gao et al., `arXiv:2507.05911`）** 直接在离散语音 token 空间冻结一个多任务奖励器（MTR，同步评估 ASR / SER / SQA / 说话人属性），并用 **Gumbel-Softmax 直通估计器（ST）** 打通前向硬采样与反向软梯度的分身通道。

为何要加 **Gumbel 噪声 $g_{t,v}$**？如果直接对对数几率 $\mathbf{z}_t$ 取 `argmax`，模型每次都死板挑最高分那个词、毫无随机探索；数学上给每个词表项加上独立标准 Gumbel 噪声 $g_{t,v} = -\ln(-\ln u_{t,v})$ 再取 `argmax`，各词胜出的概率不多不少恰好等于原始 $\operatorname{softmax}(\mathbf{z}_t)$——从而把不可微的“随机抽奖”巧变成了“加噪声后取最大”：

$$
\tilde{y}_{t,v} = \frac{\exp\!\left((z_{t,v} + g_{t,v}) / T_g\right)}{\sum_{v'=1}^{V}\exp\!\left((z_{t,v'} + g_{t,v'}) / T_g\right)},
\qquad
\hat{\mathbf{y}}_t^{\mathrm{ST}} = \operatorname{one\_hot}\!\left(\arg\max_v \tilde{y}_{t,v}\right) + \tilde{\mathbf{y}}_t - \operatorname{sg}\!\left(\tilde{\mathbf{y}}_t\right)
\tag{13-10}
$$

> **直通估计器（STE）两行分身拆解**：
>
> - **前向值（算损失时）**：$\tilde{\mathbf{y}}_t$ 与 $-\operatorname{sg}(\tilde{\mathbf{y}}_t)$ 数值精确抵消为 $\mathbf{0}$，送进冻结 MTR 的是纯硬独热向量 $\operatorname{one\_hot}(\arg\max_v \tilde{y}_{t,v})$，避免软向量导致 MTR 输入失真；
> - **反向导数（传梯度时）**：$\operatorname{one\_hot}(\cdot)$ 与 $\operatorname{sg}(\tilde{\mathbf{y}}_t)$ 的梯度均为 `0`，唯一活着的只有 $+\tilde{\mathbf{y}}_t$，于是上游梯度完好无损地借道软 Softmax 雅可比回传给 $\mathbf{z}_t$。

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{z}_t \in \mathbb{R}^V$ | 策略输出 | 第 $t$ 步 TTS 语言模型输出的离散语音词表对数几率 | $V$ 维实向量（如 `6,561` 维） |
| $g_{t,v}$ | 随机噪声 | 由 $u_{t,v}\sim\mathcal{U}(0,1)$ 变换的标准 Gumbel 噪声 $-\ln(-\ln u_{t,v})$ | 实数标量，各词表项独立同分布 |
| $T_g$ | 松弛温度 | 控制软分布尖锐度与偏差-方差权衡的 Gumbel 温度 | 正实数，工程甜蜜带 `0.5～1.0` |
| $\tilde{\mathbf{y}}_t,\; \hat{\mathbf{y}}_t^{\mathrm{ST}}$ | 软/直通分布 | 软松弛概率向量与前向硬独热、反向沿 $\tilde{\mathbf{y}}_t$ 反传的直通向量 | 概率向量（和为 `1`）与独热顶点 |
| $\operatorname{sg}(\cdot)$ | 算子 | 停止梯度算子，使前向 $\tilde{\mathbf{y}}_t - \tilde{\mathbf{y}}_t = \mathbf{0}$、反向保留 $\nabla\tilde{\mathbf{y}}_t$ | 恒等前向、零导数反向 |

将可微查表嵌入 $\tilde{\mathbf{e}}_t = (\hat{\mathbf{y}}_t^{\mathrm{ST}})^\top \mathbf{E}_{\mathrm{MTR}}$ 送入冻结 MTR 计算多任务损失并叠加参考 KL 锚定，利用带温度 Softmax 雅可比 $\frac{\partial \tilde{y}_{t,v}}{\partial z_{t,k}} = \frac{1}{T_g}\tilde{y}_{t,k}(\mathbb{I}[v=k] - \tilde{y}_{t,v})$ 可解析导出对数几率梯度：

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
\tag{13-11}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tilde{\mathbf{e}}_{1:T},\; \mathbf{E}_{\mathrm{MTR}}$ | 查表嵌入 | 经直通向量查表得到的冻结 MTR 输入嵌入序列与词表矩阵 | 实矩阵 $\mathbb{R}^{T\times D}$ 与 $\mathbb{R}^{V\times D}$ |
| $w_k,\; \mathcal{L}_k$ | 多任务项 | ASR / SER / SQA / 说话人四类感知损失及其权重 | 非负标量权重与损失值 |
| $U,\; Y,\; \mathrm{attr}$ | 输入输出 | 离散语音 token 序列、输入文本与目标情绪/音色属性 | 离散序列与属性标签 |
| $\beta_{\mathrm{KL}},\; \pi_{\mathrm{ref}}$ | 防漂移项 | KL 正则权重与冻结参考 TTS 策略 | $\beta_{\mathrm{KL}} \ge 0$ |
| $\bar{g}_t = \sum_v \tilde{y}_{t,v}\frac{\partial\mathcal{L}_{\mathrm{MTR}}}{\partial\tilde{y}_{t,v}}$ | 去中心化基线 | 按当前软概率加权的全词表平均上游梯度 | 实标量（使 $\sum_k \frac{\partial\mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} \equiv 0$） |

**去中心化人话**：第二行括号里用每个词的上游损失导数减去全词表软加权均值 $\bar{g}_t$——意思是“某个词的损失比全词表平均线更低，就得到负梯度在梯度下降里被推高；比平均线高，就被压低”，且全部词的梯度之和恒等于 `0`（平移不变）。

> **30 秒代入验算**：下表用 2-token 玩具例（$V=2, T_g=1.0$，软均值 $\bar{g} = 0.7311\times 0.2 + 0.2689\times 1.0 = \mathbf{0.4152}$）手算前反向全过程；在 `E13-04` 6 词表核验（350 次抽样，REINFORCE 方差 `0.51733`）中，$T_g=0.8$ 软分支解析梯度与有限差分误差仅 **`1.03e-10`**，$T_g=1.0$ 甜蜜点纯软/ST 分别降噪 **`5.11×` / `1.31×`**，余弦相似度 **`0.9707`**：

| 词表项 $k$（$T_g=1.0, \bar{g}=0.4152$） | 对数几率 $z_k$ + 噪声 $g_k$ | 软概率 $\tilde{y}_k$ / 前向硬选 | MTR 上游导数 | 最终梯度 $\partial\mathcal{L}/\partial z_k$ |
|---|---:|---:|---:|---:|
| **Token 1（更优音素）** | `0.8 + 0.4 = 1.2` | `0.7311` / **`1`** | `0.2`（低于均值） | **`-0.1573`**（下降时推高 $z_1$） |
| Token 2（次优音素） | `0.2 + 0.0 = 0.2` | `0.2689` / `0` | `1.0`（高于均值） | **`+0.1573`**（下降时压低 $z_2$） |

<details data-pdf-mode="open-compact"><summary>推导证明：Gumbel-Max 累积分布函数积分与高低温偏差-方差极限</summary>

对 $u \sim \mathcal{U}(0,1)$，变换 $g = -\ln(-\ln u)$ 的累积分布函数为 $F(g)=\Pr(u \le e^{-e^{-g}})=\exp(-e^{-g})$。对独立噪声计算事件 $z_k + g_k > \max_{v\ne k}(z_v + g_v)$ 的积分 $\int_{-\infty}^{\infty} e^{-(x-z_k)}\exp(-\sum_v e^{-(x-z_v)})\,dx$，作变量代换 $s = e^{-x}\sum_v e^{z_v}$ 算出精确概率 $\operatorname{softmax}(\mathbf{z})_k$。

温度 $T_g$ 掌控经典的偏差-方差剪刀叉（详见[附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)与 Shekhovtsov, `arXiv:2110.03549v2` 命题 5）：**低温极限 $T_g\to 0^+$** 下，多数样本接近独热使雅可比趋零，但当两项加噪分差落入 $O(T_g)$ 邻域时（概率 $O(T_g)$），梯度平方达 $O(1/T_g^2)$，相乘仍产生 $O(1/T_g)$ 的方差发散；**高温极限 $T_g\to\infty$** 下软分布趋于均匀，雅可比与梯度幅值萎缩，偏差随温度单调增大。

</details>

| Gumbel 温度 $T_g$（`E13-04`） | 软分支方差（较 REINFORCE） | 直通方差（较 REINFORCE） | 直通梯度 $L_2$ 偏差 | 与真梯度余弦相似度 |
|---:|---:|---:|---:|---:|
| `0.1`（过冷，方差爆炸） | `5.70041`（`0.09×`） | `12.08028`（`0.04×`） | `0.17856` | `0.9805` |
| `0.3` | `1.20492`（`0.43×`） | `2.95751`（`0.17×`） | `0.10326` | `0.9821` |
| `0.5` | `0.49626`（`1.04×`） | `1.36836`（`0.38×`） | `0.12416` | `0.9794` |
| **`1.0`（甜蜜区间）** | **`0.10128`（`5.11×`）** | **`0.39613`（`1.31×`）** | **`0.24030`** | **`0.9707`** |
| `2.0` | `0.01171`（`44.20×`） | `0.08699`（`5.95×`） | `0.37528` | `0.9558` |
| `4.0`（过热，偏差增大） | `0.00089`（`583.95×`） | `0.01654`（`31.28×`） | `0.46020` | `0.9422` |

实测收益方面，原论文 `arXiv:2507.05911` Table 2 报告 DiffRO 在 `CosyVoice 2.0-SFT` 上将英文 `seed-tts-eval` WER 由 `4.26%`（经 `+DPO` 为 `3.28%`）进一步压低至 `+DiffRO-ASR` 的 **`2.57%`**，在基座模型上达 `zh 0.78% / en 1.89%`，同时省去了波形级声码器与外部 ASR 打分瓶颈。

> **失效边界**：当 $T_g$ 过低（如 `0.1`）时，ST 方差可达 REINFORCE 基线的 `23×` 以上；此外冻结 MTR 仅看离散 token，对未见说话人或语种若出现 token 奖励升高而解码波形盲听下降，须抽查流匹配与声码器还原失真。

![图57 DiffRO 温度权衡（前向离散度与反向直通方差）及音频原生离散直通与流匹配/扩散 RL 三路线对比](../figures/fig57_ch11_diffro_gumbel_temp.png)

**三步读懂图 57**：

1. **左栏 `(a)` 盯住剪刀权衡与基线红线**：绿实线为反向直通 ST 方差、蓝虚线为纯软分支方差、红虚线为 REINFORCE 基线（`0.517`），右轴棕点划线为前向软分布离散度 `1 - H/lnK`（随 $T_g$ 升高单调下降至 `0.03`）。低温 $T_g = 0.1$ 时前向最贴近独热，但 ST 方差反超基线达 `23×`；高温 $T_g = 4.0$ 方差虽低，前向却过度松弛失真。
2. **锁定 $T_g = 1.0$ 作业甜点**：进入 $T_g \in [0.5, 1.0]$ 淡绿带并于 $T_g = 1.0$ 处，ST 与纯软分支双双落到 REINFORCE 红线以下，相对基线方差压缩倍率依次为 `1.31×` 与 `5.11×`，且方向余弦保持 `0.971`；精确复算请跑 `E13-04`，[Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 用于实时观察温度趋势。
3. **右栏 `(b)` 纵览音频原生三路线演进**：三张卡片自上而下依次对比 **`DiffRO`**（CosyVoice 3 离散 token 直通，跳过声码器但受限于离散词表）、**`FlowTTS-GRPO`**（Interspeech 2026，确定性 Flow ODE 改写为等价 SDE 接组优势，可直连不可微 WER / `SIM-o` 但多步开销高且强噪易损高频）与 **`DiffusionNFT`**（ICLR 2026 Oral，在前向加噪速度场 $v_\theta$ 上按正负奖励直接微调，免反向 ODE 展开、保高频且兼容少步蒸馏，依赖奖励排序护栏）。

<a name="sec-13-2-4"></a>

### 13.2.4 策略门控升级（DAPO / Dr. GRPO / SAPO / CISPO）与音频原生流匹配 RL

2025～2026 年的在线音频强化学习沿两条主轴持续演进：一是对原版 GRPO 式 `(13-5)` 实施精准单旋钮修正（同时支撑 **GRPO for LLM-TTS** 等离散自回归语音合成任务）；二是确立面向连续流匹配与扩散 TTS 的两条**音频原生强化学习路线（`FlowTTS-GRPO` 与 `DiffusionNFT`）**。

**一、GRPO 家族四大修正（`DAPO` / `Dr. GRPO` / `SAPO` / `CISPO`）**

下表直接标出四套算法相对于原版 GRPO 式 `(13-5)` 的最小代数改动（注意 SAPO 软门控温度记为 $\tau_{\mathrm{sapo}}$，与连续流时间 $\tau \in [0, 1]$ 严格区分）：

| 算法与出处 | 相对 GRPO 式 `(13-5)` 的精准改动项 | 解决的音频 RL 病灶 | 工程要点 |
|---|---|---|---|
| **DAPO**（`2503.14476`） | 非对称裁剪 $[1-\varepsilon_l, 1+\varepsilon_h]$（`0.20 / 0.28`）+ 置 $\beta_{\mathrm{KL}}=0$ + 动态丢弃 $\sigma_R=0$ 组 + 全局 token 聚合 | 探索熵坍缩、全平局空转、长错句惩罚稀释 | 放宽上界鼓励探索；开放语音 Talker 仍需保留韵律护栏 |
| **Dr. GRPO**（`2503.20783`） | $1/\lvert y_j\rvert $ 改为固定 $1/L_{\max}$；删去分母 $\sigma_R$，纯中心化 $A_j = r_j - \mu_R$ | 长错句“凑废话”摊薄负罚；近乎平局噪声放大 | 消除长度偏置与微小 WER 抖动导致的梯度过冲 |
| **SAPO**（`2511.20347`） | 以温度可控连续软门控 $g_{\tau_{\mathrm{sapo}}}(\rho_{j,t})$ 取代硬截断 $\operatorname{clip}(\cdot)$ | 稀疏 MoE 比率抖动触发硬裁剪零梯度死区 | 离群比率梯度平滑衰减而非骤断归零 |
| **CISPO**（`2506.13585`） | 置 $\beta_{\mathrm{KL}}=0$，改为 $\operatorname{sg}(\operatorname{clip}(\rho_{j,t}, 1-\varepsilon_l, 1+\varepsilon_h)) \cdot \hat{A}_j \ln\pi_\theta$ | 硬裁剪常数分支截断关键纠错 token 梯度 | 比率权重封顶但始终保留 $\nabla_\theta \ln\pi_\theta$ 更新通道 |

在 `DAPO`（§2.3 式 `8`）与 `CISPO`（§3.1 式 `4`）的长思维链 RLVR 中显式设 $\beta_{\mathrm{KL}} = 0$，可解除参考策略束缚并省去一次参考前向；但在开放语音生成（如 **GRPO for LLM-TTS**）场景下，若缺乏独立韵律与音质护栏，仍须保留温和 $\beta_{\mathrm{KL}} > 0$（见 `E13-02`）以防机械拖腔与音色漂移。

**SAPO 软门控与 CISPO 4 列手算对照**：SAPO 把硬截断换成光滑钟形软门控 $g_{\tau_{\mathrm{sapo}}}(\rho) = \frac{4}{\tau_{\mathrm{sapo}}}\sigma\bigl(\tau_{\mathrm{sapo}}(\rho - 1)\bigr)$，求导后的有效梯度权重 $\psi_{\mathrm{SAPO}}(\rho) = 4\sigma\bigl(\tau_{\mathrm{sapo}}(\rho - 1)\bigr)\bigl(1 - \sigma(\tau_{\mathrm{sapo}}(\rho - 1))\bigr)$。为何前面要乘 `4`？因为 Sigmoid 在中心点 $\rho = 1$ 处满足 $\sigma(0)(1-\sigma(0)) = 0.5 \times 0.5 = 0.25$，乘上 **`4`** 恰好把无偏离处的梯度权重归一化为 **`1.000`**，向两侧平滑衰减却永不归零。

CISPO 则给裁剪后的比率包上停梯度 $\operatorname{sg}(\operatorname{clip}(\rho))$，像装了一枚“只给权重封顶、不掐断导数通道”的安全阀，保证关键纠错 token 始终能更新。下表用 $\tau_{\mathrm{sapo}} = 4.0$、正优势 $\hat{A} > 0$ 在 3 个比率点直接手算对比四套门控的有效梯度权重：

| 重要性比率 $\rho$（$\hat{A}>0$） | GRPO（$\varepsilon=0.20$） | DAPO（$\varepsilon_h=0.28$） | SAPO（$\tau_{\mathrm{sapo}}=4$，乘 `4` 归一） | CISPO（$\varepsilon_h=0.28$，停梯度） |
|---:|---:|---:|---:|---:|
| **`1.00`**（同策略中心） | `1.000` | `1.000` | **`1.000`**（$4\times 0.5\times 0.5$） | `1.000` |
| **`1.25`**（轻度越 GRPO 界） | **`0.000`**（硬截断死区） | `1.250`（放宽上界保留） | **`0.786`**（平滑衰减） | `1.250`（正常放行） |
| **`1.50`**（远超双上界） | **`0.000`**（死区） | **`0.000`**（硬截断） | **`0.420`**（图 158 网格读 `0.422`，不断流） | **`1.280`**（封顶但保留 $\nabla\ln\pi_\theta$） |

![图158 GRPO、DAPO、SAPO 与 CISPO 梯度门控曲线及 Dr. GRPO 消除长错句惩罚稀释对比](../figures/fig158_ch10_rl_gate_dapo_sapo_cispo.png)

**三步读懂图 158**：

1. **先认清两子图坐标轴与四条色线**：左栏 `(a)` 横轴为新旧策略比率 $\rho = \pi_\theta / \pi_{\mathrm{old}}$、纵轴为有效梯度权重；红线（GRPO）、橙虚线（DAPO）、青实线（SAPO，$\tau_{\mathrm{sapo}}=4$）与紫线（CISPO）在 $\rho = 1.20 / 1.28$ 处清晰分叉——GRPO 与 DAPO 骤降归零，SAPO 在 $\rho=1.5$ 仍保留 `0.422`（解析精确值 `0.420`）平滑衰减权重，CISPO 则将权重封顶于 `1.28` 并保留 $\nabla\ln\pi_\theta$。
2. **右栏 `(b)` 看错句长度轴与单步负罚纵轴**：横轴为错答回复长度（`40`～`400` token）、纵轴为单 token 有效负罚强度；红线（原版 GRPO 逐句除长度）单步负罚被稀释 `10×`，而绿线（Dr. GRPO 用固定 $1/L_{\max}=1/200$）拉成水平直线，彻底堵死“凑废话摊薄扣分”漏洞。
3. **结合任务选门控**：稀疏 MoE 长推理优先 `GSPO + SAPO/CISPO`；离散 `GRPO for LLM-TTS` 重点防范单指标拖腔与长度偏置，优先配 `Dr. GRPO` 与多维奖励。

**二、音频原生连续流匹配与扩散 RL 两条路线：`FlowTTS-GRPO` 与 `DiffusionNFT`**

[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2) 的 OT-CFM 语音合成走的是确定性常微分方程（ODE）：给定初始噪声，去噪路径唯一确定，条件转移退化为无宽度的狄拉克尖峰，无法计算步级对数似然。2026 年面向连续流匹配语音合成的主流方法已收敛为两套**音频原生路线**（承接第 5 章 §5.5 与 `E05-18` 四维奖励接口，几何全景与跨卡显存布局见 §13.3.4 图 13-SVG-2）。

> **时间轴方向醒目约定**：下述两套路线均采用逆向去噪时间轴 **$\tau = 1 \to 0$**（$\tau = 1$ 为标准高斯纯噪声起点，$\tau = 0$ 为清晰语音终点，插值 $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau\boldsymbol{\epsilon}$）。

**小块 (A)：`FlowTTS-GRPO` 反向 SDE 撒噪探索（`arXiv:2606.23190`，Interspeech 2026）**。先用一句生活比喻打通核心——**铁轨火车 vs. 晃动飞船**：确定性 ODE 像焊死在铁轨上的火车，起点一定、每一步下一站坐标完全写死，你无法问“走这条轨的概率是多少”；`FlowTTS-GRPO` 相当于把铁轨换成带可控高斯气流的“晃动飞船”，每步在速度场上叠加可控高斯抖动 $\sigma_\tau d\bar{\mathbf{w}}_\tau$，于是下一步落点变成一团有明确均值 $\boldsymbol{\mu}_\theta$ 和方差 $\sigma_\tau^2\Delta\tau$ 的高斯云，自然变出了可求导的步级对数似然 $\ln \pi_\theta$，得以直接接上外部不可微 WER / `SIM-o` 组优势（反向 SDE 的边际得分与 Tweedie 完整推导见下方折叠证明，主文直接看最终转移均值与对数似然式）：

$$
\begin{aligned}
d\mathbf{x}_\tau &= \left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \frac{\sigma_\tau^2}{2}\,\nabla_{\mathbf{x}_\tau}\ln p_\tau(\mathbf{x}_\tau)\right]d\tau + \sigma_\tau\, d\bar{\mathbf{w}}_\tau, \\
\boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau) &= \mathbf{x}_\tau - \left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) + \frac{\sigma_\tau^2}{2\tau}\bigl(\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)\bigr)\right]\Delta\tau, \\
\ln \pi_\theta(\mathbf{x}_{\tau-\Delta\tau} \mid \mathbf{x}_\tau)
&= -\frac{\|\mathbf{x}_{\tau-\Delta\tau} - \boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau)\|_2^2}{2\sigma_\tau^2 \Delta\tau} + \mathrm{const}
\end{aligned}
\tag{13-11a}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tau,\; \Delta\tau$ | 流时间与步长 | 逆向去噪时间轴（$\tau=1$ 噪声至 $\tau=0$ 语音）与单步跨度 | $\tau \in (0, 1)$；$\Delta\tau > 0$ |
| $\mathbf{x}_\tau,\; \mathbf{v}_\theta$ | 状态与速度 | $\tau$ 时刻加噪语音潜变量与策略预测速度场 | 同梅尔谱/潜变量形状 $\mathbb{R}^{D\times L}$ |
| $\nabla_{\mathbf{x}_\tau}\ln p_\tau$ | 边际得分 | 指向高概率语音流形的对数密度梯度（Tweedie 闭式推导见折叠） | 同 $\mathbf{x}_\tau$ 形状 |
| $\sigma_\tau,\; d\bar{\mathbf{w}}_\tau,\; \boldsymbol{\mu}_\theta$ | 扩散与均值 | 探索噪声强度、反向维纳增量与单步高斯转移均值 | $\sigma_\tau > 0$；方差 $\sigma_\tau^2\Delta\tau$ |

> **30 秒手算表（`FlowTTS-GRPO` 一维步级比率）**：设 $\tau=0.5, \Delta\tau=0.1, \sigma_\tau=0.2, x_\tau=1.0$，采样点 $x_{\tau-\Delta\tau}=0.88$，得分系数 $\sigma_\tau^2/(2\tau)=0.04$、步方差 $\sigma_\tau^2\Delta\tau=0.0040$，直接代入上方 $\boldsymbol{\mu}_\theta$ 式得 $\ln\rho = -[(0.88-0.9042)^2-(0.88-0.9144)^2]/(2\times 0.0040) = \mathbf{+0.0747}$，比率 $\rho = e^{0.0747} = \mathbf{1.0776}$：

| 策略快照 | 预测速度 $v$ | 单步均值 $\mu = 1 - [v + 0.04(1 + 0.5v)]\times 0.1$ | 距采样点 `0.88` 平方差 | 步级 GRPO 比率 $\rho$ |
|---|---:|---:|---:|---:|
| 旧策略 $\mathbf{v}_{\mathrm{old}}$ | `0.8` | **`0.9144`** | `0.001183` | 基准 `1.0000` |
| 新策略 $\mathbf{v}_\theta$ | `0.9` | **`0.9042`**（更靠近 `0.88`） | `0.000586` | **`1.0776`**（概率抬升） |

**小块 (B)：`DiffusionNFT` 前向正拉负推微调（`arXiv:2509.16117`，ICLR 2026 Oral）**。彻底跳过反向 SDE 撒噪，直接留在**前向流匹配速度监督目标**上，用奖励 $r_j \in [0, 1]$ 对正例速度 $\mathbf{v}_\theta^+$ 与负例速度 $\mathbf{v}_\theta^-$ 加权微调（天然保留高频擦音且直接兼容少步蒸馏）：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{NFT}}(\theta)
&= \mathbb{E}_{\tau,\, \mathbf{x}_0,\, \boldsymbol{\epsilon}}\!\left[
r_j\,\|\mathbf{v}_\theta^{+}(\mathbf{x}_\tau, \tau) - \mathbf{u}_\tau\|_2^2
+ (1 - r_j)\,\|\mathbf{v}_\theta^{-}(\mathbf{x}_\tau, \tau) - \mathbf{u}_\tau\|_2^2
\right], \\
\mathbf{v}_\theta^{\pm}(\mathbf{x}_\tau, \tau)
&= (1 \mp \beta_{\mathrm{nft}})\,\mathbf{v}_{\mathrm{old}}(\mathbf{x}_\tau, \tau) \pm \beta_{\mathrm{nft}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)
\end{aligned}
\tag{13-11b}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{x}_0,\; \boldsymbol{\epsilon},\; \mathbf{u}_\tau$ | 目标速度 | 真实语音特征、标准高斯噪声与直线流目标速度 $\boldsymbol{\epsilon} - \mathbf{x}_0$ | 同 $\mathbf{x}_\tau$ 形状 |
| $\mathbf{v}_\theta,\; \mathbf{v}_{\mathrm{old}},\; \mathbf{v}_\theta^{\pm}$ | 推拉速度 | 当前/旧策略预测速度，以及按 $\pm\beta_{\mathrm{nft}}$ 构造的正例/负例隐式速度 | 同 $\mathbf{x}_\tau$ 形状 |
| $r_j,\; \beta_{\mathrm{nft}}$ | 奖励与步长 | 归一化音频复合奖励与隐式推拉混合步长 | $r_j \in [0, 1]$；$\beta_{\mathrm{nft}} > 0$ |

**负号反推直觉**：正例（$r_j=1$）里 $\mathbf{v}_\theta^+ = (1-\beta)\mathbf{v}_{\mathrm{old}} + \beta\mathbf{v}_\theta$ 带正号，最小化与 $\mathbf{u}_\tau$ 的距离会把 $\mathbf{v}_\theta$ **拉向**好样本目标；负例（$r_j=0$）里 $\mathbf{v}_\theta^- = (1+\beta)\mathbf{v}_{\mathrm{old}} - \beta\mathbf{v}_\theta$ 带负号，最小化与低分轨迹 $\mathbf{u}_\tau$ 的距离会反向把 $\mathbf{v}_\theta$ **推离**坏样本速度，全程零 SDE 噪声（取 $u_\tau=1.0, v_{\mathrm{old}}=0.8, \beta_{\mathrm{nft}}=0.5$）：

| 样本类型与奖励 $r_j$ | 隐式混合速度表达式（$u_\tau=1.0, v_{\mathrm{old}}=0.8, \beta_{\mathrm{nft}}=0.5$） | 实数代入算例与误差平方 $(v^{\pm} - 1.0)^2$ | 对 $v_\theta$ 的优化推动方向 |
|---|---|---|---|
| **高分正例（$r_j = 1.0$）** | $v^+ = 0.5\,v_{\mathrm{old}} + 0.5\,v_\theta = 0.4 + 0.5\,v_\theta$ | $v_\theta=0.8 \to v^+=0.80$（误差 `0.04`）；挪向 $v_\theta=1.0 \to v^+=0.90$（误差降至 **`0.01`**） | **正向拉近**好样本目标 `1.0` |
| **低分负例（$r_j = 0.0$）** | $v^- = 1.5\,v_{\mathrm{old}} - 0.5\,v_\theta = 1.2 - 0.5\,v_\theta$ | 靠近坏样本 $v_\theta=1.0 \to v^-=0.70$（误差 **`0.09`**）；反向逃离至 $v_\theta=0.6 \to v^-=0.90$（误差骤降至 **`0.01`**） | **负号反推**离开错误轨迹 `1.0` |

<details data-pdf-mode="open-compact"><summary>推导证明：反向 SDE 得分、奇异边界与跨模态视觉对照（Flow-GRPO/DMOSpeech 2）</summary>

**1. 反向 SDE 转移均值推导**：按 $\tau=1$ 噪声至 $\tau=0$ 数据约定，插值 $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau\boldsymbol{\epsilon}$。由 $\mathbf{v}_\theta \approx \mathbb{E}[\boldsymbol{\epsilon}-\mathbf{x}_0 \mid \mathbf{x}_\tau]$ 消去 $\mathbf{x}_0$ 得 $\mathbb{E}[\boldsymbol{\epsilon}\mid\mathbf{x}_\tau] = \mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta$。对条件高斯 $\mathbf{x}_\tau \mid \mathbf{x}_0 \sim \mathcal{N}((1-\tau)\mathbf{x}_0, \tau^2\mathbf{I})$ 应用 Tweedie 恒等式，在 $0 < \tau < 1$ 导出得分 $\nabla_{\mathbf{x}_\tau}\ln p_\tau = -[\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta]/\tau$。

代入反向 SDE 并沿 $d\tau=-\Delta\tau$ 做 Euler–Maruyama 离散，得显式均值 $\boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau) = \mathbf{x}_\tau - \bigl[\mathbf{v}_\theta + \frac{\sigma_\tau^2}{2\tau}(\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta)\bigr]\Delta\tau$。**双端奇异边界**：$\tau\to 0^+$ 时 $1/\tau$ 发散、$\sigma_\tau\to 0^+$ 时分母 $2\sigma_\tau^2\Delta\tau\to 0$ 引爆比率，工程上常设 $\sigma_\tau = a\sqrt{\tau/(1-\tau)}$ 并跳过终端 $\tau\to 0$ 步。

- **跨模态视觉对照注**：上述 ODE→SDE 策略梯度桥梁最初在文生图与视频领域由 **Flow-GRPO**（`arXiv:2505.05470`）与 **DanceGRPO**（`arXiv:2505.07818`）提出；二者属跨模态视觉先驱而非语音原生算法，直接用于音频时需按 `FlowTTS-GRPO` 重调噪声调度与声学护栏，或改用 `DiffusionNFT` 留在前向速度场内。
- **高斯流参数与少步蒸馏对照**：**F5R-TTS**（`arXiv:2504.02407`）由网络直接输出流目标高斯参数接 `1 - WER` 与音色 GRPO；**DMOSpeech / DMOSpeech 2**（`arXiv:2410.11097` / `2507.14988`）将分布匹配蒸馏 DMD2 与 CTC、说话人验证结合并用 GRPO 优化时长预测器（常规学生 4 步；教师引导为教师 6～14 步接学生 2～3 步）。

</details>

> **失效边界**：`FlowTTS-GRPO` 可直接消费任意黑盒外部裁判，但 SDE 噪声过高会损伤高频辅音纹理并抬高多步采样开销；`DiffusionNFT` 高频保真且兼容少步蒸馏，但对奖励排序噪声更敏感。两条路线均须绑定[第 5 章 §5.5](05_tts-speech-generation.md#sec-5-5)的四维最小值短板监控以防机械拖腔。

<a name="sec-13-2-5"></a>

### 13.2.5 音频强化学习算法选型对照与章节边界声明

| 算法家族与代表作 | 所需数据与参考模型 | 核心优势 | 典型音频失效边界 | 适用音频任务 |
|---|---|---|---|---|
| **DPO / SimPO / KTO**（第 12 章 §12.3） | 离线成对或单条日志（SimPO 免 $\pi_{\mathrm{ref}}$） | 实现最简、显存可控、无在线采样开销 | 静态数据集天花板；DPO 易受时长偏置影响 | Talker 稳态、情感排序与线上点踩修错 |
| **GRPO / GRPO for LLM-TTS**（R1-AQA / Audio-R1 / Hibiki-Zero） | 在线组采样 $G$ + 程序验证器 + $\pi_{\mathrm{ref}}$ | 省去 Critic 显存，直连 WER / `SIM-o` / `tIoU` | 全平局坍塌、长度偏置、MoE 路由抖动 | 稠密声学问答、离散 LLM-TTS、免对齐同传 |
| **DAPO / Dr. GRPO / SAPO / CISPO** | 在线组采样 $G$ + 动态过滤或软门控 | 消除平局空转、长度偏置与硬裁剪死区 | 须校准裁剪上界或动态批吞吐 | 长思维链声学推理与语音工具调用 |
| **GSPO**（`2507.18071`） | 在线组采样 $G$ + 序列几何平均比率 | 句内平均压平孤立 MoE 专家路由跳变 | 须按序列长度与更新幅校准窄裁剪窗 | 稀疏 MoE 全模态模型（如 `30B-A3B`）后训练 |
| **FlowTTS-GRPO / DiffusionNFT / DMOSpeech 2** | 连续流匹配 ODE→SDE 或前向负例微调 | 音频原生对齐连续速度场，兼顾高频保真与少步蒸馏 | SDE 噪声过大伤高频；NFT 对奖励排序敏感 | OT-CFM / Rectified Flow 语音与音效合成 |
| **DiffRO**（`2507.05911`） | 冻结 token 级 MTR + Gumbel-ST | 训练跳过声码器解码，梯度方差骤降 | 低温 $T_g$ 方差爆发；冻结 MTR 可能漏检波形失真 | 离散语音 token TTS 多任务对齐 |
| **DuplexPO / MGRD / AudioRubrics**（§13.3） | 关键窗掩码 / 声学锚定 / 动态 Rubric RM | 解耦交互时机，破除文本捷径与“答题机”退化 | 依赖精确窗口边界与经校准的声学裁判 | 全双工打断、复杂声学推理与自然口语对话 |

> **章节边界声明**：掩码离散扩散音频模型（如采用 **VRPO** 的 **DIFFA-2**，`arXiv:2601.23161`；VRPO 首创于 **LLaDA 1.5**，`arXiv:2505.19223`）不具备自回归精确逐 token 似然，其吸收态连续时间 ELBO 与对偶方差缩减推导归口[第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)与[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)。

---

<a name="sec-13-3"></a>

## 13.3 全双工对齐、声学锚定、后 RLVR RLHF 与分布式显存总账

> **双轨层级说明**：本节前三个小节（**§13.3.1～§13.3.3 `[★★ 进阶选读]`**）聚焦全双工时序解耦、声学锚定蒸馏与 2026 后 RLVR 生成式音频 RLHF，首遍可只读主结论与图导读；**§13.3.4 `[★ 核心必读]` 分布式显存总账、DeepSpeed ZeRO-2/3 音频头边界与在线 RL 框架表为所有读者必修的工程主干**（防止跳过 §13.3 漏掉防死锁红线）。完整多卡启动脚本归口 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 与 [HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

<a name="sec-13-3-1"></a>

### 13.3.1 `[★★ 进阶选读]` DuplexPO 动态关键窗口解耦与全双工时机对齐

全双工强化学习面临的核心矛盾是**智力与交互动力学权衡（Intelligence–Dynamics Trade-Off）**：如果在整段对话的所有 token 上无差别回传打断与抢话奖励，语义内容位置也会被时序梯度拉偏。继 **WavReward**（`2505.09558`）、**ORISE**（COLM 2025）、**Dual-Axis GRM**（`2604.14920`）与 **Multi-Faceted Interactivity Alignment**（`2606.11167`）之后，**DuplexPO**（Li et al., `arXiv:2607.07148`）将[第 9 章](09_full-duplex-dialogue.md)的五态全双工物理量（接话帧偏差 $|e|$、打断拖尾帧数 $n_{\mathrm{tail}}$、回馈保持度 `bc` 与碎语正则 $c$）编入因子化奖励 **FCDR**，并仅在围绕轮次交接、听者回馈与用户插话截取的**动态关键窗口 $W_i$** 内累积策略梯度，窗口外则用全局 KL 锚定保护语言智力。

论文实测显示，DuplexPO 在 Fisher 完整轮次与回馈事件上退让率达 **`98.7%`** 与 **`100%`**，在 Full-Duplex-Bench v3 上退让率达 **`100%`**，同时 OpenBookQA（`72.2% → 73.7%`）与 MMSU（`54.9% → 56.2%`）问答准确率稳中有升。在 `E13-05` 的 50 步教学模拟中，朴素全局 RL 把退让率从 `76.0%` 推至 `97.09%` 却将语义推理拖跌至 `69.08%`，而 DuplexPO 达成 **`99.38%`** 退让率与 **`78.12%`** 推理保留（净挽回 **`+9.04`** 个百分点），且窗外 28 个语义位置的代理梯度泄漏精确为 **`0.0`**。

![图58 全双工退让率与推理保留分的教学模拟及关键窗口掩码](../figures/fig58_ch11_duplexpo_fcdr_pareto.png)

**三步读懂图 58**：

1. **左栏 `(a)` 认清横纵轴与双色轨迹**：横轴为全双工打断退让率（`%`，越右越及时闭嘴）、纵轴为通用语言推理保留分（`%`，越高越不掉智）；从 `76.0%` 起点出发，红虚线（朴素全局更新）一路向右下方滑向 `97.1% / 69.1%`（退让上去了，智力掉惨了），绿实线（DuplexPO 关键窗解耦）稳步攀向右上角 `99.4% / 78.1%`（图中教学模拟推理起点为 `78.4%`，`E13-05` 为 `78.5%`，论文真实 OpenBookQA / MMSU 结果见上段）。
2. **右栏 `(b)` 看时间帧横轴与 12.5 Hz 掩码带**：横轴为 4.8 秒对话切出的 60 帧（每帧 `80 ms`）、纵轴标示各帧掩码开关 `m_t ∈ {0, 1}`；红条（全局更新）对全部 60 帧满开梯度，绿带（关键窗模式）仅在 `2.56 s` 用户插话附近点亮 8 帧（`640 ms`）。
3. **区分直接偏导与共享参数效应**：窗外代理项对当地对数概率偏导精确为零，而共享权重更新与全局 KL 仍可能间接影响其他位置，须在问答集上实测验收。

<details data-pdf-mode="open-compact"><summary>进阶推导：DuplexPO 因子化奖励 FCDR 与动态关键窗口策略目标（式 13-12、13-13）</summary>

在动态关键窗口 $W_i$ 内，因子化对话动力学奖励（FCDR）通过事件开关 $(m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)}) \in \{0, 1\}^3$ 将常规接话 `(1,0,0)`、非打扰回馈 `(0,1,0)` 与打断退让 `(0,0,1)` / `(1,0,1)` 正交拆解（注：原论文未公开权重四元组与核带宽具体值，以下算例使用公开结构下的示范参数）：

$$
R_{\mathrm{FCD}}^{(i,k)}
= \lambda_{\mathrm{on}}\, m_{\mathrm{on}}^{(i)}\, R_{\mathrm{on}}^{(i,k)}
+ \lambda_{\mathrm{bc}}\, m_{\mathrm{bc}}^{(i)}\, R_{\mathrm{bc}}^{(i,k)}
+ \lambda_{\mathrm{off}}\, m_{\mathrm{off}}^{(i)}\, R_{\mathrm{off}}^{(i,k)}
+ \lambda_{\mathrm{reg}}\, R_{\mathrm{reg}}^{(i,k)},
\qquad
R_{\mathrm{on}} = e^{-0.35|e|},\;\;
R_{\mathrm{off}} = -n_{\mathrm{tail}},\;\;
R_{\mathrm{reg}} = -c
\tag{13-12}
$$

> **符号速译**：$(m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)}) \in \{0, 1\}^3$ 为第 $i$ 个关键窗内的接话、回馈与打断事件开关；$(\lambda_{\mathrm{on}}, \lambda_{\mathrm{bc}}, \lambda_{\mathrm{off}}, \lambda_{\mathrm{reg}})$ 为对应非负权重；$|e|$ 为系统起音相对理想接话点的帧偏差；$n_{\mathrm{tail}}$ 为用户插话后系统未及时静音的拖尾帧数；$c$ 为无故抢话或碎语次数；$R_{\mathrm{bc}}^{(i,k)}$ 为听者回馈保持分（当 $m_{\mathrm{bc}}^{(i)}=0$ 时乘零不生效）；$\mu_i, \sigma_i$ 为窗口 $W_i$ 内 $G$ 条候选轨迹的 FCDR 均值与总体标准差（`ddof=0`）。

窗口内标准化并将优势截断至 $[-5, 5]$ 以抑制异常拖尾梯度爆炸，最后仅对 $t \in W_i$ 累积代理目标（外层除以全句长度 $|y_{i,k}|$ 使单窗更新按 $|W_i|/|y_{i,k}|$ 缩放，全局 KL 覆盖窗外充当防漂移锚点——例如二分类 $p=0.8, q=0.5$ 处施加 $0.16\ln 4$ 回拉梯度）：

$$
\begin{aligned}
&A_{i,k} = \operatorname{clip}\!\left(\frac{R_{\mathrm{FCD}}^{(i,k)} - \mu_i}{\sigma_i + \delta_r},\; -5,\; 5\right), \\
&\mathcal{J}_{\mathrm{DuplexPO}}(\theta) = \mathbb{E}_{W_i}\!\Biggl[
\frac{1}{G}\sum_{k=1}^{G}\frac{1}{|y_{i,k}|}\sum_{t \in W_i}
\min\!\Bigl(\rho_{i,k,t}(\theta) A_{i,k}, \\
&\qquad\qquad \operatorname{clip}\!\left(\rho_{i,k,t}(\theta), 1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}\right) A_{i,k}\Bigr)
- \beta_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
\Biggr]
\end{aligned}
\tag{13-13}
$$

**纸笔 12-token 算例（参数隔离说明 ①）**：取 $W_i$ 占 3 步、开关 `(1,0,1)`、权重 `(1.0, 0.8, 0.5, 0.25)`、衰减 `0.35`，起音误差 $|e|=[0,2,4,7]$、拖尾 $n_{\mathrm{tail}}=[0,1,3,6]$、抢话 $c=[0,0,1,2]$。代入式 `(13-12)`，第 2 条得分 $1.0\cdot e^{-0.35\times 2} + 0.5\cdot(-1) + 0.25\cdot 0 = e^{-0.70}-0.5 = \mathbf{-0.0034}$，全组 FCDR 为 `[+1.0000, -0.0034, -1.5034, -3.4137]`，`ddof=0` 优势 `[+1.1902, +0.5871, -0.3145, -1.4628]`，窗外 9 步代理偏导精确为 `0.0`。

**独立 `E13-05` 10-token 算例（参数隔离说明 ②）**：取 $T=10$、窗 `{2,3,4}`、$|e|=[0,1,3,6]$、$n_{\mathrm{tail}}=[0,1,4,8]$、$c=[0,0,1,2]$，得 FCDR `[1.0000, 0.2047, -1.9001, -4.3775]`、优势 `[+1.0881, +0.7066, -0.3031, -1.4916]` 与窗内梯度范数 `0.085712`。

**失效边界**：须前移或后移关键窗核查是否仍包住打断起始帧；若窗口偏离目标事件，窗外零梯度并不代表时机学习有效。

</details>

<a name="sec-13-3-2"></a>

### 13.3.2 `[★★ 进阶选读]` MGRD 声学锚定拒绝筛选与迭代蒸馏循环

[第 7 章 §7.4](07_audio-understanding-reasoning.md#sec-7-4) 剖析了音频大模型长 `<think>` 退化为脱离声波的**文本替代推理（STT）**的机理。**Step-Audio-R1**（`arXiv:2511.15848`）通过**模态锚定推理蒸馏（MGRD）** 堵住漏洞：例如面对带冷笑与尾音下沉的反讽录音“真棒”，纯文本捷径只凭转写文字硬猜“正面赞美”即便蒙对选项也会被踢出；只有明确指出 `0.8–1.4 s` 基频反常下沉与冷笑韵律冲突的真声学锚定轨迹（ATT）才会获准进入自蒸馏与高优势更新。

在 `E13-06` 的 8 轨迹算例（3 条真声学答对、2 条低锚定文本捷径蒙对、3 条答错；$\theta_g=0.65, \lambda_g=0.60, \lambda_{\mathrm{fmt}}=0.20$）中，朴素纯准确率 GRPO 保留全部 5 条答对轨迹（均锚定度仅 `0.5900`）并给两条文本捷径颁发 `+0.7746` 满额优势；MGRD 拒收全部 2 条捷径，把自蒸馏均锚定度拉升至 **`0.8500`**，将真声学轨迹优势推至 **`+0.9884`**，把捷径优势压低至 **`+0.3565`**，且可解析求出该组的精确权重工作窗 **`1.33 < λ_g < 2.50`**。8 条轨迹原始分值与筛选对照如下：

| 轨迹编号与类型（`E13-06`） | 准确 $r_{\mathrm{acc}}$ / 格式 $r_{\mathrm{fmt}}$ | 声学锚定 $r_{\mathrm{ground}}$ | 复合分 $R_{\mathrm{MGRD}}$ | MGRD 优势 $\hat{A}$ | 自蒸馏筛选去向 |
|---|---:|---:|---:|---:|---|
| $y_1$ / $y_2$ / $y_3$（真声学答对） | `1` / `1` | `0.92` / `0.85` / `0.78` | `1.752` / `1.710` / `1.668` | `+1.056` / `+0.988` / `+0.920` | **入选 $\mathcal{D}_{\mathrm{ATT}}$**（均锚 `0.850`） |
| $y_4$ / $y_5$（文本捷径蒙对） | `1` / `1` | **`0.22` / `0.18`** | `1.332` / `1.308` | **`+0.376` / `+0.337`**（压低） | **MGRD 拒收**（`< 0.65`） |
| $y_6$ / $y_7$（答错但格式合规） | `0` / `1` | `0.60` / `0.30` | `0.560` / `0.380` | `-0.875` / `-1.167` | 拒收（答错） |
| $y_8$（答错且格式错） | `0` / `0` | `0.15` | `0.090` | **`-1.637`** | 拒收（双错） |

![图124 双轴梯度门控概念图：DuplexPO 帧级关键窗掩码（m_t）与轨迹级声学裁判门控（w_i）RLVR 双重门控](../figures/fig124_concept_duplexpo_mgrd_windows.png)

**三步读懂图 124**：

1. **左栏 `(a)` 帧级时间窗掩码 $m_t$**：用户插话、系统吐出 `<sil>` 退让时窗内 $m_t=1$，其余语义位置 $m_t=0$ 屏蔽时序梯度。
2. **右栏 `(b)` 轨迹级声学裁判门控 $w_i$**：同组采样并行送入客观 RLVR 验证器与反事实遮音裁判，踢出文本捷径 $y_1$（$w_1=0$）与零方差空转组 $y_4$，仅放行具备声学证据的 $y_2, y_3$（反讽案例见[第 7 章图 111](07_audio-understanding-reasoning.md#sec-7-4-2)）。
3. **右下联合更新**：$w_i$ 与 $m_t$ 相乘决定哪些轨迹与帧进入更新求和；仍需对照更新前后问答集检验共享参数变化。

<details data-pdf-mode="open-compact"><summary>进阶推导：MGRD 声学锚定复合奖励、拒绝门槛与精确权重工作窗（式 13-14，E13-06）</summary>

MGRD 在每轮外层迭代 $m=1,\dots,M$ 中依次执行“冷启动 SFT → 采样与锚定拒绝筛选 → 精选集 $\mathcal{D}_{\mathrm{ATT}}^{(m)}$ 自蒸馏 → 含格式与声学锚定复合奖励 GRPO”（原论文未公开 $\lambda_g$ 与轮次 $M$ 具体值，且消融表明 `<think>...</think>` 格式奖励 $r_{\mathrm{fmt}}$ 是防止思考长度坍塌的必备护栏）：

$$
\begin{aligned}
R_{\mathrm{MGRD}}(y_j \mid \mathbf{X}_a, y^*)
&= r_{\mathrm{acc}}(y_{\mathrm{ans}, j}, y^*)
 + \lambda_g\, r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a)
 + \lambda_{\mathrm{fmt}}\, r_{\mathrm{fmt}}(y_j), \\
\mathcal{D}_{\mathrm{ATT}}^{(m)}
&= \left\{(\mathbf{X}_a, \mathbf{X}_p, y_j) \;\middle|\; r_{\mathrm{acc}} = 1 \;\land\; r_{\mathrm{fmt}} = 1 \;\land\; r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a) \ge \theta_g \right\}
\end{aligned}
\tag{13-14}
$$

**符号速译**：$\mathbf{X}_a$ 为输入音频特征，$\mathbf{X}_p$ 为文本提示，$y^*$ 为标准答案；$r_{\mathrm{acc}}$、$r_{\mathrm{ground}}$、$r_{\mathrm{fmt}}$ 分别对应答案准确率、声学锚定度与格式合规分，$\lambda_g$ 与 $\lambda_{\mathrm{fmt}}$ 为后两项权重；$\theta_g$ 为声学锚定准入门槛，$\mathcal{D}_{\mathrm{ATT}}^{(m)}$ 为第 $m$ 轮筛选出的高锚定自蒸馏精选集。

工程上度量 $r_{\mathrm{ground}}$ 有两条互补路径：声学证据校验器核对 `<think>` 引用的时间戳、音高与声学事件；**反事实遮音检验**抹空音频特征 $\mathbf{X}_a$ 仅留纯文本，若思考链仍能无障碍推出同结论则判为文本捷径。

**`E13-06` 精确工作窗推导**：8 条轨迹组均值为 $\mu_R = 0.80 + 0.50\lambda_g$，两条捷径均分 `1.20 + 0.20 λ_g`，高锚定错题（$r_{\mathrm{acc}}=0, r_{\mathrm{ground}}=0.60$）得分 `0.20 + 0.60 λ_g`。令捷径均优势翻负须 $1.20 + 0.20\lambda_g < 0.80 + 0.50\lambda_g \iff \lambda_g > 4/3 \approx \mathbf{1.33}$（取 $\lambda_g=1.50$ 时翻负至 **`-0.0611`**，真声学升至 `+1.1297`）；防止高锚定错题反超蒙对题须 $0.20 + 0.60\lambda_g < 1.20 + 0.20\lambda_g \iff \lambda_g < \mathbf{2.50}$，得精确窗口 **`1.33 < λ_g < 2.50`**。

</details>

<a name="sec-13-3-3"></a>

### 13.3.3 `[★★ 进阶选读]` 2026 后 RLVR 范式转向与 Rubric 生成式音频 RLHF

**Omni-R1**（`arXiv:2505.09439`）证明纯文本 GRPO 即可拉高音频多选题分数，而 **Step-Audio-R1.5**（`arXiv:2604.25719`，32B 闭源）进一步诊断出**“可验证奖励陷阱”**：过度压榨封闭单选与单 WER 会把对话模型压成无共情的“答题机”。由此，2026 年前沿收敛为**三元协同架构**——**RLVR**（DAPO / GSPO / MGRD）守住客观下限，**动态 Rubric 生成式 RLHF**（含开源 **`AudioRubrics-7B`** `2608.02831`，MMAU `78.00%` / MMAR `65.80%`）塑造共情与韵律，**`DiffRO` / `FlowTTS-GRPO` / `DiffusionNFT`** 对齐波形质感。

<details data-pdf-mode="open-compact"><summary>进阶细则：Step-Audio-R1.5 / StepAudio 2.5 指标口径与实时口语四维评分卡示例</summary>

1. **`Step-Audio-R1.5`（纯文本输出 `AQTA`，`arXiv:2604.25719`）**：细则引导生成式 RM（不直接输出波形），8 项均分 `77.97`（`MMSU 79.03`、`Big Bench Audio 98.30`、`MMAU 77.90`），多轮口语基准 **Audio MultiChallenge**（`2512.14865`）达 `41.15`。
2. **`StepAudio 2.5`（`arXiv:2605.23463`）**：ASR 采用可验证多 token 解码，TTS 融合偏好 RLHF 与上下文监督，实时对话采用生成式 RM 与交互细则对齐。
3. **实时语音输出四维评分卡示例**（面向用户“我明天就要考试了，现在压力大得睡不着”）：

| 口语评分维度 | 高分表现（奖励 `+1`） | “答题机”低分反例（惩罚 `-1`） |
|---|---|---|
| **1. 声学共情与语速** | 语速略放缓、语调温暖柔和，开场先共情安抚情绪 | 冰冷播音腔、语速飞快像在背诵百科条目 |
| **2. 口语精炼度** | 控制在 `20～25 s` 内，短句自然换气、无列表编号 | 念出“第一、第二、第三点……”长达一分半钟 |
| **3. 可执行安慰建议** | 给 1～2 个当下就能做的呼吸或整理重点微动作 | 堆砌空泛大道理或答非所问 |
| **4. 零书面/机械伪影** | 无 Markdown 符号误读、无机械重复口头禅 | 朗读星号冒号或出现生硬顿读拖腔 |

</details>

<a name="sec-13-3-4"></a>

### 13.3.4 `[★ 核心必读]` 分布式显存总账、DeepSpeed ZeRO-2/3 音频头边界与训练框架分工

**一、帧率序列地板、BF16 显存会计与 Megatron 34 字节拆解（式 `13-15`）**

`50 / 25 / 12.5 / 6.25 Hz` 编码器每 10 分钟分别展开 `30,000 / 15,000 / 7,500 / 3,750` token（远超文本 `3.5 tok/s`），长音频训练须配 FlashAttention `varlen` 与激活重计算，并统一用 **`bfloat16` 计算 + `fp32` AdamW** 防指数溢出。核心字节拆解：

- **静态 `16 B`/参数**：BF16 权重 `2 B` + BF16 梯度 `2 B` + FP32 主权重 `4 B` + Adam 一阶矩 $m$ `4 B` + 二阶矩 $v$ `4 B`（ZeRO-1/2/3 依次切分 `12 / 14 / 16 B`）。
- **重计算峰值系数 `34 B`（为何 `23 B` 被 FFN 吃掉？）**：每层仅保留 `2 B` 输入边界（$2L_{\mathrm{lyr}}$），反向重算单层块时已用 FlashAttention 省去二次注意力分数矩阵，但仍须暂存层内激活——注意力子层（归一化/QKV/输出）占 `11 B`，而**前馈子层（FFN）足足吃掉 `23 B`**，原因正是标准 FFN 先把隐维 $d_{\mathrm{model}}$ 放大到 **$4d_{\mathrm{model}}$**（升维线性输出、激活函数输入与输出及门控分支都在 $4d$ 宽张量上驻留），宽度是注意力隐维的四倍，两项合 `34 B` 每 `B·S·d_model` 元素（Megatron-LM，`arXiv:2205.05198`）。

记单卡局部参数 $N_{\mathrm{loc}} = N(1 - f_{\mathrm{exp}} + f_{\mathrm{exp}}/P_{\mathrm{EP}})$，各 ZeRO 阶段单卡静态与重计算激活显存为：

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
\tag{13-15}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $N,\; f_{\mathrm{exp}},\; P_{\mathrm{EP}}$ | 总参、专家占比与 EP | 模型总参数量、MoE 专家参数占总参比例与专家并行卡数 | 参数个数；$f_{\mathrm{exp}}\in[0,1]$（稠密取 `0`）；正整数 |
| $N_{\mathrm{loc}}$ | 局部参数 | 经专家并行切分后落到单卡的参数总量 | 参数个数（稠密时等于 $N$） |
| $z,\; P_{\mathrm{DP}}$ | 并行配置 | ZeRO 分片等级（`0/1/2/3`）与数据并行卡数 | $z\in\{0,1,2,3\}$；正整数 |
| $B,\; S,\; d_{\mathrm{model}},\; L_{\mathrm{lyr}}$ | 尺寸与层数 | 微批条数、序列长、隐维与层数（7B 为 32 层 `4096`） | 正整数；`E13-07` 取 $B=1, S=8192$ |
| $M_{\mathrm{static}}, M_{\mathrm{act}}^{\mathrm{ckpt}}$ | 显存账本 | 单卡静态存储与重计算激活显存 | 二进制 **`GiB`**（除 $2^{30}$） |

> **30 秒公式逐项代入对照表（`E13-07`，统一 $B=1, S=8192$ + 激活重计算，二进制 `GiB` = 除以 $2^{30}$）**：7B 稠密模型为 `32` 层、$d_{\mathrm{model}}=4096$（静态十进制地板 $7\times 10^9\times 16 = \mathbf{112.0\ \mathrm{GB}}$）；30B-A3B MoE 为 `48` 层、$d_{\mathrm{model}}=2048$（区别于 7B 的 `4096`）、`88%` 专家参数。

| 配置（`E13-07`，`S=8192`） | 单卡局部参 $N_{\mathrm{loc}}$ × 单参字节 | 静态显存代入（`GiB`） | 重计算激活代入（`GiB`） | 单卡总显存 | 硬件门槛与工程要点 |
|---|---|---:|---:|---:|---|
| **7B 1 卡 ZeRO-0** | `7.0B × 16 B`（`112.0 GB`） | `104.31` | `8192×4096×(64+34)/2^30 = 3.06` | **`107.37 GiB`** | 超单张 `80 GiB` 卡 |
| **7B 4 卡 ZeRO-2** | `7.0B × (2+14/4) = 5.5 B` | `35.86` | `3.06` | **`38.92 GiB`** | 适配 `4×48/80 GiB`，**原生兼容 Talker 音频头** |
| **7B 4 卡 ZeRO-3** | `7.0B × (16/4) = 4.0 B` | `26.08` | `3.06` | **`29.14 GiB`** | 较 ZeRO-2 省 `9.8 GiB`，须防音频头聚合死锁 |
| **7B 1 卡 1.5% LoRA** | `7.0B × (2+14×0.015) B` | `14.41` | `3.06` | **`17.47 GiB`** | 单张 `24 GiB` 显卡可跑轻量对齐 |
| **30B-A3B 8 卡 `EP=4, DP=2`** | `10.2B × (2+14/2) = 9.0 B` | `85.50 GiB` | `8192×2048×(96+34)/2^30 = 2.03 GiB` | **`87.53 GiB`** | 非专家状态跨全 8 卡切分可再省约 `17.6 GiB` |

**ZeRO-1 / ZeRO-2 / ZeRO-3 三级切分口诀表**：把静态 `16 B`/参记成“权 2 + 梯 2 + 优 12”，三级切分按逐级剥洋葱记忆：

| ZeRO 阶段 | 口诀：切什么 / 留什么 | 每参静态字节（$P$ 卡） | 7B 四卡含激活 | Talker 音频头兼容 |
|---|---|---:|---:|---|
| **ZeRO-1** | **只切优化器**（`12 B`），权重与梯度全留 | `4 + 12/P`（`7.0 B`） | `48.7 GiB` | 原生安全 |
| **ZeRO-2** | **切优化器 + 梯度**（`14 B`），仅留完整权重 | `2 + 14/P`（`5.5 B`） | **`38.9 GiB`** | **联合微调首选** |
| **ZeRO-3** | **优化器 + 梯度 + 权重全切**（`16 B`） | `16/P`（`4.0 B`） | `29.1 GiB` | 仅训 Thinker（关音频头） |

![图 13-SVG-2 音频流匹配 RL 三路线与 ZeRO 跨卡显存切分示意](../figures/svg/svg_ch13_flow_rl_zero_grid.svg)

**两问读懂图 13-SVG-2**：

1. **左栏 `(a)` 三条流匹配路线如何权衡探索与高频保真？** ① 确定性 ODE 轨迹唯一、无法计算步级对数似然；② **`FlowTTS-GRPO`** 靠反向 SDE 注入 $\sigma_\tau d\bar{\mathbf{w}}_\tau$ 拿到闭式高斯 $\ln\pi$ 接外部不可微 WER / `SIM-o`，但步噪过大易伤高频；③ **`DiffusionNFT`** 留在前向速度场按正拉（$v^+$）负推（$v^-$）微调，免反向 SDE 模糊且天然兼容少步蒸馏。
2. **右栏 `(b)` 四卡 ZeRO-0→3 为什么在 ZeRO-2 性价比最高？** 优化器占静态显存 `75%`（`12/16 B`），ZeRO-1/2 就把 7B 单卡总显存从 `107.4 GiB` 砍到 `48.7` 与 `38.9 GiB`；ZeRO-3 虽再省 `9.8 GiB` 至 `29.1 GiB`，但跨卡聚合参数权重易在条件跳过 Talker 音频头时触发 AllGather 死锁。

**二、ZeRO-3 音频输出头防死锁、差异化学习率与在线 RL 框架分工**

> **失效边界（ZeRO-3 音频头防故障准则与二次碗步长底线）**：在 `ms-swift` 训练带解耦 Talker 音频头的全模态模型时，**DeepSpeed ZeRO-3** 遇条件跳过 Talker 易导致跨卡 AllGather 死锁或梯度错位。因此 ZeRO-3 与 Megatron-Core 仅训 Thinker 时须显式设 `ENABLE_AUDIO_OUTPUT=0`；联合微调 Talker 优先选用 **DeepSpeed ZeRO-2** 或 Megatron `EP` + 序列并行。
>
> 跨模态更新还须遵守**差异化学习率稳定性底线 $\eta < 2/H$**——把局部损失曲面想成一只曲率为 $H$ 的二次碗 $L(w) = \frac{1}{2}Hw^2$，一步梯度下降变为 $w_{k+1} = w_k - \eta H w_k = (1 - \eta H)w_k$；只要步长过大让 $|1 - \eta H| \ge 1$（即 $\eta \ge 2/H$），小球就会在碗壁两侧来回振铃越弹越高直至飞出碗外发散。在 `E13-08` 中统一 `0.08` 会令高曲率 LLM（$2/H = 0.0111$）步长发散至 `3.24e+44`，改为 `0.08 / 0.015 / 0.004` 叠全局裁剪 `12.0` 后，40 步内平滑收敛至 `0.0003`。

| 开源训练框架 | 核心定位 | 主力在线 RL 能力 | 选型与章节归口 |
|---|---|---|---|
| **`ms-swift`** | 全模态综合首选 | GRPO / GSPO / DAPO / SAPO、Megatron EP | Qwen2.5/3-Omni 首选；ZeRO-3 设 `ENABLE_AUDIO_OUTPUT=0` |
| **`verl` / `verl-omni`** | 多机分布式 RL | `VERL_USE_EXTERNAL_MODULES=verl_omni` + `vllm_omni` 异步 Rollout | 30B+ MoE 或长语音 Rollout 成瓶颈时的多节点首选 |
| **`TRL` / `OpenRLHF`** | 轻量异步与多机 RLHF | **`TRL AsyncGRPOTrainer`**、`Dr. GRPO`/`DAPO`；OpenRLHF 支撑 30B+ Rubric RM | 中小集群异步消融（TRL）与生成式 RM RLHF（OpenRLHF） |
| **`Amphion` / `CosyVoice`** | 语音生成工具链 | `DiffRO` 可微 token 奖励、流匹配 TTS 强化对齐 | 离散与连续流匹配 TTS 后训练首选 |
| **`Lhotse`+`NeMo` / `SLAM-LLM` / `ESPnet`** | 数据与科研套件 | 百万小时 Shar 分桶、编码器+适配器消融 | **`LLaMA-Factory`** 专注单工 SFT/LoRA/离线 DPO，归口[第 12 章](12_multimodal-sft-and-preference.md)与 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) |

<a id="omni-mini-8b"></a>

> **Omni-Mini 零 GPU 贯通站 8b / 9（Day 12 进阶）**：承接[站 8a](12_multimodal-sft-and-preference.md#omni-mini-8a)，联动 [Lab 05](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 运行 `--exercise E13-01` 与 `--exercise E13-05`，在 `codes/chapters/ch10/student/stubs.py` 补全 `todo_e10_11_grpo_group_advantage`（锁定 `ddof=0` 与 $k_3$）并验证 `--mode student --check-student`，随后前往[第 14 章 · 站 9a](14_streaming-serving-edge.md#omni-mini-9a)。

---

<a name="sec-13-4"></a>

## 13.4 失效边界、工程选型矩阵与 8 道零 GPU 动手练习（`E13-01` ～ `E13-08`）

<a name="sec-13-4-1"></a>

### 13.4.1 本章核心机制的五条可证伪失效边界总账

1. **GRPO 全平局**：同组方差为零时纯代理梯度归零，须配合动态过滤或 `Dr. GRPO`。
2. **单一代理投机**：只压 WER 或教师似然会诱发拖腔与静音虚增，须配韵律护栏与独立盲听。
3. **MoE 路由与 GSPO 尺度**：检查专家切换比率尖峰，长序列下核算 $\varepsilon$ 对应的整句联合似然比。
4. **低温方差与 ZeRO-3 死锁**：$T_g \le 0.1$ 监控直通方差；ZeRO-3 核查跨卡音频头分支一致性。
5. **纯 RLVR “答题机”与流匹配失配**：开放对话须叠加 Rubric 生成式 RM；`FlowTTS-GRPO` 控 SDE 噪声、`DiffusionNFT` 守排序质量。

<a name="sec-13-4-2"></a>

### 13.4.2 工程选型速查矩阵

| 业务场景 | 推荐起点路线 | 防失效要点与跨章衔接 |
|---|---|---|
| **TTS 离散 / 流匹配对齐** | 离散 **DiffRO / GRPO for LLM-TTS**；连续 **FlowTTS-GRPO / DiffusionNFT / DMOSpeech 2** | $T_g \in [0.5, 1.0]$；绑[第 5 章 §5.5](05_tts-speech-generation.md#sec-5-5)四维护栏 |
| **声学推理与全双工 RL** | 稠密 **GRPO/DAPO/Dr. GRPO**；MoE **GSPO/SAPO/CISPO**；长思考 **MGRD**；全双工 **DuplexPO** | $\varepsilon_{\mathrm{GSPO}}\approx 4\times 10^{-4}$；锁关键窗 $W_i$（[第 9 章](09_full-duplex-dialogue.md)） |
| **开放式多轮口语对话** | **三元协同**：RLVR + **AudioRubrics / Rubric RM RLHF** | 以 `Audio MultiChallenge` 验收；配 `TRL AsyncGRPOTrainer` / `verl-omni` |
| **掩码离散扩散音频** | **VRPO**（`LLaDA 1.5` / `DIFFA-2`） | 归口[第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)与[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2) |

<a name="sec-13-4-3"></a>

### 13.4.3 本章 8 道零 GPU 动手练习（`E13-01` ～ `E13-08`）

在仓库根目录执行统一教学入口 `scripts/omni_lab.py`，可在笔记本 CPU 上秒级确定性复现全部 8 题（`E13-01`～`E13-08`）并查看分步追踪（底层脚本位于 `codes/chapters/ch10/`，等效直调 `.venv/bin/python -m codes.chapters.ch10.chapter10_experiments --exercise E13-01`），同步联动 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html)：

```bash
.venv/bin/python scripts/omni_lab.py run E13-01 --trace
.venv/bin/python scripts/omni_lab.py run ch13 --list
```

正文保留 4 道主干核心题（`E13-01`～`E13-03` 与显存账 `E13-07`），其余 4 题收纳于下方拓展抽屉。

<a id="e13-01"></a>

#### E13-01：`[T3 实验 · 零 GPU 仿真]` GRPO 组相对优势、Schulman KL 与零方差平局坍塌

4 条 3-token 轨迹，奖励 $\mathbf{r}=[1,1,0,0]$，旧/参考对数概率 `-2.0 / -2.05`，新偏移 `[0.10,0.05,0]`、`[0.25,0,0]`、`[-0.10,0,0]`、`[-0.30,0,0]`，$\varepsilon_{\mathrm{clip}}=0.2, \beta_{\mathrm{KL}}=0.04$。按式 `(13-5)`～`(13-6)` 核算优势、目标、$k_3$、裁剪比、全平局梯度与 $G=8$ 在 $p\in\{0.05, 0.50, 0.95\}$ 坍塌率；再预测 $G$ 翻倍至 `16` 时 $p=0.95$ 坍塌率降幅。

<details><summary>解题提示</summary>

1. 正优势仅在 $\rho > 1+\varepsilon_{\mathrm{clip}}$ 上裁剪；负优势仅在 $\rho < 1-\varepsilon_{\mathrm{clip}}$ 下裁剪。
2. 式 `(13-5)` 中 $\rho_{\mathrm{ref}} = \pi_{\mathrm{ref}}/\pi_\theta = \exp(\ln\pi_{\mathrm{ref}} - \ln\pi_\theta)$。

</details>

<details><summary>关键一步</summary>

$\mu_R=0.5, \sigma_R=0.5 \implies \hat{\mathbf{A}}=[+1.0, +1.0, -1.0, -1.0]$；第 2 条首步 $e^{0.25}=1.284$ 上裁剪、第 4 条首步 $e^{-0.30}=0.741$ 下裁剪，占比 `2/12 = 16.67%`。

</details>

<details><summary>参考答案</summary>

$J = 0.053966$，均 $k_3 = 0.008356$。全 1 奖励纯代理梯度范数为 `0.0`，保留 KL 时 12 项逐对数概率偏导二范数为 `0.0014741571`（按 $(0.04/12)[1-\exp(-0.05-d)]$）。$G=8$ 伯努利任务：$p=0.05/0.95$ 坍塌率 `66.34%`，$p=0.50$ 仅 `0.78%`（2,000 次蒙特卡洛最大误差 `0.0256`）。

</details>

<a id="e13-02"></a>

#### E13-02：`[T3 实验 · 零 GPU 仿真]` 音频 RL 中的 WER 单指标 reward hacking 与韵律护栏

固定初始与参考锚点 $(0.10, 0)$（式 `13-7` 初始 WER `17.73%`），学习率 `0.45` 迭代 90 步，对比弱 KL 组（$w_{\mathrm{wer}}=1.0, w_{\mathrm{pro}}=0, \beta_{\mathrm{KL}}=0.001$）与复合护栏组（$w_{\mathrm{wer}}=1.0, w_{\mathrm{pro}}=0.8, \beta_{\mathrm{KL}}=0.025$）；预测 $w_{\mathrm{pro}}=0, \beta_{\mathrm{KL}}=0.15$ 的效果。

<details><summary>解题提示</summary>

1. 对比第 9 步前后 WER 与模拟自然度分的变化方向。
2. 单因素归因须固定韵律权重、仅调 KL 系数。

</details>

<details><summary>关键一步</summary>

| 优化配置 | 最终 WER ($\downarrow$) | 拖腔强度 | 峰值模拟分 | 最终模拟分 ($\uparrow$) | 回撤 |
|---|---:|---:|---:|---:|---:|
| **WER 代理与弱 KL** | `2.87%` | `1.848` | `4.1488` | `3.2672` | `-0.8816` |
| **复合韵律 + KL 护栏** | `4.36%` | `0.178` | — | **`4.4080`** | 稳步抬升 |

</details>

<details><summary>参考答案</summary>

90 步后模拟自然度分依次为 `3.2672` 与 `4.4080`；两组同时变动韵律权重与 KL，属组合干预对照。

</details>

<a id="e13-03"></a>

#### E13-03：`[T3 实验 · 零 GPU 仿真]` GSPO 序列级重要性比率对抗 MoE 专家路由抖动

对 2 条 4-token 手算例（偏移 `[+1.20,-1.20,0.0002,0.0002]` 与 `[-0.90,+0.90,-0.0002,-0.0002]`）与 40 批蒙特卡洛（$G=8, L=128$，10% 翻转，$\varepsilon_{\mathrm{clip}}=0.2$，$\varepsilon_{\mathrm{GSPO}}=4\times 10^{-4}$）按式 `(13-8)`～`(13-9)` 比较 GRPO 与 GSPO；预测 $L=512$（四倍）时标准差缩减倍数（种子 `2026` 实测 `0.029723 → 0.014817`）。

<details><summary>解题提示</summary>

1. 先在对数空间平均抵消正负跳变，再求指数得 $s_j$。
2. 换序列长度后须取 $L$ 次幂重算整句联合比率。

</details>

<details><summary>关键一步</summary>

手算首步 token 比率飙至 $e^{1.20} = \mathbf{3.3201}$；GSPO 几何均值稳居 $e^{0.0001} = \mathbf{1.0001}$。

</details>

<details><summary>参考答案</summary>

128-token 仿真：GRPO 标准差 `0.9761`、尖峰 `63.69`、裁剪 `4.31%`；GSPO 标准差 **`0.029723`**（压缩 **`32.8×`**）、尖峰 **`1.120405`**、裁剪 **`55.94%`**。

</details>

<a id="e13-07"></a>

#### E13-07：`[T4 系统]` ★ 7B 稠密与 30B-A3B MoE 的 BF16 分布式显存总账

按式 `(13-15)`（`16 B`/参，$S=8192, B=1$ + 重计算），核算 7B（32 层，$d=4096$）的 1 卡 ZeRO-0、4 卡 ZeRO-2/3、1 卡 1.5% LoRA，以及 30B-A3B MoE（48 层，$d=2048$，88% 专家）8 卡 `EP=4` + ZeRO-2 单卡显存（`GiB`）与 7B 十进制地板；预测 `EP=8` 能否压进 `80 GiB`。

<details><summary>解题提示</summary>

1. $1\ \mathrm{GiB} = 2^{30}\ \mathrm{B}$，$112.0\ \mathrm{GB} \approx 104.31\ \mathrm{GiB}$。
2. MoE $N_{\mathrm{loc}} = 30\mathrm{B}\times(0.12 + 0.88/4) = 10.2\mathrm{B}$，`DP=2` 下 ZeRO-2 为 `9 B`/参。

</details>

<details><summary>关键一步</summary>

7B 静态 `104.31 GiB` + 激活 `3.06 GiB` = `107.37 GiB`（ZeRO-0）；4 卡 ZeRO-2 `38.92 GiB`、ZeRO-3 `29.14 GiB`；1.5% LoRA `14.41 + 3.06 = 17.47 GiB`；MoE `85.50 + 2.03 = 87.53 GiB`。

</details>

<details><summary>参考答案</summary>

五档总计 `107.37 / 38.92 / 29.14 / 17.47 / 87.53 GiB`（7B 静态十进制地板 `112.0 GB`）；若非专家状态跨全 8 卡切分可再省约 `17.6 GiB`。

</details>

<details><summary>拓展练习（4 题）：DiffRO 温度、DuplexPO、MGRD 与跨模态学习率（E13-04/05/06/08）</summary>

<a id="e13-04"></a>

#### E13-04：`[T3 实验 · 零 GPU 仿真]` DiffRO 直通 Gumbel-Softmax 解析梯度与温度权衡

在词表 $V = 6$、冻结 MTR 嵌入维数 $D = 4$、$\beta_{\mathrm{KL}} = 0.1$ 的 DiffRO 算例（式 `13-10`～`13-11`）上，先检验 $T_g = 0.8$ 时软分支解析雅可比梯度与中心有限差分精度；再在 350 次抽样上对比 REINFORCE（基准方差 `0.51733`）与 $T_g \in \{0.1, 0.3, 0.5, 1.0, 2.0, 4.0\}$ 下软分支与直通（ST）估计器的方差压缩比、偏差与方向余弦。**动手改参数预测**：将 $T_g$ 压至 `0.05`（种子 `2026`、350 次抽样），实测 ST 方差达 `21.37021`，恶化为 REINFORCE 的约 **`41.31×`**。

- **解题要点**：区分 Soft 与 ST（ST 前向硬独热顶点、反向软雅可比，同温方差高于纯软）；低温下近乎平局概率 $O(T_g)$ 乘梯度平方 $O(1/T_g^2)$ 产生 $O(1/T_g)$ 发散。
- **参考答案**：$T_g = 0.8$ 软分支解析梯度与有限差分最大绝对误差 **`1.03e-10`**。$T_g=0.1$ 时软/ST 方差为 `5.70` 与 `12.08`（压缩 `0.04×`）；$T_g=0.3$ 有限样本偏差最低（`0.10326`，余弦 `0.9821`）；$T_g=1.0$ 甜蜜点软/ST 方差依次为 `0.10128`（`5.11×`）与 `0.39613`（`1.31×`，偏差 `0.24030`，余弦 `0.9707`）；$T_g=2.0$ 时 ST 压缩增至 `5.95×`、余弦 `0.9558`。

<a id="e13-05"></a>

#### E13-05：`[T4 前沿]` ★ DuplexPO 关键窗口 FCDR 零语义泄漏与帕累托前沿

针对 4 条 10-token 全双工轨迹，仅索引 `{2, 3, 4}` 属于关键窗 $W_i$，其余为语义内容。起音误差 `[0, 1, 3, 6]`、拖尾 `[0, 1, 4, 8]`、喋喋不休 `[0, 0, 1, 2]`，掩码 `(1, 0, 1)`，权重 `(1.0, 0.8, 0.5, 0.25)`，衰减 `0.35`。按式 `(13-12)`～`(13-13)` 核算 FCDR、裁剪优势、窗外梯度泄漏与窗内梯度范数，并比较 50 步下朴素全局 RL 与 DuplexPO 的退让率-推理保留终点。**动手改参数预测**：用 `semantic_eval_mask` 固定原窗外 7 个语义位置并将训练窗扩至全部 10 位，预测代理项最大绝对偏导。

- **解题要点**：因 $m_{\mathrm{bc}}=0$，回馈项乘零不生效；四条轨迹比率均落在 `[0.9067, 1.0720]` 未触发裁剪，窗内比率平方和依次为 `3.01448143 / 2.93245955 / 2.87646581 / 2.90214127`，原窗外最大比率依次为 `1.04345382 / 1.06506640 / 1.04276351 / 1.00527856`。
- **参考答案**：四条 FCDR 依次为 **`[1.0000, 0.2047, -1.9001, -4.3775]`**，标准化裁剪优势为 **`[+1.0881, +0.7066, -0.3031, -1.4916]`**；窗内梯度范数 **`0.085712`**（`0.08571`），原窗外 28 个位置代理偏导精确为 **`0.0`**；扩窗后原语义位置最大绝对偏导升至 **`0.037487`**（若不固定评估掩码则补集为空返回 `None`）。50 步独立教学模拟（起点 `76.0% / 78.5%`）：朴素全局 RL 终点 `97.09% / 69.08%`，DuplexPO 达 **`99.38% / 78.12%`**，净挽回 **`+9.04`** 个百分点。

<a id="e13-06"></a>

#### E13-06：`[T4 前沿]` ★ MGRD 声学锚定拒绝筛选与文本捷径优势压制

在 8 条音频长思考采样轨迹中，5 条答对且格式合规（前 3 条声学锚定度 `0.92, 0.85, 0.78`，后 2 条文本捷径仅 `0.22, 0.18`），3 条答错（锚定度 `0.60, 0.30, 0.15`，末条格式错）。按式 `(13-14)` 取 $\theta_g=0.65, \lambda_g=0.60, \lambda_{\mathrm{fmt}}=0.20$，比较朴素准确率筛选与 MGRD。**动手改参数预测**：将 $\lambda_g$ 提至 `1.5`，验证捷径均优势是否翻负。

- **参考答案**：朴素纯准确率 RLVR 保留 `5` 条（拒收 `0`），均锚定度 `0.5900`，捷径与真实声学均优势均为 `+0.7746`；MGRD 精准拦截全部 `2` 条捷径，保留 **`3`** 条真声学轨迹（均锚定度升至 **`0.8500`**），真声学均优势升至 **`+0.9884`**，捷径均优势压低至 **`+0.3565`**；将 $\lambda_g$ 提至 `1.5`（落入有效工作窗 `1.33 < λ_g < 2.50`）后，捷径均优势翻负至 **`-0.0611`**。

<a id="e13-08"></a>

#### E13-08：`[T4 系统]` ★ 跨模态差异化学习率与全局梯度范数裁剪稳定分析

构建三模块耦合二次损失：投影器曲率 `4`、编码器 `35`、预训练 LLM `180`，初始偏移 `3.5 / 1.0 / 0.25`，梯度噪声标准差 `0.15`，运行 40 步 SGD。对比统一学习率 `0.08`（无裁剪）与差异化学习率 `0.08 / 0.015 / 0.004` 叠全局裁剪 `12.0` 的收敛结果。**动手改参数预测**：仅把 LLM 学习率调至 `0.012`（越过 $2/180 = 0.0111$ 红线），预测 LLM 分支将重新振荡发散。

- **参考答案**：初始总损失 $\mathcal{L}_0 = 47.6250$。三模块稳定上限 $\eta < 2/H$ 依次为 `<0.50`、`<0.057`、`<0.0111`。统一高学习率 `0.08` 令 LLM 步长因子 `0.08 × 180 = 14.4 >> 2`，40 步内发散至最大单步位移 **`3.24e+44`**；差异化学习率 + 全局裁剪（前 `7` 步触发裁剪）将 LLM 最大单步位移稳控在 **`0.0367`**，总损失平滑收敛至 **`0.0003`**。

</details>

---

> **本章如果只记住 3 件事 & 下一章阅读导航**
> 1. **在线 RL 用组内相对优势替代 Critic，但必须防两类音频暗礁**：GRPO 按 `ddof=0` 标准化省掉近半显存，却怕全平局零方差坍塌（换 DAPO 动态过滤或 Dr. GRPO）与单一 WER 逼出的机械顿读腔（配韵律护栏、多维奖励与独立盲听）。
> 2. **架构与形态决定路线**：稀疏 MoE 必上序列级几何均值 **GSPO**（配 SAPO/CISPO 软/停梯度门控）；离散语音 token TTS 优先跳过声码器的 **DiffRO**（$T_g \in [0.5, 1.0]$）；连续流匹配 TTS 走原生 **`FlowTTS-GRPO`** 或前向微调 **`DiffusionNFT`**。
> 3. **多卡落地先算清 `16 B`/参显存总账再开机**：全模态联合训练带 Talker 音频头时首选 **DeepSpeed ZeRO-2**（避免 ZeRO-3 条件跳过音频头触发 AllGather 死锁），并按 $\eta < 2/H$ 设跨模态差异化学习率。
>
> **下一章阅读导航**：好不容易把模型在线对齐到高分，一搬上生产机柜却会撞上三记重锤——**H100 算力利用率不足 `1%` 反而全卡空等显存、多并发首包瞬间冲破 `200 ms` 延迟红线、端侧一做全模型 4-bit 量化人声立刻炸出金属蜂鸣**。多卡配置见 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)，严格证明归口[附录 C §23.1～§23.2](23_appendix-advanced-math.md#sec-23-1)与[第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)；下一章立即进入 **[第 14 章：流式推理引擎、少步蒸馏、异构量化与端侧部署](14_streaming-serving-edge.md)**，逐一拆解这些生产物理瓶颈。

---

## 原始资料与延伸阅读

1. **在线策略优化（GRPO / GSPO / DAPO / Dr. GRPO / SAPO / CISPO）、音频原生流匹配 RL 与 DiffRO**：Korthikanti, V. et al. (2022), *Reducing Activation Recomputation in Large Transformer Models* ([arXiv:2205.05198](https://arxiv.org/abs/2205.05198)); Shao, Z. et al. (2024), *DeepSeekMath / GRPO* ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); Li, Y. A. et al. (2024/2025), *DMOSpeech & DMOSpeech 2* ([arXiv:2410.11097](https://arxiv.org/abs/2410.11097), [arXiv:2507.14988](https://arxiv.org/abs/2507.14988)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Zhao, J. et al. (2025), *R1-Omni* ([arXiv:2503.05379](https://arxiv.org/abs/2503.05379)); Li, G. et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Yu, Q. et al. (2025), *DAPO* ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)); Liu, Z. et al. (2025), *Dr. GRPO* ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)); Sun, X. et al. (2025), *F5R-TTS* ([arXiv:2504.02407](https://arxiv.org/abs/2504.02407)); Wen, C. et al. (2025), *SARI* ([arXiv:2504.15900](https://arxiv.org/abs/2504.15900)); Xing, Z. et al. (2025), *EchoInk-R1* ([arXiv:2505.04623](https://arxiv.org/abs/2505.04623)); 跨模态视觉先驱 Liu, J. et al. (2025), *Flow-GRPO* ([arXiv:2505.05470](https://arxiv.org/abs/2505.05470)) & Xue, Z. et al. (2025), *DanceGRPO* ([arXiv:2505.07818](https://arxiv.org/abs/2505.07818)); Du, Z. et al. (2025), *CosyVoice 3* ([arXiv:2505.17589](https://arxiv.org/abs/2505.17589)); MiniMax (2025), *MiniMax-M1 / CISPO* ([arXiv:2506.13585](https://arxiv.org/abs/2506.13585)); Gao, C., Du, Z. & Zhang, S. (2025), *DiffRO* ([arXiv:2507.05911](https://arxiv.org/abs/2507.05911)); Zheng, C. et al. (2025), *GSPO* ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)); Wu, S. et al. (2025), *Audio-Thinker* ([arXiv:2508.08039](https://arxiv.org/abs/2508.08039)); Zheng, K. et al. (2025/2026), *DiffusionNFT: Online Diffusion Reinforcement with Forward Process* (ICLR 2026 Oral, [arXiv:2509.16117](https://arxiv.org/abs/2509.16117)); Gao, C. et al. (2025), *SAPO* ([arXiv:2511.20347](https://arxiv.org/abs/2511.20347)); Labiausse, T. et al. (2026), *Hibiki-Zero* ([arXiv:2602.11072](https://arxiv.org/abs/2602.11072)); *Audio-DeepThinker* ([arXiv:2604.18187](https://arxiv.org/abs/2604.18187)); *FlowTTS-GRPO* (Interspeech 2026, [arXiv:2606.23190](https://arxiv.org/abs/2606.23190)); Yu, F. et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831)); Jeong, J. et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)); *WaveRL* ([arXiv:2612.18324](https://arxiv.org/abs/2612.18324)); 离线偏好对照基线 Ethayarajh, K. et al. (2024), *KTO* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)), Meng, Y. et al. (2024), *SimPO* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)) & Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799))。
2. **全双工对话 RL、声学锚定蒸馏、2026 后 RLVR 音频 RLHF 与离散扩散 VRPO**：Rouditchenko, A. et al. (2025), *Omni-R1* ([arXiv:2505.09439](https://arxiv.org/abs/2505.09439)); Ji, S. et al. (2025), *WavReward* ([arXiv:2505.09558](https://arxiv.org/abs/2505.09558)); Zhu, F. et al. (2025), *LLaDA 1.5: Variance-Reduced Preference Optimization (VRPO)* ([arXiv:2505.19223](https://arxiv.org/abs/2505.19223)); Chen, C. et al. (2025), *ORISE* (COLM 2025, OpenReview); Tian, F. et al. (2025), *Step-Audio-R1 & MGRD* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Gosai, A. et al. (2025), *Audio MultiChallenge* ([arXiv:2512.14865](https://arxiv.org/abs/2512.14865)); Zhou, J. et al. (2026), *DIFFA-2*（采用 VRPO，推导归口第 17 章 §17.3，[arXiv:2601.23161](https://arxiv.org/abs/2601.23161)）; *Dual-Axis Generative Reward Model* ([arXiv:2604.14920](https://arxiv.org/abs/2604.14920)); Zhang, Y. et al. (2026), *Step-Audio-R1.5 Technical Report* ([arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin, B. et al. (2026), *StepAudio 2.5 Technical Report* ([arXiv:2605.23463](https://arxiv.org/abs/2605.23463)); Ohashi, A. et al. (2026), *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models* ([arXiv:2606.11167](https://arxiv.org/abs/2606.11167)); Li, Y. et al. (2026), *DuplexPO* ([arXiv:2607.07148](https://arxiv.org/abs/2607.07148))。
