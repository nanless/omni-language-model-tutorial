# 第 13 章 · 在线音频强化学习、流匹配策略优化与全双工对齐

🌐 **简体中文** ｜ [English](../chapters_en/13_audio-reinforcement-learning.md)

> **预计阅读耗时**：首遍主干 **35 分钟**（顺读 §13.1～§13.2 与 §13.3.4 显存红线，亲跑 `toy 09` 与 `Lab 5`）；二遍进阶 **60 分钟**（展开 §13.3.1～§13.3.3 全双工/声学锚定/Rubric RLHF 与流匹配 SDE 折叠推导）。
>
> **LLM 工程师快速差分通道**：如果你已熟悉文本 RLVR（可验证奖励强化学习）、GRPO（组相对策略优化）与 DAPO，迁移到音频只需抓住 **4 处关键新坑**：
>
> - **新坑 1（§13.2.1）**：音频有天然的“单指标投机”——只拿 WER 当奖励会压出停顿僵硬、语调拉平的“机场念经机器人”，必须叠韵律护栏与 KL 锚定，并严防同组全平局零方差空转；
> - **新坑 2（§13.2.3–§13.2.4）**：波形声码器不可微且慢，离散语音 token 可走 **DiffRO**（Gumbel-ST 直传冻结感知器跳过声码器），连续流匹配 TTS 则走 **`FlowTTS-GRPO`**（每步撒一点小高斯噪声换可算概率比）或 **`DiffusionNFT`**（前向速度场正拉负推免 SDE 模糊）；
> - **新坑 3（§13.3.1–§13.3.3）**：全双工对齐用 **DuplexPO** 只在打断关键窗开梯度，长思考用 **MGRD** 踢掉脱离音频的文本捷径，开放口语须靠 **AudioRubrics / Rubric RM** 避免压成“答题机”；
> - **新坑 4（§13.3.4）**：稀疏 MoE 语音 RL 须切换 **GSPO** 抹平专家跳槽比率尖峰，多卡联合微调带解耦 Talker 音频头时**不宜直接开启 DeepSpeed ZeRO-3**（易在条件跳过分支触发 AllGather 死锁），优先 **ZeRO-2**。

> **开篇事故现场：上线一晚 WER 从 `18%` 压到 `3%`，戴上耳机却全员沉默**
>
> 团队给 TTS 语音大模型接上了 Whisper 自动转写裁判，通宵跑完一轮在线强化学习。清晨看监控面板，验证集词错率（WER）从 `18%` 漂亮地压到了 `3%`，大家刚准备开香槟，戴上耳机试听却当场沉默——模型变成了一台一字一顿的**机场广播念经机器人**：“请——乘——坐——前——往——上——海——的——旅——客……”
>
> 每个字之间被拉出 240 ms 生硬停顿、连读与抑扬全部削平，机器识别器听得一清二楚，真人却两秒都听不下去。这一幕道出了在线音频强化学习的全部灵魂：离线偏好数据有天花板，我们需要让模型自己在线采样、用不可微指标（WER、音色相似度、打断延迟）指导更新，但**一旦奖励、采样组方差或梯度门控少拧了一颗螺丝，模型就会精准钻空子或直接训崩**。

本章承接[第 12 章](12_multimodal-sft-and-preference.md)离线偏好对齐，按“零门槛建立策略梯度与整数 GRPO（§13.1）→ 攻克坍塌、MoE 跳槽、DiffRO 与流匹配 RL（§13.2）→ 全双工/声学锚定进阶与必读多卡显存红线（§13.3）→ 选型与练习（§13.4）”展开。零强化学习基础可直接顺读，推荐同步体验 **`omni_lab.py toy 09`** 与 **[Lab 5 互动实验室](../assets/readme/lab/lab05_grpo_diffro_alignment.html)**。

### 本章核心导航

| 本章要点 | 核心公式 | 配图 / 交互 | 练习与微玩具 |
|---|---|---|---|
| 策略梯度直觉、统一主方程、裁剪与整数 GRPO（[§13.1](#sec-13-1)） | 式 (13-1) ～ (13-3) | 图 123、图 13-SVG | `E13-01` |
| 零方差坍塌、念经投机、GSPO、DiffRO 与流匹配 RL（[§13.2](#sec-13-2)） | 式 (13-4) ～ (13-11b) | 图 56、图 151、图 57、图 158、Lab 5 | `omni_lab.py toy 09`、`E13-01`～`E13-04` |
| `[★★]` DuplexPO、MGRD、Rubric RLHF 与 `[★]` ZeRO 显存红线（[§13.3](#sec-13-3)） | 式 (13-12) ～ (13-15) | 图 58、图 124、图 13-SVG-2 | `E13-05` ～ `E13-08` |

---

<a name="sec-13-1"></a>

## 13.1 在线 RL 统一主方程、极简序列决策与整数 GRPO

> **15 秒热身：先用 3 个数看懂“策略梯度”**
>
> 还没学过强化学习？只需记住一句话：**“好动作把打分往高推，差动作把打分往低压”**。设助手只有两个候选回复（清晰应答 vs 漏词错答），当前均等概率 `[0.5, 0.5]`，外部黑盒裁判分别打分 `+1` 与 `-1`：抽中好回复时，对数概率导数 `1 - 0.5 = +0.5` 乘回报 `+1` 得推力 **`+0.5`**，下一步概率立刻涨过 `50%`；抽中差回复时，同样导数乘回报 `-1` 翻转为 **`-0.5`**，直接把差回复往下压。**哪怕裁判是不可微的 WER 计数器，只要把标量回报乘在对数概率梯度 $\nabla_\theta \ln \pi_\theta$ 上，就能回传学习方向。**

<a name="sec-13-1-1"></a>

### 13.1.1 音频强化学习统一主方程与二维机制图谱

面对 DPO、GRPO、GSPO、DAPO、Dr. GRPO、SAPO、CISPO、DiffRO、`FlowTTS-GRPO`、`DiffusionNFT`、DuplexPO 与 MGRD 等十余个名词，不必逐个死记。它们本质上都在拧同一张主方程上的**六枚旋钮**：

> **整章骨架**：`参数更新方向 = 采样回复平均 [ 信任域门控 × 相对优势（好推差压） × 有效位置对数概率梯度 ] − KL 锚定回拉`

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

其中 $\mathcal{J}_{\mathrm{master}}(\theta)$ 是待优化的目标函数，$x$ 为输入提示，$y$（第 $j$ 条轨迹第 $t$ 步记为 $y_{j,t}$、前缀 $y_{j,<t}$）为由采样策略 $\pi_{\mathrm{samp}}$ 产生的回复序列，$\pi_\theta$ 与 $\pi_{\mathrm{ref}}$ 分别为当前可训练策略与冻结参考策略。

式中的六枚旋钮各司其职：① **采样源 $\pi_{\mathrm{samp}}$**（离线静态日志选 DPO/SimPO/KTO，在线探索选 GRPO 家族）；② **信用信号 $A_j(x, y)$**（组相对优势 GRPO、去分母 Dr. GRPO、声学锚定 MGRD 或 Rubric 裁判）；③ **信任域门控 $w_{j,t}(\theta)$**（逐 token 裁剪 GRPO/DAPO、整句几何均值 GSPO、软门控 SAPO 或停梯度 CISPO）；④ **掩码 $\mathcal{M}(y)$**（全双工打断窗 DuplexPO、丢弃全平局 DAPO）；⑤ **KL 锚定 $\beta_{\mathrm{KL}} D_{\mathrm{KL}}$**（防漂移与机械腔）；⑥ **梯度通道 $\nabla_\theta \ln \pi_\theta$**（黑盒对数导数、Gumbel-ST 直通 DiffRO 或连续速度场）。注：掩码离散扩散音频模型（如 `DIFFA-2`）无精确逐 token 似然，须走变分对偶优化 VRPO，归口[第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)。

![图123 音频强化学习与偏好优化二维机制图谱（采样模式与信用梯度粒度四象限）](../figures/fig123_concept_audio_rl_taxonomy.png)

**三步读懂图 123**：① 横轴区分采样方式（左离线静态、右在线探索），纵轴区分梯度精细度（下黑盒优势、上精细掩码/直通/连续流）；② 下半区为两大基座——离线 DPO/SimPO/KTO 与在线 GRPO/GSPO；③ 上半区是音频专精跃迁——左侧 DiffRO 跳过声码器直通 token，右侧汇聚音频原生流匹配 RL（`FlowTTS-GRPO` + `DiffusionNFT`）、全双工 `DuplexPO` 与声学锚定 `MGRD / AudioRubrics`。

![图 13-ARCH-1：在线音频强化学习四大架构全景（verl-omni GRPO-GSPO / DiffRO / FlowTTS-GRPO / DuplexPO-MGRD）](../figures/svg/svg_arch_ch13_audio_rl_verl_diffro_duplexpo.svg)

**图 13-ARCH-1 1-2-1 架构剖析**：

- **1 句全局总括**：上排展开 `verl-omni` 在线组采样、多维可验证裁判工厂与免独立 Critic 的 GRPO/GSPO 主干闭环；下排并列离散直通、连续流匹配与双工防失明三大音频特化路线。
- **2 条核心机制**：① **主干在线闭环**——单条 Prompt 并行采 $G$ 条音频轨迹，先经 DAPO 过滤 $\sigma_R = 0$ 平局空转组，再交“ASR WER + 韵律/情感 + 声纹 `SIM-o` + 动态 Rubric”复合裁判打分，经组内优势归一化或 GSPO 序列比更新权重并回锚参考分布 $\pi_{\mathrm{ref}}$；② **三大音频特化分流**——离散编解码器 TTS 走 **DiffRO**（Gumbel-ST 跳声码器直通冻结多任务感知器 MTR），连续流匹配 TTS 走 **`FlowTTS-GRPO`（ODE 步间加噪转 SDE）或 `DiffusionNFT`（前向速度场正拉负推保高频）**，全双工与长思考走 **`DuplexPO`（仅关键窗 $W_i$ 放行 FCDR）+ `MGRD`（反事实遮音防文本捷径）**。
- **1 条工程红线**：单靠 WER 奖励必诱发 `142 Hz` 机器人平调投机，且多卡联训 Talker 必用 ZeRO-2、MoE 主干必切 GSPO + SAPO/CISPO。

<a name="sec-13-1-2"></a>

### 13.1.2 极简序列决策 MDP、重要性比率与 PPO 裁剪（式 `13-1`、`13-2`）

把自回归语音生成写成有限步马尔可夫决策过程（MDP）：提示 $x$ 固定，第 $t$ 步状态为历史前缀 $s_t = (x, a_{1:t-1})$，动作 $a_t$ 为当前采样的离散 token，策略 $\pi_\theta(a_t \mid s_t)$ 就是输出层 Softmax 概率，整句吐完由外部验证器发放回报 $R(x, a_{1:T})$。利用对数导数恒等式可推得标准策略梯度（REINFORCE）：

$$
\pi_\theta(a_{1:T}\mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t),
\qquad
\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\right]
= \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\sum_{t=1}^{T}\nabla_\theta \ln \pi_\theta(a_t \mid s_t)\right]
\tag{13-1}
$$

其中 $\pi_\theta(a_{1:T}\mid x)$ 为整句轨迹 $y = a_{1:T}$（共 $T$ 步）在提示 $x$ 下的联合采样概率，$a_t$ 与 $s_t$ 为第 $t$ 步动作与前缀状态，$R(x,y)$ 为外部验证器给出的整句标量回报，$\mathbb{E}_{y\sim\pi_\theta}[\cdot]$ 为对当前策略采样的期望。

音频采样很慢，不能采一批只更新一步。要复用旧快照 $\pi_{\mathrm{old}}$ 采好的轨迹连训多步，需两步配合：先用**重要性比率 $\rho_t = \pi_\theta / \pi_{\mathrm{old}}$** 修正新旧抽样概率差，再用 **PPO 悲观下界裁剪**把步幅锁进 $[1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}]$ 安全带（典型 $\varepsilon_{\mathrm{clip}} = 0.20$），防冷门高分动作比率暴涨把参数一步拉飞：

$$
\mathbb{E}_{y\sim\pi_\theta}[f(y)]
= \mathbb{E}_{y\sim\pi_{\mathrm{old}}}\!\left[\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{old}}(y\mid x)}\,f(y)\right],
\qquad
\rho_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)},
\qquad
L^{\mathrm{clip}}_t(\theta) = \min\!\Bigl(\rho_t\hat{A},\;\operatorname{clip}(\rho_t,\,1-\varepsilon_{\mathrm{clip}},\,1+\varepsilon_{\mathrm{clip}})\hat{A}\Bigr)
\tag{13-2}
$$

其中 $\hat{A}$ 为轨迹优势（好推差压）。**15 秒心算两道防线**：① 若某冷门词旧概率 `0.02`、新概率涨到 `0.30`，原始比率冲到 **`15×`**，正优势下 $\min(15, 1.2) = \mathbf{1.2}$ 立刻截断梯度保命；② 但注意**负优势漏洞**：当 $\hat{A} < 0$ 且 $\rho_t$ 因 MoE 路由抖动冲上 `15×` 时，$\min(15\hat{A}, 1.2\hat{A})$ 反而选中了**更负的未裁剪分支 $15\hat{A}$**，单步负梯度瞬间放大 15 倍！同时 200 步长音频哪怕每步只偏 `5%`，连乘比率高达 $1.05^{200} \approx \mathbf{1.7\times 10^4}$——这正是下文 GSPO 必须改为整句几何平均的伏笔。

<details data-pdf-mode="open-compact"><summary>推导证明：REINFORCE 对数导数恒等式与基线无偏降方差（式 13-1）</summary>

因回报 $R(x,y)$ 不显式依赖 $\theta$，展开期望得 $\nabla_\theta \sum_y \pi_\theta R = \sum_y \pi_\theta R \nabla_\theta \ln \pi_\theta$，代入链式法则导出式 `(13-1)`。对任意与动作无关的常数基线 $b(x)$，有 $\sum_y b(x)\nabla_\theta \pi_\theta = b(x)\nabla_\theta 1 = 0$，故减去基线严格无偏且大幅降方差（如回报 `100` 与 `101` 减去均值 `100.5` 后变为 `-0.5` 与 `+0.5`，方差骤降逾 4 万倍）。

</details>

<a name="sec-13-1-3"></a>

### 13.1.3 整数看透 GRPO 组内相对优势与 `ddof=0`（式 `13-3`）

传统 PPO 必须额外维护一颗同尺寸的价值网络（Critic）来算基线 $b(x)$，直接吃掉 `40%～50%` 显存。**组相对策略优化（GRPO）**用最干脆的办法省掉整个 Critic：对同一题并行采样 $G$ 条语音回复，拿**同组均值 $\mu_R$ 当基线**，再除以组内总体标准差 $\sigma_R$（分母除 $G$ 即 `ddof=0`，因这 $G$ 条就是当前更新的完整有限集合）：

$$
\mu_R = \frac{1}{G}\sum_{j=1}^{G} r_j,
\qquad
\sigma_R = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_j - \mu_R)^2},
\qquad
\hat{A}_j = \frac{r_j - \mu_R}{\sigma_R + \delta_r}
\tag{13-3}
$$

其中 $r_j$ 为第 $j$ 条轨迹的复合回报，$\delta_r \approx 10^{-8}$ 为防除零微项。

> **15 秒纯整数心算（GRPO 好推差压 vs 全平局零方差坍塌）**：
>
> - **正常有区分度的组**：同一题采样 4 条，裁判打分 **`[10, 8, 6, 0]`**。心算均值 $\mu_R = (10+8+6+0)/4 = \mathbf{6}$！
>   - 减去均值后相对偏差立现：**`[+4, +2, 0, -6]`**——第 1、2 条高于均线得正推力，第 3 条卡在均线原地不动，第 4 条拖后腿挨猛压（再除以组标准差 $\sqrt{(16+4+0+36)/4} = \sqrt{14} \approx 3.74$ 归一化，四项之和恒为 `0`）。
> - **全平局零方差坍塌**：一旦题目过易或过难，4 条打分变成 **`[10, 10, 10, 10]`**（或全 `0`）。均值是 `10`，每条减去均值全是 **`[0, 0, 0, 0]`**——整组优势归零、代理梯度彻底瘫痪！

![图 13-SVG 音频在线强化学习三核心机制：GRPO 组相对优势、1±ε 概率比裁剪窗与 DiffRO 直通梯度旁路及连续流路线](../figures/svg/svg_ch13_grpo_diffro.svg)

**三问读懂图 13-SVG**：① 左栏 `(a)` 展示 GRPO 同题采 $G=4$ 条靠组内均值与 `ddof=0` 标准差直接省去 Critic（图中采用 `[0, 1]` 归一化分 `[1.0, 0.8, 0.6, 0.0]`，$\mu=0.60,\ \sigma=0.374$，与上文 `[10, 8, 6, 0]` 同比例缩放，标准化优势 $\hat{A}_j$ 完全不变）；② 中栏 `(b)` 展示 `1 ± ε` 安全裁剪窗（正优势右上截断、负优势左下截断，但负优势右上放行）；③ 右栏 `(c)` 展示 DiffRO 的 Gumbel-ST 直通梯度旁路，以及底部衔接到连续流匹配 TTS 的两条音频原生路线（`FlowTTS-GRPO` 与 `DiffusionNFT`）。

---

<a name="sec-13-2"></a>

## 13.2 在线可验证强化学习、音频原生流匹配 RL 与可微 DiffRO

<a name="sec-13-2-1"></a>

### 13.2.1 GRPO 目标、零方差空转账与“机场念经”解药（式 `13-4`～`13-7`）

在音频可验证奖励强化学习（RLVR，Shao et al., `arXiv:2402.03300`）中，单条轨迹回报由**任务精度**（如 ASR 的 $1 - \mathrm{WER}$ 或事件定位时间交并比 $\mathrm{tIoU}$）、**格式检查**与**反作弊惩罚**加权构成：

$$
\begin{aligned}
R(x, y_j) &= \lambda_{\mathrm{acc}}\, R_{\mathrm{acc}}(x, y_j) + \lambda_{\mathrm{fmt}}\, R_{\mathrm{fmt}}(y_j) - \lambda_{\mathrm{pen}}\, R_{\mathrm{pen}}(y_j), \\
R_{\mathrm{ASR}} &= \max\!\left(0,\, 1 - \mathrm{WER}(y_j, y^*)\right), \qquad
\mathrm{tIoU}\!\left([t_s, t_e], [t_s^*, t_e^*]\right) = \frac{\max\!\left(0,\, \min(t_e, t_e^*) - \max(t_s, t_s^*)\right)}{\max(t_e, t_e^*) - \min(t_s, t_s^*)}
\end{aligned}
\tag{13-4}
$$

其中 $\lambda_{\mathrm{acc}}, \lambda_{\mathrm{fmt}}, \lambda_{\mathrm{pen}}$ 为非负权重，$R_{\mathrm{acc}}, R_{\mathrm{fmt}}, R_{\mathrm{pen}}$ 分别对应精度、格式与反作弊惩罚项；$y^*$ 为标准参考答案，$[t_s, t_e]$ 与 $[t_s^*, t_e^*]$ 分别为预测与真值声学事件起止时间窗。

把式 `(13-3)` 的组相对优势 $\hat{A}_j$、逐 token 裁剪代理，以及恒非负的 **Schulman $k_3$ KL 散度估计**（利用凸不等式 $x - \ln x - 1 \ge 0$，在 $x = \pi_{\mathrm{ref}}/\pi_\theta = 1$ 时精确归零、偏离任一方向均为正罚）合在一起，构成完整的 GRPO 目标：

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

其中 $\rho_{j,t} = \pi_\theta / \pi_{\mathrm{old}}$，$\lvert y_j\rvert$ 为轨迹长度，$\varepsilon_{\mathrm{clip}} \approx 0.20$，$\beta_{\mathrm{KL}} \ge 0$。在 `E13-01` 的 4 条问答算例（`[1, 1, 0, 0]`）中，优势为 `[+1, +1, -1, -1]`，仅越出 `[0.8, 1.2]` 的 2 个 token 被裁剪，其余 10 个 token 正常更新；一旦变成全对 `[1, 1, 1, 1]`，纯代理梯度立刻归零。

**15 秒心算零方差空转账（式 `13-6`）**：对通过率为 $p$ 的二元题采样 $G$ 条，全对概率 $p^G$、全错概率 $(1-p)^G$，两者互斥相加就是整组坍塌空转率：

$$
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G,
\qquad
U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G
\tag{13-6}
$$

其中 $p \in [0, 1]$ 为单题二元通过率，$G$ 为同组并行采样条数，$U_{\mathrm{eff}}$ 为非平局有效算力利用率。

- **中等难度 $p = 0.5, G = 8$**：全平局概率仅 $2 \times 0.5^8 \approx \mathbf{0.8\%}$，超过 **`99%`** 的采样组都在有效干活；
- **过易 $p = 0.95$（或过难 $p = 0.05$），$G = 8$**：单是全对概率就高达 **$0.95^8 \approx \mathbf{66\%}$**——**整整三分之二昂贵的音频采样算力都在空转**！而就算侥幸没全平局，若 4 条 WER 仅差 `0.1%`（`[0.960, 0.959, 0.960, 0.960]`），除以极小标准差又会把微弱噪声放大成满额梯度。解药直指下文 **DAPO 动态丢弃平局组** 与 **Dr. GRPO 删去分母标准差**。

**回到开篇的“机场念经机器人”：如何治好唯 WER 奖励投机？** 学术实证 [WaveRL（`arXiv:2612.18324`）](https://arxiv.org/html/2612.18324v1) 也发现：在 500 条语音里硬塞 `0.5～3 s` 静音、字词不变时，冻结教师的原始似然奖励竟随静音时长虚增。在配套实验 `E13-02` 与 Lab 05 的双轴教学响应面中，把韵律自然度分 $R_{\mathrm{pro}}$ 与词错率 $\mathrm{WER}$ 映射为 `[1, 5]` 模拟自然度标尺 $S$：

$$
S = \operatorname{clip}\!\left(2.65 + 1.85\,R_{\mathrm{pro}} + 0.50\,(0.20 - \mathrm{WER}),\,1,\,5\right) \tag{13-7}
$$

其中 $R_{\mathrm{pro}}$ 随清晰度上升、随机械拖腔平方塌缩，而单纯拉高拖腔虽能让代理 $\mathrm{WER}$ 继续走低，却拖垮 $1.85\,R_{\mathrm{pro}}$ 项令 $S$ 倒跌（式 `(13-7)` 为教学代理标尺，不等同真人听测）。想杜绝这种“刷低 WER、毁掉听感”的投机，工程上必须三管齐下：① **复合多维奖励护栏**——把 WER 与韵律自然度、语速分布、说话人相似度 `SIM-o` 绑定监控（第 5 章 §5.5 四维短板护栏）；② **保留温和 KL 锚定**（开放发声模型不能照搬纯数学推理把 $\beta_{\mathrm{KL}}$ 设为 `0`）；③ **必须抽样做同组真人盲听**，绝不把单一代理分下降当成听感提升。

> **10 秒亲耳验证（`toy 09`）**：在终端运行 `.venv/bin/python scripts/omni_lab.py toy 09`（支持 `--in your_voice.wav`），10 秒内亲耳对比“唯 WER 刷分念经机器人”与“开启韵律 + KL 护栏的自然人声”！

![图56 GRPO 组相对优势零方差坍塌 U 形墙与单一 WER reward hacking 剪刀叉对比](../figures/fig56_ch11_grpo_zero_variance_collapse.png)

**三步读懂图 56**：① 左栏 U 形墙显示 $p=0.95, G=8$ 时 `66.3%` 样本组失去代理梯度；② 右上栏单 WER 路线虽把词错率压到更低（`2.9%` vs `4.4%`）；③ 右下栏自然度却在第 9 步见顶后一路倒跌，形成典型“WER 越低、人声越僵”的剪刀叉，叠加韵律与 KL 护栏后方能双赢。

**对比试听组 1：真实录音机械拖腔与自然流畅对照**（基于 `zh_female_clean.wav` 确定性加工，共享增益 `1.06`，[`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)，试听前请调低音量）：

| 试听音频链接（16 kHz 单声道，共享增益） | 时长 | RMS / 峰值（dBFS） | 秒级听辨线索与声学实测 |
|---|---:|---|---|
| [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav) | `3.20 s` | `-17.4` / `-4.1` | 拖慢 `1.46×` 的机器顿读腔：硬切 `240 ms` 停顿、经 `175 Hz` 平调压平后 $f_0$ 标准差仅 **`16.9 Hz`** |
| [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav) | `2.20 s` | `-17.0` / `-1.4` | 自然流畅真实女声对照（标称停顿 `60 ms`），保留自然语调起伏，$f_0$ 标准差 **`54.7 Hz`** |

#### Case-05：GRPO 单 Step 4 条真实 WAV Rollout 组内归一化走查表

把单 Step 同题采出的 4 条真实 WAV Rollout（`o_1～o_4`）并排送进“唯 WER 单裁判”与“WER + 韵律 + 连续度 + KL 多维复合裁判”，纯整数即可看清为何少拧一颗韵律螺丝就会把念经机器推上神坛：

| Rollout 轨迹（点击试听 `16 kHz` WAV） | 听感与声学表征 | 唯 WER 裁判分 / $\hat{A}_{\mathrm{WER}}$（$\mu=7, \sigma=3$） | 多维复合裁判分 / $\hat{A}_{\mathrm{multi}}$（$\mu=6, \sigma\approx 2.83$） |
|---|---|---:|---:|
| **`o_1`** [ch10_prosody_kl_guarded_natural.wav](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav)（`2.20 s`） | 自然女声，抑扬流畅（$f_0$ 标准差 `54.7 Hz`） | `8` / `+0.33`（次优） | **`10`** / **`+1.41`**（唯一强正推力） |
| **`o_2`** [ch10_wer_reward_hacking_robotic.wav](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav)（`3.20 s`） | `240 ms` 硬停顿平调念经腔（$f_0$ 标准差 `16.9 Hz`） | **`10`** / **`+1.00`**（被推上神坛！） | **`6`** / **`0.00`**（钉回零优势不再获赏） |
| **`o_3`** [ch10_grpo_collapse_high_temp_jitter.wav](../codes/chapters/ch10/audio/ch10_grpo_collapse_high_temp_jitter.wav)（`2.56 s`） | 高温 `40 ms` 颤振与两处三连重复卡顿 | `2` / `-1.67`（压制） | **`2`** / **`-1.41`**（满额负向压制） |
| **`o_4`** [ch10_gspo_aligned_smooth_speech.wav](../codes/chapters/ch10/audio/ch10_gspo_aligned_smooth_speech.wav)（`2.56 s`） | 平滑达标连续语流对照 | `8` / `+0.33` | **`6`** / **`0.00`**（均线持平） |

**10 秒复算核对**：多维复合分 `[10, 6, 2, 6]` 的均值 $\mu = (10+6+2+6)/4 = \mathbf{6}$，`ddof=0` 标准差 $\sigma = \sqrt{(16+0+16+0)/4} = \sqrt{8} \approx \mathbf{2.83}$，归一化优势 $\hat{A} = [+4/2.83,\ 0,\ -4/2.83,\ 0] \approx [\mathbf{+1.41,\ 0,\ -1.41,\ 0}]$。唯 WER 裁判把平调念经 `o_2` 捧成组内第一（`+1.00`）；切到多维复合裁判后，念经 `o_2` 被精准钉回 `0`，全部正梯度只流向自然女声 `o_1`！

<details data-pdf-mode="open-compact"><summary>扩展阅读：Schulman k3 方差性质与 2025–2026 音频 RLVR 代表系统</summary>

1. **Schulman $k_3$ 性质**：记 $p=\pi_\theta, q=\pi_{\mathrm{ref}}, \rho_{\mathrm{ref}}=q/p$。由 $\mathbb{E}_p[\rho_{\mathrm{ref}}]=1$ 知 $\mathbb{E}_p[k_3]=D_{\mathrm{KL}}(p\|q)$；在 $\Delta_\rho=\rho_{\mathrm{ref}}-1$ 邻域内 $k_3 = \frac{1}{2}\Delta_\rho^2 + O(\Delta_\rho^3)$ 消去了一阶涨落，近参考时方差远低于 $-\ln\rho_{\mathrm{ref}}$，但极端偏移处仍可能出现大尾部（完整证明见[附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)）。
2. **2025–2026 音频 RLVR 系统**：理解推理方向包括 **R1-AQA**（`2503.11197`，MMAU `64.5%`）、**R1-Omni**（`2503.05379`）、**SARI**（`2504.15900`）、**EchoInk-R1**（`2505.04623`）、**Audio-Thinker**（`2508.08039`）、**Audio-DeepThinker**（`2604.18187`，MMAR `74.0%` / MMAU `78.5%`）与 **AudioRubrics-7B**（`2608.02831`，MMAU `78.0%` / MMAR `65.8%`）；生成与同传方向包括 **F5R-TTS**（`2504.02407`）、**Hibiki-Zero**（`2602.11072`）与零人工标注自监督 **Audio-R1**（`2610.34609`，MMAR `70.3%`）。

</details>

<a name="sec-13-2-2"></a>

### 13.2.2 GSPO 序列级重要性比率与 MoE 专家跳槽解药（式 `13-8`、`13-9`）

当模型跨入稀疏混合专家（MoE，如 `Qwen3-Omni-30B-A3B` 128 选 8）后，token 级 GRPO 会撞上**专家跳槽抖动**：门控权重微调万分之一，某些边界 token 就可能突然从专家 A 跳到专家 B，令单步对数概率瞬变 $\pm 1.5$、比率飙升数十倍。**组序列策略优化（GSPO，Zheng et al., `arXiv:2507.18071`）** 改用整句长度归一化的**几何平均比率 $s_j(\theta)$**，让整句所有 token 共享同一权重：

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

其中 $s_j(\theta)$ 为整句逐 token 比率的几何均值，$\varepsilon_{\mathrm{GSPO}} \approx 4\times 10^{-4}$ 为序列级裁剪半径；对未裁剪项求导可得整句共享同一权重的策略梯度：

$$
\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}(\theta)
= s_j(\theta)\, \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta\!\left(y_{j,t}\mid x, y_{j,<t}\right)
\tag{13-9}
$$

其中 $\lvert y_j\rvert$ 为轨迹长度（序列越长，$\varepsilon_{\mathrm{GSPO}}$ 须按 $O(1/L)$ 缩窄；若在 `L=500` 时照搬 `0.20`，整句联合比率将膨胀至 $1.2^{500}$）。

**为什么必须用几何平均而非算术平均？（15 秒杀手锏心算）**：设相邻两步因专家跳槽出现正负抵消的对数偏移 `+1.5` 与 `-1.5`，对应比率为 `4.48` 与 `0.22`。算术平均高达 `(4.48 + 0.22)/2 = 2.35`，高尖峰根本消不掉；而**几何平均**等于 $\sqrt{4.48 \times 0.22} = e^{(+1.5 - 1.5)/2} = \mathbf{1.00}$，正负跳变在指数内精确抵消！在 `E13-03` 稀疏 MoE 仿真（$L=128$）中，token 级 GRPO 尖峰冲到 **`63.7×`**，GSPO 将比率标准差压缩 **`33×`** 至 **`0.03`**、峰值驯服在 **`1.12`**。若整句发生单边同向路由漂移，仍须监控序列长度与分布漂移。

![图151 MoE 音频强化学习稳定性对比：Token 级 GRPO 路由尖峰 vs 序列级 GSPO 几何均值平滑](../figures/fig151_concept_grpo_vs_gspo_moe_routing.png)

**三步读懂图 151**：① 左栏 `(a)` 仅 `y3` 与 `y6` 发生两次专家跳槽，token 级 GRPO 就耸起 `3.28` 与 `3.22` 红色尖峰撕裂梯度；② 右栏 `(b)` 经 8 步几何平均压缩至约 `1.14`；③ 实际生产切入实测窄窗 $\varepsilon_{\mathrm{GSPO}} \approx 4\times 10^{-4}$ 即可稳锁稀疏 MoE。

**对比试听组 2：帧级抖动卡顿与平滑对照**（基于 `en_expressive_fast.wav` 确定性加工，共享增益 `0.84`，[`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)，仅作听感机制示意，试听前请调低音量）：

| 试听音频链接（16 kHz 单声道，共享增益） | 时长 | RMS / 峰值（dBFS） | 秒级听辨线索与声学实测 |
|---|---:|---|---|
| [ch10_grpo_collapse_high_temp_jitter.wav](../codes/chapters/ch10/audio/ch10_grpo_collapse_high_temp_jitter.wav) | `2.56 s` | `-18.3` / `-1.4` | `40 ms` 帧级音高颤振、振幅抖动及 `0.86–1.06 s`、`1.62–1.82 s` 两处三连重复卡顿（$f_0$ 跳变 RMS `105 Hz`） |
| [ch10_gspo_aligned_smooth_speech.wav](../codes/chapters/ch10/audio/ch10_gspo_aligned_smooth_speech.wav) | `2.56 s` | `-18.2` / `-3.4` | 原始平滑真实英语对照（同口径跳变 RMS `100 Hz`），重点听辨两处时间窗的连续度反差 |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?embed=1" data-sim-title="Lab 5 互动微模拟器：GRPO/GSPO、DiffRO 温度权衡与 WER 韵律对齐">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 5 GRPO/GSPO、DiffRO 与 WER 韵律对齐实验室
      <span class="sim-embed-sub">联动 §13.2.1–§13.2.3：亲手听辨 WER 投机平调、触发 GRPO 零方差坍塌、对比 GSPO 路由平滑与 DiffRO 温度甜蜜点</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 5 三步剧本**：① 点击 **`反例 B`**（Tab 1）亲耳对比自然人声与唯 WER `142 Hz` 机器人平调；② 点击 **`反例 A`**（Tab 2）看全平局梯度归零，再切 Tab 3 对比 MoE 跳槽下的 GRPO 尖峰与 GSPO 平滑；③ 读完 §13.2.3 后在 Tab 4 拖动 $T_g \in [0.1, 4.0]$ 验证温度甜点。

<a name="sec-13-2-3"></a>

### 13.2.3 DiffRO 直通 Gumbel-Softmax 可微 token 奖励优化（式 `13-10`、`13-11`）

在离散编解码器 TTS（如 `CosyVoice 3`，`2505.17589`）中，传统在线 RL 每采一条都要先解码回 `24 kHz` 波形再送 Whisper 打分，慢如蜗牛且方差极高。**可微奖励优化（DiffRO，Gao et al., `arXiv:2507.05911`）** 直接在离散语音 token 空间冻结一个多任务感知器（MTR，同步评 ASR / SER / SQA / 说话人属性），并用 **Gumbel-Softmax 直通估计器（ST）** 跳过声码器直接把梯度穿回策略对数几率 $\mathbf{z}_t$：

$$
\tilde{y}_{t,v} = \frac{\exp\!\left((z_{t,v} + g_{t,v}) / T_g\right)}{\sum_{v'=1}^{V}\exp\!\left((z_{t,v'} + g_{t,v'}) / T_g\right)},
\qquad
\hat{\mathbf{y}}_t^{\mathrm{ST}} = \operatorname{one\_hot}\!\left(\arg\max_v \tilde{y}_{t,v}\right) + \tilde{\mathbf{y}}_t - \operatorname{sg}\!\left(\tilde{\mathbf{y}}_t\right)
\tag{13-10}
$$

其中 $z_{t,v}$ 为策略对数几率、$g_{t,v} = -\ln(-\ln u_{t,v})$ 为标准 Gumbel 噪声、$T_g > 0$ 为松弛温度、$\operatorname{sg}(\cdot)$ 表示停梯度。将硬独热直通查表嵌入 $\tilde{\mathbf{e}}_t = (\hat{\mathbf{y}}_t^{\mathrm{ST}})^\top \mathbf{E}_{\mathrm{MTR}}$ 送入冻结多任务感知器 MTR，可写出总损失与软雅可比梯度：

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

其中 $w_k$ 为各项感知任务权重、$\beta_{\mathrm{KL}}$ 为参考分布锚定系数。**直通估计器就一句话**：前向算损失时 $\tilde{\mathbf{y}}_t - \operatorname{sg}(\tilde{\mathbf{y}}_t) = 0$，送进冻结 MTR 的是纯硬独热 token；反向求导时只剩 $+\tilde{\mathbf{y}}_t$ 活着，梯度借道软 Softmax 完好穿回 $\mathbf{z}_t$！

原论文 Table 2 报告 DiffRO 在 `CosyVoice 2.0-SFT` 上把英文 `seed-tts-eval` WER 从 `4.26%`（DPO 为 `3.28%`）压至 **`2.57%`**。关键旋钮在于温度 $T_g$（`E13-04`）：$T_g = 0.1$ 过冷会让直通方差飙到 REINFORCE 基线的 **`23×`**；$T_g = 4.0$ 过热又导致前向失真、偏差激增；**$T_g \in [0.5, 1.0]$ 是最佳作业甜点**（$T_g = 1.0$ 时直通与纯软方差分别低于 REINFORCE `1.3×` 与 `5.1×`，梯度方向余弦 `0.97`）。此外，冻结 MTR 只看离散 token，仍须抽检解码波形以防声码器还原失真。

![图57 DiffRO 温度权衡（前向离散度与反向直通方差）及音频原生离散直通与流匹配/扩散 RL 三路线对比](../figures/fig57_ch11_diffro_gumbel_temp.png)

**三步读懂图 57**：① 左栏 `(a)` 绿/蓝线与红虚线（REINFORCE 基线）直观展示温度剪刀叉——低温方差冲天、高温前向失真；② 淡绿带 $T_g \in [0.5, 1.0]$ 双双压过基线红线，为工程甜点；③ 右栏 `(b)` 并列音频原生三路线：`DiffRO`（离散 token 直通）、`FlowTTS-GRPO`（连续流加噪求似然）与 `DiffusionNFT`（前向速度场正拉负推）。

<a name="sec-13-2-4"></a>

### 13.2.4 策略门控升级（DAPO / Dr. GRPO / SAPO / CISPO）与音频原生流匹配 RL

**一、GRPO 家族四大精准手术（`DAPO` / `Dr. GRPO` / `SAPO` / `CISPO`）**

以下四套升级仅在原版 GRPO 式 `(13-5)` 上拧动一两枚旋钮，就逐一拆掉了音频 RL 的四大隐患（SAPO 温度记为 $\tau_{\mathrm{sapo}}$，区别于连续流时间 $\tau \in [0, 1]$）：

| 算法与出处 | 相对原版 GRPO 的核心改动 | 专治的音频 RL 病灶 |
|---|---|---|
| **DAPO**（`2503.14476`） | 非对称裁剪 `[0.80, 1.28]` + 动态丢弃 $\sigma_R=0$ 组 + 全局 token 聚合 | 探索熵坍缩、全平局算力空转、长错句惩罚稀释 |
| **Dr. GRPO**（`2503.20783`） | $1/\lvert y_j\rvert$ 改固定 $1/L_{\max}$；删分母 $\sigma_R$，用 $A_j = r_j - \mu_R$ | 长错句“凑废话”摊薄负罚、近乎平局噪声放大 |
| **SAPO**（`2511.20347`） | 连续软门控 $4\sigma(\tau_{\mathrm{sapo}}(\rho-1))(1-\sigma(\cdot))$ 替代硬 `clip` | 稀疏 MoE 比率越界触发硬截断零梯度死区 |
| **CISPO**（`2506.13585`） | $\operatorname{sg}(\operatorname{clip}(\rho)) \cdot \hat{A}_j \ln\pi_\theta$（权重封顶、导数不断流） | 硬裁剪截断关键纠错 token 梯度 |

**SAPO 为何前面乘 `4`？** 中心点 $\rho = 1$ 处 $\sigma(0)(1-\sigma(0)) = 0.5 \times 0.5 = 0.25$，乘 `4` 刚好把无偏离权重归一为 `1.0`；哪怕比率冲到 `1.5`，GRPO 与 DAPO 早已骤降归 `0` 成死区，SAPO（$\tau_{\mathrm{sapo}}=4$）仍平滑留着 `0.42` 权重，CISPO 则封顶于 `1.28` 并保留 $\nabla\ln\pi_\theta$ 通道。另注：`DAPO` / `CISPO` 在纯数学推理中常置 $\beta_{\mathrm{KL}} = 0$，但在开放语音合成（如 GRPO for LLM-TTS）上须保留温和 KL 或韵律护栏防机械念经。

![图158 GRPO、DAPO、SAPO 与 CISPO 梯度门控曲线及 Dr. GRPO 消除长错句惩罚稀释对比](../figures/fig158_ch10_rl_gate_dapo_sapo_cispo.png)

**三步读懂图 158**：① 左栏 `(a)` 对比四套门控在 $\rho > 1.20$ 后的分叉——GRPO/DAPO 硬断成零，SAPO 平滑衰减，CISPO 封顶不断流；② 右栏 `(b)` 展示错答长度从 `40` 拉到 `400` 时，原版 GRPO 单步负罚被稀释 `10×`，而 Dr. GRPO 拉成水平直线堵死“凑废话”漏洞；③ 选型直觉：MoE 推理优先 `GSPO + SAPO/CISPO`，离散 TTS 优先 `Dr. GRPO + 多维护栏`。

**二、填平断崖：音频原生流匹配 RL 的离散一步直觉（`FlowTTS-GRPO` 与 `DiffusionNFT`）**

[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2)的 OT-CFM 语音合成沿正向流时间 **$\tau \in [0, 1]$**（$\tau = 0$ 纯噪声 → $\tau = 1$ 清晰语音）走确定性常微分方程（ODE）：好比**焊死在铁轨上的火车**，起点一定、每一步下一站坐标完全写死，因此没有“选这条路的概率密度”可算，常规 GRPO 根本接不上去。2026 年音频原生流匹配强化学习收敛出两条极清晰的路径：

1. **`FlowTTS-GRPO`（`arXiv:2606.23190`，Interspeech 2026）——每步故意加一点小高斯随机噪声**：
   核心思想极其直观，不必一上来就被反向随机微分方程吓住：既然确定性一步预测 $\hat{\mathbf{x}}_{\tau + \Delta\tau}$ 没有概率密度，那就**每一步在原本写死的落点上，故意加一点方差可控的小高斯噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I})$**：
   $$\mathbf{x}_{\tau + \Delta\tau} = \hat{\mathbf{x}}_{\tau + \Delta\tau}(\theta) + \sigma\,\boldsymbol{\epsilon}, \qquad \pi_\theta(\mathbf{x}_{\tau+\Delta\tau} \mid \mathbf{x}_\tau) = \mathcal{N}\!\left(\hat{\mathbf{x}}_{\tau+\Delta\tau}(\theta),\; \sigma^2\mathbf{I}\right)$$
   其中 $\hat{\mathbf{x}}_{\tau+\Delta\tau}(\theta)$ 为策略预测均值、$\sigma$ 为可控步噪标准差：一旦落点变成明确的高斯分布，就立刻有了闭式对数概率 $\ln\pi_\theta = -\frac{\|\mathbf{x}_{\tau+\Delta\tau} - \hat{\mathbf{x}}_{\tau+\Delta\tau}(\theta)\|_2^2}{2\sigma^2} + \mathrm{const}$！新策略的预测落点越靠近高分采样轨迹，新旧概率比 $\rho = \pi_\theta / \pi_{\mathrm{old}}$ 就越高，外部不可微的 WER 与 `SIM-o` 裁判马上无缝接进 GRPO！**15 秒直觉验证**：若真实采到的高分点是 `0.88`，旧策略预测落在 `0.91`（偏了 `0.03`）、新策略拉近到 `0.90`（只偏 `0.02`），新策略的高斯密度立刻抬高约 `8%`（$\rho \approx 1.08$），直接获正强化。唯一代价是步噪 $\sigma$ 太大易磨糊高频辅音，且多步采样开销较高（连续时间等价反向 SDE 与 Tweedie 得分推导收进下方折叠进阶）。

2. **`DiffusionNFT`（`arXiv:2509.16117`，ICLR 2026 Oral）——前向速度场正拉负推，零 SDE 噪声**：
   直接留在前向直线流速度监督里，按归一化奖励 $r_j \in [0, 1]$ 构造正例速度 $\mathbf{v}_\theta^+$ 与负例速度 $\mathbf{v}_\theta^-$：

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
\tag{13-11a}
$$

其中 $\mathbf{u}_\tau$ 为直线流目标速度，$\beta_{\mathrm{nft}} > 0$ 为推拉步长。**负号反推直觉一目了然**：高分正例（$r_j = 1$）中 $\mathbf{v}_\theta^+ = (1-\beta)\mathbf{v}_{\mathrm{old}} + \beta\mathbf{v}_\theta$ 带**正号**，最小化误差把 $\mathbf{v}_\theta$ **拉向**好样本；低分负例（$r_j = 0$）中 $\mathbf{v}_\theta^- = (1+\beta)\mathbf{v}_{\mathrm{old}} - \beta\mathbf{v}_\theta$ 带**负号**，想减小误差就只能把 $\mathbf{v}_\theta$ **推离**坏样本（例如目标 `1.0`、旧速度 `0.8`、$\beta = 0.5$ 时，负例靠近 `1.0` 误差高达 `0.09`，反向逃离至 `0.6` 误差骤降至 `0.01`）。它彻底免去反向 SDE 撒噪，天然保高频擦音且兼容少步蒸馏（同类还有 **F5R-TTS** `2504.02407` 与 **DMOSpeech 2** `2507.14988`），但对奖励排序噪声更敏感。

<details data-pdf-mode="open-compact"><summary>进阶推导：FlowTTS-GRPO 连续时间反向 SDE、Tweedie 得分与奇异边界（式 13-11b）</summary>

原论文及视觉先驱 **Flow-GRPO**（`2505.05470`）/ **DanceGRPO**（`2505.07818`）习惯采用逆向去噪时间轴 $\tau_{\mathrm{rev}} = 1 - \tau$（从 `1` 纯噪声走向 `0` 清晰语音，下方公式按原论文记号写作 $\tau \in (0, 1)$，与正向流时间互为 $1 - \tau$ 镜像）。在插值 $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau\boldsymbol{\epsilon}$ 下，由 Tweedie 恒等式导出边际得分 $\nabla_{\mathbf{x}_\tau}\ln p_\tau = -[\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta]/\tau$，代入与原 ODE 保持相同边际分布的等价反向 SDE 并做 Euler–Maruyama 离散，导出显式转移均值与步级对数似然：

$$
\begin{aligned}
d\mathbf{x}_\tau &= \left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) - \frac{\sigma_\tau^2}{2}\,\nabla_{\mathbf{x}_\tau}\ln p_\tau(\mathbf{x}_\tau)\right]d\tau + \sigma_\tau\, d\bar{\mathbf{w}}_\tau, \\
\boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau) &= \mathbf{x}_\tau - \left[\mathbf{v}_\theta(\mathbf{x}_\tau, \tau) + \frac{\sigma_\tau^2}{2\tau}\bigl(\mathbf{x}_\tau + (1-\tau)\mathbf{v}_\theta(\mathbf{x}_\tau, \tau)\bigr)\right]\Delta\tau, \\
\ln \pi_\theta(\mathbf{x}_{\tau-\Delta\tau} \mid \mathbf{x}_\tau)
&= -\frac{\|\mathbf{x}_{\tau-\Delta\tau} - \boldsymbol{\mu}_\theta(\mathbf{x}_\tau, \tau)\|_2^2}{2\sigma_\tau^2 \Delta\tau} + \mathrm{const}
\end{aligned}
\tag{13-11b}
$$

**双端奇异边界**：逆向终点 $\tau_{\mathrm{rev}} \to 0^+$ 时 $1/\tau$ 发散、$\sigma_\tau \to 0^+$ 时分母 $2\sigma_\tau^2\Delta\tau \to 0$ 引爆比率，工程上常取 $\sigma_\tau = a\sqrt{\tau/(1-\tau)}$ 并跳过最末一步。跨模态视觉 `Flow-GRPO` 不可直接硬套音频，须按 `FlowTTS-GRPO` 重调噪声表并绑定[第 5 章 §5.5](05_tts-speech-generation.md#sec-5-5)四维护栏。

</details>

<a name="sec-13-2-5"></a>

### 13.2.5 音频强化学习算法选型对照与章节边界

| 算法家族与代表 | 样本与参考需求 | 核心优势 | 核心注意点 | 最适场景 |
|---|---|---|---|---|
| **DPO / SimPO / KTO**（第 12 章） | 离线静态对或单条日志 | 实现简、无在线采样开销 | 静态上限；长语音选 SimPO | Talker 稳态、破音点踩修复 |
| **GRPO / DAPO / Dr. GRPO** | 在线组采样 + 验证器 | 省 Critic、直连 WER/`tIoU` | 动态过滤平局组 + 韵律护栏 | 稠密声学问答、离散 LLM-TTS |
| **GSPO / SAPO / CISPO** | 在线组采样 | 抹平 MoE 跳槽与硬裁剪死区 | 校准窄窗 $\varepsilon_{\mathrm{GSPO}} \approx 4\times 10^{-4}$ | 稀疏 MoE（如 `30B-A3B`）长推理 |
| **DiffRO**（`2507.05911`） | 冻结 MTR + Gumbel-ST | 跳过声码器直传离散 token | 温度守 `[0.5, 1.0]`，抽检波形 | 离散编解码器 TTS 多任务对齐 |
| **FlowTTS-GRPO / DiffusionNFT** | 连续流匹配速度场 | 音频原生对齐连续潜变量 | 控步噪保高频 / 守排序质量 | OT-CFM / Rectified Flow 语音合成 |
| **DuplexPO / MGRD / AudioRubrics** | 关键窗 / 锚定 / Rubric RM | 解耦打断、去文本捷径与答题机 | 核对窗口边界与声学裁判校准 | 全双工打断、长思考与自然对话 |

注：采用 **VRPO**（`LLaDA 1.5`，`2505.19223`）的掩码离散扩散音频模型 **DIFFA-2**（`2601.23161`）归口[第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)与[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)。

---

<a name="sec-13-3"></a>

## 13.3 全双工对齐、声学锚定、后 RLVR RLHF 与分布式显存总账

> **分层阅读提醒**：**§13.3.1～§13.3.3 `[★★ 进阶选读]`** 聚焦全双工时序手术、声学锚定与后 RLVR 对话 RLHF，首遍可只看结论与图示；**§13.3.4 `[★ 核心必读]` 分布式显存总账与 DeepSpeed ZeRO-3 音频头防死锁红线为所有读者必读**。多卡脚本见 [HB-03 §2](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md#sec-2) 与 [HB-07 营 3](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-03)。

<a name="sec-13-3-1"></a>

### 13.3.1 `[★★ 进阶选读]` DuplexPO 动态关键窗口解耦与全双工时机对齐

全双工 RL 的核心矛盾在于**智力与交互动力学权衡**：若把打断、抢话的时序奖励无差别回传给整段对话，语言内容位置的权重会被拉偏。继 **WavReward**（`2505.09558`）、**ORISE**、**Dual-Axis GRM**（`2604.14920`）与 **Multi-Faceted Interactivity Alignment**（`2606.11167`）之后，**DuplexPO**（Li et al., `arXiv:2607.07148`）将接话误差 $|e|$、打断拖尾帧数 $n_{\mathrm{tail}}$、回馈保持与碎语正则编入因子化奖励 **FCDR**，并**仅在轮次交接与用户插话附近的动态关键窗口 $W_i$ 内放行策略梯度**，窗口外靠全局 KL 锚定保护语言智商。

论文实测显示，DuplexPO 在 Fisher 与 Full-Duplex-Bench v3 上将退让率推至 **`98.7%～100%`**，同时 OpenBookQA（`72.2% → 73.7%`）与 MMSU（`54.9% → 56.2%`）问答分稳中有升；在 `E13-05` 教学模拟中，相对朴素全局 RL 净挽回 **`+9.0 pp`** 推理保留分，且窗外语义位置直接代理梯度泄漏为 `0`。

![图58 全双工退让率与推理保留分的教学模拟及关键窗口掩码](../figures/fig58_ch11_duplexpo_fcdr_pareto.png)

**三步读懂图 58**：① 左栏 `(a)` 红虚线（全局更新）退让率升至 `97.1%` 但推理跌至 `69.1%`，绿实线（DuplexPO 关键窗）双双攀向右上角 `99.4% / 78.1%`；② 右栏 `(b)` 仅在 `2.56 s` 插话附近点亮 8 帧（`640 ms`）梯度窗；③ 共享权重仍可能间接波动，上线前须在问答集验收。

<details data-pdf-mode="open-compact"><summary>进阶推导：DuplexPO 因子化奖励 FCDR 与动态关键窗口目标（式 13-12、13-13）</summary>

在动态关键窗口 $W_i$ 内，按事件开关 $(m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)}) \in \{0, 1\}^3$ 正交拆解常规接话、听者回馈与打断退让，并在窗内标准化截断至 $[-5, 5]$（注：原论文未公开具体权重值，下式系数 `0.35` 为 `E13-05` 示范参数）：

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

在 `E13-05` 10-token 算例（窗口 `{2, 3, 4}`，权重 `(1.0, 0.8, 0.5, 0.25)`，起音偏差 `[0, 1, 3, 6]`、拖尾 `[0, 1, 4, 8]`、抢话 `[0, 0, 1, 2]`）中，四条 FCDR 依次为 `[+1.00, +0.20, -1.90, -4.38]`，窗外 7 步直接代理偏导精确为 `0`。若关键窗边界偏离实际插话帧，时机学习就会失效，须做窗口偏移核查。

</details>

<a name="sec-13-3-2"></a>

### 13.3.2 `[★★ 进阶选读]` MGRD 声学锚定拒绝筛选与迭代蒸馏循环

[第 7 章 §7.4](07_audio-understanding-reasoning.md#sec-7-4)揭示了音频长 `<think>` 退化为脱离声波的**文本替代推理（STT）**现象。**Step-Audio-R1**（`arXiv:2511.15848`）用**模态锚定推理蒸馏（MGRD）**堵住捷径：面对带冷笑与尾音下沉的反讽录音“真棒”，单凭文字硬猜“赞美”即使蒙对也会被剔除，只有明确引用 `0.8–1.4 s` 音高反常与冷笑韵律的真声学轨迹才获准进入自蒸馏与高优势更新。

在 `E13-06` 的 8 轨迹算例中，朴素准确率 GRPO 会把 `+0.77` 满额优势颁给 2 条蒙对的文本捷径；MGRD 拒收两条低锚定捷径（`< 0.65`），将自蒸馏均锚定度由 `0.59` 拉高至 **`0.85`**，并将真声学轨迹优势抬至 `+0.99`、压低捷径至 `+0.36`（精确翻转权重工作窗 `1.33 < λ_g < 2.50`）。

![图124 双轴梯度门控概念图：DuplexPO 帧级关键窗掩码（m_t）与轨迹级声学裁判门控（w_i）RLVR 双重门控](../figures/fig124_concept_duplexpo_mgrd_windows.png)

**三步读懂图 124**：① 左栏 `(a)` 帧级时间窗掩码 $m_t$ 在打断窗内置 `1`、其余语义位置置 `0`；② 右栏 `(b)` 轨迹级裁判门控 $w_i$ 结合反事实遮音检验踢出文本捷径与零方差空转组；③ 右下 $w_i \cdot m_t$ 双轴联乘实现“对的轨迹 × 对的时间窗”精准更新。

<details data-pdf-mode="open-compact"><summary>进阶推导：MGRD 声学锚定复合奖励与精确工作窗（式 13-14，E13-06）</summary>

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

工程上通过声学证据校验器与**反事实遮音检验**（抹空音频特征 $\mathbf{X}_a$ 若仍能推出同结论即判文本捷径）给 $r_{\mathrm{ground}}$ 打分；在 `E13-06` 中令捷径优势翻负需 $\lambda_g > 4/3 \approx 1.33$，防高锚定错题反超蒙对题需 $\lambda_g < 2.50$。

</details>

<a name="sec-13-3-3"></a>

### 13.3.3 `[★★ 进阶选读]` 2026 后 RLVR 范式转向与 Rubric 生成式音频 RLHF

**Omni-R1**（`2505.09439`）证明纯文本 GRPO 即可拉高音频单选题分，而 **Step-Audio-R1.5**（`2604.25719`）揭示了**“可验证奖励陷阱”**：过度压榨封闭单选与单 WER 会把对话模型压成冰冷僵硬的“答题机”。

因此 2026 年前沿收敛为**三元协同架构**——**RLVR**（DAPO / GSPO / MGRD）守客观下限，**动态 Rubric 生成式 RLHF**（开源代表 **AudioRubrics-7B** `2608.02831`、**StepAudio 2.5** `2605.23463`，配多轮基准 **Audio MultiChallenge** `2512.14865`）塑造声学共情与口语精炼度，**`DiffRO` / `FlowTTS-GRPO` / `DiffusionNFT`** 打磨波形质感。

<details data-pdf-mode="open-compact"><summary>进阶细则：实时口语四维 Rubric 评分卡示例</summary>

面对用户“我明天考试压力大睡不着”，动态评分卡沿四维打分：① **声学共情与语速**（柔和放缓 vs 冰冷播音腔）；② **口语精炼度**（20～25 s 自然换气 vs 念“第一二三点”一分半钟）；③ **可执行微动作**（给 1～2 个当下放松动作 vs 空泛说教）；④ **零书面/机械伪影**（无星号误读与顿读拖腔）。

</details>

<a name="sec-13-3-4"></a>

### 13.3.4 `[★ 核心必读]` 分布式显存总账、DeepSpeed ZeRO-2/3 音频头红线与框架分工

**一、BF16 静态 `16 B` 口诀与重计算激活显存（式 `13-15`）**

长音频训练统一使用 **`bfloat16` 计算 + `fp32` AdamW** 防指数溢出，并开 FlashAttention `varlen` 与激活重计算。记每参数静态 `16 B` 为**“权 2 + 梯 2 + 优 12”**（BF16 权重 `2 B`、梯度 `2 B`、FP32 主权重与 Adam 一二阶矩共 `12 B`）；重计算激活每层只存 `2 B` 边界，单层重算峰值按 Megatron-LM（`2205.05198`）为 `34 B`（注意力 `11 B` + 宽度放大 `4×` 的 FFN `23 B`）。记单卡局部参数 $N_{\mathrm{loc}} = N(1 - f_{\mathrm{exp}} + f_{\mathrm{exp}}/P_{\mathrm{EP}})$：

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

其中 $z \in \{0,1,2,3\}$ 为 ZeRO 等级，$P_{\mathrm{DP}}, P_{\mathrm{EP}}$ 为数据并行与 MoE 专家并行卡数，$f_{\mathrm{exp}}$ 为专家参数占比（稠密取 `0`），$B, S, d_{\mathrm{model}}, L_{\mathrm{lyr}}$ 为微批样本数、序列长、隐维与层数，分母 $2^{30}$ 换算为二进制 `GiB`。

**核心账本速算（`E13-07`，`B=1, S=8192` + 激活重计算）**：优化器独占静态显存 **`75%`**，因此切分性价比一眼分明：

| 配置（`S = 8192` + 重计算） | 切分口诀（每参静态字节） | 静态显存 | 激活显存 | 单卡总显存 | 硬件与 Talker 音频头兼容 |
|---|---|---:|---:|---:|---|
| **7B 1 卡 ZeRO-0** | 不切（`16 B`） | `104.3 GiB` | `3.1 GiB` | **`107.4 GiB`** | 超单张 `80 GiB` 卡 |
| **7B 4 卡 ZeRO-1** | 只切优化器（`7.0 B`） | `45.6 GiB` | `3.1 GiB` | `48.7 GiB` | 安全，显存偏紧 |
| **7B 4 卡 ZeRO-2** | **切优化器+梯度（`5.5 B`）** | `35.9 GiB` | `3.1 GiB` | **`38.9 GiB`** | **联合微调 Talker 首选** |
| **7B 4 卡 ZeRO-3** | 全切含权重（`4.0 B`） | `26.1 GiB` | `3.1 GiB` | **`29.1 GiB`** | 仅训 Thinker（须关音频头） |
| **7B 1 卡 1.5% LoRA** | 仅训 `1.5%` 适配器 | `14.4 GiB` | `3.1 GiB` | **`17.5 GiB`** | 单张 `24 GiB` 卡可跑 |
| **30B-A3B 8 卡 `EP=4, DP=2`** | 专家切 4 份 + ZeRO-2 | `85.5 GiB` | `2.0 GiB` | **`87.5 GiB`** | 非专家状态跨 8 卡可再省 `17.6 GiB` |

![图 13-SVG-2 音频流匹配 RL 三路线与 ZeRO 跨卡显存切分示意](../figures/svg/svg_ch13_flow_rl_zero_grid.svg)

**两问读懂图 13-SVG-2**：① 左栏 `(a)` 直观对照 ODE 确定性轨迹、`FlowTTS-GRPO` 加噪高斯探索与 `DiffusionNFT` 前向正拉负推；② 右栏 `(b)` 直观呈现优化器占 `75%` 静态显存——ZeRO-2 已把 7B 四卡压到 `38.9 GiB`，性价比最高且彻底避开 ZeRO-3 死锁。

**二、ZeRO-3 音频头防死锁红线、差异化学习率与框架分工**

- **ZeRO-3 音频输出头红线**：在 `ms-swift` 训练带解耦 Talker 音频头的全模态模型时，**DeepSpeed ZeRO-3** 遇条件跳过 Talker 极易触发跨卡 AllGather 死锁或梯度错位（完整 `ARCH-38` 拓扑与逐行源码解剖见 [HB-03 §2](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md#sec-2)）。只训 Thinker 须显式设 `ENABLE_AUDIO_OUTPUT=0`；联合微调 Talker 优先 **DeepSpeed ZeRO-2** 或 Megatron `EP` + 序列并行：

```text
Step t（DeepSpeed ZeRO-3 参数分片，Talker 权重跨 GPU 0 / GPU 1 切分）:
  GPU 0（本批含语音回复）:
      Thinker前向 ─▶ 进入 Talker ─▶ 发起 AllGather(Talker_W) ─▶ 死等 GPU 1 集合通信...
  GPU 1（本批纯文本回复）:
      Thinker前向 ─▶ 跳过 Talker ─▶ 直奔 Loss.backward()    ─▶ 发起 ReduceScatter(Thinker)
  结果: 两卡 NCCL 集合通信原语错位互锁，直至 NCCL Watchdog 超时崩溃！
  解药: 联训 Talker 改用 DeepSpeed ZeRO-2（每卡保留完整权重免动态 AllGather）；
        仅训 Thinker 显式设 ENABLE_AUDIO_OUTPUT=0。
```

- **差异化学习率底线（$\eta < 2/H$）**：把局部损失想成曲率为 $H$ 的碗，步长超过 $2/H$ 时小球会在碗壁来回振铃飞出碗外发散（`E13-08` 中统一大步长会让高曲率 LLM 发散爆炸，按投影器/编码器/LLM 分层设 `0.08 / 0.015 / 0.004` 加梯度裁剪即可平滑收敛）。
- **在线 RL 框架分工**（版本与最新生态见[全景生态看板](../site/ecosystem.html#tab-repos)与 [HB-03 §3](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md#sec-3)）：**`ms-swift`**（Qwen2.5/3-Omni 首选，覆盖 GRPO/GSPO/DAPO/SAPO）、**`verl` / `verl-omni`**（30B+ MoE 与长语音异步 Rollout 多机首选）、**`TRL` / `OpenRLHF`**（轻量 `AsyncGRPOTrainer` 与 30B+ Rubric RM RLHF）、**`Amphion` / `CosyVoice`**（DiffRO 与流匹配 TTS 对齐）。

<a id="omni-mini-8b"></a>

> **Omni-Mini 零 GPU 贯通站 8b / 9（Day 12 进阶）**：承接[站 8a](12_multimodal-sft-and-preference.md#omni-mini-8a)，联动 [Lab 05](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 运行 `--exercise E13-01` 与 `--exercise E13-05`，在 `codes/chapters/ch10/student/stubs.py` 补全 `todo_e10_11_grpo_group_advantage`（锁定 `ddof=0` 与 $k_3$）并验收，随后前往[第 14 章 · 站 9a](14_streaming-serving-edge.md#omni-mini-9a)。

---

<a name="sec-13-4"></a>

## 13.4 失效边界、工程选型矩阵与动手验证

<a name="sec-13-4-1"></a>

### 13.4.1 本章核心机制的五条可证伪失效边界总账

1. **GRPO 全平局空转**：同组方差为零时纯代理梯度归零，须配 DAPO 动态过滤或 `Dr. GRPO`。
2. **单一代理投机**：只压 WER 或教师似然必诱发念经拖腔与静音虚增，须绑韵律护栏、温和 KL 与同组真人盲听。
3. **MoE 跳槽与 GSPO 尺度**：长序列下须按 $O(1/L)$ 校准 $\varepsilon_{\mathrm{GSPO}}$ 并监控长度分布。
4. **低温方差与 ZeRO-3 死锁**：DiffRO 温度 $T_g \le 0.1$ 监控方差爆发；ZeRO-3 核查跨卡音频头分支一致性。
5. **纯 RLVR “答题机”与流匹配失配**：开放对话叠加 Rubric RM；`FlowTTS-GRPO` 控步噪保高频、`DiffusionNFT` 守排序质量。

<a name="sec-13-4-2"></a>

### 13.4.2 工程选型速查矩阵

| 业务场景 | 推荐起点路线 | 防失效要点与跨章衔接 |
|---|---|---|
| **TTS 离散 / 流匹配对齐** | 离散 **DiffRO / GRPO for LLM-TTS**；连续 **FlowTTS-GRPO / DiffusionNFT** | $T_g \in [0.5, 1.0]$；绑[第 5 章 §5.5](05_tts-speech-generation.md#sec-5-5)四维护栏 |
| **声学推理与全双工 RL** | 稠密 **GRPO/DAPO/Dr. GRPO**；MoE **GSPO/SAPO/CISPO**；长思考 **MGRD**；全双工 **DuplexPO** | $\varepsilon_{\mathrm{GSPO}} \approx 4\times 10^{-4}$；锁关键窗 $W_i$（[第 9 章](09_full-duplex-dialogue.md)） |
| **开放式多轮口语对话** | **三元协同**：RLVR + **AudioRubrics / Rubric RM RLHF** | 以 `Audio MultiChallenge` 验收；配 `TRL` / `verl-omni` |
| **掩码离散扩散音频** | **VRPO**（`LLaDA 1.5` / `DIFFA-2`） | 归口[第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)与[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2) |

### 配套动手微玩具与独立习题册（E13-01 ～ E13-08，共 8 题，含 CAP-13）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **8 道零 GPU 分阶练习（E13-01 ～ E13-08）**及独立系统设计大题 **`CAP-13`** 收录于《卷三》配套习题册。
>
> - **10 秒可听崩塌微玩具（`toy09`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 09`，亲耳对比“GRPO 唯 WER 念经与韵律护栏”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
> - **打开本章完整习题与分步解析**：[第 13 章 · 在线音频强化学习、流匹配策略优化与全双工对齐 · 配套习题册（8 题，含 CAP-13）](../exercises/ex13_audio-reinforcement-learning.md)（直达 [CAP-13 系统设计大题](../exercises/ex13_audio-reinforcement-learning.md#cap-13)）
> - **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E13-01` 或 `check ch13`

> **三句接力棒（带进第 14 章）**
> 1. **本章已交付**：无 Critic 的在线 GRPO/GSPO、防念经护栏、离散 DiffRO 与连续流匹配对齐，以及全双工关键窗与多卡 ZeRO-2 显存红线。
> 2. **带去下一章的资产**：一颗经过预训练、多模态 SFT、离线偏好与在线强化全链路打磨完毕的高能力全模态语音大模型权重。
> 3. **第 14 章要解的悬念**：模型在实验室里既聪明又自然，但一上真实高并发线上流量或手机端侧，为什么显存瞬间爆满、延迟飙过 1 秒，甚至一做 INT4 量化声码器就开始嘶嘶蜂鸣？下一章我们直奔流式部署、异构量化与端侧推理实战。

## 原始资料与延伸阅读

1. **在线策略优化（GRPO / GSPO / DAPO / Dr. GRPO / SAPO / CISPO）与显存基线**：Korthikanti et al. (2022), *Reducing Activation Recomputation* ([arXiv:2205.05198](https://arxiv.org/abs/2205.05198)); Shao et al. (2024), *DeepSeekMath / GRPO* ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); Yu et al. (2025), *DAPO* ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)); Liu et al. (2025), *Dr. GRPO* ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)); MiniMax (2025), *CISPO* ([arXiv:2506.13585](https://arxiv.org/abs/2506.13585)); Zheng et al. (2025), *GSPO* ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)); Gao et al. (2025), *SAPO* ([arXiv:2511.20347](https://arxiv.org/abs/2511.20347))。
2. **音频 RLVR 理解、推理与自监督**：Xie et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Zhao et al. (2025), *R1-Omni* ([arXiv:2503.05379](https://arxiv.org/abs/2503.05379)); Li et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Wen et al. (2025), *SARI* ([arXiv:2504.15900](https://arxiv.org/abs/2504.15900)); Xing et al. (2025), *EchoInk-R1* ([arXiv:2505.04623](https://arxiv.org/abs/2505.04623)); Wu et al. (2025), *Audio-Thinker* ([arXiv:2508.08039](https://arxiv.org/abs/2508.08039)); *Audio-DeepThinker* ([arXiv:2604.18187](https://arxiv.org/abs/2604.18187)); Jeong et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609))。
3. **DiffRO、音频原生流匹配 RL 与语音生成对齐**：Li et al. (2024/2025), *DMOSpeech & DMOSpeech 2* ([arXiv:2410.11097](https://arxiv.org/abs/2410.11097), [arXiv:2507.14988](https://arxiv.org/abs/2507.14988)); Sun et al. (2025), *F5R-TTS* ([arXiv:2504.02407](https://arxiv.org/abs/2504.02407)); 视觉先驱 Liu et al. (2025), *Flow-GRPO* ([arXiv:2505.05470](https://arxiv.org/abs/2505.05470)) & Xue et al. (2025), *DanceGRPO* ([arXiv:2505.07818](https://arxiv.org/abs/2505.07818)); Du et al. (2025), *CosyVoice 3* ([arXiv:2505.17589](https://arxiv.org/abs/2505.17589)); Gao et al. (2025), *DiffRO* ([arXiv:2507.05911](https://arxiv.org/abs/2507.05911)); Zheng et al. (2025/2026), *DiffusionNFT* ([arXiv:2509.16117](https://arxiv.org/abs/2509.16117)); Labiausse et al. (2026), *Hibiki-Zero* ([arXiv:2602.11072](https://arxiv.org/abs/2602.11072)); *FlowTTS-GRPO* ([arXiv:2606.23190](https://arxiv.org/abs/2606.23190)); *WaveRL* ([arXiv:2612.18324](https://arxiv.org/abs/2612.18324))。
4. **全双工对话 RL、声学锚定、后 RLVR RLHF 与 VRPO**：Rouditchenko et al. (2025), *Omni-R1* ([arXiv:2505.09439](https://arxiv.org/abs/2505.09439)); Ji et al. (2025), *WavReward* ([arXiv:2505.09558](https://arxiv.org/abs/2505.09558)); Zhu et al. (2025), *LLaDA 1.5 / VRPO* ([arXiv:2505.19223](https://arxiv.org/abs/2505.19223)); Tian et al. (2025), *Step-Audio-R1 & MGRD* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Gosai et al. (2025), *Audio MultiChallenge* ([arXiv:2512.14865](https://arxiv.org/abs/2512.14865)); Zhou et al. (2026), *DIFFA-2* ([arXiv:2601.23161](https://arxiv.org/abs/2601.23161)); *Dual-Axis GRM* ([arXiv:2604.14920](https://arxiv.org/abs/2604.14920)); Zhang et al. (2026), *Step-Audio-R1.5* ([arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin et al. (2026), *StepAudio 2.5* ([arXiv:2605.23463](https://arxiv.org/abs/2605.23463)); Ohashi et al. (2026), *Multi-Faceted Interactivity* ([arXiv:2606.11167](https://arxiv.org/abs/2606.11167)); Li et al. (2026), *DuplexPO* ([arXiv:2607.07148](https://arxiv.org/abs/2607.07148)); Yu et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831))。
