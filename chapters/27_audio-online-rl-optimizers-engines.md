# 第 27 章 · 音频在线强化学习（一）：从马尔可夫轨迹、PPO-GAE 到六大 RLVR 优化器与异步引擎

🌐 **简体中文** ｜ [English](../chapters_en/27_audio-online-rl-optimizers-engines.md)

> **卷四在线强化学习核心定位（上篇 · Thinker 算法与异步引擎）**：在完成了多模态预训练与离线监督/偏好对齐之后，模型虽然能顺畅模仿标准答案，但在多步声学推理、主动调用听觉工具与实时轮次决策上仍受限于静态训练集的分布天花板。本章（上篇）100% 聚焦 Thinker 侧在线强化学习（Online RL）的数学引擎与系统实现：从纯外行可直观理解的策略梯度破冰阶梯出发（§27.1），先堵住最隐蔽的 Schulman `KL k_3` 自动微分方向反转陷阱（§27.2），再逐个剖析六大无价值网络（Critic-Free）可验证奖励强化学习（RLVR）优化器并实跑 `G35` 核对拍（§27.3–§27.4），最后落到三分布离策漂移与奖励投机防线（§27.5），以及单卡 `1×A800（80 GiB, sm_80）` 精确显存实算账与六维自动熔断面板（§27.6）。
>
> - **双人群分流（`Skip-to-Delta`）**：已熟悉 PPO 与标准 GRPO 的算法工程师，可跳过 §27.1 的策略梯度破冰阶梯，直接进入 §27.2 的 `KL k_3` 自动微分方向反转证伪、§27.3–§27.4 六大 RLVR 优化器病灶对照与 `G35` 数值对拍，以及 §27.5–§27.6 的三分布离策漂移与单卡 A800 显存总账；零强化学习背景的初学者与语音算法工程师建议顺序精读 §27.1–§27.3，标记为 `[前沿进阶·可跳过]` 的 §27.4 可在二遍精读时展开。
> - **前置自检（3 问）**：① 交叉熵损失和梯度下降是如何通过提高目标 Token 的对数概率来更新权重的？② LoRA 低秩适配器与 BF16 权重显存是如何估算的？③ 稀疏混合专家（MoE）路由器为什么会给相邻两个 Token 分配不同专家（[第 12 章 §12.4](18_omni-backbone-multicodebook-tmrope.md)）？
> - **时间预算**：速览策略梯度直觉、六算子选型与显存账 **25 分钟** ｜ 精读 `KL k_3` 方向证明与全算子口算例 **75 分钟** ｜ 实跑 `G35`、`toy09`、`r03` 与 `Lab 5` **35 分钟**。
> - **代码核、配方与交互联动**：本章严格对拍纯 NumPy 核心 [`g35_six_rlvr_kl_k3.py`](../codes/kernels/g35_six_rlvr_kl_k3.py)、10 秒可听微玩具 [`toy09_grpo_chanting.py`](../codes/toys/toy09_grpo_chanting.py)、单卡 A800 配方 [`r03_qwen_omni_grpo_mgrd_a800.py`](../codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py) 及离线交互实验室 [Lab 5 音频强化学习与韵律对齐实验室](../assets/readme/lab/lab05_grpo_diffro_alignment.html)。

两场真实的一线训练事故可以立刻点明本章要解决的工程矛盾。第一场事故里，算法团队将文本大模型上屡试不爽的标准在线强化学习套进音频理解模型，通宵训练后测试集分数一口气拉高了 `12` 个百分点；次日做消融核查，把输入音频全部替换成纯静音，模型竟然照样写出三百多字长推理过程并蒙对同一选项。第二场事故里，团队把同一套逐 Token 裁剪配方直接迁到 `30B-A3B` 稀疏 MoE 语音主干上，刚跑到第 `40` 步，监控里的梯度范数突然飙升两个数量级，输出迅速崩塌成无意义乱码。

这两起事故揭示了一个共同事实：离线监督微调（SFT）和离线偏好优化（DPO/SimPO）只能让模型复述既有的静态语料，想让音频 Thinker 在复杂声景中自主探索推理链、修正听觉误判，必须引入在线强化学习；但文本领域的默认公式直接搬到多模态长思维链与稀疏 MoE 上时，隐藏着自动微分方向反转、长度与难度偏差、路由跳变尖峰、采样引擎离策漂移四类暗雷。本章将把这几颗暗雷逐一拆开，先建立纯外行也能轻松看懂的策略梯度直觉，再给出一套可在单卡 `1×A800（80 GiB）` 上稳健运行的无价值网络 RLVR 引擎。

> **最小操作指标盒（完整评测口径与四条音频红线见卷五评测专章）**
>
> - **同组奖励与单指标陷阱**：在线强化学习的外部裁判（如准确率、`1 - WER` 或 `tIoU`）只是任务代理信号，单一代理分上升不代表听感或真实听觉理解同步提升，必须配合反事实遮音核验与同组人类盲听。
> - **离策延迟与分布边界**：在线采样引擎（vLLM/SGLang）与训练框架（FSDP/DeepSpeed）之间的量化精度、算子实现及异步权重版本差都会产生离策偏移，汇报稳定性时须明示离策步数与策略熵走势。
> - **显存与速率单位契约（`N7`）**：权重、激活、Logits 与 KV 缓存占用统一使用二进制 `KiB / MiB / GiB`，网卡或显存带宽使用十进制 `GB/s / TB/s`，避免混算高估单卡并发或批容量。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $x = (\mathbf{X}_a, q),\ y_j,\ L_j$ | 音频特征与提问组成的输入提示、第 $j$ 条采样回答轨迹及其 Token 长度 $\lvert y_j\rvert$ | §27.1.1 |
| $\pi_\theta,\ \pi_{\mathrm{old}},\ \pi_{\mathrm{beh}},\ \pi_{\mathrm{ref}}$ | 当前待更新策略、旧快照策略、异步推理引擎行为采样策略（Rollout）与冻结参考策略 | §27.1.3 |
| $R(x, y_j),\ b(x),\ \hat{A}_j,\ \mu_R,\ \sigma_R$ | 轨迹标量回报、基线、组相对优势、同组奖励均值与总体标准差（`ddof=0`） | §27.1.2 |
| $\rho_{j,t}(\theta),\ s_j(\theta),\ \varepsilon_{\mathrm{low}},\ \varepsilon_{\mathrm{high}}$ | 逐 Token 重要性比率、GSPO 序列级几何平均比率与非对称裁剪下/上界 | §27.1.3 |
| $k_1,\ k_2,\ k_3,\ \beta_{\mathrm{KL}},\ \operatorname{sg}[\cdot]$ | Schulman 三类 KL 散度估计器、KL 惩罚系数与停梯度算子（`.detach()`） | §27.2.1 |
| $f(\rho),\ f'(\rho),\ \tau_{\mathrm{sapo}}^+,\ \tau_{\mathrm{sapo}}^-$ | SAPO 平滑代理因子、软门控导数权重与正/负优势非对称温度参数 | §27.4.2 |

---

<a name="sec-27-1"></a>

## 27.1 零门槛策略梯度破冰：从蒙眼投篮到无价值网络优化

很多从语音信号处理或纯文本监督微调转入的读者，一看到强化学习里的“马尔可夫决策过程”“价值函数”“重要性采样”就容易望而却步。其实在语言模型与音频 Thinker 的世界里，在线强化学习最核心的算账逻辑并不比“根据投篮是否命中调整出手力度”复杂多少。本节先抛开晦涩符号，用一页半的篇幅把在线强化学习的四级阶梯彻底走通。

<a name="sec-27-1-1"></a>

### 27.1.1 为什么离线 SFT 只会背标准答案，而在线 RL 需要自己投篮

想象你在训练一名蒙眼投篮的新手。离线监督微调（SFT）的做法，是教练扶着他的手按照唯一一条“标准弧线”反复挥臂一千次，要求每一个关节角度都和示范动作完全重合。这种方法在标准题上见效很快，可一旦换成陌生距离或逆风环境（对应真实音频里的强混响、多人口语插话或复杂多跳声学推理），新手因为从未自己试投过、也不知道偏左和偏右分别会带来什么后果，只要第一步稍微偏了一点，整条轨迹就会顺着暴露偏差一路跑偏。

在线强化学习换了一套完全不同的训练法则：教练松开手，让新手针对同一个篮筐自己先试投 `4` 次（在模型里就是对同一段音频问题并行采样 `4` 条候选回答 $y_1, y_2, y_3, y_4$）。教练不规定手指必须怎么弯，只在每次球落地后亮出一张可核验的计分牌：投进了记 `+1` 分，没投进记 `0` 分。接着规则朴素得只需一句话——**凡是命中的那几次出手动作，下次把这套肌肉发力的概率往高推；凡是投偏的那几次出手动作，下次把那套发力概率往低压**。反复试投几百轮后，选手就会自发摸索出连教练都未曾写进教材的稳定弧线。

放到音频大模型里，这套“蒙眼投篮”直接对应一个有限步序列决策过程：给定一段音频特征 $\mathbf{X}_a$ 与用户问题 $q$ 组成提示 $x = (\mathbf{X}_a, q)$，模型在第 $t$ 步看到的当前局面是前缀状态 $s_t = (x, y_{<t})$，选出的动作就是当前输出的 Token $y_t$，策略 $\pi_\theta(y_t \mid s_t)$ 正是语言模型输出层的 Softmax 概率分布。整段回答 $y = (y_1, \dots, y_L)$ 生成完毕后，外部程序裁判（例如答案比对器、事件时间交并比计算器或声学一致性检验器）给出一个标量回报 $R(x, y)$。即使外部裁判内部包含不可求导的字符串正则匹配或离散计数，利用对数导数恒等式 $\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \ln \pi_\theta$，依然可以把标量回报直接乘在整条轨迹的对数概率梯度上，这就是最经典的 **REINFORCE 策略梯度**：

$$
\pi_\theta(y \mid x) = \prod_{t=1}^{L} \pi_\theta\!\left(y_t \mid x, y_{<t}\right),
\qquad
\nabla_\theta \mathcal{J}_{\mathrm{PG}}(\theta)
= \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[
R(x, y) \sum_{t=1}^{L} \nabla_\theta \ln \pi_\theta\!\left(y_t \mid x, y_{<t}\right)
\right]
\tag{27-1}
$$

式中 $\mathcal{J}_{\mathrm{PG}}(\theta) = \mathbb{E}_{y \sim \pi_\theta}[R(x, y)]$ 为策略的期望回报目标，$L = \lvert y\rvert$ 为生成回答的总长度，$y_{<t}$ 表示第 $t$ 步之前已经生成的全部前缀 Token。

这条式子有一个让初学者恍然大悟的直观读法：在普通 SFT 交叉熵训练中，我们把标准答案的 $\nabla_\theta \ln \pi_\theta$ 乘以固定常数 `+1` 来拉高它的概率；而在 REINFORCE 里，我们把模型**自己采出来**的回答的 $\nabla_\theta \ln \pi_\theta$ 乘以裁判打分 $R(x, y)$。得分高就做“正向 SFT”放大它，得分负就做“反向 SFT”推开它。

![图 25-1：音频强化学习与偏好优化二维机制图谱（采样模式与信用梯度粒度四象限）](../figures/fig123_concept_audio_rl_taxonomy.png)

*图 25-1 将全书涉及的音频对齐方法按“离线静态 vs 在线探索”（横轴）与“黑盒优势 vs 精细掩码/直通/连续流”（纵轴）划分四象限；本章聚焦右下与右上主干的在线策略优化引擎，下章则把该引擎接入右上角的反事实门控、声学工具与全双工关键窗。*

<a name="sec-27-1-2"></a>

### 27.1.2 减去基线降方差：从“全员表扬”到“4 份考卷相对排名”

如果直接拿原始得分 $R(x, y)$ 去乘对数概率梯度，马上会撞上第一个实际困难。假设某道听音题的裁判打分在 `90` 分到 `100` 分之间：回答 A 拿了 `100` 分，回答 B 拿了 `90` 分。因为两者都是正数，REINFORCE 会同时把 A 和 B 的生成概率都往上推，只是 A 推得稍快一点；更糟的是，所有得分都带着巨大的正偏置，导致每次随机抽样算出的梯度剧烈抖动（高方差），训练曲线像心电图一样上下乱跳。

解决办法出奇简单：给同一道题的所有得分统一减去一个不依赖具体回答的**基线（Baseline）** $b(x)$，把绝对得分变成相对好坏的**优势（Advantage）** $A(x, y) = R(x, y) - b(x)$：

$$
\nabla_\theta \mathcal{J}_{\mathrm{PG}}(\theta)
= \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[
\bigl(R(x, y) - b(x)\bigr) \sum_{t=1}^{L} \nabla_\theta \ln \pi_\theta\!\left(y_t \mid x, y_{<t}\right)
\right]
\tag{27-2}
$$

式中 $b(x)$ 是仅与输入提示 $x$ 有关、与采样输出 $y$ 无关的标量基线。由于全部候选回复的概率之和恒等于 `1`，其梯度 $\sum_y \nabla_\theta \pi_\theta(y \mid x) = \nabla_\theta 1 = 0$，因此只要 $b(x)$ 不随 $y$ 变化，扣掉 $b(x)$ 产生的附加项 $\mathbb{E}_{y \sim \pi_\theta}[b(x)\nabla_\theta \ln \pi_\theta] = b(x)\sum_y \nabla_\theta \pi_\theta = 0$ 精确为零——它在**完全不改变期望梯度方向**的前提下，把梯度方差压缩了成百上千倍。

用“4 份考卷”15 秒口算就能看透它的威力：同一段音频问题让模型写出 `4` 份答卷，裁判判对 `2` 份（各得 `1` 分）、判错 `2` 份（各得 `0` 分）。取本组均值 $b(x) = (1 + 1 + 0 + 0) / 4 = 0.5$ 当基线后，四份答卷的相对优势变成 `[+0.5, +0.5, -0.5, -0.5]`。答对的两份获得正推力，答错的两份获得等幅负推力，正负刚好对称平衡，再也不会出现“把低分错答也一起往上推”的荒唐局面。

<a name="sec-27-1-3"></a>

### 27.1.3 重要性采样比率与 PPO 裁剪：复盘旧考卷时勒住缰绳

按式 `(25-2)` 的严格要求，模型每更新一次权重 $\theta$，旧策略采出来的回答就已经过期，必须重新听一遍音频再采样一批新回答。可是在音频大模型里，一次前向采样包含编码器提特征和数百步自回归生成，耗时占去整个训练墙钟时间的 `70%` 以上。如果采完一批昂贵的音频推理轨迹只更新一次梯度就扔掉，算力浪费高得难以承受。

为了把旧快照 $\pi_{\mathrm{old}}$ 采好的一批轨迹复用多步（例如连续做 `2` 到 `4` 轮小批梯度更新），统计学提供了**重要性采样（Importance Sampling）**工具：用新旧策略对同一动作的概率比值 $\rho_t(\theta) = \pi_\theta(y_t \mid s_t) / \pi_{\mathrm{old}}(y_t \mid s_t)$ 去修正分布差异。可一旦某个冷门词在旧策略下概率极低（比如 `0.02`），新策略更新两步涨到 `0.30`，比率 $\rho_t$ 就会瞬间冲到 `15` 倍，把梯度猛放大到击穿权重。**近端策略优化（PPO）** 在重要性比率外套上一副安全裁剪窗 $[1 - \varepsilon_{\mathrm{clip}},\, 1 + \varepsilon_{\mathrm{clip}}]$（经典半径 $\varepsilon_{\mathrm{clip}} = 0.20$），构造悲观下界代理目标：

$$
\rho_t(\theta) = \frac{\pi_\theta\!\left(y_t \mid x, y_{<t}\right)}{\pi_{\mathrm{old}}\!\left(y_t \mid x, y_{<t}\right)},
\qquad
\mathcal{L}^{\mathrm{clip}}_t(\theta)
= \min\!\Bigl(\rho_t(\theta)\,\hat{A}_t,\;\operatorname{clip}\!\bigl(\rho_t(\theta),\, 1 - \varepsilon_{\mathrm{clip}},\, 1 + \varepsilon_{\mathrm{clip}}\bigr)\,\hat{A}_t\Bigr)
\tag{27-3}
$$

式中 $\rho_t(\theta)$ 为第 $t$ 个 Token 的新旧策略重要性比率，$\hat{A}_t$ 为该步的优势估计，$\operatorname{clip}(u, a, b) = \min(\max(u, a), b)$ 为截断函数。

**15 秒心算裁剪窗的双面性**：假设 $\varepsilon_{\mathrm{clip}} = 0.20$，裁剪带为 `[0.80, 1.20]`。当该轨迹答对了（$\hat{A}_t = +1$），若某词比率冲到 `1.50`，$\min(1.50, 1.20) = 1.20$ 立刻封顶——由于常数 `1.20` 对 $\theta$ 的导数为 `0`，策略不会继续把该词推向极端，成功保命；可若该轨迹答错了（$\hat{A}_t = -1$），而比率因为其他词的更新顺带涨到 `1.50` 时，比较两个负数 $\min(-1.50, -1.20) = -1.50$，外层的 $\min$ 反而选中了**更负且未被裁剪的分支**！这说明 PPO 裁剪在负优势右越界时并不截断，一旦稀疏 MoE 路由抖动制造出几十倍的尖峰比率，单步负梯度就能把整套参数砸崩。

<a name="sec-27-1-4"></a>

### 27.1.4 为什么长音频推理必须拆掉 Critic？从统一主方程看全章六枚旋钮

传统 PPO 为了给每一步都算出精准基线 $b(s_t)$，必须额外训练一颗与主模型（Actor）同尺寸的**价值网络（Critic）**。把这套架构搬到 `7B` 至 `30B` 的音频 Thinker 长思维链（`2,048` 至 `4,096` Token）上时，Critic 会立刻暴露三大结构性瓶颈：第一，显存翻倍——仅 Actor、Critic、Reference 与 Reward 四套模型的权重及优化器状态就会瞬间撑爆单卡 `80 GiB`；第二，冷启动高方差——音频推理任务仅在整句末尾才拿到唯一的稀疏结果奖，Critic 在训练前数百步几乎是在瞎猜中间每个词的价值，错误的价值基线反过来把好策略带偏；第三，多模态分布非平稳——音频前端与语言主干联合变化时，Critic 很难及时追上策略分布的漂移速度。

既然 4 份考卷的组内平均分已经天然充当了一个无偏基线，为什么不干脆拆掉整个 Critic？这正是自 GRPO（`arXiv:2402.03300`）兴起以来，现代 RLVR 优化器家族（GRPO、DAPO、Dr. GRPO、GSPO、CISPO、SAPO）共同的出发点。在逐一拆解它们之前，先用一张统一主方程把全章所有算法收拢成**六枚可调旋钮**：

$$
\nabla_\theta \mathcal{J}_{\mathrm{master}}(\theta)
= \mathbb{E}_{x,\, \{y_j\} \sim \pi_{\mathrm{samp}}}\!\left[
\sum_{t \in \mathcal{M}(y_j)}
\underbrace{w_{j,t}(\theta)}_{\mathrm{Gate\ Weight}}
\cdot
\underbrace{A_j(x, y_j)}_{\mathrm{Relative\ Adv}}
\cdot
\underbrace{\nabla_\theta \ln \pi_\theta\!\left(y_{j,t} \mid x, y_{j,<t}\right)}_{\mathrm{LogProb\ Grad}}
\right]
- \beta_{\mathrm{KL}}\, \nabla_\theta D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
\tag{27-4}
$$

式中 $\pi_{\mathrm{samp}}$ 为实际采样分布，$\mathcal{M}(y_j)$ 为参与梯度回传的有效位置掩码集合，$w_{j,t}(\theta)$ 为信任域门控系数，$A_j(x, y_j)$ 为轨迹级信用优势，$\beta_{\mathrm{KL}} \ge 0$ 为参考策略锚定强度。后续所有看似眼花缭乱的新优化器，本质上只是在调整 $A_j$ 的归一化方式、$w_{j,t}$ 的裁剪形态、$\mathcal{M}(y_j)$ 的采样过滤规则，以及末尾 KL 散度的计算方向。

![图 25-2：组相对优势去 Critic 机制与安全裁剪窗示意图](../figures/svg/svg_ch13_grpo_diffro.svg)

*图 25-2 左栏（a）直观呈现无价值网络优化的核心：对同一题并行采出 $G = 4$ 条轨迹，以组内均值与总体标准差直接算出相对优势 $\hat{A}_j$ 替代 Critic；中栏（b）标出 $1 \pm \varepsilon$ 裁剪窗的激活区与截断区（右栏的离散可微直通与连续流路线归入第 26 章边界专栏展开）。*

拆掉 Critic 省下了一半显存，但为了防止新策略在多轮在线更新中把原本流畅的听觉理解与语言能力训飞，我们在式 `(25-4)` 末尾绑了一根向初始参考模型 $\pi_{\mathrm{ref}}$ 拉回的 KL 散度牵引绳。可恰恰就在这根看起来最人畜无害的 KL 正则项里，潜伏着在线强化学习工程中最容易写反符号与梯度的自动微分陷阱。

---

<a name="sec-27-2"></a>

## 27.2 Schulman KL 估计器与 `.detach()` 自动微分陷阱先行

在实际写代码时，我们不可能在每一步对 15 万维词表做全量求和来算精确 KL 散度（那样光存储全词表概率矩阵就会瞬间爆显存），因此几乎所有开源框架都采用基于采样轨迹的蒙特卡洛估计器。最著名的是 John Schulman 总结的 $k_1, k_2, k_3$ 三类估计器——其中 $k_3$ 因为“处处非负且在参考模型附近方差极低”被写进了几乎所有 GRPO 教程。然而，大量工程实现在把 $k_3$ 塞进 PyTorch 损失函数时，都踩中了一个静默却致命的微积分方向错位。

<a name="sec-27-2-1"></a>

### 27.2.1 实战结论先行：直接对 `k3` 求导 vs 塞进优势忘加 `.detach()`

先给一线工程师最直接的避坑结论，再把三类估计器和微积分细节逐行展开。记单步参考与当前策略的对数概率差为 $\Delta_{t} = \ln \pi_{\mathrm{ref}}(y_t) - \ln \pi_\theta(y_t)$，比值 $r_t = \exp(\Delta_t) = \pi_{\mathrm{ref}}(y_t) / \pi_\theta(y_t)$，则 Schulman 三类估计器定义为：

$$
k_1(r_t) = -\ln r_t = \ln \frac{\pi_\theta(y_t)}{\pi_{\mathrm{ref}}(y_t)},
\qquad
k_2(r_t) = \frac{1}{2}\bigl(\ln r_t\bigr)^2,
\qquad
k_3(r_t) = r_t - \ln r_t - 1 \ge 0
\tag{27-5}
$$

式中 $r_t = \pi_{\mathrm{ref}}(y_t) / \pi_\theta(y_t) > 0$ 为参考策略与当前策略在采样 Token $y_t$ 处的概率比。利用基本凸不等式 $e^u - u - 1 \ge 0$（当且仅当 $u = 0$ 即 $r_t = 1$ 时取等号），可见 $k_3$ 逐点非负；对 $y \sim \pi_\theta$ 取期望时，由于 $\mathbb{E}_{y \sim \pi_\theta}[\pi_{\mathrm{ref}}(y)/\pi_\theta(y)] = \sum_y \pi_{\mathrm{ref}}(y) = 1$，因此 $\mathbb{E}_{y \sim \pi_\theta}[k_3(r)] = 1 - 1 + \mathbb{E}_{y \sim \pi_\theta}[\ln(\pi_\theta/\pi_{\mathrm{ref}})] = D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\mathrm{ref}})$——作为**标量数值估计**，$k_3$ 确实严格无偏地估计反向 KL 散度！

但**“数值期望等于反向 KL”绝不意味着“直接对 `k3` 调用 `.backward()` 就能得到反向 KL 的梯度”**。工程实践中常见的三种写法，结果截然不同：

```python
# 设 logp_theta 带梯度，logp_ref 冻结，log_ratio = logp_ref - logp_theta
r = torch.exp(log_ratio)
k3 = r - log_ratio - 1.0  # 标量期望 == D_KL(pi_theta || pi_ref)

# 【写法 A：作为独立正则项直接自动微分】-> 梯度精确等于前向 KL: d/dtheta D_KL(pi_ref || pi_theta)！
loss_forward_kl = policy_loss + beta_kl * k3.mean()

# 【写法 B：严格优化反向 KL 的正确写法】-> 必须用 .detach() 截断奖励/优势中的梯度！
# 方式 B1（经典得分函数）：E[sg(log(pi_theta / pi_ref)) * log pi_theta]
loss_reverse_kl_score = policy_loss + beta_kl * ((-log_ratio).detach() * logp_theta).mean()
# 方式 B2（完整莱布尼茨展开）：k3 + sg(k3) * log pi_theta，精确还原 d/dtheta E_{pi_theta}[k3]
loss_reverse_kl_leibniz = policy_loss + beta_kl * (k3 + k3.detach() * logp_theta).mean()

# 【危险错写 C：把未 detach 的 k3 直接扣进 Advantage 再乘 logp_theta】
# adv_bad = adv_raw - beta_kl * k3  # <-- 忘记 .detach()！
# loss_bad = -(adv_bad * logp_theta).mean()
# 后果：对 adv_bad * logp_theta 求导会多出 -(-beta_kl * dk3/dtheta * logp_theta) 项！
# 由于 logp_theta 恒为负数（典型 -2 到 -10），乘上负号后不仅量级被 logp_theta 放大数倍，
# 更会把 KL 梯度方向彻底反转，直接把策略推离参考模型直至发散！
```

读懂上面这十几行代码，就已经避开了在线 RL 实现里最隐蔽的两个工程大坑。第一，当你把 `k3` 直接加到损失里做自动微分（写法 A）时，代码没报错、且损失值也在稳步下降，但你实际最小化的是**前向 KL** $D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \,\|\, \pi_\theta)$（偏重盖住参考模型的所有模式、保多样性）而非**反向 KL** $D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\mathrm{ref}})$（偏重锁定高置信峰）。第二，如果你习惯把 KL 惩罚当作“每步奖励扣减”塞进优势项 $\tilde{A}_t = \hat{A}_t - \beta_{\mathrm{KL}} k_{3,t}$ 再去乘以策略代理，**一旦忘记对 `k3` 调用 `.detach()`（错写 C）**，自动微分在展开乘积 $\nabla_\theta(\tilde{A}_t \ln \pi_\theta)$ 时会对 $\tilde{A}_t$ 里的 `k3` 再次求导并乘以恒为负值的 $\ln \pi_\theta$，瞬间造成梯度符号反转与量级爆炸！

<a name="sec-27-2-2"></a>

### 27.2.2 为什么直接对 `k3` 求导会精确变成前向 KL？

下面用三步零跳步微积分彻底拆穿背后的数学原因。在蒙特卡洛采样中，样本 $y$ 是从当前策略 $\pi_\theta$ 抽出来的，而 PyTorch 的自动微分把已经采样好的离散 Token $y$ 视为常数（即采样分布自带了 $\operatorname{sg}[\pi_\theta]$），只对被积函数 $k_3(r(y; \theta))$ 内部显式出现的 $\theta$ 求导。对期望 $\mathbb{E}_{y \sim \pi_\theta}[k_3(r)]$ 按莱布尼茨乘积法则求全导数，应当包含两项：

$$
\nabla_\theta D_{\mathrm{KL}}\!\left(\pi_\theta \,\|\, \pi_{\mathrm{ref}}\right)
= \nabla_\theta \sum_y \pi_\theta(y)\, k_3\!\bigl(r(y)\bigr)
= \underbrace{\mathbb{E}_{y \sim \operatorname{sg}[\pi_\theta]}\!\left[\nabla_\theta k_3\!\bigl(r(y)\bigr)\right]}_{\mathrm{Path\ Term\ (direct\ autodiff\ on\ } k_3\mathrm{)}}
+ \underbrace{\mathbb{E}_{y \sim \operatorname{sg}[\pi_\theta]}\!\left[\operatorname{sg}\!\bigl[k_3(r(y))\bigr]\,\nabla_\theta \ln \pi_\theta(y)\right]}_{\mathrm{Score\ Function\ Term}}
\tag{27-6}
$$

式中 $\operatorname{sg}[\cdot]$ 表示停止梯度传播。现在单独把第一项（直接对 `k3` 自动微分）零跳步算出来：由于 $\nabla_\theta r = \nabla_\theta(\pi_{\mathrm{ref}} / \pi_\theta) = -r\,\nabla_\theta \ln \pi_\theta$ 且 $\nabla_\theta(-\ln r) = +\nabla_\theta \ln \pi_\theta$，两项相加得出 $\nabla_\theta k_3(r) = (1 - r)\nabla_\theta \ln \pi_\theta$。对其关于 $y \sim \pi_\theta$ 取期望并拆成两项：

$$
\begin{aligned}
\mathbb{E}_{y \sim \operatorname{sg}[\pi_\theta]}\!\left[\nabla_\theta k_3\!\bigl(r(y)\bigr)\right]
&= \sum_y \pi_\theta(y)\,\bigl(1 - r(y)\bigr)\,\nabla_\theta \ln \pi_\theta(y) \\
&= \underbrace{\sum_y \pi_\theta(y)\,\nabla_\theta \ln \pi_\theta(y)}_{=\,\nabla_\theta \sum_y \pi_\theta(y)\,=\,0}
 - \sum_y \pi_\theta(y)\,\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)}\,\nabla_\theta \ln \pi_\theta(y) \\
&= -\sum_y \pi_{\mathrm{ref}}(y)\,\nabla_\theta \ln \pi_\theta(y)
 = \nabla_\theta \sum_y \pi_{\mathrm{ref}}(y)\,\ln\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)}
 = \nabla_\theta D_{\mathrm{KL}}\!\left(\pi_{\mathrm{ref}} \,\|\, \pi_\theta\right)
\end{aligned}
\tag{27-7}
$$

式中第一项因概率分布归一化精确消去，第二项的分子分母 $\pi_\theta(y)$ 精确约掉，剩下的竟一字不差地等于**前向 KL 散度 $D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \,\|\, \pi_\theta)$ 的真实梯度**！退化极限自检：当 $\pi_\theta = \pi_{\mathrm{ref}}$ 时，$r(y) \equiv 1$，前后向 KL 的梯度都精确归零；可一旦策略开始偏离参考分布，两者就会越拉越远。

![图 25-3：Schulman KL k3 自动微分方向反转机理与单卡 A800 在线 RL 显存结构](../figures/svg/svg_v3_v4_04_a800_rl_vram_kl_k3.svg)

*图 25-3 左侧对照了直接对 `k3` 求导（落入前向 KL 梯度）与加 `.detach()` 后的完整反向 KL 梯度路径（`k3 + k3.detach()*log pi` 与 `k1.detach()`），并警示 Reward 扣减漏写 `.detach()` 引发的符号反转；右侧同步给出 §27.6 将详细拆解的单卡 A800（`80 GiB`，`G = 4, L = 2048`）在线强化学习显存条。*

<details data-pdf-mode="open-compact"><summary>[数学深潜] 45 秒纯分数手算证伪与 G35 内核实跑精确对拍（二元词表 [3/4, 1/4]）</summary>

设一个极简二元词表策略由单个 logit 参数 $z$ 控制：$\pi_\theta(z) = [\sigma_{\mathrm{sig}}(z),\, 1 - \sigma_{\mathrm{sig}}(z)]$，参考分布为均匀分布 $\pi_{\mathrm{ref}} = [\frac{1}{2}, \frac{1}{2}]$。在 $\pi_\theta = [\frac{3}{4}, \frac{1}{4}]$ 处（对应 $z_0 = \ln 3$）：

1. 算比值与系数：$r = [\frac{1/2}{3/4},\, \frac{1/2}{1/4}] = [\frac{2}{3},\, 2]$，于是 $1 - r = [+\frac{1}{3},\, -1]$。
2. 算对数概率对 $z$ 的导数：$\frac{\partial \ln \pi_\theta(0)}{\partial z} = 1 - \frac{3}{4} = +\frac{1}{4}$，$\frac{\partial \ln \pi_\theta(1)}{\partial z} = -\frac{3}{4}$。
3. 算直接对 `k3` 自动微分的期望梯度：
   $$\frac{3}{4} \cdot \left(+\frac{1}{3}\right) \cdot \left(+\frac{1}{4}\right) + \frac{1}{4} \cdot (-1) \cdot \left(-\frac{3}{4}\right) = \frac{1}{16} + \frac{3}{16} = +\frac{4}{16} = +\frac{1}{4} = +0.25$$
4. 对照真实前向 KL 梯度：$\frac{\partial}{\partial z} D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \,\|\, \pi_\theta) = \pi_\theta(0) - \pi_{\mathrm{ref}}(0) = \frac{3}{4} - \frac{1}{2} = \mathbf{+0.25}$——两者严丝合缝！
5. 对照真实反向 KL 梯度：$\frac{\partial}{\partial z} D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\mathrm{ref}}) = \frac{3}{4} \cdot \frac{1}{4} \cdot \bigl(\ln\frac{3}{2} - \ln\frac{1}{2}\bigr) = \frac{3}{16}\ln 3 \approx \mathbf{+0.2060}$。

实跑 [`g35_six_rlvr_kl_k3.py`](../codes/kernels/g35_six_rlvr_kl_k3.py) 的 `kl_k3_grad_check()`（中心差分核验）：`fd_k3_autodiff_grad = +0.2500`，与解析前向 KL 梯度 `+0.2500` 一致；而停梯度反向 KL 代理与完整莱布尼茨形式双双给出 `+0.2060`，与解析反向 KL 梯度 `+0.2060` 吻合。当策略进一步自信到 $\pi_\theta = [0.9, 0.1]$ 时，前向 KL 梯度升至 `+0.4000`，而真实反向 KL 梯度仅为 `+0.1978`，两者偏差扩大至 **`2.02×`**。

</details>

<a name="sec-27-2-3"></a>

### 27.2.3 工程口径决策与 KL 反例警示：为什么 KL 牵引绳防不住“听觉失明”

弄清方向之后，工程选型反而变得透明：如果任务需要保护生成多样性（例如开放式音频推理探索多种声学线索），选用写法 A 直接对 `k3` 求导并无不可，只需在实验记录中诚实标注“优化的是前向 KL 覆盖约束”；如果任务要求严格抑制低概率胡言乱语、向参考分布高置信区收拢（如语音指令严格遵从或全双工安全锚定），则应采用写法 B1 或 B2（带 `.detach()` 截断）实现无偏反向 KL。

最后还要留下一条针对音频 Thinker 的核心警示：**无论前向 KL 还是反向 KL，都治不好本章开头那起“静音蒙对答案”的听觉失明事故**。原因一语中的——参考模型 $\pi_{\mathrm{ref}}$ 本身是在海量纯文本上预训练、再经过音频微调的底座，它体内天然带着极强的纯文本语言先验。当你把 KL 系数 $\beta_{\mathrm{KL}}$ 调大、拼命把新策略拉回 $\pi_{\mathrm{ref}}$ 时，你拉回的恰恰是那个爱靠文字常识猜题的旧习惯！要根治听觉失明，不能靠 KL 牵引绳，而必须靠第 26 章的反事实遮音双门控（MGRD）从奖励端精准断粮。

稳住 KL 牵引绳后，我们把标准 GRPO 正式放上跑道。可只要把前面 4 份考卷里的一份错答拉长 4 倍，立刻就能从公式里揪出四处会把模型带偏的结构漏洞——这也正是接下来四大主干优化器逐一动手术的起点。

---

<a name="sec-27-3"></a>

## 27.3 主干四强 RLVR 优化器：一个病灶、一根手术刀

文本与音频领域的无价值网络优化器并非彼此孤立的发明，而是一条清晰的“发现漏洞 → 动一根手术刀 → 在更大尺度暴露新漏洞”的因果演进链：**GRPO** 拆掉了 Critic，但埋下长度偏差、难度方差放大与探索熵坍缩；**DAPO** 补上非对称裁剪、动态过滤与全局 Token 聚合；**Dr. GRPO** 从数学期望层面彻底拆除长度与标准差双重偏差；而当模型跨入稀疏 MoE 与长音频思维链时，**GSPO** 把比率从逐词升级为整句几何平均。本节按因果先后逐一推导，并全部配以 1 分钟内可心算核验的数字反例。

<a name="sec-27-3-1"></a>

### 27.3.1 GRPO：去 Critic 的起点与四大隐藏病灶

**组相对策略优化（GRPO，`arXiv:2402.03300`）** 对同一音频提示 $x$ 并行采出 $G$ 条轨迹 $\{y_1, \dots, y_G\}$，拿到外部裁判标量回报 $\{R_1, \dots, R_G\}$ 后，直接计算组内均值与总体标准差（分母为 $G$ 即 `ddof=0`，因为这 $G$ 条就是本步更新的全部有限集合）构造归一化组相对优势：

$$
\mu_R = \frac{1}{G}\sum_{j=1}^{G} R_j,
\qquad
\sigma_R = \sqrt{\frac{1}{G}\sum_{j=1}^{G}\left(R_j - \mu_R\right)^2},
\qquad
\hat{A}_j = \frac{R_j - \mu_R}{\sigma_R + \delta_r}
\tag{27-8}
$$

式中 $\mu_R$ 与 $\sigma_R$ 分别为同组 $G$ 条回答回报的均值与总体标准差，$\delta_r \approx 10^{-8}$ 为防除零微项。将 $\hat{A}_j$ 广播给第 $j$ 条轨迹里的每一个 Token，叠加 PPO 裁剪代理与 KL 惩罚，得到标准 GRPO 目标函数：

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta)
= \mathbb{E}_{x,\, \{y_j\}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}\frac{1}{L_j}\sum_{t=1}^{L_j}
\left(
\min\!\Bigl(\rho_{j,t}(\theta)\hat{A}_j,\;\operatorname{clip}\!\bigl(\rho_{j,t}(\theta), 1 - \varepsilon, 1 + \varepsilon\bigr)\hat{A}_j\Bigr)
- \beta_{\mathrm{KL}}\, \widehat{D}_{\mathrm{KL}}^{(k_3)}
\right)
\right]
\tag{27-9}
$$

式中 $L_j = \lvert y_j\rvert$ 为第 $j$ 条轨迹的长度，$\varepsilon = 0.20$ 为对称裁剪半径。

看似优雅的式 `(25-8)` 与 `(25-9)`，一上真实音频推理任务就会立刻暴露四重病灶：

1. **病灶一 · 长错答惩罚被稀释（长度偏差）**：假设 `4` 份考卷得分 $R = [1, 1, 0, 0]$，心算得 $\mu_R = 1/2$、$\sigma_R = 1/2$，优势 $\hat{A} = [+1, +1, -1, -1]$。设两份答对卷与第 `3` 份短错答长度均为 $L = 2$，而第 `4` 份长错答唠叨了 $L = 8$ 个词。代入式 `(25-9)` 的系数 $\frac{1}{G \cdot L_j}$：短错答每个词分摊到的负梯度权重是 $\frac{1}{4 \times 2} = \mathbf{\frac{1}{8}}$（`-0.125`），而长错答每个词分摊到的负梯度权重被拉薄到 $\frac{1}{4 \times 8} = \mathbf{\frac{1}{32}}$（`-0.03125`）——**写废话把单个错词受到的惩罚轻罚了整整 `4` 倍**！模型在几次迭代后就会迅速学会“拿不准就狂写长篇大论摊薄扣分”，导致错误思维链越训越长。
2. **病灶二 · 全平局零方差空转与难度偏差**：对二元通过率为 $p$ 的音频问答采样 $G$ 条，全对（概率 $p^G$）或全错（概率 $(1-p)^G$）时组内方差 $\sigma_R = 0$，策略代理梯度精确归零：

$$
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G,
\qquad
U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G
\tag{27-10}
$$

式中 $P_{\mathrm{collapse}}$ 为整组零方差空转概率，$U_{\mathrm{eff}}$ 为有效算力利用率。15 秒心算：`G = 8` 时，中等题 $p = 0.5$ 空转率仅 $2 \times 0.5^8 \approx \mathbf{0.8\%}$；可一旦题目稍简单（$p = 0.95$），全对空转率骤升至 $0.95^8 \approx \mathbf{66.3\%}$，三分之二昂贵的音频采样全在空转！反之，在极简单题（`[1, 1, 1, 0]`）或极难题（`[1, 0, 0, 0]`）里，$\sigma_R = \sqrt{3}/4 \approx 0.433$ 比中等题的 $0.5$ 更小，除以 $\sigma_R$ 反而把极易或极难题的梯度权重异常放大，造成隐蔽的难度偏差。

3. **病灶三 · 对称裁剪扼杀低概率探索词（熵坍缩）**：音频推理里触发自我纠错的转折词（如 `"Wait"`、`"不过刚才是警笛声"`）在初始策略里概率往往低至 `0.01`。对称上界 `1 + 0.20 = 1.20` 最多只允许它在单次更新中涨到 `0.012`，一旦跨过 `1.20` 梯度瞬间归零；而高频安全废话（原概率 `0.80`）乘 `1.20` 一步就能冲到 `0.96`，结果探索词永远长不大，策略熵迅速坍缩。
4. **病灶四 · 稀疏 MoE 逐词路由尖峰**：在稀疏 MoE 上，单步路由器换专家即可让单个 Token 的 $\rho_{j,t}$ 暴冲数十倍，逐词裁剪无法平抑整句方差。

![图 25-4：GRPO 零方差坍塌 U 形墙与单一代理指标剪刀叉效应](../figures/fig56_ch11_grpo_zero_variance_collapse.png)

*图 25-4 左栏 U 形墙直观显示：在 $p \to 0$ 与 $p \to 1$ 两侧，固定 $G = 8$ 的零方差空转率迅速冲过 `66%`；右栏预告了 §27.5 的单指标奖励投机剪刀叉——代理分一路改善，真实听感却在越过拐点后持续下滑。*

<a name="sec-27-3-2"></a>

### 27.3.2 DAPO：Clip-Higher、动态采样与 Token 级全局损失

针对 GRPO 的前三项病灶，**DAPO（`arXiv:2503.14476`）** 一次性落了三根精准手术刀：第一，**解耦上下裁剪界（Clip-Higher）**，保留收紧下界 $\varepsilon_{\mathrm{low}} = 0.20$ 防止好词概率骤跌，同时把上界放宽至 $\varepsilon_{\mathrm{high}} = 0.28$ 给低概率反思词留足上升跑道；第二，**动态采样（Dynamic Sampling）**，在线过滤掉全对或全错的零方差平局组，只保留满足 $0 < \lvert\{j : R_j = 1\}\rvert < G$ 的有效组凑齐满批；第三，**Token 级全局分母**，把每条轨迹各自除以 $1 / L_j$ 改成除以整组总 Token 数 $\sum_{j=1}^G L_j$：

$$
\mathcal{J}_{\mathrm{DAPO}}(\theta)
= \mathbb{E}_{x,\, \{y_j\}}\!\left[
\frac{1}{\sum_{j=1}^{G} L_j}
\sum_{j=1}^{G}\sum_{t=1}^{L_j}
\min\!\Bigl(\rho_{j,t}(\theta)\hat{A}_j,\;\operatorname{clip}\!\bigl(\rho_{j,t}(\theta),\, 1 - \varepsilon_{\mathrm{low}},\, 1 + \varepsilon_{\mathrm{high}}\bigr)\hat{A}_j\Bigr)
\right]
\tag{27-11}
$$

式中分母 $\sum_{j=1}^{G} L_j$ 为全组所有轨迹的 Token 总数，采样分布隐式附加动态过滤条件 $\sigma_R > 0$，典型裁剪界为 $\varepsilon_{\mathrm{low}} = 0.20$、$\varepsilon_{\mathrm{high}} = 0.28$。

**两个 15 秒口算验证 DAPO 的收益**：① 反思词 `"Wait"` 旧概率 `0.01`、新概率涨到 `0.0125`，比率 $\rho = 1.25$：在 GRPO（上界 `1.20`）中正梯度被直接掐成 `0`，在 DAPO（上界 `1.28`）中完整存活，策略熵显著放缓衰减；② 回到上面 `L = [2, 2, 2, 8]` 的 4 份考卷（总 Token 数 `14`），在 DAPO 中无论短错答还是长错答，每个错词承受的梯度权重完全相等（均为 `-1/14 ≈ -0.0714`），于是长错答（`8` 词）承受的总负罚是短错答（`2` 词）的 **`4` 倍**（`-0.5714` vs `-0.1429`），直接堵死了靠堆废话逃罚的漏洞！

**音频迁移的一条关键警示**：DAPO 论文在纯数学竞赛题上移除了 KL 惩罚（设 $\beta_{\mathrm{KL}} = 0$）以换取极致探索；但在开放式音频问答、副语言理解与全双工对话中，完全取消 KL 锚定会让模型很快偏离自然口语分布、滋生怪异格式模板。音频任务接入 DAPO 时，建议保留温和 KL 系数（如 $\beta_{\mathrm{KL}} \in [0.005, 0.02]$），并留意极难题触发动态重采时拉长墙钟时间的开销。

<a name="sec-27-3-3"></a>

### 27.3.3 Dr. GRPO：拆除长度与标准差双重偏差，还原无偏策略梯度

DAPO 虽把组内各词的权重拉平了，但分母 $\sum_j L_j$ 依然随当前采样出来的总长度随机波动，而且优势计算仍然保留了除以 $\sigma_R$ 带来的难度偏差。**Dr. GRPO（`arXiv:2503.20783`）** 从策略梯度无偏性的第一性原理出发，给出了更干脆的两步手术：第一，用全训练统一的固定常数 $C_{\max}$（例如最大生成长度上界 $L_{\max}$）替代变长分母 $L_j$；第二，彻底移除优势分母上的 $\sigma_R$，回归最纯粹的去均值优势 $\tilde{A}_j = R_j - \mu_R$：

$$
\tilde{A}_j = R_j - \frac{1}{G}\sum_{k=1}^{G} R_k,
\qquad
\mathcal{J}_{\mathrm{Dr.GRPO}}(\theta)
= \mathbb{E}_{x,\, \{y_j\}}\!\left[
\frac{1}{G \cdot C_{\max}}\sum_{j=1}^{G}\sum_{t=1}^{L_j}
\min\!\Bigl(\rho_{j,t}(\theta)\tilde{A}_j,\;\operatorname{clip}\!\bigl(\rho_{j,t}(\theta),\, 1 - \varepsilon,\, 1 + \varepsilon\bigr)\tilde{A}_j\Bigr)
\right]
\tag{27-12}
$$

式中 $C_{\max}$ 为与当前采样长度无关的固定归一化常数，$\tilde{A}_j$ 为未除标准差的组中心化优势。因为分母 $G \cdot C_{\max}$ 是常量、$\mu_R$ 对 $y_j$ 的期望贡献为零（采用留一基线严格无偏，组均值仅差常数因子 $(G-1)/G$），Dr. GRPO 严格恢复了无偏策略梯度估计。读者可点击站内超链对照 [R1-Zero 批判分析原图（Dr. GRPO Fig. 1）](../figures/papers/tier2/PF-76.png)，直观看见移除长度偏差后，模型在相同准确率下不再盲目拉长错误思维链的实证曲线。

继续用同一组 4 份考卷（`L = [2, 2, 2, 8]`、$R = [1, 1, 0, 0]$、取固定常数 $C_{\max} = 8$）10 秒口算：优势 $\tilde{A} = [+0.5, +0.5, -0.5, -0.5]$，公共尺度 $\frac{1}{4 \times 8} = \frac{1}{32}$。于是短错答与长错答的每个错词梯度精确相等，均为 $-\frac{0.5}{32} = -\frac{1}{64}$（`-0.015625`），长错答整句总罚 `-0.125` 恰为短错答 `-0.03125` 的 `4` 倍；且不论简单题 `[1, 1, 1, 0]` 还是中等题 `[1, 1, 0, 0]`，单条错答都不会再被极小 $\sigma_R$ 畸变放大。**可证伪失效边界**：当音频多任务混训的奖励量纲悬殊时（例如 ASR 奖落在 `[0, 1]` 而全双工综合奖落在 `[-5, +5]`），去掉 $1/\sigma_R$ 会让大量纲任务压倒小量纲任务，因此在进入 Dr. GRPO 前必须在外部先把各类奖励统一缩放到同量纲。

![图 25-5：GRPO、DAPO、SAPO 与 CISPO 梯度门控曲线及 Dr. GRPO 消除长错句惩罚稀释对比](../figures/fig158_ch10_rl_gate_dapo_sapo_cispo.png)

*图 25-5 右栏（b）将错答长度从 `40` 拉到 `400`：原版 GRPO 的单个错词负罚被稀释成原来的 `1/10`，而 Dr. GRPO 把惩罚曲线拉成水平直线，彻底封死“靠堆废话逃避扣分”的捷径；左栏（a）同步对比了四种门控在越界区的导数分叉，将在 §27.4 展开。*

<a name="sec-27-3-4"></a>

### 27.3.4 GSPO：序列级几何平均比率与 `4e-4` 窄窗救活稀疏 MoE

当音频大模型从 `7B` 稠密主干升级到 `30B-A3B` 稀疏混合专家（MoE，例如每层 `128` 选 `8` 专家）时，前面三套逐 Token 计算比率 $\rho_{j,t}$ 的优化器都会在几十步内遇到路由抖动灾难：哪怕门控权重只改动了万分之一，某些边界声学 Token 也会突然从专家 A 跳槽到专家 B，令单步对数概率瞬变 $\pm 1.5$、比率 $\rho_{j,t}$ 蹿升至 `4.5` 甚至 `40` 以上。按照 §27.1.3 点破的负优势漏洞，只要该轨迹拿到负优势，单个路由尖峰就能一拳砸崩整批梯度。

**组序列策略优化（GSPO，`arXiv:2507.18071`）** 从根本上重写了重要性比率的粒度：既然强化学习奖励是按整条轨迹发放的，重要性采样比率也应当定义在**序列级**，而非逐词拼凑。为了消除不同轨迹长度引起的数值下溢，GSPO 取整句逐词比率的**长度归一化几何平均值** $s_j(\theta)$：

$$
s_j(\theta)
= \left(\frac{\pi_\theta(y_j \mid x)}{\pi_{\mathrm{old}}(y_j \mid x)}\right)^{\frac{1}{L_j}}
= \exp\!\left(\frac{1}{L_j}\sum_{t=1}^{L_j}\ln\frac{\pi_\theta\!\left(y_{j,t} \mid x, y_{j,<t}\right)}{\pi_{\mathrm{old}}\!\left(y_{j,t} \mid x, y_{j,<t}\right)}\right)
\tag{27-13}
$$

式中 $s_j(\theta)$ 为第 $j$ 条轨迹的序列级几何平均重要性比率，$L_j = \lvert y_j\rvert$ 为轨迹长度。将 $s_j(\theta)$ 代入裁剪代理并对未裁剪分支求导，得到整句所有 Token 共享同一标量权重的策略梯度：

$$
\mathcal{J}_{\mathrm{GSPO}}(\theta)
= \mathbb{E}_{x,\, \{y_j\}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}
\min\!\Bigl(s_j(\theta)\hat{A}_j,\;\operatorname{clip}\!\bigl(s_j(\theta),\, 1 - \varepsilon_{\mathrm{GSPO}},\, 1 + \varepsilon_{\mathrm{GSPO}}\bigr)\hat{A}_j\Bigr)
\right],
\qquad
\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}
= \frac{s_j(\theta)\,\hat{A}_j}{G \cdot L_j}\sum_{t=1}^{L_j}\nabla_\theta \ln \pi_\theta(y_{j,t})
\tag{27-14}
$$

式中 $\varepsilon_{\mathrm{GSPO}}$ 为序列级裁剪半径，工业推荐区间严格锁定在 **`3e-4` 至 `4e-4`**（绝不可复用词级的 `0.20`）。

**两条 15 秒必背口算诀窍**如下：

1. **为什么必须用几何平均而非算术平均？** 假设相邻两步因 MoE 路由抖动出现一正一负的对数概率偏移 `+1.5` 与 `-1.5`，对应比率为 `4.48` 与 `0.22`。若取算术平均，均值高达 `(4.48 + 0.22) / 2 = 2.35`，高尖峰根本消不掉；而几何平均等于 $\sqrt{4.48 \times 0.22} = \exp((+1.5 - 1.5)/2) = \mathbf{1.00}$，正负路由跳变在对数空间里精确抵消！
2. **为什么 $\varepsilon_{\mathrm{GSPO}}$ 必须锁死在 `4e-4` 量级？** 在一条 `L = 100` 词的长回答里，用小量复利近似 $(1 + \varepsilon)^L \approx 1 + L\varepsilon$ 心算：把 $\varepsilon_{\mathrm{GSPO}}$ 设为 `4e-4`（单步平均偏 `0.04%`），整句联合概率比刚好偏离 `100 × 0.04% = 4%`（精确值 $1.0004^{100} \approx 1.041$），稳稳锁住整句信任域；一旦有人误把词级 `0.20` 填进序列级裁剪，整句联合比率将被放行到 $1.20^{100} \approx \mathbf{8.3 \times 10^7}$，信任域形同虚设！

**可证伪失效边界**：在超长密集输出任务中（例如 `5` 分钟连续语音转写里仅末尾一句话出错），纯序列级均值会把全句几百个正确词的权重和末尾错词揉在一起稀释局部纠错信号，此时需要配合片段级优势或第 26 章的动态关键窗掩码。

![图 25-6：稀疏 MoE 音频强化学习中 Token 级 GRPO 路由尖峰与序列级 GSPO 几何均值平滑对比](../figures/fig151_concept_grpo_vs_gspo_moe_routing.png)

*图 25-6 左侧（a）展示单个序列中仅有两个词触发 MoE 专家跳槽就耸起 `3.28` 与 `3.22` 的剧烈尖峰；右侧（b）经序列级几何平均后整句比率平滑压回 `1.14` 附近，搭配 `4e-4` 窄窗即可让稀疏 MoE 在线 RL 稳健收敛。*

为了直观分辨 Token 级路由方差崩塌与序列级平滑对齐在发声端的听感反差，下表挂载随仓 **`ch10`** 共享增益对照对（`16 kHz` 单声道，`2.56 s`，真实英文表现力语音母源，统一导出增益 **`0.844665`**；**试听前请调低音量**）：

| 试听文件（`ch10` 共享增益对照对） | 帧间基频抖动 `RMS` | 听辨焦点（GRPO 高温崩塌 vs GSPO 平滑对齐） |
|---|---|---|
| [ch10_grpo_collapse_high_temp_jitter.wav](../codes/chapters/ch10/audio/ch10_grpo_collapse_high_temp_jitter.wav) | `105.04 Hz`（抬升 `1.05×`） | **GRPO 高温抖动崩塌**：`40 ms` 帧级音高/语速颤振叠加振幅抖动，在 `0.86–1.06 s` 与 `1.62–1.82 s` 出现 `64 ms` 三连结巴重复 |
| [ch10_gspo_aligned_smooth_speech.wav](../codes/chapters/ch10/audio/ch10_gspo_aligned_smooth_speech.wav) | `99.89 Hz`（基线） | **GSPO 序列平滑对照**：同源真实表现力女声保持连贯韵律与自然吐字，无帧级路由抖动与卡顿重复 |

上述四套主干优化器已经足以覆盖九成以上的音频在线 RL 落地场景，但它们共享一个共同特性：**全部采用硬裁剪**——只要比率跨过上下阈值，该位置的梯度就瞬间断流归零。如果希望极端探索词在有界范围内继续回传梯度，或者让负优势的衰减速度平滑快于正优势，就需要再认识两套最新的连续门控前沿变体（首次阅读可折叠跳过，直接进入 §27.5）。

---

<a name="sec-27-4"></a>

## 27.4 `[前沿进阶·可跳过]` CISPO、SAPO 与 `G35` 六大优化器实跑对拍

<a name="sec-27-4-1"></a>

### 27.4.1 CISPO：裁剪重要性权重，但不断开对数概率梯度

在长思维链推理里，真正决定解题成败的往往是少数几个分叉反思词（如 `"However"`、`"再听一遍高频段"`）。这些词因为旧概率极低，比率 $\rho_{j,t}$ 很容易一步冲到 `1.5`，在 GRPO、DAPO 和 Dr. GRPO 里触发硬裁剪后梯度直接归零，导致最宝贵的顿悟词反而学不到梯度。**CISPO（`arXiv:2506.13585`）** 用一行极其精巧的改动打破了硬裁剪死区：把 $\operatorname{clip}(\rho_{j,t})$ 用停梯度算子 $\operatorname{sg}[\cdot]$ 封住当作纯标量系数，直接乘在可导的 $\ln \pi_\theta$ 上：

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta)
= \mathbb{E}_{x,\, \{y_j\}}\!\left[
\frac{1}{G}\sum_{j=1}^{G}\frac{1}{L_j}\sum_{t=1}^{L_j}
\operatorname{sg}\!\Bigl(\operatorname{clip}\!\bigl(\rho_{j,t}(\theta),\, 1 - \varepsilon_{\mathrm{low}},\, 1 + \varepsilon_{\mathrm{high}}\bigr)\Bigr)
\,\hat{A}_j\,\ln \pi_\theta\!\left(y_{j,t} \mid x, y_{j,<t}\right)
\right]
\tag{27-15}
$$

式中 $\operatorname{sg}[\cdot]$ 截断比率自身的反向传播，但保留 $\ln \pi_\theta$ 的完整梯度通路。15 秒口算对比：面对反思词 `"However"`（$\rho = 1.5 > 1.28, \hat{A} = +1$），GRPO 与 DAPO 的梯度全为 `0`，而 CISPO 把权重封顶在 `1.28` 后依然稳定回传 `+1.28 · ∇ln π` 的有界推力！代价是失去硬零屏障后，在高离策延迟下须收紧 $\varepsilon_{\mathrm{high}}$ 并绑定 KL 与熵熔断。

<a name="sec-27-4-2"></a>

### 27.4.2 SAPO：严格区分代理目标、软门控导数与非对称温度

相比 CISPO 依然保留了分段常数封顶，**SAPO（`arXiv:2511.20347`）** 彻底弃用硬截断，用光滑的 Sigmoid 钟形曲线给每个 Token 赋予随偏离程度指数衰减的软门控权重，并且刻意为正优势和负优势设置不对称温度 $\tau_{\mathrm{sapo}}^+ < \tau_{\mathrm{sapo}}^-$（让负优势衰减得更快，防止大力压低一个错词时把概率质量胡乱挤向其他无关乱码词）。推导与编码实现 SAPO 时，必须严格区分以下三项：

$$
f(\rho) = \frac{4}{\tau_{\mathrm{sapo}}}\,\sigma_{\mathrm{sig}}\!\bigl(\tau_{\mathrm{sapo}}(\rho - 1)\bigr),
\qquad
f'(\rho) = 4\,s\,(1 - s) \in (0, 1],
\qquad
\frac{\partial \bigl(f(\rho)\hat{A}\bigr)}{\partial \ln \pi_\theta}
= \rho\, f'(\rho)\, \hat{A}
\tag{27-16}
$$

式中 $s = \sigma_{\mathrm{sig}}(\tau_{\mathrm{sapo}}(\rho - 1))$ 为标准 Sigmoid 函数，$\tau_{\mathrm{sapo}} \in \{\tau_{\mathrm{sapo}}^+,\, \tau_{\mathrm{sapo}}^-\}$ 按优势正负选取（典型取 $\tau_{\mathrm{sapo}}^+ = 1.0,\, \tau_{\mathrm{sapo}}^- = 1.05$）。请特别留意链式法则多出来的那一个 $\rho$：代理目标因子是 $f(\rho)$，它对 $\rho$ 的导数是峰值恰好等于 `1` 的对称钟形软门控 $f'(\rho) = 4s(1-s)$，而对 $\ln \pi_\theta$ 求导时因 $\partial \rho / \partial \ln \pi_\theta = \rho$，最终乘在 $\hat{A}\nabla_\theta \ln \pi_\theta$ 上的实际总系数是 $\rho\, f'(\rho)$。

**30 秒纯分数口算核验三个解析检查点（取 $\tau_{\mathrm{sapo}} = 1.0$）**：

- 无偏离点 $\rho = 1$：$\tau(\rho - 1) = 0 \implies s = \frac{1}{2}$，代理值 $f(1) = 4 \cdot \frac{1}{2} = \mathbf{2.0}$，导数软门控 $f'(1) = 4 \cdot \frac{1}{2} \cdot \frac{1}{2} = \mathbf{1.0}$（零偏离时与标准策略梯度无缝等价）；
- 温和偏离点 $\rho = 1 + \ln 3$：$s = \frac{3}{4}$，代理值 $f = 4 \cdot \frac{3}{4} = \mathbf{3.0}$，软门控平滑降至 $f' = 4 \cdot \frac{3}{4} \cdot \frac{1}{4} = \mathbf{\frac{3}{4} = 0.75}$；
- 较远偏离点 $\rho = 1 + \ln 7$：$s = \frac{7}{8}$，代理值 $f = 4 \cdot \frac{7}{8} = \mathbf{3.5}$，软门控继续平滑衰减为 $f' = 4 \cdot \frac{7}{8} \cdot \frac{1}{8} = \mathbf{\frac{7}{16} = 0.4375}$。

实跑 [`g35_six_rlvr_kl_k3.py`](../codes/kernels/g35_six_rlvr_kl_k3.py) 中 `sapo_weight_and_grad()` 的输出为 `sapo_f_rho = [2.0, 3.0, 3.5]`、`sapo_f_prime_rho = [1.0, 0.75, 0.4375]`，与上述手算一字不差！

![图 25-7：六大 RLVR 优化器机制对照与三分布离策漂移闭环全景](../figures/svg/svg_v3_v4_03_rlvr_6optimizers_offpolicy.svg)

*图 25-7 上半区以 6 枚卡片横向对照由 PPO 基线演进至六大无价值网络优化器（`GRPO / DAPO / Dr.GRPO / GSPO / CISPO / SAPO`）在优势构造、长度归一化与越界门控上的核心差异；下半区绘出 §27.5 将深入剖析的三分布离策漂移链路与 `G35` 重要性比率稳态区间。*

<a name="sec-27-4-3"></a>

### 27.4.3 实跑 `G35` 内核：三大压力场景下的六大优化器精确对拍

为了把六套公式的差异落到可复现的真实数值上，我们直接运行纯 NumPy 内核 [`g35_six_rlvr_kl_k3.py`](../codes/kernels/g35_six_rlvr_kl_k3.py)，在三个典型压力场景下收集精确对拍结果：

1. **压力场景一 · 极端越界比率（`run_demo()`，`G = 4`，回报 `[1.0, 0.5, -1.0, -0.5]`，第 `0` 条轨迹首词 $\rho_{0,0} = 1.50 > 1.28$）**：下表直接列出 `G35` 实跑得到的代理目标值与越界首词对 $\ln \pi_\theta$ 的精确梯度 $\partial \mathcal{J} / \partial \ln \pi_{\theta, 0, 0}$；
2. **压力场景二 · 长短错答偏差（`L = [2, 2, 2, 8]`，回报 `[1, 1, 0, 0]`，$C_{\max} = 8$）**：实跑确认 GRPO 短错词梯度 `-0.1250`、长错词梯度被稀释至 `-0.03125`（总罚均为 `-0.2500`）；DAPO 与 Dr. GRPO 则令长短错词单步梯度完全相等（分别为 `-0.0714` 与 `-0.015625`），长错答总罚精准放大为短错答的 `4×`；
3. **压力场景三 · 全零方差平局组（回报 `[1, 1, 1, 1]`）**：实跑确认 GRPO 与 Dr. GRPO 均输出零优势与零目标继续空转占用批槽，唯独 DAPO 返回 `dropped_tie_group = True` 触发动态采样丢弃，保住批内有效梯度密度。

| 优化器（`G35` 实跑对拍） | 默认裁剪上界 $\varepsilon_{\mathrm{high}}$ | 场景一代理目标 $\mathcal{J}$ | 越界首词梯度（$\rho = 1.50$） | 全零方差组处理 | 最适配音频 Thinker 架构 |
|---|---:|---:|---:|---|---|
| **GRPO**（`2402.03300`） | `0.20` | `+0.0259` | **`0.0000`**（硬截断） | 空转（`0` 梯度） | 仅作基线对照，生产建议升级 |
| **DAPO**（`2503.14476`） | `0.28` | `-0.0775` | **`0.0000`**（超 `1.28` 截断） | **动态丢弃** | 稠密 `7B–14B` 声学推理首选 |
| **Dr. GRPO**（`2503.20783`） | `0.20` | `-0.0471` | **`0.0000`**（硬截断） | 空转（须外层过滤） | 抑制长音频 CoT 废话膨胀首选 |
| **GSPO**（`2507.18071`） | **`0.0004`** | `+0.0003` | **`0.0000`**（整句超窄窗） | 整句级归零 | **稀疏 MoE（如 `30B-A3B`）必选** |
| **CISPO**（`2506.13585`） | `0.28` | `+0.0253` | **`+0.1349`**（有界不断流） | 同 GRPO | 保护稀有反思词与关键转折词 |
| **SAPO**（`2511.20347`） | 软门控 | `+0.1016` | **`+0.1486`**（平滑衰减） | 同 GRPO | 稀疏 MoE 叠加连续软护栏前沿 |

*证据等级声明*：`[实测 · codes/kernels/g35_six_rlvr_kl_k3.py 纯 NumPy CPU 确定性运行]`。注意场景一中 GSPO 因第 `0` 条轨迹三词平均对数比率超过 `4e-4` 窄窗，整句被安全保护；而 CISPO 与 SAPO 在 $\rho = 1.50$ 处仍分别保留 `+0.1349` 与 `+0.1486` 的有界非零梯度，印证了“不断流”设计初衷。

把六大优化器的数学公式全部对齐之后，工程落地上立刻会浮现两个常被纯公式推导忽略的真实痛点：一是异步训练框架里“算梯度的模型”和“采样说话的模型”其实并不完全相等；二是即便优化器一尘不染，糟糕的奖励函数依然会诱发出离奇的奖励投机。下一节我们逐一拆解。

---

<a name="sec-27-5"></a>

## 27.5 三分布离策漂移、奖励投机与 `toy09` 实听防线

<a name="sec-27-5-1"></a>

### 27.5.1 三分布离策漂移：Actor、Rollout 引擎与 Reference 的隐形裂谷

教科书式的 PPO/GRPO 公式里通常只写两个策略：当前更新策略 $\pi_\theta$ 和旧策略 $\pi_{\mathrm{old}}$（再加一个冻结的参考策略 $\pi_{\mathrm{ref}}$）。但在真实的多卡或单卡异步音频 RL 系统（如 `verl-omni`、`ms-swift` 接入 `vLLM / SGLang`）中，实际同时存在着**三个彼此不同的概率分布**：

1. **训练侧 Actor 分布 $\pi_\theta$**：运行在 PyTorch + FSDP/DeepSpeed 侧，采用 BF16 精确算子与梯度检查点，负责反向传播更新权重；
2. **采样侧 Rollout 引擎行为分布 $\pi_{\mathrm{beh}}$**：运行在 `vLLM` 或 `SGLang` 侧，为了把长思维链采样提速 `4×–8×`，往往启用了 PagedAttention、自定义融合核、甚至 FP8/W4A16 权重量化，而且在异步流水线里可能落后训练权重 `1` 到 `2` 个更新步；
3. **冻结参考分布 $\pi_{\mathrm{ref}}$**：固定在 SFT 终点权重，只负责提供 KL 锚定坐标。

如果你把 `vLLM` 采样出来的轨迹直接交给训练侧，却错误地把训练侧前向重算出的 $\pi_{\mathrm{old}}^{\mathrm{train}}$ 当成真实采样分布，两者之间的数值错配（尤其是 FP8 采样与 BF16 训练的核差异、音频编码器池化舍入差异，以及异步滞后步数）就会把重要性采样变成有偏估计。将真实采样行为分布 $\pi_{\mathrm{beh}}$ 显式拆开，完整的重要性比率应当写作两项之积：

$$
\rho_{j,t}^{\mathrm{full}}(\theta)
= \frac{\pi_\theta\!\left(y_{j,t} \mid s_t\right)}{\pi_{\mathrm{beh}}\!\left(y_{j,t} \mid s_t\right)}
= \underbrace{\frac{\pi_\theta\!\left(y_{j,t} \mid s_t\right)}{\pi_{\mathrm{old}}^{\mathrm{train}}\!\left(y_{j,t} \mid s_t\right)}}_{\mathrm{Inner\ Policy\ Ratio}}
\cdot
\underbrace{\frac{\pi_{\mathrm{old}}^{\mathrm{train}}\!\left(y_{j,t} \mid s_t\right)}{\pi_{\mathrm{beh}}\!\left(y_{j,t} \mid s_t\right)}}_{\mathrm{Staleness\ /\ Drift\ Ratio\ }w_{\mathrm{stale}}}
\tag{27-17}
$$

式中 $\pi_{\mathrm{old}}^{\mathrm{train}}$ 为训练框架在同一批轨迹上的首次前向概率，$\pi_{\mathrm{beh}}$ 为推理引擎生成该 Token 时记录的真实行为采样概率（Rollout 分布），$w_{\mathrm{stale}}$ 度量推理引擎与训练引擎之间的数值和版本漂移。

**工程排雷三条铁律**：第一，推理引擎必须在采样时一并返回每个生成 Token 的真实 `rollout_logprob`，线上持续监控 $\lvert\ln w_{\mathrm{stale}}\rvert$；第二，在 `1×A800（sm_80）` 宿主机上统一保持训练与采样双侧 `BF16`（避免无原生 FP8 指令的软件模拟错位），在支持原生 FP8 的卡上若开启 FP8 采样，一旦观测到 $\lvert\ln w_{\mathrm{stale}}\rvert$ 均值突破 `0.05` 或触发大面积裁剪，应立刻切回 BF16 采样或采用截断离策比率校正（Truncated Importance Sampling，上截断至 `[0.5, 2.0]`）；第三，在稀疏 MoE 主干上，由于同一输入在不同 Batch Size 下可能因并行路由微差跳到不同专家，强烈建议开启 **GSPO 序列级比率**吸收单步路由抖动，并将异步权重同步滞后严格控制在 **One-Step Off-Policy（最大滞后 `1` 步）** 以内。

![图 25-8：序列级几何平均与 Token 级对数比率在 MoE 路由漂移下的分布压缩对照](../figures/fig85_appc_grpo_gspo_ratio_variance.png)

*图 25-8 对数密度直方图验证了 GSPO 在长序列（$L = 64$，跳变率 `15%`）下对离策与路由长尾尖峰的强力压制：逐 Token 比率拖出数十倍重尾，序列级几何平均则紧密收束于 `1.0` 附近。*

<a name="sec-27-5-2"></a>

### 27.5.2 奖励投机（Reward Hacking）解剖与 `toy09` 10 秒实听防线

哪怕优化器与离策校正都一丝不苟，只要奖励函数存在单指标漏洞，在线 RL 强大的搜索能力就会在几百步内精准钻进空子——这就是音频与大模型领域最顽固的 **Reward Hacking（奖励投机）**。它的表现形态在音频两端高度同构：

- **在发声与语音对齐侧**：若只拿外部 ASR 的 `1 - WER` 当唯一奖励，模型会迅速摸索出“把每个字拉长、硬塞 `240 ms` 停顿、把语调压成 `175 Hz` 机器人平调”的机场念经腔——因为机器识别器最喜欢这种机械顿读，WER 一路降到 `3%`，真人听感却彻底崩塌（`WaveRL, arXiv:2612.18324` 也证实向音频硬塞静音会令冻结教师似然奖励虚增）；
- **在 Thinker 推理与理解侧**：同样的投机逻辑会演化成**“无限念经凑字数”**与**“背诵套话模板”**——当规则奖励给长 `<think>` 过程加分、或标准 GRPO 的 $1/L_j$ 稀释了长错答惩罚时，模型会在推理框里反复车轱辘般念诵“让我再仔细听一遍……这段声音包含清晰人声……”，既耗尽 `2,048` 步推理预算，又没有真正提取任何新的声学证据。

运行本仓 10 秒可听微玩具 [`toy09_grpo_chanting.py`](../codes/toys/toy09_grpo_chanting.py)（纯 NumPy 离线零 GPU，基于真实中文女声对比样本，共享 `-18 dBFS` 导出增益 `-0.6 dB`），可以直接用耳朵与精确数字对拍“单指标投机”如何被“多维护栏 + KL 锚定”一键翻转：

```bash
.venv/bin/python codes/toys/toy09_grpo_chanting.py --verify
.venv/bin/python codes/toys/toy09_grpo_chanting.py --break wer_only
```

| 实跑对照样本（`toy09_grpo_chanting.py` 实测） | 音量动态 `CV` | 基频起伏 `f0_CV` | 韵律分 $R_{\mathrm{pros}}$ | 唯 WER 裁判优势 $\hat{A}_{\mathrm{WER}}$ | 韵律 + KL 护栏优势 $\hat{A}_{\mathrm{grd}}$ |
|---|---:|---:|---:|---:|---:|
| **机械念经腔**（[`ch10_wer_reward_hacking_robotic.wav`](../codes/chapters/ch10/audio/ch10_wer_reward_hacking_robotic.wav)） | `0.54` | **`0.004`**（平调锁死） | `0.42` | **`+1.51`**（误推为组内第一） | **`-1.47`**（精准翻负压制） |
| **自然女声对照**（[`ch10_prosody_kl_guarded_natural.wav`](../codes/chapters/ch10/audio/ch10_prosody_kl_guarded_natural.wav)） | `0.68` | **`0.228`**（抑扬自然） | **`0.99`** | 低于念经腔 | **`+0.96`**（唯一强正推力） |

*证据等级声明*：`[实测 · codes/toys/toy09_grpo_chanting.py --break wer_only 确定性输出]`。从中可以提炼出阻断 Thinker “无限念经”的通用三道防线：① **优化器侧**用 Dr. GRPO / DAPO 消除长错答惩罚稀释，并叠加超长软衰减罚项；② **奖励侧**引入重复 N-gram 惩罚与信息密度约束，绝不按字数线性发奖；③ **监控侧**同步绑定温和 KL 锚定与下节的六维熔断面板。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?embed=1" data-sim-title="Lab 5 交互微模拟器：GRPO/GSPO、DiffRO 与 WER 韵律对齐实验室">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 5 GRPO/GSPO、DiffRO 与 WER 韵律对齐实验室
      <span class="sim-embed-sub">联动 §27.3–§27.5：点击“反例 B”听辨 142 Hz 机器人平调，点击“反例 A”触发 GRPO 零方差坍塌，在 Tab 3 亲测 GSPO 路由平滑</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 5 精确控件操作剧本（核对自源码）**：① 在顶部快捷反例栏点击 **`反例 B：WER Reward Hacking 机器人平调`**（自动切至 `Tab 1`），依次点击 **`当前策略语音`** 与 **`自然表现力参考音 (Natural Prosody)`** 亲耳对比平调退化，再拖动 **`韵律保真护栏权重 w_pro`** 观察模拟自然度与 WER 的剪刀叉；② 点击 **`反例 A：全相同奖励组 GRPO 零方差坍塌`**（自动切至 `Tab 2`），验证标准差归零时组内优势全塌；③ 切到 **`Tab 3 · GSPO vs GRPO 路由稳定性`**，切换 **`Token 级 GRPO (ε=0.2)`** 与 **`序列级 GSPO (ε=4e-4)`** 并拖动 **`模拟路由跳变概率 p_flip`**，直观验证整句几何平均如何将比率标准差压缩逾 `30×`。

优化器、离策漂移与奖励护栏都已就位；但真把一套 `7B` 至 `30B` 的全模态音频模型拉到单卡 `1×A800（80 GiB）` 或多机集群上开跑时，工程师撞上的第一堵实体高墙往往不是公式，而是显存爆仓与 `70%+` 的采样等待气泡。

---

<a name="sec-27-6"></a>

## 27.6 异步 Rollout 引擎、单卡 A800 显存实算账与六维熔断面板

<a name="sec-27-6-1"></a>

### 27.6.1 音频异步 Rollout：消除长尾气泡与共享 Audio Prefill KV

把在线强化学习搬上 GPU 集群后，性能剖析（Profiling）通常会亮出一个惊人的数字：**超过 `70%` 的墙钟时间都耗在了“听音频 + 吐长思维链”的 Rollout 采样等待上**。在音频 Thinker 场景中，慢的根源有两层：一是同一条音频问题采样 $G = 8$ 条回答时，如果朴素地把同一段 `30 s` 音频重复送进音频编码器（如 AuT / Whisper）和 Prefill 阶段 `8` 遍，就会白白浪费 `87.5%` 的编码器与前缀计算；二是组内 `8` 条思维链长度极度不均（有的 `180` 词就收尾，有的拖到 `2,048` 词），在同步批采样下其余 `7` 条早已算完的通道只能干等最慢那条拖尾结束，造成严重的 GPU 空泡。

工业级音频 RL 引擎（如 `verl-omni`、`ms-swift` + `vLLM/SGLang`）通过三项系统优化把采样吞吐拉高 `3×–5×`：

1. **同音频前缀共享 Audio Prefill KV（省 `87.5%` 编码算力）**：启用基于音频内容哈希的 Prefix Caching，对同一输入音频仅执行 `1` 次音频编码与 Prefill，生成 `1` 份只读前缀 KV 块，随后将 $G = 8$ 条解码分支挂载到同一份物理 KV 页上并行展开；
2. **同步 Colocate（单卡/小规模）vs 异步解耦（多机大规模）**：单卡或单机 `8` 卡首选 Colocate 共置模式——Rollout 引擎采样结束后调用 `sleep_level=1` 卸载 KV 缓存，把显存腾给训练引擎做反向更新，再热同步权重；多机大规模训练则把 Rollout 节点与训练节点物理分离，训练每完成一步经 NCCL 广播增量权重（LoRA 仅数十 `MiB`，毫秒级完成），执行严格 **One-Step Off-Policy** 流水重叠；
3. **仅训 Thinker 时物理隔离 Talker（`ENABLE_AUDIO_OUTPUT=0`）**：训练 Thinker 理解与推理能力时，显式关闭 Talker 音频生成头——这不仅直接省下 `~10 GiB` 发声子网显存，更彻底杜绝了多卡 DeepSpeed ZeRO-3 遇到条件跳过 Talker 分支时触发跨卡 NCCL AllGather 互锁的经典死锁故障（详见图 25-9 与《卷八》源码手册 `HB-03` 剖析）。

![图 25-9：多卡在线音频 RL 异步 Rollout 架构与 ZeRO-2 / ZeRO-3 音频头拓扑防死锁示意图](../figures/svg/svg_arch_hb03_msswift_verlomni_zero_topology.svg)

*图 25-9 完整呈现了 `ms-swift` 与 `verl-omni` 的采样—裁判—更新闭环，以及多卡开启 ZeRO-3 时若不同步屏蔽条件 Talker 分支如何触发跨卡集合通信死锁的物理链路。*

<a name="sec-27-6-2"></a>

### 27.6.2 单卡 `1×A800（80 GiB, sm_80）` 在线 RL 精确显存四笔账与 `r03` 对拍

很多团队误以为 `7B–8B` 全模态模型的在线强化学习（叠加反事实遮音 MGRD）至少需要 `4` 张或 `8` 张 `80 GiB` 显卡才能起步。实际上，只要把 **LoRA 共享基座免双份 Reference 权重**、**Chunked Log-Softmax 分块算对数概率** 与 **`ENABLE_AUDIO_OUTPUT=0`** 这省显存三件套配齐，单张 `1×A800（80 GiB 显存, sm_80, BF16 / CUDA 12.4）` 就能留出超过 `35 GiB` 的充裕余量稳稳开跑！

我们以一套标准单卡在线 RL 配置为例进行拆账：采用 `Qwen2.5-Omni-7B Thinker`（含音频编码器约 `8.2B` 参数）、组大小 `G = 4`、序列长 `L = 2,048`、全 7 线性层 LoRA `r = 32`（约 `80.74M` 可训参数），并开启激活重计算与 `ENABLE_AUDIO_OUTPUT=0`。其峰值显存可清晰拆为四笔核心账（另计反事实前向与分配器余量）：

$$
M_{\mathrm{RL}}^{\mathrm{1\times A800}}
= M_{\mathrm{base+lora}} + \mathrm{VRAM}_{\mathrm{KV}} + M_{\mathrm{act}}^{\mathrm{ckpt}} + M_{\mathrm{logits}} + M_{\mathrm{cf}} + M_{\mathrm{alloc}},
\qquad
M_{\mathrm{logits}}^{(1)} = \frac{G \cdot L \cdot V \cdot 4}{2^{30}}\ (\mathrm{GiB})
\tag{27-18}
$$

式中 $M_{\mathrm{base+lora}}$ 为冻结基座与 LoRA 优化器状态之和，$\mathrm{VRAM}_{\mathrm{KV}}$ 为 Rollout 阶段 $G$ 条轨迹的 KV 缓存，$M_{\mathrm{act}}^{\mathrm{ckpt}}$ 为开启梯度检查点后的重算激活，$M_{\mathrm{logits}}^{(1)}$ 为单份 FP32 词表 Logits 张量（词表大小 $V = 152{,}064$），$M_{\mathrm{cf}}$ 为无梯度反事实遮音前向显存，$M_{\mathrm{alloc}}$ 为 CUDA 上下文与分配器碎片余量。逐笔手算核对如下：

| 显存科目（单卡 `1×A800 · 80 GiB · sm_80 BF16`） | 精确算式与省显存核心手段（二进制 `GiB`） | 实占显存（`GiB`） |
|---|---|---:|
| **1. Actor + Ref 权重与 LoRA 优化器** | 冻结 BF16 基座 `8.2B × 2 B / 2³⁰ = 15.3 GiB` + LoRA `80.74M × 16 B / 2³⁰ = 1.2 GiB`；**关闭 LoRA 适配器即直接充当 Ref，省掉一整份 `15.3 GiB` 副本** | **`16.50 GiB`** |
| **2. Rollout 批 KV 缓存（`G = 4, L = 2048`）** | `28` 层 × `4` KV 头 × `128` 维 × `2 (K/V)` × `2 B = 56 KiB/tok`；`4 × 2048 × 56 KiB / 2²⁰` | **`0.44 GiB`** |
| **3. 策略梯度重算激活（含梯度检查点）** | 按 Megatron 边界公式 `(25-19)` 理论值 `2.46 GiB`；计入 SwiGLU 宽门控（$d_{\mathrm{ff}} = 5.29 d$）实测峰值约 `4.4 GiB` | **`2.46–4.40 GiB`** |
| **4. Actor / Ref / Grad FP32 Logits 峰值** | 单份 `4 × 2048 × 152064 × 4 B / 2³⁰ = 4.64 GiB`，未分块前反向瞬态占 `2–3` 份（开启 **Chunked Log-Softmax** 可进一步压至 **`< 2.5 GiB`**） | **`9.30–13.90 GiB`** |
| **5. MGRD 反事实遮音前向 + 分配器余量** | 复用同一基座执行 `torch.no_grad()` 遮音盲测约 `2.0 GiB` + PyTorch 分配器与通信余量 `4.0–6.0 GiB` | **`6.00–8.00 GiB`** |
| **单卡合计峰值显存** | **实测区间 `34.7–43.2 GiB`（生产保守上线预算 `46.5 GiB` / `80.0 GiB`，稳居安全区）** | **`34.7–43.2 GiB`** |

现在直接实跑配套单卡配方 [`r03_qwen_omni_grpo_mgrd_a800.py`](../codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py) 对拍硬件策略、显存规划与三重 RL 门控：

```bash
.venv/bin/python codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py --mode dry-run
```

实跑回执核验结果如下（`[实测 · codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py --mode dry-run CPU 空跑]`）：

- **硬件与策略路由**：锁定 `1x NVIDIA A800-SXM4-80GB (Ampere, sm_80)`、`dtype = bf16`、`cuda_tag = cu124`（强启原生 FP8 或 `cu130` 会触发 fail-closed 拦截退出）；单卡规划策略为 `single_a800_lora_ref_adapter_toggle`，保守预估显存 **`46.5 GiB`**（`fits_a800_80gb = true`，紧贴上表 `34.7–43.2 GiB` 实测峰值并预留 `~3.3 GiB` 安全裕度）；
- **DAPO 动态过滤**：`3` 组输入中全对组（组 `0`）与全错组（组 `1`）因零方差被精准丢弃，仅混合可验证组（组 `2`）进入更新；
- **MGRD 反事实门控（$\theta_g = 0.65$）**：轨迹 `0` 在完整音频与遮蔽音频上分别得 `1.00` 与 `0.95`（声学接地分仅 `0.05 < 0.65`），被即时判定为文本捷径拦截（`shortcut_blocked = true`）；而真声学轨迹 `2, 4, 5` 接地分高达 `0.90` 顺利放行；
- **GSPO 序列目标（`[3e-4, 4e-4]`）**：实测 `seq_ratio_min = 0.999950`、`seq_ratio_max = 1.001201`，超界离群轨迹被精准截断（`num_clipped_trajectories = 1`），`kl_k3 = 1.3e-7`、`gspo_loss = 0.000114` 全程有限平稳。

当团队从单卡 LoRA 扩展到多机多卡全参在线 RLVR（例如 `1×8` 或 `2×8 A800`）时，每参数 BF16 静态占用遵循“权 `2 B` + 梯 `2 B` + FP32 主权与 Adam 一二阶矩 `12 B` = `16 B`”法则（Megatron-LM 重算激活口径 `arXiv:2205.05198`），跨数据并行 $P_{\mathrm{DP}}$ 与专家并行 $P_{\mathrm{EP}}$ 切分后的单卡显存按式 `(25-19)` 核算：

$$
M_{\mathrm{static}}(z) = \frac{1}{2^{30}}
\begin{cases}
16 N_{\mathrm{loc}}, & z = 0 \\
\left(4 + \frac{12}{P_{\mathrm{DP}}}\right) N_{\mathrm{loc}}, & z = 1 \\
\left(2 + \frac{14}{P_{\mathrm{DP}}}\right) N_{\mathrm{loc}}, & z = 2 \\
\frac{16}{P_{\mathrm{DP}}} N_{\mathrm{loc}}, & z = 3
\end{cases}
\ (\mathrm{GiB}),
\qquad
M_{\mathrm{act}}^{\mathrm{ckpt}} \approx \frac{B\, S\, d_{\mathrm{model}}\,(2 L_{\mathrm{lyr}} + 34)}{2^{30}}\ (\mathrm{GiB})
\tag{27-19}
$$

式中 $z \in \{0, 1, 2, 3\}$ 为 ZeRO 切分等级，$N_{\mathrm{loc}} = N(1 - f_{\mathrm{exp}} + f_{\mathrm{exp}}/P_{\mathrm{EP}})$ 为单卡局部参数量（$f_{\mathrm{exp}}$ 为 MoE 专家参数占比），$B, S, d_{\mathrm{model}}, L_{\mathrm{lyr}}$ 分别为微批样本数、序列长度、隐藏维度与层数。**多卡选型口诀**：优化器独吃 `75%` 静态显存，只训 Thinker 且已设 `ENABLE_AUDIO_OUTPUT=0` 时可放心启用 **FSDP / ZeRO-3**；一旦需要联合微调含条件分支的 Talker 音频头，应优先采用 **ZeRO-2**（每卡留存完整权重，彻底绕开条件 AllGather 死锁）。

<a name="sec-27-6-3"></a>

### 27.6.3 在线 RL 六维自动熔断面板与失效边界总账

在线强化学习往往在凌晨无人值守时悄然跑偏：奖励曲线看起来还在稳步上升，底层策略却早已退化。生产级音频 RL 训练循环应当接入以下**六维金丝雀自动熔断面板**，任意一项连续 `20` 步触发红线即自动降学习率或回滚至上一个健康检查点：

| 金丝雀监控维度 | 健康区间参考 | 典型故障信号 | 第一嫌疑病因与处置动作 |
|---|---|---|---|
| **1. 策略熵 $H(\pi_\theta)$** | 缓慢平滑下降 | `50` 步内断崖跌破初始值 `30%` | 对称裁剪扼杀探索词 → 切换 DAPO Clip-Higher（`0.28`）或 CISPO |
| **2. 正/错答长度比** | 错答不长于正答 `1.3×` | 错答长度冲破正答 `2×` 以上 | GRPO `1/L` 稀释错答惩罚 → 切 Dr. GRPO 并加超长软罚 |
| **3. 裁剪比例 Clip Frac** | 稳居 `2%–15%` | 持续超过 `20%` 或单步暴冲 | 学习率过大、GSPO 窗误填 `0.20` 或异步漂移 → 收紧步长与 `1`-step 同步 |
| **4. 静音反事实盲测分** | 接近随机猜测基准 | 原声分涨的同时静音分同步抬头 | 模型走纯文本常识捷径（听觉失明）→ 启用第 26 章 MGRD 双门控 |
| **5. KL 散度 $D_{\mathrm{KL}}$** | 温和抬升 `< 0.15` | 指数级暴冲或突然变为负值 | 忘记对优势里的 `k3` 加 `.detach()` 符号反转 → 立刻核查写法 B1/B2 |
| **6. 重复 N-gram 率** | `< 3%` | 思维链或语音流反复念经循环 | 唯单指标投机 → 叠加重复度惩罚、多维复合裁判与温和 KL |

**本章六条可证伪失效边界总账**：① 仅看 `k3` 标量期望无偏而忽略自动微分路径，在 $\pi_\theta = [0.9, 0.1]$ 处会产生 `2.02×` 的前后向梯度偏差，未加 `.detach()` 扣入优势更会反转符号；② $p = 0.95, G = 8$ 时标准 GRPO 有 `66.3%` 组零方差空转，且错答拉长 `4×` 令单词罚轻 `4×`，须切 DAPO / Dr. GRPO；③ 多任务混训奖励量纲悬殊时，Dr. GRPO 去掉 $1/\sigma_R$ 会令大量纲任务压倒小量纲任务，须先统一外层量纲；④ GSPO 裁剪窗若在 `L = 100` 句上误用 `0.20` 而非 `4e-4`，整句允许偏移膨胀至 $8.3 \times 10^7$ 失去信任域保护；⑤ 推理引擎量化与多步异步滞后若未记录 `rollout_logprob` 校验 $w_{\mathrm{stale}}$（离策漂移比率），会在长思维链上放大离策偏差；⑥ 在 `sm_80` A800 上强启原生 FP8 或在多卡联训 Talker 时盲开 ZeRO-3，分别会触发算力降级或跨卡 AllGather 死锁。

<a id="omni-mini-8b"></a>

> **动手实跑与独立习题册衔接（`E25-01` ～ `E25-06`）**
>
> 在仓库根目录运行以下三条离线零 GPU 命令，可一次性复现本章全部核心数值与听觉反例：
>
> ```bash
> # 1. 实跑 G35：验证 KL k3 自动微分方向反转、SAPO 三解析点与六大优化器越界梯度对拍
> .venv/bin/python codes/kernels/g35_six_rlvr_kl_k3.py
>
> # 2. 实跑 Toy 09：亲耳听辨唯 WER 念经投机与韵律+KL 护栏翻转优势（共享 -18 dBFS 增益）
> .venv/bin/python codes/toys/toy09_grpo_chanting.py --verify && .venv/bin/python codes/toys/toy09_grpo_chanting.py --break wer_only
>
> # 3. 实跑 R03 空跑自检：核验 1x A800 sm_80 BF16 显存规划、DAPO 动态过滤、MGRD 拦截与 GSPO 4e-4 裁剪
> .venv/bin/python codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py --mode dry-run
> ```
>
> 本章完整习题解析、推导证明与非循环单元测试断言独立收编于《卷七》独立习题册 `ex25`。

<div id="q-e25-01"></div>

1. **`E25-01`（策略梯度基线与零方差空转核算）**：对通过率 $p \in \{0.50, 0.80, 0.95\}$ 与组大小 $G \in \{4, 8, 16\}$，用式 `(25-10)` 核算零方差空转概率 $P_{\mathrm{collapse}}$，并说明为何减去与动作无关的基线 $b(x)$ 严格不改变期望梯度。

<div id="q-e25-02"></div>

2. **`E25-02`（`G35` KL $k_3$ 自动微分方向反转与 `.detach()` 陷阱）**：取二元策略 $\pi_\theta = [0.9, 0.1]$ 与参考分布 $\pi_{\mathrm{ref}} = [0.5, 0.5]$，分别手算直接对 `k3` 自动微分的梯度与真实反向 KL 梯度并核对二者倍率；再结合代码说明将未 `.detach()` 的 `k3` 直接扣入优势为何会造成梯度符号反转。

<div id="q-e25-03"></div>

3. **`E25-03`（GRPO、DAPO 与 Dr. GRPO 长度偏差手算）**：给定 `4` 份考卷长度 `L = [2, 2, 2, 8]`、回报 `R = [1, 1, 0, 0]` 与 $C_{\max} = 8$，分别算出三种算法下短错答与长错答的单个错词梯度及整句总惩罚，并与 [`g35_six_rlvr_kl_k3.py`](../codes/kernels/g35_six_rlvr_kl_k3.py) 输出对拍。

<div id="q-e25-04"></div>

4. **`E25-04`（GSPO 几何平均抵消与 `4e-4` 窄窗标度律）**：用 15 秒心算证明相邻两步对数偏移 `+1.5` 与 `-1.5` 在几何平均与算术平均下的差异；再在 `L = 250` 词的长音频思维链下，比较 $\varepsilon_{\mathrm{GSPO}} = 4 \times 10^{-4}$ 与误用 `0.20` 的整句累计比率上限。

<div id="q-e25-05"></div>

5. **`E25-05`（CISPO 与 SAPO 连续门控对拍）**：当反思词比率冲至 $\rho = 1 + \ln 7$、正优势 $\hat{A} = +1$、$\tau_{\mathrm{sapo}}^+ = 1.0$ 时，手算 GRPO、DAPO、CISPO 与 SAPO 各自回传的梯度系数，说明 SAPO 为何设置 $\tau_{\mathrm{sapo}}^- > \tau_{\mathrm{sapo}}^+$。

<div id="q-e25-06"></div>

6. **`E25-06`（单卡 `1×A800` 在线 RL 显存核算与三分布漂移）**：使用式 `(25-18)` 重新核算当组大小从 `G = 4` 翻倍至 `G = 8`（保持 `L = 2048`）时，未开启与开启 Chunked Log-Softmax 两种配置下的单卡峰值显存是否仍在 `80 GiB` 安全区内，并设计针对三分布离策漂移比率 $w_{\mathrm{stale}}$ 的告警阈值。

> **跨章接力棒 → 第 26 章（音频在线强化学习下篇）**：至此，我们已经在单卡与多卡上搭好了一台无价值网络、防方向反转、抗路由尖峰且显存可控的在线 RLVR 引擎。但引擎本身并不知道“怎样才算真正听懂了声音”——只要奖励函数留下一丝缝隙，模型立刻就能闭眼靠文字猜题或滥调外部工具。下一章（[第 26 章](28_audio-online-rl-grounding-mgrd-selfsup.md)）将把这套引擎正式装进 Thinker 四大战场，用 42 篇文献脉络、反事实遮音双门控（MGRD）与真实音频听诊解决奖励工程与防作弊难题。

---

## 延伸阅读与核心文献

1. **无价值网络 RLVR 六大优化器**：Shao, Z. et al. (2024), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)* (`arXiv:2402.03300`); Yu, Q. et al. (2025), *DAPO: An Open-Source LLM Reinforcement Learning System at Scale* (`arXiv:2503.14476`); Liu, Z. et al. (2025), *Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)* (`arXiv:2503.20783`); MiniMax (2025), *MiniMax-M1 / CISPO* (`arXiv:2506.13585`); Zheng, C. et al. (2025), *Group Sequence Policy Optimization (GSPO)* (`arXiv:2507.18071`); Gao, C. et al. (2025), *Soft Adaptive Policy Optimization (SAPO)* (`arXiv:2511.20347`).
2. **多模态底座、显存基线与音频奖励投机实证**：Korthikanti, V. et al. (2022), *Reducing Activation Recomputation in Large Transformer Models* (`arXiv:2205.05198`); Qwen Team (2025), *Qwen2.5-Omni Technical Report* (`arXiv:2503.20215`) & *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); *WaveRL: Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models* (`arXiv:2612.18324`).
3. **跨章衔接预读（音频 RLVR 与全双工对齐）**：Rouditchenko, A. et al. (2025), *Omni-R1* (`arXiv:2505.09439`); Tian, F. et al. (2025), *Step-Audio-R1 & MGRD* (`arXiv:2511.15848`); Li, Y. et al. (2026), *DuplexPO* (`arXiv:2607.07148`).
