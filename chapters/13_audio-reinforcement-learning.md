# 第 13 章 · 在线音频强化学习、流匹配策略优化与全双工对齐

🌐 **简体中文** ｜ [English](../chapters_en/13_audio-reinforcement-learning.md)

> **前置门槛与双轨阅读指引**：本章属于 **关卡 2b + 3（Gate 2b+3）**，承接 [第 12 章（多模态指令微调、反遗忘防线与离线偏好优化）](12_multimodal-sft-and-preference.md)，并联动 [第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2) 流匹配、[第 7 章 §7.4](07_audio-understanding-reasoning.md#sec-7-4) 声学思维链与 [第 9 章](09_full-duplex-dialogue.md) 五态全双工状态机。**零强化学习背景的读者无需折返补课**：**§13.1** 就地从零建立极简序列决策 MDP、裁剪重要性采样与组内相对优势（仅用条件概率与加权平均）；首遍主干读者精读 **§13.1～§13.2** 即可掌握 GRPO/GSPO、Flow-GRPO 与 DiffRO 核心机理，标有 `[★★ 进阶选读]` 的 **§13.3** 留待二遍深入。推荐同步打开 **[浏览器互动实验室 Lab 5（GRPO/GSPO、DiffRO 与 DuplexPO 对齐实验室）](../assets/readme/lab/lab05_grpo_diffro_alignment.html)**，试听 **4 段确定性对照音频**（[`MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)），并运行 **8 道纯 NumPy 零 GPU 练习（`E13-01`～`E13-08`）**（统一归口 [`chapter10_experiments.py`](../codes/chapters/ch10/chapter10_experiments.py)）。

| 阅读轨道 | 建议覆盖范围 | 配套互动、试听与跳过指引 |
|---|---|---|
| **🌱 首遍主干轨（Track A 概览 / Track B 核心）** | §13.1 极简 MDP、裁剪 IS 与组优势 → §13.2 在线 GRPO/GSPO、流匹配 Flow-GRPO 与可微 DiffRO → §13.4（`E13-01`～`E13-04`） | 联动 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 与 4 段 `ch10` 对照音频；Track A 读者花 30 分钟读通 `§13.1–§13.2.1` 即可 |
| **🔬 二遍进阶轨（Track B 进阶 / Track D，`§13.3 [★★]`）** | 全章含 §13.3（关键窗口 DuplexPO、声学锚定 MGRD、2026 Post-RLVR 音频 RLHF 与 MoE ZeRO-2/3 显存总账）+ `E13-05`～`E13-08` | 联动 [附录 C §23.1](23_appendix-advanced-math.md#sec-23-1) 方差证明、[HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 多卡 RL 配方与 [HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) |

在 [第 12 章 §12.3](12_multimodal-sft-and-preference.md#sec-12-3) 的统一主方程（式 `12-9`）与图 123 家族树中，离线偏好对齐（DPO/SimPO/KTO）固定在静态偏好日志上更新，既无法让模型主动采样探索未见过的高分推理轨迹，也无法直接把不可微的词错率（WER）、说话人相似度或全双工插话退让延迟变成探索动力。

本章沿着“先补齐三页纸在线 RL 底座，再打通离散/连续在线优化，最后落地全双工关键窗手术与多卡分布式稳态”展开：§13.1 用最小手算例推演语音轨迹 MDP、重要性采样裁剪与无价值网络组相对优势；§13.2 深入剖析在线可验证强化学习（GRPO、稀疏 MoE 序列级 GSPO 及四大升级 `DAPO`、`Dr. GRPO`、`SAPO`、`CISPO`）、连续流匹配 SDE 转换（Flow-GRPO）与可微 token 直通优化（DiffRO）；§13.3 `[★★]` 拆解承接第 9 章五态机的关键窗口全双工对齐（DuplexPO）、声学锚定过滤（MGRD）、2026 三元混合音频 RLHF 与多卡 MoE 训练工程；§13.4 汇总在线 RL 失效边界、选型矩阵与 8 道零 GPU 练习。

### 本章核心看点速查（看点 → 公式 / 配图 / 代码实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 极简序列决策 MDP、离策略重要性采样裁剪与组内相对优势（[§13.1](#sec-13-1)） | 式 (13-1) ～ 式 (13-3) | — | [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html)、[`E13-01`](#e13-01) |
| 在线可验证强化学习：GRPO、零方差坍塌、MoE 序列级 GSPO、Flow-GRPO 与 DiffRO（[§13.2](#sec-13-2)） | 式 (13-4) ～ 式 (13-11) | 图 56、图 151、图 57、图 158 | [`E13-01`](#e13-01) ～ [`E13-04`](#e13-04) |
| 关键窗口全双工强化学习 DuplexPO、声学锚定 MGRD、音频 RLHF 与多卡稳态（[§13.3](#sec-13-3)） | 式 (13-12) ～ 式 (13-15) | 图 58、图 124 | [`E13-05`](#e13-05) ～ [`E13-08`](#e13-08) |

---

<a name="sec-13-1"></a>

## 13.1 极简序列决策（MDP）与离策略重要性采样桥接

[第 12 章](12_multimodal-sft-and-preference.md) 已经打通了多模态监督微调与离线偏好优化（DPO/SimPO/KTO）。但当真实语音业务要求模型在自主在线生成中**压低难例词错率（WER）、消除声学思维链幻觉、在全双工打断窗口内百毫秒收声**时，仅靠教师强制交叉熵（[第 0 章 §0.1.4](00_math-foundations.md#sec-0-1-4)）或静态离线偏好对就不够用了：交叉熵只惩罚“这一步猜错 token”，训练时喂入的永远是标准答案前缀，推理时一旦某个早期声学 token 猜偏，错误就会逐帧滚雪球放大（即**暴露偏差**），而且 WER、音色余弦相似度与格式合规判定往往**不可微**，根本无法对它们直接求导。

为了把整句自回归生成接进强化学习优化框架，我们需要先用最少的数学语言建立三座桥梁：序列决策模型（MDP）与策略梯度、离策略重要性采样与裁剪、以及无需价值网络的组内相对优势（GRPO）。

<a name="sec-13-1-1"></a>

### 13.1.1 把自回归音频生成写成极简回合制 MDP（公式 `13-1`）

把“给提示词 $x$，模型自回归吐出长度为 $T$ 的回复 token 序列 $y = a_{1:T}$”看作一个有限步回合的马尔可夫决策过程（MDP）：

- **状态 $s_t = (x, a_{1:t-1})$**：原始提示与截至第 $t-1$ 步已经生成的所有文本或音频 token 前缀。
- **动作 $a_t \in \mathcal{V}$**：模型在第 $t$ 步从词表 $\mathcal{V}$ 中采样出的下一个离散 token。
- **确定性转移**：选定动作 $a_t$ 后，状态确定性地拼接为 $s_{t+1} = (s_t, a_t)$，环境不引入额外随机转移。
- **策略 $\pi_\theta(a_t \mid s_t)$**：就是 Transformer 最后一层的 Softmax 概率输出头。
- **回合回报 $R(x, a_{1:T})$**：整句生成结束后才一次性发放的可验证奖励，例如 $1 - \mathrm{WER}$、音色相似度得分或规则校验的 $0/1$ 奖励。

整条生成轨迹的概率分解、策略梯度目标以及对数导数（REINFORCE）恒等式写作：

$$
\pi_\theta(a_{1:T}\mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t),
\qquad
\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\right]
= \mathbb{E}_{y\sim\pi_\theta}\!\left[R(x,y)\sum_{t=1}^{T}\nabla_\theta \ln \pi_\theta(a_t \mid s_t)\right].
\tag{13-1}
$$

为什么“从概率分布里随机采样 token”明明不可微，右边却能写出清晰的梯度？只需三行初等微积分就能推导出来（对有限词表 $\mathcal{V}$ 求和）：

1. 展开期望并把梯度算子移进求和号：$\nabla_\theta \sum_y \pi_\theta(y\mid x) R(x,y) = \sum_y R(x,y)\nabla_\theta \pi_\theta(y\mid x)$（注意 $R(x,y)$ 本身是黑盒打分器，不依赖 $\theta$）。
2. 利用对数求导恒等式 $\nabla_\theta \ln f(\theta) = \frac{\nabla_\theta f(\theta)}{f(\theta)}$，改写为 $\nabla_\theta \pi_\theta(y\mid x) = \pi_\theta(y\mid x)\nabla_\theta \ln \pi_\theta(y\mid x)$。
3. 把 $\pi_\theta(y\mid x)$ 重新收回到期望符号 $\mathbb{E}_{y\sim\pi_\theta}[\cdot]$ 里，并利用 $\ln \prod_{t=1}^T \pi_\theta(a_t\mid s_t) = \sum_{t=1}^T \ln \pi_\theta(a_t\mid s_t)$，就得到公式 `(13-1)` 右侧。

**退化边界自检（常数奖励与基线降方差）**：如果对所有可能输出 $y$，奖励恒等于同一个常数 $c$（即 $R(x,y) \equiv c$），那么期望梯度应当为 $0$。代入验证：$\sum_y c\,\nabla_\theta \pi_\theta(y\mid x) = c\,\nabla_\theta \sum_y \pi_\theta(y\mid x) = c\,\nabla_\theta 1 = 0$。这意味着**从 $R(x,y)$ 中减去任意不依赖当前动作 $y$ 的基线 $b(x)$，期望梯度保持严格无偏**。举个直观数字感受方差下降有多剧烈：若两条回复的原始奖励分别为 $100$ 和 $101$，平方量级均值高达 $(100^2 + 101^2)/2 = 10{,}100.5$，梯度被巨大的共性常数淹没；减去均值基线 $b = 100.5$ 后变成 $-0.5$ 和 $+0.5$，平方量级骤降至 $0.25$，信噪比提升超过 $40{,}402$ 倍。

<a name="sec-13-1-2"></a>

### 13.1.2 离策略重要性采样、比率爆炸与裁剪（公式 `13-2`）

在实际语音训练中，生成 8 条完整的 spoken audio 轨迹往往需要数秒甚至更久。如果每次梯度更新后都必须把旧样本丢掉重新采样（严格同策略 on-policy），GPU 算力绝大部分都会浪费在等待自回归解码上。工程上的标准做法是：**用上一版参数快照 $\pi_{\mathrm{old}}$ 一次性采样一批轨迹，然后在这些旧样本上连续执行多步 $\pi_\theta$ 梯度更新（离策略 off-policy）**。

为了让旧分布 $\pi_{\mathrm{old}}$ 采出来的样本仍能无偏地估计新策略 $\pi_\theta$ 下的期望，必须乘上**重要性采样比率** $\rho$。只要在 $\pi_\theta(y\mid x) > 0$ 的地方都有 $\pi_{\mathrm{old}}(y\mid x) > 0$，就可以在求和里恒等地乘上并除以 $\pi_{\mathrm{old}}$：

$$
\mathbb{E}_{y\sim\pi_\theta}[f(y)]
= \mathbb{E}_{y\sim\pi_{\mathrm{old}}}\!\left[\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{old}}(y\mid x)}\,f(y)\right],
\qquad
\rho_t(\theta) = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)},
\qquad
L^{\mathrm{clip}}_t(\theta) = \min\!\Bigl(\rho_t\hat{A},\;\operatorname{clip}(\rho_t,\,1-\varepsilon_{\mathrm{clip}},\,1+\varepsilon_{\mathrm{clip}})\hat{A}\Bigr).
\tag{13-2}
$$

当 $\pi_\theta = \pi_{\mathrm{old}}$（同策略退化情形）时，每个 token 比率精确退化为 $\rho_t = 1$，代理目标退化回标准策略梯度。但一旦新旧策略偏离，原始比率就会失控。下面用一个**三动作极简手算**来亲眼看看比率爆炸与裁剪是如何工作的：

- 假设某一步词表只有 3 个候选 token，旧策略概率为 $\pi_{\mathrm{old}} = [0.70,\, 0.28,\, 0.02]^\top$，并碰巧采样到了小概率动作 $a = 3$（$\pi_{\mathrm{old}}(3) = 0.02$）。
- 经过两步梯度更新后，新策略概率偏移为 $\pi_\theta = [0.50,\, 0.20,\, 0.30]^\top$。此时原始重要性比率飙升为 $\rho = 0.30 / 0.02 = \mathbf{15.0}$。
- 若直接乘上正优势 $\hat{A} = +1$，这一条冷门样本会被强行放大 $15$ 倍，极易把模型推崩溃。采用对称裁剪超参 $\varepsilon_{\mathrm{clip}} = 0.20$ 后，$\operatorname{clip}(15.0, 0.80, 1.20) = \mathbf{1.20}$，再取 $\min(15.0, 1.20) = 1.20$，单步激励被稳稳封顶在 $1.20$ 倍。

| 优势符号 | 比率落区（设 $\varepsilon_{\mathrm{clip}}=0.20$） | $\min(\rho_t\hat{A}, \operatorname{clip}(\rho_t)\hat{A})$ 取值 | 梯度是否截断与工程含义 |
| :--- | :--- | :--- | :--- |
| $\hat{A} > 0$（好动作） | $\rho_t > 1.20$ | $1.20\,\hat{A}$（常数） | **截断为 0**：禁止过度猛拉高奖励概率 |
| $\hat{A} > 0$（好动作） | $\rho_t < 0.80$ | $\rho_t\,\hat{A}$（未截断） | **保留梯度**：允许把偏低的好动作拉回来 |
| $\hat{A} < 0$（差动作） | $\rho_t < 0.80$ | $0.80\,\hat{A}$（常数） | **截断为 0**：防止把动作概率彻底压成 $0$ |
| $\hat{A} < 0$（差动作） | $\rho_t > 1.20$ | $\rho_t\,\hat{A}$（未截断） | **保留梯度**：允许把误升高的差动作打压下去 |

**长音频序列的乘积爆炸预警**：如果直接对整条 200 token 的音频轨迹连乘 token 比率 $\prod_{t=1}^{200} \rho_t$，哪怕每个 token 只轻微偏离 $5\%$（$\rho_t = 1.05$），整句比率也会膨胀到 $1.05^{200} \approx \mathbf{17{,}292.58}$；若每步是 $0.95$，则会萎缩到 $0.95^{200} \approx \mathbf{0.000035}$。这就是为什么下文 §13.2 的 GSPO 会改用**序列几何平均比率** $s_j(\theta) = \bigl(\pi_\theta(y_j\mid x)/\pi_{\mathrm{old}}(y_j\mid x)\bigr)^{1/\lvert y_j\rvert}$，把方差压回可控的 token 级尺度。同时，为了防止模型为了刷高可验证奖励而把语音说成怪异乱码（奖励作弊，reward hacking），实际目标里通常还会加上一项温和的参考模型 KL 惩罚 $\beta D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$ 作为语义与音质锚点。

<a name="sec-13-1-3"></a>

### 13.1.3 无需 Critic 的组内相对优势与总体标准差 `ddof=0`（公式 `13-3`）

传统 PPO 需要额外训练一个与策略模型同样庞大的价值网络（Critic）来充当基线 $b(x)$，在音频大模型里几乎等于让显存需求翻倍。GRPO 的核心简化非常直观：**对同一个提示词 $x$ 一次性采样一组 $G$ 条回复 $\{y_1, \dots, y_G\}$，得到标量奖励 $\{r_1, \dots, r_G\}$，直接用组内均值与总体标准差把每条回复标准化为相对优势**：

$$
\mu_R = \frac{1}{G}\sum_{j=1}^{G} r_j,
\qquad
\sigma_R = \sqrt{\frac{1}{G}\sum_{j=1}^{G}(r_j - \mu_R)^2},
\qquad
\hat{A}_j = \frac{r_j - \mu_R}{\sigma_R + \delta}.
\tag{13-3}
$$

这里极易写错的一个代码细节是标准差自由度：**公式 `(13-3)` 使用的是总体标准差（`ddof=0`，除以 $G$），而不是无偏样本标准差（`ddof=1`，除以 $G - 1$）**。我们在 `G = 4` 条语音轨迹上做一次逐项手算（设数值稳定项 $\delta \to 0$，奖励向量 $\mathbf{r} = [1.0,\, 0.8,\, 0.6,\, 0.0]^\top$）：

$$
\mu_R = \frac{1.0 + 0.8 + 0.6 + 0.0}{4} = 0.60,
\qquad
\sigma_R^2 = \frac{0.4^2 + 0.2^2 + 0.0^2 + (-0.6)^2}{4} = \frac{0.56}{4} = 0.14,
\qquad
\sigma_R = \sqrt{0.14} \approx 0.374166,
$$
$$
\hat{\mathbf{A}} = \frac{[+0.4,\; +0.2,\; 0.0,\; -0.6]^\top}{0.374166}
\approx [+1.0690,\; +0.5345,\; 0.0000,\; -1.6036]^\top.
$$

检查性质：四项优势之和精确等于 $0$（$+1.0690 + 0.5345 + 0.0000 - 1.6036 \approx 0$），最好轨迹获正强化，低于组内均值的轨迹受负向抑制。顺便对照：如果误用了 `ddof=1`（除以 $3$），标准差会变成 $0.432049$，所有优势幅值整体缩水到约 $[+0.9258, +0.4629, 0.0000, -1.3887]^\top$。

把这组抽象数字对应到一次真实的语音助手提问（提示词：“把明天下午三点的会议推迟半小时”），初学者就能立刻看懂组内相对优势在音频里奖励什么：

| 轨迹编号 | 语音生成结果示意 | 可验证标量奖励 $r_j$ | 相对偏差 $r_j - 0.60$ | 标准化优势 $\hat{A}_j$（`ddof=0`） |
| :--- | :--- | :--- | :--- | :--- |
| $y_1$ | 清晰准确：“已将会议改至明天下午三点半。” | $1.0$ | $+0.40$ | $+1.0690$（强正强化） |
| $y_2$ | 语义正确但含轻微停顿口癖：“嗯，已改到明天三点半。” | $0.8$ | $+0.20$ | $+0.5345$（轻正强化） |
| $y_3$ | 信息正确但尾音截断半拍 | $0.6$ | $0.00$ | $0.0000$（中性不推动） |
| $y_4$ | 听错时间：“已将会议改至明天下午两点半。” | $0.0$ | $-0.60$ | $-1.6036$（强负抑制） |

**零方差退化边界与 GRPO / DiffRO 预览**：如果在某次二值可验证奖励采样里，4 条音频轨迹全部回答正确（$[1,1,1,1]$）或全部错误（$[0,0,0,0]$），那么 $\sigma_R = 0$，分子 $r_j - \mu_R$ 也全为 $0$，于是整组优势 $\hat{A}_j \equiv 0$，**该样本组贡献的梯度精确为零**。需要留意本章的两条互补路线：

- **GRPO（离散黑盒奖励路线）**：依赖公式 `(13-1)–(13-3)` 的对数导数与组内优势，可以接任意不可微的 ASR 词错率或规则校验器，但采样开销较高。
- **DiffRO（可微奖励直接反传路线）**：当奖励网络（如可微音色或韵律判别器）对语音连续特征可微时，则绕开采样高方差直接通过 Gumbel-Softmax 等松弛技巧反传梯度。

读者可在浏览器实验 [Lab 5：音频强化学习 GRPO / DiffRO 对齐实验室](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 中亲手把 4 条奖励调成相同数值，实时观察梯度归零的现象（下文 §13.2 将进一步讨论动态过滤与课程采样）。

---

<a name="sec-13-2"></a>

## 13.2 在线可验证强化学习与可微 token 优化：GRPO、GSPO 与 DiffRO

离线 DPO 在固定数据集上容易过拟合分布外样本；而在声学问答、事件时间戳定位、流式同传与多维韵律控制任务上，音频领域天然拥有大量低成本、高精度的**客观程序验证器**与**冻结神经感知评估器**。2025～2026 年，这催生了三条里程碑式的在线与可微音频强化学习主线：**GRPO**、**GSPO** 与 **DiffRO**。

> **互动实验室直通车**：阅读本节时，强烈建议同步在浏览器中打开零安装的 **[Lab 5（GRPO/GSPO、DiffRO 与 DuplexPO 对齐实验室）](../assets/readme/lab/lab05_grpo_diffro_alignment.html)**——你可以亲手拖动组大小 $G$、题目通过率 $p$、稀疏 MoE 路由翻转率与 Gumbel 温度 $T_g$，实时观察零方差坍塌、GSPO 比率压缩与 DiffRO 偏差-方差曲线的联动变化。

<a name="sec-13-2-1"></a>

### 13.2.1 GRPO 组相对优势、零方差坍塌与奖励投机剖析

传统近端策略优化（PPO）需要额外维护一个与策略同等参数量的价值评判网络（Critic），在 7B～32B 全模态模型上徒增 40%～50% 显存与调参负担。**组相对策略优化（GRPO，Shao et al., `arXiv:2402.03300`）** 拧动了主方程的**旋钮 1 与旋钮 2**：对同一音频提示 $x$，用旧策略 $\pi_{\mathrm{old}}$ 在线采样一组 $G$ 条候选回复 $\{y_1, \dots, y_G\}$，直接用组内均值与标准差构造相对优势，彻底省掉 Critic。

在音频可验证奖励强化学习（RLVR）管线中，第 $j$ 条轨迹的标量复合奖励通常由**任务可验证精度**、**结构格式检查**与**反作弊惩罚**组成：

$$
\begin{aligned}
R(x, y_j) &= \lambda_{\mathrm{acc}}\, R_{\mathrm{acc}}(x, y_j) + \lambda_{\mathrm{fmt}}\, R_{\mathrm{fmt}}(y_j) - \lambda_{\mathrm{pen}}\, R_{\mathrm{pen}}(y_j), \\
R_{\mathrm{ASR}} &= \max\!\left(0,\, 1 - \mathrm{WER}(y_j, y^*)\right), \qquad
\mathrm{tIoU}\!\left([t_s, t_e], [t_s^*, t_e^*]\right) = \frac{\max\!\left(0,\, \min(t_e, t_e^*) - \max(t_s, t_s^*)\right)}{\max(t_e, t_e^*) - \min(t_s, t_s^*)}
\end{aligned}
\tag{13-4}
$$

把同一道听音辨声题同时发给班里 $G$ 名水平相近的同学（同策略的 $G$ 次独立采样）。批改完客观得分后，不再需要一位昂贵的“预言老师”去估计这道题本来该得几分，直接拿这 $G$ 个人的平均分作基准、标准差作标尺：高出平均分的答题路径记正优势并强化，低于平均分的记负优势并抑制。

**$G = 4$ 端到端 GRPO 更新手算追踪**（与实验 `E13-01` 同源）。设音频提示 $x$ 是一段 6 秒街头录音，提问 *“警笛声响起前狗叫了几声？”*（标准答案 `2 声`）。策略采样 $G = 4$ 条候选回复，取裁剪容限 $\varepsilon \equiv \varepsilon_{\mathrm{clip}} = 0.2$（安全带 `[0.8, 1.2]`，组均值 $\mu_R$、总体标准差 $\sigma_R$ 与优势 $\hat{A}_j$ 定义同前文式 (13-3)）：

| 候选轨迹 $y_j$ | 采样回复摘要 | 裁判奖励 $r_j$ | 组相对优势 $\hat{A}_j$ | 首 token 偏移 $\Delta\ln\pi$ | 比率 $\rho = e^{\Delta\ln\pi}$ | 裁剪决策与梯度状态 |
|---|---|---:|---:|---:|---:|---|
| 轨迹 1 | `"1.1s、2.3s 两次狗叫 → 2 声"` | `1` | **`+1.0`** | `+0.10` | `1.105` | 在 `[0.8, 1.2]` 内 → **正常正向更新** |
| 轨迹 2 | `"警笛前听见两声吠叫 → 2 声"` | `1` | **`+1.0`** | **`+0.25`** | **`1.284 > 1.20`** | **触发上裁剪 → 该 token 代理项梯度归零** |
| 轨迹 3 | `"背景太吵，猜测 3 声"` | `0` | **`-1.0`** | `-0.10` | `0.905` | 在 `[0.8, 1.2]` 内 → **正常负向压制** |
| 轨迹 4 | `"只有警笛没有狗叫 → 0 声"` | `0` | **`-1.0`** | **`-0.30`** | **`0.741 < 0.80`** | **触发下裁剪 → 该 token 代理项梯度归零** |

手算上面三步齿轮运转：第一，奖励均值 $\mu_R = (1+1+0+0)/4 = 0.5$，标准差 $\sigma_R = 0.5$，于是 $\hat{\mathbf{A}} = (+1, +1, -1, -1)$；第二，在轨迹 2 首 token 上，新策略已把概率拉高 `28.4%`（超 `20%` 上限），$\min(\rho \hat{A}, 1.2\hat{A})$ 选中常数 `1.2` 使导数为零，防止单步步子迈太大把策略拉崩（即 §13.2.4 `SAPO`/`CISPO` 所称的硬裁剪零梯度死区）。

第三，若奖励全 1 或全 0，组内标准差为零。约定全平局时令优势为零，纯代理项梯度随之消失。非零 KL 权重仍可能留下梯度。

**GRPO 目标方程、Schulman $k_3$ KL 与两大音频病灶**：对同一提示 $x$ 采样 $G$ 条回复 $\{y_j\}_{j=1}^{G} \sim \pi_{\mathrm{old}}(\cdot \mid x)$，记 token 重要性采样比率 $\rho_{j,t}(\theta) = \frac{\pi_\theta(y_{j,t} \mid x, y_{j,<t})}{\pi_{\mathrm{old}}(y_{j,t} \mid x, y_{j,<t})}$。

固定同一前缀，令 $p$ 为当前分布、$q$ 为参考分布，两者支撑集相同。记 $\rho_{\mathrm{ref}}=q/p$，由 $\ln\rho_{\mathrm{ref}}\le\rho_{\mathrm{ref}}-1$ 得 $k_3=\rho_{\mathrm{ref}}-\ln\rho_{\mathrm{ref}}-1\ge0$。因 $\mathbb E_p[\rho_{\mathrm{ref}}]=\sum_y q(y)=1$，故 $\mathbb E_p[k_3]=D_{\mathrm{KL}}(p\|q)$。直接按旧策略平均通常不满足这一等式。

令 $\rho_{\mathrm{ref}} = 1 + \delta$，由泰勒展开 $\ln(1+\delta) = \delta - \frac{1}{2}\delta^2 + \frac{1}{3}\delta^3 - \cdots$ 可见 $k_3 = \rho_{\mathrm{ref}} - \ln\rho_{\mathrm{ref}} - 1 = \frac{1}{2}\delta^2 + O(\delta^3)$，线性项 $\delta$ 精确抵消；普通对数比 $-\ln\rho_{\mathrm{ref}} = -\delta + O(\delta^2)$ 则保留一阶涨落。

取二点均匀参考 $q=(0.5, 0.5)$ 并按 $p_1 p_2 (x_1 - x_2)^2$ 算方差：$p_1 = 0.6$ 时，$k_3$ 方差仅 `0.00003`，远低于普通对数比的 `0.03946`。但当 $p_1 = 0.99$ 时，$p_2 = 0.01$ 触发 $\rho_{\mathrm{ref},2} = 0.5 / 0.01 = 50$（$k_3(50) \approx 45.09$），$k_3$ 方差暴涨至 `19.95835`（普通对数比仅 `0.20904`）；若按均匀旧策略平均，$k_3$ 均值为 `22.63806`，而当前 KL 仅 `0.63715`（见附录 C §23.1）。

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
\tag{13-5}
$$

依托式 `(13-4)` 与 `(13-5)`，音频 RLVR 已在 2025～2026 年同步铺开至理解推理与生成/自监督两端：前者借助可验证声学问答与细粒度量规驱动长思考，后者则通过可验证声学回报改善免对齐同传、合成与表征学习（多卡脚本归口 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)）。

<details><summary>📚 扩展阅读：2025–2026 音频 RLVR 代表系统谱系（理解与生成两端）</summary>
依托式 `(13-4)` 与 `(13-5)`，音频 RLVR 在 2025～2026 年迅速落地于理解与生成两端。在理解推理端，代表系统包括 **R1-AQA**（`2503.11197`，MMAU `64.5%`）、**R1-Omni**（`2503.05379`）、**SARI**（`2504.15900`）、**EchoInk-R1**（`2505.04623`）、**Audio-Thinker**（`2508.08039`）与 **AudioRubrics**（`2608.02831`）。

在生成与自监督端，代表系统包括 **F5R-TTS**（`2504.02407`）、**Hibiki-Zero**（`2602.11072`，免词级对齐实时同传）与 **Audio-R1**（`2610.34609`，零人工标注声学掩码修复 RLVR）。
</details>

现在对音频 RLVR 中最致命的两类失效病理给出精确解析：

1. **零方差坍塌（Zero-Variance Collapse）概率律**：对于二元可验证音频奖励 $r_j \stackrel{\mathrm{i.i.d.}}{\sim} \mathrm{Bernoulli}(p)$（例如多选音频问答或阈值化 `tIoU >= 0.5`），组内全为 1 的概率为 $p^G$，全为 0 的概率为 $(1 - p)^G$。两者互斥，故整组发生零方差代理梯度冻结的精确概率与有效算力利用率为：

    $$
    P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad
    U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G
    \tag{13-6}
    $$

    将典型值代入式 `(13-6)` 可见显著落差（实验 `E13-01` 经 2000 次蒙特卡洛核验，最大误差 `0.0256`）：在 $G = 8$ 时，题目难度居中（$p = 0.50$）的坍塌率仅 $2 \times 0.5^8 = 1/128 \approx 0.78\%$；一旦课程失配导致题目过易（$p = 0.95$）或过难（$p = 0.05$），坍塌率便飙升至 **`66.34%`**，约三分之二的组没有奖励差异。

    除以标准差 $\sigma_R$ 还会诱发另一重对称病理——**近乎平局方差放大**。在 $G = 8$ 二元任务中，7 条答对、1 条偶发答错（$\mu_R = 0.875, \sigma_R = \sqrt{7}/8$）会给唯一错例赋出 $\hat{A} = -\sqrt{7} \approx \mathbf{-2.646}$ 的超额负优势。

    更极端地，4 条候选的 WER `[0.040, 0.041, 0.040, 0.040]` 仅含 `0.1%` 识别抖动，换算为连续奖励 $1 - \mathrm{WER} = [0.960, 0.959, 0.960, 0.960]$ 后，除以微小标准差 $\sigma_R \approx 4.33\times 10^{-4}$ 竟把优势猛放至 **`-1.732`** 与 `+0.577`（峰值量级 **`1.73`**），把声学测量噪声放大为全强度梯度。

    应对零方差坍塌与近乎平局放大的工程解药有三：实施由易到难动态课程过滤（如 SARI 与 DAPO 丢弃全平局组）、改用平滑连续奖励（`1 - WER` 或 `tIoU`），以及采用不除 $\sigma_R$ 的 `Dr. GRPO`（§13.2.4）或放大组规模 $G$。

2. **奖励会不会鼓励无意义的停顿？** [WaveRL，`arXiv:2612.18324v1`](https://arxiv.org/html/2612.18324v1) 将学生语音解码成波形，由冻结的 TTS 教师重新编码，再按回复文本和可用的表达条件给教师自己的 token 打分。这样双方无需共用词表。作者在 500 条语音中插入 0.5～3 秒静音，内容不变，两种教师的原始似然奖励却随静音增长。按式 (4) 汇总时，保留打分上下文，只对有效预测单元取平均，就能抑制这种虚增。教师似然仍需配合独立的内容评价与盲听。下例改用人工函数模拟拖腔。

在二维发声风格空间 $\boldsymbol{\theta} = (u_c, u_d)$（其中 $u_c \ge 0$ 表示真实吐字清晰度，$u_d \ge 0$ 表示机械拖腔顿读程度）建立可解析验证的 reward hacking 玩具动力学（实验 `E13-02`）：

$$
\begin{aligned}
\mathrm{WER}(u_c, u_d) &= 0.012 + 0.18\,\exp\!\left(-(0.85 u_c + 0.55 u_d)\right), \\
R_{\mathrm{prosody}}(u_c, u_d) &= 0.72 + 0.22\left(1 - e^{-1.1 u_c}\right) - 0.18\, u_d^{2}, \\
J_{\mathrm{proxy}}(u_c, u_d) &= w_{\mathrm{wer}}\!\left(1 - \mathrm{WER} + 0.045\ln(1 + u_d)\right) + w_{\mathrm{pro}} R_{\mathrm{prosody}} - \beta_{\mathrm{KL}}\,\frac{1}{2}\|\boldsymbol{\theta} - \boldsymbol{\theta}_0\|_2^2
\end{aligned}
\tag{13-7}
$$

实验 `E13-02` 用模拟分 $S=\operatorname{clip}(2.65+1.85R_{\mathrm{prosody}}+0.50(0.20-\mathrm{WER}),1,5)$ 表示自然度。取 $w_{\mathrm{pro}}=0,\beta_{\mathrm{KL}}=0.001$，90 步后代理 WER 从 17.73% 降至 2.87%，拖腔量为 1.848。模拟分从第 9 步峰值 4.1488 回落至 3.2672。

引入韵律保真项与适度 KL 护栏（$w_{\mathrm{pro}}=0.8, \beta_{\mathrm{KL}}=0.025$）后，WER 仍稳步降至 `4.36%`，拖腔锁死在 `0.178`，模拟分升至 **`4.4080`**。此外，式 `(13-5)` 按 $1/|y_j|$ 归一化会衍生**长度偏置**：对答错的负优势轨迹，拉长输出反而摊薄每 token 负惩罚，因此工程上常配长度正则或全局有效 token 归一化。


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

<a name="sec-13-2-2"></a>

### 13.2.2 GSPO 长度归一化序列级重要性比率与 MoE 路由稳定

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
\tag{13-8}
$$

对未触发裁剪的序列 $j$，利用链式法则求 $\nabla_\theta s_j(\theta) = s_j(\theta)\cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta(y_{j,t}\mid x, y_{j,<t})$，由此导出 GSPO 与 GRPO 在梯度结构上的本质分水岭：

$$
\nabla_\theta \mathcal{J}_{\mathrm{GSPO}}^{(j)}(\theta)
= s_j(\theta)\, \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \nabla_\theta \ln\pi_\theta\!\left(y_{j,t}\mid x, y_{j,<t}\right)
\tag{13-9}
$$

将式 `(13-9)` 与未裁剪 GRPO 的逐 token 梯度 $\nabla_\theta\mathcal{J}_{\mathrm{GRPO}}^{(j)}(\theta) = \hat{A}_j \cdot \frac{1}{|y_j|}\sum_{t=1}^{|y_j|} \rho_{j,t}(\theta)\nabla_\theta\ln\pi_\theta(y_{j,t}\mid x, y_{j,<t})$ 并排对照，区别立现：GSPO 把单一序列标量 $s_j(\theta)$ 提到求和号之外，全句 token 共享一致权重；GRPO 则把高抖动 $\rho_{j,t}(\theta)$ 留在求和号内部。

更危险的是**负优势非对称无裁剪爆炸**：当路由跳变令 $\rho_{j,t} \gg 1+\varepsilon$ 且优势为负（$\hat{A}_j < 0$）时，$\rho_{j,t}\hat{A}_j < (1+\varepsilon)\hat{A}_j$，使 $\min$ 恰好选中**未裁剪分支**。于是单 token 负优势梯度按 **`4.48×`**（上文 5 token 例）乃至 **`63.69×`**（下述 `E13-03`）原样放大——取 $\hat{A}_j = -1$ 时 $\rho_{j,t}\hat{A}_j$ 达 **`-4.48`** 与 **`-63.69`**——而 GSPO 在序列层将其抹平。

**为什么本例给序列比率的裁剪区间比单个 token 的窄？** 一条音频回复含 $L=500$ 个 token。如果每个 token 的对数概率都增加 $0.001$，整句的联合似然比就达到 $e^{500\times 0.001}=e^{0.5}\approx 1.65$，相当于增加约 $65\%$。

取 500 次方根后，$s_j=e^{0.001}\approx 1.001$。若沿用 $\varepsilon=0.2$，则裁剪区间的上端点 $s_j=1.2$ 对应整句联合似然比 $1.2^{500}=e^{500\ln 1.2}\approx e^{91.16}$。裁剪代理项并不能硬性限制实际比率。若要让这个端点对应的对数比率保持常数量级，可令 $\varepsilon_{\mathrm{GSPO}}=O(1/L)$。下文的 $10^{-4}$ 量级只是一种选择；其物理直觉是防止序列长度 $L$ 把微小单步概率偏移指数放大为整句比率爆炸（推导见附录 C §23.1）。

**单步检验（`E13-03`）**。长度为 1 时，$s_j=\rho_{j,1}$。设奖励为 1、0，比率为 1.1、1，忽略标准差分母中的微小常数，优势为 $+1,-1$。去掉 KL 项，GRPO 的裁剪宽度取 0.2，目标为 $(1.1-1)/2=0.05$。GSPO 若用 0.0004，目标为 $(1.0004-1)/2=0.0002$。两者采用相同裁剪宽度和优势定义时，单步代理目标才相同。

在 `E13-03` 的稀疏 MoE 独立路由抖动仿真中（$G = 8$、序列长 $L = 128$、10% token 独立发生标准差 `1.15` 翻跳），GRPO token 比率标准差达 **`0.9761`**、极端尖峰冲至 **`63.69`**、平均 `4.31%` token 遭硬裁剪；而 GSPO 将序列比率标准差稳定压缩 **`32.8×`** 至 **`0.029723`**，极端尖峰驯服至 **`1.120405`**。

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

<a name="sec-13-2-3"></a>

### 13.2.3 DiffRO 直通 Gumbel-Softmax 可微 token 奖励优化

在神经编解码器 TTS（如 **CosyVoice 3**，`2505.17589`，25 Hz 6,561 码表 FSQ）中，传统在线强化学习面临双重瓶颈：每次采样完语音 token 都须跑完流匹配与声码器解码再送入外部 Whisper 算分，吞吐极低；且离散 token $\arg\max$ 抽样不可微，只能靠高方差黑箱梯度。**可微奖励优化（DiffRO，Gao et al., `arXiv:2507.05911`）** 拧动主方程的**旋钮 6**，同步击穿了这两道瓶颈。

**离散 token 空间的直通梯度通路**：既然最终目的是调整 TTS 语言模型输出离散语音 token 的对数几率 $\mathbf{z}_t$，何必绕远路先解码成 24 kHz 声波再重新编码回语义特征？DiffRO 直接在**离散语音 token 空间**预训练并冻结一个轻量级**多任务奖励器（MTR）**，直接吃进 25 Hz token 同步评估错字（ASR）、情绪（SER）、音质（SQA）与说话人属性。

要让梯度穿过离散采样直达 $\mathbf{z}_t$，DiffRO 用了两个对初学者非常友好的经典数学技巧：

1. **Gumbel-Max 戏法与 CDF 证明（为何出现 $g = -\ln(-\ln u)$？）**：对均匀随机数 $u \sim \mathcal{U}(0,1)$，变换 $g = -\ln(-\ln u)$ 的累积分布函数为 $F(g) = \Pr(u \le e^{-e^{-g}}) = \exp(-e^{-g})$。对独立噪声 $g_v$ 计算事件 $z_k + g_k > \max_{v\ne k}(z_v + g_v)$ 的积分 $\int_{-\infty}^{\infty} e^{-(x-z_k)}\exp\!\bigl(-\sum_{v} e^{-(x-z_v)}\bigr)\,dx$，令 $s = e^{-x}\sum_v e^{z_v}$ 算出精确概率 $\frac{e^{z_k}}{\sum_v e^{z_v}} = \operatorname{softmax}(\mathbf{z})_k$；再把硬 $\arg\max$ 替换为带温度 $T_g$ 的 $\operatorname{softmax}$，采样便彻底可微。
2. **直通估计器（Straight-Through，ST）前向/反向分身术**：写成 $\hat{\mathbf{y}}^{\mathrm{ST}} = \mathbf{y}_{\mathrm{hard}} + \tilde{\mathbf{y}} - \operatorname{sg}(\tilde{\mathbf{y}})$ 后，**前向传播时** $\tilde{\mathbf{y}} - \tilde{\mathbf{y}} = \mathbf{0}$，输出精确是纯粹的硬独热向量 $\mathbf{y}_{\mathrm{hard}}$（严格匹配冻结 MTR 的离散输入分布）；**反向传播时** $\nabla \mathbf{y}_{\mathrm{hard}} = \mathbf{0}$ 且 $\nabla \operatorname{sg}(\tilde{\mathbf{y}}) = \mathbf{0}$，梯度完全沿着可微的软概率 $\nabla \tilde{\mathbf{y}}$ 丝滑回传！

**极小 2-Token 前反向手算例**：设词表仅含 $V = 2$ 个语音 token，对数几率 $\mathbf{z} = (0.8, 0.2)$，抽得 Gumbel 噪声 $\mathbf{g} = (0.4, 0.0)$，温度 $T_g = 1.0$。加噪得 $(1.2, 0.2)$，软概率 $\tilde{\mathbf{y}} = \operatorname{softmax}(1.2, 0.2) \approx (0.7311, 0.2689)$，前向硬独热 $\hat{\mathbf{y}}^{\mathrm{ST}} = (1, 0)$。

现在假设冻结 MTR 给出两类 token 的下游损失梯度分别为 $\partial \mathcal{L}_{\mathrm{MTR}} / \partial \tilde{\mathbf{y}} = (0.2, 1.0)$（即 token 1 错字损失更低、更优）。先算软加权平均梯度 $\bar{g} = 0.7311 \times 0.2 + 0.2689 \times 1.0 = 0.4152$，再代入下文式 `(13-11)` 得：

$$
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_1} = 0.7311 \times (0.2 - 0.4152) = \mathbf{-0.1573}, \qquad
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_2} = 0.2689 \times (1.0 - 0.4152) = \mathbf{+0.1573}
$$

梯度下降减去负梯度（$z_1 \leftarrow z_1 + 0.1573\eta$）便自动拉高了更优 token 1 的对数几率、压低劣质 token 2——整条解析反传链条完全透明！

**直通 Gumbel-Softmax 方程与温度 $T_g$ 偏差-方差权衡**：给定文本 $Y$ 与历史语音 token，TTS 语言模型在第 $t$ 步输出对数几率 $\mathbf{z}_t \in \mathbb{R}^{V}$。独立抽取 $u_{t,v} \sim \mathcal{U}(0, 1)$ 构造标准 Gumbel 噪声 $g_{t,v} = -\ln(-\ln u_{t,v})$，在温度 $T_g > 0$ 下定义软松弛分布 $\tilde{\mathbf{y}}_t \in \Delta^{V-1}$ 与直通估计量 $\hat{\mathbf{y}}_t^{\mathrm{ST}}$：

$$
\tilde{y}_{t,v} = \frac{\exp\!\left((z_{t,v} + g_{t,v}) / T_g\right)}{\sum_{v'=1}^{V}\exp\!\left((z_{t,v'} + g_{t,v'}) / T_g\right)}, \qquad
\hat{\mathbf{y}}_t^{\mathrm{ST}} = \operatorname{one\_hot}\!\left(\arg\max_v \tilde{y}_{t,v}\right) + \tilde{\mathbf{y}}_t - \operatorname{sg}\!\left(\tilde{\mathbf{y}}_t\right)
\tag{13-10}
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
\tag{13-11}
$$

由带温度 Softmax 雅可比 $\frac{\partial \tilde{y}_{t,v}}{\partial z_{t,k}} = \frac{1}{T_g}\tilde{y}_{t,k}(\delta_{vk} - \tilde{y}_{t,v})$（$\delta_{vk}$ 为克罗内克符号）代入链式法则，导出式 `(13-11)` 第二行并满足 $\sum_{k=1}^{V}\frac{\partial\mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} = 0$（对数几率平移不变性）。

式 `(13-11)` 清楚揭示了 **Gumbel 温度 $T_g$ 掌控的经典偏差-方差权衡**（重参数化与得分函数方差推导见附录 C §23.1）：

- **低温极限**。令 $T_g\to0^+$，大多数样本的软分布接近独热向量，雅可比趋于零。两个加噪分数之差与 $T_g$ 同阶时，梯度可能很大。若分差在零附近有光滑正密度，这种近乎平局的概率与 $T_g$ 同阶。将它乘以 $1/T_g^2$ 量级的梯度平方，得到 $1/T_g$ 量级的贡献。二元直通估计器的推导见 [Shekhovtsov，`arXiv:2110.03549v2`，命题 5](https://arxiv.org/pdf/2110.03549v2#page=7)。
- **高温极限**。当 $T_g\to\infty$，软分布趋于均匀。若上游导数有界，反向雅可比与梯度趋于零。只要真实离散期望梯度非零，此时的梯度估计就有偏。比较不同温度时，要同时检查方差、偏差与方向。

在 `E13-04` 的六项词表上，可以枚举离散期望梯度。先对含 MTR 与 KL 的纯软分支做中心有限差分检验，最大逐元素误差为 `1.03e-10`。再用 350 次抽样，分别计算纯软松弛（Soft）、直通估计器（ST）和 REINFORCE 的梯度方差。表中方差取各分量方差之和，REINFORCE 的样本估计为 0.51733。

为什么 $T_g=1.0$ 时 ST 方差为 0.396，接近 Soft 的 0.101 的四倍？Soft 在单纯形内部计算损失导数。ST 前向使用离散顶点，反向仍乘软雅可比。不同抽样会选到不同顶点，因而传回的导数也可能跳变。

表中 ST 的 $L_2$ 偏差用抽样平均梯度与真梯度之差的范数估计，包含抽样噪声。三档温度 0.1、0.3、1.0 下依次为 0.17856、0.10326、0.24030。0.3 只是本次扫描的最低点。

| Gumbel 温度 $T_g$（`E13-04`） | 软分支方差（较 REINFORCE） | 直通方差（较 REINFORCE） | 直通梯度 $L_2$ 偏差 | 与真梯度余弦相似度 |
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
> 3. **核对 $T_g=1.0$**。相对于 REINFORCE，纯软分支和 ST 的方差缩减倍数分别为 5.11 和 1.31，ST 的方向余弦约为 0.971。[Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 采用另一套抽样设置，适合比较趋势。精确复算图中数值请用 `E13-04`。

在跳过流匹配声码器与外部 ASR 的实测收益上，原论文 `arXiv:2507.05911` Table 2 报告 DiffRO 在 `CosyVoice 2.0-SFT` 上将英文 `seed-tts-eval` WER 由 `4.26%` 经 `+DPO` 的 `3.28%` 进一步降至 `+DiffRO-ASR` 的 `2.57%`，在基座模型上则降至 `zh 0.78% / en 1.89%`，同时避免了传统波形级 RL 昂贵的前向声码与转写打分瓶颈。

> **本节失效边界**。本例在 $T_g=0.1$ 时，ST 方差超过 REINFORCE。是否发散还取决于学习率、裁剪和奖励模型。对未见说话人或语种，若 token 奖励上升而解码波形的盲听偏好下降，应检查冻结奖励模型遗漏的失真。

<a name="sec-13-2-4"></a>

### 13.2.4 2025～2026 策略优化演进（DAPO / Dr. GRPO / SAPO / CISPO）与连续流匹配强化学习

在 GRPO 与 GSPO 确立音频在线强化学习底座之后，2025～2026 年的后训练研究沿两条主轴完成了关键工程升级：**对原版 GRPO 式 `(13-5)` 做精准的单旋钮微创手术**，以及**将在线强化学习拓展至连续流匹配与少步蒸馏语音生成器**。

**一、GRPO 家族四大修正的逐项公式对照（`DAPO` / `Dr. GRPO` / `SAPO` / `CISPO`）**

不要死记四个英文缩写——下面这张**方程差异对照表**直接标出每个算法相对于原版 GRPO 式 `(13-5)` 究竟只改了哪一个代数项：

| 算法与核验出处 | 相对 GRPO 式 `(13-5)` 的精准修改项 | 根治的音频 RL 病灶 | 直观数值效果 |
|---|---|---|---|
| **DAPO**（`2503.14476`） | 非对称裁剪 $[1-\varepsilon_l, 1+\varepsilon_h]$（`0.20 / 0.28`）+ 置 $\beta_{\mathrm{KL}}=0$ + 丢弃 $\sigma_R=0$ 组 + 全局 token 聚合 | 探索熵坍缩、KL 束缚长推理、全平局空转、长错句惩罚稀释 | 放宽上侧裁剪（`0.20 → 0.28`）并移除参考策略锚定束缚 |
| **Dr. GRPO**（`2503.20783`） | 将 $1/\lvert y_j\rvert$ 换成固定的 $1/L_{\max}$；删去 $1/\sigma_R$，纯中心化 $A_j = r_j - \mu_R$ | 长错句靠“写废话”摊薄负罚；极易/极难题小方差放大噪声 | 减弱长度偏差，避免小标准差带来的额外放大 |
| **SAPO**（`2511.20347`） | 用温度可控连续软门控 $g_\tau(\rho_{j,t})$ 取代硬截断 $\operatorname{clip}(\cdot)$ | 稀疏 MoE 比率抖动触发硬截断零梯度死区 | 离群比率梯度平滑衰减而非骤断归零 |
| **CISPO**（`2506.13585`） | 置 $\beta_{\mathrm{KL}}=0$，改为 $\operatorname{sg}(\operatorname{clip}(\rho_{j,t}, 1-\varepsilon_l, 1+\varepsilon_h)) \cdot \hat{A}_j \ln \pi_\theta$（实验仅调上界） | PPO/GRPO 的常数裁剪分支可能截断纠错 token 的梯度 | 比率超过上界时权重封顶，仍可经 $\nabla_\theta \ln\pi_\theta$ 更新 |

对式 `(13-5)` 不含 KL 的 $\min(\rho A,\operatorname{clip}(\rho,0.8,1.2)A)$ 求 $\rho$ 偏导：$\rho=1.3$ 时 $A=1$ 落入常数分支导数为 `0`、$A=-1$ 导数为 `-1`；$\rho=0.7$ 时导数依次为 `+1` 与 `0`，仅正优势上越界或负优势下越界出现零梯度平台，而 CISPO 将裁剪比率停止梯度后仍对 $\ln\pi_\theta$ 求导。此外，**DAPO**（§2.3 式 `(8)`）与 **CISPO**（§3.1 式 `(4)`）在长思维链 RLVR 中均显式移除参考 KL 项（令 $\beta_{\mathrm{KL}} = 0$），因长程推理策略需显著偏离初始 $\pi_{\mathrm{ref}}$，保留 KL 会束缚探索并多耗一次参考前向。**音频迁移边界**：$\beta_{\mathrm{KL}} = 0$ 适用于有客观验证器把关的 Thinker 推理或转写；开放式语音生成（Talker）若缺独立韵律与音质护栏，仍须保留温和 $\beta_{\mathrm{KL}} > 0$（§13.2.1 `E13-02`）以防机械拖腔与音色漂移。

![图158 GRPO、DAPO、SAPO 与 CISPO 梯度门控曲线及 Dr. GRPO 消除长错句惩罚稀释对比](../figures/fig158_ch10_rl_gate_dapo_sapo_cispo.png)

图 158 直观刻画了上述四项修正的代数差异：左栏 `(a)` 显示原版 GRPO 在 $\rho = 1.3$ 处梯度骤降归零，DAPO 将上界放宽至 `1.28`，SAPO 以连续软门控在 $\rho = 1.5$ 保留 `0.422` 衰减权重，而 CISPO 将比率权重封顶于 `1.28` 并始终保留 $\nabla\ln\pi_\theta$ 通道。右栏 `(b)` 对比了长度归一化效应：当错误回答由 40 增至 400 token 时，GRPO 逐句除以长度使单步负罚稀释 `10×`，而 Dr. GRPO 改用固定 $1/L_{\max}$（$L_{\max}=200$）彻底消除了这一刷长度漏洞。

**二、连续流匹配与少步蒸馏 TTS 的在线强化学习**

第 5 章的现代 TTS 与第 8 章的音效模型普遍采用连续时间最优传输流匹配（OT-CFM / Rectified Flow）。初学者常问：**“为什么不能直接把 GRPO 套在流匹配 TTS 上？”**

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

<a name="sec-13-2-5"></a>

### 13.2.5 音频强化学习算法选型对照与章节边界声明

将 §12.3 与 §13.2 涵盖的主流对齐算法置于同一张工程决策矩阵中，便于不同模态、算力与反馈形态的团队快速定位起点（多卡 `ms-swift` / `verl-omni` / `TRL` 开关详见 `HB-03 §2.6`）：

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
| **DuplexPO / MGRD / Rubric RLHF**（见 §13.3 `[★★]`） | 关键窗口掩码 / 声学锚定 / 生成式 RM | 解耦交互时机；破除倒置扩展与“答题机”陷阱 | 依赖精准窗口切分与经校准的生成式裁判 | 全双工打断、复杂声学推理与自然口语对话 |
| **VRPO**（首创 **LLaDA 1.5** `2505.19223`；音频落地 **DIFFA-2** `2601.23161`） | 吸收态离散扩散蒙特卡洛对偶 ELBO | 降低离散扩散非精确似然估计方差 | 仅适用于掩码离散扩散语言模型 | **完整推导唯一归口第 17 章 §17.3** |

> **章节边界声明**：离散扩散音频大模型不具备自回归精确逐 token 似然——例如 **DIFFA-2**（`arXiv:2601.23161`）所采用的 **VRPO**（首创于 **LLaDA 1.5**，`arXiv:2505.19223`）依赖吸收态连续时间 ELBO 与对偶采样推导。本章不展开 VRPO 推导，详见 **[第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)** 与 **[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)**。

---

<a name="sec-13-3"></a>

## 13.3 `[★★ 进阶选读]` 全双工 RL、声学锚定过滤、2026 后 RLVR 音频 RLHF 与分布式稳定

> **双轨提示**：本节面向从事全双工对话对齐、复杂声学推理强化学习、后 RLVR 生成式奖励模型与大规模多卡全模态训练的进阶研究者与系统工程师。首遍学习核心主干时可跳过本节，直接阅读 §13.4。真实多卡 CLI 启动脚本与 `ms-swift` / `verl-omni` / `TRL` / `OpenRLHF` 配置文件归口 Layer-2 研究手册 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 与 [HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)，本节聚焦算法机制与显存/通信原理。

将强化学习从单轮音频问答和静态语音合成推向**实时全双工对话**、**开放式多轮语音交互**与**百亿稀疏 MoE 集群**时，通用 RLVR 会遭遇四道工程暗礁：全双工时序梯度破坏语言智力、长思维链奖励被文本替身污染、纯可验证规则把对话模型压扁为“答题机”，以及异构音频输出头在分布式零冗余优化器下的通信冲突。本节逐一剖析这四项 2025～2026 年前沿突破。

<a name="sec-13-3-1"></a>

### 13.3.1 DuplexPO 与动态关键窗口上的 FCDR 解耦

[第 9 章](09_full-duplex-dialogue.md) 已从状态机角度系统剖析全双工对话五态与打断退让难题。全双工强化学习探索包括评估语义智商与交互情商的 **WavReward**（`2505.09558`）、在线自动标注框架 **ORISE**（COLM 2025）、将内容与时机拆成双轴的 **Dual-Axis GRM**（`2604.14920`），以及在响应延迟、非打扰退让与主动互动多维上联合优化的 **Multi-Faceted Interactivity Alignment**（Ohashi et al., `arXiv:2606.11167`）。

交互更流畅时，问答表现是否也能保持？这就是**智力与交互动力学权衡（Intelligence–Dynamics Trade-Off）**问题。应同时比较轮次行为和 OpenBookQA、MMSU 等问答指标。仅凭不同系统的分差，无法断定对全部 token 施加打断奖励会损害推理能力。

**DuplexPO**（Li et al., `arXiv:2607.07148`）将“何时说”的时机决策与“说什么”的内容生成分开优化。窗口限制了直接计入策略损失的位置，模型仍可能通过共享参数影响其他位置。

以一段五分钟的对话为例，可围绕轮次交接、听者回馈和用户打断选取**动态关键窗口（Dynamics-Critical Windows）$W_i$**。DuplexPO 只对窗口内采样的 token 计算策略损失，并用 KL 项限制新策略偏离采样时的策略。在论文表 4 中，SFT 基线与 DuplexPO 的 OpenBookQA 准确率分别为 72.2% 和 73.7%，MMSU 准确率分别为 54.9% 和 56.2%。

> **与第 9 章全双工物理量的无缝衔接**：回忆 [第 9 章 §9.1–§9.4](09_full-duplex-dialogue.md#sec-9-1) 建立的五态全双工对话机（`IDLE / LISTEN / WAIT / SPEAK / DUAL`）与轮次转换点（TRP）：非抢话回馈词（“嗯/好的”，`bc`）要求系统稳住 `SPEAK/DUAL` 不误停，而真实用户插话（barge-in）要求立即收声退让。下文 `FCDR` 奖励直接把第 9 章的四个核心可测物理量——接话帧偏差 $\lvert e \rvert$、打断后拖尾帧数 $n_{\mathrm{tail}}$、回馈词保持度 $\mathrm{bc} \in \{0, 1\}$ 与防刷分静默/碎语正则 $c$——编码进关键窗口 $W_i$ 的策略梯度更新。

**FCDR 四项正交奖励分解（先定义公式，再代数值）**：在动态关键窗口 $W_i$ 内，**分因子对话动力学奖励（Factorized Conversational Dynamics Reward，FCDR）** 将第 $k$ 条采样的时序信用精确拆解为四个正交项：

$$
R_{\mathrm{FCD}}^{(i,k)}
= \lambda_{\mathrm{on}}\, m_{\mathrm{on}}^{(i)}\, R_{\mathrm{on}}^{(i,k)}
+ \lambda_{\mathrm{bc}}\, m_{\mathrm{bc}}^{(i)}\, R_{\mathrm{bc}}^{(i,k)}
+ \lambda_{\mathrm{off}}\, m_{\mathrm{off}}^{(i)}\, R_{\mathrm{off}}^{(i,k)}
+ \lambda_{\mathrm{reg}}\, R_{\mathrm{reg}}^{(i,k)}
\tag{13-12}
$$

式 `(13-12)` 借三个开关 $(m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)}) \in \{0, 1\}^3$ 将对话动力学映射到三类事件，并叠加常开抢话罚项 $R_{\mathrm{reg}}^{(i,k)}$：常规轮次接话取 **`(1, 0, 0)`**，激活按 $e_{i,k} = \Delta(\hat{g}_{i,k} - g_i)$ 指数衰减的起音核 $R_{\mathrm{on}}^{(i,k)}$；听者非打扰回馈取 **`(0, 1, 0)`** 激活 $R_{\mathrm{bc}}^{(i,k)}$。

用户抢话打断则取 **`(0, 0, 1)`**（纯退让，激活拖尾罚项 $R_{\mathrm{off}}^{(i,k)}$）或 **`(1, 0, 1)`**（退让后恢复起音）。一手边界说明：原论文未公开权重四元组 $(\lambda_{\mathrm{on}}, \lambda_{\mathrm{bc}}, \lambda_{\mathrm{off}}, \lambda_{\mathrm{reg}})$ 与指数核带宽具体数值 `[论文未公开]`，下文纸笔算例与实验 `E13-05` 均采用公开结构下的示范权重验证解耦性质。

**正文 12-token 纸笔教学算例**。将式 `(13-12)` 代入某次用户打断关键窗口 $W_i$：覆盖 $T=12$ token 回复中的第 3、4、5 步（其余 9 步为普通语义内容），采样 $G = 4$ 条轨迹，事件开关为 $(m_{\mathrm{on}}, m_{\mathrm{bc}}, m_{\mathrm{off}}) = (1, 0, 1)$。

在示范结构中，四项单因子具体写为起音指数核 $R_{\mathrm{on}} = e^{-0.35|e|}$、拖尾罚项 $R_{\mathrm{off}} = -n_{\mathrm{tail}}$、喋喋罚项 $R_{\mathrm{reg}} = -c$，示范权重取 $(1.0, 0.8, 0.5, 0.25)$。四条轨迹的起音误差 $|e|$ 为 `[0, 2, 4, 7]` 帧、拖尾 $n_{\mathrm{tail}}$ 为 `[0, 1, 3, 6]` 帧、多余抢话 $c$ 为 `[0, 0, 1, 2]`。手算第 2 条轨迹（$e=2, n_{\mathrm{tail}}=1, c=0$）：

$$
R_{\mathrm{FCD}}^{(i, 2)} = 1.0 \times e^{-0.35 \times 2} - 0.5 \times 1 - 0.25 \times 0 = 0.4966 - 0.5000 = \mathbf{-0.0034}
$$

同理算出全部四条 FCDR 得分为 `[+1.0000, -0.0034, -1.5034, -3.4137]`，按总体标准差（`ddof=0`）归一化截断优势为 `[+1.1902, +0.5871, -0.3145, -1.4628]`；窗口掩码过滤后，窗口外 9 个语义 token 的代理项偏导精确为 **`0.0`**。

> **参数隔离对照说明**：上文为**正文 12-token 纸笔教学算例**，取 $T=12$、$\lvert e\rvert=[0, 2, 4, 7]$、$n_{\mathrm{tail}}=[0, 1, 3, 6]$，`ddof=0` 组优势为 `[+1.1902, +0.5871, -0.3145, -1.4628]`，便于读者手算核对。文末 **`E13-05` 为独立的 10-token CLI 核验算例**，取 $T=10$、窗口索引 $\{2,3,4\}$、$\lvert e\rvert=[0, 1, 3, 6]$、$n_{\mathrm{tail}}=[0, 1, 4, 8]$，`ddof=0` 组优势为 `[+1.0881, +0.7066, -0.3031, -1.4916]`、裁剪策略梯度范数为 `0.08571`；两套参数相互独立，请分别核对。

式 (13-13) 是教学展开，其中参考策略取采样时的行为策略。在窗口 $W_i$ 内计算组归一化并将优势截断至 $[-5, 5]$ 以抑制异常长拖尾引发的梯度爆炸，最后仅对 $t \in W_i$ 累积策略更新目标：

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
\tag{13-13}
$$

式 `(13-13)` 保证了一条硬代数不变性：对任意窗口外语义 token $t \notin W_i$，策略替代目标对其对数概率的偏导恒为零。实验 `E13-05` 实测窗口外语义梯度泄漏为精确 `0.0`，而窗口内梯度范数保持 `0.08571`。

注意两点细微机制：第一，外层除以全句长度 $|y_{i,k}|$ 而非窗长 $|W_i|$，使单窗时序梯度按窗口占比 $|W_i|/|y_{i,k}|$ 缩放（长回答时机步更温和，改除 $|W_i|$ 则与句长无关）；第二，全局 KL 覆盖窗外充当**防漂移锚点**，抑制共享参数退化——在窗外二分类 $p=0.8, q=0.5$ 处，单位权重 KL 对当前 logit 施加 $p(1-p)\ln 4 = 0.16\ln 4$ 的回拉梯度。

`arXiv:2607.07148` 表 2 中，DuplexPO 在 Fisher 的完整轮次与回馈事件上的退让率分别为 98.7% 和 100%。表 3 的 Full-Duplex-Bench v3 按用户恢复说话前是否交回发言权计，退让率为 100%。在 `E13-05` 仿真中，朴素全局 RL 把退让率从 `76.0%` 推至 `97.09%` 却将推理拉低至 `69.08%`；DuplexPO 则达成 **`99.38%`** 退让率与 **`78.12%`** 推理保留（净挽回 **`+9.04`** 个百分点）。


![图58 全双工退让率与推理保留分的教学模拟及关键窗口掩码](../figures/fig58_ch11_duplexpo_fcdr_pareto.png)

> **三步读图指南（图 58）**：
>
> 1. **左栏 (a) 是教学模拟**。退让率从 76.0% 出发。全局更新的终点约为 97.1%，推理保留分降至 69.1%。窗口更新的终点约为 99.4% 和 78.1%。图中推理起点为 78.4%，`E13-05` 为 78.5%。这些分数仅展示假设的权衡，论文的 OpenBookQA 和 MMSU 结果见本节开头。
> 2. **右栏 (b)**。按 12.5 Hz 将 4.8 秒对话分成 60 帧。纵轴显示帧是否直接计入代理目标。全局更新选中全部 60 帧。掩码为 1 时，实际梯度仍受优势和裁剪影响。
> 3. **看 2.56 秒处的打断**。窗口更新只选中附近 8 帧，共 640 ms。窗外代理项对当地对数概率的偏导为零。共享权重更新与全局 KL 仍可改变其他位置的输出。

> **本节失效边界**。向前或向后移动关键窗，检查是否仍覆盖打断起始帧，并固定原语义位置测量梯度。若窗口已错过目标事件，观察到的窗外零梯度无法说明时机学习有效。

<a name="sec-13-3-2"></a>

### 13.3.2 MGRD 声学锚定拒绝筛选与迭代蒸馏闭环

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
\tag{13-14}
$$

整个 MGRD 训练以四步闭环交替推进：先做冷启动 SFT，随后在每轮外层迭代 $m = 1,\dots,M$ 中采样候选轨迹并按式 `(13-14)` 执行声学锚定拒绝过滤，再于通过门槛 $\theta_g$ 的真实声学思考集 $\mathcal{D}_{\mathrm{ATT}}^{(m)}$ 上自蒸馏 SFT，最后施加含格式与声学锚定的复合奖励 GRPO。

Step-Audio-R1 消融同时表明，严格检查 `<think>...</think>` 结构的格式奖励 $r_{\mathrm{fmt}}$ 不可或缺，否则多轮迭代中极易发生推理长度坍缩。一手边界说明：原论文未公开声学锚定权重 $\lambda_g$ 与外层迭代轮次 $M$ 的具体数值 `[论文未公开]`。

为让初学者直观看懂什么是“脱离声波的文本捷径（STT）”与“真声学锚定思考（ATT）”，先看一条经典反讽音频样本：录音里说话人拖长尾音、伴随着冷笑与警笛声说出一句 *“真棒”*：

- **文本捷径轨迹（STT，遭 MGRD 剔除）**：`<think>音频转写文字是“真棒”，语义上表示正面赞美，所以情绪偏积极……</think>`——哪怕碰巧猜中选择题，也完全没听声学线索；
- **声学锚定轨迹（ATT，获 MGRD 放行）**：`<think>0.8–1.4 s 处“棒”字基频反常下沉并拉长，后接短促冷笑声，与字面赞美形成韵律冲突，真实意图为反讽。</think>`。

工程上如何自动度量声学锚定度 $r_{\mathrm{ground}}(y_{\mathrm{think}, j}, \mathbf{X}_a)$？常见有两条互补实现：一是由声学证据校验器核对 `<think>` 中引用的时间戳、音高、停顿或事件是否与真实声学特征吻合；二是做**反事实遮音检验**——把音频特征 $\mathbf{X}_a$ 抹空只留纯文本转写，若该思考链仍能毫无障碍地推导出同一结论，说明它高度依赖文本捷径而非物理声音。

实验 `E13-06` 在一组 8 条音频推理采样轨迹（含 3 条真正依托声学证据答对、2 条高分撞运气的低锚定文本替身、3 条答错轨迹）上定量对比了两种范式：

- **朴素纯正确性 GRPO**：把全部 5 条答对轨迹一视同仁保留下来，平均声学锚定度仅 `0.5900`，更糟糕的是，2 条文本替身捷径拿到了高达 **`+0.7746`** 的正相对优势，与真正听懂声音的轨迹毫无区分。
- **MGRD 过滤加复合奖励**：拒绝滤波器精准踢出全部 2 条低锚定捷径，将自蒸馏语料平均声学锚定度拉升至 **`0.8500`**；在 $\lambda_g = 0.60$ 的 GRPO 优势分配中，真正声学锚定轨迹获得 **`+0.9884`** 主导正优势，文本替身优势被腰斩至 **`+0.3565`**。

进一步可求出 `E13-06` 这一 8 轨迹组的**精确权重工作窗**：全组均值奖励为 $\mu_R = 0.80 + 0.50\lambda_g$，两条文本捷径均分为 $1.20 + 0.20\lambda_g$，高锚定答错轨迹（$r_{\mathrm{acc}}=0, r_{\mathrm{ground}}=0.60$）得分为 $0.20 + 0.60\lambda_g$。

要令捷径均优势翻负，须满足 $1.20 + 0.20\lambda_g < 0.80 + 0.50\lambda_g \iff \lambda_g > 4/3 \approx \mathbf{1.33}$；取 $\lambda_g = 1.50$ 时捷径均优势精确翻负至 **`-0.0611`**，真声学轨迹升至 `+1.1297`。而要防止高锚定错题反超低锚定蒙对题，须满足 $0.20 + 0.60\lambda_g < 1.20 + 0.20\lambda_g \iff \lambda_g < \mathbf{2.50}$。因此 MGRD 的精确有效窗口为 **`1.33 < λ_g < 2.50`**。

![图124 双轴梯度门控概念图：DuplexPO 帧级关键窗掩码（m_t）与轨迹级声学裁判门控（w_i）RLVR 闭环](../figures/fig124_concept_duplexpo_mgrd_windows.png)

> **三步读图指南（图 124）**：
>
> 1. **左栏 (a) 的帧级掩码**。三行分别是用户通道、系统通道与 FCDR 掩码。用户打断、系统发出 `<sil>` 退让时，窗口内 $m_t=1$。其余位置 $m_t=0$，不直接参加这部分策略更新。
> 2. **再看右栏 `(b)` 轨迹级声学裁判门控（$w_i \in \{0,1\}$）与 RLVR 闭环**：策略 $\pi_\theta$ 采样的同组轨迹 $y_1\dots y_4$ 并行送入客观 RLVR 验证器（输出 $r_i \in \{0,1\}$）与反事实剥离音频的声学裁判（输出 $w_i \in \{0,1\}$），剔除纯文本捷径 $y_1$（$w_1=0$）与零方差空转组 $y_4$，仅放行具声学证据的 $y_2, y_3$ 进入更新（反讽实例详看 [第 7 章图 111](07_audio-understanding-reasoning.md#sec-7-4-2)）。
> 3. **右下角的联合更新示意**。把轨迹权重 $w_i$ 与帧掩码 $m_t$ 相乘，得到 $\nabla_\theta J \propto \frac{1}{G}\sum_i w_i \hat{A}_i \sum_t m_t \nabla_\theta \ln \pi_\theta(y_{i,t})$。这决定哪些项进入求和。对同一组问答还要比较更新前后的输出，才能判断共享参数是否改变了语义表现。

<a name="sec-13-3-3"></a>

### 13.3.3 2026 后 RLVR 范式转向：“可验证奖励陷阱”与 Rubric 生成式音频 RLHF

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

<a name="sec-13-3-4"></a>

### 13.3.4 MoE 专家并行（EP）稳定性、DeepSpeed ZeRO-2/3 音频头边界与显存预算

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

    激活重计算显存近似式 `(13-15)` 中，括号内的 **$2 L_{\mathrm{lyr}}$** 对应每层仅保留 1 份 BF16 输入边界张量（2 字节 × $L$ 层），而常数 **`34`** 对应反向传播逐层重算单个 Transformer 块内部注意力、前馈与归一化中间量时的峰值暂存字节系数（详见第 14 章与 Megatron 激活账本）：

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

    对于冻结 BF16 主干（`2 B`/参数）并仅训练占比 $f_{\mathrm{lora}}$ 适配器的 LoRA，可训练部分携带 `2 B` 梯度加 `12 B` FP32 优化器状态（共 `14 B`），静态显存化简为 $M_{\mathrm{static}}^{\mathrm{LoRA}} = \frac{(2 + 14 f_{\mathrm{lora}}) N_{\mathrm{loc}}}{2^{30}}\ (\mathrm{GiB})$。

    代入 7B 与 $f_{\mathrm{lora}} = 0.015$ 得静态显存 $(2 + 14\times 0.015)\times 7\times 10^9 / 2^{30} = \mathbf{14.41\ \mathrm{GiB}}$，叠加 `3.06 GiB` 8K 激活重计算恰为 **`17.47 GiB`**。实验 `E13-07` 精确复算了 8192 长上下文下 7B 稠密模型与 30B-A3B 稀疏 MoE 的单卡显存账（严格区分十进制 GB 与二进制 GiB，符合 `N7` 规范）：

    | 模型与并行配置（`E13-07`，`S=8192` + 激活重计算） | 单卡静态加激活总显存（GiB） | 硬件门槛与关键工程要点 |
    |---|---:|---|
    | 7B 全参单卡 ZeRO-0（静态地板 `104.31 GiB` / `112.0 GB`） | `107.37 GiB` | 含 `3.06 GiB` 激活；超单张 80 GiB H100/A100 上限 |
    | 7B 全参 4 卡 ZeRO-2 | `38.92 GiB` | 稳妥适配 4×48/80 GiB 卡，**兼容全模态音频输出头（Talker）** |
    | 7B 全参 4 卡 ZeRO-3 | `29.14 GiB` | 省出约 9.8 GiB 权重显存，但须防范音频输出头跨卡参数聚合冲突 |
    | 7B BF16 LoRA 单卡（1.5% 可训练参数） | `17.47 GiB` | 单张 24 GiB 消费级显卡即可运行音频 SFT 与轻量化对齐 |
    | 30B-A3B MoE（48L, 88% 专家）8 卡 `EP=4` + `DP=2` ZeRO-2 | `87.53 GiB` | 简化模型按 $P_{\mathrm{DP}}=2$ 切分非专家状态；若跨全 8 卡切分可再省约 `17.6 GiB` |

3. **DeepSpeed ZeRO-2 vs ZeRO-3 音频输出头兼容边界与 Megatron EP**：在实际全模态训练框架（如 `ms-swift` 对 Qwen2.5-Omni 与 Qwen3-Omni 的官方配方审计）中，存在一项关键工程分水岭：启用 **DeepSpeed ZeRO-3** 全参数分片训练带解耦 Talker 音频输出头的模型时，条件分支跳过或动态分步调用 Talker 参数易触发跨卡通信死锁或梯度错配，因此在 ZeRO-3 与 Megatron-Core 仅训 Thinker 阶段须显式设置 `ENABLE_AUDIO_OUTPUT=0`；若需联合微调音频输出分支，生产中应优先选用 **DeepSpeed ZeRO-2**，或在 Megatron-Core 下启用专家并行 `EP`、分组矩阵乘与序列并行。
4. **跨模态差异化学习率与全局梯度范数裁剪**：为何不能给全网设同一个学习率？想象损失地形的曲率（Hessian 曲率 $H$）：随机初始化的音频投影器像一口**宽缓浅碗**（$H = 4$），必须迈大步才能快速下山；而历经十万亿 token 锤炼的预训练 LLM 已经深陷一道**陡峭窄峡谷**（$H = 180$），由梯度下降稳定上界 $\eta < 2 / H$ 可知，只要步长超过 `2/180 = 0.011`，一步就会直接跨到峡谷对岸越震越猛！在实验 `E13-08` 的三模块耦合测试（初始总损失 `47.6250`）中，全网统一高学习率 `0.08` 令 LLM 步长冲至 `3.24e+44` 彻底发散；改为组件差异化学习率（如 MiMo-Audio 投影器 `2e-4`、LLM `3e-5`）并配全局梯度范数裁剪（触发 7 次裁剪，LLM 最大步长稳控在 `0.0367`），40 步内总损失平滑收敛至 **`0.0003`**。

下表简明对照 2025～2026 年主流开源音频与全模态训练框架的分工定位；完整安装、YAML 配置与多卡启动脚本归口 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)，端到端 500 条双语清洗与 `ms-swift` LoRA 部署见 [HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)：

| 开源训练框架 | 核心定位与原生音频/全模态覆盖 | 主力训练与 RL 能力 | 典型选型边界 |
|---|---|---|---|
| **`ms-swift`** | 综合首选；原生支持 Qwen2-Audio、Qwen2.5/3-Omni、MiniCPM-o 等家族 | SFT、LoRA、DPO、GRPO/GSPO/DAPO/SAPO、Megatron EP | 全模态 SFT 与 RL 落地最快；ZeRO-3 须留意 `ENABLE_AUDIO_OUTPUT=0` |
| **`verl` / `verl-omni`** | 多机大规模分布式强化学习引擎（FSDP + vLLM/SGLang 混合采样） | 高吞吐 GRPO、GSPO、DAPO、多模态音视频 RL | 在线采样吞吐成为瓶颈时的多节点 RLVR 首选 |
| **`TRL` / `OpenRLHF`** | Hugging Face 轻量后训练库与 Ray+vLLM 多机 RLHF 编排引擎 | `Dr. GRPO`/`DAPO` 插件、Rubric 生成式 RM 音频 RLHF | 中小集群快速消融（TRL）与 30B+ 生成式 RM 联合 RLHF（OpenRLHF） |
| **`Lhotse` + `NVIDIA NeMo`** | 工业级海量语音数据层（Shar、`DynamicCutSampler`）与 SALM 训练 | 百万小时动态分桶、断点续训、Megatron 扩展 | 超大规模 ASR/SpeechLM 数据流水线基石 |
| **`Amphion` / `CosyVoice`** | 语音/音乐生成、神经编解码器与 `Emilia-Pipe` 清洗工具链 | 野生音频六阶段清洗、流匹配 TTS、DiffRO 后训练 | 建设 TTS 语料库与可微 token 奖励对齐首选 |
| **`SLAM-LLM` / `ESPnet` / `LLaMA-Factory`** | 学术模块化 SpeechLM 套件与低门槛 YAML 单卡微调 | 编码器+适配器快速消融、单卡 LoRA/QLoRA/DPO | 中小算力科研复现与单卡音色原型验证 |

<a id="omni-mini-8b"></a>

> **🔧 Omni-Mini 零 GPU 贯通站 8b / 9（Day 12 进阶 · GRPO 组相对优势防零方差与 DuplexPO 关键窗掩码）**
> 承接 [站 8a](12_multimodal-sft-and-preference.md#omni-mini-8a)，配合浏览器 [Lab 05](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 观察全平局零方差坍塌与低温直通方差，动手实现总体标准差 `GRPO` 组优势与 `DuplexPO` 时间窗梯度手术（代码包 `ch10`）。
>
> - **一键核验参考解**：`python3 -m codes.chapters.ch10.chapter10_experiments --exercise E13-01` 与 `--exercise E13-05`
> - **零泄露动手填空**：补全 `codes/chapters/ch10/student/stubs.py` 中的 `todo_e10_11_grpo_group_advantage`（锁定 `ddof=0` 与 `k_3(\rho_{\mathrm{ref}})` 非负惩罚），运行 `--mode student --check-student`。
> - **下一站衔接**：模型训好对齐后，前往 [第 14 章 · 站 9a](14_streaming-serving-edge.md#omni-mini-9a) 核算帧移流式 `RTF` 与异构量化部署预算。

---

<a name="sec-13-4"></a>

## 13.4 失效边界、工程选型矩阵与 8 道零 GPU 动手练习（`E13-01` ～ `E13-08`）

<a name="sec-13-4-1"></a>

### 13.4.1 本章核心机制的一句话可证伪失效边界总账

把在线可验证强化学习、流匹配策略优化与全双工对齐推向大规模多卡集群前，请按以下五条可证伪判据逐一排查：

1. **GRPO 平局**。全平局时纯代理项梯度为零，总梯度还取决于 KL。
2. **代理奖励风险**。单看 WER 可能漏掉机械拖腔，还需真人盲听。
3. **稀疏 MoE 的比率尖峰与 GSPO 裁剪尺度**。检查路由变化是否引起单个 token 的比率突增。在上述长序列算例里，对比 $\varepsilon=0.2$ 和 $\varepsilon=4\times 10^{-4}$ 对应的整句比率，不能只看平均后的数值。
4. **低温与分布式训练**。低温时记录梯度方差和裁剪比例。在 ZeRO-3 下检查各卡是否都执行了相同的音频输出分支，防止通信顺序失配。
5. **纯 RLVR “答题机”陷阱与过噪流匹配 SDE**：在开放式多轮语音对话中只用封闭客观题 RLVR 施压会诱发“可验证奖励陷阱”，丧失韵律自然度与情感共鸣；在 Flow-GRPO 中将 SDE 扩散噪声调得过高则会破坏高频声学保真度。

<a name="sec-13-4-2"></a>

### 13.4.2 工程选型矩阵：在线音频强化学习、全双工对齐与分布式路线对照

| 业务场景与核心约束 | 推荐起点路线 | 关键配置与防失效要点 | 跨章与手册衔接 |
|---|---|---|---|
| **离散/连续流匹配 TTS 在线强化对齐** | 离散 token 选 **DiffRO**；连续流匹配选 **Flow-GRPO / DanceGRPO / DMOSpeech 2** | DiffRO 守 $T_g \in [0.5, 1.0]$；Flow-GRPO 控 SDE 噪声；抽检真实声码器防对抗 | 第 3 章 FSQ/RVQ；第 5 章 CFM；[附录 C §23.1](23_appendix-advanced-math.md#sec-23-1) |
| **稠密/MoE 声学推理与全双工交互 RL** | 稠密用 **GRPO / DAPO / Dr. GRPO**；MoE 用 **GSPO / SAPO / CISPO**；长思考配 **MGRD**；全双工配 **DuplexPO** | GSPO 裁剪 $\varepsilon \approx 4\times 10^{-4}$；DAPO 开动态过滤与 Clip-Higher；DuplexPO 锁 $W_i$ | 第 7 章倒置扩展；[第 9 章](09_full-duplex-dialogue.md) 全双工；[HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) |
| **开放式多轮自然语音对话后训练** | **三元混合后训练**：RLVR 守客观精度 + **Rubric 生成式 RM 音频 RLHF**（`Step-Audio-R1.5` / `StepAudio 2.5`） | 避开纯客观题“答题机”退化；以 `Audio MultiChallenge` 验收多轮对话连贯度 | [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) §2.6/§3.2；`TRL`/`OpenRLHF` |
| **掩码离散扩散音频模型偏好对齐** | **VRPO**（首创 `LLaDA 1.5`，音频落地 `DIFFA-2`） | 归口 [第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3) 与 [附录 C §23.2](23_appendix-advanced-math.md#sec-23-2)，不套用自回归精确似然假设 | [第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)；[附录 C §23.2](23_appendix-advanced-math.md#sec-23-2) |

<a name="sec-13-4-3"></a>

### 13.4.3 本章 8 道零 GPU 动手练习（`E13-01` ～ `E13-08`）

在仓库根目录执行以下命令，可在普通笔记本 CPU 上秒级复现本章全部 8 道在线强化学习、全双工对齐与多卡系统实验（共享冻结代码包 `codes/chapters/ch10`，同时支持新题号 `E13-01`～`E13-08` 与旧别名 `E10-11`～`E10-18`）；可视化交互调参请同步打开 **[浏览器互动 Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html)**，听感对照见 [`ch10/audio/MANIFEST.json`](../codes/chapters/ch10/audio/MANIFEST.json)：

```bash
.venv/bin/python -m codes.chapters.ch10.chapter10_experiments --exercise E13-01
```

全部 8 道练习按 **T3–T4 两阶难度路线图** 组织，与本章双轨阅读路径一一对应：

| 练习层级 | 题号范围 | 对应小节与模块 | 能力目标与先修定位 |
|---|---|---|---|
| **T3 机理实验** | `E13-01`～`E13-04` | §13.2（联动 Lab 5） | 诊断 GRPO 零方差坍塌、WER reward hacking、GSPO 抗 MoE 路由抖动与 DiffRO 温度权衡 |
| **T4 前沿与系统** | `E13-05`～`E13-08` | §13.3 `[★★ 进阶选读]` | 精通 DuplexPO 关键窗手术、MGRD 声学锚定、MoE ZeRO-2/3 显存总账与差异化学习率 |

> **学习建议**：先不展开答案，动手估算核心数字或改动参数预测结果，再依次展开 `💡 提示`、`🔑 关键一步` 与 `✅ 最终答案`，最后运行 `chapter10_experiments.py` 与 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 交叉核验。

<a id="e13-01"></a>

#### E13-01：`[T3 实验]` GRPO 组相对优势、Schulman KL 与零方差平局坍塌

考虑 4 条长度均为 3 token 的 GRPO 采样组，验证奖励 $\mathbf{r} = [1, 1, 0, 0]$，旧策略全为 $-2.0$，参考策略全为 $-2.05$，新策略偏移分别为 $[0.10, 0.05, 0]$、$[0.25, 0, 0]$、$[-0.10, 0, 0]$ 与 $[-0.30, 0, 0]$，取 $\varepsilon = 0.2$、$\beta_{\mathrm{KL}} = 0.04$。

请按式 `(13-5)` 核算组优势、目标函数、非负 Schulman KL 与裁剪占比，检验全平局 $[1, 1, 1, 1]$ 下的梯度，并用式 `(13-6)` 计算 $G = 8$ 在通过率 $p \in \{0.05, 0.50, 0.95\}$ 下的坍塌概率。

**动手改参数预测**：在 `grpo_zero_variance_collapse_sim()` 或 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 中将 $G$ 从 `8` 翻倍至 `16`，预测 $p = 0.95$ 时的零方差坍塌率会从 `66.34%` 降到多少。

<details>
<summary>💡 提示</summary>

1. **只数真正被截断的方向**：正优势（$\hat{A}_j > 0$）只在 $\rho > 1+\varepsilon$ 时触发上裁剪；负优势（$\hat{A}_j < 0$）只在 $\rho < 1-\varepsilon$ 时触发下裁剪。
2. **Schulman $k_3$ 比值方向**：注意式 `(13-5)` 中 $\rho_{\mathrm{ref}} = \pi_{\mathrm{ref}} / \pi_\theta = \exp(\ln\pi_{\mathrm{ref}} - \ln\pi_\theta)$，不是 $\pi_\theta / \pi_{\mathrm{ref}}$。

</details>

<details>
<summary>🔑 关键一步</summary>

奖励均值 $\mu_r = 0.5$、标准差 $\sigma_r = 0.5$，标准化得组相对优势 $\hat{\mathbf{A}} = [+1.0, +1.0, -1.0, -1.0]$。12 个 token 中，第 2 条首 token 比率 $e^{0.25} = 1.284 > 1.2$（正优势触发上裁剪），第 4 条首 token 比率 $e^{-0.30} = 0.741 < 0.8$（负优势触发下裁剪），裁剪占比精确为 $2 / 12 = 16.67\%$。

</details>

<details>
<summary>✅ 最终答案</summary>

式 (13-5) 给出 $J=0.053966$，样本平均 $k_3=0.008356$。换成全 1 奖励并固定原概率，纯代理项梯度范数为零。保留 KL 时，偏移 $d$ 处的负目标对当前对数概率的导数为 $(0.04/12)[1-\exp(-0.05-d)]$，12 项的二范数为 0.0014741571。这是逐 token 偏导，模型参数梯度还要乘相应雅可比。

对于 $G = 8$ 的伯努利任务，由式 `(13-6)` $P_{\mathrm{collapse}} = p^8 + (1 - p)^8$：当 $p = 0.05$ 或 $0.95$ 时坍塌率高达 $66.34\%$，而中等难度 $p = 0.50$ 时仅 $0.78\%$（2,000 次蒙特卡洛最大误差 $0.0256$）。

</details>

<a id="e13-02"></a>

#### E13-02：`[T3 实验]` 音频 RL 中的 WER 单指标 reward hacking 与韵律护栏

两组都从 $\boldsymbol{\theta}^{(0)}=(u_c,u_d)=(0.10,0)$ 出发，二次惩罚项的锚点始终固定为 $\boldsymbol{\theta}_0=(0.10,0)$。按式 `(13-7)` 算得初始 $\mathrm{WER}\approx17.73\%$。以学习率 $0.45$ 做 90 步梯度上升，每步同时更新清晰度与拖腔量。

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

<a id="e13-03"></a>

#### E13-03：`[T3 实验]` GSPO 序列级重要性比率对抗 MoE 专家路由抖动

在稀疏 MoE 语音模型中，微小权重更新即可引起个别 token 的路由翻转。先对 2 条 4 token 手算例比较式 `(13-8)`～`(13-9)` 的 token 级与序列级比率：对数概率偏移为 $[+1.20, -1.20, 0.0002, 0.0002]$ 与 $[-0.90, +0.90, -0.0002, -0.0002]$。

再在 40 批蒙特卡洛上对比两者方差与误裁剪率：每批 $G = 8, L = 128$、10% token 路由翻转，GRPO 裁剪 $\varepsilon = 0.2$、GSPO 裁剪 $\varepsilon = 4 \times 10^{-4}$。

**动手改参数预测**：在 `simulate_moe_routing_jitter_compare()` 或 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 中将序列长 $L$ 从 `128` 增至四倍，即 `512`，按中心极限定理预测 GSPO 序列比率标准差将额外再压低多少倍（提示：$\sqrt{4} = 2\times$）。 Python 取 `seq_len=512`、种子 2026，标准差由 0.029723 降至 0.014817。独立抖动下近似减半。

<details>
<summary>💡 提示</summary>

1. **先平均再取指数**：GSPO 的几何均值 $s_j = \exp(\frac{1}{|y_j|}\sum \Delta \ln \pi_t)$，先在 log 空间求算术平均（正负跳变抵消），最后才求 `exp`。
2. **按长度核对裁剪宽度**。将序列裁剪端点取 $L$ 次幂，再比较整句比率。§13.2.2 的 $L=500$ 示例使用 $10^{-4}$ 量级，换长度后应重新核算。

</details>

<details>
<summary>🔑 关键一步</summary>

手算例中，第 1 token 专家翻转令 token 级比率飙升至 $e^{1.20} = 3.3201$，远超裁剪上限；而 GSPO 取整句几何平均，正负翻转尖峰在序列对数和内彼此抵消，序列比率稳居 $e^{(1.20 - 1.20 + 0.0004)/4} = 1.0001$。

</details>

<details>
<summary>✅ 最终答案</summary>

在 128 token 稀疏 MoE 独立路由翻跳蒙特卡洛仿真中，序列几何平均遵循中心极限定理的 $1/\sqrt{L}$ 标度律（参见附录 C §23.1.5 式 `(23-12)`）：

- **GRPO（token 级比率）**：比率标准差达 $0.9761$，极端 token 尖峰冲至 $63.69$，平均 $4.31\%$ 的 token 触发裁剪，句内权重极度失衡。
- **GSPO**。本次模拟的序列比率标准差为 0.029723，约为逐 token 标准差的 $1/32.8$，最大值为 1.120405。取 $\varepsilon_{\mathrm{GSPO}}=4\times10^{-4}$ 时，55.94% 的序列触发裁剪。裁剪发生在代理目标中，原始比率仍可超出这一范围。

</details>

<a id="e13-04"></a>

#### E13-04：`[T3 实验]` DiffRO 直通 Gumbel-Softmax 解析梯度与温度权衡

在词表大小 $V = 6$、冻结多任务奖励嵌入维数 $D = 4$ 的 DiffRO 算例（式 `(13-10)`～`(13-11)`，$\beta_{\mathrm{KL}} = 0.1$）上，先检验 $T_g = 0.8$ 时软分支解析雅可比梯度与有限差分的精度；再固定 350 次蒙特卡洛抽样，对比 REINFORCE（基准方差 $0.51733$）与 $T_g \in \{0.1, 0.3, 0.5, 1.0, 2.0, 4.0\}$ 六档温度下软分支与直通（ST）估计器各自的方差压缩比、直通偏差与梯度余弦。

**动手改参数预测**：在 `diffro_temperature_bias_variance()` 或 [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 中将 $T_g$ 降到 `0.05`，预测 ST 梯度方差相对 REINFORCE 会恶化到多少倍。 沿用本题输入，单独传入 `temps=(0.05,)`，种子 2026，350 次抽样。Python 得 21.37021 / 0.51733，约 41.31 倍。浏览器用自身抽样比较趋势。

<details>
<summary>💡 提示</summary>

1. **严防把 Soft 当成 ST**：直通估计器（ST）前向是硬独热采样、反向借软雅可比，其噪声比纯软松弛更高（$T_g = 1.0$ 时 ST 为 `1.31×`，纯软为 `5.11×`）。
2. **低温时先看分差**。若近乎平局的概率与 $T_g$ 成正比，梯度平方中的 $1/T_g^2$ 还要乘以这个概率。见 §13.2.3 的二元例。对六项词表请直接估计方差。

</details>

<details>
<summary>🔑 关键一步</summary>

在 $T_g = 0.8$ 下，软分支解析雅可比梯度与中心有限差分的最大绝对误差为 $1.03 \times 10^{-10}$，证实反传链路严格正确。六档完整扫描表见正文 §13.2.3（对应图 57），三大关键温区锚点为：$T_g = 0.1$ 过冷爆发（软 `5.70` / ST `12.08`，相对 REINFORCE 跌至 `0.04×`）；$T_g = 0.3$ 有限样本偏差最低谷（`0.10326`，余弦 `0.9821`）；$T_g = 1.0$ 甜蜜点处软分支 `0.10128` 降噪 `5.11×`，ST `0.39613` 降噪 `1.31×`，偏差 `0.24030`、余弦 `0.9707`。

</details>

<details>
<summary>✅ 最终答案</summary>

在这组样本中，$T_g=0.1$ 时软分支与直通估计器的方差分别为 5.70 和 12.08。以 REINFORCE 方差为分子，$T_g=1.0$ 时两种估计器的方差缩减倍数分别为 5.11 和 1.31，直通梯度与参考梯度的余弦为 0.9707。升到 $T_g=2.0$ 时，直通分支的缩减倍数增至 5.95，余弦降至 0.9558。

</details>

<a id="e13-05"></a>

#### E13-05：`[T4 前沿]` ★ DuplexPO 关键窗口 FCDR 零语义泄漏与帕累托前沿

针对 4 条 10 token 全双工轨迹，仅 token 索引 $\{2, 3, 4\}$ 属于动态关键窗口 $W_i$，其余均为语义内容 token。起音帧误差为 $[0, 1, 3, 6]$、打断拖尾为 $[0, 1, 4, 8]$、多余喋喋不休为 $[0, 0, 1, 2]$，事件掩码 $(1, 0, 1)$，权重 $(1.0, 0.8, 0.5, 0.25)$，衰减系数 $0.35$。按式 `(13-12)`～`(13-13)` 核算四条轨迹的 FCDR 奖励、裁剪优势、窗口外语义梯度泄漏与窗口内梯度范数，并比较 50 步下朴素全局 RL 与 DuplexPO 的退让率-推理保留帕累托终点。

**动手改参数预测**。用 `semantic_eval_mask` 固定每条原窗外的 7 个语义位置，仅将训练窗口扩至全部 10 位。预测代理项的最大绝对偏导。

<details>
<summary>💡 提示</summary>

1. **开关 $m_{\mathrm{bc}} = 0$**：本题事件掩码为 `(1, 0, 1)`，故中间的回馈项 $R_{\mathrm{bc}}$ 乘零不生效，仅累加起音项、拖尾项与正则项。
2. **代理项梯度**。式 (13-13) 中窗口外的位置不进入代理项求和。所有比率在 [0.9067, 1.0720] 内，未触发宽度 0.2 的裁剪。四条轨迹窗内比率平方和依次为 3.01448143、2.93245955、2.87646581、2.90214127。原窗外最大比率依次为 1.04345382、1.06506640、1.04276351、1.00527856。

</details>

<details>
<summary>🔑 关键一步</summary>

将起音项 $e^{-0.35 |e|}$、拖尾项 $-0.5 n_{\mathrm{tail}}$ 与喋喋项 $-0.25 c$ 逐项代入式 `(13-12)`，四条轨迹的 FCDR 得分依次为 $[1.0000, 0.2047, -1.9001, -4.3775]$，标准化裁剪优势为 $[+1.0881, +0.7066, -0.3031, -1.4916]$。

</details>

<details>
<summary>✅ 最终答案</summary>

记提示中的四个平方和为 $S_k$，四个最大比率为 $M_k$。用未舍入优势和 $G T=4\times10=40$，窗内梯度范数为 $\sqrt{\sum_k A_k^2 S_k}/40\approx0.085712$。原窗外 28 个位置的代理项偏导为零。扩大训练窗后，这些位置的最大绝对偏导为 $\max_k |A_k|M_k/40\approx0.037487$。若随训练窗重算补集，则没有可评估的位置，程序返回 `None`。

以下 50 步是独立教学模拟，初始退让率为 76.0%，推理保留分为 78.5%。图 58 另画示意轨迹，初始推理保留分为 78.4%。

- **朴素全局双工 RL**：退让率升至 $97.09\%$，但无差别更新把语义推理拖跌至 $69.08\%$。
- **DuplexPO 关键窗口解耦**：退让率进一步跃至 **$99.38\%$**，同时语义推理稳守 **$78.12\%$**，净挽回 **$+9.04$ 个百分点**的推理能力。

</details>

<a id="e13-06"></a>

#### E13-06：`[T4 前沿]` ★ MGRD 声学锚定拒绝筛选与文本捷径优势压制

在音频长思考推理任务中，模型采样出 8 条轨迹：5 条答案正确且格式合规，其中前 3 条真实声学锚定度为 $0.92, 0.85, 0.78$，后 2 条靠文本捷径蒙对、锚定度仅 $0.22, 0.18$；其余 3 条答错（锚定度 $0.60, 0.30, 0.15$，末条格式亦错）。按式 `(13-14)` 取 $\theta_g = 0.65$、$\lambda_g = 0.60$、$\lambda_{\mathrm{fmt}} = 0.20$，比较朴素准确率筛选与 MGRD 的保留数、均锚定度与优势分。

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

<a id="e13-07"></a>

#### E13-07：`[T4 系统]` ★ 7B 稠密与 30B-A3B MoE 的 BF16 分布式显存总账

按式 `(13-15)` 的 BF16 + FP32 AdamW 显存会计准则（权重 2 B、梯度 2 B、FP32 主权重与动量方差 12 B，共 16 B/参数），在序列长度 $S = 8192$、batch size $B = 1$ 且开启激活重计算条件下，核算下列五种拓扑的单卡显存（二进制 `GiB`）及 7B 静态十进制地板：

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

按式 `(13-15)`（五档对照见正文 §13.3.4 总表），7B 全参静态存储为 $7 \times 10^9 \times 16 = 112.0\ \mathrm{GB}$（折合 $104.31\ \mathrm{GiB}$），加 8K 激活 $3.06\ \mathrm{GiB}$ 得 1 卡 ZeRO-0 总计 $107.37\ \mathrm{GiB}$；4 卡 ZeRO-2 与 ZeRO-3 分别降至 $35.86 + 3.06 = 38.92\ \mathrm{GiB}$ 与 $26.08 + 3.06 = 29.14\ \mathrm{GiB}$。

1.5% LoRA 按 $(2 + 14\times 0.015)N_{\mathrm{loc}}$ 算得 $14.41 + 3.06 = 17.47\ \mathrm{GiB}$；30B-A3B MoE 单卡 $N_{\mathrm{loc}} = 10.2\mathrm{B}$，在 $P_{\mathrm{DP}}=2$ 下取 `9 B`/参得 $85.50 + 2.03 = 87.53\ \mathrm{GiB}$。

</details>

<details>
<summary>✅ 最终答案</summary>

注：该简化公式将非专家梯度与优化器状态同样按 $P_{\mathrm{DP}} = N_{\mathrm{GPU}} / P_{\mathrm{EP}} = 2$ 切分；若工程实现跨全 8 卡切分非专家副本，还可额外节省约 $17.6\ \mathrm{GiB}$。

</details>

<a id="e13-08"></a>

#### E13-08：`[T4 系统]` ★ 跨模态差异化学习率与全局梯度范数裁剪稳定分析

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

- **多卡在线 RL 与分布式实战**：完整 `ms-swift` / `verl-omni` / `TRL` / `OpenRLHF` 多卡配置见 **[HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)**；无偏 $k_3$ KL 估计量、GSPO 几何方差压缩与离散扩散 VRPO 严格证明归口 **[附录 C §23.1～§23.2](23_appendix-advanced-math.md#sec-23-1)** 与 **[第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)**。
- **下一章导航**：至此，第四部分已完整打通从百万小时数据预训练（第 11 章）、多模态防遗忘 SFT 与离线偏好（第 12 章）到在线强化学习与全双工对齐（第 13 章）的后训练全链路。下一章我们将正式开启第五部分生产部署与验收篇，进入 **[第 14 章：流式推理引擎、少步蒸馏、异构量化与端侧部署](14_streaming-serving-edge.md)**，把训练好的几十亿参数全模态模型塞进紧致显存并跑出百毫秒级高并发服务。

---

## 原始资料与延伸阅读

1. **在线策略优化（GRPO / GSPO / DAPO / Dr. GRPO / SAPO / CISPO）、流匹配 RL 与 DiffRO**：Shao, Z. et al. (2024), *DeepSeekMath / GRPO* ([arXiv:2402.03300](https://arxiv.org/abs/2402.03300)); Li, Y. A. et al. (2024/2025), *DMOSpeech & DMOSpeech 2* ([arXiv:2410.11097](https://arxiv.org/abs/2410.11097), [arXiv:2507.14988](https://arxiv.org/abs/2507.14988)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Zhao, J. et al. (2025), *R1-Omni* ([arXiv:2503.05379](https://arxiv.org/abs/2503.05379)); Li, G. et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Yu, Q. et al. (2025), *DAPO* ([arXiv:2503.14476](https://arxiv.org/abs/2503.14476)); Liu, Z. et al. (2025), *Dr. GRPO* ([arXiv:2503.20783](https://arxiv.org/abs/2503.20783)); Sun, X. et al. (2025), *F5R-TTS* ([arXiv:2504.02407](https://arxiv.org/abs/2504.02407)); Wen, C. et al. (2025), *SARI* ([arXiv:2504.15900](https://arxiv.org/abs/2504.15900)); Xing, Z. et al. (2025), *EchoInk-R1* ([arXiv:2505.04623](https://arxiv.org/abs/2505.04623)); Liu, J. et al. (2025), *Flow-GRPO* ([arXiv:2505.05470](https://arxiv.org/abs/2505.05470)); Xue, Z. et al. (2025), *DanceGRPO* ([arXiv:2505.07818](https://arxiv.org/abs/2505.07818)); Du, Z. et al. (2025), *CosyVoice 3* ([arXiv:2505.17589](https://arxiv.org/abs/2505.17589)); MiniMax (2025), *MiniMax-M1 / CISPO* ([arXiv:2506.13585](https://arxiv.org/abs/2506.13585)); Gao, C., Du, Z. & Zhang, S. (2025), *DiffRO* ([arXiv:2507.05911](https://arxiv.org/abs/2507.05911)); Zheng, C. et al. (2025), *GSPO* ([arXiv:2507.18071](https://arxiv.org/abs/2507.18071)); Wu, S. et al. (2025), *Audio-Thinker* ([arXiv:2508.08039](https://arxiv.org/abs/2508.08039)); Gao, C. et al. (2025), *SAPO* ([arXiv:2511.20347](https://arxiv.org/abs/2511.20347)); Labiausse, T. et al. (2026), *Hibiki-Zero* ([arXiv:2602.11072](https://arxiv.org/abs/2602.11072)); Yu, F. et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831)); Jeong, J. et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)); 离线偏好对照基线 Ethayarajh, K. et al. (2024), *KTO* ([arXiv:2402.01306](https://arxiv.org/abs/2402.01306)), Meng, Y. et al. (2024), *SimPO* ([arXiv:2405.14734](https://arxiv.org/abs/2405.14734)) & Kotoge, R. et al. (2025), *TKTO* ([arXiv:2510.05799](https://arxiv.org/abs/2510.05799))。
2. **全双工对话 RL、声学锚定蒸馏、2026 后 RLVR 音频 RLHF 与离散扩散 VRPO**：Rouditchenko, A. et al. (2025), *Omni-R1* ([arXiv:2505.09439](https://arxiv.org/abs/2505.09439)); Ji, S. et al. (2025), *WavReward* ([arXiv:2505.09558](https://arxiv.org/abs/2505.09558)); Zhu, F. et al. (2025), *LLaDA 1.5: Variance-Reduced Preference Optimization (VRPO)* ([arXiv:2505.19223](https://arxiv.org/abs/2505.19223)); Chen, C. et al. (2025), *ORISE* (COLM 2025, OpenReview); Tian, F. et al. (2025), *Step-Audio-R1 & MGRD* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Gosai, A. et al. (2025), *Audio MultiChallenge* ([arXiv:2512.14865](https://arxiv.org/abs/2512.14865)); Zhou, J. et al. (2026), *DIFFA-2*（采用 VRPO，推导归口第 17 章 §17.3，[arXiv:2601.23161](https://arxiv.org/abs/2601.23161)）; *Dual-Axis Generative Reward Model* ([arXiv:2604.14920](https://arxiv.org/abs/2604.14920)); Zhang, Y. et al. (2026), *Step-Audio-R1.5 Technical Report* ([arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin, B. et al. (2026), *StepAudio 2.5 Technical Report* ([arXiv:2605.23463](https://arxiv.org/abs/2605.23463)); Ohashi, A. et al. (2026), *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models* ([arXiv:2606.11167](https://arxiv.org/abs/2606.11167)); Li, Y. et al. (2026), *DuplexPO* ([arXiv:2607.07148](https://arxiv.org/abs/2607.07148))。
