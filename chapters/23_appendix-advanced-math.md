# 附录 C · 关卡 3 进阶数学工具箱（按需查阅）

🌐 **简体中文** ｜ [English](../chapters_en/23_appendix-advanced-math.md)

> **实战手册与互动实验联动**：参照 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 了解 `verl-omni` 与 `ms-swift` 分布式 GRPO/GSPO 配方，在 [HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md) 查阅 `appendix_c` 零 GPU 验证套件；同时用 [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html) 验证流匹配 ODE 轨迹界，[Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 诊断 GRPO 零方差坍缩与 DiffRO，以及 [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html) 演练 Hessian 混合精度量化与三维 FOA 有源声强指南针。

第 0 章的关卡 1A 与 1B 介绍信号采样、时频变换、注意力与位置编码。第 3～6 章在关卡 2a 与 2b 进一步展开神经量化、CTC 对齐和最优传输流匹配，支撑第 1～16 章的主线学习。但在深入第 12～13 章的偏好微调与音频强化学习、第 14 章的异构混合精度量化、第 15 章的分布评测距离、第 18 章的空间全景声旋转、第 17 章的吸收态离散扩散以及第 9～10 章的排队论尾延迟与轮次风险模型时，读者常需看透核心定理背后的零跳步证明与方差边界。

本附录的六个专题构成关卡 3 的进阶数学工具箱。首遍可先读主线章节，需要推导或修改目标函数时再回到对应小节。每节从直觉和手算例出发，展开证明，再用 E23-01～E23-06 检查成立条件和退化边界。

运行 [证明核验程序](../codes/chapters/appendix_c/verify_gate3.py) 时，第一节可用 `--exercise 22.1` 选取。`--exercise E23-01` 和 `--exercise P22-01` 也会运行同一项。

> **关卡 3 按需调阅索引**：§23.1 服务[第 12 章](12_multimodal-sft-and-preference.md)与[第 13 章](13_audio-reinforcement-learning.md)偏好对齐及音频强化学习；§23.2 服务[第 17 章](17_continuous-and-diffusion-audio-lm.md)吸收态离散扩散与 VRPO；§23.3 服务[第 7 章](07_audio-understanding-reasoning.md)、[第 8 章](08_music-sfx-av-generation.md)与[第 15 章](15_evaluation-benchmarks-selection.md)的 InfoNCE 互信息与 PSD 安全 FAD；§23.4 服务[第 18 章](18_spatial-array-enhancement-bridge.md)一阶全景声与 $\mathrm{SO}(3)$ 旋转桥接；§23.5 服务[第 9 章](09_full-duplex-dialogue.md)与[第 10 章](10_voice-agent-engineering.md)的排队尾延迟与连续时间马尔可夫轮次模型；§23.6 服务[第 14 章](14_streaming-serving-edge.md)的二阶海森量化灵敏度与最优位宽分配。全部公式严格遵守[附录 A](21_appendix-symbols-math.md)全局符号规范 `N1`～`N8`。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| PPO 不对称截断、DPO 闭式配分相消与直通 Gumbel-Softmax（[§23.1](#sec-23-1)） | 式 (23-1) ～ 式 (23-14) | 图 85 | [`E23-01`](#e23-01) |
| 吸收态掩码连续时间离散扩散 ELBO 奇点相消与 VRPO 方差界（[§23.2](#sec-23-2)） | 式 (23-15) ～ 式 (23-23) | — | [`E23-02`](#e23-02) |
| InfoNCE 互信息对数天花板、PSD 安全 FAD 与 FOA 旋转等变（[§23.3](#sec-23-3)、[§23.4](#sec-23-4)） | 式 (23-24) ～ 式 (23-44) | — | [`E23-03`](#e23-03)、[`E23-04`](#e23-04) |
| Kingman/P-K 排队尾延迟、CTMC 轮次生成元与海森迹 KKT 位宽律（[§23.5](#sec-23-5)、[§23.6](#sec-23-6)、[§23.7](#sec-23-7)） | 式 (23-45) ～ 式 (23-60) | 图 86、图 87、图 142 | [`E23-05`](#e23-05)、[`E23-06`](#e23-06) |

---

<a name="sec-23-1"></a>

## 23.1 音频强化学习、偏好对齐与直通 Gumbel-Softmax 推导

本节为[第 12 章](12_multimodal-sft-and-preference.md)及第 4、5、7、9 章的强化学习接口提供完整的测度论期望、信任域截断梯度、变分最优策略、无偏 KL 估计量、序列级重要性方差压缩以及可微离散采样梯度证明。

<a name="sec-23-1-1"></a>

### 23.1.1 物理与信息论直觉及极小手算玩具例

语音与全模态模型后训练要解决的核心矛盾十分清晰：离散音频 token 的采样操作不可微，而听感自然度、可验证声学推理答案或全双工打断退让时机往往只有整句生成完毕后才能评出标量奖励 $r(x,y)$。

策略梯度家族（REINFORCE、PPO、GRPO 与 GSPO）把对离散样本求导改写为对采样对数似然的加权求导，再借助基线相减、信任域截断、组内归一化或序列级几何均值压制方差。离线偏好家族（DPO 与 SimPO）借助变分吉布斯最优解直接消去难以计算的配分函数；而 DiffRO 则利用 Gumbel-Softmax 连续松弛把冻结多任务奖励器的解析梯度直接反传至离散 token 对数几率。

先通过三组可纸笔复算的微型算例建立数值锚点（后两组严格对应 `verify_gate3.py` §23.1）：

1. **二动作极简真手算最优基线（30 秒验算）**：设策略概率 $\boldsymbol{\pi} = [0.8, 0.2]^\top$、奖励 $\mathbf{r} = [2, 1]^\top$。由 Softmax 得分向量 $\mathbf{s}(a) = \mathbf{e}_a - \boldsymbol{\pi}$，常见动作 1 的得分 $\mathbf{s}(1) = [0.2, -0.2]^\top$（$\|\mathbf{s}(1)\|_2^2 = 0.08$），而稀有动作 2 的得分 $\mathbf{s}(2) = [-0.8, 0.8]^\top$（$\|\mathbf{s}(2)\|_2^2 = 1.28$，平方杠杆大 `16×`），真实梯度 $\nabla J = [0.16, -0.16]^\top$。无基线（$b=0$）时迹方差为 **`0.4608`**；减均值基线 $b_{\mathrm{mean}} = 1.8$ 后降至 **`0.1152`**（缩小 `4×`）；取式 `(23-3)` 的得分范数加权基线 $b^* = \frac{0.8\cdot 2\cdot 0.08 + 0.2\cdot 1\cdot 1.28}{0.8\cdot 0.08 + 0.2\cdot 1.28} = \mathbf{1.2}$ 后，两条采样估计 $(2-1.2)[0.2,-0.2]^\top$ 与 $(1-1.2)[-0.8,0.8]^\top$ 均恰好等于真实梯度 $[0.16,-0.16]^\top$，方差直接清零至 **`0.0`**！
2. **四动作最优基线减方差脚本锚点**：设四离散动作对数几率为 $\mathbf{z} = [0.6, -0.2, 0.1, -0.5]^\top$（对应概率 $[0.4186, 0.1881, 0.2539, 0.1394]^\top$），奖励 $\mathbf{r} = [1.2, 0.2, 0.8, -0.3]^\top$。无基线（$b=0$）时迹方差为 **`0.350569`**；减均值基线 $b_{\mathrm{mean}} = 0.7013$ 后腰斩至 **`0.162314`**；改用最优常数基线 $b^* = 0.5409$ 后进一步压低至 **`0.144164`**，且任意常数基线的期望偏置均为机器零 **`8.33e-17`**。
3. **DPO 配分函数精确相消手算**：取逆温 $\beta_{\mathrm{DPO}} = 0.25$、参考策略 $\pi_{\mathrm{ref}} = \operatorname{softmax}([0.2, 0.5, -0.3, 0.1])$，显式构造吉布斯最优策略 $\pi^*(y) = \pi_{\mathrm{ref}}(y)\exp(r(y)/\beta_{\mathrm{DPO}})/Z$。对胜负对 $(y_w=0, y_l=3)$ 计算隐式奖励差 $\beta_{\mathrm{DPO}}\ln\frac{\pi^*(0)}{\pi_{\mathrm{ref}}(0)} - \beta_{\mathrm{DPO}}\ln\frac{\pi^*(3)}{\pi_{\mathrm{ref}}(3)}$，结果精确等于真实奖励差 $1.2 - (-0.3) = 1.5$，绝对误差仅 **`2.22e-16`**。

<a name="sec-23-1-2"></a>

### 23.1.2 REINFORCE 得分函数梯度与方差最优基线定理

设参数化策略 $\pi_\theta(y\mid x) > 0$ 对 $\theta$ 连续可微，且输出支撑有限或满足控制收敛条件，从而 $\nabla_\theta$ 与 $\sum_y$ 可交换且 $\nabla_\theta\ln\pi_\theta$ 处处有定义。优化目标为最大化期望奖励 $J(\theta) = \mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r(x,y)]$。利用对数导数恒等式 $\nabla_\theta \pi_\theta(y\mid x) = \pi_\theta(y\mid x)\nabla_\theta \ln\pi_\theta(y\mid x)$ 逐步展开：

$$\begin{aligned}
\nabla_\theta J(\theta)
&= \nabla_\theta \sum_{y} \pi_\theta(y\mid x)\, r(x,y)
= \sum_{y} r(x,y)\,\nabla_\theta \pi_\theta(y\mid x) \\
&= \sum_{y} \pi_\theta(y\mid x)\, r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)
= \mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right].
\end{aligned} \tag{23-1}$$

为压低蒙特卡洛估计方差，引入任意不依赖于采样输出 $y$ 的基线函数 $b(x)$。下面检验减基线项的数学期望：

$$\mathbb{E}_{y\sim\pi_\theta}\!\left[b(x)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right] = b(x)\sum_{y} \nabla_\theta \pi_\theta(y\mid x) = b(x)\,\nabla_\theta \!\left(\sum_{y}\pi_\theta(y\mid x)\right) = b(x)\,\nabla_\theta(1) = \mathbf{0} \tag{23-2}$$

记单轨迹得分向量 $\mathbf{s}_\theta(y) = \nabla_\theta \ln\pi_\theta(y\mid x)$，由式 `(23-2)` 可知估计量 $\hat{\mathbf{g}}_b = (r(x,y) - b(x))\,\mathbf{s}_\theta(y)$ 对一切 $b(x)$ 严格无偏。因均值 $\nabla_\theta J$ 与 $b$ 无关，展开迹方差有：

$$\operatorname{Tr}(\operatorname{Cov}(\hat{\mathbf{g}}_b)) = \mathbb{E}\!\left[\|\hat{\mathbf{g}}_b - \nabla_\theta J\|_2^2\right] = \mathbb{E}\!\left[\|\hat{\mathbf{g}}_b\|_2^2\right] - \|\nabla_\theta J\|_2^2,$$

假定首项有限且 $0<\mathbb{E}[\|\mathbf{s}_\theta\|_2^2]<\infty$。若得分向量几乎处处为零，则任意常数基线都给出同一方差。排除这一退化情形后，对首项 $\mathbb{E}[(r - b)^2 \|\mathbf{s}_\theta\|_2^2]$ 关于标量 $b$ 求一阶驻点条件：

$$\begin{aligned}
\frac{\partial}{\partial b}\mathbb{E}\!\left[(r - b)^2 \|\mathbf{s}_\theta\|_2^2\right]
&= -2\,\mathbb{E}\!\left[(r - b)\|\mathbf{s}_\theta\|_2^2\right] = 0 \\
\Longrightarrow\quad b^*(x) &= \frac{\mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]}{\mathbb{E}_{y\sim\pi_\theta}\!\left[\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]}.
\end{aligned} \tag{23-3}$$

二阶导数为 $2\,\mathbb{E}[\|\mathbf{s}_\theta\|_2^2] > 0$，因此 $b^*(x)$ 唯一确定全局最小方差。几何直觉上，低概率稀有动作的得分向量更长、梯度杠杆更大，最容易拉爆方差，故 $b^*$ 按 $\|\mathbf{s}_\theta\|_2^2$ 加权并优先向稀有动作的奖励靠拢（正如 §23.1.1 二动作算例中 $b^*=1.2$ 向 $r_2=1$ 靠拢）。当得分范数与奖励近似独立时，$b^*(x)$ 简化为条件均值基线 $V(x) = \mathbb{E}[r(x,y)]$，这正是价值网络基线与 GRPO 组均值基线的理论源头。

<a name="sec-23-1-3"></a>

### 23.1.3 PPO 信任域截断代理目标与分片梯度分析

在在线多步更新中，采样来自旧策略 $\pi_{\mathrm{old}}$，而优化对象是当前策略 $\pi_\theta$。利用重要性采样恒等式，新策略相对旧策略的优势期望可写为 $\mathbb{E}_{y\sim\pi_{\mathrm{old}}}[\rho(\theta)\hat{A}]$，其中 token 比率 $\rho_t(\theta) = \pi_\theta(y_t\mid x,y_{<t})/\pi_{\mathrm{old}}(y_t\mid x,y_{<t})$。

若不限制 $\rho_t(\theta)$ 的偏离幅度，单批极端样本会把策略推离旧分布并引发崩溃。PPO 引入对称截断参数 $\varepsilon_{\mathrm{clip}} \in (0, 1)$ 构造悲观下界代理目标：

$$L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_{t}\!\left[\min\!\Big(\rho_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\!\bigl(\rho_t(\theta),\, 1-\varepsilon_{\mathrm{clip}},\, 1+\varepsilon_{\mathrm{clip}}\bigr)\hat{A}_t\Big)\right] \tag{23-4}$$

先由链式法则算出比率导数 $\nabla_\theta \rho_t(\theta) = \frac{\nabla_\theta \pi_\theta}{\pi_{\mathrm{old}}} = \rho_t(\theta)\,\nabla_\theta \ln\pi_\theta(y_t\mid x, y_{<t})$，再按 $\hat{A}_t$ 正负号与 $\rho_t$ 所在三区间展开 `2×3` 真值对照表，看清 $\min(\rho_t \hat{A}_t,\, \operatorname{clip}(\rho_t)\hat{A}_t)$ 究竟在哪些格子里胜出：

| 优势符号 | 左侧 $\rho_t < 1 - \varepsilon_{\mathrm{clip}}$ | 信任域内 $1 - \varepsilon_{\mathrm{clip}} \le \rho_t \le 1 + \varepsilon_{\mathrm{clip}}$ | 右侧 $\rho_t > 1 + \varepsilon_{\mathrm{clip}}$ |
|---|---|---|---|
| **正优势 $\hat{A}_t > 0$（好动作）** | $\rho_t\hat{A}_t$ 更小 $\Rightarrow$ **保留梯度**（纠偏拉回） | 两项相等 $\Rightarrow$ **保留梯度** | $(1+\varepsilon_{\mathrm{clip}})\hat{A}_t$ 封顶 $\Rightarrow$ **锁死为 $\mathbf{0}$** |
| **负优势 $\hat{A}_t < 0$（差动作）** | $(1-\varepsilon_{\mathrm{clip}})\hat{A}_t$ 封顶 $\Rightarrow$ **锁死为 $\mathbf{0}$** | 两项相等 $\Rightarrow$ **保留梯度** | $\rho_t\hat{A}_t$ 更小（更负）$\Rightarrow$ **保留梯度**（强力压回） |

在目标函数的折点，左右导数不同。表中和下式均约定在折点取区间内侧的导数，只有越过对应端点才把该项梯度置零：

$$\nabla_\theta L_t^{\mathrm{CLIP}}(\theta) = \begin{cases}
\mathbf{0}, & \hat{A}_t > 0 \ \text{and}\ \rho_t(\theta) > 1 + \varepsilon_{\mathrm{clip}}, \\
\mathbf{0}, & \hat{A}_t < 0 \ \text{and}\ \rho_t(\theta) < 1 - \varepsilon_{\mathrm{clip}}, \\
\rho_t(\theta)\,\hat{A}_t\,\nabla_\theta \ln\pi_\theta(y_t\mid x, y_{<t}), & \text{otherwise}.
\end{cases} \tag{23-5}$$

物理含义一目了然：当某动作表现好（$\hat{A}_t > 0$）且概率超过旧策略的 $1 + \varepsilon_{\mathrm{clip}}$ 倍时，停止继续拉高；若新旧概率比反而降至 $1 - \varepsilon_{\mathrm{clip}}$ 以下，则不截断梯度，允许强力纠偏。退化检查：在首个同策略步（$\pi_\theta = \pi_{\mathrm{old}}$）恒有 $\rho_t = 1$，式 `(23-5)` 精确退化为带基线的标准策略梯度。

<a name="sec-23-1-4"></a>

### 23.1.4 KL 正则最优策略、DPO 配分函数消元与 SimPO 长度归一化

离线音频偏好对齐希望在最大化隐含奖励的同时将策略锚定在参考模型 $\pi_{\mathrm{ref}}$ 附近，对应带 KL 惩罚的变分目标：

$$\max_{\pi} \; \mathbb{E}_{y\sim\pi(\cdot\mid x)}[r(x,y)] - \beta_{\mathrm{DPO}}\, D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right) \tag{23-6}$$

限定 $\pi \ll \pi_{\mathrm{ref}}$ 且配分函数 $Z(x) = \sum_{y}\pi_{\mathrm{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta_{\mathrm{DPO}}}\right) < \infty$，构造吉布斯分布 $\pi^*(y\mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta_{\mathrm{DPO}}}\right)$。将目标乘以 $-1/\beta_{\mathrm{DPO}}$ 并配凑对数比值：

$$\begin{aligned}
\mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} - \frac{r(x,y)}{\beta_{\mathrm{DPO}}}\right]
&= \mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}}) / Z(x)} - \ln Z(x)\right] \\
&= D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi^*(\cdot\mid x)\right) - \ln Z(x).
\end{aligned} \tag{23-7}$$

因为 $\ln Z(x)$ 与待优化分布 $\pi$ 无关，且利用基本不等式 $\ln u \le u - 1$ 可证吉布斯不等式 $D_{\mathrm{KL}}(\pi\|\pi^*) = -\mathbb{E}_\pi[\ln(\pi^*/\pi)] \ge -\mathbb{E}_\pi[\pi^*/\pi - 1] = 0$，极小值唯一在 $\pi \equiv \pi^*$ 处取得。两边取对数反解出策略隐含的奖励表达式：

$$r(x,y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x) \tag{23-8}$$

在 Bradley–Terry 偏好模型设定准确且参数族可实现 $\pi^* \in \{\pi_\theta\}$ 的前提下，把式 `(23-8)` 代入胜负概率 $P(y_w \succ y_l \mid x) = \sigma(r(x,y_w) - r(x,y_l))$ 并以 $\pi_\theta$ 参数化 $\pi^*$，只依赖提示 $x$ 的配分项 $\beta_{\mathrm{DPO}}\ln Z(x)$ 在相减中精确消去。

记偏好边际 $m_\theta = \beta_{\mathrm{DPO}}\!\left(\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)$。

因参考策略冻结（$\nabla_\theta \ln\pi_{\mathrm{ref}} = \mathbf{0}$），且对损失 $\mathcal{L}_{\mathrm{DPO}} = -\ln\sigma(m_\theta) = \ln(1 + e^{-m_\theta})$ 求导得 $\frac{\mathrm{d}}{\mathrm{d}m}\ln(1 + e^{-m}) = \frac{-e^{-m}}{1 + e^{-m}} = -\sigma(-m)$，从而导出：

$$\nabla_\theta \mathcal{L}_{\mathrm{DPO}}(\theta) = -\beta_{\mathrm{DPO}}\,\sigma(-m_\theta)\!\left[\nabla_\theta \ln\pi_\theta(y_w\mid x) - \nabla_\theta \ln\pi_\theta(y_l\mid x)\right] \tag{23-9}$$

权因子 $\sigma(-m_\theta) \in (0, 1)$ 构成自适应难例权重：模型对正例把握极大时权重趋近零，模型错判正负例时权重逼近 $1$。进一步将隐式奖励改为免参考模型的长度归一化平均对数似然 $r_{\mathrm{SimPO}}(x,y) = \frac{\beta_{\mathrm{SimPO}}}{|y|}\ln\pi_\theta(y\mid x)$ 并加入目标间隔 $\gamma_{\mathrm{SimPO}} > 0$，可消除 TTS 偏好训练中的时长偏置：

$$\begin{aligned}
\mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\ln\sigma\!\left(\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l\mid x) - \gamma_{\mathrm{SimPO}}\right), \\
\nabla_\theta \mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\beta_{\mathrm{SimPO}}\,\sigma(-m_{\mathrm{SimPO}})\!\left[\frac{1}{|y_w|}\nabla_\theta\ln\pi_\theta(y_w\mid x) - \frac{1}{|y_l|}\nabla_\theta\ln\pi_\theta(y_l\mid x)\right].
\end{aligned} \tag{23-10}$$

在 `verify_gate3.py` 的梯度验证中，式 `(23-9)` 与式 `(23-10)` 解析梯度相对中心有限差分的最大逐元素误差分别仅为 **`7.92e-12`** 与 **`2.20e-11`**。

<a name="sec-23-1-5"></a>

### 23.1.5 Schulman $k_3$ KL 估计量、GRPO 零方差坍塌与 GSPO 方差压缩

在线音频强化学习需要在采样轨迹 $y \sim \pi_\theta$ 上估计正则项 $D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}) = \mathbb{E}_{y\sim\pi_\theta}[-\ln \rho_{\mathrm{ref}}(y)]$，其中似然比 $\rho_{\mathrm{ref}}(y) = \pi_{\mathrm{ref}}(y)/\pi_\theta(y)$。

假设两分布在同一支撑集上均为正，且 $\mathbb E_{\pi_\theta}|\ln\rho_{\mathrm{ref}}|<\infty$。这样似然比在采样点有定义，参考分布在采样支撑上的质量之和也恰为 $1$。记 $k_1=-\ln\rho_{\mathrm{ref}}$，$X=\rho_{\mathrm{ref}}-1$。由 $\mathbb E_{\pi_\theta}X=0$ 可知 $k_3=k_1+X$ 无偏，并有逐点非负性。

$$\begin{aligned}
\text{(non-negativity)}\quad & u = \ln \rho_{\mathrm{ref}} \implies k_3(\rho_{\mathrm{ref}}) = e^u - u - 1 \ge 0 \quad (\forall u\in\mathbb{R}), \\
\text{(unbiasedness)}\quad & \mathbb{E}_{y\sim\pi_\theta}[k_3(\rho_{\mathrm{ref}})] = \sum_{y}\pi_\theta(y)\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)} - \mathbb{E}_{\pi_\theta}[\ln \rho_{\mathrm{ref}}] - 1 = D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
\end{aligned} \tag{23-11}$$

若策略概率为 $[1,0]$、参考为均匀分布，则采样只能落在第一项，$\mathbb E k_3=\ln 2-0.5$，而 KL 为 $\ln 2$。式 `(23-11)` 在这一步遗漏了参考分布另一半质量。

在同支撑、二阶矩有限且 $\operatorname{Var}(X)>0$ 时，$\operatorname{Var}(k_1+cX)=\operatorname{Var}(k_1)+2c\operatorname{Cov}(k_1,X)+c^2\operatorname{Var}(X)$。令对 $c$ 的导数为零，得 $c^*=-\operatorname{Cov}(k_1,X)/\operatorname{Var}(X)$。取 $c=1$ 可抵消 $-\ln(1+X)$ 在零附近的一阶项，未必最小化方差。

`verify_gate3.py` 的四项例子中，KL 为 `0.123622`，方差从 `0.251042` 降至 `0.004016`，约缩小 `62.5` 倍。换成策略 $[0.99,0.01]$ 与均匀参考，两个估计量仍无偏，方差却从约 $0.209$ 升至 $19.958$。

对于 GRPO 组相对优势 $\hat{A}_j = (r_j - \mu_R)/(\sigma_R + \delta)$，组内求和恒满足 $\sum_{j=1}^G \hat{A}_j = 0$（`verify_gate3.py` 误差 `1.11e-16`）。若同组 $G$ 条轨迹奖励全同（如全对或全错），则分子恒为零、纯优势代理项的梯度为零。若还对 KL 正则项求导，总梯度仍可非零，见 E13-01。

在稀疏 MoE 全模态模型中，门控边界跳变会在局部 token 触发独立对数概率毛刺 $\Delta_{j,t} = \ln\frac{\pi_\theta(y_{j,t}\mid\cdot)}{\pi_{\mathrm{old}}(y_{j,t}\mid\cdot)}$。

在高斯扰动假设 $\Delta_{j,t} \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_{\mathrm{jit}}^2)$ 下，先用正态分布的矩母函数（MGF）推导对数正态变量的方差：对任意 $X \sim \mathcal{N}(0, \sigma^2)$，矩母函数为 $\mathbb{E}[e^{tX}] = \exp(t^2\sigma^2/2)$，分别代 $t=1$ 与 $t=2$ 得 $\mathbb{E}[e^X] = e^{\sigma^2/2}$ 与 $\mathbb{E}[e^{2X}] = e^{2\sigma^2}$，因此：

$$\operatorname{Var}(e^X) = \mathbb{E}[e^{2X}] - \bigl(\mathbb{E}[e^X]\bigr)^2 = e^{2\sigma^2} - e^{\sigma^2} = e^{\sigma^2}\!\left(e^{\sigma^2} - 1\right).$$

将上式分别代入 token 比率 $\rho_{j,t} = e^{\Delta_{j,t}}$（方差 $\sigma^2 = \sigma_{\mathrm{jit}}^2$）与 **GSPO** 长度归一化序列几何均值比率 $s_j = \exp\!\left(\frac{1}{L}\sum_{t=1}^L \Delta_{j,t}\right)$（方差 $\sigma^2 = \sigma_{\mathrm{jit}}^2 / L$），得到闭式二阶矩：

$$\begin{aligned}
\operatorname{Var}(\ln s_j) &= \operatorname{Var}\!\left(\frac{1}{L}\sum_{t=1}^{L}\Delta_{j,t}\right) = \frac{\sigma_{\mathrm{jit}}^2}{L}, \\
\operatorname{Var}(\rho_{j,t}) &= e^{\sigma_{\mathrm{jit}}^2}\!\left(e^{\sigma_{\mathrm{jit}}^2} - 1\right), \qquad
\operatorname{Var}(s_j) = e^{\sigma_{\mathrm{jit}}^2/L}\!\left(e^{\sigma_{\mathrm{jit}}^2/L} - 1\right) \approx \frac{\sigma_{\mathrm{jit}}^2}{L}.
\end{aligned} \tag{23-12}$$

末项近似 $e^u(e^u - 1) \approx u$ 成立需满足小方差区 $u = \sigma_{\mathrm{jit}}^2 / L \ll 1$。直观上看，若长序列里某 1 个 MoE 路由毛刺把似然比拉到 $e^5 \approx 148$，直接做线性平均会被单点炸毁；GSPO 先在对数空间平均再取指数，把单点毛刺按 $1/L$ 抹平。但若相邻 token 共享门控相关长度 $\tau_{\mathrm{corr}}$，序列比率方差会从 $O(1/L)$ 退化为 $O(\tau_{\mathrm{corr}}/L)$。

`verify_gate3.py` 取 $L=64$、15% token 含 $\sigma=0.9$ 路由尖峰。token 比率方差约为等方差高斯模型的 $3\times$。对数方差压缩 **`69.05×`**、线性比率方差压缩 **`249.5×`**。$\operatorname{Std}(s_j) = O(\sigma_{\mathrm{jit}}/\sqrt{L})$ 描述波动。第 12～13 章把 $\varepsilon_{\mathrm{GSPO}}$ 从 PPO 示例的 `0.2` 收紧至 $3\times 10^{-4}\sim 4\times 10^{-4}$，还考虑了整句似然比随长度的累积变化。仅凭方差无法定阈值。

在全双工强化学习 **DuplexPO** 中，系统仅对轮次切换与打断关键窗内的 token 乘以时机优势 $\hat{A}^{\mathrm{time}}$，对其余内容窗乘以语义优势 $\hat{A}^{\mathrm{cont}}$。其实质是在序列梯度求和中引入正交时域掩码，防止打断惩罚冲刷知识问答梯度。

<a name="sec-23-1-6"></a>

### 23.1.6 DiffRO 直通 Gumbel-Softmax 精确分布与雅可比推导

**DiffRO** 借助 Gumbel-Max 技巧在离散语音词表 $\{1,\dots,V\}$ 上做可微重参数化。设独立均匀样本 $u_v \sim \mathcal{U}(0,1)$，构造标准 Gumbel 噪声 $g_v = -\ln(-\ln u_v)$。用逆 CDF 变换解出其累积分布与概率密度：

$$\begin{aligned}
F(x) &= P(g_v \le x) = P\!\bigl(-\ln(-\ln u_v) \le x\bigr) = P\!\bigl(-\ln u_v \ge e^{-x}\bigr) = P\!\left(u_v \le e^{-e^{-x}}\right) = e^{-e^{-x}}, \\
f(x) &= F'(x) = e^{-e^{-x}}\cdot\bigl(-(-e^{-x})\bigr) = e^{-x - e^{-x}}.
\end{aligned}$$

因连续 Gumbel 噪声并列概率为零且各通道独立同分布，最大值落在类别 $c$ 等价于对其余 $v\ne c$ 独立满足 $g_v \le z_c + g_c - z_v$，从而可按乘积 $\prod_{v\ne c} F(\cdot)$ 逐行展开：

$$\begin{aligned}
P\!\left(c = \arg\max_{v}(z_v + g_v)\right)
&= \int_{-\infty}^{+\infty} f(g_c) \prod_{v\ne c} F(z_c + g_c - z_v)\,\mathrm{d}g_c \\
&= \int_{-\infty}^{+\infty} \exp\!\left(-g_c - e^{-g_c} - \sum_{v\ne c} e^{-(z_c - z_v + g_c)}\right)\mathrm{d}g_c \\
&= \int_{-\infty}^{+\infty} \exp\!\left(-g_c - e^{-g_c}\sum_{v=1}^{V} e^{z_v - z_c}\right)\mathrm{d}g_c
= \frac{1}{\sum_{v=1}^{V} e^{z_v - z_c}} = \frac{e^{z_c}}{\sum_{v=1}^{V} e^{z_v}}.
\end{aligned} \tag{23-13}$$

倒数第二步记常数 $C = \sum_{v=1}^V e^{z_v - z_c}$ 并作换元 $w = C e^{-g_c}$，有 $\mathrm{d}w = -C e^{-g_c}\,\mathrm{d}g_c$；当 $g_c$ 从 $-\infty$ 走到 $+\infty$ 时，$w$ 从 $+\infty$ 走到 $0$，负号翻转上下限得 $\frac{1}{C}\int_0^{+\infty} e^{-w}\,\mathrm{d}w = \frac{1}{C}$。

将不可微的 $\arg\max$ 替换为温度 $T_g > 0$ 的软松弛 $\tilde{y}_v = \frac{\exp((z_v + g_v)/T_g)}{\sum_{v'} \exp((z_{v'} + g_{v'})/T_g)}$，按商法则分 $v = k$ 与 $v \ne k$ 求导并应用链式法则：

$$\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_v\bigl(\delta_{vk} - \tilde{y}_k\bigr), \qquad \frac{\partial \mathcal{L}}{\partial z_k} = \sum_{v=1}^{V}\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_k\!\left(\frac{\partial \mathcal{L}}{\partial \tilde{y}_k} - \sum_{v=1}^{V}\tilde{y}_v\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\right) \tag{23-14}$$

式 `(23-14)` 在**软输出**处计算损失导数。`verify_gate3.py` 的中心差分也扰动软目标，误差 `< 5e-11`（实测 `3.76e-11`～`4.84e-11`）。本例 $T_g=0.2,1,2$ 时梯度总方差分别为 `0.101715`、`0.007995`、`0.001335`。直通估计在**硬独热输出**处计算损失导数，再乘软雅可比。即使无并列时软前向随降温趋于独热，梯度也可能有偏。

以二分类为例，设 logit 差为 $a$，两个独立标准 Gumbel 之差 $G$ 服从标准逻辑斯蒂分布，密度 $f_G(g)=\sigma(g)(1-\sigma(g))\le 1/4$ 且 $f_G(0)=1/4$。记 $s=\operatorname{sigmoid}((a+G)/T_g)$，$h=\mathbf{1}_{s>1/2}$，损失 $\mathcal{L}(y)=y^3$。硬目标期望 $\mathbb{E}[h^3]=\operatorname{sigmoid}(a)$ 在 $a=0$ 处导数为 $1/4$。

令 $u=s$ 换元，则 $G=T_g\ln\frac{u}{1-u}-a$，链式法则给出 $\frac{\partial s}{\partial a}\frac{\mathrm{d}G}{\mathrm{d}u}=\frac{u(1-u)}{T_g}\cdot\frac{T_g}{u(1-u)}=1$。

在 $a=0$ 处噪声密度 $f_G(T_g\ln\frac{u}{1-u})\le 1/4$ 且随 $T_g\to 0^+$ 逐点趋于 $f_G(0)=1/4$。对比 $\mathcal{L}'(s)=3u^2$ 与 $\mathcal{L}'(h)=3\mathbf{1}_{u>1/2}$，由有界收敛得软梯度期望趋于 $\int_0^1 \frac{3u^2}{4}\,\mathrm{d}u=1/4$，直通梯度期望趋于 $\int_{1/2}^1 \frac{3}{4}\,\mathrm{d}u=3/8$。

![图85 GRPO token 级与 GSPO 序列级重要性比率方差压缩及 Schulman k_3 对比 k_1 散度估计器非负性与降方差](../figures/fig85_appc_grpo_gspo_ratio_variance.png)

**三步读图 85**：

1. **先盯左图 `(a)` 对数概率密度纵轴与 `3.2+` 离群尾端**：左图采用对数密度刻度，把线性坐标下几乎隐身的重尾彻底摊开——红箭头直指 `3.2+` 截断尖刺柱，约 `15%` 发生 MoE 路由抖动的 token 被甩到尾端，将 token 级 GRPO 比率方差推高至 `0.444`（引爆 **`249.5×`** 方差尖峰）。
2. **再看左图 `(a)` 青绿紧致分布**：序列级 GSPO 对全句比率取长度归一化几何均值 $s_j$，把单点毛刺按 $1/L$ 抹平，方差压缩至 `0.0018`，牢牢锁死在浅灰 `[0.8, 1.2]` 裁剪窗内。
3. **最后核对右图 `(b)` 的 §23.1.5 Schulman $k_3$ 估计器收益**：围绕精确 KL 真值 `0.1236`，朴素 $k_1 = -\ln\rho_{\mathrm{ref}}$ 出现大量负值且样本方差高达 `0.2510`，而 $k_3 = \rho_{\mathrm{ref}} - 1 - \ln\rho_{\mathrm{ref}}$ 严格逐点非负（最小值 `8e-6`）并把估计方差压低至 `0.0040`（降噪 **`62.5×`**）。

> **本节失效边界**。即使软目标梯度核验通过，冻结的 token 奖励也可能偏离最终波形的听感。应同时检查相对参考策略的 KL 和真实波形盲听结果。

<a name="sec-23-1-7"></a>

### 23.1.7 音频强化学习七大算法数学性质总对照

为便于在[第 12 章](12_multimodal-sft-and-preference.md)做算法选型与超参诊断，下表将本节证明的七类核心优化器按方差阶、参考策略需求、梯度通路与典型语音失效模式集中对照：

| 算法 | 梯度估计机制 | 需参考模型 $\pi_{\mathrm{ref}}$ | 比率 / 边际粒度 | 方差主导来源 | 音频与全模态典型风险 |
|---|---|---|---|---|---|
| **REINFORCE** | 得分函数加常数基线 | 否 | 整句轨迹 | 奖励量纲与长序列得分范数 | 长语音序列方差过大难以收敛 |
| **PPO** | token 比率单侧截断加价值网络 | 是（KL 罚） | 逐 token $\rho_t$ | 价值网络误差与 token 离策略偏移 | 显存需额外部署 Critic，长窗开销高 |
| **DPO** | 吉布斯最优解消去配分函数 | 是 | 整句隐式边际 | 离线偏好对标注噪声 | 易偏向较短或高频安全模板，存在长度偏置 |
| **SimPO** | 长度归一化平均对数似然 | 否 | token 均摊边际 | 缺乏参考锚点时的分布漂移 | $\gamma_{\mathrm{SimPO}}$ 过大易压崩通用语言流畅度 |
| **GRPO** | 组内相对归一化免 Critic | 是（$k_3$ KL） | 逐 token $\rho_{j,t}$ | 极端难度全平局与 MoE 路由抖动 | 题目偏斜触发零方差坍塌；MoE token 尖峰发散 |
| **GSPO** | 长度归一化序列几何均值 | 是（$k_3$ KL） | 序列级 $s_j$ | 序列平均残差（较 token 降 $L\times$） | 若沿用 PPO 的 $\varepsilon=0.2$ 会丧失信任域约束 |
| **DiffRO** | 直通 Gumbel-Softmax 重参数化 | 是（KL 锚定） | token 软雅可比 | 低温方差与直通梯度偏差 | token 多任务奖励器过拟合引发声码器对抗伪影 |

在此基础上，[第 13 章 §13.2](13_audio-reinforcement-learning.md#sec-13-2)进一步延伸出非对称上界截断与动态采样的 **DAPO**、去长度/标准差偏置的 **Dr. GRPO**、平滑软门控 **SAPO**，以及面向连续流匹配 SDE 采样的 **Flow-GRPO** 等现代变体，均共享上述核心比率与方差分析框架。

<a id="e23-01"></a>

#### E23-01：定理证明与退化边界核验（§23.1 · 机器核验 `--exercise E23-01`）

**问题**：在 PPO 截断半径 $\varepsilon_{\mathrm{clip}} = 0.2$ 下，某音频 token 优势为 $\hat{A}_t = +1.5$，当前策略比率意外跌至 $\rho_t = 0.65$。此时梯度会被 PPO 截断锁零吗？

<details>
<summary>💡 提示</summary>

不要凭直觉把“超出 $[1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}]$ 区间”一概等同于锁零梯度——PPO 的 $\min(\cdot, \cdot)$ 截断具有方向不对称性，请核对 §23.1.3 的 `2×3` 符号真值表。

</details>

<details>
<summary>🔑 关键一步</summary>

分别计算 $\min$ 两侧分支数值：当 $\hat{A}_t = +1.5 > 0$ 且 $\rho_t = 0.65 < 0.8$ 时，未截断项为 $\rho_t \hat{A}_t = 0.65 \times 1.5 = 0.975$，截断项为 $(1 - \varepsilon_{\mathrm{clip}})\hat{A}_t = 0.8 \times 1.5 = 1.20$。

</details>

<details>
<summary>✅ 最终答案</summary>

**不会锁零**。由于 $0.975 < 1.20$，未截断分支 $\rho_t \hat{A}_t$ 取到最小值，梯度完整保留（系数 $+1.5$），将概率意外偏低的高优势动作强力拉回。

</details>

---

<a name="sec-23-2"></a>

## 23.2 吸收态掩码连续时间离散扩散 ELBO 与 VRPO 偏好下界

本节为[第 17 章](17_continuous-and-diffusion-audio-lm.md)的吸收态掩码离散扩散音频与全模态模型（DIFFA、DIFFA-2、LLaDA-TTS、Omni-Diffusion）给出吸收态生成元反幂等性、闭式转移概率、连续时间变分下界以及 VRPO 对偶采样方差缩减的零跳步推导。

<a name="sec-23-2-1"></a>

### 23.2.1 物理直觉、极小手算例与吸收态生成元闭式指数

想象一条长度为 $L$ 的离散音频 token 序列 $\mathbf{x}_0 = (x_{0,1},\dots,x_{0,L}) \in \{1,\dots,V\}^L$。按离散扩散文献惯例，本节记 $\tau_{\mathrm{mask}}=0$ 为原始洁净 token、$\tau_{\mathrm{mask}}=1$ 为全掩码态，以便与前向加噪积分方向一致。

随着扩散时间 $\tau_{\mathrm{mask}}$ 从 $0$ 增至 $1$，每个 token 位置独立按瞬时掩码速率 $\sigma(\tau_{\mathrm{mask}}) \ge 0$ 随机跳变至特殊的吸收态掩码符 $\mathrm{[M]}$（编号 $V+1$），一旦进入 $\mathrm{[M]}$ 便不再跳出。

先看一个可手算的 $V=2$（总状态数 $S=3$：`[a, b, M]`）极小转移矩阵算例。取累积噪声积分 $\Lambda = \ln 2 \approx 0.6931$，则存活率 $\bar{\alpha} = e^{-\Lambda} = 0.5$，每个洁净 token 以 `50%` 概率保持原样、以 `50%` 概率掉入吸收态 $\mathrm{[M]}$，而 $\mathrm{[M]}$ 以 `100%` 概率停留在自身：

$$\mathbf{Q}_{\mathrm{abs}} = \begin{bmatrix} -1 & 0 & 1 \\ 0 & -1 & 1 \\ 0 & 0 & 0 \end{bmatrix}, \qquad
\mathbf{P}(\Lambda = \ln 2) = \begin{bmatrix} 0.5 & 0 & 0.5 \\ 0 & 0.5 & 0.5 \\ 0 & 0 & 1.0 \end{bmatrix} \tag{23-15}$$

下面对一般词表大小 $V$ 给出零跳步代数证明，此时总状态维度为 $S = V + 1$。基础速率生成元矩阵写为 $\mathbf{Q}_{\mathrm{abs}} = \mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I} \in \mathbb{R}^{S\times S}$，其中 $\mathbf{1}$ 为全 1 列向量，$\mathbf{e}_{\mathrm{M}}$ 为吸收态独热列向量。

先验证行和守恒 $\mathbf{Q}_{\mathrm{abs}}\mathbf{1} = \mathbf{1}(\mathbf{e}_{\mathrm{M}}^\top \mathbf{1}) - \mathbf{1} = \mathbf{0}$，再利用内积 $\mathbf{e}_{\mathrm{M}}^\top \mathbf{1} = 1$ 计算生成元矩阵的平方：

$$\mathbf{Q}_{\mathrm{abs}}^2 = \bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)^2 = \mathbf{1}(\mathbf{e}_{\mathrm{M}}^\top \mathbf{1})\mathbf{e}_{\mathrm{M}}^\top - 2\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top + \mathbf{I} = -\bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr) = -\mathbf{Q}_{\mathrm{abs}} \tag{23-16}$$

可见 $\mathbf{Q}_{\mathrm{abs}}$ 满足**反幂等性（Anti-idempotence）** $\mathbf{Q}_{\mathrm{abs}}^2 = -\mathbf{Q}_{\mathrm{abs}}$，**而非幂等性**：幂等阵满足 $\mathbf{M}^2 = +\mathbf{M}$（此处 $-\mathbf{Q}_{\mathrm{abs}}$ 才是幂等投影阵），而 $\mathbf{Q}_{\mathrm{abs}}$ 本身的特征值为 $0$ 与 $-1$。直观上看，吸收态 $\mathrm{[M]}$ 像一只单向黑洞：token 一旦落入便无新去向，再次作用生成元只能原路翻号，故所有高次幂坍缩在同一条一维直线上。

由归纳法对一切正整数 $k \ge 1$ 恒有 $\mathbf{Q}_{\mathrm{abs}}^k = (-1)^{k-1}\mathbf{Q}_{\mathrm{abs}} = -(-1)^k\mathbf{Q}_{\mathrm{abs}}$。

非齐次前向方程 $\frac{\mathrm{d}\mathbf{P}}{\mathrm{d}\tau_{\mathrm{mask}}} = \mathbf{P}(\tau_{\mathrm{mask}})\sigma(\tau_{\mathrm{mask}})\mathbf{Q}_{\mathrm{abs}}$ 在任意两时刻的速率阵均为同一常矩阵 $\mathbf{Q}_{\mathrm{abs}}$ 的标量倍、彼此可交换，故无需 Magnus 时间排序展开，直接以累积积分 $\Lambda(\tau_{\mathrm{mask}}) = \int_0^{\tau_{\mathrm{mask}}} \sigma(u)\,\mathrm{d}u$ 给出闭式矩阵指数 $\mathbf{P}(\tau_{\mathrm{mask}}) = \exp(\Lambda(\tau_{\mathrm{mask}})\mathbf{Q}_{\mathrm{abs}})$：

$$\begin{aligned}
\mathbf{P}(\tau_{\mathrm{mask}})
&= \mathbf{I} + \sum_{k=1}^{\infty} \frac{\Lambda(\tau_{\mathrm{mask}})^k}{k!}\,\mathbf{Q}_{\mathrm{abs}}^k
= \mathbf{I} - \left(\sum_{k=1}^{\infty}\frac{(-\Lambda(\tau_{\mathrm{mask}}))^k}{k!}\right)\mathbf{Q}_{\mathrm{abs}} \\
&= \mathbf{I} - \bigl(e^{-\Lambda(\tau_{\mathrm{mask}})} - 1\bigr)\bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)
= \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\mathbf{I} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top,
\end{aligned} \tag{23-17}$$

其中 $\bar{\alpha}_{\tau_{\mathrm{mask}}} = e^{-\Lambda(\tau_{\mathrm{mask}})} \in [0, 1]$ 即洁净 token 在时刻 $\tau_{\mathrm{mask}}$ 仍未被掩盖的精确存活概率。数值对照采用缩放平方矩阵指数 $\exp(\mathbf{A}) = (\exp(\mathbf{A}/2^s))^{2^s}$，选整数 $s$ 使 $\|\mathbf{A}/2^s\|_\infty \le 1/2$，避免高次泰勒或 Padé 级数中正负项灾难性相消。`verify_gate3.py` 在 $V=4,\ \Lambda=0.75$ 上核验了反幂等误差 **`0.0`**、式 `(23-17)` 与矩阵指数的偏差 **`2.22e-16`**，以及行和守恒误差 **`0.0`**。

<a name="sec-23-2-2"></a>

### 23.2.2 连续时间离散扩散变分下界（ELBO）零跳步证明

将 $[0, 1]$ 均分为 $N$ 步（步长 $\delta = 1/N$），记 $\tau_{\mathrm{mask},k} = k\delta$、存活率 $\bar{\alpha}_k = \bar{\alpha}_{\tau_{\mathrm{mask},k}}$。变分下界（ELBO）约束对数似然，取负后得到负对数似然的上界（NELBO）。应用琴生不等式，并按马尔可夫链拆出先验项、逐拍逆向 KL 之和与第 $1$ 步重构项：

$$\begin{aligned}
-\ln p_\theta(\mathbf{x}_0)
&\le \mathbb{E}_{q(\mathbf{x}_{1:N}\mid \mathbf{x}_0)}\!\left[-\ln\frac{p_\theta(\mathbf{x}_{0:N})}{q(\mathbf{x}_{1:N}\mid \mathbf{x}_0)}\right] \\
&= \underbrace{D_{\mathrm{KL}}\!\bigl(q(\mathbf{x}_N\mid \mathbf{x}_0)\,\|\,p_\theta(\mathbf{x}_N)\bigr)}_{\text{prior }\to\, 0}
+ \sum_{k=2}^{N}\mathbb{E}_{q(\mathbf{x}_k\mid \mathbf{x}_0)}\!\left[D_{\mathrm{KL}}\!\bigl(q(\mathbf{x}_{k-1}\mid \mathbf{x}_k,\mathbf{x}_0)\,\|\,p_\theta(\mathbf{x}_{k-1}\mid \mathbf{x}_k)\bigr)\right]
- \mathbb{E}_{q(\mathbf{x}_1\mid \mathbf{x}_0)}\!\left[\ln p_\theta(\mathbf{x}_0\mid \mathbf{x}_1)\right].
\end{aligned}$$

在前向吸收链中，若某位置在时刻 $\tau_{\mathrm{mask},k}$ 仍是洁净 token，则它在更早的 $\tau_{\mathrm{mask},k-1}$ 必为同一洁净 token，逆向转移确定无熵、KL 精确为零。

仅当 $x_k = \mathrm{[M]}$ 时存在不确定性：由半群转移阵 $\mathbf{P}(\tau_{\mathrm{mask},k-1},\tau_{\mathrm{mask},k}) = \exp((\Lambda_k - \Lambda_{k-1})\mathbf{Q}_{\mathrm{abs}})$ 得单步存活比 $q(x_k=x_0\mid x_{k-1}=x_0) = e^{-(\Lambda_k-\Lambda_{k-1})} = \bar{\alpha}_k / \bar{\alpha}_{k-1}$，故单步被掩盖概率为 $1 - \bar{\alpha}_k/\bar{\alpha}_{k-1}$。直接套用贝叶斯公式计算后验分子分母：

$$q(x_{k-1}=x_0 \mid x_k=\mathrm{[M]},\, x_0) = \frac{q(x_k=\mathrm{[M]}\mid x_{k-1}=x_0)\,q(x_{k-1}=x_0\mid x_0)}{q(x_k=\mathrm{[M]}\mid x_0)} = \frac{\bigl(1 - \bar{\alpha}_k/\bar{\alpha}_{k-1}\bigr)\bar{\alpha}_{k-1}}{1 - \bar{\alpha}_k} = \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}.$$

补概率 $q(x_{k-1}=\mathrm{[M]}\mid x_k=\mathrm{[M]}, x_0) = 1 - \frac{\bar{\alpha}_{k-1}-\bar{\alpha}_k}{1-\bar{\alpha}_k} = \frac{1-\bar{\alpha}_{k-1}}{1-\bar{\alpha}_k}$，合并写成精确单步后验分布：

$$q(x_{k-1} \mid x_k = \mathrm{[M]},\, x_0) = \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\mathbf{e}_{x_0} + \frac{1 - \bar{\alpha}_{k-1}}{1 - \bar{\alpha}_k}\,\mathbf{e}_{\mathrm{M}} \tag{23-18}$$

逆向生成模型 $p_\theta(x_{k-1}\mid \mathbf{x}_k)$ 采用相同的均值参数化结构，仅将未知独热真值 $\mathbf{e}_{x_0}$ 替换为神经网络预测分布 $\hat{\mathbf{p}}_\theta(\cdot\mid \mathbf{x}_k)$（在 $\mathrm{[M]}$ 上概率置零）。因两个分布在 $\mathrm{[M]}$ 上赋予完全相同的质量 $\frac{1-\bar{\alpha}_{k-1}}{1-\bar{\alpha}_k}$，KL 求和中掩码项贡献 $\frac{1-\bar{\alpha}_{k-1}}{1-\bar{\alpha}_k}\ln 1 = 0$，仅余 $x_0$ 项：

$$\begin{aligned}
D_{\mathrm{KL}}\!\left(q(x_{k-1}\mid x_k=\mathrm{[M]}, x_0) \,\|\, p_\theta(x_{k-1}\mid \mathbf{x}_k)\right)
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\ln\frac{\frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}}{\frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\hat{p}_\theta(x_0\mid \mathbf{x}_k)} \\
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\bigl(-\ln \hat{p}_\theta(x_0\mid \mathbf{x}_k)\bigr).
\end{aligned} \tag{23-19}$$

因前向后验 $q(\mathbf{x}_{k-1}\mid\mathbf{x}_k,\mathbf{x}_0)$ 与逆向分解模型 $p_\theta(\mathbf{x}_{k-1}\mid\mathbf{x}_k)$ 在给定 $\mathbf{x}_k$ 下各位置均条件独立，联合 KL 精确拆分为 $L$ 个位置之和。

当 $\bar{\alpha}_0 = 1$、$\bar{\alpha}_1 = 0$ 且 $\bar{\alpha}_\delta = 1 - O(\delta)$ 时，先验端项归零，首步期望掩码位置数为 $O(L\delta)$ 故重构端项以 $O(L\delta)\to 0$ 消失；令 $\delta \to 0^+$ 且 $\bar{\alpha}_{k-1} - \bar{\alpha}_k = -\bar{\alpha}'_{\tau_{\mathrm{mask}}}\,\mathrm{d}\tau_{\mathrm{mask}} + o(\mathrm{d}\tau_{\mathrm{mask}})$，离散负变分下界收敛为**加权掩码交叉熵连续积分**：

$$-\ln p_\theta(\mathbf{x}_0) \le \mathcal{L}_{\mathrm{NELBO}}(\theta) = \int_0^1 \frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i=1}^{L} \mathbb{I}\!\left[x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}\right]\bigl(-\ln \hat{p}_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\bigr)\right]\mathrm{d}\tau_{\mathrm{mask}} \tag{23-20}$$

**奇点抵消与数值收敛自检**：选用线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$ 时，外层权重 $\frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}} = \frac{1}{\tau_{\mathrm{mask}}}$ 看似在 $\tau_{\mathrm{mask}} \to 0^+$ 发散；但任意位置被掩盖的边缘概率恰为 $\mathbb{E}[\mathbb{I}[x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}]] = 1 - \bar{\alpha}_{\tau_{\mathrm{mask}}} = \tau_{\mathrm{mask}}$，两者在期望意义下精确相消。

设单掩码 token 交叉熵随掩码率线性增长为 $c(\tau_{\mathrm{mask}}) = 0.40 + 1.20\tau_{\mathrm{mask}}$，则式 `(23-20)` 按位置平均后的积分等于 $\int_0^1 (0.40 + 1.20\tau_{\mathrm{mask}})\,\mathrm{d}\tau_{\mathrm{mask}} = \mathbf{1.0000\ \mathrm{nats}}$。`verify_gate3.py` 采用 500 步离散 KL 求和核验收敛误差仅 **`0.0012`**。

<a name="sec-23-2-3"></a>

### 23.2.3 VRPO 离散扩散偏好优化与对偶采样方差缩减证明

离散扩散音频模型（如在吸收态掩码扩散中沿用 `LLaDA 1.5` 所提出 **VRPO** 方案的 `DIFFA-2`）不存在自回归逐 token 精确对数似然 $\ln \pi_\theta(y\mid x)$，只能用蒙特卡洛估计的变分下界 $\widehat{\mathrm{ELBO}}_\theta(y\mid x) = -\widehat{\mathcal{L}}_{\mathrm{NELBO}}(\theta; y)$ 替代偏好边际。记单次采样时刻 $\tau_{\mathrm{mask}}$ 下的无偏负损失为 $g_w(\tau_{\mathrm{mask}})$ 与 $g_l(\tau_{\mathrm{mask}})$。

以下假定 $g_w$ 与 $g_l$ 在均匀采样下各自的二阶矩有限。仅知道两者之差的二阶矩有限还不够，因为相减可能恰好消去一个方差无穷的公共项。

若对胜负样本 $(y_w, y_l)$ 各自独立抽取 $K$ 个随机时刻 $\tau_{\mathrm{mask},k}^{(w)}, \tau_{\mathrm{mask},k}^{(l)} \sim \mathcal{U}(0,1)$，边际差估计量 $\widehat{\Delta}_{\mathrm{ind}} = \frac{1}{K}\sum_{k=1}^K g_w(\tau_{\mathrm{mask},k}^{(w)}) - \frac{1}{K}\sum_{k=1}^K g_l(\tau_{\mathrm{mask},k}^{(l)})$ 的方差是两者方差直接相加：

$$\operatorname{Var}\!\left(\widehat{\Delta}_{\mathrm{ind}}\right) = \frac{1}{K}\Bigl(\operatorname{Var}(g_w) + \operatorname{Var}(g_l)\Bigr) \tag{23-21}$$

**方差缩减偏好优化（VRPO）**同时施加两重方差对冲手段：第一，对同一偏好对 $(y_w, y_l)$ 共享完全相同的随机时刻 $\tau_{\mathrm{mask},k}$，借助两者随掩码率同步变化的强正相关性抵消公共噪声；第二，将 $K$ 个时刻配对成**对偶对（antithetic pair）** $(u_m, 1 - u_m)$（$m = 1,\dots,K/2$）。

记单点差分 $h(\tau_{\mathrm{mask}}) = g_w(\tau_{\mathrm{mask}}) - g_l(\tau_{\mathrm{mask}})$。因为 $u$ 与 $1-u$ 同分布，单组对偶均值的方差可展开为：

$$\operatorname{Var}\!\left(\frac{h(u)+h(1-u)}{2}\right) = \frac{1}{4}\Bigl(\operatorname{Var}(h(u)) + \operatorname{Var}(h(1-u)) + 2\operatorname{Cov}(h(u), h(1-u))\Bigr).$$

对 $K/2$ 组独立对偶对取平均，对偶估计量 $\widehat{\Delta}_{\mathrm{VRPO}} = \frac{1}{K/2}\sum_{m=1}^{K/2}\frac{h(u_m) + h(1 - u_m)}{2}$ 保持严格无偏，其精确方差为：

$$\begin{aligned}
\operatorname{Var}\!\left(\widehat{\Delta}_{\mathrm{VRPO}}\right)
&= \frac{1}{K}\Bigl(\operatorname{Var}(h(u)) + \operatorname{Cov}\!\bigl(h(u),\, h(1 - u)\bigr)\Bigr), \\
\operatorname{Var}(h) &= \operatorname{Var}(g_w) + \operatorname{Var}(g_l) - 2\,\operatorname{Cov}(g_w, g_l).
\end{aligned} \tag{23-22}$$

若损失为线性函数，$u$ 与 $1-u$ 的平均损失恒定。单调的非线性函数没有这个保证。取 $h(u)=u^{20}$，则 $h(0.2)$ 和 $h(0.8)$ 都小于均值 $1/21$。

设胜负损失曲线为 $g_w(\tau_{\mathrm{mask}}) = -(0.30 + 1.0\tau_{\mathrm{mask}})$ 与 $g_l(\tau_{\mathrm{mask}}) = -(0.65 + 1.1\tau_{\mathrm{mask}})$，真实边际差为 $+0.40$。下表通过一组 $K=2$ 的单样本手算对照，直观展示共享时刻与对偶配对的两重方差对冲效果：

| 采样策略（$K=2$ 次评估） | 胜例时刻 $\tau_{\mathrm{mask}}^{(w)}$ | 负例时刻 $\tau_{\mathrm{mask}}^{(l)}$ | 估计边际 $\widehat{\Delta}$ | 相对真值 $+0.40$ 误差 |
|---|---|---|---|---|
| 独立随机抽取 | $(0.20,\ 0.85)$ | $(0.70,\ 0.15)$ | $+0.2925$ | $-0.1075$（高噪声） |
| 共享时刻（不配对偶） | $(0.20,\ 0.85)$ | $(0.20,\ 0.85)$ | $+0.4025$ | $+0.0025$（大幅收敛） |
| **VRPO 共享加对偶对** | $(0.20,\ 0.80)$ | $(0.20,\ 0.80)$ | **`+0.4000`** | **`0.0000`（线性趋势精确抵消）** |

设 $h$ 单调且二阶矩有限，$U,V$ 为独立均匀变量。乘积 $(h(U)-h(V))(h(1-U)-h(1-V))$ 非正。展开后，同一变量的两项期望相同，交叉项由独立性分解。因此乘积的期望等于协方差的两倍。若 $h$ 不几乎处处为常数，协方差严格为负。仅凭近似单调无法保证这一点。取 $h(u)=(u-0.5)^2$，两个对偶值相同，平均后的方差是两个独立值平均时的两倍。

当 $h(\tau_{\mathrm{mask}})$ 呈线性时对偶方差坍缩至机器零（`verify_gate3.py` 实测 `3.36e-32`）；即使引入非线性二次曲率（真值 `0.416667`），VRPO 保持无偏均值 **`0.416665`**，方差却由独立采样的 **`0.086902`** 锐减至 **`6.97e-06`**，压缩高达 **`12,475.0×`**。

> **本节失效边界**：式 `(23-20)` 的连续时间下界假设反向一步解码对多个并发掩码位置做条件独立因子化近似；若并行步长过大导致同帧高度相关的相邻声学 token 被一次性同时解锁，联合熵缺口会引发局部音色抖动，须采用多步置信度调度或块扩散自回归混合解码。

<a name="sec-23-2-4"></a>

### 23.2.4 并行解码联合熵缺口界与块扩散流式化推导

固定已观测上下文 $\mathbf x_{\tau_{\mathrm{mask}}}$ 与本步解蔽位置集合 $\mathcal U$。先假设每个位置都能取得**真实条件边际**。独立抽取这些位置会丢失哪些依赖？用真实联合后验到真边际乘积的 KL 衡量。

$$\begin{aligned}
D_{\mathrm{KL}}\!\left(p(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \,\Big\|\, \prod_{i\in\mathcal{U}} p(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right)
&= \sum_{i\in\mathcal{U}} H(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) - H(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \\
&= \mathcal{I}\!\left(\mathbf{x}_{0,\mathcal{U}} \mid \mathbf{x}_{\tau_{\mathrm{mask}}}\right) \ge 0.
\end{aligned} \tag{23-23}$$

式 `(23-23)` 右侧为条件总相关。省略固定上下文，记真实联合分布为 $p$，真边际为 $p_i$，网络预测为 $q_i$，且 $p_i>0$ 处有 $q_i>0$。在对数比中插入 $\prod_i p_i$，对 $p$ 取期望，每个仅依赖第 $i$ 项的期望可按 $p_i$ 计算。于是 $D_{\mathrm{KL}}(p\|\prod_i q_i)=\mathcal I+\sum_i D_{\mathrm{KL}}(p_i\|q_i)$。

仅解蔽一个位置时总相关为零，但真边际 $[0.5,0.5]$ 对预测 $[0.75,0.25]$ 的 KL 仍为 $\frac12\ln(4/3)\approx0.143841$。单步精确要求位置条件独立且各预测边际正确。

**块扩散**将序列切分为长度 $B_{\mathrm{blk}}$ 的因果块，块间自回归传递 KV 缓存，块内迭代解蔽。这样每步的依赖近似只涉及 $|\mathcal U|\le B_{\mathrm{blk}}$ 个位置，预测边际的误差仍需另测。

<a id="e23-02"></a>

#### E23-02：定理证明与退化边界核验（§23.2 · 机器核验 `--exercise E23-02`）

**问题**：在线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$ 下，式 `(23-20)` 的外层权重 $\frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}} = \frac{1}{\tau_{\mathrm{mask}}}$ 在 $\tau_{\mathrm{mask}} \to 0^+$ 发散。若被掩码位置的条件平均交叉熵一致有界，为什么负 ELBO 积分仍然有限？

<details>
<summary>💡 提示</summary>

当 $\tau_{\mathrm{mask}} \to 0^+$ 时，式 `(23-20)` 中的掩码指示变量 $\mathbb{I}[x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}]$ 取 1 的概率如何变化？

</details>

<details>
<summary>🔑 关键一步</summary>

在线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$ 下，时刻 $\tau_{\mathrm{mask}}$ 单个位置处于掩码态的边缘概率恰好为 $P(x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}) = 1 - \bar{\alpha}_{\tau_{\mathrm{mask}}} = \tau_{\mathrm{mask}}$，将其对前向加噪分布求期望后与外层权重相乘。

</details>

<details>
<summary>✅ 最终答案</summary>

外层发散权重与内层掩码出现概率在期望意义下精确对消：$\frac{1}{\tau_{\mathrm{mask}}} \cdot P(x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}) = \frac{1}{\tau_{\mathrm{mask}}} \cdot \tau_{\mathrm{mask}} \equiv \mathbf{1}$，剩下的是各位置在被掩码条件下的平均交叉熵之和。由题设，它在 $\tau_{\mathrm{mask}} \in (0, 1]$ 上一致有界，故积分有限。

</details>

---

<a name="sec-23-3"></a>

## 23.3 InfoNCE 互信息下界与 PSD 安全 Fréchet 音频距离（FAD）

本节为[第 7 章](07_audio-understanding-reasoning.md)的 CLAP 对比表征学习、[第 8 章](08_music-sfx-av-generation.md)的音效与音乐评测以及[第 15 章](15_evaluation-benchmarks-selection.md)的 `FAD` 矩阵平方根陷阱补齐严格的信息论与最优传输证明。

<a name="sec-23-3-1"></a>

### 23.3.1 InfoNCE 互信息下界零跳步证明与对称 CLAP 梯度

设音频表征 $A$ 与配对文本表征 $T$ 服从联合分布 $p(a,t)$，互信息定义为 $I(A;T) = \mathbb{E}_{p(a,t)}[\ln\frac{p(a,t)}{p(a)p(t)}]$。在 batch size 为 $K$ 的对比批次中，给定锚点音频 $a$，批次包含 1 个真实正例 $t_1 \sim p(t\mid a)$ 与 $K-1$ 个独立负例 $t_2,\dots,t_K \stackrel{\mathrm{i.i.d.}}{\sim} p(t)$。对任意打分函数 $f(a,t)$，InfoNCE 损失写为：

$$\mathcal{L}_{\mathrm{InfoNCE}}(f; K) = -\mathbb{E}\!\left[\ln\frac{e^{f(a, t_1)}}{e^{f(a, t_1)} + \sum_{j=2}^{K} e^{f(a, t_j)}}\right] \tag{23-24}$$

先求给定 $K$ 时的贝叶斯最优打分函数 $f^*$。设正例位置先验均匀 $P(\text{pos}=m)=1/K$ 且边际密度 $p(t_j)>0$，按贝叶斯定理展开第 1 项为正例的后验并在分子分母同除 $\prod_{j=1}^K p(t_j)$：

$$P(\text{pos}=1 \mid a, t_{1:K}) = \frac{p(t_1\mid a)\prod_{j=2}^K p(t_j)}{\sum_{m=1}^K p(t_m\mid a)\prod_{j\ne m} p(t_j)} = \frac{\dfrac{p(t_1\mid a)}{p(t_1)}}{\sum_{m=1}^K \dfrac{p(t_m\mid a)}{p(t_m)}} \tag{23-25}$$

交叉熵在预测概率与真实后验一致时达到全局极小值，因此最优打分函数满足 $e^{f^*(a,t)} \propto \frac{p(t\mid a)}{p(t)} = \frac{p(a,t)}{p(a)p(t)}$。下面借助 Poole 等人（2019）的可交换性技巧与 Donsker–Varadhan 变分恒等式，对**任意**打分函数 $f(a,t)$ 证明严格的**非渐近互信息下界**。

记批次联合分布为 $P = p(a, t_1)\prod_{j=2}^K p(t_j)$，将正例解耦后的乘积参考分布为 $Q = p(a)\prod_{m=1}^K p(t_m)$，并定义上界为 $\ln K$ 的对数比函数 $g(a, t_1; t_{2:K}) = \ln\frac{K\, e^{f(a, t_1)}}{\sum_{m=1}^K e^{f(a, t_m)}}$。

在 $Q$ 下 $t_1,\dots,t_K$ 独立同分布且与 $a$ 独立，利用对称可交换性把 $K$ 倍第 $1$ 项拆成 $K$ 项之和，得 $\mathbb{E}_Q[e^g] = K\,\mathbb{E}_Q\!\left[\frac{e^{f(a, t_1)}}{\sum_{j=1}^K e^{f(a, t_j)}}\right] = \sum_{m=1}^K \mathbb{E}_Q\!\left[\frac{e^{f(a, t_m)}}{\sum_{j=1}^K e^{f(a, t_j)}}\right] = \mathbb{E}_Q[1] = 1$，故 $\ln\mathbb{E}_Q[e^g] = 0$。

先用三行初等推导自证 **Donsker–Varadhan 上界方向**（无需当黑盒引用）：设互信息有限，可测函数 $h$ 在 P 下可积，且其指数在 Q 下的期望有限且严格为正。构造归一化指数倾斜分布 $\mathrm{d}\tilde{Q} = \frac{e^h}{\mathbb{E}_Q[e^h]}\,\mathrm{d}Q$，由吉布斯不等式（KL 散度非负）展开：

$$0 \le D_{\mathrm{KL}}\!\left(P \,\|\, \tilde{Q}\right) = \mathbb{E}_P\!\left[\ln\frac{\mathrm{d}P}{\mathrm{d}Q} - h + \ln\mathbb{E}_Q[e^h]\right] = D_{\mathrm{KL}}(P \,\|\, Q) - \mathbb{E}_P[h] + \ln\mathbb{E}_Q[e^h],$$

移项即可得 $\mathbb{E}_P[h] - \ln\mathbb{E}_Q[e^h] \le D_{\mathrm{KL}}(P \,\|\, Q)$。又因 $P$ 与 $Q$ 密度比中 $\prod_{j=2}^K p(t_j)$ 分子分母精确相消，$D_{\mathrm{KL}}(P \,\|\, Q) = I(A; T_1 \mid T_{2:K}) = I(A; T)$。将 $h = g$ 代入即证：

$$\begin{aligned}
\ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f; K)
&= \mathbb{E}_{P}\!\left[g(a, t_1; t_{2:K})\right] - \ln\mathbb{E}_{Q}\!\left[e^{g(a, t_1; t_{2:K})}\right] \\
&\le D_{\mathrm{KL}}\!\left(P \,\|\, Q\right) = I(A; T_1 \mid T_{2:K}) = I(A; T).
\end{aligned} \tag{23-26}$$

在上述采样假设下，对期望损失有限的打分函数 $f$，由交叉熵非负及式 `(23-26)` 有 $\ln K-\mathcal L_{\mathrm{InfoNCE}}\le\min(I(A;T),\ln K)$。常数打分给出零。若函数族含常数，则在该族上取下界的上确界至少为零。

取独立的 $A,T$，令 $K=2$，两个候选均为独立公平二元变量，打分 $f(a,t)=t$。四种等概率配对的平均损失为 $[2\ln2+\ln(1+e)+\ln(1+e^{-1})]/4\approx0.753204$，下界为 $-0.060057$。独立情形只有最优下界必为零。

在 CLAP 对称对比训练中，设 $\mathbf{u}_a, \mathbf{v}_{t_j} \in \mathbb{S}^{d-1}$ 为单位 $\ell_2$ 归一化嵌入（$\|\mathbf{u}_a\|_2 = \|\mathbf{v}_{t_j}\|_2 = 1$），采用温度缩放余弦相似度 $f(a,t) = \mathbf{u}_a^\top \mathbf{v}_t / T_{\mathrm{temp}}$，并记 Softmax 混淆概率为 $p_{1j} = \frac{\exp(f(a, t_j))}{\sum_{m=1}^K \exp(f(a, t_m))}$。单行损失对归一化嵌入 $\mathbf{u}_a$ 的梯度写为：

$$\frac{\partial \mathcal{L}_{\mathrm{InfoNCE}}}{\partial \mathbf{u}_a} = \frac{1}{T_{\mathrm{temp}}}\!\left(\sum_{j=1}^{K} p_{1j}\,\mathbf{v}_{t_j} - \mathbf{v}_{t_1}\right) \tag{23-27}$$

该梯度呈现清晰的几何拉力：将音频向量 $\mathbf{u}_a$ 拉向真实正例文本 $\mathbf{v}_{t_1}$，同时按当前混淆概率 $p_{1j}$ 推开最易混淆的困难负例。

**退化极限与二维向量高斯精确核验**：当 $A \perp T$ 时，$I(A;T) = 0$，常打分 $f^* \equiv 0$ 给出 $\mathcal{L}_{\mathrm{InfoNCE}} = \ln K$，下界精确为 `0.0`（`verify_gate3.py` 误差 `0.0`）。

对于各为二维的相关标准高斯向量对 $A, T \in \mathbb{R}^2$（联合构成四维高斯，即两组独立、相关系数 $\rho = 0.85$ 的一元正态对），每维互信息为 $-\frac{1}{2}\ln(1 - \rho^2) \approx 0.640967\ \mathrm{nats}$，两维相加得 $I(A;T) = -\ln(1 - 0.85^2) = \mathbf{1.281934\ \mathrm{nats}}$。

注意该设定对应 `verify_gate3.py` 中的 `d_mi = 2`，与一维标量二元正态的 $-\frac{1}{2}\ln(1-\rho^2)$ 相差 $2\times$。实测 InfoNCE 下界随 batch size 单调收紧：$K=4$ 得 **`0.762909`**、$K=16$ 得 **`1.121021`**、$K=64$ 得 **`1.251332`**，全数严格低于真值并稳步逼近。

<a name="sec-23-3-2"></a>

### 23.3.2 高斯 2-Wasserstein 距离（FAD）推导与秩亏 PSD 安全特征分解

**1D 标量 FAD 热身**：进入高维矩阵平方根之前，先看最简单的一维标量高斯 $P_r = \mathcal{N}(\mu_r, \sigma_r^2)$ 与 $P_g = \mathcal{N}(\mu_g, \sigma_g^2)$。把参考分布搬运到生成分布的最优单调映射是线性拉伸 $y = \mu_g + \frac{\sigma_g}{\sigma_r}(x - \mu_r)$，其平方传输代价写为：

$$W_2^2(P_r, P_g) = (\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2 = (\mu_r - \mu_g)^2 + \sigma_r^2 + \sigma_g^2 - 2\sigma_r\sigma_g.$$

推到 $d$ 维后，协方差矩阵 $\boldsymbol{\Sigma}_r, \boldsymbol{\Sigma}_g$ 通常不可交换，因此标量交叉项 $2\sigma_r\sigma_g$ 会推广为对称矩阵平方根的迹 $2\operatorname{Tr}((\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2})^{1/2})$。

下面给出完整的 $d$ 维多元高斯推导：设参考集与生成集音频嵌入服从 $P_r = \mathcal{N}(\boldsymbol{\mu}_r, \boldsymbol{\Sigma}_r)$ 与 $P_g = \mathcal{N}(\boldsymbol{\mu}_g, \boldsymbol{\Sigma}_g)$，平方 2-Wasserstein 距离定义为一切联合耦合 $\gamma \in \Pi(P_r, P_g)$ 下欧氏平方传输代价的下确界：

$$W_2^2(P_r, P_g) = \inf_{\gamma \in \Pi(P_r, P_g)} \mathbb{E}_{(\mathbf{x},\mathbf{y})\sim\gamma}\!\left[\|\mathbf{x} - \mathbf{y}\|_2^2\right] \tag{23-28}$$

将随机变量中心化为 $\tilde{\mathbf{x}} = \mathbf{x} - \boldsymbol{\mu}_r$ 与 $\tilde{\mathbf{y}} = \mathbf{y} - \boldsymbol{\mu}_g$，交叉项 $\mathbb{E}[(\boldsymbol{\mu}_r - \boldsymbol{\mu}_g)^\top(\tilde{\mathbf{x}} - \tilde{\mathbf{y}})] = 0$ 精确消去。

任意耦合 $\gamma$ 的传输代价仅通过交叉协方差 $\mathbf{C}_\gamma = \mathbb{E}_\gamma[\tilde{\mathbf{x}}\tilde{\mathbf{y}}^\top]$ 决定，由此得到 Gelbrich 下界：

$$W_2^2(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r) + \operatorname{Tr}(\boldsymbol{\Sigma}_g) - 2\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C}) \tag{23-29}$$

先假定协方差严格正定 $\boldsymbol{\Sigma}_r, \boldsymbol{\Sigma}_g \succ \mathbf{0}$（秩亏半正定情形由加 $\varepsilon\mathbf{I}$ 的连续极限或广义逆延续）。交叉协方差阵 $\mathbf{C} = \mathbb{E}[\tilde{\mathbf{x}}\tilde{\mathbf{y}}^\top]$ 受限于联合协方差块矩阵半正定条件，由舒尔补等价表示为：

$$\begin{bmatrix} \boldsymbol{\Sigma}_r & \mathbf{C} \\ \mathbf{C}^\top & \boldsymbol{\Sigma}_g \end{bmatrix} \succeq \mathbf{0} \iff \boldsymbol{\Sigma}_g - \mathbf{C}^\top \boldsymbol{\Sigma}_r^{-1} \mathbf{C} \succeq \mathbf{0} \tag{23-30}$$

令 $\mathbf{U} = \boldsymbol{\Sigma}_r^{-1/2}\mathbf{C}$，上述半正定条件等价于 $\mathbf{U}^\top\mathbf{U} \preceq \boldsymbol{\Sigma}_g$，故 $\mathbf{V} = \mathbf{U}\boldsymbol{\Sigma}_g^{-1/2}$ 满足谱范数收缩界 $\|\mathbf{V}\|_2 \le 1$（即 $\mathbf{U} = \mathbf{V}\boldsymbol{\Sigma}_g^{1/2}$）。

对 $\mathbf{A} = \boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}$ 作奇异值分解 $\mathbf{A} = \mathbf{P}\mathbf{S}\mathbf{Q}^\top$（奇异值 $s_i \ge 0$），记 $\mathbf{W} = \mathbf{Q}^\top\mathbf{V}\mathbf{P}$。

因 $\|\mathbf{W}\|_2 = \|\mathbf{V}\|_2 \le 1$，由柯西-施瓦茨不等式每个对角元满足 $W_{ii} = \mathbf{e}_i^\top \mathbf{W}\mathbf{e}_i \le \|\mathbf{W}\mathbf{e}_i\|_2 \le 1$，由此直接证出冯·诺依曼迹上界：

$$\operatorname{Tr}(\mathbf{V}\mathbf{A}) = \operatorname{Tr}(\mathbf{Q}^\top\mathbf{V}\mathbf{P}\mathbf{S}) = \sum_{i=1}^{d} W_{ii}\,s_i \le \sum_{i=1}^{d} s_i = \bigl\|\mathbf{A}\bigr\|_*.$$

代入 $\mathbf{C} = \boldsymbol{\Sigma}_r^{1/2}\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}$ 并结合核范数定义 $\|\mathbf{A}\|_* = \operatorname{Tr}((\mathbf{A}^\top\mathbf{A})^{1/2})$：

$$\operatorname{Tr}(\mathbf{C}) = \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r^{1/2}\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\right) = \operatorname{Tr}\!\left(\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\right) \le \bigl\|\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\bigr\|_* = \operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right) \tag{23-31}$$

取显式极分解正交因子 $\mathbf{V}^* = \mathbf{Q}\mathbf{P}^\top$ 时有 $\mathbf{W} = \mathbf{I}_d$，等号精确成立并给出 $\mathbf{C}^* = \boldsymbol{\Sigma}_r^{1/2}(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2})^{1/2}\boldsymbol{\Sigma}_r^{-1/2}$。

记对称阵 $\mathbf{B} = \boldsymbol{\Sigma}_r^{-1/2}(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2})^{1/2}\boldsymbol{\Sigma}_r^{-1/2}$。

线性高斯映射 $\mathbf{T}^*(\mathbf{x}) = \boldsymbol{\mu}_g + \mathbf{B}(\mathbf{x}-\boldsymbol{\mu}_r)$ 满足 $\operatorname{Cov}(\mathbf{T}^*(\mathbf{x})) = \mathbf{B}\boldsymbol{\Sigma}_r\mathbf{B} = \boldsymbol{\Sigma}_g$，精确达到 Gelbrich 下界。

由 $(\boldsymbol{\Sigma}_r+\varepsilon\mathbf{I})^{1/2}(\boldsymbol{\Sigma}_g+\varepsilon\mathbf{I})(\boldsymbol{\Sigma}_r+\varepsilon\mathbf{I})^{1/2}$ 在 $\varepsilon\to 0^+$ 时的特征值连续性，不含逆矩阵的 **Fréchet 音频距离（FAD）**在秩亏半正定情形下依然严格成立：

$$\mathrm{FAD}(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right) \tag{23-32}$$

**极小对角高斯手算例**：取 $\boldsymbol{\mu}_r = [0, 1, -0.5, 0.2]^\top$、$\boldsymbol{\mu}_g = [0.5, 0.2, -0.5, 0.7]^\top$，对角方差 $\boldsymbol{\lambda}_r = [1, 4, 9, 0.25]$ 与 $\boldsymbol{\lambda}_g = [4, 1, 16, 0.25]$。均值平方距为 $0.25 + 0.64 + 0 + 0.25 = 1.14$，协方差标准差平方和为 $(1-2)^2 + (2-1)^2 + (3-4)^2 + 0 = 3.00$，精确总和为 **`4.140000`**。

**为何不可直接计算非对称积 $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ 的平方根？** 尽管 $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ 与实对称半正定阵 $\mathbf{M} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$ 相似且理论特征值全非负，但当测试集样本数少于嵌入维度（$n < d$，秩亏）时，浮点舍入会导致非对称特征值求解器产生微负实根或复共轭对，污染平方根虚部。

规范实现先对对称化 $\boldsymbol{\Sigma}_r$ 做谱分解求 $\boldsymbol{\Sigma}_r^{1/2}$，记中间矩阵 $\tilde{\mathbf{M}} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$，再显式对称化 $\mathbf{M} = \frac{1}{2}(\tilde{\mathbf{M}} + \tilde{\mathbf{M}}^\top)$，调用对称求解器 `eigvalsh` 并执行非负截断 $\lambda_k^+ = \max(\lambda_k, 0)$。

`verify_gate3.py` 全面核验了该算法：对角算例数值误差精确为 **`0.0`**；随机满秩对称误差与自距误差均 **`< 1e-13`**（实测 `2.1e-14`～`7.1e-14`）；在 $n=5 < d=12$ 秩亏压力测试中，非对称求解器确实触发负根或复根，而对称截断稳健吸收 `-4.3e-16`～`-2.4e-16` 级浮点微负特征值，稳定输出实值非负 FAD **`17.785776`**。

<a name="sec-23-3-3"></a>

### 23.3.3 有限样本 $\widehat{\mathrm{FAD}}(n)$ 期望偏差方向的联合凹性证明

[第 15 章](15_evaluation-benchmarks-selection.md) 讨论小样本 FAD 外推。此处先问，在相同采样条件下重复估计，平均值会偏向哪一侧？

假设参考组和生成组相互独立，各组内独立同分布，二阶矩有限，样本量 $n_r,n_g\ge2$。两组分别使用样本均值和以各自 $n-1$ 为分母的无偏样本协方差。展开均值差的平方，利用均值误差期望为零及组间独立性，得到

$$\mathbb{E}\!\left[\|\hat{\boldsymbol{\mu}}_r - \hat{\boldsymbol{\mu}}_g\|_2^2\right] = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_r)}{n_r} + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_g)}{n_g} \tag{23-33}$$

再看交叉项 $-2\operatorname{Tr}((\widehat{\boldsymbol{\Sigma}}_r^{1/2}\widehat{\boldsymbol{\Sigma}}_g\widehat{\boldsymbol{\Sigma}}_r^{1/2})^{1/2})$。

由式 `(23-30)`–`(23-31)` 的半定规划变分表示，保真度泛函 $\Phi(\mathbf{X}, \mathbf{Y}) = \operatorname{Tr}((\mathbf{X}^{1/2}\mathbf{Y}\mathbf{X}^{1/2})^{1/2})$ 是线性目标 $\operatorname{Tr}(\mathbf{C})$ 在半正定块约束下的上确界。

直接验证其联合凹性：半正定锥是凸集，对任意 $\lambda \in [0, 1]$ 与两组可行块矩阵，其凸组合仍半正定，故 $\lambda\mathbf{C}_1 + (1-\lambda)\mathbf{C}_2$ 对凸组合协方差依然可行。这即证明 $\Phi$ 在 $\mathbb{S}_+^d \times \mathbb{S}_+^d$ 上**联合凹**（等价于 Uhlmann–Lieb 定理）；对其应用多元琴生不等式：

$$\mathbb{E}\!\left[\Phi\!\left(\widehat{\boldsymbol{\Sigma}}_r,\, \widehat{\boldsymbol{\Sigma}}_g\right)\right] \le \Phi\!\left(\mathbb{E}[\widehat{\boldsymbol{\Sigma}}_r],\, \mathbb{E}[\widehat{\boldsymbol{\Sigma}}_g]\right) = \Phi(\boldsymbol{\Sigma}_r,\, \boldsymbol{\Sigma}_g) \tag{23-34}$$

交叉项系数为负，协方差的两个迹项又无偏，合并式 `(23-33)` 与 `(23-34)` 得 $\mathbb E[\widehat{\mathrm{FAD}}]\ge\mathrm{FAD}_\infty$。这是重复抽样的平均结果，单次估计可以偏低。两组都恒为同一常数时两边均为零。

若两组各取两个独立标准正态样本，均值项的期望为 $1$。每组样本标准差 $S=|X_1-X_2|/\sqrt2$ 与标准正态的绝对值同分布，故 $\mathbb ES=\sqrt{2/\pi}$，$\mathbb ES^2=1$。协方差项为 $(S_r-S_g)^2$，期望 $2-4/\pi$，合计 $3-4/\pi$。

联合凹性只确定偏差方向，不能确定维度依赖或二阶余项。若尝试按 $1/n$ 线性外推，应固定嵌入维度和两组样本量比例，改变样本量重复抽样，检查拟合残差与截距稳定性。

> **本节失效边界**：InfoNCE 互信息下界无法越过 $\ln K$ 天花板，小批量对比训练难以区分高互信息声学细节；FAD 依赖嵌入空间的单一多元高斯假设，若生成音频分布呈多峰或以 16 kHz VGGish 特征评测 48 kHz 宽带音乐，FAD 均可能漏报严重听感缺陷。

<a id="e23-03"></a>

#### E23-03：定理证明与退化边界核验（§23.3 · 机器核验 `--exercise E23-03`）

**问题**：若某 CLAP 音频-文本任务的真实互信息为 $I(A;T) = 5.0\ \mathrm{nats}$，而训练 batch size 仅设为 $K = 32$，InfoNCE 下界 $\ln K - \mathcal{L}_{\mathrm{InfoNCE}}$ 受候选数限制，不能超过多少？

<details>
<summary>💡 提示</summary>

回顾 §23.3 InfoNCE 互信息下界公式 $I(A; T) \ge \ln K - \mathcal{L}_{\mathrm{InfoNCE}}$，思考多分类交叉熵损失 $\mathcal{L}_{\mathrm{InfoNCE}}$ 的非负下界。

</details>

<details>
<summary>🔑 关键一步</summary>

由于 $K$ 选 $1$ 归一化 Softmax 交叉熵恒满足 $\mathcal{L}_{\mathrm{InfoNCE}} \ge 0$（仅在正例概率趋近 $1$ 时取极限 $0$），下界表达式被批内候选数上界 $\ln K$ 硬性封顶。

</details>

<details>
<summary>✅ 最终答案</summary>

InfoNCE 下界不超过 $\ln 32 \approx \mathbf{3.4657\ \mathrm{nats}}$（受 $K=32$ 的对数天花板限制）；要触及真实互信息 $5.0\ \mathrm{nats}$，需把候选池扩至 $K \ge \lceil e^5 \rceil = \mathbf{149}$。候选数达到这个门槛只是必要条件，不能保证下界紧致。

</details>

---

<a name="sec-23-4"></a>

## 23.4 一阶全景声（FOA）有功声强矢量与 $\mathrm{SO}(3)$ 旋转等变性

本节建立本教程[第 18 章](18_spatial-array-enhancement-bridge.md)空间音频大模型与姊妹书《麦克风阵列信号处理》之间的严格数学桥梁，零跳步推导 AmbiX（ACN/SN3D）一阶全景声的有功声强方向估计、声场扩散度、三维特殊正交群 $\mathrm{SO}(3)$ 上的一阶 Wigner-D 旋转等变性，以及通道相移破坏闭式上界。

<a name="sec-23-4-1"></a>

### 23.4.1 声学物理直觉与 AmbiX（ACN/SN3D）四通道编码

单声道麦克风只采样空间某点的标量声压，把来自四面八方的声波混为一维序列，先天丢失方位信息。**一阶全景声（First-Order Ambisonics, FOA）**在同一参考点同步观测零阶全向声压与沿三维正交轴的一阶偶极子声压梯度，在物理上完整刻画了局部声压与空气质点振速。

遵循空间音频大模型统一的 **AmbiX（ACN 通道序 / SN3D 半归一化）** 标准：记远场声源单位方向矢量为 $\vec{u} = [\cos\theta\cos\phi,\; \cos\theta\sin\phi,\; \sin\theta]^\top \in \mathbb{S}^2$（方位角 $\phi$、俯仰角 $\theta$），声源短时傅里叶复包络为 $S(k,\ell)$。四个实球谐通道按磁量子数 $m = -1, 0, +1$ 递增排成 ACN 编号 $0,1,2,3$，恰好对应 $\mathbf{b}_{\mathrm{FOA}} = [W_{\mathrm{FOA}}, Y, Z, X]^\top$：

$$\mathbf{b}_{\mathrm{FOA}}(k,\ell) = \begin{bmatrix} W_{\mathrm{FOA}}(k,\ell) \\ Y(k,\ell) \\ Z(k,\ell) \\ X(k,\ell) \end{bmatrix} = \begin{bmatrix} 1 \\ \cos\theta\sin\phi \\ \sin\theta \\ \cos\theta\cos\phi \end{bmatrix} S(k,\ell) = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} S(k,\ell) \tag{23-35}$$

由线性化欧拉动量方程 $\rho_0 \frac{\partial \vec{v}}{\partial t} = -\nabla p$，远场平面波满足声压 $P(k,\ell) \propto W_{\mathrm{FOA}}(k,\ell)$ 与归一化质点振速矢量 $\vec{V}(k,\ell) = [X(k,\ell), Y(k,\ell), Z(k,\ell)]^\top = \vec{u}\,S(k,\ell)$ 严格同相。

<a name="sec-23-4-2"></a>

### 23.4.2 有功声强矢量、精确波达方向（DOA）与扩散度界限证明

在 AmbiX SN3D 统一归一化口径下，于时频点 $[k,\ell]$ 定义归一化**有功声强矢量** $\vec{I}_a$ 与声场总能量密度 $E$；若直接代入未换算的 FuMa $W_{\mathrm{FuMa}}=W_{\mathrm{FOA}}/\sqrt{2}$，压力项会少一半能量并破坏下述能量界：

$$\vec{I}_a(k,\ell) = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*(k,\ell)\,\vec{V}(k,\ell)\right\} = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\begin{bmatrix} X \\ Y \\ Z \end{bmatrix}\right\}, \qquad E(k,\ell) = \frac{1}{2}\!\left(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2\right) \tag{23-36}$$

对任意复杂声场，先由复向量实部模长界 $\|\operatorname{Re}\mathbf{z}\|_2 \le \|\mathbf{z}\|_2$ 与标量齐次性 $\|W_{\mathrm{FOA}}^*\vec{V}\|_2 = |W_{\mathrm{FOA}}|\|\vec{V}\|_2$，再套用算术-几何均值不等式，证明有功声强模长恒以总能量密度为上界：

$$\|\vec{I}_a\|_2 = \left\|\operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\vec{V}\right\}\right\|_2 \le \lvert W_{\mathrm{FOA}}\rvert\,\|\vec{V}\|_2 \le \frac{1}{2}\!\left(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2\right) = E \tag{23-37}$$

对能量取平均，再用三角不等式约束平均声强的模。当平均能量有限且为正时，定义无量纲**声场扩散度** $\psi$：

$$\psi = 1 - \frac{\|\mathbb{E}[\vec{I}_a]\|_2}{\mathbb{E}[E]} \in [0, 1] \tag{23-38}$$

检验两个核心物理退化极限：第一，自由场单一平面波代入式 `(23-35)` 得 $\vec{I}_a = \lvert S\rvert^2 \vec{u}$ 且 $E = \lvert S\rvert^2$，故 $\psi = 0$，且 $\hat{\vec{u}} = \vec{I}_a / \|\vec{I}_a\|_2$ 精确还原方位角 $\hat{\phi} = \operatorname{atan2}(\hat{u}_y, \hat{u}_x)$ 与俯仰角 $\hat{\theta} = \arcsin(\hat{u}_z)$。

第二，三维各向同性扩散混响场由沿 $\pm x, \pm y, \pm z$ 射入的六束互不相关等能量平面波叠加而成，成对反相偶极子令 $\mathbb{E}[\vec{I}_a] = \mathbf{0}$ 而 $\mathbb{E}[E] > 0$，因此 $\psi$ 精确收敛至 $1$。`verify_gate3.py` 在 $(\phi=37^\circ, \theta=22^\circ)$ 上验证自由场 DOA 误差 **`3.55e-15°`**、自由场扩散度 **`0.0`**，正交六波扩散场扩散度精确为 **`1.0`**。

<a name="sec-23-4-3"></a>

### 23.4.3 $\mathrm{SO}(3)$ Wigner-D 旋转等变性与编解码相位破坏上界

**先看双角度直观热身（$0^\circ$ vs. $90^\circ$）再学群旋转**：设水平面（$\theta = 0^\circ$）上一台扬声器发出复包络为 $S$ 的声音。位于正前方 $\phi = 0^\circ$（$\vec{u} = [1, 0, 0]^\top$）时，式 `(23-35)` 编码为 $[1, 0, 0, 1]^\top S$，能量集中在 $X$ 通道、$Y = 0$。

逆时针转到正左方 $\phi = 90^\circ$（$\vec{u}' = [0, 1, 0]^\top$）时，编码变为 $[1, 1, 0, 0]^\top S$：全向 $W_{\mathrm{FOA}} = S$ 与竖直 $Z = 0$ 不变，能量干净地从 $X$ 切到 $Y$。

所谓**旋转等变性（Rotational Equivariance）**，大白话就是：**“先把空间中的声源（或听者头部）旋转 $\mathbf{R}$ 再录成四通道，与先录成四通道再左乘一个固定的 $4\times 4$ 正交矩阵 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$，结果分毫不差。”**

下面推广至任意三维旋转 $\mathbf{R} \in \mathrm{SO}(3)$，即满足正交性 $\mathbf{R}^\top\mathbf{R} = \mathbf{I}_3$ 与右手系行列式 $\det\mathbf{R} = +1$，声源方向随之旋转为 $\vec{u}' = \mathbf{R}\vec{u}$。记从笛卡尔序 $[X, Y, Z]^\top$ 到 AmbiX ACN 偶极子序 $[Y, Z, X]^\top$ 的置换矩阵 $\mathbf{P}_{\mathrm{acn}}$：

$$\begin{aligned}
\mathbf{P}_{\mathrm{acn}} &= \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad \mathbf{D}^{(1)}(\mathbf{R}) = \mathbf{P}_{\mathrm{acn}}\,\mathbf{R}\,\mathbf{P}_{\mathrm{acn}}^\top \in \mathrm{SO}(3), \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) &= \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{D}^{(1)}(\mathbf{R}) \end{bmatrix} \in \mathrm{SO}(4)
\end{aligned} \tag{23-39}$$

其中 $\mathbf{P}_{\mathrm{acn}}$ 为偶置换三轮换，故 $\det(\mathbf{P}_{\mathrm{acn}})=+1$，从而 $\det(\mathbf{D}^{(1)}(\mathbf{R}))=\det(\mathbf{R})=+1$ 且满足群同态 $\mathbf{D}^{(1)}(\mathbf{R}_1\mathbf{R}_2)=\mathbf{D}^{(1)}(\mathbf{R}_1)\mathbf{D}^{(1)}(\mathbf{R}_2)$。

一阶偶极子块 $\mathbf{D}^{(1)}(\mathbf{R})$ 与零阶标量 $1$ 拼成 $4\times 4$ 块对角旋转阵 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$，与第 18 章式 `(18-21)` 严格一致。核对前文 $0^\circ \to 90^\circ$ 热身例：绕 $Z$ 轴逆时针转 $\pi/2$ 时，$\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_z(\pi/2))$ 精确把 $[1, 0, 0, 1]^\top S$ 映射为 $[1, 1, 0, 0]^\top S$。

下面对任意 $\mathbf{R} \in \mathrm{SO}(3)$ 零跳步证明 **AmbiX 一阶旋转等变性**与**有功声强范数守恒律**：

$$\begin{aligned}
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\,\mathbf{b}_{\mathrm{FOA}}(\vec{u})
&= \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{P}_{\mathrm{acn}}\mathbf{R}\mathbf{P}_{\mathrm{acn}}^\top \end{bmatrix}
\begin{bmatrix} 1 \\ \mathbf{P}_{\mathrm{acn}}\vec{u} \end{bmatrix} S
= \begin{bmatrix} 1 \\ \mathbf{P}_{\mathrm{acn}}\mathbf{R}(\mathbf{P}_{\mathrm{acn}}^\top \mathbf{P}_{\mathrm{acn}})\vec{u} \end{bmatrix} S \\
&= \begin{bmatrix} 1 \\ \mathbf{P}_{\mathrm{acn}}(\mathbf{R}\vec{u}) \end{bmatrix} S
= \mathbf{b}_{\mathrm{FOA}}(\mathbf{R}\vec{u}).
\end{aligned} \tag{23-40}$$

全向通道 $W_{\mathrm{FOA}}$ 在一切三维旋转下严格不变，偶极子振速矢量满足 $\vec{V}' = \mathbf{R}\vec{V}$。因 $\mathbf{R}$ 为实矩阵、可与取实部算子 $\operatorname{Re}\{\cdot\}$ 交换，由此导出有功声强协变律与欧氏范数守恒律：

$$\vec{I}_a' = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^* (\mathbf{R}\vec{V})\right\} = \mathbf{R}\,\vec{I}_a, \qquad \|\vec{I}_a'\|_2 = \sqrt{\vec{I}_a^\top \mathbf{R}^\top \mathbf{R}\vec{I}_a} = \|\vec{I}_a\|_2 \tag{23-41}$$

进一步定量刻画普通非保相编解码器对空间声场的破坏。若四个通道被独立量化且相对 $W_{\mathrm{FOA}}$ 引入逐通道相位误差 $\Delta\phi_x, \Delta\phi_y, \Delta\phi_z$，代入式 `(23-36)` 并用欧拉公式 $\operatorname{Re}\{e^{\mathrm{j}\Delta\phi_c}\} = \cos(\Delta\phi_c)$ 得出实部衰减公式：

$$\hat{I}_{a,c} = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\, u_c\, S\, e^{\mathrm{j}\Delta\phi_c}\right\} = \lvert S\rvert^2\, u_c \cos(\Delta\phi_c), \qquad c \in \{x, y, z\} \tag{23-42}$$

可见一旦某通道相对相位漂移达到 $\pm\pi/2$，该轴方向分量彻底归零；漂移超过 $\pi/2$ 甚至导致声源方向镜像翻转。最极端地，将 FOA 下混为单声道（抹除 $Y,Z,X$）则令 $\vec{I}_a^{\mathrm{mono}} = \mathbf{0}$、$\psi = 1.0$。

`verify_gate3.py` 对任意欧拉旋转（$48^\circ, -27^\circ, 63^\circ$）验证了正交误差 **`<= 4.5e-16`**、行列式 **`1.0`**、旋转等变误差 **`<= 4.5e-16`**、声强协变误差 **`< 1.5e-16`**、范数守恒误差 **`<= 1.2e-16`**，以及单声道下混强度精确归 **`0.0`**。

> **本节失效边界**：在近场声源或强早期反射混响条件下，声压与质点振速存在显著正交相位差，此时无功声强 $\vec{I}_r = \operatorname{Im}\{W_{\mathrm{FOA}}^*\vec{V}\}$ 不再为零，单帧有功声强波达方向会出现明显偏折，须结合扩散度门控或多帧高阶球谐（HOA）联合建模。

<a name="sec-23-4-4"></a>

### 23.4.4 FuMa 到 AmbiX 通道换算矩阵与高阶全景声（HOA）推广接口

工程上对接早期声学数据集（例如采用传统 Furse–Malham 规范的经典声场录音）与现代空间音频大模型（默认 AmbiX ACN/SN3D）时，必须执行严格的四通道线性换算。FuMa 将全向通道缩放为 $W_{\mathrm{FuMa}} = W_{\mathrm{FOA}} / \sqrt{2}$ 并按 $[W_{\mathrm{FuMa}}, X, Y, Z]^\top$ 排序，二者精确转换矩阵为：

$$\mathbf{b}_{\mathrm{AmbiX}} = \begin{bmatrix} W_{\mathrm{FOA}} \\ Y \\ Z \\ X \end{bmatrix} = \begin{bmatrix}
\sqrt{2} & 0 & 0 & 0 \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1 \\
0 & 1 & 0 & 0
\end{bmatrix}
\begin{bmatrix} W_{\mathrm{FuMa}} \\ X \\ Y \\ Z \end{bmatrix} = \mathbf{T}_{\mathrm{FuMa}\to\mathrm{AmbiX}}\,\mathbf{b}_{\mathrm{FuMa}} \tag{23-43}$$

若将一阶全景声推广至 $N$ 阶球谐展开（Higher-Order Ambisonics, HOA），每个阶数 $n \in \{0, 1, \dots, N\}$ 包含 $2n + 1$ 个正交球谐基函数，总通道数为 $\sum_{n=0}^N (2n + 1) = (N + 1)^2$。在三维旋转 $\mathbf{R} \in \mathrm{SO}(3)$ 作用下，不同阶数子空间彼此不发生串扰，总旋转算子保持优美的**块对角 Wigner-D 结构**：

$$\mathbf{D}_{\mathrm{HOA}}^{(N)}(\mathbf{R}) = \operatorname{diag}\!\Big(1,\; \mathbf{D}^{(1)}(\mathbf{R}),\; \mathbf{D}^{(2)}(\mathbf{R}),\; \dots,\; \mathbf{D}^{(N)}(\mathbf{R})\Big) \in \mathrm{SO}\!\bigl((N+1)^2\bigr) \tag{23-44}$$

当 $N=1$ 时，式 `(23-44)` 给出 $1\oplus3$ 分块表示。相同输入输出表示下，网络算子 $F$ 的等变条件是对任意旋转 $R$ 和输入 $x$ 都有 $F(D(R)x)=D(R)F(x)$。仅在各阶保范无法保证方向正确。

在一阶笛卡尔坐标中取 $F=\operatorname{diag}(1,-1,-1)$，令 $R$ 绕 $z$ 轴正转 $90^\circ$。则 $FR\mathbf e_x=-\mathbf e_y$，$RF\mathbf e_x=\mathbf e_y$，两者范数均为 $1$。恒等算子则与所有旋转交换。核验时应比较对应方向分量。

<a id="e23-04"></a>

#### E23-04：定理证明与退化边界核验（§23.4 · 机器核验 `--exercise E23-04`）

**问题**：若某普通神经音频编解码器独立压缩 FOA 四通道，在 $X$ 通道相对 $W_{\mathrm{FOA}}$ 意外引入了 $120^\circ$（$2\pi/3$）相位滞后，原本位于正前方 $+x$ 的声源在重建后会被定位到哪一侧？

<details>
<summary>💡 提示</summary>

FOA 空间声源方向由有功声强向量 $\vec{I}_a \propto \operatorname{Re}(W_{\mathrm{FOA}}^* \cdot [X, Y, Z]^\top)$ 决定（式 `23-42`），相位差余弦的符号直接支配前后象限。

</details>

<details>
<summary>🔑 关键一步</summary>

将 $X$ 通道相对于 $W_{\mathrm{FOA}}$ 的相位滞后 $\Delta\phi_x = 120^\circ$ 代入 $X$ 轴重建有功声强公式：$\hat{I}_{a,x} = |S|^2 \cos(\Delta\phi_x) = |S|^2 \cos(120^\circ)$。

</details>

<details>
<summary>✅ 最终答案</summary>

$\hat{I}_{a,x} = \mathbf{-\frac{1}{2}|S|^2 < 0}$：有功声强方向符号反转且幅值减半，原本位于正前方（$+x$）的声源会被错误镜像定位至**正后方（$-x$ 侧）**。

</details>

---

<a name="sec-23-5"></a>

## 23.5 G/G/1 Kingman 排队尾延迟与连续时间马尔可夫轮次风险率

本节为[第 9 章](09_full-duplex-dialogue.md)的连续时间全双工轮次动力学与[第 10 章](10_voice-agent-engineering.md)的实时语音智能体并发排队尾延迟提供完整推导，阐明重载利用率下的延迟悬崖与双向交互状态概率的连续时间守恒规律。

<a name="sec-23-5-1"></a>

### 23.5.1 Lindley 递推、M/G/1 精确式与 Kingman 重载排队定律

考虑单台实时语音推理服务节点（例如流式 ASR、Thinker 或声码器服务台）。假设到达间隔和服务耗时各自独立同分布，两个序列相互独立，按到达顺序服务。记相邻请求到达间隔为 $A_n$，其均值为 $1/\lambda$、变异系数平方为 $c_a^2 = \operatorname{Var}(A)/\mathbb{E}[A]^2$；记单请求服务耗时为 $S_n$，其均值为 $\mathbb{E}[S] = 1/\mu$、变异系数平方为 $c_s^2 = \operatorname{Var}(S)/\mathbb{E}[S]^2$；定义系统利用率为 $\rho_{\mathrm{util}} = \lambda\mathbb{E}[S] < 1$。

记第 $n$ 个请求的排队等待时间为 $W_n$，相邻请求满足 **Lindley 递推方程**：

$$W_{n+1} = \max\!\bigl(0,\; W_n + S_n - A_{n+1}\bigr) \tag{23-45}$$

令净增量 $U_n = S_n - A_{n+1}$，其均值为 $\mathbb{E}[U] = \mathbb{E}[S](1 - 1/\rho_{\mathrm{util}}) < 0$，方差为 $\sigma_U^2 = \operatorname{Var}(S) + \operatorname{Var}(A)$。引入 GPU 服务台算完上一请求后干等下一请求到达的**空闲时长** $I_n = \max(0, -(W_n + U_n))$：若 $W_n + U_n \ge 0$ 则服务台没有空闲间隔，等号处下个请求恰好无需等待（$I_n=0$），反之服务台会空闲（$W_{n+1}=0$），故恒满足 $W_{n+1} - I_n = W_n + U_n$ 且互斥积 $W_{n+1}I_n \equiv 0$。

假定稳态等待时间具有有限二阶矩 $\mathbb{E}[W^2] < \infty$。因第 $n$ 个请求的等待时间 $W_n$ 仅取决于先前到达与服务历史，故与 $U_n = S_n - A_{n+1}$ 相互独立，从而 $\mathbb{E}[W_n U_n] = \mathbb{E}[W]\mathbb{E}[U]$。两边平方并在稳态 $W_{n+1} \stackrel{d}{=} W_n$ 下取期望：

$$\begin{aligned}
\mathbb{E}[W^2] + \mathbb{E}[I^2]
&= \mathbb{E}[W^2] + 2\,\mathbb{E}[W]\,\mathbb{E}[U] + \mathbb{E}[U^2] \\
\Longrightarrow\quad \mathbb{E}[W] &= \frac{\mathbb{E}[U^2] - \mathbb{E}[I^2]}{-2\,\mathbb{E}[U]} = \frac{\sigma_U^2 + (\mathbb{E}[U])^2 - \mathbb{E}[I^2]}{2\,(1/\lambda - \mathbb{E}[S])}.
\end{aligned} \tag{23-46}$$

**关键桥接：为何从式 `(23-46)` 到 `(23-47)` 会把 $c_a^2 / \rho_{\mathrm{util}}$ 校准成 $\rho_{\mathrm{util}}\,c_a^2$？** 把 $\sigma_U^2 = (c_s^2 + c_a^2 / \rho_{\mathrm{util}}^2)\mathbb{E}[S]^2$ 与分母 $1/\lambda - \mathbb{E}[S] = \frac{1 - \rho_{\mathrm{util}}}{\rho_{\mathrm{util}}}\mathbb{E}[S]$ 代回式 `(23-46)`，若直接略去 $(\mathbb{E}[U])^2 - \mathbb{E}[I^2]$ 会先得到：

$$\frac{\sigma_U^2}{2\,(1/\lambda - \mathbb{E}[S])} = \frac{\rho_{\mathrm{util}}\, c_s^2 + c_a^2 / \rho_{\mathrm{util}}}{2\,(1 - \rho_{\mathrm{util}})}\,\mathbb{E}[S].$$

注意上式里 $c_a^2$ 前面的系数是 $1/\rho_{\mathrm{util}}$ 而非 $\rho_{\mathrm{util}}$。Kingman 将其校准为统一的 $\rho_{\mathrm{util}}(c_a^2 + c_s^2)$，出于两条严格理由：第一，在重载极限 $\rho_{\mathrm{util}} \to 1^-$ 处，$1/\rho_{\mathrm{util}}$ 与 $\rho_{\mathrm{util}}$ 都趋近 $1$，两者渐近一致。

第二，在泊松到达（$c_a^2 = 1$）下，由稳态期望得 $\mathbb{E}[I] = -\mathbb{E}[U] = (1-\rho_{\mathrm{util}})/\lambda$；再由指数到达无记忆性，$I\mid\{I>0\}\sim\mathrm{Exp}(\lambda)$ 且 $P(I>0)=\lambda\mathbb{E}[I]=1-\rho_{\mathrm{util}}$，故 $\mathbb{E}[I^2] = 2(1-\rho_{\mathrm{util}})/\lambda^2$。

代入分子得 $\sigma_U^2 + (\mathbb{E}[U])^2 - \mathbb{E}[I^2] = (c_s^2 + 1)\mathbb{E}[S]^2$，在任意负载 $\rho_{\mathrm{util}} \in (0, 1)$ 上精确还原 **M/G/1 Pollaczek–Khinchine 公式**，与 **Little 定律**并列写为：

$$W_q^{\mathrm{Kingman}} \approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S], \qquad L_q = \lambda\, W_q \tag{23-47}$$

式 `(23-47)` 在三组工程基准上具有清晰的可证伪预测：

1. **M/M/1 精确极限**（$c_a^2 = 1, c_s^2 = 1$）：无任何近似误差，$W_q = \frac{\rho_{\mathrm{util}}}{1-\rho_{\mathrm{util}}}\mathbb{E}[S]$。取 $\mathbb{E}[S] = 20\ \mathrm{ms}$、$\rho_{\mathrm{util}} = 0.8$ 得精确 **`80.0 ms`**。
2. **服务时间的波动有多大影响？** 保持泊松到达、平均服务时间和利用率不变，M/G/1 的平均排队时间为 $40(1+c_s^2)$ ms。若 $c_s^2$ 从 1 降至 0.25，等待由 80 ms 降至 50 ms。只有定长服务（M/D/1，$c_s^2=0$）才降至 **`40.0 ms`**。采用 CUDA Graph 或固定批次后，要重测服务时间的均值和方差。
3. **区分到达率与系统内请求数。** 在上述 M/M/1 中，利用率由 0.50 升至 0.95，到达率由 25 增至每秒 47.5 次。平均排队时间从 20 ms 增至 380 ms，达到原值的 **`19.0×`**。把正在服务的请求也计入，平均系统内请求数为 $\lambda(W_q+\mathbb{E}[S])$，由 $25\times0.04=1$ 增至 $47.5\times0.40=19$。

<a name="sec-23-5-2"></a>

### 23.5.2 轮次交替 CTMC Kolmogorov 前向方程、半群与竞争风险证明

在全双工对话连续时间建模中，双向交互在任意时刻 $t \ge 0$ 处于四态之一：$\mathcal{S} = \{\mathrm{SILENCE},\, \mathrm{USER},\, \mathrm{SYSTEM},\, \mathrm{OVERLAP}\}$。给定瞬时转移速率生成元 $\mathbf{Q}_{\mathrm{ctmc}} \in \mathbb{R}^{4\times 4}$，非对角元 $Q_{ij} \ge 0$ 表示由态 $i$ 迁往态 $j$ 的风险率，对角元满足总离去率守恒 $Q_{ii} = -\sum_{j\ne i} Q_{ij} \le 0$，即 $\mathbf{Q}_{\mathrm{ctmc}}\mathbf{1} = \mathbf{0}$。

记转移概率矩阵 $P_{ij}(t) = P(X_t = j \mid X_0 = i)$。在无穷小步长 $h \to 0^+$ 内由马尔可夫性与全概率展开得 $\mathbf{P}(t + h) = \mathbf{P}(t)\mathbf{P}(h) = \mathbf{P}(t)(\mathbf{I} + h\mathbf{Q}_{\mathrm{ctmc}} + o(h))$。移项除以 $h$ 取极限，导出 **Kolmogorov 前向微分方程**与矩阵指数唯一解：

$$\frac{\mathrm{d}\mathbf{P}(t)}{\mathrm{d}t} = \mathbf{P}(t)\mathbf{Q}_{\mathrm{ctmc}}, \qquad \mathbf{P}(0) = \mathbf{I} \quad\Longrightarrow\quad \mathbf{P}(t) = \exp(t\mathbf{Q}_{\mathrm{ctmc}}) = \sum_{k=0}^{\infty}\frac{t^k}{k!}\mathbf{Q}_{\mathrm{ctmc}}^k \tag{23-48}$$

由此逐项证明全双工概率演化的三条严格守恒律：

1. **非负性与概率总和恒为 1**：取 $\gamma \ge \max_i |Q_{ii}|$ 做均匀化分解 $\mathbf{Q}_{\mathrm{ctmc}} = \mathbf{M} - \gamma\mathbf{I}$（$\mathbf{M} \ge \mathbf{0}$ 逐元素非负），得 $\mathbf{P}(t) = e^{-\gamma t}\exp(t\mathbf{M}) \ge \mathbf{0}$；又因 $\mathbf{Q}_{\mathrm{ctmc}}\mathbf{1} = \mathbf{0}$ 推得 $\mathbf{Q}_{\mathrm{ctmc}}^k\mathbf{1} = \mathbf{0}$（$k\ge 1$），故 $\mathbf{P}(t)\mathbf{1} = \mathbf{1}$ 对一切 $t \ge 0$ 成立。
2. **Chapman–Kolmogorov 半群律**：因 $t_1\mathbf{Q}_{\mathrm{ctmc}}$ 与 $t_2\mathbf{Q}_{\mathrm{ctmc}}$ 可交换，故 $\mathbf{P}(t_1)\mathbf{P}(t_2) = e^{t_1\mathbf{Q}_{\mathrm{ctmc}}}e^{t_2\mathbf{Q}_{\mathrm{ctmc}}} = \mathbf{P}(t_1 + t_2)$。
3. **平稳流量平衡与遍历收敛**：连续时间链恒有 $P_{ii}(t) \ge e^{Q_{ii}t} > 0$ 而自动非周期，故有限不可约链存在唯一平稳分布 $\boldsymbol{\pi}^\top$ 满足 $\boldsymbol{\pi}^\top\mathbf{Q}_{\mathrm{ctmc}} = \mathbf{0}$ 与 $\boldsymbol{\pi}^\top\mathbf{1} = 1$，且随 $t \to \infty$ 收敛至 $\mathbf{P}(t) \to \mathbf{1}\boldsymbol{\pi}^\top$。

以 `verify_gate3.py` 中的真实四态对话生成元（单位 $\mathrm{s}^{-1}$）作显式手算验算：

$$\mathbf{Q}_{\mathrm{ctmc}} = \begin{bmatrix}
-3.0 & 1.8 & 1.2 & 0.0 \\
1.5 & -2.5 & 0.4 & 0.6 \\
1.2 & 0.3 & -2.3 & 0.8 \\
0.2 & 3.5 & 1.3 & -5.0
\end{bmatrix} \tag{23-49}$$

观察第四行（`OVERLAP` 双讲态）：系统退让交权回用户态的速率高达 $3.5\ \mathrm{s}^{-1}$，显著高于硬顶抢话的 $1.3\ \mathrm{s}^{-1}$，故稳态下双讲占比被自然压制在较低水平。

求解 $\boldsymbol{\pi}^\top \mathbf{Q}_{\mathrm{ctmc}} = \mathbf{0}$ 得出唯一平稳分布 **`[0.2912, 0.3606, 0.2629, 0.0853]`**（双讲占比仅 `8.53%`），且数值核验行和误差 **`2.22e-16`**、概率守恒误差 **`1.44e-15`**、半群结合误差 **`1.50e-15`**、平稳残差 **`1.43e-16`**、遍历收敛误差 **`1.89e-15`**。

进一步推导[第 9 章](09_full-duplex-dialogue.md)停顿窗口的**非齐次竞争风险方程**：设用户于 $t=0$ 停顿，此后用户继续发言与系统接话的原因特异性风险率分别为 $\lambda_{\mathrm{usr}}(t)$ 与 $\lambda_{\mathrm{sys}}(t)$。

连续时间下两者同时发声的概率为零，且满足 $\int_0^\infty(\lambda_{\mathrm{usr}}+\lambda_{\mathrm{sys}})\,\mathrm{d}u=\infty$ 以保证 $S(\infty)=0$。双方保持沉默的存活函数 $S(t)$ 满足 $\frac{\mathrm{d}S}{\mathrm{d}t} = -(\lambda_{\mathrm{usr}}(t) + \lambda_{\mathrm{sys}}(t))S(t)$，积分整理得到：

$$S(t) = \exp\!\left(-\int_0^t \bigl(\lambda_{\mathrm{usr}}(u) + \lambda_{\mathrm{sys}}(u)\bigr)\,\mathrm{d}u\right), \qquad P(\text{sys wins}) = \int_0^{\infty} \lambda_{\mathrm{sys}}(t)\,S(t)\,\mathrm{d}t \tag{23-50}$$

取常速率退化算例 $\lambda_{\mathrm{usr}} = 1.2\ \mathrm{s}^{-1}$ 与 $\lambda_{\mathrm{sys}} = 2.8\ \mathrm{s}^{-1}$。代入式 `(23-50)` 直接积分得 $P(\text{sys wins}) = \int_0^\infty \lambda_{\mathrm{sys}} e^{-(\lambda_{\mathrm{usr}}+\lambda_{\mathrm{sys}})t}\,\mathrm{d}t = \frac{\lambda_{\mathrm{sys}}}{\lambda_{\mathrm{usr}}+\lambda_{\mathrm{sys}}}$。

上式积分到无穷，故**不设截止时间**时系统先接话的概率为 $2.8/4=0.7$。若只观察 $250\ \mathrm{ms}$，尚未离开静默的概率为 $S(0.25)=e^{-1}\approx0.367879$，系统在窗内先接话的概率为 $\int_0^{0.25}2.8e^{-4t}\,\mathrm dt=0.7(1-e^{-1})\approx0.442484$。

![图86 G/G/1 Kingman 重载尾延迟发散曲线与四态轮次 CTMC 概率演化](../figures/fig86_appc_ctmc_gg1_tail_latency.png)

**三步读图 86**：

1. **先看左图 `(a)` 的 `ρ > 0.80` 尾延迟雪崩区与 `19.0×` 标尺**：右侧淡红阴影标出重载雪崩区；在蓝色 M/M/1 理论均值曲线上，GPU 队列利用率由 `0.50` 升至 `0.95` 即令等待时间暴涨 **`19.0×`**（`20 → 380 ms`），红色圆点折线则叠加 Lindley 仿真的 M/M/1 $p_{99}$ 尾延迟，越过 `0.80` 后陡然贴近垂直渐近线。
2. **比较左图 (a) 的平均等待时间。** 利用率为 0.8 时，M/M/1 为 80 ms，定长服务 M/D/1 为 40 ms。若 $c_a^2=c_s^2=2$，式 (23-47) 对 G/G/1 的近似值为 160 ms，约为 M/M/1 的两倍。
3. **右图 `(b)` 叠加两组不同的模型**。四条实线来自式 `(23-49)`，允许离开后再回到静默。锈红虚线来自式 `(23-50)` 的另一组速率，只统计首次离开前的存活概率。红点高度为 `0.368`，窗内由系统先接管的概率另算，约为 `44.25%`。

> **本节失效边界**：Kingman 近似在极低负载或强突发相关流量下可能低估队列抖动；齐次常速率 CTMC 隐含停留时间服从无记忆指数分布，而人类真实停顿随犹豫时长呈非单调演化，工程部署需用神经网络输出时变风险率代入非齐次式 `(23-50)`。

<a name="sec-23-5-3"></a>

### 23.5.3 非齐次 Weibull 停顿风险率与多阶段对数正态尾延迟卷积

为了打破齐次 CTMC 无记忆指数停留时间的局限，实证会话分析常采用 **Weibull 时变风险率**来刻画人类停顿：用户刚开始停顿的前 150 ms 内大概率只是句中换气，系统接话风险极低；一旦停顿超过 300 ms 且语义闭合，系统接话风险率迅速抬升。取形状参数 $k > 1$、尺度参数 $\eta > 0$ 的 Weibull 风险率：

$$\lambda_{\mathrm{sys}}(t) = \frac{k}{\eta}\left(\frac{t}{\eta}\right)^{k-1}, \qquad S_{\mathrm{sys}}(t) = \exp\!\left(-\int_0^t \lambda_{\mathrm{sys}}(u)\,\mathrm{d}u\right) = \exp\!\left(-\left(\frac{t}{\eta}\right)^{k}\right) \tag{23-51}$$

退化检验：当 $k = 1$ 时，$\lambda_{\mathrm{sys}}(t) \equiv 1/\eta$ 退化为无记忆常速率指数分布；当 $k = 2$（Rayleigh 风险率）时，风险率随停顿时长线性攀升，从而在短停顿期自然抑制抢话而在长停顿期果断接管。

另一方面，在[第 10 章](10_voice-agent-engineering.md)与[附录 B](22_appendix-guide.md) `E22-10` 的五阶段级联语音智能体中，各阶段延时 $L_m \sim \mathrm{LogNormal}(\mu_m, \sigma_m^2)$ 独立串联。由 Fenton–Wilkinson 对数正态和近似，总延时 $L_{\mathrm{V2V}} = \sum_{m=1}^M L_m$ 的前两阶矩严格可加，从而给出端到端 $p95$ 尾延迟的闭式解析估计算法：

$$\begin{aligned}
M_1 &= \sum_{m=1}^{M} e^{\mu_m + \sigma_m^2 / 2}, \qquad
V_{\mathrm{tot}} = \sum_{m=1}^{M} \bigl(e^{\sigma_m^2} - 1\bigr) e^{2\mu_m + \sigma_m^2}, \\
\sigma_{\mathrm{eff}}^2 &= \ln\!\left(1 + \frac{V_{\mathrm{tot}}}{M_1^2}\right), \qquad
L_{\mathrm{V2V}}^{(p95)} \approx \frac{M_1}{\sqrt{1 + V_{\mathrm{tot}}/M_1^2}}\,\exp\!\left(1.6449\,\sigma_{\mathrm{eff}}\right).
\end{aligned} \tag{23-52}$$

其中对数位置参数匹配为 $\mu_{\mathrm{eff}} = \ln M_1 - \sigma_{\mathrm{eff}}^2/2$，而 $z_{0.95} = \Phi^{-1}(0.95) \approx 1.6449$ 为标准正态 95% 分位点。该闭式公式无需每次跑上万次蒙特卡洛即可在架构设计会上快速核算任意串联管线的 $p95$ 延迟预算，并立刻定位哪一阶段的 $\sigma_m$ 主导了总体方差 $V_{\mathrm{tot}}$。

<a id="e23-05"></a>

#### E23-05：定理证明与退化边界核验（§23.5 · 机器核验 `--exercise E23-05`）

**问题**：某流式声码器平均服务耗时 $\mathbb{E}[S] = 20\ \mathrm{ms}$，在泊松到达（$c_a^2 = 1$）、利用率 $\rho_{\mathrm{util}} = 0.75$ 下运行。假定平均耗时不变，启用 CUDA Graph 把服务抖动从指数分布（$c_s^2 = 1$）压成确定性定长（$c_s^2 = 0$）后，平均排队等待 $W_q$ 降为多少？

本节程序另用 $\rho_{\mathrm{util}}=0.8$ 做对照。在相同服务耗时下，对照组的两种平均等待分别为 80 和 40 ms。下列手算全程保持题设的 $\rho_{\mathrm{util}}=0.75$。

<details>
<summary>💡 提示</summary>

套用 §23.5 Pollaczek–Khinchine 一般服务分布排队等待公式 `(23-47)`，固定泊松到达变异系数 $c_a^2 = 1$，对比 $c_s^2 = 1$（M/M/1）与 $c_s^2 = 0$（M/D/1）。

</details>

<details>
<summary>🔑 关键一步</summary>

先算负载拥塞因子 $\frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}} = \frac{0.75}{1 - 0.75} = 3$，再代入 $W_q = \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}} \cdot \frac{c_a^2 + c_s^2}{2} \cdot \mathbb{E}[S]$。

</details>

<details>
<summary>✅ 最终答案</summary>

优化前（$c_s^2 = 1$）平均排队等待 $W_q = 3 \times 1 \times 20 = \mathbf{60.0\ \mathrm{ms}}$；在题设的定长服务条件下（$c_s^2 = 0$）精确减半至 **$30.0\ \mathrm{ms}$**。

</details>

---

<a name="sec-23-6"></a>

## 23.6 二阶泰勒海森迹 $\operatorname{Tr}(\mathbf{H}_l)$ 量化扰动与 KKT 最优异构分配

本节为[第 14 章](14_streaming-serving-edge.md)的三子系统异构量化铁律提供完整的二阶微扰理论证明，量化重尾离群峰度对 4-bit SQNR 的破坏，并利用 KKT 条件导出闭式最优跨子系统位宽分配定理与线性开销的 Hutchinson 海森迹估计算法。

<a name="sec-23-6-1"></a>

### 23.6.1 二阶泰勒海森迹 $\operatorname{Tr}(\mathbf{H}_l)$ 量化扰动期望定理

设收敛后的全模态网络包含 $L$ 个层或功能子系统，第 $l$ 层参数向量为 $\mathbf{w}_l^* \in \mathbb{R}^{N_l}$。对该层施加步长为 $\Delta_l$ 的均匀量化后引入扰动 $\Delta\mathbf{w}_l = \widehat{\mathbf{w}}_l - \mathbf{w}_l^*$。

在收敛极小点处，一阶梯度近似为零，即 $\nabla_{\mathbf{w}_l}\mathcal{L}(\mathbf{w}^*) \approx \mathbf{0}$。对损失函数做二阶泰勒展开并采用块对角海森近似：

$$\Delta\mathcal{L} = \mathcal{L}(\mathbf{w}^* + \Delta\mathbf{w}) - \mathcal{L}(\mathbf{w}^*) \approx \sum_{l=1}^{L} \frac{1}{2}\,\Delta\mathbf{w}_l^\top \mathbf{H}_l\, \Delta\mathbf{w}_l \tag{23-53}$$

其中 $\mathbf{H}_l = \nabla_{\mathbf{w}_l}^2 \mathcal{L}(\mathbf{w}^*)$ 在局部极小点处半正定 $\mathbf{H}_l \succeq \mathbf{0}$；若停在鞍点存在负曲率，工程上改用半正定 Gauss–Newton 或 Fisher 矩阵 $\mathbf{G}_l$ 替代。直觉上它刻画损失地形“山谷有多陡”：声码器末层像狭窄峭壁、权重稍歪损失就暴涨，而 LLM 主干像宽阔盆地、4-bit 粗网格也能稳坐谷底。

在 Bennett 高分辨率量化误差独立假设（典型要求 $B_l \ge 4$）下，各参数量化误差 $e_{l,j} \sim \mathcal{U}[-\Delta_l / 2, +\Delta_l / 2]$ 满足零均值且方差为 $\frac{1}{\Delta_l}\int_{-\Delta_l/2}^{\Delta_l/2} e^2\,\mathrm{d}e = \frac{\Delta_l^2}{12}$，故协方差 $\mathbb{E}[e_{l,j} e_{l,k}] = \frac{\Delta_l^2}{12}\,\delta_{jk}$。

对式 `(23-53)` 取期望并应用迹的循环交换律 $\mathbb{E}[\mathbf{e}^\top \mathbf{H} \mathbf{e}] = \operatorname{Tr}(\mathbf{H}\,\mathbb{E}[\mathbf{e}\mathbf{e}^\top])$：

$$\begin{aligned}
\mathbb{E}[\Delta\mathcal{L}_l]
&= \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l\,\mathbb{E}\!\left[\Delta\mathbf{w}_l \Delta\mathbf{w}_l^\top\right]\right)
= \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l \cdot \frac{\Delta_l^2}{12}\,\mathbf{I}_{N_l}\right) \\
&= \frac{\Delta_l^2}{24}\,\operatorname{Tr}(\mathbf{H}_l).
\end{aligned} \tag{23-54}$$

式 `(23-54)` 揭示了异构混合精度量化的核心物理量：单层量化破坏力正比于步长平方 $\Delta_l^2$ 与海森矩阵迹 $\operatorname{Tr}(\mathbf{H}_l)$ 的乘积。在 `verify_gate3.py` 的 12 维全耦合正定海森实验中（$\Delta = 0.05$、20,000 次均匀舍入采样），式 `(23-54)` 理论预测 **`0.017503`** 与样本均值 **`0.017531`** 的相对误差仅为 **`0.161%`**。

在十亿至百亿参数级全模态模型中，显式构造 $N_l \times N_l$ 海森矩阵完全不可行。工程上采用 **Hutchinson 随机迹估计定理**：抽取各分量独立取 $\pm 1$（Rademacher 分布）的随机探针向量 $\mathbf{v} \in \{-1, +1\}^{N_l}$，其外积期望满足 $\mathbb{E}[\mathbf{v}\mathbf{v}^\top] = \mathbf{I}_{N_l}$。

借助自动微分，仅需一次额外反向传播即可算出海森向量积 $\mathbf{H}_l\mathbf{v} = \nabla_{\mathbf{w}_l}(\mathbf{v}^\top \nabla_{\mathbf{w}_l}\mathcal{L})$，以 $O(N_l)$ 开销无偏估计迹。选用 Rademacher 而非标准高斯探针的原因在于其估计方差仅为 $\operatorname{Var}(\mathbf{v}^\top\mathbf{H}_l\mathbf{v}) = 2\sum_{j\ne k} H_{l,jk}^2$，对对角海森方差精确为零，避免了高斯探针额外的 $+2\sum_j H_{l,jj}^2$ 对角方差：

$$\mathbb{E}_{\mathbf{v}}\!\left[\mathbf{v}^\top \mathbf{H}_l \mathbf{v}\right] = \operatorname{Tr}\!\left(\mathbf{H}_l\,\mathbb{E}[\mathbf{v}\mathbf{v}^\top]\right) = \operatorname{Tr}(\mathbf{H}_l) \tag{23-55}$$

工程实现中切忌混淆两类二阶量化路线：**HAWQ-V2**（Dong 等，`arXiv:1911.03852`）用式 `(23-55)` 的平均正向海森迹 $\operatorname{Tr}(\mathbf{H}_l)/N_l$ 评估**跨层**灵敏度，为混合精度位宽分配提供依据（§23.6.3）。

相反，**GPTQ / OBS**（Frantar 等，`arXiv:2210.17323`）在**层内**求经验海森 $\mathbf{H}_F = 2\mathbf{X}_l\mathbf{X}_l^\top$ 的逆对角元 $[\mathbf{H}_F^{-1}]_{qq}$，按 $\delta\mathbf{w} = -\frac{w_q - \mathrm{quant}(w_q)}{[\mathbf{H}_F^{-1}]_{qq}}(\mathbf{H}_F^{-1})_{:,q}$ 逐列补偿余下权重。

<a name="sec-23-6-2"></a>

### 23.6.2 重尾离群峰度 $\kappa$ 放大步长平方与 SQNR 坍塌机理

即便两层海森迹相近，编码器的高频擦音激活与声码器的 `Snake` 周期激活在 4-bit 量化下仍远比近似高斯的 LLM 权重脆弱。根源在于均匀量化步长由区间全宽 $R_l = 2 x_{\max,l}$ 决定：

$$\Delta_l(B_l) = \frac{R_l}{2^{B_l} - 1} \approx R_l\, 2^{-B_l} \quad\Longrightarrow\quad \Delta_l^2 \approx R_l^2 \cdot 4^{-B_l} \tag{23-56}$$

在相同方差 $\sigma^2 = 1$ 下，分布**峰度** $\kappa = \mathbb{E}[x^4]/\sigma^4 \gg 3$（标准高斯基准为 $3$）越大，样本极值 $x_{\max}$ 越容易被少数离群通道拉远，迫使整组量化步长成倍放宽，从而让 99% 的正常幅值被迫挤在极少数粗糙台阶内。

为保证四阶与高阶矩严格有限且解析可核验，`verify_gate3.py` 采用等方差二分量高斯尺度混合模型 $(1-p)\mathcal{N}(0,1) + p\mathcal{N}(0,s^2)$（$p=0.02, s=7.0$，$N=50{,}000$，固定种子 `2026`）刻画重尾离群激活，其闭式理论峰度为 $\kappa = 3\frac{(1-p) + p s^4}{((1-p) + p s^2)^2} = \mathbf{38.27}$。

补码量化网格为 $[-2^{B-1},2^{B-1}-1]$，步长 $\Delta=2x_{\max}/(2^B-1)$，保留零与全部 $2^B$ 个电平。用种子 `2026` 的两组各 $50{,}000$ 个样本，4-bit 高斯与重尾激活的 SQNR 分别为 `16.13 dB` 与 `4.90 dB`。

在这批样本的 `2～8 bit` 各档，重尾组 SQNR 均较低。降幅在 5 位为 `11.82134 dB`，6 位为 `11.80193 dB`，并非单调。若信号功率相近且高分辨率误差功率近似 $\Delta^2/12$，按峰值之比可估计降幅约为 $20\log_{10}(x_{\max,\mathrm{heavy}}/x_{\max,\mathrm{gauss}})\approx11.8\ \mathrm{dB}$。

<a name="sec-23-6-3"></a>

### 23.6.3 闭式 KKT 最优跨子系统异构位宽分配定理

把式 `(23-56)` 代入式 `(23-54)`，定义子系统总灵敏度系数 $c_l = \frac{1}{24}\operatorname{Tr}(\mathbf{H}_l) R_l^2 > 0$ 与单位参数灵敏度 $\rho_l = c_l / N_l > 0$。在平均位宽预算 $\bar{B}$ 与总参数量 $N_{\mathrm{tot}} = \sum_{l=1}^L N_l$ 的总比特上限 $N_{\mathrm{tot}}\bar{B}$ 约束下，求解严格凸优化问题：

$$\min_{\{B_l\}} \sum_{l=1}^{L} c_l\, 4^{-B_l} \qquad \text{s.t.}\quad \sum_{l=1}^{L} N_l B_l \le N_{\mathrm{tot}}\,\bar{B} \tag{23-57}$$

构造拉格朗日函数 $\mathscr{L}(\mathbf{B}, \nu) = \sum_{l=1}^L c_l 4^{-B_l} + \nu(\sum_{l=1}^L N_l B_l - N_{\mathrm{tot}}\bar{B})$（乘子 $\nu > 0$），利用 $4^{-B_l^*} = 2^{-2 B_l^*}$ 两边取以 $2$ 为底的对数，逐项求驻点偏导：

$$\begin{aligned}
\frac{\partial \mathscr{L}}{\partial B_l} &= -c_l (\ln 4)\, 4^{-B_l} + \nu N_l = 0 \\
\Longrightarrow\quad 2^{-2 B_l^*} = 4^{-B_l^*} &= \frac{\nu}{(\ln 4)\,\rho_l} \\
\Longrightarrow\quad B_l^* &= \frac{1}{2}\log_2 \rho_l - \frac{1}{2}\log_2\!\left(\frac{\nu}{\ln 4}\right).
\end{aligned} \tag{23-58}$$

由驻点条件必有 $\nu = (\ln 4)\rho_l 4^{-B_l^*} > 0$，根据互补松弛性，预算不等式必然取紧等号 $\sum_{l=1}^L N_l B_l^* = N_{\mathrm{tot}}\bar{B}$。又因目标对角海森元 $c_l(\ln 4)^2 4^{-B_l} > 0$ 严格为正且线性约束满足 Slater 条件，KKT 条件既是必要也是充分条件，唯一确定全局极小解。

将式 `(23-58)` 代入紧预算等式解出 $-\frac{1}{2}\log_2(\nu/\ln 4) = \bar{B} - \frac{1}{2}\sum_{m=1}^L \frac{N_m}{N_{\mathrm{tot}}}\log_2 \rho_m$，回代导出**闭式 KKT 最优异构位宽分配定理**：

$$B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_{m=1}^{L} \rho_m^{N_m / N_{\mathrm{tot}}}}\right) \tag{23-59}$$

**黄金工程口诀（灵敏度高 $16\times \Rightarrow +2\ \mathrm{bit}$）**：对任意两模块 $a, b$ 将式 `(23-59)` 相减，预算常数与几何均值精确消去，得极易心算的位宽差 $B_a^* - B_b^* = \frac{1}{2}\log_2(\rho_a / \rho_b)$。

由此**灵敏度每高 $16\times$，KKT 自动多拨 $+2\ \mathrm{bit}$**；高 $4096\times$ 自动多拨 $+6\ \mathrm{bit}$！对照下表中的 `5.8856 → 7.8856 → 11.8856`，三档恰好精确相差 `+2.0000 bit` 与 `+6.0000 bit`。

**连续解与离散预算**。式 `(23-57)`～`(23-59)` 求解连续松弛。各子系统单位参数灵敏度相等时，对数项为零，最优解退化为均匀位宽。加入上下界后，应对触界项固定取值，再对其余项重算预算。逐项舍入到硬件档位可能超限。

按百万参数计，骨干、编码器和声码器末层的规模依次为 $[7000,300,40]$，单位灵敏度为 $[1,16,4096]$。平均位宽上限为 6，对应总预算 $7340\times6=44040$ 百万 bit。先验算 $\sum_l N_lB_l$，再在可行方案中比较代理损失 $\sum_l c_l4^{-B_l}$。

| 方案 | 位宽（骨干、编码器、声码器末层） | 百万 bit | 代理损失 | 预算判定 |
|---|---|---:|---:|---|
| 均匀基线 | `[6, 6, 6]` | 44040 | 42.8809 | 可行 |
| 连续最优 | `[5.8856, 7.8856, 11.8856]` | 44040 | 2.1001 | 连续可行 |
| 逐项舍入 | `[6, 8, 12]` | 44880 | 1.7920 | 超出 840 |
| 离散参考 | `[6, 8, 16]` | 45040 | 1.7823 | 超出 1000 |

表中连续解的总位数与损失均用未舍入值计算。`20.42×` 是均匀基线与连续最优解的代理损失之比。两种超限方案均应排除，不能由这组连续计算推断硬件上的实际显存或听感改善。

![图87 逐子系统海森敏感度 KKT 最优位宽分配与重尾离群激活 SQNR 跌落曲线](../figures/fig87_appc_hessian_quant_sensitivity.png)

**三步读图 87**：

1. **先看左图 `(a)` 灰色 `6.0b` 均匀基线 vs. KKT 异构柱**：在同等平均 `6.0 bit` 预算下，灰色均匀配比对三子系统一视同仁；KKT 仅将占比逾 95% 的 LLM 主干微调至青绿柱 **`5.89b`**，便将音频编码器抬至 **`7.89b`**，并把仅占 0.54% 参数的声码器尾层重点保护至锈红柱 **`11.89b`**。
2. **再追踪左图 `(a)` 右对数轴蓝虚线菱形**：海森敏感度 $\rho_l$ 按 `1× → 16× → 4096×` 跃升，每高 `16×` 位宽精确多拨 `+2.0 bit`，红框箭头标出总二阶量化损失骤降 **`20.4×`**。
3. **比较右图 `(b)` 的 4-bit 读数**。青绿实线对应高斯激活，峰度约 `2.98`。锈红虚线对应重尾激活，峰度约 `34.14`。从 `16.13 dB` 降到 `4.90 dB`，差值为 `11.23 dB`。

> **本节失效边界**：式 `(23-53)` 与式 `(23-59)` 基于极小点二阶局部近似及跨层误差独立假设；当位宽压至极低区间（如 $B_l \le 2\ \mathrm{bit}$）令权重跃出局部二次吸引盆，或存在强跨层循环误差放大时，静态对角海森迹将低估真实退化，须结合量化感知训练（QAT）与副语言盲测共同验收。

<a name="sec-23-6-4"></a>

### 23.6.4 离群通道等价平滑（SmoothQuant）与分组动态范围压缩

在 §23.6.2 的重尾激活算例中，峰度 $\kappa=34.14$，少数离群值就能撑大共享量化范围。对于激活峰值与权重峰值都为正的通道，将激活除以 $s_j>0$，再将对应权重乘以 $s_j$。精确算术下两因子相消，浮点运算仍可能产生舍入误差。把各通道因子排成对角矩阵 $\mathbf{S}=\operatorname{diag}(s_1,\dots,s_{d_{\mathrm{in}}})$，可写成

$$\mathbf{Y} = \mathbf{X}\mathbf{W}^\top = \bigl(\mathbf{X}\mathbf{S}^{-1}\bigr)\bigl(\mathbf{S}\mathbf{W}^\top\bigr) = \widehat{\mathbf{X}}\widehat{\mathbf{W}}^\top, \qquad s_j = \frac{\max_t \lvert X_{t,j}\rvert^{\alpha_{\mathrm{sq}}}}{\max_o \lvert W_{o,j}\rvert^{1 - \alpha_{\mathrm{sq}}}} \tag{23-60}$$

**两侧峰值的平衡**。记 $M_X=\max_t\lvert X_{t,j}\rvert>0$、$M_W=\max_o\lvert W_{o,j}\rvert>0$。若 $M_X=64$、$M_W=1$，取 $s_j=8$，两侧分别为 $64/8=8$ 和 $8\times1=8$。对任意 $s_j>0$，缩放后峰值 $\widehat{M}_X=M_X/s_j$ 与 $\widehat{M}_W=s_jM_W$ 的乘积恒为 $M_X M_W$。两者的最大值不小于算术均值，算术均值又不小于几何均值，故有

$$\widehat{M}_X + \widehat{M}_W = \frac{M_X}{s_j} + s_j M_W \ge 2\sqrt{M_X M_W}, \qquad \max\!\bigl(\widehat{M}_X, \widehat{M}_W\bigr) \ge \sqrt{M_X M_W},$$

两式同时取等号当且仅当 $M_X/s_j=s_jM_W$。两边乘以 $s_j$，再除以 $M_W$，取正平方根得 $s_j^*=\sqrt{M_X/M_W}$，对应式 (23-60) 的 $\alpha_{\mathrm{sq}}=0.5$。两侧等权时，这个选择同时最小化两侧峰值之和与最大值。

若恰有一个峰值为零，任何有限正缩放因子都无法使两侧相等。若两者均为零，任意正因子都可取。两种情况都可令 $s_j=1$，跳过该通道的缩放。按 $G_{\mathrm{grp}}=64$ 或 $128$ 个通道分组时，同组其他通道也可能决定区间宽度 $R_l$。采用 `W4A8` 或动态 `INT8` 时还需实测任务误差。

<a id="e23-06"></a>

#### E23-06：定理证明与退化边界核验（§23.6 · 机器核验 `--exercise E23-06`）

**问题**：（1）若某音频编码器层单位灵敏度比 LLM 主干高 `256×`，按 KKT 黄金口诀应比 LLM 多配多少比特？（2）若某通道激活峰值为 $M_X = 64$、权重峰值为 $M_W = 1$，取 SmoothQuant 最优缩放因子 $s_j^*$ 后，两侧峰值各变为多少？

<details>
<summary>💡 提示</summary>

第（1）问使用 §23.6 海森迹拉格朗日 KKT 最优位宽差公式 $\Delta B^* = \frac{1}{2}\log_2(\rho_a / \rho_b)$；第（2）问令缩放后激活峰值 $M_X / s_j$ 与权重峰值 $M_W s_j$ 相等。

</details>

<details>
<summary>🔑 关键一步</summary>

分别建立两道等式：（1）代入灵敏度比 $\rho_a / \rho_b = 256 = 2^8$ 求 $\frac{1}{2}\log_2(2^8)$；（2）由 $M_X / s_j^* = M_W s_j^*$ 解出几何均值缩放因子 $s_j^* = \sqrt{M_X / M_W} = \sqrt{64 / 1}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **（1）最优额外位宽**：$\Delta B^* = \mathbf{+4\ \mathrm{bit}}$。
- **（2）SmoothQuant 均衡结果**：最优缩放因子 $s_j^* = \mathbf{8}$，缩放后激活与权重峰值同为 $\widehat{M}_X = \widehat{M}_W = \mathbf{8}$。

</details>

---

<a name="sec-23-7"></a>

## 23.7 关卡 3 数学全景统一与零 GPU 校验总览

回顾全书从第 0 章到本附录的理论体系，横跨语音信号处理、神经音频编解码器、全模态主干、核心语音与音视频任务、全双工对话、强化学习后训练与流式推理部署的数十组方程，最终统一于三条清晰的数学主线：第一条是声波在时频与球谐空间中的能量与相位守恒（关卡 1A/1B + §23.4）；第二条是信息瓶颈下的离散量化、互信息下界与连续/离散概率传输（关卡 2a/2b + §23.2 + §23.3）；第三条是在线交互中的策略梯度方差控制、连续时间随机过程与二阶曲率资源分配（§23.1 + §23.5 + §23.6）。

![图142 关卡 3 六大进阶数学分支与全书核心工程与前沿章节的统一理论映射](../figures/fig142_concept_gate3_math_unification.png)

**三步读图 142（三层数学依赖网络）**：

1. **先看最底层四座基础关卡地基（发动机）**：`关卡 1A / 1B / 2a / 2b`（第 0 章关卡 1A/1B 与第 3～6 章关卡 2a/2b）负责信号采样、Transformer/RoPE、VQ/CTC 与流匹配地基，彩色有向连线自下而上按多对多依赖支撑中层工具箱。
2. **再横扫中层六座关卡 3 工具箱（`§23.1`–`§23.6` 仪表盘）**：特别核对两处严密记号锚点——`§23.1` 遵循附录 A `N5` 清晰区分 $k_3(\rho_{\mathrm{ref}})$、GSPO 序列比率 $s_j = (\prod_t \rho_t)^{1/L}$ 与奖励 $r$（三者互不混写）；`§23.2` 明确标注吸收态生成元为**反幂等** $\mathbf{Q}_{\mathrm{abs}}^2 = -\mathbf{Q}_{\mathrm{abs}}$（非幂等，$-\mathbf{Q}_{\mathrm{abs}}$ 才是幂等算子）。
3. **最后沿向上箭头直达顶层六组工程主干章节**：实线对应主责落地章，如 `§23.1 → Ch 12–13`、`§23.5 → Ch 9 & 10` 及 `§23.6 → Ch 14`（盒内标注 `+Ch 16`）；虚线连线 `§23.5 → Ch 14` 则标明排队尾延迟定理在流式推理服务中的跨域复用路径。

在仓库根目录执行以下命令，可在 0.08 秒内独立复验本附录全部六节的解析梯度、概率守恒、旋转等变与最优化定理：

```bash
.venv/bin/python -m codes.chapters.appendix_c.verify_gate3
```

下表汇总 `verify_gate3.py` 对应本附录六节的核心数值核验指纹，便于读者在改动实验参数或纸笔推演时逐项比对：

| 证明模块与自测锚点 | 核心定理与验证对象 | 关键机器核验数值（`verify_gate3.py`） | 调用本节的主线与专题章节 |
|---|---|---|---|
| **§23.1 · [`E23-01`](#e23-01)** | REINFORCE 基线、PPO、DPO/SimPO、$k_3$ KL、GRPO/GSPO 与 DiffRO | DPO 消元误差 `<= 2.22e-16`；$k_3$ 方差降 `62.5×`；GSPO 线性方差降 `249.5×`；DiffRO 梯度误差 `< 5e-11` | Ch 12–13（及 Ch 4/5/7/11 接口） |
| **§23.2 · [`E23-02`](#e23-02)** | 吸收态 CTMC 反幂等指数、连续时间 ELBO 与 VRPO 对偶采样 | 反幂等误差 `0.0`；矩阵指数误差 `<= 2.22e-16`；ELBO 收敛误差 `0.0012`；VRPO 方差降 `12,475×` | Ch 17（DIFFA-2 / Omni-Diffusion） |
| **§23.3 · [`E23-03`](#e23-03)** | InfoNCE 互信息下界与 PSD 安全 Bures–Wasserstein FAD | 真值 `1.2819 nats`（$K=4/16/64$ 单调逼近 `0.76/1.12/1.25`）；对角 FAD 误差 `0.0`；秩亏非负实值 `17.7858` | Ch 7、Ch 8、Ch 15 |
| **§23.4 · [`E23-04`](#e23-04)** | FOA AmbiX 有功声强、扩散度与 $\mathrm{SO}(3)$ Wigner-D 等变 | DOA 误差 `3.55e-15°`；自由/扩散场 $\psi = 0.0 / 1.0$；等变误差 `<= 4.5e-16`；单声道下混强度归 `0.0` | Ch 18（直连姊妹书阵列前端） |
| **§23.5 · [`E23-05`](#e23-05)** | G/G/1 Kingman 尾延迟与四态轮次 CTMC 前向方程 | M/M/1 `80 ms` vs. M/D/1 `40 ms`；$\rho:0.5\to 0.95$ 增 `19×`；CTMC 守恒/半群误差 `< 2.5e-15` | Ch 9、Ch 10 |
| **§23.6 · [`E23-06`](#e23-06)** | 二阶海森迹微扰、HAWQ-V2/GPTQ、离群峰度与 KKT 最优分配 | 海森迹相对误差 `0.161%`；满 $2^B$ 电平重尾（$\kappa=34.14$）4-bit 跌 `>11 dB`（2–8 bit 全正）；KKT 连续解 `[5.89, 7.89, 11.89]` 代理降损 `20.42×` | Ch 14（异构量化与 `T-Mimi`） |

在将这些高阶定理直接改写为生产代码或论文新方法之前，工程师应逐项核验下表列出的**核心数学前提与零成本退化自检**：凡是新实现无法在退化极限处精确回归解析闭式解，几乎必然存在符号反转、梯度漏项或归一化常数错误。

| 关卡 3 模块 | 核心数学前提 | 必跑退化极限自检（单元测试锚点） | 违背前提时的工程补偿机制 |
|---|---|---|---|
| **§23.1 RL 与 DiffRO** | 采样分布绝对连续、KL 锚定有效、token 奖励器无严重域偏移 | 同策略步 $\rho_t \equiv 1$ 回归标准策略梯度；$L=1$ 时 GSPO 退化为单步 GRPO；$\rho_{\mathrm{ref}} \equiv 1$ 时 $k_3 = 0$ | 难度过滤防零方差坍塌；收紧 $\varepsilon_{\mathrm{GSPO}}$ 与 KL 权重；定期真声码器盲听抽检 |
| **§23.2 离散扩散与 VRPO** | 前向各位置独立加噪、反向步长足够细以压低联合熵缺口 | 线性调度下 $\tau_{\mathrm{mask}}\cdot(1/\tau_{\mathrm{mask}}) = 1$ 奇点相消；单步解锁 $\lvert\mathcal{U}\rvert=1$ 时总相关 $\mathcal{I} = 0$ | 改用块扩散流式化限制局部总相关；偏好对齐强制开启共享时刻加对偶对采样 |
| **§23.3 InfoNCE 与 FAD** | 负例独立取自边际，FAD 用高斯拟合 | 独立数据配常数打分时损失为 $\ln K$，同一总体自比 FAD 为零 | 检查负例来源，并以重复抽样检验 $1/n$ 外推 |
| **§23.4 FOA 与 $\mathrm{SO}(3)$** | 远场平面波同相假设、通道间增益与相位严格校准 | 自由场扩散度 $\psi = 0$、六正交波扩散场 $\psi = 1$；三维旋转下 $\lVert\vec{I}_a\rVert_2$ 精确不变 | 强混响场结合扩散度加权或升级 HOA；编解码器采用联合保相空间残差量化 |
| **§23.5 Kingman 与 CTMC** | 到达与服务近似平稳独立、有限状态链不可约遍历 | $c_a=c_s=1$ 精确还原 M/M/1；$c_s=0$ 精确还原 M/D/1；任意 $t$ 下 $\mathbf{P}(t)\mathbf{1}=\mathbf{1}$ | 并发服务预留 $\rho_{\mathrm{util}} < 0.75$ 冗余；长停顿建模改用神经时变非齐次风险率 |
| **§23.6 海森迹与 KKT** | 收敛极小点附近二次局部有效、跨层量化误差近似独立 | 等灵敏度退化为均匀位宽 $B_l^* \equiv \bar{B}$；随机探针 $\mathbb{E}[\mathbf{v}\mathbf{v}^\top] = \mathbf{I}$ 精确无偏 | 极低位宽切入 QAT；高离群编码器加 SmoothQuant 与细粒度分组；声码器末层锁死 FP16/FP32 |

至此，全书从声波采样与分贝标度起步，历经听觉前端、神经编解码、全模态主干、核心语音与音视频任务、全双工对话与实时语音智能体工程、大规模数据工程与多模态预训练（第 11 章）、音频强化学习、流式推理与异构量化、评测红线与系统选型、五大跨学科前沿专题，最终在三篇附录工具箱中完成了全局符号、全栈排障与高阶数学的完整闭环。开源权重、推理框架与商业接口在未来几年必将持续快速迭代，但决定声学与全模态智能上限的物理守恒律、信息瓶颈与实时工程纪律历久弥新；愿本书留下的每一行零 GPU 核验代码与每一条可证伪失效边界，成为读者长期探索语音与全模态智能世界的可靠坐标。
