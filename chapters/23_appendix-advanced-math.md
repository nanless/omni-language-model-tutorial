# 附录 C · 关卡 3 进阶数学工具箱（按需查阅）

🌐 **简体中文** ｜ [English](../chapters_en/23_appendix-advanced-math.md)

> **实战手册与互动实验联动**：参照 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 了解 `verl-omni` 与 `ms-swift` 分布式 GRPO/GSPO 配方，在 [HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md) 查阅 `appendix_c` 零 GPU 验证套件；同时用 [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html) 验证流匹配 ODE 轨迹界，[Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 诊断 GRPO 零方差坍缩与 DiffRO，以及 [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html) 演练 Hessian 混合精度量化与三维 FOA 有源声强指南针。

第 0 章的关卡 1A 与 1B 建立了信号采样、时频变换、注意力与位置编码基础，第 3～6 章的关卡 2a 与 2b 展开了神经量化、CTC 对齐与最优传输流匹配。进入后训练对齐、吸收态离散扩散、跨模态分布评测、三维空间全景声、全双工排队动力学与异构混合精度量化后，工程选型依赖更深层的概率与矩阵定理。本附录按专题收录关卡 3 进阶数学工具箱：主干聚焦物理直觉、核心前提、结论公式与工程红线，完整零跳步证明、中间公式与边界反例按原公式编号收纳于紧随其后的可展开证明卡中（主干若见跳号，展开紧随证明卡即可连续查阅），网页阅读清爽、PDF 版本自动完整展开。

运行 [证明核验程序](../codes/chapters/appendix_c/verify_gate3.py) 时，第一节可用 `--exercise E23-01` 选取，也兼容 `--exercise 23.1`（历史别名 `22.1` 与 `P22-01` 同样映射到该项）。

> **关卡 3 按需调阅索引**：§23.1 服务[第 12 章](12_multimodal-sft-and-preference.md)与[第 13 章](13_audio-reinforcement-learning.md)偏好对齐及音频强化学习；§23.2 服务[第 17 章](17_continuous-and-diffusion-audio-lm.md)吸收态离散扩散与 VRPO；§23.3 服务[第 7 章](07_audio-understanding-reasoning.md)、[第 8 章](08_music-sfx-av-generation.md)与[第 15 章](15_evaluation-benchmarks-selection.md)的 InfoNCE 互信息与 PSD 安全 FAD；§23.4 服务[第 18 章](18_spatial-array-enhancement-bridge.md)一阶全景声与 $\mathrm{SO}(3)$ 旋转桥接；§23.5 服务[第 9 章](09_full-duplex-dialogue.md)与[第 10 章](10_voice-agent-engineering.md)的排队尾延迟与连续时间马尔可夫轮次模型；§23.6 服务[第 14 章](14_streaming-serving-edge.md)的二阶海森量化灵敏度与最优位宽分配。全部公式遵循[附录 A](21_appendix-symbols-math.md)全局符号规范 `N1`～`N8`。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| PPO 不对称截断、DPO 配分相消、$k_3$ KL、GSPO 与 DiffRO（[§23.1](#sec-23-1)） | 式 (23-1) ～ 式 (23-14) | 图 85 | [`E23-01`](#e23-01) |
| 吸收态掩码连续时间离散扩散 ELBO 奇点相消与 VRPO 方差界（[§23.2](#sec-23-2)） | 式 (23-15) ～ 式 (23-23) | 图 23-SVG1 | [`E23-02`](#e23-02) |
| InfoNCE 互信息对数天花板与 PSD 安全 Bures–Wasserstein FAD（[§23.3](#sec-23-3)） | 式 (23-24) ～ 式 (23-34) | 图 23-SVG2 | [`E23-03`](#e23-03) |
| 一阶全景声（FOA）有功声强、扩散度与 $\mathrm{SO}(3)$ 旋转等变（[§23.4](#sec-23-4)） | 式 (23-35) ～ 式 (23-44) | 图 23-SVG3 | [`E23-04`](#e23-04) |
| Kingman/P-K 排队尾延迟、CTMC 轮次生成元与海森 KKT 离散分配（[§23.5](#sec-23-5)、[§23.6](#sec-23-6)、[§23.7](#sec-23-7)） | 式 (23-45) ～ 式 (23-60) | 图 86、图 87、图 142 | [`E23-05`](#e23-05)、[`E23-06`](#e23-06) |

---

<a name="sec-23-1"></a>

## 23.1 音频强化学习、偏好对齐与直通 Gumbel-Softmax 推导

本节为[第 12 章](12_multimodal-sft-and-preference.md)、[第 13 章](13_audio-reinforcement-learning.md)及第 4、5、7、9 章的后训练接口提供策略梯度基线方差、PPO 截断梯度、DPO/SimPO 配分消元、$k_3$ KL 估计量、GSPO 序列比率方差压缩及 DiffRO 直通雅可比的严格证明。

<a id="sec-23-1-4"></a>

<a name="sec-23-1-1"></a>

### 23.1.1 直觉锚点与策略梯度、PPO、DPO 核心结论

语音后训练面对的根本矛盾是离散音频 token 采样不可微，而自然度、声学推理答案与打断时机通常只能在整句结束后给出标量奖励 $r(x,y)$。策略梯度家族把对离散样本求导改写为对采样对数似然的加权求导，靠最优基线、信任域截断与序列几何均值压制方差；离线偏好家族用吉布斯最优解直接消去配分函数；DiffRO 则用 Gumbel-Softmax 连续松弛把多任务奖励梯度反传至对数几率。

先用三组可复算的微型锚点建立数值直觉：

- **二动作最优基线清零方差（2 行手算）**：策略 $\boldsymbol{\pi}=[0.8,0.2]^\top$、奖励 $\mathbf{r}=[2,1]^\top$。对 softmax 对数几率求导得得分向量 $\mathbf{s}_y=\mathbf{e}_y-\boldsymbol{\pi}$：常见动作 $y=0$ 给出 $\mathbf{s}_0=[1,0]^\top-[0.8,0.2]^\top=[0.2,-0.2]^\top$、平方范数 $\|\mathbf{s}_0\|_2^2=0.2^2+(-0.2)^2=\mathbf{0.08}$；稀有动作 $y=1$ 给出 $\mathbf{s}_1=[0,1]^\top-[0.8,0.2]^\top=[-0.8,0.8]^\top$、平方范数 $\|\mathbf{s}_1\|_2^2=(-0.8)^2+0.8^2=\mathbf{1.28}$（恰为 `0.08` 的 `16×`）。真实梯度 $[0.16,-0.16]^\top$；无基线迹方差 **`0.4608`**，减均值基线 $b_{\mathrm{mean}}=1.8$ 降至 **`0.1152`**（缩小 `4×`），按式 `(23-3)` 加权取 $b^*=\frac{0.8\times 2\times 0.08+0.2\times 1\times 1.28}{0.8\times 0.08+0.2\times 1.28}=\mathbf{1.2}$ 后，$(2-1.2)\mathbf{s}_0=(1-1.2)\mathbf{s}_1=[0.16,-0.16]^\top$，方差精确归 **`0.0`**。
- **四动作脚本锚点与 DPO 消元**：四动作对数几率 $\mathbf{z}=[0.6,-0.2,0.1,-0.5]^\top$、奖励 $\mathbf{r}=[1.2,0.2,0.8,-0.3]^\top$ 下，迹方差由无基线 **`0.350569`** 经均值基线 **`0.162314`** 压至最优基线 **`0.144164`**（期望偏置 `8.33e-17`）；逆温 $\beta_{\mathrm{DPO}}=0.25$ 构造吉布斯策略 $\pi^*$ 后，胜负对 $(0,3)$ 的隐式奖励差与真实奖励差 $1.5$ 误差仅 **`2.22e-16`**。

在参数化策略 $\pi_\theta(y\mid x)>0$ 可微、得分二阶矩有限且非退化的前提下（前置得分恒等式 `23-1` 与无偏引理 `23-2` 见本小节末尾折叠证明卡，按需展开顺次查阅），最小化 REINFORCE 迹方差的唯一最优常数基线按得分向量平方范数加权：

$$b^*(x) = \frac{\mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]}{\mathbb{E}_{y\sim\pi_\theta}\!\left[\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]} \tag{23-3}$$

> **符号速译**：$b^*(x)$ 为仅依赖输入 $x$ 的最优常数基线；$r(x,y)$ 为轨迹标量奖励；$\nabla_\theta \ln\pi_\theta(y\mid x)$ 为单轨迹得分向量，低概率动作得分范数更大、权重更高；当得分范数与奖励近似独立时退化为均值基线 $V(x)$。

在离策略多步更新中，PPO 用悲观下界构造不对称信任域（代理目标式 `23-4` 与 2×3 象限真值表见下方证明卡）。约定折点取区间内侧导数，单步截断梯度仅在“正向推过头”或“负向压过头”两个象限锁零，反方向偏离仍保留全额纠偏梯度：

$$\nabla_\theta L_t^{\mathrm{CLIP}}(\theta) = \begin{cases}
\mathbf{0}, & \hat{A}_t > 0 \ \text{and}\ \rho_t(\theta) > 1 + \varepsilon_{\mathrm{clip}}, \\
\mathbf{0}, & \hat{A}_t < 0 \ \text{and}\ \rho_t(\theta) < 1 - \varepsilon_{\mathrm{clip}}, \\
\rho_t(\theta)\,\hat{A}_t\,\nabla_\theta \ln\pi_\theta(y_t\mid x, y_{<t}), & \text{otherwise}.
\end{cases} \tag{23-5}$$

> **符号速译**：$\rho_t(\theta)=\pi_\theta(y_t\mid x,y_{<t})/\pi_{\mathrm{old}}(y_t\mid x,y_{<t})$ 为第 $t$ 步重要性比率；$\hat{A}_t$ 为估计优势；$\varepsilon_{\mathrm{clip}}\in(0,1)$ 为截断半径；同策略首步 $\rho_t=1$ 时精确退化为标准策略梯度。

在 Bradley–Terry 偏好假设且最优吉布斯策略可实现时，DPO 消去只依赖提示 $x$ 的配分函数 $\ln Z(x)$（变分目标与吉布斯反解式 `23-6`～`23-8` 见下方证明卡），得到由难例权重 $\sigma(-m_\theta)$ 调制的自适应梯度：

$$\nabla_\theta \mathcal{L}_{\mathrm{DPO}}(\theta) = -\beta_{\mathrm{DPO}}\,\sigma(-m_\theta)\!\left[\nabla_\theta \ln\pi_\theta(y_w\mid x) - \nabla_\theta \ln\pi_\theta(y_l\mid x)\right] \tag{23-9}$$

> **符号速译**：$\beta_{\mathrm{DPO}}>0$ 为 KL 正则逆温；$m_\theta=\beta_{\mathrm{DPO}}\bigl(\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\bigr)$ 为隐式偏好边距；$\sigma(-m_\theta)\in(0,1)$ 在判反时逼近 $1$、把握极大时趋近 $0$；$y_w,y_l$ 分别为胜出与落败轨迹。

<details data-pdf-mode="open-compact"><summary>推导证明：REINFORCE 最优基线、PPO 截断真值表与 DPO/SimPO 配分消元（式 23-1 ～ 23-10）</summary>

**（1）REINFORCE 得分函数与无偏基线（式 `23-1`～`23-2`）**：设 $\pi_\theta(y\mid x)>0$ 对 $\theta$ 可微且输出支撑有限或满足控制收敛条件，利用 $\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\ln\pi_\theta$ 展开：

$$\begin{aligned}
\nabla_\theta J(\theta)
&= \nabla_\theta \sum_{y} \pi_\theta(y\mid x)\, r(x,y)
= \sum_{y} r(x,y)\,\nabla_\theta \pi_\theta(y\mid x) \\
&= \sum_{y} \pi_\theta(y\mid x)\, r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)
= \mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right].
\end{aligned} \tag{23-1}$$

对任意不依赖采样输出 $y$ 的基线 $b(x)$，验证其期望偏移严格为零：

$$\mathbb{E}_{y\sim\pi_\theta}\!\left[b(x)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right] = b(x)\sum_{y} \nabla_\theta \pi_\theta(y\mid x) = b(x)\,\nabla_\theta \!\left(\sum_{y}\pi_\theta(y\mid x)\right) = b(x)\,\nabla_\theta(1) = \mathbf{0} \tag{23-2}$$

记 $\mathbf{s}_\theta(y)=\nabla_\theta\ln\pi_\theta(y\mid x)$ 与 $\hat{\mathbf{g}}_b=(r-b)\mathbf{s}_\theta$，展开迹方差 $\operatorname{Tr}(\operatorname{Cov}(\hat{\mathbf{g}}_b))=\mathbb{E}[\|\hat{\mathbf{g}}_b\|_2^2]-\|\nabla_\theta J\|_2^2$。在 $0<\mathbb{E}[\|\mathbf{s}_\theta\|_2^2]<\infty$ 下对 $b$ 求导得 $-2\mathbb{E}[(r-b)\|\mathbf{s}_\theta\|_2^2]=0$，二阶导为 $2\mathbb{E}[\|\mathbf{s}_\theta\|_2^2]>0$，唯一驻点导出式 `(23-3)`。

**（2）PPO 悲观代理目标与 2×3 符号对照表（式 `23-4`）**：定义截断目标

$$L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_{t}\!\left[\min\!\Big(\rho_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\!\bigl(\rho_t(\theta),\, 1-\varepsilon_{\mathrm{clip}},\, 1+\varepsilon_{\mathrm{clip}}\bigr)\hat{A}_t\Big)\right] \tag{23-4}$$

由 $\nabla_\theta \rho_t(\theta) = \rho_t(\theta)\nabla_\theta \ln\pi_\theta(y_t\mid x, y_{<t})$ 逐象限核对 $\min$ 胜出分支，由此导出式 `(23-5)`：

| 优势符号 | 左侧 $\rho_t < 1 - \varepsilon_{\mathrm{clip}}$ | 信任域内 $1 - \varepsilon_{\mathrm{clip}} \le \rho_t \le 1 + \varepsilon_{\mathrm{clip}}$ | 右侧 $\rho_t > 1 + \varepsilon_{\mathrm{clip}}$ |
|---|---|---|---|
| **正优势 $\hat{A}_t > 0$（好动作）** | $\rho_t\hat{A}_t$ 更小 $\Rightarrow$ 保留梯度（纠偏拉回） | 两项相等 $\Rightarrow$ 保留梯度 | $(1+\varepsilon_{\mathrm{clip}})\hat{A}_t$ 封顶 $\Rightarrow$ 锁死为 $\mathbf{0}$ |
| **负优势 $\hat{A}_t < 0$（差动作）** | $(1-\varepsilon_{\mathrm{clip}})\hat{A}_t$ 封顶 $\Rightarrow$ 锁死为 $\mathbf{0}$ | 两项相等 $\Rightarrow$ 保留梯度 | $\rho_t\hat{A}_t$ 更小（更负）$\Rightarrow$ 保留梯度（强力压回） |

**（3）KL 正则吉布斯解、DPO 消元与 SimPO 长度归一化（式 `23-6`～`23-10`）**：求解变分目标

$$\max_{\pi} \; \mathbb{E}_{y\sim\pi(\cdot\mid x)}[r(x,y)] - \beta_{\mathrm{DPO}}\, D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right) \tag{23-6}$$

在 $\pi\ll\pi_{\mathrm{ref}}$ 且 $Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})<\infty$ 下，构造 $\pi^*(y\mid x)=\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})/Z(x)$，将目标乘 $-1/\beta_{\mathrm{DPO}}$ 配凑得：

$$\begin{aligned}
\mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} - \frac{r(x,y)}{\beta_{\mathrm{DPO}}}\right]
&= \mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}}) / Z(x)} - \ln Z(x)\right] \\
&= D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi^*(\cdot\mid x)\right) - \ln Z(x).
\end{aligned} \tag{23-7}$$

由基本不等式 $\ln u\le u-1$ 得吉布斯不等式 $D_{\mathrm{KL}}(\pi\|\pi^*)\ge 0$，极小值唯一在 $\pi\equiv\pi^*$ 取得，两边取对数反解出隐式奖励：

$$r(x,y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x) \tag{23-8}$$

代入 $P(y_w\succ y_l\mid x)=\sigma(r(x,y_w)-r(x,y_l))$ 消去 $\beta_{\mathrm{DPO}}\ln Z(x)$，利用 $\frac{\mathrm{d}}{\mathrm{d}m}\ln(1+e^{-m})=-\sigma(-m)$ 与冻结参考 $\nabla_\theta\ln\pi_{\mathrm{ref}}=\mathbf{0}$ 得到式 `(23-9)`。进一步改用免参考的长度归一化隐式奖励 $r_{\mathrm{SimPO}}(x,y)=\frac{\beta_{\mathrm{SimPO}}}{|y|}\ln\pi_\theta(y\mid x)$ 并加目标间隔 $\gamma_{\mathrm{SimPO}}>0$，消除 TTS 偏好训练中的时长偏置：

$$\begin{aligned}
\mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\ln\sigma\!\left(\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l\mid x) - \gamma_{\mathrm{SimPO}}\right), \\
\nabla_\theta \mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\beta_{\mathrm{SimPO}}\,\sigma(-m_{\mathrm{SimPO}})\!\left[\frac{1}{|y_w|}\nabla_\theta\ln\pi_\theta(y_w\mid x) - \frac{1}{|y_l|}\nabla_\theta\ln\pi_\theta(y_l\mid x)\right].
\end{aligned} \tag{23-10}$$

`verify_gate3.py` 核验式 `(23-9)` 与 `(23-10)` 解析梯度相对中心有限差分的最大逐元素误差分别为 **`7.92e-12`** 与 **`2.20e-11`**。

</details>

<a id="sec-23-1-5"></a>
<a id="sec-23-1-6"></a>

<a name="sec-23-1-2"></a>

### 23.1.2 $k_3$ KL、GSPO 序列方差压缩与 DiffRO 可微旁路

在线音频 RL 需要同时控制三类高频方差源：KL 估计器负值抖动（非负 $k_3$ 估计式 `23-11` 与 Gumbel-Max 积分式 `23-13` 见下方证明卡）、稀疏 MoE 门控跳变触发的逐 token 比率毛刺，以及离散 token 采样梯度阻断。在独立同分布零均值高斯对数毛刺 $\Delta_{j,t}\sim\mathcal{N}(0,\sigma_{\mathrm{jit}}^2)$ 下，将逐 token 比率 $\rho_{j,t}=e^{\Delta_{j,t}}$ 替换为长度 $L$ 的序列几何均值比率 $s_j=\exp\bigl(\frac{1}{L}\sum_{t=1}^L\Delta_{j,t}\bigr)$，可把对数方差按 $1/L$ 压缩并在小方差区压平线性比率尾刺：

$$\begin{aligned}
\operatorname{Var}(\ln s_j) &= \operatorname{Var}\!\left(\frac{1}{L}\sum_{t=1}^{L}\Delta_{j,t}\right) = \frac{\sigma_{\mathrm{jit}}^2}{L}, \\
\operatorname{Var}(\rho_{j,t}) &= e^{\sigma_{\mathrm{jit}}^2}\!\left(e^{\sigma_{\mathrm{jit}}^2} - 1\right), \qquad
\operatorname{Var}(s_j) = e^{\sigma_{\mathrm{jit}}^2/L}\!\left(e^{\sigma_{\mathrm{jit}}^2/L} - 1\right) \approx \frac{\sigma_{\mathrm{jit}}^2}{L}.
\end{aligned} \tag{23-12}$$

> **符号速译**：$\Delta_{j,t}=\ln(\pi_\theta/\pi_{\mathrm{old}})$ 为第 $j$ 条序列第 $t$ 步对数似然比；$\sigma_{\mathrm{jit}}^2$ 为单 token 路由毛刺方差；$L$ 为序列长度；$\rho_{j,t}$ 与 $s_j$ 分别为 token 级与 GSPO 序列级重要性比率；末项近似要求 $\sigma_{\mathrm{jit}}^2/L \ll 1$。

DiffRO 借助温度 $T_g>0$ 的 Gumbel-Softmax 软松弛 $\tilde{y}_v$ 把冻结多任务奖励器的解析梯度直接反传至词表对数几率 $z_k$：

$$\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_v\bigl(\delta_{vk} - \tilde{y}_k\bigr), \qquad \frac{\partial \mathcal{L}}{\partial z_k} = \sum_{v=1}^{V}\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_k\!\left(\frac{\partial \mathcal{L}}{\partial \tilde{y}_k} - \sum_{v=1}^{V}\tilde{y}_v\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\right) \tag{23-14}$$

> **符号速译**：$z_k$ 为第 $k$ 个词表项对数几率；$\tilde{y}_v$ 为带标准 Gumbel 噪声 $g_v=-\ln(-\ln u_v)$ 的温度 $T_g$ 软输出；$\delta_{vk}$ 为克罗内克符号；$\mathcal{L}$ 为基于软输出的奖励损失（直通估计改在硬独热输出处求导，存在极限偏差，见下方反例卡）。

![图85 GRPO token 级与 GSPO 序列级重要性比率方差压缩及 Schulman k_3 对比 k_1 散度估计器非负性与降方差](../figures/fig85_appc_grpo_gspo_ratio_variance.png)

**三步读图 85**：① **看左图 `(a)` 对数纵轴与 `3.2+` 离群尾柱**：约 `15%` 的 MoE 路由抖动 token 被甩到尾端，将 token 级 GRPO 比率方差推至 `0.444`（形成 **`249.5×`** 方差尖峰）；② **看左图 `(a)` 青绿紧致分布**：序列级 GSPO 几何均值 $s_j$ 按 $1/L$ 抹平毛刺，把方差压至 `0.0018` 并锁在 `[0.8, 1.2]` 窗内；③ **核对右图 `(b)` 的 $k_3$ 收益**：围绕 KL 真值 `0.1236`，朴素 $k_1$ 频繁取负且方差达 `0.2510`，而 $k_3$ 逐点非负（最小 `8e-6`）且方差降至 `0.0040`（降噪 **`62.5×`**）。

<details data-pdf-mode="open-compact"><summary>推导证明与边界反例：k3 KL 支撑与方差反例、GSPO 矩母函数及直通 Gumbel-Softmax 偏差证明（式 23-11 ～ 23-14）</summary>

**（1）Schulman $k_3$ KL 无偏性、非负性与反例边界（式 `23-11`）**：设 $\pi_\theta$ 与 $\pi_{\mathrm{ref}}$ 在同一支撑集上均为正，且 $\mathbb{E}_{\pi_\theta}|\ln\rho_{\mathrm{ref}}|<\infty$（$\rho_{\mathrm{ref}}=\pi_{\mathrm{ref}}/\pi_\theta$）。记 $k_1=-\ln\rho_{\mathrm{ref}}$、$X=\rho_{\mathrm{ref}}-1$，由 $\mathbb{E}_{\pi_\theta}[X]=0$ 得 $k_3=k_1+X$ 逐点非负且无偏：

$$\begin{aligned}
\text{(non-negativity)}\quad & u = \ln \rho_{\mathrm{ref}} \implies k_3(\rho_{\mathrm{ref}}) = e^u - u - 1 \ge 0 \quad (\forall u\in\mathbb{R}), \\
\text{(unbiasedness)}\quad & \mathbb{E}_{y\sim\pi_\theta}[k_3(\rho_{\mathrm{ref}})] = \sum_{y}\pi_\theta(y)\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)} - \mathbb{E}_{\pi_\theta}[\ln \rho_{\mathrm{ref}}] - 1 = D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
\end{aligned} \tag{23-11}$$

**边界反例 1（缺支撑偏置与极端偏移方差反升）**：若策略概率为 $[1,0]$、参考为均匀分布，则采样仅落于第一项，$\mathbb{E}k_3=\ln 2-0.5$ 而真实 KL 为 $\ln 2$，遗漏了参考分布另一半质量。在同支撑、二阶矩有限且 $\operatorname{Var}(X)>0$ 时，控制变量最优系数为 $c^*=-\operatorname{Cov}(k_1,X)/\operatorname{Var}(X)$，取 $c=1$ 仅抵消 $-\ln(1+X)$ 零点附近一阶项。在 `verify_gate3.py` 四项例（KL `0.123622`）中，方差由 `0.251042` 降至 `0.004016`（缩小 `62.5×`）；换成策略 $[0.99,0.01]$ 与均匀参考，两者仍无偏，方差却从约 `0.209` 反升至 `19.958`。

**（2）GRPO 零方差坍塌、GSPO 矩母函数推导与 DuplexPO 掩码**：组相对优势 $\hat{A}_j=(r_j-\mu_R)/(\sigma_R+\delta)$ 满足 $\sum_{j=1}^G\hat{A}_j=0$（误差 `1.11e-16`）。同组奖励全同时纯优势代理梯度归零，若保留 KL 正则求导则总梯度仍可非零（见 `E13-01`）。对 $X\sim\mathcal{N}(0,\sigma^2)$，矩母函数 $\mathbb{E}[e^{tX}]=\exp(t^2\sigma^2/2)$ 给出 $\operatorname{Var}(e^X)=e^{2\sigma^2}-e^{\sigma^2}=e^{\sigma^2}(e^{\sigma^2}-1)$，代入 $\sigma_{\mathrm{jit}}^2$ 与 $\sigma_{\mathrm{jit}}^2/L$ 即证式 `(23-12)`。

若相邻 token 存在门控相关长度 $\tau_{\mathrm{corr}}$，方差退化为 $O(\tau_{\mathrm{corr}}/L)$。在 $L=64$、15% token 含 $\sigma=0.9$ 尖峰仿真中，token 比率方差约为等方差高斯的 `3×`，对数与线性方差分别压缩 **`69.05×`** 与 **`249.5×`**；第 12～13 章把 $\varepsilon_{\mathrm{GSPO}}$ 从 PPO 示例 `0.2` 收紧至 $3\times 10^{-4}\sim 4\times 10^{-4}$，还综合考量整句似然比随长度的累积偏移。全双工 **DuplexPO** 则在梯度求和中对轮次打断窗乘时机优势 $\hat{A}^{\mathrm{time}}$、对其余内容窗乘语义优势 $\hat{A}^{\mathrm{cont}}$，防止打断惩罚冲刷问答梯度。

**（3）Gumbel-Max 精确分布与直通估计偏差反例（式 `23-13`）**：由 $u_v\sim\mathcal{U}(0,1)$ 构造 $g_v=-\ln(-\ln u_v)$，其 CDF 与密度为 $F(x)=e^{-e^{-x}}$、$f(x)=e^{-x-e^{-x}}$。利用各通道独立与换元 $w=Ce^{-g_c}$（$C=\sum_{v=1}^V e^{z_v-z_c}$）：

$$\begin{aligned}
P\!\left(c = \arg\max_{v}(z_v + g_v)\right)
&= \int_{-\infty}^{+\infty} f(g_c) \prod_{v\ne c} F(z_c + g_c - z_v)\,\mathrm{d}g_c \\
&= \int_{-\infty}^{+\infty} \exp\!\left(-g_c - e^{-g_c} - \sum_{v\ne c} e^{-(z_c - z_v + g_c)}\right)\mathrm{d}g_c \\
&= \int_{-\infty}^{+\infty} \exp\!\left(-g_c - e^{-g_c}\sum_{v=1}^{V} e^{z_v - z_c}\right)\mathrm{d}g_c
= \frac{1}{\sum_{v=1}^{V} e^{z_v - z_c}} = \frac{e^{z_c}}{\sum_{v=1}^{V} e^{z_v}}.
\end{aligned} \tag{23-13}$$

软目标下式 `(23-14)` 与中心差分误差 `< 5e-11`（实测 `3.76e-11`～`4.84e-11`），温度 $T_g=0.2,1,2$ 时梯度总方差依次为 `0.101715`、`0.007995`、`0.001335`。

**边界反例 2（直通估计极限偏差：3 步代换看懂 `1/4` vs `3/8`）**：二分类 logit 差为 $a$，两独立标准 Gumbel 之差 $G=g_1-g_0$ 服从标准逻辑斯蒂分布（CDF 为 $\sigma(g)$，求导得密度 $f_G(g)=\sigma(g)(1-\sigma(g))\le 1/4$）。记软输出 $s=\sigma((a+G)/T_g)$、硬输出 $h=\mathbf{1}_{s>1/2}$ 与三次损失 $\mathcal{L}(y)=y^3$（导数 $\mathcal{L}'(y)=3y^2$），硬目标期望 $\mathbb{E}[h^3]=\sigma(a)$ 在 $a=0$ 处真实导数为 $\sigma'(0)=\mathbf{1/4}$。三步代换核对两种梯度极限：

1. **为什么 $f_G(0)=1/4$**：把 $g=0$ 代入 $\sigma(0)=1/2$，得 $f_G(0)=\frac{1}{2}\times(1-\frac{1}{2})=\mathbf{1/4}$。
2. **变量代换 $u=s$ 消去雅可比**：因 $a$ 与 $G$ 在 $(a+G)/T_g$ 中对称出现，$\frac{\partial s}{\partial a}=\frac{\partial s}{\partial G}=\frac{1}{T_g}s(1-s)$，于是 $\frac{\partial s}{\partial a}\,\mathrm{d}G=\mathrm{d}u$；反解 $G=T_g\ln\frac{u}{1-u}-a$，在 $a=0,\ T_g\to 0^+$ 时对每个 $u\in(0,1)$ 均有 $G\to 0$，密度极限收敛至常数 $f_G(0)=1/4$。
3. **为什么 $u>1/2$ 时硬损失导数为 `3`**：软梯度按 $\mathcal{L}'(s)=3u^2$ 积分，由有界收敛趋于 $\int_0^1 3u^2\cdot\frac{1}{4}\,\mathrm{d}u=\left[\frac{u^3}{4}\right]_0^1=\mathbf{1/4}$（无偏）；直通估计器把硬输出 $h=\mathbf{1}_{u>1/2}$ 代入 $\mathcal{L}'(h)=3h^2$，在 $u\le 1/2$ 处 $h=0\Rightarrow\mathcal{L}'(h)=0$，在 $u>1/2$ 处 $h=1\Rightarrow\mathcal{L}'(h)=3\times 1^2=\mathbf{3}$，积分遂趋于 $\int_{1/2}^1 3\cdot\frac{1}{4}\,\mathrm{d}u=\frac{3}{4}\times\frac{1}{2}=\mathbf{3/8}$，存在不可消除的系统偏差。

</details>

<a id="sec-23-1-7"></a>

<a name="sec-23-1-3"></a>

### 23.1.3 音频强化学习七大算法对照与工程红线

| 算法 | 梯度估计机制 | 需 $\pi_{\mathrm{ref}}$ | 比率 / 边际粒度 | 方差主导来源 | 音频与全模态典型风险 |
|---|---|---|---|---|---|
| **REINFORCE** | 得分函数加常数基线 | 否 | 整句轨迹 | 奖励量纲与长序列得分范数 | 长语音序列方差过大难收敛 |
| **PPO** | token 比率单侧截断加 Critic | 是（KL 罚） | 逐 token $\rho_t$ | 价值误差与离策略偏移 | 需额外部署 Critic，长窗显存高 |
| **DPO** | 吉布斯最优解消去配分函数 | 是 | 整句隐式边际 | 离线偏好对标注噪声 | 偏向短句或安全模板，具长度偏置 |
| **SimPO** | 长度归一化平均对数似然 | 否 | token 均摊边际 | 无参考锚点时的分布漂移 | $\gamma_{\mathrm{SimPO}}$ 过大压崩语言流畅度 |
| **GRPO** | 组内相对归一化免 Critic | 是（$k_3$ KL） | 逐 token $\rho_{j,t}$ | 极端难度平局与 MoE 抖动 | 全平局触发零方差坍塌；MoE 发散 |
| **GSPO** | 长度归一化序列几何均值 | 是（$k_3$ KL） | 序列级 $s_j$ | 序列平均残差（较 token 降 $L\times$） | 沿用 PPO $\varepsilon=0.2$ 会丧失信任域 |
| **DiffRO** | 直通 Gumbel-Softmax 重参数化 | 是（KL 锚定） | token 软雅可比 | 低温方差与直通梯度偏差 | 奖励器过拟合引发声码器对抗伪影 |

[第 13 章 §13.2](13_audio-reinforcement-learning.md#sec-13-2)进一步将上述框架延伸至 **DAPO**、**Dr. GRPO**、**SAPO** 与连续流匹配采样 **Flow-GRPO**。

> **本节失效边界**：即使软目标梯度核验通过，冻结的 token 奖励仍可能偏离最终波形听感，生产上线须同时监控相对参考策略的 KL 与真实波形盲听结果。

<a id="e23-01"></a>

#### E23-01：定理证明与退化边界核验（§23.1 · 机器核验 `--exercise E23-01`）

**问题**：在 PPO 截断半径 $\varepsilon_{\mathrm{clip}} = 0.2$ 下，某音频 token 优势为 $\hat{A}_t = +1.5$，当前策略比率意外跌至 $\rho_t = 0.65$。此时梯度会被 PPO 截断锁零吗？

<details>
<summary>提示</summary>

不要把超出 $[1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}]$ 区间一概等同于锁零梯度；PPO 的 $\min(\cdot,\cdot)$ 截断具有方向不对称性，请核对式 `(23-5)` 与 2×3 符号真值表。

</details>

<details>
<summary>关键一步</summary>

分别计算 $\min$ 两侧分支数值：当 $\hat{A}_t = +1.5 > 0$ 且 $\rho_t = 0.65 < 0.8$ 时，未截断项为 $\rho_t \hat{A}_t = 0.65 \times 1.5 = 0.975$，截断项为 $(1 - \varepsilon_{\mathrm{clip}})\hat{A}_t = 0.8 \times 1.5 = 1.20$。

</details>

<details>
<summary>最终答案</summary>

**不会锁零**。由于 $0.975 < 1.20$，未截断分支 $\rho_t \hat{A}_t$ 取到最小值，梯度完整保留（系数 $+1.5$），将概率意外偏低的高优势动作强力拉回。

</details>

---

<a name="sec-23-2"></a>

## 23.2 吸收态掩码连续时间离散扩散 ELBO 与 VRPO 偏好下界

本节为[第 17 章](17_continuous-and-diffusion-audio-lm.md)的吸收态掩码离散扩散音频模型（DIFFA、DIFFA-2、LLaDA-TTS、Omni-Diffusion）给出反幂等生成元指数、连续时间变分下界奇点相消以及 VRPO 对偶方差缩减的严格证明。

<a name="sec-23-2-1"></a>

### 23.2.1 吸收态黑洞转移矩阵与连续时间 ELBO 奇点相消

对长度为 $L$ 的离散音频 token 序列 $\mathbf{x}_0\in\{1,\dots,V\}^L$，记前向掩码时间 $\tau_{\mathrm{mask}}\in[0,1]$（$0$ 洁净 $\to 1$ 全掩码）；下文式 `(23-20)` 的积分权重定义在 $(0,1]$ 上，零测度左端点 $\tau_{\mathrm{mask}}=0$ 与边缘掩码概率相消后极限有限。每个位置按瞬时速率 $\sigma(\tau_{\mathrm{mask}})\ge 0$ 独立跳变至吸收态 $\mathrm{[M]}$（编号 $V+1$），一旦进入便不再离开。以 $V=2$（总状态 `S=3`：`[a, b, M]`）、累积积分 $\Lambda=\ln 2\approx 0.6931$（存活率 $\bar{\alpha}=0.5$）建立极小手算例：每个洁净 token 以 `50%` 概率保持原样、以 `50%` 概率掉入 $\mathrm{[M]}$，而 $\mathrm{[M]}$ 以 `100%` 概率停留在自身：

$$\mathbf{Q}_{\mathrm{abs}} = \begin{bmatrix} -1 & 0 & 1 \\ 0 & -1 & 1 \\ 0 & 0 & 0 \end{bmatrix}, \qquad
\mathbf{P}(\Lambda = \ln 2) = \begin{bmatrix} 0.5 & 0 & 0.5 \\ 0 & 0.5 & 0.5 \\ 0 & 0 & 1.0 \end{bmatrix} \tag{23-15}$$

> **符号速译**：$\mathbf{Q}_{\mathrm{abs}}=\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top-\mathbf{I}\in\mathbb{R}^{S\times S}$ 为吸收态基础速率生成元（行和恒零，满足反幂等 $\mathbf{Q}_{\mathrm{abs}}^2=-\mathbf{Q}_{\mathrm{abs}}$，而非幂等）；$\mathbf{P}(\Lambda)$ 为累积掩码积分 $\Lambda$ 处的闭式转移概率矩阵。

因 $\mathbf{Q}_{\mathrm{abs}}$ 的所有高次幂坍缩在同一直线上且不同时刻速率阵彼此可交换（反幂等验证式 `23-16` 与离散单步后验式 `23-18`～`23-19` 见下方折叠证明卡），前向转移概率矩阵具有不含矩阵求逆的精确闭式解：

$$\begin{aligned}
\mathbf{P}(\tau_{\mathrm{mask}})
&= \mathbf{I} + \sum_{k=1}^{\infty} \frac{\Lambda(\tau_{\mathrm{mask}})^k}{k!}\,\mathbf{Q}_{\mathrm{abs}}^k
= \mathbf{I} - \left(\sum_{k=1}^{\infty}\frac{(-\Lambda(\tau_{\mathrm{mask}}))^k}{k!}\right)\mathbf{Q}_{\mathrm{abs}} \\
&= \mathbf{I} - \bigl(e^{-\Lambda(\tau_{\mathrm{mask}})} - 1\bigr)\bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)
= \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\mathbf{I} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top,
\end{aligned} \tag{23-17}$$

> **符号速译**：$\Lambda(\tau_{\mathrm{mask}})=\int_0^{\tau_{\mathrm{mask}}}\sigma(u)\,\mathrm{d}u$ 为累积掩码强度；$\bar{\alpha}_{\tau_{\mathrm{mask}}}=e^{-\Lambda(\tau_{\mathrm{mask}})}\in[0,1]$ 为洁净 token 在时刻 $\tau_{\mathrm{mask}}$ 仍未被掩盖的存活概率；$\mathbf{e}_{\mathrm{M}}$ 为吸收态独热列向量。在 $V=4,\ \Lambda=0.75$ 上，`verify_gate3.py` 核验反幂等与行和误差 **`0.0`**、矩阵指数偏差 **`2.22e-16`**。

在逆向均值参数化与位置条件独立分解下，令步长 $\delta=1/N\to 0^+$，离散负变分下界收敛为连续时间加权掩码交叉熵积分：

$$-\ln p_\theta(\mathbf{x}_0) \le \mathcal{L}_{\mathrm{NELBO}}(\theta) = \int_0^1 \frac{-{\bar{\alpha}}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i=1}^{L} \mathbb{I}\!\left[x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}\right]\bigl(-\ln \hat{p}_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\bigr)\right]\mathrm{d}\tau_{\mathrm{mask}} \tag{23-20}$$

> **符号速译**：$\mathcal{L}_{\mathrm{NELBO}}(\theta)$ 为负对数似然上界；${\bar{\alpha}}'_{\tau_{\mathrm{mask}}}$ 为存活率时间导数；$\mathbb{I}[x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}]$ 为掩码指示变量；$\hat{p}_\theta(x_{0,i}\mid\mathbf{x}_{\tau_{\mathrm{mask}}})$ 为去噪网络对原洁净 token 的预测概率。线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$ 下，在权重定义域 $\tau_{\mathrm{mask}}\in(0,1]$ 上外层权重 $1/\tau_{\mathrm{mask}}$ 与边缘掩码概率 $\tau_{\mathrm{mask}}$ 精确相消（与前向过程 $[0,1]$ 在 $\tau_{\mathrm{mask}}\to 0^+$ 连续衔接），单 token 交叉熵 $c(\tau_{\mathrm{mask}})=0.40+1.20\tau_{\mathrm{mask}}$ 给出解析积分 **`1.0000 nats`**（500 步离散和误差 **`0.0012`**）。

<a id="sec-23-2-3"></a>
<a id="sec-23-2-4"></a>

<a name="sec-23-2-2"></a>

### 23.2.2 VRPO 对偶采样方差公式与几何读图

离散扩散模型没有自回归精确似然，偏好优化（如沿用 `LLaDA 1.5` **VRPO** 的 `DIFFA-2`）须用蒙特卡洛 ELBO 替代偏好边距。VRPO 施加两重对冲：对胜负样本 $(y_w,y_l)$ 共享随机时刻 $\tau_{\mathrm{mask}}$ 抵消公共掩码波动，再将 $K$ 次采样配对成对偶对 $(u_m, 1-u_m)$，在二阶矩有限时保持严格无偏并大幅压低边距方差：

$$\begin{aligned}
\operatorname{Var}\!\left(\widehat{\Delta}_{\mathrm{VRPO}}\right)
&= \frac{1}{K}\Bigl(\operatorname{Var}(h(u)) + \operatorname{Cov}\!\bigl(h(u),\, h(1 - u)\bigr)\Bigr), \\
\operatorname{Var}(h) &= \operatorname{Var}(g_w) + \operatorname{Var}(g_l) - 2\,\operatorname{Cov}(g_w, g_l).
\end{aligned} \tag{23-22}$$

> **符号速译**：$g_w(\tau_{\mathrm{mask}}),g_l(\tau_{\mathrm{mask}})$ 为胜负例在时刻 $\tau_{\mathrm{mask}}$ 的无偏负损失；$h(\tau_{\mathrm{mask}})=g_w(\tau_{\mathrm{mask}})-g_l(\tau_{\mathrm{mask}})$ 为共享时刻单点边距差；$u\sim\mathcal{U}(0,1)$ 与 $1-u$ 构成对偶时刻对；$K$ 为总评估次数（偶数）。

设 $g_w(\tau_{\mathrm{mask}})=-(0.30+1.0\tau_{\mathrm{mask}})$ 与 $g_l(\tau_{\mathrm{mask}})=-(0.65+1.1\tau_{\mathrm{mask}})$（真值 `+0.40`），$K=2$ 手算对照如下：

| 采样策略（$K=2$ 次评估） | 胜例时刻 $\tau_{\mathrm{mask}}^{(w)}$ | 负例时刻 $\tau_{\mathrm{mask}}^{(l)}$ | 估计边际 $\widehat{\Delta}$ | 相对真值 $+0.40$ 误差 |
|---|---|---|---|---|
| 独立随机抽取 | $(0.20,\ 0.85)$ | $(0.70,\ 0.15)$ | $+0.2925$ | $-0.1075$（高噪声） |
| 共享时刻（不配对偶） | $(0.20,\ 0.85)$ | $(0.20,\ 0.85)$ | $+0.4025$ | $+0.0025$（大幅收敛） |
| **VRPO 共享加对偶对** | $(0.20,\ 0.80)$ | $(0.20,\ 0.80)$ | **`+0.4000`** | **`0.0000`（线性趋势精确抵消）** |

![图 23-SVG1 吸收黑洞转移矩阵与 VRPO 对偶抵消几何](../figures/svg/svg_ch23_ctmc_vrpo.svg)

**三问读懂图 23-SVG1**：① **吸收态生成元为何反幂等？** 左栏示出洁净词表态以 $+\sigma(\tau)$ 单向落入黑洞 $\mathrm{[M]}$ 且出速率为零，$V=2$ 矩阵每行满足 $(-1)+(+1)=0$ 守恒，故 $\mathbf{Q}_{\mathrm{abs}}^2=-\mathbf{Q}_{\mathrm{abs}}$，矩阵指数闭式坍缩为 $\bar{\alpha}_{\tau_{\mathrm{mask}}}\mathbf{I}+(1-\bar{\alpha}_{\tau_{\mathrm{mask}}})\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top$；② **右栏如何对照独立采样与 VRPO？** 相对 `+0.4000` 真值虚线，独立采样跌至 `+0.2925`（差 `-0.1075`），而对偶对 `(0.20, 0.80)` 偏差 `-0.030/+0.030` 对称相消归零；③ **非线性下如何压噪上万倍？** 共享时刻先消公共难度，对偶配对在单调曲面上令 $\operatorname{Cov}(h(u),h(1-u))<0$，方差由 `0.086902` 降至 `6.97e-06`（**`12,475.0×`**）。

<details data-pdf-mode="open-compact"><summary>推导证明与边界反例：反幂等矩阵指数、ELBO 连续极限、VRPO 协方差反例与并行解码总相关分解（式 23-16 ～ 23-23）</summary>

**（1）反幂等代数验证与缩放平方对照（式 `23-16`）**：利用 $\mathbf{e}_{\mathrm{M}}^\top\mathbf{1}=1$ 直接展开平方：

$$\mathbf{Q}_{\mathrm{abs}}^2 = \bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)^2 = \mathbf{1}(\mathbf{e}_{\mathrm{M}}^\top \mathbf{1})\mathbf{e}_{\mathrm{M}}^\top - 2\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top + \mathbf{I} = -\bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr) = -\mathbf{Q}_{\mathrm{abs}} \tag{23-16}$$

由此对一切 $k\ge 1$ 有 $\mathbf{Q}_{\mathrm{abs}}^k=(-1)^{k-1}\mathbf{Q}_{\mathrm{abs}}$，代入泰勒级数可导出式 `(23-17)`；其中 $-\mathbf{Q}_{\mathrm{abs}}$ 才是幂等投影阵。数值对照采用缩放平方矩阵指数 $\exp(\mathbf{A})=(\exp(\mathbf{A}/2^s))^{2^s}$（取 $\|\mathbf{A}/2^s\|_\infty\le 1/2$）避免级数灾难性相消。

**（2）连续时间 ELBO 零跳步极限（式 `23-18`～`23-19`）**：将 $[0,1]$ 均分 $N$ 步（$\delta=1/N$），先用 1 步琴生直觉把边际似然放缩为路径期望——写作 $p_\theta(\mathbf{x}_0)=\mathbb{E}_{q(\mathbf{x}_{1:N}\mid\mathbf{x}_0)}\!\bigl[\frac{p_\theta(\mathbf{x}_{0:N})}{q(\mathbf{x}_{1:N}\mid\mathbf{x}_0)}\bigr]$，因 $-\ln(\cdot)$ 为凸函数，把 $-\ln$ 移进期望内部立刻得 $-\ln p_\theta(\mathbf{x}_0)\le\mathbb{E}_q\!\bigl[-\ln\frac{p_\theta(\mathbf{x}_{0:N})}{q(\mathbf{x}_{1:N}\mid\mathbf{x}_0)}\bigr]$，再按马尔可夫链拆出先验项、逐拍逆向 KL 和与首步重构项。洁净态的逆向转移确定无熵（KL 为零）；仅当 $x_k=\mathrm{[M]}$ 时，由单步存活比 $\bar{\alpha}_k/\bar{\alpha}_{k-1}$ 套用贝叶斯公式得精确单步后验：

$$q(x_{k-1} \mid x_k = \mathrm{[M]},\, x_0) = \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\mathbf{e}_{x_0} + \frac{1 - \bar{\alpha}_{k-1}}{1 - \bar{\alpha}_k}\,\mathbf{e}_{\mathrm{M}} \tag{23-18}$$

逆向模型 $p_\theta(x_{k-1}\mid\mathbf{x}_k)$ 仅把独热 $\mathbf{e}_{x_0}$ 替换为预测分布 $\hat{\mathbf{p}}_\theta(\cdot\mid\mathbf{x}_k)$（掩码位质量相同，对数比 $\ln 1=0$），故单位置 KL 化简为：

$$\begin{aligned}
D_{\mathrm{KL}}\!\left(q(x_{k-1}\mid x_k=\mathrm{[M]}, x_0) \,\|\, p_\theta(x_{k-1}\mid \mathbf{x}_k)\right)
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\ln\frac{\frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}}{\frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\hat{p}_\theta(x_0\mid \mathbf{x}_k)} \\
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\bigl(-\ln \hat{p}_\theta(x_0\mid \mathbf{x}_k)\bigr).
\end{aligned} \tag{23-19}$$

各位置条件独立使联合 KL 拆为 $L$ 项之和；当 $\bar{\alpha}_0=1,\ \bar{\alpha}_1=0$ 且 $\bar{\alpha}_\delta=1-O(\delta)$ 时端项消失，令 $\delta\to 0^+$ 收敛到式 `(23-20)`。

**（3）VRPO 独立基线与非单调反例（式 `23-21`）**：假定 $g_w,g_l$ 各自二阶矩有限（仅差值二阶矩有限不足以排除无穷方差公共项）。独立抽取 $K$ 组时刻的方差为：

$$\operatorname{Var}\!\left(\widehat{\Delta}_{\mathrm{ind}}\right) = \frac{1}{K}\Bigl(\operatorname{Var}(g_w) + \operatorname{Var}(g_l)\Bigr) \tag{23-21}$$

对偶均值 $\frac{h(u)+h(1-u)}{2}$ 展开方差可得式 `(23-22)`。**边界反例 3（非线性逐点波动与非单调方差反倍增）**：线性 $h$ 的对偶均值恒定（实测方差 `3.36e-32`），但强非线性单调函数 $h(u)=u^{20}$ 在 $u=0.2$ 与 $0.8$ 处均小于均值 $1/21$；对一般单调有限二阶矩 $h$，独立均匀 $U,V$ 满足 $(h(U)-h(V))(h(1-U)-h(1-V))\le 0$，展开取期望证得 $\operatorname{Cov}(h(U),h(1-U))\le 0$（非常数时严格为负）。若非单调，取 $h(u)=(u-0.5)^2$ 则 $h(u)\equiv h(1-u)$，对偶平均方差反为两独立样本均值的 `2×`。加入二次曲率后（真值 `0.416667`），VRPO 保持无偏均值 **`0.416665`**，方差从 **`0.086902`** 锐减至 **`6.97e-06`**（`12,475.0×`）。

**（4）并行解码联合熵缺口、$2\times 2$ 手算例与单位置反例（式 `23-23`）**：固定已观测上下文 $\mathbf{x}_{\tau_{\mathrm{mask}}}$ 与本步并行解蔽集合 $\mathcal{U}$，真实联合后验到真实边际乘积的 KL 等于条件总相关：

$$\begin{aligned}
D_{\mathrm{KL}}\!\left(p(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \,\Big\|\, \prod_{i\in\mathcal{U}} p(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right)
&= \sum_{i\in\mathcal{U}} H(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) - H(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \\
&= \mathcal{I}\!\left(\mathbf{x}_{0,\mathcal{U}} \mid \mathbf{x}_{\tau_{\mathrm{mask}}}\right) \ge 0.
\end{aligned} \tag{23-23}$$

**$2\times 2$ 强相关手算例（为何并行独立采样会错配）**：设同一帧相邻两位声学 token $(x_1,x_2)\in\{0,1\}^2$ 强同步，真实联合分布为下表左侧（`90%` 同号）；两侧边际却完全对称 $p(x_1=0)=p(x_2=0)=0.5$。若并行独立采样，只能按右表边际乘积各以 `0.25` 抽样，把不协调的错配组合 $(0,1)/(1,0)$ 概率从真实 `10%` 抬高到 **`50%`**！按式 `(23-23)` 算得 $H(x_1)=H(x_2)=\ln 2\approx 0.6931$、联合熵 $H(x_1,x_2)=-2(0.45\ln 0.45+0.05\ln 0.05)\approx 1.0182$，总相关缺口 $\mathcal{I}=2\ln 2-1.0182\approx\mathbf{0.3681\ \mathrm{nats}}$（若完全锁死对角 $0.5/0.5$，缺口升至 $\ln 2\approx 0.6931\ \mathrm{nats}$）：

| $(x_1, x_2)$ 组合 | 真实联合 $p(x_1,x_2)$ | 独立边际乘积 $p(x_1)p(x_2)$ | 采样后果 |
|---|---:|---:|---|
| $(0, 0)$ 与 $(1, 1)$（同步协调） | 各 `0.45`（共 `90%`） | 各 `0.25`（共 `50%`） | 协调组合被拦腰砍半 |
| $(0, 1)$ 与 $(1, 0)$（声学错配） | 各 `0.05`（共 `10%`） | 各 `0.25`（共 `50%`） | 错配暴涨 `5×` 诱发音色抖动 |

**边界反例 4（边际预测误差不可省）**：记网络预测边际为 $q_i$（$p_i>0$ 处 $q_i>0$），在对数比中插入 $\prod_i p_i$ 取期望得 $D_{\mathrm{KL}}(p\|\prod_i q_i)=\mathcal{I}+\sum_i D_{\mathrm{KL}}(p_i\|q_i)$。即便仅解蔽 1 个位置（$\mathcal{I}=0$），真边际 $[0.5,0.5]$ 对预测 $[0.75,0.25]$ 的 KL 仍为 $\frac{1}{2}\ln(4/3)\approx 0.143841$。**块扩散**将序列切分为长度 $B_{\mathrm{blk}}$ 的因果块，把每步总相关限制在 $|\mathcal{U}|\le B_{\mathrm{blk}}$，但边际拟合误差仍须独立评估。

</details>

> **本节失效边界**：式 `(23-20)` 依赖反向单步各位置条件独立分解；若并行步长过大一次性解锁强相关的相邻声学 token，联合熵缺口会诱发局部音色抖动，须采用多步置信度调度或块扩散自回归混合解码。

<a id="e23-02"></a>

#### E23-02：定理证明与退化边界核验（§23.2 · 机器核验 `--exercise E23-02`）

**问题**：在线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$ 下，式 `(23-20)` 的外层权重 $\frac{-{\bar{\alpha}}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}} = \frac{1}{\tau_{\mathrm{mask}}}$ 在 $\tau_{\mathrm{mask}} \to 0^+$ 发散。若被掩码位置的条件平均交叉熵一致有界，为什么负 ELBO 积分仍然有限？

<details>
<summary>提示</summary>

当 $\tau_{\mathrm{mask}} \to 0^+$ 时，式 `(23-20)` 中的掩码指示变量 $\mathbb{I}[x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}]$ 取 1 的概率如何变化？

</details>

<details>
<summary>关键一步</summary>

在线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}} = 1 - \tau_{\mathrm{mask}}$ 下，时刻 $\tau_{\mathrm{mask}}$ 单个位置处于掩码态的边缘概率恰好为 $P(x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}) = 1 - \bar{\alpha}_{\tau_{\mathrm{mask}}} = \tau_{\mathrm{mask}}$，将其对前向加噪分布求期望后与外层权重相乘。

</details>

<details>
<summary>最终答案</summary>

外层发散权重与内层掩码出现概率在期望意义下精确对消：$\frac{1}{\tau_{\mathrm{mask}}} \cdot P(x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}) = \frac{1}{\tau_{\mathrm{mask}}} \cdot \tau_{\mathrm{mask}} \equiv \mathbf{1}$，剩下的是各位置在被掩码条件下的平均交叉熵之和。由题设，它在 $\tau_{\mathrm{mask}} \in (0, 1]$ 上一致有界，故积分有限。

</details>

---

<a name="sec-23-3"></a>

## 23.3 InfoNCE 互信息下界与 PSD 安全 Fréchet 音频距离（FAD）

本节为[第 7 章](07_audio-understanding-reasoning.md)的 CLAP 对比表征、[第 8 章](08_music-sfx-av-generation.md)的音乐与音效生成评测及[第 15 章](15_evaluation-benchmarks-selection.md)的 `FAD` 矩阵平方根陷阱提供非渐近信息论下界与半正定最优传输证明。

<a id="sec-23-3-2"></a>
<a id="sec-23-3-3"></a>

<a name="sec-23-3-1"></a>

### 23.3.1 InfoNCE 对数天花板、PSD 安全 FAD 与有限样本正偏方向

跨模态对比学习用 $1$ 个正例配 $K-1$ 个独立负例训练打分函数 $f(a,t)$（损失定义式 `23-24` 与后验最优解式 `23-25` 见下方折叠证明卡）。借助批次可交换性与 Donsker–Varadhan 变分恒等式，对任意期望损失有限的打分函数 $f$，InfoNCE 损失均给出音频 $A$ 与文本 $T$ 的非渐近互信息下界，且受 $\mathcal{L}_{\mathrm{InfoNCE}}\ge 0$ 限制被 $\ln K$ 硬性封顶：

$$\begin{aligned}
\ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f; K)
&= \mathbb{E}_{P}\!\left[g(a, t_1; t_{2:K})\right] - \ln\mathbb{E}_{Q}\!\left[e^{g(a, t_1; t_{2:K})}\right] \\
&\le D_{\mathrm{KL}}\!\left(P \,\|\, Q\right) = I(A; T_1 \mid T_{2:K}) = I(A; T).
\end{aligned} \tag{23-26}$$

> **符号速译**：$K$ 为对比批内候选总数（1 正例加 $K-1$ 负例）；$P=p(a,t_1)\prod_{j=2}^K p(t_j)$ 为批次联合分布；$Q=p(a)\prod_{m=1}^K p(t_m)$ 为解耦参考分布；$g(a,t_1;t_{2:K})=\ln\frac{Ke^{f(a,t_1)}}{\sum_{m=1}^K e^{f(a,t_m)}}$。在二维相关标准高斯向量对（`d_mi=2`，相关系数 $\rho=0.85$，真实互信息 $I(A;T)=-\ln(1-0.85^2)=\mathbf{1.281934\ \mathrm{nats}}$）上，实测下界随 $K=4/16/64$ 单调逼近 **`0.762909`**、**`1.121021`**、**`1.251332`**。

在音频分布评测中，高斯 2-Wasserstein 距离的闭式形式称为 **Fréchet 音频距离（FAD）**（最优传输推导式 `23-28`～`23-31` 与下段有限样本均值偏差式 `23-33` 见下方证明卡）。当样本数小于嵌入维度（$n<d$，秩亏）时，直接求非对称矩阵积 $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ 的平方根会触发浮点微负根或复共轭根；必须采用显式对称化的半正定（PSD）安全形式配合 `eigvalsh` 与 $\lambda_k^+=\max(\lambda_k,0)$ 截断：

$$\mathrm{FAD}(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right) \tag{23-32}$$

> **符号速译**：$\boldsymbol{\mu}_r,\boldsymbol{\Sigma}_r$ 与 $\boldsymbol{\mu}_g,\boldsymbol{\Sigma}_g$ 分别为参考集与生成集嵌入的均值与半正定协方差阵；$\mathbf{M}=\frac{1}{2}(\tilde{\mathbf{M}}+\tilde{\mathbf{M}}^\top)$（$\tilde{\mathbf{M}}=\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$）保证实对称特征值。对角手算例精确等于 **`4.140000`**（误差 **`0.0`**）；在 $n=5<d=12$ 秩亏压力测试中，对称截断稳定吸收 `-4.3e-16`～`-2.4e-16` 浮点负特征值，输出非负实值 **`17.785776`**。

在独立同分布有限样本（$n_r,n_g\ge 2$，无偏协方差）下，保真度泛函 $\Phi(\mathbf{X},\mathbf{Y})=\operatorname{Tr}((\mathbf{X}^{1/2}\mathbf{Y}\mathbf{X}^{1/2})^{1/2})$ 在半正定锥乘积上**联合凹**（Uhlmann–Lieb 定理）。由多元琴生不等式，有限样本交叉项在期望上严格偏小，叠加均值方差正偏后必有 $\mathbb{E}[\widehat{\mathrm{FAD}}]\ge \mathrm{FAD}_\infty$：

$$\mathbb{E}\!\left[\Phi\!\left(\widehat{\boldsymbol{\Sigma}}_r,\, \widehat{\boldsymbol{\Sigma}}_g\right)\right] \le \Phi\!\left(\mathbb{E}[\widehat{\boldsymbol{\Sigma}}_r],\, \mathbb{E}[\widehat{\boldsymbol{\Sigma}}_g]\right) = \Phi(\boldsymbol{\Sigma}_r,\, \boldsymbol{\Sigma}_g) \tag{23-34}$$

> **符号速译**：$\widehat{\boldsymbol{\Sigma}}_r,\widehat{\boldsymbol{\Sigma}}_g$ 为无偏样本协方差；$\Phi(\cdot,\cdot)$ 为半定规划变分保真度泛函；该不等式确定重复抽样平均偏差必为非负，但单次抽样仍可能偏低，也不自动保证 $1/n$ 线性外推的二阶余项可忽略。

![图 23-SVG2 InfoNCE lnK 天花板与 PSD 特征值截断几何](../figures/svg/svg_ch23_infonce_psd.svg)

**三问读懂图 23-SVG2**：① **小批量为何学不出高互信息细节？** 左栏示出 InfoNCE 下界被 $\ln K$ 硬封顶，真值 $5.0\ \mathrm{nats}$ 时 $K=32$ 最多触及 `3.47 nats`（盲区 `1.53 nats`），须扩至 $K\ge 149$；② **右栏 ① 特征值谱截断如何防复根？** 秩亏（$n<d$）下对称矩阵 $\mathbf{M}$ 零特征值漂移至微负区间（约 `-4.3e-16`），直接开方报复数 `NaN`，须用 `eigvalsh` 提取实谱并按 $\lambda_k^+=\max(\lambda_k,0)$ 截断归零；③ **右栏 ② 半正定锥投影与正偏如何衔接？** 子图 ② 示出 $\lambda_k^+$ 等价于向半正定锥 $\mathbb{S}_+^d$ 做最近 Frobenius 正交投影 $\mathbf{M}_+$（`n=5<d=12` 得 `17.7858`）；再衔接式 `(23-34)` 联合凹性与均值方差项，小样本期望 $\mathbb{E}[\widehat{\mathrm{FAD}}]\ge \mathrm{FAD}_\infty$。

<details data-pdf-mode="open-compact"><summary>推导证明与反例：InfoNCE 变分界、Bures-Wasserstein 最优传输与有限样本 FAD 偏差（式 23-24 ～ 23-34）</summary>

**（1）InfoNCE 贝叶斯最优打分、Donsker–Varadhan 自证与 CLAP 梯度（式 `23-24`～`23-27`）**：定义批次损失与均匀先验后验：

$$\mathcal{L}_{\mathrm{InfoNCE}}(f; K) = -\mathbb{E}\!\left[\ln\frac{e^{f(a, t_1)}}{e^{f(a, t_1)} + \sum_{j=2}^{K} e^{f(a, t_j)}}\right] \tag{23-24}$$

$$P(\text{pos}=1 \mid a, t_{1:K}) = \frac{p(t_1\mid a)\prod_{j=2}^K p(t_j)}{\sum_{m=1}^K p(t_m\mid a)\prod_{j\ne m} p(t_j)} = \frac{\dfrac{p(t_1\mid a)}{p(t_1)}}{\sum_{m=1}^K \dfrac{p(t_m\mid a)}{p(t_m)}} \tag{23-25}$$

故最优打分满足 $e^{f^*(a,t)}\propto\frac{p(a,t)}{p(a)p(t)}$。在解耦分布 $Q$ 下 $t_1,\dots,t_K$ 独立同分布且与 $a$ 独立，由可交换性得 $\mathbb{E}_Q[e^g]=K\mathbb{E}_Q\bigl[\frac{e^{f(a,t_1)}}{\sum_j e^{f(a,t_j)}}\bigr]=\mathbb{E}_Q[1]=1$。对任意可积 $h$ 且 $0<\mathbb{E}_Q[e^h]<\infty$，构造归一化倾斜分布 $\mathrm{d}\tilde{Q}=\frac{e^h}{\mathbb{E}_Q[e^h]}\mathrm{d}Q$，由 $0\le D_{\mathrm{KL}}(P\|\tilde{Q})=D_{\mathrm{KL}}(P\|Q)-\mathbb{E}_P[h]+\ln\mathbb{E}_Q[e^h]$ 立见 Donsker–Varadhan 上界，代 $h=g$ 即证式 `(23-26)`。

**边界反例 5（独立变元非零下界反例）**：由 $\mathcal{L}_{\mathrm{InfoNCE}}\ge 0$ 与式 `(23-26)` 得 $\ln K-\mathcal{L}_{\mathrm{InfoNCE}}\le\min(I(A;T),\ln K)$；常打分 $f\equiv 0$ 给出 `0.0`（`verify_gate3.py` 误差 `0.0`）。若 $A\perp T$、$K=2$、两候选为独立公平二元变量并取打分 $f(a,t)=t$，四种等概率配对的平均损失为 $[2\ln 2+\ln(1+e)+\ln(1+e^{-1})]/4\approx 0.753204$，下界为 **`-0.060057`**（为负），说明独立情形只有最优下界必为零。CLAP 单位归一化嵌入 $\mathbf{u}_a,\mathbf{v}_{t_j}\in\mathbb{S}^{d-1}$ 与温度 $T_{\mathrm{temp}}$ 下的单行梯度呈几何拉推力：

$$\frac{\partial \mathcal{L}_{\mathrm{InfoNCE}}}{\partial \mathbf{u}_a} = \frac{1}{T_{\mathrm{temp}}}\!\left(\sum_{j=1}^{K} p_{1j}\,\mathbf{v}_{t_j} - \mathbf{v}_{t_1}\right) \tag{23-27}$$

**（2）高斯 2-Wasserstein 距离与 Gelbrich 下界推导（式 `23-28`～`23-31`）**：一维标量高斯 $\mathcal{N}(\mu_r,\sigma_r^2)$ 与 $\mathcal{N}(\mu_g,\sigma_g^2)$ 的单调搬运代价为 $(\mu_r-\mu_g)^2+(\sigma_r-\sigma_g)^2$。在 $d$ 维空间，定义最优传输平方代价并中心化 $\tilde{\mathbf{x}}=\mathbf{x}-\boldsymbol{\mu}_r,\ \tilde{\mathbf{y}}=\mathbf{y}-\boldsymbol{\mu}_g$：

$$W_2^2(P_r, P_g) = \inf_{\gamma \in \Pi(P_r, P_g)} \mathbb{E}_{(\mathbf{x},\mathbf{y})\sim\gamma}\!\left[\|\mathbf{x} - \mathbf{y}\|_2^2\right] \tag{23-28}$$

$$W_2^2(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r) + \operatorname{Tr}(\boldsymbol{\Sigma}_g) - 2\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C}) \tag{23-29}$$

先设 $\boldsymbol{\Sigma}_r,\boldsymbol{\Sigma}_g\succ\mathbf{0}$。**直观导读（舒尔补 $\to$ 最优线性映射 $\to$ Bures–Wasserstein）**：由式 `(23-29)`，最小化搬运平方代价等价于最大化交叉协方差的迹 $\operatorname{Tr}(\mathbf{C})$（让两组中心化向量尽量同向配对），但 $\mathbf{C}$ 不能任意放大，必须使 $(\tilde{\mathbf{x}},\tilde{\mathbf{y}})$ 拼成的联合协方差阵半正定——这正是舒尔补约束 `(23-30)` 的来源；做白化归一化后得到收缩阵 $\mathbf{V}$（$\|\mathbf{V}\|_2\le 1$），在全部奇异值方向取满即锁定最优线性搬运 $\mathbf{T}^*$ 与 Bures–Wasserstein 闭式解 `(23-32)`：

$$\begin{bmatrix} \boldsymbol{\Sigma}_r & \mathbf{C} \\ \mathbf{C}^\top & \boldsymbol{\Sigma}_g \end{bmatrix} \succeq \mathbf{0} \iff \boldsymbol{\Sigma}_g - \mathbf{C}^\top \boldsymbol{\Sigma}_r^{-1} \mathbf{C} \succeq \mathbf{0} \tag{23-30}$$

令 $\mathbf{V}=\boldsymbol{\Sigma}_r^{-1/2}\mathbf{C}\boldsymbol{\Sigma}_g^{-1/2}$ 满足谱范数收缩 $\|\mathbf{V}\|_2\le 1$，对 $\mathbf{A}=\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}=\mathbf{P}\mathbf{S}\mathbf{Q}^\top$ 作 SVD 并记 $\mathbf{W}=\mathbf{Q}^\top\mathbf{V}\mathbf{P}$，由 $W_{ii}\le 1$ 得冯·诺依曼迹上界：

$$\operatorname{Tr}(\mathbf{C}) = \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r^{1/2}\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\right) = \operatorname{Tr}\!\left(\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\right) \le \bigl\|\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\bigr\|_* = \operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right) \tag{23-31}$$

取极分解正交因子 $\mathbf{V}^*=\mathbf{Q}\mathbf{P}^\top$ 与对称阵 $\mathbf{B}=\boldsymbol{\Sigma}_r^{-1/2}(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2})^{1/2}\boldsymbol{\Sigma}_r^{-1/2}$，线性高斯映射 $\mathbf{T}^*(\mathbf{x})=\boldsymbol{\mu}_g+\mathbf{B}(\mathbf{x}-\boldsymbol{\mu}_r)$ 精确达到下界；令 $\boldsymbol{\Sigma}+\varepsilon\mathbf{I}$ 取 $\varepsilon\to 0^+$ 延拓至秩亏情形，证得式 `(23-32)`。

**$2\times 2$ 非对角协方差算例（不可交换时为何必须对称化）**：取 $\boldsymbol{\Sigma}_r=\begin{bmatrix}4&0\\0&1\end{bmatrix}$（故 $\boldsymbol{\Sigma}_r^{1/2}=\begin{bmatrix}2&0\\0&1\end{bmatrix}$）与非对角 $\boldsymbol{\Sigma}_g=\begin{bmatrix}2&1\\1&2\end{bmatrix}$。直接相乘得 $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g=\begin{bmatrix}8&4\\1&2\end{bmatrix}$，因两矩阵不可交换而失去对称性（右上 `4` ≠ 左下 `1`），无法调用实对称求解器 `eigvalsh`，在秩亏或病态时会触发复共轭特征值。

改做相似对称化得 $\mathbf{M}=\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}=\begin{bmatrix}8&2\\2&2\end{bmatrix}$，严格实对称半正定且特征值完全不变（$\lambda=5\pm\sqrt{13}\approx 8.6056,\ 1.3944$），开方迹精确等于 $\sqrt{10+4\sqrt{3}}\approx\mathbf{4.1144}$。

对角算例取 $\boldsymbol{\mu}_r=[0,1,-0.5,0.2]^\top$、$\boldsymbol{\mu}_g=[0.5,0.2,-0.5,0.7]^\top$、$\boldsymbol{\lambda}_r=[1,4,9,0.25]$、$\boldsymbol{\lambda}_g=[4,1,16,0.25]$，精确等于 $1.14+3.00=\mathbf{4.140000}$；满秩对称与自距误差均 `< 1e-13`（实测 `2.1e-14`～`7.1e-14`）。

**（3）有限样本正偏与两样本算例（式 `23-33`）**：组间独立时样本均值平方距期望多出两项方差项：

$$\mathbb{E}\!\left[\|\hat{\boldsymbol{\mu}}_r - \hat{\boldsymbol{\mu}}_g\|_2^2\right] = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_r)}{n_r} + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_g)}{n_g} \tag{23-33}$$

因半正定锥是凸集，两组可行块矩阵的凸组合仍可行，故 $\Phi(\mathbf{X},\mathbf{Y})=\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C})$ 联合凹，应用琴生不等式得式 `(23-34)`，合并即证 $\mathbb{E}[\widehat{\mathrm{FAD}}]\ge \mathrm{FAD}_\infty$。**边界反例 6（小样本精确正偏与外推核验边界）**：两组各取 2 个独立标准正态样本时，均值项期望为 `1`，样本标准差 $S=|X_1-X_2|/\sqrt{2}$ 满足 $\mathbb{E}S=\sqrt{2/\pi}$、$\mathbb{E}S^2=1$，协方差项 $(S_r-S_g)^2$ 期望 $2-4/\pi$，总期望精确为 $3-4/\pi$。因联合凹性不决定二阶余项，做 $1/n$ 线性外推时必须固定维度与样本比例、改变样本量重复抽样检验残差与截距稳定性。

</details>

> **本节失效边界**：InfoNCE 互信息下界受 $\ln K$ 天花板限制，小批量难以分辨高互信息声学细节；FAD 依赖嵌入空间的单一多元高斯假设，面对多峰分布或以 `16 kHz` VGGish 特征评测 `48 kHz` 宽带音乐时可能漏报严重听感缺陷。

<a id="e23-03"></a>

#### E23-03：定理证明与退化边界核验（§23.3 · 机器核验 `--exercise E23-03`）

**问题**：若某 CLAP 音频-文本任务的真实互信息为 $I(A;T) = 5.0\ \mathrm{nats}$，而训练 batch size 仅设为 $K = 32$，InfoNCE 下界 $\ln K - \mathcal{L}_{\mathrm{InfoNCE}}$ 受候选数限制，不能超过多少？

<details>
<summary>提示</summary>

回顾式 `(23-26)` 的 InfoNCE 互信息下界 $I(A; T) \ge \ln K - \mathcal{L}_{\mathrm{InfoNCE}}$，思考多分类交叉熵损失 $\mathcal{L}_{\mathrm{InfoNCE}}$ 的非负下界。

</details>

<details>
<summary>关键一步</summary>

由于 $K$ 选 $1$ 归一化 Softmax 交叉熵恒满足 $\mathcal{L}_{\mathrm{InfoNCE}} \ge 0$（仅在正例概率趋近 $1$ 时取极限 $0$），下界表达式被批内候选数上界 $\ln K$ 硬性封顶。

</details>

<details>
<summary>最终答案</summary>

InfoNCE 下界不超过 $\ln 32 \approx \mathbf{3.4657\ \mathrm{nats}}$（受 $K=32$ 的对数天花板限制）；要触及真实互信息 $5.0\ \mathrm{nats}$，需把候选池扩至 $K \ge \lceil e^5 \rceil = \mathbf{149}$。候选数达到该门槛只是必要条件，不能保证下界紧致。

</details>

---

<a name="sec-23-4"></a>

## 23.4 一阶全景声（FOA）有功声强矢量与 $\mathrm{SO}(3)$ 旋转等变性

本节与[第 18 章 §18.3](18_spatial-array-enhancement-bridge.md#sec-18-3)及姊妹书《麦克风阵列信号处理》严格对齐三维右手坐标系：**正前 $+x$（方位角 $\phi=0^\circ$）、正左 $+y$（方位角 $\phi=+90^\circ$，左正）、正上 $+z$（仰角 $\theta_{\mathrm{el}}=+90^\circ$，上正）**，推导 AmbiX（ACN/SN3D）一阶全景声的有功声强方向估计、扩散度界限、$\mathrm{SO}(3)$ Wigner-D 旋转等变性与非保相编解码衰减上界。

<a name="sec-23-4-1"></a>

### 23.4.1 AmbiX 四通道编码、有功声强矢量与扩散度界限

单声道麦克风把四面八方的声波压为一维标量声压，先天丢弃方位信息。**一阶全景声（FOA）**在同一点同步观测零阶全向声压 $W_{\mathrm{FOA}}$ 与三支正交“8 字形”偶极子振速分量 $(X,Y,Z)$。记远场声源单位方向矢量为 $\vec{u}=[\cos\theta_{\mathrm{el}}\cos\phi,\; \cos\theta_{\mathrm{el}}\sin\phi,\; \sin\theta_{\mathrm{el}}]^\top\in\mathbb{S}^2$，四个实球谐通道按 ACN 编号 $0,1,2,3$ 排为 $[W_{\mathrm{FOA}}, Y, Z, X]^\top$：

$$\mathbf{b}_{\mathrm{FOA}}(k,\ell) = \begin{bmatrix} W_{\mathrm{FOA}}(k,\ell) \\ Y(k,\ell) \\ Z(k,\ell) \\ X(k,\ell) \end{bmatrix} = \begin{bmatrix} 1 \\ \cos\theta_{\mathrm{el}}\sin\phi \\ \sin\theta_{\mathrm{el}} \\ \cos\theta_{\mathrm{el}}\cos\phi \end{bmatrix} S(k,\ell) = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} S(k,\ell) \tag{23-35}$$

> **符号速译**：$\phi$ 为水平方位角（正前 $0^\circ$、左正）；$\theta_{\mathrm{el}}$ 为仰角（水平 $0^\circ$、上正）；$S(k,\ell)$ 为声源 STFT 复包络；$\vec{u}=[u_x,u_y,u_z]^\top$ 为单位来波方向矢量；$W_{\mathrm{FOA}}$ 与 $[X,Y,Z]^\top$ 采用 SN3D 半归一化（峰值增益同为 `1`）。

由线性化欧拉动量方程 $\rho_0\partial_t \vec{v}=-\nabla p$，声压空间梯度直接驱动质点加速度：对远场平面波 $p\propto e^{\mathrm{j}(\omega t-\vec{k}\cdot\vec{r})}$，时间求导乘 $\mathrm{j}\omega$、空间求梯度乘 $-\mathrm{j}\vec{k}$，两边虚数因子 $\mathrm{j}$ 恰好抵消，因此远场声压 $W_{\mathrm{FOA}}$ 与归一化质点振速 $\vec{V}=[X,Y,Z]^\top$ 没有 $90^\circ$ 相移、严格同相同落。在 SN3D 口径下定义时频点**有功声强矢量** $\vec{I}_a$、总能量密度 $E$ 与无量纲**声场扩散度** $\psi$（能量上界式 `23-37` 见下方证明卡；未换算的 FuMa $W_{\mathrm{FuMa}}=W_{\mathrm{FOA}}/\sqrt{2}$ 会破坏下述能量界）：

$$\vec{I}_a(k,\ell) = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*(k,\ell)\,\vec{V}(k,\ell)\right\} = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\begin{bmatrix} X \\ Y \\ Z \end{bmatrix}\right\}, \qquad E(k,\ell) = \frac{1}{2}\!\left(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2\right) \tag{23-36}$$

> **符号速译**：$W_{\mathrm{FOA}}^*$ 为全向声压通道的复共轭；$\vec{V}=[X,Y,Z]^\top$ 为归一化质点振速矢量；$\vec{I}_a\in\mathbb{R}^3$ 指向有功能流来波方向；$E\ge 0$ 为时频点局部总声能密度。

对时频声强与总声能取平均后，由有功声强模长不大于总能量密度，定义无量纲声场扩散度 $\psi$：

$$\psi = 1 - \frac{\|\mathbb{E}[\vec{I}_a]\|_2}{\mathbb{E}[E]} \in [0, 1] \tag{23-38}$$

> **符号速译**：$\psi\in[0,1]$ 度量声场混响漫射程度（自由场单一平面波 $\psi=0$，六正交波各向同性扩散场 $\psi=1$）。在 $(\phi=37^\circ,\ \theta_{\mathrm{el}}=22^\circ)$ 上，`verify_gate3.py` 实测自由场 DOA 误差 **`3.55e-15°`**、自由场扩散度 **`0.0`**、扩散场扩散度 **`1.0`**。

<a id="sec-23-4-3"></a>
<a id="sec-23-4-4"></a>

<a name="sec-23-4-2"></a>

### 23.4.2 $\mathrm{SO}(3)$ 旋转等变守恒律、通道相位破坏与几何读图

直观理解旋转等变性：水平面 $\theta_{\mathrm{el}}=0^\circ$ 上正前方 $\phi=0^\circ$ 的声源编码为 $[1,0,0,1]^\top S$，逆时针左转至 $\phi=+90^\circ$ 后变为 $[1,1,0,0]^\top S$——全向 $W_{\mathrm{FOA}}$ 与竖直 $Z$ 不变，能量干净地从 $X$ 切到 $Y$。推广至任意三维旋转 $\mathbf{R}\in\mathrm{SO}(3)$（$\mathbf{R}^\top\mathbf{R}=\mathbf{I}_3,\ \det\mathbf{R}=+1$；Wigner-D 置换矩阵定义与等变证明式 `23-39`～`23-40` 见下方证明卡），先旋转空间声源再编码，与先编码再左乘 $4\times 4$ 块对角阵 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$ 精确相等，有功声强严格协变且欧氏范数守恒：

$$\vec{I}_a' = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^* (\mathbf{R}\vec{V})\right\} = \mathbf{R}\,\vec{I}_a, \qquad \|\vec{I}_a'\|_2 = \sqrt{\vec{I}_a^\top \mathbf{R}^\top \mathbf{R}\vec{I}_a} = \|\vec{I}_a\|_2 \tag{23-41}$$

> **符号速译**：$\mathbf{R}\in\mathrm{SO}(3)$ 为三维右手系实正交旋转矩阵；$\vec{I}_a'$ 为旋转后声场的有功声强矢量。在任意欧拉旋转（$48^\circ,-27^\circ,63^\circ$）上，`verify_gate3.py` 核验正交与等变误差 **`<= 4.5e-16`**、行列式 **`1.0`**、声强协变误差 **`< 1.5e-16`**、范数守恒误差 **`<= 1.2e-16`**。

若普通非保相编解码器独立压缩四通道，在轴 $c\in\{x,y,z\}$ 相对 $W_{\mathrm{FOA}}$ 引入相位漂移 $\Delta\phi_c$，重建有功声强按余弦因子衰减：

$$\hat{I}_{a,c} = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\, u_c\, S\, e^{\mathrm{j}\Delta\phi_c}\right\} = \lvert S\rvert^2\, u_c \cos(\Delta\phi_c), \qquad c \in \{x, y, z\} \tag{23-42}$$

> **符号速译**：$\Delta\phi_c$ 为第 $c$ 偶极子通道相对全向通道 $W_{\mathrm{FOA}}$ 的相位误差；$\hat{I}_{a,c}$ 为重建后该轴有功声强分量。漂移达 $\pm\pi/2$ 时该轴定位彻底归零，超过 $\pi/2$ 则镜像翻转；下混为单声道（抹除 $Y,Z,X$）则令 $\|\vec{I}_a^{\mathrm{mono}}\|_2=\mathbf{0.0}$、$\psi=1.0$。

![图 23-SVG3 FOA 球谐极性与 SO(3) 旋转等变交换图](../figures/svg/svg_ch23_foa_so3.svg)

**三问读懂图 23-SVG3**：① **四通道为何单帧破前后混淆？** 左栏示出零阶单极 $W_{\mathrm{FOA}}$ 与一阶三偶极 $(Y,Z,X)$（仰角 $\theta_{\mathrm{el}}$、方位角 $\phi$ 编码），与 $W_{\mathrm{FOA}}^*$ 乘积取实部时 $+x$ 与 $-x$ 反号；② **右栏如何体现 $\mathrm{SO}(3)$ 等变？** 声源绕 $Z$ 轴转 $+90^\circ$ 再编码，与编码后左乘 $\operatorname{diag}(1,\mathbf{P}_{\mathrm{ACN}}\mathbf{R}\mathbf{P}_{\mathrm{ACN}}^\top)$ 抵达同向量（误差 $\le 4.5\times 10^{-16}$），且服从群同态 $\mathbf{D}^{(1)}(\mathbf{R}_1\mathbf{R}_2)$ 乘法律；③ **为何不能独立压缩？** 式 `(23-42)` 表明相对相移按 $\cos(\Delta\phi_c)$ 衰减声强（$\pm 90^\circ$ 归零），须联合保相量化。

<details data-pdf-mode="open-compact"><summary>推导证明与边界反例：扩散度能量界、Wigner-D 旋转等变、FuMa 换算与保范非等变反例（式 23-37 ～ 23-44）</summary>

**（1）有功声强上界与两个物理退化极限（式 `23-37`）**：由复向量实部模长界、标量齐次性与 AM-GM 不等式逐时频点证明：

$$\|\vec{I}_a\|_2 = \left\|\operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\vec{V}\right\}\right\|_2 \le \lvert W_{\mathrm{FOA}}\rvert\,\|\vec{V}\|_2 \le \frac{1}{2}\!\left(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2\right) = E \tag{23-37}$$

对能量取平均并由三角不等式约束 $\|\mathbb{E}[\vec{I}_a]\|_2\le\mathbb{E}[\|\vec{I}_a\|_2]\le\mathbb{E}[E]$，当平均能量有限为正时即证式 `(23-38)` 满足 $\psi\in[0,1]$。自由场单一平面波代入式 `(23-35)` 得 $\vec{I}_a=|S|^2\vec{u}$、$E=|S|^2$，故 $\psi=0$，单位矢量 $\hat{\vec{u}}=\vec{I}_a/\|\vec{I}_a\|_2$ 精确反解方位角 $\hat{\phi}=\operatorname{atan2}(\hat{u}_y,\hat{u}_x)$ 与仰角 $\hat{\theta}_{\mathrm{el}}=\arcsin(\hat{u}_z)$（与第 18 章 $\operatorname{atan2}(I_z,\sqrt{I_x^2+I_y^2})$ 数值等价）；沿 $\pm x,\pm y,\pm z$ 六束互不相关等能量平面波令成对偶极子抵消，得 $\mathbb{E}[\vec{I}_a]=\mathbf{0}$、$\psi=1$。

**（2）一阶 Wigner-D 置换共轭与等变性零跳步证明（式 `23-39`～`23-40`）**：定义从笛卡尔序 $[X,Y,Z]^\top$ 到 ACN 偶极子序 $[Y,Z,X]^\top$ 的偶置换三轮换矩阵 $\mathbf{P}_{\mathrm{ACN}}$（$\det\mathbf{P}_{\mathrm{ACN}}=+1$）：

$$\begin{aligned}
\mathbf{P}_{\mathrm{ACN}} &= \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad \mathbf{D}^{(1)}(\mathbf{R}) = \mathbf{P}_{\mathrm{ACN}}\,\mathbf{R}\,\mathbf{P}_{\mathrm{ACN}}^\top \in \mathrm{SO}(3), \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) &= \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{D}^{(1)}(\mathbf{R}) \end{bmatrix} \in \mathrm{SO}(4)
\end{aligned} \tag{23-39}$$

它满足群同态 $\mathbf{D}^{(1)}(\mathbf{R}_1\mathbf{R}_2)=\mathbf{D}^{(1)}(\mathbf{R}_1)\mathbf{D}^{(1)}(\mathbf{R}_2)$，与第 18 章式 `(18-21)` 严格一致。直接矩阵乘法证明旋转等变：

$$\begin{aligned}
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\,\mathbf{b}_{\mathrm{FOA}}(\vec{u})
&= \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{P}_{\mathrm{ACN}}\mathbf{R}\mathbf{P}_{\mathrm{ACN}}^\top \end{bmatrix}
\begin{bmatrix} 1 \\ \mathbf{P}_{\mathrm{ACN}}\vec{u} \end{bmatrix} S
= \begin{bmatrix} 1 \\ \mathbf{P}_{\mathrm{ACN}}\mathbf{R}(\mathbf{P}_{\mathrm{ACN}}^\top \mathbf{P}_{\mathrm{ACN}})\vec{u} \end{bmatrix} S \\
&= \begin{bmatrix} 1 \\ \mathbf{P}_{\mathrm{ACN}}(\mathbf{R}\vec{u}) \end{bmatrix} S
= \mathbf{b}_{\mathrm{FOA}}(\mathbf{R}\vec{u}).
\end{aligned} \tag{23-40}$$

因 $\mathbf{R}$ 为实矩阵、可与 $\operatorname{Re}\{\cdot\}$ 交换，进而导出式 `(23-41)`。

**（3）FuMa 到 AmbiX 换算、HOA 推广与保范非等变反例（式 `23-43`～`23-44`）**：对接传统 Furse–Malham 录音（$W_{\mathrm{FuMa}}=W_{\mathrm{FOA}}/\sqrt{2}$，序 $[W_{\mathrm{FuMa}},X,Y,Z]^\top$）与 AmbiX 时须执行线性换算：

$$\mathbf{b}_{\mathrm{AmbiX}} = \begin{bmatrix} W_{\mathrm{FOA}} \\ Y \\ Z \\ X \end{bmatrix} = \begin{bmatrix}
\sqrt{2} & 0 & 0 & 0 \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1 \\
0 & 1 & 0 & 0
\end{bmatrix}
\begin{bmatrix} W_{\mathrm{FuMa}} \\ X \\ Y \\ Z \end{bmatrix} = \mathbf{T}_{\mathrm{FuMa}\to\mathrm{AmbiX}}\,\mathbf{b}_{\mathrm{FuMa}} \tag{23-43}$$

推广至 $N$ 阶高阶全景声（HOA，总通道数 $(N+1)^2$）时，第 $n$ 阶球谐子空间包含 $2n+1$ 个角向正交基（阶数越高波束指向越尖），从 $0$ 阶累加到 $N$ 阶恰有 $\sum_{n=0}^{N}(2n+1)=(N+1)^2$。以二阶 HOA（$N=2$）为例，它由 `1` 路全向单极（$n=0$）+ `3` 路偶极（$n=1$）+ `5` 路四极子（$n=2$）拼成 $1+3+5=\mathbf{9}$ 个通道；三维旋转只在各自同阶子空间内线性混叠、绝不跨阶串扰，旋转算子保持块对角 Wigner-D 结构：

$$\mathbf{D}_{\mathrm{HOA}}^{(N)}(\mathbf{R}) = \operatorname{diag}\!\Big(1,\; \mathbf{D}^{(1)}(\mathbf{R}),\; \mathbf{D}^{(2)}(\mathbf{R}),\; \dots,\; \mathbf{D}^{(N)}(\mathbf{R})\Big) \in \mathrm{SO}\!\bigl((N+1)^2\bigr) \tag{23-44}$$

**边界反例 7（各阶保范不保证等变）**：相同表示下网络算子 $F$ 满足等变要求 $F(D(R)x)=D(R)F(x)$ 对一切旋转成立。仅在各阶保范不足以保证方向正确：在一阶笛卡尔坐标取 $F=\operatorname{diag}(1,-1,-1)$、$R$ 绕 $z$ 轴正转 $90^\circ$，得 $FR\mathbf{e}_x=-\mathbf{e}_y$ 而 $RF\mathbf{e}_x=+\mathbf{e}_y$，两者范数均为 `1` 却方向相反，故核验等变必须逐方向分量比对。

</details>

> **本节失效边界**：在近场声源或强早期反射混响条件下，声压与质点振速存在显著正交相位差，无功声强 $\vec{I}_r=\operatorname{Im}\{W_{\mathrm{FOA}}^*\vec{V}\}$ 非零，单帧有功声强 DOA 会发生偏折，须结合扩散度门控或多帧 HOA 联合建模。

<a id="e23-04"></a>

#### E23-04：定理证明与退化边界核验（§23.4 · 机器核验 `--exercise E23-04`）

**问题**：若某普通神经音频编解码器独立压缩 FOA 四通道，在 $X$ 通道相对 $W_{\mathrm{FOA}}$ 意外引入了 $120^\circ$（$2\pi/3$）相位滞后，原本位于正前方 $+x$ 的声源在重建后会被定位到哪一侧？

<details>
<summary>提示</summary>

FOA 空间声源方向由有功声强向量 $\vec{I}_a \propto \operatorname{Re}(W_{\mathrm{FOA}}^* \cdot [X, Y, Z]^\top)$ 决定（式 `23-42`），相位差余弦的符号直接支配前后象限。

</details>

<details>
<summary>关键一步</summary>

将 $X$ 通道相对于 $W_{\mathrm{FOA}}$ 的相位滞后 $\Delta\phi_x = 120^\circ$ 代入 $X$ 轴重建有功声强公式：$\hat{I}_{a,x} = |S|^2 \cos(\Delta\phi_x) = |S|^2 \cos(120^\circ)$。

</details>

<details>
<summary>最终答案</summary>

$\hat{I}_{a,x} = \mathbf{-\frac{1}{2}|S|^2 < 0}$：有功声强方向符号反转且幅值减半，原本位于正前方（$+x$）的声源会被错误镜像定位至**正后方（$-x$ 侧）**。

</details>

---

<a name="sec-23-5"></a>

## 23.5 G/G/1 Kingman 排队尾延迟与连续时间马尔可夫轮次风险率

本节为[第 9 章](09_full-duplex-dialogue.md)全双工连续时间轮次动力学与[第 10 章](10_voice-agent-engineering.md)实时语音智能体并发排队尾延迟给出重载发散律、Kolmogorov 守恒方程与停顿竞争风险推导。

<a id="sec-23-5-2"></a>
<a id="sec-23-5-3"></a>

<a name="sec-23-5-1"></a>

### 23.5.1 Kingman 重载定律、四态 CTMC 演化与停顿竞争风险

对到达间隔与服务耗时各自独立同分布且互不相关的单台实时推理服务台（平均服务时间 $\mathbb{E}[S]=1/\mu$、到达率 $\lambda$、利用率 $\rho_{\mathrm{util}}=\lambda\mathbb{E}[S]<1$），由 Lindley 递推引入空闲时长并在重载与泊松到达处校准（前置递推与校准推导式 `23-45`～`23-46` 见下方折叠证明卡），导出 **Kingman 排队近似**（泊松到达 $c_a^2=1$ 时精确还原 **M/G/1 Pollaczek–Khinchine 公式**）与 **Little 定律**：

$$W_q^{\mathrm{Kingman}} \approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S], \qquad L_q = \lambda\, W_q \tag{23-47}$$

> **符号速译**：$W_q$ 为平均排队等待时间；$\rho_{\mathrm{util}}<1$ 为服务台利用率；$c_a^2,c_s^2$ 分别为到达间隔与服务耗时的变异系数平方；$L_q$ 为平均排队长。以 $\mathbb{E}[S]=20\ \mathrm{ms}$ 为基准：① 利用率 `0.8` 时，M/M/1（$c_a^2=c_s^2=1$）精确为 **`80.0 ms`**，将服务波动压至 $c_s^2=0.25$ 降至 `50 ms`，定长 M/D/1（$c_s^2=0$）精确减半至 **`40.0 ms`**；② 利用率由 `0.50` 升至 `0.95`（到达率 $25\to 47.5\ \mathrm{req/s}$），M/M/1 等待由 `20 ms` 飙至 `380 ms`（**`19.0×`**），平均系统内请求数 $\lambda(W_q+\mathbb{E}[S])$ 由 `1` 增至 `19`。

在全双工对话连续时间建模中，双向状态空间 $\mathcal{S}=\{\mathrm{SILENCE},\,\mathrm{USER},\,\mathrm{SYSTEM},\,\mathrm{OVERLAP}\}$ 的转移概率矩阵 $\mathbf{P}(t)$ 由速率生成元 $\mathbf{Q}_{\mathrm{ctmc}}$（非对角元非负、行和为零）通过 **Kolmogorov 前向方程**唯一决定：

$$\frac{\mathrm{d}\mathbf{P}(t)}{\mathrm{d}t} = \mathbf{P}(t)\mathbf{Q}_{\mathrm{ctmc}}, \qquad \mathbf{P}(0) = \mathbf{I} \quad\Longrightarrow\quad \mathbf{P}(t) = \exp(t\mathbf{Q}_{\mathrm{ctmc}}) = \sum_{k=0}^{\infty}\frac{t^k}{k!}\mathbf{Q}_{\mathrm{ctmc}}^k \tag{23-48}$$

> **符号速译**：$P_{ij}(t)=P(X_t=j\mid X_0=i)$ 为时长 $t$ 的状态转移概率；$\mathbf{Q}_{\mathrm{ctmc}}\in\mathbb{R}^{4\times 4}$ 为瞬时风险率生成元。在折叠证明卡的真实四态生成元下（双讲退让率 $3.5\ \mathrm{s}^{-1}$ 远高于抢话率 $1.3\ \mathrm{s}^{-1}$），唯一平稳分布为 **`[0.2912, 0.3606, 0.2629, 0.0853]`**（双讲占比仅 `8.53%`）。

用户于 $t=0$ 停顿后，记用户继续发言与系统接话的原因特异性风险率为 $\lambda_{\mathrm{usr}}(t)$ 与 $\lambda_{\mathrm{sys}}(t)$（连续时间下同时发声概率为零且总积分发散）。双方保持沉默的存活函数 $S(t)$ 与不设截止时的系统先接管概率满足：

$$S(t) = \exp\!\left(-\int_0^t \bigl(\lambda_{\mathrm{usr}}(u) + \lambda_{\mathrm{sys}}(u)\bigr)\,\mathrm{d}u\right), \qquad P(\text{sys wins}) = \int_0^{\infty} \lambda_{\mathrm{sys}}(t)\,S(t)\,\mathrm{d}t \tag{23-50}$$

> **符号速译**：$S(t)$ 为停顿持续至 $t$ 尚未被任一方打破的存活概率；$P(\text{sys wins})$ 为系统先于用户开口的最终概率。**2 行常速率指数积分手算**：取 $\lambda_{\mathrm{usr}}=1.2\ \mathrm{s}^{-1},\ \lambda_{\mathrm{sys}}=2.8\ \mathrm{s}^{-1}$，总离开速率为 $1.2+2.8=4.0\ \mathrm{s}^{-1}$，故沉默存活 $S(t)=e^{-4t}$；代入式 `(23-50)` 得 $P(\text{sys wins})=\int_0^\infty 2.8\,e^{-4t}\,\mathrm{d}t = 2.8\cdot\left[-\frac{1}{4}e^{-4t}\right]_0^\infty = \frac{2.8}{4}=\mathbf{0.7}$。若仅观察 `250 ms` 窗，沉默存活 $S(0.25)=e^{-1}\approx\mathbf{0.367879}$，上限截在 `0.25 s` 得窗内系统先接话概率 $0.7(1-e^{-1})\approx\mathbf{0.442484}$。

![图86 G/G/1 Kingman 重载尾延迟发散曲线与四态轮次 CTMC 概率演化](../figures/fig86_appc_ctmc_gg1_tail_latency.png)

**三步读图 86**：① **盯左图 `(a)` 的 `ρ > 0.80` 雪崩区与 `19.0×` 标尺**：蓝色 M/M/1 均值在利用率由 `0.50` 升至 `0.95` 时暴涨 **`19.0×`**（`20 → 380 ms`），红点 Lindley 仿真 $p_{99}$ 尾延迟贴近垂直渐近线；② **对比不同服务抖动的平均等待**：$\rho_{\mathrm{util}}=0.8$ 时，M/M/1 为 `80 ms`、定长 M/D/1 为 `40 ms`，若 $c_a^2=c_s^2=2$ 则式 `(23-47)` 给出 `160 ms`（M/M/1 的 `2×`）；③ **区分右图 `(b)` 叠加的两组模型**：四条实线来自式 `(23-49)` 允许离开后再回静默，锈红虚线来自式 `(23-50)` 另一组速率、仅统计首次离开前存活率，红点高度 `0.368`（窗内系统先接管另算得约 `44.25%`）。

<details data-pdf-mode="open-compact"><summary>推导证明与扩展：Lindley 与 Kingman 校准、CTMC 守恒律、Weibull 风险与尾延迟卷积（式 23-45 ～ 23-52）</summary>

**（1）Lindley 递推、空闲时长互斥与 Kingman 校准（式 `23-45`～`23-46`）**：记到达间隔 $A_n$、服务耗时 $S_n$ 与净增量 $U_n=S_n-A_{n+1}$（均值 $\mathbb{E}[U]=\mathbb{E}[S](1-1/\rho_{\mathrm{util}})<0$，方差 $\sigma_U^2=\operatorname{Var}(S)+\operatorname{Var}(A)$），排队等待满足：

$$W_{n+1} = \max\!\bigl(0,\; W_n + S_n - A_{n+1}\bigr) \tag{23-45}$$

引入服务台空闲时长 $I_n=\max(0,-(W_n+U_n))$，满足 $W_{n+1}-I_n=W_n+U_n$ 与互斥积 $W_{n+1}I_n\equiv 0$。在 $\mathbb{E}[W^2]<\infty$ 且 $W_n\perp U_n$ 的稳态下两边平方取期望：

$$\begin{aligned}
\mathbb{E}[W^2] + \mathbb{E}[I^2]
&= \mathbb{E}[W^2] + 2\,\mathbb{E}[W]\,\mathbb{E}[U] + \mathbb{E}[U^2] \\
\Longrightarrow\quad \mathbb{E}[W] &= \frac{\mathbb{E}[U^2] - \mathbb{E}[I^2]}{-2\,\mathbb{E}[U]} = \frac{\sigma_U^2 + (\mathbb{E}[U])^2 - \mathbb{E}[I^2]}{2\,(1/\lambda - \mathbb{E}[S])}.
\end{aligned} \tag{23-46}$$

**为何将 $c_a^2/\rho_{\mathrm{util}}$ 校准为 $\rho_{\mathrm{util}}\,c_a^2$？** 若直接略去 $(\mathbb{E}[U])^2-\mathbb{E}[I^2]$，代入 $\sigma_U^2=(c_s^2+c_a^2/\rho_{\mathrm{util}}^2)\mathbb{E}[S]^2$ 会得 $\frac{\rho_{\mathrm{util}}c_s^2+c_a^2/\rho_{\mathrm{util}}}{2(1-\rho_{\mathrm{util}})}\mathbb{E}[S]$。

Kingman 将其校准为式 `(23-47)` 基于两条严格理由：第一，重载极限 $\rho_{\mathrm{util}}\to 1^-$ 处 $1/\rho_{\mathrm{util}}$ 与 $\rho_{\mathrm{util}}$ 渐近一致；第二，泊松到达（$c_a^2=1$）下由无记忆性得 $I\mid\{I>0\}\sim\mathrm{Exp}(\lambda)$ 且 $P(I>0)=1-\rho_{\mathrm{util}}$，故 $\mathbb{E}[I^2]=2(1-\rho_{\mathrm{util}})/\lambda^2$，代入分子得 $(c_s^2+1)\mathbb{E}[S]^2$，在任意负载 $\rho_{\mathrm{util}}\in(0,1)$ 精确还原 M/G/1 Pollaczek–Khinchine 公式。

**（2）CTMC 三条守恒律与四态生成元验算（式 `23-49`）**：① **非负与行和为 1**：取 $\gamma\ge\max_i|Q_{ii}|$ 写均匀化分解 $\mathbf{Q}_{\mathrm{ctmc}}=\mathbf{M}-\gamma\mathbf{I}$（$\mathbf{M}\ge\mathbf{0}$）得 $\mathbf{P}(t)=e^{-\gamma t}\exp(t\mathbf{M})\ge\mathbf{0}$，且 $\mathbf{Q}_{\mathrm{ctmc}}\mathbf{1}=\mathbf{0}\Rightarrow\mathbf{P}(t)\mathbf{1}=\mathbf{1}$；② **Chapman–Kolmogorov 半群律**：$t_1\mathbf{Q}_{\mathrm{ctmc}}$ 与 $t_2\mathbf{Q}_{\mathrm{ctmc}}$ 可交换，故 $\mathbf{P}(t_1)\mathbf{P}(t_2)=\mathbf{P}(t_1+t_2)$。

③ **遍历收敛**：连续时间链自动非周期，有限不可约链存在唯一平稳分布 $\boldsymbol{\pi}^\top\mathbf{Q}_{\mathrm{ctmc}}=\mathbf{0}$ 且 $\mathbf{P}(t)\to\mathbf{1}\boldsymbol{\pi}^\top$。`verify_gate3.py` 的四态生成元（单位 $\mathrm{s}^{-1}$）为：

$$\mathbf{Q}_{\mathrm{ctmc}} = \begin{bmatrix}
-3.0 & 1.8 & 1.2 & 0.0 \\
1.5 & -2.5 & 0.4 & 0.6 \\
1.2 & 0.3 & -2.3 & 0.8 \\
0.2 & 3.5 & 1.3 & -5.0
\end{bmatrix} \tag{23-49}$$

数值核验行和误差 **`2.22e-16`**、概率守恒误差 **`1.44e-15`**、半群结合误差 **`1.50e-15`**、平稳残差 **`1.43e-16`**、遍历收敛误差 **`1.89e-15`**。

**（3）非齐次 Weibull 停顿风险率与多阶段对数正态尾延迟卷积（式 `23-51`～`23-52`）**：为打破齐次无记忆指数停留局限，刻画“前 `150 ms` 句中换气极少接管、逾 `300 ms` 语义闭合果断接管”，采用形状 $k>1$、尺度 $\eta>0$ 的 Weibull 风险率（$k=1$ 退化为常速率指数，$k=2$ 为线性攀升 Rayleigh 风险率）：

$$\lambda_{\mathrm{sys}}(t) = \frac{k}{\eta}\left(\frac{t}{\eta}\right)^{k-1}, \qquad S_{\mathrm{sys}}(t) = \exp\!\left(-\int_0^t \lambda_{\mathrm{sys}}(u)\,\mathrm{d}u\right) = \exp\!\left(-\left(\frac{t}{\eta}\right)^{k}\right) \tag{23-51}$$

对[第 10 章](10_voice-agent-engineering.md)与[附录 B](22_appendix-guide.md) `E22-10` 独立串联的 $M$ 阶段对数正态延迟 $L_m\sim\mathrm{LogNormal}(\mu_m,\sigma_m^2)$，独立右偏变量之和虽不再严格对数正态，仍保持单峰右偏形态；Fenton–Wilkinson 近似用一条“均值 $M_1$ 相等、方差 $V_{\mathrm{tot}}$ 相等”的单对数正态曲线拟合总和（$\mu_{\mathrm{eff}}=\ln M_1-\sigma_{\mathrm{eff}}^2/2$，$z_{0.95}=\Phi^{-1}(0.95)\approx 1.6449$），免去蒙特卡洛即可速算端到端 $p95$：

$$\begin{aligned}
M_1 &= \sum_{m=1}^{M} e^{\mu_m + \sigma_m^2 / 2}, \qquad
V_{\mathrm{tot}} = \sum_{m=1}^{M} \bigl(e^{\sigma_m^2} - 1\bigr) e^{2\mu_m + \sigma_m^2}, \\
\sigma_{\mathrm{eff}}^2 &= \ln\!\left(1 + \frac{V_{\mathrm{tot}}}{M_1^2}\right), \qquad
L_{\mathrm{V2V}}^{(p95)} \approx \frac{M_1}{\sqrt{1 + V_{\mathrm{tot}}/M_1^2}}\,\exp\!\left(1.6449\,\sigma_{\mathrm{eff}}\right).
\end{aligned} \tag{23-52}$$

**2 阶段小数字手算例**：设两独立阶段中位数分别为 `100 ms` 与 `200 ms`（$\mu_1=\ln 100,\ \mu_2=\ln 200$），对数标准差同为 $\sigma_1=\sigma_2=0.4$（$e^{0.08}\approx 1.0833,\ e^{0.16}-1\approx 0.1735$）。

1. **算两阶矩**：均值和 $M_1=(100+200)\,e^{0.08}\approx\mathbf{324.99\ \mathrm{ms}}$，总方差 $V_{\mathrm{tot}}=(e^{0.16}-1)(100^2+200^2)e^{0.16}\approx\mathbf{10{,}180.84\ \mathrm{ms}^2}$。
2. **求有效波动与 $p95$**：$\sigma_{\mathrm{eff}}=\sqrt{\ln(1+10180.84/324.99^2)}\approx\mathbf{0.3034}$（独立叠加收窄了相对波动）；代入式 `(23-52)` 得 $L_{\mathrm{V2V}}^{(p95)}\approx \frac{324.99}{\sqrt{1.0964}}\,e^{1.6449\times 0.3034}\approx\mathbf{511.2\ \mathrm{ms}}$（与 20 万次仿真 `512.1 ms` 仅差 `0.9 ms`，而错把两段各自 $p95$ 直接相加会虚高至 `579.3 ms`）。

</details>

> **本节失效边界**：Kingman 近似在极低负载或强突发相关流量下可能低估队列抖动；齐次常速率 CTMC 隐含无记忆指数停留，而人类停顿呈非单调演化，工程部署须由神经网络输出时变风险率代入非齐次式 `(23-50)`。

<a id="e23-05"></a>

#### E23-05：定理证明与退化边界核验（§23.5 · 机器核验 `--exercise E23-05`）

**问题**：某流式声码器平均服务耗时 $\mathbb{E}[S] = 20\ \mathrm{ms}$，在泊松到达（$c_a^2 = 1$）、利用率 $\rho_{\mathrm{util}} = 0.75$ 下运行。假定平均耗时不变，启用 CUDA Graph 把服务抖动从指数分布（$c_s^2 = 1$）压成确定性定长（$c_s^2 = 0$）后，平均排队等待 $W_q$ 降为多少？（注：核验程序另以 $\rho_{\mathrm{util}}=0.8$ 作对照，对应 `80 ms` 与 `40 ms`；本题手算保持题设 $\rho_{\mathrm{util}}=0.75$。）

<details>
<summary>提示</summary>

套用式 `(23-47)` 的 Pollaczek–Khinchine 一般服务分布排队等待公式，固定泊松到达变异系数 $c_a^2 = 1$，对比 $c_s^2 = 1$（M/M/1）与 $c_s^2 = 0$（M/D/1）。

</details>

<details>
<summary>关键一步</summary>

先算负载拥塞因子 $\frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}} = \frac{0.75}{1 - 0.75} = 3$，再代入 $W_q = \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}} \cdot \frac{c_a^2 + c_s^2}{2} \cdot \mathbb{E}[S]$。

</details>

<details>
<summary>最终答案</summary>

优化前（$c_s^2 = 1$）平均排队等待 $W_q = 3 \times 1 \times 20 = \mathbf{60.0\ \mathrm{ms}}$；在题设定长服务条件下（$c_s^2 = 0$）精确减半至 **`30.0 ms`**。

</details>

---

<a name="sec-23-6"></a>

## 23.6 二阶泰勒海森迹 $\operatorname{Tr}(\mathbf{H}_l)$ 量化扰动与 KKT 最优异构分配

本节为[第 14 章](14_streaming-serving-edge.md)的三子系统异构量化铁律给出二阶海森微扰证明、重尾离群峰度 4-bit SQNR 坍塌分析、闭式 KKT 分配定理、预算可行离散解穷举对照及 SmoothQuant 通道均衡边界。

<a id="sec-23-6-3"></a>

<a name="sec-23-6-1"></a>

### 23.6.1 海森迹期望定理、闭式 KKT 律与四档预算可行离散解

在收敛极小点（一阶梯度近似为零、局部海森 $\mathbf{H}_l\succeq\mathbf{0}$；二阶展开式 `23-53` 与 KKT 推导式 `23-56`～`23-58` 见下方折叠证明卡）附近，声码器末层宛如狭窄峭壁、权重微偏即引发损失飙升，而 LLM 主干宛如宽阔盆地、低比特网格也能稳坐谷底。在 Bennett 高分辨率误差独立假设（典型 $B_l\ge 4$）下，四舍五入量化误差近似均匀落在 $[-\Delta_l/2,+\Delta_l/2]$ 区间（密度恒为 $1/\Delta_l$），故单维误差方差由积分 $\int_{-\Delta_l/2}^{\Delta_l/2}\frac{e^2}{\Delta_l}\,\mathrm{d}e=\frac{\Delta_l^2}{12}$ 得出；步长为 $\Delta_l$ 的均匀量化给第 $l$ 层带来的二阶期望损失增量正比于步长平方与海森矩阵迹的乘积：

$$\begin{aligned}
\mathbb{E}[\Delta\mathcal{L}_l]
&= \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l\,\mathbb{E}\!\left[\Delta\mathbf{w}_l \Delta\mathbf{w}_l^\top\right]\right)
= \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l \cdot \frac{\Delta_l^2}{12}\,\mathbf{I}_{N_l}\right) \\
&= \frac{\Delta_l^2}{24}\,\operatorname{Tr}(\mathbf{H}_l).
\end{aligned} \tag{23-54}$$

> **符号速译**：$\Delta\mathbf{w}_l=\widehat{\mathbf{w}}_l-\mathbf{w}_l^*$ 为第 $l$ 层量化扰动；$\mathbf{H}_l=\nabla_{\mathbf{w}_l}^2\mathcal{L}(\mathbf{w}^*)$ 为该层海森矩阵（鞍点处用 Gauss–Newton/Fisher 替代）；$\Delta_l$ 为量化步长；$N_l$ 为该层参数量。在 12 维全耦合正定海森仿真（$\Delta=0.05$、20,000 次采样）中，理论预测 **`0.017503`** 与样本均值 **`0.017531`** 相对误差仅 **`0.161%`**。

定义子系统总灵敏度 $c_l=\frac{1}{24}\operatorname{Tr}(\mathbf{H}_l)R_l^2$（$R_l=2x_{\max,l}$ 为动态全宽）与单位参数灵敏度 $\rho_l=c_l/N_l$。在平均位宽预算 $\bar{B}$ 与总参数量 $N_{\mathrm{tot}}=\sum_l N_l$ 的严格凸约束下，KKT 条件给出唯一全局连续最优位宽分配：

$$B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_{m=1}^{L} \rho_m^{N_m / N_{\mathrm{tot}}}}\right) \tag{23-59}$$

> **符号速译**：$B_l^*$ 为第 $l$ 子系统连续最优位宽；$\bar{B}$ 为全模型平均比特预算；分母为按参数占比加权的灵敏度几何均值。两模块相减得**黄金工程口诀**：$B_a^*-B_b^*=\frac{1}{2}\log_2(\rho_a/\rho_b)$——**灵敏度每高 `16×` 自动多拨 `+2.0000 bit`**，高 `4096×` 自动多拨 `+6.0000 bit`（对照下表 `5.8856 → 7.8856 → 11.8856`；等灵敏度时精确退化为均匀位宽）。

**连续最优解到预算可行离散解的工程落地（穷举验证 4 档可行方案）**：按百万参数计，LLM 骨干、音频编码器与声码器末层的规模为 `[7000, 300, 40]`，单位灵敏度为 `[1, 16, 4096]`，平均 `6.0 bit` 对应总预算 **`44,040`** 百万 bit。连续 KKT 最优解 `[5.8856, 7.8856, 11.8856]` 可把代理损失 $\sum_l c_l 4^{-B_l}$ 压低 **`20.42×`**，但直接逐项向上舍入得到的 `[6, 8, 12]` 与 `[6, 8, 16]` 分别超预算 `840` 与 `1,000` 百万 bit，均不可行。下表在严格守住总预算 $\le 44{,}040$ 百万 bit 与编码器 $\ge 8\ \mathrm{bit}$ 重尾护栏的前提下，给出穷举核验后的 **4 档预算可行离散解**：

| 方案分类 | 位宽（骨干、编码器、声码器末层） | 百万 bit | 代理损失 | 较均匀降损 | 预算判定与工程定位 |
|---|---|---:|---:|---:|---|
| 均匀基线 | `[6, 6, 6]` | `44,040` | `42.8809` | `1.00×` | 严格可行（参照基准） |
| 连续 KKT 最优 | `[5.8856, 7.8856, 11.8856]` | `44,040` | `2.1001` | `20.42×` | 连续松弛理论下界 |
| **层内混合（可行解 1）** | **`[5.875, 8, 12]`** | **`44,005`** | **`2.4329`** | **`17.63×`** | 严格可行（节余 `35`；骨干 `7/8` 层 6b + `1/8` 层 5b，凸组合精确值） |
| **推荐硬件整档（可行解 2）** | **`[5, 8, 16]`** | **`38,040`** | **`6.9092`** | **`6.21×`** | 严格可行（节余 `6,000`；原生 `5b + INT8 + FP16`） |
| **紧凑整数整档（可行解 3）** | `[5, 8, 12]` | `37,880` | `6.9189` | `6.20×` | 严格可行（节余 `6,160`；需非标准 12-bit 打包） |
| **零定制核整档（可行解 4）** | `[4, 8, 16]` | `31,040` | `27.4170` | `1.56×` | 严格可行（省 `29.5%` 显存；主流 `W4A16+INT8+FP16`） |
| 逐项舍入（超限排除） | `[6, 8, 12]` | `44,880` | `1.7920` | — | **超出 `840`（不可行）** |
| 离散参考（超限排除） | `[6, 8, 16]` | `45,040` | `1.7823` | — | **超出 `1,000`（不可行）** |

> **离散选型决策红线**：上述计算基于二阶代理损失模型，硬件显存与听感改善须结合真机实测验收。因 $4^{-B}$ 严格凸，层内混合解 `[5.875, 8, 12]` 须按 $\frac{7}{8}4^{-6}+\frac{1}{8}4^{-5}$ 线性加权计算骨干项，不可直接代入平均位宽 $4^{-5.875}$：真实代理损失为 $7000(\frac{7}{8}4^{-6}+\frac{1}{8}4^{-5})+4800\cdot 4^{-8}+163840\cdot 4^{-12}=2.3499+0.0830=\mathbf{2.4329}$，较均匀基线降损 **`17.63×`**。另外在编码器 $\ge 8\ \mathrm{bit}$ 集合中，`[5, 16, 16]`（`40,440` Mbit）仅比 `[5, 8, 16]` 多降损 `1.06%` 却多占 `2,400` Mbit。实际落地时：需要原生整档不写定制混合核，首选 **`[5, 8, 16]`**（严格不超预算且降损 **`6.21×`**）；支持层内按比例分配位宽，首选 **`[5.875, 8, 12]`**（降损 **`17.63×`**）；受限于通用 `W4A16` 框架时采用 **`[4, 8, 16]`**，仍保编码器与声码器不失真且降损 `1.56×`。

![图87 逐子系统海森敏感度 KKT 最优位宽分配与重尾离群激活 SQNR 跌落曲线](../figures/fig87_appc_hessian_quant_sensitivity.png)

**三步读图 87**：① **看左图 `(a)` 灰色 `6.0b` 基线对比 KKT 柱**：把占比逾 95% 的 LLM 主干微调至青绿柱 **`5.89b`**，即可将编码器抬至 **`7.89b`**、仅占 0.54% 参数的声码器尾层拉升至锈红柱 **`11.89b`**；② **沿右对数轴蓝虚线追踪灵敏度**：$\rho_l$ 按 `1× → 16× → 4096×` 跃升，每高 `16×` 精确加拨 `+2.0 bit`，连续二阶损失骤降 **`20.4×`**；③ **核对右图 `(b)` 的 4-bit 重尾跌落**：等方差高斯激活（青绿实线，样本峰度 `2.98`）4-bit SQNR 为 **`16.13 dB`**，重尾混合高斯激活（锈红虚线，样本峰度 `34.14`）骤跌至 **`4.90 dB`**，差值达 **`11.23 dB`**。

<a id="sec-23-6-4"></a>

<a name="sec-23-6-2"></a>

### 23.6.2 SmoothQuant 离群通道等价平滑

面对峰度 $\kappa_{\mathrm{raw}}=34.14$ 的重尾激活，将激活峰值与权重峰值均为正的通道分别除以和乘以正因子 $s_j>0$（对角阵 $\mathbf{S}=\operatorname{diag}(s_1,\dots,s_{d_{\mathrm{in}}})$），在精确算术下保持矩阵乘输出不变，把激活离群难度平滑转移至权重侧：

$$\mathbf{Y} = \mathbf{X}\mathbf{W}^\top = \bigl(\mathbf{X}\mathbf{S}^{-1}\bigr)\bigl(\mathbf{S}\mathbf{W}^\top\bigr) = \widehat{\mathbf{X}}\widehat{\mathbf{W}}^\top, \qquad s_j = \frac{\max_t \lvert X_{t,j}\rvert^{\alpha_{\mathrm{sq}}}}{\max_o \lvert W_{o,j}\rvert^{1 - \alpha_{\mathrm{sq}}}} \tag{23-60}$$

> **符号速译**：$\mathbf{X},\mathbf{W}$ 为输入激活与线性层权重；$s_j>0$ 为第 $j$ 通道缩放因子；$\alpha_{\mathrm{sq}}\in[0,1]$ 控制迁移强度。当两侧等权取 $\alpha_{\mathrm{sq}}=0.5$ 时，$s_j^*=\sqrt{M_X/M_W}$ 同时最小化缩放后两侧峰值之和与最大值（例如 $M_X=64, M_W=1 \Rightarrow s_j^*=8$，两侧均衡为 `8`）；若任一侧峰值为零，令 $s_j=1$ 跳过缩放。

![图 23-SVG-2：SmoothQuant 离群通道等价平滑示意图（对角缩放 S⁻¹ / S 把激活单通道尖峰平缓迁移至权重侧）](../figures/svg/svg_ch23_smoothquant_migration.svg)

*图 23-SVG-2 导读（三步读懂等价迁移）*：① **先看左栏**：激活 $\mathbf{X}$ 在少数离群通道竖起远超常态的尖峰，直接量化会撑宽整组步长；② **再看中栏**：在线性层输入除 $s_j$、权重同列乘 $s_j$，矩阵乘输出 $\mathbf{Y}=\mathbf{X}\mathbf{W}^\top$ 数学上严格恒等；③ **最后看右栏**：缩放后激活与权重峰值拉平对齐（如 `64` 与 `1` 均衡为两侧各 `8`），双双落入 INT8 安全区。

<details data-pdf-mode="open-compact"><summary>推导证明与反例：二阶泰勒与 Hutchinson 迹、重尾反例、KKT 与 SmoothQuant 边界（式 23-53 ～ 23-60）</summary>

**（1）二阶块对角展开与 Hutchinson 随机迹估计（式 `23-53`、`23-55`）**：在极小点 $\nabla_{\mathbf{w}_l}\mathcal{L}(\mathbf{w}^*)\approx\mathbf{0}$ 处做二阶泰勒展开：

$$\Delta\mathcal{L} = \mathcal{L}(\mathbf{w}^* + \Delta\mathbf{w}) - \mathcal{L}(\mathbf{w}^*) \approx \sum_{l=1}^{L} \frac{1}{2}\,\Delta\mathbf{w}_l^\top \mathbf{H}_l\, \Delta\mathbf{w}_l \tag{23-53}$$

在 Bennett 假设下各误差分量满足 $\mathbb{E}[e_{l,j}e_{l,k}]=\frac{\Delta_l^2}{12}\delta_{jk}$，由迹循环交换律导出式 `(23-54)`。大模型无法显式存储 $N_l\times N_l$ 海森矩阵，采用 Rademacher 探针 $\mathbf{v}\in\{-1,+1\}^{N_l}$（满足 $\mathbb{E}[\mathbf{v}\mathbf{v}^\top]=\mathbf{I}_{N_l}$）配合一次额外反传算海森向量积 $\mathbf{H}_l\mathbf{v}=\nabla_{\mathbf{w}_l}(\mathbf{v}^\top\nabla_{\mathbf{w}_l}\mathcal{L})$：

$$\mathbb{E}_{\mathbf{v}}\!\left[\mathbf{v}^\top \mathbf{H}_l \mathbf{v}\right] = \operatorname{Tr}\!\left(\mathbf{H}_l\,\mathbb{E}[\mathbf{v}\mathbf{v}^\top]\right) = \operatorname{Tr}(\mathbf{H}_l) \tag{23-55}$$

Rademacher 探针方差仅为 $2\sum_{j\ne k}H_{l,jk}^2$，对对角海森方差精确为零，避免了高斯探针额外的 $+2\sum_j H_{l,jj}^2$。注意区分两类二阶量化路线：**HAWQ-V2**（Dong 等，`arXiv:1911.03852`）用平均正向海森迹 $\operatorname{Tr}(\mathbf{H}_l)/N_l$ 做**跨层**位宽分配；**GPTQ / OBS**（Frantar 等，`arXiv:2210.17323`）在**层内**用经验海森 $\mathbf{H}_F=2\mathbf{X}_l\mathbf{X}_l^\top$ 的逆对角元逐列补偿权重。

**$2\times 2$ 对称阵 3 行手算直觉（为何 Rademacher 消掉全部对角线方差）**：设 $\mathbf{H}=\begin{bmatrix}h_{11}&h_{12}\\h_{12}&h_{22}\end{bmatrix}$ 与独立零均值单位方差探针 $\mathbf{v}=[v_1,v_2]^\top$：

1. **一般展开**：$\mathbf{v}^\top\mathbf{H}\mathbf{v}=h_{11}v_1^2+h_{22}v_2^2+2h_{12}v_1v_2$。
2. **Rademacher 探针（$v_j\in\{-1,+1\}$）**：因 $v_1^2\equiv 1,\ v_2^2\equiv 1$ 恒为常数，对角两项锁死为常数 $h_{11}+h_{22}=\operatorname{Tr}(\mathbf{H})$，全部随机性只剩交叉项 $2h_{12}v_1v_2$，方差仅为 $4h_{12}^2$（对角阵 $h_{12}=0$ 时一次采样即零方差命中）。
3. **标准高斯探针（$v_j\sim\mathcal{N}(0,1)$）**：因 $\operatorname{Var}(v_j^2)=2$，对角项额外注入 $2h_{11}^2+2h_{22}^2$ 方差（例如 $\mathbf{H}=\operatorname{diag}(3,1)$ 时，Rademacher 方差为 **`0`**，高斯探针方差高达 **`20`**）。

**（2）重尾离群峰度放大步长与非单调降幅反例（式 `23-56`）**：均匀量化步长由区间全宽 $R_l=2x_{\max,l}$ 决定：

$$\Delta_l(B_l) = \frac{R_l}{2^{B_l} - 1} \approx R_l\, 2^{-B_l} \quad\Longrightarrow\quad \Delta_l^2 \approx R_l^2 \cdot 4^{-B_l} \tag{23-56}$$

`verify_gate3.py` 采用等方差二分量高斯尺度混合模型 $(1-p)\mathcal{N}(0,1)+p\mathcal{N}(0,s^2)$（$p=0.02,s=7.0,N=50{,}000$，种子 `2026`），确保各阶矩有限，闭式理论峰度 $\kappa_{\mathrm{raw}}=\mathbf{38.27}$。当少数离群通道拉远极值 $x_{\max}$ 时，整组步长成倍放宽，迫使 `99%` 的正常幅值挤在极少数粗糙台阶内；在满 $2^B$ 电平补码网格 $[-2^{B-1},2^{B-1}-1]$、步长 $\Delta=2x_{\max}/(2^B-1)$ 下，4-bit 高斯与重尾 SQNR 分别为 `16.13 dB` 与 `4.90 dB`。

**边界反例 8（重尾 SQNR 降幅非单调与离散纯整数极小值陷阱）**：在 `2～8 bit` 各档重尾 SQNR 均低于高斯，但 5 位降幅 `11.82134 dB` 略高于 6 位 `11.80193 dB`，并非随位宽严格单调（高分辨率峰值比估计约 $20\log_{10}(x_{\max,\mathrm{heavy}}/x_{\max,\mathrm{gauss}})\approx 11.8\ \mathrm{dB}$）。另在 `{2,3,4,5,6,8,12,16}` 离散全穷举中，纯整数数学极小值是 `[6, 5, 12]`（`43,980` Mbit，损失 `6.4062`，降损 `6.69×`），但它把重尾音频编码器压至 `5 bit`（低于 LLM 主干），违背重尾峰度护栏，故生产不选用。

**（3）严格凸 KKT 推导与 SmoothQuant AM-GM 证明（式 `23-57`～`23-58`）**：求解严格凸优化问题

$$\min_{\{B_l\}} \sum_{l=1}^{L} c_l\, 4^{-B_l} \qquad \text{s.t.}\quad \sum_{l=1}^{L} N_l B_l \le N_{\mathrm{tot}}\,\bar{B} \tag{23-57}$$

构造拉格朗日函数 $\mathscr{L}(\mathbf{B},\nu)=\sum_l c_l 4^{-B_l}+\nu(\sum_l N_l B_l - N_{\mathrm{tot}}\bar{B})$ 并求驻点偏导：

$$\begin{aligned}
\frac{\partial \mathscr{L}}{\partial B_l} &= -c_l (\ln 4)\, 4^{-B_l} + \nu N_l = 0 \\
\Longrightarrow\quad 2^{-2 B_l^*} = 4^{-B_l^*} &= \frac{\nu}{(\ln 4)\,\rho_l} \\
\Longrightarrow\quad B_l^* &= \frac{1}{2}\log_2 \rho_l - \frac{1}{2}\log_2\!\left(\frac{\nu}{\ln 4}\right).
\end{aligned} \tag{23-58}$$

由驻点条件必有 $\nu>0$，互补松弛性迫使预算取紧等号，结合对角海森元 $c_l(\ln 4)^2 4^{-B_l}>0$ 与 Slater 条件知唯一全局极小解即式 `(23-59)`；加入上下界后须固定触界项再对其余项重算预算。对 SmoothQuant，记 $M_X,M_W>0$，缩放后 $\widehat{M}_X\widehat{M}_W=M_XM_W$ 恒定，由算术-几何均值不等式 $\widehat{M}_X+\widehat{M}_W\ge 2\sqrt{M_XM_W}$ 与 $\max(\widehat{M}_X,\widehat{M}_W)\ge\sqrt{M_XM_W}$ 同时取等当且仅当 $s_j^*=\sqrt{M_X/M_W}$；按 $G_{\mathrm{grp}}=64$ 或 `128` 分组或采用 `W4A8` / 动态 `INT8` 时，同组其余通道亦决定区间全宽 $R_l$，须实测任务误差。

</details>

> **本节失效边界**：式 `(23-53)` 与式 `(23-59)` 基于极小点二阶局部近似及跨层误差独立假设；位宽压至极低区间（如 $B_l\le 2\ \mathrm{bit}$）令权重跃出局部二次吸引盆，或存在强跨层循环误差放大时，静态对角海森迹会低估真实退化，须结合量化感知训练（QAT）与副语言盲测验收。

<a id="e23-06"></a>

#### E23-06：定理证明与退化边界核验（§23.6 · 机器核验 `--exercise E23-06`）

**问题**：（1）若某音频编码器层单位灵敏度比 LLM 主干高 `256×`，按 KKT 黄金口诀应比 LLM 多配多少比特？（2）若某通道激活峰值为 $M_X = 64$、权重峰值为 $M_W = 1$，取 SmoothQuant 最优缩放因子 $s_j^*$ 后，两侧峰值各变为多少？

<details>
<summary>提示</summary>

第（1）问使用 §23.6 海森迹拉格朗日 KKT 最优位宽差公式 $\Delta B^* = \frac{1}{2}\log_2(\rho_a / \rho_b)$；第（2）问令缩放后激活峰值 $M_X / s_j$ 与权重峰值 $M_W s_j$ 相等。

</details>

<details>
<summary>关键一步</summary>

分别建立两道等式：（1）代入灵敏度比 $\rho_a / \rho_b = 256 = 2^8$ 求 $\frac{1}{2}\log_2(2^8)$；（2）由 $M_X / s_j^* = M_W s_j^*$ 解出几何均值缩放因子 $s_j^* = \sqrt{M_X / M_W} = \sqrt{64 / 1}$。

</details>

<details>
<summary>最终答案</summary>

- **（1）最优额外位宽**：$\Delta B^* = \mathbf{+4\ \mathrm{bit}}$。
- **（2）SmoothQuant 均衡结果**：最优缩放因子 $s_j^* = \mathbf{8}$，缩放后激活与权重峰值同为 $\widehat{M}_X = \widehat{M}_W = \mathbf{8}$。

</details>

---

<a name="sec-23-7"></a>

## 23.7 关卡 3 数学全景统一与零 GPU 校验总览

回顾全书从第 0 章到本附录的理论体系，横跨信号前端、神经编解码、全模态主干、语音与音视频任务、全双工对话、强化学习后训练与流式推理部署的数十组方程，最终汇入三条数学主线：声波在时频与球谐空间中的能量相位守恒（关卡 1A/1B + §23.4）；信息瓶颈下的量化、互信息下界与连续/离散概率传输（关卡 2a/2b + §23.2 + §23.3）；在线交互中的策略梯度方差控制、连续时间随机过程与二阶曲率资源分配（§23.1 + §23.5 + §23.6）。

![图142 关卡 3 六大进阶数学分支与全书核心工程与前沿章节的统一理论映射](../figures/fig142_concept_gate3_math_unification.png)

**三步读图 142（三层数学依赖网络）**：① **先看底栏四座基础关卡地基**：`1A`（Ch0 §0.1）、`1B`（Ch0 §0.2）、`2a`（Ch3–4）与 `2b`（Ch5–6），中层每个 §23.x 卡片底部的彩色标签直接标明前置地基，零交叉线清晰映射依赖；② **横扫中层六座关卡 3 工具箱（§23.1–§23.6）**：核对 §23.1 严格区分 $\rho_{\mathrm{ref}}$、$\rho_t$ 与奖励 $r$（以及 $k_3$ 与 GSPO $s_j$），以及 §23.2 显式标明吸收态生成元为反幂等 $\mathbf{Q}_{\mathrm{abs}}^2=-\mathbf{Q}_{\mathrm{abs}}$；③ **沿向上箭头直达顶层六组主干与四大前沿专题**：实线指向主责落地章（`Ch12–13`、`Ch17 前沿 I`、`Ch15 (+Ch7/8)`、`Ch18 前沿 II`、`Ch9–10 (+Ch19)`、`Ch14 (+Ch16/20)`），橙色虚线 `§23.5 → Ch14` 标出排队尾延迟定理在流式推理服务中的跨域复用，底栏同步总览四大前沿专题 `Ch17–Ch20`。

在仓库根目录执行以下命令，可在 `0.08 s` 内独立复验本附录全部六节的解析梯度、概率守恒、旋转等变与最优化定理：

```bash
.venv/bin/python -m codes.chapters.appendix_c.verify_gate3
```

| 证明模块与自测锚点 | 核心定理与验证对象 | 关键机器核验数值（`verify_gate3.py`） | 调用本节的主线与专题章节 |
|---|---|---|---|
| **§23.1 · [`E23-01`](#e23-01)** | REINFORCE 基线、PPO、DPO/SimPO、$k_3$ KL、GRPO/GSPO 与 DiffRO | DPO 消元误差 `<= 2.22e-16`；$k_3$ 方差降 `62.5×`；GSPO 线性方差降 `249.5×`；DiffRO 误差 `< 5e-11` | Ch 12–13（及 Ch 4/5/7/11 接口） |
| **§23.2 · [`E23-02`](#e23-02)** | 吸收态 CTMC 反幂等指数、连续时间 ELBO 与 VRPO 对偶采样 | 反幂等误差 `0.0`；矩阵指数误差 `<= 2.22e-16`；ELBO 误差 `0.0012`；VRPO 方差降 `12,475×` | Ch 17（DIFFA-2 / Omni-Diffusion） |
| **§23.3 · [`E23-03`](#e23-03)** | InfoNCE 互信息下界与 PSD 安全 Bures–Wasserstein FAD | 真值 `1.2819 nats`（$K=4/16/64$ 得 `0.76/1.12/1.25`）；对角 FAD 误差 `0.0`；秩亏非负 `17.7858` | Ch 7、Ch 8、Ch 15 |
| **§23.4 · [`E23-04`](#e23-04)** | FOA AmbiX 有功声强、扩散度与 $\mathrm{SO}(3)$ Wigner-D 等变 | DOA 误差 `3.55e-15°`；自由/扩散场 $\psi = 0.0 / 1.0$；等变误差 `<= 4.5e-16`；单声道强度归 `0.0` | Ch 18（直连姊妹书阵列前端） |
| **§23.5 · [`E23-05`](#e23-05)** | G/G/1 Kingman 尾延迟与四态轮次 CTMC 前向方程 | M/M/1 `80 ms` vs. M/D/1 `40 ms`；$\rho:0.5\to 0.95$ 增 `19×`；CTMC 守恒/半群误差 `< 2.5e-15` | Ch 9、Ch 10（及 Ch 14 复用） |
| **§23.6 · [`E23-06`](#e23-06)** | 海森迹微扰、离群峰度、KKT 连续解与四档可行离散解 | 海森迹相对误差 `0.161%`；重尾（$\kappa_{\mathrm{raw}}=34.14$）4-bit 跌 `>11 dB`；连续 `20.42×`、混合 `[5.875,8,12]` `17.63×`（`2.4329`）、整档 `[5,8,16]` `6.21×` | Ch 14（异构量化与 `T-Mimi`） |

在将这些定理改写为生产代码或新算法之前，应逐项核验下表列出的**核心数学前提与零成本退化自检**：凡是新实现无法在退化极限回归闭式解，几乎必然存在符号反转、梯度漏项或归一化常数错误。

| 关卡 3 模块 | 核心数学前提 | 必跑退化极限自检（单元测试锚点） | 违背前提时的工程补偿机制 |
|---|---|---|---|
| **§23.1 RL 与 DiffRO** | 采样分布绝对连续、KL 锚定有效、token 奖励无严重域偏移 | 同策略步 $\rho_t \equiv 1$ 回归标准策略梯度；$L=1$ 时 GSPO 退化为 GRPO；$\rho_{\mathrm{ref}} \equiv 1$ 时 $k_3 = 0$ | 难度过滤防零方差坍塌；收紧 $\varepsilon_{\mathrm{GSPO}}$ 与 KL 权重；定期真声码器盲听抽检 |
| **§23.2 离散扩散与 VRPO** | 前向各位置独立加噪、反向步长足够细以压低联合熵缺口 | 线性调度下 $\tau_{\mathrm{mask}}\cdot(1/\tau_{\mathrm{mask}}) = 1$ 奇点相消；单步解锁 $\lvert\mathcal{U}\rvert=1$ 时总相关 $\mathcal{I} = 0$ | 改用块扩散流式化限制局部总相关；偏好对齐强制开启共享时刻加对偶对采样 |
| **§23.3 InfoNCE 与 FAD** | 负例独立取自边际，FAD 采用多元高斯拟合 | 独立数据配常打分时损失为 $\ln K$，同一总体自比 FAD 为零 | 检查负例来源，并以固定维度重复抽样检验 $1/n$ 外推残差 |
| **§23.4 FOA 与 $\mathrm{SO}(3)$** | 远场平面波同相假设、通道间增益与相位严格校准 | 自由场 $\psi = 0$、六正交波扩散场 $\psi = 1$；三维旋转下 $\lVert\vec{I}_a\rVert_2$ 精确不变 | 强混响场结合扩散度加权或升级 HOA；编解码器采用联合保相空间残差量化 |
| **§23.5 Kingman 与 CTMC** | 到达与服务近似平稳独立、有限状态链不可约遍历 | $c_a=c_s=1$ 还原 M/M/1；$c_s=0$ 还原 M/D/1；任意 $t$ 下 $\mathbf{P}(t)\mathbf{1}=\mathbf{1}$ | 并发服务预留 $\rho_{\mathrm{util}} < 0.75$ 冗余；长停顿建模改用神经时变非齐次风险率 |
| **§23.6 海森迹与 KKT** | 收敛极小点附近二次局部有效、跨层量化误差近似独立 | 等灵敏度退化为均匀位宽 $B_l^* \equiv \bar{B}$；随机探针 $\mathbb{E}[\mathbf{v}\mathbf{v}^\top] = \mathbf{I}$ 精确无偏 | 极低位宽切入 QAT；高离群编码器加 SmoothQuant 与细粒度分组；声码器末层锁死 FP16/FP32 |

至此，全书从声波采样与分贝标度起步，历经听觉前端、神经编解码、全模态主干、核心语音与音视频任务、全双工对话与实时语音智能体工程、大规模数据工程与多模态预训练（第 11 章）、音频强化学习、流式推理与异构量化、评测红线与系统选型、四大跨学科前沿专题，最终在三篇附录工具箱中完成了全局符号、全栈排障与高阶数学的完整收束。开源权重、推理框架与商业接口必将持续快速迭代，但决定声学与全模态智能上限的物理守恒律、信息瓶颈与实时工程纪律历久弥新；愿本书留下的每一行零 GPU 核验代码与每一条可证伪失效边界，成为读者长期探索语音与全模态智能世界的可靠坐标。
