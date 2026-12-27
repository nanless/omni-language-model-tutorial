# 附录 C · 关卡 3 进阶数学工具箱（按需查阅）

🌐 **简体中文** ｜ [English](../chapters_en/23_appendix-advanced-math.md)

> **实战手册与互动实验联动**：参照 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md#sec-3-1) 了解 `verl-omni` 与 `ms-swift` 分布式 GRPO/GSPO 配方，在 [HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md#sec-2-4) 查阅 `appendix_c` 零 GPU 验证套件；同时用 [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html) 验证流匹配 ODE 轨迹界，[Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 诊断 GRPO 零方差坍缩与 DiffRO，以及 [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html) 演练 Hessian 混合精度量化与三维 FOA 有源声强指南针。

本附录按专题收录全书关卡 3 进阶数学证明库，服务于后训练对齐（§23.1 → Ch 12–13）、吸收态离散扩散与 VRPO（§23.2 → Ch 17）、InfoNCE 与 PSD 安全 FAD（§23.3 → Ch 7–8、15）、一阶全景声核心结论与 Ch 18 桥接（§23.4 → Ch 18）、排队尾延迟与连续时间马尔可夫轮次模型（§23.5 → Ch 9–10、14）以及二阶海森量化 KKT 分配（§23.6 → Ch 14）。全部公式按推导自然顺位单调编号，遵守[附录 A](21_appendix-symbols-math.md)全局符号规范 `N1`–`N8`。

运行 [证明核验程序](../codes/chapters/appendix_c/verify_gate3.py) 可在 `0.08 s` 内独立复验全部六节定理，支持 `--exercise E23-01`（或 `--exercise 23.1`）逐节运行。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| PPO 不对称截断、DPO 配分相消、$k_3$ KL、GSPO 与 DiffRO（[§23.1](#sec-23-1)） | 式 (23-1) ～ 式 (23-14) | 图 85 | [`E23-01`](#e23-01) |
| 吸收态掩码连续时间离散扩散 ELBO 奇点相消与 VRPO 方差界（[§23.2](#sec-23-2)） | 式 (23-15) ～ 式 (23-23) | 图 23-SVG1 | [`E23-02`](#e23-02) |
| InfoNCE 互信息对数天花板、PSD 安全 FAD、`SIM-r` 共偏与 Bradley–Terry Elo（[§23.3](#sec-23-3)） | 式 (23-24) ～ 式 (23-34) | 图 23-SVG2 | [`E23-03`](#e23-03) |
| 一阶全景声（FOA）核心结论、Wigner-D 球谐旋转群与 FuMa 变换（[§23.4](#sec-23-4)） | 式 (23-35) ～ 式 (23-42) | 图 23-SVG3 | [`E23-04`](#e23-04) |
| Kingman/P-K 排队尾延迟、CTMC 轮次生成元与海森 KKT 分配（[§23.5](#sec-23-5)、[§23.6](#sec-23-6)、[§23.7](#sec-23-7)） | 式 (23-45) ～ 式 (23-60) | 图 86、图 87、图 142、图 23-SVG4 | [`E23-05`](#e23-05)、[`E23-06`](#e23-06) |

---

<a name="sec-23-1"></a>

## 23.1 音频强化学习、偏好对齐与直通 Gumbel-Softmax 推导

本节为[第 12 章](12_multimodal-sft-and-preference.md)与[第 13 章](13_audio-reinforcement-learning.md)提供策略梯度基线方差、PPO 截断梯度、DPO/SimPO 配分消元、$k_3$ KL 估计量、GSPO 方差压缩及 DiffRO 雅可比的严格证明。

<a id="sec-23-1-4"></a>
<a name="sec-23-1-1"></a>

### 23.1.1 策略梯度最优基线、PPO 截断与 DPO/SimPO 消元

语音后训练面对离散音频 token 采样不可微的难题，而自然度、声学推理答案与打断时机只能在整句结束后给出标量奖励 $r(x,y)$。策略梯度把离散期望求导改写为对数似然加权求导，离线偏好利用吉布斯最优解消去配分函数，DiffRO 则借助 Gumbel-Softmax 连续松弛反传梯度。

**二动作最优基线口算锚点**：设二动作策略 $\boldsymbol{\pi} = [\frac{4}{5}, \frac{1}{5}]^\top$、奖励 $\mathbf{r} = [2, 1]^\top$。两动作得分向量 $\mathbf{s}_0 = [\frac{1}{5}, -\frac{1}{5}]^\top$ 与 $\mathbf{s}_1 = [-\frac{4}{5}, \frac{4}{5}]^\top$，平方范数比为 $\|\mathbf{s}_1\|_2^2 : \|\mathbf{s}_0\|_2^2 = 16 : 1$。按得分平方范数加权直接口算最优基线：$b^* = \frac{\frac{4}{5}\cdot 2\cdot 1 + \frac{1}{5}\cdot 1\cdot 16}{\frac{4}{5}\cdot 1 + \frac{1}{5}\cdot 16} = \frac{24/5}{20/5} = \mathbf{\frac{6}{5}}$（即 `1.2`，低于均值基线 $b_{\mathrm{mean}} = \frac{9}{5} = 1.8$）。

代入检验：选动作 0 得 $(2 - \frac{6}{5})\mathbf{s}_0 = [\frac{4}{25}, -\frac{4}{25}]^\top$，选动作 1 得 $(1 - \frac{6}{5})\mathbf{s}_1 = [\frac{4}{25}, -\frac{4}{25}]^\top$，两分支梯度完全一致，方差精确归零；均值基线则将无基线迹方差压至四分之一。另在 `verify_gate3.py` 的四动作脚本复现中，机器算得迹方差由无基线 `0.35` 经均值基线 `0.16` 压至最优基线 `0.14`（完整精度见 `--exercise E23-01` 输出，期望严格无偏）。

<details data-pdf-mode="open-compact"><summary>前置推导：REINFORCE 得分恒等式与无偏基线引理（式 23-1 ～ 23-2）</summary>

设 $\pi_\theta(y\mid x)>0$ 对 $\theta$ 可微且输出支撑有限或满足控制收敛条件，由 $\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\ln\pi_\theta$ 展开得：

$$\begin{aligned}
\nabla_\theta J(\theta)
&= \nabla_\theta \sum_{y} \pi_\theta(y\mid x)\, r(x,y)
= \sum_{y} r(x,y)\,\nabla_\theta \pi_\theta(y\mid x) \\
&= \sum_{y} \pi_\theta(y\mid x)\, r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)
= \mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right].
\end{aligned} \tag{23-1}$$

式中：$J(\theta)$ 为期望回报，$\pi_\theta(y\mid x)$ 为策略分布，$r(x,y)$ 为轨迹标量奖励。对任意不依赖采样输出 $y$ 的基线 $b(x)$，其期望偏移恒为零：

$$\mathbb{E}_{y\sim\pi_\theta}\!\left[b(x)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right] = b(x)\sum_{y} \nabla_\theta \pi_\theta(y\mid x) = b(x)\,\nabla_\theta \!\left(\sum_{y}\pi_\theta(y\mid x)\right) = b(x)\,\nabla_\theta(1) = \mathbf{0} \tag{23-2}$$

式中：$b(x)$ 为仅依赖输入 $x$ 的常数基线。记 $\mathbf{s}_\theta(y)=\nabla_\theta\ln\pi_\theta(y\mid x)$ 与 $\hat{\mathbf{g}}_b=(r-b)\mathbf{s}_\theta$，展开迹方差对 $b$ 求导得 $-2\mathbb{E}[(r-b)\|\mathbf{s}_\theta\|_2^2]=0$，二阶导严格为正，唯一驻点给出式 `(23-3)`。

</details>

在得分二阶矩有限且非退化的前提下，最小化 REINFORCE 迹方差的唯一最优常数基线按得分向量平方范数加权：

$$b^*(x) = \frac{\mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]}{\mathbb{E}_{y\sim\pi_\theta}\!\left[\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]} \tag{23-3}$$

> **符号速译**：$b^*(x)$ 为最优常数基线；$r(x,y)$ 为标量奖励；$\nabla_\theta\ln\pi_\theta(y\mid x)$ 为得分向量（低概率动作得分范数更大、权重更高）；当得分范数与奖励近似独立时退化为均值基线 $V(x)$。

在离策略更新中，PPO 用悲观下界构造不对称信任域。定义单步截断代理目标：

$$L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_{t}\!\left[\min\!\Big(\rho_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\!\bigl(\rho_t(\theta),\, 1-\varepsilon_{\mathrm{clip}},\, 1+\varepsilon_{\mathrm{clip}}\bigr)\hat{A}_t\Big)\right] \tag{23-4}$$

式中：$\rho_t(\theta)=\pi_\theta(y_t\mid x,y_{<t})/\pi_{\mathrm{old}}(y_t\mid x,y_{<t})$ 为重要性比率，$\hat{A}_t$ 为估计优势，$\varepsilon_{\mathrm{clip}}\in(0,1)$ 为截断半径。约定折点取区间内侧导数，由 $\nabla_\theta\rho_t=\rho_t\nabla_\theta\ln\pi_\theta$ 逐象限核对 $\min$ 胜出分支，仅在“正向推过头”或“负向压过头”两个象限锁零，反方向偏离仍保留全额纠偏梯度：

$$\nabla_\theta L_t^{\mathrm{CLIP}}(\theta) = \begin{cases}
\mathbf{0}, & \hat{A}_t > 0 \ \text{and}\ \rho_t(\theta) > 1 + \varepsilon_{\mathrm{clip}}, \\
\mathbf{0}, & \hat{A}_t < 0 \ \text{and}\ \rho_t(\theta) < 1 - \varepsilon_{\mathrm{clip}}, \\
\rho_t(\theta)\,\hat{A}_t\,\nabla_\theta \ln\pi_\theta(y_t\mid x, y_{<t}), & \text{otherwise}.
\end{cases} \tag{23-5}$$

> **符号速译**：当 $\hat{A}_t>0$ 且 $\rho_t<1-\varepsilon_{\mathrm{clip}}$ 时，$\rho_t\hat{A}_t<(1-\varepsilon_{\mathrm{clip}})\hat{A}_t$，梯度完整保留将好动作拉回；当 $\hat{A}_t<0$ 且 $\rho_t>1+\varepsilon_{\mathrm{clip}}$ 时，梯度同样保留强力压回；同策略首步 $\rho_t=1$ 退化为标准策略梯度。

<details data-pdf-mode="open-compact"><summary>前置推导：KL 正则吉布斯最优解与 DPO 配分消元（式 23-6 ～ 23-8）</summary>

求解带 KL 惩罚的变分目标：

$$\max_{\pi} \; \mathbb{E}_{y\sim\pi(\cdot\mid x)}[r(x,y)] - \beta_{\mathrm{DPO}}\, D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\right) \tag{23-6}$$

式中：$\beta_{\mathrm{DPO}}>0$ 为 KL 逆温，$\pi_{\mathrm{ref}}$ 为冻结参考策略。在 $\pi\ll\pi_{\mathrm{ref}}$ 且配分函数 $Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})<\infty$ 下，构造 $\pi^*(y\mid x)=\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})/Z(x)$ 并配凑得：

$$\begin{aligned}
\mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} - \frac{r(x,y)}{\beta_{\mathrm{DPO}}}\right]
&= \mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}}) / Z(x)} - \ln Z(x)\right] \\
&= D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi^*(\cdot\mid x)\right) - \ln Z(x).
\end{aligned} \tag{23-7}$$

式中：$Z(x)$ 仅依赖输入 $x$。由吉布斯不等式 $D_{\mathrm{KL}}(\pi\|\pi^*)\ge 0$ 知极小值唯一在 $\pi\equiv\pi^*$ 取得，两边取对数反解出隐式奖励：

$$r(x,y) = \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x) \tag{23-8}$$

式中：胜负轨迹 $y_w,y_l$ 共享同一输入 $x$，作差时 $\beta_{\mathrm{DPO}}\ln Z(x)$ 精确相消。

</details>

在 Bradley–Terry 偏好假设且最优吉布斯策略可实现时，DPO 消去配分函数，得到由难例权重 $\sigma_{\mathrm{sig}}(-m_\theta)$ 调制的自适应梯度：

$$\nabla_\theta \mathcal{L}_{\mathrm{DPO}}(\theta) = -\beta_{\mathrm{DPO}}\,\sigma_{\mathrm{sig}}(-m_\theta)\!\left[\nabla_\theta \ln\pi_\theta(y_w\mid x) - \nabla_\theta \ln\pi_\theta(y_l\mid x)\right] \tag{23-9}$$

> **符号速译**：$m_\theta=\beta_{\mathrm{DPO}}\bigl(\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\bigr)$ 为隐式偏好边距；$\sigma_{\mathrm{sig}}(-m_\theta)\in(0,1)$ 在判反时逼近 $1$、把握极大时趋近 $0$；$y_w,y_l$ 为胜负轨迹。

改用免参考的长度归一化隐式奖励 $r_{\mathrm{SimPO}}(x,y)=\frac{\beta_{\mathrm{SimPO}}}{|y|}\ln\pi_\theta(y\mid x)$ 并加目标间隔 $\gamma_{\mathrm{SimPO}}>0$，可消除 TTS 偏好训练中的时长偏置：

$$\begin{aligned}
\mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\ln\sigma_{\mathrm{sig}}\!\left(\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l\mid x) - \gamma_{\mathrm{SimPO}}\right), \\
\nabla_\theta \mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\beta_{\mathrm{SimPO}}\,\sigma_{\mathrm{sig}}(-m_{\mathrm{SimPO}})\!\left[\frac{1}{|y_w|}\nabla_\theta\ln\pi_\theta(y_w\mid x) - \frac{1}{|y_l|}\nabla_\theta\ln\pi_\theta(y_l\mid x)\right].
\end{aligned} \tag{23-10}$$

> **符号速译**：$\beta_{\mathrm{SimPO}}$ 为逆温系数，$\gamma_{\mathrm{SimPO}}>0$ 为目标间隔，$|y_w|,|y_l|$ 为胜负序列长度；`verify_gate3.py` 数值差分核验式 `(23-9)` 与 `(23-10)` 解析梯度在双精度下与中心有限差分完全吻合。

<a id="sec-23-1-5"></a>
<a id="sec-23-1-6"></a>
<a name="sec-23-1-2"></a>

### 23.1.2 $k_3$ KL、GSPO 序列方差压缩与 DiffRO 可微旁路

在线音频 RL 须同时压制三类方差源：KL 估计器负值抖动、稀疏 MoE 门控跳变触发的逐 token 比率毛刺，以及离散采样梯度阻断。设 $\pi_\theta$ 与 $\pi_{\mathrm{ref}}$ 同支撑且 $\mathbb{E}_{\pi_\theta}|\ln\rho_{\mathrm{ref}}|<\infty$（$\rho_{\mathrm{ref}}=\pi_{\mathrm{ref}}/\pi_\theta$），Schulman $k_3$ 估计量利用控制变量 $\mathbb{E}_{\pi_\theta}[\rho_{\mathrm{ref}}-1]=0$ 同时实现逐点非负与无偏：

$$\begin{aligned}
\text{(non-negativity)}\quad & u = \ln \rho_{\mathrm{ref}} \implies k_3(\rho_{\mathrm{ref}}) = e^u - u - 1 \ge 0 \quad (\forall u\in\mathbb{R}), \\
\text{(unbiasedness)}\quad & \mathbb{E}_{y\sim\pi_\theta}[k_3(\rho_{\mathrm{ref}})] = \sum_{y}\pi_\theta(y)\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)} - \mathbb{E}_{\pi_\theta}[\ln \rho_{\mathrm{ref}}] - 1 = D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
\end{aligned} \tag{23-11}$$

> **符号速译**：$\rho_{\mathrm{ref}}=\pi_{\mathrm{ref}}/\pi_\theta$ 为参考似然比；在 `verify_gate3.py` 四项例（真 KL `0.1236`）中，$k_3$ 把估计方差由朴素 $k_1$ 的 `0.2510` 降至 `0.0040`（降噪 **`62.5×`**）。须警惕两类边界反例：① 策略支撑缺失（如 $[1,0]$ 对均匀参考）令采样漏掉另一半质量而有偏；② 极端偏移（如 $[0.99,0.01]$ 对均匀参考）虽仍无偏，方差却反由 `0.209` 升至 `19.958`。

在独立同分布零均值高斯对数毛刺 $\Delta_{j,t}\sim\mathcal{N}(0,\sigma_{\mathrm{jit}}^2)$ 下，用长度 $L$ 的序列几何均值比率 $s_j=\exp\bigl(\frac{1}{L}\sum_{t=1}^L\Delta_{j,t}\bigr)$ 替代逐 token 比率 $\rho_{j,t}=e^{\Delta_{j,t}}$，利用对数正态矩母函数 $\operatorname{Var}(e^X)=e^{\sigma^2}(e^{\sigma^2}-1)$，可把对数与线性比率方差按 $1/L$ 压缩：

$$\begin{aligned}
\operatorname{Var}(\ln s_j) &= \operatorname{Var}\!\left(\frac{1}{L}\sum_{t=1}^{L}\Delta_{j,t}\right) = \frac{\sigma_{\mathrm{jit}}^2}{L}, \\
\operatorname{Var}(\rho_{j,t}) &= e^{\sigma_{\mathrm{jit}}^2}\!\left(e^{\sigma_{\mathrm{jit}}^2} - 1\right), \qquad
\operatorname{Var}(s_j) = e^{\sigma_{\mathrm{jit}}^2/L}\!\left(e^{\sigma_{\mathrm{jit}}^2/L} - 1\right) \approx \frac{\sigma_{\mathrm{jit}}^2}{L}.
\end{aligned} \tag{23-12}$$

> **符号速译**：$\Delta_{j,t}=\ln(\pi_\theta/\pi_{\mathrm{old}})$ 为单步对数似然比，$\sigma_{\mathrm{jit}}^2$ 为单 token 路由毛刺方差，$L$ 为序列长度（末项近似要求 $\sigma_{\mathrm{jit}}^2/L\ll 1$）；在 $L=64$、15% 尖峰仿真中，对数与线性方差分别压缩 **`69.1×`** 与 **`249.5×`**。组相对优势 $\hat{A}_j=(r_j-\mu_R)/(\sigma_R+\delta)$ 恒满足组内零和，全平局时纯优势梯度归零；全双工 **DuplexPO** 则在打断窗与内容窗分别乘时机与语义优势。

![图85 GRPO token 级与 GSPO 序列级重要性比率方差压缩及 Schulman k_3 对比 k_1 散度估计器非负性与降方差](../figures/fig85_appc_grpo_gspo_ratio_variance.png)

**读图 85**：左图 `(a)` 中约 `15%` 的 MoE 抖动 token 将 GRPO 比率方差推至 `0.444`（`249.5×` 尖峰），GSPO 几何均值 $s_j$ 将方差压至 `0.0018` 并锁在 `[0.8, 1.2]`；右图 `(b)` 中 $k_3$ 逐点非负且相对 $k_1$ 降噪 `62.5×`。

<details data-pdf-mode="open-compact"><summary>前置推导与反例：Gumbel-Max 精确分布与直通估计极限偏差（式 23-13）</summary>

由 $u_v\sim\mathcal{U}(0,1)$ 构造 $g_v=-\ln(-\ln u_v)$（CDF $F(x)=e^{-e^{-x}}$、密度 $f(x)=e^{-x-e^{-x}}$），利用通道独立性与换元 $w=Ce^{-g_c}$ 证得 Gumbel-Max 精确还原 Softmax 分布：

$$\begin{aligned}
P\!\left(c = \arg\max_{v}(z_v + g_v)\right)
&= \int_{-\infty}^{+\infty} f(g_c) \prod_{v\ne c} F(z_c + g_c - z_v)\,\mathrm{d}g_c \\
&= \int_{-\infty}^{+\infty} \exp\!\left(-g_c - e^{-g_c}\sum_{v=1}^{V} e^{z_v - z_c}\right)\mathrm{d}g_c
= \frac{e^{z_c}}{\sum_{v=1}^{V} e^{z_v}}.
\end{aligned} \tag{23-13}$$

式中：$z_v$ 为第 $v$ 项对数几率，$g_v$ 为独立标准 Gumbel 噪声。

**直通估计极限偏差反例（`1/4` vs `3/8`）**：二分类 logit 差为 $a$，两独立 Gumbel 差 $G=g_1-g_0$ 服从标准逻辑斯蒂分布（密度 $f_G(0)=1/4$）。记软输出 $s=\sigma_{\mathrm{sig}}((a+G)/T_g)$、硬输出 $h=\mathbf{1}_{s>1/2}$ 与损失 $\mathcal{L}(y)=y^3$，硬期望 $\mathbb{E}[h^3]=\sigma_{\mathrm{sig}}(a)$ 在 $a=0$ 处真导数为 `1/4`。令 $u=s$ 做变量代换，$\frac{\partial s}{\partial a}\mathrm{d}G=\mathrm{d}u$ 且 $T_g\to 0^+$ 时密度收敛至 $1/4$：软梯度积分 $\int_0^1 3u^2\cdot\frac{1}{4}\mathrm{d}u=\mathbf{1/4}$（无偏），而直通估计把硬输出代入 $\mathcal{L}'(h)=3h^2$ 得 $\int_{1/2}^1 3\cdot\frac{1}{4}\mathrm{d}u=\mathbf{3/8}$，存在不可消除的系统偏差。

</details>

DiffRO 借助温度 $T_g>0$ 的 Gumbel-Softmax 软松弛 $\tilde{y}_v$ 把冻结多任务奖励器的解析梯度直接反传至词表对数几率 $z_k$：

$$\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_v\bigl(\delta_{vk} - \tilde{y}_k\bigr), \qquad \frac{\partial \mathcal{L}}{\partial z_k} = \sum_{v=1}^{V}\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_k\!\left(\frac{\partial \mathcal{L}}{\partial \tilde{y}_k} - \sum_{v=1}^{V}\tilde{y}_v\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\right) \tag{23-14}$$

> **符号速译**：$z_k$ 为第 $k$ 词表项对数几率，$\tilde{y}_v$ 为温度 $T_g$ 软概率，$\delta_{vk}$ 为克罗内克符号，$\mathcal{L}$ 为奖励损失；温度 $T_g=0.2,1,2$ 时梯度方差依次由 `0.1017` 降至 `0.0080` 与 `0.0013`。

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

> **本节失效边界**：即使软目标梯度核验通过，冻结的 token 奖励仍可能偏离最终波形听感，生产上线须同时监控相对参考策略的 KL 与真实波形盲听结果。

<a id="e23-01"></a>

#### E23-01：定理证明与退化边界核验（§23.1 · 机器核验 `--exercise E23-01`）

**问题**：在 PPO 截断半径 $\varepsilon_{\mathrm{clip}} = 0.2$ 下，某音频 token 优势为 $\hat{A}_t = +1.5$，当前策略比率意外跌至 $\rho_t = 0.65$。此时梯度会被 PPO 截断锁零吗？

<details>
<summary>提示</summary>

不要把超出 $[1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}}]$ 区间一概等同于锁零梯度；PPO 的 $\min(\cdot,\cdot)$ 截断具有方向不对称性，请核对式 `(23-5)`。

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

本节为[第 17 章](17_continuous-and-diffusion-audio-lm.md)的吸收态掩码离散扩散音频模型（DIFFA-2、LLaDA-TTS、Omni-Diffusion）给出反幂等生成元指数、连续时间变分下界奇点相消以及 VRPO 对偶方差缩减的严格证明。

<a name="sec-23-2-1"></a>

### 23.2.1 吸收态黑洞转移矩阵与连续时间 ELBO 奇点相消

对长度为 $L$ 的离散音频 token 序列 $\mathbf{x}_0\in\{1,\dots,V\}^L$，记前向掩码时间 $\tau_{\mathrm{mask}}\in[0,1]$（$0$ 洁净 $\to 1$ 全掩码），每个位置以瞬时速率 $\sigma(\tau_{\mathrm{mask}})\ge 0$ 独立单向跳入吸收态 $\mathrm{[M]}$（编号 $V+1$）。取 $V=2$（状态 `[a, b, M]`）、累积积分 $\Lambda=\ln 2$（存活率 $\bar{\alpha}=0.5$）得极小手算例：

$$\mathbf{Q}_{\mathrm{abs}} = \begin{bmatrix} -1 & 0 & 1 \\ 0 & -1 & 1 \\ 0 & 0 & 0 \end{bmatrix}, \qquad
\mathbf{P}(\Lambda = \ln 2) = \begin{bmatrix} 0.5 & 0 & 0.5 \\ 0 & 0.5 & 0.5 \\ 0 & 0 & 1.0 \end{bmatrix} \tag{23-15}$$

> **符号速译**：$\mathbf{Q}_{\mathrm{abs}}=\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top-\mathbf{I}\in\mathbb{R}^{S\times S}$ 为吸收态基础速率生成元（行和为零），$\mathbf{P}(\Lambda)$ 为累积掩码积分 $\Lambda$ 处的闭式转移矩阵。

利用 $\mathbf{e}_{\mathrm{M}}^\top\mathbf{1}=1$ 直接展开平方，可见生成元严格**反幂等**（$-\mathbf{Q}_{\mathrm{abs}}$ 为幂等投影阵）：

$$\mathbf{Q}_{\mathrm{abs}}^2 = \bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)^2 = \mathbf{1}(\mathbf{e}_{\mathrm{M}}^\top \mathbf{1})\mathbf{e}_{\mathrm{M}}^\top - 2\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top + \mathbf{I} = -\bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr) = -\mathbf{Q}_{\mathrm{abs}} \tag{23-16}$$

式中：所有高次幂满足 $\mathbf{Q}_{\mathrm{abs}}^k=(-1)^{k-1}\mathbf{Q}_{\mathrm{abs}}$（$k\ge 1$），且不同时刻速率阵可交换，由此代入泰勒级数导出不含矩阵求逆的精确闭式转移矩阵：

$$\begin{aligned}
\mathbf{P}(\tau_{\mathrm{mask}})
&= \mathbf{I} + \sum_{k=1}^{\infty} \frac{\Lambda(\tau_{\mathrm{mask}})^k}{k!}\,\mathbf{Q}_{\mathrm{abs}}^k
= \mathbf{I} - \left(\sum_{k=1}^{\infty}\frac{(-\Lambda(\tau_{\mathrm{mask}}))^k}{k!}\right)\mathbf{Q}_{\mathrm{abs}} \\
&= \mathbf{I} - \bigl(e^{-\Lambda(\tau_{\mathrm{mask}})} - 1\bigr)\bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)
= \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\mathbf{I} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top,
\end{aligned} \tag{23-17}$$

> **符号速译**：$\Lambda(\tau_{\mathrm{mask}})=\int_0^{\tau_{\mathrm{mask}}}\sigma(u)\,\mathrm{d}u$ 为累积掩码强度，$\bar{\alpha}_{\tau_{\mathrm{mask}}}=e^{-\Lambda(\tau_{\mathrm{mask}})}\in[0,1]$ 为洁净存活概率，$\mathbf{e}_{\mathrm{M}}$ 为吸收态独热向量；在 $V=4,\Lambda=0.75$ 上与缩放平方矩阵指数数值完全一致。

<details data-pdf-mode="open-compact"><summary>前置推导：离散单步后验与连续时间 ELBO 极限（式 23-18 ～ 23-19）</summary>

将 $[0,1]$ 均分 $N$ 步（$\delta=1/N$），由琴生不等式拆出逐拍逆向 KL 和。洁净态的逆向转移确定无熵（KL 为零）；仅当 $x_k=\mathrm{[M]}$ 时，由单步存活比 $\bar{\alpha}_k/\bar{\alpha}_{k-1}$ 套用贝叶斯公式得精确单步后验：

$$q(x_{k-1} \mid x_k = \mathrm{[M]},\, x_0) = \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\mathbf{e}_{x_0} + \frac{1 - \bar{\alpha}_{k-1}}{1 - \bar{\alpha}_k}\,\mathbf{e}_{\mathrm{M}} \tag{23-18}$$

式中：$x_{k-1},x_k$ 为相邻离散时刻状态。逆向模型 $p_\theta(x_{k-1}\mid\mathbf{x}_k)$ 仅把独热 $\mathbf{e}_{x_0}$ 替换为预测分布 $\hat{\mathbf{p}}_\theta(\cdot\mid\mathbf{x}_k)$（掩码位质量相同、对数比为零），单位置 KL 化简为：

$$\begin{aligned}
D_{\mathrm{KL}}\!\left(q(x_{k-1}\mid x_k=\mathrm{[M]}, x_0) \,\|\, p_\theta(x_{k-1}\mid \mathbf{x}_k)\right)
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\ln\frac{\frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}}{\frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\hat{p}_\theta(x_0\mid \mathbf{x}_k)} \\
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\bigl(-\ln \hat{p}_\theta(x_0\mid \mathbf{x}_k)\bigr).
\end{aligned} \tag{23-19}$$

式中：$\hat{p}_\theta(x_0\mid\mathbf{x}_k)$ 为网络对原洁净 token 的预测概率；各位置条件独立拆为 $L$ 项求和，令 $\delta\to 0^+$ 收敛到式 `(23-20)`。

</details>

令步长 $\delta\to 0^+$，离散负变分下界收敛为连续时间加权掩码交叉熵积分：

$$-\ln p_\theta(\mathbf{x}_0) \le \mathcal{L}_{\mathrm{NELBO}}(\theta) = \int_0^1 \frac{-{\bar{\alpha}}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i=1}^{L} \mathbb{I}\!\left[x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}\right]\bigl(-\ln \hat{p}_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\bigr)\right]\mathrm{d}\tau_{\mathrm{mask}} \tag{23-20}$$

> **符号速译**：$\mathcal{L}_{\mathrm{NELBO}}(\theta)$ 为负对数似然上界，${\bar{\alpha}}'_{\tau_{\mathrm{mask}}}$ 为存活率导数，$\mathbb{I}[x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}]$ 为掩码指示变量。线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$ 下，外层权重 $1/\tau_{\mathrm{mask}}$ 与边缘掩码概率 $\tau_{\mathrm{mask}}$ 精确相消，单 token 交叉熵 $0.40+1.20\tau_{\mathrm{mask}}$ 解析积分等于 **`1.0000 nats`**（500 步离散和误差 `0.0012`）。

<a id="sec-23-2-3"></a>
<a id="sec-23-2-4"></a>
<a name="sec-23-2-2"></a>

### 23.2.2 VRPO 对偶方差缩减与并行解码总相关分解

离散扩散缺乏自回归精确似然，偏好优化（`LLaDA 1.5` / `DIFFA-2` **VRPO**）以蒙特卡洛 ELBO 估计胜负边距。假定胜负例无偏负损失 $g_w,g_l$ 各自二阶矩有限，独立抽取 $K$ 组随机时刻的方差为：

$$\operatorname{Var}\!\left(\widehat{\Delta}_{\mathrm{ind}}\right) = \frac{1}{K}\Bigl(\operatorname{Var}(g_w) + \operatorname{Var}(g_l)\Bigr) \tag{23-21}$$

式中：$K$ 为偶数评估预算。VRPO 施加两重对冲——先让胜负样本共享时刻 $\tau_{\mathrm{mask}}$ 构造差值 $h=g_w-g_l$ 抵消公共难度波动，再将 $K$ 次采样配对成对偶对 $(u_m,1-u_m)$，在严格无偏下导出方差闭式解：

$$\begin{aligned}
\operatorname{Var}\!\left(\widehat{\Delta}_{\mathrm{VRPO}}\right)
&= \frac{1}{K}\Bigl(\operatorname{Var}(h(u)) + \operatorname{Cov}\!\bigl(h(u),\, h(1 - u)\bigr)\Bigr), \\
\operatorname{Var}(h) &= \operatorname{Var}(g_w) + \operatorname{Var}(g_l) - 2\,\operatorname{Cov}(g_w, g_l).
\end{aligned} \tag{23-22}$$

> **符号速译**：$h(u)=g_w(u)-g_l(u)$ 为共享时刻单点边距差，$u\sim\mathcal{U}(0,1)$ 与 $1-u$ 为对偶时刻对。对任意单调函数 $h$，$(h(U)-h(V))(h(1-U)-h(1-V))\le 0$ 保证 $\operatorname{Cov}(h(u),h(1-u))\le 0$；在二次曲率仿真中，VRPO 保持无偏均值 **`0.4167`**，方差由 `0.0869` 锐减至 $7.0\times 10^{-6}$（降噪 **`12,475×`**）。若 $h$ 非单调（如 $(u-0.5)^2$），对偶平均方差反会倍增为独立采样的 `2×`。

| 采样策略（$K=2$，真值 `+0.40`） | 胜例时刻 $\tau_{\mathrm{mask}}^{(w)}$ | 负例时刻 $\tau_{\mathrm{mask}}^{(l)}$ | 估计边际 $\widehat{\Delta}$ | 相对真值误差 |
|---|---|---|---|---|
| 独立随机抽取 | $(0.20,\ 0.85)$ | $(0.70,\ 0.15)$ | $+0.2925$ | $-0.1075$ |
| 共享时刻（不配对偶） | $(0.20,\ 0.85)$ | $(0.20,\ 0.85)$ | $+0.4025$ | $+0.0025$ |
| **VRPO 共享加对偶对** | $(0.20,\ 0.80)$ | $(0.20,\ 0.80)$ | **`+0.4000`** | **`0.0000`（线性精确抵消）** |

![图 23-SVG1 吸收黑洞转移矩阵与 VRPO 对偶抵消几何](../figures/svg/svg_ch23_ctmc_vrpo.svg)

**读图 23-SVG1**：左栏示出单向落入黑洞 $\mathrm{[M]}$ 的反幂等生成元结构；右栏对照独立采样与 VRPO 对偶对 `(0.20, 0.80)` 偏差对称相消归零，并在非线性单调曲面上压降方差逾万倍。

固定上下文 $\mathbf{x}_{\tau_{\mathrm{mask}}}$ 与本步并行解蔽集合 $\mathcal{U}$，真实联合后验到真实边际乘积的 KL 等于条件总相关：

$$\begin{aligned}
D_{\mathrm{KL}}\!\left(p(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \,\Big\|\, \prod_{i\in\mathcal{U}} p(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right)
&= \sum_{i\in\mathcal{U}} H(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) - H(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \\
&= \mathcal{I}\!\left(\mathbf{x}_{0,\mathcal{U}} \mid \mathbf{x}_{\tau_{\mathrm{mask}}}\right) \ge 0.
\end{aligned} \tag{23-23}$$

> **符号速译**：$\mathcal{I}(\cdot)$ 为条件总相关，$H(\cdot)$ 为香农熵。若相邻两位声学 token 以 `90%` 概率同号（各 `0.45`）且边际均匀，并行独立采样会把错配概率从 `10%` 抬至 `50%`（缺口 `0.3681 nats`）；另网络预测边际 $q_i$ 与真边际 $p_i$ 之间的 $\sum_i D_{\mathrm{KL}}(p_i\|q_i)$ 即使在单步解蔽 $|\mathcal{U}|=1$ 时仍不可省。

> **本节失效边界**：式 `(23-20)` 依赖反向单步各位置条件独立分解；若并行步长过大一次性解锁强相关相邻声学 token，联合熵缺口会诱发局部音色抖动，须采用多步置信度调度或块扩散混合解码。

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

本节为[第 7 章](07_audio-understanding-reasoning.md)的 CLAP 对比表征、[第 8 章](08_music-sfx-av-generation.md)的音频生成评测及[第 15 章](15_evaluation-benchmarks-selection.md)的 `FAD` 矩阵平方根陷阱提供非渐近信息论下界与半正定最优传输证明。

<a id="sec-23-3-2"></a>
<a id="sec-23-3-3"></a>
<a name="sec-23-3-1"></a>

### 23.3.1 InfoNCE 对数天花板、PSD 安全 FAD 与有限样本正偏方向

跨模态对比学习以 `1` 个正例配 $K-1$ 个独立负例定义损失，在均匀先验下其贝叶斯后验对应密度比：

$$\mathcal{L}_{\mathrm{InfoNCE}}(f; K) = -\mathbb{E}\!\left[\ln\frac{e^{f(a, t_1)}}{e^{f(a, t_1)} + \sum_{j=2}^{K} e^{f(a, t_j)}}\right] \tag{23-24}$$

式中：$\mathcal{L}_{\mathrm{InfoNCE}}$ 为对比交叉熵损失，$f(a,t)$ 为音文匹配打分，$t_1$ 为正例、$t_{2:K}$ 为负例。

$$P(\text{pos}=1 \mid a, t_{1:K}) = \frac{p(t_1\mid a)\prod_{j=2}^K p(t_j)}{\sum_{m=1}^K p(t_m\mid a)\prod_{j\ne m} p(t_j)} = \frac{\dfrac{p(t_1\mid a)}{p(t_1)}}{\sum_{m=1}^K \dfrac{p(t_m\mid a)}{p(t_m)}} \tag{23-25}$$

式中：$f(a,t)$ 为音文打分函数，$K$ 为候选总数，最优打分满足 $e^{f^*(a,t)}\propto\frac{p(a,t)}{p(a)p(t)}$。在解耦分布 $Q=p(a)\prod_{m=1}^K p(t_m)$ 下由可交换性得 $\mathbb{E}_Q[e^g]=1$（其中 $g=\ln\frac{Ke^{f(a,t_1)}}{\sum_m e^{f(a,t_m)}}$），再由 Donsker–Varadhan 变分上界 $\mathbb{E}_P[h]-\ln\mathbb{E}_Q[e^h]\le D_{\mathrm{KL}}(P\|Q)$ 导出受 $\ln K$ 封顶的非渐近互信息下界：

$$\begin{aligned}
\ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f; K)
&= \mathbb{E}_{P}\!\left[g(a, t_1; t_{2:K})\right] - \ln\mathbb{E}_{Q}\!\left[e^{g(a, t_1; t_{2:K})}\right] \\
&\le D_{\mathrm{KL}}\!\left(P \,\|\, Q\right) = I(A; T_1 \mid T_{2:K}) = I(A; T).
\end{aligned} \tag{23-26}$$

> **符号速译**：$P=p(a,t_1)\prod_{j=2}^K p(t_j)$ 为联合批分布，$I(A;T)$ 为音文互信息；在二维高斯相关例（$\rho=0.85$，真互信息 `1.2819 nats`）上，下界随 $K=4/16/64$ 单调逼近 `0.7629`、`1.1210`、`1.2513`。独立情形仅最优下界为零（取 $f(a,t)=t,K=2$ 时下界可为 `-0.0601`）。CLAP 单位嵌入 $\mathbf{u}_a,\mathbf{v}_{t_j}$ 在温度 $T_{\mathrm{temp}}$ 下的梯度呈几何拉推力：

$$\frac{\partial \mathcal{L}_{\mathrm{InfoNCE}}}{\partial \mathbf{u}_a} = \frac{1}{T_{\mathrm{temp}}}\!\left(\sum_{j=1}^{K} p_{1j}\,\mathbf{v}_{t_j} - \mathbf{v}_{t_1}\right) \tag{23-27}$$

式中：$p_{1j}$ 为批内 Softmax 匹配概率，梯度拉近正例 $\mathbf{v}_{t_1}$ 并按概率加权推开其余负例。

<details data-pdf-mode="open-compact"><summary>前置推导：高斯 2-Wasserstein 最优传输与舒尔补（式 23-28 ～ 23-31）</summary>

定义 $d$ 维高斯分布 $P_r=\mathcal{N}(\boldsymbol{\mu}_r,\boldsymbol{\Sigma}_r)$ 与 $P_g=\mathcal{N}(\boldsymbol{\mu}_g,\boldsymbol{\Sigma}_g)$ 的 2-Wasserstein 平方距离并中心化展开：

$$W_2^2(P_r, P_g) = \inf_{\gamma \in \Pi(P_r, P_g)} \mathbb{E}_{(\mathbf{x},\mathbf{y})\sim\gamma}\!\left[\|\mathbf{x} - \mathbf{y}\|_2^2\right] \tag{23-28}$$

式中：$\Pi(P_r,P_g)$ 为边缘分别等于 $P_r,P_g$ 的联合耦合分布族。

$$W_2^2(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r) + \operatorname{Tr}(\boldsymbol{\Sigma}_g) - 2\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C}) \tag{23-29}$$

式中：$\mathbf{C}=\mathbb{E}[\tilde{\mathbf{x}}\tilde{\mathbf{y}}^\top]$ 为交叉协方差矩阵。联合协方差半正定等价于舒尔补约束：

$$\begin{bmatrix} \boldsymbol{\Sigma}_r & \mathbf{C} \\ \mathbf{C}^\top & \boldsymbol{\Sigma}_g \end{bmatrix} \succeq \mathbf{0} \iff \boldsymbol{\Sigma}_g - \mathbf{C}^\top \boldsymbol{\Sigma}_r^{-1} \mathbf{C} \succeq \mathbf{0} \tag{23-30}$$

式中：$\boldsymbol{\Sigma}_r,\boldsymbol{\Sigma}_g\succ\mathbf{0}$ 为正定协方差阵。令白化收缩阵 $\mathbf{V}=\boldsymbol{\Sigma}_r^{-1/2}\mathbf{C}\boldsymbol{\Sigma}_g^{-1/2}$（$\|\mathbf{V}\|_2\le 1$），对 $\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}$ 做 SVD 并应用冯·诺依曼迹不等式得：

$$\operatorname{Tr}(\mathbf{C}) = \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r^{1/2}\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\right) = \operatorname{Tr}\!\left(\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\right) \le \bigl\|\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\bigr\|_* = \operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right) \tag{23-31}$$

式中：$\|\cdot\|_*$ 为核范数；极分解线性映射精确取等，令 $\boldsymbol{\Sigma}+\varepsilon\mathbf{I}$ 取 $\varepsilon\to 0^+$ 延拓至秩亏情形导出式 `(23-32)`。

</details>

当样本数小于嵌入维度（$n<d$，秩亏）或两协方差矩阵不可交换时，直接求非对称积 $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ 的平方根会引入复共轭根或微小负特征值；必须改用显式对称化的半正定（PSD）安全形式配合 `eigvalsh` 与 $\lambda_k^+=\max(\lambda_k,0)$ 截断：

$$\mathrm{FAD}(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right) \tag{23-32}$$

> **符号速译**：$\mathbf{M}=\frac{1}{2}(\tilde{\mathbf{M}}+\tilde{\mathbf{M}}^\top)$（$\tilde{\mathbf{M}}=\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$）确保实对称特征谱。**完全平方对角口算例**：取同均值 $\boldsymbol{\mu}_r = \boldsymbol{\mu}_g = \mathbf{0}$ 与对角协方差 $\boldsymbol{\Sigma}_r = \operatorname{diag}(4, 1)$、$\boldsymbol{\Sigma}_g = \operatorname{diag}(1, 4)$，其乘积 $\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2} = \operatorname{diag}(4, 4)$ 的平方根为 $\operatorname{diag}(2, 2)$，口算得 $\mathrm{FAD} = 0 + (5 + 5) - 2(2 + 2) = \mathbf{2}$。另在 `verify_gate3.py` 脚本复现中，机器对角校验与解析式误差小于 $10^{-12}$，且在 $n = 5 < d = 12$ 秩亏压力测试下，对称截断稳定消除数值舍入负特征值并输出有限实值（见 `--exercise E23-03` 实跑日志）。

在独立有限样本（$n_r,n_g\ge 2$）下，样本均值平方距期望多出两项方差正偏：

$$\mathbb{E}\!\left[\|\hat{\boldsymbol{\mu}}_r - \hat{\boldsymbol{\mu}}_g\|_2^2\right] = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_r)}{n_r} + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_g)}{n_g} \tag{23-33}$$

式中：$n_r,n_g$ 为参考与生成样本量。又因半正定锥凸性保证保真度泛函 $\Phi(\mathbf{X},\mathbf{Y})=\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C})$ 联合凹（Uhlmann–Lieb 定理），由多元琴生不等式知交叉项在期望上严格偏小，合并即证 $\mathbb{E}[\widehat{\mathrm{FAD}}]\ge \mathrm{FAD}_\infty$：

$$\mathbb{E}\!\left[\Phi\!\left(\widehat{\boldsymbol{\Sigma}}_r,\, \widehat{\boldsymbol{\Sigma}}_g\right)\right] \le \Phi\!\left(\mathbb{E}[\widehat{\boldsymbol{\Sigma}}_r],\, \mathbb{E}[\widehat{\boldsymbol{\Sigma}}_g]\right) = \Phi(\boldsymbol{\Sigma}_r,\, \boldsymbol{\Sigma}_g) \tag{23-34}$$

> **符号速译**：$\widehat{\boldsymbol{\Sigma}}_r,\widehat{\boldsymbol{\Sigma}}_g$ 为无偏样本协方差；例如各取 2 个标准正态样本时，总期望精确为 $3-4/\pi>0$。做 $1/n$ 线性外推时须固定维度与样本比，并重复抽样核验截距稳定性。

![图 23-SVG2 InfoNCE lnK 天花板与 PSD 特征值截断几何](../figures/svg/svg_ch23_infonce_psd.svg)

**读图 23-SVG2**：左栏示出 $K=32$ 的 $\ln K\approx 3.47\ \mathrm{nats}$ 天花板；右栏示出秩亏矩阵经对称化 `eigvalsh` 与 $\lambda_k^+=\max(\lambda_k,0)$ 向半正定锥正交投影，再衔接式 `(23-34)` 的有限样本正偏方向。

> **本节失效边界**：InfoNCE 下界受 $\ln K$ 封顶，小批量难以分辨高互信息声学细节；FAD 依赖单一多元高斯假设，面对多峰分布或以 `16 kHz` VGGish 特征评测 `48 kHz` 宽带音乐时可能漏报严重听感缺陷。

<a id="sec-23-3-simr"></a>

<a name="sec-23-3-2"></a>

### 23.3.2 `SIM-r` 声码器共偏有理化推导（呼应 Ch 15 §15.3.3）

**物理直觉**：当有损编解码器或声码器给所有重建语音注入同方向的固定“电子味”染色分量 $\beta_{\mathrm{col}}\mathbf{c}$ 时，若把原始真人参考音也送入同一声码器重编码后再算余弦相似度（`SIM-r`），参考与生成向量会被同时掰向 $\mathbf{c}$ 轴，凭空获得正内积 $+\beta_{\mathrm{col}}^2$；而直接对照原声的 `SIM-o` 不含公共染色项，能真实惩罚音色失真。

**二维直角三角形口算例**：在正交基 $\{\mathbf{u}, \mathbf{c}\}$（$\mathbf{u}$ 为真实音色轴，$\mathbf{c}$ 为染色轴）上，原始参考为单位向量 $\mathbf{e}_{\mathrm{ref}} = \mathbf{u}$；有损声码器将音频映射为 $4\mathbf{u} + 3\mathbf{c}$（模长为 `5`），单位化得 $\mathbf{e}_{\mathrm{resyn}} = \mathbf{e}_{\mathrm{gen}} = \frac{4}{5}\mathbf{u} + \frac{3}{5}\mathbf{c}$。口算得 $\mathrm{SIM\text{-}o} = \frac{4}{5} = \mathbf{0.8}$ 如实扣除了染色失真，而 $\mathrm{SIM\text{-}r} = \frac{16+9}{25} = \mathbf{1.0}$ 给出虚假满分。

**三维正交有理化证明**：引入与 $\{\mathbf{u}, \mathbf{c}\}$ 正交的新句内容单位轴 $\mathbf{v}_1$。令原始参考 $\mathbf{e}_{\mathrm{ref}} = \mathbf{u}$，重编码参考 $\tilde{\mathbf{e}}_{\mathrm{resyn}} = \alpha\mathbf{u} + \beta_{\mathrm{col}}\mathbf{c}$（$\alpha > 0,\ \beta_{\mathrm{col}} \ge 0$），跨句生成语音 $\tilde{\mathbf{e}}_{\mathrm{gen}} = \gamma\mathbf{u} + \beta_{\mathrm{col}}\mathbf{c} + \eta\mathbf{v}_1$（$\gamma > 0,\ \eta \ge 0$）。单位化后由正交基内积展开两项相似度：

$$\mathrm{SIM\text{-}o} = \frac{\gamma}{\sqrt{\gamma^2 + \beta_{\mathrm{col}}^2 + \eta^2}}, \qquad \mathrm{SIM\text{-}r} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \beta_{\mathrm{col}}^2 + \eta^2}}$$

式中：$\alpha,\gamma$ 分别为重编码参考与生成语音的真实音色权重，$\beta_{\mathrm{col}}$ 为共用声码器注入的公共染色强度，$\eta$ 为新句文本内容偏移权重。记公共分母因子 $D_g = \sqrt{\gamma^2 + \beta_{\mathrm{col}}^2 + \eta^2} > 0$，将差值 $\mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o}$ 通分后对 $\alpha - \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}$ 乘共轭因式做分子有理化：

$$\begin{aligned}
\alpha - \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}
&= \frac{\alpha^2 - (\alpha^2 + \beta_{\mathrm{col}}^2)}{\alpha + \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}
= \frac{-\beta_{\mathrm{col}}^2}{\alpha + \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}, \\
D_g\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\bigl(\mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o}\bigr)
&= \beta_{\mathrm{col}}^2 + \gamma\!\left(\alpha - \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\right)
= \beta_{\mathrm{col}}^2\!\left(1 - \frac{\gamma}{\alpha + \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}\right).
\end{aligned}$$

式中：左侧系数 $D_g\sqrt{\alpha^2+\beta_{\mathrm{col}}^2} > 0$，右侧提取出严格非负的公共染色平方因子 $\beta_{\mathrm{col}}^2$。逐项核验三条推论与退化极限：

1. **无染色极限（$\beta_{\mathrm{col}} = 0$）**：右式精确归零，$\mathrm{SIM\text{-}r} \equiv \mathrm{SIM\text{-}o}$；
2. **普遍正偏红利（$\beta_{\mathrm{col}} > 0$ 且 $\gamma \le \alpha$）**：同句重编码保留的真实音色权重不低于跨句生成（$\gamma \le \alpha < \alpha + \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}$），故括号内因子严格为正，恒有 $\mathrm{SIM\text{-}r} > \mathrm{SIM\text{-}o}$；
3. **音色归零秩反转**：当真实音色完全丢失（$\alpha,\gamma \to 0^+$）时，$\mathrm{SIM\text{-}o} \to 0$ 忠实报警，而 $\mathrm{SIM\text{-}r} \to \beta_{\mathrm{col}}/\sqrt{\beta_{\mathrm{col}}^2 + \eta^2} > 0$ 仍维持虚高；由此重染色劣质模型只要染色红利超过真实音色差距，就会在 `SIM-r` 上反超高保真模型（见 [第 15 章 §15.3.3](15_evaluation-benchmarks-selection.md#sec-15-3-3) 图 15-SVG 与 `E15-06`）。

> **失效边界**：仅当两套待测系统严格共享同一冻结声码器做内部声学模块消融时，公共染色近似抵消，`SIM-r` 才可作为辅助参考；跨模型与跨编解码器音色评测须统一以 `SIM-o` 为唯一主指标。

<a id="sec-23-3-bt-elo"></a>

<a name="sec-23-3-3"></a>

### 23.3.3 Bradley–Terry 胜率模型、Elo 极大似然与双序去偏（呼应 Ch 15 §15.7.1）

**统计直觉**：在线增量更新的 Elo 分数随对战录入次序漂移；现代语音盲听竞技场改用顺序无关的 **Bradley–Terry（BT）** 极大似然估计，为 $M$ 个待测系统分配对数实力向量 $\boldsymbol{\beta} = (\beta_1, \dots, \beta_M)^\top$，使任意两系统的胜率仅由实力差决定。

**两系统口算锚点**：系统 $A$ 与 $B$ 盲测 40 场，$A$ 胜 30 场、$B$ 胜 10 场（经验胜率 $\frac{3}{4}$），设零和锚定 $\beta_A + \beta_B = 0$。令一阶导数为零得 $\sigma_{\mathrm{sig}}(\beta_A - \beta_B) = \frac{3}{4}$，解出 $\beta_A - \beta_B = \ln 3 \approx 1.10$；按 $400/\ln 10 \approx 173.7$ 换算为 400 分制 Elo，两者分差约 `191` 分（以 `1000` 为中轴对应 `1095` 对 `905`）。

**对数似然凹性、梯度零点与锚定唯一性**：记 $w_{ij}$ 为系统 $i$ 战胜 $j$ 的总场次，$n_{ij} = w_{ij} + w_{ji}$ 为两者总对决数，成对胜率 $p_{ij} = \sigma_{\mathrm{sig}}(\beta_i - \beta_j) = \bigl(1 + e^{-(\beta_i - \beta_j)}\bigr)^{-1}$。全量对战对数似然为：

$$\ell(\boldsymbol{\beta}) = \sum_{i \neq j} w_{ij}\ln p_{ij} = \sum_{i < j}\Bigl(w_{ij}(\beta_i - \beta_j) - n_{ij}\ln\bigl(1 + e^{\beta_i - \beta_j}\bigr)\Bigr)$$

式中：$\ell(\boldsymbol{\beta})$ 仅依赖汇总计数 $w_{ij}, n_{ij}$，天然与对战先后顺序无关。利用 $\frac{\mathrm{d}}{\mathrm{d}z}\ln(1 + e^z) = \sigma_{\mathrm{sig}}(z)$ 对第 $i$ 个实力求一阶偏导，并令梯度为零：

$$\frac{\partial \ell}{\partial \beta_i} = \sum_{j \neq i}\bigl(w_{ij} - n_{ij}\,p_{ij}\bigr) = 0 \iff \sum_{j \neq i} w_{ij} = \sum_{j \neq i} n_{ij}\,p_{ij}$$

式中：驻点处每个系统的观测总胜场精确等于模型预测的期望总胜场。再定义非负边权 $a_{ij} = n_{ij}\,p_{ij}(1 - p_{ij}) \ge 0$，计算二阶海森矩阵 $\mathbf{H}_{\mathrm{BT}} = \nabla^2 \ell(\boldsymbol{\beta})$：对角元为 $-\sum_{j \neq i} a_{ij}$，非对角元为 $+a_{ij}$，恰好等于带权对比图拉普拉斯矩阵 $\mathbf{L}_{\mathrm{BT}}$ 的负值。对任意非零向量 $\mathbf{v} \in \mathbb{R}^M$：

$$\mathbf{v}^\top \mathbf{H}_{\mathrm{BT}} \mathbf{v} = -\mathbf{v}^\top \mathbf{L}_{\mathrm{BT}} \mathbf{v} = -\sum_{i < j} a_{ij}(v_i - v_j)^2 \le 0$$

式中：二次型恒非正证明 $\ell(\boldsymbol{\beta})$ 在 $\mathbb{R}^M$ 上全局凹。因平移不变性 $p_{ij}(\boldsymbol{\beta} + c\mathbf{1}) = p_{ij}(\boldsymbol{\beta})$，零空间恰由全一向量 $\mathbf{1}$ 张成。当对战有向图强连通（排除“全胜零败”的无界子集）并施加秩一零和锚定 $\sum_{k=1}^M \beta_k = 0$ 后，负对数似然严格凸，存在唯一全局极大似然解 $\hat{\boldsymbol{\beta}}$，线性换算至 400 分制 Elo 记为 $R_i = R_0 + \frac{400}{\ln 10}\hat{\beta}_i$（与 $p_{ij} = (1 + 10^{(R_j - R_i)/400})^{-1}$ 精确等价，见 [第 15 章 §15.7.1](15_evaluation-benchmarks-selection.md#sec-15-7-1)）。

**位置互换双序去偏**：面对存在先手偏置 $\delta_{\mathrm{pos}} \in \mathbb{R}$ 的大模型裁判（如偏好先播出的 A 音频），将正序 $(i, j)$ 与反序 $(j, i)$ 胜率联合写为 $p_{i \succ j}^{\mathrm{fwd}} = \sigma_{\mathrm{sig}}(\beta_i - \beta_j + \delta_{\mathrm{pos}})$ 与 $p_{i \succ j}^{\mathrm{rev}} = \sigma_{\mathrm{sig}}(\beta_i - \beta_j - \delta_{\mathrm{pos}})$。强制每对样本双序各评一次（$n_{ij}^{\mathrm{fwd}} = n_{ij}^{\mathrm{rev}}$）时，正反序对数几率平均精确消去先手项：

$$\frac{1}{2}\left(\operatorname{logit} p_{i \succ j}^{\mathrm{fwd}} + \operatorname{logit} p_{i \succ j}^{\mathrm{rev}}\right) = \frac{1}{2}\Bigl[(\beta_i - \beta_j + \delta_{\mathrm{pos}}) + (\beta_i - \beta_j - \delta_{\mathrm{pos}})\Bigr] = \beta_i - \beta_j$$

式中：$\operatorname{logit}(p) = \ln\frac{p}{1 - p}$ 为对数几率；在含截距 $\delta_{\mathrm{pos}}$ 的联合 BT 极大似然中，对称双序设计将先手偏置独立吸收进参数 $\delta_{\mathrm{pos}}$，防止排名顺序受播放次序污染。

> **失效边界**：BT 模型假定偏好满足一维标量传递性；若系统间出现非传递循环（如 A 在安静场胜 B、B 在嘈杂场胜 C、C 在情感场胜 A）或某模型保持 `100%` 全胜导致完全分离，一维 MLE 会失真或发散至无穷大，须按场景分维度建榜并加入弱高斯先验正则。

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

## 23.4 一阶全景声（FOA）核心结论与 Ch 18 旋转等变索引

本节与[第 18 章 §18.3](18_spatial-array-enhancement-bridge.md#sec-18-3)共享同一三维右手坐标系（正前 $+x$、正左 $+y$、正上 $+z$；方位角 $\phi$ 左正、仰角 $\theta_{\mathrm{el}}$ 上正）。工程接口、阵列物理前端与穿戴延迟墙归口 [第 18 章 §18.3–§18.4](18_spatial-array-enhancement-bridge.md#sec-18-3)，本节集中提供可供 `verify_gate3.py` 核验的核心结论方程以及完整的一阶/高阶 **Wigner-D 球谐旋转群与 FuMa→AmbiX 线性换算证明**（§23.4.3）。

<a name="sec-23-4-1"></a>

### 23.4.1 AmbiX 编码、有功声强与扩散度核心结论

远场平面波单位来波矢量 $\vec{u}=[\cos\theta_{\mathrm{el}}\cos\phi,\ \cos\theta_{\mathrm{el}}\sin\phi,\ \sin\theta_{\mathrm{el}}]^\top$ 按 AmbiX（ACN/SN3D）编为四通道，并定义有功声强 $\vec{I}_a$、局部总能 $E$ 与扩散度 $\psi$：

$$\mathbf{b}_{\mathrm{FOA}}(k,\ell) = \begin{bmatrix} W_{\mathrm{FOA}}(k,\ell) \\ Y(k,\ell) \\ Z(k,\ell) \\ X(k,\ell) \end{bmatrix} = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} S(k,\ell) \tag{23-35}$$

式中：$[u_x,u_y,u_z]^\top$ 为远场单位来波方向矢量，$S(k,\ell)$ 为声源 STFT 复包络。

$$\vec{I}_a(k,\ell) = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*(k,\ell)\,\vec{V}(k,\ell)\right\} = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\begin{bmatrix} X \\ Y \\ Z \end{bmatrix}\right\}, \qquad E(k,\ell) = \frac{1}{2}\!\left(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2\right) \tag{23-36}$$

式中：$W_{\mathrm{FOA}}^*$ 为全向声压复共轭，$\vec{V}=[X,Y,Z]^\top$ 为归一化质点振速，$\vec{I}_a,E$ 为有功声强与总声能密度。

$$\psi = 1 - \frac{\|\mathbb{E}[\vec{I}_a]\|_2}{\mathbb{E}[E]} \in [0, 1] \tag{23-38}$$

> **符号速译**：$W_{\mathrm{FOA}}$ 为零阶全向声压，$\vec{V}=[X,Y,Z]^\top$ 为一阶三轴振速，$S(k,\ell)$ 为 STFT 复包络；由 AM-GM 不等式恒有 $\|\vec{I}_a\|_2\le E$（自由场单一平面波 $\psi=0$，六正交波各向同性扩散场 $\psi=1$；Ch 18 §18.3 与 `verify_gate3.py` 同步核验 DOA 精确还原与能量界）。

<a id="sec-23-4-3"></a>
<a id="sec-23-4-4"></a>
<a name="sec-23-4-2"></a>

### 23.4.2 $\mathrm{SO}(3)$ 旋转协变守恒与非保相编码衰减律

对任意三维实正交旋转 $\mathbf{R}\in\mathrm{SO}(3)$，经块对角算子 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})=\operatorname{diag}(1,\mathbf{P}_{\mathrm{ACN}}\mathbf{R}\mathbf{P}_{\mathrm{ACN}}^\top)$ 旋转编码后，有功声强严格协变且模长守恒（仅各阶保范不保证等变，如 $\operatorname{diag}(1,-1,-1)$ 会令方向反转，核验须逐分量比对）；若独立压缩四通道在轴 $c$ 引入相对相移 $\Delta\phi_c$，重建声强按余弦因子衰减：

$$\vec{I}_a' = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^* (\mathbf{R}\vec{V})\right\} = \mathbf{R}\,\vec{I}_a, \qquad \|\vec{I}_a'\|_2 = \sqrt{\vec{I}_a^\top \mathbf{R}^\top \mathbf{R}\vec{I}_a} = \|\vec{I}_a\|_2 \tag{23-41}$$

式中：$\mathbf{R}\in\mathrm{SO}(3)$ 为三维实正交旋转矩阵，$\vec{I}_a'$ 为旋转后声强矢量且欧氏范数严格守恒。

$$\hat{I}_{a,c} = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\, u_c\, S\, e^{\mathrm{j}\Delta\phi_c}\right\} = \lvert S\rvert^2\, u_c \cos(\Delta\phi_c), \qquad c \in \{x, y, z\} \tag{23-42}$$

> **符号速译**：$\vec{I}_a'$ 为旋转后声强，$\Delta\phi_c$ 为第 $c$ 轴偶极子相对 $W_{\mathrm{FOA}}$ 的相位漂移；漂移达 $\pm\pi/2$ 时该轴定位归零，超过 $\pi/2$ 镜像翻转，下混为单声道则令 $\|\vec{I}_a^{\mathrm{mono}}\|_2=0$、$\psi=1$。完整的一阶/高阶 Wigner-D 旋转矩阵证明与 FuMa→AmbiX 线性换算紧接见下方 §23.4.3。

<a id="sec-23-4-wigner"></a>

<a name="sec-23-4-3"></a>

### 23.4.3 Wigner-D 旋转矩阵、FOA/HOA 球谐旋转群闭式性质与 FuMa→AmbiX 变换

**物理直觉**：当佩戴智能眼镜的听者旋转头部 $\mathbf{R} \in \mathrm{SO}(3)$ 时，远场声源在机载坐标系下的单位来波方向由 $\vec{u}$ 变为 $\vec{u}' = \mathbf{R}\vec{u}$。实球谐基函数按阶数 $n = 0, 1, 2, \dots$ 分裂为相互正交的 $(2n+1)$ 维不变子空间，任意三维旋转只在同阶内部做正交混合，不会发生跨阶串扰。

**绕 $+z$ 轴逆时针旋转 $90^\circ$ 口算例**：声源原在正前方 $\vec{u} = [1, 0, 0]^\top$，AmbiX 编码 $\mathbf{b}_{\mathrm{AmbiX}} = [W_{\mathrm{FOA}}, Y, Z, X]^\top = [1, 0, 0, 1]^\top$。施加绕 $+z$ 轴逆时针 $90^\circ$ 旋转后，来波方向变为正左侧 $\vec{u}' = [0, 1, 0]^\top$，对应新信号 $\mathbf{b}'_{\mathrm{AmbiX}} = [1, 1, 0, 0]^\top$：零阶压力 $W_{\mathrm{FOA}} = 1$ 纹丝不动，一阶偶极分量由 $X = 1$ 精确旋至 $Y = 1$，总声能密度 $E = \frac{1}{2}(1^2 + 1^2) = 1$ 严格守恒。

**一阶实球谐 Wigner-D 闭式正交阵与能量守恒证明**：记笛卡尔振速向量 $\vec{V} = [X, Y, Z]^\top$，AmbiX 按 ACN 序号 `(0, 1, 2, 3)` 排布为 $\mathbf{b}_{\mathrm{AmbiX}} = [W_{\mathrm{FOA}}, Y, Z, X]^\top$。引入 $3 \times 3$ 正交置换矩阵 $\mathbf{P}_{\mathrm{ACN}}$，其满足 $\mathbf{P}_{\mathrm{ACN}}[X, Y, Z]^\top = [Y, Z, X]^\top$ 且 $\mathbf{P}_{\mathrm{ACN}}^\top \mathbf{P}_{\mathrm{ACN}} = \mathbf{I}_3$，由此构造一阶 Wigner-D 块 $\mathbf{D}^{(1)}(\mathbf{R})$ 与全四通道算子 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$：

$$\mathbf{P}_{\mathrm{ACN}} = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad \mathbf{D}^{(1)}(\mathbf{R}) = \mathbf{P}_{\mathrm{ACN}}\,\mathbf{R}\,\mathbf{P}_{\mathrm{ACN}}^\top, \qquad \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) = \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{D}^{(1)}(\mathbf{R}) \end{bmatrix}$$

式中：$\mathbf{R} \in \mathrm{SO}(3)$ 为三维实正交旋转矩阵（$\mathbf{R}^\top\mathbf{R} = \mathbf{I}_3,\ \det\mathbf{R} = +1$），$\mathbf{D}^{(1)}(\mathbf{R})$ 为实球谐 1 阶 Wigner-D 旋转阵。将该算子左乘 $\mathbf{b}_{\mathrm{AmbiX}}$ 并展开正交性，可得三条闭式性质：

$$\begin{aligned}
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\,\mathbf{b}_{\mathrm{AmbiX}}
&= \begin{bmatrix} W_{\mathrm{FOA}} \\ \mathbf{P}_{\mathrm{ACN}}\mathbf{R}\mathbf{P}_{\mathrm{ACN}}^\top (\mathbf{P}_{\mathrm{ACN}}\vec{V}) \end{bmatrix}
= \begin{bmatrix} W_{\mathrm{FOA}} \\ \mathbf{P}_{\mathrm{ACN}}(\mathbf{R}\vec{V}) \end{bmatrix}
= \begin{bmatrix} W_{\mathrm{FOA}} \\ Y' \\ Z' \\ X' \end{bmatrix}, \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})^\top \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})
&= \operatorname{diag}\!\left(1,\; \mathbf{P}_{\mathrm{ACN}}\mathbf{R}^\top\mathbf{R}\mathbf{P}_{\mathrm{ACN}}^\top\right) = \mathbf{I}_4, \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2\mathbf{R}_1)
&= \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2)\,\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_1), \qquad
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}^{-1}) = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})^\top.
\end{aligned}$$

式中：第一行证实一阶 Wigner-D 旋转矩阵即经 ACN 通道序共轭后的三维正交旋转阵；第二行证实四通道欧氏范数与总声能 $E = \frac{1}{2}(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2)$ 严格守恒；第三行证实群同态律且逆旋转直接取转置，无需数值求逆。

**高阶 HOA（$n \ge 2$）块对角推广**：对 $N$ 阶全景声全部 $(N+1)^2$ 个 ACN/SN3D 通道，各阶实球谐基张成独立不可约正交表示 $\mathbf{D}^{(n)}(\mathbf{R}) \in \mathrm{SO}(2n+1)$，总旋转算子呈严格块对角形式：

$$\mathbf{D}_{\mathrm{HOA}}(\mathbf{R}) = \operatorname{blkdiag}\!\left(1,\; \mathbf{D}^{(1)}(\mathbf{R}),\; \mathbf{D}^{(2)}(\mathbf{R}),\; \dots,\; \mathbf{D}^{(N)}(\mathbf{R})\right)$$

式中：高阶块 $\mathbf{D}^{(n)}(\mathbf{R})$ 可由 Ivanic–Ruedenberg 递推从一阶块 $\mathbf{D}^{(1)}(\mathbf{R})$ 纯实数逐阶生成；由于各块各自正交，每一阶的声能和 $\sum_{m=-n}^{n}\lvert B_{n,m}\rvert^2$ 在三维旋转下各自独立守恒。

**FuMa 到 AmbiX（ACN/SN3D）精确线性变换**：传统 B-Format 遵循 FuMa 约定 $\mathbf{b}_{\mathrm{FuMa}} = [W_{\mathrm{FOA}}/\sqrt{2},\ X,\ Y,\ Z]^\top$（零阶全向通道带 $-3\ \mathrm{dB}$ 系数且通道按 `W-X-Y-Z` 排列），转为现代 AmbiX（ACN/SN3D）只需左乘 $4 \times 4$ 稀疏线性变换矩阵 $\mathbf{T}_{\mathrm{FuMa}\to\mathrm{AmbiX}}$：

$$\mathbf{b}_{\mathrm{AmbiX}} = \begin{bmatrix} W_{\mathrm{FOA}} \\ Y \\ Z \\ X \end{bmatrix} = \begin{bmatrix} \sqrt{2} & 0 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 1 & 0 & 0 \end{bmatrix} \begin{bmatrix} W_{\mathrm{FOA}}/\sqrt{2} \\ X \\ Y \\ Z \end{bmatrix} = \mathbf{T}_{\mathrm{FuMa}\to\mathrm{AmbiX}}\,\mathbf{b}_{\mathrm{FuMa}}$$

式中：首行 $\sqrt{2}$ 补齐 FuMa 对零阶全向压力的 $-3\ \mathrm{dB}$ 衰减，后三行完成 `[X, Y, Z]` 到 `[Y, Z, X]` 的循环重排。若遗漏该变换直接把 FuMa 送入 AmbiX 管线，水平方位角会整体偏转 $90^\circ$、仰角错位，且有功声强模长缩水至 $1/\sqrt{2}$ 使扩散度 $\psi$ 虚高（呼应 [第 18 章 §18.4.1](18_spatial-array-enhancement-bridge.md#sec-18-4-1) 与 `E18-11`）。

![图 23-SVG3 FOA 球谐极性与 SO(3) 旋转等变交换图](../figures/svg/svg_ch23_foa_so3.svg)

**读图 23-SVG3**：左栏展示零阶单极 $W_{\mathrm{FOA}}$ 与三偶极 $(Y,Z,X)$ 单帧破前后混淆；右栏展示 $\mathrm{SO}(3)$ 旋转等变交换图与相对相移余弦衰减约束。

> **本节失效边界**：在近场声源或强早期反射混响条件下，声压与振速存在正交相位差，无功声强非零导致单帧有功声强 DOA 偏折，须结合扩散度门控或多帧 HOA 建模。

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

本节为[第 9 章](09_full-duplex-dialogue.md)全双工轮次动力学、[第 10 章](10_voice-agent-engineering.md)语音智能体与[第 14 章](14_streaming-serving-edge.md)流式并发提供排队重载发散律、Kolmogorov 守恒方程与停顿竞争风险推导。

<a id="sec-23-5-2"></a>
<a id="sec-23-5-3"></a>
<a name="sec-23-5-1"></a>

### 23.5.1 Kingman 重载定律、四态 CTMC 演化与停顿竞争风险

<details data-pdf-mode="open-compact"><summary>前置推导：Lindley 递推、空闲互斥恒等式与 Kingman 校准（式 23-45 ～ 23-46）</summary>

对单台实时推理服务台，记到达间隔 $A_n$、服务耗时 $S_n$ 与净增量 $U_n=S_n-A_{n+1}$（利用率 $\rho_{\mathrm{util}}=\lambda\mathbb{E}[S]<1$），排队等待满足 Lindley 递推：

$$W_{n+1} = \max\!\bigl(0,\; W_n + S_n - A_{n+1}\bigr) \tag{23-45}$$

式中：$W_n$ 为第 $n$ 个请求排队等待时间。引入空闲时长 $I_n=\max(0,-(W_n+U_n))$，利用互斥积 $W_{n+1}I_n\equiv 0$ 并在稳态下两边平方取期望：

$$\begin{aligned}
\mathbb{E}[W^2] + \mathbb{E}[I^2]
&= \mathbb{E}[W^2] + 2\,\mathbb{E}[W]\,\mathbb{E}[U] + \mathbb{E}[U^2] \\
\Longrightarrow\quad \mathbb{E}[W] &= \frac{\mathbb{E}[U^2] - \mathbb{E}[I^2]}{-2\,\mathbb{E}[U]} = \frac{\sigma_U^2 + (\mathbb{E}[U])^2 - \mathbb{E}[I^2]}{2\,(1/\lambda - \mathbb{E}[S])}.
\end{aligned} \tag{23-46}$$

式中：在重载极限 $\rho_{\mathrm{util}}\to 1^-$ 与泊松到达（$c_a^2=1$，由无记忆性得 $\mathbb{E}[I^2]=2(1-\rho_{\mathrm{util}})/\lambda^2$）双锚点校准后，导出式 `(23-47)` 并精确还原 M/G/1 Pollaczek–Khinchine 公式。

</details>

综合上述重载与泊松校准，导出 **Kingman 排队近似**与 **Little 定律**：

$$W_q^{\mathrm{Kingman}} \approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S], \qquad L_q = \lambda\, W_q \tag{23-47}$$

> **符号速译**：$W_q$ 为平均排队等待，$\rho_{\mathrm{util}}<1$ 为利用率，$c_a^2,c_s^2$ 为到达间隔与服务耗时平方变异系数，$\mathbb{E}[S]$ 为平均服务时间，$L_q$ 为平均排队长。取 $\mathbb{E}[S]=20\ \mathrm{ms}$：① $\rho_{\mathrm{util}}=0.8$ 时 M/M/1（$c_a^2=c_s^2=1$）为 **`80.0 ms`**，定长 M/D/1（$c_s^2=0$）减半至 **`40.0 ms`**；② $\rho_{\mathrm{util}}$ 由 `0.50` 升至 `0.95`，M/M/1 等待由 `20 ms` 飙至 `380 ms`（**`19.0×`**）。

在全双工四态空间 $\mathcal{S}=\{\mathrm{SILENCE},\,\mathrm{USER},\,\mathrm{SYSTEM},\,\mathrm{OVERLAP}\}$ 上，转移概率矩阵 $\mathbf{P}(t)$ 由速率生成元 $\mathbf{Q}_{\mathrm{ctmc}}$（非对角元非负、行和为零）通过 **Kolmogorov 前向方程**唯一决定：

$$\frac{\mathrm{d}\mathbf{P}(t)}{\mathrm{d}t} = \mathbf{P}(t)\mathbf{Q}_{\mathrm{ctmc}}, \qquad \mathbf{P}(0) = \mathbf{I} \quad\Longrightarrow\quad \mathbf{P}(t) = \exp(t\mathbf{Q}_{\mathrm{ctmc}}) = \sum_{k=0}^{\infty}\frac{t^k}{k!}\mathbf{Q}_{\mathrm{ctmc}}^k \tag{23-48}$$

式中：$\mathbf{P}(t)$ 为时长 $t$ 的状态转移概率矩阵，$\mathbf{Q}_{\mathrm{ctmc}}$ 为行和为零的瞬时速率生成元。

$$\mathbf{Q}_{\mathrm{ctmc}} = \begin{bmatrix}
-3.0 & 1.8 & 1.2 & 0.0 \\
1.5 & -2.5 & 0.4 & 0.6 \\
1.2 & 0.3 & -2.3 & 0.8 \\
0.2 & 3.5 & 1.3 & -5.0
\end{bmatrix} \tag{23-49}$$

> **符号速译**：$P_{ij}(t)$ 为时长 $t$ 的状态转移概率；由均匀化分解得 $\mathbf{P}(t)\ge\mathbf{0}$ 且 $\mathbf{P}(t)\mathbf{1}=\mathbf{1}$，服从半群律 $\mathbf{P}(t_1)\mathbf{P}(t_2)=\mathbf{P}(t_1+t_2)$。上列四态生成元（单位 $\mathrm{s}^{-1}$，双讲退让率 `3.5` 远高于抢话率 `1.3`）遍历收敛至唯一平稳分布 **`[0.2912, 0.3606, 0.2629, 0.0853]`**（双讲占比 `8.53%`），`verify_gate3.py` 数值核验概率守恒、半群结合与遍历收敛均在双精度下精确成立。

用户于 $t=0$ 停顿后，记双方发言风险率为 $\lambda_{\mathrm{usr}}(t)$ 与 $\lambda_{\mathrm{sys}}(t)$，沉默存活函数 $S(t)$ 与系统先接管概率满足：

$$S(t) = \exp\!\left(-\int_0^t \bigl(\lambda_{\mathrm{usr}}(u) + \lambda_{\mathrm{sys}}(u)\bigr)\,\mathrm{d}u\right), \qquad P(\text{sys wins}) = \int_0^{\infty} \lambda_{\mathrm{sys}}(t)\,S(t)\,\mathrm{d}t \tag{23-50}$$

> **符号速译**：常速率例 $\lambda_{\mathrm{usr}}=1.2\ \mathrm{s}^{-1},\ \lambda_{\mathrm{sys}}=2.8\ \mathrm{s}^{-1}$ 给出 $S(t)=e^{-4t}$ 与 $P(\text{sys wins})=2.8/4=\mathbf{0.7}$；在 `250 ms` 观察窗内沉默存活 $S(0.25)=e^{-1}\approx\mathbf{0.3679}$，系统先接管概率为 $0.7(1-e^{-1})\approx\mathbf{0.4425}$。

![图86 G/G/1 Kingman 重载尾延迟发散曲线与四态轮次 CTMC 概率演化](../figures/fig86_appc_ctmc_gg1_tail_latency.png)

**读图 86**：左图 `(a)` 示出利用率 $\rho_{\mathrm{util}}>0.80$ 的雪崩发散区（`0.50→0.95` 暴涨 `19.0×`）及定长 M/D/1 减半收益；右图 `(b)` 叠加了四态循环 CTMC 演化（实线）与首次离开前沉默存活曲线（虚线）。

<details data-pdf-mode="open-compact"><summary>扩展推导：非齐次 Weibull 停顿风险与 Fenton–Wilkinson 尾延迟卷积（式 23-51 ～ 23-52）</summary>

为刻画“前 `150 ms` 句中换气极少接管、逾 `300 ms` 语义闭合果断接管”，采用形状 $k>1$、尺度 $\eta>0$ 的 Weibull 风险率：

$$\lambda_{\mathrm{sys}}(t) = \frac{k}{\eta}\left(\frac{t}{\eta}\right)^{k-1}, \qquad S_{\mathrm{sys}}(t) = \exp\!\left(-\int_0^t \lambda_{\mathrm{sys}}(u)\,\mathrm{d}u\right) = \exp\!\left(-\left(\frac{t}{\eta}\right)^{k}\right) \tag{23-51}$$

式中：$k=1$ 退化为常速率指数，$k=2$ 为线性攀升 Rayleigh 风险率。对独立串联的 $M$ 阶段对数正态延迟 $L_m\sim\mathrm{LogNormal}(\mu_m,\sigma_m^2)$，Fenton–Wilkinson 矩匹配以等均值、等方差单对数正态曲线速算端到端 $p95$（$z_{0.95}\approx 1.6449$）：

$$\begin{aligned}
M_1 &= \sum_{m=1}^{M} e^{\mu_m + \sigma_m^2 / 2}, \qquad
V_{\mathrm{tot}} = \sum_{m=1}^{M} \bigl(e^{\sigma_m^2} - 1\bigr) e^{2\mu_m + \sigma_m^2}, \\
\sigma_{\mathrm{eff}}^2 &= \ln\!\left(1 + \frac{V_{\mathrm{tot}}}{M_1^2}\right), \qquad
L_{\mathrm{V2V}}^{(p95)} \approx \frac{M_1}{\sqrt{1 + V_{\mathrm{tot}}/M_1^2}}\,\exp\!\left(1.6449\,\sigma_{\mathrm{eff}}\right).
\end{aligned} \tag{23-52}$$

式中：$M_1,V_{\mathrm{tot}}$ 为总均值与总方差，$\sigma_{\mathrm{eff}}$ 为等效对数标准差。两阶段中位数 `100 / 200 ms`（$\sigma=0.4$）手算得 $p95\approx\mathbf{511.2\ \mathrm{ms}}$（与 20 万次仿真 `512.1 ms` 仅差 `0.9 ms`，而错把两段 $p95$ 相加会虚高至 `579.3 ms`）。

</details>

> **本节失效边界**：Kingman 近似在极低负载或强突发相关流量下可能低估抖动；齐次 CTMC 隐含无记忆指数停留，工程部署须由神经网络输出时变风险率代入非齐次式 `(23-50)`。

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

本节为[第 14 章](14_streaming-serving-edge.md)的三子系统异构量化铁律给出二阶海森微扰证明、重尾峰度 4-bit SQNR 坍塌分析、闭式 KKT 分配定理、预算可行离散解对照与 SmoothQuant 通道均衡边界。

<a id="sec-23-6-3"></a>
<a name="sec-23-6-1"></a>

### 23.6.1 海森迹期望定理、闭式 KKT 律与四档预算可行离散解

在收敛极小点（$\nabla_{\mathbf{w}_l}\mathcal{L}(\mathbf{w}^*)\approx\mathbf{0}$，$\mathbf{H}_l\succeq\mathbf{0}$）附近做二阶块对角泰勒展开：

$$\Delta\mathcal{L} = \mathcal{L}(\mathbf{w}^* + \Delta\mathbf{w}) - \mathcal{L}(\mathbf{w}^*) \approx \sum_{l=1}^{L} \frac{1}{2}\,\Delta\mathbf{w}_l^\top \mathbf{H}_l\, \Delta\mathbf{w}_l \tag{23-53}$$

式中：$\Delta\mathbf{w}_l=\widehat{\mathbf{w}}_l-\mathbf{w}_l^*$ 为第 $l$ 层量化扰动，$\mathbf{H}_l$ 为该层海森矩阵（鞍点处用 Gauss–Newton/Fisher 替代）。在 Bennett 高分辨率误差独立假设（典型 $B_l\ge 4$）下，舍入误差均匀落于 $[-\Delta_l/2,+\Delta_l/2]$（方差 $\Delta_l^2/12$），由迹循环交换律得二阶期望损失增量：

$$\begin{aligned}
\mathbb{E}[\Delta\mathcal{L}_l]
&= \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l\,\mathbb{E}\!\left[\Delta\mathbf{w}_l \Delta\mathbf{w}_l^\top\right]\right)
= \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l \cdot \frac{\Delta_l^2}{12}\,\mathbf{I}_{N_l}\right) \\
&= \frac{\Delta_l^2}{24}\,\operatorname{Tr}(\mathbf{H}_l).
\end{aligned} \tag{23-54}$$

> **符号速译**：$\Delta_l$ 为量化步长，$N_l$ 为该层参数量；在 12 维全耦合正定海森仿真（$\Delta=0.05$、20,000 次采样）中，理论值与样本均值均收敛至 `0.018`（相对误差仅 `0.16%`）。

<details data-pdf-mode="open-compact"><summary>前置推导：Hutchinson 随机迹估计、重尾步长与严格凸 KKT（式 23-55 ～ 23-58）</summary>

大模型用 Rademacher 探针 $\mathbf{v}\in\{-1,+1\}^{N_l}$（$\mathbb{E}[\mathbf{v}\mathbf{v}^\top]=\mathbf{I}_{N_l}$）配合海森向量积无偏估计迹（因 $v_j^2\equiv 1$，对对角海森方差精确为零，避免高斯探针额外的对角方差）：

$$\mathbb{E}_{\mathbf{v}}\!\left[\mathbf{v}^\top \mathbf{H}_l \mathbf{v}\right] = \operatorname{Tr}\!\left(\mathbf{H}_l\,\mathbb{E}[\mathbf{v}\mathbf{v}^\top]\right) = \operatorname{Tr}(\mathbf{H}_l) \tag{23-55}$$

式中：$\mathbf{v}\in\{-1,+1\}^{N_l}$ 为 Rademacher 随机探针，$\mathbf{H}_l$ 为第 $l$ 层海森阵。均匀量化步长由区间全宽 $R_l=2x_{\max,l}$ 决定；少数离群通道拉大 $x_{\max,l}$ 会成倍放宽整组步长：

$$\Delta_l(B_l) = \frac{R_l}{2^{B_l} - 1} \approx R_l\, 2^{-B_l} \quad\Longrightarrow\quad \Delta_l^2 \approx R_l^2 \cdot 4^{-B_l} \tag{23-56}$$

式中：$B_l$ 为第 $l$ 层量化位宽，$R_l$ 为动态区间全宽。定义总灵敏度 $c_l=\frac{1}{24}\operatorname{Tr}(\mathbf{H}_l)R_l^2$ 与单位灵敏度 $\rho_l=c_l/N_l$，在平均位宽预算 $\bar{B}$ 下求解严格凸优化并构造拉格朗日驻点：

$$\min_{\{B_l\}} \sum_{l=1}^{L} c_l\, 4^{-B_l} \qquad \text{s.t.}\quad \sum_{l=1}^{L} N_l B_l \le N_{\mathrm{tot}}\,\bar{B} \tag{23-57}$$

式中：$N_l,N_{\mathrm{tot}}$ 为第 $l$ 子系统与全模型参数量，$\bar{B}$ 为平均比特预算。

$$\begin{aligned}
\frac{\partial \mathscr{L}}{\partial B_l} &= -c_l (\ln 4)\, 4^{-B_l} + \nu N_l = 0 \\
\Longrightarrow\quad 2^{-2 B_l^*} = 4^{-B_l^*} &= \frac{\nu}{(\ln 4)\,\rho_l} \\
\Longrightarrow\quad B_l^* &= \frac{1}{2}\log_2 \rho_l - \frac{1}{2}\log_2\!\left(\frac{\nu}{\ln 4}\right).
\end{aligned} \tag{23-58}$$

式中：$\nu>0$ 使预算取紧等号，结合对角二阶导恒正与 Slater 条件导出唯一全局极小解式 `(23-59)`。

</details>

由式 `(23-57)`–`(23-58)` 导出唯一全局连续最优位宽分配：

$$B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_{m=1}^{L} \rho_m^{N_m / N_{\mathrm{tot}}}}\right) \tag{23-59}$$

> **符号速译**：$B_l^*$ 为连续最优位宽，$\bar{B}$ 为平均预算，分母为按参数占比加权的灵敏度几何均值。两模块相减得**黄金工程口诀** $B_a^*-B_b^*=\frac{1}{2}\log_2(\rho_a/\rho_b)$——**灵敏度每高 `16×` 自动多拨 `+2.0 bit`**，高 `4096×` 自动多拨 `+6.0 bit`。

按百万参数计，LLM 骨干、音频编码器与声码器末层规模为 `[7000, 300, 40]`、灵敏度为 `[1, 16, 4096]`，平均 `6.0 bit` 总预算为 **`44,040`** Mbit。连续 KKT 解 `[5.8856, 7.8856, 11.8856]` 可将代理损失压低 **`20.42×`**，而逐项向上舍入 `[6, 8, 12]` 超预算 `840` Mbit 不可行。在严格守住总预算 $\le 44{,}040$ Mbit 与编码器 $\ge 8\ \mathrm{bit}$ 重尾护栏下（纯整数极小值 `[6, 5, 12]` 压低编码器至 5-bit 违背重尾护栏而排除），穷举核验得四档可行离散解：

| 方案分类 | 位宽（骨干、编码器、声码器末层） | 百万 bit | 代理损失 | 较均匀降损 | 预算判定与工程定位 |
|---|---|---:|---:|---:|---|
| 均匀基线 | `[6, 6, 6]` | `44,040` | `42.8809` | `1.00×` | 严格可行（参照基准） |
| 连续 KKT 最优 | `[5.8856, 7.8856, 11.8856]` | `44,040` | `2.1001` | `20.42×` | 连续松弛理论下界 |
| **层内混合（可行解 1）** | **`[5.875, 8, 12]`** | **`44,005`** | **`2.4329`** | **`17.63×`** | 严格可行（骨干 `7/8` 层 6b + `1/8` 层 5b，按凸组合线性加权） |
| **推荐整档（可行解 2）** | **`[5, 8, 16]`** | **`38,040`** | **`6.9092`** | **`6.21×`** | 严格可行（原生 `5b + INT8 + FP16`，无需定制核） |
| **紧凑整档（可行解 3）** | `[5, 8, 12]` | `37,880` | `6.9189` | `6.20×` | 严格可行（需 12-bit 打包） |
| **通用整档（可行解 4）** | `[4, 8, 16]` | `31,040` | `27.4170` | `1.56×` | 严格可行（省 `29.5%` 显存，主流 `W4A16+INT8+FP16`） |

![图87 逐子系统海森敏感度 KKT 最优位宽分配与重尾离群激活 SQNR 跌落曲线](../figures/fig87_appc_hessian_quant_sensitivity.png)

**读图 87**：左图 `(a)` 仅把 LLM 骨干从 `6.0b` 微调至 `5.89b`，即将编码器抬至 `7.89b`、声码器尾层拉升至 `11.89b`，二阶损失骤降 `20.4×`；右图 `(b)` 示出等方差高斯激活（峰度 `2.98`）与重尾混合高斯激活（峰度 `34.14`）在 4-bit 下 SQNR 由 `16.13 dB` 跌至 `4.90 dB`（落差 **`11.23 dB`**）。

<a id="sec-23-6-4"></a>
<a name="sec-23-6-2"></a>

### 23.6.2 SmoothQuant 离群通道等价平滑

面对重尾离群激活，对激活与权重同通道分别除以和乘以正因子 $s_j>0$（$\mathbf{S}=\operatorname{diag}(s_1,\dots,s_{d_{\mathrm{in}}})$），在精确算术下保持矩阵乘恒等并把量化难度平滑转移至权重侧：

$$\mathbf{Y} = \mathbf{X}\mathbf{W}^\top = \bigl(\mathbf{X}\mathbf{S}^{-1}\bigr)\bigl(\mathbf{S}\mathbf{W}^\top\bigr) = \widehat{\mathbf{X}}\widehat{\mathbf{W}}^\top, \qquad s_j = \frac{\max_t \lvert X_{t,j}\rvert^{\alpha_{\mathrm{sq}}}}{\max_o \lvert W_{o,j}\rvert^{1 - \alpha_{\mathrm{sq}}}} \tag{23-60}$$

> **符号速译**：$\mathbf{X},\mathbf{W}$ 为激活与权重，$\alpha_{\mathrm{sq}}\in[0,1]$ 为迁移强度；取 $\alpha_{\mathrm{sq}}=0.5$ 时由 AM-GM 不等式知 $s_j^*=\sqrt{M_X/M_W}$ 同时最小化缩放后两侧峰值之和与最大值（如 $M_X=64,M_W=1\Rightarrow s_j^*=8$）；任一侧峰值为零时令 $s_j=1$ 跳过。

![图 23-SVG4：SmoothQuant 离群通道等价平滑示意图（对角缩放 S⁻¹ / S 把激活单通道尖峰平缓迁移至权重侧）](../figures/svg/svg_ch23_smoothquant_migration.svg)

*图 23-SVG4 导读*：左栏激活少数通道竖起尖峰撑宽步长；中栏除 $s_j$ 与乘 $s_j$ 保持 $\mathbf{Y}=\mathbf{X}\mathbf{W}^\top$ 严格恒等；右栏两侧峰值拉平对齐（如 `64` 与 `1` 均衡为各 `8`）落入 INT8 安全区。

> **本节失效边界**：式 `(23-53)` 与式 `(23-59)` 基于极小点二阶局部近似及跨层误差独立假设；位宽压至极低区间（如 $B_l\le 2\ \mathrm{bit}$）令权重跃出局部二次吸引盆时，静态海森迹会低估真实退化，须结合量化感知训练（QAT）与副语言盲测验收。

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

全书数十组核心方程汇入三条主线：时频与球谐空间中的能量相位守恒（关卡 1A/1B + §23.4）；信息瓶颈下的量化、互信息下界与概率传输（关卡 2a/2b + §23.2 + §23.3）；在线交互中的策略梯度方差控制、随机过程与二阶曲率资源分配（§23.1 + §23.5 + §23.6）。

![图142 关卡 3 六大进阶数学分支与全书核心工程与前沿章节的统一理论映射](../figures/fig142_concept_gate3_math_unification.png)

**读图 142**：底栏列出四座基础关卡地基（`1A`、`1B`、`2a`、`2b`）；中层六座工具箱（§23.1–§23.6）直连顶层主责落地章与四大前沿专题，虚线标出排队尾延迟定理在流式推理（Ch 14）中的跨域复用。在仓库根目录运行 `.venv/bin/python -m codes.chapters.appendix_c.verify_gate3` 可在 `0.08 s` 内独立复验全部六节定理：

| 证明模块与自测锚点 | 核心定理与验证对象 | 关键机器核验结果（`verify_gate3.py`） | 调用主线与专题章节 |
|---|---|---|---|
| **§23.1 · [`E23-01`](#e23-01)** | REINFORCE 基线、PPO、DPO/SimPO、$k_3$ KL、GSPO 与 DiffRO | DPO 配分解析消元；$k_3$ 方差降 `62.5×`；GSPO 线性方差降 `249.5×`；DiffRO 与中心差分吻合 | Ch 12–13 |
| **§23.2 · [`E23-02`](#e23-02)** | 吸收态 CTMC 反幂等指数、连续时间 ELBO 与 VRPO 对偶采样 | 反幂等与矩阵指数精确匹配；ELBO 误差 `0.0012`；VRPO 方差降 `12,475×` | Ch 17（DIFFA-2） |
| **§23.3 · [`E23-03`](#e23-03)** | InfoNCE 互信息下界、PSD 安全 FAD、`SIM-r` 共偏与 BT-Elo | 下界逼近真值 `1.28 nats`；完全平方对角手算精确为 `2`；秩亏 `n=5<d=12` 输出有限实值 | Ch 7–8、Ch 15 |
| **§23.4 · [`E23-04`](#e23-04)** | FOA AmbiX 有功声强、Wigner-D 球谐旋转群与 FuMa 变换 | DOA 精确还原；自由/扩散场 $\psi = 0 / 1$；三维旋转协变守恒；单声道强度归零 | Ch 18（阵列桥接） |
| **§23.5 · [`E23-05`](#e23-05)** | G/G/1 Kingman 尾延迟与四态轮次 CTMC 前向方程 | M/M/1 `80 ms` vs. M/D/1 `40 ms`；$\rho:0.5\to 0.95$ 增 `19×`；CTMC 概率与半群守恒 | Ch 9–10、Ch 14 |
| **§23.6 · [`E23-06`](#e23-06)** | 二阶海森迹量化扰动、KKT 位宽分配与 SmoothQuant 平滑 | 海森预测相对误差 `0.16%`；KKT 降损 `20.42×`；重尾 4-bit SQNR 跌 `11.23 dB` | Ch 14、Ch 16/20 |

| 关卡 3 模块 | 核心数学前提 | 必跑退化极限自检 | 违背前提时的工程补偿机制 |
|---|---|---|---|
| **§23.1 RL 与 DiffRO** | 采样分布绝对连续、KL 锚定有效、token 奖励无域偏移 | $\rho_t\equiv 1$ 回归策略梯度；$L=1$ 时 GSPO 退化为 GRPO；$\rho_{\mathrm{ref}}\equiv 1$ 时 $k_3=0$ | 难度过滤防零方差坍塌；收紧 $\varepsilon_{\mathrm{GSPO}}$ 与 KL；定期盲听抽检 |
| **§23.2 离散扩散与 VRPO** | 前向独立加噪、反向步长足够细以压低联合熵缺口 | 线性调度 $\tau_{\mathrm{mask}}\cdot(1/\tau_{\mathrm{mask}})=1$ 相消；$\lvert\mathcal{U}\rvert=1$ 时总相关 $\mathcal{I}=0$ | 块扩散流式化限制局部总相关；偏好对齐启共享时刻与对偶对 |
| **§23.3 InfoNCE 与 FAD** | 负例独立取自边际、FAD 采用多元高斯拟合 | 独立常打分损失为 $\ln K$；同总体自比 FAD 为零 | 核查负例来源，固定维度重复抽样检 $1/n$ 外推残差 |
| **§23.4 FOA 与 $\mathrm{SO}(3)$** | 远场平面波同相假设、通道增益与相位严格校准 | 自由场 $\psi=0$、扩散场 $\psi=1$；三维旋转下 $\lVert\vec{I}_a\rVert_2$ 守恒 | 强混响场结合扩散度加权或升 HOA；编解码联合保相量化 |
| **§23.5 Kingman 与 CTMC** | 到达与服务近似平稳独立、有限状态链不可约遍历 | $c_a=c_s=1$ 还原 M/M/1；$c_s=0$ 还原 M/D/1；$\mathbf{P}(t)\mathbf{1}=\mathbf{1}$ | 并发服务预留 $\rho_{\mathrm{util}}<0.75$ 冗余；长停顿用时变神经风险率 |
| **§23.6 海森迹与 KKT** | 极小点二次局部有效、跨层误差近似独立 | 等灵敏度退化为均匀位宽；Rademacher 探针 $\mathbb{E}[\mathbf{v}\mathbf{v}^\top]=\mathbf{I}$ | 极低位宽切入 QAT；高离群编码器加 SmoothQuant；声码器末层锁 FP16/FP32 |
