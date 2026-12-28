# 附录 C · 全书高阶数学推导与六大新定理证明（T3 进阶卷）

🌐 **简体中文** ｜ [English](../chapters_en/40_appendix-advanced-math.md)

> **卷七定位与分级阅读契约**：本附录隶属 **Vol.7 习题与附录卷**，专门承接正文 41 篇（Vol.0～Vol.6）中标注 `T3` 下沉的高阶数学证明，绝不向初级读者倒灌推导焦虑。全篇完整继承原有六大高阶证明模块，并补足全书六大新增核心定理（`C-N1`～`C-N6`）的零跳步证明、退化极限自检与失效边界。
>
> **手册、内核与实验联动**：分布式 RL 配方见 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md#sec-3-1)，验证套件见 [HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md#sec-2-4)；零 GPU 核包括 [证明核验程序](../codes/chapters/appendix_c/verify_gate3.py)（`0.08 s` 复验六大模块，现行兼容参数 `--exercise E23-01..06`）与新增五核 [`g19`](../codes/kernels/g19_tmrope_3d_interleaved.py)、[`g21`](../codes/kernels/g21_gated_deltanet_wy.py)、[`g23`](../codes/kernels/g23_audiosae_sarsteer_svd.py)、[`g35`](../codes/kernels/g35_six_rlvr_kl_k3.py)、[`g39`](../codes/kernels/g39_otcfm_bimodal_euler_heun.py)；交互工具见 [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html)、[Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html) 与 [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html)。

全篇展示公式统一使用附录 C 专属命名空间 `C-1` ～ `C-56` 连续递增，严格遵守 [附录 A](38_appendix-symbols-math.md) 的 137 条权威符号与 30 条红队防撞规则。具体区分正向流时间 $\tau$、逆向扩散时间 $\tau_{\mathrm{rev}}$ 与掩码时间 $\tau_{\mathrm{mask}}$；区分异步行为策略 $\pi_{\mathrm{beh}}$ 与旧快照 $\pi_{\mathrm{old}}$；并严格隔离良性正交基 $\mathbf{Q}_{\mathrm{safe}}$、注意力查询阵 $\mathbf{Q}$、吸收态生成元 $\mathbf{Q}_{\mathrm{abs}}$ 与轮次生成元 $\mathbf{Q}_{\mathrm{ctmc}}$。

### 本附录核心定理快速索引

| 专题模块与承接章节 | 覆盖核心定理（含新增 `C-N1`～`C-N6`） | 对应公式 | 配图与验证核 |
|---|---|---|---|
| **§C.1 音频 RL 与离策对齐**（Ch 24–26） | REINFORCE/PPO/DPO/SimPO、$k_3$ KL、GSPO、DiffRO、**定理 C-N3（三分布异步离策 IS）** | 式 (C-1) ～ 式 (C-14) | 图 85、图 C-1 / `verify_gate3`、`G35` |
| **§C.2 离散扩散、VRPO 与 OT-CFM**（Ch 35） | 吸收态 ELBO、**定理 C-N4（VRPO 对偶与琴生收敛）**、**定理 C-N6（1D 双峰 OT-CFM 与 Heun）** | 式 (C-15) ～ 式 (C-27) | 图 C-2、图 C-3、图 31 / `verify_gate3`、`G39` |
| **§C.3 主干位置、状态空间与安全转向**（Ch 12、16） | **定理 C-N1（3D 交错 TMRoPE）**、**定理 C-N2（DeltaNet 谱界与 WY 等价）**、**定理 C-N5（SARSteer 正交投影）** | 式 (C-28) ～ 式 (C-38) | 图 C-4、图 C-5、图 C-6 / `G19`、`G21`、`G23` |
| **§C.4 对比学习与评测理论**（Ch 23、31、34、36） | InfoNCE 互信息下界、PSD 安全 FAD、`SIM-r` 共偏、Bradley–Terry Elo 渐近方差与双序去偏 | 式 (C-39) ～ 式 (C-46) | 图 C-7 / `verify_gate3` |
| **§C.5 空间声学与球谐旋转群**（Ch 37） | FOA AmbiX 有功声强、非保相衰减、Wigner-D $\mathrm{SO}(3)$ 等变、高阶 HOA 与 FuMa 变换 | 式 (C-47) ～ 式 (C-50) | 图 C-8 / `verify_gate3` |
| **§C.6 排队尾延迟与海森 KKT 量化**（Ch 18–19、21–22） | G/G/1 Kingman 重载发散、四态 CTMC、Weibull/F–W、海森迹 KKT 最优分配与 SmoothQuant | 式 (C-51) ～ 式 (C-56) | 图 86、图 87、图 C-9 / `verify_gate3` |

---

<a name="sec-c-1"></a>

## C.1 音频强化学习、偏好对齐、DiffRO 与三分布异步离策采样

本节承接 [第 24 章](24_multimodal-sft-offline-preference.md)、[第 25 章](25_audio-online-rl-optimizers.md) 与 [第 26 章](26_audio-online-rl-domains.md)，覆盖策略梯度最优基线、PPO 截断、DPO/SimPO 消元、$k_3$ KL、GSPO、DiffRO 及新增**定理 C-N3**。

<a name="sec-c-1-1"></a>

### C.1.1 策略梯度最优基线、PPO 不对称截断与 DPO/SimPO 配分消元

离散音频 Token 采样不可微，而自然度、声学推理答案与打断时机只在整句结束后给出标量奖励 $r(x,y)$。策略梯度借助对数似然得分恒等式求导，离线偏好利用吉布斯最优解消去配分函数，DiffRO 则借 Gumbel-Softmax 连续松弛反传梯度。

**二动作最优基线口算锚点**：设二动作策略 $\boldsymbol{\pi} = [\frac{4}{5}, \frac{1}{5}]^\top$、奖励 $\mathbf{r} = [2, 1]^\top$。得分向量 $\mathbf{s}_0 = [\frac{1}{5}, -\frac{1}{5}]^\top$、$\mathbf{s}_1 = [-\frac{4}{5}, \frac{4}{5}]^\top$ 的平方范数比为 $16:1$，按得分平方范数加权得最优基线 $b^* = \frac{\frac{4}{5}\cdot 2\cdot 1 + \frac{1}{5}\cdot 1\cdot 16}{\frac{4}{5}\cdot 1 + \frac{1}{5}\cdot 16} = \mathbf{\frac{6}{5}}$（低于均值基线 `1.8`）。代入验算，两分支梯度同为 $[\frac{4}{25}, -\frac{4}{25}]^\top$，方差精确归零；`verify_gate3.py` 四动作复现将迹方差由 `0.3506` 经均值基线 `0.1623` 压至 `0.1442`（期望偏差 `8.33e-17`）。

<details data-pdf-mode="open-compact"><summary>前置推导：REINFORCE 得分恒等式与无偏基线引理（式 C-1）</summary>

设 $\pi_\theta(y\mid x)>0$ 对 $\theta$ 可微且满足控制收敛条件，由 $\nabla_\theta\pi_\theta=\pi_\theta\nabla_\theta\ln\pi_\theta$ 及常数基线 $b(x)$ 概率和导数为零得：

$$\begin{aligned}
\nabla_\theta J(\theta)
&= \sum_{y} r(x,y)\,\nabla_\theta \pi_\theta(y\mid x)
= \mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right], \\
\mathbb{E}_{y\sim\pi_\theta}\!\left[b(x)\,\nabla_\theta \ln\pi_\theta(y\mid x)\right]
&= b(x)\,\nabla_\theta \!\left(\sum_{y}\pi_\theta(y\mid x)\right) = \mathbf{0}.
\end{aligned} \tag{C-1}$$

式中：$J(\theta)$ 为期望回报，$\pi_\theta(y\mid x)$ 为策略分布，$r(x,y)$ 为轨迹奖励，$b(x)$ 为常数基线。记 $\mathbf{s}_\theta=\nabla_\theta\ln\pi_\theta$ 与 $\hat{\mathbf{g}}_b=(r-b)\mathbf{s}_\theta$，对迹方差 $\mathbb{E}[\|\hat{\mathbf{g}}_b\|_2^2]-\|\nabla_\theta J\|_2^2$ 求 $b$ 的一阶导置零，结合二阶导严格为正得出唯一驻点式 `(C-2)`。

</details>

在得分二阶矩有限且非退化下，最小化 REINFORCE 迹方差的唯一最优常数基线为：

$$b^*(x) = \frac{\mathbb{E}_{y\sim\pi_\theta}\!\left[r(x,y)\,\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]}{\mathbb{E}_{y\sim\pi_\theta}\!\left[\|\nabla_\theta \ln\pi_\theta(y\mid x)\|_2^2\right]} \tag{C-2}$$

式中：$b^*(x)$ 为最优常数基线，$r(x,y)$ 为标量奖励，$\nabla_\theta\ln\pi_\theta(y\mid x)$ 为得分向量；低概率动作得分范数更大、权重更高，当得分范数与奖励近似独立时退化为均值基线 $V(x)$。

离策略更新中，PPO 以悲观下界构造不对称信任域。定义单步截断代理目标并逐象限核对 $\min$ 胜出分支（约定折点取区间内侧导数）：

$$\begin{aligned}
L^{\mathrm{CLIP}}(\theta) &= \mathbb{E}_{t}\!\left[\min\!\Big(\rho_t(\theta)\,\hat{A}_t,\; \operatorname{clip}\!\bigl(\rho_t(\theta),\, 1-\varepsilon_{\mathrm{clip}},\, 1+\varepsilon_{\mathrm{clip}}\bigr)\hat{A}_t\Big)\right], \\
\nabla_\theta L_t^{\mathrm{CLIP}}(\theta) &= \begin{cases}
\mathbf{0}, & \hat{A}_t > 0 \ \text{and}\ \rho_t(\theta) > 1 + \varepsilon_{\mathrm{clip}}, \\
\mathbf{0}, & \hat{A}_t < 0 \ \text{and}\ \rho_t(\theta) < 1 - \varepsilon_{\mathrm{clip}}, \\
\rho_t(\theta)\,\hat{A}_t\,\nabla_\theta \ln\pi_\theta(y_t\mid x, y_{<t}), & \text{otherwise}.
\end{cases}
\end{aligned} \tag{C-3}$$

式中：$\rho_t(\theta)=\pi_\theta(y_t\mid x,y_{<t})/\pi_{\mathrm{old}}(y_t\mid x,y_{<t})$ 为重要性比率，$\hat{A}_t$ 为估计优势，$\varepsilon_{\mathrm{clip}}\in(0,1)$ 为截断半径。仅在“正向推过头”或“负向压过头”两个象限锁零，反方向偏离保留全额纠偏梯度；同策略首步 $\rho_t=1$ 退化为标准策略梯度。

<details data-pdf-mode="open-compact"><summary>前置推导：KL 正则吉布斯最优解与 DPO 配分消元（式 C-4）</summary>

求解变分目标 $\max_{\pi}\ \mathbb{E}_{y\sim\pi}[r(x,y)] - \beta_{\mathrm{DPO}}\, D_{\mathrm{KL}}(\pi\,\|\,\pi_{\mathrm{ref}})$（$\beta_{\mathrm{DPO}}>0$）。在 $\pi\ll\pi_{\mathrm{ref}}$ 且 $Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})<\infty$ 下，构造 $\pi^*(y\mid x)=\pi_{\mathrm{ref}}(y\mid x)\exp(r(x,y)/\beta_{\mathrm{DPO}})/Z(x)$ 并配凑得：

$$\begin{aligned}
\mathbb{E}_{y\sim\pi}\!\left[\ln\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} - \frac{r(x,y)}{\beta_{\mathrm{DPO}}}\right]
&= D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,\pi^*(\cdot\mid x)\right) - \ln Z(x), \\
r(x,y) &= \beta_{\mathrm{DPO}}\ln\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} + \beta_{\mathrm{DPO}}\ln Z(x).
\end{aligned} \tag{C-4}$$

式中：$Z(x)$ 仅依赖输入 $x$，$\pi_{\mathrm{ref}}$ 为冻结参考策略。由吉布斯不等式知唯一极小点为 $\pi\equiv\pi^*$；胜负轨迹 $y_w,y_l$ 共享同一 $x$，作差时 $\beta_{\mathrm{DPO}}\ln Z(x)$ 精确相消。

</details>

在 Bradley–Terry 偏好假设且最优吉布斯策略可实现时，DPO 消去配分函数，得到难例权重 $\operatorname{sigmoid}(-m_\theta)$ 调制的自适应梯度：

$$\nabla_\theta \mathcal{L}_{\mathrm{DPO}}(\theta) = -\beta_{\mathrm{DPO}}\,\operatorname{sigmoid}(-m_\theta)\!\left[\nabla_\theta \ln\pi_\theta(y_w\mid x) - \nabla_\theta \ln\pi_\theta(y_l\mid x)\right] \tag{C-5}$$

式中：$m_\theta=\beta_{\mathrm{DPO}}\bigl(\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\bigr)$ 为隐式偏好边距，$y_w,y_l$ 为胜负轨迹；判反时权重逼近 `1`，把握极大时趋近 `0`。

改用免参考的长度归一化隐式奖励 $r_{\mathrm{SimPO}}(x,y)=\frac{\beta_{\mathrm{SimPO}}}{|y|}\ln\pi_\theta(y\mid x)$ 并加目标间隔 $\gamma_{\mathrm{SimPO}}>0$，可消除语音偏好训练的时长偏置：

$$\begin{aligned}
\mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\ln\operatorname{sigmoid}\!\left(\frac{\beta_{\mathrm{SimPO}}}{|y_w|}\ln\pi_\theta(y_w\mid x) - \frac{\beta_{\mathrm{SimPO}}}{|y_l|}\ln\pi_\theta(y_l\mid x) - \gamma_{\mathrm{SimPO}}\right), \\
\nabla_\theta \mathcal{L}_{\mathrm{SimPO}}(\theta) &= -\beta_{\mathrm{SimPO}}\,\operatorname{sigmoid}(-m_{\mathrm{SimPO}})\!\left[\frac{1}{|y_w|}\nabla_\theta\ln\pi_\theta(y_w\mid x) - \frac{1}{|y_l|}\nabla_\theta\ln\pi_\theta(y_l\mid x)\right].
\end{aligned} \tag{C-6}$$

式中：$\beta_{\mathrm{SimPO}}$ 为逆温系数，$\gamma_{\mathrm{SimPO}}>0$ 为目标间隔，$|y_w|,|y_l|$ 为胜负长度；`verify_gate3.py` 核验式 `(C-5)` 与 `(C-6)` 解析梯度误差分别低至 `7.92e-12` 与 `2.20e-11`。

<a name="sec-c-1-2"></a>

### C.1.2 $k_3$ KL 估计量、GSPO 序列方差压缩与 DiffRO 可微旁路

在线音频 RL 须同步压制三类方差源：KL 估计器负值抖动、稀疏 MoE 路由跳变触发的逐 Token 比率毛刺，以及离散采样梯度阻断。设 $\pi_\theta$ 与 $\pi_{\mathrm{ref}}$ 同支撑且 $\mathbb{E}_{\pi_\theta}|\ln\rho_{\mathrm{ref}}|<\infty$（$\rho_{\mathrm{ref}}=\pi_{\mathrm{ref}}/\pi_\theta$），Schulman $k_3$ 估计量利用零期望控制变量 $\mathbb{E}_{\pi_\theta}[\rho_{\mathrm{ref}}-1]=0$ 同时实现逐点非负与无偏：

$$\begin{aligned}
u = \ln \rho_{\mathrm{ref}} &\implies \widehat{D}_{\mathrm{KL}}^{(k_3)}(\rho_{\mathrm{ref}}) = e^u - u - 1 \ge 0 \quad (\forall u\in\mathbb{R}), \\
\mathbb{E}_{y\sim\pi_\theta}\!\left[\widehat{D}_{\mathrm{KL}}^{(k_3)}(\rho_{\mathrm{ref}})\right] &= \sum_{y}\pi_\theta(y)\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)} - \mathbb{E}_{\pi_\theta}[\ln \rho_{\mathrm{ref}}] - 1 = D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
\end{aligned} \tag{C-7}$$

式中：$\rho_{\mathrm{ref}}=\pi_{\mathrm{ref}}/\pi_\theta$ 为参考似然比。在 `verify_gate3.py` 四项例（真 KL `0.1236`）中，$k_3$ 将方差由朴素 $k_1$ 的 `0.2510` 压至 `0.0040`（降噪 **`62.5×`**）。须防两类反例：策略支撑缺失（如 $[1,0]$ 对均匀参考）会令估计有偏；极端偏移（$[0.99,0.01]$ 对均匀参考）虽仍无偏，方差反由 `0.209` 升至 `19.958`。

在独立同分布零均值高斯对数毛刺 $\Delta_{j,t}\sim\mathcal{N}(0,\sigma_{\mathrm{jit}}^2)$ 下，GSPO（`arXiv:2507.18071`）以长度 $L$ 的序列几何均值比率 $s_j=\exp\bigl(\frac{1}{L}\sum_{t=1}^L\Delta_{j,t}\bigr)$ 替代逐 Token 比率 $\rho_{j,t}=e^{\Delta_{j,t}}$，由对数正态方差公式将对数与线性比率方差按 $1/L$ 压缩：

$$\operatorname{Var}(\ln s_j) = \frac{\sigma_{\mathrm{jit}}^2}{L}, \qquad \operatorname{Var}(\rho_{j,t}) = e^{\sigma_{\mathrm{jit}}^2}\!\left(e^{\sigma_{\mathrm{jit}}^2} - 1\right), \qquad \operatorname{Var}(s_j) = e^{\sigma_{\mathrm{jit}}^2/L}\!\left(e^{\sigma_{\mathrm{jit}}^2/L} - 1\right) \approx \frac{\sigma_{\mathrm{jit}}^2}{L} \tag{C-8}$$

式中：$\Delta_{j,t}=\ln(\pi_\theta/\pi_{\mathrm{old}})$ 为单步对数比，$\sigma_{\mathrm{jit}}^2$ 为单步路由毛刺方差，$L$ 为序列长度（末项近似要求 $\sigma_{\mathrm{jit}}^2/L\ll 1$）。在 $L=64$、15% 尖峰仿真中，对数与线性方差分别压缩 **`69.05×`** 与 **`249.5×`**。

![图85 GRPO token 级与 GSPO 序列级重要性比率方差压缩及 Schulman k_3 对比 k_1 散度估计器非负性与降方差](../figures/fig85_appc_grpo_gspo_ratio_variance.png)

**读图 85**：左图 `(a)` 中约 `15%` 抖动 Token 将 GRPO 比率方差推至 `0.444`，GSPO 几何均值 $s_j$ 将其压至 `0.0018` 并锁在 `[0.8, 1.2]`；右图 `(b)` 中 $k_3$ 逐点非负且较 $k_1$ 降噪 `62.5×`。

<details data-pdf-mode="open-compact"><summary>前置推导与反例：Gumbel-Max 精确分布与直通估计极限偏差（式 C-9）</summary>

由 $u_v\sim\mathcal{U}(0,1)$ 构造 $g_v=-\ln(-\ln u_v)$（CDF $F(x)=e^{-e^{-x}}$、密度 $f(x)=e^{-x-e^{-x}}$），利用通道独立性与换元 $w=Ce^{-g_c}$ 证得 Gumbel-Max 精确还原 Softmax 分布：

$$P\!\left(c = \arg\max_{v}(z_v + g_v)\right) = \int_{-\infty}^{+\infty} f(g_c) \prod_{v\ne c} F(z_c + g_c - z_v)\,\mathrm{d}g_c = \frac{e^{z_c}}{\sum_{v=1}^{V} e^{z_v}} \tag{C-9}$$

式中：$z_v$ 为第 $v$ 项对数几率，$g_v$ 为独立标准 Gumbel 噪声。

**直通估计极限偏差反例（`1/4` vs `3/8`）**：二分类 logit 差为 $a$，两独立 Gumbel 差 $G=g_1-g_0$ 服从标准逻辑斯蒂分布（密度 $f_G(0)=1/4$）。取软输出 $s=\operatorname{sigmoid}((a+G)/T_g)$、硬输出 $h=\mathbf{1}_{s>1/2}$ 与损失 $\mathcal{L}(y)=y^3$，硬期望 $\mathbb{E}[h^3]=\operatorname{sigmoid}(a)$ 在 $a=0$ 处真导数为 `1/4`。令 $u=s$ 代换且 $T_g\to 0^+$：软梯度积分 $\int_0^1 3u^2\cdot\frac{1}{4}\mathrm{d}u=\mathbf{1/4}$（无偏），而直通估计把硬输出代入 $\mathcal{L}'(h)=3h^2$ 得 $\int_{1/2}^1 3\cdot\frac{1}{4}\mathrm{d}u=\mathbf{3/8}$，存在不可消系统偏差（`verify_gate3.py` 复现为 `0.25` 对 `0.375`）。

</details>

DiffRO 借助温度 $T_g>0$ 的 Gumbel-Softmax 软松弛 $\tilde{y}_v$ 将冻结多任务奖励器的解析梯度反传至词表对数几率 $z_k$：

$$\frac{\partial \tilde{y}_v}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_v\bigl(\delta_{vk} - \tilde{y}_k\bigr), \qquad \frac{\partial \mathcal{L}}{\partial z_k} = \frac{1}{T_g}\,\tilde{y}_k\!\left(\frac{\partial \mathcal{L}}{\partial \tilde{y}_k} - \sum_{v=1}^{V}\tilde{y}_v\frac{\partial \mathcal{L}}{\partial \tilde{y}_v}\right) \tag{C-10}$$

式中：$z_k$ 为第 $k$ 词表项对数几率，$\tilde{y}_v$ 为温度 $T_g$ 软概率，$\delta_{vk}$ 为克罗内克符号，$\mathcal{L}$ 为奖励损失；温度 $T_g=0.2, 1.0, 2.0$ 时梯度方差依次由 `0.1017` 降至 `0.0080` 与 `0.0013`（解析梯度误差 `4.84e-11`）。

<a name="sec-c-1-3"></a>

### C.1.3 定理 C-N3：三分布异步离策重要度采样无偏性与截断方差-偏差权衡

**工程直觉**（承接 [第 25 章 §25.5.1](25_audio-online-rl-optimizers.md#sec-25-5-1)）：异步强化学习中，推理采样引擎以滞后或量化行为策略 $\pi_{\mathrm{beh}}$ 产出轨迹，训练侧首次前向重算得旧快照 $\pi_{\mathrm{old}}$，再经小批迭代更新为 $\pi_\theta$（第 25 章等价记作 $\pi_{\mathrm{rollout}}\equiv\pi_{\mathrm{beh}}$ 与 $\eta_{\mathrm{drift}}\equiv w_{\mathrm{stale}}$）。漏乘陈旧漂移比 $w_{\mathrm{stale}}=\pi_{\mathrm{old}}/\pi_{\mathrm{beh}}$ 会令梯度有偏；全额保留极端比率又会令方差爆炸。

**命题（定理 C-N3）**：设 $\pi_\theta \ll \pi_{\mathrm{old}} \ll \pi_{\mathrm{beh}}$，目标梯度为 $\mathbb{E}_{y\sim\pi_\theta}[g(y)]$（$g(y)=\hat{A}(y)\nabla_\theta\ln\pi_\theta(y)$ 平方可积）。定义真实重要度比率 $\rho_{\mathrm{true}}(y) = \pi_\theta(y)/\pi_{\mathrm{beh}}(y)$ 与截断比率 $\bar{\rho}(y) = \min(\rho_{\mathrm{true}}(y), C_{\mathrm{is}})$（$C_{\mathrm{is}} > 0$）。

1. **三分布精确分解与无偏恒等式**：插入正因子 $\pi_{\mathrm{old}}(y)$ 并作测度变换，得无偏估计量 $\hat{\mathbf{g}}_{\mathrm{true}} = \rho_{\mathrm{true}}(y)g(y)$：

$$\rho_{\mathrm{true}}(y) = \frac{\pi_\theta(y)}{\pi_{\mathrm{beh}}(y)} = \underbrace{\frac{\pi_\theta(y)}{\pi_{\mathrm{old}}(y)}}_{\rho_{\mathrm{inner}}(y)} \cdot \underbrace{\frac{\pi_{\mathrm{old}}(y)}{\pi_{\mathrm{beh}}(y)}}_{w_{\mathrm{stale}}(y)}, \qquad \mathbb{E}_{y\sim\pi_{\mathrm{beh}}}\!\left[\rho_{\mathrm{true}}(y)\,g(y)\right] = \mathbb{E}_{y\sim\pi_\theta}\!\left[g(y)\right] \tag{C-11}$$

式中：$\rho_{\mathrm{inner}}$ 为训练侧内循环更新比，$w_{\mathrm{stale}}$ 为推理与训练引擎之间的数值和版本漂移比。若漏乘 $w_{\mathrm{stale}}$，估计期望退化为 $\mathbb{E}_{\pi_\theta}[w_{\mathrm{stale}}^{-1}g]$，即使首步 $\pi_\theta=\pi_{\mathrm{old}}$ 仍残留系统偏差 $\mathbb{E}_{\pi_{\mathrm{beh}}}[g] - \mathbb{E}_{\pi_{\mathrm{old}}}[g]$。

2. **截断估计量期望偏差上界**：记 $\hat{\mathbf{g}}_C = \bar{\rho}(y)g(y)$，由 $\rho_{\mathrm{true}} - \bar{\rho} = (\rho_{\mathrm{true}} - C_{\mathrm{is}})_+ \ge 0$ 及柯西-施瓦茨不等式推导偏差界：

$$\begin{aligned}
\bigl\|\mathrm{Bias}(\hat{\mathbf{g}}_C)\bigr\|_2
&= \left\|\mathbb{E}_{y\sim\pi_{\mathrm{beh}}}\!\left[\bigl(\bar{\rho}(y) - \rho_{\mathrm{true}}(y)\bigr)g(y)\right]\right\|_2
\le \mathbb{E}_{y\sim\pi_{\mathrm{beh}}}\!\left[\bigl(\rho_{\mathrm{true}}(y) - C_{\mathrm{is}}\bigr)_+\,\|g(y)\|_2\right] \\
&\le \sqrt{\mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[(\rho_{\mathrm{true}} - C_{\mathrm{is}})_+^2\right]}\;\sqrt{\mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[\|g(y)\|_2^2\right]}.
\end{aligned} \tag{C-12}$$

式中：$\mathrm{Bias}(\hat{\mathbf{g}}_C) = \mathbb{E}_{\pi_{\mathrm{beh}}}[\hat{\mathbf{g}}_C] - \mathbb{E}_{\pi_\theta}[g]$，记 $\chi^2 = \chi^2(\pi_\theta\|\pi_{\mathrm{beh}}) = \mathbb{E}_{\pi_{\mathrm{beh}}}[\rho_{\mathrm{true}}^2] - 1 < \infty$。在有界得分（$\|g\|_2 \le G_{\max}$）下，由 $(\rho_{\mathrm{true}}-C_{\mathrm{is}})_+ \le \rho_{\mathrm{true}}^2/C_{\mathrm{is}}$ 得 $\mathbb{E}_{\pi_{\mathrm{beh}}}[(\rho_{\mathrm{true}}-C_{\mathrm{is}})_+] \le (\chi^2+1)/C_{\mathrm{is}} = O(1/C_{\mathrm{is}})$；若仅要求平方可积得分，则末行柯西-施瓦茨上界在有限 $\chi^2$ 下由控制收敛定理满足 $o(1)$ 收敛至零。

3. **二阶矩压降与批量均方误差权衡**：展开 $\rho_{\mathrm{true}}^2 - \bar{\rho}^2 = (\rho_{\mathrm{true}} - C_{\mathrm{is}})_+(\rho_{\mathrm{true}} + C_{\mathrm{is}}) \ge 2 C_{\mathrm{is}}(\rho_{\mathrm{true}} - C_{\mathrm{is}})_+$，并对批量 $B$ 独立采样均值 $\bar{\mathbf{g}}_{C,B}$ 作偏差-方差正交分解：

$$\begin{aligned}
\mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[\|\hat{\mathbf{g}}_C\|_2^2\right] &\le C_{\mathrm{is}}^2\,\mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[\|g\|_2^2\right], \\
\mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[\|\hat{\mathbf{g}}_{\mathrm{true}}\|_2^2\right] - \mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[\|\hat{\mathbf{g}}_C\|_2^2\right] &\ge 2 C_{\mathrm{is}}\,\mathbb{E}_{\pi_{\mathrm{beh}}}\!\left[(\rho_{\mathrm{true}} - C_{\mathrm{is}})_+\,\|g\|_2^2\right], \\
\mathrm{MSE}\!\left(\bar{\mathbf{g}}_{C,B}\right) &= \bigl\|\mathrm{Bias}(\hat{\mathbf{g}}_C)\bigr\|_2^2 + \frac{1}{B}\operatorname{Tr}\!\left(\operatorname{Cov}_{\pi_{\mathrm{beh}}}(\hat{\mathbf{g}}_C)\right).
\end{aligned} \tag{C-13}$$

式中：即使未截断方差发散，截断二阶矩仍被硬锁在 $C_{\mathrm{is}}^2\mathbb{E}[\|g\|_2^2]$ 以内；随 $C_{\mathrm{is}}$ 增大，式 `(C-12)` 的偏差上界单调不增至 `0`，而二阶矩 $\mathbb{E}[\|\hat{\mathbf{g}}_C\|_2^2]$（式 C-13）单调不减；在存在高比率重尾时，有限批量下存在严格优于无偏估计的有限最优点 $C_{\mathrm{is}}^*(B)$。

**极小两态手算锚点**：设 $\pi_{\mathrm{beh}} = [0.99, 0.01]$、$\pi_{\mathrm{old}} = [0.95, 0.05]$、$\pi_\theta = [0.90, 0.10]$，得分 $g = [1, 1]$（真实期望 `1.0`）。逐态算得内比 $\rho_{\mathrm{inner}} = [0.9474, 2.0000]$、漂移比 $w_{\mathrm{stale}} = [0.9596, 5.0000]$，乘积为 $\rho_{\mathrm{true}} = [0.9091, 10.0000]$。

未截断无偏估值的单样本方差为 $0.99(0.9091 - 1)^2 + 0.01(10 - 1)^2 = \mathbf{0.8182}$。施加截断 $C_{\mathrm{is}} = 2.0$ 后，期望变为 `0.9200`（偏差 `-0.0800`，偏差平方 `0.0064`），单样本方差骤降至 **`0.0118`**（降噪 **`69.4×`**），单样本总 MSE 由 `0.8182` 压降至 **`0.0182`**（缩减 **`45.0×`**）。

**退化极限与失效边界**：① $C_{\mathrm{is}}\to\infty$ 时偏差归零回归无偏；② 同步无错配 $\pi_{\mathrm{beh}}\equiv\pi_{\mathrm{old}}$ 时 $w_{\mathrm{stale}}\equiv 1$ 退化为双分布 PPO/GRPO。若滞后过大触发支撑缺失或 $C_{\mathrm{is}}<1.2$ 截断过紧，会系统性压灭高优势探索轨迹；线上须监控 $\lvert\ln w_{\mathrm{stale}}\rvert$，将异步滞后锁在 `1` 步以内、截断区间取 `[0.5, 2.0]`。

![图 C-1：六大 RLVR 优化器演进与三分布异步离策漂移比率闭环](../figures/svg/svg_v3_v4_03_rlvr_6optimizers_offpolicy.svg)

**读图 C-1**：下半区标出 $\pi_{\mathrm{beh}}\to\pi_{\mathrm{old}}\to\pi_\theta$ 三分布比率链与截断护栏，衔接 `G35` 零 GPU 核与式 `(C-11)`～`(C-13)`。

<a name="sec-c-1-4"></a>

### C.1.4 音频强化学习七大算法对照与工程红线

| 算法 | 梯度估计机制 | 需 $\pi_{\mathrm{ref}}$ | 比率 / 边际粒度 | 方差主导来源 | 音频与全模态典型风险 |
|---|---|---|---|---|---|
| **REINFORCE** | 得分函数加常数基线 | 否 | 整句轨迹 | 奖励量纲与长序列得分范数 | 长语音序列方差过大难收敛 |
| **PPO** | Token 比率单侧截断加 Critic | 是（KL 罚） | 逐 Token $\rho_t$ | 价值误差与离策略偏移 | 需额外部署 Critic，长窗显存高 |
| **DPO** | 吉布斯最优解消去配分函数 | 是 | 整句隐式边际 | 离线偏好对标注噪声 | 偏向短句或安全模板，具长度偏置 |
| **SimPO** | 长度归一化平均对数似然 | 否 | Token 均摊边际 | 无参考锚点时的分布漂移 | $\gamma_{\mathrm{SimPO}}$ 过大压崩语言流畅度 |
| **GRPO** | 组内相对归一化免 Critic | 是（$k_3$ KL） | 逐 Token $\rho_{j,t}$ | 极端难度平局与 MoE 抖动 | 全平局触发零方差坍塌；MoE 发散 |
| **GSPO** | 长度归一化序列几何均值 | 是（$k_3$ KL） | 序列级 $s_j$ | 序列平均残差（较 Token 降 $L\times$） | 沿用 PPO $\varepsilon_{\mathrm{clip}}=0.2$ 会丧失信任域 |
| **DiffRO** | 直通 Gumbel-Softmax 重参数化 | 是（KL 锚定） | Token 软雅可比 | 低温方差与直通梯度偏差 | 奖励器过拟合引发声码器对抗伪影 |

组相对优势 $\hat{A}_j=(r_j-\mu_R)/(\sigma_R+\delta)$ 满足组内零和恒等式，并在全平局组退化为零梯度：

$$\sum_{j=1}^{G}\hat{A}_j = \frac{\sum_{j=1}^G(r_j - \mu_R)}{\sigma_R + \delta} = 0, \qquad \bigl(\forall j,\, r_j = r_0\bigr) \implies \hat{A}_j \equiv 0 \tag{C-14}$$

式中：$G$ 为组采样数，$\mu_R,\sigma_R$ 为组奖励均值与标准差，$\delta>0$ 为防零除微常；`verify_gate3.py` 复验组和误差 `1.11e-16`、平局最大绝对值 `0.0`。冻结 Token 奖励仍可能偏离真实波形听感，上线须同步监控 $k_3$ KL 与真人盲听。

---

<a name="sec-c-2"></a>

## C.2 吸收态离散扩散 ELBO、VRPO 对偶方差与 OT-CFM 双峰二阶收敛

本节承接 [第 35 章](35_elective-modern-acoustic-generation.md)，覆盖吸收态掩码离散扩散（DIFFA-2、LLaDA 1.5）、新增**定理 C-N4**（VRPO 对偶方差与琴生偏差收敛）及新增**定理 C-N6**（1D 对称双峰 OT-CFM 闭式速度与 Heun 二阶误差界）。

<a name="sec-c-2-1"></a>

### C.2.1 吸收态黑洞转移矩阵与连续时间 ELBO 奇点相消

对长度为 $L$ 的离散音频 Token 序列 $\mathbf{x}_0\in\{1,\dots,V\}^L$，记前向掩码时间 $\tau_{\mathrm{mask}}\in[0,1]$（$0$ 洁净 $\to 1$ 全掩码），各位置以速率 $\sigma(\tau_{\mathrm{mask}})\ge 0$ 独立单向跳入吸收态 $\mathrm{[M]}$（总态数 $S=V+1$）。定义基础生成元 $\mathbf{Q}_{\mathrm{abs}} = \mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}$，由 $\mathbf{e}_{\mathrm{M}}^\top\mathbf{1}=1$ 展开平方得严格**反幂等性**；取 $V=2$、`[a, b, M]` 与 $\Lambda=\ln 2$ 得极小手算转移阵：

$$\mathbf{Q}_{\mathrm{abs}}^2 = \bigl(\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top - \mathbf{I}\bigr)^2 = \mathbf{1}(\mathbf{e}_{\mathrm{M}}^\top \mathbf{1})\mathbf{e}_{\mathrm{M}}^\top - 2\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top + \mathbf{I} = -\mathbf{Q}_{\mathrm{abs}}, \qquad
\mathbf{P}(\Lambda = \ln 2) = \begin{bmatrix} 0.5 & 0 & 0.5 \\ 0 & 0.5 & 0.5 \\ 0 & 0 & 1.0 \end{bmatrix} \tag{C-15}$$

式中：$\mathbf{Q}_{\mathrm{abs}}$ 行和为零且满足 $\mathbf{Q}_{\mathrm{abs}}^k=(-1)^{k-1}\mathbf{Q}_{\mathrm{abs}}$（$k\ge 1$），$\mathbf{e}_{\mathrm{M}}$ 为吸收态独热向量。因不同时刻速率阵彼此可交换，代入泰勒级数导出不含矩阵求逆的精确闭式转移阵：

$$\mathbf{P}(\tau_{\mathrm{mask}}) = \mathbf{I} - \left(\sum_{k=1}^{\infty}\frac{(-\Lambda(\tau_{\mathrm{mask}}))^k}{k!}\right)\mathbf{Q}_{\mathrm{abs}} = \bar{\alpha}_{\tau_{\mathrm{mask}}}\,\mathbf{I} + (1 - \bar{\alpha}_{\tau_{\mathrm{mask}}})\,\mathbf{1}\mathbf{e}_{\mathrm{M}}^\top \tag{C-16}$$

式中：$\Lambda(\tau_{\mathrm{mask}})=\int_0^{\tau_{\mathrm{mask}}}\sigma(u)\,\mathrm{d}u$ 为累积掩码强度，$\bar{\alpha}_{\tau_{\mathrm{mask}}}=e^{-\Lambda(\tau_{\mathrm{mask}})}\in[0,1]$ 为洁净存活概率；`verify_gate3.py` 在 $V=4,\Lambda=0.75$ 上与缩放平方矩阵指数吻合至 `2.22e-16`。

<details data-pdf-mode="open-compact"><summary>前置推导：离散单步后验与单位置逆向 KL 化简（式 C-17）</summary>

将 $[0,1]$ 均分 $N$ 步（$\delta=1/N$），洁净态逆向 KL 为零；仅当 $x_k=\mathrm{[M]}$ 时，由单步存活比 $\bar{\alpha}_k/\bar{\alpha}_{k-1}$ 套用贝叶斯公式得单步后验，再将逆向模型 $p_\theta$ 中的独热 $\mathbf{e}_{x_0}$ 替换为预测分布 $\hat{\mathbf{p}}_\theta(\cdot\mid\mathbf{x}_k)$（掩码位对数比为零），单位置 KL 精确化简为：

$$\begin{aligned}
q(x_{k-1} \mid x_k = \mathrm{[M]},\, x_0) &= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\mathbf{e}_{x_0} + \frac{1 - \bar{\alpha}_{k-1}}{1 - \bar{\alpha}_k}\,\mathbf{e}_{\mathrm{M}}, \\
D_{\mathrm{KL}}\!\left(q(x_{k-1}\mid x_k=\mathrm{[M]}, x_0) \,\|\, p_\theta(x_{k-1}\mid \mathbf{x}_k)\right)
&= \frac{\bar{\alpha}_{k-1} - \bar{\alpha}_k}{1 - \bar{\alpha}_k}\,\bigl(-\ln \hat{p}_\theta(x_0\mid \mathbf{x}_k)\bigr).
\end{aligned} \tag{C-17}$$

式中：$x_{k-1},x_k$ 为相邻离散时刻状态，$\hat{p}_\theta(x_0\mid\mathbf{x}_k)$ 为网络对原洁净 Token 的预测概率；各位置条件独立拆为 $L$ 项求和，令 $\delta\to 0^+$ 收敛至式 `(C-18)`。

</details>

令步长 $\delta\to 0^+$，离散负变分下界收敛为连续时间加权掩码交叉熵积分：

$$-\ln p_\theta(\mathbf{x}_0) \le \mathcal{L}_{\mathrm{NELBO}}(\theta) = \int_0^1 \frac{-{\bar{\alpha}}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i=1}^{L} \mathbb{I}\!\left[x_{\tau_{\mathrm{mask}},i} = \mathrm{[M]}\right]\bigl(-\ln \hat{p}_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\bigr)\right]\mathrm{d}\tau_{\mathrm{mask}} \tag{C-18}$$

式中：$\mathcal{L}_{\mathrm{NELBO}}(\theta)$ 为负对数似然上界，${\bar{\alpha}}'_{\tau_{\mathrm{mask}}}$ 为存活率导数，$\mathbb{I}[x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}]$ 为掩码指示变量。线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$ 下，外层发散权重 $1/\tau_{\mathrm{mask}}$ 与边缘掩码概率 $\tau_{\mathrm{mask}}$ 在期望意义下精确相消为 `1`，单 Token 交叉熵 $0.40+1.20\tau_{\mathrm{mask}}$ 解析积分等于 **`1.0000 nats`**（500 步离散和误差 `0.0012`）。

<a name="sec-c-2-2"></a>

### C.2.2 定理 C-N4：VRPO 对偶采样 ELBO 方差缩减与琴生偏差收敛率

**问题根源**（承接 [第 35 章 §35.4.3](35_elective-modern-acoustic-generation.md#sec-35-4-3)）：为与第 35 章 §35.4.3 记法对接，本节令离散掩码时间 $\tau_{\mathrm{rev}} \equiv \tau_{\mathrm{mask}} \in [\varepsilon_\tau, 1]$。离散扩散缺少自回归精确似然，LLaDA 1.5（`arXiv:2505.19223`）与 DIFFA-2（`arXiv:2601.23161`）用蒙特卡洛 ELBO 估计胜负边距 $\hat{\Delta}$。因 DPO 损失 $f(z)=-\ln\operatorname{sigmoid}(z)$ 严格下凸，估计方差会借琴生不等式吹胖期望损失；同时采样时间须截断至 $[\varepsilon_\tau, 1]$（典型 `0.02`）防 $1/\tau_{\mathrm{rev}}$ 二阶矩发散。

**命题（定理 C-N4）**：记单次 ELBO 估计 $Z(\tau_{\mathrm{rev}}, \mathbf{u})$ 具条件均值 $\mu(\tau_{\mathrm{rev}})$ 与条件方差 $v(\tau_{\mathrm{rev}})$，固定总前向预算 $N_{\mathrm{mc}} = n_{\tau_{\mathrm{rev}}}\,n_{\mathrm{mask}}$（$N_{\mathrm{mc}}$ 为偶数）。

1. **全方差最优预算分配（$n_{\mathrm{mask}}=1$）**：按全方差公式展开分组均值 $\bar{Z}_{n_{\tau_{\mathrm{rev}}}, n_{\mathrm{mask}}}$ 的方差：

$$\operatorname{Var}\!\left(\bar{Z}_{n_{\tau_{\mathrm{rev}}}, n_{\mathrm{mask}}}\right) = \frac{\operatorname{Var}_{\tau_{\mathrm{rev}}}\!\bigl(\mu(\tau_{\mathrm{rev}})\bigr)}{n_{\tau_{\mathrm{rev}}}} + \frac{\mathbb{E}_{\tau_{\mathrm{rev}}}\!\bigl[v(\tau_{\mathrm{rev}})\bigr]}{N_{\mathrm{mc}}} \tag{C-19}$$

式中：第二项在固定预算 $N_{\mathrm{mc}}$ 下恒定，第一项随 $n_{\tau_{\mathrm{rev}}}$ 严格递减；故最优解唯一落在 $n_{\mathrm{mask}}=1,\ n_{\tau_{\mathrm{rev}}}=N_{\mathrm{mc}}$，将全部前向预算铺向互异时间步。

2. **反向镜像时间 $\tau'_{\mathrm{rev}} = 1 + \varepsilon_\tau - \tau_{\mathrm{rev}}$ 负协方差定理**：设 $\tau_{\mathrm{rev}} \sim \mathcal{U}[\varepsilon_\tau, 1]$，镜像时间 $\tau'_{\mathrm{rev}} = 1 + \varepsilon_\tau - \tau_{\mathrm{rev}}$ 具有完全相同的边缘分布 $\mathcal{U}[\varepsilon_\tau, 1]$（保证严格无偏）。对任意单调函数 $h(\tau_{\mathrm{rev}})$，任取独立同分布复制变量 $U, V \sim \mathcal{U}[\varepsilon_\tau, 1]$，因 $h(U)-h(V)$ 与 $h(1+\varepsilon_\tau-U)-h(1+\varepsilon_\tau-V)$ 恒异号或为零，展开积的期望得切比雪夫单调负协方差定理：

$$\begin{aligned}
0 &\ge \mathbb{E}\!\Bigl[\bigl(h(U) - h(V)\bigr)\bigl(h(1+\varepsilon_\tau - U) - h(1+\varepsilon_\tau - V)\bigr)\Bigr] \\
&= 2\,\operatorname{Cov}\!\bigl(h(\tau_{\mathrm{rev}}),\, h(\tau'_{\mathrm{rev}})\bigr) \implies \operatorname{Cov}\!\bigl(h(\tau_{\mathrm{rev}}),\, h(\tau'_{\mathrm{rev}})\bigr) \le 0.
\end{aligned} \tag{C-20}$$

式中：当 $h$ 在 $[\varepsilon_\tau, 1]$ 上严格单调且非几乎处处常数时，严格有 $\operatorname{Cov}<0$（相关系数 $\rho<0$）；线性函数取等 $\rho=-1$，方差归零。

3. **对偶均值方差缩减闭式解**：对单对估计 $\hat{L}_{\mathrm{anti}}^{(1)}=\frac{1}{2}(h(\tau_{\mathrm{rev}})+h(\tau'_{\mathrm{rev}}))$ 及 $N_{\mathrm{mc}}/2$ 对总平均 $\hat{L}_{\mathrm{anti}}$（偏好差 $h=g_w-g_l$ 同步共享时间与互补掩码 $\mathbf{1}-\mathbf{u}$）：

$$\begin{aligned}
\operatorname{Var}\!\left(\hat{L}_{\mathrm{anti}}^{(1)}\right) &= \frac{1 + \rho}{2}\,\operatorname{Var}(h) < \frac{1}{2}\operatorname{Var}(h), \qquad
\operatorname{Var}\!\left(\hat{L}_{\mathrm{anti}}\right) = \frac{1 + \rho}{N_{\mathrm{mc}}}\,\operatorname{Var}(h) = (1 + \rho)\,\operatorname{Var}\!\left(\hat{L}_{N_{\mathrm{mc}}}^{\mathrm{iid}}\right), \\
\operatorname{Var}(h) &= \operatorname{Var}(g_w) + \operatorname{Var}(g_l) - 2\,\operatorname{Cov}(g_w, g_l).
\end{aligned} \tag{C-21}$$

式中：$\hat{L}_{N_{\mathrm{mc}}}^{\mathrm{iid}}$ 为同预算独立均值；$\rho<0$ 时单对对偶方差严格小于单次方差的一半，总预算方差再乘 $(1+\rho)<1$。`verify_gate3.py` 二次曲率仿真保持无偏均值 **`0.4167`**，方差由 `0.0869` 压至 $6.97\times 10^{-6}$（降噪 **`12,475×`**）；第 35 章固定 $N_{\mathrm{mc}}=8$ 实测由最优分配 `1×8→8×1` 叠加 $\rho=-0.48$ 互补对偶配对，将方差由 `3.42` 降至 `0.58`（总降噪倍率 **`5.94×`**）。

4. $O(1/N_{\mathrm{mc}})$ **琴生偏差收敛率证明**：记 $f(z)=-\ln\operatorname{sigmoid}(z)$，求导得 $f''(z)=\operatorname{sigmoid}(z)(1-\operatorname{sigmoid}(z)) \in (0, \frac{1}{4}]$ 一致有界。将 $f(\beta_{\mathrm{DPO}}\hat{\Delta})$ 在均值 $z_0=\beta_{\mathrm{DPO}}\Delta$ 处作带拉格朗日余项的二阶泰勒展开并取期望（一次项因无偏消去）：

$$0 \le \mathbb{E}\!\bigl[f(\beta_{\mathrm{DPO}}\hat{\Delta})\bigr] - f(\beta_{\mathrm{DPO}}\Delta) = \frac{1}{2}\,\mathbb{E}\!\Bigl[f''(\xi)\,\beta_{\mathrm{DPO}}^2(\hat{\Delta}-\Delta)^2\Bigr] \le \frac{\beta_{\mathrm{DPO}}^2\,(1+\rho)\,\operatorname{Var}(h)}{8\,N_{\mathrm{mc}}} = O\!\left(\frac{1}{N_{\mathrm{mc}}}\right) \tag{C-22}$$

式中：$\xi$ 介于 $z_0$ 与 $\beta_{\mathrm{DPO}}\hat{\Delta}$ 之间；琴生正偏按 $O(1/N_{\mathrm{mc}})$ 收敛且同步享受 $(1+\rho)$ 压缩（第 35 章 $N_{\mathrm{mc}}=8$ 实测偏差由 `0.0230` 降至 `0.0036`，消偏 **`6.4×`**）。

| 采样策略（$K=2$，真值 `+0.40`） | 胜例时刻 $\tau_{\mathrm{rev}}^{(w)}$ | 负例时刻 $\tau_{\mathrm{rev}}^{(l)}$ | 估计边际 $\widehat{\Delta}$ | 相对真值误差 |
|---|---|---|---|---|
| 独立随机抽取 | $(0.20,\ 0.85)$ | $(0.70,\ 0.15)$ | $+0.2925$ | $-0.1075$ |
| 共享时刻（不配对偶） | $(0.20,\ 0.85)$ | $(0.20,\ 0.85)$ | $+0.4025$ | $+0.0025$ |
| **VRPO 共享加对偶对** | $(0.20,\ 0.80)$ | $(0.20,\ 0.80)$ | **`+0.4000`** | **`0.0000`（线性精确抵消）** |

![图 C-2：吸收黑洞转移矩阵与 VRPO 对偶抵消几何](../figures/svg/svg_ch23_ctmc_vrpo.svg)

![图 C-3：VRPO 琴生凸碗膨胀机理与互补对偶配对降方差几何](../figures/svg/svg_ch17_vrpo_jensen_antithetic.svg)

**双图导读**：图 C-2 展示反幂等生成元与对偶对称相消；图 C-3 直观刻画琴生凸碗弦高如何随方差线性塌缩。

此外，在并行解蔽集合 $\mathcal{U}$ 上，真实联合后验到真实边际乘积的 KL 精确等于条件总相关：

$$D_{\mathrm{KL}}\!\left(p(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) \,\Big\|\, \prod_{i\in\mathcal{U}} p(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right) = \sum_{i\in\mathcal{U}} H(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) - H(\mathbf{x}_{0,\mathcal{U}}\mid \mathbf{x}_{\tau_{\mathrm{mask}}}) = \mathcal{I}\!\left(\mathbf{x}_{0,\mathcal{U}} \mid \mathbf{x}_{\tau_{\mathrm{mask}}}\right) \ge 0 \tag{C-23}$$

式中：$\mathcal{I}(\cdot)$ 为条件总相关，$H(\cdot)$ 为香农熵；$|\mathcal{U}|=1$ 时总相关归零。**VRPO 失效边界**：若 $h(\tau_{\mathrm{rev}})$ 关于中点偶对称（如 $(\tau_{\mathrm{rev}}-0.5)^2$），镜像取值恒等令 $\rho=+1$，方差反倍增为 `2×`，上线须先检实测 $\rho<0$。

<a name="sec-c-2-3"></a>

### C.2.3 定理 C-N6：1D 对称双峰 OT-CFM 边缘速度闭式解与二阶 Heun 误差界

**几何直觉**（承接 [第 35 章 §35.2.1–§35.2.2](35_elective-modern-acoustic-generation.md#sec-35-2-1) 与 `G39`）：每条条件路径 $x_\tau=(1-\tau)x_0+\tau x_1$ 严格笔直，但推理粒子须服从所有路过 $(x,\tau)$ 路径速度的后验加权平均，因而双峰目标必然呈现“路口急弯、后期笔直”的流场结构。

**命题（定理 C-N6）**：设源分布 $x_0\sim\mathcal{N}(0,\sigma_0^2)$，目标为等权对称双峰 $\frac{1}{2}\mathcal{N}(+\mu,\sigma_1^2)+\frac{1}{2}\mathcal{N}(-\mu,\sigma_1^2)$（$\mu>0,\ \sigma_0>0,\ \sigma_1\ge 0$），独立耦合沿 $x_\tau=(1-\tau)x_0+\tau x_1$ 演化。

1. **连续性方程与条件后验速度闭式解**：条件密度 $p_\tau(x\mid x_0,x_1)=\delta(x-x_\tau)$ 满足条件连续性方程，对联合分布积分得满足边缘连续性方程 $\partial_\tau p_\tau+\partial_x(p_\tau u_\tau)=0$ 的 MSE 最优速度 $u_\tau(x)=\mathbb{E}[x_1-x_0\mid x_\tau=x]$。引入隐变量 $s\in\{\pm 1\}$（等先验）：给定 $s$ 时 $(x_\tau, x_1-x_0)$ 联合高斯，分量方差 $\sigma_\tau^2=(1-\tau)^2\sigma_0^2+\tau^2\sigma_1^2$，交叉协方差 $\tau\sigma_1^2-(1-\tau)\sigma_0^2$，单峰条件速度为 $s\mu+\frac{\tau\sigma_1^2-(1-\tau)\sigma_0^2}{\sigma_\tau^2}(x-s\tau\mu)$。由贝叶斯公式算得后验比 $\frac{P(s=+1\mid x)}{P(s=-1\mid x)}=\exp(\frac{2\tau\mu x}{\sigma_\tau^2})$，故后验均值 $m_{\mathrm{post}}(x,\tau)=\mu\tanh(\frac{\tau\mu x}{\sigma_\tau^2})$。按后验加权合并得 `G39` 精确闭式与 $\sigma_1=0$ 双狄拉克退化式：

$$\begin{aligned}
u_\tau(x) &= \mathbb{E}\!\left[x_1 - x_0 \mid x_\tau = x\right] = m_{\mathrm{post}}(x, \tau) + \frac{\tau \sigma_1^2 - (1 - \tau)\sigma_0^2}{\sigma_\tau^2}\Bigl(x - \tau\, m_{\mathrm{post}}(x, \tau)\Bigr), \\
m_{\mathrm{post}}(x, \tau) &= \mu \tanh\!\left(\frac{\tau \mu x}{\sigma_\tau^2}\right), \qquad \sigma_\tau^2 = (1 - \tau)^2 \sigma_0^2 + \tau^2 \sigma_1^2, \qquad
u_\tau(x)\big|_{\sigma_1 = 0} = \frac{\mu \tanh\!\left(\frac{\tau \mu x}{(1 - \tau)^2 \sigma_0^2}\right) - x}{1 - \tau}.
\end{aligned} \tag{C-24}$$

式中：$m_{\mathrm{post}}(x,\tau)$ 为目标峰值后验均值，$\sigma_\tau^2$ 为分量边际方差；当 $\sigma_1=0$ 时分母简化为 $(1-\tau)^2\sigma_0^2$ 并导出末式。

2. **奇对称性与 $\tau=0,x=0 \Rightarrow u_0(0)=0$ 证毕**：由 $\tanh(-a)=-\tanh(a)$ 得 $m_{\mathrm{post}}(-x,\tau)=-m_{\mathrm{post}}(x,\tau)$，代入式 `(C-24)` 导出全局奇对称性；在 $\tau=0, x=0$ 处 $\sigma_0^2>0$ 且 $\tanh(0)=0$，两项同步归零：

$$u_\tau(-x) = -u_\tau(x), \qquad u_0(0) = \mu\tanh(0) + \frac{-\sigma_0^2}{\sigma_0^2}\bigl(0 - 0\bigr) = \mathbf{0} \tag{C-25}$$

式中：原点处左右双峰拉力精确抵消（`G39` 实测 `u0_at_zero = 0.0`），微偏后 $\tanh$ 陡然饱和制造早期急弯。

3. **显式 Euler $O(h)$ 与二阶 Heun $O(h^2)$ 局部及全局截断误差界**：对 $x'(\tau)=f(\tau,x)$（$f\in C^3$，Lipschitz 常数 $L_f$）在步长 $h=\Delta\tau$ 处展开真解 $x(\tau_k+h)=x(\tau_k)+hf+\frac{h^2}{2}(f_\tau+f_x f)+\frac{h^3}{6}(f_{\tau\tau}+2f_{\tau x}f+f_{xx}f^2+f_x f_\tau+f_x^2 f)+O(h^4)$。显式 Euler $x_{k+1}^{\mathrm{Eu}}=x_k+hf(\tau_k,x_k)$ 仅消去一次项，由离散 Grönwall 不等式得一阶全局界：

$$e_{k+1}^{\mathrm{Eu}} = \frac{h^2}{2}\,x''(\tau_k) + O(h^3) = O(h^2), \qquad \bigl|x(1) - x_N^{\mathrm{Eu}}\bigr| \le \frac{e^{L_f} - 1}{L_f}\cdot\frac{M_2}{2}\,h = O(h) \tag{C-26}$$

式中：$M_2=\sup_{\tau\in[0,1]}|x''(\tau)|$ 为轨迹曲率上界；早期高曲率区主导了 Euler 误差。

对二阶 Heun $k_1=f(\tau_k,x_k)$、$k_2=f(\tau_k+h,x_k+hk_1)$、$x_{k+1}^{\mathrm{Heun}}=x_k+\frac{h}{2}(k_1+k_2)$，将 $k_2$ 作二元二阶泰勒展开 $k_2=f+h(f_\tau+f_x f)+\frac{h^2}{2}(f_{\tau\tau}+2f_{\tau x}f+f_{xx}f^2)+O(h^3)$ 代入步进式，一次与二次项与真解逐项抵消，仅剩三阶余项：

$$\begin{aligned}
e_{k+1}^{\mathrm{Heun}} &= h^3\left(\frac{1}{6}\,f_x(f_\tau + f_x f) - \frac{1}{12}\bigl(f_{\tau\tau} + 2 f_{\tau x} f + f_{xx} f^2\bigr)\right) + O(h^4) = O(h^3), \\
\bigl|x(1) - x_N^{\mathrm{Heun}}\bigr| &\le \frac{e^{\tilde{L}_f} - 1}{\tilde{L}_f}\,C_{\mathrm{Heun}}\,h^2 = O(h^2).
\end{aligned} \tag{C-27}$$

式中：$\tilde{L}_f=L_f(1+\frac{h}{2}L_f)$ 为 Heun 增量 Lipschitz 常数，$C_{\mathrm{Heun}}$ 由三阶偏导上界决定。**手算与 `G39` 对拍**：在 $x'(\tau)=2\tau,\ x(0)=0$ 上走 1 步，因 $x'''\equiv 0$ 故 Heun 误差精确为 **`0.0`**（Euler 误差 `1.0`）；在 `G39` 双峰 $\mu=8,\sigma_0=1,\sigma_1=0.5$ 等 NFE 基准下，4/8/16 NFE 时 Heun MAE 分别为 `0.350 / 0.221 / 0.081`，较 Euler（`0.887 / 0.430 / 0.207`）领先 **`1.94×～2.54×`**。

![图 31：不同向量场与少步蒸馏的 ODE 步数—误差收敛曲线及去 CFG 蒸馏延迟压缩](../figures/fig31_ch06_otcfm_nfe_tradeoff.png)

**读图 31**：左栏验证一阶 Euler 与二阶 Heun 对数收敛斜率分野，与式 `(C-26)`～`(C-27)` 吻合。**失效边界**：$\sigma_1\to 0$ 且 $\tau\to 1^-$ 时分母 $1-\tau\to 0$ 令刚性 Lipschitz 常数发散，工程须留 $\sigma_{\min}\approx 10^{-4}$ 并用 Sway Sampling 加密早期分叉区。

---

<a name="sec-c-3"></a>

## C.3 全模态主干位置编码、线性状态空间与正交安全转向三大新定理

本节承接 [第 12 章](12_omni-backbone-tmrope-deltanet.md) 与 [第 16 章](16_mechanistic-interp-audiosae-steer.md)，完成新增**定理 C-N1**、**定理 C-N2** 与**定理 C-N5** 的零跳步证明。

<a name="sec-c-3-1"></a>

### C.3.1 定理 C-N1：3D 交错 TMRoPE 相位非混叠最大时长界

**物理直觉**（承接 [第 12 章 §12.3.2–§12.3.3](12_omni-backbone-tmrope-deltanet.md#sec-12-3-2) 与 `G19`）：三维旋转位置编码将单头 $d_k=128$ 拆为 64 对二维复旋转通道（$j\in\{0,\dots,63\}$），并按互斥划分 $\mathcal{J}_T\sqcup\mathcal{J}_H\sqcup\mathcal{J}_W=\{0,\dots,63\}$ 分配给时间轴 $t_{\mathrm{clk}}$ 与图像高宽轴 $(h_{\mathrm{pos}}, w_{\mathrm{pos}})$。

**命题（定理 C-N1）**：设 $d_k=128$、基频 $\theta_{\mathrm{base}}>1$、单步物理时钟跨度 $\Delta t_{\mathrm{tick}}>0$，通道角频率 $\omega_j=\theta_{\mathrm{base}}^{-2j/d_k}$，旋转算子为分块对角阵 $\mathbf{R}_{\mathrm{3D}}(\mathbf{p})=\operatorname{blkdiag}_{j}(\mathbf{R}_2(p_{a(j)}\omega_j))$。

1. **相位非混叠最大物理时长界**：第 $j$ 对通道相角差 $\Delta m\cdot\omega_j$ 首次满圈 $2\pi$ 对应的步数周期 $\Lambda_j$ 与物理波长 $\lambda_j^{\mathrm{sec}}$ 为：

$$\omega_j = \theta_{\mathrm{base}}^{-2j/d_k}, \qquad \Lambda_j = \frac{2\pi}{\omega_j} = 2\pi\,\theta_{\mathrm{base}}^{2j/d_k}, \qquad \lambda_j^{\mathrm{sec}} = \Lambda_j\,\Delta t_{\mathrm{tick}} = 2\pi\,\theta_{\mathrm{base}}^{2j/d_k}\,\Delta t_{\mathrm{tick}} \tag{C-28}$$

式中：$\lambda_j^{\mathrm{sec}}$ 随 $j$ 严格指数增长。在跨模态音画同步中，视频帧的 $(h_{\mathrm{pos}},w_{\mathrm{pos}})$ 锁死为空间行列号，仅 $\mathcal{J}_T$ 承担相对时间分辨；一旦跨度超过最慢通道 $j_{\max}=\max\mathcal{J}_T$ 的周期 $\lambda_{j_{\max}}^{\mathrm{sec}}$，$\mathcal{J}_T$ 内全部通道均已满圈卷绕，相位发生不可唯一分辨的低频混叠。

2. **`6.40 s` 截断混叠 vs `108.19–112.52 h` 交错拉长证明**：锁定生产基频 $\theta_{\mathrm{base}}=10^6$ 与 $d_k=128$。连续分块 `[16, 24, 24]`（Qwen2.5-Omni，`arXiv:2503.20215`）将时间通道锁在高频段 $\mathcal{J}_T^{\mathrm{contig}}=\{0,\dots,15\}$（$j_{\max}=15$），在 `25 Hz`（$\Delta t_{\mathrm{tick}}=0.04\ \mathrm{s}$）下被截断于 `6.40 s`；交错发牌 `[24, 20, 20]`（Qwen3-Omni）设 $\mathcal{J}_T^{\mathrm{inter}}=\{3m\}_{m=0}^{19}\cup\{60,61,62,63\}$ 将最慢通道拉至 $j_{\max}=63$，分别在 `13/s` 与 `12.5 Hz` 下给出：

$$\begin{aligned}
\lambda_{\max}^{\mathrm{contig}} &= 2\pi\cdot (10^6)^{15/64}\cdot 0.04 \approx 160.1140 \times 0.04 = \mathbf{6.4046\ \mathrm{s}}, \\
\Lambda_{63} &= 2\pi\cdot (10^6)^{63/64} \approx 5{,}063{,}255.79\ \text{steps}, \\
\lambda_{\max}^{\mathrm{inter}}(13\ \mathrm{Hz}) &= \frac{\Lambda_{63}}{13 \times 3600} \approx \mathbf{108.1892\ \mathrm{h}}, \qquad
\lambda_{\max}^{\mathrm{inter}}(12.5\ \mathrm{Hz}) = \frac{\Lambda_{63}\cdot 0.08}{3600} \approx \mathbf{112.5168\ \mathrm{h}}, \\
\frac{\lambda_{\max}^{\mathrm{inter}}}{\lambda_{\max}^{\mathrm{contig}}} &= 10^{4.5}\,\frac{\Delta t_{\mathrm{tick}}^{\mathrm{inter}}}{0.04} \approx \mathbf{6.08\times 10^4\times}\ (13\ \mathrm{Hz})\ \text{to}\ \mathbf{6.32\times 10^4\times}\ (12.5\ \mathrm{Hz}).
\end{aligned} \tag{C-29}$$

式中：仅通道交错重排（同 `25 Hz` 刻度）即可靠 $10^{4.5}\approx 31{,}622.8\times$ 因子将周期拉长至 `56.2584 h`，叠加 `13/s` 与 `12.5 Hz` 刻度后精准落在 **`108.19–112.52 h`**，与 `G19` 输出完全一致。

3. **正交平移不变性、纯音频 1D 精确退化与多轮单射起跳**：由 $\mathbf{R}_2(\alpha)^\top\mathbf{R}_2(\beta)=\mathbf{R}_2(\beta-\alpha)$ 展开内积，并取历史三轴最大坐标加一作为新一轮起跳偏置 $t_0^{(r+1)}$：

$$\begin{aligned}
\mathbf{R}_{\mathrm{3D}}(\mathbf{p})^\top \mathbf{R}_{\mathrm{3D}}(\mathbf{p}) &= \mathbf{I}_{d_k}, \qquad
\bigl\langle \mathbf{R}_{\mathrm{3D}}(\mathbf{p}_q + \boldsymbol{\delta})\mathbf{q},\; \mathbf{R}_{\mathrm{3D}}(\mathbf{p}_k + \boldsymbol{\delta})\mathbf{k} \bigr\rangle
= \bigl\langle \mathbf{q},\; \mathbf{R}_{\mathrm{3D}}(\mathbf{p}_k - \mathbf{p}_q)\mathbf{k} \bigr\rangle, \\
t_0^{(r+1)} &= 1 + \max_{(t_{\mathrm{clk}}, h_{\mathrm{pos}}, w_{\mathrm{pos}}) \in \mathcal{P}^{(r)}} \max\bigl(t_{\mathrm{clk}},\; h_{\mathrm{pos}},\; w_{\mathrm{pos}}\bigr).
\end{aligned} \tag{C-30}$$

式中：纯音频取对角坐标 $(t_{\mathrm{clk}},t_{\mathrm{clk}},t_{\mathrm{clk}})$ 时三轴索引合并覆盖全 64 通道，严格退化为满容量 1D RoPE（`G19` 退化误差精确为 `0.0`，正交误差 `2.22e-16`，平移误差 `5.33e-15`）；故 `6.40 s` 仅限制跨模态视听对齐，不限制纯音频。**失效边界**：超长流在 FP16 下计算 $t_{\mathrm{clk}}\cdot\omega_j$ 会因三角取模舍入漂移，位置旋转算子须全程保持 FP32。

![图 C-4：3D 交错 TMRoPE 通道分配、6.40 秒截断与 112.52 小时波长谱对照](../figures/svg/svg_v3_v2_05_tmrope_3d_interleaved.svg)

**读图 C-4**：连续分块把时间轴锁在高频前端（`6.40 s`），交错发牌将时间通道延伸至 `j = 63`（`108.19～112.52 h`），同时为图像空间网格保留充裕波长。

<a name="sec-c-3-2"></a>

### C.3.2 定理 C-N2：Gated DeltaNet 广义 Householder 稳定谱界与 WY 块并行等价性

**线性代数直觉**（承接 [第 12 章 §12.5](12_omni-backbone-tmrope-deltanet.md#sec-12-5) 与 `G21`）：Gated DeltaNet（`arXiv:2412.06464`）将定长状态 $\mathbf{S}_t\in\mathbb{R}^{d_v\times d_k}$ 视作固定容量关联白板，每步施加全局衰减 $\alpha_t$ 并沿键 $\mathbf{k}_t$ 以步长 $\beta_t$ 定向擦写，须严格证明其单步谱稳定界与任意块长下的 WY 块并行代数恒等性。

**命题（定理 C-N2）**：考察步级更新 $\mathbf{S}_t = \alpha_t\mathbf{S}_{t-1}(\mathbf{I}_{d_k}-\beta_t\mathbf{k}_t\mathbf{k}_t^\top)+\beta_t\mathbf{v}_t\mathbf{k}_t^\top$，记右乘状态算子 $\mathbf{M}_t = \alpha_t(\mathbf{I}_{d_k}-\beta_t\mathbf{k}_t\mathbf{k}_t^\top)$（$\mathbf{k}_t\ne\mathbf{0}$）。

1. **广义 Householder 谱分解与谱范数稳定界**：实对称阵 $\mathbf{M}_t$ 的谱范数等于最大特征值绝对值。沿正交直和 $\operatorname{span}\{\mathbf{k}_t\}\oplus\operatorname{span}\{\mathbf{k}_t\}^\perp$ 检验特征向量：

$$\mathbf{M}_t \mathbf{k}_t = \alpha_t\bigl(1 - \beta_t \|\mathbf{k}_t\|_2^2\bigr)\,\mathbf{k}_t, \qquad \mathbf{M}_t \mathbf{u}_\perp = \alpha_t\,\mathbf{u}_\perp \quad (\forall \mathbf{u}_\perp \perp \mathbf{k}_t) \tag{C-31}$$

式中：$\mathbf{M}_t$ 具有 $(d_k-1)$ 重特征值 $\alpha_t$ 与单重特征值 $\alpha_t(1-\beta_t\|\mathbf{k}_t\|_2^2)$。在 $\alpha_t>0$ 且键向量经 $L_2$ 单位化（$\|\mathbf{k}_t\|_2=1$）后，工程单步收缩满足严格充要条件：

$$\bigl\|\mathbf{M}_t\bigr\|_2 = \alpha_t \max\!\bigl(1,\; \lvert 1 - \beta_t\rvert\bigr) \le \alpha_t \le 1 \iff \alpha_t \in (0, 1] \land \beta_t \in [0, 2] \tag{C-32}$$

式中：若仅要求 $\|\mathbf{M}_t\|_2 \le 1$，则对给定 $\alpha_t\in(0,1]$ 的逐点精确边界为 $\beta_t\in[1-1/\alpha_t,\; 1+1/\alpha_t]$；而式 `(C-32)` 对所有 $\alpha_t\in(0,1]$ 统一锁定 $\beta_t\in[0,2]$，恒保 $\|\mathbf{M}_t\|_2\le\alpha_t\le 1$，同时正交键满足 $\mathbf{S}_t\mathbf{k}_\perp=\alpha_t\mathbf{S}_{t-1}\mathbf{k}_\perp$ 零串音。退化自检：$\beta_t=1$ 时旧值 100% 擦除；$\beta_t=2$ 时退化为经典 Householder 镜像反射阵（$\lambda_\parallel=-\alpha_t$）；未归一化若令 $\beta_t\|\mathbf{k}_t\|_2^2 > 1+1/\alpha_t$（如 $\alpha_t=1,\beta_t=1.5,\|\mathbf{k}_t\|_2=2\Rightarrow \lambda_\parallel=-5$）将触发指数发散。

2. **任意块长 $c$ 的块级 WY 表示与步级递推代数恒等（数学归纳证明）**：在块长 $c$ 内（$t=1,\dots,c$，块初 $\mathbf{S}_0=\mathbf{S}_{\mathrm{start}}$），定义累积衰减 $\gamma_t=\prod_{j=1}^t\alpha_j>0$（$\gamma_0=1$）与净写入向量 $\mathbf{u}_t^{\mathrm{eff}}=\beta_t(\mathbf{v}_t-\alpha_t\mathbf{S}_{t-1}\mathbf{k}_t)$，则 $\mathbf{S}_t=\alpha_t\mathbf{S}_{t-1}+\mathbf{u}_t^{\mathrm{eff}}\mathbf{k}_t^\top$。

**数学归纳验证展开式**：对 $t=0$，空和为零且 $\gamma_0=1$，基例 $\mathbf{S}_0=\mathbf{S}_0$ 直接成立。假定 $t-1$ 步满足 $\mathbf{S}_{t-1}=\gamma_{t-1}\mathbf{S}_0+\sum_{j=1}^{t-1}\frac{\gamma_{t-1}}{\gamma_j}\mathbf{u}_j^{\mathrm{eff}}\mathbf{k}_j^\top$，代入 $t$ 步递推并利用 $\alpha_t\gamma_{t-1}=\gamma_t$ 合并，得出全块展开恒等式；再将其右乘 $\alpha_t\mathbf{k}_t$ 代入 $\mathbf{u}_t^{\mathrm{eff}}$ 定义并移项，整理为单位下三角线性系统：

$$\begin{aligned}
\mathbf{S}_t &= \gamma_t\mathbf{S}_0 + \sum_{j=1}^{t}\frac{\gamma_t}{\gamma_j}\,\mathbf{u}_j^{\mathrm{eff}}\mathbf{k}_j^\top, \qquad
\mathbf{u}_t^{\mathrm{eff}} + \sum_{j=1}^{t-1}\beta_t\,\frac{\gamma_t}{\gamma_j}\,(\mathbf{k}_j^\top\mathbf{k}_t)\,\mathbf{u}_j^{\mathrm{eff}} = \beta_t\mathbf{v}_t - \beta_t\gamma_t\,\mathbf{S}_0\mathbf{k}_t, \\
A_{t,j} &= \delta_{t,j} + \mathbb{I}[j < t]\,\beta_t\,\frac{\gamma_t}{\gamma_j}\,(\mathbf{k}_j^\top\mathbf{k}_t), \qquad
\mathbf{A}\,\mathbf{U}_{\mathrm{eff}} = \operatorname{diag}(\boldsymbol{\beta})\mathbf{V} - \operatorname{diag}(\boldsymbol{\beta}\odot\boldsymbol{\gamma})\mathbf{K}\mathbf{S}_0^\top.
\end{aligned} \tag{C-33}$$

式中：$\mathbf{A}\in\mathbb{R}^{c\times c}$ 对角线全为 `1`（$\det\mathbf{A}\equiv 1$，无条件可逆），$\mathbf{K}\in\mathbb{R}^{c\times d_k}$ 与 $\mathbf{V}\in\mathbb{R}^{c\times d_v}$ 为块内键值阵。

进一步引入块查询阵 $\mathbf{Q}\in\mathbb{R}^{c\times d_k}$（第 $t$ 行为查询 $\mathbf{q}_t^\top$），记步级读出为 $\mathbf{o}_t=\mathbf{S}_t\mathbf{q}_t$ 并按行堆叠为 $\mathbf{O}\in\mathbb{R}^{c\times d_v}$。左乘 $\mathbf{A}^{-1}$ 定义与 $\mathbf{S}_0$ 无关的纯块内 WY 因子 $\mathbf{W}=\mathbf{A}^{-1}\operatorname{diag}(\boldsymbol{\beta}\odot\boldsymbol{\gamma})\mathbf{K}$ 与 $\mathbf{U}=\mathbf{A}^{-1}\operatorname{diag}(\boldsymbol{\beta})\mathbf{V}$，解出 $\mathbf{U}_{\mathrm{eff}}=\mathbf{U}-\mathbf{W}\mathbf{S}_0^\top$ 并拼装块并行输出 $\mathbf{O}$ 与块尾状态 $\mathbf{S}_{\mathrm{end}}$：

$$\begin{aligned}
\mathbf{U}_{\mathrm{eff}} &= \mathbf{U} - \mathbf{W}\mathbf{S}_{\mathrm{start}}^\top, \qquad
\mathbf{O} = \operatorname{diag}(\boldsymbol{\gamma})\mathbf{Q}\mathbf{S}_{\mathrm{start}}^\top + \bigl(\mathbf{M}_{\mathrm{dec}} \odot (\mathbf{Q}\mathbf{K}^\top)\bigr)\mathbf{U}_{\mathrm{eff}}, \\
\mathbf{S}_{\mathrm{end}} &= \gamma_c\,\mathbf{S}_{\mathrm{start}} + \Bigl(\operatorname{diag}\!\bigl(\gamma_c / \boldsymbol{\gamma}\bigr)\mathbf{U}_{\mathrm{eff}}\Bigr)^\top \mathbf{K}.
\end{aligned} \tag{C-34}$$

式中：$\mathbf{M}_{\mathrm{dec}}$ 为下三角衰减掩码（$j\le t$ 取 $\gamma_t/\gamma_j$，其余为 `0`），全过程无近似，块并行与步级递推代数严格恒等。**手算与 `G21` 对拍**：斜向单位键 $\mathbf{S}_0=[10,0],\ \mathbf{k}=[0.6,0.8]^\top,\ v=10,\ \alpha=\beta=1$ 得 $\mathbf{S}_1=[12.4,3.2]$ 且回读 $\mathbf{S}_1\mathbf{k}=10.0$；`G21` 交叉比对输出最大误差 **`1.33e-15`**、终态最大误差 **`2.22e-16`**。

![图 C-5：Gated DeltaNet 定长白板原地覆写与 3:1 混合层叠拓扑](../figures/svg/svg_ch06_gated_deltanet.svg)

**读图 C-5**：单层内经 WY 因子化作 GEMM 矩阵乘，层间按 `3:1` 穿插全精度 GQA 弥补 $d_k$ 维正交容量天花板。**失效边界**：$\gamma_t\to 0^+$ 时直接作商 $\gamma_t/\gamma_j$ 易下溢，须在对数空间累加 $\ln\gamma_t=\sum_{j=1}^t\ln\alpha_j$ 并以 $\exp(\ln\gamma_t-\ln\gamma_j)$ 计算。

<a name="sec-c-3-3"></a>

### C.3.3 定理 C-N5：SARSteer SVD 正交投影零良性漂移充要条件

**几何直觉**（承接 [第 16 章 §16.4.2](16_mechanistic-interp-audiosae-steer.md#sec-16-4-2) 与 `G23`）：正常紧急与日常语音激活张成的是一片 $r$ 维良性子空间 $\mathcal{S}_{\mathrm{safe}}=\operatorname{col}(\mathbf{Q}_{\mathrm{safe}})\subset\mathbb{R}^d$。SARSteer（`arXiv:2510.17633`）以经济 SVD 抽出正交基并沿正交补投射拒答向量，使转向对安全子空间一阶与二阶统计量零扰动。

**命题（定理 C-N5）**：对良性校准激活阵 $\mathbf{H}_{\mathrm{safe}}\in\mathbb{R}^{N_{\mathrm{safe}}\times d}$ 作经济 SVD 得 $\mathbf{H}_{\mathrm{safe}}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$，取累计方差达 $\rho_{\mathrm{var}}$（如 `95%`）的前 $r$ 个右奇异向量组成 $\mathbf{Q}_{\mathrm{safe}}=\mathbf{V}_{:,1:r}\in\mathbb{R}^{d\times r}$（$\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{Q}_{\mathrm{safe}}=\mathbf{I}_r$），定义正交补投影阵 $\mathbf{P}_\perp$：

$$\mathbf{P}_\perp = \mathbf{I}_d - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top, \qquad \mathbf{P}_\perp^\top = \mathbf{P}_\perp = \mathbf{P}_\perp^2, \qquad \mathbf{P}_\perp \mathbf{Q}_{\mathrm{safe}} = \mathbf{0} \tag{C-35}$$

式中：$\mathbf{P}_\perp$ 对称幂等，值域为 $\operatorname{Im}(\mathbf{P}_\perp)=\ker(\mathbf{Q}_{\mathrm{safe}}^\top)=\mathcal{S}_{\mathrm{safe}}^\perp$，秩为 $d-r$。对任意 $\eta\ne 0$ 与 $\mathbf{v}\in\mathbb{R}^d$ 执行前向转向 $\mathbf{h}'=\mathbf{h}+\eta\mathbf{v}$。

1. **一阶坐标与二阶能量投影零良性漂移充要条件**：定义一阶投影坐标 $\mathbf{z}(\mathbf{h})=\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{h}$ 与二阶能量/协方差投影 $\mathbf{C}(\mathbf{h})=\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{h}\mathbf{h}^\top\mathbf{Q}_{\mathrm{safe}}$，展开差值：

$$\begin{aligned}
\mathbf{z}(\mathbf{h}') - \mathbf{z}(\mathbf{h}) &= \eta\,\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}, \\
\mathbf{C}(\mathbf{h}') - \mathbf{C}(\mathbf{h}) &= \eta\bigl(\mathbf{z}(\mathbf{h})(\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v})^\top + (\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v})\mathbf{z}(\mathbf{h})^\top\bigr) + \eta^2\,(\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v})(\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v})^\top, \\
\forall \mathbf{h}\in\mathbb{R}^d,\ \forall\eta\ne 0:\quad & \mathbf{z}(\mathbf{h}') = \mathbf{z}(\mathbf{h}) \ \land\ \mathbf{C}(\mathbf{h}') = \mathbf{C}(\mathbf{h}) \iff \mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v} = \mathbf{0} \iff \mathbf{v} \in \operatorname{Im}(\mathbf{P}_\perp).
\end{aligned} \tag{C-36}$$

式中：充分性由 $\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}=\mathbf{0}$ 使一阶与二阶项同步归零直接成立；必要性令 $\mathbf{z}(\mathbf{h}')=\mathbf{z}(\mathbf{h})$（或 $\mathbf{h}=\mathbf{0}$ 处检二阶迹 $\eta^2\|\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}\|_2^2=0$），在 $\eta\ne 0$ 下唯一推出 $\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}=\mathbf{0}$，等价于 $\mathbf{v}=\mathbf{P}_\perp\mathbf{v}$。

2. **拉格朗日最优单位转向方向唯一性**：在零漂移单位集合 $\{\mathbf{v} : \mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}=\mathbf{0},\ \|\mathbf{v}\|_2=1\}$ 中最大化余弦保真度 $\mathbf{v}^\top\mathbf{v}_{\mathrm{ref}}$。对 $\mathscr{L}=\mathbf{v}^\top\mathbf{v}_{\mathrm{ref}}-\boldsymbol{\mu}^\top\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}-\frac{\nu}{2}(\mathbf{v}^\top\mathbf{v}-1)$ 求导置零得 $\nu\mathbf{v}=\mathbf{v}_{\mathrm{ref}}-\mathbf{Q}_{\mathrm{safe}}\boldsymbol{\mu}$，左乘 $\mathbf{Q}_{\mathrm{safe}}^\top$ 解出 $\boldsymbol{\mu}=\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}_{\mathrm{ref}}$，结合单位化与 $\nu>0$ 得出唯一全局极大解：

$$\mathbf{v}_\perp = \frac{\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}}{\|\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}\|_2}, \qquad \mathbf{v}_\perp^\top \mathbf{v}_{\mathrm{ref}} = \|\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}\|_2 > 0 \tag{C-37}$$

式中：当且仅当 $\mathbf{v}_{\mathrm{ref}}\notin\mathcal{S}_{\mathrm{safe}}$（即 $\mathbf{P}_\perp\mathbf{v}_{\mathrm{ref}}\ne\mathbf{0}$）时，唯一零漂移最优方向存在。

3. **秩退化边界与夹角正弦条件数界**：记 $\mathbf{v}_{\mathrm{ref}}$ 与 $\mathcal{S}_{\mathrm{safe}}$ 主夹角为 $\theta_{\mathrm{sub}}\in[0,\pi/2]$，保留范数比恰为 $\sin\theta_{\mathrm{sub}}=\|\mathbf{P}_\perp\mathbf{v}_{\mathrm{ref}}\|_2/\|\mathbf{v}_{\mathrm{ref}}\|_2$。对单位化映射求一阶微扰界（校准采样扰动 $\boldsymbol{\delta}_v$）：

$$\operatorname{rank}(\mathbf{P}_\perp) = d - r, \qquad \bigl\|\Delta\mathbf{v}_\perp\bigr\|_2 \le \frac{2\,\|\mathbf{P}_\perp \boldsymbol{\delta}_v\|_2}{\|\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}\|_2} \le \frac{2}{\sin\theta_{\mathrm{sub}}}\cdot\frac{\|\boldsymbol{\delta}_v\|_2}{\|\mathbf{v}_{\mathrm{ref}}\|_2} \tag{C-38}$$

式中：当 $r=d$ 时 $\mathbf{P}_\perp=\mathbf{0}$，零漂移解空间塌缩为 $\{\mathbf{0}\}$；当 $r=0$ 时 $\mathbf{P}_\perp=\mathbf{I}_d$ 退化为朴素无保护转向；若 $\sin\theta_{\mathrm{sub}}<0.1$，单位化将微扰放大逾 `20×` 且几乎抹除安全拦截力。**手算与 `G23` 复现**：取 $\mathbf{Q}_{\mathrm{safe}}=[1,0,0]^\top,\ \mathbf{v}_{\mathrm{ref}}=[0.8,0.6,0]^\top$ 得 $\sin\theta_{\mathrm{sub}}=0.6,\ \mathbf{v}_\perp=[0,1,0]^\top$；`G23` 高维算例（$d=64,r=12$）实测正交误差 `4.56e-17`、良性漂移 `4.97e-16`。

![图 C-6：AudioSAE 与 SARSteer 正交安全转向四步免重训前向 Hook 手术闭环](../figures/svg/svg_v3_v2_10_audiosae_sarsteer_4steps.svg)

**读图 C-6**：从探针初筛、因果修补定层、SVD 提取 $\mathbf{Q}_{\mathrm{safe}}$ 到前向 Hook 注入 $\mathbf{v}_\perp$ 并过四维双向回归门禁。**失效边界**：若实测 $\sin\theta_{\mathrm{sub}}<0.1$，说明目标层尚未线性解耦良性紧急语气与恶意意图，须换至更高层因果枢纽或收紧秩 $r$。

---

<a name="sec-c-4"></a>

## C.4 InfoNCE 互信息下界、PSD 安全 FAD、`SIM-r` 共偏与 Bradley–Terry Elo

本节承接 [第 23 章](23_data-pipelines-omni-pretraining.md)、[第 31 章](31_eval-principles-anti-shortcuts.md)、[第 34 章](34_benchmarks-tracks-6-7-hardcases.md) 与 [第 36 章](36_elective-music-sfx-av-separation.md)，覆盖对比互信息下界、半正定最优传输 FAD、`SIM-r` 共偏与 BT/Elo 渐近方差及双序去偏。

<a name="sec-c-4-1"></a>

### C.4.1 InfoNCE 对数天花板、PSD 安全 FAD 与有限样本正偏方向

跨模态对比损失以 `1` 正例配 $K-1$ 独立负例定义：$\mathcal{L}_{\mathrm{InfoNCE}}(f;K)=-\mathbb{E}[\ln\frac{e^{f(a,t_1)}}{\sum_{m=1}^K e^{f(a,t_m)}}]$。在均匀先验下贝叶斯后验对应密度比 $e^{f^*(a,t)}\propto\frac{p(a,t)}{p(a)p(t)}$。取联合分布 $P=p(a,t_1)\prod_{j=2}^K p(t_j)$、解耦分布 $Q=p(a)\prod_{m=1}^K p(t_m)$ 与 $g=\ln\frac{Ke^{f(a,t_1)}}{\sum_m e^{f(a,t_m)}}$，由可交换性得 $\mathbb{E}_Q[e^g]=1$，套用 Donsker–Varadhan 变分界导出受 $\ln K$ 封顶的互信息下界：

$$P(\text{pos}=1 \mid a, t_{1:K}) = \frac{p(t_1\mid a)/p(t_1)}{\sum_{m=1}^K p(t_m\mid a)/p(t_m)}, \qquad \ln K - \mathcal{L}_{\mathrm{InfoNCE}}(f; K) = \mathbb{E}_{P}[g] - \ln\mathbb{E}_{Q}[e^{g}] \le D_{\mathrm{KL}}(P \,\|\, Q) = I(A; T) \tag{C-39}$$

式中：$K$ 为批内候选总数，$I(A;T)$ 为音文互信息。在 `verify_gate3.py` 二维高斯例（$\rho=0.85$，真互信息 `1.2819 nats`）上，下界随 $K=4, 16, 64$ 单调逼近 `0.7629 / 1.1210 / 1.2513`；独立情形仅最优下界为零（取 $f(a,t)=t, K=2$ 时为 `-0.0601`）。

对 CLAP 单位嵌入 $\mathbf{u}_a,\mathbf{v}_{t_j}$ 与对比温度 $T_{\mathrm{nce}}$，损失梯度呈清晰几何拉推力：

$$\frac{\partial \mathcal{L}_{\mathrm{InfoNCE}}}{\partial \mathbf{u}_a} = \frac{1}{T_{\mathrm{nce}}}\!\left(\sum_{j=1}^{K} p_{1j}\,\mathbf{v}_{t_j} - \mathbf{v}_{t_1}\right) \tag{C-40}$$

式中：$p_{1j}$ 为批内 Softmax 匹配概率，拉近正例 $\mathbf{v}_{t_1}$ 并按概率推开负例。

<details data-pdf-mode="open-compact"><summary>前置推导：高斯 2-Wasserstein 最优传输、舒尔补与冯·诺依曼迹上界（式 C-41）</summary>

对 $d$ 维高斯 $P_r=\mathcal{N}(\boldsymbol{\mu}_r,\boldsymbol{\Sigma}_r)$ 与 $P_g=\mathcal{N}(\boldsymbol{\mu}_g,\boldsymbol{\Sigma}_g)$ 中心化展开 2-Wasserstein 平方距离，记交叉协方差 $\mathbf{C}=\mathbb{E}[\tilde{\mathbf{x}}\tilde{\mathbf{y}}^\top]$。由舒尔补约束 $\boldsymbol{\Sigma}_g-\mathbf{C}^\top\boldsymbol{\Sigma}_r^{-1}\mathbf{C}\succeq\mathbf{0}$ 令白化收缩阵 $\mathbf{V}=\boldsymbol{\Sigma}_r^{-1/2}\mathbf{C}\boldsymbol{\Sigma}_g^{-1/2}$（$\|\mathbf{V}\|_2\le 1$），结合 SVD 与冯·诺依曼迹不等式得：

$$\begin{aligned}
W_2^2(P_r, P_g) &= \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r) + \operatorname{Tr}(\boldsymbol{\Sigma}_g) - 2\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C}), \\
\operatorname{Tr}(\mathbf{C}) &= \operatorname{Tr}\!\left(\mathbf{V}\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\right) \le \bigl\|\boldsymbol{\Sigma}_g^{1/2}\boldsymbol{\Sigma}_r^{1/2}\bigr\|_* = \operatorname{Tr}\!\left(\bigl(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\bigr)^{1/2}\right).
\end{aligned} \tag{C-41}$$

式中：$\|\cdot\|_*$ 为核范数；极分解线性映射精确取等，对 $\boldsymbol{\Sigma}+\varepsilon\mathbf{I}$ 取 $\varepsilon\to 0^+$ 延拓至秩亏情形导出式 `(C-42)`。

</details>

在秩亏（$n<d$）或非对易协方差下，直接求非对称积 $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ 的平方根会引入复共轭或负特征值，须改用显式对称化的半正定（PSD）安全形式配 `eigvalsh` 与 $\lambda_k^+=\max(\lambda_k,0)$ 截断：

$$\mathrm{FAD}(P_r, P_g) = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\sum_{k=1}^{d}\sqrt{\lambda_k^+\!\left(\frac{\tilde{\mathbf{M}} + \tilde{\mathbf{M}}^\top}{2}\right)}, \qquad \tilde{\mathbf{M}} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2} \tag{C-42}$$

式中：显式对称化保证实特征谱。**完全平方对角口算**：同均值 $\boldsymbol{\Sigma}_r=\operatorname{diag}(4,1),\ \boldsymbol{\Sigma}_g=\operatorname{diag}(1,4)$ 时 $\tilde{\mathbf{M}}=\operatorname{diag}(4,4)$，得 $\mathrm{FAD}=10-2(2+2)=\mathbf{2}$；`verify_gate3.py` 在 $n=5<d=12$ 秩亏测试中消除负根并输出有限实值 `17.7858`。

独立有限样本（$n_r,n_g\ge 2$）下，均值平方距多出方差正偏，且保真度泛函 $\Phi(\mathbf{X},\mathbf{Y})=\sup_{\mathbf{C}}\operatorname{Tr}(\mathbf{C})$ 联合凹（Uhlmann–Lieb 定理），由琴生不等式合并证毕有限样本系统性正偏 $\mathbb{E}[\widehat{\mathrm{FAD}}]\ge \mathrm{FAD}_\infty$：

$$\mathbb{E}\!\left[\|\hat{\boldsymbol{\mu}}_r - \hat{\boldsymbol{\mu}}_g\|_2^2\right] = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_r)}{n_r} + \frac{\operatorname{Tr}(\boldsymbol{\Sigma}_g)}{n_g}, \qquad \mathbb{E}\!\left[\Phi\!\left(\widehat{\boldsymbol{\Sigma}}_r,\, \widehat{\boldsymbol{\Sigma}}_g\right)\right] \le \Phi(\boldsymbol{\Sigma}_r,\, \boldsymbol{\Sigma}_g) \tag{C-43}$$

式中：$n_r,n_g$ 为样本量，$\widehat{\boldsymbol{\Sigma}}_r,\widehat{\boldsymbol{\Sigma}}_g$ 为无偏样本协方差；各取 2 个标准正态样本时总期望精确为 $3-4/\pi\approx 1.7268>0$。

![图 C-7：InfoNCE lnK 天花板与 PSD 特征值截断几何](../figures/svg/svg_ch23_infonce_psd.svg)

**读图 C-7**：左栏展示 $K=32$ 的 $\ln K\approx 3.47\ \mathrm{nats}$ 天花板；右栏展示秩亏矩阵对称化截断向半正定锥正交投影。

<a name="sec-c-4-2"></a>

### C.4.2 `SIM-r` 声码器共偏有理化推导

有损声码器向所有重建语音注入同方向固定染色分量 $\beta_{\mathrm{col}}\mathbf{c}$ 时，重编码参考音的 `SIM-r` 会凭空获得正内积 $+\beta_{\mathrm{col}}^2$，而对照原声的 `SIM-o` 忠实惩罚音色失真。**二维口算**：正交基 $\{\mathbf{u},\mathbf{c}\}$ 上原始参考 $\mathbf{e}_{\mathrm{ref}}=\mathbf{u}$，重编码与生成均为 $\frac{4}{5}\mathbf{u}+\frac{3}{5}\mathbf{c}$，得 $\mathrm{SIM\text{-}o}=\mathbf{0.8}$ 而 $\mathrm{SIM\text{-}r}=\mathbf{1.0}$。

引入正交新句内容轴 $\mathbf{v}_1$，令 $\tilde{\mathbf{e}}_{\mathrm{resyn}}=\alpha\mathbf{u}+\beta_{\mathrm{col}}\mathbf{c}$、$\tilde{\mathbf{e}}_{\mathrm{gen}}=\gamma\mathbf{u}+\beta_{\mathrm{col}}\mathbf{c}+\eta\mathbf{v}_1$（$\alpha,\gamma>0,\ \beta_{\mathrm{col}},\eta\ge 0$），记 $D_g=\sqrt{\gamma^2+\beta_{\mathrm{col}}^2+\eta^2}$，对差值作分子有理化：

$$\begin{aligned}
\mathrm{SIM\text{-}o} &= \frac{\gamma}{D_g}, \qquad \mathrm{SIM\text{-}r} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,D_g}, \\
D_g\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\bigl(\mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o}\bigr)
&= \beta_{\mathrm{col}}^2\!\left(1 - \frac{\gamma}{\alpha + \sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}\right).
\end{aligned} \tag{C-44}$$

式中：$\alpha,\gamma$ 为参考与生成真实音色权重，$\beta_{\mathrm{col}}$ 为公共染色强度，$\eta$ 为文本内容偏移。推论：① $\beta_{\mathrm{col}}=0$ 时 $\mathrm{SIM\text{-}r}\equiv\mathrm{SIM\text{-}o}$；② $\gamma\le\alpha$ 时恒有 $\mathrm{SIM\text{-}r}>\mathrm{SIM\text{-}o}$；③ 音色归零（$\alpha,\gamma\to 0^+$）时 $\mathrm{SIM\text{-}o}\to 0$ 而 $\mathrm{SIM\text{-}r}\to \beta_{\mathrm{col}}/\sqrt{\beta_{\mathrm{col}}^2+\eta^2}>0$ 引发秩反转。跨模型评测须锁 `SIM-o`。

<a name="sec-c-4-3"></a>

### C.4.3 Bradley–Terry 胜率模型、Elo 渐近方差与双序去偏

在线增量 Elo 随对战录入次序漂移；现代语音竞技场采用顺序无关的 **Bradley–Terry（BT）** 极大似然估计。**两系统口算**：$A$ 胜 30 场、$B$ 胜 10 场，解出 $\beta_A-\beta_B=\ln 3\approx 1.10$，按 $400/\ln 10\approx 173.7$ 换算为 400 分制 Elo 分差约 `191` 分。

记 $w_{ij}$ 为 $i$ 胜 $j$ 场次、$n_{ij}=w_{ij}+w_{ji}$、$p_{ij}=\operatorname{sigmoid}(\beta_i-\beta_j)$、边权 $a_{ij}=n_{ij}p_{ij}(1-p_{ij})\ge 0$。写出对数似然 $\ell(\boldsymbol{\beta})$、驻点条件、拉普拉斯海森阵 $\mathbf{H}_{\mathrm{BT}}=-\mathbf{L}_{\mathrm{BT}}$ 以及零和约束下的渐近协方差：

$$\begin{aligned}
\ell(\boldsymbol{\beta}) &= \sum_{i < j}\Bigl(w_{ij}(\beta_i - \beta_j) - n_{ij}\ln\bigl(1 + e^{\beta_i - \beta_j}\bigr)\Bigr), \qquad
\frac{\partial \ell}{\partial \beta_i} = \sum_{j\ne i}(w_{ij} - n_{ij}p_{ij}) = 0, \\
\mathbf{v}^\top \mathbf{H}_{\mathrm{BT}} \mathbf{v} &= -\mathbf{v}^\top \mathbf{L}_{\mathrm{BT}} \mathbf{v} = -\sum_{i < j} a_{ij}(v_i - v_j)^2 \le 0, \qquad
\operatorname{Cov}_{\mathrm{asym}}(\hat{\boldsymbol{\beta}}) = \mathbf{L}_{\mathrm{BT}}^+.
\end{aligned} \tag{C-45}$$

式中：$\mathbf{L}_{\mathrm{BT}}$ 为带权对比图拉普拉斯矩阵，$\mathbf{L}_{\mathrm{BT}}^+$ 为其 Moore–Penrose 伪逆。当有向对战图强连通并施加零和约束 $\sum_k\beta_k=0$ 后，负对数似然严格凸且有唯一极大似然解 $\hat{\boldsymbol{\beta}}$。

渐近分布满足 $\hat{\boldsymbol{\beta}}-\boldsymbol{\beta}^*\xrightarrow{d}\mathcal{N}(\mathbf{0},\mathbf{L}_{\mathrm{BT}}^+)$，两系统实力差 $\hat{\beta}_i-\hat{\beta}_j$ 的渐近方差为 $(\mathbf{e}_i-\mathbf{e}_j)^\top\mathbf{L}_{\mathrm{BT}}^+(\mathbf{e}_i-\mathbf{e}_j)$（即等效图电阻）；换算至 400 分制 Elo 记为 $R_i=R_0+\frac{400}{\ln 10}\hat{\beta}_i$。

面对先手偏置 $\delta_{\mathrm{pos}}$ 的大模型裁判，强制每对样本正序 $(i,j)$ 与反序 $(j,i)$ 等频评测：令正序胜率为 $p_{i\succ j}^{\mathrm{fwd}}=\operatorname{sigmoid}(\beta_i-\beta_j+\delta_{\mathrm{pos}})$，反序胜率为 $p_{i\succ j}^{\mathrm{rev}}=\operatorname{sigmoid}(\beta_i-\beta_j-\delta_{\mathrm{pos}})$，则正反序对数几率平均精确消去先手偏置：

$$\frac{1}{2}\left(\operatorname{logit} p_{i \succ j}^{\mathrm{fwd}} + \operatorname{logit} p_{i \succ j}^{\mathrm{rev}}\right) = \frac{1}{2}\Bigl[(\beta_i - \beta_j + \delta_{\mathrm{pos}}) + (\beta_i - \beta_j - \delta_{\mathrm{pos}})\Bigr] = \beta_i - \beta_j \tag{C-46}$$

式中：$\operatorname{logit}(p)=\ln\frac{p}{1-p}$ 为对数几率；联合 MLE 将先手偏置独立吸收进 $\delta_{\mathrm{pos}}$。**失效边界**：InfoNCE 受 $\ln K$ 封顶；FAD 依赖单峰高斯假设；BT 模型在非传递循环或 `100%` 全胜完全分离时会失真或发散，须分场景建榜并加弱高斯先验。

---

<a name="sec-c-5"></a>

## C.5 球谐函数、Wigner-D $\mathrm{SO}(3)$ 等变旋转与高阶 HOA

本节承接 [第 37 章](37_elective-spatial-arrays-avatars-embodied.md) 回链，共享三维右手坐标系（正前 $+x$、正左 $+y$、正上 $+z$；方位角 $\phi$ 左正、仰角 $\theta_{\mathrm{el}}$ 上正），给出 FOA 核心方程、Wigner-D 旋转群证明、高阶 HOA 与 FuMa→AmbiX 变换。

<a name="sec-c-5-1"></a>

### C.5.1 AmbiX 编码、有功声强与扩散度核心结论

远场平面波单位来波矢量 $\vec{u}=[\cos\theta_{\mathrm{el}}\cos\phi,\ \cos\theta_{\mathrm{el}}\sin\phi,\ \sin\theta_{\mathrm{el}}]^\top$ 按 AmbiX（ACN/SN3D）编为四通道，并定义有功声强 $\vec{I}_a$、总声能密度 $E$ 与扩散度 $\psi$：

$$\begin{aligned}
\mathbf{b}_{\mathrm{FOA}}(k,\ell) &= \begin{bmatrix} W_{\mathrm{FOA}} \\ Y \\ Z \\ X \end{bmatrix} = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} S(k,\ell), \\
\vec{I}_a(k,\ell) &= \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^*\,\vec{V}\right\}, \qquad E(k,\ell) = \frac{1}{2}\!\left(\lvert W_{\mathrm{FOA}}\rvert^2 + \|\vec{V}\|_2^2\right), \qquad \psi = 1 - \frac{\|\mathbb{E}[\vec{I}_a]\|_2}{\mathbb{E}[E]} \in [0, 1].
\end{aligned} \tag{C-47}$$

式中：$W_{\mathrm{FOA}}$ 为零阶全向声压，$\vec{V}=[X,Y,Z]^\top$ 为一阶三轴振速，$S(k,\ell)$ 为声源 STFT 复包络；由 AM-GM 不等式恒有 $\|\vec{I}_a\|_2\le E$，自由场 $\psi=0$、扩散场 $\psi=1$（`verify_gate3.py` 实测 DOA 误差 `3.55e-15 deg`）。

<a name="sec-c-5-2"></a>

### C.5.2 $\mathrm{SO}(3)$ 旋转协变、一阶/高阶 Wigner-D 球谐旋转群与 FuMa 变换

听者旋转头部 $\mathbf{R}\in\mathrm{SO}(3)$ 时，实球谐基按阶数 $n=0,1,2,\dots$ 分裂为正交的 $(2n+1)$ 维不变子空间，三维旋转仅在同阶内正交混合、零跨阶串扰。**绕 $+z$ 轴逆时针 $90^\circ$ 口算**：正前声源 $\mathbf{b}_{\mathrm{AmbiX}}=[1,0,0,1]^\top$ 旋为正左 $\mathbf{b}'_{\mathrm{AmbiX}}=[1,1,0,0]^\top$，零阶 $W_{\mathrm{FOA}}=1$ 不变，偶极由 $X=1$ 旋至 $Y=1$，总能 $E=1$ 守恒。

三维旋转下有功声强严格协变且模长守恒；若独立压缩四通道引入相对相移 $\Delta\phi_c$，重建声强按余弦衰减：

$$\vec{I}_a' = \operatorname{Re}\!\left\{W_{\mathrm{FOA}}^* (\mathbf{R}\vec{V})\right\} = \mathbf{R}\,\vec{I}_a, \qquad \|\vec{I}_a'\|_2 = \|\vec{I}_a\|_2, \qquad \hat{I}_{a,c} = \lvert S\rvert^2\, u_c \cos(\Delta\phi_c) \quad (c \in \{x, y, z\}) \tag{C-48}$$

式中：$\vec{I}_a'$ 为旋转后声强，$\Delta\phi_c$ 为第 $c$ 轴偶极相对 $W_{\mathrm{FOA}}$ 的相位漂移；漂移达 $\pm\pi/2$ 定位归零，超过 $\pi/2$ 镜像翻转，下混为单声道则 $\|\vec{I}_a^{\mathrm{mono}}\|_2=0,\ \psi=1$。

引入 $3\times 3$ 正交置换阵 $\mathbf{P}_{\mathrm{ACN}}$，其满足 $\mathbf{P}_{\mathrm{ACN}}[X,Y,Z]^\top=[Y,Z,X]^\top$ 且 $\mathbf{P}_{\mathrm{ACN}}^\top\mathbf{P}_{\mathrm{ACN}}=\mathbf{I}_3$，构造一阶 Wigner-D 块 $\mathbf{D}^{(1)}(\mathbf{R})$ 与四通道旋转算子 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$：

$$\begin{aligned}
\mathbf{P}_{\mathrm{ACN}} &= \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad \mathbf{D}^{(1)}(\mathbf{R}) = \mathbf{P}_{\mathrm{ACN}}\,\mathbf{R}\,\mathbf{P}_{\mathrm{ACN}}^\top, \qquad \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) = \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{D}^{(1)}(\mathbf{R}) \end{bmatrix}, \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\,\mathbf{b}_{\mathrm{AmbiX}} &= \begin{bmatrix} W_{\mathrm{FOA}} \\ \mathbf{P}_{\mathrm{ACN}}(\mathbf{R}\vec{V}) \end{bmatrix}, \qquad
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})^\top \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) = \mathbf{I}_4, \qquad
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2\mathbf{R}_1) = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2)\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_1).
\end{aligned} \tag{C-49}$$

式中：$\mathbf{D}^{(1)}(\mathbf{R})$ 为实球谐 1 阶 Wigner-D 阵；第二行同时证毕通道协变、总声能守恒、群同态律及逆旋转等于转置（`verify_gate3.py` 实测正交、等变与范数误差均 `< 5e-16`）。

对 $N$ 阶高阶全景声（HOA）全部 $(N+1)^2$ 个 ACN/SN3D 通道，总旋转算子呈严格块对角形式；传统 FuMa（$[W_{\mathrm{FOA}}/\sqrt{2}, X, Y, Z]^\top$）转 AmbiX 只需左乘 $4\times 4$ 稀疏阵 $\mathbf{T}_{\mathrm{FuMa}\to\mathrm{AmbiX}}$：

$$\begin{aligned}
\mathbf{D}_{\mathrm{HOA}}(\mathbf{R}) &= \operatorname{blkdiag}\!\left(1,\; \mathbf{D}^{(1)}(\mathbf{R}),\; \mathbf{D}^{(2)}(\mathbf{R}),\; \dots,\; \mathbf{D}^{(N)}(\mathbf{R})\right), \\
\mathbf{b}_{\mathrm{AmbiX}} &= \begin{bmatrix} W_{\mathrm{FOA}} \\ Y \\ Z \\ X \end{bmatrix} = \begin{bmatrix} \sqrt{2} & 0 & 0 & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 1 & 0 & 0 \end{bmatrix} \begin{bmatrix} W_{\mathrm{FOA}}/\sqrt{2} \\ X \\ Y \\ Z \end{bmatrix} = \mathbf{T}_{\mathrm{FuMa}\to\mathrm{AmbiX}}\,\mathbf{b}_{\mathrm{FuMa}}.
\end{aligned} \tag{C-50}$$

式中：高阶块 $\mathbf{D}^{(n)}(\mathbf{R})\in\mathrm{SO}(2n+1)$ 可由 Ivanic–Ruedenberg 递推从一阶块纯实数生成，每阶声能和独立守恒；遗漏 FuMa 变换会令方位偏转 `90°`、仰角错位且扩散度虚高。

![图 C-8：FOA 球谐极性与 SO(3) 旋转等变交换图](../figures/svg/svg_ch23_foa_so3.svg)

**读图 C-8**：左栏展示零阶单极与三偶极破前后混淆；右栏展示 $\mathrm{SO}(3)$ 旋转等变交换图与相移余弦衰减约束。**失效边界**：近场声源、强混响或胶囊 `> 4～5 kHz` 混叠会令单帧有功声强 DOA 偏折，须加扩散度门控或升 HOA。

---

<a name="sec-c-6"></a>

## C.6 G/G/1 Kingman 排队尾延迟、CTMC 轮次与海森迹 KKT 异构量化

本节承接 [第 18 章](18_full-duplex-16step-webrtc-svad.md)、[第 19 章](19_full-duplex-parallel-tdm-continuous.md)、[第 21 章](21_voice-agents-frameworks-edge-cases.md) 与 [第 22 章](22_streaming-serving-quant-rollback.md)，给出排队重载发散、四态轮次 CTMC 与二阶海森 KKT 量化最优分配定理。

<a name="sec-c-6-1"></a>

### C.6.1 G/G/1 Kingman 重载尾延迟发散、四态 CTMC 与停顿竞争风险

对单台实时推理服务台，记到达间隔 $A_n$、服务耗时 $S_n$ 与净增量 $U_n=S_n-A_{n+1}$（利用率 $\rho_{\mathrm{util}}=\lambda\mathbb{E}[S]<1$）。由 Lindley 递推 $W_{n+1}=\max(0, W_n+U_n)$ 与空闲时长 $I_n=\max(0,-(W_n+U_n))$ 的互斥恒等式 $W_{n+1}I_n\equiv 0$，稳态平方取期望并在重载极限 $\rho_{\mathrm{util}}\to 1^-$ 与泊松到达（$c_a^2=1$）双锚点校准后，导出 **Kingman G/G/1 排队上界近似**与 **Little 定律**：

$$\begin{aligned}
W_{n+1} &= \max\!\bigl(0,\; W_n + S_n - A_{n+1}\bigr), \qquad \mathbb{E}[W] = \frac{\sigma_U^2 + (\mathbb{E}[U])^2 - \mathbb{E}[I^2]}{2\,(1/\lambda - \mathbb{E}[S])}, \\
W_q^{\mathrm{Kingman}} &\approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S], \qquad L_q = \lambda\, W_q.
\end{aligned} \tag{C-51}$$

式中：$W_q$ 为平均排队等待，$c_a^2,c_s^2$ 为到达与服务平方变异系数，$\mathbb{E}[S]$ 为均耗时，$L_q$ 为平均排队长。取 $\mathbb{E}[S]=20\ \mathrm{ms}$：$\rho_{\mathrm{util}}=0.8$ 时 M/M/1 为 **`80.0 ms`**、定长 M/D/1 减半至 **`40.0 ms`**；$\rho_{\mathrm{util}}$ 由 `0.50` 升至 `0.95`，因 $(1-\rho_{\mathrm{util}})^{-1}$ 极点发散，M/M/1 等待由 `20 ms` 飙至 `380 ms`（**`19.0×`**），突发流量（高 $c_a^2$）进一步引发尾部爆炸。

在全双工四态空间 $\mathcal{S}=\{\mathrm{SILENCE},\,\mathrm{USER},\,\mathrm{SYSTEM},\,\mathrm{OVERLAP}\}$ 上，转移概率阵由速率生成元 $\mathbf{Q}_{\mathrm{ctmc}}$ 经 Kolmogorov 前向方程决定；用户于 $t=0$ 停顿后，双方风险率 $\lambda_{\mathrm{usr}}(t),\lambda_{\mathrm{sys}}(t)$ 决定沉默存活 $S(t)$ 与系统接管率：

$$\begin{aligned}
\frac{\mathrm{d}\mathbf{P}(t)}{\mathrm{d}t} &= \mathbf{P}(t)\mathbf{Q}_{\mathrm{ctmc}} \implies \mathbf{P}(t) = \exp(t\mathbf{Q}_{\mathrm{ctmc}}), \qquad
\mathbf{Q}_{\mathrm{ctmc}} = \begin{bmatrix}
-3.0 & 1.8 & 1.2 & 0.0 \\
1.5 & -2.5 & 0.4 & 0.6 \\
1.2 & 0.3 & -2.3 & 0.8 \\
0.2 & 3.5 & 1.3 & -5.0
\end{bmatrix}, \\
S(t) &= \exp\!\left(-\int_0^t \bigl(\lambda_{\mathrm{usr}}(u) + \lambda_{\mathrm{sys}}(u)\bigr)\,\mathrm{d}u\right), \qquad P(\text{sys wins}) = \int_0^{\infty} \lambda_{\mathrm{sys}}(t)\,S(t)\,\mathrm{d}t.
\end{aligned} \tag{C-52}$$

式中：四态生成元（单位 $\mathrm{s}^{-1}$）收敛至唯一平稳分布 **`[0.2912, 0.3606, 0.2629, 0.0853]`**（双讲 `8.53%`，概率守恒与半群误差 `< 2e-15`）；常速率例 $\lambda_{\mathrm{usr}}=1.2,\ \lambda_{\mathrm{sys}}=2.8\ \mathrm{s}^{-1}$ 给出 `250 ms` 沉默存活 `0.3679`、总接管率 `0.7000` 与窗内接管率 `0.4425`。

![图86 G/G/1 Kingman 重载尾延迟发散曲线与四态轮次 CTMC 概率演化](../figures/fig86_appc_ctmc_gg1_tail_latency.png)

**读图 86**：左图 `(a)` 示出 $\rho_{\mathrm{util}}>0.80$ 雪崩区（`19.0×`）与定长减半收益；右图 `(b)` 叠加四态 CTMC 演化与沉默存活曲线。

<details data-pdf-mode="open-compact"><summary>扩展推导：非齐次 Weibull 停顿风险与 Fenton–Wilkinson 尾延迟卷积（式 C-53）</summary>

采用形状 $k>1$、尺度 $\eta>0$ 的 Weibull 风险率刻画“短换气不接管、长停顿果断接管”；对串联 $M_{\mathrm{hop}}$ 阶段对数正态延迟 $L_m\sim\mathrm{LogNormal}(\mu_m,\sigma_m^2)$，Fenton–Wilkinson 矩匹配速算端到端 $p95$（$z_{0.95}\approx 1.6449$）：

$$\begin{aligned}
\lambda_{\mathrm{sys}}(t) &= \frac{k}{\eta}\left(\frac{t}{\eta}\right)^{k-1}, \qquad S_{\mathrm{sys}}(t) = \exp\!\left(-\left(\frac{t}{\eta}\right)^{k}\right), \\
M_1 &= \sum_{m=1}^{M_{\mathrm{hop}}} e^{\mu_m + \sigma_m^2 / 2}, \qquad V_{\mathrm{tot}} = \sum_{m=1}^{M_{\mathrm{hop}}} \bigl(e^{\sigma_m^2} - 1\bigr) e^{2\mu_m + \sigma_m^2}, \\
\sigma_{\mathrm{eff}}^2 &= \ln\!\left(1 + \frac{V_{\mathrm{tot}}}{M_1^2}\right), \qquad L_{\mathrm{V2V}}^{(p95)} \approx \frac{M_1}{\sqrt{1 + V_{\mathrm{tot}}/M_1^2}}\,\exp\!\left(1.6449\,\sigma_{\mathrm{eff}}\right).
\end{aligned} \tag{C-53}$$

式中：$M_1, V_{\mathrm{tot}}$ 为总均值与总方差，$\sigma_{\mathrm{eff}}$ 为等效对数标准差。两阶段中位数 `100 / 200 ms`（$\sigma=0.4$）手算得 $p95\approx\mathbf{511.2\ \mathrm{ms}}$（仿真 `512.1 ms`，误差仅 `0.9 ms`；直接相加两段 $p95$ 会虚高至 `579.3 ms`）。

</details>

<a name="sec-c-6-2"></a>

### C.6.2 二阶泰勒海森迹 KKT 异构位宽最优分配与 SmoothQuant 平滑

在收敛极小点（$\nabla_{\mathbf{w}_l}\mathcal{L}(\mathbf{w}^*)\approx\mathbf{0}$，$\mathbf{H}_l\succeq\mathbf{0}$）附近作二阶块对角泰勒展开。在 Bennett 高分辨率误差独立假设（$B_l\ge 4$，方差 $\Delta_l^2/12$）下，由迹循环交换律导出期望损失增量；大模型侧则以 Rademacher 探针 $\mathbf{v}\in\{-1,+1\}^{N_l}$ 配合海森向量积无偏估计迹（对对角海森方差精确为零）：

$$\mathbb{E}[\Delta\mathcal{L}_l] = \frac{1}{2}\,\operatorname{Tr}\!\left(\mathbf{H}_l \cdot \frac{\Delta_l^2}{12}\,\mathbf{I}_{N_l}\right) = \frac{\Delta_l^2}{24}\,\operatorname{Tr}(\mathbf{H}_l), \qquad \mathbb{E}_{\mathbf{v}}\!\left[\mathbf{v}^\top \mathbf{H}_l \mathbf{v}\right] = \operatorname{Tr}(\mathbf{H}_l) \tag{C-54}$$

式中：$\Delta_l\approx R_l 2^{-B_l}$ 为量化步长，$R_l=2x_{\max,l}$ 为动态区间全宽，$\mathbf{H}_l$ 为第 $l$ 层海森阵（鞍点处用 Gauss–Newton/Fisher 替代）；12 维耦合正定海森仿真相对误差仅 **`0.16%`**。

定义总灵敏度 $c_l=\frac{1}{24}\operatorname{Tr}(\mathbf{H}_l)R_l^2$ 与单位参数灵敏度 $\rho_l=c_l/N_l$（$l=1,\dots,L_{\mathrm{lyr}}$ 为层/子系统索引，区分于序列长 $L$）。在平均预算 $\sum_{l=1}^{L_{\mathrm{lyr}}} N_l B_l \le N_{\mathrm{tot}}\bar{B}$ 下最小化严格凸目标 $\sum_{l=1}^{L_{\mathrm{lyr}}} c_l 4^{-B_l}$，构造拉格朗日驻点 $-c_l(\ln 4)4^{-B_l^*}+\nu N_l=0$（二阶导恒正、满足 Slater 条件），解出唯一全局连续最优位宽：

$$4^{-B_l^*} = \frac{\nu}{(\ln 4)\,\rho_l}, \qquad B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_{m=1}^{L_{\mathrm{lyr}}} \rho_m^{N_m / N_{\mathrm{tot}}}}\right) \tag{C-55}$$

式中：$B_l^*$ 为连续最优位宽，$L_{\mathrm{lyr}}$ 为参与分配的总层数，$\bar{B}$ 为平均预算，分母为按参数占比加权的灵敏度几何均值。两模块相减得**黄金工程口诀** $B_a^*-B_b^*=\frac{1}{2}\log_2(\rho_a/\rho_b)$——**灵敏度每高 `16×` 多拨 `+2.0 bit`**，高 `4096×` 多拨 `+6.0 bit`。

按百万参数计，LLM 骨干、音频编码器与声码器末层规模 `[7000, 300, 40]`、灵敏度 `[1, 16, 4096]`，平均 `6.0 bit` 总预算 **`44,040`** Mbit。连续 KKT 解 `[5.8856, 7.8856, 11.8856]` 降损 **`20.42×`**，向上舍入 `[6, 8, 12]` 超预算 `840` Mbit 不可行；在守住总预算与编码器 $\ge 8\ \mathrm{bit}$ 护栏下得四档可行离散解：

| 方案分类 | 位宽（骨干、编码器、声码器末层） | 百万 bit | 代理损失 | 较均匀降损 | 预算判定与工程定位 |
|---|---|---:|---:|---:|---|
| 均匀基线 | `[6, 6, 6]` | `44,040` | `42.8809` | `1.00×` | 严格可行（参照基准） |
| 连续 KKT 最优 | `[5.8856, 7.8856, 11.8856]` | `44,040` | `2.1001` | `20.42×` | 连续松弛理论下界 |
| **层内混合（可行解 1）** | **`[5.875, 8, 12]`** | **`44,005`** | **`2.4329`** | **`17.63×`** | 严格可行（骨干 `7/8` 层 6b + `1/8` 层 5b） |
| **推荐整档（可行解 2）** | **`[5, 8, 16]`** | **`38,040`** | **`6.9092`** | **`6.21×`** | 严格可行（原生 `5b + INT8 + FP16`） |
| **紧凑整档（可行解 3）** | `[5, 8, 12]` | `37,880` | `6.9189` | `6.20×` | 严格可行（需 12-bit 打包） |
| **通用整档（可行解 4）** | `[4, 8, 16]` | `31,040` | `27.4170` | `1.56×` | 严格可行（省 `29.5%` 显存，`W4A16+INT8+FP16`） |

![图87 逐子系统海森敏感度 KKT 最优位宽分配与重尾离群激活 SQNR 跌落曲线](../figures/fig87_appc_hessian_quant_sensitivity.png)

**读图 87**：左图 `(a)` 示出微调骨干至 `5.89b` 即为编码器与声码器末层腾出高精度预算、降损 `20.42×`；右图 `(b)` 示出重尾激活（峰度 `34.14`）较等方差高斯（`2.98`）在 4-bit 下 SQNR 骤降 **`11.23 dB`**（`16.13 → 4.90 dB`）。

面对重尾离群激活，SmoothQuant 对激活与权重同通道分别除以与乘以正因子 $s_j>0$（$\mathbf{S}=\operatorname{diag}(s_1,\dots,s_{d_{\mathrm{in}}})$），保持精确矩阵乘恒等并将量化难度转移至权重侧：

$$\mathbf{Y} = \mathbf{X}\mathbf{W}^\top = \bigl(\mathbf{X}\mathbf{S}^{-1}\bigr)\bigl(\mathbf{S}\mathbf{W}^\top\bigr) = \widehat{\mathbf{X}}\widehat{\mathbf{W}}^\top, \qquad s_j = \frac{\max_t \lvert X_{t,j}\rvert^{\alpha_{\mathrm{sq}}}}{\max_o \lvert W_{o,j}\rvert^{1 - \alpha_{\mathrm{sq}}}} \tag{C-56}$$

式中：$\mathbf{X},\mathbf{W}$ 为激活与权重，$\alpha_{\mathrm{sq}}\in[0,1]$ 为迁移强度；取 $\alpha_{\mathrm{sq}}=0.5$ 时由 AM-GM 不等式知 $s_j^*=\sqrt{M_X/M_W}$ 同时最小化两侧峰值之和与最大值（如 $M_X=64, M_W=1 \Rightarrow s_j^*=8$）；任一侧峰值为零时取 $s_j=1$ 跳过。

![图 C-9：SmoothQuant 离群通道等价平滑示意图（对角缩放 S⁻¹ / S 把激活单通道尖峰平缓迁移至权重侧）](../figures/svg/svg_ch23_smoothquant_migration.svg)

**读图 C-9**：中栏除 $s_j$ 与乘 $s_j$ 保持 $\mathbf{Y}=\mathbf{X}\mathbf{W}^\top$ 严格恒等，右栏两侧峰值对齐至 `8` 落入 INT8 安全区。**失效边界**：Kingman 在强突发自相关流量下低估抖动；齐次 CTMC 须由神经时变风险率替代；海森 KKT 在 $B_l\le 2\ \mathrm{bit}$ 跃出局部二次盆时会低估退化，须切入 QAT 并经副语言盲测验收。

---

<a name="sec-c-7"></a>

## C.7 全书高阶数学全景统一、零 GPU 核验台账与附录 C 进阶习题

全书高阶方程汇入三条主线：三维位置与球谐空间中的正交相位守恒（§C.3.1 + §C.5）；信息瓶颈下的量化、互信息下界、概率流与离散扩散（§C.2 + §C.4）；在线交互与生产服务中的离策策略梯度、定长状态空间、正交安全转向、排队随机过程与二阶曲率资源分配（§C.1 + §C.3.2–§C.3.3 + §C.6）。

![图142 关卡 3 六大进阶数学分支与全书核心工程与前沿章节的统一理论映射](../figures/fig142_concept_gate3_math_unification.png)

**读图 142**：底栏列出基础数学地基，中层六大工具箱直连顶层核心工程与前沿专章，并融合 `C-N1`～`C-N6` 六大新定理形成全书统一证明底座。

### C.7.1 全量零 GPU 数值核验与退化边界总台账

| 证明模块 / 定理 | 核心验证对象 | 零 GPU 实跑关键读数 | 必跑退化极限自检 | 承接主章 |
|---|---|---|---|---|
| **§C.1 基础 + `C-N3`** | 基线/PPO/DPO/$k_3$/GSPO/DiffRO + 三分布截断 IS | $k_3$ 降噪 `62.5×`；GSPO 降 `249.5×`；`C-N3` 降 MSE `45×` | $C_{\mathrm{is}}\to\infty$ 无偏；$w_{\mathrm{stale}}\equiv 1$ 退化双分布 | Ch 24–26 |
| **§C.2 基础 + `C-N4`** | 吸收态 ELBO 奇点相消 + VRPO 对偶与琴生收敛 | ELBO 误差 `0.0012`；VRPO 降噪 `12,475×` / 实测 `5.94×`、消偏 `6.4×` | $\tau_{\mathrm{mask}}\cdot(1/\tau_{\mathrm{mask}})=1$；偶对称 $h$ 致 $\rho=+1$ | Ch 35 |
| **§C.2.3 · `C-N6`** | 1D 对称双峰 OT-CFM 闭式解与 Heun 二阶误差 | `u0_at_zero = 0.0`；$x'=2\tau$ Heun `0.0`；4/8/16 NFE 领先 `1.94–2.54×` | $\sigma_1=0$ 双狄拉克极限；$x=0$ 奇对称归零 | Ch 35 |
| **§C.3.1 · `C-N1`** | 3D 交错 TMRoPE 相位非混叠时长与正交平移 | 连续 `6.4046 s` vs 交错 `108.19–112.52 h`（`6.32e4×`）；1D 退化 `0.0` | 纯音频对角退化为满容量 1D RoPE | Ch 12 |
| **§C.3.2 · `C-N2`** | Gated DeltaNet 广义 Householder 谱界与 WY 等价 | 斜键回读 `10.0`；WY 输出差 `1.33e-15`、终态差 `2.22e-16` | $\beta_t=1$ 净擦除；$\beta_t=2$ Householder 反射 | Ch 12 |
| **§C.3.3 · `C-N5`** | SARSteer SVD 正交投影零良性漂移与秩边界 | 3D 得 `[0, 1, 0]`；$d=64,r=12$ 正交误差 `4.56e-17`、漂移 `4.97e-16` | $r=0$ 回归朴素转向；$r=d$ 时 $\mathbf{P}_\perp=\mathbf{0}$ | Ch 16 |
| **§C.4 对比与评测** | InfoNCE 下界、PSD FAD、`SIM-r` 共偏与 BT-Elo | 逼近 `1.28 nats`；对角 FAD 精确 `2`；秩亏 `n=5<d=12` 有限实值 | $\beta_{\mathrm{col}}=0\Rightarrow\mathrm{SIM\text{-}r}=\mathrm{SIM\text{-}o}$；双序消 $\delta_{\mathrm{pos}}$ | Ch 23、31、34、36 |
| **§C.5 空间与旋转** | FOA 有功声强、Wigner-D $\mathrm{SO}(3)$ 与高阶 HOA | DOA 误差 `3.55e-15 deg`；自由/扩散场 $\psi=0/1$；旋转误差 `< 5e-16` | 单声道下混声强归零、$\psi=1$ | Ch 37 |
| **§C.6 排队与量化** | Kingman 尾延迟、四态 CTMC 与海森 KKT/SmoothQuant | M/M/1 `80 ms` vs M/D/1 `40 ms`；海森误差 `0.16%`；KKT 降损 `20.42×` | $c_s^2=0$ 还原 M/D/1；等灵敏度退化均匀位宽 | Ch 18–19、21–22 |

<a name="sec-c-7-2"></a>

### C.7.2 附录 C 进阶习题题干（E38-01 ～ E38-06）

> 以下为附录 C 全部 6 道进阶证明与数值核验题干；完整分步解答与非循环机器断言物理隔离于独立习题册 `exercises/ex38_appendix-advanced-math.md`（卷七独立题解册 `ex01`–`ex38` 合龙时接入）。

<a id="q-e38-01"></a>

1. **`E38-01`（PPO 不对称截断与三分布异步离策 · §C.1 / `C-N3`）**：（1）在 $\varepsilon_{\mathrm{clip}}=0.2$ 下，某音频 Token 优势 $\hat{A}_t=+1.5$、比率 $\rho_t=0.65$，按式 `(C-3)` 判定梯度是否锁零；（2）对 $\pi_{\mathrm{beh}}=[0.99,0.01]$、$\pi_{\mathrm{old}}=[0.95,0.05]$、$\pi_\theta=[0.90,0.10]$（$g=[1,1]$），按式 `(C-11)`～`(C-13)` 计算未截断与 $C_{\mathrm{is}}=2.0$ 截断后的偏差、方差与单样本 MSE。解答见 `exercises/ex38_appendix-advanced-math.md`（卷七独立题解册 `ex01`–`ex38` 合龙时接入）。

<a id="q-e38-02"></a>

2. **`E38-02`（吸收态 ELBO、VRPO 琴生收敛与双峰 OT-CFM · §C.2 / `C-N4` / `C-N6`）**：（1）在线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$ 下，依据式 `(C-18)` 证明发散权重 $1/\tau_{\mathrm{mask}}$ 为何不致积分发散；（2）构造关于 $\tau_{\mathrm{rev}}=0.5$ 偶对称函数验证对偶采样 $\rho=+1$ 方差翻倍；（3）对 $\mu=\pm 2,\ \sigma_0=1,\ \sigma_1=0$，按式 `(C-24)` 算 $(\tau=0.5, x=0.5)$ 处边缘速度，并证 $x'(\tau)=2\tau$ 上单步 Heun 误差为零。解答见 `exercises/ex38_appendix-advanced-math.md`（卷七独立题解册 `ex01`–`ex38` 合龙时接入）。

<a id="q-e38-03"></a>

3. **`E38-03`（3D 交错 TMRoPE、DeltaNet 谱界与 SARSteer · §C.3 / `C-N1` / `C-N2` / `C-N5`）**：（1）在 $\theta_{\mathrm{base}}=10^6,d_k=128$ 下按式 `(C-29)` 复算连续 `[16,24,24]`（`25 Hz`）与交错 `[24,20,20]`（`12.5 Hz`）时长比，解释纯音频为何不受 `6.40 s` 限制；（2）对 $\|\mathbf{k}_t\|_2=2,\ \alpha_t=1,\ \beta_t=1.5$ 按式 `(C-31)` 判别稳定性；（3）对 $\mathbf{Q}_{\mathrm{safe}}=[1,0,0]^\top,\ \mathbf{v}_{\mathrm{ref}}=[0.8,0.6,0]^\top$ 按式 `(C-37)`～`(C-38)` 求最优单位转向向量与保留比。解答见 `exercises/ex38_appendix-advanced-math.md`（卷七独立题解册 `ex01`–`ex38` 合龙时接入）。

<a id="q-e38-04"></a>

4. **`E38-04`（InfoNCE 天花板、PSD FAD 与 BT-Elo 去偏 · §C.4）**：（1）真实互信息 $I(A;T)=5.0\ \mathrm{nats}$、$K=32$ 时，按式 `(C-39)` 求 InfoNCE 下界天花板及触及真值的最小候选数 $K_{\min}$；（2）手算同均值对角高斯 $\boldsymbol{\Sigma}_r=\operatorname{diag}(4,1),\ \boldsymbol{\Sigma}_g=\operatorname{diag}(1,4)$ 的精确 FAD；（3）按式 `(C-46)` 证明对称双序互换如何消去先手偏置 $\delta_{\mathrm{pos}}$。解答见 `exercises/ex38_appendix-advanced-math.md`（卷七独立题解册 `ex01`–`ex38` 合龙时接入）。

<a id="q-e38-05"></a>

5. **`E38-05`（FOA 非保相镜像反转与 Wigner-D 旋转守恒 · §C.5）**：（1）若独立压缩在 $X$ 轴相对 $W_{\mathrm{FOA}}$ 引入 $120^\circ$ 相位滞后，按式 `(C-48)` 判断正前声源重建后的定位方向与幅值衰减；（2）按式 `(C-49)` 验证绕 $+z$ 轴逆时针旋转 $90^\circ$ 的一阶 Wigner-D 阵作用于 $[1,0,0,1]^\top$ 后的通道结果与能量守恒。解答见 `exercises/ex38_appendix-advanced-math.md`（卷七独立题解册 `ex01`–`ex38` 合龙时接入）。

<a id="q-e38-06"></a>

6. **`E38-06`（Kingman 排队定长减半与海森 KKT / SmoothQuant · §C.6）**：（1）$\mathbb{E}[S]=20\ \mathrm{ms}$、$c_a^2=1$、$\rho_{\mathrm{util}}=0.75$ 时，启用 CUDA Graph 将 $c_s^2$ 由 `1` 压至 `0`，按式 `(C-51)` 算平均排队等待 $W_q$ 降幅；（2）若编码器单位海森灵敏度比主干高 `256×`，按式 `(C-55)` 算应多拨比特数；（3）若 $M_X=64, M_W=1$，按式 `(C-56)` 求 SmoothQuant 最优 $s_j^*$ 与均衡峰值。解答见 `exercises/ex38_appendix-advanced-math.md`（卷七独立题解册 `ex01`–`ex38` 合龙时接入）。
