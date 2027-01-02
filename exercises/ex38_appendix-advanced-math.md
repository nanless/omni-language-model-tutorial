# 卷七独立题解 · 附录 C · 关卡 3 进阶数学推导库

🌐 **简体中文** ｜ [English](../exercises_en/ex38_appendix-advanced-math.md)

> 本册为[附录 C · 关卡 3 进阶数学推导库](../chapters/66_appendix-proofs-derivation.md#sec-c-1)独立纯题解，完整继承旧附录 C 全部 **6** 题（原 `E23-01` ～ `E23-06`）并衔接新版 `C-N1` ～ `C-N6` 定理（`E38-01` ～ `E38-06`）。
>
> - **返回正文**：[附录 C 正文](../chapters/66_appendix-proofs-derivation.md) ｜ **CLI 入口**：`python3 scripts/omni_lab.py run <23.1..23.6> --trace`（兼容 `23.1..23.6` / `E23-01..06`，底层直调 `codes/chapters/appendix_c/verify_gate3.py`）

## 题号与 CLI 复现索引

> **CLI 兼容映射注记**：下表 `E38-01` ～ `E38-06` 绑定的 `23.1` ～ `23.6` 均为历史兼容 `cli_spec_id`，其 CLI 兼容读数来自 `schema/exercise_registry_v3.json` 绑定的基准回归套件（保留向后兼容），手算推导与正文 `q-e38-01` ～ `q-e38-06` 一一对应；其中 `E38-03` ～ `E38-05` 绑定的 `23.3` ～ `23.5` 沿用旧版 `appendix_c` 顺序（分别回归 InfoNCE/FAD、FOA/Wigner-D 与排队/CTMC 基线），与新版对应手算推导相互独立。

| 题号 | 难度 / 题型 | CLI ID（兼容参数） | 对应小节与新定理 | 核验核心 |
|---|---|---|---|---|
| [`E38-01`](#e38-01) | T2 · 证明核算 | `23.1`（兼容 `E23-01`） | §C.1 / `C-N3` | PPO 不对称截断与三分布截断 IS |
| [`E38-02`](#e38-02) | T3 · 极限数值 | `23.2`（兼容 `E23-02`） | §C.2 / `C-N4` / `C-N6` | 吸收态 ELBO、VRPO 与双峰 OT-CFM |
| [`E38-03`](#e38-03) | T2 · 谱界投影 | `23.3`（兼容 `E23-03`） | §C.3 / `C-N1` / `C-N2` / `C-N5` | 交错 TMRoPE、DeltaNet 与 SARSteer |
| [`E38-04`](#e38-04) | T3 · 信息评测 | `23.4`（兼容 `E23-04`） | §C.4 | InfoNCE 天花板、PSD FAD 与 BT-Elo |
| [`E38-05`](#e38-05) | T4 · 空间群论 | `23.5`（兼容 `E23-05`） | §C.5 | FOA 镜像反转与 Wigner-D 旋转守恒 |
| [`E38-06`](#e38-06) | T4 · 排队优化 | `23.6`（兼容 `E23-06`） | §C.6 | Kingman 减半、海森 KKT 与 SmoothQuant |

---

> **CLI 兼容提示（`E38-01` ～ `E38-06`）**：以下 6 题的 CLI 兼容读数来自 `schema/exercise_registry_v3.json` 绑定的基准回归套件（保留向后兼容），手算推导与正文 `q-e38-01` ～ `q-e38-06` 一一对应。

<a id="e38-01"></a>

### E38-01 · PPO 不对称截断与三分布异步离策（`C-N3`）

- **题型**：T2 证明核算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run 23.1 --trace`（兼容 `E23-01`） ｜ **正文**：[`q-e38-01`](../chapters/66_appendix-proofs-derivation.md#sec-c-1)
- **题干**：（1）$\varepsilon_{\mathrm{clip}}=0.2,\ \hat{A}_t=+1.5,\ \rho_t=0.65$，判梯度是否锁零；（2）$\pi_{\mathrm{beh}}=[0.99,0.01],\ \pi_{\mathrm{old}}=[0.95,0.05],\ \pi_\theta=[0.90,0.10],\ g=[1,1]$，算未截断与 $C_{\mathrm{is}}=2.0$ 截断偏差、方差与 MSE。

$$L_t^{\mathrm{CLIP}} = \min\!\Bigl(\rho_t\hat{A}_t,\; \operatorname{clip}(\rho_t, 1-\varepsilon_{\mathrm{clip}}, 1+\varepsilon_{\mathrm{clip}})\hat{A}_t\Bigr), \qquad \mathrm{MSE}(\hat{g}) = \mathrm{Var}(\hat{g}) + \mathrm{Bias}(\hat{g})^2 \tag{S38-1}$$

式中 $\rho_t, \hat{A}_t$ 为策略比率与优势，$\varepsilon_{\mathrm{clip}}$ 为截断半径，$\hat{g}=\bar{\rho}g$ 为重要性采样估计量。

<details><summary>展开详解与数值验算</summary>

1. **PPO 不锁零**：未截断项 $0.65\times 1.5=\mathbf{0.975}$ 小于截断项 $0.8\times 1.5=\mathbf{1.20}$，$\min$ 选中未截断分支，保留 `+1.5` 梯度将低概率高优势动作拉回。
2. **三分布截断 IS**：真值 `1.0`，$\rho_{\mathrm{true}}=[10/11,\ 10.0]$，截断后 $\bar{\rho}=[10/11,\ 2.0]$。未截断均值 `1.0`、偏差 **`0.0`**、方差 = MSE = **`0.818182`**；截断后均值 `0.92`、偏差 **`-0.08`**、方差 **`0.011782`**、MSE = **`0.018182`**，精确降 MSE **`45.0×`**。
3. **CLI 兼容读数（`23.1`，基准回归套件）**：DPO 配分误差处于机器精度级（$< 10^{-12}$）；$k_3$ KL 降噪 `62.5×`（`0.2510 → 0.0040`）；GSPO 线性降噪 `249.5×`；DiffRO 梯度误差 `4.84e-11`。

</details>

**易错点**：正向优势只在 $\rho_t > 1+\varepsilon_{\mathrm{clip}}$ 时锁零，落至下界外侧仍须保留拉回梯度，不可一概视为锁零。

---

<a id="e38-02"></a>

### E38-02 · 吸收态 ELBO、VRPO 琴生收敛与双峰 OT-CFM（`C-N4` / `C-N6`）

- **题型**：T3 极限数值 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run 23.2 --trace`（兼容 `E23-02`） ｜ **正文**：[`q-e38-02`](../chapters/66_appendix-proofs-derivation.md#sec-c-1)
- **题干**：（1）在线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$ 下证 $1/\tau_{\mathrm{mask}}$ 不致 ELBO 积分发散；（2）构偶对称函数验 $\rho=+1$ 方差翻倍；（3）对 $\mu=\pm 2, \sigma_0=1, \sigma_1=0$ 算 $(\tau=0.5, x=0.5)$ 边缘速度并证 $x'=2\tau$ 单步 Heun 零误差。

$$\frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1-\bar{\alpha}_{\tau_{\mathrm{mask}}}}\,P\bigl(x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}\bigr) = \frac{1}{\tau_{\mathrm{mask}}}\cdot\tau_{\mathrm{mask}} \equiv 1, \qquad u_\tau(x) = \frac{\mu\tanh\!\bigl(\tau\mu x/(1-\tau)^2\bigr) - x}{1-\tau} \tag{S38-2}$$

式中 $\bar{\alpha}_{\tau_{\mathrm{mask}}}$ 为线性保留概率，$P(x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]})$ 为掩码边缘概率，$\mu$ 为双峰均值，$u_\tau(x)$ 为边缘速度。

<details><summary>展开详解与数值验算</summary>

1. **奇点相消与偶对称**：线性调度下掩码边缘概率恰好为 $\tau_{\mathrm{mask}}$，取期望后与外层权重 $1/\tau_{\mathrm{mask}}$ 对消为常数 **`1`**，条件交叉熵一致有界即证积分有限。取 $h(\tau_{\mathrm{rev}})=(\tau_{\mathrm{rev}}-0.5)^2$，有 $h(1-\tau_{\mathrm{rev}})\equiv h(\tau_{\mathrm{rev}})$，致 $\rho=+1$，对偶均值方差相对 2 次独立均值方差精确**翻倍（`2.0×`）**。
2. **双峰速度与 Heun 零误差**：代入得 $(1-\tau)^2=0.25$、自变量 `2.0`，$m_{\mathrm{post}}=2\tanh(2)=\mathbf{1.9281}$，$u_{0.5}(0.5)=(1.9281-0.5)/0.5=\mathbf{2.8561}$。对 $x'=2\tau$，单步 Heun（$h=1$）得 $k_1=0, k_2=2 \implies x_1^{\mathrm{Heun}}=\mathbf{1.0}$，误差 **`0.0`**。
3. **CLI 兼容读数（`23.2`，基准回归套件）**：反幂等误差 `0.0`、矩阵指数差处于机器精度级（$< 10^{-12}$）、ELBO 逼近误差 `0.0012`，VRPO 降噪 **`12,475×`**。

</details>

**易错点**：ELBO 有限性依赖期望相消，单样本蒙特卡洛估计仍须截断下界 $\epsilon_\tau > 0$ 以防二阶矩发散。

---

> **CLI 兼容提示（`E38-03` ～ `E38-05` 历史顺位映射）**：以下三题绑定的 `23.3` ～ `23.5` CLI 兼容读数来自 `schema/exercise_registry_v3.json` 绑定的基准回归套件（沿用旧版 `appendix_c` 顺序，保留向后兼容），手算推导与正文 `q-e38-03` ～ `q-e38-05` 一一对应。

<a id="e38-03"></a>

### E38-03 · 3D 交错 TMRoPE、DeltaNet 谱界与 SARSteer（`C-N1` / `C-N2` / `C-N5`）

- **题型**：T2 谱界投影 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run 23.3 --trace`（兼容 `E23-03`） ｜ **正文**：[`q-e38-03`](../chapters/66_appendix-proofs-derivation.md#sec-c-1)
- **题干**：（1）在 $\theta_{\mathrm{base}}=10^6, d_k=128$ 下算连续 `[16,24,24]`（`25 Hz`）与交错 `[24,20,20]`（`12.5 Hz`）时长比并解纯音频退化；（2）对 $\|\mathbf{k}_t\|_2=2, \alpha_t=1, \beta_t=1.5$ 判稳定性；（3）对 $\mathbf{Q}_{\mathrm{safe}}=[1,0,0]^\top, \mathbf{v}_{\mathrm{ref}}=[0.8,0.6,0]^\top$ 求最优单位转向与保留比。

$$\frac{\lambda_{\max}^{\mathrm{inter}}}{\lambda_{\max}^{\mathrm{contig}}} = \theta_{\mathrm{base}}^{\frac{2(63-15)}{128}}\frac{\Delta t_{\mathrm{inter}}}{\Delta t_{\mathrm{contig}}}, \qquad \lambda_k = \alpha_t\bigl(1 - \beta_t\|\mathbf{k}_t\|_2^2\bigr), \qquad \mathbf{v}_\perp = \frac{(\mathbf{I}-\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top)\mathbf{v}_{\mathrm{ref}}}{\|(\mathbf{I}-\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top)\mathbf{v}_{\mathrm{ref}}\|_2} \tag{S38-3}$$

式中 $\lambda_{\max}$ 为最大无混叠周期，$\theta_{\mathrm{base}}=10^6$ 为旋转基频，$\Delta t$ 为单步刻度，$\lambda_k$ 为键方向转移特征值，$\mathbf{k}_t$ 为第 $t$ 步键向量，$\alpha_t, \beta_t$ 为衰减与擦除系数，$\mathbf{Q}_{\mathrm{safe}}$ 为良性子空间基，$\mathbf{v}_{\mathrm{ref}}$ 为原始拒绝转向向量，$\mathbf{v}_\perp$ 为正交投影后的最优单位转向向量。

<details><summary>展开详解与数值验算</summary>

1. **TMRoPE 时长比**：连续切片最高时间下标 $j=15$，周期 $2\pi(10^6)^{15/64}\times 0.04=\mathbf{6.4046\ \mathrm{s}}$；交错切片跨至 $j=63$ 配 `12.5 Hz`（`0.08 s`），周期达 **`112.5168 h`**，倍率 $10^{4.5}\times 2=\mathbf{6.3246\times 10^4\times}$。纯音频三轴同坐标自动退化为满容量 1D RoPE，不受 `6.40 s` 限。
2. **DeltaNet 与 SARSteer**：特征值 $\lambda_k = 1\times(1-1.5\times 4)=\mathbf{-5.0}$，$|\lambda_k|=5>1$ **发散失稳**（说明须先单位化键向量）。正交投影得 $\mathbf{P}_\perp\mathbf{v}_{\mathrm{ref}}=[0,0.6,0]^\top$，最优单位转向 $\mathbf{v}_\perp=\mathbf{[0,1,0]^\top}$，保留比 **`0.60`**（良性漂移 `0.0`）。
3. **CLI 兼容读数（`23.3`，基准回归套件）**：InfoNCE 随 $K=4/16/64$ 逼近真值 `1.2819 nats`（`0.7629 → 1.1210 → 1.2513`），秩亏 PSD-FAD 有限实值 `17.7858`。

</details>

**易错点**：DeltaNet 的 $\beta_t \in [0, 2]$ 稳定域以 $\|\mathbf{k}_t\|_2 = 1$ 为前提，漏掉键向量 $L_2$ 归一化仍会发散。

---

<a id="e38-04"></a>

### E38-04 · InfoNCE 天花板、PSD FAD 与 BT-Elo 去偏

- **题型**：T3 信息评测 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run 23.4 --trace`（兼容 `E23-04`） ｜ **正文**：[`q-e38-04`](../chapters/66_appendix-proofs-derivation.md#sec-c-1)
- **题干**：（1）$I(A;T)=5.0\ \mathrm{nats}, K=32$ 求 InfoNCE 天花板与最小 $K_{\min}$；（2）手算同均值 $\boldsymbol{\Sigma}_r=\operatorname{diag}(4,1),\ \boldsymbol{\Sigma}_g=\operatorname{diag}(1,4)$ 的精确 FAD；（3）证对称双序互换消去 $\delta_{\mathrm{pos}}$。

$$\ln K - \mathcal{L}_{\mathrm{InfoNCE}} \le \ln K, \qquad \mathrm{FAD}_{\mathrm{diag}} = \sum_{k=1}^{d}\Bigl(\sqrt{\sigma_{r,k}^2}-\sqrt{\sigma_{g,k}^2}\Bigr)^2, \qquad \frac{\operatorname{logit} p^{\mathrm{fwd}} + \operatorname{logit} p^{\mathrm{rev}}}{2} = \beta_i - \beta_j \tag{S38-4}$$

式中 $K$ 为候选数，$\sigma_{r,k}^2, \sigma_{g,k}^2$ 为对角方差，$\beta_i, \beta_j$ 为两系统真实能力分。

<details><summary>展开详解与数值验算</summary>

1. **InfoNCE 与 FAD**：$K=32$ 上限为 $\ln 32 = \mathbf{3.4657\ \mathrm{nats}}$；触及 `5.0 nats` 至少需 $K_{\min} = \lceil e^5 \rceil = \mathbf{149}$（必要条件）。对角 FAD 精确为 $(2-1)^2 + (1-2)^2 = \mathbf{2.00}$（亦即 $5+5-2(2+2)=2$）。
2. **双序去偏与 CLI 兼容读数（`23.4`，基准回归套件）**：前序对数几率 $\beta_i-\beta_j+\delta_{\mathrm{pos}}$ 与反序 $\beta_i-\beta_j-\delta_{\mathrm{pos}}$ 取算术平均后 $\pm\delta_{\mathrm{pos}}$ 精确消去。基准回归套件 `23.4` 测得 FOA 自由场 DOA 误差（$< 10^{-12}\ \mathrm{deg}$）与 Wigner-D 等变误差均处于机器精度级（$< 10^{-12}$）、单声道下混声强 `0.0`。

</details>

**易错点**：直接对胜率概率做算术平均无法在大分差下消净先手偏置，须先映射至对数几率空间再平均。

---

<a id="e38-05"></a>

### E38-05 · FOA 非保相镜像反转与 Wigner-D 旋转守恒

- **题型**：T4 空间群论 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run 23.5 --trace`（兼容 `E23-05`） ｜ **正文**：[`q-e38-05`](../chapters/66_appendix-proofs-derivation.md#sec-c-1)
- **题干**：（1）$X$ 轴相对 $W_{\mathrm{FOA}}$ 引入 $120^\circ$ 相位滞后，判断正前声源重建方向与幅值衰减；（2）验证绕 $+z$ 轴逆时针转 $90^\circ$ 的一阶 Wigner-D 阵作用于 `[1,0,0,1]` 后的通道结果与能量守恒。

$$\hat{I}_{a,x} = |S|^2\cos(\Delta\phi_x), \qquad \mathbf{D}^{(1)}\!\bigl(\mathbf{R}_z(90^\circ)\bigr) = \mathbf{P}_{\mathrm{ACN}}\mathbf{R}_z(90^\circ)\mathbf{P}_{\mathrm{ACN}}^\top = \begin{bmatrix}0 & 0 & 1 \\ 0 & 1 & 0 \\ -1 & 0 & 0\end{bmatrix} \tag{S38-5}$$

式中 $\Delta\phi_x$ 为 $X$ 轴相位滞后，$\mathbf{P}_{\mathrm{ACN}}$ 为 `[X,Y,Z] → [Y,Z,X]` 置换阵，$\mathbf{D}^{(1)}$ 为一阶球谐旋转阵。

<details><summary>展开详解与数值验算</summary>

1. **镜像反转**：$\hat{I}_{a,x} = |S|^2\cos(120^\circ) = \mathbf{-\frac{1}{2}|S|^2 < 0}$，有功声强符号翻负且幅值减半，正前（$+x$）声源被镜像定位到**正后方（$-x$）**。
2. **Wigner-D 旋转与 CLI 兼容读数（`23.5`，基准回归套件）**：AmbiX 序 `[W,Y,Z,X] = [1,0,0,1]` 能量为 `2`；作用 $\operatorname{blkdiag}(1,\mathbf{D}^{(1)})$ 后偶极子 `[0,0,1]` 映为 `[1,0,0]`，通道变为 **`[1, 1, 0, 0]`**（转至正左 $+y$），能量仍精确 **`2`**。基准回归套件 `23.5` 测得 $\rho=0.8$ 下 M/M/1 `80 ms` vs M/D/1 `40 ms`，CTMC 概率守恒误差处于机器精度级（$< 10^{-12}$）。

</details>

**易错点**：AmbiX 第二分量是 $Y$、第四分量才是 $X$，转 $90^\circ$ 结果是 `[1, 1, 0, 0]` 而非 `[1, 0, 1, 0]`。

---

<a id="e38-06"></a>

### E38-06 · Kingman 排队定长减半与海森 KKT / SmoothQuant

- **题型**：T4 排队优化 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run 23.6 --trace`（兼容 `E23-06`） ｜ **正文**：[`q-e38-06`](../chapters/66_appendix-proofs-derivation.md#sec-c-1)
- **题干**：（1）$\mathbb{E}[S]=20\ \mathrm{ms}, c_a^2=1, \rho_{\mathrm{util}}=0.75$，$c_s^2$ 由 `1` 压至 `0`，算平均排队等待 $W_q$ 降幅；（2）编码器单位海森灵敏度高 `256×`，算应多拨比特；（3）$M_X=64, M_W=1$，求 SmoothQuant 最优 $s_j^*$ 与均衡峰值。

$$W_q = \frac{\rho_{\mathrm{util}}}{1-\rho_{\mathrm{util}}}\cdot\frac{c_a^2+c_s^2}{2}\,\mathbb{E}[S], \qquad \Delta B^* = \frac{1}{2}\log_2\!\left(\frac{\rho_a}{\rho_b}\right), \qquad s_j^* = \sqrt{\frac{M_X}{M_W}} \tag{S38-6}$$

式中 $\rho_{\mathrm{util}}$ 为利用率，$c_a^2, c_s^2$ 为到达与服务平方变异系数，$\rho_a/\rho_b$ 为海森灵敏度比，$M_X, M_W$ 为激活与权重峰值。

<details><summary>展开详解与数值验算</summary>

1. **排队减半**：拥塞因子 `0.75/0.25 = 3`，优化前（$c_s^2=1$）$W_q = 3\times 1\times 20 = \mathbf{60.0\ \mathrm{ms}}$；定长后（$c_s^2=0$）精确减半至 **`30.0 ms`**（净省 `30.0 ms` / `50.0%`）。
2. **KKT 与 SmoothQuant**：灵敏度比 $256 = 2^8 \implies \Delta B^* = \frac{1}{2}\times 8 = \mathbf{+4.0\ \mathrm{bit}}$；最优缩放 $s_j^* = \sqrt{64/1} = \mathbf{8.0}$，均衡后激活与权重峰值同为 **`8.0`**。
3. **CLI 兼容读数（`23.6`，基准回归套件）**：海森预测相对误差 `0.161%`，重尾 4-bit SQNR 暴跌 `11.23 dB`，连续 KKT 解 `[5.8856, 7.8856, 11.8856]` 较均匀 6-bit 降损 **`20.42×`**。

</details>

**易错点**：海森灵敏度每增 `4×` 仅多拨 `1 bit`（公式含 `1/2` 系数），漏乘 `1/2` 会把 `+4 bit` 误算成 `+8 bit`。
