# 配套题解 · 第 25 章 · 音频在线强化学习（上）：策略梯度、KL 与六大 RLVR 优化器

🌐 **简体中文** ｜ [English](../exercises_en/ex25_audio-online-rl-optimizers.md)

> 本分册归属《卷七》，为 [第 25 章](../chapters/27_audio-online-rl-optimizers-engines.md) 的配套纯题解，收录全部 **12** 道零 GPU 练习（`E25-01`～`E25-12`），与章尾 [`q-e25-01`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1)～[`q-e25-06`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1) 逐项对应（差异参数验算另见文末补充点拨）。统一复现入口：`python3 scripts/omni_lab.py run <CLI_ID> --trace`。

| 题号 | 难度与题型 | CLI ID | 正文思考题 | 核心能力 |
|---|---|---|---|---|
| [`E25-01`](#e25-01) | T2 · 手算+复核 | `E12-09` | — | SimPO 长度归一化奖励与缩放不变性 |
| [`E25-02`](#e25-02) | T2 · 手算+复核 | `E12-10` | — | KTO 非成对偏好优化与损失厌恶梯度 |
| [`E25-03`](#e25-03) | T3 · 仿真+填空 | `E13-01` | [`q-e25-01`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1) | GRPO 组相对优势、KL 与零方差坍塌 |
| [`E25-04`](#e25-04) | T3 · 零 GPU 仿真 | `E13-02` | — | WER 单指标投机与复合韵律护栏 |
| [`E25-05`](#e25-05) | T3 · 零 GPU 仿真 | `E13-03` | [`q-e25-04`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1) | GSPO 序列级比率抗 MoE 路由抖动 |
| [`E25-06`](#e25-06) | T3 · 零 GPU 仿真 | `E13-04` | — | DiffRO 直通 Gumbel-Softmax 与温度权衡 |
| [`E25-07`](#e25-07) | T4 · 手算+复核 | `E13-07` | [`q-e25-06`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1) | 7B 稠密与 30B-A3B MoE BF16 显存总账 |
| [`E25-08`](#e25-08) | T2 · V3 内核 | `V3-E25-08` | [`q-e25-02`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1) | `G35` Schulman $k_3$ 反传方向有限差分 |
| [`E25-09`](#e25-09) | T3 · V3 内核 | `V3-E25-09` | [`q-e25-05`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1) | 六大 RLVR 优化器与 SAPO 导数检查点 |
| [`E25-10`](#e25-10) | T2 · V3 解析核验 | `V3-E25-10` | [`q-e25-06`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1) | 三分布离策比值漂移与截断 IS 校正 |
| [`E25-11`](#e25-11) | T3 · V3 内核 | `V3-E25-11` | [`q-e25-03`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1) | DAPO 动态过滤与 Dr.GRPO 长度去偏 |
| [`E25-12`](#e25-12) | T2 · V3 内核 | `V3-E25-12` | [`q-e25-04`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1) | GSPO 几何均值与 $\varepsilon = 4 \times 10^{-4}$ 窄窗 |

<a id="e25-01"></a>

### E25-01 · SimPO 长度归一化奖励与精确缩放不变性

`[T2 推导 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E12-09 --trace`

**题干**：针对长短 2:1 倒挂音频对（$|y_w| = 160$ 总似然 `-176.0`，$|y_l| = 80$ 总似然 `-108.0`），取 $\beta_{\mathrm{SimPO}} = 2.0, \gamma_{\mathrm{sim}} = 0.3$，计算长度归一化奖励、边距、损失及倍增长度后的缩放误差。

$$
\hat{r}(y) = \frac{\beta_{\mathrm{SimPO}}}{\lvert y \rvert}\ln\pi_\theta(y \mid x), \qquad \Delta_{\mathrm{SimPO}} = \hat{r}(y_w) - \hat{r}(y_l) - \gamma_{\mathrm{sim}} \tag{S25-1}
$$

式中：$\lvert y \rvert$ 为回复长度，$\beta_{\mathrm{SimPO}}$ 为缩放系数，$\gamma_{\mathrm{sim}}$ 为目标边距。

<details><summary>展开详解与数值验算</summary>

$\hat{r}_w = \mathbf{-2.20}, \hat{r}_l = \mathbf{-2.70}$，边距扶正至 **`+0.200000`**，损失 **`0.598139`**；长度与似然同步倍增后逐 token 均值恒等，缩放误差精确 **`0.0`**。

</details>

**易错点**：SimPO 去掉参考模型后须配更小学习率与早停，防止无锚点分布漂移。

<a id="e25-02"></a>

### E25-02 · KTO 非成对偏好优化与损失厌恶梯度

`[T2 推导 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E12-10 --trace`

**题干**：6 条非成对语音（2 正 4 负），策略对数似然 `[-8.0, -9.5, -11.0, -10.5, -13.0, -12.0]`、参考 `[-9.0, -9.5, -10.5, -11.5, -12.0, -11.5]`，取 $\beta_{\mathrm{KTO}} = 0.2, \lambda_D = 1.0, \lambda_U = 1.33, z_0 = 0.25$，求正负均损、总均损与梯度精度。

<details><summary>展开详解与数值验算</summary>

对数似然比 `[+1, 0, -0.5, +1, -1, -0.5]`；2 正例均损 **`0.487534`**，4 负例加权均损 **`0.631881`**，总均损 **`0.583765`**；固定 $z_0$ 停梯度后 FD 最大误差 **`3.70e-11`**。

</details>

**易错点**：KTO 基线 $z_0$ 必须加停梯度，否则反向梯度会经基线抵消优化推力。

<a id="e25-03"></a>

### E25-03 · GRPO 组相对优势、Schulman KL 与零方差坍塌

`[T3 实验 · 仿真与填空]` ｜ `python3 scripts/omni_lab.py run E13-01 --trace` ｜ 填空：`check E13-01`

**题干**：4 条 3-token 轨迹，奖励 `[1, 1, 0, 0]`，旧/参考 `-2.0 / -2.05`，新偏移 `[0.10, 0.05, 0]`、`[0.25, 0, 0]`、`[-0.10, 0, 0]`、`[-0.30, 0, 0]`，$\varepsilon_{\mathrm{clip}} = 0.2, \beta_{\mathrm{KL}} = 0.04$。按 [§25.3](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-3) 式 `(25-8)`～`(25-10)` 核算优势、目标、裁剪比、全平局梯度与 $G = 8$ 坍塌率。

$$
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G, \qquad \hat{A}_j = \frac{R_j - \mu_R}{\sigma_R} \tag{S25-2}
$$

式中：$p$ 为答对率，$G$ 为组大小，$\mu_R, \sigma_R$ 为组内均值与总体标准差，`ddof = 0`。

<details><summary>展开详解与数值验算</summary>

1. $\hat{\mathbf{A}} = [+1, +1, -1, -1]$，裁剪占比 `2/12 = 16.67%`，$J = \mathbf{0.053966}$，均 $k_3 = \mathbf{0.008356}$。
2. 全平局纯代理梯度 **`0.0`**（含 KL 二范数 **`0.0014741571`**）；$G = 8$ 在 $p = 0.05 / 0.95$ 坍塌率 **`66.34%`**，$p = 0.50$ 仅 **`0.78%`**。

</details>

**易错点**：简单题通过率升至 `95%` 时 $G = 8$ 有三分之二组零方差空转，须改用动态过采样过滤。

<a id="e25-04"></a>

### E25-04 · 音频 RL 的 WER 单指标投机与韵律护栏

`[T3 实验 · 零 GPU 仿真]` ｜ `python3 scripts/omni_lab.py run E13-02 --trace`

**题干**：从 `(0.10, 0)`（初始 WER `17.73%`）以步长 `0.45` 迭代 90 步，对比弱 KL 唯 WER 组（$w_{\mathrm{pro}} = 0, \beta_{\mathrm{KL}} = 0.001$）与复合韵律加 KL 护栏组（$w_{\mathrm{pro}} = 0.8, \beta_{\mathrm{KL}} = 0.025$）的最终 WER、拖腔强度与自然度回撤。

<details><summary>展开详解与数值验算</summary>

弱 KL 唯 WER 组 WER 降至 **`2.87%`**，但拖腔升至 `1.848`、模拟自然度由峰值 `4.1488` 回撤 `-0.8816` 至 **`3.2672`**；复合护栏组 WER **`4.36%`**、拖腔压回 `0.178`、自然度稳升至 **`4.4080`**。

</details>

**易错点**：仅用 WER 单指标驱动音频 RL 会诱导模型学会慢速顿读的念经捷径。

<a id="e25-05"></a>

### E25-05 · GSPO 序列级重要性比率对抗 MoE 路由抖动

`[T3 实验 · 零 GPU 仿真]` ｜ `python3 scripts/omni_lab.py run E13-03 --trace`

**题干**：按式 `(25-13)`～`(25-14)` 对 4-token 手算例（偏移 `[+1.20, -1.20, 0.0002, 0.0002]`）及 40 批 $G = 8, L = 128$ 稀疏 MoE 仿真（10% 专家翻转，$\varepsilon_{\mathrm{GSPO}} = 4 \times 10^{-4}$）对比 GRPO 与 GSPO。

$$
s_j(\theta) = \exp\!\left(\frac{1}{L_j}\sum_{t=1}^{L_j} \ln\frac{\pi_\theta(y_{j,t} \mid x, y_{j,<t})}{\pi_{\mathrm{old}}(y_{j,t} \mid x, y_{j,<t})}\right) \tag{S25-3}
$$

式中：$L_j$ 为序列长度，$s_j(\theta)$ 为整句重要性比率几何均值。

<details><summary>展开详解与数值验算</summary>

手算首步 token 比率 `3.3201` vs GSPO 几何均值 **`1.0001`**；128-token 仿真中 GRPO 标准差 `0.9761` / 尖峰 `63.69`，GSPO 压缩 **`32.8×`** 至 **`0.029723`** / 尖峰 **`1.120405`**（裁剪 **`55.94%`**）。

</details>

**易错点**：稀疏 MoE 路由抖动会在 token 级 GRPO 中放大成极端尖峰，应改用序列级 GSPO。

<a id="e25-06"></a>

### E25-06 · DiffRO 直通 Gumbel-Softmax 解析梯度与温度权衡

`[T3 实验 · 零 GPU 仿真]` ｜ `python3 scripts/omni_lab.py run E13-04 --trace`

**题干**：在 $V = 6, D = 4, \beta_{\mathrm{KL}} = 0.1$ 算例上核验 $T_g = 0.8$ 软分支解析梯度精度，并对比 REINFORCE（方差 `0.51733`）与 $T_g \in \{0.1, 0.3, 0.5, 1.0, 2.0, 4.0\}$ 下软分支与直通（ST）估计器方差。

<details><summary>展开详解与数值验算</summary>

$T_g = 0.8$ 解析梯度 FD 误差 **`1.03e-10`**；$T_g = 0.1$ 软/ST 方差发散至 `5.70 / 12.08`；$T_g = 1.0$ 甜蜜点软/ST 方差 **`0.10128`**（`5.11×`）与 **`0.39613`**（`1.31×`，余弦 `0.9707`）；$T_g = 2.0$ ST 压缩 **`5.95×`**。

</details>

**易错点**：过低温度 $T_g < 0.1$ 会引发 $O(1/T_g)$ 方差发散，破坏直通梯度稳定性。

<a id="e25-07"></a>

### E25-07 · 7B 稠密与 30B-A3B MoE 的 BF16 分布式显存总账

`[T4 系统 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E13-07 --trace`

**题干**：按 [§25.6](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-6) 式 `(25-19)`（`16 B/param` + 重计算激活），以 `GiB` 核算 7B 稠密的 1 卡 ZeRO-0、4 卡 ZeRO-2/3、1 卡 1.5% LoRA，及 30B-A3B MoE（88% 专家）8 卡 `EP = 4` + ZeRO-2 单卡显存。

<details><summary>展开详解与数值验算</summary>

7B 十进制地板 `112.0 GB` 合 `104.31 GiB`，加激活 `3.06 GiB` 得 1 卡 ZeRO-0 **`107.37 GiB`**，4 卡 ZeRO-2 **`38.92 GiB`**、ZeRO-3 **`29.14 GiB`**，1.5% LoRA **`17.47 GiB`**；30B-A3B 8 卡为 **`87.53 GiB`**（非专家跨全 8 卡切分可再省约 **`17.6 GiB`**）。

</details>

**易错点**：联训带条件分支的 Talker 音频头时避免开启 ZeRO-3，以防跨卡 `AllGather` 集体通信死锁。

<a id="e25-08"></a>

### E25-08 · Schulman $k_3$ KL 估计器反传方向有限差分验证

`[T2 推导 · V3 内核实跑]` ｜ `python3 scripts/omni_lab.py run V3-E25-08 --trace`

**题干**：按 [§25.2](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-2) 式 `(25-5)`～`(25-7)` 取 $p = [0.75, 0.25], q = [0.5, 0.5]$，用 [`g35_six_rlvr_kl_k3.py`](../codes/kernels/g35_six_rlvr_kl_k3.py) 验证直接反传 `k3`、停梯度代理与完整莱布尼茨项的方向分裂。

$$
k_3(r) = (r - 1) - \ln r, \qquad \mathbb{E}_{y \sim \operatorname{sg}[\pi_\theta]}\!\bigl[\nabla_\theta k_3(r)\bigr] = \nabla_\theta D_{\mathrm{KL}}(\pi_{\mathrm{ref}} \,\|\, \pi_\theta) \tag{S25-4}
$$

式中：$r = \pi_{\mathrm{ref}} / \pi_\theta$ 为策略概率比，$\operatorname{sg}[\cdot]$ 为停梯度算子。

<details><summary>展开详解与数值验算</summary>

直接反传 `k3` 得 **`+0.250000`**（吻合前向 KL，误差 `3.4944e-11`）；停梯度代理得 **`+0.205990`**（吻合反向 KL，误差 `3.3154e-11`）；完整莱布尼茨项误差 **`3.6623e-11`**（`direction_split_verified = True`）。

</details>

**易错点**：未加 `.detach()` 就把 $k_3$ 扣入优势项会让直接反传与采样权重导数冲突甚至反转方向。

<a id="e25-09"></a>

### E25-09 · 六大无评论家 RLVR 优化器与 SAPO 导数检查点

`[T3 实验 · V3 内核实跑]` ｜ `python3 scripts/omni_lab.py run V3-E25-09 --trace`

**题干**：按 [§25.4](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-4) 式 `(25-15)`～`(25-16)` 求 SAPO 导数 $f'(\rho)$ 在 $\rho \in \{1, 1 + \ln 3, 1 + \ln 7\}$（$\tau_{\mathrm{sapo}} = 1.0$）处的精确值，并对比六大优化器在越界 $\rho = 1.5$ 处的回传梯度。

$$
f'(\rho) = 4\,s\,(1 - s), \qquad s = \sigma_{\mathrm{sig}}\!\bigl(\tau_{\mathrm{sapo}}(\rho - 1)\bigr) \tag{S25-5}
$$

式中：$\rho$ 为重要性比率，$\tau_{\mathrm{sapo}}$ 为温度衰减系数，$f'(\rho)$ 为连续平滑门控系数。

<details><summary>展开详解与数值验算</summary>

1. 三点精确导数为 **`[1.0, 0.75, 0.4375]`**（$1, 3/4, 7/16$），FD 误差 **`1.0483e-10`**。
2. 越界 $\rho = 1.5$ 处，硬裁剪四法 `grpo / dapo / dr_grpo / gspo` 全归 **`0.0`**，连续两法 `cispo = 0.134924`、`sapo = 0.148629` 保留非零探索梯度。

</details>

**易错点**：硬裁剪会直接清零越界反思词的梯度，CISPO 与 SAPO 则能平滑保留有效信号。

<a id="e25-10"></a>

### E25-10 · 三分布离策重要性比值漂移与截断 IS 校正

`[T2 推导 · V3 解析核验]` ｜ `python3 scripts/omni_lab.py run V3-E25-10 --trace`

**题干**：已知 $\pi_\theta = 0.4, \pi_{\mathrm{old}} = 0.2, \pi_{\mathrm{beh}} = 0.1$，按 [§25.5](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-5) 式 `(25-17)` 求朴素比值、真实离策比值、低估倍数与 $C_{\mathrm{is}} = 1.5$ 截断校正比值。

$$
\rho_{\mathrm{true}} = \frac{\pi_\theta}{\pi_{\mathrm{old}}} \cdot \frac{\pi_{\mathrm{old}}}{\pi_{\mathrm{beh}}}, \qquad \rho_{\mathrm{capped}} = \rho_{\mathrm{naive}} \cdot \min(w_{\mathrm{stale}}, C_{\mathrm{is}}) \tag{S25-6}
$$

式中：$\pi_{\mathrm{beh}}$ 为推理行为策略，$w_{\mathrm{stale}}$ 为训练与推理失配比，$C_{\mathrm{is}}$ 为截断上限。

<details><summary>展开详解与数值验算</summary>

朴素比值 **`2.00`** 相对真实比值 **`4.00`** 低估 **`2.0×`**；失配权重 `2.0` 经 $C_{\mathrm{is}} = 1.5$ 截断后，校正比值 **`3.0`**。

</details>

**易错点**：异步推理侧须记录真实 `rollout_logprob`，否则训练侧重算 $\pi_{\mathrm{old}}$ 会掩盖量化漂移。

<a id="e25-11"></a>

### E25-11 · DAPO 动态过采样过滤与 Dr.GRPO 长度偏差消除

`[T3 实验 · V3 内核实跑]` ｜ `python3 scripts/omni_lab.py run V3-E25-11 --trace`

**题干**：按式 `(25-10)`～`(25-12)` 验证 DAPO 全对组过滤、$p = 0.8, G = 8$ 有效留存率与过采样倍率，及短对（48 tok）与长错（320 tok）在 GRPO 与 Dr.GRPO 下的单 token 梯度比。

$$
U_{\mathrm{eff}}(p, G) = 1 - p^G - (1 - p)^G, \qquad M_{\mathrm{over}} = \frac{1}{U_{\mathrm{eff}}(p, G)} \tag{S25-7}
$$

式中：$U_{\mathrm{eff}}$ 为非平局有效组留存率，$M_{\mathrm{over}}$ 为动态过采样倍率。

<details><summary>展开详解与数值验算</summary>

全对组自动丢弃（`tie_group_dropped = True`）；留存率 **`0.832225`**、过采样倍率 **`1.201598×`**；长错/短对单 token 梯度比在 GRPO 为 **`0.1500`**（严重偏轻），Dr.GRPO 精确恢复 **`1.0000`**。

</details>

**易错点**：标准 GRPO 按句长均值化会在数学上奖励错答凑字数摊薄惩罚，需换固定分母 $C_{\max}$。

<a id="e25-12"></a>

### E25-12 · GSPO 序列级几何均值比值与 $\varepsilon = 4 \times 10^{-4}$ 窄裁剪

`[T2 推导 · V3 内核实跑]` ｜ `python3 scripts/omni_lab.py run V3-E25-12 --trace`

**题干**：对 10-token 轨迹（奖励 `[1, 0]`）按式 `(25-13)`～`(25-14)` 验证 GSPO 默认窄窗 `4e-4` 在均值偏移 `+1e-3` 与 `+2e-4` 下的裁剪行为。

$$
\frac{\pi_\theta(y_j \mid x)}{\pi_{\mathrm{old}}(y_j \mid x)} = \bigl(s_j(\theta)\bigr)^{L_j} \le (1 + \varepsilon_{\mathrm{GSPO}})^{L_j} \tag{S25-8}
$$

式中：$s_j(\theta)$ 为几何均值比率，$\varepsilon_{\mathrm{GSPO}} = 4 \times 10^{-4}$ 为窄裁剪阈值，$L_j$ 为句长。

<details><summary>展开详解与数值验算</summary>

默认阈值 `[0.0004, 0.0004]`；偏移 `+1e-3` 得 $s_j = \mathbf{1.001001} > 1.0004$，梯度精确归零 **`0.0`**；偏移 `+2e-4` 得 $s_j = \mathbf{1.0002} \le 1.0004$，保留活跃梯度 **`0.05001`**。

</details>

**易错点**：不要把 token 级 `0.20` 裁剪阈值照搬到序列级 GSPO，否则 $L$ 次幂会让信任域失效。

---

## 正文章尾思考题补充点拨

- **[`q-e25-01`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1)（零方差空转表与基线无偏性）**：$P_{\mathrm{collapse}} = p^G + (1 - p)^G$ 在 $G = 4/8/16$ 下，$p = 0.50$ 为 `12.50% / 0.78% / 0.003%`，$p = 0.80$ 为 `41.12% / 16.78% / 2.81%`，$p = 0.95$ 为 `81.45% / 66.34% / 44.01%`。因与动作无关的基线满足 $\mathbb{E}_{y\sim\pi_\theta}[b(x)\nabla_\theta\ln\pi_\theta(y\mid x)] = b(x)\nabla_\theta\sum_y\pi_\theta(y\mid x) = 0$，减去 $b(x)$ 严格不改期望梯度。
- **[`q-e25-02`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1)（`G35` $\pi_\theta = [0.9, 0.1]$ 方向反转与 `.detach()` 陷阱）**：取 $\pi_\theta = [0.9, 0.1], \pi_{\mathrm{ref}} = [0.5, 0.5]$ 对 logit $z$ 求导：直接对 `k3` 自动微分得前向 KL 梯度 $p_1 - q_1 = \mathbf{0.4000}$，真实反向 KL 梯度为 $p_1 p_2\ln\frac{p_1 q_2}{p_2 q_1} = 0.09\ln 9 \approx \mathbf{0.1978}$，前者为后者的 **`2.02×`**（`2.0228×`）。若把未 `.detach()` 的 `k3` 直接扣入优势 $A - \beta k_3$，自动微分会对 `k3` 额外求导并与采样权重导数符号相撞，进而引发方向反转或 KL 失控。
- **[`q-e25-03`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1)（`L = [2, 2, 2, 8]` 三法长度偏差对拍）**：回报 `R = [1, 1, 0, 0], C_max = 8` 下，GRPO 短错词梯度 **`-0.1250`**、长错词被稀释至 **`-0.03125`**（整句总罚均为 **`-0.2500`**）；DAPO 按全组总词数 `14` 归一，长短错词单步梯度均为 **`-0.0714`**（`-1/14`），短/长整句总罚 **`-0.1429 / -0.5714`**（`4×`）；Dr. GRPO 去标准差并固定分母 $G C_{\max} = 32$，长短错词单步梯度均为 **`-0.015625`**（`-1/64`），短/长整句总罚 **`-0.03125 / -0.1250`**（`4×`），与 `g35` 精确一致。
- **[`q-e25-04`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1)（GSPO 抵消与 `L = 250` 窄窗标度律）**：相邻两步对数偏移 `+1.5` 与 `-1.5` 的几何平均比率为 $\exp(0) = \mathbf{1.0}$ 精确抵消，算术平均则虚高至 $(e^{1.5} + e^{-1.5})/2 \approx \mathbf{2.352}$。在 `L = 250` 词思维链下，$\varepsilon_{\mathrm{GSPO}} = 4 \times 10^{-4}$ 对应整句比率上限 $(1 + 4\times 10^{-4})^{250} \approx \mathbf{1.105}$，误用 `0.20` 将膨胀至 $1.20^{250} \approx \mathbf{6.24 \times 10^{19}}$。
- **[`q-e25-05`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1)（CISPO 与 SAPO 在 $\rho = 1 + \ln 7$ 对拍）**：正优势 $\hat{A} = +1, \tau_{\mathrm{sapo}}^+ = 1.0$ 下，GRPO 与 DAPO 硬裁剪梯度均为 **`0.0`**；CISPO 截断权重至上界并保留对数概率梯度，系数为 **`1.28`**；SAPO 的软门控导数 $f'(\rho) = 7/16 = \mathbf{0.4375}$，乘上链式因子 $\rho$ 后对 $\ln\pi_\theta$ 的总系数为 $\rho f'(\rho) = (1 + \ln 7) \times 0.4375 \approx \mathbf{1.2888}$。SAPO 令 $\tau_{\mathrm{sapo}}^- > \tau_{\mathrm{sapo}}^+$ 是为更快衰减越界负优势推力，防止过度压低错词引发分布坍缩。
- **[`q-e25-06`](../chapters/27_audio-online-rl-optimizers-engines.md#sec-27-1)（`G = 8` 单卡显存核算与 $\eta_{\mathrm{drift}}$ 告警阈值）**：按式 `(25-18)` 将 `G = 4` 翻倍至 `G = 8`（`L = 2048`）：冻结基座与 LoRA 仍 `16.50 GiB`，KV 翻倍至 **`0.88 GiB`**，检查点激活翻倍至 **`4.92～8.80 GiB`**，单份 FP32 Logits 翻倍至 **`9.28 GiB`**；未分块前反向占 `2～3` 份（`18.56～27.84 GiB`），叠加反事实前向与分配器 `6.00～8.00 GiB` 后总峰值 **`46.86～62.02 GiB`**（仍在 `80 GiB` 内但余量收紧），开启 Chunked Log-Softmax 将 Logits 压至 `< 2.5 GiB` 后总峰值降至 **`30.80～36.67 GiB`**。三分布离策漂移监控 $|\ln \eta_{\mathrm{drift}}|$ 均值，突破 **`0.05`** 或触发大面积裁剪即告警，并切换 BF16 采样或启用 `[0.5, 2.0]` 截断校正与最大 `1` 步异步滞后。
