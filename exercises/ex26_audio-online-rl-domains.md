# 配套纯题解 · 第 26 章 · 音频在线强化学习（下）：Thinker 四大战场与可微奖励边界

🌐 **简体中文** ｜ [English](../exercises_en/ex26_audio-online-rl-domains.md)

> [第 26 章](../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md)独立纯题解（《卷七》），收录全部 **11** 题（`E26-01` ～ `E26-11`），同步覆盖正文章尾 `q-e26-01` ～ `q-e26-06` 核验。统一复现：`python3 scripts/omni_lab.py run <cli_spec_id> --trace`。

| 题号 | CLI 规格 | 题型与难度 | 核心主题与正文对照 |
|---|---|---|---|
| [E26-01](#e26-01) | `E13-05` | `[T4] ★` | DuplexPO 关键窗 FCDR 零语义泄漏与帕累托 |
| [E26-02](#e26-02) | `E13-06` | `[T4] ★` | MGRD 声学锚定拒绝筛选与捷径压制 |
| [E26-03](#e26-03) | `E13-08` | `[T4] ★` | 跨模态差异化学习率与全局裁剪 |
| [E26-04](#e26-04) | `E22-07` | `[T2]` | Audio-CoT 注意力稀释与零方差坍塌（[`q-e26-01`](../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md#sec-28-1)） |
| [E26-05](#e26-05) | `E22-08` | `[T1]` | TTS 单指标 reward hacking 与红线 2 告警 |
| [E26-06](#e26-06) | `V3-E26-06` | `[T3]` | MGRD 反事实双门控与 ATAR（[`q-e26-02`](../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md#sec-28-1)） |
| [E26-07](#e26-07) | `V3-E26-07` | `[T3]` | AudioRubrics 评分卡与确定性 tIoU（[`q-e26-06`](../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md#sec-28-1)） |
| [E26-08](#e26-08) | `V3-E26-08` | `[T3]` | DuplexPO 20 帧关键窗掩码（[`q-e26-05`](../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md#sec-28-1)） |
| [E26-09](#e26-09) | `V3-E26-09` | `[T3]` | DiffRO 多目标奖励与防 UTMOS 刷分 KL |
| [E26-10](#e26-10) | `V3-E26-10` | `[T2]` | RL 战域、SPEC-13 与 ASSET 权衡（[`q-e26-04`](../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md#sec-28-1)） |
| [E26-11](#e26-11) | `V3-E26-11` | `[T4] ★` | 防失明闸口、HalluAudio 与 CTC（[`q-e26-03`](../chapters/28_audio-online-rl-grounding-mgrd-selfsup.md#sec-28-1)） |

<a id="e26-01"></a>

### E26-01：`[T4 系统 · 零 GPU 仿真] ★` DuplexPO 关键窗口 FCDR 零语义泄漏与帕累托前沿

- **CLI**：`python3 scripts/omni_lab.py run E13-05 --trace`
- **题干**：4 条 10-token 全双工轨迹仅索引 `{2, 3, 4}` 属关键窗 $W_i$，余 7 位为语义位。起音误差 `[0, 1, 3, 6]`、拖尾 `[0, 1, 4, 8]`、喋喋不休 `[0, 0, 1, 2]`，掩码 `(1, 0, 1)`，权重 `(1.0, 0.8, 0.5, 0.25)`，衰减 `0.35`。算 $R_{\mathrm{FCD}}$、裁剪优势、窗外偏导泄漏及 50 步退让—推理终点。

$$
R_{\mathrm{FCD}}^{(i,k)}
= \lambda_{\mathrm{on}}\, m_{\mathrm{on}}^{(i)}\, e^{-\alpha_e \lvert e_{i,k}\rvert}
+ \lambda_{\mathrm{bc}}\, m_{\mathrm{bc}}^{(i)}\, R_{\mathrm{bc}}^{(i,k)}
- \lambda_{\mathrm{off}}\, m_{\mathrm{off}}^{(i)}\, n_{\mathrm{tail}}^{(i,k)}
- \lambda_{\mathrm{reg}}\, c_{\mathrm{reg}}^{(i,k)}
\tag{S26-1}
$$

式中 $\lambda_{\mathrm{on}}, \lambda_{\mathrm{bc}}, \lambda_{\mathrm{off}}, \lambda_{\mathrm{reg}}$ 为起音、回馈、拖尾与连麦权重，$m_{\mathrm{on}}^{(i)}, m_{\mathrm{bc}}^{(i)}, m_{\mathrm{off}}^{(i)}$ 为事件掩码，$\alpha_e$ 为起音偏差指数衰减系数，$R_{\mathrm{bc}}^{(i,k)}$ 为附和回馈得分，$e_{i,k}, n_{\mathrm{tail}}^{(i,k)}, c_{\mathrm{reg}}^{(i,k)}$ 分别为起音偏差、拖尾步与连麦数。

<details><summary>详解与验算</summary>

1. $m_{\mathrm{bc}}=0$ 使回馈归零，得 FCDR `[1.0000, 0.2047, -1.9001, -4.3775]`，优势 `[+1.0881, +0.7066, -0.3031, -1.4916]`（比率 `[0.9067, 1.0720]` 未裁剪）。
2. 窗内梯度范数 `0.085712`，窗外 28 位偏导 `0.0`；扩窗锁 `semantic_eval_mask` 后升至 `0.037487`。50 步模拟：全局 RL `97.09% / 69.08%`，DuplexPO `99.38% / 78.12%`（`+9.04 pp`）。

</details>

- **易错点**：扩窗检验泄漏须锁 `semantic_eval_mask`，否则补集为空会掩盖真实漂移。

<a id="e26-02"></a>

### E26-02：`[T4 系统 · 零 GPU 仿真] ★` MGRD 声学锚定拒绝筛选与文本捷径优势压制

- **CLI**：`python3 scripts/omni_lab.py run E13-06 --trace`
- **题干**：8 条音频轨迹中 5 条答对且合规（前 3 条声学锚定 `0.92, 0.85, 0.78`，后 2 条文本捷径 `0.22, 0.18`），3 条答错（`0.60, 0.30, 0.15`，末条格式错）。取 $\theta_g = 0.65, \lambda_g = 0.60, \lambda_{\mathrm{fmt}} = 0.20$，比较朴素筛选与 MGRD，并验 $\lambda_g = 1.5$。

$$
r_j = r_{\mathrm{acc},j} + \lambda_g\, g_j + \lambda_{\mathrm{fmt}}\, f_j,
\qquad
\frac{4}{3} \approx 1.33 < \lambda_g < 2.50
\tag{S26-2}
$$

式中 $r_{\mathrm{acc},j}, g_j, f_j$ 分别为正确性、声学锚定度与格式项，$\lambda_g, \lambda_{\mathrm{fmt}}$ 分别为声学锚定权重与格式权重，$(4/3, 2.50)$ 为抑制捷径且不奖错答的有效窗。

<details><summary>详解与验算</summary>

1. 朴素保留 5 条（均锚定 `0.5900`，真声学与捷径均优势 `+0.7746`）；MGRD 拦截 2 条捷径，留 3 条真声学（均锚定 `0.8500`）。
2. $\lambda_g = 0.60$ 时真声学 `+0.9884`、捷径 `+0.3565`；提至 $\lambda_g = 1.50$ 后捷径翻负至 `-0.0611`。

</details>

- **易错点**：$\lambda_g > 2.50$ 会让高锚定错答反超低锚定正确轨迹。

<a id="e26-03"></a>

### E26-03：`[T4 系统 · 零 GPU 仿真] ★` 跨模态差异化学习率与全局梯度范数裁剪稳定分析

- **CLI**：`python3 scripts/omni_lab.py run E13-08 --trace`
- **题干**：三模块二次损失曲率为投影器 `4`、编码器 `35`、LLM `180`，初偏 `3.5 / 1.0 / 0.25`，噪声标准差 `0.15`，40 步 SGD。对比统一 `0.08` 与差异化 `0.08 / 0.015 / 0.004` + 全局裁剪 `12.0`，并预判 LLM 调至 `0.012`。

$$
0 < \eta_m < \frac{2}{H_m},
\qquad
\tilde{\mathbf{g}} = \mathbf{g} \cdot \min\!\left(1,\; \frac{g_{\max}}{\lVert \mathbf{g} \rVert_2}\right)
\tag{S26-3}
$$

式中 $\eta_m, H_m$ 为第 $m$ 模块学习率与局部曲率，$\mathbf{g}$ 为全局拼接梯度，$g_{\max}$ 为范数裁剪上限。

<details><summary>详解与验算</summary>

1. $\mathcal{L}_0 = 47.6250$，三模块上限 `< 0.50 / < 0.0571 / < 0.0111`。
2. 统一 `0.08` 令 LLM 步长因子 `14.4 >> 2`，40 步发散至 `3.24e+44`；差异化 + 裁剪 `12.0`（前 7 步触发）控 LLM 最大位移 `0.0367`、终损 `0.0003`；调至 `0.012 > 0.0111` 将再发散。

</details>

- **易错点**：不可用投影器大学习率统一驱动高曲率预训练 LLM。

<a id="e26-04"></a>

### E26-04：`[T2 推导 · 诊断核验]` Audio-CoT 注意力稀释与 GRPO 零方差坍塌联合诊断

- **CLI**：`python3 scripts/omni_lab.py run E22-07 --trace`
- **题干**：（1）CLI 核验：$G = 8$ 下算 $p = 0.50 / 0.95$ 零方差坍塌率，及 $N_{\mathrm{aud}} = 100$ 在 $L_{\mathrm{cot}} = 40 / 900$ 的等权音频占比；（2）正文 `q-e26-01`：`6 s` `12.5 Hz`（$L_a = 75$）、$\Delta z = \ln 4$，求 $L_t \in \{100, 500, 2000\}$ 音频注意力占比。

$$
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G,
\qquad
\alpha_{\mathrm{aud}}(L_t) = \frac{L_a}{L_a + L_t\, e^{\Delta z}}
\tag{S26-4}
$$

式中 $p$ 为单次答对率，$G$ 为组大小，$L_a, L_t$ 为音频与文本思维链长度，$\Delta z$ 为跨模态注意力 logit 间隙。

<details><summary>详解与验算</summary>

1. CLI：$P_{\mathrm{collapse}}(0.50,8)=0.78\%$、$(0.95,8)=66.34\%$；等权占比由 `71.43%` 跌至 `10.00%`，触发 `GRPO_ZERO_VARIANCE_COLLAPSE`。
2. `q-e26-01`：$e^{\Delta z}=4$，得 $L_t=100/500/2000$ 占比 `15.79% / 3.61% / 0.93%`，冗长思维链诱发倒置缩放。

</details>

- **易错点**：漏加全错项 $(1-p)^G$ 会在 $p=0.50$ 处少算一半坍塌率。

<a id="e26-05"></a>

### E26-05：`[T1 热身 · 机理仿真]` TTS 单指标 reward hacking 与红线 2 复合告警

- **CLI**：`python3 scripts/omni_lab.py run E22-08 --trace`
- **题干**：仅用冻结 ASR 离线 WER 作单奖励，WER 从 `17.73%` 降至 `2.87%`，真人盲听韵律 MOS 从 `4.15` 跌至 `3.27`。算两项差值并阐明红线 2 告警机理。

<details><summary>参考详解与数值验算</summary>

1. $\Delta\mathrm{WER} = -14.86\ \mathrm{pp}$，但盲听 MOS 同步暴跌 `0.88` 分，触发 `REWARD_HACKING_PROSODY_COLLAPSE`（`red_line_2_alarm = True`）。
2. 模型借放慢语速与压平基频讨好冻结 ASR 而退化成念经腔；须换“WER + 韵律 + `SIM-o` + KL 锚定”复合奖励并以同面板盲听 CMOS 把关。

</details>

- **一句话易错点**：单看自动 WER 看板发版会把机械顿读退化模型误判为性能跃升。

<a id="e26-06"></a>

### E26-06：`[T3 实验 · 零 GPU 核验]` MGRD 反事实遮音双门控与 ATAR 声学归因比计算

- **CLI**：`python3 scripts/omni_lab.py run V3-E26-06 --trace`
- **题干**：（1）CLI：完整奖励 `[1.0, 1.0, -1.0, -1.0]`、遮音 `[-1.0, 1.0, -1.0, -1.0]`、接地 `[0.90, 0.25, 0.40, 0.30]`（$\theta_g = 0.50$），求门控后奖励、`ATAR` 与捷径率；（2）正文 `q-e26-02`：完整 `[+1, +1, +1, -1]`、遮音 `[-1, +1, +1, -1]`、接地 `[0.85, 0.20, 0.30, 0.40]`，对比门控前后 `ddof=0` 优势。

$$
r_j^{\mathrm{MGRD}} =
\begin{cases}
r_{\mathrm{aud}}(y_j)\cdot \mathbb{I}\!\bigl(r_{\mathrm{aud}}(y_j) - r_{\mathrm{blind}}(y_j) > 0\bigr)\cdot \mathbb{I}\!\bigl(g_j \ge \theta_g\bigr), & r_{\mathrm{aud}}(y_j) > 0 \\
r_{\mathrm{aud}}(y_j), & r_{\mathrm{aud}}(y_j) \le 0
\end{cases}
\tag{S26-5}
$$

式中 $r_{\mathrm{aud}}, r_{\mathrm{blind}}$ 分别为正常与遮音回报，$g_j$ 为声学接地分，$\theta_g$ 为接地门槛。

<details><summary>参考详解与数值验算</summary>

1. CLI 实测：轨迹 1 通过双门保 `+1.0`，轨迹 2 遮音仍对且接地不足被清零，负样本保 `-1.0`，得 `[1.0, 0.0, -1.0, -1.0]`，拦截 `1` 条捷径，`ATAR = 0.50`、捷径率 `0.50`。
2. `q-e26-02` 复算：仅第 1 条过双门，`ATAR = 1/3 = 33.33%`，门控后 `[+1.0, 0.0, 0.0, -1.0]`；`ddof=0` 优势由 `[+0.5774, +0.5774, +0.5774, -1.7321]` 重塑为 `[+1.4142, 0.0, 0.0, -1.4142]`。

</details>

- **一句话易错点**：负奖励样本不可乘双门控置零，否则会错误减轻错答惩罚。

<a id="e26-07"></a>

### E26-07：`[T3 实验 · 零 GPU 核验]` AudioRubrics 正负加权评分卡、超长线性惩罚与确定性 tIoU 校验

- **CLI**：`python3 scripts/omni_lab.py run V3-E26-07 --trace`
- **题干**：基于 `SPEC-14`：（1）算 BLAB 真值 `[2234.0, 2241.0] s` 与预测 `[2234.6, 2240.5] s` 的 `tIoU`；（2）算正权 `0.35 / 0.35 / 0.30` 与负罚 `-0.60 / -0.50 / -0.30` 下 A/B/C 净分及 180 vs 120 Token 线性罚项；（3）答 `q-e26-06` 车载 4 维评分卡设计。

$$
\mathrm{tIoU} = \frac{\max\!\bigl(0,\; \min(t_e, t_e^*) - \max(t_s, t_s^*)\bigr)}{(t_e - t_s) + (t_e^* - t_s^*) - \mathrm{inter}},
\qquad
P_{\mathrm{len}}(L) = \max\!\bigl(P_{\min},\; -\alpha_{\mathrm{len}}\max(0, L - L_{\mathrm{bud}})\bigr)
\tag{S26-6}
$$

式中 $[t_s^*, t_e^*], [t_s, t_e]$ 为真实与预测区间，$\mathrm{inter}$ 为交集时长，$L, L_{\mathrm{bud}}$ 为实际与预算长度，$\alpha_{\mathrm{len}}, P_{\min}$ 为超长斜率与封底罚值。

<details><summary>参考详解与数值验算</summary>

1. 交集 `5.9 s`、并集 `7.0 s`，$\mathrm{tIoU} = 5.9 / 7.0 = \mathbf{0.8429} \ge 0.50$。
2. 正权和 `1.0`，三轨迹净分：A `1.0`、B（幻觉）`0.7 - 0.6 = 0.1`、C（盲答）`0.3 - 0.5 = -0.2`；超 60 Token 按 `-0.005`/Token 封顶得 `-0.30`。`q-e26-06` 车载评分卡可用“导航槽位 `0.35` + 免分心简短 `0.25` + 紧急情绪共情 `0.20` + 路况接地 `0.20`”叠幻觉 `-0.60` / 啰嗦 `-0.30` 负罚。

</details>

- **一句话易错点**：预测完全落入真值内时并集等于真值长 `7.0 s`，不可误将两区间直接相加作分母。

<a id="e26-08"></a>

### E26-08：`[T3 实验 · 零 GPU 核验]` DuplexPO 20 帧全双工关键窗梯度掩码与非关键帧零梯度核验

- **CLI**：`python3 scripts/omni_lab.py run V3-E26-08 --trace`
- **题干**：20 帧全双工仿真（种子 `20262608`，优势 `1.25`）设关键窗 `[10, 13]`。核验非关键帧最大绝对梯度与窗内梯度范数，并答 `q-e26-05`：为何仍须保留全局 KL 锚定并复检 OpenBookQA？

<details><summary>参考详解与数值验算</summary>

1. 关键窗 `[10, 11, 12, 13]` 共 `4` 帧，非关键 16 帧最大绝对策略梯度精确为 `0.0`，关键窗梯度 L2 范数 `5.873832`（`strict_isolation_verified = True`）。
2. `q-e26-05` 根因：零掩码只阻断非关键帧直接反传，但主干权重在全时间步共享，多步更新仍引发间接表示漂移，故须保留全局 KL 锚定并复检 OpenBookQA / MMSU。

</details>

- **一句话易错点**：局部时间步零梯度不等价于共享参数空间的零知识遗忘。

<a id="e26-09"></a>

### E26-09：`[T3 实验 · 零 GPU 核验]` DiffRO 多目标声学奖励与防 UTMOS 单指标刷分 KL 约束验证

- **CLI**：`python3 scripts/omni_lab.py run V3-E26-09 --trace`
- **题干**：4 候选 `[WER, SIM-o, UTMOS, KL]` 为 `[0.04, 0.86, 4.15, 0.18]`、`[0.08, 0.80, 4.05, 0.22]`、`[0.22, 0.58, 4.45, 2.40]`、`[0.05, 0.84, 4.10, 0.20]`。权重 `0.50 / 0.35 / 0.15`、$\beta_{\mathrm{KL}} = 0.25$，比对单 UTMOS 与复合分赢家，并界定外接商用 TTS 边界。

$$
R_{\mathrm{DiffRO}}
= w_{\mathrm{wer}}(1 - \mathrm{WER})
+ w_{\mathrm{sim}}\,\mathrm{SIM\text{-}o}
+ w_{\mathrm{mos}}\,\frac{\mathrm{UTMOS}}{5}
- \beta_{\mathrm{KL}}\,D_{\mathrm{KL}}
\tag{S26-7}
$$

式中 $w_{\mathrm{wer}}, w_{\mathrm{sim}}, w_{\mathrm{mos}}$ 为可懂度、音色与音质代理权重，$\beta_{\mathrm{KL}}$ 为 KL 惩罚系数，$D_{\mathrm{KL}}$ 以 nat 计量。

<details><summary>参考详解与数值验算</summary>

1. 单看 UTMOS 误选失真样本 2（`4.45` 但 WER `22%`、KL `2.40`）；代式 `(S26-7)` 得综合分 `[0.8605, 0.8065, 0.1265, 0.8420]`，稳健选样本 0（`reward_hacking_blocked = True`）。
2. 外接闭源商用流式 TTS 无权重与梯度入口，无需部署 DiffRO 或 DiffusionNFT，仅需对齐 Thinker 文本与韵律控制标签。

</details>

- **一句话易错点**：将 5 分制 UTMOS 未除以 `5` 直接与 `[0, 1]` 指标相加会暗中放大五倍权重。

<a id="e26-10"></a>

### E26-10：`[T2 推导 · 标本审计]` 音频 RL 战域分类与 SPEC-13 反事实遮音捷径过滤审计

- **CLI**：`python3 scripts/omni_lab.py run V3-E26-10 --trace`
- **题干**：审计 `SPEC-13` 3 组偏好对的反事实差值（门槛 `3.5`）与 `SPEC-14` 四大战域；并复算 `q-e26-04`：`ASSET` 中 $\lambda_{\mathrm{rate}} = 0.80$ 时方案 A/B/C 排序反转及 `AuTAgent` 成本 `0.15` 四类净奖。

<details><summary>详解与验算</summary>

1. `SPEC-13` 保留 2 组（`6.3, 5.7`）、剔除 1 组纯文本捷径（`0.2 < 3.5`）；`SPEC-14` 4 条覆盖理解、评分卡、全双工与生成四战域。
2. `q-e26-04`：$\lambda_{\mathrm{rate}}=0.80$ 时 A `0.15`、B `0.3484`、C 反得 `0.524` 逆袭第一；`AuTAgent` 成本 `0.15` 四类净奖 `+0.85 / -0.15 / -0.15 / -1.15`。

</details>

- **易错点**：未做反事实差值过滤的 DPO 会混入常识题并奖励听觉失明。

<a id="e26-11"></a>

### E26-11：`[T4 系统 · 上线闸口] ★` 防听觉失明联合上线闸口与 HalluAudio 伪前提拒答核查

- **CLI**：`python3 scripts/omni_lab.py run V3-E26-11 --trace`
- **题干**：核对 `SPEC-14` 伪前提样本 3 项核查与奖惩差，检验联合闸口（`ATAR >= 0.75` 且 `blind_drop >= 0.15` 且伪前提拒答）对 A（`0.88 / 0.42 / True`）与 B（`0.40 / 0.04 / False`）的裁定，并答 `q-e26-03`。

<details><summary>详解与验算</summary>

1. `rlvr_false_premise_003` 3 项全过，奖 `1.0` vs 罚 `-0.6`（差 `1.60`）；联合闸口放行 A、阻断盲答 B。
2. `q-e26-03`：`rb_t7_01..03.ogg` 须验原音答对、反事实改答且拒伪前提；冻结 `0.3B` `wav2vec2-CTC` 仅训练期离线算声学似然（推理期零延迟）并重罚静音插字。

</details>

- **易错点**：单看正确率会漏放伪前提迎合模型，上线须三条件做逻辑与门。
