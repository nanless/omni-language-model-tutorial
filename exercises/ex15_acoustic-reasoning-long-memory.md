# 独立题解 · 第 15 章 · 声学多跳推理、长上下文记忆与听觉工具调用

🌐 **简体中文** ｜ [English](../exercises_en/ex15_acoustic-reasoning-long-memory.md)

> 本分册归属《卷七 · 独立习题解析卷》，对应主干正文 [第 15 章 · 声学多跳推理、长上下文记忆与听觉工具调用](../chapters/26_acoustic-reasoning-tools-long-memory.md)，收录全部 **12** 道零 GPU 习题（`E15-01`～`E15-12`），公式统一使用 `S15-k` 独立编号并经 `omni_lab.py` 实跑核验。

| 题号 | 核心考点 | 难度 | CLI 路由 | 正文节 |
| :--- | :--- | :---: | :--- | :--- |
| [`E15-01`](#e15-01) | 反讽语音中文本捷径翻转的临界权重阈值 | ★☆☆☆ | `E07-09` | §15.1 |
| [`E15-02`](#e15-02) | 长声学思维链中的音频注意力质量衰减 | ★★☆☆ | `E07-10` | §15.2 |
| [`E15-03`](#e15-03) | 朴素长思维链倒置扩展对比 MGRD 正向扩展 | ★★☆☆ | `E07-11` | §15.2 / §15.3 |
| [`E15-04`](#e15-04) | 概念级 MGRD 声学锚定轨迹过滤器 | ★★☆☆ | `E07-12` | §15.3 |
| [`E15-05`](#e15-05) | Logit Lens 深度收敛与 LatentLens 幻觉诊断 | ★★★★ | `E07-14` | §15.3 |
| [`E15-06`](#e15-06) | 长上下文 RoPE 基数混用与高频退相干错相 | ★★★★ | `E21-13` | §15.2 / §15.5 |
| [`E15-07`](#e15-07) | 小时级长音频三层分层记忆 Token 预算守恒 | ★☆☆☆ | `V3-E15-07` | §15.5 |
| [`E15-08`](#e15-08) | SAKURA 多跳推理条件保持率与捷径蒙对率 | ★★☆☆ | `V3-E15-08` | §15.1 |
| [`E15-09`](#e15-09) | 长音频 `<think>` 链长与声学锚点覆盖门禁 | ★★☆☆ | `V3-E15-09` | §15.3 |
| [`E15-10`](#e15-10) | 物理对称 RoPE 注意力稀释与周期重注恢复 | ★★★☆ | `V3-E15-10` | §15.2 |
| [`E15-11`](#e15-11) | 反事实遮音筛选门禁 $\Delta_{\mathrm{blind}} \ge 0.25$ 判定 | ★★★☆ | `V3-E15-11` | §15.3 |
| [`E15-12`](#e15-12) | 局部回听工具（12.5 vs 100 Hz）与 5 帧合并守恒 | ★★★★ | `V3-E15-12` | §15.4 / §15.5 |

### 正文章尾思考题 ↔ 本册 CLI 题解双向导航

| 正文思考题锚点 | 本册对应题解 | 对应关系与说明 |
| :---: | :---: | :--- |
| [`q-e15-01`](../chapters/26_acoustic-reasoning-tools-long-memory.md#sec-26-1) | [`E15-02`](#e15-02) / [`E15-03`](#e15-03) | 同机理不同参数（`2` 音 + `k` 词 30 秒口算），详见文末点拨 |
| [`q-e15-02`](../chapters/26_acoustic-reasoning-tools-long-memory.md#sec-26-1) | [`E15-08`](#e15-08) | 同公式不同样本量（`1,000 / 840 / 462 / 420`），详见文末点拨 |
| [`q-e15-03`](../chapters/26_acoustic-reasoning-tools-long-memory.md#sec-26-1) | [`E15-10`](#e15-10) | 完全对应对称 RoPE 核偶对称性与 `4.30% / 14.32% / 35.68%` 对拍 |
| [`q-e15-04`](../chapters/26_acoustic-reasoning-tools-long-memory.md#sec-26-1) | [`E15-10`](#e15-10)（关联） | 独立推导题（对数包络对称项与底线正则导数），详见文末点拨 |
| [`q-e15-05`](../chapters/26_acoustic-reasoning-tools-long-memory.md#sec-26-1) | [`E15-04`](#e15-04) / [`E15-11`](#e15-11) | 同门禁不同样例（`A: 0.69 / B: 0.02 / C: 0.17`），详见文末点拨 |
| [`q-e15-06`](../chapters/26_acoustic-reasoning-tools-long-memory.md#sec-26-1) | [`E15-12`](#e15-12) | 延伸 `crop_and_zoom` `30 min` 省 `87.17%` 账本，详见文末点拨 |
| [`q-e15-07`](../chapters/26_acoustic-reasoning-tools-long-memory.md#sec-26-1) | [`E15-12`](#e15-12) | 延伸混合三段（`5×80 + 3×10 + 4×80 ms`）时间戳守恒，见文末点拨 |
| [`q-e15-08`](../chapters/26_acoustic-reasoning-tools-long-memory.md#sec-26-1) | [`E15-07`](#e15-07) / [`E15-12`](#e15-12) | 独立系统设计题（`2` 小时车载会议四引擎组合），详见文末点拨 |

---

<a id="e15-01"></a>

### E15-01：反讽语音中文本捷径翻转的临界权重阈值

**题型与难度**：纸笔推导与核验 · ★☆☆☆（Tier 1）｜**CLI**：`python3 scripts/omni_lab.py run E07-09 --trace`

**题干**：愤怒反讽三分类中 $\mathbf{z}_{\mathrm{aud}} = (2.4, -0.8, 0.2)^\top$、$\mathbf{z}_{\mathrm{txt}} = (-1.0, 3.0, 0.1)^\top$，融合 $\mathbf{z}(\alpha) = (1 - \alpha)\mathbf{z}_{\mathrm{aud}} + \alpha\mathbf{z}_{\mathrm{txt}}$。求翻转阈值 $\alpha^*$ 及 $\alpha \in \{0.35, 0.50, 0.70\}$ 预测类别。

$$
(1 - \alpha^*)\Delta_a = \alpha^*\Delta_t \implies \alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t} \tag{S15-1}
$$

式中，$\alpha^*$ 为预测类别发生翻转的临界文本权重，$\Delta_a = 2.4 - (-0.8) = 3.2$ 为声学正边距，$\Delta_t = 3.0 - (-1.0) = 4.0$ 为字面反超边距。

<details>
<summary>展开详解与数值验算</summary>

临界点 $\alpha^* = 3.2 / 7.2 = 4/9 \approx$ **`0.4444`**。$\alpha = 0.35$ 判类 **`0`**（正确）；$\alpha = 0.50$ 与 `0.70` 均已翻盘误判类 **`1`**。

</details>

**易错点**：误以为声文权重五五开（$\alpha = 0.50$）就能保住声音线索，忽视字面反超边距更大时早在 `0.4444` 处即已失守。

---

<a id="e15-02"></a>

### E15-02：长声学思维链中的音频注意力质量衰减

**题型与难度**：动力学推导 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run E07-10 --trace`

**题干**：取 $T_a = 200, \Delta_{\mathrm{mod}} = 1.6, \lambda_{\mathrm{echo}} = 0.004$，手算 $s = 20$ 与 $s = 500$ 的音频注意力 $A_{\mathrm{aud}}(s)$，并核验 $L_{\mathrm{cot}} \in \{0, 20, 60, 120, 250, 500\}$ 的全链均值与末端单步值。

$$
A_{\mathrm{aud}}(s) = \frac{T_a}{T_a + s \exp(\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s)}, \qquad \bar{A}_{\mathrm{aud}}(L) = \frac{1}{L+1}\sum_{s=0}^{L} A_{\mathrm{aud}}(s) \tag{S15-2}
$$

式中，$A_{\mathrm{aud}}(s)$ 为第 $s$ 步的音频注意力占比，$\bar{A}_{\mathrm{aud}}(L)$ 为长度 $L$ 思维链的均值占比，$T_a$ 为音频键数，$\Delta_{\mathrm{mod}}$ 为文本亲和偏置，$\lambda_{\mathrm{echo}}$ 为自回声系数。

<details>
<summary>展开详解与数值验算</summary>

$s = 20$ 得 **`0.6508`**，$s = 500$ 骤跌至 **`0.0108`**；全链均值序列 `[1.0000, 0.7964, 0.5791, 0.4114, 0.2496, 0.1381]`，末端单步 `[1.0000, 0.6508, 0.3461, 0.1723, 0.0561, 0.0108]`。

</details>

**易错点**：仅按词数占比 $200/700 \approx 28.6\%$ 估算音频注意力，忽略指数亲和与自回声项带来的 26 倍额外稀释。

---

<a id="e15-03"></a>

### E15-03：朴素长思维链倒置扩展对比 MGRD 正向扩展

**题型与难度**：动力学建模 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run E07-11 --trace`

**题干**：沿用 `E15-02` 参数，设 $p_{\mathrm{ideal}}(L) = 0.58 + 0.34(1 - e^{-L/45})$、$p_{\mathrm{surr}} = 0.42$ 与 $g_{\mathrm{MGRD}}(L) = \max(\bar{A}_{\mathrm{aud}}(L), 0.78)$。手算 $L = 400$ 处 MGRD 准确率，求出朴素峰位、倒置跌幅与净增益。

$$
\mathrm{Acc}(L) = g(L)\,p_{\mathrm{ideal}}(L) + \bigl(1 - g(L)\bigr)\,p_{\mathrm{surr}} \tag{S15-3}
$$

式中，$\mathrm{Acc}(L)$ 为思考链长 $L$ 下的期望准确率，$g(L)$ 为声学锚定度，$p_{\mathrm{ideal}}$ 为理想听音曲线，$p_{\mathrm{surr}}$ 为盲猜基线。

<details>
<summary>展开详解与数值验算</summary>

在 $L = 400$ 处 $p_{\mathrm{ideal}} \approx 0.91995$，MGRD 得 $0.78 \times 0.91995 + 0.22 \times 0.42 =$ **`0.8100`**；朴素链在 $L = 40$ 取采样峰 **`0.6613`**，至 $L = 400$ 跌至 **`0.5044`**（倒置降 **`-15.69 pp`**），MGRD 净胜 **`+30.55 pp`**。

</details>

**易错点**：照搬纯文本推理经验盲目拉长思考预算，未控声学锚定导致长链反比零思考更差。

---

<a id="e15-04"></a>

### E15-04：概念级 MGRD 声学锚定轨迹过滤器

**题型与难度**：数据筛选核算 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run E07-12 --trace`

**题干**：20 条候选链中 12 条答对（7 条高锚定 `0.88, 0.84, 0.79, 0.76, 0.91, 0.72, 0.82`，5 条低锚定 `0.21, 0.34, 0.18, 0.42, 0.29`）、8 条答错。在 $\theta_g = 0.65$ 下对比朴素过滤与 MGRD 双门控的保留数与均值。

$$
\mathcal{D}_{\mathrm{MGRD}} = \left\{\tau_i \;\middle|\; y_i = y_i^* \land g(\tau_i) \ge \theta_g\right\}, \qquad \bar{g} = \frac{1}{|\mathcal{D}|}\sum_{\tau \in \mathcal{D}} g(\tau) \tag{S15-4}
$$

式中，$\mathcal{D}_{\mathrm{MGRD}}$ 为筛选留存轨迹池，$\tau_i$ 为第 $i$ 条思维链，$y_i = y_i^*$ 为答对指示，$g(\tau_i)$ 为声学锚定度，$\theta_g = 0.65$ 为门控阈值，$\bar{g}$ 为留存池平均锚定度。

<details>
<summary>展开详解与数值验算</summary>

朴素过滤保留 `12` 条，均值 `7.16 / 12 =` **`0.5967`**；MGRD 剔除 `5` 条捷径保留 **`7`** 条，均值跃升至 `5.72 / 7 =` **`0.8171`**（净升 **`+0.2204`**）。

</details>

**易错点**：仅用答案对错做自蒸馏筛选，将文本盲猜蒙对的伪推理链反复喂回模型。

---

<a id="e15-05"></a>

### E15-05：Logit Lens 深度收敛与 LatentLens 幻觉诊断

**题型与难度**：机理诊断 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run E07-14 --trace`

**题干**：核验 6 层 Logit Lens Top-1 与 KL 收敛；对 8 帧音频（第 2～4 帧警报 `(0.88, 0.04, 0.04, 0.04)`，余 5 帧背景 `(0.10, 0.10, 0.10, 0.70)`），注意力权重 `(0.04, 0.06, 0.28, 0.32, 0.20, 0.05, 0.03, 0.02)`，幻觉输出 $\mathbf{p}_{\mathrm{dec}} = (0.08, 0.07, 0.80, 0.05)$，求警报注意力总量、对齐余弦与 JSD。

$$
\mathbf{q}_{\mathrm{att}} = \sum_{t=0}^{T-1}\alpha_t \mathbf{q}_t, \qquad \mathrm{JSD}(\mathbf{q}_{\mathrm{att}} \,\|\, \mathbf{p}_{\mathrm{dec}}) = \frac{1}{2}D_{\mathrm{KL}}(\mathbf{q}_{\mathrm{att}} \,\|\, \mathbf{m}) + \frac{1}{2}D_{\mathrm{KL}}(\mathbf{p}_{\mathrm{dec}} \,\|\, \mathbf{m}) \tag{S15-5}
$$

式中，$\mathbf{q}_{\mathrm{att}}$ 为注意力加权声学语义分布，$\mathbf{p}_{\mathrm{dec}}$ 为解码器输出分布，$\alpha_t$ 为第 $t$ 帧注意力权重，$\mathbf{q}_t$ 为帧语义分布，$\mathbf{m} = (\mathbf{q}_{\mathrm{att}} + \mathbf{p}_{\mathrm{dec}})/2$ 为均值分布。

<details>
<summary>展开详解与数值验算</summary>

Logit Lens Top-1 为 `[1, 1, 0, 0, 0, 0]`，KL 由 **`4.1672`** 降至 **`0.0`**。警报帧获 **`0.8000`** 注意力，$\mathbf{q}_{\mathrm{att}} = (0.724, 0.052, 0.052, 0.172)$，但与幻觉输出余弦仅 **`0.1848`**、JSD 高达 **`0.3642 nats`**。

</details>

**易错点**：见注意力集中在警报帧（`0.80`）便断定模型未幻觉，忽略深层语言先验覆写输出。

---

<a id="e15-06"></a>

### E15-06：长上下文 RoPE 基数混用与高频退相干错相

**题型与难度**：长窗位置编码排错 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run E21-13 --trace`

**题干**：$d = 64$ 头中用种子 `2026` 生成 `q = k`，对比 $\theta_{\mathrm{base}} = 10^6$ 与 $10^4$ 在滞后 `1,024 / 3,000` 步的自点积，及同基数与混基数（查 $10^6$、键 $10^4$）在位置 `100` 与 `500` 的零滞后点积差。

$$
\phi_i(m, n) = \bigl(\omega_i^{(q)} - \omega_i^{(k)}\bigr) m + \omega_i^{(k)}(m - n) \tag{S15-6}
$$

式中，$\phi_i(m, n)$ 为第 $i$ 旋转对在位置 $(m, n)$ 的相对相位角，$\omega_i = \theta_{\mathrm{base}}^{-2i/d}$ 为角频率，$d = 64$ 为单头维度，$m, n$ 为查询与键位置。

<details>
<summary>展开详解与数值验算</summary>

$\theta_{\mathrm{base}} = 10^6$ 在滞后 `1,024 / 3,000` 步自点积为 **`+0.703245 / +0.635807`**，而 $10^4$ 退化至 **`+0.382638 / -0.164554`**。同基数平移差严格 **`0.0`**，混基数在 `100 / 500` 处残留错相误差 **`0.039195`**。

</details>

**易错点**：推理引擎未与权重逐字锁定 `rope_theta`，默认回退 `10000` 引发远程相关翻负。

---

<a id="e15-07"></a>

### E15-07：小时级长音频三层分层记忆 Token 预算守恒

**题型与难度**：内存预算核算 · ★☆☆☆（Tier 1）｜**CLI**：`python3 scripts/omni_lab.py run V3-E15-07 --trace`

**题干**：1 小时 `12.5 Hz` 录音采用三层记忆：最近 `2 min` 全帧工作记忆 + 前 `58 min` 按 `16×` 压缩摘要（向上取整）+ `64` 条 `8`-token 锚点索引。求原始长度、三层合计、压缩比及是否适配 `8,192` 窗。

$$
N_{\mathrm{hier}} = f_r T_{\mathrm{work}} + \left\lceil \frac{f_r T_{\mathrm{hist}}}{c_{\mathrm{sum}}} \right\rceil + K_{\mathrm{anc}} L_{\mathrm{anc}}, \qquad R_{\mathrm{comp}} = \frac{f_r T_{\mathrm{tot}}}{N_{\mathrm{hier}}} \tag{S15-7}
$$

式中，$N_{\mathrm{hier}}$ 为三层分层记忆总 token 数，$R_{\mathrm{comp}}$ 为压缩比，$f_r = 12.5\ \mathrm{Hz}$ 为帧率，$T_{\mathrm{tot}} = 3{,}600\ \mathrm{s}$、$T_{\mathrm{work}} = 120\ \mathrm{s}$、$T_{\mathrm{hist}} = 3{,}480\ \mathrm{s}$ 为总时长、工作窗与历史段，$c_{\mathrm{sum}} = 16$ 为摘要压缩率，$K_{\mathrm{anc}} = 64, L_{\mathrm{anc}} = 8$ 为锚点数与单锚点长度。

<details>
<summary>展开详解与数值验算</summary>

原始 **`45,000`** token；分层为 `1,500 + 2,719 + 512 =` **`4,731`** token，压缩比 **`9.5117×`**，轻松装入 `8,192` 窗。

</details>

**易错点**：计算历史摘要时按完整 60 分钟重复计入最近 2 分钟，或误用向下取整截断余帧。

---

<a id="e15-08"></a>

### E15-08：SAKURA 多跳推理条件保持率与捷径蒙对率

**题型与难度**：多跳防伪审计 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run V3-E15-08 --trace`

**题干**：20 题中模型 A 与 B 跳 1 均对 14 错 6；跳 2 上模型 A 对 `12/14`（跳 1 对）与 `1/6`（跳 1 错），模型 B 对 `7/14` 与 `5/6`。对比跳 2 边际分、条件保持率与错跳 1 蒙对率。

$$
\rho_{\mathrm{hop}} = P(h_2 = 1 \mid h_1 = 1) = \frac{N_{11}}{N_{1\cdot}}, \qquad p_{\mathrm{lucky}} = P(h_2 = 1 \mid h_1 = 0) = \frac{N_{01}}{N_{0\cdot}} \tag{S15-8}
$$

式中，$\rho_{\mathrm{hop}}$ 为多跳条件保持率，$p_{\mathrm{lucky}}$ 为错感知蒙对率，$h_1, h_2 \in \{0, 1\}$ 为两跳对错指示，$N_{11}, N_{1\cdot}$ 与 $N_{01}, N_{0\cdot}$ 为对应列联表计数。

<details>
<summary>展开详解与数值验算</summary>

两模型跳 1 均为 `0.7000`，跳 2 边际仅差 `5 pp`（`0.6500` vs `0.6000`）；但模型 A 条件保持率 **`0.8571`**、错感知蒙对 **`0.1667`**，而模型 B 条件保持率仅 **`0.5000`**、错感知蒙对高达 **`0.8333`**（触发捷径警报）。

</details>

**易错点**：只报多跳边际总分不拆 `hop1=1` 与 `hop1=0` 条件分支，掩盖捷径模型虚高分数。

---

<a id="e15-09"></a>

### E15-09：长音频 `<think>` 链长与声学锚点覆盖门禁

**题型与难度**：推理门禁审计 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run V3-E15-09 --trace`

**题干**：门禁要求声学锚点 $\ge 2$ 且长度 $\le 400$ token，审计 `c1`（180 / 3 锚点）、`c2`（620 / 0 锚点）、`c3`（240 / 2 锚点）三条链。

$$
\mathrm{Pass}(c) = \mathbb{I}\bigl(A(c) \ge A_{\min}\bigr)\cdot \mathbb{I}\bigl(L(c) \le L_{\max}\bigr) \tag{S15-9}
$$

式中，$\mathrm{Pass}(c) \in \{0, 1\}$ 为候选链 $c$ 的放行判定，$A(c)$ 为声学证据锚点数，$L(c)$ 为思考链长度，$A_{\min} = 2, L_{\max} = 400$ 为最小锚点数与最大长度上限。

<details>
<summary>展开详解与数值验算</summary>

实测 **`2/3`** 通过（`c1, c3`），无声学锚点的超长链 **`c2`** 被精准拦截。

</details>

**易错点**：以思考链长度正比给奖励而未强制声学锚点覆盖，诱导模型靠空洞复述凑字数。

---

<a id="e15-10"></a>

### E15-10：物理对称 RoPE 注意力稀释与周期重注恢复

**题型与难度**：对称核与重注仿真 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run V3-E15-10 --trace`

**题干**：验证对称 RoPE 核偶对称性 $K_{\mathrm{rope}}(\Delta) \equiv K_{\mathrm{rope}}(-\Delta)$；仿真 $k \in \{10, 100, 400\}$ 基线音频注意力份额，及 $k = 400$ 周期重注加偏置后的恢复份额与净增益。

$$
K_{\mathrm{rope}}(\Delta) = \frac{1}{d/2}\sum_{i=0}^{d/2-1}\cos(\omega_i \Delta) = K_{\mathrm{rope}}(-\Delta), \qquad \Delta_{\mathrm{rec}} = A_{\mathrm{reinj+bias}}(400) - A_{\mathrm{base}}(400) \tag{S15-10}
$$

式中，$K_{\mathrm{rope}}(\Delta)$ 为相对距离 $\Delta$ 处的对称 RoPE 相关核，$d$ 为单注意力头维度，$\omega_i$ 为第 $i$ 组旋转对的 RoPE 角频率，$A_{\mathrm{base}}(400)$ 与 $A_{\mathrm{reinj+bias}}(400)$ 为 $k = 400$ 时基线与重注加偏置后的音频注意力份额，$\Delta_{\mathrm{rec}}$ 为干预净增益。

<details>
<summary>展开详解与数值验算</summary>

核对称误差严格 **`0.0`**；基线份额呈严格单调衰减：**`0.584269 -> 0.150283 -> 0.043009`**；`k = 400` 启用周期重注加偏置后恢复至 **`0.356790`**，净回升 **`+0.313781`**。

</details>

**易错点**：只对音频键加距离衰减却忽略历史思考词同样服从对称衰减，会错误低估文本自回声主导效应。

---

<a id="e15-11"></a>

### E15-11：反事实遮音筛选门禁 $\Delta_{\mathrm{blind}} \ge 0.25$ 判定

**题型与难度**：反事实因果门禁 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run V3-E15-11 --trace`

**题干**：按 $\Delta_{\mathrm{blind}} = P_{\mathrm{orig}} - \max(P_0, P_{\mathrm{noise}}) \ge 0.25$ 审计三例：真听音 `(0.91, 0.28, 0.31)`、文本盲猜 `(0.88, 0.84, 0.82)`、边界样本 `(0.62, 0.40, 0.45)`。

$$
\Delta_{\mathrm{blind}} = P(y^* \mid \mathbf{a}, q) - \max\!\bigl(P(y^* \mid \mathbf{0}, q),\ P(y^* \mid \boldsymbol{\epsilon}, q)\bigr) \ge 0.25 \tag{S15-11}
$$

式中，$\Delta_{\mathrm{blind}}$ 为反事实遮音置信差，$y^*$ 为标准答案，$q$ 为文本提问，$\mathbf{a}, \mathbf{0}, \boldsymbol{\epsilon}$ 分别为原声、全零静音与白噪声输入。

<details>
<summary>展开详解与数值验算</summary>

三例得分依次为 **`0.6000`**（放行）、**`0.0400`**（拦截盲猜）与 **`0.1700`**（拦截边界样本）。

</details>

**易错点**：只测全零静音不测等能量白噪声，容易放过仅凭“输入非零”表面特征过关的假听音模型。

---

<a id="e15-12"></a>

### E15-12：局部回听工具（12.5 vs 100 Hz）与 5 帧合并守恒

**题型与难度**：时域分辨力与守恒 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run V3-E15-12 --trace`

**题干**：对比 `12.5 Hz` 粗扫与 `100 Hz` 局部回听对短间隔双脉冲的分辨峰数；将 `5` 帧 `80 ms` 稳态帧按阈值 `0.95` 动态合并，核验合并后帧数与总时长守恒。

$$
\Delta t_{\mathrm{super}} = \sum_{j \in \mathcal{G}} \Delta t_j, \qquad \sum_{k=1}^{K'} \Delta t_{\mathrm{super}, k} \equiv \sum_{t=1}^{T} \Delta t_t \tag{S15-12}
$$

式中，$\Delta t_{\mathrm{super}}$ 为超级帧的物理跨度，$\mathcal{G}$ 为合并为同一超级帧的相邻相似帧集合，$\Delta t_j$ 为原帧跨度，$K'$ 与 $T$ 分别为合并后与合并前帧数。

<details>
<summary>展开详解与数值验算</summary>

`12.5 Hz`（`80 ms` 步长）仅分辨 **`1`** 峰，切至 `100 Hz` 清晰分辨 **`2`** 峰；5 帧合并为 **`1`** 个超级帧，总时长精确守恒 **`400.0 ms`**（误差 `< 1e-12`）。

</details>

**易错点**：直接丢弃冗余帧而不把被合并时长累加进时间戳元数据，引发下游秒级事件定位系统性漂移。

---

## 正文章尾思考题补充点拨

<details>
<summary>展开正文章尾思考题补充点拨（变参与独立题手算要点）</summary>

- **`q-e15-01`（倒置缩放 30 秒口算与四因素）**：按 $A_{\mathrm{aud}}(k) = 2/(2 + 4.5k)$ 手算：$k = 2$ 得 $2/11 \approx \mathbf{18.18\%}$，$k = 20$ 得 $2/92 \approx \mathbf{2.17\%}$，$k = 100$ 骤跌至 $2/452 \approx \mathbf{0.44\%}$（精确 $e^{1.5} \approx 4.4817$ 依次为 `18.24% / 2.18% / 0.44%`）。叠加对称 RoPE 远程衰减、持续增长的文本键数、跨模态亲和偏置与文本自回声四重放大，链长超过拐点 $L^*$ 后听觉证据被彻底淹没，触发倒置缩放。
- **`q-e15-02`（`SAKURA` 条件保持率手算）**：在 `1,000` 条样本上，$\mathrm{Acc}_{\mathrm{single}} = 840/1000 = \mathbf{84.0\%}$，$\mathrm{Acc}_{\mathrm{multi}} = 462/1000 = \mathbf{46.2\%}$，绝对跌幅 $\Delta_{\mathrm{hop}} = \mathbf{37.8\ \mathrm{pp}}$，条件保持率 $\rho_{\mathrm{hop}} = 420/840 = \mathbf{50.0\%}$；另有 `42` 条落在单跳错的 `160` 条内（错感知蒙对率 $42/160 = \mathbf{26.25\%}$），表明模型在声源识别失败时仍凭文本先验与选项分布蒙对多跳结论（模态孤岛效应）。
- **`q-e15-04`（对数包络对称项与底线正则导数）**：物理 RoPE 对音频键与历史思考词施加同一套距离函数，因此历史思考词也须受 $-\gamma_{\mathrm{rope}}\ln(1+k-j)$ 对称衰减约束，避免高估旧文本权重或失真模拟。对于铰链底线正则 $\mathcal{L}_{\mathrm{floor}} = \max(0, \tau_{\mathrm{floor}} - A_{\mathrm{aud}})^2$，当 $A_{\mathrm{aud}} < \tau_{\mathrm{floor}}$ 时导数为 $-2(\tau_{\mathrm{floor}} - A_{\mathrm{aud}}) < 0$（推动音频注意力回升）；当 $A_{\mathrm{aud}} \ge \tau_{\mathrm{floor}}$ 时导数为 **`0`**（不干扰健康步）。
- **`q-e15-05`（MGRD 遮音门控三轨迹判定）**：门槛 $\theta_g = 0.25$。轨迹 A：$0.91 - 0.22 = \mathbf{0.69 \ge 0.25}$ **放行**；轨迹 B：$0.88 - 0.86 = \mathbf{0.02 < 0.25}$ **拦截**（典型纯文本盲猜）；轨迹 C：$0.62 - 0.45 = \mathbf{0.17 < 0.25}$ **拦截**（声学依赖不足）。
- **`q-e15-06`（`crop_and_zoom` `30 min` 显存账本）**：录音总长 $D = 1{,}800\ \mathrm{s}$，全程 `100 Hz` 需 `180,000` token；按式 `(15-9)` 全程 `12.5 Hz` 粗扫 `22,500` token 加 `3 × 2.0 = 6.0 s` 的 `100 Hz` 精听 `600` token 共 **`23,100`** token，节省率 $\eta_{\mathrm{save}} = 1 - 23{,}100/180{,}000 = \mathbf{87.17\%}$（若剔除粗扫重叠 `75` 帧为 `23,025` token，省 `87.21%`）。两个 `12 ms` 脉冲仅隔 `30 ms`（总跨 `54 ms < 80 ms`），会整组落入同一帧 `12.5 Hz` 步长内导致波谷被平均抹平。
- **`q-e15-07`（动态合并时间戳守恒）**：3 段合并为 `5` 个超级 Token：`[0, 400] ms`（`5` 帧稳态合为 `400 ms`）、`[400, 410] ms`、`[410, 420] ms`、`[420, 430] ms`（`3` 帧 `10 ms` 瞬态完整保留）、`[430, 750] ms`（`4` 帧稳态合为 `320 ms`），总跨度 $400 + 30 + 320 = \mathbf{750\ \mathrm{ms}}$，与原始时长误差严格为 **`0.0 ms`**。
- **`q-e15-08`（`2` 小时车载座舱四引擎组合设计）**：以分层记忆留存最近 `2 min` 全帧工作区 + 历史 `118 min` `16×` 摘要与事件锚点索引，叠加动态帧率合并压低静音与稳态路噪，配环形 DeltaNet / 摘要缓存保恒定显存；检测到刹车异响或用户追问原话起止毫秒时，先按锚点定位候选秒区，再调用 `crop_and_zoom` 切 `100 Hz` 精听与声纹对齐返回精确毫秒时间戳。

</details>
