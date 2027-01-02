# 配套习题册 · 第 8 章 · 语音识别工程实践、词级强制对齐、故障诊断与语音同声传译

🌐 **简体中文** ｜ [English](../exercises_en/ex08_asr-engineering-alignment-and-st.md)

> 本册为 [第 8 章 · 语音识别工程实践、词级强制对齐、故障诊断与语音同声传译](../chapters/12_forced-alignment-hotwords-post-asr.md) 的独立纯题解（归属《卷七》），收录注册表全部 **12 道零 GPU 习题**（`E08-01`～`E08-12`，覆盖热词、同传、CTC、WER 归一化、Mimi 感受野与 5 道 v3 核验题）。`E08-03` 另配学生填空校验 `python3 scripts/omni_lab.py check E04-13`，全部数值经纯 NumPy 与 `G14 / G15` 内核实跑验证。

## 本章 12 题速查表

| 题号 | 难度 | CLI 复现 ID | 学生填空校验 | 核心考点 |
| :---: | :---: | :--- | :--- | :--- |
| [`E08-01`](#e08-01) | T2 | `E04-07` | — | 热词浅融合挽救、过偏置与 TCPGen |
| [`E08-02`](#e08-02) | T4 | `E04-12` | — | Wait-$k$ 调度表与 SOV→SVO 动词盲区 |
| [`E08-03`](#e08-03) | T4 | `E04-13` | `omni_lab.py check E04-13` | `AL_hyp / AL_ref / LAAL` 与成批发射反例 |
| [`E08-04`](#e08-04) | T4 | `E04-14` | — | EMMA 无奇异点注意力与 Hibiki 延迟流 |
| [`E08-05`](#e08-05) | T1 | `E21-11` | — | CTC 空白折叠顺序颠倒吞噬双写字母 |
| [`E08-06`](#e08-06) | T1 | `E21-15` | — | 文本归一化切换制造 `100 pp` 幽灵 WER |
| [`E08-07`](#e08-07) | T2 | `E00-07` | — | Mimi 25 Hz 十层 SEANet 真实感受野 |
| [`E08-08`](#e08-08) | T1 | `V3-E08-08` | — | ASR 14 类系统性误识归因与守恒 |
| [`E08-09`](#e08-09) | T2 | `V3-E08-09` | — | 逆文本归一化 ITN 11 位数字守恒守卫 |
| [`E08-10`](#e08-10) | T3 | `V3-E08-10` | — | TCPGen 前缀树偏置与 `<OOB>` 守恒 |
| [`E08-11`](#e08-11) | T3 | `V3-E08-11` | — | CTC-Viterbi 禁跨 `<blank>` 对齐校验 |
| [`E08-12`](#e08-12) | T4 | `V3-E08-12` | — | 流式语音同传 Wait-$k$ AL 闭式校验 |

### 正文章尾思考题 ↔ 本册 CLI 题解双向导航

| 正文章尾题号 | 正文核心题干 | 本册对应 CLI 题解 | 覆盖说明 |
|---|---|---|---|
| [`q-e08-01`](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-1) | `G15` 4 帧 `"ab"` 与 `"aa"` CTC Viterbi 手算 | [`E08-11`](#e08-11) | 文末按正文矩阵补全 `"ab"` 并列最优与 `"aa"` 得分 `-7.0` |
| [`q-e08-02`](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-1) | `G14` TCPGen `<OOB>` 回流（三词表基座） | [`E08-10`](#e08-10) | CLI 用二词表；文末按 $P_{\mathrm{base}}=[0.10, 0.20, 0.70]$ 验算 |
| [`q-e08-03`](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-1) | STM/CTM 字段排错与置信度重打分触发 | 见文末补充点拨 | 独立于 CLI 题，文末核算 `240 ms` 重叠与触发规则 |
| [`q-e08-04`](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-1) | 后 ASR 卫生层三重陷阱排查 | 见文末补充点拨 | 独立于 CLI 题（可参 `E06-08 / E07-02`），文末逐项手算 |
| [`q-e08-05`](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-1) | 14 类生产故障定向诊断（三现象归因） | [`E08-08`](#e08-08) | 文末对应 §8.3 案例 `1 / 4 / 12` 给出最小闭环修复 |
| [`q-e08-06`](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-1) | `8 s` 德译中 `LAAL` 计算与两套同传商用对比 | [`E08-03`](#e08-03)、[`E08-12`](#e08-12) | CLI 用 `10 s`；文末按 `8 s` 补算系统 A/B 指标与许可差异 |

---

<a id="e08-01"></a>

### E08-01：热词前缀树浅融合挽救、过偏置误触发与 TCPGen 门控

**题型**：T2 推导 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E04-07 --trace`

**题干**：词表 `{0:∅, 1:p, 2:a, 3:r, 4:b}`、热词 `"par"`（`[1,2,3]`）：（1）在含糊音（首帧 `'b'` `0.48` 对 `'p'` `0.38`）与清晰 `"bar"`（`0.89` 对 `0.04`）上比较 $\beta_{\mathrm{hw}} \in \{0.0, 0.5, 2.0\}$ 的输出；（2）取 $p_{\mathrm{gen}} = 0.4$、基座 `[0.05, 0.15, 0.10, 0.10, 0.60]`、指针 `[0, 0.95, 0.05, 0, 0]` 求融合分布与 $P(\mathrm{p})$。

$$
P_{\mathrm{final}}(w) = p_{\mathrm{gen}} P_{\mathrm{base}}(w) + (1 - p_{\mathrm{gen}}) P_{\mathrm{ptr}}(w) \tag{S8-1}
$$

其中，$P_{\mathrm{base}}(w)$ 与 $P_{\mathrm{ptr}}(w)$ 分别为基础模型和指针分支概率分布，$p_{\mathrm{gen}} \in [0, 1]$ 为基座混合权重。

<details><summary>参考解答与数值验算</summary>

首帧声学对数差依次为 `0.2336` 与 `3.1023`。$\beta_{\mathrm{hw}} = 0.5$（3 字累计 `+1.5`）救回含糊 `"par"` 且清晰 `"bar"` 零误触发；$\beta_{\mathrm{hw}} = 2.0$（累计 `+6.0 > 3.1023`）误改写清晰 `"bar"`。TCPGen 算得 **`P(p) = 0.4×0.15 + 0.6×0.95 = 0.63`**，全词表 `[0.02, 0.63, 0.07, 0.04, 0.24]` 和为 **`1.0`**。

</details>

**易错点**：固定偏置浅融合缺少自动关断机制，权重超过常见词声学对数边距后会把正常词成批误写成生僻热词。

---

<a id="e08-02"></a>

### E08-02：Wait-$k$ 调度表与 SOV→SVO 动词盲区算术

**题型**：T4 系统 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E04-12 --trace`

**题干**：6 块日语 SOV 源句（动词在第 6 块，单块 `320.0 ms`）译向 SVO 目标句（动词在第 2 步），按 $g(t) = \min(k+t-1, |\mathbf{X}|)$ 求 $k \in \{1, 3, 5\}$ 第 2 步可见源前缀与 $k=5$ 的首词延迟。

<details><summary>参考解答与数值验算</summary>

$k = 1, 3$ 时 $g(2) = 2, 4 < 6$，均落入动词盲区；$k = 5$ 时 $g(2) = 6$ 解除盲区，但首词等待延迟被迫拉长至 $5 \times 320.0 = \mathbf{1{,}600.0\ \mathrm{ms}}$。

</details>

**易错点**：固定 Wait-$k$ 在跨语序语对中无法兼顾低首词延迟与句尾动词完整性，线上需改用 `AlignAtt` 或 `EMMA` 等自适应读写策略。

---

<a id="e08-03"></a>

### E08-03：`AL_hyp`、`AL_ref` 与 `LAAL` 的长度修正及成批发射反例

**题型**：T4 系统 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E04-13 --trace` ｜ **填空校验**：`python3 scripts/omni_lab.py check E04-13`

**题干**：源长 $|\mathbf{X}| = 10.0\ \mathrm{s}$、参考 $|\mathbf{y}^*| = 10$，求（1）过生成 $|\mathbf{y}| = 20, d(t)=0.5t$；（2）欠生成 $|\mathbf{y}| = 5, d(t)=t$；（3）等长 Wait-3（$|\mathbf{y}|=10, d(t)=\min(t+2, 10)$）的三项延迟及 `5 s` 成批发射反例。

$$
\mathrm{LAAL} = \frac{1}{\tau}\sum_{t=1}^{\tau}\left(d(t) - \frac{t-1}{\gamma_{\mathrm{laal}}}\right), \qquad \gamma_{\mathrm{laal}} = \frac{\max(|\mathbf{y}|, |\mathbf{y}^*|)}{|\mathbf{X}|} \tag{S8-2}
$$

其中，$d(t)$ 为第 $t$ 词发射时刻，$\tau$ 为首次达到 $d(t) \ge |\mathbf{X}|$ 的截断步，$\gamma_{\mathrm{laal}}$ 取预测与参考长度较大值除以源时长。

<details><summary>参考解答与数值验算</summary>

（1）过生成：$\mathrm{AL}_{\mathrm{ref}} = -4.25\ \mathrm{s}$ 虚假偏低，$\mathrm{LAAL} = \mathrm{AL}_{\mathrm{hyp}} = \mathbf{+0.50\ \mathrm{s}}$；（2）欠生成：$\mathrm{AL}_{\mathrm{hyp}} = -1.00\ \mathrm{s}$，$\mathrm{LAAL} = \mathrm{AL}_{\mathrm{ref}} = \mathbf{+1.00\ \mathrm{s}}$；（3）等长 Wait-3（$t_{\mathrm{cut}}=8$）三者重合为 **`+3.00 s`**；（4）`5 s` 成批发射反例三者均为 `-0.20 s`。

</details>

**易错点**：旧版 `AL_ref` 会把过生成水词奖励成负延迟，且即使采用 `LAAL` 仍须配合尾延迟分位防范成批突吐。

---

<a id="e08-04"></a>

### E08-04：EMMA 无奇异点单调期望注意力与 Hibiki 延迟流时序

**题型**：T4 系统 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E04-14 --trace`

**题干**：（1）初值 $\alpha_{0,1}=1, \alpha_{0,j}=0\ (j \ge 2)$，在含零项矩阵 $\mathbf{p}$（三行 `[0,0.8,0.5,0.9]`、`[0,0.2,0.7,0.9]`、`[0,0,0.3,0.95]`）上执行 EMMA 递推求各行和与条件期望位置；（2）求 `12.5 Hz` Mimi 单帧时长及 $\Delta_{\mathrm{ac}} = 2$ 帧偏移。

$$
\alpha_{i,j} = p_{i,j}\sum_{k=1}^{j} \alpha_{i-1,k}\prod_{m=k}^{j-1}(1 - p_{i,m}) \tag{S8-3}
$$

其中，$p_{i,j}$ 为停留在源位置 $j$ 发射第 $i$ 目标词的概率，$\alpha_{i,j}$ 为无除零奇异点的单调期望注意力权重。

<details><summary>参考解答与数值验算</summary>

三行概率和依次为 **`0.99`、`0.9588`、`0.92103`**，全程无除零 `NaN`；条件期望源位置单调推进 **`2.2828 → 3.1260 → 3.7792`**。`12.5 Hz` Mimi 单帧 **`80.0 ms`**，2 帧偏移 **`160.0 ms`**。

</details>

**易错点**：早期 MMA 递推式含 $1/p_{i,j-1}$，遇到零概率列会直接产生 `0/0` 与 `NaN`，工程上必须采用无除法 EMMA 递推。

---

<a id="e08-05"></a>

### E08-05：CTC 空白折叠顺序颠倒吞噬全部双写字母

**题型**：T1 热身 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E21-11 --trace`

**题干**：对四条 CTC 路径（`_` 表 $\varnothing$）：`["a","a","_"]`、`["a","_","a"]`、`["h","e","l","l","_","l","o"]`、`["b","o","_","o","k"]`，对比规范顺序（先合并重复、再去空白）与错误逆序的解码结果。

<details><summary>参考解答与数值验算</summary>

规范顺序依次得 `"a"`、`"aa"`、`"hello"`、`"book"`（`4/4` 精确）；逆序写法先抽走空白挡板，误输出 `"a"`、`"a"`、`"helo"`、`"bok"`，4 条错 **`3`** 条。

</details>

**易错点**：CTC 空白符 $\varnothing$ 是分隔相同相邻字母的挡板而非普通静音，解码后处理必须先去重、后删空。

---

<a id="e08-06"></a>

### E08-06：文本归一化口径切换制造高达 `100 pp` 的幽灵 WER 波动

**题型**：T1 热身 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E21-15 --trace`

**题干**：参考 `"In 2026, Dr. Lee is going to buy the color kit for $20."`（$N=13$）与转写 `"in two thousand twenty six uh doctor lee is gonna buy the colour kit for twenty dollars"`，比较四档归一化口径的 WER。

<details><summary>参考解答与数值验算</summary>

原始比对 **`100.00%`**（`S=9, D=0, I=4`）；基础去标点小写 **`84.62%`**；通用 `whisper_style_normalize` 降至 **`28.57%`**（`$20` 展为 2 词致 $N=14$，波动 **`71.43 pp`**）；单句定制 7 条正则（反例）人为压至 **`0.00%`**（波动 **`100.00 pp`**）。

</details>

**易错点**：跨模型对比 WER 若未锁定同一归一化脚本版本，光正则口径差就能制造数十至 `100 pp` 的虚构领先。

---

<a id="e08-07"></a>

### E08-07：Mimi 25 Hz 十层 SEANet 真实感受野与 12.5 Hz 总下采样链

**题型**：T2 推导 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run E00-07 --trace`

**题干**：Mimi（$24\ \mathrm{kHz}$）前置 10 层因果 SEANet `[(7,1), (3,1), (8,4), (3,1), (10,5), (3,1), (12,6), (3,1), (16,8), (3,1)]`，后接 `(4, 2)` 尾层降至 `12.5 Hz`。求前置步长 $S_{\mathrm{pre}}$、纯卷积感受野 $R_{\mathrm{pre}}$ 及总步长 $S_{\mathrm{tot}}$。

$$
R_l = R_{l-1} + (k_l - 1) S_{l-1}, \qquad S_l = S_{l-1}\,s_l \tag{S8-4}
$$

其中，$R_0 = S_0 = 1$，$k_l, s_l$ 为第 $l$ 层卷积核宽与步长，$R_l$ 为前 $l$ 层采样点感受野，$S_l$ 为累积步长。

<details><summary>参考解答与数值验算</summary>

前置 10 层步长积 $S_{\mathrm{pre}} = 4\times 5\times 6\times 8 = \mathbf{960}$（`25.0 Hz`）；前 8 层感受野 `560` 点，第 9 层增 `1,800` 点达 `2,360` 点，第 10 层 `(3, 1)` 增 `2×960 = 1,920` 点，总 $R_{\mathrm{pre}} = \mathbf{4{,}280}$ 点（**`178.3333 ms`**）。全链路 $S_{\mathrm{tot}} = 960 \times 2 = \mathbf{1{,}920}$（**`12.5 Hz`**）。

</details>

**易错点**：深层步长为 `1` 的残差/尾卷积因乘以高累积步长（如 `960`）会贡献近半感受野，手算步长链时不可省略。

---

<a id="e08-08"></a>

### E08-08：ASR 14 类系统性误识归因分类器与分布守恒检查

**题型**：T1 热身 · 故障归因 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E08-08 --trace`

**题干**：在标准 14 类 ASR 误识体系下核验 6 条诊断样例（含同音替换、2 条专名集外词、数字格式、静音复读幻觉、起音截断）的分类总数守恒、活跃类数与最高频错误类。

<details><summary>参考解答与数值验算</summary>

14 类标准体系涵盖 `homophone_sub / entity_oov / number_format / code_switch / word_boundary_merge / word_boundary_split / onset_truncation / tail_deletion / hallucination_loop / background_bleed / crosstalk_overlap / accent_shift / punctuation_drift / disfluency_drop`。实跑 `total_classified = 6 == 6`（`conservation_exact = True`），活跃错误类 `5` 个，最高频为 **`entity_oov`**（`2` 次）。

</details>

**易错点**：上线坏例未先做守恒归因就全量重训模型，会把只需前端 VAD 或热词前缀树即可根治的 `hallucination_loop / entity_oov` 拖成低效返工。

---

<a id="e08-09"></a>

### E08-09：逆文本归一化 ITN 数字守恒安全守卫校验

**题型**：T2 推导 · 安全守卫 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E08-09 --trace`

**题干**：针对英语口语 11 位电话号 `"one three eight zero zero one three eight zero zero zero"`，验证无损 ITN 输出与数字守恒守卫对丢弃尾零篡改串的拦截行为。

<details><summary>参考解答与数值验算</summary>

无损转换得 11 位规范串 **`"13800138000"`**（`expected_digit_count = 11`），守卫放行（`safe_itn_passed = True`）；一旦下游生成式 ITN 丢失末位零输出 10 位串，守卫立即拦截（`corrupt_itn_rejected = True`）。

</details>

**易错点**：让生成式 LLM 直接格式化电话号、金额或验证码易出现顺滑丢零，生产管线必须串联确定性数字位序守恒守卫。

---

<a id="e08-10"></a>

### E08-10：TCPGen 前缀树热词偏置与 `<OOB>` 逃生门概率守恒

**题型**：T3 实验 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E08-10 --trace`

**题干**：在 $P_{\mathrm{base}} = [0.1, 0.9]$、$p_{\mathrm{gen}} = 0.5$、$p_{\mathrm{oob}} = 0.1$、$p_{\mathrm{ptr}}(\mathrm{hot}) = 0.8$ 的锚点上计算 $P_{\mathrm{final}}(\mathrm{hot})$ 与全词表概率和，并核验 `G14` 核在热词激活与 `<OOB>` 逃生双态下的 `argmax` 切换。

$$
P_{\mathrm{final}}(w) = \left(1 - p_{\mathrm{gen}} + p_{\mathrm{gen}}\,p_{\mathrm{oob}}\right)P_{\mathrm{base}}(w) + p_{\mathrm{gen}}\,P_{\mathrm{ptr}}(w) \tag{S8-5}
$$

其中，$p_{\mathrm{gen}}$ 为进入指针分支权重，$p_{\mathrm{oob}}$ 为集外逃生门概率，其质量 $p_{\mathrm{gen}}\,p_{\mathrm{oob}}$ 无损回流至基座分布 $P_{\mathrm{base}}(w)$。

<details><summary>参考解答与数值验算</summary>

基座回流总权 `1 - 0.5 + 0.05 = 0.55`，热词概率 $P_{\mathrm{final}}(\mathrm{hot}) = 0.55\times 0.1 + 0.5\times 0.8 = \mathbf{0.455}$，其余词 `0.545`，总和精确为 **`1.0`**。`G14` 核中激活热词时 `argmax` 由 `5` 翻至 `1`；`<OOB>` 逃生时维持基座 `argmax = 5`（概率和 `1.0`），彻底杜绝过偏置误触发。

</details>

**易错点**：实现 `<OOB>` 时若漏乘 $p_{\mathrm{gen}}$ 回流给 $P_{\mathrm{base}}$，全词表概率总和将小于 `1.0` 并系统性拉偏束搜索对数分。

---

<a id="e08-11"></a>

### E08-11：CTC-Viterbi 强制对齐禁跨 `<blank>` 规则验证（`'aa'` vs `'ab'`）

**题型**：T3 实验 · 精确算法 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E08-11 --trace`

**题干**：结合 `G15` 内核验证 4 帧重复目标 `'aa'` 的 CTC-Viterbi 最优状态路径、token 序列与总分，并对比重复字 `'aa'` 与异字 `'ab'` 在状态 `2`（`<blank>`）处的跳格规则差异。

$$
\delta_t(s) = \ell_t(z_s) + \max_{s' \in \mathcal{P}(s)} \delta_{t-1}(s'), \qquad \mathcal{P}(s) = \begin{cases} \{s, s-1\}, & z_s = \varnothing \text{ or } z_s = z_{s-2} \\ \{s, s-1, s-2\}, & \text{otherwise} \end{cases} \tag{S8-6}
$$

其中，$\delta_t(s)$ 为第 $t$ 帧处于扩展状态 $s$ 的最大累计对数分，$\ell_t(z_s)$ 为发射对数概率，$\mathcal{P}(s)$ 在同字符相邻（$z_s = z_{s-2}$）时禁止跨步跳过中间空白。

<details><summary>参考解答与数值验算</summary>

4 帧 `'aa'` 最优状态路径 `aa_state_path = [0, 1, 2, 3]`、对应 token 序列 `[0, 1, 0, 1]`、总分 **`-4.0`**（首帧静音由状态 `0` 自动吸收）。在 3 帧紧缩对照中，`'aa'` 被迫经过空白得 **`-7.0`**，而异字 `'ab'` 允许跳过状态 `2` 的空白得 **`-3.0`**（`distinct_allows_blank_skip = True`）。

</details>

**易错点**：漏写 $z_s = z_{s-2}$ 禁跨条件会让重复字母跳过中间空白被折叠成单字，同时普通 DTW 会把首帧静音污染进首字词区间。

---

<a id="e08-12"></a>

### E08-12：流式语音同传 Wait-$k$ Average Lagging（AL）闭式计算

**题型**：T4 系统 · 闭式计算 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E08-12 --trace`

**题干**：等长序列 $|\mathbf{X}| = |\mathbf{y}| = 10$（$r = 1.0$），对 Wait-$k$ 策略 $g(t) = \min(k + t - 1, 10)$ 计算 $k \in \{1, 3, 5\}$ 的精确平均滞后 `AL`。

$$
\mathrm{AL}(g) = \frac{1}{\tau}\sum_{t=1}^{\tau}\left(g(t) - \frac{t - 1}{r}\right), \qquad \tau = \min\left\{t \ge 1 : g(t) \ge |\mathbf{X}|\right\} \tag{S8-7}
$$

其中，$r = |\mathbf{y}| / |\mathbf{X}|$ 为目标与源长度比，$\tau$ 为首次读完源句的截断步数。

<details><summary>参考解答与数值验算</summary>

当 $r = 1.0$ 且 $1 \le k \le 10$ 时，对全部 $1 \le t \le \tau = 11 - k$ 恒有 $g(t) - (t-1) = k$，故闭式精确等于 $k$：`al_wait_1 = 1.0`、`al_wait_3 = 3.0`、`al_wait_5 = 5.0` 步，严格单调递增。

</details>

**易错点**：若在首次读完源句的截断步 $\tau$ 之后继续把剩余输出步纳入平均，会把真实平均滞后人为摊薄。

---

## 正文章尾思考题补充点拨

本节面向 [第 8 章 §8.5](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-5) 中与 CLI 参数不同或独立设立的 6 道思考题，补齐逐项手算与工程排错要点。

- **[`q-e08-01`](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-1)（`G15` 4 帧 `"ab"` 与 `"aa"` CTC Viterbi 手算）**：
  <details><summary>展开补充点拨与数值验算</summary>

  1. **目标 `"ab"`**（扩展状态 `[0:<blank>, 1:a, 2:<blank>, 3:b, 4:<blank>]`）：异字允许由状态 `1` 直跳状态 `3`，路径 `[0, 1, 3, 3]`（区间 `a:[1,1], b:[2,3]`）与 `[0, 1, 1, 3]`（区间 `a:[1,2], b:[3,3]`）并列最优，总分均为 `-1 - 1 - 1 - 1 = -4.0`（`G15` 默认取 `[0, 1, 3, 3]`）。
  2. **目标 `"aa"`**（`t=3` 改为 `[-4, -1, -4]`）：同字禁止跨过状态 `2` 的 `<blank>`，被迫在 `t=2` 经过 `<blank>`（得 `-4`），唯一最优状态路径为 **`[0, 1, 2, 3]`**（token 序列 `[0, 1, 0, 1]`），总分 **`-7.0`**，词区间精确为 `a1:[1,1]`、`a2:[3,3]`。普通单调 DTW 无首端静音状态，被迫将 `t=0` 静音一并吞入首字区间导致边界左漂。

  </details>

- **[`q-e08-02`](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-1)（`G14` TCPGen 三词表 `<OOB>` 回流守恒验算）**：
  <details><summary>展开补充点拨与数值验算</summary>

  给定 $P_{\mathrm{base}} = [0.10, 0.20, 0.70]$、$\mathcal{Y}_{\mathrm{valid}} = \{1\}$、$p_{\mathrm{ptr\_gate}} = 0.50$，两种逃生门工况验算如下：

  - **情况①（词 `1` 为 `0.90`，`<OOB>` 为 `0.10`）**：有效基座回流权重 $P_{\mathrm{gen}} = 1 - 0.50 + 0.50\times 0.10 = \mathbf{0.55}$；缩权指针分布 $\tilde{P}_{\mathrm{ptr}} = [0.00, 0.45, 0.00]$；最终分布 $P_{\mathrm{final}} = 0.55\times[0.10, 0.20, 0.70] + [0, 0.45, 0] = \mathbf{[0.055,\; 0.560,\; 0.385]}$，总和 `1.000`（热词 `1` 胜出）。

  - **情况②（词 `1` 为 `0.04`，`<OOB>` 升至 `0.96`）**：$P_{\mathrm{gen}} = 1 - 0.50 + 0.50\times 0.96 = \mathbf{0.98}$；$\tilde{P}_{\mathrm{ptr}} = [0.00, 0.02, 0.00]$；$P_{\mathrm{final}} = \mathbf{[0.098,\; 0.216,\; 0.686]}$，总和 `1.000`（基座词 `2` 稳守胜出，安全逃生防过偏置）。

  </details>

- **[`q-e08-03`](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-1)（STM/CTM 字段排错与置信度重打分触发）**：
  <details><summary>展开补充点拨与数值验算</summary>

  1. **真实结束时刻与重叠时长**：CTM 第 3、4 列为 `(Begin_Time, Duration)`。`thousand` 覆盖 `[356.810, 357.120]` s，`yeah` 覆盖 `[356.860, 357.100]` s；两者重叠区间为 `[356.860, 357.100]`，重叠时长精确为 **`240 ms`**（标本中两者置信度同步跌至 `0.38` 与 `0.41`）。
  2. **字段误读后果与二遍触发条件**：若误把第 4 列 `0.310 / 0.240` 当成结束时刻，会产生 `end < begin` 负时长与整段越界，直接击穿 MeetEval `tcpWER` 时间颈圈对齐。可设计二遍重打分触发条件：`word_confidence < 0.45` 且与相邻词存在时间重叠（`overlap_ms > 0`），自动送入多语者分离或二遍语言模型重打分。

  </details>

- **[`q-e08-04`](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-1)（后 ASR 卫生层三重陷阱排查）**：
  <details><summary>展开补充点拨</summary>

  1. **滑窗 $W = 2$ LCP 稳定器逐帧追踪**：第 1 帧窗口不足，已提交 `""` / 预览 `"预约明天"`；第 2 帧对 `"预约明天"` 与 `"预约明添下"` 求最长公共前缀得 `"预约明"`，已提交 **`"预约明"`** / 预览 `"添下"`；第 3 帧对 `"预约明添下"` 与 `"预约明天下午"` 求公共前缀仍为 `"预约明"`，已提交保持 **`"预约明"`** / 预览 `"天下午"`（终句收尾提交全文，零闪烁回退）。
  2. **DF-ASR 双类 ITN 切分**：概数 `"三五个"` 严格走 **`FORBID-ITN`**（保留汉字防误转为 `"35 个"`）；精确时刻 `"上午十点"` 走 **`REQUIRE-ITN`**（规整为 `"上午10:00"` 或 `"10点"`）。
  3. **正字法错误率必要性**：`"不要，给张伟转五万"` 与 `"不要给张伟转五万"` 语义完全相反，但去标点归一化 WER 却报 **`0.00%`**，金融/客服场景必须双轨并报保留标点与格式的正字法错误率。

  </details>

- **[`q-e08-05`](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-1)（14 类生产故障定向诊断）**：
  <details><summary>展开补充点拨</summary>

  对照 §8.3 故障案例库：① 对应 **案例 1（采样率静默错配与窄带电话截频）**——`8 kHz` 电话流未重采样或 `3.4 kHz` 切光清擦音，最小闭环修复为入口统一多相抗混叠升采样至 `16 kHz` 并补电话窄带微调；② 对应 **案例 4（长静音自回归复读幻觉）**——未挂 VAD 导致 `15 s` 静音音频注意力失焦，最小修复为入口前置 `FireRedVAD / Silero-VAD` 跳过静音并开启压缩比门阀；③ 对应 **案例 12（热词过度加权引发近音普通词劫持）**——固定浅融合偏置盖过“保费”声学边距，最小修复为切换带 `<OOB>` 逃生门的 `G14` TCPGen 或动态 Top-$K$ 召回并加近音普通词误触发回归门禁。

  </details>

- **[`q-e08-06`](../chapters/12_forced-alignment-hotwords-post-asr.md#sec-12-1)（`8 s` 德译中 `LAAL` 防作弊计算与商用对比）**：
  <details><summary>展开补充点拨与数值验算</summary>

  源长 $|\mathbf{X}| = 8\ \mathrm{s}$、参考 $|\mathbf{y}^*| = 8$（参考斜率 $\gamma_{\mathrm{ref}} = 1.0$ 词/秒），两系统指标核算如下：

  1. **系统 A（过生成 $|\mathbf{y}| = 16, d(t) = 0.5t, \tau = 16$）**：旧版 $\mathrm{AL}_{\mathrm{ref}} = \frac{1}{16}\sum_{t=1}^{16}(0.5t - (t-1)) = \mathbf{-3.25\ \mathrm{s}}$（严重虚假负延迟）；新版 `LAAL` 取 $\gamma_{\mathrm{laal}} = \max(16, 8)/8 = 2.0$，算得 $\mathrm{LAAL} = \frac{1}{16}\sum_{t=1}^{16}(0.5t - 0.5(t-1)) = \mathbf{+0.50\ \mathrm{s}}$，准确戳穿投机水词作弊。

  2. **系统 B（倒装等待 $|\mathbf{y}| = 8, d = [5,5,6,6,7,7,8,8]$）**：首次触及 $8\ \mathrm{s}$ 的截断步为 $\tau = 7$（第 7 词在 `8 s` 发出），$\gamma_{\mathrm{ref}} = \gamma_{\mathrm{laal}} = 1.0$，故 $\mathrm{AL}_{\mathrm{ref}} = \mathrm{LAAL} = \frac{1}{7}[(5-0)+(5-1)+(6-2)+(6-3)+(7-4)+(7-5)+(8-6)] = 23/7 \approx \mathbf{+3.2857\ \mathrm{s}}$。

  3. **商用部署差异**：`SeamlessStreaming` 为端到端 S2ST（含 EMMA 应对倒装），但权重采用 **`CC-BY-NC-4.0`**，商业使用须另获授权；`Hy-SimulMT-30B-A3B` 采用商用友好的 **`Apache-2.0`**，但其原生输出为文本，若要语音播报须额外外接流式 TTS 并叠加首包耗时预算。

  </details>
