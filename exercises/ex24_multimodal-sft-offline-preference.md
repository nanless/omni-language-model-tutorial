# 配套题解 · 第 24 章 · 多模态监督微调（SFT）、防遗忘与离线偏好优化

🌐 **简体中文** ｜ [English](../exercises_en/ex24_multimodal-sft-offline-preference.md)

> 本分册归属《卷七》，为 [第 24 章](../chapters/21_multimodal-sft-antiforget-offline-pref.md) 的配套纯题解，收录全部 **11** 道零 GPU 练习（`E24-01`～`E24-11`），与章尾 [`q-e24-01`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1)～[`q-e24-08`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1) 逐项对照（差异参数验算与独立思考题另见文末补充点拨）。统一复现入口：`python3 scripts/omni_lab.py run <CLI_ID> --trace`。

| 题号 | 难度与题型 | CLI ID | 正文思考题 | 核心能力 |
|---|---|---|---|---|
| [`E24-01`](#e24-01) | T1 · 手算+复核 | `E12-01` | — | 温度缩放多域混合与方言过采样极限 |
| [`E24-02`](#e24-02) | T1 · 复核+填空 | `E12-02` | [`q-e24-02`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1) | 语音税文本回放动力学与帕累托膝点 |
| [`E24-03`](#e24-03) | T1 · 零 GPU 仿真 | `E12-03` | [`q-e24-01`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1)、[`q-e24-02`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1) | 五大反遗忘防线同场定量对照 |
| [`E24-04`](#e24-04) | T1 · 零 GPU 仿真 | `E12-04` | — | Emilia-Pipe 六阶段野生音频清洗漏斗 |
| [`E24-05`](#e24-05) | T1 · 零 GPU 仿真 | `E12-05` | — | DNSMOS 门槛产出率与纯度帕累托扫描 |
| [`E24-06`](#e24-06) | T2 · 手算+复核 | `E12-06` | [`q-e24-08`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1) | 多流掩码交叉熵与语义码本提权 |
| [`E24-07`](#e24-07) | T2 · 手算+复核 | `E12-07` | — | Lhotse 动态分桶与 `varlen` 打包 |
| [`E24-08`](#e24-08) | T2 · 手算+填空 | `E12-08` | [`q-e24-06`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1) | DPO 解析梯度检验与音频时长翻号 |
| [`E24-09`](#e24-09) | T2 · V3 内核 | `V3-E24-09` | [`q-e24-03`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1) | `G34` MoLoRA 破冰梯度与纯文本零漂移 |
| [`E24-10`](#e24-10) | T3 · V3 内核 | `V3-E24-10` | [`q-e24-04`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1)、[`q-e24-07`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1) | `labels=-100` 隔离与四大离线偏好 FD 验证 |
| [`E24-11`](#e24-11) | T4 · V3 显存核验 | `V3-E24-11` | [`q-e24-05`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1) | 单卡 `1×A800-80GB`（`80 GiB`）全参与 MoLoRA 显存账 |

<a id="e24-01"></a>

### E24-01 · 温度缩放多域混合与稀缺方言过采样极限

`[T1 热身 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E12-01 --trace`

**题干**：① 二域 $N = [100, 1]$ 在采样温度 $T_{\mathrm{mix}} = 2$ 下求稀缺域占比与过采样倍数；② 四域 `2600B / 1800B / 400B / 50B` 在 $T_{\mathrm{mix}} \in \{1, 2, 5\}$ 下求方言占比与倍率，及 $T_{\mathrm{mix}} = 1000$ 距均匀分布的 $L_1$ 误差。

$$
p_i(T_{\mathrm{mix}}) = \frac{N_i^{1 / T_{\mathrm{mix}}}}{\sum_{j=1}^{M} N_j^{1 / T_{\mathrm{mix}}}}, \qquad \kappa_i(T_{\mathrm{mix}}) = \frac{p_i(T_{\mathrm{mix}})}{p_i(1)} \tag{S24-1}
$$

式中：$N_i$ 为第 $i$ 域数据量，$T_{\mathrm{mix}}$ 为混合温度，$\kappa_i$ 为相对原始占比的过采样倍率。

<details><summary>展开详解与数值验算</summary>

1. 二域 $T_{\mathrm{mix}} = 2$ 得稀缺占比 `1/11 = 0.090909`，过采样倍率 **`9.181818×`**。
2. 四域方言依次占 `1.031%`（`1.0000×`）、**`5.869%`**（**`5.6926×`**）、**`14.777%`**（**`14.3336×`**）；$T_{\mathrm{mix}} = 1000$ 距均匀分布 $L_1$ 误差缩至 **`0.001364`**。

</details>

**易错点**：采样温度超过 `3.0` 容易令稀缺方言重复超过 4 轮而触发过拟合。

<a id="e24-02"></a>

### E24-02 · “语音税”文本回放动力学与帕累托膝点

`[T1 热身 · 复核与填空]` ｜ `python3 scripts/omni_lab.py run E12-02 --trace` ｜ 填空：`check E12-02`

**题干**：设基础文本准确率 `0.78`、遗忘底线 `0.30`、音频上限 `0.86`，动力学速率 $\gamma_f = 0.0024, \gamma_r = 0.0060, \gamma_a = 0.0048$，步数 $S = 1000$。核算 $\rho \in \{0, 0.50, 1.0\}$ 下的文本/音频准确率，并在细网格定位双模态调和均值最优回放比 $\rho^*$。

$$
H_{\mathrm{bi}}(\rho) = \frac{2\,\mathrm{Acc}_{\mathrm{txt}}(\rho)\,\mathrm{Acc}_{\mathrm{aud}}(\rho)}{\mathrm{Acc}_{\mathrm{txt}}(\rho) + \mathrm{Acc}_{\mathrm{aud}}(\rho)} \tag{S24-2}
$$

式中：$\rho$ 为纯文本回放比，$\mathrm{Acc}_{\mathrm{txt}}, \mathrm{Acc}_{\mathrm{aud}}$ 为双模态准确率，$H_{\mathrm{bi}}$ 为调和均值。

<details><summary>展开详解与数值验算</summary>

1. $\rho = 0$ 文本跌至 **`0.3435`**（掉 `0.4365`）、音频 `0.8529`；$\rho = 0.50$ 文本 **`0.6449`**、音频 **`0.7820`**；$\rho = 1.0$ 文本 `0.7800`、音频 `0.0000`。
2. 细网格最优膝点为 $\rho^* = \mathbf{0.55}$，联合调和峰值 **`0.7086`**。

</details>

**易错点**：只看音频损失而不做纯文本回归，会在早期步数里无声损失大量通用推理能力。

<a id="e24-03"></a>

### E24-03 · 五大反遗忘防线的同场定量对照

`[T1 热身 · 零 GPU 仿真]` ｜ `python3 scripts/omni_lab.py run E12-03 --trace`

**题干**：结合 [§24.1](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1) 式 `(24-1)`～`(24-2)`，在 160 条 8 维 4 分类双模态样本上对比朴素全参、50% 文本回放、SALMONN 激活、冻结主干 MoLoRA 与自生成前向 KL 蒸馏五线表现。

<details><summary>展开详解与数值验算</summary>

朴素全参 `0.6750 / 0.7937`；50% 回放 `0.8438 / 0.6813`；SALMONN `0.7688 / 0.7438`；MoLoRA **`1.0000 / 0.7375`**（文本 KL 漂移精确 **`0.0`**）；自生成前向 KL 蒸馏 **`1.0000 / 0.8438`**（跨模态 KL **`0.0774`**）。

</details>

**易错点**：小样本录音直接全参多轮微调会严重破坏原语言底座，优先走冻结隔离或自蒸馏。

<a id="e24-04"></a>

### E24-04 · Emilia-Pipe 六阶段野生音频清洗漏斗审计

`[T1 热身 · 零 GPU 仿真]` ｜ `python3 scripts/omni_lab.py run E12-04 --trace`

**题干**：在 4,000 条候选录音（`15.22 h`）上跑六阶段筛选（纯度 `>= 0.80`、时长 `3～30 s`、`WER <= 25%`、`DNSMOS >= 3.0`、`SNR >= 10 dB`），核验有效时长、干净纯度、污染率、均 DNSMOS 与 WER。

<details><summary>展开详解与数值验算</summary>

时长精炼至 **`5.52 h`**（留存 **`36.24%`**）；纯度由 `50.80%` 升至 **`98.57%`**，污染率降至 **`1.43%`**；均 DNSMOS 由 `2.932` 升至 **`3.598`**，留存均 WER **`9.54%`**。

</details>

**易错点**：跳过前置分离直接对带配乐语音打 DNSMOS 分，会误杀大量原本清晰的口语样本。

<a id="e24-05"></a>

### E24-05 · DNSMOS 门槛产出率与纯度帕累托扫描

`[T1 热身 · 零 GPU 仿真]` ｜ `python3 scripts/omni_lab.py run E12-05 --trace`

**题干**：在 `E24-04` 同一批数据上将 DNSMOS 门限扫描为 `2.0 / 2.5 / 3.0 / 3.5 / 4.0`，对比留存率、纯度与均分，定位帕累托拐点。

<details><summary>展开详解与数值验算</summary>

五档（留存/纯度/均分）依次为：`2.0` → `40.11% / 93.03% / 3.520`；`2.5` → `39.76% / 93.89% / 3.531`；**`3.0` → `36.24% / 98.57% / 3.598`**（拐点）；`3.5` → `21.65% / 100.00% / 3.806`；`4.0` → **`4.15% / 100.00% / 4.155`**。

</details>

**易错点**：把门限硬拉到 `3.5+` 换取微小纯度增益，会牺牲近四成有效时长并削弱情感多样性。

<a id="e24-06"></a>

### E24-06 · 多流掩码交叉熵：Moshi 降权与 MiMo 阶段切换

`[T2 推导 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E12-06 --trace`

**题干**：按 [§24.6](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-6) 式 `(24-14)`，8 码本模型中 `50%` 文本 `<PAD>` 按 `0.5` 降权，第 1 层语义权 $\alpha_{\mathrm{sem}} = 10.0$、其余 7 层 $\alpha_{\mathrm{aco}} = 1.0$。对比阶段 1/2 及加权与等权音频损失。

$$
w_{\mathrm{sem}} = \frac{\alpha_{\mathrm{sem}}}{\alpha_{\mathrm{sem}} + (Q - 1)\,\alpha_{\mathrm{aco}}} \tag{S24-3}
$$

式中：$\alpha_{\mathrm{sem}}, \alpha_{\mathrm{aco}}$ 为语义层与残差层权重，$Q = 8$ 为总码本数，$w_{\mathrm{sem}}$ 为语义梯度占比。

<details><summary>展开详解与数值验算</summary>

阶段 1 文本 **`3.7085`**、音频 **`0.0`**；阶段 2 语义占比 $10/17 = \mathbf{58.82\%}$，加权音频损失 **`3.72934`**（等权 **`4.50774`**），联合总损失 **`3.72846`**。

</details>

**易错点**：8 码本等权会让 7 层残差吞掉 `87.5%` 音频梯度，导致发声清晰却语义错乱。

<a id="e24-07"></a>

### E24-07 · Lhotse 动态分桶与 FlashAttention `varlen` 打包

`[T2 推导 · 手算与复核]` ｜ `python3 scripts/omni_lab.py run E12-07 --trace`

**题干**：在 512 条 `1～45 s` 重尾音频上对比固定 16 条补零批、Lhotse 8 桶动态分桶与 FlashAttention `varlen` 打包的浪费率、加速比与跨样本泄漏。

<details><summary>展开详解与数值验算</summary>

固定批浪费 **`68.49%`**；Lhotse 8 桶降为 **`20.21%`**（提速 **`3.87×`**）；`varlen` 打包压至 **`0.90%`**（有效率 `99.10%`，提速 **`6.53×`**），跨样本权重和精确 **`0.0`**。

</details>

**易错点**：长短悬殊语音用固定矩形批次会让逾三分之二算力消耗在无效填充上。

<a id="e24-08"></a>

### E24-08 · DPO 解析梯度检验与音频时长翻号陷阱

`[T2 推导 · 手算与填空]` ｜ `python3 scripts/omni_lab.py run E12-08 --trace` ｜ 填空：`check E12-08`

**题干**：按 [§24.5](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-5) 式 `(24-8)`～`(24-9)`：① 基础例 $\beta_{\mathrm{DPO}} = 0.2$、当前 `(-10, -14)`、参考 `(-12, -13)`，求边距、损失与梯度；② 2:1 变长对（160 tok 均 `-1.10 / -1.02` vs 80 tok 均 `-1.35 / -1.42`，$\beta = 0.1$）求总似然与失配参考边距。

$$
\Delta_{\mathrm{DPO}} = \beta_{\mathrm{DPO}}\!\left[\ln\frac{\pi_\theta(y_w)}{\pi_{\mathrm{ref}}(y_w)} - \ln\frac{\pi_\theta(y_l)}{\pi_{\mathrm{ref}}(y_l)}\right], \qquad \frac{\partial \mathcal{L}_{\mathrm{DPO}}}{\partial \ln\pi_\theta(y_w)} = -\beta_{\mathrm{DPO}}\,\sigma_{\mathrm{sig}}(-\Delta_{\mathrm{DPO}}) \tag{S24-4}
$$

式中：$\beta_{\mathrm{DPO}}$ 为偏离缩放系数，$y_w, y_l$ 为胜败样本，$\sigma_{\mathrm{sig}}$ 为 Sigmoid 函数。

<details><summary>展开详解与数值验算</summary>

1. 基础例 $\Delta_{\mathrm{DPO}} = \mathbf{0.600000}$，损失 **`0.437488`**，梯度 **`-0.070869`**（FD 误差 **`7.18e-11`**）；参考相等时损失精确 $\ln 2 = \mathbf{0.693147}$。
2. 变长对当前总似然 `-176.0` 反低于短句 `-108.0`，失配参考下边距翻号至 **`-1.84`**，两偏导 **`-0.086295 / +0.086295`**。

</details>

**易错点**：未归一 DPO 训练长短悬殊语音会系统偏向短句，把自然停顿压成快进机械腔。

<a id="e24-09"></a>

### E24-09 · MoLoRA 非对称零初始化破冰与纯文本零漂移

`[T2 推导 · V3 内核实跑]` ｜ `python3 scripts/omni_lab.py run V3-E24-09 --trace`

**题干**：按 [§24.2](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-2) 式 `(24-3)`～`(24-4)` 设 $d = 2, r = 1, \alpha = 2$，$\mathbf{A}_0 = [1, 0], \mathbf{B}_0 = [0, 0]^\top$，音频输入 `[1, 0]`、上游梯度 `[1, -1]`、$\eta = 0.1$，手算前两步破冰梯度并用 [`g34_lora_molora_routing.py`](../codes/kernels/g34_lora_molora_routing.py) 验纯文本漂移。

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{B}} = \frac{\alpha}{r}\,\mathbf{g}_{\mathrm{aud}}\,(\mathbf{A}\mathbf{x}_{\mathrm{aud}})^\top, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{A}} = \frac{\alpha}{r}\,(\mathbf{B}^\top \mathbf{g}_{\mathrm{aud}})\,\mathbf{x}_{\mathrm{aud}}^\top \tag{S24-5}
$$

式中：$\alpha / r$ 为缩放系数，$\mathbf{g}_{\mathrm{aud}}, \mathbf{x}_{\mathrm{aud}}$ 为音频位置梯度与输入，纯文本位置经门控置零。

<details><summary>展开详解与数值验算</summary>

第 0 步 $\Delta \mathbf{h}$ 范数 `0.0`、$\partial\mathcal{L}/\partial\mathbf{A}$ 范数 `0.0`，但 $\partial\mathcal{L}/\partial\mathbf{B} = \mathbf{[2.0, -2.0]^\top}$ 非零；更新后第 1 步 $\partial\mathcal{L}/\partial\mathbf{A}$ 范数破冰至 **`0.8000`**，纯文本最大漂移精确 **`0.0`**。

</details>

**易错点**：若把 $\mathbf{A}, \mathbf{B}$ 同时零初始化，首步双方梯度互乘归零会令参数锁死在鞍点。

<a id="e24-10"></a>

### E24-10 · `labels = -100` 梯度隔离与四大离线偏好核验

`[T3 实验 · V3 内核实跑]` ｜ `python3 scripts/omni_lab.py run V3-E24-10 --trace`

**题干**：按式 `(24-6)` 与 `(24-11)`～`(24-12)` 验证：① `labels = [-100, -100, 2, 0]` 的忽略位梯度范数与掩码交叉熵；② $p_w = 0.5, p_l = 0.2$（参考 `0.4 / 0.3`，$\beta = 0.1$）下的 ORPO 赔率比、四偏好损失与有限差分误差。

$$
\mathrm{OR}_\theta(y_w, y_l) = \frac{p_w / (1 - p_w)}{p_l / (1 - p_l)} \tag{S24-6}
$$

式中：$p_w, p_l$ 分别为胜出与落败句的平均概率，$\mathrm{OR}_\theta$ 为无参考胜败赔率比。

<details><summary>展开详解与数值验算</summary>

1. 忽略位梯度范数精确 **`0.0`**，`masked_ce_loss = 0.420472`。
2. `orpo_odds_ratio = 4.0`；四损失依次为 `dpo_nll = 0.80084`、`simpo = 0.918035`、`kto = 0.492143`、`orpo = 0.715462`，中心 FD 最大误差 **`1.8291e-11`**。

</details>

**易错点**：`labels = -100` 仅屏蔽交叉熵梯度而不阻断前向注意力，不要与 `attention_mask = 0` 混淆。

<a id="e24-11"></a>

### E24-11 · 单卡 A800（80 GiB）BF16 全参与 MoLoRA 显存算账

`[T4 系统 · V3 显存核验]` ｜ `python3 scripts/omni_lab.py run V3-E24-11 --trace`

**题干**：在 `1×A800-80GB`（`80.0 GiB` 显存，`sm_80` BF16）上按 [§24.4](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-4) 式 `(24-7)` 严格以二进制 `GiB` 对比 7B 全参 AdamW（`16 B/param`）与 2% 可训 MoLoRA（叠加 `6.0 GiB` 重计算激活）显存占用。

$$
M_{\mathrm{full}} = \frac{16 P_{\mathrm{base}}}{2^{30}}, \qquad M_{\mathrm{MoLoRA}} = \frac{2 P_{\mathrm{base}} + 16 P_{\mathrm{train}}}{2^{30}} + M_{\mathrm{act}}^{\mathrm{ckpt}} \tag{S24-7}
$$

式中：$P_{\mathrm{base}}, P_{\mathrm{train}}$ 为基座与可训参数量，$M_{\mathrm{act}}^{\mathrm{ckpt}}$ 为重计算激活显存（`GiB`）。

<details><summary>展开详解与数值验算</summary>

1. 7B 全参静态显存 **`104.3081 GiB > 80.0 GiB`**，超出单卡容量（`full_ft_fits_single_a800 = False`）。
2. 2% MoLoRA 冻结权重 `13.0385 GiB` + 旁路状态 `2.0862 GiB` + 激活 `6.0 GiB` = **`21.1247 GiB`**，留出 **`58.8753 GiB`** 余量稳落单卡。

</details>

**易错点**：BF16 训练含 FP32 主权重与 AdamW 一二阶矩，全参静态显存是 `16 B/param` 而非 `2 B/param`。

---

## 正文章尾思考题补充点拨

- **[`q-e24-01`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1)（非对称 KL 盖峰与挑峰手算）**：教师 `[0.6, 0.3, 0.1]`、学生 `[0.4, 0.4, 0.2]` 代入式 `(24-1)` 得前向 KL **`0.0877`**（`0.08766`）、反向 KL **`0.0915`**（`0.09152`）。若学生将第 3 词概率压至 `0.001`，前向 KL 仅第 3 项即暴涨至 $0.1\ln 100 \approx \mathbf{0.4605}$ 强迫盖峰，而反向 KL 对应项仅 $0.001\ln 0.01 \approx -0.0046$，几乎不惩罚丢尾。
- **[`q-e24-02`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1)（600 条金融方言录音防遗忘配置）**：第 0 步先做零训练基线（提示词术语表、热词偏置与确定性后处理）。若仍不达标，按 `§24.1` 五原则配置：永久冻结音频编码器与主干基座、仅开低秩 LoRA（`r = 8～16`，可训占比 `0.3%～1%`）、学习率 `5e-5～1e-4` 跑 `1～2 epochs`、按 `1:1～1:2` 混入通用口语与纯文本财务指令回放、每 `50` 步双集探针验收并将财务纯文本早停触发线收紧至掉分超 **`0.5 pp`**。
- **[`q-e24-03`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1)（`G34` MoLoRA 两步破冰对拍）**：取 $\mathbf{A}_0 = [1, -1], \mathbf{B}_0 = [0, 0]^\top, \mathbf{x}_1 = [3, 1]^\top, \mathbf{g}_1 = [1, -2]^\top$，得 $\mathbf{A}_0\mathbf{x}_1 = 2$；第 0 步 $\partial\mathcal{L}/\partial\mathbf{B} = 2[1, -2]^\top \cdot 2 = [4, -8]^\top$，范数 $\sqrt{80} \approx \mathbf{8.944}$（$\partial\mathcal{L}/\partial\mathbf{A} = \mathbf{0}$）；更新 $\mathbf{B}_1 = [-0.4, 0.8]^\top$ 后第 1 步 $\mathbf{B}_1^\top\mathbf{g}_1 = -2.0$，得 $\partial\mathcal{L}/\partial\mathbf{A} = 2(-2)[3, 1] = [-12, -4]$，范数 $\sqrt{160} \approx \mathbf{12.649}$，与 `g34` 精确一致。
- **[`q-e24-04`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1)（`labels = -100` 正交电路与遮音滤网）**：五段序列 `attention_mask` 均为 `1`，仅 `Assistant Tool Call` 与 `Assistant Reply` 保留真实词 ID 作为 `labels`，其余三段（含 `User Audio` 与 `Tool JSON`）均设 `-100`；因后续回答位置在因果注意力中读取音频键值，反向梯度沿注意力路径流回音频投影器。示例样本 $\Delta_{\mathrm{blind}} = 0.88 - 0.72 = \mathbf{0.16 < 0.25}$，判定为文本捷径伪思维链，应剔除。
- **[`q-e24-05`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1)（`R02` 单卡 `1×A800-80GB` 四账核算）**：按式 `(24-7)`，`8.9B` BF16 权重占 **`16.578 GiB`**，`183.24M` 可训参数优化器态占 **`2.730 GiB`**，`4096 × 152,064` 单份 FP32 Logits 占 **`2.320 GiB`**（前反向并存双份峰值 **`4.641 GiB`**）；启用 `Liger Kernel` 压至 `< 1.0 GiB`，单步净省约 **`3.6～3.7 GiB`**。
- **[`q-e24-06`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1)（DPO 翻号与 SimPO 扶正）**：胜出总似然 $60 \times (-0.9) = -54.0$、落败 $25 \times (-1.6) = -40.0$，参考对齐下 DPO 净边距翻号为 **`-14.0`**；改用 SimPO 长度归一化后净边距扶正为 $(-0.9) - (-1.6) - 0.3 = \mathbf{+0.40}$。
- **[`q-e24-07`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1)（ORPO 赔率比与 KTO 安全带）**：$p_w = 0.6, p_l = 0.25$ 得胜败赔率比 $\mathrm{OR}_\theta = 1.5 / (1/3) = \mathbf{4.5}$，赔率惩罚项 $-\ln\sigma(\ln 4.5) = \ln(11/9) \approx \mathbf{0.2007}$；客服日志 $\frac{\lambda_D n_D}{\lambda_U n_U} = \frac{1.0 \times 400}{1.33 \times 300} \approx \mathbf{1.0025}$，稳落 KTO 安全带 `[1, 4/3]` 内。
- **[`q-e24-08`](../chapters/21_multimodal-sft-antiforget-offline-pref.md#sec-21-1)（Talker 提权与静音盲测排障）**：8 码本 RVQ 第 1 层语义码本梯度占比在等权、`10:1` 与 `100:1` 下分别为 **`12.50%`**、**`58.82%`** 与 **`93.46%`**；若训练损失骤降但静音盲测与原音频准确率一致，须依次检查音频特征是否被遮断清零、样本是否泄漏文本捷径，以及音频投影器是否误冻结。
