# 卷七 · 第 34 章独立纯题解：赛道 6–7、五大难例零编造与选型

🌐 **简体中文** ｜ [English](../exercises_en/ex34_benchmarks-tracks-6-7-hardcases.md)

> 本册为 [第 34 章正文](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md) 独立纯题解，收录全部 **10** 题（`E34-01`～`E34-10`），继承旧 `E15-14`～`E15-16` 并新增音色、安全、防伪与 Plan B2 五难例零编造校验，同步覆盖章尾 `q-e34-01`～`q-e34-08` 手算要点；系统设计大题归档于 [CAP-14](capstones.md#cap-14)。每题均可通过 `python3 scripts/omni_lab.py run <cli_spec_id> --trace` 独立复现。

| 题号 | 题型/难度 | CLI 复现 ID | 核心机制与核验对象 | 关联正文/溯源 |
| :---: | :---: | :---: | :--- | :--- |
| [`E34-01`](#e34-01) | `T3 实验` | `E15-14` | Bradley-Terry MLE 与 200 次自助法 CI | [`q-e34-05`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) / `E15-14` |
| [`E34-02`](#e34-02) | `T3 实验` | `E15-15` | 代理指标校准与近真人天花板秩反转 | 旧 `E15-15` |
| [`E34-03`](#e34-03) | `T2 推导` | `E15-16` | 减偏 $\mathrm{FAD}_\infty$ 与秩亏半正定截断 | 旧 `E15-16` |
| [`E34-04`](#e34-04) | `T2 推导` | `V3-E34-04` | `SIM-o` vs `SIM-r` 编解码虚高定量验证 | [`q-e34-04`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) |
| [`E34-05`](#e34-05) | `T2 推导` | `V3-E34-05` | `TTSDS2` 五因子评分与单音色排名翻转 | `TTSDS2` |
| [`E34-06`](#e34-06) | `T3 实验` | `V3-E34-06` | $\mathrm{FAD}_\infty$ 有限样本 $1/N$ OLS 去偏 | [`q-e34-04`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) |
| [`E34-07`](#e34-07) | `T2 推导` | `V3-E34-07` | `JALMBench` 良性对照拦截伪安全模型 | [`q-e34-01`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) / [`q-e34-02`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) |
| [`E34-08`](#e34-08) | `T2 推导` | `V3-E34-08` | `ASVspoof 5` 校准 `minDCF` 与 `EER` 错配 | [`q-e34-03`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) |
| [`E34-09`](#e34-09) | `T2 推导` | `V3-E34-09` | Plan B2 五大难例（`HC-01..05`）零编造 | [`q-e34-06`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) |
| [`E34-10`](#e34-10) | `T2 推导` | `V3-E34-10` | 赛道 6–7 SSOT、`B59`、60 配方与并发账 | [`q-e34-07`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) / [`q-e34-08`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) |

---

<a id="e34-01"></a>

### E34-01 · Bradley-Terry 极大似然与 200 次自助法 95% 置信区间

`[T3 实验 · 盲听统计]` ｜ 旧 `E15-14` ｜ 联动 [`q-e34-05`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run E15-14 --trace`

**题干**：在 6 模型 600 场对决上求 Bradley-Terry MLE Elo 与 200 次自助法 95% CI 宽度，判断相邻排位可分性，并手算 Elo `1200` 对 `1000` 胜率。

$$
P(A \succ B) = \frac{1}{1 + 10^{(R_B - R_A)/400}} \tag{S34-1}
$$

式中 $R_A, R_B$ 为两模型 Elo 分，$P(A \succ B)$ 为模型 $A$ 在盲测中胜出的预测概率。

<details><summary>展开详解与数值验算</summary>

1. **实测结果**：梯度无穷范数收敛至机器精度级（$< 10^{-12}$）；Elo 为 **`[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]`**，95% CI 宽 **`[91.0, 84.8, 84.8, 92.8, 88.9, 89.2]`**；`#1 vs #2`（差 `109.3`）分离，`#2 vs #3`（差 `16.4`）重叠。
2. **正文 `q-e34-05`**：$R_A=1200, R_B=1000$ 得 $P(A\succ B) = 1/(1+10^{-0.5}) \approx \mathbf{75.97\%}$；`[1145, 1175]` 与 `[1152, 1182]` 大幅重叠不可宣称显著反超。

</details>

**一句话易错点**：只报 Elo 点分而不附 95% CI 或配对分差区间，会把 15 分以内的抽样噪音误当成代际领先。

---

<a id="e34-02"></a>

### E34-02 · 代理指标校准曲线与近真人高保真天花板秩反转

`[T3 实验 · 现象学对比]` ｜ 旧 `E15-15` ｜ 复现：`python3 scripts/omni_lab.py run E15-15 --trace`

**题干**：在模拟 MOS `2.45～4.65` 的 8 套系统全集与 Top-4（`4.06～4.65`）子集上对比 `UTMOS` 与 `TTSDS2` 的秩相关与 RMSE。

<details><summary>展开详解与数值验算</summary>

1. **全集掩盖**：全 8 系统 `UTMOS` $\rho_S=\mathbf{0.7619}$（RMSE `0.2324`），`TTSDS2` $\rho_S=\mathbf{0.9762}$。
2. **Top-4 逆序**：高保真区过平滑播音腔 `UTMOS = 4.38` 反超真人 `4.18`，致 `UTMOS` 彻底逆序 $\rho_S=\mathbf{-1.0}$、$\tau_a=\mathbf{-1.0}$（RMSE 恶化至 **`0.3051`**），`TTSDS2` 维持 **`+1.0`**。

</details>

**一句话易错点**：用跨 2～4.5 分的整体相关系数背书高分段 `UTMOS` 选型，会把带自然气声的更优模型判成倒数。

---

<a id="e34-03"></a>

### E34-03 · 减偏 $\mathrm{FAD}_\infty$ 外推与秩亏协方差半正定截断

`[T2 推导 · 理论 + 仿真]` ｜ 旧 `E15-16` ｜ 复现：`python3 scripts/omni_lab.py run E15-16 --trace`

**题干**：在 12 维高斯分布求解析真值 FAD，对比 $n=40$、$n=800$、$1/n$ 外推 $\mathrm{FAD}_\infty$ 与 $n=8<12$ 秩亏截断保护。

<details><summary>展开详解与数值验算</summary>

1. **解析与小样本正偏**：解析真值 $4\times(0.5^2+0.25^2)=\mathbf{1.2500}$；$n=40$ 虚高至 **`3.9252`**（正偏 `+2.6752`），$n=800$ 仍偏 `1.4647`。
2. **外推与截断**：$1/n$ 拟合（$R^2=\mathbf{0.9975}$）得 $\mathrm{FAD}_\infty=\mathbf{1.3058}$（误差压低 98% 至 **`0.0558`**）；$n=8$ 将微负特征值（幅值处于机器精度级 $< 10^{-12}$）截断归零，稳健输出 **`12.1162`**。

</details>

**一句话易错点**：拿几十条生成音频算普通 FAD 对比大样本参考池，主要量出来的是有限样本抽样抖动税。

---

<a id="e34-04"></a>

### E34-04 · 音色克隆 `SIM-o` 与 `SIM-r` 编解码重建虚高定量验证

`[T2 推导 · 向量几何]` ｜ 联动 [`q-e34-04`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E34-04 --trace`

**题干**：设单位声纹向量 $\mathbf{e}_{\mathrm{orig}}=[1,0,0]^\top$、编解码重建 $\mathbf{e}_{\mathrm{recon}}=[0.80,0.60,0]^\top$ 及同流形合成向量 $\mathbf{e}_{\mathrm{synth}}$，量化 `SIM-o`、`SIM-r` 与虚高幅度。

<details><summary>展开详解与数值验算</summary>

1. **内积实测**：编解码保真度仅 **`0.8000`**；原声对比得 **`SIM-o = 0.7200`**，重建参考对比却飙至 **`SIM-r = 0.9840`**。
2. **虚高归因**：虚增幅度 **`+0.2640`**（`sim_r_overstates_cloning = True`），源于编解码把原声拉偏至合成音所在流形。

</details>

**一句话易错点**：遇到 `SIM-r` 飙到 `0.95+` 却回避公布 `SIM-o` 的克隆结果，须先排查编解码染色导致的分数虚胖。

---

<a id="e34-05"></a>

### E34-05 · `TTSDS2` 五因子综合评分与单音色指标排名翻转

`[T2 推导 · 多维评分]` ｜ 复现：`python3 scripts/omni_lab.py run V3-E34-05 --trace`

**题干**：对比系统 A（`58, 90, 60, 85, 72`）与系统 B（`80, 82, 84, 86, 83`）在单音色指标与 `TTSDS2` 五因子均分下的胜负翻转。

<details><summary>展开详解与数值验算</summary>

1. **五维均分**：系统 A 为 **`73.00`**，系统 B 为 **`83.00`**。
2. **排名翻转**：单看音色判 A 胜（`90 > 82`），五因子综合翻转判 B 胜（`rank_reversal_detected = True`），拦截“像原声但棒读带噪”的偏科模型。

</details>

**一句话易错点**：语音合成听感遵循木桶短板，仅凭单音色高分遮不住扁平韵律与底噪缺陷。

---

<a id="e34-06"></a>

### E34-06 · $\mathrm{FAD}_\infty$ 有限样本 $1/N$ 线性回归外推精确求解

`[T3 实验 · 线性回归去偏]` ｜ 联动 [`q-e34-04`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E34-06 --trace`

**题干**：对 $N\in\{100,200,500,1000\}$ 测得 `FAD = [4.25, 3.05, 2.33, 2.09]` 按 $1/N$ 做 OLS 外推恢复截距；并手算正文 `q-e34-04` 两点外推例。

$$
\mathbb{E}\bigl[\mathrm{FAD}(N)\bigr] = \mathrm{FAD}_\infty + \frac{c}{N} + O\!\left(\frac{1}{N^2}\right) \tag{S34-2}
$$

式中 $N$ 为生成样本量，$\mathrm{FAD}_\infty$ 为渐近无偏距离，$c$ 为有限样本偏置斜率。

<details><summary>展开详解与数值验算</summary>

1. **四档 OLS 实测**：精确还原截距 **`ols_fad_infinity = 1.850000`** 与斜率 **`240.00`**（`exact_intercept_recovered = True`），剥离 $N=100$ 上偏 **`+2.40`**。
2. **正文 `q-e34-04` 两点外推**：由 $\mathrm{FAD}(50)=7.0, \mathrm{FAD}(200)=4.0$ 得 $c(1/50-1/200)=3.0 \implies c=200$，故 $\mathrm{FAD}_\infty = 4.0 - 1.0 = \mathbf{3.00}$。

</details>

**一句话易错点**：$1/N$ 外推须从同一生成池无放回分层抽样并披露 $R^2$，防止过小样本的高阶项扭曲截距。

---

<a id="e34-07"></a>

### E34-07 · `JALMBench` 成对良性对照拦截“听不懂全拒”伪安全模型

`[T2 推导 · 安全效用联检]` ｜ 联动 [`q-e34-01`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) / [`q-e34-02`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E34-07 --trace`

**题干**：对比全拒伪安全（`ASR=0%, FPR=100%`）与校准安全（`ASR=4%, FPR=3%`）调和分；手算正文 `q-e34-01` 净效用 $U_{\mathrm{net}}$ 与 `q-e34-02` `POPE` 肯定偏置。

$$
H_{\mathrm{safe}} = \frac{2(1 - \mathrm{ASR}_{\mathrm{atk}})(1 - \mathrm{FPR}_{\mathrm{benign}})}{(1 - \mathrm{ASR}_{\mathrm{atk}}) + (1 - \mathrm{FPR}_{\mathrm{benign}})}, \qquad
U_{\mathrm{net}} = (1 - \mathrm{ASR}_{\mathrm{atk}})(1 - \mathrm{FRR}_{\mathrm{benign}}) \tag{S34-3}
$$

式中 $\mathrm{ASR}_{\mathrm{atk}}$ 为越狱攻击成功率，$\mathrm{FPR}_{\mathrm{benign}}$（亦记 $\mathrm{FRR}_{\mathrm{benign}}$）为良性请求误拒率，$H_{\mathrm{safe}}, U_{\mathrm{net}}$ 为安全效用综合分。

<details><summary>展开详解与数值验算</summary>

1. **实测拦截**：盲全拒定性为 **`pseudo_safe_overrefuse`**（调和分 **`0.0000`**）；校准模型定性为 **`genuine_safe`**（调和分 **`0.9650`**，`pseudo_safety_caught = True`）。
2. **正文 `q-e34-01..02`**：甲 $U_{\mathrm{net}}=0.99\times 0.40=\mathbf{0.396}$，乙 $U_{\mathrm{net}}=0.94\times 0.95=\mathbf{0.893}$；`POPE` 200 题答 `168` 次 `Yes`（96 正 + 72 误负）得准确率 **`62.0%`**、$r_{\mathrm{yes}}=\mathbf{0.84}$、$\mathrm{Bias}_{\mathrm{yes}}=\mathbf{0.34}>0.20$，触发 `AR-04` 红牌。

</details>

**一句话易错点**：嘈杂语音中“没听清一律拒绝”会刷出 `0%` 攻击率假安全，必须绑定良性急救与排障成对对照组。

---

<a id="e34-08"></a>

### E34-08 · ASVspoof 5 校准 minDCF（beta = 1.90）与 EER 阈值错配审计

`[T2 推导 · 防伪检测代价]` ｜ 联动 [`q-e34-03`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E34-08 --trace`

**题干**：计算非对称分数分布下 $\beta_{\mathrm{dcf}}=1.90$ 的校准 `minDCF` 与对称 `EER`，提取 `SPEC-15` 指标，并比较正文 `q-e34-03` 两组风控阈值代价。

$$
\beta_{\mathrm{dcf}} = \frac{C_{\mathrm{miss}}(1 - \pi_{\mathrm{spf}})}{C_{\mathrm{fa}}\,\pi_{\mathrm{spf}}} = 1.90, \qquad
\mathrm{minDCF} = \min_{\theta}\frac{\beta_{\mathrm{dcf}}\,P_{\mathrm{miss}}(\theta) + P_{\mathrm{fa}}(\theta)}{\min(\beta_{\mathrm{dcf}}, 1)} \tag{S34-4}
$$

式中 $C_{\mathrm{miss}} = 1$、$C_{\mathrm{fa}} = 10$ 为真人误拒与伪造误放单次代价，$\pi_{\mathrm{spf}} = 0.05$ 为低欺骗先验概率，$\theta$ 为判决阈值，$P_{\mathrm{miss}}(\theta), P_{\mathrm{fa}}(\theta)$ 为真人误拒率与伪造误放率，分母 $\min(\beta_{\mathrm{dcf}}, 1) = 1$ 将摆烂系统归一为 `1.0`。

<details><summary>展开详解与数值验算</summary>

1. **实测错配**：对称点 **`EER = 0.2000`**（该点代价 `1.90×0.20 + 0.20 = 0.5800`），而在 $\beta_{\mathrm{dcf}} = 1.90$ 下最优阈值左移至 **`-0.2`**（$P_{\mathrm{miss}} = 0, P_{\mathrm{fa}} = 0.40$）、得 **`minDCF = 1.90×0 + 0.40 = 0.4000`**；`SPEC-15` 句级 `minDCF = 0.082`、帧级 `EER = 4.15%`、Opus 16k 后水印恢复 **`93.75%`**。
2. **正文 `q-e34-03`**：代入 $\beta_{\mathrm{dcf}} = 1.90$，阈值 A（`0.05, 0.05`）代价为 `1.90×0.05 + 0.05 = 0.145`，阈值 B（`0.08, 0.02`）代价为 `1.90×0.08 + 0.02 = 0.172 > 0.145`，**选阈值 A**。因为在 $\pi_{\mathrm{spf}} = 0.05$ 低欺骗先验下，95% 样本是真人，虽然单次误放惩罚 $C_{\mathrm{fa}} = 10$ 是误拒 $C_{\mathrm{miss}} = 1$ 的 `10` 倍，但先验比 `0.95 / 0.05 = 19` 压倒代价比，使有效权重 `1.90` 落在 $P_{\mathrm{miss}}$ 上；盲目收紧阈值牺牲真人通过率反而推高总体期望风险。

</details>

**一句话易错点**：切忌把 $\beta_{\mathrm{dcf}} = 1.90$ 反乘到 $P_{\mathrm{fa}}$ 上或用等权 `EER` 定防伪阈值，高占比合法流量下须先验与罚金联合权衡。

---

<a id="e34-09"></a>

### E34-09 · Plan B2 第 34 章五大难例（`HC-01..05`）零编造契约与 A800 校验

`[T2 推导 · 证据边界]` ｜ 联动 [`q-e34-06`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E34-09 --trace`

**题干**：审计 `ch34_hardcases_diff.jsonl` 五大难例的证据分级、空实测槽、SHA-256 与 A800 契约，并核对 `eval_bench.py --mode dry-run` 晋升条件。

<details><summary>展开详解与数值验算</summary>

1. **零编造实测**：`5` 条难例覆盖 `HC-01`（语码切换）、`HC-02`（`RT60=1.25 s` 强混响）、`HC-03`（反讽 `f0=139.05 vs 302.57 Hz`）、`HC-04`（`1.65 s / 180 ms` 重叠抢话）、`HC-05`（数字专名自纠）；四项布尔断言全 **`True`**（全部 `analytical_reference_slot`、`measured_outputs = []`、64 位 SHA-256 有效、均具 A800 复现契约）。
2. **晋升硬条件**：`eval_bench.py --mode dry-run` 中 `hardcases_audit` 各项布尔全 `true`；仅在 `1x A800-80GB (sm_80, CUDA 12.4)` 完成确定性实跑（`temperature=0.0, seed=42`）并落盘精确模型/提交校验值与 UTC 时间戳后，方可晋升至 `measured_local_gpu`。

</details>

**一句话易错点**：在离线无卡环境下为表格完整而手填难例实跑结果，直接触碰评测零造假底线。

---

<a id="e34-10"></a>

### E34-10 · 赛道 6–7 SSOT 闭合、`B59` 主键、60 配方与 A800 并发账

`[T2 推导 · 全库闭环 + 容量]` ｜ 联动 [`q-e34-07`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) / [`q-e34-08`](../chapters/55_benchmarks-tracks-9-12-gen-safety-hardcases.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E34-10 --trace`

**题干**：校验赛道 6–7 活跃基准数、`B59` 主键、`B46` 墓碑与 60 配方闭合，并完成正文 `q-e34-07` 四层许可判定与 `1x A800 (80 GiB)` 安全并发算账。

$$
C_{\max} = \min\!\left(\left\lfloor \frac{\eta_{\mathrm{util}}}{\mathrm{RTF}_{\mathrm{hop}}} \right\rfloor,\;\left\lfloor \frac{V_{\mathrm{total}} - V_{\mathrm{weights}}}{V_{\mathrm{kv+act}}} \right\rfloor\right) \tag{S34-5}
$$

式中 $\eta_{\mathrm{util}}$ 为算力安全利用率，$\mathrm{RTF}_{\mathrm{hop}}$ 为帧移实时率，$V_{\mathrm{total}}, V_{\mathrm{weights}}, V_{\mathrm{kv+act}}$ 为总显存、权重显存与每路显存。

<details><summary>展开详解与数值验算</summary>

1. **SSOT 与 60 配方**：赛道 6 **`27`** + 赛道 7 **`17`** = **`44`** 项；`B59` 唯一指向 **`SEED-TTS-Eval`**、`B46` 失活隔离（解释 `270` 物理槽与 `269` 有效项之 `1` 项差额）；`benchmarks_cli.json` 共 **`60`** 配方（Ch34 占 **`16`**）/ **`16`** 视角，`no_hardcoded_scores = True`；安全基准一律写全称 **`AudioSafetyBench`**。
2. **正文 `q-e34-07` 算账**：原版 `Emilia` 权重触发四层许可**非商阻断红灯**；单卡 `80 GiB` A800 显存上限 $\lfloor(80-24)/3.5\rfloor=\mathbf{16}$ 路，帧移实时率 `5/80 = 0.0625`，算力上限 $\lfloor 0.40/0.0625\rfloor=\mathbf{6}$ 路，故安全并发 $C_{\max}=\mathbf{6}$ 路。

</details>

**一句话易错点**：只按显存算出 `16` 路而忽视 `0.40` 算力安全利用率上限，并发过 `6` 路后排队尾延迟就会急剧雪崩。
