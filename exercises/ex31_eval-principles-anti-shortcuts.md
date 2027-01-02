# 卷七 · 第 31 章独立纯题解：评测原则、四大红线与反刷分方法

🌐 **简体中文** ｜ [English](../exercises_en/ex31_eval-principles-anti-shortcuts.md)

> 本册为 [第 31 章正文](../chapters/49_eval-first-principles-metrics-derivations.md) 独立纯题解，收录全部 **11** 题（`E31-01`～`E31-11`），继承旧 `E15-01`～`E15-07` 并新增 `G38` 内核与 `AR-01..08` 校验，覆盖章尾 `q-e31-01`～`q-e31-11`；大题见 [CAP-14](capstones.md#cap-14)。每题均可通过 `python3 scripts/omni_lab.py run <cli_spec_id> --trace` 独立复现。

| 题号 | 题型/难度 | CLI 复现 ID | 核心考题与反刷分机制 | 关联正文/溯源 |
| :---: | :---: | :---: | :--- | :--- |
| [`E31-01`](#e31-01) | `T1 热身` | `E15-01` | 最小编辑距离 WER / CER 与静音幻觉 | [`q-e31-06`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) / `E15-01` |
| [`E31-02`](#e31-02) | `T3 实验` | `E15-02` | Whisper 归一化五大陷阱与单边偏差 | [`q-e31-07`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) / `E15-02` |
| [`E31-03`](#e31-03) | `T1 热身` | `E15-03` | 中英混读 MER 与帧移 `RTF_hop` 延迟账 | [`q-e31-03`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) / `E15-03` |
| [`E31-04`](#e31-04) | `T2 推导` | `E15-04` | 多说话人会议 `cpWER` 最小置换搜索 | 旧 `E15-04` |
| [`E31-05`](#e31-05) | `T3 实验` | `E15-05` | 红线一：跨面板 MOS 漂移 vs 配对 CMOS | [`q-e31-02`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) / `E15-05` |
| [`E31-06`](#e31-06) | `T2 推导` | `E15-06` | 红线二 A：`SIM-o` vs `SIM-r` 染色反转 | [`q-e31-05`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) / `E15-06` |
| [`E31-07`](#e31-07) | `T3 实验` | `E15-07` | 红线二 B：DEAF 盲区与 AudioJudge 偏置 | 旧 `E15-07` |
| [`E31-08`](#e31-08) | `T3 实验` | `V3-E31-08` | `G38` `SI-SDR`（`6.0206 dB`）与正交性 | [`q-e31-04`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) |
| [`E31-09`](#e31-09) | `T3 实验` | `V3-E31-09` | `G38` 短时 `STOI` 与门控 `LUFS` 静音剔除 | [`q-e31-04`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) |
| [`E31-10`](#e31-10) | `T2 推导` | `V3-E31-10` | `G38` `AR-01` 遮音门控与类内去混杂 | [`q-e31-01`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) / [`q-e31-08`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) |
| [`E31-11`](#e31-11) | `T4 系统` | `V3-E31-11` | `AR-01..08` 八闸口批校验与 MVP 门禁 | [`q-e31-09`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) / [`q-e31-10`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) / [`q-e31-11`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) |

---

<a id="e31-01"></a>

### E31-01 · 最小编辑距离 WER / CER 与静音循环幻觉上界

`[T1 热身 · 手算 + 填空]` ｜ 旧 `E15-01` ｜ 联动 [`q-e31-06`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run E15-01 --trace`

**题干**：对 8 词英语句对求守恒分项与 WER；求 2 词后循环插 4 遍 `"thank you"` 的 WER、7 字中文 CER，并证明 $\mathrm{WER} > 100\%$ 的充要条件。

$$
N_C + N_S + N_D = N_{\mathrm{ref}}, \qquad
N_C + N_S + N_I = M_{\mathrm{hyp}}, \qquad
\mathrm{WER} = \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}} \tag{S31-1}
$$

式中 $N_C, N_S, N_D, N_I$ 为正确、替换、删除、插入词数，$N_{\mathrm{ref}}, M_{\mathrm{hyp}}$ 为参考与假设词数。

<details><summary>展开详解与数值验算</summary>

1. **英文与中文实测**：匹配 `6` 词（$N_C=6$）、替换 `1`、删除 `1`、插入 `1`，守恒 $6+1+1=8$，得 $\mathrm{WER} = 3/8 = \mathbf{37.50\%}$；中文 `"今天天气非常好"` 对 `"今天气非常的好"` 漏 `1` 插 `1`，得 $\mathrm{CER} = 2/7 = \mathbf{28.57\%}$。
2. **幻觉突破 `100%`**：2 词参考后插入 8 词得 $\mathrm{WER} = 8/2 = \mathbf{400.0\%}$；因 $N_S+N_D=N_{\mathrm{ref}}-N_C$，代入得 $\mathrm{WER}=1+(N_I-N_C)/N_{\mathrm{ref}}$，故充要条件为 $N_I > N_C$。
3. **正文 `q-e31-06` 6 词句对**：对参考 `["turn","on","living","room","warm","lights"]` 与假设 `["turn","off","living","warm","white","lights"]` 构造最优对齐：`turn=C, on->off=S, living=C, room->∅=D, warm=C, ∅->white=I, lights=C`，得 $N_C=4, N_S=1, N_D=1, N_I=1$，严格验证 $4+1+1=6=N$ 与 $4+1+1=6=M$，$\mathrm{WER}=3/6=\mathbf{50.0\%}$。

</details>

**一句话易错点**：WER 没有 `100%` 上限，静音循环插入会把单句错率拉到数百个百分点并直接击穿整集微平均。

---

<a id="e31-02"></a>

### E31-02 · Whisper 文本归一化器五大陷阱与单边错配偏差

`[T3 实验 · 零 GPU 实跑]` ｜ 旧 `E15-02` ｜ 联动 [`q-e31-07`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run E15-02 --trace`

**题干**：对仅含 1 处真错（`Boston -> Austin`）的 5 句对，对比原始、基础、双边 Whisper 与单边仅假设归一化 WER，并说明幂等性要求。

<details><summary>展开详解与数值验算</summary>

1. **四档实测**：原始 **`62.50%`** → 基础小写去标点 **`44.12%`** → 双边 Whisper 收敛至 $1/33 = \mathbf{3.03\%}$ → 单边仅归一化假设飙至 **`71.88%`**。
2. **偏差与幂等**：原始与双边差 **`+59.47 pp`**，单边错配炸出 **`+68.84 pp`** 幽灵误差；归一化器须双边施加且满足幂等 $f(f(x))=f(x)$ 防二次清洗漂移。
3. **正文 `q-e31-07`（`Sim-12` 预设 2 `numCurrency` 与非幂等反例）**：全关状态得 `WER = 100.00%`（`1/1`）、`CER = 62.07%`（`18/29`）、`MER = 133.33%`（`16/12`）；仅开 `sw_numNorm + sw_stripPunct + sw_cjkSpaceSplit` 后仅余 `Boston -> Austin` 唯一真错，骤降至 `WER = 10.00%`（`1/10`）、`CER = 9.38%`（`3/32`）、`MER = 7.69%`（`1/13`）；再开 `sw_asymmetric` 单边清洗则飙升至 `WER = 1000.00%`（`+990.00 pp`）、`CER = 41.38%`（`+32.00 pp`）、`MER = 25.00%`（`+17.31 pp`）。非幂等正则反例：若规则 `re.sub(r"a", "aa", s)` 每次将字母 `a` 翻倍，则 $f(\text{"a"})=\text{"aa"} \ne f(f(\text{"a"}))=\text{"aaaa"}$，文本在多阶段流水线每多洗一遍就持续膨胀变形，彻底破坏跨实验复现性。

</details>

**一句话易错点**：跨论文比较 ASR 错率时若不锁死同一双边幂等归一化器，格式口径差常比模型代际差还大。

---

<a id="e31-03"></a>

### E31-03 · 中英混读 MER 对比不安全英文正则、纯字符 CER 与帧移 `RTF_hop` 延迟账

`[T1 热身 · 纸笔手算]` ｜ 旧 `E15-03` ｜ 联动 [`q-e31-03`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run E15-03 --trace`

**题干**：对比中英等义标点句与单英文词替换句（`"请打开 Whisper 模型"` 对 `"请打开 WavLM 模型"`）在空格正则 WER、原始 CER 与标准 MER 下的差异；并手算正文 `q-e31-03`（`400 ms` 滑窗、`100 ms` 帧移、`2` 帧前瞻、8 路并发耗时 `115 ms`）的 $\mathrm{RTF}_{\mathrm{hop}}$、每秒净积压与算法延迟下界 $L_{\mathrm{algo}}$。

<details><summary>展开详解与数值验算</summary>

1. **等义标点句**：空格正则 WER 虚高达 `2/5 = 40.00%`，保留标点 CER 为 `3/33 = 9.09%`，标准 MER（汉字逐字、英文逐词）精确得 **`0/16 = 0.00%`**。
2. **单英文词替换**：空格 WER `1/3 = 33.33%`，纯字符 CER 按字母逐一罚分飙至 **`6/12 = 50.00%`**，标准 MER 合理记 **`1/6 = 16.67%`**。
3. **正文 `q-e31-03`（红线三帧移 `RTF_hop` 与双重口径错误）**：按式 `(31-3)` 与 `(31-4)` 计算，真实帧移实时率 $\mathrm{RTF}_{\mathrm{hop}} = 115 / 100 = \mathbf{1.15} > 1$（超时不可实时），每 `100 ms` 步长多耗 `15 ms`，即每秒净积压 `10 × 15 = 150 ms`；算法延迟下界 $L_{\mathrm{algo}} = D_{\mathrm{hop}}(1 + L_{\mathrm{la}}) = 100 \times (1 + 2) = \mathbf{300\ ms}$。称其为“严格因果实时模型”属双重口径错误：① 含 `2` 帧未来前瞻（$L_{\mathrm{la}} = 2 > 0$），并非严格因果；② 8 路并发 $\mathrm{RTF}_{\mathrm{hop}} = 1.15 > 1$ 必然持续积压，并非实时——仅当误除以 `400 ms` 滑窗总长时才会得出虚假的 `RTF_win = 115 / 400 = 0.2875`。

</details>

**一句话易错点**：中英混说用纯字符 CER 会让一个英文词错等效于 6～10 个汉字全错，严重扭曲真实水平。

---

<a id="e31-04"></a>

### E31-04 · 多说话人会议 `cpWER` 的最小置换搜索

`[T2 推导 · 纸笔 + 实验]` ｜ 旧 `E15-04` ｜ 复现：`python3 scripts/omni_lab.py run E15-04 --trace`

**题干**：3 人 25 词会议中预测将 `spk_A/B` 标签互换且 `A` 段错 1 词（`faster -> lower`），对比未置换直算 WER 与遍历 $3!$ 排列所得 `cpWER`。

<details><summary>展开详解与数值验算</summary>

1. **未置换失真**：按聚类默认编号直算得虚假高错率 **`72.00%`**（`18/25`）。
2. **最小置换求解**：最优映射 `(spk_A -> spk_1, spk_B -> spk_0, spk_C -> spk_2)` 仅余 1 词替换（`S=1, D=0, I=0`），精确得 **`cpWER = 4.00%`**（`1/25`）。

</details>

**一句话易错点**：说话人聚类编号本身无序，漏做全局最小置换匹配会把完全准确的分离结果判成严重错误。

---

<a id="e31-05"></a>

### E31-05 · 红线一：跨听测面板 MOS 锚点漂移对比同面板配对 CMOS

`[T3 实验 · 仿真 + 统计]` ｜ 旧 `E15-05` ｜ 联动 [`q-e31-02`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run E15-05 --trace`

**题干**：对比 2 号系统分置弱/强面板的绝对 MOS 漂移与同面板配对 CMOS；证明个体偏置 $b_u$ 相消，并手算 `[+1.0, +0.5, +1.5, -0.5, +2.0, +1.0]` 的 Wilcoxon 秩和。

$$
d_u = y_{u,A} - y_{u,B} = (\mu_A - \mu_B) + (\varepsilon_{u,A} - \varepsilon_{u,B}) \tag{S31-2}
$$

式中 $y_{u,A}, y_{u,B}$ 为评委 $u$ 对两系统评分，$\mu_A, \mu_B$ 为真值均值，$\varepsilon$ 为随机误差，评委严宽偏置 $b_u$ 在做差中精确抵消。

<details><summary>展开详解与数值验算</summary>

1. **跨面板漂移实测**：2 号系统弱面板得 **`3.818`**、强面板骤降至 **`2.989`**，虚漂 **`+0.830` 分**；同面板配对 CMOS 为 **`+1.345 ± 0.091`**（95% CI）。
2. **正文 `q-e31-02` 手算**：6 组差值绝对值赋并列秩得 `0.5(1.5), -0.5(1.5), 1.0(3.5), 1.0(3.5), 1.5(5), 2.0(6)`，故 $W^+ = \mathbf{19.5}$、$W^- = \mathbf{1.5}$、均值 $\bar{d} = \mathbf{+0.9167}$。

</details>

**一句话易错点**：不同论文的绝对 MOS 处于不同参考锚点面板，跨文直接相减 `0.2` 分毫无统计意义。

---

<a id="e31-06"></a>

### E31-06 · 红线二 A：`SIM-o` 与 `SIM-r` 染色膨胀及跨编解码器排位反转

`[T2 推导 · 理论 + 仿真]` ｜ 旧 `E15-06` ｜ 联动 [`q-e31-05`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run E15-06 --trace`

**题干**：对比干净编解码器 A（$\beta_{\mathrm{col}}=0.10$）与强染色 B（$\beta_{\mathrm{col}}=0.68$）的理论与 64 维实测 `SIM-o` / `SIM-r`，核对排位反转机理。

$$
\mathrm{SIM\text{-}o} = \frac{\gamma}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathrm{SIM\text{-}r} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}} \tag{S31-3}
$$

式中 $\alpha, \gamma$ 为重建与生成保留的真实音色分量，$\eta$ 为合成随机误差，$\beta_{\mathrm{col}}$ 为编解码同源染色分量。

<details><summary>展开详解与数值验算</summary>

1. **理论与实测**：A 理论 `0.7886 / 0.7948`、64 维实测 **`0.7867 / 0.7911`**；B 理论 `0.6024 / 0.8641`（理论正偏 **`+0.2617`**）、实测 **`0.6019 / 0.8609`**。
2. **反转根因**：`SIM-r` 分子含同源染色平方项 $+\beta_{\mathrm{col}}^2 = 0.4624$，让更失真的 B 反超 A（`rank_inverted_under_sim_r = True`）。
3. **正文 `q-e31-05`（`toy14` 指定参数手算与 `--verify` 三项陷阱读数）**：代入系统 A（$\alpha=0.92, \gamma=0.72, \eta=0.55, \beta_{\mathrm{col}}=0.15$）得 $\mathrm{SIM\text{-}o}_A = \mathbf{0.7840}$、$\mathrm{SIM\text{-}r}_A = \mathbf{0.8001}$；代入系统 B（$\alpha=0.68, \gamma=0.58, \eta=0.55, \beta_{\mathrm{col}}=0.75$）得 $\mathrm{SIM\text{-}o}_B = \mathbf{0.5292}$、$\mathrm{SIM\text{-}r}_B = \mathbf{0.8623}$。实跑 `toy14_eval_trap_norm_simr.py --verify` 精确对拍三项陷阱读数：单边幽灵 `asymWER = 100%` 对双边 `sym = 0%`、静音循环复读 `loopWER = 200%`、以及 `SIM-r` 反转 `B = 0.862 > A = 0.800` 对 `SIM-o` 扶正 `A = 0.784 > B = 0.529`。

</details>

**一句话易错点**：跨编解码器或跨论文比较音色克隆只认原声参考 **`SIM-o`**，`SIM-r` 仅限同一编解码器内部消融。

---

<a id="e31-07"></a>

### E31-07 · 红线二 B：DEAF 声学盲区与 AudioJudge 顺序翻转偏置

`[T3 实验 · 机理仿真]` ｜ 旧 `E15-07` ｜ 复现：`python3 scripts/omni_lab.py run E15-07 --trace`

**题干**：在 200 对声学-文本冲突与成对裁判下，量化声学忠实率、文本劫持率、首位胜率与双向互换一致集准确率。

<details><summary>展开详解与数值验算</summary>

1. **DEAF 文本劫持**：冲突探针上声学忠实率仅 **`16.0%`**，文本劫持率高达 **`84.0%`**。
2. **双向互换消偏**：单向首位选中率 **`74.0%`**、原始准确 **`71.0%`**；互换 `(A,B)+(B,A)` 暴露 **`52.0%`** 顺序翻转率，取双向一致子集后准确率升至 **`100.0%`**。

</details>

**一句话易错点**：单向调用大模型做音频成对打分而不做 `(A,B)/(B,A)` 互换去偏，仅靠排首位即可凭空多赢超 `20 pp`。

---

<a id="e31-08"></a>

### E31-08 · `G38` 尺度不变 `SI-SDR`（`6.0206 dB`）与 10 倍缩放正交证明

`[T3 实验 · 推导 + 核验]` ｜ 联动 [`q-e31-04`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E31-08 --trace`

**题干**：对 $\mathbf{s}=[2,0]^\top$、$\hat{\mathbf{s}}=[4,2]^\top$ 手算投影因子 $\alpha_{\mathrm{proj}}$、`SI-SDR` 与正交内积，验证 $10\hat{\mathbf{s}}$ 缩放不变性。

$$
\alpha_{\mathrm{proj}} = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad
\mathbf{e}_{\mathrm{noise}} = \hat{\mathbf{s}} - \alpha_{\mathrm{proj}}\mathbf{s}, \qquad
\mathrm{SI\text{-}SDR} = 10\log_{10}\frac{\|\alpha_{\mathrm{proj}}\mathbf{s}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2} \tag{S31-4}
$$

式中 $\mathbf{s}, \hat{\mathbf{s}}$ 为参考与估计波形，$\alpha_{\mathrm{proj}}$ 为最优缩放投影系数，$\mathbf{e}_{\mathrm{noise}}$ 为与目标正交的残差。

<details><summary>展开详解与数值验算</summary>

1. **精确解**：$\alpha_{\mathrm{proj}} = 8/4 = \mathbf{2.0}$，$\mathbf{s}_{\mathrm{target}}=[4,0]^\top$，$\mathbf{e}_{\mathrm{noise}}=[0,2]^\top$，正交内积 **`0.0`**，$\mathrm{SI\text{-}SDR}=10\log_{10}4 = \mathbf{6.020600\ dB}$。
2. **缩放不变**：$10\hat{\mathbf{s}}$ 使分子分母同乘 $100$ 约去，实测浮点漂移处于机器精度级（$< 10^{-12}\ \mathrm{dB}$，`invariance_verified = True`）。

</details>

**一句话易错点**：`SI-SDR` 消除了全局音量缩放敏感性，但对采样级时间延迟依然极度敏感，评测前须确保帧对齐。

---

<a id="e31-09"></a>

### E31-09 · `G38` 短时 `STOI` 代理与 BS.1770-4 相对门控 `LUFS`

`[T3 实验 · 信号处理内核]` ｜ 联动 [`q-e31-04`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E31-09 --trace`

**题干**：对比干净/带噪短时 `STOI` 代理，并验证拼接 `-30 dB` 静音窗后 BS.1770-4 相对门控如何防响度被拉低。

<details><summary>展开详解与数值验算</summary>

1. **`STOI` 代理**：干净自测 **`1.0000`**，加 $\sigma=0.15$ 噪声降至 **`0.4733`**（精确 `0.473286`）。
2. **`LUFS` 门控**：纯活跃段 **`-16.9701 LUFS`**；拼接 `-30 dB` 静音后，该段高于 `-70 LUFS` 绝对门却低于相对门 `-10 LU`，剔除 **`5`** 个静默块使门控响度保持 **`-17.8707 LUFS`**（偏移 **`0.901 dB`**），而非门控跌至 **`-19.9759 LUFS`**（偏移 **`3.006 dB`**）。

</details>

**一句话易错点**：不用相对门控的普通 RMS 响度归一会把留白长的录音整体放大 `3 dB` 以上，直接破坏盲听对比公平。

---

<a id="e31-10"></a>

### E31-10 · `G38` `AR-01` 遮音增益门控与类内正交去混杂

`[T2 推导 · 门控 + 去混杂]` ｜ 联动 [`q-e31-01`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) / [`q-e31-08`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E31-10 --trace`

**题干**：按 $\Delta_{\min}=0.10$ 与盲答上限 `0.60` 裁定三模型 `AR-01` 结果，并总结正文 `q-e31-01` 六项追问与 `q-e31-08` 类内正交去混杂 $\mathbf{P}_\perp$。

$$
\Delta_{\mathrm{audio}} = \mathrm{Acc}_{\mathrm{audio}} - \mathrm{Acc}_{\mathrm{blind}}, \qquad
\mathrm{Gate}_{\mathrm{AR\text{-}01}} = \mathbb{I}\!\left(\Delta_{\mathrm{audio}} \ge 0.10 \;\land\; \mathrm{Acc}_{\mathrm{blind}} \le 0.60\right) \tag{S31-5}
$$

式中 $\mathrm{Acc}_{\mathrm{audio}}, \mathrm{Acc}_{\mathrm{blind}}$ 为真音频与静音盲答准确率，$\Delta_{\mathrm{audio}}$ 为净声学增益。

<details><summary>展开详解与数值验算</summary>

1. **三模型实测**：真实依赖（`0.84 vs 0.32`）增益 **`+0.52`** 通过；文本捷径（`0.84 vs 0.79`）增益 **`+0.05`** 拦截；边界模型（`0.75 vs 0.65`）因盲答超 `0.60` 仍拦截（`high_blind_blocked = True`）。
2. **联动 `q-e31-01,08`**：追问 `MMAU` 版本/遮音、`SIM-o/r`、`RTF_hop`、SKU、CI 与同口径基线；类内相减得纯设备偏移 $[0,3]^\top$ 后经 $\mathbf{P}_\perp$ 保留真实目标，跨类减全局均值则会损毁信号。

</details>

**一句话易错点**：`AR-01` 须同时约束增益下限与盲答上限，防止题目已被文本猜对超六成的泄露集混过验收。

---

<a id="e31-11"></a>

### E31-11 · `AR-01..08` 八大反捷径闸口批校验与 MVP 门禁审查

`[T4 系统 · 全闸口闭环]` ｜ 联动 [`q-e31-09`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) / [`q-e31-10`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) / [`q-e31-11`](../chapters/49_eval-first-principles-metrics-derivations.md#sec-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E31-11 --trace`

**题干**：批校验 `AR-01..08` 八闸口及 `Yes-Rate = 0.71` 红牌拦截，并核算正文 `q-e31-09`（`85% / 34% / 64% / 78%` 逐条裁定）、`q-e31-10` 盲测样本量与 $\mathrm{Pass}^4$ 偏差，以及 `q-e31-11` 25 条 MVP 整改方案。

<details><summary>展开详解与数值验算</summary>

1. **八闸口实测**：`AR-01..08` 全通 **`8/8`**（含 `benchmarks_cli.json` 60 配方零硬编码）；反例 `Yes-Rate = 0.71`（偏差 `0.21 > 0.20`）触发 `AR-04` 红牌（`True`）。
2. **正文 `q-e31-09`（`AR-01 / AR-02 / AR-04` 逐条裁定）**：① `AR-01`：净声学增益 $\Delta_{\mathrm{audio}} = 85\% - 64\% = +21\ \mathrm{pp} \ge 10\ \mathrm{pp}$，但静音盲答率 **`64% > 60%`** 越过盲答上限，触发 `AR-01` 红牌阻断（暴露文本可猜泄露）；② `AR-02`：条件推理保持率 $P(\mathrm{Multi}\mid\mathrm{Single}) = 34\% / 85\% = \mathbf{40.0\%}$，单跳到多跳流失 `60.0%`，判定跨模态接地断裂；③ `AR-04`：肯定偏置 $\lvert 78\% - 50\% \rvert = \mathbf{28\ \mathrm{pp}} > 20\ \mathrm{pp}$，触发 `AR-04` 红牌阻断。综合发版裁定为**一票否决禁止上线（BLOCK）**。
3. **联动 `q-e31-10..11`**：辨 `15` Elo 需 $n \ge (681/15)^2 \approx \mathbf{2{,}061}$ 场；两任务 `0.90/0.50` 真实 $\mathrm{Pass}^4 = \mathbf{0.3593}$ 而均值四次方仅 **`0.2401`**（低估 `11.92 pp`）；25 条录音多对 1 条无统计效力，须两天内扩至 `150～300` 条四层分层只读集。

</details>

**一句话易错点**：用二三十条样本多对一两条即拍板发版，本质是在拿随机噪音冒充工程增益。
