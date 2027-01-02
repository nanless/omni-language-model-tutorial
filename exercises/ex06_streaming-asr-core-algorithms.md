# 配套纯题解 · 第 6 章 · 流式语音识别核心算法与解码引擎

🌐 **简体中文** ｜ [English](../exercises_en/ex06_streaming-asr-core-algorithms.md)

> 本分册为 [第 6 章 · 流式语音识别核心算法与解码引擎](../chapters/10_streaming-asr-core-algorithms.md) 的独立纯题解（卷七），收录本章 **12** 道零 GPU 练习（`E06-01`～`E06-12`），公式均使用独立题解式号前缀 `S6-k`。
>
> - **返回主干正文**：[第 6 章 · 流式语音识别核心算法与解码引擎](../chapters/10_streaming-asr-core-algorithms.md)
> - **批量复现命令**：`python3 scripts/omni_lab.py run <cli_spec_id> --trace`（`E06-02` 另配填空校验 `omni_lab.py check E04-02`）

## 本章题解核心关系与速查表

本章 12 道题系统覆盖现代流式与离线 ASR 的核心数学引擎。先列出贯通 CTC 解析梯度与 ILME 贝叶斯重打分的两条主干方程：

$$
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = p_{t,k} - \gamma_t(k), \qquad
S_{\mathrm{ILME}}(\mathbf{y}\mid \mathbf{x}) = \ln P_{\mathrm{ASR}}(\mathbf{y}\mid \mathbf{x}) - \lambda_{\mathrm{ilm}}\ln P_{\mathrm{ILM}}(\mathbf{y}) + \lambda_{\mathrm{ext}}\ln P_{\mathrm{LM}}(\mathbf{y})
\tag{S6-1}
$$

式中：$p_{t,k}$ 为 $t$ 时刻类别 $k$ 的 Softmax 发射概率，$\gamma_t(k)$ 为前后向算法给出的总对齐后验占用概率；$\lambda_{\mathrm{ilm}}$ 与 $\lambda_{\mathrm{ext}}$ 分别为内部语言模型扣除权重与外部语言模型融合权重，安全边界要求满足 $\lambda_{\mathrm{ilm}} \le \lambda_{\mathrm{ext}}$。

| 题号 | 难度与类型 | 核心主题 | CLI 复现 ID | 学生填空校验 |
|---|---|---|---|---|
| [`E06-01`](#e06-01) | `T1` 热身 · 评测 | 原始 WER 归一化陷阱与中文 CER 编辑距离 | `E04-01` | — |
| [`E06-02`](#e06-02) | `T2` 推导 · 反例 | CTC 贪心失配反例与前向 DP 交叉核验 | `E04-02` | `omni_lab.py check E04-02` |
| [`E06-03`](#e06-03) | `T3` 实验 · 推导 | 二维 `(t, u)` RNN-T 前向格点 DP 与 `U > T` | `E04-03` | — |
| [`E06-04`](#e06-04) | `T2` 推导 · 加速 | TDT 跳帧加速比与 RNN-T 精确退化极限 | `E04-04` | — |
| [`E06-05`](#e06-05) | `T1` 热身 · 前沿 | Encoder–Projector–LLM 速率账与帕累托前沿 | `E04-05` | — |
| [`E06-06`](#e06-06) | `T1` 热身 · 流式 | 流式三规则端点检测与 X-ASR 延迟–精度权衡 | `E04-06` | — |
| [`E06-07`](#e06-07) | `T3` 实验 · 抑制 | 静音幻觉注意力探针与幻觉空间正交投影 | `E04-08` | — |
| [`E06-08`](#e06-08) | `T3` 实验 · 流式 | 流式 LCP 部分假设稳定器与字幕闪回消除 | `E04-09` | — |
| [`E06-09`](#e06-09) | `T2` 推导 · 内核 | CTC 对数域前后向解析梯度与前缀束反例 | `V3-E06-09` | — |
| [`E06-10`](#e06-10) | `T3` 实验 · 内核 | 外部 LM 浅融合、ILME 扣除与过扣警报 | `V3-E06-10` | — |
| [`E06-11`](#e06-11) | `T3` 实验 · 内核 | Pruned RNN-T 剪枝与 TDT `<blank>` 禁 `d=0` | `V3-E06-11` | — |
| [`E06-12`](#e06-12) | `T4` 系统 · 内核 | Whisper 30 s Seek 状态机与三阀防幻觉回退 | `V3-E06-12` | — |

### 正文章尾思考题 ↔ 本册 CLI 题解双向导航

| 正文章尾题号 | 正文核心题干 | 本册对应 CLI 题解 | 覆盖说明 |
|---|---|---|---|
| [`q-e06-01`](../chapters/10_streaming-asr-core-algorithms.md#sec-10-1) | `"letter"` 最小帧数与 `[0.6, 0.4]` 3 帧 CTC 梯度 | [`E06-09`](#e06-09) | CLI 用 `[0.5, 0.5]`；文末按 `[0.6, 0.4]` 精确复算 |
| [`q-e06-02`](../chapters/10_streaming-asr-core-algorithms.md#sec-10-1) | `G10` 双轨前缀束追踪与错误叠加 LM 诊断 | [`E06-02`](#e06-02)、[`E06-09`](#e06-09) | 文末补充将 LM 混入声学递推态的畸变分析 |
| [`q-e06-03`](../chapters/10_streaming-asr-core-algorithms.md#sec-10-1) | `G11` ILME 临界过扣阈值解析求解 | [`E06-10`](#e06-10) | 文末按 §6.3.2 数值求解安全窗口 `(0, 0.50]` 与临界 `0.60` |
| [`q-e06-04`](../chapters/10_streaming-asr-core-algorithms.md#sec-10-1) | `G12` 4D Joiner 显存与 TDT `[5, 2, 2, 1]` 重归一 | [`E06-11`](#e06-11) | CLI 用 `[4, 3, 1]`；文末按正文参数核算显存与分布 |
| [`q-e06-05`](../chapters/10_streaming-asr-core-algorithms.md#sec-10-1) | `G13` Whisper `75 s` 滑窗三现场压测 | [`E06-12`](#e06-12) | CLI 用 `42 s`；文末给出 `75 s` 三窗状态转移日志 |
| [`q-e06-06`](../chapters/10_streaming-asr-core-algorithms.md#sec-10-1) | 实时字幕与离线高精双模 ASR 引擎选型 | 见文末补充点拨 | 独立于 CLI 题，文末给出双路架构与验收口径 |

---

<a id="e06-01"></a>

### E06-01：跨 100% 原始 WER 的货币/缩写/英美拼写归一化陷阱与中文 CER

- **题型 / 难度**：编辑距离评测核验（`T1` 热身）
- **复现命令**：`python3 scripts/omni_lab.py run E04-01 --trace`

**题干**：（1）在基础例上求 `"Hello, uh, it costs twenty dollars today."` 对 `"hello it costs twenty dollars today"` 关/开归一化 WER，及 `"今天下午三点开会。"` 对 `"今天下午四点开回。"` 去标点 CER；（2）在脚本完整货币/缩写/拼写例上核验原始 WER 突破 `100%` 后经 ITN 与去填充词归零，及 `10` 字中文 CER。

$$
\mathrm{WER} = \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}} \times 100\%
\tag{S6-2}
$$

式中：$N_S, N_D, N_I$ 分别为替换、删除与插入数，$N_{\mathrm{ref}}$ 为参考序列词数（中文 CER 按字计）。

<details><summary>展开参考解答与数值验算</summary>

1. **Levenshtein 编辑错误率口径**：按式 `(S6-2)` 计算词/字错误率；因插入数不受 $N_{\mathrm{ref}}$ 限制，原始 WER 可以突破 `100%`。
2. **双算例精确核验**：
    - **基础工作例**：关闭归一化按空格 `7` 词计 $N_S=2, N_D=1, N_I=0$，得 `WER = 3/7 = 42.86%`；开启归一化剥离大小写、标点与 `"uh"` 后 `6` 词全配得 `0.0%`；中文去句号 `8` 字错 `2` 字得 `CER = 25.0%`；
    - **完整归一化陷阱例**：含货币、缩写与英美拼写差异时，未归一化出现 $N_S=6, N_D=0, N_I=3$，原始 `WER = 112.5%`；仅开 ITN 保留口语填充词时降至 `10.0%`；统一去填充词与规范化后精确归零（`0.0%`）；`10` 字中文对照例 $N_S=2$ 得 `CER = 20.0%`。

</details>

> **易错提示**：跨论文直接对比不同模型 WER 时，必须确认是否使用同一套文本归一化脚本（如 Whisper Normalizer）；否则同一批音频的得分差距可能完全来自标点、数字读法或口语填充词口径不同。

---

<a id="e06-02"></a>

### E06-02：CTC 贪心失配反例与前向 DP 交叉核验

- **题型 / 难度**：对齐概率推导（`T2` 推导）
- **复现命令**：`python3 scripts/omni_lab.py run E04-02 --trace` ｜ **填空校验**：`python3 scripts/omni_lab.py check E04-02`

**题干**：设词表为 $\{\varnothing, \mathrm{a}\}$：（1）在两帧发射概率均为 `[0.55, 0.45]` 的经典反例上，分别计算贪心解码与前缀束搜索的最优输出及概率；（2）在 `3` 帧发射概率 `[0.5, 0.5]`、`[0.4, 0.6]`、`[0.7, 0.3]` 上手算折叠为 `"a"` 的精确边缘概率并与前向 DP 核对误差。

$$
P_{\mathrm{CTC}}(\text{"a"}) = 1 - 0.14 - 0.06 = 0.80
\tag{S6-3}
$$

式中：相减的两项覆盖了全部非 `"a"` 合法折叠结果。

<details><summary>展开参考解答与数值验算</summary>

1. **2 帧贪心失配反例**：
    - **贪心解码**：每帧独立选最高概率符号 $\varnothing$，得到唯一路径 $(\varnothing, \varnothing)$，折叠为空串，路径概率仅 $0.55^2 = 0.3025$；
    - **前缀束边缘求和**：合并折叠为 `"a"` 的全部 `3` 条合法路径 $(\varnothing,\mathrm{a}), (\mathrm{a},\varnothing), (\mathrm{a},\mathrm{a})$，总概率为 $0.2475 + 0.2475 + 0.2025 = 0.6975$，以逾 `2.3×` 优势压倒空串。
2. **3 帧锚点精确手算**：`8` 条总路径中仅全空 $(\varnothing,\varnothing,\varnothing)$（概率 $0.5 \times 0.4 \times 0.7 = 0.14$）与双字 $(\mathrm{a},\varnothing,\mathrm{a})$（概率 $0.5 \times 0.4 \times 0.3 = 0.06$）不折叠为 `"a"`，由式 `(S6-3)` 得精确边缘概率 `0.80`。实测与前向对数 DP 误差为机器精度级（$< 10^{-12}$，双精度机器零）。

</details>

> **易错提示**：CTC 的多对一折叠算子把多条不同起止位置的路径汇聚到同一条文本，逐帧贪心只看单条最粗路径，极易在空白概率略高于半数时漏字或输出空串。

---

<a id="e06-03"></a>

### E06-03：二维 `(t, u)` RNN-T 前向格点 DP 与 `U > T` 可行性验证

- **题型 / 难度**：二维动态规划核验（`T3` 实验）
- **复现命令**：`python3 scripts/omni_lab.py run E04-03 --trace`

**题干**：在词表 $V = 3$（种子 `503`）上，推导并验证 RNN-T 二维单调格点 $(t, u)$ 在 $(T=3, U=2)$ 与 $(T=2, U=3)$（即输出字数多于声学帧数 $U > T$）两种构型下的合法路径总数，并核对前向 DP 与暴力路径枚举的绝对误差。

$$
N_{\mathrm{RNNT}}(T, U) = \binom{T + U - 1}{U}
\tag{S6-4}
$$

式中：$T$ 为编码器声学帧数，$U$ 为目标文本 token 数。

<details><summary>展开参考解答与数值验算</summary>

1. **RNN-T 单调路径组合计数**：每次发射非空白标签仅令纵坐标 $u \to u + 1$（不消耗时间帧），发射空白仅令横坐标 $t \to t + 1$，终点须以第 $T$ 帧空白结束，共需做 $U$ 次向上步与 $T - 1$ 次向右步的任意排列，因此合法路径数如式 `(S6-4)` 所示。
2. **数值核验**：
    - `T = 3, U = 2`：路径数 $\binom{4}{2} = 6$ 条，前向 DP 总概率 `0.01083917`，与暴力枚举绝对差达到机器精度级（$< 10^{-12}$）；
    - `T = 2, U = 3`（$U > T$）：CTC 要求至少 `3` 帧故边缘概率恒零，而 RNN-T 允许单帧连续发射多词，合法路径数为 $\binom{4}{3} = 4$ 条，DP 与暴力枚举误差严格为 `0.0`。

</details>

> **易错提示**：正是因为 RNN-T 允许在单个低帧率声学帧上连续发射多个非空白子词，高倍率下采样编码器（如 `12.5 Hz` 或 `6.25 Hz`）配换能器依然能流畅转写极快语速，而纯 CTC 会撞上帧数下限墙。

---

<a id="e06-04"></a>

### E06-04：TDT 跳帧加速比与 RNN-T 精确退化极限

- **题型 / 难度**：解码加速推导（`T2` 推导）
- **复现命令**：`python3 scripts/omni_lab.py run E04-04 --trace`

**题干**：（1）验证 TDT 在 $D_{\max} = 1$ 且强制非空白步长 $d = 0$、空白步长 $d = 1$ 时相对标准 RNN-T 的误差；（2）对 `100` 帧（`12.5 Hz`）、`16` 词（每词跨 `4` 帧、词间 `2` 帧静音、前导 `2` 帧、末尾 `4` 帧静音）的典型语音，对比标准 RNN-T、TDT $D_{\max} = 1$ 与 TDT $D_{\max} = 4$ 的 Joiner 求值步数与加速比。

<details><summary>展开参考解答与数值验算</summary>

1. **精确退化极限**：当 TDT 令非空白恒定 $d = 0$、空白恒定 $d = 1$ 时，转移方程与标准 RNN-T 逐项一致，数值偏差精确为 `0.0`。
2. **Joiner 求值次数逐段点算（`100` 帧、`16` 词工作例）**：
    - **标准 RNN-T**：必须逐帧消费 `100` 次空白 + `16` 次非空白 = `116` 次 Joiner 求值；
    - **TDT 档**（$D_{\max} = 1$）：非空白允许自带 `1` 帧前进，省去 `16` 次额外空白步，降至 `100` 次；
    - **TDT 档**（$D_{\max} = 4$）：`16` 个 `4` 帧词各仅需 `1` 次 $d=4$ 斜跳；静音段含前导 `2` 帧（`1` 次）+ `15` 段词间 `2` 帧（`15` 次）+ 末尾 `4` 帧（`1` 次）= `17` 次空白跳，总计仅 `33` 次求值，步数削减 `71.55%`，提速 $116 / 33 = 3.515\times$（脚本中 `150` 帧扩展例下 $D_{\max} = 3$ 亦将步数从 `170` 压至 `64`，提速 `2.656×`）。

</details>

> **易错提示**：TDT 之所以能在几乎不损 WER 的前提下大幅提速，是因为联合预测了当前 token 的持续帧数并直接跳过冗余中间声学帧，将解码复杂度从 $O(T + U)$ 压向 $O(U + N_{\mathrm{sil}})$。

---

<a id="e06-05"></a>

### E06-05：Encoder–Projector–LLM 速率账本与 Open ASR 帕累托前沿

- **题型 / 难度**：吞吐与精度权衡算账（`T1` 热身）
- **复现命令**：`python3 scripts/omni_lab.py run E04-05 --trace`

**题干**：（1）追踪 `100.0 Hz` 梅尔谱经 `2×` 卷积与 `4×` / `8×` 投影适配器后的速率及 `30 s` 音频 token 数；（2）在 Legacy 8-Set 六款同硬件（A100）候选 `(WER%, RTFx)`——`Canary-Qwen-2.5B (5.63, 418.28)`、`Granite-Speech-3.3-8B (5.74, 145.42)`、`Phi-4-Multimodal-Instruct (6.02, 151.1)`、`Parakeet-TDT-0.6B-v2 (6.05, 3386.02)`、`Parakeet-TDT-0.6B-v3 (6.32, 3332.74)`、`Whisper-large-v3 (7.44, 145.51)`——中提取帕累托前沿并计算 Parakeet v2 相对 Whisper-v3 的速度倍率。

<details><summary>展开参考解答与数值验算</summary>

1. **速率账本**：`100.0 Hz -> 50.0 Hz -> 12.5 Hz`（`30 s` 产生 `375` 个音频 token）或经 `8×` 适配器降至 `6.25 Hz`（`30 s` 产生 `188` 个音频 token）。
2. **帕累托前沿筛选**：
    - `Canary-Qwen-2.5B (5.63%, 418.28x)` 在精度与吞吐两维度上同时支配 `Granite-Speech-3.3-8B`、`Phi-4-Multimodal-Instruct` 与 `Whisper-large-v3`；
    - `Parakeet-TDT-0.6B-v2 (6.05%, 3386.02x)` 同时支配 `v3`，且在吞吐维度大幅领先 `Canary-Qwen-2.5B`；
    - 因此 Legacy 8-Set 帕累托前沿仅含 **`Canary-Qwen-2.5B`** 与 **`Parakeet-TDT-0.6B-v2`** 两款模型；Parakeet v2 吞吐是 Whisper-large-v3 的 $3{,}386.02 / 145.51 = 23.27\times$。

</details>

> **易错提示**：比较公开榜单模型须锁定评测集版本、硬件 SKU 与 `batch size` 口径；缺子集或跨硬件分数应单列标注，不与 8-Set A100 基线混排。

---

<a id="e06-06"></a>

### E06-06：流式三规则端点检测与 X-ASR 多块延迟–精度权衡

- **题型 / 难度**：端点规则判定（`T1` 热身）
- **复现命令**：`python3 scripts/omni_lab.py run E04-06 --trace`

**题干**：流式三规则端点参数设为：规则一（尚未出字最大尾静音）$D_{\mathrm{ep},1} = 1.8\ \mathrm{s}$、规则二（已出字尾静音）$D_{\mathrm{ep},2} = 0.45\ \mathrm{s}$、规则三（最长单句上限）$D_{\mathrm{ep},3} = 12.0\ \mathrm{s}$。判定 A（未出字静音 `1.85 s`）、B（已出字停顿 `0.30 s`）、C（已出字静音 `0.50 s`）、D（已出字总长 `12.10 s`）四态是否断句，并求 X-ASR 在 LibriSpeech-other 上块宽从 `160 ms`（`8.75%`）放宽到 `960 ms`（`6.77%`）的绝对 WER 降幅。

<details><summary>展开参考解答与数值验算</summary>

1. **四态端点判定**：
    - **状态 A**（无语音、`1.85 s > 1.8 s`）：触发规则一断句（防空麦无限挂起）；
    - **状态 B**（已出字、`0.30 s < 0.45 s`）：不断句（容忍句中正常呼吸停顿）；
    - **状态 C**（已出字、`0.50 s > 0.45 s`）：触发规则二断句（快速收尾上屏）；
    - **状态 D**（已出字、总长 `12.10 s > 12.0 s`）：触发规则三强制切句（防止流式状态与内存无限增长）。
2. **延迟–精度权衡**：将流式分块从 `160 ms` 放宽至 `960 ms`（增加 `800 ms` 算法窗口），LibriSpeech-other 词错率由 `8.75%` 降至 `6.77%`，绝对降幅为 `1.98` 个百分点。

</details>

> **易错提示**：规则一（未开口前的宽容等待）与规则二（说完后的果断截断）必须分离设参——若把未开口等待缩得过短，用户刚点开麦还没说话就被提前断句。

---

<a id="e06-07"></a>

### E06-07：静音幻觉注意力探针与幻觉空间正交投影

- **题型 / 难度**：幻觉机理与线性代数抑制（`T3` 实验）
- **复现命令**：`python3 scripts/omni_lab.py run E04-08 --trace`

**题干**：（1）给定 `5` 个音频键的交叉注意力权重：正常语音帧 `[0.04, 0.10, 0.52, 0.14, 0.04]`，静音帧均匀散落 `0.024`。求两者的音频注意力占比 `AUDIORATIO` 与归一化音频熵；（2）种子 `508` 下 `8` 维解码隐状态前 `2` 维为非语音幻觉漂移、后 `6` 维为真实语音子空间，求秩 `2` 正交投影前后幻觉能量与语音保留率。

<details><summary>展开参考解答与数值验算</summary>

1. **注意力探针数值核验**：
    - **正常语音帧**：`AUDIORATIO` 为 $0.04 + 0.10 + 0.52 + 0.14 + 0.04 = 0.84$，权重集中在第 3 帧，归一化音频熵较低（`0.7076`）；
    - **静音幻觉帧**：`AUDIORATIO` 跌至 $5 \times 0.024 = 0.12$（注意力逃往文本自身先验），条件音频权重完全均匀分布，归一化熵触顶 `1.0000`。
2. **正交补空间投影核验**：构造正交投影算子 $\mathbf{P}_\perp = \mathbf{I} - \mathbf{U}_h \mathbf{U}_h^\top$（$\mathbf{U}_h$ 为秩 `2` 幻觉子空间标准正交基）。投影前幻觉漂移能量为 `2.4620`，投影后精确清零至 `0.0`；因语音子空间与幻觉漂移正交，真实语音能量保留率高达 `100.0%`。

</details>

> **易错提示**：当解码器交叉注意力在音频轴上既总重偏低又呈高熵均匀漫散时，说明它已经“失聪”并仅凭语言模型惯性自说自话，可作为实时幻觉熔断信号。

---

<a id="e06-08"></a>

### E06-08：流式 LCP 部分假设稳定器与字幕闪回消除

- **题型 / 难度**：流式后处理实验（`T3` 实验）
- **复现命令**：`python3 scripts/omni_lab.py run E04-09 --trace`

**题干**：对 `11` 步流式轨迹（`["今天", "今天天", "今天甜气", "今天天气", "今天天气不", "今天天气不错", "今天天气布错", "今天天气不错，我", "今天天气不错，我们", "今天天气不错，我们出发", "今天天气不错，我们出发吧"]`）运行 $W = 4, m_{\mathrm{vote}} = 2$ 的 LCP 稳定器，对比原始流与稳定器的回退数与擦除字数。

<details><summary>展开参考解答与数值验算</summary>

1. **原始直出轨迹诊断**：第 2 步 `"今天天"` 在第 3 步改写为 `"今天甜气"`（回退擦字），第 4 步再改回 `"今天天气"`，第 7 步又闪回错字 `"布错"` 并于第 8 步修正，全程发生 `4` 次回退，累计擦除 `7` 字，前端字幕剧烈抖动。
2. **LCP 稳定器核验**：仅当某段前缀在最近窗口内满足连续一致提交门槛后才锁定为已提交不可变文本。实测稳定器单调提交至 `"今天天气不错，我"`，已提交区回退次数严格为 `0`，擦除字数严格为 `0`（末尾未稳态短尾留在灰色临时区等待确认）。

</details>

> **易错提示**：字幕界面应区分“黑色已锁定区（经 LCP 确认、永不回退）”与“灰色暂定尾区（低延迟展示、允许局部修正）”，兼顾极速首字感与零闪回阅读体验。

---

<a id="e06-09"></a>

### E06-09：CTC 对数域前后向解析梯度与前缀束搜索反例验证

- **题型 / 难度**：算法内核解析核验（`T2` 推导）
- **复现命令**：`python3 scripts/omni_lab.py run V3-E06-09 --trace`

**题干**：（1）在 `codes/kernels/g09_ctc_forward_backward.py` 的工作例（$T = 3$ 帧、每帧对 `{"<blank>", "a"}` 等概率 `[0.5, 0.5]`、目标 `"a"`）上，手工列出全部 `6` 条合法路径计算总概率 $Z$、中间帧后验 $\gamma_1(\mathrm{a})$ 及式 `(S6-1)` 的解析梯度 $\partial \mathcal{L}_{\mathrm{CTC}} / \partial z_{1,\mathrm{a}}$；（2）复核 `g10_ctc_prefix_beam.py` 2 帧 `[0.50, 0.40, 0.10]` 矩阵上贪心空串与双轨前缀束 `0.56` 的反例。

$$
\frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{1,\mathrm{a}}} = p_{1,\mathrm{a}} - \gamma_1(\mathrm{a}) = \frac{1}{2} - \frac{2}{3} = -\frac{1}{6} \approx -0.166667
\tag{S6-5}
$$

式中：$p_{1,\mathrm{a}} = 1/2$ 为中间帧发射 `"a"` 的概率，$\gamma_1(\mathrm{a}) = 2/3$ 为后验占用概率，负梯度推动神经网络增大中间帧发射 `"a"` 的 logit。

<details><summary>展开参考解答与数值验算</summary>

1. **3 帧等概率 CTC 解析梯度手算**：总计 $2^3 = 8$ 条等概率路径（每条 $1/8$），排除全空 $(\varnothing,\varnothing,\varnothing)$ 与双字 $(\mathrm{a},\varnothing,\mathrm{a})$ 后剩 `6` 条合法路径：
    - 合法路径总概率 $Z = 6 / 8 = 0.75$；
    - 其中 $t = 1$ 时刻发射 `"a"` 的合法路径有 `4` 条：$(\varnothing,\mathrm{a},\varnothing), (\varnothing,\mathrm{a},\mathrm{a}), (\mathrm{a},\mathrm{a},\varnothing), (\mathrm{a},\mathrm{a},\mathrm{a})$，故后验占用概率 $\gamma_1(\mathrm{a}) = 4 / 6 = 2/3 \approx 0.666667$；
    - 代入式 `(S6-1)` 得到式 `(S6-5)` 的解析梯度 `-1/6 ≈ -0.166667`，内核交叉检验绝对误差达到机器精度级（$< 10^{-12}$）。
2. **双轨前缀束反例核验**：在 2 帧概率 `[0.50, 0.40, 0.10]` 上，贪心解码输出空串（`beam_greedy_prefix = []`，路径概率 `0.25`），而双轨前缀束合并 $(\varnothing,\mathrm{a}), (\mathrm{a},\varnothing), (\mathrm{a},\mathrm{a})$ 得到 `"a"`（索引 `[1]`），总概率 $0.20 + 0.20 + 0.16 = 0.56$ 胜出。

</details>

> **易错提示**：实现双轨 CTC 前缀束搜索时，必须把同一前缀按“末尾为空白”与“末尾为非空白”拆成两条概率轨道分别递推，否则会把同一字符跨空白合并与重复折叠规则混算错位。

---

<a id="e06-10"></a>

### E06-10：外部 LM 浅融合与 ILME 扣除及过度扣除幻觉警报

- **题型 / 难度**：解码重打分实验（`T3` 实验）
- **复现命令**：`python3 scripts/omni_lab.py run V3-E06-10 --trace`

**题干**：在 `codes/kernels/g11_shallow_fusion_ilme.py` 的三候选重打分场景（通用高频词 `y1`、目标领域专词 `y2`、罕见幻觉串 `y3`）中，对比纯 ASR、均衡 ILME（$\lambda_{\mathrm{ilm}} = 0.4, \lambda_{\mathrm{ext}} = 0.5$）与过度扣除（$\lambda_{\mathrm{ilm}} = 0.8, \lambda_{\mathrm{ext}} = 0.2$）下的胜出候选、得分及过扣警报状态。

<details><summary>展开参考解答与数值验算</summary>

1. **三工况打分核验（按式 `S6-1`）**：
    - **纯 ASR 基线（`0, 0`）**：受训练源域内部语言先验牵引，高频词 `y1` 胜出，领域专词 `y2` 被压制；
    - **均衡 ILME（$\lambda_{\mathrm{ilm}}=0.4 \le \lambda_{\mathrm{ext}}=0.5$）**：三候选得分分别为 `y2 = -1.55`、`y1 = -4.10`、`y3 = -5.00`，目标专词 `y2` 净胜 `2.55` 分成功翻盘，同时幻觉串 `y3` 仍垫底；
    - **过度扣除（$\lambda_{\mathrm{ilm}}=0.8 > \lambda_{\mathrm{ext}}=0.2$）**：因给极低源域先验的乱码幻觉串 `y3` 施加了过大的负负得正奖励，`y3` 得分暴涨至 `+1.40` 反超登顶，系统立即触发 `over_sub_alarm = True` 过扣警报。

</details>

> **易错提示**：ILME 权重若超过外部语言模型权重（$\lambda_{\mathrm{ilm}} > \lambda_{\mathrm{ext}}$），相当于反向奖励语言模型认为最荒谬的词串，上线前应在配置层硬锁 $\lambda_{\mathrm{ilm}} \le \lambda_{\mathrm{ext}}$。

---

<a id="e06-11"></a>

### E06-11：Pruned RNN-T 剪枝与 TDT `<blank>` 禁 `d=0` 重归一

- **题型 / 难度**：换能器显存与跳步核验（`T3` 实验）
- **复现命令**：`python3 scripts/omni_lab.py run V3-E06-11 --trace`

**题干**：（1）给定 TDT 原始时长头未归一权重 `[4, 3, 1]`（对应跳步集合 $d \in \{0, 1, 2\}$），分别手算非空白 token 与 `<blank>` 下的合法时长概率分布；（2）在 `codes/kernels/g12_pruned_rnnt_tdt.py` 上核验 Pruned RNN-T（窗口宽 $S = 5$）的计算节点占比、概率质量留存率及 TDT 跳步解码节省步数。

$$
P(d \mid y \ne \varnothing) = \frac{w_d}{\sum_{j=0}^{D_{\max}} w_j}, \qquad
P(d \mid y = \varnothing) = \begin{cases} 0, & d = 0 \\ \dfrac{w_d}{\sum_{j=1}^{D_{\max}} w_j}, & d \ge 1 \end{cases}
\tag{S6-6}
$$

式中：$w_d$ 为时长头对应步长 $d$ 的正指数权重。

<details><summary>展开参考解答与数值验算</summary>

1. **TDT 条件重归一推导**：若发射 `<blank>` 时允许 $d = 0$，则 $(t, u)$ 坐标保持原地不动陷入死循环，因此对空白符号必须按式 `(S6-6)` 屏蔽 $d = 0$ 后重归一。代入 `[4, 3, 1]`：
    - **非空白分布**：总和 `8`，概率为 `[4/8, 3/8, 1/8] = [0.5, 0.375, 0.125]`；
    - **`<blank>` 重归一**：屏蔽 $w_0 = 4$ 后余项和 `3 + 1 = 4`，概率精确为 `[0.0, 0.75, 0.25]`（`tdt_blank_forbids_d0 = True`）。
2. **Pruned RNN-T 与跳步核验**：窄带剪枝（$S = 5$）仅需评估 `50` 个核心 Joiner 节点，计算占比压缩至全量的 `0.625`（大词表训练时显存缩减超 `10×`），仍保留 `72.97%` 核心路径概率质量；TDT 跳步演示较逐帧方案再省 `4` 步 Joiner 计算。

</details>

> **易错提示**：实现 TDT 解码器或计算 TDT 前向损失时，只要在 `<blank>` 分支漏掉屏蔽 $d = 0$ 并重新归一，推理阶段一旦抽中 `(blank, 0)` 便会当场死循环卡死服务线程。

---

<a id="e06-12"></a>

### E06-12：Whisper 30 s Seek 推进状态机与三阀防幻觉回退

- **题型 / 难度**：长音频状态机压测（`T4` 系统）
- **复现命令**：`python3 scripts/omni_lab.py run V3-E06-12 --trace`

**题干**：运行 `codes/kernels/g13_whisper_seek_window.py` 的三大长音频经典现场：（1）`42 s` 音频在第 1 窗（`0～30 s`）于 `<|26.50|>` 处截断半句，核验下一窗 `seek` 起点与总窗口数；（2）`12` 遍复读文本触发压缩比阈值 `CR > 2.4` 后的温度回退次数与断前文开关状态；（3）无闭合时间戳窗口的零位移防死循环推进帧数。

<details><summary>展开参考解答与数值验算</summary>

1. **三大现场精确状态机核验**：
    - **截断半句回退对齐（`42 s`）**：第 1 窗识别到最后一个已闭合词尾时间戳 `<|26.50|>`，按 `100 Hz` 梅尔帧换算将 `seek` 精准推进至 `2,650` 帧（回退 `3.5 s` 完整重听被截断半句），全片共经 `2` 个窗口无缝拼完；
    - **复读压缩比三阀回退**：`12` 遍复读文本的 zlib 压缩比高达 `CR = 7.7838 > 2.4`，触发升温回退状态机，累计尝试 `4` 轮温度阶梯；升温后立即触发 `condition_cutoff_triggered = True`，切断 `condition_on_previous_text` 防止复读幻觉向下一窗连环投毒；
    - **零位移死循环守卫**：当整窗全是噪声而未产生任何闭合段时，若盲目按 `last_timestamp = 0` 推进会造成 $\Delta\mathrm{seek} = 0$ 死锁；守卫逻辑强制将指针步进满窗 `3,000` 帧（`30 s`），保证长音频调度严格有界终止。

</details>

> **易错提示**：长音频推理遇到高压缩比或低对数概率触发升温回退后，必须同步切断上文条件化提示，否则上一窗残留的复读文本会作为 prompt 持续污染后续数十分钟的转写。

---

## 正文章尾思考题补充点拨

本节面向 [第 6 章 §6.6.2](../chapters/10_streaming-asr-core-algorithms.md#sec-10-6-2) 中参数不同或独立设立的 6 道思考题，补齐精确数值验算与双模架构设计。

- **[`q-e06-01`](../chapters/10_streaming-asr-core-algorithms.md#sec-10-1)（`"letter"` 最小帧数与 `[0.6, 0.4]` 3 帧 CTC 梯度）**：
  <details><summary>展开补充点拨与数值验算</summary>

  1. **最小帧数**：`"letter"` 长 `6` 字符，含 `1` 处相邻同字 `"tt"`，必须插入至少 `1` 个 `<blank>` 隔开，故 $T_{\min} = 6 + 1 = \mathbf{7}$ 帧。
  2. **`[0.6, 0.4]` 精确梯度**：`8` 条路径排除全空 $(\varnothing,\varnothing,\varnothing)$（$0.6^3 = 0.216$）与 $(\mathrm{a},\varnothing,\mathrm{a})$（$0.4\times 0.6\times 0.4 = 0.096$），总合法概率 $Z = 1 - 0.216 - 0.096 = \mathbf{0.688}$。其中 `t = 1` 发射 `"a"` 的 `4` 条路径概率恰为 `0.4 × (0.6 + 0.4)^2 = 0.400`，故 $\gamma_1(\mathrm{a}) = 0.400 / 0.688 \approx \mathbf{0.581395}$，解析梯度 $\partial\mathcal{L}_{\mathrm{CTC}} / \partial z_{1,\mathrm{a}} = 0.4 - 0.581395 = \mathbf{-0.181395}$。

  </details>

- **[`q-e06-02`](../chapters/10_streaming-asr-core-algorithms.md#sec-10-1)（双轨前缀束错误叠加 LM 诊断）**：
  <details><summary>展开补充点拨</summary>

  双轨前缀束要求外部 LM 分数**仅在新字符真正延长前缀时计入一次**（或仅用于每步束剪枝排序）。若错误把 LM 对数概率直接乘进每帧的 `(p_blank, p_non_blank)` 声学递推态，那么同一前缀每停留一帧或走一次自环都会重复累乘负的 LM 对数概率，导致长前缀被按帧数二次惩罚，系统性偏向过短或空串输出。

  </details>

- **[`q-e06-03`](../chapters/10_streaming-asr-core-algorithms.md#sec-10-1)（ILME 临界过扣阈值解析求解）**：
  <details><summary>展开补充点拨与数值验算</summary>

  沿用 §6.3.2 表格并固定 $\lambda_{\mathrm{ext}} = 0.5$，三候选得分关于 $\lambda_{\mathrm{ilm}}$ 分别为：$S(y_1) = -4.0 + 1.0\,\lambda_{\mathrm{ilm}}$、$S(y_2) = -4.0 + 5.0\,\lambda_{\mathrm{ilm}}$、$S(y_3) = -7.0 + 10.0\,\lambda_{\mathrm{ilm}}$。

  - 令 $S(y_2) > S(y_1) \Rightarrow 4\,\lambda_{\mathrm{ilm}} > 0 \Rightarrow \lambda_{\mathrm{ilm}} > 0$（任意正扣除即打破平局）；
  - 令 $S(y_3) = S(y_2) \Rightarrow -7.0 + 10\,\lambda_{\mathrm{ilm}} = -4.0 + 5\,\lambda_{\mathrm{ilm}} \Rightarrow \lambda_{\mathrm{ilm}}^* = \mathbf{0.60}$。

  结合硬红线 $\lambda_{\mathrm{ilm}} \le \lambda_{\mathrm{ext}} = 0.50$，安全窗口严格落在 $(0,\; 0.50]$，远在临界灾难点 `0.60` 之下。

  </details>

- **[`q-e06-04`](../chapters/10_streaming-asr-core-algorithms.md#sec-10-1)（4D Joiner 显存与 TDT `[5, 2, 2, 1]` 跳步重归一）**：
  <details><summary>展开补充点拨与数值验算</summary>

  1. **BF16 显存与窄带压缩**：全量 4D Joiner 含 $64 \times 400 \times 80 \times 4{,}096 \times 2\ \mathrm{B} = 16{,}777{,}216{,}000\ \mathrm{B} = \mathbf{15.625\ \mathrm{GiB}}$。采用 Pruned RNN-T（窗口宽 $S = 5$）将标签轴由 `80` 压至 `5`，精确压缩 **`16.0×`**，前向显存降至 **`0.9766 GiB`**。
  2. **TDT `[5, 2, 2, 1]` 分布**：非空白总和 `10`，分布为 **`[0.50, 0.20, 0.20, 0.10]`**；`<blank>` 屏蔽 $d = 0$ 后余项和 `5`，重归一分布为 **`[0.00, 0.40, 0.40, 0.20]`**。

  </details>

- **[`q-e06-05`](../chapters/10_streaming-asr-core-algorithms.md#sec-10-1)（Whisper `75 s` 三现场滑窗状态机）**：
  <details><summary>展开补充点拨与数值验算</summary>

  - **窗 1（`seek = 0`）**：末个闭合时间戳 `<|24.80|>`，状态机令 `seek_after = 2,480`（回退 `5.2 s` 避免半句截断），`selected_temperature = 0.0`，`condition_after = True`；
  - **窗 2（`seek = 2,480`）**：10 遍复读触发 `CR > 2.4`，升温回退（`selected_temperature >= 0.4`），同时切断 `condition_after = False` 阻断复读向下一窗投毒；
  - **窗 3（全噪无闭合段）**：触发零位移防死循环守卫，强制推进整窗 `3,000` 帧至 `seek_after = 7,500` 结束调度，全程严格满足 $\Delta\mathrm{seek} > 0$。

  </details>

- **[`q-e06-06`](../chapters/10_streaming-asr-core-algorithms.md#sec-10-1)（实时字幕与离线高精双模 ASR 引擎选型）**：
  <details><summary>展开补充点拨</summary>

  - **实时字幕路（`< 300 ms`、长静音零幻觉）**：采用严格因果 `Cache-Aware FastConformer` 或流式 `Zipformer` + **TDT / Pruned RNN-T**（$C_{\mathrm{right}} = 0$，块宽 `160～240 ms`），入口串接 `FireRedVAD` / `Silero-VAD` 四态滞回门控，出口配 LCP 部分假设稳定器消除闪回，验收锁定 `P95 首字延迟 < 300 ms` 与静音幻觉率 `< 1%`。
  - **课后 1 h 中英混讲离线路**：先由 VAD 按自然停顿切分为 `15～25 s` 逻辑段，主模型选用 **`Qwen3-ASR-1.7B`** 或 **`Cohere Transcribe 2`**（配中文/中英上下文纠错），后接 **`G15` CTC-Viterbi ForcedAligner** 产出毫秒级词时间戳，并采用中字英词统一计错的 **`MER`** + 词边界偏移误差作为联合验收口径。

  </details>
