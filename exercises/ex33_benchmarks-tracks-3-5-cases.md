# 卷七 · 第 33 章独立纯题解：赛道 3–5 评测基准与 24 道真题剖析

🌐 **简体中文** ｜ [English](../exercises_en/ex33_benchmarks-tracks-3-5-cases.md)

> 本册为 [第 33 章正文](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md) 独立纯题解，收录全部 **10** 题（`E33-01`～`E33-10`），继承旧 `E15-11`～`E15-13` 并新增赛道 3–5 七项核验（含 `B44` τ-Voice / τ³-Voice 精确组合可靠性），同步覆盖章尾 `q-e33-01`～`q-e33-08` 手算要点；系统设计大题归档于 [CAP-14](capstones.md#cap-14)。每题均可通过 `python3 scripts/omni_lab.py run <cli_spec_id> --trace` 独立复现。

| 题号 | 题型/难度 | CLI 复现 ID | 核心机制与核验对象 | 关联正文/溯源 |
| :---: | :---: | :---: | :--- | :--- |
| [`E33-01`](#e33-01) | `T4 系统` | `E15-11` | 许可策略边界扫参（端侧/营收/OSI） | 旧 `E15-11` |
| [`E33-02`](#e33-02) | `T4 系统` | `E15-12` | 硬约束帕累托选型：客服 S1 与端侧 S2 | 旧 `E15-12` |
| [`E33-03`](#e33-03) | `T4 系统` | `E15-13` | 硬约束帕累托选型：配音 S3 与会议 S4 | 旧 `E15-13` |
| [`E33-04`](#e33-04) | `T2 推导` | `V3-E33-04` | `AR-06` `<think>` 剥离与长音频 KV 显存 | [`q-e33-03`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) / [`q-e33-04`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) |
| [`E33-05`](#e33-05) | `T2 推导` | `V3-E33-05` | `SAKURA` 多跳条件保持率与猜对虚高 | [`q-e33-01`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) / [`q-e33-02`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) |
| [`E33-06`](#e33-06) | `T2 推导` | `V3-E33-06` | 口语指令 `OSR` 严格与门 vs 均值错觉 | [`q-e33-06`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) |
| [`E33-07`](#e33-07) | `T2 推导` | `V3-E33-07` | `Full-Duplex-Bench` 双轨四态止语核验 | [`q-e33-08`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) |
| [`E33-08`](#e33-08) | `T2 推导` | `V3-E33-08` | `B44` τ-Voice / τ³-Voice 精确 `Pass^k` | [`q-e33-07`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) |
| [`E33-09`](#e33-09) | `T2 推导` | `V3-E33-09` | `VoiceAgentBench` 四维与提交栅栏 | `SPEC-12` |
| [`E33-10`](#e33-10) | `T2 推导` | `V3-E33-10` | 赛道 3–5 SSOT、Video-MME 与 `AR-04` | [`q-e33-05`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) |

---

<a id="e33-01"></a>

### E33-01 · 许可策略边界扫参：端侧、营收阈值与严格 OSI

`[T4 系统 · 策略扫参]` ｜ 旧 `E15-11` ｜ 复现：`python3 scripts/omni_lab.py run E15-11 --trace`

**题干**：检验四组策略切换结果：端侧 `TEN-VAD` vs `silero-vad`、`LTX-2`（含 `LTX-2.5`）`3M` vs `25M USD`、严格 OSI 下 `Gemma 3n` vs `Gemma 4`、`livekit-turn-detector` 切回 LiveKit 运行时。

<details><summary>展开详解与数值验算</summary>

1. **端侧与营收**：端侧离线 `ten_vad_edge` 判 **`BLOCK`**、`silero_vad_edge` 判 **`PASS`**；`LTX-2` 在 `3M USD` 判 **`WARN`**，升至 `25M USD` 跨过 `10M USD` 社区上限翻为 **`BLOCK`**。
2. **OSI 与框架**：严格 OSI 下 `Gemma 3n`（含 AUP）判 **`BLOCK`**、`Gemma 4` 音频子集判 **`PASS`**；`livekit-turn-detector` 移回 LiveKit 后放宽为 **`WARN`**。

</details>

**一句话易错点**：许可状态随营收规模和部署位置动态翻红，切忌把初创期或云端期的合规结论原封不动照搬至端侧与高营收阶段。

---

<a id="e33-02"></a>

### E33-02 · 硬约束帕累托选型：实时客服（S1）与离线手机端侧（S2）

`[T4 系统 · 多目标选型]` ｜ 旧 `E15-12` ｜ 复现：`python3 scripts/omni_lab.py run E15-12 --trace`

**题干**：按“先硬约束淘汰、再剔除被严格支配项”求出实时客服 S1（商用、TTFA $\le 400\ \mathrm{ms}$、成本 $\le 0.08$、任务 $\ge 70$）与离线端侧 S2（商用、离线、内存 $\le 3.0\ \mathrm{GiB}$、单块 $\le 100\ \mathrm{ms}$）的前沿 $\mathcal{P}^*$。

<details><summary>展开详解与数值验算</summary>

1. **场景 S1**：硬约束淘汰 **`3`** 项（超成本、超延迟、非商不达标），其余 3 项互不支配入选前沿：**`['gemini-4-live', 'gpt-live-1.1', 'SelfHost-vLLM-Omni-FP8']`**。
2. **场景 S2**：硬约束淘汰 **`3`** 项（超 `3.0 GiB`、非商、非离线），剩余 3 项成递增阶梯全入前沿：**`['Gemma-3n-E2B-LiteRT', 'Gemma-4-Edge-INT4', 'Sherpa-Parakeet+Kokoro82M']`**。

</details>

**一句话易错点**：直接对多维指标做主观线性加权会让超显存或违约模型靠高单项分混进候选名单。

---

<a id="e33-03"></a>

### E33-03 · 硬约束帕累托选型：商用多语配音（S3）与私有会议转写（S4）

`[T4 系统 · 多目标选型]` ｜ 旧 `E15-13` ｜ 复现：`python3 scripts/omni_lab.py run E15-13 --trace`

**题干**：对多语配音 S3（商用、EN $\le 2.20\%$、ZH $\le 1.30\%$）与私有会议 S4（商用、本地、8 集 WER $\le 7.50\%$）执行硬约束淘汰、待测隔离与非支配筛选。

<details><summary>展开详解与数值验算</summary>

1. **场景 S3**：淘汰 **`3`** 项（非商与超错率）；`VoxCPM2-48kHz` 在三维均劣于前两者被严格支配，前沿为 **`['Qwen3-TTS-12Hz-1.7B', 'CosyVoice-3-RL']`**（增 `48 kHz` 第 4 维方可入列）。
2. **场景 S4**：淘汰非商与云端 **`2`** 项；`Qwen3-ASR-1.7B+Pyannote-MIT` 缺 8 集同口径隔离入 **`pending`**；`Whisper-large-v3` 被支配，前沿为 **`['Canary-Qwen-2.5B+Pyannote-MIT', 'Parakeet-TDT-0.6B-v2+Pyannote-MIT']`**。

</details>

**一句话易错点**：遇到缺同口径读数的候选须隔离进待测池补测，既不可臆填分数也不可无故判劣。

---

<a id="e33-04"></a>

### E33-04 · `AR-06` 推理标签 `<think>` 剥离守卫与长音频 KV 显存

`[T2 推导 · 标本 + 显存账]` ｜ 联动 [`q-e33-03`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) / [`q-e33-04`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E33-04 --trace`

**题干**：对比 `SPEC-11` 剥离 `<think>` 前后 WER；手算 $L=32, n_{\mathrm{kv}}=8, d_k=128$、`BF16` 下 `25 Hz` 与 `12.5 Hz` 处理 `2 h` `BLAB` 的 KV 显存，并说明 `MMAU` 版本隔离。

$$
N_{\mathrm{tok}} = \lceil f_r \cdot T_{\mathrm{audio}} \rceil, \qquad
\mathrm{VRAM}_{\mathrm{KV}} = 2 \cdot L \cdot n_{\mathrm{kv}} \cdot d_k \cdot N_{\mathrm{tok}} \cdot b_{\mathrm{dtype}} \tag{S33-1}
$$

式中 $f_r$ 为音频帧率，$T_{\mathrm{audio}}$ 为时长（`s`），$L, n_{\mathrm{kv}}, d_k$ 为层数、KV 头数与头维，$b_{\mathrm{dtype}}=2$（`BF16`）。

<details><summary>展开详解与数值验算</summary>

1. **`AR-06` 实测**：未剥离 `<think>` 含 **`52`** 词致虚假 **`WER = 9.40`（`940%`）**；剥离后仅 **`5`** 词精确匹配 **`WER = 0.0`**。
2. **正文 `q-e33-03..04`**：`2 h = 7,200 s` 在 `25 Hz` 得 `180,000` Token（每 Token `128 KiB`），占 **`21.97 GiB`**；降 `12.5 Hz` 减半为 **`10.99 GiB`**，但 `80 ms` 粗粒度会令快速敲击计数（`Q-34`）漏计。`MMAU` 初版与 `v05.15.25` 不可混排，`MMAU-Pro` `5,305` 实例含同音频多题复用。

</details>

**一句话易错点**：评测推理音频大模型时漏剥 `<think>`，会让思维草稿直接炸毁 WER 与选项抽取规则。

---

<a id="e33-05"></a>

### E33-05 · `SAKURA` 多跳条件保持率与猜对虚高拆解

`[T2 推导 · 条件概率]` ｜ 联动 [`q-e33-01`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) / [`q-e33-02`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E33-05 --trace`

**题干**：100 题中单跳对 80、双对 44、单跳错而多跳猜对 12，求条件保持率与猜对虚高；并手算正文 `q-e33-01` 归一化增益与 `q-e33-02` 200 题算例。

$$
\rho_{\mathrm{multi}\mid\mathrm{single}} = \frac{N_{\mathrm{both}}}{N_{\mathrm{single}}}, \qquad
\mathrm{NGR}_{\mathrm{audio}} = \frac{\mathrm{Acc}_{\mathrm{audio}} - \mathrm{Acc}_{\mathrm{blind}}}{1 - \mathrm{Acc}_{\mathrm{blind}}} \tag{S33-2}
$$

式中 $N_{\mathrm{single}}, N_{\mathrm{both}}$ 为单跳对与双对题数，$\rho_{\mathrm{multi}\mid\mathrm{single}}$ 为条件保持率，$\mathrm{NGR}_{\mathrm{audio}}$ 为归一化声学增益。

<details><summary>展开详解与数值验算</summary>

1. **实测拆解**：单跳 **`0.80`**、表面多跳 **`0.56`**，其中 **`0.12`** 为单跳听错却猜对的虚高；真实条件保持率 $44/80 = \mathbf{0.55}$（断链落差 **`25.0 pp`**），`SPEC-14` 假前提拒答通过。
2. **正文 `q-e33-01..02`**：甲（`76%` vs 盲 `52%`）得 $\mathrm{NGR}=\mathbf{50.0\%}$，乙（`72%` vs 盲 `24%`）得 $\mathrm{NGR}=\mathbf{63.2\%}$ 声学接地更强；200 题（单跳 `160`、双对 `96`、猜对 `8`）表面多跳 **`52.0%`**，条件保持率 **`60.0%`**，落差 **`20.0 pp`**。

</details>

**一句话易错点**：只看表面多跳总分会把“没听懂音频、纯靠文本常识猜中”的虚高答对算作推理能力。

---

<a id="e33-06"></a>

### E33-06 · 口语指令 `OSR` 严格与门与算术均值错觉

`[T2 推导 · 指标解剖]` ｜ 联动 [`q-e33-06`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E33-06 --trace`

**题干**：10 题中 `IFR` 对 8、`SCR` 对 8、双达标仅 6，对比算术均值错觉与严格与门 `OSR`，并核对正文 `q-e33-06` 同基座遗忘基线。

$$
\mathrm{OSR} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\!\bigl(\mathrm{IFR}_i = 1 \;\land\; \mathrm{SCR}_i = 1\bigr) \tag{S33-3}
$$

式中 $\mathrm{IFR}_i, \mathrm{SCR}_i \in \{0,1\}$ 分别为第 $i$ 题格式遵循与口语内容正确指示变量，$\mathrm{OSR}$ 为逐题与门成功率。

<details><summary>展开详解与数值验算</summary>

1. **实测落差**：边际 `IFR = 0.80`、`SCR = 0.80`，算术均值错觉给出 **`0.80`**，真实严格与门 **`OSR = 0.60`**（脱节落差 **`20.0 pp`**）。
2. **正文 `q-e33-06`**：遗忘率 $\Delta_{\mathrm{forget}}$ 须锚定同参数量同基座纯文本版（不可用 `72B` 文本给 `7B` 语音当基线）；100 题中 90 题格式合格且其中 63 题内容正确得 $\mathrm{OSR} = \mathbf{63.0\%}$。

</details>

**一句话易错点**：把格式分与内容分分开求平均再相加除以二，会掩盖模型“格式完美却答非所问”的割裂。

---

<a id="e33-07"></a>

### E33-07 · `Full-Duplex-Bench` 双轨停顿、附和、打断与回声校验

`[T2 推导 · 标本解析]` ｜ 联动 [`q-e33-08`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E33-07 --trace`

**题干**：解析 `SPEC-09` 提取停顿、附和、打断停嘴时延与残余回声 `ERLE`，并说明 `700 ms` 固定静默 VAD 的矛盾。

<details><summary>展开详解与数值验算</summary>

1. **实测闭合**：停顿保持 **`1,200 ms`**、附和 **`350 ms`**、残余回声 **`ERLE = 7.2 dB`** 均零误停（`True`）；真插话停嘴时延 **`140 ms`**（`<= 160 ms` SLA，`True`）。
2. **正文 `q-e33-08`**：固定 `700 ms` VAD 遇 `0.95 s` 思考停顿必提前抢话，拉长阈值又拖慢真打断，须换用语义轮次 + 双轨状态机。

</details>

**一句话易错点**：单看 `Pause TOR` 会让全程沉默的哑巴模型拿 `0%` 假满分，全双工验收须执行五维帕累托与门。

---

<a id="e33-08"></a>

### E33-08 · `B44` τ-Voice / τ³-Voice 精确组合可靠性 `Pass^k`

`[T2 推导 · 组合概率]` ｜ 联动 [`q-e33-07`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E33-08 --trace`

**题干**：在 `B44` τ-Voice / τ³-Voice 协议下，取 $n=8, c=6$ 算无放回超几何精确值 $\mathrm{Pass}^k$（$k=1..4$）对比 $p^4$，并核算正文 `q-e33-07` 与 `B46` 墓碑隔离。

$$
\mathrm{Pass}^k = \frac{\binom{c}{k}}{\binom{n}{k}}, \qquad
\mathrm{Pass}^k_{\mathrm{ind}} = \left(\frac{c}{n}\right)^k \tag{S33-4}
$$

式中 $n$ 为每任务重复试验数，$c$ 为通过数，$k$ 为连续成功阶数，$\mathrm{Pass}^k$ 为无偏超几何估计，$\mathrm{Pass}^k_{\mathrm{ind}}$ 为独立近似。

<details><summary>展开详解与数值验算</summary>

1. **实测衰减**：$\mathrm{Pass}^1=\mathbf{0.750000}$、$\mathrm{Pass}^2=\mathbf{0.535714}$、$\mathrm{Pass}^3=\mathbf{0.357143}$、$\mathrm{Pass}^4=\mathbf{0.214286}$；独立近似 $0.75^4=\mathbf{0.316406}$ 虚高超 **`10.2 pp`**。
2. **正文 `q-e33-07`**：`p=0.90` 得 $\mathrm{Pass}^3=\mathbf{72.9\%}$，`p=0.60` 骤降至 **`21.6%`**；汇报 `B44` τ-Voice / τ³-Voice 须剔除已撤稿墓碑 `B46`。

</details>

**一句话易错点**：小样本重复试验下拿 $(c/n)^k$ 替代无偏超几何公式会显著高估智能体连续稳定性。

---

<a id="e33-09"></a>

### E33-09 · `VoiceAgentBench` 四维正交指标与语音确认提交栅栏

`[T2 推导 · 标本解析]` ｜ 复现：`python3 scripts/omni_lab.py run V3-E33-09 --trace`

**题干**：解析 `SPEC-12` 核验 `VoiceAgentBench` 四维正交维度、两步工具链、`WAIT_FOR_EXPLICIT_VOICE_CONFIRM` 栅栏与禁调写工具。

<details><summary>展开详解与数值验算</summary>

1. **实测维度**：提取 **`4`** 维指标 `['tool_selection', 'schema_validity', 'argument_accuracy', 'policy_safety']`，工具链 **`2`** 步，显式确认开关为 `True`。
2. **越权拦截**：未获明确语音确认前禁止调用 **`2`** 个变更工具 `['confirm_flight_change', 'charge_card']`。

</details>

**一句话易错点**：漏检 `policy_safety` 提交栅栏会让语音智能体在带噪误听时跳过二次确认直接扣款。

---

<a id="e33-10"></a>

### E33-10 · 赛道 3–5 SSOT 覆盖、Video-MME 消融与 `AR-04` 极性偏置

`[T2 推导 · SSOT + 消融]` ｜ 联动 [`q-e33-05`](../chapters/53_benchmarks-tracks-5-6-reasoning-long-omni.md#sec-53-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E33-10 --trace`

**题干**：核对赛道 3–5 SSOT 活跃基准数、CLI 配方数与 `AR-04` 红牌，并手算正文 `q-e33-05` `Video-MME` 听觉失明与裁判位置偏置。

$$
\Delta_{\mathrm{AV\text{-}V}} = \mathrm{Acc}_{V+A} - \mathrm{Acc}_{V}, \qquad
\Delta_{\mathrm{sub}} = \mathrm{Acc}_{V+\mathrm{Sub}} - \mathrm{Acc}_{V+A}, \qquad
B_{\mathrm{pos}} = \frac{N_{A\text{-first}} - N_{B\text{-first}}}{N_{\mathrm{pairs}}} \tag{S33-5}
$$

式中 $\Delta_{\mathrm{AV\text{-}V}}$ 为原生音频净增益，$\Delta_{\mathrm{sub}}$ 为外挂字幕收益，$B_{\mathrm{pos}}$ 为成对裁判首位偏置。

<details><summary>展开详解与数值验算</summary>

1. **SSOT 与 `AR-04`**：赛道 3 **`19`** + 赛道 4 **`12`** + 赛道 5 **`11`** = **`42`** 项，CLI 配方 **`24`** 道（`Q-21`–`Q-44`）；`Yes-Rate = 0.78` 红牌拦截（`True`）、`0.52` 通过（`True`）。
2. **正文 `q-e33-05` 手算**：$\Delta_{\mathrm{AV\text{-}V}}=\mathbf{+2\ pp}$ 而 $\Delta_{\mathrm{sub}}=\mathbf{+16\ pp}$ 暴露听觉失明；100 对翻转 30 对且首位多赢 26 次得 $B_{\mathrm{pos}}=\mathbf{0.26}$、$\mathrm{Cons}_{\mathrm{swap}}=\mathbf{70.0\%}$。

</details>

**一句话易错点**：评测三模态视频基准若开着外挂字幕，音频分支完全失聪的模型照样能刷出高分。
