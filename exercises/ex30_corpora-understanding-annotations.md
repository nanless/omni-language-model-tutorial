# 卷七 · 第 30 章独立纯题解：声景、音乐、全双工与 12 类工业标注

🌐 **简体中文** ｜ [English](../exercises_en/ex30_corpora-understanding-annotations.md)

> 本册为 [第 30 章正文](../chapters/47_corpora-tts-paralinguistics-fullduplex.md) 独立纯题解，收录全部 **10** 题（`E30-01`～`E30-10`），同步覆盖章尾 `q-e30-01`～`q-e30-05` 手算要点；本卷系统设计大题归档于 [CAP-14](capstones.md#cap-14)。每题均可通过 `python3 scripts/omni_lab.py run <cli_spec_id> --trace` 独立复现。

| 题号 | 题型/难度 | CLI 复现 ID | 核心标本或契约 | 关联正文/溯源 |
| :---: | :---: | :---: | :--- | :--- |
| [`E30-01`](#e30-01) | `T1 热身` | `E21-09` | `MiB/GiB` vs `MB/GB` 与码率换算 | 旧 `E21-09` |
| [`E30-02`](#e30-02) | `T2 推导` | `V3-E30-02` | `SPEC-07` AudioSet Strong 多音轨并发 | `SPEC-07` |
| [`E30-03`](#e30-03) | `T2 推导` | `V3-E30-03` | `SPEC-10` `12.5 Hz` 占位与 Megatron 打包 | [`q-e30-01`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) |
| [`E30-04`](#e30-04) | `T2 推导` | `V3-E30-04` | `SPEC-11` Thinker `-100` 掩码与 EOS | [`q-e30-01`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) |
| [`E30-05`](#e30-05) | `T2 推导` | `V3-E30-05` | `SPEC-12` MCP 掩码、`played_ms` 与 SAGA | [`q-e30-03`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) |
| [`E30-06`](#e30-06) | `T2 推导` | `V3-E30-06` | `SPEC-13` 反事实 DPO 与 `SPEC-14` `tIoU` | [`q-e30-02`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) |
| [`E30-07`](#e30-07) | `T2 推导` | `V3-E30-07` | `SPEC-15` PartialSpoof 与 `SPEC-16` RTC | [`q-e30-03`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) |
| [`E30-08`](#e30-08) | `T2 推导` | `V3-E30-08` | `SPEC-19` JAMS 音乐与 `SPEC-20` 唇音 | `SPEC-19..20` |
| [`E30-09`](#e30-09) | `T2 推导` | `V3-E30-09` | `SPEC-21` W3C SSML 1.1 与 21 标本闭合 | [`q-e30-05`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) |
| [`E30-10`](#e30-10) | `T2 推导` | `V3-E30-10` | `144` 语料 + `125` 基准 + `B46` 闭合 | [`q-e30-04..05`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) |

---

<a id="e30-01"></a>

### E30-01 · 二进制 `MiB/GiB` 与十进制 `MB/GB` 显存及码率换算失算

`[T1 热身 · 手算 + 核验]` ｜ 旧 `E21-09` ｜ 复现：`python3 scripts/omni_lab.py run E21-09 --trace`

**题干**：核算 `GiB/GB` 与 `MiB/MB` 比例差；求 `24.5 GB` 折合 `GiB`、将 `23.0 GiB` 显存塞入十进制 `24 GB` 池的溢出赤字（`MiB`），以及 `1.1 kbps` 真实字节速率与误作 `1.1 KiB/s` 的放大倍数。

$$
1\ \mathrm{GiB} = 1024^3\ \mathrm{B}, \qquad R_{\mathrm{B/s}} = \frac{R_{\mathrm{kbps}} \times 1000}{8} \tag{S30-1}
$$

式中 $\mathrm{GiB}$ 为二进制吉字节，十进制 $1\ \mathrm{GB}=10^9\ \mathrm{B}$，$R_{\mathrm{kbps}}$ 为千比特每秒码率，$R_{\mathrm{B/s}}$ 为对应字节速率。

<details><summary>展开详解与数值验算</summary>

1. **比例差与显存溢出**：`GiB` 高出 `GB` **`7.3742%`**，`MiB` 高出 `MB` **`4.8576%`**；十进制 `24.5 GB` 等于 **`22.8174 GiB`**；分配 `23.0 GiB` 需 **`24.6961 GB`**，塞入十进制 `24 GB` 池触发赤字 **`-663.82 MiB`**。
2. **码率预算**：`1.1 kbps` 实为 $1100/8 = \mathbf{137.50\ B/s}$；若误作 `1.1 KiB/s`（`1,126.4 B/s`），预算被放大 **`8.192×`**。

</details>

**一句话易错点**：显存始终按二进制 `GiB` 分配且小写 `b` 为比特，混用 `GB` 或把 `kbps` 当 `KiB/s` 会埋下 `7.37%` 显存赤字与 `8.192×` 带宽误差。

---

<a id="e30-02"></a>

### E30-02 · `SPEC-07` AudioSet Strong 多音轨强标事件并发度校验

`[T2 推导 · 标本解析]` ｜ 复现：`python3 scripts/omni_lab.py run V3-E30-02 --trace`

**题干**：解析 `07_audioset_strong.tsv`，统计事件行数、片段数与唯一类别 MID 数，并用扫描线求最大并发多音轨数。

<details><summary>展开详解与数值验算</summary>

1. **扫描线并发算法**：将每条事件区间 $[s_i, e_i]$ 拆成起点 `+1` 与终点 `-1` 按时间排序扫描，累计活跃数峰值作为最大并发度。
2. **实测结果**：标本共 **`45`** 条事件行、**`9`** 段音频、**`29`** 个唯一类别 MID，峰值并发度 **`peak_polyphony = 4`**（`is_polyphonic = True`）。

</details>

**一句话易错点**：用单标签 `CrossEntropy` 训练多音轨强标声景会强行压制并发事件，须改用逐类 `BCEWithLogitsLoss`。

---

<a id="e30-03"></a>

### E30-03 · `SPEC-10` `12.5 Hz` 占位恒等与 Megatron 变长打包审计

`[T2 推导 · 标本 + 算力账]` ｜ 联动 [`q-e30-01`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E30-03 --trace`

**题干**：校验 `SPEC-10` 样本 0（`4.8 s, 12.5 Hz`）占位计数与 `cu_seqlens` 省填充率；并手算正文 `q-e30-01`（`6.4 s, 12.5 Hz` 与批长 `[120, 320, 160, 200]`）的占位 Token 数及 $\rho_{\mathrm{waste}}$。

$$
N_{\mathrm{aud}} = \left\lfloor d_{\mathrm{sec}} \cdot f_r \right\rfloor, \qquad
\rho_{\mathrm{waste}} = 1 - \frac{\sum_{i=1}^{M} L_i}{M \cdot \max_{1 \le i \le M} L_i} \tag{S30-2}
$$

式中 $d_{\mathrm{sec}}$ 为音频时长（`s`），$f_r$ 为编码器帧率（`Hz`），$M$ 为批样本数，$L_i$ 为样本长度，$\rho_{\mathrm{waste}}$ 为静态补零浪费率。

<details><summary>展开详解与数值验算</summary>

1. **`SPEC-10` 实测**：样本 0 占位 $\lfloor 4.8\times 12.5\rfloor = \mathbf{60}$ 精确闭合；打包 `cu_seqlens = [0, 104, 352, 544, 760]`（总 `760` tokens，`utilization_ratio = 1.0`），省静态补零 **`23.39%`**，且 `reset_attention_mask` 与 `reset_position_ids` 均开启。
2. **正文 `q-e30-01` 手算**：`6.4 s` 占 $\lfloor 6.4\times 12.5\rfloor = \mathbf{80}$ tokens；总有效长度 `800`，静态补零 `4 × 320 = 1,280`，故 $\rho_{\mathrm{waste}} = 1 - 800/1280 = \mathbf{37.50\%}$。

</details>

**一句话易错点**：变长打包若漏开 `reset_attention_mask` 或 `reset_position_ids`，后条样本会通过因果注意力与连续 RoPE 串看前条音频。

---

<a id="e30-04"></a>

### E30-04 · `SPEC-11` Thinker Audio-CoT `labels=-100` 掩码与末尾 EOS 监督

`[T2 推导 · 标本解析]` ｜ 联动 [`q-e30-01`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E30-04 --trace`

**题干**：检查 `SPEC-11` 分段连续性、监督/忽略 Token 数及音频占位与末尾 EOS 掩码，说明两类掩码错设引发的故障。

<details><summary>展开详解与数值验算</summary>

1. **实测结果**：共 **`7`** 段严丝合缝（`spans_contiguous = True`），总长 **`242`** tokens，其中监督 **`80`**、忽略 **`162`**（含 **`95`** 个 `user_audio_tokens` 全屏蔽 `audio_masked = True`，末尾 `eos_supervised = True`）。
2. **两类故障**：音频占位漏设 `-100` 会让语言头被迫预测无意义占位 ID 致梯度崩坏；末尾 `<|im_end|>` 误设 `-100` 会令模型学不到停机概率，推理时无限复读撞上 `max_new_tokens`。

</details>

**一句话易错点**：SFT 数据单测须同时断言“用户音频占位全 `-100`”与“助手末尾 EOS 保留监督”。

---

<a id="e30-05"></a>

### E30-05 · `SPEC-12` Voice MCP 工具掩码、`played_ms` 截断与 SAGA 补偿

`[T2 推导 · 标本解析]` ｜ 联动 [`q-e30-03`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E30-05 --trace`

**题干**：解析 `SPEC-12` 核验 `role=tool` 掩码、口语自纠 PNR、`played_ms` 截断占比与 SAGA 纪元推进补偿。

<details><summary>展开详解与数值验算</summary>

1. **掩码与自纠**：`tool_response` 设 `label_mask = -100` 防背诵接口返回；模型忽略口误提取最终 **`PNR = K7N42P`**（`self_correction_resolved = True`）。
2. **截断与 SAGA**：在 **`played_ms = 2840 ms`**（总 `6420 ms`，已播占比 **`0.4424`**）被打断，历史须截断至已播文本；SAGA 将 `epoch` 从 **`4`** 推至 **`5`** 并带 `idempotency_key` 撤销写操作；轨迹 4 校验 `VoiceAgentBench` **`4`** 维指标。

</details>

**一句话易错点**：打断后若把未播出的后半句写入对话历史，模型下轮会误判用户已听见该信息而引发状态错乱。

---

<a id="e30-06"></a>

### E30-06 · `SPEC-13` 反事实遮音与 `SPEC-14` RLVR `tIoU` 及 Dr.GRPO

`[T2 推导 · 标本 + 手算]` ｜ 联动 [`q-e30-02`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E30-06 --trace`

**题干**：核验 `SPEC-13` 遮音门控数、独立重算 `SPEC-14` BLAB `tIoU` 与 Dr.GRPO 优势值，并手算正文 `q-e30-02` 的 DPO 过滤、掌声 `tIoU` 与净回报 $R_{\mathrm{net}}$。

$$
\Delta \ell_{\mathrm{ac}} = \log p_\theta(y^+ \mid \mathbf{X}_{\mathrm{aud}}) - \log p_\theta(y^+ \mid \mathbf{0}) \ge \tau_{\mathrm{gate}}, \qquad
\mathrm{tIoU} = \frac{\max\!\bigl(0,\; \min(\hat{b}, b) - \max(\hat{a}, a)\bigr)}{(\hat{b} - \hat{a}) + (b - a) - I_{\mathrm{inter}}} \tag{S30-3}
$$

式中 $\Delta \ell_{\mathrm{ac}}$ 为真音频与置零音频正样本对数概率差，$\tau_{\mathrm{gate}}$ 为门限，$[a,b]$ 与 $[\hat{a},\hat{b}]$ 为真值与预测区间，$I_{\mathrm{inter}}$ 为交集时长。

<details><summary>展开详解与数值验算</summary>

1. **`SPEC-13/14` 实测**：`SPEC-13` 通过 **`2`** 条、剔除 **`1`** 条文本捷径；`SPEC-14` BLAB 独立重算得 **`tIoU = 0.8429`**（与标本 `0.8429` 精确一致，`rlvr_blab_tiou_consistent = True`），Dr.GRPO 去标准差归一化优势为 **`[0.5, -0.5, -0.5, 0.5]`**。
2. **正文 `q-e30-02` 手算**：样本甲 $\Delta \ell_{\mathrm{ac}} = -14.2 - (-19.8) = \mathbf{+5.6} \ge 3.5$ 保留，样本乙 $-6.4 - (-7.9) = \mathbf{+1.5} < 3.5$ 剔除；`[120,128]` 与 `[122,130]` 交 `6 s` 并 `10 s` 得 $\mathrm{tIoU} = \mathbf{0.60}$；$R_{\mathrm{net}} = 0.85 - 0.60 = \mathbf{0.25}$。

</details>

**一句话易错点**：DPO 缺少反事实遮音过滤会让模型靠纯文本先验刷差值；RLVR 缺少负向幻觉罚项则会诱导罗列不存在的声音。

---

<a id="e30-07"></a>

### E30-07 · `SPEC-15` PartialSpoof 与 `SPEC-16` WebRTC 毫秒遥测防假打断

`[T2 推导 · 标本解析]` ｜ 联动 [`q-e30-03`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E30-07 --trace`

**题干**：检查 `SPEC-16` 墙钟单调性、抖动尖峰下 `AEC3 ERLE` 跌落与假打断拦截、真打断队列冲刷数与丢包数，并提取 `SPEC-15` 帧级 EER。

<details><summary>展开详解与数值验算</summary>

1. **WebRTC 防假打断实测**：`10` 条事件墙钟严格单调（`True`）；抖动突增至 `180 ms` 导致 `AEC3 ERLE` 跌至 **`6.1 dB`**，残余回声被 `echo_guard_suppressed` 拦截（`bargein_triggered = False`）。
2. **真打断冲刷与局部防伪**：真打断同步冲刷 **`6`** 条队列、丢弃 **`7`** 个旧纪元包杜绝僵尸播音；`SPEC-15` PartialSpoof 帧级 EER 为 **`4.15%`**。

</details>

**一句话易错点**：单纯能量 VAD 在网络抖动引发 AEC 失锁时极易把系统自身残余回声误判为用户打断。

---

<a id="e30-08"></a>

### E30-08 · `SPEC-19` 音乐 JAMS 与 `SPEC-20` AVSR `25 fps` 唇音同步

`[T2 推导 · 标本解析]` ｜ 复现：`python3 scripts/omni_lab.py run V3-E30-08 --trace`

**题干**：核验 `SPEC-19` 四类命名空间与转调半音数，并验证 `SPEC-20` 的 `16 kHz / 25 fps` 每帧采样点数及 `+240 ms` 唇音错位告警。

$$
N_{\mathrm{spf}} = \frac{f_s}{\mathrm{FPS}}, \qquad
\mathrm{sync\_violation} = \mathbb{I}\!\left[\Delta t_{\mathrm{av}} < -45\ \mathrm{ms} \;\lor\; \Delta t_{\mathrm{av}} > +125\ \mathrm{ms}\right] \tag{S30-4}
$$

式中 $f_s$ 为音频采样率，$\mathrm{FPS}$ 为视频帧率，$N_{\mathrm{spf}}$ 为每视频帧音频采样点数，$\Delta t_{\mathrm{av}}$ 为音画偏移。

<details><summary>展开详解与数值验算</summary>

1. **JAMS 实测**：含 **`4`** 个命名空间 `['key_mode', 'chord', 'beat', 'tempo']`，调性转调 **`+2`** 半音。
2. **AVSR 实测**：`16,000 / 25 = 640` 点/帧（`avsr_sync_identity_ok = True`）；冲突轨偏移 **`+240 ms`** 越出 `[-45, +125] ms` 容差被精准标红（`avsr_conflict_flagged = True`）。

</details>

**一句话易错点**：错位超 `+125 ms` 的唇动视频混入训练会把视觉分支变成噪声源，反而在嘈杂环境下拖垮音频识别。

---

<a id="e30-09"></a>

### E30-09 · `SPEC-21` W3C SSML 1.1 多音字消歧与 21 标本字节闭合

`[T2 推导 · 标本 + XML]` ｜ 联动 [`q-e30-05`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E30-09 --trace`

**题干**：统计 `SPEC-21` 的 `<say-as>`、`<phoneme>`、`<break>` 标签与 `hang2/xing2` 消歧，核对 `SPECIMENS_MANIFEST.json` 21 文件字节闭合，并写出正文 `q-e30-05` 中文播报句的 SSML 片段。

<details><summary>展开详解与数值验算</summary>

1. **实测闭合**：`say-as = 4`、`phoneme = 5`、`break = 8`（四级停顿 **`[40, 120, 260, 500] ms`**），验证 `hang2/xing2` 消歧（`True`）；`21` 份标本字节偏差 **`0`**。
2. **正文 `q-e30-05` SSML 热修**：对 `"2026年5月12日，央行行长宣布新行动方案可行"`，用 `<say-as interpret-as="date" format="ymd">2026年5月12日</say-as>` 规整日期，并以 `alphabet="x-pinyin"` 显式标出 `央行(hang2)`、`行长(hang2 zhang3)`、`行动(xing2 dong4)` 与 `可行(xing2)`。

</details>

**一句话易错点**：线上修复专名与多音字读法应优先通过 TTS 前端 SSML 规则层热修，而非靠盲目重训大模型硬背。

---

<a id="e30-10"></a>

### E30-10 · `144` 语料 + `125` 活跃基准 + `B46` 墓碑 SSOT 聚合闭合

`[T2 推导 · SSOT 审计]` ｜ 联动 [`q-e30-04..05`](../chapters/47_corpora-tts-paralinguistics-fullduplex.md#sec-47-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E30-10 --trace`

**题干**：校验 `datasets_benchmarks_ssot.json` 的活跃语料、基准、墓碑与红绿灯分布，并排查正文 `q-e30-04`、`q-e30-05` 的嵌套加总、跨折泄露与非商传染陷阱。

$$
N_{\mathrm{active}} = N_{\mathrm{corpora}} + N_{\mathrm{bench}} = 144 + 125 = 269, \qquad
N_{\mathrm{slots}} = N_{\mathrm{active}} + N_{\mathrm{tombstone}} = 270 \tag{S30-5}
$$

式中 $N_{\mathrm{corpora}}$ 为活跃语料数，$N_{\mathrm{bench}}$ 为活跃基准数，$N_{\mathrm{tombstone}} = 1$ 为已撤稿墓碑 `B46`。

<details><summary>展开详解与数值验算</summary>

1. **SSOT 精确闭合**：六赛道语料 `39+29+34+26+13+3 = 144`，红绿灯 **`green = 35`、`yellow = 60`、`red = 49`**；活跃基准 **`125`**、墓碑 **`1`**（`B46`），`closure_verified = True`。
2. **正文 `q-e30-04..05` 纠偏**：`WenetSpeech4TTS` 前三档嵌套不可累加；`LibriTTS / -R / -P` 三代同源不可拼成 `1,755 h`；原版 `Emilia` 含非商条款、`CANDOR` 禁音色克隆，商用须换 `Emilia-YODAS`；`UrbanSound8K` 守 10 折、`IEMOCAP` 守 5 折跨说话人隔离；`BVCC/SOMOS` 近真人区（`4.1–4.3`）不可凭 `UTMOS +0.05` 判胜。

</details>

**一句话易错点**：把嵌套子集或同源修复版时长直接相加会成倍虚报规模，而混入一条非商语料或同说话人切片即会导致整轮发版作废。
