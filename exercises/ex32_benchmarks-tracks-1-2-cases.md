# 卷七 · 第 32 章独立纯题解：赛道 1–2 评测基准与 20 道真题剖析

🌐 **简体中文** ｜ [English](../exercises_en/ex32_benchmarks-tracks-1-2-cases.md)

> 本册为 [第 32 章正文](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md) 独立纯题解，收录全部 **10** 题（`E32-01`～`E32-10`），继承旧 `E15-08`～`E15-10` 并新增赛道 1–2 七项核验（含热词 `B-WER` 与常规词 `U-WER` 联算），同步覆盖章尾 `q-e32-01`～`q-e32-10` 手算要点；系统设计大题归档于 [CAP-14](capstones.md#cap-14)。每题均可通过 `python3 scripts/omni_lab.py run <cli_spec_id> --trace` 独立复现。

| 题号 | 题型/难度 | CLI 复现 ID | 核心基准与核验对象 | 关联正文/溯源 |
| :---: | :---: | :---: | :--- | :--- |
| [`E32-01`](#e32-01) | `T1 热身` | `E15-08` | 重复任务可靠性 $\mathrm{Pass}^k$ 与填参分母 | 旧 `E15-08` |
| [`E32-02`](#e32-02) | `T1 热身` | `E15-09` | 红线三：流式前瞻与帧移 `RTF_hop` | 旧 `E15-09` |
| [`E32-03`](#e32-03) | `T4 系统` | `E15-10` | 四层开源许可商用闸门（8 栈审计） | [`q-e32-03`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) / `E15-10` |
| [`E32-04`](#e32-04) | `T2 推导` | `V3-E32-04` | Open ASR 归一化与标点反转假 `0%` WER | [`q-e32-01`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) |
| [`E32-05`](#e32-05) | `T2 推导` | `V3-E32-05` | 中英语码切换 `MER` vs 空格分词 | [`q-e32-07`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) |
| [`E32-06`](#e32-06) | `T2 推导` | `V3-E32-06` | 热词 `B-WER` vs 常规词 `U-WER` 误偏置 | [`q-e32-02`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) |
| [`E32-07`](#e32-07) | `T3 实验` | `V3-E32-07` | 会议全排列 `cpWER`、`collar` 与 `DER` | [`q-e32-04`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) / [`q-e32-09`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) |
| [`E32-08`](#e32-08) | `T2 推导` | `V3-E32-08` | 流式同传 `AL` 延迟与 SOV 倒装延迟 | [`q-e32-08`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) |
| [`E32-09`](#e32-09) | `T2 推导` | `V3-E32-09` | 音乐 JAMS `C->D` 转调与 `3/4` 拍反先验 | [`q-e32-06`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) |
| [`E32-10`](#e32-10) | `T2 推导` | `V3-E32-10` | 赛道 1–2 SSOT 闭合、$G_{\mathrm{av}}$ 与 `dWER` | [`q-e32-05`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) / [`q-e32-10`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) |

---

<a id="e32-01"></a>

### E32-01 · 重复执行任务的可靠性与填参得分的统计范围

`[T1 热身 · 纸笔手算]` ｜ 旧 `E15-08` ｜ 复现：`python3 scripts/omni_lab.py run E15-08 --trace`

**题干**：求 `0.85`、`0.796`、`0.38` 的 $\mathrm{Pass}^4$（及第二项 $\mathrm{Pass}^8$）；求三任务填参 `1.25%, 0%, 0.29%` 宏平均，并以 `p=[1,0]` 展示 Jensen 不等式反例。

<details><summary>展开详解与数值验算</summary>

1. **复利衰减与宏平均**：$\mathrm{Pass}^4$ 依次为 **`52.20%`**、**`40.15%`**（$\mathrm{Pass}^8 = \mathbf{16.12\%}$）、**`2.09%`**；三任务填参宏平均 **`0.5133%`**。
2. **分母与反例**：单工具选择率 `99.75%` 与跨任务填参分母不同不可直除；`p=[1,0]` 正确 $\mathrm{Pass}^4 = \mathbf{0.5000}$，先平均再四次方仅 **`0.0625`**。

</details>

**一句话易错点**：单次 `80%` 成功率在连续 4 步任务中已腰斩至 `40%`，上线 SLA 须按连乘可靠性核算。

---

<a id="e32-02"></a>

### E32-02 · 红线三：流式前瞻因果性与帧移归一化 `RTF` 审计

`[T1 热身 · 纸笔 + 算账]` ｜ 旧 `E15-09` ｜ 复现：`python3 scripts/omni_lab.py run E15-09 --trace`

**题干**：帧移 `80 ms`、窗长 `320 ms`、前瞻 `2` 帧、并发耗时 $T(C)=65(1+0.08(C-1))$，求 $C=1$ 与 $C=6$ 的真实 $\mathrm{RTF}_{\mathrm{hop}}$、算法延迟与虚假 $\mathrm{RTF}_{\mathrm{win}}$，并与零前瞻 `T-Mimi` 对照。

$$
\mathrm{RTF}_{\mathrm{hop}}(C) = \frac{T(C)}{D_{\mathrm{hop}}}, \qquad
L_{\mathrm{algo}} = D_{\mathrm{hop}}\,(1 + L_{\mathrm{la}}) \tag{S32-1}
$$

式中 $T(C)$ 为 $C$ 路并发单步耗时，$D_{\mathrm{hop}}$ 为新增帧移时长，$L_{\mathrm{la}}$ 为前瞻帧数，$L_{\mathrm{algo}}$ 为算法延迟下界。

<details><summary>展开详解与数值验算</summary>

1. **单路与 6 路实测**：$C=1$ 得 $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.8125}$、$L_{\mathrm{algo}} = \mathbf{240.0\ ms}$（非严格因果）；$C=6$ 时 $T(6)=91\ \mathrm{ms}$，真实 $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{1.1375} > 1$（必积压），误除窗长得虚假 $\mathrm{RTF}_{\mathrm{win}} = \mathbf{0.2844}$ 虚压 `4×` 致误放行。
2. **因果对照**：零前瞻 `T-Mimi` 为 **`0.0550`**，算法延迟 **`80.0 ms`**。

</details>

**一句话易错点**：拿重叠滑窗总长做分母会把必炸队列的模型伪装成四倍实时，并发实时率必须锚定新增帧移。

---

<a id="e32-03"></a>

### E32-03 · 四层开源许可商用闸门实测

`[T4 系统 · 合规审计]` ｜ 旧 `E15-10` ｜ 联动 [`q-e32-03`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) ｜ 复现：`python3 scripts/omni_lab.py run E15-10 --trace`

**题干**：在“商用 + 云端 Pipecat + 年营收 `2M USD`”策略下审计 8 组开源栈，并核查正文 `q-e32-03` 中 5 个中文基准的商用边界。

<details><summary>展开详解与数值验算</summary>

1. **8 栈实测**：**`5 BLOCK / 3 PASS`**。阻断：`Qwen2.5-Omni-3B`（L2 NC）、`F5-TTS`（L2+L3 原版 `Emilia` NC）、Pipecat 下 `livekit-turn-detector`（限 LiveKit）、`LivePortrait`（L4 InsightFace NC）、旧 `Sortformer v1`（L2 NC，升 `v2` 洁净）；放行：`Qwen2.5-Omni-7B`、`Qwen3-TTS-12Hz + AudioSeal`、`pipecat-smart-turn-v3 + silero-vad`。
2. **正文 `q-e32-03` 五基准**：`WenetSpeech Eval` 与 `WSYue-Eval` 非商红灯不可进商用闭源训练；`AISHELL-4/5` 为 `CC BY-SA 4.0` 具相同方式共享义务；`WenetSpeech-Wu-Bench` 为 `Apache-2.0` 绿灯。

</details>

**一句话易错点**：代码根目录的 `MIT` 徽章不豁免权重非商语料遗传与隐藏依赖限制，四层任一触红即阻断。

---

<a id="e32-04"></a>

### E32-04 · Open ASR 双边归一化与标点语义反转假 `0%` WER 核验

`[T2 推导 · 标本解析]` ｜ 联动 [`q-e32-01`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E32-04 --trace`

**题干**：在 `SPEC-17` 标点反转对上对比去标点归一化 CER 与原样标点正字法 CER，并拆解正文 `q-e32-01` Open ASR 跨版混排误区。

<details><summary>展开详解与数值验算</summary>

1. **`SPEC-17` 实测**：去标点编辑距离 **`0`**，洗出掩盖语义反转的假 **`0.0%`** 归一化 CER；原样正字法编辑距离 **`1`**，暴露 **`7.14%`**（`0.071429`）真实错误（`normalization_hides_reversal = True`）。
2. **正文 `q-e32-01` 跨版取证**：同一 `Whisper-large-v3` 在经典 8 集与修订 9 集天然差 **`+0.80 pp`**，拿甲 8 集 `6.05%` 减乙 9 集 `6.15%` 宣称领先 `0.10 pp` 属跨列失真且缺显著性检验，须在统一 9 集同测。

</details>

**一句话易错点**：抹除标点的归一化会把“不要，转五百”与“不要转，五百”洗成零误差，金融与医疗评测必须双报正字法错率。

---

<a id="e32-05"></a>

### E32-05 · 中英语码切换 `MER` 精确计算与音译故障定位

`[T2 推导 · 算法核验]` ｜ 联动 [`q-e32-07`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E32-05 --trace`

**题干**：对 `"我刚刚开始 record 这段 benchmark 测试"` 与 `"我刚刚开始 recorded 这段 benchmark 册试"` 对比标准 `MER` 与空格分词 WER，并总结正文 `q-e32-07` 修复动作。

<details><summary>展开详解与数值验算</summary>

1. **实测对比**：汉字逐字 + 英文逐词共 **`11`** 混合单元，编辑距离 **`2`**（`record -> recorded`、`测 -> 册`），精确得 **`MER = 18.18%`**（`0.181818`）；朴素空格切分仅 **`5`** 块，失真放大至 **`WER = 40.00%`**。
2. **正文 `q-e32-07` 修复**：`Q-01` 插词暴增靠 VAD 静音门限与重复惩罚抑制；`Q-03` 降噪提 `DNSMOS` 却伤 `WER` 改用观测回混或联合微调；`Q-06` 英文词被音译为汉字需平衡双语子词词表并补句内切换语料。

</details>

**一句话易错点**：直接对中英混说按空格分词，会让单个错别字拖累整段连续汉字被整块计错。

---

<a id="e32-06"></a>

### E32-06 · 热词 `B-WER` 与常规词 `U-WER` 过触发误偏置审计

`[T2 推导 · 标本 + 手算]` ｜ 联动 [`q-e32-02`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E32-06 --trace`

**题干**：核验 `SPEC-17` 正向热词置信度增益与正常词被劫持跌幅；再手算正文 `q-e32-02`（100 词：热词 20 错 2、常规词 80 错 8 含 5 词误偏置）的 `B-WER`、`U-WER` 与 `FBR`。

$$
\mathrm{B\text{-}WER} = \frac{E_{\mathrm{bias}}}{N_{\mathrm{bias}}}, \qquad
\mathrm{U\text{-}WER} = \frac{E_{\mathrm{unbias}}}{N_{\mathrm{unbias}}}, \qquad
\mathrm{FBR} = \frac{E_{\mathrm{false\text{-}bias}}}{N_{\mathrm{unbias}}} \tag{S32-2}
$$

式中 $E_{\mathrm{bias}}, N_{\mathrm{bias}}$ 为热词错词与总词数，$E_{\mathrm{unbias}}, N_{\mathrm{unbias}}$ 为常规词错词与总词数，$E_{\mathrm{false\text{-}bias}}$ 为常规词误改写为热词的次数。

<details><summary>展开详解与数值验算</summary>

1. **`SPEC-17` 实测**：3 个正向实体置信度提升 **`[+0.50, +0.54, +0.49]`**（均值 **`+0.51`**），但正常词遭误劫持后置信度由 **`0.92`** 跌至 **`0.79`**（`false_bias_detected = True`）。
2. **正文 `q-e32-02` 手算**：热词 **`B-WER = 2/20 = 10.0%`**、常规词 **`U-WER = 8/80 = 10.0%`**、误触发率 **`FBR = 5/80 = 6.25%`**。常规词超六成错误由过激偏置引起，不可上线，须下调权重并加声学置信门控。

</details>

**一句话易错点**：只报热词 `B-WER` 降幅而隐藏常规词 `U-WER` 与 `FBR`，等同于靠把普通口语硬拗成专名来刷召回。

---

<a id="e32-07"></a>

### E32-07 · 多说话人会议全排列 `cpWER`、`collar` 敏感性与 `DER`

`[T3 实验 · 排列 + 容差]` ｜ 联动 [`q-e32-04`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) / [`q-e32-09`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E32-07 --trace`

**题干**：对 2 人 4 词对比未配对 WER、全排列 `cpWER` 与 `0.35 s` 偏移在 `collar = 0 s / 5 s` 的通过态；手算正文 `q-e32-04` 会议 `DER` 下界，并完成正文 `q-e32-09`（`Q-13 / Q-14 / Q-15` 通道数、主指标、Collar 与 `meeteval` 命令核对清单）。

$$
\mathrm{DER} = \frac{T_{\mathrm{MS}} + T_{\mathrm{FA}} + T_{\mathrm{SC}}}{T_{\mathrm{speech}}} \tag{S32-3}
$$

式中 $T_{\mathrm{MS}}, T_{\mathrm{FA}}, T_{\mathrm{SC}}$ 为漏检、虚警与说话人混淆时长，$T_{\mathrm{speech}}$ 为所有说话人活跃时长之和（重叠段按人数计）。

<details><summary>展开详解与数值验算</summary>

1. **实测结果**：未配对直算 **`100.0%`**，最优排列 **`[1, 0]`** 得 **`cpWER = 25.0%`**（`1/4`）；`0.35 s` 偏移在 `collar = 0 s` 失败、在 `5 s` 通过。
2. **正文 `q-e32-04` 手算**：$T_{\mathrm{speech}} = 50 + 30 + 2\times 10 = \mathbf{100.0\ s}$，单标签系统在 10 s 重叠段漏检乙（$T_{\mathrm{MS}} = 10\ \mathrm{s}$），`0.0 s` Collar 下最低 **`DER = 10.0%`**。
3. **正文 `q-e32-09` 会议统一核对清单**：① **`Q-13`（CHiME-8 DASR）**：远场多麦阵列（严格分列单/多通道），主指标 `tcpWER (%)` 并报 `cpWER / DER`，Collar 取 `5 s`，命令 `meeteval-wer tcpwer -r {DATA_DIR}/chime8_ref.stm -h {PRED_DIR}/chime8_hyp.stm --collar 5`；② **`Q-14`（AliMeeting & AISHELL-4）**：`8` 通道远场圆阵（单麦与 8 麦波束分列），主指标 `cpCER (%)` 并拆报 `Overlap Region CER` 与 `DER`，命令 `meeteval-wer cpwer -r {DATA_DIR}/alimeeting_ref.stm -h {PRED_DIR}/alimeeting_hyp.stm`；③ **`Q-15`（DIHARD III `eval_full_0collar`）**：单通道 `11` 域极端重叠录音，主指标 `DER (%)` 联报 `JER` 与 `Miss/FA/Confusion`，Collar 锁死 `0.0 s` 且含重叠，命令 `meeteval-der md_eval_22 -r {DATA_DIR}/dihard3_ref.rttm -h {PRED_DIR}/dihard3_hyp.rttm --collar 0.0`。单通道无重叠得分会掩盖远场混响虚警与重叠区 `15～25 pp` 错率跳升，不可替代远场多麦验收。

</details>

**一句话易错点**：放宽 `0.25 s` 边距并剔除重叠段会虚降 `DER` `10～15 pp`，会议评测须锁死 `0.0 s` Collar 含重叠与通道配置。

---

<a id="e32-08"></a>

### E32-08 · 流式同传 `AL` 延迟口径核验与 SOV 语序倒装延迟

`[T2 推导 · 标本解析]` ｜ 联动 [`q-e32-08`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E32-08 --trace`

**题干**：核对 `SPEC-08` WebVTT 每条 `lag_ms = emit_ms - start_ms`，对比平均流式延迟、离线字幕均长与 SOV 语序延迟，并说明 `RealSI` 与 `SAP` 边界。

<details><summary>展开详解与数值验算</summary>

1. **`SPEC-08` 实测**：`7` 条字幕公式逐条闭合（`True`）；平均流式延迟 **`1,577.14 ms`**，早于离线均长 **`2,201.43 ms`**；德/日 SOV 倒装句均值升至 **`1,880.00 ms`**。
2. **正文 `q-e32-08` 要点**：`RealSI` 须将 `BLEU/COMET` 与 `AL/LAAL` 配对绘成质量-延迟曲线；`SAP` 构音障碍须按严重度分桶报 `Severity-Tier WER` 并放宽 VAD 静音门限。

</details>

**一句话易错点**：只报同传翻译分而不附 `AL/LAAL` 延迟轴，会让等整句讲完再翻译的离线策略轻松作弊。

---

<a id="e32-09"></a>

### E32-09 · 音乐 JAMS `C->D` 转调（`+2` 半音）与 `3/4` 拍反先验校验

`[T2 推导 · 标本解析]` ｜ 联动 [`q-e32-06`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E32-09 --trace`

**题干**：验证 `SPEC-19` 调性转调、MIDI 半音移调与 `3/4` 拍号；并完成正文 `q-e32-06` 三组赛道二统计辨析与 $E_{\mathrm{ground}}$ 手算。

$$
S_{\mathrm{macro}} = \frac{1}{T}\sum_{t=1}^{T} S_t, \qquad
E_{\mathrm{ground}} = \frac{1}{T}\sum_{t=1}^{T} \max\!\bigl(0,\; S_t^{\mathrm{audio}} - S_t^{\mathrm{blind}}\bigr) \tag{S32-4}
$$

式中 $S_t^{\mathrm{audio}}, S_t^{\mathrm{blind}}$ 为第 $t$ 子任务真音频与盲答准确率，$E_{\mathrm{ground}}$ 为平均正向声学接地增益。

<details><summary>展开详解与数值验算</summary>

1. **`SPEC-19` 实测**：`C:major -> D:major`（`8` 和弦、`120.0 BPM`），MIDI 三和弦移调 **`[+2, +2, +2]`**，拍号 **`3/4`**（`is_waltz_3_4_meter = True`）。
2. **正文 `q-e32-06` 核验**：区分 `B04 MMSU` 与 `VoiceBench` 子集、`B19 SD-Eval` 测 `8.76 h` 与训 `1,052.72 h`、`B66 MuChoMusic` `644` 曲与 `1,187` 题；4 子任务正常全 `70%`、盲答 `[25%,25%,65%,75%]` 得 $S_{\mathrm{macro}} = \mathbf{70.0\%}$、$E_{\mathrm{ground}} = (45+45+5+0)/4 = \mathbf{23.75\ pp}$，后两项靠文本猜题。

</details>

**一句话易错点**：流行乐 `4/4` 拍占绝对多数，测试集缺少 `3/4` 拍与转调样本会让盲猜先验模型刷出高分。

---

<a id="e32-10"></a>

### E32-10 · 赛道 1–2 SSOT 闭合、视听增益 $G_{\mathrm{av}}$ 与编解码 `dWER`

`[T2 推导 · SSOT + 手算]` ｜ 联动 [`q-e32-05`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) / [`q-e32-10`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md#sec-51-1) ｜ 复现：`python3 scripts/omni_lab.py run V3-E32-10 --trace`

**题干**：校验赛道 1–2 SSOT 活跃基准数与 CLI 配方数，解析正文 `q-e32-05` ① 中 `CN-Celeb.E` 跨体裁 EER 偏高与 `minDCF` 金融风控优势，并手算 `q-e32-05` ② 视听增益 $G_{\mathrm{av}}$ 与 `q-e32-10` 编解码退化 `dWER`。

$$
G_{\mathrm{av}}(\mathrm{SNR}) = \frac{\mathrm{WER}_{\mathrm{ASR}} - \mathrm{WER}_{\mathrm{AVSR}}}{\mathrm{WER}_{\mathrm{ASR}}}, \qquad
\mathrm{dWER} = \mathrm{WER}(\hat{\mathbf{x}}_{\mathrm{codec}}) - \mathrm{WER}(\mathbf{x}_{\mathrm{orig}}) \tag{S32-5}
$$

式中 $\mathrm{WER}_{\mathrm{ASR}}, \mathrm{WER}_{\mathrm{AVSR}}$ 为同信噪比纯音频与视听词错率，$\hat{\mathbf{x}}_{\mathrm{codec}}, \mathbf{x}_{\mathrm{orig}}$ 为重建与原始波形。

<details><summary>展开详解与数值验算</summary>

1. **SSOT 闭合**：赛道 1 活跃 **`26`** + 赛道 2 活跃 **`13`** = **`39`** 项；CLI 配方 **`20`** 道（`Q-01`–`Q-20`），`no_hardcoded_scores = True`。
2. **正文 `q-e32-05` ①（跨体裁声纹与 `minDCF`）**：`VoxCeleb1-O` 聚焦欧美名人同体裁访谈，而 `CN-Celeb.E` 注册为平静访谈、测试跨越唱歌、游戏直播、脱口秀、电影配音与 Vlog 等 `11` 种体裁，剧烈拉扯基频 $f_0$ 与声道共振峰，使跨体裁 EER 常高出 `3～5` 倍；按正文式 `(32-4)`，在低目标先验（如 $P_{\mathrm{tar}} = 0.01$）与高误放罚金下，`minDCF` 显式引入先验与非对称代价权重（相同 EER 的两模型 `minDCF` 可差一倍以上），远比对称 EER 贴近真实金融风控损失。
3. **手算核对（`q-e32-05` ② 与 `q-e32-10`）**：`0 dB` 下纯音频 `40.0%` 降至 AVSR `16.0%` 得 $G_{\mathrm{av}} = \mathbf{60.0\%}$；参考 ASR 由 `2.4%` 升至 `3.9%` 得 $\mathrm{dWER} = \mathbf{+1.5\ pp}$，仍须联检 `SIM-o`、`TTSDS2`（其 `0.67` 为与人类评分的平均相关性系数）与 `ICR` 防超低码率抹平声调与擦音。

</details>

**一句话易错点**：仅凭 `dWER <= 1.5 pp` 放行超低码率编解码器会放过声纹偏移与高频发闷等听感劣化。
