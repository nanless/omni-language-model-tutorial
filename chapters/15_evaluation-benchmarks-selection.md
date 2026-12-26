# 第 15 章 · 数据集、定量榜单、评测红线与系统选型验收

🌐 **简体中文** ｜ [English](../chapters_en/15_evaluation-benchmarks-selection.md)

> **前置门槛与双轨阅读指引**：本章属于 **关卡 1A + 2b（Gate 1A+2b）**，默认读者已了解第 0 章的基础概率、线性代数与信息论概念，并熟悉第 1～14 章（含[第 11 章](11_data-engineering-and-multimodal-pretraining.md)数据工程）的核心流程。本章聚焦评测方法论与工程选型验收：识破失真榜单、手算核心客观与统计指标、穿透四层开源许可、用硬约束帕累托前沿拍板选型。全书 88 项语料/基准全谱、完整 SOTA 细表与 29 条四层许可台账（`L01–L29`，完整详表同步收于 Layer-2 参考手册 [**`HB-06`**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）统一归档于课程站 [**全景生态看板（ecosystem.html）**](../site/ecosystem.html) 与快照 [`2026-12.json`](../reports/snapshots/2026-12.json)。正文采用双轨编排：**§15.1～§15.6** 为工程必修主干，首遍可跳过标有 `[★★ 进阶选读]` 的 **§15.7**。全部 16 道零 GPU 验证代码位于 [`chapter14_experiments.py`](../codes/chapters/ch14/chapter14_experiments.py)。

> **实战手册与互动实验联动**：配合 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 核验基准勘误与许可限制，在 [Sim-12](../assets/readme/lab/sim12_wer_cer_mer_diff.html) 亲手拨动 6 枚幂等文本归一化开关及单边错配反例开关（`sw_asymmetric`）观察 WER/CER/MER 跳变，在 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html) 与 [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html) 联动核对全双工时延瀑布与单卡并发帕累托权衡。

在前十四章里（含第 11 章数据工程），我们依次拆解了听觉前端、神经编解码器、全模态主干、语音识别与合成、通用音频推理、全双工对话、强化学习与流式部署。当团队要把一套语音或全模态系统推向生产时，最棘手的三个现实追问往往落在评测与选型上：怎样审计评测数据污染与分片泄漏、怎样辨别真伪难分的榜单分数，以及如何在延迟、成本、精度与法律合规四重硬约束下做出经得起复盘的选型决策。

在语音与音频领域，失真的评测比没有评测更具误导性。一份忽略文本归一化口径的词错率表格，能凭空抹掉数个百分点的格式错误；一段跨听测面板拼凑的绝对平均意见分（MOS），往往只反映听评员的参考锚点漂移；一款仓库首页挂着宽松代码许可的零样本合成模型，其权重可能因训练语料条款或第三方依赖而无法合法商用。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 / 实验室 | 对应实验 / 练习 |
|---|---|---|---|
| 评测防污染审计、四条评测红线与八要素口径（[§15.1–§15.2](#sec-15-1)） | 式 (15-1) | 图 128 | [`E15-05`](#e15-05)、[`E15-07`](#e15-07)、[`E15-09`](#e15-09) |
| 编辑距离 WER/CER/MER/cpWER、归一化陷阱与 `SIM-o`/`SIM-r`（[§15.3](#sec-15-3)） | 式 (15-2) ～ 式 (15-8) | 图 65、Sim-12、图 15-SVG、图 66 | [`E15-01`](#e15-01) ～ [`E15-06`](#e15-06) |
| 榜单取证示范、七赛道核心支柱切片与 2026-12 新基准（[§15.4](#sec-15-4)） | — | 图 67 | [`E15-08`](#e15-08) |
| 四层许可一票否决、红线决策表与硬约束帕累托选型（[§15.5–§15.6](#sec-15-5)） | 式 (15-9) ～ 式 (15-10) | 图 68、图 129 | [`E15-10`](#e15-10) ～ [`E15-13`](#e15-13) |
| Bradley–Terry 置信区间、代理校准与减偏 $\mathrm{FAD}_\infty$（[§15.7](#sec-15-7)） | 式 (15-11) ～ 式 (15-17) | 图 160 | [`E15-14`](#e15-14) ～ [`E15-16`](#e15-16) |

### 本章核心符号速查

| 符号 | 含义与工程角色 | 单位 / 取值范围 |
|---|---|---|
| $T_{\mathrm{compute}},\; D_{\mathrm{hop}},\; L_{\mathrm{la}},\; L_{\mathrm{algo}}$ | 单步计算耗时、新增帧移时长、前瞻帧数与算法延迟下界 | `ms`、`ms`、非负整数、`ms` |
| $N_C,\; N_S,\; N_D,\; N_I,\; N$ | 编辑距离匹配/替换/删除/插入计数与参考总长度 | 非负整数（$N_C+N_S+N_D=N$） |
| $\pi \in \mathfrak{S}_K,\; \Delta_{\mathrm{tol}}$ | 多说话人最小置换映射与 `tcpWER` 时间容差窗 | $K!$ 置换群、非负实数 `s` |
| $\beta_{\mathrm{col}},\; \mathrm{SIM\text{-}o},\; \mathrm{SIM\text{-}r}$ | 编解码染色强度、对原始参考与对重建参考的余弦相似度 | $\beta_{\mathrm{col}}\ge 0$；$[-1, 1]$ |
| $r_{m,l}(\mathcal{P}),\; R_{\mathrm{sys}}$ | 单组件单层许可风控与全栈四层最严一票否决结论 | $\{0:\mathrm{PASS},\; 1:\mathrm{WARN},\; 2:\mathrm{BLOCK}\}$ |
| $g_r(x) \le 0,\; \mathcal{F},\; x \prec y,\; \mathcal{P}^*$ | 硬约束不等式、可行集、严格支配关系与帕累托前沿 | 标量不等式、集合、偏序、集合 |
| $\beta_i,\; R_i,\; \mathrm{FAD}_\infty$ | Bradley–Terry 对数实力、400 分制 Elo 与 $1/n$ 减偏音频距离 | 实标量、分值、$\ge 0$ |

---

<a name="sec-15-1"></a>

## 15.1 评测数据污染审计、分片防漏与双轨试听策略

<a name="sec-15-1-1"></a>

### 15.1.1 评测数据污染、分片泄漏与跨语料溯源审计

先看一个常见的工程事故：某团队为上线商用语音助手，整库下载原版 `Emilia` 微调零样本 TTS，并用把纯文本知识题念成音频的 `VoiceBench` 验收音频大模型。上线前复盘同时触发两道红灯：一是整库拉取时把 `CC-BY-NC-4.0` 非商用分片混入训练集，权重面临商用禁售；二是把音频置零、只送文字提问，模型仅凭纯文本预训练记忆就答对 `85%`，所谓听觉推理高分实为文本记忆泄漏。

大规模训练语料清洗与去重算法归口[第 11 章](11_data-engineering-and-multimodal-pretraining.md)，88 项语料完整明细归档于 [`HB-06 §1A`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。评测集入库前须逐一核查以下五类污染与泄漏风险：

| 污染类型 | 典型症状与代表语料 | 第一排查动作 |
|---|---|---|
| **1. TTS 文本污染** | 音频置零仍得高分（如 `VoiceBench`、`OpenAudioBench`、`Big-Bench Audio`、`VoxEval`） | 同测纯文本与原生音频输入，核验音频信息净增益 |
| **2. 训测声学重叠** | 公开集分奇高、私集崩塌（如 `LibriSpeech` 混入 `YODAS v3`、`Granary` 等大语料） | 入库前跑 MinHash 离散 token 查重与声学指纹碰撞检测 |
| **3. 外链存活漂移** | 依赖外部视频源的集合随年衰减 `15%～25%+`（如 `AudioSet`、`VGGSound`、`WorldSense`） | 锁定本地冻结快照，披露实测存活样本量 $N$ 并重跑基线 |
| **4. 混分片 NC 传染** | 一键整库带入非商用分片（如原版 `Emilia`、`WavCaps` BBC、`LibriMix` 含 `WHAM!`） | 按分片级白名单隔离（仅取洁净 `Emilia-YODAS` CC-BY-4.0） |
| **5. 棚录人群盲区** | 洁净朗读满分、野外含噪或口音崩盘（仅测 `test-clean` 忽略构音障碍 `SAP` 等） | 绑定洁净基线与含噪/口音/实录分片（如 `URGENT24`、`HumDial`） |

<a name="sec-15-1-2"></a>

### 15.1.2 真实音频母源、112 段确定性对照 WAV 与 16 段扩展真实短语音锚点的双轨试听策略

音频主观与听辨评测须坚持**“真实母源衍生对照 + 共享导出增益”双轨法**：前者在保留真人谐波、高频擦音与真实底纹的基础上做可控单因素加工，后者严格锁定同组统一增益（避免逐文件峰值归一化掩盖响度与失真），并在验收阶段配对盲听。全书随仓音频资产清点与目录索引统一归档于 [导读 `00_overview.md`](00_overview.md) 与 [`THIRD_PARTY.md`](../codes/chapters/ch00/THIRD_PARTY.md)，本章仅折叠留存数量快照以聚焦评测方法论。

<details data-pdf-mode="open-compact"><summary>仓内双轨音频资产明细与 16 段扩展短语音锚点规范（回链 00_overview.md）</summary>

本教程的零 GPU 仓库面向本地离线可复现设计，已随仓交付 **18 段真实音频母源**（10 段中英文真实人声与 8 段真实环境、音乐、鸟鸣及 CWRU 机械轴承振动，合计 2.22 MiB）、**9 段独立公有领域 LibriVox 朗读切片**，以及 **18 套共 112 段确定性共享增益对照 WAV**（含 **108 段**基于真实母源确定性加工衍生的对照音频与 **4 段**纯物理机制演示音频：第 0 章 2 段 Nyquist 采样混叠扫频与第 20 章 2 段非临床呼吸声学机制演示），并配套制定了 **16 段扩展真实短语音锚点规范**；完整逐文件溯源与许可核验见 [`THIRD_PARTY.md`](../codes/chapters/ch00/THIRD_PARTY.md)。

真实母源衍生轨与纯物理机制演示轨分工明确：前者在保留自然人声谐波、高频擦音与真实机械/声学底纹的前提下施加确定性编解码、量化、混响、水印或空间处理，后者用于隔离纯物理机制（第 0 章 2 段 400～3600 Hz Nyquist 采样混叠扫频与第 20 章 2 段非临床干咳/哮鸣呼吸声学机制演示）；同一对比组严格共用显式导出增益，避免逐文件峰值归一化掩盖响度与失真差异。16 段扩展真实短语音锚点规范进一步要求每段 2～4 秒、仅裁取许可清晰的 **CC0 或 CC-BY-4.0** 公开人声，覆盖清浊高频擦音、普通话四声变调、中英代码转换、自然副语言与轻度真实底噪；入仓时须同步登记原始出处、起止秒数、校验摘要与原作者署名，在验收阶段与对照探针配对盲听。

</details>

---

<a name="sec-15-2"></a>

## 15.2 四条音频评测红线与八要素性能报告口径

<a name="sec-15-2-1"></a>

### 15.2.1 八要素同口径性能报告协议与“30 秒病态榜单找茬”

两篇同样宣称“WER 达 2.4%”或“MMAU 达 72%”的报告，把数字并排往往无法比较，根源在于缺失实验上下文。本教程约定，凡报告或上线评审单给出定量指标，须齐备**八要素**：① 数据集与精确划分（如 MMAU 原版与 `v05.15.25` 不可混用）；② 声学与任务条件（零样本或微调、纯音频或含字幕、`+Think` 开关）；③ 模型与因果配置（checkpoint、量化层数 $Q$、帧率、码率与前瞻帧数）；④ 指标精确定义与方向（`PESQ-WB` 或 `PESQ-NB`、`SIM-o` 或 `SIM-r`、归一化脚本版本）；⑤ 同条件基线；⑥ 统计聚合与置信区间（微/宏平均、样本量 $N$、95% CI）；⑦ 硬件与延迟语境（SKU、并发路数 $C$、TTFA、RTF）；⑧ 一手出处（论文表格号或带日期戳榜单快照）。

下表用 4 项模拟评审数据演练如何按八要素与四红线快速排查口径漏洞：

| 宣称指标 | 新模型 X | 竞品基线 Y | 隐藏的评测漏洞 |
|---|---:|---:|---|
| **MMAU 音频推理** | `76.8%`（`v05.15.25`） | `71.4%`（原版） | 违背要素 1：修订版与原版天然差 `5～6 pp`，不可跨版直接对比 |
| **说话人相似度** | `0.86`（`SIM-r`） | `0.79`（`SIM-o`） | 违背红线 2：`SIM-r` 叠加编解码染色红利，跨模型须统一测 `SIM-o` |
| **Video-MME 理解** | `78.5%`（`w/ sub`） | `72.0%`（`w/o sub`） | 违背要素 2：开启字幕提供文本捷径，与纯音画输入不可比 |
| **6 路并发流式 RTF** | `0.28`（按 320 ms 窗） | `0.82`（按 80 ms 帧移） | 违背红线 3：误除 4 倍窗长把真实 `RTF = 1.14` 伪装成实时 |

<a name="sec-15-2-2"></a>

### 15.2.2 四条不可妥协的音频评测红线

![图128 四条音频评测红线（视觉机理证明）与八要素同口径底座](../figures/fig128_concept_four_eval_redlines.png)

**三问读懂图 128**：① **上排红线 1 与红线 2 拦住了什么假分数？** 左上展示同一音频在弱/强面板绝对 MOS 凭空相差 `+0.83` 分，正解是同组配对 `CMOS` + 95% CI；右上揭示 `UTMOS` 在近真人区拐入反转区、`SIM-r` 借染色虚高，以及模型裁判换序翻转率达 `52%`。② **左下红线 3 如何识破虚假实时？** 当窗长 $D_{\mathrm{win}} = 320\ \mathrm{ms}$、帧移 $D_{\mathrm{hop}} = 80\ \mathrm{ms}$、单步耗时 $91\ \mathrm{ms}$ 时，误除窗长会把真实超时的 `RTF = 1.14` 压低 4 倍成 `0.28`。③ **右下红线 4 与底部蓝条有何作用？** 量化和低码率上线须同时通过情感、基频 $f_0$ 与高频擦音三探针，且所有结论须建立在底部八要素同口径底座之上。

**红线一：不可跨听测面板直接比较绝对 MOS 分**。用一句生活比喻就能瞬间听懂**范围均衡效应**：同一盘**番茄炒蛋**，端上全是速食泡面的餐桌能拿 `3.8` 分，端上满桌米其林菜肴的餐桌却只得 `3.0` 分——菜的味道丝毫没变，变的只是评委心里那把参照尺。设评委 $u$ 的个人宽严偏移为 $b_u$，则单条打分写作 $y_{u,A} = q_A + b_u + \varepsilon_A$。在 `E15-05` 中，真值 3.6 的同一系统在弱锚点面板得 **`3.818`**，移入强锚点面板跌至 **`2.989`**，仅换面板就多出 **`+0.830` 分**虚差。

改用同面板配对 `CMOS` 做差，$y_{u,A} - y_{u,B} = (q_A + b_u + \varepsilon_A) - (q_B + b_u + \varepsilon_B) = (q_A - q_B) + (\varepsilon_A - \varepsilon_B)$，评委偏移 $b_u$ 精确相消。代入 95% 置信区间半宽手算公式 $1.96\,s / \sqrt{n}$：在 $n = 30$ 名评委、配对差标准差 $s \approx 0.254$ 时，半宽仅 $1.96 \times 0.254 / \sqrt{30} \approx \mathbf{0.091}$。[ITU-R BS.1534-3](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1534-3-201510-I!!PDF-E.pdf) MUSHRA 盲听（0～100 分）则放入隐藏参考与 `3.5 / 7.0 kHz` 低通锚点，既作低分标尺又当抓敷衍评委的测谎仪（隐藏参考 `< 90` 或 `7.0 kHz` 锚点 `> 90` 占比超 `15%` 即整卷剔除）。

**红线二：代理指标与模型裁判不等同于真人盲听**。① **UTMOS 为何偏爱“播音机”？** 因为回归代理模型是从大量常规合成样本里学出来的，它把平直稳定的能量包络当成“干净”，反把真人自然的换气声、笑气与大幅语调起伏误扣成“失真”——在 MOS `> 4.1` 近真人高保真区会彻底发生排名反转（下表前置摘自 §15.7.2 `E15-15` Top-4，完整统计见进阶节）：

| 真人盲听排名（近真人 Top-4） | 系统类型 | 真人 MOS（$\uparrow$） | UTMOS 代理分（误判排名） | 多维 `TTSDS2` 排名 |
|---:|---|---:|---|---:|
| **`#1`** | 真人自然参考（含气声韵律） | **`4.65`** | `4.18`（反被判成 **`#4`**） | **`#1`** |
| **`#4`** | 过平滑单调“播音机”合成 | `4.06` | **`4.38`**（反被捧成 **`#1`**） | `#4` |

② 16 kHz `VGGish-FAD` 对 8 kHz 以上失聪且小样本正偏，须用 `fadtk` CLAP/EnCodec 与 $\mathrm{FAD}_\infty$；③ 跨模型说话人相似度只采纳 `SIM-o`（见 §15.3.3）；④ **音频大模型裁判存在严重的文本劫持与位置偏置**：想象一段录音里说话人咬牙切齿地怒吼“我真是太开心了！”，只看字面文字会判为喜悦，听声音才知是愤怒——`E15-07` 与文献实证（[VoiceJudge](https://arxiv.org/html/2612.18832v1)、DEAF `2603.18048`、AudioJudge `2507.12705`、ParaPairAudioBench 与 LALM-as-a-Judge，详见文末文献 14 与 [`HB-06 §1B`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）录得高达 **`84.0%`** 被文字劫持，且成对评测仅仅把 A/B 播放顺序互换就有 **`52.0%`** 当场反判，因此必须双序互换复评并锚定人工抽检。

**红线三：严格区分 `streaming`、`strictly causal` 与实测实时**。分块流式模型常含未来前瞻帧，非零前瞻严格因果；流式 RTF 主账本归口[第 1 章 §1.4.1 式 (1-6)–(1-7)](01_problem-definition.md#sec-1-4-1)，验收现场须固定为帧移归一化实时率与算法延迟核查式：

#### 核心式 1：流式评测帧移归一化 RTF 与前瞻算法延迟口径（回引第 1 章式 `(1-6)`，`E15-09`）

先按新增帧移 $D_{\mathrm{hop}}$（而非滑窗总长 $D_{\mathrm{win}}$）核算实时因子与倍速：

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{compute}}}{D_{\mathrm{hop}}}, \qquad \mathrm{RTFx}_{\mathrm{hop}} = \frac{1}{\mathrm{RTF}_{\mathrm{hop}}}
$$

> **符号速译**：$T_{\mathrm{compute}}$ 为单步有效计算耗时（`ms`），$D_{\mathrm{hop}}$ 为每次前进的新增音频帧移时长（`ms`），持续实时要求 $\mathrm{RTF}_{\mathrm{hop}} \le 1$。

再核算算法成帧延迟下界（括号里的 `+1` 表示哪怕零前瞻 $L_{\mathrm{la}}=0$，也必须先等当前这一块语音攒齐才可开算）：

$$
L_{\mathrm{algo}} = D_{\mathrm{hop}}\,(1 + L_{\mathrm{la}})
\tag{15-1}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $T_{\mathrm{compute}}$ | 输入 | 指定硬件与并发路数 $C$ 下的单步前向有效耗时 | 实标量，单位 `ms`（或 `s`），$> 0$ |
| $D_{\mathrm{hop}}$ | 输入 | 每次推理前进的新增音频帧移时长（非滑窗总长 $D_{\mathrm{win}}$） | 实标量，单位 `ms`，$> 0$ |
| $L_{\mathrm{la}}$ | 调控 | 模型依赖的未来前瞻帧数（严格因果须满足 $L_{\mathrm{la}} = 0$） | 非负整数，典型 $0 \sim 4$ 帧 |
| $\mathrm{RTF}_{\mathrm{hop}},\ \mathrm{RTFx}_{\mathrm{hop}}$ | 输出·目标 | 真实帧移实时因子与实时吞吐倍率 | 无量纲；可持续实时须 $\mathrm{RTF}_{\mathrm{hop}} \le 1$ |
| $L_{\mathrm{algo}}$ | 输出·目标 | 当前块采集（`1` 帧）加未来前瞻（$L_{\mathrm{la}}$ 帧）构成的算法延迟下界 | 实标量，单位 `ms`，至少为 $D_{\mathrm{hop}}$ |

> **30 秒代入验算（`E15-09`）**：某 75% 重叠滑窗模型帧移 $D_{\mathrm{hop}} = 80\ \mathrm{ms}$、窗长 $D_{\mathrm{win}} = 320\ \mathrm{ms}$、前瞻 $L_{\mathrm{la}} = 2$ 帧，6 路并发单步耗时 $T_{\mathrm{compute}} = 91.0\ \mathrm{ms}$。代入得真实 $\mathrm{RTF}_{\mathrm{hop}} = 91.0 / 80.0 = \mathbf{1.1375} > 1$：每秒包含 $1000/80 = 12.5$ 块，每块净欠 $91 - 80 = 11\ \mathrm{ms}$，每秒净增队列积压 $12.5 \times 11 = \mathbf{+137.5\ \mathrm{ms/s}}$（每分钟滞后 `8.25 s`），算法延迟 $L_{\mathrm{algo}} = 80 \times (1 + 2) = \mathbf{240\ \mathrm{ms}}$（非严格因果）；误除窗长 `320 ms` 会把负载虚压 4 倍成 `0.2844`。对照 Meta **T-Mimi**（`2601.20094`）80 ms 零前瞻块仅耗 `4.4 ms`，真实 $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.055}$。

> **失效边界**：任何仅报 `RTF < 1` 而隐去帧移 $D_{\mathrm{hop}}$、前瞻 $L_{\mathrm{la}}$、硬件 SKU 或并发路数 $C$ 的流式指标均无法复现线上实时性。

**红线四：伪影探针强制放行**。降噪、量化与低码率编解码不得只凭 WER 放行。Geng 等人（`arXiv:2609.26823v2`）以 FP16 为基线测得 Qwen2-Audio 6-bit 量化在 FLEURS 翻译上仅差 `-0.13 chrF`（95% 区间包含零），而 RAVDESS 情感识别从 `70.12%` 跌至 `66.41%`（降 **`3.71 pp`**，95% 区间 `[-6.05, -1.37] pp`，$p = 0.0148$）；7-bit 则分别仅差 `-0.05 chrF` 与 `-1.17 pp`。T-Mimi（`2601.20094`）也提示位宽对比须锁定相同训练阶段（收敛态全精度/混合精度 PESQ `3.21 / 3.16` 不可与 50k 步 8-bit/4-bit `2.74 / 2.32` 混比）。

声调语言上线前须同步核查基频 $f_0$ 轨迹（`2604.07467`）、4–8 kHz 高频擦音与副语言线索。建议读者按“先参考、再反例”两步试听第 14 章 4 段对照 WAV（试听前请调低音量）：
- **探针一（声码器高频金属蜂鸣）**：先听 [FP32 干净参考](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav)，再点 [声码器全 INT4 金属蜂鸣](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav)，紧盯长元音段骤然冒出的金属嗡鸣；
- **探针二（编码器 4–7 kHz 齿擦音糊化）**：先听 [编码器 W4A8 安全档](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav)，再点 [编码器 W4A4 擦音糊化](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav)，留意普通话清齿擦音与字尾气声是否糊成粗糙沙噪。

---

<a name="sec-15-3"></a>

## 15.3 客观指标数学内核、WER 归一化陷阱与相似度失真剖析

<a name="sec-15-3-1"></a>

### 15.3.1 最小编辑距离 WER / CER / MER 与多说话人 cpWER / tcpWER

机器转写哪怕只在开头漏掉一个词，逐位比对就会令后半句全盘错位。最小编辑距离（Levenshtein Distance）用动态规划寻找把参考序列改写为假设序列的最少原子操作数（替换 $N_S$、删除 $N_D$、插入 $N_I$），再除以参考长度 $N$ 得到可跨句比较的错误率。

#### 核心式 2：最小编辑距离动态规划、长度守恒律与 WER / CER / MER（`E15-01`、`E15-03`）

第一步用动态规划逐格求最少编辑步数 $D(i, j)$，三个分支依次对应**左上（匹配或替换）**、**正上（删除漏识）**与**正左（插入多识）**：

$$
D(i, j) = \min\begin{cases}
D(i-1, j-1) + \mathbb{I}[r_i \neq h_j] & \text{(diag: match / sub)}, \\
D(i-1, j) + 1 & \text{(up: del)}, \\
D(i, j-1) + 1 & \text{(left: ins)}.
\end{cases}
$$

> **符号速译**：$D(i, j)$ 为前 $i$ 个参考单元改写为前 $j$ 个假设单元的最少步数（边界 $D(i,0)=i,\ D(0,j)=j$），示性函数 $\mathbb{I}[r_i \neq h_j]$ 在单元不同时取 `1`、相同时取 `0`。三个分支依次对应：**左上 `diag`（一致加 0 或替换加 1）**、**正上 `up`（漏识参考词 $r_i$，删除加 1）**与**正左 `left`（多识假设词 $h_j$，插入加 1）**。

第二步沿最优路径回溯统计四类操作数，满足两条长度守恒律并定义错误率：

$$
N_C + N_S + N_D = N, \qquad N_C + N_S + N_I = M, \qquad \mathrm{WER} = \frac{N_S + N_D + N_I}{N}
\tag{15-2, 15-3, 15-4}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $R = (r_1,\dots,r_N),\ H = (h_1,\dots,h_M)$ | 输入 | 人工参考与模型假设的切分单元序列（词/字符/中字英词） | 长度分别为 $N \ge 1$ 与 $M \ge 0$ |
| $N_C,\ N_S,\ N_D,\ N_I$ | 状态 | 回溯路径上的正确匹配数、替换数、删除数（漏识）与插入数（多识） | 非负整数，满足两条长度守恒律 |
| $\mathrm{WER}$ / $\mathrm{CER}$ / $\mathrm{MER}$ | 输出·目标 | 词错率、字错率与中英混合错误率（越低越好） | 非负实数，**无 100% 上限** |

> **30 秒代入验算与极小 4×4 填格表**：先看极小 3 词填格回溯——参考 `["we", "train", "fast"]` 对假设 `["we", "serve", "fast"]`，边界为 `0, 1, 2, 3`，逐格取三方向最小值，加粗最优路径 `0 → 0 → 1 → 1` 一眼锁定 1 处替换（总编辑距离 `1`）：

| `Ref \ Hyp` | `ε`（空） | `we` | `serve` | `fast` |
|---|---:|---:|---:|---:|
| **`ε`（空）** | **`0`** | `1` | `2` | `3` |
| **`we`** | `1` | **`0`**（匹配） | `1` | `2` |
| **`train`** | `2` | `1` | **`1`**（替换） | `2` |
| **`fast`** | `3` | `2` | `2` | **`1`**（匹配） |

再看 6 词例：参考 `["turn", "on", "living", "room", "warm", "lights"]` 对假设 `["turn", "off", "living", "warm", "white", "lights"]`：$N_C=4$，`on→off`（$N_S=1$），漏 `room`（$N_D=1$），多 `white`（$N_I=1$），守恒 $4+1+1=6=N$，得 $\mathrm{WER} = 3/6 = \mathbf{50.00\%}$。把 $N = N_C + N_S + N_D$ 代入 $\mathrm{WER} - 1 = \frac{N_S+N_D+N_I-(N_C+N_S+N_D)}{N} = \frac{N_I - N_C}{N}$，看清**突破 100% 当且仅当 $N_I > N_C$**（2 词参考后静音幻觉插 8 词得 `400%`，`E15-01`）。汉语切单字算 **CER**（`2/7 = 28.57%`）；中英混说按“汉字逐字 + 英文数字按词”算 **MER**。

> **WER 差异显著性三句话法则**：① **禁用逐句 $t$ 检验**：语料级微平均 WER 是“总错词 ÷ 总词数”的词数加权比率，且短长句权重悬殊、大量零错句呈严重偏态，常规 $t$ 检验直接失效；② **改用 Paired Bootstrap 配对自助法**：把两套系统在同一批测试句上绑定，有放回重抽 10,000 轮词数加权 $\Delta\mathrm{WER}^{(b)}$，95% 区间不含 `0`（或改进概率 $\mathrm{POI} \ge 0.95$）才算真领先；③ **长会议用 MAPSSWE**：在两套系统共同对齐的正确词边界切段做配对检验（完整公式与 4 句重抽演练见下方折叠卡）。

<details data-pdf-mode="open-compact"><summary>推导证明与统计检验：平局回溯规则、Bootstrap 配对自助法公式与 MAPSSWE</summary>

- **（1）回溯平局规则**：上述 4×4 填格表的总最小编辑步数唯一（`1`），但遇到平局时回溯路径未必唯一，评测脚本须固定平局优先级。

- **（2）为何 ASR 显著性不可用逐句 $t$ 检验？** 两套 ASR 微平均 WER 相差 `0.2～0.4 pp` 时，每句话词数 $N_u$ 悬殊（3 词短句与 40 词长句权重不同），语料级微平均是“总错词 ÷ 总词数”的比率而非逐句简单均值，且大量全对句子使误差呈严重零膨胀偏态，常规逐句 $t$ 检验失效。
- **（3）Bisani & Ney 配对自助法（Paired Bootstrap）公式与 4 句算例**：设测试集共 $U$ 句，第 $u$ 句词数为 $N_u$，系统 A、B 的错词数分别为 $E_{A,u}, E_{B,u}$。第 $b$ 轮从 $U$ 句中有放回随机抽取 $U$ 句组成多重集 $\mathcal{U}_b$，重算词数加权微平均差与改进概率 $\mathrm{POI}$：

$$
\Delta\mathrm{WER}^{(b)} = \frac{\sum_{u \in \mathcal{U}_b} E_{A,u}}{\sum_{u \in \mathcal{U}_b} N_u} - \frac{\sum_{u \in \mathcal{U}_b} E_{B,u}}{\sum_{u \in \mathcal{U}_b} N_u}, \qquad
\mathrm{POI} = \frac{1}{B}\sum_{b=1}^{B} \mathbb{I}\!\left[\Delta\mathrm{WER}^{(b)} < 0\right]
$$

下表用 4 句微型测试集演示单轮有放回重抽样（假设该轮抽中 `[句1, 句1, 句3, 句4]`，句 1 被抽两次、句 2 未抽中）：

| 重抽样本槽位 | 抽中句号 | 句词数 $N_u$ | 系统 A 错词 $E_{A,u}$ | 系统 B 错词 $E_{B,u}$ |
|---|---|---:|---:|---:|
| 槽位 1 | 句 1（原 `N=5, A=0, B=1`） | `5` | `0` | `1` |
| 槽位 2 | 句 1（有放回再次抽中） | `5` | `0` | `1` |
| 槽位 3 | 句 3（原 `N=8, A=1, B=1`） | `8` | `1` | `1` |
| 槽位 4 | 句 4（原 `N=7, A=0, B=1`） | `7` | `0` | `1` |
| **本轮重抽汇总** | 4 句合计 | **`25`** | **`1`（`4.0%`）** | **`4`（`16.0%`）** |

本轮词数加权差 $\Delta\mathrm{WER}^{(b)} = 4.0\% - 16.0\% = \mathbf{-12.0\ \mathrm{pp}} < 0$（A 胜）。重复 $B = 10{,}000$ 轮后把全部 $\Delta\mathrm{WER}^{(b)}$ 从小到大排队，掐头去尾各砍 `2.5%` 便可框出 95% 置信区间（不含 0 即显著）；$\mathrm{POI} \ge 0.95$ 表明 A 稳定优于 B。

- **（4）MAPSSWE（配对句段词错检验，Matched-Pair Sentence-Segment Word Error）**：NIST `sclite` 在两套系统共同对齐正确的词边界处把长录音切成独立短段，再对各段错词差 $E_{A,k} - E_{B,k}$ 做配对显著性检验，适合按整场会议评测的长音频。

</details>

> **失效边界**：单报语料级微平均 WER 会掩盖静音循环插入与归一化偏移；须按语种锁死 WER/CER/MER 并同步列 $N_S/N_D/N_I$ 与逐句中位数。

在多人会议转写中，聚类输出的说话人编号（`spk_0`, `spk_1`）与真实身份（`spk_A`, `spk_B`）无固定顺序。MeetEval 采用**拼接最小置换词错率（cpWER）**；若进一步约束对齐词的时间戳偏差不超过容差窗 $\Delta_{\mathrm{tol}}$（回引第 4 章式 `(4-15)`；超出容差即禁止对齐，记为删加插），则得**时间约束最小置换词错率（tcpWER）**：

#### 核心式 3：多说话人会议最小置换 cpWER 与时间约束 tcpWER（`E15-04`）

$$
\mathrm{cpWER} = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} |R_s|}, \qquad
\mathrm{tcpWER}(\Delta_{\mathrm{tol}}) = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}_{\Delta_{\mathrm{tol}}}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} |R_s|}
\tag{15-5}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $K$ | 输入 | 参考与假设通道数较大者（不足者以空串补齐） | 正整数，会议场景常见 $2 \sim 15$ |
| $R_s,\ H_{\pi(s)}$ | 输入 | 第 $s$ 位真实说话人与被映射到其上的第 $\pi(s)$ 条预测拼接序列 | 词序列，总参考词数 $\sum_s \lvert R_s\rvert$ |
| $\pi \in \mathfrak{S}_K$ | 调控 | $\mathfrak{S}_K$ 为全部 $K!$ 种说话人一一配对方案集合，由匈牙利算法 $O(K^3)$ 求解 | 无需穷举 $K!$ 次 |
| $\Delta_{\mathrm{tol}}$ | 调控 | `tcpWER` 允许参考词与预测词时间重合的容差窗（CHiME-8 取 `5 s`） | 非负实数，`s`；$\Delta_{\mathrm{tol}}\to\infty$ 退化为 `cpWER` |
| $\mathrm{cpWER},\ \mathrm{tcpWER}$ | 输出·目标 | 置换不变与时间约束多说话人词错率 | 非负实数，越低越好 |

> **30 秒 $3\times 3$ 代价矩阵表（`E15-04`，3 人 25 词会议）**：模型把 `spk_A` 与 `spk_B` 轨道互换且在 `spk_A` 错认 1 词（`faster→lower`）。下表列出两两轨道编辑距离：

| 真实轨道（词数） | 预测 `spk_0` | 预测 `spk_1` | 预测 `spk_2` |
|---|---:|---:|---:|
| **`spk_A`（10 词）** | `9`（原对角） | **`1`**（最优配对） | `9` |
| **`spk_B`（10 词）** | **`0`**（最优配对） | `9`（原对角） | `9` |
| **`spk_C`（5 词）** | `9` | `9` | **`0`**（原对角/最优） |

原对角直算错词和为 $9+9+0 = 18$（`72.00%`）；匈牙利最优配对 `(A→1, B→0, C→2)` 错词和仅 $1+0+0 = 1$，精确复原 $\mathrm{cpWER} = 1/25 = \mathbf{4.00\%}$。若某词在 1 s 说出却延迟至 25 s 吐出，`tcpWER`（$\Delta_{\mathrm{tol}}=5\ \mathrm{s}$）记为 1 删 + 1 插。

> **失效边界**：需单独剥离日志切分误差时，应加报允许语段自由归轨的 **ORC-WER（最优参考组合词错率）**；跨多秒延迟吐字时须以 `tcpWER` 替代 `cpWER`。

<a name="sec-15-3-2"></a>

### 15.3.2 Whisper 文本归一化器的五大实证陷阱与 Sim-12 互动核验

Hugging Face Open ASR Leaderboard 默认在计算 WER 前调用 Whisper 英文归一化器统一大小写、标点、拼写与数字，常引发五大偏差：① **ITN（逆文本归一化，如把口语 `"five hundred dollars"` 转为书面 `"$500"`）数字货币掩盖**；② **标点断句失明**（典型银行转账业务事故：用户原话是 `"不要，转五百"`，模型却断成 `"不要转，五百"`——一笔该转的钱直接被拒，可 Whisper 归一化器把所有逗号一抹，两句都变成 `"不要转五百"`，评测脚本竟然打出 **`0.00%`** 假满分！）；③ **英文空格正则粘连中英混说汉字**；④ **单边归一化错配**（仅改假设句漏改参考句）；⑤ **静音循环插入拉爆微平均**。

下表列出 `E15-02` 的 5 条英语句对（规范后 33 词，仅第 5 句 `Boston → Austin` 为 1 处真错，真值 WER 为 $1/33 = 3.03\%$）：

| 陷阱类别 | 人工参考原文（Ref） | 模型输出假设（Hyp） | 语义是否真错 |
|---|---|---|---|
| **1. 货币与年份** | `Please transfer $500 before twenty twenty six.` | `Please transfer five hundred dollars before 2026.` | 否（仅格式差异） |
| **2. 缩略与连字符** | `We don't have thirty-five tickets left!` | `We do not have thirty five tickets left` | 否（仅展开缩写） |
| **3. 英美拼写** | `The colour of the centre was recognised.` | `the color of the center was recognized` | 否（仅地域拼写） |
| **4. 百分号与千分位** | `Growth reached 15% with 1,200 users.` | `growth reached fifteen percent with 1200 users` | 否（仅数字符号） |
| **5. 唯一真错地名** | `Book a flight to Boston tomorrow.` | `Book a flight to Austin tomorrow.` | **是（1/33 词真错）** |

![图65 Whisper 文本归一化器五大陷阱与中英混读 MER 偏差实测](../figures/fig65_ch13_wer_normalizer_bias.png)

**三问读懂图 65**：① **按从左到右四柱扫视左图 `(a)`**：柱 1（原始未归一化 `62.50%`）与柱 2（基础去标点小写 `44.12%`）把格式差异全算错词；柱 3（双边同步 Whisper 规则 `3.03%`）还原出 `1/33` 真错；柱 4（仅归一化假设句的单边错配 **`71.88%`**）反而炸出 `+68.84 pp` 幽灵误差（Earnings22、SPGISpeech 等真实语料上开关归一化仍常差 `2～4 pp`）。② **右图 `(b)` 中英混说为何不能用空格 WER 或纯字符 CER？** 下表直接拆解 `"请打开 Whisper 模型"` 错认成 `"请打开 WavLM 模型"` 的切分差异：

| 评测口径 | 切分出的参考单元列表（分母） | 错配数 / 分母 | 错误率 | 偏差诊断 |
|---|---|---:|---:|---|
| **空格 WER** | `["请打开", "Whisper", "模型"]`（`3`） | `1 / 3` | `33.33%` | 无空格汉字粘成整词，分母虚小 |
| **纯字符 CER** | `["请","打","开","W","h","i","s","p","e","r","模","型"]`（`12`） | `6 / 12` | `50.00%` | 错 1 个英文词被按字母重复罚 6 次 |
| **标准 MER** | `["请","打","开","Whisper","模","型"]`（`6`） | `1 / 6` | **`16.67%`** | 汉字按字、英文按词，准确反映 1/6 错 |

③ **工程落地如何防错？** 合格归一化器 $\mathcal{N}$ 满足**幂等性** $\mathcal{N}(\mathcal{N}(x))=\mathcal{N}(x)$（洗两遍和洗一遍结果完全一致），但有损不可逆（洗完后猜不回原本写的是 `"$500"` 还是 `"five hundred dollars"`）；评审报告须锁死双边同一脚本，并同时披露原始与归一化两套读数。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim12_wer_cer_mer_diff.html?embed=1" data-sim-title="Sim-12 真核实验室：中英混说 WER / CER / MER 归一化陷阱真编辑距离 Diff">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-12 真核实验室——中英混说 WER / CER / MER 归一化陷阱与动态规划对齐
      <span class="sim-embed-sub">按需加载 · 内置中英混说、数字货币、英美拼写与标点口癖 4 组偏差预设、6 枚幂等归一化开关及单边归一化错配反例开关（sw_asymmetric），实时对比归一化前后误差骤降并逐格高亮 Levenshtein 对齐路径</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim12_wer_cer_mer_diff.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Sim-12 三步反例剧本（亲手制造并修复 `+68 pp` 幽灵 WER）**：① 展开上方 Sim-12，选择“数字货币 / 中英混说”预设，观察同步开启 6 枚幂等归一化开关后误差骤降至真值；② 勾选底部反例开关 **`关键反例（陷阱 #4）：单边归一化（sw_asymmetric）`**（仅洗模型转写 Hyp、参考真值 Ref 保持原样），亲眼看到绿色的真对齐瞬间变红、假 WER 凭空暴涨；③ 关闭该开关恢复双边同步，并用下方 Levenshtein 高亮格逐词核对替换/删除/插入路径。
>
> **独立全屏版**：[微模拟器 Sim-12：WER / CER / MER 归一化陷阱真编辑距离实验室](../assets/readme/lab/sim12_wer_cer_mer_diff.html)（零安装离线运行）。

<a name="sec-15-3-3"></a>

### 15.3.3 `SIM-o` 与 `SIM-r` 的超球面染色偏置与排名反转

评测零样本语音克隆时，说话人验证编码器（如 WavLM-Large TDNN）把语音映为单位超球面上的向量，用余弦相似度度量音色接近度。在脑海里想象两根垂直箭头：**正北（$\mathbf{u}_s$）代表真实说话人音色，正东（$\mathbf{c}$）代表编解码器特有的“电子味”染色**。若把参考提示音也送进待测编解码器重建一遍再算相似度（`SIM-r`），参考箭头被一起向东掰弯；即便生成语音的真实音色已流失大半，两段音频仅靠共同朝东的染色分量就能刷出虚高点积，导致有损编解码器反超高保真系统。

#### 核心式 4：超球面正交子空间建模与 `SIM-o` / `SIM-r` 染色偏置（`E15-06`）

先在三维互相垂直的单位方向（真实音色 $\mathbf{u}_s$、内容韵律 $\mathbf{v}_1$、编解码染色 $\mathbf{c}$）上构造单位化向量——因三轴互相正交，分母直接由勾股定理开根号保证向量模长为 1：

$$
\mathbf{e}_{\mathrm{resyn}} = \frac{\alpha \mathbf{u}_s + \beta_{\mathrm{col}} \mathbf{c}}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathbf{e}_{\mathrm{gen}} = \frac{\gamma \mathbf{u}_s + \eta \mathbf{v}_1 + \beta_{\mathrm{col}} \mathbf{c}}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
$$

> **符号速译**：$\mathbf{e}_{\mathrm{resyn}}$ 与 $\mathbf{e}_{\mathrm{gen}}$ 分别为重建提示音与生成语音的单位声纹向量，$\alpha, \gamma$ 为真实音色权重，$\eta$ 为新句内容权重，$\beta_{\mathrm{col}}$ 为编解码染色强度。

做点积时，正交轴的交叉项（$\mathbf{u}_s^\top\mathbf{c} = \mathbf{u}_s^\top\mathbf{v}_1 = \mathbf{v}_1^\top\mathbf{c} = 0$）全部消去，只剩同轴分量相乘，写出 `SIM-o` 与 `SIM-r`：

$$
\mathrm{SIM\text{-}o} = \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{ref}} = \frac{\gamma}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathrm{SIM\text{-}r} = \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{resyn}} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
\tag{15-6, 15-7}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{u}_s,\ \mathbf{v}_1,\ \mathbf{c}$ | 状态 | 互相正交的单位方向：真实说话人、新句内容韵律与编解码器染色 | 超球面单位向量，$\mathbf{e}_{\mathrm{ref}} = \mathbf{u}_s$ |
| $\alpha,\ \gamma$ | 调控 | 重建提示音与生成句保留的真实说话人分量权重 | 实标量 $> 0$ |
| $\eta,\ \beta_{\mathrm{col}}$ | 调控 | 内容差异权重与编解码器染色强度（显式下标区别于 $\beta_{\mathrm{DPO}}$ 与实力参数 $\beta_i$） | $\eta > 0,\ \beta_{\mathrm{col}} \ge 0$ |
| $\mathrm{SIM\text{-}o},\ \mathrm{SIM\text{-}r}$ | 输出·目标 | 对比原始提示音与对比重建提示音的余弦相似度，偏置 $\Delta_{\mathrm{SIM}} = \mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o}$ | $[-1, 1]$，跨模型只采纳 `SIM-o` |

> **30 秒 A vs B 参数与分子分母对照表（排名反转实算）**：

| 编解码器 | 参数 $(\alpha,\ \gamma,\ \eta,\ \beta_{\mathrm{col}})$ | 共同染色项 $\beta_{\mathrm{col}}^2$ | `SIM-o`（分子 / 分母） | `SIM-r`（分子 / 分母） | 排序结论 |
|---|---|---:|---|---|---|
| **高保真 A** | `(0.96, 0.80, 0.55, 0.08)` | `0.0064` | `0.80 / 0.9741` = **`0.8213`** | `0.7744 / 0.9384` = `0.8252` | `SIM-o` 真冠军 |
| **强染色 B** | `(0.70, 0.65, 0.50, 0.72)` | **`0.5184`** | `0.65 / 1.0913` = `0.5956` | `0.9734 / 1.0959` ≈ **`0.8883`** | 靠染色虚高反超 `+0.063` |

在 64 维含噪实验 `E15-06`（A 取 $\beta_{\mathrm{col}}=0.10$，B 取 $\beta_{\mathrm{col}}=0.68$）中，B 的理论偏置达 `+0.2617`，实测 A 得 `0.7867 / 0.7911`，B 得 `0.6019 / 0.8609`，精准复现排名反转。

<details data-pdf-mode="open-compact"><summary>推导证明：通分有理化证明 SIM-r 系统性正偏与真实音色归零退化</summary>

1. **三行通分与初中平方差有理化**：记公共分母 $D = \sqrt{\alpha^2+\beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2+\eta^2+\beta_{\mathrm{col}}^2}$，通分并重组分子：
   $$
   \begin{aligned}
   \Delta_{\mathrm{SIM}} = \mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o}
   &= \frac{\alpha\gamma + \beta_{\mathrm{col}}^2 - \gamma\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}}{D}
   = \frac{\beta_{\mathrm{col}}^2 - \gamma\!\left(\sqrt{\alpha^2+\beta_{\mathrm{col}}^2} - \alpha\right)}{D}
   \end{aligned}
   $$
   对括号项用平方差公式 $(a-b)(a+b)=a^2-b^2$ 分子分母同乘 $\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}+\alpha$：
   $$
   \sqrt{\alpha^2+\beta_{\mathrm{col}}^2} - \alpha = \frac{(\alpha^2+\beta_{\mathrm{col}}^2) - \alpha^2}{\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}+\alpha} = \frac{\beta_{\mathrm{col}}^2}{\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}+\alpha}
   $$
   代回并提公因式 $\beta_{\mathrm{col}}^2$，得到分子精确表达式：
   $$
   \beta_{\mathrm{col}}^2\!\left(1 - \frac{\gamma}{\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}+\alpha}\right)
   $$
2. **零染色退化极限**：当编解码器完全无染色（$\beta_{\mathrm{col}}\to 0$）时，$\Delta_{\mathrm{SIM}} = 0$，两指标精确重合。
3. **非零染色必然正偏**：只要满足自然能量界 $\gamma < \alpha + \sqrt{\alpha^2+\beta_{\mathrm{col}}^2}$ 且 $\beta_{\mathrm{col}} > 0$，括号项恒正，`SIM-r` 必然系统性高于 `SIM-o`。
4. **真实音色归零的极端失效**：当 $\alpha,\gamma\to 0$ 时，$\mathrm{SIM\text{-}o}\to 0$，但 $\mathrm{SIM\text{-}r}\to \beta_{\mathrm{col}}/\sqrt{\eta^2+\beta_{\mathrm{col}}^2}$；取 $\beta_{\mathrm{col}}=0.68, \eta=0.55$ 时，毫无目标音色的音频在 `SIM-r` 上仍高达 **`0.778`**。

</details>

> **失效边界**：跨模型与跨编解码器对比一律以原始参考 `SIM-o` 为准，`SIM-r` 仅限同编解码器内部消融。此外，[跨语种音色保持评测](https://arxiv.org/html/2612.14337v2) 在中英双语 EMIME 上证明，切换同一说话人的源语或目标语参照音也会改写相似度排序，跨语种评测须同时报告与听者偏好、与目标语参照评分的一致比例。

![图 15-SVG SIM-o 与 SIM-r 超球面染色反超几何对比](../figures/svg/svg_ch15_sim_sphere_bias.svg)

**三问读懂图 15-SVG**：① **左栏球面截面上，$\mathbf{e}_{\mathrm{ref}}$ 与 $\mathbf{e}_{\mathrm{resyn}}$ 为何分叉？** 左栏为球面截面示意（$\mathbf{v}_1$ 正交于纸面）：重建把沿 $\mathbf{u}_s$ 的原始参考拉向染色轴 $\mathbf{c}$，偏转随 $\beta_{\mathrm{col}}$ 增大。② **有损编解码器 B 如何反超？** B 的生成向量远离 $\mathbf{u}_s$（`SIM-o` 仅 `0.596` 落后 A 的 `0.821`），却与 $\mathbf{e}_{\mathrm{resyn}}$ 夹角骤缩，使 `SIM-r` 飙至 `0.888` 反超 A（`0.825`）。③ **右栏“音频评测红线 #2”守住什么？** 真实音色归零时两条向量塌向 $\mathbf{c}$，`SIM-o` 归零预警而 `SIM-r` 仍虚高至 `0.78`，跨模型须以 `SIM-o` 为准。

![图66 音频评测三大红线：跨面板 MOS 漂移、UTMOS 过优化秩反转（7 点 vs. 8 点）与 SIM-r 染色反转](../figures/fig66_ch13_proxy_vs_human_mos.png)

**三问读懂图 66**：① **左图 `(a)` 如何量化红线一？** 同一音频在弱/强面板绝对 MOS 为 `3.818` 与 `2.989`（虚差 `+0.83`），同面板配对 `CMOS` 稳健测得 `+1.345 ± 0.091`。② **中图 `(b)` 如何呈现 7 点与第 8 点秩反转？** 中图直接绘出 `E15-15` 的 7 个常规系统（`UTMOS` $\rho_7=+0.86$、`TTSDS2` $\rho_7=+1.00$）及红星第 8 点 `OverSmooth-Monotone`（真人 `MOS=4.06`，`UTMOS=4.38` 反超真人最高 `4.18`）；红影标出 `>4.0` Top-4 过平滑反转区，加第 8 点后 `UTMOS` 全集跌至 $\rho_8=+0.76$ 且 Top-4 坍塌至 $\rho=-1.00$，而多维 `TTSDS2` 仍保持 $\rho_8=+0.98$。③ **右图 `(c)` 印证了什么？** `SIM-o` 下 A（`0.7867`）胜 B（`0.6019`），改测 `SIM-r` 后 B 借 `+0.26` 染色偏置跳至 `0.8609` 反超 A（`0.7911`）。

<a name="sec-15-3-4"></a>

### 15.3.4 全栈客观评测指标速查总览与重复通过率 $\mathrm{pass}^k$

除编辑距离与声纹相似度外，音频与全模态评测体系还涵盖信号级、无参考感知、分布同步与实时智能体四大指标族（下表提供初学者体感刻度尺，概率分布详推见 §15.7 与附录 C §23.3）：

| 指标族 | 代表指标与方向 | 初学者体感刻度尺 | 适用场景与主要局限 |
|---|---|---|---|
| **全参考信号级** | SI-SDR（$\uparrow$）、PESQ-WB（$\uparrow$）、STOI（$\uparrow$）、ViSQOL v3（$\uparrow$） | `PESQ` 满 4.64 / `3.2` 清晰 / `2.3` 电话损；`STOI > 0.90` 可懂；`SI-SDR > 20 dB` 透明 | 编解码重构与降噪；生成式相位重写导致原始 SI-SDR 失效，PESQ 限 16 kHz |
| **无参考感知打分** | UTMOS/v2、DNSMOS P.835、NISQA、SCOREQ（无参考语音质量打分）、Audiobox-Aesthetics（均 $\uparrow$） | `UTMOS > 4.1` 进入高分反转警戒区；`Audiobox` 四轴 `1～10` 分（`>7.5` 偏优） | 合成语音、音效与音乐初筛；高保真区须配真人盲听 |
| **分布与同步指标** | `fadtk` $\mathrm{FAD}_\infty$（$\downarrow$）、KLD（KL 散度分布差，$\downarrow$）、CLAP（图文音语义匹配，$\uparrow$）、TTSDS2（$\uparrow$）、DeSync（音画错位秒数，$\downarrow$） | `DeSync < 0.4 s` 音画紧锁；`TTSDS2` 文献跨轴均 $\rho=0.67$；$\mathrm{FAD}_\infty$ 须查拟合区间 | 音频与音乐生成逼真度、图文匹配与音画同步；CLAP 缺事件顺序感知 |
| **全双工与智能体** | TOR（抢话接管率）/ FIR（误打断率，均 $\downarrow$）、止语延迟（$\downarrow$）、TS（切轮成功率）/ PF（流畅度，均 $\uparrow$）、$\mathrm{pass}^k$（$\uparrow$） | 单次 `0.8` 时 4 次全通仅 `0.4096`；须同时报告 p50 与 p95/p99 尾延迟 | 实时对话与工具调用语音智能体；区分独立完整通话与同通话话轮 |

按 [$\tau$-bench 原始定义](https://arxiv.org/html/2406.12045v1)，同一任务独立完整执行 $k$ 次且全部成功才记通过。若单任务每次独立通话成功概率固定为 $p$，则连乘得重复可靠性公式：

$$
\mathrm{pass}^k = p^k
\tag{15-8}
$$

式中 $p \in [0, 1]$ 为单次独立通话成功率，$k \in \mathbb{N}^+$ 为连续独立试验次数，$\mathrm{pass}^k \in [0, 1]$ 为 $k$ 次全通概率。对 $N$ 个等权任务须先逐任务乘方再平均，即 $N^{-1}\sum_{i=1}^N p_i^k$，不可先求均值再乘方：两任务成功率 `1` 与 `0` 时真实 $\mathrm{pass}^4 = 1/2$，先平均再乘方会误算为 `1/16`。教学算例 `E15-08` 在固定概率 $p = 0.796$ 下得 $\mathrm{pass}^4 = 0.4015$、$\mathrm{pass}^8 = 0.1612$。

---

<a name="sec-15-4"></a>

## 15.4 榜单取证示范与 2026-12 七赛道前沿支柱切片

动态榜单与商业 API 价目每季度都会变动，正文不堆砌数十行长表，而是先手把手解剖 **1 张 Open ASR 榜单**掌握取证方法，再用 4–5 行代表支柱切片覆盖其余赛道并纳入 2026 年底新基准。完整 7 组 SOTA 明细表、88 项基准全谱与已停服 API 历史归档统一维护在课程站 [**全景生态看板（ecosystem.html）**](../site/ecosystem.html)、[**`HB-06`**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与 [`2026-12.json`](../reports/snapshots/2026-12.json)。

<a name="sec-15-4-1"></a>

### 15.4.1 榜单取证示范（矩阵 1）：拆解 Open ASR 经典 8 集 vs. 2026 `URGENT24` 9 集

HF Open ASR Leaderboard 存在三套不可混排的套件版本：**经典 8 集**（`arXiv:2510.06961`，单卡 A100）、**2026-06 去 TED-LIUM 7 集**（[`Qwen3-ASR-1.7B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) 所报 `5.59%` 归属该 7 集，不纳入 8 集或 9 集），以及 **2026-12 v1.18.0 修订 9 集**（含 `URGENT24` 强噪与 2 个私有集，单卡 H200 测速仅合并 7 个公开集）。此外，[IBM 表 6](https://arxiv.org/html/2609.20104v1) 的 `13,715×` 系单卡 H100 批量 128 第一阶段检查点，不可直接等同于 H200 公开集测速。下表浓缩 5 行代表支柱（完整含 `Canary-Qwen-2.5B` 8 集 `5.63%` 与 `Nemotron-3.5-Transcribe-30B-A4B` 9 集 `6.13%` 见 [`ecosystem.html`](../site/ecosystem.html)）：

| 现役 ASR 支柱（规模） | 经典 8 集 $\downarrow$ | 2026 9 集 $\downarrow$ | `URGENT24` $\downarrow$ | RTFx $\uparrow$（标明硬件） | 商用许可与定位 |
|---|---:|---:|---:|---:|---|
| **Cohere Transcribe 2**（2.0B / Nano） | N/A | **4.97** / 5.77 | **6.77** / 9.82 | H200 8,718 / **20,472** | Apache-2.0；2026 抗噪前沿 |
| **Qwen3-ASR-1.7B**（AuT+LLM） | N/A | 6.15 | 9.93 | H200 836 | Apache-2.0；30 语 + 22 中文方言 |
| **Granite 5.0 TurboCTC**（470M） | N/A | 7.41（EN-v1） | 11.79 | H100 13,715 / H200 21,435 | Apache-2.0；非自回归超快吞吐 |
| **Parakeet-TDT-0.6B**（v2 / v3） | 6.05 / 6.32 | N/A / 6.95 | N/A / 11.50 | A100 3,386 / H200 v3 14,320 | CC-BY-4.0；经典 8 集速度前沿 |
| **Whisper-large-v3**（1.55B 基线） | 7.44 | 8.24 | 13.73 | A100 145.51 / H200 471 | MIT；99 语跨版本锚定基线 |

**四步读懂这张表**：① 先看跨版基线：`Whisper-large-v3` 从 8 集 `7.44%` 变为 9 集 `8.24%`（差 `+0.80 pp`），切分与噪声共同变动，跨列不能直接相减；② 盯紧 `N/A`：缺同口径测值的模型只能在有共同读数的列内对比（如 9 集内比 Cohere、Qwen3 与 Whisper）；③ 核对硬件与批量：A100 8 集下 `Canary-Qwen-2.5B`（`5.63%`, `418.28×`）与 `Parakeet v2`（`6.05%`, `3,386.02×`）构成 6 款模型的经典前沿；④ 中文转写须另看独立同口径集：`Qwen3-ASR` 表 3（AISHELL-2 `2.71%`、SpeechIO `2.88%`）与中文 4 集标杆 **`FireRedASR2S`**（均 CER `2.89%`，`2603.10420`）。商业现役云端转写 API 以 OpenAI `gpt-transcribe`、`gemini-transcribe-1 / live-1`、`Voxtral Transcribe 3.1` 与 ElevenLabs `Scribe v3` 为代表，已排期退市的旧接口另见快照历史归档。

### 15.4.2–15.4.3 语音生成支柱切片：零样本 TTS（矩阵 2）与神经编解码器（矩阵 3）

洁净英/中朗读在 `Seed-TTS-Eval` 上已低于真人真值（EN `2.14%` / ZH `1.26%`），现代验收须绑定 `CV3-Eval`（多语与方言）、`EmergentTTS-Eval`、`InstructTTSEval`、`TTSDS2` 与独立真人盲听榜 **`Artificial Analysis Voice Arena 2026-12`**。截至 `2026-12-25`，该盲测榜商业前列为 `Qwen-Audio-3.1-TTS`（约 `1365 Elo`，Elo 为成对盲测相对实力分，详见 §15.7.1，高出 100 分约对应 64% 胜率，#1）、`Mistral Voxtral Mini TTS 3.1`（#4）与 `Fish Audio S3 Pro`（#5）；其 Elo 独立拟合，不可与 `TTS-Arena-V2` 或 `Seed-TTS-Eval` 混排。

神经编解码器评测则须锁死 LibriSpeech `test-clean`、码率与 80 ms 严格因果边界。[MOSS 表 2](https://arxiv.org/pdf/2602.10934#page=8) 同表测得 16 级 `MOSS` 与 `Qwen-12Hz` 英文 PESQ-WB 分别为 `3.41` 与 `3.19`；另须留意 `Distill-NeuCodec` 的 `0.003` 仅为 42M 编码 RTF，`TaDiCodec` `87.5 bps` 为文本感知扩散配置。下表精选 5 行开源商用支柱（完整双表见 [`ecosystem.html`](../site/ecosystem.html) 与 [`HB-06 §2.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：

| 领域与代表支柱 | 核心路线 / 帧率 | 核心同口径指标 | 延迟或码率语境 | 许可核验要点 |
|---|---|---|---|---|
| **Qwen3-TTS-12Hz-1.7B**（TTS） | 12.5 Hz 双轨 AR | Seed EN **`1.24%`** / ZH `0.77%` | 首包 `101 ms`（3/6 路 `195/333 ms`） | Apache-2.0（`2601.15621`） |
| **TTS · CosyVoice 3（1.5B / 0.5B）** | LLM + CFM + DiffRO | Seed EN `1.45%` / ZH **`0.71%`** / Hard **`5.66%`** | `SIM-o` `0.695 / 0.775` | 开源 0.5B Apache-2.0；论文 1.5B RL 闭源 |
| **Codec · MOSS-Audio-Tokenizer** | 严格因果 80 ms | `test-clean` PESQ **`3.41`** / STOI **`0.96`** | `12.5 Hz` / `2.00 kbps`，`SIM 0.95` | Apache-2.0（`2602.10934`） |
| **Codec · Qwen-TTS-Tokenizer-12Hz** | 严格因果 80 ms | 自报 PESQ `3.21` / UTMOS `4.16` | `12.5 Hz` / `2.20 kbps`，`SIM 0.95` | Apache-2.0（`XY-Tokenizer` 亦确认 Apache-2.0） |
| **Codec · Mimi（16 / 8 / 6 层）** | 严格因果 80 ms | PESQ `2.88 / 2.25 / 1.99`，STOI `0.94 / 0.91 / 0.89` | `12.5 Hz` / `2.20 · 1.10 · 0.83 kbps` | CC-BY-4.0；8 层取 Llasa 表 1（SAC 表 1 记 `2.26`） |

> **2026-12 许可与生命周期边界**：`Fish Audio S2-Pro` 采用 **Fish Audio Research License（零免费商用额度）**，与采用 FACL（合并年营收 `< 500k USD`、禁托管服务）的 `Drama 3` 严格区分；`XY-Tokenizer` 虽缺 GitHub 根目录 `LICENSE` 文件，但官方 README 与 HF 模型卡明确声明 **Apache-2.0**；Hume `Octave TTS` 已停服，`tts-1 / gpt-4o-mini-tts` 已排期退市，选型应直接采用上表现役方案。

### 15.4.4–15.4.5 音频理解、全双工与智能体支柱切片（矩阵 4 与矩阵 5）

现代音频理解与实时对话评测已不再局限于单一短句问答：复核 `MMAU` 须同步记录评分器版本、覆盖率与已评正确率（缺键跳过与空串计分母差异见 [`HB-06 §1B.1`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）；**`URO-Bench`**（`arXiv:2502.17810`，发表于 **EMNLP 2025 Findings**，非 ACL）须分轨报告 Basic 与 Pro（各 20 套集）。

面向 2026 年底的前沿盲区，工程验收可按业务场景对号入座六组新一代基准：
- **做深度语音逻辑与抗文本捷径**：选 **`SpeechR`**（语音深度推理）与 **`AcousticBench`**（NeurIPS 2026，细粒度声学感知与抗文本捷径）；
- **测通用音频表征与大语言模型对齐**：选 **`XARES-LLM`**；
- **测主动开口、插话与实时流式交互**：选 **`ProactiveAudioBench / ProVoice-Bench`**，并对照独立真人盲测榜 **`Artificial Analysis Speech Agent Arena`**；
- **做出海东南亚多语种与低资源口音**：选 **`SEA-SpeechBench`**。

全双工与工具调用方面，[Full-Duplex-Bench v3](https://arxiv.org/html/2604.04847v1)（真实不流畅口语多步工具）、[$\tau^3$-Voice](https://github.com/sierra-research/tau2-bench/tree/d92229001ad574251e4696545abcae1e74c3edaf/web/leaderboard/public/submissions)（须锁定用户模拟器版本 `v1.0` vs `v1.1`）、[VoiceAgentBench](https://arxiv.org/html/2510.07978v1)（`Qwen2.5-Omni-7B` 单工具选对率 `99.75%` 而填参仅 `1.25%`，跨三类任务填参均值 `0.51%`）与 [Cekura Bench](https://arxiv.org/html/2612.12131v1)（按来电语句节点触发干扰并三次全通核验实参）共同揭示了“能选工具却填错参数”的工程短板。下表给出 5 行核心支柱切片（完整双矩阵见 [`ecosystem.html`](../site/ecosystem.html)）：

| 代表系统（属性） | 音频推理（MMAU / MMAR / VoiceBench） | 全双工 / 工具调用核心指标 | 同口径条件与合规要点 |
|---|---|---|---|
| **Qwen3.5-Omni-Plus**（闭源） | **`82.2`** / `80.0` / **`93.1`** | Daily-Omni `84.68`（1,175 有效题） | 混合注意力 MoE；MMSU `82.8` |
| **Gemini 3.1 Pro**（闭源） | `81.1` / **`83.7`** / `88.9` | MMAU-Pro **`72.2`**；WorldSense **`65.5`** | 深度声学推理闭源上限 |
| **Qwen3-Omni-30B-A3B**（开源） | Inst `77.5` / Think **`66.4`** / **`88.8`** | 另有 `Fun-Audio-Chat` MMAU `77.9` | Apache-2.0 开源双锚点（`Qwen2.5-3B` 为 NC） |
| **GPT-Realtime / gemini-4-live** | — | FDB-v3 `0.600` (`6.89 s`, 误打断 `13.5%`) / $\tau$-Voice v2 `79.6%` | `gemini-4-live` 首包 `0.39 s`；另有现役 `gpt-live-1.2` |
| **Ava Zero / 级联基线** | — | $\tau^3$-Voice **`91.0%`**（v1.1）vs LiveKit 级联 `31.2%`（v1.0） | FDB-v3 `Whisper+GPT-4o+TTS` 仅 `0.450`（误打断 `33.0%`） |

### 15.4.6–15.4.7 三模态音视频、音效音乐与跨任务帕累托全景（矩阵 6 与矩阵 7）

三模态音视频评测须严格区分 `Video-MME` 的 `w/ audio`、`w/o sub` 与 `w/ sub`，长音频按时长梯队分别选用 [AudioMarathon](https://arxiv.org/abs/2510.07293)（90～300 s）、`BLAB`（`2505.03054`）、`VoiceGiraffe`（`2605.27976`，均长 `55.2 min` 小时级录音理解）与多轮口语记忆 `Audio MultiChallenge`（`2512.14865`）。音效、音乐与分离增强赛道须警惕生成式相位重写导致原始 SI-SDR 失效（改用 `SAJ` 与 `MUSHRA`），以及 `Bo8` 多采样预算不可与单次采样混比。下表仅收录 2026-12 现役支柱方案（`Sora 2 / Pro` 已于 `2026-09-24` 停服，`lyria-realtime-exp` 已于 `2026-12-15` 停服并由 `Lyria 4` 替代，完整双矩阵见 [`ecosystem.html`](../site/ecosystem.html)）：

| 赛道与权威基准 | 代表支柱模型 | 核心同口径指标 | 关键许可与评测边界 |
|---|---|---|---|
| **三模态音视频**（WorldSense / Daily-Omni） | `Qwen3.5-Omni-Plus` / `MiniCPM-o 4.5`（9B） | Daily-Omni `84.68` / **`80.2`**；Video-MME `83.7` / `84.7`(Short) | `MiniCPM-o 4.5` 端侧 9B 标杆；`Qwen3-Omni` Think/Inst 分别 `69.7/70.5` |
| **V2A 视频拟音**（VGGSound） | `MMAudio-L` / `HunyuanVideo-Foley` | `DeSync 0.442 s` / `PQ`（制作质量）`6.12` | `MMAudio` 权重非商（见 §15.5 台账 `L06`）；`Hunyuan` 含欧英韩地域禁令（见 §15.5 台账 `L18`） |
| **全曲音乐生成**（WildSongBench） | `ACE-Step 1.5` / `YuE2 (Bo8)` / `Lyria 4` | `PQ 8.35`（`<2 s/首`）/ `SongBench 6.96` | **`ACE-Step 1.5` 纯 MIT**；`YuE2 (Bo8)` 为 8 抽择优；`DiffRhythm 2` 内嵌非商依赖（见 §15.5 台账 `L27`） |
| **分离与通用增强**（URGENT 2026） | `Meta SAM Audio` / `MossFormer2` / `UniPASE` | `SAJ`（分离质量裁判）`3.12–4.49` / `24.1 dB` / URGENT 第一 | `SAM Audio` 门控 SAM 协议；生成式分离禁用原始 SI-SDR |
| **防伪与生物声学**（ASVspoof 5 / BEANS-Next） | `ASVspoof 5`（32 攻击）/ `BEANS-Next`（45 任务） | `minDCF / a-DCF`（检测代价）/ `EER`（等错误率） | 淘汰 `ASVspoof 2019` 静音偏置旧集；`LTX-2.5` 免费商用限合并年营收 `<10M USD` |

![图67 2026-12 跨任务 SOTA 帕累托前沿全景图（四图统一越右上越优）](../figures/fig67_ch13_sota_pareto_2026_12.png)

**三问读懂图 67（四图统一右上更优，留意反序坐标轴）**：

1. **上排 `(a)` 与 `(b)` 的开源前沿在哪里？** `(a)` 横轴 WER 反序向右递减（越右越准），在严格同口径 A100 经典 8 集六款模型中，仅 `Canary-Qwen-2.5B` 与 `Parakeet-TDT-0.6B v2` 构成帕累托前沿（`Qwen3-ASR` 缺同口径 8 集数据不混排）；`(b)` 双轴正向递增，开源 `Qwen3-Omni-30B-A3B-Thinking`（`VoiceBench 88.8`）与 `Instruct`（`MMAU 77.5`）紧追闭源顶峰 `Qwen3.5-Omni-Plus` 与 `Gemini 3.1 Pro`。
2. **左下 `(c)` 反序刻度警示与低于星标真人参考的含义**：`(c)` 横纵两轴均为**反向刻度**（越靠右、越靠上代表中英错率越低，避免按习惯把右上角误读成错率更高）；`Qwen3-TTS-12Hz-1.7B` 与 `CosyVoice 3` 中英转写错率均已低于真人朗读，这仅说明清晰度饱和，自然度与音色仍须靠 `CV3-Eval`、`TTSDS2` 与盲听判定。
3. **右下 `(d)` 反序码率轴读图要点**：横轴码率同样**反向向右递减**（越右越省码率），`Mimi` 三档点源出不同论文，跨编解码器对比须先锁死重建协议（同表高分支柱 `MOSS-Audio-Tokenizer` 见上表）。

> **七项已饱和基线速查（仅作健全性自检，勿作核心 SOTA 唯一依据）**：`LibriSpeech test-clean`（`<1.5%` → 换 `URGENT24`/FLEURS）、`LJSpeech`（单人过小 → 换 `Emilia-YODAS`/`CV3-Eval`）、`ESC-50`（`>97%` → 换 `FSD50K`/`MMAU-Pro`）、`VoiceBank+DEMAND`（2 说话人 → 换 `URGENT 2026`）、`ASVspoof 2019 LA`（静音偏置 → 换 `ASVspoof 5`）、`MSD`（无波形 → 换 `MTG-Jamendo`/`SongDescriber`）、`SUPERB v1` 与洁净 `Seed-TTS-Eval`（已超真人 → 换 `Dynamic-SUPERB-2`/`EmergentTTS`/`TTSDS2`）。

---

<a name="sec-15-5"></a>

## 15.5 开源四层许可证合规审计与生产雷区

<a name="sec-15-5-1"></a>

### 15.5.1 四层一票否决风险模型与商用语音栈拒签演练

纯文本软件看仓库根目录 `LICENSE` 即可判断商用边界，但在语音与全模态系统中，同一模型叠压着四道彼此独立的法律边界：**L1 代码许可 × L2 模型权重许可 × L3 训练数据遗传许可 × L4 内嵌第三方依赖与框架锁定许可**。打个生活比喻：**买了一台允许商用的 MIT 烤面包机（L1 代码），但烤出来的面包用的是写明“禁止商用”的 NC 面粉（L3 非商训练语料），再配上一枚只能给指定超市用的包装盒（L4 限框依赖）——这只面包照样不准摆上商用货架**。只要任意组件的任意一层触发阻断，整条流水线在替换前均无法合法商用。

#### 核心式 5：多组件四层开源许可最严一票否决风险模型（`E15-10`、`E15-11`）

$$
R_{\mathrm{sys}} = \max_{m \in \{1,\dots,M\}} \; \max_{l \in \{\mathrm{code},\,\mathrm{weight},\,\mathrm{data},\,\mathrm{dep}\}} r_{m,l}(\mathcal{P})
\tag{15-9}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $m \in \{1,\dots,M\}$ | 输入 | 整条生产流水线包含的第 $m$ 个软件、模型或语料组件 | 正整数索引 |
| $l \in \{\mathrm{code},\mathrm{weight},\mathrm{data},\mathrm{dep}\}$ | 输入 | 代码、权重、训练数据遗传、第三方依赖与框架四层审计维度 | 4 元离散集合 |
| $\mathcal{P}$ | 调控 | 目标部署策略（商用/学术、云端/端侧、年营收、运行框架、纯 OSI 要求） | 策略参数元组 |
| $r_{m,l}(\mathcal{P})$ | 状态 | 单组件单层合规判定，遵循 **Fail-Closed（遇未知默认阻断，缺许可即拒签）**原则 | $\{0:\mathrm{PASS},\; 1:\mathrm{WARN},\; 2:\mathrm{BLOCK}\}$ |
| $R_{\mathrm{sys}}$ | 输出·目标 | 整套系统的最终发布风控结论（任意一格为 `2` 即全栈拒签） | $\{0, 1, 2\}$ |

> **30 秒组件 × 4 层扫雷矩阵表（Pipecat 商用客服栈拒签与解封）**：哪怕 L1 代码全绿，只要任意一格出现 `2`，式 `(15-9)` 取最大值即触发整栈拒签；换掉雷区组件后全格归 `0` 放行：

| 方案与组件 | L1 代码 | L2 权重 | L3 数据 | L4 依赖/框架 | 组件结论 |
|---|---|---|---|---|---|
| **原栈：`F5-TTS`** | `0`（MIT） | **`2`（NC）** | **`2`（Emilia NC）** | `0` | **`2 (BLOCK)`** |
| **原栈：`LiveKit Turn-Det`** | `0`（Apache） | **`2`（限框）** | `0` | **`2`（仅 LiveKit）** | **`2 (BLOCK)`** |
| **替换：`Qwen3-TTS-12Hz`** | `0`（Apache） | `0`（Apache） | `0`（洁净） | `0` | **`0 (PASS)`** |
| **替换：`smart-turn-v3 + silero`** | `0`（BSD/MIT） | `0`（开放） | `0`（洁净） | `0`（不限框） | **`0 (PASS)`** |

原栈取最大值 $R_{\mathrm{sys}} = \max\{0, 2, 2, 0\} = \mathbf{2\ (BLOCK)}$；替换后四层全零，$R_{\mathrm{sys}} = \mathbf{0\ (PASS)}$。

> **失效边界**：$r_{m,l}$ 随部署策略 $\mathcal{P}$ 动态变化——年营收跨过千万美元或从云端迁往端侧时，原本 `WARN` 的组件会直接翻为 `BLOCK`（见 `E15-11`）；凡缺根 `LICENSE` 或上游语料未核实的组件（`L14`）须默认判 `BLOCK`。阅读下表前先统一四个法律词白话：**著佐权（copyleft）**指传染性开源条款，要求衍生发布物沿用同协议公开源码；**OSI** 指开放源代码促进会，界定无附加禁令的标准开源许可；**AUP** 指可接受使用政策，在许可外另附用途禁令清单；**门控（gated）**指下载前须登记账号或同意条款，用于合规追踪，不等同于禁止商用。

将四层排查固化为可直接贴入工程立项评审单的 **《四层合规选型红线决策表》**：

| 审计层级 | 核心审查动作 | 典型红线触发案例（2026-12 核验） | 洁净商用替代动作 |
|---|---|---|---|
| **L1 代码层** | 核查根目录 `LICENSE`、二级脚本与是否含强传染开源义务 | `unsloth Studio`（AGPL-3.0）、`Seed-VC`（GPL-3.0，`L23`）、`TEN-VAD`（非 OSI 禁端侧与反竞业，`L08`）、无根许可评测仓（`L14`） | 换纯 Apache-2.0/MIT 代码库；端侧 VAD 换 `silero-vad`（MIT）或 `FireRedVAD`（Apache-2.0） |
| **L2 权重层** | 逐个 checkpoint 查 HF Model Card，切莫以同仓大模型推小模型 | `Qwen2.5-Omni-3B`（NC vs 7B）、`Voxtral-4B-TTS`（NC）、`Fish S2-Pro`（Research License 零免费商用 vs `Drama 3` FACL `<500k USD`）、`DiariZen` 2026 权重（NC，`L28`） | 换全权重 Apache-2.0/CC-BY-4.0 型号（`Qwen3-Omni`、`Qwen3-TTS`、`CosyVoice 3`、`pyannote 3.1/community-1`） |
| **L3 数据遗传层** | 追查论文数据表与上游 VAE 预训练语料，防非商用分片传染 | `F5-TTS / Spark-TTS / X-Codec 2.0 / LLaSE-G1`（原版 `Emilia` NC，`L05`）、`ThinkSound / AudioX`（`WavCaps` BBC NC，`L19`）、带噪 `LibriMix`（`WHAM!` NC） | 仅采隔离清洗的 `Emilia-YODAS`（CC-BY-4.0）路线（如 `NeuCodec`）或全合规公开语料模型 |
| **L4 依赖与门槛层** | 扫描 `requirements.txt` 隐藏模型、营收/MAU/地域上限与法规 | `LivePortrait`（内嵌 `InsightFace` NC，`L11`）、`DiffRhythm 2`（默认 `MuQ-MuLan-large` NC，`L27`）、`LTX-2.5`（合并年营收 `<10M USD`，`L10`）、`MiniMax-Music3`（`<20M USD`，`L26`）、`HunyuanVideo-Foley`（禁欧英韩，`L18`） | 替换非商插件（如 MediaPipe）；在 CI 写入营收/区域阈值策略；核验 CA SB 1000 与 EU AI Act Art. 50 标识义务（`L29`） |

<a name="sec-15-5-2"></a>

### 15.5.2 三项易误判的合规案例、268 仓全量审计分布与生态台账切片

> **三项易被误判为非商用的合规核验案例（经一手模型卡确认商用洁净，详见 [`HB-06 §3.2`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）**
>
> - **1. `NVIDIA Streaming Sortformer v2 / v2.1` 与 `Canary-Qwen-2.5B`**：`v2` 与 `Canary-Qwen-2.5B` 为 **`CC-BY-4.0`**，`v2.1` 为 **`NVIDIA Open Model License`**；仅早期离线 `v1` 为 CC-BY-NC-4.0。
> - **2. `pyannote 3.1 / community-1` 与 `Kyutai Pocket-TTS`**：分别为 **`MIT`** 与 **`CC-BY-4.0`**；HF 门控与 `HF_TOKEN` 鉴权用于合规追踪，**不等同于非商用**。
> - **3. `Emilia-YODAS`（`2501.15907`，114k+ h）与 `XY-Tokenizer`**：隔离清洗后的 `Emilia-YODAS` 为 **`CC-BY-4.0`**；`XY-Tokenizer` 虽无 GitHub 根 `LICENSE` 文件，官方 README 与 HF 模型卡已明确声明 **`Apache-2.0`**（企业留存日期快照即可）。

工程法务实务还须区分三类常被混淆的条款：**`GPL-3.0`** 允许商用，但在对外分发二进制客户端或衍生权重时触发同协议开源义务；**`AGPL-3.0`** 将开源义务延伸至网络 SaaS 服务；而 **`NC`（非商用）** 直接禁止商业化变现，即便自身代码全量开源亦无法合规。全书完整 `L01–L29` 逐仓法律台账统一维护于 [`ecosystem.html`](../site/ecosystem.html)、[`HB-06 §3.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与快照 [`2026-12.json`](../reports/snapshots/2026-12.json)，正文嵌入动态前 5 条切片供离线自洽核查：

<!-- ECOSYSTEM_SLICE: ch15 max=5 -->

![图68 开源音频栈四层许可合规风险矩阵与 268 仓审计分布](../figures/fig68_ch13_license_4layer_risk.png)

**三问读懂图 68**：① **左图 `(a)` 如何展示一票否决？** 前 4 行（`Qwen3-Omni`、`Gemma 4`、`PersonaPlex-7B`、`Pipecat`）四层全绿；后 6 行各在单/双层阻断：`Qwen2.5-Omni-3B` 命中 L2 权重研究 NC、`F5-TTS` 命中 L2+L3、`LiveKit Turn-Det` 命中 L2 限框、`TEN-VAD` 命中 L1+L2、`LivePortrait` 命中 L4、`LTX-2/2.5`（`<10M USD` 门槛）超限命中 L2。② **右图 `(b)` 的 268 仓全量审计分布如何分层？** 全书锁定的 **`268` 个上游仓库**分为 **`201` 个默认拉取仓**（197 宽松 + 4 弱著佐权）与 **`67` 个显式授权隔离仓**（65 非商 + 2 强著佐权 `unsloth Studio / Seed-VC`）。③ **自动化核验结果？** `E15-10` 拦截 8 组中 5 组，`E15-11` 演示 `LTX-2/2.5` 由 `3M USD` 的 `WARN` 在 `25M USD` 翻为 `BLOCK`。

---

<a name="sec-15-6"></a>

## 15.6 硬约束帕累托选型树与四大真实工程场景验收

<a name="sec-15-6-1"></a>

### 15.6.1 两步选型法：硬约束闸门 → 多目标帕累托前沿

用“精度 40% + 延迟 30% + 成本 30%”做主观加权打分，会让致命短板被其他高分掩盖（例如 6.5 GiB 模型在 3 GiB 手机直接闪退，或非商用权重在法务环节被拒签）。规范选型必须严格拆成先后两步：**第一步硬约束一票否决过滤出可行集 $\mathcal{F}$，第二步在 $\mathcal{F}$ 中逐维比较，划掉在全部目标上都不如某个对手且至少一维更差的被支配方案，保留非支配帕累托前沿 $\mathcal{P}^*$**。

#### 核心式 6：硬约束可行域门禁与多目标分量支配帕累托前沿（`E15-12`、`E15-13`）

任何上下限硬约束移项后都可统一写成 $g_r(x) \le 0$（例如内存上限 $M(x) \le 3.0\ \mathrm{GiB}$ 移项得 $M(x) - 3.0 \le 0$）。在全部目标均化为“越小越好”后，先精确定义**方案 $x$ 严格支配方案 $y$**（记作 $x \prec y$）：$x$ 在每一项指标上都不输给 $y$，且至少在一项上严格更优：

$$
x \prec y \;\Longleftrightarrow\; \bigl(\forall k \in \{1,\dots,K\},\; f_k(x) \le f_k(y)\bigr) \;\land\; \bigl(\exists k_0,\; f_{k_0}(x) < f_{k_0}(y)\bigr)
$$

> **符号速译**：$x \prec y$ 表示方案 $x$ 全面压制方案 $y$（因此 $y$ 可直接淘汰），$f_k(\cdot)$ 为第 $k$ 项极小化目标（越大越好的指标如 $\mathrm{RTFx}$ 取负号）。

先过全部 $R$ 条硬约束得到可行集 $\mathcal{F}$，再删去所有被支配方案，留下帕累托前沿 $\mathcal{P}^*$：

$$
\mathcal{F} = \bigl\{\,x \in \mathcal{C} \;\big|\; g_r(x) \le 0,\ r = 1, \dots, R\,\bigr\}, \qquad
\mathcal{P}^* = \mathrm{NonDominated}\!\left(\mathcal{F},\, \mathbf{f}\right)
\tag{15-10}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathcal{C},\ \mathcal{F}$ | 输入 / 状态 | 全部候选方案集合，与通过全部 $R$ 条硬约束后的可行集合 | 有限离散集合，$\mathcal{F} \subseteq \mathcal{C}$ |
| $g_r(x) \le 0$ | 调控 | 第 $r$ 条不可妥协的硬约束红线（移项统一为非正不等式） | 标量不等式；任一不满足直接淘汰 |
| $\mathbf{f}(x) = (f_1,\dots,f_K)$ | 状态 | 优化目标向量（统一转极小化，越大越好项取负号如 $-\mathrm{RTFx}$） | $\mathbb{R}^K$，$k = 1,\dots,K$ |
| $\mathcal{P}^*$ | 输出·目标 | 非支配帕累托前沿：剔除所有存在对手 $x \prec y$ 的劣势方案后所留集合 | $\mathcal{P}^* \subseteq \mathcal{F}$，无量纲尺度漂移 |

> **30 秒 4 候选淘汰对照表（会议转写演练）**：硬约束为本地私有化 + 商用合规 + 8 集 WER $\le 7.5\%$，目标为最小 WER + 最大 RTFx：

| 候选方案 | 硬约束门禁核查 | 8 集 WER（$\downarrow$） | RTFx（$\uparrow$） | 最终判定 |
|---|---|---:|---:|---|
| **`GPT-4o-Transcribe`** | 违背本地私有化 | `5.80%` | `500×` | **第 1 步门禁淘汰** |
| **`Qwen3-ASR-1.7B`** | 缺同口径 8 集读数 | 待测 | 待测 | **隔离入 `pending`** |
| **`Whisper-large-v3`** | 通过门禁 | `7.44%` | `145.51×` | **被 `Parakeet v2` 严格支配淘汰** |
| **`Parakeet-TDT-0.6B v2`** | 通过门禁 | **`6.05%`** | **`3,386.02×`** | **胜出进入前沿 $\mathcal{P}^*$** |

<details data-pdf-mode="open-compact"><summary>理论性质：正尺度不变性、非凸凹槽盲区示意与缺失值隔离</summary>

- **（1）正尺度不变性**：将任一目标乘正常数 $c_k > 0$（如毫秒换秒），不改变分量大小关系，帕累托前沿 $\mathcal{P}^*$ 严格不变；线性加权排名则会随量纲翻转。
- **（2）非凸前沿完整性（为何线性加权漏掉凹槽折中点）**：在二维极小化平面上（越左下越好），把 3 个互不支配点排成向右上凹进的折线——A `(1, 9)`、凹槽折中点 C `(6, 6)`、B `(9, 1)`（三点互不支配，且 $6 + 6 = 12 > 10$，严格落在连线 AB 右上方内凹处）。对任意正权线性加权 $S(x) = w_1 f_1 + w_2 f_2$（$w_1, w_2 > 0,\ w_1 + w_2 = 1$），有 $\min(S(A), S(B)) = \min(1 + 8w_2,\ 9 - 8w_2) \le 5 < 6 = S(C)$：负斜率直线从左下方往右上平移时，无论怎么调权重斜率，直线永远先撞到外凸顶点 A 或 B，绝无可能先切到凹在连线 AB 右上方的折中点 C：

    ```text
      f2 (延迟 ↓)
       9 |  * A(1,9)
       8 |    \
       7 |      \
       6 |        \   * C(6,6)  <-- 凹槽内有效折中点：在 AB 连线右上方，A/B 均不能支配 C
       5 |          \           <-- 任意正权直线从左下推过来，必先撞到 A 或 B（min ≤ 5 < 6）
       4 |            \
       3 |              \
       2 |                \
       1 |                  * B(9,1)
         +-------------------------> f1 (错误率 ↓)
            1         6     9
    ```

    因此，逐维支配比较可无遗漏找回全部非凸帕累托点。

- **（3）缺失值隔离（`None → pending`）**：候选缺少同口径硬约束或目标读数时，既不放行也不填乐观估值，隔离进待测队列避免未测项误夺前沿。

</details>

> **失效边界**：帕累托前沿输出的是“无明显短板的最优折中集合”而非唯一单点，最终拍板仍须结合团队运维人力与盈亏平衡月呼量；同时，若遗漏关键业务维度（如 48 kHz 原生采样率），对应优势方案可能在低维投影下被误判为受支配。

![图129 语音与全模态开源系统选型决策树（硬约束过滤 → Yes/No 分支拍板）](../figures/fig129_concept_selection_decision_tree.png)

**三问读懂图 129**：① **顶栏深灰门禁扮演什么角色？** 先用四层许可、时延、显存与预算红线一票否决不可行候选，绝不带病进入架构对比。② **左侧实时全双工（`TTFA < 350 ms`）怎样分叉？** 端侧内存 `< 8 GiB` 落入 `Gemma 3n/4 Edge` 或 `MiniCPM-o + Mimi`；云端则按月呼量是否超过 `30 万分` 分流至自建 `vLLM-Omni` 全双工栈或托管实时 API。③ **右侧离线/单任务叶节点如何落位？** 流式 TTS 先过 Apache/MIT 商用闸门落入 `CosyVoice 3 / Qwen3-TTS + AudioSeal`，转写与日志则落入 `Qwen3-ASR / Parakeet-TDT / Whisper + pyannote` 私有化栈。

<a name="sec-15-6-2"></a>

### 15.6.2 四大真实工程场景验收与 2026-12 成本锚点

下表摘取 `2026-12-25` 快照在 5 分钟 10 轮标准通话下的四档现役架构成本锚点（单位均为 `USD/分`，完整账本与 $O(K^2)$ 复利推导见[第 10 章 §10.4](10_voice-agent-engineering.md#sec-10-4)及 [`2026-12.json`](../reports/snapshots/2026-12.json)；Hume 家族已于 `2026-11-13` 停服，历史报价见快照归档）：

| 成本梯队（2026-12 现役锚点） | 代表方案与单分钟成本（USD/分） | 选型关键边界 |
|---|---|---|
| **级联语音栈** | 廉价 WebRTC `0.016～0.020`；标准 SIP/PSTN `0.035～0.046` | 串行延迟高；用户打断预合成浪费再增 `15%～35%` |
| **按量原生 S2S** | `Meta Muse Realtime` `0.020`；`gemini-4-live` 滑窗 `~0.029` / 未压 `0.0423`；`Nova 2.5 Sonic` `0.025～0.042` | `gemini-live-1` 新增 `95%` 隐式缓存；无缓存长通话须开滑窗压缩 |
| **高阶全双工商用 API** | `gpt-live-1.2` 语音 `0.050` / 音视频 `0.070`（待机 `0.020` + 后端 token）；`Grok Voice 3.0` `0.080`；`gemini-live-duplex-1` `0.090 / 0.105` | 报价前须逐项核验模型版本、缓存命中率、后端 LLM 计费与适用日期 |
| **自建 GPU 集群（H100）** | `vLLM-Omni` FP8 算力 `0.0033～0.0048`（含传输约 `0.006`）；`PersonaPlex-7B` `0.033～0.042` | 按速算式 `月固定成本 ÷ 每分钟单价差`（含 `15k USD/月` MLOps 与双卡 HA 底噪），约 `34.7 万～111.9 万分/月` 盈亏平衡 |

结合图 129、[`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md) 与求解器 `E15-12`、`E15-13`，四大真实场景的门禁淘汰与帕累托胜出栈对照如下：

| 场景（对应实验） | 不可妥协硬约束 | 闸门淘汰 / 被支配项 | 帕累托前沿胜出栈 $\mathcal{P}^*$ | 不可省略验收动作 |
|---|---|---|---|---|
| **A. 低延迟商业客服**（`E15-12` S1） | 商用合规、TTFA $\le 400\ \mathrm{ms}$、成本 $\le 0.08\ \mathrm{USD}$/分、任务 $\ge 70\%$ | 淘汰失缓高价 API、PSTN 级联、NC `Freeze-Omni` | **`gemini-4-live`** / **`gpt-live-1.1`** / **自建 FP8 `vLLM-Omni`** | FDB v3 + $\tau^3$-Voice + JSON 校验 + 双声道裁判 |
| **B. 离线手机端侧**（`E15-12` S2） | 商用合规、纯离线、内存 $\le 3.0\ \mathrm{GiB}$、单块 $\le 100\ \mathrm{ms}$ | 淘汰云端、6.5 GiB `MiniCPM-o 4.5`、NC `Qwen2.5-3B` | **`Sherpa(Parakeet+Kokoro)`** / **`Gemma 3n E2B`** / **`Gemma 4 Edge INT4`** | 手机热节流压测 + `T-Mimi` 末层 FP32 核查 |
| **C. 商用多语配音 TTS**（`E15-13` S3） | 商用洁净（零 Emilia NC）、EN $\le 2.20\%$、ZH $\le 1.30\%$ | 淘汰 NC `F5-TTS`/`Voxtral-4B-TTS`、`CosyVoice 2`；48 kHz 候选三维受支配 | **`Qwen3-TTS-12Hz-1.7B`**（101 ms）/ **`CosyVoice 3`**（ZH 0.71%, Hard 5.66%） | 同面板 CMOS + `SIM-o` + 水印与 GB 45438-2025 核验 |
| **D. 企业会议转写**（`E15-13` S4） | 本地私有、合规、8 集 WER $\le 7.50\%$ | 排除云端与非商项；`Qwen3-ASR` 缺同口径待测，`Whisper` 被支配 | **`Canary-Qwen-2.5B`** / **`Parakeet-TDT v2`**（配 `pyannote` MIT） | 同条件测速 + `cpWER / tcpWER` + 中英 `MER` |

<a name="sec-15-6-3"></a>

### 15.6.3 六类系统上线前最小必测清单

| 待交付系统类型 | 最小必跑基准栈（2026-12 标准） | 核心客观与自动指标 | 不可省略的人类与合规验收 |
|---|---|---|---|
| **ASR 语音识别** | Open ASR（9 集含 `URGENT24`）+ FLEURS + CHiME-8 + 中文 4 集 | 原始/归一化双套 WER/CER/MER、`cpWER/tcpWER`、RTFx | 金融/医疗 ITN 抽检 + 静音循环核查 |
| **零样本 / 表现力 TTS** | Seed-TTS-Eval + `CV3-Eval` + EmergentTTS + InstructTTSEval + TTSDS2 | WER/CER、**`SIM-o`**、TTSDS2、Audiobox（CE/PQ） | 同面板盲听 **CMOS** + 四层许可 + 水印合规 |
| **音频理解推理 LALM** | MMAU-Pro + MMAR + SpeechR + AcousticBench + XARES-LLM + HalluAudio + DEAF | 多跳准确率、幻觉 F1、DEAF 声学忠实度 | 纯文本消融 + 量化情感与声调探针 |
| **实时全双工 Agent** | FDB v2/v3 + $\tau^3$-Voice + ProactiveAudioBench / ProVoice-Bench + Cekura | TOR、p50/p95 延迟、TS/PF、$\mathrm{pass}^k$ | 双声道互换裁判 + Speech Agent Arena 盲测 |
| **全模态与长音频** | WorldSense + Daily-Omni + Video-MME + VoiceGiraffe + Audio MultiChallenge + SEA-SpeechBench | 模态消融准确率、多轮记忆通过率、长音频检索 | 显式标明 `w/ audio` 禁用 `w/ sub` 混比 |
| **音乐 / 拟音 / 增强 / 防伪** | AudioCaps + WildSongBench + URGENT 2026 + ASVspoof 5 + BEANS-Next | `fadtk` $\mathrm{FAD}_\infty$、DeSync、SAJ、EER / min-tDCF | **MUSHRA**（含隐藏参考与低通锚点）+ 许可审查 |

> **工程路线（Track B）收官 → Layer-2 毕业工坊 [`HB-07`](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)**：学完第 15 章即具备 Track B 所需的评测与选型方法，可进入 `HB-07` 将全双工编排、数据清洗、`vLLM-Omni` 量化服务、四层许可闸门与后训练串联为端到端实战系统。

---

<a name="sec-15-7"></a>

## 15.7 [★★ 进阶选读] Bradley–Terry 置信区间、代理校准与减偏 $\mathrm{FAD}_\infty$

> 本节面向算法研究员与评测平台构建者，补齐在线盲测竞技场（`TTS-Arena-V2`、`Artificial Analysis Voice Arena`、`Speech Agent Arena`、`Talk Arena`）、代理校准曲线与高维分布指标 $\mathrm{FAD}_\infty$ 的核心数学与防错边界。

<a name="sec-15-7-1"></a>

### 15.7.1 Bradley–Terry 极大似然 Elo 评分与自助法 95% 置信区间

国际象棋式在线动态 Elo 会随比赛录入顺序漂移。现代语音盲听竞技场改用 **Bradley–Terry 成对比较模型**，将全部历史盲听投票一次投入极大似然估计（MLE），解出顺序无关的全局隐含实力值并线性换算为 400 分制 Elo，再通过非参数自助法重采样给出 95% 置信区间。

#### 核心式 7：Bradley–Terry 胜率模型、400 分制 Elo 映射与自助法置信区间（`E15-14`）

系数 $400 / \ln 10 \approx 173.72$ 从哪来？把自然指数改写成以 10 为底即可对上国际象棋 400 分制：

$$
\exp\!\big(-(\beta_i - \beta_j)\big) = 10^{-(\beta_i - \beta_j)/\ln 10} = 10^{(R_j - R_i)/400} \;\Longrightarrow\; R_i - R_j = \frac{400}{\ln 10}(\beta_i - \beta_j)
$$

> **符号速译**：上式把自然对数实力差 $\beta_i - \beta_j$ 线性拉伸为国际象棋 400 分制 Elo 差 $R_i - R_j$，其中 $400 / \ln 10 \approx 173.72$。

因胜率只取决于差值 $\beta_i - \beta_j$（所有模型同时加减 100 胜率不变），须先减去均值 $\frac{1}{M}\sum \beta_k$ 像“定海平面基准”一样锁死平均分在 $R_0 = 1000$；再把 $B$ 次有放回重抽算出的 Elo 从小到大排队，掐掉最矮 2.5% 与最高 2.5%（即 $Q_{0.025}$ 与 $Q_{0.975}$）框出 95% 置信区间：

$$
\begin{aligned}
P(i \succ j) &= \sigma(\beta_i - \beta_j) = \frac{1}{1 + \exp\!\big(-(\beta_i - \beta_j)\big)} = \frac{1}{1 + 10^{(R_j - R_i)/400}}, \\
R_i &= R_0 + \frac{400}{\ln 10}\left(\beta_i - \frac{1}{M}\sum_{k=1}^{M}\beta_k\right), \qquad
\mathrm{CI}_{1-\alpha}(R_i) = \Big[Q_{\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right),\; Q_{1-\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right)\Big]
\end{aligned}
\tag{15-11, 15-12, 15-15}
$$

（注：式 `(15-13)` 与 `(15-14)` 为岭正则极大似然与海森中间推导，收于紧随推导卡内。）

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $P(i \succ j)$ | 状态 | 盲听投票中模型 $i$ 击败模型 $j$ 的理论胜率 | 概率标量 $\in (0, 1)$ |
| $\beta_i$ | 状态 | 模型 $i$ 的隐含对数实力参数（减均值“定海平面”锚定平移零空间） | 实标量，$i = 1,\dots,M$ |
| $R_i,\ R_0$ | 输出·目标 | 400 分制 Arena Elo 评分与海平面基准（常规取 $R_0 = 1000$） | 实标量；分差 173.72 对应 $\Delta\beta = 1$ |
| $\hat{R}_i^{(b)},\ Q_{\alpha/2}$ | 状态 / 输出 | 第 $b$ 轮重抽 Elo 与排队掐头去尾分位数（95% 区间取 $\alpha = 0.05$） | $b = 1,\dots,B$（典型 $B \ge 200$） |

> **30 秒代入验算**：双模型对决 40 场，模型 0 胜 30 场、模型 1 胜 10 场。令 $\sigma(\beta_0 - \beta_1) = 30/40 = 0.75$，解得 $\beta_0 - \beta_1 = \ln 3 \approx 1.0986$；代入式 `(15-12)` 得两模型 Elo 相差 $(400/\ln 10)\ln 3 \approx \mathbf{190.85}$ 分（锚定 1000 下为 **`1095.4`** 对 **`904.6`**）。在 `E15-14` 的 6 模型 600 场模拟擂台中，阻尼牛顿法把梯度压至 **`1.18e-14`**，6 模型 Elo 为 `[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]`，200 轮自助法 95% CI 宽 `84.8～92.8` 分；按下方推导的标度律，分辨 `20 / 10` Elo 差距需约 **`1,160 / 4,640`** 场直接投票。

<details data-pdf-mode="open-compact"><summary>推导证明：对数似然凹性、海森拉普拉斯矩阵与样本量标度律（式 15-13 与 15-14）</summary>

1. **带岭正则对数似然与梯度海森**：记 $W_{ij}$ 为 $i$ 胜 $j$ 次数、$N_{ij} = W_{ij} + W_{ji}$ 为总交手数、$w_i = \sum_{j \neq i} W_{ij}$ 为模型 $i$ 总胜场、$p_{ij} = \sigma(\beta_i - \beta_j)$ 为预测胜率，岭正则系数 $\lambda \ge 0$：
   $$\ell(\boldsymbol{\beta}) = \sum_{i=1}^{M}\sum_{j \neq i} W_{ij}\,\ln \sigma(\beta_i - \beta_j) - \frac{\lambda}{2}\|\boldsymbol{\beta}\|_2^2 \tag{15-13}$$
   $$\frac{\partial \ell}{\partial \beta_i} = w_i - \sum_{j \neq i} N_{ij}\,p_{ij} - \lambda \beta_i, \qquad H_{ii} = -\sum_{j \neq i} N_{ij}\,p_{ij}(1 - p_{ij}) - \lambda, \qquad H_{ij} = N_{ij}\,p_{ij}(1 - p_{ij})\ (i \neq j) \tag{15-14}$$
   负海森阵 $-\mathbf{H}$ 恰好是“节点总权减边权”的**加权图拉普拉斯矩阵**加 $\lambda\mathbf{I}$（对称半正定），保证 $\ell(\boldsymbol{\beta})$ 严格凹；加**秩一锚定** $\frac{1}{M}\mathbf{1}\mathbf{1}^\top$（把平均实力固定在海平面上，消除全 1 平移零空间）后，阻尼牛顿法 5～8 步即达机器精度，且无正则 MLE 最优点满足预测总胜场精确等于观测总胜场。
2. **三行推导 `1,160` 场样本量标度律**：
   - **第一步（费雪信息与方差）**：两实力相近模型（胜率 $p \approx 0.5$）直面对决 $n$ 场，每场费雪信息为 $p(1-p) = 0.25$，$n$ 场累计信息 $n/4$，故实力差估计方差 $\mathrm{Var}(\widehat{\Delta\beta}) \approx 1/(n/4) = 4/n$，标准误 $\mathrm{SE}(\widehat{\Delta\beta}) \approx 2/\sqrt{n}$。
   - **第二步（换算 Elo 95% 全宽）**：乘以 95% 双侧全宽因子 $2 \times 1.96 = 3.92$ 与 Elo 缩放系数 $400/\ln 10 \approx 173.72$，得 95% CI 全宽 $\approx 3.92 \times 173.72 \times (2/\sqrt{n}) \approx \mathbf{1{,}362/\sqrt{n}}$ 分（半宽约 $681/\sqrt{n}$ 分）。
   - **第三步（反解分辨 20 Elo 所需场次）**：令半宽压到 `20` 分以下（$681/\sqrt{n} \le 20$），解得 $n \ge (681/20)^2 \approx \mathbf{1{,}160}$ 场（分辨 `10` 分需 $4 \times 1160 = \mathbf{4{,}640}$ 场）。
   判定两指定模型分差是否显著须统计逐轮配对分差 $\hat{R}_i^{(b)} - \hat{R}_j^{(b)}$ 的 95% 区间是否含零，不可仅目视边缘区间是否重叠。

</details>

> **失效边界**：比较图若从胜者指向败者不强连通（如全胜孤岛或互不交手的两个分组），无正则 MLE 不唯一或发散；加岭正则虽得有限值，但缺少直接或间接交手的分组间仍无统计排序证据。

<a name="sec-15-7-2"></a>

### 15.7.2 UTMOS 高保真天花板与 Top-4 秩反转（`E15-15`）

在横跨 `2.45～4.65` 模拟 MOS 的 8 个合成系统上，UTMOS 全局 Spearman $\rho_S = \mathbf{0.7619}$（线性校准 RMSE `0.2324`），多维基准 `TTSDS2` 达 $\mathbf{0.9762}$。一旦聚焦 MOS `> 4.0` 的近真人前 4 名，UTMOS 会系统性偏好平淡过平滑的语音，导致排序彻底颠倒（$\rho_S$ 与 Kendall $\tau_a$ 双双翻为 **`-1.0000`**，RMSE 恶化至 `0.3051`），而 `TTSDS2` 仍守住 **`+1.0000`**：

| 真人盲听排名 | 代表系统类型 | 模拟真人 MOS（$\uparrow$） | UTMOS 代理分（代理排名） | `TTSDS2` 排名 |
|---:|---|---:|---|---:|
| **`#1`** | 真人自然参考（含气声韵律） | **`4.65`** | `4.18`（误判为 **`#4`**） | **`#1`** |
| **`#2`** | 强表现力合成系统 | `4.48` | `4.24`（误判为 `#3`） | `#2` |
| **`#3`** | 均衡流式合成系统 | `4.28` | `4.29`（误判为 `#2`） | `#3` |
| **`#4`** | 过平滑单调合成系统 | `4.06` | **`4.38`**（误判为 **`#1`**） | `#4` |

<a name="sec-15-7-3"></a>

### 15.7.3 Fréchet 音频距离（FAD）与减偏 $\mathrm{FAD}_\infty$ 外推（`E15-16`）

把真实音频与生成音频在嵌入空间里各自近似成一团高维高斯云，**Fréchet 音频距离（FAD）**度量的就是把一团云平移并重新塑形成另一团云所需的最小搬运功（2-Wasserstein 距离平方）。先看一维退化：$\mathrm{FAD}_{1\mathrm{D}} = (\mu_r - \mu_g)^2 + (\sigma_r - \sigma_g)^2$（即中心均值平方差 + 离散半径平方差）；推广至 $d$ 维嵌入空间得：

$$
\mathrm{FAD} = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2\!\left(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g\right)^{1/2}\right) \tag{15-16}
$$

> **符号速译**：$\boldsymbol{\mu}_r,\boldsymbol{\mu}_g \in \mathbb{R}^d$ 与 $\boldsymbol{\Sigma}_r,\boldsymbol{\Sigma}_g \in \mathbb{R}^{d\times d}$ 分别为参考集与生成集在 $d$ 维嵌入空间中的样本均值向量与协方差矩阵，$\operatorname{Tr}(\cdot)$ 为矩阵对角元素之和（迹）。

**1D 四点手算看懂“抽样抖动税” $+c/n$**：假设生成集和真实参考集完全同分布，都服从标准正态 $\mathcal{N}(0, 1)$（真值距离精确为 **`0.00`**）。现在只抽 $n = 4$ 个样本 `[+1.2, -0.4, +0.8, +0.4]`，这 4 个点的样本均值偏到了 $(1.2 - 0.4 + 0.8 + 0.4)/4 = \mathbf{+0.50}$——哪怕方差项不算，光均值平方差就凭空炸出 $(0.50 - 0)^2 = \mathbf{+0.25}$ 的假距离！样本数 $n$ 越小，样本均值的随机方差 $\sigma^2/n$（以及有限样本协方差正偏）越大，这笔按 $1/n$ 衰减的虚假增量就是小样本“抽样抖动税”。

<details data-pdf-mode="open-compact"><summary>数值稳健细节：对称相似变换与秩亏半正定截断（防开方虚数）</summary>

样本量 $n \le d$ 或遇浮点舍入时，直接对非对称乘积 $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ 开方会产生虚数。因为矩阵 $\boldsymbol{\Sigma}_r\boldsymbol{\Sigma}_g$ 与对称矩阵 $\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$ 相似、特征值完全相同，故平方根迹相等且后者严格实对称；只需构造 $\mathbf{M} = \frac{1}{2}(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2} + (\cdot)^\top)$，对特征值做非负截断 $\lambda_k^+ = \max(\lambda_k, 0)$ 并以 $\sum_{k=1}^{d}\sqrt{\lambda_k^+}$ 替代矩阵平方根迹（详见附录 C §23.3）。

</details>

**按 $1/n$ 线性外推剥离正偏（$\mathrm{FAD}_\infty$）**：高维情形下，样本均值平方差自带 $\frac{1}{n}\operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g)$ 的随机抖动，且有限样本协方差同样引入 $O(1/n)$ 正偏。参照 `fadtk`（`2311.01616`），在多档样本量上对 $1/n$ 做线性外推即可求得无偏截距：

$$
\widehat{\mathrm{FAD}}(n) \approx \mathrm{FAD}_\infty + \frac{c}{n} \tag{15-17}
$$

> **符号速译**：$n$ 为抽样样本量，$\widehat{\mathrm{FAD}}(n)$ 为有限样本朴素估计，$\mathrm{FAD}_\infty$ 为 $n\to\infty$ 外推截距，斜率 $c > 0$ 刻画小样本抽样抖动税。

在 `E15-16` 的 12 维高斯实验（解析真值 **`1.2500`**）中，四档样本量与外推效果对照如下（沿 $n \in \{100, 160, 250, 400, 800\}$ 线性拟合得 $R^2 = \mathbf{0.9975}$）：

| 样本量 $n$ | 估计方式 | 实测 FAD 读数 | 相对真值 `1.2500` 的误差 |
|---|---|---:|---|
| **`n = 40`** | 朴素有限样本 FAD | **`3.9252`** | 虚高 `+2.6752`（正偏超 `200%`） |
| **`n = 800`** | 朴素有限样本 FAD | `1.4647` | 仍残留 `+0.2147` 正偏 |
| **`n → ∞`** | $1/n$ 线性外推 $\mathrm{FAD}_\infty$ | **`1.3058`** | 仅差 **`0.0558`**（绝对误差压低 `98%`） |
| **`n = 8 < 12`** | 秩亏对称半正定截断 | **`12.1162`** | 吸收 `-8.08e-16` 负特征值，稳定无虚数 |

![图160 Bradley-Terry Elo 95% 自助法置信区间重叠判定与有限样本 FAD(n) 按 1/n 线性外推至 FAD_∞](../figures/fig160_ch14_bt_elo_ci_fad_inf.png)

**三问读懂图 160**：① **左图 `(a)` 怎样用置信区间避开虚假刷榜？** 榜首（`1177.3`）与次名（`1068.0`）区间清晰分离，而次名与第三名（`1051.6`）区间显著重叠，相差十余分在 600 场样本下不具统计显著性。② **右图 `(b)` 的 $1/n$ 外推解决什么问题？** 将 $n = 40$ 时高达 `3.9252` 的小样本正偏沿高拟合直线（$R^2 = 0.9975$）稳健拉回至贴近真值 `1.25` 的截距 `1.3058`。③ **两图共同的统计底线是什么？** 有限样本下不报区间与外推拟合域的点估计极易把抽样噪声误判为模型突破。

<a id="omni-mini-9b"></a>

> **Omni-Mini 零 GPU 贯通站 9b / 9（Day 14 收官 · 双边归一化 WER/MER 与四层商用许可证一票否决签收）**
> 承接[站 9a](14_streaming-serving-edge.md#omni-mini-9a)，全书 9 站零 GPU 造物主线在此收官：对候选全模态系统执行双边一致编辑距离核验与“代码 × 权重 × 语料遗传 × 第三方依赖”四层商用许可证一票否决签收（代码包 `ch14`）。
>
> - **一键核验参考解**：`python3 -m codes.chapters.ch14.chapter14_experiments --exercise E15-01` 与 `--exercise E15-10`
> - **零泄露动手填空**：在 `codes/chapters/ch14/student/stubs.py` 中完成 `todo_e14_01_levenshtein_wer_cer` 与 `todo_e14_10_four_layer_license_audit`，运行 `--mode student --check-student`。
> - **全栈毕业延伸**：通关全部 9 站后，可继续进入[第 16 章安全与水印门禁](16_safety-watermarking-privacy.md)、[附录 B 六级排障树](22_appendix-guide.md)以及 [HB-07 Stage B–D](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) 真机部署。

---

<a name="sec-15-8"></a>

## 15.8 本章失效边界总账与 16 道零 GPU 动手练习（E15-01 ～ E15-16）

#### 6 维验收指标与头号陷阱一页速查表

| 验收维度 | 唯一推荐主指标 | 头号失真陷阱 | 一句话上线防错动作 |
|---|---|---|---|
| **1. 转写与语义** | 原始/双边归一化双套 WER/CER/MER + `cpWER/tcpWER` | 单边归一化错配（`+68 pp`）、标点失明假满分、未置换错位 | 锁死双边幂等脚本 + Paired Bootstrap 检验 |
| **2. 音色与克隆** | 对比原始参考 **`SIM-o`** + 同面板盲听 | 测 **`SIM-r`** 借编解码染色虚高（`+0.26` 排名反转） | 跨模型禁用 `SIM-r`，跨语种同时对照目标语参照 |
| **3. 自然度与裁判** | 同面板 **CMOS / MUSHRA** + `TTSDS2` + 双序裁判 | 跨面板 MOS 漂移（`0.83` 分）、UTMOS 反转、裁判文本劫持 `84%` | 必报 95% CI 半宽，模型裁判强制双序互换复评 |
| **4. 实时与并发** | 帧移 **`RTF_hop`** + 算法延迟 $L_{\mathrm{algo}}$ + p95/p99 `TTFA` | 误除滑窗总长低报 4 倍负载、拿 44 B WAV 头冒充首包 | 同步披露硬件 SKU、并发路数 $C$ 与零卡顿 `Goodput` |
| **5. 分布与副语言** | `fadtk` **$\mathrm{FAD}_\infty$** + 情感 / $f_0$ / 擦音三探针 | 小样本抽样抖动税正偏超 `200%`、量化文本稳而情感跌 `-3.71 pp` | 多档 $1/n$ 外推报 $R^2$，量化后必过红线四三探针 |
| **6. 法律与选型** | 四层许可 $R_{\mathrm{sys}}$ + 硬约束帕累托前沿 $\mathcal{P}^*$ | 只看 L1 MIT 漏 L3 NC 语料，或线性加权漏非凸折中点 | 先四层 Fail-Closed 一票否决，再逐维非支配筛选 |

<a name="sec-15-8-1"></a>

### 15.8.1 本章八条可证伪失效边界总账

1. **单边或不安全归一化污染 WER**：参考与假设未锁死同一归一化规则，或英文空格正则套用于中英混说，可凭空制造超 `40 pp` 假 WER（须双边同步归一化并加报 `MER`）。
2. **说话人标签漂移毁坏会议 WER**：未做最小置换直接逐轨比对，仅标签互换即可把 `4%` 真实误差放大至 `72%`（须用 `cpWER` / `tcpWER`）。
3. **跨听测面板拼贴绝对 MOS**：范围均衡偏置可在同一音频上制造逾 `0.5～0.8` 分虚差（跨系统比较限定同面板配对 `CMOS` 或 `MUSHRA`）。
4. **`SIM-r` 染色引发排位反转**：共享染色项 $\beta_{\mathrm{col}}^2$ 会让有损编解码器反超高保真系统（跨模型对比只用 `SIM-o`）。
5. **高保真区 UTMOS 反转与裁判偏置**：MOS 越过 `4.1` 后 UTMOS 秩相关可翻负；文本主导音频裁判冲突劫持率超 `80%`，单向成对易受首位偏置扭曲。
6. **按窗长而非帧移归一化 RTF**：误除窗长 $D_{\mathrm{win}}$ 会把真实算力负载低报 $D_{\mathrm{win}}/D_{\mathrm{hop}}$ 倍，掩盖并发积压断流。
7. **只审代码根许可遗漏四层阻断**：忽略权重、语料遗传（如原版 `Emilia` NC）或第三方依赖（如 `InsightFace`、`MuQ-MuLan`、框架绑定、营收上限）任一层，均会导致商用拒签。
8. **小样本 FAD 与线性加权选型失真**：小样本 FAD 相对正偏取决于信噪比与维度（如 12 维 `E15-16` 超 200%，而一维均值距 10 方差 1 抽 2 点仅约 `1.73%`），须检查外推拟合域；选型须先过硬约束再求帕累托前沿。

<a name="sec-15-8-2"></a>

### 15.8.2 本章 16 道零 GPU 动手练习（`E15-01` ～ `E15-16`）

在仓库根目录执行统一教学入口 `scripts/omni_lab.py`，可在普通 CPU 上按题号带分步追踪（`--trace`）复现全部 16 道确定性实验（默认种子 `seed=2026`）；底层模块位于 `codes/chapters/ch14/core/`，也可等效直调 `.venv/bin/python -m codes.chapters.ch14.chapter14_experiments` 在约 `0.2 s` 内一次性跑完全部题目：

```bash
.venv/bin/python scripts/omni_lab.py run E15-01 --trace
.venv/bin/python scripts/omni_lab.py run ch15 --list
```

正文先精选 **5 道核心必做题**（覆盖编辑距离、归一化、`SIM-r` 反转、四层许可与帕累托选型），其余 **11 道拓展练习**完整折叠于下方以保持正文清爽。

<a id="e15-01"></a>

#### E15-01 `[热身 · 纸笔手算]`：最小编辑距离 WER / CER 与静音循环幻觉上界

*跨章螺旋复现：衔接第 4 章 [E04-01](04_asr-translation-speaker.md#e04-01) 与附录 A [E21-15](21_appendix-symbols-math.md#e21-15)。*

按式 `(15-2)`～`(15-4)` 比较参考 `"we test clean speech models on real data"` 与假设 `"we build clean speech on real audio data"`，求 $N_{\mathrm{ref}}, N_C, N_S, N_D, N_I$ 及 WER；再求 `"hello world"` 后循环插入 4 遍 `"thank you"` 的 WER，以及 7 字中文 `"今天天气非常好"` 对 `"今天气非常的好"` 的 CER。

<details><summary>提示</summary>

先核对守恒律 $N_C + N_S + N_D = N_{\mathrm{ref}}$ 防数错方向；4 遍 `"thank you"` 计 8 个插入词，分母仅 2 词，WER 没有 `100%` 上限。

</details>
<details><summary>关键一步</summary>

精确匹配 `we, clean, speech, on, real, data`（$N_C = 6$），`test → build`（$N_S = 1$），漏 `models`（$N_D = 1$），插 `audio`（$N_I = 1$），故 $\mathrm{WER} = 3/8 = \mathbf{0.3750\ (37.50\%)}$。

</details>
<details><summary>最终答案</summary>

- 英文主句：$N_{\mathrm{ref}}=8,\ N_C=6,\ N_S=1,\ N_D=1,\ N_I=1,\ \mathrm{WER}=\mathbf{37.50\%}$。
- 静音循环：$N_{\mathrm{ref}}=2,\ N_I=8 \implies \mathrm{WER}=8/2=\mathbf{4.00\ (400\%)}$。
- 中文 7 字：漏 `"天"`（$N_D=1$）、插 `"的"`（$N_I=1$），$\mathrm{CER}=2/7\approx\mathbf{0.2857\ (28.57\%)}$。

</details>

<a id="e15-02"></a>

#### E15-02 `[核心 · 零 GPU 实验]`：Whisper 文本归一化器五大陷阱与单边错配偏差

对 §15.3.2 表中 5 条英语句对（规范后 33 词，仅 `Boston → Austin` 1 词真错），运行 `E15-02` 对比原始未归一化、基础小写去标点、双边 Whisper 归一化与仅归一化假设句四种微平均 WER 并手算口径差。

<details><summary>提示</summary>

双边 Whisper 归一化必然精确收敛到 $1/33 = 3.03\%$；单边只改假设句会让大小写和数字符号全部错位。

</details>
<details><summary>最终答案</summary>

原始未归一化 **`62.50%`** → 基础去标点小写 **`44.12%`** → 双边 Whisper 归一化 **`3.03%`** → 单边错配 **`71.88%`**。原始与双边差 **`59.47 pp`**；单边错配与双边差 **`68.84 pp`**（四舍五入相减 `68.85 pp`，见图 65a）。

</details>

<a id="e15-06"></a>

#### E15-06 `[核心 · 纸笔 + 实验]`：红线二 A —— `SIM-o` 与 `SIM-r` 染色膨胀及跨编解码器排位反转

按式 `(15-6)`～`(15-7)` 手算编解码器 A（$\alpha=0.95, \gamma=0.78, \eta=0.60, \beta_{\mathrm{col}}=0.10$）与强染色编解码器 B（$\alpha=0.72, \gamma=0.66, \eta=0.55, \beta_{\mathrm{col}}=0.68$）的理论 `SIM-o`、`SIM-r` 与偏置 $\Delta_{\mathrm{SIM}}$，再运行 `E15-06` 核对 64 维含噪（$\sigma=0.06$，120 句）实测均值。

<details><summary>提示</summary>

留意 `SIM-r` 分子中的 $+\beta_{\mathrm{col}}^2$ 项：B 的 $\beta_{\mathrm{col}}^2 = 0.4624$ 几乎与真实音色项 $\alpha\gamma = 0.4752$ 等量。

</details>
<details><summary>最终答案</summary>

- 理论值：A 得 `SIM-o = 0.7886`、`SIM-r = 0.7948`；B 得 `SIM-o = 0.6024`、`SIM-r = 0.8641`（理论正偏 **`+0.2617`**）。
- 64 维实测：A 得 `SIM-o = 0.7867 / SIM-r = 0.7911`；B 得 `SIM-o = 0.6019 / SIM-r = 0.8609`，**`SIM-r` 下发生排位反转（误判 B > A）**。

</details>

<a id="e15-10"></a>

#### E15-10 `[核心 · 纸笔 + 实验]`：四层开源许可商用闸门实测

设策略为“商业上线 + 云端 Pipecat 框架 + 年营收 `2M USD`”，按式 `(15-9)` 与 §15.5 审计 8 组栈的 `PASS / BLOCK` 结论：`Qwen2.5-Omni-7B`、`Qwen2.5-Omni-3B`、`F5-TTS`、`Qwen3-TTS-12Hz + AudioSeal`、`livekit-turn-detector + silero-vad`、`pipecat-smart-turn-v3 + silero-vad`、`LivePortrait` 与 `NeMo-Parakeet-TDT-0.6B-v2 + NeMo-Sortformer (v1)`。

<details><summary>最终答案</summary>

共触发 **`5` 项阻断（`BLOCK`）**与 **`3` 项放行（`PASS`）**：阻断项为 `Qwen2.5-Omni-3B`（L2 NC）、`F5-TTS`（L2+L3 Emilia NC）、Pipecat 下 `livekit-turn-detector`（L2/L4 限框架）、`LivePortrait`（L4 InsightFace NC）及旧离线 `Sortformer v1`（L2 NC，升级 `v2/v2.1` 即放行）；放行项为 `Qwen2.5-Omni-7B`、`Qwen3-TTS-12Hz + AudioSeal` 与 `pipecat-smart-turn-v3 + silero-vad`。

</details>

<a id="e15-12"></a>

#### E15-12 `[核心 · 纸笔 + 实验]`：硬约束帕累托选型 —— 实时客服（S1）与离线手机端侧（S2）

按式 `(15-10)` 对练习假设的两组各 6 候选先过硬约束闸门、再剔除被严格支配项求前沿 $\mathcal{P}^*$（题设数值仅供算法练习，不作产品跨测排名）：

- **场景 S1**（商用、TTFA $\le 400\ \mathrm{ms}$、成本 $\le 0.08\ \mathrm{USD}$/分、任务 $\ge 70$；优化延迟 $\downarrow$、成本 $\downarrow$、任务 $\uparrow$）：① `gemini-4-live`（商、390 ms、0.029、79.6）；② `gpt-live-1.1`（商、320 ms、0.058、81.7）；③ `gpt-realtime-2.1-uncached`（商、340 ms、0.152、76.0）；④ `SelfHost-vLLM-Omni-FP8`（商、234 ms、0.006、74.0）；⑤ `Cascaded-PSTN`（商、580 ms、0.040、78.0）；⑥ `Freeze-Omni-Local`（非商、280 ms、0.010、68.0）。
- **场景 S2**（商用、纯离线、内存 $\le 3.0\ \mathrm{GiB}$、单块 $\le 100\ \mathrm{ms}$；优化内存 $\downarrow$、单块 $\downarrow$、质量 $\uparrow$）：① `Gemma-3n-E2B-LiteRT`（商/离、2.0 GiB、49 ms、82）；② `Gemma-4-Edge-INT4`（商/离、2.6 GiB、55 ms、86）；③ `Sherpa-Parakeet+Kokoro82M`（商/离、0.9 GiB、28 ms、78）；④ `MiniCPM-o-4.5-Q4`（商/离、6.5 GiB、85 ms、89）；⑤ `Qwen2.5-Omni-3B-Mobile`（非商/离、2.4 GiB、60 ms、80）；⑥ `Cloud-Gemini-Live`（商/云、0.1 GiB、390 ms、92）。

<details><summary>最终答案</summary>

- **场景 S1**：闸门淘汰 **`3` 项**（`gpt-realtime-2.1-uncached` 成本超限、`Cascaded-PSTN` 延迟超限、`Freeze-Omni-Local` 非商且任务不达标）；剩余 3 项互不支配，前沿 $\mathcal{P}^* = \{\text{gemini-4-live},\ \text{gpt-live-1.1},\ \text{SelfHost-vLLM-Omni-FP8}\}$。
- **场景 S2**：闸门淘汰 **`3` 项**（`MiniCPM-o-4.5-Q4` 超 `3.0 GiB`、`Qwen2.5-Omni-3B-Mobile` 非商、`Cloud-Gemini-Live` 非离线且超时）；剩余 3 项构成递增阶梯（`Sherpa 0.9G/78` → `Gemma-3n 2.0G/82` → `Gemma-4 2.6G/86`），全部进入前沿 $\mathcal{P}^*$。

</details>

<details><summary>拓展练习：其余 11 道分阶审计、选型与统计实验（E15-03～05、07～09、11、13～16）</summary>

<a id="e15-03"></a>

#### E15-03 `[热身 · 纸笔手算]`：中英混读 MER 对比不安全英文正则与纯字符 CER

对比语义等价句 `"我们今天用 Python 跑一个 Transformer 模型，效果很好。"` 与 `"我们今天用 python 跑一个 Transformer 模型, 效果很好"` 的不安全英文正则 WER、保留标点原始 CER 与标准 MER；再手算 `"请打开 Whisper 模型"` → `"请打开 WavLM 模型"` 的空格 WER、CER 与 MER。

<details><summary>最终答案</summary>

等价句：空格 WER `2/5 = 40.00%`，保留大小写与标点 CER `3/33 = 9.09%`，标准 MER `0/16 = 0.00%`。错换英文词句：空格 WER `1/3 = 33.33%`，纯字符 CER `6/12 = 50.00%`，标准 MER `1/6 = 16.67%`。

</details>

<a id="e15-04"></a>

#### E15-04 `[核心 · 纸笔 + 实验]`：多说话人会议 cpWER 的最小置换搜索

3 人 25 词会议中参考 `spk_A`（10 词）、`spk_B`（10 词）、`spk_C`（5 词）；预测中 `spk_0` 为 `spk_B` 全文、`spk_1` 为 `spk_A` 全文（仅 `faster → lower` 错 1 词）、`spk_2` 为 `spk_C` 全文。按式 `(15-5)` 比较未置换 WER 与 `cpWER`。

<details><summary>最终答案</summary>

未置换直接对齐 WER 高达 **`72.00%`**（18/25）；最优置换 $\pi^*: (\mathrm{A}\to 1,\ \mathrm{B}\to 0,\ \mathrm{C}\to 2)$ 下 $N_S=1, N_D=0, N_I=0$，精确得 $\mathrm{cpWER} = 1/25 = \mathbf{4.00\%}$。

</details>

<a id="e15-05"></a>

#### E15-05 `[零 GPU 实验]`：红线一 —— 跨听测面板 MOS 锚点漂移对比同面板配对 CMOS

运行 `E15-05`（种子 `2026`）：5 系统真值 `[1.8, 2.5, 3.6, 4.3, 4.7]`，2 号系统分置弱面板 `{0, 1, 2}` 与强面板 `{2, 3, 4}`（每面板 30 名评委），对比绝对 MOS 漂移与强面板内 4 号减 2 号配对 CMOS。

<details><summary>最终答案</summary>

2 号系统弱面板得 **`3.818`**、强面板骤降至 **`2.989`**，跨面板虚差 **`+0.830` 分**；同面板配对 CMOS 均值 **`+1.345`**，95% 置信区间半宽仅 **`±0.091`**。

</details>

<a id="e15-07"></a>

#### E15-07 `[零 GPU 实验]`：红线二 B —— DEAF 声学盲区与 AudioJudge 顺序翻转偏置

运行 `E15-07`（种子 `2026`，200 对）：在 DEAF 声学-文本冲突（文本权重 `0.68`）与成对顺序偏置（首位偏置 `0.42`）下，比较声学忠实率、文本劫持率、单向首位选中率/准确率及双序互换翻转率与一致子集准确率。

<details><summary>最终答案</summary>

DEAF 声学忠实率仅 **`16.0%`**，文本劫持率高达 **`84.0%`**；成对单向首位选中率 **`74.0%`**、原始准确率 **`71.0%`**，互换复评翻转率 **`52.0%`**，双序一致子集准确率升至 **`100.0%`**。

</details>

<a id="e15-08"></a>

#### E15-08 `[热身 · 纸笔手算]`：重复执行任务的可靠性与填参得分的统计范围

按式 `(15-8)` 求单次成功率 `0.85`、`0.796`、`0.38` 的 $\mathrm{pass}^4$ 与第二项的 $\mathrm{pass}^8$；另给三类任务填参得分 `1.25%`、`0%`、`0.29%`，求宏平均并解释为何不可用单工具选择率 `99.75%` 推算条件成功率。

<details><summary>最终答案</summary>

$\mathrm{pass}^4$ 依次为 **`52.20%`**、`0.796^4 = ` **`40.15%`**（$\mathrm{pass}^8 =$ **`16.12%`**）与 **`2.09%`**；三类填参宏平均 `0.5133%`；跨任务均值与单工具选择率分母不同，条件成功率须在同一批选对工具的查询中直接统计。

</details>

<a id="e15-09"></a>

#### E15-09 `[热身 · 纸笔手算]`：红线三 —— 流式前瞻因果性与帧移归一化 RTF 审计

*跨章螺旋复现：衔接附录 A [E21-08](21_appendix-symbols-math.md#e21-08)。*

滑窗帧移 $D_{\mathrm{hop}}=80\ \mathrm{ms}$、窗长 $D_{\mathrm{win}}=320\ \mathrm{ms}$、单路耗时 `65 ms`、前瞻 $L_{\mathrm{la}}=2$ 帧，并发耗时 $T(C)=65(1+0.08(C-1))$。按式 `(15-1)` 求 $C=1$ 与 $C=6$ 的真实 $\mathrm{RTF}_{\mathrm{hop}}$、算法延迟、虚假 $\mathrm{RTF}_{\mathrm{win}}$，并与 4.4 ms 零前瞻 `T-Mimi` 对比。

<details><summary>最终答案</summary>

$C=1$ 得 $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.8125}$，算法延迟 **`240.0 ms`**（非严格因果）；$C=6$ 时 $T(6)=91.0\ \mathrm{ms}$，真实 $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{1.1375} > 1$（必积压），虚假 $\mathrm{RTF}_{\mathrm{win}} = \mathbf{0.2844}$ 虚压 4 倍；严格因果 `T-Mimi` 为 **`0.055`**。

</details>

<a id="e15-11"></a>

#### E15-11 `[核心 · 纸笔 + 实验]`：许可策略边界扫参 —— 端侧、营收阈值与严格 OSI

检验四组策略边界切换：（1）商业端侧离线 `TEN-VAD` vs `silero-vad`；（2）`LTX-2`（含 2026-08 升级版 `LTX-2.5`，同适用 `<10M USD` 合并年营收门槛）在年营收 `3M USD` vs `25M USD`；（3）纯 OSI 政策 `Gemma 3n` vs `Gemma 4`；（4）`livekit-turn-detector` 移回 LiveKit 运行时。

<details><summary>最终答案</summary>

（1）端侧 `TEN-VAD` 判 **`BLOCK`**，`silero-vad` 判 **`PASS`**；（2）`LTX-2`（含 2026-08 升级版 `LTX-2.5`，同适用 `<10M USD` 合并年营收门槛）在 `3M USD` 判 **`WARN`**，`25M USD` 越线翻为 **`BLOCK`**；（3）纯 OSI 下 `Gemma 3n`（AUP）判 **`BLOCK`**，`Gemma 4` 音频子集判 **`PASS`**；（4）切回 LiveKit 后 `livekit-turn-detector` 放宽为 **`WARN`**。

</details>

<a id="e15-13"></a>

#### E15-13 `[核心 · 纸笔 + 实验]`：硬约束帕累托选型 —— 商用多语配音（S3）与私有会议转写（S4）

按式 `(15-10)` 审计以下两大场景各 6 个候选，区分硬约束淘汰、待测隔离、严格被支配项与帕累托前沿 $\mathcal{P}^*$：

- **场景 S3**（商用、EN $\le 2.20\%$、ZH $\le 1.30\%$；优化 EN $\downarrow$、ZH $\downarrow$、TTFA $\downarrow$）：① `Qwen3-TTS-12Hz-1.7B`（商、1.24%、0.77%、101 ms）；② `CosyVoice-3-RL`（商、1.45%、0.71%、150 ms）；③ `48 kHz 连续流匹配候选`（脚本记 `VoxCPM2-48kHz`；商、1.84%、0.97%、180 ms）；④ `F5-TTS-Emilia`（非商、1.83%、1.56%、320 ms）；⑤ `Voxtral-4B-TTS`（非商、1.60%、1.10%、140 ms）；⑥ `CosyVoice-2`（商、2.57%、1.45%、150 ms）。
- **场景 S4**（商用、本地、8 集 WER $\le 7.50\%$；优化 WER $\downarrow$、RTFx $\uparrow$）：① `Qwen3-ASR-1.7B+Pyannote-MIT`（商/本地、8 集 WER 与 RTFx 待测）；② `Canary-Qwen-2.5B+Pyannote-MIT`（商/本地、5.63%、418.28×）；③ `Parakeet-TDT-0.6B-v2+Pyannote-MIT`（商/本地、6.05%、3386.02×）；④ `Whisper-large-v3+Pyannote-MIT`（商/本地、7.44%、145.51×）；⑤ `Parakeet-v2+Sortformer-NC`（非商/本地、6.05%、2800×）；⑥ `GPT-4o-Transcribe-Cloud`（商/云端、5.80%、500×）。

<details><summary>最终答案</summary>

- **场景 S3**：硬约束淘汰 **`3` 项**（`F5-TTS-Emilia`、`Voxtral-4B-TTS`、`CosyVoice-2`）；第 ③ 项在三维指标均劣于前两项被严格支配，前沿为 **`Qwen3-TTS-12Hz-1.7B` 与 `CosyVoice-3-RL`**（仅追加 48 kHz 为第 4 维时第 ③ 项方可入列）。
- **场景 S4**：淘汰云端与非商 **`2` 项**；`Qwen3-ASR` 缺同口径 8 集数据隔离入 `pending`；`Whisper-large-v3` 被支配，前沿为 **`Canary-Qwen-2.5B`（WER 最低 `5.63%`）与 `Parakeet-TDT-0.6B v2`**。

</details>

<a id="e15-14"></a>

#### E15-14 `[★ 进阶 · 零 GPU 实验]`：Bradley-Terry 极大似然与 200 次自助法 95% 置信区间

运行 `E15-14`（种子 `2026`，6 模型 600 场，真值 $\boldsymbol{\beta}=[1.10, 0.42, 0.35, -0.15, -0.62, -1.10]$），按式 `(15-11)`～`(15-15)` 求牛顿 MLE 梯度无穷范数、6 模型 Elo 与 200 轮自助法 95% CI 宽度，并评判第 1/2 名与第 2/3 名区间关系。

<details><summary>最终答案</summary>

梯度无穷范数达 **`1.18e-14`**；6 模型 Elo 为 **`[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]`**，95% CI 宽 `[91.0, 84.8, 84.8, 92.8, 88.9, 89.2]`；第 1、2 名（差 `109.3`）区间分离，第 2、3 名（差 `16.4`）区间重叠，对指定模型对须看逐轮配对分差的 95% 区间是否含零。

</details>

<a id="e15-15"></a>

#### E15-15 `[★ 进阶 · 零 GPU 实验]`：代理指标校准曲线与近真人高保真天花板秩反转

运行 `E15-15` 对比 8 个合成系统（模拟 MOS `2.45～4.65`）全集与 Top-4（`4.06～4.65`）子集上 UTMOS 与 TTSDS2 的 Spearman $\rho_S$、Kendall $\tau_a$ 及 UTMOS 线性校准 RMSE。

<details><summary>最终答案</summary>

全 8 系统：UTMOS $\rho_S = \mathbf{0.7619}$（RMSE `0.2324`），`TTSDS2` $\rho_S = \mathbf{0.9762}$；Top-4 高保真区：过平滑合成 UTMOS 拿 `4.38` 反超真人 `4.18`，UTMOS 彻底逆序 $\rho_S = \mathbf{-1.0}$、$\tau_a = \mathbf{-1.0}$（RMSE 恶化至 **`0.3051`**），`TTSDS2` 仍维持 $\rho_S = \mathbf{+1.0}$。

</details>

<a id="e15-16"></a>

#### E15-16 `[★ 进阶 · 纸笔 + 实验]`：减偏 $\mathrm{FAD}_\infty$ 外推与秩亏协方差半正定截断

12 维高斯中参考 $\mathcal{N}(\mathbf{0}, \mathbf{I}_{12})$，生成在前 4 维偏移 $\Delta\mu=0.5$、标准差 $\sigma_g=1.25$。按式 `(15-16)`～`(15-17)` 手算理论真值 FAD，再运行 `E15-16` 对比 $n=40$、$n=800$、$1/n$ 外推 $\mathrm{FAD}_\infty$ 及 $n=8<12$ 秩亏值。

<details><summary>最终答案</summary>

理论真值 $\mathrm{FAD}_{\mathrm{true}} = 4 \times (0.5^2 + (1-1.25)^2) = \mathbf{1.2500}$；$n=40$ 朴素值虚高至 **`3.9252`**（正偏 `+2.6752`），$n=800$ 残留 `1.4647`；线性外推（$R^2=\mathbf{0.9975}$）得 $\mathrm{FAD}_\infty = \mathbf{1.3058}$（误差压低 98% 至 **`0.0558`**）；$n=8$ 秩亏截断吸收 `-8.08e-16` 负特征值，稳定输出 **`12.1162`**。

</details>

</details>

> **本章如果只记住 3 件事 & 下一章阅读导航**
> 1. **死守四条评测红线与八要素同口径**：不跨面板拼绝对 MOS（换同组 CMOS/MUSHRA + 95% CI）、不把 UTMOS/`SIM-r`/单向模型裁判当真值、不拿滑窗总长冒充帧移 `RTF_hop`、不用单一 WER 掩盖量化情感与擦音劣化。
> 2. **把指标背后的数学漏洞算清再签字**：转写锁定双边幂等归一化 + 中英 MER + Paired Bootstrap；会议看 `cpWER/tcpWER`；克隆跨模型只认 `SIM-o`；生成分布用 $1/n$ 外推剥离小样本抽样抖动税（$\mathrm{FAD}_\infty$）。
> 3. **先四层许可一票否决，再求硬约束帕累托前沿**：逐组件扫清 L1 代码 × L2 权重 × L3 数据遗传 × L4 依赖框架（遇未知默认阻断），淘汰不达标项后在可行域内用逐维非支配筛选拍板，不拿主观线性加权拍脑袋。
>
> **下一章阅读导航**：指标全部过线、开源四层许可也签字放行，但一套能 3 秒克隆任意人声的全模态系统一旦上线公网，立刻会面对最后一道生死底线——**深度伪造语音诈骗、声纹隐私越权、提示注入越狱以及合规音频水印溯源（如 GB 45438-2025 与 EU AI Act Art. 50）**。下一章进入 **[第 16 章：音频安全、深度伪造检测、神经水印与隐私合规](16_safety-watermarking-privacy.md)**，为生产系统补齐最后一道安全护城河。

---

## 原始资料与延伸阅读

> 下方精选本章 18 组核心基石文献；全书 88 项语料/基准、完整 268 仓与 `L01–L29` 许可台账统一归档于 [`ecosystem.html`](../site/ecosystem.html)、研究手册 [**`HB-06`**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与快照 [`2026-12.json`](../reports/snapshots/2026-12.json)。

1. Srivastav, V. et al. (2025). *Open ASR Leaderboard*. [arXiv:2510.06961](https://arxiv.org/abs/2510.06961).
2. Shi, X. et al. (2026). *Qwen3-ASR*. [arXiv:2601.21337](https://arxiv.org/abs/2601.21337); Kingsbury, B. et al. (2026). *IBM Granite 5.0 TurboCTC*. [arXiv:2609.20104](https://arxiv.org/abs/2609.20104); Xu, K.-T. et al. (2026). *FireRedASR2S*. [arXiv:2603.10420](https://arxiv.org/abs/2603.10420).
3. Anastassiou, P. et al. (2024). *Seed-TTS*. [arXiv:2406.02430](https://arxiv.org/abs/2406.02430); Du, Z. et al. (2025). *CosyVoice 3 (CV3-Eval)*. [arXiv:2505.17589](https://arxiv.org/abs/2505.17589); Hu, H. et al. (2026). *Qwen3-TTS*. [arXiv:2601.15621](https://arxiv.org/abs/2601.15621).
4. Minixhofer, C. et al. (2025). *TTSDS2*. [arXiv:2506.19441](https://arxiv.org/abs/2506.19441); Manku, R. R. et al. (2025). *EmergentTTS-Eval*. [arXiv:2505.23009](https://arxiv.org/abs/2505.23009); Tjandra, A. et al. (2025). *Meta Audiobox Aesthetics*. [arXiv:2502.05139](https://arxiv.org/abs/2502.05139).
5. Défossez, A. et al. (2024). *Moshi & Mimi*. [arXiv:2410.00037](https://arxiv.org/abs/2410.00037); Gong, Y. et al. (2026). *MOSS-Audio-Tokenizer*. [arXiv:2602.10934](https://arxiv.org/abs/2602.10934); Wu, H. et al. (Meta, 2026). *T-Mimi*. [arXiv:2601.20094](https://arxiv.org/abs/2601.20094).
6. He, H. et al. (2024/2025). *Emilia & Emilia-YODAS*. [arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907).
7. Sakshi, S. et al. (2024). *MMAU*. [arXiv:2410.19168](https://arxiv.org/abs/2410.19168); Kumar, S. et al. (2025). *MMAU-Pro*. [arXiv:2508.13992](https://arxiv.org/abs/2508.13992); Ma, Z. et al. (2025). *MMAR*. [arXiv:2505.13032](https://arxiv.org/abs/2505.13032).
8. Yan, R. et al. (2025). *URO-Bench* (EMNLP 2025 Findings). [arXiv:2502.17810](https://arxiv.org/abs/2502.17810); Zhao, F. et al. (2026). *HalluAudio*. [arXiv:2604.19300](https://arxiv.org/abs/2604.19300).
9. Lin, G.-T. et al. (2025/2026). *Full-Duplex-Bench v1–v3*. [arXiv:2503.04721](https://arxiv.org/abs/2503.04721), [arXiv:2510.07838](https://arxiv.org/abs/2510.07838), [arXiv:2604.04847](https://arxiv.org/abs/2604.04847).
10. Jain, D. et al. (2025). *VoiceAgentBench*. [arXiv:2510.07978](https://arxiv.org/abs/2510.07978); Ray, S. et al. (2026). *$\tau$-Voice*. [arXiv:2603.13686](https://arxiv.org/abs/2603.13686); Cekura Bench (`arXiv:2612.12131`).
11. Ye, J. et al. (2026). *VoiceGiraffe*. [arXiv:2605.27976](https://arxiv.org/abs/2605.27976); Gosai, A. et al. (2025). *Audio MultiChallenge*. [arXiv:2512.14865](https://arxiv.org/abs/2512.14865).
12. Li, C. et al. (2026). *URGENT 2026*. [arXiv:2601.13531](https://arxiv.org/abs/2601.13531); Wang, X. et al. (2026). *ASVspoof 5*. [arXiv:2601.03944](https://arxiv.org/abs/2601.03944); Plachouras, C. et al. (2026). *BEANS-Next*. [arXiv:2610.10663](https://arxiv.org/abs/2610.10663).
13. Kilgour, K. et al. (2019). *Fréchet Audio Distance*. [arXiv:1812.08466](https://arxiv.org/abs/1812.08466); Gui, A. et al. (2024). *`fadtk`*. [arXiv:2311.01616](https://arxiv.org/abs/2311.01616).
14. Manakul, P. et al. (2025). *AudioJudge*. [arXiv:2507.12705](https://arxiv.org/abs/2507.12705); Xiong, J. et al. (2026). *DEAF*. [arXiv:2603.18048](https://arxiv.org/abs/2603.18048); Jeon, J. et al. (2026). *ParaPairAudioBench*. [arXiv:2606.24648](https://arxiv.org/abs/2606.24648); VoiceJudge (`arXiv:2612.18832`); S2ST-VoiceEval (`arXiv:2612.14337`).
15. Geng, M. et al. (2026). *Qwen2-Audio Quantization Case Study*. [arXiv:2609.26823](https://arxiv.org/abs/2609.26823); Osakuade, O. & King, S. (2026). *Lexical Tone is Hard to Quantize*. [arXiv:2604.07467](https://arxiv.org/abs/2604.07467).
16. Medennikov, I. et al. (2025). *Streaming Sortformer*. [arXiv:2507.18446](https://arxiv.org/abs/2507.18446); Bisani, M. & Ney, H. (2004), *Bootstrap Estimates for Confidence Intervals in ASR Performance Evaluation* (ICASSP 2004).
17. ITU-R Recommendation BS.1534-3 (2015), *MUSHRA*; ITU-T P.800 / P.808.
18. 2026-12 新一代前沿评测追踪：`SpeechR`、`AcousticBench`（NeurIPS 2026）、`XARES-LLM`、`ProactiveAudioBench / ProVoice-Bench`、`SEA-SpeechBench` 与 Artificial Analysis Voice Arena / Speech Agent Arena（持续动态台账见 [`ecosystem.html`](../site/ecosystem.html)）。
