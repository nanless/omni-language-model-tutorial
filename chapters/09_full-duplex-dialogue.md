# 第 9 章 · 全双工对话、轮次预测与自然打断

🌐 **简体中文** ｜ [English](../chapters_en/09_full-duplex-dialogue.md)

前两部分已经打通了声学表征（第 0～3 章）与单流听说及多流全模态主干（第 4～8 章）。本章开启第三部分“实时对话与智能体系统篇”——在进入第四部分预训练与强化学习之前、不依赖任何强化学习公式——直面口语交互最难的一道门槛：**如何让模型像真人打电话一样一边听、一边说，在 200 毫秒级节拍内完成轮次交替、回馈附和与自然打断**。本章建立的五态状态机与轮次物理量，直接支撑[第 10 章](10_voice-agent-engineering.md)的语音智能体播放回滚，随后成为[第 13 章 §13.3.1 DuplexPO](13_audio-reinforcement-learning.md#sec-13-3-1)的优化目标。

先从一个日常反差建立直觉：**对讲机（半双工）vs. 电话通话（全双工）**。

- **对讲机式半双工级联（典型端到端冷场 `1,150 ms`）**：用户说完后必须熬过固定静音超时，系统才依次转写、思考、合成再播放。用户句中停顿半秒想词，系统就会抢话；系统播报时用户轻声应一句“嗯”，系统又误判为打断而骤停。
- **电话级原生全双工（实时双流延迟 `~200–320 ms`）**：双方共享同一条连续时间轴。用户说话时对方已在后台边听边预演回答；句中停顿时安静等候；插话“等等，改成明天”时对方在 `200 ms` 内收声并切入新意图。

把口语对话当成“套上语音外壳的回合制文本聊天”，正是对讲机僵硬感的总根源。建议读本章前，先打开零安装互动沙盒 **[Lab 4 · 全双工五态状态机与延迟实验室](../assets/readme/lab/lab04_duplex_latency_bargein.html)**，切换 `1,150 ms` 级联与 `320 ms` 双工预设，并点一次“立即打断 / 回馈词”按钮，用耳朵先建立体感。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 2b（Gate 2b）**，默认读者已了解第 3 章神经编解码器（如 Mimi `12.5 Hz` 码本）与第 6 章多流自回归主干；零依赖第 11～13 章公式。顺着 `Ch09 → Ch10 → Ch11 → Ch12 → Ch13 → Ch14` 线性阅读即可。
>
> - **首遍主干必读**：`§9.1–§9.3.2`、`§9.3.4–§9.3.5`、`§9.5`（人类轮次动力学、L0～L3 分层、五态机、声学 VAD 与语义 EOT，以及 Moshi、PersonaPlex-7B、MiniCPM-o 4.5 与五大开源范式）。
> - **二遍进阶选读**：`§9.3.3 [★★]`、`§9.4 [★★]`（PersonaPlex KV 钉住与 `440 Hz` 哨兵剖析、CTMC 风险率与 256 态 VAP，均已折叠为按需抽屉）。
>
> - **目录映射说明**：**仓库保留历史兼容性代码与音频目录结构，本章（第 9 章）对应物理路径为 `codes/chapters/ch11/`**；运行练习时推荐直接使用统一语义路由 `.venv/bin/python scripts/omni_lab.py run E09-YY --trace`，无需手记旧目录号。
> - **实验与试听入口**：全章纯 NumPy 算法核位于 [`duplex_state_machine.py`](../codes/chapters/ch11/core/duplex_state_machine.py) 与 [`vad_eot_hangover.py`](../codes/chapters/ch11/core/vad_eot_hangover.py)，18 题入口为 [`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py)，配套 10 段立体声试听 [`generate_ch11_audio.py`](../codes/chapters/ch11/examples/generate_ch11_audio.py) 与 2 段真实人声基线（LibriVox, PDM 1.0）。
> - **浏览器与手册衔接**：动手体验见 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html)，工程细节与实战见 [`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)、[`HB-07`](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) 与离线立体声校验 [`replay-duplex.md`](../docs/replay-duplex.md)。

> **最小操作指标盒 #4（先懂四条通话礼仪，再对号入座评测缩写；完整协议见[第 15 章](15_evaluation-benchmarks-selection.md)）**
>
> 1. **“我停顿想词，你别抢话” $\to$ 停顿接管率 $\mathrm{Pause\ TOR}\ (\downarrow)$**：用户在句中犹豫停顿时，系统误以为说完并抢占话语权的比例（越低越克制，常见划分含合成停顿与 CANDOR 真人对话）。
> 2. **“我轻声应‘嗯’，你别卡壳” $\to$ 回馈词指标组**：$\mathrm{BC\ TOR}\ (\downarrow)$ 测把用户“嗯/对”误作抢话的比例；$\mathrm{BC\ JSD}\ (\downarrow)$ 测相对真人附和节律的 Jensen–Shannon 散度；FDB v1.5 的 $\mathrm{BC\ Resumption}\ (\uparrow)$ 测跨过回馈流畅续说的比例。
> 3. **“我刚说完，你利落接上” $\to$ 平滑轮次指标**：$\mathrm{Smooth\ Turn\ TOR}\ (\uparrow)$ 测用户真说完后成功接话的比例；**轮次切换延迟** $\Delta_{\mathrm{turn}}\ (\downarrow)$ 测用户末音素结束到系统首音素响起的等待时长。
> 4. **“我插话改口，你立刻让路” $\to$ 打断管理指标**：$\mathrm{Interruption\ TOR}\ (\uparrow)$ 测真插话时果断退让的比例；$\Delta_{\mathrm{int}}\ (\downarrow)$ 测退让后回应新意图的耗时；**语义连贯分**（$0$～$5$，$\uparrow$）测打断后回答是否切题。
> 5. **评测边界**：*Mind the Gap!*（`arXiv:2502.15919`）发现 20 项静态基准对语音交互偏好的预测力有限；该研究未测合成音质 MOS 与通话满意度的关系。评测全双工交接必须同步双声道时钟并记录精确时刻。

### 本章要点快速索引

| 本章要点 | 对应公式 | 对应配图 | 对应练习 |
|---|---|---|---|
| 会话轮次动力学（TCU/TRP）、五态状态机与重叠判别（[§9.1](#sec-9-1)） | 式 (9-1) ～ 式 (9-5) | 图 45、图 116、图 46、图 118 | [`E09-01`](#e09-01)、[`E09-05`](#e09-05)、[`E09-06`](#e09-06) |
| 声学 VAD 施密特滞回、自适应 EOT 与前端回声/回滚（[§9.2](#sec-9-2)） | 式 (9-6) ～ 式 (9-10) | 图 159、图 47、图 150 | [`E09-02`](#e09-02) ～ [`E09-04`](#e09-04)、[`E09-07`](#e09-07)、[`E09-08`](#e09-08) |
| Moshi、PersonaPlex、MiniCPM-o 4.5 与五大开源时序范式（[§9.3](#sec-9-3)） | 式 (9-11) ～ 式 (9-21) | 图 48、图 117、图 9-SVG-1 | [`E09-09`](#e09-09) ～ [`E09-15`](#e09-15) |
| CTMC 风险率、VAP 256 态投影、FDB 前沿与许可合规（[§9.4–§9.5](#sec-9-4)） | 式 (9-22) ～ 式 (9-25) | 图 49、图 9-SVG-2 | [`E09-16`](#e09-16) ～ [`E09-18`](#e09-18) |

### 本章核心符号速查

| 符号 | 含义与工程角色 | 单位 / 取值范围 |
|---|---|---|
| $\Delta_{\mathrm{TRP}},\ T_{\mathrm{plan}},\ T_{\mathrm{lead}}$ | 人类众数接话间隙、大脑规划耗时、前瞻提前量 | $\mathrm{ms}$；典型 $200 / 600 / 400\ \mathrm{ms}$ |
| $s_t,\ v^{(\mathrm{usr})}_t,\ r^{(\mathrm{sys})}_t$ | 五态状态、用户声学活跃标志、系统待播余量 | 五态之一；$\{0,1\}$；非负整数帧 |
| $c^{\mathrm{wait}}_t,\ c^{\mathrm{ov}}_t,\ c^{\mathrm{int}}_t$ | 犹豫等待、总重叠、连续高打断意图帧计数器 | 非负整数帧；上限 $K_{\mathrm{wait}}, K_{\mathrm{bc}}, K_{\mathrm{int}}$ |
| $S_{\mathrm{barge}},\ D_{\mathrm{ov}},\ g_{\mathrm{onset}}$ | 综合抢话打断得分、重叠时长、起音能量斜率 | $[0,1]$；$\mathrm{ms}$；$\mathrm{dB}/100\mathrm{ms}$ |
| $\Delta_{\mathrm{hang}},\ N_{\mathrm{hang}},\ H_{\mathrm{ms}}$ | 尾挂延迟税、尾挂保持帧数、VAD 帧移时长 | $\mathrm{ms}$；非负整数；$\mathrm{ms}$ |
| $p_{\mathrm{eot}},\ \tau_{\mathrm{end}},\ \gamma$ | 综合话轮完成概率、自适应静音窗、曲率指数 | $[0,1]$；$[\tau_{\min}, \tau_{\max}]\ \mathrm{ms}$；$\gamma > 0$ |
| $f_r,\ \Delta_a,\ W_t,\ \tilde{c}^{(s)}_{t,q}$ | 帧率、声学码本偏移、内心独白文本、双流错位码元 | `12.5 Hz`；$\{1,2\}$；离散 token / 码元 |
| $\mathbf{I}_k,\ \mathbf{O}_k,\ g_k$ | 1 Hz TDM 视听感知包、输出块与主动门控 token | `76` 感知 token；`{"<SPEAK>","<LISTEN>"}` |
| $L_a,\ T_c,\ \mathrm{RTT}_{\max}$ | SyncLLM 前瞻块数、同步块长、最大无卡顿往返时延 | 正整数；`160–240 ms`；$\mathrm{ms}$ |

---

<a name="sec-9-1"></a>

## 9.1 人类对话轮次动力学与全双工架构分层

单纯压缩 ASR、LLM 与 TTS 的单点推理延迟，并不能自动换来自然通话。要设计合格的全双工语音系统，必须先弄清楚真人在 200 毫秒间隙内如何做到既少冷场、又少碰撞。

<a name="sec-9-1-1"></a>

### 9.1.1 人类 TRP 轮次切换规律与 200 ms 认知悖论

Sacks、Schegloff 与 Jefferson（1974）在**会话分析（Conversation Analysis, CA）**中指出，人类对话并非由中央调度器轮流发令牌，而是双方实时协商维持的一串**轮次构造单元（Turn-Constructional Unit, TCU）**；每个 TCU 的潜在结尾就是一个**转换相关位置（Transition-Relevance Place, TRP）**，即合法交接话语权的窗口。

用一句订票通话直观区分“非 TRP”与“TRP”：

> 用户：“我想把明天去上海的航班改到……【停顿 `450 ms`，语法未闭合 $\to$ **非 TRP**】嗯，上午十点。”【句法完整 + 尾音降调 $\to$ **`TCU` 结尾 = `TRP`**】

听话者判断 TRP 并非只靠静音长度，而是并行融合三条线索：**句法完整度**（上例“改到……”宾语悬空，停顿 `500 ms` 也不是 TRP）、**韵律线索**（句尾常见自然落调、末音节拉长与声带放松带来的轻微**嘎裂声**，即 `creaky voice`，而句中停顿音高常平直拖长）以及**语用完整度**（提问或改签意图是否交代清楚）。

Stivers 等人（2009，*PNAS*）对全球 10 种自然语言的大规模实测表明，各语种的**众数间隔（modal inter-turn offset，即所有轮次里出现次数最多、分布主峰所在的位置）均集中在约 $200\ \mathrm{ms}$ 附近**，并在 $0\ \mathrm{ms}$ 左侧伴随 $10\%$～$15\%$ 的无间隙衔接与**负偏移**（对方尾音尚未完全落地、接话者已提前开口造成的轻微重叠，间隔记为负数）。这引出了 Levinson（2016）的 **200 ms 认知悖论**：大脑从理解意图、选词到编排音系，内部语言规划就需约 `600 ms`；若再计入约 `50 ms` 的声带起振与构音器官起动余量，总生理启动口径达 `600–650 ms`。如果等到对方彻底闭嘴才开始思考，接话间隔将远大于 `200 ms`；因此真人只能在对方还在说尾音时就提前在后台并行构思回复。

$$\Delta_{\mathrm{reactive}} \ge T_{\mathrm{plan}} + T_{\mathrm{init}} \approx 600\ \mathrm{ms} \gg \Delta_{\mathrm{TRP}} \approx 200\ \mathrm{ms} \tag{9-1}$$

> **符号速译**：$\Delta_{\mathrm{reactive}}$ 为等对方完全闭嘴后才启动思考的被动反应延迟；$T_{\mathrm{plan}}$ 为大脑内部语言规划耗时（约 `600 ms`）；$T_{\mathrm{init}}$ 为发声器官起动余量（简化口径取 `0 ms` 得 `600 ms` 下界，生理实测取 `50 ms` 得 `650 ms` 口径）；$\Delta_{\mathrm{TRP}}$ 为跨语言真人轮次交接众数间隔（约 `200 ms`）。

由式 (9-1) 推出，听话者在对方尚未停口时必须提前 $T_{\mathrm{lead}}$ 毫秒在后台并发构思回复：

$$T_{\mathrm{lead}} = T_{\mathrm{plan}} + T_{\mathrm{init}} - \Delta_{\mathrm{TRP}} \tag{9-2}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\Delta_{\mathrm{reactive}}$ | 目标 | 听到对方闭嘴后才启动思考的被动接话间隔 | 标量，单位 $\mathrm{ms}$，下界约 $600$～$650\ \mathrm{ms}$ |
| $T_{\mathrm{plan}}$ | 物理量 | 大脑从理解、选词到编排音系的语言规划耗时 | 标量，单位 $\mathrm{ms}$，人类典型约 $600\ \mathrm{ms}$ |
| $T_{\mathrm{init}}$ | 物理量 | 声带起振与构音器官启动余量 | 非负标量，单位 $\mathrm{ms}$，简化取 $0$，实测约 $50\ \mathrm{ms}$ |
| $\Delta_{\mathrm{TRP}}$ | 目标 | 真人轮次交接的跨语言众数间隙 | 标量，单位 $\mathrm{ms}$，典型值约 $200\ \mathrm{ms}$ |
| $T_{\mathrm{lead}}$ | 结果 | 听话者在对方停口前必须提前起跑的预规划时长 | 标量，单位 $\mathrm{ms}$，$T_{\mathrm{lead}} > 0$ 表示并发重叠 |

下表按两种生理口径对照代入式 (9-2) 的手算结果（`E09-01` 在 $N = 2{,}000$ 轮跨语言混合分布上复现：众数 `212.5 ms`、中位数 `190.5 ms`、`0～400 ms` 占 `77.0%`，负偏移提前重叠占 `12.95%`）：

| 计算口径 | 总启动耗时 $T_{\mathrm{plan}} + T_{\mathrm{init}}$ | 提前起跑时长 $T_{\mathrm{lead}}$（取 $\Delta_{\mathrm{TRP}}=200\ \mathrm{ms}$） | 占脑内规划 $T_{\mathrm{plan}}$ 比例 |
|---|---|---|---|
| **简化口径（忽略起动余量，$T_{\mathrm{init}}=0\ \mathrm{ms}$）** | `600 + 0 = 600 ms` | `600 - 200 =` **`400 ms`** | **`66.67%`**（总耗时的 `66.67%`） |
| **生理口径（含发声起动，$T_{\mathrm{init}}=50\ \mathrm{ms}$）** | `600 + 50 = 650 ms` | `650 - 200 =` **`450 ms`** | **`75.00%`**（总耗时的 `69.23%`） |

> **失效边界**：当用户表达包含高复杂度临时计算或情绪急停时，$T_{\mathrm{plan}}$ 会显著高于 `600 ms`，此时即便真人也会通过“嗯……让我想一下”等填充语（filler）而非硬压静默间隔来接管话轮。

![图45 人类跨语言轮次转换间隔（TRP）分布与 600 ms 预规划认知悖论](../figures/fig45_ch09_trp_human_gap_hist.png)

**三步读懂图 45**：

1. **左栏 `(a)` 看直方图与四条竖线**：人类真实间隔主峰紧贴 `190 ms`（蓝实线），`0–400 ms` 囊括 `77.0%` 轮次，左侧绿区还有 `13.0%` 提前重叠；`L2 原生双流 (265 ms)` 紧贴主峰，`L1 边车 (520 ms)` 已滑出主峰，而 `L0 级联 (1050 ms)` 彻底落到尾部之外。
2. **右栏 `(b)` 以 $t = 0$（用户停口）分界**：人类与 `L2 PersonaPlex 实验版` 把预规划或双流同步藏在 $t < 0$ 区间，停口后只暴露 `+200 ms` 或 `+70 ms` 发声段；`L1 Freeze-Omni`（`520 ms`）与 `L0 传统级联`（`1080 ms`）则拖到 $t > 0$ 才起跑。
3. **盯住右端 `1000 ms 掉线疑虑线`**：一旦静默跨过 `1 秒`，人类会追问“喂？在听吗？”，随即与迟到的模型回复相撞。面对面交谈还会耦合视线与点头（如 Meta **Seamless Interaction**，`arXiv:2506.22554`，超 `4,000` 小时面对面双人音视频语料，视觉延伸见[第 19 章](19_embodied-av-avatars-gui-agents.md)）。

<a name="sec-9-1-2"></a>

### 9.1.2 交互演进四阶段与 Lu 等人 L0～L3 全双工架构分层

从 2020 到 2026 年，语音交互依次跨越四类形态：

- **半双工按住说话（PTT）**：收发互斥、零误断，但每次开口都要按键，操作摩擦大。
- **静音端点回合制（Half-Duplex VAD）**：系统播报期屏蔽麦克风，依赖固定 `500–1,000 ms` 静音窗，必然在句中抢话与句末冷场间两难。
- **可打断流式交互（Barge-In Streaming）**：支持非对称监听插话，把 V2V 延迟压至 `350–800 ms`，但仍难以区分礼貌附和与真实抢话。
- **原生全双工（Native Full-Duplex）**：双方共享连续时钟，支持重叠发言与 `<300 ms` 自然接话。

工业界常把“可打断级联”与“原生双流神经网络”混称“全双工”。Lu 等人（2026，`arXiv:2606.19453`，EMNLP 2026 主会）提出形式化三维分类框架，把全双工拆为三个正交维度：

- **维度 1 · L0～L3 架构层级（控制面落在软件栈哪一层）**：
   - **L0（外置工程控制层）**：语言模型保持半双工，靠外挂 VAD、EOT、AEC 与清队列拼出交互（如 LiveKit / Pipecat 级联）；可观测强、护栏稳，但跨模块跳数多且丢失声学副语言。
   - **L1（专用状态预测层）**：如 **Freeze-Omni**（`2411.00774`）在冻结主干隐状态上接分类头，**FlexDuo**（`2502.13472`）在外部以历史与音频滑窗预测动作并过滤输入。
   - **L2（token/块级同步双流层）**：在同一时钟步 $t$ 上把用户音频流 $\mathbf{c}^{(\mathrm{usr})}_t$ 与系统输出流 $(\mathbf{c}^{(\mathrm{sys})}_t, W_t)$ 并排建模，如 `12.5 Hz` 的 **Moshi / PersonaPlex-7B**、`1 Hz` 时分复用的 **MiniCPM-o 4.5**，以及免码本连续块流 **SALMONN-omni**（`2505.17060`，按综述归属 `L2`）。
   - **L3（连续共享对话潜状态层）**：可以把它想象成对话双方**共用一块连续刷新的黑板**——不再像 L2 那样按固定拍子往纸上轮流写离散 token，而是把双方的声学信号与实时意图融进同一块连续演化的隐状态黑板；截至 `2026-12-25` 尚无已发表系统落入 `L3`。
- **维度 2 · 三维交互标签表（$T \times I \times R$）**：用“时序 $T$ × 意图 $I$ × 系统响应 $R$”三列标签把日常通话里的交互事件准确归类，替代模糊的“打断/没打断”二分法：

| 日常通话场景 | 时序标签 $T$ | 意图标签 $I$ | 系统响应标签 $R$ |
|---|---|---|---|
| 系统播报时，用户轻声应一句“嗯/对” | `overlap`（双人重叠） | `backchannel`（礼貌回馈） | `keep_speaking`（继续播报不卡壳） |
| 系统播报时，用户急促插话“等等，改明天” | `overlap`（双人重叠） | `barge_in`（真实抢话） | `yield_and_rollback`（停播退让并回滚） |
| 用户说到一半停顿想词“改到……嗯” | `gap`（出现静音间隙） | `hesitation`（句中犹豫） | `hold_wait`（静默等候不抢话） |

- **维度 3 · 五态决策状态机（5-State Decision FSM）**：用 **`IDLE`**、**`LISTEN`**、**`WAIT`**、**`SPEAK`**、**`DUAL`** 五态取代粗糙的二态切换。

![图116 全双工 L0～L3 控制面下沉光谱与五态交互状态机（含 WAIT 到 LISTEN 回切）](../figures/fig116_concept_l0_l3_duplex_levels.png)

**三步读懂图 116**：

1. **上栏 `(a)` 看控制面下沉方向**：从左到右为 `L0 外置级联`（`550–1200 ms`）、`L1 隐态边车`（`300–500 ms`）、`L2 双流同步`（`80 ms` 锁步或 `1 Hz` TDM）到 `L3 连续潜态`；越往左工程透明、护栏易接，越往右延迟越低、韵律保留越完整。
2. **下栏 `(b)` 沿 `①→②→③→④` 走主线**：`① VAD 起音` 从 `IDLE` 入 `LISTEN`；`② 短停顿` 入 `WAIT` 犹豫缓冲，用户续说则沿蓝色虚线 **`WAIT → LISTEN`** 零抢话返回；确认 `③ EOT 闭合` 进入 `SPEAK`。
3. **底部 `④ 用户插话` 进入 `DUAL` 仲裁**：短促回馈“嗯”走绿弧返回 `SPEAK` 不断流；持续 $\ge 2$ 帧的强插话走红箭头直切 `LISTEN` 并清队列回滚。

<a name="sec-9-1-3"></a>

### 9.1.3 五态状态机转移与四类重叠事件判别

为什么必须把 `LISTEN / SPEAK` 二态扩成五态？因为二态机面对两种日常场景必然失效：用户句中停顿思考时，一闭嘴就在“立刻抢话”与“僵死等待”间两难；系统播报时用户轻应“嗯”，麦克风听见人声就立刻掐断系统。先用 5 行白话“房间比喻表”认全五个状态的分工：

| 状态名 | 房间比喻 | 谁在发声 | 系统当前动作与职责 |
|---|---|---|---|
| **`IDLE`** | 空房间 | 双方都安静 | 挂机待命，一听见用户开口就推门进入 `LISTEN` |
| **`LISTEN`** | 专心听讲室 | 仅用户说话 | 实时收听并理解用户意图，不插嘴 |
| **`WAIT`** | 静默缓冲室 | 双方暂时安静 | 用户停顿后先观察：若续说就退回 `LISTEN`，确认说完才去 `SPEAK` |
| **`SPEAK`** | 正常发言室 | 仅系统播报 | 顺畅播放回复音频，逐帧扣减待播余量 $r^{(\mathrm{sys})}_t$ |
| **`DUAL`** | 并行观察室 | 双方同时发声 | 系统边说边甄别：若只是“嗯/对”就回 `SPEAK` 续讲，确认抢话才清队列退回 `LISTEN` |

在这五个房间之间切换，依靠三支按帧更新的简单计数器避免单帧误判，先把更新规则浓缩成这张 3 行小抄表：

| 计数器 | 加 1 触发条件 | 归 0 条件 | 门限与工程职责 |
|---|---|---|---|
| **犹豫等待 $c^{\mathrm{wait}}_t$** | 处于 `LISTEN/WAIT` 且静默（$v^{(\mathrm{usr})}_t=0$） | 用户续说或系统切入 `SPEAK` | 达 $K_{\mathrm{wait}}$ 强制交权，防长静默死等 |
| **总重叠 $c^{\mathrm{ov}}_t$** | 处于 `SPEAK/DUAL` 且用户发声（$v^{(\mathrm{usr})}_t=1$） | 用户停声（$v^{(\mathrm{usr})}_t=0$） | 超 $K_{\mathrm{bc}}$ 强制退让保底，防意图漏判霸麦 |
| **连续强打断 $c^{\mathrm{int}}_t$** | 重叠期间且打断意图达标（$p^{\mathrm{int}}_t \ge \theta_{\mathrm{int}}$） | 任一帧跌破阈值或用户停声 | 连满 $K_{\mathrm{int}}$ 帧触发退让回滚，挡单帧杂音 |

这套设计构成**双计数器双保险**：$c^{\mathrm{int}}_t$ 要求连续 $K_{\mathrm{int}} = 2$ 帧高意图才判抢话，挡住偶发杂音误停；即便语义模型漏判，只要持续重叠超过 $K_{\mathrm{bc}} = 6$ 帧（`480 ms`，超出常规回馈时长上限），$c^{\mathrm{ov}}_t$ 的超时封顶也会强制退让。

从空闲态 `IDLE` 出发，检测到用户活跃 $v^{(\mathrm{usr})}_t = 1$ 即迁入 `LISTEN`，否则保持 `IDLE`。处于 `LISTEN` 或 `WAIT` 时的转移规则为（式中逻辑符 **$\lor$ 表示“或者”**，两条件满足其一即触发）：

$$
s_{t} = \begin{cases}
\mathrm{LISTEN}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 1, \\
\mathrm{SPEAK}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ \big(p_{\mathrm{eot},t} \ge \theta_{\mathrm{eot}} \lor c^{\mathrm{wait}}_t \ge K_{\mathrm{wait}}\big), \\
\mathrm{WAIT}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ p_{\mathrm{eot},t} < \theta_{\mathrm{eot}},\ c^{\mathrm{wait}}_t < K_{\mathrm{wait}}.
\end{cases} \tag{9-3}
$$

> **符号速译**：$s_t$ 为第 $t$ 帧的五态之一；$v^{(\mathrm{usr})}_t = \mathbb{I}[p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{vad}}]$ 为用户声学活跃二值指示；$p_{\mathrm{eot},t}$ 与 $\theta_{\mathrm{eot}}$ 为语义端点概率及提交阈值；$c^{\mathrm{wait}}_t$ 与 $K_{\mathrm{wait}}$ 为连续静默步数及等待上限。

从 `SPEAK` 或 `DUAL` 出发时，按上述规则更新 $c^{\mathrm{ov}}_t$ 与 $c^{\mathrm{int}}_t$；未触发中止时待播余量逐帧递减为 $r^{(\mathrm{sys})}_t = \max(0, r^{(\mathrm{sys})}_{t-1} - 1)$，转移规则如下：

$$
s_{t} = \begin{cases}
\mathrm{LISTEN}\ (\text{flush + rollback}), & v^{(\mathrm{usr})}_t = 1,\ \big(c^{\mathrm{int}}_t \ge K_{\mathrm{int}} \lor c^{\mathrm{ov}}_t > K_{\mathrm{bc}}\big), \\
\mathrm{DUAL}\ (\text{keep speaking}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{LISTEN}\ (\text{speak ended}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t = 0, \\
\mathrm{SPEAK}\ (\text{BC-through}), & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{IDLE}, & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t = 0.
\end{cases} \tag{9-4}
$$

> **五态仲裁三句优先级口诀（$\lor$ 读作“或者”）**：① **先判强插与超时**：只要用户出声且连续高意图达标（$c^{\mathrm{int}}_t \ge K_{\mathrm{int}}$）**或者**总重叠超时（$c^{\mathrm{ov}}_t > K_{\mathrm{bc}}$），立刻清队列回滚退回 `LISTEN`；② **再看能否边听边说**：若用户仅轻声附和未触线，且系统还有待播余量（$r^{(\mathrm{sys})}_t > 0$），切入 `DUAL` 不断流（余量已空则顺势回 `LISTEN`）；③ **用户收声看余量**：用户一旦停声，系统还有余量就平滑回 `SPEAK` 续讲，播完则回到 `IDLE`。

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $s_t,\ v^{(\mathrm{usr})}_t$ | 状态/输入 | 当前对话状态与用户声学活跃二值标志 | $s_t\in\{\mathrm{IDLE,LISTEN,WAIT,SPEAK,DUAL}\}$；$v^{(\mathrm{usr})}_t\in\{0,1\}$ |
| $p^{(\mathrm{usr})}_t,\ \theta_{\mathrm{vad}},\ \mathbb{I}[\cdot]$ | 输入/门限 | 用户声学语音概率、VAD 激活门限与二值示性函数 | $p^{(\mathrm{usr})}_t\in[0,1]$；$\theta_{\mathrm{vad}}\in(0,1)$（默认 `0.50`）；$\mathbb{I}[\cdot]\in\{0,1\}$，满足 $v^{(\mathrm{usr})}_t=\mathbb{I}[p^{(\mathrm{usr})}_t\ge\theta_{\mathrm{vad}}]$ |
| $p_{\mathrm{eot},t},\ p^{\mathrm{int}}_t$ | 输入 | 当前步的话轮结束概率与抢话打断意图得分 | 标量 $\in[0,1]$；对应阈值 $\theta_{\mathrm{eot}}=0.65,\ \theta_{\mathrm{int}}=0.60$ |
| $c^{\mathrm{wait}}_t,\ c^{\mathrm{ov}}_t,\ c^{\mathrm{int}}_t$ | 状态 | 犹豫等待、总重叠与连续高打断意图帧计数器 | 非负整数帧；上限取 $K_{\mathrm{wait}}=8,\ K_{\mathrm{bc}}=6,\ K_{\mathrm{int}}=2$ |
| $r^{(\mathrm{sys})}_t$ | 状态 | 系统待播音频剩余帧数 | 非负整数帧（`80 ms`/帧），打断清零 |

> **30 秒代入验算**：取帧率 $f_r = 12.5\ \mathrm{Hz}$（`80 ms`/帧）、$\theta_{\mathrm{vad}}=0.50,\ \theta_{\mathrm{eot}}=0.65,\ \theta_{\mathrm{int}}=0.60$ 与 $K_{\mathrm{int}}=2,\ K_{\mathrm{bc}}=6,\ K_{\mathrm{wait}}=8$（对应 `E09-05` 共 22 帧 `1.76 s` 轨迹）：
>
> - $t \in [5,8]$（`320 ms` 犹豫，$p_{\mathrm{eot}}=0.20$）：$c^{\mathrm{wait}}$ 升至 `4 < 8`，稳守 `WAIT` 实现 **`0` 次误抢**，随后 $t=9$ 丝滑回切 `LISTEN`（二态基线在 $t=7$ 发生 `2` 帧误抢）；
> - $t=11$（$p_{\mathrm{eot}}=0.88 \ge 0.65$）：立刻入 `SPEAK` 装填 $r^{(\mathrm{sys})}=14$；$t \in [14,16]$（`240 ms` 轻声“嗯”，$p^{\mathrm{int}}=0.18$）：$c^{\mathrm{ov}}=3 \le 6,\ c^{\mathrm{int}}=0$，进 `DUAL` 边听边说并在 $t=17$ 回到 `SPEAK` 完成 **`1` 次回馈穿越**（二态基线当场误停）；
> - $t \in [19,20]$（强插“等等！”，$p^{\mathrm{int}}=0.85$）：$t=20$ 时 $c^{\mathrm{int}}=2 \ge K_{\mathrm{int}}$，触发 **`1` 次果断退让 + 回滚**并清空 $r^{(\mathrm{sys})}=0$。

<details data-pdf-mode="open-compact">
<summary>退化极限自检与 22 帧完整追踪表（式 9-3 ～ 9-4）</summary>

- **退化极限**：若令 $K_{\mathrm{wait}} = 0$ 且 $K_{\mathrm{int}} = 1,\ \theta_{\mathrm{int}} = 0$，则 `WAIT` 与 `DUAL` 彻底消失，单帧静默即切入发声，在 `E09-05` 犹豫期（`t=5..8`）触发全部 `4` 帧误抢；若改为固定 3 帧静音定时（等价于 $K_{\mathrm{wait}} = 3,\ \theta_{\mathrm{eot}} > 1$），则精确复现 `E09-05` 二态基线的 `2` 帧误抢与 `1` 次回馈误中止。

| 帧段（`80 ms`/帧） | 观测 $(p^{(\mathrm{usr})}_t, p_{\mathrm{eot},t}, p^{\mathrm{int}}_t)$ | 计数器 $(c^{\mathrm{wait}}, c^{\mathrm{ov}}, c^{\mathrm{int}}, r^{(\mathrm{sys})})$ | 朴素二态 VAD | 五态 FSM |
|---|---|---|---|---|
| $t \in [0, 1]$ | 静默 $(0.05, 0.00, 0.00)$ | $(0, 0, 0, 0)$ | `IDLE` | `IDLE` |
| $t \in [2, 4]$ | 开口 $(0.90, 0.10, 0.00)$ | $(0, 0, 0, 0)$ | `LISTEN` | `LISTEN` |
| $t \in [5, 8]$ | `320 ms` 犹豫 $(0.10, 0.20, 0.00)$ | $c^{\mathrm{wait}}: 1\to 4$ | $t=7$ 误抢 `SPEAK` | 守 **`WAIT`**，0 误抢 |
| $t \in [9, 10]$ | 续说 $(0.88, 0.25, 0.00)$ | $c^{\mathrm{wait}}\to 0$ | 碰撞中止 | **`WAIT→LISTEN`** |
| $t = 11$ | TRP 闭合 $(0.08, 0.88, 0.00)$ | $r^{(\mathrm{sys})}=14$ | 仍等（$c^{\mathrm{wait}}=1$） | 立刻 **`SPEAK`** |
| $t \in [12, 13]$ | 正常播报 $(0.06, 0.00, 0.00)$ | $c^{\mathrm{ov}}=0,\ r^{(\mathrm{sys})}: 13\to 12$ | $t=13$ 迟到入 `SPEAK` | 稳在 **`SPEAK`** 逐帧扣减 |
| $t \in [14, 16]$ | 轻声“嗯” $(0.82, 0.00, 0.18)$ | $c^{\mathrm{ov}}: 1\to 3,\ c^{\mathrm{int}}=0,\ r^{(\mathrm{sys})}: 11\to 9$ | $t=14$ 误中止 | **`DUAL`** 不断流 |
| $t \in [17, 18]$ | 回馈结束 $(0.06, 0.00, 0.00)$ | $c^{\mathrm{ov}}\to 0,\ r^{(\mathrm{sys})}: 8\to 7$ | 冷场死寂 | **`DUAL→SPEAK`** |
| $t \in [19, 21]$ | 强插“等等” $(0.92, 0.00, 0.85)$ | $t=20: c^{\mathrm{int}}=2,\ r^{(\mathrm{sys})}\to 0$ | 滞留 `LISTEN` | 退回 **`LISTEN`** + 回滚 |

</details>

要给式 (9-4) 提供可靠的打断意图得分，系统必须先在低算力层分清原始能量 VAD 眼中几乎一样的**四类重叠事件**：非打断性回馈词（“嗯/对”，`150–450 ms`，起音平缓）、真实抢话打断（“等一下”，起音陡峭或持续 `>450 ms`）、环境瞬态噪声（咳嗽/拍桌）以及远场旁白（近场 $\mathrm{SNR} < 3.0\ \mathrm{dB}$）。其中**谐波度 $\eta_{\mathrm{harm}}$** 的物理直觉很简单：真人声带周期振动时，频谱上会出现像梳子齿一样整齐等距的谐波峰（$\eta_{\mathrm{harm}}$ 接近 `0.7～0.9`）；咳嗽或拍桌是杂乱的非周期冲击，频谱不成梳状（$\eta_{\mathrm{harm}} < 0.35$）。

在 [`vad_eot_hangover.py`](../codes/chapters/ch11/core/vad_eot_hangover.py) 中，重叠事件先过两道廉价物理硬门控（$\eta_{\mathrm{harm}} < 0.35$ 判环境噪声直接给 `0.05`；$\mathrm{SNR} < 3.0\ \mathrm{dB}$ 判远场旁白直接给 `0.15`），通过后再把时长 $D_{\mathrm{ov}}$ 与起音能量斜率 $g_{\mathrm{onset}}$ 换算成 `0～1` 线性百分制得分：

$$f_{\mathrm{dur}}(D_{\mathrm{ov}}) = \mathrm{clip}\!\left(\frac{D_{\mathrm{ov}} - 250}{350},\, 0,\, 1\right), \qquad f_{\mathrm{slope}}(g_{\mathrm{onset}}) = \mathrm{clip}\!\left(\frac{g_{\mathrm{onset}} - 6}{14},\, 0,\, 1\right)$$

其中 $D_{\mathrm{ov}}$ 为重叠时长（$\mathrm{ms}$），$g_{\mathrm{onset}}$ 为起音能量斜率（$\mathrm{dB}/100\mathrm{ms}$）。这两把线性百分制标尺非常直观：持续时长不足 `250 ms`（典型短附和）记 `0` 分，超过 `250 + 350 = 600 ms` 记满分 `1`，中间线性递增；起音能量爬坡低于 `6 dB/100ms` 记 `0` 分，高于 `6 + 14 = 20 dB/100ms`（急促大声插话）记满分 `1`。随后按 `0.40 / 0.25 / 0.35` 权重合成综合打断得分（阈值 `0.55`）：

$$S_{\mathrm{barge}} = 0.40\,f_{\mathrm{dur}}(D_{\mathrm{ov}}) + 0.25\,f_{\mathrm{slope}}(g_{\mathrm{onset}}) + 0.35\,\big(1 - p_{\mathrm{lex\text{-}bc}}\big) \tag{9-5}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $S_{\mathrm{barge}}$ | 目标 | 综合抢话打断得分（$\ge 0.55$ 触发退让回滚） | 标量 $\in[0,1]$；未过前置门控直接输出 `0.05`/`0.15` |
| $D_{\mathrm{ov}},\ f_{\mathrm{dur}}$ | 输入/映射 | 重叠持续时长与 `250～600 ms` 线性归一化得分 | $D_{\mathrm{ov}}$ 单位 $\mathrm{ms}$；$f_{\mathrm{dur}}\in[0,1]$ |
| $g_{\mathrm{onset}},\ f_{\mathrm{slope}}$ | 输入/映射 | 起音能量斜率与 `6～20 dB/100ms` 线性归一化得分 | $g_{\mathrm{onset}}$ 单位 $\mathrm{dB}/100\mathrm{ms}$；$f_{\mathrm{slope}}\in[0,1]$ |
| $p_{\mathrm{lex\text{-}bc}}$ | 输入 | 词表/声学属于“嗯/对”等回馈词的先验概率 | 标量 $\in[0,1]$，越接近 $1$ 越不触发打断 |

下表按 `E09-06` 逐项展开四类重叠事件的硬门控检查与分步算分：

| 重叠事件与输入参数 | 物理硬门控（$\eta_{\mathrm{harm}} / \mathrm{SNR}$） | 分项得分 $f_{\mathrm{dur}} / f_{\mathrm{slope}} / (1-p_{\mathrm{lex\text{-}bc}})$ | 综合 $S_{\mathrm{barge}}$ 与决策 |
|---|---|---|---|
| **轻声回馈“嗯”**（`280 ms, 7.0 dB/100ms, p_bc=0.92`） | `0.80 / 14.0 dB`（通过） | `30/350 = 0.0857` / `1/14 = 0.0714` / `0.08` | **`0.0801`** `< 0.55` $\to$ `CONTINUE_DUAL` |
| **强力打断“等等”**（`520 ms, 18.0 dB/100ms, p_bc=0.05`） | `0.82 / 16.0 dB`（通过） | `270/350 = 0.7714` / `12/14 = 0.8571` / `0.95` | **`0.8554`** $\ge 0.55$ $\to$ `YIELD_AND_ROLLBACK` |
| **远场旁白**（`900 ms, 1.2 dB SNR, η=0.72`） | `SNR 1.2 < 3.0 dB`（拦截） | 未进入加权公式，直接赋予保守低分 | **`0.1500`** `< 0.55` $\to$ 忽略旁白 |
| **咳嗽噪声**（`190 ms, 22.0 dB/100ms, η=0.18`） | `η 0.18 < 0.35`（拦截） | 未进入加权公式，直接赋予保守低分 | **`0.0500`** `< 0.55` $\to$ 忽略瞬态噪声 |

> **失效边界**：未消除的扬声器回声本身就是高谐波度（`>0.7`）、高近场信噪比的清晰人声，会直接穿透式 (9-5) 两道前置门控并触发虚假自打断（因此 §9.2.3 必须前置 AEC）；此外，对重度口吃（停顿 `>1.5 s`）或极短单字急停（如 `180 ms` 喊“停”），固定帧数 $K_{\mathrm{wait}}$ 与 $K_{\mathrm{int}}$ 也会失效，须配合紧急关键词快路径与说话人语速自适应（临床无障碍详见第 20 章）。

![图46 全双工五态机（IDLE/LISTEN/WAIT/SPEAK/DUAL）时间轴与状态转移轨迹](../figures/fig46_ch09_duplex_fsm_timeline.png)

**三步读懂图 46**：

1. **先看上栏 `(a)` 镜像波形**：蓝波在上代表用户 `Ch0`、红波在下代表系统 `Ch1`，顶部横标依次圈出 `① 犹豫 (WAIT, 250 ms)`、`② 回馈词 (DUAL→SPEAK, 300 ms)` 与 `③ 真打断 (DUAL→LISTEN, 220 ms)`。
2. **再对齐下栏 `(b)` 阶梯轨迹**：在 `t ≈ 1.4–1.65 s` 句中犹豫处守在 `WAIT` 后回落 `LISTEN`；在 `t ≈ 3.65–3.95 s` 轻声“嗯哼”处跳上 `DUAL` 且下方系统红波连续不断流，随后平稳回落 `SPEAK`。
3. **锁定 `t ≈ 5.4 s` 红虚线**：用户强插跨过确认门限，状态从 `DUAL` 垂直跌回 `LISTEN`，系统红波当场归零并触发上下文回滚。

![图118 非打断性回馈词（Backchannel）与抢话打断（Barge-In）的声学语义判别机制](../figures/fig118_concept_backchannel_vs_bargein.png)

**三步读懂图 118**：

1. **先看左栏两条上行波形**：上方绿波“嗯/对”短促平缓（`<350 ms`），下方红波“等等换一班…”高能持续；纯能量 VAD 仅靠响度容易把礼貌附和误杀成抢话。
2. **再看中下栏联合判别器**：融合声学韵律（时长、$f_0$、能量）与语义语用线索，输出打断置信度 $P_{\mathrm{barge}}$ 送入 `DUAL` 窗口仲裁。
3. **对照右侧两条分流轨迹**：分支 A（回馈保流）在虚线框内保持绿波不断流（恢复率可达 `93%`）；分支 B（真实抢话退让）在 `<100 ms` 内立断播音队列并转 `LISTEN`，顺接第 10 章已播毫秒回滚与任务升代。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1" data-sim-title="Lab 4 互动微模拟器：全双工五态 FSM、回馈穿越与延迟瀑布">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 4 全双工五态状态机与延迟瀑布实验室
      <span class="sim-embed-sub">切换 1,150 ms 级联与 320 ms 原生双工、三个端点预设（默认 VAD / FireRedVAD / Parakeet-Realtime-EOU），并拖动 VAD 静音等待（100–600 ms）与 RTT（20–200 ms）滑块观察 WAIT / DUAL 转移</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 4 咖啡馆噪声 + 回馈词反例剧本**：先切至 `1,150 ms` 级联预设并开启“咖啡馆噪声 + 回馈词”反例，观察纯能量 VAD 在用户轻声应“嗯”时误把播报腰斩；再切回 `320 ms` 原生全双工预设，验证五态机稳守 `DUAL` 穿越附和不断流，随后点击“立即打断”观察 `200 ms` 级清队列退让。

**听觉对照（Group A · 立体声听感任务先行，请戴双耳耳机并先调低音量）**：打开音频时盯紧**左耳 `Ch0`（用户）与右耳 `Ch1`（系统）**的接拍关系，按顺序完成三项听辨——① 对比 `01` 与 `02`，体会 `200 ms` 真人节拍 vs `1,200 ms` 对讲机冷场；② 对比 `03` 与 `04`，听清短阈值 VAD 如何在句中犹豫抢话撞车、而语义 EOT 守住 `WAIT` 零抢话；③ 听 2 段真人自然语流基线，感受自然换气微停顿为何极易骗过纯能量阈值：

| 试听链接 | 关键秒级听点 / 声学观察重点 | `Ch0` / `Ch1`（dBFS） | 一句话听觉结论 |
|---|---|---|---|
| [ch11_01_smooth_trp_200ms.wav](../codes/chapters/ch11/audio/ch11_01_smooth_trp_200ms.wav) | 左 `[0.10–1.35 s]` 落调 $\to$ 右 **`1.55 s`** 接话 | `-17.01` / `-16.62` | `200 ms` 间隙衔接干脆自然 |
| [ch11_02_sluggish_vad_1200ms.wav](../codes/chapters/ch11/audio/ch11_02_sluggish_vad_1200ms.wav) | 左 `[0.10–1.35 s]` 结束 $\to$ 右拖至 **`2.55 s`** | `-17.01` / `-20.55` | `1,200 ms` 静音冷场，对讲机感明显 |
| [ch11_03_hesitation_premature_cutoff.wav](../codes/chapters/ch11/audio/ch11_03_hesitation_premature_cutoff.wav) | 左 `[0.90–1.35 s]` 犹豫 $\to$ 右 **`1.20 s`** 抢话 | `-15.44` / `-18.96` | 短阈值 VAD 误切停顿，双耳 `[1.35–2.08 s]` 撞车 |
| [ch11_04_hesitation_eot_hold.wav](../codes/chapters/ch11/audio/ch11_04_hesitation_eot_hold.wav) | 左 `2.30 s` 说完 $\to$ 右 **`2.50 s`** 应答 | `-15.44` / `-20.65` | 语义 EOT 守住 `WAIT` 零抢话 |
| [rv_003_20.wav](../assets/audio/real_voice/rv_003_20.wav) / [rv_003_50.wav](../assets/audio/real_voice/rv_003_50.wav) | 真人自然语流（`20 s` / `50 s` 起，PDM 1.0） | 单声道实录 | 对照换气微停顿与句末降调，体会纯能量阈值的误切风险 |

> 音频生成参数说明：前 4 段双声道对照音频（`3.20 s`、`16 kHz`，共享导出增益 `0.923913`，未逐文件峰值归一，校验和见 [`MANIFEST.json`](../codes/chapters/ch11/audio/MANIFEST.json)）基于真实中文男声（`zh_male_clean.wav`）、女声（`zh_female_clean.wav`）与停顿录音（`en_conversational_pause.wav`）确定性拼接；后 2 段为 LibriVox *Sestinas* `003` 单声道实录（PDM 1.0，`2.40 s` / `16 kHz`）。

---

<a name="sec-9-2"></a>

## 9.2 声学 VAD、语义/韵律端点检测（EOT）与打断回滚机制

无论 L0 级联智能体还是需要外置护栏的混合架构，都离不开三条底层防线：**声学 VAD** 捕捉毫秒级声音起落，**语义与韵律 EOT** 区分“说完”与“在想”，**声学回声消除（AEC）与播报截断回滚**防止自打断死锁与历史污染。

<a name="sec-9-2-1"></a>

### 9.2.1 声学 VAD 谱系、施密特迟滞与尾挂延迟税

声学 VAD 只回答一个物理问题：**“当前这 `10–30 ms` 短帧里有没有人声？”** 早期 DSP 依靠能量、过零率（ZCR）与高斯混合模型（GMM），现代生产栈已全面转向轻量神经网络。下表对比截至 `2026-12-25` 的五款主流开源声学 VAD：

| VAD 引擎 | 架构与体量 | 帧移与性能特征（采样率） | 抗噪表现 | 开源许可与合规注意 |
|---|---|---|---|---|
| **WebRTC VAD** | 分频带 GMM + 能量/ZCR（纯 C） | `10/20/30 ms`，近零 CPU（`8–48 kHz`） | 偏弱（易误判键盘与音乐） | `BSD-3-Clause`（仅适合极窄遗留端） |
| **Silero VAD**（v4～v6） | 紧凑 DNN（ONNX / Wasm，`~1.9 MiB`） | `30 ms` 分块，单核 `< 1 ms`（`8/16 kHz`） | 高（覆数千语种与复杂噪声） | **`MIT`**（零附加条款，工业界默认） |
| **FireRedVAD**（`2603.10420`） | **`0.6M` DFSMN**（深度前馈序列记忆网络，Deep Feedforward Sequential Memory Network；ONNX，流式/非流式） | 轻量声学 VAD + 音频事件检测，**`97.57%` F1** | 很高（中文与复杂环境稳健） | **`Apache-2.0`**（商用洁净，可平替 TEN） |
| **TEN VAD**（Agora） | 轻量 ONNX / Wasm DNN（`293–684 KiB`） | **`10/16 ms`** 微帧，`RTF ≈ 0.015`（`16 kHz`） | 很高（停口切变响应极快） | **非 OSI 受限许可**（含反竞业与端侧限制） |
| **FSMN-VAD**（FunASR） | 前馈序列记忆网络（中等体积） | 流式/离线均支持（`16 kHz`） | 高（中文/中英语料强） | `Apache-2.0`（适合服务端预处理） |

单阈值二值化会在清塞音闭阻期（`/p/, /t/, /k/` 约 `50–100 ms` 能量塌陷）把一句话切碎。工程上普遍采用**双阈值施密特触发器配尾挂倒计时（Hangover）**——原理很像家用空调温控器：**室温升到 `28℃` 才启动制冷，但不会降到 `27.9℃` 就立刻关机，而是要一直降到 `25℃` 才停机**，靠这 `3℃` 缓冲带防止在边界反复启停。

换到语音概率上：静默态需连续 $N_{\mathrm{on}}$ 帧满足 $p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{hi}}$（如 `0.65`）才激活；激活态只要 $p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{lo}}$（如 `0.35`）就重置倒计时 $h_t = N_{\mathrm{hang}}$，仅当低于 $\theta_{\mathrm{lo}}$ 并倒数到 `0` 才宣布结束。取 $\theta_{\mathrm{hi}}=0.65,\ \theta_{\mathrm{lo}}=0.35,\ N_{\mathrm{on}}=2,\ N_{\mathrm{hang}}=3$，观察 10 帧极小轨迹：

| 帧 $t$ | 语音段 | 语音概率 $p_t$ / 倒计时 $h_t$ | 触发器状态 |
|---|---|---|---|
| `1` | 静音 | `0.10` / `0` | 静默 |
| `2` | 起音 | `0.72` / `0` | 待起音（连续 1 帧 $\ge \theta_{\mathrm{hi}}$） |
| `3` | 连续起音 | `0.85` / **`3`** | **激活**（连续 2 帧 $\ge \theta_{\mathrm{hi}}$，装填尾挂） |
| `4` | 语音 | `0.80` / `3` | 激活 |
| `5`–`6` | `/t/` 闭阻期 | `0.18` / **`2`** → `0.22` / **`1`** | 保持激活（靠尾挂保护不被切碎） |
| `7` | 续音 | `0.78` / **`3`** | 重置激活（$p_7 \ge \theta_{\mathrm{lo}}$ 重装尾挂） |
| `8`–`9` | 说完转静音 | `0.12` / `2` → `0.10` / `1` | 尾挂拖延 |
| `10` | 静音 | `0.08` / **`0`** | **端点结束** |

第 `5–6` 帧救下了塞音闭阻，第 `8–10` 帧却暴露出不可回避的**尾挂延迟税（Hangover Latency Tax）**：每句正常说完的话都必须多熬 $N_{\mathrm{hang}}$ 帧才放行。注意一个易错细节——**要安全跨过长度为 $D_{\mathrm{gap}}$ 的间隙，尾挂帧数必须严格满足 $N_{\mathrm{hang}} \ge \lfloor D_{\mathrm{gap}} / H_{\mathrm{ms}} \rfloor + 1$**：多出的这 **`+1` 帧**是因为倒计时每遇到一帧低能量就减 `1`，如果恰好设成等于间隙帧数，那么间隙最后一帧时倒计时刚好归 `0` 仍会误切：

$$\Delta_{\mathrm{hang}} = N_{\mathrm{hang}} \cdot H_{\mathrm{ms}} \tag{9-6}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\Delta_{\mathrm{hang}}$ | 目标 | 每句结束时固定多付的尾挂冷场时长 | 标量，单位 $\mathrm{ms}$，须严格大于待桥接间隙 $D_{\mathrm{gap}}$ |
| $N_{\mathrm{hang}}$ | 调控 | 允许连续低于低门限 $\theta_{\mathrm{lo}}$ 的最大帧数 | 非负整数帧，桥接 $D_{\mathrm{gap}}$ 需 $N_{\mathrm{hang}} \ge \lfloor D_{\mathrm{gap}}/H_{\mathrm{ms}}\rfloor + 1$ |
| $H_{\mathrm{ms}}$ | 结构 | VAD 滑动分析窗的帧移时长 | 正标量，单位 $\mathrm{ms}$，典型取 `10`、`20` 或 `30 ms` |

在 `350 ms` 管线耗时下，若要保护 `400 ms` 思考停顿须 $\Delta_{\mathrm{hang}} > 400\ \mathrm{ms}$，而守住 `500 ms` 总预算又要求 $\Delta_{\mathrm{hang}} \le 150\ \mathrm{ms}$，可行域 $(400, 150] = \varnothing$。下表以 `E09-02`（$H_{\mathrm{ms}}=20\ \mathrm{ms}$，含 `80 ms` 塞音 `4` 帧与 `240 ms` 停顿 `12` 帧）展示严格 `+1` 规则与尾挂延迟税的刚性权衡（退化检验：$N_{\mathrm{hang}}=0$ 且 $\theta_{\mathrm{hi}}=\theta_{\mathrm{lo}}$ 退回单阈值抖动 VAD）：

| 尾挂帧数 $N_{\mathrm{hang}}$ | 每句尾挂延迟税 $\Delta_{\mathrm{hang}}$ | 能否跨过 `80 ms`（4 帧）塞音 / `240 ms`（12 帧）停顿 | 切出端点数与结论 |
|---|---|---|---|
| `1` 帧 | `20.0 ms` | 塞音被切 / 停顿被切 | 误切为 **`3` 段**（严重破碎） |
| `5` 帧（`4 + 1`） | `100.0 ms` | 跨过塞音 / 停顿仍被切 | 仍误切为 **`2` 段**（句中停顿抢话） |
| `13` 帧（`12 + 1`） | **`260.0 ms`** | 塞音与停顿均跨过（设 `12` 帧恰归零会误切） | 收敛为 **`1` 段**，但每句末尾多等 `260.0 ms` |

> **失效边界**：当句末结束停顿与句中思考停顿的时长分布重叠于 `300～650 ms` 时，纯声学 VAD 面对完全相同的静音观测量，任何固定尾挂阈值都无法同时把误截断率压至 `<15%` 且冷场延迟 `<300 ms`。

![图159 声学 VAD 单阈值抖动与施密特滞回尾挂对比及 400 ms 停顿保护与 500 ms 延迟预算空可行域](../figures/fig159_ch11_vad_schmitt_empty_feasible.png)

**三步读懂图 159**：

1. **左栏 `(a)` 对比单/双阈值横线**：上方单阈值横线在塞音 `/t/` 能量谷底反复穿越，把一句完整语音切碎为 `2` 段；下方引入高低双阈值横线加 `3` 帧尾挂后，稳稳守住 `1` 个完整话语，代价是句尾必多等 `3` 帧冷场税。
2. **右栏 `(b)` 锁定空可行域裂谷**：横轴为尾挂延迟税 $\Delta_{\mathrm{hang}}$，左侧 `400 ms` 停顿保护下界与右侧 `150 ms` 剩余预算上界之间张开 **`250 ms` 不可行裂谷**（可行域为空集 $\varnothing$）。
3. **得出架构拐点**：纯靠拧大或拧小声学静音阈值无法跨过这条裂谷，必须引入 §9.2.2 的语义与韵律端点检测（EOT）。

<a name="sec-9-2-2"></a>

### 9.2.2 语义与韵律端点检测（EOT）谱系与自适应超时

听到“我想订周五的……晚班车”，中间静音够长，助手就该开口吗？声学 VAD 只测有无声音，**轮次结束检测（EOT）**还结合语法完整度与句尾音高判断用户是否讲完。例如 **[Fish Audio ATD](https://arxiv.org/html/2612.21921v1)**（`arXiv:2612.21921`，对应开源实现 **`fishaudio/realtime1-mini-atd`**）每 `320 ms` 读取一块用户音频与助手说话状态，支持可撤回预起草并在播报期区分附和与打断（工程记录须将分块周期、单块计算耗时与端到端首声分开度量）。

停口瞬间，EOT 模型读取最近流式音频（提取落调、拖尾等韵律概率 $p_{\mathrm{pros}}$）与流式 ASR 文本（判断语法闭合概率 $p_{\mathrm{sem}}$），融合为综合概率 $p_{\mathrm{eot}} = w_{\mathrm{sem}} p_{\mathrm{sem}} + w_{\mathrm{pros}} p_{\mathrm{pros}}$（例如 $0.65 / 0.35$），再代入单调递减的**自适应端点等待窗**：

$$\tau_{\mathrm{end}}(p_{\mathrm{eot}}) = \tau_{\min} + \big(\tau_{\max} - \tau_{\min}\big)\,\big(1 - p_{\mathrm{eot}}\big)^{\gamma}, \qquad \gamma > 0 \tag{9-7}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tau_{\mathrm{end}}$ | 目标 | 当前帧允许的最大静音等待窗（累计静音达到即提交） | 标量，单位 $\mathrm{ms}$，取值 $[\tau_{\min}, \tau_{\max}]$（局部符号，区别于流匹配 $\tau\in[0,1]$） |
| $p_{\mathrm{eot}}$ | 输入 | 融合语义与韵律的综合话轮完成概率 | 标量 $\in[0,1]$，$p_{\mathrm{eot}}=w_{\mathrm{sem}}p_{\mathrm{sem}}+w_{\mathrm{pros}}p_{\mathrm{pros}}$ |
| $\tau_{\min},\ \tau_{\max}$ | 调控 | 确信说完的极速底线与明显未说完的宽容上限 | 标量，单位 $\mathrm{ms}$，典型取 `180 ms` 与 `1,200 ms` |
| $\gamma$ | 调控 | 曲线弯曲指数（控制高置信区抗抖动平滑度） | 正实数，常取 `1.5` |

为什么不直接用直线（$\gamma = 1$），而常把曲率指数设为 **$\gamma = 1.5$**？把 $(1 - p_{\mathrm{eot}})^{1.5}$ 画成滑梯就能直观理解：相比直线，指数 `1.5` 把滑梯向下压弯成“右端平缓、左端陡峭”的弧线。当模型很确信用户说完时（右端 $p_{\mathrm{eot}}$ 接近 `1`），滑梯几乎平躺，概率从 `0.95` 微抖到 `0.88` 只会让等待窗多几毫秒，稳定防抖；而一旦确信度滑向低区（左端句中犹豫），等待窗迅速抬升拉宽，稳稳护住思考停顿。

下表按 `E09-03` 手算两类典型句段，参数取 $\tau_{\min}=180\ \mathrm{ms}$、$\tau_{\max}=1{,}200\ \mathrm{ms}$、$\gamma=1.5$、$w_{\mathrm{sem}}=0.65$、$w_{\mathrm{pros}}=0.35$：

| 停顿场景（$p_{\mathrm{sem}}, p_{\mathrm{pros}}$） | 综合概率 $p_{\mathrm{eot}}$ | 弯曲权重 $(1-p_{\mathrm{eot}})^{1.5}$ | 自适应等待窗 $\tau_{\mathrm{end}}$ 与动作 |
|---|---|---|---|
| **完整问句**（`0.90, 0.85`，静音 `320 ms`） | `0.8825` | `0.1175^1.5 = 0.04028` | `180 + 1020×0.04028 =` **`221.08 ms`** $\to$ 达 `320 ms` 果断接话 |
| **句中犹豫**（`0.15, 0.20`，静音 `420 ms`） | `0.1675` | `0.8325^1.5 = 0.759585` | `180 + 1020×0.759585 =` **`954.78 ms`** $\to$ 未满继续等待 |

在 `E09-03` 的 `400` 样本仿真中（完整句与句中犹豫静音均值分别为 `460 ms` 与 `410 ms`），固定 `400 ms` 计时仅得 **`AUC = 0.5895`**（`AUC` 即 ROC 曲线下面积，衡量排序区分能力，`1.0` 为完美、`0.5` 等同随机猜测）、误截断 `59.5%`；自适应 EOT 跃升至 **`AUC = 0.9918`**、误截断 **`3.0%`**，全部 `200` 个完整句平均配置窗 `269.69 ms`（实触发 `182` 条均 `261.19 ms`）。

<details data-pdf-mode="open-compact">
<summary>推导证明：为何曲率指数常取 γ = 1.5 及两端退化极限（式 9-7）</summary>

对式 (9-7) 求导得 $\mathrm{d}\tau_{\mathrm{end}}/\mathrm{d}p_{\mathrm{eot}} = -\gamma(\tau_{\max}-\tau_{\min})(1-p_{\mathrm{eot}})^{\gamma-1}$。当 $\gamma = 1.5 > 1$ 时，曲线在 $p_{\mathrm{eot}} \to 1$ 附近斜率趋近 `0`，能免疫轻微概率抖动；在 $p_{\mathrm{eot}} \to 0$ 附近保持陡峭。代入 $p_{\mathrm{eot}}=0.5$ 验证：直线 $\gamma=1$ 给出 `690 ms`，而 $\gamma=1.5$ 压低至 **`541 ms`**。极限检验：$p_{\mathrm{eot}}=1 \implies \tau_{\mathrm{end}}=180\ \mathrm{ms}$（贴近真人 `200 ms` 节拍）；$p_{\mathrm{eot}}=0 \implies \tau_{\mathrm{end}}=1{,}200\ \mathrm{ms}$（充分保护句中停顿）。

</details>

> **失效边界**：当流式 ASR 文本存在严重延迟或方言识别错误时，纯文本 $p_{\mathrm{sem}}$ 会给出反向误导；生产部署应优先引入直听波形的音频原生 EOT 权重 $p_{\mathrm{pros}}$，或在高置信门限触发投机预生成（`EagerEndOfTurn`，见 `E09-04` 与第 10 章 §10.2.3）。

![图47 声学 VAD 静音计时与语义/韵律 EOT 端点检测 ROC 与延迟权衡曲线](../figures/fig47_ch09_vad_vs_eot_roc.png)

**三步读懂图 47**：

1. **左栏 `(a)` 看 ROC 曲线（`↖ 左上更优`）**：纯声学计时（红实线 `AUC = 0.5895`）几乎贴近随机线，`400 ms` 点误截断 `59.5%`；叠加声学韵律（金虚线 `0.9807`）再融合语义（绿实线 **`0.9918`**）后，甜点兼得 `3.0%` 误截断与 `91.0%` 召回。
2. **右栏 `(b)` 看自适应等待曲线**：蓝线在左侧低置信句中停顿放宽至 `>900 ms` 避抢话，在右侧完整问句 $p_{\mathrm{eot}}=0.8825$ 处收紧至 `221.08 ms`。
3. **盯住绿色虚线投机杠杆**：跨过 `0.45` 即可发起 `EagerEndOfTurn` 抢跑 LLM（`E09-04` 验证 `90.0～140.4 ms` 提速）。此外，**Speculative Listening**（`arXiv:2611.06982`）用静音替换入站音频校验预测一致性（受测块 `95.3%` 一致，含声块也可能一致，故不可等同于静音概率；分块提速详析见[第 14 章 §14.1.4](14_streaming-serving-edge.md#sec-14-1-4)）。

下表对比九款主流 EOT 与轮次检测系统（按“仅听文本”vs.“直听波形”分流，截至 `2026-12-25`）：

| EOT / 轮次系统 | 输入模态与体量 | 典型延迟 | 核心输出与能力 | 许可与选型定位 |
|---|---|---|---|---|
| **TurnGPT**（`2010.10874`） | 文本转写 Transformer | 低（文本 LM） | 句法/语用 TRP 闭合概率 | 学术基线（无声学语调） |
| **VAP**（`2205.09812`） | **双声道原始语音** | 实时流式 | 预测未来 `2.0 s` 256 联合态，免标注 | 自监督声学轮次奠基（见 `§9.4`） |
| **LiveKit Turn Detector** | 流式 ASR 文本（`378 MiB` INT8） | `50–160 ms` CPU | VAD 停顿触发，动态伸缩等待窗 | **LiveKit 专属受限许可**（不可脱离复用） |
| **Smart-Turn v3**（Daily） | **原始音频波形**（`7.6 MiB` INT8） | **`~12 ms`** CPU | Whisper-Tiny 直听落调与“嗯/um”，23 语种 | **`BSD-2-Clause`**（零 GPU 商用首选） |
| **Fish Audio ATD / `realtime1-mini-atd`**（`2612.21921`） | **原始音频块**（`320 ms`）+ 播报态 | 块级流式 | 支持可撤回预起草，区分附和与打断 | **FACL v1.0/1.1**（Fish Audio Community License，`<$500k` 免费，禁托管服务） |
| **TEN Turn Detection** | 文本/对话流轻量分类器 | 低 | 三态输出：`finished / wait / unfinished` | **非 OSI 受限许可**（沿用 Agora 竞业与端侧条款） |
| **AssemblyAI Univ.-Strm.** | 音频 + 语义联合对话语音识别（CSR，Conversational Speech Recognition） | `< 300 ms` | 迭代 `Turn` + 实体中途保护（不切验证码） | 商业闭源 API |
| **Deepgram Flux** | 音频 + 语义联合 CSR | **`~260 ms`** | `EndOfTurn` / `EagerEndOfTurn` / `TurnResumed` | 商业闭源 API（投机级联标杆） |
| **OpenAI Semantic VAD** | 服务端音频 + 语义 | 服务端托管 | 依据语义与填充词动态伸缩容忍窗 | 闭源 OpenAI Realtime 内置 |

<a name="sec-9-2-3"></a>

### 9.2.3 前端回声接口、播报截断回滚与 2026 动态控制

如果说早期系统靠外挂补丁给半双工模型强行“接骨”，2026 年原生全双工前沿则把三类经典外置补丁逐步**内化进了神经网络内部**：

| 传统外置工程补丁 | 2026 原生内化代表 | 核心内化动作与定量实效 |
|---|---|---|
| **外置实播截断回滚**（`item.truncate` / `mark`） | **Self-Listening**（`2609.05592`） | 将真实已播扬声器流回喂主干，AnchorSpeech 打断续答准确率 `7.8% → 73.0%` |
| **外置异步工具垫话与双脑路由** | **DuplexSLA**（`2605.20755`） | 每 `160 ms` 块并行输出文本、语音与动作三通道，工具用例 `85.56% @ 0.64 s` |
| **外置阈值硬调参或全量重训** | **AdaptDuplex**（`2609.29217`） | 推理期对控制 token 施加对数几率偏置，免重训把退让率从 `0.30` 在线调至 `0.78` |

在免提手机或外放场景下，开启全双工打断必须将**客户端声学回声消除（AEC）**置于硬件时钟边界且排在神经降噪器之前（如 DeepFilterNet 1/2/3 与 DTLN 不含扬声器参考路，无法替代 AEC；端侧神经回声消除 **DTLN-aec**，`arXiv:2010.14337` MIT，可与 WebRTC AEC3 协同）。客户端归一化最小均方（NLMS，Normalized Least Mean Squares）AEC、Geigel 双讲冻结与 Chromium Bug 687574 推导归口[第 10 章 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3)，快于实时合成引发的“幻影上下文”截断协议（OpenAI `conversation.item.truncate` 与 Twilio `clear` + `mark`）归口[第 10 章 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2)。

在看下方图 150 之前，对首遍跳过选修 §9.4 的读者补一句 **VAP（语音活动预测，Voice Activity Projection）** 的白话导读：**VAP 不靠死等静音秒数，而是根据眼前的语调起伏与语速，向前预测未来 `2.0 s` 内用户和系统谁更可能发声，从而在停顿瞬间直接判断该“继续等（Hold）”还是“立刻接（Shift）”（完整 256 态公式详见选修 §9.4）**。把物理防线 AEC 与预测防线 VAP 放在同一张全景图里，两道关口的接力关系如下：

![图150 全双工物理防线与未来预测：(a) 声学回声消除 AEC 消除回路与 (b) VAP 未来 2.0 s 概率热图](../figures/fig150_concept_aec_loop_vap_heatmap.png)

**三步读懂图 150**：

1. **左栏 `(a)` 看 AEC 物理回路**：扬声器参考 $x(t)$ 经房间响应 $h(t)$ 变成回声混入麦克风 $y(t) = s(t) + h*x(t)$；自适应滤波器 $\hat{h}(t)$ 实时相减得到干净残差 $e(t) \approx s(t)$ 送入 VAD（回声返回损耗增强 `ERLE > 25 dB`，Echo Return Loss Enhancement），彻底斩断自打断环路。
2. **右栏 `(b)` 读 VAP 未来热图**：热图按 `0.2 / 0.4 / 0.6 / 0.8 s` **由密变疏的宽窗**（近处抓交接瞬间、远处看宏观主导）给出边际概率；标牌 `0.91` 为联合保持示意值，因窗间强相关不可按边际独立相乘（见选修 §9.4）。
3. **两道防线协同**：AEC 先扣掉自身回声防自断，VAP 再前看 2 秒区分犹豫与交权。

框架端常再加软保险：**LiveKit Agents** 提供 Adaptive 起音分类与误断超时续播；**Pipecat（Daily）** 提供 `UserTurnStartStrategy`（含 `min_words` 守卫）与 `InterruptionFrame` 广播。2026 年原生全双工沿上表三条主线将补丁内化进网络：

- **Self-Listening**（`arXiv:2609.05592`）：LoopSpeech 将**已播扬声器流**沿因果时间线回喂主干，在 **AnchorSpeech** 上把准确率从 **`7.8%`** 推至 **`73.0%`**（`+65.2 pp`，领先商业 `GPT-Realtime-2.1` 超 `29` 个百分点）。
- **DuplexSLA**（`arXiv:2605.20755`）：约 7B 主干每 **`160 ms`** 并行吐出文本、4 语音单元与至多 `10` 动作 token，`DuplexSLA-Bench`（`2,100` 例）900 条工具用例获 **`85.56% @ 0.64 s`**（较级联 `91.33% @ 2.77 s` 提速 **`4.3×`**），回馈词 **`98.33%`**。
- **AdaptDuplex**（`arXiv:2609.29217`）：在 `Qwen3-Omni` 上对控制 token 加推理期对数几率偏置，免重训把退让率从 `0.30` 调至 `0.78`，FDB v1 打断达 **`0.985` TOR @ `0.131 s`**，`HumDial-FDBench` 获 **`69.6`～`72.9`** 分。

<details data-pdf-mode="open-compact">
<summary>进阶公式：2026 原生全双工三项动态控制形式化（式 9-8 ～ 9-10）</summary>

1. **回放因果自监听（Self-Listening，式 9-8）**：将真实已播扬声器流 $\mathbf{a}^{(\mathrm{play})}_k$、用户音频 $\mathbf{a}^{(\mathrm{usr})}_k$ 与文本 $w_k$ 交错写入历史 $\mathcal{H}^{\mathrm{play}}_{<t}$，即使文本已提前算到 `"3, 4, 5"`，回放流停在 `"2"` 时也能准确接答 `"3"`：
   $$P\!\left(w_t,\, \mathbf{a}^{(\mathrm{sys})}_t \mid \mathcal{H}^{\mathrm{play}}_{<t}\right), \qquad \mathcal{H}^{\mathrm{play}}_{<t} = \Big\{\big(\mathbf{a}^{(\mathrm{usr})}_{k},\; \mathbf{a}^{(\mathrm{play})}_{k},\; w_{k}\big)\Big\}_{k=1}^{t-1} \tag{9-8}$$
   其中离散步索引 $t, k \in \mathbb{Z}_+$ 对应流式固定步长（帧移单位 $\mathrm{ms}$，如 `80 ms`/步）；$w_t, w_k \in \mathcal{V}_{\mathrm{txt}}$ 为第 $t, k$ 步助手文本 token；$\mathbf{a}^{(\mathrm{sys})}_t \in \mathbb{R}^{d_a}$（或对应多码本向量）为第 $t$ 步待生成的系统音频帧表征；$\mathbf{a}^{(\mathrm{usr})}_k, \mathbf{a}^{(\mathrm{play})}_k$ 分别为第 $k$ 步用户上行音频与客户端真实已播扬声器回放音频表征；$\mathcal{H}^{\mathrm{play}}_{<t}$ 为截至第 $t-1$ 步的回放因果历史。
2. **三通道链式分解（DuplexSLA，式 9-9）**：每 `160 ms` 块将助手文本 $\mathbf{w}_t$、动作 $\mathbf{u}^{\mathrm{act}}_t$ 与语音单元 $\mathbf{s}_t$ 按概率链式分解（分解顺序不强制指定实际解码顺序）：
   $$p\!\left(\mathbf{s}_t,\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right) = p\!\left(\mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right)\,p\!\left(\mathbf{s}_t \mid \mathbf{h}_{<t},\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t\right) \tag{9-9}$$
   其中时间步 $t$ 对应每 `160 ms` 一个同步块；$\mathbf{h}_{<t}$ 为前 $t-1$ 个块的模型上下文隐状态历史；$\mathbf{w}_t \in \mathcal{V}_{\mathrm{txt}}^{L_w}$ 为第 $t$ 块助手文本锚点向量；$\mathbf{u}^{\mathrm{act}}_t \in \mathcal{V}_{\mathrm{act}}^{L_u}$ 为工具动作 token 向量（每块最多 `10` 个，即 $L_u \le 10$）；粗体向量 $\mathbf{s}_t \in \mathcal{V}_{\mathrm{sp}}^{4}$ 为每块 `4` 个离散语音单元组成的向量（注意粗体 $\mathbf{s}_t$ 区别于式 9-3 的标量状态 $s_t$）。
3. **免训练对数几率偏置（AdaptDuplex，式 9-10）**：令 $\mathcal{C}_{\mathrm{yield}}$ 与 $\mathcal{C}_{\mathrm{speak}}$ 为退让与保持控制 token 集合，在推理期对两类控制 token 施加加减偏置：
   $$\tilde{\ell}_t(c) = \ell_t(c) + \lambda_{\mathrm{turn}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{yield}}\right] - \lambda_{\mathrm{hold}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{speak}}\right] \tag{9-10}$$
   其中 $c \in \mathcal{V}$ 为候选词表 token；$\ell_t(c), \tilde{\ell}_t(c) \in \mathbb{R}$ 分别为第 $t$ 步注入偏置前后的无量纲对数几率（logit）；$\lambda_{\mathrm{turn}}, \lambda_{\mathrm{hold}} \ge 0$ 分别为退让增益与保持抑制系数（无量纲）。对二选一控制词 $\ell_1 = \tilde{\ell}(\langle\mathrm{yield}\rangle)$ 与 $\ell_2 = \tilde{\ell}(\langle\mathrm{speak}\rangle)$，将两类 Softmax 分子分母同除 $e^{\ell_1}$，化为仅取决于分差 $\ell_1 - \ell_2$ 的二元 Logistic 函数 $\sigma(x) = 1/(1+e^{-x})$：
   $$P(\langle\mathrm{yield}\rangle) = \frac{e^{\ell_1}}{e^{\ell_1} + e^{\ell_2}} = \frac{1}{1 + e^{-(\ell_1 - \ell_2)}} = \sigma(\ell_1 - \ell_2)$$
   式中 $\ell_1 = \tilde{\ell}(\langle\mathrm{yield}\rangle)$ 与 $\ell_2 = \tilde{\ell}(\langle\mathrm{speak}\rangle)$ 为两类偏置后对数几率。取原始 $\ell(\langle\mathrm{yield}\rangle)=0.0,\ \ell(\langle\mathrm{speak}\rangle)=0.85$（原始退让概率 $\sigma(0.0 - 0.85) = \sigma(-0.85) \approx 0.30$），注入 $\lambda_{\mathrm{turn}}=1.2,\ \lambda_{\mathrm{hold}}=0.9$ 后得 $\tilde{\ell}(\langle\mathrm{yield}\rangle)=0.0+1.2=1.2$、$\tilde{\ell}(\langle\mathrm{speak}\rangle)=0.85-0.9=-0.05$，两类分差变为 $1.2 - (-0.05) = 1.25 \to \sigma(1.25) \approx 0.78$，实现免重训在线上调退让概率。

- **失效边界**：自监听要求客户端准确回传已播帧界（驱动隐藏缓冲抖动超 `200 ms` 仍会锚定漂移）；式 (9-10) 过大 $|\lambda|$ 会破坏非控制 token 校准度。

</details>

**听觉对照（Group B · 立体声听感任务先行，请戴耳机并调低音量）**：盯紧**左耳 `Ch0`（用户）与右耳 `Ch1`（系统）**完成三组打卡——① `05` vs `06`：`DUAL` 穿越 `320 ms` 附和不断流 vs 朴素 VAD 误停近 `1 s`；② `07`：真插话 `150 ms` 退让改答；③ `08` vs `09`：无 AEC 三连自断 vs DTD-NLMS AEC（`32.38 dB` ERLE）干净打断：

| 试听链接 | 关键秒级听点 | `Ch0` / `Ch1`（dBFS） | 一句话听觉结论 |
|---|---|---|---|
| [ch11_05_backchannel_through_dual.wav](../codes/chapters/ch11/audio/ch11_05_backchannel_through_dual.wav) | 右 `[0.15–2.95 s]` 续说 + 左 **`[1.10–1.42 s]`** 附和 | `-26.99` / `-14.06` | 稳在 `DUAL` 穿越 `320 ms` 回馈零断流 |
| [ch11_06_backchannel_false_halt.wav](../codes/chapters/ch11/audio/ch11_06_backchannel_false_halt.wav) | 左同款轻声 $\to$ 右 **`[1.18–2.15 s]`** 骤停 | `-26.99` / `-15.78` | 朴素 VAD 误停近 `1 s` 后尴尬重启 |
| [ch11_07_true_bargein_yield.wav](../codes/chapters/ch11/audio/ch11_07_true_bargein_yield.wav) | 左 **`1.30 s`** 强插 $\to$ 右 **`1.45 s`** 收声、**`2.65 s`** 改答 | `-16.66` / `-15.66` | 仅用 `150 ms` 退让并切入新意图 |
| [ch11_08_echo_self_interrupt_loop.wav](../codes/chapters/ch11/audio/ch11_08_echo_self_interrupt_loop.wav) | 右在 **`0.42 / 1.16 / 1.90 s`** 连环自断 | `-26.05` / `-16.82` | 无 AEC 时反复被自身房间回声掐断 |
| [ch11_09_aec_clean_bargein.wav](../codes/chapters/ch11/audio/ch11_09_aec_clean_bargein.wav) | 纯回声段 `[0.45, 1.55] s` 残余压至 `-55.24 dBFS` $\to$ 左 **`1.65 s`** 插话、右 **`1.80 s`** 退让 | `-17.98` / `-15.20` | DTD-NLMS AEC 达 **`32.38 dB` ERLE**，除回声且保真打断 |

> 音频生成参数说明：以上 5 段双声道音频（`3.20 s` / `16 kHz`，共用导出增益 `0.920656`）基于真实中文男/女声与说话人 C（`zh_speaker_c_clean.wav`）确定性拼接。

---

<a name="sec-9-3"></a>

## 9.3 旗舰全双工神经网络架构深度解剖

先用一张 3 行原型速查表锚定三条工程主线，再钻进内部张量时钟。在 `E09-09` 的端到端延迟账本中，典型 L0 级联为 `785.0 ms`，投机 L0 压缩到 `425.0 ms`，L1 边车分块为 `370.0 ms`，L2 原生双流 Moshi 理论地板为 `160.0 ms`（加上 `40.0 ms` 系统预算为 `200.0 ms`），典型 L0 与 L2 的预算之比达到 **`3.925×`**。

| 工程原型路线 | 代表锚点模型 | 核心双工时钟机制 | 典型延迟地板 | 适用场景与取舍 |
|---|---|---|---|---|
| **原型 A · L1 隐态边车** | **Freeze-Omni** | 冻结文本 LLM，外挂分块隐态三分类头 | `~370–953 ms` | 零文本参数退化，但跨块等待偏长 |
| **原型 B · L2 高频锁步双流** | **Moshi / PersonaPlex-7B** | `12.5 Hz`（`80 ms`）同步双音频流 + 内心独白 | **`70–200 ms`**（`70 ms` 为实验版） | 电话级极速打断，接入高频视频开销高 |
| **原型 C · L2 主动时分复用** | **MiniCPM-o 4.5 (9B)** | `1 Hz` 视听宏片 + `<SPEAK>/<LISTEN>` 门控 | `~300–500 ms` | `<12 GiB` 端侧边看边听，亚秒强插略逊于 `80 ms` |

<a name="sec-9-3-1"></a>

### 9.3.1 Moshi（`arXiv:2410.00037`）：锁步双流 RQ-Transformer 与内心独白

Kyutai 的 **Moshi** 确立了 L2 原生双流经典蓝本（Mimi 编解码细节归第 3 章，此处聚焦双流对话时钟）。核心直觉有三步：**① 刚性 `12.5 Hz` 时钟**：用户与系统波形同步经 Mimi 压缩至 `80 ms`/帧、每路 $Q=8$ 码本（词表 `2,048`，单路码率 `1.1 kbps`）；**② 内心独白（Inner Monologue）**：每拍先预测 1 路对齐的文本子词 $W_t$（静音填 `<PAD>`），再生成系统声学码本，把语言知识注入发声；**③ 声学延迟错位 + 时空分层**：将 $q\in\{2,\dots,8\}$ 细粒度声学层相对文本和第 1 语义层整体后移 $\Delta_a$ 步，先定“说什么词”，下一拍再补音色纹理。

$$\tilde{c}^{(s)}_{t,1} = c^{(s)}_{t,1}, \qquad \tilde{c}^{(s)}_{t,q} = c^{(s)}_{t - \Delta_a,\, q} \quad \bigl(s \in \{\mathrm{sys},\mathrm{usr}\},\; q \in \{2,\dots,8\}\bigr) \tag{9-11}$$

> **符号速译**：$s\in\{\mathrm{sys},\mathrm{usr}\}$ 区分系统与用户声道；$c^{(s)}_{t,q}$ 与 $\tilde{c}^{(s)}_{t,q}$ 为错位前后第 $t$ 帧第 $q$ 层码元；$\Delta_a$ 为声学残差偏移帧数（预训练 `2`、微调 `1`）。减号 $t - \Delta_a$ 表示第 $t$ 拍的语义层写当前新字，而第 `2～8` 声学层渲染 $\Delta_a$ 拍前那个字的音色——先定词义、滞后 $\Delta_a$ 拍补音色。

下面这张 5 拍时序展开表（$\Delta_a = 1$）直接画出上述错位过程——注意第 2 拍先产出文本 **`好`** 与语义码元 $c^{(\mathrm{sys})}_{2,1}$，到第 3 拍才由 $c^{(\mathrm{sys})}_{2,2:8}$ 渲染出 **`好`** 的声音细节：

| 时钟拍 $t$（`80 ms`/拍） | `t = 1` | `t = 2` | `t = 3` | `t = 4` | `t = 5` |
|---|---|---|---|---|---|
| 用户麦流 $U_t$（真实录音填入） | $U_1$（尾音） | $U_2$（静默） | $U_3$（静默） | $U_4$（静默） | $U_5$（静默） |
| 内心独白 $W_t$（先产出文本） | `<PAD>` | **`好`** | **`的`** | `<PAD>` | **`我`** |
| 系统语义 $q=1$（零延迟） | $c^{(\mathrm{sys})}_{1,1}$ | $c^{(\mathrm{sys})}_{2,1}$（`好`） | $c^{(\mathrm{sys})}_{3,1}$（`的`） | $c^{(\mathrm{sys})}_{4,1}$ | $c^{(\mathrm{sys})}_{5,1}$（`我`） |
| 系统声学 $q=2\dots 8$（延迟 1 拍） | `<BOS>` | $c^{(\mathrm{sys})}_{1,2:8}$ | $c^{(\mathrm{sys})}_{2,2:8}$（渲染`好`） | $c^{(\mathrm{sys})}_{3,2:8}$（渲染`的`） | $c^{(\mathrm{sys})}_{4,2:8}$ |

每拍先将上一步的 1 路内心独白与 16 路经式 (9-11) 错位的双人码本嵌入求和折叠进单向量，送入 7B **时间主干**（32 层、$d=4096$）。因为自注意力计算量与序列长度平方成正比，若把 17 路流按顺序展平，序列长度将放大 $17\times$，KV Cache 撑大 $17\times$，注意力矩阵面积更会暴涨 $17^2 = \mathbf{289\times}$：

$$\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}(W_{t-1}) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{sys})}\!\left(\tilde{c}^{(\mathrm{sys})}_{t-1,q}\right) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{usr})}\!\left(\tilde{c}^{(\mathrm{usr})}_{t-1,q}\right), \qquad \mathbf{h}_t = \mathrm{TemporalTF}_{32\mathrm{L}}(\mathbf{e}_{1:t}^{\mathrm{in}}) \tag{9-12}$$

> **符号速译**：$\mathbf{e}_t^{\mathrm{in}}$ 为 17 路求和后的单步输入向量；$\mathbf{E}_{\mathrm{txt}}, \mathbf{E}_q^{(\mathrm{sys})}, \mathbf{E}_q^{(\mathrm{usr})}$ 为对应嵌入表；$W_{t-1}$ 为上拍内心独白文本；$\mathbf{h}_t\in\mathbb{R}^{4096}$ 为时间主干隐态。
>
> **直觉解惑（17 路相加为何不混）**：在 `4,096` 维空间里，17 组嵌入子空间近似正交，如同互不串台的专属隔间；很像多频段无线电共用一根天线，后续线性投影与自注意力可将其干净解调。

随后时间主干采样 $W_t$，6 层轻量**深度子网**（$d=1024$）在步内串行采样系统 8 码本；真实通话中用户声道 $\tilde{c}^{(\mathrm{usr})}_{t,1:8}$ 直接由麦克风实时编码填入，无需模型预测：

$$P\!\left(W_t, \tilde{c}^{(\mathrm{sys})}_{t,1:8} \mid \mathbf{x}_{<t}\right) = P\!\left(W_t \mid \mathbf{h}_t\right) \prod_{q=1}^{8} P\!\left(\tilde{c}^{(\mathrm{sys})}_{t,q} \mid \mathbf{h}_t,\, W_t,\, \tilde{c}^{(\mathrm{sys})}_{t,1:q-1}\right) \tag{9-13}$$

> **符号速译与对数相加例**：$\mathbf{x}_{<t}$ 为前 $t-1$ 拍完整双流历史；$P(W_t\mid \mathbf{h}_t)$ 为文本头分布；连乘项为深度子网逐码本的条件自回归分解。实现时两边取对数即可把 9 项连乘化为数值稳定的对数相加——例如 `E09-10` 中文本项 `-5.860649` 加 8 层码本和 `-21.886163`，精确等于联合对数概率 `-27.746813`（$e^{-5.860649}\times e^{-21.886163} = e^{-27.746813}$）。

分子中的 **$1 + \Delta_a$** 拆成两段等待：`1` 帧是 Mimi 必须先收满一整帧 `80 ms` 声音才能输出语义码元的因果收音帧，加上 $\Delta_a$ 帧是等延迟声学码本补齐音色纹理的滞后帧。两者相加除以帧率 $f_r$，得到理论算法延迟地板：

$$\Delta_{\mathrm{Moshi}} = \frac{1 + \Delta_a}{f_r} = \frac{1 + 1}{12.5\ \mathrm{Hz}} = \mathbf{160\ \mathrm{ms}} \qquad (\Delta_a = 2 \Rightarrow 240\ \mathrm{ms}) \tag{9-14}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $f_r$ | 结构 | Mimi 编解码器帧率 | 标量，`12.5 Hz`（单帧 `80 ms`） |
| $\Delta_a$ | 调控 | 声学残差层相对语义层的偏移步数 | 非负整数，微调 `1`、预训练 `2` |
| $\Delta_{\mathrm{Moshi}}$ | 目标 | 理论算法延迟下限 | 单位 $\mathrm{ms}$，不含 GPU 计算与网络传输 |

按 `E09-10` 分三行核清 Moshi 的延迟、码率与概率账本：

- **延迟地板账**：单帧时长 $1 / 12.5 = 80\ \mathrm{ms}$；微调取 $\Delta_a = 1$ 得理论地板 `80 × (1 + 1) =` **`160 ms`**（预训练 $\Delta_a = 2$ 为 `240 ms`）；[Moshi 官方说明](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/README.md#L37-L41)报告 NVIDIA L4 实测延迟低至 **`200 ms`**（含约 `40 ms` 未拆分计算与网络开销）。
- **码率与流数账**：每码本 $2{,}048 = 2^{11}$ 项即 `11 bit`，单路码率为 `12.5 帧/秒 × 8 码本 × 11 bit =` **`1,100 bps`（`1.1 kbps`）**；系统 8 路 + 用户 8 路 + 文本 1 路合计并发 **`17` 路**。
- **链式概率账**：文本项对数概率 `-5.86064941` 加 8 码本和 `-21.88616320` 等于 `-27.74681261`，联合分解残差精确为 **`0.0`**（仅在各自 6 位舍入相加时出现末位差 `-27.746812` vs `-27.746813`）。

> **失效边界**：若取退化极限 $\Delta_a = 0$，理论延迟虽压至 `80 ms`，却会丧失语义领先声学的前瞻协同导致韵律脱节；此外 Moshi 原版音色与人设锁死在权重内，无法运行时切换。

<a name="sec-9-3-2"></a>

### 9.3.2 NVIDIA PersonaPlex-7B（`arXiv:2602.06053`）：混合提示、KV 钉住与版本区分

**PersonaPlex-7B**（代码 `MIT`，权重 NVIDIA Open Model License）沿用 Moshi-7B + Mimi 双流主干（深度子网 `dep_q = 16`），靠三项机制解锁零样本音色与角色控制：

- **① 混合系统提示**：系统音频通道填入音色参考、系统文本通道填入角色指令；实际预填含静音分隔，核算缓存须取真实写入提示帧数 $S_p$。
- **② `440 Hz` 纯音哨兵**：提示加载期在用户通道注入 `440 Hz` 正弦波以稳定条件输入；程序在预填期固定通道输入，单凭此设置不能孤立推断纯音本身的降抢话幅度。
- **③ 永久 KV 钉住**：按[官方说明](https://github.com/NVIDIA/personaplex#endless-conversations)，在容量 $W$ 的滑窗内永久锁定前缀 $[0, S_p)$，仅在剩余 $W - S_p$ 槽位滚动对话。

**关键版本口径纠偏（须分清实验版与发布版）**：[PersonaPlex 报告表 2、表 6 与附录 A](https://arxiv.org/html/2602.06053v1) 将**论文实验版**与**公开发布版 `personaplex-7b-v1`** 明确分列。发布版额外引入 Fisher `7,303` 通（`1,217` 小时）真人通话并更换了合成语料流程，两版指标差异显著：

- **论文实验版（Table 2）**：平滑接管率 `0.992`、平滑轮次延迟 **`70 ms`**、合成停顿抢话 `0.584`、打断后 GPT-4o `4.210`（延迟 `0.400 s`）。
- **公开发布版 `personaplex-7b-v1`（Table 6）**：平滑接管率 `0.908`、平滑轮次延迟 **`170 ms`**、合成停顿抢话降至 `0.358`、打断退让 `0.950`、打断后 GPT-4o `4.290`（延迟 `0.240 s`）。因多项训练条件同时改变，不能将差异单一归因于真人数据。

**听觉对照（PersonaPlex `440 Hz` 纯音哨兵 + 真实中文男/女声对照，`3.20 s`，共享增益 `0.923913`，请调低音量）**：[ch11_10_personaplex_440hz_prefill.wav](../codes/chapters/ch11/audio/ch11_10_personaplex_440hz_prefill.wav) 左耳 `[0.00–1.50 s]` 播放 `440 Hz` 纯音（全轨 `-13.18 dBFS`）、右耳依次播放真实女声音色提示与静默读角色（全轨 `-16.73 dBFS`），左耳 `[1.65–2.45 s]` 真实男声提问后右耳 `2.52 s` 接话（脚本预设 `70 ms` 间隔，仅演示机制，不测实机延迟）。

<a name="sec-9-3-3"></a>

### 9.3.3 `[★★ 进阶选读]` PersonaPlex KV 钉住与 440 Hz 哨兵定量剖析

FIFO 滑窗超过容量 $W$ 后会把前缀 $[0, S_p)$ 彻底挤出窗口，令提示注意力归零；KV 钉住固定保留前 $S_p$ 槽位以换取长对话人设不漂移，代价是有效对话回看窗口缩短为 $W - S_p$。完整索引公式、提示注意力近似与 `440 Hz` 窄带频谱分离推导（式 `9-15` ～ `9-18`）折叠如下，首遍读者可直接跳读图 48：

<details data-pdf-mode="open-compact">
<summary>展开 §9.3.3 进阶推导：KV 钉住注意力保持与 440 Hz 哨兵频谱分离（式 9-15 ～ 9-18）</summary>

记第 $t$ 步（0-based，离散时间步索引）可见 KV 索引集合为 $\mathcal{I}_t$（$|\mathcal{I}_t|\le W$），其中 $S_p \in \mathbb{Z}_+$ 为前缀提示帧数、$W \in \mathbb{Z}_+$ 为滑窗总槽数。提示写完后（$t \ge S_p$），FIFO 滑窗与 KV 钉住的可见集合分别为：

$$\mathcal{I}_t^{\mathrm{FIFO}} = \big\{\max(0,\, t - W + 1),\dots, t\big\}, \qquad \mathcal{I}_t^{\mathrm{pin}} = \underbrace{\{0,\dots, S_p - 1\}}_{\text{pinned prompt sink}} \cup \underbrace{\big\{\max(S_p,\, t - (W - S_p) + 1),\dots, t\big\}}_{\text{sliding dialogue window}} \tag{9-15}$$

单头缩放点积注意力权重 $a_{t,j} \in [0,1]$ 与提示区总注意力质量 $\alpha_{\mathrm{prompt}}(t) \in [0,1]$ 为：

$$a_{t,j} = \frac{\exp\!\big(\mathbf{q}_t^\top \mathbf{k}_j / \sqrt{d_h}\big)}{\sum_{m \in \mathcal{I}_t} \exp\!\big(\mathbf{q}_t^\top \mathbf{k}_m / \sqrt{d_h}\big)}, \qquad \alpha_{\mathrm{prompt}}(t) = \sum_{j \in \mathcal{I}_t \cap [0, S_p)} a_{t,j} \tag{9-16}$$

其中 $\mathbf{q}_t \in \mathbb{R}^{d_h}$ 为第 $t$ 步查询向量，$\mathbf{k}_j, \mathbf{k}_m \in \mathbb{R}^{d_h}$ 分别为可见槽位 $j, m \in \mathcal{I}_t$ 的键向量，$d_h \in \mathbb{Z}_+$ 为单注意力头维度（归一化满足 $\sum_{j \in \mathcal{I}_t} a_{t,j} = 1$）。

当 $0 < S_p < W$ 时，FIFO 在 $t = W$ 首次逐出提示，至 $t = W + S_p - 1$ 全部逐出（$\alpha_{\mathrm{prompt}}^{\mathrm{FIFO}} \equiv 0$）。若做同分近似——把 $S_p$ 个提示槽的缩放点积都用组均值 $\mu_p \in \mathbb{R}$ 代替、把 $W - S_p$ 个对话槽都用组均值 $\mu_d \in \mathbb{R}$ 代替，再将分子分母同除以 $S_p \exp(\mu_p)$——KV 钉住的提示注意力质量 $\alpha_{\mathrm{prompt}}^{\mathrm{pin}}(t) \in (0,1)$ 近似为：

$$\alpha_{\mathrm{prompt}}^{\mathrm{pin}}(t) \approx \frac{S_p \exp(\mu_p)}{S_p \exp(\mu_p) + (W - S_p)\exp(\mu_d)} = \frac{1}{1 + \frac{W - S_p}{S_p}\exp(\mu_d - \mu_p)} > 0 \tag{9-17}$$

- **代入验算（`E09-11`）**：取 $S_p = 16,\ W = 64,\ d_h = 32$。窗内 $t=24, 63$ 时两策略一致（注意力 `0.718616 / 0.302610`，余弦 `0.978935 / 0.870378`）；越窗 $t=80$（及 `239`）时 FIFO 注意力归 `0.0`、余弦塌至 `-0.121553`（`0.014141`），而 KV 钉住保持 `0.323659`（`0.271385`），余弦维持 **`0.865233`**（**`0.877110`**）；式 (9-17) 组均值估算 `0.3054` 与实测吻合（玩具值 $\mu_p=1.5,\mu_d=0$ 给 `0.599`）。退化检验：$S_p=0$ 或 $W\to\infty$ 时二者重合。

**`440 Hz` 哨兵频谱分离度**：`440 Hz`（A4）位于 Mimi 核心语音频带内不被带通滤除，且作为窄带单音与宽带人声、底噪截然不同。对加汉宁窗功率谱 $P(f) \ge 0$ 定义窄带能量集中度 $C_{440}$ 与维纳谱平坦度 $\mathrm{SF}$——**$\mathrm{SF}$ 的本质就是所有频点功率的“几何平均 ÷ 算术平均”**（分子 $\exp(\frac{1}{F}\sum \ln P)$ 即几何平均，分母 $\frac{1}{F}\sum P$ 即算术平均）：各频点能量越像白噪声那样均匀，两者越接近、比值趋向 `1`；若能量全集中在单根尖峰（如 `440 Hz`），极小底噪把几何平均拉到近 `0`、比值趋向 `0`：

$$C_{440} = \frac{\sum_{|f - 440| \le 20} P(f)}{\sum_{f} P(f)}, \qquad \mathrm{SF} = \frac{\exp\!\left(\frac{1}{F}\sum_{f} \ln\bigl(P(f) + \epsilon\bigr)\right)}{\frac{1}{F}\sum_{f} P(f) + \epsilon} \tag{9-18}$$

其中 $f$ 为离散频点中心频率（单位 `Hz`），$F \in \mathbb{Z}_+$ 为单边离散傅里叶变换的总频点数，$\epsilon = 10^{-18}$ 为防零数值稳定项；分子求和覆盖 `440 Hz` 中心、带宽 $\pm 20\ \mathrm{Hz}$（即 `[420, 460] Hz`）的窄带区间；无量纲指标 $C_{440}, \mathrm{SF} \in [0,1]$。下表按 `E09-12`（每频点加 $\epsilon = 10^{-18}$）横向对照三类信号（若有人在 `440 Hz` 附近吹口哨也会出现高集中度，仅凭功率谱不足以在未编码前独立认定提示态）：

| 信号类型 | `440 Hz` 集中度 $C_{440}$ | 维纳谱平坦度 $\mathrm{SF}$ | 教学门控抢话概率 | 频谱物理特征 |
|---|---|---|---|---|
| **`440 Hz` 纯正弦哨兵** | **`0.999999`** | **`0.000000`** | **`0.000611`** | 几乎全部能量集中在单根尖峰，几何平均近 `0` |
| **室内高斯底噪**（$\sigma=0.003$） | `0.003730` | `0.574560` | `0.845765` | 能量均匀铺满全频带，几何平均接近算术平均 |
| **`130 Hz` 谐波语音** | `0.000272` | `0.033996` | —（正常人声） | 能量集中在多根谐波齿但避开 `440 Hz` 窄带 |

</details>

![图48 PersonaPlex-7B 混合系统提示、KV Cache 永久钉住与 440 Hz 正弦波防抢话机制](../figures/fig48_ch09_personaplex_kv_prefill.png)

**三步读懂图 48**：① 左栏 `(a)` 在 $W=2048,\ S_p=300,\ 12.5\ \mathrm{Hz}$ 下，FIFO 逐出区间为 `(2048-300)/12.5 = 139.84 s` 至 `163.84 s`（曲线为模拟示意）；② 右栏 `(b)` 区分实验版（`70 ms / 0.99`）与发布版（`170 ms / 0.91`），均低于 `200 ms` 参考线；③ 失效边界：前缀越长、可直看的对话槽越短（如仅余 `1,748` 槽），订单号等结构化事实超过 `1,748` 帧仍会被逐出，须外存状态按需查回（第 10 章）。

<a name="sec-9-3-4"></a>

### 9.3.4 MiniCPM-o 4.5（`arXiv:2604.27393`）：9B 端侧 Omni-Flow 1 Hz 主动时分复用（TDM）

Moshi 与 PersonaPlex 只处理双向语音；端侧设备（`<12 GiB` 内存）若要同时看实时摄像头画面、听人声并主动开口，传统半双工全模态模型会在吐字期间阻塞新视频帧。OpenBMB 发布的 **MiniCPM-o 4.5**（9B、`Apache-2.0`）由 **SigLIP2**（`1 fps` 压至 `64` 视觉 token/秒）、**Whisper-medium**（$5\times$ 压至 `10` 音频 token/秒）、**Qwen3-8B** 统一主干与解耦 **CosyVoice2**（`~0.3B`，`25 Hz` FSQ 单码本 $3^8=6{,}561$ 异步流式合成 `24 kHz` 语音）组成。

其核心 **Omni-Flow 1 Hz 主动 TDM** 将墙钟切为 $\Delta T = 1.0\ \mathrm{s}$ 宏时间片（子片级边界原文未披露）：无论上一片是否在播音，每秒边界都把当前 `1 s` 视听感知包 $\mathbf{I}_k = [\langle\mathrm{vis}\rangle, \mathbf{V}_k, \langle\mathrm{aud}\rangle, \mathbf{A}_k]$（固定 `64 + 10 + 2 = 76` token）无阻塞追加进主干 KV Cache，随后主干输出一枚 `1 Hz` 主动门控 $g_k$——输出 `<LISTEN>` 则静听或立即打断停播，输出 `<SPEAK>` 则生成文本块交棒给异步语音头渲染 `25` 个 FSQ token，主干腾出手接收下一秒 $\mathbf{I}_{k+1}$。

$$\mathcal{S}_{1:K} = \Big[\, \mathbf{I}_1,\; \mathbf{O}_1,\; \mathbf{I}_2,\; \mathbf{O}_2,\; \dots,\; \mathbf{I}_K,\; \mathbf{O}_K \,\Big], \qquad g_k \in \big\{\langle\mathrm{SPEAK}\rangle,\; \langle\mathrm{LISTEN}\rangle\big\} \tag{9-19}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathcal{S}_{1:K}$ | 状态 | 主干共享 KV Cache 内严格交错的 $K$ 秒统一序列 | token 序列，每秒交错追加感知包与输出块 |
| $\mathbf{I}_k$ | 输入 | 第 $k$ 秒打包的视听感知包 | 固定 `76` token（`64` 视觉 + `10` 音频 + `2` 定界符） |
| $\mathbf{O}_k$ | 输出 | 第 $k$ 秒主干输出块（仅门控，或门控加文本块） | `LISTEN` 占 `1` token，`SPEAK` 占 `1 + 5` token（按算例） |
| $g_k$ | 调控 | 第 $k$ 秒 `1 Hz` 主动发声/静听二元门控 token | 取值 `{"<SPEAK>", "<LISTEN>"}` |

想象一个 3 秒厨房场景：第 1 秒水壶冒微气 $\to$ 写入 `76` 感知 token 加 `<LISTEN>`；第 2 秒水壶鸣笛 $\to$ 切 `<SPEAK>` 主动提醒“水开了”；第 3 秒用户应答“好，我关了” $\to$ 新片 $\mathbf{I}_3$ 切回 `<LISTEN>` 掐断余音。下表把 `E09-13` 的 6 秒序列 `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]` 摊成逐秒小账本（`LISTEN` 占 `76 + 1 = 77` KV token，`SPEAK` 占 `76 + 1 + 5 = 82` KV token；异步 FSQ 语音 token 不进入主干 KV）：

| 秒序 $k$ | 主动门控 $g_k$ | 主干 KV 增量（感知+门控+文本） | 累计主干 KV | 异步 FSQ 语音 token |
|---|---|---|---|---|
| `1` | `<LISTEN>` | `76 + 1 + 0 = 77` | `77` | `0` |
| `2` | `<LISTEN>` | `76 + 1 + 0 = 77` | `154` | `0` |
| `3` | `<SPEAK>` | `76 + 1 + 5 = 82` | `236` | `25` |
| `4` | `<SPEAK>` | `76 + 1 + 5 = 82` | `318` | `25` |
| `5` | `<LISTEN>` | `76 + 1 + 0 = 77` | `395` | `0` |
| `6` | `<SPEAK>` | `76 + 1 + 5 = 82` | **`477`** | `25`（6 秒合计 **`75`**） |

按 `50%` 发声占空比折算，每分钟主干增速为 `(77 + 82) / 2 × 60 =` **`4,770` token/min**（相对 Moshi `750` 槽/min，多出的预算买来 `1 fps` 实时视觉），配合滑窗管理（第 14 章与 [`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)）可稳跑 `<12 GiB` 端侧。

> **失效边界**：若强行把 TDM 周期压至 $\Delta T \to 80\ \mathrm{ms}$，视觉 token 速率将暴涨 $12.5\times$ 击穿端侧内存；反之纯语音快节奏通话若缺少子片级中断快路径，仅靠 `1 Hz` 宏片门控会带来最高 `1.0 s` 片界量化延迟，让播报刹不住车。

![图117 Moshi 同步双流时钟与 MiniCPM-o 4.5 1 Hz 主动时分复用（TDM）机制对比](../figures/fig117_concept_moshi_minicpm_tdm.png)

**三步读懂图 117**：① 左栏 `(a)` `12.5 Hz (80 ms)` 锁步网格靠 `7B Temporal + 6L Depth` 把理论延迟压到 `160 ms`；② 右栏 `(b)` `1 Hz` TDM 宏周期拼入视觉、音频与门控并驱动异步轻量 TTS 头，端侧显存压在 **`<12 GiB`**；③ 选型边界清晰：纯语音电话客服需要 `80 ms` 极速强插选左栏，端侧边看边说主动提醒选右栏。

<a name="sec-9-3-5"></a>

### 9.3.5 五大开源全双工时序范式横向对比与 2026-12 前沿

听者在系统说话时改口，哪些计算能继续、哪些输出必须暂停？把除 Moshi 与 MiniCPM-o 外的三条关键路线与 2026 年底新范式收束到同一条时间轴上，先看网络抖动吸收的显式边界——**SyncLLM**（`arXiv:2409.15594`，Meta AI & UW）将 Llama-3-8B 改造成按固定墙钟节拍 $T_c \in [160, 240]\ \mathrm{ms}$ 分块前瞻双方未来 $L_a$ 块单元的对话器。用**“单程存粮”**来记这条不等式很顺手：客户端手里提前囤好的前瞻音频存粮（$L_a T_c$），必须够撑过“单程网速 $\mathrm{RTT}/2$ 加上机房算下一块的时间 $T_{\mathrm{infer}}$”，下一块语音才能在盘子空之前准时接上、绝不断音；把不等式两边移项再乘以 `2`，就得到最大无卡顿往返时延 $\mathrm{RTT}_{\max}$：

$$L_a \cdot T_c \ge \frac{\mathrm{RTT}}{2} + T_{\mathrm{infer}} \implies \mathrm{RTT}_{\max} = 2\big(L_a T_c - T_{\mathrm{infer}}\big) \tag{9-20}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $L_a$ | 调控 | 模型提前预测双方单元的前瞻分块数 | 正整数，典型取 `1` 或 `2` 块 |
| $T_c$ | 结构 | 墙钟同步单个分块的音频时长 | 标量，单位 $\mathrm{ms}$，典型 `160–240 ms` |
| $\mathrm{RTT},\ \mathrm{RTT}_{\max}$ | 物理量/目标 | 广域网往返时延及无卡顿容忍上界 | 标量，单位 $\mathrm{ms}$，单程按 $\mathrm{RTT}/2$ 计 |
| $T_{\mathrm{infer}}$ | 物理量 | 服务端计算单个分块的推理耗时 | 标量，单位 $\mathrm{ms}$，须小于 $L_a T_c$ |

> **30 秒代入验算**：按 `E09-14` 取 $T_c = 200.0\ \mathrm{ms},\ T_{\mathrm{infer}} = 45.0\ \mathrm{ms}$。$L_a = 1$ 时 $\mathrm{RTT}_{\max} = 2(200 - 45) = \mathbf{310.0\ \mathrm{ms}}$；若跨洲网络 RTT 升至 `420.0 ms`，单程加推理为 `255.0 ms`，产生 **`55.0 ms`** 欠载断音。将前瞻增至 $L_a = 2$，无卡顿上限跃升至 **`710.0 ms`**（欠载清零），代价是交互响应滞后增加 `1` 块（`200 ms`）。

> **失效边界**：单靠拉大 $L_a$ 吸收高 RTT 会线性放大真实用户插话的感知滞后，当网络抖动超出 `400 ms` 且要求敏捷打断时，应改用边缘节点就近接入或本地前哨门控（第 10 章）。

其余四条开源时序范式各守一角：

1. **Freeze-Omni（`2411.00774`）与 FlexDuo（`2502.13472`）——L1 冻结主干与可插拔边车**：Freeze-Omni 训练期冻结语言主干参数（$\nabla_{\theta_{\mathrm{LLM}}}\mathcal{L}=\mathbf{0}$，即反向传播时不计算也不更新文本大模型的任何权重），仅靠三态隐态分类头控制听说；即使文本权重逐项不变，语音识别误差仍会影响作答，须以文字、原声与加噪语音对照验收。FlexDuo 则在外部显式引入 `Idle` 态与语义完整性缓冲，在 Fisher 语料上将误打断率降低 `24.9%`。
2. **SALMONN-omni（`2505.17060`，L2 免码本连续块流）**：绕开离散 RVQ 码本，把流式连续语音隐向量直连 Llama-3-8B 与连续合成器，借可学习 `thinking` 态统一轮次、回馈、回声抑制与打断。
3. **NemotronLabs VoiceChat（11B，`2609.21967`）与 X-Live Dual（`2612.14829`）——并行工具通道**：VoiceChat 用 FastConformer 辅路转写、主干并行预测语音与函数调用，借 `1,100 ms` 过渡垫话把 `1,580 ms` 串行查库冷场压至 `480 ms`（若工具在首包等待期即发起，冷场可再压至 `300 ms`）。X-Live Dual 共享冻结前 44 层、末 4 层分接对话与工具适配器；因两分支并行生成时互不见对方新 token，用户把“查周五”改“查周六”时，不能只凭对话口头答应算成功，须核对后台更新请求与回执日期。
4. **2026-12 轻量全双工与纯文本训练新路径**：开源社区一方面向紧凑端侧收敛，如 **`Duplex-Qwen3-4B`**（`arXiv:2612.28729`）探索基于 `4B` 轻量主干的全双工对话建模；另一方面 2026 年 12 月末预印本 ***Imagining***（`arXiv:2612.38500`，`2026-12-21..24`）探索以纯文本训练路径驱动流式全模态交互的新方向（两项新作的具体基准分均以各自原表实验条件为准）。

<details data-pdf-mode="open-compact">
<summary>进阶公式：VoiceChat 并行工具过渡语冷场模型（式 9-21）</summary>

首包等待 $T_{\mathrm{TTFP}}$ 结束时，系统同步播报时长 $T_{\mathrm{hold}}$ 的过渡垫话并发起耗时 $T_{\mathrm{tool}}$ 的工具查询，用户感知的冷场总时长为：

$$\Delta_{\mathrm{dead\text{-}air}}^{\mathrm{parallel}} = T_{\mathrm{TTFP}} + \max\!\big(0,\; T_{\mathrm{tool}} - T_{\mathrm{hold}}\big) \tag{9-21}$$

代入 `E09-15`（$T_{\mathrm{tool}}=1{,}400\ \mathrm{ms},\ T_{\mathrm{TTFP}}=180\ \mathrm{ms},\ T_{\mathrm{hold}}=1{,}100\ \mathrm{ms}$）：串行阻塞冷场 `1,580.0 ms`，式 (9-21) 并行冷场降至 **`480.0 ms`**（削减 `69.62%`）；若查询在等待首包时提前发出，余量减为 `120 ms`，总冷场 `300 ms`。核对线上日志时须确认工具请求的真实发出时间戳。

</details>

![图 9-SVG-1 五大开源全双工时序范式横向对比时间轴](../figures/svg/svg_ch09_duplex_paradigms.svg)

**三问读懂图 9-SVG-1**：

1. **这张 `0–1,000 ms` 统一线性时间轴对比哪五种开源范式（与下方表 9-1 严格一一对应）？** 从上到下依次为 `① Freeze-Omni`（L1 零文本权重改写 + 双缓冲与三态头，`370–953 ms`）、`② Moshi / PersonaPlex-7B`（L2 `12.5 Hz` 全双工双流并行 + 内心独白，PersonaPlex 发布版 `170 ms` / 实验版 `70 ms`）、`③ SyncLLM`（L2 墙钟 `200 ms` 固定时间槽前瞻双方）、`④ MiniCPM-o 4.5`（L2 `1 Hz` 视听宏片块级交错与 `<SPEAK>/<LISTEN>` 门控，`<12 GiB` 端侧）与 `⑤ SALMONN-omni / VoiceChat`（L2 免码本连续流思考态与并发工具平滑轮转）。
2. **在 `t = 400 ms` 红色竖虚线“用户开口插话”之后，五条轨怎样完成退让与切入？** Freeze-Omni 经双缓冲入块由三态头判停退让，再由冻结主干新生成写入缓冲；Moshi / PersonaPlex-7B 在 `70/170 ms` 级节拍内直接退让静听，并用内心独白先行接新答复；SyncLLM 在槽 3 槽尾切换、槽 4 切入新答复；MiniCPM-o 4.5 经门控快路径截断切回 `<LISTEN>`，再由新宏片交错输出 `<SPEAK>`；SALMONN-omni / VoiceChat 则切入 `thinking` 思考态或并行查库并平滑轮转输出新答复。
3. **这幅图直接支撑什么工程选型判断？** 零文本权重改写复用现成大语言模型选 Freeze-Omni；追求电话级亚 `200 ms` 极速打断选 Moshi / PersonaPlex-7B；高抖动广域网需要吸收 RTT 选 SyncLLM；`<12 GiB` 端侧边看边说主动提醒选 MiniCPM-o 4.5；强调低停顿抢话、高回馈恢复与并行工具调用选 SALMONN-omni / VoiceChat。

**表 9-1：五大开源全双工时序范式核心代表速查**（完整 20+ 模型谱系、早期过渡原型如 dGSLM / FlexDuo / Fun-Audio-Chat-Duplex / StepAudio 3 RT 及 268 仓筛选见[全景生态看板](../site/ecosystem.html)与 [`HB-02`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)）

| 代表模型（出处） | 范式与主干 | 核心时钟 / 控制机制 | 关键指标 / 特征 | 开源许可 |
|---|---|---|---|---|
| **Freeze-Omni**（`2411.00774`） | L1 隐态边车 · 冻结 Qwen2 | 隐态三分类头（$\nabla_{\theta_{\mathrm{LLM}}}\mathcal{L}=\mathbf{0}$） | 打断后语义 `3.62/5` | 研究开源（非商权重） |
| **Moshi / PersonaPlex-7B**（`2410.00037` / `2602.06053`） | L2 `12.5 Hz` 锁步双流 · 7B + Mimi | 17 路锁步 + 内心独白；PersonaPlex 加混合提示与 KV 钉住 | Moshi 理论 `160 ms`/实测 `~200 ms`；PersonaPlex 发布版 **`170 ms`**（实验版 `70 ms`） | CC-BY-4.0 / `MIT` + NVIDIA 开放 |
| **SyncLLM**（`2409.15594`） | L2 墙钟分块 · Llama-3-8B | `160–240 ms` 分块前瞻双方 $L_a$ 块 | 原生吸收广域网 RTT 抖动 | 研究开源 |
| **MiniCPM-o 4.5**（`2604.27393`） | L2 主动 TDM · 9B 视听 | Omni-Flow `1 Hz` 视听宏片 + `<SPEAK>/<LISTEN>` 门控 | `<12 GiB` 端侧边看边说 | **`Apache-2.0`** |
| **SALMONN-omni / VoiceChat (11B)**（`2505.17060` / `2609.21967`） | L2 免码本连续流 / 并行工具通道 | 动态 `thinking` 潜态 / 独立并行工具通道 | VoiceChat 停顿 TOR **`0.153`**，回馈恢复 **`93%`** | 开源仓库 / `OpenMDW v1.1` |

> **跨章边界（全双工强化学习对齐）**：单靠 SFT 易在“停顿克制”与“打断敏捷”间拉锯；**DuplexPO**（`arXiv:2607.07148`）用因子化奖励将交互时机与语义质量解耦优化，使打断退让达 `98.7%～100%`。完整 RL 推导归口[第 13 章 §13.3](13_audio-reinforcement-learning.md#sec-13-3)与[附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)，此处不重复展开。

---

<a name="sec-9-4"></a>

## 9.4 `[★★ 进阶选读]` 连续时间马尔可夫轮次风险率与语音活动预测（VAP）

离散五态机适合快速落地，若要追问**“停顿发生后第 $t$ 毫秒，对方续说与系统接话这两件互斥事件的概率如何连续演化？”**，就需要**连续时间马尔可夫链（CTMC）**与自监督**语音活动预测（VAP）**。核心直觉是“**多只随机闹钟竞跑**”：把双声道活动简化为四态（互静、仅用户、仅系统、双重叠），每个状态门外挂着通往其他状态的独立指数随机闹钟，瞬时风险率 $\lambda_{ij}$ 越快说明那只闹钟越心急——哪只闹钟先响就跳往哪态；VAP 则用神经网络直听实时语调，向前预测未来 `2.0 s` 的 256 联合态分布。

![图 9-SVG-2 四态 CTMC 风险环与 VAP 256 态非均匀时间窗编码示意](../figures/svg/svg_ch09_ctmc_vap_windows.svg)

**两问读懂图 9-SVG-2**：

1. **左栏 `(a)` 四态 CTMC 速率环怎样一眼算出“互静停顿 `0.222 s` 与系统接话 `66.7%`”？** 从顶部 `0:(0,0) 互静` 伸出两条箭头：向右去 `仅系统` 速率 `3.0 s^-1`、向左去 `仅用户` 速率 `1.5 s^-1`，总离开率为 `3.0 + 1.5 = 4.5 s^-1`，取倒数即平均驻留 `1/4.5 = 0.222 s`；两只闹钟竞跑，系统先响的概率就是 `3.0 / 4.5 = 66.7%`。同理，底部 `3:(1,1) 双重叠` 总离开率 `2.8 + 2.0 + 0.2 = 5.0 s^-1`，用户打断胜率 `2.8 / 5.0 = 56.0%`，虚线竖箭代表低概率双退场 $\lambda_{30} = 0.2$。
2. **右栏 `(b)` VAP 怎样把未来 `2.0 s` 编成 `0..255` 并聚合成 `115 / 26 / 115` 态？** 四个窗按 `0.2 / 0.4 / 0.6 / 0.8 s` 由密变疏（近处决定马上接不接话最要精度，远处看粗略趋势即可）；用户 4 个开关占低 4 位、系统 4 个开关占高 4 位，图中系统后三窗为 `1`、用户全 `0` 恰对应 $s = 224$。按窗长加权比较双方活跃时长，256 态互斥切为 `115` 保持态、`26` 平局态与 `115` 交接态，`E09-18` 在 TRP 场景下交接概率 `0.9074` 远高于保持 `0.0570`。

以下将完整生成元矩阵、矩阵指数演化表与 VAP 8-bit 编码手算收入抽屉（半群收敛与非齐次积分详见[附录 C §23.5](23_appendix-advanced-math.md#sec-23-5)）：

<details data-pdf-mode="open-compact">
<summary>展开 §9.4 完整推导：四态 CTMC 生成元、矩阵指数 ODE 与 VAP 256 态投影（式 9-22 ～ 9-25）</summary>

**第 1 部分 · 四态生成元矩阵 $\mathbf{Q}$ 与闹钟竞跑手算（式 9-22，`E09-17`）**：令状态 `0=(0,0)` 互静、`1=(1,0)` 仅用户、`2=(0,1)` 仅系统、`3=(1,1)` 双重叠，设定转移速率矩阵 $\mathbf{Q} \in \mathbb{R}^{4\times 4}$（单位 $\mathrm{s}^{-1}$）：

$$
\mathbf{Q} = \begin{pmatrix}
-4.5 & 1.5 & 3.0 & 0.0 \\
1.6 & -2.0 & 0.0 & 0.4 \\
1.4 & 0.0 & -2.2 & 0.8 \\
0.2 & 2.8 & 2.0 & -5.0
\end{pmatrix} \tag{9-22}
$$

其中非对角元 $Q_{ij} = \lambda_{ij} \ge 0\ (i \ne j)$ 表示状态 $i$ 跳往状态 $j$ 的瞬时风险率（闹钟速度，单位 $\mathrm{s}^{-1}$），对角元满足 $Q_{ii} = -\sum_{j \ne i} Q_{ij} \le 0$，保证每行和严格为 `0`（总离开率为 $-Q_{ii}$）。直接手算期望驻留时长 $\mathbb{E}[T_i] = 1/(-Q_{ii})$：互静 `0.222222 s`（吻合 `200 ms` TRP）、仅用户 `0.500000 s`、仅系统 `0.454545 s`、双重叠 `0.200000 s`。首次跳转竞争风险 $R_{ij}=Q_{ij}/(-Q_{ii})$（谁的闹钟先响）：互静由系统接话 `3.0/4.5 = 0.666667`、用户续说 `0.333333`；双重叠由用户打断获胜 `2.8/5.0 = 0.560000`、回馈穿越 `0.400000`、双退场 `0.040000`。

**第 2 部分 · 柯尔莫哥洛夫前向方程与矩阵指数通解（式 9-23 ～ 9-24）**：按极短步长 $\delta t \to 0^+$ 全概率展开并移项取极限，得到线性微分方程：

$$
\begin{aligned}
p_j(t + \delta t) &= p_j(t)\big(1 + Q_{jj}\delta t\big) + \sum_{i \ne j} p_i(t)\,Q_{ij}\delta t + o(\delta t), \\
\frac{d\mathbf{p}(t)}{dt} &= \lim_{\delta t \to 0^+} \frac{\mathbf{p}(t + \delta t) - \mathbf{p}(t)}{\delta t} = \mathbf{p}(t)\,\mathbf{Q}.
\end{aligned} \tag{9-23}
$$

**2 行水池分流手算**：从纯互静 $\mathbf{p}(0)=[1,0,0,0]$ 起步，行向量右乘 $\mathbf{Q}$ 直接抽出首行 $[1,0,0,0]\cdot\mathbf{Q} = [-4.5,\ +1.5,\ +3.0,\ 0.0]\ \mathrm{s}^{-1}$。
就像一满池水瞬间打开两道闸门：互静水池正以 `4.5`/秒向外泄水，其中 `1.5`/秒流向“仅用户”、`3.0`/秒流向“仅系统”、`0.0` 流向“双重叠”，四项相加恒为 `0`（总概率严格守恒）。

就像中学里的标量微分方程 $\mathrm{d}p/\mathrm{d}t = qp$ 的解是 $p(0)e^{qt}$ 一样，把单个常数 $q$ 推广成四阶方阵 $\mathbf{Q}$，按指数泰勒级数定义矩阵指数 $\exp(t\mathbf{Q})$，得到唯一通解：

$$\mathbf{p}(t) = \mathbf{p}(0)\exp(t\mathbf{Q}) = \mathbf{p}(0)\sum_{m=0}^{\infty} \frac{t^m}{m!}\,\mathbf{Q}^m \tag{9-24}$$

其中 $t \ge 0$ 为连续时间（单位 `s`），$\delta t > 0$ 为极短时间增量（单位 `s`），$o(\delta t)$ 为高阶无穷小余项（满足 $\lim_{\delta t \to 0^+} o(\delta t)/\delta t = 0$）。

本节将 $\mathbf{p}(t) = [p_0(t), p_1(t), p_2(t), p_3(t)] \in \mathbb{R}^{1\times 4}$ 显式定义为**行向量**概率分布（满足 $p_j(t) \ge 0$ 且 $\sum_{j=0}^{3} p_j(t) = 1$），因此微分方程与指数通解均按右乘 $\mathbf{p}(t)\mathbf{Q}$ 与 $\mathbf{p}(0)\exp(t\mathbf{Q})$ 书写。

从互静 $\mathbf{p}(0)=[1,0,0,0]$ 出发，一阶近似 $\mathbf{p}(0)(\mathbf{I}+0.1\mathbf{Q})=[0.55,0.15,0.30,0]$。注意区分两个相近但含义不同的数：在 $t = 0.10\ \mathrm{s}$ 时，精确矩阵指数给出“此时正好停在仅系统”的**时点占用概率 `0.2182`**（`0.218172`），而 `100 ms` 内“首次离开互静并跳进仅系统”的**首次跳入积分概率**为 $\int_0^{0.1}3e^{-4.5u}\mathrm{d}u = \mathbf{0.2416}$（`0.241581`）——**多出的 `0.0234` 正差在二次跳转**：部分在 `0.10 s` 前先跳进仅系统的轨迹，随后又在 `0.10 s` 到来前再次跳回互静或跳进双重叠，因此不再计入 $t = 0.10\ \mathrm{s}$ 的时点占用。下表汇总四时刻完整概率演化（全轨迹概率守恒误差 `3.77e-15`，中心差分 ODE 残差 `1.45e-9`）：

| 演化时刻 $t$ | `0:(0,0)` 互静 | `1:(1,0)` 仅用户 | `2:(0,1)` 仅系统 | `3:(1,1)` 双重叠 |
|---|---|---|---|---|
| `0.10 s` | `0.6607` | `0.1109` | **`0.2182`** | `0.0103` |
| `0.20 s` | `0.4724` | `0.1711` | **`0.3278`** | `0.0287` |
| `0.50 s` | `0.2739` | `0.2420` | **`0.4146`** | `0.0695` |
| `2.00 s`（趋近稳态） | `0.2295` | `0.2908` | **`0.3933`** | `0.0863` |

退化检验：二态链 $\mathbf{Q}_2=\begin{pmatrix}-a&a\\b&-b\end{pmatrix}$ 的闭式解析解 $p_0(t)=\frac{b+ae^{-(a+b)t}}{a+b}$ 在 $t=0.40\ \mathrm{s}$ 处小数点后 6 位与数值解完全一致。

**第 3 部分 · VAP 256 态联合投影（`arXiv:2205.09812`，式 9-25）**：将未来 `2.0 s` 切为 4 个由密变疏的非均匀窗（`0.2 / 0.4 / 0.6 / 0.8 s`——近处切细以抓准眼下交接瞬间，远处放宽以判断宏观主导权），双人各 4 窗编成 8-bit 共 256 态并用单一联合 Softmax 建模（避免 8 个独立 Sigmoid 错估双讲互斥），无需人工标注轮次。

按本书编码，用户 4 窗置低 4 位（位权 $2^0\dots 2^3$，占 `0..15`），系统 4 窗置高 4 位（整体左移 4 位即乘 $16 = 2^4$），使两人拼成唯一整数 $s=\sum_{k=0}^3 2^k(u_k+16v_k) \in \{0,\dots,255\}$。例如图 9-SVG-2 右栏中，用户未来四窗全静音 $u=(0,0,0,0)$、系统后三窗发声 $v=(0,1,1,1)$，手算编号为 $s = 0 + 16\times(2^1 + 2^2 + 2^3) = 16\times(2 + 4 + 8) = \mathbf{224}$（同理用户后三窗为 `14`，系统全四窗 `240`、前三窗 `112`，用户前三窗/全四窗 `7`/`15`）。按各窗时长加权比较双方总活跃时长，256 态精确互斥划分为 `115` 个交接态、`115` 个保持态与 `26` 个平局态；原论文图 4a 在静默期做 SHIFT/HOLD 二选一时每组只取单方活跃且末两窗必开的 4 态：

$$P_{\mathrm{shift}}(t) = \sum_{s \in \mathcal{S}_{\mathrm{sys}>\mathrm{usr}}} p_{\mathrm{VAP}, s}(t), \qquad P_{\mathrm{hold}}(t) = \sum_{s \in \mathcal{S}_{\mathrm{usr}>\mathrm{sys}}} p_{\mathrm{VAP}, s}(t) \tag{9-25}$$

其中 $u_k, v_k \in \{0, 1\}\ (k \in \{0, 1, 2, 3\})$ 分别表示第 $k$ 个未来时间窗内用户与系统是否活跃的二值位；$p_{\mathrm{VAP}, s}(t) \in [0, 1]$ 为时刻 $t$ 模型对联合态 $s \in \{0, \dots, 255\}$ 输出的 Softmax 概率（$\sum_{s=0}^{255} p_{\mathrm{VAP}, s}(t) = 1$）；交接态集合 $\mathcal{S}_{\mathrm{sys}>\mathrm{usr}}$ 与保持态集合 $\mathcal{S}_{\mathrm{usr}>\mathrm{sys}}$ 的基数各为 `115` 态（$|\mathcal{S}_{\mathrm{sys}>\mathrm{usr}}| = |\mathcal{S}_{\mathrm{usr}>\mathrm{sys}}| = 115$，另 `26` 态为平局集），聚合结果满足 $P_{\mathrm{shift}}(t), P_{\mathrm{hold}}(t) \in [0, 1]$。

在 `E09-18` 中，均匀极限给出 $P_{\mathrm{shift}}=P_{\mathrm{hold}}=115/256=0.449219$、$P_{\mathrm{tie}}=26/256=0.101562$；TRP 交权场景 $P_{\mathrm{shift}}=\mathbf{0.907412}$ 压倒 $P_{\mathrm{hold}}=0.057039$（平局 `0.035549`），句中保持场景镜像翻转，总和严格 `1.000000`。

- **失效边界**：齐次 CTMC 假设无记忆指数驻留，但真实话语时长呈单峰对数正态分布，故仅适合亚秒局部风险解析；生产预测须由神经网络实时输出时变风险率。

</details>

<a id="omni-mini-6"></a>

> **Omni-Mini 零 GPU 贯通站 6 / 9（Day 9 · 全双工五态状态机与施密特迟滞门控）**：承接 [站 5](06_multistream-omni-architectures.md#omni-mini-5)，先在 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html) 体验句中犹豫、回馈词与强插边界，再运行 `.venv/bin/python -m codes.chapters.ch11.chapter11_experiments --exercise E09-05` 核验参考解，并在 `codes/chapters/ch11/student/stubs.py` 补全 `todo_e11_02_vad_schmitt_hysteresis` 与 `todo_e11_05_duplex_five_state_fsm`（运行 `--mode student --check-student`）。完成后前往 [第 10 章 · 站 7](10_voice-agent-engineering.md#omni-mini-7) 闭合已播毫秒回滚。

---

<a name="sec-9-5"></a>

## 9.5 全双工定量前沿、许可选型与零 GPU 练习

<a name="sec-9-5-1"></a>

### 9.5.1 Full-Duplex-Bench 前沿、“实现鸿沟”与 2026-12 评测口径纠偏

遵循全书八要素性能口径，**表 9-2a** 与 **表 9-2b** 汇总 **Full-Duplex-Bench v1 / v1.5**（`arXiv:2503.04721`、`2507.23159`）的同协议对比（FDB v2 `2510.07838` 与 FDB v3 `2604.04847` 详表归口[第 15 章](15_evaluation-benchmarks-selection.md)与 [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）。两表严格分列 PersonaPlex **实验版**与**发布版**，且须区分 FDB v1 的回馈抢话率（`BC TOR`）与 v1.5 的回馈穿越恢复率（`BC Resumption`）。

**表 9-2a：停顿克制与回馈词自然度对比（越克制、越不断流越佳）**

| 模型 | 一手来源与版本 | 合成 Pause TOR $\downarrow$ | CANDOR Pause TOR $\downarrow$ | BC TOR $\downarrow$ / BC JSD $\downarrow$ | FDB v1.5 回馈穿越 $\uparrow$ |
|---|---|---|---|---|---|
| **dGSLM**（无文本基线） | FDB v1 (`2503.04721`) | `0.934` | `0.935` | `0.691` / `0.934` | — |
| **Moshi (7B)** | FDB v1 (`2503.04721`) | `0.985` | `0.980` | `1.000` / `0.957` | — |
| **Freeze-Omni** | FDB v1 (`2503.04721`) | `0.642` | `0.481` | `0.636` / `0.997` | — |
| **Gemini Live**（v1 历史基线） | FDB v1 (`2503.04721`) | `0.255` | `0.310` | **`0.091`** / `0.896` | — |
| **PersonaPlex 实验版** | [表 2](https://arxiv.org/html/2602.06053v1#S3.T2) | `0.584` | `0.662` | `0.327` / `0.649` | `41.8%`（BC-Through） |
| **PersonaPlex 发布版** | [表 6](https://arxiv.org/html/2602.06053v1) | `0.358` | `0.431` | `0.273` / `0.662` | — |
| **NemotronLabs VoiceChat (11B)** | [报告表 1～2](https://arxiv.org/html/2609.21967v2) | **`0.153`** | **`0.255`** | — / — | BC Resumption **`93.0%`** |

**表 9-2b：平滑轮转、打断退让与打断后语义质量对比**

| 模型 | Smooth Turn TOR $\uparrow$ | 平滑延迟 (s) $\downarrow$ | 打断 TOR $\uparrow$ | 打断后 GPT-4o (0–5) $\uparrow$ | 打断延迟 (s) $\downarrow$ |
|---|---|---|---|---|---|
| **dGSLM**（无文本基线） | `0.975` | `0.352` | `0.917` | `0.201` | `2.531` |
| **Moshi (7B)** | `0.941` | `0.265` | **`1.000`** | `0.765` | **`0.257`** |
| **Freeze-Omni** | `0.336` | `0.953` | `0.867` | `3.615` | `1.409` |
| **Gemini Live**（v1 历史基线） | `0.655` | `1.301` | `0.891` | `3.376` | `1.183` |
| **PersonaPlex 实验版** | `0.992` | **`0.070`** | `1.000` | `4.210` | `0.400` |
| **PersonaPlex 发布版** | `0.908` | `0.170` | `0.950` | `4.290` | `0.240` |
| **NemotronLabs VoiceChat (11B)** | `0.815` | `0.448` | **`1.000`** | **`4.330`** | `0.480` |

![图49 Full-Duplex-Bench 轮次延迟、停顿克制（Pause TOR）与打断响应帕累托前沿](../figures/fig49_ch09_fullduplex_bench_frontier.png)

**三步读懂图 49**：

1. **左栏 `(a)` 读两坐标帕累托前沿**：横轴为平滑接话延迟（越左越快），纵轴为 `1 - Pause TOR`（越上越克制），气泡大小示打断语义分，绿虚线连接互不支配点（注：图 49 与 `E09-16` 沿用 PersonaPlex 实验版 `0.070 s / 0.584`，并将 VoiceChat `0.815` 舍入为 `0.82`）。
2. **右栏 `(b)` 读六组四维柱图**：依次对比 CANDOR 停顿克制（金）、平滑接管（蓝）、打断退让（绿）与语义分除以 5（红）；dGSLM 与 Moshi 蓝绿高但金红极低。
3. **换检查点重算前沿**：把 PersonaPlex 换回公开发布版（`0.170 s / 0.358`）后仍比 VoiceChat 快，但更易在思考期抢话，且不再满足 `<100 ms` 延迟红线。

**什么是“实现鸿沟（Realization Gap）”？** Lu 等人（`arXiv:2606.19453`）指出，**模型在单项切片上看似学会轮次礼仪，投入连续真实对话却在“延迟、停顿克制、打断语义、多轮记忆”四维顾此失彼**。例如 Moshi (7B) 打断退让 `1.000`、延迟 `0.257 s`，但合成/CANDOR 停顿抢话达 `0.985 / 0.980`，语义分仅 `0.765 / 5.0`；Gemini Live v1 停顿克制（`0.255`）与语义分（`3.376`）更稳，平滑延迟却达 `1.301 s`；VoiceChat 停顿克制（`0.153`）与语义（`4.330`）领先，平滑延迟仍为 `448 ms`。

这一鸿沟亦源于语料与真实通话失配：ICASSP HumDial（`arXiv:2604.21406`）改用真人双通道评测重叠打断；**Talking Turns**（`2503.01174`）测轮次衔接与静默；**WildTurn**（`2608.28630`）发布约 `2,981` 小时真实立体声与主动控制器；*ConversationalVoice*（`2609.08147`）研究对话分离重构数据属性（下游训练收益待验）。

**截至 `2026-12-25` 的两条商业评测铁律**：① 区分 `2026-12-16` 上线的商用新基线（`gemini-live-1` / `gemini-live-duplex-1`）与表 9-2 历史 `Gemini Live (v1)`，勿跨代混比；② `Tau3-Voice / Tau2-Voice` 各行采用不同 `user_simulator` 版本（`user_sim_v1.1` / `v1.0`）或独立套件，跨版本不得直接排名（详表见[第 15 章](15_evaluation-benchmarks-selection.md)与[生态看板](../site/ecosystem.html)）。

<details>
<summary>展开 2026-12-25 商业真全双工新基线与 9 模型 Tau3-Voice / Tau2-Voice 口径勘误细目</summary>

- **商业真全双工新基线（`2026-12-16`，Live Interactions `v1beta`）**：Google DeepMind 同时上线 **`gemini-live-1`**（生产默认，带 95% 隐式上下文缓存）与原生真全双工音视频同辈模型 **`gemini-live-duplex-1`**（按秒双表计费加后台思考 token：纯音频 `$0.09/min`、音视频 `$0.105/min`、待机 `$0.02/min`），切忌与 2025 年初历史 `Gemini Live (v1)` 混淆。
- **`Tau3-Voice`（`user_sim_v1.1` 口径）**：`Ava Zero` 达 `91.0%`（EN 三领域，6 语种为 `86.0%`）；`phonic-1.1` 达 `89.9%`。
- **`Tau3-Voice`（`user_sim_v1.0` 口径）**：依次为 `gpt-live-1`（`81.7%`）、已于 `2026-10-14` 退役的 `grok-voice-think-fast-1.0`（`67.3%`，不可移花接木给现役 `Grok Voice 3.0`）、`Qwen3.5-Omni-Plus-Realtime`（`53.7%`）、`Gemini 3.1 Flash Live Preview`（`43.8%`）、`gpt-realtime-2`（`42.4%`）与级联基线（`31.2%`）。
- **`Tau Voice v2`（Google 官方独立套件）**：`gemini-4-live` 达 `79.6%`（TTFA `0.39 s`）。

</details>

<a name="sec-9-5-2"></a>

### 9.5.2 开源组件四层许可雷区与全章失效边界总表

生产拼装全双工栈须同步核查代码、权重、训练数据与平台绑定四层许可（全书总账见[第 15 章 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5)，下表对应 `E09-18`）：

| 组件名称 | 核心定位 | 代码 / 权重许可 | 生产部署合规结论 |
|---|---|---|---|
| **Silero VAD** | 声学 VAD（`~1.9 MiB`） | `MIT` / `MIT` | **无限制商用首选**，零遥测、无框架锁死 |
| **FireRedVAD**（`2603.10420`） | `0.6M` DFSMN VAD（`97.57%` F1） | `Apache-2.0` / `Apache-2.0` | **无限制商用首选**，可平替带竞业限制的 TEN VAD |
| **Daily Smart-Turn v3** | 音频原生 EOT（`7.6 MiB INT8`，23 语种） | `BSD-2-Clause` / `BSD-2-Clause` | **无限制商用首选**，不依赖 LiveKit 生态 |
| **Fish `realtime1-mini-atd`** | `320 ms` 块级音频 ATD（`2612.21921`） | **FACL v1.0/1.1** | **受限商用**：联合年营收 `<$500k` 免费，禁止托管服务（Hosted Services） |
| **LiveKit Turn Detector** | 文本 EOT（`378 MiB INT8`） | `Apache-2.0` / **LiveKit 专属受限** | **平台锁死风险**：仅限 LiveKit Agents 内使用，不可独立复用 |
| **TEN VAD / TEN Turn Detection** | `10 ms` VAD 与三态轮次检测 | **Apache-2.0 附加非 OSI 条款** | **竞业与端侧限制**：禁终端消费设备分发及与 Agora 竞争，须法务核准 |
| **NVIDIA PersonaPlex-7B** | 零样本音色/角色双流模型 | `MIT` / **NVIDIA Open Model License** | **商用友好**（附 Moshi/Mimi CC-BY-4.0 署名） |
| **NVIDIA VoiceChat (11B)** | 并行工具通道双流模型（`2609.21967`） | 开放代码 / **`OpenMDW v1.1`** | **偏研究向开放权重**：区别于 PersonaPlex，商用前须法务复核 |
| **MiniCPM-o 4.5 (9B)** | `<12 GiB` 端侧 1 Hz 音视频全双工 | `Apache-2.0` / `Apache-2.0` | **商用友好**，适合端侧/私有化音视频助手 |

下表收束全章六大核心机制的一句话可证伪失效边界与补救手段：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|---|
| **固定 VAD 尾挂计时** | 单人清晰朗读或简单命令 | 句末与思考停顿重叠于 `300～650 ms` 时，固定阈值无法同时实现误截断 `<15%` 与延迟 `<300 ms` | 叠加音频原生 EOT（Smart-Turn v3）或式 (9-7) 自适应窗 |
| **二态 `LISTEN/SPEAK`** | 严格半双工无回馈指令 | 遇 `200～400 ms` 附和“嗯/对”触发 `100%` 假打断冷场，遇句中犹豫必抢话碰撞 | 升级五态机（引入 `WAIT` 与 `DUAL`，式 9-3～9-4） |
| **无 AEC 外放打断** | 佩戴耳机或声学隔离 | 外放漏声大于 `-15 dB` 时，纯回声段即触发持续自打断死循环 | 在硬件边界串联 AEC3/NLMS（第 10 章 §10.3.3）+ 背景人声消除（BVC，Background Voice Cancellation） |
| **按生成进度写历史** | 生成与播放严格同步 | `RTF = 0.15` 合成 8 s 播报于 2 s 打断（清缓冲 `80 ms`），仅听 5/18 词，直接全写将引入 `72.22%` 幻影上下文 | 客户端按实播截断回滚（第 10 章 §10.3.2）或自监听（式 9-8） |
| **FIFO 滑窗双流模型** | 总帧数 $< W$ 的极短会话 | 全局步达 $W + S_p - 1$ 时提示全部逐出，提示注意力归零 | PersonaPlex 永久 KV 钉住（式 9-15）+ 外存关键状态 |
| **无独立通道工具调用** | 纯闲聊或零外部查询 | 时间锁死音频流中串行执行 `>1 s` API 必留超 `1.5 s` 冷场 | DuplexSLA 三通道、VoiceChat 并行轨或第 10 章双脑解耦 |

<a name="sec-9-5-3"></a>

### 9.5.3 18 道零 GPU 练习（E09-01 ～ E09-18）

全章 18 道练习由纯 NumPy 零 GPU 脚本实现（核文件 [`duplex_state_machine.py`](../codes/chapters/ch11/core/duplex_state_machine.py) 与 [`vad_eot_hangover.py`](../codes/chapters/ch11/core/vad_eot_hangover.py)），在仓库根目录推荐优先使用 `omni_lab.py` 按现行题号单题追踪运行（`0.5 s` 内可一次性验真全部数值与 10 段立体声试听）：

```bash
# 主推：按现行题号单题运行并打印分步追踪（自动映射至 ch11 代码包）
.venv/bin/python scripts/omni_lab.py run E09-05 --trace
# 全章 18 题一键汇总与 10 段立体声试听校验
.venv/bin/python scripts/omni_lab.py run ch09
.venv/bin/python -m codes.chapters.ch11.chapter11_experiments
.venv/bin/python -m codes.chapters.ch11.examples.generate_ch11_audio --check
```

正文直接列出 **5 道核心必做题**（涵盖尾挂延迟税、投机预生成、五态状态机、AEC 救场与幻影上下文回滚，其中 `E09-04`、`E09-07`、`E09-08` 题干已内嵌自包含物理算式，无需先翻第 10 章）；其余 **13 道拓展与进阶练习**折叠在文末抽屉中按需演练：

| 四阶学习路线 | 题号分布 | 训练重点 |
|---|---|---|
| **第一阶 · 热身直觉** | `E09-02`、`E09-04`（正文）；`E09-01`、`E09-09`（拓展） | 200 ms TRP 节拍、VAD 尾挂税、投机预生成与 L0～L2 延迟地板 |
| **第二阶 · 核心门控** | `E09-05`、`E09-08`（正文）；`E09-03`、`E09-06`（拓展） | 五态 FSM、幻影上下文截断、自适应 EOT 与重叠分流 |
| **第三阶 · 架构仿真** | `E09-07`（正文）；`E09-10`、`E09-13`～`E09-16`（拓展） | NLMS AEC（`~30 dB` 级 ERLE）、Moshi、TDM、SyncLLM 与 FDB 前沿 |
| **第四阶 ★ · 前沿合规** | `E09-11`、`E09-12`、`E09-17`、`E09-18`（拓展） | KV 钉住与 `440 Hz` 哨兵、CTMC 矩阵指数、VAP 256 态与四层许可 |

<a id="e09-02"></a>

#### E09-02：`[核心 · 纸笔+零 GPU]` 声学 VAD 施密特迟滞与尾挂延迟税的刚性权衡

一条 $61$ 帧（帧移 $H_{\mathrm{ms}} = 20\ \mathrm{ms}$）语音概率序列依次包含：有效语音、$80\ \mathrm{ms}$（4 帧）塞音闭阻微断、续音、$240\ \mathrm{ms}$（12 帧）句中犹豫停顿、末尾语音与 $300\ \mathrm{ms}$ 最终静音。运行 `.venv/bin/python scripts/omni_lab.py run E09-02 --trace`（高门限 `0.65`、低门限 `0.35`、起音 `2` 帧），在 $N_{\mathrm{hang}} \in \{1, 5, 13\}$ 下统计触发端点数，并按式 (9-6) 计算尾挂延迟税。

> **做前直觉预判**：要跨过 `12` 帧犹豫停顿，尾挂帧数必须严格多加 `1` 帧（`13` 帧），对应每句尾端固定多付超 `250 ms` 冷场税。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示**：尾挂窗须**严格大于**间隙帧数才不会倒数归零误切（塞音占 4 帧，犹豫占 12 帧）。
- **最终答案**：① $N_{\mathrm{hang}} = 1 \implies \Delta_{\mathrm{hang}} = \mathbf{20.0\ \mathrm{ms}}$，误切为 **`3`** 段；② $N_{\mathrm{hang}} = 5 \implies \mathbf{100.0\ \mathrm{ms}}$，跨过塞音但仍在犹豫处切为 **`2`** 段；③ $N_{\mathrm{hang}} = 13 \implies \mathbf{260.0\ \mathrm{ms}}$，收敛为 **`1`** 个完整端点，代价是每句尾端必多等 `260.0 ms`（常见误区是取 $N_{\mathrm{hang}}=12$，第 12 帧恰扣至 `0` 触发误切）。

</details>

<a id="e09-04"></a>

#### E09-04：`[核心 · 纸笔手算]` 投机预生成（`EagerEndOfTurn`）延迟收益与算力账本

某流式端点检测器在最终确认前 $\Delta_{\mathrm{eager}} = 180.0\ \mathrm{ms}$ 提前启动 LLM 投机预生成，已知 LLM 首 token 延迟 $T_{\mathrm{TTFT}} = 200.0\ \mathrm{ms}$；若用户续说须作废的投机预算为 $N_{\mathrm{spec}} = 12$ token（常规单轮回复 $N_{\mathrm{turn}} = 60$ token）。依据以下两条自包含物理算式（服务端完整分析另见第 10 章 §10.2.3）：

- 期望延迟节省：$\mathbb{E}[\Delta T_{\mathrm{save}}] = p_{\mathrm{hit}}\min\!\big(\Delta_{\mathrm{eager}},\, T_{\mathrm{TTFT}}\big)$；
- 期望额外算力浪费占比：$W_{\mathrm{spec}} = (1 - p_{\mathrm{hit}})\cdot (N_{\mathrm{spec}} / N_{\mathrm{turn}})$。

分别核算命中率 $p_{\mathrm{hit}} = 0.78$ 与 $p_{\mathrm{hit}} = 0.50$ 时的期望延迟节省与算力浪费占比（运行 `.venv/bin/python scripts/omni_lab.py run E09-04 --trace`）。

> **做前直觉预判**：高命中率（`78%`）时能省掉超 `140 ms` 首字延迟，而作废的短预生成仅占全轮 `20%`，整体额外算力浪费应压在 `5%` 以内。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **关键一步**：单次命中可隐藏上限 $\min(180.0, 200.0) = 180.0\ \mathrm{ms}$；单次误判作废占比 $12/60 = 20.0\%$。
- **最终答案**：$p_{\mathrm{hit}} = 0.78$ 时节省 **`140.4 ms`**（超 `140 ms` 体感提速）、浪费 **`4.4%`**（不足 `5%` 额外算力）；$p_{\mathrm{hit}} = 0.50$ 时节省 **`90.0 ms`**、浪费 **`10.0%`**。常见误区是在 $\Delta_{\mathrm{eager}} > T_{\mathrm{TTFT}}$ 时忘了取 $\min$ 而虚报节省。

</details>

<a id="e09-05"></a>

#### E09-05：`[核心 · 纸笔+零 GPU]` Lu 等人五态全双工 FSM 对比朴素二态 VAD 轨迹

在 `22` 拍（$t = 0\dots 21$，`80 ms`/帧）对话轨迹上运行 `.venv/bin/python scripts/omni_lab.py run E09-05 --trace`，依次安排：`320 ms` 犹豫停顿（$p_{\mathrm{eot}} = 0.20$）、完整句交权（$p_{\mathrm{eot}} = 0.88$）、播报期 `240 ms` 轻声回馈（$p^{\mathrm{int}} = 0.18$）及连续强打断（$p^{\mathrm{int}} = 0.85$，确认门限 $K_{\mathrm{int}} = 2$）。对比式 (9-3)～(9-4) 五态机与朴素二态 VAD 的出错次数。

> **做前直觉预判**：五态机靠 `WAIT` 与 `DUAL` 缓冲应做到犹豫 `0` 误抢、回馈不断流，而强插须连满 `2` 帧才在 $t=20$ 触发清队列退让。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **最终答案**：五态机完整覆盖 `IDLE / LISTEN / WAIT / SPEAK / DUAL`，在犹豫期达成 **`0` 次误抢**（$c^{\mathrm{wait}}=4 < 8$），在回馈期完成 **`1` 次回馈穿越续说**（$c^{\mathrm{ov}}=3 \le 6,\ c^{\mathrm{int}}=0$），在 $t=20$（$c^{\mathrm{int}}=2$）触发 **`1` 次退让回滚**；朴素二态 VAD 出现 **`2` 帧犹豫误抢**与 **`1` 次回馈骤停**。把 `bargein_confirm_frames` 降为 `1` 虽快 `80 ms`，但偶发单帧杂音易误断。

</details>

<a id="e09-07"></a>

#### E09-07：`[核心 · 零 GPU 仿真]` 扬声器回声自打断环路与 NLMS AEC 救场

在 `16 kHz`、`1.60 s` 多径房间模型（种子 `907`，直达延迟 `18` 样点、增益 `0.42` + 两条反射；远端播报 `[0.05, 1.55] s`，近端用户 `1.05 s` 真打断）上运行 `simulate_echo_self_interruption`，串联带双讲检测（DTD）冻结的 `48` 抽头 NLMS 消除器（$\mu_{\mathrm{step}} = 0.60,\ \varepsilon = 10^{-4}$）。依据以下两条自包含物理算式（客户端冷启动分析另见第 10 章 §10.3.3）：

- 残差与 NLMS 权更新：$e[n] = d[n] - \mathbf{w}^\top[n]\mathbf{x}[n]$，$\mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\mu_{\mathrm{step}}}{\|\mathbf{x}[n]\|_2^2 + \varepsilon} e[n]\mathbf{x}[n]$（双讲触发时冻结 $\mathbf{w}$）；
- 纯回声窗抵消深度：$\mathrm{ERLE} = 10\log_{10}\!\big(\mathbb{E}[d^2[n]] / \mathbb{E}[e^2[n]]\big)$；
- 符号对应：$d[n]$ 为麦克风近端采样，$\mathbf{x}[n]\in\mathbb{R}^L$ 为扬声器远端参考向量（$L=48$ 抽头），$\mathbf{w}[n]\in\mathbb{R}^L$ 为自适应滤波权向量，$e[n]$ 为抵消后残差信号。

对比开启 AEC 前后在纯回声段 `[0.35, 1.00] s` 的虚假自打断帧数、ERLE 及真打断段检出帧数（帧移 `20 ms`，VAD 门限 `0.60`，运行 `.venv/bin/python scripts/omni_lab.py run E09-07 --trace`）。

> **做前直觉预判**：无 AEC 时远端播音漏入麦克风必然把整段纯回声窗几乎全判成自打断；开启 DTD-NLMS AEC 后虚假自打断应清零且真插话不受伤。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示**：纯回声段需迅速收敛压平漏声；`1.05 s` 用户真开口时 DTD 必须立刻冻结权重，防止把人声当误差抵消。
- **最终答案**：无 AEC 时纯回声段触发 **`32` 帧虚假自打断**；开启 DTD-NLMS AEC 后纯回声段取得 **`27.76 dB` ERLE**，虚假自打断清零至 **`0` 帧**，并在 `[1.09, 1.42] s` 完整保留 **`15` 帧**真打断检出。

</details>

<a id="e09-08"></a>

#### E09-08：`[核心 · 纸笔手算]` 快于实时合成的幻影上下文陷阱与实播截断回滚

流式 TTS 以 $\mathrm{RTF} = 0.15$ 合成一条含 `18` 个英文词、总时长 $T_{\mathrm{audio}} = 8{,}000.0\ \mathrm{ms}$ 的播报；前 `5` 词截止于 `1,980 ms`，第 `6` 词中点位于 `2,090 ms`。用户在 $t_{\mathrm{barge}} = 2{,}000.0\ \mathrm{ms}$ 打断，清缓冲耗时 $t_{\mathrm{flush}} = 80.0\ \mathrm{ms}$。依据以下两条自包含物理算式（客户端截断协议另见[第 10 章 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2)）：

- 合成墙壁耗时与实播截断时刻：$T_{\mathrm{wall}} = T_{\mathrm{audio}} \cdot \mathrm{RTF}$，$t_{\mathrm{end}} = t_{\mathrm{barge}} + t_{\mathrm{flush}}$；
- 词中点已听判据：词起止 $[t_m^{\mathrm{start}}, t_m^{\mathrm{end}}]$ 满足 $\frac{1}{2}(t_m^{\mathrm{start}} + t_m^{\mathrm{end}}) \le t_{\mathrm{end}}$ 记为已听保留，否则作为幻影词裁除。

计算合成墙壁耗时、截断时刻 $t_{\mathrm{end}}$、已听词数、裁除幻影词数与防污染比例（运行 `.venv/bin/python scripts/omni_lab.py run E09-08 --trace`）。

> **做前直觉预判**：`RTF = 0.15` 让 8 秒音频在 `1.2 s` 就全算完，而用户在 `2 s` 打断时其实只听了不到三分之一，未回滚的历史污染应高达七成左右。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **最终答案**：合成墙壁耗时 $T_{\mathrm{wall}} = 8{,}000.0 \times 0.15 = \mathbf{1{,}200.0\ \mathrm{ms}}$（比打断早 `800 ms` 即算完入队）；实播截断时刻 $t_{\mathrm{end}} = 2{,}000.0 + 80.0 = \mathbf{2{,}080.0\ \mathrm{ms}}$；前 **`5` 词**保留，自第 `6` 词（`2,090 > 2,080 ms`）起 **`13` 词**为未听幻影词，截断回滚共防止 $13/18 = \mathbf{72.22\%}$ 历史污染。

</details>

<details>
<summary>拓展练习（13 题）：TRP、EOT、重叠、架构与前沿（E09-01/03/06/09–18）</summary>

<a id="e09-01"></a>

#### E09-01：`[热身 · 纸笔+零 GPU]` 人类 TRP 轮次间隔分布与 Levinson 认知悖论

在 $N = 2{,}000$ 轮模拟间隔（种子 `901`，`25 ms` 分箱）上运行 `simulate_human_trp_gap_stats`，统计众数、中位数、负偏移重叠占比与 $[0, 400]\ \mathrm{ms}$ 占比；按式 (9-1)～(9-2) 求 $T_{\mathrm{plan}}=600.0\ \mathrm{ms},\ T_{\mathrm{init}}=0,\ \Delta_{\mathrm{TRP}}=200.0\ \mathrm{ms}$ 时的提前量。

- **参考答案**：众数 **`212.5 ms`**、中位数 **`190.5 ms`**、`0～400 ms` 占 **`77.0%`**（`0.7700`）、负偏移占 **`12.95%`**（`0.1295`）；前瞻提前量 $T_{\mathrm{lead}} = 600.0 - 200.0 = \mathbf{400.0\ \mathrm{ms}}$（占规划总耗时 **`66.67%`**；若规划升至 `800 ms` 则升至 `75%`）。

<a id="e09-03"></a>

#### E09-03：`[核心 · 纸笔+零 GPU]` 固定声学静音计时对比语义/韵律自适应 EOT

按式 (9-7) 取 $\tau_{\min}=180\ \mathrm{ms},\ \tau_{\max}=1{,}200\ \mathrm{ms},\ \gamma=1.5,\ p_{\mathrm{eot}}=0.65 p_{\mathrm{sem}}+0.35 p_{\mathrm{pros}}$：手算完整问句（`0.90, 0.85`，静音 `320 ms`）与句中犹豫（`0.15, 0.20`，静音 `420 ms`）的超时与触发；在 $N=400$ 样本（种子 `903`，`evaluate_vad_vs_eot_roc`）对比固定 `400 ms` 计时与自适应 EOT。

- **参考答案**：完整问句 $p_{\mathrm{eot}}=0.8825 \implies \tau_{\mathrm{end}}=\mathbf{221.08\ \mathrm{ms}}$（`320 >= 221.08` 触发接话）；句中犹豫 $p_{\mathrm{eot}}=0.1675 \implies \tau_{\mathrm{end}}=\mathbf{954.78\ \mathrm{ms}}$（`420 < 954.78` 继续等）。`400` 样本上固定计时 `AUC = 0.5895`、误截断 **`59.5%`**；自适应 EOT 达 **`AUC = 0.9918`**、误截断 **`3.0%`**，全部 `200` 个完整句平均配置窗 **`269.69 ms`**（实触发 `182` 条均 **`261.19 ms`**）。

<a id="e09-06"></a>

#### E09-06：`[核心 · 纸笔手算]` 系统播报期四类重叠声学事件的联合判别

依式 (9-5)（阈值 `0.55`，前置门控 $\eta_{\mathrm{harm}} < 0.35 \to 0.05$、$\mathrm{SNR} < 3.0\ \mathrm{dB} \to 0.15$）判别四例：① 轻声回馈（`280 ms, 7.0, 0.92, 14.0 dB, 0.80`）；② 强力打断（`520 ms, 18.0, 0.05, 16.0 dB, 0.82`）；③ 远场旁白（`900 ms, 1.2 dB, 0.72`）；④ 咳嗽噪声（`190 ms, 22.0, 15.0 dB, 0.18`）。

- **参考答案**：① **`0.0801`**（回馈词，保持双工续说）；② **`0.8554`**（真打断，退让并回滚）；③ **`0.15`**（SNR 拦截，旁白忽略）；④ **`0.05`**（谐波度拦截，瞬态噪声忽略）。

<a id="e09-09"></a>

#### E09-09：`[热身 · 纸笔手算]` L0 ～ L2 全双工架构的端到端延迟地板账本

求和对比：① 典型 L0（`20+35+180+140+180+60+120+50`）；② 投机 L0（`20+25+90+60+95+30+65+40`）；③ L1 边车（`80+120+110+60`）；④ L2 Moshi（`12.5 Hz`, $\Delta_a=1$, 加 `40.0 ms` 开销）。求各延迟及 L0 与 L2 预算比。

- **参考答案**：典型 L0 **`785.0 ms`**、投机 L0 **`425.0 ms`**、L1 **`370.0 ms`**、L2 Moshi 理论 **`160.0 ms`** / 预算 **`200.0 ms`**；预算加速比 $785.0 / 200.0 = \mathbf{3.925\times}$。

<a id="e09-10"></a>

#### E09-10：`[实验 · 纸笔+零 GPU]` Moshi 12.5 Hz 双流偏移延迟与链式分解

在 Moshi（`12.5 Hz`、每路 `8` 码本、`2,048` 词表）按式 (9-11)～(9-14) 核算 $\Delta_a\in\{1,2\}$ 理论延迟、单路码率、总流数，并运行 `moshi_rq_step_probabilities`（种子 `910`）检验链式残差。

- **参考答案**：$\Delta_a=1 \Rightarrow \mathbf{160.0\ \mathrm{ms}}$、$\Delta_a=2 \Rightarrow \mathbf{240.0\ \mathrm{ms}}$；单路码率 **`1,100 bps`**（`1.1 kbps`），并发总流 **`17`** 路；文本对数概率 `-5.86064941` 加 8 码本和 `-21.88616320` 得 `-27.74681261`，联合残差精确 **`0.0`**。

<a id="e09-11"></a>

#### E09-11：`[挑战 ★ · 零 GPU]` PersonaPlex 永久 KV 钉住对比 FIFO 滑窗淘汰

在 $W=64,\ S_p=16,\ d_h=32$（种子 `911`，`personaplex_kv_pinning_attention`）按式 (9-15)～(9-17) 对比 $t\in\{24, 63, 80, 239\}$ 的提示注意力质量与人设余弦。

- **参考答案**：窗内 $t=24, 63$ 相同（注意力 `0.718616 / 0.302610`，余弦 `0.978935 / 0.870378`）；越窗 $t=80, 239$ 时 FIFO 注意力归 **`0.0`**、余弦跌至 **`-0.121553` / `0.014141`**，KV 钉住保持 **`0.323659` / `0.271385`**，余弦维持 **`0.865233` / `0.877110`**（第 `64` 步剩 15 槽、第 `79` 步全逐出；若钉住 56 槽则对话仅余 8 槽）。

<a id="e09-12"></a>

#### E09-12：`[挑战 ★ · 零 GPU]` PersonaPlex 440 Hz 纯正弦用户哨兵频谱分离度

在 `16 kHz`、`0.32 s` 下运行 `personaplex_440hz_sentinel_separation`（种子 `912`），按式 (9-18) 计算 `440 Hz` 纯正弦、高斯底噪（$\sigma=0.003$）与 `130 Hz` 谐波语音的 $C_{440}$、$\mathrm{SF}$ 与教学门控抢话概率（$z=1.8-4\min(r/0.15,1)-5.2C_{440}$）。

- **参考答案**：`440 Hz` 哨兵 $C_{440}=\mathbf{0.999999},\ \mathrm{SF}=\mathbf{0.000000}$、概率 **`0.000611`**；底噪 $C_{440}=0.003730,\ \mathrm{SF}=0.574560$、概率 **`0.845765`**；谐波语音 $C_{440}=0.000272,\ \mathrm{SF}=0.033996$。注意幅度与频谱同时变化，不能全归因于频率。

<a id="e09-13"></a>

#### E09-13：`[核心 · 纸笔手算]` MiniCPM-o 4.5 Omni-Flow 1 Hz 主动 TDM 账本

按式 (9-19) 设每 `1.0 s` 感知包 `64+10+2=76` token，后接 `1` 门控；`SPEAK` 另加 `5` 文本 token 并异步产出 `25` FSQ token。求 `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]` 6 秒总 KV、FSQ 及 `50%` 占空比每分钟增速。

- **参考答案**：`LISTEN` 片 `77`、`SPEAK` 片 `82` KV token；6 秒共 **`477` KV token** 与 **`75` FSQ token**；`50%` 占空比均值 `79.5 tok/s`，折合 **`4,770.0` token/min**。

<a id="e09-14"></a>

#### E09-14：`[核心 · 纸笔手算]` SyncLLM 同步分块前瞻与广域网 RTT 吸收界

设 $T_c=200.0\ \mathrm{ms},\ T_{\mathrm{infer}}=45.0\ \mathrm{ms}$，按式 (9-20) 核算 $L_a\in\{1, 2\}$ 的 $\mathrm{RTT}_{\max}$ 及 `420 ms` 跨洋网欠载时长。

- **参考答案**：$L_a=1 \implies \mathrm{RTT}_{\max}=\mathbf{310.0\ \mathrm{ms}}$，`420 ms` 欠载 **`55.0 ms`**；$L_a=2 \implies \mathrm{RTT}_{\max}=\mathbf{710.0\ \mathrm{ms}}$，`420 ms` 欠载 **`0.0 ms`**。

<a id="e09-15"></a>

#### E09-15：`[核心 · 纸笔+零 GPU]` Freeze-Omni L1 零梯度侧头与 VoiceChat 并行工具减冷场

运行 `freeze_omni_l1_gate` 核验三态标签与主干梯度范数；按式 (9-21) 取 $T_{\mathrm{tool}}=1{,}400.0\ \mathrm{ms},\ T_{\mathrm{TTFP}}=180.0\ \mathrm{ms},\ T_{\mathrm{hold}}=1{,}100.0\ \mathrm{ms}$ 对比串行与并行垫话冷场。

- **参考答案**：Freeze-Omni 正确输出 `CONTINUE_LISTEN / START_SPEAK / STOP_SPEAK_BARGEIN`，主干梯度范数严格 **`0.0`**；串行冷场 **`1,580.0 ms`**，并行冷场 **`480.0 ms`**，净减 `1,100.0 ms`（削减 **`69.62%`**）。

<a id="e09-16"></a>

#### E09-16：`[核心 · 纸笔+零 GPU]` Full-Duplex-Bench 指标核算与帕累托前沿审计

本题分两步演练全双工评测：① 对 10 轮玩具记录运行 `compute_fdb_metrics`，条件为停顿抢话 `2/10`、回馈抢话 `1/10`、模型与真人回馈直方图 $P=(0.10,0.35,0.35,0.15,0.05)$ 与 $Q=(0.12,0.38,0.30,0.14,0.06)$、平滑 `9/10 @ 0.2022 s`、打断 `10/10 @ 0.37 s`、v1.5 续说 `9/10`；② 按图 49 五组数据（PersonaPlex 取实验版 `0.584, 0.070 s`）提取 `(Pause TOR, 平滑延迟)` 帕累托前沿。

- **参考答案**：① `Pause TOR = 0.20`、`BC TOR = 0.10`、`BC JSD = 0.0029`（同分布精确 `0.0`）、`Smooth TOR = 0.90`（`0.2022 s`）、`Interrupt TOR = 1.00`（`0.3700 s`）、续说率 `90.0%`；② 非支配前沿为 **`PersonaPlex-7B`** 与 **`NemotronLabs-VoiceChat-11B`**（若换发布版 `0.358, 0.170 s` 仍构成前沿但延迟退至 `170 ms`）。

<a id="e09-17"></a>

#### E09-17：`[挑战 ★ · 纸笔+零 GPU]` 四态 CTMC 轮次风险率演化

按式 (9-22)～(9-24) 离开率 `4.5, 2.0, 2.2, 5.0 s^-1`（互静转系统 `3.0`、重叠转用户 `2.8`），从 $\mathbf{p}(0)=(1,0,0,0)$ 手算驻留与竞争风险，并运行 `ctmc_turn_hazard_evolution` 核验 $t\in\{0.10, 0.20, 0.50, 2.00\}\ \mathrm{s}$。

- **参考答案**：驻留 **`0.222222 / 0.500000 / 0.454545 / 0.200000 s`**；首跳竞争风险：系统接话 **`0.666667`**、打断获胜 **`0.560000`**（`100 ms` 内首跳系统 `0.241581` vs 时点占用 `0.218172`）。演化分布：`0.10 s` `[0.660697, 0.110862, 0.218172, 0.010270]`、`0.20 s` `[0.472378, 0.171111, 0.327806, 0.028706]`、`0.50 s` `[0.273903, 0.241990, 0.414568, 0.069540]`、`2.00 s` `[0.229548, 0.290836, 0.393325, 0.086290]`；守恒误差 `3.77e-15`、ODE 残差 `1.45e-9`。

<a id="e09-18"></a>

#### E09-18：`[挑战 ★ · 零 GPU+合规]` VAP 256 态投影守恒与全双工商用许可筛查

① 运行 `vap_projection_probabilities`（logits $1.1 S_{\mathrm{sys}} - 1.2 S_{\mathrm{usr}}$ 与镜像，按式 9-25 核算）；② 从 6 项组件（Silero-VAD、TEN-VAD、LiveKit-Turn-Detector、Smart-Turn-v3、PersonaPlex-7B、MiniCPM-o-4.5）筛出无竞业且无平台锁死的可商用组合。

- **参考答案**：① 总和严格 **`1.000000`**；TRP 场景 $P_{\mathrm{shift}}=\mathbf{0.907412}$、$P_{\mathrm{hold}}=0.057039$（平局 `0.035549`），句中保持镜像翻转；② 剔除带非 OSI 竞业条款的 `TEN-VAD` 与绑定平台的 `LiveKit-Turn-Detector`，合规 4 项为 **`Silero-VAD`**、**`Smart-Turn-v3`**、**`PersonaPlex-7B`** 与 **`MiniCPM-o-4.5`**（另见 §9.5.2 许可表中的 `FireRedVAD` 及需审慎核查的 `OpenMDW v1.1` / `FACL` 边界）。

</details>

> **本章如果只记住 3 件事 & 下一章阅读导航**
>
> 1. **200 ms 接话靠边听边预演**：大脑规划需 `600 ms`，须提前 `400～450 ms` 并发构思；纯声学静音会陷入 `250 ms` 空可行域裂谷，须引入语义/韵律 EOT。
> 2. **五态机 + 三计数器解两难**：`WAIT` 缓冲犹豫、`DUAL` 穿越附和，连续意图与重叠封顶双保险裁决强插。
> 3. **按场景选双工时钟并守住 AEC 与实播回滚**：亚 `200 ms` 电话级选 Moshi / PersonaPlex-7B，`<12 GiB` 端侧看听选 MiniCPM-o 4.5，外放必过 AEC、打断必做实播截断或自监听。
>
> **下一章阅读导航**：进入 **[第 10 章：端到端 Voice Agent 系统工程与成本经济学](10_voice-agent-engineering.md)**，落地 WebRTC/SIP 传输、AEC3、实播回滚与三轨账本（RL 打断校准见[第 13 章 §13.3.1](13_audio-reinforcement-learning.md#sec-13-3-1)）。

---

## 延伸阅读与核心文献

1. Sacks, H., Schegloff, E. A., & Jefferson, G. (1974). *A Simplest Systematics for the Organization of Turn-Taking for Conversation*. *Language*, 50(4), 696–735.
2. Stivers, T., Enfield, N. J., Brown, P., et al. (2009). *Universals and Cultural Variation in Turn-Taking in Conversation*. *PNAS*, 106(26), 10587–10592.
3. Levinson, S. C. (2016). *Turn-Taking in Human Communication — Origins and Implications for Language Processing*. *Trends in Cognitive Sciences*, 20(1), 6–14.
4. Westhausen, N. L., & Meyer, B. T. (2020). *DTLN* (`arXiv:2005.07551`); *DTLN-aec* (`arXiv:2010.14337`).
5. Ekstedt, E., & Skantze, G. (2020). *TurnGPT* (`arXiv:2010.10874`); (2022). *Voice Activity Projection* (VAP, Interspeech 2022, `arXiv:2205.09812`).
6. Schröter, H., et al. (2021–2023). *DeepFilterNet 1/2/3* (`arXiv:2110.05588`, `2205.05474`, `2305.08227`).
7. Nguyen, T. A., et al. (2023). *dGSLM* (*TACL*, `arXiv:2203.16502`); Ma, Z., et al. (2024). *LSLM* (`arXiv:2408.02622`).
8. Veluri, B., et al. (2024). *SyncLLM* (EMNLP 2024, `arXiv:2409.15594`).
9. Défossez, A., Mazaré, L., Orsini, M., et al. (Kyutai) (2024). *Moshi* (`arXiv:2410.00037`); Royer, A., et al. (2025). *MoshiVis* (`arXiv:2503.15633`); Labiausse, T., et al. (2025). *Hibiki* (`arXiv:2502.03382`).
10. Wang, X., et al. (2024). *Freeze-Omni* (`arXiv:2411.00774`); Liao, B., et al. (2025). *FlexDuo* (`arXiv:2502.13472`); Xie, Z., & Wu, C. (2024). *Mini-Omni2* (`arXiv:2410.11190`); Zhang, Q., et al. (2024). *OmniFlatten* (`arXiv:2410.17799`); Fu, C., et al. (2025). *VITA-1.5* (`arXiv:2501.01957`).
11. Li, M., et al. (2025). *Mind the Gap! Static and Interactive Evaluations of Large Audio Models* (ACL 2025, `arXiv:2502.15919`); Arora, S., et al. (2025). *Talking Turns* (`arXiv:2503.01174`).
12. Lin, G.-T., et al. (2025–2026). *Full-Duplex-Bench* (`arXiv:2503.04721`); *v1.5* (`arXiv:2507.23159`); *v2* (ACL 2026, `arXiv:2510.07838`); *v3* (`arXiv:2604.04847`).
13. Yu, W., et al. (2024–2025). *SALMONN-omni* (`arXiv:2411.18138`; NeurIPS 2025, `arXiv:2505.17060`); Zhang, S., et al. (2025). *Stream-Omni* (`arXiv:2506.13642`); Lu, X., et al. (2025). *DuplexMamba* (`arXiv:2502.11123`); Shi, Y., et al. (2025). *Voila* (`arXiv:2505.02707`).
14. Agrawal, V., et al. (Meta) (2025). *Seamless Interaction* (`arXiv:2506.22554`); Tongyi Fun Team (2025). *Fun-Audio-Chat* (`arXiv:2512.20156`).
15. Roy, R., Raiman, J., Lee, S.-g., et al. (NVIDIA) (2026). *PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models* (`arXiv:2602.06053`).
16. FireRedTeam (2026). *FireRedASR2S / FireRedVAD* (`arXiv:2603.10420`).
17. Cui, J., Xu, B., Wang, C., et al. (OpenBMB) (2026). *MiniCPM-o 4.5* (`arXiv:2604.27393`).
18. Wang, C., et al. (2026). *ICASSP 2026 HumDial Challenge* (`arXiv:2604.21406`); He, R. Y., et al. (2026). *ConversationalVoice* (`arXiv:2609.08147`); Pan, T., et al. (2026). *WildTurn* (`arXiv:2608.28630`).
19. Zhang, H., et al. (2026). *DuplexSLA* (`arXiv:2605.20755`); Lu, J., et al. (2026). *Speaking While Listening: A Survey of Full-Duplex Spoken Dialogue Systems* (EMNLP 2026, `arXiv:2606.19453`); Li, Y., et al. (2026). *DuplexPO* (`arXiv:2607.07148`).
20. Zhou, X., et al. (2026). *Self-Listening* (`arXiv:2609.05592`); Lin, B., et al. (StepFun) (2026). *StepAudio 3 Realtime* (`arXiv:2609.14005`); Balam, J., et al. (NVIDIA NemotronLabs) (2026). *NemotronLabs VoiceChat* (`arXiv:2609.21967`); Zhou, Z., et al. (2026). *AdaptDuplex* (`arXiv:2609.29217`).
21. Bian, Y., et al. (2026). *Speculative Listening* (`arXiv:2611.06982`).
22. X-Live Team (2026). *X-Live: Concurrent Speaking and Acting in Real-Time Voice Agents* (`arXiv:2612.14829`); Fish Audio (2026). *Fish Audio Automatic Turn Detection Technical Report* (`arXiv:2612.21921`, `fishaudio/realtime1-mini-atd`).
23. 2026-12 前沿预印本与商业官方口径（截至 `2026-12-25`）：*Duplex-Qwen3-4B* (`arXiv:2612.28729`); *Imagining* (`arXiv:2612.38500`); Google AI Developers (`gemini-live-1` & `gemini-live-duplex-1`, 2026-12-16).
