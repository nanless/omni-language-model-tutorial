# 第 9 章 · 全双工对话、轮次预测与自然打断

🌐 **简体中文** ｜ [English](../chapters_en/09_full-duplex-dialogue.md)

前两部分已经打通了声学表征（第 0～3 章）与单流听说及多流全模态主干（第 4～8 章）。本章正式开启第三部分实时对话与智能体系统篇——**在进入第四部分大规模预训练与强化学习之前、零强化学习公式负担**——先直面人机口语交互里最棘手的一道门槛：**如何让模型像真人通话一样一边听、一边说，在 200 毫秒级节拍内完成轮次交替、回馈附和与自然打断**。这些五态转移与对话动力学指标直接支撑[第 10 章](10_voice-agent-engineering.md)的语音智能体播报回滚，随后在第四部分成为[第 13 章 §13.3.1 DuplexPO 与 FCDR](13_audio-reinforcement-learning.md#sec-13-3-1)的具体物理奖励目标。（顺着自然章序 `09 → 10 → 11 → 12 → 13 → 14` 线性阅读即可，零前置 RL 公式负担。）

先从一个所有人都亲历过的日常反差切入：**对讲机（半双工）vs. 电话通话（全双工）**。

- **对讲机式半双工级联（典型端到端冷场 `1,150 ms`）**：你必须等对方松开按钮、再熬过固定静音超时，系统才开始转写、思考、合成再播放。只要你说到一半停顿半秒想词，系统就会抢话；系统正在播报时你轻声应一句“嗯”，它又以为你要打断而瞬间卡壳。
- **电话级原生全双工（实时双流延迟 `~200–320 ms`）**：双方共享同一条连续时间轴。你说话时对方已在心里边听边预演回答；你停顿思索时对方安静等候；你插话“等等，改成明天”时对方在 `200 ms` 内立刻收声并重接新意图。

把口语对话错当成“套上语音外壳的回合制文本聊天”，正是对讲机僵硬感的总根源。建议读本章前，先打开零安装交互沙盒 **[Lab 4 · 全双工打断与 V2V 延迟瀑布实验室](../assets/readme/lab/lab04_duplex_latency_bargein.html)**，亲自切换 `1,150 ms` 级联与 `320 ms` 双工预设，并点一次“播报期插话”按钮，用耳朵建立第一手体感。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 2b（Gate 2b）**，默认读者已完成第 3 章神经编解码器（如 Mimi `12.5 Hz` 码本）与第 6 章多流自回归主干；**零依赖第 11～13 章的大规模预训练与强化学习公式**。顺着自然因果章序 **`Ch09 → Ch10 → Ch11 → Ch12 → Ch13 → Ch14`** 阅读即可：先在本章与第 10 章掌握物理轮次、五态打断状态机与线上播放回滚，再进入第四部分学习数据预训练（第 11 章）、防遗忘 SFT（第 12 章）以及将本章五态与四项对话动力学指标转化为强化学习奖励的 DuplexPO（第 13 章 §13.3.1）。
>
> - **🌱 首遍主干必读**：`§9.1–§9.3.2`、`§9.3.4–§9.3.5`、`§9.5`（人类轮次动力学、L0～L3 分层、五态机、声学 VAD 与语义 EOT，以及 Moshi、PersonaPlex-7B、MiniCPM-o 4.5）
> - **🔬 二遍进阶选读**：`§9.3.3 [★★]`、`§9.4 [★★]`（KV 钉住与 `440 Hz` 定量剖析、CTMC 风险率与 256 态 VAP）
>
> 全章纯 NumPy 算法核见 [`duplex_state_machine.py`](../codes/chapters/ch11/core/duplex_state_machine.py) 与 [`vad_eot_hangover.py`](../codes/chapters/ch11/core/vad_eot_hangover.py)，18 题入口为 [`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py)，配套 10 段立体声合成试听 [`generate_ch11_audio.py`](../codes/chapters/ch11/examples/generate_ch11_audio.py) 与 2 段真实人声节拍基线（`LibriVox`, PDM 1.0），[Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html)、[`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)、[`HB-07`](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) 与离线立体声验证 [`replay-duplex.md`](../docs/replay-duplex.md)。

> **最小操作指标盒 #4（先懂四条真人礼仪，再对号入座评测缩写；完整协议见[第 15 章](15_evaluation-benchmarks-selection.md)）**
>
> 1. **“我停顿想词，你别抢话” $\to$ 停顿接管率 $\mathrm{Pause\ TOR}\ (\downarrow)$**：用户在句中犹豫停顿时，系统误以为说完并抢占话语权的比例（越低越克制，典型划分含合成停顿与 CANDOR 真人对话，`→ 第 15 章`）。
> 2. **“我轻声应‘嗯’，你别卡壳” $\to$ 回馈词指标组**：$\mathrm{BC\ TOR}\ (\downarrow)$ 测把用户“嗯/对”误作抢话的比例，$\mathrm{BC\ Freq}\ (\uparrow)$ 测系统主动附和频率，$\mathrm{BC\ JSD}\ (\downarrow)$ 测相对真人附和节律的 Jensen–Shannon 散度，FDB v1.5 的 $\mathrm{BC\ Resumption}\ (\uparrow)$ 测跨过回馈流畅续说的比例（`→ 第 15 章`）。
> 3. **“我刚说完，你利落接上” $\to$ 平滑轮次指标**：$\mathrm{Smooth\ Turn\ TOR}\ (\uparrow)$ 测用户真说完后成功接话的比例，**轮次切换延迟** $\Delta_{\mathrm{turn}}\ (\downarrow)$ 测用户末音素结束到系统首音素响起的等待时长（`→ 第 15 章`）。
> 4. **“我插话改口，你立刻让路” $\to$ 打断管理指标**：$\mathrm{Interruption\ TOR}\ (\uparrow)$ 测真插话时果断退让的比例，$\Delta_{\mathrm{int}}\ (\downarrow)$ 测退让后回应新意图的耗时，**语义连贯分**（$0$～$5$，$\uparrow$）测打断后回答是否切题（`→ 第 15 章`）。
> 5. **评测边界**。*Mind the Gap!*（`arXiv:2502.15919`）让用户用语音提问、比较文字回答。20 项静态基准对这类偏好的预测力有限。研究没有测量合成音质 MOS 与通话满意度的关系。评测全双工轮次交接时，需同步双声道时钟，记录打断与接话时刻（见第 15 章）。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 会话轮次动力学（TCU/TRP）、五态状态机与打断/回馈礼仪（[§9.1](#sec-9-1)） | 式 (9-1) ～ 式 (9-5) | 图 45、图 116、图 46、图 118 | [`E09-01`](#e09-01)、[`E09-05`](#e09-05)、[`E09-06`](#e09-06) |
| 声学 VAD 滞回滤波、语义韵律端点 EOT 与打断回滚预算（[§9.2](#sec-9-2)） | 式 (9-6) ～ 式 (9-10) | 图 159、图 47、图 150 | [`E09-02`](#e09-02) ～ [`E09-04`](#e09-04)、[`E09-07`](#e09-07)、[`E09-08`](#e09-08) |
| 双流并行（Moshi）与单流时分复用 TDM 全双工神经网络（[§9.3](#sec-9-3)） | 式 (9-11) ～ 式 (9-21) | 图 48、图 117 | [`E09-09`](#e09-09) ～ [`E09-16`](#e09-16) |
| 连续时间马尔可夫轮次风险率 CTMC、256 态 VAP 与商用合规（[§9.4–§9.5](#sec-9-4)） | 式 (9-22) ～ 式 (9-25) | 图 49 | [`E09-17`](#e09-17)、[`E09-18`](#e09-18) |

---

<a name="sec-9-1"></a>

## 9.1 人类对话轮次动力学与全双工架构分层

工程界在 2024～2026 年间反复发现：单纯压缩 ASR、LLM 与 TTS 的单点推理延迟，并不能自动换来自然的人机对话体验。要设计合格的全双工语音模型，必须先从会话分析学与心理语言学的定量规律出发，弄清楚真人如何在极短间隙内实现既少冷场、又少碰撞的精密配合。

<a name="sec-9-1-1"></a>

### 9.1.1 人类 TRP 轮次切换规律与 200 ms 认知悖论

Sacks、Schegloff 与 Jefferson（1974）奠定了**会话分析（Conversation Analysis, CA）**的理论基石。人类对话不是由中央调度器轮流发令牌，而是由双方实时协商维持的一串**轮次构造单元（Turn-Constructional Unit, TCU）**——每个 TCU 的潜在结尾就是一个**转换相关位置（Transition-Relevance Place, TRP）**，即合法交接话语权的窗口。

用一句真实订票通话来把这三个术语落到耳朵里：

> 用户：“我想把明天去上海的航班改到……【停顿 `450 ms`，语法未闭合 $\to$ **非 TRP**】嗯，上午十点。”【句法完整 + 尾音降调 $\to$ **`TCU` 结尾 = `TRP`**】

听话者并非只靠“静音变长”来判断 TRP，而是同步融合三条并行线索流：

1. **句法完整度（Syntactic completeness）**：当前句子是否走到语法闭合点。上例说到“改到……”时，宾语悬而未决，即使停顿 $500\ \mathrm{ms}$ 也不构成 TRP。
2. **韵律线索（Prosodic cues）**：句尾常见基频自然落调或疑问升调、**末音节拉长**（最后一个字拖慢减速）以及声带放松变慢产生的轻微**嘎裂声（creaky voice）**——在波形上表现为基频脉冲变稀疏、听感略带低沉颗粒感；反之，句中思考停顿往往伴随平直拖长的音高。
3. **语用与行为完整度（Pragmatic completeness）**：当前社交意图（提问、改签请求或确认指令）在上下文中是否已经交代清楚。

Stivers 等人（2009，*PNAS*）对全球 10 种类型迥异的自然语言做大规模跨语言实测，发现虽然不同语种的平均间隔略有文化差异，但所有语言的**众数间隔（modal inter-turn offset）都高度集中在约 $200\ \mathrm{ms}$ 附近**，同时在 $0\ \mathrm{ms}$ 左侧伴随约 $10\%$～$15\%$ 的无间隙衔接与轻微重叠。

这一数字直接引出了心理语言学家 Levinson（2016）著名的 **200 ms 认知悖论**。脑电与行为实验表明，人类大脑从理解意图、选词、编排音系到驱动声带发出第一个音，仅内部规划耗时 $T_{\mathrm{plan}}$ 就约 $600\ \mathrm{ms}$，再加上发声起动余量 $T_{\mathrm{init}} \ge 0$。若听话者老实等到对方完全闭嘴后再启动思考，轮次间隔下限将满足：

$$\Delta_{\mathrm{reactive}} \ge T_{\mathrm{plan}} + T_{\mathrm{init}} \approx 600\ \mathrm{ms} \gg \Delta_{\mathrm{TRP}} \approx 200\ \mathrm{ms} \tag{9-1}$$

因此，人类实现 $200\ \mathrm{ms}$ 极速接话的唯一物理解释是**前瞻式预测规划（Anticipatory Processing）**：听话者在对方尚未讲完时，一边听尾音、一边提前预判 TRP，并至少提前 $T_{\mathrm{lead}}$ 毫秒在后台并行构思回复：

$$T_{\mathrm{lead}} = T_{\mathrm{plan}} + T_{\mathrm{init}} - \Delta_{\mathrm{TRP}} \tag{9-2}$$

代入典型值 $T_{\mathrm{plan}} = 600\ \mathrm{ms}$、简化取起动余量 $T_{\mathrm{init}} = 0\ \mathrm{ms}$ 与 $\Delta_{\mathrm{TRP}} = 200\ \mathrm{ms}$，立即算出人类至少提前 $T_{\mathrm{lead}} = 400\ \mathrm{ms}$（占规划总耗时的 $66.67\%$）启动并发准备。若计入更贴近生理实测的起动余量 $T_{\mathrm{init}} = 50\ \mathrm{ms}$，则需提前 $T_{\mathrm{lead}} = 450\ \mathrm{ms}$，占比升至 $75\%$。

在零 GPU 实验 `E09-01` 中，我们以 $N = 2{,}000$ 轮跨语言混合分布复现了 Stivers 型间隔直方图：众数位于 `212.5 ms`、中位数为 `190.5 ms`、`0～400 ms` 区间占比达 `77.0%`，而负值重叠（`< 0 ms`）占 `12.95%`。若系统改用被动固定尾挂计时，整条由快衔接、主峰与慢尾构成的三分量分布会被强制右移 $+\Delta_{\mathrm{hang}} + T_{\mathrm{pipe}}$，直接截断左端 `12.95%` 的负偏移无缝衔接尾。

![图45 人类跨语言轮次转换间隔（TRP）分布与 600 ms 预规划认知悖论](../figures/fig45_ch09_trp_human_gap_hist.png)

**三步读懂图 45**：

1. **先看左栏 `(a)` 的直方图与四条竖线**：人类真实接话间隔的主峰紧贴 `190 ms`（蓝实线），`0–400 ms` 囊括 `77.0%` 轮次，还有 `13.0%` 落在左侧绿区提前重叠；向右对比三代架构——`L2 原生双流 (265 ms)` 紧贴人类主峰，`L1 边车 (520 ms)` 已滑出主峰，而 `L0 级联 (1050 ms)` 彻底落到分布尾巴之外。
2. **再看右栏 `(b)` 以 $t = 0$（用户停口）为界的水平时间条**：人类与 `L3 / L2 PersonaPlex 实验版` 把绿色预规划或双流同步藏在用户仍在说话的 $t < 0$ 区间，因此停口后只暴露 `+200 ms`、`+150 ms` 或 `+70 ms` 的蓝色发声段；反观 `L1 Freeze-Omni`（`520 ms` 边车响应 + 右侧蓝色 `发声/TTS` 段）与 `L0 传统级联`（`VAD` + `1080 ms` 串行管线）全程拖到 $t > 0$ 才起跑。
3. **最关键的体验红线在右端 `1000 ms 掉线疑虑线`**：一旦空气静默跨过 `1 秒`，人类会本能怀疑断线并追问“喂？在听吗？”，随即与姗姗来迟的模型语音迎头相撞，引发双讲混乱。

在面对面交谈中，人类还会将声音 TRP 与视线交汇、点头附和及面部表情同步耦合。Meta 发布的 **Seamless Interaction**（`arXiv:2506.22554`，超 `4,000` 小时面对面双人音视频交互语料与建模）定量刻画了这类跨模态轮次线索与头姿/手势协同，其视觉驱动与数字人交互延伸详见[第 19 章](19_embodied-av-avatars-gui-agents.md)。

<a name="sec-9-1-2"></a>

### 9.1.2 交互演进四阶段与 Lu 等人 L0～L3 全双工架构分层

纵观 2020～2026 年的语音交互系统，行业先后跨越了四种逐步逼近人类对话机制的交互形态：

| 交互形态 | 听说并发机制 | 轮次边界判定 | 核心能力与典型失效模式 |
|---|---|---|---|
| **1. 半双工按住说话（PTT）** | 严格互斥（对讲机模式） | 显式按钮按下/松开 | 零误打断、无回声环路，但操作摩擦大，无法解放双手 |
| **2. 静音端点回合制（Half-Duplex VAD）** | 严格半双工（播报期屏蔽麦克风） | 固定声学静音计时（$500$～$1{,}000\ \mathrm{ms}$） | 无法中途打断冗长播报；短阈值必剪碎思考停顿，长阈值必留尴尬冷场 |
| **3. 可打断流式交互（Barge-In Streaming）** | 非对称双工（播报期监听打断，触发后中止） | 流式 VAD + 语义/韵律 EOT + 播报清队列 | 支持用户插话，V2V 压至 $350$～$800\ \mathrm{ms}$；仍难自然处理持续重叠、附和回馈词与强回声 |
| **4. 原生全双工（Native Full-Duplex）** | 对称双向并发流（边听边说共享时钟） | 神经双流时间对齐 / 五态机 / 主动 TDM 门控 | 原生支持重叠发言、双向回馈词、犹豫保持与 $<300\ \mathrm{ms}$ 丝滑接话，但训练数据稀缺且工具调用难度高 |

由于工业界常把“支持 VAD 打断的级联系统”与“原生双流神经网络”一并笼统称为“全双工”，Lu 等人（2026，`arXiv:2606.19453`）在其综述 *A Survey of Full-Duplex Spoken Dialogue Systems: Architectural Hierarchy, Interaction Ontology, and Decision State Machine*（EMNLP 2026 主会版题为 *Speaking While Listening*）中提出了业内首个形式化三维分类框架，将全双工对话系统清晰拆解为三个正交维度：

1. **L0～L3 架构层级（Architectural Hierarchy）**：定位“何时说、何时停”的双工决策到底落在软件栈的哪一层。
   - **L0（外置工程控制层）**：语言模型本身保持纯半双工，全双工体验完全由外挂 VAD、EOT 分类器、回声消除与流式管道清队列拼接而成（如经典 LiveKit / Pipecat 级联智能体）。优点是可观测性强、合规护栏确定，缺点是声学副语言丢失且跨模块跳数多。
   - **L1（专用状态预测层）**：**Freeze-Omni**（`2411.00774`）在模型隐状态上接入分类头。可插拔模块 **FlexDuo**（`2502.13472`）则在外部根据历史上下文、当前状态和音频滑窗预测动作，再把控制信号和过滤后的音频交给半双工系统。
   - **L2（token/块级同步双流层）**：系统在同一时钟步 $t$ 上把用户音频流 $\mathbf{c}^{(\mathrm{usr})}_t$ 与系统输出流 $(\mathbf{c}^{(\mathrm{sys})}_t, W_t)$ 同步并排建模，无需外置 VAD。代表架构有 `12.5 Hz` 高频锁步的 **Moshi**、**PersonaPlex-7B**、`1 Hz` 时分复用的 **MiniCPM-o 4.5**，以及免码本连续块流 **SALMONN-omni**（`2505.17060`，按 Lu et al. `2606.19453` 归属 `L2`）。
   - **L3（连续共享对话潜状态层）**：绕开显式状态标签与分流切块，在单一共享双人连续潜空间中以耦合动力学同步演化双方声学与意图轨迹；据 Lu et al. 综述（`2606.19453`），截至 2026 年底尚无已发表系统落入 `L3`。
2. **$T \times I \times R$ 交互本体论（Interaction Ontology）**：把每次人机互动编码为“时序 $T \times$ 意图 $I \times$ 响应 $R$”三元组。例如：系统播报时用户轻声应“嗯”，对应 `(overlap, backchannel, keep_speaking)`；用户急促插话“等等，改成周三”，对应 `(overlap, barge_in, yield_and_rollback)`；用户句中犹豫停顿，对应 `(gap, hesitation, hold_wait)`。
3. **五态决策状态机（5-State Decision FSM）**：取代粗糙的 `LISTEN / SPEAK` 二态切换，显式引入 **`IDLE`（静默待机）**、**`LISTEN`（专注倾听）**、**`WAIT`（犹豫缓冲）**、**`SPEAK`（系统发声）** 与 **`DUAL`（双讲仲裁）** 五个状态。

![图116 全双工 L0～L3 控制面下沉光谱与五态交互状态机（含 WAIT 到 LISTEN 回切）](../figures/fig116_concept_l0_l3_duplex_levels.png)

**三步读懂图 116**：

1. **先看上栏 `(a)` 的控制面下沉方向**：从左到右依次为 `L0 外置级联`（`550–1200 ms`）、`L1 隐态边车`（`300–500 ms`，读冻结 LLM 隐态 $\mathbf{h}_t$）、`L2 双流同步`（`80 ms` 锁步或 `1 Hz` TDM）到 `L3 连续潜态`；底部红色双向箭头提示核心工程权衡——越往左工程透明、护栏易接，越往右延迟越低、原声韵律保留越完整。
2. **再看下栏 `(b)` 的五态流转主线**：沿编号 **`①→②→③→④`** 追踪一次真实对话——`① VAD 起音` 从 `IDLE` 进入 `LISTEN`；`② 短停顿` 进入 `WAIT` 犹豫缓冲，若用户接着说完，立刻走蓝色虚线 **`WAIT → LISTEN（用户续说）`** 零抢话返回；若确认 `③ EOT 闭合`，进入 `SPEAK` 发声（播完经顶部灰虚线自然回到 `IDLE`）。
3. **最关键的仲裁分岔在底部 `④ 用户插话` 后的 `DUAL` 态**：结合右侧“关键门控”卡片，若只是短促回馈“嗯”，走绿色回弧返回 `SPEAK` 不断流；若是持续 $\ge 2$ 帧的强插话，走红色箭头直切 `LISTEN` 并清缓冲回滚。

<a name="sec-9-1-3"></a>

### 9.1.3 五态状态机转移与四类重叠事件判别

为什么必须把二态机扩展为五态机？下面剖析其状态转移动力学，并直面“回馈词 vs. 真打断”这一全双工最核心的判别难题。

二态机只有 `LISTEN` 和 `SPEAK` 两把椅子，导致两个无解的逻辑冲突：第一，当用户说到一半停顿思考时，只要一闭嘴就面临“立刻抢话”还是“僵死等待”的两难；第二，当系统正在解释方案而用户顺口应一声“嗯、对”表示听懂了，二态机一旦在麦克风里听见人声就立刻把系统切回 `LISTEN`，让好端端的回答突然卡壳。新增 **`WAIT`** 态相当于给句中犹豫专门留出一间“静默缓冲室”，新增 **`DUAL`** 态则给短暂的双向重叠留出一间“并行观察室”——确认是附和回馈就回到 `SPEAK` 流畅续讲，确认是抢话打断才清空播报并退回 `LISTEN`。


设系统时钟与 Mimi 对齐为 $f_r = 12.5\ \mathrm{Hz}$（每帧 $80\ \mathrm{ms}$），并给定门控阈值：VAD 激活阈值 $\theta_{\mathrm{vad}} = 0.50$、语义端点提交阈值 $\theta_{\mathrm{eot}} = 0.65$、打断意图阈值 $\theta_{\mathrm{int}} = 0.60$。

为兼顾敏捷性与防误伤，要求连续 $K_{\mathrm{int}} = 2$ 帧（$160\ \mathrm{ms}$）高意图重叠才确认打断，最长允许回馈重叠为 $K_{\mathrm{bc}} = 6$ 帧（$480\ \mathrm{ms}$），等待兜限 $K_{\mathrm{wait}} = 8$ 帧（$640\ \mathrm{ms}$）。下面完整追踪 `t = 0..21` 共 22 帧（`1.76 s`，对应 `E09-05`），直接观察四个内部计数器 $(c^{\mathrm{wait}}_t, c^{\mathrm{ov}}_t, c^{\mathrm{int}}_t, r^{(\mathrm{sys})}_t)$ 如何逐拍跳变：

| 帧段（$80\ \mathrm{ms}$/帧） | 对话事件与观测 $(p^{(\mathrm{usr})}_t, p_{\mathrm{eot},t}, p^{\mathrm{int}}_t)$ | 计数器 $(c^{\mathrm{wait}}, c^{\mathrm{ov}}, c^{\mathrm{int}}, r^{(\mathrm{sys})})$ | 朴素二态 VAD 反应 | 五态全双工 FSM 轨迹 |
|---|---|---|---|---|
| $t \in [0, 1]$ | 双方静默 $(0.05, 0.00, 0.00)$ | $(0, 0, 0, 0)$ | `IDLE` | `IDLE` |
| $t \in [2, 4]$ | 用户开口 $(0.90, 0.10, 0.00)$ | $(0, 0, 0, 0)$ | `LISTEN` | `LISTEN` |
| $t \in [5, 8]$ | $320\ \mathrm{ms}$ 犹豫停顿 $(0.10, 0.20, 0.00)$ | $c^{\mathrm{wait}}: 1\to 2\to 3\to 4$ | $t=7$ **误抢话 `SPEAK`**（2 帧碰撞） | 守在 **`WAIT`**（$4 < 8$），**0 误抢** |
| $t \in [9, 10]$ | 用户续说完句尾 $(0.88, 0.25, 0.00)$ | $c^{\mathrm{wait}}\to 0$ | 碰撞后被动中止 | **`WAIT→LISTEN`** 丝滑回切 |
| $t = 11$ | 句末 TRP 闭合 $(0.08, 0.88, 0.00)$ | 装填 $r^{(\mathrm{sys})}=14$ | 仍在 `LISTEN`（$c^{\mathrm{wait}}=1$） | $p_{\mathrm{eot}}=0.88\ge 0.65$，立刻 **`SPEAK`** |
| $t \in [12, 13]$ | 系统独白播报 $(0.05, 0.00, 0.00)$ | $r^{(\mathrm{sys})}: 13\to 12$ | $t=12$ 仍等，$t=13$ 才入 `SPEAK` | **`SPEAK`** 流畅播报 |
| $t \in [14, 16]$ | 用户轻声“嗯” $240\ \mathrm{ms}$ $(0.82, 0.00, 0.18)$ | $c^{\mathrm{ov}}: 1\to 2\to 3$，$c^{\mathrm{int}}=0$，$r^{(\mathrm{sys})}: 11\to 9$ | $t=14$ **立刻误中止** | 进 **`DUAL`** 边听边说，**零中断** |
| $t \in [17, 18]$ | 回馈结束 $(0.06, 0.00, 0.00)$ | $c^{\mathrm{ov}}\to 0$，$r^{(\mathrm{sys})}: 8\to 7$ | 陷入冷场死寂 | **`DUAL→SPEAK`** 回馈穿越成功 |
| $t = 19$ | 用户强插“等等！”第 1 帧 $(0.92, 0.00, 0.85)$ | $c^{\mathrm{ov}}=1, c^{\mathrm{int}}=1, r^{(\mathrm{sys})}=6$ | 仍滞留 `LISTEN`（$t=14$ 误停后未重启） | 进 **`DUAL`** 观察第 1 帧 |
| $t \in [20, 21]$ | 强插第 2 帧确认 $(0.92, 0.00, 0.85)$ | $c^{\mathrm{int}}=2 \ge K_{\mathrm{int}}$，$r^{(\mathrm{sys})}\to 0$ | 维持 `LISTEN` | 确认真打断，**退回 `LISTEN` + 回滚** |


令离散时间步 $t$ 的状态为 $s_t \in \{\mathrm{IDLE}, \mathrm{LISTEN}, \mathrm{WAIT}, \mathrm{SPEAK}, \mathrm{DUAL}\}$，用户声学活跃二值指示为 $v^{(\mathrm{usr})}_t = \mathbb{I}[p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{vad}}]$，系统待播余量为 $r^{(\mathrm{sys})}_t \in \mathbb{N}$。维护三个整数计数器：犹豫等待步数 $c^{\mathrm{wait}}_t$、当前重叠持续步数 $c^{\mathrm{ov}}_t$ 与连续高打断意图步数 $c^{\mathrm{int}}_t$。

从空闲态出发时，若 $s_{t-1} = \mathrm{IDLE}$，检测到 $v^{(\mathrm{usr})}_t = 1$ 即迁入 $\mathrm{LISTEN}$，否则保持 $\mathrm{IDLE}$。处于 `LISTEN` 或 `WAIT` 时，等待计数器按 $c^{\mathrm{wait}}_t = c^{\mathrm{wait}}_{t-1} + 1$（当 $v^{(\mathrm{usr})}_t = 0$）递增，若 $v^{(\mathrm{usr})}_t = 1$ 或迁入 `SPEAK` 则立刻清零；状态转移遵循语义门控与超时兜限规则：

$$s_{t} = \begin{cases}
\mathrm{LISTEN}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 1, \\
\mathrm{SPEAK}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ \big(p_{\mathrm{eot},t} \ge \theta_{\mathrm{eot}} \lor c^{\mathrm{wait}}_t \ge K_{\mathrm{wait}}\big), \\
\mathrm{WAIT}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ p_{\mathrm{eot},t} < \theta_{\mathrm{eot}},\ c^{\mathrm{wait}}_t < K_{\mathrm{wait}}.
\end{cases} \tag{9-3}$$

从系统发言态与双讲态出发的转移需在不误伤回馈词的前提下快速交权。当 $s_{t-1}\in\{\mathrm{SPEAK}, \mathrm{DUAL}\}$ 且 $v^{(\mathrm{usr})}_t = 1$ 时，更新 $c^{\mathrm{ov}}_t = c^{\mathrm{ov}}_{t-1} + 1$；若 $p^{\mathrm{int}}_t \ge \theta_{\mathrm{int}}$ 则 $c^{\mathrm{int}}_t = c^{\mathrm{int}}_{t-1} + 1$，否则清零。若 $v^{(\mathrm{usr})}_t = 0$，则重置 $c^{\mathrm{ov}}_t = c^{\mathrm{int}}_t = 0$。

若未触发打断中止，系统输出本帧后待播余量递减为 $r^{(\mathrm{sys})}_t = \max(0, r^{(\mathrm{sys})}_{t-1} - 1)$，随后按完整穷尽分支判定转移：

$$s_{t} = \begin{cases}
\mathrm{LISTEN}\ (\text{flush + rollback}), & v^{(\mathrm{usr})}_t = 1,\ \big(c^{\mathrm{int}}_t \ge K_{\mathrm{int}} \lor c^{\mathrm{ov}}_t > K_{\mathrm{bc}}\big), \\
\mathrm{DUAL}\ (\text{keep speaking}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{LISTEN}\ (\text{speak ended}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t = 0, \\
\mathrm{SPEAK}\ (\text{BC-through}), & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{IDLE}, & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t = 0.
\end{cases} \tag{9-4}$$

要准确输出式 (9-4) 中的打断意图得分 $p^{\mathrm{int}}_t$，生产系统必须把原始能量 VAD 眼中几乎一模一样的**四类声学重叠事件**彻底分开：

1. **非打断性用户回馈词（Backchannel）**：如“嗯”“对”“uh-huh”“yeah”，典型持续 $150$～$450\ \mathrm{ms}$、起音能量斜率平缓、词表回馈先验高，系统应停留在 `DUAL` 并流畅穿越（`CONTINUE_DUAL`）。
2. **真实抢话打断（Floor-Seizing Barge-In）**：如“等一下”“不对，改成周二”，通常起音陡峭、携带新语义实体或持续超过 $450\ \mathrm{ms}$，系统必须在 $100$～$160\ \mathrm{ms}$ 内清空音频队列、取消在途生成并回滚未播历史（`YIELD_AND_ROLLBACK`）。
3. **环境非语音瞬态干扰（Ambient Noise）**：咳嗽、拍桌、翻纸、门响，谐波度（harmonicity）极低（$<0.35$），应直接忽略（`IGNORE`）。
4. **旁白侧谈与远场人声（Side-Talk / Talking-to-Others）**：用户转头与旁人交谈或背景电视人声，在近场主麦上信噪比偏低（例如 $<3\ \mathrm{dB}$）或声纹偏离主说话人，应由背景人声消除（BVC）或门控忽略（`IGNORE`）。

在 [`vad_eot_hangover.py`](../codes/chapters/ch11/core/vad_eot_hangover.py) 的 `classify_overlap_event` 中，系统先过两道廉价物理门控：谐波度 $\eta_{\mathrm{harm}} < 0.35$ 直接判环境瞬态，近场 $\mathrm{SNR} < 3.0\ \mathrm{dB}$ 直接判远场旁白。通过后再对时长、起音能量斜率与非回馈词先验做线性加权打分（阈值 `0.55`）：

$$S_{\mathrm{barge}} = 0.40\,f_{\mathrm{dur}}(D_{\mathrm{ov}}) + 0.25\,f_{\mathrm{slope}}(g_{\mathrm{onset}}) + 0.35\,\big(1 - p_{\mathrm{lex\text{-}bc}}\big) \tag{9-5}$$

两个分段线性归一化映射分别为 $f_{\mathrm{dur}}(D_{\mathrm{ov}}) = \mathrm{clip}\!\big((D_{\mathrm{ov}} - 250)/350,\ 0,\ 1\big)$ 与 $f_{\mathrm{slope}}(g_{\mathrm{onset}}) = \mathrm{clip}\!\big((g_{\mathrm{onset}} - 6)/14,\ 0,\ 1\big)$。也就是说，持续时长在 `250–600 ms`、起音斜率在 `6–20 dB/100 ms` 之间线性映射到 $[0,1]$。

下面拿纸笔直接代入 `E09-06` 的两组典型事件：

- **轻声短回馈“嗯”**：取 $D_{\mathrm{ov}} = 280\ \mathrm{ms}$、$g_{\mathrm{onset}} = 7.0$、$p_{\mathrm{lex\text{-}bc}} = 0.92$，算出 $f_{\mathrm{dur}} = 30/350 = 0.0857$、$f_{\mathrm{slope}} = 1/14 = 0.0714$，代入得 $S_{\mathrm{barge}} = 0.40(0.0857) + 0.25(0.0714) + 0.35(0.08) = \mathbf{0.0801} < 0.55$，稳判 `CONTINUE_DUAL`；
- **强力真打断“等等”**：取 $D_{\mathrm{ov}} = 520\ \mathrm{ms}$、$g_{\mathrm{onset}} = 18.0$、$p_{\mathrm{lex\text{-}bc}} = 0.05$，算出 $f_{\mathrm{dur}} = 270/350 = 0.7714$、$f_{\mathrm{slope}} = 12/14 = 0.8571$，代入得 $S_{\mathrm{barge}} = 0.40(0.7714) + 0.25(0.8571) + 0.35(0.95) = \mathbf{0.8554} \ge 0.55$，果断触发 `YIELD_AND_ROLLBACK`；
- 至于远场旁白（`1.2 dB` SNR）与咳嗽瞬态（谐波度 `0.18`），在前置门控已被拦截，分别直接返回保守分 `0.15` 与 `0.05` 并忽略。

注意未消除的扬声器回声**无法**被式 (9-5) 的两道廉价前置门控拦截：回声本身就是高质量人声，谐波度常超 `0.7` 且在近场麦克风上信噪比很高，会毫无阻碍地穿门而过并被误判为持续真打断。这正是 `§9.2.3` 必须前置声学回声消除（AEC）的根本物理动因。

**退化极限自检**：在式 (9-3) 与式 (9-4) 中，若令 $K_{\mathrm{wait}} = 0$ 并设 $K_{\mathrm{int}} = 1,\ \theta_{\mathrm{int}} = 0$，则 `WAIT` 与 `DUAL` 彻底消失，单帧静默即切入发声，在 `E09-05` 的 4 帧犹豫期（`t=5..8`）触发全部 `4` 帧误抢话。若改为固定 3 帧静音定时器（等价于 $K_{\mathrm{wait}} = 3,\ \theta_{\mathrm{eot}} > 1$），则精确复现 `E09-05` 朴素基线的 `2` 帧犹豫误抢与 `1` 次回馈误中止。


![图46 全双工五态机（IDLE/LISTEN/WAIT/SPEAK/DUAL）时间轴与状态转移轨迹](../figures/fig46_ch09_duplex_fsm_timeline.png)

**三步读懂图 46**（将上表 `1.76 s` 离散手算轨迹拉伸到 `8 s` 连续实时对话波形）：

1. **先看上栏 `(a)` 的上下镜像波形包络**：蓝波在上代表用户通道 `Ch0`，红波在下代表系统通道 `Ch1`，顶部三块彩色横标正好圈出三大关键事件——`① 犹豫 (WAIT, 250 ms)`、`② 回馈词 (DUAL→SPEAK, 300 ms)` 与 `③ 真打断 (DUAL→LISTEN, 220 ms)`。
2. **再垂直对齐到下栏 `(b)` 的黑色阶梯轨迹**：在 `t ≈ 1.4–1.65 s` 句中犹豫处，轨迹抬升到 `WAIT` 缓冲后乖乖回落 `LISTEN`；在 `t ≈ 2.4–2.6 s` 句尾落定后经短 `WAIT` 跃入 `SPEAK`；在 `t ≈ 3.65–3.95 s` 轻声“嗯哼”处跳上 `DUAL` 且下方红波连续不断流，随后平稳回落 `SPEAK`。
3. **最关键的瞬间锁定在 `t ≈ 5.4 s` 红色竖虚线**：用户强插持续跨过确认门限，状态从 `DUAL` 垂直跌回 `LISTEN`，同时上栏系统红波当场归零并触发上下文回滚。

![图118 非打断性回馈词（Backchannel）与抢话打断（Barge-In）的声学语义判别机制](../figures/fig118_concept_backchannel_vs_bargein.png)

**三步读懂图 118**：

1. **先看左栏 `SPEAK` 状态上行麦的两条对比波形**：上方绿波“嗯/对”短促平缓（`<350 ms`），下方红波“等等换一班…”高能持续；纯能量 VAD（中上红框）仅靠响度失明，常把礼貌附和误判成抢话。
2. **再看中下栏现代联合判别器**：并行融合“声学韵律线索（时长、$f_0$ 与能量）”与“语义语用线索（附和 vs. 新意图）”，实时输出打断置信度 $P_{\mathrm{barge}}$ 并送入 `DUAL` 窗口仲裁。
3. **最关键的后果看右侧两条平行时间轴**：**分支 A（回馈词保流）**在用户“嗯”的虚线框内保持系统绿波连续不中断（恢复率可达 `93%`）；**分支 B（真实抢话退让）**则在 `<100 ms` 内立断播音队列并转入 `LISTEN`，顺接第 10 章的已播毫秒回滚（图 120）与任务升代（图 119）。

**🎧 `[合成机理听觉示意]` 耳机试听提示（必戴立体声耳机！）**：下表 `4` 段为使用确定性合成共振峰/纯音构造的 `Group A` 轮次与 EOT 对比试听（用于隔离状态机时序与双声道分离，不代表自然人声对话）（`3.20 s`、`16 kHz`，共享导出增益 `1.0667`，未做逐文件峰值归一，请先调低音量），校验和见 [`MANIFEST.json`](../codes/chapters/ch11/audio/MANIFEST.json)。**左耳 `Ch0` 为低音男声用户（$f_0 \approx 125\ \mathrm{Hz}$），右耳 `Ch1` 为明亮女声系统（$f_0 \approx 225\ \mathrm{Hz}$）**；PersonaPlex `440 Hz` 哨兵试听 `ch11_10` 安排在 `§9.3.2` 随原理解剖一并试听：

| 立体声试听链接（`Ch0` 左耳用户 / `Ch1` 右耳系统） | 关键秒级听点（盯住时间戳！） | `Ch0` / `Ch1` 电平（dBFS） | 一句话听觉结论 |
|---|---|---|---|
| [ch11_01_smooth_trp_200ms.wav](../codes/chapters/ch11/audio/ch11_01_smooth_trp_200ms.wav) | 左 `[0.10–1.35 s]` 落调 $\to$ 右 **`1.55 s`** 接话 | `-18.64` / `-16.60` | 仅隔 `200 ms` 黄金间隙，如真人面对面般干脆 |
| [ch11_02_sluggish_vad_1200ms.wav](../codes/chapters/ch11/audio/ch11_02_sluggish_vad_1200ms.wav) | 左 `[0.10–1.35 s]` 结束 $\to$ 右拖至 **`2.55 s`** 才响 | `-18.64` / `-20.46` | `1,200 ms` 固定静音冷场，对讲机僵硬感立现 |
| [ch11_03_hesitation_premature_cutoff.wav](../codes/chapters/ch11/audio/ch11_03_hesitation_premature_cutoff.wav) | 左 `[0.90–1.35 s]` 犹豫停顿 $\to$ 右 **`1.20 s`** 抢话撞车 | `-16.38` / `-17.65` | 短阈值 VAD 误切思考停顿，双耳在 `[1.35–2.08 s]` 严重重叠碰撞 |
| [ch11_04_hesitation_eot_hold.wav](../codes/chapters/ch11/audio/ch11_04_hesitation_eot_hold.wav) | 左 `[0.90–1.35 s]` 犹豫、`2.30 s` 说完 $\to$ 右 **`2.50 s`** 应答 | `-16.38` / `-20.38` | 语义 EOT 稳住 `WAIT` 态零抢话，待说完隔 `200 ms` 丝滑接上 |

**真实人声自然语流与停顿节拍基线（LibriVox Public Domain Mark 1.0）**（🎧 试听前请先调低耳机音量）：与上方合成机理探针不同，下表 `2` 段为真实自然人声单声道切片（`16 kHz`、无合成音色），用于感受自然句内微停顿、换气与音高延续 vs. 句末 TRP 降调，理解为何朴素固定 `200–300 ms` 静音阈值容易在自然换气停顿上误触发抢话。

| 真实人声试听链接 | 时长 / 采样格式 | 来源与起始偏移 | 许可 | 声学观察重点（非转写/非 MOS） |
|---|---|---|---|---|
| [rv_003_20.wav](../assets/audio/real_voice/rv_003_20.wav) | `2.40 s` / `16 kHz` mono | LibriVox *Sestinas* `003`（`20 s` 起） | Public Domain Mark 1.0 | 关注自然语流内的短促微停顿与基频延续，对照固定 `200–300 ms` 静音门控的误切风险 |
| [rv_003_50.wav](../assets/audio/real_voice/rv_003_50.wav) | `2.40 s` / `16 kHz` mono | LibriVox *Sestinas* `003`（`50 s` 起） | Public Domain Mark 1.0 | 对比同一朗读者在不同句段处的换气间隙与语尾音高走向，体会韵律 TRP 线索与纯能量静音的区别 |

> **本节失效边界**：当用户带有重度口吃、超长语中吸气停顿（$>1.5\ \mathrm{s}$）或极短单字急迫打断（如仅喊一声“停”，持续约 $180\ \mathrm{ms}$）时，固定帧数的 $K_{\mathrm{wait}}$ 与 $K_{\mathrm{int}}$ 门控仍会在“过早抢话”或“打断漏检”上失效，必须结合语义紧急关键词快路径与自适应说话人语速标定（口吃无障碍专项详见第 20 章）。

---

<a name="sec-9-2"></a>

## 9.2 声学 VAD、语义/韵律端点检测（EOT）与打断回滚机制

无论是 L0 级联语音智能体，还是需要外置安全护栏的混合双脑系统，都绕不开三条底层防线：**声学语音活动检测（VAD）**负责毫秒级捕捉声音起落，**语义与韵律端点检测（EOT）**负责区分“讲完了”与“还在想”，**声学回声消除（AEC）与播报截断回滚**则防止系统在打断瞬间自我死锁或污染上下文。

<a name="sec-9-2-1"></a>

### 9.2.1 声学 VAD 谱系、施密特迟滞与尾挂延迟税

声学 VAD 只回答一个纯粹的物理问题：**“当前这 $10$～$30\ \mathrm{ms}$ 短帧里是否包含人声？”** 传统 DSP 方案依靠能量、**过零率（ZCR，信号每帧穿越零电平的次数——清擦音高而静音低）**与**高斯混合模型（GMM，用多个钟形能量分布区分人声与稳态底噪）**；现代生产栈则普遍改用轻量神经网络。下表精炼对比四类主流 VAD（≤ 5 列速查）：

| VAD 引擎 | 架构与体量 | 帧移与算力（采样率） | 抗噪特性 | 开源许可与合规注意 |
|---|---|---|---|---|
| **WebRTC VAD** | 分频带 GMM + 能量/ZCR（纯 C） | `10/20/30 ms`，近零 CPU（`8–48 kHz`） | 偏弱（易误判键盘与音乐） | `BSD-3-Clause`（仅适合极窄遗留端） |
| **Silero VAD**（v4～v6） | 紧凑 DNN（ONNX / Wasm，`~1.9 MiB`） | `30 ms` 分块，单核 `< 1 ms`（`8/16 kHz`） | 高（覆盖数千语种与复杂噪声） | **`MIT`**（零附加条款，工业界默认） |
| **TEN VAD**（Agora） | 轻量 ONNX / Wasm DNN（`293–684 KiB`） | **`10/16 ms`** 微帧，`RTF≈0.015`（`16 kHz`） | 很高（停口切变响应极快） | **非 OSI 受限许可**（含反竞业与端侧限制） |
| **FSMN-VAD**（FunASR） | 前馈序列记忆网络（中等体积） | 流式/离线均支持（`16 kHz`） | 高（中文/中英语料表现强） | `Apache-2.0`（适合服务端预处理） |

无论采用能量还是 Silero/TEN 神经概率 $p^{(\mathrm{usr})}_t$，裸概率单阈值二值化都会在清塞音闭阻期（`/p/, /t/, /k/` 约 $50$～$100\ \mathrm{ms}$ 能量塌陷）处频繁抖动，把一句话切成碎片。工程上采用**双阈值施密特触发器（Schmitt Trigger）配尾挂倒计时（Hangover）**：

1. **起音防抖**：静默态下需连续 $N_{\mathrm{on}}$ 帧满足 $p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{hi}}$（如 `0.65`）才激活，滤掉单帧爆破杂音。
2. **尾挂保持**：激活态下只要 $p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{lo}}$（如 `0.35`）就重置倒计时 $h_t = N_{\mathrm{hang}}$；仅当低于 $\theta_{\mathrm{lo}}$ 且逐帧递减到 $h_t = 0$ 时才宣布端点结束。

下面取 $\theta_{\mathrm{hi}}=0.65$、$\theta_{\mathrm{lo}}=0.35$、$N_{\mathrm{on}}=2$ 与 $N_{\mathrm{hang}}=3$，用一条 10 帧极小轨迹亲眼看清倒计时如何桥接塞音闭阻：

| 帧序号 $t$ | 声学事件 | 语音概率 $p_t$ | 尾挂倒计时 $h_t$ | VAD 状态 |
|---:|---|---:|---|---|
| `1` | 静音 | `0.10` | `0` | 静默 |
| `2` | 起音首帧 | `0.72` | `0` | 待起音 |
| `3` | 连续起音 | `0.85` | `3` | **激活** |
| `4` | 稳态语音 | `0.80` | `3` | 激活 |
| `5` | `/t/` 闭阻 | `0.18` | **`2`** | 保持激活 |
| `6` | `/t/` 闭阻 | `0.22` | **`1`** | 保持激活 |
| `7` | 续音 | `0.78` | **`3`（重置！）** | 激活 |
| `8` | 说完 | `0.12` | `2` | 尾挂拖延 |
| `9` | 静音 | `0.10` | `1` | 尾挂拖延 |
| `10` | 静音 | `0.08` | **`0`（触发！）** | **端点结束** |

看第 `5–6` 帧与第 `8–10` 帧就瞬间明白这条经典设计的硬账单——**尾挂延迟税（Hangover Latency Tax）**：倒计时 $N_{\mathrm{hang}} = 3$ 帧虽然救下了 2 帧塞音闭阻，却也强迫我们在第 `8` 帧说完后白白多熬 `3` 帧才收尾。一般而言，帧移为 $H_{\mathrm{ms}}$ 时，每句正常结束的话语都要无条件叠加：

$$\Delta_{\mathrm{hang}} = N_{\mathrm{hang}} \cdot H_{\mathrm{ms}} \tag{9-6}$$

要完整桥接时长 $D_{\mathrm{gap}}$ 的塞音或停顿而不触发关闭，须满足严格不等式 $N_{\mathrm{hang}} H_{\mathrm{ms}} > D_{\mathrm{gap}}$，即 $N_{\mathrm{hang}} \ge \lfloor D_{\mathrm{gap}}/H_{\mathrm{ms}} \rfloor + 1$。

由此暴露出空可行域：保护 `400 ms` 思考停顿须 $\Delta_{\mathrm{hang}} > 400\ \mathrm{ms}$，而在 `350 ms` 管线耗时下守住 `500 ms` 目标须 $\Delta_{\mathrm{hang}} \le 150\ \mathrm{ms}$，区间 $(400, 150] = \varnothing$。当退化至 $N_{\mathrm{hang}} = 0$ 且 $\theta_{\mathrm{hi}} = \theta_{\mathrm{lo}}$ 时，迟滞机制完全退回单阈值抖动 VAD。

![图159 声学 VAD 单阈值抖动与施密特滞回尾挂对比及 400 ms 停顿保护与 500 ms 延迟预算空可行域](../figures/fig159_ch11_vad_schmitt_empty_feasible.png)

图 159 将上述 10 帧算例与延迟可行域同屏量化：左栏 `(a)` 对比单阈值被塞音 `/t/` 切成 `2` 段碎片与施密特双门限加 `3` 帧尾挂守住 `1` 个完整话语（但句尾必交 `3` 帧冷场税）；右栏 `(b)` 绘制了停顿保护下界（`400 ms`）与 `500 ms` 预算上限（`350 ms` 管线下仅剩 `150 ms`）之间的 `250 ms` 不可行裂谷，直观说明为何必须引入 §9.2.2 语义端点检测。

在实验 `E09-02` 中，我们对一段含 $80\ \mathrm{ms}$ 塞音微间隙与 $240\ \mathrm{ms}$ 句中停顿的测试语音（$H_{\mathrm{ms}}=20\ \mathrm{ms}$）扫描三档尾挂窗：

- $N_{\mathrm{hang}} = 1$（税负 `20.0 ms`）：语音被误切出 `3` 个碎片端点，塞音与短顿全盘碎裂；
- $N_{\mathrm{hang}} = 5$（税负 `100.0 ms`）：跨过了 $80\ \mathrm{ms}$ 塞音间隙，但仍被 $240\ \mathrm{ms}$ 句中停顿切为 `2` 段；
- $N_{\mathrm{hang}} = 13$（税负 `260.0 ms`）：终于收敛为正确的 `1` 个完整端点，代价是所有正常短句的尾端都白白多交了 `260.0 ms` 冷场税。

**声学静音计时的根本困境就在这里**：声学 VAD 看不到语义与语调。面对“西雅图今天天气怎么样？”之后的 $400\ \mathrm{ms}$ 静音（语义已闭环，应立刻作答）和“我想预约下周二的，呃……”之后的 $400\ \mathrm{ms}$ 静音（语义未闭合，应继续静候），纯声学计时器面临完全相同的物理观测量，任何固定阈值都不可能同时压低误截断率与冷场延迟。

<a name="sec-9-2-2"></a>

### 9.2.2 语义与韵律端点检测（EOT）谱系与自适应超时推导

听到“我想订周五的……晚班车”，中间的静音够长，助手就该开口吗？声学检测告诉我们何时暂时无声，**轮次结束检测（EOT）**还要判断用户是否表达完毕。[Fish Audio ATD](https://arxiv.org/html/2612.21921v1) 每次读取 320 ms 用户音频和助手是否在说话的状态。系统可以先起草可撤回的回复，播报时再区分附和与打断。分块时长、单块计算耗时、用户等到首声的时间要分开记录。

#### 自适应语义-韵律 EOT 阈值与投机预推理推导

当声学 VAD 刚检测到用户停口，EOT 模型立刻读取最近几秒的流式音频波形（提取基频落调、尾音拉长等韵律线索，输出 $p_{\mathrm{pros}} \in [0, 1]$）或流式 ASR 文本（判断语法是否闭环，输出 $p_{\mathrm{sem}} \in [0, 1]$），按权重融合为综合话轮完成概率 $p_{\mathrm{eot}} = w_{\mathrm{sem}} p_{\mathrm{sem}} + w_{\mathrm{pros}} p_{\mathrm{pros}}$（例如 $w_{\mathrm{sem}} = 0.65,\ w_{\mathrm{pros}} = 0.35$）。

拿到 $p_{\mathrm{eot}}$ 后，我们不再使用死板的固定静音超时，而是代入一条单调递减的**自适应端点等待窗**：

$$\tau_{\mathrm{end}}(p_{\mathrm{eot}}) = \tau_{\min} + \big(\tau_{\max} - \tau_{\min}\big)\,\big(1 - p_{\mathrm{eot}}\big)^{\gamma}, \qquad \gamma > 0 \tag{9-7}$$

此处局部符号 $\tau_{\mathrm{end}}$ 沿用图 47 表示毫秒级静音等待窗，区别于全书流匹配时间参数 $\tau \in [0, 1]$（`N2`）。其中 $\tau_{\min}$（典型 `180 ms`）是确信说完时的极速接话底线，$\tau_{\max}$（典型 `1200 ms`）是明显未讲完时的宽容上限。

为什么曲率指数常取 $\gamma = 1.5$ 而非直线 $\gamma = 1.0$？对式 (9-7) 求导得 $\mathrm{d}\tau_{\mathrm{end}}/\mathrm{d}p_{\mathrm{eot}} = -\gamma(\tau_{\max}-\tau_{\min})(1-p_{\mathrm{eot}})^{\gamma-1}$：当 $\gamma = 1.5 > 1$ 时，曲线在 $p_{\mathrm{eot}} \to 1$ 附近趋平，能免疫轻微概率抖动，而在 $p_{\mathrm{eot}} \to 0$ 附近保持陡峭。

代入 $p_{\mathrm{eot}} = 0.5$ 验证：直线给出 $690\ \mathrm{ms}$，$\gamma = 1.5$ 压低至 $\mathbf{541\ \mathrm{ms}}$；累计静音满足 $d_{\mathrm{sil}} \ge \tau_{\mathrm{end}}(p_{\mathrm{eot}})$ 时立刻提交端点。

**退化极限与手算验证（`E09-03`）**：取 $\tau_{\min}=180\ \mathrm{ms},\ \tau_{\max}=1200\ \mathrm{ms},\ \gamma=1.5$。

- 极限一（确信讲完，$p_{\mathrm{eot}} = 1$）：$(1 - 1)^{1.5} = 0 \implies \tau_{\mathrm{end}} = 180\ \mathrm{ms}$，逼近真人 $200\ \mathrm{ms}$ 节拍。
- 极限二（刚说一半，$p_{\mathrm{eot}} = 0$）：$(1 - 0)^{1.5} = 1 \implies \tau_{\mathrm{end}} = 1200\ \mathrm{ms}$，充裕保护思考停顿。
- 具体算例：完整问句取 $p_{\mathrm{sem}}=0.90,\ p_{\mathrm{pros}}=0.85 \implies p_{\mathrm{eot}}=0.8825$，算出 $\tau_{\mathrm{end}} = 180 + 1020 \times 0.1175^{1.5} = \mathbf{221.08\ \mathrm{ms}}$，在 `320 ms` 静音处早已果断接话；句中犹豫取 $p_{\mathrm{sem}}=0.15,\ p_{\mathrm{pros}}=0.20 \implies p_{\mathrm{eot}}=0.1675$，算出 $\tau_{\mathrm{end}} = 180 + 1020 \times 0.8325^{1.5} = \mathbf{954.78\ \mathrm{ms}}$，在 `420 ms` 停顿处稳稳静候。

实验 `E09-03` 在 `400` 条重叠停顿上对比两种策略（完整句与句中犹豫的生成静音均值分别为 `460 ms` 与 `410 ms`），以标量判别分 $s_i = d_{\mathrm{sil},i} - \tau_{\mathrm{end}}(p_{\mathrm{eot},i})$ 扫描 ROC（满足 $s_i \ge 0$ 即触发接话）。固定 `400 ms` 计时与自适应 EOT 的 AUC 分别为 `0.5895` 与 `0.9918`，误截断率由 `59.5%` 降至 `3.0%`；全部 `200` 个完整句的平均配置等待窗为 `269.69 ms`，其中实际触发的 `182` 个真阳性平均为 `261.19 ms`（未计入下游模型响应耗时）。

![图47 声学 VAD 静音计时与语义/韵律 EOT 端点检测 ROC 与延迟权衡曲线](../figures/fig47_ch09_vad_vs_eot_roc.png)

**三步读懂图 47**：

1. **先看左栏 `(a)` 的 ROC 曲线（`↖ 左上更优`）**：红棕色实线“纯声学 VAD 静音计时”（`AUC = 0.5895`）几乎贴着灰色随机对角线，在 `400 ms` 工作点产生高达 `59.5%` 的误截断率；叠加声学韵律 $f_0$/能量后金虚线飙升到 `AUC = 0.9807`，再融合语义的绿实线达到 **`AUC = 0.9918`**，甜点处兼得 `3.0%` 极低误截断与 `91.0%` 召回。
2. **再看右栏 `(b)` 的自适应等待曲线（`↘ 越右下接话越快`）**：相对 `500 ms` 红色水平固定线，蓝色实线 $\tau_{\mathrm{end}}(p_{\mathrm{eot}})$ 呈现一高一低两极分化——左侧低置信句中停顿处自动放宽到 `>900 ms` 避抢话，右侧完整问句 $p_{\mathrm{eot}} = 0.8825$ 处迅速收紧到 `221.08 ms`。
3. **最关键的提速杠杆盯住绿色虚线**：当 $p_{\mathrm{eot}}$ 跨过约 `0.45` 时，系统提前发出投机预生成事件（`EagerEndOfTurn`）在后台抢跑 LLM，把等效感知等待直线压向右下角，直至触及剩余确认与首包地板。

在级联语音智能体中，Deepgram Flux 与 LiveKit Agents 正是靠这套 `EagerEndOfTurn` 机制在用户续说（`TurnResumed`）时静默取消草稿；其期望延迟收益与算力账本的完整推导归口[第 10 章 §10.2.3](10_voice-agent-engineering.md#sec-10-2-3)（式 `(10-6)`），本章练习 `E09-04` 则从触发侧核验 `90.0～140.4 ms` 延迟削减。

**Speculative Listening**（`arXiv:2611.06982`）将真实入站音频换成静音，再比较目标输出。研究中 95.3% 的受测块输出一致。有声块也可能一致，因此不能把它当成下一块静默的概率。等待音频时可以预起草，真实输入到达后仍须校验。特定基准与配置下的分块提速和解码延迟见[第 14 章 §14.1.4](14_streaming-serving-edge.md#sec-14-1-4)。

理解单点机制后，再看当前工业与学术界八大 EOT 系统的紧凑对比（按输入模态分清“仅听文本”vs.“直听波形”，≤ 5 列速查）：

| EOT / 轮次系统 | 输入与体量 | 典型延迟 | 核心输出与能力 | 许可与选型定位 |
|---|---|---|---|---|
| **TurnGPT**（`2010.10874`） | 文本转写 Transformer | 低（文本 LM） | 预测句法/语用 TRP 闭合概率 | 学术奠基基线（缺失声学语调） |
| **VAP**（`2205.09812`） | **双声道原始语音** | 实时流式 | 预测未来 `2.0 s` 双人 256 联合态，免标注 | 自监督声学轮次奠基（见 `§9.4`） |
| **LiveKit Turn Detector** | 流式 ASR 文本（`378 MiB` INT8） | `50–160 ms` CPU | VAD 停顿触发，动态伸缩 EOU 等待窗 | **LiveKit 专属受限许可**（不可脱离复用） |
| **Smart-Turn v3**（Daily） | **原始音频波形**（`7.6 MiB` INT8） | **`~12 ms`** CPU | Whisper-Tiny 直听落调与“嗯/um”，覆 23 语种 | **`BSD-2-Clause`**（零 GPU 商用首选） |
| **TEN Turn Detection** | 文本/对话流轻量分类器 | 低 | 三态输出：`finished / wait / unfinished` | 附属 TEN 运行时（须核非 OSI 条款） |
| **AssemblyAI Univ.-Strm.** | 音频 + 语义联合 CSR | `< 300 ms` | 迭代 `Turn` + **实体中途保护**（不切电话/验证码） | 商业闭源 API（省去自拼管道） |
| **Deepgram Flux** | 音频 + 语义联合 CSR | **`~260 ms`** | `EndOfTurn` / `EagerEndOfTurn` / `TurnResumed` | 商业闭源 API（投机级联标杆） |
| **OpenAI Semantic VAD** | 服务端音频 + 语义 | 服务端托管 | 根据语义与犹豫填充词动态伸缩容忍窗 | 闭源 OpenAI Realtime 内置 |

**文本 EOT 与音频原生 EOT 的核心互补**：纯文本 EOT 擅长捕捉未闭合语法（如“因为……”），却必须等 ASR 吐字，面对降调“好的。”与升调拖尾“好的——还有一件事”完全分不清；`7.6 MiB` 音频原生 **Smart-Turn v3** 直听波形，既绕开 ASR 延迟，又能用 `~12 ms` CPU 成本分辨同字不同调的真实意图。

<a name="sec-9-2-3"></a>

### 9.2.3 前端回声接口、神经自监听锚定与 2026 全双工动态控制

<details>
<summary>📚 展开前端回声消除（AEC）与降噪模型文献索引（5 篇）</summary>
在免提手机、笔记本外放或智能眼镜场景下，开启全双工打断必须把**客户端声学回声消除（AEC）**置于硬件时钟同步边界，并严格排在神经降噪器之前。**DeepFilterNet 1/2/3**（`arXiv:2110.05588`、`2205.05474`、`2305.08227`）或 **DTLN**（`arXiv:2005.07551`）不接收扬声器参考信号，无法替代 AEC，而端侧神经回声消除 **DTLN-aec**（`arXiv:2010.14337`，MIT）可与 WebRTC AEC3 协同抑制残余回声。
</details>

客户端线性 NLMS AEC、Geigel 双讲冻结门控、WebRTC AEC3 冷启动收敛与浏览器 Chromium Bug 687574 的完整推导归口[第 10 章 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3)（式 `(10-12)`）。先把**物理层防自我打断（AEC）**与**预测层辨别停顿（VAP 未来 `2.0 s` 概率热图，`§9.4` 详推）**放进同一张直觉全景图，看清两道防线如何接力配合：

![图150 全双工物理防线与未来预测：(a) 声学回声消除 AEC 闭环与 (b) VAP 未来 2.0 s 概率热图](../figures/fig150_concept_aec_loop_vap_heatmap.png)

**三步读懂图 150**：

1. **先看左栏 `(a)` 声学回声消除（AEC）闭环**：智能体扬声器播放的参考信号 $x(t)$ 经房间脉冲响应 $h(t)$ 变成回声，与用户人声 $s(t)$ 混进麦克风形成 $y(t) = s(t) + h * x(t)$；自适应滤波器 $\hat{h}(t)$ 实时估计回声 $\hat{y}(t) = \hat{h} * x$ 并在 $\Sigma$ 节点相减，把干净残差 $e(t) \approx s(t)$ 送入 VAD（回声抑制比 `ERLE > 25 dB`），再用误差反向更新 $\hat{h}(t)$，彻底斩断自打断死循环。
2. **右栏 (b)**。热图给出每位说话人在四个时间窗各自活跃的边际概率。标牌 0.91 是另设的联合事件示意值。按 §9.4 的时长判据，场景 1 若八位相互独立，保持概率约为 0.99347。若共用一个 $U\sim\mathrm{Uniform}(0,1)$，各位按 $U<p_i$ 激活，保持概率变为 $0.91-0.04=0.87$，而热图完全不变。
3. **最关键的协同逻辑看底部总结栏**：AEC 在入口先扣掉“智能体自己的声音”防止幻听自打断，VAP 再朝未来看 2 秒区分“犹豫等待（Hold）”与“轮次交接（Shift）”，二者缺一不可。本章练习 `E09-07` 与下方立体声示范 `ch11_08`/`ch11_09` 将直接用耳朵验证 AEC 的救场效果。

在前端防线之后，生产框架（如 **LiveKit Agents** 与 **Pipecat**）还针对误打断设计了双重软保险：

- **LiveKit Agents**：区分 **Adaptive 模式**（用轻量音频分类器在起音头几百毫秒内评估起音陡峭度与韵律，直接在播报中断前过滤回馈词）与 **VAD 模式**；在 VAD 模式下开启误打断超时自动续播机制，检测到疑似人声先短暂暂停播报，若超时内未产出有效 ASR 转写 token，则自动无缝恢复刚才的播报。
- **Pipecat（Daily）**：提供可插拔的 `UserTurnStartStrategy`（支持接入 Krisp VIVA 打断预测器与 `min_words` 最小词数守卫）及 `pipecat-backchannel` 扩展；一旦确认真实打断，向下游广播 `InterruptionFrame` 清空 TTS 队列并取消在途 LLM 流。

另一项决定打断后语义连贯性的关键边界是**快于实时合成引发的“幻影上下文”**：当流式合成以 `RTF = 0.15` 提前数秒算完音频后，用户在途中插话会清空未播缓冲（`E09-08` 检验了 `72.22%` 未听词截断账本）。客户端按已播时间戳回滚对话历史——涵盖 OpenAI Realtime `conversation.item.truncate` 与 Twilio `clear` + `mark`——的完整数学建模与浪费比推导归口[第 10 章 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2)（式 `(10-10)`～`(10-11)`）。

2026 年原生全双工神经网络沿着三条前沿主线将上述工程补丁内化为模型原生能力：**回放因果自监听**、**同步语音-语言-动作三通道**与**免训练运行时动态控制**。

#### 1. 神经自监听锚定（Self-Listening，`arXiv:2609.05592`）

客户端 `conversation.item.truncate` 用于截断未播完的回复。**Self-Listening**（Zhou 等人，2026，`arXiv:2609.05592`）在 LoopSpeech 实现中采用 `Qwen2.5-Omni-7B` 的 Thinker 和冻结的流式 MOSS-TTS-Realtime，把已经播放的音频反馈给模型，帮助它在被打断后找准进度。

设想一个报数例子：模型提前生成 `"1, 2, 3, 4, 5"`，但扬声器只播到 `"1, 2"` 就被用户插话问“下一个数是几？”。没有自监听的模型以为自己已经说完 `"5"` 而答 `"6"`；Self-Listening 只把**真实已播出的扬声器音频流** $\mathbf{a}^{(\mathrm{play})}_t$ 与用户音频 $\mathbf{a}^{(\mathrm{usr})}_t$、模型文本 $w_t$ 沿回放因果时间线交错回馈：

$$P\!\left(w_t,\, \mathbf{a}^{(\mathrm{sys})}_t \mid \mathcal{H}^{\mathrm{play}}_{<t}\right), \qquad \mathcal{H}^{\mathrm{play}}_{<t} = \Big\{\big(\mathbf{a}^{(\mathrm{usr})}_{k},\; \mathbf{a}^{(\mathrm{play})}_{k},\; w_{k}\big)\Big\}_{k=1}^{t-1} \tag{9-8}$$

即使 $\mathcal{H}^{\mathrm{play}}_{<t}$ 的文本通道已含 `"3, 4, 5"`，回放通道 $\mathbf{a}^{(\mathrm{play})}_{k}$ 仍停在 `"2"`，正确的接答是 `"3"`。在专门检验打断锚定的 **AnchorSpeech** 基准（报数、倒计时、拼写中途插话）上，该机制使准确度从 **`7.8%`** 跃升至 **`73.0%`**（`+65.2 pp`），领先商业 `GPT-Realtime-2.1` 超 `29` 个百分点。

#### 2. 同步语音-语言-动作三通道（DuplexSLA，`arXiv:2605.20755`）

**DuplexSLA**（Zhang 等人，2026，`arXiv:2605.20755`，约 7B 主干）每 **`160 ms`** 处理三路信号。用户通道输入两个连续音频特征。助手通道输出一个文本锚点 $\mathbf{w}_t$ 和四个离散语音单元 $\mathbf{s}_t$。动作通道 $\mathbf{u}^{\mathrm{act}}_t$ 每块最多输出 `10` 个文本 token。将本块用户输入并入已知上下文，按概率链式法则可分解输出分布，分解顺序不指定实际解码顺序。

$$p\!\left(\mathbf{s}_t,\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right) = p\!\left(\mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right)\,p\!\left(\mathbf{s}_t \mid \mathbf{h}_{<t},\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t\right) \tag{9-9}$$

例如，用户说“查一下明天去东京的航班”后，助手可以边说“好，我帮您查”，边输出工具调用。若调用超过本块预算，余下内容在后续块继续发送。`DuplexSLA-Bench`（`2,100` 例）的 900 个工具用例中，准确率为 **`85.56%`**，平均延迟为 **`0.64 s`**。级联基线为 `91.33% @ 2.77 s`，两者延迟之比约为 **`4.3×`**。在另一项有上下文预填的轮次测试中，回馈词处理准确率为 **`98.33%`**。

#### 3. 免训练运行时动态双工控制（AdaptDuplex，`arXiv:2609.29217`）

静态微调的全双工模型通常锁死在单一“灵敏 vs. 克制”工作点上。**AdaptDuplex**（Zhou 等人，2026，`arXiv:2609.29217`）基于开源 `Qwen3-Omni`，把双工行为（交权、续说、回馈与推理触发）编码为协议控制 token，在推理期直接通过**对数几率偏置（logit bias）**免训练滑动调节工作点：

$$\tilde{\ell}_t(c) = \ell_t(c) + \lambda_{\mathrm{turn}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{yield}}\right] - \lambda_{\mathrm{hold}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{speak}}\right] \tag{9-10}$$

其中 $\mathcal{C}_{\mathrm{yield}}$ 与 $\mathcal{C}_{\mathrm{speak}}$ 分别为退让与保持控制 token 集合。做一个心算验证：假设模型原始对数几率为 $\ell(\langle\mathrm{yield}\rangle) = 0.0$、$\ell(\langle\mathrm{speak}\rangle) = 0.85$，二分类退让概率仅 $\sigma(-0.85) \approx \mathbf{0.30}$。

当嘈杂客服场景需要更敏捷打断时，只需在线注入偏置 $\lambda_{\mathrm{turn}} = 1.2$、$\lambda_{\mathrm{hold}} = 0.9$，修正后 $\tilde{\ell}(\langle\mathrm{yield}\rangle) = 1.2$、$\tilde{\ell}(\langle\mathrm{speak}\rangle) = -0.05$，退让概率升至 $\sigma(1.25) \approx \mathbf{0.78}$，全程免重训权重。

在 Full-Duplex-Bench v1 打断测试中，AdaptDuplex 取得 **`0.985` TOR** 与 **`0.131 s`** 超低延迟，并在 `HumDial-FDBench` 取得 **`69.6`～`72.9`** 综合高分。

**🎧 `[合成机理听觉示意]` 耳机试听提示（Group B，必戴立体声耳机！）**：下表 `5` 段为确定性合成双声道机理探针（不代表自然人声对话），共用导出增益 `1.0374`（`3.20 s`、`16 kHz`，左耳 `Ch0` 用户 / 右耳 `Ch1` 系统，请先调低音量），按秒级时间戳对比回馈穿越、假打断、真退让以及无 AEC 回声自激与 NLMS AEC 救场：

| 立体声试听链接（`Ch0` 左耳用户 / `Ch1` 右耳系统） | 关键秒级听点（盯住时间戳！） | `Ch0` / `Ch1` 电平（dBFS） | 一句话听觉结论 |
|---|---|---|---|
| [ch11_05_backchannel_through_dual.wav](../codes/chapters/ch11/audio/ch11_05_backchannel_through_dual.wav) | 右 `[0.15–2.95 s]` 连续说 + 左 **`[1.10–1.42 s]`** 轻声附和 | `-27.88` / `-14.00` | 系统稳在 `DUAL` 态，丝滑穿过 `320 ms` 回馈零断流 |
| [ch11_06_backchannel_false_halt.wav](../codes/chapters/ch11/audio/ch11_06_backchannel_false_halt.wav) | 左 **`[1.10–1.42 s]`** 同款轻声 $\to$ 右 **`[1.18–2.15 s]`** 突然断音 | `-27.88` / `-15.98` | 朴素 VAD 误把“嗯”当打断，白白冷场近 `1 s` 后尴尬重启 |
| [ch11_07_true_bargein_yield.wav](../codes/chapters/ch11/audio/ch11_07_true_bargein_yield.wav) | 左 **`1.30 s`** 强插话 $\to$ 右 **`1.45 s`** 收声、**`2.65 s`** 改答 | `-18.32` / `-16.63` | 仅用 `150 ms` 利落交权，随后顺畅切到用户新意图 |
| [ch11_08_echo_self_interrupt_loop.wav](../codes/chapters/ch11/audio/ch11_08_echo_self_interrupt_loop.wav) | 右在 **`0.42 / 1.16 / 1.90 s`** 连环自断，左耳可闻回声鬼影 | `-23.97` / `-16.74` | 无 AEC 时系统反复被自己的房间回声掐断，结巴瘫痪 |
| [ch11_09_aec_clean_bargein.wav](../codes/chapters/ch11/audio/ch11_09_aec_clean_bargein.wav) | `[0.45–1.55 s]` 回声压至 `-51.3 dBFS` $\to$ 左 **`1.65 s`** 插话、右 **`1.80 s`** 退让 | `-19.96` / `-15.29` | DTD-NLMS AEC 实现 **`30.57 dB` ERLE**，既除回声又保真打断 |

> **本节失效边界**：神经自监听（式 (9-8)）要求客户端准确回传实际已播帧边界，若声卡驱动隐藏缓冲抖动超 `200 ms` 仍会出现轻度锚定漂移；运行时对数几率偏置（式 (9-10)）过度拉大 $|\lambda|$ 则可能扭曲非控制 token 校准度，须限定在离线验证的增益区间内调节。


---

<a name="sec-9-3"></a>

## 9.3 旗舰全双工神经网络架构深度解剖

2022～2026 年间，学术界与工业界尝试用单一神经网络原生统一“边听边说”的两路时间线，演化出数十款全双工模型。遵循“由点及面”的节奏，先用一张 **3 行原型速查表** 锚定三条最核心的工程主线，再逐一钻进每个原型的内部张量时钟；文末再给出按层级分组的完整地标矩阵（20 模型全量档案详见研究手册 [`HB-02`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) 与 [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：

| 工程原型路线 | 代表锚点模型 | 核心双工时钟机制 | 典型延迟地板 | 适用场景与核心取舍 |
|---|---|---|---|---|
| **原型 A · L1 隐态边车** | **Freeze-Omni** | 冻结文本 LLM，外挂分块隐态三分类头 | `~370–953 ms` | 零文本智商退化，但跨块等待偏长 |
| **原型 B · L2 高频锁步双流** | **Moshi / PersonaPlex-7B** | `12.5 Hz`（`80 ms`）同步双音频流 + 内心独白 | **`70–200 ms`** | 电话级极速打断，接入高频视频开销高 |
| **原型 C · L2 主动时分复用** | **MiniCPM-o 4.5 (9B)** | `1 Hz` 视听宏片 + `<SPEAK>/<LISTEN>` 门控 | `~300–500 ms` | `<12 GiB` 端侧边看边听，亚秒强插略逊于 `80 ms` |

在 `E09-09` 的延迟预算中，L0 级联依次经历采集、上行、端点检测、语音识别定稿、语言模型首词、分句缓冲、语音合成首包与下行渲染，合计 **`785.0 ms`**。投机预生成方案为 **`425.0 ms`**，L1 分块方案为 **`370.0 ms`**。L2 双流 Moshi 的理论下限为 **`160.0 ms`**，按题设再加 `40.0 ms`，得到 **`200.0 ms`**。两项预算之比为 **`3.925×`**。

<a name="sec-9-3-1"></a>

### 9.3.1 Moshi（`arXiv:2410.00037`）：锁步双流 RQ-Transformer 与内心独白

Kyutai 的 **Moshi** 确立了 token 级原生全双工（L2）的经典蓝本。它同时解决了无文本模型 dGSLM 与半双工管线的顽疾，核心依托三根支柱（Mimi 的 Split-RVQ 与蒸馏归口第 3 章，此处聚焦双流对话时钟）：

1. **统一 `12.5 Hz`（$80\ \mathrm{ms}$）刚性帧时钟**：用户麦克风波形与系统发声波形同步经因果编解码器 Mimi 压缩至 $f_r = 12.5\ \mathrm{Hz}$。每帧占 $80\ \mathrm{ms}$，含 $Q = 8$ 层码本（词表大小 $V_q = 2{,}048$），单路码率为 $12.5 \times 8 \times 11 = 1.1\ \mathrm{kbps}$。
2. **内心独白（Inner Monologue）时间对齐文本前缀**：在每个 $80\ \mathrm{ms}$ 时间步 $t$，系统额外维护 1 路与自身语音强制对齐的文本子词流 $W_t$（静音或词内续帧填 `<PAD>`，新词起音前插入 `<EPAD>`）。先预测 $W_t$ 再生成当前步的系统声学码本，既把大语言模型的事实知识与逻辑推理注入发声过程，又免费副产出一份实时转写字幕。
3. **17 路汇聚 + 声学延迟 $\Delta_a$ 的层级 RQ-Transformer**：为避免 17 路并发流把 7B 主干上下文拉长 17 倍，Moshi 把跨时间建模交给 **7B 时间主干（Temporal Transformer，32 层、$d=4096$、32 头）**，把步内多层码本建模交给轻量 **6 层深度子网（Depth Transformer，$d=1024$、16 头）**。同时，为让语义规划领先于细粒度声学渲染，系统与用户双路 $s \in \{\mathrm{sys}, \mathrm{usr}\}$ 的声学码本层 $q \in \{2,\dots,8\}$ 均相对文本 $W_t$ 与第 1 层语义码本整体后移 $\Delta_a$ 帧：

$$\tilde{c}^{(s)}_{t,1} = c^{(s)}_{t,1}, \qquad \tilde{c}^{(s)}_{t,q} = c^{(s)}_{t - \Delta_a,\, q} \quad \bigl(s \in \{\mathrm{sys},\mathrm{usr}\},\; q \in \{2,\dots,8\}\bigr) \tag{9-11}$$

为什么要把声学码本 $q = 2\dots 8$ 刻意往后错开 $\Delta_a = 1$ 步（`80 ms`）？直觉很朴素：**先让模型敲定“这拍要说哪个词（$W_t$）”和“语义骨架（$q=1$）”，下一拍再往骨架上填音色与高频声学纹理（$q=2\dots 8$）**，避免边说边盲猜。把 `t = 1..5` 五拍（`400 ms`）摊平在表格里（对应用户刚问完、系统开口答“好的我”），17 路流瞬间一目了然：

| 时钟拍 $t$（`80 ms`/拍） | `t = 1` | `t = 2` | `t = 3` | `t = 4` | `t = 5` |
|---|---|---|---|---|---|
| 用户麦实时流 $U_t$（推理期**直接填入真实录音**） | $U_1$（尾音） | $U_2$（静默） | $U_3$（静默） | $U_4$（静默） | $U_5$（静默） |
| 系统内心独白 $W_t$（先产出文本） | `<PAD>` | **`好`** | **`的`** | `<PAD>` | **`我`** |
| 系统语义码本 $q=1$（零延迟对齐） | $c^{(\mathrm{sys})}_{1,1}$ | $c^{(\mathrm{sys})}_{2,1}$（`好`） | $c^{(\mathrm{sys})}_{3,1}$（`的`） | $c^{(\mathrm{sys})}_{4,1}$ | $c^{(\mathrm{sys})}_{5,1}$（`我`） |
| 系统声学码本 $q=2\dots 8$（延迟 $\Delta_a = 1$ 步） | `<BOS>` | $c^{(\mathrm{sys})}_{1,2:8}$ | $c^{(\mathrm{sys})}_{2,2:8}$（渲染`好`） | $c^{(\mathrm{sys})}_{3,2:8}$（渲染`的`） | $c^{(\mathrm{sys})}_{4,2:8}$ |

在每个 $80\ \mathrm{ms}$ 时钟步 $t$，时间主干先把上一步 $t-1$ 的 1 路内心独白与 16 路经式 (9-11) 对齐后的双人声学码本嵌入直接相加，再沿时间轴推进隐状态 $\mathbf{h}_t \in \mathbb{R}^{4096}$：

$$\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}(W_{t-1}) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{sys})}\!\left(\tilde{c}^{(\mathrm{sys})}_{t-1,q}\right) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{usr})}\!\left(\tilde{c}^{(\mathrm{usr})}_{t-1,q}\right), \qquad \mathbf{h}_t = \mathrm{TemporalTF}_{32\mathrm{L}}(\mathbf{e}_{1:t}^{\mathrm{in}}) \tag{9-12}$$

为什么必须先把 17 路嵌入求和折叠进单步向量，再交给深度子网逐层展开？若直接把 17 路码本展平进时间主干序列，KV Cache 将膨胀 $17\times$，自注意力计算量更是暴涨 $17^2 = 289\times$；反过来，若只做求和而并行预测各码本，又会错误假设同拍内各层码本条件独立。因此 6 层深度子网只在局部 `9` 步（`dep_q=16` 配置下为 `17` 步）上下文内，以极低代价恢复步内精确自回归。

随后按精确链式法则先由时间主干采样内心独白 $W_t$，再由深度子网逐码本采样系统音频。初学者常困惑：为什么推理阶段还会对用户通道做**教师强制（teacher forcing）**？因为系统在真实通话里**不需要“预测”用户下一拍会说什么**——麦克风刚录到的真实用户码本 $\tilde{c}^{(\mathrm{usr})}_{t,1:8}$ 就是现成的标准答案，直接塞进历史缓存槽位即可：

$$P\!\left(W_t, \tilde{c}^{(\mathrm{sys})}_{t,1:8} \mid \mathbf{x}_{<t}\right) = P\!\left(W_t \mid \mathbf{h}_t\right) \prod_{q=1}^{8} P\!\left(\tilde{c}^{(\mathrm{sys})}_{t,q} \mid \mathbf{h}_t,\, W_t,\, \tilde{c}^{(\mathrm{sys})}_{t,1:q-1}\right) \tag{9-13}$$

**理论延迟地板核算（`E09-10`）**：Moshi 预训练阶段采用 $\Delta_a = 2$（$160\ \mathrm{ms}$ 声学偏移），微调阶段压至 **$\Delta_a = 1$（$80\ \mathrm{ms}$）**。由于必须集齐 1 帧 Mimi 波形编码（$80\ \mathrm{ms}$）并等待 $\Delta_a$ 步声学码本对齐后才能解码输出，其理论算法延迟为：

$$\Delta_{\mathrm{Moshi}} = \frac{1 + \Delta_a}{f_r} = \frac{1 + 1}{12.5\ \mathrm{Hz}} = \mathbf{160\ \mathrm{ms}} \qquad (\Delta_a = 2 \Rightarrow 240\ \mathrm{ms}) \tag{9-14}$$

式 (9-14) 分子取 $1 + \Delta_a$ 对应两段刚性等待：先攒齐 `1` 帧（`80 ms`）因果 Mimi 编码缓冲，再多等 $\Delta_a$ 拍，直到第 $t$ 帧对应的细粒度声学码本 $q=2\dots 8$ 全部产出后，解码器才能还原波形。若取退化极限 $\Delta_a = 0$，理论地板虽可压至 `80 ms`，却会丧失文本语义领先细粒度声学的前瞻协同，导致发音与韵律脱节。

[Moshi 项目说明](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/README.md#L37-L41)报告，NVIDIA L4 上实际延迟可低至 **`200 ms`**。它与理论值 `160 ms` 相差 `40 ms`。该说明没有分别报告 GPU 计算与网络传输耗时。

实验 `E09-10` 用未舍入的数值复核式 (9-13)，链式分解的残差为零。若先把文本项与八个码本的合计项各保留六位小数，再相加，得到 `-5.860649 - 21.886163 = -27.746812`。联合对数概率单独舍入得到 `-27.746813`，显示值末位相差 1。

<a name="sec-9-3-2"></a>

### 9.3.2 NVIDIA PersonaPlex-7B（`arXiv:2602.06053`）：混合系统提示、KV 钉住与 440 Hz 哨兵

原生 Moshi 虽然展示了流畅的双流交互，却存在一道明显商用短板：音色与性格被固定在预训练权重中，无法按业务场景切换客服角色、任务规则或指定说话人音色。NVIDIA 推出的 **PersonaPlex-7B**（`personaplex-7b-v1`，代码 `MIT`，权重遵循 NVIDIA Open Model License）沿用 Moshi-7B + Mimi 双流主干，其深度子网配置 `dep_q = 16`（每步展开 8 路系统与 8 路用户 Mimi 码本微步，推理时仅采样系统侧并教师强制用户侧），靠三项机制解锁了零样本角色与音色定制：

1. **多流混合系统提示（Hybrid System Prompt）**。把参考音色和角色文字分别放入系统音频通道和系统文本通道。简化算例忽略分隔帧，将 $S_v$ 帧音色与 $S_t$ 帧文字相加，得提示长度 $S_p=S_v+S_t$。实际预填依次处理音色、静音、文字、静音。核算缓存时，$S_p$ 应取实际写入的提示帧数。
2. **用户通道的 `440 Hz` 纯音哨兵**。论文用 `440 Hz` 正弦波替代提示期间的用户音频，以稳定条件输入。批量预填时，程序指定各通道的输入，不在这一阶段生成自由回复。仅凭这项设置无法推断纯音本身能使抢话率降低多少。
3. **KV Cache 钉住（KV-Cache Pinning）**。按 [NVIDIA 的实现说明](https://github.com/NVIDIA/personaplex#endless-conversations)，服务端默认固定提示前缀。在容量为 $W$ 的滑窗中，若 $0<S_p<W$，余下 $W-S_p$ 个槽位供对话滚动使用。提示始终可见，模型仍可能只给它很小的注意力权重。

**先选检查点，再读分数。** [PersonaPlex 报告表 2、表 6 与附录 A](https://arxiv.org/html/2602.06053v1) 分开评估实验版与发布版 `personaplex-7b-v1`。发布版额外使用 Fisher 的 7,303 通对话（1,217 小时），也更换了合成语音的生成流程。两版的平滑接管率与延迟分别为 `0.992 / 70 ms` 和 `0.908 / 170 ms`。发布版的打断退让率为 `0.950`，打断后 GPT-4o 评分为 `4.290`。因多项训练条件同时改变，无法从这两行单独估计真人数据的贡献。

**🎧 `[合成机理听觉示意]` 试听 PersonaPlex `440 Hz` 哨兵（`Group A` 第 5 段，`3.20 s` 确定性合成双声道机理探针，共享增益 `1.0667`）**。请先调低音量，听左耳前 `1.50 s` 的纯音，再按时间戳算出提问结束到应答开始的间隔。各段的起止时刻由合成脚本预设。

| 立体声试听链接（`Ch0` 左耳用户 / `Ch1` 右耳系统） | 关键秒级听点（盯住时间戳！） | `Ch0` / `Ch1` 电平（dBFS） | 一句话听觉结论 |
|---|---|---|---|
| [ch11_10_personaplex_440hz_prefill.wav](../codes/chapters/ch11/audio/ch11_10_personaplex_440hz_prefill.wav) | 左 `[0.00–1.50 s]` `440 Hz` 纯音；右 `[0.08–1.04 s]` 音色提示 + `[1.10–1.50 s]` 静默读角色；左 `[1.65–2.45 s]` 提问 $\to$ 右 **`2.52 s`** 接话 | `-12.58` / `-16.40` | 预设交接间隔为 `70 ms`。这段试听不能测出模型延迟。 |

<a name="sec-9-3-3"></a>

### 9.3.3 `[★★ 进阶选读]` PersonaPlex KV 钉住与 440 Hz Prefill 定量剖析

KV 钉住决定哪些位置始终可见。对正弦哨兵，则另从输入波形的功率谱入手分析。

在容量为 $W$ 的滑动注意力窗口里，所有可见位置共享总和为 $1$ 的 Softmax 注意力预算。一旦 FIFO 将提示前缀 $[0,S_p)$ 全部挤出窗口，查询向量 $\mathbf{q}_t$ 就无法访问这些键值，提示注意力归零。

`440 Hz` 纯音的大部分功率集中在很窄的频带内，算例中的底噪和合成语音则把功率分散到许多频点。若有人在 `440 Hz` 附近持续吹口哨，同样可能产生高集中度。仅凭输入波形的功率谱，无法判定编码后的信号是否代表提示加载。


设提示长度 $S_p = 16$ 帧、KV 滑窗容量 $W = 64$ 帧、注意力头维 $d_h = 32$。提示帧键值围绕单位音色/角色锚点方向 $\mathbf{u}_{\mathrm{p}}$ 分布，后续对话帧键值为零均值上下文向量，而每步查询 $\mathbf{q}_t$ 保留指向 $\mathbf{u}_{\mathrm{p}}$ 的对齐分量。

- 当 $t = 24 < 64$ 与 $t = 63 < 64$ 时，窗口尚未溢出，FIFO 与 KV 钉住保留完全相同的索引集 $[0, t]$，提示注意力质量 $\alpha_{\mathrm{prompt}}$ 严格相等。实验 `E09-11` 测得两处注意力质量分别为 `0.718616` 与 `0.302610`，输出向量与锚点余弦达 `0.978935` 与 `0.870378`。
- 在完全逐出后的 $t = 80 \ge 64$：FIFO 滑窗仅保留 $[17, 80]$，提示区间 $[0, 15]$ **全数被逐出**，$\alpha_{\mathrm{prompt}}^{\mathrm{FIFO}}$ 断崖归零（**`0.0`**），输出向量与目标音色锚点的余弦瞬间塌缩至 **`-0.121553`**（$t = 239$ 时为 `0.014141`）；而 KV 钉住保留 $[0, 15] \cup [33, 80]$，提示注意力质量稳稳保持在 **`0.323659`**（$t = 239$ 时仍为 **`0.271385`**），音色锚点余弦高达 **`0.865233`** 与 **`0.877110`**。


记第 $t$ 步的可见 KV 索引集合为 $\mathcal{I}_t$，其中 $|\mathcal{I}_t|\le W$。从零开始计步，预填时只能看到已写入的位置。下面比较提示写完后（$t\ge S_p$）的 FIFO 滑窗与 KV 钉住。

$$\mathcal{I}_t^{\mathrm{FIFO}} = \big\{\max(0,\, t - W + 1),\dots, t\big\}, \qquad \mathcal{I}_t^{\mathrm{pin}} = \underbrace{\{0,\dots, S_p - 1\}}_{\text{pinned prompt sink}} \cup \underbrace{\big\{\max(S_p,\, t - (W - S_p) + 1),\dots, t\big\}}_{\text{sliding dialogue window}} \tag{9-15}$$

单头缩放点积注意力的权重与提示区总注意力质量为：

$$a_{t,j} = \frac{\exp\!\big(\mathbf{q}_t^\top \mathbf{k}_j / \sqrt{d_h}\big)}{\sum_{m \in \mathcal{I}_t} \exp\!\big(\mathbf{q}_t^\top \mathbf{k}_m / \sqrt{d_h}\big)}, \qquad \alpha_{\mathrm{prompt}}(t) = \sum_{j \in \mathcal{I}_t \cap [0, S_p)} a_{t,j} \tag{9-16}$$

从 0 开始计全局步 $t$，包含提示帧。FIFO 剩余提示槽数为 $\max(0,\min(t+1,S_p)-\max(0,t-W+1))$。当 $0<S_p<W$ 时，$t=W$ 首次逐出，$t=W+S_p-1$ 才全部逐出。

取 $W=64,S_p=16$，第 63、64、78、79 步分别保留 16、15、1、0 槽。记提示与对话的平均缩放点积为 $\mu_p,\mu_d$，考虑完全逐出以后。
- 在 FIFO 下，$\mathcal{I}_t^{\mathrm{FIFO}} \cap [0, S_p) = \varnothing$，故精确有 $\alpha_{\mathrm{prompt}}^{\mathrm{FIFO}}(t) \equiv 0$；
- KV 钉住将式 (9-16) 的分母拆为 $S_p$ 个固定提示槽与 $W - S_p$ 个对话槽两组，以组均值近似组内各项，得到估算：

$$\alpha_{\mathrm{prompt}}^{\mathrm{pin}}(t) \approx \frac{S_p \exp(\mu_p)}{S_p \exp(\mu_p) + (W - S_p)\exp(\mu_d)} = \frac{1}{1 + \frac{W - S_p}{S_p}\exp(\mu_d - \mu_p)} > 0 \tag{9-17}$$

代入玩具值验证：取 $S_p = 16,\ W = 64$（对话占 $48$ 槽），设 $\mu_p = 1.5,\ \mu_d = 0$，算出 $\alpha_{\mathrm{prompt}}^{\mathrm{pin}} \approx 71.71 / 119.71 \approx \mathbf{0.599}$。若改代 `E09-11` 实测 $\mu_p = 1.65 \times 0.95 / \sqrt{32} \approx 0.277$，则估算为 $\mathbf{0.3054}$，与 `E09-11` 在 $t=80$（`0.3237`）和 $t=239$（`0.2714`）吻合；钉住只保可见，若对话得分远高仍会压低提示权重。

接着剖析 **`440 Hz` 哨兵的频谱分离度**。之所以专选 `440 Hz`（A4 音高）而非极低频或极高频，是因为它正好落在 Mimi 编解码器的核心语音频带内，不会被带通滤波抹除，同时作为单线窄带纯音（$\mathrm{SF} \to 0$）既不同于自然宽带人声，又保持高于室内底噪的稳定均方根幅度。对用户信号 $x^{(\mathrm{usr})}[n]$ 加汉宁窗做 DFT 得功率谱 $P(f)$，定义窄带能量集中度 $C_{440}$ 与**维纳频谱平坦度 $\mathrm{SF}$**（几何均值除以算术均值，加微小保护项 $\epsilon > 0$）：

$$C_{440} = \frac{\sum_{|f - 440| \le 20} P(f)}{\sum_{f} P(f)}, \qquad \mathrm{SF} = \frac{\exp\!\left(\frac{1}{F}\sum_{f} \ln\bigl(P(f) + \epsilon\bigr)\right)}{\frac{1}{F}\sum_{f} P(f) + \epsilon} \tag{9-18}$$

将算术与几何均值不等式用于 $P(f)+\epsilon$，可得 $0<\mathrm{SF}\le 1$。当且仅当各频点功率相等时，比值为 $1$。若两个频点的功率都为 $4$，两种均值都为 $4+\epsilon$。单帧白噪声的各频点功率通常不同。

取两个频点，功率分别为 $1$ 和 $0$，则 $\mathrm{SF}=\sqrt{(1+\epsilon)\epsilon}/(0.5+\epsilon)$。固定 $\epsilon>0$ 时结果仍为正，令 $\epsilon\to 0$ 时才趋于零。`E09-12` 在计算两个指标前都给每个频点加 $10^{-18}$，从而避免全零输入使 $C_{440}$ 的分母为零。

下面的抢话概率来自教学门控模型。它依赖均方根幅度和 $C_{440}$，$\mathrm{SF}$ 仅用于描述频谱。

- **模拟室内底噪**：$C_{440} = 0.00373$、$\mathrm{SF} = 0.57456$，门控概率为 **`0.845765`**。
- **合成的宽带谐波语音**：$C_{440} = 0.000272$、$\mathrm{SF} = 0.033996$。
- **`440 Hz` 纯正弦哨兵**：$C_{440} = \mathbf{0.999999}$、$\mathrm{SF} \approx 0.0$，门控概率为 **`0.000611`**。

**退化极限自检**：在式 (9-15) 中，若令 $S_p = 0$（无提示钉住），则 $\mathcal{I}_t^{\mathrm{pin}} \equiv \mathcal{I}_t^{\mathrm{FIFO}}$，精确退化为普通滑动窗；若令 $W \to \infty$（无限上下文缓存），则两集合同样在有限 $t$ 内完全一致，说明 KV 钉住的本质是以可控的固定显存槽位 $S_p$ 换取有界窗口下的长期提示可见性。


![图48 PersonaPlex-7B 混合系统提示、KV Cache 永久钉住与 440 Hz 正弦波防抢话机制](../figures/fig48_ch09_personaplex_kv_prefill.png)

**三步读懂图 48**：

1. **左栏 (a)**。对话时间从提示结束起算。连续近似下，$W=2048,S_p=300$，帧率 12.5 Hz，逐出区间从 $(2048-300)/12.5=139.84$ 秒到 $2048/12.5=163.84$ 秒。阴影表示逐出过程，音色与人设曲线为模拟示意。
2. **右栏 (b)**。蓝柱读平滑接话延迟，绿柱读平滑接管率。实验版为 `70 ms / 0.99`，发布版为 `170 ms / 0.91`。两根蓝柱都低于 `200 ms` 参考线，但该图没有给出对同一用户的逐次响应分布。
3. **工程启示**。提示位置可见性、音色保持与轮次延迟需要分别验证。

> **本节失效边界**。固定前缀越长，能直接回看的对话越短。按图 48 的设置，对话区只有 $2048-300=1748$ 个槽位。记录订单号的最后一帧之后再写入 1,748 帧，原帧就被逐出。可以另存订单状态，按需查回规则（第 10 章）。

<a name="sec-9-3-4"></a>

### 9.3.4 MiniCPM-o 4.5（`arXiv:2604.27393`）：9B 端侧 Omni-Flow 1 Hz 主动时分复用（TDM）

Moshi 与 PersonaPlex 仅处理双向语音，而当端侧设备（`<12 GiB` 内存）需要**同时看见实时摄像头画面、听见麦克风人声并随时开口主动搭话**时，传统全模态大模型会陷入严重的**半双工阻塞**：一旦核心 LLM 开始自回归吐字，新到达的视频帧与音频帧只能排队干等 `<EOS>`。

OpenBMB 发布的 **MiniCPM-o 4.5**（9B 参数、`Apache-2.0` 开源）用 **Omni-Flow 时分复用（Time-Division Multiplexing, TDM）** 破解了这一瓶颈。其 9B 紧凑四模块栈将视觉与听觉压缩到极低 token 速率：

- **视觉编码器（SigLIP2）**：实时视频帧（如 `1 fps`）经切片与 Resampler 压缩为每帧仅 **`64` 个视觉 token** $\mathbf{V}_k \in \mathbb{R}^{64 \times d}$；
- **音频编码器（Whisper-medium）**：`16 kHz` 输入转为 `50 Hz` 特征后经 MLP 做 $5\times$ 时间压缩，仅 **`10` 个音频 token/秒** $\mathbf{A}_k \in \mathbb{R}^{10 \times d}$；
- **核心统一主干（Qwen3-8B）**：在单一共享 KV Cache 中交错容纳视觉、听觉、文本与主动控制 token；
- **解耦语音解码头（CosyVoice2，`~0.3B`）**：接收主干隐状态与文本块，以 **`25 Hz` 单码本 FSQ**（$3^8 = 6{,}561$ 词表）经流式条件流匹配梅尔生成与 HiFTNet 声码器异步合成 `24 kHz` 语音。

**Omni-Flow 1 Hz 主动 TDM 数学机制**：将连续墙钟切分为周期 $\Delta T = 1.0\ \mathrm{s}$ 的宏时间片 $k = 1, 2, \dots$（子片级毫秒切分边界原论文未披露）。每个时间片先打包当前 `1 s` 的异步音视频感知包 $\mathbf{I}_k = [\langle\mathrm{vis}\rangle, \mathbf{V}_k, \langle\mathrm{aud}\rangle, \mathbf{A}_k]$（共 $64 + 10 + 2 = 76$ token），**无论系统是否正在播报上一片语音，都在时间片边界无阻塞追加到 Qwen3-8B 的 KV Cache**，形成严格交错的统一时间轴：

$$\mathcal{S}_{1:K} = \Big[\, \mathbf{I}_1,\; \mathbf{O}_1,\; \mathbf{I}_2,\; \mathbf{O}_2,\; \dots,\; \mathbf{I}_k,\; \mathbf{O}_k \,\Big], \qquad g_k \in \big\{\langle\mathrm{SPEAK}\rangle,\; \langle\mathrm{LISTEN}\rangle\big\} \tag{9-19}$$

在每片 $\mathbf{I}_k$ 之后，Qwen3-8B 首先输出一枚 **`1 Hz` 主动门控 token $g_k$**：

- 若 $g_k = \langle\mathrm{LISTEN}\rangle$：$\mathbf{O}_k = [\langle\mathrm{LISTEN}\rangle]$，若当前有在播语音且检测到用户打断则立即停止播放，否则安静继续看和听；
- 若 $g_k = \langle\mathrm{SPEAK}\rangle$：Qwen3-8B 迅速生成对应这 `1 s` 的文本与隐状态块，随即交棒给异步并行的 `0.3B` CosyVoice2 语音头流式渲染 `25` 个 FSQ 语音 token，主干立刻腾出手去接收下一秒的感知包 $\mathbf{I}_{k+1}$。

用一个 3 秒厨房场景把 `1 Hz` 主动 TDM 演活：**第 1 秒**，摄像头看到电水壶刚冒微气、用户静默 $\to$ 主干追加 `76` 感知 token 后输出 `<LISTEN>` 保持安静；**第 2 秒**，水壶白汽涌出并鸣笛、用户仍未说话 $\to$ 主干主动触发 `<SPEAK>` 并流式播报“水开了，记得关火”；**第 3 秒**，用户在播放途中开口说“好，我关了” $\to$ 新一片 $\mathbf{I}_3$ 捕获用户声波，主干立刻切回 `<LISTEN>` 并掐断余音！

在实验 `E09-13` 中，我们追踪了 6 秒视频通话（门控序列 `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]`）：每片固定感知开销为 **`76` token**，6 秒累计主干 KV 仅 **`477` token**，解耦语音头累计产出 **`75` 个 FSQ token**；在 `50%` 说话占空比下，每分钟持续音视频通话的主干 KV 增长约 **`4,770` token/分钟**，配合滑窗 KV 管理（详见第 14 章 `llama.cpp-omni` 与 [`HB-04 §2`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)）可稳健运行于 `<12 GiB` 内存的端侧设备。

直接横向对照两种时钟账本：Moshi `12.5 Hz` 纯音频方案每分钟仅占 `750` 个时间主干 KV 槽、理论地板低至 `160 ms`；MiniCPM-o 4.5 `1 Hz` TDM 为接入 `1 fps`（`64` token/秒）视觉流，每分钟消耗 `4,770` 个 KV 槽，且若不额外挂接子片级打断钩子，宏时间片会带来最高 `1.0 s` 的量化等待。若强行取退化极限 $\Delta T \to 80\ \mathrm{ms}$，视觉帧 token 速率将暴涨 $12.5\times$，瞬间击穿端侧内存预算。

![图117 Moshi 同步双流时钟与 MiniCPM-o 4.5 1 Hz 主动时分复用（TDM）机制对比](../figures/fig117_concept_moshi_minicpm_tdm.png)

**三步读懂图 117**：

1. **先看左栏 `(a)` 的 `12.5 Hz (80 ms)` 高频锁步网格**：用户 `8-RVQ`、内心独白文本与系统 `8-RVQ` 共享严格 `80 ms` 节拍；红斜箭头标出文本 `好`（`t=2`）向系统声学块 `S_3` 的延迟 `1` 步对齐，下方 `7B Temporal` 主干与 `6L Depth` 解码器协作把理论延迟压到 `160 ms`。
2. **再看右栏 `(b)` 的 `1 Hz` 主动 TDM 宏周期**：每个 `1.0 s` 周期依次拼入 `1 fps` SigLIP 视觉、`1 s` Whisper 音频与 `<listen>`/开口门控，由 `9B` 统一主干驱动右侧解耦轻量流式 TTS 头异步发声，将端侧显存死死压在 **`< 12 GiB`** 以内。
3. **最关键的选型权衡看两栏底部对比卡**：纯语音电话客服需要 `80 ms` 极速抢话首选左栏 Moshi/PersonaPlex 路线；需要端侧低显存边看屏幕/摄像头边主动提醒则选右栏 `1 Hz` TDM 路线。

> **本节失效边界**：当快节奏纯语音对话要求 `<200 ms` 级高频打断与高频副语言重叠，而系统仅依赖 `1 Hz` 宏时间片门控且缺乏子片级中断快路径时，最长可达 `1.0 s` 的片界量化延迟会让用户明显感到播报刹不住车。

<a name="sec-9-3-5"></a>

### 9.3.5 SyncLLM、Freeze-Omni、SALMONN-omni 与 NemotronLabs VoiceChat

听者在系统说话时改口，哪些计算可以继续，哪些输出必须暂停？依次检查网络缓冲、冻结主干、连续语音表示和工具调用四个环节。

1. **SyncLLM（`arXiv:2409.15594`，Meta AI & UW，EMNLP 2024）——墙钟同步分块与 RTT 吸收**：
   把预训练文本模型 Llama-3-8B 直接改造成全双工对话器，在序列中按固定墙钟节拍 $T_c \in [160, 240]\ \mathrm{ms}$ 插入同步 token，并在 `212k` 小时合成双工语料 + `2k` 小时真实通话上训练模型**同时前瞻预测双方未来 $L_a$ 块语音单元**。为保证广域网传输不卡顿，前瞻缓冲预算 $L_a T_c$ 必须覆盖单程网络延迟与服务端单块推理耗时之和：
   $$L_a \cdot T_c \ge \frac{\mathrm{RTT}}{2} + T_{\mathrm{infer}} \implies \mathrm{RTT}_{\max} = 2\big(L_a T_c - T_{\mathrm{infer}}\big) \tag{9-20}$$
   在实验 `E09-14` 中，取 $T_c = 200\ \mathrm{ms}$、$T_{\mathrm{infer}} = 45\ \mathrm{ms}$：当 $L_a = 1$ 时无卡顿最大容忍往返时延为 **`310.0 ms`**，若跨洲网络 RTT 升至 `420.0 ms` 将产生 **`55.0 ms`** 欠载停顿；将前瞻增至 $L_a = 2$ 则把无卡顿上限推升至 **`710.0 ms`**（代价是交互响应滞后增加 1 块）。
2. **Freeze-Omni（`arXiv:2411.00774`，Tencent / VITA-MLLM）——L1 冻结主干边车预测器**：
   [Freeze-Omni](https://arxiv.org/html/2411.00774v1) 在语音输入和输出模块的训练过程中固定语言主干。`E09-15` 用三态分类头示范这种更新范围，将回传到主干的梯度置零（$\nabla_{\theta_{\mathrm{LLM}}}\mathcal{L} = \mathbf{0}$）。即使文字主干参数逐项相同，语音输入的识别错误仍可能改变答案。可固定问题和评分规则，分别用文字、原声和加噪语音测试。
3. **SALMONN-omni（`arXiv:2505.17060`，ByteDance / 清华，NeurIPS 2025）——无编解码连续流与动态思考切换**：
   离散 RVQ 码本在低码率下会抹平微妙语气与声学细节。SALMONN-omni 彻底绕开离散语音词表，直接把连续流式语音编码器输出的浮点隐向量送入 Llama-3-8B，并在输出端直连连续流式语音合成器；模型通过维护一个可学习的连续 `thinking` 状态向量在“监听 / 默想 / 开口”之间平滑切换，将轮次判断、回馈、回声抑制与打断统一收束到连续潜态循环之中。
4. **NemotronLabs VoiceChat（11B，`arXiv:2609.21967`，NVIDIA）——独立并行工具调用通道**：
   [VoiceChat 报告 §2.1](https://arxiv.org/html/2609.21967v2#S2.SS1) 中，流式 FastConformer 的输出分两路。辅助 RNN-T 分支逐步转写，另一条路径把声学表示送入 Nemotron-Nano-9B-v2-Base，并行预测助手文字与函数调用。转写文本无需送回主干。下面用简化时间轴计算冷场。首包等待 $T_{\mathrm{TTFP}}$ 结束时，同时开始播放时长 $T_{\mathrm{hold}}$ 的过渡语，并启动耗时 $T_{\mathrm{tool}}$ 的查询。假定两者都结束后可以立即播报结果。
   $$\Delta_{\mathrm{dead\text{-}air}}^{\mathrm{parallel}} = T_{\mathrm{TTFP}} + \max\!\big(0,\; T_{\mathrm{tool}} - T_{\mathrm{hold}}\big) \tag{9-21}$$
   `E09-15` 取 $T_{\mathrm{tool}} = 1{,}400\ \mathrm{ms}$、$T_{\mathrm{TTFP}} = 180\ \mathrm{ms}$、$T_{\mathrm{hold}} = 1{,}100\ \mathrm{ms}$，串行冷场为 `1,580 ms`，按式 (9-21) 为 `180 + 300 = 480 ms`。如果查询在等待首包时就开始，过渡语结束后只需再等 `1,400 − 180 − 1,100 = 120 ms`，总冷场为 `300 ms`。核对线上记录时，先找出工具请求实际发出的时刻。

**用户把“查周五”改成“查周六”时，哪一步算修改成功？** [X-Live Dual](https://arxiv.org/html/2612.14829v1)（`2612.14829v1`，§3.1～§3.3）共享并冻结前 44 层，最后 4 层分别接入对话和工具适配器。动作门决定是否启用工具分支。两路共享输入前缀，并行生成时互相看不到对方新写的 token。因此助手说出“改查周六”只能说明对话分支做出了回应。还需核对更新请求、后台回执和最终结果中的日期。

**表 11-1a：L1 隐态边车与 L2 免码本连续块流代表**

| 模型（出处） | 层级与主干 | 核心双工控制机制 | 关键指标 / 特征 | 开源许可 |
|---|---|---|---|---|
| **Freeze-Omni**（`2411.00774`） | L1 · 冻结 Qwen2 + TiCodec | 隐态边车三分类头（$\nabla_{\theta_{\mathrm{LLM}}}\mathcal{L}=\mathbf{0}$） | 打断后语义 `3.62/5` | 研究开源（非商权重） |
| **FlexDuo**（`2502.13472`） | L1 · 可插拔外部模块 | 显式 `Idle` 态 + 语义完整性缓冲 | Fisher 误打断率降 `24.9%` | 研究开源 |
| **SALMONN-omni**（`2505.17060`） | **L2** · 免码本 Llama-3-8B | 连续块编解码 + 动态 `thinking` 态 | 绕开 RVQ 统一回声与打断（`L3` 尚无发表系统） | 开源仓库 |

**表 11-1b：L2 同步双流、主动 TDM 与并行工具代表**

| 模型（出处） | 双工路线与主干 | 核心时钟 / 通道机制 | 关键指标 / 特征 | 开源许可 |
|---|---|---|---|---|
| **dGSLM**（`2203.16502`） | 无文本双塔 HuBERT | 离散单元双声道同步生成 | 奠基原生重叠与笑声，缺文本智商 | 开源 |
| **SyncLLM**（`2409.15594`） | 墙钟同步 Llama-3-8B | `160–240 ms` 分块前瞻双方单元 | 原生吸收广域网 RTT 抖动 | 研究开源 |
| **Moshi**（`2410.00037`） | `12.5 Hz` 双流 7B + Mimi | 17 路锁步 + 内心独白文本前缀 | 理论 `160 ms` / 实测 `~200 ms` | 开源（CC-BY-4.0） |
| **PersonaPlex-7B**（`2602.06053`） | `12.5 Hz` 双流 7B + Mimi | 混合提示 + KV 钉住（$W=2048$）+ `440 Hz` 哨兵 | 发布版 **`170 ms`**（实验版 `70 ms`） | `MIT` + NVIDIA 开放 |
| **MiniCPM-o 4.5**（`2604.27393`） | 9B 端侧视听 + CosyVoice2 | **Omni-Flow `1 Hz` 主动 TDM** 门控 | `<12 GiB` 端侧边看边说 | **`Apache-2.0`** |
| **NemotronLabs VoiceChat**（`2609.21967`） | 11B 混合 Mamba/TF | 并行转写 + 语音 + **独立工具通道** | 暂停 TOR **`0.153`**，回馈恢复 `93%` | `OpenMDW v1.1`（偏研究） |
| **Fun-Audio-Chat-Duplex / StepAudio 3 RT** | 双分辨率 8B / 边想边说 | 压缩帧率错配 / Think-While-Speaking | 商用洁净（`Apache-2.0`）/ FDB `98.9` | 开源 / 代码开源 |

> **关于全双工强化学习对齐的跨章边界提示**：单靠有监督微调（SFT）训练全双工模型往往面临“停顿克制”与“打断敏捷”此消彼长的拉锯；近期后训练框架（如 **DuplexPO**，`arXiv:2607.07148`）通过因子化动态奖励将“何时开口”的交互时机与“说什么内容”的语义质量解耦优化，使打断退让达到 `98.7%～100%` 且不损伤知识问答能力。音频强化学习的完整目标函数与策略梯度推导将在因果路线下一站[第 13 章 §13.3](13_audio-reinforcement-learning.md#sec-13-3)与[附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)系统展开，用于对齐本章构建的五态全双工状态机（此处不重复推导公式）。

---

<a name="sec-9-4"></a>

## 9.4 `[★★ 进阶选读]` 连续时间马尔可夫轮次风险率与语音活动预测（VAP）

离散五态机与启发式阈值适合快速工程落地，但如果我们追问一个更根本的数学问题——**“从停顿发生后的第 $t$ 毫秒起，对方继续开口与系统接话这两件互斥事件在任意未来时刻的概率究竟如何连续演化？”**——就需要引入**连续时间马尔可夫链（Continuous-Time Markov Chain, CTMC）**与自监督**语音活动预测（Voice Activity Projection, VAP）**。本节给出物理直觉、手算算例与核心方程，完整的转移半群收敛性、生成元谱分解与竞争风险极限严格证明详见[附录 C §23.5](23_appendix-advanced-math.md#sec-23-5)。


把任何时刻的对话双声道活动状态简化为一对二进制开关 $(A(t), B(t)) \in \{0,1\}^2$，共四个互斥物理状态：$0=(0,0)$ 双方静默、$1=(1,0)$ 仅用户在说、$2=(0,1)$ 仅系统在说、$3=(1,1)$ 双人重叠。想象每个状态门外都挂着几只独立的随机倒计时闹钟：每只闹钟以各自的**瞬时风险率（hazard rate）** $\lambda_{ij} \ge 0$ 滴答作响，哪只闹钟先响，对话就瞬间跳去对应状态。例如处在双方静默 $(0,0)$ 时，“用户继续说”（$\lambda_{01}$）与“系统开口接话”（$\lambda_{02}$）两只闹钟同时竞跑——这正是统计学中的**竞争风险（competing risks）**模型。


设定一组贴合自然通话节拍的 $4 \times 4$ 瞬时转移速率矩阵 $\mathbf{Q}$（单位：$\mathrm{s}^{-1}$，对应实验 `E09-17`）：

$$\mathbf{Q} = \begin{pmatrix}
-4.5 & 1.5 & 3.0 & 0.0 \\
1.6 & -2.0 & 0.0 & 0.4 \\
1.4 & 0.0 & -2.2 & 0.8 \\
0.2 & 2.8 & 2.0 & -5.0
\end{pmatrix} \tag{9-22}$$

核验每一行之和均严格为 $0$。直接由对角元与非对角元即可纸笔手算两项核心物理量：

1. **各态期望驻留时长 $\mathbb{E}[T_i] = 1 / (-Q_{ii})$**：双方静默 $(0,0)$ 仅持续 $1/4.5 \approx \mathbf{0.222\ \mathrm{s}}$（恰好吻合 $200\ \mathrm{ms}$ TRP 间隙）；用户独白平均 $1/2.0 = \mathbf{0.500\ \mathrm{s}}$；系统独白平均 $1/2.2 \approx \mathbf{0.455\ \mathrm{s}}$；双人重叠极不稳定，平均仅 $1/5.0 = \mathbf{0.200\ \mathrm{s}}$ 便迅速化解。
2. **首次跳转竞争风险概率 $R_{ij} = Q_{ij}/(-Q_{ii})$**：从静默 $(0,0)$ 离开时，系统率先接话的概率为 $3.0 / 4.5 = \mathbf{0.6667}$，用户续说概率为 $1.5 / 4.5 = \mathbf{0.3333}$；从双人重叠 $(1,1)$ 化解时，退让给用户（打断成功）的概率为 $2.8 / 5.0 = \mathbf{0.5600}$，回归系统（回馈穿越）的概率为 $2.0 / 5.0 = \mathbf{0.4000}$，双方同时闭嘴的尴尬退场概率仅 $0.2 / 5.0 = \mathbf{0.0400}$。


令行向量 $\mathbf{p}(t) = [p_0(t), p_1(t), p_2(t), p_3(t)]$ 表示时刻 $t$ 处于四态的概率分布。在极短步长 $\delta t \to 0^+$ 内，状态从 $i$ 跳至 $j \ne i$ 的概率为 $Q_{ij}\delta t + o(\delta t)$，留在原态 $i$ 的概率为 $1 + Q_{ii}\delta t + o(\delta t)$（其中 $Q_{ii} = -\sum_{j\ne i} Q_{ij}$）。按全概率公式展开 $\mathbf{p}(t + \delta t)$ 并移项取极限 $\delta t \to 0^+$：

$$\begin{aligned}
p_j(t + \delta t) &= p_j(t)\big(1 + Q_{jj}\delta t\big) + \sum_{i \ne j} p_i(t)\,Q_{ij}\delta t + o(\delta t), \\
\frac{d\mathbf{p}(t)}{dt} &= \lim_{\delta t \to 0^+} \frac{\mathbf{p}(t + \delta t) - \mathbf{p}(t)}{\delta t} = \mathbf{p}(t)\,\mathbf{Q}.
\end{aligned} \tag{9-23}$$

该线性常微分方程组（柯尔莫哥洛夫前向方程）的唯一矩阵指数解为：

$$\mathbf{p}(t) = \mathbf{p}(0)\exp(t\mathbf{Q}) = \mathbf{p}(0)\sum_{m=0}^{\infty} \frac{t^m}{m!}\,\mathbf{Q}^m \tag{9-24}$$

从互静出发，一阶近似 $\mathbf p(0)(\mathbf I+0.1\mathbf Q)=[0.55,0.15,0.30,0]$，其中 0.30 仅为近似。矩阵指数给出 100 ms 时仅系统发声的占用概率 0.218172，包含可能的多次转移。100 ms 内首次离开互静且跳到系统的概率为 $\int_0^{0.1}3e^{-4.5u}du=(3/4.5)(1-e^{-0.45})=0.241581$。去掉时限，首次由系统接话的概率为 $3/4.5=2/3$。

在实验 `E09-17` 中，我们进一步以纯 NumPy 缩放平方（scaling-and-squaring）泰勒展开精确求解式 (9-24)，从 $\mathbf{p}(0) = [1, 0, 0, 0]$ 出发：

- $t = 0.20\ \mathrm{s}$ 时，$\mathbf{p}(0.20) = [0.4724,\ 0.1711,\ 0.3278,\ 0.0287]$（仅系统发声占用概率为 `32.78%`）；
- $t = 0.50\ \mathrm{s}$ 时，$\mathbf{p}(0.50) = [0.2739,\ 0.2420,\ 0.4146,\ 0.0695]$；
- $t = 2.00\ \mathrm{s}$ 时接近稳态分布 $[0.2295,\ 0.2908,\ 0.3933,\ 0.0863]$。

全轨迹概率守恒最大误差仅 $3.77 \times 10^{-15}$，中心差分核验柯尔莫哥洛夫前向方程残差为 $1.45\times 10^{-9}$。

**退化极限自检**：将四态简化为经典两态交替链 $\mathbf{Q}_2 = \begin{pmatrix}-a & a \\ b & -b\end{pmatrix}$，矩阵指数展开可闭式化简为 $p_0(t) = \frac{b + a e^{-(a+b)t}}{a + b}$；数值核验与闭式解析解在 $t = 0.40\ \mathrm{s}$ 处小数点后 6 位完全一致；且当 $t \to 0^+$ 时 $\exp(t\mathbf{Q}) = \mathbf{I} + t\mathbf{Q} + O(t^2)$，精确还原瞬时风险率定义。

**连接神经网络——语音活动预测（VAP，`arXiv:2205.09812`）**：真实对话的转移风险率 $\mathbf{Q}(t)$ 并非静态常数，而是强烈依赖当下语调、语速与语义上下文。Ekstedt 与 Skantze 将未来 $2.0\ \mathrm{s}$ 切分为 4 个递增非均匀时窗（`0.2 / 0.4 / 0.6 / 0.8 s`，总和恰好 `2.0 s`），将双人各 4 窗编码为 8-bit 共 256 离散联合态：近端 `200 ms` 高分辨率紧贴人类 TRP 节拍，远端较粗划分匹配上升的不确定性。

为什么 VAP 用单一 **256 路联合 Softmax** 对“用户 4 窗 + 系统 4 窗”的 8-bit 联合态编码，而非 8 个独立二分类 Sigmoid？因为双人发言高度互斥（$P(u_k=1, v_k=1) \ll P(u_k=1)P(v_k=1)$），独立假设会错估同时抢话概率；同时联合编码可直接从任意双声道原声通话做自监督训练，无需人工标注轮次边界。

按本书程序，按时间先后将用户四窗放在低四位，系统四窗放在高四位。若两组活跃位为 $u_k,v_k$，则 $s=\sum_{k=0}^3 2^k(u_k+16v_k)$。解码第 $b$ 位用 `(s >> b) & 1`。

- 用户后三窗活跃、系统静默的编号为 2 + 4 + 8 = 14，即 `0000_1110`。
- 仅系统后三窗或全窗活跃对应 224、240。112 表示仅系统前三窗活跃。7 和 15 分别表示仅用户前三窗与全窗活跃。

本书用各窗时长加权，比较双方总活跃时长，把全部 256 态精确划分为 `115` 个交接态、`115` 个保持态与 `26` 个平局态（含跨窗等长平局如 `0.2 + 0.6 = 0.8`），再对后验 $p_{\mathrm{VAP},s}$ 求和。原论文图 4a 在静默期做 SHIFT/HOLD 二选一时，每组只取单方活跃、末两窗必开、前两窗任意的 4 态。仅用户首窗活跃在教学规则下属于保持，原二选一两组都不含它。

$$P_{\mathrm{shift}}(t) = \sum_{s \in \mathcal{S}_{\mathrm{sys}>\mathrm{usr}}} p_{\mathrm{VAP}, s}(t), \qquad P_{\mathrm{hold}}(t) = \sum_{s \in \mathcal{S}_{\mathrm{usr}>\mathrm{sys}}} p_{\mathrm{VAP}, s}(t) \tag{9-25}$$

在实验 `E09-18` 中，对 256 态互斥穷尽划分后概率守恒精确为 **`1.0`**；均匀对数几率退化极限下精确给出 $P_{\mathrm{shift}} = P_{\mathrm{hold}} = 115/256 = 0.449219$、$P_{\mathrm{tie}} = 26/256 = 0.101562$。在句尾 TRP 场景下 $P_{\mathrm{shift}} = \mathbf{0.9074}$ 压倒 $P_{\mathrm{hold}} = 0.0570$，而在句中保持场景下二者镜像翻转，这一思想后来直接启发了 Smart-Turn 与多流全双工模型的无标注预训练。


读者如需深入研读生成元 $\mathbf{Q}$ 的 Perron–Frobenius 平稳分布存在唯一性、半群性质 $\mathbf{P}(s+t)=\mathbf{P}(s)\mathbf{P}(t)$ 以及非齐次时变风险率（Inhomogeneous CTMC）的积分公式，详见[附录 C §23.5](23_appendix-advanced-math.md#sec-23-5)。

> **本节失效边界**：齐次 CTMC 假设各状态的离开速率与已经停留的时间无关（无记忆指数分布），但真实人类话语长度呈单峰对数正态分布而非指数衰减；因此齐次马尔可夫模型仅适合刻画亚秒级局部瞬时风险或作为解析基准，生产级轮次预测必须以神经网络（如 VAP 或全双工 Transformer）动态输出随历史上下文演化的时变风险率。

<a id="omni-mini-6"></a>

> **🔧 Omni-Mini 零 GPU 贯通站 6 / 9（Day 9 · 全双工五态状态机与施密特迟滞门控）**
> 承接 [站 5](06_multistream-omni-architectures.md#omni-mini-5)，先在浏览器 [Lab 04](../assets/readme/lab/lab04_duplex_latency_bargein.html) 体验句中犹豫、附和词与真实抢话的边界，再实现带施密特迟滞 VAD 的五态全双工控制器（代码包 `ch11`）。
>
> - **一键核验参考解**：`python3 -m codes.chapters.ch11.chapter11_experiments --exercise E09-05`
> - **零泄露动手填空**：在 `codes/chapters/ch11/student/stubs.py` 中补全 `todo_e11_02_vad_schmitt_hysteresis` 与 `todo_e11_05_duplex_five_state_fsm`，运行 `--mode student --check-student`。
> - **下一站衔接**：状态机发出打断指令后，前往 [第 10 章 · 站 7](10_voice-agent-engineering.md#omni-mini-7) 闭合客户端已播毫秒回滚与端到端 Voice Agent。

---

<a name="sec-9-5"></a>

## 9.5 全双工定量前沿、许可选型与 18 道零 GPU 练习

<a name="sec-9-5-1"></a>

### 9.5.1 Full-Duplex-Bench 定量前沿与“实现鸿沟（Realization Gap）”

<details>
<summary>📚 展开 Full-Duplex-Bench 协议与版本口径索引（5 篇）</summary>
严格遵循全书八要素性能口径（数据划分、条件、配置、指标、基线、统计、硬件、出处），下表汇总 **Full-Duplex-Bench v1 / v1.5**（`arXiv:2503.04721`、`2507.23159`）的同协议对比矩阵。数据采自 `2503.04721` 表 III、PersonaPlex 表 2、`2609.21967` 与公开复测；多轮自动流式考官 **Full-Duplex-Bench v2**（`arXiv:2510.07838`，ACL 2026，覆盖快/慢语速下日常、纠偏、实体追踪与安全四类任务）及真实口语犹豫多步工具评测 **Full-Duplex-Bench v3**（`arXiv:2604.04847`）完整详表归口[第 15 章](15_evaluation-benchmarks-selection.md)。
</details>

- **数据与协议**：Full-Duplex-Bench v1（四维单轮自动化评测：合成与 CANDOR 真人停顿、回馈词、平滑轮次、用户打断）与 FDB v1.5（重叠压力场景：回馈穿越 `BC-Through` / `BC Resumption`、打断应答 `Int. Ans.`）。完整 FDB v1/v1.5/v2/v3 原始汇总表详见研究手册 [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与[第 15 章](15_evaluation-benchmarks-selection.md)。
- **分开看检查点与任务**。表 11-2a 和表 11-2b 各列出两版 PersonaPlex。横向查同一任务时还要核对报告和测试轮次。FDB v1 的回馈接管率度量助手是否抢过话轮，v1.5 的恢复率度量用户短促附和后助手能否继续原来的话。

**表 11-2a：停顿克制与回馈词自然度对比（越克制、越不断流越佳）**

| 模型 | 一手来源与版本 | 合成 Pause TOR $\downarrow$ | CANDOR Pause TOR $\downarrow$ | BC TOR $\downarrow$ / BC JSD $\downarrow$ | FDB v1.5 回馈穿越 $\uparrow$ |
|---|---|---|---|---|---|
| **dGSLM**（无文本基线） | FDB v1 (`2503.04721`) | `0.934` | `0.935` | `0.691` / `0.934` | — |
| **Moshi (7B)** | FDB v1 (`2503.04721`) | `0.985` | `0.980` | `1.000` / `0.957` | — |
| **Freeze-Omni** | FDB v1 (`2503.04721`) | `0.642` | `0.481` | `0.636` / `0.997` | — |
| **Gemini Live**（v1 基线） | FDB v1 (`2503.04721`) | `0.255` | `0.310` | **`0.091`** / `0.896` | — |
| **PersonaPlex 实验版** | [表 2](https://arxiv.org/html/2602.06053v1#S3.T2) | `0.584` | `0.662` | `0.327` / `0.649` | — |
| **NemotronLabs VoiceChat (11B)** | [报告表 1～2](https://arxiv.org/html/2609.21967v2) | **`0.153`** | **`0.255`** | — / — | BC Resumption **`93.0%`** |
| **PersonaPlex 发布版** | [表 6](https://arxiv.org/html/2602.06053v1) | `0.358` | `0.431` | `0.273` / `0.662` | — |

**表 11-2b：平滑轮转、打断退让与打断后语义质量对比**

| 模型 | Smooth Turn TOR $\uparrow$ | 平滑延迟 (s) $\downarrow$ | 打断 TOR $\uparrow$ | 打断后 GPT-4o (0–5) $\uparrow$ | 打断延迟 (s) $\downarrow$ |
|---|---|---|---|---|---|
| **dGSLM**（无文本基线） | `0.975` | `0.352` | `0.917` | `0.201` | `2.531` |
| **Moshi (7B)** | `0.941` | `0.265` | **`1.000`** | `0.765` | **`0.257`** |
| **Freeze-Omni** | `0.336` | `0.953` | `0.867` | `3.615` | `1.409` |
| **Gemini Live**（v1 基线） | `0.655` | `1.301` | `0.891` | `3.376` | `1.183` |
| **PersonaPlex 实验版** | `0.992` | `0.070` | `1.000` | `4.210` | `0.400` |
| **NemotronLabs VoiceChat (11B)** | `0.815` | `0.448` | **`1.000`** | **`4.330`** | `0.480` |
| **PersonaPlex 发布版** | `0.908` | `0.170` | `0.950` | `4.290` | `0.240` |

[VoiceChat 报告表 1 和表 2](https://arxiv.org/html/2609.21967v2) 采用发布版 PersonaPlex 的作者评测值，平滑接管率为 `90.8%`，延迟为 `170 ms`。VoiceChat 同两列为 `81.5%` 和 `448 ms`。图 49 和 `E09-16` 沿用早期汇总中的 PersonaPlex **实验版**，图中还将 VoiceChat 的 `0.815` 舍入为 `0.82`。打断后语义分由 GPT-4o 给出，真人感受需独立评价。

![图49 Full-Duplex-Bench 轮次延迟、停顿克制（Pause TOR）与打断响应帕累托前沿](../figures/fig49_ch09_fullduplex_bench_frontier.png)

**三步读懂图 49**：

1. **左栏 (a) 先读坐标**。横轴为平滑接话延迟，纵轴为 1 减合成停顿接管率。越靠左，接话越快。越靠上，用户犹豫时助手越少抢话。气泡大小另示打断后的回答质量。绿虚线只连接在这两个坐标上互不支配的点。
2. **再看右栏 `(b)` 的六组柱图**。横轴每组代表一个模型，最右一组是 `NemotronLabs VoiceChat`。从左到右，金柱是 CANDOR 真人停顿克制率（1 减停顿接管率），蓝柱是平滑接管率，绿柱是打断退让率，红柱是打断后语义分除以 5。`dGSLM` 与 `Moshi 7B` 的蓝柱和绿柱较高，金柱和红柱却很低。比较 `PersonaPlex` 与 `NemotronLabs VoiceChat` 时，也要同时看这四项。
3. **换一个检查点，重算一次**。把 `E09-16` 中 PersonaPlex 的 `70 ms` 和 `0.584` 替换为发布版的 `170 ms` 和 `0.358`。它仍比 VoiceChat 接话快，但更容易在用户思考时抢话。若线上要求平滑接话延迟低于 `100 ms`，这个检查点就不再满足要求。

读两张表与**图 49**，可结合 Lu 等人（`2606.19453`）的工作考察**实现鸿沟（Realization Gap）**。应区分系统测试与训练数据分析。ICASSP HumDial（`arXiv:2604.21406`）用真人双通道对话评测重叠与打断。*ConversationalVoice*（`arXiv:2609.08147`）研究对话分离、重构与扩展后的数据属性，尚未验证下游模型的训练收益。

针对这一短板，**Talking Turns**（`arXiv:2503.01174`）以监督裁判评估轮次衔接与尴尬静默，**WildTurn**（`arXiv:2608.28630`）发布约 `2,981` 小时真实立体声对话与主动轮次控制器，推动评测从合成切片迈向真实野外交互。

<a name="sec-9-5-2"></a>

### 9.5.2 开源组件四层许可雷区与全章失效边界总表

在生产环境拼装全双工栈时，算法指标过关只是第一步，必须同步核查**代码许可 × 权重许可 × 训练数据遗传许可 × 厂商绑定条款**（全书 Layer-1 四层许可总账归口[第 15 章 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5)，下表聚焦本章特有全双工组件并对应实验 `E09-18`）：

| 组件名称 | 核心定位 | 代码 / 权重许可 | 生产部署合规结论 |
|---|---|---|---|
| **Silero VAD** | 声学语音活动检测（`~1.9 MiB`） | `MIT` / `MIT` | **无限制商用首选**，零遥测、无框架锁死 |
| **Daily / Pipecat Smart-Turn v3** | 音频原生 EOT（`7.6 MiB INT8`，23 语种） | `BSD-2-Clause` / `BSD-2-Clause` | **无限制商用首选**，不依赖 LiveKit 生态 |
| **LiveKit Turn Detector** | 文本 EOT（`378 MiB INT8` Qwen2.5-0.5B） | 插件 `Apache-2.0` / 权重 **LiveKit 专属受限许可** | **厂商锁死风险**：仅允许在 LiveKit Agents 内使用，禁止独立部署或接入他方框架 |
| **TEN VAD / TEN Framework** | `10 ms` 超低延迟 VAD 与图运行时 | **Apache-2.0 附加非 OSI 限制条款** | **竞业与端侧限制**：含不得与 Agora 竞争及限制终端设备分发条款，须法务核准 |
| **NVIDIA PersonaPlex-7B** | 零样本角色/音色全双工双流模型 | `MIT` / **NVIDIA Open Model License** | **商用友好**（附 Moshi/Mimi 谱系 CC-BY-4.0 署名声明） |
| **NVIDIA NemotronLabs VoiceChat (11B)** | 并行工具通道全双工模型（`2609.21967`） | 开放代码 / **`OpenMDW License Agreement v1.1`** | **偏研究向开放权重**：须区别于 PersonaPlex 的 NVIDIA Open Model License，商用前务必法务复核 |
| **MiniCPM-o 4.5 (9B)** | `<12 GiB` 端侧 1 Hz 音视频全双工 | `Apache-2.0` / `Apache-2.0` | **商用友好**，适合端侧/私有化音视频实时助手 |

最后，下表收束本章六大核心机制的一句话可证伪失效边界与工程替代手段，供系统评审与线上排障速查：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|---|
| **固定声学 VAD 尾挂计时** | 单人清晰朗读或简单按键命令 | 当句末停顿与句中思考停顿时长分布重叠于 `300～650 ms` 时，固定阈值无法同时把误截断率压至 `<15%` 且延迟 `<300 ms` | 叠加音频原生 EOT（Smart-Turn v3）或语义-韵律自适应窗（式 (9-7)） |
| **二态 `LISTEN/SPEAK` 切换** | 严格半双工无回馈指令交互 | 面对用户 `200～400 ms` 附和“嗯/对”时必触发 `100%` 假打断冷场，面对句中犹豫必发生抢话碰撞 | 升级为 Lu 等人五态机（引入 `WAIT` 与 `DUAL` 态，式 (9-3)～(9-4)） |
| **无 AEC 扬声器外放打断** | 佩戴入耳式耳机或隔离声学环境 | 外放漏声大于 `-15 dB` 时，原始 VAD 在纯回声段即触发持续自打断死循环，通话彻底瘫痪 | 在客户端硬件边界串联 `AEC3 / NLMS`（[第 10 章 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3) 式 (10-12)）+ 下游降噪/BVC |
| **按生成进度写入对话历史** | 只有已生成与已播放的内容完全一致时才适用 | 快于实时合成（`RTF < 1`）可积累未播音频。本例以 `RTF = 0.15` 合成 8 s 播报。用户在 2 s 打断，清缓冲耗时 80 ms。按词中点计，用户只听到 5 词。若将 18 词全部写入历史，未听到的 13 词就会成为幻影上下文，占总词数的 72.22% | 客户端执行 `conversation.item.truncate`（[第 10 章 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2)），或采用神经自监听（式 (9-8)） |
| **FIFO 滑窗双流模型** | 极短会话（总帧数 $< W$） | 全局步达到 $W+S_p-1$ 时完全逐出提示，提示注意力归零 | 采用 PersonaPlex 永久 KV 钉住（式 (9-15)）+ Prefill `440 Hz` 哨兵 |
| **无独立通道的原生 S2S 工具调用** | 纯闲聊或零外部 API 问答 | 在时间锁死音频流中串行执行 `>1 s` 外部查库会产生明显超 `1.5 s` 冷场或撕裂声学节奏 | 采用 DuplexSLA 三通道（式 (9-9)）、VoiceChat 并行通道（式 (9-21)）或第 10 章双脑解耦 |

<a name="sec-9-5-3"></a>

### 9.5.3 18 道零 GPU 练习（E09-01 ～ E09-18）

以下 18 道练习均由纯 NumPy 零 GPU 确定性脚本实现，算法核位于 [`duplex_state_machine.py`](../codes/chapters/ch11/core/duplex_state_machine.py) 与 [`vad_eot_hangover.py`](../codes/chapters/ch11/core/vad_eot_hangover.py)，统一入口为 [`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py)，10 段双声道立体声试听由 [`generate_ch11_audio.py`](../codes/chapters/ch11/examples/generate_ch11_audio.py) 确定性合成。在仓库根目录运行以下命令可在 `0.5 s` 内完整核验全部 18 组数值结果与 10 段立体声 WAV：

```bash
.venv/bin/python -m codes.chapters.ch11.chapter11_experiments
.venv/bin/python -m codes.chapters.ch11.examples.generate_ch11_audio --check
```

全部 18 道练习按初学者“由浅入深、纸笔到仿真”的四阶路线图编排；每题均采用**自包含题面 + 防剧透折叠提示与分步解答**，建议先动手算或跑脚本再展开核对：

| 四阶学习路线 | 题号范围 | 推荐定位与核心训练目标 |
|---|---|---|
| **第一阶 · 热身直觉** | `E09-01`、`E09-02`、`E09-04`、`E09-09` | 建立 200 ms TRP 节拍、VAD 尾挂税、投机预生成与 L0～L2 延迟地板的数量级直觉 |
| **第二阶 · 核心推导与门控** | `E09-03`、`E09-05`、`E09-06`、`E09-08` | 掌握自适应 EOT、五态 FSM、四类重叠判别式 (9-5) 与幻影上下文截断回滚 |
| **第三阶 · 架构与零 GPU 仿真** | `E09-07`、`E09-10`、`E09-13`～`E09-16` | 亲手核算 NLMS AEC、Moshi 链式概率、MiniCPM-o TDM、SyncLLM RTT、VoiceChat 与 FDB 帕累托前沿 |
| **第四阶 ★ · 前沿理论与合规审计** | `E09-11`、`E09-12`、`E09-17`、`E09-18` | 深潜 PersonaPlex KV 钉住与 `440 Hz` 哨兵、四态 CTMC 矩阵指数、VAP 256 态投影与许可筛查 |

<a id="e09-01"></a>

#### E09-01：`[热身 · 纸笔+零 GPU 实验]` 人类 TRP 轮次间隔分布与 Levinson 认知悖论

在 $N = 2{,}000$ 轮模拟跨语言对话间隔（种子 `901`，`25 ms` 分箱）上运行 `simulate_human_trp_gap_stats`，统计轮次切换众数、中位数、负偏移重叠占比及 $[0, 400]\ \mathrm{ms}$ 区间占比。再按式 (9-1)～(9-2) 纸笔计算：若人类单句语言规划需 $T_{\mathrm{plan}} = 600.0\ \mathrm{ms}$（$T_{\mathrm{init}} = 0$）、众数间隙仅 $\Delta_{\mathrm{TRP}} = 200.0\ \mathrm{ms}$，听话者至少须提前多少毫秒启动前瞻预规划？

<details>
<summary>💡 提示</summary>

把对方停口设为时间原点 $t = 0$：你必须在 $t = +200\ \mathrm{ms}$ 开口，而脑内构思需要整整 $600\ \mathrm{ms}$——倒推起跑时刻，发现它落在 $t < 0$（对方还在说话）区间！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **分布统计（零 GPU 仿真校验）**：在 $2{,}000$ 轮跨语言间隔分布上，众数落于 $212.5\ \mathrm{ms}$、中位数为 $190.5\ \mathrm{ms}$；共有 $77.0\%$（$0.7700$）的轮次落在 $[0, 400]\ \mathrm{ms}$ 区间内，同时有 $12.95\%$（$0.1295$）表现为轻微重叠的负偏移。
2. **前瞻提前量手算（代入式 (9-2)）**：

$$
T_{\mathrm{lead}} = T_{\mathrm{plan}} - \Delta_{\mathrm{TRP}} = 600.0 - 200.0 = 400.0\ \mathrm{ms}, \qquad
\frac{T_{\mathrm{lead}}}{T_{\mathrm{plan}}} = \frac{400.0}{600.0} \approx 0.6667.
$$

</details>

<details>
<summary>✅ 最终答案</summary>

1. **工程启示与常见误区**：高达 $66.67\%$ 的回复规划是在对方尚未闭嘴时并发完成的。常见误区是把“语音模型响应快”只等同于压低 LLM 单词速度，却忽略了串行等待静音本身就把 `400 ms` 并行期变成了冷场。**动手一问**：若系统总规划耗时升至 `800 ms`，要守住 `200 ms` 接话间隔，提前量占比会升到多少？（答：`75%`。）

</details>

<a id="e09-02"></a>

#### E09-02：`[热身 · 纸笔+零 GPU 实验]` 声学 VAD 施密特迟滞与尾挂延迟税的刚性权衡

一条 $61$ 帧（帧移 $H_{\mathrm{ms}} = 20\ \mathrm{ms}$）的语音概率序列依次包含：有效语音、$80\ \mathrm{ms}$（4 帧）塞音闭阻微断、继续语音、$240\ \mathrm{ms}$（12 帧）句中犹豫停顿、末尾语音与 $300\ \mathrm{ms}$ 最终静音。

运行 `vad_hysteresis_hangover` 双门限施密特触发 VAD，参数取高门限 `0.65`、低门限 `0.35`、起音 `2` 帧；在尾挂帧数 $N_{\mathrm{hang}} \in \{1, 5, 13\}$ 下统计触发端点数，并按式 (9-6) 计算尾挂延迟税。

<details>
<summary>💡 提示</summary>

判断尾挂窗能否桥接一段时长为 $D$ 的间隙，只需比较 $N_{\mathrm{hang}}$ 与间隙帧数 $D / H_{\mathrm{ms}}$：严格大于间隙帧数才不会倒数归零而断句！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **延迟税手算（按式 (9-6)）**：由 $\Delta_{\mathrm{hang}} = N_{\mathrm{hang}} \cdot H_{\mathrm{ms}}$ 得 $1 \times 20 = 20.0\ \mathrm{ms}$、$5 \times 20 = 100.0\ \mathrm{ms}$、$13 \times 20 = 260.0\ \mathrm{ms}$。
2. **端点切分对照**：塞音闭阻占 `4` 帧，犹豫停顿占 `12` 帧，故 $N_{\mathrm{hang}} = 5 > 4$ 跨过塞音但 $< 12$ 仍被犹豫切断；唯有 $N_{\mathrm{hang}} = 13 > 12$ 保持整句完整。

</details>

<details>
<summary>✅ 最终答案</summary>

| 尾挂帧数 $N_{\mathrm{hang}}$ | 尾挂延迟税 $\Delta_{\mathrm{hang}}$ | 触发端点数 | 切分行为诊断 |
|---|---|---|---|
| $1$ 帧 | $20.0\ \mathrm{ms}$ | $3$ | $80\ \mathrm{ms}$ 塞音微断与 $240\ \mathrm{ms}$ 句中停顿均被误切 |
| $5$ 帧 | $100.0\ \mathrm{ms}$ | $2$ | 桥接了 $80\ \mathrm{ms}$ 塞音，但仍在 $240\ \mathrm{ms}$ 犹豫处误切 |
| $13$ 帧 | $260.0\ \mathrm{ms}$ | $1$ | 完整保留整句，但每次真说完都必付 $260.0\ \mathrm{ms}$ 延迟税 |

1. **工程启示与常见误区**：常见误区是把 $N_{\mathrm{hang}} = 12$ 误算为刚好桥接 `12` 帧静音——第 12 帧静音恰好把计数器扣到 `0` 触发误切，因此必须取 `13` 帧（`260 ms`），单延迟税就已超过真人 `200 ms` 节拍。

</details>

<a id="e09-03"></a>

#### E09-03：`[核心 · 纸笔+零 GPU 实验]` 固定声学静音计时对比语义/韵律自适应 EOT

按式 (9-7) 设 $\tau_{\min} = 180\ \mathrm{ms}$、$\tau_{\max} = 1{,}200\ \mathrm{ms}$、$\gamma = 1.5$，综合终结概率为 $p_{\mathrm{eot}} = 0.65 p_{\mathrm{sem}} + 0.35 p_{\mathrm{pros}}$。

1. **纸笔手算**：分别计算两组情形的自适应超时与触发判定——完整问句取 $p_{\mathrm{sem}} = 0.90,\ p_{\mathrm{pros}} = 0.85$、静音 $320\ \mathrm{ms}$；句中犹豫取 $p_{\mathrm{sem}} = 0.15,\ p_{\mathrm{pros}} = 0.20$、静音 $420\ \mathrm{ms}$。
2. **零 GPU 实验**：在停顿分布高度重叠的 $N = 400$ 样本基准（种子 `903`，对应 `evaluate_vad_vs_eot_roc`）上，对比固定 $400\ \mathrm{ms}$ 声学定时器与自适应语义 EOT 的 ROC AUC、误截断率与真完整句平均等待时长。

<details>
<summary>💡 提示</summary>

先按 $0.65 / 0.35$ 权重求 $p_{\mathrm{eot}}$，再算 $(1 - p_{\mathrm{eot}})^{1.5} = (1 - p_{\mathrm{eot}})\sqrt{1 - p_{\mathrm{eot}}}$，最后比较当前静音时长 $d_{\mathrm{sil}}$ 与 $\tau_{\mathrm{end}}$ 谁更大。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **完整问句手算**：$p_{\mathrm{eot}} = 0.65 \times 0.90 + 0.35 \times 0.85 = 0.585 + 0.2975 = 0.8825$；$1 - p_{\mathrm{eot}} = 0.1175$；代入式 (9-7) 得 $\tau_{\mathrm{end}} = 180 + 1{,}020 \times (0.1175)^{1.5} = 180 + 41.08 = \mathbf{221.08\ \mathrm{ms}}$。因 $320 \ge 221.08\ \mathrm{ms}$，果断触发接话。

</details>

<details>
<summary>✅ 最终答案</summary>

1. **句中犹豫手算**：$p_{\mathrm{eot}} = 0.65 \times 0.15 + 0.35 \times 0.20 = 0.0975 + 0.0700 = 0.1675$；$1 - p_{\mathrm{eot}} = 0.8325$；代入得 $\tau_{\mathrm{end}} = 180 + 1{,}020 \times (0.8325)^{1.5} = 180 + 774.78 = \mathbf{954.78\ \mathrm{ms}}$。因 $420 < 954.78\ \mathrm{ms}$，稳健继续聆听。
2. **零 GPU 基准对比**：在 `400` 样本上，固定 `400 ms` 声学定时器仅获 **`AUC = 0.5895`**、误截断率高达 **`59.5%`**；自适应语义/韵律 EOT 将 **`AUC` 推升至 `0.9918`**、误截断率骤降至 **`3.0%`**，全部 `200` 个真完整句的平均配置等待窗为 **`269.69 ms`**，其中实际触发的 `182` 个真阳性平均为 **`261.19 ms`**。

</details>

<a id="e09-04"></a>

#### E09-04：`[热身 · 纸笔手算]` Deepgram Flux 投机预生成收益与取消算力账本

某流式端点检测器在最终确认前 $\Delta_{\mathrm{eager}} = 180.0\ \mathrm{ms}$ 提前发射早期终结事件启动 LLM 投机预生成，已知 LLM 首 token 延迟 $T_{\mathrm{TTFT}} = 200.0\ \mathrm{ms}$，若用户继续说话需作废的投机预算为 $12$ token（常规单轮回复 $60$ token）。

请对照[第 10 章 §10.2.3 式 (10-6)](10_voice-agent-engineering.md#sec-10-2-3)，取 $\mathbb{E}[\Delta T_{\mathrm{save}}] = p_{\mathrm{hit}}\min(\Delta_{\mathrm{eager}}, T_{\mathrm{TTFT}})$ 与算力浪费比 $(1 - p_{\mathrm{hit}})\cdot (N_{\mathrm{spec}}/N_{\mathrm{turn}})$，分别核算命中率 $p_{\mathrm{hit}} = 0.78$ 与 $p_{\mathrm{hit}} = 0.50$ 时的期望延迟节省与额外算力浪费占比。

<details>
<summary>💡 提示</summary>

为什么节省上限要取 $\min(\Delta_{\mathrm{eager}}, T_{\mathrm{TTFT}})$？因为提前启动最多只能把 LLM 首词时间藏完，不可能省出比 $T_{\mathrm{TTFT}}$ 还多的等待！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **单次命中上限与单次作废比例**：可隐藏延迟上限 $\min(180.0, 200.0) = 180.0\ \mathrm{ms}$；单次误判作废占比 $r_{\mathrm{spec}} = 12 / 60 = 20.0\%$。

</details>

<details>
<summary>✅ 最终答案</summary>

1. **两档命中率核算**：
   - 当 $p_{\mathrm{hit}} = 0.78$ 时：期望节省延迟 $0.78 \times 180.0 = \mathbf{140.4\ \mathrm{ms}}$，期望算力浪费 $(1 - 0.78) \times 20.0\% = \mathbf{4.4\%}$；
   - 当 $p_{\mathrm{hit}} = 0.50$ 时：期望节省延迟 $0.50 \times 180.0 = \mathbf{90.0\ \mathrm{ms}}$，期望算力浪费 $(1 - 0.50) \times 20.0\% = \mathbf{10.0\%}$。
2. **工程启示与常见误区**：付出不到 `5%` 的额外推理算力即可换回超 `140 ms` 体感提速。常见误区是在 $\Delta_{\mathrm{eager}} > T_{\mathrm{TTFT}}$ 时忘了取 $\min$ 而虚报节省时长。

</details>

<a id="e09-05"></a>

#### E09-05：`[核心 · 纸笔+零 GPU 实验]` Lu 等人五态全双工 FSM 对比朴素二态 VAD 轨迹

在一条 $22$ 拍（$t = 0\dots 21$，每帧 `80 ms`）的综合对话轨迹上运行 `run_duplex_fsm_trace`，依次安排四类事件：用户 $320\ \mathrm{ms}$ 犹豫停顿（$p_{\mathrm{eot}} = 0.20$）、完整句交权（$p_{\mathrm{eot}} = 0.88$）、系统播报期间用户发出 $240\ \mathrm{ms}$ 轻声回馈（$p_{\mathrm{int}} = 0.18$），以及连续强打断（$p_{\mathrm{int}} = 0.85$，确认阈值 $K_{\mathrm{int}} = 2$ 帧）。对比式 (9-3)～(9-4) 五态机与朴素二态 VAD 的状态覆盖及出错次数。

<details>
<summary>💡 提示</summary>

把 `§9.1.3` 的计数器表遮住自己推一遍：重点观察 $c^{\mathrm{wait}}$ 在犹豫期怎么数、$c^{\mathrm{ov}}$ 与 $c^{\mathrm{int}}$ 在回馈期和强插期如何分化！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **五态机轨迹结果**：完整遍历 `IDLE`、`LISTEN`、`WAIT`、`SPEAK` 与 `DUAL` 全部 5 态，四类事件零失误：
   - 犹豫停顿（$t \in [5,8]$）：$c^{\mathrm{wait}}$ 增至 $4 < K_{\mathrm{wait}} = 8$，稳守 `WAIT` 达成 **`0` 次误抢话**；
   - 轻声回馈（$t \in [14,16]$）：$c^{\mathrm{ov}}$ 增至 $3 \le K_{\mathrm{bc}} = 6$ 且 $c^{\mathrm{int}} = 0$，经 `DUAL` 完成 **`1` 次回馈穿越续说**；
   - 连续强插（$t \in [19,21]$）：$t=20$ 处 $c^{\mathrm{int}} = 2 \ge K_{\mathrm{int}}$，触发 **`1` 次果断退让与回滚**。

</details>

<details>
<summary>✅ 最终答案</summary>

1. **朴素二态 VAD 故障**：缺少 `WAIT` 态导致在犹豫期出现 **`2` 帧误抢话**；缺少 `DUAL` 态导致在轻声回馈处触发 **`1` 次假打断骤停**。
2. **动手改参一问**：在 `DuplexFSMConfig` 中把 `bargein_confirm_frames` 从 `2` 降为 `1` 会有什么副作用？（答：响应快 `80 ms`，但单帧偶发噪声或爆破音更容易造成误中止。）

</details>

<a id="e09-06"></a>

#### E09-06：`[核心 · 纸笔手算]` 系统播报期四类重叠声学事件的联合判别

依据式 (9-5) $S_{\mathrm{barge}} = 0.40 f_{\mathrm{dur}}(D_{\mathrm{ov}}) + 0.25 f_{\mathrm{slope}}(g_{\mathrm{onset}}) + 0.35(1 - p_{\mathrm{lex\text{-}bc}})$，其中 $f_{\mathrm{dur}}(D) = \mathrm{clip}((D - 250)/350, 0, 1)$、$f_{\mathrm{slope}}(g) = \mathrm{clip}((g - 6)/14, 0, 1)$。

前置门限为谐波度 $< 0.35$ 判环境瞬态（保守分 `0.05`）、近场 SNR $< 3.0\ \mathrm{dB}$ 判远场旁白（保守分 `0.15`），打断阈值 `0.55`。对以下四类重叠事件手算得分、分类与动作：

1. 轻声短回馈：$D_{\mathrm{ov}} = 280\ \mathrm{ms}$、$g_{\mathrm{onset}} = 7.0\ \mathrm{dB}/100\mathrm{ms}$、$p_{\mathrm{lex\text{-}bc}} = 0.92$、$\mathrm{SNR} = 14.0\ \mathrm{dB}$、$\eta_{\mathrm{harm}} = 0.80$；
2. 强力真打断：$D_{\mathrm{ov}} = 520\ \mathrm{ms}$、$g_{\mathrm{onset}} = 18.0\ \mathrm{dB}/100\mathrm{ms}$、$p_{\mathrm{lex\text{-}bc}} = 0.05$、$\mathrm{SNR} = 16.0\ \mathrm{dB}$、$\eta_{\mathrm{harm}} = 0.82$；
3. 远场旁人插话：$D_{\mathrm{ov}} = 900\ \mathrm{ms}$、$\mathrm{SNR} = 1.2\ \mathrm{dB}$、$\eta_{\mathrm{harm}} = 0.72$；
4. 咳嗽拍桌噪声：$D_{\mathrm{ov}} = 190\ \mathrm{ms}$、$g_{\mathrm{onset}} = 22.0\ \mathrm{dB}/100\mathrm{ms}$、$\mathrm{SNR} = 15.0\ \mathrm{dB}$、$\eta_{\mathrm{harm}} = 0.18$。

<details>
<summary>💡 提示</summary>

先按顺序过两道硬门控（谐波度 $\to$ SNR），被拦截的直接返回保守分无需算加权和；通过门控后再把归一化值代入式 (9-5)。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **事件 1（轻声回馈）**：通过两门控；$f_{\mathrm{dur}} = 30/350 = 0.085714$，$f_{\mathrm{slope}} = 1/14 = 0.071429$，$1 - 0.92 = 0.08$；得 $S_{\mathrm{barge}} = 0.40(0.085714) + 0.25(0.071429) + 0.35(0.08) = \mathbf{0.0801} < 0.55$。
2. **事件 2（强力打断）**：通过两门控；$f_{\mathrm{dur}} = 270/350 = 0.771429$，$f_{\mathrm{slope}} = 12/14 = 0.857143$，$1 - 0.05 = 0.95$；得 $S_{\mathrm{barge}} = 0.40(0.771429) + 0.25(0.857143) + 0.35(0.95) = \mathbf{0.8554} \ge 0.55$。
3. **事件 3 & 4（前置门控拦截）**：事件 3 因 SNR $1.2 < 3.0\ \mathrm{dB}$ 判旁白（`0.15`）；事件 4 因谐波度 $0.18 < 0.35$ 判瞬态噪声（`0.05`）。

</details>

<details>
<summary>✅ 最终答案</summary>

| 重叠事件 | 触发机制与打断得分 $S_{\mathrm{barge}}$ | 分类标签 | 系统执行动作 |
|---|---|---|---|
| 轻声短回馈 | 通过门限，得分 $0.0801 < 0.55$ | 回馈词 | 保持双工续说 |
| 强力真打断 | 通过门限，得分 $0.8554 \ge 0.55$ | 真打断 | 退让并回滚上下文 |
| 远场旁人插话 | 信噪比 $1.2 < 3.0\ \mathrm{dB}$，得分 $0.15$ | 旁白干扰 | 忽略继续播报 |
| 咳嗽拍桌噪声 | 谐波度 $0.18 < 0.35$，得分 $0.05$ | 环境瞬态 | 忽略继续播报 |

1. **常见误区**：直接把咳嗽的陡峭起音斜率 `22.0` 代入公式会算出虚高打断分；先过谐波度物理门控正是低算力防误打断的关键。

</details>

<a id="e09-07"></a>

#### E09-07：`[实验 · 零 GPU 仿真]` 扬声器回声自打断环路与 NLMS AEC 救场

在 $16\ \mathrm{kHz}$、$1.60\ \mathrm{s}$ 的多径房间声学耦合模型（见[第 10 章 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3)，种子 `907`）上运行 `simulate_echo_self_interruption`：直达回声延迟 $18$ 样点、增益 $0.42$ 并叠加两条晚期反射；远端系统语音覆盖 $[0.05, 1.55]\ \mathrm{s}$，近端用户于 $1.05\ \mathrm{s}$ 发起真打断。

按[第 10 章 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3) 式 (10-12) 串联带 Geigel+近端能量双讲检测（DTD）冻结门控的 $48$ 抽头 NLMS 回声消除器（$\mu_{\mathrm{step}} = 0.60,\ \epsilon = 10^{-4}$），对比开启 AEC 前后在纯回声段 $[0.35, 1.00]\ \mathrm{s}$ 的虚假自打断帧数、ERLE 分贝值，以及真打断段的检出帧数（帧移 `20 ms`，VAD 门限 `0.60`）。

<details>
<summary>💡 提示</summary>

纯回声段里没有用户说话，理想情况下 AEC 应把麦克风里的远端漏声彻底抹平（ERLE 越高越好）；但到了 $1.05\ \mathrm{s}$ 用户真开口时，DTD 必须立刻冻结滤波器权重，否则 NLMS 会把用户人声当误差追着抵消！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **无 AEC 故障基线**：外放漏回麦克风的系统语音能量持续高于 VAD 门限，在纯回声段 $[0.35, 1.00]\ \mathrm{s}$ 触发多达 **`32` 帧虚假自打断**，系统刚开口就反复掐断自己。

</details>

<details>
<summary>✅ 最终答案</summary>

1. **开启 DTD-NLMS AEC 结果**：$48$ 抽头滤波器追踪到延迟 18 样点的直达径及两条反射径，稳态纯回声段取得 **`27.76 dB` ERLE**；虚假自打断帧数由 `32` 帧彻底清零至 **`0` 帧**，同时在 $[1.09, 1.42]\ \mathrm{s}$ 完整保留 **`15` 帧**近端真打断检出。
2. **工程启示与常见误区**：任何扬声器外放终端都必须在硬件同步边界部署 AEC，并配合试听 `ch11_08` vs `ch11_09` 切身体会 `30 dB` 级 ERLE 的差异。

</details>

<a id="e09-08"></a>

#### E09-08：`[核心 · 纸笔手算]` 快于实时合成的幻影上下文陷阱与实播截断回滚

某流式 TTS 以实时率 $\mathrm{RTF} = 0.15$ 合成一条含 $18$ 个英文词、总音频时长 $8{,}000.0\ \mathrm{ms}$ 的航班播报；其中前 $5$ 词 `"Your flight to Chicago departs"` 截止于 $1{,}980\ \mathrm{ms}$，第 $6$ 词中点位于 $2{,}090\ \mathrm{ms}$。用户在第 $2{,}000.0\ \mathrm{ms}$ 发起有效打断，播放器清空缓冲额外耗时 $80.0\ \mathrm{ms}$。以词中点不超过实播截断时刻为“用户已听见”判据，计算整段合成墙壁耗时、截断时刻 $t_{\mathrm{end}}$、已听词数、被裁除的未播幻影词数与防污染比例。

<details>
<summary>💡 提示</summary>

分清两把时钟：**合成墙壁时间** $T_{\mathrm{wall}} = T_{\mathrm{audio}} \times \mathrm{RTF}$ 决定后台什么时候算完，**播放时钟** $t_{\mathrm{end}} = t_{\mathrm{barge}} + t_{\mathrm{flush}}$ 才决定用户耳朵实际听到了第几个词！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **合成墙壁耗时**：$T_{\mathrm{wall}} = 8{,}000.0 \times 0.15 = \mathbf{1{,}200.0\ \mathrm{ms}}$——比用户 $2{,}000.0\ \mathrm{ms}$ 打断还早了 `800 ms`，整句早已写进发送队列。

</details>

<details>
<summary>✅ 最终答案</summary>

1. **实际播放截断时刻**：计入清队列耗时得 $t_{\mathrm{end}} = 2{,}000.0 + 80.0 = \mathbf{2{,}080.0\ \mathrm{ms}}$。
2. **逐词比对与防污染比例**：前 `5` 词全部 $\le 1{,}980\ \mathrm{ms} \le 2{,}080\ \mathrm{ms}$ 保留；第 `6` 词中点 $2{,}090 > 2{,}080\ \mathrm{ms}$，故自第 `6` 词起全部 `18 - 5 = 13` 词均为未听幻影词。执行实播截断回滚（详见[第 10 章 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2) 式 `(10-10)` 与本章式 (9-8)）共防止 $13 / 18 = \mathbf{72.22\%}$ 的对话历史污染。

</details>

<a id="e09-09"></a>

#### E09-09：`[热身 · 纸笔手算]` L0 ～ L3 全双工架构的端到端延迟地板账本

对比四套全双工系统架构的语音到语音（V2V）首响应延迟账本：

1. 典型 L0 级联流水线：帧采 $20 +$ 网络 $35 +$ 尾挂 $180 +$ ASR $140 +$ LLM $180 +$ 断句 $60 +$ TTS $120 +$ 播放 $50\ \mathrm{ms}$；
2. 投机优化 L0 级联：$20 + 25 + 90 + 60 + 95 + 30 + 65 + 40\ \mathrm{ms}$；
3. L1 冻结 LLM 边车分块：$80 + 120 + 110 + 60\ \mathrm{ms}$；
4. L2 原生锁步双流 Moshi：$f_r = 12.5\ \mathrm{Hz}$、声学偏移 $\Delta_a = 1$（式 (9-14)），假定额外系统开销为 $40.0\ \mathrm{ms}$。

求各架构延迟及 L2 相对典型 L0 的加速倍数。

<details>
<summary>💡 提示</summary>

前三项直接逐跳求和；第四项先由 $1{,}000 / 12.5 = 80\ \mathrm{ms}$ 算出单帧时长，再代入 $(1 + \Delta_a) / f_r$ 加上题设的 `40 ms` 系统开销。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **逐项求和核算**：
   - 典型 L0：$20 + 35 + 180 + 140 + 180 + 60 + 120 + 50 = \mathbf{785.0\ \mathrm{ms}}$；
   - 投机优化 L0：$20 + 25 + 90 + 60 + 95 + 30 + 65 + 40 = \mathbf{425.0\ \mathrm{ms}}$；
   - L1 边车分块：$80 + 120 + 110 + 60 = \mathbf{370.0\ \mathrm{ms}}$；
   - L2 Moshi 理论地板：$(1 + 1)/12.5 = \mathbf{160.0\ \mathrm{ms}}$，加上假定开销 `40.0 ms` 得预算值 **`200.0 ms`**。
2. **加速倍数**：$785.0 / 200.0 = \mathbf{3.925\times} \approx 3.93\times$。

</details>

<details>
<summary>✅ 最终答案</summary>

| 架构层级 | 典型延迟组成结果 | 相对人类 $200\ \mathrm{ms}$ 节拍 |
|---|---|---|
| 典型 L0 级联 | $785.0\ \mathrm{ms}$ | 明显卡顿，接近人类节拍 $4$ 倍 |
| 投机优化 L0 级联 | $425.0\ \mathrm{ms}$ | 可用但仍存在半秒级迟滞 |
| L1 边车分块 | $370.0\ \mathrm{ms}$ | 压缩跨模块搬运，保留主干能力 |
| L2 Moshi 双流 | 理论 $160.0\ \mathrm{ms}$ / 预算 $200.0\ \mathrm{ms}$ | 题设中 L0 与 L2 的预算之比为 $3.925\times$ |

1. **工程启示**。本例的差额包括模块间串行等待与固定尾挂。改变端点策略或网络条件后，需重新测量各项耗时。

</details>

<a id="e09-10"></a>

#### E09-10：`[实验 · 纸笔+零 GPU 仿真]` Moshi 12.5 Hz 双流 RQ-Transformer 偏移延迟与链式分解

在 Moshi（$f_r = 12.5\ \mathrm{Hz}$、每路 $Q = 8$ 码本、码本大小 $V_q = 2{,}048$）上，按式 (9-11)～(9-14) 完成三项检验：（1）纸笔计算声学偏移 $\Delta_a \in \{1, 2\}$ 时的理论算法延迟；（2）纸笔计算单路音频码率与全双工并发总流数；（3）运行 `chapter11_experiments.py`（种子 `910`，对应 `moshi_rq_step_probabilities`），核验时间主干文本对数概率与深度子网 8 码本对数概率之和是否精确等于联合对数似然。

<details>
<summary>💡 提示</summary>

每个码本有 $2{,}048 = 2^{11}$ 个条目即 `11 bit`；算总并发流数时别忘了算上**用户 8 路 + 系统 8 路 + 1 路内心独白文本**！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **理论算法延迟（代入式 (9-14)）**：单帧步长 $1{,}000 / 12.5 = 80.0\ \mathrm{ms}$；$\Delta_a = 1 \implies (1+1)\times 80.0 = \mathbf{160.0\ \mathrm{ms}}$；$\Delta_a = 2 \implies (1+2)\times 80.0 = \mathbf{240.0\ \mathrm{ms}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

1. **码率与并发流数**：单路码率 $12.5 \times 8 \times \log_2(2{,}048) = 12.5 \times 8 \times 11 = \mathbf{1{,}100\ \mathrm{bps}} = 1.1\ \mathrm{kbps}$；并发总流数为 $1 + 2 \times 8 = \mathbf{17}$ 路。
2. **零 GPU 链式分解核验**：时间主干采样文本对数概率 `-5.86064941`，深度子网 8 码本对数概率和 `-21.88616320`，两者之和 `-27.74681261` 与联合对数似然残差为精确 **`0.0`**。

</details>

<a id="e09-11"></a>

#### E09-11：`[挑战 ★ · 零 GPU 仿真]` PersonaPlex 永久 KV 钉住对比 FIFO 滑窗淘汰

在固定注意力窗口容量 $W = 64$、人设与音色提示长 $S_p = 16$、头维 $32$ 的长对话仿真（种子 `911`，推进至第 $239$ 帧，对应 `personaplex_kv_pinning_attention`）上，按式 (9-15)～(9-17) 在检查点 $t \in \{24, 63, 80, 239\}$ 对比传统 FIFO 滑窗与 PersonaPlex 永久 KV 钉住策略的提示注意力总质量 $\alpha_{\mathrm{prompt}}(t)$ 及输出相对人设锚点的余弦相似度。

<details>
<summary>💡 提示</summary>

找出临界点 $t = W - 1 = 63$：在此之前窗口还没满，两种策略保留的键/值索引集完全相同；一旦跨过 $t = 64$，FIFO 会把索引 `[0, 15]` 逐一推下悬崖！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **四检查点演化对照**：

| 检查点帧 $t$ | FIFO 提示注意力 | 钉住提示注意力 | FIFO 人设余弦 | 钉住人设余弦 |
|---|---|---|---|---|
| $24$（窗内） | $0.718616$ | $0.718616$ | $0.978935$ | $0.978935$ |
| $63$（临界） | $0.302610$ | $0.302610$ | $0.870378$ | $0.870378$ |
| $80$（越窗） | $0.000000$ | $0.323659$ | $-0.121553$ | $0.865233$ |
| $239$（长聊） | $0.000000$ | $0.271385$ | $0.014141$ | $0.877110$ |

</details>

<details>
<summary>✅ 最终答案</summary>

1. 第 64 步还剩 15 槽，第 79 步才全部逐出。钉住 16 槽后，第 80、239 步的音色余弦为 0.865233、0.877110。若钉住 56 槽，近期对话只剩 8 槽。

</details>

<a id="e09-12"></a>

#### E09-12：`[挑战 ★ · 零 GPU 仿真]` PersonaPlex 440 Hz 纯正弦用户哨兵的频谱分离度

在 $16\ \mathrm{kHz}$、时长 $0.32\ \mathrm{s}$ 下，运行 `personaplex_440hz_sentinel_separation`（种子 `912`）。比较三种合成输入，即 $440\ \mathrm{Hz}$ 纯正弦、标准差为 $0.003$ 的高斯底噪与基频为 $130\ \mathrm{Hz}$ 的谐波语音。按式 (9-18) 计算集中度 $C_{440}$ 和平坦度 $\mathrm{SF}$，再比较底噪与正弦的模拟抢话概率。

<details>
<summary>💡 提示</summary>

用功率谱计算平坦度。正弦的功率集中在少数频点，$\mathrm{SF}$ 很小，表中保留六位小数后显示为零。再用均方根幅度 $r$ 和集中度算门控分数 $z=1.8-4\min(r/0.15,1)-5.2C_{440}$，模拟抢话概率为 $1/(1+\exp(-z))$。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **三类信号频谱特征与门控结果**：

| 通道信号类型 | $440\ \mathrm{Hz}$ 集中度 $C_{440}$ | 维纳谱平坦度 $\mathrm{SF}$ | Prefill 期误抢话概率 |
|---|---|---|---|
| $440\ \mathrm{Hz}$ 纯正弦哨兵 | $0.999999$ | $0.000000$ | $0.000611$ |
| 模拟室内底噪 | $0.003730$ | $0.574560$ | $0.845765$ |
| 合成谐波语音 | $0.000272$ | $0.033996$ | — |

</details>

<details>
<summary>✅ 最终答案</summary>

1. **适用边界**。正弦幅度为 $0.5$，均方根幅度超过 $0.15$，代入得 $z\approx1.8-4-5.2=-7.4$，概率约为 `0.000611`。底噪对应 `0.845765`。两组的幅度和频谱同时变化，不能把差异全部归因于频率。实际助手的抢话率还需用真实对话测量。

</details>

<a id="e09-13"></a>

#### E09-13：`[核心 · 纸笔手算]` MiniCPM-o 4.5 Omni-Flow 1 Hz 主动 TDM token 与 KV 账本

按式 (9-19) 核算 MiniCPM-o 4.5 的 $1\ \mathrm{Hz}$ 主动时分复用（TDM）预算：每 $1.0\ \mathrm{s}$ 感知切片含 $64$ 视觉 token、$10$ 音频 token 与 $2$ 定界符，后接 $1$ 个门控 token；若门控为 `SPEAK`，主干追加 $5$ 个文本 token 并异步交由解耦 CosyVoice2 产生 $25\ \mathrm{Hz}$ FSQ 语音 token。计算 $6\ \mathrm{s}$ 门控序列 `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]` 下的总 KV token、FSQ token，以及 $50\%$ 说话占空比下的每分钟 KV 增速。

<details>
<summary>💡 提示</summary>

先算出单秒 `LISTEN` 切片和单秒 `SPEAK` 切片各自写入主干 KV 的 token 数；注意解耦语音头的 `25` 个 FSQ token **不写进 Qwen3-8B 主干 KV**！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **单片主干 KV 账本**：固定感知开销 $64 + 10 + 2 = 76$ token；`LISTEN` 切片写 $76 + 1 = \mathbf{77}$ token；`SPEAK` 切片写 $76 + 1 + 5 = \mathbf{82}$ token，并异步驱动语音头产出 `25` 个 FSQ token。

</details>

<details>
<summary>✅ 最终答案</summary>

1. **6 秒序列与每分钟增速**：序列含 `3` 个 `LISTEN` 与 `3` 个 `SPEAK`，故主干累计 KV 为 $3 \times 77 + 3 \times 82 = \mathbf{477}$ token，解耦语音头累计产出 $3 \times 25 = \mathbf{75}$ 个 FSQ token。在 `50%` 说话占空比下，每秒均值增速 $(77 + 82)/2 = 79.5$ token，折合每分钟 $79.5 \times 60 = \mathbf{4{,}770.0}$ token。

</details>

<a id="e09-14"></a>

#### E09-14：`[核心 · 纸笔手算]` SyncLLM 同步分块前瞻与广域网 RTT 无卡顿吸收界

设 SyncLLM 分块时长 $T_c = 200.0\ \mathrm{ms}$、服务端推理耗时 $T_{\mathrm{infer}} = 45.0\ \mathrm{ms}$，测试广域网往返时延 $\mathrm{RTT} \in \{40, 160, 310, 420\}\ \mathrm{ms}$。按式 (9-20) $\mathrm{RTT}_{\max} = 2(L_a T_c - T_{\mathrm{infer}})$ 分别计算前瞻块数 $L_a = 1$ 与 $L_a = 2$ 时的最大无卡顿 RTT 上界，以及在 $420\ \mathrm{ms}$ 跨洋网络下的播放欠载停顿时长。

<details>
<summary>💡 提示</summary>

单程网络时延是 $\mathrm{RTT}/2$！只要 $\mathrm{RTT}/2 + T_{\mathrm{infer}} > L_a T_c$，差值就是每次必现的播放欠载卡顿时长。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **$L_a = 1$（前瞻缓冲 $200.0\ \mathrm{ms}$）**：$\mathrm{RTT}_{\max} = 2 \times (200.0 - 45.0) = \mathbf{310.0\ \mathrm{ms}}$。在 $\mathrm{RTT} = 420.0\ \mathrm{ms}$ 下，单程加推理耗时 $420.0 / 2 + 45.0 = 255.0\ \mathrm{ms}$，超出缓冲 $255.0 - 200.0 = \mathbf{55.0\ \mathrm{ms}}$，造成明显欠载断音。

</details>

<details>
<summary>✅ 最终答案</summary>

1. **$L_a = 2$（前瞻缓冲 $400.0\ \mathrm{ms}$）**：$\mathrm{RTT}_{\max} = 2 \times (400.0 - 45.0) = \mathbf{710.0\ \mathrm{ms}}$，在 `420 ms` 跨洋网下 $255.0 < 400.0\ \mathrm{ms}$，欠载时长为 **`0.0 ms`**。

</details>

<a id="e09-15"></a>

#### E09-15：`[核心 · 纸笔+零 GPU 实验]` Freeze-Omni L1 零主干梯度状态头与 VoiceChat 并行工具减冷场

本题评估两项工程落地关键机制，对应函数 `freeze_omni_l1_gate` 与 `voicechat_parallel_tool_timeline`：

1. **零 GPU 实验**：将三组代表“用户仍在说”“用户刚说完”“用户插话打断”的四维分块隐状态送入 Freeze-Omni L1 三分类侧头，核验分类标签与冻结 LLM 主干的梯度范数。
2. **纸笔手算**：某全双工代理触发耗时 $T_{\mathrm{tool}} = 1{,}400.0\ \mathrm{ms}$ 的外部工具调用，TTS 首包延迟 $T_{\mathrm{TTFP}} = 180.0\ \mathrm{ms}$。对比串行阻塞等待与 NemotronLabs VoiceChat 并行插入 $T_{\mathrm{hold}} = 1{,}100.0\ \mathrm{ms}$ 自然垫话（式 (9-21)）的冷场总时长及削减比例。

<details>
<summary>💡 提示</summary>

本题假设工具与过渡语**在首包到达时同时启动**。用户只感受到播报首包前的 $T_{\mathrm{TTFP}}$，加上垫话说完后工具还没回来的那段“露出来的尾巴” $\max(0, T_{\mathrm{tool}} - T_{\mathrm{hold}})$！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **Freeze-Omni L1 侧头核验**：三段输入准确输出 `CONTINUE_LISTEN`、`START_SPEAK` 与 `STOP_SPEAK_BARGEIN`；因反向传播止步于侧头参数，冻结 LLM 主干梯度范数严格为 **`0.0`**，杜绝文本智商遗忘。
2. **VoiceChat 并行工具冷场核算**：
   - 串行阻塞冷场：$1{,}400.0 + 180.0 = \mathbf{1{,}580.0\ \mathrm{ms}}$；
   - 并行垫话冷场（代入式 (9-21)）：

$$
\Delta_{\mathrm{dead\text{-}air}}^{\mathrm{parallel}} = 180.0 + \max(0,\; 1{,}400.0 - 1{,}100.0) = \mathbf{480.0\ \mathrm{ms}}.
$$

</details>

<details>
<summary>✅ 最终答案</summary>

- 冷场净减 $1{,}580.0 - 480.0 = 1{,}100.0\ \mathrm{ms}$，削减比例 $1{,}100.0 / 1{,}580.0 = \mathbf{69.62\%}$。
3. **常见误区**：把垫话时长拉到大于工具耗时（如 $T_{\mathrm{hold}} = 1{,}600\ \mathrm{ms}$）后忘了加 $\max(0, \cdot)$ 而算出负数冷场；此时冷场锁在首包延迟 `180 ms`，多出的 `200 ms` 垫话会推迟工具结果播报。

</details>

<a id="e09-16"></a>

#### E09-16：`[核心 · 纸笔+零 GPU 实验]` Full-Duplex-Bench 指标核算与旗舰模型帕累托前沿审计

本题分两步演练全双工标准化评测（对应 `compute_fdb_metrics` 与 `jensen_shannon_divergence`）：

1. 对 $10$ 轮玩具评测记录核算 Full-Duplex-Bench 指标：停顿抢话 $2/10$、回馈抢话 $1/10$、模型与真人回馈直方图分别为 $P = (0.10, 0.35, 0.35, 0.15, 0.05)$ 与 $Q = (0.12, 0.38, 0.30, 0.14, 0.06)$、平滑接话 $9/10$（均延迟 $0.2022\ \mathrm{s}$）、打断退让 $10/10$（均延迟 $0.37\ \mathrm{s}$）及 v1.5 回馈续说 $9/10$，并核验同分布 JSD 为零。
2. 用图 49 中的 5 组数据（PersonaPlex 取实验版），以“停顿接管率（越低越好）”与“平滑切换延迟（越低越好）”提取非支配帕累托前沿：Moshi-7B（$0.985, 0.265\ \mathrm{s}$）、Freeze-Omni（$0.642, 0.953\ \mathrm{s}$）、Gemini-Live-v1（$0.255, 1.301\ \mathrm{s}$）、PersonaPlex-7B（$0.584, 0.070\ \mathrm{s}$）与 NemotronLabs-VoiceChat-11B（$0.153, 0.448\ \mathrm{s}$）。

<details>
<summary>💡 提示</summary>

判断模型 A 是否**支配**模型 B：在两项“越低越好”指标上，只要 A 同时不差于 B 且至少一项严格更小，B 就可以从帕累托前沿划掉！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **玩具评测集指标**：$\mathrm{Pause\ TOR} = 2/10 = 0.20$、$\mathrm{BC\ TOR} = 1/10 = 0.10$、$\mathrm{BC\ JSD} = \mathbf{0.0029}$（以 2 为底对数计，上界为 1，同分布校验精确为 `0.0`）、$\mathrm{Smooth\ Turn\ TOR} = 0.90$（均延迟 `0.2022 s`）、$\mathrm{Interruption\ TOR} = 1.00$（均延迟 `0.3700 s`）、v1.5 回馈续说率 `90.0%`。

</details>

<details>
<summary>✅ 最终答案</summary>

1. **帕累托前沿逐对排查**：
   - `PersonaPlex-7B`（`0.584, 0.070`）两项均严格优于 `Moshi-7B`（`0.985, 0.265`）与 `Freeze-Omni`（`0.642, 0.953`） $\to$ 淘汰 Moshi 与 Freeze-Omni；
   - `NemotronLabs-VoiceChat-11B`（`0.153, 0.448`）两项均严格优于 `Freeze-Omni` 与 `Gemini-Live-v1`（`0.255, 1.301`） $\to$ 淘汰 Gemini Live v1；
   - 仅存 **`PersonaPlex-7B`** 与 **`NemotronLabs-VoiceChat-11B`** 互不支配，构成唯一帕累托前沿（对应图 49(a) 绿色虚线）。

</details>

<a id="e09-17"></a>

#### E09-17：`[挑战 ★ · 纸笔+零 GPU 仿真]` 四态连续时间马尔可夫链（CTMC）轮次风险率演化

对四态联合发声空间（`0` 互静、`1` 仅用户、`2` 仅系统、`3` 双重叠）给定式 (9-22) 生成元矩阵 $\mathbf{Q}$：各态离开率依次为 $4.5, 2.0, 2.2, 5.0\ \mathrm{s}^{-1}$，其中互静转向系统接话速率 $3.0\ \mathrm{s}^{-1}$，重叠转向用户打断获胜速率 $2.8\ \mathrm{s}^{-1}$。

从互静初态 $\mathbf{p}(0) = (1, 0, 0, 0)$ 出发，按式 (9-23)～(9-24) 纸笔计算各态期望驻留时长与两项竞争风险概率，再运行 `ctmc_turn_hazard_evolution` 核验 $t \in \{0.10, 0.20, 0.50, 2.00\}\ \mathrm{s}$ 的瞬态分布、概率守恒误差与柯尔莫哥洛夫前向 ODE 残差。

<details>
<summary>💡 提示</summary>

期望驻留时长等于对角离开率绝对值的倒数 $1 / (-Q_{ii})$；竞争风险首跳概率等于“那条出边速率 ÷ 该态总离开速率”；矩阵指数可用一阶近似 $\mathbf{p}(0)(\mathbf{I} + t\mathbf{Q})$ 在 $t = 0.1\ \mathrm{s}$ 心算校对方向！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **纸笔手算驻留时长与竞争风险**：
   - 期望驻留时长：$\mathbb{E}[T_0] = 1/4.5 = \mathbf{0.222222\ \mathrm{s}}$、$\mathbb{E}[T_1] = 1/2.0 = \mathbf{0.500000\ \mathrm{s}}$、$\mathbb{E}[T_2] = 1/2.2 = \mathbf{0.454545\ \mathrm{s}}$、$\mathbb{E}[T_3] = 1/5.0 = \mathbf{0.200000\ \mathrm{s}}$；
   - 首跳竞争风险：互静由系统率先接话 $3.0 / 4.5 = \mathbf{0.666667}$；双重叠由用户打断获胜 $2.8 / 5.0 = \mathbf{0.560000}$。 另算 100 ms 内首次跳到仅系统态的概率 0.241581，和下表时点占用 0.218172 对照。
2. **矩阵指数演化（零 GPU 缩放平方法）**：对生成元 $\mathbf{Q}$ 用缩放平方法计算 $\mathbf{P}(t)=\exp(t\mathbf{Q})$，由 $\mathbf{p}(t)=\mathbf{p}(0)\mathbf{P}(t)$ 得到下节四个演化时刻的态占用分布。

</details>

<details>
<summary>✅ 最终答案</summary>

| 演化时刻 $t$ | 互静 $(0,0)$ | 仅用户 $(1,0)$ | 仅系统 $(0,1)$ | 双重叠 $(1,1)$ |
|---|---|---|---|---|
| $0.10\ \mathrm{s}$ | $0.660697$ | $0.110862$ | $0.218172$ | $0.010270$ |
| $0.20\ \mathrm{s}$ | $0.472378$ | $0.171111$ | $0.327806$ | $0.028706$ |
| $0.50\ \mathrm{s}$ | $0.273903$ | $0.241990$ | $0.414568$ | $0.069540$ |
| $2.00\ \mathrm{s}$ | $0.229548$ | $0.290836$ | $0.393325$ | $0.086290$ |

1. **数值精度与常见误区**：全程概率守恒最大误差 $3.77\times 10^{-15}$，中心差分核验 ODE 残差 $1.45\times 10^{-9}$。常见误区是对矩阵指数逐元素取 $e^{t Q_{ij}}$——必须用矩阵幂级数 $\sum \frac{t^m}{m!} \mathbf{Q}^m$ 才能保证每行之和严格等于 `1`。

</details>

<a id="e09-18"></a>

#### E09-18：`[挑战 ★ · 零 GPU 仿真+合规审计]` VAP 256 态投影边际守恒与全双工商用许可合规筛查

本题连接高阶轮次投影建模与工程合规选型（对应 `vap_projection_probabilities` 与表 §9.5.2）：

1. **零 GPU 仿真**：在覆盖未来 $2.0\ \mathrm{s}$（分箱 `0.2, 0.4, 0.6, 0.8 s`）的 $256$ 态双人发声投影空间上，分别输入 TRP 交权对数几率（$1.1 S_{\mathrm{sys}} - 1.2 S_{\mathrm{usr}}$）与句中保持对数几率（$1.2 S_{\mathrm{usr}} - 1.1 S_{\mathrm{sys}}$），按式 (9-25) 验证交权概率 $P_{\mathrm{shift}}$、保持概率 $P_{\mathrm{hold}}$ 及全空间概率守恒。 此处两项 $S$ 分别为双方活跃窗数。计算 logits 后再按活跃时长分类。
2. **合规审计**：从 6 项主流组件中筛选同时满足“OSI 洁净开源许可”且“无厂商平台锁死”的可独立商用组合：Silero-VAD（MIT）、TEN-VAD（含竞业限制条款）、LiveKit-Turn-Detector（仅限 LiveKit 平台）、Smart-Turn-v3（BSD-2-Clause）、PersonaPlex-7B（MIT + NVIDIA 开放模型）与 MiniCPM-o-4.5（Apache-2.0）。

<details>
<summary>💡 提示</summary>

256 个状态按“系统加权活跃 > 用户”、“用户 > 系统”、“平局”严格三分互斥穷尽，因此三者之和必为 `1.0`；许可筛查要同时过“无竞业限制”与“无框架绑定”两关！

</details>

<details>
<summary>🔑 关键一步</summary>

1. **VAP 256 态投影核验**：三类互斥划分的概率和守恒为精确 **`1.000000`**。在 TRP 场景下 $P_{\mathrm{shift}} = \mathbf{0.907412}$、$P_{\mathrm{hold}} = 0.057039$（平局占 `0.035549`）；在句中保持场景下呈现严格镜像对称，$P_{\mathrm{shift}} = 0.057039$、$P_{\mathrm{hold}} = \mathbf{0.907412}$（呼应图 150(b) 两组镜像热图）。

</details>

<details>
<summary>✅ 最终答案</summary>

1. **四层商用许可筛查**：剔除带非 OSI 反竞业条款的 `TEN-VAD` 与绑定单一框架的 `LiveKit-Turn-Detector` 后，筛出 4 项无锁死洁净商用组件：**`Silero-VAD`**、**`Smart-Turn-v3`**、**`PersonaPlex-7B`** 与 **`MiniCPM-o-4.5`**。

</details>

> **下一章阅读导航**：掌握本章的人类 TRP 轮次规律、五态全双工状态机与打断物理预算后，下一章将直接进入 **[第 10 章：端到端 Voice Agent 系统工程与成本经济学](10_voice-agent-engineering.md)**，落地 WebRTC/SIP 抗丢包传输、客户端 AEC3、按已播毫秒精确回滚会话历史与每分钟成本账本（若想查看如何用在线强化学习精细校准插话退让，也可按需查阅 [第 13 章 §13.3.1 DuplexPO](13_audio-reinforcement-learning.md#sec-13-3-1)）。

---

## 延伸阅读与核心文献

1. Sacks, H., Schegloff, E. A., & Jefferson, G. (1974). *A Simplest Systematics for the Organization of Turn-Taking for Conversation*. *Language*, 50(4), 696–735.
2. Stivers, T., Enfield, N. J., Brown, P., et al. (2009). *Universals and Cultural Variation in Turn-Taking in Conversation*. *PNAS*, 106(26), 10587–10592.
3. Levinson, S. C. (2016). *Turn-Taking in Human Communication — Origins and Implications for Language Processing*. *Trends in Cognitive Sciences*, 20(1), 6–14.
4. Westhausen, N. L., & Meyer, B. T. (2020). *Dual-Signal Transformation LSTM Network for Real-Time Noise Suppression* (DTLN, `arXiv:2005.07551`); *Acoustic Echo Cancellation with the Dual-Signal Transformation LSTM Network* (DTLN-aec, `arXiv:2010.14337`).
5. Ekstedt, E., & Skantze, G. (2020). *TurnGPT: A Transformer-Based Language Model for Predicting Turn-Taking in Spoken Dialog*. Findings of EMNLP 2020, `arXiv:2010.10874`.
6. Schröter, H., Escalante-B., A. N., Rosenkranz, T., & Maier, A. (2021–2023). *DeepFilterNet* (`arXiv:2110.05588`); *DeepFilterNet2* (`arXiv:2205.05474`); *DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement* (DeepFilterNet3, `arXiv:2305.08227`).
7. Ekstedt, E., & Skantze, G. (2022). *Voice Activity Projection: Self-Supervised Learning of Turn-Taking Events* (VAP). Interspeech 2022, `arXiv:2205.09812`.
8. Nguyen, T. A., Kharitonov, E., Copet, J., et al. (2023). *Generative Spoken Dialogue Language Modeling* (dGSLM). *TACL* 2023, `arXiv:2203.16502`.
9. Ma, Z., Song, Y., Du, C., et al. (2024). *Language Model Can Listen While Speaking* (LSLM). `arXiv:2408.02622`.
10. Veluri, B., Peloquin, B., Yu, B., Gong, H., & Gollakota, S. (2024). *Beyond Turn-Based Interfaces: Synchronous LLMs as Full-Duplex Dialogue Agents* (SyncLLM). EMNLP 2024, `arXiv:2409.15594`.
11. Défossez, A., Mazaré, L., Orsini, M., et al. (2024). *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue*. Kyutai, `arXiv:2410.00037`.
12. Xie, Z., & Wu, C. (2024). *Mini-Omni2: Towards Open-source GPT-4o with Vision, Speech and Duplex Capabilities*. `arXiv:2410.11190`.
13. Zhang, Q., Cheng, L., Deng, C., et al. (2024). *OmniFlatten: An End-to-End GPT Model for Seamless Voice Conversation*. `arXiv:2410.17799`.
14. Wang, X., Li, Y., Fu, C., et al. (2024). *Freeze-Omni: A Smart and Low Latency Speech-to-Speech Dialogue Model with Frozen LLM*. `arXiv:2411.00774`.
15. Fu, C., Lin, H., Wang, X., et al. (2025). *VITA-1.5: Towards GPT-4o Level Real-Time Vision and Speech Interaction*. `arXiv:2501.01957`.
16. Labiausse, T., Mazaré, L., Grave, E., et al. (2025). *High-Fidelity Simultaneous Speech-To-Speech Translation* (Hibiki). Kyutai, `arXiv:2502.03382`.
17. Lu, X., Xu, W., Wang, H., et al. (2025). *DuplexMamba: Enhancing Real-time Speech Conversations with Duplex and Streaming Capabilities*. `arXiv:2502.11123`.
18. Liao, B., Xu, Y., Ou, J., et al. (2025). *FlexDuo: A Pluggable System for Enabling Full-Duplex Capabilities in Speech Dialogue Systems*. `arXiv:2502.13472`.
19. Li, M., Held, W. B., Ryan, M. J., et al. (2025). *Mind the Gap! Static and Interactive Evaluations of Large Audio Models*. ACL 2025, `arXiv:2502.15919`.
20. Arora, S., Lu, Z., Chiu, C.-C., et al. (2025). *Talking Turns: Benchmarking Audio Foundation Models on Turn-Taking Dynamics*. `arXiv:2503.01174`.
21. Lin, G.-T., Lian, J., Li, T., et al. (2025–2026). *Full-Duplex-Bench* (`arXiv:2503.04721`); *Full-Duplex-Bench v1.5* (`arXiv:2507.23159`); *Full-Duplex-Bench-v2* (ACL 2026, `arXiv:2510.07838`); *Full-Duplex-Bench-v3* (`arXiv:2604.04847`).
22. Royer, A., Böhle, M., de Marmiesse, G., et al. (Kyutai) (2025). *Vision-Speech Models: Teaching Speech Models to Converse about Images* (MoshiVis). `arXiv:2503.15633`.
23. Shi, Y., et al. (2025). *Voila: Voice-Language Foundation Models for Real-Time Autonomous Interaction and Voice Roleplay*. `arXiv:2505.02707`.
24. Yu, W., Wang, S., Yang, X., et al. (2024). *SALMONN-omni: A Codec-free LLM for Full-duplex Speech Understanding and Generation* (`arXiv:2411.18138`); Yu, W., Wang, S., Yang, X., et al. (2025). *SALMONN-omni: A Standalone Speech LLM without Codec Injection for Full-duplex Conversation*. NeurIPS 2025, `arXiv:2505.17060`.
25. Zhang, S., Guo, S., Fang, Q., et al. (2025). *Stream-Omni: Simultaneous Multimodal Interactions with Large Language-Vision-Speech Model*. `arXiv:2506.13642`.
26. Agrawal, V., Akinyemi, A., Alvero, K., et al. (Meta) (2025). *Seamless Interaction: Dyadic Audiovisual Motion Modeling and Large-Scale Dataset*. `arXiv:2506.22554`.
27. Tongyi Fun Team, Chen, Q., Cheng, L., et al. (2025). *Fun-Audio-Chat Technical Report*. `arXiv:2512.20156`.
28. Roy, R., Raiman, J., Lee, S.-g., et al. (NVIDIA) (2026). *PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models*. `arXiv:2602.06053`.
29. Cui, J., Xu, B., Wang, C., et al. (OpenBMB) (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
30. Wang, C., Xue, H., Li, G., et al. (2026). *Full-Duplex Interaction in Spoken Dialogue Systems: A Comprehensive Study from the ICASSP 2026 HumDial Challenge* (`arXiv:2604.21406`); He, R. Y., Cao, B., Xu, C., et al. (2026). *ConversationalVoice: Full-Duplex Speech Data from Real Conversations through Source-Faithful Reconstruction and Conversation-Grounded Expansion* (`arXiv:2609.08147`).
31. Zhang, H., Chen, J., Wu, D., et al. (2026). *DuplexSLA: A Full-Duplex Spoken Language Model with Synchronized Speech, Language, and Action*. `arXiv:2605.20755`.
32. Lu, J., Wang, Y., Luo, J., et al. (2026). *A Survey of Full-Duplex Spoken Dialogue Systems: Architectural Hierarchy, Interaction Ontology, and Decision State Machine* (EMNLP 2026 Main: *Speaking While Listening: A Survey and Empirical Audit of Full-Duplex Spoken Dialogue Systems*). `arXiv:2606.19453`.
33. Li, Y., Wu, D., Lin, G.-T., et al. (2026). *Decoupling Conversational Dynamics in Full-Duplex Spoken Models through Reinforcement Learning* (DuplexPO). `arXiv:2607.07148`.
34. Pan, T., Zhang, Q., Deng, C., et al. (2026). *Enabling Proactive Spoken Turns via a Generalized Style-Aware Full-Duplex Framework* (WildTurn). `arXiv:2608.28630`.
35. Zhou, X., Ao, J., Liu, X., et al. (2026). *What Did I Just Say? Self-Listening for Full-Duplex Speech Models*. `arXiv:2609.05592`.
36. Lin, B., Zhao, B., Zhang, B., et al. (StepFun) (2026). *StepAudio 3 Realtime Technical Report*. `arXiv:2609.14005`.
37. Balam, J., Bartley, T., Casanova, E., et al. (NVIDIA NemotronLabs) (2026). *NemotronLabs VoiceChat: An Open Full-duplex Speech-to-Speech Model with Tool Calling Capabilities*. `arXiv:2609.21967`.
38. Zhou, Z., Shang, Y., Wang, Z., et al. (2026). *AdaptDuplex: From Static to Adaptive Full-Duplex Spoken Dialogue*. `arXiv:2609.29217`.
39. Bian, Y., Zhang, Y., Wang, Y., et al. (2026). *Decode Before You Hear: Speculative Listening for Chunk-Interleaved Full-Duplex Speech Language Models*. `arXiv:2611.06982`.
