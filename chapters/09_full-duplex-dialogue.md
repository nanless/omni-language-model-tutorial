# 第 9 章 全双工对话、轮次预测与自然打断

🌐 **简体中文** ｜ [English](../chapters_en/09_full-duplex-dialogue.md)

前两大部分已经完整打通了语音与音频的基础表征（第 1～4 章）以及识别、合成、理解推理与生成分离等单轮核心任务（第 5～8 章）。从本章起进入第三部分——**实时对话、训练与生产工程**，首先直面人机口语交互中最具挑战性的核心命题：**如何让模型像真人一样一边听、一边说，在 200 毫秒级节拍内完成轮次交替、回馈附和与自然打断**。

把单轮“听懂再回答”的流水线搬到电话或面对面通话里，用户立刻会察觉到一种难以忍受的“对讲机僵硬感”。说话停顿半秒思考便被模型抢话打断，随口应一声“嗯”就让播报戛然而止，抑或扬声器漏出的回声让模型反复打断自己，这些失效全都源于**把口语对话误当作“带音频外壳的回合制文本聊天”**。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 2b（Gate 2b）**，默认读者已掌握第 3 章的神经编解码器（如 Mimi `12.5 Hz` 流式码本）与第 4 章的多流自回归主干。正文采用双轨编排：**核心主干**剖析人类轮次动力学、L0～L3 架构分层、五态状态机、声学 VAD 与语义 EOT，以及 Moshi、PersonaPlex-7B、MiniCPM-o 4.5 等旗舰全双工模型；首遍阅读可跳过标有 `[★★ 进阶选读]` 的 `§9.3.3` 与 `§9.4` 高阶推导。本章全部纯 NumPy 零 GPU 算法核位于 [`duplex_state_machine.py`](../codes/chapters/ch09/core/duplex_state_machine.py) 与 [`vad_eot_hangover.py`](../codes/chapters/ch09/core/vad_eot_hangover.py)，18 道练习入口为 [`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py)，并配套 10 段双声道立体声试听（[`generate_ch09_audio.py`](../codes/chapters/ch09/examples/generate_ch09_audio.py)）与零安装浏览器实验室 [Lab 4 · 全双工打断与 V2V 延迟瀑布实验室](../assets/readme/lab/lab04_duplex_latency_bargein.html)。

> **最小操作指标盒 #4（全双工轮次交互评测口径，完整协议与榜单拆解见第 13 章）**
> - **停顿接管率** $\mathrm{Pause\ TOR}\ (\downarrow)$：用户在句中自然停顿或犹豫思考时，系统误判发言结束并抢占话语权的比例（越低表示越克制，典型划分含合成停顿与 CANDOR 真人对话，`→ 第 13 章`）。
> - **回馈词指标** $\mathrm{BC\ TOR}\ (\downarrow)$ / $\mathrm{BC\ Freq}\ (\uparrow)$ / $\mathrm{BC\ JSD}\ (\downarrow)$ / **回馈恢复率** $\mathrm{BC\ Resumption}\ (\uparrow)$：分别衡量系统把用户“嗯/对”误作抢话的比例、系统主动发出自然附和词的频率、相对真人回馈时序分布的 Jensen–Shannon 散度，以及 Full-Duplex-Bench v1.5 中系统跨过用户回馈词流畅续说的比例（`→ 第 13 章`）。
> - **平滑轮次指标** $\mathrm{Smooth\ Turn\ TOR}\ (\uparrow)$ 与 **轮次切换延迟** $\Delta_{\mathrm{turn}}\ (\downarrow)$：用户真正说完后系统成功接话的比例，以及从用户末音素结束到系统首音素发出的等待时长（秒或毫秒，`→ 第 13 章`）。
> - **打断管理指标** $\mathrm{Interruption\ TOR}\ (\uparrow)$、**打断后延迟** $\Delta_{\mathrm{int}}\ (\downarrow)$ 与 **语义连贯分**（$0$～$5$，$\uparrow$）：用户真插话时系统果断退让的比例、退让后重新回应新意图的耗时，以及打断后回复的语义贴合度（`→ 第 13 章`）。
> - **评测红线提醒**：*Mind the Gap!*（`arXiv:2502.15919`）实证静态离线 WER 与 MOS 与实时人机交互偏好相关性极弱；全双工评测必须锁定同步双声道时钟与同条件基线，不可用离线音频问答分替代在线轮次指标（`→ 第 13 章`）。

---

<a name="sec-9-1"></a>

## 9.1 人类对话轮次动力学与全双工架构分层

工程界在 2024～2026 年间反复发现：单纯压缩 ASR、LLM 与 TTS 的单点推理延迟，并不能自动换来自然的人机对话体验。要设计合格的全双工语音模型，必须先从会话分析学与心理语言学的定量规律出发，弄清楚真人如何在极短间隙内实现既少冷场、又少碰撞的精密配合。

<a name="sec-9-1-1"></a>

### 9.1.1 人类 TRP 轮次切换规律与 200 ms 认知悖论

Sacks、Schegloff 与 Jefferson（1974）奠定了**会话分析（Conversation Analysis, CA）**的理论基石。人类对话不是由中央调度器分配的令牌环，而是由双方在局部实时协商维持的**轮次构造单元（Turn-Constructional Unit, TCU）**序列。每个 TCU 的潜在结尾构成一个**转换相关位置（Transition-Relevance Place, TRP）**——即话语权合法交接的窗口。

听话者并非只靠“静音变长”来判断 TRP，而是同步融合三条并行线索流：

1. **句法完整度（Syntactic completeness）**：当前从句或句子是否抵达语法闭合点。例如说到“我想把航班改到，嗯……”时，介词短语悬而未决，即使停顿 $500\ \mathrm{ms}$ 也不构成 TRP。
2. **韵律线索（Prosodic cues）**：陈述句或问句结尾的典型基频落调或边界升调、句末音节拉长（final-syllable lengthening）、能量自然衰减，以及发声末期的轻微嘎裂声（creaky voice）；反之，句中思考停顿往往伴随平直拖长的音高轮廓。
3. **语用与行为完整度（Pragmatic completeness）**：当前社交行为（提问、请求、应答或指令）在上下文中是否已经交代清楚。

Stivers 等人（2009，*PNAS*）对全球 10 种类型迥异的自然语言进行了大规模跨语言实测，揭示出一项惊人的人类普遍规律：不同语种之间的平均轮次切换间隔略有文化差异，但所有语言的**众数间隔（modal inter-turn offset）都高度集中在约 $200\ \mathrm{ms}$ 附近**，同时在 $0\ \mathrm{ms}$ 左侧伴随约 $10\%$～$15\%$ 的轻微无间隙衔接（latch）与短暂重叠。

这一实测数字直接引出了心理语言学家 Levinson（2016）著名的 **200 ms 认知悖论**。脑电与行为实验一致表明，人类大脑从构思语义、检索词汇、编排音系到驱动构音器官发出第一个词，仅**响应规划与启动耗时 $T_{\mathrm{plan}}$ 就超过 $600\ \mathrm{ms}$**。若听话者老实等到对方完全闭嘴后再开始想回答，轮次间隔下限将满足：

$$\Delta_{\mathrm{reactive}} \ge T_{\mathrm{plan}} + T_{\mathrm{init}} \approx 600\ \mathrm{ms} \gg \Delta_{\mathrm{TRP}} \approx 200\ \mathrm{ms} \tag{9-1}$$

因此，人类实现 $200\ \mathrm{ms}$ 极速接话的唯一物理解释是**前瞻式预测规划（Anticipatory Processing）**：听话者在对方尚未讲完时，一边听取尾音、一边提前预判即将到来的 TRP 时刻，并至少提前 $T_{\mathrm{lead}}$ 毫秒在后台启动回复规划：

$$T_{\mathrm{lead}} = T_{\mathrm{plan}} + T_{\mathrm{init}} - \Delta_{\mathrm{TRP}} \tag{9-2}$$

代入典型值 $T_{\mathrm{plan}} = 600\ \mathrm{ms}$、$T_{\mathrm{init}} = 0\ \mathrm{ms}$ 与 $\Delta_{\mathrm{TRP}} = 200\ \mathrm{ms}$，可以算出人类必须至少提前 $T_{\mathrm{lead}} = 400\ \mathrm{ms}$（占规划耗时的 $66.67\%$）启动并发准备。

在零 GPU 实验 `E09-01` 中，我们以 $N = 2{,}000$ 轮跨语言混合分布复现了 Stivers 型间隔直方图：众数位于 `212.5 ms`、中位数为 `190.5 ms`、`0～400 ms` 区间占比达 `77.0%`，而负值重叠（`< 0 ms`）占 `12.95%`。

![图45 人类跨语言轮次转换间隔（TRP）分布与 600 ms 预规划认知悖论](../figures/fig45_ch09_trp_human_gap_hist.png)

观察 **图 45** 可以直观理解为什么传统“先听完 $\to$ 静默等待 $\to$ 再思考 $\to$ 再发声”的串行管线天生发木：它把本应与用户尾音**并行重叠**的 $400\ \mathrm{ms}$ 预规划期，生生变成了暴露在空气里的串行死寂。当端到端响应间隔跨过 $1{,}000$～$1{,}200\ \mathrm{ms}$ 心理阈值时，人类会本能怀疑掉线并重复试探“喂？你在听吗？”，随即与姗姗来迟的模型语音迎头相撞，引发灾难性双讲碰撞。

<a name="sec-9-1-2"></a>

### 9.1.2 交互演进四阶段与 Lu 等人 L0～L3 全双工架构分层

纵观 2020～2026 年的语音交互系统，行业先后跨越了四种逐步逼近人类对话机制的交互形态：

| 交互形态 | 听说并发机制 | 轮次边界判定 | 核心能力与典型失效模式 |
|---|---|---|---|
| **1. 半双工按住说话（PTT）** | 严格互斥（对讲机模式） | 显式按钮按下/松开 | 零误打断、无回声环路，但操作摩擦大，无法解放双手 |
| **2. 静音端点回合制（Half-Duplex VAD）** | 严格半双工（播报期屏蔽麦克风） | 固定声学静音计时（$500$～$1{,}000\ \mathrm{ms}$） | 无法中途打断冗长播报；短阈值必剪碎思考停顿，长阈值必留尴尬冷场 |
| **3. 可打断流式交互（Barge-In Streaming）** | 非对称双工（播报期监听打断，触发后中止） | 流式 VAD + 语义/韵律 EOT + 播报清队列 | 支持用户插话，V2V 压至 $350$～$800\ \mathrm{ms}$；仍难自然处理持续重叠、附和回馈词与强回声 |
| **4. 原生全双工（Native Full-Duplex）** | 对称双向并发流（边听边说共享时钟） | 神经双流时间对齐 / 五态机 / 主动 TDM 门控 | 原生支持重叠发言、双向回馈词、犹豫保持与 $<300\ \mathrm{ms}$ 丝滑接话，但训练数据稀缺且工具调用难度高 |

由于工业界常把“支持 VAD 打断的级联系统”与“原生双流神经网络”一并笼统称为“全双工”，Lu 等人（2026 年 6 月，*Speaking While Listening*，`arXiv:2606.19453`）提出了业内首个形式化三维分类框架，将全双工对话系统清晰拆解为三个正交维度：

1. **L0～L3 架构层级（Architectural Hierarchy）**：定位“何时说、何时停”的双工决策到底落在软件栈的哪一层。
   - **L0（外置工程控制层）**：语言模型本身保持纯半双工，全双工体验完全由外挂 VAD、EOT 分类器、回声消除与流式管道清队列拼接而成（如经典 LiveKit / Pipecat 级联智能体）。优点是可观测性强、合规护栏确定，缺点是声学副语言丢失且跨模块跳数多。
   - **L1（隐状态边车预测层）**：冻结或轻调 LLM 主干，在流式音频分块隐状态上挂载专用双工状态预测头，代表为 **Freeze-Omni**（`2411.00774`）与可插拔模块 **FlexDuo**（`2502.13472`）。它既保留冻结大模型的文本智商，又把轮次决策推进到模型内部表征层。
   - **L2（词元级同步双流层）**：用户音频流 $\mathbf{c}^{(\mathrm{usr})}_t$ 与系统流 $(\mathbf{c}^{(\mathrm{sys})}_t, W_t)$ 在同一离散时间时钟 $t$ 上同步输入并自回归联合建模，无需外置 VAD。代表架构包括 **Moshi**（`2410.00037`）、**PersonaPlex-7B**（`2602.06053`）、**SyncLLM**（`2409.15594`）、**OmniFlatten**（`2410.17799`）与 1 Hz 时分复用 **MiniCPM-o 4.5**（`2604.27393`）。
   - **L3（连续共享对话潜状态层）**：绕开离散词元切块与显式状态标签，在连续潜空间中以耦合动力学同时演化双方的声学与意图轨迹。例如 **SALMONN-omni**（`2505.17060`）的无编解码连续流框架已迈出关键一步，而更广义的连续潜状态对话截至 2026 年底仍属开放研究前沿。
2. **$T \times I \times R$ 交互本体论（Interaction Ontology）**：把每一次交互事件唯一映射为三维元组——**时序关系 $T$**（间隙 gap、无隙衔接 latch、重叠 overlap）、**用户意图 $I$**（抢占话语权、非打断回馈、旁白侧谈、环境杂音）与**系统响应 $R$**（退让交权、流畅续说、发出回馈词、话语修复）。
3. **五态决策状态机（5-State Decision FSM）**：彻底取代粗糙的 `LISTEN / SPEAK` 二态切换，显式引入 **`IDLE`（静默空闲）**、**`LISTEN`（倾听用户）**、**`WAIT`（犹豫等待）**、**`SPEAK`（系统独白）** 与 **`DUAL`（双讲重叠）** 五个状态。

![图116 全双工 L0～L3 架构层级与控制面归属对比](../figures/fig116_concept_l0_l3_duplex_levels.png)

观察 **图 116** 可以清晰看到 L0 到 L3 的本质迁移方向：控制面不断从外围管线向神经网络内部下沉。每下沉一层，跨模块传输的缓冲延迟与韵律信息损失随之减少，但系统调试透明度与确定性护栏接入难度也会同步上升——因此第 10 章的工业生产方案往往在“语音小脑 L1/L2 + 推理大脑异步解耦”之间寻找最佳平衡点。

<a name="sec-9-1-3"></a>

### 9.1.3 五态状态机转移与四类重叠事件的五步推导

为什么必须把二态机扩展为五态机？以下严格按照五步展开协议剖析其状态转移动力学，并直面“回馈词 vs. 真打断”这一全双工最核心的判别难题。

#### 第一步：物理与交互直觉

二态机只有 `LISTEN` 和 `SPEAK` 两把椅子，导致两个无解的逻辑冲突：第一，当用户说到一半停顿思考时，只要一闭嘴就面临“立刻抢话”还是“僵死等待”的两难；第二，当系统正在解释方案而用户顺口应一声“嗯、对”表示听懂了，二态机一旦在麦克风里听见人声就立刻把系统切回 `LISTEN`，让好端端的回答突然卡壳。新增 **`WAIT`** 态相当于给句中犹豫专门留出一间“静默缓冲室”，新增 **`DUAL`** 态则给短暂的双向重叠留出一间“并行观察室”——确认是附和回馈就回到 `SPEAK` 流畅续讲，确认是抢话打断才清空播报并退回 `LISTEN`。

#### 第二步：极小手算玩具轨迹（$80\ \mathrm{ms}$ 帧步）

设系统时钟与 Mimi 对齐为 $f_r = 12.5\ \mathrm{Hz}$（每帧 $80\ \mathrm{ms}$），并给定门控阈值：VAD 激活阈值 $\theta_{\mathrm{vad}} = 0.50$、语义端点提交阈值 $\theta_{\mathrm{eot}} = 0.65$、打断意图阈值 $\theta_{\mathrm{int}} = 0.60$。

为兼顾敏捷性与防误伤，我们要求连续 $K_{\mathrm{int}} = 2$ 帧（$160\ \mathrm{ms}$）高意图重叠才确认打断，最长允许回馈重叠为 $K_{\mathrm{bc}} = 6$ 帧（$480\ \mathrm{ms}$）。下面手工追踪一轮含“犹豫停顿 $\to$ 平滑接话 $\to$ 用户回馈 $\to$ 真实打断”的 21 帧对话（对应实验 `E09-05`）：

| 帧段（$80\ \mathrm{ms}$/帧） | 真实对话事件 | 观测 $(p^{(\mathrm{usr})}_t, p^{\mathrm{EOT}}_t, p^{\mathrm{int}}_t)$ | 朴素二态 VAD 反应 | 五态全双工 FSM 轨迹 |
|---|---|---|---|---|
| $t \in [0, 1]$ | 双方静默 | $(0.05,\ 0.00,\ 0.00)$ | `IDLE` | `IDLE` |
| $t \in [2, 4]$ | 用户开口发言 | $(0.90,\ 0.10,\ 0.00)$ | `LISTEN` | `LISTEN` |
| $t \in [5, 8]$ | $320\ \mathrm{ms}$ 句中犹豫停顿 | $(0.10,\ 0.20,\ 0.00)$ | $t=7$ **误抢话切入 `SPEAK`**（2 帧碰撞） | 迁入 `WAIT` 静默守候，**0 次误抢话** |
| $t \in [9, 10]$ | 用户继续补完句尾 | $(0.88,\ 0.25,\ 0.00)$ | 碰撞后被动中止 | 从 `WAIT` 丝滑回切 `LISTEN` |
| $t = 11$ | 句末 TRP 闭合 | $(0.08,\ 0.88,\ 0.00)$ | 再等 3 帧才开口 | $p^{\mathrm{EOT}}=0.88 \ge 0.65$，立即迁入 `SPEAK` |
| $t \in [14, 16]$ | 用户发 $240\ \mathrm{ms}$ 回馈“嗯” | $(0.82,\ 0.00,\ 0.18)$ | $t=14$ **立刻误中止播报** | 迁入 `DUAL` 边听边说，系统播报**零中断** |
| $t \in [17, 18]$ | 用户回馈结束 | $(0.06,\ 0.00,\ 0.00)$ | 陷入死寂等待 | 从 `DUAL` 回归 `SPEAK`（回馈穿越成功） |
| $t \in [19, 21]$ | 用户强插话“等等停一下” | $(0.92,\ 0.00,\ 0.85)$ | $t=19$ 中止 | $t=19$ 进 `DUAL`、$t=20$ 满 $K_{\mathrm{int}}=2$ 帧确认打断，退回 `LISTEN` 并回滚上下文 |

#### 第三步：零跳步转移方程与四类重叠判别推导

令离散时间步 $t$ 的状态为 $s_t \in \{\mathrm{IDLE}, \mathrm{LISTEN}, \mathrm{WAIT}, \mathrm{SPEAK}, \mathrm{DUAL}\}$，用户声学活跃二值指示为 $v^{(\mathrm{usr})}_t = \mathbb{I}[p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{vad}}]$，系统待播余量为 $r^{(\mathrm{sys})}_t \in \mathbb{N}$。维护三个整数计数器：犹豫等待步数 $c^{\mathrm{wait}}_t$、当前重叠持续步数 $c^{\mathrm{ov}}_t$ 与连续高打断意图步数 $c^{\mathrm{int}}_t$。

从倾听态与等待态出发的状态转移遵循语义门控与超时兜限规则：

$$s_{t} = \begin{cases}
\mathrm{LISTEN}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 1, \\
\mathrm{SPEAK}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ \big(p^{\mathrm{EOT}}_t \ge \theta_{\mathrm{eot}} \lor c^{\mathrm{wait}}_t \ge K_{\mathrm{wait}}\big), \\
\mathrm{WAIT}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ p^{\mathrm{EOT}}_t < \theta_{\mathrm{eot}},\ c^{\mathrm{wait}}_t < K_{\mathrm{wait}}.
\end{cases} \tag{9-3}$$

从系统发言态与双讲态出发的转移则负责在不误伤回馈词的前提下快速交权：当 $s_{t-1}\in\{\mathrm{SPEAK}, \mathrm{DUAL}\}$ 且 $v^{(\mathrm{usr})}_t = 1$ 时，更新 $c^{\mathrm{ov}}_t = c^{\mathrm{ov}}_{t-1} + 1$，并在 $p^{\mathrm{int}}_t \ge \theta_{\mathrm{int}}$ 时递增 $c^{\mathrm{int}}_t = c^{\mathrm{int}}_{t-1} + 1$（否则清零），随后按如下判定转移：

$$s_{t} = \begin{cases}
\mathrm{LISTEN}\ (\text{flush \& rollback}), & v^{(\mathrm{usr})}_t = 1,\ \big(c^{\mathrm{int}}_t \ge K_{\mathrm{int}} \lor c^{\mathrm{ov}}_t > K_{\mathrm{bc}}\big), \\
\mathrm{DUAL}\ (\text{keep speaking}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{SPEAK}\ (\text{BC-through}), & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{IDLE}, & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t = 0.
\end{cases} \tag{9-4}$$

要准确输出式 `(9-4)` 中的打断意图得分 $p^{\mathrm{int}}_t$，生产系统必须把原始能量 VAD 眼中几乎一模一样的**四类声学重叠事件**彻底分开：

1. **非打断性用户回馈词（Backchannel）**：如“嗯”“对”“uh-huh”“yeah”，典型持续 $150$～$450\ \mathrm{ms}$、起音能量斜率平缓、词表回馈先验高，系统应停留在 `DUAL` 并流畅穿越（`CONTINUE_DUAL`）。
2. **真实抢话打断（Floor-Seizing Barge-In）**：如“等一下”“不对，改成周二”，通常起音陡峭、携带新语义实体或持续超过 $450\ \mathrm{ms}$，系统必须在 $100$～$160\ \mathrm{ms}$ 内清空音频队列、取消在途生成并回滚未播历史（`YIELD_AND_ROLLBACK`）。
3. **环境非语音瞬态干扰（Ambient Noise）**：咳嗽、拍桌、翻纸、门响，谐波度（harmonicity）极低（$<0.35$），应直接忽略（`IGNORE`）。
4. **旁白侧谈与远场人声（Side-Talk / Talking-to-Others）**：用户转头与旁人交谈或背景电视人声，在近场主麦上信噪比偏低（例如 $<3\ \mathrm{dB}$）或声纹偏离主说话人，应由背景人声消除（BVC）或门控忽略（`IGNORE`）。

在 [`vad_eot_hangover.py`](../codes/chapters/ch09/core/vad_eot_hangover.py) 的 `classify_overlap_event` 中，我们在通过谐波度门控（$\eta_{\mathrm{harm}} \ge 0.35$）与近场信噪比门控（$\mathrm{SNR} \ge 3.0\ \mathrm{dB}$）后，对归一化持续时长 $f_{\mathrm{dur}}$、起音能量斜率 $f_{\mathrm{slope}}$ 与非回馈词先验 $1 - p_{\mathrm{lex\text{-}bc}}$ 做加权打分：

$$S_{\mathrm{barge}} = 0.40\,f_{\mathrm{dur}}(D_{\mathrm{ov}}) + 0.25\,f_{\mathrm{slope}}(g_{\mathrm{onset}}) + 0.35\,\big(1 - p_{\mathrm{lex\text{-}bc}}\big) \tag{9-5}$$

实验 `E09-06` 对四类典型重叠算例的验证结果泾渭分明：持续 $280\ \mathrm{ms}$、斜率 $7\ \mathrm{dB}/100\mathrm{ms}$、回馈先验 $0.92$ 的轻声“嗯”得分仅 `0.0801`，稳定判为 `CONTINUE_DUAL`；持续 $520\ \mathrm{ms}$、斜率 $18\ \mathrm{dB}/100\mathrm{ms}$ 的强插话得分达 `0.8554`，果断触发 `YIELD_AND_ROLLBACK`；远场旁白（`1.2 dB` SNR）与咳嗽瞬态（谐波度 `0.18`）则分别在门控阶段滤除，得分仅 `0.15` 与 `0.05`。

**退化极限自检**：在式 `(9-3)` 与 `(9-4)` 中，若令 $K_{\mathrm{wait}} = 0$（取消等待态）并令 $K_{\mathrm{int}} = 1,\ \theta_{\mathrm{int}} = 0$（任意用户人声单帧即中止），则 `WAIT` 与 `DUAL` 两个状态彻底消失，五态机精确退化为传统半双工/朴素 VAD 打断二态机，立即重现 `E09-05` 中 `2` 次犹豫期误抢话与 `1` 次回馈词误中止的典型故障。

#### 第四步与第五步：图示导读、立体声试听与失效边界

![图46 全双工五态机（IDLE/LISTEN/WAIT/SPEAK/DUAL）时间轴与状态转移轨迹](../figures/fig46_ch09_duplex_fsm_timeline.png)

![图118 非打断性回馈词（Backchannel）与抢话打断（Barge-In）的声学语义判别机制](../figures/fig118_concept_backchannel_vs_bargein.png)

对照 **图 46** 的状态时间轴与 **图 118** 的声学-语义判别剖面，读者可佩戴耳机试听下表中的 **5 段确定性双声道立体声示范**。左声道 `Ch0` 为用户低音男声（$f_0 \approx 125\ \mathrm{Hz}$），右声道 `Ch1` 为系统明亮女声（$f_0 \approx 225\ \mathrm{Hz}$）；本组共用统一导出增益 `1.0667`，未做逐文件峰值归一化，试听前请先调低音量：

| 立体声试听链接（`3.20 s`，`16 kHz`，`Ch0=User / Ch1=System`，共享增益 `1.0667`） | `Ch0` 有效电平（dBFS） | `Ch1` 有效电平（dBFS） | 听觉现象与轮次诊断 |
|---|---|---|---|
| [ch09_01_smooth_trp_200ms.wav](../codes/chapters/ch09/audio/ch09_01_smooth_trp_200ms.wav) | $-18.643$ | $-16.603$ | 左耳用户 $[0.10, 1.35]\ \mathrm{s}$ 落调结束，仅隔 $200\ \mathrm{ms}$ 黄金 TRP 间隙，右耳系统于 $1.55\ \mathrm{s}$ 干脆接话 |
| [ch09_02_sluggish_vad_1200ms.wav](../codes/chapters/ch09/audio/ch09_02_sluggish_vad_1200ms.wav) | $-18.643$ | $-20.456$ | 相同用户发言后遭遇 $1{,}200\ \mathrm{ms}$ 固定静音等待，右耳系统延迟至 $2.55\ \mathrm{s}$ 才响应，冷场感极强 |
| [ch09_03_hesitation_premature_cutoff.wav](../codes/chapters/ch09/audio/ch09_03_hesitation_premature_cutoff.wav) | $-16.378$ | $-17.648$ | 左耳用户在 $[0.90, 1.35]\ \mathrm{s}$ 犹豫停顿 $450\ \mathrm{ms}$；短阈值 VAD 让右耳系统于 $1.20\ \mathrm{s}$ 抢话，与用户续说迎头碰撞 |
| [ch09_04_hesitation_eot_hold.wav](../codes/chapters/ch09/audio/ch09_04_hesitation_eot_hold.wav) | $-16.378$ | $-20.377$ | 相同句中停顿下，语义/韵律 EOT 将系统稳在 `WAIT` 态，待左耳真正讲完（$2.30\ \mathrm{s}$）后隔 $200\ \mathrm{ms}$ 丝滑应答 |
| [ch09_10_personaplex_440hz_prefill.wav](../codes/chapters/ch09/audio/ch09_10_personaplex_440hz_prefill.wav) | $-12.580$ | $-16.400$ | 左耳 $[0.00, 1.50]\ \mathrm{s}$ 注入 $440\ \mathrm{Hz}$ 纯正弦哨兵锁住预填充，右耳先加载音色提示再清静读角色提示，随后切入 $70\ \mathrm{ms}$ 实时对话（详见 `§9.3.2`） |

> **本节失效边界**：当用户带有重度口吃、超长语中吸气停顿（$>1.5\ \mathrm{s}$）或极短单字急迫打断（如仅喊一声“停！”仅持续 $180\ \mathrm{ms}$）时，固定帧数的 $K_{\mathrm{wait}}$ 与 $K_{\mathrm{int}}$ 门控仍会在“过早抢话”或“打断漏检”上失效，必须结合语义紧急关键词快路径与自适应说话人语速标定（口吃无障碍专项详见第 18 章）。

---

<a name="sec-9-2"></a>

## 9.2 声学 VAD、语义/韵律端点检测（EOT）与打断回滚机制

无论是 L0 级联语音智能体，还是需要外置安全护栏的混合双脑系统，都绕不开三条底层防线：**声学语音活动检测（VAD）**负责毫秒级捕捉声音起落，**语义与韵律端点检测（EOT）**负责区分“讲完了”与“还在想”，**声学回声消除（AEC）与播报截断回滚**则防止系统在打断瞬间自我死锁或污染上下文。

<a name="sec-9-2-1"></a>

### 9.2.1 声学 VAD 谱系、施密特迟滞与尾挂延迟税

声学 VAD 只回答一个纯粹的物理问题：**“当前这 $10$～$30\ \mathrm{ms}$ 短帧里是否包含人声？”** 2025～2026 年生产环境最常见的四类 VAD 引擎如下表所示：

| VAD 引擎 | 核心架构 | 模型体积 | 帧移与算力 | 采样率 | 噪声鲁棒性 | 开源许可与合规注意 |
|---|---|---|---|---|---|---|
| **WebRTC VAD** | 经典 DSP（分频带高斯混合模型 + 能量/过零率） | 极小（纯 C） | `10 / 20 / 30 ms`，近零 CPU | `8 / 16 / 32 / 48 kHz` | 偏弱（易把非平稳噪声、音乐、敲键盘误判为人声） | `BSD-3-Clause`（仅适合极窄资源遗留边缘） |
| **Silero VAD**（v4～v6） | 紧凑深度网络（ONNX / TorchScript / Wasm） | `~2 MB` | `30 ms` 分块，单核 CPU `< 1 ms` | `8 / 16 kHz` | 高（覆盖数千语种与复杂噪声） | **`MIT`**（零附加条款，LiveKit / Pipecat 事实默认） |
| **TEN VAD**（Agora） | 面向实时语音机器人优化的轻量 ONNX / Wasm DNN | `~300–700 KB` | **`10` 或 `16 ms`** 微帧移，`RTF ≈ 0.015` | `16 kHz` | 很高（在语音转静音陡峭切变点上快于 Silero 默认平滑） | **非 OSI 受限许可**（Apache-2.0 附带反竞业与禁止端侧分发条款，商用须法务审慎核查） |
| **FSMN-VAD**（FunASR） | 前馈序列记忆网络（阿里） | 中等（PyTorch / ONNX） | 支持流式与离线 | `16 kHz` | 高（中英识别语料强） | `Apache-2.0`（适合服务端 ASR 预处理，浏览器端偏重） |

无论采用传统能量特征还是 Silero/TEN 神经概率 $p^{(\mathrm{usr})}_t$，裸概率直接单阈值二值化都会在清塞音闭塞期（`/p/`, `/t/`, `/k/` 约 $50$～$100\ \mathrm{ms}$ 能量塌陷）处频繁抖动，把一句话切成碎片。工程上普遍采用**双阈值施密特触发器（Schmitt Trigger）配尾挂倒计时（Hangover）**：

1. **起音防抖**：静默态下需连续 $N_{\mathrm{on}}$ 帧满足 $p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{hi}}$（例如 $0.65$）才进入激活态，过滤瞬时爆破杂音。
2. **尾挂保持**：激活态下只要 $p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{lo}}$（例如 $0.35$）就重置尾挂计数器 $h_t = N_{\mathrm{hang}}$；仅当低于 $\theta_{\mathrm{lo}}$ 且连续递减至 $h_t = 0$ 时才宣布端点结束。

这一经典设计带来了一条刚性的物理账单——**尾挂延迟税（Hangover Latency Tax）**：每把尾挂窗拉长 $N_{\mathrm{hang}}$ 帧（帧移 $H_{\mathrm{ms}}$），虽然能跨过更长的词间或句中短停顿，却会给**每一句正常结束的话语**无条件叠加一段纯等待延迟：

$$\Delta_{\mathrm{hang}} = N_{\mathrm{hang}} \cdot H_{\mathrm{ms}} \tag{9-6}$$

在实验 `E09-02` 中，我们对一段含 $80\ \mathrm{ms}$ 塞音微间隙与 $240\ \mathrm{ms}$ 句中停顿的测试语音（$H_{\mathrm{ms}}=20\ \mathrm{ms}$）扫描三档尾挂窗：

- $N_{\mathrm{hang}} = 1$（税负 `20.0 ms`）：语音被误切出 `3` 个碎片端点，塞音与短顿全盘碎裂；
- $N_{\mathrm{hang}} = 5$（税负 `100.0 ms`）：跨过了 $80\ \mathrm{ms}$ 塞音间隙，但仍被 $240\ \mathrm{ms}$ 句中停顿切为 `2` 段；
- $N_{\mathrm{hang}} = 13$（税负 `260.0 ms`）：终于收敛为正确的 `1` 个完整端点，代价是所有正常短句的尾端都白白多交了 `260.0 ms` 冷场税。

**声学静音计时的根本困境就在这里**：声学 VAD 看不到语义与语调。面对“西雅图今天天气怎么样？”之后的 $400\ \mathrm{ms}$ 静音（语义已闭环，应立刻作答）和“我想预约下周二的，呃……”之后的 $400\ \mathrm{ms}$ 静音（语义未闭合，应继续静候），纯声学计时器面临完全相同的物理观测量，任何固定阈值都不可能同时压低误截断率与冷场延迟。

<a name="sec-9-2-2"></a>

### 9.2.2 语义与韵律端点检测（EOT）谱系与自适应超时推导

为了打破“缩短尾挂就误抢话、拉长尾挂就冷场”的死结，2020～2026 年的语音智能体在快速声学 VAD 之上叠加了**语义与韵律端点检测（End-of-Turn, EOT）**层。下表系统梳理了该领域的八大代表系统（含开源许可边界）：

| EOT / 轮次检测系统 | 输入模态 | 核心架构与体量 | 典型推理延迟 | 输出机制与关键特性 | 许可与适用场景 |
|---|---|---|---|---|---|
| **TurnGPT**（`2010.10874`） | 文本转写 | Transformer 语言模型 | 低（文本 LM） | 从对话历史预测句法/语用 TRP 闭合概率 | 学术奠基基线（仅文本，缺失声学语调） |
| **VAP**（`2205.09812`） | **双声道原始语音** | 自监督 Transformer | 实时流式 | 预测未来 $2.0\ \mathrm{s}$ 双说话人活动联合分布（256 态），免人工标注 | 奠基自监督声学轮次模型（详见 `§9.4`） |
| **LiveKit Turn Detector** | 流式 ASR 文本 | **Qwen2.5-0.5B-Instruct** 蒸馏 INT8 ONNX（**396 MB**） | `50～160 ms`（CPU） | VAD 停顿触发，输出 EOU 概率动态伸缩端点等待窗，多语种友好 | **LiveKit 专属受限许可**（仅限配合 LiveKit Agents 使用，禁止独立或第三方框架复用） |
| **Daily / Pipecat Smart-Turn v3** | **原始音频波形**（音频原生） | **Whisper Tiny 编码器** + 线性头（~8M 参数，**8 MB INT8 ONNX**） | **`~12 ms`**（常规 CPU） / `~60 ms`（廉价云 CPU） | 直接听原始波形中的音高尾落、填充词“嗯/um”与节奏，覆盖 **23 语种**，不依赖 ASR 定稿 | **`BSD-2-Clause`**（商业友好无锁死，零 GPU 捕捉文本 EOT 看不见的韵律线索） |
| **TEN Turn Detection** | 文本/对话流 | 轻量 Transformer 分类器 | 低 | 显式三态输出：`finished`、`wait`、`unfinished` | 附属 TEN 图运行时（须核查非 OSI 条款） |
| **AssemblyAI Universal-Streaming** | 音频 + 语义联合 ASR | 模型原生会话语音识别（CSR） | `< 300 ms` 轮次边界 | 输出迭代 `Turn` 与终稿，具备**实体中途保护**（不截断电话号、邮箱与验证码） | 商业闭源 API（省去自拼 VAD + EOT 管道） |
| **Deepgram Flux** | 音频 + 语义联合 ASR | 专用会话语音识别（CSR） | **`~260 ms`** EOT 目标 | 输出 `EndOfTurn`、**`EagerEndOfTurn`**（驱动投机预推理）与 **`TurnResumed`**（续说即取消）；支持流中 `Configure` 切换 PIN 码模式 | 商业闭源 API（最低延迟投机级联标杆） |
| **OpenAI Semantic VAD** | 服务端音频 + 语义 | 服务端语义分类器 | 服务端托管 | 根据语义完整度动态伸缩静音容忍度，犹豫填充词自动延长等待 | 闭源 OpenAI Realtime 会话内置 |

**文本 EOT 与音频原生 EOT 的核心互补**：纯文本 EOT（如 LiveKit Turn Detector）擅长捕捉语法未闭环（如“因为……”），却必须等流式 ASR 吐字，且在遇到声学歧义句（如降调陈述“好的。”与升调拖尾“好的——还有一件事”）时彻底失明；音频原生 EOT（如 8 MB 的 **Smart-Turn v3**）直接从原始声波提取音高落调、尾音拉长与填充词节奏，既绕开 ASR 延迟，又能以 `~12 ms` CPU 成本识别出文本完全相同的两种语调！

#### 自适应语义-韵律 EOT 阈值与投机预推理推导

给定声学停顿期间融合得到的语义闭合概率 $p_{\mathrm{sem}} \in [0, 1]$ 与韵律完结概率 $p_{\mathrm{pros}} \in [0, 1]$，首先按权重融合为综合端点置信度 $p_{\mathrm{eot}} = w_{\mathrm{sem}} p_{\mathrm{sem}} + w_{\mathrm{pros}} p_{\mathrm{pros}}$（例如 $w_{\mathrm{sem}} = 0.65,\ w_{\mathrm{pros}} = 0.35$），再将固定静音超时替换为单调递减的**自适应端点等待窗**：

$$\tau_{\mathrm{end}}(p_{\mathrm{eot}}) = \tau_{\min} + \big(\tau_{\max} - \tau_{\min}\big)\,\big(1 - p_{\mathrm{eot}}\big)^{\gamma}, \qquad \gamma > 0 \tag{9-7}$$

其中 $\tau_{\min}$（典型 `180 ms`）对应确信说完时的极速抢答底线，$\tau_{\max}$（典型 `1200 ms`）对应明显未讲完时的最大宽容上限，曲率指数 $\gamma$（典型 `1.5`）控制中等置信度区的收紧速度。当当前累计静音时长 $d_{\mathrm{sil}} \ge \tau_{\mathrm{end}}(p_{\mathrm{eot}})$ 时立即提交发言结束。

**退化极限与手算验证（`E09-03`）**：取 $\tau_{\min}=180\ \mathrm{ms},\ \tau_{\max}=1200\ \mathrm{ms},\ \gamma=1.5$。

- 极限一（确信讲完，$p_{\mathrm{eot}} = 1$）：$(1 - 1)^{1.5} = 0 \implies \tau_{\mathrm{end}} = 180\ \mathrm{ms}$，逼近真人 $200\ \mathrm{ms}$ 节拍。
- 极限二（刚说一半，$p_{\mathrm{eot}} = 0$）：$(1 - 0)^{1.5} = 1 \implies \tau_{\mathrm{end}} = 1200\ \mathrm{ms}$，充裕保护思考停顿。
- 具体算例：对完整问句取 $p_{\mathrm{sem}}=0.90$ 与 $p_{\mathrm{pros}}=0.85$，得 $p_{\mathrm{eot}}=0.8825$，代入式 `(9-7)` 算出 $\tau_{\mathrm{end}} = 180 + 1020 \times 0.1175^{1.5} = \mathbf{221.08\ \mathrm{ms}}$，在 $320\ \mathrm{ms}$ 静音处已果断触发；对句中犹豫取 $p_{\mathrm{sem}}=0.15$ 与 $p_{\mathrm{pros}}=0.20$，得 $p_{\mathrm{eot}}=0.1675$，算出 $\tau_{\mathrm{end}} = 180 + 1020 \times 0.8325^{1.5} = \mathbf{954.78\ \mathrm{ms}}$，在 $420\ \mathrm{ms}$ 停顿处稳稳保持静默。

在 `E09-03` 的 $N = 400$ 样本对比基准中，真完整句均值停顿为 $460\ \mathrm{ms}$、句中犹豫均值停顿为 $410\ \mathrm{ms}$，二者高度重叠。在此基准上，纯声学静音计时器的 ROC 曲线下面积 **AUC 仅 `0.5895`**，在 $400\ \mathrm{ms}$ 工作点上有高达 **`59.5%`** 的句中犹豫惨遭误截断；引入式 `(9-7)` 语义-韵律自适应 EOT 后，**AUC 跃升至 `0.9918`**（净增 `+0.4023`），误截断率暴跌至 **`3.0%`**，同时真完整句平均等待反而从 `400.0 ms` 压缩至 **`269.69 ms`**。

![图47 声学 VAD 静音计时与语义/韵律 EOT 端点检测 ROC 与延迟权衡曲线](../figures/fig47_ch09_vad_vs_eot_roc.png)

更进一步，类似 **Deepgram Flux** 与 **LiveKit Agents** 的**投机预生成（Speculative / Preemptive Generation）**直接用廉价算力换取人类级响应速度。当语义评分先穿过较低的抢跑阈值 $\theta_{\mathrm{eager}} < \theta_{\mathrm{eot}}$（发射 `EagerEndOfTurn`）时，编排层提前 $\Delta_{\mathrm{eager}}$ 毫秒启动后端 LLM 预填充与首词解码。

若用户果真停口（命中率 $p_{\mathrm{hit}}$），感知延迟立省 $\min(\Delta_{\mathrm{eager}}, T_{\mathrm{TTFT}})$；若用户继续开口（发射 `TurnResumed`，概率 $1 - p_{\mathrm{hit}}$），则静默丢弃已算出的 $N_{\mathrm{spec}}$ 个投机词元。其期望延迟收益与算力浪费占比为：

$$\mathbb{E}[\Delta_{\mathrm{saved}}] = p_{\mathrm{hit}}\,\min\!\big(\Delta_{\mathrm{eager}},\, T_{\mathrm{TTFT}}\big), \qquad \rho_{\mathrm{waste}} = (1 - p_{\mathrm{hit}})\,\frac{N_{\mathrm{spec}}}{N_{\mathrm{turn}}} \tag{9-8}$$

在实验 `E09-04` 中，取 $\Delta_{\mathrm{eager}} = 180\ \mathrm{ms}$、$T_{\mathrm{TTFT}} = 200\ \mathrm{ms}$、$N_{\mathrm{spec}} = 12$、$N_{\mathrm{turn}} = 60$：当抢跑命中率 $p_{\mathrm{hit}} = 0.78$ 时，平均每轮直接削去 **`140.4 ms`** 端到端延迟，而算力浪费仅 **`4.4%`**；即便命中率跌到 $0.50$，仍能节省 `90.0 ms` 而额外算力仅 `10.0%`。

<a name="sec-9-2-3"></a>

### 9.2.3 扬声器回声自打断环路、NLMS AEC 救场与上下文毫秒级回滚

在免提手机、笔记本外放或智能眼镜场景下，开启全双工打断会立刻撞上一堵残酷的物理墙——**自打断回声死循环（Self-Interruption Echo Loop）**。扬声器播出的系统远端语音 $x_{\mathrm{ref}}[n]$ 经房间冲激响应 $\mathbf{h}_{\mathrm{room}}$ 反射后漏入本地麦克风，与真实近端用户语音 $s_{\mathrm{near}}[n]$ 叠加成采集信号：

$$d[n] = s_{\mathrm{near}}[n] + \sum_{l=0}^{L-1} h_{\mathrm{room}}[l]\,x_{\mathrm{ref}}[n - l] + \varepsilon[n] \tag{9-9}$$

一旦系统没有做声学回声消除，麦克风里的 VAD 就会把系统自己的声音当成用户打断，瞬间掐断播报；随后回声消失，系统尝试重新播报，又再次打断自己，陷入尴尬的结巴循环。反过来，如果图省事在播报期间干脆静默麦克风（半双工回声抑制），用户打断功能又会彻底瘫痪。

因此，全双工采集链路必须严格遵守**唯一正确的声学前端串联顺序**（客户端采集硬件边界处执行，避免服务端不可预测的网络抖动破坏参考时钟同步）：

```text
[播报参考信号 x_ref] ──(硬件时钟同步)──┐
                                       ▼
[麦克风输入 d[n]] ─► ① WebRTC/硬件 AEC3 ─► e[n] ─► ② 神经降噪 / BVC ─► ③ VAD + EOT / 回馈词判别 ─► 五态机
```

这里有一条工程界极易混淆的因果顺序：**神经降噪器（RNNoise、DeepFilterNet、Krisp NS）不接收扬声器参考信号 $x_{\mathrm{ref}}[n]$，因此无法替代 AEC**；它们必须排在 AEC 下游，用于清扫空调、键盘与背景人声（Krisp BVC）。

最经典的线性回声抵消核心是**归一化最小均方（NLMS）自适应滤波器**（多通道阵列与非线性抑制详见第 14 章与姊妹书《麦克风阵列信号处理》）。每步用权重 $\mathbf{w}[n] \in \mathbb{R}^{L}$ 估计回声 $\hat{y}[n] = \mathbf{w}[n]^\top \mathbf{x}_{\mathrm{ref}}[n]$，计算残差 $e[n] = d[n] - \hat{y}[n]$，再按步长 $\mu \in (0, 2)$ 归一化更新：

$$\mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\mu\,e[n]}{\|\mathbf{x}_{\mathrm{ref}}[n]\|_2^2 + \epsilon}\,\mathbf{x}_{\mathrm{ref}}[n], \qquad \mathrm{ERLE}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{\mathbb{E}[d^2]}{\mathbb{E}[e^2]}\right) \tag{9-10}$$

其中回声回损增强 $\mathrm{ERLE}_{\mathrm{dB}}$ 在无近端说话的纯回声稳态段度量回声衰减深度。在实验 `E09-07` 中，我们用纯 NumPy 在真实延迟多径房间模型上运行式 `(9-10)`：未开 AEC 时，扬声器漏声在纯回声窗口制造了 **`32` 帧**虚假自打断；启用 48 抽头 NLMS AEC 后，稳态 **$\mathrm{ERLE}$ 达到 `27.76 dB`**，虚假自打断帧数直接清零（**`0` 帧**），同时后半段真实用户插话仍被完整检出 **`15` 帧**，兼顾了“零自打断”与“随时可打断”。

在前端防线之后，生产框架（如 **LiveKit Agents** 与 **Pipecat**）还针对误打断设计了双重软保险：

- **LiveKit Agents**：区分 **Adaptive 模式**（用轻量音频分类器在起音头几百毫秒内评估起音陡峭度与韵律，直接在播报中断前过滤回馈词）与 **VAD 模式**；在 VAD 模式下配置 `false_interruption_timeout` 与 `resume_false_interruption=True`——检测到疑似人声先短暂暂停播报，若超时内未产出有效 ASR 转写词元，则自动无缝恢复刚才的播报。
- **Pipecat（Daily）**：提供可插拔的 `UserTurnStartStrategy`（支持接入 Krisp VIVA 打断预测器与 `min_words` 最小词数守卫）及 `pipecat-backchannel` 扩展；一旦确认真实打断，向下游广播 `InterruptionFrame` 清空 TTS 队列并取消在途 LLM 流。

**快于实时的“幻影上下文（Phantom Context）”陷阱与毫秒级回滚（`E09-08`）**：现代流式 TTS 与原生 S2S 的合成速度远快于 $1\times$ 实时。例如在 `RTF = 0.15` 时，生成 $8.0\ \mathrm{s}$ 语音只需 $1.2\ \mathrm{s}$ 墙钟时间，整段话语的文本早已被写入历史并推入播放缓冲。

如果用户在第 $2.0\ \mathrm{s}$ 打断播报，叠加 $\Delta_{\mathrm{flush}} = 80\ \mathrm{ms}$ 清队列延迟后，实际入耳截止时刻为 $t_{\mathrm{heard}} = 2{,}080\ \mathrm{ms}$。若服务端不截断未播内容，下一轮模型就会宣称“正如我刚才告诉您的，确认码是 Delta-9”，而用户根本未曾听到后 $6$ 秒。

实验 `E09-08` 对一条 18 词、总长 $8{,}000\ \mathrm{ms}$ 的航班播报算例（$1{,}200\ \mathrm{ms}$ 合成完毕）实施毫秒级对齐截断：用户于 $2{,}000\ \mathrm{ms}$ 打断后，$t_{\mathrm{heard}} = 2{,}080\ \mathrm{ms}$ 精确切分出 **`5` 个已听词**（`"Your flight to Chicago departs"`）与 **`13` 个未播幻影词**（占比 **`72.22%`**）。

因此，生产系统必须基于精确播放时间戳同步截断对话历史，例如 OpenAI Realtime WebSocket 的 `conversation.item.truncate`（传入 `audio_end_ms`）或 Twilio Media Streams 的 `clear` + `mark` 对账协议，具体传输信令状态机详见第 10 章。

下表给出本节配套的 **Group B 五段双声道立体声试听**。本组共享导出增益 `1.0374`，集中对比回馈穿越、误中止、真打断、无 AEC 回声死循环与 NLMS AEC 救场，试听前请先调低音量：

| 立体声试听链接（`3.20 s`，`16 kHz`，`Ch0=User / Ch1=System`，共享增益 `1.0374`） | `Ch0` 有效电平（dBFS） | `Ch1` 有效电平（dBFS） | 听觉现象与重叠/回声诊断 |
|---|---|---|---|
| [ch09_05_backchannel_through_dual.wav](../codes/chapters/ch09/audio/ch09_05_backchannel_through_dual.wav) | $-27.883$ | $-14.001$ | 右耳系统 $[0.15, 2.95]\ \mathrm{s}$ 流畅播报；左耳用户在 $[1.10, 1.42]\ \mathrm{s}$ 轻声附和 $320\ \mathrm{ms}$，系统进入 `DUAL` 并丝滑穿越 |
| [ch09_06_backchannel_false_halt.wav](../codes/chapters/ch09/audio/ch09_06_backchannel_false_halt.wav) | $-27.883$ | $-15.977$ | 相同轻声附和下，朴素 VAD 误把回馈当作打断，右耳在 $[1.18, 2.15]\ \mathrm{s}$ 突然断音冷场近 $1\ \mathrm{s}$ 才尴尬重启 |
| [ch09_07_true_bargein_yield.wav](../codes/chapters/ch09/audio/ch09_07_true_bargein_yield.wav) | $-18.319$ | $-16.631$ | 左耳用户在 $1.30\ \mathrm{s}$ 果断插话；右耳系统在 $150\ \mathrm{ms}$ 内（$1.45\ \mathrm{s}$）迅速退让静听，并于 $2.65\ \mathrm{s}$ 回应新意图 |
| [ch09_08_echo_self_interrupt_loop.wav](../codes/chapters/ch09/audio/ch09_08_echo_self_interrupt_loop.wav) | $-23.970$ | $-16.741$ | 无 AEC 典型故障：右耳系统语音经房间反射漏入左耳麦克风，引发反复自打断结巴 |
| [ch09_09_aec_clean_bargein.wav](../codes/chapters/ch09/audio/ch09_09_aec_clean_bargein.wav) | $-19.697$ | $-15.293$ | 经本节 NLMS AEC 处理（实测 $\mathrm{ERLE} = \mathbf{30.57\ \mathrm{dB}}$）：左耳前段回声彻底静默，直到 $1.65\ \mathrm{s}$ 真用户插话才干脆交权 |

> **本节失效边界**：线性 NLMS AEC 依赖麦克风与扬声器的严格采样率时钟同步及线性扬声器功放；一旦手机外放开至最大音量出现严重非线性削波失真，或浏览器 WebAudio 绕过系统 AEC 混音器（详见第 10 章 Chromium Bug 687574），线性滤波器 $\mathrm{ERLE}$ 会断崖跌破 $6\ \mathrm{dB}$，必须叠加非线性残余回声抑制（AES）并由客户端底层管线执行硬件参考对齐。


---

<a name="sec-9-3"></a>

## 9.3 旗舰全双工神经网络架构深度解剖

2022～2026 年间，学术界与工业界尝试用单一神经网络原生统一“边听边说”的两路时间线，演化出多种标志性全双工路线。本节作为全书全双工旗舰架构的唯一深度剖析归口，先给出 L0～L3 演进全景与延迟底线对比，再逐一解剖 Moshi、PersonaPlex-7B、MiniCPM-o 4.5、SyncLLM、Freeze-Omni、SALMONN-omni 与 NemotronLabs VoiceChat 的内部张量流与控制机制。

| 模型家族 | 年份与一手出处 | 全双工层级 | 音频表征与主干 | 核心双工控制机制 | 关键延迟 / 核心特征 | 开源状态 |
|---|---|---|---|---|---|---|
| **dGSLM** | 2022（TACL 2023，`2203.16502`） | L2（无文本） | HuBERT $k$-means 离散单元 + 双塔交叉注意力 | 双声道同步生成（2k 小时 Fisher） | 首个原生再现笑声、回馈与重叠，但缺乏文本世界知识 | 开源 |
| **LSLM** | 2024（`2408.02622`） | L1/L2 通道融合 | 流式 SSL 监听编码器 + 词元 TTS 解码器 | 全双工建模（FDM）；实验证明 **中层融合（Middle Fusion）** 优于早/晚融合 | 支持指令与人声打断及噪声鲁棒性 | 代码/演示 |
| **SyncLLM** | 2024（EMNLP 2024，`2409.15594`） | L2 同步时钟 | Llama-3-8B + 墙钟同步词元 | **`160～240 ms` 同步分块前瞻**，同时预测双方未来单元 | 原生吸收互联网往返时延（RTT） | 研究开源 |
| **Moshi** | 2024（`2410.00037`） | L2 双流同步 | **Mimi** `12.5 Hz`（$80\ \mathrm{ms}$）8 码本 + 7B 时间/6 层深度 RQ-Transformer | 17 路同步流 + **内心独白（Inner Monologue）** 文本前缀 | 理论 **`160 ms`** / 实测 **`~200 ms`**（L4 GPU）；固定音色 | 开源 |
| **OmniFlatten** | 2024（`2410.17799`） | L2 单序列展平 | 标准未改动 Qwen2 GPT 主干 | 把固定时长用户音频块、助手文本与助手音频交错展平为单序列 | 无需自定义多塔硬件改造，三阶段训练 | 研究开源 |
| **Freeze-Omni** | 2024（`2411.00774`） | **L1 边车预测** | **冻结 Qwen2** 主干 + 分块编码器 + TiCodec | 分块隐状态外挂显式双工状态预测头（$\nabla_{\theta_{\mathrm{LLM}}}\mathcal{L}=\mathbf{0}$） | 零灾难性遗忘，保留冻结文本 LLM 推理力 | 开源 |
| **FlexDuo** | 2025（`2502.13472`） | L1 可插拔控制 | 独立外部双工控制模块 | 显式 `Idle` 态 + 语义完整性缓冲 | Fisher 上误打断率降 `24.9%`，准确度升 `7.6%` | 研究开源 |
| **SALMONN-omni** | 2025（NeurIPS 2025，`2505.17060`） | **L3 无编解码连续流** | **无离散编解码** LLaMA-3-8B + 连续流式编码/合成器 | 内部动态“思考（thinking）”状态切换（听/想/说） | 统一应对轮次、回馈、回声抑制与打断（早期前身为 `2411.18138`） | 开源仓库 |
| **Voila** | 2025（`2505.02707`） | L2 层级多尺度 | 分层多尺度 Transformer（`Voila-Autonomous`） | 端到端全双工 + 文本角色设定 + `10 s` 声纹克隆 | 响应延迟 **`~195 ms`** | 开源 |
| **PersonaPlex-7B** | 2026（`2602.06053`） | L2 双流同步 | Moshi-7B + Mimi `12.5 Hz` 双流主干 | **混合系统提示 + KV 永久钉住 + `440 Hz` 预填充哨兵** | 平滑轮次延迟 **`70 ms`**；零样本音色与角色控制；商用友好许可 | 开源 |
| **MiniCPM-o 4.5** | 2026（`2604.27393`） | L2 主动时分复用 | **9B**（SigLIP2 + Whisper-med + Qwen3-8B + `~0.3B` CosyVoice2） | **Omni-Flow `1 Hz` 主动 TDM** `<SPEAK>`/`<LISTEN>` 门控 | `<12 GB` 内存端侧边看边听边说；`Apache-2.0` | 开源 |
| **NemotronLabs VoiceChat** | 2026（`2609.21967`） | L2 并行多通道 | **11B**（Fast Conformer + Nemotron-Nano-9B 混合 Mamba/Transformer） | 并行 RNN-T 转写 + 语音解码器 + **独立工具调用输出通道** | 暂停 TOR **`0.153`**、打断 TOR **`100%`**、回馈恢复 **`93.0%`** | 开源 |

在实验 `E09-09` 中，我们核算了不同全双工层级的端到端语音到语音（V2V）延迟地板：典型 L0 级联管线需经历采集、上行、VAD+EOT、ASR 定稿、LLM 首词、分句缓冲、TTS 首包与下行渲染共 8 跳，总计 **`785.0 ms`**（即使叠加激进投机预生成也需 **`425.0 ms`**）；L1 边车分块架构可压至约 **`370.0 ms`**；而 L2 锁步双流 Moshi 的理论地板仅 **`160.0 ms`**（实测约 **`200.0 ms`**），相对典型级联管线加速达 **`3.92×`**。

<a name="sec-9-3-1"></a>

### 9.3.1 Moshi（`arXiv:2410.00037`）：锁步双流 RQ-Transformer 与内心独白

Kyutai 的 **Moshi** 确立了词元级原生全双工（L2）的经典蓝本。它同时解决了无文本模型 dGSLM 与半双工管线的顽疾，核心依托三根支柱（Mimi 的 Split-RVQ 与蒸馏归口第 3 章，此处聚焦双流对话时钟）：

1. **统一 `12.5 Hz`（$80\ \mathrm{ms}$）刚性帧时钟**：用户麦克风波形与系统发声波形同步经因果编解码器 Mimi 压缩至 $f_r = 12.5\ \mathrm{Hz}$。每帧占 $80\ \mathrm{ms}$，含 $Q = 8$ 层码本（词表 $K = 2{,}048$），单路码率为 $12.5 \times 8 \times 11 = 1.1\ \mathrm{kbps}$。
2. **内心独白（Inner Monologue）时间对齐文本前缀**：在每个 $80\ \mathrm{ms}$ 时间步 $t$，系统额外维护 1 路与自身语音强制对齐的文本子词流 $W_t$（静音或词内续帧填 `<PAD>`，新词起音前插入 `<EPAD>`）。先预测 $W_t$ 再生成当前步的系统声学码本，既把大语言模型的事实知识与逻辑推理注入发声过程，又免费副产出一份实时转写字幕。
3. **17 路汇聚 + 声学延迟 $\Delta_a$ 的层级 RQ-Transformer**：为避免 17 路并发流把 7B 主干上下文拉长 17 倍，Moshi 把跨时间建模交给 **7B 时间主干（Temporal Transformer，32 层、$d=4096$、32 头）**，把步内多层码本建模交给轻量 **6 层深度子网（Depth Transformer，$d=1024$、16 头）**。同时，为让语义规划领先于细粒度声学渲染，所有声学码本层 $q \in \{2,\dots,8\}$ 相对文本 $W_t$ 与第 1 层语义码本整体后移 $\Delta_a$ 帧：

$$\tilde{c}^{(\mathrm{sys})}_{t,1} = c^{(\mathrm{sys})}_{t,1}, \qquad \tilde{c}^{(\mathrm{sys})}_{t,q} = c^{(\mathrm{sys})}_{t - \Delta_a,\, q} \quad (q \in \{2,\dots,8\}) \tag{9-11}$$

在每个 $80\ \mathrm{ms}$ 时钟步 $t$，时间主干先把上一步 $t-1$ 的 1 路内心独白与 16 路双人声学码本嵌入直接相加，再沿时间轴推进隐状态 $\mathbf{h}_t \in \mathbb{R}^{4096}$：

$$\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}(W_{t-1}) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{sys})}\!\left(\tilde{c}^{(\mathrm{sys})}_{t-1,q}\right) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{usr})}\!\left(\tilde{c}^{(\mathrm{usr})}_{t-1,q}\right), \qquad \mathbf{h}_t = \mathrm{TemporalTF}_{32\mathrm{L}}(\mathbf{e}_{1:t}^{\mathrm{in}}) \tag{9-12}$$

随后按精确链式法则先由时间主干采样内心独白 $W_t$，再由深度子网逐码本采样系统音频，而用户音频流 $\tilde{c}^{(\mathrm{usr})}_{t,1:8}$ 在推理阶段直接以真实麦克风输入**教师强制（teacher-forced）**写入历史缓存：

$$P\!\left(W_t, \tilde{c}^{(\mathrm{sys})}_{t,1:8} \mid \mathbf{x}_{<t}\right) = P\!\left(W_t \mid \mathbf{h}_t\right) \prod_{q=1}^{8} P\!\left(\tilde{c}^{(\mathrm{sys})}_{t,q} \mid \mathbf{h}_t,\, W_t,\, \tilde{c}^{(\mathrm{sys})}_{t,1:q-1}\right) \tag{9-13}$$

**理论延迟地板核算（`E09-10`）**：Moshi 预训练阶段采用 $\Delta_a = 2$（$160\ \mathrm{ms}$ 声学偏移），微调阶段压至 **$\Delta_a = 1$（$80\ \mathrm{ms}$）**。由于必须集齐 1 帧 Mimi 波形编码（$80\ \mathrm{ms}$）并等待 $\Delta_a$ 步声学码本对齐后才能解码输出，其理论算法延迟为：

$$\Delta_{\mathrm{Moshi}} = \frac{1 + \Delta_a}{f_r} = \frac{1 + 1}{12.5\ \mathrm{Hz}} = \mathbf{160\ \mathrm{ms}} \qquad (\Delta_a = 2 \Rightarrow 240\ \mathrm{ms}) \tag{9-14}$$

叠加单步 GPU 前向与网络开销（约 $40\ \mathrm{ms}$），Moshi 在单张 NVIDIA L4 上实测端到端延迟约 **`200 ms`**，与人类 TRP 节拍齐平。在实验 `E09-10` 中，玩具 RQ-Transformer 精确验证了式 `(9-13)` 的链式分解：文本项 `-5.860649` 加 8 码本和 `-21.886163` 恰好等于联合对数概率 `-27.746813`（残差为 `0.0`）。因为每帧 $\mathbf{h}_t$ 都直接看见上一步用户真实麦克风码本，Moshi 无需任何外置 VAD 即可自主响应打断与附和回馈。

<a name="sec-9-3-2"></a>

### 9.3.2 NVIDIA PersonaPlex-7B（`arXiv:2602.06053`）：混合系统提示、KV 钉住与 440 Hz 哨兵

原生 Moshi 虽然展示了惊艳的双流交互，却存在一道致命商用短板：音色与性格被死死烤进预训练权重，无法按业务场景切换客服角色、任务规则或指定说话人音色。NVIDIA 推出的 **PersonaPlex-7B**（`personaplex-7b-v1`，代码 `MIT`，权重遵循 NVIDIA Open Model License）在继承 Moshi-7B + Mimi 双流主干（`dep_q = 16`）的基础上，靠三项精妙工程机制解锁了零样本角色与音色定制：

1. **多流混合系统提示（Hybrid System Prompt）**：在实时通话开始前的单次预填充（prefill）中，先在系统音频通道写入 $S_v$ 帧目标参考说话人的 Mimi 音色词元（Voice Prompt），紧接着在系统文本通道写入 $S_t$ 帧 `<system> ... </system>` 文本角色设定（Text Role Prompt），最后经过分隔边界平滑切入实时双向对话（论文验证了“先音色后文本”与“先文本后音色”顺序等价，先放音色便于预编码音色缓存复用）。
2. **用户通道注入 `440 Hz` 纯正弦哨兵**：在预填充音色与文本提示的整个 $[1, S_v + S_t]$ 窗口内，用户音频通道绝不填静音，而是填入 Mimi 编码的 **`440 Hz` 纯正弦波**。其原因极其深刻：原生 Moshi 在长对话微调后把“用户通道静音”直接关联为“轮到我开口接话的 TRP 信号”，若预填充时在用户侧喂静音，模型会在提示还没读完时就抢先发声；`440 Hz` 纯正弦波作为分布外声学哨兵，向时间主干发出明确信号——“系统设定加载中，此时保持静默”。
3. **KV Cache 永久钉住（KV-Cache Pinning / Attention Sink）**：长对话超过时间主干滑窗容量 $W$ 后，若按先进先出（FIFO）淘汰旧键值，位于序列最前端 $[1, S_v + S_t]$ 的音色与角色提示会被冲出缓存，导致聊到几分钟后音色漂移、人设遗忘。PersonaPlex 在滑动更新窗口时将提示区间 $[1, S_v + S_t]$ 的键/值状态**永久钉住（pinned）**在 KV Cache 头部，仅对后续对话帧做滑动淘汰，从而在任意长会话中锁死音色与角色一致性。

在训练配方上，PersonaPlex 从预训练 Moshi-7B 出发，混合了 **1,217 小时真人全双工电话对话**（Fisher English Corpus 7,303 通对话，叠加静音注入与负偏移扰动以锤炼重叠、回馈与打断）以及 LLM+TTS 合成的多轮角色扮演语料（具体学习率与提示/对话损失权重 `[论文未公开]`）。在 Full-Duplex-Bench v1 评测中，PersonaPlex-7B 将平滑轮次延迟压至惊人的 **`70 ms`**（Smooth Turn TOR 达 **`0.992`**），打断退让达 **`1.000`**，打断后 GPT-4o 语义连贯分从原生 Moshi 的 `0.765` 暴涨至 **`4.210`**！

<a name="sec-9-3-3"></a>

### 9.3.3 `[★★ 进阶选读]` PersonaPlex KV 钉住与 440 Hz 预填充的五步数学解剖

为了透彻理解 PersonaPlex 这两项“看似朴素、实则决定成败”的底层技巧，下面按五步展开协议给出定量数学剖析。

#### 第一步：物理与注意力直觉

在有限容量 $W$ 的滑动注意力窗口里，所有位置共同瓜分总和为 $1$ 的 Softmax 注意力预算。如果提示前缀 $[0, S_p)$ 随时间推进被 FIFO 挤出窗口，查询向量 $\mathbf{q}_t$ 在语义上再想回忆“我是谁、我该用什么嗓音说话”，也找不到对应的键值锚点，注意力质量瞬间归零。而 `440 Hz` 纯正弦哨兵的物理直觉恰好相反：自然人声是由基频与数十次谐波受共振峰调制而成的宽带频谱，环境静音是近似平坦的低能量白/粉噪，唯有单频正弦波把近乎 $100\%$ 的功率集中在一个极窄频带内，在编解码潜空间中与“静音”和“人声”均形成最大几何分离。

#### 第二步：极小手算玩具例（$S_p = 16,\ W = 64,\ t \in \{24, 63, 80, 239\}$）

设提示长度 $S_p = 16$ 帧、KV 滑窗容量 $W = 64$ 帧、注意力头维 $d_h = 32$。提示帧键值围绕单位音色/角色锚点方向 $\mathbf{u}_{\mathrm{p}}$ 分布，后续对话帧键值为零均值上下文向量，而每步查询 $\mathbf{q}_t$ 保留指向 $\mathbf{u}_{\mathrm{p}}$ 的对齐分量。

- 当 $t = 24 < 64$ 与 $t = 63 < 64$ 时，窗口尚未溢出，FIFO 与 KV 钉住保留完全相同的索引集 $[0, t]$，提示注意力质量 $\alpha_{\mathrm{prompt}}$ 严格相等。实验 `E09-11` 测得两处注意力质量分别为 `0.718616` 与 `0.302610`，输出向量与锚点余弦达 `0.978935` 与 `0.870378`。
- 一旦跨过溢出边界到达 $t = 80 \ge 64$：FIFO 滑窗仅保留 $[17, 80]$，提示区间 $[0, 15]$ **全数被逐出**，$\alpha_{\mathrm{prompt}}^{\mathrm{FIFO}}$ 断崖归零（**`0.0`**），输出向量与目标音色锚点的余弦瞬间塌缩至 **`-0.121553`**（$t = 239$ 时为 `0.014141`）；而 KV 钉住保留 $[0, 15] \cup [33, 80]$，提示注意力质量稳稳保持在 **`0.323659`**（$t = 239$ 时仍为 **`0.271385`**），音色锚点余弦高达 **`0.865233`** 与 **`0.877110`**。

#### 第三步：零跳步数学推导与退化极限自检

记第 $t$ 步的可见 KV 索引集合为 $\mathcal{I}_t$（满足 $|\mathcal{I}_t| \le W$）。FIFO 滑窗与 PersonaPlex KV 钉住的索引集合分别定义为：

$$\mathcal{I}_t^{\mathrm{FIFO}} = \big\{\max(0,\, t - W + 1),\dots, t\big\}, \qquad \mathcal{I}_t^{\mathrm{pin}} = \underbrace{\{0,\dots, S_p - 1\}}_{\text{pinned prompt sink}} \cup \underbrace{\big\{\max(S_p,\, t - (W - S_p) + 1),\dots, t\big\}}_{\text{sliding dialogue window}} \tag{9-15}$$

单头缩放点积注意力的权重与提示区总注意力质量为：

$$a_{t,j} = \frac{\exp\!\big(\mathbf{q}_t^\top \mathbf{k}_j / \sqrt{d_h}\big)}{\sum_{m \in \mathcal{I}_t} \exp\!\big(\mathbf{q}_t^\top \mathbf{k}_m / \sqrt{d_h}\big)}, \qquad \alpha_{\mathrm{prompt}}(t) = \sum_{j \in \mathcal{I}_t \cap [0, S_p)} a_{t,j} \tag{9-16}$$

设提示区键与查询的平均缩放点积为 $\mu_p > 0$，常规对话区键与查询的平均缩放点积为 $\mu_d \approx 0$。当 $t \ge W$ 时：
- 在 FIFO 下，$\mathcal{I}_t^{\mathrm{FIFO}} \cap [0, S_p) = \varnothing$，故精确有 $\alpha_{\mathrm{prompt}}^{\mathrm{FIFO}}(t) \equiv 0$；
- 在 KV 钉住下，提示区 $S_p$ 帧始终在列，与 $W - S_p$ 帧近期对话竞争分母，其渐近提示注意力质量存在严格正下界：

$$\alpha_{\mathrm{prompt}}^{\mathrm{pin}}(t) \approx \frac{S_p \exp(\mu_p)}{S_p \exp(\mu_p) + (W - S_p)\exp(\mu_d)} = \frac{1}{1 + \frac{W - S_p}{S_p}\exp(\mu_d - \mu_p)} > 0 \tag{9-17}$$

接着剖析 **`440 Hz` 哨兵的频谱分离度**。对用户通道信号 $x^{(\mathrm{usr})}[n]$ 施加汉宁窗做离散傅里叶变换得功率谱 $P(f)$，定义 $440\ \mathrm{Hz}$ 窄带能量集中度 $C_{440}$ 与维纳频谱平坦度（几何均值比算术均值）$\mathrm{SF}$：

$$C_{440} = \frac{\sum_{|f - 440| \le 20} P(f)}{\sum_{f} P(f)}, \qquad \mathrm{SF} = \frac{\exp\!\left(\frac{1}{F}\sum_{f} \ln P(f)\right)}{\frac{1}{F}\sum_{f} P(f)} \tag{9-18}$$

在实验 `E09-12` 中，我们实测了三类信号的 $(C_{440}, \mathrm{SF})$ 与预填充期抢话概率：

- **室内低底噪静音**：$C_{440} = 0.00373$、$\mathrm{SF} = 0.57456$（近似白噪平坦），极易骗过全双工主干误以为用户停口，抢话概率高达 **`0.845765`**；
- **宽带共振峰人声**：$C_{440} = 0.000272$、$\mathrm{SF} = 0.033996$（多谐波宽带分布）；
- **`440 Hz` 纯正弦哨兵**：$C_{440} = \mathbf{0.999999}$、$\mathrm{SF} \approx 0.0$，在窄带能量特征上与静音及人声拉开近三个数量级差距，将预填充期抢话概率压低至 **`0.000611`**。

**退化极限自检**：在式 `(9-15)` 中，若令 $S_p = 0$（无提示钉住），则 $\mathcal{I}_t^{\mathrm{pin}} \equiv \mathcal{I}_t^{\mathrm{FIFO}}$，精确退化为普通滑动窗；若令 $W \to \infty$（无限上下文缓存），则两集合同样在有限 $t$ 内完全一致，说明 KV 钉住的本质是以可控的固定显存槽位 $S_p$ 换取有界窗口下的长程身份不衰减。

#### 第四步与第五步：图示导读与失效边界

![图48 PersonaPlex-7B 混合系统提示、KV Cache 永久钉住与 440 Hz 正弦波防抢话机制](../figures/fig48_ch09_personaplex_kv_prefill.png)

> **本节失效边界**：若业务场景把极长的多页 SOP 规则硬塞入混合系统提示（导致 $S_p$ 逼近甚至超过滑窗容量 $W$ 的一半），由式 `(9-15)` 可知留给实时对话上下文的有效窗口 $W - S_p$ 会被严重挤压，模型虽记住了音色与人设却会迅速遗忘用户两轮前刚说过的关键订单信息；此时应把长规则检索外移至异步后端大脑（第 10 章）。

<a name="sec-9-3-4"></a>

### 9.3.4 MiniCPM-o 4.5（`arXiv:2604.27393`）：9B 端侧 Omni-Flow 1 Hz 主动时分复用（TDM）

Moshi 与 PersonaPlex 仅处理双向语音，而当端侧设备（`<12 GB` 内存）需要**同时看见实时摄像头画面、听见麦克风人声并随时开口主动搭话**时，传统全模态大模型会陷入严重的**半双工阻塞**：一旦核心 LLM 开始自回归吐字，新到达的视频帧与音频帧只能排队干等 `<EOS>`。

OpenBMB 发布的 **MiniCPM-o 4.5**（9B 参数、`Apache-2.0` 开源）用 **Omni-Flow 时分复用（Time-Division Multiplexing, TDM）** 破解了这一瓶颈。其 9B 紧凑四模块栈将视觉与听觉压缩到极低词元速率：

- **视觉编码器（SigLIP2）**：实时视频帧（如 `1 fps`）经切片与 Resampler 压缩为每帧仅 **`64` 个视觉词元** $\mathbf{V}_k \in \mathbb{R}^{64 \times d}$；
- **音频编码器（Whisper-medium）**：`16 kHz` 输入转为 `50 Hz` 特征后经 MLP 做 $5\times$ 时间压缩，仅 **`10` 个音频词元/秒** $\mathbf{A}_k \in \mathbb{R}^{10 \times d}$；
- **核心统一主干（Qwen3-8B）**：在单一共享 KV Cache 中交错容纳视觉、听觉、文本与主动控制词元；
- **解耦语音解码头（CosyVoice2，`~0.3B`）**：接收主干隐状态与文本块，以 **`25 Hz` 单码本 FSQ**（$3^8 = 6{,}561$ 词表）经流式 Flow Matching 声码器异步合成 `24 kHz` 语音。

**Omni-Flow 1 Hz 主动 TDM 数学机制**：将连续墙钟切分为周期 $\Delta T = 1.0\ \mathrm{s}$ 的宏时间片 $k = 1, 2, \dots$（更细粒度子片毫秒边界 `[论文未公开]`）。每个时间片先打包当前 `1 s` 的异步音视频感知包 $\mathbf{I}_k = [\langle\mathrm{vis}\rangle, \mathbf{V}_k, \langle\mathrm{aud}\rangle, \mathbf{A}_k]$（共 $64 + 10 + 2 = 76$ 词元），**无论系统是否正在播报上一片语音，都在时间片边界无阻塞追加到 Qwen3-8B 的 KV Cache**，形成严格交错的统一时间轴：

$$\mathcal{S}_{1:K} = \Big[\, \mathbf{I}_1,\; \mathbf{O}_1,\; \mathbf{I}_2,\; \mathbf{O}_2,\; \dots,\; \mathbf{I}_k,\; \mathbf{O}_k \,\Big], \qquad g_k \in \big\{\langle\mathrm{SPEAK}\rangle,\; \langle\mathrm{LISTEN}\rangle\big\} \tag{9-19}$$

在每片 $\mathbf{I}_k$ 之后，Qwen3-8B 首先输出一枚 **`1 Hz` 主动门控词元 $g_k$**：

- 若 $g_k = \langle\mathrm{LISTEN}\rangle$：$\mathbf{O}_k = [\langle\mathrm{LISTEN}\rangle]$，若当前有在播语音且检测到用户打断则立即停止播放，否则安静继续看和听；
- 若 $g_k = \langle\mathrm{SPEAK}\rangle$：Qwen3-8B 迅速生成对应这 `1 s` 的文本与隐状态块，随即交棒给异步并行的 `0.3B` CosyVoice2 语音头流式渲染 `25` 个 FSQ 语音词元，主干立刻腾出手去接收下一秒的感知包 $\mathbf{I}_{k+1}$！

在实验 `E09-13` 中，我们追踪了 6 秒视频通话（门控序列 `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]`）：每片固定感知开销为 **`76` 词元**，6 秒累计主干 KV 仅 **`477` 词元**，解耦语音头累计产出 **`75` 个 FSQ 词元**；在 `50%` 说话占空比下，每分钟持续音视频通话的主干 KV 增长约 **`4,770` 词元/分钟**，配合滑窗 KV 管理（详见第 12 章 `llama.cpp-omni` 源码剖析）可稳健运行于 `<12 GB` 内存的端侧设备。

![图117 Moshi 同步双流时钟与 MiniCPM-o 4.5 1 Hz 主动时分复用（TDM）机制对比](../figures/fig117_concept_moshi_minicpm_tdm.png)

对比 **图 117** 可以一眼看清两种 L2 路线的结构分野：Moshi 用 `12.5 Hz`（$80\ \mathrm{ms}$）高频细粒度双流锁步换取极致听觉打断响应，但视频帧接入开销高；MiniCPM-o 4.5 用 `1 Hz` 主动 TDM 与解耦小语音头把音视频三模态打包进单主干 9B 端侧模型，尤其适合“边看屏幕/摄像头边主动提醒”的场景，但宏周期边界也决定了它对超短亚秒级抢话的反应略逊于 `80 ms` 锁步架构。

<a name="sec-9-3-5"></a>

### 9.3.5 SyncLLM、Freeze-Omni、SALMONN-omni 与 NemotronLabs VoiceChat

除上述三大主线外，四款极具针对性的代表模型分别攻克了**广域网 RTT 抖动**、**大语言模型灾难性遗忘**、**离散编解码瓶颈**与**全双工并行工具调用**四大工程难题：

1. **SyncLLM（`arXiv:2409.15594`，Meta AI & UW，EMNLP 2024）——墙钟同步分块与 RTT 吸收**：
   把预训练文本模型 Llama-3-8B 直接改造成全双工对话器，在序列中按固定墙钟节拍 $T_c \in [160, 240]\ \mathrm{ms}$ 插入同步词元，并在 `212k` 小时合成双工语料 + `2k` 小时真实通话上训练模型**同时前瞻预测双方未来 $L_a$ 块语音单元**。为保证广域网传输不卡顿，前瞻缓冲预算 $L_a T_c$ 必须覆盖单程网络延迟与服务端单块推理耗时之和：
   $$L_a \cdot T_c \ge \frac{\mathrm{RTT}}{2} + T_{\mathrm{infer}} \implies \mathrm{RTT}_{\max} = 2\big(L_a T_c - T_{\mathrm{infer}}\big) \tag{9-20}$$
   在实验 `E09-14` 中，取 $T_c = 200\ \mathrm{ms}$、$T_{\mathrm{infer}} = 45\ \mathrm{ms}$：当 $L_a = 1$ 时无卡顿最大容忍往返时延为 **`310.0 ms`**，若跨洲网络 RTT 升至 `420.0 ms` 将产生 **`55.0 ms`** 欠载停顿；将前瞻增至 $L_a = 2$ 则把无卡顿上限推升至 **`710.0 ms`**（代价是交互响应滞后增加 1 块）。
2. **Freeze-Omni（`arXiv:2411.00774`，Tencent / VITA-MLLM）——L1 冻结主干边车预测器**：
   端到端微调双流语音常导致基础文本智商大幅退化（“语音税”，第 1 章）。Freeze-Omni 选择把预训练 Qwen2 文本骨干**完全冻结**（$\nabla_{\theta_{\mathrm{LLM}}}\mathcal{L} = \mathbf{0}$），仅训练流式分块语音编码器、基于 TiCodec 的自回归语音解码器以及挂在分块隐状态上的 L1 显式状态分类头（区分继续听、开口说、遇打断停止）。实验 `E09-15` 验证了该机制在零文本梯度扰动（`llm_backbone_grad_norm = 0.0`）下仍可输出清晰三态决策，在 Full-Duplex-Bench v1 上实现了 `3.615/5` 的打断后语义连贯分（远超原生 Moshi 的 `0.765`），代价是分块等待导致平滑轮次延迟偏高（`0.953 s`）。
3. **SALMONN-omni（`arXiv:2505.17060`，ByteDance / 清华，NeurIPS 2025）——无编解码连续流与动态思考切换**：
   彻底抛弃在 LLM 词表里塞离散音频编解码词元的做法，用连续流式语音编码器与连续流式语音合成器直接桥接 LLaMA-3-8B，并借助内部动态 `thinking` 状态控制机制在连续表征流中无缝切换听、想、说三种模式，把轮次管理、回馈词、回声抵消与打断收束到同一套连续潜态循环之中。
4. **NemotronLabs VoiceChat（11B，`arXiv:2609.21967`，NVIDIA）——独立并行工具调用通道**：
   2024～2025 年原生全双工模型普遍有一个致命软肋：一旦要在时间锁死的音频流里插入 JSON 函数调用语法，发声节奏就会彻底撕裂，导致长时间死寂或格式崩坏。VoiceChat 以流式 Fast Conformer 为前端、混合 Mamba/Transformer 的 `Nemotron-Nano-9B` 为主干，把输出显式拆为三条**并行专用通道**——增量 RNN-T 用户转写轨、连续声码 TTS 解码轨，以及彼此隔离的**独立工具调用输出通道（Tool-Calling Output Channel）**。当后端查航班或调数据库耗时 $T_{\mathrm{tool}}$ 时，语音轨立刻自然播报垫话（时长 $T_{\mathrm{hold}}$），把原本串行暴露的冷场压低至：
   $$\Delta_{\mathrm{dead\text{-}air}}^{\mathrm{parallel}} = T_{\mathrm{TTFP}} + \max\!\big(0,\; T_{\mathrm{tool}} - T_{\mathrm{hold}}\big) \tag{9-21}$$
   在实验 `E09-15` 中，面对 $T_{\mathrm{tool}} = 1{,}400\ \mathrm{ms}$ 的外部工具调用，设 $T_{\mathrm{TTFP}} = 180\ \mathrm{ms}$、垫话 $T_{\mathrm{hold}} = 1{,}100\ \mathrm{ms}$：串行阻塞死寂长达 **`1,580.0 ms`**，而并行通道将感知冷场压至 **`480.0 ms`**（削减 **`69.62%`**）。在 Full-Duplex-Bench 上，VoiceChat-11B 更刷新了多项开源 SOTA：合成停顿 TOR 压至 **`0.153`**（CANDOR 真人停顿 **`0.255`**）、打断退让 **`100%`**、打断后 GPT-4o 连贯分 **`4.330/5`**，FDB v1.5 回馈词恢复率高达 **`93.0%`**。

> **关于全双工强化学习对齐的跨章边界提示**：单靠有监督微调（SFT）训练全双工模型往往面临“停顿克制”与“打断敏捷”此消彼长的拉锯；近期后训练框架（如 **DuplexPO**，`arXiv:2607.07148`）通过因子化动态奖励将“何时开口”的交互时机与“说什么内容”的语义质量解耦优化，使打断退让达到 `98.7%～100%` 且不损伤知识问答能力。遵循全书单源归口原则，音频强化学习的完整目标函数与策略梯度推导均归口后续章节，此处不展开任何 RL 公式`[详见第 11 章 §11.5 与附录 C §21.1]`。

---

<a name="sec-9-4"></a>

## 9.4 `[★★ 进阶选读]` 连续时间马尔可夫轮次风险率与语音活动预测（VAP）

离散五态机与启发式阈值适合快速工程落地，但如果我们追问一个更根本的数学问题——**“从停顿发生后的第 $t$ 毫秒起，对方继续开口与系统接话这两件互斥事件在任意未来时刻的概率究竟如何连续演化？”**——就需要引入**连续时间马尔可夫链（Continuous-Time Markov Chain, CTMC）**与自监督**语音活动预测（Voice Activity Projection, VAP）**。本节给出物理直觉、手算算例与核心方程，完整的转移半群收敛性、生成元谱分解与竞争风险极限严格证明请`[详见附录 C §21.5]`。

#### 第一步：物理与随机过程直觉

把任何时刻的对话双声道活动状态简化为一对二进制开关 $(A(t), B(t)) \in \{0,1\}^2$，共四个互斥物理状态：$0=(0,0)$ 双方静默、$1=(1,0)$ 仅用户在说、$2=(0,1)$ 仅系统在说、$3=(1,1)$ 双人重叠。想象每个状态门外都挂着几只独立的随机倒计时闹钟：每只闹钟以各自的**瞬时风险率（hazard rate）** $\lambda_{ij} \ge 0$ 滴答作响，哪只闹钟先响，对话就瞬间跳去对应状态。例如处在双方静默 $(0,0)$ 时，“用户继续说”（$\lambda_{01}$）与“系统开口接话”（$\lambda_{02}$）两只闹钟同时竞跑——这正是统计学中的**竞争风险（competing risks）**模型。

#### 第二步：极小手算玩具例（四态生成元 $\mathbf{Q}$ 与 $200\ \mathrm{ms}$ 演化）

设定一组贴合自然通话节拍的 $4 \times 4$ 瞬时转移速率矩阵 $\mathbf{Q}$（单位：$\mathrm{s}^{-1}$，对应实验 `E09-17`）：

$$\mathbf{Q} = \begin{pmatrix}
-4.5 & 1.5 & 3.0 & 0.0 \\
1.6 & -2.0 & 0.0 & 0.4 \\
1.4 & 0.0 & -2.2 & 0.8 \\
0.2 & 2.8 & 2.0 & -5.0
\end{pmatrix} \tag{9-22}$$

核验每一行之和均严格为 $0$。直接由对角元与非对角元即可纸笔手算两项核心物理量：

1. **各态期望驻留时长 $\mathbb{E}[T_i] = 1 / (-Q_{ii})$**：双方静默 $(0,0)$ 仅持续 $1/4.5 \approx \mathbf{0.222\ \mathrm{s}}$（恰好吻合 $200\ \mathrm{ms}$ TRP 间隙！）；用户独白平均 $1/2.0 = \mathbf{0.500\ \mathrm{s}}$；系统独白平均 $1/2.2 \approx \mathbf{0.455\ \mathrm{s}}$；双人重叠极不稳定，平均仅 $1/5.0 = \mathbf{0.200\ \mathrm{s}}$ 便迅速化解。
2. **首次跳转竞争风险概率 $R_{ij} = Q_{ij}/(-Q_{ii})$**：从静默 $(0,0)$ 离开时，系统率先接话的概率为 $3.0 / 4.5 = \mathbf{0.6667}$，用户续说概率为 $1.5 / 4.5 = \mathbf{0.3333}$；从双人重叠 $(1,1)$ 化解时，退让给用户（打断成功）的概率为 $2.8 / 5.0 = \mathbf{0.5600}$，回归系统（回馈穿越）的概率为 $2.0 / 5.0 = \mathbf{0.4000}$，双方同时闭嘴的尴尬退场概率仅 $0.2 / 5.0 = \mathbf{0.0400}$。

#### 第三步：零跳步柯尔莫哥洛夫前向方程与 VAP 离散投影推导

令行向量 $\mathbf{p}(t) = [p_0(t), p_1(t), p_2(t), p_3(t)]$ 表示时刻 $t$ 处于四态的概率分布。在极短步长 $\delta t \to 0^+$ 内，状态从 $i$ 跳至 $j \ne i$ 的概率为 $Q_{ij}\delta t + o(\delta t)$，留在原态 $i$ 的概率为 $1 + Q_{ii}\delta t + o(\delta t)$（其中 $Q_{ii} = -\sum_{j\ne i} Q_{ij}$）。按全概率公式展开 $\mathbf{p}(t + \delta t)$ 并移项取极限 $\delta t \to 0^+$：

$$\begin{aligned}
p_j(t + \delta t) &= p_j(t)\big(1 + Q_{jj}\delta t\big) + \sum_{i \ne j} p_i(t)\,Q_{ij}\delta t + o(\delta t), \\
\frac{d\mathbf{p}(t)}{dt} &= \lim_{\delta t \to 0^+} \frac{\mathbf{p}(t + \delta t) - \mathbf{p}(t)}{\delta t} = \mathbf{p}(t)\,\mathbf{Q}.
\end{aligned} \tag{9-23}$$

该线性常微分方程组（柯尔莫哥洛夫前向方程）的唯一矩阵指数解为：

$$\mathbf{p}(t) = \mathbf{p}(0)\exp(t\mathbf{Q}) = \mathbf{p}(0)\sum_{m=0}^{\infty} \frac{t^m}{m!}\,\mathbf{Q}^m \tag{9-24}$$

在实验 `E09-17` 中，我们以纯 NumPy 缩放平方（scaling-and-squaring）泰勒展开精确求解式 `(9-24)`，从刚进入 TRP 静默 $\mathbf{p}(0) = [1, 0, 0, 0]$ 出发：

- $t = 0.20\ \mathrm{s}$ 时，$\mathbf{p}(0.20) = [0.4724,\ 0.1711,\ 0.3278,\ 0.0287]$（系统接话概率已快速攀升至 `32.78%`）；
- $t = 0.50\ \mathrm{s}$ 时，$\mathbf{p}(0.50) = [0.2739,\ 0.2420,\ 0.4146,\ 0.0695]$；
- $t = 2.00\ \mathrm{s}$ 时接近稳态分布 $[0.2295,\ 0.2908,\ 0.3933,\ 0.0863]$。

全轨迹概率守恒最大误差仅 $3.77 \times 10^{-15}$，中心差分核验柯尔莫哥洛夫前向方程残差为 $8.04 \times 10^{-10}$。

**退化极限自检**：将四态简化为经典两态交替链 $\mathbf{Q}_2 = \begin{pmatrix}-a & a \\ b & -b\end{pmatrix}$，矩阵指数展开可闭式化简为 $p_0(t) = \frac{b + a e^{-(a+b)t}}{a + b}$；数值核验与闭式解析解在 $t = 0.40\ \mathrm{s}$ 处小数点后 6 位完全一致；且当 $t \to 0^+$ 时 $\exp(t\mathbf{Q}) = \mathbf{I} + t\mathbf{Q} + O(t^2)$，精确还原瞬时风险率定义。

**连接神经网络——语音活动预测（VAP，`arXiv:2205.09812`）**：真实对话的转移风险率 $\mathbf{Q}(t)$ 并非静态常数，而是强烈依赖当下语调、语速与语义上下文。Ekstedt 与 Skantze 将未来 $2.0\ \mathrm{s}$ 切分为 4 个非均匀时窗（`0.2 s, 0.4 s, 0.6 s, 0.8 s`），把双说话人各 4 窗的二值活跃状态编码为 $2^{2 \times 4} = 256$ 个离散联合投影类别。

模型直接用自监督立体声对话音频训练因果 Transformer，预测 256 类后验分布 $\mathbf{p}_{\mathrm{VAP}}(t) \in \Delta^{255}$。对 256 个状态按加权活跃度聚合，即可读出未来轮次切换概率 $P_{\mathrm{shift}}$ 与用户保持概率 $P_{\mathrm{hold}}$：

$$P_{\mathrm{shift}}(t) = \sum_{s \in \mathcal{S}_{\mathrm{sys}>\mathrm{usr}}} p_{\mathrm{VAP}, s}(t), \qquad P_{\mathrm{hold}}(t) = \sum_{s \in \mathcal{S}_{\mathrm{usr}>\mathrm{sys}}} p_{\mathrm{VAP}, s}(t) \tag{9-25}$$

在实验 `E09-18` 中，对 256 态投影分布验证互斥穷尽划分后，概率守恒精确为 **`1.0`**；在句尾 TRP 场景下 $P_{\mathrm{shift}} = \mathbf{0.9074}$ 压倒 $P_{\mathrm{hold}} = 0.0570$，而在句中保持场景下二者精确镜像翻转。这一思想后来直接启发了 Smart-Turn 与多流全双工模型的无标注预训练。

#### 第四步与第五步：进阶引用与失效边界

读者如需深入研读生成元 $\mathbf{Q}$ 的 Perron–Frobenius 平稳分布存在唯一性、半群性质 $\mathbf{P}(s+t)=\mathbf{P}(s)\mathbf{P}(t)$ 以及非齐次时变风险率（Inhomogeneous CTMC）的积分公式，请`[详见附录 C §21.5]`。

> **本节失效边界**：齐次 CTMC 假设各状态的离开速率与已经停留的时间无关（无记忆指数分布），但真实人类话语长度呈单峰对数正态分布而非指数衰减；因此齐次马尔可夫模型仅适合刻画亚秒级局部瞬时风险或作为解析基准，生产级轮次预测必须以神经网络（如 VAP 或全双工 Transformer）动态输出随历史上下文演化的时变风险率。

---

<a name="sec-9-5"></a>

## 9.5 全双工定量前沿、许可选型与 18 道零 GPU 练习

<a name="sec-9-5-1"></a>

### 9.5.1 Full-Duplex-Bench 定量前沿与“实现鸿沟（Realization Gap）”

严格遵循全书八要素性能口径（数据划分、条件、配置、指标、基线、统计、硬件、出处），下表汇总 **Full-Duplex-Bench v1 / v1.5** 的同协议对比矩阵。数据分别采自 `2503.04721` 表 III、PersonaPlex 表 2、`2609.21967` 与 FDB v1.5 公开复测，完整 FDB v2/v3 详表归口第 13 章：

- **数据与协议**：Full-Duplex-Bench v1（四维单轮自动化评测：合成停顿与 CANDOR 真人停顿、回馈词、平滑轮次、用户打断）与 FDB v1.5（重叠压力场景：回馈穿越恢复率 `BC-Through`、打断应答率 `Int. Ans.`）。
- **指标方向**：`Pause TOR`（$\downarrow$ 越低越克制）、`BC TOR`（$\downarrow$）、`BC JSD`（$\downarrow$）、`Smooth Turn TOR`（$\uparrow$）、`Smooth Lat.`（$\downarrow$ 秒）、`Int. TOR`（$\uparrow$）、`Int. GPT-4o`（$0$～$5$，$\uparrow$）、`Int. Lat.`（$\downarrow$ 秒）。

| 模型 | 一手来源与版本 | Pause TOR 合成 $\downarrow$ | Pause TOR CANDOR $\downarrow$ | BC TOR $\downarrow$ | BC JSD $\downarrow$ | Smooth Turn TOR $\uparrow$ | Smooth Lat. (s) $\downarrow$ | Int. TOR $\uparrow$ | Int. GPT-4o (0–5) $\uparrow$ | Int. Lat. (s) $\downarrow$ | FDB v1.5 补充指标 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **dGSLM**（无文本基线） | FDB v1 (`2503.04721`) | `0.934` | `0.935` | `0.691` | `0.934` | `0.975` | `0.352` | `0.917` | `0.201` | `2.531` | — |
| **Moshi (7B)** | FDB v1 (`2503.04721`) | `0.985` | `0.980` | `1.000` | `0.957` | `0.941` | `0.265` | **`1.000`** | `0.765` | **`0.257`** | — |
| **Freeze-Omni** | FDB v1 (`2503.04721`) | `0.642` | `0.481` | `0.636` | `0.997` | `0.336` | `0.953` | `0.867` | `3.615` | `1.409` | — |
| **Gemini Live**（v1 基线） | FDB v1 (`2503.04721`) | `0.255` | `0.310` | **`0.091`** | `0.896` | `0.655` | `1.301` | `0.891` | `3.376` | `1.183` | — |
| **NVIDIA PersonaPlex-7B** | `2602.06053` Tab. 2 + v1.5 | `0.584` | `0.662` | `0.327` | **`0.649`** | **`0.992`** | **`0.070`** | **`1.000`** | `4.210` | `0.400` | BC-through **`41.8%`**；Int. Ans. **`71.0%`** |
| **NemotronLabs VoiceChat (11B)** | `2609.21967`（H100） | **`0.153`** | **`0.255`** | — | — | `0.820` | `0.448` | **`1.000`** | **`4.330`** | `0.480` | BC Resumption **`93.0%`** |
| **MiniCPM-o 4.5 (9B)** | FDB v1.5（第三方复测） | — | — | — | — | — | — | — | — | — | BC-through **`52.0%`**；Int. Ans. **`66.0%`** |

![图49 Full-Duplex-Bench 轮次延迟、停顿克制（Pause TOR）与打断响应帕累托前沿](../figures/fig49_ch09_fullduplex_bench_frontier.png)

审视上表与 **图 49**（并对照实验 `E09-16` 的帕累托前沿审计），可以得出三条直击本质的架构洞察：

1. **快反 vs. 克制的根本权衡**：早期原生双流模型 **Moshi** 虽然打断退让达 `1.000`、延迟低至 `0.265 s`，却在停顿场景下几乎逢停必抢（`Pause TOR = 0.985`，`BC TOR = 1.000`），且打断后语义质量崩至 `0.765/5`。与之相反，早期的商业半双工偏向模型（如 Gemini Live v1 基线）停顿克制极佳（`Pause TOR = 0.255`），却付出了 `1.301 s` 的冷场代价。
2. **2026 年帕累托双子星**：实验 `E09-16` 在 `(Pause TOR, Smooth Latency)` 平面上检出由 **PersonaPlex-7B**（极致低延迟 **`0.070 s`**、极佳回馈节律 `JSD = 0.649`）与 **NemotronLabs VoiceChat-11B**（极强停顿克制 **`0.153`**、最高语义分 **`4.330`** 与 **`93.0%`** 回馈恢复率）共同构成 2026 年开源帕累托前沿。
3. **2026 年“实现鸿沟（Realization Gap）”诊断**：Lu 等人（`2606.19453`）、ICASSP HumDial（`arXiv:2604.21406`）与 *ConversationalVoice*（`arXiv:2609.08147`）共同指出：大量标榜全双工架构的模型在真实微妙重叠与“内容驱动主动插话”（例如发现用户念错日期时主动提醒）上依然脆弱，根本瓶颈不在骨干参数量，而在**高纯净、双声道隔离、含真实重叠与打断的人类自然对话训练语料极度稀缺**。

<a name="sec-9-5-2"></a>

### 9.5.2 开源组件四层许可雷区与全章失效边界总表

在生产环境拼装全双工栈时，算法指标过关只是第一步，必须同步核查**代码许可 × 权重许可 × 训练数据遗传许可 × 厂商绑定条款**（详见实验 `E09-18` 的商用合规筛选）：

| 组件名称 | 核心定位 | 代码 / 权重许可 | 生产部署合规结论 |
|---|---|---|---|
| **Silero VAD** | 声学语音活动检测（`~2 MB`） | `MIT` / `MIT` | **无限制商用首选**，零遥测、无框架锁死 |
| **Daily / Pipecat Smart-Turn v3** | 音频原生 EOT（`8 MB INT8`，23 语种） | `BSD-2-Clause` / `BSD-2-Clause` | **无限制商用首选**，不依赖 LiveKit 生态 |
| **LiveKit Turn Detector** | 文本 EOT（`396 MB INT8` Qwen2.5-0.5B） | 插件 `Apache-2.0` / 权重 **LiveKit 专属受限许可** | **厂商锁死风险**：仅允许在 LiveKit Agents 内使用，禁止独立部署或接入他方框架 |
| **TEN VAD / TEN Framework** | `10 ms` 超低延迟 VAD 与图运行时 | **Apache-2.0 附加非 OSI 限制条款** | **竞业与端侧限制**：含不得与 Agora 竞争及限制终端设备分发条款，须法务核准 |
| **NVIDIA PersonaPlex-7B** | 零样本角色/音色全双工双流模型 | `MIT` / **NVIDIA Open Model License** | **商用友好**（附 Moshi/Mimi 谱系 CC-BY-4.0 署名声明） |
| **MiniCPM-o 4.5 (9B)** | `<12 GB` 端侧 1 Hz 音视频全双工 | `Apache-2.0` / `Apache-2.0` | **商用友好**，适合端侧/私有化音视频实时助手 |

最后，下表收束本章六大核心机制的一句话可证伪失效边界与工程替代手段，供系统评审与线上排障速查：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|---|
| **固定声学 VAD 尾挂计时** | 单人清晰朗读或简单按键命令 | 当句末停顿与句中思考停顿时长分布重叠于 `300～650 ms` 时，固定阈值无法同时把误截断率压至 `<15%` 且延迟 `<300 ms` | 叠加音频原生 EOT（Smart-Turn v3）或语义-韵律自适应窗（式 `9-7`） |
| **二态 `LISTEN/SPEAK` 切换** | 严格半双工无回馈指令交互 | 面对用户 `200～400 ms` 附和“嗯/对”时必触发 `100%` 假打断冷场，面对句中犹豫必发生抢话碰撞 | 升级为 Lu 等人五态机（引入 `WAIT` 与 `DUAL` 态，式 `9-3`～`9-4`） |
| **无 AEC 扬声器外放打断** | 佩戴入耳式耳机或隔离声学环境 | 外放漏声大于 `-15 dB` 时，原始 VAD 在纯回声段即触发持续自打断死循环，通话彻底瘫痪 | 在客户端硬件边界串联 `AEC3 / NLMS`（式 `9-10`）+ 下游降噪/BVC |
| **未截断的快于实时播报** | `RTF >= 1.0` 逐帧同步合成 | 当 `RTF = 0.15` 提前合成 `8 s` 语音而用户在 `2 s` 打断时，超过 `70%` 的未播内容会成为幻影上下文诱发模型编造“我刚说过” | 记录实播毫秒 `audio_end_ms` 执行 `conversation.item.truncate` 回滚（第 10 章） |
| **FIFO 滑窗双流模型** | 极短会话（总帧数 $< W$） | 对话步数跨过滑窗上限 $W$ 后，系统提示注意力质量瞬间归零，音色与人设在后续轮次漂移消失 | 采用 PersonaPlex 永久 KV 钉住（式 `9-15`）+ 预填充 `440 Hz` 哨兵 |
| **无独立通道的原生 S2S 工具调用** | 纯闲聊或零外部 API 问答 | 在时间锁死音频流中串行执行 `>1 s` 外部查库会产生明显超 `1.5 s` 冷场或撕裂声学节奏 | 采用 VoiceChat 并行工具通道（式 `9-21`）或第 10 章小脑-大脑异步解耦 |

<a name="sec-9-5-3"></a>

### 9.5.3 18 道零 GPU 练习（E09-01 ～ E09-18）

以下 18 道练习均由纯 NumPy 零 GPU 确定性脚本实现，算法核位于 [`duplex_state_machine.py`](../codes/chapters/ch09/core/duplex_state_machine.py) 与 [`vad_eot_hangover.py`](../codes/chapters/ch09/core/vad_eot_hangover.py)，统一入口为 [`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py)，10 段双声道立体声试听由 [`generate_ch09_audio.py`](../codes/chapters/ch09/examples/generate_ch09_audio.py) 确定性合成。在仓库根目录运行以下命令可在 `0.5 s` 内完整核验全部 18 组数值结果与 10 段立体声 WAV：

```bash
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments
.venv/bin/python -m codes.chapters.ch09.examples.generate_ch09_audio --check
```

1. **`E09-01` 人类 TRP 轮次间隔分布与 Levinson 认知悖论**：在 $N = 2{,}000$ 轮跨语言间隔分布上验证众数落于 `212.5 ms`、中位数 `190.5 ms`、`0～400 ms` 占比 `77.0%`、负偏移重叠占比 `12.95%`；核验 $600\ \mathrm{ms}$ 规划期对应至少 `400.0 ms`（`66.67%`）前瞻预规划。
2. **`E09-02` 声学 VAD 施密特迟滞与尾挂延迟税**：在含 `80 ms` 塞音微断与 `240 ms` 句中停顿的语音序列上，验证 `20 ms / 100 ms / 260 ms` 三档尾挂依次将误切端点数从 `3` 降到 `2` 再收敛到 `1`，同步暴露 `260.0 ms` 尾挂税。
3. **`E09-03` 固定声学静音计时 vs. 语义/韵律自适应 EOT（ROC 对比）**：验证完整句自适应超时 `221.08 ms`（$320\ \mathrm{ms}$ 处触发）与犹豫停顿 `954.78 ms`（$420\ \mathrm{ms}$ 处保持）；在 $N = 400$ 重叠停顿基准上，验证 AUC 由 `0.5895` 跃升至 `0.9918`（`+0.4023`），误截断率从 `59.5%` 压至 `3.0%`，真完整句平均等待降至 `269.69 ms`。
4. **`E09-04` Deepgram Flux `EagerEndOfTurn` 投机预生成收益与取消算力账本**：在 $180\ \mathrm{ms}$ 提前窗与 $200\ \mathrm{ms}$ TTFT 下，核对 $p_{\mathrm{hit}} = 0.78$ 平均节省 `140.4 ms` 而浪费算力仅 `4.4%`；$p_{\mathrm{hit}} = 0.50$ 仍节省 `90.0 ms`（浪费算力 `10.0%`）。
5. **`E09-05` Lu 等人五态全双工 FSM vs. 朴素二态 VAD 全事件轨迹对比**：在含犹豫停顿、平滑交权、回馈词与真打断的 21 帧场景上，验证五态机完整遍历 `IDLE / LISTEN / WAIT / SPEAK / DUAL`，达成 `0` 次犹豫抢话、`1` 次回馈穿越与 `1` 次真打断退让，而朴素二态 VAD 发生 `2` 帧误抢话与 `1` 次回馈误中止。
6. **`E09-06` 四类重叠事件声学-语义判别**：验证温柔短回馈得分 `0.0801`（`CONTINUE_DUAL`）、陡峭强插话得分 `0.8554`（`YIELD_AND_ROLLBACK`）、远场旁白（`0.15`）与低谐波咳嗽瞬态（`0.05`）均判为 `IGNORE`。
7. **`E09-07` 扬声器回声自打断环路与 NLMS AEC 救场**：在延迟多径房间模型上验证未开 AEC 产生 `32` 帧虚假自打断；48 抽头 NLMS AEC 取得 **`27.76 dB`** ERLE，虚假自打断清零（`0` 帧）且保留 **`15` 帧**真实用户打断检出。
8. **`E09-08` 快于实时合成的幻影上下文陷阱与 `audio_end_ms` 回滚**：在 `RTF = 0.15`、`8,000 ms` 播报于 `2,000 ms` 被打断（清队列 `80 ms`）的算例上，验证 `audio_end_ms = 2080.0 ms` 精确保留前 `5` 个已听词、截除 `13` 个未播幻影词（防止 **`72.22%`** 幻影污染）。
9. **`E09-09` L0～L3 全双工架构延迟地板账本**：核对典型 L0 级联（`785.0 ms`）、投机优化 L0（`425.0 ms`）、L1 边车分块（`370.0 ms`）与 L2 Moshi（理论 `160.0 ms` / 实测 `200.0 ms`），量化 L2 对典型级联的 `3.92×` 延迟压缩。
10. **`E09-10` Moshi `12.5 Hz` 双流 RQ-Transformer 声学偏移与链式分解核验**：核对 $\Delta_a = 1 \to 160.0\ \mathrm{ms}$、$\Delta_a = 2 \to 240.0\ \mathrm{ms}$、单路 `1.1 kbps`、17 路并发流，以及时间主干文本项（`-5.860649`）与深度子网 8 码本和（`-21.886163`）相对联合对数似然的零残差（`0.0`）。
11. **`E09-11` `[★★]` PersonaPlex KV Cache 永久钉住 vs. FIFO 滑窗淘汰**：在 $S_p = 16, W = 64$ 追踪至 $t = 239$ 帧，验证跨窗后 FIFO 提示注意力质量塌缩至 `0.0`（锚点余弦跌至 `-0.121553 / 0.014141`），而 KV 钉住保持 `0.323659 / 0.271385` 注意力质量与 `0.865233 / 0.877110` 音色余弦稳定。
12. **`E09-12` `[★★]` PersonaPlex `440 Hz` 纯正弦用户哨兵频谱分离度**：验证 `440 Hz` 哨兵窄带集中度达 `0.999999`（远超静音 `0.00373` 与宽带人声 `0.000272`），将预填充抢话概率从静音时的 `0.845765` 抑制至 `0.000611`。
13. **`E09-13` MiniCPM-o 4.5 Omni-Flow `1 Hz` 主动 TDM 词元与 KV 账本**：核验每片 `76` 感知词元（`64` 视觉 + `10` 音频 + `2` 定界）、6 秒混合门控总 KV `477` 词元与解耦 CosyVoice2 `75` 个 FSQ 词元，以及 `50%` 说话占空比下每分钟 `4,770` 词元 KV 增速。
14. **`E09-14` SyncLLM（`arXiv:2409.15594`）同步分块前瞻与广域网 RTT 吸收界**：在 $T_c = 200\ \mathrm{ms}$、$T_{\mathrm{infer}} = 45\ \mathrm{ms}$ 下，核验 $L_a = 1$ 无卡顿极限为 `310.0 ms`（`420 ms` RTT 欠载 `55.0 ms`），$L_a = 2$ 将极限推升至 `710.0 ms`（`420 ms` RTT 零卡顿）。
15. **`E09-15` Freeze-Omni L1 零主干梯度状态头与 VoiceChat 并行工具通道减冷场**：验证 L1 侧头准确分类三态且主干梯度范数为 `0.0`；核算 VoiceChat 在 `1,400 ms` 外部工具调用中借 `1,100 ms` 并行垫话将冷场由 `1,580.0 ms` 压缩至 `480.0 ms`（削减 **`69.62%`**）。
16. **`E09-16` Full-Duplex-Bench 指标核算与帕累托前沿复现**：核对玩具对话的 `Pause TOR = 0.2`、`BC JSD = 0.0029`、`BC Resumption = 90.0%` 与 JSD 同一性零值检验，并从 5 款经核验旗舰模型中精确筛出 `PersonaPlex-7B` 与 `NemotronLabs-VoiceChat-11B` 双帕累托前沿。
17. **`E09-17` `[★★]` 四态连续时间马尔可夫链（CTMC）轮次风险率演化**：求解式 `(9-22)` 在 `0.20 / 0.50 / 2.00 s` 的概率分布，核对期望驻留时长 `[0.2222, 0.5000, 0.4545, 0.2000] s`、竞争风险转移概率 `0.6667 / 0.5600`，以及概率守恒误差 `3.77e-15` 与柯尔莫哥洛夫 ODE 残差 `8.04e-10`。
18. **`E09-18` VAP 256 态投影边际守恒与全双工栈四层许可合规筛查**：验证 256 态互斥穷尽划分概率守恒为精确 `1.0`、TRP 与保持场景精确镜像（`0.9074` vs. `0.0570`），并从 6 项主流组件中筛出无厂商锁死的 4 项洁净商用组合：`Silero-VAD`、`Smart-Turn-v3`、`PersonaPlex-7B` 与 `MiniCPM-o-4.5`。

---

## 延伸阅读与核心文献

1. Sacks, H., Schegloff, E. A., & Jefferson, G. (1974). *A Simplest Systematics for the Organization of Turn-Taking for Conversation*. *Language*, 50(4), 696–735.
2. Stivers, T., Enfield, N. J., Brown, P., et al. (2009). *Universals and Cultural Variation in Turn-Taking in Conversation*. *PNAS*, 106(26), 10587–10592.
3. Levinson, S. C. (2016). *Turn-Taking in Human Communication — Origins and Implications for Language Processing*. *Trends in Cognitive Sciences*, 20(1), 6–14.
4. Ekstedt, E., & Skantze, G. (2020). *TurnGPT: A Transformer-Based Language Model for Predicting Turn-Taking in Spoken Dialog*. Findings of EMNLP 2020, `arXiv:2010.10874`.
5. Ekstedt, E., & Skantze, G. (2022). *Voice Activity Projection: Self-Supervised Learning of Turn-Taking Events* (VAP). Interspeech 2022, `arXiv:2205.09812`.
6. Nguyen, T. A., Kharitonov, E., Copet, J., et al. (2023). *Generative Spoken Dialogue Language Modeling* (dGSLM). *TACL* 2023, `arXiv:2203.16502`.
7. Ma, Z., Song, Y., Du, C., et al. (2024). *Language Model Can Listen While Speaking* (LSLM). `arXiv:2408.02622`.
8. Veluri, B., Peloquin, B., Yu, B., Gong, H., & Gollakota, S. (2024). *Beyond Turn-Based Interfaces: Synchronous LLMs as Full-Duplex Dialogue Agents* (SyncLLM). EMNLP 2024, `arXiv:2409.15594`.
9. Défossez, A., Mazaré, L., Orsini, M., et al. (2024). *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue*. Kyutai, `arXiv:2410.00037`.
10. Zhang, Q., Cheng, L., Deng, C., et al. (2024). *OmniFlatten: An End-to-End GPT Model for Seamless Voice Conversation*. `arXiv:2410.17799`.
11. Wang, X., Li, Y., Fu, C., et al. (2024). *Freeze-Omni: A Smart and Low Latency Speech-to-Speech Dialogue Model with Frozen LLM*. `arXiv:2411.00774`.
12. Liao, et al. (2025). *FlexDuo: A Pluggable Full-Duplex Control Module for Spoken Dialogue Systems*. `arXiv:2502.13472`.
13. Li, C., et al. (2025). *Mind the Gap! Static and Interactive Evaluations of Large Audio Models*. ACL 2025, `arXiv:2502.15919`.
14. Lin, G.-T., et al. (2025). *Full-Duplex-Bench: A Benchmark to Evaluate Full-Duplex Spoken Dialogue Models on Turn-Taking Capabilities* (`arXiv:2503.04721`); *Full-Duplex-Bench-v2* (`arXiv:2510.07838`); *Full-Duplex-Bench-v3* (`arXiv:2604.04847`).
15. Kyutai Labs (2025). *MoshiVis: Teaching Speech Models to Converse about Images*. `arXiv:2503.15633`.
16. Shi, Y., et al. (2025). *Voila: Voice-Language Foundation Models for Real-Time Autonomous Interaction and Voice Roleplay*. `arXiv:2505.02707`.
17. Yu, W., Tang, C., Sun, G., et al. (2025). *SALMONN-omni: A Codec-Free LLM for Full-Duplex Speech Understanding and Generation*. NeurIPS 2025, `arXiv:2505.17060`.
18. Zhang, S., et al. (2025). *Stream-Omni: Simultaneous Multimodal Interactions with Large Language-Vision-Speech Model*. `arXiv:2506.13642`.
19. Roy, R., et al. (2026). *PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models*. NVIDIA, `arXiv:2602.06053`.
20. OpenBMB Team (2026). *MiniCPM-o 4.5 Technical Report: Simultaneous Seeing, Listening, and Speaking on Edge Devices via Omni-Flow TDM*. `arXiv:2604.27393`.
21. *HumDial: Human-like Spoken Dialogue Challenge at ICASSP 2026* (`arXiv:2604.21406`); *ConversationalVoice* (`arXiv:2609.08147`).
22. Lu, et al. (2026). *Speaking While Listening: A Survey and Empirical Audit of Full-Duplex Spoken Dialogue Systems*. `arXiv:2606.19453`.
23. *DuplexPO: Decoupling When to Speak and What to Say in Full-Duplex Spoken Dialogue Models via Reinforcement Learning* (2026). `arXiv:2607.07148`.
24. NVIDIA NemotronLabs (2026). *NemotronLabs VoiceChat: Full-Duplex Spoken Dialogue with Parallel Tool Calling*. `arXiv:2609.21967`.
