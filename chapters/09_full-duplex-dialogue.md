# 第 9 章 · 全双工对话、轮次预测与自然打断

🌐 **简体中文** ｜ [English](../chapters_en/09_full-duplex-dialogue.md)

> **预计阅读耗时**：主干精读 **40 分钟** ｜ 含立体声双轨听辨与 `toy07` 实操 **65 分钟**
>
> **LLM 工程师快速差分通道**：如果你习惯了“用户按回车 $\to$ 模型生成完 $\to$ 下一轮”的文本聊天范式，全双工口语交互有 **4 个彻底反直觉的系统反转**——
> 1. **200 ms 认知悖论（§9.1）**：真人接话间隔只有 `~200 ms`，但大脑组织语言要 `~600 ms`，双方必须在对方还没闭嘴时就并行思考；
> 2. **静音计时的空可行域（§9.2）**：句中思考停顿和句末结束在纯能量 VAD 眼里长得一模一样，固定阈值无法兼顾“不抢话”和“不冷场”，还必须照顾长达 `1～2 s` 的口吃静默阻塞；
> 3. **高维储物柜叠加（§9.3）**：原生双流模型把 17 路音频和文本嵌入直接相加进单个向量，靠 `4,096` 维空间的近似正交“储物柜”零串台，一举省掉 `289×` 注意力开销；
> 4. **实现鸿沟（§9.5）**：单项基准好看远远不够，连续通话必须同时守住停顿克制、回馈不断流、真插话退让与语义连贯四个维度。

把口语对话当成“套上语音外壳的回合制文本聊天”，是语音助手听起来像对讲机的总根源。前面八章打通了声学表征、单流听说与音视频生成；本章正式开启第三部分“实时对话与智能体系统篇”，在不依赖任何强化学习公式的前提下，直面实时通话最难的一道门槛——**如何让模型像真人打电话一样一边听、一边说，在 200 毫秒节拍内完成轮次交接、礼貌附和与自然打断**。本章建立的五态状态机直接支撑[第 10 章](10_voice-agent-engineering.md)的实播回滚，随后成为[第 13 章 §13.3.1 DuplexPO](13_audio-reinforcement-learning.md#sec-13-3-1)的优化目标。

> **前置门槛与工具入口**：本章属于 **关卡 2b（Gate 2b）**，默认读者已了解第 3 章 Mimi `12.5 Hz` 编解码器与第 6 章多流自回归主干；零依赖第 11～13 章公式。仓库保留历史兼容目录映射，**本章（第 9 章）代码核位于 `codes/chapters/ch11/`**（[`duplex_state_machine.py`](../codes/chapters/ch11/core/duplex_state_machine.py)、[`vad_eot_hangover.py`](../codes/chapters/ch11/core/vad_eot_hangover.py) 与 [`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py)），直接运行 `.venv/bin/python scripts/omni_lab.py run E09-YY --trace` 即可按现行章号自动路由。动手体感先开 [Lab 4 · 全双工五态状态机与延迟实验室](../assets/readme/lab/lab04_duplex_latency_bargein.html)，或用 `.venv/bin/python scripts/omni_lab.py toy 07` 听一遍 10 秒可听崩塌微玩具；工程手册见 [`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)、[`HB-07`](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) 与 [`replay-duplex.md`](../docs/replay-duplex.md)。

> **最小操作指标盒 #4（先认四条通话礼仪，再对号入座评测缩写；完整协议见[第 15 章](15_evaluation-benchmarks-selection.md)）**
>
> 1. **“我停顿想词，你别抢话” $\to$ 停顿接管率 $\mathrm{Pause\ TOR}\ (\downarrow)$**：用户在句中犹豫停顿时，系统误以为说完并抢占话语权的比例（越低越克制）。
> 2. **“我轻应一句‘嗯’，你别卡壳” $\to$ 回馈词指标组**：$\mathrm{BC\ TOR}\ (\downarrow)$ 测把用户附和误判成抢话的比例；$\mathrm{BC\ JSD}\ (\downarrow)$ 测相对真人附和节律的散度；$\mathrm{BC\ Resumption}\ (\uparrow)$ 测跨过附和流畅续说的比例。
> 3. **“我刚说完，你利落接上” $\to$ 平滑轮次指标**：$\mathrm{Smooth\ Turn\ TOR}\ (\uparrow)$ 测正常交权接话率；**轮次切换延迟** $\Delta_{\mathrm{turn}}\ (\downarrow)$ 测用户末音素到系统首音素的间隔。
> 4. **“我插话改口，你立刻让路” $\to$ 打断管理指标**：$\mathrm{Interruption\ TOR}\ (\uparrow)$ 测真插话时的退让率；$\Delta_{\mathrm{int}}\ (\downarrow)$ 测退让后切入新意图的耗时；**语义连贯分**（`0–5`，$\uparrow$）测打断后回答是否切题。
> 5. **评测底线**：*Mind the Gap!*（`arXiv:2502.15919`）指出 20 项静态基准对交互偏好的预测力有限；全双工交接必须双声道同钟录制并精确对齐时刻。

### 本章核心符号速查

| 符号 | 含义与工程角色 | 单位 / 取值范围 |
|---|---|---|
| $\Delta_{\mathrm{TRP}},\ T_{\mathrm{plan}},\ T_{\mathrm{lead}}$ | 人类众数接话间隙、大脑规划耗时、前瞻提前量 | `ms`；典型 `200 / 600 / 400 ms` |
| $s_t,\ v^{(\mathrm{usr})}_t,\ r^{(\mathrm{sys})}_t$ | 五态状态、用户声学活跃标志、系统待播余量 | 五态之一；`{0,1}`；非负整数帧 |
| $c^{\mathrm{wait}}_t,\ c^{\mathrm{ov}}_t,\ c^{\mathrm{int}}_t$ | 犹豫等待、总重叠、连续高打断意图帧计数器 | 非负整数帧；上限 $K_{\mathrm{wait}}, K_{\mathrm{bc}}, K_{\mathrm{int}}$ |
| $S_{\mathrm{barge}},\ D_{\mathrm{ov}},\ g_{\mathrm{onset}}$ | 综合抢话打断得分、重叠时长、起音能量斜率 | `[0,1]`；`ms`；`dB/100ms` |
| $\Delta_{\mathrm{hang}},\ N_{\mathrm{hang}},\ H_{\mathrm{ms}}$ | 尾挂延迟税、尾挂保持帧数、VAD 帧移时长 | `ms`；非负整数；`ms` |
| $p_{\mathrm{eot}},\ \tau_{\mathrm{end}},\ \gamma$ | 综合话轮完成概率、自适应静音窗、曲率指数 | `[0,1]`；`[τ_min, τ_max] ms`；$\gamma > 0$ |
| $f_r,\ \Delta_a,\ W_t,\ \tilde{c}^{(s)}_{t,q}$ | 帧率、声学码本偏移、内心独白文本、双流错位码元 | `12.5 Hz`；`{1,2}`；离散 token / 码元 |
| $\mathbf{I}_k,\ \mathbf{O}_k,\ g_k$ | `1 Hz` TDM 视听感知包、输出块与主动门控 token | `76` 感知 token；`{"<SPEAK>","<LISTEN>"}` |
| $L_a,\ T_c,\ \mathrm{RTT}_{\max}$ | SyncLLM 前瞻块数、同步块长、最大无卡顿往返时延 | 正整数；`160–240 ms`；`ms` |

---

<a name="sec-9-1"></a>

## 9.1 一通 5 秒改签电话：从两态撞车到五态全双工

别急着背状态机定义。先戴上耳机，把秒表归零，一镜到底走完一通只有 **5 秒钟** 的真实航班改签电话——左耳是旅客，右耳是语音助手。你会亲眼看到一套传统的“听/说两态机”（`LISTEN / SPEAK`）怎样在短短 5 秒内连续撞车两次，又是怎样一步步被逼出 **`WAIT`** 与 **`DUAL`** 两个核心房间的：

```text
秒表   0.0s          0.9s    1.3s    1.6s  1.8s              2.8s  3.1s       3.8s   4.0s      5.0s
左耳   "把明天去上海的航班改到……" [停顿400ms] "上午十点。"          "嗯嗯。"          "等等，改周三！"
(旅客)                       ^ 句法未闭合!    ^ 句尾落调(TRP)      ^ 轻声附和        ^ 高能急促插话
                             |               |                    |                 |
两态机:                  [1.2s 抢话撞车!]    (错过节奏)      [2.9s 误停冷场!]    (卡死滞留)
五态机:  IDLE -> LISTEN ---> [WAIT 缓冲室] -> LISTEN -> SPEAK ---> [DUAL 观察室] -> SPEAK -> [DUAL] -> LISTEN(170ms退让)
```

- **第 1 次撞车（`0.9–1.3 s` · 句中犹豫逼出 `WAIT` 房间）**：旅客说到“把明天去上海的航班改到……”，脑子里过了一遍行程，停顿了 `400 ms` 才接上“上午十点”。只有 `LISTEN / SPEAK` 两个状态的老系统，静音满 `300 ms` 就迫不及待推门切进 `SPEAK` 抢话，结果 `1.2 s` 迎头撞上旅客续说的“上午十点”，双方瞬间重叠尬住。**为了不抢话也不死等，系统必须多修一间 `WAIT` 静默缓冲室**：停顿先观察，只要语义还没闭合就按兵不动，旅客一续说立刻零摩擦滑回 `LISTEN`；直到 `1.6 s` 句法完整、尾音降调，才在 `1.8 s`（间隔仅 `200 ms`）利落切进 `SPEAK`。
- **第 2 次撞车（`2.8–3.1 s` · 轻应“嗯嗯”逼出 `DUAL` 房间）**：系统正顺畅播报“好的，明早十点的航班已为您查到，票价……”，旅客在 `2.8 s` 礼貌地轻声应了一句“嗯嗯”表示自己在听。老系统的麦克风一听见人声就粗暴掐断播音，好端端一句播报硬生生拦腰斩断。**于是必须再修一间 `DUAL` 并行观察室**：系统先继续播着别停嘴，同时在后台听清这声“嗯嗯”短促平缓、词表又像回馈词，等 `3.1 s` 旅客收声就平滑滑回 `SPEAK` 不断流。
- **果断让路（`3.8–4.0 s` · 真实抢话清队列退让）**：到 `3.8 s`，旅客突然抬高音量急促插话“等等，改周三！”。起音能量陡升、持续超过确认帧数，`DUAL` 观察室当场拍板：这不是礼貌附和，而是真改口！系统在 `200 ms` 内立刻收声、清空播放队列并回滚历史，退回 `LISTEN` 接住新需求。

这短短 5 秒，几乎囊括了全双工对话工程的全部核心命题。接下来，我们把刚才这通电话背后的声学物理学、架构分级和状态机方程逐一拆透。

<a name="sec-9-1-1"></a>

### 9.1.1 人类 `200 ms` 接话悖论：为什么必须边听边想

会话分析（Sacks 等，1974）把上例里“把明天去上海的航班改到……上午十点”这样语义完整的片段称为**轮次构造单元（TCU）**，把它的合法结尾称为**转换相关位置（TRP）**。人类听出 TRP 靠三条平行线索：**句法闭合**（“改到……”缺宾语，静音再久也不是 TRP）、**韵律落调**（句末常带自然降调、末音节拉长与轻微声带嘎裂 `creaky voice`），以及**语用完整**。

Stivers 等人（2009，*PNAS*）统计了全球 10 种语言的自然对话，发现跨语言的**众数交接间隙（分布主峰）稳稳落在约 `200 ms`**，甚至有 `10%～15%` 的轮次带轻微负偏移（对方尾音还没落完，接话人已经提前开口）。这就引出了 Levinson（2016）著名的 **`200 ms` 认知悖论**：人脑从听懂意图、选词到编排音系，光是语言规划就要 **`~600 ms`**（算上声带起振余量约 `650 ms`）。如果等到对方彻底闭嘴再动脑筋，被动反应延迟远大于 `200 ms`：

$$\Delta_{\mathrm{reactive}} \ge T_{\mathrm{plan}} + T_{\mathrm{init}} \approx 600\ \mathrm{ms} \gg \Delta_{\mathrm{TRP}} \approx 200\ \mathrm{ms} \tag{9-1}$$

因此，无论是真人还是原生全双工模型，唯一的出路都是在对方还在说最后几个字时，提前 $T_{\mathrm{lead}}$ 毫秒在后台并发预规划回复：

$$T_{\mathrm{lead}} = T_{\mathrm{plan}} + T_{\mathrm{init}} - \Delta_{\mathrm{TRP}} \tag{9-2}$$

心算一下就一目了然：按简化口径（$T_{\mathrm{init}}=0$），大脑必须提前 `600 - 200 = 400 ms` 起跑（占规划耗时的三分之二）；计入 `50 ms` 发声起动余量，则须提前 `450 ms` 起跑（`E09-01` 在 `2,000` 轮跨语言分布上复现中位数 `191 ms`，`0～400 ms` 占 `77%`，负偏移提前重叠占 `13%`）。当然，遇到需要临时查账或复杂心算的问题，即便真人也没法 `200 ms` 脱口而出，而是先抛一句“嗯……让我想一下”占住话轮——这正是第 10 章异步垫话的生物学原型。

![图45 人类跨语言轮次转换间隔（TRP）分布与 600 ms 预规划认知悖论](../figures/fig45_ch09_trp_human_gap_hist.png)

图 45 左栏把四代系统的交接速度钉在了人类分布直方图上：`L2` 原生双流（`265 ms`）紧贴真人主峰，`L1` 边车（`520 ms`）滑出主峰，而 `L0` 传统级联（`1,050 ms`）直接冲破右端 **`1,000 ms` 掉线疑虑红线**——一旦静默超过 1 秒，人类会下意识追问“喂？在听吗？”，随即与迟到的回复迎面相撞。右栏则揭示秘密：原生全双工把思考藏在了 $t < 0$（用户还没闭嘴的时段），停口后只暴露极短的发声段。面对面交谈还会叠加眼神与点头（如 Meta Seamless Interaction，`arXiv:2506.22554`，视觉具身延伸见[第 19 章](19_embodied-av-avatars-gui-agents.md)）。

<a name="sec-9-1-2"></a>

### 9.1.2 全双工控制面下沉光谱：`L0～L3` 四层架构

工业界常把“可打断级联”和“原生双流网络”混称全双工。Lu 等人（2026，`arXiv:2606.19453`，EMNLP 2026）按**控制面落在软件栈哪一层**，把全双工清晰划成四级光谱，并用“时序 $T$ × 意图 $I$ × 系统响应 $R$”取代模糊的二分类：

- **`L0`（外置工程控制层）**：语言模型本身仍是半双工，靠外挂 VAD、EOT、AEC 与清队列拼出打断（如 LiveKit / Pipecat 级联）。胜在可观测、护栏稳，但跳数多且转写丢失副语言。
- **`L1`（专用状态预测层）**：冻结语言主干，在隐状态上挂分类头（Freeze-Omni，`2411.00774`）或在外部用滑窗预测听说动作（FlexDuo，`2502.13472`）。
- **`L2`（token/块级同步双流层）**：在同一条时间轴上把用户音频流和系统输出流并排建模——如 `12.5 Hz` 锁步双流 Moshi / PersonaPlex、`1 Hz` 主动时分复用 MiniCPM-o 4.5，以及免码本连续块流 SALMONN-omni（`2505.17060`）。
- **`L3`（连续共享对话潜状态层）**：双方不再按固定拍子往纸上轮流写离散 token，而是共用一块连续刷新的隐状态黑板实时演化意图；目前仍处前沿探索期。

![图116 全双工 L0～L3 控制面下沉光谱与五态交互状态机（含 WAIT 到 LISTEN 回切）](../figures/fig116_concept_l0_l3_duplex_levels.png)

图 116 上栏展示控制面从左往右逐级下沉进神经网络的过程（延迟从 `550–1,200 ms` 一路压进 `80 ms` 锁步级），下栏则把我们开篇那通 5 秒电话里的五间房画成了标准转移图：沿着 `① 起音 → ② 短停顿入 WAIT → ③ EOT 闭合入 SPEAK → ④ 插话入 DUAL` 走完主线，既保留蓝色虚线 `WAIT → LISTEN` 的零抢话回切，也保留绿色弧线 `DUAL → SPEAK` 的回馈穿越。

<a name="sec-9-1-3"></a>

### 9.1.3 五态状态机转移与四类重叠事件判别

把刚才 5 秒电话里的五间房写成可落地的确定性代码，只需要三支按帧更新的计数器充当**双保险**：

- **犹豫等待 $c^{\mathrm{wait}}_t$**：处于 `LISTEN/WAIT` 且用户静默时加 `1`，用户一续说就归零；触顶 $K_{\mathrm{wait}}$ 强制交权，防长静默死等。
- **总重叠 $c^{\mathrm{ov}}_t$**：处于 `SPEAK/DUAL` 且用户出声时加 `1`，用户收声归零；超过常规回馈上限 $K_{\mathrm{bc}}$（如 `6` 帧 = `480 ms`）强制退让保底，防意图漏判霸麦。
- **连续强打断 $c^{\mathrm{int}}_t$**：重叠期间打断意图达标（$p^{\mathrm{int}}_t \ge \theta_{\mathrm{int}}$）加 `1`，否则归零；连满 $K_{\mathrm{int}} = 2$ 帧才触发退让回滚，挡住单帧偶发杂音。

从空闲 `IDLE` 起步，一听见用户活跃 $v^{(\mathrm{usr})}_t = \mathbb{I}[p^{(\mathrm{usr})}_t \ge \theta_{\mathrm{vad}}] = 1$ 就进 `LISTEN`。在 `LISTEN` 或 `WAIT` 内（逻辑符 $\lor$ 读作“或者”）：

$$
s_{t} = \begin{cases}
\mathrm{LISTEN}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 1, \\
\mathrm{SPEAK}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ \big(p_{\mathrm{eot},t} \ge \theta_{\mathrm{eot}} \lor c^{\mathrm{wait}}_t \ge K_{\mathrm{wait}}\big), \\
\mathrm{WAIT}, & s_{t-1}\in\{\mathrm{LISTEN},\mathrm{WAIT}\},\ v^{(\mathrm{usr})}_t = 0,\ p_{\mathrm{eot},t} < \theta_{\mathrm{eot}},\ c^{\mathrm{wait}}_t < K_{\mathrm{wait}}.
\end{cases} \tag{9-3}
$$

而在 `SPEAK` 或 `DUAL` 内，未中止时每帧扣减系统待播余量 $r^{(\mathrm{sys})}_t = \max(0, r^{(\mathrm{sys})}_{t-1} - 1)$，按三条优先级仲裁：先判强插或总重叠超时（立清队列回滚退 `LISTEN`）；未触线且还有余量就留在 `DUAL` 边听边说；用户一停声就看余量顺回 `SPEAK` 或 `IDLE`：

$$
s_{t} = \begin{cases}
\mathrm{LISTEN}\ (\text{flush + rollback}), & v^{(\mathrm{usr})}_t = 1,\ \big(c^{\mathrm{int}}_t \ge K_{\mathrm{int}} \lor c^{\mathrm{ov}}_t > K_{\mathrm{bc}}\big), \\
\mathrm{DUAL}\ (\text{keep speaking}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{LISTEN}\ (\text{speak ended}), & v^{(\mathrm{usr})}_t = 1,\ c^{\mathrm{int}}_t < K_{\mathrm{int}},\ c^{\mathrm{ov}}_t \le K_{\mathrm{bc}},\ r^{(\mathrm{sys})}_t = 0, \\
\mathrm{SPEAK}\ (\text{BC-through}), & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t > 0, \\
\mathrm{IDLE}, & v^{(\mathrm{usr})}_t = 0,\ r^{(\mathrm{sys})}_t = 0.
\end{cases} \tag{9-4}
$$

在 `E09-05` 的 `12.5 Hz`（`80 ms`/帧）仿真里，这套五态机把开篇故事跑得严丝合缝：`320 ms` 句中犹豫稳守 `WAIT` 实现 **`0` 次误抢**（二态基线抢了 2 帧），`240 ms` 轻声“嗯”平稳走完 `SPEAK → DUAL → SPEAK` 零断流（二态基线当场掐断），遇到强插“等等”连续 2 帧达标后立刻清队列退回 `LISTEN`。如果令 $K_{\mathrm{wait}}=0,\ K_{\mathrm{int}}=1,\ \theta_{\mathrm{int}}=0$，`WAIT` 与 `DUAL` 消失，式 `(9-3)–(9-4)` 就退化回了容易撞车的朴素二态机。

那么送进式 `(9-4)` 的打断意图分怎么在低算力下算准？关键在于先分清纯能量 VAD 眼里几乎一样的**四类重叠事件**：礼貌附和“嗯/对”（短促平缓）、真实抢话“等等”（急促持续）、咳嗽/拍桌（非周期冲击）与远场旁白（低近场信噪比）。先过两道廉价物理硬门控——**谐波度 $\eta_{\mathrm{harm}} < 0.35$**（声带周期振动在频谱上呈整齐梳齿，咳嗽拍桌不成梳状，直接判 `0.05` 放行）和 **近场 $\mathrm{SNR} < 3.0\ \mathrm{dB}$**（远场旁白直接判 `0.15` 放行）；通过后再把持续时长 $D_{\mathrm{ov}}$（`250～600 ms` 映射至 `0～1`）和起音斜率 $g_{\mathrm{onset}}$（`6～20 dB/100ms` 映射至 `0～1`）与非回馈词概率加权合并（阈值 `0.55`）：

$$S_{\mathrm{barge}} = 0.40\,f_{\mathrm{dur}}(D_{\mathrm{ov}}) + 0.25\,f_{\mathrm{slope}}(g_{\mathrm{onset}}) + 0.35\,\big(1 - p_{\mathrm{lex\text{-}bc}}\big) \tag{9-5}$$

其中 $f_{\mathrm{dur}}(D_{\mathrm{ov}}) = \mathrm{clip}\!\left(\frac{D_{\mathrm{ov}} - 250}{350}, 0, 1\right)$，$f_{\mathrm{slope}}(g_{\mathrm{onset}}) = \mathrm{clip}\!\left(\frac{g_{\mathrm{onset}} - 6}{14}, 0, 1\right)$。按 `E09-06` 验算：轻声回馈“嗯”（`280 ms`、`7 dB/100ms`、回馈先验 `0.92`）只得 **`0.08`**（远低于 `0.55`，续讲）；强插“等等”（`520 ms`、`18 dB/100ms`、先验 `0.05`）高达 **`0.86`**（果断退让）；远场旁白与咳嗽在硬门控处直接被拦在门外。唯一能穿透这两道物理门控的“伪装者”是**未消除的扬声器回声**——因为它本来就是高谐波、近场的清晰人声，所以 §9.2.3 必须前置回声消除（AEC）。

![图46 全双工五态机（IDLE/LISTEN/WAIT/SPEAK/DUAL）时间轴与状态转移轨迹](../figures/fig46_ch09_duplex_fsm_timeline.png)

![图118 非打断性回馈词（Backchannel）与抢话打断（Barge-In）的声学语义判别机制](../figures/fig118_concept_backchannel_vs_bargein.png)

对照图 46 的镜像波形和图 118 的分流机制，建议此刻直接展开下方的 Lab 4，再戴上双耳耳机听一遍 **Audio Pack v2 真实双轨立体声实战组**与经典对照 WAV（左耳 `Ch0` 是用户，右耳 `Ch1` 是助手，试听前请调低音量）：

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1" data-sim-title="Lab 4 互动微模拟器：全双工五态 FSM、回馈穿越与延迟瀑布">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 4 全双工五态状态机与延迟瀑布实验室
      <span class="sim-embed-sub">切换 1,150 ms 级联与 320 ms 原生双工、三个端点预设，拖动 VAD 静音等待与 RTT 滑块观察 WAIT / DUAL 转移</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

| 立体声实战试听（左耳 `Ch0` 用户 / 右耳 `Ch1` 助手） | 听辨焦点（把 5 秒故事听进耳朵里） |
|---|---|
| [`duplex_backchannel_hold_stereo.wav`](../assets/audio/v2/scenes/duplex_backchannel_hold_stereo.wav)（Audio Pack v2） | 左耳 `1.4 s` 轻应“嗯嗯”，右耳稳守 `DUAL` 一气呵成播完订单进度 |
| [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav)（Audio Pack v2） | 左耳 `1.5 s` 强插“等等，改地址！”，右耳仅用 **`170 ms`** 收声退让并改答 |
| [`duplex_echo_self_interrupt_stereo.wav`](../assets/audio/v2/scenes/duplex_echo_self_interrupt_stereo.wav)（Audio Pack v2） | 左麦无真人发声，仅漏入 `+45 ms / -8 dB` 扬声器回声，触发右耳两次自打断 |
| [ch11_01_smooth_trp_200ms.wav](../codes/chapters/ch11/audio/ch11_01_smooth_trp_200ms.wav) vs [ch11_02_sluggish_vad_1200ms.wav](../codes/chapters/ch11/audio/ch11_02_sluggish_vad_1200ms.wav) | 对比 `200 ms` 自然接拍 vs `1,200 ms` 对讲机冷场 |
| [ch11_03_hesitation_premature_cutoff.wav](../codes/chapters/ch11/audio/ch11_03_hesitation_premature_cutoff.wav) vs [ch11_04_hesitation_eot_hold.wav](../codes/chapters/ch11/audio/ch11_04_hesitation_eot_hold.wav) | 对比短阈值 VAD 句中犹豫撞车 vs 语义 EOT 守住 `WAIT` 零抢话 |
| [rv_003_20.wav](../assets/audio/real_voice/rv_003_20.wav) / [rv_003_50.wav](../assets/audio/real_voice/rv_003_50.wav) | 真人自然朗读实录（LibriVox, PDM 1.0），听换气微停顿如何骗过纯能量阈值 |

> 动手彩蛋：在终端运行 `.venv/bin/python scripts/omni_lab.py toy 07`（支持 `--in your_voice.wav`），10 秒即可用自己的声音亲手跑出回馈误停、回声自打断与干净抢话三段对比 WAV。

---

<a name="sec-9-2"></a>

## 9.2 声学 VAD、自适应 EOT、口吃长阻塞挂起与前端防线

状态机定了规则，谁来给它提供毫秒级的“有人出声”和“确实说完”信号？这一节拆解三条底层防线：声学 VAD、语义/韵律 EOT（含无障碍长阻塞自适应挂起）以及前端回声/自监听。

<a name="sec-9-2-1"></a>

### 9.2.1 声学 VAD、施密特滞回与逃不掉的“尾挂延迟税”

声学 VAD 只回答一个物理问题：“眼下这 `10～30 ms` 短帧里有没有人声？”工业界早已从易受键盘干扰的 WebRTC GMM 全面转向轻量神经网络：**Silero VAD**（`~1.9 MiB` ONNX，`MIT` 零限制商用首选）、**FireRedVAD**（`arXiv:2603.10420`，`0.6M` DFSMN，`97.6%` F1，`Apache-2.0` 商用洁净）、**FSMN-VAD**（FunASR，`Apache-2.0`），以及极低帧移的 **TEN VAD**（`10/16 ms` 微帧，但采用非 OSI 受限许可，含竞业与端侧条款）。

如果只用单一概率阈值切句，发清塞音 `/p/, /t/, /k/` 时声带短暂停振 `50～100 ms`，一句话就会被切成碎块。工程标配是**双阈值施密特触发器配尾挂倒计时（Hangover）**——原理和家用空调温控器完全一样：**室温升到 `28℃` 才开制冷，但绝不会降到 `27.9℃` 就立刻关机，而是熬到 `25℃` 才停**。换成语音：连续 $N_{\mathrm{on}}$ 帧超过高阈值 $\theta_{\mathrm{hi}}$（如 `0.65`）才激活；激活后只要不低于低阈值 $\theta_{\mathrm{lo}}$（如 `0.35`）就重装倒计时 $N_{\mathrm{hang}}$，连续掉线倒数归零才宣布停口。

倒计时虽然救下了塞音闭阻，却给每一句正常说完的话强加了一笔固定冷场——**尾挂延迟税（Hangover Latency Tax）**：

$$\Delta_{\mathrm{hang}} = N_{\mathrm{hang}} \cdot H_{\mathrm{ms}} \tag{9-6}$$

注意一个写代码时极易少算一帧的边界细节：帧移 $H_{\mathrm{ms}} = 20\ \mathrm{ms}$ 时，要安全跨过 `240 ms`（`12` 帧）的思考停顿，尾挂帧数必须严格设到 **`12 + 1 = 13` 帧**（`260 ms`）——如果刚好设成 `12`，在间隙最后一帧倒计时恰好归零，照样一刀切碎（`E09-02` 验证 `N_hang=1` 误切 3 段、`N_hang=5` 误切 2 段、`N_hang=13` 才收敛为 1 段）。

这就撞上了一堵纯声学手段永远翻不过去的墙：假设下游模型加网络已经占掉 `350 ms`，产品总预算要求 `500 ms` 内开口，留给尾挂的余量最多只剩 `150 ms`；但要保住一句 `400 ms` 的思考停顿，尾挂又必须大于 `400 ms`。可行域 $(400, 150] = \varnothing$ 是空集！

![图159 声学 VAD 单阈值抖动与施密特滞回尾挂对比及 400 ms 停顿保护与 500 ms 延迟预算空可行域](../figures/fig159_ch11_vad_schmitt_empty_feasible.png)

图 159 右栏清晰画出了这条长达 `250 ms` 的不可行裂谷：靠来回拧大或拧小固定静音阈值，永远不可能同时把误抢话压到 `<15%` 又把冷场压在 `<300 ms`。破局只有一个办法——引入听得懂语调和语法的 **EOT（轮次结束检测）**。

<a name="sec-9-2-2"></a>

### 9.2.2 语义/韵律自适应 EOT 与口吃长阻塞自适应挂起

EOT 模型在用户停口瞬间同时看两份线索：流式语音里的尾音降调与拖长（韵律概率 $p_{\mathrm{pros}}$），以及流式转写里的语法完整度（语义概率 $p_{\mathrm{sem}}$），融合成综合完成概率 $p_{\mathrm{eot}} = w_{\mathrm{sem}}p_{\mathrm{sem}} + w_{\mathrm{pros}}p_{\mathrm{pros}}$，再把固定的静音死等换成**自适应等待窗**：

$$\tau_{\mathrm{end}}(p_{\mathrm{eot}}) = \tau_{\min} + \big(\tau_{\max} - \tau_{\min}\big)\,\big(1 - p_{\mathrm{eot}}\big)^{\gamma}, \qquad \gamma > 0 \tag{9-7}$$

为什么指数 $\gamma$ 要取大于 `1` 而不是直线 `1`？拿最容易心算的**平方 $\gamma = 2$** 配整数上下界 $\tau_{\min} = 200\ \mathrm{ms},\ \tau_{\max} = 1{,}200\ \mathrm{ms}$（跨度正好 `1,000 ms`）一算便知：

- **确信说完（$p_{\mathrm{eot}} = 1.0$）**：$200 + 1000 \times 0^2 = \mathbf{200\ \mathrm{ms}}$，紧贴真人交接节拍；
- **半信半疑（$p_{\mathrm{eot}} = 0.5$）**：$200 + 1000 \times 0.5^2 = 200 + 250 = \mathbf{450\ \mathrm{ms}}$（平方把曲线向下压弯，比直线的 `700 ms` 果断得多，且在右端高置信区斜率平缓，能免疫概率微抖）；
- **明显未完（$p_{\mathrm{eot}} = 0.0$）**：$200 + 1000 \times 1^2 = \mathbf{1{,}200\ \mathrm{ms}}$，迅速拉宽保护思考停顿。

生产调参常在 $\gamma \in [1.5, 2]$ 之间微调。实验 `E09-03` 取 $\gamma=1.5$、$\tau_{\min}=180\ \mathrm{ms}$，在 `400` 条仿真语料上把区分能力 `AUC` 从纯静音计时的 `0.59` 飙升至 **`0.99`**，误截断率从 `59.5%` 压至 **`3.0%`**。如果流式 ASR 延迟高或碰到方言错词，纯文本 $p_{\mathrm{sem}}$ 会帮倒忙，此时应优先给直听波形的音频原生 EOT 更大权重，或在 $p_{\mathrm{eot}}$ 跨过中等门限时触发投机预生成（`EagerEndOfTurn`，见 `E09-04` 与第 10 章 §10.2.3；分块提速如 *Speculative Listening* `arXiv:2611.06982` 见[第 14 章 §14.1.4](14_streaming-serving-edge.md#sec-14-1-4)）。

**把 `1,200 ms` 天花板再推一步：口吃长阻塞自适应挂起（通用无障碍轮次机制）**。标准自适应 EOT 假设说话人是流利成人，句中停顿大多在 `1 秒` 以内。但真实通话里不乏口吃用户或慢语速说话人：他们在发爆破音前常会出现长达 **`1.0～2.0 s` 的喉部紧绷静默阻塞（Silent Block）**，以及音节重复与拉长音。如果套用常规 `600 ms` 静音门限，超过 **`75%`** 的句中阻塞都会惨遭抢话打断；而粗暴把全局超时改成 `2,000 ms` 又会让所有流利用户觉得系统反应迟钝。

通用工程解法是把式 `(9-7)` 的上限动态打开，构成**“句法未完结 + 不流利事件检测（SED）”自适应挂起**：在流式解码前缀尚未闭合（未完结概率 $p_{\mathrm{cont}}$ 高）且前端声学检测到紧绷阻塞或延长音特征（$s_{\mathrm{disf}}$ 升高）时，将静音等待窗从基础值（如 `600 ms`）平滑向上放宽至最高 **`2,000 ms`**；一旦用户流利说完（$p_{\mathrm{cont}} \to 0$），等待窗自动缩回基础值，丝毫不拖慢常规对话。实测表明该机制能将默认阈值下约 `75%` 的口吃误截断压降至 **`4.5%`**（挽救 `94%` 的过早抢话；更深入的构音障碍共振峰塌缩与临床声学域偏移详见[第 20 章 §20.1](20_clinical-neuro-and-scientific-acoustics.md#sec-20-1)）。

![图47 声学 VAD 静音计时与语义/韵律 EOT 端点检测 ROC 与延迟权衡曲线](../figures/fig47_ch09_vad_vs_eot_roc.png)

主流 EOT 轮次组件按“听文本 vs 直听波形”清晰分层，选型时务必同步核对许可边界：

| EOT / 轮次组件 | 输入模态与体量 | 关键特点 | 许可与选型定位 |
|---|---|---|---|
| **Smart-Turn v3**（Daily） | **原始音频波形**（`7.6 MiB` INT8） | CPU `~12 ms`，23 语种直听落调与填充词 | **`BSD-2-Clause`**（零 GPU 商用首选） |
| **Fish Audio ATD**（`2612.21921`） | **原始音频块**（`320 ms`）+ 播报态 | 支持可撤回预起草，区分附和与打断 | **FACL**（`<$500k` 免费，禁托管服务） |
| **LiveKit Turn Detector** | 流式 ASR 文本（`378 MiB` INT8） | CPU `50–160 ms`，动态伸缩等待窗 | **LiveKit 专属受限许可**（不可脱离框架） |
| **TEN Turn Detection** | 文本/对话流轻量分类器 | 三态输出 `finished / wait / unfinished` | **非 OSI 受限许可**（含竞业条款） |
| **Deepgram Flux / AssemblyAI / OpenAI Semantic VAD** | 音频 + 语义联合托管 | 端到端 `<300 ms`，支持 `EagerEndOfTurn` 或实体中途保护 | 商业闭源 API（详见[生态看板](../site/ecosystem.html)） |

<a name="sec-9-2-3"></a>

### 9.2.3 前端回声防线与把外置补丁“内化进网络”

只要用户摘下耳机打开外放，扬声器里播出的系统声音就会经房间反射漏回麦克风。在纯能量 VAD 甚至式 `(9-5)` 的谐波度门控眼里，自身回声就是一段极其清晰的近场人声——不加**声学回声消除（AEC）**，系统每秒都在自己打断自己。务必把 AEC 放在硬件时钟边界且排在降噪器之前（普通降噪如 DeepFilterNet 不吃扬声器参考路，无法替代 AEC；端侧非线性残余可串联开源 `DTLN-aec`，`arXiv:2010.14337`）。NLMS 回声消除公式与浏览器音频陷阱归口[第 10 章 §10.3.3](10_voice-agent-engineering.md#sec-10-3-3)，客户端实播截断回滚归口[第 10 章 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2)。

把物理防线 **AEC** 和未来预测防线 **VAP**（语音活动预测——直听眼前语调往前预判未来 `2.0 s` 谁会说话，见 §9.4）摆在同一张图里，就能看清两道关口如何接力：

![图150 全双工物理防线与未来预测：(a) 声学回声消除 AEC 消除回路与 (b) VAP 未来 2.0 s 概率热图](../figures/fig150_concept_aec_loop_vap_heatmap.png)

图 150 左栏里，自适应滤波器 $\hat{h}(t)$ 先从麦克风信号中精准减掉扬声器回声（回声返回损耗增强 `ERLE > 25 dB`），斩断自打断环路；右栏里，VAP 再用由密变疏的四段未来窗（`0.2 / 0.4 / 0.6 / 0.8 s`）判断眼前停顿该继续等（Hold）还是立刻接（Shift）。

更值得关注的是架构演进趋势：过去靠框架外挂补丁硬撑的三项能力，前沿原生全双工模型正在把它们**直接内化进神经网络**：

- **把实播回滚内化为自监听（Self-Listening，`arXiv:2609.05592`）**：将真实已播扬声器流回喂主干，在 AnchorSpeech 打断续答基准上把准确率从 `7.8%` 推升至 **`73.0%`**。
- **把异步垫话内化为三通道并行输出（DuplexSLA，`arXiv:2605.20755`）**：每 `160 ms` 块同步产出文本、语音单元与动作 token，工具任务提速 `4.3×` 且回馈恢复率达 `98.3%`。
- **把硬阈值调参内化为推理期偏置（AdaptDuplex，`arXiv:2609.29217`）**：推理时给退让/保持控制 token 加减对数几率偏置，免重训把退让率从 `0.30` 在线调至 `0.78`。

<details data-pdf-mode="open-compact">
<summary>进阶公式：自监听、三通道分解与免训练对数几率偏置（式 9-8 ～ 9-10）</summary>

1. **回放因果自监听（式 9-8）**：将真实已播扬声器流 $\mathbf{a}^{(\mathrm{play})}_k$ 与用户音频 $\mathbf{a}^{(\mathrm{usr})}_k$、文本 $w_k$ 交错写入历史 $\mathcal{H}^{\mathrm{play}}_{<t}$，确保打断后模型以“实际入耳内容”续答：
   $$P\!\left(w_t,\, \mathbf{a}^{(\mathrm{sys})}_t \mid \mathcal{H}^{\mathrm{play}}_{<t}\right), \qquad \mathcal{H}^{\mathrm{play}}_{<t} = \Big\{\big(\mathbf{a}^{(\mathrm{usr})}_{k},\; \mathbf{a}^{(\mathrm{play})}_{k},\; w_{k}\big)\Big\}_{k=1}^{t-1} \tag{9-8}$$
2. **三通道链式分解（式 9-9）**：每 `160 ms` 块将助手文本 $\mathbf{w}_t$、动作 $\mathbf{u}^{\mathrm{act}}_t$ 与语音单元 $\mathbf{s}_t$ 按概率链式分解：
   $$p\!\left(\mathbf{s}_t,\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right) = p\!\left(\mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t \mid \mathbf{h}_{<t}\right)\,p\!\left(\mathbf{s}_t \mid \mathbf{h}_{<t},\, \mathbf{w}_t,\, \mathbf{u}^{\mathrm{act}}_t\right) \tag{9-9}$$
3. **免训练对数几率偏置（式 9-10）**：在推理期对退让集合 $\mathcal{C}_{\mathrm{yield}}$ 与保持集合 $\mathcal{C}_{\mathrm{speak}}$ 施加偏置 $\lambda_{\mathrm{turn}}, \lambda_{\mathrm{hold}} \ge 0$：
   $$\tilde{\ell}_t(c) = \ell_t(c) + \lambda_{\mathrm{turn}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{yield}}\right] - \lambda_{\mathrm{hold}}\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{speak}}\right] \tag{9-10}$$
   对二选一控制词，退让概率即 $\sigma(\tilde{\ell}(\langle\mathrm{yield}\rangle)-\tilde{\ell}(\langle\mathrm{speak}\rangle))$；原始分差 `-0.85` 对应 `0.30`，叠加偏置抬高分差至 `+1.25` 即可免重训调到 `0.78`。失效边界：自监听依赖客户端准确回传实播帧界，过大偏置会破坏非控制 token 校准度。

</details>

**经典双声道回声与打断对照试听（左耳用户 / 右耳助手，试听前请调低音量）**：

| 试听音频（`ch11` 共享增益对照） | 一句话听觉结论 |
|---|---|
| [ch11_05_backchannel_through_dual.wav](../codes/chapters/ch11/audio/ch11_05_backchannel_through_dual.wav) vs [ch11_06_backchannel_false_halt.wav](../codes/chapters/ch11/audio/ch11_06_backchannel_false_halt.wav) | 稳守 `DUAL` 穿越 `320 ms` 附和零断流 vs 朴素 VAD 误停近 `1 s` |
| [ch11_07_true_bargein_yield.wav](../codes/chapters/ch11/audio/ch11_07_true_bargein_yield.wav) | 左耳强插，右耳仅 `150 ms` 退让并切入新答复 |
| [ch11_08_echo_self_interrupt_loop.wav](../codes/chapters/ch11/audio/ch11_08_echo_self_interrupt_loop.wav) vs [ch11_09_aec_clean_bargein.wav](../codes/chapters/ch11/audio/ch11_09_aec_clean_bargein.wav) | 无 AEC 三连自断 vs DTD-NLMS AEC（`32.4 dB` ERLE）干净除回声且保真打断 |

---

<a name="sec-9-3"></a>

## 9.3 旗舰全双工神经网络架构深度解剖

看清控制逻辑后，我们钻进神经网络内部。开源全双工架构收敛为三条清晰原型，端到端预算落差立见分晓（`E09-09` 中典型 `L0` 级联 `785 ms` 是 `L2` 原生双流 `200 ms` 的近 **`4×`**）：

| 原型路线 | 代表锚点 | 核心双工时钟 | 典型延迟地板 | 核心取舍 |
|---|---|---|---|---|
| **原型 A · `L1` 隐态边车** | **Freeze-Omni** | 冻结文本主干 + 三态隐态头 | `~370–950 ms` | 零文本权重退化，但跨块等待偏长 |
| **原型 B · `L2` 高频锁步** | **Moshi / PersonaPlex** | `12.5 Hz`（`80 ms`）双音频流 + 内心独白 | **`70–200 ms`** | 电话级极速强插，接视频开销大 |
| **原型 C · `L2` 主动 TDM** | **MiniCPM-o 4.5** | `1 Hz` 视听宏片 + `<SPEAK>/<LISTEN>` | `~300–500 ms` | `<12 GiB` 端侧边看边说，亚秒急停需快路径 |

<a name="sec-9-3-1"></a>

### 9.3.1 Moshi（`arXiv:2410.00037`）：`12.5 Hz` 锁步双流与“4 格储物柜”

Kyutai 的 **Moshi** 奠定了原生 `L2` 双流的经典蓝本：用户与系统两条波形同步经 Mimi 压到 `12.5 Hz`（每拍 `80 ms`、每路 `8` 码本、`1.1 kbps`）；每拍系统先吐出一个对齐文本子词 $W_t$ 当作**内心独白（Inner Monologue）**，把语言推理注入发声；同时把第 `2～8` 细粒度声学码本相对语义层后移 $\Delta_a$ 拍（预训练 `2`、微调 `1`），先定“说什么词”，下一拍再补音色纹理：

$$\tilde{c}^{(s)}_{t,1} = c^{(s)}_{t,1}, \qquad \tilde{c}^{(s)}_{t,q} = c^{(s)}_{t - \Delta_a,\, q} \quad \bigl(s \in \{\mathrm{sys},\mathrm{usr}\},\; q \in \{2,\dots,8\}\bigr) \tag{9-11}$$

| 时钟拍 $t$（`80 ms`/拍，$\Delta_a=1$） | `t = 1` | `t = 2` | `t = 3` | `t = 4` |
|---|---|---|---|---|
| 用户麦流 $U_t$（实时录音填入） | $U_1$（尾音） | $U_2$（静默） | $U_3$（静默） | $U_4$（静默） |
| 内心独白 $W_t$（先定词义） | `<PAD>` | **`好`** | **`的`** | `<PAD>` |
| 系统语义 $q=1$（零延迟） | $c^{(\mathrm{sys})}_{1,1}$ | $c^{(\mathrm{sys})}_{2,1}$（`好`） | $c^{(\mathrm{sys})}_{3,1}$（`的`） | $c^{(\mathrm{sys})}_{4,1}$ |
| 系统声学 $q=2\dots 8$（晚 1 拍补音色） | `<BOS>` | $c^{(\mathrm{sys})}_{1,2:8}$ | $c^{(\mathrm{sys})}_{2,2:8}$（渲染`好`） | $c^{(\mathrm{sys})}_{3,2:8}$（渲染`的`） |

每一拍共有 **17 路**并发信号（`1` 路内心独白 + 系统 `8` 码本 + 用户 `8` 码本）。如果把这 17 路首尾拉直排成一长队送进 7B Transformer，序列长度立涨 `17×`，二次注意力矩阵面积直接暴涨 $17^2 = \mathbf{289\times}$！Moshi 的做法极为干脆——把 17 路嵌入向量**直接相加**成单个向量送进 32 层时间主干（$d = 4{,}096$）：

$$\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}(W_{t-1}) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{sys})}\!\left(\tilde{c}^{(\mathrm{sys})}_{t-1,q}\right) + \sum_{q=1}^{8} \mathbf{E}_q^{(\mathrm{usr})}\!\left(\tilde{c}^{(\mathrm{usr})}_{t-1,q}\right), \qquad \mathbf{h}_t = \mathrm{TemporalTF}_{32\mathrm{L}}(\mathbf{e}_{1:t}^{\mathrm{in}}) \tag{9-12}$$

很多初学者看到这里会心头一紧：**17 个向量直接加在一起，信息难道不会糊成一锅粥吗？** 用一个**“4 格储物柜”**的小例子瞬间就能想通：假设向量只有 `4` 维，第 1 路（文本）只把数字放进第 1 格 `[a, 0, 0, 0]`，第 2 路（用户语音）只用第 2 格 `[0, b, 0, 0]`，第 3、4 路各占第 3、4 格。四条向量直接相加得到 **`[a, b, c, d]`**——每一路的信息原封不动躺在自己的格子里，后面的线性投影矩阵只需挑出对应格子就能无损还原！推广到 Moshi 的 `4,096` 维大空间里，17 张独立嵌入表各自占领近乎正交的子空间，直接相加既把注意力省了 **`289×`**，又彼此不串台。

时间主干输出 $\mathbf{h}_t$ 并采样文本 $W_t$ 后，由 6 层轻量**深度子网**（$d=1{,}024$）在步内串行吐出系统 8 码本，用户 8 码本直接由麦克风实时填入：

$$P\!\left(W_t, \tilde{c}^{(\mathrm{sys})}_{t,1:8} \mid \mathbf{x}_{<t}\right) = P\!\left(W_t \mid \mathbf{h}_t\right) \prod_{q=1}^{8} P\!\left(\tilde{c}^{(\mathrm{sys})}_{t,q} \mid \mathbf{h}_t,\, W_t,\, \tilde{c}^{(\mathrm{sys})}_{t,1:q-1}\right) \tag{9-13}$$

分子里 `1` 帧因果收音加上 $\Delta_a$ 帧声学滞后，除以 `12.5 Hz` 帧率就定下了 Moshi 的理论算法延迟地板（微调 $\Delta_a=1$ 为 `160 ms`，含算力与网络实测低至 **`~200 ms`**，`E09-10`）：

$$\Delta_{\mathrm{Moshi}} = \frac{1 + \Delta_a}{f_r} = \frac{1 + 1}{12.5\ \mathrm{Hz}} = \mathbf{160\ \mathrm{ms}} \qquad (\Delta_a = 2 \Rightarrow 240\ \mathrm{ms}) \tag{9-14}$$

如果为了压延迟强行取 $\Delta_a = 0$，语义就失去了领先声学一拍的前瞻协同，韵律立刻发散；此外原版 Moshi 的音色与人设焊死在权重里，无法随时切换。

<a name="sec-9-3-2"></a>

### 9.3.2 NVIDIA PersonaPlex-7B（`arXiv:2602.06053`）：零样本人设控制与版本口径

**PersonaPlex-7B**（代码 `MIT`，权重 NVIDIA Open Model License）沿用 Moshi-7B + Mimi 双流主干，靠三招解锁零样本音色与角色控制：① **混合系统提示**：系统音频轨填入目标音色参考，系统文本轨填入角色指令；② **`440 Hz` 纯音占位**：提示预填阶段在用户通道注入 `440 Hz` 纯音保持输入分布稳态（实现细节见下方注记）；③ **永久 KV 钉住**：在容量 $W$ 的滑窗前端永久锁定系统提示占用的 $S_p$ 个槽位，只让后续对话在剩余 $W - S_p$ 槽位里滚动，彻底防止长对话把初始人设挤出窗口。

读 PersonaPlex 论文数据时必须分清两套检查点——**论文实验版**（Table 2）平滑延迟 `70 ms`、停顿抢话 `0.584`；而公开发布版 **`personaplex-7b-v1`**（Table 6）额外混入千余小时 Fisher 真人通话并更换了合成流程，平滑延迟升至 **`170 ms`**，但停顿抢话显著收敛至 **`0.358`**、打断后语义质量 `4.29 / 5`。点播 [ch11_10_personaplex_440hz_prefill.wav](../codes/chapters/ch11/audio/ch11_10_personaplex_440hz_prefill.wav) 可亲耳听见左耳 `440 Hz` 预填纯音与右耳音色提示的交替机制（试听前调低音量）。

<a name="sec-9-3-3"></a>

### 9.3.3 PersonaPlex KV 钉住与预填哨兵实现注记

> **实现注记**：提示加载期在用户轨注入 `440 Hz` 单音（位于 Mimi 核心频带内，窄带能量集中、谱平坦度近零，与宽带人声底噪泾渭分明）仅用于稳定预填态分布，不能单靠它孤立归因降抢话幅度；滑窗超容后，FIFO 会把前缀彻底逐出令提示注意力归零，而 KV 钉住永久保留前 $S_p$ 槽（代价是有效对话回看窗缩为 $W - S_p$，订单号等超窗结构化事实仍须外存查回，见第 10 章）。具体定量数值核验归入配套实验 `E09-11` 与 `E09-12`。

![图48 PersonaPlex-7B 混合系统提示、KV Cache 永久钉住与 440 Hz 预填哨兵与平滑接管对比](../figures/fig48_ch09_personaplex_kv_prefill.png)

图 48 左栏展示在滑窗 $W=2{,}048,\ S_p=300$ 下，FIFO 在约 `140–164 s` 区间将提示彻底逐出，而 KV 钉住把提示注意力稳锁在安全带；右栏直观对照实验版（`70 ms`）与公开发布版（`170 ms`）均落在人类 `200 ms` 线左侧。

<a name="sec-9-3-4"></a>

### 9.3.4 MiniCPM-o 4.5（`arXiv:2604.27393`）：9B 端侧 `1 Hz` 主动时分复用（TDM）

Moshi 与 PersonaPlex 只处理纯语音；如果端侧设备（4-bit 权重约 `6.5 GiB`、含双脑 KV 运行态约 `10–12 GiB`，适配 `16 GiB` 端侧）要一边看实时摄像头、一边听人说话、还能看准时机主动开口提醒“水烧开了”，每 `80 ms` 塞一次视频帧会瞬间炸掉显存。OpenBMB 的 **MiniCPM-o 4.5**（9B，`Apache-2.0`）用 **SigLIP2**（`1 fps` 压成 `64` 视觉 token/秒）、**Whisper-medium**（`10` 音频 token/秒）、**Qwen3-8B** 主干与异步 **CosyVoice2**（`25 Hz` FSQ 单码本）搭出了一套优雅的 **Omni-Flow `1 Hz` 主动 TDM**：

无论上一秒是不是正在播音，每秒整点都把当前 `1 s` 视听感知包 $\mathbf{I}_k$（固定 `64` 视觉 + `10` 音频 + `2` 定界符 = `76` token）无阻塞追加进主干 KV，主干紧接着吐出一枚 `1 Hz` 门控 $g_k$——出 `<LISTEN>` 就安静听或立刻停播，出 `<SPEAK>` 就生成小块文本交给异步语音头去渲染 `25` 个 FSQ 语音 token，主干自己腾出手迎接下一秒 $\mathbf{I}_{k+1}$：

$$\mathcal{S}_{1:K} = \Big[\, \mathbf{I}_1,\; \mathbf{O}_1,\; \mathbf{I}_2,\; \mathbf{O}_2,\; \dots,\; \mathbf{I}_K,\; \mathbf{O}_K \,\Big], \qquad g_k \in \big\{\langle\mathrm{SPEAK}\rangle,\; \langle\mathrm{LISTEN}\rangle\big\} \tag{9-19}$$

按 `50%` 发声占空比算账（`E09-13`），静听每秒增 `77` token、发声每秒增 `82` token，每分钟主干 KV 增长约 `4,770` token（异步语音 token 不占主干 KV），配合滑窗即可稳跑在运行态约 `10–12 GiB`（4-bit 权重约 `6.5 GiB`，适配 `16 GiB` 端侧）。需要补一句架构桥接：**MiniCPM-o 4.5 的默认 `1 fps`（`1 Hz` TDM）面向端侧低显存日常监控与边看边说，若遇到快速手势或高动态场景，还可切换到高帧率时空压缩模式——在将多帧画面压缩合并进近似视觉 token 预算的同时保留更高时间分辨率（多模态时空压缩详见第 6 章与第 19 章）**。而在纯语音极速强插场景下，仅靠 `1 Hz` 宏片门控会带来最高 `1.0 s` 片界量化延迟，仍需子片级中断快路径补齐。

![图117 Moshi 同步双流时钟与 MiniCPM-o 4.5 1 Hz 主动时分复用（TDM）机制对比](../figures/fig117_concept_moshi_minicpm_tdm.png)

图 117 把两条 `L2` 路线的分工画得一清二楚：纯语音电话客服要 `80 ms` 级极速打断，选左栏 Moshi 锁步双流；`16 GiB` 端侧（运行态 `10–12 GiB`）要边看摄像头边主动提醒，选右栏 MiniCPM-o 4.5 主动 TDM。

<a name="sec-9-3-5"></a>

### 9.3.5 五大开源全双工时序范式与广域网抗抖边界

把另外三条重要开源范式放到同一条时间轴上，先看广域网卡顿的硬约束——**SyncLLM**（`arXiv:2409.15594`）按固定墙钟块长 $T_c \in [160, 240]\ \mathrm{ms}$ 提前预测双方未来 $L_a$ 块单元。记住一条**“单程存粮”**不等式就够了：客户端手里囤的前瞻存粮 $L_a T_c$，必须撑得过“单程网速 $\mathrm{RTT}/2$ + 机房推理 $T_{\mathrm{infer}}$”，下一块语音才能在盘子空前准时接上：

$$L_a \cdot T_c \ge \frac{\mathrm{RTT}}{2} + T_{\mathrm{infer}} \implies \mathrm{RTT}_{\max} = 2\big(L_a T_c - T_{\mathrm{infer}}\big) \tag{9-20}$$

代个数验算（`E09-14`）：$T_c = 200\ \mathrm{ms},\ T_{\mathrm{infer}} = 45\ \mathrm{ms}$ 时，前瞻 `1` 块可扛住 `310 ms` 往返时延；跨洲网络飙到 `420 ms` 就会欠载 `55 ms` 断音，把前瞻加到 `2` 块立刻把上限拉到 `710 ms`（代价是打断感知多滞后 `200 ms`）。

其余开源范式各补一块拼图：**Freeze-Omni**（`2411.00774`）冻结文本主干保证零权重退化，**FlexDuo**（`2502.13472`）以外置 `Idle` 缓冲压低误打断；**SALMONN-omni**（`2505.17060`）则绕开离散码本，改用连续块流与可学习 `thinking` 态统一打断和回声抑制。

面向工具调用场景，**NemotronLabs VoiceChat**（11B，`2609.21967`）与 **X-Live Dual**（`2612.14829`）辟出独立并行工具通道，一边播过渡垫话一边后台查库，把串行死等冷场压掉近七成：

<details data-pdf-mode="open-compact">
<summary>进阶公式：VoiceChat 并行工具过渡垫话冷场模型（式 9-21）</summary>

首包等待 $T_{\mathrm{TTFP}}$ 结束时，系统边播时长 $T_{\mathrm{hold}}$ 的过渡垫话边查耗时 $T_{\mathrm{tool}}$ 的工具，用户感知的冷场时长为：

$$\Delta_{\mathrm{dead\text{-}air}}^{\mathrm{parallel}} = T_{\mathrm{TTFP}} + \max\!\big(0,\; T_{\mathrm{tool}} - T_{\mathrm{hold}}\big) \tag{9-21}$$

代入 `E09-15`（$T_{\mathrm{tool}}=1{,}400\ \mathrm{ms},\ T_{\mathrm{TTFP}}=180\ \mathrm{ms},\ T_{\mathrm{hold}}=1{,}100\ \mathrm{ms}$）：串行阻塞冷场 `1,580 ms` 压降至 **`480 ms`**（削减 `70%`）；若在首包期提前发出查询，冷场可再压到 `300 ms`。注意 X-Live Dual 双分支并行生成时互不见新 token，用户中途改口必须核对后台回执参数，不能只听前台口头答应。

</details>

![图 9-SVG-1 五大开源全双工时序范式横向对比时间轴](../figures/svg/svg_ch09_duplex_paradigms.svg)

图 9-SVG-1 用同一根 `0–1,000 ms` 线性时间轴，把五大开源范式在 `t = 400 ms` 遭遇插话时的退让与切入过程摊开对照，与下表 9-1 一一对应（完整 20+ 模型谱系见[全景生态看板](../site/ecosystem.html)与 [`HB-02`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)）：

**表 9-1：五大开源全双工时序范式速查**

| 代表模型（出处） | 范式与主干 | 核心时钟 / 控制机制 | 关键特性 | 开源许可 |
|---|---|---|---|---|
| **Freeze-Omni**（`2411.00774`） | `L1` 边车 · 冻结 Qwen2 | 隐态三分类头，零文本权重改写 | 打断后语义 `3.62 / 5` | 研究开源 |
| **Moshi / PersonaPlex-7B**（`2410.00037` / `2602.06053`） | `L2` `12.5 Hz` 锁步双流 | 17 路锁步 + 内心独白；PersonaPlex 加混合提示与 KV 钉住 | Moshi 实测 `~200 ms`；PersonaPlex 发布版 **`170 ms`** | CC-BY-4.0 / `MIT` + NVIDIA 开放 |
| **SyncLLM**（`2409.15594`） | `L2` 墙钟分块 · Llama-3 | `160–240 ms` 分块前瞻双方 $L_a$ 块 | 原生吸收广域网 RTT 抖动 | 研究开源 |
| **MiniCPM-o 4.5**（`2604.27393`） | `L2` 主动 TDM · 9B 视听 | `1 Hz` 视听宏片 + `<SPEAK>/<LISTEN>` 门控（另支持高帧率时空压缩） | `4-bit` 权重 `~6.5 GiB` / 运行态 `10–12 GiB`（适配 `16 GiB` 端侧） | **`Apache-2.0`** |
| **SALMONN-omni / VoiceChat**（`2505.17060` / `2609.21967`） | `L2` 免码本连续流 / 并行工具 | 动态 `thinking` 潜态 / 独立并行工具通道 | VoiceChat 停顿 TOR **`0.153`**，回馈恢复 **`93%`** | 开源仓库 / `OpenMDW v1.1` |

> **跨章桥接**：单靠监督微调（SFT）极易在“停顿克制”和“打断敏捷”间左右互搏；用因子化奖励解耦交互时机与语义质量的 **DuplexPO**（`arXiv:2607.07148`）完整 RL 推导归口[第 13 章 §13.3](13_audio-reinforcement-learning.md#sec-13-3)与[附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)。

---

<a name="sec-9-4"></a>

## 9.4 `[★★ 进阶选读]` VAP 未来 2.0 秒预测直觉与轮次风险视角

离散五态机足够工程落地，但如果想把“停顿瞬间，下一秒到底谁会开口？”从规则推进到连续概率预测，语音科学界给出了两条互补视角：

- **多只随机闹钟竞跑（连续时间马尔可夫链 CTMC）**：把双人发声看成四态（互静、仅用户、仅系统、双重叠），每个状态门外挂着通往其他状态的随机闹钟，哪只闹钟跑得快就先跳往哪态。例如互静时“系统接话”速率若是“用户续说”的两倍，系统就有三分之二的概率抢先接话。四态生成元矩阵、柯尔莫哥洛夫前向微分方程与矩阵指数精确求解已移归卷二进阶数学库[附录 C §23.5](23_appendix-advanced-math.md#sec-23-5)（配套数值实验见 `E09-17`）。
- **语音活动预测（VAP，`arXiv:2205.09812`）的 `2.0 s` 未来直觉**：相比无记忆的静态闹钟，VAP 直接把双声道原始语音喂进神经网络，**无需任何人工轮次标注**，自监督地向前预测未来 **`2.0 s`** 内双方谁会发声。它把这 2 秒切成 **4 块由密变疏的宽窗（`0.2 / 0.4 / 0.6 / 0.8 s`）**——近处切得极细，专门抓准眼下几百毫秒的交接瞬间；远处放得较宽，只需看清谁占宏观主导权。用单一联合分布把未来 2 秒双方活跃状态打包预测（避免独立预测错估双讲互斥），再把“系统未来更活跃”的状态概率加总为交接概率 $P_{\mathrm{shift}}$，“用户未来更活跃”加总为保持概率 $P_{\mathrm{hold}}$，在停顿发生那一刹那就能果断决定该等还是该接（完整联合状态编码与数值核验见[附录 C §23.5](23_appendix-advanced-math.md#sec-23-5)与 `E09-18`）。

![图 9-SVG-2 四态 CTMC 风险环与 VAP 256 态非均匀时间窗编码示意](../figures/svg/svg_ch09_ctmc_vap_windows.svg)

图 9-SVG-2 左栏画出了“闹钟竞跑”四态环（从顶部互静出发，向右去系统的速率 `3.0` 是向左去用户 `1.5` 的两倍，故平均驻留约 `220 ms` 且系统接话占 `66.7%`）；右栏展示 VAP 由密变疏的 `0.2 / 0.4 / 0.6 / 0.8 s` 四窗设计——越靠近当前时刻切得越精细，直接把未来 2 秒的预测概率聚合为“保持 Hold / 交接 Shift”决策信号。

<a id="omni-mini-6"></a>

> **Omni-Mini 零 GPU 贯通站 6 / 9（Day 9 · 全双工五态状态机与施密特迟滞门控）**：承接 [站 5](06_multistream-omni-architectures.md#omni-mini-5)，先在 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html) 体验句中犹豫、回馈词与强插边界，再运行 `.venv/bin/python -m codes.chapters.ch11.chapter11_experiments --exercise E09-05` 核验参考解，并在 `codes/chapters/ch11/student/stubs.py` 补全 `todo_e11_02_vad_schmitt_hysteresis` 与 `todo_e11_05_duplex_five_state_fsm`（运行 `--mode student --check-student`）。完成后前往 [第 10 章 · 站 7](10_voice-agent-engineering.md#omni-mini-7) 闭合已播毫秒回滚。

---

<a name="sec-9-5"></a>

## 9.5 实现鸿沟、开源许可雷区与 18 道零 GPU 练习

<a name="sec-9-5-1"></a>

### 9.5.1 Full-Duplex-Bench 前沿与“实现鸿沟”

遵循全书八要素评测口径，下表浓缩 **Full-Duplex-Bench v1 / v1.5**（`arXiv:2503.04721`、`2507.23159`）的核心对比（FDB v2/v3、商业新基线与多版本 `Tau-Voice` 完整榜单统一归口[第 15 章](15_evaluation-benchmarks-selection.md)、[生态看板](../site/ecosystem.html)与 [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：

| 代表模型（版本） | 合成 / CANDOR 停顿 TOR $\downarrow$ | 平滑接管 TOR $\uparrow$ / 延迟 $\downarrow$ | 打断退让 TOR $\uparrow$ / 语义(0–5) $\uparrow$ | 回馈表现 |
|---|---|---|---|---|
| **dGSLM**（无文本基线） | `0.93 / 0.94` | `0.98` / `352 ms` | `0.92` / `0.20` | BC TOR `0.69` |
| **Moshi (7B)** | `0.99 / 0.98` | `0.94` / `265 ms` | **`1.00`** / `0.77` | BC TOR `1.00` |
| **Freeze-Omni** | `0.64 / 0.48` | `0.34` / `953 ms` | `0.87` / `3.62` | BC TOR `0.64` |
| **Gemini Live**（v1 历史基线） | `0.26 / 0.31` | `0.66` / `1,301 ms` | `0.89` / `3.38` | BC TOR **`0.09`** |
| **PersonaPlex 实验版** | `0.58 / 0.66` | **`0.99`** / **`70 ms`** | `1.00` / `4.21` | BC 穿越 `41.8%` |
| **PersonaPlex 发布版** | `0.36 / 0.43` | `0.91` / **`170 ms`** | `0.95` / `4.29` | BC TOR `0.27` |
| **VoiceChat (11B)** | **`0.15 / 0.26`** | `0.82` / `448 ms` | **`1.00`** / **`4.33`** | BC 恢复 **`93.0%`** |

![图49 Full-Duplex-Bench 轮次延迟、停顿克制（Pause TOR）与打断响应帕累托前沿](../figures/fig49_ch09_fullduplex_bench_frontier.png)

这张表和图 49 共同揭露了全双工领域最发人深省的现象——Lu 等人（`arXiv:2606.19453`）称之为**“实现鸿沟（Realization Gap）”**：很多模型在单项切片上看似学会了通话礼仪，一进真实连续通话却在**快慢、停顿克制、回馈不断流与打断语义**四维顾此失彼。你看图 49 左栏帕累托前沿：Moshi 反应飞快（`265 ms`、打断 `1.00`），但停顿抢话高达 `0.99`、语义仅 `0.77`；早期 Gemini Live v1 克制又稳重，接话却拖过 `1.3 s`；VoiceChat 停顿克制（`0.15`）与语义（`4.33`）双冠，平滑延迟仍达 `448 ms`；PersonaPlex 从实验版换到公开发布版，也呈现“多花 `100 ms` 延迟换取更低停顿抢话”的真实权衡。这也促使社区转向更贴近真人双通道的评测与语料——如 ICASSP HumDial（`2604.21406`）、Talking Turns（`2503.01174`）与 WildTurn（`2608.28630`）。

<a name="sec-9-5-2"></a>

### 9.5.2 开源组件四层许可雷区与全章失效边界总表

工程拼装全双工栈时，务必把代码、权重、数据与平台绑定四层许可一次查清（全书总账见[第 15 章 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5)）：

| 组件 | 定位 | 许可与商用结论 |
|---|---|---|
| **Silero VAD** / **FireRedVAD** | 轻量声学 VAD | `MIT` / `Apache-2.0`，**无限制商用首选** |
| **Daily Smart-Turn v3** | `7.6 MiB` 音频原生 EOT | **`BSD-2-Clause`**，零框架锁死商用首选 |
| **MiniCPM-o 4.5 (9B)** | 端侧 `1 Hz` 音视频全双工 | **`Apache-2.0`**，私有化端侧商用友好 |
| **NVIDIA PersonaPlex-7B** | 零样本音色/角色双流 | `MIT` + NVIDIA 开放模型许可（附 Mimi CC-BY-4.0 署名） |
| **Fish `realtime1-mini-atd`** | `320 ms` 块级音频 ATD | **FACL**：营收 `<$500k` 免费，禁托管服务 |
| **LiveKit Turn Detector** | 文本 EOT | 权重限 LiveKit Agents 内部使用，**存在平台绑定** |
| **TEN VAD / Turn Detection** | `10 ms` VAD 与轮次检测 | 含非 OSI **竞业与端侧分发限制**，须法务核准 |
| **NVIDIA VoiceChat (11B)** | 并行工具双流模型 | `OpenMDW v1.1` 偏研究开放权重，商用前须法务复核 |

收束全章六大核心机制的一句话可证伪失效边界：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 补救 / 替代手段 |
|---|---|---|---|
| **固定 VAD 尾挂计时** | 单人清晰朗读 | 句末与思考停顿重叠于 `300～650 ms`（及口吃 `1～2 s` 阻塞）时，固定阈值无法兼得低误截与低延迟 | 叠加音频原生 EOT（Smart-Turn v3）+ 式 `(9-7)` 与口吃自适应挂起 |
| **二态 `LISTEN/SPEAK`** | 严格半双工指令 | 遇 `200～400 ms` 附和“嗯/对”触发 `100%` 假打断，遇句中犹豫必抢话碰撞 | 升级五态机（引入 `WAIT` 与 `DUAL`，式 `9-3`～`9-4`） |
| **无 AEC 外放打断** | 戴耳机或声学隔离 | 外放漏声大于 `-15 dB` 时，纯回声段即触发持续自打断死循环 | 在硬件边界串联 AEC3 / NLMS（第 10 章 §10.3.3）+ BVC |
| **按生成进度写历史** | 合成与播放严格同步 | `RTF = 0.15` 预缓冲下中途打断若不回滚，将残留逾七成“未入耳幻影上下文” | 客户端按实播截断回滚（第 10 章 §10.3.2）或自监听（式 `9-8`） |
| **FIFO 滑窗双流模型** | 短会话（总帧 $< W$） | 超出滑窗 $W$ 后系统提示被彻底逐出，人设与角色漂移 | PersonaPlex 永久 KV 钉住 + 外存关键结构化事实 |
| **单通道串行工具调用** | 纯闲聊无外部查库 | 时间锁死音频流中串行执行 `>1 s` API 必留超 `1.5 s` 冷场 | DuplexSLA / VoiceChat 并行轨或第 10 章双脑解耦 |

### 配套动手微玩具与独立习题册（E09-01 ～ E09-18，共 18 题）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **18 道零 GPU 分阶练习（E09-01 ～ E09-18）**收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy07`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 07`，亲耳对比“双声道全双工回馈误停与回声自打断”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **打开本章完整习题与分步解析**：[第 9 章 · 全双工对话、轮次预测与自然打断 · 配套习题册（18 题）](../exercises/ex09_full-duplex-dialogue.md)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E09-01` 或 `check ch09`

> **本章 3 句接力棒（递交[第 10 章 · Voice Agent 系统工程](10_voice-agent-engineering.md)）**：
> 1. 到这里，你已经用五态状态机、自适应 EOT 与双流锁步架构，让模型在实验室里像真人一样在 `200 ms` 节拍内边听边说、区分“嗯嗯”附和与真插话。
> 2. 但把这台全双工引擎真正放上公网和电话线后，Wi-Fi 丢包、8 跳串联尾延迟、未播完就打断留下的幻影历史、浏览器回声死循环和 $O(K^2)$ 多轮账单会立刻接踵而至。
> 3. 下一章我们拆开 3 张真实的线上故障工单，从传输协议、实播安全事务、客户端避坑一路算清生产级 Voice Agent 的稳定性与经济账。

## 延伸阅读与核心文献

1. **会话科学与轮次预测**：Sacks et al. (1974), *Language*; Stivers et al. (2009), *PNAS*; Levinson (2016), *TiCS*; Ekstedt & Skantze (2020/2022), *TurnGPT* (`2010.10874`) & *VAP* (`2205.09812`).
2. **声学前端与 VAD/EOT**：Westhausen & Meyer (2020), *DTLN-aec* (`2010.14337`); Schröter et al. (2023), *DeepFilterNet 3* (`2305.08227`); FireRedTeam (2026), *FireRedVAD* (`2603.10420`); Fish Audio (2026), *ATD* (`2612.21921`).
3. **原生全双工模型与架构**：Nguyen et al. (2023), *dGSLM* (`2203.16502`); Veluri et al. (2024), *SyncLLM* (`2409.15594`); Défossez et al. (2024), *Moshi* (`2410.00037`); Wang et al. (2024), *Freeze-Omni* (`2411.00774`); Liao et al. (2025), *FlexDuo* (`2502.13472`); Yu et al. (2025), *SALMONN-omni* (`2505.17060`); Roy et al. (2026), *PersonaPlex* (`2602.06053`); Cui et al. (2026), *MiniCPM-o 4.5* (`2604.27393`).
4. **并行工具、自监听与全双工评测**：Li et al. (2025), *Mind the Gap!* (`2502.15919`); Lin et al. (2025–2026), *Full-Duplex-Bench* (`2503.04721`, `2507.23159`, `2604.04847`); Lu et al. (2026), *Full-Duplex Survey* (`2606.19453`); Zhang et al. (2026), *DuplexSLA* (`2605.20755`); Li et al. (2026), *DuplexPO* (`2607.07148`); Zhou et al. (2026), *Self-Listening* (`2609.05592`); Balam et al. (2026), *VoiceChat* (`2609.21967`); Zhou et al. (2026), *AdaptDuplex* (`2609.29217`); X-Live Team (2026), *X-Live* (`2612.14829`).
