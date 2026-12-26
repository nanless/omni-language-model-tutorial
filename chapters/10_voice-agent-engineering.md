# 第 10 章 · 端到端 Voice Agent 系统工程与成本经济学

🌐 **简体中文** ｜ [English](../chapters_en/10_voice-agent-engineering.md)

第 9 章剖析了全双工边听边说与自然打断。实验室跑出 200 ms 响应的模型，距离承接数十万通电话的**语音智能体（Voice Agent）**，还隔着一套实时工程鸿沟：Wi-Fi 丢包、电话网 3.4 kHz 窄带、蓝牙降级、浏览器回声断连、幻影历史、异步工具竞态与多轮账单膨胀。本章沿“架构选型 → 传输与延迟 → 工具回滚与客户端排坑 → 三轨成本 → 记忆与 QA”主线拆解其物理边界与定量算账。

> **贯穿全章的工程主线：一通 5 秒“改签航班”来电的 6 道关卡**
>
> 旅客戴蓝牙耳机在弱网 Wi-Fi 下致电：“把明天航班改签到上午十点。”途中突然插话：“等等，改周三上午十点，顺便查行李额！”全章逐节拆解 6 关：① 架构选型与双脑围栏（§10.1）；② 丢包与 8 跳长尾放大（§10.2）；③ 异步垫话与实播回滚（§10.3.1–§10.3.2）；④ 蓝牙窄带与回声自打断（§10.3.3）；⑤ 2026-12-25 三轨计费与自建回本（§10.4）；⑥ 百毫秒记忆与双声道取证（§10.5）。

> **前置门槛与实验入口**：本章属 **关卡 1A + 2b**（需第 0、6、9 章基础）；首遍顺读 **§10.1～§10.4**，跳过 `[★★ 进阶选读]`。
>
> - **目录映射说明**：**仓库保留历史兼容性目录结构，本章（第 10 章）对应物理路径为 `codes/chapters/ch12/`**；推荐使用 `.venv/bin/python scripts/omni_lab.py run E10-YY --trace` 按现行章号自动路由。
> - **互动工具与看板**：浏览器体验见 **[Lab 4（状态机、延迟与三轨计费）](../assets/readme/lab/lab04_duplex_latency_bargein.html)**，全量框架与停服表见 **[生态看板](../site/ecosystem.html)** Tab 4。
> - **代码、试听与手册**：纯 NumPy 核为 [`latency_simulator.py`](../codes/chapters/ch12/core/latency_simulator.py) 与 [`turn_rollback_memory.py`](../codes/chapters/ch12/core/turn_rollback_memory.py)，18 题入口为 [`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py)，6 段失真试听由 [`generate_ch12_audio.py`](../codes/chapters/ch12/examples/generate_ch12_audio.py) 导出；手册见 [HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)、[HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与 [HB-07 实战一](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

> **最小操作指标盒（完整评测框架见第 15 章）**
>
> - **端到端语音到语音延迟** $\mathrm{V2V}\ (\downarrow)$：用户末音素到扬声器首音素的挂钟间隔（`ms`），验收须同报边缘 `P50 / P95 / P99`。**什么是 `P95`？** 把 100 轮对话的延迟从快到慢排成一队，排在正中间第 50 位的叫 `P50`（中位数），排在第 95 位、只剩最慢 5% 的边缘门槛就是 `P95`（同理 `P99` 是第 99 位的最坏长尾）。
> - **打断停播延迟与幻影 token 比** $T_{\mathrm{barge}}\ (\downarrow)$、$\rho_{\mathrm{phantom}}\ (\downarrow)$：插话起音到下行静默毫秒数，以及未入耳却残留在历史中的文本占比。
> - **回声返回损耗增强** $\mathrm{ERLE}\ (\uparrow)$：回声消除器输入与输出回声功率对数比（`dB`），仅在纯远端播音窗测算。
> - **单分钟单位成本与自建盈亏平衡量** $c_{\mathrm{min}}\ (\$/\mathrm{min},\ \downarrow)$、$M^*\ (\mathrm{min/mo})$：固定通话结构下折算的每分钟全链路支出与月度回本门槛，商业价锚定 `2026-12-25` 快照。

### 本章核心符号速查

| 符号 | 含义与直觉 | 常见维度 / 单位 |
|---|---|---|
| $L_i,\; f_i,\; m_i,\; \sigma_i$ | 第 $i$ 跳延迟、物理地板、超额中位数与对数标准差 | `ms`、`ms`、`ms`、无量纲 |
| $\Delta_{\mathrm{ovl}},\; S_{\mathrm{corr}},\; \alpha$ | 并发掩盖时长、共同拥塞延迟与单跳尾部概率 | `ms`、`ms`、$(0, 1)$ |
| $T_{\mathrm{lead}},\; p_{\mathrm{res}},\; r_{\mathrm{spec}}$ | 投机预生成提前量、续说虚警率与取消算力比 | `ms`、$[0, 1]$、$(0, 1]$ |
| $t_{\mathrm{play}},\; \theta_{\mathrm{cov}},\; \eta_{\mathrm{waste}}$ | 客户端实播时钟、词级覆盖阈值与打断 TTS 浪费比 | `ms`、$[0, 1]$、无量纲 |
| $\mathbf{w}[n],\; \mathbf{x}[n],\; d[n],\; \mu_{\mathrm{step}}$ | NLMS 回声滤波器权向量、远端参考、麦采信号与步长 | $\mathbb{R}^{L}$、$\mathbb{R}^{L}$、标量、$(0, 2)$ |
| $K,\; \Delta_{\mathrm{hist}},\; \xi,\; W_{\mathrm{trig}}$ | 通话轮数、单轮音频历史增量、缓存失效系数与滑窗触发阈值 | 整数、token、$[0, 1]$、token |
| $B_{\mathrm{HBM}},\; \eta_{\mathrm{bw}},\; U_{\mathrm{eff}},\; H_{\mathrm{HA}},\; M^*$ | 峰值显存带宽、有效带宽比、昼夜利用率、双卡保底月费与回本月量 | `TB/s`、$(0, 1]$、$(0, 1]$、`$/mo`、`min/mo` |

---

<a name="sec-10-1"></a>

## 10.1 三大 Voice Agent 架构范式与框架不变量

在端到端语音大模型成熟之前，工业界依靠串联独立语音组件拼出对话机器人；到 `2026-12-25`，生产系统已清晰收敛为**级联管线（Cascaded）**、**原生语音到语音（Native S2S）**与**混合双脑（Hybrid Dual-Brain）**三大架构范式。

<a name="sec-10-1-1"></a>

### 10.1.1 级联管线、原生 S2S 与混合双脑系统对比

回到那通“改签明天上午十点航班”的来电，架构师的首要决策是选定承载拓扑。三种范式分别对应第 9 章 Lu 等人（2026，`arXiv:2606.19453`）全双工分级中的外置控制、原生双流与混合双脑，在自然度、合规确定性、可观测性与单价四维各有侧重：

- **级联管线（`VAD/EOT → ASR → LLM → Chunker → TTS`）**：显式文本边界把听、想、说完全解耦，天然适合身份证号或订单号正则脱敏（**PII 个人敏感信息掩码**）与确定性 JSON 工具调用，文本推理费用极低；代价是笑声与焦急语调在转写后流失，且多跳串联把典型 V2V 延迟推高至 `510～850 ms`（投机优化后 `270～480 ms`）。
- **原生语音到语音（Native S2S）**：模型直接输入并输出音频（代表演化自 GPT-4o，`arXiv:2410.21276`）。截至 `2026-12-25`，商业生态已形成两类分工：一类由单模型直出语音并调用工具（如 `gemini-live-1` 与 `gpt-realtime-2.1`），另一类采用前后台解耦全双工（如 `gemini-live-duplex-1`、`gpt-live-1.2` 与 `Meta Muse Realtime Voice`），边听边说并将复杂推理异步委派给后端。开源全双工架构见第 6、9 章。
- **混合双脑架构（Hybrid Dual-Brain）**：把毫秒级听觉、打断与安抚垫话交给轻量**语音前脑**，把多步查库、合规校验与长程规划异步外派给强推理**文本后脑**。典型落地包括前脑-主管委托模式，以及 NVIDIA `NemotronLabs VoiceChat` 与下文解析的 `Gander`（`arXiv:2609.08977`）。

在 `E10-01` 的三组教学配置中，逐跳中位数相加依次为 `785.0 ms`（8 跳典型级联）、`370.0 ms`（7 跳优化级联）与 `295.0 ms`（4 跳原生 S2S），原生 S2S 较典型级联削减 `62.42%`。实际端到端延迟的分位数不能靠中位数相加估算，推导见 §10.2.2。进入延迟拆解前，先用 4 行速辨卡分清工程文档里最容易混用的四个“首 X 延迟”缩写：

| 缩写 | 英文全称 | 测量起点 $\to$ 终点 | 常见所属环节 |
|---|---|---|---|
| **`TTFT`** | Time to First Token | 文本提示送入 LLM $\to$ 吐出第 1 个文本 token | 级联管线中的大语言模型推理段 |
| **`TTFB`** | Time to First Byte | 首句文本送入 TTS $\to$ 收到第 1 个合成音频字节 | 级联管线中的流式语音合成段 |
| **`TTFA`** | Time to First Audio | 用户停口（或请求到达）$\to$ 模型吐出第 1 帧音频 | 原生 S2S 模型服务端直出音频 |
| **`TTFP`** | Time to First Packet / Phoneme | 用户末音素结束 $\to$ 客户端扬声器响起第 1 个音素 | 包含全链路网络与缓冲的真实体感 |

| 工程维度 | 常规 / 优化级联管线 | 原生语音到语音（Native S2S） | 混合双脑（前脑 + 异步后脑） |
|---|---|---|---|
| **典型 V2V 延迟** | `510～850 ms`（优化 `270～480 ms`） | `200～360 ms`（含网络） | 实时互动 `200～400 ms`；复杂任务异步回传 |
| **副语言与情绪感知** | 弱（ASR 文本瓶颈丢失韵律） | 强（波形或编解码直入） | 强（语音前脑直接感知语调与打断） |
| **合规护栏与 PII** | 强（LLM 与 TTS 间显式文本拦截） | 弱（需旁路分类，增加延迟） | 强（关键写操作经后脑校验） |
| **复杂多步工具调用** | 高（前沿文本 LLM 稳定输出） | 中低（音频流夹杂 JSON 易破节拍） | 高（后脑专责长程规划与工具协议） |
| **可观测与排障** | 透明（逐段文本与音频快照齐全） | 黑箱较重（须存双声道真值） | 分层清晰（前脑时间线 + 后脑任务账本） |
| **典型适用业务** | 金融医疗强合规客服、低价外呼 | 陪伴、口语教学、情绪敏感闲聊 | 实时协作助手、电脑操作、复杂排程工单 |

企业政策客服评测 **τ-Voice**（`arXiv:2603.13686`）、工具细粒度评测 **VoiceAgentBench**（`arXiv:2510.07978`）与带噪设备控制 **Audio2Tool**（`arXiv:2604.22821`）显示，跨架构比较须固定语言、任务域、用户模拟器与工具权限；流式中途改参取消用例可参考 [Real-Time Audio Tool Bench 撤回稿](https://openreview.net/forum?id=Ik1wWn6iIr) 的设计思路，不采用其接口得分。

<a name="sec-10-1-2"></a>

### 10.1.2 生产编排框架的四项架构不变量与 5 行代表速查

选型编排框架前先厘清两个高频工程词：**SFU（选择性转发单元）**是只按需转发音视频包、不做耗时重编码的媒体交换机；**背压（Backpressure）**是下游消费跟不上上游合成速度时反向限速的流控机制。线上稳定性取决于四项架构不变量：**媒体传输拓扑**、**帧流与背压语义**、**打断冲洗一致性**与**开源许可边界**。

下表保留 5 类代表框架的精炼架构对照，完整开源编排框架与四层许可体检见 [`../site/ecosystem.html`](../site/ecosystem.html) 与 [HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)：

| 代表框架 | 底层媒体模型 | 核心控制原语与架构不变量 | 最佳生产定位与注意项 |
|---|---|---|---|
| **LiveKit Agents** | WebRTC SFU + 原生 SIP 房间 | `AgentSession`、播放同步截断、自适应打断、预生成 | 企业 WebRTC + 电话一体化；`1.9.3+` 单声道识别前须保留独立音轨 |
| **Pipecat** | 传输无关有向帧流管道 | `Frame` 的 `interruptible` 属性、`InterruptionFrame` 广播与 Smart-Turn | 多厂商混搭自定义管线；打断须同步验队列、在途请求与设备停播 |
| **TEN Framework** | 跨语言多模态有向图 | `10 / 16 ms` 微跳 TEN VAD、三态轮次图节点与扩展热插拔 | C++/Go 高并发音视频与数字人；采用前须核查非竞争附加许可条款 |
| **Kyutai Unmute** | 流式 WebSocket/WebRTC 语音壳 | 挂接流式 STT（内置语义 VAD）与延迟流 TTS 1.6B，封装任意文本 LLM | 零重训为文本大模型加低延迟语音外壳（代码 `MIT`，权重 `CC-BY-4.0`） |
| **OpenAI Agents SDK / Google ADK** | Realtime WebRTC/WS 与 `LiveRequestQueue` | `RealtimeAgent` 交接、前脑-主管委托、有环慢思考后端图（配 LangGraph） | 深度绑定对应商业全双工 API 与异步慢思考后端编排 |

<a name="sec-10-1-3"></a>

### 10.1.3 `[★★ 进阶选读]` `Gander` 小脑-大脑双系统与 `TaskLedger` 代际围栏

纯级联难以维持自然全双工，纯原生 S2S 又在长程工具编排与中途改口时频繁崩溃。**`Gander`**（`arXiv:2609.08977`，2026 年 9 月开源）提供了当前公开代码与工程契约最完整的双系统参考架构：用基于 MiniCPM-o 4.5（`arXiv:2604.27393`）的**流式小脑**承载 1 秒因果实时听看与打断，用**编排运行时（`TaskLedger`）**作隔离墙并按递增代际拦截旧目标迟到回调，用可插拔**后置大脑**异步执行复杂检索与写操作。全书仅在此处对其作完整解剖。

![图119 Gander 小脑-大脑双系统与 TaskLedger 代际围栏架构](../figures/fig119_concept_gander_dual_brain.png)

**三问读懂图 119**：① **左右两翼怎么分工？** 左侧绿框小脑（快环 `1 s`）专管听看、垫话与 `200 ms` 退让；右侧紫框大脑（慢环异步）专管耗时 `2–15 s` 的强推理与外部 API，不阻塞前台对话；② **中栏红框在防什么事故？** 旅客于 `t = 1.2 s` 改口“周三”后，权威代际升至 `g_j = 2`，迟到的旧查单 `r = 1` 在围栏处因 `r < g_j` 被静默拦截；③ **围栏能自动撤销扣款吗？** 不能，图底提醒不可逆外部写操作仍须配权限闸门、幂等键与补偿事务。

<details data-pdf-mode="open-compact"><summary>进阶解剖：Gander 1 秒因果单元解码、TaskLedger 代际围栏与官方基准（式 10-1、10-2）</summary>

#### 1. 流式小脑的 1 秒因果单元与控制先行解码

按 [Gander 论文 §3.2.1 与 §3.3.2](https://arxiv.org/html/2609.08977v3) 定义，小脑把连续音视频流切分为每段 1 秒的因果单元（发布版代码的实现差异见 [HB-04 §4.1](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)）：

$$
\underbrace{[\mathrm{audio}_t]\;[\mathrm{video}_t]}_{\text{1 s perceptual tokens}}\;\underbrace{[\mathrm{control}_t]}_{\in\{\mathrm{listen},\,\mathrm{speak},\,\mathrm{interrupt}\}}\;\underbrace{[\mathrm{text}_{t,1}]\cdots[\mathrm{text}_{t,N_t}]}_{N_t\ \text{model-chosen, may be }0} \tag{10-1}
$$

- **控制先行解码**：每个 1 秒 chunk 先输出离散控制符 `listen`（$N_t=0$ 保持静默）、`speak`（生成 $N_t$ 个文本 token 交由自回归语音解码器与流式声码器发声）或 `interrupt`（立即中止播报）。工具指令不占控制符，由专用 special token 经旁路发给运行时；独立托管高精 ASR 旁路生成**可信轮次文本（Trusted-Turn Binding）**交给后置大脑，避免口语听写误差污染参数。
- **128 chunk 滑动上下文**：小脑固定维护最近 `128` 秒上下文预算，满后逐出最旧 chunk，使每步推理开销不随会话时长增长。

#### 2. 极简三原语契约与 `TaskLedger` 执行代际围栏

小脑面向运行时的任务词汇仅压缩为三个原语：`task_start`（创建任务并初始化主执行代际 $g = 1$）、`task_send`（`mode=main` 重定向主目标并**原子递增 $g \leftarrow g + 1$**；`mode=fork` 派生只读旁路查询，**保持主代际 $g$ 不变**）与 `task_resolve`（取消任务、权限审批或回复澄清）。记任务 $j$ 的账本状态为 $\mathcal{S}_j = (\sigma_j, g_j, \mathcal{F}_j)$，其中 $\sigma_j \in \{\mathrm{running}, \mathrm{awaiting\_permission}, \mathrm{completed}, \mathrm{cancelled}\}$ 为任务生命周期状态，$g_j$ 为当前主执行代际，$\mathcal{F}_j$ 为第 $j$ 轮已挂起或已提交的工具调用集合；对携带运行代际 $r$ 与分支标记 $b_{\mathrm{fork}} \in \{0, 1\}$ 的异步事件 $e = (j, r, b_{\mathrm{fork}}, \mathrm{payload})$，初筛围栏函数定义为：

$$
\mathcal{A}(e; \mathcal{S}_j) = \mathbb{I}\!\left[\sigma_j \notin \{\mathrm{cancelled}\}\right] \cdot \Big(\, b_{\mathrm{fork}} + (1 - b_{\mathrm{fork}})\,\mathbb{I}\!\left[r = g_j\right] \Big) \in \{0, 1\} \tag{10-2}
$$

把式 `(10-2)` 读成机场的**两道安检门**就一目清晰：**第一道总闸门** $\mathbb{I}[\sigma_j \notin \{\mathrm{cancelled}\}]$ 查任务是否已取消，一旦取消无论主路旁路一律归 `0` 拦截；**第二道分流门** $b_{\mathrm{fork}} + (1 - b_{\mathrm{fork}})\mathbb{I}[r = g_j]$ 是二选一开关的算术写法——若 $b_{\mathrm{fork}} = 1$（只读旁路如查行李额），前项为 `1`、后项归 `0`，直接放行；若 $b_{\mathrm{fork}} = 0$（主路改签），前项归 `0`、只剩 $\mathbb{I}[r = g_j]$，必须代际严格匹配才放行。

| 任务状态 $\sigma_j$ | 分支标记 $b_{\mathrm{fork}}$ | 回调代际 $r$ vs. 当前代际 $g_j$ | 准入结果 $\mathcal{A}$ | 线上动作含义 |
|---|---|---|---|---|
| `running` | `0`（主路 `main`） | $r \in \{1, 2\} \ne g_j = 3$ | **`0`（拦截）** | 旧“周二/周三”查单迟到，静默丢弃防串台 |
| `running` | `0`（主路 `main`） | $r = 3 = g_j = 3$ | **`1`（放行）** | 最新“周四早班直飞”匹配代际，交小脑播报 |
| `running` | `1`（旁路 `fork`） | $r = 1 \ne g_j = 3$ | **`1`（放行）** | 只读行李额度查询不依赖主路代际，照常播报 |
| `cancelled` | `0` 或 `1`（任意） | 任意 | **`0`（全封锁）** | 任务已取消，主路与旁路结果一并拦截 |

教学账本（[`turn_rollback_memory.py`](../codes/chapters/ch12/core/turn_rollback_memory.py)）同时拦截重复终态并按 `(task_id, run_id, event_id)` 对进度事件去重；等待审批期间暂停接收主路结果，主路改向即撤销旧审批。**退化检验**：未改向时 $r = g_j = 1$ 且 $\sigma_j = \mathrm{running}$，式 `(10-2)` 恒为 `1`；一旦取消则首因子归零。**失效边界**：代际围栏只能阻止过期结果被播报，无法自动撤销已落库的外部支付或改签写操作。

#### 3. 官方全双工评测成绩（`arXiv:2609.08977`，2026-09 开源版，2.7M 后训练样本，2,052 条流式话语）

| 评测维度 | 基准与子项 | 官方公开成绩 | 工程解读 |
|---|---|---|---|
| **口语知识问答** | SpokenQA（LlamaQ / WebQ） | `75.60` / `59.30` | 全双工约束下保持较高事实问答留存 |
| **口语指令对话** | VoiceBench（AlpacaEval / SD-QA） | `3.96 / 5` · `46.84%` | 兼顾自然表达与口语指令跟随 |
| **轮次与打断** | Full-Duplex-Bench v3（`arXiv:2604.04847`） | `100%` 恰当轮次 · `8.0%` 过早打断 | 控制先行解码稳住插话边界 |
| **工具辅助执行** | Full-Duplex-Bench v3 | 选型 F1 `0.759` · 参数 `0.503` · Pass@1 `0.400` | 带口语犹豫的真实流中完成链式工具调用 |
| **连续音视频理解** | WorldSense / Daily-Omni | `49.62%` / `78.53%` | 1 秒因果时空单元保留较强跨模态理解力 |

</details>

---

<a name="sec-10-2"></a>

## 10.2 实时传输协议与端到端 V2V 关键路径延迟工程

选定系统拓扑后，决定用户第一秒主观感受的往往不是参数量，而是语音包穿越公网或电话网的传输特性，以及串联跳步在统计意义上的尾部放大。

<a name="sec-10-2-1"></a>

### 10.2.1 WebRTC（UDP）vs WebSocket（TCP 队头阻塞）vs SIP/PSTN

继续护送那通咖啡馆“改签航班”来电：旅客刚说完“明天上午十点”，无线路由器因信号抖动丢掉了第 `#3` 号 `20 ms` 语音包。实时语音遵循“过期即作废”原则，迟到 `200 ms` 的重传包既塞不回已播出的音节，还会把后续鲜活语音堵死在缓冲区里。

WebRTC 里的常见缩写各司其职：**ICE** 负责穿透调度，先派 **STUN** 探测公网地址尝试直连，穿不过企业防火墙再切 **TURN** 中继；**DTLS** 协商密钥，**SRTP** 加密语音流，**SFU** 负责多方高速转发。三条生产链路分工如下：

| 传输协议栈 | 底层传输与音频编码 | 穿透路由与安全 | 丢包与抖动行为 | 生产定位 |
|---|---|---|---|---|
| **WebRTC** | **UDP** + **Opus**（`6–510 kbps`，`20 ms` 帧） | ICE / STUN / TURN + SFU；DTLS + SRTP；SCTP 传 JSON | 抖动缓冲 + **PLC** 补帧，丢弃迟到包不卡后续帧；自带浏览器 AEC | 消费端“最后一公里”（浏览器/手机 $\leftrightarrow$ 边缘网关）标准 |
| **WebSocket** | **TCP** + PCM16（`16 / 24 kHz`）或 Base64 $\mu$-law | 标准 HTTP 升级 + TLS，易穿企业防火墙 | **TCP 队头阻塞（HoL）**：单包丢失冻结整条队列直至重传 | 仅适合机房内稳定服务端间链路或电话桥接 |
| **SIP / PSTN** | SIP 信令 + RTP；**G.711**（`8 kHz` 8-bit，`64 kbps`） | 运营商 SIP 中继 $\leftrightarrow$ SIP 网关；**RFC 4733 DTMF** | `300～3400 Hz` 砖墙毁损高频擦音；支持 `SIP REFER` 转接 | 接入固话/手机号、IVR 替代与呼叫中心 |

为什么日常下载大文件时 TCP 能很快靠“收到 3 个重复 ACK 触发快重传”补包，语音流却经常失灵？因为下载大文件在几毫秒内连续涌出几十个数据包，丢掉一个后面立刻撞上 3 个后续包触发快重传；而实时语音每 `20 ms` 才发一个小包，等凑齐 3 个重复 ACK 本身就要消耗 `60 ms` 以上，一旦连丢两包甚至凑不齐 3 个重复确认，只能干等保守的 TCP 重传超时（RTO，通常 $\ge 200\ \mathrm{ms}$）。在单程 `40 ms`、`20 ms` 帧与 `200 ms` RTO 下，`#3` 丢失拖到 `t = 300 ms` 才补达，内核扣押先到的 **`9` 帧鲜活语音（`#4..#12`，整整 `180 ms`）**，二次退避更把 `P99` 推上 `353.6 ms`；而 WebRTC UDP 本地补帧把延迟稳锁在 `40 + 40 = 80 ms`。

![图149 单包丢失（#3 丢包，120 ms RTT）语音流对比：TCP 队头阻塞 vs WebRTC UDP + Opus PLC](../figures/fig149_concept_webrtc_udp_vs_tcp_hol.png)

**三问读懂图 149**：

- **上栏 TCP 为何制造整段静音僵直？** `#3` 丢包后，已抵达网卡的 `#4–#6` 为保严格字节序被全部扣押，干等 `120 ms RTT + 检测` 重传，制造 **`160–300+ ms`** 红色队头阻塞停顿并伴随堆积突放。
- **下栏 WebRTC UDP 如何化险为夷？** 解码器用本地 `PLC` 仅花 `20 ms` 补齐 `#3`，紧接着把 `#4–#8` 按时送入扬声器，端到端延迟稳锁 `~80 ms`。
- **上线必须监控什么回退？** 密切监控企业防火墙，避免 ICE 静默退化为 **TURN over TCP** 让队头阻塞卷土重来。

在实验 `E10-04`（单程 `40 ms`、`20 ms` 帧、抖动缓冲 `40 ms`）中，WebRTC 在 `2%` 与 `5%` 丢包下 `P95` 均稳锁 **`80.0 ms`**；WebSocket（TCP）在 `2%` 丢包时 `P95` 跃至 **`208.0 ms`**，`5%` 丢包时飙至 **`248.0 ms`**（WebRTC 的 **`3.10×`**）、`P99` 达 **`353.6 ms`**，30 秒通话制造 **`61` 次**可闻冻结。

接入传统电话网（PSTN/SIP）须落实四项协议实务：

- **编解码与流桥接**：[Twilio Media Streams](https://www.twilio.com/docs/voice/media-streams/websocket-messages) 用 WebSocket 传 Base64 编码的 8 kHz $\mu$-law，下游接 PCM16 前须解码，双向流须区分已发字节与实播字节；LiveKit SIP 把来电直接接入房间，选型时须分项核算中继、转码与媒体流费。
- **带外按键信号（RFC 4733 DTMF）**：采集卡号或密码时协商 RFC 4733 带外电话事件包而非带内音调检测，并直连校验接口避开录音与提示词。
- **异步流式答录机检测（AMD）**：在约 `600 ms` 先播极短真人问候，后台同步识别长播报与信箱“嘀”声，避免死等 `2.5～4.0 s` 吓走真人。
- **冷热转接（SIP `REFER`）**：冷转接直接移交号码；热转接先接通坐席做口头或工单头摘要，再以带 `Replaces` 头的 `SIP REFER` 或 B2BUA 桥接。

<a name="sec-10-2-2"></a>

### 10.2.2 V2V 关键路径延迟分解与右偏尾部放大

跨语言会话研究（Stivers 等人，2009，见第 9 章）显示人类自然轮次间隔众数约 `200 ms`，而语言规划需 `600 ms` 以上（Levinson，2016）。在语音产品体验中，端到端 V2V 低于 `500 ms` 干脆自然，`500～800 ms` 略有迟钝，突破 `1000～1200 ms` 用户会试探“喂？”并引爆双讲冲突。

| 关键路径跳步 | 级联管线内部操作 | 典型级联生产值（ms） | 优化 / 投机级联（ms） | 原生 S2S 对应跳步（ms） |
|---|---|---|---|---|
| **1. 采集 + AEC + 封包** | 模数转换、WebRTC AEC3、20 ms Opus 打包 | `20～40` | `20` | 采集 + 上行 WebRTC：`30～50`（典型 `50～80`） |
| **2. 网络上行** | 客户端 UDP 至边缘 SFU | `30～50` | `20～30` | （并入第 1 跳） |
| **3. VAD + 语义 EOT** | 静音窗 + 轮次分类（Smart-Turn v3 / Flux） | `100～250` | `50～120` | 模型内生端点检测：`40～80`（典型 `80～120`） |
| **4. 流式 ASR 定稿** | 句尾词定稿（CSR 一体化时与第 3 跳重叠） | `100～200` | `50～100` | —（原生音频直入） |
| **5. LLM 首词（TTFT）** | Prefill + 首输出 token（含预生成掩盖） | `150～250` | `80～150` | 原生首音 TTFA：`100～180`（典型 `150～250`） |
| **6. 分句缓冲积累** | 攒齐首 3～6 词送往 TTS | `40～80` | `20～40` | —（原生流式出音频帧） |
| **7. 流式 TTS 首包（TTFB）** | 合成首帧音频（Sonic / Flash / Aura-2） | `100～150` | `50～90` | — |
| **8. 网络下行 + 渲染** | SFU $\to$ 客户端 UDP + 抖动缓冲 + 声卡 | `40～80` | `30～50` | 下行 WebRTC + 渲染：`30～50`（典型 `40～70`） |
| **端到端 V2V 总计** | **用户末音素 $\to$ 智能体首可听音素** | **`510～850`**（零重叠和 `580～1100`） | **`270～480`**（零重叠和 `320～600`） | **`200～360`**（典型 `320～520`） |

> 注：表中区间允许阶段重叠，式 `(10-4)` 用 $\Delta_{\mathrm{ovl}}$ 记重叠时长；[入门前哨](00a_quickstart.md) 的 `1,150 ms` 为五段粗算，`E10-01` 零重叠 8 跳中位和为 `785.0 ms`，`E10-02` 仿真得端到端 `P50 = 802.8 ms`、`P95 = 927.6 ms`。

单跳网络或 GPU 推理耗时从不服从对称高斯分布：每跳既有硬性物理地板（传播时延与最小矩阵乘，严格为正），又有漫长的右偏重尾（一次重传、垃圾回收停顿或批处理排队可把耗时拉长数倍）。为什么右偏必然把均值拉到中位数上方？拿对称随机波动 $Z = +1$ 和 $Z = -1$ 代入指数倍率就能算明白：慢一档时倍率暴涨至 **$e^{+1} \approx 2.72$**（多拖出 `+172%`），快一档时倍率只缩到 **$e^{-1} \approx 0.37$**（最多省掉 `-63%`）；一快一慢平均下来是 `(2.72 + 0.37) / 2 = 1.54` 倍，向上拖延永远比向下提速更有力，因而均值系统性高于中位数。

#### 核心式 1：单跳平移对数正态分布矩公式（`E10-01`、`E10-02`）

将第 $i$ 跳延迟建模为 $L_i = f_i + m_i \exp(Z_i)$（$Z_i \sim \mathcal{N}(0, \sigma_i^2)$），其精确中位数、均值与方差为：

$$
\begin{aligned}
\mathrm{P50}_i &= f_i + m_i, \\
\mu_i &= \mathbb{E}[L_i] = f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right), \\
\operatorname{Var}(L_i) &= m_i^2 \left(\exp(\sigma_i^2) - 1\right)\exp(\sigma_i^2).
\end{aligned} \tag{10-3}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $L_i$ | 目标 | 第 $i$ 个串联跳步的随机挂钟延迟 | 标量，`ms`，$L_i > f_i$ |
| $f_i$ | 输入 | 第 $i$ 跳不可压缩的确定性物理地板 | 标量，`ms`，$f_i \ge 0$ |
| $m_i$ | 输入 | 扣除地板后的超额中位延迟 | 标量，`ms`，$m_i > 0$ |
| $\sigma_i$ | 调控 | 对数域抖动标准差，越大代表右偏重尾越长 | 无量纲，$\sigma_i \ge 0$，典型 `0.25～0.40` |
| $\mathrm{P50}_i,\; \mu_i,\; \operatorname{Var}(L_i)$ | 目标 | 第 $i$ 跳的精确中位数、期望均值与方差 | `ms`、`ms`、`ms²` |

直观量级上，当链路平稳、$\sigma_i \approx 0.1$ 时，均值仅比中位数高约 `0.5%`（$e^{0.005}\approx 1.005$）；一旦网络抖动或推理排队将 $\sigma_i$ 推升至 `0.5` 以上，均值就会比中位数高出 `13.3%+`，右偏长尾迅速拉长。

> **30 秒代入验算**：取单跳地板 $f_1 = 50\ \mathrm{ms}$、超额中位 $m_1 = 100\ \mathrm{ms}$、抖动 $\sigma_1 = 0.5$。中位数 $\mathrm{P50}_1 = 50 + 100 = \mathbf{150.0\ \mathrm{ms}}$；均值因右偏拉高为 $50 + 100\,e^{0.125} \approx \mathbf{163.31\ \mathrm{ms}}$（高于中位 `13.31 ms`）；标准差为 $\sqrt{100^2(e^{0.25}-1)e^{0.25}} \approx \mathbf{60.39\ \mathrm{ms}}$。

> **失效边界**：当单跳延迟出现双峰切换（例如缓存命中 `30 ms` 与冷启动 `600 ms` 混合）时，单峰平移对数正态会低估高分位跳变，须改用混合分布建模。

把 $M$ 个独立跳步串联起来，减去受限于 $0 \le \Delta_{\mathrm{ovl}} \le \sum_i f_i$ 的并发掩盖时长，再加上以概率 $p_s$ 触发的共同拥塞延迟 $S_{\mathrm{corr}} = \delta_s \ge 0$，总延迟 $L_{\mathrm{V2V}} = \sum_{i=1}^M L_i - \Delta_{\mathrm{ovl}} + S_{\mathrm{corr}}$ 属于**多跳随机耗时叠加**，各跳分位数并不可直接相加。

#### 核心式 2：8 跳串联矩合成与 P95/P99 长尾放大概率（`E10-02`）

$$
\begin{aligned}
\mathbb{E}[L_{\mathrm{V2V}}] &= \sum_{i=1}^{M}\left[f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right)\right] - \Delta_{\mathrm{ovl}} + p_s \delta_s, \\
\operatorname{Var}\!\left(\sum_{i=1}^{M} L_i\right) &= \sum_{i=1}^{M} m_i^2 \left(\exp(\sigma_i^2) - 1\right)\exp(\sigma_i^2).
\end{aligned} \tag{10-4}
$$

若将共同拥塞开关项 $S_{\mathrm{corr}}$ 计入端到端总方差，完整展开即为 $\operatorname{Var}(L_{\mathrm{V2V}}) = \sum_{i=1}^{M} \operatorname{Var}(L_i) + p_s(1 - p_s)\delta_s^2$：

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $M$ | 结构 | 关键路径上的串联跳步总数 | 正整数，典型级联 `8`、原生 S2S `4` |
| $\Delta_{\mathrm{ovl}}$ | 调控 | 流式并行或投机预生成掩盖掉的固定重叠时长 | `ms`，$0 \le \Delta_{\mathrm{ovl}} \le \sum_i f_i$ |
| $p_s,\; \delta_s$ | 输入 | 共同拥塞冲击发生概率与单次冲击时长 | $p_s \in [0, 1]$，$\delta_s \ge 0\ \mathrm{ms}$ |
| $\mathbb{E}[L_{\mathrm{V2V}}]$ | 目标 | 端到端 V2V 期望总延迟 | `ms` |
| $\operatorname{Var}(\sum_i L_i),\; \operatorname{Var}(L_{\mathrm{V2V}})$ | 目标 | $M$ 跳独立相加方差及计入拥塞开关项 $p_s(1-p_s)\delta_s^2$ 后的端到端总方差 | `ms²` |

紧随式 `(10-4)` 的总方差末尾项 **$+p_s(1 - p_s)\delta_s^2$** 怎么白话理解？把共同拥塞 $S_{\mathrm{corr}}$ 想象成一枚以概率 $p_s$ 合闸、幅度为 $\delta_s$ 的“网络拥堵开关”：开关永远断开（$p_s=0$）或永远卡死（$p_s=1$）时，这一项对延迟的额外方差为 `0`；而在半开半关（$p_s=0.5$）时最不稳定，开关方差达到峰值 $0.25\delta_s^2$。

串联跳数越多，单轮对话“全跳都侥幸不遇长尾”的概率越低。按互补事件只需两步推导：设单跳撞入自身 `P95` 尾部的概率为 $\alpha = 0.05$，则单跳“安全没撞尾”的概率为 $1 - \alpha$；$M$ 个独立跳步“全都安全没撞尾”的联合概率为 $(1 - \alpha)^M$：

$$
P(\text{all } M \text{ hops safe}) = (1 - \alpha)^M, \qquad P(\text{at least one tail hop}) = 1 - P(\text{all } M \text{ hops safe})
$$

其中 $\alpha \in (0,1)$ 为单跳尾部概率，$M$ 为独立串联跳步总数。用 `1` 减去“全都安全”，便得到至少一跳撞上长尾的精确概率：

$$
P(\text{at least one tail hop}) = 1 - (1 - \alpha)^M \tag{10-5}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\alpha$ | 输入 | 单个跳步超出其高分位门槛的尾部概率 | $(0, 1)$，对应 `P95` 取 `0.05` |
| $M$ | 结构 | 独立串联的环节总数 | 正整数 |
| $P(\text{at least one tail hop})$ | 目标 | 单轮通话至少撞上一跳长尾的概率 | $[0, 1]$，随 $M$ 单调递增 |

下面两张精简小表把 `E10-02`（6,000 次蒙特卡洛仿真，$\alpha = 0.05$）的架构尾部对比与 8 跳方差归因一并摊开：

| 指标（`E10-02` 6,000 次仿真） | 8 跳典型级联 | 4 跳原生 S2S | 核心工程解读 |
|---|---:|---:|---|
| 至少一跳撞尾概率 $1 - 0.95^M$ | **`33.66%`**（3 轮撞 1 轮） | **`18.55%`** | 跳数减半，撞尾几率近乎腰斩 |
| 逐跳中位和 $\sum \mathrm{P50}_i$ | `785.0 ms` | `295.0 ms` | 朴素相加严重低估真实尾部 |
| 闭式均值 / 实测 `P50` | `810.0`（仿真 `809.5`）/ `802.8 ms` | `303.6` / `297.8 ms` | 右偏把均值与总 `P50` 双双推高 |
| 端到端 **`P95`** / `P99` | **`927.6 ms`**（`1.182×`）/ `995.8 ms` | **`343.9 ms`** / `372.4 ms` | 级联 `P99` 紧逼 `1 s` 掉线疑虑线 |
| SLA 达标率 | **`48.25%`**（`<= 800 ms`） | **`100.0%`**（`<= 500 ms`） | 8 跳级联超半数通话超时 |

按方差占比 $s_m^{\mathrm{var}} = \operatorname{Var}(L_m) / \operatorname{Var}(L_{\mathrm{V2V}})$ 给 8 跳典型级联做长尾归因，前四项吞掉 **`95.3%`** 的总抖动方差：

| 跳步模块 | `llm_ttft` | `asr_finalize` | `vad_semantic_eot` | `tts_ttfb` | 其余 4 跳合计 |
|---|---:|---:|---:|---:|---:|
| **占总方差比例 $s_m^{\mathrm{var}}$** | **`47.1%`** | `19.2%` | `16.7%` | `12.3%` | `4.7%` |

<details data-pdf-mode="open-compact"><summary>推导证明：双跳反例与退化极限检验（为何 P50 和与 P95 和两端同时失真）</summary>

设两跳各以概率 $p$ 取 `1 ms`、以 $1-p$ 取 `100 ms`：当 $p = 0.95$ 时单跳 $\mathrm{P95}_i = 1\ \mathrm{ms}$（和为 `2 ms`），但两跳同时快概率仅 $0.95^2 = 0.9025 < 0.95$，总 `P95` 跃至 **`101 ms`**；改取 $p = 0.60$ 时两跳同快概率 $0.36 < 0.50$，连总中位数都跃至 `101 ms`。

在 `E10-02` 的 8 跳级联中出现严格不等式链：$\sum\mathrm{P50}_i(785.0) < \mathrm{P50}(802.8) < \mathbb{E}(810.0) < \mathrm{P95}(927.6) < \sum\mathrm{P95}_i(\mathbf{1{,}090.6\ \mathrm{ms}})$——各跳独立且同超各自 `P95` 的概率仅 $0.05^8 \approx 3.9\times 10^{-11}$，完全同向变化才是分位数可加的充分条件。退化极限：无拥塞且 $\sigma_i \to 0$ 时，$\exp(\sigma_i^2/2) \to 1$ 且方差归零，式 `(10-4)` 精确坍缩为 $\sum_i(f_i + m_i) - \Delta_{\mathrm{ovl}}$。

</details>

> **失效边界**：若各跳受同一上游拥塞源驱动，式 `(10-4)` 第二行右侧还须加上 $2\sum_{i<j}\operatorname{Cov}(L_i, L_j)$，正协方差会进一步抬高 `P99`；若重叠时长大到触发零点截断，第一行线性减法不再精确。

![图50 级联管线、优化投机管线与原生 S2S 端到端 V2V 延迟瀑布与分位尾部放大](../figures/fig50_ch10_v2v_latency_waterfall.png)

**三问读懂图 50**：

- **左栏 `(a)` 三条水平瀑布条差在哪？** 传统级联将 8 跳归并五段共 **`785 ms`**（`70+160+135+245+175`），优化级联压至 **`370 ms`**，原生 S2S 仅剩 **`295 ms`**。
- **右栏 `(b)` 分布曲线揭露什么风险？** 传统级联 `p95 = 928 ms`、`p99 = 996 ms` 紧逼 `1000 ms` 卡顿红线，而优化级联（`p95 = 421 ms`）与原生 S2S（`p95 = 344 ms`）稳缩左半区。
- **动手实操怎么验证？** 打开 **[Lab 4（全双工延迟与打断实验室）](../assets/readme/lab/lab04_duplex_latency_bargein.html)** 切换级联管线（`1,150 ms`）与原生全双工（`320 ms`）预设、三种端点方案（默认 VAD / `FireRedVAD` / `Parakeet-Realtime-EOU`），并拖动 `VAD 静音等待（100–600 ms）` 与 `网络往返 RTT（20–200 ms）` 滑块观察端到端延迟瀑布变化。

<a name="sec-10-2-3"></a>

### 10.2.3 投机预生成（`EagerEndOfTurn`）与自适应分句切分

在不放弃级联可控性的前提下，工业界用两项时序重叠技术砍掉 `250～400 ms` 关键路径耗时（轮次触发侧分析与练习见[第 9 章 §9.2.2](09_full-duplex-dialogue.md#sec-9-2-2)及 `E09-04`）。第一项是**投机预生成**（如 Deepgram Flux `EagerEndOfTurn` 与 LiveKit 预生成）：模型在检测到高概率收尾时不等静音窗耗尽，提前 $T_{\mathrm{lead}}$ 启动 LLM Prefill，若用户随后继续开口（`TurnResumed`）则丢弃该次投机计算。

#### 核心式 3：投机抢跑期望省时、回滚代价与首分句无缝切分（`E10-03`）

$$
\Delta L_{\mathrm{eager}} = (1 - p_{\mathrm{res}})\min\!\left(T_{\mathrm{lead}},\, L_{\mathrm{TTFT}}\right), \qquad \kappa_{\mathrm{comp}} = 1 + p_{\mathrm{res}}\, r_{\mathrm{spec}} \tag{10-6}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $T_{\mathrm{lead}}$ | 调控 | 相对最终端点判定提前启动 LLM 的抢跑时长 | `ms`，$T_{\mathrm{lead}} > 0$ |
| $L_{\mathrm{TTFT}}$ | 输入 | 大模型常规首词生成耗时（掩盖上限） | `ms`，典型 `150～250 ms` |
| $p_{\mathrm{res}}$ | 状态 | 抢跑后用户继续说话触发取消回滚的虚警概率 | $[0, 1]$，典型 `0.10～0.25` |
| $r_{\mathrm{spec}}$ | 输入 | 单次作废投机消耗的算力占正常一轮的比例 | $(0, 1]$，典型 `0.65` |
| $\Delta L_{\mathrm{eager}},\; \kappa_{\mathrm{comp}}$ | 目标 | 期望端到端延迟节省量与期望算力成本倍率 | `ms`、无量纲（$\ge 1$） |

第二项是**首短分句 + 后续整句**调度：流式 LLM 逐词吐出时先剥离 Markdown 并保护 `$4.50` 与 `Dr. Smith`（见第 5 章），首块仅攒 $N_1$ 词（如 4 词）立即送入有状态 TTS（如 Cartesia 持久 `context_id` 与 ElevenLabs `chunk_length_schedule`），趁首块播放窗 $N_1 / r_{\mathrm{spk}}$ 内并行算完剩余整句：

$$
\Delta L_{\mathrm{chunk}} = \frac{N_{\mathrm{sent}} - N_1}{r_{\mathrm{LLM}}}, \qquad T_{\mathrm{ready},2} \le \frac{N_1}{r_{\mathrm{spk}}} \tag{10-7}
$$

其中，第二块就绪耗时 $T_{\mathrm{ready},2}$ 由剩余 $(N_{\mathrm{sent}} - N_1)$ 词的“LLM 吐词时间”加上“TTS 合成时间”组成：

$$
T_{\mathrm{ready},2} = (N_{\mathrm{sent}} - N_1)\!\left(\frac{1}{r_{\mathrm{LLM}}} + \frac{\mathrm{RTF}}{r_{\mathrm{spk}}}\right)
$$

其中 $N_{\mathrm{sent}}$ 与 $N_1$ 为整句总词数和首块词数，$r_{\mathrm{LLM}}$ 为大模型吐词速率，$r_{\mathrm{spk}}$ 为人声播报语速，$\mathrm{RTF}$ 为 TTS 实时因子。各符号口径汇总如下：

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $N_{\mathrm{sent}},\; N_1$ | 输入 / 调控 | 整句总词数与首块立即送合成的短分句词数 | 正整数，$1 \le N_1 \le N_{\mathrm{sent}}$ |
| $r_{\mathrm{LLM}},\; r_{\mathrm{spk}}$ | 输入 | 大模型吐词速率与人声自然播报语速 | `words/s`（例 `35` 与 `2.6`） |
| $\mathrm{RTF}$ | 输入 | 实时因子（Real-Time Factor，处理耗时/音频时长；小于 `1` 表示快于实时） | 无量纲，例 `0.15` |
| $T_{\mathrm{ready},2}$ | 状态 | 相对首块起播时刻，第二块合成就绪所需的全部等待时间 | `s` 或 `ms` |
| $\Delta L_{\mathrm{chunk}}$ | 目标 | 相对死等整句换取的首音延迟提前量 | `s` 或 `ms` |

按 `E10-03` 验算：投机预生成取 $L_{\mathrm{TTFT}} = 190\ \mathrm{ms}$、$T_{\mathrm{lead}} = 160\ \mathrm{ms}$、$r_{\mathrm{spec}} = 0.65$，$p_{\mathrm{res}} = 10\%$ 时净省 $0.9 \times 160 = \mathbf{144.0\ \mathrm{ms}}$（算力倍率仅 `1.065×`），虚警涨至 `25%` 仍净省 `120.0 ms`（`1.1625×`）。首分句切分取 $N_{\mathrm{sent}} = 14$、$N_1 = 4$、$r_{\mathrm{LLM}} = 35\ \mathrm{words/s}$、TTS `TTFB = 100 ms`、$\mathrm{RTF} = 0.15$、$r_{\mathrm{spk}} = 2.6\ \mathrm{words/s}$，四步数值展开如下：

| 核算项目 | 分步算式 | 计算结果 | 工程含义 |
|---|---|---|---|
| **① 死等整句 14 词首音** | `14 / 35 × 1000 + 100` | `500.0 ms` | 等完整个句子再送 TTS 的基准首音 |
| **② 首 4 词切分首音** | `4 / 35 × 1000 + 100` | **`214.3 ms`** | 首音直接提前 **`285.7 ms`**（式 10-7） |
| **③ 首 4 词播音窗口** | `4 / 2.6 × 1000` | **`1,538.5 ms`** | 给后台留出的无卡顿“掩护播音时间” |
| **④ 剩余 10 词就绪耗时 $T_{\mathrm{ready},2}$** | `10 × (1/35 + 0.15/2.6) × 1000` | **`862.6 ms`** | 远小于 `1,538.5 ms`，两块无缝衔接 |

> **失效边界**：投机抢跑仅适合只读文本生成；若模型在抢跑阶段提前触发扣款、发短信等副作用工具，用户续说改口后将造成不可逆脏写，故投机分支须拦截一切写工具直至最终 EOT 落锤。

<a name="sec-10-2-4"></a>

### 10.2.4 Opus 丢包隐藏（PLC）与 PSTN/HFP 窄带频谱毁灭机制

语音包进入无线网与电话网后，面临两类物理信号失真：**突发丢包造成的帧边界喀哒声**，以及 **PSTN 3.4 kHz 砖墙低通叠加 8-bit 压扩**。

- **丢包隐藏（PLC）与 Opus DRED**：在 16 kHz 下每帧 `20 ms` 含 `320` 采样点，朴素零填充会制造刺耳喀哒跳变。因果线性 PLC 区分发声物理机制补帧：**浊音**（如元音 `/a/`）由声带规律振动产生，波形像波浪一样按基音周期重复，因此直接借前一个完整周期顺延并淡出；**清音**（如擦音 `/s/`）是无周期的气流摩擦，强行抄周期会产生刺耳金属哨音，只能顺着最后一个采样点指数衰减平滑静音。在 `E10-05`（5% 突发丢 6 帧）中，它将 SNR 从 `13.50 dB` 升至 `14.50 dB`、对数谱距离 LSD 由 `0.79 dB` 压至 **`0.46 dB`**、边界喀哒均方误差剧降 **`75.46%`**（配套真实语音 WAV 场景下达 **`+9.89 dB`** 与 **`98.26%`** 降幅）。现代 WebRTC 进一步采用 **Opus DRED** 捎带神经声学冗余，在 `10%～20%` 强丢包下维持可懂度。
- **G.711 $\mu$-law 与 3.4 kHz 擦音砖墙**：先懂两个声学词——**压扩（Companding）**就是发端“压缩”把小声音放大拉宽再编码、收端“扩张”还原，把有限的 8-bit 刻度优先留给轻声辅音；**`dBFS`** 是相对数字满量程 `0 dBFS` 的分贝刻度，越负声音越轻（`-32 dBFS` 约只有满幅的 `2.5%`）。$\mu$-law（$\mu = 255$）对数压扩在零点附近把量化步长做细约 `46×`，在 `E10-07` 中让轻声辅音（`-32 dBFS`）SQNR 从 8-bit 线性 PCM 的 `18.74 dB` 跃升至 **`36.23 dB`**（净赚 **`+17.48 dB`**）。但电话网 `300～3400 Hz` 带通切光了 `4.0～8.0 kHz` 的清擦音能量——在 `E10-06` 合成探针中，原始 `[3.8, 7.6] kHz` 擦音能量占 `18.86%`，7 kHz 宽带（mSBC）留存 **`100.0%`**，而 3.4 kHz 窄带（PSTN / HFP 1.5 CVSD）留存归 **`0.0%`**（按 $10^{-12}$ 地板记 `-112.76 dB`），直接导致电话客服中 `"F"` 与 `"S"`、`"fifteen"` 与 `"sixteen"` 频繁混淆。

<details data-pdf-mode="open-compact"><summary>推导证明：自相关门控因果 PLC 与 ITU-T G.711 μ-law 对数压扩（式 10-8、10-9）</summary>

**（1）自相关门控因果 PLC（`E10-05`）**：在丢包前已收历史帧上于滞后 $l \in [50, 160]$（对应 16 kHz 下 $f_0 \ge 100\ \mathrm{Hz}$）搜索最大归一化自相关 $\rho_{\max}$ 与基音周期 $\hat{T}_0$，连丢计数 $c \ge 1$：

$$
\rho(l) = \frac{\sum_{n} \tilde{x}[n]\,\tilde{x}[n+l]}{\sqrt{\sum_n \tilde{x}[n]^2 \sum_n \tilde{x}[n+l]^2}}, \qquad \hat{y}_{\mathrm{PLC}}[n] = \begin{cases}
\gamma^{c-1}\left(1 - \beta_{\mathrm{plc}} \frac{n}{L_f}\right) x_{\mathrm{hist}}[n \bmod \hat{T}_0], & \rho_{\max} \ge \rho_{\mathrm{th}}, \\
\gamma_{\mathrm{uv}}^{c-1}\, x_{\mathrm{hist}}[-1]\, e^{-\alpha_{\mathrm{uv}} n / L_f}, & \rho_{\max} < \rho_{\mathrm{th}}.
\end{cases} \tag{10-8}
$$

其中浊音门限 $\rho_{\mathrm{th}} = 0.45$，$x_{\mathrm{hist}}[n \bmod \hat{T}_0]$ 索引丢包前最后完整 $\hat{T}_0$ 点基音周期；浊音取 $\gamma = 0.80, \beta_{\mathrm{plc}} = 0.20$，清音取 $\gamma_{\mathrm{uv}} = 0.50, \alpha_{\mathrm{uv}} = 8.0$。当 $c \to \infty$ 时 $0.80^{c-1} \to 0$ 保证长断流平稳静音。配套试听 WAV 掩码选中 6 帧（含 3 帧原静音），按掩码 10 个边界或改动帧 5 个边界统计，喀哒均方误差降幅均达 **`98.26%`**。

**（2）ITU-T G.711 $\mu$-law 对数压扩（`E10-07`）**：取 $\mu = 255$，经对称中平 8-bit 量化 $Q_8[\cdot]$（精确映射 $0 \mapsto 0$ 消除静音直流偏置）：

$$
F(x) = \operatorname{sgn}(x)\frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)}, \qquad \hat{x} = F^{-1}(Q_8[F(x)]) = \operatorname{sgn}(\hat{y})\frac{(1 + \mu)^{|\hat{y}|} - 1}{\mu} \tag{10-9}
$$

对 $x = 0.025$（`-32 dBFS`），$F(0.025) \approx 0.360$（区间展宽 `14.4×`）；局部斜率 $F'(x) = \mu / ((1 + \mu|x|)\ln(1 + \mu))$ 在零点达 `45.99`（刻度细化 `45.99×`，按每细 2 倍多 `1 bit` 精度算，等价多出 $\log_2(45.99) \approx \mathbf{5.52}$ 有效位），满量程处仅 `0.180`（`-6 dBFS` 强元音降 `-4.64 dB`）。由洛必达法则，$\mu \to 0^+$ 时严格退回线性 PCM $F(x) = x$。

</details>

![图51 20 ms 丢包 PLC 修复、蓝牙 HFP 与 PSTN 3.4 kHz 窄带擦音频谱损失对比](../figures/fig51_ch10_plc_hfp_spectrum_loss.png)

**三问读懂图 51**：

- **左栏 `(a)` `0%` 丢包处红线为何略高于绿线？** 零丢包时红三角是未压缩 PCM 基线（`4.40`），绿圆点含 Opus 编码基线损耗（`4.25`）；一旦进入 `1%–5%` 弱网区，无 PLC 垂直跌破 `PESQ = 3.0`，而 **Opus DRED** 在 `20%` 丢包下仍稳守 `3.25+`。
- **右栏 `(b)` 粉色擦音带揭示了什么？** `4.5～6.6 kHz` 清擦音在 7 kHz mSBC 示意曲线下完好保留，而在 `3.4 kHz` PSTN/CVSD 示意曲线下骤降 `-95 dB`（与 `E10-06` 积分频带和数值下限不同，均指向高频物理损毁）。
- **排障结论是什么？** 丢包靠 DRED 补救，窄带高频缺失只能靠电话域微调 ASR 与宽带 G.722/Opus 协商预防。

---

<a name="sec-10-3"></a>

## 10.3 异步工具调用、打断回滚与客户端音频工程陷阱

语音包顺利穿过网络后，让线上系统频繁出现“怪异复现不了”的三大故障源分别是：同步查库冷场、打断后的幻影上下文漂移，以及浏览器与蓝牙耳机客户端音频栈陷阱。

<a name="sec-10-3-1"></a>

### 10.3.1 非阻塞异步工具调用、两级垫话、MCP 与三区 PII 脱敏

在电话里死等 `2.5 s` 查航班数据库等同于掉线。成熟系统的时间轴拆成两级协同：`t = 0 ms` 异步发起 `search_flight` $\to$ `t = 350 ms` 播报第一级垫话“好的，正在查明早十点航班” $\to$ `t = 2.0 s` 若仍在途则播第二级心跳“稍等，正在核对余票” $\to$ `t = 2.6 s` 携带 `WHEN_IDLE` 返回，等安抚句落地后无缝报出航班价格。教学调度器对每个唯一 `call_id` 仅接收一次结果，防止打断清队后重复回包重新入队。

下面的 **ASCII 三轨并行时序泳道图** 直观画出 `0～3.0 s` 内后台查库、前脑两级安抚以及 `WHEN_IDLE` / `INTERRUPT` 接棒关系：

```text
时间轴 (s)     0.0      0.35                  2.0           2.6         3.0
               |--------|---------------------|-------------|-----------|
轨1 后台查库   [=== search_flight 异步查询 (0.0 -> 2.6 s) ===]=> 回包(WHEN_IDLE)
轨2 语音前脑   ..(沉默)..[1级垫话: 正在查航班]..[2级心跳: 核对余票]->[无缝报价格]
轨3 紧急/风控  --------------------[若 1.1 s 触发风控警报]==> INTERRUPT 立停抢播
                                   (常规路径不触发，由 WHEN_IDLE 在句尾平稳接棒)
```

在原生非阻塞协议上（如 `gemini-3.8/4-live`、`gemini-live-1`、Amazon `Nova 2.5 Sonic` 与 `NemotronLabs VoiceChat`），标准异步模式随 `FunctionResponse` 附带三档调度指令：**`INTERRUPT`**（风控警报立停抢播）、**`WHEN_IDLE`**（常规结果排队等句尾）、**`SILENT`**（静默写背景上下文，如记录 CRM 备注）。注意 Gemini Live 不同思考档位的工具契约差异：

| Gemini Live 运行模式 | 适用端点与 `thinking_level` | 工具声明约束 | 返回调度与回合信号 |
|---|---|---|---|
| **标准 / 快速默认模式** | `gemini-live-1` / `gemini-3.8-live`；`gemini-4-live`（省略或 `MINIMAL`） | 同时支持 `NON_BLOCKING`（默认）与 `BLOCKING` | 支持 `INTERRUPT` / `WHEN_IDLE` / `SILENT`；由 `turnComplete: true` 收尾 |
| **扩展思考 / 深度推理模式** | `gemini-3.8-live-extended-thinking`；`gemini-4-live`（`LOW`/`MEDIUM`/`HIGH`） | **仅允许 `NON_BLOCKING`**（传 `BLOCKING` 报 API 错误） | 不支持三档调度；须追踪 `server_content.interaction_status`（`IN_PROGRESS` / `IDLE`） |

对接外部 CRM 与工单系统时，开源 **模型上下文协议（MCP**，`modelcontextprotocol/python-sdk`，MIT）已在 OpenAI Realtime Remote MCP、xAI Grok Voice、LiveKit Agents 与 Pipecat 中原生集成。语音接入 MCP 须守住三条时序约定，金融与医疗场景另设三区 PII 脱敏防线（完整实战见 [HB-07 实战一](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)）：

- **MCP 三条时序约定**：工具枚举在起呼预热阶段完成、长耗时调用在 `~350 ms` 给垫话并每 `~3.0 s` 给语音心跳、用户改口时配合代际围栏丢弃过时回包。
- **三区实时 PII 脱敏防线**：① 流式 ASR 后内联掩码卡号/证件号再入对话历史；② RFC 4733 DTMF 或口述验证码直连鉴权接口不进上下文；③ 录音与日志落盘旁路异步静音脱敏。

<a name="sec-10-3-2"></a>

### 10.3.2 打断上下文回滚：消除“幻影上下文”

现代流式 TTS 与原生 S2S 合成速度远快于实时播放（实时因子 $\mathrm{RTF} \approx 0.10\sim 0.20$）。一段长 $8.0\ \mathrm{s}$、含 24 词的确认语仅需 `1.2 s` 就全部算完并写入模型历史与播放缓冲；若用户在 `2.15 s` 插话打断，缓冲里未播出的 `5.85 s` 音频瞬间清空，不回滚历史就会让模型误以为自己早已念完末尾的 6 位确认码。

#### 核心式 4：实播时钟幻影回滚与打断 TTS 浪费比（`E10-09`）

记词级时间戳序列为 $\{(w_m, t_m^{\mathrm{start}}, t_m^{\mathrm{end}})\}_{m=1}^{M}$（单位统一为 `ms`），打断瞬间客户端真实已播时长为 $t_{\mathrm{play}} = t_{\mathrm{barge}} + t_{\mathrm{flush}}$（其中 $t_{\mathrm{barge}}$ 为打断触发时刻、$t_{\mathrm{flush}}$ 为停播清空延迟，均以 `ms` 计）。工业界裁剪已播前缀有两把粒度不同的尺子：**毫秒级覆盖回滚**（OpenAI Realtime `conversation.item.truncate` 配 `audio_end_ms`）像逐字量尺子，只要某个词播过一半（$\ge \theta_{\mathrm{cov}} = 50\%$）就算入耳；**块级确认回滚**（Twilio Media Streams `mark` + `clear`）像**快递按箱签收**，每 4 个词装一箱打一枚 `mark`，只有整箱全部播完并回执签收才算已听，开到一半的半箱全部保守作废：

$$
\begin{aligned}
\mathcal{H}_{\mathrm{ms}}(t_{\mathrm{play}}) &= \left\{\, m \;\middle|\; \frac{\max\!\left(0,\,\min(t_{\mathrm{play}}, t_m^{\mathrm{end}}) - t_m^{\mathrm{start}}\right)}{t_m^{\mathrm{end}} - t_m^{\mathrm{start}}} \ge \theta_{\mathrm{cov}} \,\right\}, \\
\mathcal{H}_{\mathrm{mark}}(t_{\mathrm{play}}) &= \left\{\, m \;\middle|\; \max_{k:\,\mathrm{mark}(k)=\mathrm{mark}(m)} t_k^{\mathrm{end}} \le t_{\mathrm{play}} \,\right\}.
\end{aligned} \tag{10-10}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $t_{\mathrm{play}}$ | 输入 | 打断瞬间客户端扬声器已真实播完的毫秒数（$t_{\mathrm{barge}} + t_{\mathrm{flush}}$） | `ms`，$t_{\mathrm{play}} \ge 0$ |
| $t_m^{\mathrm{start}},\; t_m^{\mathrm{end}}$ | 输入 | 第 $m$ 个词在合成音频里的起止播放时间戳 | `ms`，$0 \le t_m^{\mathrm{start}} < t_m^{\mathrm{end}}$ |
| $\theta_{\mathrm{cov}}$ | 调控 | 判定词已入耳的最小播放覆盖占比（`0.5` 等价词中点判据） | $[0, 1]$，常用 `0.50` |
| $\mathrm{mark}(m)$ | 结构 | Twilio 音频分块中包裹第 $m$ 词的确认标记编号 | 离散块 ID |
| $\mathcal{H}_{\mathrm{ms}},\; \mathcal{H}_{\mathrm{mark}}$ | 目标 | 按毫秒或按确认块回滚后保留进对话历史的词索引集合 | $\{1,\dots,M\}$ 的前缀子集 |

同时用**打断 TTS 浪费比**量化快于实时预缓冲带来的计费损耗（当 $C_{\mathrm{heard}} = 0$ 时比例未定义，保留原始计数）：

$$
\eta_{\mathrm{waste}} = \frac{C_{\mathrm{synth}} - C_{\mathrm{heard}}}{C_{\mathrm{heard}}} \tag{10-11}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $C_{\mathrm{synth}}$ | 输入 | 本轮已向 TTS 厂商计费合成的总字符数 | 非负整数 |
| $C_{\mathrm{heard}}$ | 输入 | 打断前真正响在用户耳边的实听字符数 | 正整数（$0$ 时未定义） |
| $\eta_{\mathrm{waste}}$ | 目标 | 每听到 1 个字符附带浪费的预合成字符比例 | 非负实数，不限速时上界 $\approx 1/\mathrm{RTF} - 1$ |

下表按 `E10-09`（24 词共 `110` 字符、前 6 词 `34` 字符，匀速每词 `333.3 ms`、总长 `7,999.2 ms`，每 4 词一箱打 `mark`，$\mathrm{RTF} = 0.15$ 仅 `1,199.9 ms` 算完）逐段核对用户在 $t_{\mathrm{play}} = 2{,}150.0\ \mathrm{ms}$ 打断时的裁剪结果（缓冲滞留 `5,849.2 ms`）：

| 词段与分箱 `mark` | 起止时间窗（`ms`） | `2,150.0 ms` 时已播覆盖率 | 毫秒回滚 $\mathcal{H}_{\mathrm{ms}}$（`50%`） | 按箱回滚 $\mathcal{H}_{\mathrm{mark}}$ |
|---|---|---|---|---|
| **第 1～4 词（箱 `m0`）** | `0.0 ～ 1,333.2` | `100.0%`（整箱已签收） | **保留**（4 词） | **保留**（4 词） |
| **第 5～6 词（箱 `m1` 前半）** | `1,333.2 ～ 1,999.8` | `100.0%`（但 `m1` 未满箱） | **保留**（累计 **`6` 词**） | **裁除**（`m1` 止于 `2,666.4 ms` 未回执） |
| **第 7 词（箱 `m1` 第 3 词）** | `1,999.8 ～ 2,333.1` | `(2150.0-1999.8)/333.3 =` **`45.1%`** | **裁除**（`< 50%`） | **裁除** |
| **第 8～24 词（箱 `m1` 尾～`m5`）** | `2,333.1 ～ 7,999.2` | `0.0%`（完全滞留缓冲） | **裁除** | **裁除** |

若不回滚将残留 `18/24 = 75.0%` 幻影词；按毫秒保留 **`6` 词**、按箱保守保留 **`4` 词**，单轮字符浪费比 $\eta_{\mathrm{waste}} = (110 - 34) / 34 = \mathbf{223.53\%}$。注意 Twilio `clear` 后也会回送已清除的待处理标记，须在发 `clear` 前冻结已确认连续前缀；神经模型自监听方案 **Self-Listening**（`arXiv:2609.05592`）见[第 9 章 §9.2.3](09_full-duplex-dialogue.md#sec-9-2-3)。

> **失效边界**：若 TTS 接口不返回词级时间戳而改按字符比例线性插值，语速起伏与句末停顿会把确认码位置拉偏 `150～300 ms`，引发关键数字误删或幻影泄漏。

![图120 打断后按已播毫秒回滚上下文的状态机与幻影 token 清除流程](../figures/fig120_concept_bargein_rollback_state.png)

**三问读懂图 120**：

- **上栏 `(a)` 怎样算出 `60%` 幻影比例？** `T_gen = 4.0 s` 语音在 `T_play = 1600 ms` 被打断，未播占比 `(4.0 - 1.6)/4.0 = 60%`，经读时钟、清缓冲、`item.truncate(1600 ms)` 与重置 KV 四步依次清除。
- **下栏 `(b)` 预告了哪项浏览器事故？** 红线 `AudioWorklet` 直连 `audioContext.destination` 会切断 WebRTC AEC 参考总线（`ERLE ≈ 0 dB`），绿线改经 `MediaStreamAudioDestinationNode` 接未静音 `<audio>` 才恢复 `ERLE ≥ 25 dB`。
- **上下两栏缺一可行吗？** 上栏治模型记错已说内容的逻辑幻觉，下栏治模型听见自己回声的物理幻听，生产环境缺一不可。

<a name="sec-10-3-3"></a>

### 10.3.3 生产级客户端音频工程陷阱：WebAudio、Chromium Bug、蓝牙与移动端

线上至少一半“AI 自己打断自己”“戴蓝牙耳机识别率腰斩”的工单，根源不在云端模型，而在客户端音频栈。把浏览器实时语音架构想成一家**分工明确的三岗餐厅**，各岗位绝不越界：

| 浏览器线程 | 餐厅岗位比喻 | 唯一职责与硬约束 |
|---|---|---|
| **UI 主线程** | 大堂服务员 | 只画界面与响应点击，不跑重音频运算 |
| **Web Worker** | 后台配菜员 | 专管网络收发与抗混叠重采样 |
| **AudioWorklet** | 灶台主厨 | 跑在高优先级实时音频车道（48 kHz 固定 `128` 样本量子约 `2.67 ms`，`process()` 内零临时堆分配） |

据此落实**四条浏览器避坑清单**：

- **① 淘汰废弃节点**：彻底弃用把切菜搬到大堂阻塞界面的 `ScriptProcessorNode`。
- **② 无锁共享内存传菜**：在 Worker 与 AudioWorklet 间用 `SharedArrayBuffer + Atomics`（配 `COOP: same-origin` 与 `COEP: require-corp`）建无锁环形队列替代高频 `postMessage()`。
- **③ 抗混叠降采样**：在 Worker 内先过抗混叠低通滤波，再把 `48 / 44.1 kHz` 降采至 `16 / 24 kHz`。
- **④ 手势内唤醒声卡**：在用户点击“开始通话”手势内同步调用 `await audioCtx.resume()`，避开 iOS Safari 自动播放挂起死锁。

当用户开启免提或笔记本外放时，若走 `AudioWorklet` 直连 `audioContext.destination`，就会触发 **Chromium Bug 687574**：浏览器内置 `libwebrtc` AEC3 拿不到播放参考信号，仅 5% 的外放漏音即可击穿 VAD 触发**自我打断死循环**。修复路径为首选原生 WebRTC `RTCPeerConnection` 音轨，或将 WebAudio 输出接入 `MediaStreamAudioDestinationNode` 并绑定到一个隐藏但**未静音（`muted = false`）**的 `<audio>` 元素。

#### 核心式 5：NLMS 声学回声消除与冷启动收敛（客户端 AEC 唯一归口推导，`E10-08`）

自适应回声消除器用权向量 $\mathbf{w}[n]$ 实时逼近扬声器到麦克风的房间脉冲响应 $\mathbf{h}$，从麦克风信号 $d[n]$ 中减去远端参考回声估计：

$$
e[n] = d[n] - \mathbf{w}^\top[n]\,\mathbf{x}[n], \qquad \mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\mu_{\mathrm{step}}}{\|\mathbf{x}[n]\|_2^2 + \varepsilon}\, e[n]\,\mathbf{x}[n] \tag{10-12}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{x}[n]$ | 输入 | 过去 $L$ 个采样点的远端播音参考向量 | $\mathbb{R}^{L}$，参考流缺失时置零致 AEC 失明 |
| $d[n]$ | 输入 | 麦克风实采信号（近端人声 + 房间回声 + 底噪） | 标量，归一化 PCM 幅值 |
| $\mathbf{w}[n]$ | 状态 | 当前估计的房间回声脉冲响应权向量（冷启动初值 $\mathbf{0}$） | $\mathbb{R}^{L}$ |
| $e[n]$ | 目标 | 扣除回声后的残差信号（送往 VAD 与 ASR） | 标量 |
| $\mu_{\mathrm{step}},\; \varepsilon$ | 调控 | 归一化步长（稳定收敛区间 $0 < \mu_{\mathrm{step}} < 2$）与防除零正则项 | 常用 $\mu_{\mathrm{step}} \in [0.15, 0.60]$，$\varepsilon > 0$ |

拆开看式 `(10-12)` 的三个设计细节，每一项都有直接的物理原因：

1. **为什么减 $\mathbf{w}^\top[n]\mathbf{x}[n]$**：它把远端播音参考 $\mathbf{x}[n]$ 乘以估计房间回声路径 $\mathbf{w}[n]$，算出“预测回声”；从麦克风信号 $d[n]$ 中减掉它，残差 $e[n]$ 就只剩纯净的近端人声。
2. **为什么沿 $e[n]\mathbf{x}[n]$ 调权**：若残差与参考同号说明回声没扣够、权重调大，反号说明扣过头、权重调小，每步顺着误差梯度逼近真实房间响应 $\mathbf{h}$。
3. **为什么要除以 $\|\mathbf{x}[n]\|_2^2 + \varepsilon$**：除以远端信号能量 $\|\mathbf{x}[n]\|_2^2$ 做归一化，防止对方突然大声播报时更新步子迈得过大而发散震荡；分母再加极小正数 $\varepsilon$，防止远端静音（$\|\mathbf{x}\|_2^2 = 0$）时触发除以零崩溃。

下表取单抽头通道 $h = 0.5$、$\mu_{\mathrm{step}} = 0.5$、远端恒取 $x = 1$、$\varepsilon \approx 0$ 逐拍步进，直观对比第 4 步近端用户突然大喊 $s = 2.0$ 时“无 DTD”与“开 Geigel DTD”的天壤之别：

| 步序 $n$ | 物理事件与麦克风 $d[n]$ | 残差 $e[n] = d[n] - w[n]\cdot 1$ | 无 DTD 新权重 $w[n+1]$ | 开 Geigel DTD 新权重 |
|---|---|---|---|---|
| `0` | 纯回声（$d = 0.5$，冷启动 $w[0]=0$） | `0.5000` | `0 + 0.5×0.5 = 0.2500` | `0.2500`（正常学习） |
| `1` | 纯回声（$d = 0.5$） | `0.2500` | `0.25 + 0.125 = 0.3750` | `0.3750`（误差减半） |
| `2` | 纯回声（$d = 0.5$） | `0.1250` | `0.375 + 0.0625 =` **`0.4375`** | **`0.4375`**（逼近 `0.5`） |
| `3` | 纯回声检验（若继续纯回声） | `0.0625` | `0.4688` | `0.4688` |
| `4`（改从 $w=0.4375$ 遇大喊） | 近端大喊 $s = 2.0 \Rightarrow d = 2.5$ | `2.5 - 0.4375 = 2.0625` | **`1.4688`**（权重冲爆毁滤波器） | **`0.4375`**（$\lvert 2.5\rvert > 0.5$ 立刻冻结） |

在 `E10-08` 中，无参考（`ERLE = 0 dB`）令纯播音段 **`53.19%`** 帧误触自打断（真实语音试听场景高达 **`88.06%`**，即 `59/67` 帧），接入 `22 dB` AEC3 后误打断降至 **`0.0%`**；48 抽头 NLMS 冷启动前 `250 ms` 平均 `ERLE` 仅 `8.94 dB`，末 `250 ms` 稳态收敛至 **`29.11 dB`**。

<details data-pdf-mode="open-compact"><summary>推导证明：NLMS 均方误差收缩条件 0 &lt; μ_step &lt; 2 与双讲冻结判据</summary>

记权误差 $\tilde{\mathbf{w}}[n] = \mathbf{h} - \mathbf{w}[n]$，无噪纯回声下 $e[n] = \tilde{\mathbf{w}}^\top[n]\mathbf{x}[n]$。令 $\varepsilon \to 0$ 并由 $\mathbf{h}$ 减去式 `(10-12)`，展开平方范数差：

$$\|\tilde{\mathbf{w}}[n+1]\|_2^2 - \|\tilde{\mathbf{w}}[n]\|_2^2 = -\frac{\mu_{\mathrm{step}}(2 - \mu_{\mathrm{step}})}{\|\mathbf{x}[n]\|_2^2}e^2[n]$$

因此权误差范数严格缩减当且仅当 **$0 < \mu_{\mathrm{step}} < 2$**（$\mu_{\mathrm{step}} = 1$ 单步投影最快，生产取 `0.15～0.60` 抗噪声失调）。回声抑制深度 $\mathrm{ERLE} = 10\log_{10}(\mathbb{E}[d^2[n]] / \mathbb{E}[e^2[n]])$ 仅在纯远端窗有效。双讲时近端人声 $s[n]$ 注入步长噪声 $\mu_{\mathrm{step}} s[n]\mathbf{x}[n] / (\|\mathbf{x}[n]\|_2^2 + \varepsilon)$，故须配 Geigel DTD（$|d[n]| > \gamma_{\mathrm{dtd}}\max|x[n-k]|$）与 `30 ms`（`480` 点）冻结尾挂；强非线性外放扬声器可串联轻量神经模型 **DTLN-aec**（`arXiv:2010.14337`，MIT）压制残余非线性回声。

</details>

> **失效边界**：冷启动 `t = 0` 时 $\mathbf{w}[0] = \mathbf{0}$，WebRTC AEC3 与 Apple `VoiceProcessingIO` 均需 `2～5 s` 有效播音收敛房间响应，开场白前 `1.5 s` 应适度抬高打断门限或先播轻提示音。

消费级应用最常见的音质滑坡发生在用户戴上蓝牙耳机的瞬间：经典蓝牙把单向高清播音（**A2DP**，`44.1/48 kHz`）与双向通话（**HFP**，同步 **SCO/eSCO**）割裂，一开蓝牙麦即退出 A2DP 跌入单声道 HFP：

| 蓝牙协议 / 编码 | 采样率与有效带宽 | 典型协议栈延迟 | 对语音智能体的真实冲击 |
|---|---|---|---|
| **HFP 1.5（CVSD）** | `8 kHz` 单声道 · `300～3400 Hz` | 含系统缓冲 **`100～200 ms`** | 强烈罐头音与斜率过载底噪，抹除擦音致 ASR 错词暴涨 |
| **HFP 1.6～1.8（mSBC）** | `16 kHz` 单声道 · `50～7000 Hz` | 含抖动缓冲 **`80～150 ms+`** | 可懂度可用，但强压缩剥离高频精细谐波 |
| **LE Audio / HFP 1.9（LC3-SWB）** | `32～48 kHz` · 最高 **`16 kHz`** | 算法加协议栈 **`20～30 ms`** | 近乎透明音质与优秀 PLC，跨厂商系统普及仍不均衡 |

移动端另有三处暗礁：

- **iOS 硬件 AEC 与蓝牙路由**：启用硬件 AEC 须把 `AVAudioSession` 设为 `.playAndRecord` 加 `.voiceChat` 并叠加 `.defaultToSpeaker`（改 `.default` 会静默关闭硬件 AEC）；`.allowBluetoothA2DP` 可保耳机高清播音改用手机麦，但放入口袋即失效。
- **iOS WKWebView 音轨开关**：反复切换 `MediaStreamTrack.enabled` 易损毁底层音频图，应完整销毁并重建 `MediaStream`。
- **Android 双讲剪切**：不同厂商 ROM 在 `MODE_IN_COMMUNICATION` 下易把近端大声插话误作回声静音，跨平台套壳应用常需原生音频桥接。

**3 组必听失真打卡任务（试听前请调低音量）**：按顺序完成以下三组对照，把抽象公式与耳朵实感对齐——

1. **打卡 1 · 丢包喀哒与 PLC 救场（回锚式 `10-8`）**：对比 `ch12_loss5_zerofill.wav` 与 `ch12_loss5_linear_plc.wav`，盯紧全段 6 帧（`5%` 突发）丢包中落在 `[0.08–2.48 s]` 语流里的**有声丢包点**（另含 3 帧原静音洞），听因果线性 PLC 如何把边界喀哒均方误差压降 **`98.26%`**、SNR 抬升 **`+9.89 dB`**。
2. **打卡 2 · 窄带擦音砖墙（回锚式 `10-9`）**：对比宽带基准 `ch12_clean_16k_wideband.wav` 与 `ch12_bluetooth_hfp_cvsd_8k.wav` / `ch12_pstn_g711_mulaw_3k4.wav`，听 `[0.08–2.48 s]` 清擦音被 `3.4 kHz` 砖墙切光后如何瞬间发闷。
3. **打卡 3 · 浏览器回声自打断（回锚式 `10-12`）**：听 `ch12_aec_echo_bleed.wav` 中 `[0.10–1.92 s]` 远端女声回声漏麦与 `[1.56–2.46 s]` 近端男声插话，直观感受 Chromium Bug 687574 引发的 `88.06%` 误打断现场。

| 试听音频 | 关键秒级听点 | 有效 / 峰值电平（dBFS） | 一句话定量结论 |
|---|---|---|---|
| [ch12_clean_16k_wideband.wav](../codes/chapters/ch12/audio/ch12_clean_16k_wideband.wav) | `[0.08–0.50 s]` 与 `[0.56–2.48 s]` 两段真实女声高频擦音 | `-20.74` / `-3.93` | 宽带基准：高频擦音占比 **`15.63%`** |
| [ch12_loss5_zerofill.wav](../codes/chapters/ch12/audio/ch12_loss5_zerofill.wav) | 全程 6 帧（`5%` 突发，含 3 处有声丢包点）`20 ms` 静音洞与喀哒 | `-20.81` / `-3.93` | 朴素零填充：SNR 跌至 **`17.45 dB`** |
| [ch12_loss5_linear_plc.wav](../codes/chapters/ch12/audio/ch12_loss5_linear_plc.wav) | 同 6 帧丢包位置，有声段喀哒跳变显著抹平 | `-20.76` / `-3.93` | 因果线性 PLC：SNR 升至 **`27.34 dB`**（**`+9.89 dB`**），喀哒降 **`98.26%`** |
| [ch12_bluetooth_hfp_cvsd_8k.wav](../codes/chapters/ch12/audio/ch12_bluetooth_hfp_cvsd_8k.wav) | `[0.08–2.48 s]` 擦音瞬间变闷，伴斜率底噪 | `-22.63` / `-3.83` | 蓝牙 HFP CVSD：擦音留存 **`0.0%`**，SNR **`5.12 dB`** |
| [ch12_pstn_g711_mulaw_3k4.wav](../codes/chapters/ch12/audio/ch12_pstn_g711_mulaw_3k4.wav) | 同两段语流被 `3.4 kHz` 砖墙切光高频 | `-22.74` / `-3.74` | PSTN G.711 $\mu$-law：擦音留存 **`0.0%`**，SNR **`4.93 dB`** |
| [ch12_aec_echo_bleed.wav](../codes/chapters/ch12/audio/ch12_aec_echo_bleed.wav) | `[0.10–1.92 s]` 远端女声回声漏麦 + `[1.56–2.46 s]` 近端男声插话 | `-16.26` / `-1.41` | Chromium Bug 687574：纯播音段 **`88.06%`**（`59/67` 帧）误打断 |

> 音频生成参数说明：以上 6 段 `2.56 s`、`16 kHz` 试听由 [`generate_ch12_audio.py`](../codes/chapters/ch12/examples/generate_ch12_audio.py) 基于真实中文女声（`zh_female_clean.wav`，经 `4.1 kHz` 高频搁架增强）与真实中文男声插话（`zh_male_clean.wav`）以共享导出增益 `0.883139` 确定性导出，校验和归档于 [`MANIFEST.json`](../codes/chapters/ch12/audio/MANIFEST.json)。

![图 10-SVG 浏览器 AEC / 蓝牙 HFP 排坑与多轮 O(K^2) 成本滑窗削顶](../figures/svg/svg_ch10_browser_aec_pitfalls.svg)

**三问读懂图 10-SVG**：

- **上栏 `(a)` 怎样拆解浏览器回声与蓝牙窄带双坑？** 左侧红框展示 `AudioWorklet` 直通 `destination` 绕开 Chromium AEC3 参考导致 `ERLE ≈ 0 dB` 并触发自打断；下方绿框改为 `RTCPeerConnection → 原生 <audio>` 喂入远端参考，恢复 `ERLE ≈ 22 dB` 且误打断降至 `0.0%`；右侧橙框标出开启蓝牙免提协议 HFP 后强制退回 `8 kHz` 窄带，截断 `3.4 kHz` 以上 `/s/`、`/f/` 擦音。
- **下栏 `(b)` 怎样把 40 轮上下文账单从二次方压成线性？** 无压缩模式下 40 轮纯历史重算按 $O(K^2)$ 累积达 `819,000 tok`；开启 $W_{\mathrm{trig}} = 25{,}000\ \mathrm{tok}$ 滑窗削顶后在第 24 轮触发裁剪，累计历史压至 `527,450 tok`，纯历史重算省 `35.6%`，含系统提示的全口径单分钟账单压回 `$0.0930/min` 并省 `31.98%`（详细推导见下节 §10.4.2 与 `E10-14`）。
- **哪里可以交互体验延迟、打断与三轨计费联动？** 打开 **[Lab 4（全双工延迟、打断与三轨计费实验室）](../assets/readme/lab/lab04_duplex_latency_bargein.html)** 切换级联/原生预设并开启“咖啡馆噪声 + 回馈词”反例观察打断回滚日志，也可直接滚动至其第 04 板块拖动月通话量 $M$ 与轮数 $K$ 实时核算三轨账单与双 H100 HA 盈亏平衡。

---

<a name="sec-10-4"></a>

## 10.4 Voice Agent 三轨成本经济学与自建 GPU 盈亏平衡（2026-12-25 快照）

决定语音产品盈亏的底层经济规律有两条：**非对称模态计费**（按开口字符计费的 TTS、按连接时长含静音计费的流式 STT、按音频 token 或会话秒计费的原生 S2S）与**多轮状态上下文的二次方复利**。

> **2026-12-25 商业定价与排期说明**：本节所有商业价格、发布状态与停服排期均以 `2026-12-25` 公开挂牌口径为准，完整原始价目归档于 [2026-12 定价数据表](../reports/snapshots/2026-12.json)。正文聚焦三轨计费方程与 5 类代表栈对照，全量 STT/TTS/S2S 动态价目、实时三轨滑块计算器与停服倒计时表见 **[全景生态与三轨成本看板（ecosystem.html）](../site/ecosystem.html) Tab 4**，交互式月量/轮数与双 H100 HA 核算器亦内置于 **[Lab 4 第 04 板块](../assets/readme/lab/lab04_duplex_latency_bargein.html)**。

<a name="sec-10-4-1"></a>

### 10.4.1 标准 5 分钟通话基准与级联管线单分钟成本解剖

为在级联、商业 S2S 与自建 GPU 间严格同口径对照，统一锚定一通标准 **5.0 分钟（300 s）、10 轮企业客服通话**：每轮 `30 s`（用户说 `12 s` 占 40% + 智能体说 `12 s` 占 40% + 静音停顿 `6 s` 占 20%）；播音语速 `850 chars/min`，2.0 分钟实听 `1,700` 字符，叠加 **`20%`** 打断预缓冲浪费共合成 `2,040` 字符；系统提示 $P_0 = 1{,}000$ 文本 token、每轮增量 $\Delta_{\mathrm{txt}} = 100$ token，累计输出 `500` token。10 轮累计输入与未缓存部分直接算清：

$$
I_{\mathrm{txt}}(10) = 10 \times 1{,}000 + \frac{10 \times 9}{2} \times 100 = 14{,}500, \qquad I_{\mathrm{unc}} = 1{,}000 + 9 \times 100 = 1{,}900
$$

其中第 1 轮首次写入 `1,000` 系统提示未命中缓存，之后第 2～10 轮每轮仅新增的 `100` 对话 token 未缓存，其余 $I_{\mathrm{cac}} = 14{,}500 - 1{,}900 = 12{,}600$ token 全部命中前缀缓存。

#### 核心式 6：级联管线每分钟全链路成本方程（`E10-12`）

$$
\begin{aligned}
I_{\mathrm{txt}}(K) &= K P_0 + \frac{K(K-1)}{2}\,\Delta_{\mathrm{txt}}, \\
c_{\mathrm{casc}} &= c_{\mathrm{STT}} + \frac{I_{\mathrm{unc}}\, p_{\mathrm{in}} + I_{\mathrm{cac}}\, p_{\mathrm{cac}} + O_{\mathrm{txt}}\, p_{\mathrm{out}}}{10^6\, T_{\mathrm{call}}} + \frac{\rho_{\mathrm{talk}}\, R_{\mathrm{char}}\,(1 + \eta_{\mathrm{waste}})}{1000}\, p_{\mathrm{TTS}} + c_{\mathrm{trans}}.
\end{aligned} \tag{10-13}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $K,\; P_0,\; \Delta_{\mathrm{txt}}$ | 输入 | 通话轮数、系统提示词长与单轮对话增量 | 轮、token、token |
| $I_{\mathrm{unc}},\; I_{\mathrm{cac}},\; O_{\mathrm{txt}}$ | 状态 | 累计未缓存输入、缓存命中输入与输出文本 token | token（$I_{\mathrm{unc}} + I_{\mathrm{cac}} = I_{\mathrm{txt}}(K)$） |
| $p_{\mathrm{in}},\; p_{\mathrm{cac}},\; p_{\mathrm{out}}$ | 输入 | 文本 LLM 未缓存输入、缓存命中输入与输出单价（文本模态，区别于式 `(10-15)` 音频单价） | `$/1M tok` |
| $T_{\mathrm{call}}$ | 输入 | 单通通话总时长 | `min`（本节标准通话取 `5.0`） |
| $c_{\mathrm{STT}},\; c_{\mathrm{trans}}$ | 输入 | 按连接总时长计费的流式 STT 单价与通道传输费 | `$/min` |
| $\rho_{\mathrm{talk}},\; R_{\mathrm{char}},\; \eta_{\mathrm{waste}}$ | 输入 / 调控 | 智能体发声占比、纯播音字符速率与打断预缓冲浪费率 | `0.40`、`850 chars/min`、`[0.15, 0.35]` |
| $p_{\mathrm{TTS}},\; c_{\mathrm{casc}}$ | 输入 / 目标 | 每千字符 TTS 挂牌单价与级联每分钟全链路成本 | `$/1k chars`、`$/min` |

> **模态口径与 1 行 TTS 算式核对**：注意式 `(10-13)` 中的 $p_{\mathrm{in}}, p_{\mathrm{cac}}, p_{\mathrm{out}}$ 全部对应**文本模态** LLM 单价（区别于后文式 `(10-15)` 的原生**音频模态**单价）。以标准 PSTN 档流式 TTS 为例，代入公式第 3 项直接得：`0.40 × 850 × (1 + 0.20) / 1000 × 0.040 USD = 408 / 1000 × 0.040 USD =` **`0.01632 USD/min`**。

下表按 `E10-12` 打印两档典型级联栈的“每分钟超市小票”（含 `20%` 打断预缓冲浪费；外呼高频打断把浪费率推至 `35%` 时，标准 PSTN 档立涨至 **`$0.0377/min`**）：

| 费用科目 | 经济 WebRTC 档（`$/min`・占比） | 标准 PSTN 档（`$/min`・占比） | 核心成本真相 |
|---|---|---|---|
| **流式 STT** | Deepgram Nova-3：`$0.00480`（`25.5%`） | Deepgram Flux：`$0.00650`（`18.2%`） | 按连接总时长含静音计费 |
| **文本 LLM** | 轻量模型：`$0.00031`（**`1.62%`**） | 轻量模型：`$0.00036`（**`1.00%`**） | 文本大模型在语音账单里几乎最便宜 |
| **流式 TTS（含 20% 浪费）** | Aura-2：`$0.01224`（**`64.9%`**） | `$0.040/1k` TTS：`$0.01632`（**`45.7%`**） | **绝对大头**，占总价近半至三分之二 |
| **媒体 / 电话通道 + 合计** | LiveKit `$0.00150` $\to$ **`$0.0188/min`** | Twilio `$0.01250`（`35.0%`） $\to$ **`$0.0357/min`** | PSTN 电话中继是第二大成本项 |

> **失效边界与 `2026-12-25` 级联口径提醒**：
>
> - **① STT 连接时长计费陷阱**：`AssemblyAI STT-3.7-Realtime`（`$0.0075/min`）与 `Universal-Streaming`（`$0.0025/min`）按 **WebSocket 连接时长（含静音）** 计费，而非仅按有效开口时长计费，长静音坐席等待会直接推高账单。
> - **② Google TTS 跨年涨价 2×**：`gemini-3.8-flash-tts`（`$9 → $18/1M` 音频输出 token）与 `gemini-3.8-flash-lite-tts`（`$6 → $12/1M`）促销期将于 `2026-12-31` 结束、**`2027-01-01` 起价格翻倍（2×）**，预算排期须直接按 2027 单价核算。
> - **③ 预览版迁移期限**：`gemini-3.1-flash-tts-preview` 停服日期**顺延至 `2027-01-30`**，新项目应直接迁移至 `gemini-3.8-flash-tts` 或其他现役 TTS。

<a name="sec-10-4-2"></a>

### 10.4.2 商业 API 三轨计费账本、$O(K^2)$ 多轮复利与滑窗削顶

截至 `2026-12-25`，实时语音大模型商业计费已彻底分化为**三条独立轨道**，早期“Google Live 无前缀缓存”的旧成本形态已由新一代默认模型取代：

- **轨道一（Token + 高比例缓存）**：`2026-12-16` 上线的生产默认 **`gemini-live-1`**（WebRTC/WS，70+ 语种、2,000+ 音色）引入 **95% 隐式缓存**（1 FPS 视频约 `$0.015/min`），化解了前代无缓存模型的二次方重算瓶颈；同轨 OpenAI **`gpt-realtime-2.1`**（音 `$32/$0.40/$64`、文 `$4/$0.40/$24`）及 `-mini`（音 `$10/$0.30/$20`）则依赖稳定前缀保住缓存折扣。
- **轨道二（按秒线性计费 + 独立后端）**：为根除 $O(K^2)$ 波动，Google **`gemini-live-duplex-1`**（`2026-12-16`）按纯音 `$0.09/min`、音视 `$0.105/min`、待机 `$0.02/min` 加后台思考 token 计费；OpenAI **`gpt-live-1.2`**（`2026-12-18`，含原生音视与屏享）按纯音 `$0.05/min`、音视 `$0.07/min`、待机 `$0.02/min` 加独立后端 LLM（10 轮缓存全栈约 `$0.058/$0.078/min`）；Meta **`Muse Realtime Voice`**（`muse-realtime-voice-1.0`，`2026-12-17`）为 `$0.02/min`；xAI **`Grok Voice 3.0`** 为 `$0.08/min` + 文本注入 `$0.004/条`（含 ZDR）。
- **轨道三（自建 GPU 摊销）**：见 §10.4.3 双口径盈亏平衡方程。

<details>
<summary>次要供应商 API 边界与旧代对照表（截至 2026-12-25）</summary>

| 厂商与产品 | 公开接口边界或旧代差异说明 |
|---|---|
| **Google 旧代无缓存接口** | `gemini-3.8-live` 与 `2026-12-02` 发布的 `gemini-4-live`（音频 `$3/$12`）未带 95% 隐式缓存；`gemini-live-1` 位于 Live Interactions `v1beta` |
| **OpenAI `Quip`** | 仅限消费端免费版，**无开发者 API** |
| **xAI 旧代接口** | `grok-voice-think-fast-1.0` 已于 `2026-10-14` 弃用，区别于现役 `Grok Voice 3.0` |
| **Anthropic Claude Voice** | 仅限消费端，Messages API **无公开原生音频端点** |
| **ByteDance `SeedRealtime`** | 仅落地豆包 App，**无火山引擎公开 API** |

</details>

下表汇总 5 类现役代表栈（完整价目与停服倒计时见 [`../site/ecosystem.html`](../site/ecosystem.html) Tab 4）：

| 计费轨道（`2026-12-25` 现役代表） | 代表模型 / 架构栈 | 公开核心费率口径 | 5 分钟 10 轮估算单价 | 核心成本杠杆 |
|---|---|---|---|---|
| **级联基线（经济 / 标准）** | Nova-3 + 轻量 LLM + Aura-2 / Flux + Sonic + Twilio | 分组件（STT 按时 + TTS 按字符 + 传输） | **`$0.0188`**（WebRTC）/ **`$0.0357`**（PSTN） | 压紧 TTS 预缓冲与直连 SIP |
| **轨一：Token + 95% 隐式缓存** | Google `gemini-live-1`（GA，WebRTC/WS） | Token 计费 + **95% 隐式缓存**；1 FPS 视频 `$0.015/min` | 线性压平历史重算（替代旧无缓存形态） | 保持前缀稳定，享 95% 缓存折扣 |
| **轨一：Token + 前缀显式缓存** | OpenAI `gpt-realtime-2.1`（及 `-mini`） | 音频 `$32 / $0.40 / $64`（`mini` `$10 / $0.30 / $20`） | 命中 **`$0.0431`**（`mini` `$0.0134`）；失效 **`$0.1520`** | 严防动态时间戳击穿缓存（`3.52×` 暴涨） |
| **轨二：按秒线性全双工** | `Meta Muse` / `gpt-live-1.2` / `Grok Voice 3.0` / `gemini-live-duplex-1` | `$0.02` / `$0.05(AV $0.07)` / `$0.08` / `$0.09(AV $0.105)` per min（待机 `$0.02`） | 随分钟线性增长（`gpt-live-1.2` 加后端缓存约 `$0.058/$0.078`） | 长对话免 $O(K^2)$ 复利，控制待机态与后台思考 |
| **轨三：自建 H100 FP8 解耦** | `vLLM-Omni`（`35%` 利用率，42 路/卡） | 纯算力 `$0.0040/min` + 传输 `$0.002/min` + 固定费 | 越过 `347k～1.119M min/mo` 后低于商业线 | 昼夜利用率与双卡 HA 固定成本摊销 |

<details><summary>2027 Q1 停服退市排期、调价与供应商风险台账（截至 2026-12-25）</summary>

下表汇总截至 `2026-12-25` 已停服、临期退市与即将调价的语音 API，供线上架构评审按期规划迁移（实时倒计时见 [`../site/ecosystem.html`](../site/ecosystem.html) Tab 4）：

| 厂商 | 临期退市 / 已停服 / 涨价 API | 生效日期 | 状态与官方替代路径 |
|---|---|---|---|
| **OpenAI（第 1 批）** | `tts-1`、`tts-1-hd`、`gpt-4o-mini-tts` | `2027-01-06` | 临期退市；替代：`gpt-realtime-2.1-mini` |
| **OpenAI（第 2 批）** | `gpt-4o`、`gpt-4.1` | `2027-01-14` | 临期退市；替代：GPT-5 / GPT-6 系列 |
| **OpenAI（第 3 批）** | 旧版 `gpt-realtime`、旧版 `gpt-audio` | `2027-01-20` | 临期退市；替代：`gpt-realtime-2.1` / `gpt-live-1.2` |
| **OpenAI（第 4 批）** | `whisper-1`、`gpt-4o-transcribe`、`gpt-4o-mini-transcribe` | `2027-02-26` | 临期退市；替代：`gpt-transcribe` / `gpt-live-transcribe` |
| **Google DeepMind** | `gemini-3.8-flash-tts` / `gemini-3.8-flash-lite-tts` | `2027-01-01` | 促销结束**涨价 2×**（`$9→$18`、`$6→$12` 每百万音频输出 token） |
| **Google DeepMind** | `gemini-3.1-flash-tts-preview` | `2027-01-30` | 停服顺延至 `2027-01-30`；替代：`gemini-3.8-flash-tts` |
| **历史硬停服警示** | Hume AI EVI / Octave TTS（`2026-11-13`）、`lyria-realtime-exp`（`2026-12-15`）、Sora 2 / Pro（`2026-09-24`） | 已永久停服 | 仅作供应商单点依赖风险样本，生产层须保留抽象适配器 |

</details>

理解轨道一（Token 制）与轨道二（按秒制）何时出现成本交叉拐点，核心在于量化**无压缩多轮音频历史的二次方累加**以及**缓存失效或滑窗削顶**的精确影响。只要每轮新增固定音频 token $\Delta_{\mathrm{hist}} = \delta_{\mathrm{in}} + \delta_{\mathrm{out}}$ 且不截断历史，第 $k$ 轮须重送前 $k-1$ 轮全部音频，累计输入音频 token 按等差三角增长：

#### 核心式 7：$O(K^2)$ 多轮音频账单、缓存失效暴涨与滑窗削顶上界（`E10-13`、`E10-14`）

$$
I_{\mathrm{audio}}(K) = \underbrace{K\,\delta_{\mathrm{in}}}_{\text{fresh audio in}} + \underbrace{\sum_{k=1}^{K}(k-1)\,\Delta_{\mathrm{hist}}}_{\text{re-sent audio history}} = K\,\delta_{\mathrm{in}} + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}} \tag{10-14}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $K$ | 输入 | 会话累计对话轮数 | 正整数（单轮评测 $K = 1$ 时二次项归零） |
| $\delta_{\mathrm{in}},\; \delta_{\mathrm{out}}$ | 输入 | 单轮新增用户音频输入与智能体音频输出 token 数 | token/轮（`10～25 tok/s`） |
| $\Delta_{\mathrm{hist}}$ | 状态 | 单轮沉淀进上下文历史的音频增量（$\delta_{\mathrm{in}} + \delta_{\mathrm{out}}$） | token/轮 |
| $I_{\mathrm{audio}}(K)$ | 目标 | $K$ 轮通话累计计费的音频输入 token 总量 | token，随 $K$ 呈 $O(K^2)$ 增长 |

为什么历史重送是三角形系数 $K(K-1)/2$？看前 4 轮“叠罗汉”账本就能直观验证：

| 对话轮次 $k$ | 第 `1` 轮 | 第 `2` 轮 | 第 `3` 轮 | 第 `4` 轮 | 4 轮累计历史重送 |
|---|---|---|---|---|---|
| **需重送的既往历史** | `0` 份 | `1` 份 $\Delta_{\mathrm{hist}}$ | `2` 份 $\Delta_{\mathrm{hist}}$ | `3` 份 $\Delta_{\mathrm{hist}}$ | `0+1+2+3 = 6 = 4×3/2` 份 |

将未缓存单价 $p_{\mathrm{in}}$、缓存命中单价 $p_{\mathrm{cac}}$、输出单价 $p_{\mathrm{out}}$ 与前缀缓存失效系数 $\xi \in [0, 1]$ 代入，得总音频账单：

$$
C_{\mathrm{audio}}(K;\,\xi) = \frac{1}{10^6}\!\left[ K\left(\delta_{\mathrm{in}} p_{\mathrm{in}} + \delta_{\mathrm{out}} p_{\mathrm{out}}\right) + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}}\,\Big((1-\xi)p_{\mathrm{cac}} + \xi\, p_{\mathrm{in}}\Big) \right] \tag{10-15}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $p_{\mathrm{in}},\; p_{\mathrm{cac}},\; p_{\mathrm{out}}$ | 输入 | 原生 S2S 音频未缓存输入、缓存命中输入与输出单价（音频模态，区别于式 `(10-13)` 文本单价） | `$/1M tok`（如 `$32 / $0.40 / $64`） |
| $\xi$ | 调控 / 状态 | 缓存失效系数（`0` 为全程命中，`1` 为全程失效） | $[0, 1]$；无缓存旧接口等价 $p_{\mathrm{cac}} = p_{\mathrm{in}}$ |
| $C_{\mathrm{audio}}(K;\,\xi)$ | 目标 | 整通 $K$ 轮通话的纯音频累计费用 | 美元（`$`） |

对无缓存接口（如 `gemini-3.8-live`、`gemini-4-live`、Amazon `Nova 2.5 Sonic`）或超长会话，必须启用**滑窗上下文压缩（`contextWindowCompression`）**：当历史长度触达阈值 $W_{\mathrm{trig}}$ 时裁回目标窗口 $W_{\mathrm{win}}$，首次触发轮次 $K_c = \lfloor (W_{\mathrm{trig}} - P_0)/\Delta_{\mathrm{hist}}\rfloor + 1$，将历史重算从 $O(K^2)$ 压平为有界线性 $O(K)$：

$$
I_{\mathrm{hist}}^{\mathrm{comp}}(K) \le \frac{K_c(K_c-1)}{2}\,\Delta_{\mathrm{hist}} + (K - K_c)\,(W_{\mathrm{trig}} - P_0), \qquad K > K_c \tag{10-16}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $W_{\mathrm{trig}},\; W_{\mathrm{win}}$ | 调控 | 触发滑窗裁剪的上限长度与裁剪后保留的目标窗口 | token（如 `25,000 → 8,000`） |
| $P_0$ | 输入 | 常驻不裁剪的系统提示词长度 | token（常用 `1,000`） |
| $K_c$ | 状态 | 首次触达压缩阈值前的轮数 | 正整数，$\lfloor (W_{\mathrm{trig}}-P_0)/\Delta_{\mathrm{hist}}\rfloor + 1$ |
| $I_{\mathrm{hist}}^{\mathrm{comp}}(K)$ | 目标 | 开启滑窗削顶后的累计重送历史 token 上界 | token，超过 $K_c$ 后呈线性增长 |

**为何式 `(10-16)` 用保守上界 $\le$ 且公式本体不含 $W_{\mathrm{win}}$？** 实际历史涨到 $W_{\mathrm{trig}}$ 就被裁回 $W_{\mathrm{win}}$ 成锯齿波；式 `(10-16)` 把 $K_c$ 后每轮都按峰值 $(W_{\mathrm{trig}} - P_0)$ 顶格估，故用 $\le$ 且不含 $W_{\mathrm{win}}$。按 `25,000 → 8,000` 真实锯齿累加（`E10-14`），40 轮精确重送仅 **`527,450` token**（较 `819,000` 省 `35.6%`）。

下表并列对照 `E10-13` 与 `E10-14` 的 7 类计费场景。`gpt-realtime-2.1` 取 $\delta_{\mathrm{in}}=120$、$\delta_{\mathrm{out}}=240$、$\Delta_{\mathrm{hist}}=360$；`gemini-3.8/4-live / Nova 2.5` 取 `$3/$12` 与 $\Delta_{\mathrm{hist}}=1{,}050$：

| 计费场景（每轮 30 s 标准通话） | 历史重送音频 token | 单分钟全栈成本 | 相对基准变化 |
|---|---:|---:|---|
| **① `gpt-realtime-2.1` 5 分 10 轮・缓存命中（$\xi=0$）** | `16,200`（`$0.00648`） | **`$0.0431/min`** | 10 轮基准（新增音 `$0.192` + 文 `$0.0172`） |
| **② `gpt-realtime-2.1` 5 分 10 轮・动态时间戳失效（$\xi=1$）** | `16,200`（`$0.5184`） | **`$0.1520/min`** | 历史暴涨 `80×`，总价飙升 **`3.52×`** |
| **③ `gpt-realtime-2.1` 5 分切碎 25 轮・缓存失效** | `43,200` | **`$0.3368/min`** | 达 10 轮命中基准 **`7.81×`** |
| **④ `gemini-3.8/4-live` / `Nova 2.5` 5 分 10 轮・无缓存** | `47,250` | **`$0.0423/min`** | 短会话尚处低价区 |
| **⑤ `gemini-3.8/4-live` / `Nova 2.5` 20 分 40 轮・未压缩** | `819,000` | **`$0.1368/min`** | 二次方爬坡超基准 `3.23×` |
| **⑥ 同上 40 轮・开启 `25,000 → 8,000` 滑窗削顶** | **`527,450`**（锯齿实值） | **`$0.0930/min`** | 相对未压缩直省 **`31.98%`** |
| **⑦ `gemini-live-1`（`2026-12-16`）40 轮・95% 隐式缓存** | 历史重算削减 `95%` | **`~$0.020/min`** | 从根源消除二次方爬坡 |

> **失效边界**：式 `(10-16)` 的滑窗削顶会丢弃早期原始音频 token；若业务需要追忆 20 分钟前的语气细节，须搭配 §10.5 的结构化异步摘要记忆。线上核算缓存命中率应直接读取 `response.done` 中的 `response.usage`，在 `input_tokens > 0` 且两字段均存在时计算 `input_token_details.cached_tokens / input_tokens`。

![图52 三轨计费演化曲线（无缓存 O(K²) 警示虚线、95% 隐式缓存近线性实线与按秒平价水平线）及 2026-12 单位成本速查](../figures/fig52_ch10_quadratic_billing_curves.png)

**三问读懂图 52**：

- **口径映射说明（先对齐图例与正文）**：**图 52(a) 采用对数纵轴拉开低价主力区，图例中的“A类（无缓存警示）/ B类（Token 缓存）/ C类（按秒线性）”细拆商业 API 内部三代计费形态，合起来对应正文 §10.4.2 的“轨一 Token 制 + 轨二按秒制”，而“轨三自建 GPU 摊销”单独展开于 §10.4.3 图 53**（滑窗削顶锯齿面积对照已放在上方图 10-SVG(b)）。
- **左栏 `(a)` 7 条曲线如何区分三代演化？** 无缓存警示线中，红虚线 `OpenAI 失缓 O(K²)` 在 40 轮突破 `$0.50/min`，灰点线为旧版无缓存 Gemini（每轮固定 30 秒时 $K(K-1)$ 除以时长呈斜直线）；缓存实线中，深绿 `gemini-live-1` 凭 95% 隐式缓存压平斜率（10 轮 `$0.0141/min` → 40 轮 `$0.0187/min`；注：上方汇总表与 `E10-14` 仅对历史音频应用 95% 缓存，保守得 `$0.0201/min`，图 52 同步对系统提示命中缓存故略低），金实线为 `gpt-realtime-2.1` 命中；最上侧三条水平线为按秒平价的 `gemini-live-duplex-1` 音视（`$0.105/min`）/ 音频（`$0.090/min`）与 `gpt-live-1.2` 音视（`$0.070/min`）。
- **右栏 `(b)` 的 7 行水平区间条与圆点怎么读？** 区间条标出 10–40 轮或纯音频/音视范围：`gemini-live-1`（`$0.014–$0.019/min`）、经济 WebRTC（`$0.016–$0.020/min`）、`gpt-live-1.1/1.2`（`$0.050–$0.070/min`）与 `gemini-live-duplex-1`（`$0.090–$0.105/min`）；圆点标记固定按秒价或 `E10-13` 10 轮基准点：`Meta Muse $0.0200/min` 与 `gpt-realtime-2.1` 命中 `$0.0431/min` vs 失缓 `$0.1520/min`。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1" data-sim-title="Lab 4 互动微模拟器：Voice Agent 三轨成本计算器与双 H100 盈亏平衡">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 4 三轨成本计算器与双 H100 保底地板实验室（滚至第 04 板块）
      <span class="sim-embed-sub">拖动月通话量 M、对话轮数 K 与缓存命中状态，实时对比 Token 制、按秒制与双 H100 HA 自建单价拐点</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 4 成本计算器两条动手剧本**：
>
> - **剧本 ①（`1 FPS` 视频叠加税）**：展开并滚至第 04 板块，先将轮数调至 `10` 轮观察纯音频单价，再对照叠加 `1 FPS` 视频流（`gemini-live-1` 约 `+$0.015/min`，无缓存旧形态 `+$0.0231/min`），直观验证视觉帧为何是长会话账单增量大头。
> - **剧本 ②（双 H100 保底地板）**：将月通话量 $M$ 从 `50k min/mo` 拖向 `1,200k min/mo`，观察 `50k` 时双卡热备底费 `$5,110/mo` 把单价顶到 `$0.1022/min` 以上，直到跨过 `347k / 610k / 1,119k min/mo` 才依次击穿三档商业线。

<a name="sec-10-4-3"></a>

### 10.4.3 轨道三：自建 GPU HBM 带宽天花板、双口径盈亏平衡与恒亏边界

判断何时从商业 API 迁回自建 GPU 集群，只拿显卡小时价除以纸面最大并发会得出严重偏乐观的误判。真实自建必须同时过两道硬门槛：**流式解码显存带宽（HBM）并发天花板**与**昼夜峰谷加双卡高可用（HA）及运维固定费摊销**。

> **前置直觉盒：HBM 显存带宽 Roofline 直觉**
>
> 自回归推理分两种物理状态：**Prefill** 并行处理整段提示，受限于张量核心峰值算力（算力受限）；流式语音**解码（Decode）**每步只推进一帧，却必须把整套权重与活跃 KV 缓存从 HBM 完整搬入计算单元，乘加极少而搬运极重（**显存带宽受限**）。因此单步时间下限由搬运字节量除以有效带宽决定，并发规模满足 $C_{\max} \propto B_{\mathrm{HBM}} / M_{\mathrm{active}}$，其中 $M_{\mathrm{active}}$ 为单步前向实际搬运的活跃权重字节数（`GB`）——FP8 量化减半权重字节数与空闲监听批处理，比单纯堆峰值 TFLOPS 更能抬高单卡路数（完整 Roofline 推导见[第 14 章 §14.1](14_streaming-serving-edge.md#sec-14-1)）。

以单张 NVIDIA H100 80 GiB SXM 为例：峰值 HBM3 带宽 $B_{\mathrm{HBM}} = 3.35\ \mathrm{TB/s}$，有效带宽利用率 $\eta_{\mathrm{bw}} \approx 0.65$，云端按需租金 $C_{\mathrm{GPU}} \approx \$3.50/\mathrm{hr}$。

#### 核心式 8：HBM 读权重墙、双口径自建盈亏平衡点与恒亏边界（`E10-15`）

单步读取模型权重 $W_{\mathrm{model}}$ 的物理时间下限为：

$$
t_{\mathrm{read}} = \frac{W_{\mathrm{model}}}{\eta_{\mathrm{bw}}\, B_{\mathrm{HBM}}} \tag{10-17}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $W_{\mathrm{model}}$ | 输入 | 单步解码须从 HBM 搬运的模型权重字节量 | 十进制 `GB`（与 `TB/s` 配套；标注对应二进制 `GiB`） |
| $B_{\mathrm{HBM}}$ | 输入 | 单张 GPU 峰值显存带宽 | `TB/s`（H100 SXM 为 `3.35 TB/s`） |
| $\eta_{\mathrm{bw}}$ | 调控 / 状态 | 实际访存有效带宽利用率 | $(0, 1]$，生产典型 `0.65` |
| $t_{\mathrm{read}}$ | 目标 | 单步读取整套权重的不可压缩时间下限 | `ms`；并发上限 $C_{\max} \propto B_{\mathrm{HBM}}/M_{\mathrm{active}}$，$M_{\mathrm{active}}$ 为单步前向活跃权重字节数（`GB`） |

计入真实话务 **3:1～5:1 昼夜峰谷**（全天候有效利用率 $U_{\mathrm{eff}} \approx 0.35$）、跨区热备双卡保底 $H_{\mathrm{HA}} = 730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}$ 与全职基础设施运维月费 $F_{\mathrm{ops}}$（典型 `$15,000/mo`），月调用量 $M$ 分钟下的自建单分钟总价与盈亏平衡月量 $M^*$ 为：

$$
\begin{aligned}
c_{\mathrm{self}}(M) &= \max\!\left(\frac{C_{\mathrm{GPU}}}{60\, K_{\max}(\mathrm{SLA})\, U_{\mathrm{eff}}},\; \frac{730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}}{M}\right) + c_{\mathrm{trans}} + \frac{F_{\mathrm{ops}}}{M}, \\
M^* &= \max\!\left(\frac{F_{\mathrm{ops}}}{c_{\mathrm{API}}-c_{\mathrm{comp}}-c_{\mathrm{trans}}},\; \frac{F_{\mathrm{ops}}+H_{\mathrm{HA}}}{c_{\mathrm{API}}-c_{\mathrm{trans}}}\right),\qquad c_{\mathrm{API}}>c_{\mathrm{comp}}+c_{\mathrm{trans}}.
\end{aligned} \tag{10-18}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $C_{\mathrm{GPU}},\; N_{\mathrm{HA}}$ | 输入 | 单卡每小时租金与高可用热备卡数 | `$/hr`（如 `$3.50`）、正整数（双卡口径取 `2`） |
| $730$ | 常数 | 全年折算月均小时数（构成 $H_{\mathrm{HA}} = 730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}$） | `730 hr/mo` |
| $M$ | 输入 | 月通话总分钟数 | `min/mo`，$M > 0$ |
| $K_{\max}(\mathrm{SLA}),\; U_{\mathrm{eff}}$ | 结构 / 状态 | 满足延迟 SLA 的单卡最大并发流数与全天有效利用率 | 路数（FP16 `4.5` vs FP8 `42`）、`0.35` |
| $c_{\mathrm{comp}},\; c_{\mathrm{trans}},\; c_{\mathrm{API}}$ | 状态 / 输入 | 按量纯算力单价、通道传输费与对标商业 API 单价 | `$/min` |
| $H_{\mathrm{HA}},\; F_{\mathrm{ops}}$ | 输入 | 双卡高可用保底月硬件费与运维人力固定月费 | `$/mo`（`$5,110` 与 `$15,000`） |
| $c_{\mathrm{self}}(M),\; M^*$ | 目标 | 月量 $M$ 下的自建单分钟总价与自建回本最小月通话量 | `$/min`、`min/mo` |

**3 行初等不等式推导：为何第二支分母里没有 `- c_comp`？** 自建回本条件是 $c_{\mathrm{self}}(M) \le c_{\mathrm{API}}$。因为 $\max(A, B) \le C$ 等价于 $A \le C$ 与 $B \le C$ 同时成立，将式 `(10-18)` 第一行里按量算力 $c_{\mathrm{comp}} = C_{\mathrm{GPU}}/(60 K_{\max} U_{\mathrm{eff}})$ 与双卡保底 $H_{\mathrm{HA}}/M$ 两支分别解出 $M$：

$$
\begin{aligned}
\text{Branch 1 (variable compute):}\quad c_{\mathrm{comp}} + c_{\mathrm{trans}} + \frac{F_{\mathrm{ops}}}{M} \le c_{\mathrm{API}} &\iff M \ge \frac{F_{\mathrm{ops}}}{c_{\mathrm{API}} - c_{\mathrm{comp}} - c_{\mathrm{trans}}}, \\
\text{Branch 2 (dual-GPU HA floor):}\quad \frac{H_{\mathrm{HA}}}{M} + c_{\mathrm{trans}} + \frac{F_{\mathrm{ops}}}{M} \le c_{\mathrm{API}} &\iff M \ge \frac{F_{\mathrm{ops}} + H_{\mathrm{HA}}}{c_{\mathrm{API}} - c_{\mathrm{trans}}}, \\
\text{Both satisfied:}\quad M^* &= \max\!\left(\frac{F_{\mathrm{ops}}}{c_{\mathrm{API}} - c_{\mathrm{comp}} - c_{\mathrm{trans}}},\; \frac{F_{\mathrm{ops}} + H_{\mathrm{HA}}}{c_{\mathrm{API}} - c_{\mathrm{trans}}}\right).
\end{aligned}
$$

其中 `Branch 1` 对应按量纯算力主导，`Branch 2` 对应双卡保底主导，$c_{\mathrm{comp}}$ 为按量纯算力单价，$H_{\mathrm{HA}}$ 为双卡包月硬件底费，$F_{\mathrm{ops}}$ 为运维月费。直觉非常清楚：当月通话量偏低、连 2 张常驻热备 H100 都喂不饱时，算力支出已被双卡包月费 $H_{\mathrm{HA}}$ 全部买断——在这个区间内多接一通电话**不再多花一分钱算力费**（只多花一点传输费 $c_{\mathrm{trans}}$），而 $H_{\mathrm{HA}}$ 已移入分子摊销，因此每分钟边际毛利就是 $c_{\mathrm{API}} - c_{\mathrm{trans}}$，不用再扣一遍 $c_{\mathrm{comp}}$。

**式 `(10-18)` 的恒亏边界**：只要对标商业 API 单价不高于自建每分钟边际变动成本，即满足 **$c_{\mathrm{API}} \le c_{\mathrm{comp}} + c_{\mathrm{trans}}$** 时，第一支分母非正，方程**不存在任何有限盈亏平衡点（$M^* = +\infty$）**——无论月通话量扩张到多大，自建每多跑 1 分钟都在扩大净亏损。这正是连续全双工 FP16 的致命陷阱：单卡 H100 跑 PersonaPlex-7B / Moshi-7B 的 FP16 权重占二进制 `13.69 GiB`，按 $1\ \mathrm{GiB} = 1.024^3\ \mathrm{GB}$ 折合十进制 `14.7 GB`（式 `(10-17)` 单步读权重 `6.75 ms`）；因静音期也要每 `80 ms` 搬运主干加 16 步深度码本，安全上限仅 `4～5 路`（取 `4.5` 路）；在 `35%` 利用率下纯算力已达 `3.50 / (60 × 4.5 × 0.35) = 0.0370 USD/min`，加上传输后直接击穿 `0.035 USD/min` 标准档与 `0.020 USD/min` 经济档的恒亏边界，永远无法回本。

反观采用解耦 Thinker/Talker + FP8 量化 + 空闲监听连续批处理的 **`vLLM-Omni`**，单卡并发跃升至 `35～50 路`（取 `42` 路），精确纯算力压低至 `3.50 / (60 × 42 × 0.35) = 0.003968 USD/min`（约 **`0.0040 USD/min`**）。全栈变动成本锚定 `0.006 USD/min` 后，扣除精确纯算力便算出透明传输预留 **$c_{\mathrm{trans}} = 0.006 - 0.003968 = 0.002032\ \mathrm{USD/min}$**（约 `0.00203 USD/min`）。此时双卡保底交越量 $M_{\mathrm{HA}} = 5{,}110 / 0.003968 \approx 1{,}287{,}720\ \mathrm{min/mo}$，低于此量的三档回本点均受第二支双卡保底主导。下表并列交代 `2026-12-25` 真源中的两套盈亏平衡口径（`F_ops = 15,000 USD/mo`）：

| 对标商业 API 档位 | **主口径 `dual_h100_ha_floor`**（计入 `$5,110/mo` 双卡保底） | **无冗余口径 `h_ha_0`**（$H_{\mathrm{HA}} = 0$，常驻硬件由他项分摊） | 对应全天均值 / 高峰（3.5×）并发（主口径） |
|---|---:|---:|---|
| **旗舰实时档（`$0.060/min`）** | **`346,915 min/mo`** | **`278k`（`277,778`）`min/mo`** | `7.9` 路均值 / `~28` 路高峰 |
| **标准级联或中档 S2S（`$0.035/min`）** | **`609,981 min/mo`** | **`517k`（`517,241`）`min/mo`** | `13.9` 路均值 / `~49` 路高峰 |
| **经济 WebRTC 或低价 S2S（`$0.020/min`）** | **`1,119,197 min/mo`** | **`1,071k`（`1,071,429`）`min/mo`** | `25.6` 路均值 / `~89` 路高峰 |

> **30 秒代入验算**（`E10-15`）：① 权重换算 `13.69 GiB × 1.024³ ≈ 14.7 GB`，代入式 `(10-17)` 得 `14.7 GB / (3.35 × 1000 GB/s × 0.65) × 1000 = 6.75 ms`（先将 `TB/s` 换 `GB/s`，再将秒换毫秒）；② 5 万分钟/月初创团队仅 2 张热备 H100（`5,110 USD/mo`）硬件底价就达 **`0.1022 USD/min`**，远贵于商业 API；③ 标准档 `0.035 USD/min` 在主口径下以 `20,110 USD` 除以 `0.032968 USD/min` 向上取整得 **`609,981 min/mo`**，在 `h_ha_0` 口径下以 `15,000 USD` 除以 `0.029 USD/min` 得 **`517,241 min/mo`**（约 `517k`）。

> **失效边界与非经济前提**：金融、医疗与政务机构在月量低于 `34.7 万分钟` 时仍选择自建，驱动力是合规不出境（HIPAA / PCI-DSS）、垂直声学微调或规避云端 API 限流与静默退市，而非财务省钱。

![图53 自建 H100 FP16 与解耦 FP8 vLLM-Omni 随月分钟数演化的盈亏平衡曲线](../figures/fig53_ch10_selfhost_breakeven_scale.png)

**三问读懂图 53**：

- **左栏 `(a)` 三个交点怎么读？** 计入 `$5,110/mo` 双卡保底与 `$15,000/mo` 运维后，FP8 曲线在 `34.7 万 / 61.0 万 / 111.9 万` 分钟依次击穿三档商业 API，而 FP16 曲线落入恒亏区永不与标准/经济档相交。
- **右栏 `(b)` 双轴柱图证明什么？** 单卡并发从 FP16 `4.5 路` $\to$ INT8 KV `12 路` $\to$ FP8 解耦 `42 路`（上限 `50 路`），并发提速约 `10×` 直接把纯算力打成一折；柱顶纯算力边际单价精确对齐式 `(10-17)` 算得的 `0.0370 / 0.0139 / 0.0040 / 0.0033 USD/min`（左栏对应标注 FP16 恒亏下限 `≥0.037 USD/min`）。
- **什么时候该看 `h_ha_0` 口径？** 仅当企业已有跨业务复用 GPU 池承担双卡常驻冗余时，门槛才下探至 `278k / 517k / 1,071k min/mo`。

---

<a name="sec-10-5"></a>

## 10.5 `[★★ 进阶选读]` `<100 ms` 持久化记忆、4 层自动化 QA 与双声道取证

前四节梳理完单通电话的速度、稳定与账本。要把语音智能体升级为记住回头客习惯、发版零回退、线上投诉可精确归因的企业级服务，须补齐两块高阶工程拼图：把记忆检索移出关键路径控制在 `<100 ms` 内（起呼预热、边缘 KV 偏好槽、异步事后抽提与部分 STT 投机预取），以及用 **4 层自动化语音 QA 金字塔 + 边缘双声道立体声独立裁判** 取代脆弱的纯文本单测——*Mind the Gap!*（Li 等人，2025，`arXiv:2502.15919`）对 484 位参与者的 7,500 次交互实证表明，20 项静态基准对交互偏好的预测力有限，轮次交接与抢话质量必须走真实声学回放验收。

![图121 Voice Agent 4 层自动化语音 QA 金字塔与双声道取证反馈回路](../figures/fig121_concept_voice_agent_4tier_qa.png)

**三问读懂图 121**：

- **左栏 `(a)` 四层金字塔怎么控成本？** 底层 `Tier 1` PR 文本单测与 `Tier 2` 本地合成音频 CI 均零 API 费，`Tier 3` 对抗来电仿真仅在发版前压测，`Tier 4` 聚焦线上边缘取证。
- **右栏 `(b)` 为何非录双声道不可？** 用户麦（`Ch0`）与扬声器实播（`Ch1`）同钟录制，直接抓出服务端 OTel 看不见的客户端缓冲盲区，并按 $s_m^{\mathrm{var}}$ 锁定拖垮 `P95` 的元凶模块。
- **底部绿箭头形成什么反馈回路？** 线上异常双声道切片脱敏后直接固化为 `Tier 1 / Tier 2` 回归夹具，杜绝同类事故复发。

<details data-pdf-mode="open-compact"><summary>进阶实务：&lt;100 ms 持久化记忆、Voice RAG 与声纹合规红线（式 10-19）</summary>

#### 1. 三类持久化记忆框架计时边界

| 持久化记忆框架 | 核心机制 | 上线前应分开计时的环节 | 语音场景调度方式 |
|---|---|---|---|
| **Mem0** | 向量检索 + 可选实体关系图 | 本地查找、重排与跨区网络往返 | 异步更新，同地域读与投机预取 |
| **Zep / Graphiti**（`arXiv:2501.13956`） | 时态知识图谱记录事实有效区间 | 区分论文表 2 完整问答耗时与纯图检索 `P95` | 呼叫建立期预热，轮中另测预取命中 |
| **Letta**（原 MemGPT，`arXiv:2310.08560`） | 操作系统分层记忆按需调页 | 工具往返、模型恢复生成与每轮调用次数 | 预热常用槽位，确需归档证据时检索 |

#### 2. 四步压缩同步等待与部分 STT 投机预取（`E10-16`）

围绕 `155 ms` 假设图检索耗时，将同步阻塞压入 `100 ms` 内依靠四步协同：① **起呼期预热**（趁 `500～1,500 ms` 振铃或 ICE 握手加载用户画像与未结工单作只读前缀）；② **边缘 KV 偏好槽**（`<5 ms` 读语速、语种与 VIP 标志）；③ **异步事后抽提**（`1～4 s` LLM 事实入库走队列零阻塞）；④ **部分 STT 投机预取**：在流式 ASR 吐出稳定前半句时提前 $T_{\mathrm{lead}}$ 并行检索，命中后仅花本地内存直读 $L_{\mathrm{ram}} \approx 1\ \mathrm{ms}$：

$$
\mathbb{E}\!\left[L_{\mathrm{mem,eff}}\right] = p_{\mathrm{hit}}\,\max\!\left(L_{\mathrm{ram}},\; L_{\mathrm{query}} - T_{\mathrm{lead}}\right) + (1 - p_{\mathrm{hit}})\, L_{\mathrm{query}} \tag{10-19}
$$

式中 $L_{\mathrm{mem,eff}}$ 为有效同步记忆等待时长（`ms`），$p_{\mathrm{hit}} \in [0, 1]$ 为投机预取命中率，$L_{\mathrm{query}}$ 为完整图检索耗时（`ms`），$T_{\mathrm{lead}}$ 为相对句尾的预取提前量（`ms`），$L_{\mathrm{ram}}$ 为命中后的本地内存直读耗时（`ms`）。白话读法很直接：预取命中（概率 $p_{\mathrm{hit}}$）时，提前量 $T_{\mathrm{lead}}$ 帮系统吞掉大部分检索耗时、最低只花本地内存直读 $L_{\mathrm{ram}} = 1\ \mathrm{ms}$；没命中（概率 $1 - p_{\mathrm{hit}}$）就老老实实等完整个 $L_{\mathrm{query}}$，两项加权得到期望同步等待。

定时长下取 $L_{\mathrm{query}} = 155\ \mathrm{ms}, T_{\mathrm{lead}} = 450\ \mathrm{ms}, L_{\mathrm{ram}} = 1\ \mathrm{ms}$：命中率 `50%` 与 `85%` 期望等待依次压至 **`78.0 ms`** 与 **`24.1 ms`**；若查询时长服从 $\sigma_{\ln} = 0.25$ 对数正态分布，`E10-16` 4,000 轮仿真得 `85%` 命中下中位数 `1.0 ms`、均值 `24.2 ms`、`100 ms` 达标率 **`85.95%`**。前沿 **Voice / Audio RAG** 正向两方向深化：双智能体异步预取（`VoiceAgentRAG`，`arXiv:2603.02206`）与免 ASR 音频直检（`SpeechRAG` `arXiv:2412.16500`、`WavRAG` `arXiv:2502.14727`、`Step-Audio 2` `arXiv:2507.16632`）。

#### 3. 声纹生物识别与全球合规红线（完整治理见第 16 章）

用零样本声纹（如 ECAPA-TDNN / TitaNet，积累 `2.5～4.0 s` 语音）识别回头客时，音频即升级为受监管生物识别数据：**伊利诺伊州 BIPA §15** 要求书面告知、书面授权与 3 年内销毁周期（过失 `$1,000` / 故意 `$5,000` 私人诉权）；**欧盟 GDPR 第 9 / 17 条** 要求明示同意并支持级联硬删衍生向量；**欧盟 AI Act 第 5 条**（`2025-02-02` 生效）禁止在职场与教育场景推断情绪，**第 50 条**（`2026-08-02` 生效、存量宽限至 `2026-12-02`）强制明示 AI 身份并嵌入合成语音水印。多模态视听同步、Voice-to-GUI 与具身 Audio-VLA 另见第 19 章。

</details>

<details data-pdf-mode="open-compact"><summary>进阶实务：4 层自动化语音 QA 金字塔、OTel Span 与双声道立体声取证（式 10-20、10-21）</summary>

#### 1. 4 层自动化语音 QA 金字塔与回馈词/打断混淆分离（`E10-17`）

| 测试层级 | 执行频率 | 仿真保真度与检出范围 | 2025～2026 代表工具链 |
|---|---|---|---|
| **Tier 1：轮次与工具单测** | 每次提交（`<30 s`） | 纯文本无头会话；测工具参数与状态跳转，无法验声学 | LiveKit `pytest`/`Vitest`、Pipecat 帧单测 |
| **Tier 2：本地音频 CI** | 每日构建 | 本地零费 **Kokoro TTS + Moonshine/Whisper STT** 跑通真音频打断 | Pipecat Evals Audio、[`replay-duplex.md`](../docs/replay-duplex.md) |
| **Tier 3：对抗来电仿真** | 发版前 / 夜间压测 | 完整 WebRTC/SIP 叠加 `5～15 dB` 噪声、多口音、`1%～5%` 丢包与 G.711 | Hamming AI、Cekura、Coval、Vapi 仿真 |
| **Tier 4：线上双声道回放** | 持续监控 | 真实双声道故障音频 + 模拟工具回包固化为永久回归集 | Roark、Cekura、Langfuse、Arize Phoenix |

Tier 3 须把回馈词（150～300 ms “嗯嗯/好的”，要求不中断播音）与真实打断（`>400 ms` 纠正，要求 `<200～300 ms` 停播）分拆计分：

$$
\mathrm{FSR}_{\mathrm{bc}}(\theta_{\mathrm{int}}) = \frac{1}{N_{\mathrm{bc}}}\sum_{i=1}^{N_{\mathrm{bc}}}\mathbb{I}\!\left[s_i^{\mathrm{bc}} \ge \theta_{\mathrm{int}}\right], \qquad \mathrm{TPR}_{\mathrm{bi}}(\theta_{\mathrm{int}}) = \frac{1}{N_{\mathrm{bi}}}\sum_{j=1}^{N_{\mathrm{bi}}}\mathbb{I}\!\left[s_j^{\mathrm{bi}} \ge \theta_{\mathrm{int}}\right] \tag{10-20}
$$

式中 $\theta_{\mathrm{int}}$ 为打断判定阈值，$N_{\mathrm{bc}}, N_{\mathrm{bi}}$ 分别为回馈词与真打断样本数，$s_i^{\mathrm{bc}}, s_j^{\mathrm{bi}}$ 为对应打断模型打分，$\mathbb{I}[\cdot]$ 为示性函数，$\mathrm{FSR}_{\mathrm{bc}}$ 与 $\mathrm{TPR}_{\mathrm{bi}}$ 分别为回馈词误停率与真打断召回率。

在 `E10-17` 中，4 层覆盖率依次升至 `25.0% → 50.0% → 75.0% → 100.0%`；阈值 `0.55` 将回馈词误停率压至 **`5.0%`** 并维持 **`96.5%`** 真打断召回（激进 `0.35` 致 `45.0%` 误停，迟钝 `0.80` 致 `60.0%` 漏检）。

#### 2. 分层 OTel 追踪与边缘双声道立体声独立裁判（`E10-18`）

```text
voice_session (codec=opus, room=flight_9021)
 └─ conversation_turn #1 (v2v_otel=450 ms, s_var_top=llm:48%)
     ├─ vad.end_of_speech        [0–90 ms]
     ├─ stt.final                [90–185 ms]  "帮我把明天航班改签到上午十点"
     ├─ memory.prefetch_lookup   [185–186 ms] speculative_hit=true (1 ms!)
     ├─ llm.generate             [186–340 ms] cached_tokens=4200, tool=search_flight
     └─ tts.synthesize           [340–450 ms] chars_gen=110, chars_played=34 (waste=223%)
```

服务端 OTel 无法得知字节经公网、客户端抖动缓冲与声卡后何时响在用户耳边。边缘桥接层同钟录制双声道真值——左声道 `Ch0`（AEC/NS 后的用户上行）与右声道 `Ch1`（智能体下行实播）——用 `10 ms` 帧移独立能量裁判量出物理真值与服务端盲区：

$$
\begin{aligned}
L_{\mathrm{V2V}}^{\mathrm{true}} &= t_{\mathrm{on}}^{(\mathrm{Ch1},\,1)} - t_{\mathrm{off}}^{(\mathrm{Ch0},\,1)}, \qquad
\Delta_{\mathrm{blind}} = L_{\mathrm{V2V}}^{\mathrm{true}} - L_{\mathrm{V2V}}^{\mathrm{OTel}}, \\
T_{\mathrm{barge}}^{\mathrm{true}} &= t_{\mathrm{off}}^{(\mathrm{Ch1},\,1)} - t_{\mathrm{on}}^{(\mathrm{Ch0},\,2)}, \qquad
T_{\mathrm{ovl}} = \Delta t_{\mathrm{hop}} \sum_{m} \mathbb{I}\!\left[E_m^{(\mathrm{Ch0})} \ge \theta_E \;\land\; E_m^{(\mathrm{Ch1})} \ge \theta_E\right].
\end{aligned} \tag{10-21}
$$

式中 $t_{\mathrm{on}}^{(\mathrm{Ch}, r)}, t_{\mathrm{off}}^{(\mathrm{Ch}, r)}$ 为声道 $\mathrm{Ch} \in \{\mathrm{Ch0}, \mathrm{Ch1}\}$ 第 $r$ 轮发声起止时刻，$L_{\mathrm{V2V}}^{\mathrm{true}}$ 与 $L_{\mathrm{V2V}}^{\mathrm{OTel}}$ 分别为边缘实测与服务端上报 V2V 延迟，$\Delta_{\mathrm{blind}}$ 为隐藏边缘缓冲盲区，$T_{\mathrm{barge}}^{\mathrm{true}}$ 为真实打断停播延迟，$T_{\mathrm{ovl}}$ 为双讲重叠时长，$\Delta t_{\mathrm{hop}}$ 为帧移步长（`10 ms`），$E_m^{(\mathrm{Ch})}$ 为第 $m$ 帧能量，$\theta_E$ 为能量激活门限。

在 `E10-18` 的 3.0 s 双声道标尺波形中逐项代算：左轨用户第 1 轮在 `0.90 s` 停口、右轨智能体 `1.46 s` 起播，量出真实 V2V $L_{\mathrm{V2V}}^{\mathrm{true}} = 1.46 - 0.90 = \mathbf{560.0\ \mathrm{ms}}$，减去服务端 OTel 上报的 `450.0 ms` 立刻钉出 **`110.0 ms`** 隐藏边缘缓冲盲区；随后左轨用户在 `2.10 s` 插话、右轨智能体在 `2.32 s` 彻底收声，得真实打断停播延迟 $T_{\mathrm{barge}}^{\mathrm{true}} = 2.32 - 2.10 = \mathbf{220.0\ \mathrm{ms}}$，且 `[2.10, 2.32] s` 共 `22` 个 `10 ms` 帧双轨齐响，双讲重叠时长同为 $T_{\mathrm{ovl}} = 22 \times 10 = \mathbf{220.0\ \mathrm{ms}}$。

</details>

<a id="omni-mini-7"></a>

> **Omni-Mini 零 GPU 贯通站 7 / 9（Day 10 里程碑 · `played_ms` 幻影上下文回滚 → 直通 HB-07 Stage A）**
> 承接 [站 6](09_full-duplex-dialogue.md#omni-mini-6)，本站实现按客户端已播时间戳裁剪未播“幻影 token”与过期任务代际，并汇入 `HB-07 Stage A` 零 GPU 全流程验证（代码包 `ch12`）。一键核验：`python3 -m codes.chapters.ch12.chapter12_experiments --exercise E10-09`；动手填空补全 `codes/chapters/ch12/student/stubs.py` 中 `todo_e12_01_v2v_latency_budget` 与 `todo_e12_09_played_ms_context_rollback`，跑通 [HB-07 Stage A](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#sec-2-4) 后前往 [第 12 章 · 站 8a](12_multimodal-sft-and-preference.md#omni-mini-8a)。

---

<a name="sec-10-6"></a>

## 10.6 失效边界总表与 18 道零 GPU 练习（E10-01 ～ E10-18）

<a name="sec-10-6-1"></a>

### 10.6.1 全章核心工程机制失效边界总表

| 系统机制 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|---|
| **朴素中位数相加评 SLA** | 仅限近零方差局域网初估 | 串联 8 跳右偏延迟时，中位和 `785 ms` 仍会在 `P95` 冲上 `927.6 ms`、800 ms 达标率跌破 `50%` | 以移位对数正态仿真与边缘双声道 `P95/P99` 验收，削减串联跳数 |
| **WebSocket（TCP）传末公里音频** | 仅限机房内低丢包服务间链路 | 无线末公里 5% 丢包下 TCP RTO 令 `P95` 飙至 `3.10×` 并触发 `61` 次冻结 | 末公里改走 WebRTC（UDP + Opus PLC/DRED），监控防退化 TURN over TCP |
| **PSTN 3.4 kHz 与蓝牙 HFP CVSD** | 仅限窄带普通话音兼容 | 3.4 kHz 砖墙令 `4～8 kHz` 擦音留存归零，拼读误识激增且情绪失明 | 用电话域 ASR、强制复核与 RFC 4733 DTMF；支持时协商 G.722/Opus/LC3-SWB |
| **WebAudio 直连 `destination`** | 仅限戴耳机且无外放回声 | 触发 Chromium Bug 687574 切断 AEC 参考，免提播音超 `50%` 帧自打断 | 走原生 WebRTC 音轨，或经 `MediaStreamAudioDestinationNode` 接未静音 `<audio>` |
| **无播放同步回滚的流式管线** | 仅限无打断半双工对讲 | `RTF = 0.15` 预缓冲致中途打断残留 `75%` 幻影词，诱发已告知确认码错觉 | 实施 `audio_end_ms` 截断或 Twilio `clear` + 冻结 `mark` 前缀 |
| **无代际围栏的异步慢工具** | 仅限串行阻塞单轮问答 | 用户改口或取消后旧查单迟到越权播报造成串台双讲 | 引入 `TaskLedger` 代际围栏（式 `(10-2)`）与不可逆写操作权限闸门 |
| **Token 制前缀失配或无压缩长会话** | 仅限极短单轮对话 | 前缀变动致 `gpt-realtime-2.1` 10 轮成本暴涨 `3.52×`；无缓存 40 轮飙至 `$0.1368/min` | 保持公共前缀稳定、迁移 `gemini-live-1`（95% 隐式缓存）或按秒全双工/开滑窗 |
| **低于门槛盲目自建 FP16 全双工** | 仅限强合规不出境等非财务诉求 | H100 FP16 仅扛 `4.5` 路（`$0.037/min` 落入恒亏区）；5 万分/月双卡底价 `$0.102/min` | 先用商业 API 验证需求，跨过 `347k～1.119M min/mo` 后用 FP8 `vLLM-Omni` 自建 |

<a name="sec-10-6-2"></a>

### 10.6.2 18 道零 GPU 练习（E10-01 ～ E10-18）

全部 18 道练习均由纯 NumPy 零 GPU 实现（[`latency_simulator.py`](../codes/chapters/ch12/core/latency_simulator.py)、[`turn_rollback_memory.py`](../codes/chapters/ch12/core/turn_rollback_memory.py)），在仓库根目录推荐优先通过统一语义入口 `omni_lab.py` 按现行题号单题追踪运行（或在 `0.5 s` 内复现全量数值并校验 6 段 WAV 字节一致）：

```bash
# 主推：按现行题号单题运行并打印分步追踪（自动映射至 ch12 代码包）
.venv/bin/python scripts/omni_lab.py run E10-09 --trace
# 全章 18 题一键汇总与 6 段失真试听校验
.venv/bin/python scripts/omni_lab.py run ch10
.venv/bin/python -m codes.chapters.ch12.chapter12_experiments
.venv/bin/python -m codes.chapters.ch12.examples.generate_ch12_audio --check
```

正文保留 5 道核心生产练习（延迟长尾、幻影回滚与三轨成本/盈亏平衡），其余 13 道分阶练习折叠在下方拓展抽屉中。

| 四阶学习路线 | 题号范围 | 核心训练目标 |
|---|---|---|
| **第一阶 · 热身直觉** | `E10-01`、`E10-03`、`E10-06`、`E10-12` | 三大架构延迟地板、投机切分收益、3.4 kHz 砖墙与级联小票占比 |
| **第二阶 · 传输与前端推导** | `E10-02`、`E10-04`、`E10-05`、`E10-07`、`E10-08` | 右偏尾部放大、WebRTC vs TCP HoL、因果 PLC、$\mu$-law 压扩与 NLMS AEC |
| **第三阶 · 回滚与三轨算账** | `E10-09`、`E10-10`、`E10-13`～`E10-15` | 毫秒级幻影回滚、异步工具调度、三代全双工拐点与 H100 双口径回本 |
| **第四阶 ★ · 双脑与 QA 取证** | `E10-11`、`E10-16`～`E10-18` | Gander `TaskLedger` 围栏、百毫秒投机记忆、4 层语音 QA 与双声道取证 |

<a id="e10-02"></a>

#### E10-02：`[T2 推导 · 纸笔+零 GPU 仿真]` V2V 关键路径的右偏尾部放大与 SLA 达标率

**题目**（纸笔 + 零 GPU 仿真）：8 跳典型级联的 $(f_i, m_i, \sigma_i)$ 依次为 $(20,10,0.25)$、$(20,20,0.30)$、$(90,70,0.35)$、$(60,75,0.35)$、$(90,100,0.40)$、$(25,30,0.30)$、$(60,60,0.35)$、$(30,25,0.30)$（单位 `ms`）。按式 `(10-3)`～`(10-5)` 核算解析期望总延迟与至少一跳撞尾概率，运行 `.venv/bin/python scripts/omni_lab.py run E10-02 --trace` 对比典型级联、7 跳优化级联与 4 跳原生 S2S 的 `P50 / P95 / P99` 及 SLA 达标率。

> **做前直觉预判**：8 跳串联时单轮撞尾概率已达三分之一，即使中位数和不足 `800 ms`，端到端 `P95` 仍应冲上 `900 ms+`、让 `800 ms` 达标率跌破半数。

<details><summary>提示与参考解答</summary>

1. **解析期望与撞尾概率**：逐跳算 $f_i + m_i \exp(\sigma_i^2/2)$ 求和得 $\mathbb{E}[L_{\mathrm{V2V}}] = \mathbf{810.0\ \mathrm{ms}}$（高于中位和 `785.0 ms` 达 `25.0 ms`，吻合仿真均值 `809.5 ms`）；单跳 5% 尾部下 8 跳撞尾概率 $1 - 0.95^8 = \mathbf{33.66\%}$，4 跳原生 S2S 降至 `18.55%`。
2. **三架构分位结果**：典型级联 `P50 = 802.8 ms`、**`P95 = 927.6 ms`**（中位和 `1.182×`）、`P99 = 995.8 ms`，`<= 800 ms` 达标率仅 **`48.25%`**；7 跳优化级联 `P95 = 421.4 ms`；4 跳原生 S2S `P50 = 297.8 ms`、`P95 = 343.9 ms`，`<= 500 ms` 达标率 **`100.0%`**。

</details>

<a id="e10-09"></a>

#### E10-09：`[T3 算账 · 纸笔手算]` 快于实时合成引发的幻影上下文与毫秒级打断回滚

**题目**（纸笔手算）：24 词确认语总计 `110` 非空字符（前 6 词 `34` 字符），匀速每词 `333.3 ms`，每 4 词打一枚 Twilio `mark`，$\mathrm{RTF} = 0.15$。用户在实播 $2{,}150.0\ \mathrm{ms}$ 时打断，冻结游标与确认标记。按式 `(10-10)`～`(10-11)` 求总时长、合成挂钟时间、未播缓冲、朴素幻影词比例、两种回滚留存词数及单轮 TTS 浪费比（复现命令：`.venv/bin/python scripts/omni_lab.py run E10-09 --trace`）。

> **做前直觉预判**：8 秒播报 `1.2 s` 就全算完，在 `2.15 s` 打断时未听部分超七成；按箱签收比逐词截断更保守，留存词数应少 `2` 词、预合成字符浪费应超 `200%`。

<details><summary>提示与参考解答</summary>

全句总长 `7,999.2 ms`，合成仅花 `1,199.9 ms`，打断时缓冲滞留 `5,849.2 ms`。按 $\theta_{\mathrm{cov}} = 50\%$，第 6 词止于 `1,999.8 ms` 保留、第 7 词仅播 `45.1% < 50%` 裁除，留存 **`6` 词**（不截断遗留 `18/24 = 75.0%` 幻影词）；按 Twilio `mark`，仅 `m0`（第 1～4 词）于 `1,333.2 ms` 已回执，保守留存 **`4` 词**；单轮字符浪费比 $(110 - 34)/34 = \mathbf{223.53\%}$。

</details>

<a id="e10-13"></a>

#### E10-13：`[T3 算账 · 纸笔+脚本复核]` 原生 S2S 二次方上下文计费、缓存失效暴涨与双层分计对照

**题目**（纸笔手算 + 脚本复核）：以 `gpt-realtime-2.1` 挂牌价（音频入/缓存/出 `$32 / $0.40 / $64` 每百万 token，文本 `$4 / $0.40 / $24`，系统提示 `1,000` token）按式 `(10-14)`～`(10-15)` 核算 5 分钟标准通话（累计新增音频入 `1,200`、出 `2,400` token，每轮文本输出 `40` token）：① 10 轮缓存命中与前缀失效的单分钟成本及倍率；② 同总音频切碎为 25 轮且失效时的单分钟成本；③ 对比 `mini` 档命中（`$10 / $0.30 / $20`）与 `gpt-live-1.1 / 1.2` 双层分计（纯音频前端 `$0.050/min` + 后端缓存 `$0.008/min`，音视频前端 `$0.070/min`）。复现命令：`.venv/bin/python scripts/omni_lab.py run E10-13 --trace`。

> **做前直觉预判**：未缓存音频单价是缓存价的 `80×`（`$32` vs `$0.40`），只要系统提示里夹入动态时间戳击穿前缀缓存，单分钟账单应立刻暴涨 3 倍以上。

<details><summary>提示与参考解答</summary>

1. **10 轮命中 vs 失效**：重送历史音频 `16,200` token。命中总价 `$0.21568`（**`$0.0431/min`**）；失效总价 `$0.7600`（**`$0.1520/min`**，暴涨 **`3.52×`**）。
2. **25 轮切碎失效**：重送历史 `300 × 144 = 43,200` token，总价 `$1.6840`（**`$0.3368/min`**，为 10 轮命中 `7.81×`）。
3. **经济档与按秒双层线**：`mini` 命中 **`$0.0134/min`**；`gpt-live-1.1 / 1.2` 纯音频全栈 **`$0.0580/min`**（`gpt-live-1.2` 音视频全栈约 `$0.0780/min`）。脚本 10 分钟 20 轮对照中（初始提示 `1,500`、每轮输出 `150`），`gemini-4-live` 为 `$0.0540/min`，`gpt-live` 后端缓存命中 `$0.0563/min`、未缓存 `$0.0755/min`。

</details>

<a id="e10-14"></a>

#### E10-14：`[T3 算账 · 纸笔+零 GPU 仿真]` 三代全双工计费拐点审计——无缓存滑窗、95% 隐式缓存与按秒包干

**题目**（纸笔 + 零 GPU 仿真）：

- ① 复核早期无缓存 S2S（`gemini-3.8-live` / `gemini-4-live` / `Nova 2.5 Sonic`，音频 `$3/$12`、文本 `$0.75/$4.50`）在标准每轮 30 秒负载下的单分钟成本——每轮新增 `750` 音频入、`300` 音频出、`80` 文本出，系统提示 `1,000` token，分别核算 10 轮、40 轮未压缩、40 轮 `25,000 → 8,000` 滑窗压缩（式 `(10-16)`）及 10 轮叠加 `1 FPS` 低清视频（`70 tok/frame`、`$1.00/1M`）；
- ② 结合 `2026-12-25` 真源，定量对比 `gemini-live-1` 95% 隐式缓存与按秒线性计费（`Meta Muse $0.02/min`、`gpt-live-1.2 $0.05/$0.07/min`、`Grok Voice 3.0 $0.08/min`、`gemini-live-duplex-1 $0.09/$0.105/min`），求出无缓存形态何时反超 `$0.058/min`（`gpt-live-1.2` 纯音频全栈）与 `$0.09/min`（`gemini-live-duplex-1`）。复现命令：`.venv/bin/python scripts/omni_lab.py run E10-14 --trace`。

> **做前直觉预判**：无缓存接口随轮数线性爬坡，约 15 轮（7.5 分钟）就应反超 `$0.058/min` 按秒线；一旦开启 95% 隐式缓存，40 轮斜率应直接压平回 `$0.02/min` 档。

<details><summary>提示与参考解答</summary>

1. **脚本复核（无缓存基线与滑窗削顶）**：未压缩单分钟闭式为 `0.01392 + 0.00315 × (K - 1)` 美元。10 轮为 **`$0.0423/min`**（紧窗 `5,200→3,100` 为 `$0.02904/min`）；40 轮飙至 **`$0.1368/min`**；开启 `25,000 → 8,000` 滑窗后历史由 `819,000` 降至 `527,450` token，压回 **`$0.0930/min`**（直省 **`31.98%`**）；10 轮 1 FPS 视频税为 **`+$0.0231/min`**（共 `115,500` 视频 token）。
2. **三代全双工计费拐点**：① 无缓存反超 `$0.058/min` 的轮次为 $K > 1 + (0.058 - 0.01392)/0.00315 \approx \mathbf{15}$ 轮（`7.5 min`），反超 `$0.090/min` 为 $K > \mathbf{25.2}$ 轮（第 26 轮、`13 min`）；② 启用 `gemini-live-1` **95% 隐式缓存**后，每轮历史斜率骤降至 `0.00315 × 0.05 = $0.0001575/min`，40 轮估算仅 `0.01392 + 39 × 0.0001575 ≈ $0.0201/min`，重回与 `Meta Muse`（`$0.02/min`）同档的线性低价区，彻底消除长对话反超按秒包干线的拐点焦虑。

</details>

<a id="e10-15"></a>

#### E10-15：`[T3 算账 · 纸笔手算]` 自建 H100 HBM 带宽天花板、双口径盈亏平衡与恒亏边界

**题目**（纸笔手算）：H100 80 GiB SXM 租金 `3.50 USD/hr`，峰值带宽 `3.35 TB/s`（有效 `65%`），昼夜利用率 `35%`，运维固定费 `15,000 USD/mo`，FP8 自建变动成本 `0.006 USD/min`。按式 `(10-17)`～`(10-18)` 核算：① `13.69 GiB`（`14.7 GB`）FP16 权重单步读取时间；② FP16 连续全双工（`4.5` 路）与 FP8 `vLLM-Omni`（`42` 路）纯算力单价及 5 万分/月双卡 HA 硬件底价，指出为何 FP16 落入恒亏边界；③ 并列算出 `dual_h100_ha_floor`（`5,110 USD/mo` 保底）与 `h_ha_0`（无冗余保底）对标 `0.060 / 0.035 / 0.020 USD/min` 三档商业 API 的回本月量 $M^*$（复现命令：`.venv/bin/python scripts/omni_lab.py run E10-15 --trace`）。

> **做前直觉预判**：FP16 仅扛 `4.5` 路意味着单分钟纯算力已逼近 `0.04 USD/min`（直接高于 `0.035 USD/min` 标准 API，必然落入恒亏区）；换成 `42` 路 FP8 解耦才把回本门槛拉进几十万到百万分钟量级。

<details><summary>提示与参考解答</summary>

1. **读权重与纯算力**：单步读权重 $14.7 / (3.35 \times 1000 \times 0.65) \times 1000 = \mathbf{6.75\ \mathrm{ms}}$。FP16 纯算力 **`0.0370 USD/min`**，叠加传输后高于 `0.035` 与 `0.020 USD/min` 两档，触发 $c_{\mathrm{API}} \le c_{\mathrm{comp}} + c_{\mathrm{trans}}$ **恒亏边界**，无有限回本点；FP8 纯算力 **`0.0040 USD/min`**；5 万分/月双卡 HA 硬件底价 `5,110 / 50,000 = 0.1022 USD/min`。
2. **双口径回本月量**：
   - **`dual_h100_ha_floor` 主口径**（`20,110 / (c_API - 0.002032)`，向上取整）：`0.060 USD/min` → **`346,915`**、`0.035 USD/min` → **`609,981`**、`0.020 USD/min` → **`1,119,197 min/mo`**；
   - **`h_ha_0` 无冗余口径**（`15,000 / (c_API - 0.006)`）：`0.060 USD/min` → **`278k`（`277,778`）**、`0.035 USD/min` → **`517k`（`517,241`）**、`0.020 USD/min` → **`1,071k`（`1,071,429`）`min/mo`**。

</details>

<details><summary>拓展练习：其余 13 道分阶零 GPU 练习与参考解答（E10-01、03～08、10～12、16～18）</summary>

<a id="e10-01"></a>

#### E10-01：`[T1 热身 · 纸笔手算]` 三大 Voice Agent 架构的中位延迟拆解

**题目**：给定 8 跳典型级联、7 跳优化级联与 4 跳原生 S2S 的逐跳 $(f_i, m_i)$（参数同 §10.6.2 与脚本），按式 `(10-3)` 求各架构逐跳中位和及原生 S2S 相对典型级联的削减比例。

<details><summary>参考解答</summary>

典型级联 **`785.0 ms`**、优化级联 **`370.0 ms`**、原生 S2S **`295.0 ms`**；相对削减 $1 - 295/785 = \mathbf{62.42\%}$。

</details>

<a id="e10-03"></a>

#### E10-03：`[T1 热身 · 纸笔手算]` 投机预生成与首分句流式切分的收益核算

**题目**：基线 `680 ms`、$\mathrm{TTFT} = 190\ \mathrm{ms}$、$T_{\mathrm{lead}} = 160\ \mathrm{ms}$、$r_{\mathrm{spec}} = 0.65$，按式 `(10-6)` 求 $p_{\mathrm{res}} = 10\%, 25\%$ 的期望省时与算力倍率；按式 `(10-7)` 比较首 4 词与 14 词整句首包延迟（$r_{\mathrm{LLM}} = 35$、$\mathrm{TTFB} = 100\ \mathrm{ms}$、$\mathrm{RTF} = 0.15$、$r_{\mathrm{spk}} = 2.6$）及衔接性。

<details><summary>参考解答</summary>

`10%` 虚警省 **`144.0 ms`**（`1.065×`），`25%` 省 **`120.0 ms`**（`1.1625×`）；首 4 词首包 **`214.3 ms`** 比整句 `500.0 ms` 提前 **`285.7 ms`**，首块播音 `1,538.5 ms` 大于后 10 词就绪耗时 `862.6 ms`，无缝衔接。

</details>

<a id="e10-04"></a>

#### E10-04：`[T2 推导 · 零 GPU 仿真]` WebRTC（UDP）与 WebSocket（TCP 队头阻塞）的丢包雪崩

**题目**：1,500 个 `20 ms` 帧，单程 `40 ms`、抖动 `8 ms`、UDP 抖动缓冲 `40 ms`、TCP 首 RTO `200 ms`，比较 `2%` 与 `5%` 丢包下的 `P95 / P99` 与冻结次数（间隔 `> 50 ms`）。

<details><summary>参考解答</summary>

WebRTC（UDP）`P95` 稳锁 **`80.0 ms`**；TCP 在 `2%` 丢包 `P95 = 208.0 ms`（`2.60×`），`5%` 丢包 **`P95 = 248.0 ms`**（**`3.10×`**）、`P99 = 353.6 ms`，30 秒触发 **`61` 次**冻结。

</details>

<a id="e10-05"></a>

#### E10-05：`[T2 推导 · 零 GPU 仿真]` Opus 20 ms 帧 5% 突发丢包下的零填充与因果线性 PLC

**题目**：16 kHz、128 帧合成语音施加 5% 突发丢包（6 帧），按式 `(10-8)` 对比零填充与因果线性 PLC 的 SNR、LSD 与边界喀哒均方误差。

<details><summary>参考解答</summary>

零填充 SNR `13.50 dB`、LSD `0.79 dB`；因果线性 PLC 升至 **`14.50 dB`**（`+1.00 dB`）、LSD 压至 **`0.46 dB`**，边界喀哒误差削减 **`75.46%`**（配套真实语音 WAV 达 **`98.26%`**）。

</details>

<a id="e10-06"></a>

#### E10-06：`[T1 热身 · 零 GPU 仿真]` 蓝牙 HFP/SCO 与 PSTN 3.4 kHz 窄带对清擦音的毁灭审计

**题目**：测算 16 kHz 探针语音 `[3.8, 7.6] kHz` 擦音能量占比，对比 7 kHz mSBC 与 3.4 kHz PSTN/CVSD 滤波后的擦音留存率与衰减。

<details><summary>参考解答</summary>

原始擦音占比 **`18.86%`**；7 kHz mSBC 留存 **`100.0%`**；3.4 kHz PSTN/CVSD 留存归 **`0.0%`**（按 $10^{-12}$ 下限记 `-112.76 dB`）。

</details>

<a id="e10-07"></a>

#### E10-07：`[T2 推导 · 纸笔+零 GPU 仿真]` ITU-T G.711 $\mu$-law 对数压扩与 8-bit 线性 PCM 动态范围对比

**题目**：按式 `(10-9)` 对 8 kHz 440 Hz 正弦音在 `-6.0 dBFS`（`0.50`）与 `-32.0 dBFS`（`0.025`）下比较 8-bit 线性 PCM 与 $\mu$-law（$\mu = 255$）的 SQNR。

<details><summary>参考解答</summary>

`-6 dBFS`：线性 `43.60 dB` vs $\mu$-law `38.96 dB`（`-4.64 dB`）；`-32 dBFS`：线性 `18.74 dB` vs $\mu$-law **`36.23 dB`**（净赚 **`+17.48 dB`**）。

</details>

<a id="e10-08"></a>

#### E10-08：`[T2 推导 · 零 GPU 仿真]` Chromium Bug 687574 回声自打断与 NLMS 收敛瞬态

**题目**：1 s 远端播音、直达回声延迟 `24 ms`、增益 `0.40`、VAD 阈值 `0.045` RMS，对比 `0 dB` 与 `22 dB` ERLE 误打断率；在 4 kHz、48 抽头三径信道跑式 `(10-12)`（步长 `0.18`）对比首末 `250 ms` ERLE。

<details><summary>参考解答</summary>

无参考误打断 **`53.19%`**，`22 dB` AEC3 降至 **`0.0%`**；NLMS 前 `250 ms` 平均 `8.94 dB`，末 `250 ms` 稳态收敛至 **`29.11 dB`**。

</details>

<a id="e10-10"></a>

#### E10-10：`[T3 算账 · 零 GPU 仿真]` 异步非阻塞工具调度的三策略状态机与超时垫话

**题目**：播报期间并行启动 `c_crm`（0 ms 启、`SILENT`、450 ms 返）、`c_flight`（100 ms、`WHEN_IDLE`、900 ms 返）、`c_fraud`（200 ms、`INTERRUPT`、1100 ms 返）与 `c_slow`（1200 ms、`WHEN_IDLE`、超时阈值 `1500 ms`），追踪各时刻动作直至 `3000 ms` 句末。

<details><summary>参考解答</summary>

`450 ms` `c_crm` 静默写上下文；`900 ms` `c_flight` 入待播队；`1100 ms` `c_fraud` 立即抢播；`2800 ms` 仅 `c_slow`（耗时 `1600 ms >= 1500 ms`）触发垫话；`3000 ms` 句末冲刷播报 `c_flight`。

</details>

<a id="e10-11"></a>

#### E10-11：`[T4 进阶 · 纸笔手算]` Gander 小脑-大脑三原语与 `TaskLedger` 代际围栏

**题目**（纸笔手算）：创建 `flight_search`（$g = 1$）后依次执行 `task_send(fork)` 与 `task_send(main)`，按式 `(10-2)` 裁决迟到主路 $r = 1$ 与新主路 $r = 2$ 回包；再按式 `(10-1)` 复算 10 秒轨迹（`listen:0, speak:8, speak:4, listen:0, interrupt:0, speak:12, listen:0, speak:6, listen:0, speak:9`）的计数与 $N_{\mathrm{tot}}$。

<details><summary>参考解答</summary>

`fork` 保持 $g = 1$，`main` 推升 $g = 2$；故 $r = 1 \implies \mathcal{A} = 0$ 拦截、$r = 2 \implies \mathcal{A} = 1$ 放行。10 chunk 含 `listen` 4 次、`speak` 5 次、`interrupt` 1 次，$N_{\mathrm{tot}} = \mathbf{39}$，`speak` 平均 `7.8` token。

</details>

<a id="e10-12"></a>

#### E10-12：`[T1 热身 · 纸笔手算]` 级联 Voice Agent 单分钟成本拆解与高频打断 TTS 税

**题目**：5 分钟 10 轮基准（系统提示 `1,000`、增量 `100`、输出 `50` token/轮，发声 `40%`、`850 chars/min`），按式 `(10-13)` 核算经济 WebRTC 档（`20%` 浪费）与标准 PSTN 档（`20%` 与 `35%` 浪费）的单分钟成本。

<details><summary>参考解答</summary>

经济 WebRTC 档 **`$0.0188/min`**（TTS 占 `64.9%`，LLM 占 `1.62%`）；标准 PSTN 档 `20%` 浪费为 **`$0.0357/min`**（TTS `45.7%`，LLM `1.00%`），`35%` 高打断涨至 **`$0.0377/min`**。

</details>

<a id="e10-16"></a>

#### E10-16：`[T4 进阶 · 纸笔+零 GPU 仿真]` `<100 ms` 持久化记忆与部分 STT 投机预取命中率模型

**题目**：图检索中位 `155 ms`（$\sigma_{\ln} = 0.25$），提前 `450 ms` 投机预取，内存读 `1 ms`。按式 `(10-19)` 求 `50%` 与 `85%` 命中率下的定时长近似与随机对数正态期望等待及 4,000 轮仿真结果。

<details><summary>参考解答</summary>

定时长近似：`50%` 为 **`78.0 ms`**，`85%` 为 **`24.1 ms`**。对数正态精确期望分别为 `80.46 ms`（`100 ms` 达标 `51.99%`）与 `24.84 ms`（`85.60%`）；种子 1016 下 4,000 轮仿真 `85%` 档中位数 `1.0 ms`、均值 **`24.2 ms`**、达标率 **`85.95%`**。

</details>

<a id="e10-17"></a>

#### E10-17：`[T4 进阶 · 纸笔+零 GPU 仿真]` 4 层语音 QA 金字塔覆盖率与回馈词/打断混淆矩阵

**题目**（纸笔 + 零 GPU 仿真）：核算 4 层金字塔阶梯覆盖率，并在回馈词 $\mathcal{N}(0.32, 0.14^2)$ 与真打断 $\mathcal{N}(0.76, 0.12^2)$ 各 200 样本上按式 `(10-20)` 比较阈值 `0.35 / 0.55 / 0.80`。

<details><summary>参考解答</summary>

4 层覆盖率依次 `25.0% → 50.0% → 75.0% → 100.0%`；阈值 `0.35` 误停 `45.0%`，`0.80` 漏检 `60.0%`，均衡阈值 **`0.55`** 实现误停 **`5.0%`** 且真打断召回 **`96.5%`**。

</details>

<a id="e10-18"></a>

#### E10-18：`[T4 进阶 · 纸笔+零 GPU 仿真]` 边缘双声道立体声取证与独立能量裁判时钟

**题目**（纸笔 + 零 GPU 仿真）：3.0 s 双声道音频（16 kHz、`10 ms` 帧移、阈值 `0.03` RMS），用户首轮 `[0.20, 0.90] s`、智能体首轮 `[1.46, 2.32] s`、用户插话 `[2.10, 2.75] s`，OTel 报 `450 ms`。按式 `(10-21)` 算真实 V2V、服务端盲区与打断停播延迟。

<details><summary>参考解答</summary>

真实 V2V 为 **`560.0 ms`**，服务端 OTel 隐藏缓冲盲区 $\Delta_{\mathrm{blind}} = \mathbf{110.0\ \mathrm{ms}}$，真实打断停播延迟与双讲重叠时长均为 **`220.0 ms`**。

</details>

</details>

> **本章如果只记住 3 件事 & 下一章阅读导航**
>
> 1. **末公里传输与多跳长尾决定真实体感**：无线末公里用 WebRTC（UDP + Opus PLC/DRED）避开 TCP 队头阻塞；8 跳右偏延迟按 `P95/P99` 放大，验收须用边缘双声道录音盯住隐藏缓冲盲区。
> 2. **打断回滚、代际围栏与客户端 AEC 缺一不可**：快于实时合成必须按客户端实播时钟裁除未听幻影词，异步查库须配两级垫话与 `TaskLedger` 代际围栏，浏览器外放须避开 Chromium Bug 687574 保住 `ERLE ≥ 25 dB`。
> 3. **算清三轨账本再决定自建**：级联大头在 TTS 与电话中继，Token 制严防动态前缀击穿缓存（`3.52×` 暴涨），自建只有用 FP8 解耦压到 42 路并跨过 `347k～1,119k min/mo` 双 H100 HA 门槛才划算。
>
> **下一章阅读导航（全书最大视域转折：外围工程触顶 → 掀开引擎盖亲手造底座）**：至此，第三部分“实时对话与智能体系统篇”（第 9～10 章）已经把围绕现成模型的外围实时工程、传输、客户端排坑与商业算账推至物理边界。若想再突破延迟、副语言自然度与单位成本上限，靠外围打补丁已经触顶——从下一章开始，我们将**掀开引擎盖亲手造底座**，跨入第四部分“数据工程、预训练与对齐实战篇”，前往 **[第 11 章：音频数据工程、数据集治理与多模态预训练](11_data-engineering-and-multimodal-pretraining.md)**。

---

## 延伸阅读与核心文献

1. **双系统与全双工架构**：Gander Team (2026), *Multimodal Duplex Interaction Agent* (`arXiv:2609.08977`); Lu, J., et al. (2026), *A Survey of Full-Duplex Spoken Dialogue Systems* (`arXiv:2606.19453`); OpenAI (2024), *GPT-4o System Card* (`arXiv:2410.21276`); NVIDIA PersonaPlex (`arXiv:2602.06053`) & NemotronLabs VoiceChat (`arXiv:2609.21967`); Moshi (`arXiv:2410.00037`); Qwen3/3.5-Omni (`arXiv:2509.17765`, `2604.15804`); MiniCPM-o 4.5 (`arXiv:2604.27393`); Self-Listening (`arXiv:2609.05592`).
2. **对话科学、评测基准与工具调用**：Stivers et al. (2009), PNAS 106(26); Levinson (2016), TiCS 20(1); *Full-Duplex-Bench* v1/v2/v3 (`arXiv:2503.04721`, `2510.07838`, `2604.04847`); *Mind the Gap!* (`arXiv:2502.15919`); $\tau$-Voice (`arXiv:2603.13686`); VoiceAgentBench (`arXiv:2510.07978`); Audio2Tool (`arXiv:2604.22821`).
3. **传输协议、声学前端与客户端规范**：IETF RFC 6716 (Opus) & RFC 4733 (DTMF); ITU-T G.711 ($\mu$-law); Bluetooth SIG HFP 1.5–1.9 & LE Audio LC3; Chromium Issue 687574 (WebAudio AEC Bypass); DTLN-aec (`arXiv:2010.14337`).
4. **编排框架、持久化记忆与 Voice RAG**：LiveKit Agents、Pipecat（Smart-Turn v3）、TEN Framework、Kyutai Unmute、`modelcontextprotocol/python-sdk`; Zep/Graphiti (`arXiv:2501.13956`); MemGPT/Letta (`arXiv:2310.08560`); VoiceAgentRAG (`arXiv:2603.02206`); SpeechRAG (`arXiv:2412.16500`); WavRAG (`arXiv:2502.14727`); Step-Audio 2 (`arXiv:2507.16632`).
5. **商业 API 与三轨计费真源（截至 `2026-12-25`）**：Google AI Developers (`gemini-live-1` 95% 隐式缓存、`gemini-live-duplex-1`、`gemini-3.8-flash-tts` 2027 调价、`gemini-3.1-flash-tts-preview` 顺延至 `2027-01-30`); OpenAI Developers (`gpt-live-1.2`、`gpt-realtime-2.1` 及 2027 Q1 四批退市表); Meta (`Muse Realtime Voice 1.0`); xAI (`Grok Voice 3.0`); Amazon Bedrock (`Nova 2.5 Sonic`); AssemblyAI (`STT-3.7-Realtime`); Anthropic Claude Voice 与 ByteDance SeedRealtime 官方公开边界说明。
6. **声纹与语音合规法规**：Regulation (EU) 2024/1689 (EU AI Act Articles 5 & 50), GDPR (Articles 9 & 17), Illinois BIPA (740 ILCS 14 §15).
