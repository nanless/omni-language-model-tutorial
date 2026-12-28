# 第 10 章 · 端到端 Voice Agent 系统工程与成本经济学

🌐 **简体中文** ｜ [English](../chapters_en/10_voice-agent-engineering.md)

> **预计阅读耗时**：主干精读 **45 分钟** ｜ 含 6 段失真听辨与三轨成本沙盒 **70 分钟**
>
> **LLM 工程师快速差分通道**：如果你已经非常熟悉微服务 RPC（远程过程调用）、流式输出和 Token 账单，把语音智能体推上生产环境时最容易出故障的，是下面 **4 个文本系统根本不存在的陷阱**——
> 1. **8 个红绿灯尾延迟放大（§10.2）**：8 个串联模块每个都拿 `95%` 绿灯，整通电话全绿的概率却只剩 $0.95^8 \approx 66\%$——每 3 轮就有 1 轮卡顿破秒；
> 2. **三元安全事务闭环（§10.3）**：TTS（文本转语音）合成比人耳播音快 6 倍，打断后必须先锁实播时钟 `played_ms` 定下 **Commit Barrier（提交栅栏）**，再对栅栏前的历史做转写降维、摘要与 KV 驱逐，不可对未播完的缓冲做永久摘要；
> 3. **客户端音频栈暗礁（§10.3.3）**：浏览器里一根错接的 `AudioWorklet` 连线就能切断 AEC（声学回声消除）参考，让 AI 无限自己打断自己；戴上蓝牙耳机还会瞬间掉回 `3.4 kHz` 擦音砖墙；
> 4. **多轮音频 $O(K^2)$ 复利与整数回本账（§10.4）**：多轮音频历史叠罗汉重算会撑爆账单，而自建 GPU 只有在跨过“月固定费 ÷ 每分钟净省”的硬门槛后才开始省钱。

实验室里跑出 `200 ms` 响应的全双工模型，和承接每天几十万通真实来电的 **Voice Agent（语音智能体）** 之间，横亘着一整片残酷的实时工程雷区。与其一上来平铺直叙罗列组件清单，不如直接拆开值班工程师深夜收到的 **3 张真实线上故障工单**，顺着案发现场把全章的架构、传输、事务、客户端排障与成本账一次破完：

- **工单 #1（`INC-01` · 单跳全绿灯，端到端 `P99` 却破秒）**：监控大盘上 VAD（语音活动检测）、ASR（自动语音识别）、LLM（大语言模型）、TTS 每一跳的中位数全是绿灯，旅客却投诉每说两三句就冷场近 1 秒，被迫喊出“喂？听得到吗？”。（破案见 §10.1–§10.2）
- **工单 #2（`INC-02` · 旅客只听前 6 个字，AI 却坚称已报完确认码）**：旅客在 AI 念到第 2 秒时插话“改周三！”，之后追问“6 位确认码是多少”，AI 斩钉截铁回复“刚才已经给您念完了”。（破案见 §10.3.1–§10.3.2）
- **工单 #3（`INC-03` · 一开免提就结巴自打断，一戴蓝牙听不清数字）**：用户在会议室开笔记本外放，没人说话 AI 却每念半句就自己停嘴重来；换上蓝牙耳机后，“fifteen”和“sixteen”全混成一团。（破案见 §10.3.3）

破完三张稳定性工单，再翻开财务拍在桌上的**三轨账单与自建回本算盘**（§10.4），最后用 `<100 ms` 持久化记忆与双声道取证（§10.5）把系统真正武装到可以长期值守。

> **前置门槛与工具入口**：本章属 **关卡 1A + 2b**（需第 0、6、9 章基础）。**目录兼容说明：本章（第 10 章）代码核与试听音频位于历史物理路径 `codes/chapters/ch12/`**（[`latency_simulator.py`](../codes/chapters/ch12/core/latency_simulator.py)、[`turn_rollback_memory.py`](../codes/chapters/ch12/core/turn_rollback_memory.py) 与 [`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py)），用 `.venv/bin/python scripts/omni_lab.py run E10-YY --trace` 可按现行章号自动路由。动手交互见 **[Lab 4（状态机、延迟与三轨成本）](../assets/readme/lab/lab04_duplex_latency_bargein.html)**，全量框架对比、实时价格与退市倒计时见 **[全景生态看板（ecosystem.html）](../site/ecosystem.html#tab-pricing)**；实战部署见 [HB-04 §7](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-7) 与 [HB-07 实战一](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-01)。

> **最小操作指标盒（完整评测协议见[第 15 章](15_evaluation-benchmarks-selection.md)）**
>
> - **端到端语音到语音延迟** $\mathrm{V2V}\ (\downarrow)$：用户末音素到扬声器首音素的挂钟间隔（`ms`），必须同报边缘 `P50 / P95 / P99`（把 100 轮从快到慢排队，第 50 名是 `P50`，第 95 名是 `P95`，第 99 名是最坏长尾 `P99`）。
> - **打断停播延迟与幻影 token 比** $T_{\mathrm{barge}}\ (\downarrow)$、$\rho_{\mathrm{phantom}}\ (\downarrow)$：插话起音到下行静默毫秒数，以及未入耳却留在历史里的文本占比。
> - **回声返回损耗增强** $\mathrm{ERLE}\ (\uparrow)$：回声消除器输入与输出回声功率的对数比（`dB`），仅在纯远端播音段测算。
> - **单分钟单位成本与自建回本量** $c_{\mathrm{min}}\ (\downarrow)$、$M^*$：固定通话结构下折算的每分钟全链路支出与月度盈亏平衡阈值。

### 本章核心符号速查

| 符号 | 含义与直觉 | 常见维度 / 单位 |
|---|---|---|
| $L_i,\; f_i,\; m_i,\; \sigma_i$ | 第 $i$ 跳延迟、物理地板、超额中位数与对数标准差 | `ms`、`ms`、`ms`、无量纲 |
| $\Delta_{\mathrm{ovl}},\; S_{\mathrm{corr}},\; \alpha$ | 并发掩盖时长、共同拥塞延迟与单跳尾部概率 | `ms`、`ms`、$(0, 1)$ |
| $T_{\mathrm{lead}},\; p_{\mathrm{res}},\; r_{\mathrm{spec}}$ | 投机预生成提前量、续说虚警率与取消算力比 | `ms`、$[0, 1]$、$(0, 1]$ |
| $t_{\mathrm{play}},\; \theta_{\mathrm{cov}},\; \eta_{\mathrm{waste}}$ | 客户端实播时钟、词级覆盖阈值与打断 TTS 浪费比 | `ms`、$[0, 1]$、无量纲 |
| $\mathbf{w}[n],\; \mathbf{x}[n],\; d[n],\; \mu_{\mathrm{step}}$ | NLMS 回声滤波器权向量、远端参考、麦采信号与步长 | $\mathbb{R}^{L}$、$\mathbb{R}^{L}$、标量、$(0, 2)$ |
| $K,\; \Delta_{\mathrm{hist}},\; \xi,\; W_{\mathrm{trig}}$ | 通话轮数、单轮音频历史增量、缓存失效系数与滑窗触发阈值 | 整数、token、$[0, 1]$、token |
| $B_{\mathrm{HBM}},\; \eta_{\mathrm{bw}},\; U_{\mathrm{eff}},\; H_{\mathrm{HA}},\; M^*$ | 峰值显存带宽、有效带宽比、昼夜利用率、双卡保底月费与回本月量 | `TB/s`、$(0, 1]$、$(0, 1]$、月费、月分钟数 |

---

<a name="sec-10-1"></a>

## 10.1 架构选型、编排不变量与双脑围栏

拿到工单 #1 之前，先看清楚线上 Voice Agent 到底跑在哪种拓扑上。生产界已收敛出**级联管线（Cascaded）**、**原生语音到语音（Native S2S）**与**混合双脑（Hybrid Dual-Brain）**三条主路。

<a name="sec-10-1-1"></a>

### 10.1.1 三大架构拓扑与四个“首 X 延迟”速辨

在拆解延迟之前，先用 4 行速辨卡把工程日志里最容易混为一谈的四个缩写分清——`TTFT`（Time to First Token，LLM 吐首词）、`TTFB`（Time to First Byte，TTS 吐首音频字节）、`TTFA`（Time to First Audio，原生 S2S 服务端吐首音帧），以及用户耳朵真正感受到的 **`TTFP` / `V2V`**（连网络带播放缓冲的端到端首音素）。

| 工程维度 | 常规 / 优化级联管线 | 原生语音到语音（Native S2S） | 混合双脑（快小脑 + 异步大脑） |
|---|---|---|---|
| **典型 V2V 延迟** | `510～850 ms`（投机优化 `270～480 ms`） | `200～360 ms`（含网络） | 实时互动 `200～400 ms`；复杂任务异步回传 |
| **副语言与情绪** | 弱（ASR 转写丢掉语气和笑声） | 强（波形或编解码直入） | 强（语音前脑直接听懂焦急与打断） |
| **合规护栏与 PII** | 强（LLM 与 TTS 间显式文本拦截） | 弱（需旁路分类，增延迟） | 强（写操作经后脑确定性校验） |
| **多步工具调用** | 高（前沿文本 LLM 稳定） | 中低（音频流夹 JSON 易破拍） | 高（后脑专责长程查库与规划） |
| **典型业务定位** | 强合规金融医疗客服、经济外呼 | 陪伴、口语教学、情绪敏感闲聊 | 实时协作、复杂排程工单、跨应用操作 |

级联靠显式文本边界换来最强合规可控性，代价是串联跳数多（`E10-01` 中 8 跳级联中位和 `785 ms` vs 4 跳原生 S2S `295 ms`，砍掉 `62%`）；原生 S2S 流畅自然，却常在多步工具调用与中途改口时失控；混合双脑则把“毫秒听觉与垫话”和“慢速强推理写库”彻底拆开。跨架构评测（如 $\tau$-Voice `2603.13686`、VoiceAgentBench `2510.07978`、Audio2Tool `2604.22821`）务必锁定同一语言、工具权限与用户模拟器。

<a name="sec-10-1-2"></a>

### 10.1.2 编排框架的四项架构不变量

选编排框架别只看 Demo 酷不酷，线上稳定靠四项硬不变量：**媒体传输拓扑**（**SFU** 选择性转发单元只转发不重编码）、**帧流与背压**（下游播不完时反向限速上游合成）、**打断冲洗一致性**（清队、取消在途请求与硬件停播必须同步），以及**开源许可边界**（全量框架与许可体检见[全景生态看板](../site/ecosystem.html#tab-license)与 [HB-04 §7.1](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-7-1)）：

| 代表框架 | 底层媒体模型 | 核心控制原语与选型要点 |
|---|---|---|
| **LiveKit Agents** | WebRTC SFU + 原生 SIP | `AgentSession`、实播截断、预生成；企业 WebRTC + 电话一体化首选 |
| **Pipecat** | 传输无关有向帧流 | `Frame.interruptible`、`InterruptionFrame` 广播与 Smart-Turn；多厂商混搭极灵活 |
| **TEN Framework** | 跨语言多模态有向图 | `10/16 ms` TEN VAD 与 C++/Go 高并发图；商用前须核查非竞争附加许可条款 |
| **Kyutai Unmute** | WebSocket / WebRTC 语音壳 | 流式 STT + 延迟流 TTS 1.6B，零重训封装任意文本 LLM（代码 `MIT`，权重 `CC-BY-4.0`） |
| **OpenAI Agents SDK / Google ADK** | Realtime WebRTC/WS 与 `LiveRequestQueue` | 原生绑定商业全双工 API 与异步慢思考后端图（如配 LangGraph） |

![图 10-ARCH-1：生产级 Voice Agent 完整媒体、编排、三元回滚与 MCP 事务架构（LiveKit / Pipecat / TEN / Unmute）](../figures/svg/svg_arch_ch10_voice_agent_livekit_pipecat_ten.svg)

**图 10-ARCH-1 1-2-1 架构剖析**：

- **1 句全局主干**：左侧边缘传输与四大编排控制面把 `20 ms` 实时音频流接入右侧流式推理、记忆旁路与异步幂等 MCP（模型上下文协议）工具层，底部红色打断总线贯穿全链路触发实播时钟回滚。
- **2 条核心链路**：① **正向低延迟数据面**——客户端以 UDP `20 ms` Opus + PLC（丢包隐藏）与 AEC3 上行送入编排层（LiveKit SFU+SIP / Pipecat 双处理器 / TEN 10 ms 图 / Kyutai Unmute 语音壳），流式 LLM 经 EagerEOT（抢先轮次结束预测，省 `144 ms`）与首 4 词提前发往 `RTF ≈ 0.15` 流式 TTS，同时由 Mem0 / VoiceRAG 振铃预热与部分 STT 预取将记忆等待压至 `24 ms`；② **红色打断与事务控制面**——用户插话携带客户端实播时钟 `played_ms` 撞响三元回滚提交栅栏，依次清空 TTS 与播放队列、按词级时间戳截断历史、取消在途 MCP 并递增 `turn_id` 代际围栏，静默丢弃旧代际迟到回调。
- **1 条安全红线**：投机预生成与只读旁路不可触发不可逆写操作；打断后须先锁 `played_ms` 提交栅栏，再对已听历史执行摘要与 KV 驱逐，杜绝幻影确认码固化进长期记忆。

<a name="sec-10-1-3"></a>

### 10.1.3 `[★★ 进阶选读]` `Gander` 双系统与 `TaskLedger` 四行代际围栏

如果既要全双工低延迟自然打断，又要稳健跑多步异步工具，开源参考架构 **`Gander`**（`arXiv:2609.08977`，源码逐行剖析见 [HB-04 §4](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-4)）给出了教科书级的三段拆解：用基于 MiniCPM-o 4.5 的**流式小脑**承载 `1 s` 因果视听与 `128 s` 滑动上下文；用可插拔**后置大脑**异步跑慢查询与写操作；中间立起一道 **`TaskLedger` 执行代际围栏**挡住“用户改口后旧查单迟到串台”的经典竞态。

![图119 Gander 小脑-大脑双系统与 TaskLedger 代际围栏架构](../figures/fig119_concept_gander_dual_brain.png)

看图 119 的左中右三栏：左侧绿框小脑每秒跑一个因果单元（先吐 `listen / speak / interrupt` 控制符，再吐文本交语音头，工具信号走旁路并绑定高精 ASR 可信文本）：

$$
\underbrace{[\mathrm{audio}_t]\;[\mathrm{video}_t]}_{\text{1 s perceptual tokens}}\;\underbrace{[\mathrm{control}_t]}_{\in\{\mathrm{listen},\,\mathrm{speak},\,\mathrm{interrupt}\}}\;\underbrace{[\mathrm{text}_{t,1}]\cdots[\mathrm{text}_{t,N_t}]}_{N_t\ \text{model-chosen, may be }0} \tag{10-1}
$$

其中 $[\mathrm{audio}_t]$ 与 $[\mathrm{video}_t]$ 表示第 $t$ 秒的视听感知 token，$[\mathrm{control}_t]$ 为三态对话控制符，$[\mathrm{text}_{t,1}\cdots\mathrm{text}_{t,N_t}]$ 为本秒同步输出的 $N_t$ 个文本 token（静音聆听时 $N_t = 0$）。

右侧紫框大脑专注耗时 `2～15 s` 的外部 API。真正的精髓在中间红框 **`TaskLedger`**：小脑只用三个原语调度大脑——`task_start`（建任务，主代际 `gen = 1`）、`task_send`（`main` 重定向主目标并**原子递增 `gen += 1`**；`fork` 派生只读旁路如“顺便查行李额”，**不改主代际**）与 `task_resolve`（取消或审批）。当一条异步回调事件到达时，围栏的准入判定只需 **4 行极简可读代码**：

```python
def accept_event(event, task):
    if task.status == "cancelled":
        return False  # 任务已取消，主路旁路一律封杀
    # 只读旁路放行；主路必须代际严格匹配
    return event.is_fork or (event.run_gen == task.gen)
```

记任务 $j$ 的生命周期状态为 $\sigma_j$、当前主代际为 $g_j$，回调事件 $e$ 的执行代际为 $r$、只读旁路标志为 $b_{\mathrm{fork}} \in \{0, 1\}$，则上述代际围栏准入判别式写成形式化逻辑式为（`E10-11`，与图 119 红框一致）：

$$
\mathrm{Accept}(e, j) = \mathbb{I}\!\left[\sigma_j \neq \mathrm{cancelled} \;\land\; \bigl(b_{\mathrm{fork}} = 1 \;\lor\; r = g_j\bigr)\right] \tag{10-2}
$$

其中 $\mathbb{I}[\cdot] \in \{0, 1\}$ 为指示函数：`1` 表示放行回调进入小脑播报队列，`0` 表示在围栏处静默丢弃。

这 4 行逻辑瞬间挡住工单里的串台惨案：旅客先查“周二航班”（`gen = 1`），1 秒后插话“改周三，顺便查行李额”（主路升代 `gen = 2`，旁路 `is_fork = True` 挂在 `run_gen = 1`）。即便旧的“周二”查单迟到回包，因为 `1 != 2` 在围栏处被静默丢弃；而只读“查行李额”因为 `is_fork == True` 照常放行播报；一旦旅客喊“算了全取消”，第一行 `cancelled` 立刻全线拉闸。**失效边界同样直白**：代际围栏只管拦截过期播报，拦不住已经落库的外部扣款或出票写操作——不可逆写工具必须叠加权限审批闸门、幂等键与补偿事务。

---

<a name="sec-10-2"></a>

## 10.2 破案工单 #1：单跳全绿灯，为什么端到端 `P99` 破秒？

现在正式打开 **工单 #1（`INC-01`）**。值班工程师盯着监控面板一头雾水：VAD、ASR、LLM、TTS、网关，每一跳的中位数全部稳稳亮着绿灯，合起来不到 `800 ms`，但线上每 3 轮通话就有 1 轮卡顿近 1 秒！罪魁祸首藏在两个物理现实里：**无线末公里的 TCP 队头阻塞**，以及 **8 个串联红绿灯的尾延迟放大**。

<a name="sec-10-2-1"></a>

### 10.2.1 末公里丢包：WebRTC（UDP）vs WebSocket（TCP 队头阻塞）vs SIP/PSTN

旅客在咖啡馆 Wi-Fi 下刚说完“明天上午十点”，路由器抖了一下，丢掉了第 `#3` 号 `20 ms` 语音包。实时语音铁律是**“过期即作废”**：迟到 `200 ms` 的重传包既塞不回已经播过去的音节，还会把排在后面的鲜活语音活活憋死在内核缓冲区。

下载大文件时 TCP 能迅速凑够 3 个重复 ACK 触发快重传；可实时语音每 `20 ms` 才发一个小包，连丢两包就凑不齐快重传，只能干等保守的重传超时（RTO $\ge 200\ \mathrm{ms}$）。结果 `#3` 丢包把已经到达网卡的 `#4～#12` 整整 **`180 ms` 鲜活语音扣押在队列里**，制造长达数百毫秒的静音冻结和随后的堆积突放；反观 **WebRTC（UDP + Opus PLC）**，接收端用本地丢包隐藏（PLC）花 `20 ms` 顺滑补上 `#3`，后面的 `#4～#8` 准时送进扬声器，延迟纹丝不动。

![图149 单包丢失（#3 丢包，120 ms RTT）语音流对比：TCP 队头阻塞 vs WebRTC UDP + Opus PLC](../figures/fig149_concept_webrtc_udp_vs_tcp_hol.png)

实验 `E10-04` 在 `5%` 无线丢包下给出惊人反差：WebRTC 的 `P95` 稳锁 **`80 ms`**，而 WebSocket（TCP）的 `P95` 飙到 **`248 ms`**（**`3.1×`**）、`P99` 冲上 **`354 ms`**，短短 30 秒通话制造了 **`61` 次**可闻卡顿！因此生产传输拓扑有条铁分工：

| 传输链路 | 底层协议与编解码 | 丢包与频带特性 | 正确生产定位 |
|---|---|---|---|
| **WebRTC** | **UDP** + **Opus**（`20 ms` 帧）+ ICE/STUN/TURN/DTLS/SRTP | 丢弃迟到包 + 本地 PLC 不阻塞；自带浏览器 AEC | **客户端“最后一公里”唯一标准**（严密监控防防火墙静默退化为 TURN over TCP） |
| **WebSocket** | **TCP** + PCM16 或 Base64 $\mu$-law | 强队头阻塞（HoL），单包丢失卡住整条流 | 仅限机房内稳定服务间调用或电话桥接 |
| **SIP / PSTN** | SIP + RTP；**G.711**（`8 kHz` 8-bit，`64 kbps`） | `300～3400 Hz` 砖墙毁灭高频擦音；支持 `SIP REFER` | 传统固话与手机呼入/呼出（配 **RFC 4733** 带外 DTMF 采卡号、异步流式 AMD 防吓走真人） |

<a name="sec-10-2-2"></a>

### 10.2.2 “8 个红绿灯”10 秒破案：为什么串联跳数让 `P99` 飙升

就算网络一包不丢，工单 #1 依然会爆发。为什么每个模块中位数都是绿灯，串在一起端到端 `P95/P99` 却直逼 1 秒？拿上班路上的 **8 个独立红绿灯** 10 秒就能破案：

> 假设你上班要过 **8 个红绿灯**，每个路口平时都极顺畅，有 **`95%` 的概率绿灯直过**，只有 `5%`（$\alpha = 0.05$）的概率遇红灯撞上长尾。问你一路 **8 个路口全绿** 的概率是多少？
>
> $$P(\text{all-green}) = 0.95^8 \approx \mathbf{66.3\%}$$
>
> 反过来，**至少在一个路口被红灯卡住的概率高达 `1 - 66.3% = 33.7%`！** 也就是说，单跳全是 `P95` 达标的乖宝宝，8 个串成一条级联管线后，每 3 轮对话就有 1 轮撞上长尾！把串联跳数砍半到 4 跳（原生 S2S），撞尾几率立刻腰斩至 `1 - 0.95^4 = 18.6%`。

更雪上加霜的是，每一跳的网络或 GPU 推理延迟天生**右偏重尾**——慢一档时延迟可以拖成 `2.7×`（一次 GC、一次批排队），快一档却受限于物理地板绝不可能成负数。用平移对数正态分布 $L_i = f_i + m_i \exp(Z_i)$（$Z_i \sim \mathcal{N}(0, \sigma_i^2)$）刻画第 $i$ 跳延迟，其精确中位数、均值与方差为（`E10-01`）：

$$
\begin{aligned}
\mathrm{P50}_i &= f_i + m_i, \\
\mu_i &= \mathbb{E}[L_i] = f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right), \\
\operatorname{Var}(L_i) &= m_i^2 \left(\exp(\sigma_i^2) - 1\right)\exp(\sigma_i^2).
\end{aligned} \tag{10-3}
$$

其中 $f_i$ 为第 $i$ 跳物理地板延迟，$m_i$ 为超额中位数，$\sigma_i$ 为对数抖动标准差；当 $\sigma_i = 0.5$ 时，均值仅因右偏就会比中位数高出 `13.3%`。把 $M$ 跳串联，扣除并发掩盖 $\Delta_{\mathrm{ovl}}$ 并计入以概率 $p_s$ 发生的共同拥塞冲击 $\delta_s$，端到端期望与方差为（若含拥塞开关项，总方差另加 $p_s(1-p_s)\delta_s^2$）：

$$
\begin{aligned}
\mathbb{E}[L_{\mathrm{V2V}}] &= \sum_{i=1}^{M}\left[f_i + m_i \exp\!\left(\frac{\sigma_i^2}{2}\right)\right] - \Delta_{\mathrm{ovl}} + p_s \delta_s, \\
\operatorname{Var}\!\left(\sum_{i=1}^{M} L_i\right) &= \sum_{i=1}^{M} m_i^2 \left(\exp(\sigma_i^2) - 1\right)\exp(\sigma_i^2).
\end{aligned} \tag{10-4}
$$

其中 $M$ 为串联跳数，$\Delta_{\mathrm{ovl}}$ 为并发流水掩盖时长，$p_s$ 与 $\delta_s$ 为共同拥塞发生概率与附加延迟。而刚才那道“8 个红绿灯”的精确公式正是互补事件定律：

$$
P(\text{at least one tail hop}) = 1 - (1 - \alpha)^M \tag{10-5}
$$

其中 $\alpha \in (0, 1)$ 为单跳落入长尾的概率（如 `P95` 对应 $\alpha = 0.05$），$M$ 为独立串联跳数。

| 端到端关键路径（`E10-02` 6,000 次仿真） | 8 跳典型级联 | 4 跳原生 S2S | 工单 #1 破案结论 |
|---|---:|---:|---|
| 至少一跳撞 `P95` 尾概率 $1-0.95^M$ | **`33.7%`** | **`18.6%`** | 跳数翻倍，撞尾风险近乎翻倍 |
| 朴素逐跳中位和 $\sum \mathrm{P50}_i$ | `785 ms` | `295 ms` | 盯中位和会严重低估真实卡顿 |
| 端到端实测 `P50` / **`P95`** / **`P99`** | `803` / **`928`** / **`996 ms`** | `298` / **`344`** / **`372 ms`** | 8 跳级联 `P99` 直接贴脸 `1 s` 红线 |
| `<= 800 ms` / `<= 500 ms` SLA 达标率 | **`48.3%`**（`<= 800 ms`） | **`100%`**（`<= 500 ms`） | 单跳全绿灯，整线超半数违约 |

把 8 跳总抖动方差按占比拆开（$s_m^{\mathrm{var}} = \operatorname{Var}(L_m)/\operatorname{Var}(L_{\mathrm{V2V}})$），立刻锁定头号元凶：**`llm_ttft` 一家独吞 `47.1%` 总方差**，随后是 `asr_finalize`（`19.2%`）、`vad_semantic_eot`（`16.7%`）与 `tts_ttfb`（`12.3%`），前四项合占 **`95.3%`**，其余 4 跳仅占 `4.7%`——优化尾延迟一定要先刀砍这前四跳，别在占比不到 1% 的封包环节瞎折腾！注意式 `(10-4)` 有一条边界：当多跳受同一上游拥塞拖累（正协方差）或单跳存在冷启动双峰时，实际 `P99` 还会进一步飙升。

![图50 级联管线、优化投机管线与原生 S2S 端到端 V2V 延迟瀑布与分位尾部放大](../figures/fig50_ch10_v2v_latency_waterfall.png)

图 50 清晰画出工单 #1 的解药：左栏把传统级联 `785 ms` 经优化压到 `370 ms`、原生 S2S 压到 `295 ms`；右栏把紧贴 `1,000 ms` 卡顿红线的红曲线大幅推回左侧安全区。

<a name="sec-10-2-3"></a>

### 10.2.3 不放弃级联怎么砍掉 `300 ms`？投机抢跑与首短分句

强合规业务离不开级联管线，怎么把 8 跳延迟从 `800 ms` 砍进 `400 ms`？靠两招**时间重叠**（轮次触发侧详见[第 9 章 §9.2.2](09_full-duplex-dialogue.md#sec-9-2-2)）：

1. **投机预生成（`EagerEndOfTurn`）**：EOT（轮次结束检测）觉得用户大概率要说完了，不等静音窗走完就提前 $T_{\mathrm{lead}}$ 启动 LLM Prefill；若用户接着续说（虚警概率 $p_{\mathrm{res}}$），直接作废本次投机，只多付一点取消算力比 $r_{\mathrm{spec}}$：
   $$\Delta L_{\mathrm{eager}} = (1 - p_{\mathrm{res}})\min\!\left(T_{\mathrm{lead}},\, L_{\mathrm{TTFT}}\right), \qquad \kappa_{\mathrm{comp}} = 1 + p_{\mathrm{res}}\, r_{\mathrm{spec}} \tag{10-6}$$
   其中 $\Delta L_{\mathrm{eager}}$ 为净省等待时间、$\kappa_{\mathrm{comp}}$ 为算力倍率、$L_{\mathrm{TTFT}}$ 为首词延迟；代入 `E10-03`（$L_{\mathrm{TTFT}}=190\ \mathrm{ms},\ T_{\mathrm{lead}}=160\ \mathrm{ms},\ r_{\mathrm{spec}}=0.65$）：哪怕 `10%` 虚警率，也净省 **`144 ms`** 而算力仅多花 **`6.5%`**。切记铁律：**投机抢跑只准跑只读思考，不可在 EOT 最终落锤前触发任何扣款、发短信等写工具**！
2. **首短分句 + 后续整句切分**：LLM 流式吐词时别等整句 14 词写完再送 TTS——首块只攒 $N_1 = 4$ 词就立刻送给有状态流式 TTS 开口播报，趁着这 4 词长达 `1.5 s` 的播音掩护窗，后台从容算完剩下 10 词（耗时仅 `0.86 s`），首音瞬间提前 **`286 ms`** 且两段零卡顿衔接：
   $$\Delta L_{\mathrm{chunk}} = \frac{N_{\mathrm{sent}} - N_1}{r_{\mathrm{LLM}}}, \qquad T_{\mathrm{ready},2} \le \frac{N_1}{r_{\mathrm{spk}}} \tag{10-7}$$
   其中 $T_{\mathrm{ready},2} = (N_{\mathrm{sent}}-N_1)\left(\tfrac{1}{r_{\mathrm{LLM}}} + \tfrac{\mathrm{RTF}}{r_{\mathrm{spk}}}\right)$。

<a name="sec-10-2-4"></a>

### 10.2.4 丢包隐藏（PLC）与 `3.4 kHz` 擦音砖墙

工单 #1 与 #3 背后还潜伏着两类物理失真：**无线丢包喀哒声**与 **PSTN / 蓝牙 HFP `3.4 kHz` 擦音毁灭**。

- **自相关门控因果 PLC**：16 kHz 下每帧 `20 ms` 含 `320` 点，丢包时直接填零会在波形边界切出刺耳喀哒。因果 PLC 分清发声物理机制补帧：浊音（元音）靠声带周期振动，顺延上一个完整基音周期并淡出；清音（擦音）无周期，强行抄周期会产生金属哨音，只能从末样本指数平滑衰减（`E10-05` 将边界喀哒误差骤降 **`75.5%`**，真实人声试听达 **`98.3%`** 降幅、SNR 抬升 **`+9.9 dB`**）。现代 WebRTC 进一步叠加 **Opus DRED** 神经冗余，在 `20%` 丢包下仍能听清。
- **G.711 $\mu$-law 与 `3.4 kHz` 砖墙**：压扩（Companding）在零点把 8-bit 量化步长做细约 `46×`，让 `-32 dBFS` 轻声辅音 SQNR 暴涨 **`+17.5 dB`**（`E10-07`）；但电话网 `300～3400 Hz` 带通把 `4～8 kHz` 清擦音切得一干二净（留存 **`0%`**，`E10-06`），这正是电话和老蓝牙里 `"F"` 与 `"S"`、`"fifteen"` 与 `"sixteen"` 频繁混淆的物理元凶。

<details data-pdf-mode="open-compact"><summary>推导备忘：自相关门控因果 PLC 与 ITU-T G.711 μ-law 对数压扩（式 10-8、10-9）</summary>

1. **自相关门控因果 PLC（式 10-8）**：在丢包前历史帧上搜索最大归一化自相关 $\rho_{\max}$ 与基音周期 $\hat{T}_0$（连丢计数 $c \ge 1$，浊音门限 $\rho_{\mathrm{th}}=0.45$）：
   $$\rho(l) = \frac{\sum_{n} \tilde{x}[n]\,\tilde{x}[n+l]}{\sqrt{\sum_n \tilde{x}[n]^2 \sum_n \tilde{x}[n+l]^2}}, \qquad \hat{y}_{\mathrm{PLC}}[n] = \begin{cases} \gamma^{c-1}\left(1 - \beta_{\mathrm{plc}} \frac{n}{L_f}\right) x_{\mathrm{hist}}[n \bmod \hat{T}_0], & \rho_{\max} \ge \rho_{\mathrm{th}}, \\ \gamma_{\mathrm{uv}}^{c-1}\, x_{\mathrm{hist}}[-1]\, e^{-\alpha_{\mathrm{uv}} n / L_f}, & \rho_{\max} < \rho_{\mathrm{th}}. \end{cases} \tag{10-8}$$
2. **ITU-T G.711 $\mu$-law（式 10-9）**：取 $\mu = 255$，经对称中平 8-bit 量化 $Q_8[\cdot]$（$\mu \to 0^+$ 退回线性 PCM）：
   $$F(x) = \operatorname{sgn}(x)\frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)}, \qquad \hat{x} = F^{-1}(Q_8[F(x)]) = \operatorname{sgn}(\hat{y})\frac{(1 + \mu)^{|\hat{y}|} - 1}{\mu} \tag{10-9}$$

</details>

![图51 20 ms 丢包 PLC 修复、蓝牙 HFP 与 PSTN 3.4 kHz 窄带擦音频谱损失对比](../figures/fig51_ch10_plc_hfp_spectrum_loss.png)

图 51 左栏显示 `1%–5%` 弱网下无 PLC 垂直跌破 `PESQ = 3.0`，而 Opus DRED 扛到 `20%` 仍稳在 `3.25+`；右栏粉色擦音带直观露出 `3.4 kHz` 砖墙如何把高频清擦音一刀劈碎——窄带丢失的高频无法靠后期凭空捏造，必须靠电话域 ASR 微调、强制关键数字复核与宽带 G.722/Opus 协商前置预防。

---

<a name="sec-10-3"></a>

## 10.3 破案工单 #2 与 #3：实播安全事务闭环与客户端回声陷阱

网络畅通之后，翻开最让业务方抓狂的两张工单——**AI 产生“明明没说完却以为说完了”的记忆幻觉（工单 #2）**，以及 **外放自打断死循环（工单 #3）**。

<a name="sec-10-3-1"></a>

### 10.3.1 非阻塞异步工具调用、两级垫话与 MCP 时序约定

电话里死等 `2.5 s` 查航班等于掉线。成熟系统把时间轴拆成并行泳道：`t = 0` 后台异步发起 `search_flight`，`0.35 s` 前脑先播一级垫话“正在为您查明早十点航班”，若到 `2.0 s` 还没回来再播二级心跳“稍等，正在核对余票”，`2.6 s` 查单回包后等当前句子落地再无缝报出价格：

```text
时间轴 (s)     0.0      0.35                  2.0           2.6         3.0
               |--------|---------------------|-------------|-----------|
轨1 后台查库   [=== search_flight 异步查询 (0.0 -> 2.6 s) ===]=> 回包(WHEN_IDLE)
轨2 语音前脑   ..(沉默)..[1级垫话: 正在查航班]..[2级心跳: 核对余票]->[无缝报价格]
轨3 紧急风控   --------------------[若 1.1 s 触发风控警报]==> INTERRUPT 立停抢播
```

原生异步协议普遍为工具回包提供三档调度原语：**`INTERRUPT`**（风控或紧急状态立停抢播）、**`WHEN_IDLE`**（常规查单排队等句尾无缝接棒）与 **`SILENT`**（静默记入后台上下文如 CRM 备注）。通过开源 **MCP（模型上下文协议）** 对接外部业务系统时，务必守住三条时序约定：① 启动起呼握手期提前完成工具列表枚举；② 长查询按 `~0.35 s` 首垫话 + `~3.0 s` 心跳保活；③ 用户改口时配合 §10.1.3 的代际围栏丢弃过时回包。同时落实**三区实时 PII 脱敏**：ASR 后内联掩码证件/卡号再进上下文、RFC 4733 按键直连鉴权不入历史、落盘录音异步静音脱敏。

<a name="sec-10-3-2"></a>

### 10.3.2 破案工单 #2：实播回滚与“EOT + `played_ms` + 压缩/KV 驱逐”三元安全事务闭环

回到 **工单 #2（`INC-02`）**：为什么旅客明明在第 `2.15 s` 就插话打断了，AI 后来却一口咬定“6 位确认码已经念完了”？

原因极其简单粗暴：**现代流式 TTS 和原生 S2S 合成速度比人耳听音快 6 倍（$\mathrm{RTF} \approx 0.15$）**。一段长 `8.0 s`、含 `24` 个词（末尾带着 6 位确认码）的回复，云端只用了 **`1.2 s`** 就全部算完、写进了模型对话历史，并整包塞进客户端播放缓冲。旅客在 `2.15 s` 开口打断，客户端瞬间清空剩下的 `5.85 s` 未播缓冲；可服务端对话历史里，那段压根没传进旅客耳朵的 `18` 个词（占 `75%`！）依然稳稳躺着——这就是臭名昭著的**“幻影上下文（Phantom Context）”**！

要消灭幻影上下文，必须在打断瞬间按客户端真实已播时钟 $t_{\mathrm{play}} = t_{\mathrm{barge}} + t_{\mathrm{flush}}$ 裁剪历史。工程上有两把尺子：**毫秒级覆盖回滚**（如 OpenAI `conversation.item.truncate` 配 `audio_end_ms`，单字播过 $\theta_{\mathrm{cov}} = 50\%$ 即算入耳）和**块级签收回滚**（如 Twilio `mark` + `clear`，像快递按箱签收，整箱播完回执才算已听，开到一半的半箱保守作废）：

$$
\begin{aligned}
\mathcal{H}_{\mathrm{ms}}(t_{\mathrm{play}}) &= \left\{\, m \;\middle|\; \frac{\max\!\left(0,\,\min(t_{\mathrm{play}}, t_m^{\mathrm{end}}) - t_m^{\mathrm{start}}\right)}{t_m^{\mathrm{end}} - t_m^{\mathrm{start}}} \ge \theta_{\mathrm{cov}} \,\right\}, \\
\mathcal{H}_{\mathrm{mark}}(t_{\mathrm{play}}) &= \left\{\, m \;\middle|\; \max_{k:\,\mathrm{mark}(k)=\mathrm{mark}(m)} t_k^{\mathrm{end}} \le t_{\mathrm{play}} \,\right\}.
\end{aligned} \tag{10-10}
$$

其中 $t_{\mathrm{play}}$ 为客户端实播时钟，$[t_m^{\mathrm{start}}, t_m^{\mathrm{end}}]$ 为第 $m$ 词播放起止时刻，$\theta_{\mathrm{cov}} \in (0, 1]$ 为单字入耳覆盖阈值（默认 `0.5`）。顺带用**打断 TTS 浪费比**量化预缓冲越快带来的计费损耗（`E10-09` 中 `24` 词 `110` 字符在 `2.15 s` 被打断，仅实听前 `6` 词 `34` 字符，按箱保守仅保 `4` 词，浪费比高达 `(110-34)/34 = 223.5%`！）：

$$
\eta_{\mathrm{waste}} = \frac{C_{\mathrm{synth}} - C_{\mathrm{heard}}}{C_{\mathrm{heard}}} \tag{10-11}
$$

其中 $C_{\mathrm{synth}}$ 为服务端已合成字符总数，$C_{\mathrm{heard}}$ 为客户端按实播时钟确认入耳的字符数。

#### Case-02：实战 JSON Diff 走查（AI 已生成 22 字、用户在第 8 字抢话）

设当前轮次 `turn_id = 14`，流式 TTS 在 `1.1 s` 内已生成 22 字全句（“您的航班已改签周三上午十点，六位确认码八三九二零一。”，总长 `6.6 s`，均速 `300 ms/字`）。用户在第 8 字末（客户端回报 `played_ms = 2,420 ms`）插话“不对，改周四下午！”。按式 `(10-10)` 词级覆盖阈值 $\theta_{\mathrm{cov}} = 50\%$，第 8 字“三”止于 `2,400 ms` 保留，第 9 字“上”仅播 `20 / 300 = 6.7% < 50%` 裁除，同时递增 `turn_id = 15` 拦截旧代际 MCP 回调重入：

```diff
--- before_rollback (未回滚 · 遗留 14 字幻影上下文)
+++ after_rollback  (按 played_ms=2420 ms 词级截断 + turn_id=15 幂等围栏)
 {
-  "turn_id": 14,
+  "turn_id": 15,
   "messages": [
     {"role": "user", "content": "帮我把航班改到周三上午"},
-    {"role": "assistant",
-     "content": "您的航班已改签周三上午十点，六位确认码八三九二零一。", "truncated": false}
+    {"role": "assistant", "content": "您的航班已改签周三", "truncated": true, "played_ms": 2420},
+    {"role": "user", "content": "不对，改周四下午！"}
   ],
+  "late_mcp_callback": {
+    "tool": "issue_boarding_pass", "call_turn_id": 14, "idempotency_key": "bk-14",
+    "action": "DROP_STALE_GEN (14 != 15)"
+  }
 }
```

> **双声道抢话实听挂接**：请佩戴耳机试听实存双声道场景音轨 [duplex_bargein_yield_stereo.wav](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav)（`16 kHz` 立体声，`6.67 s`），左声道为旅客抢话插断、右声道为助手播报中途退让静音，对照听辨“客户端急停停播 → 回报 `played_ms` → 服务端截断未播尾部”的物理时间边界。
>
> 注意两处实战暗坑：① Twilio 发 `clear` 后也会把清掉的待处理 `mark` 回发回来，必须在发 `clear` 前冻结已签收连续前缀；② 如果 TTS 不吐词级时间戳而按字符数粗暴线性插值，语速起伏能把确认码位置拉偏 `150～300 ms`，切歪关键数字。

#### 必守架构铁律：EOT + `played_ms` 打断回滚 + 上下文压缩/摘要与 KV 驱逐（三元安全事务闭环）

只做完式 `(10-10)` 截断，还只赢了一半。在 20～40 轮的长通话里，线上系统同时跑着三台会改写记忆的机器：**① EOT 打断仲裁器**、**② `played_ms` 实播回滚器**，以及为了压住显存和 $O(K^2)$ 账单而运行的 **③ 上下文压缩/摘要与 KV Cache 驱逐器**。

如果把这三件事写成互不协调的异步回调，长通话里就会爆出比普通幻影上下文更隐蔽的**“永久记忆投毒事故”**——试想：系统刚生成完含确认码的 8 秒回复，尚未播完，后台滑窗压缩协程抢先触发，把整段包含未播确认码的回复总结成一句永久摘要“已告知旅客确认码 839201”并驱逐了原音频 KV；半秒后旅客插话打断，哪怕你随后按 `played_ms` 删掉了原对话气泡，那句写进永久摘要的谎言再也洗不掉了！

因此，生产级 Voice Agent 必须把三者焊死成一条**严格串行、绝不可倒序的三元安全事务闭环**：

```text
[1. EOT / 打断落锤] ──▶ 冻结播放 & 暂停后台压缩协程 (Lock & Flush)
        │
        ▼
[2. played_ms 实播回滚] ──▶ 裁除未播幻影 + 递增工具代际
                            ──▶ 推进不可逆 Commit Barrier (提交栅栏)
        │
        ▼  (仅对 Commit Barrier 之前的已确认历史开放!)
[3. 压缩 / 摘要 & KV 驱逐] ──▶ 历史高码率音频转写降维
                              ──▶ 结构化事实摘要
                              ──▶ 驱逐旧段 KV (保留钉住前缀)
```

这条三元事务闭环由三条不可违反的工程不变量组成：

1. **先锁定再截断（EOT $\to$ Lock）**：用户开口经 EOT/打断仲裁确认后，第一动作是停播、向客户端采样最终 `played_ms`（或冻结已签收 `mark` 前缀），并向后台上下文压缩器加写锁，阻止任何并发摘要或滑窗裁剪触碰当前活跃轮次。
2. **先实播回滚定 Commit Barrier（提交栅栏）**：严格按式 `(10-10)` 截断未入耳的幻影文本与未播音频缓冲，同步递增代际围栏作废旧工具回包，将经客户端确认已播完的边界推进为全局只读的 **Commit Barrier**。**未越过 Commit Barrier 的“未播确认缓冲”处于未提交态（Uncommitted），不得参与永久摘要、向量入库或持久化记忆抽提**。
3. **栅栏后原子执行降维、摘要与 KV 驱逐（Compact & Evict）**：只有在 Commit Barrier 确立之后，才允许对栅栏之前已经彻底落袋的陈旧轮次执行三步瘦身——先把昂贵的原始音频 token 降维替换为紧凑文本转写（按需附带 `[情绪:焦急]` 等少量副语言标签）；再将更早期轮次提炼为结构化事实摘要（订单号、改签日期、约束条件）；最后同步驱逐对应旧段的显存 KV Cache（同时保留钉住的系统提示前缀），既保住前缀缓存命中率，又杜绝脏记忆固化。

下表对照顺序颠倒的三种典型线上惨案，供代码评审逐项核验：

| 违反顺序的错误实现 | 触发的真实线上事故 | 三元事务防线如何根治 |
|---|---|---|
| **先摘要 / 压窗，后做 `played_ms` 回滚** | 未播出的确认码被永久写进摘要或长期记忆，后续再也洗不掉 | 强制 Commit Barrier 先行，不对未播缓冲做永久摘要 |
| **只驱逐显存 KV，不做历史音频转写降维** | 下轮重算被迫重喂全量原始音频，延迟与账单瞬间暴涨 | 栅栏后将“音频转写降维 + 摘要 + KV 驱逐”绑定为同一提交点 |
| **流式播报期并发跑无锁滑窗裁剪** | 与打断回滚竞态切坏轮次边界，导致角色错位或工具回包失配 | EOT 触发写锁暂停压缩，待回滚落锤再唤醒压缩协程 |

![图120 打断后按已播毫秒回滚上下文的状态机与幻影 token 清除流程](../figures/fig120_concept_bargein_rollback_state.png)

图 120 上栏把 `4.0 s` 播报在 `1,600 ms` 被打断的四步回滚流程画成闭环（清除 `60%` 未播幻影），下栏则无缝引出工单 #3 的物理祸根——浏览器里那根切断 AEC 参考的错误音频连线。

<a name="sec-10-3-3"></a>

### 10.3.3 破案工单 #3：Chromium Bug 687574、NLMS 回声消除与蓝牙窄带暗礁

翻开 **工单 #3（`INC-03`）**：为什么笔记本一开外放，AI 就在安静房间里自己打断自己？

先把浏览器音频栈想成一家**三岗分工的餐厅**：**UI 主线程**是大堂服务员（只画界面，不碰音频运算）；**Web Worker** 是后台配菜员（管网络收发与抗混叠重采样）；**`AudioWorklet`** 是高优先级灶台主厨（`48 kHz` 固定 `128` 样本量子约 `2.67 ms`，`process()` 内零临时堆分配）。务必淘汰阻塞主线程的废弃 `ScriptProcessorNode`，在 Worker 与 Worklet 间用 `SharedArrayBuffer + Atomics` 无锁环形队列传数据，并在用户点击手势内同步调用 `await audioCtx.resume()` 避开 iOS Safari 挂起死锁。

而工单 #3 的真凶，是把 `AudioWorklet` 直接连到了 `audioContext.destination`——这会瞬间踩爆经典的 **Chromium Bug 687574**：浏览器内置 `libwebrtc` AEC3 根本拿不到 WebAudio 的播放参考流（`ERLE ≈ 0 dB`），外放只要有 5% 声波漏回麦克风，就会把 VAD 击穿，触发**自我打断死循环**！修法只有两条：首选原生 WebRTC `RTCPeerConnection` 音轨，或者把 WebAudio 输出接入 `MediaStreamAudioDestinationNode` 并绑定到一个隐藏但**不可静音（`muted = false`）**的 `<audio>` 元素。

底层回声消除器靠**归一化最小均方（NLMS）**自适应滤波器 $\mathbf{w}[n]$ 实时逼近扬声器到麦克风的房间冲激响应 $\mathbf{h}$，从麦采信号 $d[n]$ 中扣掉预测回声（全书客户端 AEC 推导唯一归口于此，`E10-08`）：

$$
e[n] = d[n] - \mathbf{w}^\top[n]\,\mathbf{x}[n], \qquad \mathbf{w}[n+1] = \mathbf{w}[n] + \frac{\mu_{\mathrm{step}}}{\|\mathbf{x}[n]\|_2^2 + \varepsilon}\, e[n]\,\mathbf{x}[n] \tag{10-12}
$$

其中 $\mathbf{w}[n]$ 为滤波器权向量、$\mathbf{x}[n]$ 为远端播音参考向量、$d[n]$ 为麦克风采集信号、$\mu_{\mathrm{step}}$ 为步长、$\varepsilon$ 为防除零微项：$\mathbf{w}^\top[n]\mathbf{x}[n]$ 是预测回声，减掉后残差 $e[n]$ 只剩近端人声；沿 $e[n]\mathbf{x}[n]$ 方向调权逼近真实房间响应；除以参考能量 $\|\mathbf{x}[n]\|_2^2 + \varepsilon$ 防止对方大声说话时更新步子迈太大而震荡，同时避免静音除零（严格收敛条件 $0 < \mu_{\mathrm{step}} < 2$，生产常取 `0.15～0.60`）。

但一旦进入**双讲（用户边听边插话）**，大声近端人声 $s[n]$ 会混进残差 $e[n]$，把好不容易学准的滤波器权重一步冲爆！拿单抽头通道 $h=0.5,\ \mu=0.5,\ x=1$ 心算即可见分晓：前 3 步纯回声下权重从 `0` 稳步收敛到 `0.44` 逼近 `0.5`；第 4 步用户突然大喊 $s=2.0$，不冻结的话权重瞬间冲飞到 `1.47` 彻底毁掉滤波器；加上 **Geigel 双讲检测器（DTD）** 立刻冻结更新，权重稳稳守在 `0.44`！断掉 AEC 参考后，在 `E10-08` 合成探针（`echo_gain = 0.40`）下纯播音段 **`53.2%`** 误触发自打断，而在真实双讲音轨 `ch12_aec_echo_bleed.wav`（`echo_gain = 0.52`）下高达 **`88.1%`**（`59/67` 帧）误触发；接入 `22 dB` AEC3 后误打断清零（48 抽头 NLMS 稳态达 `29.1 dB` ERLE；注意冷启动前 `2～5 s` 需有效播音收敛，开场白前 `1.5 s` 应适当抬高打断门限，强非线性外放可串联轻量 `DTLN-aec`）。

工单 #3 的后半段——“一戴蓝牙耳机就听不清数字”——源于经典蓝牙的协议割裂：听音乐走高清单向 **A2DP（`44.1/48 kHz`）**，只要一开蓝牙麦克风，系统立刻强制切入单声道 **HFP** 免提通话模式：

| 蓝牙通话协议 | 有效频带 | 典型协议栈延迟 | 对语音智能体的冲击 |
|---|---|---|---|
| **HFP 1.5（CVSD）** | `8 kHz` · `300～3400 Hz` | `100～200 ms` | 罐头音 + 擦音归零，数字和拼读错词暴涨 |
| **HFP 1.6～1.8（mSBC）** | `16 kHz` · `50～7000 Hz` | `80～150 ms+` | 可懂度可用，高频精细谐波受损 |
| **LE Audio / HFP 1.9（LC3-SWB）** | `32～48 kHz` · 至 `16 kHz` | **`20～30 ms`** | 近透明音质与优秀 PLC，跨端普及仍在推进 |

移动端还须牢记两坑：**iOS** 启用硬件 AEC 必须把 `AVAudioSession` 设为 `.playAndRecord + .voiceChat + .defaultToSpeaker`（改 `.default` 会静默关闭硬件 AEC），WKWebView 切音轨应销毁重建 `MediaStream`；**Android** 部分厂商 ROM 在 `MODE_IN_COMMUNICATION` 下会把近端大声插话误作回声静音，常需原生音频桥接。

**3 组必听失真现场打卡（6 段 `16 kHz` 共享增益真实人声对照，试听前请调低音量）**：

| 失真场景与试听音频 | 核心听觉与定量结论 |
|---|---|
| **基准**：[ch12_clean_16k_wideband.wav](../codes/chapters/ch12/audio/ch12_clean_16k_wideband.wav) | `16 kHz` 清晰宽带女声，高频擦音占比 `15.6%` |
| **打卡 1 · 丢包修复**：[ch12_loss5_zerofill.wav](../codes/chapters/ch12/audio/ch12_loss5_zerofill.wav) vs [ch12_loss5_linear_plc.wav](../codes/chapters/ch12/audio/ch12_loss5_linear_plc.wav) | `5%` 突发丢包下，因果线性 PLC 将喀哒误差暴降 **`98.3%`**、SNR 抬升 **`+9.9 dB`**（`17.5 → 27.3 dB`） |
| **打卡 2 · 窄带砖墙**：[ch12_bluetooth_hfp_cvsd_8k.wav](../codes/chapters/ch12/audio/ch12_bluetooth_hfp_cvsd_8k.wav) / [ch12_pstn_g711_mulaw_3k4.wav](../codes/chapters/ch12/audio/ch12_pstn_g711_mulaw_3k4.wav) | 蓝牙 HFP CVSD 与 PSTN `3.4 kHz` 切光高频，擦音留存 **`0%`**，人声瞬间发闷 |
| **打卡 3 · 浏览器自断**：[ch12_aec_echo_bleed.wav](../codes/chapters/ch12/audio/ch12_aec_echo_bleed.wav) | 重现 Chromium Bug 687574 外放漏麦现场：真实音轨（`echo_gain = 0.52`）纯播音段 **`88.1%`**（`59/67` 帧）误打断（对照 `E10-08` `echo_gain = 0.40` 探针 `53.2%`） |

![图 10-SVG 浏览器 AEC / 蓝牙 HFP 排坑与多轮 O(K^2) 成本滑窗削顶](../figures/svg/svg_ch10_browser_aec_pitfalls.svg)

图 10-SVG 上栏把工单 #3 的浏览器改线与蓝牙窄带双坑一图收净，下栏则顺势拉开财务账本的大幕——多轮通话上下文如果不做滑窗削顶，账单会怎样呈二次方飙升？

---

<a name="sec-10-4"></a>

## 10.4 无量纲三轨成本经济学与小学整数回本账

技术工单全线清零后，最后一道门槛落在单位经济学上。厂商的实时挂牌价、促销窗口与旧模型退市日历每隔几个月就会洗牌，绝不该焊死在教科书正文里——**全部实时商业单价、主流供应商费率对比与 API 退市倒计时，请统一前往 [全景生态看板（`ecosystem.html`）Tab 2](../site/ecosystem.html#tab-pricing) 与 [Lab 4 第 04 板块](../assets/readme/lab/lab04_duplex_latency_bargein.html) 实时核算**。本节聚焦三条永不过时的底层计费物理规律：**非对称模态结构**、**多轮音频 $O(K^2)$ 复利**，以及**自建 GPU 带宽墙与回本门槛**。

<a name="sec-10-4-1"></a>

### 10.4.1 级联管线的非对称账单结构

拿一通标准 **5 分钟、10 轮** 的企业客服通话做基准模板：每轮 `30 s`（用户说 `40%` + 智能体说 `40%` + 静音 `20%`），文本系统提示 $P_0 = 1{,}000$ token、每轮对话增量 $\Delta_{\mathrm{txt}} = 100$ token。级联管线的每分钟全链路成本由四个计费尺度完全不同的环节相加而成（`E10-12`）：

$$
\begin{aligned}
I_{\mathrm{txt}}(K) &= K P_0 + \frac{K(K-1)}{2}\,\Delta_{\mathrm{txt}}, \\
c_{\mathrm{casc}} &= c_{\mathrm{STT}} + \frac{I_{\mathrm{unc}}\, p_{\mathrm{in}} + I_{\mathrm{cac}}\, p_{\mathrm{cac}} + O_{\mathrm{txt}}\, p_{\mathrm{out}}}{10^6\, T_{\mathrm{call}}} + \frac{\rho_{\mathrm{talk}}\, R_{\mathrm{char}}\,(1 + \eta_{\mathrm{waste}})}{1000}\, p_{\mathrm{TTS}} + c_{\mathrm{trans}}.
\end{aligned} \tag{10-13}
$$

其中 $K$ 为对话轮数，$I_{\mathrm{unc}}, I_{\mathrm{cac}}, O_{\mathrm{txt}}$ 为未缓存输入、缓存输入与输出文本量，$T_{\mathrm{call}}$ 为通话时长（分钟），$c_{\mathrm{STT}}, c_{\mathrm{trans}}$ 为流式识别与传输单价，$p_{\mathrm{in}}, p_{\mathrm{cac}}, p_{\mathrm{out}}, p_{\mathrm{TTS}}$ 为对应单价，$\rho_{\mathrm{talk}}$ 与 $R_{\mathrm{char}}$ 为助手开口占比与每分钟语速。套进真实通话结构算完比例，绝大多数第一次做语音产品的 LLM 工程师都会大吃一惊：

- **最便宜的反而是文本 LLM（往往不到账单的 `2%`）**：哪怕 10 轮累计 `14,500` 输入 token，大部分命中前缀缓存后费用微乎其微。
- **绝对大头是流式 TTS（占 `45%～65%`）**：按合成字符计费，外加高频打断带来的 `20%～35%` 预缓冲浪费（式 `10-11`），把预缓冲压紧比死抠 LLM 词数省钱得多。
- **两大隐形收费项是流式 STT 与 PSTN 电话中继**：流式 STT 通常按**连接总时长（含静音与坐席等待）**而非有效开口时长计费，电话中继则往往是仅次于 TTS 的第二大支出项。

<a name="sec-10-4-2"></a>

### 10.4.2 商业 API 三轨计费模型与 $O(K^2)$ 多轮复利

进入原生语音大模型时代，全行业收敛出**三条独立计费轨道**：

- **轨道一：Token + 前缀缓存制**（按输入/输出音频与文本 token 计价，依赖隐式或显式前缀缓存压平重复历史）；
- **轨道二：按秒线性全双工制**（直接按通话分钟与待机分钟线性计费，根除多轮二次方爬坡，复杂思考另计后台推理）；
- **轨道三：自建 GPU 集群摊销**（见下节 HBM 带宽墙与小学整数回本账）。

为什么轨道一在没有高比例缓存或滑窗压缩时，长通话账单会失控暴涨？因为每轮新增音频 $\Delta_{\mathrm{hist}} = \delta_{\mathrm{in}} + \delta_{\mathrm{out}}$ 沉淀进上下文后，第 $k$ 轮都要把前面 $k-1$ 轮全部重算一遍——4 轮重送 `0+1+2+3 = 6` 份，10 轮重送 `45` 份，40 轮狂飙到 **`780` 份**，精确服从等差三角公式（`E10-13`）：

$$
I_{\mathrm{audio}}(K) = \underbrace{K\,\delta_{\mathrm{in}}}_{\text{fresh audio in}} + \underbrace{\sum_{k=1}^{K}(k-1)\,\Delta_{\mathrm{hist}}}_{\text{re-sent audio history}} = K\,\delta_{\mathrm{in}} + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}} \tag{10-14}
$$

其中 $\delta_{\mathrm{in}}$ 为每轮新输入音频 token 数，$\Delta_{\mathrm{hist}} = \delta_{\mathrm{in}} + \delta_{\mathrm{out}}$ 为每轮沉淀进上下文的音频增量。引入前缀缓存失效系数 $\xi \in [0, 1]$（`0` 为全程命中、`1` 为全程击穿失效），整通 $K$ 轮音频费用写为：

$$
C_{\mathrm{audio}}(K;\,\xi) = \frac{1}{10^6}\!\left[ K\left(\delta_{\mathrm{in}} p_{\mathrm{in}} + \delta_{\mathrm{out}} p_{\mathrm{out}}\right) + \frac{K(K-1)}{2}\,\Delta_{\mathrm{hist}}\,\Big((1-\xi)p_{\mathrm{cac}} + \xi\, p_{\mathrm{in}}\Big) \right] \tag{10-15}
$$

其中 $p_{\mathrm{in}}, p_{\mathrm{cac}}, p_{\mathrm{out}}$ 依次为音频未缓存输入、缓存命中输入与输出单价（美元/百万 token）。这条公式藏着一条线上最昂贵的低级 Bug：**只要有工程师随手把实时变动的系统时间戳塞进了系统提示词开头，前缀哈希每轮失效（$\xi$ 从 `0` 跳成 `1`），10 轮通话单价瞬间暴涨 `3.5×`，如果再切碎成 25 轮更会飙升近 `8×`**！

对于无高比例前缀缓存的接口或超长通话，必须结合 §10.3.2 的 Commit Barrier 开启**滑窗削顶（`contextWindowCompression`）**：历史涨到触发上限 $W_{\mathrm{trig}}$（第 $K_c = \lfloor(W_{\mathrm{trig}}-P_0)/\Delta_{\mathrm{hist}}\rfloor + 1$ 轮）就裁回保留窗 $W_{\mathrm{win}}$，把二次方重算强行拍平成线性上界（`E10-14` 在 40 轮中将历史重算从 `81.9 万` token 压到 `52.7 万` token，直省 **`32%`** 全口径费用）：

$$
I_{\mathrm{hist}}^{\mathrm{comp}}(K) \le \frac{K_c(K_c-1)}{2}\,\Delta_{\mathrm{hist}} + (K - K_c)\,(W_{\mathrm{trig}} - P_0), \qquad K > K_c \tag{10-16}
$$

其中 $K_c$ 为首次触达滑窗上限 $W_{\mathrm{trig}}$ 的轮次，$P_0$ 为固定系统提示词长度。

![图52 三轨计费演化曲线（无缓存 O(K²) 警示虚线、95% 隐式缓存近线性实线与按秒平价水平线）及单位成本形态对比](../figures/fig52_ch10_quadratic_billing_curves.png)

图 52 直观呈现了三种商业计费曲线的形态分叉：无缓存或缓存失效时（虚线）随轮数 $K$ 陡峭上扬；高比例前缀缓存（深绿与金色实线）把斜率显著压平；而按秒线性计费（顶部水平线）彻底免疫轮数增长。具体最新挂牌单价与三轨交互对比，统一在 [ecosystem.html Tab 2](../site/ecosystem.html#tab-pricing) 或下方 Lab 4 中按当前费率动态测算。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1" data-sim-title="Lab 4 互动微模拟器：Voice Agent 三轨成本计算器与双 H100 盈亏平衡">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 4 三轨成本计算器与双 H100 保底地板实验室（滚至第 04 板块）
      <span class="sim-embed-sub">拖动月通话量 M、对话轮数 K 与缓存命中状态，实时对比 Token 制、按秒制与双卡 HA 自建回本拐点</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-10-4-3"></a>

### 10.4.3 轨道三：自建 GPU 带宽墙、恒亏边界与小学整数回本账

很多团队算自建成本时，习惯把显卡小时租金直接除以纸面最大并发，算出一个诱人的“地板价”就冲动自建，上线三个月才发现越跑越亏。真实自建必须先过**显存带宽墙**和**峰谷热备底费**两道硬账。

流式语音解码每推进一步都要把整套权重 $W_{\mathrm{model}}$ 从 HBM 显存完整搬进计算核心，属于典型的**显存带宽受限**（完整 Roofline 推导见[第 14 章 §14.1](14_streaming-serving-edge.md#sec-14-1)）。单步读权重时间下限直接受限于峰值带宽 $B_{\mathrm{HBM}}$ 与有效带宽比 $\eta_{\mathrm{bw}}$：

$$
t_{\mathrm{read}} = \frac{W_{\mathrm{model}}}{\eta_{\mathrm{bw}}\, B_{\mathrm{HBM}}} \tag{10-17}
$$

其中 $W_{\mathrm{model}}$ 为单步需搬运的权重总量，$B_{\mathrm{HBM}}$ 为高带宽显存峰值带宽，$\eta_{\mathrm{bw}} \in (0, 1]$ 为有效带宽利用率。把昼夜峰谷有效利用率 $U_{\mathrm{eff}}$（真实话务峰谷比 `3:1～5:1`，全天利用率仅约 `35%`）、跨区高可用双卡保底月费 $H_{\mathrm{HA}} = 730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}$ 与基础设施运维月费 $F_{\mathrm{ops}}$ 全部算齐，月通话量 $M$ 下的自建单分钟总价与盈亏平衡月量 $M^*$ 满足（`E10-15`）：

$$
\begin{aligned}
c_{\mathrm{self}}(M) &= \max\!\left(\frac{C_{\mathrm{GPU}}}{60\, K_{\max}(\mathrm{SLA})\, U_{\mathrm{eff}}},\; \frac{730\, N_{\mathrm{HA}}\, C_{\mathrm{GPU}}}{M}\right) + c_{\mathrm{trans}} + \frac{F_{\mathrm{ops}}}{M}, \\
M^* &= \max\!\left(\frac{F_{\mathrm{ops}}}{c_{\mathrm{API}}-c_{\mathrm{comp}}-c_{\mathrm{trans}}},\; \frac{F_{\mathrm{ops}}+H_{\mathrm{HA}}}{c_{\mathrm{API}}-c_{\mathrm{trans}}}\right),\qquad c_{\mathrm{API}}>c_{\mathrm{comp}}+c_{\mathrm{trans}}.
\end{aligned} \tag{10-18}
$$

其中 $C_{\mathrm{GPU}}$ 为单卡小时租金、$K_{\max}(\mathrm{SLA})$ 为单卡达标最大并发、$N_{\mathrm{HA}}$ 为高可用保底卡数、$c_{\mathrm{comp}}$ 与 $c_{\mathrm{trans}}$ 为按量算力与传输单价、$c_{\mathrm{API}}$ 为对标商业 API 单分钟价。式 `(10-18)` 给出两条让架构师瞬间清醒的铁律：

1. **恒亏边界（$c_{\mathrm{API}} \le c_{\mathrm{comp}} + c_{\mathrm{trans}}$）**：如果单卡并发太低导致按量纯算力加上传输就已经贵过商业 API，分母非正，回本点 $M^* = +\infty$——**跑得越多亏得越多**！这正是未量化 FP16 连续全双工的致命陷阱：静音期也要按固定帧率搬运 7B 主干加 16 步深度码本，单卡 H100 安全上限只有约 `4～5` 路，直接跌进恒亏区；唯有切到解耦 FP8 量化加空闲监听连续批处理（如 `vLLM-Omni`），把单卡并发推上 `~42` 路（提速近 `10×`），纯算力才被打成一折、跨出恒亏泥潭。
2. **小学整数回本账**：跨出恒亏区之后，月通话量还喂不饱两张热备卡时，算力支出已被固定月费买断，分摊账目就是一道小学生都能口算的除法——
   > **月固定费（双卡热备硬件 + 专职运维）约 `$20,000` ÷ 相对商业 API 每分钟净省约 `$0.03` $\approx$ `67 万分钟/月`！**
   > （折合全天平均约 `15` 路、晚高峰约 `50` 路并发；具体精确敏感度与无冗余分摊口径可在 [ecosystem.html Tab 2](../site/ecosystem.html#tab-pricing) 与 `E10-15` 自由代入当前云价复算。）

低于这条回本线（例如月通话量只有 `5 万分钟` 的初创团队），单是双卡高可用底费就能把单分钟成本顶破天，财务上绝不该自建；金融、医疗与政务机构在低通话量下坚持私有化，驱动力是合规不出境、垂直微调或规避外部单点停服，而非账面省钱。

![图53 自建 H100 FP16 与解耦 FP8 vLLM-Omni 随月分钟数演化的盈亏平衡曲线](../figures/fig53_ch10_selfhost_breakeven_scale.png)

图 53 左栏画出两条命运截然不同的曲线：FP16 连续全双工卡死在恒亏地板之上，而 FP8 解耦批处理随月量扩张顺次击穿商业档位；右栏直观证明，正是单卡并发从 `4.5` 路跃升到 `42` 路把边际算力打折了近十倍。

---

<a name="sec-10-5"></a>

## 10.5 `[★★ 进阶选读]` `<100 ms` 持久化记忆与双声道取证闭环

把单通电话的延迟、事务、回声和成本全部对齐后，长治久安的最后两块拼图是**不拖慢首音的跨会话记忆**，以及**抓出服务端盲区的 4 层自动化语音 QA**。*Mind the Gap!*（`arXiv:2502.15919`）实证表明，静态文本基准对真实语音交互偏好的预测力有限，线上发版必须走真音频双声道回归。

![图121 Voice Agent 4 层自动化语音 QA 金字塔与双声道取证反馈回路](../figures/fig121_concept_voice_agent_4tier_qa.png)

图 121 把质量保障排成成本逐级上升的四层金字塔（底层文本与本地合成音频 CI 零 API 费，发版前跑弱网带噪对抗仿真，线上由边缘双声道同钟录制抓出 OTel 看不见的缓冲盲区），底部的绿箭头再把脱敏后的线上事故切片直接固化为永久回归夹具，杜绝同类工单二进宫。

<details data-pdf-mode="open-compact"><summary>进阶实务：&lt;100 ms 投机记忆预取、合规红线与双声道取证方程（式 10-19 ～ 10-21）</summary>

#### 1. 四步把记忆检索压进 `<100 ms`（`E10-16`）

无论底层选用 Mem0、时态知识图谱 Zep/Graphiti（`2501.13956`）还是分层调页 Letta（`2310.08560`），语音场景都不能在用户闭嘴后才发起 `150+ ms` 同步查库。工程解法靠四步协同：① **起呼振铃期预热**加载画像与未结工单；② **边缘 KV 偏好槽**（`<5 ms` 读语速语种）；③ **异步事后抽提**（落库零阻塞）；④ **部分 STT 投机预取**——流式 ASR 吐出稳定前半句时提前 $T_{\mathrm{lead}}$ 并行检索，命中后仅花本地内存直读 $L_{\mathrm{ram}} \approx 1\ \mathrm{ms}$：

$$
\mathbb{E}\!\left[L_{\mathrm{mem,eff}}\right] = p_{\mathrm{hit}}\,\max\!\left(L_{\mathrm{ram}},\; L_{\mathrm{query}} - T_{\mathrm{lead}}\right) + (1 - p_{\mathrm{hit}})\, L_{\mathrm{query}} \tag{10-19}
$$

取 $L_{\mathrm{query}}=155\ \mathrm{ms},\ T_{\mathrm{lead}}=450\ \mathrm{ms},\ L_{\mathrm{ram}}=1\ \mathrm{ms}$，预取命中率达 `85%` 时同步等待均值压至 **`24 ms`**（`100 ms` 达标率 `86%`）。前沿 Voice RAG（`VoiceAgentRAG` `2603.02206`、`SpeechRAG` `2412.16500`、`WavRAG` `2502.14727`）进一步探索免转写音频直检。**声纹合规红线**：采集声纹向量识别回头客即触发受监管生物识别合规（伊利诺伊 BIPA 书面授权与销毁周期、GDPR 明示同意与衍生向量级联删除、EU AI Act 职场情绪推断禁令与合成语音身份披露/水印，完整治理详见[第 16 章](16_safety-watermarking-privacy.md)）。

#### 2. 回馈词/打断分离记分与双声道独立裁判（`E10-17`、`E10-18`）

发版前对抗仿真（Tier 3）必须把“轻应嗯嗯误停率 $\mathrm{FSR}_{\mathrm{bc}}$”与“真实插话召回率 $\mathrm{TPR}_{\mathrm{bi}}$”分拆计分（`E10-17` 阈值 `0.55` 兼得 `5.0%` 误停与 `96.5%` 真打断召回）：

$$
\mathrm{FSR}_{\mathrm{bc}}(\theta_{\mathrm{int}}) = \frac{1}{N_{\mathrm{bc}}}\sum_{i=1}^{N_{\mathrm{bc}}}\mathbb{I}\!\left[s_i^{\mathrm{bc}} \ge \theta_{\mathrm{int}}\right], \qquad \mathrm{TPR}_{\mathrm{bi}}(\theta_{\mathrm{int}}) = \frac{1}{N_{\mathrm{bi}}}\sum_{j=1}^{N_{\mathrm{bi}}}\mathbb{I}\!\left[s_j^{\mathrm{bi}} \ge \theta_{\mathrm{int}}\right] \tag{10-20}
$$

服务端 OTel 追踪看不到公网传输、客户端抖动缓冲与声卡渲染。边缘桥接层同钟录制左轨 `Ch0`（用户上行）与右轨 `Ch1`（助手下行实播），用 `10 ms` 帧移能量裁判直接量出物理真值与服务端盲区 $\Delta_{\mathrm{blind}}$：

$$
\begin{aligned}
L_{\mathrm{V2V}}^{\mathrm{true}} &= t_{\mathrm{on}}^{(\mathrm{Ch1},\,1)} - t_{\mathrm{off}}^{(\mathrm{Ch0},\,1)}, \qquad
\Delta_{\mathrm{blind}} = L_{\mathrm{V2V}}^{\mathrm{true}} - L_{\mathrm{V2V}}^{\mathrm{OTel}}, \\
T_{\mathrm{barge}}^{\mathrm{true}} &= t_{\mathrm{off}}^{(\mathrm{Ch1},\,1)} - t_{\mathrm{on}}^{(\mathrm{Ch0},\,2)}, \qquad
T_{\mathrm{ovl}} = \Delta t_{\mathrm{hop}} \sum_{m} \mathbb{I}\!\left[E_m^{(\mathrm{Ch0})} \ge \theta_E \;\land\; E_m^{(\mathrm{Ch1})} \ge \theta_E\right].
\end{aligned} \tag{10-21}
$$

在 `E10-18` 双声道标尺上，真实首音 `560 ms` 减去服务端上报 `450 ms`，一眼钉出 **`110 ms`** 的客户端隐藏缓冲盲区，同时量出真实打断停播 `220 ms` 与双讲重叠 `220 ms`。

</details>

<a id="omni-mini-7"></a>

> **Omni-Mini 零 GPU 贯通站 7 / 9（Day 10 里程碑 · `played_ms` 幻影上下文回滚 → 直通 HB-07 Stage A）**：承接 [站 6](09_full-duplex-dialogue.md#omni-mini-6)，一键核验 `.venv/bin/python -m codes.chapters.ch12.chapter12_experiments --exercise E10-09`，在 `codes/chapters/ch12/student/stubs.py` 补全 `todo_e12_01_v2v_latency_budget` 与 `todo_e12_09_played_ms_context_rollback`，跑通 [HB-07 Stage A](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-01) 后前往 [第 12 章 · 站 8a](12_multimodal-sft-and-preference.md#omni-mini-8a)。

---

<a name="sec-10-6"></a>

## 10.6 失效边界总表与 18 道零 GPU 练习（E10-01 ～ E10-18）

<a name="sec-10-6-1"></a>

### 10.6.1 全章核心工程机制失效边界总表

| 系统机制 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|---|
| **逐跳中位和评 SLA** | 近零方差局域网初估 | 8 跳级联单跳 `95%` 达标时全绿概率仅 `66%`，`P95` 冲上 `928 ms`、`800 ms` 达标率跌破半数 | 仿真与双声道测 `P95/P99`，按方差归因先压 LLM/ASR/EOT/TTS |
| **WebSocket 传末公里音频** | 机房内稳定服务间链路 | 无线 `5%` 丢包下 TCP RTO 令 `P95` 飙至 `3.1×` 并触发 `61` 次冻结 | 末公里改走 WebRTC（UDP + Opus PLC/DRED），防退化 TURN over TCP |
| **PSTN / 蓝牙 HFP CVSD** | 窄带兼容通话 | `3.4 kHz` 砖墙把 `4～8 kHz` 清擦音切至 `0%`，数字与拼读误识激增 | 电话域微调 ASR、RFC 4733 DTMF；支持时协商宽带 G.722/Opus/LC3-SWB |
| **WebAudio 直连 `destination`** | 戴耳机零外放回声 | 踩 Chromium Bug 687574 切断 AEC 参考，免提播音超半数（实测 `88%`）误自打断 | 走原生 WebRTC 音轨，或经 `MediaStreamAudioDestinationNode` 接未静音 `<audio>` |
| **未加 Commit Barrier 并发压窗** | 无打断半双工对讲 | 预缓冲下未先回滚就触发摘要或 KV 驱逐，会把未播确认码永久写进历史 | 严格执行“EOT 锁 $\to$ `played_ms` 建提交栅栏 $\to$ 栅栏前降维摘要驱逐”三元事务 |
| **无代际围栏的异步慢工具** | 串行阻塞单轮问答 | 用户中途改口或取消后，旧查单迟到越权播报引发串台 | 上 `TaskLedger` 4 行代际围栏 + 不可逆写操作权限闸门与幂等键 |
| **Token 制前缀失配或无压缩长会话** | 极短单轮对话 | 动态时间戳击穿缓存令 10 轮成本暴涨 `3.5×`；无压缩 40 轮按 $O(K^2)$ 失控 | 锁死静态前缀、开滑窗削顶或选用高缓存 / 按秒轨道（价目见 [ecosystem.html Tab 2](../site/ecosystem.html#tab-pricing)） |
| **低通话量盲目自建 FP16** | 仅限强合规不出境等非财务诉求 | H100 FP16 仅扛 `~4.5` 路跌入恒亏区；月量远低于回本线（约 `67 万分钟` 量级）时双卡底费拉爆单价 | 先用商业 API 验证业务，越过回本门槛后以解耦 FP8 批处理私有化 |

### 配套动手微玩具与独立习题册（E10-01 ～ E10-18，共 18 题，含 CAP-10）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **18 道零 GPU 分阶练习（E10-01 ～ E10-18）**及独立系统设计大题 **`CAP-10`** 收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy07`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 07`，亲耳对比“全双工抢话回滚与回声取证”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **打开本章完整习题与分步解析**：[第 10 章 · 端到端 Voice Agent 系统工程与成本经济学 · 配套习题册（18 题，含 CAP-10）](../exercises/ex10_voice-agent-engineering.md)（直达 [CAP-10 系统设计大题](../exercises/ex10_voice-agent-engineering.md#cap-10)）
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E10-01` 或 `check ch10`

> **本章 3 句接力棒（递交[第 11 章 · 数据工程与多模态预训练](11_data-engineering-and-multimodal-pretraining.md)）**：
> 1. 至此，你已经亲手破完了 Voice Agent 线上的三张典型故障单，拿下了红绿灯尾延迟、三元安全事务闭环、浏览器回声排障与无量纲三轨回本账，走完了第三部分“实时对话与智能体系统篇”。
> 2. 但无论工程外围磨得多锋利，系统最终的智商上限、多语种抗噪底盘和原生双工直觉，全都由训练阶段的百万小时语料配比与模型对齐决定。
> 3. 下一章正式跨入第四部分“训练与对齐篇”，我们掀开百万小时音频数据工厂的盖子，拆解去重、声纹净化、多模态配比与预训练缩放定律。

## 延伸阅读与核心文献

1. **双系统与全双工架构**：Gander Team (2026), *Multimodal Duplex Interaction Agent* (`arXiv:2609.08977`); Lu, J., et al. (2026), *A Survey of Full-Duplex Spoken Dialogue Systems* (`arXiv:2606.19453`); OpenAI (2024), *GPT-4o System Card* (`arXiv:2410.21276`); NVIDIA PersonaPlex (`arXiv:2602.06053`) & NemotronLabs VoiceChat (`arXiv:2609.21967`); Moshi (`arXiv:2410.00037`); Qwen3/3.5-Omni (`arXiv:2509.17765`, `2604.15804`); MiniCPM-o 4.5 (`arXiv:2604.27393`); Self-Listening (`arXiv:2609.05592`).
2. **对话科学、评测基准与工具调用**：Stivers et al. (2009), PNAS 106(26); Levinson (2016), TiCS 20(1); *Full-Duplex-Bench* v1/v2/v3 (`arXiv:2503.04721`, `2510.07838`, `2604.04847`); *Mind the Gap!* (`arXiv:2502.15919`); $\tau$-Voice (`arXiv:2603.13686`); VoiceAgentBench (`arXiv:2510.07978`); Audio2Tool (`arXiv:2604.22821`).
3. **传输协议、声学前端与客户端规范**：IETF RFC 6716 (Opus) & RFC 4733 (DTMF); ITU-T G.711 ($\mu$-law); Bluetooth SIG HFP 1.5–1.9 & LE Audio LC3; Chromium Issue 687574 (WebAudio AEC Bypass); DTLN-aec (`arXiv:2010.14337`).
4. **编排框架、持久化记忆与 Voice RAG**：LiveKit Agents、Pipecat（Smart-Turn v3）、TEN Framework、Kyutai Unmute、`modelcontextprotocol/python-sdk`; Zep/Graphiti (`arXiv:2501.13956`); MemGPT/Letta (`arXiv:2310.08560`); VoiceAgentRAG (`arXiv:2603.02206`); SpeechRAG (`arXiv:2412.16500`); WavRAG (`arXiv:2502.14727`); Step-Audio 2 (`arXiv:2507.16632`).
5. **声纹与语音合规法规**：Regulation (EU) 2024/1689 (EU AI Act Articles 5 & 50), GDPR (Articles 9 & 17), Illinois BIPA (740 ILCS 14 §15).
