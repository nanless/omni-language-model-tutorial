# 第 19 章 · 扩展专题 Ⅲ：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA

🌐 **简体中文** ｜ [English](../chapters_en/19_embodied-av-avatars-gui-agents.md)

> **实战手册与互动实验联动**：阅读 [HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md) 掌握实时全双工代理循环、WebRTC 与端侧运行时，在 [HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) 实操 MCP 工具调用与代际栅栏语音代理工作坊；配合 [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html) 核验跨帧率 `TMRoPE` 音视频时钟对齐，在 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html) 仿真打断回滚与 V2V 时延预算，并在本章 [Sim-16 微模拟器](../assets/readme/lab/sim16_av_lipsync_estop.html) 交互体验跨帧率重采样与具身急停阻尼净空。

把目光从纯声音通话移向真实世界，人类交流很少闭着眼进行。面对面交谈时，听者同时注视说话人的唇形起伏、微表情与手势节拍；远程协作排障时，语音指令紧密绑定在不断变化的屏幕画面与界面点击上；在车间或居家助老场景里，机械臂既要听清“快停下”的急呼，又要靠指尖接触声辨别卡扣是否扣紧、杯体是否打滑。

前十八章依次打通了从波形编解码、全模态主干、全双工对话、生产 Voice Agent、安全合规到空间阵列前端的完整链条。本章进入第六部分前沿专题——**实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA**（截至 **2026-12-25** 生态全景）。全章由一条贯穿物理层与模型层的统一主线收束：**多时钟音频驱动同步接口（Multi-Clock Audio-Driven Synchronization Interfaces）**。

无论是把 `16～24 kHz` 连续音频送往 `25～90 FPS` 渲染管线的数字人，还是衔接 `0.3～10 FPS` 屏幕流与异步界面点击的桌面代理，抑或把声学反馈耦合进 `50～1,000 Hz` 机械臂伺服环的具身策略，背后都在求解同一类核心矛盾：如何让速率相差四个数量级以上的异构时钟，在严格因果延迟、心理感知门槛与物理安全边界内协同运转。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 2b + 3（Gate 2b+3）**，假定读者已熟悉第 0 章的 STFT、采样定理与基础概率推导，了解第 6 章全模态时空对齐、第 8 章音画同步、第 9 章全双工打断与第 10 章双脑 Voice Agent 编排。**核心主干**覆盖 §19.1、§19.2、§19.4 与 §19.5；首遍阅读可跳过标有 `[★★ 进阶选读]` 的 §19.3 与文末折叠拓展题。本章纯 NumPy 算法核统一由入口模块 [`multiclock_avatar_vla.py`](../codes/chapters/ch18/core/multiclock_avatar_vla.py) 导出（底层按专题拆分为 [`multiclock_sync.py`](../codes/chapters/ch18/core/multiclock_sync.py)、[`avatar_rendering.py`](../codes/chapters/ch18/core/avatar_rendering.py) 与 [`gui_and_audiovla.py`](../codes/chapters/ch18/core/gui_and_audiovla.py)），12 道零 GPU 练习入口为 [`chapter18_experiments.py`](../codes/chapters/ch18/chapter18_experiments.py)，4 段确定性试听音频由 [`generate_ch18_audio.py`](../codes/chapters/ch18/examples/generate_ch18_audio.py) 生成。

> **最小操作指标盒与跨领域名词速览（评测红线见第 15 章）**
>
> - **口型同步提前量** $\Delta_{\mathrm{sync}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$（单位 `ms`）：正值表示声音早于画面，负值表示声音滞后于画面，例如声音晚到 `100 ms` 记作 $\Delta_{\mathrm{sync}}=-100\ \mathrm{ms}$，等价于脚本滞后量 $\tau_{\mathrm{lag}}=+100\ \mathrm{ms}$。本指标与第 8 章式 `(8-7)` 共用同一 ITU-R BT.1359 符号约定 $\Delta_{\mathrm{sync}} = \Delta_{\mathrm{AV}} \in [-125, +45]\ \mathrm{ms}$；仅脚本滞后量 $\tau_{\mathrm{lag}} = t_{\mathrm{aud}} - t_{\mathrm{vid}} = -\Delta_{\mathrm{sync}} \in [-45, +125]\ \mathrm{ms}$ 取相反号。特写数字人 EBU R37 严格窗口为 $[-60, +40]\ \mathrm{ms}$。
> - **SyncNet 误差与置信度** $\mathrm{LSE\text{-}D}\ (\downarrow)$、$\mathrm{LSE\text{-}C}\ (\uparrow)$：跨帧偏移搜索下音画嵌入的最小平均欧氏距离，以及非同步中位距离相对最小距离的裕度。高 $\mathrm{LSE\text{-}C}$ 仅说明节拍锁定，无法替代身份保真度与自然微表情盲评。
> - **接触操作任务完成率** $\mathrm{TCR}\ (\uparrow)$：具身策略在遮挡装配、拧盖或倾倒等接触敏感任务中满足物理终态判据的比例（源自 Audio-VLA）。
> - **急停制动距离与最大安全速度** $d_{\mathrm{stop}}\ (\downarrow)$、$v_{\max}\ (\uparrow)$：从急停起音到机械臂速度归零的总滑行位移，以及给定安全净空内的最高允许接近速度。
> - **跨领域术语**：**Blendshape** 指 52 组面部肌肉开合权重（如张嘴 `jawOpen=0.7`）；**3DGS（三维高斯泼溅）**用数十万个带颜色和透明度的三维椭球光点实时光栅化立体人像；**DOM / ARIA** 指网页或系统界面控件结构树；**Action Chunking** 指机器人策略一次前向吐出 `0.5～2 s` 连续动作轨迹块。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图与模拟器 | 对应实验 / 练习 |
|---|---|---|---|
| 多时钟漂移重采样同步与共享 PTS 锁相复用（[§19.1](#sec-19-1)） | 式 (19-1) ～ 式 (19-3) | 图 136、图 19-SVG | [`E19-01`](#e19-01)、[`E19-03`](#e19-03) |
| 驱动数字人、SyncNet 对比、双锚点防漂移与双工阻尼（[§19.2](#sec-19-2)） | 式 (19-4) ～ 式 (19-11) | 图 78、图 164、Sim-16 | [`E19-02`](#e19-02)、[`E19-04`](#e19-04)、[`E19-05`](#e19-05) |
| 主动说话人检测 ASD、AV-ASR 同口型极限与手势（[§19.3](#sec-19-3)） | 式 (19-12) ～ 式 (19-14) | — | [`E19-06`](#e19-06) |
| 实时看屏节流与高危写操作门控 Voice-to-GUI（[§19.4](#sec-19-4)） | 式 (19-15) | 图 137 | [`E19-07`](#e19-07)、[`E19-08`](#e19-08) |
| 具身接触声学 Audio-VLA 急停净空与智能眼镜功耗（[§19.5](#sec-19-5)） | 式 (19-16) ～ 式 (19-22) | 图 19-SVG、图 79 | [`E19-09`](#e19-09) ～ [`E19-12`](#e19-12) |

---

<a name="sec-19-1"></a>

## 19.1 统一主线：多时钟音频驱动同步接口与跨速率对齐数学

在纯音频对话系统中，输入输出只需围绕 `16 kHz` 或 `24 kHz` 音频主时钟做整数倍下采样。一旦系统长出面孔、光标或机械臂，单一时钟便瓦解为跨越近五个数量级的异构时钟网。下表汇总六类典型子系统的时钟频率、帧周期，以及最简单**零阶保持（Zero-Order Hold, ZOH）**下的最坏陈旧度、去均值抖动标准差与真实均方根陈旧度（均由 `E19-03` 统一核算）：

| 信号或执行子系统 | 频率 $f_k$ / 帧周期 $T_k$ | ZOH 最坏陈旧度 | ZOH 抖动标准差 $T_k/\sqrt{12}$ | ZOH 真实 RMS $T_k/\sqrt{3}$ | 核心物理约束 |
|---|---|---|---|---|---|
| **音频 PCM 波形** | `16,000～24,000 Hz` / `0.042～0.0625 ms` | `0.0625 ms` | `0.018 ms` | `0.036 ms` | 连续声压与声道共振保真 |
| **神经语音编解码帧** | `12.5～50 Hz` / `20.0～80.0 ms` | `80.0 ms` | `23.094 ms` | `46.188 ms` | 语义压缩与低比特率自回归 |
| **口型运动潜在码** | `25～30 FPS` / `33.3～40.0 ms` | `40.0 ms` | `11.547 ms` | `23.094 ms` | 协同发音与 `[-60, +40] ms` 窗口 |
| **AR / 3DGS 高刷渲染** | `60～90 FPS` / `11.1～16.7 ms` | `16.7 ms` | `4.811 ms` | `9.623 ms` | 头显 `<20 ms` 动到光防眩晕 |
| **云端屏幕 / 视觉抽帧** | `0.3～10 FPS` / `100～3,333 ms` | `3,333 ms` | `962.25 ms` | `1,924.50 ms` | 视觉 token 成本与上下文上限 |
| **具身 VLA / 伺服控制** | `50 Hz` / `20.0 ms`（伺服 `1,000 Hz` / `1.0 ms`） | `20.0 ms` | `5.774 ms` | `11.547 ms` | 接触阻抗稳定与物理急停距离 |

把这些彼此不互质、硬件晶振各自独立的时钟接在同一条实时管道里，会立刻浮现三个底层难题：**晶振采样率偏移（SRO）累积漂移**、**跨时钟重采样的因果相位滞后**，以及**快慢分支并发输出时的呈现时间戳（PTS）失配**。

<a name="sec-19-1-1"></a>

### 19.1.1 跨时钟漂移、因果重采样与共享 PTS 复用律

多时钟音视频管道就像一支各自揣着机械表的乐队：两块表哪怕只差百万分之一百（`100 ppm`，例如标称 `48,000 Hz` 实测 `48,004.8 Hz`），合奏一小时也会错开三分之一秒。低速乐手（`25 Hz` 口型预测）给高速乐手（`90 Hz` 渲染器）传谱时，原地重复上一拍会引发阶梯顿挫；偷看下一拍做插值又必须多等整整一拍的前瞻延迟。

记参考主时钟真实物理时长为 $T$，第 $k$ 个子系统标称频率为 $f_k$、相对主时钟的晶振频偏为 $\epsilon_k - \epsilon_{\mathrm{ref}}$（单位 `ppm`），则两时钟间的累积同步偏移为：

$$\delta_{\mathrm{drift},k}(T) = T \cdot (\epsilon_k - \epsilon_{\mathrm{ref}}) \times 10^{-6}\ \mathrm{s} = 10^{-3}\,T\,(\epsilon_k - \epsilon_{\mathrm{ref}})\ \mathrm{ms} \tag{19-1}$$

式中 $T$ 为持续运行时长（单位 `s`），$\epsilon_k,\epsilon_{\mathrm{ref}}$ 分别为子系统与参考主时钟的晶振偏差（`ppm`），标称频率 $f_k$ 在按实测计数换算时精确消去。例如远端摄像头相对音频主时钟快 `+100 ppm`，持续通话 $T = 3{,}600\ \mathrm{s}$ 后漂移达 **`360.0 ms`**，已是特写数字人 `+40 ms` 红线的 `9×`；正漂移引发缓冲溢出丢帧，负漂移引发欠载断流，长通话必须靠锁相环（PLL）或异步采样率转换（ASRC）做小数延迟重采样。

将低速流 $\mathbf{x}[m]$（采样率 $f_{\mathrm{src}}$、周期 $T_{\mathrm{src}} = 1/f_{\mathrm{src}}$）重采样至高速目标时刻 $t_j$ 时，记帧索引 $m_j = \lfloor t_j f_{\mathrm{src}} \rfloor$ 与归一化小数相位 $\eta_j = t_j f_{\mathrm{src}} - m_j \in [0, 1)$，三类常用重采样算子为：

$$
\begin{aligned}
\hat{\mathbf{x}}_{\mathrm{ZOH}}(t_j) &= \mathbf{x}[m_j], & \text{lookahead} &= 0,\quad \bar{\tau}_{\mathrm{grp}} = \frac{1}{2 f_{\mathrm{src}}} \\
\hat{\mathbf{x}}_{\mathrm{FOH}}(t_j) &= \mathbf{x}[m_j] + \eta_j\bigl(\mathbf{x}[m_j] - \mathbf{x}[m_j - 1]\bigr), & \text{lookahead} &= 0,\quad \bar{\tau}_{\mathrm{grp}} = 0 \\
\hat{\mathbf{x}}_{\mathrm{lin}}(t_j) &= (1 - \eta_j)\,\mathbf{x}[m_j] + \eta_j\,\mathbf{x}[m_j + 1], & \text{lookahead} &= \frac{1}{f_{\mathrm{src}}},\quad \bar{\tau}_{\mathrm{grp}} = 0
\end{aligned} \tag{19-2}
$$

式中 $\hat{\mathbf{x}}_{\mathrm{ZOH}}, \hat{\mathbf{x}}_{\mathrm{FOH}}, \hat{\mathbf{x}}_{\mathrm{lin}}$ 依次为零阶保持、因果一阶外推与 1 帧前瞻线性插值输出，`lookahead` 为算法前瞻时长，$\bar{\tau}_{\mathrm{grp}}$ 为相对输入时间戳的平均群延迟。注意区分**群延迟与前瞻**：前瞻线性插值虽然挂钟须多等 1 帧（`40.0 ms`），但输出波形相对原时间戳无整体右移，故 $\bar{\tau}_{\mathrm{grp}} = 0$。

对均匀随机相位 $\eta \sim \mathcal{U}(0, 1)$，由积分二阶矩 $\mathbb{E}[\eta^2] = \int_0^1 u^2\,\mathrm{d}u = 1/3$ 与方差 $\mathrm{Var}(\eta) = \mathbb{E}[\eta^2] - (\mathbb{E}[\eta])^2 = 1/3 - 1/4 = 1/12$，由此得出零阶保持陈旧时间 $\tau_{\mathrm{stale}} = \eta T_{\mathrm{src}}$ 的均值为 $T_{\mathrm{src}}/2$、未中心化**真实 RMS** 为 $T_{\mathrm{src}}/\sqrt{3}$、去均值**抖动标准差**为 $\sigma_{\mathrm{ZOH}} = T_{\mathrm{src}}/\sqrt{12}$。若 `25 Hz` 与 `90 Hz`（频率比 `3.6`）同起点且无频偏，第 $j$ 拍相位遍历 18 拍周期 $0/18 \sim 17/18$，两种相位模型对照如下：

| 相位模型（`25 Hz` 源流，$T_{\mathrm{src}} = 40\ \mathrm{ms}$） | 均值（ms） | 抖动标准差（ms） | 真实 RMS（ms） |
|---|---:|---:|---:|
| 连续均匀随机相位 $\eta \sim \mathcal{U}(0, 1)$ | `20.000` | `11.547` | `23.094` |
| 同起点 `25 → 90 Hz` 离散 18 拍周期网格 | `18.889` | `11.529` | `22.129` |

<details data-pdf-mode="open-compact"><summary>进阶展开：ZOH 拐点过冲反例与 E19-03 跨帧率重采样实测</summary>

1. **斜坡与拐点检验**：对斜坡 $y(t)=2t$，FOH 与前瞻线性在内点误差归零；但在爆破音闭唇尖峰 `[0.2, 0.8, 0.2]` 处，因果 FOH 在 $\eta=0.5$ 会沿旧斜率外推出 `1.1 > 1.0` 的越界过冲，而 1 帧前瞻线性稳健给出 `0.5`。
2. **`E19-03` 零 GPU 实测**：将 `25 Hz` 的 `2.5 Hz` 音节张口曲线重采样至 `90 Hz` 时，因果 ZOH 的 RMSE 为 **`0.1247`**、最大帧间阶跃 **`0.3090`**；因果 FOH 将 RMSE 降至 **`0.06468`**；付出 `40.0 ms` 前瞻的线性插值把 RMSE 压低十倍至 **`0.01253`**，最大跳变收窄至 **`0.0858`**。

</details>

再看快慢分支合流时的**共享呈现时间戳（PTS）复用律**。PTS 是贴在每帧上的播放器亮屏毫秒标签，SFU（选择性转发单元）是 WebRTC 音视频转发节点。设音频首包在 $t_{\mathrm{aud}}^{(0)}$ 抵达，视觉支路需 $L_{\mathrm{la}}$ 帧前瞻（帧率 $f_v$）加 $\tau_{\mathrm{ren}}$ 渲染，网络抖动耗时为 $\tau_{\mathrm{net}}$。复用器须在音频侧注入可控持音延时 $\tau_{\mathrm{hold}}^*$，使音画按同一 PTS 出队：

$$\tau_{\mathrm{hold}}^* = \frac{L_{\mathrm{la}}}{f_v} + \tau_{\mathrm{ren}}, \qquad \bigl|\Delta_{\mathrm{sync}}^{\mathrm{mux}}\bigr| \le \frac{1}{2 f_v}, \qquad \mathrm{TTFA}_{\mathrm{AV}} = t_{\mathrm{aud}}^{(0)} + \tau_{\mathrm{hold}}^* + \tau_{\mathrm{net}} \tag{19-3}$$

式中 $\tau_{\mathrm{hold}}^*$ 为最优音频持音缓冲，$\Delta_{\mathrm{sync}}^{\mathrm{mux}}$ 为锁相后受离散视频帧格限制的半帧量化残差上界（`25 FPS` 下为 `20.0 ms`），$\mathrm{TTFA}_{\mathrm{AV}}$ 为端到端音画首包时延。在 `E19-01` 中，取 $t_{\mathrm{aud}}^{(0)}=140\ \mathrm{ms}$、$L_{\mathrm{la}}=3$、$f_v=25\ \mathrm{FPS}$、$\tau_{\mathrm{ren}}=130\ \mathrm{ms}$ 与 $\tau_{\mathrm{net}}=15\ \mathrm{ms}$ 时，直发 TTS 会产生 **`+250.0 ms`** 声超前；经 $\tau_{\mathrm{hold}}^* = \mathbf{250.0\ \mathrm{ms}}$ 持音复用后，残余偏斜压进 `<= 20.0 ms`，$\mathrm{TTFA}_{\mathrm{AV}}$ 计为 **`405.0 ms`**。

![图136 实时数字人多时钟锁相接口：24 kHz 音频主时钟、12.5 Hz 语音流、25–30 fps 到 90 Hz 共享 PTS 锁相时序与 SRO 锁相环防漂移](../figures/fig136_concept_avatar_multiclock_sync.png)

**三问读懂图 136**：

- **① 最左侧深蓝竖栏守住了什么铁律？** 全链路以 `24 kHz` 硬件 PCM 晶振为唯一 PTS 原点（同步产出 `12.5 Hz / 80 ms` 语音流），不以视频时钟反向牵引音频，由 WebRTC RTCP SR 在端侧统一映射。
- **② 中路标尺（`0 → 40 → 80 → 120 → 160 ms`）的 `80 ms` 锁相点与 `E19-01` 的 `250 ms` 有何区别？** 视觉轨先经历渲染总耗时 $\Delta_{\mathrm{render}}$（即 $L_{\mathrm{la}}/f_v + \tau_{\mathrm{ren}}$），音频延迟队列补偿等量 $+\Delta_{\mathrm{render}}$ 后同拍播发，关键帧再借 SLERP 升频至 `90 Hz`；图中 `80 ms` 为最小示意值，而 `E19-01` 真实算例为 `120 ms` 前瞻加 `130 ms` 渲染共 `250.0 ms`。
- **③ 下路为何需要 PLL 锁相环？** 连续 `30 min` 内每 `1 ppm` 相对频偏产生 `1.8 ms` 漂移，图中 `+60 ppm` 漂移达 `+108 ms`（`+20～+100 ppm` 对应 `+36～+180 ms`），迅速击穿 `+40 ms` EBU 红线，绿色 PLL 补偿曲线可将长程偏移稳控在容差带内。

> **失效边界**：式 `(19-3)` 仅在渲染尾延迟 $\tau_{\mathrm{ren}}$ 稳定有界且 $\mathrm{TTFA}_{\mathrm{AV}}$ 低于对话容忍上限（约 `1.0～1.5 s`）时成立；当 GPU 争抢引发渲染毛刺或长通话未重锁晶振漂移时，静态缓冲会迅速耗尽并退化为跳帧或超窗失步。

---

<a name="sec-19-2"></a>

## 19.2 实时音频驱动数字人：感知窗口、渲染谱系与双论文消歧

把第 9 章和第 10 章的全双工 Voice Agent 装上动态面孔，工程上必须同时跨越四道门槛：**心理声学不对称口型窗**、**低延迟与分钟级防漂移**、**多卡算力与四层开源许可边界**，以及**全双工倾听与打断瞬间的面部自然过渡**。

<a name="sec-19-2-1"></a>

### 19.2.1 ITU-R BT.1359 不对称容忍窗与 SyncNet 口型同步对比

常温空气中声速仅约 `343 m/s`，站在 `20 m` 外听人拍手，声音天然比画面晚到约 `58.3 ms`；自然界几乎不会出现“未张嘴先听见爆破音”的因果倒置。大脑因此对**声音早于画面（正值）**极为敏感，而对**声音略晚于画面（负值）**宽容得多。全书统一采用 **ITU-R BT.1359 / EBU R37** 音频提前量符号 $\Delta_{\mathrm{sync}} = \Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}} = -\tau_{\mathrm{lag}}$（与第 8 章式 `(8-7)` 及[附录 B §22.3.1](22_appendix-guide.md#sec-22-3-1)完全一致），三级容忍窗口写为：

$$
\begin{aligned}
\text{Tight Avatar Window (EBU R37 / BT.1359 prod):} &\quad -60\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +40\ \mathrm{ms} \\
\text{Detectability Threshold (ITU-R BT.1359-1):} &\quad -125\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +45\ \mathrm{ms} \\
\text{Acceptability Limit (ITU-R BT.1359-1):} &\quad -185\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +90\ \mathrm{ms}
\end{aligned} \tag{19-4}
$$

式中 $\Delta_{\mathrm{sync}}$ 为音画提前量（单位 `ms`）：EBU R37 约束制作源端偏斜，将声音滞后下限从 `-125 ms` 收紧 `65 ms` 至 `-60 ms`，为下游编解码与网络抖动预留余量。在 `E19-01` 探针中，同为 `60 ms` 绝对偏移，声滞后 `-60 ms` 稳落特写严格窗，声超前 `+60 ms` 却同时击穿 `+40 ms` 与 `+45 ms` 红线；声滞后 `-120 ms`（脚本滞后量 $\tau_{\mathrm{lag}} = +120\ \mathrm{ms}$）虽未越过 `-125 ms` 通用带，在特写嘴唇上已超严格窗 `60 ms`。

#### 核心式 1：SyncNet 口型同步对比距离 `LSE-D / LSE-C` 与亚帧抛物线细化（`E19-02`）

**生活直觉**：把唇部动画帧和语音音频帧想象成两把带刻度的尺子，先左右错位滑动找出嘴型与声音最合拍的对齐格，测量最低误差（`LSE-D`）以及谷底比随机错位深多少（`LSE-C`），再用谷底相邻三点拟合小抛物线把偏移细化到亚毫秒级。

在候选整数帧移 $s \in \{-S, \dots, +S\}$ 与有效重叠区间 $\Omega_s = \{t \mid 0 \le t < T,\; 0 \le t+s < T\}$ 上，SyncNet 与 Wav2Lip（`arXiv:2008.10010`）首先定义跨帧平均欧氏距离曲线 $d(s)$ 与最优整数偏移 $s^*$：

$$d(s) = \frac{1}{|\Omega_s|} \sum_{t \in \Omega_s} \bigl\|\mathbf{v}_t - \mathbf{a}_{t+s}\bigr\|_2, \qquad s^* = \arg\min_{s \in [-S, S]} d(s) \tag{19-5}$$

其中 $\mathbf{v}_t, \mathbf{a}_t \in \mathbb{R}^D$ 分别为第 $t$ 帧嘴部视觉嵌入与 `200 ms` 音频嵌入。取谷底距离与中位距离之差，定义口型误差 `LSE-D` 与置信裕度 `LSE-C`：

$$\mathrm{LSE\text{-}D} = d(s^*), \qquad \mathrm{LSE\text{-}C} = \mathrm{median}_{s \in [-S, S]} d(s) - d(s^*) \tag{19-6}$$

其中 $\mathrm{LSE\text{-}D}$ 越小代表最佳对齐处的唇音特征越贴合，$\mathrm{LSE\text{-}C}$ 越大代表同步谷底相对非同步背景越尖锐。为突破单帧 `40 ms` 分辨率，用谷底三点 $d(s^*-1), d(s^*), d(s^*+1)$ 拟合局部抛物线并折算为 BT.1359 毫秒提前量：

$$\delta^* = \frac{d(s^*-1) - d(s^*+1)}{2\bigl(d(s^*-1) - 2d(s^*) + d(s^*+1)\bigr)}, \qquad \hat{\Delta}_{\mathrm{sync}} = -\frac{s^* + \delta^*}{f_v}\times 1000\ \mathrm{ms} \tag{19-7}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{v}_t,\ \mathbf{a}_t$ | 输入 | 第 $t$ 帧 5 帧嘴部 CNN 视觉嵌入与 `200 ms` MFCC 音频嵌入 | $\mathbb{R}^D$，常经 $\ell_2$ 单位球面归一化 |
| $s,\ S,\ \Omega_s$ | 状态 | 候选整数帧移、最大搜索半径与有效重叠帧索引集 | $s\in\{-S,\dots,+S\}$，典型 $S=10\text{–}12$ |
| $d(s),\ s^*$ | 中间量 | 偏移 $s$ 帧时的平均欧氏距离曲线及距离最小谷底帧移 | $d(s)\ge 0$，$s^* > 0$ 表示声音滞后于画面 |
| $\mathrm{LSE\text{-}D},\ \mathrm{LSE\text{-}C}$ | 目标 | 谷底最小唇音距离（越低越好）与中位距离相对谷底的置信裕度（越高越好） | 标量无量纲；随机无关嘴型时 $\mathrm{LSE\text{-}C}\to 0$ |
| $\delta^*,\ f_v,\ \hat{\Delta}_{\mathrm{sync}}$ | 输出 | 抛物线亚帧校正量、视频帧率及恢复出的 BT.1359 音频提前量 | $\delta^*\in[-0.5, 0.5]$ 帧，$f_v=25\ \mathrm{FPS}$，$\hat{\Delta}_{\mathrm{sync}}$ 单位 `ms` |

> **30 秒代入验算**：取 $f_v = 25\ \mathrm{FPS}$（每帧 `40 ms`），若谷底落在 $s^* = +3$，相邻三点距离为 $d(+2)=0.72, d(+3)=0.30, d(+4)=0.70$，代入式 `(19-7)` 得亚帧偏移 $\delta^* = (0.72 - 0.70) / [2(0.72 - 0.60 + 0.70)] = 0.02 / 1.64 \approx +0.0122$ 帧，恢复的音频提前量为 $\hat{\Delta}_{\mathrm{sync}} = -(3 + 0.0122) \times 40 \approx \mathbf{-120.49\ \mathrm{ms}}$（声音滞后约 `120.5 ms`）。

<details data-pdf-mode="open-compact"><summary>推导证明：抛物线极值推导、负号验算、退化极限与 E19-02 实测</summary>

1. **三点抛物线极值**：设局部二次曲线 $f(\delta)=a\delta^2+b\delta+c$ 过 $(-1, d_{-1}), (0, d_0), (+1, d_{+1})$，解线性方程组得 $c=d_0$、$b=(d_{+1}-d_{-1})/2$、$a=(d_{-1}-2d_0+d_{+1})/2$。令导数 $f'(\delta^*)=2a\delta^*+b=0$，解出 $\delta^* = -b/(2a) = (d_{-1}-d_{+1})/[2(d_{-1}-2d_0+d_{+1})]$。
2. **负号方向与退化自检**：若第 10 帧张嘴（`400 ms`）、第 13 帧才出声（`520 ms`），则 $\mathbf{v}_{10}\approx\mathbf{a}_{10+3}$ 锁定 $s^*=+3$，物理提前量 $t_{\mathrm{vid}}-t_{\mathrm{aud}} = -120\ \mathrm{ms}$，负号将正帧移精确折算为声滞后。仅当局部严格凸 $d_{-1}+d_{+1}>2d_0$ 时插值有效，平坦或边界点回退 $\delta^*=0$ 并钳位至 $[-0.5, 0.5]$。无噪同步时 $s^*=0,\ \mathrm{LSE\text{-}D}=0$；无关嘴型曲线拉平、$\mathrm{LSE\text{-}C}\to 0$。
3. **`E19-02` 零 GPU 实测**：在 `4.8 s / 25 FPS` 单位球面嵌入上，零偏移对齐得 $\mathrm{LSE\text{-}D}=\mathbf{0.0}$、$\mathrm{LSE\text{-}C}=\mathbf{1.4062}$；音频滞后 3 帧加噪后锁定 $s^*=+3$、恢复 $\hat{\Delta}_{\mathrm{sync}}=\mathbf{-119.83\ \mathrm{ms}}$（误差 `0.17 ms`），距离 `0.2977` 而置信度仍达 **`1.1015`**；随机嘴型距离升至 `1.3664`、置信度塌至 **`0.0313`**。

</details>

> **失效边界**：`LSE-D` 与 `LSE-C` 在最优平移 $s^*$ 处衡量局部相关性，若整条音轨存在 `-120 ms` 恒定滞后，`LSE-C` 仍高达 `1.1015` 掩盖严重失步；线上门禁须同时核验 $|\hat{\Delta}_{\mathrm{sync}}|$ 落窗、零偏移距离 $d(0)$ 与人工近景抽检。

![图78 ITU-R BT.1359 统一符号约定下的数字人单帧音超前红线与 SyncNet −120 ms 滞后盲点警示](../figures/fig78_ch17_lipsync_itu_bt1359.png)

**读图要点（图 78）**：顶部蓝条声明统一符号 `负值 = 声滞后 [-125 ms] | 正值 = 声超前 [+45 ms]`。左图 `(a)` 对比不持音直发时的视觉额外耗时：`TaoAvatar (11.1 ms)`、`LivePortrait (18.0 ms)`、`MuseTalk 1.5 (32.0 ms)` 落入 `+40 ms` EBU 绿带，`Ditto (45.0 ms)` 恰在 ITU 上界，而 `Avatar Forcing (~500 ms)` 与 `AvatarForcing (514 ms)` 均须经 PTS 持音复用。右图 `(b)` 双向有符号曲线显示 `-120 ms` 棕色点划线虽谷底尖锐（`LSE-C = 1.10`），却已滑出绿色 `[-60, +40] ms` 严格窗整整 `60 ms`，直指单报 `LSE-C` 的评测盲点；图中零偏移同步曲线包含贴近实拍的模拟嵌入底噪，谷底 `LSE-D = 0.22`，区别于 `E19-02` 无噪理想对照的 `0.0`。

> **即学即听 19-A `[真实语音衍生听觉对照]`：口型同步锚点 vs. 120 ms 声音滞后（共享增益 `1.1806`，试听前请调低音量）**
>
> 两段 `2.56 s / 16 kHz` 音频在 `0.32 / 0.80 / 1.28 / 1.76 / 2.24 s` 放置相同 `2.6 kHz` 张口脉冲，搭配源自真实普通话男声 `zh_male_clean.wav` 的 5 段起音切片：
>
> | 试听音频 | RMS / Peak (dBFS) | 同步提前量与时间戳 | 盲听要点 |
> |---|---:|---|---|
> | [`ch18_avatar_lipsync_anchor.wav`](../codes/chapters/ch18/audio/ch18_avatar_lipsync_anchor.wav) | $-16.780$ / $-1.412$ | $\Delta_{\mathrm{sync}}=0.0\ \mathrm{ms}$（脉冲与真实普通话起音同在 `0.32..2.24 s`） | 咔哒声与起音合二为一，稳落 `[-60, +40] ms` 严格窗 |
> | [`ch18_avatar_desync_lag120ms.wav`](../codes/chapters/ch18/audio/ch18_avatar_desync_lag120ms.wav) | $-16.835$ / $-1.412$ | $\Delta_{\mathrm{sync}}=-120.0\ \mathrm{ms}$（真实普通话起音拖至 `0.44..2.36 s`） | 明显听出先咔哒一响、空拍后才出声，超特写窗 `60 ms` |

<a name="sec-19-2-2"></a>

### 19.2.2 实时音频驱动数字人三大路线、2026-12 前沿谱系与双锚点防漂移

无论架构如何演进，音频驱动数字人都在把声学帧翻译成像素，区别在于中间“动作桥梁”的形态与延迟—保真折中：

- **路线一 · 3D 网格 / 3DGS 与隐式关键点**：预测 52 组肌肉权重、3D 高斯椭球形变（`40 ms` 音频窗 + `5～10 ms` MLP + `11 ms` 90 FPS 光栅化）或稀疏关键点翘曲，单卡或头显即可达 `30～90 FPS`（`< 45 ms` 延迟），适合超低延迟互动与空间计算，但大幅转头与衣褶发丝动力学受限。
- **路线二 · 电影级 2D 视频扩散 DiT**：直接由音频驱动视频扩散主干生成含发丝、躯干手势与镜头运动的整帧像素，代表离线与影视级表现力上限。截至 **2026-12-25**，开源侧已形成 **`Wan2.2-S2V`**（14B MoE 电影级）与 **`InfiniteTalk`**（稀疏关键帧无限时长配音）两大支柱，闭源商业侧演进至 **`OmniHuman 2.0`**（最长 `5 min / 720p`）、**`Kling Avatar 2.0`** 与 **`HeyGen Avatar IV/V/6`**。
- **路线三 · 实时流式扩散与双工交互前沿**：通过块级自回归、单步蒸馏与双锚点时间强制，将高保真扩散压入流式交互，并向听者点头微表情拓展；但大参数开源流式方案（如 14B 的 `Live Avatar`）须正视其多卡集群算力门槛。

以下三张精简支柱表（每表 4～5 行）覆盖 2024～2026-12 三条路线的核心代表：

**表 19-1：路线一 · 3D 网格 / 3DGS 与隐式关键点实时支柱**

| 模型系统（一手来源） | 核心机制 | 实时性与驱动范围 | 适用场景定位 |
|---|---|---|---|
| **Audio2Face-3D-SDK**（`2508.16401`） | 音频到 3D 面部 Blendshape 与网格动画（v3.0） | 实时高帧率；Unreal/Maya 直连 | 游戏、数字人引擎与 3D 资产管线 |
| **TaoAvatar**（`2503.17032`） | 个性化衣着模板 3DGS + 蒸馏非刚性 MLP | **`90 FPS`**（Vision Pro）；全身 3D | AR/XR 空间计算超低延迟立体交互 |
| **LivePortrait**（`2407.03168`） | 稀疏隐式关键点 + 拼接与重定向神经渲染 | 数十至上百 FPS；眼唇与表情 | 单卡轻量实时肖像驱动 |
| **MuseTalk 1.5**（`2410.10122`） | 单步冻结 VAE 下半脸修补 + 同步/GAN 损失 | `30+ FPS`（V100）；局部口型配音 | 低成本视频配音与口型局部重绘 |
| **Ditto**（`2411.19509`） | 运动空间流式 DiT + 神经翘曲（支持 TensorRT） | 实时流式（`45.0 ms`）；头姿与情绪 | 商用实时 WebRTC 对话头模 |

**表 19-2：路线二 · 2026-12 电影级与长时 2D 视频扩散支柱**

| 模型系统（一手来源） | 核心机制与开放属性 | 时长与表现力特点 | 适用场景定位 |
|---|---|---|---|
| **`Wan2.2-S2V`**（`2508.18621`） | 开源 **14B MoE** 电影级视频扩散（通义万相） | 半身/全身表演、动态机位与歌声驱动 | 开源高保真影视与多场景角色动画 |
| **`InfiniteTalk`**（`2508.14033`） | 开源稀疏关键帧流式音视频配音（MeiGen-AI） | 无限时长抗漂移，协同驱动头姿与躯干 | 长视频整身配音与播客级连续口型 |
| **`OmniHuman 2.0`**（承接 `1.5` `2508.19209`） | 字节跳动闭源多模态认知动作规划 + DiT | 单图驱动最长 **`5 min / 720p`** 表演 | 商业影视级叙事与高情感人物演出 |
| **`Kling Avatar 2.0`**（快手可灵） | 闭源时空级联框架 + 多角色 ID 控制 | 最长 `5 min`、多语种口型与手物稳定 | 商业广告、长镜播报与双人情景 |
| **`HeyGen Avatar IV/V/6`**（商业系列） | 单图与 30 s 录影数字孪生 + LiveAvatar LITE | 音素级口型、微表情、手势与外部语音流 | 企业营销、多语种本地化与 WebRTC 客服 |

2024～2025 年奠基开源与闭源序列还包括 `EMO / EMO2`、`Hallo3 / JoyHallo`、`Sonic`、`MEMO / FantasyTalking2` 与 `EchoMimic V3`，完整论文索引详见文末延伸阅读。

**表 19-3：路线三 · 实时流式扩散与双工交互前沿支柱**

| 模型系统（一手来源） | 核心机制 | 延迟、帧率与硬件算力口径 | 适用场景定位 |
|---|---|---|---|
| **VASA-1**（`2404.10667`） | 潜空间解耦面部动态与头部姿态（微软闭源） | 单卡 RTX 4090、`512×512` 在线 `40 FPS`（离线 `45 FPS`） | 潜空间低延迟实时头模先驱 |
| **`Live Avatar`**（`2512.04677`） | 开源 14B 块级自回归流式扩散，结合 **TPP（时间步强制流水线并行）**与 **RSFM（Rolling Sink Frame Mechanism）** | 论文端到端 `20 FPS` 依赖 **`5×H800/H100`** 集群（非单卡实时） | 高算力集群直连 Qwen-Omni 长程流式对话 |
| **Avatar Forcing**（`2601.00664`） | 因果扩散强迫 + 无标注 DPO 偏好优化（KAIST） | 块级约 `500 ms` 延迟；双轨说听微表情 | 强调倾听点头与轮次切换的社交头模 |
| **AvatarForcing**（`2603.14331`） | 1.3B 单步滑窗去噪 + 双锚点时间强制（浙大/可灵） | 单卡 BF16 稳态 `34 ms/帧`；`480 ms` 前瞻合计 `514 ms`（`0.51 s`） | 单卡高吞吐、分钟级零漂移流式推流 |

双人交互与直播生态还可参考 `PersonaLive`、`INFP`、`DualTalk` 与 Meta `Seamless Interaction`；商用 WebRTC 渲染节点（如 Beyond Presence 约 `100 ms`、Tavus CVI Phoenix-4/4.5 约 `134 ms`、HeyGen LiveAvatar LITE）叠加跨区传输与语音链路后，完整对话 RTT 常落在 `1.0～2.1 s`。

> **四层开源许可与算力合规统一提醒（汇总自第 15 章 §15.5 与 `HB-06` 单条 `L25`）**：开源仓库根目录的 MIT / Apache-2.0 徽章不等于全链路可商用。上线前必须逐项核查四处高频雷区：① **`LivePortrait`**（MIT）与 **`Ditto`**（Apache-2.0）默认管线内嵌的 **InsightFace** 检测权重仅限非商业学术用途，商用须替换为 Apache-2.0 / MIT 检测器（如 MediaPipe 或自训模型）；② **`Audio2Face-3D-SDK`**（`2508.16401`）权重受 **NVIDIA Open Model License** 约束，须审阅情绪子模型合规条款（`L25`）；③ **`Sonic`** 属非商用 / AFL-3.0，而 `Hallo3`、`MuseTalk 1.5`、`EchoMimic V3`、`Wan2.2-S2V` 与 `InfiniteTalk` 均须核验附带 Whisper、SD-VAE 或上游视频主干的分层条款；④ 评估 **`Live Avatar`**（14B）等流式扩散模型时，务必核对 **`5×H800/H100`** 多卡实测硬件口径，避免将集群吞吐误判为单卡能力。

#### 核心式 2：双锚点时间强制防漂移收敛律与音画锁相约束（`E19-04`）

**生活直觉**：让画家蒙眼凭上一张临摹画下一张，画几十张后五官必然走样（随机游走）；如果在每一步都强制瞄一眼第 0 帧原照，就像给画笔拴上一根拉回原点的橡皮筋，哪怕画满几小时，偏移也被牢牢锁在极小的稳态圆内。

令第 $t$ 帧潜状态相对参考身份流形的偏移为 $\mathbf{e}_t \in \mathbb{R}^D$，单步去噪引入零均值独立扰动 $\boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \sigma^2 \mathbf{I}_D)$。在无锚点开环自回归下，误差逐帧无衰减叠加，方差线性发散：

$$\mathbf{e}_{t} = \mathbf{e}_{t-1} + \boldsymbol{\varepsilon}_t = \sum_{j=1}^{t} \boldsymbol{\varepsilon}_j \implies \mathbb{E}\!\left[\frac{1}{D}\|\mathbf{e}_t\|_2^2\right] = t\,\sigma^2, \qquad \mathrm{RMSE}_{\mathrm{AR}}(t) = \sigma\sqrt{t} \tag{19-8}$$

式中 $\mathrm{RMSE}_{\mathrm{AR}}(t)$ 为第 $t$ 帧的单维均方根漂移误差，随帧数按 $\sqrt{t}$ 无界发散。为实现分钟级连续推流，`Live Avatar` 借 **RSFM（Rolling Sink Frame Mechanism）**保留参考帧汇点特征并辅以 **TPP（时间步强制流水线并行）**跨多卡隐藏去噪延迟，`AvatarForcing` 亦引入双锚点 KV 约束；二者均等价于施加拉回系数 $\alpha \in (0, 1)$，将误差动力学改写为一阶收缩递推：

$$\mathbf{e}_t = (1 - \alpha)\,\mathbf{e}_{t-1} + \boldsymbol{\varepsilon}_t = \sum_{j=1}^{t} (1 - \alpha)^{t-j}\,\boldsymbol{\varepsilon}_j \tag{19-9}$$

其中 $(1 - \alpha)$ 为历史偏移单步保留因子，每步都将偏离拉回参考流形。利用各步扰动独立零均值特性求二阶矩并展开等比级数，可得稳态方差上界：

$$\mathbb{E}\!\left[\frac{1}{D}\|\mathbf{e}_t\|_2^2\right] = \sigma^2 \sum_{k=0}^{t-1} (1 - \alpha)^{2k} = \sigma^2\,\frac{1 - (1 - \alpha)^{2t}}{1 - (1 - \alpha)^2} \;\xrightarrow{t \to \infty}\; \frac{\sigma^2}{2\alpha - \alpha^2} \tag{19-10}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{e}_t,\ D$ | 状态 | 第 $t$ 帧潜状态相对第 0 帧参考身份的偏移向量及其维度 | $\mathbf{e}_t\in\mathbb{R}^D$，`E19-04` 取 $D=8$ |
| $\boldsymbol{\varepsilon}_t,\ \sigma$ | 噪声输入 | 单步扩散去噪截断引入的零均值各向同性扰动与单维标准差 | $\boldsymbol{\varepsilon}_t\sim\mathcal{N}(\mathbf{0},\sigma^2\mathbf{I}_D)$，`E19-04` 取 $\sigma=0.025$ |
| $\alpha$ | 调控 | 双锚点参考帧拉回强度（每步保留历史偏移比例 $1-\alpha$） | $\alpha\in(0, 1)$，`E19-04` 取 $\alpha=0.18$ |
| $\mathrm{RMSE}_{\mathrm{AR}}(t)$ | 目标 | 开环自回归在第 $t$ 帧的理论单维均方根漂移误差 | 随 $\sqrt{t}$ 无界增长 |
| $\sigma_\infty = \sigma/\sqrt{2\alpha-\alpha^2}$ | 目标 | 双锚点机制在无限时长下的平稳稳态均方根漂移上界 | 有界常数，配合式 `(19-3)` PTS 锁相共同保障长播报不崩脸不失步 |

> **30 秒代入验算**：取 `25 FPS` 持续 `60 s`（$t = 1{,}500$ 帧）、$\sigma = 0.025$、$\alpha = 0.18$。开环自回归末帧理论漂移 $\mathrm{RMSE}_{\mathrm{AR}}(1500) = 0.025\sqrt{1500} \approx \mathbf{0.9682}$；双锚点保留因子 $1-\alpha=0.82$，稳态下限 $\sigma_\infty = 0.025/\sqrt{2(0.18)-0.18^2} = 0.025/\sqrt{0.3276} \approx \mathbf{0.0437}$，理论漂移压缩 **`22.17×`**。

<details data-pdf-mode="open-compact"><summary>推导证明：等比级数求和、双端退化极限与 E19-04 蒙特卡洛对照</summary>

1. **方差展开**：各步噪声 $\boldsymbol{\varepsilon}_j$ 独立零均值，交叉项期望为零，故 $\mathbb{E}[\|\mathbf{e}_t\|_2^2/D] = \sigma^2 \sum_{k=0}^{t-1}(1-\alpha)^{2k}$。令公比 $r = (1-\alpha)^2 \in (0,1)$，套用等比级数求和 $(1-r^t)/(1-r)$ 并展开 $1-(1-\alpha)^2 = 2\alpha-\alpha^2$ 即可导出式 `(19-10)`。
2. **退化极限自检**：当 $\alpha\to 0^+$ 时，$(1-\alpha)^{2k}\to 1$，精确退回式 `(19-8)` 的无界线性方差 $t\sigma^2$；当 $\alpha\to 1^-$ 时，稳态误差压至最小 $\sigma_\infty\to\sigma$，但角色姿态被死锁在参考帧而失去表现力。
3. **`E19-04` 实测对照**：64 次蒙特卡洛仿真（`seed = 1704`）在 1,500 帧处测得开环末帧 RMS 为 **`1.0049`**（贴合解析值 `0.9682`），双锚点末帧 RMS 锁死在 **`0.0446`**（贴合平稳极限 `0.0437`），实测压低 **`22.51×`**。

</details>

> **失效边界**：式 `(19-10)` 假设参考锚点与目标动作处于相近视角流形；若角色做大角度侧转、起立离座或剧烈光照切换，过强的 $\alpha$ 会诱发“正面五官重影撕裂”，需动态引入局部关键帧锚点（如 `InfiniteTalk` 稀疏关键帧策略）。

![图164 60 秒自回归数字人开环漂移方差发散对比双锚点时间强制稳态收敛及三大架构路线延迟-表现力对照](../figures/fig164_ch18_avatar_drift_and_paradigms.png)

**读图要点（图 164）**：左栏 `(a)` 直观对比 60 秒（`1,500` 帧）下开环误差方差线性发散至 `0.9375`（RMSE `0.9682`），而双锚点方案按 $\alpha \in \{0.05, 0.15, 0.35\}$ 迅速锁死于有界稳态；图中以 $\alpha = 0.15$ 标出代表档（方差压低 **`416.25×`**、RMSE 压低 **`20.4×`**），而上文验算与 `E19-04` 取稍强的 $\alpha = 0.18$，因此理论 RMSE 压低达 **`22.17×`**。右栏 `(b)` 并列 3DGS、关键点/局部修补与流式 DiT 三大路线在首帧延迟（对照 `40 ms` EBU 红线与 `AvatarForcing` `514 ms`）与全身动态表现力之间的工程折中。

<a name="sec-19-2-3"></a>

### 19.2.3 同名双论文消歧与全双工打断升余弦阻尼状态机

2026 年初社区出现两篇几乎同名的数字人论文，引用与选型须严格区分：

| 对比维度 | *Avatar Forcing*（空格分隔） | *AvatarForcing*（连写无空格） |
|---|---|---|
| **一手编号与机构** | **`arXiv:2601.00664`**（CVPR 2026）；KAIST / NTU / DeepAuto | **`arXiv:2603.14331`**（2026-03）；浙大 / 北邮 / 清华 / 快手可灵 |
| **核心瓶颈** | 单向说话数字人倾听僵硬、缺乏双向社交回馈微表情 | 扩散多步采样慢，分钟级流式生成易积累身份漂移 |
| **核心机制** | 因果扩散强迫（约 `500 ms`）+ 无标注 DPO 偏好优化 | 1.3B 单步局部未来滑窗去噪（`34 ms/帧`）+ 双锚点时间强制 |
| **工程互补定位** | 解决“边听边自然互动”的**双工社交临场感** | 解决“1 步去噪实时跑满分钟级不崩脸”的**流式渲染引擎** |

将数字人接入全双工语音对话后，两大破绽常出现在**倾听态**与**打断瞬间（Barge-In）**。在倾听态，传统 3 秒静态点头循环脱离用户停顿，实验 `E19-05` 测得其与用户短语边界的互相关仅 **`-0.0153`**；而由用户韵律包络以 `200 ms` 时滞因果驱动的双轨点头轨迹，峰值互相关达 **`0.4803`**。

而在打断瞬间，音频可在 `< 50 ms` 内静音，渲染队列却常积压 `4～12` 帧预渲染画面。硬截断虽无空嚼（`0.0 ms`），但单帧下巴闭合速度冲至 **`0.5713`**、加速度 **`0.5718`**（瞬时抽搐）；排空 8 帧队列则会留下 **`320.0 ms`** 无声空嚼。工业级解法是在运动潜空间对 $k \in \{1, \dots, K\}$ 步（$K=3$ 对应 `120 ms`）定义归一化进度 $u_k = k / (K+1)$ 与 $C^1$ 升余弦权重 $w(u) = \tfrac{1}{2}(1 - \cos(\pi u))$，按凸组合平滑收口：

$$\mathbf{m}(t_{\mathrm{int}} + k - 1) = \bigl(1 - w(u_k)\bigr)\,\mathbf{m}_{\mathrm{spk}}(t_{\mathrm{int}} + k - 1) + w(u_k)\,\mathbf{m}_{\mathrm{lst}}(t_{\mathrm{int}} + k - 1) \tag{19-11}$$

式中 $t_{\mathrm{int}}$ 为打断触发帧，$\mathbf{m}_{\mathrm{spk}}, \mathbf{m}_{\mathrm{lst}}$ 分别为说话与倾听运动潜码轨迹。因导数 $w'(u)=\frac{\pi}{2}\sin(\pi u)$ 在起止点 $u\in\{0,1\}$ 严格归零，`E19-05` 实测 `120 ms` 升余弦阻尼将峰值过渡速度压低 **`1.91×`** 至 **`0.2987`**、峰值加速度压低 **`3.74×`** 至 **`0.1527`**，并把收尾压进 `60 ms` 半衰窗。

> **10 秒代入手算与边界（$K=3$）**：取 $K=3$（`25 FPS` 下 `120 ms`），归一化进度 $u_k \in \{0.25, 0.50, 0.75\}$ 对应的升余弦权重依次为 $w = \{0.1464,\ 0.5000,\ 0.8536\}$。若打断瞬间张嘴值 $m_{\mathrm{spk}}=0.80$、倾听闭嘴 $m_{\mathrm{lst}}=0.00$，三帧依次平缓收口至 `0.683 → 0.400 → 0.117` 再落至 `0.00`。**边界**：过渡帧 $K$ 过小（如 $K=1$）仍留单帧陡降抽搐，$K$ 过大（超过 `250 ms`）会重现无声空嚼；且凸组合仅在潜空间局部平坦时保真，大幅转头须对姿态角改用球面插值（SLERP）。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim16_av_lipsync_estop.html?embed=1" data-sim-title="Sim-16 真核实验室：跨帧率重采样口型锁相与具身语音急停阻尼净空">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-16 真核实验室——跨帧率重采样口型锁相与具身语音急停阻尼净空
      <span class="sim-embed-sub">按需加载 · Tab 1 交互拖动 ITU/EBU 口型提前量并手动触发静音安全光声节拍演示；Tab 2 切换 25→90 Hz 重采样模式，对比 VoiceGuard 本地急停与 1.0 s 动作块阻塞的制动净空包络</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **独立全屏版**：[微模拟器 Sim-16：跨帧率重采样口型锁相与具身语音急停阻尼净空实验室](../assets/readme/lab/sim16_av_lipsync_estop.html)（零安装离线运行）。

---

<a name="sec-19-3"></a>

## 19.3 `[★★ 进阶选读]` 音视频感知增强与伴随手势：ASD、AV-ASR 与躯干协同

在交互感知端，视觉画面同样能反哺音频前端，解决多人嘈杂场景下单靠麦克风难以判断“谁在说话”与低信噪比识别崩塌的瓶颈。

<a name="sec-19-3-1"></a>

### 19.3.1 核心式 3：主动说话人检测（ASD）贝叶斯融合与信息增益（`E19-06`）

**生活直觉**：客厅里三个人同框时，单声道麦克风只知道“有人在说话”，却分不清该回应谁；加上摄像头分别计算每张嘴唇开合节奏与语音响度的相关度后，系统就能把模糊的三选一猜测瞬间聚焦到真正的说话人身上。

设画面中共有 $M$ 张人脸，音频 VAD 给出人声活跃概率 $p_{\mathrm{vad}} \in [0, 1]$，第 $m$ 张人脸的音唇包络相关得分为 $c_m$，温度缩放因子为 $T_{\mathrm{temp}} > 0$。令视觉归属权重 $w_m = \exp(c_m / T_{\mathrm{temp}}) / \sum_{j=1}^M \exp(c_j / T_{\mathrm{temp}})$，则说话人归属后验与香农信息增益定义为：

$$P(\text{speaker} = m \mid \mathbf{a}, \mathbf{V}) = p_{\mathrm{vad}} \cdot \frac{\exp(c_m / T_{\mathrm{temp}})}{\sum_{j=1}^{M} \exp(c_j / T_{\mathrm{temp}})}, \qquad \Delta H_{\mathrm{ASD}} = \log_2 M + \sum_{m=1}^{M} w_m \log_2 w_m \tag{19-12}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{a},\ \mathbf{V},\ M$ | 输入 | 当前声学特征、画面人脸视觉序列及同框可见人脸总数 | $M \ge 1$ 整数，`E19-06` 取 $M=3$ |
| $p_{\mathrm{vad}}$ | 输入 | 纯音频 VAD 给出的全局人声活跃概率 | 标量 $\in [0, 1]$，`E19-06` 取 `0.92` |
| $c_m$ | 状态 | 第 $m$ 张人脸唇部开合包络与语音能量的短窗相关得分 | 标量，`E19-06` 取 `(0.08, 0.78, 0.14)` |
| $T_{\mathrm{temp}}$ | 调控 | Softmax 锐化温度（越小越果断，过大则退化为均匀分布） | $T_{\mathrm{temp}} > 0$，`E19-06` 取 `0.18` |
| $w_m,\ \Delta H_{\mathrm{ASD}}$ | 目标 | 视觉空间归属权重与视觉融合消除的不确定度（信息增益） | $w_m\in(0,1)$ 之和为 1，$\Delta H_{\mathrm{ASD}}\in[0, \log_2 M]$ 单位 `bit` |

> **30 秒代入验算**：三人同框 $M=3$、$p_{\mathrm{vad}}=0.92$、$c=(0.08, 0.78, 0.14)$、$T_{\mathrm{temp}}=0.18$。纯音频均分后每人仅 `0.92 / 3 = 0.3067`，先验熵 $\log_2 3 \approx 1.5850\ \mathrm{bit}$。缩放得分 $c/T_{\mathrm{temp}} \approx (0.4444, 4.3333, 0.7778)$ 经 Softmax 得权重 $w=(0.0195, 0.9533, 0.0272)$，2 号人脸后验跃至 $0.92\times 0.9533 = \mathbf{0.8770}$，后验熵降至 `0.3182 bit`，贡献 **`1.2668 bit`** 归属信息增益。

<details data-pdf-mode="open-compact"><summary>推导证明：熵差化简、多模态扩展与 E19-06 对照</summary>

1. **信息增益化简**：均匀先验下各人脸等概率 $1/M$，先验香农熵 $H_{\mathrm{prior}} = \log_2 M$；融入视觉后验熵 $H_{\mathrm{post}} = -\sum_{m=1}^M w_m\log_2 w_m$，二者相减 $\Delta H_{\mathrm{ASD}} = H_{\mathrm{prior}} - H_{\mathrm{post}} = \log_2 M + \sum_m w_m\log_2 w_m$。
2. **退化极限与三模态扩展**：若所有 $c_m$ 相等（如背对镜头或全戴口罩），$w_m = 1/M$ 且 $\Delta H_{\mathrm{ASD}} = 0$，精确退回纯音频均分；配备多麦克风阵列时，可将第 18 章波达方向（DOA）方位对数似然加进分子形成“方位 + 唇动 + 声纹”联合锁定。

</details>

> **失效边界**：当说话人佩戴口罩、大幅侧脸或位于相机视野之外（画外音）时，唇动相关度 $c_m$ 坍塌，式 `(19-12)` 可能把画外人声误归属给画内恰好张嘴微笑的旁观者，须设相关度下限门控并结合第 18 章 DOA 方位校验。

<a name="sec-19-3-2"></a>

### 19.3.2 音视频语音识别（AV-ASR）同口型天花板与伴随手势

低信噪比环境下（`-10～+5 dB`），将唇部特征融入 ASR 能利用唇动抗声学噪声的独立性挽回可懂度，但受制于构音解剖学的**同口型音素冲突（Homophene）**——双唇音 `/p, b, m/` 嘴唇外观完全相同，清浊振动与鼻腔开合藏在口腔内部，摄像头不可见。记噪声超额失效率 $p_{\mathrm{exc}}(\gamma) = [1 + \exp(\beta_{\mathrm{snr}}(\gamma - \gamma_0))]^{-1}$，纯音频底噪错率为 $p_{a0}$，视觉同口型错率下限为 $p_{\mathrm{vis}}\in(p_{a0}, 1)$，两类错率曲线为：

$$\mathrm{WER}_{\mathrm{A}}(\gamma) = p_{a0} + (1 - p_{a0})\,p_{\mathrm{exc}}(\gamma), \qquad \mathrm{WER}_{\mathrm{AV}}(\gamma) = p_{a0} + (p_{\mathrm{vis}} - p_{a0})\,p_{\mathrm{exc}}(\gamma) \tag{19-13}$$

式中 $\gamma$ 为信噪比（`dB`），$\gamma_0$ 与 $\beta_{\mathrm{snr}}$ 分别为声学失效率曲线中点与斜率；当 $\gamma\to-\infty$ 时 $\mathrm{WER}_{\mathrm{A}}\to 1$ 而 $\mathrm{WER}_{\mathrm{AV}}\to p_{\mathrm{vis}}$。令两式同等于目标错率 $e^*\in(p_{a0}, p_{\mathrm{vis}})$ 并反解 Sigmoid，可得视觉融合贡献的等效信噪比增益：

$$\Delta \mathrm{SNR}_{\mathrm{eff}}(e^*) = \frac{1}{\beta_{\mathrm{snr}}}\left(\ln\frac{1 - e^*}{e^* - p_{a0}} - \ln\frac{p_{\mathrm{vis}} - e^*}{e^* - p_{a0}}\right) = \frac{1}{\beta_{\mathrm{snr}}}\ln\frac{1 - e^*}{p_{\mathrm{vis}} - e^*} \tag{19-14}$$

式中 $e^*$ 为给定目标词错率，仅在 $p_{a0} < e^* < p_{\mathrm{vis}}$ 区间有意义。在 `E19-06`（$p_{a0}=0.03, p_{\mathrm{vis}}=0.36, \gamma_0=-2\ \mathrm{dB}, \beta_{\mathrm{snr}}=0.30$）中，`-5 dB` 强噪下纯音频 WER 高达 **`71.96%`**，AV-ASR 压低至 **`26.46%`**，`20%` 目标错率处贡献 **`+5.36 dB`** 等效增益；但 `-15 dB` 极噪下 AV-ASR 仍卡在 **`35.35%`**，紧贴 `36%` 同口型上限。在躯干手势协同侧，`EMO2`、`EchoMimic V2/V3`、`OmniHuman-1.5/2.0` 与 `Wan2.2-S2V` 逐步把低层节奏挥手升级为与语境、情绪一致的指向性表演。

---

<a name="sec-19-4"></a>

## 19.4 实时摄像头 / 屏幕流与 Voice-to-GUI 智能体

第二类高频多时钟交互面向**实时看屏语音助手与 Voice-to-GUI 电脑操控智能体**。这里的视觉流位于输入端：系统要一边维持 `16～24 kHz` 连续语音通话，一边克制地采样高分辨率屏幕帧，并安全编排耗时数秒至数十秒的界面点击链。

<a name="sec-19-4-1"></a>

### 19.4.1 实时看屏生态（2026-12-25）与自适应抽帧节流数学

若把 `30 FPS` 原始录屏直推云端（每帧 `258` 视觉 token），每分钟即耗 `464,400` token，迅速击穿上下文与预算。截至 **2026-12-25**，主流云端与端侧看屏平台已收敛至“低帧率自适应抽帧 + 主动静默 + 上下文缓存或会话计费”架构：

| 平台 / 模型（2026-12-25 核验） | 音视频交互架构与核心费率 | 抽帧节流与主动机制 |
|---|---|---|
| **Google `gemini-live-1` / `gemini-4-live`** | `gemini-live-1`（`2026-12-16`）支持 **95% 隐式缓存**，1 FPS 视频约 **`0.015 USD/min`**；`gemini-live-duplex-1` 全双工 AV 约 `0.105 USD/min`；`gemini-4-live` `0.39 s` TTFA / 约 `0.023 USD/min` | 默认 `1 FPS`（高清约 `258～300 tok/帧`）配上下文压缩；**Proactive Video / Audio** 自主决定是否开口 |
| **OpenAI `gpt-live-1.2`** | `2026-12-18` 发布原生全双工音频 + 实时视频/看屏前端：**`0.07 USD/min`** AV（纯音频 `0.05 USD/min`、待机 **`0.02 USD/min`**，后端 LLM 另计） | 会话按秒计费，须由应用层状态机主动切入待机档或配合边缘变更检测降低激活时长 |
| **`MiniCPM-o 4.5`**（`2604.27393`） | 开源 9B 端侧全双工全模态（`< 12 GiB` 内存，SigLIP2 + Whisper + Qwen3-8B + CosyVoice2） | 时空 token 压缩支持最高 **`10 FPS`** 连续端侧视频与原生主动监测，零云端视觉费用 |
| **`MoshiVis` / `Qwen-Live-Harness`** | `MoshiVis`（`2503.15633`）在 Moshi 7B 上嫁接流式视觉适配器；`Qwen-Live-Harness`（`2609.25611`）统一流式看屏与 `Qwen-MM-Plugins` 工具链 | 冻结语音双流时钟并缓存视觉特征，或按统一协议做上下文压缩与多模态工具调度 |
| **LiveKit Agents / Vision Agents** | 开源 WebRTC SFU 边缘编排；Vision Agents 支持 `<500 ms` 传输并前置本地 YOLO / 姿态门控 | LiveKit 经典 **`1.0 / 0.3 FPS`** 活跃/空闲双态自适应抽帧，透传 `proactivity=True` |

设会话总时长 $T$（秒）、活跃占比 $\rho_{\mathrm{act}}\in[0,1]$、活跃与空闲帧率分别为 $f_{\mathrm{act}}, f_{\mathrm{idle}}$、单帧视觉编码消耗 $N_{\mathrm{tok}}$ token，则有效帧率、相对固定帧率 $f_{\mathrm{fix}}$ 的节约比与总视觉 token 数为：

$$f_{\mathrm{eff}} = \rho_{\mathrm{act}}\,f_{\mathrm{act}} + (1 - \rho_{\mathrm{act}})\,f_{\mathrm{idle}}, \qquad R_{\mathrm{save}} = 1 - \frac{f_{\mathrm{eff}}}{f_{\mathrm{fix}}}, \qquad N_{\mathrm{vis}} = T\,f_{\mathrm{eff}}\,N_{\mathrm{tok}} \tag{19-15}$$

式中 $f_{\mathrm{eff}}$ 为加权有效帧率（`FPS`），$R_{\mathrm{save}}$ 为相对固定帧率的 token 削减比例，$N_{\mathrm{vis}}$ 为 1 小时总视觉 token 数。

在 `E19-07` 的 1 小时会话（$N_{\mathrm{tok}}=258$、教学单价 `1.00 USD / 1M` token）中，固定 `1.0 FPS` 与 `5.0 FPS` 分别消耗 `928,800` 与 `4,644,000` token；启用 `1.0 / 0.3 FPS` 自适应策略后的两档实测对比如下（网络拥塞时须配套**丢旧保新原则**，直接丢弃陈旧截图防止跨时空幻觉）：

| 活跃占比 $\rho_{\mathrm{act}}$ | 有效帧率 | 1 小时总帧数 | 1 小时视觉 token | 较 1 FPS / 5 FPS 节省 | 教学费用（USD） |
|---:|---:|---:|---:|---|---:|
| `0%`（纯空闲） | `0.300 FPS` | `1,080` | `278,640` | `70.0%` / `94.0%` | `0.2786` |
| `25%`（典型办公） | `0.475 FPS` | `1,710` | `441,180` | `52.5%` / `90.5%` | `0.4412` |

<a name="sec-19-4-2"></a>

### 19.4.2 Voice-to-GUI 端到端架构（`UITron-Speech`）、混合定位与确认门控

当助手要替用户操作界面时，语音对话容忍的 `300～800 ms` 与跨页面 GUI 链路所需的 `5～30 s` 形成剧烈速率冲突。模型前沿与系统工程正沿两条互补轨道收敛：

- **端到端语音+截图 GUI 智能体（`UITron-Speech`）**：传统方案先经独立 ASR 转文本再交给视觉 GUI 模型，容易因专有名词或口音转写错误导致整条点击链跑偏。**`UITron-Speech`**（`arXiv:2506.11127`，美团/浙大/哈工大）直接基于全模态主干联合原始语音指令与设备截图端到端预测界面动作，经定位—规划多阶段训练与混合指令策略消除级联错误传播，显著提升免提语音操控抗干扰稳定性。
- **生产编排四铁律（衔接第 10 章 `Gander` 双系统解耦）**：① **DOM / 无障碍树优先，像素坐标回退**；② **异步边做边播报**——后台跑 `Observe → Orient → Act → Verify`，语音前脑实时口语同步进展；③ **在途语音打断与可逆补偿回滚**——用户随时插话改口时立即取消在途及后续步骤，并逆序生成已执行可逆操作的补偿日志；④ **不可逆写入强制语音确认门控**——涉及汇款、删库、发信时硬阻塞至捕获明确口头授权。

| 定位通道 | 典型接口 | 单步耗时与稳定性 | 适用界面与回退策略 |
|---|---|---|---|
| **结构化 DOM / 无障碍树** | Playwright DOM、ARIA、macOS AX / Windows UIA | `0.2～0.6 s`；节点定位近乎确定性，token 消耗低 | 标准网页表单与桌面原生控件（首选通道） |
| **视觉像素坐标定位** | 屏幕截图 $\to$ 定位模型输出 `(x, y)` 坐标 | `1.0～2.5 s`；受 DPI 缩放与弹窗遮挡易偏移 | 自绘 `<canvas>` 与远程桌面画面（结构化树缺失时回退） |

在 `E19-08` 的四步发票工作流中，步 1 打开仪表盘（DOM，可逆，`0.45 s`）、步 2 筛选 Q3 发票（DOM，可逆，`0.35 s`）、步 3 定位画布导出按钮（像素回退，可逆，`1.40 s`）、步 4 提交银行电汇（DOM，**不可逆**，`0.40 s`）：未授权时执行至 `2.20 s` 即拦截步 4 挂起；获授权完整运行共 **`2.60 s`**，其中 3 步 DOM 合计 `1.20 s`，单步像素回退独占 **`1.40 s`（`53.8%`）**；若用户在 `t = 1.10 s` 插话打断，编排器立刻取消在途步 3 与步 4，并逆序输出 `[步 2, 步 1]` 补偿回滚计划。

![图137 看屏 Voice-to-GUI 数字确认闸门与智能眼镜功耗对比，以及具身 Audio-VLA 本地检测预算示意（<50 ms）](../figures/fig137_concept_voice_gui_audiovla.png)

**读图要点（图 137）**：上半 `(a)` 展示 `“帮我付 200 元”` 指令经端侧 `8%` 门控过滤 `92%` 冗余帧后唤醒云端 GUI 规划，撞上红色**数字世界确认闸门**等待口语授权，并对比智能眼镜 `770 mWh` 电池全时推流 `1,655 mW`（`27.9 min`，击穿 `800 mW` 热红线）与端侧门控 `321 mW`（`143.9 min`，`5.16×` 续航）；下半 `(b)` 呈现具身 Audio-VLA 在语义 VLA（`5～10 Hz`）与运动伺服（`50～200 Hz`）之外独立铺设的本地急停旁路（图中 `< 50 ms` 为本地检测预算示意，`E19-10` 取 `35 ms` 检测 + `20 ms` 采帧 + `10 ms` 总线 = `65 ms` 教学反应预算）。

---

<a name="sec-19-5"></a>

## 19.5 具身 Audio-VLA 机器人与智能眼镜端云协同

走入物理空间后，声音不再只是自然语言载体，同时化身为**零遮挡高频接触触觉传感器**与**毫秒级生命安全急停信道**。

<a name="sec-19-5-1"></a>

### 19.5.1 具身 VLA 底座演进（`π0 → π1` / `GR00T N1`）与 Audio-VLA / VSLA 全景

大模型 VLA 推理频率仅 `5～10 Hz`，跟不上机械臂底层 `1,000 Hz` 电机伺服，因此主流通用 VLA 底座普遍采用**双系统架构 + 动作块（Action Chunking）**，一次前向吐出未来 `0.5～2.0 s` 轨迹块交给底层插值执行：

- **Physical Intelligence `π0 → π1` 演进**：开源底座 **`π0`**（`arXiv:2410.24164`）将约 3B VLM 与 300M 连续流匹配动作专家耦合实现跨本体灵巧操作；后续 **`π0.5`** 引入知识隔离（stop-gradient 离散动作预训练）突破陌生家庭开放世界泛化，**`π*0.6`** 借优势条件强化学习（RECAP）从真机纠偏中自进化，至 2026 年演进到具备长程多尺度具身记忆的 **`π1`** 底座。
- **NVIDIA `GR00T N1` 开源人形底座**：`GR00T N1`（`arXiv:2503.14734`）构建“System 2 慢速 VLM 推理 + System 1 扩散/流匹配高频动作头”组合架构，依托真机轨迹、合成数据与人类第一视角视频金字塔预训练，成为多款声音耦合具身策略（如基于 `GR00T N1.7` 的 `ListenVLA`）的直接基座。

然而纯视觉 VLA 面临两大死穴：夹爪遮挡工件时的**接触盲区**，以及长达 1 秒动作块导致的**开环聋哑急停延迟**。继统一多模态动作先驱 `Unified-IO 2`（`2312.17172`）、“掌中耳”接触麦先驱 `ManiWAV`（`2406.19464`）与声学触觉手 `SonicSense`（CoRL 2024）之后，2025～2026 年六项代表工作确立了 **Audio-VLA / VSLA（视觉–声音–语言–动作）**范式：

| 框架（核验 arXiv） | 模态耦合机制 | 解决的核心具身难题与关键实测口径 |
|---|---|---|
| **`VITA-E`**（`2510.21817`） | 双模型主备（Active/Standby）流式具身 VLA | 打破“动时变聋”串行阻塞，实现看、听、说、做四行为并发 |
| **`Audio-VLA`**（`2511.09958`） | DINOv2 + SigLIP 视觉与 AudioCLIP 接触麦声学特征融合 | 在视觉遮挡下借接触声判别撞击与摩擦，提出任务完成率 `TCR` |
| **`HEAR`**（`2603.16086`, IJRR） | 正式形式化 **VSLA** 范式，引入因果音频历史与音频码预测 | 将连续声学流作为低层物理实时反馈回路保留执行间隔声音事件 |
| **`SocialVLA`**（`2610.02360`） | 社交感知网关融合副语言惊呼、视觉退缩与口头停止 | 前瞻试验检测至融合请求中位 `47.9 ms`，反应至实体停住中位 `1.021 s`（14 次匹配） |
| **`ListenVLA`**（`2610.16313`） | 基于 **`GR00T N1.7`**，联合语义音频嵌入与原始波形线索 | 发布 8 任务 `LIBERO-Audio`，换音对照与消融证实波形调制贡献 |
| **`VoiceGuard`**（`2611.19984`） | 轮椅助残臂结合音频原生 LLM、请求校验与本地急停旁路 | 固定托盘初测 20 次停止口令全停，口令结束至末次关节运动中位 **`210 ms`** |

检验“边说边做”的连续交互打断顺序可参考仿真基准 `ELLSA-Bench`（`2612.11226`）；房间级三维几何混响声源导航则由 `SoundSpaces 2.0`（`2206.08312`）奠定基准，其空间声学与阵列 DOA 底座见[第 18 章](18_spatial-array-enhancement-bridge.md)。

<a name="sec-19-5-2"></a>

### 19.5.2 接触声学微瞬态感知：高频隔离、稳健基线 $\mathcal{B}$ 与原始峰度 $\kappa_{\mathrm{raw}}$

机械臂谐波减速器在 `60～800 Hz` 辐射强低频嗡鸣（常高于接触声 `30 dB` 以上），而卡扣硬碰撞仅持续约 `1 ms`，经时频测不准必然铺展为 `2～8 kHz` 宽带弹性应力波；向杯中注水时剩余空气柱 $L_{\mathrm{air}}$ 缩短，四分之一波长共振峰 $f \approx c/(4 L_{\mathrm{air}})$ 亦随之爬升。在 `16 kHz` 下取 `10 ms` 汉宁窗（频点间隔 `100 Hz`）、`5 ms` 帧移与高频带 $\mathcal{K}_{\mathrm{hf}} = \{k \mid f_k \ge 2{,}000\ \mathrm{Hz}\}$ 统计对数平均功率：

$$E_{\mathrm{hf}}[\ell] = 10\log_{10}\!\left(\frac{1}{|\mathcal{K}_{\mathrm{hf}}|}\sum_{k \in \mathcal{K}_{\mathrm{hf}}} \bigl|X[k, \ell]\bigr|^2 + \varepsilon\right) \tag{19-16}$$

式中 $X[k, \ell]$ 为第 $\ell$ 帧实数 FFT 频谱，$\varepsilon = 10^{-18}$ 防对数下溢。为防止长时打滑抬高全局均值掩盖自身，中位数与中位绝对偏差（MAD）均仅在**开头静音校准前缀帧集 $\mathcal{B}$**（`E19-09` 取前 80 帧，即 `0～0.405 s`）上统计，代码中并设 $\tilde{\sigma}_{\mathrm{rob}} = \max(1.4826\,\mathrm{MAD}_{\mathcal{B}},\,0.25\ \mathrm{dB})$ 防止静止基线除零：

$$\tilde{\sigma}_{\mathrm{rob}} = 1.4826 \cdot \mathrm{median}_{\mathcal{B}}\!\left(\bigl|E_{\mathrm{hf}} - \mathrm{median}_{\mathcal{B}}(E_{\mathrm{hf}})\bigr|\right), \qquad z[\ell] = \frac{E_{\mathrm{hf}}[\ell] - \mathrm{median}_{\mathcal{B}}(E_{\mathrm{hf}})}{\tilde{\sigma}_{\mathrm{rob}}} \tag{19-17}$$

式中 $\mathcal{B}$ 为因果静音校准前缀集合，$1.4826 \approx 1/\Phi^{-1}(0.75)$ 将正态总体的 MAD 校准为一致标准差估计，$z[\ell]$ 为第 $\ell$ 帧高频异常标准化得分。对越过门限 $z[\ell] \ge z_{\mathrm{th}}$ 的连通段，高通滤出高频波形 $x_{\mathrm{hf}}[n]$ 并计算**原始四阶峰度 $\kappa_{\mathrm{raw}}$**：

$$\kappa_{\mathrm{raw}} = \kappa_{\mathrm{hf}} = \frac{\frac{1}{N}\sum_{n=0}^{N-1} x_{\mathrm{hf}}[n]^4}{\left(\frac{1}{N}\sum_{n=0}^{N-1} x_{\mathrm{hf}}[n]^2\right)^2} \tag{19-18}$$

式中 $N$ 为活跃段采样点数，$\kappa_{\mathrm{raw}}$（即代码字段 `hf_kurtosis` 对应的 $\kappa_{\mathrm{hf}}$）为**原始峰度**——高斯平稳摩擦噪声理论值为 **`3.0`**，严格区别于第 20 章 `E20-04 / E20-10` 采用的**超额峰度** $\kappa_{\mathrm{ex}} = \kappa_{\mathrm{raw}} - 3$（高斯值为 `0.0`）。在 `E19-09` 中，`2 kHz` 高通抑嗡达 **`37.48 dB`**，在 $z \ge 5.5$ 下精准检出两起事件：事件 1 卡扣撞击（离线起点 `0.795 s`，较真值 `0.800 s` 误差 `5.0 ms`，活跃帧移 `10.0 ms`，$\kappa_{\mathrm{raw}} = \mathbf{10.37}$）与事件 2 杯体打滑（起点 `1.550 s`，活跃 `445.0 ms`，$\kappa_{\mathrm{raw}} = \mathbf{3.71}$）。

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $X[k,\ell],\ \mathcal{K}_{\mathrm{hf}}$ | 输入 | 第 $\ell$ 帧实数 FFT 频谱与 `≥ 2 kHz` 高频频点集合 | 复频谱，滤除伺服低频嗡鸣 |
| $E_{\mathrm{hf}}[\ell],\ \mathcal{B}$ | 状态 | 第 $\ell$ 帧高频对数平均功率与开头静音校准前缀帧集 | 单位 `dB`，`E19-09` 取前 `80` 帧（`0～0.405 s`） |
| $\tilde{\sigma}_{\mathrm{rob}},\ z[\ell]$ | 状态 | 基于 MAD 的稳健标准差估计与第 $\ell$ 帧异常标准化得分 | `dB` 与无量纲，`E19-09` 门限 $z_{\mathrm{th}} = 5.5$ |
| $x_{\mathrm{hf}}[n],\ N$ | 状态 | 活跃段经 `2 kHz` 高通滤波后的波形样本及总点数 | 零均值实序列，$N \ge 1$ |
| $\kappa_{\mathrm{raw}}$ | 输出 | 原始四阶峰度，区分尖脉冲撞击与平稳擦刮打滑 | 无量纲；平稳高斯噪声约 `3.0`，硬碰常 `>= 5.0` |

> **峰度直觉算例与失效边界**：对比两段同样 $N = 10$、均方能量同为 `1` 的序列：10 点全为 $\pm 1$ 的均匀波动给出 $\kappa_{\mathrm{raw}} = 1 / 1^2 = \mathbf{1.0}$；把全部能量压进单点尖峰（1 点为 $\sqrt{10}$、其余 9 点为 `0`），四次方均值跃升至 `10`，计算得到 $\kappa_{\mathrm{raw}} = 10 / 1^2 = \mathbf{10.0}$。可见能量相同但越尖锐脉冲，峰度越高。**失效边界**：式 `(19-16)`～`(19-18)` 依赖低频嗡鸣与高频接触的频段分离假设；若车间存在高速打磨、气枪吹扫或金属磨削等 `> 2 kHz` 强宽带噪声，高频底噪会被整体抬高导致漏检或误报，须结合腕部力矩传感与固体传导接触麦做共模抑制。

> **即学即听 19-B `[真实工业/语音衍生听觉对照]`：接触声学微瞬态与车间急停（共享增益 `1.3056`，试听前请调低音量）**
>
> 两段 `2.56 s / 16 kHz` 音频均基于真实母源确定性处理衍生（`E19-09` 练习核沿用纯 NumPy 合成信号，峰度与抑嗡口径互不混用）：
>
> | 试听音频（`2.56 s / 16 kHz`） | RMS / Peak (dBFS) | 焦点时间戳与声学标定 | 盲听要点 |
> |---|---:|---|---|
> | [`ch18_robot_contact_slip_impact.wav`](../codes/chapters/ch18/audio/ch18_robot_contact_slip_impact.wav) | $-17.296$ / $-3.509$ | 真实 CWRU 轴承母源（`ind_machine_healthy_real.wav` + `ind_machine_fault_real.wav`）：`0.795 s` 卡扣冲击（`15.0 ms`，$\kappa_{\mathrm{raw}}=\mathbf{22.74}$）→ `1.545 s` 打滑（`455.0 ms`，$\kappa_{\mathrm{raw}}=\mathbf{9.11}$） | 高通抑嗡 **`85.02 dB`**（区别于 `E19-09` 纯 NumPy 合成核 `10.37 / 3.71 / 37.48 dB`）；对比 `0.80 s` 清脆“咔哒”与后段沙沙擦刮 |
> | [`ch18_voiceguard_estop_workshop.wav`](../codes/chapters/ch18/audio/ch18_voiceguard_estop_workshop.wav) | $-17.959$ / $-1.412$ | `0.00–1.20 s` 真实工业机器噪声（`ind_machine_healthy_real.wav`）→ `1.20–1.56 s` 真实普通话急停语音（`zh_male_clean.wav`，`+3.0 dB` 有效 SNR） | 体验强车间机器底噪下急停语音起音（录音不用于测定硬件停机时长） |

<a name="sec-19-5-3"></a>

### 19.5.3 `VoiceGuard` 具身急停阻尼净空与 `SocialVLA` 多模态提前干预

先区分原型实测与教学模型：`VoiceGuard`（`2611.19984`）固定托盘实测的是“口令结束至末次关节运动”中位 `210 ms`；下方核心式 4 用牛顿运动学拆解反应延迟段与匀减速制动段，用于定量比较不同通信与动作块时延假设（不替代实体机安全认证）。

![图 19-SVG 跨帧率 25→90 Hz 重采样与具身语音急停阻尼净空轨迹](../figures/svg/svg_ch19_av_sync_estop.svg)

**三问读懂图 19-SVG**：

- **① 上栏 `(a)` 为何呈现周期性阶梯滞后？** 上栏对比真实连续轨迹（唇动或伺服指令）与 `25→90 Hz` 零阶保持（ZOH）阶梯：因频率比 `90/25 = 3.6` 非整数倍，每 5 个源帧呈现 `4-4-3-4-3` 拍交替节律，留下 `20.0 ms` 平均滞后与 `11.55 ms` 抖动标准差，更平滑的高阶 FOH 与前瞻线性插值对比见 `§19.1.1` 与 `E19-03`。
- **② 下栏 `(b)` 为何证明本地硬件旁路不可妥协？** 相同 `0.35 m/s` 初速与 `15.0 cm` 安全净空下，下栏绘制 `65 ms` 端侧直通（`4.73 cm`）、`240 ms` 本地缓冲（`10.85 cm`）与 `885 ms` 云端加半块动作块（`33.43 cm` 越界）三条制动曲线，满块 `1,385 ms / 50.93 cm` 极端工况见下文验算与 `E19-10`。图中端侧两段拆解（唤醒 `25 ms` 加确认 `40 ms` 共 `65 ms`）与 `E19-10` 三段拆解（采帧 `20 ms` 加检测 `35 ms` 加总线 `10 ms` 共 `65 ms`）总反应时长完全一致。
- **③ 上下两栏共享什么底层设计规律？** 慢时钟分支（`25 Hz` 视听流或 `1 Hz` 动作块）不应牵制快感知与安全回路：数字人靠可控持音实现 PTS 锁相，机械臂靠硬件总线旁路夺回毫秒级急停主权。

#### 核心式 4：`VoiceGuard` 具身急停制动距离与最大安全速度包络（`E19-10`）

**生活直觉**：高速行驶的汽车踩刹车前，司机眨眼和抬脚的“反应时间”里车子仍在全速前冲；只要反应时间太长，哪怕装上全世界最强的刹车片，车头也早已越过安全线。

记总反应时间 $t_{\mathrm{react}}$ 为采帧、检测、总线、云端推理与动作块残余等待之和，机械臂末端以初速 $v_0 \ge 0$ 匀速前冲 $t_{\mathrm{react}}$ 后以最大减速度 $a_{\mathrm{brake}} > 0$ 匀减速归零，总制动距离 $d_{\mathrm{stop}}$ 为：

$$t_{\mathrm{react}} = t_{\mathrm{frame}} + t_{\mathrm{det}} + t_{\mathrm{bus}} + t_{\mathrm{llm}} + t_{\mathrm{chunk}}, \qquad d_{\mathrm{stop}}(v_0) = \underbrace{v_0\,t_{\mathrm{react}}}_{d_{\mathrm{react}}} + \underbrace{\frac{v_0^2}{2\,a_{\mathrm{brake}}}}_{d_{\mathrm{decel}}} \tag{19-19}$$

其中 $d_{\mathrm{react}}$ 为反应滑行段位移，$d_{\mathrm{decel}}$ 为机械匀减速段位移。反过来，在给定安全净空 $d_{\mathrm{clear}}$ 约束 $d_{\mathrm{stop}}(v) \le d_{\mathrm{clear}}$ 下，求解一元二次方程非负根得出最大安全运行速度 $v_{\max}$：

$$v_{\max} = -a_{\mathrm{brake}}\,t_{\mathrm{react}} + \sqrt{\bigl(a_{\mathrm{brake}}\,t_{\mathrm{react}}\bigr)^2 + 2\,a_{\mathrm{brake}}\,d_{\mathrm{clear}}} = a_{\mathrm{brake}}\left(\sqrt{t_{\mathrm{react}}^2 + \frac{2\,d_{\mathrm{clear}}}{a_{\mathrm{brake}}}} - t_{\mathrm{react}}\right) \tag{19-20}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $t_{\mathrm{frame}}, t_{\mathrm{det}}, t_{\mathrm{bus}}$ | 输入 | 本地音频分帧、关键词检测与硬件总线制动下发延迟 | 单位 `s`（`E19-10` 合计 `65 ms = 0.065 s`） |
| $t_{\mathrm{llm}}, t_{\mathrm{chunk}}$ | 输入 | 云端高层推理与开环动作块残余阻塞等待时长 | 本地旁路均为 `0`；云端+半/满块取 `320 + 500/1000 ms` |
| $v_0,\ a_{\mathrm{brake}}$ | 状态 | 机械臂末端初始接近速度与最大安全制动减速度 | `m/s` 与 `m/s^2`（`E19-10` 取 `0.35 m/s`、`2.5 m/s^2`） |
| $d_{\mathrm{clear}}$ | 约束 | 人机安全净空距离红线 | 单位 `m`（`E19-10` 取 `0.15 m = 15 cm`） |
| $d_{\mathrm{stop}},\ v_{\max}$ | 目标 | 总制动滑行距离（反应段加减速段）与不撞线的最高允许臂速 | 单位 `m` 与 `m/s`，满足 $d_{\mathrm{stop}}(v_{\max}) = d_{\mathrm{clear}}$ |

> **30 秒代入验算**：取 $v_0 = 0.35\ \mathrm{m/s}$、$a_{\mathrm{brake}} = 2.5\ \mathrm{m/s^2}$、$d_{\mathrm{clear}} = 0.15\ \mathrm{m}$，纯机械减速段恒为 $d_{\mathrm{decel}} = 0.35^2/(2\times 2.5) = \mathbf{2.45\ \mathrm{cm}}$。本地旁路 $t_{\mathrm{react}} = 0.065\ \mathrm{s}$ 时，$d_{\mathrm{stop}} = 2.275 + 2.45 = \mathbf{4.725\ \mathrm{cm}} \ll 15\ \mathrm{cm}$，$v_{\max} = 2.5(\sqrt{0.065^2+0.12}-0.065) \approx \mathbf{0.719\ \mathrm{m/s}}$；绕云端加平均半块阻塞 $t_{\mathrm{react}} = 0.885\ \mathrm{s}$ 时，$d_{\mathrm{stop}} = 30.975 + 2.45 = \mathbf{33.425\ \mathrm{cm}}$（冲出净空 `18.425 cm`），满块 $1.385\ \mathrm{s}$ 更达 **`50.925 cm`**、安全速度跌至 **`0.107 m/s`**（相差 **`6.7×`**）。保留两位小数时，`4.725 / 33.425 / 50.925 cm` 按四舍五入记作 `4.73 / 33.43 / 50.93 cm`（与图 19-SVG 一致），而 Python 脚本与 `Sim-16` 按浮点偶数舍入显示 `4.72 / 33.42 / 50.92 cm`，两者仅差 `0.01 cm`、精确值完全一致。

<details data-pdf-mode="open-compact"><summary>推导证明：一元二次正根求解、高延迟渐近展开与最大允许反应时间</summary>

1. **正根推导**：令 $d_{\mathrm{stop}}(v) = d_{\mathrm{clear}}$，整理为 $\frac{1}{2a_{\mathrm{brake}}}v^2 + t_{\mathrm{react}}v - d_{\mathrm{clear}} = 0$；同乘 $2a_{\mathrm{brake}}$ 得 $v^2 + 2a_{\mathrm{brake}}t_{\mathrm{react}}v - 2a_{\mathrm{brake}}d_{\mathrm{clear}} = 0$，由求根公式取唯一非负根导出式 `(19-20)`。反解 $t_{\mathrm{react}}^{\max} = d_{\mathrm{clear}}/v_0 - v_0/(2a_{\mathrm{brake}})$，在 $v_0=0.65\ \mathrm{m/s}$ 下得 $t_{\mathrm{react}}^{\max}\approx 100.8\ \mathrm{ms}$，揭示了 `< 100 ms` 急停红线的物理来源（若计制动扭矩建压时长 $t_{\mathrm{ramp}}$ 还须追加 $\frac{1}{2}v_0 t_{\mathrm{ramp}}$）。
2. **双端退化极限**：当 $t_{\mathrm{react}}\to 0$ 时退化为经典匀减速公式 $v_{\max}=\sqrt{2a_{\mathrm{brake}}d_{\mathrm{clear}}}$；当 $t_{\mathrm{react}}\gg\sqrt{2d_{\mathrm{clear}}/a_{\mathrm{brake}}}$ 时一阶泰勒展开得 $v_{\max}\approx d_{\mathrm{clear}}/t_{\mathrm{react}}$，此时速度完全被延迟锁死，盲目加大电机扭矩无济于事。

</details>

> **失效边界**：模型假定瞬时建立恒定减速度且仅反映反应与减速阶段；真机负载变化、关节柔性、力矩斜坡建压与车间强噪误检均会拉长实测停机距离，必须配合 ISO/TS 15066 物理力矩限制器与实机标定。

在高层预警侧，**`SocialVLA`**（`2610.02360`）在完整停止词说出之前捕获人类非语言反应。记三类条件独立传感通道 $c \in \{g, v, s\}$ 的瞬时故障后验概率为 $p_c(t)$，减去故障基线先验概率 $\pi_0$ 的对数几率后求和构成融合对数似然比：

$$\mathrm{LLR}_{\mathrm{fused}}(t) = \sum_{c \in \{g, v, s\}} \left(\ln\frac{p_c(t)}{1 - p_c(t)} - \ln\frac{\pi_0}{1 - \pi_0}\right) \ge \theta_{\mathrm{hold}} \tag{19-21}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $g$ | 声学通道 | 副语言惊呼/喘息通道（gasp），非词汇突发异常声学线索 | $p_g(t)\in(0, 1)$，常比完整词汇早 `200～400 ms` |
| $v$ | 视觉通道 | 身体退缩/惊惧表情通道（visual recoil），第一视角或外部相机检出 | $p_v(t)\in(0, 1)$，与 $g$ 协同抬升早期似然比 |
| $s$ | 语义通道 | 口头停止指令通道（spoken/verbal stop），ASR 检出完整停机词 | $p_s(t)\in(0, 1)$，高置信但到达最晚 |
| $\pi_0$ | 先验 | 故障或危险事件的基线先验概率，逐通道扣除以防三重重复计入先验 | $\pi_0\in(0,1)$，`E19-11` 取 `0.05`（对数几率 `-2.9444`） |
| $\theta_{\mathrm{hold}}$ | 门限 | 触发策略暂停的对数似然比判决阈值 | 标量，`E19-11` 取 `3.5`（单位 `nat`） |

在 `E19-11`（`25 FPS`）中，惊呼与身体退缩协同于第 6 帧 **`240.0 ms`** 越过 `3.5` 门限（`LLR = 6.0236`），比纯口头通道第 14 帧 **`560.0 ms`** 整整抢出 **`320.0 ms`**，在 `0.35 m/s` 臂速下避免 **`11.20 cm`** 危险滑行。需注意式 `(19-21)` 依赖条件独立假设：车间突响巨声在无险 $H_0$ 下同时诱发惊呼 $g$ 与退缩 $v$ 会推高误停率，须引入相关性折减。

![图79 具身 Audio-VLA >2 kHz 接触微瞬态检测（峰度 κ=10.37 与 z≈30 清晰标定）及 假设反应时间 65 ms 的本地制动运动学包络](../figures/fig79_ch17_audiovla_multiclock_control.png)

**读图要点（图 79）**：左图 `(a)` 顶部标注工业接触麦常见 `48 kHz` 硬件示意（`E19-09` 按 `16 kHz` 覆盖 `2–8 kHz` 高频带），展示 `> 2 kHz` 高通抑嗡 `37.5 dB` 后在 `z = 5.5` 上方清晰分离 `t = 0.80 s` 尖针（`κ_raw = 10.37, z ≈ 30` 瞬态卡扣）与 `[1.55, 2.00] s` 宽峰（`κ_raw = 3.71, z ≈ 29` 持续打滑）；右图 `(b)` 对比 `885 / 560 / 240 / 65 ms` 四条仿真制动曲线与 `15 cm` 红虚线，蓝双箭头标出提前 `320 ms` 省下的 `11.2 cm` 滑行距，青绿线在 `0.719 m/s` 交于 `15 cm` 上限。

<a name="sec-19-5-4"></a>

### 19.5.4 智能眼镜与可穿戴端云协同切分

第一视角全双工智能眼镜（如 `Meta Ray-Ban Display` 约 `799 USD` 集成单目波导显示与腕部 sEMG `Neural Band`，以及 `Google Android XR + Project Astra`）仅配 `150～300 mAh` 电池，且受限于太阳穴无风扇皮肤安全温升（`41～43°C` 对应持续功耗 `<= 800 mW`）。记电池容量 $C_{\mathrm{mAh}}$、标称电压 $V_{\mathrm{bat}}$，常驻系统与端侧低功耗前端功耗为 $P_{\mathrm{base}}, P_{\mathrm{edge}}$，云端音视频射频增量功耗为 $P_{\mathrm{cloud}}$、占空比为 $\rho_{\mathrm{cloud}}\in[0,1]$，则平均功耗与续航为：

$$P_{\mathrm{avg}}(\rho_{\mathrm{cloud}}) = P_{\mathrm{base}} + P_{\mathrm{edge}} + \rho_{\mathrm{cloud}}\,P_{\mathrm{cloud}}, \qquad T_{\mathrm{run}} = \frac{60\,C_{\mathrm{mAh}}\,V_{\mathrm{bat}}}{P_{\mathrm{avg}}(\rho_{\mathrm{cloud}})}\ \mathrm{min} \tag{19-22}$$

式中 $C_{\mathrm{mAh}} V_{\mathrm{bat}}$ 为电池总能量（单位 `mWh`），$P_{\mathrm{avg}}$ 单位 `mW`，乘以 `60` 换算为分钟。在 `E19-12` 算例中，取电池 `200 mAh / 3.85 V`（折合 `770.0 mWh`），设 $P_{\mathrm{base}}=160\ \mathrm{mW}$、$P_{\mathrm{edge}}=45\ \mathrm{mW}$、$P_{\mathrm{cloud}}=1{,}450\ \mathrm{mW}$：全时云推流（$\rho_{\mathrm{cloud}}=1$）功耗达 **`1,655.0 mW`**（击穿 `800 mW` 温控红线，续航仅 **`27.9 min`**）；端侧门控将占空比压至 `8%` 后，功耗骤降至 **`321.0 mW`**，续航拉长 **`5.16×`** 至 **`143.9 min`**，同时本地波导显示维持 `< 20 ms` 动到光延迟。

---

<a name="sec-19-6"></a>

## 19.6 失效边界总表与 12 道零 GPU 练习（E19-01 ～ E19-12）

<a name="sec-19-6-1"></a>

### 19.6.1 全章核心机制失效边界总表

| 机制模块 | 一句话可证伪失效边界 | 工程补救手段 |
|---|---|---|
| **数字人 PTS 复用与长程扩散** | 不持音直发 TTS 引发 `>+150 ms` 声超前；开环 AR 误差按 $\sqrt{t}$ 发散 60 s 后溶脸；`LivePortrait/Ditto` 内嵌非商用 InsightFace；`Live Avatar` 实测需 `5×H800/H100` | 按式 `(19-3)` 持音锁相；用双锚点强制（式 `(19-10)`）与 `120 ms` 升余弦阻尼；上线前替换商用清白人脸检测器 |
| **ASD 与 AV-ASR 视觉融合** | 极低信噪比下唇读撞上约 `36%` 同口型（`/p,b,m/`）物理天花板；口罩或大侧脸令唇动归属坍塌 | 联用第 18 章阵列波束成形与 DOA 方位校验；高信噪比动态关停唇读分支省算力 |
| **实时看屏与 Voice-to-GUI** | 固定高帧率推流触发账单暴涨；拥塞不丢旧帧引发跨时空幻觉；无语音确认门控易误触不可逆付款/删库 | 启用 `1.0/0.3 FPS` 抽帧与丢旧保新；优先 DOM/a11y 树并结合 `UITron-Speech` 端到端路线；强制确认门控与逆序回滚 |
| **具身 Audio-VLA 与智能眼镜** | 1 s 动作块叠加云端推理使制动距离冲至 `33.43～50.93 cm` 击穿 `15 cm` 净空；眼镜 `770 mWh` 全时推流仅撑 `27.9 min` | 本地硬件急停旁路叠副语言多模态预警并做实体安全标定；智能眼镜改用端侧低功耗门控按需唤醒云端 |

<a name="sec-19-6-2"></a>

### 19.6.2 12 道零 GPU 练习（正文 5 道核心题 + 7 道折叠拓展题）

全部 12 道练习均配纯 NumPy 零 GPU 实现（入口 [`chapter18_experiments.py`](../codes/chapters/ch18/chapter18_experiments.py)，核心 [`multiclock_avatar_vla.py`](../codes/chapters/ch18/core/multiclock_avatar_vla.py)，音频 [`generate_ch18_audio.py`](../codes/chapters/ch18/examples/generate_ch18_audio.py)），在仓库根目录运行以下命令可在 `< 0.25 s` 内一键核验全部 12 题数值与 4 段 WAV（加 `--exercise E19-XX --trace` 可查分步追踪）：

```bash
.venv/bin/python -m codes.chapters.ch18.chapter18_experiments
.venv/bin/python -m codes.chapters.ch18.examples.generate_ch18_audio --check
```

| 练习阶梯 | 推荐题号与跳转 | 核心训练目标 |
|---|---|---|
| **第一阶 · 热身直觉与边界** | [E19-01](#e19-01)、[E19-07](#e19-07)、[E19-12](#e19-12) | 唇音窗口、看屏成本账本与眼镜功耗红线（§19.1、§19.4、§19.5） |
| **第二阶 · 核心运动学与误差手算** | [E19-03](#e19-03)、[E19-04](#e19-04)、[E19-10](#e19-10) | 晶振漂移、双锚点稳态方差与急停安全包络（§19.1、§19.2、§19.5） |
| **第三阶 · 零 GPU 仿真与状态机** | [E19-02](#e19-02)、[E19-05](#e19-05)、[E19-08](#e19-08) | SyncNet 亚帧恢复、打断阻尼与 GUI 回滚门控（§19.2、§19.4） |
| **第四阶 · ★ 音视频融合与具身声学** | [E19-06](#e19-06)、[E19-09](#e19-09)、[E19-11](#e19-11) | 三人 ASD、同口型极限、接触峰度与副语言急停（§19.3、§19.5） |

#### 正文 5 道核心必做题（`E19-01 / E19-02 / E19-04 / E19-07 / E19-10`）

<a id="e19-01"></a>

#### E19-01：`[热身 · 纸笔]` ITU-R BT.1359 不对称窗口与 Avatar Worker PTS 复用

（1）遵循式 `(19-4)` 三级窗口（严格 $[-60, +40]\ \mathrm{ms}$、可察觉 $[-125, +45]\ \mathrm{ms}$、可接受 $[-185, +90]\ \mathrm{ms}$），判定探针 $\Delta_{\mathrm{sync}} \in \{-150, -120, -60, 0, +40, +60\}\ \mathrm{ms}$ 各自落区。

（2）设 $t_{\mathrm{aud}}^{(0)} = 140\ \mathrm{ms}$、$\tau_{\mathrm{ren}} = 130\ \mathrm{ms}$、$f_v = 25\ \mathrm{FPS}$、前瞻 $L_{\mathrm{la}} = 3$ 帧、网络抖动 $\tau_{\mathrm{net}} = 15\ \mathrm{ms}$，按式 `(19-3)` 求未复用声超前量、最优持音时长 $\tau_{\mathrm{hold}}^*$、复用后残差上界与 $\mathrm{TTFA}_{\mathrm{AV}}$。

<details><summary>参考解答</summary>

1. 分区判定：$-60, 0, +40\ \mathrm{ms}$ 落入严格不可察觉区；$-120\ \mathrm{ms}$ 落入特写可察觉但通用达标区；$-150\ \mathrm{ms}$ 为可接受滞后区；$+60\ \mathrm{ms}$ 越过 $+45\ \mathrm{ms}$ 红线落入可接受超前区。
2. 复用核算：单帧 $T_v = 40.0\ \mathrm{ms}$，3 帧前瞻 $120.0\ \mathrm{ms}$，故 $\tau_{\mathrm{hold}}^* = 120.0 + 130.0 = \mathbf{250.0\ \mathrm{ms}}$。直发 TTS 会产生 `+250.0 ms` 声超前；持音复用后残差压进 $|\Delta_{\mathrm{sync}}| \le T_v/2 = \mathbf{20.0\ \mathrm{ms}}$，端到端首包时延 $\mathrm{TTFA}_{\mathrm{AV}} = 140.0 + 250.0 + 15.0 = \mathbf{405.0\ \mathrm{ms}}$。

</details>

<a id="e19-02"></a>

#### E19-02：`[实验 · 零 GPU]` SyncNet 口型误差指标、偏移恢复与评测盲点

（1）在 `4.8 s / 25 FPS`、16 维单位嵌入上（`seed = 1702`、搜索半径 $S = 10$），按式 `(19-5)`～`(19-7)` 运行 `E19-02` 对比零偏移对齐、音频滞后 3 帧加噪与随机嘴型的 $s^*$、$\hat{\Delta}_{\mathrm{sync}}$、`LSE-D` 与 `LSE-C`。

（2）若谷底三点为 $d(+2)=0.72, d(+3)=0.30, d(+4)=0.70$，手算 $\delta^*$ 与 $\hat{\Delta}_{\mathrm{sync}}$，并说明单看高 `LSE-C` 的盲点。

<details><summary>参考解答</summary>

1. 脚本实测：零偏移得 $s^*=0,\ \hat{\Delta}_{\mathrm{sync}}=0.00\ \mathrm{ms},\ \mathrm{LSE\text{-}D}=\mathbf{0.0},\ \mathrm{LSE\text{-}C}=\mathbf{1.4062}$；滞后 3 帧加噪锁定 $s^*=+3,\ \hat{\Delta}_{\mathrm{sync}}=\mathbf{-119.83\ \mathrm{ms}}$（误差 `0.17 ms`）、$\mathrm{LSE\text{-}D}=\mathbf{0.2977},\ \mathrm{LSE\text{-}C}=\mathbf{1.1015}$；随机嘴型 $\mathrm{LSE\text{-}D}=\mathbf{1.3664},\ \mathrm{LSE\text{-}C}=\mathbf{0.0313}$。
2. 手算亚帧：$\delta^* = (0.72 - 0.70)/[2(0.72 - 0.60 + 0.70)] = 0.02/1.64 \approx +0.0122$ 帧，恢复 $\hat{\Delta}_{\mathrm{sync}} = -(3 + 0.0122)\times 40 \approx \mathbf{-120.49\ \mathrm{ms}}$。工况 B 早已超特写窗 `60 ms` 但 `LSE-C` 仍达 `1.1015`，故门禁须双联检查 `LSE-C` 与偏移落窗。

</details>

<a id="e19-04"></a>

#### E19-04：`[核心 · 推导]` 长时自回归随机游走漂移 vs. 双锚点平稳收敛

在 `25 FPS` 流式生成中连续推演 `60 s`（$t = 1{,}500$ 帧、$D = 8$、$\sigma = 0.025$）：（1）按式 `(19-8)` 推导开环自回归末帧理论均方根误差 $\mathrm{RMSE}_{\mathrm{AR}}(1500)$；

（2）按式 `(19-10)` 推导拉回强度 $\alpha = 0.18$ 时的平稳渐近误差 $\mathrm{RMSE}_{\mathrm{DA}}(\infty)$ 与理论压缩倍率，并与脚本 64 次蒙特卡洛仿真（`seed = 1704`）对照。

<details><summary>参考解答</summary>

1. 开环自回归：$\mathrm{RMSE}_{\mathrm{AR}}(1500) = 0.025\sqrt{1500} \approx \mathbf{0.9682}$，脚本 64 次仿真实测末帧 RMS 为 **`1.0049`**。
2. 双锚点时间强制：$1-\alpha = 0.82$ 且 $0.82^{3000}\approx 0$，渐近稳态 $\mathrm{RMSE}_{\mathrm{DA}}(\infty) = 0.025/\sqrt{2\times 0.18 - 0.18^2} = 0.025/\sqrt{0.3276} \approx \mathbf{0.0437}$（理论压缩 `22.17×`）；仿真实测 **`0.0446`**，压低 **`22.51×`**。切忌把分母 $2\alpha - \alpha^2$ 错写成 $1-\alpha^2$。

</details>

<a id="e19-07"></a>

#### E19-07：`[热身 · 纸笔]` 实时看屏自适应抽帧 token 账本与 2026-12-25 费率校准

某桌面助手运行 $T = 3{,}600\ \mathrm{s}$（1 小时），每帧 $N_{\mathrm{tok}} = 258$ 视觉 token，按脚本教学单价 `1.00 USD / 1M` token 计费，活跃占比 $\rho_{\mathrm{act}} = 25\%$，活跃 `1.0 FPS`、空闲 `0.3 FPS`。

（1）按式 `(19-15)` 核算有效帧率、1 小时视觉 token 与费用，对比固定 `1.0 FPS`、`5.0 FPS` 与纯空闲（$\rho_{\mathrm{act}} = 0\%$）；

（2）对照 **2026-12-25** 现行商用接口（`gemini-live-1` 1 FPS 视频约 `0.015 USD/min`、`gpt-live-1.2` 全双工 AV `0.07 USD/min` / 待机 `0.02 USD/min`），校准按 token 计费与按会话分钟计费两类成本优化的差异。

<details><summary>参考解答</summary>

1. 脚本精确核算：有效帧率 $f_{\mathrm{eff}} = 0.25\times 1.0 + 0.75\times 0.3 = \mathbf{0.475\ \mathrm{FPS}}$，1 小时总视觉 token $N_{\mathrm{vis}} = 3600\times 0.475\times 258 = \mathbf{441{,}180}$，教学费用 **`0.4412 USD`**；较固定 `1.0 FPS`（`928,800` token、`0.9288 USD`）省 **`52.50%`**，较固定 `5.0 FPS`（`4,644,000` token、`4.6440 USD`）省 **`90.50%`**；纯空闲（`0.300 FPS`）消耗 `278,640` token（`0.2786 USD`），较 `1 / 5 FPS` 分别省 **`70.0% / 94.0%`**。
2. 2026-12-25 费率校准：教学口径 `1.00 USD / 1M` 视觉 token 对应固定 1 FPS 约 `0.9288 USD/h`，与 `gemini-live-1`（`0.015 USD/min` = `0.90 USD/h`）处于同一量级，降低 FPS 可直接省钱；但在 `gpt-live-1.2`（`0.07 USD/min` 音视频、`0.02 USD/min` 待机）等按会话秒计费平台上，单纯降 FPS 不会线性降费，必须借端侧事件门控把静默期切入待机档才能省下 `0.05 USD/min` 差额。

</details>

<a id="e19-10"></a>

#### E19-10：`[核心 · 推导]` `VoiceGuard` 本地急停运动学包络 vs. 动作块延迟墙

在教学假设下，机械臂以初速 $v_0 = 0.35\ \mathrm{m/s}$ 接近用户，安全净空 $d_{\mathrm{clear}} = 15\ \mathrm{cm}$，最大制动减速度 $a_{\mathrm{brake}} = 2.5\ \mathrm{m/s^2}$，本地硬件旁路开销合计 $65\ \mathrm{ms}$（采帧 `20` + 检测 `35` + 总线 `10`）。

按式 `(19-19)`～`(19-20)` 对比以下三种架构的总制动距离 $d_{\mathrm{stop}}$、安全余量与最高安全速度 $v_{\max}$：（a）本地急停旁路（`65 ms`）；（b）叠加云端 `320 ms` + 平均半块 `500 ms`（`885 ms`）；（c）叠加云端 `320 ms` + 满块 `1,000 ms`（`1,385 ms`）。

<details><summary>参考解答</summary>

1. 公共匀减速段 $d_{\mathrm{decel}} = 0.35^2/(2\times 2.5) = \mathbf{2.45\ \mathrm{cm}}$，公共常数 $2d_{\mathrm{clear}}/a_{\mathrm{brake}} = 0.12$。
2. 三方案对比：（a）本地 `65.0 ms`：反应滑行 `2.275 cm`，总计 $d_{\mathrm{stop}} = \mathbf{4.725\ \mathrm{cm}}$（脚本银行家舍入 `4.72 cm`，余量 `10.275 cm`），$v_{\max} = \mathbf{0.719\ \mathrm{m/s}}$；（b）云端+半块 `885.0 ms`：反应滑行 `30.975 cm`，总计 **`33.425 cm`**（脚本 `33.42 cm`，违例冲出 `18.425 cm`），$v_{\max} = \mathbf{0.163\ \mathrm{m/s}}$；（c）云端+满块 `1,385.0 ms`：反应滑行 `48.475 cm`，总计 **`50.925 cm`**（脚本 `50.92 cm`，违例冲出 `35.925 cm`），$v_{\max} = \mathbf{0.107\ \mathrm{m/s}}$。

</details>

<details><summary>拓展练习（7 题）：多时钟、打断、ASD、GUI、接触声学与眼镜功耗</summary>

> 含 7 道拓展题：E19-03 / E19-05 / E19-06 / E19-08 / E19-09 / E19-11 / E19-12。

<a id="e19-03"></a>

#### E19-03：`[核心 · 推导]` 异构多时钟漂移与 25 Hz 至 90 Hz 重采样权衡

某数字人运行 `16 kHz` 音频主时钟、`25 Hz` 口型时钟（相对频偏 `+100 ppm`）与 `90 Hz` 3DGS 渲染时钟：（1）手算时钟比、`60 min` 累计漂移及 `25 Hz` ZOH 的均值、真实 RMS 与去均值抖动标准差；（2）运行 `E19-03` 对 `2.0 s` 的 `2.5 Hz` 张口包络做 `25→90 Hz` 重采样，对比因果 ZOH、因果 FOH 与 1 帧前瞻线性插值的 RMSE 与最大帧间跳变。

<details><summary>参考解答</summary>

1. 时钟比 $90/25 = \mathbf{3.6}$；`60 min` 漂移 $\delta_{\mathrm{drift}} = 10^{-3}\times 3600\times 100 = \mathbf{360.0\ \mathrm{ms}}$（特写下界 `6×`）；`25 Hz`（$T_k=40.0\ \mathrm{ms}$）均匀相位 ZOH 均值 **`20.0 ms`**、真实 RMS $T_k/\sqrt{3}\approx\mathbf{23.094\ \mathrm{ms}}$、抖动标准差 $T_k/\sqrt{12}\approx\mathbf{11.547\ \mathrm{ms}}$（离散 18 拍网格为 `18.889 / 11.529 / 22.129 ms`）。
2. 重采样实测：ZOH（`0 ms` 前瞻）RMSE **`0.12470`**、最大跳变 **`0.3090`**；FOH（`0 ms` 前瞻）RMSE **`0.06468`**；1 帧前瞻线性（`40.0 ms` 前瞻）RMSE **`0.01253`**、最大跳变 **`0.0858`**。

</details>

<a id="e19-05"></a>

#### E19-05：`[实验 · 零 GPU]` 全双工打断三策略运动学对比与双轨倾听相关性

在 `25 FPS`、长 `3.2 s` 的四维表情轨迹中，第 30 帧收到打断且队列尚余 8 帧：（1）手算排空队列的无声空嚼时长，按式 `(19-11)` 与脚本对比硬截断、排空与 `120 ms`（3 帧）升余弦阻尼的峰值速度与加速度；（2）对比 `10 s` 倾听片段中 `200 ms` 因果韵律点头与 `3 s` 静态循环的峰值互相关。

<details><summary>参考解答</summary>

1. 排空 8 帧产生 $8\times 40 = \mathbf{320.0\ \mathrm{ms}}$ 无声空嚼；硬截断无空嚼但峰值速度 **`0.5713`**、峰值加速度 **`0.5718`**；`120 ms` 升余弦阻尼压低峰值速度 `1.91×` 至 **`0.2987`**、峰值加速度 `3.74×` 至 **`0.1527`**。
2. 因果双轨倾听点头互相关达 **`0.4803`**，3 s 静态循环仅 **`-0.0153`**。

</details>

<a id="e19-06"></a>

#### E19-06：`[挑战 ★ · 推导]` 三人脸主动说话人检测（ASD）与 AV-ASR 同口型天花板

（1）三人同框 $p_{\mathrm{vad}}=0.92$、音唇相关 $c=(0.08, 0.78, 0.14)$、$T_{\mathrm{temp}}=0.18$，按式 `(19-12)` 求纯音频与融合后验及信息增益 $\Delta H_{\mathrm{ASD}}$（单位 `bit`）。（2）在式 `(19-13)`～`(19-14)` 取 $p_{a0}=0.03, p_{\mathrm{vis}}=0.36, \gamma_0=-2\ \mathrm{dB}, \beta_{\mathrm{snr}}=0.30$，手算 `-5 dB` 与 `-15 dB` 下的词错率及 `20%` 目标错率处的等效 SNR 增益。

<details><summary>参考解答</summary>

1. 纯音频均分 `0.3067`、熵 `1.5850 bit`；融合空间权重 $w=(0.0195, 0.9533, 0.0272)$，2 号人脸后验 **`0.8770`**，融合熵 `0.3182 bit`，信息增益 $\Delta H_{\mathrm{ASD}} = \mathbf{1.2668\ \mathrm{bit}}$。
2. `-5 dB` 时 $p_{\mathrm{exc}}(-5) \approx 0.7109$，纯音频 WER **`71.96%`**、AV-ASR **`26.46%`**；`-15 dB` 时 $p_{\mathrm{exc}}(-15)\approx 0.9802$，纯音频 `98.08%`、AV-ASR **`35.35%`**（逼近 `36%` 同口型上限）；`e* = 0.20` 处 $\Delta\mathrm{SNR}_{\mathrm{eff}} = \ln(0.80/0.16)/0.30 = \ln 5 / 0.30 \approx \mathbf{5.36\ \mathrm{dB}}$。

</details>

<a id="e19-08"></a>

#### E19-08：`[实验 · 零 GPU]` Voice-to-GUI 混合定位、打断回滚与不可逆确认门控

四步发票流依次为：步 1 打开仪表盘（DOM，可逆，`0.45 s`）、步 2 筛选 Q3（DOM，可逆，`0.35 s`）、步 3 画布导出（像素，可逆，`1.40 s`）、步 4 提交电汇（DOM，不可逆，`0.40 s`）。推演并核验：（a）未授权；（b）已授权完整运行；（c）已授权且 `t = 1.10 s` 语音打断。

<details><summary>参考解答</summary>

四步累计完成时刻 `0.45 / 0.80 / 2.20 / 2.60 s`：（a）未授权停在 `AWAITING_VOICE_CONFIRMATION`（耗时 `2.20 s`，拦截步 4）；（b）完整运行耗时 **`2.60 s`**（DOM `1.20 s`，单步像素占 **`1.40 s` / `53.8%`**）；（c）`t = 1.10 s` 打断进入 `INTERRUPTED_AND_ROLLED_BACK`，取消 `[步 3, 步 4]` 并逆序生成补偿计划 `[步 2, 步 1]`。

</details>

<a id="e19-09"></a>

#### E19-09：`[挑战 ★ · 实验]` Audio-VLA 接触声学高频隔离与撞击/打滑峰度鉴别

在 `16 kHz / 2.56 s` 合成接触信号（`seed = 1709`，`85/170/255 Hz` 伺服嗡鸣，`0.80 s` 卡扣、`1.55–2.00 s` 打滑）上，按式 `(19-16)`～`(19-18)` 取 `10 ms` 窗、`5 ms` 帧移、`f_c = 2 kHz`、$z \ge 5.5$ 运行 `E19-09`：（1）报告低频抑嗡 dB 与两起事件的离线起点、活跃时长及原始峰度 $\kappa_{\mathrm{raw}}$；（2）解释为何用前缀 $\mathcal{B}$ 的中位数加 `1.4826 × MAD` 替代全局均值/标准差，以及 $\kappa_{\mathrm{raw}}$ 与超额峰度 $\kappa_{\mathrm{ex}}$ 的区别。

<details><summary>参考解答</summary>

1. 基线段抑嗡 **`37.48 dB`**；检出事件 1 瞬态卡扣（离线起点 `0.795 s`，误差 `5.0 ms`，活跃 `10.0 ms`，$\kappa_{\mathrm{raw}}=\mathbf{10.37}$）与事件 2 持续打滑（起点 `1.550 s`，活跃 `445.0 ms`，$\kappa_{\mathrm{raw}}=\mathbf{3.71}$）。
2. 前缀 $\mathcal{B}$ 上的中位数与 `1.4826 × MAD` 具 `50%` 崩溃点，避免 `445 ms` 打滑（占总长 `17.4%`）抬高全局阈值掩盖自身；原始峰度 $\kappa_{\mathrm{raw}}$ 高斯值为 `3.0`，比第 20 章超额峰度 $\kappa_{\mathrm{ex}} = \kappa_{\mathrm{raw}} - 3$ 高出常数 `3`。

</details>

<a id="e19-11"></a>

#### E19-11：`[挑战 ★ · 推导]` `SocialVLA` 副语言惊呼与视觉退缩多模态提前干预

在 `25 FPS`（每帧 `40 ms`）网关中，设 $\pi_0 = 0.05$、$\theta_{\mathrm{hold}} = 3.5$，未激活通道停在先验 `0.05`。第 5 帧 $p_g=0.42$，第 6 帧 $p_g=0.68, p_v=0.35$；口头停机第 13 帧 $p_s=0.48$，第 14 帧 $p_s=0.88$。按式 `(19-21)` 求两条路径触发时刻与 `0.35 m/s` 臂速下避免的滑行距离。

<details><summary>参考解答</summary>

基线先验对数几率 $\ln(0.05/0.95) \approx -2.9444$。多模态路径第 5 帧（`200 ms`）$\mathrm{LLR} = \ln(0.42/0.58) + 2.9444 = 2.6216 < 3.5$；第 6 帧（**`240.0 ms`**）$\mathrm{LLR} = 3.6982 + 2.3254 = \mathbf{6.0236} \ge 3.5$ 即刻触发。纯口头第 13 帧 `2.8644 < 3.5`，第 14 帧（**`560.0 ms`**）`4.9368 >= 3.5` 触发。多模态抢出 **`320.0 ms`**，少滑行 $0.35\times 0.320 = \mathbf{11.20\ \mathrm{cm}}$。

</details>

<a id="e19-12"></a>

#### E19-12：`[热身 · 纸笔]` 智能眼镜 770 mWh 端云协同功耗与温控续航核算

智能眼镜内置 `200 mAh / 3.85 V` 电池，镜腿温控上限 `800 mW`，$P_{\mathrm{base}}=160\ \mathrm{mW}$、$P_{\mathrm{edge}}=45\ \mathrm{mW}$、$P_{\mathrm{cloud}}=1{,}450\ \mathrm{mW}$。按式 `(19-22)` 对比全时云推流（`100%`）与端云门控（`8%`）的平均功耗、温控合规性与连续续航及提升倍率。

<details><summary>参考解答</summary>

电池总能量 $E_{\mathrm{bat}} = 200\times 3.85 = \mathbf{770.0\ \mathrm{mWh}}$。全时推流 $P_{\mathrm{avg}} = 160 + 45 + 1450 = \mathbf{1{,}655.0\ \mathrm{mW}}$（超 `800 mW` 违例），续航 $60\times 770/1655 \approx \mathbf{27.9\ \mathrm{min}}$；端云 `8%` 门控 $P_{\mathrm{avg}} = 205 + 116 = \mathbf{321.0\ \mathrm{mW}}$（余量 `479 mW`），续航 $60\times 770/321 \approx \mathbf{143.9\ \mathrm{min}}$，续航拉长 **`5.16×`**。

</details>

</details>

---

## 延伸阅读与核心文献

1. **音画同步标准与口型评测**：ITU-R Recommendation BT.1359-1 (1998); EBU Recommendation R37 (2007); Chung & Zisserman (2016), *SyncNet*, ACCV Workshop; Wav2Lip (`arXiv:2008.10010`).
2. **实时与电影级音频驱动数字人**：LivePortrait (`arXiv:2407.03168`); MuseTalk 1.5 (`arXiv:2410.10122`); Ditto (`arXiv:2411.19509`); Audio2Face-3D (`arXiv:2508.16401`); TaoAvatar (`arXiv:2503.17032`); VASA-1 (`arXiv:2404.10667`); EMO / EMO2 (`arXiv:2402.17485`, `2501.10687`); Hallo / Hallo2 / Hallo3 (`arXiv:2406.08801`, `2410.07718`, `2412.00733`); JoyHallo (`arXiv:2409.13268`); MEMO (`arXiv:2412.04448`); Sonic (`arXiv:2411.16331`); FantasyTalking / FantasyTalking2 (`arXiv:2504.04842`, `2508.11255`); EchoMimic V1–V3 (`arXiv:2407.08136`, `2411.10061`, `2507.03905`); **InfiniteTalk** (`arXiv:2508.14033`); **Wan-S2V / Wan2.2-S2V** (`arXiv:2508.18621`); OmniHuman-1 / 1.5 / 2.0 (`arXiv:2502.01061`, `2508.19209`); Kling Avatar 2.0; HeyGen Avatar IV/V/6; INFP (`arXiv:2412.04037`); Seamless Interaction (`arXiv:2506.22554`); DualTalk (`arXiv:2505.18096`); Live Avatar (`arXiv:2512.04677`); PersonaLive (`arXiv:2512.11253`); Avatar Forcing (`arXiv:2601.00664`, CVPR 2026); AvatarForcing (`arXiv:2603.14331`).
3. **实时看屏流与 Voice-to-GUI 智能体**：MoshiVis (`arXiv:2503.15633`); **UITron-Speech** (`arXiv:2506.11127`); MiniCPM-o 4.5 (`arXiv:2604.27393`); Qwen3.8-Omni & `Qwen-Live-Harness` (`arXiv:2609.25611`); Google `gemini-live-1` / `gemini-live-duplex-1` / `gemini-4-live` & OpenAI `gpt-live-1.2` (2026-12 API docs).
4. **具身 VLA 底座与 Audio-VLA / VSLA 机器人**：SoundSpaces 2.0 (`arXiv:2206.08312`); Unified-IO 2 (`arXiv:2312.17172`); ManiWAV (`arXiv:2406.19464`); SonicSense (CoRL 2024, OpenReview `CpXiqz6qf4`); **$\pi_0$** (`arXiv:2410.24164`) & $\pi_{0.5} / \pi^*_{0.6} / \pi_1$; **GR00T N1** (`arXiv:2503.14734`); VITA-E (`arXiv:2510.21817`); Audio-VLA (`arXiv:2511.09958`); HEAR (`arXiv:2603.16086`, IJRR); SocialVLA (`arXiv:2610.02360`); ListenVLA (`arXiv:2610.16313`); VoiceGuard (`arXiv:2611.19984`); ELLSA-Bench (`arXiv:2612.11226`).
