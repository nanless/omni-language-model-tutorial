# 第 19 章 · 扩展专题 Ⅲ：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA

🌐 **简体中文** ｜ [English](../chapters_en/19_embodied-av-avatars-gui-agents.md)

> **卷二定位与阅读建议**：本章属于**本书《卷二 · 前沿扩展专题》独立进阶章节（不影响卷一主干顺读，按研究/业务方向选修）**，预计精读耗时 **40～55 分钟**（资料截止：`2026-12-25`）。
>
> - **导读路径与生态分流**：本章以“多时钟音频驱动同步接口”为主线，依次展开多时钟锁相（§19.1）、实时数字人同步与防漂移（§19.2）、音视融合边界（§19.3，首遍可略读）、实时看屏抽帧与 Voice-to-GUI 确认门控（§19.4）以及具身本地硬件急停旁路（§19.5）。2026 数字人完整谱系、商用看屏 API 费率及具身 VLA 模型矩阵详见[生态与合规总库](../site/ecosystem.html#tab-repos)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)。
> - **代码、微玩具与交互联动**：零 GPU 代码核沿用历史编号 `ch18`（入口 [`chapter18_experiments.py`](../codes/chapters/ch18/chapter18_experiments.py)）；正文题号与统一 CLI 使用 `E19-01`～`E19-12`。本章接入 Audio Pack v2 的精确 `120 ms` 音画失步对照与紧迫急停指令，可运行 `.venv/bin/python scripts/omni_lab.py toy 12` 亲耳对比 `120 ms` 失步，并联动 [Sim-16 微模拟器](../assets/readme/lab/sim16_av_lipsync_estop.html)与 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html)。

视频通话里数字人嘴唇慢半拍让人立刻出戏，语音指挥电脑操作却因延迟点偏甚至误触付款，车间机械臂听见人喊“停”却因还没演完 1 秒动作块直接撞了上去——三类跨界故障背后藏着同一只拦路虎：**异构多时钟失步**。承接第 9～10 章的全双工语音对话与第 18 章的物理声学前端，本章打通 `16～24 kHz` 音频主时钟与 `25～90 FPS` 数字人、`0.3～10 FPS` 看屏 GUI 以及 `50～1,000 Hz` 具身伺服环的同步与安全边界。

> **最小操作指标盒与 4 项跨界术语（评测红线见第 15 章）**
>
> - **口型同步提前量** $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$（单位 `ms`，本章部分公式亦沿用 $\Delta_{\mathrm{sync}}$ 与之等价）：**正值表示声音先到（超前），负值表示声音晚到（滞后）**，**ITU-R BT.1359 安全窗为 `[-125, +45] ms`，EBU R37 严格窗为 `[-60, +40] ms`**，与脚本滞后量满足 $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}$，与第 8 章式 `(8-7)` 完全一致。
> - **SyncNet 指标** $\mathrm{LSE\text{-}D}\ (\downarrow)$ / $\mathrm{LSE\text{-}C}\ (\uparrow)$：跨帧偏移搜索下音画嵌入最小欧氏距离及中位距离相对谷底的裕度；高 `LSE-C` 不代表无恒定滞后。
> - **核心术语**：**Blendshape** 指 52 组面部肌肉开合权重；**3DGS（三维高斯泼溅）**用数十万个 3D 椭球光点实时光栅化立体人像；**DOM / WAI-ARIA** 指网页或系统原生无障碍控件树（区别于第 6/11 章自适应交错架构 ARIA）；**Action Chunking** 指机器人策略一次输出未来 `0.5～2 s` 连续动作轨迹块。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $\delta_{\mathrm{drift},k}(T),\ \tau_{\mathrm{hold}}^*,\ \mathrm{TTFA}_{\mathrm{AV}}$ | 两异构时钟累计晶振漂移、共享 PTS 最优音频持音缓冲与音画首包时延 | §19.1.1 |
| $\Delta_{\mathrm{AV}}\ (\Delta_{\mathrm{sync}}),\ \mathrm{LSE\text{-}D/C},\ \delta^*$ | ITU-R BT.1359 音画提前量（`[-125, +45] ms`）、SyncNet 距离/置信度与亚帧细化量 | §19.2.1 |
| $\alpha,\ \sigma_\infty,\ w(u_k)$ | 双锚点参考帧拉回强度、无限时长稳态漂移与打断 $C^1$ 升余弦收口权重 | §19.2.2 |
| $\Delta H_{\mathrm{ASD}},\ p_{\mathrm{vis}}$ | 视觉主动说话人信息增益与同口型（`/p,b,m/`）错率下限 | §19.3.1 |
| $f_{\mathrm{eff}},\ R_{\mathrm{save}},\ N_{\mathrm{vis}}$ | 自适应看屏加权有效帧率、视觉 token 节约比与总视觉 token 数 | §19.4.1 |
| $t_{\mathrm{react}},\ d_{\mathrm{stop}},\ v_{\max}$ | 具身急停总反应时间、总制动距离与给定净空下的最高安全臂速 | §19.5.3 |

---

<a name="sec-19-1"></a>

## 19.1 统一主线：多时钟音频驱动同步接口与跨速率对齐数学

纯音频对话只需围绕 `16～24 kHz` 音频主时钟做整数倍下采样；一旦系统长出面孔、光标或机械臂，单一时钟便瓦解为跨越近五个数量级的异构时钟网。以**零阶保持（ZOH）**为例，`25 FPS` 口型每 `40 ms` 更新一帧、中间定格旧帧，故最坏陈旧 `40 ms`、平均陈旧 `20 ms`，抖动标准差为 $T_k/\sqrt{12}$、真实 RMS 为 $T_k/\sqrt{3}$（`E19-03`）：

| 子系统 | 频率 $f_k$ / 周期 $T_k$ | ZOH 最坏陈旧度 | ZOH 抖动标准差 | 核心物理约束 |
|---|---|---:|---:|---|
| **音频 PCM 波形** | `16～24 kHz` / `0.04～0.06 ms` | `0.06 ms` | `0.02 ms` | 连续声压与声道共振保真 |
| **神经语音编解码帧** | `12.5～50 Hz` / `20～80 ms` | `80.0 ms` | `23.1 ms` | 语义压缩与流式自回归 |
| **口型运动潜在码** | `25～30 FPS` / `33.3～40 ms` | `40.0 ms` | `11.5 ms` | 协同发音与 `[-60, +40] ms` 窗口 |
| **AR / 3DGS 高刷渲染** | `60～90 FPS` / `11.1～16.7 ms` | `16.7 ms` | `4.8 ms` | 头显 `< 20 ms` 动到光防眩晕 |
| **云端屏幕抽帧** | `0.3～10 FPS` / `100～3,333 ms` | `3,333 ms` | `962 ms` | 视觉 token 成本与上下文上限 |
| **具身 VLA / 伺服控制** | `50 Hz`（伺服 `1,000 Hz`） | `20.0 ms` | `5.8 ms` | 接触阻抗稳定与物理急停距离 |

<a name="sec-19-1-1"></a>

### 19.1.1 晶振漂移、因果重采样与共享 PTS 锁相复用律

多时钟管道像一支各自揣着机械表的乐队：两块表哪怕只差百万分之一百（`100 ppm`），合奏一小时就会错开三分之一秒。设持续时长为 $T$（秒）、第 $k$ 路相对参考音频主时钟的晶振频偏为 $\epsilon_k - \epsilon_{\mathrm{ref}}$（`ppm`），累计同步偏移与标称频率无关：

$$\delta_{\mathrm{drift},k}(T) = T \cdot (\epsilon_k - \epsilon_{\mathrm{ref}}) \times 10^{-6}\ \mathrm{s} = 10^{-3}\,T\,(\epsilon_k - \epsilon_{\mathrm{ref}})\ \mathrm{ms} \tag{19-1}$$

其中 $T$ 为持续运行时长（秒），$\epsilon_k, \epsilon_{\mathrm{ref}}$ 分别为第 $k$ 路子系统与参考音频主时钟的晶振频偏（单位 `ppm`）。标称频率 $f_k$ 为何在右端消失？因为在时长 $T$ 内本地计数脉冲数为 $T f_k (1 + \epsilon_k \times 10^{-6})$，除以标称频率 $f_k$ 折算本地时钟读数时分子分母恰好约去。若摄像头相对音频主时钟快 `+100 ppm`，连续通话 $T = 3{,}600\ \mathrm{s}$ 后漂移高达 **`360.0 ms`**，已是特写数字人 `+40 ms` 红线的 `9×`，长通话必须由锁相环（PLL）或异步采样率转换（ASRC）持续做小数延迟校正。

将低速源流 $\mathbf{x}[m]$（采样率 $f_{\mathrm{src}}$、周期 $T_{\mathrm{src}} = 1/f_{\mathrm{src}}$）重采样至高速目标时刻 $t_j$ 时，记刚过去的源帧序号 $m_j = \lfloor t_j f_{\mathrm{src}} \rfloor$ 与帧内小数进度 $\eta_j = t_j f_{\mathrm{src}} - m_j \in [0, 1)$，三类常用算子在挂钟前瞻 `lookahead` 与平均群延迟 $\bar{\tau}_{\mathrm{grp}}$ 上形成清晰权衡：

$$
\begin{aligned}
\hat{\mathbf{x}}_{\mathrm{ZOH}}(t_j) &= \mathbf{x}[m_j], & \text{lookahead} &= 0,\quad \bar{\tau}_{\mathrm{grp}} = \frac{1}{2 f_{\mathrm{src}}} \\
\hat{\mathbf{x}}_{\mathrm{FOH}}(t_j) &= \mathbf{x}[m_j] + \eta_j\bigl(\mathbf{x}[m_j] - \mathbf{x}[m_j - 1]\bigr), & \text{lookahead} &= 0,\quad \bar{\tau}_{\mathrm{grp}} = 0 \\
\hat{\mathbf{x}}_{\mathrm{lin}}(t_j) &= (1 - \eta_j)\,\mathbf{x}[m_j] + \eta_j\,\mathbf{x}[m_j + 1], & \text{lookahead} &= \frac{1}{f_{\mathrm{src}}},\quad \bar{\tau}_{\mathrm{grp}} = 0
\end{aligned} \tag{19-2}
$$

其中 $\hat{\mathbf{x}}_{\mathrm{ZOH}}, \hat{\mathbf{x}}_{\mathrm{FOH}}, \hat{\mathbf{x}}_{\mathrm{lin}}$ 依次为零阶保持、因果一阶外推与 1 帧前瞻线性插值输出，`lookahead` 为等待未来帧的前瞻时长，$\bar{\tau}_{\mathrm{grp}}$ 为相对原时间戳的平均群延迟。以 `25 Hz` 爆破音张嘴轨迹 `[0.2, 0.8, 0.2]`（对应 `0 / 40 / 80 ms`）在 $t_j = 60\ \mathrm{ms}$（$\eta_j = 0.5$）手算为例：

| 重采样方法 | 在 $t_j = 60\ \mathrm{ms}$（$\eta_j = 0.5$）的算式 | 输出结果 | 挂钟前瞻 | 平均群延迟 | 直观诊断 |
|---|---|---:|---:|---:|---|
| **ZOH 零阶保持** | 直接抄 `40 ms` 旧值 `0.8` | `0.8` | `0 ms` | `20 ms` | 零等待，但画面比真实动作陈旧半帧 |
| **FOH 因果外推** | `0.8 + 0.5 × (0.8 - 0.2)` | **`1.1`** | `0 ms` | `0 ms` | 零等待，但在尖峰拐点冲出 `[0, 1]` 过冲 |
| **前瞻线性插值** | `0.5 × 0.8 + 0.5 × 0.2` | **`0.5`** | **`40 ms`** | **`0 ms`** | 挂钟多等 1 帧，但标着 `60 ms` 的嘴型无偏移 |

`E19-03` 将 `25 Hz` 的 `2.5 Hz` 音节曲线升频至 `90 Hz` 时，ZOH 的 RMSE 为 **`0.125`**（最大帧间跳变 `0.309`），FOH 降至 **`0.065`**，付出 `40 ms` 前瞻的线性插值则把 RMSE 压低十倍至 **`0.013`**（最大跳变 `0.086`）。对 `25 → 90 Hz`（频率比 `3.6`）同起点离散 18 拍周期网格，ZOH 均值陈旧度 `18.9 ms`、抖动标准差 `11.5 ms`，与连续均匀相位模型（`20.0 ms` / `11.5 ms`）高度吻合。

快慢分支合流时必须遵循**共享呈现时间戳（PTS）复用律**：设音频首包在 $t_{\mathrm{aud}}^{(0)}$ 抵达，视觉支路需 $L_{\mathrm{la}}$ 帧前瞻（帧率 $f_v$）加 $\tau_{\mathrm{ren}}$ 渲染，网络抖动为 $\tau_{\mathrm{net}}$，复用器须在音频侧主动注入等量持音缓冲 $\tau_{\mathrm{hold}}^*$，令音画按同一 PTS 同拍播发：

$$\tau_{\mathrm{hold}}^* = \frac{L_{\mathrm{la}}}{f_v} + \tau_{\mathrm{ren}}, \qquad \bigl|\Delta_{\mathrm{sync}}^{\mathrm{mux}}\bigr| \le \frac{1}{2 f_v}, \qquad \mathrm{TTFA}_{\mathrm{AV}} = t_{\mathrm{aud}}^{(0)} + \tau_{\mathrm{hold}}^* + \tau_{\mathrm{net}} \tag{19-3}$$

其中 $\tau_{\mathrm{hold}}^*$ 为最优音频持音缓冲，$\Delta_{\mathrm{sync}}^{\mathrm{mux}}$ 受离散视频帧格限制最多残余半格误差（`25 FPS` 下 `<= 20 ms`），$\mathrm{TTFA}_{\mathrm{AV}}$ 为端到端音画首包时延。在 `E19-01` 算例中，取音频首包 $t_{\mathrm{aud}}^{(0)} = 140\ \mathrm{ms}$、前瞻 $L_{\mathrm{la}} = 3$ 帧、帧率 $f_v = 25\ \mathrm{FPS}$、渲染 $\tau_{\mathrm{ren}} = 130\ \mathrm{ms}$ 与网络抖动 $\tau_{\mathrm{net}} = 15\ \mathrm{ms}$：不持音直发 TTS 会造成 **`+250.0 ms`** 声超前，经 $\tau_{\mathrm{hold}}^* = \mathbf{250.0\ \mathrm{ms}}$ 锁相后残余偏斜压入 `<= 20 ms`，总首包为 **`405.0 ms`**。

![图136 实时数字人多时钟锁相接口：24 kHz 音频主时钟、12.5 Hz 语音流、25–30 fps 到 90 Hz 共享 PTS 锁相时序与 SRO 锁相环防漂移](../figures/fig136_concept_avatar_multiclock_sync.png)

**图 136** 呈现了这一锁相架构：全链路以 `24 kHz` 硬件 PCM 晶振为唯一 PTS 原点（由 WebRTC RTCP SR 在端侧映射），音频队列按渲染总耗时 $\Delta_{\mathrm{render}}$ 补偿持音后再同拍输出，关键帧经 SLERP 球面插值升频至 `90 Hz`，下方绿色 PLL 曲线则将 `30 min` 内 `+60 ppm`（`+108 ms`）的晶振漂移稳压回容差带。

在 WebRTC 生产部署中，维持这条多时钟锁相链路可归结为四步工程排查清单：第一，统一用音频硬件采样时钟派生所有视频与动作帧的 PTS，切忌以视频帧率反向牵引音频；第二，按实测 P95 渲染耗时设定音频持音上限，并在出现偶发 GPU 抖动时优先微调视频丢帧而非反复拉扯音频变速；第三，对连续超过 15 分钟的长通话启用 RTCP SR 时钟漂移监测，一旦累计偏移接近 `15 ms` 即做平滑小数重采样；第四，将端到端首包延迟 $\mathrm{TTFA}_{\mathrm{AV}}$ 与口型偏斜 $\Delta_{\mathrm{sync}}$ 写入同一条线上监控看板，避免为了压低首包而悄悄关闭音频持音队列。

> **失效边界**：式 `(19-3)` 要求渲染尾延迟稳定有界且 $\mathrm{TTFA}_{\mathrm{AV}}$ 低于对话容忍上限（约 `1.0～1.5 s`）；GPU 争抢导致渲染毛刺或长通话未重锁漂移时，静态缓冲会耗尽并退化为跳帧失步。

---

<a name="sec-19-2"></a>

## 19.2 实时音频驱动数字人：感知窗口、双锚点防漂移与双工阻尼

把全双工 Voice Agent 装上动态面孔，工程上必须跨过三道硬槛：心理声学不对称口型窗、分钟级扩散身份防漂移，以及全双工倾听与打断瞬间的面部自然收口。

> **VLA 视觉-语言-动作 101 垫脚石**：视觉-语言-动作模型（VLA，Vision-Language-Action）把多模态大模型接入机器人感知与伺服环，读入视觉画面、语音指令与接触声后以 `5～10 Hz` 吐出未来 `0.5～2.0 s` 动作块。另须消歧：**本章 `ARIA` 指网页无障碍树 WAI-ARIA**，区别于第 6/11 章自适应交错架构 ARIA。

![图 19-ARCH-1：具身数字人三路线、Voice-to-GUI 双系统与 Audio-VLA 硬件急停全景](../figures/svg/svg_arch_ch19_avatar_vgui_audiovla_systems.svg)

**图 19-ARCH-1** 将数字人、看屏 GUI 智能体与具身 Audio-VLA 三类跨时钟系统收拢到同一条底律：慢时钟渲染或规划不可阻塞快感知与安全回路。上栏对比数字人三条路线——`TaoAvatar` 3DGS（`90 FPS / 11 ms`）、电影级 2D 视频扩散与双锚点流式 DiT（60 s 漂移压低 `22.2×`、配 `120 ms` 升余弦阻尼），全链路靠共享 PTS 守住 **ITU-R BT.1359 `[-125, +45] ms`** 与 **EBU R37 `[-60, +40] ms`**；中下两栏对称展示数字世界与物理世界的硬安全闸门——看屏 Voice-to-GUI 以 `1.0 / 0.3 FPS` 抽帧省 `52.5%` 视觉 token，优先 WAI-ARIA/DOM 定位并对不可逆写操作加语音确认与逆序回滚，而具身 Audio-VLA 用 `> 2 kHz` 接触声抑电机嗡鸣 `37.5 dB` 并凭 `< 50 ms` 本地硬件急停旁路绕开云端 LLM 与动作块直连伺服总线。选型判据明确：凡涉及唇音感知窗、资金不可逆写入或物理碰撞净空，均须把快回路与慢规划彻底解耦。

<a name="sec-19-2-1"></a>

### 19.2.1 ITU-R BT.1359 不对称容忍窗与 SyncNet 口型同步对比

空气声速仅约 `343 m/s`，远距离发声天然比画面略晚，大脑几乎不会遇见“未张嘴先出声”的因果倒置，因此对**声音早于画面（正值）**极为苛刻。全书统一采用 **ITU-R BT.1359 / EBU R37** 提前量符号 $\Delta_{\mathrm{sync}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$：

$$
\begin{aligned}
\text{Tight Avatar Window (EBU R37 / BT.1359 prod):} &\quad -60\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +40\ \mathrm{ms} \\
\text{Detectability Threshold (ITU-R BT.1359-1):} &\quad -125\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +45\ \mathrm{ms} \\
\text{Acceptability Limit (ITU-R BT.1359-1):} &\quad -185\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +90\ \mathrm{ms}
\end{aligned} \tag{19-4}
$$

其中 $\Delta_{\mathrm{sync}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ 为音频提前量（正值代表声早于画、负值代表声滞后）。同为 `60 ms` 偏移，声滞后 `-60 ms` 稳落特写严格窗，声超前 `+60 ms` 却双双击穿 `+40 ms` 与 `+45 ms` 红线；而声滞后 `-120 ms` 在特写嘴唇上已超出严格窗 `60 ms`。

为自动度量唇音贴合度，SyncNet / Wav2Lip（`arXiv:2008.10010`）在候选整数帧移 $s \in [-S, S]$（有效重叠帧集 $\Omega_s$）上滑动比对嘴部视觉嵌入 $\mathbf{v}_t$ 与 `200 ms` 音频嵌入 $\mathbf{a}_{t+s}$，计算距离曲线 $d(s)$ 与最优整数偏移 $s^*$：

$$d(s) = \frac{1}{|\Omega_s|} \sum_{t \in \Omega_s} \bigl\|\mathbf{v}_t - \mathbf{a}_{t+s}\bigr\|_2, \qquad s^* = \arg\min_{s \in [-S, S]} d(s) \tag{19-5}$$

其中 $d(s)$ 为偏移 $s$ 帧时的平均欧氏距离，$s^* > 0$ 表示音频须向右挪动才能追上画面（即声音滞后）。取中位距离与谷底距离之差定义口型误差 `LSE-D` 与置信裕度 `LSE-C`：

$$\mathrm{LSE\text{-}D} = d(s^*), \qquad \mathrm{LSE\text{-}C} = \mathrm{median}_{s \in [-S, S]} d(s) - d(s^*) \tag{19-6}$$

其中 $\mathrm{LSE\text{-}D}$ 越小代表对齐越贴合，$\mathrm{LSE\text{-}C}$ 越大代表同步谷底相对背景越尖锐。为突破单帧 `40 ms` 分辨率，用谷底及左右相邻三点拟合抛物线细化亚帧偏移 $\delta^*$ 并折回 BT.1359 提前量：

$$\delta^* = \frac{d(s^*-1) - d(s^*+1)}{2\bigl(d(s^*-1) - 2d(s^*) + d(s^*+1)\bigr)}, \qquad \hat{\Delta}_{\mathrm{sync}} = -\frac{s^* + \delta^*}{f_v}\times 1000\ \mathrm{ms} \tag{19-7}$$

其中 $\delta^* \in [-0.5, 0.5]$ 为亚帧校正量，$f_v$ 为视频帧率（`25 FPS`），前置负号把正帧移精确折回“声滞后为负”约定。手算验算：取 $f_v = 25\ \mathrm{FPS}$、谷底 $s^* = +3$ 且 $d(+2)=0.72, d(+3)=0.30, d(+4)=0.70$，代入得 $\delta^* = 0.02 / 1.64 \approx +0.012$ 帧，恢复 $\hat{\Delta}_{\mathrm{sync}} \approx \mathbf{-120.5\ \mathrm{ms}}$。在 `E19-02` 三工况对照中：

| `E19-02` 测试工况（`4.8 s / 25 FPS`） | 锁定帧移 $s^*$ | 恢复提前量 $\hat{\Delta}_{\mathrm{sync}}$ | `LSE-D`（越低越好） | `LSE-C`（越高越好） |
|---|---:|---:|---:|---:|
| **工况 A · 零偏移同步** | `0` | `0.0 ms` | **`0.000`** | **`1.41`** |
| **工况 B · 滞后 3 帧加噪** | `+3` | **`-119.8 ms`**（误差 `0.2 ms`） | `0.298` | **`1.10`**（掩盖失步） |
| **工况 C · 随机无关嘴型** | 任意 | 无物理同步意义 | `1.37` | **`0.031`**（近零塌陷） |

这揭示了一个常见评测盲点：**只报 `LSE-C` 会完全掩盖整条音轨的恒定滞后**，线上门禁必须同时核验 $\lvert\hat{\Delta}_{\mathrm{sync}}\rvert$ 落窗与零偏移距离 $d(0)$。

![图78 ITU-R BT.1359 统一符号约定下的数字人单帧音超前红线与 SyncNet −120 ms 滞后盲点警示](../figures/fig78_ch17_lipsync_itu_bt1359.png)

**图 78** 左右两栏印证了上述规律：左栏显示 `TaoAvatar (11.1 ms)`、`LivePortrait (18.0 ms)`、`MuseTalk 1.5 (32.0 ms)` 可直接落入 `+40 ms` EBU 绿带，而 `500 ms` 级流式扩散模型必须经 PTS 持音复用；右栏的棕色点划线虽在 `-120 ms` 处谷底尖锐（`LSE-C = 1.10`），却早已滑出绿色严格窗 `60 ms`。

> **即学即听 19-A `[Audio Pack v2 真实打击乐衍生对照]`：精确 `0 ms` 对齐 vs. `120 ms` 音画失步（共享增益 `0.7616`，试听前请调低音量）**
>
> 两段 `3.60 s / 16 kHz` 音频源自 CC0 真实陶鼓单次打击录音确定性重排（`real_derived_dsp`），严格共享导出增益 `0.7616`、RMS 同为 `-18.0 dBFS`。请配合秒表或下方 `toy 12` 视觉节拍灯（每 `500 ms` 闪烁一次，位于 `0.40 / 0.90 / 1.40 / 1.90 / 2.40 / 2.90 s`）亲耳辨别 `120 ms`（`+1,920` 采样点）的明显滞后感：
>
> | 试听音频（Audio Pack v2） | 敲击时间戳序列 | 相对视觉网格偏移 | 盲听与同步诊断 |
> |---|---|---|---|
> | [`av_sync_0ms.wav`](../assets/audio/v2/scenes/av_sync_0ms.wav) | `0.40, 0.90, 1.40, 1.90, 2.40, 2.90 s` | $\Delta_{\mathrm{sync}} = \mathbf{0.0\ \mathrm{ms}}$ | 鼓点起音与视觉节拍严丝合缝，稳落 `[-60, +40] ms` 特写绿带 |
> | [`av_sync_plus120ms_desync.wav`](../assets/audio/v2/scenes/av_sync_plus120ms_desync.wav) | `0.52, 1.02, 1.52, 2.02, 2.52, 3.02 s` | 延迟 `+120.0 ms`（BT.1359 为 **`-120.0 ms`**） | 明显感到画面先亮、空拍后再出鼓声，超特写严格窗 `60 ms` |
>
> **立即动手（`omni-lab toy 12`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 12`（支持 `--in your_voice.wav`），10 秒内亲耳复现并量化校验 `120 ms` 音画失步对照。

<a name="sec-19-2-2"></a>

### 19.2.2 三大渲染路线权衡与双锚点时间强制防漂移

无论架构如何演进，音频驱动数字人按“动作桥梁”可分为三条工程路线（2026 年 26 个开源与商业系统的完整谱系、算力口径与四层许可审查清单已归口[生态与合规总库](../site/ecosystem.html#tab-repos)与 [HB-06 §3.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3)）：

- **路线一 · 3D 网格 / 3DGS 与隐式关键点**（如 `TaoAvatar`、`Ditto`、`LivePortrait`）：预测肌肉权重、3D 高斯形变或稀疏关键点翘曲，单卡或头显轻松达 `30～90 FPS`（`< 45 ms` 延迟），适合超低延迟互动与 XR 头显，但大幅转头与衣褶发丝动力学受限。商用前注意替换部分管线内嵌的非商用 InsightFace 人脸检测器。
- **路线二 · 电影级 2D 视频扩散 DiT**（如 `Wan2.2-S2V`、`InfiniteTalk`）：直接驱动视频扩散主干生成发丝、躯干手势与镜头运动，适合离线或影视级高保真表演。
- **路线三 · 实时流式扩散与双工交互**（如 `Live Avatar`、`AvatarForcing`）：借块级自回归、单步蒸馏与双锚点时间强制压低延迟，但评估 14B 级开源方案时须核实多卡集群实测口径（如 `5×H800/H100`），避免误当单卡实时能力。

从延迟、算力与许可合规三个工程维度对比，三条路线的落地选型边界十分清晰：

| 渲染路线 | 典型单帧/首帧延迟 | 典型算力形态 | 表现力与主要约束 |
|---|---|---|---|
| **路线一 · 3DGS / 隐式关键点** | `11～45 ms`（`30～90 FPS`） | 单卡消费级 GPU 或 XR 头显 | 零漂移、超低延迟；大幅侧转与发丝衣褶受限，商用须替换非商用人脸检测器 |
| **路线二 · 电影级 2D 视频扩散** | 秒级至离线 | 单卡/多卡数据中心 GPU | 全身手势与电影级质感上限；不适合交互式低延迟双向对话 |
| **路线三 · 实时流式扩散** | `34～514 ms`（含滑窗前瞻） | 单卡 1.3B 或多卡 14B 集群 | 兼顾自然质感与分钟级推流；须靠双锚点防漂移并配合 PTS 音频持音锁相 |

流式视频扩散最棘手的故障是**分钟级身份漂移**：让画家蒙眼凭上一张临摹画下一张，画几十张后五官必然走样。设第 $t$ 帧潜状态相对第 0 帧参考原图的偏移为 $\mathbf{e}_t \in \mathbb{R}^D$，每步去噪引入独立扰动 $\boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I}_D)$，开环自回归下误差方差线性发散、均方根漂移按 $\sqrt{t}$ 无界增长（`E19-04`）：

$$\mathbf{e}_{t} = \mathbf{e}_{t-1} + \boldsymbol{\varepsilon}_t = \sum_{j=1}^{t} \boldsymbol{\varepsilon}_j \implies \mathbb{E}\!\left[\frac{1}{D}\|\mathbf{e}_t\|_2^2\right] = t\,\sigma^2, \qquad \mathrm{RMSE}_{\mathrm{AR}}(t) = \sigma\sqrt{t} \tag{19-8}$$

其中 $\mathbf{e}_t \in \mathbb{R}^D$ 为第 $t$ 帧潜状态偏移，$\sigma$ 为单步去噪扰动标准差，$\mathrm{RMSE}_{\mathrm{AR}}(t)$ 按 $\sqrt{t}$ 无界增长。`Live Avatar`（滚动汇点帧 RSFM）与 `AvatarForcing`（双锚点 KV 强制）的共同物理本质，相当于给画笔拴上一根每步把状态按拉回强度 $\alpha \in (0, 1)$ 拉向第 0 帧原照的橡皮筋：

$$\mathbf{e}_t = \mathbf{x}_t - \mathbf{x}_0 = (1 - \alpha)\,\mathbf{e}_{t-1} + \boldsymbol{\varepsilon}_t = \sum_{j=1}^{t} (1 - \alpha)^{t-j}\,\boldsymbol{\varepsilon}_j \tag{19-9}$$

其中 $(1 - \alpha)$ 为历史偏移的单步保留因子，$\mathbf{x}_0$ 为参考锚点潜状态。对独立扰动求二阶矩并按等比级数求和，无限时长下漂移被锁死在极小稳态常数上界 $\sigma_\infty = \sigma / \sqrt{2\alpha - \alpha^2}$ 内：

$$\mathbb{E}\!\left[\frac{1}{D}\|\mathbf{e}_t\|_2^2\right] = \sigma^2 \sum_{k=0}^{t-1} (1 - \alpha)^{2k} = \sigma^2\,\frac{1 - (1 - \alpha)^{2t}}{1 - (1 - \alpha)^2} \;\xrightarrow{t \to \infty}\; \frac{\sigma^2}{2\alpha - \alpha^2} \tag{19-10}$$

其中 $\alpha \to 0^+$ 时精确退回开环随机游走 $t\sigma^2$，$\alpha \to 1^-$ 时稳态漂移最小却会把角色姿态死锁在原照而丧失表现力。代入 `25 FPS` 持续 `60 s`（$t=1{,}500$ 帧）、$\sigma=0.025$、$\alpha=0.18$：开环自回归末帧理论漂移飙至 **`0.968`**（`E19-04` 实测 `1.005`），双锚点稳态上界仅 **`0.044`**（实测 `0.045`），漂移压低 **`22.2×`**。

![图164 60 秒自回归数字人开环漂移方差发散对比双锚点时间强制稳态收敛及三大架构路线延迟-表现力对照](../figures/fig164_ch18_avatar_drift_and_paradigms.png)

**图 164** 对比了 60 秒下开环方差线性发散与双锚点稳态锁死（图中展示 $\alpha=0.15$ 档压低 RMSE `20.4×`），右栏并列三大路线在首帧延迟与全身表现力之间的折中。其中图 164(b) 标出的四项典型系统定位如下：离线像素 DiT 端汇聚了专注影视级全身动作与光影表现的 `Hallo3`（约 `1,800 ms`）、`Sonic`（约 `2,400 ms`）与 `OmniHuman-1.5`（约 `3,400 ms`），中段实时流式扩散阵营则包含 40 FPS 级表情流式原型 `VASA-1`（约 `170 ms`）及 `500 ms` 级双工流式方案，最左侧则是直接落入 `40 ms` EBU R37 绿带的 3DGS 与隐式关键点方案。若角色出现大角度转身或剧烈换光，过强静态锚点会诱发五官重影，需按需刷新局部关键帧锚点。

#### Case-09 上半场：1 秒数字人两路线逐帧走查与四段实听对照

承接实时具身交互的 **Case-09** 场景：系统要在 `t = 0～1,000 ms` 内同步播出一句 `1.0 s` 应答语音并驱动数字人口型，全链路严格按全仓统一的 $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ 核验 **ITU-R BT.1359 安全窗 `[-125, +45] ms`** 与 **EBU R37 特写严格窗 `[-60, +40] ms`**。下表逐拍对照“2D 像素视频扩散（块渲染耗时 `> 350 ms`，取 `380 ms`）”与“3DGS / Blendshape 90 Hz（单帧 `11.1 ms`，总渲染 `< 45 ms`，取 `28 ms`）”两条路线（假定 TTS 首包于 `t = 140 ms` 到达）：

| 墙钟时刻 | 路线 A：2D 扩散（`380 ms` 渲染，不持音直发音频） | 路线 B：3DGS / Blendshape 90 Hz（`28 ms` 渲染） | 口型同步判定（$\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$） |
|---:|---|---|---|
| `0 ms` | TTS 开始推理，视频等待首段声学特征 | 同左，90 Hz 光栅化管线常驻待命 | 尚未出声，基准 PTS 对齐起点 |
| `140 ms` | 音频首包直发扬声器；2D 扩散尚在去噪 | 音频首包就绪，同时送入 Blendshape 求解 | 路线 A 声音率先响起，面部仍静止 |
| `168 ms` | 2D 扩散仍在去噪（声已超前 `+28 ms` 且持续扩大） | 90 Hz 首帧口型上屏（仅差 `28 ms`） | 路线 B 裸跑 $\Delta_{\mathrm{AV}} = \mathbf{+28\ \mathrm{ms}}$，稳落 EBU `[-60,+40] ms` |
| `250 ms` | 音频已播 `110 ms`，嘴唇纹丝不动 | 已刷新 `8` 帧（微调 `28 ms` 持音后 $\lvert\Delta_{\mathrm{AV}}\rvert \le 5.6\ \mathrm{ms}$） | 路线 A 失步已逼近 `BT.1359` 上界，路线 B 严丝合缝 |
| `520 ms` | 2D 扩散首块终于上屏，$\Delta_{\mathrm{AV}} = 520 - 140 = \mathbf{+380\ \mathrm{ms}}$ | 持续 90 Hz 平滑口型推进，无漂移 | 路线 A 远破 **BT.1359 `+45 ms`**（若改憋音 `380 ms` 则首包飙至 `520 ms`） |
| `1,000 ms` | 语音尾音收束而画面仍拖尾 `380 ms` | 第 90 帧随语音尾音同步收口 | 路线 B 兼得 `< 190 ms` 首包与双绿带零穿帮 |

试听对照方面，除上文 Audio Pack v2 的 [`av_sync_0ms.wav`](../assets/audio/v2/scenes/av_sync_0ms.wav)（$\Delta_{\mathrm{AV}} = 0\ \mathrm{ms}$）与 [`av_sync_plus120ms_desync.wav`](../assets/audio/v2/scenes/av_sync_plus120ms_desync.wav)（$\Delta_{\mathrm{AV}} = -120\ \mathrm{ms}$）打击乐对照外，还可直接收听真实中文男声口型锚点 [`ch18_avatar_lipsync_anchor.wav`](../codes/chapters/ch18/audio/ch18_avatar_lipsync_anchor.wav) 与滞后 3 帧对照 [`ch18_avatar_desync_lag120ms.wav`](../codes/chapters/ch18/audio/ch18_avatar_desync_lag120ms.wav)（共享增益 `1.1806`，视觉节拍位于 `0.32 / 0.80 / 1.28 / 1.76 / 2.24 s`），亲耳验证 `-120 ms` 声滞后虽勉强贴近 BT.1359 `-125 ms` 边缘，却早已超出 EBU R37 `-60 ms` 特写窗 `60 ms`。

<a name="sec-19-2-3"></a>

### 19.2.3 同名双论文消歧与全双工打断升余弦阻尼状态机

检索文献时注意区分 2026 年两篇近名工作：**`Avatar Forcing`**（空格分隔，`arXiv:2601.00664`，KAIST）用因果扩散强迫加 DPO 专注“边听边自然点头”的双工社交临场感；**`AvatarForcing`**（连写，`arXiv:2603.14331`）用 1.3B 单步滑窗加双锚点专注“单卡高吞吐分钟级零漂移渲染”，二者定位互补。

在全双工打断（Barge-In）瞬间，音频可在 `< 50 ms` 内静音，视觉渲染队列却常积压 `4～12` 帧：硬丢队列会致下巴抽搐，放任排空又会留下数百毫秒无声空嚼。工业级做法是在运动潜空间用 $K$ 帧（如 $K=3$ 对应 `120 ms`）按等分进度 $u_k = k/(K+1)$ 施加 **$C^1$ 升余弦权重** $w(u) = \tfrac{1}{2}(1 - \cos(\pi u))$（起止瞬间速度导数严格归零）：

$$\mathbf{m}(t_{\mathrm{int}} + k - 1) = \bigl(1 - w(u_k)\bigr)\,\mathbf{m}_{\mathrm{spk}}(t_{\mathrm{int}} + k - 1) + w(u_k)\,\mathbf{m}_{\mathrm{lst}}(t_{\mathrm{int}} + k - 1) \tag{19-11}$$

其中 $t_{\mathrm{int}}$ 为打断触发帧，$\mathbf{m}_{\mathrm{spk}}, \mathbf{m}_{\mathrm{lst}}$ 分别为说话与倾听运动潜码，$w(u_k) = \frac{1}{2}(1 - \cos(\pi u_k))$ 为升余弦权重。取 $K = 3$（`120 ms`）时，$u_k \in \{0.25, 0.50, 0.75\}$ 给出权重 `{0.146, 0.500, 0.854}`，若打断瞬间张嘴值 `0.80` 过渡至闭嘴 `0.00`，三帧依次平滑收口为 `0.68 → 0.40 → 0.12`。`E19-05` 实测对照如下：

| 打断过渡策略（`25 FPS`，余 8 帧队列） | 无声空嚼时长 | 峰值过渡速度 | 峰值过渡加速度 | 工程诊断 |
|---|---:|---:|---:|---|
| **硬截断（丢弃预渲染帧）** | **`0 ms`** | `0.57` | `0.57` | 下巴瞬时弹回，肉眼可见抽搐 |
| **排空队列（播完 8 帧）** | `320 ms` | 平缓 | 平缓 | 音频已停却继续空嚼近三分之一秒 |
| **`120 ms` 升余弦阻尼（$K=3$）** | **`60 ms` 半衰窗** | **`0.30`**（降 `1.91×`） | **`0.15`**（降 `3.74×`） | 起止速度归零，自然闭口无空嚼 |

同时倾听态改用用户韵律包络 `200 ms` 因果驱动点头，与短语边界互相关从静态循环的 `-0.015` 跃升至 **`0.480`**。过渡帧 $K$ 过小（$K=1$）仍会留抽搐，过大（`> 250 ms`）会重现空嚼；大幅转头姿态角需改用球面插值 SLERP。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim16_av_lipsync_estop.html?embed=1" data-sim-title="Sim-16 真核实验室：跨帧率重采样口型锁相与具身语音急停阻尼净空">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-16 真核实验室——跨帧率重采样口型锁相与具身语音急停阻尼净空
      <span class="sim-embed-sub">按需加载 · Tab 1 交互拖动 ITU/EBU 口型提前量并体验声画节拍；Tab 2 对比 25→90 Hz 重采样与 VoiceGuard 本地急停 vs. 动作块阻塞净空包络</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **互动剧本（[全屏打开 Sim-16](../assets/readme/lab/sim16_av_lipsync_estop.html)）**：在 Tab 1 点 `反例 A（+75 ms 声早于画）` 与 `反例 B（裸发 TTS +250 ms 超窗）` 验证 PTS 持音锁相的必要性；在 Tab 2 点 `反例 C（云端 LLM + 1.0 s 动作块撞击 50.9 cm）` 对比本地急停旁路 `4.7 cm` 安全余量。

---

<a name="sec-19-3"></a>

## 19.3 `[★★ 进阶选读]` 音视频感知增强：ASD 与 AV-ASR 同口型上限

在嘈杂多人现场，视觉画面也能反哺音频前端，解决“谁在说话”的归属难题与极低信噪比下的语音可懂度崩塌。

<a name="sec-19-3-1"></a>

### 19.3.1 主动说话人检测（ASD）贝叶斯融合与信息增益

画面有 $M$ 张人脸时，单声道 VAD 只知全局人声概率 $p_{\mathrm{vad}}$，无法区分说话人；叠加每张嘴唇包络与语音能量的短窗相关得分 $c_m$（经温度 $T_{\mathrm{temp}} > 0$ 做 Softmax 得视觉归属权重 $w_m$），说话人后验与消除的不确定度（信息增益）为（`E19-06`）：

$$P(\text{speaker} = m \;\vert\; \mathbf{a}, \mathbf{V}) = p_{\mathrm{vad}} \cdot \frac{\exp(c_m / T_{\mathrm{temp}})}{\sum_{j=1}^{M} \exp(c_j / T_{\mathrm{temp}})}, \qquad \Delta H_{\mathrm{ASD}} = H_{\mathrm{prior}} - H_{\mathrm{post}} = \log_2 M - \left(-\sum_{m=1}^{M} w_m \log_2 w_m\right) \tag{19-12}$$

其中 $p_{\mathrm{vad}}$ 为音频人声概率，$c_m$ 为第 $m$ 张人脸唇动相关得分，$T_{\mathrm{temp}} > 0$ 为 Softmax 锐化温度，$w_m$ 为视觉归属权重，$\Delta H_{\mathrm{ASD}}$ 为视觉融合消除的归属不确定度（单位 `bit`）。三人同框（$M=3, p_{\mathrm{vad}}=0.92, c=(0.08, 0.78, 0.14), T_{\mathrm{temp}}=0.18$）时，纯音频均分每人仅 `0.307`，融入唇动后 2 号真说话人后验跃至 **`0.877`**，贡献 **`1.27 bit`** 信息增益。佩戴口罩、大侧脸或画外音会令唇动相关度坍塌，需设相关下限门控并结合第 18 章阵列 DOA 方位校验。

![图 19-SVG-1：三人同框主动说话人检测（ASD）唇动聚焦与双唇音 /p,b,m/ 同视素坍缩对照](../figures/svg/svg_ch19_asd_viseme_fusion.svg)

<a name="sec-19-3-2"></a>

### 19.3.2 音视频语音识别（AV-ASR）同口型天花板

低信噪比下融入唇读能大幅挽回识别率，但受制于构音解剖学的**同口型冲突**：双唇音 `/p, b, m/` 嘴唇闭合外观完全一致，声带清浊与鼻腔开合藏在口腔内部不可见（图 19-SVG-1 右栏）。以逻辑斯蒂超额失效率 $p_{\mathrm{exc}}(\gamma) = [1 + \exp(\beta_{\mathrm{snr}}(\gamma - \gamma_0))]^{-1}$ 刻画信噪比 $\gamma$ 下的纯音频底噪错率 $p_{a0}$ 与视觉同口型下限 $p_{\mathrm{vis}}$，两类错率曲线写作（`E19-06`）：

$$\mathrm{WER}_{\mathrm{A}}(\gamma) = p_{a0} + (1 - p_{a0})\,p_{\mathrm{exc}}(\gamma), \qquad \mathrm{WER}_{\mathrm{AV}}(\gamma) = p_{a0} + (p_{\mathrm{vis}} - p_{a0})\,p_{\mathrm{exc}}(\gamma) \tag{19-13}$$

其中 $\gamma$ 为声学信噪比（`dB`），$\gamma_0$ 与 $\beta_{\mathrm{snr}}$ 为曲线中点与斜率。反解达到同一目标错率 $e^* \in (p_{a0}, p_{\mathrm{vis}})$ 所需的等效信噪比差，可得唇读带来的等效信噪比增益：

$$\Delta \mathrm{SNR}_{\mathrm{eff}}(e^*) = \frac{1}{\beta_{\mathrm{snr}}}\left(\ln\frac{1 - e^*}{e^* - p_{a0}} - \ln\frac{p_{\mathrm{vis}} - e^*}{e^* - p_{a0}}\right) = \frac{1}{\beta_{\mathrm{snr}}}\ln\frac{1 - e^*}{p_{\mathrm{vis}} - e^*} \tag{19-14}$$

其中 $\Delta \mathrm{SNR}_{\mathrm{eff}}(e^*)$ 单位为 `dB`。代入 $p_{a0}=0.03, p_{\mathrm{vis}}=0.36, \gamma_0=-2\ \mathrm{dB}, \beta_{\mathrm{snr}}=0.30$，在 $e^* = 0.20$ 处唇读带来 $\frac{\ln 5}{0.30} \approx \mathbf{+5.36\ \mathrm{dB}}$ 等效增益，`-5 dB` 下将 WER 由 `72.0%` 压至 `26.5%`；但在 `-15 dB` 极噪下仍卡在 **`35.4%`**，紧贴 `36%` 同口型物理天花板。

---

<a name="sec-19-4"></a>

## 19.4 实时看屏自适应抽帧与 Voice-to-GUI 确认门控

看屏语音助手与 GUI 操控智能体位于另一端速率冲突：系统要保持 `16～24 kHz` 实时语音通话，同时克制地采样屏幕帧，并安全编排耗时数秒的点击链路。

<a name="sec-19-4-1"></a>

### 19.4.1 实时看屏自适应抽帧节流数学

若把 `30 FPS` 原始录屏直推云端（每帧 `258` 视觉 token），每分钟即耗 `464,400` token，迅速击穿上下文与预算。商业看屏 API（如 Google `gemini-live-1` / `gemini-live-duplex-1`、OpenAI `gpt-live-1.2`）与开源端侧全双工方案（`MiniCPM-o 4.5`、`MoshiVis`、`Qwen-Live-Harness`、LiveKit Agents）的最新费率表与架构细节已归口[生态与合规总库](../site/ecosystem.html#tab-pricing)；工程底层共同收敛于**活跃 / 空闲双态自适应抽帧 + 拥塞丢旧保新原则**。

设会话总时长 $T$（秒）、画面活跃占比 $\rho_{\mathrm{act}} \in [0, 1]$、活跃与空闲抽帧率为 $f_{\mathrm{act}}, f_{\mathrm{idle}}$、单帧编码耗 $N_{\mathrm{tok}}$ token，则有效帧率、相对固定基准 $f_{\mathrm{fix}}$ 的节约比与总视觉 token 数为（`E19-07`）：

$$f_{\mathrm{eff}} = \rho_{\mathrm{act}}\,f_{\mathrm{act}} + (1 - \rho_{\mathrm{act}})\,f_{\mathrm{idle}}, \qquad R_{\mathrm{save}} = 1 - \frac{f_{\mathrm{eff}}}{f_{\mathrm{fix}}}, \qquad N_{\mathrm{vis}} = T\,f_{\mathrm{eff}}\,N_{\mathrm{tok}} \tag{19-15}$$

其中 $f_{\mathrm{eff}}$ 为加权有效帧率，$R_{\mathrm{save}}$ 为相对基准固定帧率 $f_{\mathrm{fix}}$ 的节约比，$N_{\mathrm{vis}}$ 为整场会话消耗的总视觉 token 数。以 1 小时会话（$N_{\mathrm{tok}} = 258$、教学单价 `1.00 USD / 1M` token）对比固定 `1.0 FPS`（`928,800` token）与 `1.0 / 0.3 FPS` 双态自适应策略：

| 画面活跃占比 $\rho_{\mathrm{act}}$ | 有效帧率 $f_{\mathrm{eff}}$ | 1 小时总帧数 | 1 小时视觉 token | 较 1 FPS / 5 FPS 节省 | 教学费用（USD） |
|---:|---:|---:|---:|---|---:|
| `0%`（纯空闲读文档） | `0.300 FPS` | `1,080` | `278,640` | `70.0%` / `94.0%` | `0.28` |
| **`25%`（典型办公）** | **`0.475 FPS`** | `1,710` | `441,180` | **`52.5%`** / **`90.5%`** | `0.44` |

网络拥塞时必须严格执行**丢旧保新**，直接丢弃陈旧截图队列，防止模型基于过期画面发出错位点击。

<a name="sec-19-4-2"></a>

### 19.4.2 Voice-to-GUI 混合定位、端到端路线与确认门控

语音对话期望 `300～800 ms` 响应，而跨页面 GUI 任务常耗 `5～30 s`。前沿探索与生产系统沿两条互补轨道收敛：

- **端到端语音 + 截图路线（`UITron-Speech`，`arXiv:2506.11127`）**：传统级联先做 ASR 转文本再交视觉 GUI 模型，专有名词或口音误识会直接带偏整条点击链；`UITron-Speech` 直接基于全模态主干联合原始语音指令与屏幕截图端到端输出界面动作，消除级联错误传播。
- **生产编排四铁律（衔接第 10 章 `Gander` 双系统解耦）**：
  1. **DOM / 无障碍树优先，视觉像素坐标回退**：网页 DOM 与桌面 WAI-ARIA/AX 树（此处 ARIA 为网页无障碍规范，区别于第 6/11 章自适应交错架构 ARIA）单步仅 `0.2～0.6 s` 且节点定位确定性强；仅在自绘 `<canvas>` 或远程桌面缺失节点树时回退视觉坐标定位（单步 `1.0～2.5 s`）。
  2. **异步边做边播报**：后台按 `Observe → Orient → Act → Verify` 执行，语音前脑实时口语播报进度。
  3. **在途语音打断与逆序补偿回滚**：用户中途改口时立即取消在途及后续步骤，并逆序生成已执行可逆操作的补偿日志。
  4. **不可逆写入强制口语确认门控**：凡涉及汇款、删库、发送外信等不可逆操作，编排器硬阻塞并弹出语音确认闸门，直至捕获明确口头授权。

| 定位通道 | 典型系统接口 | 单步耗时与稳定性 | 适用界面与回退顺序 |
|---|---|---|---|
| **结构化 DOM / 无障碍树** | Playwright DOM、ARIA、macOS AX / Windows UIA | `0.2～0.6 s`；节点坐标确定性强，token 省 | 标准网页表单与桌面原生控件（首选通道） |
| **视觉像素坐标定位** | 屏幕截图 $\to$ 视觉定位输出 `(x, y)` | `1.0～2.5 s`；受 DPI 缩放与弹窗遮挡易偏移 | 自绘 `<canvas>` 与远程桌面画面（结构树缺失时回退） |

在 `E19-08` 四步发票工作流中，步 1 打开仪表盘（DOM，可逆，`0.45 s`）、步 2 筛选 Q3 发票（DOM，可逆，`0.35 s`）、步 3 点击画布导出按钮（像素回退，可逆，`1.40 s`）、步 4 提交银行电汇（DOM，**不可逆**，`0.40 s`）：未获口语授权时系统在 `2.20 s` 自动拦截挂起；获授权完整耗时 **`2.60 s`**，其中单步视觉回退独占 `1.40 s`（`53.8%`）；若用户在 `1.10 s` 插话取消，编排器立刻终止后两步并逆序输出 `[步 2, 步 1]` 补偿回滚计划。

将 Voice-to-GUI 编排器的风险等级与状态转移固化为三级权限闸门，可大幅降低语音误识引发的业务事故：

| 操作风险分级 | 典型动作示例 | 语音交互与确认门控策略 | 中途语音打断处理 |
|---|---|---|---|
| **一级 · 只读查询** | 滚动页面、筛选报表、展开详情 | 直接后台异步执行并口语简报结果 | 立即中止当前查询，无需回滚 |
| **二级 · 可逆状态修改** | 填写草稿表单、切换标签、暂存草稿 | 后台执行同时播报关键字段，允许随时改口 | 立刻取消未执行步骤，并按补偿栈逆序还原已改字段 |
| **三级 · 不可逆外部写入** | 银行汇款、删除数据库、发送邮件 | 硬阻塞执行，朗读关键金额/目标并等待明确口语授权 | 授权前随时一句话取消；授权前绝不预提交后台请求 |

![图137 看屏 Voice-to-GUI 数字确认闸门与智能眼镜功耗对比，以及具身 Audio-VLA 本地检测预算示意（<50 ms）](../figures/fig137_concept_voice_gui_audiovla.png)

**图 137** 将数字世界与物理世界的两道安全闸门画在同一张对照图里：上半 `(a)` 展示 `“帮我付 200 元”` 经端侧门控后撞上红色数字确认闸门，右侧附智能眼镜功耗对照；下半 `(b)` 呈现具身机器人在慢速语义 VLA 与运动伺服之外独立铺设的本地急停旁路。

---

<a name="sec-19-5"></a>

## 19.5 具身安全急停旁路思想与可穿戴端云门控

走入物理空间后，声音既是零遮挡接触触觉信道，也是关乎人机安全的毫秒级急停通道。本节聚焦核心控制思想，具身 VLA 底座演进（`π0 → π1`、`GR00T N1`）与 Audio-VLA 框架（`VITA-E / Audio-VLA / HEAR / ListenVLA / SocialVLA / VoiceGuard`）的完整清单归口[生态与合规总库](../site/ecosystem.html#tab-repos)。

<a name="sec-19-5-1"></a>

### 19.5.1 动作块（Action Chunking）的开环急停盲区

主流具身 VLA 策略为弥合 `5～10 Hz` 慢速视觉语言大脑与 `1,000 Hz` 高频伺服环的速率鸿沟，通常一次吐出未来 `0.5～2.0 s` 的连续动作块（Action Chunking）交给底层伺服照本宣科。这一机制带来一道致命隐患：机械臂在埋头演完当前动作块期间几乎处于“开环聋哑”状态，即便旁边的人在 `0.2 s` 大喊停下，高层云端推理叠加上动作块残余等待，仍会让机械臂顺着惯性直接撞穿安全线。

<a name="sec-19-5-2"></a>

### 19.5.2 接触声学高频隔离的物理直觉

当夹爪被遮挡时，麦克风还能充当零遮挡高频触觉传感器：伺服电机与谐波减速器发出持续的 `60～800 Hz` 低频嗡鸣（常高于接触声 `30 dB` 以上），而卡扣咬合或硬物碰触发出仅持续约 `1 ms` 的宽带瞬态冲击，受时频测不准约束自然铺展至 `2～8 kHz` 高频带。只要在 `16 kHz` 采样下切出 `>= 2 kHz` 高频带通能量，即可大幅抑制低频电机嗡鸣（`E19-09` 实测抑嗡 **`37.5 dB`**）。

在事件分类上，普通均值和标准差容易被一次持续打滑拉爆并掩盖异常本身；改用开头静音校准前缀（`E19-09` 取前 `80` 帧）的中位绝对偏差（MAD，乘以正态校准系数 `1.4826` 换算为一致标准差）计算逐帧异常分 $z[\ell]$，并在越过门限 $z \ge 5.5$ 的活跃段计算高频原始四阶峰度 $\kappa_{\mathrm{raw}}$：

- **瞬态弹性撞击（卡扣咬合）**：能量高度集中于极短脉冲尖峰，`E19-09` 测得持续 `10 ms`、原始峰度高达 **`10.4`**（远高于平稳高斯基准 `3.0`）；
- **持续擦刮打滑（杯体滑落）**：能量沿时间均匀平摊，`E19-09` 测得持续 `445 ms`、原始峰度仅 **`3.71`**，贴近高斯摩擦噪声基准 `3.0`。

当车间存在高速金属打磨或气枪吹扫等 `> 2 kHz` 强宽带噪声时，单靠高频声学能量易发生误报，实际部署须将腕部固体传导接触麦与力矩传感器做共模交叉校验。

<a name="sec-19-5-3"></a>

### 19.5.3 本地硬件急停旁路与多模态提前干预

面对慢速动作块阻塞，唯一的物理出路是像汽车安全气囊一样，在慢速高层 VLA 之外**独立铺设直连伺服总线的本地硬件急停旁路**（`VoiceGuard`，`2611.19984` 固定托盘初测口令结束至末次关节运动中位 `210 ms`）。设总反应时间 $t_{\mathrm{react}}$ 为本地采帧、检测、总线与高层推理、动作块残余等待之和，末端初速 $v_0 \ge 0$、最大减速度 $a_{\mathrm{brake}} > 0$，则总制动滑行距离 $d_{\mathrm{stop}}$ 与给定安全净空 $d_{\mathrm{clear}}$ 下的最高允许安全臂速 $v_{\max}$ 为（`E19-10`，教学运动学模型，不替代 ISO/TS 15066 实体机安全认证）：

$$t_{\mathrm{react}} = t_{\mathrm{frame}} + t_{\mathrm{det}} + t_{\mathrm{bus}} + t_{\mathrm{llm}} + t_{\mathrm{chunk}}, \qquad d_{\mathrm{stop}}(v_0) = \underbrace{v_0\,t_{\mathrm{react}}}_{d_{\mathrm{react}}} + \underbrace{\frac{v_0^2}{2\,a_{\mathrm{brake}}}}_{d_{\mathrm{decel}}} \tag{19-19}$$

其中 $t_{\mathrm{frame}}, t_{\mathrm{det}}, t_{\mathrm{bus}}$ 为本地采帧、检测与总线延迟，$t_{\mathrm{llm}}, t_{\mathrm{chunk}}$ 为云端推理与动作块残余阻塞时长，$d_{\mathrm{react}}$ 与 $d_{\mathrm{decel}}$ 分别为反应匀速滑行位移与机械匀减速位移。反解 $d_{\mathrm{stop}}(v) \le d_{\mathrm{clear}}$ 的非负根，得到给定净空 $d_{\mathrm{clear}}$ 下的最高安全速度：

$$v_{\max} = -a_{\mathrm{brake}}\,t_{\mathrm{react}} + \sqrt{\bigl(a_{\mathrm{brake}}\,t_{\mathrm{react}}\bigr)^2 + 2\,a_{\mathrm{brake}}\,d_{\mathrm{clear}}} = a_{\mathrm{brake}}\left(\sqrt{t_{\mathrm{react}}^2 + \frac{2\,d_{\mathrm{clear}}}{a_{\mathrm{brake}}}} - t_{\mathrm{react}}\right) \tag{19-20}$$

其中 $v_{\max}$ 在 $t_{\mathrm{react}} \to 0$ 时退化为经典匀减速极限 $\sqrt{2a_{\mathrm{brake}}d_{\mathrm{clear}}}$；在长延迟极限下则近似为 $d_{\mathrm{clear}}/t_{\mathrm{react}}$，此时速度完全被延迟锁死，盲目加大电机刹车扭矩无济于事。取 $v_0 = 0.35\ \mathrm{m/s}$、$a_{\mathrm{brake}} = 2.5\ \mathrm{m/s^2}$、人机安全净空 $d_{\mathrm{clear}} = 15.0\ \mathrm{cm}$（机械减速段恒为 `2.45 cm`），三种架构高下立判：

| 急停通信架构方案（`E19-10`） | 总反应时间 $t_{\mathrm{react}}$ | 反应滑行 $d_{\mathrm{react}}$ | 总制动距离 vs `15 cm` 红线 | 最大安全速度 $v_{\max}$ |
|---|---:|---:|---|---:|
| **本地硬件旁路** | `65 ms` | `2.28 cm` | **`4.73 cm`**（安全余量 `10.3 cm`） | **`0.719 m/s`** |
| **云端 + 平均半块** | `885 ms` | `30.98 cm` | **`33.43 cm`**（冲出红线 `18.4 cm`） | `0.163 m/s` |
| **云端 + 满动作块** | `1,385 ms` | `48.48 cm` | **`50.93 cm`**（冲出红线 `35.9 cm`） | **`0.107 m/s`**（降 `6.7×`） |

进一步地，`SocialVLA`（`2610.02360`）在完整停止词说完之前，把副语言惊呼 $g$、身体退缩 $v$ 与口头停止 $s$ 三路传感的净对数似然比相加（逐路扣除基线先验 $\pi_0$ 防重复计先验）：

$$\mathrm{LLR}_{\mathrm{fused}}(t) = \sum_{c \in \{g, v, s\}} \left(\ln\frac{p_c(t)}{1 - p_c(t)} - \ln\frac{\pi_0}{1 - \pi_0}\right) \ge \theta_{\mathrm{hold}} \tag{19-21}$$

其中 $p_g, p_v, p_s$ 依次为惊呼、视觉退缩与口头停止三路概率，$\pi_0$ 为事件基线先验，$\theta_{\mathrm{hold}}$ 为触发暂停的对数似然比门限（单位 `nat`）。在 `E19-11`（`25 FPS`，$\pi_0=0.05$ 先验对数几率 `-2.94`，门限 `3.5`）的逐帧加分中：

| 关键帧与时刻 | 各通道概率 $(p_g, p_v, p_s)$ | 净证据分 $(\mathrm{LLR}_g, \mathrm{LLR}_v, \mathrm{LLR}_s)$ | 融合总分 vs 门限 `3.5` |
|---|---|---|---|
| 第 5 帧（`200 ms`） | `(0.42, 0.05, 0.05)` | `(2.62, 0.00, 0.00)` | `2.62 < 3.5`（暂不触发） |
| **第 6 帧（`240 ms`）** | `(0.68, 0.35, 0.05)` | `(3.70, 2.33, 0.00)` | **`6.02 >= 3.5`**（多模态提前急停） |
| 第 14 帧（`560 ms`） | `(0.05, 0.05, 0.88)` | `(0.00, 0.00, 4.94)` | **`4.94 >= 3.5`**（纯口头至此才触发） |

惊呼与身体退缩协同于 `240 ms` 越过门限，比纯口头停止（`560 ms`）整整抢出 **`320 ms`**，在 `0.35 m/s` 臂速下避免 **`11.2 cm`** 危险滑行（车间突响无险巨声时需做相关性折减防误停）。

![图 19-SVG-2 跨帧率 25→90 Hz 重采样与具身语音急停阻尼净空轨迹](../figures/svg/svg_ch19_av_sync_estop.svg)

![图79 具身 Audio-VLA >2 kHz 接触微瞬态检测（峰度 κ=10.37 与 z≈30 清晰标定）及 假设反应时间 65 ms 的本地制动运动学包络](../figures/fig79_ch17_audiovla_multiclock_control.png)

**图 19-SVG-2** 与 **图 79** 串联起整章的底层规律：慢时钟分支（`25 Hz` 视频或 `1 Hz` 动作块）不应牵制快感知与安全回路——数字人靠可控持音实现 PTS 锁相，机械臂靠本地硬件旁路夺回毫秒级急停主权，图 79(b) 的蓝双箭头则标出了多模态提前 `320 ms` 省下的 `11.2 cm` 净空。

> **即学即听 19-B `[Audio Pack v2 教学合成口令 + 真实工业故障背景]`：强车间底噪下的紧迫语音急停指令（试听前请调低音量）**
>
> 该 `2.60 s / 16 kHz` 音频由离线普通话合成急停口令（“停！立刻停止！”，`controlled_tts_demo`，不冒充真人录音）叠加凯斯西储大学真实外圈故障轴承噪声（CWRU `135.mat`）按 `+3.0 dB` 活跃语音信噪比混制而成（导出增益 `1.058`，RMS `-18.3 dBFS`）：
>
> | 试听音频（Audio Pack v2） | 起音时间与信噪比 | 听音要点与边界提示 |
> |---|---|---|
> | [`estop_urgent_zh.wav`](../assets/audio/v2/scenes/estop_urgent_zh.wav) | `0.45 s` 起音，`+3.0 dB` 活跃 SNR（背景为 CWRU 真实轴承故障冲击声） | 亲耳体验强金属工业噪声中短促急停口令的声学掩蔽环境，直观理解本地关键词检测旁路必须在数十毫秒内响应（录音仅作声学情景体验，不用于测定实体硬件停机时长） |

#### Case-09 下半场：1,500 ms 机械臂急停口算时间线与三段实听对照

承接 **Case-09** 物理安全下半场：协作机械臂以 $v_0 = \mathbf{1.0\ \mathrm{m/s}}$ 巡航逼近操作员，伺服最大制动减速度 $a_{\mathrm{brake}} = \mathbf{2.0\ \mathrm{m/s^2}}$，人机安全净空红线设为 **`40.0 cm`**。据此先算出固定的纯机械匀减速滑行距离 $d_{\mathrm{decel}} = v_0^2 / (2a_{\mathrm{brake}}) = 1.0^2 / 4.0 = \mathbf{25.0\ \mathrm{cm}}$，对应减速耗时 `500 ms`。在 `0～1,500 ms` 窗口内，对比本地硬件急停旁路（总触发 `35 ms`）与云端语义路由加动作块等待（总触发 `730 ms`）：

| 时刻区间 | 方案 A：本地硬件急停旁路（`35 ms` 触发） | 方案 B：云端 LLM + 动作块阻塞（`730 ms` 触发） | 安全净空判定（红线 `40.0 cm`） |
|---|---|---|---|
| `0 ms` | 工人喊“停！”起音，臂速 `1.0 m/s` | 同左，开始音频切片上传云端 | 距人 `40.0 cm` |
| `0 → 35 ms` | 本地关键词检测 + 硬总线中断触发，反应滑行 `3.5 cm` | 音频仍在网络传输，反应滑行 `3.5 cm` | 方案 A 迅速切入满载制动，余 `36.5 cm` |
| `35 → 400 ms` | 匀减速制动持续减速，累计位移增至 `26.7 cm` | 云端推理加动作块未完，仍以 `1.0 m/s` 冲出 **`40.0 cm`** | **方案 B 在 `400 ms` 撞穿安全红线发生撞击** |
| `400 → 535 ms` | 减速段完成（共滑行 `25.0 cm`），在 **`28.5 cm`** 处完全刹停 | 继续以 `1.0 m/s` 失控前冲，位移达 `53.5 cm` | **方案 A 稳留 `11.5 cm` 净空**，符合急停目标 |
| `535 → 730 ms` | 保持伺服抱闸锁定，等待人工复位 | `730 ms` 迟到指令终于下达，反应滑行已达 **`73.0 cm`** | 方案 B 单是反应滑行就超红线 `33.0 cm` |
| `730 → 1,500 ms` | 全程锁定安全静止 | `1,230 ms` 才停在 **`98.0 cm`**（越线 `58.0 cm`），错失防护窗 | 物理安全回路绝不可串联云端与动作块 |

配合三段实听音频可建立完整的具身声学直觉：除上方 Audio Pack v2 紧迫急停口令 [`estop_urgent_zh.wav`](../assets/audio/v2/scenes/estop_urgent_zh.wav) 外，可结合 [`ch18_robot_contact_slip_impact.wav`](../codes/chapters/ch18/audio/ch18_robot_contact_slip_impact.wav)（共享增益 `1.3056`，听辨 `0.80 s` 高峰度卡扣瞬态撞击与 `1.55–2.00 s` 持续打滑，高频带通抑低频电机嗡鸣 `85.0 dB`）及真实男声工业车间急停口令 [`ch18_voiceguard_estop_workshop.wav`](../codes/chapters/ch18/audio/ch18_voiceguard_estop_workshop.wav)（`1.20–1.56 s`、`+3.0 dB` 活跃 SNR），验证强噪声环境下本地旁路的紧迫性。

<a name="sec-19-5-4"></a>

### 19.5.4 智能眼镜端云协同门控要点

超轻智能眼镜（典型电池约 `770 mWh`）受太阳穴皮肤安全温升（`41～43°C` 对应持续功耗 `<= 800 mW`）硬约束：若全时向云端推流音视频，平均功耗高达 `1,655 mW`、击穿热红线且续航仅 **`27.9 min`**；唯有前置本地低功耗唤醒与帧变更门控，把云端射频推流占空比压低至 **`8%`** 左右，平均功耗才能回落至 **`321 mW`**，将连续续航拉长 **`5.16×`** 至 **`143.9 min`**（图 137a，详见 `E19-12`）。

这种“端侧低功耗常驻门控 + 云端按需高算力唤醒”的切分原则，与 §19.4 的看屏自适应抽帧、§19.5.3 的具身本地硬件急停旁路一脉相承：把决定安全、温控与交互底线的毫秒级回路留在端侧，只把需要深层世界知识与多步规划的稀疏请求送往云端。

在选型与联调可穿戴或具身多时钟系统时，可用三条统一验收门槛快速核对整条链路：第一，视听口型是否始终处于 `-60～+40 ms` EBU 严格窗（且不单凭 `LSE-C` 放行）；第二，高危 GUI 操作是否全部经过明确口语确认门控且支持中途打断逆序回滚；第三，具身急停链路是否完全绕开云端 LLM 与高层动作块队列，且在真实负载下实测停机距离留有充足安全余量。

---

<a name="sec-19-6"></a>

## 19.6 失效边界总表与独立习题册

<a name="sec-19-6-1"></a>

### 19.6.1 全章核心机制失效边界总表

| 机制模块 | 一句话可证伪失效边界 | 工程补救手段 |
|---|---|---|
| **数字人 PTS 复用与长程扩散** | 不持音直发 TTS 致 `>+150 ms` 声超前；开环 AR 按 $\sqrt{t}$ 发散 60 s 后溶脸；仅报 `LSE-C` 会掩盖 `-120 ms` 恒定滞后 | 按式 `(19-3)` 持音锁相；用双锚点强制（式 19-10）与 `120 ms` 升余弦阻尼；同时核验 $\lvert\hat{\Delta}_{\mathrm{sync}}\rvert$ 与 $d(0)$ |
| **ASD 与 AV-ASR 视觉融合** | 极噪下唇读卡死在约 `36%` 同口型（`/p,b,m/`）物理上限；口罩或大侧脸致归属坍塌 | 联用第 18 章阵列 DOA 校验；高信噪比动态关停唇读分支省算力 |
| **实时看屏与 Voice-to-GUI** | 固定高帧率推流触发账单暴涨；拥塞不丢旧帧引发错位点击；缺少确认门控易误触不可逆付款/删库 | 启用 `1.0/0.3 FPS` 抽帧与丢旧保新；优先 DOM/ARIA 树并结合端到端路线；强制口语确认门控与逆序回滚 |
| **具身急停旁路与智能眼镜** | `1 s` 动作块叠云端推理使制动距离冲至 `33.4～50.9 cm` 击穿 `15 cm` 净空；眼镜全时推流仅撑 `27.9 min` | 本地硬件急停旁路叠多模态预警并作 ISO/TS 15066 实体标定；眼镜改用端侧 `8%` 占空比门控唤醒云端 |

### 配套动手微玩具与独立习题册（E19-01 ～ E19-12，共 12 题，含 CAP-19）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **12 道零 GPU 分阶练习（E19-01 ～ E19-12）**及独立系统设计大题 **`CAP-19`** 收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（跨章复用 `toy12`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 12`（支持 `--in your_voice.wav`）。注意附加 `--student` 时校验的是第 16 章 `E16-02` 音频信噪比填空；本章 `120 ms` 音画失步与急停实验请直接收听上文 7 段实听 WAV，并联动 `Sim-16` 与下方 `check ch19`。
- **打开本章完整习题与分步解析**：[第 19 章 · 扩展专题 Ⅲ：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA · 配套习题册（12 题 + CAP-19）](../exercises/ex19_embodied-av-avatars-gui-agents.md) ｜ 直达 [CAP-19 系统设计大题](../exercises/ex19_embodied-av-avatars-gui-agents.md#cap-19)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E19-01` 或 `check ch19`

## 延伸阅读与核心文献

1. **音画同步标准与口型评测**：ITU-R Recommendation BT.1359-1 (1998); EBU Recommendation R37 (2007); Wav2Lip (`arXiv:2008.10010`).
2. **音频驱动数字人代表架构**：LivePortrait (`arXiv:2407.03168`); Ditto (`arXiv:2411.19509`); TaoAvatar (`arXiv:2503.17032`); InfiniteTalk (`arXiv:2508.14033`); Wan2.2-S2V (`arXiv:2508.18621`); Live Avatar (`arXiv:2512.04677`); Avatar Forcing (`arXiv:2601.00664`); AvatarForcing (`arXiv:2603.14331`).
3. **实时看屏、Voice-to-GUI 与具身安全**：MoshiVis (`arXiv:2503.15633`); UITron-Speech (`arXiv:2506.11127`); MiniCPM-o 4.5 (`arXiv:2604.27393`); SocialVLA (`arXiv:2610.02360`); VoiceGuard (`arXiv:2611.19984`); 完整数字人谱系、商用看屏费率与 VLA 清册见[生态与合规总库](../site/ecosystem.html#tab-repos)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3).
