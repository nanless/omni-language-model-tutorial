# 第 4 章 · 前端门控（下）：端侧关键词唤醒（KWS）、工业声学 VAD 与多级语义端点检测（EOU/sVAD）

🌐 **简体中文** ｜ [English](../chapters_en/04_front-end-kws-vad-eou.md)

> **本章定位**：本章隶属**卷一 · 声学前端、神经 Codec 与通用表征**，公式编号命名空间锁定为 `4-k`。本章承接[第 3 章 · 前端门控（上）：在线噪声跟踪、因果流式增强（SE）、SE-ASR 伪影与双路回声消除（AEC）](03_front-end-enhancement-aec.md)建立的 **AEC 后 A/B 双路分叉契约**，完整拆解实时语音系统进入上游模型前的三道开关门卫——**第一级端侧关键词唤醒（KWS）**、**第二级工业因果声学语音活动检测（VAD）**与**第三级多级语义端点检测（EOU/sVAD）与话轮预测**。全章严格遵守零先用后定义（Zero-PUBD）约定：凡涉及连续编码器、自注意力、自监督语音表征、流式解码器或完整全双工控制面的高阶机理，均在同句给出简洁操作定义并标注对应后续章节（详见第 5、8、10、35～36 章）。
>
> **双人群分流导读（`Skip-to-Delta`）**：零基础与嵌入式音频初学者建议通读 **§4.1 → §4.3**，亲手走完 DFSMN 感受野手算、TCSConv 乘法压缩精算与 10 帧施密特滞回状态机演练，并配合随文 7 段真实音频建立声学听感；已有语音识别与对话工程经验的读者可快速跳过 **§4.2.1** 与 **§4.3.1** 的基础指标回顾，直奔 **§4.2.2（四代 KWS 主干与 ZP-KWS 个性化开放词唤醒）**、**§4.3.2（施密特滞回与空可行域证明）**、**§4.4（VAP 双轨投影预览〔完整系统详见第 36 章〕、Parakeet-Realtime-EOU-120m、FireRedChat、Easy Turn、FD-VAD、Next-Turn 与 TurnFSM 前沿谱系）**及 **§4.5（三级级联总表、时序图与长尾失效边界）**。

### 本章核心符号速查

| 符号 | 物理或数学含义 | 典型单位 / 取值范围 | 全局基准 |
|---|---|---|---|
| $n, f_s$ | 时域离散采样点索引与采样率 | $f_s = 16{,}000\ \mathrm{Hz}$ | `N1` |
| $t, H, f_r$ | 声学帧步索引、帧移时长与帧率 | $H \in \{10, 16, 32\}\ \mathrm{ms}$，$f_r = 100\ \mathrm{Hz}$ | `N1` |
| $\mathbf{x}_t, \mathbf{h}_t^{(m)}, \mathbf{p}_t^{(m)}$ | 第 $t$ 帧声学输入向量、第 $m$ 层隐藏状态与低秩记忆投影 | $\mathbf{h}_t^{(m)} \in \mathbb{R}^{D}$，$\mathbf{p}_t^{(m)} \in \mathbb{R}^{d_p}$ | `N3` |
| $N_1, N_2, s_1, s_2$ | DFSMN 历史/未来记忆抽头阶数与扩张步幅 | 严格因果取 $N_2 = 0$ | `N1` |
| $\tau, \mathrm{FRR}, \mathrm{FA/h}$ | KWS 置信阈值、拒唤醒率与每小时误唤醒事件数 | $\tau \in (0,1)$，消费级 $\mathrm{FA/h} \le 0.1$ | — |
| $p_t, \theta_{\mathrm{on}}, \theta_{\mathrm{off}}$ | 帧级人声后验概率、施密特开启高阈值与释放低阈值 | $0 \le \theta_{\mathrm{off}} < \theta_{\mathrm{on}} \le 1$ | — |
| $N_{\mathrm{sp}}, N_{\mathrm{sil}}, N_{\mathrm{pad}}$ | 最短起音帧数、静音挂起尾拖帧数与对称保护带帧数 | 正整数帧（$N_{\mathrm{pad}} \ge 0$） | `N1` |
| $p_{\mathrm{eou}}, T_{\mathrm{hang,dyn}}$ | 综合语义话轮完结概率与自适应动态静音挂起时长 | $p_{\mathrm{eou}} \in [0,1]$，$T_{\mathrm{hang,dyn}} \in [T_{\min}, T_{\max}]$ | — |
| $P_{\mathrm{shift}}, P_{\mathrm{hold}}$ | 未来窗口边际化换轮概率与保持话权概率 | $P_{\mathrm{shift}} + P_{\mathrm{hold}} = 1$ | `N4` |

---

<a name="sec-4-1"></a>

## 4.1 问题边界与核心直觉：为什么实时语音系统需要三层门控级联？

在[第 3 章](03_front-end-enhancement-aec.md)完成时钟同步、回声消除与 A/B 双路分叉之后，麦克风送出的不再是夹杂扬声器回声的脏信号，而是两路各司其职的音频流：A 路保留尽可能完整的声学纹理、副语言与环境线索供上游理解模型读取；B 路经过适度因果降噪，专门输入给前端检测与开关门卫。然而，信号变干净并不意味着可以直接把 `16 kHz` 连续声波一天 24 小时源源不断地灌进云端语音大模型——系统在此处必须竖起三道逐级递进的智能门禁。

<a name="sec-4-1-1"></a>

### 4.1.1 核心任务定义与三级门控的系统位置

这三道门卫各自回答一个截然不同、且在功耗、延迟与语义深度上跨越四个数量级的问题：

1. **第一级 · 端侧关键词唤醒（Keyword Spotting, KWS）**：常驻于微控制器（MCU）、音频 DSP 或手机协处理器的小核上，功耗压在毫瓦级，回答**“用户现在是在叫我吗？”**。它全天候监听极窄的特定口令或用户自定义唤醒词，只有置信度跨越阈值并完成防抖确认后，才拉起主处理器与云端连接，同时把预先储存在静态内存中的前导音频无缝交接给下游。
2. **第二级 · 工业因果声学语音活动检测（Voice Activity Detection, VAD）**：在通话建立或设备唤醒后以 `10～32 ms` 的超细帧移持续运转，回答**“这一瞬间麦克风里有没有人类正在发声？”**。它靠提取基频谐波梳状结构与共振峰调制包络，在毫秒尺度剥离大片静音与非人声噪声（键盘敲击、瓷杯碰撞、空调底噪），防止无意义静音浪费云端带宽并诱发上游识别模型吐出幻觉文本。
3. **第三级 · 多级语义端点检测（Semantic End-of-Utterance / Semantic VAD, EOU/sVAD）与话轮预测（Turn-Taking）**：在声学 VAD 捕捉到说话停顿或双人声音重叠时介入，以数十毫秒的推理预算结合句尾韵律下坠、语法闭合度与对话节律，回答**“用户这句话真的说完了吗，还是仅仅在喘气思考？对方这声‘嗯嗯’是在附和还是想打断我？”**。

从系统信息漏斗来看，三道门控构成了一套标准的**由粗到精、由低功耗到高语义的分层过滤漏斗**：KWS 滤掉 `99.9%` 以上的非交互待机时间；声学 VAD 在激活会话中滤掉 `40%～60%` 的纯静音与非人声杂音，并切出干净的起止语音边界；语义 EOU/sVAD 则在最关键的话轮交接点接管决策，打破纯声学计时的延迟天花板。

<a name="sec-4-1-2"></a>

### 4.1.2 静音算力账、幻觉放大与空可行域直觉

在进入具体神经网络公式之前，先用两笔简单的工程底线账感受“没有这三道门控会发生什么”。

第一笔是**待机流量与算力账**。一台家用智能音箱按每天常开 24 小时计，若未经 KWS 过滤直接将 `16 kHz / 16-bit` 单声道原始 PCM（码率 `256 kbps`）或 `32 kbps` 压缩音频全量推向云端语音大模型，单台设备每日仅上行音频就高达 `2.57 GiB`（PCM）或 `330 MiB`（压缩流），百万台设备同时在线会直接把推理集群显存与公网入口带宽冲垮，更触碰“未唤醒即上传家庭隐私对话”的合规红线。

第二笔是**静音幻觉与空可行域直觉**。即便设备已被唤醒，若省略声学 VAD 将几秒钟纯客厅底噪直灌编码器，许多端到端语音模型会在低信噪比静音区凭空编造“谢谢观看”“字幕由……”等高频训练尾词；反过来，若只依赖声学 VAD 设一个固定静音计时器来判断“用户说完了”，就会一头撞进物理矛盾——人类在口语思考时句中停顿动辄 `400～600 ms`（例如“我想一下……明天再去”），但流畅对话要求助手在用户说完后 `500 ms` 内开口，扣除云端识别与语音合成固有的 `350 ms` 链路耗时，留给声学静音判停的窗口只剩 `150 ms`。既要等够 `400 ms` 防抢话，又要在 `150 ms` 内交卷，纯声学门控在这里陷入无解僵局，这正是本章后半程全面转向多级语义端点检测的根本物理驱动力。

---

<a name="sec-4-2"></a>

## 4.2 端侧关键词唤醒（KWS）全栈架构与流式解码

端侧关键词唤醒是全模态语音设备物理上的“第一道防线”。它既要面对 `24` 小时客厅电视人声、厨房抽油烟机和近音日常口语的持续轰炸，又常常被限制在几十到几百 `KiB` 的片上静态内存（SRAM）与几十兆赫兹的嵌入式处理器算力里。设计一套生产级 KWS，必须先立准评测标尺，再看清四代工业主干如何把参数量和乘加运算压缩一个数量级，最后用严谨的后处理与环形预缓冲守住连读不吞字底线。

<a name="sec-4-2-1"></a>

### 4.2.1 DET 权衡、每小时误唤醒率（`FA/h`）与真声起音听诊

初学者训练第一个唤醒模型时最容易踩的坑，是用常规多分类准确率（Accuracy）汇报成绩。在 24 小时真实家居录音里，超过 `99.9%` 的窗口都不含唤醒词——即便模型是个永远输出 `0` 的哑巴，帧级准确率依然超过 `99.9%`。因此，工业界评测 KWS 严格废除准确率，一律采用**检测误差权衡曲线（Detection Error Tradeoff, DET Curve）**：横轴为**每小时误唤醒次数（False Alarms per Hour, `FA/h`）**或 **24 小时误唤醒次数（`FA/24h`）**，纵轴为**拒唤醒率（False Reject Rate, `FRR`）**，两者随置信度触发阈值 $\tau \in (0, 1)$ 反向消长：

$$
\mathrm{FRR}(\tau) = \frac{N_{\mathrm{FN}}(\tau)}{N_{\mathrm{pos}}}, \qquad
\mathrm{FAR}(\tau) = \frac{N_{\mathrm{FP}}(\tau)}{N_{\mathrm{neg}}}, \qquad
\mathrm{FA/h}(\tau) = \frac{N_{\mathrm{FP,event}}(\tau)}{T_{\mathrm{hours}}}, \qquad
\mathrm{FA/24h}(\tau) = 24 \cdot \mathrm{FA/h}(\tau)
\tag{4-1}
$$

> **符号速译**：$\tau \in (0, 1)$ 为唤醒后验置信度阈值；$N_{\mathrm{pos}}$ 为正测试集中真实唤醒词出现总次数，$N_{\mathrm{FN}}(\tau)$ 为被漏判的次数；$N_{\mathrm{neg}}$ 为负样本帧或滑窗总数，$N_{\mathrm{FP}}(\tau)$ 为帧级误报数；$N_{\mathrm{FP,event}}(\tau)$ 为在总时长 $T_{\mathrm{hours}}$（小时）的连续负样本压测音频（通常包含广播、电视剧、日常闲聊与家电噪声）上，施加冷却去抖窗（例如 `1.5～2.0 s` 内连续超阈值合并为单次事件）后统计到的独立误唤醒事件数。
>
> **退化极限与 15 秒底线心算**：当 $\tau \to 0$ 时 $\mathrm{FRR} \to 0$ 但设备持续误报，$\mathrm{FA/h}$ 趋近冷却窗决定的上限 $3{,}600 / T_{\mathrm{cool}}$；当 $\tau \to 1$ 时 $\mathrm{FA/h} \to 0$ 但 $\mathrm{FRR} \to 1$（完全叫不醒）。设流式 KWS 以 `10 ms` 帧移（`100 Hz`）连续打分，一小时共计做出 $3{,}600 \times 100 = \mathbf{360{,}000}$ 次帧级判定。即使帧级误报率 $\mathrm{FAR}$ 看似低至 `0.01%`（$10^{-4}$），如果不做滑窗平滑与冷却合并，一小时也会爆出 $360{,}000 \times 10^{-4} = \mathbf{36}$ 次误唤醒（相当于一天 `864` 次）。消费级智能音箱与手机的端侧第一级标准通常要求在 **`<= 0.05～0.10 FA/h`**（即 `1.2～2.4 FA/24h`，每 10～20 小时最多误醒一次）约束下将真唤醒 `FRR` 压至 `2%～5%` 以内，并在设备侧拉起后再由云端大模型或更大参数的第二级校验器（Cloud Second-Pass Verification）把用户可见的误播报清零。

在深入网络主干之前，请先调低音量试听下方一段来自公开基准 Speech Commands v0.02 的真实人类急停唤醒指令原声，亲耳捕捉短指令声学边界的特征：

- **真声听诊 #1（急停指令唤醒词）**：[`v4_04_speechcmd_stop_01.ogg`](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_speechcmd_stop_01.ogg) <audio controls preload="none" src="../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_speechcmd_stop_01.ogg"></audio>（`1.01 s`，RMS `-17.66 dBFS`，Speech Commands v0.02 测试集真实 `"stop"` 录音）。
  - **听诊要点**：这句仅约 1 秒的单音节指令包含三段截然不同的声学形态——起头的清擦音 `/s/` 能量集中在 `4～8 kHz` 高频带、紧接清塞音 `/t/` 的极短无声闭塞间隙与瞬态爆破脉冲、中段浊元音 `/ɑ/` 的强低频共振峰，以及末尾弱能量的 `/p/` 收口。若模型只看能量包络极易丢掉首尾清辅音，而时间感受野若短于 `350 ms` 则无法把 `/s/-/t/-/ɑ/-/p/` 拼成完整音节证据，很容易被日常语句里的 `"top"` 或 `"stock"` 诱发误唤醒。

<a name="sec-4-2-2"></a>

### 4.2.2 四代端侧 KWS 工业主干深度解剖

围绕“如何在极低乘加运算量（MACs）和静态片上内存（SRAM）预算下，同时保住频率共振峰的精细区分度与覆盖整条唤醒词（`0.8～1.5 s`）的时间上下文视野”，工业端侧 KWS 演化出四代极具代表性的主干架构。

#### 第一代 · DFSMN（深度前馈序列记忆网络）

**核心直觉**：传统循环神经网络（RNN/LSTM，详见第 5 章）靠隐藏状态 $\mathbf{h}_{t-1} \to \mathbf{h}_t$ 传递历史信息，不仅每帧必须串行等待前一帧算完、难以并行，其密集门控矩阵在 MCU 上也极其消耗内存带宽。张仕良等人提出的 **DFSMN**（Deep Feedforward Sequential Memory Network，`arXiv:1803.05030`）采用了一种极简而高效的替代方案——在纯前馈全连接层的低秩瓶颈处直接外挂一组可学习的**有限脉冲记忆抽头（Memory Taps）**，并增加跨层记忆跳跃连接（Skip Connection），让深层网络像搭积木一样指数级扩展历史视野，同时彻底消除递归依赖。

**1D 极小玩具手算**：设低秩投影维度 $d_p = 1$（标量），单层记忆块只看过去 $N_1 = 2$ 个抽头（步幅 $s_1 = 1$）、严格因果不看未来（$N_2 = 0$），权重取 $a_1 = 0.5, a_2 = 0.25$，上一层记忆残差 $\tilde{p}_t^{(0)} = 0$。给定标量序列 $p^{(1)} = [1.0, 2.0, 4.0]$，则在 $t = 2$ 处（下标从 `0` 起）：
$$\tilde{p}_2^{(1)} = p_2^{(1)} + 0 + 0.5 \cdot p_1^{(1)} + 0.25 \cdot p_0^{(1)} = 4.0 + 0.5 \times 2.0 + 0.25 \times 1.0 = \mathbf{5.25}$$
其中 $\tilde{p}_2^{(1)}$ 为第 1 层在 $t=2$ 帧的因果记忆输出，它本质上是一个逐通道独立系数的一维因果有限脉冲响应（FIR）滤波器，却能端到端反向传播学出每个特征通道专属的记忆衰减形状。

**完整带跳跃连接的 DFSMN 记忆块公式**：设第 $m$ 层输入激活为 $\mathbf{h}_t^{(m)} \in \mathbb{R}^{D}$，经低秩线性投影矩阵 $\mathbf{V}^{(m)} \in \mathbb{R}^{d_p \times D}$（典型 $d_p = 64 \ll D = 256$）与偏置 $\mathbf{b}_p^{(m)}$ 压缩至记忆子空间得到 $\mathbf{p}_t^{(m)}$，随后执行带扩张步幅 $s_1, s_2$ 与跨层残差 $\tilde{\mathbf{p}}_t^{(m-1)}$ 的记忆聚合，最后经升维矩阵 $\mathbf{U}^{(m)} \in \mathbb{R}^{D \times d_p}$、偏置 $\mathbf{b}_u^{(m)}$ 与非线性激活 $\phi(\cdot)$（如 ReLU）输出下一层隐藏状态：

$$
\begin{aligned}
\mathbf{p}_t^{(m)} &= \mathbf{V}^{(m)} \mathbf{h}_t^{(m)} + \mathbf{b}_p^{(m)}, \\
\tilde{\mathbf{p}}_t^{(m)} &= \mathbf{p}_t^{(m)} + \tilde{\mathbf{p}}_t^{(m-1)} + \sum_{i=1}^{N_1} \mathbf{a}_i^{(m)} \odot \mathbf{p}_{t - s_1 i}^{(m)} + \sum_{j=1}^{N_2} \mathbf{c}_j^{(m)} \odot \mathbf{p}_{t + s_2 j}^{(m)}, \\
\mathbf{h}_t^{(m+1)} &= \phi\!\left(\mathbf{U}^{(m)} \tilde{\mathbf{p}}_t^{(m)} + \mathbf{b}_u^{(m)}\right)
\end{aligned}
\tag{4-2}
$$

> **符号速译**：$m \in \{1, \dots, L\}$ 为网络层编号（避开全书全局基准 `N1` 中专用于 STFT 帧索引的符号）；$\odot$ 表示逐元素哈达玛积；$\mathbf{a}_i^{(m)} \in \mathbb{R}^{d_p}$ 与 $\mathbf{c}_j^{(m)} \in \mathbb{R}^{d_p}$ 分别为第 $m$ 层第 $i$ 个历史抽头与第 $j$ 个前瞻抽头的可学习向量权重；$N_1, N_2$ 为左/右记忆阶数；$s_1, s_2 \in \mathbb{Z}_+$ 为左/右抽头步幅（Stride）；第 1 层初始化 $\tilde{\mathbf{p}}_t^{(0)} = \mathbf{0}$。

**退化极限与逐层感受野公式**：当 $N_1 = N_2 = 0$ 时，式 `(4-2)` 退化为带低秩瓶颈跳跃连接的普通逐帧多层感知机（丧失时间上下文）；当要求**严格零前瞻因果流式**部署时，设 $N_2 = 0$ 即可彻底切断未来帧依赖。堆叠 $L$ 层 DFSMN 时，每层向右、向左各拓展 $N_2^{(m)} s_2^{(m)}$ 与 $N_1^{(m)} s_1^{(m)}$ 帧，整网累积的声学帧感受野与算法前瞻延迟为：

$$
R_{\mathrm{left}} = \sum_{m=1}^{L} N_1^{(m)} s_1^{(m)}, \qquad
R_{\mathrm{right}} = \sum_{m=1}^{L} N_2^{(m)} s_2^{(m)}, \qquad
R_{\mathrm{total}} = 1 + R_{\mathrm{left}} + R_{\mathrm{right}}, \qquad
T_{\mathrm{la}} = R_{\mathrm{right}} \cdot H
\tag{4-3}
$$

> **符号速译**：$R_{\mathrm{left}}$ 与 $R_{\mathrm{right}}$ 分别为左侧历史与右侧前瞻累积帧数，$R_{\mathrm{total}}$ 为包含当前帧在内的总感受野帧数，$H$ 为帧移时长，$T_{\mathrm{la}}$ 为算法前瞻引入的最低结构延迟。

**张量维度流与感受野算账**：考虑工业级 6 层流式 KWS/VAD 常用 DFSMN 配置：输入 `40` 维梅尔滤波器组特征（帧移 $H = 10\ \mathrm{ms}$），张量流为 `(1, T, 40) → Linear(40→128) → 6 × DFSMN(D=128, d_p=64, N_1=8, s_1=2, N_2=2, s_2=1) → Linear(128→K)`。代入式 `(4-3)` 算得：左侧历史视野 $R_{\mathrm{left}} = 6 \times (8 \times 2) = \mathbf{96}$ 帧（**`960 ms`**，足以完整覆盖四字中文唤醒词），右侧前瞻 $R_{\mathrm{right}} = 6 \times (2 \times 1) = \mathbf{12}$ 帧（仅 **`120 ms`** 算法前瞻），总感受野 `109` 帧（`1.09 s`）。若在极低延迟场景置 $N_2 = 0$，右侧前瞻直接归零（`0 ms`）且仍保留 `960 ms` 历史视野。

**片上 SRAM 精确预算**：流式推理时，每层只需为低秩投影 $\mathbf{p}^{(m)}$ 维护一个长度 $N_1 s_1 = 16$ 帧的环形历史缓存。在 `INT8` 量化下，单层状态仅占 $16 \times 64 \times 1\ \mathrm{B} = 1\ \mathrm{KiB}$，6 层合计流式状态缓存区仅 **`6 KiB`**；单层记忆抽头权重也仅占 $(8+2) \times 64 = 640$ 个参数，在极度紧凑的 MCU SRAM 中几乎零负担。

```mermaid
flowchart LR
    subgraph S1["第一代 DFSMN：显式有限抽头记忆"]
        A1["(1, T, 40) 梅尔特征"] --> A2["低秩投影 (1, T, 64)"]
        A2 --> A3["左/右有限抽头记忆聚合 + 跨层残差"]
        A3 --> A4["(1, T, 128) 零循环依赖"]
    end
    subgraph S2["第二代 MatchboxNet：纯 1D TCSConv"]
        B1["(B, F=64, T) 频轴折通道"] --> B2["1D 深度卷积 K=15"]
        B2 --> B3["1x1 逐点混合 (12.15x 压算)"]
    end
    subgraph S3["第三代 BCResNet：2D-to-1D 广播残差"]
        C1["(B, C, F, T)"] --> C2["2D 频率卷积 f2"]
        C2 --> C3["频轴均值 avg_F -> (B, C, 1, T)"]
        C3 --> C4["1D 时间卷积 f1 -> 广播 Bcast 加回"]
    end
```

*图 4-1：前三代端侧 KWS 主干（DFSMN、MatchboxNet `TCSConv`、BCResNet 广播残差）的张量维度压缩路径对比。*

#### 第二代 · TC-ResNet 与 MatchboxNet（1D 时间通道可分离卷积 `TCSConv`）

**核心直觉**：若把二维时频梅尔谱 `(F, T)` 当作普通灰度图像丢进标准 2D 卷积网络（如传统 ResNet），大量乘法会被浪费在宽阔的二维频时平面上。**TC-ResNet** 首先提出将频率维 $F$ 直接折叠进通道维，把输入重塑为 `(B, F, T)` 并在时间轴上做纯 1D 卷积；NVIDIA 推出的 **MatchboxNet**（Majumdar & Ginsburg，`arXiv:2004.08531`）进一步引入源自 QuartzNet 的**一维时间通道可分离卷积（Time-Channel Separable Convolution, `TCSConv`）**——把一个大核 1D 卷积彻底拆解为“先逐通道独立做 1D 时间深度卷积（Depthwise Conv1D），再做 $1\times 1$ 逐点线性通道混合（Pointwise Conv1D）”（深度可分离卷积的通用张量算子与梯度流详见第 5 章）。

**参数量与乘加次数（MACs）10× 级压缩精确手算**：对于输入通道 $C_{\mathrm{in}}$、输出通道 $C_{\mathrm{out}}$、时间卷积核长 $K$、序列帧长 $T$ 的等长 1D 卷积层，标准 1D 卷积与 `TCSConv` 的参数量及乘加次数之比为：

$$
\mathrm{Params}_{\mathrm{std}} = C_{\mathrm{in}} C_{\mathrm{out}} K, \qquad
\mathrm{Params}_{\mathrm{tcs}} = C_{\mathrm{in}} K + C_{\mathrm{in}} C_{\mathrm{out}}, \qquad
\frac{\mathrm{MACs}_{\mathrm{std}}}{\mathrm{MACs}_{\mathrm{tcs}}} = \frac{C_{\mathrm{in}} C_{\mathrm{out}} K \cdot T}{\left(C_{\mathrm{in}} K + C_{\mathrm{in}} C_{\mathrm{out}}\right) \cdot T} = \frac{1}{\frac{1}{C_{\mathrm{out}}} + \frac{1}{K}}
\tag{4-4}
$$

> **符号速译**：$C_{\mathrm{in}}, C_{\mathrm{out}}$ 分别为输入与输出通道数，$K$ 为 1D 时间卷积核长，$T$ 为输入序列帧数；$\mathrm{Params}_{\mathrm{std}}, \mathrm{MACs}_{\mathrm{std}}$ 与 $\mathrm{Params}_{\mathrm{tcs}}, \mathrm{MACs}_{\mathrm{tcs}}$ 分别表示标准 1D 卷积与 `TCSConv`（深度卷积加逐点卷积）的参数量及乘加次数。

**纸笔算例验证**：取 MatchboxNet-3×2×64 典型隐层参数 $C_{\mathrm{in}} = C_{\mathrm{out}} = 64$、大时间卷积核 $K = 15$、1 秒输入帧长 $T = 100$：
- **标准 1D 卷积**：参数量 $= 64 \times 64 \times 15 = \mathbf{61{,}440}$，乘加次数 $= 61{,}440 \times 100 = \mathbf{6{,}144{,}000\ \mathrm{MACs}}$；
- **`TCSConv`（DW + PW）**：深度卷积占 $64 \times 15 = 960$ 参数，逐点卷积占 $64 \times 64 = 4{,}096$ 参数，合计仅 **`5,056`** 参数与 **`505,600 MACs`**；
- **精确压缩比**：$61{,}440 / 5{,}056 = \mathbf{12.15\times}$（验证式 `(4-4)` 极限：$\left(\frac{1}{64} + \frac{1}{15}\right)^{-1} = \frac{960}{79} \approx 12.15$）。

凭借这一算力红利，完整的 MatchboxNet-3×1×64 全网仅 **`77 K`** 参数（MatchboxNet-3×2×64 仅 `93 K`），张量流严格沿 `(B, 64, T) → 3 × [B 个 TCSConv(K=13/15/17) + Residual] → AdaptiveAvgPool1D → Linear(128→K)` 单线前进，全 1D 规则算子无复杂张量转置，极其契合 NPU、TFLite Micro 与嵌入式 DSP 向量指令集；其同源架构也被扩展为语音活动检测模型 **MarbleNet**（`arXiv:2010.13886`）。

#### 第三代 · BCResNet（广播残差网络）

**核心直觉**：纯 1D 卷积（TC-ResNet / MatchboxNet）虽然极快，但把整个频率轴 $F$ 压扁为无序通道后，丧失了声学里极其宝贵的**频率局部平移不变性**——同一个词由男低音（基频 $f_0 \approx 110\ \mathrm{Hz}$）与女高音或儿童（$f_0 \approx 280\ \mathrm{Hz}$）说出时，共振峰沿频率轴整体上移，2D 频率卷积能用同一组滤波器轻松捕捉这种平移，而 1D 卷积必须靠更多参数死记硬背。反过来，若全网采用 2D 卷积，时间轴滑窗又要在每个频率通道上重复计算 $F$ 遍。Kim 等人提出的 **BCResNet**（Broadcasted Residual Learning，`arXiv:2106.04140`）用一条极其优雅的**广播残差块**同时拿到了两者的最优解：先在 2D 频时图上只做沿频率轴的轻量卷积 $f_2$ 提取共振峰局部结构，再沿频率维取平均池化 $\mathrm{avg}_F(\cdot)$ 把特征压扁成 1D 时间序列，仅在这条单行 1D 序列上运行高感受野时间深度卷积 $f_1$，最后沿频率维广播（Broadcast）加回 2D 特征图。

**广播残差块精确公式与张量维度流**：给定 2D 声学特征张量 $\mathbf{X} \in \mathbb{R}^{B \times C \times F \times T}$，BCResNet 单个残差块的输出 $\mathbf{Y} \in \mathbb{R}^{B \times C \times F \times T}$ 定义为：

$$
\mathbf{Y} = \mathbf{X} + f_2(\mathbf{X}) + \mathrm{Bcast}\!\left(f_1\!\left(\mathrm{avg}_F\!\left(f_2(\mathbf{X})\right)\right)\right)
\tag{4-5}
$$

> **符号速译与张量流**：$f_2(\cdot)$ 为 2D 频率深度可分离卷积（核尺寸 $k_f \times 1$，接逐通道频域归一化），保持 `(B, C, F, T)` 形状；$\mathrm{avg}_F(\mathbf{Z})_{b,c,1,t} = \frac{1}{F}\sum_{f=1}^{F} Z_{b,c,f,t}$ 沿频率轴求均值，将张量压成 `(B, C, 1, T)`；$f_1(\cdot)$ 为 1D 时间深度可分离卷积（核尺寸 $1 \times k_t$，可配时间扩张率与 Swish 激活，接逐点 $1\times 1$ 卷积），仍在 `(B, C, 1, T)` 上执行；$\mathrm{Bcast}(\cdot)$ 将 1D 时间输出沿频率轴复制扩展 $F$ 份恢复为 `(B, C, F, T)`，与 $f_2(\mathbf{X})$ 及恒等捷径 $\mathbf{X}$ 逐元素相加。

**退化极限与算力精确算账**：当 $F = 1$ 时，$\mathrm{avg}_F$ 与 $\mathrm{Bcast}$ 均退化为恒等映射，式 `(4-5)` 退化为常规 1D 残差卷积。在真实声学特征尺寸 $C = 32, F = 20, T = 50, k_f = k_t = 3$ 下手算深度卷积乘加次数：

- **标准 $3 \times 3$ 2D 深度卷积**：$C \cdot F \cdot T \cdot (k_f k_t) = 32 \times 20 \times 50 \times 9 = \mathbf{288{,}000\ \mathrm{MACs}}$；
- **BCResNet 频率分支 $f_2$**：$C \cdot F \cdot T \cdot k_f = 32 \times 20 \times 50 \times 3 = \mathbf{96{,}000\ \mathrm{MACs}}$；
- **BCResNet 时间分支 $f_1$**：$C \cdot 1 \cdot T \cdot k_t = 32 \times 1 \times 50 \times 3 = \mathbf{4{,}800\ \mathrm{MACs}}$（对比 2D 时间深度卷积 $96{,}000\ \mathrm{MACs}$，时间建模开销精确缩减 $F = 20\times$）。

两者相加合计 **`100,800 MACs`**，在保留 2D 频率平移不变性的前提下实现 **`2.86×`** 深度卷积加速。凭借这一结构，`BCResNet-1` 仅用 **`9.2 K`** 参数与 `3.1 M MACs` 即可在 Speech Commands v2 上取得极高唤醒精度，`BCResNet-8`（`~321 K` 参数）更是长期占据端侧固定词 KWS 的精度—算力帕累托前沿。

#### 第四代 · WeKws、openWakeWord 与 ZP-KWS 开放词汇个性化唤醒

前三代主干主要解决“出厂烧死 1～5 个固定唤醒词”的问题，但真实工业落地还面临两大痛点：**其一，百万条训练录音不可能靠人工逐帧标出每个音节的起止毫秒**；**其二，越来越多的用户希望自由输入任意自定义唤醒词（如宠物名或专属指令），且只响应机主本人的声音**。第四代体系正是为此而生：

- **WeKws（`arXiv:2210.16743`）**：面向生产首发的轻量流式开源工具箱，支持 **DFSMN** 与 **MDTC（多尺度扩张时间卷积）**骨架（一维因果空洞卷积的感受野指数扩展公式详见第 5 章）。其最核心的工程突破是 **Max-Pooling 损失函数**——训练时无需强对齐工具标出精确帧号，只需知道正样本音频段 $\mathcal{W}$ 内含唤醒词，反向传播自动挑出窗口内后验峰值帧 $p_{\max} = \max_{t \in \mathcal{W}} p_t$ 计算二元交叉熵。这迫使网络自发把高响应集中在信息最完备、最不易与日常口语前半段混淆的**尾音节**上，大幅压低误触发；当需要扩展到多词或半开放词表时，还可结合无对齐音素级帧解码打分（连接主义时序分类 `CTC` 的前向-后向精确推导详见第 10 章）。
- **openWakeWord**：采用冻结的通用轻量语音特征提取主干，每个自定义唤醒词仅挂接极小的全连接或轻量循环分类头（数万参数），通过批量文本转语音合成多音色正样本与海量困难负样本快速冷启动，极大降低了个人与开源智能家居定制新唤醒词的门槛。
- **ZP-KWS（零样本开放词汇个性化唤醒，`arXiv:2606.20106`）**与 **PCOV-KWS（`arXiv:2603.18023`）**：进一步把“任意用户文本自定制唤醒词”与“仅限机主声纹响应”合二为一。请仔细对照下方论文原图 **PF-V4-065** 拆解 ZP-KWS 的三编码器并行与乘法后融合架构：

![PF-V4-065 ZP-KWS 零样本开放词汇个性化关键词唤醒三编码器与声纹乘法后融合架构](../figures/papers/v4_pool/PF-V4-065_zp_kws.png)

*图 4-2（PF-V4-065，来源：Hu et al., `arXiv:2606.20106`）：ZP-KWS 零样本开放词汇个性化关键词唤醒架构，区分训推共有（实线）、仅训练期（点线）与仅推理期（虚线）三条数据流。*

沿图中四个核心模块逐层读解其工作机理：

- **顶部 Speaker Encoder（机主声纹验证支路）**：接收注册音频（`Enrollment Audio`）与实时输入音频（`Input Audio`），经冻结预训练声纹嵌入提取器分别输出 $\mathbf{e}_{\mathrm{spk}}^{\mathrm{enroll}}$ 与 $\mathbf{e}_{\mathrm{spk}}^{\mathrm{input}}$，计算余弦相似度再经校准线性层与 Sigmoid 映射为说话人概率 $p_{\mathrm{spk}}$。
- **中部 Audio Encoder（双支路声学编码）**：上支路经冻结预训练编码器接 `Conv1D + BN + ReLU` 提取高层表征 $\mathbf{E}_{\mathrm{pt}}$；下支路从 `Log-Mel` 经两层 `Conv1D`、两层双向门控循环单元（`BiGRU×2`，循环单元详见第 5 章）与全连接层提取细粒度频谱特征 $\mathbf{E}_{\mathrm{stft}}$（训练期附加对齐损失 $\mathcal{L}_{\mathrm{align}}$），两路求和组成音频序列 $\mathbf{E}_{\mathrm{audio}}$。
- **底部 Text Encoder 与中段 Pattern Extractor**：文本编码器将任意用户输入的 `Keyword Text` 映射为音素/文本序列嵌入 $\mathbf{E}_{\mathrm{text}}$；随后 `Pattern Extractor`（基于自注意力交互，详见第 5 章）把 $\mathbf{E}_{\mathrm{audio}}$ 与 $\mathbf{E}_{\mathrm{text}}$ 联合交互为 $\mathbf{E}_{\mathrm{joint}}$。
- **右侧 Pattern Discriminator 与乘法后融合**：音频侧经 `GRU + FC + Sigmoid` 输出句级关键词概率 $p_{\mathrm{utt}}$（主损失 $\mathcal{L}_{\mathrm{utt}}$），文本侧在训练期输出音素级概率 $\mathbf{p}_{\mathrm{phon}}$（辅助损失 $\mathcal{L}_{\mathrm{phon}}$）；推理期直接执行乘法后融合 $p_{\mathrm{final}} = p_{\mathrm{utt}} \cdot p_{\mathrm{spk}}$，零重训即可同时锁定“对的词”与“对的人”。

下表汇总四代工业 KWS 主干的核心预算、感受野与部署特性（对照闭源端侧商用参照如 Porcupine，表中仅列开源可复现口径）：

| 代表体系 | 核心算子与张量巧思 | 参数量 / 单秒算力 | 典型片上 SRAM 需求 | 词表能力 | 核心优势与典型落地场景 |
|---|---|---|---|---|---|
| **DFSMN**（`1803.05030`） | 低秩投影 + 跨层有限脉冲抽头记忆块 | `50 K～300 K` / `5～25 M MACs` | `6～32 KiB`（状态缓存） | 固定唤醒词 | 零循环依赖、因果延迟可控、中文智能音箱主力 |
| **TC-ResNet / MatchboxNet**（`2004.08531`） | 频率折入通道 + 1D `TCSConv`（DW+PW） | `77 K～140 K` / `~10～20 M MACs` | `32～128 KiB` | 固定指令/词 | 乘法量压减 `12×`，全 1D 算子极易编译至 MCU/DSP |
| **BCResNet**（`2106.04140`） | 2D 频率卷积 + 频轴均值压 1D + 广播残差 | `9.2 K～321 K` / `3.1～105 M MACs` | `40～256 KiB` | 固定唤醒词 | 保留频率平移不变性，精度—算力帕累托前沿 |
| **WeKws**（`2210.16743`） | DFSMN / MDTC 流式骨架 + Max-Pooling 损失 | `< 300 K` / `10～30 M MACs` | `32～128 KiB` | 固定 / 音素级 | 免逐帧强对齐，自动锁定尾音节尖峰，工业部署成熟 |
| **openWakeWord** | 冻结共享声学主干 + 轻量词分类头 + TTS 合成 | 单词头 `~20 K～50 K` | `~数 MiB`（CPU 级） | 轻量自定义词 | 无需海量真人录词，创客与开源智能家居快速冷启 |
| **ZP-KWS**（`2606.20106`） | 声学双支路 + 文本编码器 + 声纹乘法后融合 | 百万至千万级（端云协同/大核） | `数十 MiB`（应用处理器） | 零样本开放词 + 声纹 | 用户任意改词且仅响应机主，杜绝旁人或电视误唤醒 |

**工业训练数据增强与困难负例压测铁律**：架构只决定上限的一半，另一半决定于负样本分布。生产级 KWS 训练必须叠加五类强增强：① 真实与仿真房间脉冲响应（RIR）卷积覆盖 `RT60 = 0.2～1.0 s` 远场混响；② 混合 `-5 dB` 至 `+20 dB` 的客厅电视、音乐、车噪与多语种人声底噪（Babble）；③ 语速扰动（`0.9×～1.1×`）与音高微调模拟老人、儿童及急促连读；④ **困难近音负例挖矿（Hard Negative Mining）**——主动搜集与唤醒词共享 2～3 个音节的日常高频词（如唤醒词为“你好小智”时专挖“你好同事”“小志快过来”）并给高采样权重；⑤ 在上百小时未见真实广播与影视对白流上跑全量滑窗扫描，实测绘制 `FA/24h` vs `FRR` 的 DET 曲线，绝不拿几百条短音频的分类准确率冒充上线标准。

<a name="sec-4-2-3"></a>

### 4.2.3 唤醒后处理平滑、冷却防抖与 `0.5 s` Pre-roll 环形交接契约

端侧 KWS 逐帧吐出后验得分后，直接对单帧取阈值极易受瞬时噪声毛刺干扰，也会在一次合法唤醒期间连续触发五六次重复事件。工程上普遍采用**两级滑窗多音素乘积置信度平滑**配**固定冷却窗（Cooldown / Debouncing）**。设唤醒词由 $K$ 个有序子词或音素目标组成，第 $t$ 帧输出各目标后验 $p_{t,k} \in [0, 1]$，先在长度为 $W_{\mathrm{sm}}$（典型 `5～10` 帧即 `50～100 ms`）的滑动平均窗内抑噪，再在最大唤醒词时长窗 $W_{\mathrm{max}}$（典型 `100` 帧即 `1.0 s`）内取每个目标的峰值并求几何平均作为综合置信度 $C_t$：

$$
\bar{p}_{t,k} = \frac{1}{W_{\mathrm{sm}}} \sum_{\delta=0}^{W_{\mathrm{sm}}-1} p_{t-\delta,k}, \qquad
C_t = \left(\prod_{k=1}^{K} \max_{\,t - W_{\max} + 1 \le \tau \le t} \bar{p}_{\tau,k}\right)^{1/K}
\tag{4-6}
$$

> **符号速译与防抖契约**：式 `(4-6)` 中 $C_t$ 采用几何平均而非算术平均，是为了施加“一票否决”的逻辑与约束——哪怕前三个音节得分高达 `0.99`，只要最后一个音节缺失（$\max \bar{p}_{\tau,K} = 0.01$），几何平均就会立刻跌落至 $0.99^{3/4}\cdot 0.01^{1/4} \approx \mathbf{0.31}$ 从而拒绝误唤醒（而算术平均仍高达 `0.745`！）。一旦 $C_t \ge \tau$ 触发合法唤醒，状态机立即锁死冷却计时器 $T_{\mathrm{cool}} \in [1.0, 2.0]\ \mathrm{s}$，冷却期内屏蔽所有重复触发信号。

紧随其后的最关键系统契约，是解决**一句话连读（One-Shot）吞字**难题。用户极少规规矩矩地说“嗨小智——（停两秒等提示音）——明天北京下雨吗”，而是脱口连读“嗨小智明天北京下雨吗”。由于滑窗平滑与尾音确认，KWS 发出触发信号的物理时刻 $t_{\mathrm{trig}}$ 往往滞后于唤醒词真实结束点 `120～250 ms`——此时后续指令的首字甚至前两字已经说完！若此刻才开启麦克风推流，后端收到的便是残缺指令。标准工程解法是在 KWS 前端常驻一块零动态分配的**环形预缓冲（Pre-roll Ring Buffer）**：采集线程持续将原始近端 PCM 写入固定循环数组，触发时刻原子回退读指针，将 `0.5 s` 前导上下文（Pre-roll）、整段唤醒词与检测滞后区间一次性打包回放给下游，并由接收端在 `100～200 ms` 内突发追平至实时时钟：

$$
B_{\mathrm{ring}} = \left(T_{\mathrm{pre}} + T_{\mathrm{kw}} + T_{\mathrm{la,kws}}\right) \cdot f_s \cdot b_{\mathrm{sample}}, \qquad
n_{\mathrm{send,0}} = \left(n_{\mathrm{trig}} - \left\lfloor \left(T_{\mathrm{pre}} + T_{\mathrm{kw}} + T_{\mathrm{la,kws}}\right) f_s \right\rfloor\right) \bmod N_{\mathrm{cap}}
\tag{4-7}
$$

> **符号速译**：$B_{\mathrm{ring}}$ 为环形预缓冲总字节数，$T_{\mathrm{pre}}, T_{\mathrm{kw}}, T_{\mathrm{la,kws}}$ 分别为前导预缓冲、唤醒词本体与确认滞后时长，$f_s$ 为采样率，$b_{\mathrm{sample}}$ 为单采样点字节数；$n_{\mathrm{trig}}$ 为触发写指针，$N_{\mathrm{cap}}$ 为缓冲区采样总容量，$n_{\mathrm{send,0}}$ 为回退后的发送起始读指针。
>
> **15 秒 SRAM 精确算账**：在 `16 kHz / 16-bit` 单声道（$b_{\mathrm{sample}} = 2\ \mathrm{B}$）下，单算 $T_{\mathrm{pre}} = 0.5\ \mathrm{s}$ 前导预缓冲仅占 $0.5 \times 16{,}000 \times 2 = 16{,}000\ \mathrm{B} \approx \mathbf{15.63\ KiB}$；连同 $T_{\mathrm{kw}} = 1.0\ \mathrm{s}$ 唤醒词本体与 $T_{\mathrm{la,kws}} = 0.25\ \mathrm{s}$ 确认滞后（合计 `1.75 s`），整块环形队列也仅需 $1.75 \times 32{,}000 = 56{,}000\ \mathrm{B} \approx \mathbf{54.69\ KiB}$。交接时务必遵守一条与[第 3 章](03_front-end-enhancement-aec.md)咬合的铁律：**Pre-roll 环形队列必须缓存 AEC 出口的 A 路（未过度降噪流）而非 B 路强增强流**，确保云端二次校验与全模态理解模型能同时听见真实背景声学特征而免受端侧降噪伪影污染。

```mermaid
flowchart LR
    A["AEC 后 A 路 16kHz PCM"] --> R["1.75s 环形预缓冲 (54.69 KiB)"]
    B["AEC 后 B 路降噪流"] --> K["KWS 100Hz 滑窗几何均值 + 冷却防抖"]
    K -- "t = t_trig 触发回退指针" --> R
    R -- "突发回放: 0.5s Pre-roll + 唤醒词 + 连读首字" --> U["云端二次校验与上游编码器"]
```

*图 4-3：`0.5 s` Pre-roll 环形预缓冲与 A/B 双路分叉的 One-Shot 无缝交接数据流。*

---

<a name="sec-4-3"></a>

## 4.3 工业级因果声学 VAD 深度解剖与施密特四态滞回机

通道成功唤醒或进入自由对话会话后，系统进入高频的“听—判—切”循环。此时需要第二道门卫——**因果声学语音活动检测（Acoustic VAD）**——以几十毫秒的节奏持续区分“人类发声”与“背景静默或非人声干扰”，再经滞回状态机组装成完整、不碎裂的语音片段。

<a name="sec-4-3-1"></a>

### 4.3.1 四代工业因果声学 VAD 横评、窗长评测陷阱与三段真声听诊

从经典电信统计模型到现代工业轻量神经网络，因果声学 VAD 经历了四代演进：

#### 1. WebRTC GMM-VAD（经典 6 子带对数似然比基线）

早期实时通信标配 WebRTC VAD 并非简单比较全频带音量，而是通过级联半带滤波器组将 `80～4{,}000 Hz` 语音频带划分为 **6 个非均匀子带**（`80–250`、`250–500`、`500–1{,}000`、`1{,}000–2{,}000`、`2{,}000–3{,}000`、`3{,}000–4{,}000 Hz`）。在每个子带 $b \in \{1, \dots, 6\}$ 上，模型假设对数子带能量 $E_{b,t}$ 在“有语音”（$H_1$）与“纯噪声”（$H_0$）两种假设下分别服从双分量高斯混合分布（GMM），在线自适应追踪底噪均值与方差，逐帧计算子带对数似然比（Log-Likelihood Ratio, LLR）并加权求和：

$$
\Lambda_b[t] = \ln \frac{\sum_{m=1}^{2} w_{b,m}^{(1)}\,\mathcal{N}\!\left(E_{b,t};\,\mu_{b,m}^{(1)}, (\sigma_{b,m}^{(1)})^2\right)}{\sum_{m=1}^{2} w_{b,m}^{(0)}\,\mathcal{N}\!\left(E_{b,t};\,\mu_{b,m}^{(0)}, (\sigma_{b,m}^{(0)})^2\right)}, \qquad
\Lambda_{\mathrm{tot}}[t] = \sum_{b=1}^{6} \alpha_b\, \Lambda_b[t]
\tag{4-8}
$$

> **符号速译**：$b \in \{1,\dots,6\}$ 为子带索引，$E_{b,t}$ 为第 $t$ 帧第 $b$ 子带对数能量；$w_{b,m}^{(1)}, \mu_{b,m}^{(1)}, (\sigma_{b,m}^{(1)})^2$ 与上标 $^{(0)}$ 分别为“有语音”（$H_1$）和“纯噪声”（$H_0$）双分量 GMM 的权重、均值与方差；$\Lambda_b[t]$ 为子带对数似然比，$\alpha_b$ 为子带加权系数，$\Lambda_{\mathrm{tot}}[t]$ 为帧级总似然比。

**6 子带纸笔算例与物理局限**：设在某浊元音帧上 6 个子带测得的对数似然比为 $\boldsymbol{\Lambda}[t] = [1.8,\ 2.4,\ 2.1,\ 1.2,\ 0.4,\ -0.3]$（中低频共振峰能量显著高出底噪，高频 `3–4 kHz` 略低于宽带底噪），取等权 $\alpha_b = 1$ 时总对数似然比 $\Lambda_{\mathrm{tot}}[t] = \mathbf{7.60}$（子带均值 `1.27`），果断触发语音态。WebRTC GMM-VAD 的最大优点是纯定点 C 代码、几微秒耗时、零神经网络依赖；但致命缺陷同样来自其物理建模本身——它只看单帧子带能量相对底噪的瞬时抬升，**无法识别人声独有的基频谐波梳状结构与音节调制韵律**。因此遇到机械键盘敲击、拍手、咳嗽、餐具碰撞或流行音乐鼓点时，子带能量瞬间飙升，WebRTC GMM-VAD 会大面积误报；反过来遇到低声耳语或高频清擦音（`/s, f, ɕ/`）时又极易漏检。

#### 2. Silero VAD（生态标杆轻量因果网络）

**Silero VAD** 将输入波形经短时傅里叶变换（STFT）后送入轻量卷积特征提取器与单向循环状态单元（循环序列建模原理详见第 5 章），全模型 ONNX 体积仅约 **`1.8～2.2 MiB`**，在 `16 kHz` 下以 **`32 ms`（`512` 样点）**为标准步长单帧推理耗时不足 `1 ms`（单核 CPU），采用完全商业友好的 **`MIT`** 许可证。它凭借极低的部署门槛与跨平台 ONNX 支持成为开源 Voice Agent 的默认基线；但在强非稳态噪声、高能量歌声背景及要求 `< 20 ms` 紧贴起止边界的极速抢话场景下，`32 ms` 的粗步长与传统训练域分布使其尾延迟与抗音乐误触发能力弱于新一代细步长工业 VAD。

#### 3. TEN-VAD（超细步长低尾延迟因果检测器与 `L08` 许可红线）

**TEN-VAD** 专为低延迟实时交互设计，采用 **`10 ms` 或 `16 ms`** 极细帧移的因果时频神经网络架构。相比 `32 ms` 步长模型，细粒度时间分辨率令其在语音起止过渡处的滞后显著缩小，对背景音乐与非人声瞬态的拒识也更为敏锐。然而在工程选型中必须特别高亮其**合规硬红线**：`TEN-VAD` 上游仓库并非标准 OSI 开源协议，而是受许可审计 **`L08`** 条款约束的 **`Apache-2.0 + Additional Restrictions`（Non-OSI）**，条款明确禁止终端/端侧设备部署，且禁止与声网 Agora 竞争。任何商用或端侧硬件立项前都必须经法务团队独立评审隔离，绝不可将其混同为普通 `Apache-2.0` 直接集成。

#### 4. FireRedVAD（`arXiv:2603.10420`，高抗噪 `0.6 M` 因果 DFSMN 与 mVAD 三分类）

小红书团队随 `FireRedASR2S`（`arXiv:2603.10420`）开源的 **FireRedVAD** 采用仅约 **`0.6 M`** 参数的轻量因果 DFSMN 骨架，帧移 **`10 ms`**，纯 CPU 毫秒级运行，并采用 `Apache-2.0` 开源许可。其最突出的工业创新在于同时提供标准流式 VAD 与 **mVAD 三分类模式（语音 / 歌声 / 音乐与环境事件）**——在车载座舱、直播间与客厅场景中，传统双分类 VAD 常把流行歌曲人声误当成用户指令送进下游，而 mVAD 直接在声学门控层剥离背景歌声与乐器声，大幅压低误触发同时守住语音截断率。根据原论文在 `FLEURS-VAD-102` 多语种基准上的官方评测，FireRedVAD 取得 AUC-ROC **`99.60%`**、F1 **`97.57%`**、FAR **`2.69%`**，显著优于同口径评测的 Silero-VAD（F1 `95.95%`）与 TEN-VAD（F1 `95.19%`）。此外，FunASR 生态的 **FSMN-VAD**（`MIT` 许可，`10 ms` 帧移）同样基于 DFSMN 家族，在离线中文长音频高吞吐切分上表现稳健。

| 工业声学 VAD | 核心网络骨架与输出语义 | 帧移步长 | 典型模型体积 / 算力 | 许可证与合规边界 | 典型优势与主要短板 |
|---|---|---|---|---|---|
| **WebRTC GMM-VAD** | 6 子带双分量 GMM 对数似然比 | `10 / 20 / 30 ms` | `< 50 KiB`（纯定点 C） | `BSD-3-Clause` | 极低微秒级开销；遇键盘/咳嗽/音乐大面积误报 |
| **Silero VAD** | STFT + 轻量 Conv + 单向循环单元 | `32 ms`（`512` 样点） | `~1.8–2.2 MiB` ONNX | **`MIT`**（商业友好） | 生态最成熟、开箱即用；`32 ms` 粗步长尾延略大 |
| **TEN-VAD** | 低延迟因果时频神经帧检测器 | `10 ms` / `16 ms` | 轻量级 CPU 毫秒级 | **`Apache-2.0 + 附加限制`**（`L08` Non-OSI）\* | 起止边界紧贴、抗音乐误触发佳；受 `L08` 禁端侧与竞品限制 |
| **FireRedVAD**（`2603.10420`） | `0.6 M` 轻量因果 DFSMN + mVAD 三分类 | `10 ms` | `~0.6 M` 参数，CPU 毫秒级 | `Apache-2.0` | `FLEURS-VAD-102` F1 `97.57%`，原生抗背景歌声与强噪 |
| **FSMN-VAD**（FunASR） | 深层前馈序列记忆网络（DFSMN） | `10 ms` | 轻量级无循环高吞吐 | **`MIT`** | 离线中文长音频批切极其稳健；极弱噪声精修略逊新代 |

\*表注（合规红线）：`TEN-VAD` 采用 **`Apache-2.0 + Additional Restrictions`（`L08` Non-OSI）**，明确禁止终端/端侧设备部署且禁止与声网 Agora 竞争，选型前须完成法务合规核准。

**隐藏的评测陷阱——窗长与帧移 $H$ 口径对齐**：横向对比多款声学 VAD 时，很多团队会直接拿不同仓库默认输出的帧级预测各自算 F1，结果得出严重失真的排名。Kumar 等人（`arXiv:2610.14607`）的系统基准研究证明，分析窗长与帧移 $H$ 会直接改变噪声下的指标形态，公平比较必须回到**逐采样真值对齐网格**。请看下方论文原图 **PF-56**：

![PF-56 噪声下不同窗长与帧移 H 的声学 VAD 公平评测管线（arXiv:2610.14607 Fig. 1）](../figures/papers/tier2/PF-56.png)

*图 4-4（PF-56，来源：Kumar et al., `arXiv:2610.14607`, Fig. 1）展示了严苛的噪声 VAD 评测闭环：上支路将 `LibriSpeech test-clean` 干净语料与 **9 大类真实环境噪声家族**（`9 noise families`）在 **`-5 dB` 至 `+20 dB`** 宽信噪比区间混音生成 `16 kHz` 带噪 WAV，按统一帧移 `hop = H` 切帧并送入各待测检测器得到帧级得分 $s_k$；下支路直接从强制对齐（`Forced alignments`）导出逐采样点真值掩码（`Sample labels (.npy)`），两者对齐汇入统一的 `AUC`、`AP` 与 `F1@0.5` 计分器。这正呼应了全书音频评测八要素——脱离统一的信噪比梯度、噪声类型与帧移 $H$ 网格，孤立报出一个 `F1 = 97%` 毫无横向可比性。*

**工业声学 VAD 三段官方实盘真声听诊台**（试听前请先调低音量，依次对比弱音量连读、强声学事件混杂与长停顿底噪三大典型工况）：

- **真声听诊 #2（细粒度连续语音检测）**：[`v4_02_ten_vad_sample.ogg`](../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_ten_vad_sample.ogg) <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_ten_vad_sample.ogg"></audio>（`7.64 s`，RMS `-31.75 dBFS`，TEN-VAD 官方公开连续测试样本）。
  - **听诊要点**：整段录音电平偏低（`-31.75 dBFS`）且包含多处自然语句间隙。老式能量门限极易把低能量音节尾音切掉，考验细步长（`10～16 ms`）神经 VAD 在弱音量下紧贴真实语音起止点的敏感度。
- **真声听诊 #3（强声学事件与语音混杂）**：[`v4_02_firered_vad_event.ogg`](../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_firered_vad_event.ogg) <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_firered_vad_event.ogg"></audio>（`22.02 s`，RMS `-9.90 dBFS`，FireRedVAD 官方声学事件混杂测试样本）。
  - **听诊要点**：响度高且夹杂显著非人声声学事件。若仅用 WebRTC GMM-VAD，高能量事件片段几乎全部误触发；现代神经 VAD（尤其是带三分类意识的 FireRedVAD）则需将非人声冲击与真正的人类语音清晰剥离。
- **真声听诊 #4（带长停顿与室内底噪的连续口语）**：[`v4_02_silero_vad_pause.ogg`](../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_silero_vad_pause.ogg) <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_silero_vad_pause.ogg"></audio>（`30.01 s`，RMS `-24.09 dBFS`，Silero-VAD 官方测试录音前 30 秒）。
  - **听诊要点**：细听语句之间的多次自然呼吸、短停顿与长静音。若不做滞回状态机平滑而直接单阈值硬切，每处清擦音衰落都会把一句话切得支离破碎；反之若静音尾拖过长，前后两句又会粘连成超长片段。

<a name="sec-4-3-2"></a>

### 4.3.2 施密特双阈值迟滞状态机（Schmitt Hysteresis FSM）与 10 帧手算演练

拿到神经 VAD 逐帧输出的人声概率序列 $\{p_t\}_{t=0}^{T-1}$ 后，工程上**不宜**写一条 `if p_t >= 0.5: speech` 就直接切段。真实语音的清辅音、气口与语尾衰落常使 $p_t$ 在 `0.38～0.55` 之间剧烈抖动，单阈值硬切不仅会把孤立的瞬时咔哒声错当成语音，还会把一句连贯的话剁成多段碎片（称作**颤振，Chatter**）。

标准工业解法是引入模拟电路中的**施密特触发器双阈值迟滞（Schmitt Hysteresis）**，构建显式的**四态有限状态机（4-State FSM）**：
- **`SILENCE`**（确认静默态）；
- **`PRE_SPEECH`**（起音试探确认态，对应配套纯 NumPy 内核 [`codes/kernels/g07_vad_schmitt_fsm.py`](../codes/kernels/g07_vad_schmitt_fsm.py) 中的 `MAYBE_SPEECH`）；
- **`SPEECH`**（已确认发声态）；
- **`TRAILING_SILENCE`**（句尾静音挂起态，对应 `g07` 内核中的 `HANGOVER`）。

设高开启阈值 $\theta_{\mathrm{on}}$ 与低退出阈值 $\theta_{\mathrm{off}}$ 满足 $0 \le \theta_{\mathrm{off}} < \theta_{\mathrm{on}} \le 1$，两者之间构成宽度 $\theta_{\mathrm{on}} - \theta_{\mathrm{off}}$ 的**滞回死区**；并设最短起音时长对应连续帧数 $N_{\mathrm{sp}} = \lceil \mathrm{min\_speech\_ms} / H \rceil$、静音挂起尾拖对应连续帧数 $N_{\mathrm{sil}} = \lceil \mathrm{min\_silence\_ms} / H \rceil$。第 $t$ 帧的状态转移方程精确定义为：

$$
S_t =
\begin{cases}
\mathrm{SPEECH}, & S_{t-1} \in \{\mathrm{SILENCE},\, \mathrm{PRE\_SPEECH}\} \;\land\; p_t \ge \theta_{\mathrm{on}} \;\land\; c_{\mathrm{sp}} + 1 \ge N_{\mathrm{sp}}, \\
\mathrm{PRE\_SPEECH}, & S_{t-1} \in \{\mathrm{SILENCE},\, \mathrm{PRE\_SPEECH}\} \;\land\; p_t \ge \theta_{\mathrm{on}} \;\land\; c_{\mathrm{sp}} + 1 < N_{\mathrm{sp}}, \\
\mathrm{SILENCE}, & S_{t-1} = \mathrm{PRE\_SPEECH} \;\land\; p_t < \theta_{\mathrm{on}}, \\
\mathrm{SPEECH}, & S_{t-1} \in \{\mathrm{SPEECH},\, \mathrm{TRAILING\_SILENCE}\} \;\land\; p_t \ge \theta_{\mathrm{off}}, \\
\mathrm{SILENCE}, & S_{t-1} \in \{\mathrm{SPEECH},\, \mathrm{TRAILING\_SILENCE}\} \;\land\; p_t < \theta_{\mathrm{off}} \;\land\; c_{\mathrm{sil}} + 1 \ge N_{\mathrm{sil}}, \\
\mathrm{TRAILING\_SILENCE}, & S_{t-1} \in \{\mathrm{SPEECH},\, \mathrm{TRAILING\_SILENCE}\} \;\land\; p_t < \theta_{\mathrm{off}} \;\land\; c_{\mathrm{sil}} + 1 < N_{\mathrm{sil}}
\end{cases}
\tag{4-9}
$$

> **符号速译**：$c_{\mathrm{sp}}$ 记录进入 `PRE_SPEECH` 后连续满足 $p_t \ge \theta_{\mathrm{on}}$ 的帧数（一旦回落至 $p_t < \theta_{\mathrm{on}}$ 立即清零并丢弃试探起点 $s_{\mathrm{onset}}$）；$c_{\mathrm{sil}}$ 记录跌破 $\theta_{\mathrm{off}}$ 后的连续静音帧数（一旦在达到 $N_{\mathrm{sil}}$ 前出现 $p_t \ge \theta_{\mathrm{off}}$ 立即清零并无缝恢复 `SPEECH`）；$t_{\mathrm{last}}$ 持续追踪最后一个满足 $p_t \ge \theta_{\mathrm{off}}$ 的激活帧号。当 `TRAILING_SILENCE` 计数满 $N_{\mathrm{sil}}$ 闭合语音段时，裸区间记为半开区间 $[s_{\mathrm{onset}},\, t_{\mathrm{last}} + 1)$——尾端点自动回退剔除多余挂起静音。

随后为每条确认裸段 $[s_m, e_m)$ 前后对称叠加**前置/后置回溯保护带** $N_{\mathrm{pad}} = \lceil \mathrm{speech\_pad\_ms} / H \rceil$（兜住语音起头微弱的清爆破音与句尾气音），并将接触或重叠的保护带区间自动合并：

$$
[\tilde{s}_m,\, \tilde{e}_m) = \left[\max(0,\, s_m - N_{\mathrm{pad}}),\; \min(T,\, e_m + N_{\mathrm{pad}})\right), \qquad
[\tilde{s}_{m-1},\, \tilde{e}_{m-1}) \cup [\tilde{s}_m,\, \tilde{e}_m) \;\text{if}\; \tilde{s}_m \le \tilde{e}_{m-1}
\tag{4-10}
$$

> **符号速译**：$[s_m, e_m)$ 为第 $m$ 条确认裸语音段的半开帧区间，$N_{\mathrm{pad}}$ 为前后对称保护带帧数，$T$ 为序列总帧长，$[\tilde{s}_m, \tilde{e}_m)$ 为施加保护带并截断于 $[0, T]$ 后的输出区间；若与前一段接触或重叠（$\tilde{s}_m \le \tilde{e}_{m-1}$）则自动合并。

下图用标准状态机直观画出四个状态之间的完整流转与重置规则：

```mermaid
stateDiagram-v2
    [*] --> SILENCE : "初始化 c_sp=0, c_sil=0"
    SILENCE --> SILENCE : "p_t < theta_on"
    SILENCE --> PRE_SPEECH : "p_t >= theta_on 且 N_sp > 1 [记 onset=t, c_sp=1]"
    SILENCE --> SPEECH : "p_t >= theta_on 且 N_sp = 1 [记 onset=t, last=t]"

    PRE_SPEECH --> PRE_SPEECH : "p_t >= theta_on 且 c_sp+1 < N_sp [c_sp+=1]"
    PRE_SPEECH --> SPEECH : "p_t >= theta_on 且 c_sp+1 >= N_sp [last=t]"
    PRE_SPEECH --> SILENCE : "p_t < theta_on [拒绝瞬态尖峰, 清空 onset 与 c_sp]"

    SPEECH --> SPEECH : "p_t >= theta_off [弱音节落入滞回带保活, last=t]"
    SPEECH --> TRAILING_SILENCE : "p_t < theta_off 且 N_sil > 1 [c_sil=1]"
    SPEECH --> SILENCE : "p_t < theta_off 且 N_sil = 1 [闭合段 onset..last+1]"

    TRAILING_SILENCE --> SPEECH : "p_t >= theta_off [短停顿桥接恢复, c_sil=0, last=t]"
    TRAILING_SILENCE --> TRAILING_SILENCE : "p_t < theta_off 且 c_sil+1 < N_sil [c_sil+=1]"
    TRAILING_SILENCE --> SILENCE : "p_t < theta_off 且 c_sil+1 >= N_sil [闭合裸段 + 加 pad 保护带]"
```

*图 4-5：施密特双阈值四态滞回有限状态机（`SILENCE / PRE_SPEECH / SPEECH / TRAILING_SILENCE`），对应纯 NumPy 参考内核 [`codes/kernels/g07_vad_schmitt_fsm.py`](../codes/kernels/g07_vad_schmitt_fsm.py)。*

**10 帧噪声尖峰过滤与弱音节保活纸笔手算例**：设帧移 $H = 30\ \mathrm{ms}$，超参取 $\theta_{\mathrm{on}} = 0.50$、$\theta_{\mathrm{off}} = 0.35$、$N_{\mathrm{sp}} = 2$（`min_speech_ms = 60 ms`）、$N_{\mathrm{sil}} = 2$（`min_silence_ms = 60 ms`）、$N_{\mathrm{pad}} = 1$（`speech_pad_ms = 30 ms`）。输入 10 帧神经 VAD 概率序列 `p = [0.08, 0.84, 0.11, 0.62, 0.79, 0.41, 0.18, 0.71, 0.12, 0.09]`（含第 1 帧敲键盘尖峰 `0.84`、第 5 帧弱音节 `0.41` 与第 6 帧句中短喘气 `0.18`）：

| 帧号 $t$ | 概率 $p_t$ | 与双阈值比较 | 状态 $S_t$ | 计数器变化与工程动作 |
|---:|---:|---|---|---|
| `0` | `0.08` | $< 0.50$ | `SILENCE` | 初始静默 |
| `1` | `0.84` | $\ge 0.50$ | `PRE_SPEECH` | **孤立噪声尖峰触发试探**：`onset=1, c_sp=1 < 2` |
| `2` | `0.11` | $< 0.50$ | `SILENCE` | **尖峰被成功过滤**：未满 `N_sp=2`，清空 `onset` 与 `c_sp=0` |
| `3` | `0.62` | $\ge 0.50$ | `PRE_SPEECH` | 真语音起音：`onset=3, c_sp=1` |
| `4` | `0.79` | $\ge 0.50$ | `SPEECH` | `c_sp=2 >= 2` 升格确认发声，`last=4` |
| `5` | `0.41` | $\in [0.35, 0.50)$ | `SPEECH` | **落入滞回死区且 $\ge \theta_{\mathrm{off}}$**：弱音节保活，`last=5` |
| `6` | `0.18` | $< 0.35$ | `TRAILING_SILENCE` | 句中短停顿挂起：`c_sil=1 < 2`（拒绝过早断句） |
| `7` | `0.71` | $\ge 0.35$ | `SPEECH` | **从挂起态无缝恢复**：桥接短停顿，`c_sil=0, last=7` |
| `8` | `0.12` | $< 0.35$ | `TRAILING_SILENCE` | 句尾静音开始：`c_sil=1 < 2` |
| `9` | `0.09` | $< 0.35$ | `SILENCE` | `c_sil=2 >= 2` 闭合裸段 **`[3, 8)`**（回退至 `last+1=8`） |

最后对裸段 `[3, 8)` 按式 `(4-10)` 施加前后 `pad_frames = 1` 回溯保护带，输出唯一完整的语音段 **`[(2, 9)]`**。作为直接对照，若在同一段 10 帧序列上退化为单阈值硬切（$\theta_{\mathrm{on}} = \theta_{\mathrm{off}} = 0.50, N_{\mathrm{sp}} = 1, N_{\mathrm{sil}} = 1, N_{\mathrm{pad}} = 0$），结果会瞬间碎裂为 **`[(1, 2), (3, 5), (7, 8)]`** 三段——既把第 1 帧的键盘尖峰错放进下游，又把帧 5～6 处的一句完整话生生斩成两截。

读者可在终端运行 [`codes/kernels/g07_vad_schmitt_fsm.py`](../codes/kernels/g07_vad_schmitt_fsm.py) 的 32 帧内置演示 `run_demo()`（$\theta_{\mathrm{on}}=0.50, \theta_{\mathrm{off}}=0.35, N_{\mathrm{sp}}=3, N_{\mathrm{sil}}=5, N_{\mathrm{pad}}=1$）。该演示同样会精确复现 2 帧瞬态脉冲拒识、弱音节保活、3 帧句中停顿桥接，最终输出唯一裸段 `[8, 22)` 与保护带区间 `[7, 23)`（各态计数：`SILENCE=12, MAYBE_SPEECH=4, SPEECH=9, HANGOVER=7`）。

<a name="sec-4-3-3"></a>

### 4.3.3 声学 VAD 的固有物理天花板与空可行域悖论

即便把神经网络声学 VAD 和施密特四态滞回状态机打磨到极致，声学门控依然撞上一堵**靠纯声学特征永远无法翻越的物理天花板**：声学 VAD 只能回答“声带此刻停振了多少毫秒”，却完全不知道说话人“话是不是说完了”。对比下面两句日常口语的静默瞬间：

- **句中思考停顿（未完）**：“我想一下……（静默 `550 ms`）……明天再去。”
- **真实话轮结束（已完）**：“就定在明天吧。（静默 `550 ms`）”

在停顿爆发后的前 `500 ms` 里，两段波形在麦克风端的短时能量、过零率与梅尔谱特征几乎完全一致（都是纯底噪！）。现在把端到端实时交互的延迟预算写成严格的闭区间不等式：设产品规定的端到端响应延迟红线为 $B_{\mathrm{e2e}}$（例如人类自然对话舒适区 `500 ms`），扣除网络传输、编码、大模型首字生成与语音合成固有的下游链路时延 $D_{\mathrm{sys}}$（典型 `350 ms`），留给声学静音尾拖的最大物理预算为 $B_{\mathrm{e2e}} - D_{\mathrm{sys}}$；另一方面，为了不打断人类平均持续 $T_{\mathrm{pause}} \in [400, 600]\ \mathrm{ms}$ 的句中思考停顿，静态静音尾拖 $T_{\mathrm{hang}}$ 又必须大于 $T_{\mathrm{pause}}$：

$$
T_{\mathrm{pause}} < T_{\mathrm{hang}} \le B_{\mathrm{e2e}} - D_{\mathrm{sys}} \quad \Longrightarrow \quad T_{\mathrm{hang}} \in (400,\ 150]\ \mathrm{ms} = \varnothing
\tag{4-11}
$$

> **符号速译**：$T_{\mathrm{pause}}$ 为人类句中思考停顿时长，$T_{\mathrm{hang}}$ 为静态静音尾拖时长，$B_{\mathrm{e2e}}$ 为端到端响应延迟红线，$D_{\mathrm{sys}}$ 为下游网络、编码、生成与合成固定链路耗时。

**空可行域悖论**的代数含义一目了然：当 $T_{\mathrm{pause}} \ge B_{\mathrm{e2e}} - D_{\mathrm{sys}}$ 时，无论工程师怎样通宵微调 `min_silence_ms`，纯声学固定计时都不存在任何同时满足“不抢话”与“不迟钝”的参数点。想把可行域从空集重新撑开，系统必须升级到第三道门卫——利用句尾韵律线索、对话节奏与语言语义完整性动态裁决话轮边界。

---

<a name="sec-4-4"></a>

## 4.4 多级语义端点检测（EOU / sVAD）与话轮预测（Turn-Taking）

破除纯声学空可行域悖论的关键思路，是把“静态盲等 $N_{\mathrm{sil}}$ 毫秒”改造为**语义与韵律驱动的动态端点预测**：当说话人语调平稳下坠且语义语法完全闭合（如“就定在明天吧”）时，系统无需傻等 `600 ms`，在 `80～200 ms` 内就果断交付下游；当说话人尾音平悬、连词未闭（如“帮我查一下明天下午去上海的……”）时，即便嘴闭上了 `500 ms`，系统也知道对方正在构思，主动拉长耐心窗口绝不抢话。围绕这一目标，学术界与工业界发展出**双轨未来活动投影（VAP，完整双轨全双工控制面详见第 36 章）**与**声学—文本联合 EOU / 免转写 sVAD** 两大主力范式。

<a name="sec-4-4-1"></a>

### 4.4.1 双轨未来活动投影（256 态联合预测与 16 态边际化手算）

**物理与对话直觉**：传统端点分类器往往要求人工在语料里生硬标出每一处“是否说完”，但真实人类面对面聊天根本不是非黑即白的“你说完按回车，我再说”——两人经常同时发出短暂附和（如“嗯嗯”“对对”），也会提前预判对方将在半秒后交出话筒。Ekstedt 与 Skantze 提出的 **Voice Activity Projection（VAP，`arXiv:2205.09812`，完整双轨全双工控制面与连续时间系统详见第 36 章）**彻底换了一种建模视角：它不预测人工定义的离散标签，而是以自监督方式直接预测**未来 `2.0 s` 内双方各自 4 个非均匀时间窗的二值语音活动联合概率分布**。

具体来说，VAP（详见第 36 章）把从当前时刻 $t$ 向后的 `2.0 s` 划分为 4 个由近及远逐渐加宽的窗口：

$$w_0 = [0.0,\ 0.2]\ \mathrm{s}, \quad w_1 = [0.2,\ 0.6]\ \mathrm{s}, \quad w_2 = [0.6,\ 1.2]\ \mathrm{s}, \quad w_3 = [1.2,\ 2.0]\ \mathrm{s}$$

其中 $w_0, w_1, w_2, w_3$ 依次为由近及远的 4 个未来时间窗，长度分别为 `[0.2, 0.4, 0.6, 0.8] s`（近处要精确到百毫秒以防错判起音，远处只需把握趋势）。说话人 A 占高 4 bit、说话人 B 占低 4 bit，每人每窗用 `1` 表示该窗内存在主导发声、`0` 表示静默，两人合起来恰好构成 $2^{2 \times 4} = 2^8 = \mathbf{256}$ 种互斥联合离散状态！模型只需在双声道特征上做单次 `256` 路分类即可输出完整的联合分布 $\{P(s)\}_{s=0}^{255}$（双轨编码器与跨声道自注意力结构详见第 5 章与第 36 章）。请看下方论文原图 **PF-V4-058**，直观理解 VAP（详见第 36 章）如何把未来窗口映射为 **Shift（换轮）** 与 **Hold（保权）**：

![PF-V4-058 双轨未来活动投影在话轮切换（Shift）与保持（Hold）上的时间窗构造](../figures/papers/v4_pool/PF-V4-058_vap_voice_activity_projection.png)

*图 4-6（PF-V4-058，来源：Ekstedt & Skantze, `arXiv:2205.09812`，完整双轨系统详见第 36 章）直观呈现了 VAP 预测的两种核心对话动态：上下两张图左侧 `Pre-offset (1s)` 均为当前说话人（黄轨）发声尾段，中间粉红色区域为静默过渡带，右侧 `Post-offset (1s)` 则揭示了截然不同的未来走势——上图由另一位说话人（蓝轨）在后续窗口接管发声，即为 **Shift（话轮切换）**；下图在短暂静默后仍由原说话人（黄轨）继续发言，即为 **Hold（话轮保持）**。*

**从 256 态联合分布到条件换轮概率的精确边际化推导**：给定当前正在说话的一方（记为当前说话人 `cur`，另一方为 `nxt`），VAP（详见第 36 章）聚焦于**远期决定性窗口**（256 态下为后半视野 $w_2, w_3$，即 `0.6～2.0 s`），将所有状态划分为四类互斥集合：
- **换轮集 $\mathcal{S}_{\mathrm{shift}}$**：远窗内当前说话人静默且对方活跃；
- **保权集 $\mathcal{S}_{\mathrm{hold}}$**：远窗内当前说话人活跃且对方静默——如果对方只在近窗 $w_0, w_1$（`0.0～0.6 s`）短促地附和了一声“嗯嗯”随后在远窗归于静默，而原说话人在远窗继续发言，这类状态会被自动划入 $\mathcal{S}_{\mathrm{hold}}$（保权附和），从而天然免疫纯声学门控最头疼的“附和误打断”难题（非打断倾听回馈机制详见第 36 章）；
- **双静默集 $\mathcal{S}_{\mathrm{sil}}$** 与 **远期持续重叠集 $\mathcal{S}_{\mathrm{ov}}$**：从条件换轮比值的分母中剔除。

由此得到双轨投影的边际化条件换轮概率 $P_{\mathrm{shift}}$ 与保权概率 $P_{\mathrm{hold}}$（VAP 完整双轨部署详见第 36 章，纯 NumPy 参考内核见 [`codes/kernels/g27_vap_turn_projection.py`](../codes/kernels/g27_vap_turn_projection.py)）：

$$
P_{\mathrm{shift}} = \frac{\sum_{s \in \mathcal{S}_{\mathrm{shift}}} P(s)}{\sum_{s \in \mathcal{S}_{\mathrm{shift}}} P(s) + \sum_{s \in \mathcal{S}_{\mathrm{hold}}} P(s)}, \qquad
P_{\mathrm{hold}} = \frac{\sum_{s \in \mathcal{S}_{\mathrm{hold}}} P(s)}{\sum_{s \in \mathcal{S}_{\mathrm{shift}}} P(s) + \sum_{s \in \mathcal{S}_{\mathrm{hold}}} P(s)} = 1 - P_{\mathrm{shift}}
\tag{4-12}
$$

> **符号速译**：$P(s)$ 为联合分布中第 $s$ 个离散状态的预测概率，$\mathcal{S}_{\mathrm{shift}}$ 与 $\mathcal{S}_{\mathrm{hold}}$ 分别为远期决定性窗口内的换轮状态集与保权状态集；$P_{\mathrm{shift}}$ 与 $P_{\mathrm{hold}}$ 为剔除双静默和远期持续重叠后的条件换轮概率与保权概率。

**极小 4 窗（每方 2 窗、4 bit、16 态）纸笔手算例（与 `g27` 内核精确闭合）**：为便于纸笔全手算，构造同构缩微版——说话人 A（当前说话人）与说话人 B 各有 2 个未来窗（近窗 $w_0$、远窗 $w_1$），共 4 bit 即 $2^4 = \mathbf{16}$ 个状态，以远窗 $w_1$ 作为决定性窗口。设模型输出分布集中在以下 4 个非零状态（其余 12 态概率为 `0`，总和严格为 `1.00`）：

| 状态编码 `(A_w0, A_w1 \| B_w0, B_w1)` | 整数状态 ID | 概率 $P(s)$ | 远窗 $w_1$ 活跃方 | 归属集合 | 对话物理语义 |
|---|---:|---:|---|---|---|
| `(1, 1 \| 0, 0)` | `12` | `0.10` | 仅 A 活跃 | $\mathcal{S}_{\mathrm{hold}}$ | A 继续持有话权 |
| `(0, 0 \| 1, 1)` | `3` | `0.50` | 仅 B 活跃 | $\mathcal{S}_{\mathrm{shift}}$ | A 已停、B 干脆接管话轮 |
| `(1, 0 \| 0, 1)` | `9` | `0.20` | 仅 B 活跃 | $\mathcal{S}_{\mathrm{shift}}$ | A 在近窗收尾、B 在远窗接棒 |
| `(0, 0 \| 0, 0)` | `0` | `0.20` | 双方皆静默 | $\mathcal{S}_{\mathrm{sil}}$ | 共同沉默（不计入条件分母） |

代入式 `(4-12)` 立刻心算得 $P(\mathcal{S}_{\mathrm{shift}}) = 0.50 + 0.20 = 0.70$、$P(\mathcal{S}_{\mathrm{hold}}) = 0.10$，进而得到：

$$
P_{\mathrm{shift}} = \frac{0.70}{0.70 + 0.10} = \frac{0.70}{0.80} = \mathbf{0.875}, \qquad
P_{\mathrm{hold}} = \frac{0.10}{0.80} = \mathbf{0.125}
$$

其中分子 `0.70` 与 `0.10` 分别汇总自换轮集 $\mathcal{S}_{\mathrm{shift}}$ 与保权集 $\mathcal{S}_{\mathrm{hold}}$（双静默态 `0` 不计入条件分母）。由于 $P_{\mathrm{shift}} = 0.875$ 远高于 `0.50` 门槛，系统果断触发换轮让话。进一步运行 [`codes/kernels/g27_vap_turn_projection.py`](../codes/kernels/g27_vap_turn_projection.py) 完整的 `256` 态实跑验证：在**纯短附和重叠场景**（A 全程活跃 `(1,1,1,1)`、B 仅在近窗说“嗯嗯” `(1,0,0,0)` 或 `(1,1,0,0)`），内核测得 $P_{\mathrm{backchannel,hold}} = \mathbf{0.8849}$、$P_{\mathrm{shift}} = \mathbf{0.0060} < 0.50$，稳稳保住当前播报不被误打断；而在**真实换轮交接场景**中，$P_{\mathrm{shift}}$ 一跃升至 **`0.9917`**，零犹豫交出话权。

<a name="sec-4-4-2"></a>

### 4.4.2 声学—文本联合 EOU 与免转写 sVAD 工业前沿谱系

在真实 Voice Agent 与全双工语音对话落地中，除双轨活动投影外，工业界围绕**更低端到端判停延迟**、**更强语义理解**与**抗回声干扰**演化出六条极具代表性的技术路线。

#### 1. NVIDIA `Parakeet-Realtime-EOU-120m`（流式识别与 `<EOU>` 特殊标记联合发射）

传统级联管线需要先等声学 VAD 报停（耗去 `300～500 ms`），再把最终文本送给语言模型判断话有没有说完，两级串行叠加了沉重的延迟税。NVIDIA 开源的 **`Parakeet-Realtime-EOU-120m`**（`120 M` 参数）给出了一种极致紧凑的一体化思路：采用流式缓存感知声学编码器（`FastConformer` 缓存机制详见第 5 章）配流式换能器解码器（`RNN-T` 流式逐帧发射机理详见第 10 章），直接将专用的话尾特殊标记 **`<EOU>`（End-of-Utterance）** 编入识别词表并联合端到端训练。请对照下方官方架构图 **PF-V4-060**：

![PF-V4-060 NVIDIA Parakeet-Realtime-EOU-120m 因果流式识别与 80 ms 原生 EOU 发射架构](../figures/papers/v4_pool/PF-V4-060_nvidia_parakeet_realtime_eou_120m.png)

*图 4-7（PF-V4-060，来源：NVIDIA Parakeet-Realtime-EOU-120m 官方发布）直观展示了这一“识别即判停”的流式时序：麦克风音频按固定块流入绿色 `Parakeet-Realtime-EOU-120m` 因果主干，模型边听边依次吐出 `"tell"`、`"me"`、`"a"`，当用户说完 `"joke"` 后仅需再滑过一个 **`80 ms`** 的尾帧块，模型同时结合声学语调收束与已解码的祈使句语义，直接连同最后一个词发射 `"joke<EOU>"`！由于解码状态本身同时握有声学帧表征与历史文本上下文，它无需外挂独立文本判停模型即可把话尾等待延迟从传统半秒压缩至百毫秒级。*

#### 2. FireRedChat（`arXiv:2509.06502`，可插拔全双工 Turn-Taking 三联门控）

在开源全双工工程框架里，小红书团队的 **FireRedChat**（`arXiv:2509.06502`）清晰示范了如何把前端门控做成一个与下游大脑完全解耦、可热插拔的标准中枢。请对照下方原论文总架构图 **PF-V4-062** 拆解四栏协作关系：

![PF-V4-062 FireRedChat 全双工语音交互框架与 Turn-Taking 三联门控总架构](../figures/papers/v4_pool/PF-V4-062_fireredchat.png)

*图 4-8（PF-V4-062，来源：FireRedChat, `arXiv:2509.06502`）：FireRedChat 全双工语音交互四栏横向架构，前端 Turn-Taking 门控中枢与后端交互引擎完全解耦。*

沿图从左到右拆解四栏职责：最左侧 **Client** 负责声卡采集播报（`Audio Recording & Playback`）与实时收发，通过 `Audio RTC Service` 双向连接核心门控中枢 **Turn-Taking**；该中枢显式串联 **`pVAD`**（声纹个性化检测，过滤旁人闲聊）、**`Barge-In`**（抢话打断检测，完整回滚协议详见第 35 章）与 **`End-of-Turn`**（流式语义判停）三件套。右侧 **Interaction Module** 借统一事件接口热插拔级联（`ASR → LLM → TTS`）、半级联（`AudioLLM → TTS`）或原生端到端（`Speech to Speech`）交互主干，并由 **Dialogue Manager** 扩展维护多轮历史、提示与工具调用。

#### 3. Easy Turn（`arXiv:2509.23938`）与 Smart-Turn v3 / LiveKit 动态融合门控

当系统不希望把判停绑死在某个特定 ASR 模型上，而是追求轻量、多语言、高解释性的对话轮次分类时，**Easy Turn**（`arXiv:2509.23938`）与开源社区广泛采用的 **Smart-Turn v3 + LiveKit Turn Detector** 双轨方案提供了两条极佳路径：

- **Easy Turn（话轮四分类融合模型）**：用轻量声学编码器对接小型语言侧主干，联合声学韵律与语义上下文，不再只输出粗暴的二值“说完/没说完”，而是将实时语音状态精细划分为**四类对话动作**——**完整（Complete）**、**未完（Incomplete）**、**回馈附和（非打断倾听短词，详见第 36 章）**与**等待（Wait）**。四分类输出直接打通了下游对话状态机：收到 `Complete` 立刻生成回复，收到 `Incomplete` 或 `Wait` 耐心保持倾听，收到附和词则继续当前播报不中断。
- **Smart-Turn v3（纯音频免转写韵律判停）与 LiveKit Turn Detector（文本语义判停）**：开源 `Smart-Turn v3` 将轻量音频编码器量化至约 **`8 MiB`（INT8 ONNX）**，直接截取最近 `8.0 s` 音频（不足 `8 s` 采用**左补零、右对齐贴紧末端**以固定句尾降调特征的相对位置），单核 CPU 约 `10 ms` 即可给出纯声学韵律完结概率 $p_{\mathrm{turn}}^{\mathrm{ac}}$，完全免去等待 ASR 转写的延迟税；若管线已有流式部分转写，可并行叠加轻量因果文本判停器（如 LiveKit Turn Detector）输出文本语义完结概率 $p_{\mathrm{turn}}^{\mathrm{sem}}$。

将两路概率加权融合为综合完结概率 $p_{\mathrm{eou}}$，即可把固定静音等待升级为**自适应动态静音挂起时长** $T_{\mathrm{hang,dyn}}$：

$$
p_{\mathrm{eou}} = w_{\mathrm{ac}}\, p_{\mathrm{turn}}^{\mathrm{ac}} + (1 - w_{\mathrm{ac}})\, p_{\mathrm{turn}}^{\mathrm{sem}}, \qquad
T_{\mathrm{hang,dyn}} = T_{\min} + \left(1 - p_{\mathrm{eou}}\right)^{\gamma} \left(T_{\max} - T_{\min}\right)
\tag{4-13}
$$

> **符号速译与手算对照**：$w_{\mathrm{ac}} \in [0, 1]$ 为声学韵律权重（纯音频免转写部署时取 $w_{\mathrm{ac}} = 1$）；$\gamma \ge 1$ 为非线性敏度指数（线性映射取 $\gamma = 1$）；$T_{\min}, T_{\max}$ 为允许的最短与最长挂起边界（典型取 `160 ms` 与 `1,400 ms`）。取 $\gamma = 1, w_{\mathrm{ac}} = 0.4$ 代入两组真实工况：当用户干脆说完指令（$p_{\mathrm{turn}}^{\mathrm{ac}} = 0.90, p_{\mathrm{turn}}^{\mathrm{sem}} = 0.95 \Rightarrow p_{\mathrm{eou}} = 0.93$），动态等待自动收紧至 $160 + 0.07 \times 1{,}240 = \mathbf{246.8\ ms}$；当用户句中卡壳停顿（$p_{\mathrm{turn}}^{\mathrm{ac}} = 0.25, p_{\mathrm{turn}}^{\mathrm{sem}} = 0.10 \Rightarrow p_{\mathrm{eou}} = 0.16$），等待自动放宽至 $160 + 0.84 \times 1{,}240 = \mathbf{1{,}201.6\ ms}$，用不到 15 毫秒的额外推理开销彻底拆除了式 `(4-11)` 的空可行域死锁！

#### 4. FD-VAD（`arXiv:2609.35791`，免转写流式全双工因果语义 VAD）

面向全双工持续监听与复杂语义停顿场景，**FD-VAD**（Full-Duplex Semantic VAD，`arXiv:2609.35791`）探索了“冻结预训练语音编码器 + 轻量下采样适配 + 小参数因果语言模型”的免转写（ASR-Free）流式端点推理范式。请仔细对照下方论文原图 **PF-V4-063** 逐层读解其因果滑动窗与帧率压缩账本：

![PF-V4-063 FD-VAD 面向全双工场景的 2.56 s 因果窗流式声学-语义融合端点检测架构](../figures/papers/v4_pool/PF-V4-063_fd_vad.jpg)

*图 4-9（PF-V4-063，来源：FD-VAD, `arXiv:2609.35791`）：FD-VAD 免转写流式语义端点检测架构，采用 `2.56 s` 因果窗与 `320 ms` 步进。*

自底向上读解其流式计算账本：输入波形经冻结预训练自监督编码器（`Frozen WavLM Encoder`，输出 `50 Hz` 连续特征，自监督语音表征机理详见第 8 章）送入可训练 **Modality Adapter**，执行 `k = 4` 时间下采样压至 **`12.5 Hz`**（`2.56 s` 窗口仅占 `32` 个时间步）。顶层将短指令提示与这 `32` 步音频特征拼接，输入 `Qwen2.5-0.5B` 语义端点推理器（配冻结底座与参数高效微调适配，详见第 21 章）；训练期仅在最后分块（`last chunk`）计算监督损失以严格匹配流式因果边界，推理直接输出 **`Continue`** 或 **`Stop`**，既免去 ASR 转写延迟税，又在全双工残余回声与句中犹疑语境下保持稳健。

#### 5. Next-Turn（`arXiv:2606.18094`，剩余开口时长感知联合预测）

上述多数模型都把端点检测框死在“此刻是/否终点”的二元分类里，但这会丢掉一个宝贵的连续物理信号——**说话人距离下一次继续开口还剩多少时间**。**Next-Turn**（`arXiv:2606.18094`）提出了一种极具启发性的时长感知（Duration-Aware）联合建模思路：除了常规二分类头，再并联一个时长回归头预测从当前时刻 $t$ 到下一次真实语音起音 $t_{\mathrm{onset}}$ 的截断剩余时长（若已说话则为 `0`，若已彻底说完则封顶于 $\tau_{\max}$）。请看下方原论文架构图 **PF-V4-064**：

![PF-V4-064 Next-Turn 二分类与剩余开口时长回归联合端点预测架构](../figures/papers/v4_pool/PF-V4-064_next_turn.png)

*图 4-10（PF-V4-064，来源：Next-Turn, `arXiv:2606.18094`）上半部对比了训练期按随机截断点 $t_i$ 裁剪输入（`Crop`）与推理期接收流式 `Incoming chunk` 经 `Audio Encoder` 送入 `Output Module` 的统一结构；下半部并排拆解了三种输出模块设计——**(a) Single: Binary Only** 仅做 `non-EP / EP` 二分类输出 $s_{\mathrm{bin}}(t)$；**(b) Single: Duration Only** 仅做时长回归预测目标 $y_{\mathrm{dur}}(t) \in \{0,\, t_{\mathrm{onset}}-t,\, \tau_{\max}\}$ 并归一化为得分 $s_{\mathrm{dur}}(t)$；**(c) Joint: Binary + Duration** 将两路得分按权重 $w$ 与 $1-w$ 线性融合。*

其联合判停得分公式简洁明了：

$$
y_{\mathrm{dur}}(t) = \mathrm{clip}\!\left(t_{\mathrm{onset}} - t,\; 0,\; \tau_{\max}\right), \qquad
s_{\mathrm{joint}}(t) = w\, s_{\mathrm{bin}}(t) + (1 - w)\, s_{\mathrm{dur}}(t)
\tag{4-14}
$$

> **符号速译**：$t_{\mathrm{onset}}$ 为下一次真实语音起音时刻，$\tau_{\max}$ 为最大截断沉默时长上限，$y_{\mathrm{dur}}(t)$ 为截断剩余开口时长目标；$s_{\mathrm{bin}}(t)$ 与 $s_{\mathrm{dur}}(t)$ 分别为二分类头与归一化时长回归头得分，$w \in [0, 1]$ 为线性融合权重，$s_{\mathrm{joint}}(t)$ 为最终联合判停得分。
>
> **工程直觉**：二分类标签在真实停顿边界上往往带有主观标注噪声（停 `450 ms` 算不算终点因标注员而异），而“距离下一句开口还有多少毫秒”可以直接从大量真实双人对话录音的客观时间戳里零人工成本自动提取。通过回归剩余沉默时长，网络被迫学会区分“只是换口气、马上 `200 ms` 后就要接下一半”（小 $y_{\mathrm{dur}}$）与“彻底讲完、后面至少两秒不会再开口”（逼近 $\tau_{\max}$），使联合融合得分 $s_{\mathrm{joint}}(t)$ 在低延迟区间获得更平滑的精度—延迟曲线。

#### 6. TurnFSM（`arXiv:2609.04240`）与 Phoenix-VAD（`arXiv:2509.20410`）

沿着免转写流式语义门控继续向前推演，近期工作进一步把传统手工编写的外置状态机规则直接融进神经模型内部：**TurnFSM**（`arXiv:2609.04240`）将流式语义语音活动检测与**句级拒识（Utterance-Level Rejection，例如过滤自言自语、背景旁观者闲聊与无意图碎语）**的状态转移逻辑直接内化进语言模型推理循环中，减少了多模块串联导致的状态撕裂；**Phoenix-VAD**（`arXiv:2509.20410`）同样聚焦全双工实时语音交互的流式语义端点检测，强调低延迟增量更新与抗嘈杂误切。关于这些语义门控在全双工 6 队列并发引擎中如何触发无锁 `epoch` 冲刷与 `played_ms` 上下文截断，留待卷五第 35～36 章展开完整工程剖析。

<a name="sec-4-4-3"></a>

### 4.4.3 话轮停顿与短附和实盘真声听诊台

为了切身感受为什么必须把第三级语义与韵律判别接入前端门控，请调低音量依次试听下方三段来自双轨活动投影官方示例（VAP 详见第 36 章）与 Full-Duplex-Bench（`arXiv:2503.04721`）基准的真实语音：

- **真声听诊 #5（句尾韵律与轮次交接线索）**：[`v4_02_vap_turn_sample.ogg`](../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_vap_turn_sample.ogg) <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_vap_turn_sample.ogg"></audio>（`2.34 s`，RMS `-19.92 dBFS`，VAP 官方轮次预测测试原声，双轨全双工详见第 36 章）。
  - **听诊要点**：重点捕捉最后一秒的音高（基频 $f_0$）下行曲线与音节拉长减速——这正是免转写韵律模型（如 VAP〔详见第 36 章〕与 Smart-Turn v3）无需等 ASR 输出文字就能提前几百毫秒识别出“即将交棒”的物理依据。
- **真声听诊 #6（真实人类短附和防误打断样本）**：[`v4_02_fdb_v15_backchannel_01.ogg`](../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_fdb_v15_backchannel_01.ogg) <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_fdb_v15_backchannel_01.ogg"></audio>（`0.70 s`，RMS `-13.03 dBFS`，Full-Duplex-Bench v1.5 真实短附和原声）。
  - **听诊要点**：这段仅 `0.70 s` 的短促回应能量很强（`-13.03 dBFS`），任何纯声学 VAD 都会立刻亮起高概率红灯。如果在助手正在播报长答案时把这声短附和当成抢话信号粗暴切断播报，交互体验会立刻碎裂；必须由 VAP 远窗边际化或 Easy Turn 四分类识别为非抢话回馈并维持保流（完整附和保流评估指标详见第 36 章）。
- **真声听诊 #7（真实口语停顿与轮次接话输入）**：[`v4_02_fdb_v15_turn_input.ogg`](../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_fdb_v15_turn_input.ogg) <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_fdb_v15_turn_input.ogg"></audio>（`11.98 s`，RMS `-22.25 dBFS`，Full-Duplex-Bench v1.5 轮次停顿与接话测试输入真声）。
  - **听诊要点**：全长近 12 秒的自然口语交错包含句中犹疑停顿与完整语义收束。试听时可以默默在心里按表计时：凡是单靠固定 `300 ms` 声学静音切分的位置，几乎都会在语义未闭合的半句处误切抢话；而等待语义与韵律闭合再触发，就能精准贴合人类听众的自然插话节奏。

---

<a name="sec-4-5"></a>

## 4.5 三级门控级联全景、延迟预算总表与工程选型决策

把前三大节拆解的每一道门卫重新拼回完整的实时语音系统，才能看清它们如何首尾咬合、在功耗、延迟与准确率之间严丝合缝地分工协作。

<a name="sec-4-5-1"></a>

### 4.5.1 KWS → 声学 VAD → 语义 EOU/sVAD 三级级联总对照表与联动时序图

下表从典型帧移延迟、核心物理/语义判据、核心评测红线指标、端云算力内存量级与代表开源体系七个维度，给出三级门控的横向总对照：

| 门控层级 | 步长 / 典型决策延迟 | 核心底层判据 | 核心误触发 / 失败指标 | 算力与内存量级 | 代表开源方案 | 典型部署位置 |
|---|---|---|---|---|---|---|
| **L1 · 端侧 KWS** | `10 ms` 帧移；触发确认滞后 `120～250 ms` | 特定唤醒词共振峰时序包络（可选声纹验证） | `FRR` @ `FA/h <= 0.05～0.1`（`FA/24h` DET 曲线） | `9 K～320 K` 参；`6～256 KiB` SRAM，毫瓦级 | DFSMN、MatchboxNet、BCResNet、WeKws、ZP-KWS | MCU / 音频 DSP / 端侧小核（常驻） |
| **L2 · 因果声学 VAD** | `10～32 ms` 帧移；施密特起音 `40～80 ms` | 人声基频谐波梳状结构、共振峰调制 + 施密特滞回 | 帧级 `AUC / F1@0.5`（统一 $H$）、误切率与非人声 `FAR` | `0.6 M` 参 / `~2 MiB` ONNX，单核 CPU `< 1 ms/帧` | WebRTC GMM、Silero VAD、FireRedVAD、TEN-VAD（`L08`） | 端侧采集线程或服务端媒体入口 |
| **L3 · 语义 EOU / sVAD** | `80～320 ms` 分块；动态尾等 `80～1,400 ms` | 句尾 $f_0$ 韵律、双轨未来投影、语法语义闭合与剩余时长 | 误抢话率、平均收尾等待、附和误打断率 | `8 MiB` INT8 CPU（`~10 ms`）至 `0.5B` GPU 轻量小模型 | VAP（详见第 36 章）、Parakeet-EOU-120m、FireRedChat、Easy Turn、FD-VAD、Next-Turn、TurnFSM | 云端控制面或端侧 NPU / GPU |

**三级级联总门控延迟核算**：将三级串联成端到端延迟账本，系统存在**首句唤醒态**与**连续对话态**两套不同的延迟方程。首句唤醒态受制于 KWS 确认滞后 $T_{\mathrm{la,kws}}$ 与 A 路 Pre-roll 突发追平耗时 $T_{\mathrm{catchup}}$；连续对话态则由声学 VAD 帧移 $T_{\mathrm{hop,vad}}$、语义动态挂起窗 $T_{\mathrm{hang,dyn}}$ 与语义端点模型单次推理耗时 $T_{\mathrm{infer,eou}}$ 决定：

$$
T_{\mathrm{gate,wake}} = T_{\mathrm{la,kws}} + T_{\mathrm{catchup}}, \qquad
T_{\mathrm{gate,turn}} = T_{\mathrm{hop,vad}} + T_{\mathrm{hang,dyn}}(p_{\mathrm{eou}}) + T_{\mathrm{infer,eou}}
\tag{4-15}
$$

> **符号速译**：$T_{\mathrm{gate,wake}}$ 与 $T_{\mathrm{gate,turn}}$ 分别为首句唤醒态与连续对话态的门控总延迟；$T_{\mathrm{la,kws}}$ 为 KWS 确认滞后，$T_{\mathrm{catchup}}$ 为 A 路 Pre-roll 突发追平耗时，$T_{\mathrm{hop,vad}}$ 为声学 VAD 帧移，$T_{\mathrm{hang,dyn}}(p_{\mathrm{eou}})$ 为动态挂起窗，$T_{\mathrm{infer,eou}}$ 为语义端点模型单次推理耗时。
>
> **典型数值账本**：若唤醒确认滞后 `180 ms` 且后端以 `4×` 实时突发追平 `0.5 s` Pre-roll 耗时 `125 ms`，则首句门控引入约 `305 ms` 启动偏移（但用户无吞字）；进入连续对话后，采用 `10 ms` 步长 FireRedVAD + `12 ms` Smart-Turn v3 推理，在明确收尾句（$p_{\mathrm{eou}} = 0.93 \Rightarrow T_{\mathrm{hang,dyn}} \approx 247\ \mathrm{ms}$）下总门控等待仅 **`269 ms`**，若改用 `Parakeet-Realtime-EOU-120m` 原生 `<EOU>` 发射，更可将话尾门控收敛至 **`80～140 ms`** 量级。

下面的 Mermaid 时序图完整串联了从待机休眠到唤醒交接、句中思考停顿保护直至句末极速提交的三级门控全生命周期：

```mermaid
sequenceDiagram
    autonumber
    participant Mic as 麦克风与AEC后A/B分叉
    participant Ring as A路1.75s Pre-roll环形缓冲
    participant KWS as L1端侧KWS
    participant VAD as L2声学VAD与四态施密特机
    participant EOU as L3语义EOU/sVAD
    participant Brain as 下游编码器与对话主干

    Note over Mic,Brain: 阶段 1：低功耗待机监听与 One-Shot 唤醒交接
    Mic->>Ring: 持续写入 A路 16kHz PCM (占 54.69 KiB SRAM)
    Mic->>KWS: B路 10ms 帧流式打分 (100 Hz)
    KWS->>KWS: 滑窗几何均值 C_t >= tau 且通过冷却窗
    KWS->>Ring: t=t_trig 触发唤醒，原子回退读指针
    Ring->>Brain: 突发回放 0.5s Pre-roll + 唤醒词 + 连读首字 (零吞字)
    KWS->>VAD: 激活会话态，开启 L2/L3 持续监听

    Note over Mic,Brain: 阶段 2：句中思考停顿（“我想一下……明天再去”）——拒绝误切抢话
    Mic->>VAD: B路流进入 FireRedVAD (10ms) + 施密特机
    VAD->>VAD: 用户停顿 200ms -> 进入 TRAILING_SILENCE 候选点
    VAD->>EOU: 触发语义端点检测 (送最近因果音频窗)
    EOU-->>VAD: 判为 Incomplete / Continue (p_eou=0.16)
    VAD->>VAD: 动态放宽挂起窗 T_hang_dyn -> 1,200 ms，保活当前话轮
    Mic->>VAD: 停顿 550ms 后用户续说「明天再去」-> 恢复 SPEECH

    Note over Mic,Brain: 阶段 3：语义韵律闭合——极速让话提交
    Mic->>VAD: 用户尾音降调结束 -> 静默 100ms 触发候选点
    VAD->>EOU: 送因果窗做语义 + 韵律联合裁决
    EOU-->>VAD: 判为 Complete / Stop / EOU (p_eou=0.95)
    VAD->>Brain: 在 160~220ms 内闭合段 + 保护带，提交下游生成回复
```

*图 4-11：KWS → 声学 VAD → 语义 EOU/sVAD 三级门控级联联动时序图，展示如何同步实现低功耗待机、One-Shot 零吞字交接、句中停顿保护与句末极速响应。*

<a name="sec-4-5-2"></a>

### 4.5.2 工程选型决策矩阵与交互实验室实测

面对不同硬件资源与业务形态，工程团队可按以下四象限决策矩阵快速敲定前端门控组合，并在上线前完成许可证与实机链路双审：

| 业务场景 | L1 唤醒与预缓冲方案 | L2 因果声学 VAD 与滞回配置 | L3 语义 EOU / sVAD 方案 | 关键合规与工程核查点 |
|---|---|---|---|---|
| **全模态实时 Voice Agent（手机 / 网页）** | 按键激活或可选端侧 WeKws + `0.5 s` A 路 Pre-roll | Silero VAD（`MIT`）或 FireRedVAD（`Apache-2.0`）+ 四态施密特机 | Smart-Turn v3 + LiveKit Turn Detector，或 FD-VAD / Parakeet-EOU-120m | 避免将 `TEN-VAD`（`L08` 非 OSI 限制）未经法务评审直接打包进商用端侧 App |
| **智能音箱 / 车载座舱（常开远场唤醒）** | BCResNet / WeKws（`<= 0.1 FA/h`）+ `1.75 s` 环形缓冲 + 云端复核；机主私密指令可选 ZP-KWS | FireRedVAD（启用 **mVAD 三分类**滤除车内音乐歌声）+ 宽保护带 | FireRedChat Turn-Taking 三联件（`pVAD` + 语义判停）或 Easy Turn 四分类 | 多麦波束成形与 AEC 双路分叉必须前置（详见第 3 章），Pre-roll 严格存 A 路 |
| **超低功耗 MCU / 蓝牙耳机离线指令** | MatchboxNet / BCResNet-1（`< 100 K` 参，INT8 静态分配）+ `55 KiB` 环形队列 | 极轻因果 DFSMN 或定制 WebRTC GMM 辅以能量护栏 | 通常省略云端 L3，采用轻量固定短尾拖（`250～350 ms`） | 严控片上峰值 SRAM 与唤醒电流（`< 2 mW`），冷却窗设 `1.5 s` 防回声连发 |
| **离线会议 / 播客长音频批量转写** | 无需 KWS | FSMN-VAD（`MIT`）或 FireRedVAD 批量切段 + 四态滞回与对称保护带 | 无需低延迟在线 EOU，改用声学大挂起（`600～1,000 ms`）保整句连贯 | 统一 `hop = H` 校准切段边界，防止长段超上游编码器最大窗长 |

> **交互实测与 10 秒可听反例**：展开下方 **Lab 4** 交互工作台，拖动 `VAD 静音等待` 滑块并一键切换 `FireRedVAD (0.6M DFSMN · 160 ms)` 预设，直观量化声学静音尾拖如何直接决定级联语音系统的响应速度；同时在终端运行 `.venv/bin/python scripts/omni_lab.py toy 07`（对应 [`codes/toys/toy07_duplex_collision.py`](../codes/toys/toy07_duplex_collision.py)）以及内核实跑 `.venv/bin/python -c "import codes.kernels.g07_vad_schmitt_fsm as g07, codes.kernels.g27_vap_turn_projection as g27; print(g07.run_demo()); print(g27.run_demo())"`，亲手验证施密特滞回与双轨 256 态附和保流的精确数字（VAP 完整双轨部署详见第 36 章）。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1&amp;tab=vad_aec" data-sim-title="Lab 4 · 端到端语音交互延迟拆解、VAD 端点与双工打断实验室">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 4 前端门控与全双工延迟实验室——声学 VAD 等待、AEC 回声与级联/双工预算对比
      <span class="sim-embed-sub">按需加载 · 实时拖动 VAD 静音等待时长、切换 FireRedVAD 预设与嘈杂咖啡馆开关，量化拆解端点等待对首包响应时间的影响</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互实验室</button>
      <a href="../assets/readme/lab/lab04_duplex_latency_bargein.html?tab=vad_aec" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-4-5-3"></a>

### 4.5.3 四类典型前端门控失效边界总账

即使三级门控全线配齐，真实声学世界的长尾极端样本依然会击穿默认阈值。下表给出四类最常见的一线故障边界、一句话可证伪诊断判据与可落地的工程缓解措施：

| 长尾极端边界 | 物理成因与失效表现 | 一句话可证伪判据 | 工程排查与补救措施 |
|---|---|---|---|
| **① 耳语与气声（Whispered Speech）** | 声带不振动导致基频 $f_0$ 与谐波梳状结构彻底消失，能量退化为宽带高频湍流噪声，与空调风声高度相似 | 将正常语调与同词耳语录音以相同增益送入神经 VAD，若耳语段帧级召回暴跌超过 `40%` 即证实谐波依赖过强 | 训练集专项混入耳语/低声语料；夜间/耳机近讲场景下调 $\theta_{\mathrm{on}}$（如 `0.50 → 0.35`）并依赖共振峰包络而非单纯基频谐波判据 |
| **② 远场电视 / 播客背景人声** | 电视音箱发出的是货真价实的人类语音，具备完整基频谐波与合理语义，声学 VAD 甚至通用语义 EOU 都会诚实报“真人在说话” | 在距麦克风 `3 m` 播放 `65 dB SPL` 新闻联播且无人交互时，若通用 KWS/VAD 持续拉起云端会话（`FA/h > 0.2`），即证实缺乏目标锁定 | 在 L1/L2 引入声纹锁定（如 **ZP-KWS** 乘法后融合或 **FireRedChat `pVAD`**），叠加近场直达混响比（DRR）与多麦波束空间过滤（详见第 3 章与第 15 章） |
| **③ 方言拖腔与句尾拉长** | 粤语、闽南语及多地口音的句末语气助词拖长、声调走势与普通话降调收束差异显著，纯声学韵律 EOU 常误把句尾拉长判成“犹豫未完”导致等待拉满 | 在方言自建盲测集上对比普通话与方言的 `T_hang_dyn` 中位数，若方言收尾等待系统性偏慢 `> 300 ms` 即证实韵律域偏移 | 选用多语种/方言覆盖的融合 EOU（如联合转写语义或方言微调 `Smart-Turn` / `FD-VAD`），避免单靠单一语种句尾降调做硬截断 |
| **④ 喘息、叹气、咳嗽与口吃阻塞** | 叹气与重喘具备持续 `300～800 ms` 的中低频气流能量极易误唤醒/误抢话；相反，口吃用户的喉部阻塞停顿可达 `1.0～1.5 s`，常规语义 EOU 也会提前抢话 | 在含叹气/咳嗽的静默测试流上若误触发率 `> 5%`，或在口吃阻塞语料上误打断率 `> 30%`，即证实现有门控未建模非语言发声与言语障碍 | 声学门控层引入非言语事件拒识头（区分咳嗽/叹气与真语音）；针对口吃或高龄慢语速用户开启无障碍自适应模式，检出重复起音或阻塞时自动将 $T_{\max}$ 放宽至 `2,000 ms` |

---

<a name="sec-4-6"></a>

## 4.6 本章配套习题与原始资料

> **接力棒 → 第 5 章**：至此，卷一的声学物理地基与上下两篇前端门控全部收官——原始声波已穿过采样时钟同步、线性与神经回声消除、A/B 双路分叉以及 KWS / 声学 VAD / 语义 EOU 三级开关门卫，以干净、完整、不碎裂的 `100 Hz` 时频特征形态稳稳站在神经网络主干的入口处。后续第 5 章将系统展开[第 5 章 · 音频神经网络基石与现代连续声学编码器主干](05_neural-bridge-continuous-encoders.md)，从零补齐现代音频深度网络的核心算子砖块（数值稳定 Softmax、沿轴归一化、深度可分离与因果空洞卷积、自注意力与相对位置移位），再系统解剖 `Conformer`、`Cache-Aware FastConformer`、`Zipformer` 与动态窗 `AuT` 如何把 `100 Hz` 声学流压缩为高密度连续表征。

### 本章配套习题题干（E04-01 ～ E04-06）

> 下列 6 道分阶练习覆盖本章三层门控的核心数学推导、算力内存账本与工程合规边界，配套零 GPU 参考内核见 [`codes/kernels/g07_vad_schmitt_fsm.py`](../codes/kernels/g07_vad_schmitt_fsm.py) 与 [`codes/kernels/g27_vap_turn_projection.py`](../codes/kernels/g27_vap_turn_projection.py)。

- <a id="q-e04-01"></a>**E04-01（★☆☆ · DFSMN 感受野与片上 SRAM 精确算账）**：某嵌入式 KWS 采用 8 层 DFSMN（帧移 $H = 10\ \mathrm{ms}$，低秩记忆维度 $d_p = 48$），前 4 层设 $N_1 = 6, s_1 = 1, N_2 = 1, s_2 = 1$，后 4 层设 $N_1 = 6, s_1 = 2, N_2 = 0, s_2 = 1$。请依据式 `(4-3)` 精确计算整网的左侧历史感受野（帧数与毫秒）、右侧算法前瞻延迟（毫秒）与总感受野；并核算 INT8 量化流式推理时全部 8 层历史投影缓存所需的精确片上 SRAM 字节数（`KiB`）。
- <a id="q-e04-02"></a>**E04-02（★★☆ · `TCSConv` 与 BCResNet 乘法压缩比对照手算）**：① 对 $C_{\mathrm{in}} = 96, C_{\mathrm{out}} = 96, K = 17, T = 100$ 的 1D 卷积层，依据式 `(4-4)` 计算标准 1D 卷积与 `TCSConv` 各自的参数量、MACs 及精确压缩比；② 对 $C = 40, F = 32, T = 50, k_f = k_t = 3$ 的 2D 声学特征图，依据式 `(4-5)` 计算标准 $3\times 3$ 2D 深度卷积与 BCResNet 广播残差块（$f_2 + f_1$）的深度卷积 MACs 及总加速比，并说明为何 BCResNet 比纯 1D 卷积更能抵抗男低音与儿童高音之间的共振峰频移。
- <a id="q-e04-03"></a>**E04-03（★★☆ · 24 小时误唤醒核算、几何平均防误触与 Pre-roll 容量）**：某四字唤醒词 KWS 帧率 `100 Hz`，① 要求 `FA/24h <= 1.2`，求等效 `FA/h` 上限；② 若四音节滑窗峰值分别为 `[0.98, 0.96, 0.95, 0.02]`，对比算术平均与式 `(4-6)` 几何平均得分，解释为何尾音节缺失时几何平均能拦截近音误唤醒；③ 在 `16 kHz / 16-bit` 双声道采集下，按式 `(4-7)` 计算支持 `0.5 s` Pre-roll、`1.2 s` 唤醒词与 `0.2 s` 检测滞后的静态环形缓冲总大小（`KiB`）。
- <a id="q-e04-04"></a>**E04-04（★★☆ · 施密特四态滞回 10 帧走查与单阈值碎片化对照）**：使用本章 10 帧序列 `p = [0.08, 0.84, 0.11, 0.62, 0.79, 0.41, 0.18, 0.71, 0.12, 0.09]`，分别手算四态滞回模式（$\theta_{\mathrm{on}}=0.50, \theta_{\mathrm{off}}=0.35, N_{\mathrm{sp}}=2, N_{\mathrm{sil}}=2, N_{\mathrm{pad}}=1$）与单阈值模式（$\theta_{\mathrm{on}}=\theta_{\mathrm{off}}=0.50, N_{\mathrm{sp}}=1, N_{\mathrm{sil}}=1, N_{\mathrm{pad}}=0$）的输出区间，再调用 `codes/kernels/g07_vad_schmitt_fsm.schmitt_vad_fsm` 验证结果完全一致；若把第 2 帧从 `0.11` 改为 `0.55`，讨论状态机是否会将键盘双连击误判为语音，并给出前端声学补救方案。
- <a id="q-e04-05"></a>**E04-05（★★☆ · 双轨 16 态边际化与短附和保流手算）**：参照式 `(4-12)` 与 `g27_vap_turn_projection.py` 的 4 bit（16 态）缩微定义（VAP 完整双轨体系详见第 36 章，当前说话人 A 占高 2 bit，B 占低 2 bit，远窗为 $w_1$），设某对话瞬间非零状态为 `A(1,1)|B(1,0) -> 0.55`（B 近窗短附和“嗯”）、`A(1,1)|B(0,0) -> 0.15`、`A(0,0)|B(1,1) -> 0.10`、`A(1,1)|B(1,1) -> 0.20`（远窗持续双讲重叠）。请手工划分各状态所属集合并精确计算 $P_{\mathrm{shift}}$、$P_{\mathrm{hold}}$ 与 $P_{\mathrm{backchannel,hold}}$，说明为何系统在此刻不宜触发打断。
- <a id="q-e04-06"></a>**E04-06（★★★ · 空可行域破局与多级门控合规选型设计）**：某车载全模态语音助手要求端到端响应 $B_{\mathrm{e2e}} \le 550\ \mathrm{ms}$，下游固定耗时 $D_{\mathrm{sys}} = 380\ \mathrm{ms}$，同时需保护车内乘客最长 `500 ms` 的句中思考停顿并屏蔽车载音响播放的流行歌曲人声。① 用式 `(4-11)` 证明纯声学 VAD 存在空可行域；② 依据式 `(4-13)` 设计动态挂起参数（$T_{\min}, T_{\max}, \gamma, w_{\mathrm{ac}}$），并分别核算 $p_{\mathrm{eou}} = 0.94$ 与 $p_{\mathrm{eou}} = 0.15$ 时的实际门控等待；③ 从 Silero VAD、FireRedVAD、TEN-VAD 与 WebRTC GMM 中做出商用合规选型并明确说明为何排除或隔离不合规选项。

---

## 延伸阅读（原始资料）

1. **端侧关键词唤醒（KWS）四代主干与开放词汇个性化**：Zhang, S. et al. (2018), *Deep-FSMN for Large Vocabulary Continuous Speech Recognition* ([arXiv:1803.05030](https://arxiv.org/abs/1803.05030)); Majumdar, S. & Ginsburg, B. (2020), *MatchboxNet: 1D Time-Channel Separable Convolutional Neural Network Architecture for Speech Commands Recognition* ([arXiv:2004.08531](https://arxiv.org/abs/2004.08531)); Kim, B. et al. (2021), *Broadcasted Residual Learning for Efficient Keyword Spotting (BC-ResNet)* ([arXiv:2106.04140](https://arxiv.org/abs/2106.04140)); Wang, J. et al. (2022), *WeKws: A production first small-footprint end-to-end Keyword Spotting Toolkit* ([arXiv:2210.16743](https://arxiv.org/abs/2210.16743)); *PCOV-KWS: Multi-task Learning for Personalized Customizable Open Vocabulary Keyword Spotting* ([arXiv:2603.18023](https://arxiv.org/abs/2603.18023)); Hu, M.-H. et al. (2026), *Personalized Keyword Spotting for User-Defined Keywords Leveraging Text-Independent Speaker Verification (ZP-KWS)* ([arXiv:2606.20106](https://arxiv.org/abs/2606.20106)); openWakeWord 官方开源仓库。
2. **工业因果声学 VAD 与噪声窗长评测**：Jia, F. et al. (2020), *MarbleNet: Deep 1D Time-Channel Separable Convolutional Neural Network for Voice Activity Detection* ([arXiv:2010.13886](https://arxiv.org/abs/2010.13886)); Xu, K. et al. (2026), *FireRedASR2S: A State-of-the-Art Industrial-Grade All-in-One Automatic Speech Recognition System*（含 FireRedVAD / mVAD，[arXiv:2603.10420](https://arxiv.org/abs/2603.10420)）; Kumar, A. et al. (2026), *Window Size Matters: Benchmarking Voice Activity Detectors in Noise* ([arXiv:2610.14607](https://arxiv.org/abs/2610.14607)); WebRTC VAD 源码规范、Silero VAD、TEN-VAD（注意 `L08` Non-OSI 许可边界）与 FunASR FSMN-VAD 官方仓库。
3. **话轮预测、联合 EOU 与免转写语义 sVAD 前沿**：Ekstedt, E. & Skantze, G. (2020), *TurnGPT: a Transformer-based Language Model for Predicting Turn-taking in Spoken Dialog* ([arXiv:2010.10874](https://arxiv.org/abs/2010.10874)); Ekstedt, E. & Skantze, G. (2022), *Voice Activity Projection: Self-supervised Learning of Turn-taking Events* ([arXiv:2205.09812](https://arxiv.org/abs/2205.09812)); Lin, G.-T. et al. (2025), *Full-Duplex-Bench: A Benchmark to Evaluate Full-duplex Spoken Dialogue Models on Turn-taking Capabilities* ([arXiv:2503.04721](https://arxiv.org/abs/2503.04721)); Chen, J. et al. (2025), *FireRedChat: A Pluggable, Full-Duplex Voice Interaction System with Cascaded and Semi-Cascaded Implementations* ([arXiv:2509.06502](https://arxiv.org/abs/2509.06502)); Wu, W. et al. (2025), *Phoenix-VAD: Streaming Semantic Endpoint Detection for Full-Duplex Speech Interaction* ([arXiv:2509.20410](https://arxiv.org/abs/2509.20410)); Li, G. et al. (2025), *Easy Turn: Integrating Acoustic and Linguistic Modalities for Robust Turn-Taking in Full-Duplex Spoken Dialogue Systems* ([arXiv:2509.23938](https://arxiv.org/abs/2509.23938)); Tsoi, T. et al. (2026), *Next-Turn: Duration-Aware Streaming Endpoint Detection via Time-to-Next-Speech-Onset Prediction* ([arXiv:2606.18094](https://arxiv.org/abs/2606.18094)); Lin, Z. et al. (2026), *TurnFSM for Full-Duplex Dialogue System: Internalizing State-Machine Logic for Streaming Semantic Voice Activity Detection and Utterance-Level Rejection* ([arXiv:2609.04240](https://arxiv.org/abs/2609.04240)); Mathur, P. et al. (2026), *FD-VAD: Semantic Endpoint Detection for Streaming Full-Duplex Speech* ([arXiv:2609.35791](https://arxiv.org/abs/2609.35791)); NVIDIA Parakeet-Realtime-EOU-120m、Pipecat Smart-Turn v3 与 LiveKit Turn Detector 官方文档与仓库。
