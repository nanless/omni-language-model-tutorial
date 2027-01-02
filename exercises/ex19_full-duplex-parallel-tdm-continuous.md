# 独立纯题解 · 第 19 章 · 全双工对话架构（上）：并行双流、时分复用与无编解码连续双流

🌐 **简体中文** ｜ [English](../exercises_en/ex19_full-duplex-parallel-tdm-continuous.md)

> 本册为 [第 19 章 · 全双工对话架构（上）：并行双流、时分复用与无编解码连续双流](../chapters/37_full-duplex-parallel-dualstream-moshi.md) 独立纯题解，收录全部 **11** 道零 GPU 练习（`E19-01`～`E19-11`），与章尾 [`q-e19-01`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1)～[`q-e19-04`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1) 思考题无缝衔接。配套核：[`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py)、[`g28_moshi_dual_stream_step.py`](../codes/kernels/g28_moshi_dual_stream_step.py)、[`vol3_v3_exercises.py`](../codes/kernels/exercises/vol3_v3_exercises.py)。

| 题号 | 难度与题型 | CLI 复现 ID | 正文思考题 | 核心考点 |
|---|---|---|---|---|
| [`E19-01`](#e19-01) | T2 · 纸笔手算 | `E09-08` | — | 超实时合成幻影上下文与实播截断 |
| [`E19-02`](#e19-02) | T1 · 纸笔手算 | `E09-09` | — | L0～L2 全双工延迟地板账本 |
| [`E19-03`](#e19-03) | T3 · 手算+仿真 | `E09-10` | [`q-e19-01`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1) | Moshi 12.5 Hz 延迟偏移与链式分解 |
| [`E19-04`](#e19-04) | T4 · 仿真 | `E09-11` | — | PersonaPlex 永久 KV 钉住 vs FIFO |
| [`E19-05`](#e19-05) | T4 · 仿真 | `E09-12` | [`q-e19-04`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1) | PersonaPlex 440 Hz 哨兵频谱分离度 |
| [`E19-06`](#e19-06) | T3 · 纸笔手算 | `E09-13` | [`q-e19-02`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1) | MiniCPM-o 4.5 1 Hz TDM 与 KV 账本 |
| [`E19-07`](#e19-07) | T3 · 纸笔手算 | `E09-14` | [`q-e19-03`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1) | SyncLLM 同步前瞻与 WAN RTT 吸收界 |
| [`E19-08`](#e19-08) | T3 · 实验 | `E09-15` | — | Freeze-Omni 零梯度头与 VoiceChat 减冷场 |
| [`E19-09`](#e19-09) | T3 · 评测 | `E09-16` | — | Full-Duplex-Bench 指标与帕累托前沿 |
| [`E19-10`](#e19-10) | T3 · v3 内核 | `V3-E19-10` | [`q-e19-01`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1) | `G28` Moshi 17 路正交相加与 3 拍对齐 |
| [`E19-11`](#e19-11) | T4 · v3 预算 | `V3-E19-11` | — | 1 Hz TDM vs 12.5 Hz 双流打断响应 |

---

<a id="e19-01"></a>

### E19-01 · 快于实时合成的幻影上下文陷阱与实播截断回滚

**题型与难度**：`[T2 推导 · 纸笔手算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-08 --trace`。

流式 TTS 以 $\mathrm{RTF} = 0.15$ 合成 `18` 词、`8,000.0 ms` 播报，前 `5` 词止于 `1,980 ms`（`"Your flight to Chicago departs"`），第 `6` 词中点在 `2,090 ms`。用户于 $t_{\mathrm{barge}} = 2{,}000.0\ \mathrm{ms}$ 打断且清缓冲 $t_{\mathrm{flush}} = 80.0\ \mathrm{ms}$，按词中点已听判据求合成耗时、截断时刻、保留/裁除词数与防污染比例。

<details><summary>展开详解与实测数值验算</summary>

合成挂钟耗时 $8{,}000.0 \times 0.15 = 1{,}200.0\ \mathrm{ms}$（早于打断 `800 ms` 算完），实播截断时刻 $t_{\mathrm{end}} = 2{,}080.0\ \mathrm{ms}$。前 `5` 词保留，自第 `6` 词（`2,090 > 2,080`）起共 `13` 词裁除，实跑确认防污染比例 `72.22%`（`0.7222`）。

**易错点**：按服务端发完最后音帧的时刻记录历史，忽略播放器队列中尚有数秒未播内容。

</details>

<a id="e19-02"></a>

### E19-02 · L0～L3 全双工架构的端到端延迟地板账本

**题型与难度**：`[T1 热身 · 纸笔手算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-09 --trace`。

逐项求和对比：典型 L0（`20+35+180+140+180+60+120+50`）、投机 L0（`20+25+90+60+95+30+65+40`）、L1 边车（`80+120+110+60`）与 L2 `Moshi`（`12.5 Hz`, $\Delta_a = 1$，外加 `40.0 ms` 开销），并求 L2 相对典型 L0 的预算加速比。

<details><summary>展开详解与实测数值验算</summary>

实跑汇总：典型 L0 `785.0 ms`、投机 L0 `425.0 ms`、L1 边车 `370.0 ms`、L2 `Moshi` 理论 `160.0 ms` / 工程预算 `200.0 ms`；预算加速比 $785.0 / 200.0 = 3.925\times$（CLI 报 `3.92×`）。

**易错点**：拿 `Moshi` 理论地板 `160 ms` 直接对比包含网络与推理开销的 L0 实测值，造成跨口径失真。

</details>

<a id="e19-03"></a>

### E19-03 · Moshi 12.5 Hz 双流 RQ-Transformer 偏移延迟与链式分解

**题型与难度**：`[T3 实验 · 手算与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-10 --trace`（对应 `§19.1.2`、[`q-e19-01`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1)）。

对 `Moshi`（$f_r = 12.5\ \mathrm{Hz}, Q = 8, V = 2{,}048$）核算 $\Delta_a \in \{1, 2\}$ 的理论延迟、单路码率与总流数，并核验单拍链式分解残差：

$$
T_{\mathrm{algo}} = \frac{1 + \Delta_a}{f_r}, \qquad \log P(\mathbf{y}_t \mid \mathbf{h}_t) = \log P(w_t \mid \mathbf{h}_t) + \sum_{q=1}^{Q} \log P(a_{t,q} \mid \mathbf{h}_t, w_t, a_{t,<q}) \tag{S19-1}
$$

式中 $f_r$ 为同步帧率，$\Delta_a$ 为声学滞后拍数，$\mathbf{h}_t$ 为主干隐状态，$w_t$ 为内心独白 token，$a_{t,q}$ 为第 $q$ 层声学码字。

<details><summary>展开详解与实测数值验算</summary>

$\Delta_a = 1 \Rightarrow 160.0\ \mathrm{ms}$，$\Delta_a = 2 \Rightarrow 240.0\ \mathrm{ms}$；单路码率 `1.1 kbps`（`1,100 bps`），总流数 $1 + 2Q = 17$ 路（如 [`q-e19-01`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1) 扩至 $Q=12$ 则总流 `25` 路，注意力面积省 $625\times$ 而首帧地板不变）。实跑文本对数概率 `-5.86064941` 加 8 码本和 `-21.88616320` 等于联合 `-27.74681261`，残差 `0.0`。

**易错点**：忘记首拍攒帧本身占 `1` 拍，把 $\Delta_a = 1$ 误算为 `80 ms`。

</details>

<a id="e19-04"></a>

### E19-04 · PersonaPlex 永久 KV 钉住对比 FIFO 滑窗淘汰

**题型与难度**：`[T4 进阶 · 零 GPU 仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-11 --trace`（对应 `§19.2.1`）。

设滑窗 $W = 64$、前缀 $S_p = 16$、$d_k = 32$（种子 `911`），对比 FIFO 滑窗与永久 KV 钉住在 $t \in \{24, 63, 80, 239\}$ 的提示注意力质量与人设余弦相似度。

<details><summary>展开详解与实测数值验算</summary>

窗内 $t = 24, 63$ 两者相同（注意力 `0.718616 / 0.302610`，余弦 `0.978935 / 0.870378`）；越窗后 FIFO 在 `t = 64..79` 逐槽逐出前缀，至 $t = 80, 239$ 注意力归 `0.0`、余弦崩至 `-0.121553 / 0.014141`；KV 钉住则稳保 `0.323659 / 0.271385` 与余弦 `0.865233 / 0.877110`。

**易错点**：前缀钉住过长会挤占滑窗工作记忆（如钉 `56` 槽则实时对话仅余 `8` 槽），长周期事实应外置存储。

</details>

<a id="e19-05"></a>

### E19-05 · PersonaPlex 440 Hz 纯正弦用户哨兵的频谱分离度

**题型与难度**：`[T4 进阶 · 零 GPU 仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-12 --trace`（对应 `§19.2.1`、[`q-e19-04`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1)）。

在 `16 kHz`、`0.32 s` 音频上对比 `440 Hz` 纯正弦哨兵、高斯底噪（$\sigma = 0.003$）与 `130 Hz` 谐波人声的窄带集中度 $C_{440}$、谱平坦度 $\mathrm{SF}$ 与误抢话概率，说明装填人设期间不可往用户轨填静音。

<details><summary>展开详解与实测数值验算</summary>

实跑结果：`440 Hz` 哨兵 $C_{440} = 0.999999, \mathrm{SF} = 0.0$，误抢话概率低至 `0.000611`；高斯底噪（静音代理）$C_{440} = 0.003730, \mathrm{SF} = 0.574560$，误抢话概率飙至 `0.845765`；`130 Hz` 谐波语音 $C_{440} = 0.000272, \mathrm{SF} = 0.033996$。双声道底座会把持续静音当作对方沉默交权，故须用单频哨兵占位。

**易错点**：把用户轨全零静音误当作“无信号占位”，上线后会导致开场分布漂移与乱抢话。

</details>

<a id="e19-06"></a>

### E19-06 · MiniCPM-o 4.5 Omni-Flow 1 Hz 主动 TDM token 与 KV 账本

**题型与难度**：`[T3 算账 · 纸笔手算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-13 --trace`（对应 `§19.3.2`、[`q-e19-02`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1)）。

每秒感知包 `64+10+2 = 76` token 加 `1` 门控 token；`SPEAK` 另加 `5` 文本 token 并异步产出 `25` FSQ token。核算 `[LISTEN, LISTEN, SPEAK, SPEAK, LISTEN, SPEAK]` 6 秒主干 KV、FSQ 及 `50%` 占空比每分钟增速。

<details><summary>展开详解与实测数值验算</summary>

`LISTEN` 占 `77`、`SPEAK` 占 `82` KV token，6 秒共 `477` KV token 与 `75` FSQ token；`50%` 占空比均值 `79.5 tok/s` = `4,770.0 token/min`。对照 [`q-e19-02`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1)，原始静听 `0.75` 压至 `0.50` 需解 $0.75\gamma_{\mathrm{lst}}/(0.75\gamma_{\mathrm{lst}}+0.25)=0.50$，解得 $\gamma_{\mathrm{lst}} = 1/3$。

**易错点**：把下游异步产出的 `25` 个 FSQ token 错算进主干 LLM 的 KV 增速。

</details>

<a id="e19-07"></a>

### E19-07 · SyncLLM 同步分块前瞻与广域网 RTT 无卡顿吸收界

**题型与难度**：`[T3 算账 · 纸笔手算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-14 --trace`（对应 `§19.4.2`、[`q-e19-03`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1)）。

取 $T_c = 200.0\ \mathrm{ms}, T_{\mathrm{infer}} = 45.0\ \mathrm{ms}$，按存粮方程核算 $L_a \in \{1, 2\}$ 的 $\mathrm{RTT}_{\max}$ 及 `420.0 ms` 跨洋 RTT 下的欠载时长：

$$
L_a \cdot T_c \ge \frac{\mathrm{RTT}}{2} + T_{\mathrm{infer}} \implies \mathrm{RTT}_{\max}(L_a) = 2\,(L_a T_c - T_{\mathrm{infer}}) \tag{S19-2}
$$

式中 $L_a$ 为前瞻块数，$T_c$ 为块长，$T_{\mathrm{infer}}$ 为服务端单块推理耗时，$\mathrm{RTT}_{\max}$ 为零欠载最大往返时延。

<details><summary>展开详解与实测数值验算</summary>

$L_a = 1$ 时 $\mathrm{RTT}_{\max} = 310.0\ \mathrm{ms}$，`420 ms` RTT 产生 `55.0 ms` 欠载；$L_a = 2$ 时 $\mathrm{RTT}_{\max} = 710.0\ \mathrm{ms}$，欠载归 `0.0 ms`。同理 [`q-e19-03`](../chapters/37_full-duplex-parallel-dualstream-moshi.md#sec-37-1) 在 `540 ms` RTT、$T_c = 160\ \mathrm{ms}, T_{\mathrm{infer}} = 40\ \mathrm{ms}$ 下最小整数解为 $L_a = 2$，打断惯性 `320 ms`。

**易错点**：公式里漏掉 RTT 除以 `2`，会把前瞻块数需求算偏一倍。

</details>

<a id="e19-08"></a>

### E19-08 · Freeze-Omni L1 零主干梯度状态头与 VoiceChat 并行工具减冷场

**题型与难度**：`[T3 实验 · 手算与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-15 --trace`（衔接 `§20.1.1`）。

核验 `Freeze-Omni` 三态分类输出及语言主干梯度范数；再对 $T_{\mathrm{tool}} = 1{,}400.0\ \mathrm{ms}, T_{\mathrm{TTFP}} = 180.0\ \mathrm{ms}, T_{\mathrm{hold}} = 1{,}100.0\ \mathrm{ms}$ 对比串行与并行垫话冷场。

<details><summary>展开详解与实测数值验算</summary>

实跑确认：`Freeze-Omni` 准确输出 `CONTINUE_LISTEN / START_SPEAK / STOP_SPEAK_BARGEIN`，主干梯度范数严格 `0.0`（零语音税）；串行冷场 `1,580.0 ms`，并行垫话压至 `480.0 ms`，冷场削减 `69.62%`。

**易错点**：并行垫话只掩盖主观冷场、不缩短后端查库耗时，回调仍须做代际校验防改口串台。

</details>

<a id="e19-09"></a>

### E19-09 · Full-Duplex-Bench 指标核算与旗舰模型帕累托前沿审计

**题型与难度**：`[T3 实验 · 评测审计]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-16 --trace`。

对 `10` 轮记录（停顿抢话 `2/10`、附和抢话 `1/10`、直方图 $P/Q$、平滑 `9/10 @ 0.2022 s`、打断 `10/10 @ 0.37 s`、v1.5 续说 `9/10`）核算全双工指标，并提取 `(Pause TOR, 平滑延迟)` 帕累托前沿。

<details><summary>展开详解与实测数值验算</summary>

实跑指标：`Pause TOR = 0.20`、`BC TOR = 0.10`、`BC JSD = 0.0029`（同分布精确 `0.0`）、`Smooth TOR = 0.90`（`0.2022 s`）、`Interrupt TOR = 1.00`（`0.3700 s`）、续说率 `90.0%`。非支配前沿由 `PersonaPlex-7B` 与 `NemotronLabs-VoiceChat-11B` 共同构成。

**易错点**：单看 `Interrupt TOR = 1.00` 判优会掩盖过度敏感导致的 `Pause TOR` 与 `BC TOR` 失守。

</details>

<a id="e19-10"></a>

### E19-10 · Moshi 80 ms 17 路正交嵌入相加与 3 拍延迟对齐（160 ms）

**题型与难度**：`[T3 实验 · v3 内核核验]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run V3-E19-10 --trace`（`g28_moshi_dual_stream_step.py`；对应 `§19.1.2`–`§19.1.3`）。

运行 `g28` 核验 $Q = 4, \Delta_a = 1$ 首帧就绪时延、17 路正交子空间叠加跨流内积及跳过用户侧 Depth 省算力比例：

$$
\mathbf{e}_t = \sum_{s=1}^{17} \mathbf{U}_s \mathbf{v}_{t,s}, \qquad \mathbf{U}_a^\top \mathbf{U}_b = \mathbf{0}\quad (\forall a \ne b) \tag{S19-3}
$$

式中 $\mathbf{v}_{t,s}$ 为第 $s$ 路流第 $t$ 拍嵌入，$\mathbf{U}_s$ 为正交投影矩阵，$\mathbf{e}_t$ 为时间主干合成输入。

<details><summary>展开详解与实测数值验算</summary>

正交特征叠加令每 `80 ms` 仅占主干 `1` 步且跨流零串扰。实跑断言：首帧就绪 `160.0 ms`（往返精确可逆）、17 路跨流最大内积 `1.21 × 10^-15`（`< 10^-12`）；跳过用户侧 Depth 从 `16` 步降至 `8` 步，精确节省 `50.0%` 深度算力。

**易错点**：误以为跳过用户侧 Depth 步会让模型听不见用户；用户特征仍经主干横向输入，跳过的只是冗余预测步。

</details>

<a id="e19-11"></a>

### E19-11 · 1 Hz TDM 交替双工 vs 12.5 Hz 并行双流打断响应预算对比

**题型与难度**：`[T4 进阶 · v3 预算对比]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run V3-E19-11 --trace`（`vol3_v3_exercises.py`；对应 `§19.1`、`§19.3`）。

对比纯 `1 Hz` TDM（槽宽 `1,000.0 ms`）与 `12.5 Hz` 并行双流（`80.0 ms × 2` 拍：检出加冲刷）的平均打断等待、最坏打断等待及最坏场景加速比。

<details><summary>展开详解与实测数值验算</summary>

纯 `1 Hz` TDM 均匀到达均等 `500.0 ms`、最坏等待 `1,000.0 ms`；并行双流 `2` 拍响应仅需 `160.0 ms`，实跑最坏打断加速比精确为 $1{,}000.0 / 160.0 = 6.25\times$。这也是 `MiniCPM-o 4.5` 必须叠加秒内子片急停快路径的根因。

**易错点**：把 `1 Hz` 主节拍直接等同于实际停播延迟，忽略了独立声学/子片快路径的补偿作用。

</details>
