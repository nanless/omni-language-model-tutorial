# 独立纯题解 · 第 21 章 · 实时语音智能体架构、生产边界与系统选型

🌐 **简体中文** ｜ [English](../exercises_en/ex21_voice-agents-frameworks-edge-cases.md)

> 本册为 [第 21 章 · 实时语音智能体架构、生产边界与系统选型](../chapters/21_voice-agents-frameworks-edge-cases.md) 独立纯题解，收录全部 **12** 道零 GPU 练习（`E21-01`～`E21-12`），与章尾 [`q-e21-01`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-01)～[`q-e21-08`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-08) 思考题逐项对照（独立思考题与参数临界解另见文末补充点拨）。配套核：[`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py)、[`g29_xgrammar_fsm_mask.py`](../codes/kernels/g29_xgrammar_fsm_mask.py)、[`vol3_v3_exercises.py`](../codes/kernels/exercises/vol3_v3_exercises.py)。

| 题号 | 难度与题型 | CLI 复现 ID | 正文思考题 | 核心考点 |
|---|---|---|---|---|
| [`E21-01`](#e21-01) | T2 · 仿真 | `E10-08` | — | Chromium Bug 687574 回声与 NLMS 瞬态 |
| [`E21-02`](#e21-02) | T3 · 纸笔手算 | `E10-09` | [`q-e21-06`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-06) | 超实时幻影上下文与打断回滚（含填空） |
| [`E21-03`](#e21-03) | T3 · 仿真 | `E10-10` | [`q-e21-05`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-05) | 异步非阻塞工具三策略与超时垫话 |
| [`E21-04`](#e21-04) | T4 · 纸笔手算 | `E10-11` | [`q-e21-04`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-04) | Gander 三原语与 `TaskLedger` 代际围栏 |
| [`E21-05`](#e21-05) | T1 · 纸笔手算 | `E10-12` | — | 级联单分钟成本与高频打断 TTS 税 |
| [`E21-06`](#e21-06) | T3 · 算账 | `E10-13` | [`q-e21-07`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-07) | S2S 二次方计费、缓存失效与双层分计 |
| [`E21-07`](#e21-07) | T3 · 算账+仿真 | `E10-14` | [`q-e21-07`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-07) | 无缓存复利膨胀、滑窗压缩与视频税 |
| [`E21-08`](#e21-08) | T3 · 纸笔手算 | `E10-15` | [`q-e21-07`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-07) | 自建 H100 带宽天花板与回本曲线 |
| [`E21-09`](#e21-09) | T4 · 手算+仿真 | `E10-16` | [`q-e21-02`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-02) | `<100 ms` 持久化记忆投机预取模型 |
| [`E21-10`](#e21-10) | T4 · 手算+仿真 | `E10-17` | [`q-e21-08`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-08) | 4 层语音 QA 覆盖率与混淆矩阵 |
| [`E21-11`](#e21-11) | T3 · v3 内核 | `V3-E21-11` | [`q-e21-03`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-03) | `G29` `xgrammar` 双集合受限 JSON |
| [`E21-12`](#e21-12) | T4 · v3 内核 | `V3-E21-12` | [`q-e21-06`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-06) | `G29` 6 队列 `epoch` 冲刷与 `played_ms` 截断 |

---

<a id="e21-01"></a>

### E21-01 · Chromium Bug 687574 回声自打断与 NLMS 收敛瞬态

**题型与难度**：`[T2 推导 · 零 GPU 仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-08 --trace`（对应 `§21.3.3`）。

在 `1.0 s` 远端播音、回声延迟 `24 ms`、增益 `0.40`、VAD 门限 `0.045` RMS 下，对比 `0 dB`（绕过 AEC3）与 `22 dB` AEC3 误打断率；并在 `4 kHz` 48 抽头信道上测算步长 `0.18` NLMS 首末 `250 ms` ERLE。

<details><summary>展开详解与实测数值验算</summary>

绕过系统 AEC3 参考时纯回声误打断率达 `53.19%`，恢复 `22 dB` AEC3 后降至 `0.0%`；NLMS 首 `250 ms` 冷启动仅 `8.94 dB`，末 `250 ms` 稳态收敛至 `29.11 dB`。

**易错点**：靠调高 VAD 门限掩盖浏览器 WebAudio AEC 旁路，会同时吞掉正常轻声用户语音。

</details>

<a id="e21-02"></a>

### E21-02 · 快于实时合成引发的幻影上下文与毫秒级打断回滚

**题型与难度**：`[T3 算账 · 纸笔手算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-09 --trace`（含填空 `E10-09`；对应 `§21.3.2`）。

`24` 词确认语共 `110` 非空字符（前 6 词 `34` 字符），匀速 `333.3 ms`/词，每 `4` 词打 Twilio `mark`，$\mathrm{RTF} = 0.15$。实播 `2,150.0 ms` 打断时，求总长、合成耗时、未播积压、50% 覆盖与 `mark` 留存词数及字符浪费比。

<details><summary>展开详解与实测数值验算</summary>

总长 `7,999.2 ms`，合成仅 `1,199.9 ms`，打断积压 `5,849.2 ms`。按 $\theta_{\mathrm{cov}} = 50\%$，第 6 词止于 `1,999.8 ms` 保留、第 7 词仅播 `45.1%` 裁除，留 `6` 词（不截断幻影占 `75.0%`）；按 `mark` 仅 `m0`（第 1～4 词）回执，保守留 `4` 词；字符浪费比 $(110-34)/34 = 223.53\%$。

**易错点**：后台摘要若抢在 `played_ms` 提交栅栏前落盘，会把未播确认码永久写入记忆。

</details>

<a id="e21-03"></a>

### E21-03 · 异步非阻塞工具调度的三策略状态机与超时垫话

**题型与难度**：`[T3 算账 · 零 GPU 仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-10 --trace`（对应 `§21.2.2`）。

播报期（句末 `3,000 ms`）并行启四任务：`c_crm`（0 ms 启、`SILENT`、450 ms 返）、`c_flight`（100 ms、`WHEN_IDLE`、900 ms 返）、`c_fraud`（200 ms、`INTERRUPT`、1,100 ms 返）与 `c_slow`（1,200 ms、`WHEN_IDLE`、超时 `1,500 ms`），追踪 `2,800 ms` 与 `3,000 ms` 动作。

<details><summary>展开详解与实测数值验算</summary>

`450 ms` `c_crm` 静默吸收；`900 ms` `c_flight` 排队待 `3,000 ms` 句末冲刷播报；`1,100 ms` `c_fraud` 立即抢播；`2,800 ms` 唯有 `c_slow`（耗时 `1,600 >= 1,500 ms`）触发超时垫话。

**易错点**：把普通查询工具错配为 `INTERRUPT`，会频繁打断关键信息播报。

</details>

<a id="e21-04"></a>

### E21-04 · Gander 小脑-大脑三原语与 TaskLedger 代际围栏

**题型与难度**：`[T4 进阶 · 纸笔手算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-11 --trace`（对应 `§21.1.4`、[`q-e21-04`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-04)）。

主任务 `flight_search`（$g = 1$）依次执行 `task_send(fork)` 与 `task_send(main)`，按式 `(S21-1)` 裁决 $r = 1$ 与 $r = 2$ 回包，并统计 `10` 秒小脑轨迹（`listen:0, speak:8, speak:4, listen:0, interrupt:0, speak:12, listen:0, speak:6, listen:0, speak:9`）的计数与总文本 token：

$$
\mathcal{A}(r, b_{\mathrm{fork}}, g) = \mathbb{I}\!\big[(b_{\mathrm{fork}} = 1) \lor (r = g)\big] \tag{S21-1}
$$

式中 $r$ 为回调代际，$g$ 为主任务最新代际，$b_{\mathrm{fork}} \in \{0,1\}$ 标记只读旁路，$\mathcal{A} = 1$ 放行。

<details><summary>展开详解与实测数值验算</summary>

`fork` 保持 $g = 1$，`main` 推升 $g = 2$；故迟到 $r = 1$ 被拦截（`stale_generation_fenced`），$r = 2$ 放行。10 拍含 `listen` 4 次、`speak` 5 次、`interrupt` 1 次，总文本 `39` token，`speak` 均 `7.8` token，旁路工具 `1` 次（对照 [`q-e21-04`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-04)：主任务 `cancelled` 不拦截已派生只读 `fork`）。

**易错点**：代际围栏拦不住已落库的资金写操作，须叠加幂等键、`500 ms` 宽限窗与 SAGA 补偿。

</details>

<a id="e21-05"></a>

### E21-05 · 级联 Voice Agent 单分钟成本拆解与高频打断 TTS 税

**题型与难度**：`[T1 热身 · 纸笔手算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-12 --trace`（对应 `§21.4.2`）。

`5` 分钟 `10` 轮基准（提示 `1,000`、增量 `100`、输出 `50` token/轮，发声 `40%`、`850 chars/min`），核算经济 WebRTC 档（`20%` 浪费）与标准 PSTN 档（`20% / 35%` 浪费）分钟成本。

<details><summary>展开详解与实测数值验算</summary>

经济 WebRTC 档 `0.0188 USD/min`（TTS 占 `64.9%`，LLM 仅 `1.62%`）；标准 PSTN 档 `20%` 浪费为 `0.0357 USD/min`（TTS `45.7%`，LLM `1.00%`），`35%` 高打断涨至 `0.0377 USD/min`。

**易错点**：过度优化仅占 `1%` 的 LLM 费用，却忽视占一半成本且随打断放大的 TTS 预合成税。

</details>

<a id="e21-06"></a>

### E21-06 · 原生 S2S 二次方上下文计费、缓存失效暴涨与双层分计模型对比

**题型与难度**：`[T3 算账 · 纸笔与复核]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-13 --trace`（对应 `§21.4.2`、[`q-e21-07`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-07)）。

在 `5` 分钟通话（音频入 `1,200`、出 `2,400`，单价 `32 / 0.40 / 64 USD/1M`）上核算 10 轮命中/失效、25 轮切碎失效、`mini` 命中与双层按秒分计（及 10 分钟 20 轮对照）。前缀累计重放量为：

$$
N_{\mathrm{hist}}(K) = \frac{K(K - 1)}{2}\,\Delta N_{\mathrm{turn}} \tag{S21-2}
$$

式中 $K$ 为对话轮数，$\Delta N_{\mathrm{turn}}$ 为每轮新增上下文 token 数，$N_{\mathrm{hist}}(K)$ 为重送前缀总 token。

<details><summary>展开详解与实测数值验算</summary>

10 轮重送 `16,200` token：命中 `0.0431 USD/min`，失效飙至 `0.1520 USD/min`（`3.52×`）；25 轮失效重送 `43,200` token 冲上 `0.3368 USD/min`（`7.81×`）。`mini` 命中 `0.0134 USD/min`；按秒双层纯音频全栈 `0.0580 USD/min`；20 轮对照无缓存 `0.0540` vs 双层缓存 `0.0563` / 未缓存 `0.0755 USD/min`。

**易错点**：把动态秒级时间戳放在系统前缀开头，导致每轮前缀哈希必碎、成本暴涨三倍以上。

</details>

<a id="e21-07"></a>

### E21-07 · 无缓存 S2S 复利膨胀、滑窗压缩节流与视频附加税

**题型与难度**：`[T3 算账 · 算账与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-14 --trace`（对应 `§21.4.2`）。

在无缓存基线（音频 `3/12`、文本 `0.75/4.50 USD/1M`，每轮 `30 s` 新增 `750` 音频入、`300` 音频出、`80` 文本出）下核算 10/40 轮成本、`25,000→8,000` 滑窗节流及 `1 FPS` 视频税。

<details><summary>展开详解与实测数值验算</summary>

未压缩单分钟闭式为 `0.01392 + 0.00315(K - 1)` USD：10 轮 `0.0423 USD/min`（紧窗 `0.02904`），40 轮飙至 `0.1368 USD/min`；滑窗压缩压回 `0.0930 USD/min`（省 `31.98%`）；`1 FPS` 视频附加税 `+0.0231 USD/min`。

**易错点**：用 3 分钟短演示单价线性外推 20 分钟长客服账单，忽视无缓存复利爬坡。

</details>

<a id="e21-08"></a>

### E21-08 · 自建 H100 HBM 带宽天花板与月通话量盈亏平衡曲线

**题型与难度**：`[T3 算账 · 纸笔手算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-15 --trace`（对应 `§21.4.2`、[`q-e21-07`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-07)）。

H100 租金 `3.50 USD/hr`、有效带宽 `3.35 TB/s × 65%`、昼夜利用率 `35%`、双卡 HA 底费 `5,110` 加运维 `15,000 USD/mo`。核算 `14.7 GB` FP16 读权重耗时、FP16（4.5 路）vs FP8（42 路）纯算力单价及三档回本月量 $M^*$：

$$
M^* = \frac{F_{\mathrm{ops}} + F_{\mathrm{HA}}}{c_{\mathrm{API}} - c_{\mathrm{var}}} \tag{S21-3}
$$

式中 $F_{\mathrm{ops}}, F_{\mathrm{HA}}$ 为固定运维与双卡保底月费，$c_{\mathrm{API}}, c_{\mathrm{var}}$ 为云 API 与自建变动分钟单价；当 $c_{\mathrm{API}} \le c_{\mathrm{var}}$ 时 $M^* = +\infty$。

<details><summary>展开详解与实测数值验算</summary>

单步读权重 `6.75 ms`；FP16 纯算力 `0.0370 USD/min`（高于 `0.035/0.020` 档落入恒亏区），FP8 降至 `0.0040 USD/min`；5 万分/月双卡底价 `0.1022 USD/min`。主口径对标 `0.060 / 0.035 / 0.020 USD/min` 的回本月量依次为 `346,915 / 609,981 / 1,119,197 min/mo`。

**易错点**：按 `100%` 满载和单卡无冗余估价，忽略 `35%` 潮汐利用率与双卡高可用底费。

</details>

<a id="e21-09"></a>

### E21-09 · `<100 ms` 持久化记忆与部分 STT 投机预取命中率模型

**题型与难度**：`[T4 进阶 · 手算与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-16 --trace`（对应 `§21.5`）。

图检索中位 `155.0 ms`（$\sigma_{\ln} = 0.25$），提前 `450 ms` 投机预取，命中读内存 `1.0 ms`。核算 `50%` 与 `85%` 命中率的定时长近似、对数正态期望及 4,000 轮仿真。

<details><summary>展开详解与实测数值验算</summary>

定时长近似：`50%` 为 `78.0 ms`，`85%` 为 `24.1 ms`；对数正态精确期望 `80.46 ms`（达标 `51.99%`）与 `24.84 ms`（`85.60%`）；4,000 轮仿真 `85%` 档 `P50 = 1.0 ms`、均值 `24.2 ms`、达标率 `85.95%`。

**易错点**：等到用户说完才同步查库，把 `155+ ms` 阻塞硬生生压到首音关键路径。

</details>

<a id="e21-10"></a>

### E21-10 · 4 层语音 QA 金字塔覆盖率与回馈词/打断混淆矩阵

**题型与难度**：`[T4 进阶 · 手算与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-17 --trace`（对应 `§21.5`）。

核算 4 层 QA 阶梯覆盖率，并在附和 $\mathcal{N}(0.32, 0.14^2)$ 与真打断 $\mathcal{N}(0.76, 0.12^2)$ 各 200 样本上对比门限 `0.35 / 0.55 / 0.80`。

<details><summary>展开详解与实测数值验算</summary>

4 层覆盖依次 `25.0% → 50.0% → 75.0% → 100.0%`。阈值 `0.35` 附和误停 `45.0%`，`0.80` 打断漏检 `60.0%`，均衡阈值 `0.55` 达成误停 `5.0%` 与真打断召回 `96.5%`。

**易错点**：仅靠 L1 纯文本单测发版，漏掉客户端缓冲盲区与外放回声两类物理故障。

</details>

<a id="e21-11"></a>

### E21-11 · xgrammar CI/CD 双集合 FSM 位掩码受限 JSON 生成

**题型与难度**：`[T3 实验 · v3 内核核验]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run V3-E21-11 --trace`（`g29_xgrammar_fsm_mask.py`；对应 `§21.2.1`、[`q-e21-03`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-03)）。

在 `+15.0` 对抗偏置下运行 `g29` 执行 `8` 轮受限 JSON 解码，核验语法合法率与在线上下文相关（CD）校验占比：

$$
\tilde{\ell}_v = \begin{cases} \ell_v, & v \in \mathcal{V}_{\mathrm{CI}}(s) \cup \mathcal{V}_{\mathrm{CD}}(s, \mathcal{H}) \\ -\infty, & \text{otherwise} \end{cases} \tag{S21-4}
$$

式中 $\ell_v$ 为原始 logit，$\mathcal{V}_{\mathrm{CI}}(s)$ 为离线状态位图，$\mathcal{V}_{\mathrm{CD}}(s, \mathcal{H})$ 为依赖已生键集 $\mathcal{H}$ 的在线校验集。

<details><summary>展开详解与实测数值验算</summary>

`EXPECT_COLON` 等状态靠离线 CI 位图零开销锁死，`EXPECT_KEY` 与 `AFTER_VAL` 走在线 CD 检定（`min_fields = 5` 越界则抛 `ValueError` 防死锁）。实跑 `8/8` 合法（`valid_rate = 1.0`），在线 CD 校验平均仅占 `0.051339`（`5.13% < 10%`）。

**易错点**：首轮请求现场编译复杂 Schema FSM 会带来 `80～200 ms` 尖刺，必须在启动期预编译缓存。

</details>

<a id="e21-12"></a>

### E21-12 · Voice Agent 6 队列 epoch 冲刷与 played_ms 上下文截断

**题型与难度**：`[T4 进阶 · v3 内核核验]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run V3-E21-12 --trace`（`g29_xgrammar_fsm_mask.py`、`vol3_v3_exercises.py`；对应 `§21.3.1`、[`q-e21-06`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-06)）。

模拟 6 队列（`q_asr / q_llm / q_tool / q_tts / q_vocoder / q_playout`）在 `active_epoch = 2` 时的无锁过滤，并运行 `g29` 5 词时间轴在 `played_ms = 520 ms, theta_cov = 0.5` 及 [`q-e21-06`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-06) 临界工况 `played_ms = 770 ms, theta_cov = 0.5` 下的截断核验。

<details><summary>展开详解与实测数值验算</summary>

统一携带 `epoch_id` 避免逐队加锁竞态与僵尸尾帧回流；6 队列中唯一不可在打断瞬间静默清空的是 **`q_tool`** 中的已发不可逆写事务，须保留句柄并走幂等键与 SAGA 补偿。实跑清除全部 `9` 个过期 `gen = 1` 包（丢弃率 `100.0%`，泄漏 `0`），保留全部 `6` 个 `gen = 2` 包。

在 `g29` 5 词时间轴上：`520 ms` 截断精确保留 `["Sure", "turning", "down"]`，裁除 `["bedroom", "lights"]`；对照 [`q-e21-06`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-06) 的 **`played_ms = 770 ms, theta_cov = 0.5`**，词 `"bedroom"` 区间为 `[620, 920] ms`，覆盖率 $(770 - 620) / 300 = \mathbf{0.50} \ge 0.5$ 恰好过线，故保留 4 词 **`["Sure", "turning", "down", "bedroom"]`**，仅裁除 **`["lights"]`**。

**易错点**：仅清空前端播放队列而不递增全链路 `epoch_id`，后端在飞尾帧仍会涌回扬声器。

</details>

---

## 正文章尾思考题补充点拨

- **[`q-e21-01`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-01)（6 跳红绿灯撞尾率与正协方差偏移）**：每跳独立 `P95`（$\alpha = 0.05$）按式 `(21-1)` 算得至少一跳撞尾率为 $1 - 0.95^6 \approx \mathbf{26.49\%}$。若两跳共享网关产生正协方差，长尾拥塞倾向同时发生，会略微降低“至少一跳撞尾”的分散概率，但因两跳延迟同向叠加，端到端总方差与 `P99` 极端尖刺会明显放大。
- **[`q-e21-02`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-02)（投机预生成边界核算）**：代入式 `(21-3)`（$L_{\mathrm{TTFT}} = 220\ \mathrm{ms}, T_{\mathrm{lead}} = 180\ \mathrm{ms}, r_{\mathrm{spec}} = 0.70$），单次可隐藏上限为 `180 ms`；$p_{\mathrm{res}} = 0.10$ 时净省 **`162.0 ms`**、算力倍率 **`1.07×`**，$p_{\mathrm{res}} = 0.40$ 时净省 **`108.0 ms`**、算力倍率 **`1.28×`**。投机期 EOT 尚未终结，用户随时可能续说或改口，故不可在投机阶段触发数据库写库、短信或资金等不可逆副作用工具。
- **[`q-e21-05`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-05)（`500 ms` 宽限窗延迟增量与 SAGA 补偿表）**：当 $T_{\mathrm{filler}} = 320\ \mathrm{ms} < T_{\mathrm{grace}} = 500\ \mathrm{ms}$ 时，按式 `(21-8)` 用户感知额外等待为 $\max(0, 500 - 320) = \mathbf{180\ \mathrm{ms}}$。针对“已扣款未出票”半提交态，SAGA 状态转移应设计为：`IN_FLIGHT → PARTIAL_CHARGED`（锁订单互斥键、禁静默丢弃）→ `COMPENSATING`（按幂等键调用退款/冲正接口）→ `COMPENSATED`；若冲正重试耗尽则转 `MANUAL_RECONCILE` 告警人工对账。
- **[`q-e21-07`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-07)（多轮 $O(K^2)$ 缓存击穿倍率与自建恒亏条件）**：取 $p_{\mathrm{cac}} = 0.1 p_{\mathrm{in}}, K = 20, \delta_{\mathrm{in}} = \delta_{\mathrm{out}}$，代入式 `(21-14)` 得输入成本系数由 $\xi = 0$ 时的 $20 + 190 \times 2 \times 0.1 = 58$ 飙升至 $\xi = 1$ 时的 $20 + 380 = 400$，放大 **`6.90×`**（`400 / 58`）；由式 `(21-16)`，当单卡并发低到使变动单价满足 $c_{\mathrm{comp}} + c_{\mathrm{trans}} \ge c_{\mathrm{API}}$ 时分母非正，回本月量 $M^* = +\infty$ 落入恒亏区。
- **[`q-e21-08`](../chapters/21_voice-agents-frameworks-edge-cases.md#q-e21-08)（医疗随访外呼架构选型与三条验收红线）**：在 `§21.6` 四大方案中唯一推荐**方案 ② 私有化部署的半双工原生理解语音模型**（Thinker 加可插拔流式 TTS）：该场景无复杂资金写事务，方案 ② 既避开级联文本漏斗丢失老人虚弱焦虑语气，又无强耦合端到端语音税，且易于本地化合规部署。三条上线红线：① 音频与病历全链路本地化零出境与 HIPAA 审计加密；② 老年方言与慢语速防抢话验收（自适应 EOT 放宽停顿容忍、误截断率达标且零外放回声自打断）；③ 临床安全护栏与人工回退（用药与危急症状零幻觉承诺、高危词即刻转接医护）。
