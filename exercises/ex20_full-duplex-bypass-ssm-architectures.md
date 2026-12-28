# 独立纯题解 · 第 20 章 · 全双工对话架构（下）：冻结旁路、状态空间与原生前沿突破

🌐 **简体中文** ｜ [English](../exercises_en/ex20_full-duplex-bypass-ssm-architectures.md)

> 本册为 [第 20 章 · 全双工对话架构（下）：冻结旁路、状态空间与原生前沿突破](../chapters/20_full-duplex-bypass-ssm-frontiers.md) 独立纯题解，收录全部 **11** 道零 GPU 练习（`E20-01`～`E20-11`），与章尾 [`q-e20-01`](../chapters/20_full-duplex-bypass-ssm-frontiers.md#q-e20-01)～[`q-e20-04`](../chapters/20_full-duplex-bypass-ssm-frontiers.md#q-e20-04) 思考题相互呼应（其中配置双异常与视听选型详答见文末补充点拨）。配套核：[`chapter11_experiments.py`](../codes/chapters/ch11/chapter11_experiments.py)、[`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py)、[`vol3_v3_exercises.py`](../codes/kernels/exercises/vol3_v3_exercises.py)。

| 题号 | 难度与题型 | CLI 复现 ID | 正文思考题 | 核心考点 |
|---|---|---|---|---|
| [`E20-01`](#e20-01) | T4 · 手算+仿真 | `E09-17` | — | 四态 CTMC 轮次风险率演化 |
| [`E20-02`](#e20-02) | T1 · 纸笔手算 | `E10-01` | — | 三大架构中位延迟拆解（含填空） |
| [`E20-03`](#e20-03) | T2 · 手算+仿真 | `E10-02` | — | V2V 右偏尾部放大与 SLA 达标率 |
| [`E20-04`](#e20-04) | T1 · 纸笔手算 | `E10-03` | — | 投机预生成与首分句切分收益 |
| [`E20-05`](#e20-05) | T2 · 仿真 | `E10-04` | — | WebRTC vs TCP HoL 丢包雪崩 |
| [`E20-06`](#e20-06) | T2 · 仿真 | `E10-05` | — | Opus 突发丢包零填充 vs 线性 PLC（含填空） |
| [`E20-07`](#e20-07) | T1 · 仿真 | `E10-06` | — | HFP/PSTN 3.4 kHz 擦音毁灭审计 |
| [`E20-08`](#e20-08) | T2 · 手算+仿真 | `E10-07` | — | G.711 $\mu$-law 压扩 vs 8-bit 线性 PCM |
| [`E20-09`](#e20-09) | T3 · v3 预算 | `V3-E20-09` | [`q-e20-01`](../chapters/20_full-duplex-bypass-ssm-frontiers.md#q-e20-01)、[`q-e20-02`](../chapters/20_full-duplex-bypass-ssm-frontiers.md#q-e20-02) | `DuplexSLA` 160 ms 三通道延迟预算 |
| [`E20-10`](#e20-10) | T3 · v3 核验 | `V3-E20-10` | [`q-e20-04`](../chapters/20_full-duplex-bypass-ssm-frontiers.md#q-e20-04) | `Self-Listening` 实播历史与 `AnchorSpeech` |
| [`E20-11`](#e20-11) | T4 · v3 预算 | `V3-E20-11` | [`q-e20-03`](../chapters/20_full-duplex-bypass-ssm-frontiers.md#q-e20-03) | `Speculative Listening` 静音投机 TTFA |

---

<a id="e20-01"></a>

### E20-01 · 四态连续时间马尔可夫链（CTMC）轮次风险率演化

**题型与难度**：`[T4 进阶 · 手算与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E09-17 --trace`。

四态（互静/仅用户/仅系统/重叠）离开率 $\lambda = [4.5, 2.0, 2.2, 5.0]\ \mathrm{s}^{-1}$，其中 $q_{02} = 3.0, q_{31} = 2.8\ \mathrm{s}^{-1}$，初态 $\mathbf{p}(0) = (1,0,0,0)$。手算期望驻留与竞争风险，并核验 $t \in \{0.10, 0.20, 0.50, 2.00\}\ \mathrm{s}$ 分布：

$$
\frac{\mathrm{d}\mathbf{p}(t)}{\mathrm{d}t} = \mathbf{p}(t)\mathbf{Q}, \qquad \mathbb{E}[\tau_i] = \frac{1}{\lambda_i}, \qquad P_{\mathrm{jump}}(i \to j) = \frac{q_{ij}}{\lambda_i} \tag{S20-1}
$$

式中 $\mathbf{p}(t)$ 为状态占用概率行向量，$\mathbf{Q}$ 为生成元矩阵（行和为零），$\mathbb{E}[\tau_i]$ 为第 $i$ 态期望驻留时间。

<details><summary>展开详解与实测数值验算</summary>

期望驻留 `0.222222 / 0.500000 / 0.454545 / 0.200000 s`；竞争风险：互静转系统 `0.666667`、重叠转用户 `0.560000`；`100 ms` 瞬时占用 `0.218172` 低于首跳累积 `0.241581`。演化分布：`0.20 s` `[0.472378, 0.171111, 0.327806, 0.028706]`、`0.50 s` `[0.273903, 0.241990, 0.414568, 0.069540]`、`2.00 s` `[0.229548, 0.290836, 0.393325, 0.086290]`；守恒误差 `3.77 × 10^-15`，ODE 残差 `1.45 × 10^-9`。

**易错点**：混淆生成元矩阵 $\mathbf{Q}$（行和为 `0`）与离散转移矩阵（行和为 `1`）。

</details>

<a id="e20-02"></a>

### E20-02 · 三大实时语音架构的中位延迟拆解与削减界

**题型与难度**：`[T1 热身 · 纸笔手算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-01 --trace`（含填空 `E10-01`）。

累加 8 跳典型级联、7 跳优化级联与 4 跳原生 S2S 各跳中位延迟，核算原生 S2S 相对典型级联的延迟削减比例。

<details><summary>展开详解与实测数值验算</summary>

实跑中位和依次为：典型级联 `785.0 ms`、优化级联 `370.0 ms`、原生 S2S `295.0 ms`；原生架构相对典型级联削减 $1 - 295.0/785.0 = 62.42\%$。

**易错点**：直接拿中位和承诺线上 `P95` 体验，忽略多跳串联的尾部膨胀。

</details>

<a id="e20-03"></a>

### E20-03 · V2V 关键路径的右偏尾部放大与 SLA 达标率

**题型与难度**：`[T2 推导 · 手算与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-02 --trace`。

对 8 跳移位对数正态级联核算解析均值与至少一跳撞尾概率，并仿真对比典型级联、优化级联与原生 S2S 的 `P50 / P95 / P99` 及 SLA 达标率。

<details><summary>展开详解与实测数值验算</summary>

解析期望 `810.0 ms`（高于中位和 `25.0 ms`，仿真均值 `809.5 ms`），单跳 `5%` 尾下 8 跳撞尾率 $1 - 0.95^8 = 33.66\%$。实跑：典型级联 `P50 = 802.8 ms`、`P95 = 927.6 ms`（中位和 `1.182×`）、`P99 = 995.8 ms`，`<= 800 ms` 达标率仅 `48.25%`；优化级联 `P95 = 421.4 ms`；原生 S2S `P50 = 297.8 ms`、`P95 = 343.9 ms`，`<= 500 ms` 达标 `100.0%`。

**易错点**：把各跳监控 `P50` 相加当成端到端 SLA 依据，实盘逾半数对话超标。

</details>

<a id="e20-04"></a>

### E20-04 · 投机预生成与首分句流式切分的收益核算

**题型与难度**：`[T1 热身 · 纸笔手算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-03 --trace`。

取 $\mathrm{TTFT} = 190\ \mathrm{ms}, T_{\mathrm{lead}} = 160\ \mathrm{ms}, r_{\mathrm{spec}} = 0.65$，算虚警 `10% / 25%` 的期望省时与算力倍率；再按 $r_{\mathrm{LLM}} = 35, \mathrm{TTFB} = 100\ \mathrm{ms}, \mathrm{RTF} = 0.15, r_{\mathrm{spk}} = 2.6$ 对比首 4 词与 14 词整句首音延迟。

<details><summary>展开详解与实测数值验算</summary>

`10%` 虚警净省 `144.0 ms`（算力 `1.065×`），`25%` 省 `120.0 ms`（`1.1625×`）。首 4 词首音 `214.3 ms` 比整句 `500.0 ms` 提前 `285.7 ms`，且首块播音 `1,538.5 ms` 大于后 10 词就绪耗时 `862.6 ms`，无缝衔接。

**易错点**：首分句切得过短（仅 1～2 字）会割裂重音语调，引发机械断句感。

</details>

<a id="e20-05"></a>

### E20-05 · WebRTC（UDP）与 WebSocket（TCP 队头阻塞）的丢包雪崩

**题型与难度**：`[T2 推导 · 零 GPU 仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-04 --trace`。

仿真 `1,500` 个 `20 ms` 帧（单程 `40 ms`、抖动 `8 ms`、UDP 缓冲 `40 ms`、TCP 首 RTO `200 ms`），对比 `2%` 与 `5%` 丢包下的 `P95 / P99` 与冻结次数（间隔 `> 50 ms`）。

<details><summary>展开详解与实测数值验算</summary>

WebRTC `P95` 稳锁 `80.0 ms`；TCP 在 `2%` 丢包 `P95 = 208.0 ms`，`5%` 丢包 `P95 = 248.0 ms`（膨胀 `3.10×`）、`P99 = 353.6 ms`，`30 s` 内爆发 `61` 次卡顿冻结。

**易错点**：在零丢包内网测 WebSocket 误判其与 WebRTC 等效，切到移动弱网立刻卡死。

</details>

<a id="e20-06"></a>

### E20-06 · Opus 20 ms 帧 5% 突发丢包下的零填充与因果线性 PLC

**题型与难度**：`[T2 推导 · 零 GPU 仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-05 --trace`（含填空 `E10-05`）。

`16 kHz`、`128` 帧语音注入 `5%` 突发丢包（`6` 帧），对比零填充与因果线性 PLC 的 SNR、LSD 与边界喀哒 MSE。

<details><summary>展开详解与实测数值验算</summary>

实跑：零填充 SNR `13.50 dB`、LSD `0.79 dB`；因果线性 PLC 升至 `14.50 dB`（`+1.00 dB`）、LSD 压至 `0.46 dB`，边界喀哒 MSE 削减 `75.46%` 且零前瞻延迟。

**易错点**：仅看 `+1.0 dB` 总 SNR 低估 PLC；消除帧边界爆音台阶才是听感核心收益。

</details>

<a id="e20-07"></a>

### E20-07 · 蓝牙 HFP/SCO 与 PSTN 3.4 kHz 窄带对清擦音的毁灭审计

**题型与难度**：`[T1 热身 · 零 GPU 仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-06 --trace`。

测算 `16 kHz` 语音 `[3.8, 7.6] kHz` 清擦音能量占比，对比 `7 kHz mSBC` 与 `3.4 kHz PSTN/CVSD` 滤波后的留存率与衰减。

<details><summary>展开详解与实测数值验算</summary>

原始擦音占比 `18.86%`；`7 kHz mSBC` 留存 `100.0%`；`3.4 kHz` 砖墙滤除后留存归 `0.0%`（`-112.76 dB`），令 `/s, f, sh/` 与数字拼读特征彻底丢失。

**易错点**：寄望后端超分凭空恢复已被物理归零的高频擦音，应改协商宽带 LC3-SWB 或复核关键数字。

</details>

<a id="e20-08"></a>

### E20-08 · ITU-T G.711 μ-law 对数压扩与 8-bit 线性 PCM 动态范围对比

**题型与难度**：`[T2 推导 · 手算与仿真]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run E10-07 --trace`。

对 `8 kHz` `440 Hz` 音频在 `-6.0 dBFS` 与 `-32.0 dBFS` 对比 8-bit 线性 PCM 与 $\mu$-law（$\mu = 255$）压扩的 SQNR：

$$
F(x) = \mathrm{sgn}(x)\frac{\ln(1 + \mu |x|)}{\ln(1 + \mu)}, \qquad |x| \le 1 \tag{S20-2}
$$

式中 $x$ 为归一化采样幅值，$\mu = 255$ 为压扩常数，$F(x)$ 为压扩后的非线性映射幅值。

<details><summary>展开详解与实测数值验算</summary>

`-6 dBFS` 强音下线性 PCM `43.60 dB` vs $\mu$-law `38.96 dB`；`-32 dBFS` 轻声下线性骤跌至 `18.74 dB`，而 $\mu$-law 仍保持 `36.23 dB`，净赚 `+17.48 dB` 弱音动态范围。

**易错点**：未先解码直接将 G.711 $\mu$-law 字节流按线性 8-bit PCM 输入至 ASR 编码器，会引发严重非线性失真。

</details>

<a id="e20-09"></a>

### E20-09 · DuplexSLA 160 ms 三通道端到端延迟预算分解

**题型与难度**：`[T3 实验 · v3 前沿预算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run V3-E20-09 --trace`（`vol3_v3_exercises.py`；对应 `§20.2.1`）。

对 `DuplexSLA`（`arXiv:2605.20755`）`160.0 ms` 红线拆解三通道预算：采集编码 `35.0 ms`、主干步进 `80.0 ms`、声码播音 `32.0 ms`，核算余量并与 `60.0 ms` 前瞻超载声码配置对比。

<details><summary>展开详解与实测数值验算</summary>

三通道合计 `35.0 + 80.0 + 32.0 = 147.0 ms`，余量 `+13.0 ms` 达标（`meets_duplex_sla = True`）；若声码器前瞻增至 `60.0 ms`，总延迟 `175.0 ms` 违约（`overloaded_violates_sla = True`）。同步对照 [`q-e20-01`](../chapters/20_full-duplex-bypass-ssm-frontiers.md#q-e20-01)/[`q-e20-02`](../chapters/20_full-duplex-bypass-ssm-frontiers.md#q-e20-02)：标本 `#17` 须显式覆写 `use_cache = True` 防逐句降速，其 `group_size = 5` 的 DRSR `5 Hz` 降采样相对 `25 Hz` 令主干 KV 降至五分之一；24 层 DeltaNet 8 快照每路占 `48 MiB`（32 路 `1.50 GiB`）。

**易错点**：各模块单独达标却无全局余量池，单环增加 `20 ms` 前瞻即击穿端到端 SLA。

</details>

<a id="e20-10"></a>

### E20-10 · Self-Listening 回放因果历史与 AnchorSpeech 打断续答校验（7.8% → 73.0%）

**题型与难度**：`[T3 实验 · v3 前沿核验]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run V3-E20-10 --trace`（`vol3_v3_exercises.py`；对应 `§20.2.2`）。

在 `20` 条 `8` 词（`250 ms`/词、总长 `2,000 ms`）打断轨迹（18 条中途打断、2 条满播，覆盖门限 $\theta_{\mathrm{cov}} = 0.50$）上，对比无自监听盲写历史与 `Self-Listening` 实播回注（15 条抖动 `±20 ms`、5 条极端回声 `+160 ms` 滑移 1 词）的续答准确率、截断对齐度与平均幻影词数，并锚定 `AnchorSpeech`（`arXiv:2609.05592`）真值 `7.8% → 73.0%`：

$$
\mathrm{cov}_k(t_{\mathrm{play}}) = \mathrm{clip}\!\left(\frac{t_{\mathrm{play}} - s_k}{e_k - s_k},\, 0,\, 1\right), \qquad \mathrm{Align}(\hat{n}, n^*) = \frac{\min(\hat{n}, n^*)}{\max(\hat{n}, n^*)} \tag{S20-3}
$$

式中 $[s_k, e_k]$ 为第 $k$ 词起止播报时刻，$t_{\mathrm{play}}$ 为实播截断时刻，$\hat{n}, n^*$ 为记账与真实已听词数。

<details><summary>展开详解与实测数值验算</summary>

盲写历史仅在 2 条满播轨迹零误差，续答准确率低至 `10.0%`、截断对齐度 `0.6125`、平均幻影词 `3.10` 词；开启 `Self-Listening` 后，15 条边界精准对齐，续答准确率跃升至 `75.0%`（净增 `+65.0 pp`）、对齐度升至 `0.959167`、平均幻影词压至 `0.25` 词，与 `AnchorSpeech` 论文基准 `7.8% → 73.0%`（`+65.2 pp`）高度呼应。

**易错点**：把 `Self-Listening` 误当替代硬件 AEC 的消噪模块，忽略其本质是让模型知晓真实已播历史边界。

</details>

<a id="e20-11"></a>

### E20-11 · Speculative Listening 静音期投机预解码 TTFA 加速算账

**题型与难度**：`[T4 进阶 · v3 前沿预算]` ｜ **CLI 复现**：`python3 scripts/omni_lab.py run V3-E20-11 --trace`（`vol3_v3_exercises.py`；对应 `§20.2.3`）。

已知 VAD 确认窗 `200.0 ms`、Prefill `140.0 ms`、首解码 `40.0 ms`，对比串行基线与命中率 `80%` 的 `Speculative Listening`（`arXiv:2611.06982`）的命中与期望 TTFA：

$$
\mathrm{TTFA}_{\mathrm{hit}} = \max(T_{\mathrm{vad}}, T_{\mathrm{prefill}}) + T_{\mathrm{dec}}, \qquad \mathbb{E}[\mathrm{TTFA}] = p_{\mathrm{hit}}\mathrm{TTFA}_{\mathrm{hit}} + (1 - p_{\mathrm{hit}})\mathrm{TTFA}_{\mathrm{base}} \tag{S20-4}
$$

式中 $T_{\mathrm{vad}}, T_{\mathrm{prefill}}, T_{\mathrm{dec}}$ 依次为静音确认、预编码与首解码耗时，$\mathrm{TTFA}_{\mathrm{base}}$ 为串行总耗时。

<details><summary>展开详解与实测数值验算</summary>

串行基线 `200.0 + 140.0 + 40.0 = 380.0 ms`；投机命中时 Prefill 重叠在确认窗内，耗时 $\max(200.0, 140.0) + 40.0 = 240.0\ \mathrm{ms}$（净省 `140.0 ms`，提速 `1.5833×`）；`80%` 命中率下期望 TTFA 为 `268.0 ms`。另可配合 [`q-e20-03`](../chapters/20_full-duplex-bypass-ssm-frontiers.md#q-e20-03) 的 `AdaptDuplex` 偏置 `-1.10` 将噪声误退让率由 `50%` 压至 `25%`。

**易错点**：漏写 $\max(T_{\mathrm{vad}}, T_{\mathrm{prefill}})$，长对话 Prefill 超过 `200 ms` 时会漏算溢出延迟。

</details>

---

## 正文章尾思考题补充点拨

- **[`q-e20-01`](../chapters/20_full-duplex-bypass-ssm-frontiers.md#q-e20-01)（`Fun-Audio-Chat` 标本 `#17` 双异常诊断）**：第一问，[`17_fun_audio_chat_8b_config.json`](../assets/configs/specimens/17_fun_audio_chat_8b_config.json) 顶层与 `text_config` 均残留训练期梯度检查点导出的 `"use_cache": false`，线上推理若不显式覆写为 `true`，主干每吐 1 步都要全量重算前文，导致每多说几句解码越慢；第二问，`audio_config` 中 `group_size = 5` 的 DRSR 双分辨率折叠将上游 `25 Hz` 语音表示按 `5:1` 压缩成 **`5 Hz`** 喂入主干，故相同一小时纯音频对话的主干 Token 数与 KV Cache 显存恰好降至按 `25 Hz` 估算值的**五分之一**（`20%`）。
- **[`q-e20-04`](../chapters/20_full-duplex-bypass-ssm-frontiers.md#q-e20-04)（`MoshiVis` 零初始化门控交叉注意力 vs 序列拼接与改选判定）**：若将实时视频帧直接拼入 `Moshi` 的 `12.5 Hz` 一维序列，每帧数百视觉 Token 会迅速撑爆自注意力长度并拖垮 `80 ms` 锁步周期，且改动一维主干权重会冲毁原版 `Moshi` 的全双工语音动力学；因此 `MoshiVis` 坚持冻结语音主干并插入零初始化门控交叉注意力，实现初始零退化与低延迟视觉注入。当业务需要**高文本智商推理、复杂屏幕/文档细字阅读，或高帧率细粒度连续时空动作与手势追踪**时，应放弃 `MoshiVis`，改选 `MiniCPM-o 4.5` 或原生高帧率视听主干。
