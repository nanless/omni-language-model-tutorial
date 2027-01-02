# 第 41 章 · 高并发全模态流式 Serving 引擎：E→P→D 分离、前缀缓存与语音投机解码

🌐 **简体中文** ｜ [English](../chapters_en/41_streaming-serving-epd-cache-specdecode.md)

> **卷三底层引擎定位与阅读导航**：上一章用方差分解锁定了一个决定性的工程事实——实时语音链路 `83.0%` 的尾延迟抖动都集中在音频编码、端点终结与 Thinker 首词推理上。本章彻底掀开 GPU 与端侧推理引擎盖，系统打通 Step 0 Roofline 带宽墙与硬件微架构量化分流及 `Case-06 200 ms` 双闭合账本（§41.1）、`E → P → D` 三阶段物理分离与三大全模态服务引擎深剖（§41.2）、三大核心引擎算法 `G30 / G31 / G32` 实跑对拍与 `< 15 ms` 5 步原子打断回滚（§41.3）、三子系统异构量化铁律与 4 项音频量化退化强制探针门禁（§41.4），以及端侧 6 条推理部署链与滑窗 RoPE 平移（§41.5）。
>
> - **双人群分流（`Skip-to-Delta`）**：熟悉纯文本 vLLM / SGLang 与 PagedAttention 的系统工程师，可速览 §41.1.1 与 §41.3.1 的在线 Softmax 原理，直入 §41.2 `E → P → D` 三阶段分离、§41.3.2 确定性 `int16` 音频内容哈希 Prefix Caching 与 24L DeltaNet 环形快照回滚，以及 §41.4.2 的 4 项音频量化退化探针；模型算法背景读者建议按顺序精读全章，重点掌握为何 `sm_80 / sm_89 / sm_120` 必须按微架构分流量化，以及声码器为何不可一键 INT4。
> - **前置自检（3 问）**：① 为什么 32 层 `3:1` 混合主干（24L Gated DeltaNet + 8L 全 GQA）的线性状态不能像 KV Cache 一样直接切片倒退（[第 12 章 §12.5](18_omni-backbone-multicodebook-tmrope.md)）？② `played_ms` 客户端实播游标如何传入引擎（[第 21 章 §21.3](43_voice-agents-pda-speechrag-tco.md)）？③ 为什么不能用 44 字节 WAV 文件头抵达时间冒充首音延迟 `TTFA`？
> - **时间预算**：速览 Roofline、三阶段分离与 4 项探针 **25 分钟** ｜ 完整精读三大算法推导与显存对账 **75 分钟** ｜ 实跑 `G30`–`G32`、`toy10`、`toy18` 与 Lab 6 / Sim 19 **35 分钟**。
> - **代码核与交互联动**：内置 3 套纯 NumPy 引擎核——[`g30_flash_online_softmax.py`](../codes/kernels/g30_flash_online_softmax.py)、[`g31_paged_prefix_async_prefill.py`](../codes/kernels/g31_paged_prefix_async_prefill.py) 与 [`g32_speculative_exact_sample.py`](../codes/kernels/g32_speculative_exact_sample.py)，联动微玩具 `toy10`、`toy18` 与离线交互实验室 [Lab 6 异构量化显存与声场实验室](../assets/readme/lab/lab06_quantization_vram_spatial.html)、[Sim 19 推理延迟预算与异常值量化沙盒](../assets/readme/lab/sim19_serving_rl_step_sandbox.html)。

一台单卡 `80 GiB` GPU 推理节点上，31 路 `80 ms` 全双工语音通话正在平稳运转，每路音频块准时抵达，监控曲线一平如镜。突然，第 32 路用户通过语音入口发来一段长达 `120 s` 的语音备忘录。服务日志没有报任何 `CUDA OOM` 或超时异常，但就在接下来半秒内，其余 31 路通话几乎同时发生破拍卡顿，端到端 `P99` 瞬间飙升 `185 ms`！另一边，团队为了把 9B 全模态模型塞进消费级显卡和手机，照搬文本大模型的习惯一键刷了全栈 4-bit 量化——词错率表面几乎没变，可戴上耳机后长元音里灌满刺耳的金属蜂鸣，“四十四只石狮子”的清齿擦音糊成一片沙噪。

这两场一线排障事故精准刺中了全模态语音服务（Serving）与纯文本大模型服务的根本分野：**全模态是一张多速率、有状态、强实时截止期、且三子系统数值灵敏度相差千倍的异构计算图**。上一章的方差拆解已经表明，`llm_ttft (47.1%) + asr_finalize (19.2%) + vad_eot (16.7%) = 83.0%` 的尾延迟方差源自理解与推理引擎侧。本章将以 `1×A800-80GB (sm_80)` 为单卡原生基线并兼顾多卡扩展，沿着“Roofline 带宽墙与硬件分流 → `E → P → D` 物理分离 → `G30 / G31 / G32` 三大引擎内核与 5 步原子回滚 → 三子系统异构量化与 4 项强制探针 → 端侧 6 条部署链”五个层次，把 32 路并发 `P99` 延迟从 `996 ms` 逐级压回 `245 ms`，并将引擎级打断回滚牢牢锁在 **`< 15 ms`** 以内。

> **最小操作指标盒（完整口径与四条音频评测红线见卷五评测专章）**
>
> - **单并发冷启 vs 多并发 SLA 不可混用**：`Qwen3-Omni` 技术报告（`arXiv:2509.17765` 表 2）给出的 `234 ms` 首包语音延迟（Thinker `72 ms` + Talker `88 ms` + Code2Wav `57 ms` + 调度后处理 `14 + 3 ms`）严格限定为**纯音频输入、单并发（`C = 1`）**口径；并发增至 `C = 4 / 6` 时分别升至 `728 / 1,172 ms`，叠加视频流须另计视觉编码与 Prefill 开销。
> - **二进制显存 vs 十进制带宽单位铁律（`N7`）**：权重与 KV 缓存显存统一用二进制 `KiB / MiB / GiB`，HBM 传输带宽统一用十进制 `GB/s / TB/s`（`1.00 GiB = 1.074 GB`），混算会凭空高估 `7.4%` 并发上限。
> - **帧移归一化 `RTF` 与零卡顿 `Goodput`**：流式实时率 `RTF` 必须按**新增帧移时长**（如 `80 ms`）归一化而非整窗长度；验收只认首帧可播 PCM 抵达时刻 `TTFA`，不可把提前冲刷的 44 字节 WAV 文件头计作低首包。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $P_{\max},\ B_{\mathrm{HBM}},\ I,\ I^*$ | GPU 峰值算力、HBM 显存带宽、算术强度与 Roofline 拐点饱腹线 | §41.1.1 |
| $W_{\mathrm{bytes}},\ K_{\mathrm{tok}},\ C_{\max}^{\mathrm{BW}},\ C_{\max}^{\mathrm{VRAM}}$ | 单步活跃权重字节、单 Token 全层 KV 字节、带宽并发上限与容量并发上限 | §41.1.2 |
| $\mathrm{ICL}_i,\ \mathrm{Jitter}_{\mathrm{MAD}},\ \mathrm{Goodput}_{\mathrm{SLO}}$ | 相邻音频块到达间隔、抖动均值绝对偏差与满足首包零卡顿的有效吞吐 | §41.1.2 |
| $\mathrm{BW}_{\mathrm{hid}},\ \mathrm{BW}_{\mathrm{id}},\ R_{\mathrm{cap}}$ | 跨阶段连续隐态传输带宽、离散 ID 带宽与单卡 SM 切分耦合吞吐 | §41.2.1 |
| $m_{\mathrm{new}},\ \ell_{\mathrm{new}},\ \alpha_{\mathrm{scale}},\ \mathbf{a}$ | FlashAttention 安全在线 Softmax 的运行最大值、归一化分母、缩放系数与未归一累加器 | §41.3.1 |
| $\mathbf{S}_t,\ \alpha_t,\ \beta_t,\ K_{\mathrm{snap}},\ t_{\mathrm{snap}}$ | Gated DeltaNet 循环白板态、遗忘门、写入步长、环形快照数与恢复快照步号 | §41.3.2 |
| $\alpha(x),\ \bar{\alpha}_{\mathrm{acc}},\ p_{\mathrm{res}},\ \gamma$ | 投机解码单点接受率、总接受率、归一化残差分布与草稿块步数 | §41.3.3 |
| $\Delta_{\mathrm{sym}},\ \mathrm{CF}_{\mathrm{dB}},\ \alpha_{\mathrm{snk}},\ e_{\mathrm{peak}}^*$ | 均匀量化步长、信号波峰因数、`Snake` 激活频率参数与 `SPAR-K` 周期稳态漂移 | §41.4.1 |

---

<a name="sec-41-1"></a>

## 41.1 Step 0 Roofline 算术强度、微架构量化分流与 `Case-06 200 ms` 双账本

把全模态语音模型搬上 GPU 的第一天，团队最常撞上的反直觉现实是：动辄数十万元的算力卡跑单路实时语音对话时，矩阵计算单元几乎全在空转；可刚把并发路数拉高，还没来得及跑满算力，显存容量墙与尾延迟雪球就迎面砸了下来。这一节完整建立从 Step 0 单路空转到 `Case-06 200 ms` 双闭合账本的底层物理核算体系。

<a name="sec-41-1-1"></a>

### 41.1.1 Step 0 的当头一棒：计算受限 Prefill vs 带宽受限 Decode

把一块数据中心 GPU 想象成一座巨型厨房：矩阵张量核心（Tensor Core）是大厨挥刀切菜的峰值算力 $P_{\max}$，高带宽显存（HBM）是从冷库向灶台运送权重与激活的唯一走廊带宽 $B_{\mathrm{HBM}}$。每运来 `1` 字节数据，大厨至少要做多少次浮点运算才能不闲着？两者之比即为显卡的 Roofline 拐点（饱腹线）$I^*$：

$$
P_{\mathrm{att}}(I) = \min\!\left(P_{\max},\; I \cdot B_{\mathrm{HBM}}\right), \qquad I^* = \frac{P_{\max}}{B_{\mathrm{HBM}}} \tag{41-1}
$$

式中 $P_{\max}$ 为硬件峰值算力（如 `1×A800-80GB sm_80` 在 BF16/FP16 下为 `312 TFLOPS`、`H100 SXM` 为 `989 TFLOPS`），$B_{\mathrm{HBM}}$ 为显存峰值带宽（`A800` 为 `2.039 TB/s`、`H100 SXM` 为 `3.35 TB/s`），$I$ 为算子实际算术强度（单位 `FLOP/B`），$I^*$ 为计算顶与带宽顶的交点，$P_{\mathrm{att}}(I)$ 为实际可达算力上界。一眼心算两代主力卡的饱腹线：`A800-80GB`（BF16）约为 **`153 FLOP/B`**，`H100 SXM`（FP16）约为 **`295 FLOP/B`**。

现在核算线性投影层 $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$（总有效步长 $M = B \cdot S_{\mathrm{step}}$，其中 $B$ 为并发路数、$S_{\mathrm{step}}$ 为单路单步处理的Token数）的真实算术强度：乘加总运算量为 $2 M d_{\mathrm{in}} d_{\mathrm{out}}$，总访存流量为读权重 $b_w d_{\mathrm{in}} d_{\mathrm{out}}$ 与读写激活 $b_a M(d_{\mathrm{in}} + d_{\mathrm{out}})$ 之和，分子分母同除 $M d_{\mathrm{in}} d_{\mathrm{out}}$ 得：

$$
I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{2 M d_{\mathrm{in}} d_{\mathrm{out}}}{b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a M (d_{\mathrm{in}} + d_{\mathrm{out}})} = \frac{2}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{out}}} + \dfrac{1}{d_{\mathrm{in}}}\right)} \tag{41-2}
$$

式中 $d_{\mathrm{in}}, d_{\mathrm{out}}$ 为矩阵输入输出隐藏维度，$b_w, b_a$ 分别为权重与激活的单元素字节宽（BF16/FP16 取 `2 B`，FP8 取 `1 B`，W4A16 权重取 `0.5 B`）。立刻代入 $4096 \times 4096$ 方阵对比两个完全相反的推理阶段：
- **单路自回归 Decode（$M = 1$，BF16/FP16 $b_w = b_a = 2\ \mathrm{B}$）**：算术强度仅为 **`1.0 FLOP/B`**！除以 `H100` 饱腹线 `295 FLOP/B` 利用率仅 **`0.34%`**（约 **`0.3%`**），即使在 `1×A800-80GB`（`153 FLOP/B`）上利用率也仅 **`0.65%`**——超过 `99%` 的张量核都在灶台边干等显存走廊送权重，属于极度**显存带宽受限（Memory-Bound）**；
- **长音频 Prefill（$M = 1{,}024$ Token一次并行前向）**：同一遍权重搬运被 `1,024` 个时间步共享，算术强度跃升至 **`683 FLOP/B`**，远超 `A800` 与 `H100` 拐点，瞬间进入**计算受限（Compute-Bound）**满载平台！

<a name="sec-41-1-2"></a>

### 41.1.2 双墙短板并发方程、`96 路` VRAM 墙与延迟雪球骗局

为了把 Decode 阶段的利用率拉高，Step 1 自然要提高并发路数 $C$ 并降低权重位宽。但在固定流式帧率 $f_r$（帧移 $D_{\mathrm{hop}} = 1/f_r$，如 `12.5 Hz` 对应 `80 ms`）下，每步搬运共享活跃权重 $W_{\mathrm{bytes}}$ 与 $C$ 路独立 KV 缓存 $C \cdot S \cdot K_{\mathrm{tok}}$ 的总耗时不能超过单帧死线：

$$
t_{\mathrm{step}}(C) = \frac{W_{\mathrm{bytes}} + C \cdot S \cdot K_{\mathrm{tok}}}{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}} \le \frac{1}{f_r} \quad\Longrightarrow\quad C_{\max}^{\mathrm{BW}} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{41-3}
$$

式中 $\eta_{\mathrm{bw}} \in (0, 1]$ 为有效显存带宽利用率（典型取 `0.75`：`A800` 约 `1,529 GB/s`，`H100` 约 `2,512.5 GB/s`），$S$ 为单路上下文长度，$K_{\mathrm{tok}}$ 为单Token全层 KV 字节，$C_{\max}^{\mathrm{BW}}$ 为纯带宽上限。实际部署并发容量永远受限于带宽墙与显存容量墙的短板 $\min\bigl(C_{\max}^{\mathrm{BW}},\, C_{\max}^{\mathrm{VRAM}}\bigr)$。下表核对单卡 `80 GiB` 下 10 分钟音频会话（`12.5 Hz` 单工 `8K` 上下文、`50 Hz` 双轨 `60K` 上下文）的真实撞墙位置：

| 部署配置（10 分钟会话，单卡 `80 GiB` 显存） | 单步活跃权重 / 帧预算 | 单路 KV | 带宽上限 $C_{\max}^{\mathrm{BW}}$ | 容量上限 $C_{\max}^{\mathrm{VRAM}}$ | 真正卡死在哪堵墙 |
|---|---|---|---:|---:|---|
| **7.6B 稠密 BF16 · `12.5 Hz`（`A800 sm_80`）** | `14.2 GiB` / `122 GB` | `1.00 GiB` | `100` 路 | **`61` 路** | 先撞 **VRAM 容量墙** |
| **7.6B 稠密 FP16 · `12.5 Hz`（`H100 sm_90`）** | `14.2 GiB` / `201 GB` | `1.00 GiB` | `173` 路 | **`61` 路** | 先撞 **VRAM 容量墙** |
| **30B-A3B MoE FP8 · `12.5 Hz`（`H100 sm_90`）** | `3.1 GiB` 活跃 / `201 GB` | `0.50 GiB` | **`368` 路** | **`96` 路** | 全专家占 `27.9 GiB`，先撞 **`96 路` VRAM 墙** |
| **7.6B 稠密 FP16 · `50 Hz` 双轨（`H100 sm_90`）** | `14.2 GiB` / `50.3 GB` | `7.32 GiB` | **`4` 路** | `8` 路 | 帧预算砍 `4×`、KV 涨 `7.3×`，先撞 **HBM 带宽墙** |

![图 22-1：全模态流式推理 Prefill 与 Decode Roofline 算术强度及双墙并发上限曲线](../figures/fig59_ch12_prefill_decode_roofline.png)

*图 22-1（左）直观呈现单路解码深陷左下带宽斜坡、32 路并发展开仍在拐点左侧、唯有长音频 Prefill 踏上计算平台；（右）展示 12.5 Hz 稀疏 MoE 带宽上限高达 368 路却被 80 GiB 显存容量牢牢锁死在 96 路，而 50 Hz 双轨直接撞碎带宽墙跌至 4 路。*

即便并发没有超限、监控大盘显示平均 `RTF < 1`，线上依然可能频繁出现可闻断音——背后藏着两类典型假象：一是 **44 字节 WAV 文件头骗局**（服务端 `14 ms` 提前冲刷 WAV 头让 HTTP 监控报喜，首帧可播 PCM 实则 `218 ms` 才到，藏匿 `204 ms` 死寂）；二是 **平均 `RTF = 0.91` 照样滚出延迟雪球**。定义相邻音频块到达间隔 $\mathrm{ICL}_i$、块间抖动均值绝对偏差 $\mathrm{Jitter}_{\mathrm{MAD}}$ 与严格首包零卡顿有效吞吐 $\mathrm{Goodput}_{\mathrm{SLO}}$：

$$
\mathrm{ICL}_i = t_{\mathrm{arr}, i} - t_{\mathrm{arr}, i-1}, \qquad
\mathrm{Jitter}_{\mathrm{MAD}} = \frac{1}{N - 1}\sum_{i=2}^{N}\bigl|\mathrm{ICL}_i - \overline{\mathrm{ICL}}\bigr|, \qquad
\mathrm{Goodput}_{\mathrm{SLO}} = \frac{\#\{\mathrm{TTFA} \le T_{\mathrm{SLO}} \;\land\; \mathrm{stalls} = 0\}}{T_{\mathrm{window}}} \tag{41-4}
$$

式中 $t_{\mathrm{arr},i}$ 为第 $i$ 块可播 PCM 到达时刻，$\overline{\mathrm{ICL}}$ 为到达间隔均值，$N$ 为分块总数，$T_{\mathrm{SLO}}$ 为首包红线，$T_{\mathrm{window}}$ 为统计窗长。以采用 `0`-based 编号的 8 块 `80 ms` 帧移序列 `[62, 68, 66, 146, 62, 60, 60, 60] ms` 为例（设第 `0` 块在 `62 ms` 抵达即刻起播、无额外起播缓冲）：平均耗时 `73 ms`（平均 `RTF = 0.91 < 1`），但第 3 块遭遇一次 `146 ms` 调度尖峰后不仅自身迟到 `+40 ms` 断音，还连累后面本该达标的第 4 块（`62 ms`）与第 5 块（`60 ms`）继续替它背债迟到 `+22 ms` 和 `+2 ms`。生产系统必须将稳态设计 `RTF` 压在 `<= 0.70` 并以 $\mathrm{Goodput}_{\mathrm{SLO}}$ 而非平均吞吐作为验收指标。

![图 22-2：流式分块延迟雪球累积过程与 BigVGAN Snake 量化放大悬崖](../figures/svg/svg_ch14_chunk_snake_cliff.svg)

*图 22-2 上栏描绘轻度超载（`RTF = 1.05`）每块欠债 4 ms、在第 20 块击穿 80 ms 抖动缓冲的真实雪崩过程；下栏预告 §41.4 的声码器高频周期激活悬崖。*

<a name="sec-41-1-3"></a>

### 41.1.3 硬件微架构量化分流铁律与 `Case-06 200 ms` 双闭合账本

从开发机单卡 `1×A800-80GB` 到生产集群与端侧工作站，**不可跨 GPU 微架构套用同一套量化轮子或强启不支持的低精度硬件指令**。不同代 NVIDIA GPU 的张量核指令集决定了唯一的合规推理量化分流表：

| GPU 架构与代表型号 | 计算能力 | 唯一推荐推理精度与量化方案 | 不可踩踏的硬件与驱动红线 |
|---|---|---|---|
| **Ampere (`A800-80GB / A100`)** | **`sm_80`** | **`BF16`** 或 **`W4A16 / W8A16 Marlin`**（权重量化、激活保 FP16/BF16） | **不可强启原生 FP8 张量核**（无硬件原生指令会触发软件反量化降速）；**不得在 CUDA 12.4 宿主机强装 `cu130` 轮子** |
| **Ada / Hopper (`RTX 4090 / L4 / H100`)** | **`sm_89 / sm_90`** | 硬件原生 **`FP8 (E4M3)`** 权重与 FP8 KV Cache | 声码器与编码器敏感 Norm 层须加入 FP16/FP32 白名单防累加溢出 |
| **Blackwell (`RTX Pro 5000 / B200`)** | **`sm_120 / sm_100`** | 硬件原生 **`NVFP4`**（微块缩放 4-bit 浮点）与 FP8 | 音频编码器与声码器仍须通过 §41.4.2 全部 4 项探针门禁，不可盲目全网压 4-bit |

在 `9B` 端侧单路记账中，Thinker（`8.0B Q4_K_M` 占 `4.17 GiB`）占去总权重 `69.1%`，Talker + 编码器 FP16 占 `1.49 GiB`，而声码器（`0.20B`）整块保留 FP16 仅占 **`0.37 GiB`**（不到总内存 `9.70 GiB` 的 `3.8%`）。同样在云端高并发场景下，我们将一次真实 `200 ms` 首包通话的 **7 段顺序耗时**与 **单卡 `80 GiB` @ `B = 32` 路并发（30B-A3B MoE FP8，8K 上下文）显存账本**完整闭合如下（`Case-06`）：

| `Case-06` 流水阶段（顺序串联） | 首包耗时 | 累计时刻 | `B = 32` 显存账（`80 GiB` 单卡） | 失真边界与随仓试听探针 |
|---|---:|---:|---|---|
| **1. 客户端采集与 Opus 成帧** | `20 ms` | `20 ms` | 端侧环形 PCM 缓冲（零卡显存） | `20 ms` 帧移；中文齿擦音母源 [`broadcast_sibilant_zh.wav`](../assets/audio/v2/scenes/broadcast_sibilant_zh.wav) |
| **2. SFU 转发与网关上行** | `28 ms` | `48 ms` | 网关无状态透传 | 同区低抖动 UDP 接入，杜绝 TCP 重传 |
| **3. 流式音频 Encoder** | `28 ms` | `76 ms` | 权重 FP16 `0.9 GiB` + 滑窗 `1.4 GiB` | 激活守 `W4A8 / FP8 / BF16`，禁压 `W4A4` 防擦音沙噪 |
| **4. Thinker 首步解码** | `38 ms` | `114 ms` | 全专家 FP8 `27.9 GiB` + 32 路 KV `16.0 GiB` | `sm_80` 用 BF16/W4A16 Marlin、`sm_89/90` 用 FP8；开 Chunked Prefill |
| **5. Talker 首块声学码** | `38 ms` | `152 ms` | 权重 FP16 `0.9 GiB` + 声学 KV `2.1 GiB` | 2 步蒸馏对照：[`ch13_ode_2step_naive_euler_collapse.wav`](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) vs [`ch13_ode_2step_meanflow_clean.wav`](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) |
| **6. WOLA 声码合成** | `12 ms` | `164 ms` | 权重 FP16 **`0.4 GiB`** + CUDA Graph `5.0 GiB` | 守住 FP16 仅占 `< 0.7%` 显存：[`ch13_vocoder_full_int4_buzz.wav`](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) vs [`ch13_vocoder_mixed_int8_fp32tail.wav`](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) |
| **7. 下行传输与抖动缓冲 / PLC** | `36 ms` | **`200 ms`** | 框架通信预留 `4.0 GiB`；总占 **`58.6 GiB`** | 5% 丢包对照：[`ch12_loss5_zerofill.wav`](../codes/chapters/ch12/audio/ch12_loss5_zerofill.wav) vs [`ch12_loss5_linear_plc.wav`](../codes/chapters/ch12/audio/ch12_loss5_linear_plc.wav) |

**双账本核验**：时间轴 `20 + 28 + 28 + 38 + 38 + 12 + 36 = 200 ms` 零余量闭合；显存轴 `27.9 + 0.9 + 0.9 + 0.4 + 16.0 + 1.4 + 2.1 + 5.0 + 4.0 = 58.6 GiB`，为 `80 GiB` 单卡留出 `21.4 GiB` 峰值缓冲，并直观证实声码器守住 FP16 仅占 `0.4 GiB`，在经济上与听感上都绝无必要压成 INT4。若部署在单卡 `1×A800-80GB (sm_80)`，则将 Thinker 切至 `W4A16 Marlin`（30B 全部专家约 `15.5 GiB` + FP16 KV），同样轻松装入 `80 GiB` 单卡安全线。

---

<a name="sec-41-2"></a>

## 41.2 `E → P → D` 三阶段物理分离服务架构与三大引擎深剖

解开了单路 Roofline 账，现在回头破解开篇那场“第 32 路 `120 s` 备忘录拖垮其余 31 路全双工破拍 `185 ms`”的线上事故。纯文本大模型推理早已流行 **P-D 分离（Prefill-Decode Disaggregation）**，但全模态语音模型多出了一个高算力卷积与双向块注意力的 **Encode 阶段（`E`）**——把 `Audio Encoder`、长序列 `Prefill` 和低延迟 `Decode` 绑在同一张卡的同一条串行流里，就等于让运货大卡车、超市大购物车与救急快车道挤在同一条单行道上。

<a name="sec-41-2-1"></a>

### 41.2.1 为什么全模态必须从 `P-D` 升级为 `E → P → D` + Encoder 环形状态池

一段 `120 s` 的语音输入经流式编码器会产生 `1,500` 个（`12.5 Hz`）甚至 `3,000` 个（`25 Hz`）音频特征帧。如果不把 **Encode（`E`）** 与 **Prefill（`P`）** 从 **Decode（`D`）** 中物理分离或空间切分，两重队头阻塞会瞬间击穿其余 31 路 `80 ms` 实时通话：第一重是编码器自身的卷积与双向块自注意力抢占 GPU SM 计算单元；第二重是 `1,500` 帧一次性灌入 Thinker Prefill 独占整卡 `180+ ms`。

同时，**`E` 阶段不可退化为无状态硬切片**。流式音频编码器必须为每路会话在显存中常驻一份定长 $O(1)$ **环形状态池（Ring State Pool）**——包含两类缓冲：因果卷积层精确宽度为 $(k_m - 1) \cdot d_{\mathrm{dil},m}$ 的历史滑窗，以及流式 Conformer / AuT 的 `(left_chunks, chunk_size, right_lookahead)` 局部注意力上下文。实测对照清晰量化了状态池的价值：无状态 `200 ms` 硬切片会使 WER 从 `4.8%` 急剧恶化至 **`13.6%`**，接入 `(left=16, chunk=4, right=2)` 环形状态池后迅速恢复至 **`5.1%`**，而单路状态仅占 **`18.0 MiB`**（32 路并发总计仅 **`0.56 GiB`**）。

然而，把 `E → P → D`（及下游 `Talker / Code2Wav`）拆进独立 GPU 副本池后，立刻撞上一道跨池数据面新墙：纯文本微服务间只需传 `4 B` 的整数Token ID，而全模态阶段间传递的是携带语调与副语言的高维连续隐态 $\mathbf{h}_t \in \mathbb{R}^{d_{\mathrm{think}}}$，两者带宽之比为：

$$
\mathrm{BW}_{\mathrm{hid}} = B \cdot f_r \cdot d_{\mathrm{think}} \cdot b_h, \qquad
\mathrm{BW}_{\mathrm{id}} = B \cdot f_r \cdot 4, \qquad
\frac{\mathrm{BW}_{\mathrm{hid}}}{\mathrm{BW}_{\mathrm{id}}} = \frac{d_{\mathrm{think}} \cdot b_h}{4} \tag{41-5}
$$

式中 $B$ 为并发路数，$f_r$ 为帧率，$d_{\mathrm{think}}$ 为隐态维度，$b_h$ 为单元素字节宽，$\mathrm{BW}_{\mathrm{hid}}$ 与 $\mathrm{BW}_{\mathrm{id}}$ 分别为连续隐态与 4 字节离散 ID 的传输带宽。代入 $d_{\mathrm{think}} = 4096$、BF16/FP16（$b_h = 2\ \mathrm{B}$），带宽瞬间膨胀 **`2,048×`**！因此 `E → P → D` 阶段间数据面不应走 HTTP/JSON 序列化，必须走**同机零拷贝共享内存（SHM）、NVLink/NCCL 或跨机 RDMA（Mooncake / NIXL）**。

![图 22-3：全模态三阶段解耦 Serving 消除队头阻塞与 VoxServe 单卡 H100 132 SM 空间切分示意](../figures/fig125_concept_disaggregated_serving.png)

*图 22-3 对比了消除队头阻塞的两类工程隔离路径：上栏展示多阶段池化分离及 `SHM/NCCL` 隐态传输链路，下栏展示单卡 H100 通过 CUDA Green Contexts 将 132 个 SM 切分为 `100/32` 双车道并保留满卡紧急抢占通道。*

<a name="sec-41-2-2"></a>

### 41.2.2 `vLLM-Omni`、`SGLang`、`vox-serve` 深剖与五大杠杆 `996 → 245 ms` 收敛

当前工业界三大主力全模态流式服务引擎，分别从**多阶段副本池解耦**、**全局前缀树缓存**与**单卡 SM 空间硬切分**三条路径驯服 `E → P → D` 尾延迟：

![图 22-4：云端全模态流式 Serving 双范式拓扑对照（vLLM-Omni / SGLang-Omni 三池解耦 vs VoxServe 单卡 132-SM 三车道）](../figures/svg/svg_arch_ch14_serving_vllm_sglang_voxserve.svg)

*图 22-4 对照展示了跨卡三池解耦（范式 A）与单卡 CUDA Green Contexts 空间切分（范式 B）两套云端架构：百亿级多机部署走三池解耦并靠 SHM/NCCL 传隐态，1B–7B 单卡严格尾延迟 SLO 场景走单卡 SM 三车道切分。*

1. **`vLLM-Omni`（多阶段 `OmniStage` 物理分离）**：将 `Stage 0 (Audio/Vision Encoder)`、`Stage 1 (Thinker P/D)` 与 `Stage 2 (Talker/Code2Wav)` 拆为可独立扩缩容的异构进程池，池间经 `OmniConnector`（SHM/NCCL）零拷贝传递隐态张量；`E` 池执行动态凑批，`P/D` 池结合 PagedAttention（`arXiv:2309.06180`）与 `max_num_batched_tokens = 512` 异步 Chunked Prefill 彻底打碎 `120 s` 备忘录长块，让其余 31 路每拍仅增 `+18 ms` 零破拍。
2. **`SGLang` / `SGLang-Omni`（`RadixAttention` 全局前缀树 + 控数分离）**：以基数树（RadixTree，`arXiv:2312.07104`）在全局显存池自动索引并复用共享前缀 KV——天然契合语音智能体的固定 System Prompt、Top-5 工具 Schema、零样本参考音锚点与异步 MCP 回包复用；结合 `/v1/realtime` 控制面与 `session_id` 原生打断回滚原语，在 `1×H200` 单流流匹配中测得 `RTF = 0.051`（`19.7×` 实时）。
3. **`vox-serve`（`arXiv:2602.00269`，单卡 SM 空间切分 + 截止期抢占）**：面向单卡可装下的 1B–7B 语音大模型，利用 CUDA Green Contexts / MPS 在单卡内划出独立的 LM 车道（$S_{\mathrm{LM}}$ 个 SM）与声码器车道（$S_{\mathrm{cod}}$ 个 SM），顶部叠一条覆盖全卡 $S_{\mathrm{tot}}$ 的紧急抢占车道（一旦某路播放余粮跌破 `160 ms` 触发 `break_event` 立即全卡放行）。由于 LM 偏带宽受限（亚线性指数 $\beta_{\mathrm{LM}} = 0.55$）而声码器偏计算密集（$\beta_{\mathrm{cod}} = 0.82$），双车道耦合吞吐服从短板模型：
   $$
   R_{\mathrm{cap}}(S_{\mathrm{LM}}, S_{\mathrm{cod}}) = \eta_{\mathrm{host}}\, \eta_{\mathrm{urg}} \cdot \min\!\left(R_{\mathrm{LM}}^0 \left(\frac{S_{\mathrm{LM}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{LM}}},\; R_{\mathrm{cod}}^0 \left(\frac{S_{\mathrm{cod}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{cod}}}\right) \tag{41-6}
   $$
   式中 $S_{\mathrm{LM}}, S_{\mathrm{cod}}$ 为分配给 LM 与声码器的 SM 数（H100 总计 $S_{\mathrm{tot}}=132$），$R_{\mathrm{LM}}^0, R_{\mathrm{cod}}^0$ 为独占全卡基准吞吐，$\eta_{\mathrm{host}}, \eta_{\mathrm{urg}}$ 为宿主异步派发效率与紧急抢占保留系数。

![图 22-5：VoxServe 单卡 132-SM 空间切分剪刀交叉最优点（100/32 SM）与 200 ms TTFA 尾延迟吞吐对比](../figures/fig60_ch12_voxserve_sm_partition.png)

*图 22-5 左栏显示最优切分尖顶落在 `100/32 SM`（`99% SLO` 吞吐达 `44.5 req/s`，较无切分串行 `30.2 req/s` 提升 `+47%`）；右栏在严苛 `200 ms TTFA` 零卡顿红线下将有效吞吐从通用单卡 `10–12 req/s` 拉高至 `44 req/s`。*

把上述 `E → P → D` 与编排层联动，32 路并发下的端到端 `P99` 延迟通过**五大工程杠杆**实现四阶收敛：基线 **`996 ms`** → 杠杆 ①②（`Local Agreement-2` 稳定前缀 + `max_num_batched_tokens = 512` 严格分块 Prefill）降至 **`640 ms`** → 杠杆 ③④（`Session Affinity` 一致性哈希粘性路由把前缀命中率从 `0%` 拉回 `94%+` + 动态 Top-5 工具 Schema 裁剪令冷启前缀从 `6,000` 压至 `800 tok` + `xgrammar` 常驻）降至 **`410 ms`** → 杠杆 ⑤（`EagerEOT` 并行掩盖 + SLA 余量 $T_{\mathrm{slack}} = T_{\mathrm{SLO}} - t_{\mathrm{elapsed}}$ 抢占队列 + `E → P → D` / SM 切分）最终压入 **`245 ms`**！

| 主力 Serving 引擎 | `E → P → D` 物理分离与调度机理 | 核心优势与实测锚点 | 典型部署选型 |
|---|---|---|---|
| **`vLLM-Omni`** | `OmniStage` 独立异构进程池 + `OmniConnector` (SHM/NCCL) + 分块 Prefill | `1×A100` `Qwen3-Omni` 首包 `1,164 ms` (`RTF 0.21`)；`1×H200` `Qwen3-TTS` `64 ms` | 百亿级多机高并发、`E/P/D` 独立弹性扩缩 |
| **`SGLang` / `SGLang-Omni`** | `RadixAttention` 全局前缀树 + 控数分离 + 原生 `session_id` 回滚 | 极高多轮系统前缀与异步工具回包复用率；单流 CFM `RTF = 0.051` | 多轮长会话、高频 MCP 工具调用与全双工 |
| **`vox-serve`** | 单卡 CUDA Green Contexts `100/32 SM` 硬切分 + 截止期紧急抢占 | `1×H100` `Qwen3-TTS-1.7B` `<= 200 ms` 扛 **`44 req/s`** (`p99`) | 1B–7B 单卡严格尾延迟 SLO 与全双工节拍保护 |
| **`TensorRT-LLM` + `Triton`** | Decoupled gRPC + BLS 零拷贝融合 + CUDA IO Binding | H100 Whisper `~96 ms`；Jetson Orin/Thor 端侧同源 C++ 栈 | 固定模型私有云与车载/具身边缘设备 |

---

<a name="sec-41-3"></a>

## 41.3 三大核心推理引擎算法实跑对拍与 `< 15 ms` 原子回滚

无论是 `vLLM-Omni`、`SGLang` 还是 `vox-serve`，引擎底层真正决定显存占用、尾延迟稳定度与打断回滚速度的，是三台精密运转的核心算法引擎：**`G30` FlashAttention 安全在线 Softmax**、**`G31` 音频内容哈希 Prefix Caching + PagedAttention + 5 步原子回滚**，以及 **`G32` 精确无损投机解码**。下面对三台引擎全部给出零跳步公式、口算直觉与纯 NumPy 内核实跑精确对拍。

<a name="sec-41-3-1"></a>

### 41.3.1 `G30` FlashAttention 安全在线 Softmax：分块递推与纯整数 `30` 心算

一段 10 分钟音频在 `25 Hz` 下有 $T = 15{,}000$ 帧；若按教科书写法先算完整打分矩阵 $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top / \sqrt{d_k} \in \mathbb{R}^{T \times T}$ 再落盘 HBM 做 Softmax，仅单头 FP16 矩阵就高达 `450 MiB`（32 头更是飙到 `14.4 GiB`），且反复往返慢速 HBM 拖垮带宽。**FlashAttention**（Dao et al., 2022/2023）的核心突破是将键值切块读入高速片上 SRAM，依靠 **Safe Online Softmax** 在单遍扫描中动态维护运行最大值 $m$、归一化分母 $\ell$ 与未归一化加权累加器 $\mathbf{a}$，永不物化完整 $T \times T$ 矩阵：

$$
\begin{aligned}
m_{\mathrm{new}} &= \max(m_{\mathrm{prev}},\, m_{\mathrm{blk}}), \qquad
\alpha_{\mathrm{scale}} = \exp(m_{\mathrm{prev}} - m_{\mathrm{new}}), \qquad
\tilde{\mathbf{p}}_{\mathrm{blk}} = \exp(\mathbf{s}_{\mathrm{blk}} - m_{\mathrm{new}}), \\
\ell_{\mathrm{new}} &= \alpha_{\mathrm{scale}}\,\ell_{\mathrm{prev}} + \sum_{j \in \mathrm{blk}} \tilde{p}_j, \qquad
\mathbf{a}_{\mathrm{new}} = \alpha_{\mathrm{scale}}\,\mathbf{a}_{\mathrm{prev}} + \tilde{\mathbf{p}}_{\mathrm{blk}} \mathbf{V}_{\mathrm{blk}}, \qquad
\mathbf{o} = \frac{\mathbf{a}_{\mathrm{final}}}{\ell_{\mathrm{final}}}
\end{aligned} \tag{41-7}
$$

式中 $m_{\mathrm{prev}}, \ell_{\mathrm{prev}}, \mathbf{a}_{\mathrm{prev}}$ 为截至上一块的运行最大值、归一化分母与未归一输出累加器，$m_{\mathrm{blk}} = \max(\mathbf{s}_{\mathrm{blk}})$ 为当前块打分最大值，$\alpha_{\mathrm{scale}} \in (0, 1]$ 为旧账缩放修正因子，$\tilde{\mathbf{p}}_{\mathrm{blk}}$ 为当前块以新最大值 $m_{\mathrm{new}}$ 平移后的指数权重，$\mathbf{V}_{\mathrm{blk}}$ 为当前块值矩阵，$\mathbf{o}$ 为全部块扫完后的最终精确注意力输出。

**为何永不重读旧块却丝毫不差？** 把修正因子乘进上一块的指数项即可一行消元：$\alpha_{\mathrm{scale}} \cdot \exp(\mathbf{s}^{(1)} - m_{\mathrm{prev}}) = \exp(m_{\mathrm{prev}} - m_{\mathrm{new}})\exp(\mathbf{s}^{(1)} - m_{\mathrm{prev}}) = \exp(\mathbf{s}^{(1)} - m_{\mathrm{new}})$——旧基准 $m_{\mathrm{prev}}$ 精确相消，所有历史块瞬间无缝换算到统一的新基准 $m_{\mathrm{new}}$ 下！

**30 秒纯整数 `30` 心算例（与 `G30` 内核完全一致）**：取 4 个打分 $\mathbf{s} = [0, \ln 2, 0, \ln 4]$（对应指数权重为整数 `[1, 2, 1, 4]`，总和 `8`）与值向量 $\mathbf{v} = [10, 20, 30, 40]$。全局精确结果一眼口算：$(1\times 10 + 2\times 20 + 1\times 30 + 4\times 40) / 8 = 240 / 8 = \mathbf{30}$。按 `block_size = 2` 拆成两块流式扫描：

1. **第 1 块**（$\mathbf{s}^{(1)} = [0, \ln 2],\ \mathbf{v}^{(1)} = [10, 20]$）：最大值 $m_1 = \ln 2$，相对权重 $[e^{-\ln 2}, e^0] = [1/2, 1]$，分母 $\ell_1 = 3/2$，分子 $a_1 = (1/2)\times 10 + 1\times 20 = 25$。
2. **第 2 块**（$\mathbf{s}^{(2)} = [0, \ln 4],\ \mathbf{v}^{(2)} = [30, 40]$）：新最大值 $m_2 = \max(\ln 2, \ln 4) = \ln 4$，旧账缩水因子 $\alpha_{\mathrm{scale}} = e^{\ln 2 - \ln 4} = 1/2$；本块相对权重 $[e^{-\ln 4}, e^0] = [1/4, 1]$（和为 $5/4$）。
3. **一步合并**：新分母 $\ell_2 = (1/2)\times(3/2) + 5/4 = 3/4 + 5/4 = \mathbf{2}$，新分子 $a_2 = (1/2)\times 25 + \bigl((1/4)\times 30 + 1\times 40\bigr) = 12.5 + 47.5 = \mathbf{60}$，最终输出 $o = 60 / 2 = \mathbf{30}$。

**零 GPU 内核实跑对拍（[`codes/kernels/g30_flash_online_softmax.py`](../codes/kernels/g30_flash_online_softmax.py)）**：实跑 `run_demo()` 同时检验了纯整数心算、2D 分块前向与工程中最容易爆 `NaN` 的**全 `-inf` 掩码行**。在流式因果或滑动窗边界中，某查询行可能被全部屏蔽；若直接计算 `(-inf) - (-inf)` 会立即引发 IEEE-754 `NaN` 与 `RuntimeWarning`，内核通过先判 `np.isfinite(m_prev)` 与 `safe_m_new` 实现严密防护。

| `G30` 实跑核验项 | 测试配置 | 实测精确结果 | 工程门禁结论 |
|---|---|---|---|
| **纯整数 `30` 心算对拍** | `s=[0, ln2, 0, ln4], v=[10,20,30,40], block_size=2` | 输出 **`30.0`**，绝对误差 **`0.0`** | 与全局手算严格一致 |
| **2D 分块 Flash vs 全量参考** | `(N_q=24, N_k=32, d_k=16, d_v=16)`，`block_q=6, block_k=7` | 最大绝对误差 $< 10^{-12}$（双精度浮点机器精度，约 `2 ulp`） | 达到双精度机器极限等价 |
| **全 `-inf` 掩码行防护** | 第 0 行整行置 `-np.inf`，第 1..23 行因果掩码 | 第 0 行范数 **`0.0`**，`NaN = 0`，`Inf = 0` | 零 `RuntimeWarning`，免疫空窗崩塌 |

<a name="sec-41-3-2"></a>

### 41.3.2 `G31` 音频内容哈希 Prefix Caching、三段冻结槽与 5 步打断原子回滚

纯文本的 Prefix Caching 只需对整数 Token ID 序列做哈希；但把这套机制直接搬到音频大模型上，立刻会踩中一个隐蔽大坑：**前端重采样或浮点 STFT 在不同批次、不同 CUDA 归约顺序下会产生 `1e-6` 级浮点舍入抖动——直接对 `float32` 波形或音频编码器输出隐态做字节哈希，Prefix Cache 命中率会直接跌回 `0%`！**

![图 22-SVG-1：E→P→D 三阶段物理分离、确定性 int16 音频内容哈希 Prefix Caching 与 5 步原子打断回滚全景](../figures/svg/svg_v3_v3_09_epd_prefix_rollback.svg)

*图 22-SVG-1 完整串起全模态服务的数据与状态闭环：左侧 `E → P → D` 池化分离音频编码、分块 Prefill 与实时解码，右侧自上而下依次为 `BLAKE3` 确定性 `int16` 音频 Prefix Caching、`< 15 ms` 5 步原子打断回滚状态机与 32 路并发显存对比条（`96.00 GiB` vs `27.0 GiB`）。*

正确工程方案是**两层确定性锚定**：① 在客户端或网关入口统一将音频锁定为确定性 **`int16` PCM**（或离散 Codec Token ID 序列），按 `block_size = 16` 个音频 Token 对应的物理块切分，使用 **`BLAKE3` / `SHA-256`** 计算链式内容哈希 `hash_i = H(hash_{i-1} | modality | payload_bytes)`——既让不同用户的相同系统提示共享物理页（引用计数 `+1`），又确保同一逻辑槽位上哪怕仅差一个采样点的不同音频绝对分配到不同物理页、零跨会话串扰；② 在多轮长对话中引入**三段式分代冻结槽**破解“降维转写 vs 缓存击穿”死结——**槽 1 `Pinned Anchor`**（永不驱逐的系统提示、Attention Sink 与 Top-5 活跃工具前缀）、**槽 2 `Frozen Compacted Summary Block`**（只读冻结区，多轮 `100%` 命中 Prefix Cache，仅在尾槽越过高水位如 `3,500 tok` 时按 `12.5×` 批量压缩并入）、**槽 3 `Live Audio Tail`**（最近 2–3 轮高保真音频特征，保留副语言并支持毫秒级回滚）。

在计算长对话全栈显存时，须严格衔接[第 12 章 §12.5](18_omni-backbone-multicodebook-tmrope.md)建立的唯一单源账本，确保每一字节零偏差。标准全注意力层的 KV 显存为：

$$
\mathrm{VRAM}_{\mathrm{KV}} = 2 \cdot L_{\mathrm{lyr}} \cdot n_{\mathrm{kv}} \cdot d_k \cdot b_{\mathrm{dtype}} \cdot T \cdot B_{\mathrm{batch}} \tag{41-8}
$$

式中 $L_{\mathrm{lyr}}$ 为注意力层数，$n_{\mathrm{kv}}$ 为每层 KV 头数，$d_k$ 为单头维度，$b_{\mathrm{dtype}}$ 为单元素字节宽（FP8 取 `1 B`，BF16/FP16 取 `2 B`），$T$ 为单路上下文总Token数，$B_{\mathrm{batch}}$ 为并发路数。而对现代 `3:1` 混合架构（如 `32` 层 = `24` 层 Gated DeltaNet + `8` 层全 GQA），线性循环层的定长白板态满足带定向擦写项的递推式：

$$
\mathbf{S}_t = \alpha_t\,\mathbf{S}_{t-1}\!\bigl(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\bigr) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k} \tag{41-9}
$$

式中 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ 为第 $t$ 步的循环状态矩阵，$\alpha_t \in (0, 1)$ 为遗忘门控衰减，$\beta_t \in (0, 1)$ 为定向写入步长，$\mathbf{k}_t \in \mathbb{R}^{d_k}$ 与 $\mathbf{v}_t \in \mathbb{R}^{d_v}$ 为归一化键与值向量。由于遗忘衰减 $\alpha_t$ 叠加斜向投影 $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 使状态转移在数值上不可逆，用户打断时不能像 KV Cache 那样直接把尾部切片一删了之——必须在推理期每隔 `500 ms` 留存一份环形状态快照（$K_{\mathrm{snap}} = 8$ 份覆盖 `4.0 s` 打断窗）。

下表把 **32 路并发、60 分钟通话** 的全 GQA 视听/音频显存账与 `3:1` 混合状态快照压缩账严格对拍闭合（全部维度前提显式透明）：

| 显存账目与精确前提（`32` 路并发，`60 min` 通话） | 单路占用 | `32` 路总占用 | 与基线对比及工程意义 |
|---|---:|---:|---|
| **Audio Encoder 环形状态池**（`left=16, chunk=4, right=2`） | `18.0 MiB` | **`0.56 GiB`** | 严格 $O(1)$；把硬切片 WER `13.6%` 救回 `5.1%` |
| **全 GQA 未降维纯音频 KV**（`8B: 32L, n_kv=8, d_k=128, FP8=64 KiB/tok`，`45,000 tok`） | `2.747 GiB` | **`87.89 GiB`** | 仅纯音频即已突破单卡 `80 GiB` OOM 死线 |
| **全 GQA 未降维音文总 KV**（纯音 `45,000` + 文本与系统 `4,152` = **`49,152 tok`**） | **`3.000 GiB`** | **`96.00 GiB`** | 精确单源对账基准（`49,152 × 64 KiB = 3.000 GiB`） |
| **三段式冻结槽降维 KV**（`Pinned + Frozen Summary + Live Tail`） | `0.38 GiB` | **`12.16 GiB`** | 相对 `96.00 GiB` 压缩 **`7.89×`**，相对纯音压缩 **`7.23×`** |
| **24L DeltaNet `8` 份环形快照（`H=16, d=128, BF16`）** | **`96.00 MiB`** | **`3.00 GiB`** | 与第 12 章 SSOT 精确一致（`H=8 BF16`: `1.50 GiB`；`H=16 FP32`: `6.00 GiB`） |
| **`3:1` 混合未降维总计**（`8L` 全 GQA `24.00 GiB` + `24L` DeltaNet `8` 快照 `3.00 GiB`） | **`0.844 GiB`** | **`27.00 GiB`** | 较 `32L` 全 GQA `96.00 GiB` 压降 **`3.56×`**，与图 22-SVG-1 及第 20 章闭环；叠加三段式冻结槽压缩 `8L` GQA 后进一步压至 **`~6.04 GiB`** |
| **动态 Top-5 工具前缀 + Talker KV / WOLA 工作区** | — | **`2.11 GiB`** | 工具前缀 `0.05 GiB` 跨路共享 + Talker/WOLA `2.06 GiB` |

当上一章的客户端发来打断边界 `played_ms`（映射至精确 Token 下标 $t_{\mathrm{target}}$），推理引擎执行 **5 步原子打断回滚协议（总恢复耗时 `< 15 ms`）**：

1. **Step 1（摘除调度锁边界）**：`abort(req_id)` 瞬间将请求移出 Continuous Batching 活跃批，锁死目标回滚步 $t_{\mathrm{target}}$。
2. **Step 2（截断 PagedAttention 尾页并回退 RadixTree 引用计数）**：释放 $t_{\mathrm{target}}$ 之后所有完整物理 KV 页回空闲池（半满尾页仅下调 `slot_len`），递减对应前缀节点引用计数。
3. **Step 3（命中最近 DeltaNet 快照）**：在环形快照缓冲中选出满足 $t_{\mathrm{snap}} \le t_{\mathrm{target}}$ 的最大快照点 $t_{\mathrm{snap}}$。
4. **Step 4（仅重放极短残余步差）**：装载 $\mathbf{S}_{t_{\mathrm{snap}}}$ 后，仅对残余区段 $t_{\mathrm{snap}}+1 \dots t_{\mathrm{target}}$（不足 `500 ms`）执行前向重放，彻底避免无快照下从第 0 秒重算 60 分钟历史长达 `4.8 s` 的灾难。
5. **Step 5（驱逐过期快照与 WOLA 无爆音淡出）**：清除 $t > t_{\mathrm{target}}$ 的旧快照，清空 Thinker→Talker 环形队列并对声码器施加 `5–10 ms` 余弦淡出后立即接续新轮次推理。

**零 GPU 内核与微玩具双重实跑对拍（[`g31_paged_prefix_async_prefill.py`](../codes/kernels/g31_paged_prefix_async_prefill.py) + [`toy18_deltanet_rollback_and_transport.py`](../codes/toys/toy18_deltanet_rollback_and_transport.py)）**：

| 核验模块与运行命令 | 实测条件 | 实跑精确读数 | 核验结论 |
|---|---|---|---|
| **`G31` 音频内容哈希 Prefix Cache** | 两会话共享系统提示 + 仅末采样点不同的 `int16` 音频块（`[10,20,30,40]` vs `[10,20,30,99]`） | 系统页共享（峰值引用计数 **`2`**）、音频页严格隔离（零串扰）、释放后泄露页 **`0`** | 既享前缀复用又杜绝跨会话串音 |
| **`G31` 异步 Chunked Prefill 混跑** | 在线 Decode 遇突发 `192 tok` 长音频 Prefill（步预算 `64`、块上限 `48`） | 共 `10` 步中 `4` 步混跑，在线 Decode 最大步间隔严格等于 **`1`** | 零停顿保护实时解码节拍 |
| **`G31` DeltaNet 5 步快照回滚** | 总长 `T=24`，快照步幅 `4`，回滚至 `t_target=19` | 恢复自 `t_snap=16`，仅重放 **`3`** 步；与从头全算状态与输出误差均精确 **`0.0`** | 数学严格无损、算力降幅随对话线性放大 |
| **`toy18` 无快照僵尸回声对比** | `toy18 --verify` 与 `--break no_snapshot` | 有快照 5 步重放误差 **`0.00e+00`**；无快照脏态残差高达 **`1.414`**（僵尸回声）；精确核验 **`96.0 MiB/路`** 与 32 路 **`3.00 GiB`** | 与第 12 章 SSOT 及 `G31` 账本分毫不差 |

<a name="sec-41-3-3"></a>

### 41.3.3 `G32` 精确无损投机解码（Speculative Decoding）拒绝采样证明

回到 §41.1.1 的带宽墙矛盾：低并发 Decode 每吐 1 个Token就要把几十 GiB 权重全搬一遍，而一次并行验证 $\gamma + 1$ 个位置的耗时几乎和单步相同。**投机解码**（Leviathan et al., 2023; Chen et al., 2023）与内置 **MTP（多Token预测）头** 让轻量草稿模型 $q$ 先快速起草 $\gamma$ 步，再由目标大模型 $p$ 在一次前向里并行批改——关键问题是：**如何用拒绝采样保证最终输出的概率分布与纯跑目标大模型 $p$ 在数学上 100% 严格等价、零质量妥协？**

对草稿提议的Token $x \sim q(\cdot)$，令接受概率为 $\alpha(x) = \min\bigl(1,\, p(x) / q(x)\bigr)$；若被拒绝，则从归一化正残差分布 $p_{\mathrm{res}}(x) \propto \max\bigl(0,\, p(x) - q(x)\bigr)$ 中重采样。总接受率为 $\bar{\alpha}_{\mathrm{acc}} = \sum_v q(v)\alpha(v) = \sum_v \min\bigl(q(v), p(v)\bigr)$，由此总拒绝概率恰好等于正残差分布的归一化分母 $Z_{\mathrm{res}} = \sum_v \max\bigl(0, p(v) - q(v)\bigr) = 1 - \bar{\alpha}_{\mathrm{acc}}$！于是对词表中任意Token $x$，最终输出边缘概率满足三行恒等式：

$$
\begin{aligned}
P_{\mathrm{out}}(x) &= \underbrace{q(x)\,\min\!\left(1,\, \frac{p(x)}{q(x)}\right)}_{\text{accepted directly}} + \underbrace{\bigl(1 - \bar{\alpha}_{\mathrm{acc}}\bigr)\,\frac{\max\!\bigl(0,\, p(x) - q(x)\bigr)}{1 - \bar{\alpha}_{\mathrm{acc}}}}_{\text{rejected and resampled from } p_{\mathrm{res}}} \\
&= \min\!\bigl(q(x),\, p(x)\bigr) + \max\!\bigl(0,\, p(x) - q(x)\bigr) \equiv p(x)
\end{aligned} \tag{41-10}
$$

式中 $p(x)$ 与 $q(x)$ 分别为目标大模型与草稿模型对Token $x$ 的概率分布，$\bar{\alpha}_{\mathrm{acc}}$ 为单步期望总接受率，$P_{\mathrm{out}}(x)$ 为经过拒绝与残差重采样后的实际输出边缘概率。注意分情况验证极端点：当 $q(x) = 0$ 时第一项为 `0`、第二项直接给出 $p(x)$（实现代码须在除法前防护 `q > 0` 防除零警告）；当 $p \equiv q$ 时拒绝率为 `0`、全部直接接受。进一步，对草稿长度 $\gamma$ 且各步近似独立接受率 $\bar{\alpha}_{\mathrm{acc}} \in [0, 1)$ 的块验证，每轮期望产出Token数与净加速比（扣除草稿相对耗时 $\gamma_{\mathrm{cost}}$）为：

$$
\mathbb{E}[L_{\mathrm{emit}}] = \sum_{j=0}^{\gamma} \bar{\alpha}_{\mathrm{acc}}^j = \frac{1 - \bar{\alpha}_{\mathrm{acc}}^{\gamma + 1}}{1 - \bar{\alpha}_{\mathrm{acc}}}, \qquad
S_{\mathrm{spec}} = \frac{1 - \bar{\alpha}_{\mathrm{acc}}^{\gamma + 1}}{(1 - \bar{\alpha}_{\mathrm{acc}})(1 + \gamma\,\gamma_{\mathrm{cost}})} \tag{41-11}
$$

式中 $\gamma$ 为草稿预写步数，$\mathbb{E}[L_{\mathrm{emit}}]$ 为单次验证（含最后一步免费奖励或重采样Token）的期望输出Token数，$\gamma_{\mathrm{cost}}$ 为草稿单步相对主模型的耗时比，$S_{\mathrm{spec}}$ 为净加速比。

**30 秒 3 词表手算与 `G32` 内核实跑对拍（[`codes/kernels/g32_speculative_exact_sample.py`](../codes/kernels/g32_speculative_exact_sample.py)）**：设目标分布 $p = [0.5, 0.3, 0.2]$、草稿分布 $q = [0.2, 0.6, 0.2]$：
- 各词接受概率 $\alpha = [\min(1, 0.5/0.2),\ \min(1, 0.3/0.6),\ \min(1, 0.2/0.2)] = [1.0,\ 0.5,\ 1.0]$；
- 直接接受贡献 $\min(q, p) = [0.2, 0.3, 0.2]$，故总接受率 $\bar{\alpha}_{\mathrm{acc}} = \mathbf{0.7}$，总拒绝概率 `0.3`；
- 正残差 $\max(0, p - q) = [0.3, 0.0, 0.0]$，归一化可得 $p_{\mathrm{res}} = \mathbf{[1.0, 0.0, 0.0]}$；
- 最终输出边缘 $[0.2, 0.3, 0.2] + 0.3 \times [1.0, 0.0, 0.0] = \mathbf{[0.5, 0.3, 0.2]} \equiv p$！

实跑 `g32_speculative_exact_sample.py::run_demo()` 核验结果：解析边缘与目标 $p$ 最大绝对误差精确为 **`0.0`**；`4,000` 次蒙特卡洛抽样经验频率 `[0.493, 0.30725, 0.19975]`（经验接受率 `0.704`，与 $p$ 最大偏差仅 `0.00725`）；当草稿块长 $\gamma = 4$、$\bar{\alpha}_{\mathrm{acc}} = 0.7$ 时，由式 `(22-11)` 算得每步期望产出 **`2.7731`** 个Token。在离散语音码本上，纯索引严格匹配接受率仅约 `0.35`（净加速仅 `1.03×`），引入**声学相似群（ASG，`arXiv:2511.13732`）**归组听感等价码字后接受率跃升至 `0.78`、净加速达 **`2.18×`**；同路线还延伸至静音提前起草 **`Speculative Listening`**（`arXiv:2611.06982`，`95.3%` 静音块免改写，发言块提速 `2.6–2.8×`）与特征级 **`EAGLE-ASR`**（`arXiv:2610.13506`，Whisper 提速 `1.9×`）。

> **失效边界**：当并发路数拉高跨入计算受限区（$M > M^*$），或草稿模型遭遇方言/专业领域漂移致 $\bar{\alpha}_{\mathrm{acc}} < 0.4$ 时，额外验证算力会拖慢整机吞吐；线上引擎须随实时并发与滑动接受率动态开关投机解码。

---

<a name="sec-41-4"></a>

## 41.4 三子系统异构量化铁律与 4 项音频量化退化强制探针门禁

完成了云端服务解耦与回滚，接下来解决开篇第二场事故——为什么全模型一键 4-bit 量化让词错率几乎不动，却把合成人声毁成刺耳金属蜂鸣与擦音沙噪？本节完整继承三子系统异构量化的数值机理，并确立上线前必须全部亮绿灯的 **4 项音频量化退化强制探针门禁**。

<a name="sec-41-4-1"></a>

### 41.4.1 `6B + 5 - CF` 心算律、Hessian 异构分配与 `Snake` 激活悬崖

均匀量化如同拿粗糙木尺替代游标卡尺：INT8 有 `255` 个对称刻度，INT4 只剩 `15` 个对称刻度 $\{-7,\dots,+7\}$。对位宽 $B \ge 2$，对称量化、专治 ReLU 单侧激活的非对称仿射量化以及信噪比速算律为：

$$
\begin{aligned}
\widehat{\mathbf{X}}_{\mathrm{sym}} &= \Delta_{\mathrm{sym}}\,\mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{sym}}} \right\rceil, -q_{\max}, q_{\max}\right), \qquad
\widehat{\mathbf{X}}_{\mathrm{asym}} = \Delta_{\mathrm{asym}}\!\left[\mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{asym}}} \right\rceil + z_p, 0, 2^B - 1\right) - z_p\right], \\
\mathrm{SQNR}_{\mathrm{dB}} &= 10\log_{10}\!\left(\frac{\sum_j x_j^2}{\sum_j (\hat{x}_j - x_j)^2}\right) \approx 6.02\,B + 4.77 - \mathrm{CF}_{\mathrm{dB}}
\end{aligned} \tag{41-12}
$$

式中 $\Delta_{\mathrm{sym}} = \max|\mathbf{X}| / (2^{B-1} - 1)$ 与 $\Delta_{\mathrm{asym}} = (x_{\max} - x_{\min}) / (2^B - 1)$ 为对称与非对称步长，$z_p$ 为整数零点，$\mathrm{SQNR}_{\mathrm{dB}}$ 为量化信噪比，$\mathrm{CF}_{\mathrm{dB}}$ 为信号波峰因数（工程速算口诀记作 `6B + 5 - CF`）。这条 5 秒心算律一眼看穿人声为何天生惧怕低比特：标准正弦波 $\mathrm{CF}_{\mathrm{dB}} \approx 3\ \mathrm{dB}$，8-bit 可得 $48 + 5 - 3 = \mathbf{50\ \mathrm{dB}}$（`toy10` 实测 `49.95 dB` vs 理论 `49.92 dB`）；而真实语音强元音冲顶、轻擦音贴地，$\mathrm{CF}_{\mathrm{dB}}$ 高达 **`12–18 dB`**，压到 INT4（$B=4$）时信噪比瞬间塌至 $24 + 5 - 18 = \mathbf{11\ \mathrm{dB}}$！

更关键的是，不同网络层的损失曲率（Hessian 对角迹 $\bar{H}_l$）相差上千倍：LLM 骨干冗余内层像平缓草地，而紧贴 `24 kHz` 波形输出、背后连着 $1920\times$ 上采样放大器的声码器末层像陡峭悬崖。每增加 `1 bit` 位宽可使量化方差缩小为 `1/4`（$\Delta\mathcal{L}_l \propto \bar{H}_l \cdot 4^{-B_l}$），因此在全局平均比特预算 $\bar{B}$ 下，最优策略永远是从草地层抽血补贴悬崖层（固定平均 `8 bit` 时，把均匀 `[8,8,8,8]` 改为异构 `[4,4,8,16]` 可把总失真砍低 `1.89×`）：

$$
\min_{\{B_l\}} \sum_{l=1}^{L_{\mathrm{lyr}}} \Delta\mathcal{L}_l(B_l) \qquad \text{s.t.}\qquad \frac{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l B_l}{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l} \le \bar{B} \tag{41-13}
$$

式中 $L_{\mathrm{lyr}}$ 为总层数，$N_l$ 与 $B_l$ 分别为第 $l$ 层参数量与位宽，$\Delta\mathcal{L}_l(B_l)$ 为该层量化引起的损失增量，$\bar{B}$ 为平均比特上限。

![图 22-SVG-2：GPU 微架构 Roofline 量化分流、三子系统灵敏度边界与 4 项音频量化强制探针门禁](../figures/svg/svg_v3_v3_10_quant_4probes_roofline.svg)

*图 22-SVG-2 将硬件微架构量化分流（`sm_80 / sm_89 / sm_120`）、三子系统异构边界与 4 项音频量化强制探针画在同一张门禁全景图上，构成模型发版前的量化验收总纲。*

沿着三子系统逐一核验量化安全边界，可以清楚看到三块模块的耐压程度存在数量级差异。

**子系统一 · Thinker 语言骨干（抗压，但存在“词义盲点”）**：云端按微架构选 `BF16 / W4A16 Marlin (sm_80)` 或 `FP8 (sm_89/90)`，端侧可用 `Q4_K_M` 甚至 `1.6-bit` 三值打包（5 个 $\{-1,0,+1\}$ 权重有 $3^5 = 243 \le 256$ 种组合无损塞入 `1 B`，`KittenTTS 2` 1.7B 整包仅约 `492 MB`）。消峰手段方面，可辅以 **QuaRot**（`arXiv:2404.00456`）Hadamard 正交旋转、**SpinQuant**（`arXiv:2405.16406`）学习旋转阵与 **KIVI**（`arXiv:2402.02750`）非对称 2-bit KV 压缩（Key 按通道、Value 按 Token）。但务必警惕**词义盲点**（`arXiv:2609.26823`）：`Qwen2-Audio` 6-bit 混合量化下 FLEURS 翻译仅差 `-0.13 chrF`，而 RAVDESS 情感识别却显著跌去 **`-3.71 pp`**（`70.1% → 66.4%`）。

**子系统二 · 音频编码器（激活红线卡死 `W4A8`，不可降至 `W4A4`）**：Conformer-L QAT（`arXiv:2203.15952`）证实 LibriSpeech `test-other` 在 FP32 与 `W4A8` 下同稳在 **`4.4%`**，一旦激活降成 INT4（`W4A4`）立刻飙升至 **`8.2%`**（`+3.8 pp`）；Whisper-small PTQ（`arXiv:2511.08093`）同样表明动态 INT8 省容 `-57%` 无损而粗 4-bit 在噪声下显著退化（试听组 B 对照：[W4A8 安全档](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) SI-SDR `23.2 dB` vs [W4A4 崩塌档](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) SI-SDR `7.1 dB`）。

**子系统三 · 编解码器解码端与声码器（`Snake` 激活悬崖，不可采用粗暴 INT4）**：BigVGAN（`arXiv:2206.04658`）等声码器在恒等映射上叠加周期激活 `Snake` 还原人声谐波：

$$
\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x) = x + \frac{1}{\alpha_{\mathrm{snk}}}\sin^2(\alpha_{\mathrm{snk}} x), \qquad
\frac{\mathrm{d}}{\mathrm{d}x}\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x) = 1 + \sin(2\alpha_{\mathrm{snk}} x), \qquad
\frac{\mathrm{d}^2}{\mathrm{d}x^2}\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x) = 2\alpha_{\mathrm{snk}}\cos(2\alpha_{\mathrm{snk}} x) \tag{41-14}
$$

式中 $x$ 为激活标量，$\alpha_{\mathrm{snk}} > 0$ 为周期频率参数。高频通道取 $\alpha_{\mathrm{snk}} = 5.0$ 时，4-bit 仅 `0.05` 的舍入偏差经二阶曲率 $2\alpha_{\mathrm{snk}}$ 放大后不仅斜率翻倍，还会凭空注入占原误差 `25%` 的二倍频杂散谐波，穿过上采样链变成尖锐的金属蜂鸣。

Meta 的 **`T-Mimi`**（`arXiv:2601.20094`）分层 QAT 实验锁定了端侧极限压缩的唯一安全解（全精度参考 PESQ-WB `3.21`）：全 4-bit 体积 `19.5 MiB` 但 PESQ 暴跌至 **`2.32`**（SI-SDR `15.8 dB`）；全 8-bit 体积 `38.9 MiB`、PESQ `2.74`；唯有将前 10 层压 8-bit、**强制保护末两层与波形输出头为 FP32**（`65.5 MiB`，减容 `-58%`），才能把 PESQ 救回 **`2.99`（50k）/ `3.16`（收敛）**、SI-SDR 拉至 **`19.6 dB`**，且在 Galaxy S22 上单 `80 ms` 块仅耗 **`4.4 ms`**（`RTF = 0.055`）。

![图 22-6：全模态三子系统共享精度横轴异构量化安全区间与实测退化对照](../figures/fig126_concept_hetero_quant_3subsystems.png)

*图 22-6 在统一精度横轴上标出 Thinker 骨干、音频编码器与声码器三类子系统的安全量化边界，并在右栏对照展示 T-Mimi 末两层 FP32 保护的 PESQ 恢复与 LLM 6-bit 量化的情感盲点（RAVDESS `-3.71 pp`）。*

![图 22-7：三子系统异构量化消融对照（LLM 词义盲点、编码器 W4A8 vs W4A4 与 T-Mimi 末两层保护）](../figures/fig61_ch12_hetero_quant_tmimi.png)

*图 22-7 三栏并排验证三子系统铁律：骨干重在防情感盲点，编码器严守激活 8-bit 底线，仅占 1%–6% 权重的声码器默认守住 FP16/FP32 或采用 T-Mimi 末层保护。*

<a name="sec-41-4-2"></a>

### 41.4.2 4 项音频量化退化强制探针门禁（联动实跑 `toy10`）

纯文本量化看困惑度（PPL）就能放行；音频大模型一旦只看字面 WER，必然漏放“四声发扁、齿擦音糊掉、底噪蜂鸣、情绪被熨平”四类致命劣化。凡经过量化、导出（ONNX/TRT/GGUF/MLX/NPU）或蒸馏的模型，上线前必须逐项通过以下 **4 项音频量化退化强制探针门禁**：

| 强制探针编号与名称 | 物理退化机理与测试母源 | 强制放行量化门禁红线 | 联动实测与听诊锚点 |
|---|---|---|---|
| **探针 1 · 声调 $f_0$ 偏移与长流数值漂移探针** | 汉语四声基频轮廓对低频相位与状态累积误差极度敏感 | 四声 $f_0$ RMSE 增幅 **`<= 5 Hz`**；`60 s` 连续流导出 vs FP32 参考隐态余弦 **`>= 0.999`** 且末秒/首秒误差比 `< 2×` | 防 ONNX/TRT 流式缓存隐式漂移与声调变平 |
| **探针 2 · 高频擦音 `/s/ /sh/ /x/` 频谱畸变探针** | `4–8 kHz` 清擦音能量远低于元音，易跌入粗步长死区；母源 [`broadcast_sibilant_zh.wav`](../assets/audio/v2/scenes/broadcast_sibilant_zh.wav)（4–8 kHz 占 `35.7%`） | 中英混说 `MER` 相对增幅 **`<= +0.3 pp`**；声码器/Talker `4–8 kHz` 高频滚降偏差 **`<= 1.5 dB`** | 组 B 编码器 `W4A8` vs `W4A4` 与 `toy10` 高频窗实测 |
| **探针 3 · 静音底噪蜂鸣与离群死区探针** | 离群强元音通道撑大逐张量量化步长，抹零弱通道并经 `Snake` 注入金属蜂鸣 | `> 2.8 kHz` 擦音归零率 **`< 5%`**；静音段高频杂散底噪抬升 **`<= 2.0 dB`**；实听零可闻金属嗡鸣 | 组 A 声码器试听（SI-SDR `34.7 vs 7.4 dB`）+ **联动 `toy10` 实跑** |
| **探针 4 · 副语言情绪衰减与 15 分钟热稳态探针** | 韵律分量贴近量化边界触发“词义盲点”；移动端 NPU 持续满载易因热节流降频断音 | 反讽/情绪识别掉点 **`<= 1.0 pp`**；声纹 `ΔEER <= +0.10 pp`；端侧连续 `15 min` 压测 `P95 RTF < 0.85` 且零内存泄漏 | 防 `Qwen2-Audio` `-3.71 pp` 情感掉点与手机发热破拍 |

**联动实跑 `toy10_int4_vocoder_buzz.py` 精确数值对拍**：在仓库根目录运行 `.venv/bin/python codes/toys/toy10_int4_vocoder_buzz.py --verify` 与 `--break per_tensor_int4`（直接读取中文密集齿擦音母源 `broadcast_sibilant_zh.wav`），可得两组完全可复现的实测结果：

- **数学自验（`--verify`）**：正弦波对称 INT8 实测 SQNR **`49.95 dB`**（与式 `22-12` 理论值 `49.92 dB` 偏差 `< 0.05 dB`）；含 `15×` 离群通道矩阵的逐通道 INT4 相对逐张量 INT4 带来 **`+9.62 dB`** 增益，而逐张量 INT4 使弱通道归零率飙升至 **`99.8%`**。
- **真实中文齿擦音母源压测（`--break per_tensor_int4`）**：逐张量 INT4 导致全带 SQNR 跌至 `11.7 dB`、**`> 2.8 kHz` 擦音归零率高达 `93.2%`**（高频 SQNR 崩至 **`+9.2 dB`**）；改用逐通道 INT4 后全带升至 `18.7 dB`（`> 2.8 kHz` 拉回 `+17.7 dB`）；再叠加高频 FP32 尾层保护，`> 2.8 kHz` SQNR 直接跃升至 **`+40.5 dB`**，彻底消除蜂鸣与擦音糊团。

读者可试听组 A 真实女声衍生对拍：[FP32 参考](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav) → [内 INT8 尾 FP32](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) → [全 INT4 蜂鸣反例](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav)（试听前请调低音量）。

<a name="sec-41-4-3"></a>

### 41.4.3 `[★★ 进阶选读]` 少步流匹配蒸馏与长音频 `SPAR-K` 周期刷新

量化之外，生成端与理解端还有两把正交加速手术刀。在生成端，新一代**少步流匹配蒸馏**代表路线包括 `Shortcut`（`arXiv:2410.12557`）、`MeanFlow`（`arXiv:2505.13447`）与免 JVP `IntMeanFlow`（`arXiv:2510.07979`），它们把弯曲的 ODE 轨迹拉直，将原本 `16–32 NFE` 的流匹配推理压至 **`2–4 NFE` 甜点区**，使 `RTF` 从超载 `1.28` 降至 `0.08`（`12.5×` 实时）。

另一条免教师路线是拉格朗日自蒸馏 `LSD`（`arXiv:2505.18825`），该机制驱动 100M 参数的 `Kyutai Pocket-TTS`（`arXiv:2509.06926`）在端侧双核 CPU 上达到 `6×` 实时。读者可试听组 C 实测对拍：[16 步参考](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) vs [2 步朴素 Euler 崩塌 `-19.7 dB`](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) vs [2 步 MeanFlow 蒸馏 `+18.9 dB`](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav)。

![图 22-8：少步流匹配蒸馏在 1–32 NFE 下的感知质量保持曲线与 80 ms 帧移流式 RTF 预算对照](../figures/fig62_ch12_fewstep_distill_nfe.png)

*图 22-8 左栏示意标准 OT-CFM 与三类少步蒸馏路线在 `1–32 NFE` 下的 UTMOS 代理走势，突出 `2–4 NFE` 生产甜点区；右栏按 `80 ms` 帧移与 `3.2 ms/NFE` 核算流式 RTF，表明 `32 NFE`（`RTF = 1.28`）已跨过实时红线。*

在长音频理解端，剪枝减负沿时间、缓存与深度三条轴展开：时间轴预剪枝有 `Triage`（`arXiv:2609.38878`）与辅音跳变筛选 `AudioTETRIS`（`arXiv:2610.13600`）；缓存轴有分层保留方案 `AudioKV`（`arXiv:2604.06694`，32 层前 12 层留 `25%`、后 20 层留 `60%` 省 **`53.1%`** 显存）；深度轴则由 **`SPAR-K`**（`arXiv:2603.09215`）通过周期刷新消除早退漂移。

`SPAR-K` 每隔 $P$ 帧强制跑满全深层将早退漂移按 $\kappa_{\mathrm{ref}}$ 复位、其余 $P-1$ 帧浅层早退按衰减率 $\lambda_{\mathrm{kv}}$ 累积单步误差 $\delta_{\mathrm{sh}}$，其稳态峰值漂移闭式解为：

$$
e_{\mathrm{peak}}^* = \frac{\delta_{\mathrm{sh}}\bigl(1 - \lambda_{\mathrm{kv}}^{P-1}\bigr)}{(1 - \lambda_{\mathrm{kv}})\bigl(1 - \kappa_{\mathrm{ref}}\lambda_{\mathrm{kv}}^{P-1}\bigr)} \tag{41-15}
$$

式中 $e_{\mathrm{peak}}^*$ 为周期稳态峰值漂移，$P$ 为全深刷新周期，$\lambda_{\mathrm{kv}}$ 为单步 KV 漂移衰减率，$\delta_{\mathrm{sh}}$ 为浅层单步注入误差，$\kappa_{\mathrm{ref}}$ 为全深复位系数。取 $\lambda_{\mathrm{kv}}=0.94, \delta_{\mathrm{sh}}=0.06, \kappa_{\mathrm{ref}}=0.08$：从不刷新时漂移爬向 `1.0`，而每 $P=4$ 帧刷新一次可把峰值漂移牢牢锁死在 `0.18`（压低 **`5.5×`**）并省下 **`37.5%`** 层算力。

![图 22-9：长音频时间轴动态 token 剪枝对比与深度轴 SPAR-K 周期全深刷新防漂移曲线](../figures/fig63_ch12_dynamic_token_pruning.png)

*图 22-9 左栏对照时间轴动态剪枝与均匀降采样的代理准确率走势，75% 剪枝率下 `AudioTETRIS` 与 `Triage` 仅分别下降 `1.7 pp` 和 `2.6 pp`；右栏验证深度轴 `SPAR-K`（$P = 4$）将早退漂移峰值压低 `5.51×` 同时节省 `37.5%` 层计算量。*

<details data-pdf-mode="open-compact">
<summary>[数学深潜] Tier 3：少步流匹配蒸馏恒等式（IntMeanFlow / LSD）与 AudioKV 分层压缩比</summary>

1. **MeanFlow 区间均速恒等式（正向流时间 $\tau = 0 \to 1$）**：对 $(\tau_{\mathrm{dst}}-\tau_{\mathrm{src}})\mathbf{u} = \int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}\,\mathrm{d}s$ 关于起点 $\tau_{\mathrm{src}}$ 求偏导得 $\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\bigl(\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}\bigr)$；`IntMeanFlow` 用有限差分积分均速省去高显存 JVP 反向传播；`LSD` 直接令端到端流映射 $\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}}$ 满足终点自洽偏微方程 $\partial_{\tau_{\mathrm{dst}}}\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}} = \mathbf{v}(\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}}, \tau_{\mathrm{dst}})$。
2. **`AudioKV` 分层显存保留比**：$\frac{M_{\mathrm{AudioKV}}}{M_{\mathrm{full}}} = \frac{L_{\mathrm{sh}}\rho_{\mathrm{sh}} + (L_{\mathrm{lyr}} - L_{\mathrm{sh}})\rho_{\mathrm{dp}}}{L_{\mathrm{lyr}}}$，代入 $L_{\mathrm{lyr}}=32, L_{\mathrm{sh}}=12, \rho_{\mathrm{sh}}=0.25, \rho_{\mathrm{dp}}=0.60$ 得 `(3 + 12)/32 = 46.875%`（净省 `53.1%` 缓存显存）。

</details>

---

<a name="sec-41-5"></a>

## 41.5 端侧 6 条推理部署链对比、滑窗 RoPE 平移与交互实验台

当全模态模型走出机房、装进个人电脑、平板、手机或车载芯片（内存 `3–32 GiB`、功耗数瓦至数十瓦）时，真正的工程分水岭在于运行时工具链选型、流式状态显式导出、无限长对话不 OOM 以及防 NPU 静默回落 CPU。

<a name="sec-41-5-1"></a>

### 41.5.1 端侧 6 条主流推理部署链全景对照

下表系统横评生产界落地最广的 **6 条端侧推理部署链**，逐条标明目标硬件、图导出核心关口与音频专属避坑红线（各工具链完整导出命令与脚本归口 Layer-2 [HB-04 §3 & §5](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-3)）：

| 端侧部署链 | 主力目标硬件与代表模型 | 导出与图优化关键关口 | 量化配比与第一避坑红线 |
|---|---|---|---|
| **1. `llama.cpp` / `whisper.cpp`** *(`llama.cpp-omni`)* | PC / Mac / 单卡 GPU（`MiniCPM-o 4.5`、`Qwen2.5-Omni`、Whisper） | 五路独立 GGUF 切分 + 三线程异步流水 + 滑窗 `llama_memory_seq_add(-N_disc)` | Thinker `Q4_K_M / Q6_K`，**Audio Encoder 与声码器强锁 `F16 / Q8_0`**；漏移 RoPE `40 s` 后必然乱码 |
| **2. `ONNX Runtime`** *(CPU / DirectML / CoreML)* | 笔记本 CPU、轻量服务端（`Silero/TEN-VAD`、`Zipformer`、`ReDimNet2`、`Smart-Turn v3`） | **流式状态显式 I/O 化**（避免隐式成员态）+ 复数 STFT 拆纯实数矩阵乘 + 锁线程数 | 编码器用 Dynamic INT8 / QDQ；必验流式分块 vs 离线整段 `max_abs_diff < 1e-4` |
| **3. `ExecuTorch`** *(PyTorch 原生端侧)* | 手机 / 嵌入式 `<= 3 GiB`（`T-Mimi`、轻量语音模型） | PyTorch 静态图导出直连 XNNPACK / CoreML / QNN / Vulkan Delegate | 适配 `T-Mimi` 末两层 FP32 混合精度；提前校验静态形状防频谱算子回落 CPU |
| **4. `MLX` *(Apple Silicon)*** *(`mlx-audio`)* | Apple Silicon Mac（M1–M4 统一内存 `16–128 GiB`） | 统一内存零 CPU↔GPU 拷贝 + Metal 融合算子 + 首帧 Shader 预热（消 `2 s` 冷启） | `tok/s ≈ 0.75 × BW / Active_GiB`；主干 `4-bit group=64`，声学前端/Codec 保 `FP16`（ANE 偏好 FP16/INT8） |
| **5. `LiteRT / NNAPI`** *(含 `LiteRT-LM` / 移动端)* | Android 旗舰 SoC（骁龙 Hexagon / 天玑 APU）与浏览器 WebGPU（`Gemma 3n/4`、`Moonshine`） | NPU Delegate 卸载固定静态图 + `PLE` 词表外置省内存至 `1.5–3.0 GiB` + 温度 `> 42°C` 热节流降级 | 移动端 `W4A8 / W4A16`；谨防 NPU 量化表在极小静音帧溢出爆响；WebGPU 严控 `1–2 GiB` 配额 |
| **6. `TensorRT-LLM` / `TRT-Edge-LLM`** | NVIDIA `A800 sm_80` / `L4 sm_89` / Jetson Orin & Thor | 三元组 `OptimizationProfile(min, opt, max)` + **CUDA IO Binding** 消 `20 ms` 拷贝税 | `sm_80` 禁原生 FP8、为 `LayerNorm / GroupNorm / Pow` 设 FP32 白名单；声纹余弦须 `>= 0.9995` |

<a name="sec-41-5-2"></a>

### 41.5.2 `llama.cpp-omni` 三线程流水与双水位滑窗 RoPE 逆旋转左移

以 `llama.cpp-omni` 为代表的 9B 端侧全双工部署，通过**三线程异步流水**（`llm_thread` ∥ `tts_thread` ∥ `t2w_thread` + 打断信号 `break_event`）把稳态输出节拍从串行总和压至最慢单级耗时：

$$
T_{\mathrm{serial}} = T_{\mathrm{LLM}} + T_{\mathrm{TTS}} + T_{\mathrm{T2W}}, \qquad
T_{\mathrm{pipe}} = \max\!\bigl(T_{\mathrm{LLM}},\, T_{\mathrm{TTS}},\, T_{\mathrm{T2W}}\bigr), \qquad
G_{\mathrm{pipe}} = \frac{T_{\mathrm{serial}}}{T_{\mathrm{pipe}}} \tag{41-16}
$$

式中 $T_{\mathrm{LLM}}, T_{\mathrm{TTS}}, T_{\mathrm{T2W}}$ 分别为语言主干、声学 LM 与声码器单块耗时，$T_{\mathrm{serial}}$ 与 $T_{\mathrm{pipe}}$ 为串行总耗时与三线程流水稳态节拍，$G_{\mathrm{pipe}}$ 为流水吞吐加速比（例如 `240 + 140 + 110 = 490 ms` 流水后节拍 `240 ms`，净提速 `2.04×`）。

为支持无限长本地对话不触发 OOM，端侧维护**双水位滞回驱逐**（永久锚定前 $N_{\mathrm{keep}}$ 个系统与音色锚点；上下文越过 `4,000` 高水位即整块弹出最老的多模态单元 $N_{\mathrm{disc}} = 600$ 退回 `3,500` 以下）。驱逐旧 KV 后，**必须对所有幸存键同步左乘 RoPE 逆旋转矩阵 $\mathbf{R}(-N_{\mathrm{disc}})$**（即调用 `llama_memory_seq_add(..., -N_disc)`），利用正交旋转群不变性精确保持新查询与幸存键之间的相对距离：

$$
\begin{aligned}
\bigl\langle \mathbf{R}(m - N_{\mathrm{disc}})\mathbf{q},\; \mathbf{R}(n - N_{\mathrm{disc}})\mathbf{k} \bigr\rangle
&= \mathbf{q}^\top \mathbf{R}(m - N_{\mathrm{disc}})^\top \mathbf{R}(n - N_{\mathrm{disc}})\,\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}(n - m)\,\mathbf{k} = \bigl\langle \mathbf{R}(m)\mathbf{q},\; \mathbf{R}(n)\mathbf{k} \bigr\rangle
\end{aligned} \tag{41-17}
$$

式中 $\mathbf{q}, \mathbf{k}$ 为查询与键向量，$m, n$ 为驱逐前的原始位置索引，$N_{\mathrm{disc}}$ 为单次驱逐的旧Token数，$\mathbf{R}(\cdot)$ 为正交 RoPE 旋转矩阵。若只搬移 KV 显存却漏做逆旋转左移，新槽位坐标前移后相对距离瞬间反转，短短几十秒内注意力就会彻底崩盘。

![图 22-10：llama.cpp-omni 三线程异步流水线甘特图与 4000/3500 双水位滑动 KV 及 RoPE 左移机制](../figures/fig127_concept_llamacpp_omni_sliding_kv.png)

*图 22-10 左栏拆解 `LLM / Talker / Token2Wav` 三线程经双队列重叠执行将稳态单块节拍从 `490 ms` 压至 `240 ms` 的流水甘特图；右栏展示触达 `4,000` 高水位驱逐旧块后，保留 Sink 锚点并调用 `llama_memory_seq_add` 执行 RoPE 逆旋转左移的全过程。*

![图 22-11：端侧全模态内存与延迟全景及 llama.cpp-omni 4000/3500 双水位滑窗 KV 锯齿控制](../figures/fig64_ch12_edge_llamacpp_ram_latency.png)

*图 22-11 左栏标出手机 `4 GiB` 红线（`T-Mimi 65.5 MiB`、`Pocket-TTS 0.25 GiB`、`Gemma 3n/4 2.2–3.1 GiB`）与桌面 `16 GiB` 线（9B 端侧全双工约 `9.8–10.6 GiB`）；右栏直观对照无驱逐 OOM 红线与 `4000 → 3500` 双水位锯齿绿线。*

<a name="sec-41-5-3"></a>

### 41.5.3 交互微模拟器联动：Lab 6 与 Sim 19

下面两枚离线双语交互实验室均已在仓库中就绪，读者可直接在浏览器内亲手验证本章的全部显存墙、量化蜂鸣与 `200 ms` 延迟闭合账本：

1. **Lab 6（[lab06_quantization_vram_spatial.html](../assets/readme/lab/lab06_quantization_vram_spatial.html)）**：默认加载 **`TAB 6A`（三子系统异构量化、显存与重尾峰度 $\kappa$）**，可直接点击一键反例按钮 **“反例 A · 全 INT4 声码器与合成蜂鸣（6A）”** 亲耳听诊金属蜂鸣，并切换 `α=1 高斯 (κ≈3)`、`α=7 重尾 (图 87)`、`α=12 极端离群 (κ≈77)` 三档峰度，以及 `KittenTTS 2`、`TensorRT-Edge-LLM`、`SGLang-Omni v0.3.0` 与 `MediaTek NeuroPilot` 四组云边部署预设；切换至 `TAB 6B` 可延展体验 4 通道 FOA 空间声场。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1" data-sim-title="Lab 6 互动微模拟器：三子系统异构量化、显存与重尾峰度实验室">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 6 三子系统异构量化、显存与重尾峰度实验室（默认 TAB 6A）
      <span class="sim-embed-sub">点击“反例 A · 全 INT4 声码器与合成蜂鸣（6A）”试听崩塌，并切换峰度 κ 与四大云边部署预设实时算账</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

2. **Sim 19（[sim19_serving_rl_step_sandbox.html](../assets/readme/lab/sim19_serving_rl_step_sandbox.html)）**：默认打开 **推理服务模块（Serving）**，提供 4 组一键预设——**`预设 1：稳态低延迟 188 ms + FP8-E4M3`**、**`预设 2：Ch14 Case-06 精确 200 ms 闭合`**（对应本章 Case-06）、**`预设 3：高并发 B=96 + W4A16-AWQ 保护`** 与 **`预设 4：BF16 + B=72 撞击 80 GiB 显存墙`**，并配有 7 段串联耗时滑块、精度切换（`BF16` / `FP8-E4M3` / `W4A16-AWQ` / `Naive-INT4`）、异常值通道与并发滑块，以及快捷反例 **`反例 A：7 段拥堵 268 ms（击穿 200 ms 红线）`** 与 **`反例 B：Naive-INT4 + 6% 异常通道（死区抹零崩塌）`**（另一页签承载卷四 GRPO 复合裁判沙盒）。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim19_serving_rl_step_sandbox.html?embed=1" data-sim-title="Sim 19 互动微模拟器：200 ms 推理延迟预算与异常值量化沙盒">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim 19 200 ms 推理延迟预算、异常值量化与显存墙沙盒
      <span class="sim-embed-sub">一键切换 Case-06 200 ms 闭合、B=96 W4A16 保护与 BF16 B=72 撞墙预设，拖动 7 段延迟与异常值滑块实测红线</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim19_serving_rl_step_sandbox.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-41-6"></a>

## 41.6 失效边界总表、内核复现剧本与核心练习题干

<a name="sec-41-6-1"></a>

### 41.6.1 本章核心机制失效边界速查表

| 核心机制 | 一句话可证伪失效边界 | 工程补救或替代路径 |
|---|---|---|
| **单看平均 `RTF` 或 WAV 头 `TTFB`** | 平均 `RTF = 0.91` 遭遇单次尖峰仍滚出 3 块延迟雪球；44 B WAV 头掩盖 `204 ms` 静默 | 仅认首帧可播 PCM `TTFA`，锁稳态 `RTF <= 0.70` 并考核 $\mathrm{Goodput}_{\mathrm{SLO}}$ |
| **`sm_80` 强启原生 FP8 / `cu130`** | Ampere `A800/A100` 缺原生 FP8 张量核，软件反量化反致吞吐倒退或轮子 ABI 报错 | `sm_80` 严守 `BF16` 或 `W4A16/W8A16 Marlin`，`sm_89/90` 用 FP8，`sm_120` 用 NVFP4 |
| **无状态硬切音频编码器** | `200 ms` 无状态硬切片令 WER 从 `4.8%` 恶化至 `13.6%` | 每路常驻 `18.0 MiB` 因果卷积 + 滑窗环形状态池（32 路仅 `0.56 GiB`） |
| **浮点隐态直接做 Prefix 哈希** | 重采样/STFT `1e-6` 舍入差异令音频 Prefix Cache 命中率跌回 `0%` | 入口归一为确定性 `int16` PCM 并按 `BLAKE3 / SHA-256` 链式哈希块 |
| **无快照回滚 Gated DeltaNet** | 遗忘门导致循环态不可逆，60 min 通话打断被迫重算耗时 `4.8 s` | 每 `500 ms` 存 8 份快照（`96.0 MiB/路` / 32 路 `3.00 GiB`），5 步回滚 `< 15 ms` |
| **高并发算力受限区硬开投机解码** | 并发跨过 $M^*$ 或 $\bar{\alpha}_{\mathrm{acc}} < 0.4$ 时并行验证反拖慢整机吞吐 | 依据实时并发与滑动接受率动态启停；语音码本叠加 ASG 归组校验 |
| **全模型统一逐张量 INT4** | 中文齿擦音 `> 2.8 kHz` 归零率飙至 `93.2%`，声码器 `Snake` 触发高频金属蜂鸣 | 三子系统异构量化 + 强制通过 §41.4.2 全部 4 项音频量化探针门禁 |
| **滑窗驱逐旧 KV 漏移 RoPE** | 幸存键位置坐标失配反转相对距离，端侧长通话 `40 s` 后输出彻底乱码 | 同步调用 `llama_memory_seq_add(..., -N_disc)` 对幸存键执行式 `(22-17)` 逆旋转 |

<a name="sec-41-6-2"></a>

### 41.6.2 零 GPU 内核与微玩具复现剧本及练习题干（E22-01 ～ E22-08）

> **一键实跑核验（全部纯 CPU 秒级跑通，与正文数值 100% 对拍）**：
>
> ```bash
> # 1. 实跑 G30（在线 Softmax 整数 30 与全 -inf 保护）、G31（Prefix 哈希/Chunked Prefill/DeltaNet 回滚）、G32（无损投机采样）
> .venv/bin/python -c "import json; from codes.kernels import g30_flash_online_softmax as g30, g31_paged_prefix_async_prefill as g31, g32_speculative_exact_sample as g32; print(json.dumps([g30.run_demo(), g31.run_demo(), g32.run_demo()], indent=2))"
>
> # 2. 实跑 Toy 10（中文齿擦音逐张量 INT4 93.2% 归零 vs FP32 尾层 +40.5 dB）与 Toy 18（DeltaNet 8 快照 96 MiB/路与无快照僵尸回声）
> .venv/bin/python codes/toys/toy10_int4_vocoder_buzz.py --verify && .venv/bin/python codes/toys/toy10_int4_vocoder_buzz.py --break per_tensor_int4
> .venv/bin/python codes/toys/toy18_deltanet_rollback_and_transport.py --verify && .venv/bin/python codes/toys/toy18_deltanet_rollback_and_transport.py --break no_snapshot
> ```
>
> 本章完整习题解析与非循环验证断言独立收编于《卷七》独立习题册 `ex22`。

<div id="q-e22-01"></div>

1. **`E22-01`（`A800 sm_80` vs `H100` Roofline 拐点与并发短板）**：分别用式 `(22-1)`–`(22-3)` 计算 `1×A800-80GB`（BF16 `312 TFLOPS / 2.039 TB/s`）与 `H100 SXM` 在 $M = 1, 32, 256$ 下的算术强度与利用率，并核对 `30B-A3B MoE` 在 `A800 W4A16 Marlin` 下的带宽墙与显存墙短板。

<div id="q-e22-02"></div>

2. **`E22-02`（延迟雪球与 `Goodput_SLO` 核算）**：给定 8 块 `80 ms` 帧移耗时 `[65, 70, 155, 62, 60, 58, 60, 60] ms`，求平均 `RTF`、每块相对播放死线的迟到量，以及消除全部断音所需的最小客户端抖动缓冲增量。

<div id="q-e22-03"></div>

3. **`E22-03`（`E → P → D` 隐态带宽墙与 `VoxServe` 切分）**：用式 `(22-5)` 计算 `64` 路 `25 Hz`、$d_{\mathrm{think}} = 3584$、BF16 跨池隐态传输带宽；结合式 `(22-6)` 说明为何 `116/16 SM` 失衡切分会拖垮整卡吞吐。

<div id="q-e22-04"></div>

4. **`E22-04`（`G30` 安全在线 Softmax 与空行防护）**：对 $\mathbf{s} = [0, \ln 2, \ln 2, \ln 8], \mathbf{v} = [12, 24, 36, 48]$ 按 `block_size = 2` 手算在线 Softmax 递推表，并说明 [`g30_flash_online_softmax.py`](../codes/kernels/g30_flash_online_softmax.py) 如何消除全 `-inf` 掩码行的 `RuntimeWarning`。

<div id="q-e22-05"></div>

5. **`E22-05`（`G31` 32 路 `96.00 GiB` 全 GQA 账与 `3.00 GiB` DeltaNet 快照对账）**：用式 `(22-8)` 验证 `32L, n_kv=8, d_k=128, FP8` 在 `49,152 tok` 下单路精确等于 `3.000 GiB`；再核验 `24L DeltaNet, H=16, d=128, BF16` 8 份快照为何精确等于 `96.00 MiB/路`（32 路 `3.00 GiB`），若改 `H=16 FP32` 显存变为多少？

<div id="q-e22-06"></div>

6. **`E22-06`（`G32` 无损投机解码证明与临界加速比）**：设 $p = [0.6, 0.2, 0.2], q = [0.3, 0.5, 0.2]$，手算 $\alpha(x)$、$\bar{\alpha}_{\mathrm{acc}}$ 与 $p_{\mathrm{res}}$ 并验证式 `(22-10)`；若 $\gamma = 4, \gamma_{\mathrm{cost}} = 0.15$，求使 $S_{\mathrm{spec}} > 1$ 的最低接受率门槛。

<div id="q-e22-07"></div>

7. **`E22-07`（三子系统异构量化与 4 项探针实操）**：用式 `(22-12)` 与 `(22-14)` 解释为何真实语音（$\mathrm{CF}=16\ \mathrm{dB}$）与 `Snake`（$\alpha_{\mathrm{snk}}=5$）不能承受逐张量 INT4；对比 `toy10` 在逐张量 INT4、逐通道 INT4 与加 FP32 尾层三档下的高频 SQNR 跳变。

<div id="q-e22-08"></div>

8. **`E22-08`（端侧 6 工具链选型与 RoPE 左移验证）**：为一款 `8 GiB` 统一内存笔记本与一台 Android 旗舰手机分别选择端侧部署链并写出量化配比；用式 `(22-17)` 证明驱逐 $N_{\mathrm{disc}} = 600$ Token后同步左移为何严格保持原注意力分数。

> **卷三收官接力棒 → 卷四（预训练、后训练与音频强化学习）**：至此，卷三从可插拔流式发声接口、声学物理与弱网传输、全双工对话架构、语音智能体生产工程一路打通至云边流式推理服务与毫秒级回滚，完成了整条实时交互全栈工程闭环。从下一章（第 23 章）起，我们将进入卷四，揭开百万小时多模态数据工程、全模态预训练、偏好对齐与音频强化学习的底层面纱。

---

## 延伸阅读与核心文献

1. **Roofline 模型、FlashAttention 与 Serving 引擎底座**：Williams, S., Waterman, A., & Patterson, D. (2009), *Roofline: An Insightful Visual Performance Model for Multicore Architectures* (CACM); Dao, T. et al. (2022/2023), *FlashAttention & FlashAttention-2*; Kwon, W. et al. (2023), *PagedAttention (vLLM)* (`arXiv:2309.06180`); Zheng, L. et al. (2024), *RadixAttention (SGLang)* (`arXiv:2312.07104`); Kamahori, K. et al. (2026), *VoxServe: Streaming-Centric Serving System for Speech Language Models* (`arXiv:2602.00269`).
2. **投机解码与混合线性注意力回滚**：Leviathan, Y. et al. (2023), *Fast Inference from Transformers via Speculative Decoding* (ICML 2023); Chen, C. et al. (2023), *Accelerating Large Language Model Decoding with Speculative Sampling*; Yanuka, M. et al. (2025), *PCG Speculative Decoding in Speech* (`arXiv:2511.13732`); Bian, Y. et al. (2026), *Speculative Listening* (`arXiv:2611.06982`); Zhang, S. et al. (2026), *EAGLE-ASR* (`arXiv:2610.13506`); Yang, S. et al. (2025), *Gated Delta Networks* (`arXiv:2412.06464`).
3. **三子系统异构量化、消峰与声码器保护**：Lee, S.-g. et al. (2023), *BigVGAN* (`arXiv:2206.04658`); Wu, H. et al. (Meta, 2026), *T-Mimi* (`arXiv:2601.20094`); Ding, S. et al. (2022), *4-Bit Conformer QAT* (`arXiv:2203.15952`); Söhler, A. et al. (2025), *Quantizing Whisper-small* (`arXiv:2511.08093`); Geng, M. et al. (2026), *Qwen2-Audio Quantization Case Study* (`arXiv:2609.26823`); Ashkboos, S. et al. (2024), *QuaRot* (`arXiv:2404.00456`); Liu, Z. et al. (2024/2025), *KIVI* (`arXiv:2402.02750`) & *SpinQuant* (`arXiv:2405.16406`).
4. **少步流匹配蒸馏与长音频动态剪枝**：Frans, K. et al. (2024), *Shortcut Models* (`arXiv:2410.12557`); Geng, Z. et al. (2025), *MeanFlow* (`arXiv:2505.13447`); Wang, W. et al. (2025), *IntMeanFlow* (`arXiv:2510.07979`); Boffi, N. M. et al. (2025), *LSD* (`arXiv:2505.18825`); Rouard, S. et al. (2025), *CALM & Pocket-TTS* (`arXiv:2509.06926`); Park, K. et al. (2026), *Triage* (`arXiv:2609.38878`); Sajid, S. et al. (2026), *AudioTETRIS* (`arXiv:2610.13600`); Huang, H.-Y. et al. (2026), *SPAR-K* (`arXiv:2603.09215`); Wang, Y. et al. (2026), *AudioKV* (`arXiv:2604.06694`).
5. **全模态代表模型与端侧运行时**：Qwen Team (2025–2026), *Qwen2.5-Omni* (`arXiv:2503.20215`), *Qwen3-Omni* (`arXiv:2509.17765`) & *Qwen3-TTS* (`arXiv:2601.15621`); Google DeepMind (2026), *Gemma 4 Technical Report* (`arXiv:2607.02770`); OpenBMB (2026), *MiniCPM-o 4.5* (`arXiv:2604.27393`) & `llama.cpp-omni`.
