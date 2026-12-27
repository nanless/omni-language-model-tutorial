# 第 14 章 · 流式推理引擎、少步蒸馏、异构量化与端侧部署

🌐 **简体中文** ｜ [English](../chapters_en/14_streaming-serving-edge.md)

> **预计阅读耗时**：核心主干（§14.1～§14.3、§14.5）约 **45 分钟**；含少步蒸馏与动态剪枝（§14.4）及动手实验约 **75 分钟**。
>
> **LLM 工程师快速差分通道**：如果你已熟悉纯文本 LLM 的 vLLM、PagedAttention、Continuous Batching 与 CUDA Graph，这些基础设施全部可直接复用，但把语音与全模态模型搬上线时，有四道语音专属暗礁会直接炸掉延迟或音质——① **延迟口径换了**：平均实时率必须按“新增帧移时长 $D_{\mathrm{hop}}$”算，不能除滑窗总长，且 `TTFA` 必须量到首帧可播 PCM，防 44 字节 WAV 文件头假首包；② **同卡互相踩踏**：语言模型卡在显存带宽墙、声码器卡在计算墙，单卡混跑必须做 SM 空间切分或跨卡三池解耦；③ **一刀切 4-bit 会破音**：声码器只占全栈 `1%～6%` 权重，一旦跟着压成全 INT4 立刻爆出刺耳高频金属蜂鸣，必须走三子系统异构量化；④ **端侧滑窗要拧回 RoPE 角度**：长对话驱逐老 KV 后漏做后缀角度左移，注意力相位会瞬间错乱。直接带着这四条差异往下读即可。

把 [第 12 章](12_multimodal-sft-and-preference.md) 与 [第 13 章](13_audio-reinforcement-learning.md) 微调对齐好的高分全模态模型真正搬进生产机柜和手机芯片，往往是一场接连撞墙的通关之旅。本章用一份**“从一台 H100 到一部手机的通关优化日记”**串起全链路四步跃迁：

- **Step 0（单路裸跑撞带宽墙，[§14.1](#sec-14-1)）**：把 7B 模型放上标称近千 TFLOPS 的 H100 做单路实时语音对话，实测矩阵计算单元利用率竟然只有 **`0.3%`**；
- **Step 1（批处理 + FP8 撞 `96 路` VRAM 墙，[§14.1.2–§14.1.4](#sec-14-1-2)）**：把并发拉满并切到 FP8 与 MoE，带宽账本算出能跑 `368` 路，真实显存却在 **`96` 路**先爆 OOM，同时单次调度尖峰滚出连续断音雪球；
- **Step 2（跨卡解耦与单卡 SM 切分压 p99，[§14.2](#sec-14-2)）**：拆分 Thinker/Talker/声码器副本池，或在单张 H100 内把 `132` 个 SM 划成 `100/32` 双车道加全卡紧急车道，把 `200 ms` 零卡顿吞吐从 `4 req/s` 拉到 `44 req/s`；
- **Step 3（搬上手机踩全 INT4 金属蜂鸣坑 → 三子系统异构量化铁律，[§14.3](#sec-14-3)）**：一刀切 4-bit 量化让声码器发出刺耳嗡鸣、让编码器把“四十四只石狮子”的齿擦音糊成沙噪，最终确立“骨干可压、编码器保 8-bit 激活、声码器死守 FP16/FP32”的异构铁律，再借少步蒸馏（[§14.4](#sec-14-4)）与端侧滑窗 RoPE 平移（[§14.5](#sec-14-5)）在有限内存内跑通无限长实时对话。

配套交互与零 GPU 代码：三套纯 NumPy 核心核位于 [`kv_cache_vram.py`](../codes/chapters/ch13/core/kv_cache_vram.py)、[`hetero_quantization.py`](../codes/chapters/ch13/core/hetero_quantization.py) 与 [`consistency_pruning_toy.py`](../codes/chapters/ch13/core/consistency_pruning_toy.py)；浏览器互动沙盒为 [**Lab 6：异构量化声码器试听与显存并发计算器**](../assets/readme/lab/lab06_quantization_vram_spatial.html)；完整引擎与芯片历史对照归档于 [`ecosystem.html#tab-ops`](../site/ecosystem.html#tab-ops) 与研究手册 [`HB-04 §5`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-5)。

### 本章核心符号速查

| 符号 | 含义与工程角色 | 单位 / 典型范围 |
|---|---|---|
| $P_{\max},\; B_{\mathrm{HBM}},\; I,\; I^*$ | 硬件峰值算力、HBM 带宽、算术强度与 Roofline 拐点 | `TFLOPS`、`TB/s`、`FLOP/B` |
| $M,\; B,\; S_{\mathrm{step}},\; C_{\max}$ | 单步总步长 $B\cdot S_{\mathrm{step}}$、并发路数、步长与实时并发上限 | 正整数、路数 |
| $W_{\mathrm{bytes}},\; K_{\mathrm{tok}},\; \eta_{\mathrm{bw}}$ | 单步活跃权重字节、单 token 全层 KV 字节与有效带宽利用率 | `B`、`KiB`、$(0,1]$ |
| $D_{\mathrm{hop}},\; \mathrm{TTFA},\; \mathrm{ICL}_i$ | 音频帧移时长、首帧可播 PCM 到达延迟与相邻块到达间隔 | `ms` |
| $\alpha,\; K,\; \gamma,\; S_{\mathrm{spec}}$ | 投机解码单步接受率、草稿长度、草稿耗时比与有效加速比 | $[0,1)$、正整数、$>0$ |
| $\Delta_B,\; \mathrm{CF},\; \mathrm{SQNR}_{\mathrm{dB}}$ | $B$ 比特均匀量化步长、信号波峰因数与量化信噪比 | 实数、`dB`、`dB` |
| $\alpha_{\mathrm{snk}}$ | BigVGAN `Snake` 周期激活频率参数（区别于接受率 $\alpha$） | 正实数（常用 `5.0`） |
| $P,\; \lambda_{\mathrm{kv}},\; \delta_{\mathrm{sh}},\; \kappa_{\mathrm{ref}}$ | `SPAR-K` 刷新周期、漂移衰减、浅层注入与全深复位系数 | 正整数、$(0,1)$、$>0$ |
| $N_{\mathrm{keep}},\; N_{\mathrm{disc}},\; \mathbf{R}(\cdot)$ | 端侧滑窗永久保留前缀、单次驱逐量与 RoPE 正交旋转矩阵 | token 数、正交矩阵 |

---

<a name="sec-14-1"></a>

## 14.1 Step 0 → Step 1：从 H100 `0.3%` 利用率到撞上 `96 路` VRAM 墙

纯文本 LLM 的推理是“一次 Prefill、再逐词 Decode”的单轨循环；全模态语音模型则是一张多速率有状态流式图：16～24 kHz 连续波形先过因果编码器，在 12.5～50 Hz 下汇入 Thinker 与 Talker 双脑，再经声码器逐块吐回 24 kHz 波形。先把第一天上线最反直觉的现象算明白：为什么顶级显卡跑单路语音对话几乎全在空转？

<a name="sec-14-1-1"></a>

### 14.1.1 Step 0 的当头一棒：10 秒算清 `0.3%` 利用率

把一块 H100 想象成一座巨型厨房：矩阵计算单元（Tensor Core）是大厨挥刀切菜的速度（约 **`1,000 TFLOPS`**），高带宽显存（HBM3）是从冷库往灶台运食材的唯一走廊（约 **`3.3 TB/s`**）。每运来 `1` 字节食材，厨房需要做多少次计算才不让大厨闲着？用纯整数心算一眼得出显卡算力拐点 $I^*$：

$$
I^* \approx \frac{1{,}000\ \mathrm{TFLOPS}}{3.3\ \mathrm{TB/s}} \approx 300\ \mathrm{FLOP/B}
$$

式中 $I^*$ 为算力顶与带宽顶的交点。这就是显卡的“饱腹线”：每搬 `1` 字节数据至少要做 `300` 次浮点运算，大厨才能满载运转。现在看看单路实时语音解码（$B=1$）在干什么：一个 FP16 权重占 `2` 字节，每次和激活相乘加只做 `2` 次浮点运算（1 乘 1 加），算术强度只有 **`2 ÷ 2 = 1 FLOP/B`**！

拿单路实测强度除以硬件饱腹线：**`1 ÷ 300 ≈ 0.3%`**。这就是 Step 0 单路裸跑的真相——显卡超过 `99.6%` 的算力都在灶台边干等食材，瓶颈彻底锁死在 HBM 带宽墙。与之相反，用户说完一整段话进入 **Prefill** 阶段时，上千个 token 共享同一遍权重搬运，算术强度轻松破千，厨房瞬间切入算力满载区。

<a name="sec-14-1-2"></a>

### 14.1.2 Roofline 方程与 Step 1：批处理 + FP8 撞上 `96 路` VRAM 墙

把上面的厨房心算写成精确方程：显卡可达算力 $P_{\mathrm{att}}(I)$ 受算力顶 $P_{\max}$ 与供货顶 $I \cdot B_{\mathrm{HBM}}$ 两块天花板夹击，交点即为拐点 $I^*$（`E14-01`）：

$$
P_{\mathrm{att}}(I) = \min\!\left(P_{\max},\; I \cdot B_{\mathrm{HBM}}\right), \qquad I^* = \frac{P_{\max}}{B_{\mathrm{HBM}}} \tag{14-1}
$$

式中 $P_{\max}$ 为硬件峰值算力、$B_{\mathrm{HBM}}$ 为显存峰值带宽、$I$ 为算术强度、$I^*$ 为两者交点拐点、$P_{\mathrm{att}}(I)$ 为实际可达算力上界。对并发路数 $B$、单步步长 $S_{\mathrm{step}}$（总步长 $M = B \cdot S_{\mathrm{step}}$）的线性投影 $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$，总运算量为 $2 M d_{\mathrm{in}} d_{\mathrm{out}}$，总流量由读权重 $b_w d_{\mathrm{in}} d_{\mathrm{out}}$ 与读写激活 $b_a M(d_{\mathrm{in}}+d_{\mathrm{out}})$ 组成，分子分母同除 $M d_{\mathrm{in}} d_{\mathrm{out}}$ 得算术强度：

$$
I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{2 M d_{\mathrm{in}} d_{\mathrm{out}}}{b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a M (d_{\mathrm{in}} + d_{\mathrm{out}})} = \frac{2}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{out}}} + \dfrac{1}{d_{\mathrm{in}}}\right)} \tag{14-2}
$$

其中 $d_{\mathrm{in}}, d_{\mathrm{out}}$ 为输入输出隐藏维，$b_w, b_a$ 分别为权重与激活的单元素字节宽（FP16 为 `2 B`、FP8 为 `1 B`）。精确代入 H100 SXM 参数（FP16 峰值 `989 TFLOPS`、带宽 `3.35 TB/s`，拐点 $I_{\mathrm{FP16}}^* = 295.2\ \mathrm{FLOP/B}$）与 $4096\times 4096$ 方阵：单路 $M=1$ 算术强度仅 `1.0 FLOP/B`（利用率 **`0.34%`**）；把批处理拉到 $M=32$ 路并发，权重搬一次服务 32 人，强度升至 `31.5 FLOP/B`（利用率 `10.7%`，仍未脱困）；直到 **$M^* \approx 345$** 才跨过拐点，进入算力饱和平台（切到 FP8 时算力与算术强度同步翻倍，临界步长仍是 `345`）。

于是进入 **Step 1：拉高并发 + 切到 FP8 与 MoE**。算并发上限时盯紧两条账：**活跃权重 $W_{\mathrm{bytes}} = P_{\mathrm{act}} b_w$ 全场共享，每步只搬一次；但每路用户的对话历史互不相同，KV 缓存 $S \cdot K_{\mathrm{tok}}$ 必须乘以路数 $C$**。为赶上编解码帧率 $f_r$（帧移 $D_{\mathrm{hop}} = 1/f_r$），总搬运耗时不能超过单帧时长（`E14-02`）：

$$
t_{\mathrm{step}}(C) = \frac{W_{\mathrm{bytes}} + C \cdot S \cdot K_{\mathrm{tok}}}{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}} \le \frac{1}{f_r} \quad\Longrightarrow\quad C_{\max}^{\mathrm{BW}} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{14-3}
$$

其中 $\eta_{\mathrm{bw}}$ 为有效带宽利用率（典型 `0.75`，H100 有效带宽 `2,512.5 GB/s`），$K_{\mathrm{tok}}$ 为单 token 全层 KV 字节（32 层 8 KV 头 $d_k=128$ 下 FP16 占 `128 KiB`、FP8 占 `64 KiB`）。注意单位统一（按全局约定 `N7`：显存用二进制 `GiB`，带宽用十进制 `GB/s`，`1.00 GiB = 1.074 GB`，混算会凭空多估 `7.4%` 假路数）。核算单卡 80 GiB H100 上 10 分钟音频会话（12.5 Hz 单工取 `8K` 上下文、50 Hz 双轨取 `60K` 上下文）：

| Step 1 部署方案（10 分钟会话，单卡 H100 80 GiB） | 单步活跃权重 / 帧预算 | 单路 KV | 带宽上限 $C_{\max}^{\mathrm{BW}}$ | 80 GiB 容量上限 $C_{\max}^{\mathrm{VRAM}}$ | 真正卡死在哪堵墙 |
|---|---|---|---:|---:|---|
| **7.6B 稠密 FP16 · 12.5 Hz**（8K） | `14.2 GiB` / `201 GB` | `1.00 GiB` | `173` 路 | **`61` 路** | 先撞 **VRAM 容量墙** |
| **30B-A3B MoE FP8 · 12.5 Hz**（8K） | `3.1 GiB` 活跃 / `201 GB` | `0.50 GiB` | **`368` 路** | **`96` 路** | 全专家占 `27.9 GiB`，先撞 **VRAM 墙** |
| **7.6B 稠密 FP16 · 50 Hz 双轨**（60K） | `14.2 GiB` / `50.3 GB` | `7.32 GiB` | **`4` 路** | `8` 路 | 预算砍 `4×`、KV 涨 `7.3×`，撞 **HBM 带宽墙** |

Step 1 的教训立竿见影：换上 3.3B 激活的 MoE + FP8 后，单路耗时从 `6.5 ms` 压到 `1.5 ms`，纯带宽上限飙到 `368` 路；可 30B 全部专家权重仍要常驻显存（`27.9 GiB`），再留 `4 GiB` 框架余量，剩给 KV 的空间只够 $\lfloor(80 - 27.9 - 4) / 0.50\rfloor = \mathbf{96}$ 路！容量规划必须永远取两堵墙的短板 $\min(C_{\max}^{\mathrm{BW}},\, C_{\max}^{\mathrm{VRAM}})$。

![图59 全模态流式推理 Prefill 与 Decode 阶段 Roofline 算术强度及 HBM 带宽并发上限](../figures/fig59_ch12_prefill_decode_roofline.png)

**看懂图 59**：左图 `(a)` 中单路解码红点深陷左下带宽斜坡，`B=32` 紫点虽提速三十倍仍在拐点左侧，只有长音频 Prefill 蓝点踏上右侧算力平台；右图 `(b)` 中 12.5 Hz MoE FP8 绿线带宽上限高达 `368` 路，而 50 Hz 双轨红线跌至 `4` 路，提醒工程团队务必先降帧率、再算双墙短板。

<a name="sec-14-1-3"></a>

### 14.1.3 双流 Thinker–Talker 显存账本：声码器其实只占 `6%`

单流 GQA 的 KV 缓存主公式见[第 1 章 §1.2 式 (1-5)](01_problem-definition.md#sec-1-2)。全模态双系统（如 Qwen3-Omni、MiniCPM-o 4.5）在此基础上拆出两笔增量：一是 Thinker 与 Talker 各自维护不同层数、头数和步长的双套 KV 缓存，加上编码器环形缓冲与声码器工作区；二是四块权重采用不同位宽 $b_u$。记 $M_{\mathrm{total}} = \sum_{u} P_u b_u + M_{\mathrm{KV}}^{\mathrm{think}} + M_{\mathrm{KV}}^{\mathrm{talk}} + M_{\mathrm{enc}} + M_{\mathrm{voc}} + M_{\mathrm{ovh}}$，双脑 KV 统一写作（上标 $^{(\cdot)}$ 依次取 `think` 与 `talk`，`E14-03`）：

$$
M_{\mathrm{KV}}^{(\cdot)} = 2\, L_{\mathrm{lyr}}^{(\cdot)}\, B\, n_{\mathrm{kv}}^{(\cdot)}\, d_k^{(\cdot)}\, S^{(\cdot)}\, b_{\mathrm{kv}} \tag{14-4}
$$

式中因子 `2` 计入 K 与 V 两份张量，$L_{\mathrm{lyr}}^{(\cdot)}, n_{\mathrm{kv}}^{(\cdot)}, d_k^{(\cdot)}, S^{(\cdot)}$ 分别为对应子系统的层数、KV 头数、单头维与上下文步数，$b_{\mathrm{kv}}$ 为 KV 单元素字节宽。拿一台 **9B 端侧全模态单路对话**做一次完整记账（Thinker 8.0B 用 `Q4_K_M`，因每组须存缩放系数，实占 `0.56 B/param`；其余声学模块保 FP16）：

| 显存账目（9B 端侧单路 $B=1$） | 参数 / 结构规模 | 精度 | 占用（`GiB`） | 工程含义 |
|---|---|---|---:|---|
| **Thinker 主干权重** | `8.0B` | `Q4_K_M`（`0.56 B/p`） | `4.17` | 占总权重 `69.1%`，省显存的主战场 |
| **Talker + 编码器权重** | `0.35B + 0.45B` | `FP16` | `1.49` | 守住连续语音前端与声学规划 |
| **声码器权重** | `0.20B` | `FP16` | **`0.37`** | 仅占总权重 **`6.2%`** / 总内存 **`3.8%`** |
| **Thinker + Talker KV** | `36L/8H/8K` + `20L/4H/2K` | `FP16` | `1.16` | 绝大部分 KV 在 Thinker（`1.125 GiB`） |
| **编码/声码工作区与运行缓冲** | 固定滑窗缓冲 | — | `2.50` | 合计权重 `6.04`、运行总计 **`9.70 GiB`** |

这张账本埋下了 Step 3 最关键的经济伏笔：声码器整块保留全精度 FP16 也只吃 `0.37 GiB`（不到总内存的 `4%`），压它成 INT4 省不下几兆内存，却会毁掉整套产品的听感。若通话拉长到 60 分钟（12.5 Hz 约 `45,000` token），全 GQA 的 KV 会涨到 `5.5 GiB`；采用[第 6 章 §6.4.3](06_multistream-omni-architectures.md#sec-6-4-3)的 **3:1 混合注意力**（8 层 GQA + 24 层定长 Gated DeltaNet 循环状态）可把总状态压回 **`1.38 GiB`**（`-75%`），代价是循环状态不能原地驱逐前缀，打断回滚需要存检查点。

<a name="sec-14-1-4"></a>

### 14.1.4 监控骗局与延迟雪球：为何平均 `RTF = 0.91` 依然卡顿

就算并发没超限、监控大盘显示平均 `RTF < 1`，真实用户还是会投诉“听着听着咔哒断音”。生产排障里最常见的两类假象如下（`E14-04`）：

1. **44 字节 WAV 文件头骗局**：服务端在 `14 ms` 就提前把 44 字节的 WAV 文件头冲刷给客户端，HTTP 监控立刻把 `TTFB` 记成 `14 ms` 报喜；其实第一帧可播放 PCM 在 `218 ms` 才到，听众耳朵里白白多了 **`204 ms`** 的无声黑洞。生产验收只认首帧可播 PCM 抵达时刻 **`TTFA`**。
2. **平均 `RTF < 1` 照样滚出延迟雪球**：设新增帧移 $D_{\mathrm{hop}} = 80\ \mathrm{ms}$，定义相邻分块到达间隔 $\mathrm{ICL}_i$、块间抖动均值绝对偏差 $\mathrm{Jitter}_{\mathrm{MAD}}$，以及在首包红线 $T_{\mathrm{SLO}}$ 与零卡顿约束下的有效吞吐 $\mathrm{Goodput}_{\mathrm{SLO}}$：

$$
\mathrm{ICL}_i = t_{\mathrm{arr}, i} - t_{\mathrm{arr}, i-1}, \qquad
\mathrm{Jitter}_{\mathrm{MAD}} = \frac{1}{N - 1}\sum_{i=2}^{N}\bigl|\mathrm{ICL}_i - \overline{\mathrm{ICL}}\bigr|, \qquad
\mathrm{Goodput}_{\mathrm{SLO}} = \frac{\#\{\mathrm{TTFA} \le T_{\mathrm{SLO}} \;\land\; \mathrm{stalls} = 0\}}{T_{\mathrm{window}}} \tag{14-5}
$$

式中 $t_{\mathrm{arr},i}$ 为第 $i$ 块可播音频的到达时刻，$\mathrm{ICL}_i$ 与 $\overline{\mathrm{ICL}}$ 分别为相邻分块到达间隔及其均值，$N$ 为分块总数，$\mathrm{Jitter}_{\mathrm{MAD}}$ 为块间抖动均值绝对偏差，$T_{\mathrm{SLO}}$ 与 $T_{\mathrm{window}}$ 分别为首包红线与统计窗长，$\mathrm{Goodput}_{\mathrm{SLO}}$ 为满足首包与零卡顿约束的有效吞吐。

看一段真实重现的 8 块耗时序列 `[62, 68, 66, 146, 62, 60, 60, 60] ms`（每块帧移 `80 ms`）：平均耗时 `73 ms`，平均 **`RTF = 0.91 < 1`**，表面看着很健康；但第 3 块遭遇一次 `146 ms` 的调度尖峰，不仅自己迟到 `+40 ms` 触发断音，还连累后面本该达标的第 4 块（`62 ms`）和第 5 块（`60 ms`）继续替它背债迟到 `+22 ms` 和 `+2 ms`，直到第 6 块才还清延迟债（加 `45 ms` 客户端抖动缓冲可吸收单次尖峰，但会等额抬高首包）。

```text
时间轴 (ms) : 218    298    378    458    538    618    698    778  <-- 播放死线 (每 80 ms)
块 0~2      : [====] [====] [====]                                   <-- 稳态提前抵达
块 3 (146ms):                   [=========!!尖峰!!=> 498ms (+40ms 断音)]
块 4 (62ms) :                              [====> 560ms (自身达标仍背债 +22ms)]
块 5 (60ms) :                                     [====> 620ms (继续背债 +2ms)]
块 6~7      :                                            [====] [====] (还清延迟债)
```

![图 14-SVG 流式分块延迟雪球与 BigVGAN Snake 量化放大悬崖](../figures/svg/svg_ch14_chunk_snake_cliff.svg)

**看懂图 14-SVG**：上栏 `(a)` 展示持续轻度超载（`RTF = 1.05`）如何每块欠 `4 ms`、在第 20 块击穿 `80 ms` 缓冲区，提醒线上必须留足 `RTF <= 0.70` 安全余量；下栏 `(b)` 提前亮出 Step 3 的声码器 `Snake` 量化放大悬崖，时间轴与波形轴共同锁定流式上线底线。

在低并发带宽受限区（$I \approx 1 \ll 300$），还可借助**编解码器投机解码**白嫖空转的 Tensor Core：轻量草稿模型像学徒先快写 $K$ 步（单步耗时为主模型的 $\gamma$ 倍），主模型把权重搬进厨房一次，顺手并行校验全部 $K+1$ 个位置。设单步独立接受率为 $\alpha \in [0, 1)$，单轮期望接收步数与扣除草稿开销后的净加速比为（`E14-04`）：

$$
\begin{aligned}
S_K &= \mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = \sum_{j=0}^{K}\mathbb{P}(L_{\mathrm{acc}} > j) = \sum_{j=0}^{K}\alpha^j = 1 + \alpha + \alpha^2 + \dots + \alpha^K, \\
(1 - \alpha)S_K &= S_K - \alpha S_K = 1 - \alpha^{K+1} \;\Longrightarrow\; \mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \\
S_{\mathrm{spec}}(\alpha, K, \gamma) &= \frac{\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr]}{1 + K\gamma} = \frac{1 - \alpha^{K+1}}{(1 - \alpha)(1 + K\gamma)}
\end{aligned} \tag{14-6}
$$

式中 $L_{\mathrm{acc}}$ 为单轮投机被接受的步数，$S_K = \mathbb{E}[L_{\mathrm{acc}}]$ 为草稿长度 $K$ 下的期望接收步数，$\alpha \in [0, 1)$ 为单步独立接受率，$\gamma$ 为草稿单步相对主模型的耗时比，$S_{\mathrm{spec}}$ 为扣除草稿开销后的净加速比。

离散语音码本里相邻码字听感几乎无差，传统精确索引匹配接受率只有 $\alpha = 0.35$，取 $K=4, \gamma=0.12$ 时净提速仅 **`1.03×`**（几乎白忙）；采用 **声学相似群（ASG，PCG `arXiv:2511.13732`）**把听感等价的邻近码字归组校验后，接受率跃升至 $\alpha = 0.78$，净提速立刻翻到 **`2.18×`**。同路线还延伸至全双工静音提前起草 **`Speculative Listening`**（`arXiv:2611.06982`，`95.3%` 静音块无改写，发言块提速 `2.6–2.8×`）与特征级 **`EAGLE-ASR`**（`arXiv:2610.13506`，Whisper 提速至 `1.9×`）。注意一旦并发拉高跨入算力受限区，并行校验不再免费，投机解码收益会迅速归零。

---

<a name="sec-14-2"></a>

## 14.2 Step 2：阶段解耦与单卡 SM 空间切分，把 p99 尾延迟摁回红线

Step 1 解决了单路吞吐，但高并发一压上来，p99 尾延迟立刻飙升。根源在于全模态流水线里住着两种脾气截然不同的计算：Thinker 的解码吃 HBM 带宽，而长音频 Prefill 与流匹配声码器吃矩阵算力——把它们塞在同一条串行队列里，一个 `400 ms` 的长音频 Prefill 就像在超市快结通道里横停一辆大推车，把后面几十路 `80 ms` 实时播报的声码帧全堵死。

<a name="sec-14-2-1"></a>

### 14.2.1 三项通用 Serving 底座

> **PagedAttention / Continuous Batching / Chunked Prefill 101 垫脚石**
>
> - **PagedAttention（分页注意力）**：将变长键值缓存切块按页分配，消除显存碎片；
> - **Continuous Batching（持续批处理）**：某路说完立即退队并插入新请求，不等整批最长句；
> - **Chunked Prefill（分块首轮计算）**：把长音频输入切成微块与解码交替执行，打破队头阻塞（HoL）。

无论走跨卡解耦还是单卡切分，生产语音引擎都先打好三块地基：① **分页 KV 与前缀缓存（PagedAttention / RadixAttention）**：把固定系统提示、人设与零样本参考音特征常驻缓存（CosyVoice 单流 P50 首块可由 `220 ms` 压至 `185 ms`）；② **CUDA Graph 静态捕获**：把 Talker 与声码器每毫秒上百条零碎核启动录成静态图，按并发分桶调用，消除 CPU 派发气泡；③ **异步微块交接**：拆掉等整句写完再播的栅栏，每凑齐数帧声学 token 即刻推给下游渲染。

![图 14-ARCH-1：云端全模态流式 Serving 双范式对照（vLLM-Omni / SGLang-Omni / TRT-LLM 三池解耦 vs VoxServe 132-SM 三车道）](../figures/svg/svg_arch_ch14_serving_vllm_sglang_voxserve.svg)

**1-2-1 架构剖析（图 14-ARCH-1）**：全图对照云端严守 `TTFA <= 200 ms` 红线的双范式拓扑。范式 A（`vLLM-Omni / SGLang-Omni / TRT-LLM`）把 Encoder、Thinker 与 Talker/Vocoder 拆进三个物理独立副本池，跨池特征走共享内存（SHM）/NCCL/RDMA 零拷贝并配打断回滚，适合多机百亿模型高并发；范式 B（`VoxServe`）在单卡 H100 `80 GiB` 内用 CUDA Green Contexts 把 `132` 个流多处理器（SM）划为 `100 SM` LM 车道与 `32 SM` Codec 车道，顶部叠加全卡 `132 SM` 紧急抢占车道，将 p99 吞吐从 `4 req/s` 推至 `44 req/s`。结论：单卡显存装得下的 1B–7B 模型优先选单卡空间切分，百亿级跨卡部署选三池解耦，验收一律按首帧可播 PCM 计 `TTFA`。

<a name="sec-14-2-2"></a>

### 14.2.2 跨卡三池解耦与隐状态 `2048×` 带宽墙

百亿级双系统模型（如 Qwen3-Omni）的解法是**跨卡阶段解耦**：把 `Thinker`、`Talker` 与 `Code2Wav/DiT` 拆进独立 GPU 副本池，像超市把“大购物车结账”和“一瓶水快结”彻底分道，消除跨请求队头阻塞（排队论 M/G/1 推导见[附录 C §23.5](23_appendix-advanced-math.md#sec-23-5)）。

但拆池之后立刻撞上一道新墙：纯文本微服务之间只传 4 字节的整数 token ID，而 Thinker 给 Talker 传递的是携带语调与重音的高维连续隐状态 $\mathbf{h}_t \in \mathbb{R}^{d_{\mathrm{think}}}$。两者传输带宽之比为（`E14-05`）：

$$
\mathrm{BW}_{\mathrm{hid}} = B \cdot f_r \cdot d_{\mathrm{think}} \cdot b_h, \qquad \mathrm{BW}_{\mathrm{id}} = B \cdot f_r \cdot 4, \qquad \frac{\mathrm{BW}_{\mathrm{hid}}}{\mathrm{BW}_{\mathrm{id}}} = \frac{d_{\mathrm{think}} \cdot b_h}{4} \tag{14-7}
$$

式中 $B$ 为并发路数、$f_r$ 为同步帧率、$d_{\mathrm{think}}$ 为 Thinker 隐维、$b_h$ 为隐状态单元素字节宽，$\mathrm{BW}_{\mathrm{hid}}$ 与 $\mathrm{BW}_{\mathrm{id}}$ 分别为连续隐状态与 4 字节整数 ID 的传输带宽。代入 $d_{\mathrm{think}} = 4096$、FP16（$b_h = 2\ \mathrm{B}$），带宽瞬间膨胀 **`2,048×`**！32 路 `12.5 Hz` 并发离散 ID 只要 `1.6 KB/s`，连续隐状态立刻涨到 `3.3 MB/s`，千路并发或叠加视觉特征更会冲上 `GB/s` 级。因此跨阶段数据面必须走**零拷贝共享内存（SHM）、NVLink/NCCL 或 RDMA（NIXL / Mooncake）**，避开 JSON/HTTP 序列化。

![图125 全模态多阶段解耦 Serving 与 VoxServe 单卡 H100 132 SM 空间切分拓扑](../figures/fig125_concept_disaggregated_serving.png)

**看懂图 125**：上半 `(a)` 通过三副本池消除长 Prefill 对实时声码帧的跨请求抢占（35～50 路 FP8 并发算力成本约 `0.004–0.006 USD/min`）。切忌把跨卡并发防阻塞收益与单并发流式分块收益混为一谈：`vLLM-Omni` 在 `1×A100` 单路上靠异步微块与 CUDA Graph 把 `Qwen3-Omni` 首包从整句离线 `426 s` 压到 `1,164 ms`、`RTF` 从 `2.08` 压到 `0.21`，而 `64 ms` 首包来自 `1×H200` 上的独立模型 `Qwen3-TTS`。下半 `(b)` 则转向单卡解法：当模型只有 1B～7B、跨卡通信反成累赘时，直接把一张 H100 内部切开用。

<a name="sec-14-2-3"></a>

### 14.2.3 单卡内 SM 空间切分：`VoxServe` 三车道抢占调度

一块 H100 内部有 `132` 个流多处理器（SM），相当于 `132` 座并排灶台。**`VoxServe`**（`arXiv:2602.00269`）用 CUDA Green Contexts 把单卡划成两条常规并行车道——**LM 车道（`100 SMs`）**与**后台 Codec 车道（`32 SMs`）**——再在顶部叠一条覆盖全卡 `132 SMs` 的**紧急抢占车道**，新请求首包或临期播放块一来即刻全卡放行。

两级流水线的耦合容量受木桶短板支配，且 LM 受带宽约束对 SM 数量不敏感（亚线性指数 $\beta_{\mathrm{LM}} = 0.55$）、声码器偏计算密集对 SM 很敏感（$\beta_{\mathrm{cod}} = 0.82$），容量模型为（`E14-06`）：

$$
R_{\mathrm{cap}}(S_{\mathrm{LM}}, S_{\mathrm{cod}}) = \eta_{\mathrm{host}}\, \eta_{\mathrm{urg}} \cdot \min\!\left(R_{\mathrm{LM}}^0 \left(\frac{S_{\mathrm{LM}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{LM}}},\; R_{\mathrm{cod}}^0 \left(\frac{S_{\mathrm{cod}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{cod}}}\right) \tag{14-8}
$$

式中 $S_{\mathrm{LM}}, S_{\mathrm{cod}}$ 为分给 LM 与声码器的 SM 数（总数 $S_{\mathrm{tot}}=132$），$R_{\mathrm{LM}}^0, R_{\mathrm{cod}}^0$ 为独占全卡基准吞吐，$\eta_{\mathrm{host}}, \eta_{\mathrm{urg}}$ 分别为宿主调度效率与紧急抢占保留系数。在 `E14-06` 基线（$R_{\mathrm{LM}}^0 = 58.8,\ R_{\mathrm{cod}}^0 = 160\ \mathrm{req/s}$，$\eta_{\mathrm{urg}} = 0.97$）下对比四种切分策略，剪刀交叉最优点恰好落在 `100/32 SM`：

| 单卡 H100 SM 切分与调度 | $R_{\mathrm{LM}}$ / $R_{\mathrm{cod}}$（`req/s`） | 短板诊断 | `90% SLO` 吞吐 | `99% SLO` 吞吐 |
|---|---|---|---:|---:|
| **`132/0 SM` 无切分串行** | 串行共用 | 跨请求队头阻塞 | `42.0 req/s` | `30.2 req/s` |
| **`116/16 SM` 失衡切分** | `54.8 / 28.4` | 声码器严重饥饿 | `27.5 req/s` | `25.2 req/s` |
| **`100/32 SM`（同步宿主）** | `50.5 / 50.1` | 同步派发气泡（`×0.78`） | `37.9 req/s` | `34.7 req/s` |
| **`100/32 SM`（异步最优）** | `50.5 / 50.1` | 两级精确平衡 | **`48.6 req/s`** | **`44.5 req/s`**（`+47%`） |

![图60 VoxServe 单卡 H100 SM 空间切分（100/32 SM）与三车道异步调度的 200 ms TTFA 吞吐对比](../figures/fig60_ch12_voxserve_sm_partition.png)

**看懂图 60**：左图 `(a)` 的倒 V 形尖顶精准落在 `100/32 SM`；右图 `(b)` 在严格的 `200 ms TTFA` 零卡顿红线下，朴素串行 p99 吞吐跌到 `4 req/s`，通用引擎单卡跑 `10～12 req/s`，而 `VoxServe` 靠空间并行与紧急抢占扛住 **`44 req/s`**（较通用单卡提升 `3.7×`）。注：图 125 右下示意卡片中“失衡 `116/16 SM` 跌至 `34 req/s`”为简化折算口径，而上表与 `E14-06` 按式 `(14-8)` 双亚线性指数叠满抢占系数给出精确值 **`27.5 / 25.2 req/s`**（`90% / 99% SLO`），两者共同印证 `116/16` 严重挤压声码器造成饥饿。当模型加 KV 撑爆单卡显存时，则退回 §14.2.2 的跨卡解耦。

<a name="sec-14-2-4"></a>

### 14.2.4 主力流式 Serving 引擎架构分流

云边生产 Serving 已收敛为四条清晰架构路线（具体版本迭代与压测全表见课程站 [`ecosystem.html#tab-ops`](../site/ecosystem.html#tab-ops) 与 [`HB-04 §5.1`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-5-1)，不同硬件与负载不可跨行排名）：

| Serving 路线与代表引擎 | 核心机制 | 代表实测锚点 | 典型适用场景 |
|---|---|---|---|
| **跨卡三池解耦（`vLLM-Omni`）** | `Thinker → Talker → Code2Wav` 独立副本池 + 双工亲和路由 | `1×A100` Qwen3-Omni `1,164 ms`（RTF `0.21`）；`1×H200` Qwen3-TTS `64 ms` | 百亿级全模态多机高并发 |
| **控数分离与全双工回滚（`SGLang-Omni` / `Diffusion`）** | 控制面与 SHM/NCCL/RDMA 数据面解耦 + `/v1/realtime` `tts_start` 与打断回滚 | `1×H200` 单流 CFM `RTF = 0.051`（`19.7×` 实时） | 全双工实时对话与流匹配服务 |
| **单卡空间切分（`VoxServe`）** | CUDA Green Contexts `100/32 SM` 并行 + 全卡紧急车道 | `1×H100` Qwen3-TTS-1.7B `<=200 ms` 扛 **`44 req/s`**（p99） | 1B～7B 单卡严格尾延迟 SLO |
| **C++ 算子融合（`TensorRT-LLM + Triton` / `TRT-Edge-LLM`）** | Decoupled gRPC + BLS 零拷贝融合；纯 C++ 轻量化边缘栈 | H100 Whisper `~96 ms`（8-MIG `2,400×`）；Jetson Thor/Orin 流式多模态 | 固定模型私有云与车载/机器人边缘 |

> **Case-06 · 完整 `200 ms` 首包通话 7 段耗时与 H100 `80 GiB` @ `B=32` 显存双账本走查**
>
> 把一次真实全双工实时通话从用户开口收尾到耳麦响起首帧可播 PCM 拆成 7 段，严格核算**时间账本（总和精确 `200 ms`）**与 **单卡 H100 `80 GiB` 在 `B=32` 路并发、8K 上下文、30B-A3B MoE FP8 下的显存账本（实占 `58.6 GiB / 80 GiB`）**，每段绑定实存试听探针：
>
> | 流水阶段（顺序串联） | 首包耗时 | 累计时刻 | `B=32` 显存 / 缓冲账（H100 `80 GiB`） | 失真边界与实存试听探针 |
> |---|---:|---:|---|---|
> | **1. 客户端采集与 Opus 成帧** | `20 ms` | `20 ms` | 端侧环形 PCM 缓冲（不占卡显存） | 采 20 ms 帧移；试听母源 [`broadcast_sibilant_zh.wav`](../assets/audio/v2/scenes/broadcast_sibilant_zh.wav) |
> | **2. SFU 转发与网关上行** | `28 ms` | `48 ms` | 网关无状态透传（选路转发单元 SFU） | 避开经公网重传，走同区低抖动 UDP 接入 |
> | **3. 流式音频 Encoder** | `28 ms` | `76 ms` | 权重 FP16 `0.9 GiB` + 滑窗特征 `1.4 GiB` | 激活守 `W4A8/FP8`，禁压 `W4A4` 防清擦音糊成沙噪 |
> | **4. Thinker 首步解码** | `38 ms` | `114 ms` | 全专家 FP8 `27.9 GiB` + 32 路 FP8 KV `16.0 GiB` | PagedAttention + Chunked Prefill 破除队头阻塞 |
> | **5. Talker 首块声学码** | `38 ms` | `152 ms` | 权重 FP16 `0.9 GiB` + 声学 KV `2.1 GiB` | 2 步蒸馏防过冲：[`ch13_ode_2step_naive_euler_collapse.wav`](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) vs [`ch13_ode_2step_meanflow_clean.wav`](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) |
> | **6. WOLA 声码合成** | `12 ms` | `164 ms` | 权重 FP16 `0.4 GiB` + CUDA Graph 工作区 `5.0 GiB` | 加权叠加相加（WOLA）严守 FP16/FP32：[`ch13_vocoder_full_int4_buzz.wav`](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) vs [`ch13_vocoder_mixed_int8_fp32tail.wav`](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) |
> | **7. 下行传输与抖动缓冲 / PLC** | `36 ms` | **`200 ms`** | 框架与通信预留 `4.0 GiB`；总显存 **`58.6 GiB`** | 5% 丢包下零填充 vs 线性丢包隐藏（PLC）：[`ch12_loss5_zerofill.wav`](../codes/chapters/ch12/audio/ch12_loss5_zerofill.wav) vs [`ch12_loss5_linear_plc.wav`](../codes/chapters/ch12/audio/ch12_loss5_linear_plc.wav) |
>
> **双账本核验**：时间轴 `20 + 28 + 28 + 38 + 38 + 12 + 36 = 200 ms` 零余量闭合，因此任一段超支 `25 ms` 即击穿首包红线；显存轴 `27.9 + 0.9 + 0.9 + 0.4 + 16.0 + 1.4 + 2.1 + 5.0 + 4.0 = 58.6 GiB`，为 `80 GiB` 单卡留出 `21.4 GiB` 峰值缓冲，且可见声码器守住 FP16 仅占 `0.4 GiB`（`< 0.7%`），毫无必要冒金属蜂鸣风险去压 4-bit。

---

<a name="sec-14-3"></a>

## 14.3 Step 3：搬上手机踩全 INT4 金属蜂鸣坑 → 三子系统异构量化铁律

在云端把 p99 压进 `200 ms` 后，日记进入最惊险的 **Step 3**：把 9B 全模态模型搬上手机和笔记本。团队照搬纯文本 LLM 的惯性，给整个模型一键刷了统一 4-bit 量化——结果词错率表面几乎没涨，但一戴上耳机当场崩溃：合成人声里灌满刺耳的高频金属蜂鸣，“四十四只石狮子”里的清齿擦音糊成一片沙噪，愤怒与委屈的语气也一并被熨平。

根源很朴素：全模态模型不是一块均质的铁板，而是由**大语言模型骨干、连续音频编码器、神经编解码器与声码器**三个数值特性截然不同的子系统拼起来的。

<a name="sec-14-3-1"></a>

### 14.3.1 量化信噪比速算 `6B + 5 - CF`、1.6-bit 打包与“平缓草地 vs 悬崖边”

均匀量化相当于拿粗糙木尺替代游标卡尺：INT8 有 `255` 个对称刻度，INT4 只剩 `15` 个对称刻度 $\{-7,\dots,+7\}$。若张量里混进一个离群大数（如 `[0.1, -0.3, 0.5, 6.0]`），整张量共享同一把尺子会把步长撑大到 `0.86`，前两个正常权重直接削成零（局部信噪比跌到 `1.9 dB`）；改成按通道各自配尺，精度瞬间恢复。对位宽 $B \ge 2$，对称均匀量化与专治 ReLU 非负激活的非对称仿射量化分别为（`E14-07`）：

$$
\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{sym}}} \right\rceil,\; -q_{\max},\; q_{\max}\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{sym}}\,\mathbf{Q} \tag{14-9}
$$

式中 $\mathbf{X}$ 为待量化张量，$\Delta_{\mathrm{sym}} = \max|\mathbf{X}|/q_{\max}$ 为对称步长，$q_{\max}=2^{B-1}-1$ 为对称最大整数刻度，$\mathbf{Q}$ 与 $\widehat{\mathbf{X}}$ 分别为量化整数与反量化重建张量。

$$
\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{asym}}} \right\rceil + z_p,\; 0,\; 2^B - 1\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{asym}}\,(\mathbf{Q} - z_p) \tag{14-10}
$$

其中 $\Delta_{\mathrm{asym}} = (x_{\max}-x_{\min})/(2^B-1)$ 与 $z_p$ 为非对称步长与整数零点，把全部 `2^B` 个刻度铺满 $[x_{\min}, x_{\max}]$，对单侧 ReLU 激活白赚 `1 bit`（约 `6 dB` 精度，`E14-07` 从 `17.6 dB` 升至 `24.3 dB`）。

不用背四位小数，也不用重复第 0 章的均匀噪声积分——工程现场估算量化信噪比，只记一条 5 秒心算律（与[第 0 章 §0.1.2](00_math-foundations.md#sec-0-1-2)同源，工程取整即为 **`6B + 5 - CF`**）：

$$
\mathbb{E}\bigl[e^2\bigr] = \frac{\Delta_B^2}{12}, \qquad \mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{\sum_j x_j^2}{\sum_j (\hat{x}_j - x_j)^2}\right) \approx 6\,B + 5 - \mathrm{CF}_{\mathrm{dB}} \tag{14-11}
$$

式中 $\mathbb{E}[e^2]$ 为均匀量化均方误差，$\Delta_B$ 为 $B$ 比特量化步长，$x_j$ 与 $\hat{x}_j$ 为原始与反量化采样点，$\mathrm{SQNR}_{\mathrm{dB}}$ 为量化信噪比，$\mathrm{CF}_{\mathrm{dB}}$ 为信号波峰因数。

这条公式一眼看穿人声为何天生怕低比特：**正弦波**像匀速荡秋千，波峰因数 $\mathrm{CF}_{\mathrm{dB}} \approx 3\ \mathrm{dB}$，8-bit 能拿到 $48+5-3 = \mathbf{50\ \mathrm{dB}}$；而**真实语音**像安静房间里突然拍桌子，强元音瞬间冲顶、轻擦音贴着地板，$\mathrm{CF}_{\mathrm{dB}}$ 高达 **`12～18 dB`**！代入 INT4（$B=4$）一算：$24 + 5 - 18 = \mathbf{11\ \mathrm{dB}}$——绝大多数精细齿音与气声全掉进了粗糙刻度缝里。

如果还想把模型体积压到极致，**1.6-bit 三值量化**给出一条巧妙算术：把权重限在 $\{-1, 0, +1\}$ 三个数，5 个权重共有 $3^5 = 243 \le 256$ 种组合，恰好无损塞进 `1` 字节（8 bit），平均每参数恰好占 $8/5 = \mathbf{1.6\ \mathrm{bit}}$（`0.20 B/param`）。1.7B 参数的 `KittenTTS 2` 纯三值净重仅 `324 MiB`，加上分组缩放与高保真声学头整包约 `492 MB`（`~469 MiB`），不到同规模 FP16 体积（`3.17 GiB`）的六分之一。

**为什么不能所有层平均分配比特？想想“平缓草地 vs 悬崖边”**：

把损失函数曲面想象成一片地形。LLM 骨干的冗余内层像**宽阔平缓的草地**——量化误差让你脚下歪了半步，海拔几乎毫无变化；而贴近 24 kHz 波形输出的声码器末层像**笔直陡峭的悬崖边**（背后还连着 $1920\times$ 上采样放大器，曲率比内层高上千倍）——同样歪半步就直接滚下山谷！二阶曲率（Hessian 对角项 $\bar{H}_l$，完整推导见[附录 C §23.6](23_appendix-advanced-math.md#sec-23-6)）告诉我们：每多给一层 `1 bit`，量化误差缩小为原来的 `1/4`（$\Delta\mathcal{L}_l \propto \bar{H}_l \cdot 4^{-B_l}$）。因此在固定平均比特预算 $\bar{B}$ 下，最优策略永远是从草地层“抽血”补贴悬崖层（`E14-11` 四层测试中，保持平均 `8 bit` 不变，把均匀 `[8,8,8,8]` 改成异构 `[4,4,8,16]`，总失真直接砍近一半，降低 `1.89×`）：

$$
\min_{\{B_l\}} \sum_{l=1}^{L_{\mathrm{lyr}}} \Delta\mathcal{L}_l(B_l) \qquad \text{s.t.}\qquad \frac{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l B_l}{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l} \le \bar{B} \tag{14-12}
$$

式中 $L_{\mathrm{lyr}}$ 为网络总层数，$N_l$ 与 $B_l$ 分别为第 $l$ 层参数量与分配位宽，$\Delta\mathcal{L}_l(B_l)$ 为该层量化引起的损失增量，$\bar{B}$ 为全局平均比特预算上限。

![图126 全模态模型三子系统异构量化灵敏度谱与安全精度边界概念图](../figures/fig126_concept_hetero_quant_3subsystems.png)

**看懂图 126**：顶部精度条清晰标出三道安全红线——LLM 骨干可压至 FP8 / `W4A16`，编码器红线卡在 `W4A8`（激活禁碰 4-bit），而仅占全栈 `1%～6%` 权重的声码器必须守住 FP16/FP32。

<a name="sec-14-3-2"></a>

### 14.3.2 子系统一：LLM 骨干的“词义盲点”与旋转/KV 压缩

骨干网络虽然最抗压，却藏着一道隐蔽的**词义盲点**（Geng 等，`arXiv:2609.26823`）：对 Qwen2-Audio 做 6-bit 混合精度量化时，仅凭转写字面就能答对的 FLEURS 语音翻译仅波动 `-0.13 chrF`（95% 区间跨零，看似无损），依赖细微韵律的 RAVDESS 情感识别却从 `70.1%` 显著跌至 `66.4%`（**`-3.71 pp`**，$p=0.015$）。原因很几何：强壮的词义分量远离分类边界，粗步长撼不动它；微弱的情感分量贴着量化死区，一压位宽就被削平（`E14-08` 外推至 4-bit 时情感暴跌 `-34 pp`）。

要在低比特下保护骨干，工业界配合两招消峰手段。其一是**正交旋转消峰**：**QuaRot**（`2404.00456`）用 Hadamard 正交阵把单通道尖峰 `[10.0, 0.2]` 瞬间摊平成 `[7.2, 6.9]`；**SpinQuant**（`2405.16406`）直接在正交矩阵空间里学习可合并旋转阵，把 Mistral-7B `W4A4KV4` 八任务均分从 `52.4%` 拉到 `68.6%`。其二是 **KIVI 非对称 2-bit KV 压缩**（`2402.02750`）：Key 的离群值沿固定通道拉成纵列，必须**按通道量化**；Value 的异常值零散落在时间步里，必须**按 token 量化**，再保留最近 128 步 FP16 残差，可省 `2.6×` 峰值显存。但旋转与压缩都只保主干不保副语言，凡涉情绪交互上线前必须加跑情感探针。

<a name="sec-14-3-3"></a>

### 14.3.3 子系统二：音频编码器的激活红线（`W4A8` vs `W4A4`）

音频编码器（Whisper Encoder、Conformer、AuT）直接吞吐横跨数十 dB 的强元音与 4–7 kHz 弱清擦音（`/s/、/sh/、/f/`）。按式 `(14-11)` 的 `6B + 5 - CF` 一算就知道：$\mathrm{CF} \approx 18\ \mathrm{dB}$ 时，INT4 激活信噪比跌到 `11 dB` 左右，擦音直接被底噪吞没。Conformer-L QAT（`arXiv:2203.15952`）实证了这条边界：LibriSpeech `test-other` 在 FP32 为 `4.4%`，`W4A8` 仍稳在 **`4.4%`**，一旦把激活也压成 INT4（`W4A4`）立刻飙升至 **`8.2%`**（`+3.8 pp`）；Whisper-small PTQ（`arXiv:2511.08093`）同样证实动态 INT8 减容 `-57%` 无损，粗糙 4-bit 则显著抬高含噪错率。

> **Audio Pack v2 齿擦音压测母源 + 组 B 试听对照（`W4A8` vs `W4A4`，试听前请调低音量）**
>
> - **中文高频齿擦音压力母源（Audio Pack v2）**：[`broadcast_sibilant_zh.wav`](../assets/audio/v2/scenes/broadcast_sibilant_zh.wav)（`16 kHz / 5.6 s`，读稿“四十四只石狮子守在十字街头，时时仔细巡视四十座新设施”，4–8 kHz 擦音能量占比高达 **`35.7%`**），可直接输入后文 `toy10` 做极限擦音听诊。
> - **编码器 `W4A8` 安全档**：[ch13_encoder_w4a8_fricative_clean.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav)（真实女声 8 dB 含噪衍生，共享增益 `1.0008`，SI-SDR `23.2 dB`，擦音误差 `-16.5 dB`）。
> - **编码器 `W4A4` 崩塌档**：[ch13_encoder_w4a4_fricative_degraded.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav)（SI-SDR 跌至 `7.1 dB`，擦音误差飙至 `-1.0 dB`，高频齿音彻底糊成粗糙沙噪）。

<a name="sec-14-3-4"></a>

### 14.3.4 子系统三：声码器 `Snake` 放大悬崖、组 A 听诊与三子系统铁律

Step 3 里那阵刺耳的高频金属蜂鸣，元凶正是声码器末层。为了稳定还原人声周期性谐波，BigVGAN 等主流声码器在恒等映射上叠加了高频周期激活 `Snake`（频率参数记作 $\alpha_{\mathrm{snk}}$，`E14-10`）：

$$
\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x) = x + \frac{1}{\alpha_{\mathrm{snk}}}\sin^2(\alpha_{\mathrm{snk}} x), \qquad \frac{\mathrm{d}}{\mathrm{d}x}\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x) = 1 + \sin(2\alpha_{\mathrm{snk}} x) \in [0, 2], \qquad \frac{\mathrm{d}^2}{\mathrm{d}x^2}\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x) = 2\alpha_{\mathrm{snk}}\cos(2\alpha_{\mathrm{snk}} x) \tag{14-13}
$$

式中 $x$ 为激活输入标量，$\alpha_{\mathrm{snk}} > 0$ 为控制周期谐波密度的频率参数，一阶导数落在 $[0, 2]$ 之间而二阶曲率幅值随 $2\alpha_{\mathrm{snk}}$ 线性放大。对量化引入的微小偏差 $\delta x$ 做二阶展开：输出偏差约为 $(1 + \sin 2\alpha_{\mathrm{snk}} x)\,\delta x + \alpha_{\mathrm{snk}}\cos(2\alpha_{\mathrm{snk}} x)\,(\delta x)^2$。成也高频周期，败也相位放大——高频通道 $\alpha_{\mathrm{snk}} = 5.0$ 时，4-bit 带来的仅 `0.05` 舍入误差就被放大成 $28.6^\circ$ 相位漂移：斜率峰值处直接把噪声放大近 **`2×`**，曲率峰值处更凭空注入占原误差 `25%` 的**二倍频谐波杂散**，穿过上采样链变成耳朵里尖锐的金属蜂鸣！

> **10 秒整数口算：为何离群值一出现，逐张量 4-bit 就把擦音通道全压进死区**
> 设声学隐状态 4 个通道为 `[70, 2, 1, 1]`（通道 0 是强元音离群峰，通道 1–3 是弱清擦音）。① **逐张量 4-bit**：严格按式 `(14-9)` 的对称满档 $q_{\max}=7$ 算统一缩放步长 $\Delta = 70 / 7 = \mathbf{10}$（死区半径 $\Delta/2 = 5$）；四路依次取整得 `round(70/10)=7`、`round(2/10)=0`、`round(1/10)=0`、`round(1/10)=0`——反量化结果 **`[70, 0, 0, 0]`**，3 个弱擦音通道被**彻底抹零归入死区**！② **逐通道 4-bit**：四路各自按本通道峰值除以 `7` 配步长（`70/7, 2/7, 1/7, 1/7`），四路全落满档刻度 `+7`，反量化完整保住 **`[70, 2, 1, 1]`**，高频齿擦音分毫未丢。

Meta 的 **`T-Mimi`**（`arXiv:2601.20094`，12 层因果 Transformer + 线性波形头）用严格同条件分层 QAT 给出了端侧最优解（收敛态全精度参考 PESQ-WB `3.21`）：

| T-Mimi 逐层 QAT 配置 | 模型体积（`MiB`） | PESQ-WB（$\uparrow$） | SI-SDR（`dB`） | 端侧工程结论 |
|---|---:|---:|---:|---|
| **全 4-bit**（50k 步） | `19.5` | **`2.32`** | `15.8` | 较同步数混合精度暴跌 `-0.67`，金属失真明显 |
| **全 8-bit**（50k 步） | `38.9` | `2.74` | `18.4` | 线性波形头被量化，仍有高频粗糙感 |
| **$T_{1\text{–}10}$ 8-bit + 末两层与波形头 FP32** | **`65.5`**（`-58%`） | **`2.99`（50k）/ `3.16`（收敛）** | **`19.6`** | Galaxy S22 单 `80 ms` 块仅 **`4.4 ms`**（RTF `0.055`） |

> **现场听诊（组 A · 声码器悬崖 + `toy10` 10 秒复现，试听前请调低音量）**
>
> 组 A 基于真实英文女声 `en_female_clean.wav` 衍生（共享增益 `1.1357`）：先听 [FP32 参考](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav)，再切 [混合精度（内 INT8 + 尾 FP32，SI-SDR `34.7 dB`）](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav)，最后点 [全 INT4 崩塌反例（SI-SDR `7.4 dB`，金属蜂鸣 `+5.1 dB`）](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav)，长元音段立刻冒出高频金属嗡鸣。你还可以直接用 Audio Pack v2 齿擦音母源一键跑 `toy10` 亲耳复现：
>
> ```bash
> .venv/bin/python scripts/omni_lab.py toy 10 --in assets/audio/v2/scenes/broadcast_sibilant_zh.wav
> ```

![图61 三子系统异构量化消融：LLM 词义盲点、音频编码器 W4A8/W4A4 与 T-Mimi 逐层混合精度对照](../figures/fig61_ch12_hetero_quant_tmimi.png)

**看懂图 61**：左图 `(a)` 坐实 6-bit 骨干翻译平稳但情感跌 `-3.71 pp`；中图 `(b)` 呈现编码器粗糙量化在噪声下放大 WER 恶化；右图 `(c)` 双轴对齐 `T-Mimi` 24 kHz PESQ 与 `E14-10` 16 kHz SI-SDR，共同锁定末层保护的压倒性收益。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1" data-sim-title="Lab 6 互动微模拟器：三子系统异构量化声码器试听与显存并发计算器">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 6 三子系统异构量化声码器试听与显存并发计算器
      <span class="sim-embed-sub">在 Tab 6A 切换 7B 稠密 / 30B-A3B MoE 与三子系统精度（含 1.6-bit 三值），实时核验 H100 显存与带宽并发上限，并试听全 INT4 声码器金属蜂鸣反例（PESQ 2.99 vs. 2.32）</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **三子系统异构量化铁律（Step 3 终极法则）**：① **Thinker 骨干**——云端 FP8/INT8，端侧 `W4A16` / `Q4_K_M`（极致体积可用 1.6-bit 三值），必测情感探针；② **Talker 与音频编码器**——守住 FP16/BF16、FP8 或动态 INT8（QAT 下 `W4A8`），禁碰 `W4A4`；③ **编解码器解码端与声码器**——只占全栈 `1%～6%` 权重，生产默认 **FP16/FP32**，仅手机极紧内存下用 `T-Mimi`（内层 8-bit QAT + 末两层与波形头 FP32）。

---

<a name="sec-14-4"></a>

## 14.4 `[★★ 进阶选读]` 少步流匹配蒸馏与长音频动态计算

完成解耦与异构量化后，还剩两座算力大山：生成端多步流匹配加 CFG（每步跑两遍前向）动辄要 `20–64 NFE`；理解端 1 小时音频产生 `90K–180K` token 拖垮 $O(S^2)$ Prefill。

<a name="sec-14-4-1"></a>

### 14.4.1 少步流匹配蒸馏（`1–4 NFE`）：拉直盘山弯道

标准流匹配学的是瞬时切向速度。在弯曲速度场上硬砍成 2 步 Euler 积分，就像蒙眼沿切线冲出盘山弯道——在 `E14-12` 的二维螺旋速度场上，2 步 Euler 末端误差高达 `3.00`（16 步中点法仅 `0.008`）。三大新一代蒸馏路线把弯道拉直并吸收 CFG 双路前向：**Shortcut** 约束“走一大步 $2\delta$ 等于走两小步 $\delta$ 的均速”；**MeanFlow** 直接预测区间 $[\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}]$ 的平均弦速度（`IntMeanFlow` 用积分均速省掉昂贵的 JVP 反向传播）；**拉格朗日自蒸馏（LSD）**干脆跳过教师，自洽拟合一步端到端流映射，驱动 100M 参数的 `Kyutai Pocket-TTS` 在 M4 双核 CPU 上跑出 `6×` 实时。

> **现场试听（组 C · 少步 ODE 蒸馏，共享增益 `1.1806`，试听前请调低音量）**：先听 [16 步中点参考](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav)，再听 [朴素 2 步 Euler 崩塌反例](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav)（SI-SDR `-19.7 dB`，过冲发闷崩塌），最后切到 [2 步 MeanFlow 蒸馏](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav)（SI-SDR `+18.9 dB`，步数砍 `8×` 清晰还原）。

![图62 少步流匹配蒸馏在 1–32 NFE 下的质量保持曲线与流式实时率 RTF / RTFx 加速对照](../figures/fig62_ch12_fewstep_distill_nfe.png)

**看懂图 62**：左图 `(a)` 中未蒸馏 OT-CFM + CFG 砍至 `2 NFE` 质量断崖崩塌，而 `IntMeanFlow` 与 `Kyutai LSD` 在 **`2–4 NFE` 甜点区**紧贴上限；右图 `(b)` 中 16 步加 CFG（`32 NFE`）耗时 `102.4 ms` 击穿 `80 ms` 实时红线（`RTF = 1.28`），蒸馏至 `2 NFE` 后降至 `0.08`（`12.5×` 实时）。线上首选 `2–4 NFE` 而非盲追 1 步，以防宽带擦音轻微发哑。

<details data-pdf-mode="open-compact">
<summary>进阶展开：五大少步蒸馏数学族（正向流时间 τ=0 噪声 → 1 语音，式 14-14 至 式 14-18）</summary>

本折叠块采用与[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2)一致的正向流时间 $\tau = 0 \to 1$（区别于[第 17 章](17_continuous-and-diffusion-audio-lm.md)逆向去噪时间），遵循全局符号 `N2/N5`：

- **1. 一致性模型（CoMoSpeech `2305.06908` / FlashSpeech `2404.14700`）**：轨迹任意点直达终点并锁死端点恒等：
  $$
  f_\theta(\mathbf{z}_\tau, \tau) = f_\theta(\mathbf{z}_{\tau'}, \tau') \quad \forall\,\tau,\tau' \in [0, 1], \qquad f_\theta(\mathbf{z}_1, 1) = \mathbf{z}_1 \tag{14-14}
  $$
  式中 $f_\theta$ 为一致性映射网络，$\mathbf{z}_\tau$ 与 $\mathbf{z}_{\tau'}$ 为同一 ODE 轨迹上任意两时刻的状态，$\mathbf{z}_1$ 为终点干净语音潜变量。
- **2. Rectified Flow + CFG 吸收（VoiceFlow `2309.05027` / ZipVoice `2506.13053`）**：ZipVoice-Distill 4 NFE 在 H20 较 F5-TTS 32 NFE 提速 `23.7×`：
  $$
  \mathbf{v}_{\mathrm{cfg}}(\mathbf{z}_\tau, \tau, \mathbf{c}) = w_{\mathrm{cfg}}\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \mathbf{c}) - (w_{\mathrm{cfg}} - 1)\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \varnothing) \tag{14-15}
  $$
  式中 $\mathbf{v}_{\mathrm{teach}}$ 为教师速度场，$\mathbf{c}$ 与 $\varnothing$ 分别为条件与空条件，$w_{\mathrm{cfg}}$ 为无分类器引导倍率，$\mathbf{v}_{\mathrm{cfg}}$ 为吸收后的目标速度。
- **3. Shortcut 模型（`2410.12557`）**：大步均速等于两小步均速之平均：
  $$
  \mathbf{s}_\theta(\mathbf{z}_\tau, \tau, 2\delta) = \frac{1}{2}\Bigl[\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta) + \mathbf{s}_\theta\!\bigl(\mathbf{z}_\tau + \delta\,\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta),\; \tau + \delta,\; \delta\bigr)\Bigr] \tag{14-16}
  $$
  式中 $\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta)$ 为起点状态 $\mathbf{z}_\tau$、时刻 $\tau$ 下跨步长 $\delta$ 的平均快捷速度预测。
- **4. MeanFlow 区间均速恒等式（`2505.13447`）与免 JVP `IntMeanFlow`（`2510.07979`）**：对 $(\tau_{\mathrm{dst}}-\tau_{\mathrm{src}})\mathbf{u} = \int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}\,\mathrm{d}s$ 关于 $\tau_{\mathrm{src}}$ 求导得：
  $$
  \mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\!\left(\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}\right) \tag{14-17}
  $$
  式中 $\mathbf{u}$ 为区间 $[\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}]$ 的平均弦速度，$\mathbf{v}$ 为起点瞬时速度，$\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v}$ 为雅可比-向量积（JVP）全导数项。
- **5. 拉格朗日自蒸馏（LSD `2505.18825`）**：免教师拟合端到端流映射 $\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}}$，驱动 `CALM / Pocket-TTS`（`2509.06926`）：
  $$
  \frac{\partial}{\partial \tau_{\mathrm{dst}}}\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}) = \mathbf{v}\!\left(\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}),\, \tau_{\mathrm{dst}}\right) \tag{14-18}
  $$
  式中 $\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}$ 为从源时刻 $\tau_{\mathrm{src}}$ 直达目标时刻 $\tau_{\mathrm{dst}}$ 的端到端流映射，其对终点时刻的偏导与瞬时速度场 $\mathbf{v}$ 自洽一致。

</details>

<a name="sec-14-4-2"></a>

### 14.4.2 长音频动态剪枝与 `SPAR-K` 周期刷新

理解长音频沿**时间轴（削减帧数 $S$：`Triage`、`AudioTETRIS`）**、**深度轴（削减层数：`SPAR-K`）**与**缓存轴（分层保留 KV：`AudioKV`）**三条正交路线减负。

<details data-pdf-mode="open-compact">
<summary>进阶展开：时间轴预剪枝 Triage（式 14-19）与辅音跳变筛选 AudioTETRIS（式 14-20）</summary>

- **`Triage` Prefill 前闭式岭回归剪枝**（`arXiv:2609.38878`）：用音频编码器特征 $\mathbf{H}$ 离线拟合 LLM 注意力重要度 $\mathbf{a}$，保留 $\rho_{\mathrm{keep}}$ 比例帧即可将二次自注意力算力省去 $1 - \rho_{\mathrm{keep}}^2$（留 `35.5%` 帧即省 **`87.4%`** 注意力算力，把 Qwen2.5-Omni-3B 窗口从 `22 min` 扩至 `62 min`，`E14-14`）：
  $$
  \mathbf{w}^* = \bigl(\mathbf{H}^\top \mathbf{H} + \lambda \mathbf{I}\bigr)^{-1}\mathbf{H}^\top \mathbf{a}, \qquad \hat{a}_t = \mathbf{h}_t^\top \mathbf{w}^*, \qquad \Delta \mathrm{FLOP}_{\mathrm{attn}} = 1 - \rho_{\mathrm{keep}}^2 \tag{14-19}
  $$
  式中 $\mathbf{w}^*$ 为岭回归重要度权向量，$\lambda$ 为正则项，$\hat{a}_t$ 为第 $t$ 帧特征 $\mathbf{h}_t$ 的预测重要度，$\rho_{\mathrm{keep}}$ 为帧保留比例，$\Delta\mathrm{FLOP}_{\mathrm{attn}}$ 为节省的二次注意力算力比例。
- **`AudioTETRIS` 几何跳变筛选**（`arXiv:2610.13600`）：平稳元音相邻帧差值近零，辅音爆发则在跳变 $g_t$ 上竖起尖峰（丢 `75%` 帧时，均匀 $4\times$ 抽帧仅召回 `30%` 辅音爆发，按式 `14-20` 筛选召回 **`100%`**，`E14-15`）：
  $$
  g_t = \bigl\|\mathbf{h}_t - \mathbf{h}_{t-1}\bigr\|_2 + \bigl\|\mathbf{h}_{t+1} - \mathbf{h}_t\bigr\|_2 \tag{14-20}
  $$
  式中 $\mathbf{h}_{t-1}, \mathbf{h}_t, \mathbf{h}_{t+1}$ 为相邻三帧编码器隐向量，$g_t$ 为第 $t$ 帧前后二阶欧氏跳变幅值。

</details>

自回归生成如果全程在浅层早退，每步截断误差写进 KV 缓存后滚雪球发散。**`SPAR-K`**（`arXiv:2603.09215`）用周期刷新稳住声学漂移：**每隔 $P$ 帧强制跑完全部深层，把漂移按 $\kappa_{\mathrm{ref}}$ 复位为 $e_t = \kappa_{\mathrm{ref}} e_{t-1}$；其余 $P-1$ 帧在浅层 $L_{\mathrm{exit}}$ 早退，按 $e_t = \lambda_{\mathrm{kv}} e_{t-1} + \delta_{\mathrm{sh}}$ 缓慢累积**。由此解得周期稳态峰值漂移闭式解（`E14-16`）：

$$
e_{\mathrm{peak}}^* = \frac{\delta_{\mathrm{sh}}\bigl(1 - \lambda_{\mathrm{kv}}^{P-1}\bigr)}{(1 - \lambda_{\mathrm{kv}})\bigl(1 - \kappa_{\mathrm{ref}}\lambda_{\mathrm{kv}}^{P-1}\bigr)} \tag{14-21}
$$

式中 $e_{\mathrm{peak}}^*$ 为周期稳态峰值漂移，$P$ 为全深刷新周期帧数，$\lambda_{\mathrm{kv}}$ 为单步 KV 漂移衰减率，$\delta_{\mathrm{sh}}$ 为浅层早退单步注入误差，$\kappa_{\mathrm{ref}}$ 为全深刷新复位系数。直觉与数值一眼明白：若从不刷新（$P\to\infty$），漂移一路爬向不动点 $\delta_{\mathrm{sh}}/(1-\lambda_{\mathrm{kv}}) = 1.0$；只要每隔 $P=4$ 帧做一次全深刷新（$\lambda_{\mathrm{kv}}=0.94,\ \delta_{\mathrm{sh}}=0.06,\ \kappa_{\mathrm{ref}}=0.08$），每走 3 步浅层刚爬到 `0.18` 就被立刻拉回 `0.014`，峰值漂移压低 **`5.5×`**，同时省下 **`37.5%`** 层计算。

再叠加与深度轴正交的 **`AudioKV`**（`arXiv:2604.06694`，浅层只盯局部声学窗、深层保留长程语义），32 层里前 12 层留 `25%` KV、后 20 层留 `60%` KV，总缓存立省 **`53.1%`**（`2,048 → 960 MiB`）：

$$
\frac{M_{\mathrm{AudioKV}}}{M_{\mathrm{full}}} = \frac{L_{\mathrm{sh}}\rho_{\mathrm{sh}} + (L_{\mathrm{lyr}} - L_{\mathrm{sh}})\rho_{\mathrm{dp}}}{L_{\mathrm{lyr}}} \tag{14-21b}
$$

式中 $M_{\mathrm{AudioKV}}$ 与 $M_{\mathrm{full}}$ 分别为分层剪枝后与全量 KV 显存，$L_{\mathrm{lyr}}$ 与 $L_{\mathrm{sh}}$ 分别为总层数与浅层数，$\rho_{\mathrm{sh}}$ 与 $\rho_{\mathrm{dp}}$ 分别为浅层与深层的 KV 保留比例。

![图63 时间轴动态 token 剪枝（AudioTETRIS / Triage）与深度轴周期早退（SPAR-K）对照](../figures/fig63_ch12_dynamic_token_pruning.png)

**看懂图 63**：左图 `(a)` 砍掉 75% 帧时，均匀降采样跌去 `-28.3 pp`，`Triage` 与 `AudioTETRIS` 稳住核心声学帧；右图 `(b)` 中朴素早退爬向 `1.0`，`SPAR-K` 锯齿状每 4 帧复位将漂移牢牢锁死在 `0.18` 以下。注意 `Triage` 属查询无关预剪枝，事后追问微弱背景音时宜换 `AudioScorer` 或 `A-PACK`。

---

<a name="sec-14-5"></a>

## 14.5 端侧落地：三线程流水、滑窗 RoPE 左移与异构芯片避坑

把全模态交互塞进 4～16 GiB 内存、数瓦功耗的手机与笔记本，还要过两关：无限长对话不能 OOM，且算子不能在 NPU 上静默回落 CPU。

<a name="sec-14-5-1"></a>

### 14.5.1 `llama.cpp-omni` 三线程流水与双水位滑窗 RoPE 平移

开源端侧代表 **`llama.cpp-omni`** 将 9B 模型拆成五份独立 GGUF（视觉、听觉、LLM 骨干、TTS 声学 LM、桥接层）加独立声码器，天然执行 §14.3 的三子系统异构量化；运行时拆出 `llm_thread`、`tts_thread` 与 `t2w_thread` 三线程异步流水并配打断信号 `break_event`。就像汽车装配线，第一辆车串行走完三步要 $T_{\mathrm{serial}} = 240 + 140 + 110 = 490\ \mathrm{ms}$，流水线打满后每隔最慢那级 $T_{\mathrm{pipe}} = 240\ \mathrm{ms}$ 就吐出一块，稳态吞吐翻倍（`2.04×`，`E14-18`）：

$$
T_{\mathrm{serial}} = T_{\mathrm{LLM}} + T_{\mathrm{TTS}} + T_{\mathrm{T2W}}, \qquad T_{\mathrm{pipe}} = \max\!\bigl(T_{\mathrm{LLM}},\, T_{\mathrm{TTS}},\, T_{\mathrm{T2W}}\bigr), \qquad G_{\mathrm{pipe}} = \frac{T_{\mathrm{serial}}}{T_{\mathrm{pipe}}} \tag{14-22}
$$

式中 $T_{\mathrm{LLM}}, T_{\mathrm{TTS}}, T_{\mathrm{T2W}}$ 分别为语言主干、声学 LM 与声码器单块耗时，$T_{\mathrm{serial}}$ 与 $T_{\mathrm{pipe}}$ 分别为串行总耗时与三线程流水稳态节拍，$G_{\mathrm{pipe}}$ 为流水吞吐加速比。为了防止长对话撑爆显存，端侧采用类似空调温控（`26℃` 开机、`24℃` 停机）的**双水位滞回驱逐**：永久锁死前 $N_{\mathrm{keep}}$ 个系统与音色锚点；每次上下文冲过 `4000` 高水位，就一次性弹出最老的整块多模态单元（如 $N_{\mathrm{disc}} = 600$）退回 `3500` 以下，避免每来一个 token 都拷贝内存。

驱逐之后最容易踩的致命坑是**漏移幸存键的 RoPE 角度**。假设原来有 8 个槽位 `[0..7]`，锚点占 `[0,1]`，踢掉 `[2,3,4]`（$N_{\mathrm{disc}}=3$）后，新查询的槽位编号从 `8` 前移成 `5`，而老键 `6` 如果只搬内存不改角，相对距离会从 `+2` 瞬间反转成 `-1`（过去变成未来），注意力当场崩盘！必须对所有幸存键同步左乘逆旋转 $\mathbf{R}(-N_{\mathrm{disc}})$，由正交旋转群性质（[第 0 章 §0.2.5](00_math-foundations.md#sec-0-2-5)）精确还原相对位置点积（`E14-17` 漏移会产生 `2.65` 相位畸变，同步左移后点积与驱逐前严格一致）：

$$
\begin{aligned}
\bigl\langle \mathbf{R}(m - N_{\mathrm{disc}})\mathbf{q},\; \mathbf{R}(n - N_{\mathrm{disc}})\mathbf{k} \bigr\rangle
&= \mathbf{q}^\top \mathbf{R}(m - N_{\mathrm{disc}})^\top \mathbf{R}(n - N_{\mathrm{disc}})\,\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}\bigl((n - N_{\mathrm{disc}}) - (m - N_{\mathrm{disc}})\bigr)\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}(n - m)\,\mathbf{k} = \bigl\langle \mathbf{R}(m)\mathbf{q},\; \mathbf{R}(n)\mathbf{k} \bigr\rangle
\end{aligned} \tag{14-23}
$$

式中 $\mathbf{q}, \mathbf{k}$ 分别为查询与键向量，$m, n$ 为驱逐前的原始位置索引，$N_{\mathrm{disc}}$ 为单次滑窗驱逐的旧 token 数，$\mathbf{R}(\cdot)$ 为正交 RoPE 旋转矩阵。

![图127 llama.cpp-omni 三线程异步流水线甘特图与 4000/3500 双水位滑动 KV + RoPE 坐标平移](../figures/fig127_concept_llamacpp_omni_sliding_kv.png)

**看懂图 127**：左栏 `(a)` 三队列并行把稳态节拍压到最慢级 `240 ms`；右栏 `(b)` 靠“永久锚点 + 4000/3500 滞回带 + RoPE 左移”支撑无限长通话。注：图 127 右栏以纯 token 级恰好回落 `4000 → 3500` 的理想位移 `-500`（`llama_memory_seq_add(..., -500)`）作概念示意；而真实多模态运行与 `E14-17` 须按 `100-token` 完整音画单元边界整块对齐，防止切碎半帧多模态块，因此一次弹出 6 个单元（$N_{\mathrm{disc}}=600$）退至 `3500` 以下。注意多模态 M-RoPE/TMRoPE 须对时间维同步平移，且被驱逐出窗口的事实若未写入外部记忆即永久遗忘。

<a name="sec-14-5-2"></a>

### 14.5.2 端侧三条路线与超轻量锚点

端侧部署按设备内存分三条清晰路线（各运行时版本清单、体积快照与商用许可细目统一归档于 [`ecosystem.html#tab-ops`](../site/ecosystem.html#tab-ops) 与 [`HB-04 §3`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-3)）：

- **跨平台离线与浏览器栈**：`whisper.cpp`（Vulkan 跨厂核显加速）、`sherpa-onnx`（Apache-2.0 多语言离线 ASR/TTS/VAD）、`ExecuTorch`（直连 XNNPACK/CoreML/QNN/Vulkan）与基于 WebGPU 的 `LiteRT-LM.js`（零服务端隐私网页推理）。
- **手机原生 PLE 卸载多模态**：**Gemma 3n**（E2B/E4B）把庞大词表嵌入表卸载至外存按需读取，活跃内存压进 `1.5–3.0 GiB`；全面 **Apache-2.0** 的 **Gemma 4**（`arXiv:2607.02770`）须留意仅 `E2B / E4B / 12B Unified` 支持原生音频。
- **十兆到百兆级超轻量语音**：`KittenTTS 2`（1.6-bit 三值整包 `~492 MB`）、`Gradium Phonon`（15 语低至 `11.5 MB`）、`Kokoro-82M`（Apache-2.0 WebGPU 直跑）、`Kyutai Pocket-TTS`（100M M4 双核 `6×` 实时）、`Moonshine Tiny`（27M）与 `SenseVoice-Small`（234M）。商用零风险基线优先核对第 15 章 §15.5 四层许可（避开 `Higgs Audio / KittenTTS 2 / LFM2-Audio` 等营收或非商限制）。

**1-2-1 紧凑速查卡 · 量化 / 蒸馏 / 端侧六大关键技术栈**（云端量化与蒸馏实操配方见 [`HB-04 §5 · ARCH-45`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-5)，`llama.cpp-omni` 15k 行 C++ 端侧剖析见 [`HB-04 §3 · ARCH-41`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-3)）：

| 技术栈 | 一句话核心机制 | 两项关键工程边界 / 实测锚点 | 一手配方入口 |
|---|---|---|---|
| **`QuaRot`** | Hadamard 正交旋转在线摊平离群激活尖峰 | 消峰后保护 LLM 骨干 4-bit 精度；仍须过情感与擦音探针 | [`HB-04 §5`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-5)（`ARCH-45`） |
| **`SPAR-K`** | 每隔 $P$ 帧强制全深刷新复位浅层早退漂移 | $P=4$ 将漂移压低 `5.5×` 并省 `37.5%` 层算力；可叠加 `AudioKV` | [`HB-04 §5`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-5)（`ARCH-45`） |
| **`IntMeanFlow`** | 区间积分均速替代 JVP 反向传播蒸馏流匹配 | `2–4 NFE` 甜点区 `RTF = 0.08`（`12.5×` 实时）；盲压 1 步易哑擦音 | [`HB-04 §5`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-5)（`ARCH-45`） |
| **`ExecuTorch`** | PyTorch 原生导出直连 XNNPACK / CoreML / QNN / Vulkan | 适配 `<= 3 GiB` 手机端侧与 `T-Mimi` 混合精度；须检静态形状 | [`HB-04 §3`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-3)（`ARCH-41`） |
| **`mlx-audio`** | Apple Silicon 统一内存零拷贝原生音视频推理栈 | M 系列桌面跑 9B 量化无主机/设备拷贝；留意 ANE 偏好 FP16/INT8 | [`HB-04 §3`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-3)（`ARCH-41`） |
| **`LiteRT` / `LiteRT-LM.js`** | 安卓 NPU 与浏览器 WebGPU 轻量化多模态运行时 | 配合 Gemma 3n/4 PLE 压入 `1.5–3.0 GiB`；浏览器须管 `1–2 GiB` 配额 | [`HB-04 §3`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-3)（`ARCH-41`） |

<a name="sec-14-5-3"></a>

### 14.5.3 五大端侧芯片平台第一避坑点

| 端侧芯片平台 | 主力推理栈 | 核心优势 | 第一避坑点 |
|---|---|---|---|
| **Apple Silicon**（M/A 系列） | `llama.cpp-omni`、`mlx-audio`、CoreML | 统一内存零拷贝；ANE 极低功耗常驻卸载 | **ANE 偏好 FP16/INT8**：INT4 易静默回落 Metal GPU |
| **Qualcomm Hexagon NPU** | `QHexRT`、`VoiceAI-HexKL`、QNN / ExecuTorch | 全栈 NPU 常驻零 CPU 往返，低延迟语音核 | 传统 QNN 常缺原生 STFT/梅尔算子，须核静态形状对齐 |
| **MediaTek Dimensity APU** | `MediaTek NeuroPilot`、LiteRT、ExecuTorch | 安卓旗舰高能效 INT8 / W4A16 异构调度 | 频谱预处理易回落 CPU；务必实测逐算子落核与热节流 |
| **NVIDIA Jetson Orin / Thor** | `NVIDIA TensorRT-Edge-LLM`、TRT-LLM | 与云端同源 CUDA 生态，GPU 直算频谱 | Orin Nano `8 GiB` 限 `<= 4B`，9B 全模态需 `32/64 GiB` |
| **跨厂 PC / 浏览器 / 边缘 CPU** | `whisper.cpp`、`sherpa-onnx`、`LiteRT-LM.js` | 免 CUDA 跨厂加速与零服务端隐私部署 | 浏览器限 `1–2 GiB` 配额，须配 IndexedDB + `AudioWorklet` |

![图64 端侧与边缘全模态部署内存占用与延迟全景及 llama.cpp-omni 双水位滑窗 KV 锯齿控制](../figures/fig64_ch12_edge_llamacpp_ram_latency.png)

**看懂图 64**：左图 `(a)` 在 `4 GiB` 手机红线内精准落位 `T-Mimi`（`65.5 MiB / 4.4 ms`）、`Pocket-TTS`（`0.25 GiB / 200 ms`）与 `Gemma 3n / 4`（`2.2–3.1 GiB`）；`16 GiB` 桌面线附近落位 9B 全双工 `llama.cpp-omni`（`MiniCPM-o 4.5` 的 4-bit 权重约 `6.5 GiB`、含双脑 KV 运行态总内存约 `9.8–10.6 GiB` / `10–12 GiB`，适配 `16 GiB` 端侧）。右图 `(b)` 直观呈现红虚线无驱逐 OOM 与绿实线 `4000 → 3500` 双水位锯齿循环的生死分野。端到端云边配方另见 [`HB-07` 营 4](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-04)。

<a id="omni-mini-9a"></a>

> **Omni-Mini 零 GPU 贯通站 9a / 9（帧移 RTF 与三子系统异构量化预算）**
> 承接[站 8b](13_audio-reinforcement-learning.md#omni-mini-8b)，用纯 NumPy 锁死帧移 RTF 与三子系统异构量化信噪比（代码包 `ch13`），并配合 `toy10` 听诊：
>
> - **一键核验**：`.venv/bin/python -m codes.chapters.ch13.chapter13_experiments --exercise E14-04` 与 `--exercise E14-07`；
> - **动手填空**：补全 `codes/chapters/ch13/student/stubs.py` 的 `todo_e13_04_hop_normalized_rtf` 与 `todo_e13_07_hetero_quant_sqnr`，运行 `--mode student --check-student`；
> - **下一站**：前往收官站[第 15 章 · 站 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b)，完成评测红线复核与四层许可签收。

---

<a name="sec-14-6"></a>

## 14.6 部署决策卡、试听总账与配套习题

<a name="sec-14-6-1"></a>

### 14.6.1 云端与端侧一页部署决策卡

| 目标场景 | 首选引擎 / 运行栈 | 三子系统量化配比 | 核心稳态手段 | 第一防雷核查 |
|---|---|---|---|---|
| **云端百亿高并发** | `vLLM-Omni` / `SGLang-Omni` | Thinker `FP8` + 编码器 `FP8/BF16` + 声码器 `FP16` | 跨卡三池解耦 + SHM/NCCL 零拷贝 + 3:1 混合注意力 | 取 $\min(\text{BW}, \text{VRAM})$，防 44 B WAV 头假首包 |
| **云端 1B–7B 严 SLO 单卡** | `VoxServe` | 主干 `FP8/INT8` + 声码器 `FP16` | `100/32 SM` 空间切分 + `132 SM` 紧急车道 | 关同步派发气泡，盯 p99 `ICL` 与零卡顿 `Goodput` |
| **桌面 / 笔记本 9B 全双工** | `llama.cpp-omni`（5 份 GGUF） | Thinker `Q4_K_M` + Talker/编码器/声码器 `FP16` | 三线程异步流水 + `4000/3500` 滑窗 + RoPE 左移 | 核验 `-N_disc` 左移，防 ANE 4-bit 回落 |
| **手机 / 车载 `<= 3 GiB`** | `ExecuTorch` / `LiteRT-LM` / `TRT-Edge-LLM` | 主干 `INT4/PLE` + 编码器 `W4A8/INT8` + `T-Mimi` 末层 `FP32` | `2–4 NFE` MeanFlow/LSD + 频谱前端拆 CPU | 必测热节流、情感探针与 `broadcast_sibilant_zh.wav` 擦音 |

<a name="sec-14-6-2"></a>

### 14.6.2 试听音频总清单（同组共享增益校验）

以下 8 段 `16 kHz / 2.56 s` 对照 WAV 由 [`generate_ch13_audio.py`](../codes/chapters/ch13/examples/generate_ch13_audio.py) 基于真实人声母源确定性加工导出（同组严格共享增益，详见 [`MANIFEST.json`](../codes/chapters/ch13/audio/MANIFEST.json)），另配 Audio Pack v2 齿擦音压力母源；试听前请调低音量：

| 归属与组别 | 试听音频链接 | 核心量化读数与听辨焦点 |
|---|---|---|
| **Audio Pack v2 · §14.3.3** | [`broadcast_sibilant_zh.wav`](../assets/audio/v2/scenes/broadcast_sibilant_zh.wav) | `5.6 s` 中文密集齿擦音母源（4–8 kHz 占 `35.7%`），直连 `toy10 --in` 压测 |
| **组 A · 声码器（增益 `1.1357`）** | [FP32 参考](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav) / [内 INT8 尾 FP32](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) / [全 INT4 反例](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) | SI-SDR `34.7 → 7.4 dB`，全 INT4 长元音段冒出刺耳高频金属蜂鸣 |
| **组 B · 编码器（增益 `1.0008`）** | [安全档 `W4A8`](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) / [崩塌档 `W4A4`](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) | 8 dB 含噪 SI-SDR `23.2 → 7.1 dB`，`W4A4` 把清齿擦音糊成粗糙沙噪 |
| **组 C · ODE 蒸馏（增益 `1.1806`）** | [16 步参考](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) / [2 步 Euler 崩塌](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) / [2 步 MeanFlow](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) | SI-SDR `-19.7 → +18.9 dB`，验证 `8×` 减步下的清晰还原 |

### 配套动手微玩具与独立习题册（E14-01 ～ E14-18，共 18 题，含 CAP-14）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **18 道零 GPU 分阶练习（E14-01 ～ E14-18）**及独立系统设计大题 **`CAP-14`** 收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy10`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 10 --in assets/audio/v2/scenes/broadcast_sibilant_zh.wav`，亲耳对比“声码器末层 INT4 金属蜂鸣 vs 混合精度保擦音”（支持 `--student` 填坑验通）。
- **串联实战工坊（Workshop 4）**：运行 `.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline`，一键联调流式帧移 RTF、24 GiB FP8 显存账本与第 16 章安全门禁。
- **打开本章完整习题与分步解析**：[第 14 章 · 流式推理引擎、少步蒸馏、异构量化与端侧部署 · 配套习题册（18 题，含 CAP-14）](../exercises/ex14_streaming-serving-edge.md)（直达 [CAP-14 系统设计大题](../exercises/ex14_streaming-serving-edge.md#cap-14)）
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E14-01` 或 `check ch14`

> **本章 3 句接力棒**
>
> 1. 承接第 12～13 章微调对齐后的模型，本章把一套全模态系统从单路 `0.3%` 利用率的 H100 一路优化到手机端侧。
> 2. 记住三条不可妥协的部署铁律：算并发永远取 $\min(\text{BW}, \text{VRAM})$、控 p99 必须把计算墙与带宽墙物理隔开、做量化绝不把只占 `1%～6%` 权重的声码器压成全 INT4。
> 3. 引擎跑快了、显存省下来了，但怎么证明它没有靠归一化漏洞、染色指标或非商语料刷出假高分？翻开[第 15 章](15_evaluation-benchmarks-selection.md)，走进 5 场真实失真评审会。

## 延伸阅读与核心文献

1. Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. CACM, 52(4).
2. Kwon, W. et al. (2023). *PagedAttention (vLLM)* (`arXiv:2309.06180`); Zheng, L. et al. (2024). *RadixAttention (SGLang)* (`arXiv:2312.07104`).
3. Kamahori, K. et al. (2026). *VoxServe: Streaming-Centric Serving System for Speech Language Models* (`arXiv:2602.00269`).
4. Qwen Team (2025–2026). *Qwen2.5-Omni* (`arXiv:2503.20215`), *Qwen3-Omni* (`arXiv:2509.17765`) & *Qwen3-TTS* (`arXiv:2601.15621`).
5. Lee, S.-g. et al. (2023). *BigVGAN* (`arXiv:2206.04658`); Wu, H. et al. (Meta, 2026). *T-Mimi* (`arXiv:2601.20094`).
6. Ding, S. et al. (2022). *4-Bit Conformer QAT* (`arXiv:2203.15952`); Söhler, A. et al. (2025). *Quantizing Whisper-small* (`arXiv:2511.08093`); Geng, M. et al. (2026). *Qwen2-Audio Quantization Case Study* (`arXiv:2609.26823`).
7. Ashkboos, S. et al. (2024). *QuaRot* (`arXiv:2404.00456`); Liu, Z. et al. (2024/2025). *KIVI* (`arXiv:2402.02750`) & *SpinQuant* (`arXiv:2405.16406`).
8. Frans, K. et al. (2024). *Shortcut Models* (`arXiv:2410.12557`); Geng, Z. et al. (2025). *MeanFlow* (`arXiv:2505.13447`); Wang, W. et al. (2025). *IntMeanFlow* (`arXiv:2510.07979`); Boffi, N. M. et al. (2025). *LSD* (`arXiv:2505.18825`); Rouard, S. et al. (2025). *CALM & Pocket-TTS* (`arXiv:2509.06926`).
9. Park, K. et al. (2026). *Triage* (`arXiv:2609.38878`); Sajid, S. et al. (2026). *AudioTETRIS* (`arXiv:2610.13600`); Huang, H.-Y. et al. (2026). *SPAR-K* (`arXiv:2603.09215`); Wang, Y. et al. (2026). *AudioKV* (`arXiv:2604.06694`).
10. Yanuka, M. et al. (2025). *PCG Speculative Decoding in Speech* (`arXiv:2511.13732`); Bian, Y. et al. (2026). *Speculative Listening* (`arXiv:2611.06982`); Zhang, S. et al. (2026). *EAGLE-ASR* (`arXiv:2610.13506`).
11. Google DeepMind (2025–2026). *Gemma 3n* & *Gemma 4 Technical Report* (`arXiv:2607.02770`); OpenBMB (2026). *MiniCPM-o 4.5 & llama.cpp-omni*.
