# 第 14 章 · 流式推理引擎、少步蒸馏、异构量化与端侧部署

🌐 **简体中文** ｜ [English](../chapters_en/14_streaming-serving-edge.md)

把 [第 12 章](12_multimodal-sft-and-preference.md) 与 [第 13 章](13_audio-reinforcement-learning.md) 精心微调与强化对齐好的高分全模态模型，真正搬上生产机柜与手机芯片时，工程现实往往会先浇三盆冷水：一台标称近千 TFLOPS 算力的 H100 显卡，运行 70 亿参数模型做单路实时对话时，矩阵计算单元利用率常不足百分之一；而一旦抬高并发，显存带宽与声码器排队抖动又会把首包推过两百毫秒红线；若直接搬上端侧做全模型 4-bit 量化，合成人声更会出现金属滋滋声，且在文本指标看似平稳时抹杀情感识别能力。

本章开启第五部分生产落地与验收篇——**流式推理引擎、少步蒸馏、异构量化与端侧部署**，依次回答五个核心工程问题：流式解码为何受制于 HBM 带宽墙、解耦引擎与单卡 SM 切分如何压住尾延迟、三子系统为何必须异构量化、少步流匹配蒸馏与动态剪枝如何减负，以及端侧如何靠滑窗 KV 与 RoPE 平移在紧致内存内持续实时交互。

> **前置门槛与双轨阅读指引**：本章跨越 **关卡 1B + 2b + 3（Gate 1B+2b+3）**，默认读者已掌握[第 0 章](00_math-foundations.md)的 PCM 量化信噪比、波峰因数、KV 缓存字节算术与 1D RoPE，以及[第 1 章](01_problem-definition.md)的 KV 显存主讲账本与帧移归一化 RTF、[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2)的 OT-CFM 直线流基础，并了解第 3～4 章的神经编解码器与 Thinker–Talker 双系统架构。正文采用双轨编排：**核心主干**涵盖 §14.1～§14.3 与 §14.5～§14.6，首遍阅读可跳过标有 `[★★ 进阶选读]` 的 §14.4 少步流匹配蒸馏与长音频动态计算折叠块及 §14.3.1 末的二阶 Hessian 灵敏度。完整引擎历史对比与端侧芯片全表见课程站 [`ecosystem.html`](../site/ecosystem.html) 与研究手册 [`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)。本章三个纯 NumPy 零 GPU 算法核位于 [`kv_cache_vram.py`](../codes/chapters/ch13/core/kv_cache_vram.py)、[`hetero_quantization.py`](../codes/chapters/ch13/core/hetero_quantization.py) 与 [`consistency_pruning_toy.py`](../codes/chapters/ch13/core/consistency_pruning_toy.py)，18 道练习入口为 [`chapter13_experiments.py`](../codes/chapters/ch13/chapter13_experiments.py)，配套零安装互动沙盒为 [**Lab 6：异构量化声码器试听与显存并发计算器**](../assets/readme/lab/lab06_quantization_vram_spatial.html)。

> **初学者四格直觉速览卡（读本章前先建立四把标尺，完整评测规范见[第 15 章](15_evaluation-benchmarks-selection.md)）**
>
> - **① 速度标尺（`RTF` 与 `TTFA`）**：流式实时率 $\mathrm{RTF} = T_{\mathrm{comp}} / D_{\mathrm{hop}}\ (\downarrow)$ 按**新增音频帧移** $D_{\mathrm{hop}}$（每轮新吐出的一小口语音时长）核算，倒数为 $\mathrm{RTFx} = 1/\mathrm{RTF}\ (\uparrow)$。首包音频延迟 $\mathrm{TTFA}\ (\downarrow)$ 只计到第一帧可播放 PCM（未经压缩的原始采样波形）抵达，而非服务端提前冲刷 44 字节 WAV 文件头（刚寄出的空纸箱单号，里面还没装声音）的虚假 $\mathrm{TTFB}$。
> - **② 稳定性标尺（`ICL`、`Jitter` 与 `Goodput`）**：平均 $\mathrm{RTF} < 1$ 不等于零卡顿。必须同时看相邻块间隔 $\mathrm{ICL}_i\ (\downarrow)$、块间抖动 $\mathrm{Jitter}\ (\downarrow)$，以及在 $\mathrm{TTFA}$ 上限与零卡顿约束下扛住的请求速率 $\mathrm{Goodput}_{\mathrm{SLO}}\ (\uparrow)$。
> - **③ 内存标尺（`N7` 单位约定）**：显存、内存与 KV 缓存统一采用二进制 `MiB`（$2^{20}\ \mathrm{B}$）与 `GiB`（$2^{30}\ \mathrm{B}$）；音频码率、包下载体积与网络带宽采用十进制 `bps/kbps`、`MB` 与 `MB/s`。
> - **④ 听感标尺（评测红线 4）**：量化或少步蒸馏上线前，不能只看转写 WER 或译文 chrF，必须加测副语言情感、高频擦音保真度与规模不变信噪失真比 $\mathrm{SI\text{-}SDR}\ (\uparrow)$。

### 本章要点快速索引

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| Prefill/Decode Roofline、双流 KV 增量、延迟雪球与投机解码（[§14.1](#sec-14-1)） | 式 (14-1) ～ 式 (14-6) | 图 59、图 14-SVG | [`E14-01`](#e14-01) ～ [`E14-04`](#e14-04) |
| 生产级解耦 Serving、隐状态 IPC 与单卡 SM 空间切分（[§14.2](#sec-14-2)） | 式 (14-7) ～ 式 (14-8) | 图 125、图 60 | [`E14-05`](#e14-05)、[`E14-06`](#e14-06) |
| 三子系统异构量化、1.6-bit 三值体积与 BigVGAN Snake 悬崖（[§14.3](#sec-14-3)） | 式 (14-9) ～ 式 (14-13) | 图 126、图 61、Lab 6 | [`E14-07`](#e14-07) ～ [`E14-11`](#e14-11) |
| 少步流匹配蒸馏、SPAR-K 周期早退与端侧滑窗 KV/RoPE 平移（[§14.4–§14.5](#sec-14-4)） | 式 (14-14) ～ 式 (14-23) | 图 62、图 63、图 127、图 64 | [`E14-12`](#e14-12) ～ [`E14-18`](#e14-18) |

### 本章核心符号速查

| 符号 | 含义与工程角色 | 单位 / 取值范围 |
|---|---|---|
| $P_{\max},\; B_{\mathrm{HBM}},\; I,\; I^*$ | 硬件峰值算力、HBM 带宽、算术强度与 Roofline 拐点 | `TFLOPS`、`TB/s`、`FLOP/B` |
| $M,\; B,\; S_{\mathrm{step}},\; C_{\max}$ | 单步总步长 $B\cdot S_{\mathrm{step}}$、并发路数、步长与实时并发上限 | 正整数、路数 |
| $W_{\mathrm{bytes}},\; K_{\mathrm{tok}},\; \eta_{\mathrm{bw}}$ | 单步活跃权重字节、单 token 全层 KV 字节与有效带宽利用率 | `B`、`KiB`、$(0,1]$ |
| $D_{\mathrm{hop}},\; \mathrm{TTFA},\; \mathrm{ICL}_i$ | 音频帧移时长、首帧可播 PCM 到达延迟与相邻块到达间隔 | `ms` |
| $\alpha,\; K,\; \gamma,\; S_{\mathrm{spec}}$ | 投机解码单步接受率、草稿长度、草稿耗时比与有效加速比 | $[0,1)$、正整数、$>0$ |
| $\Delta_B,\; \mathrm{CF},\; \mathrm{SQNR}_{\mathrm{dB}}$ | $B$ 比特均匀量化步长、信号波峰因数与量化信噪比 | 实数、无量纲 / `dB`、`dB` |
| $\alpha_{\mathrm{snk}}$ | BigVGAN `Snake` 周期激活频率参数（显式下标区别于投机解码接受率 $\alpha$） | 正实数（常用 $5.0$） |
| $P,\; \lambda_{\mathrm{kv}},\; \delta_{\mathrm{sh}},\; \kappa_{\mathrm{ref}}$ | `SPAR-K` 刷新周期、漂移衰减、浅层注入与全深复位系数 | 正整数、$(0,1)$、$>0$ |
| $N_{\mathrm{keep}},\; N_{\mathrm{disc}},\; \mathbf{R}(\cdot)$ | 端侧滑窗永久保留前缀、单次驱逐量与 RoPE 正交旋转矩阵 | token 数、正交矩阵 |

---

<a name="sec-14-1"></a>

## 14.1 流式推理硬件物理：Prefill/Decode Roofline、双流 KV 增量与流式延迟雪球

与纯文本大语言模型“一次 Prefill、再逐词自回归”的单阶段循环不同，全模态语音模型构成一张**多速率有状态流式计算图**。连续声波以 16～24 kHz 涌入因果编码器，在 12.5～50 Hz 下与视频和文本 token 汇聚到 Thinker 推理主干，再经 Talker 声学主干与因果或流匹配声码器逐块还原为 24 kHz 波形。

要为这套流水线做好容量规划，第一步是厘清硬件 Roofline 与显存账本的硬物理边界。

<a name="sec-14-1-1"></a>

### 14.1.1 物理与信息论直觉：为何流式音频解码卡死在 HBM 带宽墙

把一块现代数据中心 GPU 想象成一座配备百名顶级大厨的巨型厨房：矩阵计算单元（Tensor Core）相当于大厨挥刀切菜的速度，而高带宽显存（HBM3）相当于从冷库往灶台运送食材的唯一走廊。一次全模态对话分成截然不同的两道工序。

在 **Prefill** 阶段，系统把用户刚说完的几秒音频、几帧视频与长系统提示打包送进模型，一次性算完上千个 token。食材搬进厨房一次，就能连做上千道菜，大厨火力全开，瓶颈在于算力本身。

到了**流式解码（Decode）**阶段，模型每 40～80 ms 必须吐出下一个文本或声学 token，才能赶上扬声器的实时播放节拍。每生成一个 token，显卡都要把几十亿个权重参数从 HBM 走廊完整搬运一遍，却只拿它乘以一个孤零零的向量。大厨们几乎全程站在灶台边空等食材送达，此时即使换上算力翻倍的新卡，若显存带宽没有同步拓宽，单路音频生成速度也纹丝不动。

<a name="sec-14-1-2"></a>

### 14.1.2 核心组 1 与组 2：Roofline 算术强度、H100 `1%` 利用率根因与实时并发上限

**算术强度（Arithmetic Intensity）** $I$ 的定义很直接：**每从显存搬运 1 字节数据，能顺手完成多少次浮点运算**，单位为 $\mathrm{FLOP/B}$。先用 $4 \times 4$ 微型 FP16 线性层心算找感觉：权重有 $16$ 个数（$32\ \mathrm{B}$），每次前向做乘加 $2 M \times 4 \times 4 = 32M\ \mathrm{FLOP}$，读写激活共 $2M(4+4) = 16M\ \mathrm{B}$。单路 $M=1$ 时仅 $I = 32/(32+16) = \mathbf{0.67\ \mathrm{FLOP/B}}$；凑齐 $M=32$ 路并发后，权重只搬 1 次，强度升至 $1024/544 \approx \mathbf{1.88\ \mathrm{FLOP/B}}$。

#### 核心式 1：Roofline 双天花板、拐点与线性投影算术强度（`E14-01`）

显卡实际算力同时受两块天花板夹击：一块是算力顶 $P_{\max}$（大厨全速切菜的极限），另一块是供货顶 $I \cdot B_{\mathrm{HBM}}$（走廊每秒运送 $B_{\mathrm{HBM}}$ 字节，每字节数据配 $I$ 次浮点运算）。真实速度只能取两者短板，令两线相交 $I^* \cdot B_{\mathrm{HBM}} = P_{\max}$ 解出拐点 $I^*$：

$$
P_{\mathrm{att}}(I) = \min\!\left(P_{\max},\; I \cdot B_{\mathrm{HBM}}\right), \qquad I^* = \frac{P_{\max}}{B_{\mathrm{HBM}}} \tag{14-1}
$$

> **符号速译**：$P_{\max}$ 为硬件峰值矩阵算力（`FLOP/s`），$B_{\mathrm{HBM}}$ 为显存峰值带宽（`B/s`），$I^*$ 为算力顶与供货顶交点处的硬件拐点（`FLOP/B`），$P_{\mathrm{att}}(I)$ 为算术强度 $I$ 下的可达算力上界。

对并发路数 $B$、单步处理 token 数 $S_{\mathrm{step}}$（记总步长 $M = B \cdot S_{\mathrm{step}}$）的线性投影 $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$，一次乘加含 1 次乘法与 1 次加法（共 `2 FLOP`），故总运算量为 $2 M d_{\mathrm{in}} d_{\mathrm{out}}$；显存流量由读权重 $b_w d_{\mathrm{in}} d_{\mathrm{out}}$、读输入 $b_a M d_{\mathrm{in}}$ 与写输出 $b_a M d_{\mathrm{out}}$ 三笔账相加构成，分子分母同除以 $M d_{\mathrm{in}} d_{\mathrm{out}}$ 得算术强度：

$$
I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{2 M d_{\mathrm{in}} d_{\mathrm{out}}}{b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a M (d_{\mathrm{in}} + d_{\mathrm{out}})} = \frac{2}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{out}}} + \dfrac{1}{d_{\mathrm{in}}}\right)} \tag{14-2}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $P_{\max},\; B_{\mathrm{HBM}}$ | 硬件 | 显卡稠密矩阵峰值算力与高带宽显存峰值带宽 | `FLOP/s`（H100 FP16 `989 TFLOPS`）、`B/s`（`3.35 TB/s`） |
| $I^*,\; P_{\mathrm{att}}(I)$ | 目标 | 算力区与带宽区的硬件拐点，以及实测可达算力上界 | `FLOP/B`（H100 FP16 `295.22` / FP8 `590.75`）、`FLOP/s` |
| $M = B \cdot S_{\mathrm{step}}$ | 输入 | 单次矩阵乘并行处理的 token 总数（并发路数 $\times$ 步长） | 正整数（单路解码 $M=1$，长音频 Prefill $M=2048$） |
| $d_{\mathrm{in}},\; d_{\mathrm{out}}$ | 结构 | 线性层输入与输出隐藏维度 | 正整数（典型 `4096`） |
| $b_w,\; b_a$ | 精度 | 单个权重参数与单个激活元素的字节宽 | `B`（FP16 取 `2`，FP8 取 `1`，INT4 权重取 `0.5`） |

> **30 秒工况对照表（H100 SXM，FP16 拐点 $I_{\mathrm{FP16}}^* = 295.22\ \mathrm{FLOP/B}$，$4096\times 4096$ 方阵，`E14-01`）**：

| 推理工况 | 总步长 $M$ | 算术强度 $I$（`FLOP/B`） | Tensor Core 利用率 | 硬件受限区与工程含义 |
|---|---:|---:|---:|---|
| **单路实时解码** | `1` | **`0.9995`** | **`0.339%`**（`< 1%`） | 深陷带宽墙，超 `99.6%` 算力空等权重搬运 |
| **批处理解码** | `32` | **`31.508`** | `10.67%` | 权重摊销 `31.5×`，仍处于带宽受限区 |
| **算力拐点临界** | **`345`** | **`295.22`** | `100.0%` | 刚好跨过拐点，FP16 与 FP8 临界步长相同 |
| **长音频 Prefill** | `2048` | **`1024.0`** | **`100.0%`** | 彻底进入算力饱和平台，吃满矩阵计算单元 |

<details data-pdf-mode="open-compact">
<summary>代数化简与临界步长求解：为何 H100 FP16 与 FP8 的临界批次大小同为 345</summary>

对 $d_{\mathrm{in}} = d_{\mathrm{out}} = d = 4096$、$b_w = b_a = b$ 的方阵，将式 `(14-2)` 分子分母同乘 $M$ 化简为：

$$
I(M) = \frac{2}{\dfrac{b}{M} + \dfrac{2b}{d}} = \frac{2M}{b\,(1 + 2M/d)}
$$

- **FP16 临界解（$b = 2$）**：上式化为 $I_{\mathrm{FP16}}(M) = \frac{M}{1 + 2M/4096}$。令 $I_{\mathrm{FP16}}(M^*) = I_{\mathrm{FP16}}^* = 295.22$，移项得 $M^*\bigl(1 - 2\times 295.22 / 4096\bigr) = 295.22$，解出 $M^* = 295.22 / 0.85585 \approx \mathbf{344.9 \approx 345}$（忽略激活项的小批量近似为 `295`）。
- **FP8 抵消直觉（$b = 1$）**：切到 FP8 后，每个元素字节宽减半使算术强度翻倍 $I_{\mathrm{FP8}}(M) = 2 I_{\mathrm{FP16}}(M)$，同时 H100 FP8 峰值算力 `1979 TFLOPS` 恰好翻倍使拐点也翻倍至 $I_{\mathrm{FP8}}^* = 590.75 \approx 2 I_{\mathrm{FP16}}^*$。方程左右同乘 `2` 正好抵消，临界步长仍为 $M^* \approx \mathbf{345}$！
- **退化极限**：$M \ll d$ 时 $I \approx 2M/b_w$（压低权重字节宽直接成倍抬升算术强度）；$M \to \infty$ 时收敛至上界 $I_\infty = d/b_a$。

</details>

#### 核心式 2：连续批处理与 HBM 实时并发上限（`E14-02`）

拓展到 $C$ 路并发实时解码时，需抓住一条核心分工：**活跃权重 $W_{\mathrm{bytes}} = P_{\mathrm{act}} b_w$ 由全部并发共享，每步只从 HBM 搬运一次（不乘 $C$）；而每路用户的对话历史各不相同，KV 缓存 $S \cdot K_{\mathrm{tok}}$ 必须各自独占（乘以 $C$）**。为赶上帧率 $f_r$（帧移 $D_{\mathrm{hop}} = 1/f_r$），总搬运时间不超过单帧时长，移项整理得出并发上限：

$$
t_{\mathrm{step}}(C) = \frac{W_{\mathrm{bytes}} + C \cdot S \cdot K_{\mathrm{tok}}}{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}} \le \frac{1}{f_r} \quad\Longrightarrow\quad C_{\max}^{\mathrm{BW}} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{14-3}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $P_{\mathrm{act}},\; W_{\mathrm{bytes}} = P_{\mathrm{act}} b_w$ | 状态 | 单步活跃参数量与每解码步从显存搬运一次的活跃权重总字节数 | 参数数、`B`（稠密全搬，MoE 仅搬激活专家） |
| $S,\; K_{\mathrm{tok}}$ | 状态 | 单路会话上下文总 token 数与单 token 全层 KV 字节 | token 数、`B`（32 层 8 KV 头 FP16 占 `128 KiB`） |
| $\eta_{\mathrm{bw}},\; f_r$ | 调控 | 显存有效带宽利用率与编解码帧率 | $(0,1]$（默认 `0.75`）、`Hz`（`12.5` 或 `50`） |
| $t_{\mathrm{step}}(C),\; C_{\max}^{\mathrm{BW}}$ | 目标 | $C$ 路并发下的单步搬运耗时与不欠载纯带宽并发上限 | `s`（需 $\le 1/f_r$）、非负整数路数 |

> **退化极限自检**：当 $W_{\mathrm{bytes}} \ge \eta_{\mathrm{bw}} B_{\mathrm{HBM}}/f_r$ 时截断得 $C_{\max}^{\mathrm{BW}}=0$（如 70B FP16 在 50 Hz 下连 1 路也无法实时）。

![图59 全模态流式推理 Prefill 与 Decode 阶段 Roofline 算术强度及 HBM 带宽并发上限](../figures/fig59_ch12_prefill_decode_roofline.png)

**三问读懂图 59**：① **左图 `(a)` 中为什么批处理到 `B=32` 仍未跨过斜坡？** 以 FP16 拐点 $I^*=295$ 为界，单路解码红/褐点深陷左下带宽墙，紫点 `B=32` 虽把吞吐抬升三十倍仍低于拐点，唯有蓝点 `长音频 Prefill` 进入右侧算力饱和平台；② **右图 `(b)` 中 50 Hz 双轨为何断崖式跌至 4 路？** 帧移缩至 `20 ms` 且双轨上下文膨至 60K，单步带宽预算缩水 4 倍而单路 KV 暴涨 7.3 倍，绿线（MoE FP8 12.5 Hz `368 路`）与红线（`4 路`）拉开近百倍差距；③ **如何避免被 `368 路` 误导？** 容量规划必须联立显存上限取 $\min(C_{\max}^{\mathrm{BW}},\, C_{\max}^{\mathrm{VRAM}})$。

> **30 秒代入验算与双账本对照（`E14-02`）**：单卡 80 GiB H100（$\eta_{\mathrm{bw}}=0.75$，有效带宽 $2512.5\ \mathrm{GB/s}$），32 层 8 KV 头 $d_k=128$ 主干（FP16 单 token KV `128.0 KiB`，FP8 `64.0 KiB`），核算 10 分钟音频会话（12.5 Hz 单工纯音频为 `7,500` 步，下表取 `8K = 8,192` 含系统提示与文本开销，对应 `1.00 GiB`；50 Hz 双轨取 `60K = 60,000` 步）：

| 部署方案（10 分钟会话，单卡 H100 80 GiB） | 活跃权重 $W_{\mathrm{bytes}}$ / 单帧预算 | 单路 KV | 带宽上限 $C_{\max}^{\mathrm{BW}}$ | 80 GiB 容量估算 $C_{\max}^{\mathrm{VRAM}}$ | 实际受限因素 $\min$ |
|---|---|---|---:|---:|---|
| **7.6B 稠密 FP16 · 12.5 Hz**（8K） | `14.2 GiB`（`15.2 GB`）/ `201.0 GB` | `1.00 GiB` | **173 路** | **~61 路** | 先撞 **VRAM 容量墙** |
| **3.3B 激活 MoE FP8 · 12.5 Hz**（8K） | `3.07 GiB`（`3.3 GB`）活跃 / `201.0 GB` | `0.50 GiB` | **368 路** | **~96 路** | 先撞 **VRAM 容量墙** |
| **7.6B 稠密 FP16 · 50 Hz 双轨**（60K） | `14.2 GiB`（`15.2 GB`）/ `50.25 GB` | `7.32 GiB` | **4 路** | **~8 路** | 先撞 **HBM 带宽墙** |

表中并发上限 $C_{\max}^{\mathrm{BW}}$ 必须先**全部统一换算为十进制 `GB`**再代入式 `(14-3)`（因 `1.00 GiB = 1.0737 GB`、`0.50 GiB = 0.5369 GB`、`7.324 GiB = 7.8643 GB`，漏换算直接拿二进制除十进制会凭空多算约 `7.4%` 假路数）：

| 方案（统一十进制 `GB` 代入式 `14-3`） | 分子：单帧带宽预算 − 活跃权重 | 分母：单路 KV（十进制） | 商与向下取整 $C_{\max}^{\mathrm{BW}}$ |
|---|---|---|---|
| **1. 7.6B 稠密 FP16 · 12.5 Hz**（8K） | `(201.00 - 15.20) = 185.80 GB` | `1.0737 GB`（`1.00 GiB`） | `185.80 / 1.0737 = 173.04` $\Rightarrow$ **`173` 路** |
| **2. 3.3B 激活 MoE FP8 · 12.5 Hz**（8K） | `(201.00 - 3.30) = 197.70 GB` | `0.5369 GB`（`0.50 GiB`） | `197.70 / 0.5369 = 368.24` $\Rightarrow$ **`368` 路** |
| **3. 7.6B 稠密 FP16 · 50 Hz 双轨**（60K） | `(50.25 - 15.20) = 35.05 GB` | `7.8643 GB`（`7.32 GiB`） | `35.05 / 7.8643 = 4.46` $\Rightarrow$ **`4` 路** |

第 2 行 MoE 单路仅需 `1.527 ms`（7.6B 稠密为 `6.477 ms`），纯带宽上限高达 `368` 路；但 30B FP8 全部专家常驻显存占 `27.9 GiB`，扣去 4 GiB 余量后容量上限仅 $\lfloor(80-27.9-4)/0.50\rfloor = \mathbf{96}$ 路，会先撞显存容量墙。

> **失效边界**：式 `(14-3)` 忽略核函数启动与宿主调度开销；未启用 CUDA Graph 时小批量 Python 调度会提前截断吞吐，长上下文多并发常先触及显存容量上限而非带宽上限。

<a name="sec-14-1-3"></a>

### 14.1.3 核心组 3：双流 Thinker–Talker KV 缓存与解耦显存增量账本

单流 GQA 的 KV 缓存主讲公式已在[第 1 章 §1.2 式 (1-5)](01_problem-definition.md#sec-1-2)完整推导（$M_{\mathrm{KV}} = 2 L_{\mathrm{lyr}} B n_{\mathrm{kv}} d_k S b_{\mathrm{kv}}$，10 分钟 12.5 Hz 单工语音单路约占 `1 GiB`）。全模态双系统（如 Qwen2.5/3-Omni、MiniCPM-o 4.5）在此基础上引入两项**核心增量**：其一是 Thinker 与 Talker 各自维护不同层数、头数与上下文长度的双套 KV 缓存，加上因果编码器环形缓冲与声码器滑窗工作区；其二是四个子模块采取完全不同的量化字节宽 $b_{(\cdot)}$。

按全局符号 `N4` 与 `N7`（二进制 `MiB`/`GiB`），先把 $B$ 路并发总显存拆成六笔大账与四模块异构权重之和：

$$
M_{\mathrm{total}} = M_{\mathrm{weights}} + M_{\mathrm{KV}}^{\mathrm{think}} + M_{\mathrm{KV}}^{\mathrm{talk}} + M_{\mathrm{enc}} + M_{\mathrm{voc}} + M_{\mathrm{ovh}}, \qquad M_{\mathrm{weights}} = \sum_{u \in \{\mathrm{think},\,\mathrm{talk},\,\mathrm{enc},\,\mathrm{voc}\}} P_u b_u
$$

> **符号速译**：$M_{\mathrm{total}}$ 为总运行显存，$M_{\mathrm{weights}}$ 为四模块权重总占用，$P_u$ 与 $b_u$ 分别为模块 $u$ 的参数量与单参数字节宽；$M_{\mathrm{enc}}, M_{\mathrm{voc}}, M_{\mathrm{ovh}}$ 依次为音频编码缓冲、声码器工作区与框架开销。其中 `Q4_K_M` 为 `0.56 B/param`（比纯 4-bit 的 `0.50 B` 多出 `0.06 B`），多出的部分正是各量化分组保存缩放系数与零点常数的开销。

再单独核算双脑各自的 KV 缓存，用占位上标 $^{(\cdot)}$ 依次代指 `think` 与 `talk`（`E14-03`）：

$$
M_{\mathrm{KV}}^{(\cdot)} = 2\, L_{\mathrm{lyr}}^{(\cdot)}\, B\, n_{\mathrm{kv}}^{(\cdot)}\, d_k^{(\cdot)}\, S^{(\cdot)}\, b_{\mathrm{kv}} \tag{14-4}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $M_{\mathrm{total}},\; M_{\mathrm{weights}}$ | 目标 | 系统总运行显存与四模块异构权重总占用 | 二进制 `GiB`（$2^{30}\ \mathrm{B}$） |
| $P_u,\; b_u$ | 结构/精度 | Thinker、Talker、编码器、声码器参数量与单参数字节宽 | $b \in \{0.20\ (\text{1.6b}), 0.50\ (\text{INT4}), 0.56\ (\text{Q4-K-M}), 1.0, 2.0\}$ |
| $M_{\mathrm{KV}}^{(\cdot)}$ | 状态 | 占位上标 $^{(\cdot)}$ 分别取 `think` / `talk` 对应的双脑 KV 缓存 | `MiB / GiB`，随通话时长 $O(B\cdot S)$ 线性增长 |
| $L_{\mathrm{lyr}}^{(\cdot)},\; n_{\mathrm{kv}}^{(\cdot)},\; d_k^{(\cdot)}$ | 结构 | 对应子系统的层数、KV 头数与单头维度 | 正整数（Thinker `36 / 8 / 128`，Talker `20 / 4 / 64`） |
| $B,\; S^{(\cdot)},\; b_{\mathrm{kv}}$ | 状态/精度 | 并发路数、对应子系统序列步数与 KV 单元素字节宽（因子 `2` 计 K/V 两份） | 路数、token 数、`B`（FP16 取 `2`，FP8 取 `1`） |
| $M_{\mathrm{enc}},\; M_{\mathrm{voc}},\; M_{\mathrm{ovh}}$ | 缓冲 | 因果音频编码激活、声码器滑窗工作区与框架运行时开销 | `MiB`，通常为 $O(1)$ 有界常数 |

> **30 秒逐项记账表（9B 端侧全模态单路 $B=1$ 显存总账，`E14-03`）**：

| 显存账目 | 规模与配置 | 精度 / 字节宽 | 占用（`GiB`） | 占比与工程意义 |
|---|---|---|---:|---|
| **1. Thinker 权重** | `8.0B` 主干参数 | `Q4_K_M`（`0.56 B/p`） | `4.172` | 占总权重 `69.1%` / 总显存 `43.0%` |
| **2. Talker + 编码器权重** | `0.35B + 0.45B` | `FP16`（`2.0 B/p`） | `1.490` | 占总权重 `24.7%`，守住声学前端 |
| **3. 声码器权重** | `0.20B` 波形还原头 | `FP16`（`2.0 B/p`） | **`0.373`** | 仅占总权重 **`6.17%`** / 总显存 **`3.8%`** |
| **4. Thinker KV 缓存** | `36L × 8H × 128`, `S=8192` | `FP16`（`1152.0 MiB`） | `1.125` | 与第 0/1 章公式核对误差 `0.0` |
| **5. Talker KV 缓存** | `20L × 4H × 64`, `S=2048` | `FP16`（`40.0 MiB`） | `0.039` | 声学短窗缓存开销极低 |
| **6. 编码/声码与运行缓冲** | 有界工作区与框架常驻 | `2560 MiB` 常数 | `2.500` | 合计权重 `6.035` + 总计 **`9.699 GiB`** |

上表总计 **`9.699 GiB`**，稳落 `12 GiB` 消费级设备内；声码器仅占总权重的 `6.17%`，这是 §14.3 死守声码器精度的直接经济依据。另计 10 分钟音频上下文税：12.5 Hz 单工 `7,500`、全双工 `15,000`、50 Hz 单工 `30,000` token。

> **打破长对话线性 KV 墙**：衔接[第 6 章 §6.4.3 式 (6-30)](06_multistream-omni-architectures.md#sec-6-4-3)，60 分钟 12.5 Hz 语音（45,000 token）全 GQA 需 `5.493 GiB`；改用 **3:1 混合注意力骨干**（仅 8 层 GQA + 24 层定长 **Gated DeltaNet**——一种带门控遗忘机制的固定大小线性状态更新层，显存不随通话时长膨胀）可将总状态压至约 **`1.38 GiB`**（`-75%`），但循环状态无法原地驱逐前缀，回滚须存检查点。

> **失效边界**：混用十进制 `GB`（$10^9$）与二进制 `GiB`（$2^{30}$）会制造 `7.4%` 的账面缺口，在 12 GiB 卡边界直接引发 OOM；且未计入视觉高帧率输入时的 Prefill 临时激活峰值。

<a name="sec-14-1-4"></a>

### 14.1.4 核心组 4 与组 5：流式分块延迟雪球与编解码器投机解码加速

[第 1 章 §1.4 式 (1-6)](01_problem-definition.md#sec-1-4)已经严格证明为何流式实时率 $\mathrm{RTF}$ 必须按新增帧移 $D_{\mathrm{hop}}$ 而非感受野窗长 $D_{\mathrm{win}}$ 归一化（误除窗长会系统性低报负载）。进入生产流式服务后，更隐蔽的工程暗礁在于：**即使按帧移核算的平均 $\mathrm{RTF} < 1$，单次调度尖峰依然会滚出连续多块的“延迟雪球”**。

#### 核心式 4：流式分块到达间隔、抖动与零卡顿有效吞吐（`E14-04`）

先界定按新增帧移 $D_{\mathrm{hop}}$ 核算的平均实时率与倍速：

$$
\mathrm{RTF} = \frac{\overline{T}_{\mathrm{comp}}}{D_{\mathrm{hop}}}, \qquad \mathrm{RTFx} = \frac{1}{\mathrm{RTF}}
$$

> **符号速译**：$\overline{T}_{\mathrm{comp}}$ 为单声学块平均计算耗时（`ms`），$D_{\mathrm{hop}}$ 为新增音频帧移时长（`ms`），$\mathrm{RTF}$ 与 $\mathrm{RTFx}$ 分别为实时因子与实时倍速。

再定义客户端第 $i$ 块到达时刻 $t_{\mathrm{arr}, i}$ 决定的相邻到达间隔、抖动均值绝对偏差与零卡顿有效吞吐：

$$
\mathrm{ICL}_i = t_{\mathrm{arr}, i} - t_{\mathrm{arr}, i-1}, \qquad
\mathrm{Jitter}_{\mathrm{MAD}} = \frac{1}{N - 1}\sum_{i=2}^{N}\bigl|\mathrm{ICL}_i - \overline{\mathrm{ICL}}\bigr|, \qquad
\mathrm{Goodput}_{\mathrm{SLO}} = \frac{\#\{\mathrm{TTFA} \le T_{\mathrm{SLO}} \;\land\; \mathrm{stalls} = 0\}}{T_{\mathrm{window}}} \tag{14-5}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathrm{ICL}_i,\; \overline{\mathrm{ICL}}$ | 状态 | 第 $i$ 块与上一块的到达间隔，以及全部 $N-1$ 个间隔的样本均值 | `ms`（稳态理想值等于帧移 $D_{\mathrm{hop}}$） |
| $\mathrm{Jitter}_{\mathrm{MAD}}$ | 状态 | 块间到达间隔相对均值的平均绝对偏差（抖动剧烈程度） | `ms`，越低播放越平稳 |
| $\mathrm{TTFA},\; T_{\mathrm{SLO}}$ | 目标 | 首个可播放 PCM 到达时刻与首包延迟红线 | `ms`（非提前冲刷 44 B WAV 头的虚假 TTFB） |
| $\#\{\cdot\},\; \land$ | 算子 | 集合计数（满足条件的请求个数）与逻辑与（“同时满足”） | 非负整数、布尔逻辑连接符 |
| $N,\; T_{\mathrm{window}},\; \mathrm{stalls}$ | 统计 | 观测总分块数、统计时间窗与单请求卡顿次数 | 整数 $\ge 2$、`s`、非负整数（零卡顿取 `0`） |
| $\mathrm{Goodput}_{\mathrm{SLO}}$ | 目标 | 窗口 $T_{\mathrm{window}}$ 内同时达标首包与零卡顿的请求速率 | `req/s`（$\uparrow$） |

> **30 秒代入验算（`E14-04` 双陷阱与 8 块延迟雪球时间线）**：① **WAV 头幻觉**：服务端 `14.0 ms` 先吐 44 字节 WAV 头，首帧 PCM 实于 `218.0 ms` 到达，监控面板隐藏着整整 **`204.0 ms`** 无声黑洞；② **平均 $\mathrm{RTF} < 1$ 的迟到雪球**：8 块 80 ms 帧移音频耗时 `[62, 68, 66, 146, 62, 60, 60, 60] ms`，均耗时 `73.0 ms`、$\mathrm{RTF} = \mathbf{0.9125} < 1$（$\mathrm{RTFx} = 1.096\times$）、$\mathrm{Jitter}_{\mathrm{MAD}} = \mathbf{20.408\ \mathrm{ms}}$。注意第 0 块的到达时刻 `218 ms` 直接锚定 `TTFA`（已包含前级启动与自身耗时 `62 ms`），后续每块紧接上一块依次累加耗时，原时钟死线按 `218 + 80i ms` 推进：

| 块号 $i$ | 本块耗时（`ms`） | 实际到达（`ms`） | 原死线 `218+80i` | 原口径迟到 | 顺延播放口径与卡顿状态 |
|---:|---:|---:|---:|---:|---|
| `0` | `62` | `218` | `218` | `0 ms` | 首包 `TTFA` 锚点，按时开播 |
| `1` | `68` | `286` | `298` | 提前 `-12 ms` | 准时抵达 |
| `2` | `66` | `352` | `378` | 提前 `-26 ms` | 准时抵达 |
| `3` | **`146`** | **`498`** | `458` | **迟到 `+40 ms`** | **缺块暂停 `1` 次（等 `40 ms`，后续死线顺延 `+40 ms`）** |
| `4` | `62` | `560` | `538` | **迟到 `+22 ms`** | 顺延新死线 `578 ms`（提前 `-18 ms`，恢复连续） |
| `5` | `60` | `620` | `618` | **迟到 `+2 ms`** | 顺延新死线 `658 ms`（提前 `-38 ms`，正常） |
| `6` | `60` | `680` | `698` | 提前 `-18 ms` | 原时钟延迟债彻底还清 |
| `7` | `60` | `740` | `778` | 提前 `-38 ms` | 稳态正常播放 |

上表清楚呈现两种卡顿统计口径的差异：固定时钟下第 3、4、5 块连续迟到（共 **3 块**，第 4 块自己仅用 `62 ms` 却仍替第 3 块背债迟到 `+22 ms`）；遇缺块等待并顺延时限的播放器仅暂停 **`1` 次共 `40 ms`**；加 `45 ms` 抖动缓冲（留 `5 ms` 余量）后两种卡顿计数均归零。下方轻量 ASCII 8 块甘特时间轴直观标出第 3 块尖峰如何拖累后续两块（与下方图 14-SVG 上栏持续超载互补对照）：

```text
时间轴 (ms) : 218    298    378    458    538    618    698    778  <-- 原时钟死线 (每 80 ms)
块 0 (62ms) : [====] (218ms 首包锚点 TTFA)
块 1 (68ms) :       [====] (286ms, 提前 12ms)
块 2 (66ms) :             [====] (352ms, 提前 26ms)
块 3 (146ms):                   [=========!!尖峰!!=> 498ms, 迟到 +40ms 触发断音]
块 4 (62ms) :                              [====> 560ms, 自身达标却背债迟到 +22ms]
块 5 (60ms) :                                     [====> 620ms, 继续背债迟到 +2ms]
块 6 (60ms) :                                            [====] (680ms, 债务还清)
块 7 (60ms) :                                                   [====] (740ms, 恢复稳态)
```

![图 14-SVG 流式分块延迟雪球与 BigVGAN Snake 量化放大悬崖](../figures/svg/svg_ch14_chunk_snake_cliff.svg)

**三问读懂图 14-SVG**：① **上栏 `(a)` 为何仅超载 5% 就触发断音？** 在 `D_hop = 80 ms` 下，恒定超载 `RTF = 1.05` 每块耗时 `84 ms`、欠 `+4 ms`（前 4 块排程累积 `+4/+8/+12/+16 ms`），至第 `k = 20` 块（`1.6 s`）积压达 `+80 ms` 击穿单块时限；反观 `RTF = 0.70` 每块 `56 ms`、余 `24 ms` 稳态零积压。该图与 `E14-04`（平均 `RTF = 0.9125` 突发尖峰）构成持续超载与瞬时抖动两种互补视角；② **下栏 `(b)` 预告了哪座量化悬崖？** BigVGAN `Snake(x), α=5`（式 `14-13`）放大 INT4 相偏杂散；右侧三子系统红线卡片对应组 A 真实女声试听 `SI-SDR 34.7→7.4 dB`（区别于 `E14-10` 玩具核 `41.54→12.45 dB`）与 `T-Mimi` 50k 步 `PESQ −0.67`，明示声码器须守住 FP16 红线；③ **上下两栏合定哪两条底线？** 时间轴留足 `RTF ≤ 0.70` 裕度，波形轴守住声码器精度。

#### 核心式 5：编解码器投机解码期望步数与有效加速比（`E14-04`）

把投机解码想象成“**学徒快速起草 + 师傅一眼批改**”：轻量草稿模型像学徒先低成本写好 $K$ 步草稿（单步耗时仅为主模型的 $\gamma$ 倍），主模型像师傅把几十亿权重从 HBM 搬进厨房一次，趁着 $B=1$ 带宽受限区（$I \approx 1 \ll 295$）空转的 Tensor Core，一眼并行校验全部 $K+1$ 个位置——耗时几乎与主模型单独算 `1` 步持平，从而在分母仅付出 $1 + K\gamma$ 的代价。

**零跳步推导期望接收步数**：设主模型逐位独立验证的几何接受率为 $\alpha \in [0, 1)$，单轮产出有效 token 数 $L_{\mathrm{acc}} \in \{1, 2, \dots, K+1\}$（即便第 1 步草稿被拒，主模型仍顺手纠正输出 1 个正确 token）。为何期望等于尾概率之和？先用 $K=2$ 手算拆开即清楚可见：

$$
\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = 1\cdot\mathbb{P}(L=1) + 2\cdot\mathbb{P}(L=2) + 3\cdot\mathbb{P}(L=3) = \mathbb{P}(L\ge 1) + \mathbb{P}(L\ge 2) + \mathbb{P}(L\ge 3) = 1 + \alpha + \alpha^2
$$

> **符号速译**：上式把 $2\cdot\mathbb{P}(L=2)$ 拆成两份、$3\cdot\mathbb{P}(L=3)$ 拆成三份再按列重组，其中 $\mathbb{P}(L \ge j+1) = \mathbb{P}(L_{\mathrm{acc}} > j) = \alpha^j$ 表示前 $j$ 个草稿全部通过的概率。

推广到任意草稿长度 $K$，对尾概率求和并用公比 $\alpha$ 错位相减（分母 $1 + K\gamma$ 对应“主模型并行验 `1` 步 + 草稿串行写 $K$ 步”）：

$$
\begin{aligned}
S_K &= \mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = \sum_{j=0}^{K}\mathbb{P}(L_{\mathrm{acc}} > j) = \sum_{j=0}^{K}\alpha^j = 1 + \alpha + \alpha^2 + \dots + \alpha^K, \\
(1 - \alpha)S_K &= S_K - \alpha S_K = 1 - \alpha^{K+1} \;\Longrightarrow\; \mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \\
S_{\mathrm{spec}}(\alpha, K, \gamma) &= \frac{\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr]}{1 + K\gamma} = \frac{1 - \alpha^{K+1}}{(1 - \alpha)(1 + K\gamma)}
\end{aligned} \tag{14-6}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\alpha$ | 输入 | 草稿模型单步被目标模型接受的概率 | 标量 $\in [0, 1)$（精确匹配约 `0.35`，ASG 约 `0.78`） |
| $K,\; \gamma$ | 调控 | 每轮连续起草步数与单步草稿相对主模型的耗时比 | 正整数（常取 `4`）、实数 $>0$（常取 `0.12`） |
| $\mathbb{E}[L_{\mathrm{acc}}]$ | 中间量 | 单轮验证平均产出的有效 token 数量 | 实数 $\in [1, K+1]$ |
| $S_{\mathrm{spec}}$ | 目标 | 扣除 $K\gamma$ 起草开销后的净有效提速倍数 | 无量纲倍速（$>1$ 才正收益） |

> **退化极限自检**：$\alpha = 0$（草稿全错）时 $\mathbb{E}[L_{\mathrm{acc}}] = 1$，提速比跌至 $1/(1+K\gamma) < 1$ 反而倒拖慢；$\alpha \to 1^-$（草稿全中）时按洛必达法则收敛到 $K+1$，加速比逼近 $(K+1)/(1+K\gamma)$。
>
> **30 秒代入验算（`E14-04`）**：取 $K=4, \gamma=0.12$，单轮开销 $1 + 4\times 0.12 = 1.48$。离散声学码本上，相邻码字听感近乎一致，传统**精确索引匹配**接受率仅 $\alpha = 0.35$，$\mathbb{E}[L_{\mathrm{acc}}] = (1-0.35^5)/0.65 = 1.530$，净提速仅 **`1.034×`**；采用 **PCG / 声学相似群（ASG）**（`arXiv:2511.13732`，把听感几乎相同的邻近语音码字归成一组，草稿落在同组内就算猜对）按嵌入相似度分配概率质量后，接受率升至 $\alpha = 0.78$，$\mathbb{E}[L_{\mathrm{acc}}] = (1-0.78^5)/0.22 = 3.233$，净提速跃至 **`2.185×`**。

2026 年语音投机解码同时向全双工监听与 ASR 延展：**`Speculative Listening`**（`arXiv:2611.06982`）基于实测“静音假设”（`95.3%` 分块中入站音频不改变输出，分歧 `88%` 落在首个输出 token），在等待窗口提前起草并在真实音频抵达后无损精确校验，在 `TickTock-Bench` 上实现发言块 `2.6–2.8×`、工具调用块最高 `23.4×` 加速且最大滞后降 `-94.4%`；ASR 侧则有特征级起草 **`EAGLE-ASR`**（`arXiv:2610.13506`，Whisper 最高 `1.9×`、Conformer AED 最高 `2.4×`）以及 `Whisper-Medusa`、`Distil-Whisper` 与 `SpecASR`。

> **失效边界**：当并发批规模 $B$ 升至接近硬件拐点 $M^*$ 进入算力受限区时，并行校验 $K+1$ 步不再“免费”，投机解码的净加速收益迅速收窄甚至转为负收益。

---

<a name="sec-14-2"></a>

## 14.2 生产级全模态流式 Serving 引擎：阶段解耦与 GPU SM 空间切分

在实验室用 PyTorch 同步脚本跑通单句音频推理并不困难，但一旦放进多用户并发集群，Thinker（带宽受限）、音频编码器与流匹配声码器（算力/卷积受限）截然不同的硬件画像会立刻互相踩踏。生产级全模态引擎沿着**跨卡多阶段解耦**与**单卡内 SM 空间切分**两条路径化解资源失配。

<a name="sec-14-2-1"></a>

### 14.2.1 多阶段异构失配与三项通用 Serving 基石

在架构分化前，现代语音 Serving 栈共同夯实三项基石：

1. **前缀缓存与分页 KV（Prefix Caching + PagedAttention）**：像操作系统虚拟内存分页一样消除 KV 显存碎片，并将高频系统提示、固定人设与零样本克隆参考音特征哈希常驻（如 RadixAttention 按前缀树共享历史 KV 与 `use_spk2info_cache`），在 CosyVoice Triton 单流上可将 P50 首块由约 `220 ms` 压至 `185 ms`。
2. **定步长 Talker 与声码器的 CUDA Graph 捕获**：把每不到 `1 ms` 下发的上百条零碎核启动预先录成静态执行图，按并发分桶（$B\in\{1,2,4,8,16\}$）调用，消除 CPU 逐条派发核函数的空等缝隙（发射气泡）与 $\mathrm{ICL}$ 抖动。
3. **异步微块流式交接（Async Micro-Chunk Handoff）**：拆除等整句生成完才下发的整句栅栏，每凑齐 1～$N$ 帧声学 token 即刻异步投递下游渲染。

<a name="sec-14-2-2"></a>

### 14.2.2 跨卡阶段解耦与 2026-12 Serving 引擎演进

跨卡解耦（含常见的 Prefill 与 Decode 分离，简称 PD 分离）好比**把超市里推满大购物车（耗时 `400 ms`）的 Prefill 大采购顾客与只拿一瓶水（耗时 `80 ms`）的实时解码快结顾客分道结账**，不让一辆大推车堵死整条快结通道。按排队论 M/G/1 稳态规律（推导见[附录 C §23.5](23_appendix-advanced-math.md#sec-23-5)），把高方差 Prefill 突发与实时声码器池物理隔离，即可消除跨请求队头阻塞。

但解耦双系统模型（如 Qwen2.5/3-Omni）在 Thinker 与 Talker 间传递的不是 4 字节整数 token ID（$\mathrm{BW}_{\mathrm{id}} = B \cdot f_r \cdot 4$），而是携带语调与重音的高维连续隐状态 $\mathbf{h}_t \in \mathbb{R}^{d_{\mathrm{think}}}$。跨阶段隐状态带宽与离散 token ID 带宽之比为（`E14-05`）：

$$
\mathrm{BW}_{\mathrm{hid}} = B \cdot f_r \cdot d_{\mathrm{think}} \cdot b_h, \qquad \mathrm{BW}_{\mathrm{id}} = B \cdot f_r \cdot 4, \qquad \frac{\mathrm{BW}_{\mathrm{hid}}}{\mathrm{BW}_{\mathrm{id}}} = \frac{d_{\mathrm{think}} \cdot b_h}{4} \tag{14-7}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $B,\; f_r$ | 负载 | 在线并发会话路数与音频/文本同步帧率 | 路数、`Hz`（如 `32` 路、`12.5 Hz`） |
| $d_{\mathrm{think}},\; b_h$ | 结构/精度 | Thinker 输出隐状态维度与单元素字节宽 | 整数（`4096`）、`B`（FP16 取 `2`） |
| $\mathrm{BW}_{\mathrm{hid}},\; \mathrm{BW}_{\mathrm{id}}$ | 目标 | 连续隐状态与 4 字节 `int32` 离散 token ID 的跨阶段传输带宽 | 十进制 `MB/s` 与 `KB/s` |

> **30 秒代入验算（`E14-05`）**：取 $d_{\mathrm{think}}=4096,\ b_h=2$，带宽膨胀比恒为 $4096\times 2 / 4 = \mathbf{2048.0\times}$。32 路 `12.5 Hz` 并发下，$\mathrm{BW}_{\mathrm{hid}} = 32\times 12.5\times 4096\times 2 = \mathbf{3.277\ \mathrm{MB/s}}$，而离散 token ID 仅 **`1.6 KB/s`**；千路并发或叠加视觉特征时会冲上 `GB/s` 级，因此数据面必须走零拷贝共享内存（SHM）、NVLink/NCCL 或高速远程直传 RDMA（NIXL / Mooncake 零拷贝传输层），避开 JSON/HTTP 序列化。

![图125 全模态多阶段解耦 Serving 与 VoxServe 单卡 H100 132 SM 空间切分拓扑](../figures/fig125_concept_disaggregated_serving.png)

**三问读懂图 125**：① **上半 `(a)` 解决的究竟是哪种延迟？（严格隔离三套口径，详查 [`docs/source-authority.md`](../docs/source-authority.md)）** 上半刻画多并发场景下把 `400 ms` 长音频 Prefill 与 `80 ms` 实时声码帧拆入三副本池消除跨请求抢占（35～50 路 FP8 并发边际算力约 `0.004–0.006 USD/min`）；切莫将其与单并发分块收益混淆——`vLLM-Omni` 在 `1×A100`（$C=1$，`2500 in / 900 out`）上将 `Qwen3-Omni` 首包从自身未开流式分块的 `426,078 ms` 压至 `1,164 ms`（`-99.73%`），来自单请求异步微块与 CUDA Graph，而 `64 ms` 则源自另一独立模型 `Qwen3-TTS`（`1×H200`）；② **下半 `(b)` 单卡如何避免多卡通信税？** 1B～7B 模型可将单张 H100 的 `132` 个 SM 静态划成 `100 SM`（LM）+ `32 SM`（Codec）再叠一条全卡紧急车道；③ **两类拓扑如何选型？** 百亿双脑大模型走跨卡三池解耦，1B～7B 单卡模型走 SM 空间切分。

截至 `2026-12-25`，生产级云边 Serving 引擎收敛为四条主力架构路线：**跨卡三池解耦（`vLLM-Omni`）**、**控数分离与全双工回滚（`SGLang-Omni` / `SGLang Diffusion`）**、**极低延迟算子融合与纯 C++ 边缘栈（`TensorRT-LLM + Triton` / `NVIDIA TensorRT-Edge-LLM`）**，以及**单卡空间切分（`VoxServe`，`arXiv:2602.00269`，详见下节）**。各引擎截至 2026-12 的具体版本号与细分压测数据收于下方折叠速查（选型锚点汇总见 §14.2.4）。

<details data-pdf-mode="open-compact">
<summary>2026-12 引擎版本与细分实测清单（vLLM-Omni / SGLang-Omni / TRT-Edge-LLM）</summary>

- **`vLLM-Omni`（v0.34 / v0.35rc）**：Apache-2.0，将流水线解耦为 `Thinker → Talker → Code2Wav/DiT` 副本池并支持双工会话副本亲和路由；`1×A100` 将 Qwen3-Omni RTF 从 `2.08` 压至 `0.21`（$C=10$ 时 `0.74`），`1×H200` Qwen3-TTS 首包 `64 ms`（较 HF 离线 `15,513 ms` 提速 `242.39×`）。
- **`SGLang-Omni v0.3.0` 与 `SGLang Diffusion`**：`2026-12` 发布的 **`SGLang-Omni v0.3.0`** 纵向切分控制面与中继数据面（SHM / NCCL / NIXL / Mooncake），在 `/v1/realtime` 全双工协议上正式补齐 **`tts_start` 事件同步与打断会话回滚**，配合静态 CUDA Graph 在 H200 单流 CFM 解码达 `RTF = 0.0513`（理论倒数 `19.49×`，实测 `19.65× RT`）；同栈 **`SGLang Diffusion`** 则专攻连续扩散/流匹配音视频与长音频生成的高吞吐连续批处理。
- **`TensorRT-LLM + Triton` 与 `NVIDIA TensorRT-Edge-LLM`**：云端以 Triton 解耦双向 gRPC 与 BLS（Triton 内部业务逻辑零拷贝编排）串联 TensorRT-LLM 与声码器（H100 上 Whisper-v3-turbo 4 s 块 `~96 ms`、8×H100 MIG 硬件硬切分多实例 `~2,400× RTFx`）；面向 Jetson Thor/Orin 与车载物理 AI，NVIDIA 推出轻量化纯 C++ 边缘推理栈 **`NVIDIA TensorRT-Edge-LLM`**，摆脱重型数据中心依赖，直接承载端侧多模态与语音流式执行。

</details>

<a name="sec-14-2-3"></a>

### 14.2.3 单卡内 GPU SM 空间切分：`VoxServe` 三车道抢占调度与吞吐模型

把 1B～7B 语音模型拆到两张 H100 上太浪费，塞进同一张卡串行轮跑又会触发队头阻塞。一块 H100 内部包含 `132` 个流多处理器（SM），就像并排的 `132` 座独立灶台。**`VoxServe`**（`arXiv:2602.00269`）利用 CUDA Green Contexts 将其静态划为 **LM 车道（100 SMs）**与**后台 Codec 车道（32 SMs）**实现常规态空间并行，并在顶部叠加覆盖全卡 `132 SMs` 的**紧急抢占车道**，遇到新请求首包或临期播放块即刻全卡放行。

看懂下方容量公式前先抓住两条物理直觉：① **为何用幂函数 $(S/S_{\mathrm{tot}})^\beta$ 且 $\beta_{\mathrm{LM}} < \beta_{\mathrm{cod}}$？** 回扣 §14.1.2，LM 卡在 HBM 带宽墙上，砍掉 1/4 的 SM 灶台几乎不掉速（指数仅 `0.55`）；声码器偏计算密集，少分 SM 吞吐陡降（指数达 `0.82`）；② **为何取 $\min(\cdot,\cdot)$？** 语音请求必须依次经过 LM 与声码器两级流水线，整机吞吐严格服从木桶短板。两类负载对 SM 数量 $S_{\mathrm{LM}}, S_{\mathrm{cod}}$（$S_{\mathrm{LM}} + S_{\mathrm{cod}} \le S_{\mathrm{tot}}$）的耦合容量模型如下（`E14-06`）：

$$
R_{\mathrm{cap}}(S_{\mathrm{LM}}, S_{\mathrm{cod}}) = \eta_{\mathrm{host}}\, \eta_{\mathrm{urg}} \cdot \min\!\left(R_{\mathrm{LM}}^0 \left(\frac{S_{\mathrm{LM}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{LM}}},\; R_{\mathrm{cod}}^0 \left(\frac{S_{\mathrm{cod}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{cod}}}\right) \tag{14-8}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $S_{\mathrm{LM}},\; S_{\mathrm{cod}},\; S_{\mathrm{tot}}$ | 调控 | 分给 LM、声码器的 SM 数量与单卡 SM 总数 | 非负整数，H100 取 $S_{\mathrm{tot}}=132$ |
| $R_{\mathrm{LM}}^0,\; R_{\mathrm{cod}}^0$ | 基线 | 独占全卡时两阶段的基准请求吞吐 | `req/s`（`E14-06` 取 `58.8 / 160.0`） |
| $\beta_{\mathrm{LM}},\; \beta_{\mathrm{cod}}$ | 物理指数 | 吞吐随 SM 占比的亚线性缩放指数 | LM 带宽受限取 `0.55`，Codec 算力受限取 `0.82` |
| $\eta_{\mathrm{host}},\; \eta_{\mathrm{urg}}$ | 效率 | 异步宿主循环效率与紧急抢占保留系数 | 异步 `1.0` / 同步 `0.78`；抢占 `0.97` |

> **30 秒切分方案对照表（`E14-06` 剪刀交叉最优点）**：以式 `(14-8)` 给出 `90% SLO` 吞吐，再乘尾延迟经验折算系数 **`0.917`** 得 `99% SLO` 吞吐（无切分串行 `132/0` 按基线 `50.0 req/s` 分别乘阻塞效率 `0.84` / `0.72` 得 `42.00 / 30.24 req/s`）：

| SM 切分与宿主方案 | $R_{\mathrm{LM}}$（`req/s`） | $R_{\mathrm{cod}}$（`req/s`） | 短板瓶颈 | `90% SLO`（`req/s`） | `99% SLO`（`req/s`） |
|---|---:|---:|---|---:|---:|
| **`132/0 SM` 无切分串行** | 串行共用 | 串行共用 | 跨请求队头阻塞 | `42.00` | `30.24` |
| **`116/16 SM` 失衡（异步）** | `54.77` | `28.35` | 声码器严重饥饿 | `27.50` | `25.22` |
| **`100/32 SM` 平衡（同步宿主）** | `50.47` | `50.06` | 同步气泡（`×0.78`） | `37.87` | `34.73` |
| **`100/32 SM` 平衡（异步最优）** | `50.47` | `50.06` | 两级精准对齐 | **`48.56`** | **`44.53`**（`+47.3%`） |

**退化极限**：任一分区 SM 趋零时 $\min$ 项趋零，整机吞吐归零。

![图60 VoxServe 单卡 H100 SM 空间切分（100/32 SM）与三车道异步调度的 200 ms TTFA 吞吐对比](../figures/fig60_ch12_voxserve_sm_partition.png)

**三问读懂图 60**：① **左图 `(a)` 的 V 形最高峰为何落在 `100/32 SM`？** 蓝点线（LM 容量）缓降与金点线（Codec 容量）陡升在此相交，左侧为声码器饥饿区、右侧为 LM 算力短板区；② **右图 `(b)` 中 p99 差距为何拉大？** 在 `200 ms TTFA` 零卡顿约束下，朴素串行 p99 跌至 `4 req/s`，通用引擎 `vLLM-Omni` / `SGLang-Omni` 单卡 p99 为 `10 / 12 req/s`，而 `VoxServe` 靠空间并行与紧急车道扛住 **`44 req/s`**（较 SGLang 99% 升 **`3.67×`**）；③ **论文实测与解析模型如何对齐？** 论文关闭 SM 切分的消融为 `42 req/s`（`116/16` 跌至 `34`，同步跌至 `38/30`），与 `E14-06` 排序完全一致。

> **失效边界**：静态 SM 切分在突发变长流量下易出现单侧闲置；模型加 KV 超过单卡显存时须退回 §14.2.2 跨卡解耦。

<a name="sec-14-2-4"></a>

### 14.2.4 五大主力流式 Serving 引擎代表速览

下表保留 5 行代表引擎锚点用于选型分流（不可跨硬件与工作负载直接排名）；完整历史压测、配置模板与复测清单归档于课程站 [`ecosystem.html`](../site/ecosystem.html) 与 [`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)。

| Serving 引擎 | 核心机制与 2026-12 特性 | 代表实测负载与硬件 | 首包 / 实时率锚点 | 典型适用场景 |
|---|---|---|---|---|
| **`vLLM-Omni`**（Apache-2.0） | 三池跨卡解耦 + 双工会话亲和路由 + 分阶段 CG | Qwen3-Omni（1×A100）/ Qwen3-TTS（1×H200） | `1,164 ms`（RTF `0.21`）/ `64 ms`（`0.16`） | 百亿级全模态多机高并发部署 |
| **`SGLang-Omni v0.3.0`** / **Diffusion** | 控数分离 + **`tts_start` 与打断回滚** + 扩散批调度 | CFM Talker / Higgs v3（1×H200，`L16` 限权） | `<100～268 ms` / RTF `0.0513`（`19.65×`） | 全双工 `/v1/realtime` 与流匹配音频服务 |
| **`VoxServe`**（`2602.00269`） | 单卡 `100/32 SM` 空间切分 + 全卡紧急车道 | Qwen3-TTS-1.7B（1×H100，`200 ms` SLO） | `<= 200 ms` / **`48 / 44 req/s`**（90/99%） | 1B～7B 单卡严格尾延迟 SLO 场景 |
| **`TensorRT-LLM + Triton`** | C++/CUDA 算子融合 + Decoupled gRPC + BLS | Whisper-v3-turbo（H100）/ CosyVoice 2（4090） | `~96 ms`（8-MIG `2,400×`）/ `185 ms` | 固定模型企业级极低延迟私有集群 |
| **`NVIDIA TensorRT-Edge-LLM`** | 轻量纯 C++ 边缘推理栈，脱钩重型云端框架 | NVIDIA Jetson Thor / Orin 与车载物理 AI | 原生流式语音、视觉与动作多模态低延迟执行 | 机器人、座舱与工业边缘设备端侧部署 |

---

<a name="sec-14-3"></a>

## 14.3 三子系统异构量化铁律：从均匀量化与 1.6-bit 三值到 Snake 悬崖

全模态模型由**大语言模型骨干、连续音频编码器、神经编解码器与声码器**三个数学流形迥异的子系统拼成。照搬纯文本经验做“一刀切”均匀 4-bit 量化，会在文本指标表面平稳的掩护下，毁掉副语言情感、高频擦音与自然人声波形。

<a name="sec-14-3-1"></a>

### 14.3.1 核心组 6：均匀量化、波峰因数 `4.77 dB` 定律与 1.6-bit 三值体积

均匀量化好比把游标卡尺换成粗糙木尺：INT8 有 `255` 个对称刻度，INT4 仅有 `15` 个对称刻度 $\{-7,\dots,+7\}$。先用 4 个数手算看穿离群通道灾难：权重 `[0.10, -0.30, 0.50, 6.00]` 若整组共享一把尺子（每张量 INT4），步长被 `6.00` 撑大到 $\Delta = 6.00/7 \approx \mathbf{0.8571}$，还原后变成 `[0.00, 0.00, 0.8571, 6.00]`，前两个正常权重直接削零——把前 3 个正常通道单独算一次局部信噪比：信号能量 $0.10^2 + (-0.30)^2 + 0.50^2 = \mathbf{0.350}$，量化误差能量 $0.10^2 + 0.30^2 + (0.8571 - 0.50)^2 = \mathbf{0.2276}$，局部 $\mathrm{SQNR} = 10\log_{10}(0.350 / 0.2276) \approx \mathbf{1.87\ \mathrm{dB}}$（三位近似 `0.350 / 0.227 ≈ 1.88 dB`），有效信息几近淹没；改用每通道独立缩放后，正常通道步长缩回 `0.071`，精度立刻恢复。

**为何人声比正弦波更怕低比特量化？（生活比喻）** 把正弦波想象成**匀速荡秋千**：最高点仅比平均摆幅高 $\sqrt{2}$ 倍（波峰因数 $\mathrm{CF}_{\mathrm{dB}} = 3.01\ \mathrm{dB}$），刻度尺几乎每一格都物尽其用；而真实人声像**安静房间里突然拍一下桌子**——强元音与爆破音瞬间冲上高顶，平时轻声擦音却贴在地板上（$\mathrm{CF}_{\mathrm{dB}}$ 高达 `12～18 dB`）。为了接住偶尔的“拍桌峰值”不削顶，量化尺子被迫拉得很粗，绝大多数精细人声细节全掉进粗糙刻度缝里。

#### 均匀映射、统一 SQNR–波峰因数定律与三值量化体积（`E14-07`）

对位宽 $B \ge 2$，**对称均匀量化**取 $q_{\max} = 2^{B-1}-1$、$\Delta_{\mathrm{sym}} = \max(\max|\mathbf{X}|/q_{\max}, 10^{-12})$，用 $\lfloor \cdot \rceil$ 表示四舍五入取整、$\mathrm{clip}(v, a, b)$ 将越界数值截断在区间 $[a, b]$ 内：

$$
\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{sym}}} \right\rceil,\; -q_{\max},\; q_{\max}\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{sym}}\,\mathbf{Q} \tag{14-9}
$$

> **符号速译**：$\mathbf{X}$ 与 $\widehat{\mathbf{X}}$ 为量化前后的实数张量，$\mathbf{Q}$ 为截断舍入后的有符号整数张量，$\Delta_{\mathrm{sym}}$ 为对称步长，$q_{\max} = 2^{B-1}-1$ 为有符号整数上界。

为何还要发明**非对称仿射量化**？ReLU 等激活输出全是非负数，若强套正负对称刻度，一半负整数刻度全部空置不用，等于白丢 `1 bit`（约 `6 dB` 精度）。非对称量化引入整数零点 $z_p = \mathrm{clip}(\lfloor -x_{\min}/\Delta_{\mathrm{asym}}\rceil, 0, 2^B-1)$ 与步长 $\Delta_{\mathrm{asym}} = (x_{\max}-x_{\min})/(2^B-1)$，把全部 `2^B` 个刻度铺满有效区间 $[x_{\min}, x_{\max}]$：

$$
\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{asym}}} \right\rceil + z_p,\; 0,\; 2^B - 1\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{asym}}\,(\mathbf{Q} - z_p) \tag{14-10}
$$

> **符号速译**：$\Delta_{\mathrm{asym}}$ 为非对称步长，$z_p$ 为映射实数零点的整数零点偏移，输出整数区间 $[0, 2^B-1]$。

**三行零跳步推导 SQNR `4.77 dB` 定律**：舍入误差 $e = \widehat{x} - x$ 在 $[-\Delta_B/2, +\Delta_B/2]$ 近似均匀分布，先积分求均方噪声，再代入 $\Delta_B \approx 2x_{\max}/2^B$ 与波峰因数 $\mathrm{CF} = x_{\max}/\sigma_x$（峰值除以均方根，$\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}\mathrm{CF}$）：

$$
\begin{aligned}
\mathbb{E}\bigl[e^2\bigr] &= \frac{1}{\Delta_B}\int_{-\Delta_B/2}^{\Delta_B/2} e^2\,\mathrm{d}e = \frac{\Delta_B^2}{12}, \\
\mathrm{SQNR} &= \frac{\sigma_x^2}{\Delta_B^2/12} = \frac{12\,\sigma_x^2}{4x_{\max}^2 / 2^{2B}} = \frac{3 \cdot 2^{2B}}{\mathrm{CF}^2}, \\
10\log_{10}(\mathrm{SQNR}) &= 10\log_{10}(3) + 20\log_{10}(2)\,B - 20\log_{10}(\mathrm{CF})
\end{aligned}
$$

> **符号速译**：上述三行将均匀方差分母 $12$ 与半幅平方因子 $4$ 约简为 $3$，其中 $10\log_{10}(3) \approx 4.7712\ \mathrm{dB}$、$20\log_{10}(2) \approx 6.0206\ \mathrm{dB}$。

由此得到与[第 0 章 §0.1.2](00_math-foundations.md#sec-0-1-2)严密对齐的统一 SQNR 定律：

$$
\mathbb{E}\bigl[e^2\bigr] = \frac{\Delta_B^2}{12}, \qquad \mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{\sum_j x_j^2}{\sum_j (\hat{x}_j - x_j)^2}\right) \approx 6.0206\,B + 4.7712 - \mathrm{CF}_{\mathrm{dB}} \tag{14-11}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $B,\; \Delta_B$ | 调控 | 量化位宽与相邻整数刻度对应的实数步长 | 整数 $\ge 2$、正实数 |
| $q_{\max},\; z_p$ | 参数 | 对称整数上界与非对称仿射整数零点 | 整数（INT4 对称 $q_{\max}=7$） |
| $\mathrm{CF},\; \mathrm{CF}_{\mathrm{dB}}$ | 信号特征 | 信号峰值与均方根之比（波峰因数及其分贝值） | 正弦 $\sqrt{2}$ (`3.01 dB`)；语音 `12–18 dB` |
| $4.7712\ \mathrm{dB}$ | 物理常数 | $10\log_{10}(3) = 1.7609 + 3.0103$，合并均方分母 $12$ 与半幅因子 | 常数 `dB`，减正弦 `3.01` 精确回落 `+1.76 dB` |
| $\mathrm{SQNR}_{\mathrm{dB}}$ | 目标 | 信号功率与量化噪声功率之比 | `dB`（$\uparrow$），每少 1 bit 降 `6.02 dB` |

> **30 秒代入验算（`E14-07` 与 `1.6-bit` 三值体积）**：
>
> - **正弦波与波峰因数口径对齐**：正弦波 $\mathrm{CF}_{\mathrm{dB}} = 3.0103\ \mathrm{dB}$，代入式 `(14-11)` 得 $6.0206\times 8 + 4.7712 - 3.0103 = \mathbf{49.93\ \mathrm{dB}}$（`E14-07` 实测 **`49.95 dB`**，INT4 实测 **`25.09 dB`**）。单侧非负 ReLU 激活改用非对称 INT4 从 `17.63 dB` 跃升至 **`24.31 dB`**（`+6.68 dB`）；含 `12×` 离群通道的权重矩阵改用每通道 INT4 从 `7.25 dB` 挽回至 **`18.92 dB`**（`+11.66 dB`）。
> - **1.6-bit 三值量化体积与 `KittenTTS 2`**：将权重限制在三值集合 $\{-1, 0, +1\}$ 时，单权重信息熵为 $\log_2 3 \approx \mathbf{1.585\ \mathrm{bit}}$；工程上 5 个三进制权重共有 $3^5 = 243 \le 256$ 种组合，正好无损塞进 1 个字节（8 bit），平均每个权重恰好占 $8/5 = \mathbf{1.60\ \mathrm{bit}}$（`0.20 B/param`）。以 **`KittenTTS 2`**（1.7B 参数）为例，纯三值权重理论净重为 $1.7\times 10^9 \times 0.20 = 3.40\times 10^8\ \mathrm{B} \approx \mathbf{324.2\ \mathrm{MiB}}$（十进制 `340 MB`），叠加分组缩放、词表与高保真声学头后整包约 **`~492 MB`（十进制，`~469 MiB`）**，不到同规模 FP16 体积（`3.17 GiB`）的六分之一。

<details data-pdf-mode="open-compact">
<summary>进阶推导：二阶 Hessian 量化灵敏度、每比特 4 倍定律与动态规划位宽分配（式 14-12，E14-11）</summary>

同样幅值的参数扰动 $\Delta\mathbf{w} = \widehat{\mathbf{w}} - \mathbf{w}$，落在平缓草原（LLM 冗余内层）波澜不惊，落在陡峭山脊（贴近 24 kHz 波形输出的声码器末层）却会令损失飙升。模型训练到收敛谷底时，一阶梯度斜率 $\nabla\mathcal{L} \approx \mathbf{0}$ 消失；再因各参数舍入误差近似独立零均值，不同权重的非对角交叉项相互抵消，二阶泰勒展开（完整推导见[附录 C §23.6](23_appendix-advanced-math.md#sec-23-6)）化为对角加权平方和：

$$
\Delta\mathcal{L}(\mathbf{w}) \approx \frac{1}{2}\Delta\mathbf{w}^\top \mathbf{H}\,\Delta\mathbf{w} \approx \frac{1}{2}\sum_{j} H_{jj}\,(\Delta w_j)^2
$$

按预算 $\bar{B}$ 在全部 $L_{\mathrm{lyr}}$ 层间分配位宽 $\{B_l\}$，即求解带平均比特约束的最小损失扰动优化：

$$
\min_{\{B_l\}} \sum_{l=1}^{L_{\mathrm{lyr}}} \Delta\mathcal{L}_l(B_l) \qquad \text{s.t.}\qquad \frac{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l B_l}{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l} \le \bar{B} \tag{14-12}
$$

| 符号 | 中文人话 | 工程角色 |
|---|---|---|
| $\nabla\mathcal{L},\; \mathbf{H}$ | 损失对权重的一阶梯度与二阶曲率矩阵（海森矩阵） | 收敛谷底 $\nabla\mathcal{L}\approx\mathbf{0}$，由 $\mathbf{H}$ 主导敏感度 |
| $H_{jj},\; \bar{H}_l$ | 第 $j$ 个权重的对角曲率与第 $l$ 层的平均曲率 | 数值越大说明该层地形越陡峭、越怕量化误差 |
| $\mathbf{J}_y^\top \mathbf{J}_y$ | 输出雅可比构成的高斯-牛顿曲率近似 | 声码器经 $1920\times$ 上采样放大，曲率比内层高约 $10^3\times$ |
| $N_l,\; B_l,\; \bar{B}$ | 第 $l$ 层参数量、分配位宽与全网平均位宽预算 | 动态规划背包的体积、决策变量与总容量 |

**两行导出“每比特 4 倍定律”**：由式 `(14-11)` 可知，每增加 1 bit 量化步长砍半（$\Delta_{B_l} \propto 2^{-B_l}$），代入均方舍入误差得：

$$
\mathbb{E}\bigl[(\Delta w)^2\bigr] = \frac{\Delta_{B_l}^2}{12} \propto \bigl(2^{-B_l}\bigr)^2 = 4^{-B_l} \quad\Longrightarrow\quad \Delta\mathcal{L}_l(B_l) \propto \bar{H}_l \cdot 4^{-B_l}
$$

也就是说，每多给某层 `1 bit`，该层的损失扰动直接降为原来的 `1/4`。实验 `E14-11` 对 4 层等长网络（曲率 `[1, 2, 80, 2000]`）在 $\bar{B}=8$ 预算下求动态规划最优解 **`[4, 4, 8, 16]`**，与均匀 8-bit 逐层对照如下：

| 层号 | 层曲率 $\bar{H}_l$ | 均匀 `[8,8,8,8]` 误差 | 异构 `[4,4,8,16]` 位宽 | 异构逐层误差 | 变化解读 |
|---|---:|---:|---:|---:|---|
| **第 1 层** | `1` | `0.000428` | `4-bit` | `0.114545` | 草原层省出 `4 bit`，小幅抬升可接受 |
| **第 2 层** | `2` | `0.000753` | `4-bit` | `0.262216` | 草原层再省 `4 bit`，凑足 `8 bit` 预算 |
| **第 3 层** | `80` | `0.031446` | `8-bit` | `0.031446` | 保持中档精度不变 |
| **第 4 层** | **`2000`** | **`0.738283`** | **`16-bit`** | **`0.000010`** | 陡峭输出层获赠 `8 bit`，主误差几乎归零 |
| **四层总计** | 平均 `8 bit` | **`0.770910`** | 平均 `8 bit` | **`0.408216`** | **总预算丝毫未增，总扰动降低 `1.89×`** |

</details>

![图126 全模态模型三子系统异构量化灵敏度谱与安全精度边界概念图](../figures/fig126_concept_hetero_quant_3subsystems.png)

**三问读懂图 126**：① **顶部精度条从左到右省显存的代价在哪条虚线爆发？** LLM 骨干可用 FP8/INT8 甚至 W4A16，编码器红线卡在 `W4A8`（激活禁落 4-bit），而声码器在全 4-bit 下直接崩塌；② **为何不能靠单一文本指标放行量化？** 6-bit 骨干实验中翻译分差区间含零，情感识别却已显著跌落 `-3.71 pp`；③ **声码器为何值得给足精度？** 它仅占 9B 全模态权重的 `1%–6%`，却守着 24 kHz 波形的最后一道关口。

<a name="sec-14-3-2"></a>

### 14.3.2 子系统一：LLM 骨干的“词义盲点”（`arXiv:2609.26823`）与旋转/KV 压缩

Geng 等人在 *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks: A Qwen2-Audio Quantization Case Study*（`arXiv:2609.26823`）中揭示了**词义盲点**现象：对 Qwen2-Audio 施加混合精度量化时，仅靠转写即可完成的 **FLEURS 语音翻译（chrF）** 与依赖细微韵律的 **RAVDESS 情感识别（SER）** 走势截然分叉：

| Qwen2-Audio 混合精度配置 | FLEURS $\Delta\mathrm{chrF}$ vs. FP16（95% CI） | RAVDESS 情感 ($\uparrow$) | $\Delta\mathrm{SER}$ vs. FP16（聚类 CI / $p$ 值） | 同预算对照结论 |
|---|---|---|---|---|
| **FP16 基线** | `0`（参照） | `70.12%` | — | 全精度参照 |
| **6-bit 精选分配** | `-0.13` `[-0.41, 0.10]` | `66.41%` | **`-3.71 pp`** `[-6.05, -1.37]`（**$p=0.0148$**） | 精选低于均匀 `68.36%` 与前块 `68.16%`，差值 CI 含 0 |
| **7-bit 精选分配** | `-0.05` `[-0.33, 0.19]` | `68.95%` | `-1.17 pp` `[-2.73, 0.20]`（$p=0.2656$） | 精选低于前块 `73.44%` 与均匀 `70.31%` |

几何根源很直白：粗壮的词义方向（`±2.40`）远离分类超平面，粗量化步长仍难令其翻转；而微弱的情感子空间（`±0.36`）紧贴量化死区，一压低位宽就失真。实验 `E14-08` 在 32 维隐空间复现了这一分叉：6-bit 下词义维持 `100.0%`、情感跌 **`-3.6 pp`**；外推到 4-bit 时情感暴跌 **`-34.0 pp`**。

<details data-pdf-mode="open-compact">
<summary>拓展机制：正交旋转消峰（QuaRot / SpinQuant）与 KIVI 非对称 2-bit KV 压缩</summary>

- **正交旋转消峰**：借助正交矩阵 $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$ 的不变性 $(\mathbf{X}\mathbf{Q}^\top)(\mathbf{Q}\mathbf{W}) = \mathbf{X}\mathbf{W}$，用 $2\times 2$ Hadamard 矩阵 $\mathbf{H}_2 = \frac{1}{\sqrt{2}}\begin{bmatrix}1 & 1 \\ 1 & -1\end{bmatrix}$ 右乘单通道尖峰 `[10.0, 0.2]`，得到 $[(10.0+0.2)/\sqrt{2},\; (10.0-0.2)/\sqrt{2}] = \mathbf{[7.212,\; 6.930]}$，峰值被瞬间摊平。**QuaRot**（`2404.00456`）用随机 Hadamard 旋转实现 Llama-2-70B `W4A4KV4`（PPL `3.32 → 3.79`）；**SpinQuant**（`2405.16406`）在 Stiefel 流形（全体正交矩阵构成的光滑几何曲面）上学习可合并旋转阵，把 Mistral-7B `W4A4KV4` 八任务均分从 `52.4%` 拉至 `68.6%`。但旋转只削平离群尖峰，仍须加跑红线 4 副语言探针。
- **KIVI 非对称 2-bit KV 压缩**（`2402.02750`）：把 KV 缓存画成“行 = token 时间步、列 = 特征通道”的二维网格——Key 离群值沿固定通道拉成整列纵条，必须**按列（按通道）量化**（$G=32$，误按行会令相对误差从 `9.60` 飙至 `47.00`）；Value 无固定离群列，异常值零散落在局部时间行，必须**按行（按 token）量化**（误按列会令误差从 `3.55` 暴涨至 `49.89`）；同时保留最近 $R=128$ 步 **FP16 滑窗残差**，整体峰值显存降 `2.6×`、吞吐升 `2.35×～3.47×`。

</details>

<a name="sec-14-3-3"></a>

### 14.3.3 子系统二：音频编码器的激活量化红线（`W4A8` vs. `W4A4`）

音频编码器（Conformer、Whisper Encoder、AuT）直接面对横跨数十 dB 的强元音与弱擦音（/s/、/sh/、/f/，4～7 kHz）。回代入式 `(14-11)` 的 `4.77 dB` 定律：含噪元音与弱擦音同帧时波峰因数 $\mathrm{CF}\approx 8$（`18.06 dB`），INT4 激活的理论 SQNR 为 $6.0206\times 4 + 4.7712 - 18.06 = \mathbf{10.79\ \mathrm{dB}}$（约 `10.8 dB`），与实验 `E14-09` 实测 `8.59 dB` 高度吻合。

两项实证直接划清边界：① **Conformer QAT**（量化感知训练，训练中模拟低比特舍入，`arXiv:2203.15952` 表 1）：Conformer-L 在 LibriSpeech `test-clean / test-other` 上 FP32 为 `2.0% / 4.4%`，`W4A8` 稳在 `2.1% / 4.4%`，一旦把激活也压成 INT4（`W4A4`）立刻飙至 `3.1% / 8.2%`（`+3.8 pp`）；② **Whisper-small PTQ**（训练后量化，不重训直接压低位宽，`arXiv:2511.08093` 表 2）：相对 FP32（`3.48% / 11.88%`），动态 INT8 减容 `-57%` 且 `test-other` 保持 `10.65%`，而粗糙 4-bit PTQ 推高 `test-other` `+1.61～+2.21 pp`。

`E14-09` 在 8 dB SNR 含噪擦音上复现了这一落差：`W4A8` 激活 SQNR **`26.71 dB`**、重建 SI-SDR **`26.57 dB`**、擦音误差 **`-18.84 dB`**；切至 `W4A4` 后三项分别崩至 **`8.59 dB`**、**`9.89 dB`** 与 **`-2.06 dB`**（恶化 `+16.78 dB`）。

> **现场试听对照（组 B · 编码器 `W4A8` vs. `W4A4`）**：本组锚定式 `(14-11)` 波峰因数 `4.77 dB` 定律，16 kHz / 2.56 s，基于真实普通话女声母源 `zh_female_clean.wav` 8 dB SNR 含噪衍生，共享增益 `1.0008`（试听前请调低音量）。
>
> - **安全档 `W4A8`**：[ch13_encoder_w4a8_fricative_clean.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav)（SI-SDR `23.22 dB`，擦音误差 `-16.49 dB`）
> - **崩塌档 `W4A4`**：[ch13_encoder_w4a4_fricative_degraded.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav)（SI-SDR `7.12 dB`，擦音误差 `-0.99 dB`）
> - **三步盲听法**：① 先听 `W4A8`，记下普通话清齿擦音（/s/、/sh/、4–7 kHz）起音与字尾气息的清脆度；② 立刻切到 `W4A4`，盯住同样的高频擦音与气声段，感受齿音明显糊成粗糙量化沙噪；③ 对照式 `(14-11)` 验证 `CF ≈ 18 dB` 时 4-bit 激活 SQNR 跌破 `11 dB` 的物理根因。工程结论：音频编码器首选 FP16/BF16、FP8 或动态 INT8（QAT 下可用 `W4A8`），避开 `W4A4`。

<a name="sec-14-3-4"></a>

### 14.3.4 核心组 7：声码器 BigVGAN `Snake` 量化放大悬崖与 `T-Mimi` 混合精度

直接吐出 24 kHz 波形的神经编解码器解码端与声码器（HiFi-GAN、BigVGAN、Mimi、Code2Wav）是全链最脆弱的一环。**BigVGAN 为何要发明周期 `Snake` 激活？** 自然语音由大量周期性基频谐波叠加而成，常规 ReLU 是分段直线，难以稳定外推高频周期波形；BigVGAN 特意在恒等映射 $x$ 上叠加周期项 $\frac{1}{\alpha_{\mathrm{snk}}}\sin^2(\alpha_{\mathrm{snk}} x)$（统一记作 $\alpha_{\mathrm{snk}}$，彻底避免与 §14.1.4 投机解码接受率 $\alpha$ 撞车），赋予网络天然的周期归纳偏置——然而成也高频周期，败也量化相位放大。

先用倍角公式 $\sin^2(\alpha x) = \frac{1-\cos(2\alpha x)}{2}$ 拆解 `Snake` 及其一、二阶导数（`E14-10`）。为与原论文及公式编号口径对齐，式 `(14-13)` 简记频率参数为 $\alpha \equiv \alpha_{\mathrm{snk}}$，下文展开与手算则统一写 $\alpha_{\mathrm{snk}}$，以彻底区分于投机解码接受率 $\alpha$：

$$
\mathrm{Snake}_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x), \qquad \frac{\mathrm{d}}{\mathrm{d}x}\mathrm{Snake}_\alpha(x) = 1 + \sin(2\alpha x) \in [0, 2], \qquad \frac{\mathrm{d}^2}{\mathrm{d}x^2}\mathrm{Snake}_\alpha(x) = 2\alpha\cos(2\alpha x) \tag{14-13}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $x,\; \delta x$ | 输入/噪声 | 声码器预激活隐特征及量化引入的微小舍入偏移 | 实数，全 INT4 下 $\delta x$ 可达 `0.05` 量级 |
| $\alpha_{\mathrm{snk}}$ | 结构 | `Snake` 周期激活的高频周期调制参数（区分于接受率 $\alpha$） | 正实数（高频通道常取 $\alpha_{\mathrm{snk}} \ge 5.0$） |
| $1+\sin(2\alpha_{\mathrm{snk}} x)$ | 一阶增益 | 局部线性斜率，峰值达 `2×` 放大 | 无量纲，取值 $[0, 2]$ |
| $2\alpha_{\mathrm{snk}}\cos(2\alpha_{\mathrm{snk}} x)$ | 二阶曲率 | 随 $\alpha_{\mathrm{snk}}$ 线性暴增的非线性弯曲度，决定二倍频杂散强度 | 实数，泰勒二次残项幅值正比于 $\alpha_{\mathrm{snk}}\,\delta x^2$ |

对量化偏移 $x \to x + \delta x$ 做二阶泰勒扰动展开，直接看清高频金属蜂鸣的来源：

$$
\begin{aligned}
\mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x + \delta x) - \mathrm{Snake}_{\alpha_{\mathrm{snk}}}(x)
&\approx \mathrm{Snake}'_{\alpha_{\mathrm{snk}}}(x)\,\delta x + \frac{1}{2}\mathrm{Snake}''_{\alpha_{\mathrm{snk}}}(x)\,(\delta x)^2 \\
&= \bigl(1 + \sin(2\alpha_{\mathrm{snk}} x)\bigr)\,\delta x + \alpha_{\mathrm{snk}}\cos(2\alpha_{\mathrm{snk}} x)\,(\delta x)^2
\end{aligned}
$$

> **符号速译**：上式中一阶项把量化偏移 $\delta x$ 乘以 $\sin(2\alpha_{\mathrm{snk}} x)$ 直接调制出**二倍频**杂散，二阶项 $\alpha_{\mathrm{snk}}\cos(2\alpha_{\mathrm{snk}} x)(\delta x)^2$ 则随高频参数 $\alpha_{\mathrm{snk}}$ 线性放大，成为全 INT4 刺耳金属尖啸的直接元凶。
>
> **3 点手算看清相位跳变与二阶谐波（$\alpha_{\mathrm{snk}} = 5.0,\ \delta x = +0.05$）**：

| 预激活相位位置 $x$ | 一阶项 $(1+\sin 2\alpha_{\mathrm{snk}} x)\delta x$ | 二阶项 $\alpha_{\mathrm{snk}}\cos(2\alpha_{\mathrm{snk}} x)\delta x^2$ | 真实输出偏差 $\Delta y$ / 倍率 | 失真机理 |
|---|---:|---:|---:|---|
| **极值波谷 $x = 0$**（曲率最大） | `0.0500` | **`+0.0125`**（占原误差 **`25%`**） | `0.0622`（`1.24×`） | 强烈二阶谐波直接注入高频杂散 |
| **斜率最大 $x = \pi/20 \approx 0.157$** | **`0.1000`**（线性翻倍 `2×`） | `0.0000` | `0.0979`（**`1.96×`**；$\delta x=0.07$ 为 `1.92×`） | 量化偏移被近乎翻倍放大 |
| **平坦驻点 $x = 3\pi/20 \approx 0.471$** | `0.0000` | `0.0000` | `0.0021`（`0.04×`） | 放大倍数沿波形从 `0.04×` 剧跳至近 `2×` |

> **30 秒代入验算与退化极限（`E14-10`）**：当 $\alpha_{\mathrm{snk}} = 5.0$、4-bit 仅引入 $\delta x = 0.05$ 偏移时，括号内相位角偏移 $2\alpha_{\mathrm{snk}}\delta x = 0.50\ \mathrm{rad} \approx 28.6^\circ$，经 $\sin(2\alpha_{\mathrm{snk}} x)$ 与二次项 $\alpha_{\mathrm{snk}}(\delta x)^2$ 激发出强烈高频二倍频金属蜂鸣。在 `E14-10` 玩具声码器上，内层 INT8 + 尾层 FP32 保持 SI-SDR **`41.54 dB`**（高频杂散 `-23.19 dB`），全 INT8 降至 `37.33 dB`，全 INT4 断崖崩至 **`12.45 dB`**、高频杂散飙至 **`+6.37 dB`**（恶化 `+29.56 dB`）。直观曲线见**图 14-SVG 下栏 `(b)`**，图中标示 `Snake(x), α=5`；右侧三子系统异构红线卡片对应组 A 真实女声试听 `SI-SDR 34.7→7.4 dB`（区分 `E14-10` 玩具核 `41.54→12.45 dB`）与 `T-Mimi` 50k 步 `PESQ −0.67`，明示声码器须守住 FP16 红线。**退化极限**：当 $\alpha_{\mathrm{snk}} \to 0^+$ 时，$\frac{1}{\alpha_{\mathrm{snk}}}\sin^2(\alpha_{\mathrm{snk}} x) \approx \alpha_{\mathrm{snk}} x^2 \to 0$，函数退化为恒等映射，相位放大消失。

Meta 的 **`T-Mimi`**（`arXiv:2601.20094`，12 层因果 Transformer $T_{1\text{–}12}$ + 线性波形头 $L$）以严格分层 QAT 证实了上述规律（完整训练 §4.2.2 与 50k 步表 2 口径隔离见 [`docs/source-authority.md`](../docs/source-authority.md)）：

| T-Mimi 逐层 QAT 配置 | 体积 `MiB`（十进制 `MB`） | PESQ-WB ($\uparrow$) | STOI ($\uparrow$) | SI-SDR（dB） | 工程启示 |
|---|---|---|---:|---:|---|
| **FP32 全精度（收敛）** | `155.6`（`163.2`） | **`3.21`** | — | — | 未量化 24 kHz 上限参考 |
| **全 4-bit**（50k 步） | `19.5`（`20.4`） | **`2.32`** | `0.96` | `15.82` | 较同步数混合精度暴跌 `-0.67` |
| **全 8-bit**（50k 步） | `38.9`（`40.8`） | `2.74` | `0.97` | `18.42` | 线性波形头量化引入高频粗糙感 |
| **$T_{1\text{–}10}$ 8-bit + $T_{11\text{–}12}, L$ FP32** | **`65.5`（`68.7`，`-58%`）** | **`2.99`（50k）/ `3.16`（收敛）** | `0.98` | `19.62` | Galaxy S22 单 `80 ms` 块 **`4.4 ms`**（RTF `0.055`，快 `9.57×`） |

同方向上，**`BitTTS`**（`arXiv:2506.03515`）用 1.58-bit 三值 QAT 将 JETS 从十进制 `25.66 MB` 压至 `4.39 MB`（MOS 从 `3.75` 降至 `3.09`，仍远胜缩通道 32-bit 小模型的 `1.20`）。

> **现场试听对照（组 A · 声码器精度悬崖）**：本组锚定式 `(14-13)` `Snake` 二阶谐波放大，16 kHz / 2.56 s，基于真实英文女声母源 `en_female_clean.wav` 衍生，共享增益 `1.1357`（试听前请调低音量）。
>
> - **FP32 干净参考**：[ch13_ref_fp32_speech.wav](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav)
> - **混合精度（内 INT8 + 尾 FP32）**：[ch13_vocoder_mixed_int8_fp32tail.wav](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav)（SI-SDR `34.72 dB`，杂散 `-21.28 dB`）
> - **全 INT4 声码器反例**：[ch13_vocoder_full_int4_buzz.wav](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav)（SI-SDR `7.43 dB`，金属蜂鸣 `+5.10 dB`）
> - **三步盲听法**：① 先听 FP32 参考，记住元音持续段的温润质感；② 切到混合精度，确认内层压到 INT8 只要守住尾层 FP32 仍近乎无损；③ 最后点全 INT4 反例，紧盯元音长音段立刻冒出的高频金属嗡鸣与毛刺，与式 `(14-13)` 的二倍频杂散一一印证。

![图61 三子系统异构量化消融：LLM 词义盲点、音频编码器 W4A8/W4A4 与 T-Mimi 逐层混合精度对照](../figures/fig61_ch12_hetero_quant_tmimi.png)

**三问读懂图 61**：① **左图 `(a)` 如何证实词义盲点？** 6-bit 精选分配的翻译分差 `-0.13` 区间跨零，RAVDESS 情感却显著下跌 `-3.71 pp`；② **中图 `(b)` 的曲线代表什么？** 展示编码器粗糙量化在噪声环境下放大 WER 退化的趋势，具体信号失真由 `E14-09` 实测（验收须固定同一转写集与归一化脚本）；③ **右图 `(c)` 双轴对照了哪两套数据？** 左轴为 `T-Mimi` 24 kHz PESQ-WB（收敛 `3.21 / 3.16` vs 50k 步 `2.74 / 2.32`），右轴为 `E14-10` 16 kHz 玩具核 SI-SDR（`41.54 / 37.33 / 12.45 dB`）。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1" data-sim-title="Lab 6 互动微模拟器：三子系统异构量化声码器试听与显存并发计算器">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 6 三子系统异构量化声码器试听与显存并发计算器
      <span class="sim-embed-sub">在 Tab 6A 切换 7B 稠密 / 30B-A3B MoE 与三子系统精度（含 1.6-bit 三值）及 KittenTTS 2 / TensorRT-Edge-LLM / SGLang-Omni v0.3.0 / NeuroPilot 端云预设，实时核验 H100 单卡显存与并发上限、拖动重尾峰度 κ 显微镜，并试听全 INT4 声码器金属蜂鸣反例（50k 步 PESQ 2.99 vs. 2.32）</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 6 三步互动剧本（从听破音到算清 MoE 并发账）**：
> 1. **亲耳验证全 INT4 金属蜂鸣**：展开上方 Lab 6（默认 Tab 6A），直接点击 **`反例 A · 全 INT4 声码器与合成蜂鸣（6A）`** 并播放音频，听见 `Snake` 量化悬崖导致的刺耳蜂鸣（PESQ 跌至 `2.32`）；
> 2. **一键体会低成本救场**：勾选 **`声码器 FP16 保护开关`**，观察总显存增量不到 `0.3 GiB`，而声码器音质瞬间回到无损区；
> 3. **切换架构验算并发上限**：在模型栏点选 **`30B-A3B MoE (3.3B Active)`**，配合调整 LLM 精度（如 FP8 / 1.6-bit 三值），实时核对单卡显存容量墙与 HBM 带宽并发上限的联动变化。

> **三子系统异构量化生产配比律与失效边界**：① **Thinker 骨干**：云端首选 FP8/INT8，端侧可用 W4A16 / `Q4_K_M`（极端体积可用 1.6-bit 三值），凡涉情绪交互须加跑副语言探针；② **Talker 与音频编码器**：守住 FP16/BF16、FP8 或动态 INT8（QAT 下 `W4A8`），避开 `W4A4`；③ **编解码器解码端与声码器**：权重仅占全栈 `1%–6%`，生产默认 **FP16/FP32**，仅手机极紧内存下用 `T-Mimi` 方案（内层 8-bit QAT + 末两层与线性头 FP32）。

---

<a name="sec-14-4"></a>

## 14.4 `[★★ 进阶选读]` 少步流匹配蒸馏与长音频动态计算

完成解耦与异构量化后，实时语音与长音频系统仍面对两座计算大山：生成端多步流匹配加 **CFG（无分类器引导，每步跑有条件与无条件两遍前向再外推）**往往需 `20–64` 次 **NFE（函数评估次数，即完整跑一遍神经网络的次数）**拉高首包；理解端 1 小时音频在 `25–50 Hz` 下产出 `90K–180K` token 拖垮 $O(S^2)$ Prefill。本节聚焦**少步流匹配蒸馏（`1–4 NFE`）**与**时间/深度双轴动态计算**：主文集中讲解物理机制、实验对照与 `SPAR-K` 稳态闭式推导，五大蒸馏公式族与时间轴剪枝细节按需折叠查阅。

<a name="sec-14-4-1"></a>

### 14.4.1 少步流匹配蒸馏（`1–4 NFE`）：从弯曲螺旋飞出到 MeanFlow / LSD

标准流匹配学的是瞬时切向速度 $\mathbf{v}_\theta(\mathbf{z}_\tau, \tau)$。在弯曲速度场上强行砍成 2 步 Euler 积分，就像蒙眼沿切线冲出盘山弯道——在 `E14-12` 的二维内旋弯道玩具例（向目标螺旋收敛的速度场，角速度 $\omega=2.4$、衰减率 $\lambda=1.6$，完整方程见文末 `E14-12`）中，2 步 Euler 单步放大因子达 `1.217 > 1`，末端误差高达 **`2.99541`**（16 步中点法为 `0.007787`）。

三大新一代少步蒸馏路线用三种互补直觉把弯道拉直、同时吸收掉 CFG 双倍前向：① **Shortcut 模型**靠“走一大步 $2\delta$ 的平均速度，必须等于先走两小步 $\delta$ 速度的均值”做二元自洽训练；② **MeanFlow**直接学习任意起止时刻 $[\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}]$ 之间的区间平均弦速度，把盘山弯道化成两点间一条直线（`IntMeanFlow` 进一步用积分均速省去显存吃重的 JVP 反向传播）；③ **拉格朗日自蒸馏（LSD）**干脆跳过教师模型，自洽拟合一步直达终点的端到端流映射，驱动 `Pocket-TTS` 在 M4 双核 CPU 上跑出 `6×` 实时。

> **现场试听对照（组 C · 少步 ODE 蒸馏）**：本组锚定式 `(14-17)` 与 `E14-12` 螺旋弯道过冲，16 kHz / 2.56 s，基于真实英文女声母源 `en_female_clean.wav` 衍生，共享增益 `1.1806`（试听前请调低音量）。① 先听 16 步中点参考 [ch13_ode_16step_reference.wav](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) 建立清晰声学基准；② 再听朴素 2 步 Euler 崩塌反例 [ch13_ode_2step_naive_euler_collapse.wav](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav)（SI-SDR `-19.68 dB`，潜空间均 L2 误差 `4.3203`），听辨轨迹切线过冲导致的严重发闷失真；③ 最后切到 2 步 MeanFlow 蒸馏 [ch13_ode_2step_meanflow_clean.wav](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav)（SI-SDR `18.88 dB`，潜空间 L2 误差 `0.0`），确认步数砍 `8×` 仍清晰还原。

![图62 少步流匹配蒸馏在 1–32 NFE 下的质量保持曲线与流式实时率 RTF / RTFx 加速对照](../figures/fig62_ch12_fewstep_distill_nfe.png)

**三问读懂图 62**：① **先认清两图坐标轴与曲线分叉**：左图 `(a)` 横轴为采样前向次数 `NFE`（`1`～`32` 对数刻度）、纵轴为合成感知质量代理分；红点线（未蒸馏 OT-CFM + CFG）需 `16–32 NFE` 才越过准无损线，砍至 `2 NFE` 质量骤崩；绿/蓝实线（`IntMeanFlow` 与 `Kyutai LSD`）在绿色 `2–4 NFE` 甜点区即紧贴上限；② **右图 `(b)` 看横轴方案对比与纵轴实时率 `RTF`**：带 CFG 的 16 步共 `32 NFE`，按 `3.2 ms/NFE` 算耗时 `102.4 ms`，相对 `80 ms` 帧移达 `RTF = 1.28 > 1`（红柱越过实时红线）；蒸馏至 `2 NFE` 与 `1 NFE` 后分别降至 `0.08`（`12.5×` 实时）与 `0.04`（`25.0×` 实时，总提速 **`32.0×`**）；③ **线上为何首选 `2–4 NFE` 而非盲追 1 步？** 1 步在强背景音效与宽带摩擦音上易轻微发哑，`2–4 NFE` 已留足 `6×–12×` 实时余量。

> **流时间方向切换提示（与第 13 章相反，展开公式前请先看）**：上一章 [第 13 章 §13.2.4](13_audio-reinforcement-learning.md#sec-13-2-4) 的 `FlowTTS-GRPO / DiffusionNFT` 沿用逆向去噪时间 $\tau = 1$（纯噪声）$\to 0$（清晰语音）；**本节下方全部公式（式 `14-14`～`14-18`）回切为与 [第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2) 一致的正向流时间 $\tau = 0$（纯噪声）$\to 1$（目标语音）**，遵循全局符号 `N2`（起止流时刻 $\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}$）与 `N5`（引导强度 $w_{\mathrm{cfg}} \ge 1$）。

<details data-pdf-mode="open-compact">
<summary>进阶展开：五大少步蒸馏数学族推导（式 14-14 至 式 14-18）与代表系统对照</summary>

**流时间方向声明**：本折叠块沿用正向流时间 $\tau=0$（纯噪声）$\to \tau=1$（目标语音），遵循全局符号 `N2`（起止流时刻 $\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}$）与 `N5`（引导强度 $w_{\mathrm{cfg}} \ge 1$）：

- **1. 一致性模型（CoMoSpeech `2305.06908` / FlashSpeech `2404.14700`）**：将同一 ODE 轨迹任意时刻 $\mathbf{z}_\tau$ 直接映射至终点并锁死端点恒等：
  $$
  f_\theta(\mathbf{z}_\tau, \tau) = f_\theta(\mathbf{z}_{\tau'}, \tau') \quad \forall\,\tau,\tau' \in [0, 1], \qquad f_\theta(\mathbf{z}_1, 1) = \mathbf{z}_1 \tag{14-14}
  $$
- **2. Rectified Flow 拉直与 CFG 消除（VoiceFlow `2309.05027` / ZipVoice `2506.13053`）**：将教师双路 CFG 速度吸收进单路学生（ZipVoice-Distill 4 NFE 相对 F5-TTS 32 NFE 在 H20 提速约 `23.7×`、单线程 Xeon 约 `30.56×`）：
  $$
  \mathbf{v}_{\mathrm{cfg}}(\mathbf{z}_\tau, \tau, \mathbf{c}) = w_{\mathrm{cfg}}\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \mathbf{c}) - (w_{\mathrm{cfg}} - 1)\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \varnothing) \tag{14-15}
  $$
- **3. Shortcut 模型（`2410.12557`）**：用“**走一大步 $2\delta$ 的平均速度，等于先走第一小步 $\delta$ 再走第二小步 $\delta$ 速度的平均**”施加二元自洽约束（`E14-13` 精确流残差严格 `0.0`）：
  $$
  \mathbf{s}_\theta(\mathbf{z}_\tau, \tau, 2\delta) = \frac{1}{2}\Bigl[\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta) + \mathbf{s}_\theta\!\bigl(\mathbf{z}_\tau + \delta\,\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta),\; \tau + \delta,\; \delta\bigr)\Bigr] \tag{14-16}
  $$
- **4. MeanFlow 平均速度恒等式（`2505.13447`）**：先看一维抛物线 $z(\tau)=\tau^2$（$v(\tau)=2\tau$，平均速度 $u = \tau_{\mathrm{src}}+\tau_{\mathrm{dst}}$），满足 $v(\tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}}-\tau_{\mathrm{src}})\frac{\mathrm{d}u}{\mathrm{d}\tau_{\mathrm{src}}} = 2\tau_{\mathrm{src}} + (\tau_{\mathrm{dst}}-\tau_{\mathrm{src}}) = u$。推广至高维时，对区间积分关系 $(\tau_{\mathrm{dst}}-\tau_{\mathrm{src}})\mathbf{u} = \int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}(\mathbf{z}_s,s)\mathrm{d}s$ 关于下端点 $\tau_{\mathrm{src}}$ 求全导数：
  - 左边按乘积求导得 $-\mathbf{u} + (\tau_{\mathrm{dst}}-\tau_{\mathrm{src}})\frac{\mathrm{d}\mathbf{u}}{\mathrm{d}\tau_{\mathrm{src}}}$；
  - 右边按变下限积分求导得 $-\mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}})$；
  - 移项并将全导数按链式法则展开为 $\frac{\mathrm{d}\mathbf{u}}{\mathrm{d}\tau_{\mathrm{src}}} = \frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}$（其中 $\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v}$ 需通过 **JVP 雅可比-向量积**算子求方向导数，`E14-13` 中心差分残差 `6.36e-11`）：
  $$
  \mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\!\left(\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}\right) \tag{14-17}
  $$
- **5. 免 JVP 积分均值速度（`IntMeanFlow` `2510.07979`）**：直接用教师速度在区间 $[\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}]$ 上做数值平均，彻底省掉显存吃重的 JVP 反向传播：
  $$
  \mathbf{u}_{\mathrm{int}}(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = \frac{1}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}}\int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_s, s)\,\mathrm{d}s
  $$
- **6. 拉格朗日自蒸馏（LSD `2505.18825`）**：免教师直接拟合端到端流映射 $\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}}$（`E14-13` 1 步误差 `2.29e-16`），驱动 Kyutai CALM / Pocket-TTS（M4 双核 CPU `6×` 实时）：
  $$
  \frac{\partial}{\partial \tau_{\mathrm{dst}}}\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}) = \mathbf{v}\!\left(\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}),\, \tau_{\mathrm{dst}}\right) \tag{14-18}
  $$

**式 `(14-14)`～`(14-18)` 核心 9 符号速译**：
- $\mathbf{z}_\tau$：流时刻 $\tau \in [0, 1]$ 处的潜空间音频状态；$f_\theta$：一致性直达终点映射网络。
- $\mathbf{c} / \varnothing$：文本或音色提示条件与无条件空占位符；$\mathbf{v}_{\mathrm{teach}}$：多步教师瞬时速度场。
- $\mathbf{s}_\theta,\; \delta$：Shortcut 条件步长平均速度网络与单小步跨度（两步合并为 $2\delta$）。
- $\mathbf{u}$：MeanFlow 在区间 $[\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}]$ 上的平均速度场（$\mathbf{u}_{\mathrm{int}}$ 为其免 JVP 积分形式）。
- $\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}}$：拉格朗日流映射算子，将 $\tau_{\mathrm{src}}$ 处状态一步推进至 $\tau_{\mathrm{dst}}$。

| 代表系统 | 出处 | 核心机制 | 目标 NFE | 代表实测表现 |
|---|---|---|---|---|
| **CoMoSpeech / FlashSpeech** | `2305.06908` / `2404.14700` | 一致性 / 潜在一致性 + 对抗 | 1～2 步 | 较扩散基线提速 `20×～150×` |
| **ZipVoice-Distill** | `2506.13053` | 向量场 + CFG 蒸馏 | 4 NFE | 相对 F5-TTS 32 NFE，H20 快 `23.7×` |
| **DMD2 / DMOSpeech 2** | `2405.14867` / `2507.14988` | 分布匹配 + GRPO 时长优化 | 4 步（教师引导 6–14+2–3） | 兼顾零样本自然度与低步数 |
| **IntMeanFlow / Latent MeanFlow** | `2510.07979` / `2606.18072` | 免 JVP 积分 / 潜空间 1 步声码器 | 1～3 步 | 潜空间 1 步声码器 RTF 最高改善 `17×` |
| **CALM / Pocket-TTS** | `2509.06926` / `2505.18825` | 连续 VAE + 小 MLP LSD | 1～少步 | 100M M4 双核 CPU `6×` 实时、`~200 ms` TTFA |

</details>

<a name="sec-14-4-2"></a>

### 14.4.2 核心组 8（前半）：长音频动态剪枝与 `SPAR-K` 稳态周期推导

理解端破局沿着**时间轴（削减序列长度 $S$：`Triage`、`AudioTETRIS`）**与**深度轴（削减层数 $L_{\mathrm{lyr}}$ 与浅层 KV：`SPAR-K`、`AudioKV`）**并行推进。时间轴两套预剪枝公式与模拟细节收于下方折叠区，本节分别给出 `SPAR-K` 周期交替早退的稳态闭式误差上界与 `AudioKV` 分层压缩预算。

<details data-pdf-mode="open-compact">
<summary>进阶展开：时间轴闭式剪枝 Triage（式 14-19）与几何跳变筛选 AudioTETRIS（式 14-20）</summary>

- **`Triage` Prefill 前闭式岭回归剪枝**（`arXiv:2609.38878`）：由音频编码器特征 $\mathbf{H}$（拼接无惩罚截距列 $\mathbf{1}$）直接拟合 LLM 内部注意力重要度 $\mathbf{a}$，在进入 Prefill 前按留存率 $\rho_{\mathrm{keep}}$ 筛除冗余帧。**为何注意力算力按平方缩减？** 自注意力矩阵大小为 $S \times S$，序列长度缩为 $\rho_{\mathrm{keep}} S$ 后，长宽同步缩放使计算量降为 $\rho_{\mathrm{keep}}^2 S^2$，因此净省比例高达 $1 - \rho_{\mathrm{keep}}^2$。论文实测将 Qwen2.5-Omni-3B 有效窗口由 `22 min` 扩至 `62 min`；教学模拟 `E14-14` 保留 `35.5%` 帧，对应有效窗口 `61.97 min`、Prefill 注意力省 **`87.4%`**、合成 $R^2=0.809$：
  $$
  \mathbf{w}^* = \bigl(\mathbf{H}^\top \mathbf{H} + \lambda \mathbf{I}\bigr)^{-1}\mathbf{H}^\top \mathbf{a}, \qquad \hat{a}_t = \mathbf{h}_t^\top \mathbf{w}^*, \qquad \Delta \mathrm{FLOP}_{\mathrm{attn}} = 1 - \rho_{\mathrm{keep}}^2 \tag{14-19}
  $$

  | 符号 | 中文人话 | 角色与取值 |
  |---|---|---|
  | $\mathbf{H},\; \mathbf{h}_t$ | 音频编码器输出特征矩阵与第 $t$ 帧特征向量 | 输入特征（拼截距列 $\mathbf{1}$） |
  | $\mathbf{a},\; \hat{a}_t$ | 离线校准得到的 LLM 真实注意力重要度与线性预测值 | 拟合目标与预筛选打分 |
  | $\lambda,\; \mathbf{w}^*$ | 岭回归正则系数与闭式求得的线性权重向量 | $\lambda=0.01$，一次性离线拟合 |
  | $\rho_{\mathrm{keep}},\; \Delta \mathrm{FLOP}_{\mathrm{attn}}$ | 保留帧比例与 Prefill 二次注意力算力节省比 | `0.355` $\to$ 省 `87.4%` |

- **`AudioTETRIS` 声学几何跳变筛选**（`arXiv:2610.13600`）：平稳元音相邻帧几乎重合（如三帧标量 `[1, 1, 1]` 在中帧跳变 $|1-1|+|1-1|=0$），短暂辅音爆发则在特征跳变 $g_t$ 上竖起尖峰（如 `[1, 5, 1]` 在中帧跳变 $|5-1|+|1-5|=8$）。`E14-15` 丢弃 `75%` 帧时，均匀 $4\times$ 抽帧仅召回 `30.0%` 辅音爆发（跳变能量 `31.62%`），按式 `(14-20)` 筛选召回 **`100.0%`**（能量 `88.09%`）：
  $$
  g_t = \bigl\|\mathbf{h}_t - \mathbf{h}_{t-1}\bigr\|_2 + \bigl\|\mathbf{h}_{t+1} - \mathbf{h}_t\bigr\|_2 \tag{14-20}
  $$

</details>

#### `SPAR-K` 周期交替早退（式 14-21）与 `AudioKV` 分层缓存（式 14-21b，`E14-16`）

自回归语音生成若照搬文本模型做“全程浅层早退”，每一步浅层截断造成的微小表征偏差都会写入 KV 缓存并传递给下一帧，导致声学漂移滚雪球发散。**`SPAR-K`**（`arXiv:2603.09215`）采取周期交替策略：每 $P$ 帧中前 $P-1$ 帧在浅层 $L_{\mathrm{exit}}$ 早退，第 $P$ 帧强制跑完全部 $L_{\mathrm{lyr}}$ 层把漂移按复位系数 $\kappa_{\mathrm{ref}}$ 压回零附近：

$$
e_t = \begin{cases}
\kappa_{\mathrm{ref}}\, e_{t-1}, & t \equiv 0 \pmod{P} \quad (\text{full refresh}), \\
\lambda_{\mathrm{kv}}\, e_{t-1} + \delta_{\mathrm{sh}}, & \text{otherwise} \quad (\text{exit at } L_{\mathrm{exit}}),
\end{cases}
\qquad
e_{\mathrm{peak}}^* = \frac{\delta_{\mathrm{sh}}\bigl(1 - \lambda_{\mathrm{kv}}^{P-1}\bigr)}{(1 - \lambda_{\mathrm{kv}})\bigl(1 - \kappa_{\mathrm{ref}}\lambda_{\mathrm{kv}}^{P-1}\bigr)} \tag{14-21}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $e_t,\; e_{\mathrm{peak}}^*$ | 状态/目标 | 第 $t$ 帧累积声学漂移与周期稳态峰值漂移 | 非负无量纲量 |
| $P,\; L_{\mathrm{exit}}$ | 调控 | 全深度刷新周期与浅层早退层号 | 正整数（`E14-16` 取 $P=4,\ L_{\mathrm{exit}}=16/32$） |
| $\lambda_{\mathrm{kv}},\; \delta_{\mathrm{sh}}$ | 动力学 | 历史漂移单步衰减率与浅层早退单步漂移注入 | $\lambda_{\mathrm{kv}}\in(0,1)$（`0.94`）、$\delta_{\mathrm{sh}}>0$（`0.06`） |
| $\kappa_{\mathrm{ref}}$ | 调控 | 全深度刷新后的残余漂移保留比例 | $(0,1)$（`0.08`，越小复位越彻底） |

> **零跳步 `SPAR-K` 稳态推导与逐帧漂移小表**：设周期稳态下刚完成全深刷新后的起点漂移为 $e_0^*$。先逐项写出前两步浅层递推：$e_1 = \lambda_{\mathrm{kv}} e_0^* + \delta_{\mathrm{sh}}$、$e_2 = \lambda_{\mathrm{kv}}^2 e_0^* + \delta_{\mathrm{sh}}(1 + \lambda_{\mathrm{kv}})$；连续 $P-1$ 步后由等比求和得刷新前峰值 $e_{\mathrm{peak}}^* = \lambda_{\mathrm{kv}}^{P-1} e_0^* + \delta_{\mathrm{sh}}\frac{1-\lambda_{\mathrm{kv}}^{P-1}}{1-\lambda_{\mathrm{kv}}}$。第 $P$ 步全深刷新令下一周期初值回到 $e_0^* = \kappa_{\mathrm{ref}} e_{\mathrm{peak}}^*$，代回移项合并 $(1 - \kappa_{\mathrm{ref}}\lambda_{\mathrm{kv}}^{P-1}) e_{\mathrm{peak}}^* = \delta_{\mathrm{sh}}\frac{1-\lambda_{\mathrm{kv}}^{P-1}}{1-\lambda_{\mathrm{kv}}}$，导出式 `(14-21)` 右侧闭式解！
>
> - **退化极限**：不刷新（$P\to\infty$）时 $\lambda_{\mathrm{kv}}^{P-1}\to 0$，收敛至连续早退不动点 $e_\infty = \delta_{\mathrm{sh}}/(1-\lambda_{\mathrm{kv}}) = 0.06/0.06 = \mathbf{1.0}$；完全清零（$\kappa_{\mathrm{ref}}=0$）时分母第二项退为 $1$。
> - **数值验算（`E14-16` 前 9 帧逐帧锯齿）**：代入 $\lambda_{\mathrm{kv}}=0.94,\ \delta_{\mathrm{sh}}=0.06,\ \kappa_{\mathrm{ref}}=0.08,\ P=4$，稳态闭式峰值 $e_{\mathrm{peak}}^* = (1-0.94^3)/(1-0.08\times 0.94^3) = \mathbf{0.1815}$（较朴素连续早退 120 帧峰值 `0.9994` 压低 **`5.51×`**），省下 $(3/4)\times(16/32) = \mathbf{37.5\%}$ 层计算。从 $e_0=0$ 起的锯齿轨迹直观如下：

| 帧步 $t$ | 执行模式 | 递推关系 | 累积漂移 $e_t$ |
|---:|---|---|---:|
| `0` | 初值 | 初始零漂移 | `0.0000` |
| `1` | 浅层早退 | $0.94 \times 0 + 0.06$ | `0.0600` |
| `2` | 浅层早退 | $0.94 \times 0.0600 + 0.06$ | `0.1164` |
| `3` | 浅层早退 | $0.94 \times 0.1164 + 0.06$ | `0.1694` |
| **`4`** | **全深刷新** | **$0.08 \times 0.1694$（回弹归近零）** | **`0.0136`** |
| `5` | 浅层早退 | $0.94 \times 0.0136 + 0.06$ | `0.0727` |
| `6` | 浅层早退 | $0.94 \times 0.0727 + 0.06$ | `0.1284` |
| `7` | 浅层早退 | $0.94 \times 0.1284 + 0.06$ | `0.1807` |
| **`8`** | **全深刷新** | **$0.08 \times 0.1807$（再次清零回弹）** | **`0.0145`** |

与深度早退正交，**`AudioKV`**（`arXiv:2604.06694`）按浅/深层分工分配 KV 保留比例（浅层只盯局部声学窗、深层维系长程语义），将两组分层缓存占比独立表述为：

$$
\frac{M_{\mathrm{AudioKV}}}{M_{\mathrm{full}}} = \frac{L_{\mathrm{sh}}\rho_{\mathrm{sh}} + (L_{\mathrm{lyr}} - L_{\mathrm{sh}})\rho_{\mathrm{dp}}}{L_{\mathrm{lyr}}} \tag{14-21b}
$$

> **符号速译**：$M_{\mathrm{AudioKV}}/M_{\mathrm{full}}$ 为压缩后与全量 KV 显存之比；$L_{\mathrm{lyr}}$ 与 $L_{\mathrm{sh}}$ 为总层数与浅层组层数；$\rho_{\mathrm{sh}}, \rho_{\mathrm{dp}} \in (0,1]$ 为浅/深层保留率。代入 `E14-16`（32 层 8 KV 头 16K 上下文 FP16 全量 `2048.0 MiB`，前 12 层留 `25%`、后 20 层留 `60%`），等效仅 `15` 层，压缩至 **`960.0 MiB`**（净省 **`53.12%`**）。

![图63 时间轴动态 token 剪枝（AudioTETRIS / Triage）与深度轴周期早退（SPAR-K）对照](../figures/fig63_ch12_dynamic_token_pruning.png)

**三问读懂图 63**：① **左图 `(a)` 剪枝 75% 时为何差距悬殊？** 三条示意代理曲线同由 `76.5%` 出发，均匀降采样跌至 `48.2%`（`-28.3 pp`），而 `Triage`（`73.9%`）与 `AudioTETRIS`（`74.8%`）保住关键声学帧；② **右图 `(b)` 的锯齿如何读懂？** 模拟 120 帧（12.5 Hz 下 `9.6 s`），朴素早退爬向 `0.999`，`SPAR-K` 每 4 帧全深复位把漂移牢牢锁在 `0.1815` 以下并省下 `37.5%` 层执行次数；③ **两轴能否叠加？** 时间轴砍长度 $S$、深度轴砍层数 $L_{\mathrm{lyr}}$、缓存轴压浅层 KV，三者正交互补。

> **失效边界**：`Triage` 为查询无关预剪枝，事后提问的微弱背景音线索易被提前筛掉（宜换 `AudioScorer` 或 `A-PACK`）；`SPAR-K` 节省的层数不能直接等同于墙钟提速，且模拟漂移不能替代真人盲听。

---

<a name="sec-14-5"></a>

## 14.5 端侧与边缘全模态部署：滑窗 RoPE 平移、2026-12 生态与异构芯片现实

把全模态实时语音交互塞进笔记本、手机、车载座舱与浏览器标签页，面对的不再是 80 GiB HBM3 机柜，而是 4～16 GiB 统一内存与数瓦热设计功耗的边缘 SoC。本节剖析端侧滑窗 KV 与 RoPE 平移数学，并梳理截至 `2026-12-25` 的端侧运行时与五大芯片平台部署现实。

<a name="sec-14-5-1"></a>

### 14.5.1 核心组 8（后半）：`llama.cpp-omni` 三线程流水与滑窗 KV + RoPE 后缀平移

开源端侧标杆 **`llama.cpp-omni`**（基于上游 `llama.cpp` 的 `libmtmd` 扩展，C++ 源码导读见 [`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)）将 9B 全模态权重拆为 **五份独立 GGUF（VPM 视觉、APM 听觉、LLM 骨干、TTS 声学 LM、Projector 桥接）+ 独立 Token2Wav**（25 Hz 滑窗含 25 主 token + 3 帧前瞻 = `120.0 ms` 算法前瞻），天然落地三子系统异构量化。

运行时拆出 `llm_thread`、`tts_thread` 与 `t2w_thread` 三线程异步流水并配原子打断信号 `break_event`。好比汽车装配线：第一辆车必须依次走完三道工序耗时 `490 ms` 才能下线，但流水线打满进入稳态后，每隔最慢那道工序的 `240 ms` 就能吐出一辆新车。串行耗时与稳态节拍、吞吐增益满足（`E14-18`）：

$$
T_{\mathrm{serial}} = T_{\mathrm{LLM}} + T_{\mathrm{TTS}} + T_{\mathrm{T2W}}, \qquad T_{\mathrm{pipe}} = \max\!\bigl(T_{\mathrm{LLM}},\, T_{\mathrm{TTS}},\, T_{\mathrm{T2W}}\bigr), \qquad G_{\mathrm{pipe}} = \frac{T_{\mathrm{serial}}}{T_{\mathrm{pipe}}} \tag{14-22}
$$

> **符号速译**：$T_{\mathrm{LLM}}, T_{\mathrm{TTS}}, T_{\mathrm{T2W}}$ 为三模块单轮耗时（`ms`）；$T_{\mathrm{serial}}$ 为串行总耗时，$T_{\mathrm{pipe}}$ 为流水线稳态节拍，$G_{\mathrm{pipe}}$ 为稳态吞吐增益（注意 $T_{\mathrm{pipe}}$ 刻画稳态出货节拍而非第一句首包 `TTFA`）。代入 `240 / 140 / 110 ms` 得 $T_{\mathrm{serial}} = 490.0\ \mathrm{ms}$、$T_{\mathrm{pipe}} = 240.0\ \mathrm{ms}$、$G_{\mathrm{pipe}} = \mathbf{2.042\times}$。在 Apple M4 Max 上将 VPM 卸载至 CoreML ANE（苹果神经网络引擎）后，整套 9B 系统内存 `< 12 GiB`、端侧响应 `< 650 ms`（RTX 4090 `< 550 ms`）。

#### 滑窗 KV 滞回驱逐与 RoPE 后缀左移不变性（8 槽映射表 + 精确证明，`E14-17`）

长对话中为何不设单一上限 `4000`、每来 1 个新 token 就踢掉 1 个变成 `3999`？那样会令每一步都触发昂贵的整段内存拷贝与旋转平移。端侧借鉴**空调 `26℃` 开机、`24℃` 停机的滞回温控思路**，采用**双水位滞回驱逐**：永久锁住前 $N_{\mathrm{keep}}$ 个系统与音色锚点；每当 $n_{\mathrm{past}} > H_{\mathrm{hi}}$（`4000`），按整单元一次性弹出最老 $N_{\mathrm{disc}}$ 个非系统 token 直至跌破 $H_{\mathrm{lo}}$（`3500`），留出 `500` token 缓冲带再继续平稳增长。

先看 **8 槽微演练映射表**，一眼看懂为何驱逐后必须对幸存键左移 RoPE 角度（锚点占 `[0, 1]`，驱逐 `[2, 3, 4]` 即 $N_{\mathrm{disc}}=3$，查询原位置 $m=8$ 随槽位前移为 $m'=5$，考察幸存键原位置 $n=6$）：

| 阶段状态 | 物理槽位 `[0..4]` 存放内容 | 新查询坐标 $m$ | 幸存键坐标 $n$ | 相对距离 $m - n$ | 物理后果 |
|---|---|---:|---:|---:|---|
| **1. 驱逐前** | `[0,1,2,3,4,5,6,7]`（8 槽满） | `8` | `6` | **`+2`**（正常过去） | 相对相位正确 |
| **2. 驱逐后漏移 RoPE** | `[0,1,5,6,7]`（搬槽未改角） | `5` | `6`（旧角） | **`-1`**（反号变未来） | 注意力相位瞬间崩塌 |
| **3. 同步左移 `-3` 恢复** | `[0,1,5,6,7]`（全员减 `3`） | `5` | `3`（新角） | **`+2`**（精确还原） | 点积与驱逐前完全一致 |

利用[第 0 章 §0.2.5](00_math-foundations.md#sec-0-2-5)旋转群正交性 $\mathbf{R}(\theta_1)^\top\mathbf{R}(\theta_2) = \mathbf{R}(\theta_2-\theta_1)$，对幸存键左乘逆旋转 $\mathbf{R}(-N_{\mathrm{disc}})$（即 `llama_memory_seq_add(..., -N_disc)`），点积满足精确位置平移不变性：

$$
\begin{aligned}
\bigl\langle \mathbf{R}(m - N_{\mathrm{disc}})\mathbf{q},\; \mathbf{R}(n - N_{\mathrm{disc}})\mathbf{k} \bigr\rangle
&= \mathbf{q}^\top \mathbf{R}(m - N_{\mathrm{disc}})^\top \mathbf{R}(n - N_{\mathrm{disc}})\,\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}\bigl((n - N_{\mathrm{disc}}) - (m - N_{\mathrm{disc}})\bigr)\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}(n - m)\,\mathbf{k} = \bigl\langle \mathbf{R}(m)\mathbf{q},\; \mathbf{R}(n)\mathbf{k} \bigr\rangle
\end{aligned} \tag{14-23}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{q},\; \mathbf{k}$ | 输入 | 当前查询向量与幸存历史键向量 | $\mathbb{R}^{d_k}$（`E14-17` 取 $d_k = 64$） |
| $m,\; n$ | 坐标 | 驱逐前查询与历史键的全局位置编号 | 非负整数（如 $m=3850,\ n=3610$） |
| $N_{\mathrm{disc}}$ | 调控 | 本次滑窗淘汰丢弃的过期 token 总数 | 正整数（`E14-17` 整单元丢弃 `600`） |
| $\mathbf{R}(\cdot)$ | 算子 | 块对角 2D RoPE 正交旋转矩阵 | $\mathbb{R}^{d_k \times d_k}$，满足 $\mathbf{R}^\top\mathbf{R}=\mathbf{I}$ |

> **30 秒关键节点表与退化极限（`E14-17`，45 单元双水位触发历程）**：系统锚点 $N_{\mathrm{keep}}=256$、高/低水位 `4000 / 3500`，连续输入 45 个 1 秒多模态单元（每单元 `100` token）：

| 关键节点 | 输入后瞬时 $n_{\mathrm{past}}$ | 是否超 `4000` | 弹出动作（整单元） | 动作后 $n_{\mathrm{past}}$ | 累计丢弃量 |
|---|---:|---|---|---:|---:|
| **初始锚点**（0 单元） | `256` | 否 | 永久锁定系统与音色锚点 | `256` | `0` |
| **第 37 单元** | `3956` | 否 | 逼近高水位，继续平稳写入 | `3956` | `0` |
| **第 38 单元（触发 #1）** | **`4056`** | **是** | 弹出 6 单元（`-600`）并 RoPE 左移 | **`3456`** | `600` |
| **第 44 单元（触发 #2）** | **`4056`** | **是** | 再弹 6 单元（`-600`）并 RoPE 左移 | **`3456`** | `1200` |
| **第 45 单元（终态）** | `3556` | 否 | 稳居双水位区间内 | **`3556`** | **`1200`** |

在 $m=3850, n=3610, N_{\mathrm{disc}}=600$ 上执行左移后点积误差仅 **`4.09e-13`**（机器零），漏做左移则相位空洞畸变暴增至 **`2.6508`**。**退化极限**：$N_{\mathrm{disc}}=0$ 时恒等；若 $H_{\mathrm{lo}} \to H_{\mathrm{hi}}$，滞回带消失，每步都触发内存拷贝。

![图127 llama.cpp-omni 三线程异步流水线甘特图与 4000/3500 双水位滑动 KV + RoPE 坐标平移](../figures/fig127_concept_llamacpp_omni_sliding_kv.png)

**三问读懂图 127**：① **左栏 `(a)` 甘特图如何把 `490 ms` 压到 `240 ms`？** LLM（`240 ms`）、TTS（`140 ms`）与 Token2Wav（`110 ms`）跨队列并行重叠，稳态节拍由最慢级决定（`2.042×` 吞吐）；② **右栏 `(b)` 的滞回与平移缺一不可在哪？** 锚点保人设、双水位防抖动拷贝、RoPE 左移守住相对相位连续（图意 `64/500`，`E14-17` 整单元实算 `256/600`）；③ **为何端侧仍保留 TTS/声码器高精度？** 呼应图 126，小体量声学模块保 FP16 才能守住波形听感。

> **失效边界**：RoPE 后缀平移只保护幸存窗口内部的相对距离，已被驱逐出窗口的早期事实（若未写入锚点或外部记忆）不可恢复，且多模态 M-RoPE / TMRoPE 须对时间维同步平移。

<a name="sec-14-5-2"></a>

### 14.5.2 2026-12 端侧运行时栈与超轻量音频模型锚点

截至 `2026-12-25`，端侧语音与全模态部署已收敛为三条清晰工程主线：**跨平台离线/WebGPU 运行时**（让无 CUDA 的笔记本、手机与浏览器都能跑通流式转写与语音合成）、**手机原生 PLE 卸载多模态**（通过每层嵌入卸载把活跃内存锁死在 `1.5–3.0 GiB` 红线内），以及**十兆到数百兆级超轻量端侧语音模型**（借助 `1.6-bit` 三值量化或紧凑声学网络直出实时波形）。完整版本迭代清单、体积实测与生态锚点收于下方折叠速查（全表归档见 [`ecosystem.html`](../site/ecosystem.html) 与 [`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)）。

<details data-pdf-mode="open-compact">
<summary>2026-12 端侧运行时版本更新与超轻量语音模型实测清单</summary>

- **跨平台语音运行时大更新**：**`whisper.cpp v1.8.3`**（MIT）大幅强化跨厂商 **Vulkan 后端（实测最高达 `12×` 加速）**，让 AMD/Intel 核显与普通笔记本脱离 CUDA 即可高速跑离线转写；**`sherpa-onnx v2.0.x`**（Apache-2.0）统一离线流式 ASR（Zipformer/SenseVoice/Parakeet）、TTS（Kokoro/Matcha）、说话人日志与 Silero VAD，覆盖 12+ 语言绑定与嵌入式 Linux；**`ExecuTorch`**（BSD-3-Clause）通过 `torch.export` 原生支持 Whisper、Gemma 3n、Voxtral、Parakeet 与轻量化 TTS 音频管线，直连 XNNPACK、CoreML、Qualcomm QNN 与 Vulkan；**`LiteRT-LM`**（`0.20.2` 修复开源构建 Apple Silicon Metal 子图缓冲超限）与其浏览器端 **`LiteRT-LM.js`**（Apache-2.0，基于 WebGPU）分别覆盖手机与零服务端隐私网页推理。
- **手机原生多模态标杆**：**Gemma 3n**（E2B/E4B）借 **PLE（每层嵌入卸载，把庞大的词表嵌入表放进外存按需读取、不挤占活跃计算内存）**将活跃内存压至 `1.5–3.0 GiB`（`E14-18` 实算 E4B 为 `2.726 GiB`）；全面 **Apache-2.0** 的 **Gemma 4**（`arXiv:2607.02770`）须留意模态边界——仅 `E2B`、`E4B` 与 `12B Unified` 支持原生音频，`26B-A4B / 31B` 为纯图文模型。
- **超轻量端侧语音标杆**：**`KittenTTS 2`** 以 `1.6-bit` 三值量化将 1.7B TTS 压至整包仅 **`~492 MB`（十进制，`~469 MiB`）**（16 语 115 音色）；**`Gradium Phonon`**（`2026-12-15`）将 `4.5M/6.8M/13M` 声学模型配 `2.7M` 编解码器扩至 15 语，总下载体积低至 **`11.5 MB`（十进制，`~11.0 MiB`）**；另有 **Kokoro-82M**（Apache-2.0，WebGPU 直跑）、**Kyutai Pocket-TTS**（100M，M4 双核 CPU `6×` 实时、`~200 ms` TTFA）、**Moonshine Tiny**（27M，TTFT `~50 ms`）与 **SenseVoice-Small**（234M）。

</details>

> **端侧四层商业许可雷区速查（完整 `L01–L29` 审计见[第 15 章 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5)、[`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与 [`2026-12.json`](../reports/snapshots/2026-12.json)）**：`Higgs Audio v2/v3`（`L16`）权重含非商/年活限制；`KittenTTS 2`（Stellon Labs Community License，`< 1M USD` 年营收）与 `Supertonic-3`（Open RAIL-M）代码开源但权重受限（`L22`）；`Kyutai Pocket-TTS` 为门控 `CC-BY-4.0`（商用洁净，需署名）；`Liquid AI LFM2/3-Audio`（`L15`）与 `Stable Audio Open Small`（`L17`）免费商用上限分别为 `10M USD` 与 `1M USD` 年营收。商用零风险基线优先选 `Gemma 4` 音频子集、`Kokoro-82M`、`NeuTTS Air` 与 `sherpa-onnx` 配 Apache-2.0/MIT 权重。

<a name="sec-14-5-3"></a>

### 14.5.3 异构端侧芯片五大代表平台与避障约束

端侧部署成败取决于算子与芯片微架构的契合度。下表给出五大主流边缘硬件的代表栈与首要避障点（完整芯片算子支持矩阵见 [`ecosystem.html`](../site/ecosystem.html) 与 [`HB-04`](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)）：

| 端侧芯片平台 | 2026-12 主力推理栈 | 音频 / 全模态优势 | 真实瓶颈与第一避障点 |
|---|---|---|---|
| **Apple Silicon**（M/A 系列） | `llama.cpp-omni`、`mlx-audio`、CoreML、`whisper.cpp` | 统一内存零拷贝；ANE（苹果神经网络引擎）极低功耗常驻 VAD / ViT 卸载 | **ANE 4-bit 回退**：ANE 偏好 FP16/INT8，INT4 权重易静默回落 Metal GPU |
| **Qualcomm Hexagon NPU**（骁龙） | **`QHexRT`**、**`VoiceAI-HexKL`**、QNN SDK（高通神经处理接口）、ExecuTorch QNN | `QHexRT` 推动全栈纯 NPU 常驻零 CPU 回落；`VoiceAI-HexKL` 专优低延迟语音核 | 传统 QNN 常缺原生 STFT/梅尔算子须拆 CPU 前端；严格检查静态张量对齐 |
| **MediaTek Dimensity APU**（联发科天玑） | **`MediaTek NeuroPilot`**、LiteRT、ExecuTorch | 补齐安卓旗舰联发科 APU 生态，高能效 INT8 / W4A16 异构调度 | 频谱预处理易回落 CPU 引发跨区拷贝；部署前核验逐算子落核与热节流（芯片发热降频） |
| **NVIDIA Jetson Orin / Thor** | **`NVIDIA TensorRT-Edge-LLM`**、JetPack、TRT-LLM | 与云端同源 CUDA/TensorRT 生态，支持动态形状与 GPU 端频谱计算 | 功耗 `7–60 W`；Orin Nano `8 GiB` 限 `<= 4B`，9B 全模态需 AGX Orin `32/64 GiB` |
| **跨厂商 PC / 浏览器 / 边缘 CPU** | **`whisper.cpp v1.8.3`**（Vulkan `12×`）、**`sherpa-onnx v2.0.x`**、**`LiteRT-LM.js`** | 零 CUDA 核显加速、12+ 语言嵌入绑定与零服务端 WebGPU 隐私推理 | 浏览器标签页受 `1–2 GiB` 配额与冷启动制约，须配 IndexedDB + `AudioWorklet`（低延迟音频独立线程） |

![图64 端侧与边缘全模态部署内存占用与延迟全景及 llama.cpp-omni 双水位滑窗 KV 锯齿控制](../figures/fig64_ch12_edge_llamacpp_ram_latency.png)

**三问读懂图 64**：① **先看左图 `(a)` 横纵轴与三道设备竖线**：横轴为活跃内存占用（`GiB`，对数刻度，越左越轻）、纵轴为单次响应或块延迟（`ms`，越下越快）；`4 GiB` 手机红线内坐落 `T-Mimi`（`65.5 MiB / 4.4 ms`）、`Pocket-TTS`（`0.25 GiB / 200 ms`）与 `Gemma 3n / 4`（`2.2–3.1 GiB / 260–290 ms`，第 15 章轻量 E2B 单块口径 `49–55 ms`）；`Orin Nano 8 GiB` 与 `16 GiB` 桌面线右侧为 9B 全双工 `llama.cpp-omni`（`9.8–10.6 GiB`，`520–620 ms`）；② **右图 `(b)` 看通话时长横轴与缓存 token 纵轴**：红虚线无淘汰很快破万 OOM，绿实线在 `4000 → 3500` 双水位间锯齿循环左移，支撑无限长对话；③ **纯语音与音视频速率有何差异？** 右图按纯语音约 `17 tok/s` 在 `220 s` 首次触顶，`E14-17` 接入 `100 tok/s` 多模态流后 `38 s` 即首次触顶，机制完全一致。

云端 FP8 与端侧量化一键复现配方详见 Layer-2 实战手册 [**手册 07（HB-07）工坊 2 §3.4**](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

<a id="omni-mini-9a"></a>

> **Omni-Mini 零 GPU 贯通站 9a / 9（Day 13 · 帧移口径流式 RTF 与三子系统异构量化预算）**
> 承接[站 8b](13_audio-reinforcement-learning.md#omni-mini-8b)，配合浏览器 [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html) 交互验算显存与位宽，用纯 NumPy 锁死帧移归一化 RTF 与三子系统异构量化信噪比（代码包 `ch13`）。
>
> - **一键核验参考解**：`python3 -m codes.chapters.ch13.chapter13_experiments --exercise E14-04` 与 `--exercise E14-07`
> - **零泄露动手填空**：补全 `codes/chapters/ch13/student/stubs.py` 中的 `todo_e13_04_hop_normalized_rtf` 与 `todo_e13_07_hetero_quant_sqnr`，运行 `--mode student --check-student`。
> - **下一站衔接**：抵达收官站[第 15 章 · 站 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b)，完成评测红线复核与四层商用许可签收。

---

<a name="sec-14-6"></a>

## 14.6 失效边界、8 段试听清单与 18 道零 GPU 练习（E14-01 ～ E14-18）

<a name="sec-14-6-1"></a>

### 14.6.1 全章核心机制失效边界总表

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程补救手段 |
|---|---|---|---|
| **Roofline 带宽上限与均摊 RTF** | 启用 CUDA Graph 且显存未触顶的稳态负载 | 平均 `RTF = 0.91 < 1` 遇单块尖峰仍连带 3 块迟到；仅看 `TTFB` 会被 44 B WAV 头蒙蔽 `204 ms` | 强制监控 p95/p99 `TTFA`、`ICL` 与零卡顿 `Goodput`，核算 $\min(C_{\max}^{\mathrm{BW}}, C_{\max}^{\mathrm{VRAM}})$ |
| **单卡串行共置或失衡 SM 切分** | 极低并发（$C=1\text{–}2$）测试环境 | 串行共置在高并发下因队头阻塞令 p99 腰斩；`116/16 SM` 失衡切分令声码器饥饿 | 百亿级走 `vLLM-Omni`/`SGLang-Omni v0.3.0` 跨卡解耦；单卡走 `VoxServe` `100/32 SM` + 紧急车道 |
| **全模型统一低位宽、只测文本** | 文本指标仅检验词义子空间 | 6-bit 骨干情感跌 `-3.71 pp`；编码器 `W4A4` 擦音失真 `+16.78 dB`；声码器全 INT4 跌至 `2.32 PESQ` | 严守三子系统异构配比律，上线前必测情感、声调与高频擦音三探针 |
| **激进 1 步蒸馏与朴素连续早退** | 轨迹笔直的短句稳态声学场景 | 未蒸馏 2 步 Euler 飞离弯曲流形；无刷新连续早退导致 KV 声学漂移逼近 `1.0` | 生产取 `2–4 NFE` MeanFlow/LSD 甜点区；早退配 `SPAR-K` 周期全深刷新 |
| **无 RoPE 平移滑窗与盲导 NPU** | 极短单轮问答或纯 CPU 推理 | 驱逐旧 KV 漏做 $-N_{\mathrm{disc}}$ 左移产生 `2.65` 相位空洞；ANE/QNN/APU 盲导 INT4 或频谱算子引发静默回落 | `4000/3500` 双水位 + RoPE 同步左移；核验逐算子落核，前端频谱显式异构切分 |

#### 云端 + 端侧一页终极部署决策卡

| 目标部署形态 | 首选推理引擎 / 运行栈 | 三子系统量化配比 | 核心延迟 / 显存控制手段 | 第一防雷检查项 |
|---|---|---|---|---|
| **云端百亿全模态高并发** | `vLLM-Omni` / `SGLang-Omni v0.3.0` | Thinker `FP8` + 编码器 `FP8/BF16` + 声码器 `FP16` | 三池跨卡解耦 + SHM/NCCL 零拷贝 + 3:1 混合注意力 | 同算 `min(BW, VRAM)`，防 44 B WAV 头假 TTFB |
| **云端 1B–7B 严格 SLO 单卡** | `VoxServe`（CUDA Green Contexts） | 主干 `FP8/INT8` + 声码器 `FP16` | `100/32 SM` 空间切分 + 全卡 `132 SM` 紧急车道 | 关闭同步宿主气泡，监控 p99 `ICL` 与 `Goodput` |
| **端侧笔记本 / 桌面 9B 全双工** | `llama.cpp-omni`（五份独立 GGUF） | Thinker `Q4_K_M` + Talker/编码器/声码器 `FP16` | 三线程异步流水 + `4000/3500` 滑窗 KV + RoPE 左移 | 核验 `-N_disc` 左移，防 ANE 4-bit 静默回落 |
| **手机 / 车载 `<= 3 GiB` 离线** | `ExecuTorch` / `LiteRT-LM` / `TRT-Edge-LLM` | 主干 `INT4/PLE` + 编码器 `W4A8/INT8` + `T-Mimi` 末层 `FP32` | `2–4 NFE` MeanFlow/LSD + 频谱前端显式拆 CPU | 必测热节流降频、4–7 kHz 擦音与情感探针 |
| **零安装浏览器隐私语音** | `LiteRT-LM.js`（WebGPU）/ `sherpa-onnx` | `Kokoro-82M` / `Moonshine Tiny`（`<= 1 GiB` 配额） | `IndexedDB` 缓存权重 + `AudioWorklet` 独立音频线程 | 核对商用许可（避 `L16/L22` 非商或营收上限） |

<a name="sec-14-6-2"></a>

### 14.6.2 8 段确定性零 GPU 试听音频总清单（同组共享增益校验）

以下 8 段 16 kHz 单声道 WAV（各 2.56 s）由 [`generate_ch13_audio.py`](../codes/chapters/ch13/examples/generate_ch13_audio.py) 基于真实人声母源（组 A/C：`en_female_clean.wav`；组 B：`zh_female_clean.wav`）确定性加工导出，同组严格共用导出增益并锁存校验和于 [`MANIFEST.json`](../codes/chapters/ch13/audio/MANIFEST.json)。试听前请调低音量：

| 实验组与对应章节 | 试听音频链接（16 kHz / 2.56 s） | 有效 / 峰值（dBFS） | 核心指标与听感 |
|---|---|---|---|
| **组 A · §14.3.4**（增益 `1.1357`） | [ch13_ref_fp32_speech.wav](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav) | `-17.713` / `-1.748` | FP32 真实英文女声基线（`en_female_clean.wav`），谐波与齿擦音自然清晰 |
| **组 A · §14.3.4**（增益 `1.1357`） | [ch13_vocoder_mixed_int8_fp32tail.wav](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) | `-17.707` / `-1.711` | 内层 INT8 + 尾层 FP32，SI-SDR `34.72 dB`，杂散 `-21.28 dB` |
| **组 A · §14.3.4**（增益 `1.1357`） | [ch13_vocoder_full_int4_buzz.wav](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) | `-17.685` / `-1.412` | 全 INT4 声码器：SI-SDR `7.43 dB`，高频金属蜂鸣 `+5.10 dB` |
| **组 B · §14.3.3**（增益 `1.0008`） | [ch13_encoder_w4a8_fricative_clean.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) | `-18.123` / `-1.495` | 编码器 `W4A8`（`zh_female_clean.wav` 8 dB SNR）：SI-SDR `23.22 dB`，擦音误差 `-16.49 dB` |
| **组 B · §14.3.3**（增益 `1.0008`） | [ch13_encoder_w4a4_fricative_degraded.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) | `-18.635` / `-1.412` | 编码器 `W4A4`：SI-SDR `7.12 dB`，擦音误差 `-0.99 dB`，高频齿音糊成沙噪 |
| **组 C · §14.4.1**（增益 `1.1806`） | [ch13_ode_16step_reference.wav](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) | `-16.442` / `-2.422` | 16 步中点 ODE 真实人声参考（`en_female_clean.wav`） |
| **组 C · §14.4.1**（增益 `1.1806`） | [ch13_ode_2step_naive_euler_collapse.wav](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) | `-30.189` / `-10.823` | 朴素 2 步 Euler：SI-SDR `-19.68 dB`（潜空间 L2 错 `4.3203`），过冲发闷崩塌 |
| **组 C · §14.4.1**（增益 `1.1806`） | [ch13_ode_2step_meanflow_clean.wav](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) | `-15.632` / `-1.412` | 2 步 MeanFlow：SI-SDR `18.88 dB`（潜空间 L2 错 `0.0`），8× 减步清晰还原 |

<a name="sec-14-6-3"></a>

### 14.6.3 18 道零 GPU 练习（E14-01 ～ E14-18）

全部 18 道确定性练习推荐通过统一教学入口 `scripts/omni_lab.py` 按题号带步进追踪（`--trace`）复现（底层位于 [`chapter13_experiments.py`](../codes/chapters/ch13/chapter13_experiments.py)，全量运行 `< 0.5 s`）：

```bash
.venv/bin/python scripts/omni_lab.py run E14-01 --trace
.venv/bin/python scripts/omni_lab.py run ch14 --list
.venv/bin/python -m codes.chapters.ch13.examples.generate_ch13_audio --check
```

正文先列出首遍必做的 **5 道骨架核心题**（`E14-01`、`E14-04`、`E14-10`、`E14-12`、`E14-18`），其余 **13 道拓展题**完整收纳于紧随其后的折叠抽屉（全部 `E14-01..E14-18` 锚点与核验数值完整保留）。

<a id="e14-01"></a>

#### E14-01 `[热身 · 纸笔手算]`：Prefill 与 Decode 的 Roofline 算术强度及 H100 拐点

H100 SXM 的 HBM3 带宽为 $3.35\ \mathrm{TB/s}$，FP16 与 FP8 稠密峰值算力分别为 $989\ \mathrm{TFLOPS}$ 与 $1979\ \mathrm{TFLOPS}$。请按式 `(14-1)` 与 `(14-2)` 计算两档精度下的硬件拐点 $I^*$，再核算 $4096 \times 4096$ FP16 线性层（$b_w = b_a = 2\ \mathrm{B}$）在单路解码（$B = 1, S_{\mathrm{step}} = 1$）、批解码（$B = 32, S_{\mathrm{step}} = 1$）与 Prefill（$B = 1, S_{\mathrm{step}} = 2048$）下的算术强度、Tensor Core 利用率及受限区。同号配套脚本另演示 RTX 4090（拐点 `163.89 FLOP/B`）与 Apple M4 Max（`59.34 FLOP/B`）。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示**：方阵 $d\times d$、$b_w=b_a=2$ 时化简为 $I(M) = M / (1 + 2M/d)$。
- **拐点**：$I_{\mathrm{FP16}}^* = 989 / 3.35 = \mathbf{295.22\ \mathrm{FLOP/B}}$；$I_{\mathrm{FP8}}^* = 1979 / 3.35 = \mathbf{590.75\ \mathrm{FLOP/B}}$。
- **最终答案**：$M=1$ 得 $I = \mathbf{0.9995\ \mathrm{FLOP/B}}$（利用率 **`0.339%`**，带宽受限）；$M=32$ 得 $I = \mathbf{31.508\ \mathrm{FLOP/B}}$（利用率 `10.67%`，仍带宽受限）；$M=2048$ 得 $I = \mathbf{1024.0\ \mathrm{FLOP/B}} > 295.22$（利用率 **`100.0%`**，算力受限）。常见错漏：遗漏乘加因子 `2` 或漏算输出激活写入。

</details>

<a id="e14-04"></a>

#### E14-04 `[热身 · 纸笔手算]`：帧移归一化 RTF、WAV 文件头陷阱与 ASG 感知投机解码

某流式语音服务在 $14.0\ \mathrm{ms}$ 吐出 44 字节 WAV 文件头，首帧可播 PCM 实于 $218.0\ \mathrm{ms}$ 抵达；后续 8 个帧移 $D_{\mathrm{hop}} = 80.0\ \mathrm{ms}$ 音频块计算耗时为 $[62, 68, 66, 146, 62, 60, 60, 60]\ \mathrm{ms}$。按式 `(14-5)` 求虚假领先差、平均 RTF、RTFx、块间抖动 MAD 及 `0 ms` 与 `45 ms` 缓冲下的固定时限迟到块数与等待中断次数；另按式 `(14-6)` 求 $K = 4,\ \gamma = 0.12$ 下精确匹配（$\alpha = 0.35$）与 ASG（$\alpha = 0.78$）的投机加速比。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **文件头与迟到雪球**：虚假静默黑洞 $218.0 - 14.0 = \mathbf{204.0\ \mathrm{ms}}$；均耗时 `73.0 ms`，$\mathrm{RTF} = \mathbf{0.9125}$，$\mathrm{RTFx} = \mathbf{1.096\times}$，7 个间隔均值 `74.571 ms`、$\mathrm{Jitter}_{\mathrm{MAD}} = \mathbf{20.408\ \mathrm{ms}}$。零缓冲下按原时钟第 3～5 块依次迟到 `40 / 22 / 2 ms`（固定时限迟到 **`3` 块**；等待顺延播放器暂停 **`1` 次共 `40 ms`**）；加 `45 ms` 缓冲后两种计数均为 `0`。
- **投机加速比**：单轮开销 $1 + 4\times 0.12 = 1.48$；精确匹配 $\mathbb{E}[L_{\mathrm{acc}}]=(1-0.35^5)/0.65=1.530 \Rightarrow \mathbf{1.034\times}$；ASG 感知匹配 $\mathbb{E}[L_{\mathrm{acc}}]=(1-0.78^5)/0.22=3.233 \Rightarrow \mathbf{2.185\times}$。

</details>

<a id="e14-10"></a>

#### E14-10 `[零 GPU 实验 + 手算]`：子系统三——神经声码器全 INT4 Snake 悬崖与 `T-Mimi` 混合精度

运行 `chapter13_experiments.py` 复现 `E14-10`（`simulate_vocoder_quant_cliff`，$\alpha = 5.0$，式 `(14-13)`），对比内层 INT8 + 尾层 FP32、全层 INT8 与全层 INT4 的 SI-SDR 和 $\ge 3.5\ \mathrm{kHz}$ 杂散比；另手算 Meta `T-Mimi` 在 Galaxy S22 上每 `80 ms` 块耗时 `4.4 ms`（CNN-Mimi 为 `42.1 ms`）的 RTF 与提速倍数。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **玩具声码器悬崖**：内层 INT8 + 末层 FP32 达 **`41.54 dB`** SI-SDR（高频杂散 **`-23.19 dB`**）；全 INT8 降至 `37.33 dB`；全 INT4 崩至 **`12.45 dB`**、杂散飙至 **`+6.37 dB`**（恶化 `+29.56 dB`）。
- **`T-Mimi` 手算**：$\mathrm{RTF} = 4.4 / 80.0 = \mathbf{0.055}$（`18.2×` 实时），相对卷积 CNN-Mimi 提速 $42.1 / 4.4 = \mathbf{9.57\times}$。

</details>

<a id="e14-12"></a>

#### E14-12 `[★ 进阶 · 零 GPU 实验]`：弯曲螺旋流 ODE 截断误差与 `1.6-bit` 三值量化对照

主任务运行 `chapter13_experiments.py` 复现 `E14-12`：对二维弯曲螺旋场 $\mathrm{d}(\mathbf{z} - \mathbf{z}_{\mathrm{tgt}})/\mathrm{d}\tau = (-\lambda \mathbf{I} + \omega \mathbf{J})(\mathbf{z} - \mathbf{z}_{\mathrm{tgt}})$（$\omega = 2.4,\ \lambda = 1.6,\ \mathbf{z}_0 = [-1.2, 0.9]^\top,\ \mathbf{z}_{\mathrm{tgt}} = [1.0, 0.2]^\top$），求 $\tau=1$ 精确终点解析解，并对比显式 Euler 与二阶中点法（RK2）在 2 步与 16 步下的末端误差。

附加延展对照（纸笔核算）：比较 **`KittenTTS 2`**（1.7B 参数 `1.6-bit` 三值量化，理论每 5 权重打包 1 字节即 `0.20 B/param`，含词表与声学头实装约 `~492 MB` 十进制）与 `E14-03` 9B 全模态栈中 `0.20B` 声码器坚守 **FP16**（`2.0 B/param`）的体积占比，解释为何主干可激进三值压缩而声码器必须守住 FP16 红线。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **螺旋流 ODE 精确解与误差**：$e^{-1.6}\mathbf{R}(2.4)[-2.2, 0.7]^\top + [1.0, 0.2]^\top = \mathbf{[1.2321, -0.2042]^\top}$。一阶 Euler 2 步 / 16 步误差为 **`2.99541` / `0.13762`**（2 步单步放大因子 `1.217 > 1` 切线飞出）；二阶中点法（RK2）2 步 / 16 步误差为 **`0.61617` / `0.007787`**。
- **`1.6-bit` 三值 vs. 声码器 FP16 红线对照**：1.7B 三值纯权重净重 $1.7\times 10^9 \times 0.20 = 3.40\times 10^8\ \mathrm{B} \approx \mathbf{324.2\ \mathrm{MiB}}$（整包实装 `~492 MB` 十进制 / `~469 MiB`），压缩比超 `6×`；而 9B 栈中 0.20B 声码器坚持 FP16 仅占 $0.40\times 10^9 / 2^{30} = \mathbf{0.373\ \mathrm{GiB}}$（仅占总权重 `6.035 GiB` 的 **`6.17%`**），极小体积代价即可完全避开式 `(14-13)` 的 `Snake` 量化金属尖啸悬崖。

</details>

<a id="e14-18"></a>

#### E14-18 `[核心 · 纸笔手算]`：端侧三线程异步流水线、PLE 3 GiB 内存上限与稳态节拍校准

完成三项端侧全模态系统参数核算与口径校准：

1. `llama.cpp-omni` 的 Token2Wav 25 Hz 流式滑窗由 `25` 步长主 token 与 `3` 帧前瞻 token 组成，求总窗长与算法前瞻延迟；
2. 对照 **Gemma 3n E4B**（与 Apache-2.0 **Gemma 4 E4B** 音频子集同属 PLE 卸载范式），设借每层嵌入卸载（PLE）将 8B 原始权重压至 `4.0B` 活跃 INT4 参数（$0.5\ \mathrm{B/param}$），叠加十进制 `390 MB`（$3.9\times 10^8\ \mathrm{B}$）声学/视觉编码器与 `512 MiB` 运行缓存，按严格二进制 `GiB`（$2^{30}\ \mathrm{B}$）核算是否稳居 `3.0 GiB` 手机红线内；
3. 设三线程耗时为 LLM `240.0 ms`、TTS `140.0 ms`、Token2Wav `110.0 ms`，按式 `(14-22)` 求串行耗时、三线程异步流水线稳态瓶颈节拍与吞吐增益，并说明为何该节拍不等于首句 `TTFA`。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **Token2Wav 滑窗**：总窗长 $25 + 3 = \mathbf{28}$ token、步长 `25` token；25 Hz 下每帧 `40.0 ms`，3 帧算法前瞻延迟 $3 \times 40.0 = \mathbf{120.0\ \mathrm{ms}}$。
- **PLE 3 GiB 手机红线**：$(4.0\times 10^9\times 0.5 + 3.9\times 10^8 + 512\times 2^{20}) / 2^{30} = 2.92687\times 10^9 / 1.07374\times 10^9 = \mathbf{2.726\ \mathrm{GiB}} < 3.0\ \mathrm{GiB}$，稳落手机安全红线内。
- **三线程异步流水线**：串行总耗时 $240.0 + 140.0 + 110.0 = \mathbf{490.0\ \mathrm{ms}}$；异步重叠稳态节拍由最慢级 $\max(240, 140, 110) = \mathbf{240.0\ \mathrm{ms}}$ 决定，稳态吞吐增益 $490.0 / 240.0 = \mathbf{2.042\times}$。**口径校准**：`240.0 ms` 是流水线打满后的续块稳态节拍，第一句首包仍需依次穿过三级启动管线。

</details>

<details>
<summary>拓展练习：带宽并发、显存总账、量化蒸馏与滑窗平移（共 13 题）</summary>

> 收录题号：`E14-02`、`E14-03`、`E14-05` 至 `E14-09`、`E14-11`、`E14-13` 至 `E14-17`。

<a id="e14-02"></a>

#### E14-02 `[核心 · 纸笔手算]`：HBM3 带宽墙下的单卡实时并发路数天花板

32 层、8 KV 头、$d_k = 128$ 主干部署在单卡 H100（$3.35\ \mathrm{TB/s},\ \eta_{\mathrm{bw}} = 0.75$）。按式 `(14-3)` 算单步 FP16 KV，再核算 10 分钟音频三场景的 $C=1$ 单步耗时与纯带宽上限 $C_{\max}^{\mathrm{BW}}$：① 7.6B 稠密 FP16、12.5 Hz、8K；② 3.3B 激活 MoE FP8（FP8 KV）、12.5 Hz、8K；③ 7.6B 稠密 FP16、50 Hz 双轨、60K。

- **参考答案**：单 token KV 为 **`128.0 KiB`**（FP8 `64.0 KiB`），有效带宽 `2512.5 GB/s`。① 单步 **`6.477 ms`**、上限 **`173` 路**；② 单步 **`1.527 ms`**、上限 **`368` 路**（80 GiB 显存容量上限先卡在 `~96` 路）；③ 20 ms 预算仅 `50.25 GB`，上限骤跌至 **`4` 路**。

<a id="e14-03"></a>

#### E14-03 `[核心 · 纸笔手算]`：双流 Thinker–Talker 二进制显存总账与音频上下文 token 税

按式 `(14-4)` 用二进制 `MiB / GiB` 审计 9B 端侧栈单路运行显存：Thinker 8B `Q4_K_M`（`0.56 B/param`，36 层 8 KV 头 $d_k=128,\ S=8192$），Talker 0.35B（20 层 4 KV 头 $d_k=64,\ S=2048$）、编码器 0.45B、声码器 0.20B 全保 FP16，FP16 KV，运行缓冲 `2560 MiB`；并求 10 分钟音频在 12.5 Hz 单工、双工与 50 Hz 单工下的 token 数。

- **参考答案**：Thinker 权重 `4.172 GiB` + 其余 FP16 `1.863 GiB` = **`6.035 GiB`**（声码器 `0.373 GiB` 仅占 **`6.17%`**）；Thinker KV **`1152.0 MiB`**（与 Ch00/01 误差 `0.0`），Talker KV **`40.0 MiB`**；总计 **`9.699 GiB`**（稳落 12 GiB 门槛）。10 分钟 token 数为 **`7,500` / `15,000` / `30,000`**。

<a id="e14-05"></a>

#### E14-05 `[热身 · 纸笔手算]`：解耦 Serving 提速复核与跨阶段隐状态 IPC 带宽膨胀

核验 `vLLM-Omni` Qwen3-Omni 首包由 `426,078 ms` 压至 `1,164 ms` 的降幅、Qwen3-TTS 较 HF `15,513 ms` 压至 `64 ms` 的提速比，以及 `SGLang-Omni` $\mathrm{RTF} = 0.0513$ 的 RTFx；再按式 `(14-7)` 求 32 路 12.5 Hz 下传递 4096 维 FP16 隐状态与 4 字节 token ID 的带宽比。

- **参考答案**：首包降幅 **`99.73%`**、Qwen3-TTS 提速 **`242.39×`**、`SGLang-Omni` $\mathrm{RTFx} = \mathbf{19.49\times}$；$\mathrm{BW}_{\mathrm{hid}} = \mathbf{3.277\ \mathrm{MB/s}}$ vs $\mathrm{BW}_{\mathrm{id}} = \mathbf{1.6\ \mathrm{KB/s}}$，膨胀比精确为 **`2048.0×`**。

<a id="e14-06"></a>

#### E14-06 `[核心 · 纸笔手算]`：`VoxServe` 单卡 132-SM 空间切分与三车道 SLO 有效吞吐

按式 `(14-8)` 设 $S_{\mathrm{tot}}=132,\ R_{\mathrm{LM}}^0=58.8,\ \beta_{\mathrm{LM}}=0.55,\ R_{\mathrm{cod}}^0=160.0,\ \beta_{\mathrm{cod}}=0.82$；异步宿主取 $\eta_{\mathrm{host}}=1.0$、同步取 `0.78`，90% 系数 $\eta_{\mathrm{urg}}=0.97$、99% 为 90% 的 `0.917×`；无切分串行按 `50.0 × 0.84` 及 `× 0.72` 核算。手算对比 `132/0`、`116/16`、`100/32` 异步与同步四种配置。

- **参考答案**：`132/0` 为 **`42.00 / 30.24 req/s`**；`116/16` 声码器短板跌至 **`27.50 req/s`**；`100/32` 异步达最优 **`48.56 / 44.53 req/s`**（99% 较无切分升 `47.3%`）；`100/32` 同步因宿主气泡降至 **`37.87 / 34.73 req/s`**。

<a id="e14-07"></a>

#### E14-07 `[零 GPU 实验]`：对称/非对称均匀量化与每通道离群通道挽救

运行 `chapter13_experiments.py` 复现 `E14-07`（种子 `1207`，式 `14-9`～`14-11`）：检验 4096 点正弦波对称 INT8/INT4 SQNR 对照 $6.02B+1.76\ \mathrm{dB}$、2048 点 ReLU 对称 vs 非对称 INT4、$32\times 64$ 含 `12×` 离群通道权重的每张量 vs 每通道 INT4。

- **参考答案**：8-bit 理论 **`49.93 dB`**、实测 **`49.95 dB`**（INT4 **`25.09 dB`**）；ReLU INT4 对称 `17.63 dB` → 非对称 **`24.31 dB`**（`+6.68 dB`）；离群权重每张量 `7.25 dB` → 每通道 **`18.92 dB`**（`+11.66 dB`）。

<a id="e14-08"></a>

#### E14-08 `[零 GPU 实验]`：子系统一——LLM 主干“词义盲点”模拟器

运行 `chapter13_experiments.py` 复现 `E14-08`（种子 `1208`，`simulate_llm_lexical_blindspot`）：500 条 32 维隐状态样本，词义方向 `±2.40`、情感子空间 `±0.36`，对比 FP16、6-bit 与 4-bit（玩具外推）下的词义与情感准确率变化。

- **参考答案**：FP16 词义 `100.0%`、情感 `89.0%`；6-bit 词义降幅 `0.0 pp`、情感跌 **`-3.6 pp`**；4-bit 词义仍 `0.0 pp`、情感暴跌 **`-34.0 pp`**。

<a id="e14-09"></a>

#### E14-09 `[零 GPU 实验]`：子系统二——音频编码器 `W4A8` 与 `W4A4` 的高频擦音退化

运行 `chapter13_experiments.py` 复现 `E14-09`（种子 `1209`，`simulate_encoder_w4a8_vs_w4a4`）：在 8 dB SNR 含 4.5–6.5 kHz 清擦音 16 kHz 语音上对比 `W4A8` 与 `W4A4` 的激活 SQNR、重建 SI-SDR 与 $\ge 3.5\ \mathrm{kHz}$ 擦音误差。

- **参考答案**：`W4A8` 激活 SQNR **`26.71 dB`**、SI-SDR **`26.57 dB`**、擦音误差 **`-18.84 dB`**；`W4A4` 分别崩至 **`8.59 dB`**、**`9.89 dB`** 与 **`-2.06 dB`**（恶化 `+16.78 dB`）。

<a id="e14-11"></a>

#### E14-11 `[★ 进阶 · 零 GPU 实验]`：二阶 Hessian 灵敏度与动态规划最优混合精度分配

运行 `chapter13_experiments.py` 复现 `E14-11`（`hessian_mixed_precision_allocator`，式 `14-12`）：4 层等长网络曲率 `[1, 2, 80, 2000]`，平均位宽预算 $\bar{B} = 8.0$、候选 `{4, 8, 16}`，求精确动态规划最优组合并对比均匀 8-bit 损失扰动。

- **参考答案**：32 种可行分配中 **`[4, 4, 8, 16]`** 最优，总扰动 **`0.408216`**（均匀 8-bit 为 `0.77091`），同等体积下扰动降低 **`1.89×`**。

<a id="e14-13"></a>

#### E14-13 `[★ 进阶 · 实验 + 手算]`：MeanFlow 偏微分恒等式、Shortcut 自洽与单步 LSD 提速

运行 `chapter13_experiments.py` 复现 `E14-13`（式 `14-16`～`14-18`），核验 $(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = (0.25, 0.75)$ 的 MeanFlow 残差、$\delta=0.5$ 的 Shortcut 残差与 1 步 LSD / 2 步 MeanFlow 误差；并手算 `3.2 ms/NFE`、`80.0 ms` 帧移下 16 步 + $2\times$ CFG、2 步蒸馏与 1 步 LSD 的 RTF。

- **参考答案**：MeanFlow 残差 **`6.36e-11`**、Shortcut 残差 **`0.0`**、1 步 LSD 误差 **`2.29e-16`**、2 步 MeanFlow **`5.55e-17`**。流式 RTF：16 步 + CFG（32 NFE）**`1.280`**（超实时）→ 2 步 **`0.080`**（`16.0×`）→ 1 步 LSD **`0.040`**（**`32.0×`**）。

<a id="e14-14"></a>

#### E14-14 `[★ 进阶 · 实验 + 手算]`：`Triage` Prefill 前闭式线性注意力剪枝

运行 `chapter13_experiments.py` 复现 `E14-14`（种子 `1214`，`triage_closed_form_pruner`，式 `14-19`）：12 维特征（300 校准 / 200 测试），闭式岭回归（$\lambda = 0.01$，截距不惩罚）保留 $\rho_{\mathrm{keep}} = 35.5\%$（71/200 帧），验证测试 $R^2$、重要度留存、倒序标签对照，并手算由 `22.0 min` 扩展后的窗口时长与二次注意力 FLOP 削减比。

- **参考答案**：测试 $R^2 = \mathbf{0.809}$、重要度留存 **`79.38%`**（倒序对照跌至 `-0.942` 与 `34.62%`）；有效窗口 $22.0 / 0.355 = \mathbf{61.97\ \mathrm{min}}$，二次注意力削减 $1 - 0.355^2 = \mathbf{87.4\%}$。

<a id="e14-15"></a>

#### E14-15 `[★ 进阶 · 零 GPU 实验]`：`AudioTETRIS` 声学几何跳变剪枝与均匀抽帧对比

运行 `chapter13_experiments.py` 复现 `E14-15`（种子 `1215`，`audiotetris_transition_pruner`，式 `14-20`）：120 帧序列含 10 处辅音爆发 `[7, 16, 29, 43, 52, 67, 79, 88, 103, 113]`，剪除 `75.0%` 帧，对比局部跳变筛选与均匀 $4\times$ 抽帧的辅音召回与能量留存。

- **参考答案**：均匀 $4\times$ 抽帧仅命中 `16 / 52 / 88`（召回 **`30.0%`**，跳变能量 `31.62%`）；式 `(14-20)` 局部跳变筛选召回 **`100.0%`**（10/10，能量 **`88.09%`**）。

<a id="e14-16"></a>

#### E14-16 `[★ 进阶 · 纸笔 + 实验]`：`SPAR-K` 周期交替早退与分层缓存压缩算例

按式 `(14-21)` 与 `(14-21b)`（`chapter13_experiments.py` 核验）：① 32 层模型 120 帧流式生成（$L_{\mathrm{exit}}=16,\ \delta_{\mathrm{sh}}=0.06,\ \lambda_{\mathrm{kv}}=0.94,\ \kappa_{\mathrm{ref}}=0.08$），对比全程早退与每 $P=4$ 帧全深刷新的峰值漂移与层计算节省；② 32 层 8 KV 头 $d_k=128,\ S=16384$ FP16 缓存，前 12 层留 `25%`、后 20 层留 `60%`，手算压缩后容量与节省比例。

- **参考答案**：① 朴素连续早退逼近不动点 `1.0`（120 帧峰值 **`0.9994`**），`SPAR-K` 稳态闭式峰值 **`0.1815`**（压低 **`5.51×`**）并省下 **`37.5%`** 层计算；② 全量 `2048.0 MiB` 等效缩至 `15` 层 = **`960.0 MiB`**，净省 **`53.12%`**。

<a id="e14-17"></a>

#### E14-17 `[零 GPU 实验 + 手算]`：`llama.cpp-omni` 滑窗 KV 滞回驱逐与 RoPE 后缀平移不变性

系统保留 $N_{\mathrm{keep}}=256$、水位 `4000 / 3500`，连续输入 45 个 100-token 多模态单元，手算驱逐次数、累计丢弃量与终态 $n_{\mathrm{past}}$；再运行 `chapter13_experiments.py`（种子 `1217`，64 维向量，$m=3850, n=3610, N_{\mathrm{disc}}=600$）核验式 `(14-23)` 平移误差与漏移相位空洞。

- **参考答案**：第 38 与第 44 单元各触发 1 次驱逐（共 **`2` 次**，每次弹 6 单元 `600` token，累计丢弃 **`1200`**，偏移量 `1200`），第 45 单元后终态 $n_{\mathrm{past}} = \mathbf{3556}$；左移后误差 **`4.09e-13`**，漏移空洞畸变 **`2.6508`**。

</details>

> **本章如果只记住 3 件事**
> 1. **解码看带宽、并发取短板、实时看帧移**：单路流式解码深陷 HBM 带宽墙（H100 算力利用率 `< 1%`）；多并发必须同算 `min(C_max^BW, C_max^VRAM)` 并统一十进制/二进制单位；监控紧盯首帧可播 PCM（`TTFA`）、帧移归一化 `RTF` 与块间抖动 `ICL`，避开 44 B WAV 头幻觉与延迟雪球。
> 2. **三子系统异构量化铁律不可一刀切**：Thinker 可压 FP8/`Q4_K_M`/1.6-bit 三值（须测情感盲点），音频编码器守住 `W4A8/INT8` 防 4–7 kHz 擦音糊化，占重仅 `1%–6%` 的声码器默认守住 **FP16**（或 `T-Mimi` 末层 FP32）避开 `Snake` 金属蜂鸣悬崖。
> 3. **少步、动态与滑窗把全模态装进端侧**：云端走三池解耦或单卡 `100/32 SM` 切分；流匹配蒸馏取 `2–4 NFE` 甜点区、`SPAR-K` 周期全深刷新防漂移；端侧靠 `4000/3500` 双水位滑窗 KV 加 `-N_disc` RoPE 左移实现无限长实时交互。
>
> **下一章阅读导航**：引擎跑顺、显存省够之后，真正的上线闸门才刚刚开始——**同一段合成语音换个听测面板绝对 MOS 能凭空差 `0.83` 分、单边归一化错配能凭空炸出 `+68 pp` 假 WER、首页标着 MIT 的热门模型却因底层非商语料遗传在法务评审被一票否决**。下一章进入 **[第 15 章：数据集、定量榜单、评测红线与系统选型验收](15_evaluation-benchmarks-selection.md)**，亲手拆除这三大评测与合规暗雷。

---

## 延伸阅读与核心文献

1. Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4), 65–76.
2. Kwon, W., Li, Z., Zhuang, S., et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM). SOSP 2023, `arXiv:2309.06180`.
3. Zheng, L., Yin, L., Xie, Z., et al. (2024). *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention). NeurIPS 2024, `arXiv:2312.07104`.
4. vLLM-Omni Team (2025–2026). *vLLM-Omni: A Framework for Efficient Multi-Modal & Any-to-Any Model Inference* (`github.com/vllm-project/vllm-omni`).
5. SGLang-Omni Team (2025–2026). *SGLang-Omni v0.3.0 & SGLang Diffusion: Disaggregated Serving for Speech & Omni Models* (`github.com/sgl-project/sglang-omni`).
6. Kamahori, K., Kadekodi, R., Ghai, G., et al. (2026). *VoxServe: Streaming-Centric Serving System for Speech Language Models*. `arXiv:2602.00269`.
7. Xu, J., Guo, Z., He, J., et al. (2025). *Qwen2.5-Omni Technical Report* (TMRoPE & Sliding-Window DiT). `arXiv:2503.20215`.
8. Qwen Team (2025–2026). *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); *Qwen3-TTS Technical Report* (`arXiv:2601.15621`).
9. Défossez, A., Mazaré, L., Orsini, M., et al. (2024). *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue* (Mimi & DepFormer). `arXiv:2410.00037`.
10. Ding, S., Meadowlark, P., He, Y., et al. (2022). *4-Bit Conformer with Native Quantization Aware Training for Speech Recognition*. Interspeech 2022, `arXiv:2203.15952`.
11. Söhler, A., Irigoyen, J., & Kirkedal, A. S. (2025). *Quantizing Whisper-small: How design choices affect ASR performance*. `arXiv:2511.08093`.
12. Geng, M., et al. (2026). *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks: A Qwen2-Audio Quantization Case Study*. `arXiv:2609.26823`.
13. Wu, H., Do, B. V., Suda, N., et al. (Meta, 2026). *T-Mimi: A Transformer-based Mimi Decoder for Real-Time On-Phone TTS*. ICASSP 2026, `arXiv:2601.20094`.
14. Kawamura, M., et al. (LY Corp., 2025). *BitTTS: Highly Compact Text-to-Speech Using 1.58-Bit Quantization and Weight Indexing*. Interspeech 2025, `arXiv:2506.03515`.
15. Lee, S.-g., Ping, W., Ginsburg, B., Catanzaro, B., & Yoon, S. (2023). *BigVGAN: A Universal Neural Vocoder with Large-Scale Training* (Snake Activation). ICLR 2023, `arXiv:2206.04658`.
16. Ashkboos, S., et al. (2024). *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs* (NeurIPS 2024, `arXiv:2404.00456`); Liu, Z., et al. (2025). *SpinQuant* (ICLR 2025, `arXiv:2405.16406`); Liu, Z., et al. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache* (ICML 2024, `arXiv:2402.02750`).
17. Ye, Z., et al. (2023). *CoMoSpeech* (`arXiv:2305.06908`); Guo, Y., et al. (2023). *VoiceFlow* (`arXiv:2309.05027`); Ye, Z., et al. (2024). *FlashSpeech* (`arXiv:2404.14700`).
18. Frans, K., Hafner, D., Levine, S., & Abbeel, P. (2024). *One Step Diffusion via Shortcut Models*. ICLR 2025, `arXiv:2410.12557`.
19. Geng, Z., Deng, M., Bai, X., Kolter, J. Z., & He, K. (2025). *Mean Flows for One-Step Generative Modeling* (MeanFlow). `arXiv:2505.13447`.
20. Boffi, N. M., Albergo, M. S., & Vanden-Eijnden, E. (2025). *How to build a consistency model: Learning flow maps via self-distillation* (LSD). NeurIPS 2025, `arXiv:2505.18825`.
21. Rouard, S., Zeghidour, N., & Défossez, A. (Kyutai, 2025). *Continuous Audio Language Models (CALM) & Pocket-TTS*. ICLR 2026, `arXiv:2509.06926`.
22. Zhu, H., et al. (Xiaomi / k2-fsa, 2025). *ZipVoice: Fast and High-Quality Zero-Shot Text-to-Speech with Flow Matching*. `arXiv:2506.13053`.
23. Wang, W., et al. (2025). *IntMeanFlow* (`arXiv:2510.07979`); Lian, S., et al. (2026). *dots.tts* (`arXiv:2606.07080`); Dai, Z., et al. (2026). *One-Step Token-to-Waveform Generation with MeanFlow in Latent Space* (`arXiv:2606.18072`).
24. Park, K., Li, Y., Qiu, L., et al. (2026). *Audio Token Attention Is Predictable Before the Language Model Runs* (Triage). `arXiv:2609.38878`.
25. Sajid, S., Vettoruzzo, A., & Vanschoren, J. (2026). *AudioTETRIS* (`arXiv:2610.13600`); Farag, M. & Yang, B. (2026). *AudioScorer* (`arXiv:2610.26258`); Lee, K., et al. (2026). *A-PACK* (`arXiv:2608.08794`).
26. Huang, H.-Y., Chiang, C.-H., & Lee, H.-y. (2026). *SPAR-K: Scheduled Periodic Alternating Early Exit for Spoken Language Models* (`arXiv:2603.09215`); Wang, Y., et al. (2026). *AudioKV* (`arXiv:2604.06694`).
27. Yanuka, M., et al. (Apple & Tel Aviv Univ., 2025/2026). *Principled Coarse-Grained Acceptance for Speculative Decoding in Speech* (ICASSP 2026, `arXiv:2511.13732`); Bian, Y., et al. (2026). *Speculative Listening* (`arXiv:2611.06982`); Zhang, S., et al. (2026). *EAGLE-ASR* (`arXiv:2610.13506`).
28. Google DeepMind (2025–2026). *Gemma 3n*, *Gemma 4 Technical Report* (`arXiv:2607.02770`, Apache-2.0) & *LiteRT-LM / LiteRT-LM.js*.
29. OpenBMB Team (2026). *MiniCPM-o 4.5 & llama.cpp-omni On-Device Full-Duplex Runtime* (`github.com/OpenBMB/MiniCPM-o`).
30. Yin, T., et al. (2024). *DMD2* (`arXiv:2405.14867`); Li, Y. A., et al. (2024/2025). *DMOSpeech* (`arXiv:2410.11097`) & *DMOSpeech 2* (`arXiv:2507.14988`).
31. 2026-12 端侧推理与超轻量模型参考（截至 `2026-12-25`）：NVIDIA *TensorRT-Edge-LLM*；MediaTek *NeuroPilot*；Qualcomm *QHexRT / VoiceAI-HexKL*；`ggml-org/whisper.cpp` v1.8.3；`k2-fsa/sherpa-onnx` v2.0.x；PyTorch *ExecuTorch* Audio；Stellon Labs *KittenTTS 2*；Gradium *Phonon*（15 语，`11.5 MB` 端侧总包）。
