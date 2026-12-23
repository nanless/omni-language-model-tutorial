# 第 14 章 · 流式推理引擎、少步蒸馏、异构量化与端侧部署

🌐 **简体中文** ｜ [English](../chapters_en/14_streaming-serving-edge.md)

一台标称近千 TFLOPS 算力的 H100 显卡，运行一个 70 亿参数的全模态语音模型，在单路实时对话中往往只用到不到百分之一的矩阵计算单元；而一旦并发路数抬高，显存带宽与声码器排队抖动会迅速把首包音频延迟推过两百毫秒的人类交互红线。反过来，如果把同一个模型直接搬到笔记本或手机上，粗暴套用全模型 4-bit 量化虽然省下了显存，却会让合成人声瞬间出现刺耳的金属滋滋声，甚至在文本指标看似毫无波动的情况下悄然抹杀情感识别能力。

第 1～13 章（连同第 0 章数学基石共十四章）已经完整打通了表征、主干、核心任务、全双工对话与 Voice Agent 工程、数据预训练以及微调与强化学习。本章进入第四部分收官的系统落地攻坚篇——**流式推理引擎、少步蒸馏、异构量化与端侧部署**，系统回答五个决定线上吞吐、延迟与端侧可用性的底层工程问题：流式音频解码为何受制于 HBM 带宽墙而非算力墙、生产级解耦引擎与单卡 SM 空间切分如何压住尾延迟、为何全模态模型必须服从“三子系统异构量化铁律”、少步流匹配蒸馏与长音频动态剪枝如何成倍削减计算，以及端侧全模态运行时如何借滑窗 KV 与 RoPE 后缀平移在 12 GiB 内存内实现持续实时交互。

> **前置门槛与双轨阅读指引**：本章跨越 **关卡 1B + 2b + 3（Gate 1B+2b+3）**，默认读者已掌握第 0 章的 PCM 量化信噪比、KV 缓存字节算术与 1D RoPE，以及[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2) 的 OT-CFM 直线流基础，并了解第 3～4 章的神经编解码器与 Thinker–Talker 双系统架构。正文采用双轨编排：**核心主干**涵盖 §14.1～§14.3 与 §14.5～§14.6，首遍阅读可跳过标有 `[★★ 进阶选读]` 的 §14.4 少步流匹配蒸馏与长音频动态计算以及 §14.3.1 末的二阶 Hessian 量化灵敏度。本章三个纯 NumPy 零 GPU 算法核位于 [`kv_cache_vram.py`](../codes/chapters/ch13/core/kv_cache_vram.py)、[`hetero_quantization.py`](../codes/chapters/ch13/core/hetero_quantization.py) 与 [`consistency_pruning_toy.py`](../codes/chapters/ch13/core/consistency_pruning_toy.py)，18 道练习入口为 [`chapter13_experiments.py`](../codes/chapters/ch13/chapter13_experiments.py)。
>
> **🧪 配套交互实验室（强烈推荐边读边试）**：本章与全书专属的浏览器零安装实验室 [**Lab 6：异构量化声码器试听与显存并发计算器**](../assets/readme/lab/lab06_quantization_vram_spatial.html)。在面板 A 切换模型与各子系统精度，读取显存占用和估算并发路数。并发是计算结果。请调低音量，再试听声码器 INT4 的反例。

> **初学者四格直觉速览卡（读本章前先建立四把标尺，完整评测规范见第 15 章）**
>
> - **① 速度标尺（`RTF` 与 `TTFA`）**：流式实时率 $\mathrm{RTF} = T_{\mathrm{comp}} / D_{\mathrm{hop}}\ (\downarrow)$ 按**新增音频帧移** $D_{\mathrm{hop}}$ 核算，倒数为 $\mathrm{RTFx} = 1/\mathrm{RTF}\ (\uparrow)$。首包音频延迟 $\mathrm{TTFA}\ (\downarrow)$ 只计到第一帧可播放 PCM 抵达，而非服务端提前冲刷 44 字节 WAV 文件头的虚假 $\mathrm{TTFB}$。
> - **② 稳定性标尺（`ICL`、`Jitter` 与 `Goodput`）**：平均 $\mathrm{RTF} < 1$ 不等于零卡顿。必须同时看相邻块间隔 $\mathrm{ICL}_i\ (\downarrow)$、块间抖动 $\mathrm{Jitter}\ (\downarrow)$，以及在 $\mathrm{TTFA}$ 上限与零卡顿约束下扛住的请求速率 $\mathrm{Goodput}_{\mathrm{SLO}}\ (\uparrow)$。
> - **③ 内存标尺（`N7` 单位约定）**：显存、内存与 KV 缓存统一采用二进制 `MiB`（$2^{20}\ \mathrm{B}$）与 `GiB`（$2^{30}\ \mathrm{B}$）；音频码率与网络带宽采用十进制 `bps/kbps` 与 `MB/s`。
> - **④ 听感标尺（评测红线 #4）**：量化或少步蒸馏上线前，不能只看转写 WER 或译文 chrF，必须加测副语言情感、高频擦音保真度与规模不变信噪失真比 $\mathrm{SI\text{-}SDR}\ (\uparrow)$。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| Prefill/Decode Roofline 拐点、双流 KV 显存与音频分块欠载边界（[§14.1](#sec-14-1)） | 式 (14-1) ～ 式 (14-6) | 图 59 | [`E14-01`](#e14-01) ～ [`E14-04`](#e14-04) |
| 生产级全模态解耦 Serving 与 GPU SM 空间切分消除队头阻塞（[§14.2](#sec-14-2)） | 式 (14-7) ～ 式 (14-8) | 图 125、图 60 | [`E14-05`](#e14-05)、[`E14-06`](#e14-06) |
| 三子系统异构混合精度量化、量化词义盲点与声码器位宽悬崖（[§14.3](#sec-14-3)） | 式 (14-9) ～ 式 (14-13) | 图 126、图 61 | [`E14-07`](#e14-07) ～ [`E14-11`](#e14-11) |
| 少步流匹配蒸馏（MeanFlow）与端侧滑窗 KV 淘汰/RoPE 平移（[§14.4–§14.5](#sec-14-4)） | 式 (14-14) ～ 式 (14-23) | 图 62、图 63、图 127、图 64 | [`E14-12`](#e14-12) ～ [`E14-18`](#e14-18) |

---

<a name="sec-14-1"></a>

## 14.1 流式推理硬件物理：Prefill/Decode Roofline、双流 KV 缓存与解耦显存账本

与纯文本大语言模型“一次 Prefill、再逐词自回归”的单阶段循环不同，全模态语音模型构成一张**多速率有状态流式计算图**。连续声波以 16～24 kHz 涌入因果编码器，在 12.5～50 Hz 下与视频和文本 token 汇聚到 Thinker 推理主干，再经 Talker 声学主干与因果或流匹配声码器逐块还原为 24 kHz 波形。

要为这套流水线做好容量规划，第一步是厘清硬件 Roofline 与显存账本的硬物理边界。

<a name="sec-14-1-1"></a>

### 14.1.1 物理与信息论直觉：为何流式音频解码卡死在 HBM 带宽墙

把一块现代数据中心 GPU 想象成一座配备百名顶级大厨的巨型厨房：矩阵计算单元（Tensor Core）相当于大厨挥刀切菜的速度，而高带宽显存（HBM3）相当于从冷库往灶台运送食材的唯一走廊。一次全模态对话分成截然不同的两道工序。

在 **Prefill** 阶段，系统把用户刚说完的几秒音频、几帧视频与长系统提示打包送进模型，一次性算完上千个 token。食材搬进厨房一次，就能连做上千道菜，大厨火力全开，瓶颈在于算力本身。

到了**流式解码（Decode）**阶段，模型每 40～80 ms 必须吐出下一个文本或声学 token，才能赶上扬声器的实时播放节拍。每生成一个 token，显卡都要把几十亿个权重参数从 HBM 走廊完整搬运一遍，却只拿它乘以一个孤零零的向量。大厨们几乎全程站在灶台边空等食材送达，此时即使换上算力翻倍的新卡，若显存带宽没有同步拓宽，单路音频生成速度也纹丝不动。

<a name="sec-14-1-2"></a>

### 14.1.2 Roofline 算术强度与 H100 并发路数天花板

下面从带宽瓶颈直觉与两级微型手算出发，定量推导线性投影层在 Prefill 与 Decode 阶段的算术强度，并由此给出单卡 H100 的实时流式并发路数上限。

**算术强度（Arithmetic Intensity）** $I$ 的定义非常直白：**每从显存搬运 1 字节数据，能顺手完成多少次浮点运算**，即总浮点运算量除以总显存读写字节数，单位为 $\mathrm{FLOP/B}$。先看一块 H100 SXM GPU 的公开硬件参数：FP16/BF16 稠密矩阵峰值算力 $P_{\max} = 989\ \mathrm{TFLOPS}$，HBM3 峰值带宽 $B_{\mathrm{HBM}} = 3.35\ \mathrm{TB/s}$。两者的比值称为硬件**拐点（Ridge Point）** $I^*$：

$$I_{\mathrm{FP16}}^* = \frac{989 \times 10^{12}\ \mathrm{FLOP/s}}{3.35 \times 10^{12}\ \mathrm{B/s}} \approx \mathbf{295.22\ \mathrm{FLOP/B}}$$

如果改用 FP8 矩阵乘（峰值算力翻倍至 $1979\ \mathrm{TFLOPS}$，带宽仍为 $3.35\ \mathrm{TB/s}$），硬件拐点进一步抬升至 $I_{\mathrm{FP8}}^* \approx \mathbf{590.75\ \mathrm{FLOP/B}}$。这意味着每个从 HBM 搬出来的字节至少要支撑约 295 次 FP16 运算，Tensor Core 才不会被饿死。

**先用 $4 \times 4$ 微型线性层心算找感觉**：设 FP16 权重矩阵有 $4 \times 4 = 16$ 个数（占 $32\ \mathrm{B}$），每次前向做乘加 $2 M \times 4 \times 4 = 32M\ \mathrm{FLOP}$，读写输入输出激活共 $2 M \times (4+4) = 16M\ \mathrm{B}$。

当单路解码 $M=1$ 时，算 $32\ \mathrm{FLOP}$ 却要搬 $32 + 16 = 48\ \mathrm{B}$，强度仅 $I = 32/48 = \mathbf{0.67\ \mathrm{FLOP/B}}$；一旦凑齐 $M=32$ 路并发，权重仍只搬 1 次，总运算达 $1024\ \mathrm{FLOP}$、总搬运 $544\ \mathrm{B}$，强度升至 $I \approx \mathbf{1.88\ \mathrm{FLOP/B}}$。

再放大到真实 Transformer 的 $d_{\mathrm{in}} = d_{\mathrm{out}} = 4096$ FP16 线性层（每元素 $b_w = b_a = 2\ \mathrm{B}$）：

1. **单路解码（$M = B \cdot S_{\mathrm{step}} = 1$）**：乘加浮点运算量为 $2 \times 1 \times 4096^2 = 33{,}554{,}432\ \mathrm{FLOP}$；需要读取权重 $2 \times 4096^2 = 33{,}554{,}432\ \mathrm{B}$ 与读写激活 $2 \times 1 \times 8192 = 16{,}384\ \mathrm{B}$。二者相除得 $I = 2048 / 2049 \approx \mathbf{0.9995\ \mathrm{FLOP/B}}$，计算单元利用率仅有 $0.9995 / 295.22 \approx \mathbf{0.339\%}$。
2. **批量并发解码（$B = 32,\ S_{\mathrm{step}} = 1 \Rightarrow M = 32$）**：权重只需搬运一次，由 32 路会话摊销。代入分数并把分子分母同除以 $2 \times 4096^2$，过程一目了然：
   $$I(32) = \frac{2 \times 32 \times 4096^2}{2 \times 4096^2 + 2 \times 32 \times 8192} = \frac{32}{1 + 64/4096} = \frac{32}{1.015625} \approx \mathbf{31.508\ \mathrm{FLOP/B}}$$
   此时算术强度比单路推升约 $31.5\times$，但依然远低于 $295.22\ \mathrm{FLOP/B}$，仍处于显存带宽受限区（Tensor Core 利用率仅 $10.67\%$）。
3. **长音频 Prefill（$B = 1,\ S_{\mathrm{step}} = 2048 \Rightarrow M = 2048$）**：运算量增至 $2 \times 2048 \times 4096^2$，总搬运字节为 $2 \times 4096^2 + 2 \times 2048 \times 8192 = 4 \times 4096^2$，算术强度跃升至 $\mathbf{1024.0\ \mathrm{FLOP/B}} > 295.22\ \mathrm{FLOP/B}$，达到 **100%** 算力受限区。


给定硬件峰值算力 $P_{\max}$（$\mathrm{FLOP/s}$）与显存有效带宽 $B_{\mathrm{HBM}}$（$\mathrm{B/s}$），经典 Roofline 模型给出任意核函数在算术强度 $I$ 下的可达算力上界：

$$I^* = \frac{P_{\max}}{B_{\mathrm{HBM}}}, \qquad P_{\mathrm{att}}(I) = \min\!\left(P_{\max},\; I \cdot B_{\mathrm{HBM}}\right) \tag{14-1}$$

设并发路数为 $B$、单步处理 token 数为 $S_{\mathrm{step}}$，记总步长 $M = B \cdot S_{\mathrm{step}}$。对线性投影 $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$，输入矩阵维度为 $M \times d_{\mathrm{in}}$，权重矩阵维度为 $d_{\mathrm{out}} \times d_{\mathrm{in}}$。

一次矩阵乘包含 $M d_{\mathrm{in}} d_{\mathrm{out}}$ 次乘法与同样多次加法，总浮点运算量为 $F = 2 M d_{\mathrm{in}} d_{\mathrm{out}}$。内存流量由权重读取与输入/输出激活读写相加构成，由此写出精确算术强度：

$$I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{2 M d_{\mathrm{in}} d_{\mathrm{out}}}{b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a M (d_{\mathrm{in}} + d_{\mathrm{out}})} = \frac{2}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{out}}} + \dfrac{1}{d_{\mathrm{in}}}\right)} \tag{14-2}$$

**退化极限自检**：第一，当 $M \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$（典型流式解码小批量区），分母第一项占主导，$I \approx 2M / b_w$。把权重从 FP16 压到 FP8 或 INT4，算术强度立刻成倍提升，单步解码时延近似减半。

第二，当 $M \to \infty$（长序列 Prefill 或超大批量），$b_w / M \to 0$，算术强度收敛到仅由隐藏维度决定的渐近上界 $I_\infty = \frac{2 d_{\mathrm{in}} d_{\mathrm{out}}}{b_a(d_{\mathrm{in}} + d_{\mathrm{out}})}$（方阵时化简为 $d/b_a$）。

令式 `(14-2)` 等于硬件拐点 $I^*$，对方阵 $d_{\mathrm{in}}=d_{\mathrm{out}}=d$ 可解出跨入算力区的临界批步长 $M^* = \frac{b_w I^*}{2(1 - b_a I^*/d)}$。对 H100 FP16（$d=4096, b_w=b_a=2$），精确解为 $M^* = I^*/(1 - 2I^*/d) \approx \mathbf{345}$（小批量近似 $b_w I^*/2 \approx 295$）。

改用全 FP8（$b_w = b_a = 1$）时，$b_w$ 与 $b_a$ 同时减半且 $I^*$ 翻倍，精确临界值 $M^*$ 仍稳定在约 **`345`** 附近（小批量近似仍为约 `295`），而显存带宽受限区的单步延迟直接减半。

将上述带宽模型拓展到多路并发实时语音服务。设每步活跃参数量为 $P_{\mathrm{act}}$、权重字节宽为 $b_w$，总活跃权重字节 $W_{\mathrm{bytes}} = P_{\mathrm{act}} b_w$；每路上下文长度为 $S$，单 token 全层 KV 占 $K_{\mathrm{tok}}$ 字节。

在 $C$ 路并发同步解码下，每帧音频（帧率 $f_r$，帧移 $D_{\mathrm{hop}} = 1/f_r$）读取权重一次、各路 KV 共 $C \cdot S \cdot K_{\mathrm{tok}}$ 字节。记带宽有效利用率为 $\eta_{\mathrm{bw}} \in (0, 1]$（实测多在 $0.70\sim 0.80$），单步耗时与实时并发上限满足：

$$t_{\mathrm{step}}(C) = \frac{W_{\mathrm{bytes}} + C \cdot S \cdot K_{\mathrm{tok}}}{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}} \le \frac{1}{f_r} \quad\Longrightarrow\quad C_{\max} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{14-3}$$

式 `(14-3)` 的分子清晰揭示了在线语音服务的**三重杠杆**：降低编解码器帧率 $f_r$（从 $50\ \mathrm{Hz}$ 压到 $12.5\ \mathrm{Hz}$ 让单帧可用搬运预算扩大 4 倍）、压缩活跃权重 $W_{\mathrm{bytes}}$（如 MoE 稀疏激活或 FP8 量化），以及借助 GQA 与 FP8 KV 压低 $K_{\mathrm{tok}}$。

**退化极限自检**：当活跃权重本身达到或超过单帧搬运预算 $W_{\mathrm{bytes}} \ge \eta_{\mathrm{bw}} B_{\mathrm{HBM}}/f_r$ 时，式 `(14-3)` 截断后给出 $C_{\max}=0$——例如 70B FP16 模型（$140\ \mathrm{GB}$）在 $50\ \mathrm{Hz}$ 下远超 H100 的 $50.25\ \mathrm{GB}$ 单帧预算，即便单路 $C=1$ 也会欠载卡顿。

**带宽上限 vs. 显存容量双账本核算（`E14-02`）**：以 32 层、8 个 KV 头、头维 128 的主干为例，单 token KV 在 FP16 下占 $128\ \mathrm{KiB}$、FP8 下占 $64\ \mathrm{KiB}$。在单卡 80 GiB H100（$\eta_{\mathrm{bw}}=0.75$，有效带宽 $2512.5\ \mathrm{GB/s}$）上测算 10 分钟音频会话（$12.5\ \mathrm{Hz}$ 含 $7500$ 音频 token，连同提示取 $S=8192$）：

| 部署方案（10 分钟会话，单卡 H100 80 GiB） | 活跃权重 $W_{\mathrm{bytes}}$ | 单帧带宽预算 $\eta_{\mathrm{bw}} B_{\mathrm{HBM}}/f_r$ | 单路 KV 占用 | 带宽上限 $C_{\max}^{\mathrm{BW}}$ | 80 GiB 容量估算 $C_{\max}^{\mathrm{VRAM}}$ | 实际受限因素 $\min(\mathrm{BW},\mathrm{VRAM})$ |
|---|---|---|---|---:|---:|---|
| **7.6B 稠密 FP16 · 12.5 Hz**（8K） | $14.2\ \mathrm{GiB}$（$15.2\ \mathrm{GB}$） | $201.0\ \mathrm{GB}$（$187.2\ \mathrm{GiB}$） | $1.00\ \mathrm{GiB}$ | **173 路** | **~61 路** | 先撞 **VRAM 容量墙** |
| **3.3B 激活 MoE FP8 · 12.5 Hz**（8K） | $3.07\ \mathrm{GiB}$（$3.3\ \mathrm{GB}$）活跃 | $201.0\ \mathrm{GB}$（$187.2\ \mathrm{GiB}$） | $0.50\ \mathrm{GiB}$ | **368 路** | **~96 路** | 先撞 **VRAM 容量墙** |
| **7.6B 稠密 FP16 · 50 Hz 双轨**（60K） | $14.2\ \mathrm{GiB}$（$15.2\ \mathrm{GB}$） | $50.25\ \mathrm{GB}$（$46.8\ \mathrm{GiB}$） | $7.32\ \mathrm{GiB}$ | **4 路** | **~8 路** | 先撞 **HBM 带宽墙** |

这张双账本表点破了初学者极易误读的“368 路并发”数字：式 `(14-3)` 算出的 `173` 与 `368` 路只是纯带宽天花板（分别对应单路耗时 `6.477 ms` 与 `1.527 ms`），由单步活跃权重 $P_{\mathrm{act}} b_w$ 决定。显存容量账本则受常驻总权重 $P_{\mathrm{tot}} b_w$ 约束：第 2 行 MoE 每步仅搬运 `3.07 GiB` 活跃参数，但 30B FP8 全部专家常驻显存约占 `27.9 GiB`，扣去约 4 GiB 运行余量后 $C_{\max}^{\mathrm{VRAM}} = \lfloor(80 - 27.9 - 4)/0.50\rfloor = \mathbf{96}$ 路，会先被 KV 显存容量卡住。

而退回 $50\ \mathrm{Hz}$ 双轨长音频时，带宽上限断崖式跌至仅 **4 路**，直观说明第 3 章的 $12.5\ \mathrm{Hz}$ 甚至 $6.25\ \mathrm{Hz}$ 低帧率编解码器是全模态规模化商用的生死线。


![图59 全模态流式推理 Prefill 与 Decode 阶段 Roofline 算术强度及 HBM 带宽并发上限](../figures/fig59_ch12_prefill_decode_roofline.png)

按“左图看单层瓶颈 → 右图看并发墙 → 核对显存上限”三步读 **图 59**：

1. **先看左图 `(a)` 的两段折线**：以 FP16 拐点 $I^* = 295$ 为界，左侧淡红底斜坡是 HBM 带宽墙区，右侧淡绿底平台是 Tensor Core 算力顶区，FP16 顶 $989\ \mathrm{TFLOP/s}$、FP8 虚线顶 $1979\ \mathrm{TFLOP/s}$。红点 **$B=1$ FP16 解码** 与褐点 **$B=1$ FP8 解码** 均深陷左下角内存墙；紫点 **连续批处理 $B=32$** 借批处理摊销权重搬运把吞吐推高近三十倍，却仍未越过 $I^*=295$；唯有蓝点 `长音频 Prefill` 跨入右侧算力饱和区。
2. **再看右图 `(b)` 的三条并发曲线**：随着单路会话时长从 1 分钟增至 15 分钟，各路 KV 线性膨胀，带宽允许的最大并发路数持续走低。在 10 分钟刻度处，绿实线 `MoE 3.3B 激活 + 12.5 Hz FP8` 带宽上限达 **368 路**，蓝虚线 `稠密 7.6B + 12.5 Hz FP16` 为 **173 路**，而红实线 `50 Hz 双轨 FP16` 因帧移缩至 20 ms 且上下文膨胀至 60K，带宽上限坠至 **4 路**（且因整数路数向下取整呈阶梯状下降）。
3. **最关键的工程转折**：不要把右图 `(b)` 的 368 路误当成单卡 80 GiB H100 的实际承载上限——上线规划必须像上表那样同时取 $\min(C_{\max}^{\mathrm{BW}},\, C_{\max}^{\mathrm{VRAM}})$。

> **本节失效边界**：式 `(14-3)` 假设核函数启动与宿主调度开销可忽略，且仅给出带宽天花板；当模型部署未启用 CUDA Graph 时，小批量 Python 调度延迟会提前截断吞吐，而长上下文并发往往会先撞上显存容量上限 $M_{\mathrm{VRAM}}$ 再撞上带宽上限，工程容量规划必须同时核算 $\min(C_{\max}^{\mathrm{BW}},\, C_{\max}^{\mathrm{VRAM}})$。

<a name="sec-14-1-3"></a>

### 14.1.3 双流 Thinker–Talker GQA KV 缓存与音频上下文显存总账

真实的全模态推理系统（如 Qwen2.5-Omni `arXiv:2503.20215`、Qwen3-Omni 与 MiniCPM-o 4.5）并非只维护一套 KV 缓存，而是同时驻留四类异构状态：因果音频编码器的卷积环形缓冲与局部窗口缓存、Thinker 多模态主干的全局 KV 缓存、Talker 声学自回归主干的 KV 缓存，以及流式声码器的潜空间滑窗工作区。

| 缓存与状态组件 | 承载内容 | 随通话时长增长规律 | 生产 Serving 关键含义 |
|---|---|---|---|
| **音频编码器状态** | 因果 Conv1D 尾缓冲 $(K-1)d$ + 块状窗口 KV（如 AuT / Mimi） | $O(1)$ 常数或有界滑窗 | 须按 WebSocket / WebRTC 会话跨轮持久化 |
| **Thinker KV 缓存** | 文本 + 音频 + 视频交错序列的多层多头键值张量 | $O(B \cdot S_{\mathrm{think}})$ 线性增长 | 最大显存消耗项；长对话需 GQA、PagedAttention 与滑窗驱逐 |
| **Talker KV 缓存** | 声学码本自回归主干（12.5～50 Hz）键值张量 | $O(B \cdot S_{\mathrm{talk}})$ 线性增长 | 隐藏维较小但每 20～80 ms 高频步进；极度依赖 CUDA Graph |
| **深度 / MTP 状态** | 单帧内 $Q$ 层残差码本预测微步状态（DepFormer / MTP） | $O(Q)$ 逐帧重置 | 显存极小，位于每帧最内层延迟关键路径 |

如果对话长达 30～60 分钟，如何从架构根源打破上述 $O(B \cdot S_{\mathrm{think}})$ 的线性 KV 显存墙？这里与 [第 6 章 §6.4.3 式 (6-30) 及图 152](06_multistream-omni-architectures.md#sec-6-4-3) 形成闭环：对 32 层、8 KV 头、$d_k=128$ 的 FP16 主干，单 token 占 $128\ \mathrm{KiB}$，60 分钟 12.5 Hz 语音（45,000 token）全 GQA 需 $128\ \mathrm{KiB} \times 45{,}000 = \mathbf{5.493\ \mathrm{GiB}}$。

改用 **3:1 混合注意力骨干**后，仅留 8 层标准 GQA（$5.493 / 4 = \mathbf{1.373\ \mathrm{GiB}}$），其余 24 层改为固定 $O(d_k d_v)$ 尺寸的 Gated DeltaNet 状态矩阵（合计仅约 $0.01\text{–}0.02\ \mathrm{GiB}$），总状态压至约 **`1.38 GiB`**（**-75%**），使长对话 $C_{\max}^{\mathrm{VRAM}}$ 翻 4 倍。其失效边界在于：逐字长程回溯仍依赖 1/4 GQA 层并按 1/4 斜率线性增长，且循环 DeltaNet 状态无法像 §14.5.1 滑窗 KV 那样原地驱逐前缀，须借助状态检查点才能回滚。

按照全局符号 `N4`（双系统上标 $^{\mathrm{think}}, ^{\mathrm{talk}}$）与 `N7`（严格二进制 `MiB`/`GiB`），服务 $B$ 路并发会话的总显存需求可精确展开为六项之和：

$$\begin{aligned}
M_{\mathrm{total}} &= M_{\mathrm{weights}} + M_{\mathrm{KV}}^{\mathrm{think}} + M_{\mathrm{KV}}^{\mathrm{talk}} + M_{\mathrm{enc}} + M_{\mathrm{voc}} + M_{\mathrm{ovh}}, \\
M_{\mathrm{weights}} &= P_{\mathrm{think}} b_{\mathrm{think}} + P_{\mathrm{talk}} b_{\mathrm{talk}} + P_{\mathrm{enc}} b_{\mathrm{enc}} + P_{\mathrm{voc}} b_{\mathrm{voc}}, \\
M_{\mathrm{KV}}^{(\cdot)} &= 2\, L_{\mathrm{lyr}}^{(\cdot)}\, B\, n_{\mathrm{kv}}^{(\cdot)}\, d_k^{(\cdot)}\, S^{(\cdot)}\, b_{\mathrm{kv}}
\end{aligned} \tag{14-4}$$

其中 $b_{(\cdot)} \in \{0.5\ (\mathrm{INT4}),\, 0.56\ (\mathrm{Q4\_K\_M}),\, 1.0\ (\mathrm{FP8/INT8}),\, 2.0\ (\mathrm{FP16/BF16})\}$ 为单参数字节数。

**纸笔复算案例：9B 端侧全模态模型部署账本（对应 `E14-03`）**。以类似 MiniCPM-o 4.5 的 9B 全模态架构为例，在单路 $B=1$、Thinker 保留 $S^{\mathrm{think}}=8192$ token、Talker 保留 $S^{\mathrm{talk}}=2048$ token、FP16 KV（$b_{\mathrm{kv}}=2$）下逐项核算：

1. **异构权重**：8B Thinker 采用 `Q4_K_M`（$0.56\ \mathrm{B/param}$）占 $4.172\ \mathrm{GiB}$（十进制 $4.48\ \mathrm{GB}$），0.35B Talker、0.45B 编码器与 0.20B 声码器保持 FP16（$2.0\ \mathrm{B/param}$）共占 $1.863\ \mathrm{GiB}$（十进制 $2.00\ \mathrm{GB}$），总权重 $6.48 \times 10^9\ \mathrm{B} = \mathbf{6.035\ \mathrm{GiB}}$。注意声码器权重（$0.373\ \mathrm{GiB}$）仅占全部权重的 **6.17%**，这为 §14.3 保护声码器精度埋下最直接的经济依据。
2. **Thinker GQA KV 缓存**（36 层、8 个 KV 头、$d_k=128$）：$2 \times 36 \times 1 \times 8 \times 128 \times 8192 \times 2 = 1{,}207{,}959{,}552\ \mathrm{B} = \mathbf{1152.0\ \mathrm{MiB}}$（与第 0 章 KV 缓存显存公式误差严格为 $0.0$）。
3. **Talker KV 缓存**（20 层、4 个 KV 头、$d_k=64$）：$2 \times 20 \times 1 \times 4 \times 64 \times 2048 \times 2 = 41{,}943{,}040\ \mathrm{B} = \mathbf{40.0\ \mathrm{MiB}}$。
4. **编码激活 + 声码器工作区 + 运行时上下文开销**：$512 + 512 + 1536 = 2560\ \mathrm{MiB} = \mathbf{2.500\ \mathrm{GiB}}$。
5. **总运行显存**：$6.035 + 1.125 + 0.039 + 2.500 = \mathbf{9.699\ \mathrm{GiB}}$。这与社区在 12 GiB 消费级显卡和 16 GiB 统一内存 Mac 上实测 9～11 GiB 运行门槛完全吻合。

至于音频自身的“上下文税”，实验 `E14-03` 同时核算了 10 分钟通话的 token 增速：在 $12.5\ \mathrm{Hz}$ 单工下新增 **7,500** 音频 token，双工同时缓存听/说两轨即翻倍至 **15,000** token；若退回到 $50\ \mathrm{Hz}$ 编解码器，单工 10 分钟便暴涨至 **30,000** token。

> **🧪 动手打开 Lab 6 验算显存账本**：可在 [**Lab 6 面板 A**](../assets/readme/lab/lab06_quantization_vram_spatial.html) 切换各子系统精度，对照核验上述 `9.699 GiB` 账本。

<a name="sec-14-1-4"></a>

### 14.1.4 实时率、首包音频陷阱与编解码器层面的投机解码加速

在线上评测流式系统时，三项指标最容易被混淆或粉饰。设第 $i$ 个声学块的计算耗时为 $T_{\mathrm{comp}, i}$，新推进的音频帧移时长为 $D_{\mathrm{hop}}$，客户端到达时刻为 $t_{\mathrm{arr}, i}$，首帧可播放 PCM 抵达时刻为 $\mathrm{TTFA}$：

$$\begin{aligned}
\mathrm{RTF} &= \frac{\overline{T}_{\mathrm{comp}}}{D_{\mathrm{hop}}}, \qquad \mathrm{RTFx} = \frac{1}{\mathrm{RTF}}, \qquad \mathrm{ICL}_i = t_{\mathrm{arr}, i} - t_{\mathrm{arr}, i-1}, \\
\mathrm{Jitter}_{\mathrm{MAD}} &= \frac{1}{N - 1}\sum_{i=2}^{N}\bigl|\mathrm{ICL}_i - \overline{\mathrm{ICL}}\bigr|, \qquad
\mathrm{Goodput}_{\mathrm{SLO}} = \frac{\#\{\mathrm{TTFA} \le T_{\mathrm{SLO}} \;\land\; \mathrm{stalls} = 0\}}{T_{\mathrm{window}}}
\end{aligned} \tag{14-5}$$

为何必须按新增帧移 $D_{\mathrm{hop}}$ 而非总感受野窗长 $D_{\mathrm{win}}$ 归一化？每经过 $D_{\mathrm{hop}}$ 墙钟时间就有 1 个新块到达并触发一次覆盖 $D_{\mathrm{win}}$ 窗口的前向计算，因此每秒音频实际消耗 $T_{\mathrm{comp}}/D_{\mathrm{hop}}$ 秒算时，与 $D_{\mathrm{win}}$ 无关。

由排队稳态条件 $\lambda < \mu$ 须有 $T_{\mathrm{comp}} < D_{\mathrm{hop}}$；若误除以 $D_{\mathrm{win}}$ 会把真实负载低报 $D_{\mathrm{win}}/D_{\mathrm{hop}}$ 倍（详参 [第 15 章评测红线 3](15_evaluation-benchmarks-selection.md#sec-15-2-2)）。

实验 `E14-04` 暴露了两个高频工程假象：

1. **TTFB 44 字节文件头幻觉**：流式 HTTP 接口在收到请求后 `14.0 ms` 立即冲刷出 44 字节 RIFF/WAV 文件头，监控面板上的 $\mathrm{TTFB}$ 看似极其亮眼；但首段可听 PCM 直到 `218.0 ms` 才到达，真实 $\mathrm{TTFA}$ 隐藏着整整 **`204.0 ms`** 的无声黑洞。
2. **平均 $\mathrm{RTF} < 1$ 为何仍有 3 块连续迟到（按原播放时钟计）**：对 80 ms 帧移音频，设首块在 `218 ms` 到达并立即开播，后续每 80 ms 扬声器准时索取下一块，而 8 块计算耗时依次为 `[62, 68, 66, 146, 62, 60, 60, 60] ms`。虽然平均耗时 $73.0\ \mathrm{ms}$、$\mathrm{RTF} = \mathbf{0.9125} < 1$（$\mathrm{RTFx} = 1.096\times$），但第 4 块（索引 3）突发 `146 ms` 尖峰后，债务如何像滚雪球般波及后续两块，看下表便一目了然：

| 块号 $i$ | 本块计算耗时 | 实际到达时刻 $t_{\mathrm{arr}, i}$ | 扬声器播放死线（零缓冲） | 提前/迟到量 | 播放状态 |
|---:|---:|---:|---:|---:|---|
| 0 | 62 ms | `218 ms`（TTFA） | `218 ms` | `0 ms` | 准时开播 |
| 1 | 68 ms | `286 ms` | `298 ms` | `-12 ms`（富余） | 流畅 |
| 2 | 66 ms | `352 ms` | `378 ms` | `-26 ms`（富余） | 流畅 |
| **3** | **146 ms** | **`498 ms`** | `458 ms` | **`+40 ms`（迟到）** | **迟到块 1** |
| **4** | 62 ms | **`560 ms`** | `538 ms` | **`+22 ms`（迟到）** | **迟到块 2（还债 18 ms）** |
| **5** | 60 ms | **`620 ms`** | `618 ms` | **`+2 ms`（迟到）** | **迟到块 3（还债 20 ms）** |
| 6 | 60 ms | `680 ms` | `698 ms` | `-18 ms`（追回） | 恢复流畅 |
| 7 | 60 ms | `740 ms` | `778 ms` | `-38 ms`（追回） | 恢复流畅 |

对照原时钟，第 3～5 块分别迟到 40、22、2 ms。若播放器遇缺块就等待并把后续时限一起顺延，只暂停一次共 40 ms。预缓冲 40 ms 恰好消除迟到，示例取 45 ms，额外留出 5 ms，两种计数均为零。

除第 6 章的延迟模式、Depth Transformer 与多 token 预测（MTP）外，2025～2026 年的解码加速前沿延伸到了**编解码器级投机解码（Codec-Level Speculative Decoding）**。初学者常疑惑：“主模型一次性校验 $K+1$ 个候选 token，为何在耗时上只算 `1` 步而不是 `K+1` 步？”

答案正好回扣 §14.1.2 的 Roofline 模型：在 $B=1$ 带宽受限区（$I \approx 1 \ll 295$），把单步校验数从 $M=1$ 提到 $M=5$（$K=4$），权重依然只从 HBM 搬运一次，空转的 Tensor Core 顺手算完 5 个并行前向，耗时几乎与 1 步持平。这就是投机解码“借空闲算力换串行步数”的物理根源。

设轻量草稿模型连续猜测 $K$ 个 token，单步草稿成本为主模型单步的 $\gamma$ 倍（如 $\gamma = 0.12$），目标模型并行一次校验的几何逐词接受率为 $\alpha \in [0, 1)$，则单次校验期望接收 token 数与有效提速比为：

$$\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = \sum_{j=0}^{K}\alpha^j = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \qquad S_{\mathrm{spec}}(\alpha, K, \gamma) = \frac{\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr]}{1 + K\gamma} \tag{14-6}$$

在离散声学码本上，传统文本的**精确索引匹配**接受率极低（多在 $\alpha \approx 0.30\sim 0.40$），因为声学特征空间中往往有数十个相邻码字在人耳听感上毫无差别，草稿猜中近邻码字却被严格拒绝。

2025～2026 年的语音与音频投机解码沿**声学编解码器、全双工监听与语音识别**三条主线并行演进：

- **编解码器感知与检索起草**：Yanuka 等人（Apple 与特拉维夫大学，ICASSP 2026，`arXiv:2511.13732`）提出**原则性粗粒度接受（PCG）**与**声学相似群（ASG）**，按嵌入相似度将码字分到可重叠的群，再把每个码字的概率质量分配给所属各群，保证群级分布精确；Lee 等人（香港中文大学，ICASSP 2026）则提出面向自回归语音合成的**基于检索的投机解码**，直接从声学检索库抽取高频候选续写。在 `E14-04` 中（$K=4, \gamma=0.12$），假设精确匹配和 ASG 的接受率分别为 $\alpha=0.35$ 和 $\alpha=0.78$。按题设成本，精确匹配的预计加速比为 `1.034×`，ASG 每次验证期望输出 `3.23` 个 token，预计加速比为 **`2.185×`**。
- **全双工静音预起草——`Speculative Listening`（Bian 等人，CUHK-SZ / Amphion，`arXiv:2611.06982`）**：针对分块交错全双工语音模型在等待入站音频时 GPU 空转的痛点，作者在实测中揭示了**“静音假设”（Silence Hypothesis）**——在 **`95.3%`** 的分块中，入站音频不会改变目标输出，且发生分歧时 **`88%`** 立即出现在**首个输出 token**。模型据此在空闲监听窗口假设静音提前起草下一分块，并在跨块假设池中保留次优首词分支；真实音频抵达后执行无损精确校验（免重训、分布严格一致）。在 `TickTock-Bench` 八项任务上实现发言块 **`2.6–2.8×`**、工具调用块最高 **`23.4×`** 无损加速，平均解码延迟削减 **`-73%`**（降至 `74–241 ms`），最大实时滞后暴降 **`-94.4%`**。 这一比例统计用静音代替真实输入后目标输出仍一致的块。有声但输出相同的块计入一致分子，不计入静默块数。加速还取决于等待能否与起草重叠、校验开销与分块类型。
- **语音识别投机解码栈**：在 ASR 侧，**`EAGLE-ASR`**（`arXiv:2610.13506`）引入融合声学编码器特征与目标解码器隐状态的特征级 `Speech-Draft` 起草头，在 Whisper 与 Conformer AED 上的无损加速分别最高为 **`1.9×`** 和 **`2.4×`**；**`Whisper-Medusa`**（`arXiv:2409.15869`）通过多头并行起草减少解码步数；**`Distil-Whisper`**（`arXiv:2311.00430`）充当轻量标准草稿模型；**`SpecASR`**（`arXiv:2507.18181`）则面向 LLM-ASR 实施自适应起草长度调度。

---

<a name="sec-14-2"></a>

## 14.2 生产级全模态流式 Serving 引擎：阶段解耦与 GPU SM 空间切分

在实验室用 PyTorch 同步脚本跑通单句音频推理并不困难，但一旦放进多用户并发集群，Thinker、Talker 与声码器截然不同的硬件画像会立刻互相踩踏。2025～2026 年，生产级全模态推理引擎沿着**跨卡多阶段解耦**与**单卡内 SM 空间切分**两条路径实现了数量级突破。

<a name="sec-14-2-1"></a>

### 14.2.1 多阶段异构计算失配与三项通用 Serving 基石

把 Thinker、Talker、编码器与声码器塞进同一个同步循环会产生严重的资源失配：Thinker 解码受限于 HBM 带宽，而音频编码器与流匹配 DiT / 因果卷积声码器属于密集算力受限或卷积受限负载。如果不拆开执行流，一个长音频 Prefill 或声码器扩散循环就会把同卡所有在线对话的 Talker 首包挡在队尾，造成 p99 延迟雪崩。

现代语音与全模态 Serving 引擎在架构分化之前，首先共同夯实了三项系统级基石：

1. **语音提示与系统前缀缓存（Prefix Caching + PagedAttention）**：零样本声音克隆 TTS 与固定人设 Voice Agent 在每轮对话开头反复拼入相同的系统提示与参考音频特征。**PagedAttention** 好比操作系统的虚拟内存分页，把原本要求连续大块分配的 KV 缓存切成固定小页，彻底消除显存碎片；在此之上，前缀哈希（如 RadixAttention 与 `use_spk2info_cache`）把热点人设的 KV 页与说话人嵌入常驻显存，省去重复编码与 Prefill，在 CosyVoice Triton 单流基准上可将 P50 首块延迟由约 `220 ms` 压低至 `185 ms`。
2. **定步长 Talker 与声码器的 CUDA Graph 捕获**：小批量 Talker 每秒要触发数十次 20～36 层前向，相当于每不到 `1 ms` 就让 CPU 向 GPU 下发上百条零碎小指令。**CUDA Graph** 的作用就像把这上百条零碎口令预先录制为一份完整乐谱，推理时 CPU 只需挥一次指挥棒就能让 GPU 连续奏完，彻底消除了逐核发射的空等气泡与 $\mathrm{ICL}$ 抖动。工程上须按并发数分桶（$B \in \{1,2,4,8,16\}$）录制静态图，并采用“固定主块走 CUDA Graph + 变长尾块走定制 Triton 核”的混合调度。
3. **异步微块流式交接（Async Micro-Chunk Handoff）**：彻底拆除“等 Thinker 写完一整句文字再启动 Talker、等 Talker 吐完所有码本再启动声码器”的整句栅栏，改为每累积 1～$N$ 帧声学 token 即刻异步投递给下游。

<a name="sec-14-2-2"></a>

### 14.2.2 跨卡阶段解耦：`vLLM-Omni`、`SGLang-Omni` 与 `TRT-LLM + Triton`

跨卡解耦将全模态推理拆成独立扩缩容的阶段副本池，各阶段按自身计算瓶颈匹配最合适的并行策略与卡数，但同时也引入了一项纯文本引擎从未面对的跨阶段通信难题。

按利特尔定律与 M/G/1 排队模型（一般 G/G/1 推导见[附录 C §23.5](23_appendix-advanced-math.md#sec-23-5)），各阶段副本数 $N_s$ 与单副本服务率 $\mu_s$ 须满足稳态条件 $N_s \mu_s > \lambda$，排队等待时间随利用率 $\rho_s = \lambda/(N_s\mu_s)$ 按 $\frac{\rho_s}{1-\rho_s}$ 及服务时间变异系数平方 $C_v^2$ 急剧放大；将高方差 `400 ms` Prefill 突发与 `80 ms` 声码器池物理隔离，正是压住 p99 抖动的排队论根基。

在第 6 章介绍的 Qwen2.5/3-Omni 等解耦双系统模型中，Thinker 传给 Talker 的不只是 4 字节的整数 token ID，而是保留了语调、重音与情绪线索的**高维连续隐状态向量** $\mathbf{h}_t \in \mathbb{R}^{d_{\mathrm{think}}}$。对并发路数 $B$、音频/文本同步速率 $f_r$、隐藏维 $d_{\mathrm{think}}$、字节宽 $b_h$ 的集群，跨阶段隐状态带宽与离散 token ID 带宽之比为：

$$\mathrm{BW}_{\mathrm{hid}} = B \cdot f_r \cdot d_{\mathrm{think}} \cdot b_h, \qquad \frac{\mathrm{BW}_{\mathrm{hid}}}{\mathrm{BW}_{\mathrm{id}}} = \frac{d_{\mathrm{think}} \cdot b_h}{4} \tag{14-7}$$

以 $d_{\mathrm{think}} = 4096$、FP16（$b_h = 2$）为例，实验 `E14-05` 核算该膨胀倍数为精确的 **`2048.0×`**。在 32 路 $12.5\ \mathrm{Hz}$ 并发下，隐状态带宽达 `3.277 MB/s` 而 token ID 仅 `1.6 KB/s`，高并发千路级与多模态视觉特征交接时会迅速升至 GB/s 量级，因此生产引擎必须采用零拷贝共享内存（SHM）、NVLink/NCCL 或 RDMA（NIXL / Mooncake）作为数据面通道，而非 JSON/HTTP 序列化。

![图125 全模态多阶段解耦 Serving 与 VoxServe 单卡 H100 132 SM 空间切分拓扑](../figures/fig125_concept_disaggregated_serving.png)

按“先看上半跨卡流水解耦 → 再看下半单卡硅片划片 → 抓准适用边界”三步读 **图 125**：

1. **先看上半 `(a)` 的跨请求队头阻塞消除与三阶段解耦**（严格区分两类独立收益，权威口径见 [`docs/source-authority.md`](../docs/source-authority.md)）：顶部对比条刻画**多并发合并部署痛点**——新到达请求的 `400 ms` 长音频 Prefill 会独占整张 GPU，把在途会话正等着播放的 `80 ms` 实时声码帧堵在队尾；拆为 `Stage 1 Thinker 池`、`Stage 2 Talker 池`、`Stage 3 Code2Wav` 三个独立副本池后，跨请求 Prefill 与 `80 ms` 声码帧在物理队列上彻底隔离零抢占（35～50 路 FP8 并发边际算力仅 `$0.004–$0.006/min`）。注意不要将其与下文的**单并发流式分块首包收益**混为一谈：`vLLM-Omni` 在 `1×A100`（$C=1$，`2500 in / 900 out`）上将 `Qwen3-Omni` 首包从自身未开流式分块、整段生成完才吐首包的 `426,078 ms`（`426.08 s`）压至 `1,164 ms`（`1.16 s`），源自异步微块交接与分阶段 CUDA Graph；而 `64 ms` 首包则来自另一独立模型 `Qwen3-TTS`（`1×H200`，$C=1$，对 HF 离线 `15,513 ms`）。
2. **再看下半 `(b)` 预告的单卡 SM 切分**：针对 1B～7B 模型无需多卡的场景，单张 H100 的 `132` 个硬件流多处理器（`4 × 33` 方阵）被静态划成左区 `100 SMs` 与右区 `32 SMs`，顶部再留一条全卡 `132 SMs` 紧急车道保障尾延迟，使 `99% SLO` 吞吐相对常规无隔离基线（`SGLang-Omni` `12 req/s`）跃升 `3.67×` 至 `44 req/s`（详见下节 §14.2.3）。
3. **最关键的选型分叉**：百亿级双脑大模型走上半 `(a)` 的跨卡解耦，1B～7B 单卡语音模型走下半 `(b)` 的单卡 SM 空间切分。

图 125(a) 把一条请求拆成多个阶段。多机服务还需要决定，同一会话的下一块音频发往哪个副本？[vLLM-Omni 0.34.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0) 支持把双工阶段的副本分散到不同节点，同时让同一会话持续使用同一组副本。下面比较三种引擎。

1. **核心 `vLLM` 与 `vLLM-Omni`**（`vllm-project/vllm`，`arXiv:2309.06180`）：核心 `vLLM`（Apache-2.0）依托 PagedAttention 原生承载单阶段音频理解与识别模型（Whisper、Qwen2-Audio、Voxtral、Ultravox 与支持原生音频的 Gemma 4 子集）；**`vLLM-Omni`**（`vllm-project/vllm-omni`）将完整生成流水线解耦为 **Thinker → Talker → Code2Wav / DiT** 三个独立副本池，经 `OmniRouter` 与 `OmniConnector` 异步零拷贝传递微块，原生支持 Qwen3-Omni、Qwen2.5-Omni、MiniCPM-o 4.5、Qwen3-TTS（`arXiv:2601.15621`）、CosyVoice 3 与 Fish Speech。1×A100 长输入压测（`2500 in / 900 out`）将 Qwen3-Omni 首包从 `vLLM-Omni` 未优化非流式基线的 **`426,078 ms` 压至 `1,164 ms`（-99.73%）**、RTF 从 `2.08` 压至 **`0.21`**（$C=10$ 时 RTF 为 `0.74`），与 HF 离线基线对照则为 `336.10 s → 934 ms`；1×H200 上 Qwen3-TTS 首包仅 **`64 ms`**（RTF `0.16`，较 HF 离线 `15,513 ms` 提速 **`242.39×`**）。
2. **`SGLang-Omni`**（基于 `SGLang` `arXiv:2312.07104`，`sgl-project/sglang-omni`）：纵向切分**控制面**与**中继数据面（SHM / NCCL / NIXL / Mooncake）**，把 RadixAttention 前缀复用与 WebSocket `/v1/realtime` 全双工打断取消合为一体。借助静态 CUDA Graph 捕获流匹配（CFM）解码器，在 H200 / RTX 5090 单流上将 RTF 压至 **`0.0513`**（理论倒数 `19.49×`，官方端到端实测 `19.65× RT`），吞吐较 eager 提升 `2.93×`。
3. **`TensorRT-LLM + Triton Inference Server`**：企业级 C++/CUDA 编译栈，靠 Triton 的**解耦双向 gRPC 模式**与**业务逻辑脚本（BLS）**在显存内零拷贝串联 TensorRT-LLM 与声码器，并配合 In-Flight Batching。单张 H100 上 Whisper-large-v3-turbo 处理 4 秒音频块仅需约 `96 ms`（RTF `0.024`），8×H100 MIG 聚合达 **`~2,400× RTFx`**；CosyVoice 2 在 RTX 4090 / L20 上较 HF 提速约 `4×`，1/2/4/6 并发平均 RTF 为 `0.114 / 0.188 / 0.291 / 0.398`。

<a name="sec-14-2-3"></a>

### 14.2.3 单卡内 GPU SM 空间切分：`VoxServe` 三车道抢占调度与吞吐模型

跨卡解耦非常适合百亿参数大模型集群，但对于 1B～7B 级语音模型（如 Qwen3-TTS-1.7B），把 LM 和轻量神经声码器拆到两张 H100 上既浪费算力又增加跨卡通信开销；而把二者塞在同一张卡上轮流独占运行，又会触发严重的**队头阻塞（Head-of-Line Blocking）**：声码器突发批量推理会拖慢新请求的首包 LM 步进，反之长批次 LM 也会让正在播放的音频流错过 80 ms 块死线导致卡顿。

先用一句白话建立硬件画面：一块 H100 显卡内部由 **132 个独立的流多处理器（Streaming Multiprocessor, SM）** 拼成，就像一座大厨房里并排的 132 个独立灶台。默认情况下，一个核函数会把 132 个灶台全部占满，另一类任务只能排队干等。

**`VoxServe`**（`arXiv:2602.00269`）在单张 H100 的默认配置下利用 CUDA 绿色上下文（Green Contexts）把这 132 个灶台在空间上物理划成两块常驻区——**LM 车道（100 SMs）**与**后台 Codec 车道（32 SMs）**，并在上方叠加一条覆盖全卡 132 SMs 的**满卡紧急车道（Full-GPU Urgent Lane）**（回看图 125 下半 `(b)`）：

- **常规态空间重叠**：LM 车道在 100 个 SM 上持续批处理语音 token 解码，后台 Codec 车道在另外 32 个 SM 上并行把已就绪的声学块渲染为 PCM 波形，二者互不抢占执行队列。
- **紧急态全卡抢占**：一旦出现两类高危任务——① 刚到达请求的**第一块音频（TTFA 关键路径）**，或 ② 距离客户端播放死线迫在眉睫的**临期块（防卡顿防线）**——紧急车道立即抢占全卡 SM 优先放行，牢牢守住 p99 尾延迟。

我们可以用耦合分区容量模型刻画两类负载对 SM 数量 $S_{\mathrm{LM}}, S_{\mathrm{cod}}$（$S_{\mathrm{LM}} + S_{\mathrm{cod}} \le S_{\mathrm{tot}}$）的亚线性缩放关系：

$$R_{\mathrm{cap}}(S_{\mathrm{LM}}, S_{\mathrm{cod}}) = \eta_{\mathrm{host}}\, \eta_{\mathrm{urg}} \cdot \min\!\left(R_{\mathrm{LM}}^0 \left(\frac{S_{\mathrm{LM}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{LM}}},\; R_{\mathrm{cod}}^0 \left(\frac{S_{\mathrm{cod}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{cod}}}\right) \tag{14-8}$$

**为什么 $\beta_{\mathrm{LM}} \approx 0.55$ 显著小于 $\beta_{\mathrm{cod}} \approx 0.82$？** 这里与 §14.1.2 的 Roofline 物理完美扣合：LM 解码主要卡在 HBM 带宽墙，拿走四分之一的 SM 几乎不影响它从显存搬运权重，所以吞吐衰减很缓（$\beta_{\mathrm{LM}} = 0.55$）；而神经声码器（卷积/扩散渲染）偏算力受限，少分一半 SM 吞吐几乎直接腰斩（$\beta_{\mathrm{cod}} = 0.82$）。

**手算一组对照看懂最优点**：代入 `E14-06` 模型参数 $R_{\mathrm{LM}}^0 = 58.8,\ R_{\mathrm{cod}}^0 = 160.0,\ \eta_{\mathrm{host}} = 1.0,\ \eta_{\mathrm{urg}} = 0.97$，比较两组典型切分：

- **失衡切分 `116/16 SM`**：LM 侧容量高达 $58.8 \times (116/132)^{0.55} = 54.77\ \mathrm{req/s}$，但声码器仅分到 16 SM，容量暴跌至 $160.0 \times (16/132)^{0.82} = 28.35\ \mathrm{req/s}$；取短板乘以 $0.97$ 得整机仅 **`27.50 req/s`**（声码器严重饥饿）。
- **平衡切分 `100/32 SM`**：LM 侧微降至 $58.8 \times (100/132)^{0.55} = 50.47\ \mathrm{req/s}$，声码器侧跃升至 $160.0 \times (32/132)^{0.82} = 50.06\ \mathrm{req/s}$；两车道恰在 `~50 req/s` 精准对齐，乘以 $0.97$ 得 `90% SLO` 吞吐 **`48.56 req/s`**，再乘 `99%` 系数 $0.917$ 得 **`44.53 req/s`**。

剪刀交叉最优点由两项容量相等给出：$R_{\mathrm{LM}}^0(S_{\mathrm{LM}}/S_{\mathrm{tot}})^{\beta_{\mathrm{LM}}} = R_{\mathrm{cod}}^0\bigl((S_{\mathrm{tot}}-S_{\mathrm{LM}})/S_{\mathrm{tot}}\bigr)^{\beta_{\mathrm{cod}}}$；退化极限上，当 $S_{\mathrm{cod}} \to 0$ 或 $S_{\mathrm{LM}} \to 0$ 时瓶颈项趋零，整机吞吐 $R_{\mathrm{cap}} \to 0$。

> **本节失效边界**：静态 SM 切分在突发或变长音频流量下容易出现一侧分区闲置而另一侧排队；当模型权重加 KV 缓存超出单卡显存时，仍必须回退到 §14.2.2 的跨卡多阶段解耦。

![图60 VoxServe 单卡 H100 SM 空间切分（100/32 SM）与三车道异步调度的 200 ms TTFA 吞吐对比](../figures/fig60_ch12_voxserve_sm_partition.png)

按“左图找剪刀交叉最优点 → 右图比四大引擎 p99 抗压能力 → 区分论文与解析模型口径”三步读 **图 60**：

1. **先看左图 `(a)` 的 V 形峰值**：横轴是划给声码器的 SM 数 $S_{\mathrm{cod}}$。蓝点线（LM 容量）随 $S_{\mathrm{cod}}$ 增大而缓降，金点线（Codec 容量）随 $S_{\mathrm{cod}}$ 增大而陡升；两条虚线在 `100/32 SM` 处精准相交，把实际可达吞吐（绿实线 90% / 红虚线 99%）托至全图最高峰（`48 / 44 req/s`）。峰值左侧是 `声码器饥饿区 (116/16 SM)`，右侧是 `LM 算力短板区 (66/66 SM)`。
2. **再看右图 `(b)` 的 90% vs. 99% SLO 柱对比**：在严格 `200 ms TTFA` 零卡顿约束下，未做持续批处理与空间隔离的 `朴素串行 (132/0 阻塞)` 在 p99 下骤降至 `4 req/s`，跨卡通用引擎 `vLLM-Omni` 与 `SGLang-Omni` 在单卡 p99 下分别扛住 `10` 与 `12 req/s`；而 `VoxServe (100/32 SM)` 凭借空间并行与满卡紧急抢占，把 99% SLO 吞吐拉高至 **`44 req/s`**（较 `SGLang-Omni` 90% 提升 `1.5×`、99% 暴涨 **`3.67×`**）。
3. **口径核对（原论文实测 vs. `E14-06` 消融模型）**：右图 `(b)` 最左柱 `11 / 4 req/s` 代表未加优化的朴素串行基线；而在 `VoxServe` 自身系统内仅关闭 SM 切分的消融中（仍保留异步调度框架），论文实测 90% 吞吐为 `42 req/s`（`116/16` 饥饿跌至 `34`，同步宿主跌至 `38 / 30`），与本地式 `(14-8)` 解析模型 `E14-06` 的 `42.00 / 30.24`（无切分）、`27.50`（`116/16`）、`48.56 / 44.53`（`100/32`）和 `37.87 / 34.73`（同步宿主）在瓶颈排序上完全一致。

<a name="sec-14-2-4"></a>

### 14.2.4 四大生产级流式 Serving 引擎核心指标速览

先看模型、硬件、并发和首包的计时起点。下表汇集不同工作负载的历史结果，适合为同条件复测挑选候选引擎。不能从这些行直接给版本或引擎排名。部署配方见 [HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)。

| Serving 引擎与架构 | 测试模型与硬件 | 首包 TTFA ($\downarrow$) | 实测 RTF ($\downarrow$) | 吞吐与核心相对增益 |
|---|---|---|---|---|
| **`vLLM-Omni`**（三阶段异步流式） | Qwen3-Omni · 1×A100（$C=1/10$） | **1,164 ms**（$C=1$） | **0.21**（$C=1$）/ **0.74**（$C=10$） | 较未优化非流式 `426,078 ms` 降 **-99.73%**（对 HF `336.10 s → 934 ms`） |
| **`vLLM-Omni`**（异步分块 + CG） | Qwen3-TTS · 1×H200（$C=1$） | **64 ms** | **0.16**（`6.25×`） | E2E `941 ms`，较 HF 离线 `15,513 ms` 首包提速 **`242.39×`** |
| **`SGLang-Omni`**（控/数分离） | CFM Talker / Higgs v3$^*$ · 1×H200 | **<100～268 ms** | **0.0513**（**`19.65× RT`**） | `2.987 req/s`（$C=1$），较 eager 吞吐升 **`2.93×`** |
| **`VoxServe`**（100/32 SM 三车道） | Qwen3-TTS-1.7B · 1×H100（`2602.00269`） | **$\le 200\ \mathrm{ms}$**（SLO） | 实时零卡顿 | **`48 / 44 req/s`**（90%/99% SLO），较 SGLang 99% 升 **`3.67×`** |
| **`TRT-LLM + Triton`**（Decoupled） | Whisper-v3-turbo · 1×/8×H100 MIG | **~96 ms**（4 s 块） | **~0.024**（8-MIG **`~2,400×`**） | $C=1\text{–}8$ 延迟平坦（`94～99 ms`），In-Flight 防堆积 |
| **`TRT-LLM + Triton`**（BLS） | CosyVoice 2 · 1×RTX 4090 / L20 | **185 ms**（开缓存） | **0.114～0.398**（$C=1\text{–}6$） | LLM 段较 HF 提速 **`4×`**，开 `spk2info` 缓存降首包 |

> **复测双工会话**。表中 Higgs Audio v3 的权重限制见 HB-06 的 L16。若用 [Haru-4B 或 Ming-3.0 系列支持记录](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0)选择新模型，应先分清全双工对话、流式合成与识别。以双工模型为例，可交错送入两个会话，只打断其中一个。核对两路历史、缓存归属和实际已播前缀，再分别统计首包和续包迟到率。

---

<a name="sec-14-3"></a>

## 14.3 三子系统异构量化铁律：从均匀量化数学到词义盲点与声码器悬崖

当工程师试图把全模态模型压缩到更少显卡或端侧内存时，最常犯的错误是照搬纯文本大模型的经验——对整个模型执行“一刀切”的均匀 4-bit 量化。事实上，一个全模态模型内部由**大语言模型骨干、连续音频编码器、神经编解码器与声码器**三个数学流形截然不同的子系统拼接而成，它们对量化噪声的容忍度相差数个数量级。

<a name="sec-14-3-1"></a>

### 14.3.1 均匀量化数学：对称/非对称映射与每张量 vs. 每通道 SQNR

先夯实均匀整数（INT8 / INT4）量化的底层算术与离群通道直觉。

均匀量化就像把一把连续游标卡尺换成刻度粗糙的木尺：$B$ 比特有符号整数只有 $2^B$ 个离散刻度（INT8 有 255 个对称刻度，而 INT4 仅有区区 **15** 个对称刻度 $\{-7,\dots,+7\}$）。如果整张权重矩阵共用一把尺子（**每张量量化**），只要矩阵里混进一条幅值大十几倍的“离群通道”，尺子的最大量程就被强行撑大，其余正常通道全部挤在最中间的 $\{-1, 0, +1\}$ 三个刻度里。

**先用 4 个数手算看穿离群灾难**：设 4 个权重为 `[0.10, -0.30, 0.50, 6.00]`，做对称 INT4 量化（$q_{\max}=7$）。若整组共用一把尺子，步长被极大值 `6.00` 强行撑大到 $\Delta = 6.00 / 7 \approx \mathbf{0.857}$：

- 量化再还原后变成 `[0.00, 0.00, 0.857, 6.00]`——前三个正常小权重里有两个被直接削零、第三个偏差高达 `71%`！
- 若给不同通道各配独立刻度尺（**每通道量化**），正常通道步长立刻缩回 $0.50 / 7 \approx 0.071$，还原精度瞬间恢复，代价仅仅是每通道多存 1 个 FP16 缩放因子。

在 `E14-07` 的 $(32, 64)$ 权重实验（通道 0 放大 $12\times$）上，INT4 每张量量化 SQNR 暴跌至 **`7.25 dB`**，切换每通道缩放后瞬间拉升至 **`18.92 dB`**，净赚 **`+11.66 dB`** 信噪比。

再看非对称分布的手算例：经 ReLU 激活后的张量全落在 $[0, x_{\max}]$ 非负区间。对称量化把一半刻度浪费在了永远用不到的负数区，相当于白白损失 1 比特（约 $6\ \mathrm{dB}$ SQNR）；非对称量化引入零点偏移 $z_p$，把全部 $2^B$ 个刻度铺满 $[x_{\min}, x_{\max}]$。在 `E14-07` 的 ReLU 激活测试上，INT4 非对称量化达到 **`24.31 dB`**，比对称量化的 `17.63 dB` 高出 **`6.68 dB`**。

#### 均匀量化误差、退化极限与 `[★★ 进阶选读]` 二阶 Hessian 灵敏度

给定待量化实数张量 $\mathbf{X}$ 与目标位宽 $B \ge 2$，**对称均匀量化**取整数上界 $q_{\max} = 2^{B-1} - 1$，缩放步长 $\Delta_{\mathrm{sym}} = \max(|\mathbf{X}|) / q_{\max}$。实现中把步长下限设为 $10^{-12}$，避免全零张量导致除零。

$$\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{sym}}} \right\rceil,\; -q_{\max},\; q_{\max}\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{sym}}\,\mathbf{Q} \tag{14-9}$$

**非对称仿射量化**把 $[x_{\min}, x_{\max}]$ 映射到无符号区间 $[0, 2^B - 1]$，令步长 $\Delta_{\mathrm{asym}} = (x_{\max} - x_{\min}) / (2^B - 1)$、整数零点 $z_p = \mathrm{clip}(\lfloor -x_{\min} / \Delta_{\mathrm{asym}} \rceil, 0, 2^B - 1)$。逐张量或逐通道取上下界时都要包含零，即下界取观测最小值与零中较小者，上界取最大值与零中较大者。全零组置步长为 1、零点为 0。式中先就近舍入，恰好半格时取偶数，最后加零点。

$$\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{asym}}} \right\rceil + z_p,\; 0,\; 2^B - 1\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{asym}}\,(\mathbf{Q} - z_p) \tag{14-10}$$

当舍入误差 $e = \widehat{x} - x$ 在 $[-\Delta_B/2, +\Delta_B/2]$ 上近似均匀分布时，均方量化噪声与每通道信噪比满足（与第 0 章 PCM 理论公式 $6.02B + 1.76\ \mathrm{dB}$ 首尾呼应）：

$$\mathbb{E}\bigl[e^2\bigr] = \frac{1}{\Delta_B}\int_{-\Delta_B/2}^{\Delta_B/2} u^2\,\mathrm{d}u = \frac{\Delta_B^2}{12}, \qquad \mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{\sum_j x_j^2}{\sum_j (\hat{x}_j - x_j)^2}\right) \tag{14-11}$$

**退化极限自检**：第一，对满幅正弦波（方差 $1/2$、峰峰值 $2$），$\Delta_B \approx 2 / 2^B$，代入式 `(14-11)` 得 $\mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}(6 \cdot 4^B / 4) \approx 6.02B + 1.76\ \mathrm{dB}$。实验 `E14-07` 中 8-bit 正弦波实测 **`49.95 dB`**，与第 0 章 PCM 信噪比理论值（8-bit 为 `49.93 dB`）仅差 `0.02 dB`，每减 4 比特骤降约 `24.8 dB`（4-bit 实测 `25.09 dB`）。

第二，当数据关于零点严格对称（$x_{\min} = -x_{\max}$）时，非对称映射的零点 $z_p \approx 2^{B-1}$ 与对称映射仅差 1 个码点，二者收益趋近一致。

**`[★★ 进阶选读]` 二阶 Hessian 量化灵敏度与“每比特 4 倍定律”（完整推导见附录 C §23.6）**。同样大小的参数扰动 $\Delta \mathbf{w} = \widehat{\mathbf{w}} - \mathbf{w}$，落在平缓草原（LLM 冗余内层）几乎掀不起波澜，落在刀锋山脊（贴近 24 kHz 波形输出的声码器末层）却会让损失剧烈抬升。在收敛点附近（$\nabla \mathcal{L} \approx \mathbf{0}$）做二阶泰勒展开，海森对角元 $H_{jj}$ 正是衡量每一层山脊有多陡峭的曲率：

$$\Delta\mathcal{L}(\mathbf{w}) \approx \frac{1}{2}\Delta\mathbf{w}^\top \mathbf{H}\,\Delta\mathbf{w} \approx \frac{1}{2}\sum_{j} H_{jj}\,(\Delta w_j)^2, \qquad \min_{\{B_l\}} \sum_{l=1}^{L_{\mathrm{lyr}}} \Delta\mathcal{L}_l(B_l) \quad \text{s.t.}\quad \frac{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l B_l}{\sum_{l=1}^{L_{\mathrm{lyr}}} N_l} \le \bar{B} \tag{14-12}$$

把式 `(14-11)` 代入式 `(14-12)` 得到层级扰动桥接式 $\Delta\mathcal{L}_l(B_l) \approx \frac{1}{2}\bigl(\sum_{j\in l} H_{jj}\bigr)\frac{\Delta_{l,B_l}^2}{12} \propto \bar{H}_l 4^{-B_l}$，由此引出极具威力的**“每比特 4 倍定律”**：每增加 1 bit，量化步长 $\Delta_B$ 减半，均方误差 $\Delta_B^2 / 12$ 暴降 **`4×`**。因此从曲率仅 `1` 的平缓内层借走 4 bit，挪给曲率高达 `2000` 的波形末层，就能把原本巨大的误差缩小 $256\times$ 乃至 $65536\times$。

这也解释了三大子系统的灵敏度鸿沟：Thinker W4A16 具有宽离散 Softmax 分类间隔与 FP16 激活，词义方向 $H_{jj}$ 极小；而声码器直接最小化原始 PCM 与频谱误差，其高斯-牛顿曲率 $\mathbf{H} \approx \mathbf{J}_y^\top \mathbf{J}_y$ 经 $1920\times$ 上采样与周期激活放大，对角元 $H_{jj}$ 高出 Thinker 约 $10^3\times$。

实验 `E14-11` 对四层曲率 `[1, 2, 80, 2000]` 做动态规划求解，在平均 $\bar{B} = 8\ \mathrm{bit}$ 预算下精确给出 **`[4, 4, 8, 16]`**，总损失扰动较均匀 8-bit 下降 **`1.89×`**（`0.4082` vs. `0.7709`）——这正是全模态异构量化的第一性原理。

#### 三子系统全局蓝图预览（读图 126）

![图126 全模态模型三子系统异构量化灵敏度谱与安全精度边界概念图](../figures/fig126_concept_hetero_quant_3subsystems.png)

在分别进入三大子系统前，先按“顶栏看精度梯度 → 纵扫三条绿/红分界虚线 → 盯住底部红线 #4 放行法则”三步读 **图 126**：

1. **先看顶部精度梯度条**：自左向右位宽从 `FP32 基准 → BF16/FP16 → FP8/INT8 → W4A8/6-bit → 全 W4A4/INT4` 依次压缩，越靠右省显存越多、量化台阶越粗。
2. **分别检验三个子系统**。在本节的 6-bit 骨干实验中，文本分差的置信区间含零，情感分差的区间却不含零。编码器还要测噪声和擦音。解码器的位宽效应需在相同训练步数下比较。例如 T-Mimi 训练 50k 步时，全 4-bit 和全 8-bit 的 PESQ 分别为 `2.32` 和 `2.74`，末两层和波形投射头恢复 FP32 后为 `2.99`。
3. **记住底部放行准则**：量化验收除了核查文本 WER，必须加测副语言情感、声调 $f_0$ 与 4–8 kHz 擦音三类探针。

<a name="sec-14-3-2"></a>

### 14.3.2 子系统一：LLM 骨干与词义盲点现象（`arXiv:2609.26823`）

在纯文本领域，大语言模型因参数冗余且输出是离散词表分类，通常认为 FP8/INT8 几乎无损、AWQ/GPTQ W4 或 GGUF `Q4_K_M` 亦仅有轻微困惑度上升。然而把这套判断直接套用到音频与全模态大语言模型时，2026 年的一项关键实证揭露了一个极具欺骗性的盲区。

Geng 等人在 *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks: A Qwen2-Audio Quantization Case Study*（`arXiv:2609.26823`，本章将这一失真现象概括为**词义盲点**）中对 **Qwen2-Audio** 施加不同位宽的混合精度量化，并同步观测两类任务：一类是仅靠转写文字即可完成的 **FLEURS 语音翻译（chrF）**，另一类是必须从细微声学韵律与波形微扰中读取的 **RAVDESS 说话人无关语音情感识别（SER 准确率）**。实验结果如下：

| Qwen2-Audio 混合精度配置 | FLEURS 翻译 $\Delta\mathrm{chrF}$ vs. FP16（95% 置信区间） | RAVDESS 情感准确率 ($\uparrow$) | $\Delta\mathrm{SER}$ vs. FP16（聚类 CI / $p$ 值） | 同比特预算对照结论 |
|---|---|---|---|---|
| **FP16 基线** | 0（参照） | 70.12% | — | 全精度参照 |
| **6-bit 精选分配** | **-0.13** `[-0.41, 0.10]` | 66.41% | **-3.71 pp** `[-6.05, -1.37]`（**$p=0.0148$，显著**） | 精选 66.41% 低于均匀 68.36% 与前块对照 68.16%，但两项同预算差区间均含 0 |
| **7-bit 精选分配** | **-0.05** `[-0.33, 0.19]` | 68.95% | **-1.17 pp** `[-2.73, 0.20]`（$p=0.2656$） | 精选 68.95% 低于前块对照 73.44% 与均匀 70.31%；只有与前块差 `[-6.45, -2.54]` 不含 0 |

表中的“前块对照”指论文把 8-bit 优先分配给靠前模块的同预算控制组，“均匀”指按深度递归分配 8-bit 的 stratified-uniform 控制组；两者与精选分配的平均比特数差都小于 `0.0018 bit`。

这里要特别避免把“6-bit 翻译区间含 0”误读成“量化让翻译变好”：6-bit 与 7-bit 的 FLEURS $\Delta\mathrm{chrF}$ 区间都跨过 0，单看文本分数既不能证明量化无损，也解释不了 RAVDESS 上 6-bit 的显著下降。论文的同一比特预算对照进一步显示，精选分配在 6-bit 与 7-bit 都不是观测准确率最高的一档；控制组的结果不能证明“精选模块位置最优”。

**用二维坐标玩具例看懂词义盲点的几何本质**：想象隐空间中每个语音样本由两个正交坐标组成——粗壮的横轴代表离散词义（$x_{\mathrm{lex}} = \pm 2.40$），微弱的纵轴代表情绪语调（$x_{\mathrm{emo}} = \pm 0.36$）。当低比特量化把步长放粗到 $\Delta = 0.50$（半步死区为 $[-0.25, +0.25]$）并叠加权重噪声后：

- 横轴 $\pm 2.40$ 距分类超平面 $x=0$ 足有将近 5 个步长，符号 **100% 不会翻转**（词义准确率零跌落）；
- 纵轴 $\pm 0.36$ 紧贴量化死区边缘，稍遇扰动就被拍扁到 `0` 甚至反号，情绪判别立刻崩塌。

实验 `E14-08` 在 32 维隐空间复现了这一分叉：6-bit 下词义准确率维持 `100.0%`（降幅 `0.0 pp`），情感准确率下跌 **`-3.6 pp`**；把玩具步长继续推到 4-bit（超出论文 6/7-bit 的实验范围，仅作敏感性外推），情感降幅扩大到 **`-34.0 pp`**。因此按本书**音频评测红线 #4**，验收量化后的语音/全模态 LLM 时，除了核查 ASR WER 与翻译 chrF，必须加跑情感、讽刺语调与声调辨别探针。

**现代正交旋转消群值直觉（QuaRot 与 SpinQuant）**：要在 LLM 骨干上把激活与权重同时压进 4-bit（`W4A4KV4`），首要障碍是少数固定通道长期携带数十倍于均值的激活离群尖峰，直接撑爆整块对称量化步长。将对角 RMSNorm 缩放吸收进相邻线性层后，任意满足 $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$ 的正交矩阵都保持内积严格不变：

$$(\mathbf{X}\mathbf{Q}^\top)(\mathbf{Q}\mathbf{W}) = \mathbf{X}\mathbf{W}, \qquad \mathbf{H}_2 = \frac{1}{\sqrt{2}}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$$

拿一组 $2\times 2$ Walsh–Hadamard 旋转即可手算看清消峰机理：设单通道离群激活 $\mathbf{x} = [10.0,\ 0.2]$，原始峰值 $\|\mathbf{x}\|_\infty = 10.0$ 会迫使量化步长放大，微弱分量 $0.2$ 直接跌入零死区；右乘 $\mathbf{H}_2$ 后变为 $\mathbf{x}\mathbf{H}_2 = \frac{1}{\sqrt{2}}[10.2,\ 9.8] \approx [7.212,\ 6.930]$，单点尖峰被均匀摊平到全部通道，最大幅值立降约 $\sqrt{2}$ 倍，推广至 $d$ 维仅需 $\mathcal{O}(d\log_2 d)$ 快速 Walsh–Hadamard 变换。

**QuaRot**（Ashkboos 等，NeurIPS 2024，`arXiv:2404.00456v2`）将随机符号 Hadamard 旋转离线融合进残差流权重，每层仅保留 $1.5$ 次在线变换（含 RoPE 之后的注意力 $Q/K$ 头内旋转），在零保留离群通道下实现 Llama-2-70B `W4A4KV4`（WikiText-2 困惑度 `3.32 → 3.79`，6 项零样本准确率 `77.07% → 75.98%`）。

**SpinQuant**（Liu 等，ICLR 2025，`arXiv:2405.16406v4`）进一步指出随机 Hadamard 旋转在 `W4A4` 下仍有最高 `6～13` 个百分点的随机种子波动，转而在 Stiefel 流形上用 Cayley SGD 学习可离线合并的旋转阵 $(\mathbf{R}_1, \mathbf{R}_2)$，仅把无法合并的在线 $(\mathbf{R}_3, \mathbf{R}_4)$ 留给快速 Hadamard 变换，将 Mistral-7B `W4A4KV4` 的 8 任务均分从随机 Hadamard 的 `52.4%` 拉升至 **`68.6%`**。但对全模态音频骨干而言，旋转只能削平大离群通道、防止词义崩溃，却无法改变 4-bit 粗网格对微弱副语言方向的量化噪声——上线前仍须执行红线 #4 三探针验收。

**长音频流式 KV 缓存的非对称 2-bit 压缩（KIVI）**：当分钟级语音或多轮全双工对话令 KV 缓存成为显存主导项时，**KIVI**（Liu 等，ICML 2024，`arXiv:2402.02750v2`）揭示 Key 与 Value 具有截然不同的离群几何，必须采用**非对称量化轴 + 近期 FP16 滑窗残差**：

| KV 缓存组件 | 激活离群与注意力混洗几何 | KIVI 2-bit 量化轴与默认粒度 | 错配量化轴的实测退化对照（Llama-2-13B / 7B） |
|---|---|---|---|
| **Key 缓存（$\mathbf{X}_K$）** | 少数**固定通道**跨所有时间步持续出现大离群值 | **按通道量化（Per-Channel）**：固定通道内每 $G = 32$ 个历史 token 共享一组零点与步长 | 若误改为按 token 量化，单通道尖峰污染同帧其余维，相对注意力分数误差从 `9.60` 飙至 `47.00`，CoQA 从 `63.53` 跌至 `52.93` |
| **Value 缓存（$\mathbf{X}_V$）** | 无固定离群通道；Softmax 稀疏行加权 $[\mathbf{A}\mathbf{X}_V]_{i*}$ 要求把误差隔离在单帧内 | **按 token 量化（Per-Token）**：单个时间步内每 $G = 32$ 个通道分组量化 | 若误改为按通道量化，不重要帧的极值拖垮高权重关键帧，相对输出误差从 `3.55` 暴涨至 `49.89`，CoQA / TruthfulQA 崩至 `2.88 / 0.74` |
| **近期滑窗残差（$\mathbf{X}_{K_r}, \mathbf{X}_{V_r}$）** | 最近刚到达的局部声学帧与推理链 token 对微小相位/语义误差最敏感 | **全精度 FP16 滑窗缓冲**：保留上限 $R = 128$ 步（满块刷入 2-bit，期望留存 $R/2$ 个 Key 与 $R$ 个 Value） | 若砍掉 FP16 残差窗，Llama-2-7B GSM8K 从 `12.74` 断崖跌至 `5.76`（FP16 为 `13.50`）；完整 KIVI-2 峰值显存降 **`2.6×`**、吞吐提速 **`2.35×～3.47×`** |

<a name="sec-14-3-3"></a>

### 14.3.3 子系统二：音频编码器的激活量化边界（Conformer 与 Whisper 实证）

音频编码器（如 Conformer、Whisper Encoder、Qwen3-Omni AuT）直接接收连续对数梅尔谱，其内部激活值在元音强能量与辅音弱擦音（/s/、/sh/、/f/ 等 4～7 kHz 高频瞬态）之间横跨数十 dB 动态范围，且伴随极高的分布峰度 $\kappa$（偶发极大脉冲尖峰）。

将峰值与均方根之比记为波峰因数 $\mathrm{CF} = x_{\max}/\sigma_x$，把 $\Delta_B \approx 2x_{\max}/2^B$ 代入式 `(14-11)` 可得激活信噪比定律 $\mathrm{SQNR}_{\mathrm{dB}} \approx 6.02B + 4.77 - 20\log_{10}(\mathrm{CF})$。

正弦波 $\mathrm{CF}=\sqrt{2}$ 对应 $+1.76\ \mathrm{dB}$；含噪元音与弱擦音同帧时 $\mathrm{CF}\approx 8$ 带来 $-18.06\ \mathrm{dB}$ 惩罚，将 INT4 激活 SQNR 压至约 `10.8 dB`，与下文 `E14-09` 实测 `8.59 dB`（对比 `W4A8` 的 `26.71 dB`）吻合。两项一手系统消融精确划定了编码器的量化安全红线：

1. **Conformer QAT 消融（Ding 等，Google，`arXiv:2203.15952`，表 1）**。按 LibriSpeech `test-clean / test-other` 顺序，Conformer-L 的 FP32 基线 WER 为 `2.0% / 4.4%`。权重 INT4、激活 INT8（`W4A8 / I4WI8A`）得到 `2.1% / 4.4%`，仅清洁集上升 0.1 个百分点。激活也改为 INT4（`W4A4 / I4WA`）后为 `3.1% / 8.2%`，`test-other` 较基线上升 **3.8 个百分点**。Conformer-S 同一划分从 `6.1%` 升至 `12.1%`。
2. **Whisper-small PTQ 消融（Söhler et al., `arXiv:2511.08093`, Table 2）**：相对 FP32 基线（`test-clean 3.48% / test-other 11.88%`），GPU **动态 INT8**（Optimum-Quanto）在体积减半（`-57%`）的同时将 `test-other` 控制在 **`10.65%`**（优于静态 PTQ 在 LayerNorm/Softmax 处的漂移）；但粗糙的 4-bit 量化（GPU bitsandbytes NF4 与 CPU HQQ INT4）虽减容约 70%，却在噪声集上推高 WER **`+1.61～+2.21 pp`**（升至 `13.49% / 14.09%`）。

实验 `E14-09` 在 $8\ \mathrm{dB}$ 信噪比、含 4.5～6.5 kHz 高频擦音的合成语音上直接复现了这一分水岭：`W4A8` 的编码激活 SQNR 达 **`26.71 dB`**、重建 SI-SDR 为 **`26.57 dB`**、擦音频带误差低至 **`-18.84 dB`**；切换 `W4A4` 后，从 −7 到 +7 的 15 级对称激活台阶直接抹平弱能量擦音，激活 SQNR 暴跌至 **`8.59 dB`**，重建 SI-SDR 跌至 **`9.89 dB`**，高频擦音失真飙升 `+16.78 dB` 至 **`-2.06 dB`**。

> **🎧 现场试听对照（组 B · 编码器 `W4A8` vs. `W4A4` 擦音退化，16 kHz，共享增益 `0.9892`）**
>
> - **安全档 `W4A8`**：[ch13_encoder_w4a8_fricative_clean.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav)（加试听淡变前的 SI-SDR **`24.03 dB`**，核 `26.57 dB`；擦音误差 `-15.94 dB`）
> - **崩塌档 `W4A4`**：[ch13_encoder_w4a4_fricative_degraded.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav)（SI-SDR 跌至 **`8.86 dB`**，擦音误差恶化至 **`-1.01 dB`**）
> - **精确听感锚点**：全段共 5 个含噪（8 dB SNR）音节，重点盯住 **`0.08–0.18 s`**（5.8 kHz `/s/`）、**`1.08–1.18 s`**（5.9 kHz）与 **`2.10–2.20 s`**（5.6 kHz）三处 95 ms 高频擦音起音——`W4A8` 齿音清晰锐利，切换 `W4A4` 后高频起音瞬间糊成一团粗糙的沙粒底噪。

工程结论明确：**音频编码器推荐保持 FP16/BF16、FP8 或动态 INT8（`W4A8` 经 QAT 后可行），应避免 `W4A4` 与未校准的粗糙 4-bit PTQ**。

<a name="sec-14-3-4"></a>

### 14.3.4 子系统三：神经编解码器与声码器悬崖（Meta `T-Mimi` 与 `BitTTS`）

三个子系统中最脆弱的一环，是直接输出 24 kHz 连续采样点的**神经音频编解码器解码端与声码器**（HiFi-GAN、BigVGAN、Mimi、Code2Wav）。粗暴地把声码器全层量化到 INT4，哪怕只占整个全模态模型 1%～6% 的权重体积，也会引发灾难性的高频金属滋滋声。其背后有四条相互叠加的物理与数学根因：

1. **15 级对称离散化抹杀高次谐波**：声码器通道紧凑，缺乏 LLM 数十亿参数的冗余；INT4 仅剩 $\{-7,\dots,+7\}$ 十五个含零台阶，负责刻画高频泛音包络的小权重被直接归零。
2. **转置卷积多相抵消破坏与棋盘格混叠**：从 $12.5\ \mathrm{Hz}$ 上采样至 $24{,}000\ \mathrm{Hz}$（$1920\times$ 放大）好比由奇数采样核与偶数采样核交替无缝拼出平滑声波；4-bit 舍入破坏奇偶核的精密相消条件，立刻在奈奎斯特频带附近注入周期性棋盘格混叠杂音。
3. **`Snake` 周期激活函数的相位误差放大**：BigVGAN（`arXiv:2206.04658`）等现代高保真声码器使用周期激活函数建模声带基频周期性，其表达式与导数为：
   $$\mathrm{Snake}_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x), \qquad \frac{\mathrm{d}}{\mathrm{d}x}\mathrm{Snake}_\alpha(x) = 1 + \sin(2\alpha x) \in [0, 2] \tag{14-13}$$
   直观算一下放大感：当高频周期参数 $\alpha = 5$ 时，哪怕 4-bit 舍入只制造了 $\delta x = 0.05$ 的微小偏移，括号内的 $2\alpha\,\delta x = 0.5\ \mathrm{rad}$ 已经旋转近 $30^\circ$，立刻经 $\sin(2\alpha x)$ 调制激发出刺耳的二倍频杂散与金属尖啸；其二阶导数 $\frac{\mathrm{d}^2}{\mathrm{d}x^2}\mathrm{Snake}_\alpha(x) = 2\alpha\cos(2\alpha x)$ 随 $\alpha$ 线性增长，按泰勒二次项激发出幅值正比于 $\alpha\,\delta x^2$ 的二倍频杂散。
4. **GAN 判别器窄流形脱轨**：经多周期与多分辨率判别器对抗训练的生成器停留在自然声波的极薄流形上，PTQ 4-bit 扰动会将其输出推离自然声流形，表现为宽带沙沙底噪或硬削波。

Meta 的 **T-Mimi**（Wu 等，`arXiv:2601.20094`）采用 12 层因果 Transformer（$T_1 \dots T_{12}$）和线性波形投射头 $L$。研究者随机选取 100 条语音评估重建质量。[论文表 2](https://arxiv.org/pdf/2601.20094v1#page=4)固定 50k 步筛选量化配置。完整训练的 PESQ 见 §4.2.2 末段，表 3 另报手机耗时和存储。作者未给出抽样种子，数值比较限于这组样本。另见[口径说明](../docs/source-authority.md)。

| T-Mimi 逐层 QAT 量化配置 | 模型体积（MiB / 论文 MB） | PESQ-WB ($\uparrow$) | STOI ($\uparrow$) | SI-SDR（dB，$\uparrow$） | 关键工程启示 |
|---|---|---|---|---|---|
| **全精度基线（FP32，收敛）** | 155.6（163.2） | **3.21** | — | — | 完整训练的未量化参考 |
| **$T_{1\text{–}12}$ 4-bit + $L$ 4-bit**（50k 步） | 19.5（20.4） | **2.32** | 0.96 | 15.82 | 同为 50k 步，比全 8-bit 低 0.42，比选定的混合配置低 0.67 |
| **$T_{1\text{–}12}$ 8-bit + $L$ 8-bit**（50k 步） | 38.9（40.8） | 2.74 | 0.97 | 18.42 | 50k 步的全 8-bit 对照 |
| **$T_{1\text{–}12}$ 8-bit + $L$ FP32**（50k 步） | 48.0（50.3） | 2.81 | 0.98 | 18.30 | 仅释放线性头 $L$ 立即挽回 +0.07 PESQ |
| **$T_{1\text{–}11}$ 8-bit + $T_{12}$ FP32 + $L$ FP32**（50k 步） | 56.5（59.2） | 2.96 | 0.98 | 19.87 | 释放末层 $T_{12}$ 跃升 +0.15 PESQ 与 +1.57 dB SI-SDR |
| **$T_{1\text{–}10}$ 8-bit + $T_{11\text{–}12}$ FP32 + $L$ FP32**（最终选型） | **65.5（68.7，-58%）** | **2.99**（50k）/ **3.16**（收敛） | 0.98（50k） | 19.62（50k） | 完整训练后比 FP32 小约 58%，PESQ 低 0.05。最终 STOI 与 SI-SDR 未报告 |
| **$T_{1\text{–}9}$ 8-bit + $T_{10\text{–}12}$ FP32 + $L$ FP32**（50k 步） | 74.6（78.2） | 3.04 | 0.98 | 20.10 | 继续上推收益递减 |

**每秒能解码多少音频？** 在 Samsung Galaxy S22 上，T-Mimi 解码器平均用 `4.4 ms` 生成 `80 ms` 音频，故 $\mathrm{RTF}=4.4/80=0.055$。CNN-Mimi 在窗口为 5 和 2 时分别用 `42.1 ms` 和 `18.0 ms`。以窗口 5 为基线，速度比为 $42.1/4.4\approx9.57$。这是分块解码的平均耗时，不含首包之前的全部工作。

论文 §4.2.3 说明，受卷积量化库限制，CNN-Mimi 对照没有采用同样的量化感知训练。因此，速度比同时受架构、精度和实现影响。要单独测出算子替换带来的收益，应固定精度、输入长度、线程数和设备温度，再分别计时。

Kawamura 等人的 **`BitTTS`**（`arXiv:2506.03515`，表 1）在改造的 JETS 系统上采用 1.58-bit 三值量化感知训练和权重索引。声学模型与声码器均量化时，体积从 `25.66 MB` 降至 **`4.39 MB`**，约缩减 83%。同一组自然度听测中，MOS 从 $3.75 \pm 0.09$ 降至 $3.09 \pm 0.11$。另一个缩减通道数的 32-bit 小模型占 `12.78 MB`，MOS 为 $1.20 \pm 0.04$。

> **🎧 现场试听对照（组 A · 2.56 s 多音节 WAV，16 kHz，增益 `1.0482`）**——独立于上表 24 kHz 论文集与 `E14-10` 0.512 s 玩具核：
>
> - **FP32 干净参考**：[ch13_ref_fp32_speech.wav](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav)（基准清脆谐波与 4.3–5.7 kHz 擦音）
> - **模拟混合精度（内 INT8 + 尾 FP32）**：[ch13_vocoder_mixed_int8_fp32tail.wav](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav)（SI-SDR **`38.63 dB`**，高频杂散 `-10.66 dB`）
> - **朴素全 INT4 声码器（反例）**：[ch13_vocoder_full_int4_buzz.wav](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav)（SI-SDR 崩至 **`10.10 dB`**，高频杂散飙至 **`+17.87 dB`**）
> - **对照方法**。先比较 `0.08～0.18 s` 和 `1.10～1.20 s` 的擦音起音，再听 `2.12～2.48 s` 的元音 `/o/`。若在元音中仍能听到蜂鸣，就不能把它都归为原有的高频擦音。三段都是合成探针。
> - **复算反例**。打开 [Lab 6 面板 A](../assets/readme/lab/lab06_quantization_vram_spatial.html)，选 7B 模型，主干和编码器均设为 INT8。只将声码器从混合精度切到 INT4，对照并发估算与 50k 步的 PESQ。两种配置的分差应为 `2.99 − 2.32 = 0.67`。

![图61 三子系统异构量化消融：LLM 词义盲点、音频编码器 W4A8/W4A4 与 T-Mimi 逐层混合精度对照](../figures/fig61_ch12_hetero_quant_tmimi.png)

按“左看 LLM 盲点 → 中看编码器激活红线 → 右看声码器双指标悬崖”三步读 **图 61**：

1. **先看左图 `(a)` LLM 词义盲点**：按本节表格口径，6-bit 精选分配的 FLEURS $\Delta\mathrm{chrF}$ 为 `-0.13`、7-bit 为 `-0.05`，两者 95% 区间都跨过 0；而 RAVDESS 情感在 6-bit 为 **`-3.71 pp`**（区间不含 0），7-bit 为 `-1.17 pp`（区间含 0）。可见文本分数无法替代情感探针。
2. **中图 (b) 是音频编码器的示意曲线**。沿横轴比较同一声学条件下字错率的变化，观察粗量化可能放大噪声影响的位置。`E14-09` 实际计算的是合成信号的量化误差和擦音变化，不能从该实验得到这两条 WER 曲线。验收时应使用同一批带转写的语音，固定解码和文本归一化规则。
3. **右图 (c)**。左轴为 24 kHz PESQ-WB，收敛时比较 FP32 与混合精度（3.21 与 3.16），50k 步时比较全 INT8 与全 INT4（2.74 与 2.32）。右轴仅画 `E14-10` 在 16 kHz、8192 个采样点上的三个模拟结果，依次为 41.54、37.33、12.45 dB。FP32 参考与自身比较无有效误差，故留空。

由此收束全书的**三子系统异构量化生产配比律**：

1. **Thinker LLM 骨干**：云端首选 **FP8 / INT8**，端侧可用 **AWQ / GPTQ INT4 / `Q4_K_M`**，但凡涉及情绪交互必须加跑副语言探针防词义盲点。
2. **Talker 与音频编码器**：优先 **FP16 / BF16 / FP8 / 动态 INT8**（QAT 下可至 `W4A8`），避免 `W4A4` 损伤高频擦音。
3. **神经编解码器解码端与声码器**：在完整 Omni 系统里其权重仅占 `1%～6%`，**生产默认保持 FP16 / FP32**；仅在极端手机内存受限时，方采取 `T-Mimi` 方案（内层 8-bit QAT + 贴近波形的末两层与线性头坚守 FP32）。

---

<a name="sec-14-4"></a>

## 14.4 `[★★ 进阶选读]` 少步流匹配蒸馏与长音频动态计算

即便做好了多阶段解耦与异构量化，实时语音与长音频全模态系统仍面临两座计算大山：其一是生成端流匹配与扩散声学模型每块往往需要 10～32 步数值积分（加上 CFG 翻倍即 20～64 次网络前向 NFE），拉高首包音频延迟；其二是理解端长音频在 25～50 Hz 帧率下每小时暴涨至 9 万～18 万 token，导致 Prefill $O(S^2)$ 算力与 KV 显存双双爆表。本节系统剖析 2025～2026 年的**少步流匹配蒸馏（1～4 NFE）**与**长音频动态计算（剪枝、合并与周期早退）**。

<a name="sec-14-4-1"></a>

### 14.4.1 少步流匹配与一致性蒸馏（1～4 NFE）：Consistency、Shortcut、MeanFlow 与 LSD

本节严格遵循全局符号 `N2`：以 $\tau \in [0, 1]$ 表示连续流时间，其中 $\tau = 0$ 为高斯先验噪声 $\mathbf{z}_0$、$\tau = 1$ 为目标音频潜表示 $\mathbf{z}_1$，并以 $\tau_{\mathrm{src}}, \tau_{\mathrm{dst}} \in [0, 1]$ 表示流映射与平均速度的起止流时刻，与离散声学帧步 $t$ 彻底区分。


第 8 章已证明，标准流匹配学习的是轨迹上每一点的**瞬时切向速度** $\mathbf{v}_\theta(\mathbf{z}_\tau, \tau) = \frac{\mathrm{d}\mathbf{z}_\tau}{\mathrm{d}\tau}$。如果把噪声到干净梅尔谱的演化想象成一段蜿蜒盘山公路，Euler 求解器就像司机蒙眼按当前车头方向直线猛踩油门：步长很小（16～32 步）时能贴着弯道绕到山顶；一旦强行砍成 2 步大跨度直冲，车子立刻冲出弯道撞向山谷——在听感上表现为共振峰严重偏移与发闷的空洞失真。

**少步蒸馏的核心思想极其统一**：不再让网络只报告“此刻车头朝哪”（瞬时速度），而是直接教会网络**“从起点 $\tau_{\mathrm{src}}$ 一步直抵终点 $\tau_{\mathrm{dst}}$ 的平均弦向量”**或**“两时刻直接流映射”**。

先看实验 `E14-12` 与 `E14-13` 的二维解析弯曲螺旋流玩具例：令起点 $\mathbf{z}_0 = [-1.2, 0.9]^\top$、吸引中心 $\mathbf{z}_{\mathrm{tgt}} = [1.0, 0.2]^\top$，螺旋角速度 $\omega = 2.4$、径向衰减 $1.6$，精确终点 $\mathbf{z}_1^* = [1.2321, -0.2042]^\top$。对比各求解器末端欧氏误差：

- **2 步朴素 Euler**：误差高达 **`2.99541`**，完全飞离目标流形。
- **16 步 Euler / 2 步中点法（RK2）**：误差分别降至 `0.13762` 与 `0.61617`，16 步中点法达 `0.007787`，但代价是 16～32 次前向计算。
- **1 步 LSD 流映射 / 2 步 MeanFlow 平均速度**：误差直接归零至 **`2.29e-16`** 与 **`5.55e-17`**（双精度机器零），且同步消除 CFG 的 $2\times$ 前向开销。

为何 2 步 Euler 的误差 `2.99541` 竟大于初始半径 `2.31`？对该特征值为 $-\lambda \pm \mathrm{j}\omega$ 的螺旋 ODE，精确半步（$h=0.5, \lambda=1.6, \omega=2.4$）按 $e^{-0.8}=0.449$ 收缩，而显式 Euler 单步放大因子 $|1 + h(-\lambda + \mathrm{j}\omega)| = \sqrt{(1-0.8)^2 + 1.2^2} = \mathbf{1.217 > 1}$，两步反而把半径撑大 $1.48\times$（精确解收缩至 $0.202\times$）；加密到 16 步（$h=1/16$）才将放大因子压回 $0.912 < 1$ 恢复稳定。

> **🎧 现场试听对照（组 C · 少步 ODE 蒸馏，16 kHz，共享增益 `0.5254`）**
>
> - **16 步中点 ODE 参考**：[ch13_ode_16step_reference.wav](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav)（5 个音节共振峰过渡清晰明亮）
> - **朴素 2 步 Euler（未蒸馏反例）**：[ch13_ode_2step_naive_euler_collapse.wav](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav)（潜轨迹误差 `4.3203`，SI-SDR 崩至 **`-2.74 dB`**）
> - **2 步 MeanFlow / 一致性蒸馏**：[ch13_ode_2step_meanflow_clean.wav](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav)（潜轨迹误差 **`0.0`**，SI-SDR **`43.26 dB`**，计算步数砍掉 $8\times$）
> - **精确听感锚点**：全段均匀排布 5 个音节（起止约 `0.08–2.41 s`，每音节 `~0.48 s`）。切换对比第 1、3 音节（`0.08–0.49 s` 与 `1.04–1.45 s`）的元音共振峰开口度——朴素 2 步 Euler 像把扬声器捂在厚棉被里般发闷走音，而 2 步 MeanFlow 与 16 步参考几乎完全重合。

#### 五大少步蒸馏数学族统一推导

2023～2026 年音频与语音领域的少步流/扩散蒸馏，可以收束为五步演化主线：一致性映射 → 拉直与 CFG 消除 → 步长自洽 Shortcut → 平均弦速度 MeanFlow → 无教师流映射 LSD。具体推导如下：

1. **一致性模型（Consistency Models）**：代表工作包括 CoMoSpeech（`2305.06908`）与 FlashSpeech（`2404.14700`），直接学习将同一条概率流 ODE 轨迹上任意时刻的 $\mathbf{z}_\tau$ 映射至终点的自洽函数 $f_\theta(\mathbf{z}_\tau, \tau)$，强制满足跨时刻一致与端点恒等边界：
   $$f_\theta(\mathbf{z}_\tau, \tau) = f_\theta(\mathbf{z}_{\tau'}, \tau') \quad \forall\,\tau,\tau' \in [0, 1], \qquad f_\theta(\mathbf{z}_1, 1) = \mathbf{z}_1 \tag{14-14}$$
   工程实现通过边界参数化 $f_\theta(\mathbf{z}_\tau,\tau) = c_{\mathrm{skip}}(\tau)\mathbf{z}_\tau + c_{\mathrm{out}}(\tau)F_\theta(\mathbf{z}_\tau,\tau)$（满足 $c_{\mathrm{skip}}(1)=1, c_{\mathrm{out}}(1)=0$）严格锁死端点恒等，并用指数滑动平均（EMA）目标网络 $\theta^-$ 稳定自洽训练。FlashSpeech 将潜在一致性训练与对抗损失结合，把零样本语音合成压至 **1～2 步**（较基线扩散提速约 $20\times$）。
2. **Rectified Flow 拉直与 CFG 消除蒸馏（如 VoiceFlow `2309.05027`、ZipVoice `2506.13053`）**：先通过重流配对 $(\mathbf{z}_0, \mathbf{z}_1)$ 把弯曲轨迹拉直，再按全局符号 `N5` 的形式 A（$w_{\mathrm{cfg}} \ge 1$，$w_{\mathrm{cfg}} = 1$ 退化为无引导条件速度）把教师网络两路前向算出的引导速度直接蒸馏进单路学生网络 $\mathbf{v}_\phi(\mathbf{z}_\tau, \tau, \mathbf{c}, w_{\mathrm{cfg}})$：
   $$\mathbf{v}_{\mathrm{cfg}}(\mathbf{z}_\tau, \tau, \mathbf{c}) = w_{\mathrm{cfg}}\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \mathbf{c}) - (w_{\mathrm{cfg}} - 1)\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \varnothing) \tag{14-15}$$
   [ZipVoice 表 II](https://arxiv.org/html/2506.13053v3)用 3 s 提示合成 10 s 语音。比较 F5-TTS（32 NFE）与 123M 的 ZipVoice-Distill（4 NFE），在 NVIDIA H20 上将两者的 RTF 相除，得到 $0.2958/0.0125\approx23.7$ 倍。换成 Xeon Platinum 8457C 单线程，表中数据给出 $37.284/1.2202\approx30.56$ 倍。论文相邻段写 32.6 倍，此处按表值复算。
3. **Shortcut 模型（Frans et al., `arXiv:2410.12557`）**：让速度场同时以当前流时刻 $\tau$ 与步长 $\delta$ 为条件，记作 $\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta)$。步长 $\delta \to 0$ 时退化为标准瞬时流匹配速度 $\mathbf{v}_\theta$；对有限步长 $\delta > 0$，施加一条极其简洁的**二元步长自洽约束**——跨一步 $2\delta$ 的平均速度等于连续两步 $\delta$ 的速度均值：
   $$\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, 2\delta) = \frac{1}{2}\Bigl[\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta) + \mathbf{s}_\theta\!\bigl(\mathbf{z}_\tau + \delta\,\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta),\; \tau + \delta,\; \delta\bigr)\Bigr] \tag{14-16}$$
   实验 `E14-13` 验证精确流场满足式 `(14-16)` 的残差严格为 **`0.0`**。
4. **MeanFlow 平均速度恒等式（Geng et al., `arXiv:2505.13447`）**：在进入高维雅可比-向量积（JVP）之前，**先用一维匀加速抛物线手算验算 MeanFlow 恒等式**：设轨迹 $z(\tau) = \tau^2$，瞬时速度为 $v(\tau) = 2\tau$。从起点 $\tau_{\mathrm{src}}$ 到终点 $\tau_{\mathrm{dst}}$ 的精确平均弦速度为 $u = \frac{\tau_{\mathrm{dst}}^2 - \tau_{\mathrm{src}}^2}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}} = \tau_{\mathrm{src}} + \tau_{\mathrm{dst}}$，它对起点的变化率 $\frac{\mathrm{d}u}{\mathrm{d}\tau_{\mathrm{src}}} = 1$。代入公式右侧检验：$v(\tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\cdot \frac{\mathrm{d}u}{\mathrm{d}\tau_{\mathrm{src}}} = 2\tau_{\mathrm{src}} + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\cdot 1 = \tau_{\mathrm{src}} + \tau_{\mathrm{dst}}$，与左侧平均速度 $u$ 严格相等！
   推广到高维：在 `N2` 前向流约定下，取 $\tau=0$ 为噪声、$\tau=1$ 为数据且 $\tau_{\mathrm{src}} \le \tau_{\mathrm{dst}}$，定义锚定于**下端点** $\mathbf{z}_{\tau_{\mathrm{src}}}$ 的精确平均速度 $\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) \triangleq \frac{1}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}}\int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}(\mathbf{z}_s, s)\,\mathrm{d}s$。改写为 $(\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\,\mathbf{u} = \int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}(\mathbf{z}_s, s)\,\mathrm{d}s$ 并沿前向流对下端点 $\tau_{\mathrm{src}}$ 求全导数——左侧套用乘积法则，右侧由微积分基本定理给出 $-\mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}})$：
   $$\begin{aligned}
   &{-}\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\,\frac{\mathrm{d}}{\mathrm{d}\tau_{\mathrm{src}}}\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) \\
   &\qquad = -\mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}), \\
   &\Longrightarrow\quad \mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) \\
   &\qquad = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\!\left(\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}\right)
   \end{aligned} \tag{14-17}$$
   上式空间项 $\frac{\partial\mathbf{u}}{\partial\mathbf{z}}\mathbf{v}$ 源自沿 ODE 特征线的链式法则 $\frac{\mathrm{d}\mathbf{z}_{\tau_{\mathrm{src}}}}{\mathrm{d}\tau_{\mathrm{src}}} = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}})$；训练时对右侧目标施加停止梯度 $\mathrm{sg}$，以回归损失 $\mathcal{L}_{\mathrm{MF}} = \|\mathbf{u}_\theta - \mathrm{sg}[\mathbf{v} + (\tau_{\mathrm{dst}}-\tau_{\mathrm{src}})\{\frac{\partial\mathbf{u}_\theta}{\partial\mathbf{z}}\mathbf{v} + \frac{\partial\mathbf{u}_\theta}{\partial\tau_{\mathrm{src}}}\}]\|_2^2$ 避免对 JVP 做二阶反向传播。**退化极限自检**：令 $\tau_{\mathrm{dst}} \to \tau_{\mathrm{src}}$，乘积项趋零，式 `(14-17)` 精确退化为标准瞬时流匹配 $\mathbf{u} = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}})$。训练收敛后，从噪声 $\mathbf{z}_0$ 出发只需单步前向即可生成目标潜表示 $\mathbf{z}_1 = \mathbf{z}_0 + \mathbf{u}_\theta(\mathbf{z}_0, 0, 1)$；而在原论文锚定上端点的反向流约定下，对 $\tau_{\mathrm{dst}}$ 求导使式 `(14-17)` 右侧翻为减号，对应反向一步采样 $\mathbf{z}_0 = \mathbf{z}_1 - \mathbf{u}_\theta(\mathbf{z}_1, 0, 1)$。实验 `E14-13` 用中心差分沿弯曲轨迹检验式 `(14-17)`，恒等式残差仅为 **`6.36e-11`**。
5. **平均速度与流映射**。式 `(14-17)` 的空间雅可比向量积 $\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v}$ 需要额外显存。`IntMeanFlow`（`2510.07979`）用教师速度的区间积分近似平均速度，省去 JVP。潜空间 MeanFlow（`2606.18072`）仍用 JVP 训练，一步生成波形时相对多步基线的 RTF 最高改善 `17×`。2B 自回归模型 `dots.tts`（`2606.07080`）采用含 CFG 的 MeanFlow 蒸馏。Boffi 等人的拉格朗日自蒸馏（LSD，`arXiv:2505.18825`）省去预训练教师和空间偏导，仍需对流映射 $\mathbf{X}_{\tau_{\mathrm{src}},\tau_{\mathrm{dst}}}$ 求目标时间偏导。
   $$\begin{aligned}
   \mathbf{u}_{\mathrm{int}}(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) &= \frac{1}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}}\int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_s, s)\,\mathrm{d}s, \\
   \frac{\partial}{\partial \tau_{\mathrm{dst}}}\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}) &= \mathbf{v}\!\left(\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}),\, \tau_{\mathrm{dst}}\right)
   \end{aligned} \tag{14-18}$$
   Kyutai 的 **CALM**（`arXiv:2509.06926`）与超轻量 **Pocket-TTS**（100M）借 LSD 在 M4 双核 CPU 上实现 **`6×` 实时**单步合成（详归第 17 章）。同谱系的 `Consistency FM`（`2407.02398`）、`Align Your Flow`（`2506.14603`）与分布匹配路线 `DMD2 / DMOSpeech 1 & 2`（`2405.14867`、`2507.14988`）汇总见下表（完整工程配置与复现脚本索引见 [HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)）。

| 代表系统 | 核验出处 | 核心少步蒸馏机制 | 目标步数（NFE） | 代表实测提速或延迟表现 |
|---|---|---|---|---|
| **CoMoSpeech / FlashSpeech** | `2305.06908` / `2404.14700` | 一致性蒸馏 / 潜在一致性 + 对抗训练 | 1～2 步 | 较扩散基线提速 `20×～150×` |
| **Consistency FM / Align Your Flow** | `2407.02398` / `2506.14603` | 直线流速度一致与连续时间流映射蒸馏 | 1～4 步 | 理论统一流拉直与跨步连续流映射 |
| **ZipVoice-Distill** | `arXiv:2506.13053` | Zipformer 向量场与 CFG 蒸馏 | 4 NFE | 相对 F5-TTS 的 32 NFE，H20 加速约 23.7 倍，单线程 Xeon 约 30.56 倍（表 II） |
| **DMD2 → DMOSpeech 1 / 2** | `2405.14867` / `2507.14988` | 分布匹配蒸馏，第二版用 GRPO 优化时长 | 常规学生 4 步 | [第二版教师引导](https://arxiv.org/html/2507.14988v1)先用教师约 6～14 步，再接学生 2～3 步，计时须覆盖两段 |
| **IntMeanFlow / Latent MeanFlow** | `2510.07979` / `2606.18072` | 免 JVP 积分均值速度 / 潜空间 1 步声码器 | **1～3 步** | 前者免 JVP，后者的 RTF 相对多步基线最高改善 **`17×`** |
| **CALM / Pocket-TTS** | `2509.06926` / `2505.18825` | 连续 VAE + 小型 MLP 拉格朗日自蒸馏（LSD） | **1～少步** | 100M 在 M4 双核 CPU 达 **`6×` 实时**、`~200 ms` TTFA |


![图62 少步流匹配蒸馏在 1–32 NFE 下的质量保持曲线与流式实时率 RTF / RTFx 加速对照](../figures/fig62_ch12_fewstep_distill_nfe.png)

按“左看质量保持拐点 → 右看实时率红线 → 锁死 2–4 NFE 生产甜点区”三步读 **图 62**：

1. **先看左图 `(a)` 质量保持曲线（`↖ 步数越少质量越高`）**：红点线（标准 OT-CFM + CFG）必须推到 `16–32 NFE` 才能越过准无损线（`UTMOS ≈ 4.05` 示意参考），一降到 `2 NFE` 听感立刻暴跌至 ~2.6；而蓝/绿实线（`IntMeanFlow / Latent MeanFlow` 与 `Kyutai LSD`）在绿色阴影 `生产甜点区 (2–4 NFE)` 内便紧贴准无损线上方，用少 8 倍的步数稳住音质。
2. **再看右图 `(b)` 流式实时率账本（`E14-13` 核算，3.2 ms/NFE ÷ 80 ms 帧移）**：虚线 `RTF = 1.0` 上方的淡红阴影是**无法实时禁区**。最右红柱 `16 步 + CFG = 32 NFE` 耗时 `102.4 ms`，$\mathrm{RTF} = \mathbf{1.28} > 1$（仅 `0.8×` 实时，必然卡顿）；压至 `4 NFE` 降到 `0.16`（`6.2×` 实时），`2 NFE` 降到 **`0.08`**（`12.5×` 实时），`1 NFE` 更是压至 **`0.04`**（`25.0×` 实时，相对 32 NFE 提速 **`32.0×`**）。
3. **联立两图的工程取舍**：左图展示 1 NFE 在复杂声学上仍有微弱掉点，右图证明 `2–4 NFE` 已拥有超过 `6×–12×` 实时裕度，因此二者交集 **`2–4 NFE`** 是生产级少步流匹配的最佳甜点区。

> **本节失效边界**：1 步蒸馏对教师轨迹弯曲度与高频随机纹理极为敏感；在强背景音效、宽带摩擦音与多人复杂声学场景下，1 步生成易出现高频发哑或微弱金属平滑感，生产环境常取 **2～4 步（2～4 NFE）** 作为音质与延迟的最佳甜点区。

<a name="sec-14-4-2"></a>

### 14.4.2 长音频动态 token 剪枝与周期早退：`Triage`、`AudioTETRIS`、`SPAR-K` 与 `AudioKV`

在语音理解、会议纪要与全双工视频通话中，音频流包含大量静默、稳定拖长元音与平稳底噪。即便编码器已降采到 25～50 Hz，1 小时音频仍会产出 90,000～180,000 个音频 token，迅速拖垮 LLM 的 $O(S^2)$ Prefill 延迟与 KV 显存。2026 年的动态计算沿**时间轴（削减序列长度 $S$）**与**深度轴（削减层数 $L_{\mathrm{lyr}}$ 与浅层 KV）**两条正交主轴并行破局：

1. **时间轴 · LLM 前闭式线性剪枝——`Triage`（Park et al., `arXiv:2609.38878`）**：每个音频 token 在 LLM 内部跨层汇聚后的注意力重要度 $a_t$，可直接由编码器输出 $\mathbf{h}_t$ 经极简线性映射预测。在少量无标注校准音频上解一次闭式岭回归，即可在**进入 LLM Prefill 之前**按留存率 $\rho_{\mathrm{keep}}$ 筛掉冗余 token：
    $$\mathbf{w}^* = \bigl(\mathbf{H}^\top \mathbf{H} + \lambda \mathbf{I}\bigr)^{-1}\mathbf{H}^\top \mathbf{a}, \qquad \hat{a}_t = \mathbf{h}_t^\top \mathbf{w}^*, \qquad \Delta \mathrm{FLOP}_{\mathrm{attn}} = 1 - \rho_{\mathrm{keep}}^2 \tag{14-19}$$
    **论文结果**。Triage 报告 Qwen2.5-Omni-3B 的有效音频窗口从 22 分钟扩至 62 分钟。实现时在设计矩阵中拼接一列不加岭惩罚的截距项 $[\mathbf{H}, \mathbf{1}]$。

    **教学模拟**。`E14-14` 使用合成标签，留存 79.38% 的模拟重要度。固定 token 容量下，窗口估计为 22/0.355≈61.97 分钟。

2. **音频过渡与剪枝**。`AudioTETRIS`（`arXiv:2610.13600`）从编码器的相邻帧特征变化构造声学先验，再与解码器注意力融合，分阶段选择 token。均匀抽帧容易跳过短暂的辅音爆发。为单独观察这种风险，式 `(14-20)` 只把当前帧到左右邻帧的距离相加。
   $$g_t = \bigl\|\mathbf{h}_t - \mathbf{h}_{t-1}\bigr\|_2 + \bigl\|\mathbf{h}_{t+1} - \mathbf{h}_t\bigr\|_2 \tag{14-20}$$
   论文表 1 中，Qwen2-Audio-7B 剪掉 75% 音频 token 后，LibriSpeech 的 WER 从 4.61% 升至 8.50%，IEMOCAP 的准确率从 55.11% 升至 55.34%。实验 `E14-15` 只模拟 120 帧中的 10 处辅音爆发。同样剪掉 75%，均匀四倍抽帧找回 30.0% 的爆发，保留 31.62% 跳变能量。按式 `(14-20)` 筛选则找回 100.0%，保留 88.09% 跳变能量。同方向的问题感知剪枝（`AudioScorer` `2610.26258`）、分阶段合并剪枝（`RAMP`）与音画协同延迟剪枝（`A-PACK` `2608.08794`）详见 [HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)。
3. **早退与缓存预算**。`SPAR-K`（`arXiv:2603.09215`）让多数语音位置在中间层 $L_{\mathrm{exit}}$ 退出，每隔 $P$ 个位置运行全部 $L_{\mathrm{lyr}}$ 层以缓解分布偏移。`AudioKV`（`arXiv:2604.06694`）根据语音识别对齐统计把缓存预算优先分给关键注意力头，再对重要性分数做谱平滑。下式用简化模型演示早退误差与缓存占用。右式用浅、深两组保留率 $\rho_{\mathrm{sh}}$ 和 $\rho_{\mathrm{dp}}$ 代替逐头分配。
   $$e_t = \begin{cases}
   \kappa_{\mathrm{ref}}\, e_{t-1}, & t \equiv 0 \pmod{P} \text{ (full refresh)}, \\
   \lambda_{\mathrm{kv}}\, e_{t-1} + \delta_{\mathrm{sh}}, & \text{otherwise (exit at } L_{\mathrm{exit}}\text{)},
   \end{cases} \qquad
   \frac{M_{\mathrm{AudioKV}}}{M_{\mathrm{full}}} = \frac{L_{\mathrm{sh}}\rho_{\mathrm{sh}} + (L_{\mathrm{lyr}} - L_{\mathrm{sh}})\rho_{\mathrm{dp}}}{L_{\mathrm{lyr}}} \tag{14-21}$$
   其中 $\lambda_{\mathrm{kv}}$ 为单步漂移衰减系数、$\delta_{\mathrm{sh}}$ 为浅层早退单步漂移注入量、$\kappa_{\mathrm{ref}}$ 为全层刷新后的残余保留系数，$L_{\mathrm{sh}}$ 为浅层组层数。实验 `E14-16` 取 $\lambda_{\mathrm{kv}} = 0.94$、$\delta_{\mathrm{sh}} = 0.06$、$\kappa_{\mathrm{ref}} = 0.08$（满足 $\delta_{\mathrm{sh}}/(1 - \lambda_{\mathrm{kv}}) = 1.0$），模拟 32 层主干在 120 帧流式解码下的漂移与开销（$L_{\mathrm{exit}}=16, P=4$）：朴素连续早退的峰值声学漂移一路攀升至 **`0.9994`**，而 `SPAR-K` 周期刷新把峰值漂移钳位在 **`0.1815`**（压低 **`5.51×`**），同时仍省下 **`37.5%`** 层计算量；按两组预算估算（前 $L_{\mathrm{sh}}=12$ 层保留 25%、后 20 层保留 60%），16K 上下文 KV 显存从 `2048.0 MiB` 缩至 **`960.0 MiB`**（节省 **`53.12%`**）。

   对周期 $P$ 刷新前的 $P-1$ 步浅层递推求和，可得精确峰值漂移闭式解 $e_{\mathrm{peak}} = \frac{\delta_{\mathrm{sh}}(1 - \lambda_{\mathrm{kv}}^{P-1})}{(1 - \lambda_{\mathrm{kv}})(1 - \kappa_{\mathrm{ref}}\lambda_{\mathrm{kv}}^{P-1})} = \frac{1 - 0.94^3}{1 - 0.08\times 0.94^3} = \mathbf{0.18147} \approx 0.1815$，远低于连续早退不动点 $\delta_{\mathrm{sh}}/(1 - \lambda_{\mathrm{kv}}) = 1.0$。

![图63 时间轴动态 token 剪枝（AudioTETRIS / Triage）与深度轴周期早退（SPAR-K）对照](../figures/fig63_ch12_dynamic_token_pruning.png)

按“左看时间轴剪枝分叉 → 右看深度轴周期锯齿 → 合看两轴正交叠加”三步读 **图 63**：

1. **图 63(a)** 在剪枝 75% 处比较示意性的代理准确率。三条曲线均从 76.5% 出发。均匀降采样降至 48.2%（下降 28.3 个百分点），Triage 降至 73.9%（下降 2.6 个百分点），AudioTETRIS 降至 74.8%（下降 1.7 个百分点）。
2. **右图 (b) 的周期早退**。按 `E14-16` 的递推式模拟 120 帧，在 12.5 Hz 下对应 9.6 秒。连续早退的漂移达到约 `0.999`。每 $P=4$ 帧运行一次完整的 32 层后，模拟漂移峰值为 `0.1815`，累计层执行次数减少 `37.5%`。层数节约量不能直接换算成墙钟加速，漂移分数也不能替代听评。
3. **联立两轴**：时间轴剪枝砍长度 $S$、深度轴 `SPAR-K` 砍层数 $L_{\mathrm{lyr}}$、再叠加 `AudioKV` 压历史显存，三条路径互不冲突，可按长音频理解或流式语音生成场景灵活组合。

> **本节失效边界**：`Triage` 属于查询无关的预剪枝，遇到事后才提问的微弱背景音线索可能提前丢弃，须改用查询感知的 `AudioScorer` 或延迟剪枝 `A-PACK`；`AudioTETRIS` 的相邻帧跳变 $g_t$ 对脉冲型非语音咔哒声高度敏感，却可能漏保平滑起伏的声调 $f_0$ 滑音。

---

<a name="sec-14-5"></a>

## 14.5 端侧与边缘全模态部署：运行时栈、滑动 KV 平移与异构芯片现实

把全模态实时语音交互塞进笔记本、手机、车载座舱甚至浏览器标签页，面对的不再是 80 GiB HBM3 的云端机柜，而是 4～16 GiB 统一内存、无独立显卡甚至仅有几瓦热设计功耗的移动 SoC。本节剖析端侧全模态运行时的核心架构（以 `llama.cpp-omni` 为标杆）、主流端侧推理框架选型，以及 Apple Silicon、Qualcomm Hexagon 与 NVIDIA Jetson 三类芯片的真实部署陷阱。

<a name="sec-14-5-1"></a>

### 14.5.1 `llama.cpp-omni` 架构剖析：五 GGUF 拆分、三线程异步流水与滑窗 KV + RoPE 平移

开源端侧全模态运行时 **`llama.cpp-omni`** 是 OpenBMB 基于上游 `llama.cpp`（主干经 **`libmtmd`** 与 `llama-tts` 支持音视频理解及发声）面向 MiniCPM-o 4.5 深度扩展的纯 C++/ggml 全双工引擎。其 `tools/omni/` 下 C++ 源码的逐文件行号导读统一归口研究手册 [**HB-04**](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)，本节聚焦其普适系统架构与核心数学机制：

1. **五 GGUF 模块化切分 + 独立 Token2Wav**：将整块 PyTorch 权重外科手术式拆解为五个独立量化与调度的 GGUF 文件——① **VPM**（SigLIP2 视觉编码器 + Resampler）、② **APM**（Whisper-medium 听觉编码器 + 16 kHz 流式梅尔前端 + 音频投影器）、③ **LLM**（Qwen3-8B 主干，可独立选 `Q8_0` 或 `Q4_K_M` 量化）、④ **TTS**（20 层 768 维声学 LM，保持 FP16）与 ⑤ **Projector**（2 层 `4096 → 768 → 768` 隐状态桥接 MLP）；声学波形合成段由纯 C++/ggml 实现的 CosyVoice2 **Token2Wav**（因果条件流匹配 DiT + HiFT）接管，采用 **28 token 滑动窗（25 主 token + 3 token 前瞻，对应 25 Hz 下 `120.0 ms` 算法前瞻）** 逐块吐出 24 kHz 波形。这种切分天然落地了 §14.3 图 126 的三子系统异构量化律。
2. **三线程异步流水线**：运行时拆出三条并行线程——`llm_thread` 消化实时音视频嵌入并流式生成文本与隐状态、`tts_thread` 经 Projector 接收隐状态并每凑齐 25 个声学 token 打包投递、`t2w_thread` 异步把 25 token 微块合成为波形，辅以线程安全异步队列（互斥锁与条件变量）与原子打断信号 `break_event`。设三阶段单轮耗时分别为 $T_{\mathrm{LLM}}, T_{\mathrm{TTS}}, T_{\mathrm{T2W}}$，串行整轮耗时与三线程稳态吞吐增益满足：
   $$T_{\mathrm{serial}} = T_{\mathrm{LLM}} + T_{\mathrm{TTS}} + T_{\mathrm{T2W}}, \qquad T_{\mathrm{pipe}} = \max\!\bigl(T_{\mathrm{LLM}},\, T_{\mathrm{TTS}},\, T_{\mathrm{T2W}}\bigr), \qquad G_{\mathrm{pipe}} = \frac{T_{\mathrm{serial}}}{T_{\mathrm{pipe}}} \tag{14-22}$$
3. **CoreML Apple 神经引擎（ANE）异构卸载**：在 macOS / iOS 上，将 FP16 视觉编码器 VPM + Resampler 编译为 `.mlmodelc` 卸载到低功耗 ANE，而把带宽敏感的 LLM、TTS 与 Token2Wav 留在 Metal GPU 上并行运转。实机测试下，整套 9B 全模态系统可在 **Apple M4 Max 上实现 `< 650 ms` 端侧响应、在 RTX 4090 上实现 `< 550 ms` 响应**，完整端侧内存稳定在 `12 GiB` 以内（RTX 4090 上 INT4 相对 BF16 将 LLM 吞吐由 `154.3` 推升至 `212.3 tok/s`）。

#### 滑动窗口 KV 驱逐滞回与 RoPE 后缀位置平移（8 槽微演练 + 精确证明）

在持续数十分钟的端侧全双工通话中，如果放任 KV 缓存无限增长，几分钟就会撑爆设备内存；而如果达到上限后每来 1 个 token 就驱逐 1 个，又会频繁触发内存搬移抖动。`llama.cpp-omni` 采取**双水位滞回驱逐 + 单元级清理 + RoPE 后缀左移**：永久锁住最前端的系统提示与音色锚点 $N_{\mathrm{keep}}$ 个 token；每当 $n_{\mathrm{past}}$ 超过高水位 $H_{\mathrm{hi}} = 4000$，一次性驱逐最老的若干整秒单元（总计 $N_{\mathrm{disc}}$ 个 token）直至回落到低水位 $H_{\mathrm{lo}} = 3500$ 以下。

**先用 8 槽微型缓存一眼看懂为何必须执行 RoPE 后缀左移**：设系统锚点占槽位 `[0, 1]`（$N_{\mathrm{keep}}=2$），当前已存 `[0..7]` 共 8 个 token。现在驱逐最老的 3 个非系统 token `[2, 3, 4]`（$N_{\mathrm{disc}} = 3$），幸存后缀 `[5, 6, 7]` 搬到物理槽 `[2, 3, 4]`，紧接着新查询 token（原全局编号 `m=8`）按新槽位 `m' = 8 - 3 = 5` 进入：

| 槽位状态对比 | 物理槽位 `[0..4]` 中存放的原 token | 幸存 token 6 携带的 RoPE 角度编号 | 新查询（`m'=5`）与原 token 6 的相对距离 | 几何后果 |
|---|---|---|---|---|
| **驱逐前（完整 8 槽）** | `0, 1, 2, 3, 4, 5, 6, 7` | `n = 6`（查询 `m = 8`） | `m - n = 8 - 6 = +2` | 正常因果过去第 2 步 |
| **漏做 RoPE 左移（反例）** | `0, 1, 5, 6, 7` | **仍锁死在旧 `n = 6`** | **`m' - n = 5 - 6 = -1`** | **相对距离反号变“未来”，相位崩塌！** |
| **执行后缀左移 `-3`（正确）** | `0, 1, 5, 6, 7` | **左移为 `n' = 6 - 3 = 3`** | **`m' - n' = 5 - 3 = +2`** | **相对距离分毫不差，无缝衔接！** |

把这张 8 槽小表的直觉写成严密证明：利用二维旋转群的正交性质 $\mathbf{R}(\theta_1)^\top \mathbf{R}(\theta_2) = \mathbf{R}(\theta_2 - \theta_1)$（第 0 章 §0.2.5），对幸存后缀全部键向量左乘逆旋转矩阵 $\mathbf{R}(-N_{\mathrm{disc}})$，即 `llama.cpp` 的 `llama_memory_seq_add(..., -N_disc)`（旧版别名 `kv_cache_seq_add`），新查询 $m' = m - N_{\mathrm{disc}}$ 与幸存键 $n' = n - N_{\mathrm{disc}}$ 的注意力点积满足精确不变性：

$$\begin{aligned}
\bigl\langle \mathbf{R}(m - N_{\mathrm{disc}})\mathbf{q},\; \mathbf{R}(n - N_{\mathrm{disc}})\mathbf{k} \bigr\rangle
&= \mathbf{q}^\top \mathbf{R}(m - N_{\mathrm{disc}})^\top \mathbf{R}(n - N_{\mathrm{disc}})\,\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}\bigl((n - N_{\mathrm{disc}}) - (m - N_{\mathrm{disc}})\bigr)\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}(n - m)\,\mathbf{k} = \bigl\langle \mathbf{R}(m)\mathbf{q},\; \mathbf{R}(n)\mathbf{k} \bigr\rangle
\end{aligned} \tag{14-23}$$

**数值验证（实验 `E14-17`）**：向系统提示 $N_{\mathrm{keep}} = 256$、高水位 $4000$、低水位 $3500$ 的滑动窗口连续送入 45 个实时 1 秒多模态单元（每单元 100 token），系统精准触发 **2 次滞回驱逐**，累计清理 `1200` 个过期 token，终态 $n_{\mathrm{past}} = \mathbf{3556}$ 稳定落在安全区间内。

在 64 维随机向量上检验 $m=3850, n=3610, N_{\mathrm{disc}}=600$：执行式 `(14-23)` 后缀左移后的点积误差仅为 **`4.09e-13`**（机器浮点零）；若漏做平移，相位空洞偏差暴增至 **`2.6508`**，直接诱发长对话胡言乱语或复读死循环。

![图127 llama.cpp-omni 三线程异步流水线甘特图与 4000/3500 双水位滑动 KV + RoPE 坐标平移](../figures/fig127_concept_llamacpp_omni_sliding_kv.png)

按“左看三线程重叠压节拍 → 右看双水位防爆内存与 RoPE 左移 → 联动图 126 看异构位宽”三步读 **图 127**：

1. **先看左栏 `(a)` 三线程异步流水线与重叠甘特图**：顶部串联 `Thread 1 LLM 主干 (240 ms) → Q1 文本 → Thread 2 TTS Talker (140 ms) → Q2 码本 → Thread 3 Token2Wav (110 ms)`。下方甘特图直观展示并发重叠威力：若串行执行，每轮须等 `240 + 140 + 110 = 490 ms`；三线程异步流水后，稳态节拍由最慢级 `max = 240 ms` 决定，吞吐跃升 **`2.042×`**（`E14-18`），实测 M4 Max 首包 `< 650 ms`、RTX 4090 `< 550 ms`（图 127 示意 `LLM Q4_K_M / Talker Q8 / 声码 F16`，默认 TTS 为 FP16）。
2. **再看右栏 `(b)` `4000 → 3500` 双水位滑动 KV 与 RoPE 左移**：① 一旦触达高水位 `4000 token`，锁死前缀 `Sink 锚点 [0..63]`，一次性驱逐最旧窗口 `[64..563]`（`500` 槽）；② 对保留后缀 `[564..3999]` 执行 `llama_memory_seq_add(..., -500)`，新坐标无缝左移回 `[64..3499]` 并腾出 `+500` 空闲槽。注：图中 `64 / 500` 为概念示意，`E14-17` 按整秒 100-token 单元实算采用 $N_{\mathrm{keep}}=256$ 与 `600` 槽整单元驱逐。
3. **关键设计哲学**：滞回双水位避免每步拷内存，锚点防忘人设，RoPE 左移守住相对相位连续——三者缺一不可。

<a name="sec-14-5-2"></a>

### 14.5.2 移动、桌面与浏览器端侧选型决策卡与生态锚点

面对二十余种端侧框架与微型模型，初学者最迫切的问题是：**“手里是 MacBook、手机、嵌入式板卡还是浏览器，第一步到底选哪一套？”** 先看下表四行硬件选型决策卡（完整框架清单、编译参数与 20+ 模型生态详表统一归档于 [**HB-04**](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md)）：

| 目标端侧硬件 | 首选端侧推理栈 | 常见活跃内存红线 | 第一必避工程陷阱 |
|---|---|---|---|
| **MacBook / Apple Silicon**（16–64 GiB 统一内存） | `llama.cpp-omni`（Metal+ANE）、`mlx-audio`、`moshi-mlx`、`whisper.cpp` | 4–12 GiB（9B 全双工 `<12 GiB`） | **ANE 4-bit 回退**：苹果神经引擎偏好 FP16/INT8，INT4 易静默回落 GPU |
| **Android / iOS 手机** | **LiteRT-LM**、**ExecuTorch**、**MNN**、`sherpa-onnx` | 随芯片、可用内存、模型和上下文长度实测 | 核查 STFT、梅尔变换及主干的实际执行后端，计入跨设备拷贝 |
| **树莓派 / Jetson Orin / 工业边缘** | `sherpa-onnx`（纯 CPU/边缘 NPU）、`TRT-LLM`（Jetson Orin） | 0.25–8 GiB（Orin Nano 限 `≤4B`） | 功耗包络与显存双约束：Orin Nano 8 GiB 难塞 9B 全模态，须退选 `≤4B` |
| **纯浏览器标签页（零服务端隐私）** | **Transformers.js + ONNX Runtime Web + WebGPU**（降级 WASM） | `≤1–2 GiB`（浏览器标签页配额） | 首次冷启动模型下载大，须用 IndexedDB 本地缓存 + 量化 Q8 ONNX |

同一版本号也可能对应不同的构建产物。例如 [LiteRT-LM 0.20.2](https://github.com/google-ai-edge/LiteRT-LM/releases/tag/v0.20.2) 修复了在 Apple Silicon 上从开源代码构建 Gemma 4 时的 Metal 着色器编译问题。部分预编译包在 0.20.1 已包含修复。复现时应记录设备、后端和安装来源，先检查各算子实际落在哪个处理器，再解读时延。

- **手机原生多模态标杆**：**Gemma 3n**（E2B/E4B）借 MatFormer 与逐层嵌入 PLE 卸载把活跃内存压到 `1.5–3.0 GiB`（`E14-18` 核算 E4B 占 `2.726 GiB`）；全面 **Apache-2.0** 的 **Gemma 4**（`arXiv:2607.02770`）须特别留意模态边界——仅 `E2B`、`E4B` 与 `12B Unified` 支持原生音频，`26B-A4B / 31B` 仅为图文模型。
- **超轻量离线 TTS 锚点**：**Kokoro-82M**（Apache-2.0，浏览器 WebGPU 即可跑 24 kHz）、**Kyutai Pocket-TTS**（100M 连续 CALM+LSD，M4 双核 CPU `6×` 实时、`~200 ms` TTFA）、**Supertonic-3**（`2503.23108`，99M 无 G2P 流匹配，M4 Pro `167×` 实时）与 **KittenTTS v2**（Pico 7M 仅需 `38–48 MiB`）。
- **超轻量离线 ASR 与音效锚点**：**Moonshine Tiny**（27M，摆脱 Whisper 30 s 补零，TTFT `~50 ms`）、**SenseVoice-Small**（234M，Apple ANE/GPU `299×–382× RTFx`）、**Parakeet-TDT-0.6B**（160 ms 原生流式），以及 Arm 移动端音效生成 **Stable Audio Open Small**（341M）与 **Liquid AI LFM2/3-Audio**。
- **跨平台语音工具底座**：**`whisper.cpp`**、**`faster-whisper`**（CTranslate2 INT8）、**`sherpa-onnx`**（覆盖 12+ 语言与国产边缘 NPU）与 **Alibaba MNN**（手机端原生跑 Qwen2.5/3-Omni）。

> **端侧与 Serving 四层商业许可雷区警示（完整 `L01–L25` 审计见[第 15 章 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5)与 [`HB-06 §3.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）**
>
> - **`Higgs Audio v2 / v3`（`L16`）**：v2 限 `≤10 万` 年活；v3 权重仅限研究/非商用及署名创作者授权，商业托管须另签许可。
> - **`KittenTTS v2` 与 `Supertonic-3`（`L22`）**：代码虽为 Apache-2.0/MIT，但权重分别受 Stellon Community License 与 BigScience Open RAIL-M 限制。
> - **`Kyutai Pocket-TTS`（`L22` / `L13`）**：代码 MIT，权重为门控 **`CC-BY-4.0`**（商用洁净，需 `HF_TOKEN` 并履行署名）。
> - **`Liquid AI LFM2 / 3-Audio`（`L15`）与 `Stable Audio Open Small`（`L17`）**：免费商用分别设机构年营收 **`≤1,000 万美元`** 与 **`<100 万美元 ARR`** 上限。

<a name="sec-14-5-3"></a>

### 14.5.3 异构端侧芯片部署现实与工程约束

端侧部署成败往往取决于算法与芯片微架构的匹配度。下表总结三大主流边缘加速器的真实瓶颈与避障策略：

| 端侧硬件平台 | 主力软件栈 | 音频 / 全模态核心优势 | 真实瓶颈与高频工程陷阱 |
|---|---|---|---|
| **Apple Silicon**（M/A 系列 Metal + ANE） | `MLX`、`llama.cpp`（Metal）、CoreML、Rust Candle | 统一内存零拷贝消除多阶段传输停顿；ANE 极低功耗适合全天候常驻 VAD / ASR / 视觉 ViT 卸载 | **ANE 4-bit 回退陷阱**：苹果神经引擎高度偏好 FP16 / INT8，**INT4 权重往往静默回退到 Metal GPU**；CoreML 需静态或分桶固定张量形状 |
| **Qualcomm Hexagon NPU**（骁龙手机/PC） | Qualcomm QNN SDK（HTP）、LiteRT、ExecuTorch QNN Delegate | HMX 矩阵引擎对 INT8 与 W8A16 Conformer/USM 编码器及量化 LLM 解码提供极高能效比（TOPS/W） | **前端算子缺位**：STFT、梅尔滤波器组等 DSP 算子常无原生 NPU 支持，须异构回落 CPU；全模态需手工切分子图并严格对齐静态维度 |
| **NVIDIA Jetson Orin**（Nano / NX / AGX） | JetPack、TensorRT、TensorRT-LLM、Triton | 与云端完全同源的 CUDA / TensorRT 工具链，支持动态形状、FP16/INT8/FP8 及 GPU 端频谱计算 | 功耗包络高（7～60 W vs. 手机 NPU 2～5 W）；Orin Nano 8 GiB 须限制在 $\le 4\mathrm{B}$ 量化模型（如 Gemma 3n E4B），7B～9B 完整全模态需 AGX Orin（32/64 GiB） |

![图64 端侧与边缘全模态部署内存占用与延迟全景及 llama.cpp-omni 双水位滑窗 KV 锯齿控制](../figures/fig64_ch12_edge_llamacpp_ram_latency.png)

按“左图按内存/延迟定档位 → 右图看双水位锯齿防长聊 OOM → 核对跨章速率口径”三步读 **图 64**：

1. **先看左图 `(a)` 内存 vs. 延迟全景（`↙ 左下更轻更快`）**：横轴三条垂直虚线划出三道真实设备墙（`手机 4 GiB 线`、`Orin Nano 8 GiB`、`端侧 16 GiB 线`）。最左下角是仅占 `0.064 GiB`（`65.5 MiB`）、延迟 `4.4 ms` 的 `T-Mimi` 手机声码器与 `0.25 GiB / 200 ms` 的 `Pocket-TTS`；中段 `2.2–3.1 GiB` 区间坐落着手机端全模态 `Gemma 3n`（E4B 端到端 `260 ms`）与 `Gemma 4`（`290 ms`，注：第 15 章场景表引用的是轻量 E2B 单块响应 `49–55 ms` 口径）；最右侧 `9.8–10.6 GiB` 则是桌面级 9B 全双工 `llama.cpp-omni`（RTX 4090 `520 ms` / M4 Max `620 ms`）。
2. **再看右图 `(b)` `llama.cpp-omni` 双水位滑窗 KV 锯齿控制**：在持续 600 秒（10 分钟）端侧对话中，红虚线（无滑窗淘汰）一路线性冲破 `10,000 token` 触发 OOM；绿实线则在每次触及高水位 **`4000 tok`** 时立刻驱逐最旧 `500` 槽并执行 RoPE 后缀左移，稳稳回落到低水位 **`3500 tok`**，形成稳定锯齿从而支撑无限时长对话。
3. **速率口径提示**：右图 `(b)` 模拟纯语音流式对话（约 `17 tok/s`，约第 220 秒首次触顶），而在 `E14-17` 同时接入 64 视觉 + 25 音频 + 11 文本的多模态 1 秒单元（`100 tok/s`）时，仅 38 秒就会触发首次 `4000 → 3500` 锯齿——物理机制完全相同，只是视频流把锯齿周期压密了 6 倍。

若需直接运行云端 FP8 服务与端侧量化回退命令，涵盖 `vLLM-Omni` FP8 + Prometheus TTFA 探测、`SGLang-Omni` RadixAttention FP8、`llama.cpp-omni` 五 GGUF 与 `sherpa-onnx` CPU 回退，请配合操作 Layer-2 实战手册 [**手册 07（HB-07）工坊 2 §3.4**](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

<a id="omni-mini-9a"></a>

> **🔧 Omni-Mini 零 GPU 贯通站 9a / 9（Day 13 · 帧移口径流式 RTF 与三子系统异构量化预算）**
> 承接 [站 8b](13_audio-reinforcement-learning.md#omni-mini-8b)，配合浏览器 [Lab 06](../assets/readme/lab/lab06_quantization_vram_spatial.html) 交互验算显存与位宽，用纯 NumPy 锁死“单步耗时必除帧移 $D_{\mathrm{hop}}$”红线与主干/编码器/声码器异构量化信噪比（代码包 `ch13`）。
>
> - **一键核验参考解**：`python3 -m codes.chapters.ch13.chapter13_experiments --exercise E14-04` 与 `--exercise E14-07`
> - **零泄露动手填空**：补全 `codes/chapters/ch13/student/stubs.py` 中的 `todo_e13_04_hop_normalized_rtf` 与 `todo_e13_07_hetero_quant_sqnr`，运行 `--mode student --check-student`。
> - **下一站衔接**：抵达收官站 [第 15 章 · 站 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b)，完成评测红线复核与四层商用许可证签收。

---

<a name="sec-14-6"></a>

## 14.6 失效边界、8 段确定性试听音频与 18 道零 GPU 练习（E14-01 ～ E14-18）

<a name="sec-14-6-1"></a>

### 14.6.1 全章核心机制失效边界总表

下表收束本章五大工程模块的一句话可证伪失效边界与直接替代方案，供上线容量评审与压测排障速查：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|---|
| **Roofline 带宽上限与 $\overline{\mathrm{RTF}}$ 验收** | 启用 CUDA Graph 且显存未触顶的稳态负载 | 平均 $\mathrm{RTF} < 1$（如 `0.91`）遇单块调度尖峰仍会触发连续卡顿；仅看 $\mathrm{TTFB}$ 会被 44 字节 WAV 文件头蒙蔽数百毫秒 | 强制监控 p95/p99 $\mathrm{TTFA}$、$\mathrm{ICL}$ 抖动与零卡顿 $\mathrm{Goodput}_{\mathrm{SLO}}$，并核算 $\min(C_{\max}^{\mathrm{BW}}, C_{\max}^{\mathrm{VRAM}})$ |
| **单卡串行共置或失衡 SM 切分** | 极低并发（$C=1\text{–}2$）测试环境 | 单卡串行共置 LM 与声码器在高并发下因队头阻塞令 p99 吞吐腰斩；过窄的 Codec 分区（如 116/16 SM）会诱发声码器饥饿 | 百亿集群走 `vLLM-Omni`/`SGLang-Omni` 跨卡解耦；单卡部署采用 `VoxServe` 平衡 SM 切分（如 100/32 SM）+ 满卡紧急抢占车道 |
| **全模型统一低位宽，只测文本** | 文本对照只能检验部分能力 | 6-bit 骨干实验中情感下降 `3.71` 个百分点。T-Mimi 在 50k 步时全 4-bit 和混合精度 PESQ 分别为 `2.32` 与 `2.99` | 分别测副语言、声调、擦音和波形失真，固定训练阶段再比较解码器 |
| **激进 1 步蒸馏与朴素连续早退** | 轨迹笔直且短句稳态声学场景 | 未经蒸馏的 2 步朴素 Euler 在弯曲流上彻底飞离流形；无周期刷新的文本式连续早退会导致语音自回归 KV 漂移滚雪球放大 | 采用 MeanFlow / `IntMeanFlow` / Shortcut / LSD 的 2～4 NFE 甜点区；早退必配 `SPAR-K` 周期全深度刷新，长音频剪枝优先 `Triage` / `AudioTETRIS` |
| **无 RoPE 平移的滑窗 KV 与 ANE 4-bit 盲导** | 极短单轮问答或纯 CPU/Metal 推理 | 驱逐旧 KV 块后若未对幸存后缀执行 $-N_{\mathrm{disc}}$ 位置平移，会引入显著 RoPE 相位空洞引发复读崩溃；Apple ANE 接收 INT4 模型常静默回退 GPU | 采用 `4000/3500` 双水位滞回驱逐 + RoPE 后缀同步左移；ANE 卸载模块保持 FP16/INT8，STFT/Mel 在高通 NPU 上显式异构切分 |

<a name="sec-14-6-2"></a>

### 14.6.2 8 段确定性零 GPU 试听音频总清单（同组共享增益校验）

以下 8 段 16 kHz 单声道 WAV 音频（各 2.56 s）已在对应原理小节（§14.3.3、§14.3.4、§14.4.1）原地嵌入精确试听锚点，由 [`generate_ch13_audio.py`](../codes/chapters/ch13/examples/generate_ch13_audio.py) 经纯 NumPy 核确定性合成，同组严格共用导出增益并锁存 SHA-256 于 [`MANIFEST.json`](../codes/chapters/ch13/audio/MANIFEST.json)。试听前请调低音量：

| 实验组与对应正文章节 | 试听音频链接（16 kHz / 2.56 s） | 有效 / 峰值（dBFS） | 一句话听感与核心指标 |
|---|---|---|---|
| **组 A · §14.3.4**（增益 `1.0482`） | [ch13_ref_fp32_speech.wav](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav) | $-14.836$ / $-2.445$ | FP32 干净基线，谐波与 4.3–5.7 kHz 擦音清脆 |
| **组 A · §14.3.4**（增益 `1.0482`） | [ch13_vocoder_mixed_int8_fp32tail.wav](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav) | $-14.824$ / $-2.414$ | 模拟内层 INT8 与尾层 FP32，SI-SDR `38.63 dB` |
| **组 A · §14.3.4**（增益 `1.0482`） | [ch13_vocoder_full_int4_buzz.wav](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) | $-14.534$ / $-1.412$ | 全 INT4 声码器：SI-SDR 跌至 `10.10 dB`，金属蜂鸣 `+17.87 dB` |
| **组 B · §14.3.3**（增益 `0.9892`） | [ch13_encoder_w4a8_fricative_clean.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) | $-15.586$ / $-1.625$ | 编码器 `W4A8`（8 dB SNR）：SI-SDR `24.03 dB`，擦音清晰 |
| **组 B · §14.3.3**（增益 `0.9892`） | [ch13_encoder_w4a4_fricative_degraded.wav](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav) | $-15.809$ / $-1.412$ | 编码器 `W4A4`：SI-SDR `8.86 dB`，高频擦音糊成沙噪 |
| **组 C · §14.4.1**（增益 `0.5254`） | [ch13_ode_16step_reference.wav](../codes/chapters/ch13/audio/ch13_ode_16step_reference.wav) | $-15.437$ / $-4.804$ | 16 步中点 ODE 参考，5 音节共振峰过渡清晰 |
| **组 C · §14.4.1**（增益 `0.5254`） | [ch13_ode_2step_naive_euler_collapse.wav](../codes/chapters/ch13/audio/ch13_ode_2step_naive_euler_collapse.wav) | $-11.355$ / $-1.412$ | 朴素 2 步 Euler：SI-SDR `-2.74 dB`，严重发闷走音 |
| **组 C · §14.4.1**（增益 `0.5254`） | [ch13_ode_2step_meanflow_clean.wav](../codes/chapters/ch13/audio/ch13_ode_2step_meanflow_clean.wav) | $-15.424$ / $-4.829$ | 2 步 MeanFlow：SI-SDR `43.26 dB`，8× 减步纯净还原 |

<a name="sec-14-6-3"></a>

### 14.6.3 18 道零 GPU 练习（E14-01 ～ E14-18）

以下 18 道确定性练习全部基于纯 NumPy 零 GPU 实现，统一入口为 [`chapter13_experiments.py`](../codes/chapters/ch13/chapter13_experiments.py)。在仓库根目录运行以下命令可在 `0.5 s` 内完成全部 18 组数值核验与 8 段试听音频完整性检验：

```bash
.venv/bin/python -m codes.chapters.ch13.chapter13_experiments
.venv/bin/python -m codes.chapters.ch13.examples.generate_ch13_audio --check
```

为兼顾初学者渐进刷题与稳定跨章锚点编号，下表给出 **4 阶练习导览路线**（建议先展开独立思考提示，动笔推导或运行脚本后再展开分步解答）：

| 练习阶梯 | 推荐题号 | 题型与核心训练目标 |
|---|---|---|
| **① 热身直觉** | [E14-01](#e14-01)、[E14-04](#e14-04)、[E14-05](#e14-05) | 纸笔建立 Roofline 拐点、TTFA 文件头陷阱、卡顿雪球与 IPC 带宽膨胀直觉 |
| **② 核心纸笔手算** | [E14-02](#e14-02)、[E14-03](#e14-03)、[E14-06](#e14-06)、[E14-18](#e14-18) | 完整手算 HBM 并发墙、双流二进制显存总账、VoxServe SM 切分与端侧 3 GiB 红线 |
| **③ 零 GPU 反例实验** | [E14-07](#e14-07)、[E14-08](#e14-08)、[E14-09](#e14-09)、[E14-10](#e14-10)、[E14-17](#e14-17) | 复现离群通道、LLM 词义盲点、编码器 W4A4 擦音损失、声码器 INT4 悬崖与 RoPE 相位空洞 |
| **④ ★ 进阶与系统挑战** | [E14-11](#e14-11)～[E14-16](#e14-16) | 攻克 `[★★]` Hessian 混合精度背包、弯曲流 MeanFlow/LSD、Triage/AudioTETRIS 与 SPAR-K/AudioKV |

<a id="e14-01"></a>

#### E14-01 `[热身 · 纸笔手算]`：Prefill 与 Decode 的 Roofline 算术强度及 H100 拐点

H100 SXM 的 HBM3 带宽为 $3.35\ \mathrm{TB/s}$，FP16 与 FP8 稠密峰值算力分别为 $989\ \mathrm{TFLOPS}$ 与 $1979\ \mathrm{TFLOPS}$。请按式 `(14-1)` 与 `(14-2)` 计算两档精度下的硬件拐点 $I^*$。

再核算一个 $4096 \times 4096$ FP16 线性层（$b_w = b_a = 2\ \mathrm{B}$）在单路解码（$B = 1, S_{\mathrm{step}} = 1$）、批解码（$B = 32, S_{\mathrm{step}} = 1$）与 Prefill（$B = 1, S_{\mathrm{step}} = 2048$）下的算术强度、Tensor Core 利用率及受限区。

同号配套实验另用 RTX 4090 和 M4 Max。核对本题时保留相同的层形状，改用上面给出的 H100 两档峰值算力与显存带宽计算拐点。

<details>
<summary>💡 提示</summary>

1. 拐点 $I^*$ 直接把峰值算力（$\mathrm{TFLOP/s}$）除以带宽（$\mathrm{TB/s}$），两者的 $10^{12}$ 数量级正好抵消。
2. 对方阵 $d \times d$、$b_w = b_a = 2$，式 `(14-2)` 可化简为 $I(M) = \frac{M}{1 + 2M/d}$，直接把 $M = 1, 32, 2048$ 代入心算即可。

</details>

<details>
<summary>🔑 关键一步</summary>

- FP16 拐点：$I_{\mathrm{FP16}}^* = 989 / 3.35 = \mathbf{295.22\ \mathrm{FLOP/B}}$。
- FP8 拐点：$I_{\mathrm{FP8}}^* = 1979 / 3.35 = \mathbf{590.75\ \mathrm{FLOP/B}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

**代入 $I(M) = M / (1 + 2M/4096)$ 与利用率 $\min(1, I / I_{\mathrm{FP16}}^*)$**：

- $M = 1$：$I = 1 / (1 + 2/4096) = 2048/2049 = \mathbf{0.9995\ \mathrm{FLOP/B}}$，利用率 $0.9995 / 295.22 = \mathbf{0.339\%}$（严重带宽受限）。
- $M = 32$：$I = 32 / (1 + 64/4096) = 32 / 1.015625 = \mathbf{31.508\ \mathrm{FLOP/B}}$，利用率 $31.508 / 295.22 = \mathbf{10.67\%}$（仍处带宽受限）。
- $M = 2048$：$I = 2048 / (1 + 4096/4096) = 2048 / 2 = \mathbf{1024.0\ \mathrm{FLOP/B}} > 295.22$，利用率 $\mathbf{100.0\%}$（完全算力受限）。

**⚠️ 常见错误陷阱**：忘记矩阵乘包含“乘法 + 加法”共 $2 M d_{\mathrm{in}} d_{\mathrm{out}}$ 次浮点运算，或忘记激活读写同时包含输入 $\mathbf{X}$ 与输出 $\mathbf{Y}$（共 $2 M d$ 个元素）。

</details>

<a id="e14-02"></a>

#### E14-02 `[核心 · 纸笔手算]`：HBM3 带宽墙下的单卡实时并发路数天花板

某 32 层、8 KV 头、$d_k = 128$ 的语音主干部署在单张 H100（$3.35\ \mathrm{TB/s}$，带宽有效利用率 $\eta_{\mathrm{bw}} = 0.75$）上。先按式 `(14-3)` 与第 0 章公式计算单步 FP16 KV 占用，再核算 10 分钟音频在三种场景下的 $C=1$ 单步耗时与纯带宽并发上限 $C_{\max}^{\mathrm{BW}}$：

1. 7.6B 稠密 FP16 模型（$b_w = 2\ \mathrm{B}$）、12.5 Hz 帧率、上下文 $S = 8192$ token；
2. 3.3B 激活 MoE FP8 模型（$b_w = 1\ \mathrm{B}$，FP8 KV）、12.5 Hz 帧率、上下文 $S = 8192$ token；
3. 7.6B 稠密 FP16 模型、50 Hz 全双工双轨长音频（$S = 60{,}000$ token）。

<details>
<summary>💡 提示</summary>

1. 先算单 token 全层 KV：$2\ (\mathrm{K+V}) \times L \times n_{\mathrm{kv}} \times d_k \times b_{\mathrm{kv}}$，注意有效带宽为 $3.35 \times 10^{12} \times 0.75 = 2.5125 \times 10^{12}\ \mathrm{B/s}$。
2. 12.5 Hz 帧移为 $80\ \mathrm{ms}$，50 Hz 帧移缩至 $20\ \mathrm{ms}$；每步可用总搬运预算为 $\eta_{\mathrm{bw}} B_{\mathrm{HBM}} / f_r$，扣掉权重 $W_{\mathrm{bytes}}$ 后除以单路 KV 就得到带宽上限。

</details>

<details>
<summary>🔑 关键一步</summary>

- FP16 单 token KV：$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128.0\ \mathrm{KiB}}$（FP8 减半为 $64.0\ \mathrm{KiB}$）。
- H100 有效带宽：$B_{\mathrm{eff}} = 3.35 \times 10^{12} \times 0.75 = 2.5125 \times 10^{12}\ \mathrm{B/s}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **场景 1（7.6B FP16 · 12.5 Hz · 8K）**：$W = 15.2 \times 10^9\ \mathrm{B}$，单路 KV $= 8192 \times 131072 = 1.07374 \times 10^9\ \mathrm{B}$（$1.0\ \mathrm{GiB}$）。$C=1$ 单步耗时 $(15.2 + 1.07374) / 2512.5 = \mathbf{6.477\ \mathrm{ms}}$。80 ms 预算 $201.0 \times 10^9\ \mathrm{B}$，故 $C_{\max}^{\mathrm{BW}} = \lfloor (201.0 - 15.2) / 1.07374 \rfloor = \mathbf{173}$ 路。
- **场景 2（3.3B MoE FP8 · 12.5 Hz · 8K）**：$W = 3.3 \times 10^9\ \mathrm{B}$，单路 FP8 KV $= 0.53687 \times 10^9\ \mathrm{B}$。$C=1$ 单步耗时 $(3.3 + 0.53687) / 2512.5 = \mathbf{1.527\ \mathrm{ms}}$；$C_{\max}^{\mathrm{BW}} = \lfloor (201.0 - 3.3) / 0.53687 \rfloor = \mathbf{368}$ 路。
- **场景 3（7.6B FP16 · 50 Hz 双轨 · 60K）**：单路 KV $= 60000 \times 131072 = 7.8643 \times 10^9\ \mathrm{B}$（$7.32\ \mathrm{GiB}$），20 ms 预算仅 $50.25 \times 10^9\ \mathrm{B}$，故 $C_{\max}^{\mathrm{BW}} = \lfloor (50.25 - 15.2) / 7.8643 \rfloor = \mathbf{4}$ 路。

**⚠️ 常见错误陷阱**：把 `368 路` 当作 80 GiB H100 的实际显存承载上限——上线必须再算显存容量上限 $C_{\max}^{\mathrm{VRAM}}$ 并取较小值（详见 §14.1.2 双账本表）。

</details>

<a id="e14-03"></a>

#### E14-03 `[核心 · 纸笔手算]`：双流 Thinker–Talker 二进制显存总账与音频上下文 token 税

按式 `(14-4)` 严格采用二进制单位 `MiB` / `GiB`（$1\ \mathrm{GiB} = 2^{30}\ \mathrm{B}$）审计一款 9B 端侧全模态栈的单路（$B=1$）运行显存：Thinker 8B 采用 `Q4_K_M`（$0.56\ \mathrm{B/param}$），Talker 0.35B、编码器 0.45B 与声码器 0.20B 均为 FP16（$2.0\ \mathrm{B/param}$）。

双流配置为 Thinker 36 层 / 8 KV 头 / $d_k=128$ / $S=8192$、Talker 20 层 / 4 KV 头 / $d_k=64$ / $S=2048$，FP16 KV，运行缓冲合计 $2560\ \mathrm{MiB}$。同时核对 10 分钟音频在 12.5 Hz 单工、12.5 Hz 全双工与 50 Hz 单工下的音频 token 数。

<details>
<summary>💡 提示</summary>

1. 参数量按十进制 $1\mathrm{B} = 10^9$ 乘以每参数字节数得总字节，再除以 $2^{30} = 1{,}073{,}741{,}824$ 换算为二进制 `GiB`。
2. 全双工双轨需同时缓存用户输入音频流与系统输出音频流，因此音频 token 增速恰好翻倍。

</details>

<details>
<summary>🔑 关键一步</summary>

- Thinker：$8.0\times 10^9 \times 0.56 / 2^{30} = 4.48\times 10^9 / 2^{30} = \mathbf{4.172\ \mathrm{GiB}}$。
- Talker + 编码器 + 声码器：$(0.35 + 0.45 + 0.20)\times 10^9 \times 2.0 / 2^{30} = 2.00\times 10^9 / 2^{30} = \mathbf{1.863\ \mathrm{GiB}}$；其中声码器 $0.40\times 10^9 / 2^{30} = 0.373\ \mathrm{GiB}$，仅占总权重 $6.035\ \mathrm{GiB}$ 的 **`6.17%`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- Thinker KV：$2 \times 36 \times 8 \times 128 \times 8192 \times 2 / 2^{20} = \mathbf{1152.0\ \mathrm{MiB}}$（$1.125\ \mathrm{GiB}$，与第 0 章公式误差 `0.0`）。
- Talker KV：$2 \times 20 \times 4 \times 64 \times 2048 \times 2 / 2^{20} = \mathbf{40.0\ \mathrm{MiB}}$（$0.039\ \mathrm{GiB}$）。
- 总运行显存：$6.035 + 1.125 + 0.039 + 2560/1024 = \mathbf{9.699\ \mathrm{GiB}}$，稳居 12 GiB 消费级设备门槛内。

12.5 Hz 单工 $600 \times 12.5 = \mathbf{7500}$、12.5 Hz 双工 $\mathbf{15000}$、50 Hz 单工 $\mathbf{30000}$。

**⚠️ 常见错误陷阱**：混用十进制 `GB`（$10^9$）与二进制 `GiB`（$2^{30}$）会凭空制造约 `7.4%` 的账面偏差，导致在 12 GiB 卡边界误判 OOM。

</details>

<a id="e14-04"></a>

#### E14-04 `[热身 · 纸笔手算]`：帧移归一化 RTF、WAV 文件头陷阱与 ASG 感知投机解码

某流式语音服务在 $14.0\ \mathrm{ms}$ 立刻吐出 44 字节 WAV 文件头，首帧可播 PCM 实于 $218.0\ \mathrm{ms}$ 抵达；后续 8 个帧移 $D_{\mathrm{hop}} = 80.0\ \mathrm{ms}$ 的音频块计算耗时为 $[62, 68, 66, 146, 62, 60, 60, 60]\ \mathrm{ms}$。请按式 `(14-5)` 计算虚假领先差、平均 RTF、RTFx、块间抖动 MAD 及 $0\ \mathrm{ms}$ 与 $45\ \mathrm{ms}$ 抖动缓冲下的固定时限迟到块数。

另按式 `(14-6)` 核算草稿长 $K = 4$、单步草稿开销 $\gamma = 0.12$ 时，精确匹配（$\alpha = 0.35$）与 ASG 感知等价（$\alpha = 0.78$）的投机加速比。

<details>
<summary>💡 提示</summary>

1. 列出每块到达时刻 $t_{\mathrm{arr}, i}$（从 $t_{\mathrm{arr}, 0} = 218\ \mathrm{ms}$ 起逐块累加计算耗时），与每 80 ms 递增的播放死线 $218 + 80i + J_{\mathrm{buf}}$ 逐一比大小即可数出固定时限迟到块数。
2. 块间间隔 $\mathrm{ICL}_i$ 恰好等于后 7 块的计算耗时 `[68, 66, 146, 62, 60, 60, 60]`，先算它们的均值再算绝对偏差均值（MAD）。

</details>

<details>
<summary>🔑 关键一步</summary>

- 虚假静默黑洞：$\mathrm{TTFA} - \mathrm{TTFB} = 218.0 - 14.0 = \mathbf{204.0\ \mathrm{ms}}$。
- 8 块均耗时 $(62+68+66+146+62+60+60+60)/8 = 584/8 = 73.0\ \mathrm{ms}$，故 $\mathrm{RTF} = 73.0/80.0 = \mathbf{0.9125}$，$\mathrm{RTFx} = 1/0.9125 = \mathbf{1.096\times}$。
- 7 个 $\mathrm{ICL}_i$ 均值 $\overline{\mathrm{ICL}} = 522/7 = 74.571\ \mathrm{ms}$，绝对偏差均值 $\mathrm{Jitter}_{\mathrm{MAD}} = \mathbf{20.408\ \mathrm{ms}}$。
- 对照原时钟，第 3～5 块分别迟到 40、22、2 ms。若播放器遇缺块就等待并把后续时限一起顺延，只暂停一次共 40 ms。预缓冲 40 ms 恰好消除迟到，示例取 45 ms，额外留出 5 ms，两种计数均为零。

</details>

<details>
<summary>✅ 最终答案</summary>

单轮总开销 $1 + 4 \times 0.12 = 1.48$。

- 精确匹配（$\alpha = 0.35$）：$\mathbb{E}[L_{\mathrm{acc}}] = (1 - 0.35^5)/0.65 = 1.531$，有效加速 $1.531 / 1.48 = \mathbf{1.034\times}$。
- ASG 感知等价（$\alpha = 0.78$）：$\mathbb{E}[L_{\mathrm{acc}}] = (1 - 0.78^5)/0.22 = 3.233$，有效加速 $3.233 / 1.48 = \mathbf{2.185\times}$。

**⚠️ 常见错误陷阱**：误以为 `max_lateness = 40 ms` 只代表 `1` 次卡顿——忽略了后续两块虽本身只花 60–62 ms，仍需逐步偿还前一块欠下的 40 ms 延迟债。

</details>

<a id="e14-05"></a>

#### E14-05 `[热身 · 纸笔手算]`：解耦 Serving 提速复核与跨阶段隐状态 IPC 带宽膨胀

核验三项生产引擎指标：`vLLM-Omni` 在 1×A100 压测中把 Qwen3-Omni 首包由自身未优化非流式基线 $426{,}078\ \mathrm{ms}$ 压至 $1{,}164\ \mathrm{ms}$ 的降幅、1×H200 上 Qwen3-TTS 较 HF 离线 $15{,}513\ \mathrm{ms}$ 压至 $64\ \mathrm{ms}$ 的提速比，及 `SGLang-Omni` 在 $\mathrm{RTF} = 0.0513$ 时的 RTFx；再按式 `(14-7)` 求 32 路 12.5 Hz 下传递 4096 维 FP16 隐状态（$b_h = 2$）与 4 字节 token ID 的带宽比。

<details>
<summary>💡 提示</summary>

隐状态与离散 token ID 的带宽比与并发路数 $B$ 和帧率 $f_r$ 无关，直接等于单个连续向量的字节数 $d_{\mathrm{think}} \cdot b_h$ 除以 `4` 字节。

</details>

<details>
<summary>🔑 关键一步</summary>

- `vLLM-Omni` Qwen3-Omni 首包降幅：$1 - 1164 / 426078 = \mathbf{99.73\%}$；Qwen3-TTS 提速 $15513 / 64 = \mathbf{242.39\times}$。
- `SGLang-Omni` 反实时率：$\mathrm{RTFx} = 1 / 0.0513 = \mathbf{19.49\times}$。

</details>

<details>
<summary>✅ 最终答案</summary>

$$\mathrm{BW}_{\mathrm{hid}} = 32 \times 12.5 \times 4096 \times 2 = \mathbf{3.277\ \mathrm{MB/s}}, \qquad \mathrm{BW}_{\mathrm{tok}} = 32 \times 12.5 \times 4 = \mathbf{1.6\ \mathrm{KB/s}}$$

连续隐状态带宽恰好是离散 token ID 的 $4096 \times 2 / 4 = \mathbf{2048.0\times}$。

**⚠️ 常见错误陷阱**：把网络带宽误除 $1024^2$ 换算成 MiB/s——按 `N7` 约定，网络/总线吞吐采用十进制 `MB/s`（$10^6$）与 `KB/s`（$10^3$）。

</details>

<a id="e14-06"></a>

#### E14-06 `[核心 · 纸笔手算]`：`VoxServe` 单卡 132-SM 空间切分与三车道 SLO 有效吞吐

在单张 $S_{\mathrm{tot}} = 132$ SM 的 H100 上运行 SpeechLM 与神经声码器，采用 `E14-06` 解析模型参数（式 `(14-8)`）：空间切分取 $R_{\mathrm{LM}}^0 = 58.8\ \mathrm{req/s}$（$\beta_{\mathrm{LM}} = 0.55$）与 $R_{\mathrm{cod}}^0 = 160.0\ \mathrm{req/s}$（$\beta_{\mathrm{cod}} = 0.82$）。

宿主因子取异步 $\eta_{\mathrm{host}} = 1.0$、同步 $0.78$；满卡抢占下 90% 系数 $\eta_{\mathrm{urg}} = 0.97$，99% 为 90% 的 $0.917\times$。无切分串行（`132/0`）以基准 $50.0\ \mathrm{req/s}$ 乘争用系数 $0.84$ 得 90% 吞吐，再乘 $0.72$ 得 99% 吞吐。请手算对比 `132/0`、`116/16`、`100/32`（异步）与 `100/32`（同步）四种配置。

<details>
<summary>💡 提示</summary>

分别算出 LM 分区容量 $58.8(S_{\mathrm{LM}}/132)^{0.55}$ 与 Codec 分区容量 $160.0(S_{\mathrm{cod}}/132)^{0.82}$，取两者中的**较小值**（木桶短板），再乘以 $\eta_{\mathrm{host}} \cdot \eta_{\mathrm{urg}}$ 即可。

</details>

<details>
<summary>🔑 关键一步</summary>

- **无切分串行（`132/0`）**：$90\% = 50.0 \times 0.84 = \mathbf{42.00\ \mathrm{req/s}}$；$99\% = 42.00 \times 0.72 = \mathbf{30.24\ \mathrm{req/s}}$（队头争用重创 p99）。
- **失衡切分（`116/16`）**：$R_{\mathrm{LM}} = 58.8(116/132)^{0.55} = 54.77$，$R_{\mathrm{cod}} = 160.0(16/132)^{0.82} = 28.35$（短板！）；$90\% = 28.35 \times 0.97 = \mathbf{27.50\ \mathrm{req/s}}$（声码器严重饥饿）。
- **平衡切分 + 异步宿主（`100/32`）**：$R_{\mathrm{LM}} = 58.8(100/132)^{0.55} = 50.47$，$R_{\mathrm{cod}} = 160.0(32/132)^{0.82} = 50.06$；$90\% = 50.06 \times 0.97 = \mathbf{48.56\ \mathrm{req/s}}$，$99\% = 48.56 \times 0.917 = \mathbf{44.53\ \mathrm{req/s}}$。
- **平衡切分 + 同步宿主（`100/32`）**：整体乘以 $\eta_{\mathrm{host}} = 0.78$，降至 $90\% = \mathbf{37.87\ \mathrm{req/s}}$、$99\% = \mathbf{34.73\ \mathrm{req/s}}$（损失 `22%` 宿主气泡）。

</details>

<details>
<summary>✅ 最终答案</summary>

平衡切分相对无切分将 99% SLO 吞吐抬升 `47.3%`，与 `arXiv:2602.00269` H100 实测值（平衡 `48 / 44`、无切分 `42`、`116/16` 饥饿 `34`、同步 `38 / 30`）排序完全一致。

**⚠️ 常见错误陷阱**：误把两分区容量相加而非取 $\min$——流水线串行依赖决定了慢的那一端卡死整机吞吐。

</details>

<a id="e14-07"></a>

#### E14-07 `[零 GPU 实验]`：对称/非对称均匀量化与每通道离群通道挽救

运行 `.venv/bin/python -m codes.chapters.ch13.chapter13_experiments` 复现 `E14-07`（随机种子 `1207`），按式 `(14-9)`～`(14-11)` 完成三项量化基线检验，并用手算公式验证第一项正弦波理论值：

1. 4096 点正弦波 $\sin(7t)$ 在对称 INT8 与 INT4 下的实测 SQNR，对照理论公式 $6.02 B + 1.76\ \mathrm{dB}$；
2. 2048 点单侧非负 ReLU 激活（$\max(0, \mathcal{N}(0.5, 1))$）在对称与非对称 INT4 下的 SQNR；
3. $32 \times 64$ 权重矩阵（$\mathcal{N}(0, 0.25^2)$ 且第 0 通道放大 $12\times$）在每张量与每通道 INT4 下的 SQNR 与增益。

<details>
<summary>💡 提示</summary>

1. 理论公式 $6.02 \times 8 + 1.76 \approx 49.92\ \mathrm{dB}$；每减少 1 比特 SQNR 约降 $6.02\ \mathrm{dB}$，减 4 比特降约 $24.1\ \mathrm{dB}$。
2. 对单侧非负 ReLU，非对称量化相当于白捡回原本浪费在负数区的整整 1 bit（预期增益约 `+6 dB`）。

</details>

<details>
<summary>🔑 关键一步</summary>

- 8-bit 理论值：$6.0206 \times 8 + 1.7609 = \mathbf{49.93\ \mathrm{dB}}$；实验实测对称 INT8 为 **`49.95 dB`**（仅差 `0.02 dB`）；对称 INT4 实测 **`25.09 dB`**（与减 4 bit 降约 `24.8 dB` 吻合）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **ReLU 激活（INT4）**：对称量化 `17.63 dB` → 非对称仿射量化 **`24.31 dB`**，净增 **`+6.68 dB`**（贴合找回 1 bit ≈ `6 dB` 的物理预期）。
- **离群权重矩阵（INT4）**：每张量共享尺子仅 **`7.25 dB`** → 每通道独立缩放跃升至 **`18.92 dB`**，挽回 **`+11.66 dB`**。

**⚠️ 常见错误陷阱**：用对称量化处理非负 ReLU 或注意力权重（Softmax 输出 $[0,1]$），白白扔掉一半整数编码空间。

</details>

<a id="e14-08"></a>

#### E14-08 `[零 GPU 实验]`：子系统一——LLM 主干“词义盲点”模拟器

运行 `chapter13_experiments.py` 复现 `E14-08`（种子 `1208`，`simulate_llm_lexical_blindspot`）：构造 32 维隐状态与 500 条样本，词义信号位于强幅值方向（$\pm 2.40$），副语言情感线索位于正交低能量子空间（$\pm 0.36$），骨干权重含两个大离群词义列。对比 FP16 基线与 6-bit、4-bit 粗粒度量化下的词义准确率及情感准确率降幅。其中 6-bit 对应论文实验；4-bit 超出论文 6/7-bit 范围，仅作玩具敏感性外推。

<details>
<summary>💡 提示</summary>

把样本幅值与量化步长 $\Delta$ 相比：词义方向信噪比宽达 `2.40 / 0.36 ≈ 6.7×`（功率相差约 `44×`），量化噪声首先跨过的是情感分类边界而非词义边界。

</details>

<details>
<summary>🔑 关键一步</summary>

| 量化位宽 | 词义准确率 | 词义降幅 | 副语言情感准确率变化 |
|---|---:|---:|---:|
| **FP16 基线** | $100.0\%$ | $0.0\ \mathrm{pp}$ | 基线 $89.0\%$ |
| **6-bit 量化** | $100.0\%$ | $0.0\ \mathrm{pp}$ | 跌落 **$-3.6\ \mathrm{pp}$** |
| **4-bit 量化** | $100.0\%$ | $0.0\ \mathrm{pp}$ | 暴跌 **$-34.0\ \mathrm{pp}$** |

</details>

<details>
<summary>✅ 最终答案</summary>

**机理拆解**：6-bit 与 4-bit 步长不足以让 $\pm 2.40$ 的词义坐标跨过零点超平面，因此词义准确率呈现“零降幅”假象；而 $\pm 0.36$ 的情感子空间在 4-bit 下被粗台阶与噪声淹没，准确率暴跌超过三分之一。

**⚠️ 常见错误陷阱**：只跑 LibriSpeech WER 或 FLEURS 翻译 chrF 便放行 4-bit 语音大模型上线，忽略情绪交互与反讽语气已悄然失明。

</details>

<a id="e14-09"></a>

#### E14-09 `[零 GPU 实验]`：子系统二——音频编码器 `W4A8` 与 `W4A4` 的高频擦音退化

运行 `chapter13_experiments.py` 复现 `E14-09`（种子 `1209`，`simulate_encoder_w4a8_vs_w4a4`）：在含 $4.5$～$6.5\ \mathrm{kHz}$ 清擦音爆发且叠加 $8.0\ \mathrm{dB}$ SNR 加性噪声的 16 kHz 语音上，运行 32 点正交分析编码器，分别对比每通道 4-bit 权重加 8-bit 激活（`W4A8`）与加 4-bit 激活（`W4A4`）的激活 SQNR、重建 SI-SDR 及 频率 $\ge 3.5\ \mathrm{kHz}$ 的擦音相对误差（$\mathrm{dB}$）。

<details>
<summary>💡 提示</summary>

强元音峰值比弱高频擦音高出十几 dB；激活一旦压成只有 15 个含零档位的 4-bit，整个动态量程被元音占满，微弱擦音直接跌进最底层量化噪声里。

</details>

<details>
<summary>🔑 关键一步</summary>

| 音频编码器量化方案 | 激活 SQNR ($\uparrow$) | 重建 SI-SDR ($\uparrow$) | 高频擦音误差 ($\downarrow$) |
|---|---:|---:|---:|
| **`W4A8`（8-bit 激活）** | **$26.71\ \mathrm{dB}$** | **$26.57\ \mathrm{dB}$** | **$-18.84\ \mathrm{dB}$** |
| **`W4A4`（4-bit 激活）** | $8.59\ \mathrm{dB}$ | $9.89\ \mathrm{dB}$ | $-2.06\ \mathrm{dB}$ |

</details>

<details>
<summary>✅ 最终答案</summary>

**定量变化**：激活从 8-bit 降至 4-bit 后，激活 SQNR 暴跌 `18.12 dB`，重建 SI-SDR 崩塌 `16.68 dB`，高频擦音相对失真恶化 **`+16.78 dB`**（与 §14.3.3 试听组 B 高度吻合）。

**⚠️ 常见错误陷阱**：误以为 `W4A8` 与 `W4A4` 只差少量算力而盲目开启全 INT4 激活——在安静实验室语音上看似影响不大，到了 8 dB 噪声真实通话里辅音立刻崩塌。

</details>

<a id="e14-10"></a>

#### E14-10 `[零 GPU 实验 + 手算]`：子系统三——神经声码器全 INT4 Snake 悬崖与 `T-Mimi` 混合精度

运行 `chapter13_experiments.py` 复现 `E14-10`（`simulate_vocoder_quant_cliff`）：在包含二通道多相上采样与周期 `Snake` 激活（$\alpha = 5.0$，式 `(14-13)`）的玩具声码器上，对比三种位宽策略的 SI-SDR 与 频率 $\ge 3.5\ \mathrm{kHz}$ 的杂散比：内层 INT8 + 波形末层 FP32、全层 INT8、全层 INT4。另纸笔核算 Meta `T-Mimi` 在 Galaxy S22 上每 80 ms 帧耗时 $4.4\ \mathrm{ms}$（CNN-Mimi 为 $42.1\ \mathrm{ms}$）的 RTF 与提速倍数。

<details>
<summary>💡 提示</summary>

1. 硬件端效率可直接纸笔口算：$\mathrm{RTF} = T_{\mathrm{comp}} / D_{\mathrm{hop}} = 4.4 / 80.0$，提速比 $= 42.1 / 4.4$。
2. 观察 `Snake` 导数 $1 + \sin(2\alpha x)$：末层直连最终波形，任何细微相位舍入都会被直接放大成高频金属尖啸。

</details>

<details>
<summary>🔑 关键一步</summary>

| 声码器量化配置 | 重建 SI-SDR ($\uparrow$) | 高频杂散比 ($\downarrow$) | 听感状态（对照试听组 A） |
|---|---:|---:|---|
| **内层 INT8 + 末层 FP32** | **$41.54\ \mathrm{dB}$** | **$-23.19\ \mathrm{dB}$** | 透明高保真 |
| **全层均匀 INT8** | $37.33\ \mathrm{dB}$ | — | 轻度高频退化（跌 `4.21 dB`） |
| **全层均匀 INT4** | $12.45\ \mathrm{dB}$ | **$+6.37\ \mathrm{dB}$** | 金属杂散压过原声（恶化 `+29.56 dB`） |

</details>

<details>
<summary>✅ 最终答案</summary>

- 实时率：$\mathrm{RTF} = 4.4 / 80.0 = \mathbf{0.055}$（约 `18.2×` 实时）。
- 相对原版卷积 CNN-Mimi 提速：$42.1 / 4.4 = \mathbf{9.57\times}$。

**⚠️ 常见错误陷阱**：觉得“声码器全层 INT8 的 37.33 dB 也不低”而去掉末层 FP32——在真实 24 kHz 齿音与气声上，仅留末两层 FP32 就能用极小体积换回 `+0.25～+0.42 PESQ`。

</details>

<a id="e14-11"></a>

#### E14-11 `[★ 进阶 · 零 GPU 实验]`：二阶 Hessian 灵敏度与动态规划最优混合精度分配

运行 `chapter13_experiments.py` 复现 `E14-11`（`hessian_mixed_precision_allocator`）：某 4 层等长网络（每层 128 个参数）对角 Hessian 曲率依次为 $[1, 2, 80, 2000]$，跨度达 $2000\times$。给定平均位宽预算 $\bar{B} = 8.0\ \mathrm{bits}$（即四层总比特和 $\le 32$）与候选位宽 $\{4, 8, 16\}$，按式 `(14-12)` 求精确动态规划最优位宽组合，并对比均匀 8-bit 的总损失扰动。

<details>
<summary>💡 提示</summary>

四层总位宽和必须 $\le 32$，而每多 1 bit 让该层误差缩小 $4\times$（多 8 bit 缩小 $4^8 = 65536\times$！）。把第 4 层（曲率 2000）从 8-bit 升到 16-bit 需多花 8 bit，正好可以从曲率仅 1 和 2 的前两层各抠出 4 bit 补齐！

</details>

<details>
<summary>🔑 关键一步</summary>

枚举 81 种分配，预算内有 32 种。固定末层 16 bit，前三层为 `4/4/8、4/8/4、8/4/4、4/4/4` 时，二阶损失依次为 0.408216、9.890205、10.037552、10.151668。前三组都用满预算，第一组损失最小。全部候选中的次优是均匀 8 bit。

</details>

<details>
<summary>✅ 最终答案</summary>

- **最优混合精度 `[4, 4, 8, 16]`**：总二阶损失扰动仅为 **`0.408216`**。
- **均匀 8-bit `[8, 8, 8, 8]`**：总二阶损失扰动高达 **`0.77091`**。
- 相同总模型体积下，Hessian 混合精度将总扰动压低 **$0.77091 / 0.408216 = \mathbf{1.89\times}$**。

**⚠️ 常见错误陷阱**：误以为“曲率 2000 比 80 大 25 倍，所以只需按比例分位宽”——量化误差随位宽呈**指数级 $4^{-B}$ 衰减**而非线性衰减，因此极高曲率末层值得倾斜大量比特。

</details>

<a id="e14-12"></a>

#### E14-12 `[★ 进阶 · 零 GPU 实验]`：弯曲螺旋流 ODE 的步数截断误差（Euler vs. 中点法）

运行 `chapter13_experiments.py` 复现 `E14-12`：考察二维弯曲螺旋场 $\mathrm{d}(\mathbf{z} - \mathbf{z}_{\mathrm{tgt}})/\mathrm{d}\tau = (-\lambda \mathbf{I} + \omega \mathbf{J})(\mathbf{z} - \mathbf{z}_{\mathrm{tgt}})$，其中 $\mathbf{J}$ 为 $90^\circ$ 旋转反对称阵。

取 $\omega = 2.4$、$\lambda = 1.6$、起点 $\mathbf{z}_0 = [-1.2, 0.9]^\top$、目标 $\mathbf{z}_{\mathrm{tgt}} = [1.0, 0.2]^\top$，先纸笔核对 $\tau = 1$ 处的精确终点解析式，再比较显式一阶 Euler 与二阶中点法（RK2）在 2 步与 16 步下的末端欧氏误差。

<details>
<summary>💡 提示</summary>

偏移向量 $\mathbf{d}_0 = \mathbf{z}_0 - \mathbf{z}_{\mathrm{tgt}} = [-2.2, 0.7]^\top$ 随时间既按 $e^{-\lambda \tau}$ 指数收缩，又按角度 $\omega \tau$ 逆时针旋转，因此 $\tau=1$ 的精确解直接由 $e^{-1.6} \mathbf{R}(2.4)\mathbf{d}_0 + \mathbf{z}_{\mathrm{tgt}}$ 算出。

</details>

<details>
<summary>🔑 关键一步</summary>

$e^{-1.6} \approx 0.201897$，$\cos 2.4 \approx -0.73739$，$\sin 2.4 \approx 0.67546$。旋转偏移向量 $\mathbf{d}_0 = [-2.2, 0.7]^\top$ 后缩放并加回 $[1.0, 0.2]^\top$，得精确终点 $\mathbf{z}(1) = \mathbf{[1.2321, -0.2042]^\top}$。

</details>

<details>
<summary>✅ 最终答案</summary>

| 积分求解器 | 2 步末端误差 | 16 步末端误差 | 收敛阶与物理表现 |
|---|---:|---:|---|
| **一阶 Euler 法** | **$2.99541$** | $0.13762$ | $O(1/N)$，2 步严重沿切线飞出螺旋 |
| **二阶中点法（RK2）** | $0.61617$ | **$0.007787$** | $O(1/N^2)$，16 步精准贴合 |

**⚠️ 常见错误陷阱**：把未蒸馏扩散/流匹配模型的推理步数参数直接从 16 改成 2 以图省算力——只要速度场仍高度弯曲，强砍步数必然触发切线飞出。

</details>

<a id="e14-13"></a>

#### E14-13 `[★ 进阶 · 实验 + 手算]`：MeanFlow 偏微分恒等式、Shortcut 自洽与单步 LSD 提速

运行 `chapter13_experiments.py` 复现 `E14-13`：延续 `E14-12` 的弯曲螺旋流，在 $(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = (0.25, 0.75)$ 检验 MeanFlow 恒等式 `(14-17)` 残差、在 $\delta = 0.5$ 检验 Shortcut 二元自洽式 `(14-16)` 残差，并核对 1 步 LSD（式 `(14-18)`）与 2 步 MeanFlow 末端误差。

最后**纸笔核算**：单次网络前向耗时 $3.2\ \mathrm{ms}$、音频帧移 $80.0\ \mathrm{ms}$ 时，16 步 + $2\times$ CFG、2 步蒸馏与 1 步 LSD 的 RTF 与提速比。

<details>
<summary>💡 提示</summary>

1. 纸笔部分直接用公式 $\mathrm{RTF} = (\mathrm{NFE} \times 3.2) / 80.0$；记住带 CFG 的 16 步模型每步要做条件与无条件两次前向，因此总 NFE 为 $16 \times 2 = 32$！
2. 蒸馏模型将 CFG 吸收进单路学生网络，因此 2 步蒸馏就是 `2 NFE`。

</details>

<details>
<summary>🔑 关键一步</summary>

MeanFlow PDE 残差 **`6.36e-11`**（中心差分截断级），Shortcut 自洽误差精确为 **`0.0`**，1 步 LSD 末端误差 **`2.29e-16`**、2 步 MeanFlow 误差 **`5.55e-17`**（机器双精度零）。

</details>

<details>
<summary>✅ 最终答案</summary>

**流式实时率纸笔核算**（帧移 $80.0\ \mathrm{ms}$，$3.2\ \mathrm{ms/NFE}$）：

| 求解与蒸馏方案 | 总 NFE | 单块耗时 | 帧移 RTF ($\downarrow$) | 相对 16 步 CFG 提速 |
|---|---:|---:|---:|---:|
| **16 步 OT-CFM + $2\times$ CFG** | $32$ | $32 \times 3.2 = 102.4\ \mathrm{ms}$ | **$1.280$**（超实时） | $1.0\times$ |
| **2 步 MeanFlow / Shortcut（免 CFG）** | $2$ | $2 \times 3.2 = 6.4\ \mathrm{ms}$ | **$0.080$** | **$16.0\times$** |
| **1 步 LSD / Latent MeanFlow** | $1$ | $1 \times 3.2 = 3.2\ \mathrm{ms}$ | **$0.040$** | **$32.0\times$** |

**⚠️ 常见错误陷阱**：遗漏 CFG 带来的 $2\times$ 前向翻倍，把 16 步 + CFG 误算成 `16 × 3.2 = 51.2 ms`（错判为可实时）。

</details>

<a id="e14-14"></a>

#### E14-14 `[★ 进阶 · 实验 + 手算]`：`Triage` Prefill 前闭式线性注意力剪枝

运行 `chapter13_experiments.py` 复现 `E14-14`（`triage_closed_form_pruner`）：在 12 维音频编码器特征（300 校准帧、200 测试帧）与模拟注意力重要度上，按式 `(14-19)` 解一次闭式岭回归（$\lambda = 0.01$），仅保留得分最高的 $\rho_{\mathrm{keep}} = 35.5\%$ 帧进入 LLM Prefill（原基线音频窗口 $22.0\ \mathrm{min}$）。验证测试集 $R^2$ 与注意力质量留存，并**纸笔核算**扩展后的有效音频窗口时长与二次 Prefill 注意力 FLOP 削减比。

<details>
<summary>💡 提示</summary>

两项系统收益可纯纸笔速算：有效窗口时长与保留率成反比（$T_{\mathrm{new}} = T_0 / \rho_{\mathrm{keep}}$），二次自注意力计算量与长度平方成正比（削减比 $1 - \rho_{\mathrm{keep}}^2$）。

</details>

<details>
<summary>🔑 关键一步</summary>

种子 1214 下，12 维特征取独立标准正态。标签为 $\max(0.05,0.8+1.8x_1-1.1x_2+0.9x_3+0.6x_4+0.15Z)$，$Z$ 为独立标准正态。岭回归不惩罚截距，保留 71/200 帧，测试 $R^2=0.809$，合成重要度留存 79.38%。固定预测只倒序测试标签，分别降为 −0.942 和 34.62%。

</details>

<details>
<summary>✅ 最终答案</summary>

- 有效音频窗口：$22.0 / 0.355 = \mathbf{61.97\ \mathrm{min}}$（扩宽约 `2.82×`）。
- 二次 Prefill 自注意力削减比：$1 - 0.355^2 = 1 - 0.1260 = \mathbf{87.4\%}$。

**⚠️ 常见错误陷阱**：把自注意力算力削减误算成线性的 $1 - 0.355 = 64.5\%$，忘记标准 Prefill 注意力矩阵大小是 $O(S^2)$。

</details>

<a id="e14-15"></a>

#### E14-15 `[★ 进阶 · 零 GPU 实验]`：`AudioTETRIS` 声学几何跳变剪枝与均匀抽帧对比

运行 `chapter13_experiments.py` 复现 `E14-15`（种子 `1215`，`audiotetris_transition_pruner`）：构造 120 帧、8 维音频特征序列，稳态元音平台由 10 处非均匀分布的单帧辅音爆发（索引 `[7, 16, 29, 43, 52, 67, 79, 88, 103, 113]`）分隔。在激进淘汰 $75.0\%$ 音频 token（仅保留 30 帧）下，按式 `(14-20)` 对比局部几何跳变 $g_t = \|\mathbf{h}_t - \mathbf{h}_{t-1}\|_2 + \|\mathbf{h}_{t+1} - \mathbf{h}_t\|_2$ 剪枝与均匀 4 倍抽帧的辅音召回率及跳变能量留存率。

<details>
<summary>💡 提示</summary>

均匀 4 倍抽帧固定取索引 `0, 4, 8, 12, ...`（全部为 4 的倍数），一眼就能数出 10 个辅音索引里只有 `16, 52, 88` 这 **3 个**是 4 的倍数（召回率必为 `3/10 = 30.0%`！）。

</details>

<details>
<summary>🔑 关键一步</summary>

| 75% 淘汰率下的剪枝策略 | 辅音爆发召回率 ($\uparrow$) | 跳变能量留存率 ($\uparrow$) |
|---|---:|---:|
| **式 (14-20) 局部跳变筛选** | **$100.0\%$**（10/10） | **$88.09\%$** |
| **均匀 $4\times$ 步长抽帧** | $30.0\%$（仅 16/52/88） | $31.62\%$ |

</details>

<details>
<summary>✅ 最终答案</summary>

**机理解析**：稳态元音相邻帧几乎重合（$g_t \approx 0$），而短暂辅音爆发在 $g_t$ 曲线上竖起尖峰，本例按局部跳变筛选比均匀抽帧多找回 7 处爆发，召回率提高 70 个百分点。这是简化算例，未运行完整的 `AudioTETRIS`。

**⚠️ 常见错误陷阱**：照搬视觉 ViT 的均匀时间抽帧处理语音——视频相邻帧变化平缓，但语音的关键辨义辅音常只有 20–40 ms，一抽就漏。

</details>

<a id="e14-16"></a>

#### E14-16 `[★ 进阶 · 纸笔 + 实验]`：`SPAR-K` 周期交替早退与分层缓存压缩算例

按式 `(14-21)` 完成两项动态计算与缓存核算（可用 `chapter13_experiments.py` 交叉核验）：

1. 32 层语音模型连续流式生成 120 帧，早退层 $L_{\mathrm{exit}} = 16$，参数取每浅层漂移 $\delta_{\mathrm{sh}} = 0.06$、衰减耦合 $\lambda_{\mathrm{kv}} = 0.94$、全深度刷新复位系数 $\kappa_{\mathrm{ref}} = 0.08$。对比“首帧后全程早退”与“每 $P = 4$ 帧执行一次全深度刷新（`SPAR-K`）”的峰值声学漂移及层计算节省率；
2. 设 FP16 长音频缓存有 32 层、8 个 KV 头，$d_k = 128$，$S = 16384$。用两组预算近似逐头分配，前 12 层保留 $25\%$，后 20 层保留 $60\%$。纸笔核算压缩后容量和节省比例。

<details>
<summary>💡 提示</summary>

1. 朴素连续早退满足一阶递推 $e_t = 0.94 e_{t-1} + 0.06$，其稳态不动点直接是 $e_\infty = 0.06 / (1 - 0.94) = 1.0$！
2. `SPAR-K` 每 4 帧里有 3 帧只算一半层数（16/32），故层计算节省率 $= (3/4) \times (16/32)$。两组预算的等效保留层数为 $12 \times 0.25 + 20 \times 0.60$。

</details>

<details>
<summary>🔑 关键一步</summary>

- 朴素连续早退在 120 帧内单调逼近不动点 $1.0$，峰值漂移高达 **`0.9994`**。
- `SPAR-K` 每 $P = 4$ 帧强制全深刷新一次（将漂移乘以 $0.08$ 复位），连续 3 帧浅层退出最多累积到峰值 **`0.1815`**（压低 $0.9994 / 0.1815 = \mathbf{5.51\times}$），同时仍省下 $(3/4) \times (16/32) = \mathbf{37.5\%}$ 层计算。

</details>

<details>
<summary>✅ 最终答案</summary>

- 单层 16K FP16 KV：$2 \times 8 \times 128 \times 16384 \times 2 / 2^{20} = 64.0\ \mathrm{MiB}$，32 层全量共 $32 \times 64 = \mathbf{2048.0\ \mathrm{MiB}}$。
- 等效保留层数：$12 \times 0.25 + 20 \times 0.60 = 3 + 12 = 15$ 层 → 压缩后容量 $15 \times 64 = \mathbf{960.0\ \mathrm{MiB}}$，净省 $(32 - 15)/32 = \mathbf{53.12\%}$。

**⚠️ 常见错误陷阱**：把浅层与深层的保留比例写反——音频浅层只需局部声学窗口，而深层承载长程语义与说话人身份，因此深层保留率应高于浅层。

</details>

<a id="e14-17"></a>

#### E14-17 `[零 GPU 实验 + 手算]`：`llama.cpp-omni` 滑窗 KV 滞回驱逐与 RoPE 后缀平移不变性

`llama.cpp-omni` 端侧运行时保留前 $N_{\mathrm{keep}} = 256$ 个系统提示 token，设置高水位 $4000$、低水位 $3500$ 的滑窗滞回驱逐策略。连续输入 45 个 1 秒多模态单元（每单元 100 token：64 视觉 + 25 音频 + 11 文本控制），请先**纸笔追踪**驱逐次数、累计丢弃 token 数、位置偏移量与终态缓存占用 $n_{\mathrm{past}}$；再运行 `chapter13_experiments.py` 在 64 维随机向量（种子 `1217`）上检验查询 $m=3850$ 与键 $n=3610$ 整体左移 $-600$ 后的 RoPE 点积误差，对比漏做平移的相位空洞误差（式 `(14-23)`）。

<details>
<summary>💡 提示</summary>

起始 $n_{\mathrm{past}} = 256$，每来 1 个单元加 100；算一下第几个单元首次严格超过 `4000`（$256 + 100k > 4000 \Rightarrow k = 38$），然后每次至少弹出几个 100-token 单元才能降到 $\le 3500$（$4056 - 600 = 3456 \le 3500$）。

</details>

<details>
<summary>🔑 关键一步</summary>

- 初始 $n_{\mathrm{past}} = 256$。第 **38** 单元进入时达 $256 + 3800 = 4056 > 4000$，触发第 1 次驱逐，弹出最老 6 个非系统单元（丢弃 `600` token），回落至 $4056 - 600 = 3456 \le 3500$。
- 再来 6 个单元（第 **44** 单元进入）时再次达 $3456 + 600 = 4056 > 4000$，触发第 2 次驱逐（再弃 `600` token），回落至 `3456`。
- 第 **45** 单元入队后终态 $n_{\mathrm{past}} = 3456 + 100 = \mathbf{3556}$。全程触发 **`2` 次**驱逐，累计丢弃 **`1200` token**，位置偏移量为 **`1200`**。

</details>

<details>
<summary>✅ 最终答案</summary>

同步左移 $-600$ 后点积误差仅为 **`4.09e-13`**（机器精度）；漏做后缀平移时新查询与旧键错位 600 步，相位空洞畸变暴增至 **`2.6508`**。

**⚠️ 常见错误陷阱**：误以为驱逐只丢 `500` token（$4056 - 500 = 3556 > 3500$ 尚未跌破低水位！）——按整秒单元驱逐必须多弹 1 个单元（共 600 token）才能回到 $\le 3500$ 安全区。

</details>

<a id="e14-18"></a>

#### E14-18 `[核心 · 纸笔手算]`：端侧多模块异步流水线与 3 GiB 内存上限核算

完成三项端侧全模态系统工程纸笔核算：

1. Token2Wav 25 Hz 流式滑窗由 25 步长主 token 与 3 帧前瞻 token 组成，计算总窗长与算法前瞻延迟；
2. Gemma 3n E4B 借每层嵌入卸载（PLE）把 8B 原始权重压至 4B 活跃 INT4 参数（$0.5\ \mathrm{B/param}$），叠加十进制 `390 MB`（$3.9 \times 10^8\ \mathrm{B}$）声学/视觉编码器与 `512 MiB` 运行缓存，核算总活跃内存（二进制 `GiB`）是否稳居 $3.0\ \mathrm{GiB}$ 手机红线以内；
3. 设三模块单轮耗时为 LLM $240.0\ \mathrm{ms}$、TTS $140.0\ \mathrm{ms}$、Token2Wav $110.0\ \mathrm{ms}$，按式 `(14-22)` 计算串行耗时、三线程异步流水线瓶颈节拍与稳态吞吐增益。

<details>
<summary>💡 提示</summary>

1. 25 Hz 对应每 token 时长 $1000 / 25 = 40\ \mathrm{ms}$。
2. 核算第 2 问时把全部字节项统一换算为字节再除以 $2^{30}$：`4.0e9 × 0.5 + 3.9e8 + 512 × 2^20`。

</details>

<details>
<summary>🔑 关键一步</summary>

总滑窗 $25 + 3 = \mathbf{28}$ token，步长 $25$ token；在 $25\ \mathrm{Hz}$（$40\ \mathrm{ms/tok}$）下，3 帧前瞻固定算法延迟为 $3 \times 40.0 = \mathbf{120.0\ \mathrm{ms}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

$$\frac{4.0 \times 10^9 \times 0.5 + 3.9 \times 10^8 + 512 \times 2^{20}}{2^{30}} = \frac{2.92687 \times 10^9}{1.07374 \times 10^9} = \mathbf{2.726\ \mathrm{GiB}} < 3.0\ \mathrm{GiB}$$

安全落在手机端 3 GiB 红线以内。

串行总耗时 $240.0 + 140.0 + 110.0 = \mathbf{490.0\ \mathrm{ms}}$；三线程重叠执行后稳态节拍由最慢瓶颈级 $\max(240.0, 140.0, 110.0) = \mathbf{240.0\ \mathrm{ms}}$ 决定，吞吐增益 $490.0 / 240.0 = \mathbf{2.042\times}$。

**⚠️ 常见错误陷阱**：误把稳态节拍（`240 ms`）等同于首包延迟（TTFA）——三线程流水线提升的是稳态吞吐节拍，第一句的首块仍需依次流经三级启动管道。

</details>

---

## 延伸阅读与核心文献

1. Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4), 65–76.
2. Kwon, W., Li, Z., Zhuang, S., et al. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM). SOSP 2023, `arXiv:2309.06180`.
3. Zheng, L., Yin, L., Xie, Z., et al. (2024). *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention). NeurIPS 2024, `arXiv:2312.07104`.
4. vLLM-Omni Team (2025–2026). *vLLM-Omni: A Framework for Efficient Multi-Modal & Any-to-Any Model Inference* (`github.com/vllm-project/vllm-omni`).
5. SGLang-Omni Team (2025–2026). *SGLang-Omni: Disaggregated Control/Data Plane Serving for Speech & Omni Models* (`github.com/sgl-project/sglang-omni`).
6. Kamahori, K., Kadekodi, R., Ghai, G., et al. (2026). *VoxServe: Streaming-Centric Serving System for Speech Language Models*. `arXiv:2602.00269`.
7. Xu, J., Guo, Z., He, J., et al. (2025). *Qwen2.5-Omni Technical Report* (TMRoPE & Sliding-Window DiT). `arXiv:2503.20215`.
8. Qwen Team (2025). *Qwen3-Omni Technical Report* (AuT 12.5 Hz & Code2Wav). `arXiv:2509.17765`; *Qwen3-TTS Technical Report* (2026), `arXiv:2601.15621`.
9. Défossez, A., Mazaré, L., Orsini, M., et al. (2024). *Moshi: A Speech-Text Foundation Model for Real-Time Dialogue* (Mimi & DepFormer). `arXiv:2410.00037`.
10. Ding, S., Meadowlark, P., He, Y., et al. (2022). *4-Bit Conformer with Native Quantization Aware Training for Speech Recognition*. Interspeech 2022, `arXiv:2203.15952`.
11. Söhler, A., Irigoyen, J., & Kirkedal, A. S. (2025). *Quantizing Whisper-small: How design choices affect ASR performance*. `arXiv:2511.08093`.
12. Geng, M., et al. (2026). *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks: A Qwen2-Audio Quantization Case Study*. `arXiv:2609.26823`.
13. Wu, H., Do, B. V., Suda, N., et al. (Meta, 2026). *T-Mimi: A Transformer-based Mimi Decoder for Real-Time On-Phone TTS*. ICASSP 2026, `arXiv:2601.20094`.
14. Kawamura, M., et al. (LY Corp., 2025). *BitTTS: Highly Compact Text-to-Speech Using 1.58-Bit Quantization and Weight Indexing*. Interspeech 2025, `arXiv:2506.03515`.
15. Lee, S.-g., Ping, W., Ginsburg, B., Catanzaro, B., & Yoon, S. (2023). *BigVGAN: A Universal Neural Vocoder with Large-Scale Training* (Snake Activation). ICLR 2023, `arXiv:2206.04658`.
16. Ye, Z., et al. (2023). *CoMoSpeech: One-Step Speech and Singing Voice Synthesis via Consistency Model*. ACM MM 2023, `arXiv:2305.06908`; Guo, Y., et al. (2023). *VoiceFlow: Efficient Text-to-Speech with Rectified Flow Matching*, `arXiv:2309.05027`.
17. Ye, Z., Ju, Z., Liu, H., et al. (2024). *FlashSpeech: Efficient Zero-Shot Speech Synthesis*. ACM MM 2024, `arXiv:2404.14700`.
18. Frans, K., Hafner, D., Levine, S., & Abbeel, P. (2024). *One Step Diffusion via Shortcut Models*. ICLR 2025, `arXiv:2410.12557`.
19. Geng, Z., Deng, M., Bai, X., Kolter, J. Z., & He, K. (2025). *Mean Flows for One-Step Generative Modeling* (MeanFlow). `arXiv:2505.13447`.
20. Boffi, N. M., Albergo, M. S., & Vanden-Eijnden, E. (2025). *How to build a consistency model: Learning flow maps via self-distillation* (LSD). NeurIPS 2025, `arXiv:2505.18825`.
21. Rouard, S., Zeghidour, N., & Défossez, A. (Kyutai, 2025). *Continuous Audio Language Models (CALM) & Pocket-TTS*. ICLR 2026, `arXiv:2509.06926`.
22. Zhu, H., et al. (Xiaomi / k2-fsa, 2025). *ZipVoice: Fast and High-Quality Zero-Shot Text-to-Speech with Flow Matching*. `arXiv:2506.13053`.
23. Wang, W., Cao, R., Guo, Y., et al. (2025). *IntMeanFlow: Few-step Speech Generation with Integral Velocity Distillation*. `arXiv:2510.07979`; Lian, S., Li, C., Li, B., et al. (2026). *dots.tts Technical Report*, `arXiv:2606.07080`; Dai, Z., Zhang, G., Ye, Z., et al. (2026). *One-Step Token-to-Waveform Generation with MeanFlow in Latent Space*, `arXiv:2606.18072`.
24. Park, K., Li, Y., Qiu, L., et al. (2026). *Audio Token Attention Is Predictable Before the Language Model Runs* (Triage). `arXiv:2609.38878`.
25. Sajid, S., Vettoruzzo, A., & Vanschoren, J. (2026). *AudioTETRIS: Token Elimination via Transitional Importance Signals for Efficient Audio LLMs*. `arXiv:2610.13600`; Farag, M. & Yang, B. (2026). *AudioScorer*, `arXiv:2610.26258`; Lee, K., Kim, H., Kim, Y., et al. (2026). *Deferred Audio Pruning with Local Audio-Visual Dynamics (A-PACK)*, `arXiv:2608.08794`.
26. Huang, H.-Y., Chiang, C.-H., & Lee, H.-y. (2026). *SPAR-K: Scheduled Periodic Alternating Early Exit for Spoken Language Models*. `arXiv:2603.09215`; Wang, Y., He, P., Gui, X., et al. (2026). *AudioKV: KV Cache Eviction in Efficient Large Audio Language Models*, `arXiv:2604.06694`.
27. Yanuka, M., Dixon, P., Finkelshtein, E., et al. (Apple & Tel Aviv Univ., 2025/2026). *Principled Coarse-Grained Acceptance for Speculative Decoding in Speech* (PCG/ASG). ICASSP 2026, `arXiv:2511.13732`; Lee, A. C.-M., Cheng, W.-S., & Chan, C. C.-K. (CUHK, 2026). *Retrieval-Based Speculative Decoding for Autoregressive Speech Synthesis*. ICASSP 2026.
28. Google DeepMind (2025–2026). *Gemma 3n (MatFormer & Per-Layer Embeddings)* & *Gemma 4 Technical Report* (`arXiv:2607.02770`, Apache-2.0).
29. OpenBMB Team (2026). *MiniCPM-o 4.5 & llama.cpp-omni On-Device Full-Duplex Runtime* (`github.com/OpenBMB/MiniCPM-o`, `llama.cpp-omni`).
30. Bian, Y., Zhang, Y., Wang, Y., et al. (2026). *Decode Before You Hear: Speculative Listening for Chunk-Interleaved Full-Duplex Speech Language Models*. `arXiv:2611.06982`.
31. Zhang, S., Yue, X., Chen, Y., et al. (2026). *Lossless Inference Acceleration for ASR via EAGLE-Style Speculative Decoding* (EAGLE-ASR). `arXiv:2610.13506`; Segal-Feldman, Y., Shamsian, A., Navon, A., et al. (2024). *Whisper in Medusa's Ear* (Whisper-Medusa), `arXiv:2409.15869`; Gandhi, S., von Platen, P., & Rush, A. M. (2023). *Distil-Whisper*, `arXiv:2311.00430`; Wei, L., Zhong, S., Xu, S., et al. (2025). *SpecASR*, `arXiv:2507.18181`.
32. Yang, L., Zhang, Z., Zhang, Z., et al. (2024). *Consistency Flow Matching: Defining Straight Flows with Velocity Consistency*. `arXiv:2407.02398`; Sabour, A., Fidler, S., & Kreis, K. (NVIDIA, 2025). *Align Your Flow: Scaling Continuous-Time Flow Map Distillation*, `arXiv:2506.14603`; Yin, T., Gharbi, M., Park, T., et al. (2024). *Improved Distribution Matching Distillation for Fast Image Synthesis* (DMD2), `arXiv:2405.14867`; Li, Y. A., et al. (2024/2025). *DMOSpeech* (`arXiv:2410.11097`) & *DMOSpeech 2* (`arXiv:2507.14988`).
33. Kim, H., Yang, J., Yu, Y., et al. (2025). *SupertonicTTS: Towards Highly Efficient and Streamlined Text-to-Speech System*. `arXiv:2503.23108`; Li, E., Larsen, A. B. L., Zhang, C., et al. (2025). *Apple Intelligence Foundation Language Models: Tech Report 2025*, `arXiv:2507.13575`.
