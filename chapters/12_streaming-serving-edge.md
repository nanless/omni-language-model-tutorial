# 第 12 章 流式推理引擎、少步蒸馏、异构量化与端侧部署

🌐 **简体中文** ｜ [English](../chapters_en/12_streaming-serving-edge.md)

一台标称近千 TFLOPS 算力的 H100 显卡，运行一个 70 亿参数的全模态语音模型，在单路实时对话中往往只用到不到百分之一的矩阵计算单元；而一旦并发路数抬高，显存带宽与声码器排队抖动会迅速把首包音频延迟推过两百毫秒的人类交互红线。反过来，如果把同一个模型直接搬到笔记本或手机上，粗暴套用全模型 4-bit 量化虽然省下了显存，却会让合成人声瞬间出现刺耳的金属滋滋声，甚至在文本指标看似毫无波动的情况下悄然抹杀情感识别能力。

前面十一章已经完整打通了全模态与语音语言模型的表征、架构、任务、全双工对话、系统工程与强化学习训练。本章进入第三部分的系统落地攻坚篇——**流式推理引擎、少步蒸馏、异构量化与端侧部署**，系统回答五个决定线上吞吐、延迟与端侧可用性的底层工程问题：流式音频解码为何受制于 HBM 带宽墙而非算力墙、生产级解耦引擎与单卡 SM 空间切分如何压住尾延迟、为何全模态模型必须服从“三子系统异构量化铁律”、少步流匹配蒸馏与长音频动态剪枝如何成倍削减计算，以及端侧全模态运行时如何借滑窗 KV 与 RoPE 后缀平移在 12 GiB 内存内实现持续实时交互。

> **前置门槛与双轨阅读指引**：本章跨越 **关卡 1B + 2b + 3（Gate 1B+2b+3）**，默认读者已掌握第 0 章的 PCM 量化信噪比、KV 缓存字节算术、1D RoPE 与 OT-CFM 直线流基础，并了解第 3～4 章的神经编解码器与 Thinker–Talker 双系统架构。正文采用双轨编排：**核心主干**涵盖 §12.1～§12.3 与 §12.5～§12.6，首遍阅读可跳过标有 `[★★ 进阶选读]` 的 §12.4 少步流匹配蒸馏与长音频动态计算以及 §12.3.1 末的二阶 Hessian 量化灵敏度。本章三个纯 NumPy 零 GPU 算法核位于 [`kv_cache_vram.py`](../codes/chapters/ch12/core/kv_cache_vram.py)、[`hetero_quantization.py`](../codes/chapters/ch12/core/hetero_quantization.py) 与 [`consistency_pruning_toy.py`](../codes/chapters/ch12/core/consistency_pruning_toy.py)，18 道练习入口为 [`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py)。

> **最小操作指标盒（流式推理与压缩部署核心口径，完整评测规范见第 13 章）**
>
> - **实时率与反实时率** $\mathrm{RTF} = T_{\mathrm{comp}} / D_{\mathrm{hop}}\ (\downarrow)$、$\mathrm{RTFx} = 1/\mathrm{RTF}\ (\uparrow)$：按音频评测红线 #3 与全局符号 `N7`，流式 $\mathrm{RTF}$ 必须按**新增帧移时长** $D_{\mathrm{hop}}$ 归一化，而非重叠窗长；$\mathrm{RTF} < 1$ 仅代表平均快于实时，并不自动保证零卡顿。
> - **首包音频延迟** $\mathrm{TTFA} / \mathrm{TTFP}\ (\downarrow)$ vs. **首字节延迟** $\mathrm{TTFB}\ (\downarrow)$：$\mathrm{TTFA}$ 从请求发出计至第一帧可播放 PCM 采样抵达；许多服务端会立刻吐出 44 字节 WAV 文件头，导致 $\mathrm{TTFB}$ 虚快数百毫秒却毫无声音。
> - **块间延迟与抖动** $\mathrm{ICL}_i\ (\downarrow)$、$\mathrm{Jitter}\ (\downarrow)$ 与 **SLO 有效吞吐** $\mathrm{Goodput}_{\mathrm{SLO}}\ (\uparrow)$：在严格 $\mathrm{TTFA}$ 上限与零播放卡顿约束下，单机可持续承接的请求速率（req/s）。
> - **内存与码率单位红线（`N7`）**：显存、内存与 KV 缓存统一使用二进制单位 `MiB`（$2^{20}\ \mathrm{B}$）与 `GiB`（$2^{30}\ \mathrm{B}$）；音频码率与网络吞吐使用十进制 `bps/kbps` 与 `MB/s`。
> - **伪影探针红线（评测红线 #4）**：量化或少步蒸馏部署前，须同步核查副语言情感准确率、高频擦音保真度与规模不变信噪失真比 $\mathrm{SI\text{-}SDR}\ (\uparrow)$，不能只看转写 WER 或译文 chrF。

---

<a name="sec-12-1"></a>

## 12.1 流式推理硬件物理：Prefill/Decode Roofline、双流 KV 缓存与解耦显存账本

与纯文本大语言模型“一次 Prefill、再逐词自回归”的单阶段循环不同，全模态语音模型构成一张**多速率有状态流式计算图**：连续声波以 16～24 kHz 涌入因果编码器，在 12.5～50 Hz 下与视频和文本 token 汇聚到 Thinker 推理主干，再经 Talker 声学主干与因果或流匹配声码器逐块还原为 24 kHz 波形。要为这套流水线做好容量规划，第一步是厘清硬件 Roofline 与显存账本的硬物理边界。

<a name="sec-12-1-1"></a>

### 12.1.1 物理与信息论直觉：为何流式音频解码卡死在 HBM 带宽墙

把一块现代数据中心 GPU 想象成一座配备百名顶级大厨的巨型厨房：矩阵计算单元（Tensor Core）相当于大厨挥刀切菜的速度，而高带宽显存（HBM3）相当于从冷库往灶台运送食材的唯一走廊。一次全模态对话分成截然不同的两道工序。

在**Prefill**阶段，系统把用户刚说完的几秒音频、几帧视频与长系统提示打包送进模型，一次性算完上千个 token。食材搬进厨房一次，就能连做上千道菜，大厨火力全开，瓶颈在于算力本身。

到了**流式解码（Decode）**阶段，模型每 40～80 ms 必须吐出下一个文本或声学 token，才能赶上扬声器的实时播放节拍。每生成一个 token，显卡都要把几十亿个权重参数从 HBM 走廊完整搬运一遍，却只拿它乘以一个孤零零的向量。大厨们几乎全程站在灶台边空等食材送达，此时即使换上算力翻倍的新卡，若显存带宽没有同步拓宽，单路音频生成速度也纹丝不动。

<a name="sec-12-1-2"></a>

### 12.1.2 Roofline 算术强度与 H100 并发路数天花板：五步完整推导

下面严格按照五步展开协议，定量推导线性投影层在 Prefill 与 Decode 阶段的算术强度，并由此给出单卡 H100 的实时流式并发路数上限。

#### 第一步与第二步：物理直觉与极小手算玩具例

算术强度（Arithmetic Intensity）$I$ 定义为每次浮点运算所分摊的显存读写字节数的倒数，单位为 $\mathrm{FLOP/B}$。先看一块 H100 SXM GPU 的公开硬件参数：FP16/BF16 稠密矩阵峰值算力 $P_{\max} = 989\ \mathrm{TFLOPS}$，HBM3 峰值带宽 $B_{\mathrm{HBM}} = 3.35\ \mathrm{TB/s}$。两者的比值称为硬件**屋顶拐点（Ridge Point）** $I^*$：

$$I_{\mathrm{FP16}}^* = \frac{989 \times 10^{12}\ \mathrm{FLOP/s}}{3.35 \times 10^{12}\ \mathrm{B/s}} \approx \mathbf{295.22\ \mathrm{FLOP/B}}$$

如果改用 FP8 矩阵乘（峰值算力翻倍至 $1979\ \mathrm{TFLOPS}$，带宽仍为 $3.35\ \mathrm{TB/s}$），屋顶拐点进一步抬升至 $I_{\mathrm{FP8}}^* \approx \mathbf{590.75\ \mathrm{FLOP/B}}$。这意味着每个从 HBM 搬出来的字节至少要支撑约 295 次 FP16 运算，Tensor Core 才不会被饿死。

再手算一个典型 Transformer 线性层 $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$，取维度 $d_{\mathrm{in}} = d_{\mathrm{out}} = 4096$，权重与激活均采用 FP16（每元素 $b_w = b_a = 2\ \mathrm{B}$）：

1. **单路解码（$M = B \cdot S_{\mathrm{step}} = 1$）**：乘加浮点运算量为 $2 \times 1 \times 4096^2 = 33{,}554{,}432\ \mathrm{FLOP}$；需要从显存读取权重 $2 \times 4096^2 = 33{,}554{,}432\ \mathrm{B}$ 与读写输入输出激活 $2 \times 1 \times 8192 = 16{,}384\ \mathrm{B}$。二者相除得 $I = 2048 / 2049 \approx \mathbf{0.9995\ \mathrm{FLOP/B}}$。该数值不到 H100 拐点的千分之四，计算单元利用率仅有 $0.9995 / 295.22 \approx \mathbf{0.339\%}$。
2. **批量并发解码（$B = 32,\ S_{\mathrm{step}} = 1 \Rightarrow M = 32$）**：权重只需搬运一次，由 32 路会话摊销，算术强度升至 $\mathbf{31.508\ \mathrm{FLOP/B}}$，依然远低于 $295.22\ \mathrm{FLOP/B}$，仍处于显存带宽受限区。
3. **长音频 Prefill（$B = 1,\ S_{\mathrm{step}} = 2048 \Rightarrow M = 2048$）**：运算量增至 $2 \times 2048 \times 4096^2$，总搬运字节为 $2 \times 4096^2 + 2 \times 2048 \times 8192 = 4 \times 4096^2$，算术强度跃升至 $\mathbf{1024.0\ \mathrm{FLOP/B}} > 295.22\ \mathrm{FLOP/B}$，达到 **100%** 算力受限区。

#### 第三步：零跳步数学推导与退化极限自检

给定硬件峰值算力 $P_{\max}$（$\mathrm{FLOP/s}$）与显存有效带宽 $B_{\mathrm{HBM}}$（$\mathrm{B/s}$），经典 Roofline 模型给出任意核函数在算术强度 $I$ 下的可达算力上界：

$$I^* = \frac{P_{\max}}{B_{\mathrm{HBM}}}, \qquad P_{\mathrm{att}}(I) = \min\!\left(P_{\max},\; I \cdot B_{\mathrm{HBM}}\right) \tag{12-1}$$

设 batch size 为 $B$、单步处理 token 数为 $S_{\mathrm{step}}$，记总步长 $M = B \cdot S_{\mathrm{step}}$。对线性投影 $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$，输入矩阵维度为 $M \times d_{\mathrm{in}}$，权重矩阵维度为 $d_{\mathrm{out}} \times d_{\mathrm{in}}$。

一次矩阵乘包含 $M d_{\mathrm{in}} d_{\mathrm{out}}$ 次乘法与同样多次加法，总浮点运算量为 $F = 2 M d_{\mathrm{in}} d_{\mathrm{out}}$。内存流量由权重读取与输入/输出激活读写相加构成，由此写出精确算术强度：

$$I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{2 M d_{\mathrm{in}} d_{\mathrm{out}}}{b_w d_{\mathrm{in}} d_{\mathrm{out}} + b_a M (d_{\mathrm{in}} + d_{\mathrm{out}})} = \frac{2}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{out}}} + \dfrac{1}{d_{\mathrm{in}}}\right)} \tag{12-2}$$

**退化极限自检**：第一，当 $M \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$（典型流式解码小批量区），分母第一项占主导，$I \approx 2M / b_w$。把权重从 FP16 压到 FP8 或 INT4，算术强度立刻成倍提升，单步解码时延近似减半。

第二，当 $M \to \infty$（长序列 Prefill 或超大批量），$b_w / M \to 0$，算术强度收敛到仅由隐藏维度决定的渐近上界 $I_\infty = \frac{2 d_{\mathrm{in}} d_{\mathrm{out}}}{b_a(d_{\mathrm{in}} + d_{\mathrm{out}})}$（方阵时化简为 $d/b_a$）。

将上述带宽模型拓展到多路并发实时语音服务。设每步活跃参数量为 $P_{\mathrm{act}}$、权重字节宽为 $b_w$，总活跃权重字节 $W_{\mathrm{bytes}} = P_{\mathrm{act}} b_w$；每路上下文长度为 $S$，单 token 全层 KV 占 $K_{\mathrm{tok}}$ 字节。

在 $C$ 路并发同步解码下，每帧音频（帧率 $f_r$，帧移 $D_{\mathrm{hop}} = 1/f_r$）读取权重一次、各路 KV 共 $C \cdot S \cdot K_{\mathrm{tok}}$ 字节。记带宽有效利用率为 $\eta_{\mathrm{bw}} \in (0, 1]$（实测多在 $0.70\sim 0.80$），单步耗时与实时并发上限满足：

$$t_{\mathrm{step}}(C) = \frac{W_{\mathrm{bytes}} + C \cdot S \cdot K_{\mathrm{tok}}}{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}} \le \frac{1}{f_r} \quad\Longrightarrow\quad C_{\max} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{12-3}$$

式 `(12-3)` 的分子清晰揭示了在线语音服务的**三重杠杆**：降低编解码器帧率 $f_r$（从 $50\ \mathrm{Hz}$ 压到 $12.5\ \mathrm{Hz}$ 让单帧可用搬运预算立刻扩大 4 倍）、压缩活跃权重 $W_{\mathrm{bytes}}$（如 MoE 稀疏激活或 FP8 量化），以及借助 GQA 与 FP8 KV 压低 $K_{\mathrm{tok}}$。

在实验 `E12-02` 中，我们以 32 层、8 个 KV 头、头维 128 的主干（单 token FP16 KV 占 $128\ \mathrm{KiB}$）在 1×H100（$\eta_{\mathrm{bw}}=0.75$）上测算 10 分钟音频会话（$12.5\ \mathrm{Hz}$ 含 $7500$ 音频 token，连同系统提示取 $S=8192$）：

- **7.6B 稠密 FP16 模型**（类似 Moshi `arXiv:2410.00037` 量级）：单步耗时 $6.477\ \mathrm{ms}$，在 $80\ \mathrm{ms}$ 预算内带宽上限为 **173 路**。需注意此处尚未计入 80 GiB 显存容量本身对 KV 驻留量的上限，线上规划须对带宽与容量二者取最小值。
- **3.3B 稀疏激活 MoE FP8 模型**（类似 Qwen3-Omni-30B-A3B `arXiv:2509.17765` 激活规模配 FP8 KV）：单步耗时压至 $1.527\ \mathrm{ms}$，带宽理论上限跃升至 **368 路**。
- **50 Hz 全双工双轨长音频反例**（10 分钟双轨高达 $S = 60{,}000$ token，帧移仅 $20\ \mathrm{ms}$）：单路 KV 就高达 $7.32\ \mathrm{GiB}$，H100 带宽上限骤降至仅 **4 路**。这也直观解释了为何第 3 章的 $12.5\ \mathrm{Hz}$ 甚至 $6.25\ \mathrm{Hz}$ 低帧率编解码器是全模态规模化商用的生死线。

#### 第四步与第五步：图示导读与失效边界

![图59 全模态流式推理 Prefill 与 Decode 阶段 Roofline 算术强度及 HBM 带宽并发上限](../figures/fig59_ch12_prefill_decode_roofline.png)

读 **图 59** 时，请特别留意对数坐标上的两处折点：左侧斜坡是 HBM 带宽墙，右侧水平平台是 Tensor Core 算力墙；$B=1$ 流式解码深陷左下角内存墙底端，必须依靠连续批处理（Continuous Batching）、权重低比特量化与低帧率 Codec 才能把工作点向右推近屋顶拐点。

> **本节失效边界**：式 `(12-3)` 假设核函数启动与宿主调度开销可忽略，且仅给出带宽天花板；当模型部署未启用 CUDA Graph 时，小批量 Python 调度延迟会提前截断吞吐，而长上下文并发往往会先撞上显存容量上限 $M_{\mathrm{VRAM}}$ 再撞上带宽上限，工程容量规划必须同时核算 $\min(C_{\max}^{\mathrm{BW}},\, C_{\max}^{\mathrm{VRAM}})$。

<a name="sec-12-1-3"></a>

### 12.1.3 双流 Thinker–Talker GQA KV 缓存与音频上下文显存总账

真实的全模态推理系统（如 Qwen2.5-Omni `arXiv:2503.20215`、Qwen3-Omni 与 MiniCPM-o 4.5）并非只维护一套 KV 缓存，而是同时驻留四类异构状态：因果音频编码器的卷积环形缓冲与局部窗口缓存、Thinker 多模态主干的全局 KV 缓存、Talker 声学自回归主干的 KV 缓存，以及流式声码器的潜空间滑窗工作区。

| 缓存与状态组件 | 承载内容 | 随通话时长增长规律 | 生产 Serving 关键含义 |
|---|---|---|---|
| **音频编码器状态** | 因果 Conv1D 尾缓冲 $(K-1)d$ + 块状窗口 KV（如 AuT / Mimi） | $O(1)$ 常数或有界滑窗 | 须按 WebSocket / WebRTC 会话跨轮持久化 |
| **Thinker KV 缓存** | 文本 + 音频 + 视频交错序列的多层多头键值张量 | $O(B \cdot S_{\mathrm{think}})$ 线性增长 | 最大显存消耗项；长对话需 GQA、PagedAttention 与滑窗驱逐 |
| **Talker KV 缓存** | 声学码本自回归主干（12.5～50 Hz）键值张量 | $O(B \cdot S_{\mathrm{talk}})$ 线性增长 | 隐藏维较小但每 20～80 ms 高频步进；极度依赖 CUDA Graph |
| **深度 / MTP 状态** | 单帧内 $Q$ 层残差码本预测微步状态（DepFormer / MTP） | $O(Q)$ 逐帧重置 | 显存极小，位于每帧最内层延迟关键路径 |

按照全局符号 `N4`（双系统上标 $^{\mathrm{think}}, ^{\mathrm{talk}}$）与 `N7`（严格二进制 `MiB`/`GiB`），服务 $B$ 路并发会话的总显存需求可精确展开为六项之和：

$$\begin{aligned}
M_{\mathrm{total}} &= M_{\mathrm{weights}} + M_{\mathrm{KV}}^{\mathrm{think}} + M_{\mathrm{KV}}^{\mathrm{talk}} + M_{\mathrm{enc}} + M_{\mathrm{voc}} + M_{\mathrm{ovh}}, \\
M_{\mathrm{weights}} &= P_{\mathrm{think}} b_{\mathrm{think}} + P_{\mathrm{talk}} b_{\mathrm{talk}} + P_{\mathrm{enc}} b_{\mathrm{enc}} + P_{\mathrm{voc}} b_{\mathrm{voc}}, \\
M_{\mathrm{KV}}^{(\cdot)} &= 2\, L_{\mathrm{lyr}}^{(\cdot)}\, B\, n_{\mathrm{kv}}^{(\cdot)}\, d_k^{(\cdot)}\, S^{(\cdot)}\, b_{\mathrm{kv}}
\end{aligned} \tag{12-4}$$

其中 $b_{(\cdot)} \in \{0.5\ (\mathrm{INT4}),\, 0.56\ (\mathrm{Q4\_K\_M}),\, 1.0\ (\mathrm{FP8/INT8}),\, 2.0\ (\mathrm{FP16/BF16})\}$ 为单参数字节数。

**纸笔复算案例：9B 端侧全模态模型部署账本（对应 `E12-03`）**。以类似 MiniCPM-o 4.5 的 9B 全模态架构为例，在单路 $B=1$、Thinker 保留 $S^{\mathrm{think}}=8192$ token、Talker 保留 $S^{\mathrm{talk}}=2048$ token、FP16 KV（$b_{\mathrm{kv}}=2$）下逐项核算：

1. **异构权重**：8B Thinker 采用 `Q4_K_M`（$0.56\ \mathrm{B/param}$）占 $4.172\ \mathrm{GiB}$（十进制 $4.48\ \mathrm{GB}$），0.35B Talker、0.45B 编码器与 0.20B 声码器保持 FP16（$2.0\ \mathrm{B/param}$）共占 $1.863\ \mathrm{GiB}$（十进制 $2.00\ \mathrm{GB}$），总权重 $6.48 \times 10^9\ \mathrm{B} = \mathbf{6.035\ \mathrm{GiB}}$。注意声码器权重（$0.373\ \mathrm{GiB}$）仅占全部权重的 **6.17%**，这为 §12.3 “坚决不压缩声码器精度”埋下最直接的经济依据。
2. **Thinker GQA KV 缓存**（36 层、8 个 KV 头、$d_k=128$）：$2 \times 36 \times 1 \times 8 \times 128 \times 8192 \times 2 = 1{,}207{,}959{,}552\ \mathrm{B} = \mathbf{1152.0\ \mathrm{MiB}}$（与第 0 章 KV 缓存显存公式误差严格为 $0.0$）。
3. **Talker KV 缓存**（20 层、4 个 KV 头、$d_k=64$）：$2 \times 20 \times 1 \times 4 \times 64 \times 2048 \times 2 = 41{,}943{,}040\ \mathrm{B} = \mathbf{40.0\ \mathrm{MiB}}$。
4. **编码激活 + 声码器工作区 + 运行时上下文开销**：$512 + 512 + 1536 = 2560\ \mathrm{MiB} = \mathbf{2.500\ \mathrm{GiB}}$。
5. **总运行显存**：$6.035 + 1.125 + 0.039 + 2.500 = \mathbf{9.699\ \mathrm{GiB}}$。这与社区在 12 GiB 消费级显卡和 16 GiB 统一内存 Mac 上实测 9～11 GiB 运行门槛完全吻合。

至于音频自身的“上下文税”，实验 `E12-03` 同时核算了 10 分钟通话的 token 增速：在 $12.5\ \mathrm{Hz}$ 单工下新增 **7,500** 音频 token，双工同时缓存听/说两轨即翻倍至 **15,000** token；若退回到 $50\ \mathrm{Hz}$ 编解码器，单工 10 分钟便暴涨至 **30,000** token。

<a name="sec-12-1-4"></a>

### 12.1.4 实时率、首包音频陷阱与编解码器层面的投机解码加速

在线上评测流式系统时，三项指标最容易被混淆或粉饰。设第 $i$ 个声学块的计算耗时为 $T_{\mathrm{comp}, i}$，新推进的音频帧移时长为 $D_{\mathrm{hop}}$，客户端到达时刻为 $t_{\mathrm{arr}, i}$，首帧可播放 PCM 抵达时刻为 $\mathrm{TTFA}$：

$$\begin{aligned}
\mathrm{RTF} &= \frac{\overline{T}_{\mathrm{comp}}}{D_{\mathrm{hop}}}, \qquad \mathrm{RTFx} = \frac{1}{\mathrm{RTF}}, \qquad \mathrm{ICL}_i = t_{\mathrm{arr}, i} - t_{\mathrm{arr}, i-1}, \\
\mathrm{Jitter}_{\mathrm{MAD}} &= \frac{1}{N - 1}\sum_{i=2}^{N}\bigl|\mathrm{ICL}_i - \overline{\mathrm{ICL}}\bigr|, \qquad
\mathrm{Goodput}_{\mathrm{SLO}} = \frac{\#\{\mathrm{TTFA} \le T_{\mathrm{SLO}} \;\land\; \mathrm{stalls} = 0\}}{T_{\mathrm{window}}}
\end{aligned} \tag{12-5}$$

实验 `E12-04` 暴露了两个高频工程假象：

1. **TTFB 44 字节文件头幻觉**：流式 HTTP 接口在收到请求后 `14.0 ms` 立即冲刷出 44 字节 RIFF/WAV 文件头，监控面板上的 $\mathrm{TTFB}$ 看似极其亮眼；但首段可听 PCM 直到 `218.0 ms` 才到达，真实 $\mathrm{TTFA}$ 隐藏着整整 **`204.0 ms`** 的无声黑洞。
2. **平均 $\mathrm{RTF} < 1$ 仍照样卡顿**：对 80 ms 帧移音频，若连续 8 个块的计算耗时为 `[62, 68, 66, 146, 62, 60, 60, 60] ms`，平均 $\mathrm{RTF} = \mathbf{0.9125} < 1$（$\mathrm{RTFx} = 1.096\times$），似乎快于实时；然而第 4 块（0 起始索引 3）遭遇 `146 ms` 的 GPU 调度尖峰（$\mathrm{Jitter}_{\mathrm{MAD}} = 20.408\ \mathrm{ms}$），零抖动缓冲下立即触发 **3 次连续迟到卡顿**（最大迟到 `40.0 ms`），必须预置至少 `45 ms` 抖动缓冲才能归零——而这 `45 ms` 会直接叠加到用户的端到端对话延迟上。

除第 4 章已系统推导的延迟模式、Depth Transformer 与多 token 预测（MTP，一次主干前向同时吐出多步或多层 RVQ 码元，直接摊销 HBM 权重搬运）外，2025～2026 年的解码加速前沿延伸到了**编解码器级投机解码（Codec-Level Speculative Decoding）**。设轻量草稿模型连续猜测 $K$ 个 token，单步草稿成本为主模型单步的 $\gamma$ 倍（如 $\gamma = 0.12$），目标模型并行一次校验的几何逐词接受率为 $\alpha \in [0, 1)$，则单次校验期望接收 token 数与有效提速比为：

$$\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr] = \sum_{j=0}^{K}\alpha^j = \frac{1 - \alpha^{K+1}}{1 - \alpha}, \qquad S_{\mathrm{spec}}(\alpha, K, \gamma) = \frac{\mathbb{E}\bigl[L_{\mathrm{acc}}\bigr]}{1 + K\gamma} \tag{12-6}$$

在离散声学码本上，传统文本的**精确索引匹配**接受率极低（多在 $\alpha \approx 0.30\sim 0.40$），因为声学特征空间中往往有数十个相邻码字在人耳听感上毫无差别，草稿猜中近邻码字却被严格拒绝。

2025～2026 年的语音与音频投机解码沿**声学编解码器、全双工监听与语音识别**三条主线并行演进：

- **编解码器感知与检索起草**：Yanuka 等人（Apple 与特拉维夫大学，ICASSP 2026，`arXiv:2511.13732`）提出**原则性粗粒度接受（PCG）**与**声学相似群（ASG）**，将感知等价的码字聚为重叠相似群并给出群级精确分布保证；Lee 等人（香港中文大学，ICASSP 2026）则提出面向自回归语音合成的**基于检索的投机解码（Retrieval-Based Speculative Decoding）**，直接从声学检索库抽取高频候选续写而非依赖粗细跨层猜测。在 `E12-04` 中（$K=4, \gamma=0.12$），精确匹配 $\alpha=0.35$ 仅获 `1.034×` 微弱提速，而 ASG 将接受率抬升至 $\alpha=0.78$ 后，期望单次吐出 `3.23` token，实际提速跃升至 **`2.185×`**。
- **全双工静音预起草——`Speculative Listening`（Bian 等人，CUHK-SZ / Amphion，`arXiv:2611.06982`）**：针对分块交错全双工语音模型在等待入站音频时 GPU 空转的痛点，作者在实测中揭示了**“静音假设”（Silence Hypothesis）**——在 **`95.3%`** 的分块中，入站音频不会改变目标输出，且发生分歧时 **`88%`** 立即出现在**首个输出 token**。模型据此在空闲监听窗口假设静音提前起草下一分块，并在跨块假设池中保留次优首词分支；真实音频抵达后执行无损精确校验（免重训、分布严格一致）。在 `TickTock-Bench` 八项任务上实现发言块 **`2.6–2.8×`**、工具调用块最高 **`23.4×`** 无损加速，平均解码延迟削减 **`-73%`**（降至 `74–241 ms`），最大实时滞后暴降 **`-94.4%`**。
- **语音识别投机解码栈**：在 ASR 侧，**`EAGLE-ASR`**（`arXiv:2610.13506`）引入融合声学编码器特征与目标解码器隐状态的特征级 `Speech-Draft` 起草头，在 Whisper 与 Conformer 上实现 **`1.9×–2.4×`** 无损加速；**`Whisper-Medusa`**（`arXiv:2409.15869`）通过多头并行起草减少解码步数；**`Distil-Whisper`**（`arXiv:2311.00430`）充当轻量标准草稿模型；**`SpecASR`**（`arXiv:2507.18181`）则面向 LLM-ASR 实施自适应起草长度调度。

---

<a name="sec-12-2"></a>

## 12.2 生产级全模态流式 Serving 引擎：阶段解耦与 GPU SM 空间切分

在实验室用 PyTorch 同步脚本跑通单句音频推理并不困难，但一旦放进多用户并发集群，Thinker、Talker 与声码器截然不同的硬件画像会立刻互相踩踏。2025～2026 年，生产级全模态推理引擎沿着**跨卡多阶段解耦**与**单卡内 SM 空间切分**两条路径实现了数量级突破。

<a name="sec-12-2-1"></a>

### 12.2.1 多阶段异构计算失配与三项通用 Serving 基石

把 Thinker、Talker、编码器与声码器塞进同一个同步循环会产生严重的资源失配：Thinker 解码受限于 HBM 带宽，而音频编码器与流匹配 DiT / 因果卷积声码器属于密集算力受限或卷积受限负载。如果不拆开执行流，一个长音频 Prefill 或声码器扩散循环就会把同卡所有在线对话的 Talker 首包挡在队尾，造成 p99 延迟雪崩。

现代语音与全模态 Serving 引擎在架构分化之前，首先共同夯实了三项系统级基石：

1. **语音提示与系统前缀缓存（Prefix Caching）**：零样本声音克隆 TTS 与固定人设 Voice Agent 在每轮对话开头反复拼入相同的系统提示与参考音频特征。引擎通过前缀哈希（如 RadixAttention 与 `use_spk2info_cache`）把热点人设的 KV 块与说话人嵌入常驻分页显存，彻底省去重复编码与 Prefill，在 CosyVoice Triton 单流基准上可将 P50 首块延迟由约 `220 ms` 压低至 `185 ms`。
2. **定步长 Talker 与声码器的 CUDA Graph 捕获**：小批量 Talker 每秒要触发数十次 20～36 层前向，在 PyTorch 即时执行模式下 CPU 内核发射开销往往超过 GPU 计算本身，造成剧烈 $\mathrm{ICL}$ 抖动。按 batch size 分桶（$B \in \{1,2,4,8,16\}$）预捕获静态 CUDA Graph，能将整轮解码合并为单次宿主发射。工程上须留意一个真实边界：流式声码器遇到变长尾块或边界填充时会破坏静态外图，通常需采用“固定主块走 CUDA Graph + 变长尾块走定制 Triton 核”的混合调度。
3. **异步微块流式交接（Async Micro-Chunk Handoff）**：彻底拆除“等 Thinker 写完一整句文字再启动 Talker、等 Talker 吐完所有码本再启动声码器”的整句栅栏，改为每累积 1～$N$ 帧声学 token 即刻异步投递给下游。

<a name="sec-12-2-2"></a>

### 12.2.2 跨卡阶段解耦：`vLLM-Omni`、`SGLang-Omni` 与 `TRT-LLM + Triton`

跨卡解耦将全模态推理拆成独立扩缩容的阶段副本池，各阶段按自身计算瓶颈匹配最合适的并行策略与卡数，但同时也引入了一项纯文本引擎从未面对的跨阶段通信难题。

在第 4 章介绍的 Qwen2.5/3-Omni 等解耦双系统模型中，Thinker 传给 Talker 的不只是 4 字节的整数 token ID，而是保留了语调、重音与情绪线索的**高维连续隐状态向量** $\mathbf{h}_t \in \mathbb{R}^{d_{\mathrm{think}}}$。对 batch size $B$、音频/文本同步速率 $f_r$、隐藏维 $d_{\mathrm{think}}$、字节宽 $b_h$ 的集群，跨阶段隐状态带宽与离散 token ID 带宽之比为：

$$\mathrm{BW}_{\mathrm{hid}} = B \cdot f_r \cdot d_{\mathrm{think}} \cdot b_h, \qquad \frac{\mathrm{BW}_{\mathrm{hid}}}{\mathrm{BW}_{\mathrm{id}}} = \frac{d_{\mathrm{think}} \cdot b_h}{4} \tag{12-7}$$

以 $d_{\mathrm{think}} = 4096$、FP16（$b_h = 2$）为例，实验 `E12-05` 核算该膨胀倍数为精确的 **`2048.0×`**。在 32 路 $12.5\ \mathrm{Hz}$ 并发下，隐状态带宽达 `3.277 MB/s` 而 token ID 仅 `1.6 KB/s`，高并发千路级与多模态视觉特征交接时会迅速升至 GB/s 量级，因此生产引擎必须采用零拷贝共享内存（SHM）、NVLink/NCCL 或 RDMA（NIXL / Mooncake）作为数据面通道，而非 JSON/HTTP 序列化。

![图125 全模态多阶段解耦 Serving（Thinker–Talker–Code2Wav 异步张量面与前缀缓存）概念拓扑](../figures/fig125_concept_disaggregated_serving.png)

结合 **图 125**，当前开源与企业级生态形成了三大跨卡生产引擎：

1. **核心 `vLLM` 与 `vLLM-Omni`**（`vllm-project/vllm`，`arXiv:2309.06180`）：核心 `vLLM`（Apache-2.0）依托 PagedAttention 原生承载单阶段音频理解与识别模型（Whisper、Qwen2-Audio、Voxtral、Ultravox 与支持原生音频的 Gemma 4 子集）；**`vLLM-Omni`**（`vllm-project/vllm-omni`）在其上将完整生成流水线显式解耦为 **Thinker → Talker → Code2Wav / DiT 声码器** 三个独立副本池，经 `OmniRouter` 与 `OmniConnector` 异步张量平面零拷贝传递微块，原生支持 Qwen3-Omni、Qwen2.5-Omni、MiniCPM-o 4.5、Qwen3-TTS（`arXiv:2601.15621`）、CosyVoice 3 与 Fish Speech。在官方 NVIDIA A100 单流对照中，它将 Qwen3-Omni 首包延迟从 Hugging Face 同步基线的 **`426,078 ms`（426 s）骤降至 `1,164 ms`（降幅 `99.73%`）**，RTF 从 `2.08` 压至 **`0.21`**，10 路并发仍稳住 RTF `0.74 < 1`；在 H100/H200 上运行 Qwen3-TTS 时，首包延迟进一步压至 **`64 ms`**（RTF `0.16`，提速 **`242.39×`**）。
2. **`SGLang-Omni`**（基于 `SGLang` `arXiv:2312.07104`，`sgl-project/sglang-omni`）：将系统纵向切分为**控制面（Control Plane）**与**中继数据面（Relay Data Plane，支持 SHM / NCCL / NIXL / Mooncake IPC）**，把 RadixAttention 前缀树复用与 WebSocket `/v1/realtime` 全双工打断取消原语合为一体。借助静态 CUDA Graph 捕获流匹配（CFM）声学解码器，在 H200 / RTX 5090 单流上把 RTF 压缩至 **`0.0513`**（倒数达 `19.49×`，官方端到端实测 `19.65× RT`），吞吐较 eager 基线提升 `2.93×`。
3. **`TensorRT-LLM + Triton Inference Server`**：企业级 C++/CUDA 编译栈，依靠 Triton 的**解耦双向 gRPC 模式（Decoupled Mode）**与**业务逻辑脚本（BLS）**在 GPU 显存内零拷贝串联 TensorRT-LLM 与 TensorRT 声码器，配合连续批处理（In-Flight Batching）避免队列堆积。在语音识别侧，Whisper-large-v3-turbo 在单张 H100 上处理 4 秒音频块耗时约 `96 ms`（RTF `0.024`，1～8 并发延迟几乎持平），在 8×H100 MIG 实例汇总吞吐高达 **`~2,400× RTFx`**；在语音合成侧，CosyVoice 2 在 RTX 4090 / L20 上较 HF PyTorch 实现约 `4×` LLM 加速，1/2/4/6 并发平均 RTF 依次为 `0.114 / 0.188 / 0.291 / 0.398`。

<a name="sec-12-2-3"></a>

### 12.2.3 单卡内 GPU SM 空间切分：`VoxServe` 三车道抢占调度与吞吐模型

跨卡解耦非常适合百亿参数大模型集群，但对于 1B～7B 级语音模型（如 Qwen3-TTS-1.7B），把 LM 和轻量神经声码器拆到两张 H100 上既浪费算力又增加跨卡通信开销；而把二者塞在同一张卡上轮流独占运行，又会触发严重的**队头阻塞（Head-of-Line Blocking）**：声码器突发批量推理会拖慢新请求的首包 LM 步进，反之长批次 LM 也会让正在播放的音频流错过 80 ms 块死线导致卡顿。

**`VoxServe`**（`arXiv:2602.00269`）提出了一套极具启发性的单卡级解法——**GPU 流多处理器（SM）空间切分与三车道紧急度感知调度**。以拥有 132 个 SM 的单张 NVIDIA H100 为例，VoxServe 利用 CUDA 绿色上下文（Green Contexts / MPS SM 分区）把显卡在空间上切分为常驻的 **LM 车道（100 SMs）** 与 **后台 Codec 车道（32 SMs）**，同时保留一条覆盖全卡 132 SMs 的**满卡紧急车道（Full-GPU Urgent Lane）**：

- **常规态空间重叠**：LM 车道在 100 个 SM 上持续批处理语音 token 解码，后台 Codec 车道在另外 32 个 SM 上并行把已就绪的声学块渲染为 PCM 波形，二者互不抢占执行队列。
- **紧急态全卡抢占**：一旦出现两类高危任务——① 刚到达请求的**第一块音频（TTFA 关键路径）**，或 ② 距离客户端播放死线迫在眉睫的**临期块（防卡顿防线）**——紧急车道立即抢占全卡 SM 优先放行，牢牢兜住 p99 尾延迟。

我们可以用耦合分区容量模型刻画两类负载对 SM 数量 $S_{\mathrm{LM}}, S_{\mathrm{cod}}$（$S_{\mathrm{LM}} + S_{\mathrm{cod}} \le S_{\mathrm{tot}}$）的亚线性缩放关系。由于 LM 解码偏带宽受限（缩放指数 $\beta_{\mathrm{LM}} \approx 0.55$）而声码器偏计算受限（缩放指数 $\beta_{\mathrm{cod}} \approx 0.82$），系统稳态有效吞吐受限于两分区容量的短板：

$$R_{\mathrm{cap}}(S_{\mathrm{LM}}, S_{\mathrm{cod}}) = \eta_{\mathrm{host}}\, \eta_{\mathrm{urg}} \cdot \min\!\left(R_{\mathrm{LM}}^0 \left(\frac{S_{\mathrm{LM}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{LM}}},\; R_{\mathrm{cod}}^0 \left(\frac{S_{\mathrm{cod}}}{S_{\mathrm{tot}}}\right)^{\beta_{\mathrm{cod}}}\right) \tag{12-8}$$

式 `(12-8)` 清晰展示了为何 SM 切分存在唯一最优点：若给 Codec 分得太少（如 `116/16 SM`），$R_{\mathrm{cod}}$ 成为短板引发**声码器饥饿**，哪怕 LM 还有大量富余算力也无济于事；若完全不切分（`132/0 SM` 串行共享），虽然瞬时算力最大，却因队头阻塞导致 p99 吞吐急剧塌缩。

![图60 VoxServe 单卡 H100 SM 空间切分（100/32 SM）与三车道异步调度的 200 ms TTFA 吞吐对比](../figures/fig60_ch12_voxserve_sm_partition.png)

结合 **图 60**，下面严格区分 `arXiv:2602.00269` 在单张 H100 上跑 Qwen3-TTS-1.7B（LibriTTS 负载，`200 ms TTFA` 零卡顿 SLO）的**原论文实测**与 `E12-06` 的**本地解析玩具模型**复现：

- **`VoxServe` 平衡切分（100/32 SM + 异步三车道）**：论文实测在 90% SLO 下扛住 **`48 req/s`**，在严苛的 **99% SLO** 下依然稳守 **`44 req/s`**，较 `SGLang-Omni`（32 req/s @ 90% / 12 req/s @ 99%）分别提升 **`1.5×`** 与 **`3.67×`**，较 Nari Labs（18 req/s @ 99%）提升 `2.44×`；本地式 `(12-8)` 解析模型预测值对应为 `48.56 / 44.53 req/s`。
- **消融验证短板定律**：论文实测中，关闭 SM 切分跌至 `42 req/s`（90%）；失衡切分 `116/16 SM` 因声码器 SM 饥饿跌至 `34 req/s`（90%）；退回同步宿主循环则跌至 `38 req/s`（90%）与 `30 req/s`（99%）。本地玩具模型 `E12-06` 给出一致排序与短板归因：串行无切分为 `42.00 / 30.24 req/s`，`116/16 SM` 声码器饥饿跌至 `27.50 req/s`，同步宿主为 `37.87 / 34.73 req/s`。

<a name="sec-12-2-4"></a>

### 12.2.4 四大生产级流式 Serving 引擎八要素横向对比

下表按本书八要素性能口径汇总四大生产 Serving 引擎的一手实测数据，供架构选型直接对照：

| Serving 引擎 | 测试模型与任务 | 硬件 SKU 与拓扑 | 并发 / 到达率口径 | 首包延迟 TTFA ($\downarrow$) | 实测 RTF ($\downarrow$) / RTFx ($\uparrow$) | 吞吐或端到端表现 | 同条件基线对比 | 一手出处 |
|---|---|---|---|---|---|---|---|---|
| **`vLLM-Omni`**（多阶段异步微块） | Qwen3-Omni（全模态三阶段） | 1× NVIDIA A100 | $C = 1$ / $C = 10$ | **1,164 ms**（$C=1$）；16,482 ms（$C=10$） | **0.21**（$C=1$）；**0.74**（$C=10$） | E2E 41.2 s（$C=1$）；104.9 s（$C=10$） | HF Transformers A100 $C=1$：TTFA 426,078 ms（**-99.73%**），RTF 2.08 | vLLM-Omni 官方文档与博客 |
| **`vLLM-Omni`**（CUDA Graph） | Qwen3-TTS（语音合成段） | 1× H100 / H200 | $C = 1$ | **64 ms** | **0.16**（6.25×） | E2E **941 ms** | HF eager $C=1$：TTFA 15,513 ms（**242× 提速**），RTF 2.64 | vLLM-Omni 官方文档与博客 |
| **`SGLang-Omni`**（控制/数据面分离） | 流式 CFM Talker / Higgs Audio v3（权重受 `L16` 限制） | 1× H200 / RTX 5090 | $C = 1$（及 Qwen3-Omni 2 卡 $B=16$） | **<100～268 ms**（较 eager 2.03×） | **0.0513**（**19.65× RT**）；Qwen3-Omni p50 0.39～0.55 | 2.987 req/s（$C=1$） | PyTorch eager 基线：RTF 0.1458（6.92×），1.018 req/s | SGLang-Omni 工程评测报告 |
| **`VoxServe`**（100/32 SM 三车道） | Qwen3-TTS-1.7B（LibriTTS） | 1× NVIDIA H100（132 SMs） | 泊松到达（SLO 200 ms 零卡顿） | $\le \mathbf{200\ \mathrm{ms}}$（SLO 约束） | 实时零卡顿 | **48 req/s**（90%）/ **44 req/s**（99%） | SGLang-Omni：32 / 12 req/s（**1.5×～3.67×**） | `arXiv:2602.00269` |
| **`TRT-LLM + Triton`**（Decoupled + BLS） | Whisper-large-v3-turbo（ASR） | 1× H100 及 8× H100 MIG | $C=1\text{–}8$ / 8-MIG 聚合 | ~96 ms（4 s 音频块） | **RTF ~0.024**；8-MIG 聚合 **~2,400× RTFx** | $C=1\text{–}8$ 延迟平坦（94～99 ms） | 未启用 In-Flight Batching 超过 $C=10$ 排队激增 | NVIDIA TRT-LLM / Triton 基准 |
| **`TRT-LLM + Triton`**（CosyVoice 2） | CosyVoice 2（0.5B LLM + CFM） | 1× RTX 4090 / L20 | $C = 1 / 2 / 4 / 6$ | p50: 334.9 / 414.2 / 634.2 / 965.1 ms | **0.114 / 0.188 / 0.291 / 0.398** | LLM 段较 HF 提速约 **4×** | $C=1$ 启用 `use_spk2info_cache` 可降至约 185 ms | FunAudioLLM CosyVoice 官方库 |

---

<a name="sec-12-3"></a>

## 12.3 三子系统异构量化铁律：从均匀量化数学到词义盲点与声码器悬崖

当工程师试图把全模态模型压缩到更少显卡或端侧内存时，最常犯的错误是照搬纯文本大模型的经验——对整个模型执行“一刀切”的均匀 4-bit 量化。事实上，一个全模态模型内部由**大语言模型骨干、连续音频编码器、神经编解码器与声码器**三个数学流形截然不同的子系统拼接而成，它们对量化噪声的容忍度相差数个数量级。

<a name="sec-12-3-1"></a>

### 12.3.1 均匀量化数学：对称/非对称映射与每张量 vs. 每通道 SQNR

先按五步法夯实均匀整数（INT8 / INT4）量化的底层算术。

#### 第一步与第二步：物理直觉与离群通道手算例

均匀量化就像把一把连续游标卡尺换成刻度粗糙的木尺：$B$ 比特有符号整数只有 $2^B$ 个离散刻度（INT8 有 255 个对称刻度，而 INT4 仅有区区 **15** 个对称刻度 $\{-7,\dots,+7\}$）。如果整张权重矩阵共用一把尺子（**每张量量化**），只要矩阵里混进一条幅值大 12 倍的“离群通道”，尺子的最大量程就被这条通道强行撑大 12 倍，其余 31 条正常通道全部挤在最中间的 $\{-1, 0, +1\}$ 三个刻度里，细节荡然无存。

给每一条输出通道各配一把独立刻度尺（**每通道量化**），离群通道自己用大量程尺、正常通道用精细尺，代价仅仅是多存 32 个 FP16 缩放因子。在 `E12-07` 的 $(32, 64)$ 权重实验（通道 0 放大 $12\times$）上，INT4 每张量量化 SQNR 暴跌至 **`7.25 dB`**，切换每通道缩放后瞬间拉升至 **`18.92 dB`**，净赚 **`+11.66 dB`** 信噪比。

再看非对称分布的手算例：经 ReLU 激活后的张量全落在 $[0, x_{\max}]$ 非负区间。对称量化把一半刻度浪费在了永远用不到的负数区，相当于白白损失 1 比特（约 $6\ \mathrm{dB}$ SQNR）；非对称量化引入零点偏移 $z_p$，把全部 $2^B$ 个刻度铺满 $[x_{\min}, x_{\max}]$。在 `E12-07` 的 ReLU 激活测试上，INT4 非对称量化达到 **`24.31 dB`**，比对称量化的 `17.63 dB` 高出 **`6.68 dB`**。

#### 第三步：零跳步数学推导、退化极限与 `[★★ 进阶选读]` 二阶 Hessian 灵敏度

给定待量化实数张量 $\mathbf{X}$ 与目标位宽 $B \ge 2$，**对称均匀量化**取整数上界 $q_{\max} = 2^{B-1} - 1$，缩放步长 $\Delta_{\mathrm{sym}} = \max(|\mathbf{X}|) / q_{\max}$：

$$\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{sym}}} \right\rceil,\; -q_{\max},\; q_{\max}\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{sym}}\,\mathbf{Q} \tag{12-9}$$

**非对称仿射量化**把 $[x_{\min}, x_{\max}]$ 映射到无符号区间 $[0, 2^B - 1]$，令步长 $\Delta_{\mathrm{asym}} = (x_{\max} - x_{\min}) / (2^B - 1)$、整数零点 $z_p = \mathrm{clip}(\lfloor -x_{\min} / \Delta_{\mathrm{asym}} \rceil, 0, 2^B - 1)$：

$$\mathbf{Q} = \mathrm{clip}\!\left(\left\lfloor \frac{\mathbf{X}}{\Delta_{\mathrm{asym}}} \right\rceil + z_p,\; 0,\; 2^B - 1\right), \qquad \widehat{\mathbf{X}} = \Delta_{\mathrm{asym}}\,(\mathbf{Q} - z_p) \tag{12-10}$$

当舍入误差 $e = \widehat{x} - x$ 在 $[-\Delta_B/2, +\Delta_B/2]$ 上近似均匀分布时，均方量化噪声与每通道信噪比满足（与第 0 章 PCM 理论公式 $6.02B + 1.76\ \mathrm{dB}$ 首尾呼应）：

$$\mathbb{E}\bigl[e^2\bigr] = \frac{1}{\Delta_B}\int_{-\Delta_B/2}^{\Delta_B/2} u^2\,\mathrm{d}u = \frac{\Delta_B^2}{12}, \qquad \mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{\sum_j x_j^2}{\sum_j (\hat{x}_j - x_j)^2}\right) \tag{12-11}$$

**退化极限自检**：第一，对满幅正弦波（方差 $1/2$、峰峰值 $2$），$\Delta_B \approx 2 / 2^B$，代入式 `(12-11)` 得 $\mathrm{SQNR}_{\mathrm{dB}} = 10\log_{10}(6 \cdot 4^B / 4) \approx 6.02B + 1.76\ \mathrm{dB}$。实验 `E12-07` 中 8-bit 正弦波实测 **`49.95 dB`**，与第 0 章 PCM 信噪比理论值（8-bit 为 `49.93 dB`）仅差 `0.02 dB`，每减 4 比特骤降约 `24.8 dB`（4-bit 实测 `25.09 dB`）。

第二，当数据关于零点严格对称（$x_{\min} = -x_{\max}$）时，非对称映射的零点 $z_p \approx 2^{B-1}$ 与对称映射仅差 1 个码点，二者收益趋近一致。

**`[★★ 进阶选读]` 二阶 Hessian 量化灵敏度与混合精度分配（完整推导详见附录 C §21.6）**。同样大小的参数扰动 $\Delta \mathbf{w} = \widehat{\mathbf{w}} - \mathbf{w}$，加在冗余的 LLM 中间层和加在贴近 24 kHz 波形输出的声码器末层，对任务损失 $\mathcal{L}$ 的破坏天差地别。在收敛点附近（一阶梯度 $\nabla \mathcal{L} \approx \mathbf{0}$）做二阶泰勒展开并取对角海森矩阵近似 $\mathbf{H} = \nabla^2 \mathcal{L}$：

$$\Delta\mathcal{L}(\mathbf{w}) \approx \frac{1}{2}\Delta\mathbf{w}^\top \mathbf{H}\,\Delta\mathbf{w} \approx \frac{1}{2}\sum_{j} H_{jj}\,(\Delta w_j)^2, \qquad \min_{\{B_\ell\}} \sum_{\ell=1}^{L_{\mathrm{lyr}}} \Delta\mathcal{L}_\ell(B_\ell) \quad \text{s.t.}\quad \frac{\sum_{\ell=1}^{L_{\mathrm{lyr}}} N_\ell B_\ell}{\sum_{\ell=1}^{L_{\mathrm{lyr}}} N_\ell} \le \bar{B} \tag{12-12}$$

实验 `E12-11` 用精确动态规划求解式 `(12-12)` 的离散多选背包问题：当四层等长网络的海森曲率依次为 `[1, 2, 80, 2000]`（模拟语义内层与贴近波形输出末层相差三个数量级的曲率陡增），在平均 $\bar{B} = 8\ \mathrm{bit}$ 预算下，最优混合精度解精确给出 **`[4, 4, 8, 16]`**，将内层压到 4-bit 而把最敏感末层升格到 16-bit，总损失扰动较均匀 8-bit 下降 **`1.89×`**（`0.4082` vs. `0.7709`）。这正是后文 Meta `T-Mimi` 逐层混合精度的数学本质。

<a name="sec-12-3-2"></a>

### 12.3.2 子系统一：LLM 骨干与词义盲点现象（`arXiv:2609.26823`）

在纯文本领域，大语言模型因参数极度冗余且输出空间是离散 argmax 分类，通常认为 FP8/INT8 几乎无损、AWQ/GPTQ W4 或 GGUF `Q4_K_M` 亦仅有轻微困惑度上升。然而把这套判断直接套用到音频与全模态大语言模型时，2026 年的一项关键实证揭露了一个极具欺骗性的盲区。

Geng 等人在 *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks: A Qwen2-Audio Quantization Case Study*（`arXiv:2609.26823`，本章将这一失真现象概括为**词义盲点**）中对 **Qwen2-Audio** 施加不同位宽的混合精度量化，并同步观测两类任务：一类是仅靠转写文字即可完成的 **FLEURS 语音翻译（chrF）**，另一类是必须从细微声学韵律与波形微扰中读取的 **RAVDESS 说话人无关语音情感识别（SER 准确率）**。实验结果令人警醒：

| Qwen2-Audio 混合精度配置 | FLEURS 翻译 $\Delta\mathrm{chrF}$ vs. FP16（95% 置信区间） | RAVDESS 情感准确率 ($\uparrow$) | $\Delta\mathrm{SER}$ vs. FP16（说话人聚类 CI / $p$ 值） | 同比特预算对照结论 |
|---|---|---|---|---|
| **7-bit 精选分配** | **+3.28** `[2.08, 4.59]` | 68.95% | **-1.17 pp** `[-2.73, 0.20]`（$p=0.2656$，不显著） | 优于均匀 7-bit（65.62%） |
| **6-bit 精选分配** | **+2.36** `[1.04, 3.62]` | 66.41% | **-3.91 pp** `[-6.05, -1.95]`（**$p=0.0148$，统计显著**） | 文本指标反升而情感已显著坍塌 |
| **~4.08-bit 匹配预算（全方案）** | 文本转写与翻译仍基本稳定 | 严重退化 | **约 -10.0 pp**（全部受测 4-bit 方案均出现） | 副语言与韵律连续子空间崩溃 |

这一反常现象背后的几何机制在实验 `E12-08` 中得到了清晰再现：在音频 LLM 的隐空间里，离散词义类别分布在幅值大、类间距宽的主导方向上，6-bit 甚至 4-bit 量化噪声远不足以把样本推过分类超平面（实验 `E12-08` 中词义准确率在 6-bit 与 4-bit 下均维持 `100.0%`、下降 `0.0 pp`）；但微弱的语调起伏、气息强弱与情感副语言线索栖身于能量小得多、正交于主词义方向的子空间中，在 6-bit 时已被量化台阶淹没（`E12-08` 情感准确率跌 **`-3.6 pp`**，4-bit 下更是骤跌 **`-34.0 pp`**）。

![图126 全模态模型三子系统异构量化灵敏度谱与安全精度边界概念图](../figures/fig126_concept_hetero_quant_3subsystems.png)

因此，按照本书**音频评测红线 #4**，验收任何量化后的语音/全模态 LLM 时，除了核查 ASR WER 与翻译 BLEU/chrF，必须强制加跑副语言探针（情感识别、讽刺语调、声调辨别），否则就会掉进“文本升分、听感冷漠呆板”的词义盲点。

<a name="sec-12-3-3"></a>

### 12.3.3 子系统二：音频编码器的激活量化边界（Conformer 与 Whisper 实证）

音频编码器（如 Conformer、Whisper Encoder、Qwen3-Omni AuT）直接接收连续对数梅尔谱，其内部激活值在元音强能量与辅音弱擦音（/s/、/sh/、/f/ 等 4～7 kHz 高频瞬态）之间横跨数十 dB 动态范围。

两项一手系统消融精确划定了编码器的量化安全红线：

1. **Conformer QAT 消融（Ding et al., Google Research, `arXiv:2203.15952`, Table 1）**：在 LibriSpeech 上，大模型 **Conformer-L**（FP32 基线 `test-clean 2.0% / test-other 4.6%`）将权重压到 INT4 而激活保持 **INT8（`W4A8 / I4WI8A`）** 时，清洁集与噪声集 WER 精确保持 **`2.0% / 4.6%`**（零损失）；一旦把激活也压到 **INT4（`W4A4 / I4WA`）**，`test-other` 噪声集 WER 立刻暴涨 **`+3.6 pp`** 至 **`8.2%`**；小容量 **Conformer-S** 更是直接翻倍（`6.1% → 12.1%`，`+6.0 pp`）。
2. **Whisper-small PTQ 消融（Söhler et al., `arXiv:2511.08093`, Table 2）**：相对 FP32 基线（`test-clean 3.48% / test-other 11.88%`），GPU **动态 INT8**（Optimum-Quanto）在体积减半（`-57%`）的同时将 `test-other` 控制在 **`10.65%`**（优于静态 PTQ 在 LayerNorm/Softmax 处的严重漂移）；但粗糙的 4-bit 量化（GPU bitsandbytes NF4 与 CPU HQQ INT4）虽减容约 70%，却在噪声集上推高 WER **`+1.61～+2.21 pp`**（升至 `13.49% / 14.09%`）。

实验 `E12-09` 在 $8\ \mathrm{dB}$ 信噪比、含 4.5～6.5 kHz 高频擦音的合成语音上直接复现了这一分水岭：`W4A8` 的编码激活 SQNR 达 **`26.71 dB`**、重建 SI-SDR 为 **`26.57 dB`**、擦音频带误差低至 **`-18.84 dB`**。

切换 `W4A4` 后，16 级粗糙激活台阶直接碾碎弱能量擦音，激活 SQNR 暴跌至 **`8.59 dB`**，重建 SI-SDR 跌至 **`9.89 dB`**，高频擦音失真飙升 `+16.78 dB` 至 **`-2.06 dB`**。工程结论清晰明确：**音频编码器推荐保持 FP16/BF16、FP8 或动态 INT8（`W4A8` 经 QAT 后可行），应避免 `W4A4` 与未校准的粗糙 4-bit PTQ**。

<a name="sec-12-3-4"></a>

### 12.3.4 子系统三：神经编解码器与声码器悬崖（Meta `T-Mimi` 与 `BitTTS`）

三个子系统中最脆弱的一环，是直接输出 24 kHz 连续采样点的**神经音频编解码器解码端与声码器**（HiFi-GAN、BigVGAN、Mimi、Code2Wav）。粗暴地把声码器全层量化到 INT4，哪怕只占整个全模态模型 1%～6% 的权重体积，也会引发灾难性的高频金属滋滋声。其背后有四条相互叠加的物理与数学根因：

1. **16 级极端离散化抹杀高次谐波**：声码器通道紧凑，缺乏 LLM 数十亿参数的冗余；INT4 仅剩 $\{-7,\dots,+7\}$ 十五个非零台阶，负责刻画高频泛音包络的小权重被直接归零。
2. **转置卷积多相抵消破坏与棋盘格混叠**：从 $12.5\ \mathrm{Hz}$ 上采样至 $24{,}000\ \mathrm{Hz}$（高达 $1920\times$ 放大）依赖多层转置卷积的奇偶多相核精密相消；4-bit 舍入破坏对称相消条件，立刻在奈奎斯特频带附近注入周期性棋盘格混叠噪声。
3. **`Snake` 周期激活函数的相位误差放大**：BigVGAN（`arXiv:2206.04658`）等现代高保真声码器使用周期激活函数建模声带基频周期性，其表达式与导数为：
   $$\mathrm{Snake}_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x), \qquad \frac{\mathrm{d}}{\mathrm{d}x}\mathrm{Snake}_\alpha(x) = 1 + \sin(2\alpha x) \in [0, 2] \tag{12-13}$$
   在高频周期参数 $\alpha$ 较大处，输入端极微小的 4-bit 量化偏移 $\delta x$ 经过 $\sin(2\alpha x)$ 调制后，会在二倍频与高次谐波处激发出刺耳的非线性谐波杂散与金属尖啸。
4. **GAN 判别器窄流形脱轨**：经多周期与多分辨率判别器对抗训练的生成器停留在自然声波的极薄流形上，PTQ 4-bit 扰动会将其输出推离自然声流形，表现为宽带沙沙底噪或硬削波。

Meta 在 ICASSP 2026 发表的 **`T-Mimi`**（Wu et al., `arXiv:2601.20094`, Table 2）给出了神经编解码器解码端逐层 QAT 量化灵敏度的黄金实证。该工作把 Mimi 的卷积解码器改造为 12 层因果 Transformer（$T_1 \dots T_{12}$）加末级线性波形投射头 $L$，系统逐层释放 FP32 精度（50k 步中间消融与完整收敛结果如下）：

| T-Mimi 逐层 QAT 量化配置 | 模型体积（MiB / 论文 MB） | PESQ-WB ($\uparrow$) | STOI ($\uparrow$) | SI-SDR（dB，$\uparrow$） | 关键工程启示 |
|---|---|---|---|---|---|
| **全精度基线（FP32，收敛）** | 155.6（163.2） | **3.21** | — | — | 未量化性能上限参考 |
| **$T_{1\text{–}12}$ 4-bit + $L$ 4-bit**（50k 步） | 19.5（20.4） | **2.32** | 0.96 | 15.82 | **全 4-bit 触发 -0.89 PESQ 断崖崩溃** |
| **$T_{1\text{–}12}$ 8-bit + $L$ 8-bit**（50k 步） | 38.9（40.8） | 2.74 | 0.97 | 18.42 | 均匀 8-bit 仍有明显音质损失 |
| **$T_{1\text{–}12}$ 8-bit + $L$ FP32**（50k 步） | 48.0（50.3） | 2.81 | 0.98 | 18.30 | 仅释放线性头 $L$ 立即挽回 +0.07 PESQ |
| **$T_{1\text{–}11}$ 8-bit + $T_{12}$ FP32 + $L$ FP32**（50k 步） | 56.5（59.2） | 2.96 | 0.98 | 19.87 | 释放末层 $T_{12}$ 跃升 +0.15 PESQ 与 +1.57 dB SI-SDR |
| **$T_{1\text{–}10}$ 8-bit + $T_{11\text{–}12}$ FP32 + $L$ FP32**（最终选型） | **65.5（68.7，-58%）** | **2.99**（50k）/ **3.16**（收敛） | **0.98** | 19.62 | **最优帕累托点：体积减 58%，PESQ 仅损 0.05** |
| **$T_{1\text{–}9}$ 8-bit + $T_{10\text{–}12}$ FP32 + $L$ FP32**（50k 步） | 74.6（78.2） | 3.04 | 0.98 | 20.10 | 继续上推收益递减 |

不仅音质近乎无损，T-Mimi 选型（折合二进制 `65.5 MiB` = `0.0640 GiB`）在 **Samsung Galaxy S22 手机 CPU（XNNPACK）** 上解码一段 `80 ms` 音频块仅需 **`4.4 ms`**（实测 $\mathrm{RTF} = \mathbf{0.055}$，约 `18.2×` 实时），比原版卷积 CNN-Mimi（`42.1 ms`）提速 **`9.6×`**（`E12-10` 精确核算 `9.57×`）。

与之呼应，Kawamura 等人在 Interspeech 2025 提出的 **`BitTTS`**（`arXiv:2506.03515`）尝试对端到端 JETS + HiFi-GAN 施加 1.58-bit 三值 QAT：虽然把体积压到 **`4.19 MiB`**（十进制 `4.39 MB`，缩减 `83%`），但真人盲听 MOS 仍从 FP32 基线的 $3.75 \pm 0.09$ 滑落至 `3.09～3.34`（同体积 32-bit 缩通道小模型则直接崩至 `~1.20`），再次印证波形合成层的低比特压缩存在难以绕开的听感地板。

![图63 三子系统异构量化消融：LLM 词义盲点、Conformer W4A8/W4A4 与 T-Mimi 逐层混合精度 PESQ 曲线](../figures/fig63_ch12_hetero_quant_tmimi.png)

实验 `E12-10` 在纯 NumPy 多相上采样 + Snake 玩具声码器上完整复现了 **图 63** 的悬崖形态：内层 8-bit 搭配贴近波形的末层 FP32 取得 **`41.54 dB`** SI-SDR 且高频杂散低至 **`-23.19 dB`**；均匀全 8-bit 降至 **`37.33 dB`**（较 FP32 末层折损 `4.21 dB`）；全 4-bit 直接崩到 **`12.45 dB`**，高频金属杂散暴涨 `+29.56 dB` 飙至 **`+6.37 dB`**。由此收束全书的**三子系统异构量化生产配比律**：

1. **Thinker LLM 骨干**：云端首选 **FP8 / INT8**，端侧可用 **AWQ / GPTQ INT4 / `Q4_K_M`**，但凡涉及情绪交互必须加跑副语言探针防词义盲点。
2. **Talker 与音频编码器**：优先 **FP16 / BF16 / FP8 / 动态 INT8**（QAT 下可至 `W4A8`），避免 `W4A4` 损伤高频擦音。
3. **神经编解码器解码端与声码器**：在完整 Omni 系统里其权重仅占 `1%～6%`，**生产默认保持 FP16 / FP32**；仅在极端手机内存受限时，方采取 `T-Mimi` 方案（内层 8-bit QAT + 贴近波形的末两层与线性头坚守 FP32）。

---

<a name="sec-12-4"></a>

## 12.4 `[★★ 进阶选读]` 少步流匹配蒸馏与长音频动态计算

即便做好了多阶段解耦与异构量化，实时语音与长音频全模态系统仍面临两座计算大山：其一是生成端流匹配与扩散声学模型每块往往需要 10～32 步数值积分（加上 CFG 翻倍即 20～64 次网络前向 NFE），拉高首包音频延迟；其二是理解端长音频在 25～50 Hz 帧率下每小时暴涨至 9 万～18 万 token，导致 Prefill $O(S^2)$ 算力与 KV 显存双双爆表。本节系统剖析 2025～2026 年的**少步流匹配蒸馏（1～4 NFE）**与**长音频动态计算（剪枝、合并与周期早退）**。

<a name="sec-12-4-1"></a>

### 12.4.1 少步流匹配与一致性蒸馏（1～4 NFE）：Consistency、Shortcut、MeanFlow 与 LSD

本节严格遵循全局符号 `N2`：以 $\tau \in [0, 1]$ 表示连续流时间，其中 $\tau = 0$ 为高斯先验噪声 $\mathbf{z}_0$、$\tau = 1$ 为目标音频潜表示 $\mathbf{z}_1$，并以 $\tau_{\mathrm{src}}, \tau_{\mathrm{dst}} \in [0, 1]$ 表示流映射与平均速度的起止流时刻，与离散声学帧步 $t$ 彻底区分。

#### 第一步与第二步：物理直觉与二维弯曲流手算对照

第 8 章已证明，标准流匹配学习的是轨迹上每一点的**瞬时切向速度** $\mathbf{v}_\theta(\mathbf{z}_\tau, \tau) = \frac{\mathrm{d}\mathbf{z}_\tau}{\mathrm{d}\tau}$。如果把噪声到干净梅尔谱的演化想象成一段蜿蜒盘山公路，Euler 求解器就像司机蒙眼按当前车头方向直线猛踩油门：步长很小（16～32 步）时能贴着弯道绕到山顶；一旦强行砍成 2 步大跨度直冲，车子立刻冲出弯道撞向山谷——在听感上表现为共振峰严重偏移与发闷的空洞失真。

**少步蒸馏的核心思想极其统一**：不再让网络只报告“此刻车头朝哪”（瞬时速度），而是直接教会网络**“从起点 $\tau_{\mathrm{src}}$ 一步直抵终点 $\tau_{\mathrm{dst}}$ 的平均弦向量”**或**“两时刻直接流映射”**。

先看实验 `E12-12` 与 `E12-13` 的二维解析弯曲螺旋流玩具例：令起点 $\mathbf{z}_0 = [-1.2, 0.9]^\top$、吸引中心 $\mathbf{z}_{\mathrm{tgt}} = [1.0, 0.2]^\top$，螺旋角速度 $\omega = 2.4$、径向衰减 $1.6$，精确终点 $\mathbf{z}_1^* = [1.2321, -0.2042]^\top$。对比各求解器末端欧氏误差：

- **2 步朴素 Euler**：误差高达 **`2.99541`**，完全飞离目标流形（后文试听组 C 清晰呈现其谱包络崩塌）。
- **16 步 Euler / 2 步中点法（RK2）**：误差分别降至 `0.13762` 与 `0.61617`，16 步中点法达 `0.007787`，但代价是 16～32 次前向计算。
- **1 步 LSD 流映射 / 2 步 MeanFlow 平均速度**：误差直接归零至 **`2.29e-16`** 与 **`5.55e-17`**（双精度机器零），且同步消除 CFG 的 $2\times$ 前向开销。

#### 第三步：五大少步蒸馏数学族零跳步统一推导

2023～2026 年音频与语音领域的少步流/扩散蒸馏，可以收束为五条紧密相连的数学主线：

1. **一致性模型（Consistency Models）**：代表工作包括 CoMoSpeech（`2305.06908`）与 FlashSpeech（`2404.14700`），直接学习将同一条概率流 ODE 轨迹上任意时刻的 $\mathbf{z}_\tau$ 映射至终点的自洽函数 $f_\theta(\mathbf{z}_\tau, \tau)$，强制满足跨时刻一致与端点恒等边界：
   $$f_\theta(\mathbf{z}_\tau, \tau) = f_\theta(\mathbf{z}_{\tau'}, \tau') \quad \forall\,\tau,\tau' \in [0, 1], \qquad f_\theta(\mathbf{z}_1, 1) = \mathbf{z}_1 \tag{12-14}$$
   FlashSpeech 将潜在一致性训练与对抗损失结合，把零样本语音合成压至 **1～2 步**（较基线扩散提速约 $20\times$）。
2. **Rectified Flow 拉直与 CFG 消除蒸馏（如 VoiceFlow `2309.05027`、ZipVoice `2506.13053`）**：先通过重流配对 $(\mathbf{z}_0, \mathbf{z}_1)$ 把弯曲轨迹拉直，再按全局符号 `N5` 的形式 A（$w_{\mathrm{cfg}} \ge 1$，$w_{\mathrm{cfg}} = 1$ 退化为无引导条件速度）把教师网络两路前向算出的引导速度直接蒸馏进单路学生网络 $\mathbf{v}_\phi(\mathbf{z}_\tau, \tau, \mathbf{c}, w_{\mathrm{cfg}})$：
   $$\mathbf{v}_{\mathrm{cfg}}(\mathbf{z}_\tau, \tau, \mathbf{c}) = w_{\mathrm{cfg}}\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \mathbf{c}) - (w_{\mathrm{cfg}} - 1)\,\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_\tau, \tau, \varnothing) \tag{12-15}$$
   结合轻量 Zipformer 主干，**ZipVoice-Distill** 彻底消除了 $2\times$ CFG 推理税，相比 DiT 流匹配基线取得高达 **$30\times$ 提速**。
3. **Shortcut 模型（Frans et al., `arXiv:2410.12557`）**：让速度场同时以当前流时刻 $\tau$ 与步长 $\delta$ 为条件，记作 $\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta)$。步长 $\delta \to 0$ 时退化为标准瞬时流匹配速度 $\mathbf{v}_\theta$；对有限步长 $\delta > 0$，施加一条极其简洁的**二元步长自洽约束**——跨一步 $2\delta$ 的平均位移必须等于连跨两步 $\delta$ 的均值：
   $$\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, 2\delta) = \frac{1}{2}\Bigl[\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta) + \mathbf{s}_\theta\!\bigl(\mathbf{z}_\tau + \delta\,\mathbf{s}_\theta(\mathbf{z}_\tau, \tau, \delta),\; \tau + \delta,\; \delta\bigr)\Bigr] \tag{12-16}$$
   实验 `E12-13` 验证精确流场满足式 `(12-16)` 的残差严格为 **`0.0`**。
4. **MeanFlow 平均速度恒等式（Geng et al., `arXiv:2505.13447`）**：在 `N2` 前向流约定下，取 $\tau=0$ 为噪声、$\tau=1$ 为数据且 $\tau_{\mathrm{src}} \le \tau_{\mathrm{dst}}$，定义锚定于**下端点** $\mathbf{z}_{\tau_{\mathrm{src}}}$ 的精确平均速度 $\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) \triangleq \frac{1}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}}\int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}(\mathbf{z}_s, s)\,\mathrm{d}s$。改写为 $(\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\,\mathbf{u} = \int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}(\mathbf{z}_s, s)\,\mathrm{d}s$ 并沿前向流对下端点 $\tau_{\mathrm{src}}$ 求全导数——左侧套用乘积法则，右侧由微积分基本定理（对积分下限求导）给出 $-\mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}})$：
   $$\begin{aligned}
   &{-}\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\,\frac{\mathrm{d}}{\mathrm{d}\tau_{\mathrm{src}}}\mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) \\
   &\qquad = -\mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}), \\
   &\Longrightarrow\quad \mathbf{u}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) \\
   &\qquad = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}}) + (\tau_{\mathrm{dst}} - \tau_{\mathrm{src}})\!\left(\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v} + \frac{\partial \mathbf{u}}{\partial \tau_{\mathrm{src}}}\right)
   \end{aligned} \tag{12-17}$$
   **退化极限自检**：令 $\tau_{\mathrm{dst}} \to \tau_{\mathrm{src}}$，乘积项趋零，式 `(12-17)` 精确退化为标准瞬时流匹配 $\mathbf{u} = \mathbf{v}(\mathbf{z}_{\tau_{\mathrm{src}}}, \tau_{\mathrm{src}})$。训练收敛后，从噪声 $\mathbf{z}_0$ 出发只需单步前向即可生成目标潜表示 $\mathbf{z}_1 = \mathbf{z}_0 + \mathbf{u}_\theta(\mathbf{z}_0, 0, 1)$；而在原论文锚定上端点的反向流约定下，对 $\tau_{\mathrm{dst}}$ 求导使式 `(12-17)` 右侧翻为减号，对应反向一步采样 $\mathbf{z}_0 = \mathbf{z}_1 - \mathbf{u}_\theta(\mathbf{z}_1, 0, 1)$。实验 `E12-13` 用中心差分沿弯曲轨迹检验式 `(12-17)`，恒等式残差仅为 **`6.36e-11`**。
5. **免 JVP 积分近似（`IntMeanFlow` `2510.07979`）、连续流映射（`Align Your Flow` `2506.14603`）与拉格朗日自蒸馏（`LSD` `2505.18825`）**：在语音大网络上计算式 `(12-17)` 中的雅可比-向量积 $\frac{\partial \mathbf{u}}{\partial \mathbf{z}}\mathbf{v}$ 容易耗尽显存且训练抖动。**`IntMeanFlow`** 改为用教师子区间数值积分构造免 JVP 目标，实现 **1-NFE token 到谱图** 与 **3-NFE 文本到谱图**；**`Latent MeanFlow`**（`arXiv:2606.18072`）在编解码器潜空间实现 **1 步 token 到波形生成（`17×` RTF 加速）**；**`dots.tts`**（`arXiv:2606.07080`）把 CFG 感知 MeanFlow 引入 2B 连续自回归合成。流拉直与流映射的理论底座同步由 **Consistency Flow Matching**（`arXiv:2407.02398`，强制直线流速度自洽）、**Align Your Flow**（NVIDIA，`arXiv:2506.14603`，大规模连续时间流映射蒸馏）以及 Boffi 等人在 *How to build a consistency model: Learning flow maps via self-distillation*（NeurIPS 2025，`arXiv:2505.18825`）中提出的无教师**拉格朗日自蒸馏（LSD）**补齐，后者直接约束两时刻流映射 $\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}) = \mathbf{z}_{\tau_{\mathrm{dst}}}$ 满足拉格朗日时间导数方程：
   $$\begin{aligned}
   \mathbf{u}_{\mathrm{int}}(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) &= \frac{1}{\tau_{\mathrm{dst}} - \tau_{\mathrm{src}}}\int_{\tau_{\mathrm{src}}}^{\tau_{\mathrm{dst}}}\mathbf{v}_{\mathrm{teach}}(\mathbf{z}_s, s)\,\mathrm{d}s, \\
   \frac{\partial}{\partial \tau_{\mathrm{dst}}}\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}) &= \mathbf{v}\!\left(\mathbf{X}_{\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}}(\mathbf{z}_{\tau_{\mathrm{src}}}),\, \tau_{\mathrm{dst}}\right)
   \end{aligned} \tag{12-18}$$
   Kyutai 的 **CALM**（`arXiv:2509.06926`）与超轻量 **Pocket-TTS**（100M 参数）靠小型 MLP 挂载 LSD 流映射头，在连续 VAE 潜空间完成单步生成，在 M4 双核 CPU 上跑出 **`6×` 实时速度**与约 `200 ms` TTFA（详归第 15 章）。此外，**`DMD2`**（Yin 等人，`arXiv:2405.14867`，改进分布匹配蒸馏）摆脱了昂贵回归配对依赖，已被 **`DMOSpeech`**（`arXiv:2410.11097`）与结合 GRPO 时长强化学习的 **`DMOSpeech 2`**（`arXiv:2507.14988`）引入零样本语音合成，以数步生成反超多步扩散教师。

下表横向汇总 2023～2026 年七类代表性少步音频流/一致性与分布匹配蒸馏实现，便于按任务与硬件选型：

| 代表系统 | 核验出处 | 核心少步蒸馏机制 | 目标步数（NFE） | 代表实测提速或延迟表现 |
|---|---|---|---|---|
| **CoMoSpeech** | `arXiv:2305.06908` | 扩散语音合成一致性蒸馏 | 1 步 | 较扩散基线提速约 `150×` |
| **FlashSpeech** | `arXiv:2404.14700` | 潜在一致性模型（LCM）+ 对抗训练 | 1～2 步 | 较零样本扩散 TTS 提速约 `20×` |
| **Consistency FM / Align Your Flow** | `2407.02398` / `2506.14603` | 直线流速度一致与连续时间流映射蒸馏 | 1～4 步 | 理论统一流拉直与跨步连续流映射 |
| **ZipVoice-Distill** | `arXiv:2506.13053` | Zipformer 向量场 + CFG 消除流蒸馏 | 4～8 步（单路） | 消除 $2\times$ CFG 税，较 DiT 流匹配提速最高 **`30×`** |
| **DMD2 → DMOSpeech 1 / 2** | `2405.14867` / `2410.11097` / `2507.14988` | 分布匹配蒸馏 + 直接指标优化 / GRPO 时长 | 2～4 步 | 少步零样本 TTS 质量反超多步扩散教师 |
| **IntMeanFlow / Latent MeanFlow** | `2510.07979` / `2606.18072` | 免 JVP 积分均值速度 / 潜空间 1 步声码器 | **1～3 步** | 规避 JVP 显存尖峰；token 到波形 **`17×` RTF 加速** |
| **CALM / Pocket-TTS** | `2509.06926` / `2505.18825` | 连续 VAE + 小型 MLP 拉格朗日自蒸馏（LSD） | **1～少步** | 100M 在 M4 双核 CPU 达 **`6×` 实时**、约 `200 ms` TTFA |

#### 第四步与第五步：图示导读、RTFx 账本与失效边界

![图61 少步流匹配蒸馏（OT-CFM vs. Shortcut / MeanFlow / LSD）在不同 NFE 下的轨迹截断误差与 RTFx 加速](../figures/fig61_ch12_fewstep_distill_nfe.png)

结合 **图 61** 与实验 `E12-13`（以每步单次网络前向耗时 `3.2 ms`、音频块帧移 `80 ms` 计）：经典 16 步 OT-CFM 配 CFG（共 32 NFE）单块耗时 `102.4 ms`，$\mathrm{RTF} = \mathbf{1.28} > 1$（无法实时）；压至 4 步无 CFG 蒸馏降至 `RTF = 0.16`；2 步 IntMeanFlow / Shortcut 降至 **`RTF = 0.08`**（`12.5×` 实时）；1 步 Latent MeanFlow / LSD 更是压到 **`RTF = 0.04`**（`25.0×` 实时，相对 16 步 CFG 提速 **`32.0×`**）。

> **本节失效边界**：1 步蒸馏对教师轨迹弯曲度与高频随机纹理极为敏感；在强背景音效、宽带摩擦音与多人复杂声学场景下，1 步生成易出现高频发哑或微弱金属平滑感，生产环境常取 **2～4 步（2～4 NFE）** 作为音质与延迟的最佳甜点区。

<a name="sec-12-4-2"></a>

### 12.4.2 长音频动态 token 剪枝与周期早退：`Triage`、`AudioTETRIS`、`SPAR-K` 与 `AudioKV`

在语音理解、会议纪要与全双工视频通话中，音频流包含大量静默、稳定拖长元音与平稳底噪。即便编码器已降采到 25～50 Hz，1 小时音频仍会产出 90,000～180,000 个音频 token，迅速拖垮 LLM 的 $O(S^2)$ Prefill 延迟与 KV 显存。2026 年学术界与工业界从**Prefill 前、解码层内、层深早退、KV 压缩**四道关卡同时切入，给出了各具针对性的动态计算解法：

1. **LLM 前闭式线性剪枝——`Triage`（Park et al., `arXiv:2609.38878`）**：这项工作发现了一个出人意料的结构规律——每个音频 token 在 LLM 解码器内部跨层汇聚后的注意力重要度 $a_t$，可以直接由音频编码器输出向量 $\mathbf{h}_t$ 通过极简线性映射高精度预测。只需在极少量无标注校准音频上解一次闭式岭回归，即可在**进入 LLM Prefill 之前**筛掉冗余 token：
   $$\mathbf{w}^* = \bigl(\mathbf{H}^\top \mathbf{H} + \lambda \mathbf{I}\bigr)^{-1}\mathbf{H}^\top \mathbf{a}, \qquad \hat{a}_t = \mathbf{h}_t^\top \mathbf{w}^*, \qquad \Delta \mathrm{FLOP}_{\mathrm{attn}} = 1 - \rho_{\mathrm{keep}}^2 \tag{12-19}$$
   实测中，`Triage` 把 **Qwen2.5-Omni-3B** 的有效音频窗口从 **22 分钟直接扩至 62 分钟**（提升近 2.8 倍）。实验 `E12-14` 复现该闭式回归（保留率 $\rho_{\mathrm{keep}} = 0.355$）：测试集拟合优度 $R^2 = \mathbf{0.809}$，保留了 **`79.38%`** 的真实注意力总质量（逼近理论神谕上界 `79.63%`），有效窗口从 `22.0 min` 扩至 **`61.97 min`**，二次 Prefill 注意力 FLOPs 锐减 **`87.4%`**。
2. **声学几何跳变引导剪枝——`AudioTETRIS`（`arXiv:2610.13600`）**：视觉大模型常用的均匀抽帧或纯文本注意力剪枝搬到音频上会误伤语音的核心载体——短暂而高信息密度的**辅音爆发与音素过渡帧**（往往仅占 20～40 ms）。`AudioTETRIS` 直接在编码器表征序列上提取一阶几何跳变重要度作为免训练声学先验，在解码层内渐进淘汰冗余平稳帧：
   $$g_t = \bigl\|\mathbf{h}_t - \mathbf{h}_{t-1}\bigr\|_2 + \bigl\|\mathbf{h}_{t+1} - \mathbf{h}_t\bigr\|_2 \tag{12-20}$$
   在 **Qwen2-Audio-7B** 与 **Phi-4-Multimodal** 上，即便淘汰 **`75%`** 的音频 token，准确率依然逼近全量基线。实验 `E12-15` 在包含稳态元音平台与 10 处短暂辅音跳变的 120 帧序列上对比 75% 淘汰率：均匀 4 倍抽帧的辅音召回率仅有 **`30.0%`**（仅捕获 `31.62%` 跳变能量），而 `AudioTETRIS` 的辅音跳变召回率达到 **`100.0%`**（捕获 **`88.09%`** 跳变能量）。类似地，`RAMP`（*Regime-Aware Merge-Prune*，Findings of EMNLP 2026）在编码器内部采用二分 $L_2$ 合并、在投影层后改用质心距离剪枝加速 Audio Flamingo 3；`AudioScorer`（`2610.26258`）依据用户问题梯度显著性做问题感知剪枝；`A-PACK`（`2608.08794`）则在音视频 Omni 模型中延迟音频剪枝，利用局部音画动态协同避开早期信息损失。
3. **周期交替早退——`SPAR-K`（`arXiv:2603.09215`）与分层缓存压缩——`AudioKV`（`arXiv:2604.06694`）**：在纯文本大模型中，当浅层预测置信度高时提前退出（Early Exit）可以节省层计算；但 `SPAR-K` 证明，将其直接搬到自回归语音 token 上会引发灾难性的**声学漂移累积**——浅层跳过的上层 KV 缓存缺失或失准，会导致后续每帧自回归误差滚雪球式放大。`SPAR-K` 提出模态感知的**周期交替早退**：大多数声学帧在中间层 $L_{\mathrm{exit}}$ 提前退出，但每隔 $P$ 帧强制跑完完整深度 $L_{\mathrm{lyr}}$ 执行一次全层“刷新”以重校准 KV 状态；同时 **`AudioKV`** 依据音频浅层局部冗余强、深层语义跨度大的规律，对浅层施加激进压缩（保留率 $\rho_{\mathrm{sh}}$）而对深层保持高保留率（$\rho_{\mathrm{dp}}$）：
   $$e_t = \begin{cases}
   \kappa_{\mathrm{ref}}\, e_{t-1}, & t \equiv 0 \pmod{P} \text{ (full refresh)}, \\
   \lambda_{\mathrm{kv}}\, e_{t-1} + \delta_{\mathrm{sh}}, & \text{otherwise (exit at } L_{\mathrm{exit}}\text{)},
   \end{cases} \qquad
   \frac{M_{\mathrm{AudioKV}}}{M_{\mathrm{full}}} = \frac{L_{\mathrm{sh}}\rho_{\mathrm{sh}} + (L_{\mathrm{lyr}} - L_{\mathrm{sh}})\rho_{\mathrm{dp}}}{L_{\mathrm{lyr}}} \tag{12-21}$$
   实验 `E12-16` 模拟 32 层主干在 120 帧流式解码下的漂移与开销（$L_{\mathrm{exit}}=16, P=4$）：朴素连续早退的峰值声学漂移一路攀升至 **`0.9994`**，而 `SPAR-K` 周期刷新把峰值漂移牢牢钳位在 **`0.1815`**（压低 **`5.51×`**），同时仍省下 **`37.5%`** 层计算量；搭配 `AudioKV`（前 12 层保留 25%、后 20 层保留 60%），16K 上下文 KV 显存从 `2048.0 MiB` 缩至 **`960.0 MiB`**（节省 **`53.12%`**）。

![图62 长音频动态 token 剪枝（Triage / AudioTETRIS）与周期早退（SPAR-K）的计算量削减与精度退化曲线](../figures/fig62_ch12_dynamic_token_pruning.png)

读 **图 62** 时，可以清晰看到三条互补轴线：`Triage` 与 `AudioTETRIS` 砍掉时间轴 $S$ 上的声学冗余，`SPAR-K` 砍掉网络深度轴 $L_{\mathrm{lyr}}$ 上的冗余计算，`AudioKV` 压缩跨层历史显存占用。

---

<a name="sec-12-5"></a>

## 12.5 端侧与边缘全模态部署：运行时栈、滑动 KV 平移与异构芯片现实

把全模态实时语音交互塞进笔记本、手机、车载座舱甚至浏览器标签页，面对的不再是 80 GiB HBM3 的云端机柜，而是 4～16 GiB 统一内存、无独立显卡甚至仅有几瓦热设计功耗的移动 SoC。本节剖析端侧全模态运行时的核心架构（以 `llama.cpp-omni` 为标杆）、主流端侧推理框架全景，以及 Apple Silicon、Qualcomm Hexagon 与 NVIDIA Jetson 三类芯片的真实部署陷阱。

<a name="sec-12-5-1"></a>

### 12.5.1 `llama.cpp-omni` 架构剖析：五 GGUF 拆分、三线程异步流水与滑窗 KV + RoPE 平移

开源端侧全模态运行时 **`llama.cpp-omni`** 是 OpenBMB 基于上游 `llama.cpp`（主干经 **`libmtmd`** 与 `llama-tts` 支持音视频理解及发声）面向 MiniCPM-o 4.5 深度扩展的纯 C++/ggml 全双工引擎。其 `tools/omni/` 下 C++ 源码的逐文件行号导读统一归口研究手册 **手册 04**，本节聚焦其普适系统架构与核心数学机制：

1. **五 GGUF 模块化切分 + 独立 Token2Wav**：将整块 PyTorch 权重外科手术式拆解为五个独立量化与调度的 GGUF 文件——① **VPM**（SigLIP2 视觉编码器 + Resampler）、② **APM**（Whisper-medium 听觉编码器 + 16 kHz 流式梅尔前端 + 音频投影器）、③ **LLM**（Qwen3-8B 主干，可独立选 `Q8_0` 或 `Q4_K_M` 量化）、④ **TTS**（20 层 768 维声学 LM，保持 FP16）与 ⑤ **Projector**（2 层 `4096 → 768 → 768` 隐状态桥接 MLP）；声学波形合成段由纯 C++/ggml 实现的 CosyVoice2 **Token2Wav**（因果条件流匹配 DiT + HiFT）接管，采用 **28 token 滑动窗（25 主 token + 3 token 前瞻，对应 25 Hz 下 `120.0 ms` 算法前瞻）** 逐块吐出 24 kHz 波形。这种切分天然落地了 §12.3 的三子系统异构量化律：LLM 放心压低比特，TTS 与声码器稳守高精度。
2. **三线程异步流水线**：运行时拆出三条并行线程——`llm_thread` 消化实时音视频嵌入并流式生成文本与隐状态、`tts_thread` 经 Projector 接收隐状态并每凑齐 25 个声学 token 打包投递、`t2w_thread` 异步把 25 token 微块合成为波形，辅以线程安全 `text_queue` 与原子打断信号 `break_event`。设三阶段单轮耗时分别为 $T_{\mathrm{LLM}}, T_{\mathrm{TTS}}, T_{\mathrm{T2W}}$，串行整轮耗时与三线程稳态吞吐增益满足：
   $$T_{\mathrm{serial}} = T_{\mathrm{LLM}} + T_{\mathrm{TTS}} + T_{\mathrm{T2W}}, \qquad T_{\mathrm{pipe}} = \max\!\bigl(T_{\mathrm{LLM}},\, T_{\mathrm{TTS}},\, T_{\mathrm{T2W}}\bigr), \qquad G_{\mathrm{pipe}} = \frac{T_{\mathrm{serial}}}{T_{\mathrm{pipe}}} \tag{12-22}$$
3. **CoreML Apple 神经引擎（ANE）异构卸载**：在 macOS / iOS 上，将 FP16 视觉编码器 VPM + Resampler 编译为 `.mlmodelc` 直接卸载到低功耗 ANE 上执行，而把大内存带宽敏感的 LLM、TTS 与 Token2Wav 留在 Metal GPU 上并行运转。实机测试下，整套 9B 全模态系统可在 **Apple M4 Max 上实现 `< 650 ms` 端侧响应、在 RTX 4090 上实现 `< 550 ms` 响应**。在 RTX 4090 单卡实测中，MiniCPM-o 4.5 的 LLM 吞吐由 BF16 `154.3 tok/s` 经 INT4 提升至 `212.3 tok/s`，完整端侧内存稳定在 `12 GiB` 以内。

#### 滑动窗口 KV 驱逐滞回与 RoPE 后缀位置平移（核心数学推导）

在持续数十分钟的端侧全双工通话中，如果放任 KV 缓存无限增长，几分钟就会撑爆消费级设备内存；而如果一旦达到上限就每来 1 个 token 驱逐 1 个 token，又会频繁触发全缓存整理导致卡顿抖动。`llama.cpp-omni` 采取了**双水位滞回驱逐 + 单元级清理 + RoPE 后缀左移**机制：

- 永久锁住最前端的系统提示与说话人音色锚点 $N_{\mathrm{keep}}$ 个 token；
- 设定**高水位 $H_{\mathrm{hi}} = 4000$** 与**低水位 $H_{\mathrm{lo}} = 3500$**。当累计缓存长度 $n_{\mathrm{past}} > H_{\mathrm{hi}}$ 时，从非系统区头部按整秒多模态单元依次驱逐最旧单元（总计丢弃 $N_{\mathrm{disc}}$ 个 token），直至 $n_{\mathrm{past}} \le H_{\mathrm{lo}}$。
- **关键几何步骤——RoPE 后缀平移**：单纯把内存槽 $[N_{\mathrm{keep}}, N_{\mathrm{keep}} + N_{\mathrm{disc}})$ 抹掉是不够的。因为紧随其后保留下来的历史键向量 $\mathbf{k}_n$ 在存入缓存时早已乘上了原始旋转矩阵 $\mathbf{R}(n)$（位置编号 $n \ge N_{\mathrm{keep}} + N_{\mathrm{disc}}$）。如果新来的查询向量按缩容后的新索引 $m' = m - N_{\mathrm{disc}}$ 施加旋转 $\mathbf{R}(m')$，却忘了把幸存后缀键向量的位置索引也左移 $-N_{\mathrm{disc}}$，二者内积中的相对距离就会凭空多出一个长度为 $N_{\mathrm{disc}}$ 的**相位空洞（RoPE Phase Hole）**。

利用二维旋转群的正交性质 $\mathbf{R}(\theta_1)^\top \mathbf{R}(\theta_2) = \mathbf{R}(\theta_2 - \theta_1)$（第 0 章 §0.2.5），对幸存后缀全部键向量左乘逆旋转矩阵 $\mathbf{R}(-N_{\mathrm{disc}})$（即 `llama.cpp` 中的位置索引加偏移 $-N_{\mathrm{disc}}$），新查询 $m' = m - N_{\mathrm{disc}}$ 与幸存键 $n' = n - N_{\mathrm{disc}}$ 的注意力点积满足精确不变性：

$$\begin{aligned}
\bigl\langle \mathbf{R}(m - N_{\mathrm{disc}})\mathbf{q},\; \mathbf{R}(n - N_{\mathrm{disc}})\mathbf{k} \bigr\rangle
&= \mathbf{q}^\top \mathbf{R}(m - N_{\mathrm{disc}})^\top \mathbf{R}(n - N_{\mathrm{disc}})\,\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}\bigl((n - N_{\mathrm{disc}}) - (m - N_{\mathrm{disc}})\bigr)\mathbf{k} \\
&= \mathbf{q}^\top \mathbf{R}(n - m)\,\mathbf{k} = \bigl\langle \mathbf{R}(m)\mathbf{q},\; \mathbf{R}(n)\mathbf{k} \bigr\rangle
\end{aligned} \tag{12-23}$$

**退化极限与数值验证（实验 `E12-17`）**：向系统提示保留 $N_{\mathrm{keep}} = 256$、高水位 $4000$、低水位 $3500$ 的滑动窗口连续送入 45 个实时 1 秒多模态单元（每单元 100 token），系统精准触发 **2 次滞回驱逐**，累计清理 `1200` 个过期 token，终态 $n_{\mathrm{past}} = \mathbf{3556}$ 稳定落在安全区间内，全局位置偏移同步追踪 `1200`。

同时，我们按第 0 章的 1D RoPE 旋转公式检验 $m=3850, n=3610, N_{\mathrm{disc}}=600$ 的 64 维随机查询/键点积：执行式 `(12-23)` 后缀平移后的误差仅为 **`4.09e-13`**（严格保持相对位置不变）；若漏掉后缀平移，点积瞬间产生高达 **`2.6508`** 的剧烈相位空洞偏差，直接诱发长对话胡言乱语或复读死循环。

![图127 llama.cpp-omni 五 GGUF 拆分、三线程异步队列与 4000/3500 滑动 KV + RoPE 后缀平移概念图](../figures/fig127_concept_llamacpp_omni_sliding_kv.png)

读 **图 127** 时，请把左侧的五 GGUF 异构量化、中间的三线程解耦队列与右侧的 `4000/3500` 双水位 RoPE 后缀左移串联起来——三者合在一起，才是消费级端侧跑稳无限时长全双工对话的完整拼图。在实验 `E12-18` 中，若三阶段单轮耗时分别为 LLM `240 ms`、TTS `140 ms`、Token2Wav `110 ms`，串行耗时达 `490 ms`，经式 `(12-22)` 三线程流水线重叠后稳态节拍降至最慢级 `240 ms`，吞吐提升 **`2.042×`**。

<a name="sec-12-5-2"></a>

### 12.5.2 移动、桌面与浏览器端侧生态全景

除 `llama.cpp-omni` 外，2025～2026 年的端侧与边缘全模态及语音部署形成了覆盖手机、PC、嵌入式与浏览器的完整技术栈：

1. **Google Gemma 3n 与 Gemma 4 + LiteRT（原 TFLite）**：面向智能手机端侧多模态的标杆架构。**Gemma 3n**（E2B 原始 ~5B / 激活 2B；E4B 原始 ~8B / 激活 4B）整合 USM 通用语音编码器（磁盘约 `372 MiB`，十进制 `390 MB`）与 MobileNet-v5 视觉分支，通过 **MatFormer** 弹性子网动态缩放与**逐层嵌入（Per-Layer Embeddings, PLE）CPU 内存卸载**，在手机上仅需 **`1.5～3.0 GiB` 活跃内存**即可离线运行（`E12-18` 核算 E4B 占 `2.726 GiB`）。在旗舰安卓手机（LiteRT-LM INT4）上，文本首字延迟低至 `8.3 ms`（TPU）/ `25.9～27.1 ms`（GPU/CPU），端到端响应 `49～350 ms`。2026 年续作 **Gemma 4**（`arXiv:2607.02770`）全面转为 **Apache-2.0**，但工程选型须核验模态边界：**仅 `E2B`、`E4B` 与 `12B Unified` 支持原生音频**（`26B-A4B` 与 `31B` 仅为图文模型）。同类端侧效率参考还有 **Apple AFM 2025**（`arXiv:2507.13575`），其 ~3B 端侧文本+视觉模型以跨层 KV 共享与 2-bit QAT 压低 ANE 带宽，但须明确该报告未公开端到端语音编解码器。
2. **`whisper.cpp`、`llama.cpp`（`libmtmd`）、`faster-whisper` 与 `mlx-audio`**：端侧与轻量服务器语音栈的四大高频开源基石。**`whisper.cpp`**（MIT）以零依赖 C/C++ ggml 内核在 CPU、Metal、CUDA 与 CoreML 上运行量化 Whisper；上游 **`llama.cpp`（`libmtmd`）**（MIT）统一承载音视频编码适配器与端侧 GGUF 解码；**`faster-whisper`**（MIT）依托 CTranslate2 INT8 批处理引擎成为服务端与边缘 GPU/CPU 高吞吐 Whisper 标配；Apple Silicon 生态则以 **`mlx-audio`**（一站式本地 STT/TTS/S2S）、**`moshi-mlx`**（4-bit/8-bit，如 `moshiko-mlx-q4`）与无 GIL 的 **Rust Candle** 依托统一内存零拷贝在 MacBook Pro M3 实测跑通端侧实时全双工 Moshi 对话。
3. **`sherpa-onnx`（跨平台零 GPU 语音瑞士军刀）**：基于 ONNX Runtime C++ 内核与 12+ 门语言绑定，覆盖 Zipformer / Whisper / SenseVoice / Parakeet 流式 ASR、VITS / Piper / Kokoro TTS、Silero VAD 与说话人日志，无缝落地 Android、iOS、鸿蒙、树莓派、RISC-V 以及昇腾、瑞芯微、爱芯元智等边缘 NPU。
4. **ExecuTorch、Alibaba MNN 与 WebGPU / Transformers.js**：
   - **ExecuTorch**（PyTorch 官方端侧导出引擎，对接 XNNPACK / CoreML / Vulkan / Qualcomm QNN）已提供 Whisper、Gemma 3n、Voxtral 与 Parakeet 官方移动端运行器；
   - **Alibaba MNN**（`MNN-LLM / MNN-Chat`）原生在 Android/iOS 手机端支持 Qwen2.5-Omni（3B/7B）、Qwen3-Omni、Qwen2-Audio、CosyVoice 与离线数字人 TaoAvatar；
   - **Transformers.js + ONNX Runtime Web + WebGPU**：将 Q8/INT8 ONNX 模型编译为浏览器内 WebGPU 计算着色器（无 GPU 时自动回落 WASM），配合 Web Audio API 与 IndexedDB 本地缓存，实现零服务端、强隐私保护的浏览器内实时语音——例如直接在标签页内以 24 kHz 运行 **Kokoro-82M** TTS 与带 KV 缓存的 **Moonshine** 流式 ASR。
5. **超轻量端侧专用语音、全模态与音效模型锚点**：在专用边缘任务中，微型模型效率突出——TTS 端有 **Kokoro-82M**（Apache-2.0，StyleTTS2 + iSTFTNet，A100 RTF `~0.03`）、**Supertonic-3**（`arXiv:2503.23108`，99M 无 G2P 流匹配，M4 Pro 达 **`167×` 实时**）、**Kyutai Pocket-TTS**（100M 连续 CALM+LSD，M4 双核 CPU **`6×` 实时 / `~200 ms` TTFA**）、**KittenTTS v2**（Pico 7M 单手机核 `38～48 MiB` 内存实时运行）；ASR 端有 **Moonshine Tiny**（27M，摆脱 Whisper 30 秒补零，端侧 TTFT **`~50 ms`**，10 秒音频省算力 `5×`）、**SenseVoice-Small**（234M 非自回归，Apple ANE/GPU 实测 **`299×～382× RTFx`**）与 **Parakeet-TDT-0.6B**（160 ms 原生流式）；边缘音频生成与混合语音主干还包括 **Stable Audio Open Small**（341M，专为 Arm 移动端优化的音效生成模型）与 **Liquid AI LFM2 / LFM3-Audio**（面向端侧低延迟的混合架构音频模型）。

> **端侧与 Serving 四层商业许可雷区警示（完整 `L01–L25` 审计见[第 13 章 §13.5](13_evaluation-benchmarks-selection.md#sec-13-5)）**
>
> - **`Higgs Audio v2 / v3`（`L16`）**：v2 社区许可限 `≤10 万` 年活并叠加 Llama 3 条款；v3 权重仅限研究/非商用及附署名的创作者授权，商业 API 托管或产品内嵌须另签商业许可。
> - **`KittenTTS v2` 与 `Supertonic-3`（`L22`）**：尽管二者推理代码分别采用 Apache-2.0 与 MIT，但 `KittenTTS v2` 权重受 **Stellon Labs Community License** 约束，`Supertonic-3` 权重采用附带用例限制的 **BigScience Open RAIL-M**。
> - **`Kyutai Pocket-TTS`（`L22` / `L13`）**：代码 MIT，权重为 Hugging Face **门控 `CC-BY-4.0`**——需配置 `HF_TOKEN` 并履行署名义务，但属于商业洁净许可而非非商用。
> - **`Liquid AI LFM2 / 3-Audio`（`L15`）与 `Stable Audio Open Small`（`L17`）**：均设严格营收上限——`LFM Open License v1.0` 免费商用上限为机构年营收 **`≤1,000 万美元`**，Stability Community License 上限为 **`<100 万美元 ARR`**。

<a name="sec-12-5-3"></a>

### 12.5.3 异构端侧芯片部署现实与工程约束

端侧部署成败往往取决于算法与芯片微架构的匹配度。下表总结三大主流边缘加速器的真实瓶颈与避障策略：

| 端侧硬件平台 | 主力软件栈 | 音频 / 全模态核心优势 | 真实瓶颈与高频工程陷阱 |
|---|---|---|---|
| **Apple Silicon**（M/A 系列 Metal + ANE） | `MLX`、`llama.cpp`（Metal）、CoreML、Rust Candle | 统一内存零拷贝消除多阶段传输停顿；ANE 极低功耗适合全天候常驻 VAD / ASR / 视觉 ViT 卸载 | **ANE 4-bit 回退陷阱**：苹果神经引擎高度偏好 FP16 / INT8，**INT4 权重往往静默回退到 Metal GPU**；CoreML 需静态或分桶固定张量形状 |
| **Qualcomm Hexagon NPU**（骁龙手机/PC） | Qualcomm QNN SDK（HTP）、LiteRT、ExecuTorch QNN Delegate | HMX 矩阵引擎对 INT8 与 W8A16 Conformer/USM 编码器及量化 LLM 解码提供极高能效比（TOPS/W） | **前端算子缺位**：STFT、梅尔滤波器组等 DSP 算子常无原生 NPU 支持，须异构回落 CPU；全模态需手工切分子图并严格对齐静态维度 |
| **NVIDIA Jetson Orin**（Nano / NX / AGX） | JetPack、TensorRT、TensorRT-LLM、Triton | 与云端完全同源的 CUDA / TensorRT 工具链，支持动态形状、FP16/INT8/FP8 及 GPU 端频谱计算 | 功耗包络高（7～60 W vs. 手机 NPU 2～5 W）；Orin Nano 8 GiB 须限制在 $\le 4\mathrm{B}$ 量化模型（如 Gemma 3n E4B），7B～9B 完整全模态需 AGX Orin（32/64 GiB） |

![图64 端侧与边缘全模态部署（llama.cpp-omni、Gemma 3n LiteRT、Moshi MLX、T-Mimi）内存占用与首包延迟全景](../figures/fig64_ch12_edge_llamacpp_ram_latency.png)

读 **图 64** 时，可以沿着横轴内存占用与纵轴首包延迟快速为自己的产品形态锚定可行硬件档位：从 `65.5 MiB`（`0.0640 GiB`，十进制 `68.7 MB`）的 `T-Mimi` 手机声码器、1.5～3 GiB 的 `Gemma 3n LiteRT`，一直覆盖到 9～11 GiB 的 `llama.cpp-omni` 9B 全双工。

若需直接运行云端 FP8 服务与端侧量化回退命令，涵盖 `vLLM-Omni` FP8 + Prometheus TTFA 探测、`SGLang-Omni` RadixAttention FP8、`llama.cpp-omni` 五 GGUF 与 `sherpa-onnx` CPU 回退，请配合操作 Layer-2 实战手册 [**手册 07（HB-07）工坊 2 §3.4**](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

---

<a name="sec-12-6"></a>

## 12.6 失效边界、8 段确定性试听音频与 18 道零 GPU 练习（E12-01 ～ E12-18）

<a name="sec-12-6-1"></a>

### 12.6.1 全章核心机制失效边界总表

下表收束本章五大工程模块的一句话可证伪失效边界与直接替代方案，供上线容量评审与压测排障速查：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|---|
| **Roofline 带宽上限与 $\overline{\mathrm{RTF}}$ 验收** | 启用 CUDA Graph 且显存未触顶的稳态负载 | 平均 $\mathrm{RTF} < 1$（如 `0.91`）遇单块调度尖峰仍会触发连续卡顿；仅看 $\mathrm{TTFB}$ 会被 44 字节 WAV 文件头蒙蔽数百毫秒 | 强制监控 p95/p99 $\mathrm{TTFA}$、$\mathrm{ICL}$ 抖动与零卡顿 $\mathrm{Goodput}_{\mathrm{SLO}}$，并核算 $\min(C_{\max}^{\mathrm{BW}}, C_{\max}^{\mathrm{VRAM}})$ |
| **单卡串行共置或失衡 SM 切分** | 极低并发（$C=1\text{–}2$）测试环境 | 单卡串行共置 LM 与声码器在高并发下因队头阻塞令 p99 吞吐腰斩；过窄的 Codec 分区（如 116/16 SM）会诱发声码器饥饿 | 百亿集群走 `vLLM-Omni`/`SGLang-Omni` 跨卡解耦；单卡部署采用 `VoxServe` 平衡 SM 切分（如 100/32 SM）+ 满卡紧急抢占车道 |
| **全模型均匀 INT4 量化与纯文本验收** | 仅限纯文本问答 LLM 且不输出波形 | LLM 骨干在 6-bit 即出现文本升分但情感跌 `-3.91 pp` 的词义盲点；音频编码器 `W4A4` 擦音失真飙升；声码器全 INT4 令 PESQ 从 `3.21` 崩至 `2.32` 并爆发金属蜂鸣 | 严格遵循三子系统异构量化律：LLM 配副语言探针量化，编码器用 FP16/INT8/`W4A8`，声码器守 FP16/FP32 或 `T-Mimi` 末两层+线性头 FP32 |
| **激进 1 步蒸馏与朴素连续早退** | 轨迹笔直且短句稳态声学场景 | 未经蒸馏的 2 步朴素 Euler 在弯曲流上彻底飞离流形；无周期刷新的文本式连续早退会导致语音自回归 KV 漂移滚雪球放大 | 采用 MeanFlow / `IntMeanFlow` / Shortcut / LSD 的 2～4 NFE 甜点区；早退必配 `SPAR-K` 周期全深度刷新，长音频剪枝优先 `Triage` / `AudioTETRIS` |
| **无 RoPE 平移的滑窗 KV 与 ANE 4-bit 盲导** | 极短单轮问答或纯 CPU/Metal 推理 | 驱逐旧 KV 块后若未对幸存后缀执行 $-N_{\mathrm{disc}}$ 位置平移，会引入显著 RoPE 相位空洞引发复读崩溃；Apple ANE 接收 INT4 模型常静默回退 GPU | 采用 `4000/3500` 双水位滞回驱逐 + RoPE 后缀同步左移；ANE 卸载模块保持 FP16/INT8，STFT/Mel 在高通 NPU 上显式异构切分 |

<a name="sec-12-6-2"></a>

### 12.6.2 8 段确定性零 GPU 试听音频（量化悬崖、编码器擦音与少步蒸馏对照）

以下 8 段 16 kHz 单声道 WAV 音频由 [`generate_ch12_audio.py`](../codes/chapters/ch12/examples/generate_ch12_audio.py) 经本章三个纯 NumPy 核确定性合成，同实验组内严格共用统一导出增益（拒绝逐文件峰值归一化，完整保留能量与失真真实对比），并在 [`MANIFEST.json`](../codes/chapters/ch12/audio/MANIFEST.json) 中锁存 SHA-256 摘要。**试听前请调低音量**，建议先听每组参考段再横向切换对比：

| 实验组与共享增益 | 试听音频链接（2.56 s，16 kHz 单声道） | 有效 / 峰值电平（dBFS） | 客观诊断与关键听觉现象 |
|---|---|---|---|
| **组 A · 声码器量化悬崖**（共享增益 `1.0482`） | [ch12_ref_fp32_speech.wav](../codes/chapters/ch12/audio/ch12_ref_fp32_speech.wav) | $-14.836$ / $-2.445$ | FP32 干净参考语音：清晰基频谐波与 4.3～5.7 kHz 清脆高频擦音 |
| **组 A · 声码器量化悬崖**（共享增益 `1.0482`） | [ch12_vocoder_mixed_int8_fp32tail.wav](../codes/chapters/ch12/audio/ch12_vocoder_mixed_int8_fp32tail.wav) | $-14.824$ / $-2.414$ | `T-Mimi` 混合精度（内层 INT8 + 贴近波形末层 FP32）：SI-SDR **`38.63 dB`**，高频杂散 `-10.66 dB`，听感平滑自然 |
| **组 A · 声码器量化悬崖**（共享增益 `1.0482`） | [ch12_vocoder_full_int4_buzz.wav](../codes/chapters/ch12/audio/ch12_vocoder_full_int4_buzz.wav) | $-14.534$ / $-1.412$ | 朴素全 INT4 声码器（经 Snake 周期激活与多相上采样）：SI-SDR 骤跌至 **`10.10 dB`**，高频杂散飙至 **`+17.87 dB`**，明显金属蜂鸣 |
| **组 B · 编码器擦音退化**（共享增益 `0.9892`） | [ch12_encoder_w4a8_fricative_clean.wav](../codes/chapters/ch12/audio/ch12_encoder_w4a8_fricative_clean.wav) | $-15.580$ / $-1.625$ | 音频编码器 `W4A8`（8 dB SNR 含噪擦音）：SI-SDR **`24.03 dB`**，擦音频带误差 `-15.94 dB`，嘶擦音轮廓清晰 |
| **组 B · 编码器擦音退化**（共享增益 `0.9892`） | [ch12_encoder_w4a4_fricative_degraded.wav](../codes/chapters/ch12/audio/ch12_encoder_w4a4_fricative_degraded.wav) | $-15.807$ / $-1.412$ | 音频编码器 `W4A4`（4-bit 激活截断）：SI-SDR 跌至 **`8.86 dB`**，擦音频带误差恶化至 **`-1.01 dB`**，高频嘶擦模糊颗粒化 |
| **组 C · 少步 ODE 蒸馏**（共享增益 `0.5254`） | [ch12_ode_16step_reference.wav](../codes/chapters/ch12/audio/ch12_ode_16step_reference.wav) | $-15.437$ / $-4.804$ | 16 步弯曲流中点 ODE 参考合成：共振峰过渡精准，计算成本最高 |
| **组 C · 少步 ODE 蒸馏**（共享增益 `0.5254`） | [ch12_ode_2step_naive_euler_collapse.wav](../codes/chapters/ch12/audio/ch12_ode_2step_naive_euler_collapse.wav) | $-11.355$ / $-1.412$ | 朴素 2 步 Euler 积分（无蒸馏）：潜轨迹平均误差 `4.3203`，相对 16 步 SI-SDR 崩至 **`-2.74 dB`**，音色严重畸变发闷 |
| **组 C · 少步 ODE 蒸馏**（共享增益 `0.5254`） | [ch12_ode_2step_meanflow_clean.wav](../codes/chapters/ch12/audio/ch12_ode_2step_meanflow_clean.wav) | $-15.424$ / $-4.829$ | 2 步 MeanFlow / 一致性蒸馏求解器：潜轨迹误差 **`0.0`**，相对 16 步 SI-SDR 高达 **`43.26 dB`**，以 $8\times$ 更少步数纯净还原 |

<a name="sec-12-6-3"></a>

### 12.6.3 18 道零 GPU 练习（E12-01 ～ E12-18）

以下 18 道确定性练习全部基于纯 NumPy 零 GPU 实现，统一入口为 [`chapter12_experiments.py`](../codes/chapters/ch12/chapter12_experiments.py)。在仓库根目录运行以下命令可在 `0.5 s` 内（实测约 `0.04 s`）完成全部 18 组数值核验与 8 段试听音频字节完整性检验：

```bash
.venv/bin/python -m codes.chapters.ch12.chapter12_experiments
.venv/bin/python -m codes.chapters.ch12.examples.generate_ch12_audio --check
```

全部 18 道练习与本章双轨阅读路径一一对应，按难度与系统定位分为两层：

| 练习分层 | 题号范围 | 建议先修与定位 |
|---|---|---|
| **基础与核心练习** | `E12-01`～`E12-10`、`E12-17`～`E12-18` | 覆盖 Roofline 与双流显存总账、解耦引擎与 SM 空间切分、三子系统异构量化铁律及端侧滑窗 KV 与流水线，读完 §12.1～§12.3 与 §12.5 即可逐题推算 |
| **★ 进阶与前沿延伸练习** | `E12-11`～`E12-16` | 对应 `[★★ 进阶选读]` 的二阶 Hessian 混合精度背包（§12.3.1 末）、少步流匹配蒸馏与长音频动态剪枝早退（§12.4） |

<a id="e12-01"></a>

#### E12-01：Prefill 与 Decode 的 Roofline 算术强度及 H100 屋顶拐点

H100 SXM 的 HBM3 带宽为 $3.35\ \mathrm{TB/s}$，FP16 与 FP8 稠密峰值算力分别为 $989\ \mathrm{TFLOPS}$ 与 $1979\ \mathrm{TFLOPS}$。请按式 `(12-1)` 与 `(12-2)` 计算两档精度下的硬件屋顶拐点 $I^*$，再核算一个 $4096 \times 4096$ FP16 线性层在单路解码（$B = 1, T = 1$）、批解码（$B = 32, T = 1$）与 Prefill（$B = 1, S = 2048$）下的算术强度、Tensor Core 利用率及受限区。

**参考答案**：由式 `(12-1)` $I^* = P_{\max} / B_{\mathrm{HBM}}$，H100 SXM 的硬件拐点分别为：

- **FP16 屋顶拐点**：$989 / 3.35 = 295.22\ \mathrm{FLOP/B}$。
- **FP8 屋顶拐点**：$1979 / 3.35 = 590.75\ \mathrm{FLOP/B}$。

对 $d_{\mathrm{in}} = d_{\mathrm{out}} = 4096$、$b_w = b_a = 2\ \mathrm{B}$ 的线性层，由式 `(12-2)` $I(M) = 2 M d^2 / (2 d^2 + 4 M d) = M / (1 + 2M/4096)$，代入三种并发规模得：

| 运行工况 | 总 token 数 $M$ | 算术强度 ($\mathrm{FLOP/B}$) | Tensor Core 利用率 | 物理受限区 |
|---|---:|---:|---:|---|
| **单路解码（$B=1, T=1$）** | $1$ | $0.9995$ | $0.339\%$ | 严重显存带宽受限 |
| **批解码（$B=32, T=1$）** | $32$ | $31.508$ | $10.67\%$ | 仍处显存带宽受限 |
| **Prefill（$B=1, S=2048$）** | $2048$ | $1024.0$ | $100.0\%$ | 完全算力受限 |

**工程启示**：流式单路音频解码仅用掉 H100 不足千分之四的矩阵算力；要榨干硬件吞吐，必须依靠连续批处理摊销权重搬运并采用低比特权重压缩。

<a id="e12-02"></a>

#### E12-02：HBM3 带宽墙下的单卡实时并发路数天花板

某 32 层、8 KV 头、$d_k = 128$ 的语音主干部署在单张 H100（$3.35\ \mathrm{TB/s}$，带宽有效利用率 $\eta_{\mathrm{bw}} = 0.75$）上。先按式 `(12-3)` 与第 0 章公式计算单步 FP16 KV 占用，再核算 10 分钟音频在三种场景下的单步耗时（$C=1$）与实时并发上限 $C_{\max}$：

1. 7.6B 稠密 FP16 模型、12.5 Hz 帧率、上下文 $S = 8192$ token；
2. 3.3B 激活 MoE FP8 模型（FP8 KV）、12.5 Hz 帧率、上下文 $S = 8192$ token；
3. 7.6B 稠密 FP16 模型、50 Hz 全双工双轨长音频（$S = 60,000$ token）。

**参考答案**：FP16 单 token 全层 KV 字节为 $2 \times 32 \times 8 \times 128 \times 2 = 131,072\ \mathrm{B} = 128.0\ \mathrm{KiB}$（FP8 减半为 $64.0\ \mathrm{KiB}$）。H100 有效带宽为 $3.35 \times 1000 \times 0.75 = 2512.5\ \mathrm{GB/s}$。代入式 `(12-3)` 得：

| 部署规格与语境 | $C=1$ 单步耗时 | 实时步长预算 | 实时并发上限 $C_{\max}$ |
|---|---:|---:|---:|
| **7.6B 稠密 FP16 · 12.5 Hz（8K）** | $6.477\ \mathrm{ms}$ | $80.0\ \mathrm{ms}$ | $173$ 路 |
| **3.3B 激活 MoE FP8 · 12.5 Hz（8K）** | $1.527\ \mathrm{ms}$ | $80.0\ \mathrm{ms}$ | $368$ 路 |
| **7.6B 稠密 FP16 · 50 Hz 全双工（60K）** | — | $20.0\ \mathrm{ms}$ | **$4$ 路** |

当帧率翻升 4 倍至 50 Hz 且双轨长序列推高至 60,000 token 时，单路 KV 达 $7.32\ \mathrm{GiB}$，同时步长预算缩至 $20\ \mathrm{ms}$，并发上限断崖式跌至仅 $4$ 路。

**工程启示**：低帧率编解码器（如 12.5 Hz）叠加稀疏激活 MoE 与 FP8 KV 是拉高单卡语音并发路数的三大倍增器。

<a id="e12-03"></a>

#### E12-03：双流 Thinker–Talker 二进制显存总账与音频上下文 token 税

按式 `(12-4)` 严格采用二进制单位 `MiB` / `GiB` 审计一款 9B 端侧全模态栈的运行显存：Thinker 8B 采用 `Q4_K_M`（$0.56\ \mathrm{B/param}$），Talker 0.35B、编码器 0.45B 与声码器 0.20B 均为 FP16；Thinker 36 层 / 8 KV 头 / $d_k=128$ / $S=8192$，Talker 20 层 / 4 KV 头 / $d_k=64$ / $S=2048$，FP16 KV，运行缓冲合计 $2560\ \mathrm{MiB}$。同时核对 10 分钟音频在 12.5 Hz 单工、12.5 Hz 全双工与 50 Hz 单工下的音频 token 数。

**参考答案**：逐项核算四子网权重、双流 KV 与运行缓冲：

- **权重总计**：Thinker $4.172\ \mathrm{GiB}$（十进制 $4.48\ \mathrm{GB}$）叠加其余三子网 $1.863\ \mathrm{GiB}$（十进制 $2.00\ \mathrm{GB}$）共 $6.035\ \mathrm{GiB}$（十进制 $6.48\ \mathrm{GB}$），其中声码器权重（$0.373\ \mathrm{GiB}$）仅占权重总量的 $6.17\%$。
- **双流 KV 缓存**：Thinker KV 为 $2 \times 36 \times 8 \times 128 \times 8192 \times 2 / 2^{20} = 1152.0\ \mathrm{MiB}$（与第 0 章公式误差 $0.0$）；Talker KV 为 $40.0\ \mathrm{MiB}$。
- **运行总显存**：权重 $6.035\ \mathrm{GiB}$ 加 KV $1.164\ \mathrm{GiB}$ 加运行缓冲 $2.500\ \mathrm{GiB}$ 合计 **$9.699\ \mathrm{GiB}$**，可稳稳装入 12 GiB 端侧内存。

对于 10 分钟（$600\ \mathrm{s}$）音频：12.5 Hz 单工耗 $7500$ token、12.5 Hz 全双工双轨耗 $15000$ token、50 Hz 单工高达 $30000$ token。

**工程启示**：声码器仅占端侧全模态权重的约 $6\%$，却直接决定人声听感；省显存应压 Thinker 量化与 KV，而非牺牲声码器精度。

<a id="e12-04"></a>

#### E12-04：帧移归一化 RTF、WAV 文件头陷阱与 ASG 感知投机解码

某流式语音服务在 $14.0\ \mathrm{ms}$ 立刻吐出 44 字节 WAV 文件头，首帧可播 PCM 实于 $218.0\ \mathrm{ms}$ 抵达；后续 8 个帧移 $D_{\mathrm{hop}} = 80.0\ \mathrm{ms}$ 的音频块计算耗时为 $[62, 68, 66, 146, 62, 60, 60, 60]\ \mathrm{ms}$。请按式 `(12-5)` 计算虚假领先差、平均 RTF、RTFx、块间抖动 MAD 及 $0\ \mathrm{ms}$ 与 $45\ \mathrm{ms}$ 抖动缓冲下的卡顿次数。

另按式 `(12-6)` 核算草稿长 $K = 4$、单步草稿开销 $\gamma = 0.12$ 时，精确匹配（$\alpha = 0.35$）与 ASG 感知等价（$\alpha = 0.78$）的投机加速比。

**参考答案**：首先揭露首字节陷阱：$\mathrm{TTFB} = 14.0\ \mathrm{ms}$ 相对真实首包音频 $\mathrm{TTFA} = 218.0\ \mathrm{ms}$ 制造了高达 $204.0\ \mathrm{ms}$ 的静默假象。

8 块平均计算时间为 $73.0\ \mathrm{ms}$，故帧移归一化 $\mathrm{RTF} = 73.0 / 80.0 = 0.9125$（$\mathrm{RTFx} = 1.096$），块间抖动 MAD 为 $20.408\ \mathrm{ms}$。尽管平均 $\mathrm{RTF} < 1$，第 4 块的 $146\ \mathrm{ms}$ 尖峰在零缓冲下仍触发 **$3$ 次** 播放卡顿（最大迟到 $40.0\ \mathrm{ms}$）；加入 $45\ \mathrm{ms}$ 抖动缓冲后卡顿数归零（$0$ 次）。

由式 `(12-6)`，单轮验证总开销为 $1 + 4 \times 0.12 = 1.48$：

- **精确匹配（$\alpha = 0.35$）**：期望接受 $(1 - 0.35^5)/0.65 = 1.531$ token，有效加速仅 $1.531 / 1.48 = 1.034\times$。
- **ASG 感知等价（$\alpha = 0.78$）**：期望接受 $(1 - 0.78^5)/0.22 = 3.233$ token，有效加速跃升至 $3.233 / 1.48 = 2.185\times$。

**工程启示**：流式音频验收必须测真实 PCM 抵达时刻并管控块间抖动；编解码器投机解码唯有放宽为听感等价类（ASG），才能跨过 $2\times$ 加速门槛。

<a id="e12-05"></a>

#### E12-05：解耦 Serving 提速复核与跨阶段隐状态 IPC 带宽膨胀

核验三项公开生产解耦引擎指标：`vLLM-Omni` 将 A100 Qwen3-Omni 首包延迟由 $426,078\ \mathrm{ms}$ 压至 $1,164\ \mathrm{ms}$ 的降幅、H200 Qwen3-TTS 由 $15,513\ \mathrm{ms}$ 压至 $64\ \mathrm{ms}$ 的提速倍数，以及 `SGLang-Omni` CUDA-Graph CFM 在 $\mathrm{RTF} = 0.0513$ 时的 RTFx。再按式 `(12-7)` 计算 32 路并发、12.5 Hz 帧率下，Thinker 向 Talker 传递 4096 维 FP16 隐状态与 4 字节 int32 token ID 的带宽对比。

**参考答案**：解耦阶段调度消除长尾排队阻塞后，三项实测收益分别为：

- **`vLLM-Omni` 首包降幅与提速**：Qwen3-Omni 首包延迟削减 $1 - 1164 / 426078 = 99.73\%$；Qwen3-TTS 首包提速 $15513 / 64 = 242.39\times$。
- **`SGLang-Omni` 反实时率**：$\mathrm{RTFx} = 1 / 0.0513 = 19.49\times$。

对于跨阶段进程通信，由式 `(12-7)`：

$$
\mathrm{BW}_{\mathrm{hid}} = 32 \times 12.5 \times 4096 \times 2 = 3.277\ \mathrm{MB/s}, \qquad
\mathrm{BW}_{\mathrm{tok}} = 32 \times 12.5 \times 4 = 1.6\ \mathrm{KB/s}.
$$

连续隐状态带宽恰好是离散 token ID 的 $4096 \times 2 / 4 = 2048.0\times$。

**工程启示**：解耦架构虽然换来百倍级首包提速，但在高并发下传输连续隐状态会带来两千倍的跨阶段带宽放大，跨节点部署须走 RDMA 或共享显存零拷贝。

<a id="e12-06"></a>

#### E12-06：`VoxServe` 单卡 132-SM 空间切分与三车道 SLO 有效吞吐

在单张 132-SM H100 上运行 SpeechLM 解码与神经声码器，LM 缩放指数 $0.55$、声码器缩放指数 $0.82$，目标 TTFA $\le 200\ \mathrm{ms}$ 且零卡顿。请按式 `(12-8)` 对比四种配置在 $90\%$ 与 $99\%$ SLO 下的有效吞吐（$\mathrm{req/s}$）：无切分串行（`132/0`）、失衡切分（`116/16`）、平衡切分加异步宿主（`100/32`）以及同分区退回同步宿主（`100/32` 同步）。

**参考答案**：按式 `(12-8)` 的本地解析玩具模型核算，四组单卡调度策略的 SLO 有效吞吐对照如下：

| 单卡 SM 切分与调度配置 | $90\%$ SLO 吞吐（模型） | $99\%$ SLO 吞吐（模型） | 瓶颈机制诊断 |
|---|---:|---:|---|
| **无切分串行（`132/0`）** | $42.00\ \mathrm{req/s}$ | $30.24\ \mathrm{req/s}$ | 串行队头争用重创 `P99` |
| **失衡切分（`116/16`）** | $27.50\ \mathrm{req/s}$ | — | 声码器 SM 严重饥饿 |
| **平衡切分 + 异步宿主（`100/32`）** | **$48.56\ \mathrm{req/s}$** | **$44.53\ \mathrm{req/s}$** | 空间并行重叠，尾吞吐跃升 |
| **平衡切分 + 同步宿主（`100/32`）** | $37.87\ \mathrm{req/s}$ | $34.73\ \mathrm{req/s}$ | 宿主同步气泡损失 $22\%$ |

在本地解析模型下，平衡 `100/32 SM` 切分配合三车道紧急抢占与异步宿主循环，相对无切分串行将严苛 $99\%$ SLO 吞吐抬升了 $47.3\%$。作为对照，`arXiv:2602.00269` 原论文 H100 实测值为平衡 `48 / 44`、无切分 `42`、`116/16` 饥饿 `34`、同步宿主 `38 / 30 req/s`，趋势与瓶颈排序完全一致。

**工程启示**：在单卡部署全模态流式服务时，给计算密集的声码器划出约四分之一专属 SM 并解耦宿主循环，是稳住 `P99` 零卡顿吞吐的核心手段。

<a id="e12-07"></a>

#### E12-07：对称/非对称均匀量化与每通道离群通道挽救

按式 `(12-9)`～`(12-11)` 完成三项量化基线检验：

1. 4096 点正弦波在对称 INT8 与 INT4 下的实测 SQNR，并对照第 0 章 PCM 理论公式 $6.02 B + 1.76\ \mathrm{dB}$；
2. 2048 点单侧非负 ReLU 激活张量在对称与非对称 INT4 下的 SQNR；
3. $32 \times 64$ 权重矩阵（第 0 通道幅值放大 $12\times$ 形成离群通道）在每张量与每通道 INT4 下的 SQNR 与增益。

**参考答案**：三项对比定量揭示了现代量化算法的三条基本公理：

- **正弦波精度律**：对称 INT8 实测 SQNR 为 $49.95\ \mathrm{dB}$，与理论值 $49.93\ \mathrm{dB}$ 严丝合缝；降至 INT4 后步长扩大 $16\times$，SQNR 骤降至 $25.09\ \mathrm{dB}$。
- **非对称激活优势**：单侧 ReLU 激活浪费对称量化的整整一半负数区间，改用非对称仿射 INT4 将 SQNR 由 $17.63\ \mathrm{dB}$ 拉升至 $24.31\ \mathrm{dB}$（净增 $+6.68\ \mathrm{dB}$）。
- **每通道离群挽救**：单个 $12\times$ 离群通道会把每张量全局步长撑大 12 倍，拖垮其余 31 个正常通道（SQNR 仅 $7.25\ \mathrm{dB}$）；改用每通道独立缩放后 SQNR 跃升至 $18.92\ \mathrm{dB}$，挽回 **$+11.66\ \mathrm{dB}$**。

**工程启示**：声学与大模型权重普遍存在单侧偏斜与离群通道，每通道权重缩放加非对称激活映射是低比特量化不崩溃的最低配置。

<a id="e12-08"></a>

#### E12-08：子系统一——LLM 主干“词义盲点”模拟器

构造 32 维隐状态与 500 条样本：词义分类信号位于强幅值方向（幅值 $2.40$），副语言情感线索位于正交低能量子空间（幅值 $0.36$），骨干权重含两个大离群词义列。对比 FP16 基线与 6-bit、4-bit 粗粒度量化下的词义准确率及情感准确率降幅（复现 `arXiv:2609.26823` 现象）。

**参考答案**：随着量化位宽收紧，粗步长量化噪声首先淹没低能量副语言子空间，而宽间隔词义分类边界依然纹丝不动：

| 量化位宽 | 词义准确率 | 词义降幅 | 副语言情感准确率变化 |
|---|---:|---:|---:|
| **FP16 基线** | $100.0\%$ | $0.0\ \mathrm{pp}$ | 基线 $89.0\%$ |
| **6-bit 量化** | $100.0\%$ | $0.0\ \mathrm{pp}$ | 跌落 **$-3.6\ \mathrm{pp}$** |
| **4-bit 量化** | $100.0\%$ | $0.0\ \mathrm{pp}$ | 暴跌 **$-34.0\ \mathrm{pp}$** |

在 4-bit 档位，单看转写词义指标呈现出“零损失”的假象，但细微情绪判别能力已崩掉三分之一以上。

**工程启示**：验收量化后的全模态语言主干不能只跑文本或 ASR 评测集，必须同步加测情感、讽刺与韵律探针以防掉进词义盲点。

<a id="e12-09"></a>

#### E12-09：子系统二——音频编码器 `W4A8` 与 `W4A4` 的高频擦音退化

在含 $4.5$～$6.5\ \mathrm{kHz}$ 清擦音爆发且叠加 $8.0\ \mathrm{dB}$ SNR 加性噪声的 16 kHz 语音上，运行 32 点正交分析编码器，分别对比每通道 4-bit 权重加 8-bit 激活（`W4A8`）与加 4-bit 激活（`W4A4`）的激活 SQNR、重建 SI-SDR 及 $3.5\ \mathrm{kHz}$ 以上高频擦音相对误差（$\mathrm{dB}$）。

**参考答案**：音频编码器输入跨越宽广动态范围，强元音尖峰会撑大全局激活量化步长，导致 4-bit 仅有的 16 个离散档位把微弱清擦音彻底抹成量化底噪：

| 音频编码器量化方案 | 激活 SQNR ($\uparrow$) | 重建 SI-SDR ($\uparrow$) | 高频擦音误差 ($\downarrow$) |
|---|---:|---:|---:|
| **`W4A8`（8-bit 激活）** | $26.71\ \mathrm{dB}$ | $26.57\ \mathrm{dB}$ | $-18.84\ \mathrm{dB}$ |
| **`W4A4`（4-bit 激活）** | $8.59\ \mathrm{dB}$ | $9.89\ \mathrm{dB}$ | $-2.06\ \mathrm{dB}$ |

把激活从 8-bit 压到 4-bit 后，激活 SQNR 狂跌 $18.12\ \mathrm{dB}$，重建 SI-SDR 崩塌 $16.68\ \mathrm{dB}$，高频擦音相对失真暴涨 **$+16.78\ \mathrm{dB}$**。

**工程启示**：遵循异构量化第二子系统铁律，音频编码器权重可激进压至 4-bit，但激活必须守住 8-bit（`W4A8` 或 `W8A8`）以保住嘈杂环境下的辅音清晰度。

<a id="e12-10"></a>

#### E12-10：子系统三——神经声码器全 INT4 Snake 悬崖与 `T-Mimi` 混合精度

在包含二通道多相上采样与周期 `Snake` 激活（$\alpha = 5.0$，式 `(12-13)`）的玩具声码器上，对比三种位宽策略在宽带语音上的 SI-SDR 与 $3.5\ \mathrm{kHz}$ 以上高频杂散比：内层 INT8 + 波形末层 FP32、全层 INT8、全层 INT4。另核算 Meta `T-Mimi` 在 Galaxy S22 上每 80 ms 帧耗时 $4.4\ \mathrm{ms}$（CNN-Mimi 为 $42.1\ \mathrm{ms}$）的 RTF 与提速倍数。

**参考答案**：由式 `(12-13)`，`Snake` 导数 $1 + \sin(2\alpha x)$ 对贴近波形输出的末层相位舍入高度敏感，叠加奇偶多相抵消破坏后引发刺耳金属滋滋声：

| 声码器量化配置 | 重建 SI-SDR ($\uparrow$) | 高频杂散比 ($\downarrow$) | 听感状态 |
|---|---:|---:|---|
| **内层 INT8 + 末层 FP32** | **$41.54\ \mathrm{dB}$** | **$-23.19\ \mathrm{dB}$** | 透明高保真 |
| **全层均匀 INT8** | $37.33\ \mathrm{dB}$ | — | 轻度高频退化（较 FP32 末层跌 $4.21\ \mathrm{dB}$） |
| **全层均匀 INT4** | $12.45\ \mathrm{dB}$ | **$+6.37\ \mathrm{dB}$** | 金属杂散压过原声 |

硬件端效率上，`T-Mimi` 用量化友好型 Transformer 替代转置卷积，在 Galaxy S22 上达成 $\mathrm{RTF} = 4.4 / 80.0 = 0.055$，较 CNN-Mimi 提速 $42.1 / 4.4 = 9.57\times$。

**工程启示**：波形直连的神经声码器末层必须锁定 FP16/FP32 保护；若需全端侧低比特部署，应优先换用原生量化友好的 `T-Mimi` 架构。

<a id="e12-11"></a>

#### E12-11：★ 二阶 Hessian 灵敏度与动态规划最优混合精度分配

某 4 层等长网络（每层 128 个参数）对角 Hessian 曲率依次为 $[1, 2, 80, 2000]$，跨度达 $2000\times$（模拟从冗余内层到波形末层）。给定平均位宽预算 $8.0\ \mathrm{bits}$ 与候选位宽 $\{4, 8, 16\}$，按式 `(12-12)` 的二阶泰勒扰动目标求精确动态规划最优位宽组合，并对比均匀 8-bit 的总损失扰动。

**参考答案**：二阶扰动 $\Delta\mathcal{L}_l \approx \frac{1}{2} \sum_j H_{l,jj} (\Delta w_{l,j})^2$ 对高曲率末层的舍入误差放大了两千倍。多选背包动态规划在平均 $8.0\ \mathrm{bits}$ 硬约束下自动给出非均匀解 **`[4, 4, 8, 16]`**（平均 $(4 + 4 + 8 + 16)/4 = 8.0\ \mathrm{bits}$）：

- **最优混合精度 `[4, 4, 8, 16]`**：总二阶损失扰动仅为 **$0.408216$**。
- **均匀 8-bit `[8, 8, 8, 8]`**：总二阶损失扰动高达 **$0.77091$**。

同等模型体积下，Hessian 引导的混合精度分配把总损失扰动削减了 **$1.89\times$**。

**工程启示**：全模态异构量化的数学本质正是曲率驱动的位宽重分配——从低曲率内部层省下比特，集中保护高曲率波形末层与关键投影头。

<a id="e12-12"></a>

#### E12-12：★ 弯曲螺旋流 ODE 的步数截断误差：Euler 与中点法对照

考察二维弯曲螺旋速度场 $\mathrm{d}(\mathbf{z} - \mathbf{z}_{\mathrm{tgt}})/\mathrm{d}\tau = (-\lambda \mathbf{I} + \omega \mathbf{J})(\mathbf{z} - \mathbf{z}_{\mathrm{tgt}})$，取 $\omega = 2.4$、$\lambda = 1.6$、起点 $\mathbf{z}_0 = [-1.2, 0.9]$、目标 $\mathbf{z}_{\mathrm{tgt}} = [1.0, 0.2]$。计算 $\tau = 1$ 处的精确终点，并比较显式一阶 Euler 与二阶中点法（RK2）在 2 步与 16 步下的末端欧氏误差。

**参考答案**：代入解析流映射 $\mathbf{z}(1) = \mathbf{z}_{\mathrm{tgt}} + e^{-1.6}\mathbf{R}(2.4)(\mathbf{z}_0 - \mathbf{z}_{\mathrm{tgt}})$，精确终点为 $[1.2321, -0.2042]$。四组数值积分误差如下：

| 积分求解器 | 2 步末端误差 | 16 步末端误差 | 误差收敛特征 |
|---|---:|---:|---|
| **一阶 Euler 法** | $2.99541$ | $0.13762$ | $O(1/N)$，2 步严重冲出螺旋 |
| **二阶中点法（RK2）** | $0.61617$ | $0.007787$ | $O(1/N^2)$，16 步精准贴合 |

高曲率流场下，仅靠简单削减普通 ODE 积分步数至 2 步会让轨迹严重切线飞出（误差近 $3.0$），对应到声码器即是彻底失真发闷的人声。

**工程启示**：少步推理不能靠硬砍未蒸馏扩散或流匹配模型的求解步数实现，必须通过流拉直或直接学习跨步平均速度场消除轨迹曲率。

<a id="e12-13"></a>

#### E12-13：★ MeanFlow 偏微分恒等式、Shortcut 自洽与单步 LSD 提速

延续 `E12-12` 的弯曲螺旋流，在区间 $(\tau_{\mathrm{src}}, \tau_{\mathrm{dst}}) = (0.25, 0.75)$ 上数值检验前向下端点 MeanFlow 偏微分恒等式（式 `(12-17)`）残差、在 $\delta = 0.5$ 上检验 Shortcut 二元自洽残差（式 `(12-16)`），并核对 1 步 LSD（式 `(12-18)`）与 2 步 MeanFlow 的末端误差。最后设单次网络前向耗时 $3.2\ \mathrm{ms}$、音频帧移 $80.0\ \mathrm{ms}$，对比 16 步 + CFG、2 步蒸馏与 1 步 LSD 的 RTF 与提速比。

**参考答案**：流映射蒸馏直接以大跨度平均速度跳过弯曲轨迹，四项数学检验达到机器精度量级：

- **MeanFlow 偏微分恒等式残差**：$6.36 \times 10^{-11}$（由中心差分截断主导）。
- **Shortcut 二元自洽误差**：精确为 **$0.0$**。
- **少步跳转终点误差**：1 步 LSD 误差仅 $2.29 \times 10^{-16}$，2 步 MeanFlow 误差仅 $5.55 \times 10^{-17}$。

流式吞吐账本（帧移 $80.0\ \mathrm{ms}$，单次 NFE 耗时 $3.2\ \mathrm{ms}$）：

| 求解与蒸馏方案 | 总 NFE | 单块耗时 | 帧移 RTF ($\downarrow$) | 相对 16 步 CFG 提速 |
|---|---:|---:|---:|---:|
| **16 步 OT-CFM + $2\times$ CFG** | $32$ | $102.4\ \mathrm{ms}$ | $1.280$（超实时） | $1.0\times$ |
| **2 步 MeanFlow / Shortcut（免 CFG）** | $2$ | $6.4\ \mathrm{ms}$ | $0.080$ | $16.0\times$ |
| **1 步 LSD / Latent MeanFlow** | $1$ | $3.2\ \mathrm{ms}$ | **$0.040$** | **$32.0\times$** |

**工程启示**：融合 CFG 消除与 MeanFlow / LSD 单步蒸馏可把超实时不可用的 16 步声学求解器一举压成 $\mathrm{RTF} = 0.04$、提速 $32\times$ 的实时引擎。

<a id="e12-14"></a>

#### E12-14：★ `Triage` Prefill 前闭式线性注意力剪枝

在 12 维音频编码器特征（300 校准帧、200 测试帧）与真实 LLM 跨层注意力重要度上，按式 `(12-19)` 解一次闭式岭回归（$\lambda = 0.01$），仅保留得分最高的 $35.5\%$ 帧进入 LLM Prefill（原基线音频窗口 $22.0\ \mathrm{min}$）。核算测试集拟合优度 $R^2$、保留的注意力总质量（对比神谕上界）、扩展后的有效音频窗口时长与二次 Prefill 注意力 FLOP 削减比。

**参考答案**：在测试集上解得闭式线性权重后，各项剪枝指标逼近理论极限：

- **Prefill 前预测精度**：编码器特征直接线性预测 LLM 注意力的测试集 $R^2 = 0.809$。
- **注意力质量留存**：仅留 $35.5\%$ token 便精准捕获 **$79.38\%$** 的真实注意力总质量，距事后神谕上界（$79.63\%$）仅差 $0.25$ 个百分点。
- **窗口扩展与算力削减**：有效音频时长按 $22.0 / 0.355$ 扩展至 **$61.97\ \mathrm{min}$**，同时二次方 Prefill 自注意力计算量按 $1 - 0.355^2$ 锐减 **$87.4\%$**。

**工程启示**：音频 token 在进入大语言模型之前就已可线性预判其重要度，`Triage` 免去昂贵的 Prefill 后再删减，直接成倍拓宽长音频上下文容量。

<a id="e12-15"></a>

#### E12-15：★ `AudioTETRIS` 声学几何跳变剪枝与均匀抽帧对比

构造 120 帧、8 维音频特征序列：稳态元音平台由 10 处非均匀分布的单帧辅音爆发分隔。在激进淘汰 $75.0\%$ 音频 token（仅保留 $25\%$ 即 30 帧）下，按式 `(12-20)` 对比一阶局部几何跳变信号 $g_t = \|\mathbf{h}_t - \mathbf{h}_{t-1}\|_2 + \|\mathbf{h}_{t+1} - \mathbf{h}_t\|_2$ 剪枝与均匀 4 倍抽帧的辅音爆发召回率及跳变能量留存率。

**参考答案**：稳态元音内部相邻帧差异微弱，而短暂的辅音爆发在 $g_t$ 曲线上形成尖锐脉冲；均匀抽帧按固定步长机械采样，极易跨过非周期辅音时刻：

| 75% 淘汰率下的剪枝策略 | 辅音爆发召回率 ($\uparrow$) | 跳变能量留存率 ($\uparrow$) |
|---|---:|---:|
| **`AudioTETRIS` 几何跳变剪枝** | **$100.0\%$** | **$88.09\%$** |
| **均匀 $4\times$ 步长抽帧** | $30.0\%$ | $31.62\%$ |

`AudioTETRIS` 完整保留全部 10 处关键辅音爆发（召回率超均匀抽帧 $70$ 个百分点）并锁住近九成声学信息变化量。

**工程启示**：语音信息高度集中在音素边界而非稳态元音平台，以零训练参数的相邻帧几何跳变替代均匀下采样，可在削减四分之三 token 的同时保住辅音辨识度。

<a id="e12-16"></a>

#### E12-16：★ `SPAR-K` 周期交替早退与 `AudioKV` 分层缓存压缩

按式 `(12-21)` 分别完成两项动态计算与缓存核算：

1. 32 层语音模型连续流式生成 120 帧，早退层 $L_{\mathrm{exit}} = 16$（每浅层漂移 $0.06$、衰减耦合 $0.94$、全深度刷新复位系数 $0.08$）。对比“首帧后全程早退”与“每 4 帧执行一次全深度刷新（`SPAR-K`）”的峰值声学漂移及层计算节省率；
2. 对 32 层、8 KV 头、$d_k = 128$、$S = 16384$ 的 FP16 长音频缓存，核算 `AudioKV` 分层策略（前 12 浅层保留 $25\%$、后 20 深层保留 $60\%$）的压缩后容量与节流比。

**参考答案**：

- **`SPAR-K` 周期早退**：朴素连续早退因深层 KV 长期缺位，自回归漂移累积至峰值 $0.9994$；每 4 帧全深度刷新把峰值漂移强力压低 **$5.51\times$** 至 **$0.1815$**，同时仍省下 $(3/4)\times(16/32) = 37.5\%$ 的整网层计算。
- **`AudioKV` 分层缓存**：全量 16K FP16 KV 占用 $32 \times 64 = 2048.0\ \mathrm{MiB}$。分层压缩后有效保留层数为 $12 \times 0.25 + 20 \times 0.60 = 15$ 层，总缓存降至 $15 \times 64 = 960.0\ \mathrm{MiB}$，净省 **$53.12\%$** 显存。

**工程启示**：浅层声学局部冗余高而深层语义跨度长，周期全深度校准与浅重深轻分层驱逐联用，可在不破坏长程语音连贯性的前提下同步省算力与显存。

<a id="e12-17"></a>

#### E12-17：`llama.cpp-omni` 滑窗 KV 滞回驱逐与 RoPE 后缀平移不变性

`llama.cpp-omni` 端侧运行时保留前 256 个系统提示 token，设置高水位 $4000$、低水位 $3500$ 的滑窗滞回驱逐策略。连续喂入 45 个 1 秒多模态单元（每单元 100 token：64 视觉 + 25 音频 + 11 文本控制），请追踪驱逐次数、累计丢弃 token 数、位置偏移量与终态缓存占用 $n_{\mathrm{past}}$。再在 64 维随机向量上检验查询位置 $3850$ 与键位置 $3610$ 整体左移 $-600$ 后的 RoPE 点积误差，对比漏做平移的相位空洞误差（式 `(12-23)`）。

**参考答案**：系统从 $n_{\mathrm{past}} = 256$ 起步，每单元加 $100$：

- 第 38 个单元进入时 $n_{\mathrm{past}} = 4056 > 4000$，触发第 1 次驱逐，弹出最老 6 个非系统单元（丢弃 $600$ token），回落至 $3456 \le 3500$。
- 第 44 个单元进入时 $n_{\mathrm{past}}$ 再次达 $4056 > 4000$，触发第 2 次驱逐（再弃 $600$ token），回落至 $3456$；第 45 个单元入队后终态为 $n_{\mathrm{past}} = 3556$。全程累计触发 **$2$ 次** 驱逐，共丢弃 **$1200$ token**，位置偏移量为 **$1200$**。

按式 `(12-23)` 验证 1D RoPE 相对位置不变性：对幸存后缀同步左移 $-600$ 后，旋转内积误差仅为 $4.09 \times 10^{-13}$（机器浮点精度）；若漏做平移令新查询与旧键错位 $600$ 步，点积畸变暴增至 **$2.6508$**，直接引发语无伦次。

**工程启示**：端侧无限时长实时交互依赖“滞回防抖驱逐 + 后缀 RoPE 统一左移”这对组合拳，既避免每帧频繁搬运内存，又严守相对旋转相位连续。

<a id="e12-18"></a>

#### E12-18：端侧多模块异步流水线与 3 GiB 内存上限核算

完成三项端侧全模态系统工程核算：

1. Token2Wav 25 Hz 流式滑窗由 25 步长主 token 与 3 帧前瞻 token 组成，计算总窗长与算法前瞻延迟；
2. Gemma 3n E4B 借每层嵌入卸载（PLE）把 8B 原始权重压至 4B 活跃 INT4 参数（$0.5\ \mathrm{B/param}$），叠加 $372\ \mathrm{MiB}$（十进制 $390\ \mathrm{MB}$）声学/视觉编码器与 $512\ \mathrm{MiB}$ 运行缓存，核算总活跃内存（二进制 `GiB`）是否稳居 $3.0\ \mathrm{GiB}$ 手机红线以内；
3. 设三模块单轮耗时为 LLM $240.0\ \mathrm{ms}$、TTS $140.0\ \mathrm{ms}$、Token2Wav $110.0\ \mathrm{ms}$，按式 `(12-22)` 计算串行耗时、三线程异步流水线瓶颈节拍与稳态吞吐增益。

**参考答案**：三项端侧工程核算结果如下：

- **Token2Wav 滑窗前瞻**：总滑窗 $25 + 3 = 28$ token，步长 $25$ token；在 $25\ \mathrm{Hz}$（$40\ \mathrm{ms/tok}$）下，3 帧前瞻引入的固定算法延迟为 $3 \times 40.0 = 120.0\ \mathrm{ms}$。
- **Gemma 3n E4B 活跃内存**：$(4.0\times 10^9 \times 0.5 + 3.9\times 10^8 + 512\times 2^{20}) / 2^{30} = 2.726\ \mathrm{GiB}$，安全低于 $3.0\ \mathrm{GiB}$ 手机端内存红线。
- **三线程异步流水线（式 `(12-22)`）**：串行单轮总耗时 $240.0 + 140.0 + 110.0 = 490.0\ \mathrm{ms}$；三线程重叠执行后稳态节拍由最慢瓶颈级 $\max(240.0, 140.0, 110.0) = 240.0\ \mathrm{ms}$ 决定，稳态吞吐提升 $490.0 / 240.0 = 2.042\times$。

**工程启示**：端侧全模态要做到手机流畅常驻，必须同时打通“参数按需卸载压内存”与“多线程流水线掩盖声学合成耗时”两条系统杠杆。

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
