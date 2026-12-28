# 配套习题册 · 第 6 章 · 多流自回归与统一全模态主干架构

🌐 **简体中文** ｜ [English](../exercises_en/ex06_multistream-omni-architectures.md)

> 本分册为 [第 6 章 · 多流自回归与统一全模态主干架构](../chapters/06_multistream-omni-architectures.md) 的独立配套习题册，收录本章全部 **18** 道零 GPU 练习与分层解析（`E06-01`–`E06-18`），归入《卷三：习题解析、微玩具与速查手册》，与主干正文分册编排便于对照查验。
>
> - **返回主干正文**：[第 6 章 · 多流自回归与统一全模态主干架构](../chapters/06_multistream-omni-architectures.md)
> - **一键核验填空**：`.venv/bin/python scripts/omni_lab.py check ch06`
> - **运行全章实验核**：`.venv/bin/python scripts/omni_lab.py run ch06 --list`

---

### 6.6.2 零 GPU 练习（主干 5 道必做 + 13 道进阶折叠）

全部 18 道练习的确定性纯 NumPy 实现推荐统一经 `omni_lab.py` 路由执行并开启 `--trace` 查看逐步中间结果；小注：底层直接模块路径为 `.venv/bin/python -m codes.chapters.ch04.chapter04_experiments`（核文件：`delay_pattern.py`、`rope_tmrope.py`、`attention_kv_cache.py`）：

```bash
.venv/bin/python scripts/omni_lab.py run E06-01 --trace
.venv/bin/python scripts/omni_lab.py run ch06
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --check
```

以下先列出 **5 道核心必做题**（`E06-01`、`E06-08`、`E06-11`、`E06-14`、`E06-16`），其余 13 道进阶练习收于下方折叠抽屉中。

<a id="e06-01"></a>

#### E06-01：四种多流自回归步数、注意力开销与首帧延迟对比

**先凭直觉猜**：同样处理 `8 秒`、`8 层`码本音频，把 `Flatten` 展平换成 `MusicGen` 线性延迟，注意力对数能省掉九成还是接近九成八？首帧完整发声要多等几倍时间？

**题目** `[纯手算 + 核验]`：给定 $D = 8\ \mathrm{s}$、$f_r = 12.5\ \mathrm{Hz}$（$T_a = 100$ 帧）、$Q = 8$ 码本。依据式 (6-3)、(6-5) 与 (6-10)，计算展平、并行、MusicGen 线性延迟（$\Delta_q = q-1$）与 RQ-Transformer（$\Delta_{\mathrm{ac}} = 1$）的：① 全局步数 $S$；② 因果注意力对数及线性延迟占比；③ 首帧完整延迟。

<details>
<summary>提示</summary>

单帧 $80\ \mathrm{ms}$；含对角线因果对数为 $S(S+1)/2$；线性延迟首帧需等 $(1+\Delta_Q)=8$ 帧而非 $7$ 帧。

</details>

<details>
<summary>关键一步</summary>

展平 $800$ 步；并行与 RQ 主干 $100$ 步；线性延迟 $107$ 步。

</details>

<details>
<summary>最终答案</summary>

因果注意力对数：展平 `320,400` 对，线性延迟 `5,778` 对，占比 `0.018034`（约 `1.80%`）。首帧完整延迟：展平与并行 `80.0 ms`，线性延迟 `640.0 ms`，RQ-Transformer `160.0 ms`。CLI 中 `worked_example` 对应本题。

</details>

<a id="e06-08"></a>

#### E06-08：统一词表 Softmax 配分竞争与跨模态梯度泄漏

**先凭直觉猜**：在统一词表头里，文本 logits 纹丝不动，仅仅把音频 logits 整体抬高 `+2.0`，文本交叉熵损失会小幅上涨还是直接暴涨五六倍？

**题目** `[纯手算 + 核验]`：设文本 logits `[2.5, 1.0, 0.2, -0.5]`（真值第 0 项），音频 logits `[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]`。依据式 (6-16) 对比分离并行头与统一词表头在 ① 零漂移、② 音频整体上漂 `+2.0` 下的文本损失与音频概率泄漏。

<details>
<summary>提示</summary>

音频上漂 `+2.0` 时把 $Z_A$ 乘 $e^2 \approx 7.3891$，额外损失精确等于 $-\ln(1 - P_{\mathrm{leak}}^{\mathrm{aud}})$。

</details>

<details>
<summary>关键一步</summary>

$Z_T \approx 16.728709$，分离头损失恒为 `0.317126 nats`（漂移差值 `0.0`）。

</details>

<details>
<summary>最终答案</summary>

无漂移时音频泄漏 `36.62%`（`0.366236`），统一头损失 `0.773205 nats`；音频上漂 `+2.0` 后泄漏升至 `81.02%`（`0.810245`），文本损失暴涨至 `1.979147 nats`（分离头的 `6.24×`）。CLI 中 `worked_example` 对应本题。

</details>

<a id="e06-11"></a>

#### E06-11：40 ms 物理时钟 2 秒音视频交错分块的对齐验证

**先凭直觉猜**：每 2 秒块先塞 `1,024` 个视频 token 再塞 `50` 个音频 token，按普通 1D 序号排队时，同一秒发生的画面和声音会被硬生生撕开几百格？

**题目** `[纯手算 + 核验]`：$4.0\ \mathrm{s}$ 音视频含 $25\ \mathrm{Hz}$ 音频与 $2\ \mathrm{fps}$、$16\times 16$ 视频，按 $2.0\ \mathrm{s}$ 块先视频后音频排布，TMRoPE 刻度 `40.0 ms`。依据式 (6-21) 求：① 总块数与音视频 token 数；② $t_{\mathrm{c}}=1.0\ \mathrm{s}$ 处的 TMRoPE 刻度与 1D 鸿沟；③ 全段最大 1D 鸿沟与最大 TMRoPE 错位。

<details>
<summary>提示</summary>

每 $2\ \mathrm{s}$ 块含 `1,024` 视频 token 与 `50` 音频 token；$t_{\mathrm{c}}=1.0\ \mathrm{s}$ 视频首索引 `512`，音频排在 `1024+25`。

</details>

<details>
<summary>关键一步</summary>

共 2 块、`100` 音频 token 与 `2,048` 视频 token。

</details>

<details>
<summary>最终答案</summary>

$t_{\mathrm{c}}=1.0\ \mathrm{s}$ 处刻度 $p_t=25$，1D 鸿沟 `537` token；块首峰值 1D 鸿沟 `1,024` token，TMRoPE 最大错位严格为 `0`。

</details>

<a id="e06-14"></a>

#### E06-14：★ 计算活跃参 vs 查表内存参：Qwen3-Omni MoE 与 Qwen3.8-Omni-Flash 51.2B Engram 解耦账本

**先凭直觉猜**：Qwen3.8-Omni-Flash 总存储高达 `176.2B` 参数，但每生成一个 token 真正做矩阵乘的活跃参数大约占总存储的几成（不到 `5%`，还是 `20%` 以上）？

**题目** `[纯手算 + 核验]`：依据式 (6-26) 与 §6.4.1–§6.4.2 完成三项核算：① 核算 Qwen3-Omni Thinker（48L, $d=2048, E=128$, Top-8, SwiGLU $d_{\mathrm{ff}}=768, H_q=32, H_{\mathrm{kv}}=4, d_h=128$, 非绑定词表 $V=151{,}936$）的总参、计算活跃参与 FFN 加速比；② 对比五款旗舰全模态 MoE 的主干活跃比；③ 拆解 **Qwen3.8-Omni-Flash**（`125B` 主干 / `~6.0B` 计算活跃参 + **`51.2B` 外挂 Engram 查表内存参**）的 BF16 静态显存（GiB）与“计算活跃参占总存储参比例”。

<details>
<summary>提示</summary>

SwiGLU 单专家含三矩阵（$3 d d_{\mathrm{ff}}$），非绑定词表为 $2Vd$；$1\ \mathrm{GiB}=2^{30}\ \mathrm{B}$，BF16 每参 $2\ \mathrm{B}$；Engram 按 $O(1)$ 查表取值，不参与稠密矩阵乘。

</details>

<details>
<summary>关键一步</summary>

Qwen3-Omni 单专家 `4.719 M`，总参 **`30.53 B`**、计算活跃参 **`3.35 B`**，FFN 加速比 $E/k = \mathbf{16.0\times}$。

</details>

<details>
<summary>最终答案</summary>

- **五款旗舰主干活跃比（兼容 CLI 口径）**：Qwen3-Omni Thinker `10.82%`（公式精算 `10.97%`）、Talker `10.00%`、Ming-Flash-Omni-2.0 `6.10%`、**Qwen3.8-Omni-Flash `4.80%`**（`6.0/125.0`）、LongCat-Flash-Omni `4.82%`。
- **Qwen3.8-Omni-Flash 51.2B Engram 解耦账本**：含外挂总存储参 `176.2 B`；BF16 下主干占 `232.83 GiB`、Engram 查表占 `95.37 GiB`（合计 `328.20 GiB`）；单步解码仅对 `~6.0 B` 活跃参做矩阵乘（占总存储参仅 **`3.41%`**），靠 $O(1)$ 查表在不增加计算 FLOPs 下大幅扩充知识容量。

</details>

<a id="e06-16"></a>

#### E06-16：★ Gated DeltaNet 单步擦写恒等式与 256k 混合显存削减

**先凭直觉猜**：把 48 层模型里的四分之三换成定长 Gated DeltaNet 磁力黑板，在 `256k` 超长上下文下，总显存大约能省掉多少——刚好接近 `75%`，还是会被 FP32 黑板吃掉大半？

**题目** `[手算 + 代码核验]`：依据式 (6-28)～(6-30) 核验：① $\alpha_t=0.9, \beta_t=0.7$ 下两式等价误差；② 单位键 $\mathbf{k}=[0.6,0.8,0,0]^\top$ 先写 $\mathbf{v}_{\mathrm{old}}=[2,-1,3,0.5]^\top$ 再覆写 $\mathbf{v}_{\mathrm{new}}=[-0.5,4,1,-2]^\top$（$\alpha_t=\beta_t=1$），对比加性注意力与 DeltaNet 误差；③ 48 层模型（$H_{\mathrm{kv}}=4, d_h=128$, BF16）在 256k 上下文下，3:1 混合（12 层 GQA + 36 层 FP32 线性态，$H_{\mathrm{lin}}=16, d_k=d_v=128$）显存节省率。

<details>
<summary>提示</summary>

加性线性注意力残留误差精确等于 $\|\mathbf{v}_{\mathrm{old}}\|_2$；36 层 FP32 线性态总占 `36.00 MiB ≈ 0.0352 GiB`。

</details>

<details>
<summary>关键一步</summary>

展开恒等式在机器精度下严格成立；全 48 层 GQA 在 256k 下占 `24.0000 GiB`。

</details>

<details>
<summary>最终答案</summary>

加性注意力回读误差 `3.774917`，Gated DeltaNet 回读误差为零（机器精度级）；3:1 混合合计 **`6.0352 GiB`**，节省 **`74.85%`**。

</details>

<details>
<summary>拓展练习：其余 13 道零 GPU 进阶练习（E06-02～E06-07、E06-09～E06-10、E06-12～E06-13、E06-15、E06-17～E06-18）</summary>

<a id="e06-02"></a>

#### E06-02：广义延迟偏移 $\Delta_q$ 的帧内因果验证与 Moshi 声学延迟对比

**题目** `[纯手算 + 核验]`：设 $Q = 8, f_r = 12.5\ \mathrm{Hz}$。① 依据式 (6-6) 核验 MusicGen $\Delta_q=q-1$ 与 Moshi $\boldsymbol{\Delta}=(0,\Delta_{\mathrm{ac}},\dots,\Delta_{\mathrm{ac}})$ 覆盖的帧内因果对数；② 计算 MusicGen 与 Moshi（$\Delta_{\mathrm{ac}}=1, 2$）的首帧延迟；③ 写出 $T_a=4, Q=4$ 线性延迟网格形状与零基 $s=3$（一基 $s=4$）各码本帧号。

<details>
<summary>提示</summary>

$Q=8$ 共 $\binom{8}{2}=28$ 对有序码本；零基 $s=3$ 对应一基第 4 步，由 $t=s-\Delta_q$ 得帧号。

</details>

<details>
<summary>关键一步</summary>

MusicGen 覆盖全部 28 对；Moshi 时间步仅覆盖语义层与 7 层声学层间的 7 对，余 21 对由 Depth 展开。

</details>

<details>
<summary>最终答案</summary>

首帧延迟：MusicGen `640.0 ms`，Moshi $\Delta_{\mathrm{ac}}=1$ 为 `160.0 ms`、$\Delta_{\mathrm{ac}}=2$ 为 `240.0 ms`；网格形状 `7×4`，零基 `s=3` 帧号 `(3, 2, 1, 0)`（一基 `(4, 3, 2, 1)`）。

</details>

<a id="e06-03"></a>

#### E06-03：并行条件独立假设的不可消除互信息下界

**题目** `[纯手算 + 核验]`：设 $P(0,0)=P(1,1)=0.45,\ P(0,1)=P(1,0)=0.05$。依据式 (6-4) 求：① 联合熵与精确耦合困惑度；② 并行头最小交叉熵与困惑度；③ 不可消除 KL 下界（比特）及困惑度膨胀倍率。

<details>
<summary>提示</summary>

两边缘均为 `(0.5, 0.5)`；比特数等于 nats 除以 $\ln 2 \approx 0.693147$。

</details>

<details>
<summary>关键一步</summary>

联合熵 `1.018230 nats`（`PPL=2.7683`）；并行最小交叉熵 `1.386294 nats`（`PPL=4.0000`）。

</details>

<details>
<summary>最终答案</summary>

不可消除 KL 等于互信息 `0.368064 nats`（`0.531004 bits`），困惑度膨胀 `1.4449×`。

</details>

<a id="e06-04"></a>

#### E06-04：RQ-Transformer 链式法则验证与深度独立权重膨胀

**题目** `[零 GPU 代码实验]`：① 运行微型时间–深度主干（$d_{\mathrm{temp}}=8, d_{\mathrm{dep}}=4, V_{\mathrm{txt}}=6, V_{\mathrm{aud}}=4, Q=4$，目标 `(1,0,3,2)`），验证式 (6-9) 链式分解误差；② 估算 6 层 $d=1024$（每层 $12 d^2$）Depth Transformer 共享与 8 路独立权重参数规模。

<details>
<summary>提示</summary>

独立权重将总参数与单帧搬运量同时放大 $8\times$。

</details>

<details>
<summary>关键一步</summary>

帧联合对数概率 `-6.825390`，链式分解误差严格为 `0.0`。

</details>

<details>
<summary>最终答案</summary>

单套 6 层参数 `75.50 M`；8 路独立权重膨胀至 `603.98 M`。

</details>

<a id="e06-05"></a>

#### E06-05：MiMo-Audio 块编码 $P=4$ 压缩率与二次注意力加速

**题目** `[纯手算 + 核验]`：$8.0\ \mathrm{s}$、$25\ \mathrm{Hz}$、$Q=8$ 音频输入块编码器（$P=4$，投影维 `24`，式 (6-32)）。求：① 输入速率、块帧率与单块时长；② 总块数、每块码元数与输出形状；③ 相对帧级与全展平二次注意力加速比。

<details>
<summary>提示</summary>

总帧数 `200`；二次加速比为 $P^2$ 与 $(PQ)^2$。

</details>

<details>
<summary>关键一步</summary>

输入 `200 tok/s`，聚合后降至 `6.25 Hz`（单块 `160.0 ms`）。

</details>

<details>
<summary>最终答案</summary>

共 `50` 块、每块 `32` 码元、形状 `50×24`；相对帧级加速 `16.0×`，相对全展平加速 `1,024.0×`。

</details>

<a id="e06-06"></a>

#### E06-06：GLM-4-Voice `13:26` 交错调度与 175 bps 起播缓冲

**题目** `[纯手算 + 核验]`：对 $12.5\ \mathrm{Hz}$、$V_a=16{,}384$ 单码本与 `13:26` 交错（26 文本 + 52 语音），依据式 (6-12)～(6-13) 求：① 单码比特数与码率；② 总长度；③ 第 10 个语音 token 全局步数及起播音频时长。

<details>
<summary>提示</summary>

$16{,}384=2^{14}$；首轮先吐 13 文本再吐语音。

</details>

<details>
<summary>关键一步</summary>

单码 `14 bits`，码率 `175.0 bps`，总长 `78` 步。

</details>

<details>
<summary>最终答案</summary>

第 10 个语音 token 在第 `23` 步，起播缓冲 `800.0 ms`（远小于整块 `2,080.0 ms`）。

</details>

<a id="e06-07"></a>

#### E06-07：Step-Audio `2:3` 双码本谐频对齐与总码率核算

**题目** `[纯手算 + 核验]`：依据式 (6-14) 核算语言学流（$V=1{,}024$）与语义流（$25\ \mathrm{Hz}, V=4{,}096$）的：① $50/3\ \mathrm{Hz}$ 周期与错位；② 标称 `16.7 Hz` 合并速率；③ 精确与标称总码率。

<details>
<summary>提示</summary>

$1{,}024=2^{10}$，$4{,}096=2^{12}$。

</details>

<details>
<summary>关键一步</summary>

两流块周期均为 `120.0 ms`，错位 `0.0 ms`。

</details>

<details>
<summary>最终答案</summary>

合并速率 `41.7 tok/s`；总码率精确 `466.67 bps`，标称 `467.0 bps`。

</details>

<a id="e06-09"></a>

#### E06-09：Thinker–Talker 连续隐状态桥接对比硬文本瓶颈

**题目** `[纯手算 + 核验]`：共享 $\mathbf{e}_{\mathrm{txt}}=[1.0, 0.5, -0.5, 0.2]^\top$，Thinker 隐态 $[0.8, 0.6, 0.4, 0.2]^\top$ 与 $[-0.8, -0.6, 0.4, 0.2]^\top$。按式 (6-18) 线性桥接求原始间距及 $\alpha=0,\ 0.5$ 的条件向量间距。

<details>
<summary>提示</summary>

做差消去相同文本嵌入，余 $\alpha\|\mathbf{h}_1-\mathbf{h}_2\|_2$。

</details>

<details>
<summary>关键一步</summary>

原始 Thinker 间距 `2.0`。

</details>

<details>
<summary>最终答案</summary>

$\alpha=0$ 间距塌缩为 `0.0`；$\alpha=0.5$ 保留精确间距 `1.0`。

</details>

<a id="e06-10"></a>

#### E06-10：3D TMRoPE `[16, 24, 24]` 正交性、一维退化与三维平移不变性

**题目** `[零 GPU 代码实验]`：对 $d_h=128$ 向量施加式 (6-20)～(6-22) 三维旋转，验证：① `(37,37,37)` 与 1D RoPE(37) 误差；② 范数误差；③ `(10,2,3)` 与 `(25,5,1)` 同平移 `(+15,+4,+7)` 内积误差。

<details>
<summary>提示</summary>

`[16,24,24]` 为 64 对正交 2D 旋转（128 维）。

</details>

<details>
<summary>关键一步</summary>

一维退化与范数误差严格为 `0.0`。

</details>

<details>
<summary>最终答案</summary>

同步平移后双精度内积严格保持不变（数值误差为机器精度级）。

</details>

<a id="e06-12"></a>

#### E06-12：双系统 Thinker + Talker + 流式编码器显存账本

**题目** `[纯手算 + 核验]`：单路 BF16，Thinker（48L, $H_{\mathrm{kv}}=4, d_h=128, 16\ \mathrm{tok/s}$）、Talker（24L, $H_{\mathrm{kv}}=4, d_h=128, 8\ \mathrm{tok/s}$）与 AuT（32L, $H_{\mathrm{kv}}=16, d_h=80, 8\ \mathrm{s}$ 滑窗）。依据式 (6-23) 求 `1 / 10 / 60 min` 总 KV 及 60 分钟占比。

<details>
<summary>提示</summary>

单 token 字节 $2 L H_{\mathrm{kv}} d_h b$；编码器滑窗限死 100 帧（`15.62 MiB`）。

</details>

<details>
<summary>关键一步</summary>

`1 min` 为 `128.12 MiB`；`10 min` 为 `1,140.62 MiB`。

</details>

<details>
<summary>最终答案</summary>

`60 min` 共 `6.6071 GiB`（Thinker `79.82%`、Talker `19.95%`、编码器 `0.23%`）。

</details>

<a id="e06-13"></a>

#### E06-13：★ 稀疏 Top-$k$ MoE 路由器前向与负载均衡损失界限

**题目** `[纯手算 + 核验]`：在 $E=8, k=1, N=8$ 玩具 MoE 中，依据式 (6-24)～(6-25) 验证：① 均匀路由 $\mathcal{L}_{\mathrm{aux}}$；② 单专家塌缩上界；③ 局部重归一权重和守恒误差。

<details>
<summary>提示</summary>

区分硬计数 $f_e$ 与软概率 $P_e$。

</details>

<details>
<summary>关键一步</summary>

均匀派发为 `1.0`；前 4 专家微弱胜出反例可得 `0.408`。

</details>

<details>
<summary>最终答案</summary>

单专家塌缩极限趋于 `8.0`；权重和守恒误差严格为 `0.0`。

</details>

<a id="e06-15"></a>

#### E06-15：★ Code2Wav 严格因果上采样链对比滑窗 DiT 前瞻等待

**题目** `[纯手算 + 核验]`：① 承接[第 3 章 §3.5.4](../chapters/03_neural-codecs-tokenizers.md#sec-3-5-4)，核算 Code2Wav 将 `12.5 Hz` 经 `[8,5,4,3]` 与 `[2,2]` 上采样的总倍率、采样率与起播延迟；② 对比滑窗 DiT（块长 24、后看 2 块、前看 1 块，50 Hz）感受野与首块等待。

<details>
<summary>提示</summary>

感受野为 4 块，起播等“当前 + 前看 = 2 块”。

</details>

<details>
<summary>关键一步</summary>

Code2Wav 总倍率 `1,920×`，输出 `24,000.0 Hz`，首帧 `80.0 ms` 即播。

</details>

<details>
<summary>最终答案</summary>

滑窗 DiT 感受野 4 块，首块等 `48` token（`960.0 ms`）。

</details>

<a id="e06-17"></a>

#### E06-17：★ ARIA 自适应交错对比固定 `1:2` 交错稳健性

**题目** `[纯手算 + 核验]`：在数字密集流（40 文本 / 50 语音，$R=1.25$）与慢速抒情流（20 文本 / 85 语音，$R=4.25$）下，对比式 (6-31) 的 ARIA 与固定 `1:2` 的最大超调与末尾语音长尾。

<details>
<summary>提示</summary>

ARIA 仅在 $(N_{\mathrm{sp}}+1)/N_{\mathrm{txt}}\le R_{\mathrm{global}}$ 时才发语音。

</details>

<details>
<summary>关键一步</summary>

数字流中 ARIA 超调 `0.0`，固定 `1:2` 超调 `+0.75`。

</details>

<details>
<summary>最终答案</summary>

慢速流中固定 `1:2` 句末堆积 `47` 帧长尾，ARIA 仅余 `5` 帧。

</details>

<a id="e06-18"></a>

#### E06-18：★ 多约束全模态架构选型审计

**题目** `[手算 + 系统审计]`：按式 (6-33) 用以下练习假设表为四类业务画像筛选唯一可行候选：

| 候选模型 | 显存 $V$ (GiB) | TTFA (ms) | 最长音频 $H_{\mathrm{aud}}$ (h) | 商用开源 | 语音输出 |
|---|---:|---:|---:|:---:|:---:|
| **MiniCPM-o-4.5** | $10.5$ | $320$ | $0.50$ | 是 | 是 |
| **Qwen3-Omni-30B-A3B** | $64.0$ | $234$ | $0.67$ | 是 | 是 |
| **Qwen3.5-Omni-Flash-API** | $0.0$（云端） | $235$ | $10.00$ | 否（闭源） | 是 |
| **Gemma-4-E4B** | $6.5$ | $200$ | $0.0083$ | 是 | 否 |
| **Qwen2.5-Omni-3B** | $7.5$ | $650$ | $0.50$ | 否（科研） | 是 |

约束：① 端侧笔记本（$\le 12\ \mathrm{GiB},\ \le 500\ \mathrm{ms},\ \ge 0.1\ \mathrm{h}$，商用开源+语音）；② 单卡自托管（$\le 80\ \mathrm{GiB},\ \le 250\ \mathrm{ms},\ \ge 0.5\ \mathrm{h}$，商用开源+语音）；③ 10 小时分析（允许 API，$\le 1000\ \mathrm{ms},\ \ge 10\ \mathrm{h}$，语音）；④ 端侧短指令转写（$\le 8\ \mathrm{GiB},\ \le 400\ \mathrm{ms},\ \ge 0.005\ \mathrm{h}$，商用开源+仅文本）。

<details>
<summary>提示</summary>

按许可、输出模态、显存、延迟、时长逐关过滤；`Qwen2.5-Omni-3B` 被延迟与科研许可双票否决。

</details>

<details>
<summary>关键一步</summary>

画像 1 仅 `MiniCPM-o-4.5` 通过；画像 2 仅 `Qwen3-Omni-30B-A3B` 通过。

</details>

<details>
<summary>最终答案</summary>

四画像唯一解依次为：① **MiniCPM-o-4.5**；② **Qwen3-Omni-30B-A3B**；③ **Qwen3.5-Omni-Flash-API**；④ **Gemma-4-E4B**。

</details>

</details>

---

<a id="cap-06"></a>

## 系统设计 Capstone（CAP-06）：多流全模态主干交错 vs. Thinker–Talker 选型与延迟/显存架构设计

> **回溯主章核心原理**：结合 [第 6 章 §6.1（多流自回归因子分解）](../chapters/06_multistream-omni-architectures.md#sec-6-1) 与 [§6.3（Thinker–Talker 双系统与 3D TMRoPE）](../chapters/06_multistream-omni-architectures.md#sec-6-3) 完成架构权衡与指标核算。
>
> **定位说明**：本题为独立开放式系统设计综合题（不占用 `E06-01..E06-18` 练习编号），综合考查第 6 章原生早融合 vs. 双脑解耦选型、多码本排布、3D TMRoPE 同步、稀疏 MoE 显存核算与 `3:1` Gated DeltaNet 长窗部署能力。

### 场景与硬性约束

某在线教育与智能硬件团队需同时交付两套实时音视频交互产品线（单句回复 `TTFA <= 260 ms`，支持 `2 fps` 画面 + 语音连续互动）：

- **产线 1（私有化云端 `1×A800-80GB`，`sm_80`）**：要求可商用开源权重、单卡支持 `8` 路并发 `30 分钟` 连续音视频辅导、同时保持强代码/数学推理能力（严控文本“语音税”）；
- **产线 2（端侧 `16 GiB` 内存离线设备）**：要求无网可用、可商用开源、支持实时视听理解与流式语音回复。

### 任务要求

1. **架构路线拍板与双产线设计框图**：
   - 从“梯度阻抗失配、样本效率/语音税、底层跨模态上限、模块化异构量化”四维论证两条产线为何优先选择适配器/Thinker–Talker 双脑（或何时选用早融合/分离双头），并对比 `Qwen3-Omni-30B-A3B`、`ZONOS3-Small`（61B/3.9B）与 `MiniCPM-o 4.5`（9B）的可行域（式 6-33；许可与端侧谱系参考 [`ecosystem.html#tab-license`](../site/ecosystem.html#tab-license) 与 [`HB-02 §5`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-5)）；
   - 画出云端 `1×A800-80GB` 方案的数据流、3D TMRoPE 挂钟（说明为何选 `80 ms` 发牌交错而非 `40 ms` 连续分块）、异构量化边界与 `8` 路 `30 分钟` 显存/带宽账本；
2. **两项线上故障推演（给出根因定位与量化补救）**：
   - **故障 A（A800 单卡 OOM 与 `sm_80` 量化失配）**：团队看中 `ZONOS3-Small` 仅 `3.9B` 活跃参数，尝试以 BF16 直接装入单张 `A800-80GB` 立刻 OOM；随后又强行套用 `FP8` 权重导致算子报错或性能倒退；同时在全 GQA 双系统模式下叠加 `2 fps` 视频跑满 `20 分钟` 再次显存告急。请逐条给出精确显存算账与 `sm_80` 架构级修复；
   - **故障 B（用户打断后“失忆重讲” + 多码本重影鬼音）**：Thinker 生成比 Talker 快 4 个字，用户在 `240 ms` 打断后模型继续按“已说完 5 字”续答；另一条自研多码本实验线在 `Q=8, 12.5 Hz` 下采用线性延迟 $\Delta_q=q-1$，首帧慢至 `640 ms` 且索引写偏 `1` 帧后高频拖出双影。请给出结构化修复方案。

<details><summary>100 分系统设计自评量表（Rubric）与参考要点</summary>

```text
[云端 1×A800-80GB (sm_80) 双脑架构]
  麦克风(16kHz) ─▶ [AuT 12.5Hz (BF16)] ──┐
  摄像头(2 fps) ─▶ [ViT 视觉前端 (BF16)] ─┼─▶ [80 ms 交错 3D TMRoPE]
                                                       │
                                                       ▼
                                      [Thinker (W4A16/W8A16 Marlin)]
                                                       │ (detach 梯度隔离 + 离散词/底层旁路)
                                                       ▼
                       [Talker (BF16) + 5L MTP + Code2Wav (234 ms)]
                                                       │
                                                       ▼
                       [扬声器已播时钟截断位回写]

[端侧 16 GiB 离线方案]
  MiniCPM-o 4.5 (Apache-2.0, 9B, 4-bit 权重 ~6.5 GiB + 双脑 KV ~4-5 GiB <= 12 GiB 运行态)
```

| 评分维度 | 分值 | 满分判定标准 |
|---|---:|---|
| **1. 原生早融合 vs. 双脑解耦论证与双产线选型** | `25` | 完整覆盖 §6.0 四维原理，说明双脑 `detach()` 隔离保护数学/代码零语音税且支持异构量化；按式 (6-33) 精准落盘云端（`Qwen3-Omni-30B-A3B` 或 Marlin 量化 `ZONOS3-Small`）与端侧（`MiniCPM-o 4.5`，避开科研许可模型与无原生音频的 Llama 4 / Gemma 4 26B）。 |
| **2. TMRoPE 挂钟与多流延迟预算** | `20` | 准确算出 `80 ms` 交错 TMRoPE（`[24,20,20]`）相比 `40 ms` 连续分块（`2.18 s` 绕回）将时间波长延展至 `>47 min` 且与 `12.5 Hz` AuT 1:1 锁相；对比 `5L MTP + Code2Wav`（`234 ms`）与滑窗 DiT（`~1,040 ms`）。 |
| **3. 故障 A 推演（A800 显存账本与长窗 KV 破墙）** | `25` | 精确算出 `ZONOS3-Small` `61B` BF16 裸重约 `113.6 GiB` 爆 `80 GiB` 卡（不能只看 `3.9B` 活跃参）；指出 `A800 sm_80` 无原生 FP8 硬件支持，必须按架构分流改用 **`W4A16`（`~31 GiB`）或 `W8A16`（`~57 GiB`）Marlin** 量化（前端/Talker 保 BF16）；针对 2 fps 视频 9× 速率膨胀，给出 `3:1` Gated DeltaNet 省 `75%` KV 显存（或滑窗/上下文压缩）方案。 |
| **4. 故障 B 推演（异步打断回写与多码本排布）** | `20` | 指出 Thinker 超前队列导致双脑状态割裂，必须将客户端实际已播截断位回写大脑上下文；指出 $Q=8$ 线性延迟首帧 `(1+7)×80 = 640 ms` 越界，应改为 RQ-Transformer（`160 ms`）或 5L MTP 同帧串行补齐，并在 `s - \Delta_q` 处加单元反延迟索引校验消除 `80 ms` 跨带重影。 |
| **5. 高并发运维与边界意识** | `10` | 计入高并发批次 $B$ 下 MoE 专家并集激活逼近全量搬运的带宽瓶颈（$1-(1-k/E)^B$），以及闭源 API 停服/数据不出域时的开源回退预案。 |

</details>

---

> **本章如果只记住 3 件事 & 下一章阅读导航**
>
> 1. **早融合 vs. 双脑解耦与语音税隔离**：单一共享词表易引发文本与高频音频梯度争夺并拖累代码和数学推理；Thinker–Talker 双脑经 `detach()` 截断反向梯度，既守住纯文本推理零语音税，又允许主干与发声头分档异构量化，但打断时须按客户端实播时钟回写大脑上下文。
> 2. **多码本排布决定首包延迟，3D TMRoPE 锁定物理时钟**：线性延迟在 $Q=8$ 码本下会把首帧拖到 `640 ms`，改用 RQ-Transformer 或 `5L` MTP 同帧串行补齐可将首包压回 `160–234 ms`；交错 `80 ms` TMRoPE 既与 `12.5 Hz` 音频帧 `1:1` 锁相，又把时间波长延展至 `47` 分钟以上。
> 3. **显存看总参、长窗靠混合线性注意力、量化按架构分流**：MoE 显存由总参数而非活跃参数决定，高并发下专家并集激活会逼近全量带宽；`3:1` Gated DeltaNet 可直接削减 `75%` 长视频 KV 显存，选型须结合算力架构分流（`sm_80` 用 `BF16` 或 Marlin `W4A16/W8A16`，勿盲启原生 FP8）。
>
> **下一章阅读导航**：到这里，统一全模态主干的多流调度、挂钟对齐与长窗显存账已全部闭环。把声音送进统一大脑只是起点，接下来进入 **[第 7 章：通用音频理解、副语言情感、音频推理与可解释性](../chapters/07_audio-understanding-reasoning.md)**，直面三大感知暗坑——全局池化抹杀事件先后顺序、文字先验劫持反讽判断，以及无锚定长思维链越想越偏的逆缩放陷阱。

---
