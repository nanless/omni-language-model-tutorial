# 第 5 章 · 音频神经网络基石与现代连续声学编码器主干

🌐 **简体中文** ｜ [English](../chapters_en/05_neural-bridge-continuous-encoders.md)

> **阅读耗时预估**：零基础精读约 **60～75 分钟**；熟悉文本 Transformer 与 Whisper 的工程师按下方差分通道速读约 **22 分钟**。
>
> **LLM 工程师快速差分通道（Skip-to-Delta）**：如果你已熟练掌握标准神经网络算子与解码器主干，可快速浏览 §5.1.2 中的音频专属归一化陷阱与 §5.2.3 的四步 `rel_shift` 矩阵移位证明，直接切入下半部五大现代连续声学编码器：① **Conv2D 降采样与全频时间切块 `FFTP`**（§5.3：精确输出长度递推、因果前瞻跳变与 30 秒补零浪费账）；② **`Conformer` 与 `Cache-Aware Streaming FastConformer`**（§5.4：Macaron 双半步三明治、末层 `LayerNorm` 必要性与 Att-Cache / Conv-Cache 双环形缓存 `1.33e-15` 训推等价）；③ **`E-Branchformer` 与 `Zipformer`**（§5.5：并行 `cgMLP` 梯度流优势、六栈 U-Net 多分辨率、一次 $QK^\top$ 三用 NLA、`BiasNorm`、`SwooshR/L` 与 `ScaledAdam`）；④ **原生变长编码器前沿 `Moonshine` 与 `AuT`**（§5.6：1D RoPE 短句 `5×` 提速与 FlashAttention `cu_seqlens` 动态分块免掩码执行）；⑤ **出口速率预算与 Pre-RMSNorm 残差模长校准**（§5.7：残差主导与反向梯度倒数律）。
>
> **前置与动手入口**：本章承接[第 2 章](02_audio-io-physics-classical-features.md)的对数梅尔特征与[第 3 章](03_front-end-enhancement-aec.md)、[第 4 章](04_front-end-kws-vad-eou.md)的前端门控输出。核心零 GPU 教学内核为 [`codes/kernels/g08_cache_aware_chunk_attn.py`](../codes/kernels/g08_cache_aware_chunk_attn.py)，建议配合交互实验室 [Sim-01（感受野与位置编码标签页）](../assets/readme/lab/sim01_math_sampling_stft_rope.html?tab=rf) 与 [Sim-02（梅尔与因果卷积）](../assets/readme/lab/sim02_frontend_mel_rf.html) 实时核验步幅、前瞻与帧率压缩。后文专题分工清晰：离散神经音频编解码器与量化详见第 6～7 章，自监督语音表征学习详见第 8 章，语音识别解码算法（CTC、RNN-T、TDT 与 CIF）详见第 10 章，全模态多流主干、跨模态投影适配器与三维位置编码详见第 18～19 章。

经过前端降噪、回声消除与端点门控后，进入编码器的是一条速率为 `100 Hz`、每帧 `10 ms`、频带宽度为 `80` 或 `128` 维的连续对数梅尔特征序列。对一段 `10 s` 语音而言，它包含 `1,000` 帧；对一场 `10 min` 会议而言，它高达 `60,000` 帧。如果把 `100 Hz` 特征直接送入多层自注意力主干，不仅二次注意力矩阵与键值缓存瞬间超出显存上限，相邻帧之间高度冗余的元音稳态也会稀释全局上下文建模效率。

为了消除从经典声学特征迈向现代音频深度主干的认知断层，本章采用“上下两半部”递进结构。上半部（§5.1～§5.2）面向零基础与信号处理背景读者，逐算子夯实音频神经网络的六大基石——数值稳定 Softmax、五大归一化沿轴差异、深度可分离与因果空洞卷积、门控激活、SDPA/MHSA/GQA 注意力家族，以及 RoPE 与 Transformer-XL `RelPosMHSA` 四步 `rel_shift` 完整证明。下半部（§5.3～§5.7）逐层拆解五大现代连续声学编码器主干与出口速率校准，给出精确张量形状流、流式缓存契约、训练正则配置与失效边界。

### 本章核心符号速查

| 符号 | 含义与工程角色 | 典型取值 / 单位 |
|---|---|---|
| $T_{\mathrm{temp}}, m$ | Softmax 温度系数与逐行最大值防溢出平移量 | $T_{\mathrm{temp}} > 0$，默认 `1.0` |
| $B, C, F, T, D$ | 批次样本数、通道数、梅尔频带数、时间帧数与隐态维度 | `(B, C, F, T)` 或 `(B, T, D)` |
| $k, s, d, p_L, p_R$ | 卷积核宽、步长、扩张率、左填充与右填充 | 严格因果时 $p_L = d(k-1), p_R = 0$ |
| $n_h, n_q, n_{\mathrm{kv}}, d_k$ | 注意力总头数、查询头数、键值头数与单头维度 | $g = n_q / n_{\mathrm{kv}}$，典型 $d_k = 64, 128$ |
| $L_{\mathrm{left}}, L_{\mathrm{chunk}}, L_{\mathrm{right}}$ | 流式左侧缓存帧数、当前主块帧数与单层右看帧数 | 严格分块流式常设 $L_{\mathrm{right}} = 0$ |
| $S_L, R_L, P_L, L_{\mathrm{la}}$ | $L$ 层卷积累积步长、感受野、累积左填充与未来前瞻步数 | 帧，严格因果时 $L_{\mathrm{la}} \equiv 0$ |
| $R_{\mathrm{wav}}, S_{\mathrm{wav}}, T_{\mathrm{front}}$ | 折合原始波形视野、总步移采样点数与前端算法等待下界 | 采样点 / `ms` |
| $\mathbf{A}, \mathbf{b}, \gamma$ | Zipformer 共享注意力权重矩阵、BiasNorm 偏置与对数缩放 | $\mathbf{b} \in \mathbb{R}^{D}$，$\gamma \in \mathbb{R}$ |
| $W, N_W, f_r$ | AuT 动态块对角窗长、单块帧数与编码器输出帧率 | $W \in [1\ \mathrm{s}, 8\ \mathrm{s}]$，$f_r \in \{12.5, 6.25\}\ \mathrm{Hz}$ |
| $\sigma_{\mathrm{txt}}, \mathbf{h}^{(l)}$ | 目标语言模型文本嵌入均方根尺度与第 $l$ 层残差主干向量 | $\sigma_{\mathrm{txt}} \approx 0.02\text{-}0.08$ |

---

<a name="sec-5-1"></a>

## 5.1 零基础音频神经网络基石：归一化、卷积家族与门控激活

现代连续声学编码器虽然名目繁多，但拆到最底层全部由四类基础张量算子拼装而成：概率归一化与数值稳定化、沿特定张量轴执行的特征归一化、兼顾局部时频纹理与因果边界的卷积算子，以及面向声学门控的平滑非线性激活。本节为每一类算子给出物理直觉、`2×3` 极小数值手算、精确张量轴序与音频专属失效陷阱。

<a name="sec-5-1-1"></a>

### 5.1.1 数值稳定 Softmax、Log-Sum-Exp 与温度缩放

在自注意力打分与帧级分类头中，神经网络输出一组实数打分向量 $\mathbf{z} = [z_1, \dots, z_K] \in \mathbb{R}^{K}$，需要将其转化为非负且和为 `1` 的概率分布。指数映射 $\exp(z_j)$ 看似简单，但在半精度浮点数下极易触发数值上溢：在 `FP16` 中最大有限数仅 `65,504`，只要单个打分超过 $\ln(65504) \approx 11.09$，$\exp(z_j)$ 就会立刻溢出为 `inf`，进而让比值变成 `NaN` 并污染整条反向梯度。

工程上的标准解法是**平移不变性技巧**：在取指数之前，先把整行减去该行最大值 $m = \max_j (z_j / T_{\mathrm{temp}})$，保证所有指数的输入都不大于 `0`（结果稳落在 `(0, 1]` 区间内），同时借温度参数 $T_{\mathrm{temp}} > 0$ 控制概率分布的尖锐程度。对应地，对数归一化常数（Log-Sum-Exp）也须采用相同的减去最大值形式：

$$
p_j = \operatorname{Softmax}\!\left(\frac{\mathbf{z}}{T_{\mathrm{temp}}}\right)_j
= \frac{\exp\!\left(z_j / T_{\mathrm{temp}} - m\right)}{\sum_{r=1}^{K} \exp\!\left(z_r / T_{\mathrm{temp}} - m\right)},
\qquad
\operatorname{LSE}\!\left(\frac{\mathbf{z}}{T_{\mathrm{temp}}}\right)
= m + \ln\!\sum_{r=1}^{K} \exp\!\left(\frac{z_r}{T_{\mathrm{temp}}} - m\right),
\qquad
m = \max_{1 \le r \le K} \frac{z_r}{T_{\mathrm{temp}}}
\tag{5-1}
$$

> **符号速译**：$\mathbf{z} \in \mathbb{R}^{K}$ 为单帧或单行原始打分（logits）；$T_{\mathrm{temp}} > 0$ 为温度系数，$T_{\mathrm{temp}} < 1$ 使分布更尖锐、聚焦最高分项，$T_{\mathrm{temp}} > 1$ 使分布更平滑；$m$ 为缩放后的逐行最大值，分子分母同乘 $e^{-m}$ 精确抵消，数学结果分毫不差却彻底根除指数上溢。

**极小 `2×3` 数值手算与温度对比**：考察形状为 `(T=2, K=3)` 的两帧打分矩阵，第 0 帧为常规尺度 `[2.0, 1.0, 0.0]`，第 1 帧为偏移了 `100` 的大数值 `[100.0, 102.0, 99.0]`。在 `FP16` 下直接算 `exp(102.0)` 瞬间溢出；按式 `(5-1)` 先减各行最大值 $m_0 = 2.0, m_1 = 102.0$，第 1 帧平移为 `[-2.0, 0.0, -3.0]`，手算三档温度结果如下：

| 工况（`2×3` 输入打分） | 第 0 帧 `[2, 1, 0]` 概率分布 | 第 1 帧 `[100, 102, 99]` 概率分布 | 两行 `LSE` 数值 |
|---|---|---|---|
| $T_{\mathrm{temp}} = 1.0$（标准） | `[0.6652, 0.2447, 0.0900]` | `[0.1142, 0.8438, 0.0420]` | `[2.4076, 102.1698]` |
| $T_{\mathrm{temp}} = 0.5$（降温尖锐） | `[0.8668, 0.1173, 0.0159]` | `[0.0179, 0.9796, 0.0024]` | `[4.1429, 204.0206]` |
| $T_{\mathrm{temp}} = 2.0$（升温平滑） | `[0.5065, 0.3072, 0.1863]` | `[0.2312, 0.6285, 0.1402]` | `[1.6803, 51.4644]` |

**张量轴序与音频专属陷阱**：在声学注意力打分张量 `(B, n_h, L_q, L_k)` 上，Softmax 严格沿最后一个键轴 `axis=-1`（长度 $L_k$）执行。音频变长批处理与因果流式场景中存在两处高频陷阱：其一，无效补零帧或未来帧必须在**减最大值之前**填入 $-\infty$（不能在 Softmax 之后乘 `0`），否则无效帧会参与分母求和并拉低有效帧权重；其二，若某条音频短到某查询行全部被掩码填为 $-\infty$，则 $m = -\infty$ 且 $(-\infty) - (-\infty)$ 产生 `NaN`，工程实现须对全掩码行显式清零保护。

![图 5-SVG-0 从打分向量到数值稳定 Softmax 归一化与分布缩放示意](../figures/svg/svg_ch00_softmax_kl.svg)

*图 5-SVG-0 展示实数打分经减去行最大值与温度缩放进入数值稳定 Softmax 概率 simplex 的几何映射过程，直觉揭示半精度防上溢的平移不变原理。*

<a name="sec-5-1-2"></a>

### 5.1.2 五大归一化沿轴彻底对比：BN、LN、GN、IN 与 RMSNorm

深层音频网络叠至几十层时，微小的权重变化会在层间不断放大或衰减激活值，导致梯度爆炸或消失。归一化层通过沿指定张量轴重标定激活统计量，将每层输入拉回稳定数值区间。对于一般标准化族（`BN`、`LN`、`GN`、`IN`），均可写成同一套均值-方差中心化框架，而现代大语言模型与轻量编码器广泛使用的 **RMSNorm**（Zhang & Sennrich, NeurIPS 2019）则省去了减均值步骤，仅除以均方根：

$$
\operatorname{Norm}(\mathbf{x})
= \boldsymbol{\gamma} \odot \frac{\mathbf{x} - \mu_{\mathcal{S}}}{\sqrt{\sigma_{\mathcal{S}}^{2} + \varepsilon}} + \boldsymbol{\beta},
\qquad
\mu_{\mathcal{S}} = \frac{1}{\lvert \mathcal{S} \rvert}\sum_{u \in \mathcal{S}} x_u,
\qquad
\sigma_{\mathcal{S}}^{2} = \frac{1}{\lvert \mathcal{S} \rvert}\sum_{u \in \mathcal{S}} (x_u - \mu_{\mathcal{S}})^{2}
\tag{5-2}
$$

$$
\operatorname{RMSNorm}(\mathbf{x})
= \boldsymbol{\gamma} \odot \frac{\mathbf{x}}{\sqrt{\frac{1}{D}\sum_{d=1}^{D} x_d^{2} + \varepsilon}}
\tag{5-3}
$$

> **符号速译**：$\mathcal{S}$ 表示计算均值 $\mu_{\mathcal{S}}$ 与方差 $\sigma_{\mathcal{S}}^{2}$ 的归约索引集合，不同归一化方法的全部区别仅在于集合 $\mathcal{S}$ 跨越哪几个张量轴；$\boldsymbol{\gamma}, \boldsymbol{\beta}$ 为可学习的逐通道仿射缩放与偏置参数；$\varepsilon > 0$（常取 `1e-5` 或 `1e-6`）用于防止分母除零；式 `(5-3)` 的 `RMSNorm` 沿特征维 $D$ 仅算平方均值的平方根，无需中心化均值，在大规模矩阵并行中省去一次全规约通信。

真正决定音频编码器流式成败的，是把式 `(5-2)` 与 `(5-3)` 落实到四维频谱张量 `(B, C, F, T)` 与三维序列张量 `(B, T, D)` 上时，统计量究竟沿哪几个轴求取：

| 归一化方法 | 4D 频谱 `(B, C, F, T)` 归约轴 | 3D 序列 `(B, T, D)` 归约轴 | 是否依赖批次大小与未来帧 | 音频工程适用性与核心代价 |
|---|---|---|---|---|
| **BatchNorm（BN）**（Ioffe & Szegedy, ICML 2015） | `(B, F, T)`，保留 `C` | `(B, T)`，保留 `D` | **强依赖**（跨样本且跨整段时间 $T$） | 离线长句收敛快，但**小批次与流式短块下运行统计量剧烈漂移** |
| **LayerNorm（LN）**（Ba et al., 2016） | `(C, F, T)`，保留 `B` | **`(D,)`**，逐帧独立 | 3D 序列下**严格零依赖** | 逐帧可流式、训练推理完全等价；但会**抹平静音与强元音的绝对能量差** |
| **GroupNorm（GN）**（Wu & He, ECCV 2018） | `(C/G, F, T)` | `(D/G,)`（逐帧分组） | 逐帧分组时**零批依赖** | 替代流式 Conformer 卷积块中 BN 的稳健之选，兼顾通道分组尺度 |
| **InstanceNorm（IN）**（Ulyanov et al., 2016） | `(F, T)`，保留 `(B, C)` | `(T,)`，保留 `(B, D)` | 依赖整段时长 $T$（非因果） | 类似离线话语级均值方差归一（CMVN），常用于风格剥离但破坏因果流式 |
| **RMSNorm** | — | **`(D,)`**，逐帧独立 | **严格零依赖** | 比 LN 少一次减均值规约，是现代 Transformer 主干标配；仍会抹平绝对模长 |

**极小 `2×3` 数值手算直观对照**：设三维序列切片（固定单帧或两样本三通道）矩阵 $\mathbf{X} = \begin{bmatrix} 1 & 2 & 3 \\ 3 & 6 & 9 \end{bmatrix}$（第 1 行能量恰好是第 0 行的 `3` 倍，模拟“轻声帧 vs 响亮元音帧”），取 $\boldsymbol{\gamma}=\mathbf{1}, \boldsymbol{\beta}=\mathbf{0}$ 且忽略 $\varepsilon$：

- **BatchNorm（沿列、跨样本求均值方差）**：三列均值分别为 `[2, 4, 6]`、标准差分别为 `[1, 2, 3]`，输出为 $\begin{bmatrix} -1 & -1 & -1 \\ +1 & +1 & +1 \end{bmatrix}$。可见 BN 强行把两行推向对称相反符号，一旦推理时批次只剩 `1` 条短语音块，它只能退回训练期整句均值，造成严重分布失配。
- **LayerNorm（沿行、逐帧跨通道求均值方差）**：第 0 行均值 `2`、标准差 $\sqrt{2/3} \approx 0.8165$；第 1 行均值 `6`、标准差 $3\sqrt{2/3} \approx 2.4495$；归一化后**两行输出完全相同**，均为 `[-1.2247, 0.0000, +1.2247]`。
- **RMSNorm（沿行、逐帧除以均方根）**：第 0 行 $\mathrm{RMS} = \sqrt{14/3} \approx 2.1602$，第 1 行 $\mathrm{RMS} = 3\sqrt{14/3} \approx 6.4807$；归一化后**两行输出同样完全一致**，均为 `[0.4629, 0.9258, 1.3887]`。

**两条音频专属陷阱**：第一，**流式短块 BN 漂移**——离线训练时 BN 按整句 `10 s` 统计均值方差（包含大量静音补零与多词平均分布），而在线流式推理每次只送进 `160 ms`～`320 ms` 语音块，局部能量分布与全局运行统计量相差甚远，因此流式 Conformer / FastConformer 必须将卷积模块里的 `BN` 替换为逐帧独立的 `LN` 或逐帧 `GN`。第二，**绝对响度线索抹除**——上面 `2×3` 手算清楚暴露了 `LN` 与 `RMSNorm` 的几何盲区：只要方向相同，轻声甚至微弱底噪与响亮元音会被归一化成一模一样的向量！这一几何缺陷正是 §5.5.2 中 Zipformer 提出 `BiasNorm` 的直接物理动因。

<a name="sec-5-1-3"></a>

### 5.1.3 卷积算子全家桶：标准 Conv2D、深度可分离卷积与因果空洞卷积

卷积算子通过平移共享的局部滤波器提取声谱中的短时斜率、共振峰走势与爆破瞬态。在现代音频编码器中，三类卷积各司其职：入口使用 **Conv2D** 或 **深度可分离卷积（DWConv + PWConv）** 压降帧率与计算量，主干局部支路与波形编码器使用 **严格因果一维卷积与因果空洞卷积** 在零未来偷看的前提下扩张感受野。

标准二维卷积在每个空间位置同时跨输入通道 $C_{\mathrm{in}}$ 与空间核 $k \times k$ 聚合信息，计算密度高但参数冗余大。**深度可分离卷积**（Howard et al., 2017）把这一过程拆成两步：先由 **深度卷积（DWConv）** 对每个输入通道独立做 $k \times k$ 空间滤波（组数 $G = C_{\mathrm{in}}$），再由 **点卷积（PWConv，$1 \times 1$）** 跨通道线性融合。在输出空间尺寸为 $H' \times W'$ 时，两者参数量与乘加计算量（MACs）之比严格一致：

$$
\mathrm{Params}_{\mathrm{std}} = C_{\mathrm{in}} C_{\mathrm{out}} k^{2},
\qquad
\mathrm{Params}_{\mathrm{dw+pw}} = C_{\mathrm{in}} k^{2} + C_{\mathrm{in}} C_{\mathrm{out}},
\qquad
\frac{\mathrm{MACs}_{\mathrm{dw+pw}}}{\mathrm{MACs}_{\mathrm{std}}} = \frac{1}{C_{\mathrm{out}}} + \frac{1}{k^{2}}
\tag{5-4}
$$

> **符号速译与算术验算**：$C_{\mathrm{in}}, C_{\mathrm{out}}$ 为输入与输出通道数，$k$ 为方形卷积核边长（省略偏置项）。代入 FastConformer 典型下采样通道配置 $C_{\mathrm{in}} = C_{\mathrm{out}} = 256, k = 3$：标准 Conv2D 需 $256 \times 256 \times 9 = \mathbf{589{,}824}$ 参数，而深度可分离卷积仅需 $256 \times 9 + 256 \times 256 = \mathbf{67{,}840}$ 参数，参数量与乘加计算量同步削减 **`8.69×`**（比值 $1/256 + 1/9 = 0.1150$）。

在实时流式语音处理中，普通对称填充的一维卷积会向右读取未来帧，破坏因果约束。**一维因果空洞卷积（Causal Dilated Conv1D）**（van den Oord et al., 2016）通过扩张率 $d \ge 1$ 在核元素之间插入 $d - 1$ 个间隔零，并**仅在序列左侧补 $p_L = d(k - 1)$ 个零、右侧严格补 $p_R = 0$ 个零**，即可在零未来泄漏的前提下以指数级速度扩展时间视野：

$$
y[t] = \sum_{r=0}^{k-1} w[r]\, x_{\mathrm{pad}}\!\left[t + p_L - d(k - 1 - r)\right]
= \sum_{r=0}^{k-1} w[r]\, x\!\left[t - d(k - 1 - r)\right],
\qquad
p_L = d(k - 1),\quad p_R = 0
\tag{5-5}
$$

> **符号速译与精确偏移证明**：$x[t]$ 为第 $t$ 帧输入（规定 $t < 0$ 时 $x[t] = 0$），$x_{\mathrm{pad}}$ 为在 $x$ 左侧拼接 $p_L$ 个零后的张量（满足 $x_{\mathrm{pad}}[u + p_L] = x[u]$）。核索引 $r$ 取遍 $\{0, 1, \dots, k-1\}$ 时，下标偏移量 $-d(k - 1 - r)$ 取遍 $\{-d(k-1), \dots, -d, 0\}$，所有被读取的输入位置均满足 $t - d(k - 1 - r) \le t$，严格不涉及任何 $t' > t$ 的未来时刻。若堆叠 $L$ 层核宽同为 $k$、扩张率按 $d_l = 2^{l-1}$ 递增的因果空洞卷积，总感受野为 $R_L = 1 + (k - 1)\sum_{l=1}^{L} 2^{l-1} = 1 + (k - 1)(2^{L} - 1)$。

**极小 `2×3` 因果偏移手算**：取核宽 $k = 3$、扩张率 $d = 2$、权重 $w = [0.5, 1.0, 2.0]$，左侧补零 $p_L = 2 \times (3 - 1) = 4$、右侧补零 $p_R = 0$。对两条长度为 `3` 的输入序列（构成 `2×3` 矩阵）第 0 条 `[1, 2, 3]`、第 1 条 `[2, 0, 4]` 补零后分别成为 `[0, 0, 0, 0, 1, 2, 3]` 与 `[0, 0, 0, 0, 2, 0, 4]`。计算输出时刻 $t = 2$：读取原始索引 $\{t-4, t-2, t\} = \{-2, 0, 2\}$（越界负索引取零），第 0 条输出 $0.5 \times 0 + 1.0 \times 1 + 2.0 \times 3 = 7.0$，第 1 条输出 $0.5 \times 0 + 1.0 \times 2 + 2.0 \times 4 = 10.0$；即使把未来帧 $t=3$ 篡改为 $10^6$，输出 `7.0` 与 `10.0` 依然丝毫不变。

![图145 3 层空洞 1D 卷积感受野对比：对称 Same 填充未来泄漏与严格因果左填充](../figures/fig145_concept_conv1d_causal_padding.png)

*图 145 直观对照 3 层空洞一维卷积在对称填充（右支越界读取未来时刻）与严格因果左填充（仅向过去展开指数级感受野）下的时间依赖树差异。*

<a name="sec-5-1-4"></a>

### 5.1.4 门控激活函数：GLU、SwiGLU、SiLU 与 GELU

早期卷积网络惯用 $\operatorname{ReLU}(x) = \max(0, x)$，但它在负半轴导数恒零易产生“死神经元”，且单支路硬截断难以表达声学时频掩码那种按上下文动态放行的乘性门控。现代语音编码器普遍改用平滑非单调激活 **SiLU / Swish** 与 **GELU**，以及双支路乘性门控 **GLU** 与 **SwiGLU**（原出处见章末延伸阅读）：

$$
\begin{aligned}
\operatorname{SiLU}(x) &= x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}, \\
\operatorname{GLU}(\mathbf{x}; \mathbf{W}_a, \mathbf{W}_b) &= (\mathbf{x}\mathbf{W}_a) \odot \sigma(\mathbf{x}\mathbf{W}_b), \\
\operatorname{SwiGLU}(\mathbf{x}; \mathbf{W}_a, \mathbf{W}_b) &= (\mathbf{x}\mathbf{W}_a) \odot \operatorname{SiLU}(\mathbf{x}\mathbf{W}_b)
\end{aligned}
\tag{5-6}
$$

> **符号速译**：$\sigma(z) = (1 + e^{-z})^{-1} \in (0, 1)$ 为 Sigmoid 门控函数；$\odot$ 为逐元素哈达玛乘积；$\mathbf{W}_a, \mathbf{W}_b$ 将输入隐状态分别投影为主内容支路 $\mathbf{a} = \mathbf{x}\mathbf{W}_a$ 与门控阀门支路 $\mathbf{b} = \mathbf{x}\mathbf{W}_b$。在 Conformer 卷积模块中常用 `GLU`（通道先扩倍至 `2D` 再平分为 $\mathbf{a}, \mathbf{b}$），在现代大语言模型与变长音频 Transformer 前馈层中常用 `SwiGLU`（将隐藏宽设为 $\frac{8}{3}D$ 以保持与传统 `4D` 两矩阵 FFN 等参数量）。

**极小 `2×3` 门控手算对比**：设主内容支路 $\mathbf{A} = \begin{bmatrix} 1.0 & -1.0 & 2.0 \\ 0.5 & 2.0 & -2.0 \end{bmatrix}$、门控支路 $\mathbf{B} = \begin{bmatrix} 0.0 & 2.0 & -2.0 \\ 1.0 & 0.0 & 1.0 \end{bmatrix}$。逐元素套用式 `(5-6)`（其中 $\sigma(0)=0.5000, \sigma(1)=0.7311, \sigma(2)=0.8808, \sigma(-2)=0.1192$）：

- **`GLU` 输出**：$\begin{bmatrix} 0.5000 & -0.8808 & 0.2384 \\ 0.3655 & 1.0000 & -1.4621 \end{bmatrix}$。观察第 0 行第 2 列：主支内容高达 `2.0`（如稳态空调背景噪），门控支给出 `-2.0`（$\sigma = 0.1192$），乘法阀门瞬间将其衰减至 `0.2384`；而负值内容 `-1.0` 在高门控 `2.0` 下仍可平滑保留负符号与完整梯度。
- **`SwiGLU` 输出**：$\begin{bmatrix} 0.0000 & -1.7616 & -0.4768 \\ 0.3655 & 0.0000 & -1.4621 \end{bmatrix}$。相比 `GLU` 把门控压在 `(0, 1)`，SwiGLU 在大正则区域允许门控无界线性放大（如 `b=2` 时 $\operatorname{SiLU}(2)=1.7616$），表达动态范围更宽。

**音频物理直觉**：语音频谱中同时混杂高能量元音共振峰、微弱高频清擦音与平稳背景底噪。ReLU 只能按绝对阈值“硬砍负值”，而 GLU / SwiGLU 相当于在特征空间内置了一套可微的自适应时频掩码器——内容支保留带符号的声学幅相信息，门控支依据局部上下文将噪声通道软关断、将瞬态爆破通道迅速放行，因此在语音模型里显著优于普通 ReLU。

---

<a name="sec-5-2"></a>

## 5.2 注意力家族零跳步推导与位置编码双壁

卷积擅长捕捉局部几十毫秒的共振峰轨迹，却受限于有限核宽，难以直接关联相隔数秒的同音词上下文或句首说话人音色。自注意力机制通过在序列所有帧之间建立动态内容寻址，彻底打通了长距离声学语义建模。本节从最基础的缩放点积出发，一步不跳地推导出多头注意力、分组查询注意力、流式 KV 缓存步进，以及音频编码器最核心的两大位置编码——**1D RoPE** 与 **Transformer-XL `RelPosMHSA` 四步 `rel_shift`**。

<a name="sec-5-2-1"></a>

### 5.2.1 缩放点积注意力（SDPA）与 $\sqrt{d_k}$ 方差证明

把每个时间帧的声学特征想象成图书馆里的卡片：当前正在处理的帧发出一条“查询向量” $\mathbf{q}_i$（例如“前文有没有和这个模糊音节呼应的词？”），序列中所有帧各自挂出“键向量” $\mathbf{k}_j$（目录标签）与“值向量” $\mathbf{v}_j$（携带的实际声学内容）。**缩放点积注意力（SDPA）**（Vaswani et al., NeurIPS 2017）用查询与键的内积衡量匹配度，经 $\sqrt{d_k}$ 缩放与 Softmax 归一化后，对所有值向量做加权聚合：

$$
\operatorname{SDPA}(\mathbf{Q}, \mathbf{K}, \mathbf{V})
= \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^{\top} + \mathbf{M}}{\sqrt{d_k}}\right)\mathbf{V},
\qquad
\mathbf{Q} \in \mathbb{R}^{L_q \times d_k},\;
\mathbf{K} \in \mathbb{R}^{L_k \times d_k},\;
\mathbf{V} \in \mathbb{R}^{L_k \times d_v}
\tag{5-7}
$$

> **符号速译**：$L_q, L_k$ 分别为查询序列与键/值序列长度；$d_k, d_v$ 为单头键维与值维（通常取 $d_k = d_v$）；$\mathbf{M} \in \{0, -\infty\}^{L_q \times L_k}$ 为可选加性掩码矩阵（允许关注处填 `0`，屏蔽未来帧或补零帧处填 $-\infty$）。

**为什么必须除以 $\sqrt{d_k}$？（零跳步方差证明）**：假设初始化阶段查询向量 $\mathbf{q}$ 与键向量 $\mathbf{k}$ 的各个分量相互独立，均值为 `0`、方差为 `1`。写出它们的点积 $s = \sum_{m=1}^{d_k} q_m k_m$，逐项求均值与方差：

- 均值：$\mathbb{E}[s] = \sum_{m=1}^{d_k} \mathbb{E}[q_m]\,\mathbb{E}[k_m] = 0$；
- 单项方差：$\operatorname{Var}(q_m k_m) = \mathbb{E}[q_m^{2} k_m^{2}] - (\mathbb{E}[q_m k_m])^{2} = \mathbb{E}[q_m^{2}]\,\mathbb{E}[k_m^{2}] - 0 = 1 \times 1 = 1$；
- 求和方差（独立项方差直接相加）：$\operatorname{Var}(s) = \sum_{m=1}^{d_k} \operatorname{Var}(q_m k_m) = d_k$。

当单头维度 $d_k = 64$ 或 `128` 时，未缩放点积的标准差高达 `8` 或 `11.3`，导致 Softmax 输入动辄跨越 `±25`，概率分布瞬间坍缩为接近 one-hot 的极尖脉冲，反向传播中 Softmax 雅可比矩阵元素 $p_i(\delta_{ij} - p_j) \to 0$，梯度彻底消失。除以 $\sqrt{d_k}$ 后，有 $\operatorname{Var}(s / \sqrt{d_k}) = d_k / (\sqrt{d_k})^{2} = 1$，无论头维取多少，打分尺度永远锚定在单位方差。

**极小 `2×3` 注意力手算**（取 $L_q = 2, L_k = 3, d_k = 4, d_v = 2$，缩放因子 $\sqrt{d_k} = 2$）：设

$$
\mathbf{Q} = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \end{bmatrix},\quad
\mathbf{K} = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 1 & 0 & 0 \end{bmatrix},\quad
\mathbf{V} = \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 2 & 2 \end{bmatrix}
$$

式中 $\mathbf{Q}$ 含两帧查询、$\mathbf{K}$ 与 $\mathbf{V}$ 含三帧键/值。第一步算缩放打分矩阵 $\mathbf{S} = \mathbf{Q}\mathbf{K}^{\top} / 2 = \begin{bmatrix} 1.0 & 0.0 & 0.5 \\ 0.0 & 1.0 & 0.5 \end{bmatrix}$；第二步逐行套用式 `(5-1)` 稳定 Softmax 得注意力权重 $\mathbf{W} = \begin{bmatrix} 0.5065 & 0.1863 & 0.3072 \\ 0.1863 & 0.5065 & 0.3072 \end{bmatrix}$；第三步加权聚合值矩阵得输出 $\mathbf{O} = \mathbf{W}\mathbf{V} = \begin{bmatrix} 1.1209 & 0.9870 \\ 0.8007 & 1.6274 \end{bmatrix}$。第 0 帧查询更匹配第 0 个键，输出偏向值向量 `[1, 0]` 与 `[2, 2]` 的混合；第 1 帧查询更匹配第 1 个键，输出显著向第二维拉升。

<a name="sec-5-2-2"></a>

### 5.2.2 多头自注意力（MHSA）、分组查询注意力（GQA）与流式 KV 缓存步进

单头注意力在每个位置只产出一组权重，无法同时追踪“相邻辅音协同发音”与“远距韵律语调”。**多头自注意力（MHSA）** 将 $D$ 维特征切分为 $n_h$ 个独立子空间（单头维 $d_k = D / n_h$），并行计算后拼接投影。在长语音与大语言模型推理中，如果所有查询头各自保存一份独立的键/值缓存，显存带宽很快成为瓶颈。**分组查询注意力（GQA）**（Ainslie et al., EMNLP 2023）保留 $n_q$ 个查询头，但仅设置 $n_{\mathrm{kv}}$ 组键/值头（每 $g = n_q / n_{\mathrm{kv}}$ 个查询头共享同一组键与值）：

$$
\begin{aligned}
\operatorname{GQA}(\mathbf{X}) &= \operatorname{Concat}\!\left(\mathbf{O}^{(1)}, \dots, \mathbf{O}^{(n_q)}\right)\mathbf{W}_O, \\
\mathbf{O}^{(h)} &= \operatorname{SDPA}\!\left(\mathbf{X}\mathbf{W}_Q^{(h)},\; \mathbf{X}\mathbf{W}_K^{(r(h))},\; \mathbf{X}\mathbf{W}_V^{(r(h))}\right),
\qquad
r(h) = \left\lceil \frac{h}{g} \right\rceil,\quad g = \frac{n_q}{n_{\mathrm{kv}}}
\end{aligned}
\tag{5-8}
$$

> **符号速译**：$n_q$ 为查询头数，$n_{\mathrm{kv}}$ 为键值头数（整除 $n_q$），$g = n_q / n_{\mathrm{kv}}$ 为每组共享同一份 KV 的查询头倍率；当 $n_{\mathrm{kv}} = n_q$（$g = 1$）时退化为经典 **MHSA**，当 $n_{\mathrm{kv}} = 1$（$g = n_q$）时退化为多查询注意力（MQA）。音频编码器主干（如 Conformer / AuT）通常保留 $n_{\mathrm{kv}} = n_q$ 以保全细粒度声学分辨力，而下游大规模语言主干广泛采用 $g = 4$ 或 $g = 8$ 的 GQA。

精确写出 $N_{\mathrm{lyr}}$ 层、序列长 $L$、元素字节数为 $b_a$（`BF16/FP16` 取 `2` 字节）时的总键值缓存显存与相对经典 MHA 的压缩倍率：

$$
\mathrm{KV}_{\mathrm{mem}} = 2 \cdot N_{\mathrm{lyr}} \cdot B \cdot L \cdot n_{\mathrm{kv}} \cdot d_k \cdot b_a,
\qquad
\frac{\mathrm{KV}_{\mathrm{MHA}}}{\mathrm{KV}_{\mathrm{GQA}}} = \frac{n_q}{n_{\mathrm{kv}}} = g
\tag{5-9}
$$

> **符号速译与显存实算**：因子 `2` 代表键 $\mathbf{K}$ 与值 $\mathbf{V}$ 两份张量。以典型 32 层、单头维 $d_k = 128$、$n_q = 32$、BF16（$b_a = 2$）、单样本 $B = 1$ 为例：经典 MHA（$n_{\mathrm{kv}} = 32$）每步占 `512 KiB`，`10 min` 的 `12.5 Hz` 音频（`7,500` 帧）需 **`3,750.0 MiB`**（`3.66 GiB`）；换用 $n_{\mathrm{kv}} = 8$（$g = 4$）的 GQA 后，每步直降至 **`128 KiB`**，整段显存锐减 `4×` 至 **`937.5 MiB`**。

**流式因果掩码与 KV-Cache 增量步进表**：在严格因果自注意力中，位置 $t$ 只能看见 $0 \dots t$。如果每来一帧新语音就从头重算整段 $[0 \dots t]$ 的键和值，总计算量将达到 $O(T^3)$；把历史步算好的键和值缓存下来，每步只需为新帧算一次投影并追加到缓存尾部，单步计算降至 $O(t)$、总计算降回 $O(T^2)$：

| 流式步 $t$ | 新到查询 `q_t` 形状 | 拼接后 `K_cache / V_cache` 形状 | 本步打分矩阵形状 | 允许关注的键索引范围 | 本步乘加对比（相对重算全句） |
|---:|---|---|---|---|---|
| `t = 0` | `(B, n_q, 1, d_k)` | `(B, n_kv, 1, d_k)` | `(B, n_q, 1, 1)` | `{0}` | `1×` |
| `t = 1` | `(B, n_q, 1, d_k)` | `(B, n_kv, 2, d_k)` | `(B, n_q, 1, 2)` | `{0, 1}` | 省去重算第 `0` 帧投影与注意力 |
| `t = 2` | `(B, n_q, 1, d_k)` | `(B, n_kv, 3, d_k)` | `(B, n_q, 1, 3)` | `{0, 1, 2}` | 缓存增量追加，单步线性于 $t+1$ |
| `t = 3` | `(B, n_q, 1, d_k)` | `(B, n_kv, 4, d_k)` | `(B, n_q, 1, 4)` | `{0, 1, 2, 3}` | 历史 `0..2` 零重算，仅新算第 `3` 帧 |

![图90 因果自注意力掩码、分组查询注意力（GQA）与增量 KV Cache 复用机制](../figures/fig90_concept_causal_gqa.png)

*图 90 将因果下三角掩码、GQA 多查询头共享键值头分组与逐帧追加的增量 KV-Cache 合并呈现，直观展示流式推理为何只需缓存历史键/值即可避免 $O(T^3)$ 重复计算。*

<a name="sec-5-2-3"></a>

### 5.2.3 位置编码双壁：1D RoPE 与 Transformer-XL `RelPosMHSA` 四步 `rel_shift` 完整证明

纯自注意力是一个“集合算子”——把一段语音的所有时间帧完全打乱顺序，SDPA 算出的集合输出竟然只是对应重排，模型根本分不清“先说开灯再说关灯”还是“先说关灯再说开灯”。现代连续声学编码器主要采用两大相对位置编码体系：变长音频编码器（如 Moonshine）与大语言模型采用的 **1D RoPE**，以及 Conformer / FastConformer / E-Branchformer / Zipformer 统治级采用的 **Transformer-XL `RelPosMHSA`**。

**第一壁 · 1D 旋转位置编码（RoPE）复平面内积证明**（Su et al., 2021）：RoPE 把 $d_k$ 维向量两两配对视为 $d_k / 2$ 个二维平面（等价于复数 $z_r = x_{2r} + \mathrm{j}\,x_{2r+1}$），为每对维度分配指数递减的角频率 $\theta_r = \theta_{\mathrm{base}}^{-2r / d_k}$（常取 $\theta_{\mathrm{base}} = 10{,}000$）。对位于时间步 $m$ 的查询向量与位于时间步 $n$ 的键向量，分别在每个二维子平面内逆时针旋转角度 $m\theta_r$ 与 $n\theta_r$：

$$
\mathbf{R}_{\Theta, m}^{(r)} =
\begin{bmatrix}
\cos(m\theta_r) & -\sin(m\theta_r) \\
\sin(m\theta_r) & \cos(m\theta_r)
\end{bmatrix},
\qquad
\left(\mathbf{R}_{\Theta, m}\mathbf{q}\right)^{\top}\!\left(\mathbf{R}_{\Theta, n}\mathbf{k}\right)
= \mathbf{q}^{\top}\mathbf{R}_{\Theta, m}^{\top}\mathbf{R}_{\Theta, n}\mathbf{k}
= \mathbf{q}^{\top}\mathbf{R}_{\Theta, n - m}\mathbf{k}
= \operatorname{Re}\!\left[\sum_{r=0}^{d_k/2-1} q_r k_r^{*}\, e^{\mathrm{j}(m - n)\theta_r}\right]
\tag{5-10}
$$

> **符号速译与二维复平面手算**：正交旋转矩阵满足转置等于逆旋转 $\mathbf{R}_{\Theta, m}^{\top} = \mathbf{R}_{\Theta, -m}$，且两次旋转角度直接相加 $\mathbf{R}_{\Theta, -m}\mathbf{R}_{\Theta, n} = \mathbf{R}_{\Theta, n - m}$；在复平面表示中，$q_r e^{\mathrm{j} m \theta_r}$ 与 $k_r e^{\mathrm{j} n \theta_r}$ 的埃尔米特内积实部严格只依赖**相对时间差 $(m - n)$**，而完全不依赖绝对帧号。取极小手算例：$\mathbf{q} = [1, 0]^{\top}, \mathbf{k} = [0, 1]^{\top}, \theta_0 = \pi / 4$，位于 $m = 3, n = 1$（相对位移 $m - n = 2$）。旋转后 $\tilde{\mathbf{q}}_3 = [\cos(3\pi/4), \sin(3\pi/4)]^{\top} = [-0.7071, 0.7071]^{\top}$，$\tilde{\mathbf{k}}_1 = [-\sin(\pi/4), \cos(\pi/4)]^{\top} = [-0.7071, 0.7071]^{\top}$，点积为 $(-0.7071)^2 + (0.7071)^2 = \mathbf{1.0000}$；直接把 $\mathbf{q}$ 旋转 $(m-n)\theta_0 = \pi/2$ 得 $[0, 1]^{\top}$ 再与 $\mathbf{k} = [0, 1]^{\top}$ 做点积，结果同为 **`1.0000`**！由于不依赖固定长度位置查表，RoPE 天生支持任意变长语音序列。

![图 5-SVG-RoPE 1D RoPE 二维钟表指针刚性旋转与相对夹角守恒示意](../figures/svg/svg_ch00_rope_clock.svg)

*图 5-SVG-RoPE 把不同维度的角频率 $\theta_r$ 直观类比为快、中、慢多根钟表指针：查询与键同时旋转各自时刻角度后，两根指针的夹角仅取决于相对时间差 $(m - n)$。*

**第二壁 · Transformer-XL `RelPosMHSA` 与四步 `rel_shift` 矩阵移位完全证明**（Dai et al., ACL 2019；精确对齐随仓内核 [`codes/kernels/g08_cache_aware_chunk_attn.py`](../codes/kernels/g08_cache_aware_chunk_attn.py)）：不同于 RoPE 乘法旋转，Conformer 家族在注意力打分中显式拆出四项——内容-内容（A）、内容-位置（B）、全局内容偏置（C）与全局位置偏置（D），将相对位置正弦编码矩阵 $\mathbf{R} = \mathbf{P}_{\mathrm{rel}}\mathbf{W}_P \in \mathbb{R}^{(2L_k - 1) \times d_k}$ 线性加进打分（其中第 $p$ 行编码相对距离 $d = (L_k - 1) - p$，从 $+(L_k - 1)$ 降序排到 $-(L_k - 1)$）：

$$
\mathbf{S}_{r, c}
= \frac{1}{\sqrt{d_k}}\Bigl[
\underbrace{(\mathbf{Q}_r + \mathbf{u})\mathbf{K}_c^{\top}}_{\mathbf{AC}_{r, c}}
+ \underbrace{(\mathbf{Q}_r + \mathbf{v})\mathbf{R}_{p(r, c)}^{\top}}_{\mathbf{BD}_{r, c}}
\Bigr],
\qquad
p(r, c) = (L_k - 1 - L_{\mathrm{hist}}) - r + c \iff d(r, c) = r - c + L_{\mathrm{hist}}
\tag{5-11}
$$

> **符号速译**：$\mathbf{u}, \mathbf{v} \in \mathbb{R}^{n_h \times d_k}$ 为每头共享的可学习全局内容与位置偏置；$r \in \{0, \dots, L_q - 1\}$ 为当前查询帧号，$c \in \{0, \dots, L_k - 1\}$ 为键帧号；$L_{\mathrm{hist}}$ 为流式推理时拼在当前块左侧的历史缓存帧数（离线整句前向时 $L_{\mathrm{hist}} = 0$，此时相对距离退化为 $d = r - c$）。

如果按定义对每对 $(r, c)$ 单独索引 $\mathbf{R}_{p(r, c)}$ 再做向量点积，复杂度会飙升至 $O(L_q L_k d_k)$ 且显存要物化三维张量。`RelPosMHSA` 的精妙之处在于**先做一次常规矩阵乘** $\mathbf{B}^{\mathrm{raw}} = (\mathbf{Q} + \mathbf{v})\mathbf{R}^{\top} \in \mathbb{R}^{L_q \times (2L_k - 1)}$（开销仅 $O(L_q L_k d_k)$ 的单次 GEMM），再执行纯视图/切片操作 **`rel_shift`**，以仅 $O(L_q L_k)$ 的零乘法代价精准对齐每个 $(r, c)$ 所需的相对距离项 $\mathbf{BD}_{r, c}$！

下面严格对照 `g08_cache_aware_chunk_attn.py` 中的 `rel_shift()`，以 $T = L_q = L_k = 3$（$L_{\mathrm{hist}} = 0$、位置表长 $2L_k - 1 = 5$，列索引 $p = 0, 1, 2, 3, 4$ 依次对应距离 $+2, +1, 0, -1, -2$）为例，把每行元素记作 $b_r(d) = (\mathbf{Q}_r + \mathbf{v})\mathbf{R}_{d}^{\top}$，手算**四步 `pad → reshape → slice → slice`** 全过程：

1. **原始矩阵 $\mathbf{B}^{\mathrm{raw}}$（形状 `3×5`）**：每一行都按降序距离 `[+2, +1, 0, -1, -2]` 排列，尚未按查询行号 $r$ 对齐：

$$
\mathbf{B}^{\mathrm{raw}} =
\begin{bmatrix}
b_0(+2) & b_0(+1) & b_0(0) & b_0(-1) & b_0(-2) \\
b_1(+2) & b_1(+1) & b_1(0) & b_1(-1) & b_1(-2) \\
b_2(+2) & b_2(+1) & b_2(0) & b_2(-1) & b_2(-2)
\end{bmatrix}_{3 \times 5}
$$

式中记号 $b_r(d)$ 表示第 $r$ 个查询帧与相对距离 $d$ 的位置向量点积。

2. **第 1 步 `pad`（最左侧补 1 列零 → 形状 `3×6`）**：在最后一维左侧拼接一列零，使每行宽度从 $2L_k - 1 = 5$ 增至 $2L_k = 6$：

$$
\mathbf{B}_{\mathrm{pad}} =
\begin{bmatrix}
0 & b_0(+2) & b_0(+1) & b_0(0) & b_0(-1) & b_0(-2) \\
0 & b_1(+2) & b_1(+1) & b_1(0) & b_1(-1) & b_1(-2) \\
0 & b_2(+2) & b_2(+1) & b_2(0) & b_2(-1) & b_2(-2)
\end{bmatrix}_{3 \times 6}
$$

其中最左新增的零列为下一步跨行错位提供恰好 `1` 格步进。

3. **第 2 步 `reshape`（重塑为 `(2L_k, L_q) = (6, 3)`）**：按行优先展平后再每 `3` 个元素折成一行，每向下走一大行就会天然产生 `1` 格错位：

$$
\mathbf{B}_{\mathrm{res}} =
\begin{bmatrix}
0 & b_0(+2) & b_0(+1) \\
b_0(0) & b_0(-1) & b_0(-2) \\
0 & b_1(+2) & b_1(+1) \\
b_1(0) & b_1(-1) & b_1(-2) \\
0 & b_2(+2) & b_2(+1) \\
b_2(0) & b_2(-1) & b_2(-2)
\end{bmatrix}_{6 \times 3}
$$

式中行宽变为 $L_q = 3$，原本排在行首的零元素落到偶数行第 `0` 列。

4. **第 3 步 `slice`（删去第 0 行得 `5×3`，再重塑回 `3×5`）**：去掉首行 `[0, b_0(+2), b_0(+1)]` 相当于将整个线性缓冲向左平推 $L_q = 3$ 格，重塑回 `(3, 5)` 后，第 $r$ 行恰好比上一行整体右移了 `1` 格：

$$
\mathbf{B}_{\mathrm{shift}} =
\begin{bmatrix}
b_0(0) & b_0(-1) & b_0(-2) & 0 & b_1(+2) \\
b_1(+1) & b_1(0) & b_1(-1) & b_1(-2) & 0 \\
b_2(+2) & b_2(+1) & b_2(0) & b_2(-1) & b_2(-2)
\end{bmatrix}_{3 \times 5}
$$

其中第 `0` 列已自然对齐为第 `0` 个键对应的距离 `[0, +1, +2]`。

5. **第 4 步 `slice`（按起始偏移 `shift_start = L_k - L_q - L_hist` 截取 $L_k = 3$ 列 → 形状 `3×3`）**：此处 `shift_start = 3 - 3 - 0 = 0`，截取列区间 `[0 : 3]`，得到精准的相对偏置矩阵：

$$
\mathbf{BD} =
\begin{bmatrix}
b_0(0) & b_0(-1) & b_0(-2) \\
b_1(+1) & b_1(0) & b_1(-1) \\
b_2(+2) & b_2(+1) & b_2(0)
\end{bmatrix}_{3 \times 3}
$$

式中第 $r$ 行第 $c$ 列对应的相对距离恰好是 $r - c$（主对角全为 `0`，下三角为正距离 `+1, +2` 指向历史帧，上三角为负距离 `-1, -2` 指向未来帧）！

<details data-pdf-mode="open-compact">
<summary>一般尺寸与流式缓存偏移 `L_hist` 索引闭合证明（对齐 `g08`）</summary>

设一般输入 $\mathbf{B}^{\mathrm{raw}}$ 形状为 $(L_q, 2L_k - 1)$。第 1 步左补 1 列零后行宽为 $2L_k$，原元素 $(r, p)$ 的展平下标为 $r(2L_k) + p + 1$。第 2～3 步重塑为 $(2L_k, L_q)$ 并删去第 0 行（共 $L_q$ 个元素），等价于把展平下标统一前移 $L_q$；再重塑回 $(L_q, 2L_k - 1)$ 后，新矩阵位置 $(r, u)$ 读取的正是补零矩阵中的展平下标 $r(2L_k - 1) + u + L_q = r(2L_k) + (L_q - r + u)$。由此确定其源自原第 $r$ 行、列号 $p = (L_q - 1) - r + u$。

第 4 步取列切片 $u = \mathrm{shift\_start} + c$，代入 $\mathrm{shift\_start} = L_k - L_q - L_{\mathrm{hist}}$，得 $p = (L_k - 1 - L_{\mathrm{hist}}) - r + c$，对应相对距离 $d = (L_k - 1) - p = r - c + L_{\mathrm{hist}}$。例如流式推理中当前块 $L_q = 2$、左侧历史缓存 $L_{\mathrm{hist}} = 2$、总键长 $L_k = 4$（位置表长 `7` 覆盖 `+3..-3`），此时 `shift_start = 4 - 2 - 2 = 0`，切出 `2×4` 矩阵两行距离依次为 `[+2, +1, 0, -1]` 与 `[+3, +2, +1, 0]`，与离线整句截取的对应子块完全等价。

</details>

**音频流式最隐蔽工程陷阱**：许多开发者把离线 Conformer 改成流式时，照搬了 `shift_start = L_k - L_q` 却漏减动态增长的历史缓存长度 $L_{\mathrm{hist}}$。结果每来一个新块，模型都误把 `320 ms` 前的历史帧当成当前帧的右侧邻帧，在 `g08_cache_aware_chunk_attn.py` 实测中，这一行之差会让流式与离线的最大绝对误差从 **`1.33 × 10⁻¹⁵`** 瞬间恶化 15 个数量级至 **`1.2104`**！

---

<a name="sec-5-3"></a>

## 5.3 Conv2D 降采样前端、全频时间切块与固定窗算力账本

夯实了底层算子与位置编码之后，正式进入下半部——逐层剖析现代连续声学编码器主干。所有连续编码器的第一道关卡都是入口降采样茎（Subsampling Stem）：如何把 `100 Hz` 梅尔频谱高效压到 `25 Hz`、`12.5 Hz` 乃至 `6.25 Hz`，同时守住因果边界、避免补零浪费？

<a name="sec-5-3-1"></a>

### 5.3.1 Conv2D 降采样精确输出长度递推、因果前瞻跳变与波形视野账本

朴素把相邻 8 帧硬平均成 1 帧会直接抹平持续仅 `20～40 ms` 的清爆破音与辅音起止。现代编码器普遍在入口堆叠 2～4 层二维步幅卷积，将时间轴与频率轴同步折叠进高维通道轴。单层一维或二维卷积沿时间轴（或频率轴）的精确输出长度递推方程为：

![图 5-3：多级卷积感受野与步长演化曲线及七大主流音频前端对比](../figures/fig03_ch00_conv_rf_scaling.png)

*图 5-3 量化对比了七大主流音频前端的多级步幅下采样与感受野演化规律：严格因果卷积的历史视野宽度不等于流式等待延迟，真正决定单帧最小攒帧周期的是总步幅乘积。*

$$
T_{l} = \left\lfloor \frac{T_{l-1} + p_L + p_R - k}{s} \right\rfloor + 1,
\qquad
T_{l}\big|_{k=3,\,s=2} =
\begin{cases}
\left\lfloor \dfrac{T_{l-1} - 1}{2} \right\rfloor, & p_L = p_R = 0, \\[8pt]
\left\lfloor \dfrac{T_{l-1} + 1}{2} \right\rfloor, & p_L = p_R = 1
\end{cases}
\tag{5-12}
$$

> **符号速译与 `4× / 8×` 精确维数核对**：$T_{l-1}, T_l$ 为第 $l$ 层卷积前后的序列长度。以典型 `10 s` 语音（`100 Hz`, $T_0 = 1{,}000$ 帧, $F_0 = 80$ 梅尔带）为例：
>
> - **`4×` 降采样（原版 Conformer，2 层无填充 `Conv2D(k=3, s=2, p=0)`）**：时间轴按 $\lfloor (T-1)/2 \rfloor$ 递推：$1000 \to 499 \to \mathbf{249}$ 帧（约 `25 Hz`）；频率轴 $80 \to 39 \to \mathbf{19}$ 维；若通道 $C = 256$，展平后 `(B, 249, 256 × 19 = 4864)` 再经线性层投至 `D = 512`。
> - **`8×` 降采样（FastConformer，3 层居中填充 `DW-Conv2D(k=3, s=2, p=1, C=256)`）**：时间轴按 $\lfloor (T+1)/2 \rfloor$ 递推：$1000 \to 500 \to 250 \to \mathbf{125}$ 帧（精确 **`12.5 Hz`**）；频率轴 $80 \to 40 \to 20 \to \mathbf{10}$ 维；张量 `(B, 256, 125, 10)` 转置展平为 `(B, 125, 2560)` 后经 `Linear(2560, 512)` 进入主干。
> - **`16×` 降采样（Qwen3.5-Omni AuT，4 层 `Conv2D(k=3, s=2, p=1)`）**：时间轴 $1000 \to 500 \to 250 \to 125 \to \mathbf{63}$ 帧（精确 **`6.25 Hz`**），步数比 `8×` 再砍一半。

紧接着必须算清另一笔最易踩雷的硬账——**填充模式引发的前瞻跳变**。将多层累积步长记为 $S_l = \prod_{j=1}^l s_j$（$S_0 = 1$）、感受野递推记为 $R_l = R_{l-1} + (k_l - 1)d_l S_{l-1}$（$R_0 = 1$）、折合到输入网格的累积左填充记为 $P_l = P_{l-1} + p_{l,L} S_{l-1}$（$P_0 = 0$），则第 $L$ 层输出帧 $t$ 所依赖的原始梅尔输入闭区间与未来前瞻步数 $L_{\mathrm{la}}$ 为：

$$
n(t) \in \left[S_L t - P_L,\; S_L t - P_L + R_L - 1\right],
\qquad
L_{\mathrm{la}} = \max\!\left(0,\; R_L - 1 - P_L\right)
\tag{5-13}
$$

> **符号速译与 3 层前瞻跳变反例**：$L_{\mathrm{la}}$ 为超出名义当前时刻 $S_L t$ 的未来偷看帧数。考察 3 层 `(k=3, s=2, d=1)` 下采样茎（累积步长 $S_3 = 8$，感受野 $R_3 = 1 + 2(1+2+4) = 15$ 帧）：严格因果左填 `2` 右填 `0` 时，$P_3 = 2(1+2+4) = 14$，未来前瞻恒为 **`0` 帧（`0 ms`）**；若习惯性写成对称居中 `padding=1`，累积左填充跌至 $P_3 = 7$，输出帧在零报错的情况下瞬间向右偷看了未来 **`7` 帧（`70 ms`）**！同理，2 层 `(k=3, s=2)` 的 `Voxtral Realtime`（`arXiv:2602.11298`）若误设居中填充，前瞻也会从 `0 ms` 跳变至 `20 ms`。

<details data-pdf-mode="open-compact">
<summary>推导证明：式 (5-13) 多层步幅卷积精确输入闭区间的数学归纳法</summary>

基例 $l = 0$ 时 $S_0 = 1, R_0 = 1, P_0 = 0$，输入闭区间 $[t, t]$ 成立。设第 $l-1$ 层输出位置 $u$ 对应原始输入区间 $[S_{l-1}u - P_{l-1},\; S_{l-1}u - P_{l-1} + R_{l-1} - 1]$。第 $l$ 层输出位置 $v$ 读取的第 $l-1$ 层范围为 $[s_l v - p_{l,L},\; s_l v - p_{l,L} + (k_l - 1)d_l]$，代入上下端点整理得到：

$$
\begin{aligned}
n_{\min}^{(l)}(v) &= S_{l-1}\bigl(s_l v - p_{l,L}\bigr) - P_{l-1} = S_l v - P_l, \\
n_{\max}^{(l)}(v) &= n_{\min}^{(l)}(v) + S_{l-1}(k_l - 1)d_l + R_{l-1} - 1 = S_l v - P_l + R_l - 1
\end{aligned}
$$

式中将右端点 $n_{\max}^{(L)}(t)$ 减去名义对齐位置 $S_L t$，由此推出未来偷看步数 $L_{\mathrm{la}} = \max(0,\; R_L - 1 - P_L)$。

</details>

将梅尔时间轴感受野 $R_{\mathrm{mel}} = R_L^{(t)}$ 折合回原始 `16 kHz` 波形采样点时，不可直接乘以帧移 $H$ 而漏算首帧宽度：第 0 帧本身占满整整一个 STFT 窗长 $N_{\mathrm{win}}$，此后每向右多跨 1 帧仅新探出一个帧移 $H$：

$$
R_{\mathrm{wav}} = N_{\mathrm{win}} + \left(R_{\mathrm{mel}} - 1\right) H,
\qquad
S_{\mathrm{wav}} = S_L^{(t)} H,
\qquad
T_{\mathrm{front}} = \frac{1000\, S_{\mathrm{wav}}}{f_s} + T_{\mathrm{la,conv}} + T_{\mathrm{la,attn}}
\tag{5-14}
$$

> **符号速译**：$N_{\mathrm{win}}, H, f_s$ 为 STFT 窗长、帧移与采样率（`16 kHz` 标配 `400, 160, 16000`）；$R_{\mathrm{wav}}, S_{\mathrm{wav}}$ 为折合原始波形视野与总步移点数（漏算首帧会少计 $N_{\mathrm{win}} - H = 240$ 点即 `15 ms`）；$T_{\mathrm{front}}$ 为前端稳态算法等待下界（`ms`）。

| 标杆连续前端（`16 kHz`, $N_{\mathrm{win}}=400, H=160$） | 时间步长 $S_L^{(t)}$ | 梅尔视野 $R_{\mathrm{mel}}$ | 折合波形视野 $R_{\mathrm{wav}}$ | 输出帧率 / 步移 | 因果与流式定位 |
|---|---:|---:|---:|---|---|
| **Whisper 编码器**（2 层居中 Conv1D） | `2` | `5` 帧 | `1,040` 点（`65 ms`） | `50.0 Hz` / `20 ms` | 非流式，30 s 硬补零双向 |
| **SenseVoice LFR (7/6)**（零参拼帧，`arXiv:2407.04051`） | `6` | `7` 帧 | `1,360` 点（`85 ms`） | `16.67 Hz` / `60 ms` | 非流式，560 维直入 SAN-M |
| **Conformer**（2 层标准 Conv2D） | `4` | `7` 帧 | `1,360` 点（`85 ms`） | `25.0 Hz` / `40 ms` | 离线为主，需改造方能流式 |
| **FastConformer / Parakeet**（3 层 DW-Conv2D） | `8` | `15` 帧 | `2,640` 点（`165 ms`） | `12.5 Hz` / `80 ms` | 支持 Cache-Aware 因果流式 |
| **Qwen3-Omni AuT v1**（3 层 `Conv2D(3×3,s=2)`） | `8` | `15` 帧 | `2,640` 点（`165 ms`） | `12.5 Hz` / `80 ms` | 动态窗流式与离线统一 |
| **Qwen3.5-Omni AuT v3**（4 层 `Conv2D(3×3,s=2)`） | `16` | `31` 帧 | `5,200` 点（`325 ms`） | **`6.25 Hz`** / `160 ms` | 长视听上下文步数再减半 |
| **Voxtral Realtime**（2 层因果 Stem + 出口 `r=4` 堆叠） | `2` → `8` | `5` 帧（堆叠后 `11` 帧） | `1,040` 点 / `65 ms`（堆叠后 `125 ms`） | `12.5 Hz` / `80 ms` | 严格因果，卷积与滑窗皆 `0 ms` 前瞻 |

![图10 五类典型音频卷积前端的累积帧步长、纯卷积感受野与帧间重叠因子对比](../figures/fig10_ch02_ssl_stride_rf_compare.png)

*图 10 左栏对比累积步长 $\Delta t$ 与纯卷积感受野 $R$，右栏给出局部重叠倍率 $R / \Delta t$：步长同为 `20 ms` 时，叠加 STFT 窗宽后的 Whisper 波形视野比原始波形 7 层 CNN 宽 `2.6×`；AuT 与 8× 降采样骨架靠 `1.25×～2.1×` 局部重叠保护辅音边界不断裂。*

![图95 从原始波形到 LLM token 流的张量形状与速率压缩链](../figures/fig95_concept_waveform_to_llm_chain.png)

*图 95 以 `10 s`、`16 kHz` 语音追踪六级张量压缩链：原始 `160,000` 个采样点经 STFT、对数梅尔、`50 Hz` 编码器与下采样压至 `125` 步（`12.5 Hz`），总步数缩减 `1,280×` 并将自注意力配对开销压低六个数量级。*

<a name="sec-5-3-2"></a>

### 5.3.2 Whisper 30 秒补零黑洞与全频时间切块（FFTP）对照

**Whisper**（`arXiv:2212.04356`）为追求批处理极简性，强制将任意长短的输入语音截断或补零至恰好 **`30 s`**（`3,000` 帧 `100 Hz` 梅尔谱），经 2 层 Conv1D 变成固定长度 $T_{\mathrm{pad}} = 1{,}500$ 帧后配固定绝对位置编码送入双向编码器。对于真实语音助手中平均仅 **`2 s`**（有效帧 $T_{\mathrm{eff}} = 100$ 帧）甚至 **`1.75 s`** 的短指令，补零浪费比例惊人：

$$
\rho_{\mathrm{lin}} = 1 - \frac{T_{\mathrm{eff}}}{T_{\mathrm{pad}}},
\qquad
\rho_{\mathrm{attn}} = 1 - \left(\frac{T_{\mathrm{eff}}}{T_{\mathrm{pad}}}\right)^{2}
\tag{5-15}
$$

> **符号速译与算术账本**：$\rho_{\mathrm{lin}}$ 为卷积、线性投影与 FFN（复杂度 $O(T)$）白烧在零填充上的比例，$\rho_{\mathrm{attn}}$ 为自注意力 $QK^\top$ 矩阵（复杂度 $O(T^2)$）白烧在零填充上的配对比例。对 `2.0 s` 短指令，$\rho_{\mathrm{lin}} = \mathbf{93.33\%}$、$\rho_{\mathrm{attn}} = \mathbf{99.56\%}$；对下文实盘 `1.75 s` 真声短句，$\rho_{\mathrm{lin}} = \mathbf{94.17\%}$、$\rho_{\mathrm{attn}} = \mathbf{99.66\%}$！

除了传统多层 `Conv2D` 步幅下采样，面向通用声学表征的前端还演化出另一条极简路径——**全频时间切块（Full Frequency Temporal Patching, FFTP，`arXiv:2508.21243`）**。视觉迁移来的传统频谱图编码器习惯把二维谱图切成方形小块（例如 `16×16`），但这会强行拆散同一时刻从基频到高频泛音的垂直谐波结构，并导致序列长度按“频块数 × 时块数”成倍暴涨。如下图所示，FFTP 使用单层跨越**全部频率轴**的矩形 `Conv2d` 投影核（核高等于总梅尔带数 $F$，核宽仅覆盖数帧时间），直接把二维频谱 `(F, T)` 压成保持时间单调序的一维时间序列 `(N, D)`，既省去多层二维下采样堆叠，又原汁原味保住同一时刻的全频谐波耦合。

![图 5-PF-V4-088 全频时间切块（FFTP）与全频带一维时间序列投影原图](../figures/papers/v4_pool/PF-V4-088_fftp.png)

*图 5-PF-V4-088 采编自原论文（FFTP, `arXiv:2508.21243`；许可协议 `CC BY 4.0`）。左栏展示完整编码流水：二维输入谱图 `(frequency_bins, time_frames)` 经时频遮罩（`SpecMask`）与 `FFTP` 投影为时间序列嵌入 `E_[1]..E_[10]`，拼入分类占位与位置编码 `P_[1]..P_[11]` 后送入 Transformer 或状态空间编码器；右栏放大揭示 `FFTP` 核心机制——卷积核纵向一次性包揽整条频率轴，横向按细粒度时间步滑动，直接产出无频轴碎裂的一维时间特征流。*

> **Sim-01 / Sim-02 动手验伪**：展开下方 **Sim-01** 实验室核验 STFT 窗长、卷积感受野与位置编码，或打开 [`Sim-02`](../assets/readme/lab/sim02_frontend_mel_rf.html) 切换“因果左填 vs 对称居中”，观察前瞻从 `0 ms` 跳变至 `20 ms / 70 ms` 的边界越界。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim01_math_sampling_stft_rope.html?embed=1&amp;tab=rf" data-sim-title="Sim-01 · 采样、STFT 窗长与前端感受野/位置编码真核实验室">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-01 听觉数学与前端感受野真核实验室——STFT 时频网格、卷积视野与位置编码交互验算
      <span class="sim-embed-sub">按需加载 · 实时调节采样、窗长、步幅与旋转位置编码参数，交叉核验式 5-12～5-14 波形感受野与前端延迟下界</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim01_math_sampling_stft_rope.html?tab=rf" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-5-3-3"></a>

### 5.3.3 实盘真声听诊：五段真实录音对固定窗、归一化与流式块缓存的冲击

为了将上述数学账本锚定在真实听觉世界，仓库准备了 5 段不同长度、信噪比与停顿结构的实盘真实录音（均源自公开真实语音语料库，零合成伪造）。**试听前请调低音量**，边听边对照右侧的编码器算力与缓存指标：

| 实盘真声文件 | 真实时长 | 声学形态与听觉特征 | Whisper 30 s 线性 / 注意力浪费 | 12.5 Hz / 6.25 Hz 变长帧数 | 本章重点检验的架构机制 |
|---|---:|---|---:|---:|---|
| [`v4_04_vbdemand_clean_01.ogg`](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_vbdemand_clean_01.ogg) | `1.75 s` | 清晰英文短句（VoiceBank-DEMAND 干净原声） | **`94.17%` / `99.66%`** | `22` 帧 / `11` 帧 | 固定 30 s 补零黑洞 vs Moonshine / AuT 变长零浪费 |
| [`v4_04_vbdemand_noisy_01.ogg`](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_vbdemand_noisy_01.ogg) | `1.75 s` | 同源含噪短句（同文本叠加真实环境底噪） | `94.17%` / `99.66%` | `22` 帧 / `11` 帧 | BN 流式统计量漂移、GLU 噪声门控与 BiasNorm 抗噪 |
| [`en_conversational_pause.wav`](../assets/audio/real_voice/downloaded/en_conversational_pause.wav) | `4.64 s` | `16 kHz` 自然对话含明显句中气口停顿 | `84.53%` / `97.61%` | `58` 帧 / `29` 帧 | 静音段 RMSNorm 模长放大 vs BiasNorm 能量保持、块缓存滚动 |
| [`v4_04_whisper_jfk_en.ogg`](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_whisper_jfk_en.ogg) | `11.01 s` | 真实公开演讲中长句（语速饱满连贯） | `63.30%` / `86.53%` | `138` 帧 / `69` 帧 | AuT $W=1\ \mathrm{s}$ vs $W=8\ \mathrm{s}$ 跨句语义窗切换与流式块边界 |
| [`v4_04_parakeet_tdt_long_en.ogg`](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_parakeet_tdt_long_en.ogg) | `30.01 s` | 满 30 秒长段自然连续朗读 | `0.00%` / `0.00%` | `375` 帧 / `188` 帧 | FastConformer 有限左缓存 $L_{\mathrm{left}}$ 与 Zipformer `6.25 Hz` 算力优势 |

将 `1.75 s` 的干净短句与 `30.01 s` 满窗长句前后对照试听，再留意 `en_conversational_pause.wav` 里清晰的无声气口，读者立刻能建立工程直觉：固定 30 秒窗只在接近 `30 s` 时才不亏本，而真实人机对话与会议场景充满 `1～5 s` 短指令、长停顿与宽带/窄带切换（如[导引卷 00a](00a_acoustics-intuition.md)中 `8 kHz` 电话语料会让 `128-Mel` 顶部高频带全空），这迫使现代编码器全面转向**变长无补零、局部与全局混合、显式流式缓存**三大方向。

---

<a name="sec-5-4"></a>

## 5.4 Conformer 与 Cache-Aware Streaming FastConformer 深度解剖

在语音识别与流式声学编码领域，纯 Transformer 缺乏对几十毫秒局部辅音斜率的归纳偏置，纯卷积则缺乏跨秒级语境关联。**Conformer**（Gulati et al., `arXiv:2005.08100`）用 Macaron 双半步三明治将自注意力与深度可分离卷积融为一体，而 **FastConformer**（`arXiv:2305.05084`）与 **Cache-Aware Streaming Conformer**（Noroozi et al., `arXiv:2312.17279`）进一步攻克了算力瓶颈与流式训推漂移。

<a name="sec-5-4-1"></a>

### 5.4.1 Conformer：Macaron 四步递推、ConvMod 六步流与末层 LayerNorm 必要性

Conformer 借鉴 Macaron-Net 拓扑，把标准 Transformer 的单个全步前馈网络劈成前后两块各乘系数 `0.5` 的半步前馈子层，把 `RelPosMHSA` 与局部卷积模块 `ConvMod` 夹在正中，并在块出口强制附加一层 `LayerNorm`：

$$
\begin{aligned}
\tilde{\mathbf{x}}_l &= \mathbf{x}_l + \tfrac{1}{2}\,\mathrm{FFN}_1(\mathbf{x}_l), \\
\mathbf{x}_l' &= \tilde{\mathbf{x}}_l + \mathrm{RelPosMHSA}(\tilde{\mathbf{x}}_l), \\
\mathbf{x}_l'' &= \mathbf{x}_l' + \mathrm{ConvMod}(\mathbf{x}_l'), \\
\mathbf{x}_{l+1} &= \mathrm{LayerNorm}\!\left(\mathbf{x}_l'' + \tfrac{1}{2}\,\mathrm{FFN}_2(\mathbf{x}_l'')\right)
\end{aligned}
\tag{5-16}
$$

> **符号速译**：$\mathbf{x}_l \in \mathbb{R}^{B \times T \times D}$ 为第 $l$ 层输入；$\mathrm{FFN}_1, \mathrm{FFN}_2$ 均为 `Pre-LN → Linear(D→4D) → SiLU → Dropout → Linear(4D→D) → Dropout`；$\mathrm{RelPosMHSA}$ 采用 §5.2.3 的相对位置多头自注意力；$\mathrm{ConvMod}$ 负责局部时序声学建模。

**为什么 Conformer 块尾必须加最后一层 `LayerNorm`？** 标准 Pre-LN Transformer 每块仅做两次残差相加（注意力 + FFN），而单个 Conformer 块内连续执行了**四次异构残差累加**（`0.5 FFN1`、`RelPosMHSA`、`ConvMod` 与 `0.5 FFN2`）。如果去掉末层 `LayerNorm`，四条异构子支路的输出方差会沿 `17～24` 层深度单调滚雪球式膨胀，既让深层残差主干淹没新增局部卷积增量，又使进入后续分类头的激活尺度失控；块尾追加一层 `LayerNorm`（构成类似 Post-LN 的块级锚桩）在每块边界重新拉齐激活方差，是深层 Conformer 稳定收敛的关键护栏。

局部卷积子模块 **`ConvMod`** 的精确六步张量流如下（省略批维 $B$ 简写为 `(T, D)`）：

$$
\begin{aligned}
\text{(1)}\;\; \mathbf{u}_1 &= \mathrm{LayerNorm}(\mathbf{x}_l') \in \mathbb{R}^{T \times D}, \\
\text{(2)}\;\; [\mathbf{a};\, \mathbf{b}] &= \mathrm{PWConv1D}_{D \to 2D}(\mathbf{u}_1) \in \mathbb{R}^{T \times 2D}, \\
\text{(3)}\;\; \mathbf{u}_2 &= \mathbf{a} \odot \sigma(\mathbf{b}) \in \mathbb{R}^{T \times D} \quad (\text{GLU}), \\
\text{(4)}\;\; \mathbf{u}_3 &= \mathrm{DWConv1D}_{K_c}(\mathbf{u}_2) \in \mathbb{R}^{T \times D}, \\
\text{(5)}\;\; \mathbf{u}_4 &= \mathrm{SiLU}\!\left(\mathrm{Norm}(\mathbf{u}_3)\right) \in \mathbb{R}^{T \times D}, \\
\text{(6)}\;\; \mathrm{ConvMod}(\mathbf{x}_l') &= \mathrm{Dropout}\!\left(\mathrm{PWConv1D}_{D \to D}(\mathbf{u}_4)\right) \in \mathbb{R}^{T \times D}
\end{aligned}
\tag{5-17}
$$

> **符号速译**：步骤 (2) 将通道扩倍至 `2D` 并劈分为内容与门控双支；步骤 (3) GLU 动态抑制噪声通道；步骤 (4) 逐通道深度一维卷积提取核宽 $K_c$（原版 Conformer 取 `31`，FastConformer 缩至 `9`）内的局部共振峰斜率；步骤 (5) 归一化配 `SiLU` 平滑激活；步骤 (6) 点卷积跨通道融合。

| Conformer 单块算子阶段（`D=512, n_h=8, K_c=31`） | 输入张量形状 | 输出张量形状 | 单块参数量（约） | 流式改造关键点 |
|---|---|---|---:|---|
| 1. `Half-Step FFN1`（扩倍 `4×`） | `(B, T, 512)` | `(B, T, 512)` | `2.10 M` | 逐帧独立，天然零状态流式 |
| 2. `RelPosMHSA`（含 $\mathbf{W}_P, \mathbf{u}, \mathbf{v}$） | `(B, T, 512)` | `(B, T, 512)` | `1.31 M` | 需加分块掩码 + Att-Cache + `L_hist` 偏移 |
| 3. `ConvMod`（PW1 + GLU + DW + Norm + SiLU + PW2） | `(B, T, 512)` | `(B, T, 512)` | `0.80 M` | 改严格因果左填 `K_c-1`；`BN` 改 `LN/GN` |
| 4. `Half-Step FFN2` + 末层 `LayerNorm` | `(B, T, 512)` | `(B, T, 512)` | `2.10 M` | 逐帧独立，锚定出口方差 |

**训练超参正则与失效边界**：原版 Conformer-Large（`17` 层、`D=512`、`118.8M` 参数）常用 Adam + Noam 预热（`10k` 步）、全局 `dropout=0.1`、变分权重噪声与时频谱遮罩正则（SpecAugment 完整算子详见第 9 章）。其两大工程失效边界在于：① 原版 `ConvMod` 采用对称居中填充（$K_c = 31$ 单层偷看未来 `15` 帧）且内嵌 `BatchNorm`，直接切流式必然触发未来泄漏与统计量漂移；② 入口仅 `4×` 降采样（`25 Hz`），长录音下二次自注意力显存开销仍然偏重。

<a name="sec-5-4-2"></a>

### 5.4.2 Cache-Aware Streaming FastConformer 工业范式与双环形缓存契约

NVIDIA NeMo 提出的 **FastConformer**（`arXiv:2305.05084`，Parakeet 系列骨干，其 TDT 解码器详见第 10 章，`arXiv:2509.14128`）与 **Cache-Aware Streaming**（`arXiv:2312.17279`）精准攻克了 Conformer 的两大痛点：第一，入口升级为 **3 层深度可分离二维卷积（`8×` 降采样、`12.5 Hz`、通道 `256`）** 并把卷积核宽收紧至 $K_c = 9$，在精度不降的前提下比原版 Conformer 推理**提速 `2.4×`**；第二，引入**缓存感知分块训练与双环形缓存推理**，彻底消灭传统重叠滑窗推理重复计算边缘帧的算力浪费。

训练阶段，将长度为 $T$ 的 `12.5 Hz` 序列按主块长度 $L_{\mathrm{chunk}}$ 切块，查询帧 $i$（所属块号 $b = \lfloor i / L_{\mathrm{chunk}} \rfloor$）可见的键/值区间严格受如下带状分块掩码约束：

$$
\mathcal{V}(i) = \left\{ j \;\middle|\; \max(0,\; b L_{\mathrm{chunk}} - L_{\mathrm{left}}) \;\le\; j \;<\; \min\!\left(T,\; (b + 1) L_{\mathrm{chunk}} + L_{\mathrm{right}}\right) \right\},
\qquad
b = \left\lfloor \frac{i}{L_{\mathrm{chunk}}} \right\rfloor
\tag{5-18}
$$

> **符号速译**：$L_{\mathrm{chunk}}$ 为当前同步前向处理的流式主块帧数（块内允许双向交互保留音节上下文）；$L_{\mathrm{left}}$ 为左侧有限历史缓存容量；$L_{\mathrm{right}}$ 为块右侧允许额外偷看的未来前瞻帧数。

此处隐藏着一条流式架构设计铁律——**多层右看延迟膨胀定律**：只要单层放开哪怕很小的块间右看 $L_{\mathrm{right}} > 0$，由于第 $l$ 层算当前块依赖第 $l-1$ 层右侧多出的 $L_{\mathrm{right}}$ 帧，未来依赖便会沿 $N_{\mathrm{lyr}}$ 层编码器线性滚雪球，整网算法等待下界为：

$$
T_{\mathrm{algo}} = T_{\mathrm{stem}} + \left(L_{\mathrm{chunk}} + N_{\mathrm{lyr}}\, L_{\mathrm{right}}\right)\Delta t
\tag{5-19}
$$

> **符号速译与反直觉心算**：$\Delta t = 80\ \mathrm{ms}$（`12.5 Hz` 单帧步移），$T_{\mathrm{stem}}$ 为入口因果下采样等待，$N_{\mathrm{lyr}}$ 为编码器总层数（如 `18` 层）。若主块取 $L_{\mathrm{chunk}} = 4$ 帧（`320 ms`）且每层贪心地开放 $L_{\mathrm{right}} = 2$ 帧右看，仅注意力叠加项就飙升至 $(4 + 18 \times 2) \times 80 = \mathbf{3{,}200\ ms}$！反之，只要将块间右看锁死为 **$L_{\mathrm{right}} = 0$**（仅块内双向），无论叠 `18` 层还是 `32` 层，多米诺叠加项彻底归零，块级算法延迟牢牢锁在单块时长 $L_{\mathrm{chunk}}\Delta t = \mathbf{320\ ms}$。

在流式推理期，Cache-Aware FastConformer 为每一层维护两张固定容量的**先进先出环形缓存**（NeMo 中对应 `cache_last_channel` 与 `cache_last_time`），具体滚动更新契约如下表所示：

| 缓存名称 | 精确张量形状 | 初始状态 | 前向拼接规则 | 块尾提交滚动规则 |
|---|---|---|---|---|
| **Att-Cache**（`cache_last_channel`） | `(N_lyr, B, L_left, D)`（或 KV 形式 `(N_lyr, 2, B, n_h, L_left, d_k)`） | 空缓存（有效长 $L_{\mathrm{hist}} = 0$） | 拼在当前块键/值左侧构成总长 $L_{\mathrm{hist}} + L_{\mathrm{chunk}} + L_{\mathrm{right}}$；`RelPosMHSA` 传入 `cache_offset = L_hist` | **仅将主块 `[0 : L_chunk)` 压入队列**覆盖最老帧；右看帧临时借用，绝不提交 |
| **Conv-Cache**（`cache_last_time`） | `(N_lyr, B, D, K_c - 1)` | 全零张量（有效长恒为 $K_c - 1$） | 拼在 `ConvMod` 门控输出 $\mathbf{u}_2$ 左侧构成长 $(K_c - 1) + L_{\mathrm{chunk}}$，执行无填充 `DWConv1D` | 将本块主区末尾 $K_c - 1$ 帧滚入队列（若 $L_{\mathrm{chunk}} < K_c - 1$ 则左移拼接） |

![图 5-PF-94 Cache-Aware Conformer 流式双环形缓存（自注意力缓存与因果卷积缓存）跨块流动原图](../figures/papers/tier1/PF-94.png)

*图 5-PF-94 采编自原论文（Noroozi et al., `arXiv:2312.17279`, Fig. 3；许可协议 `CC BY 4.0`）。橙色框代表跨块持有的固定容量缓存，黑色框代表当前块新激活：在 `Chunk i` 下半段，自注意力以橙色历史帧 `h_{k-3}..h_{k-1}` 拼当前块 `h_k..h_{k+2}` 充当键/值（仅黑色当前块充当查询）；上半段蓝色直角三角形标示严格因果深度卷积，以橙色卷积缓存 `g_{k-3}..g_{k-1}` 接左侧完成连续滑窗产出 `f_k..f_{k+2}`；进入 `Chunk i+1` 后，两组橙色缓存同步向前滚动，实现零重叠重算的流式推进。*

实跑随仓确定性纯 NumPy 教学内核 [`codes/kernels/g08_cache_aware_chunk_attn.py`](../codes/kernels/g08_cache_aware_chunk_attn.py) 可以直接复现这一闭环。该内核完整实现了 Macaron 双半步 FFN、带 `rel_shift` 的 `RelPosMHSA` 与严格因果 `ConvMod`，在非整除序列长度 $T = 29, D = 16, n_h = 4, L_{\mathrm{chunk}} = 4, L_{\mathrm{left}} = 8, K_c = 5$ 上实测结果如下：

| `G08` 实跑核验工况（$T=29, L_{\mathrm{chunk}}=4, L_{\mathrm{left}}=8, K_c=5$） | 掩码非零密度 | KV / 卷积缓存容量 | 单步最大 KV 窗口 | 离线 vs 流式最大绝对误差 |
|---|---:|---|---:|---:|
| 严格零右看分块流式（$L_{\mathrm{right}} = 0$，正确 `cache_offset`） | `35.32%` | `8` 帧 / `4` 帧 | `12` 帧 | **`1.33 × 10⁻¹⁵`** |
| 带局部右看分块流式（$L_{\mathrm{right}} = 2$，右看帧不入缓存） | — | `8` 帧 / `4` 帧 | `14` 帧 | **`1.78 × 10⁻¹⁵`** |
| 反例开关（$L_{\mathrm{right}} = 0$，`wrong_offset=True` 漏传 $L_{\mathrm{hist}}$） | `35.32%` | `8` 帧 / `4` 帧 | `12` 帧 | **`1.2104`**（偏离 `15` 个量级） |

**训练正则与失效边界**：生产级 Cache-Aware FastConformer 常在训练期采用**多档延迟动态采样**（同一套权重在每个训练步随机采样多组 $L_{\mathrm{chunk}} \in \{1, 2, 4, 8\}$ 帧，使推理可按需在 `80 ms`～`640 ms` 之间零重训切换延迟档位）。其失效边界在于：受限左缓存 $L_{\mathrm{left}}$（典型 `64～128` 帧即 `5～10 s`）使其无法记住几分钟前的远距话题专有名词，超长上下文语义消歧须交由下游语言主干承接。

---

<a name="sec-5-5"></a>

## 5.5 E-Branchformer 与 Zipformer：并行双支路与六栈多尺度金字塔

Conformer 与 FastConformer 采用“先注意力、后卷积”的串行堆叠且全网停留在单一帧率。学术界与开源工业界（ESPnet 与新一代 Kaldi `icefall`）围绕“更稳的梯度流”与“更高的多尺度效率”走出两条极具代表性的演化路线：**E-Branchformer** 与 **Zipformer**。

<a name="sec-5-5-1"></a>

### 5.5.1 E-Branchformer：并行 `cgMLP` 与 `RelPosMHSA` 及深度卷积合并

**E-Branchformer**（Kim et al., `arXiv:2210.00077`）提出一个直击本质的观察：局部辅音特征与全局语境特征属于互补而非严格先后依赖的关系。在串行 Conformer 中，误差梯度反向传给注意力子层时必须先穿过卷积模块的雅可比矩阵，局部低通平滑在训练早期容易衰减全局注意力的梯度幅值。E-Branchformer 将局部卷积门控分支（**cgMLP**）与全局多头自注意力分支（**RelPosMHSA**）改为**完全并行的两条高速路**，再通过轻量**深度卷积合并模块（Depthwise Conv Merge）**做跨支路融合，外层保留 Macaron 双半步 FFN：

$$
\begin{aligned}
\tilde{\mathbf{x}}_l &= \mathbf{x}_l + \tfrac{1}{2}\,\mathrm{FFN}_1(\mathbf{x}_l), \\
\mathbf{Y}_G &= \mathrm{RelPosMHSA}\!\left(\mathrm{LN}(\tilde{\mathbf{x}}_l)\right), \\
\mathbf{Y}_L &= \mathrm{cgMLP}\!\left(\mathrm{LN}(\tilde{\mathbf{x}}_l)\right)
= \mathbf{W}_{\mathrm{out}}\Bigl(\mathbf{a} \odot \mathrm{DWConv1D}_{K_g}\!\left(\mathrm{LN}(\mathbf{b})\right)\Bigr),
\quad [\mathbf{a};\, \mathbf{b}] = \mathrm{GELU}\!\left(\mathrm{LN}(\tilde{\mathbf{x}}_l)\mathbf{W}_{\mathrm{in}}\right), \\
\mathbf{Y}_{\mathrm{cat}} &= \operatorname{Concat}(\mathbf{Y}_G,\, \mathbf{Y}_L) \in \mathbb{R}^{T \times 2D}, \\
\mathbf{x}_l' &= \tilde{\mathbf{x}}_l + \mathrm{Dropout}\!\left(\left(\mathbf{Y}_{\mathrm{cat}} + \mathrm{DWConv1D}_{K_m}(\mathbf{Y}_{\mathrm{cat}})\right)\mathbf{W}_{\mathrm{merge}}\right), \\
\mathbf{x}_{l+1} &= \mathrm{LN}\!\left(\mathbf{x}_l' + \tfrac{1}{2}\,\mathrm{FFN}_2(\mathbf{x}_l')\right)
\end{aligned}
\tag{5-20}
$$

> **符号速译**：$\mathbf{W}_{\mathrm{in}} \in \mathbb{R}^{D \times D_{\mathrm{cg}}}$（典型 $D_{\mathrm{cg}} = 6D$）将输入扩宽并经 `GELU` 后均分为内容支 $\mathbf{a}$ 与门控支 $\mathbf{b}$（各宽 $D_{\mathrm{cg}}/2 = 3D$）；仅对门控支 $\mathbf{b}$ 做大核深度一维卷积（典型 $K_g = 31$）再与 $\mathbf{a}$ 逐元素相乘，构成卷积门控多层感知机 `cgMLP`；合并阶段将全局 $\mathbf{Y}_G$ 与局部 $\mathbf{Y}_L$ 在通道维拼成 `2D`，经残差式深度卷积（典型 $K_m = 31$）与线性映射 $\mathbf{W}_{\mathrm{merge}} \in \mathbb{R}^{2D \times D}$ 压回 $D$ 维。

| E-Branchformer 单块算子阶段（`D=512, D_cg=3072`） | 输入形状 | 输出形状 | 局部/全局职责 | 流式块缓存需求 |
|---|---|---|---|---|
| 1. `Half-Step FFN1` | `(B, T, 512)` | `(B, T, 512)` | 逐帧非线性变换 | 零状态 |
| 2a. 并行全局支 `RelPosMHSA` | `(B, T, 512)` | `(B, T, 512)` | 跨秒长距上下文关联 | Att-Cache `(B, L_left, 512)` |
| 2b. 并行局部支 `cgMLP`（`512→3072→1536→512`） | `(B, T, 512)` | `(B, T, 512)` | 高宽带局部时频门控 | Conv-Cache-1 `(B, 1536, K_g - 1)` |
| 3. `Depthwise Conv Merge`（`1024→512`） | `(B, T, 1024)` | `(B, T, 512)` | 全局-局部短时协同融合 | Conv-Cache-2 `(B, 1024, K_m - 1)` |
| 4. `Half-Step FFN2` + 末层 `LayerNorm` | `(B, T, 512)` | `(B, T, 512)` | 逐帧整合与方差锚定 | 零状态 |

**梯度流优势、训练正则与失效边界**：并行结构让反向传播同时拥有“直达全局注意力”与“直达局部卷积门控”两条不互相遮挡的加法梯度通路，在 LibriSpeech 等公开基准上普遍展现出比同规模串行 Conformer 更稳的深层训练曲线与更低识别错误率（词错率 WER 精确定义详见第 49 章）。但它的工程代价同样清晰：由于 `cgMLP` 中间维度高达 `6D` 且合并分支存在两处大核深度卷积，若改造成流式模式，单层需要同时维护 **两份大通道 Conv-Cache**（宽度分别为 `3D` 与 `2D`），端侧流式缓存占用明显高于 FastConformer。

<a name="sec-5-5-2"></a>

### 5.5.2 Zipformer：六栈 U-Net 多分辨率、`A` 三用 NLA、BiasNorm、Swoosh 与 ScaledAdam

等帧率编码器无论把全网定在 `25 Hz` 还是 `12.5 Hz` 都面临两难：浅层需要 `50 Hz / 25 Hz` 精细分辨短促辅音起止，中深层做跨词语义消歧其实 `6.25 Hz` 便足够。新一代 Kaldi（`icefall`）生态旗舰 **Zipformer**（Yao et al., ICLR 2024, `arXiv:2310.11230`）从拓扑、注意力复用、归一化几何、激活函数到优化器进行了五位一体系统级重构。

![图 5-SVG-1 Conformer 等帧率主干与 Zipformer 六栈 U-Net 多尺度架构及内部算子对比](../figures/svg/svg_v3_v1_03_conformer_zipformer.svg)

*图 5-SVG-1 横向对照等帧率堆叠的 Conformer / FastConformer（左）与 U-Net 金字塔形六栈降采样的 Zipformer（右）：Zipformer 把最宽通道和最深块数集中放在底部的 `12.5 Hz` 与 `6.25 Hz` 栈，通过一次 $QK^\top$ 三用、BiasNorm 与 SwooshR 兼得高速收敛与高精度。*

**第一重构 · 六栈 U-Net 多分辨率金字塔 `[1, 2, 4, 8, 4, 2]`**：Zipformer 入口先经轻量 `Conv2d` 将 `100 Hz` 梅尔谱压缩 `2×` 至 **`50 Hz`**，随后串接六个编码器栈，相对 `50 Hz` 基准的临时下采样倍率呈 U 形对称分布 `[1, 2, 4, 8, 4, 2]`：

| Zipformer 栈号 | 相对 `50 Hz` 降采样倍率 | 物理输出帧率 / 步移 | 典型维度 $D$ / 层数 | `320 ms` 流式块内帧数 | 注意力配对相对 `50 Hz` 缩减 |
|---|---:|---|---:|---:|---:|
| **Stack 1** | `1×` | `50.0 Hz` / `20 ms` | `192` / `2` 层 | `16` 帧 | `1×` |
| **Stack 2** | `2×` | `25.0 Hz` / `40 ms` | `256` / `2` 层 | `8` 帧 | `4×` |
| **Stack 3** | `4×` | `12.5 Hz` / `80 ms` | `384` / `3` 层 | `4` 帧 | `16×` |
| **Stack 4（谷底）** | **`8×`** | **`6.25 Hz`** / `160 ms` | **`512` / `4` 层** | **`2` 帧** | **`64×`** |
| **Stack 5** | `4×` | `12.5 Hz` / `80 ms` | `384` / `3` 层 | `4` 帧 | `16×` |
| **Stack 6** | `2×` | `25.0 Hz` / `40 ms` | `256` / `2` 层 | `8` 帧 | `4×` |

在每次降采样过渡处，Zipformer 使用带可学习软注意权重的 `Downsample` 算子按组加权聚合，保留局部峰值细节；回升过渡处采用零额外参数的 `SimpleUpsample` 复制上采样，并叠加对应高分辨率栈的**跨尺度跳连（Bypass）**，最终统一输出 `25 Hz` 精细表征。把最重维度（`512`）与最多层数压在 `6.25 Hz` 谷底，让注意力矩阵配对暴跌 `64×`，以极小算力换取超大语义容量。

**第二重构 · 一次 $QK^\top$ 三用与非线性注意力（NLA）**：Zipformer 发现同一块内部经卷积微调前后的帧间相关结构高度稳定，因此每块**只计算一次**多头注意力权重矩阵 $\mathbf{A}$，随后连续复用于三次价值聚合——先过门控二阶交互的 **Non-Linear Attention（NLA）**，再供第一次标准自注意力（`SA-1`），穿过双卷积与半步前馈后，在块尾再供第二次自注意力（`SA-2`）：

$$
\begin{aligned}
\mathbf{A} &= \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^{\top} + \mathbf{P}_{\mathrm{rel}}}{\sqrt{d_k}}\right), \\
\text{(1) NLA:}\;\; \mathbf{y}_{\mathrm{nla}} &= \mathbf{W}_{o}^{\mathrm{nla}}\Bigl(\mathbf{g}_1 \odot \bigl(\mathbf{A}\,(\mathbf{g}_2 \odot \mathbf{V}_{\mathrm{nla}})\bigr)\Bigr), \\
\text{(2) SA-1:}\;\; \mathbf{y}_{\mathrm{sa1}} &= \mathrm{MHSA}_{\mathrm{apply}}(\mathbf{A},\, \mathbf{V}_1), \\
\text{(3) SA-2:}\;\; \mathbf{y}_{\mathrm{sa2}} &= \mathrm{MHSA}_{\mathrm{apply}}(\mathbf{A},\, \mathbf{V}_2)
\end{aligned}
\tag{5-21}
$$

> **符号速译**：$\mathbf{A} \in \mathbb{R}^{n_h \times T \times T}$ 为全块共享的多头注意力权重矩阵；$\mathbf{g}_1, \mathbf{g}_2$ 为线性投影经激活产生的双支门控张量（在 `NLA` 中实现跨帧二阶非线性调制而无需重算 $QK^\top$）；$\mathbf{V}_{\mathrm{nla}}, \mathbf{V}_1, \mathbf{V}_2$ 为三次独立线性投影的价值张量。单块流水为 `FFN → 算 A → NLA → SA-1 → ConvMod-1 → FFN → ConvMod-2 → FFN → SA-2 → BiasNorm`。

**第三重构 · `BiasNorm` 保留音频向量模长**：§5.1.2 的 `2×3` 手算已经揭露，`LayerNorm` 与 `RMSNorm` 会把极微弱静音底噪暴力拉满到与重读元音相同的模长。Zipformer 提出 **`BiasNorm`**，仅在分母的均方根中减去可学习通道偏置 $\mathbf{b}$ 作为“能量锚桩”，分子保留原始 $\mathbf{x}$ 本身：

$$
\operatorname{BiasNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\operatorname{RMS}(\mathbf{x} - \mathbf{b})}\, e^{\gamma},
\qquad
\operatorname{RMS}(\mathbf{u}) = \sqrt{\frac{1}{D}\sum_{j=1}^{D} u_j^{2} + \varepsilon}
\tag{5-22}
$$

> **符号速译与 10 秒能量保留口算**：$\mathbf{b} \in \mathbb{R}^{D}$ 为可学习偏置向量，$\gamma \in \mathbb{R}$ 为可学习对数标量增益。取二维向量、固定 $\mathbf{b} = [-2, -2], \gamma = 0$（忽略 $\varepsilon$）：
>
> - **静音微弱底噪** $\mathbf{x} = [0.002, 0.002]$：`RMSNorm` 除以 `0.002` 将底噪拉满为 **`[1.00, 1.00]`**；而 `BiasNorm` 分母为 $\operatorname{RMS}([2.002, 2.002]) \approx 2$，输出仅 **`[0.001, 0.001]`**，静音如实贴近零点。
> - **正常语音帧** $\mathbf{x} = [2, 2]$：差值 `[4, 4]`，分母 `4`，`BiasNorm` 输出 **`[0.50, 0.50]`**。
> - **响亮重读元音** $\mathbf{x} = [6, 6]$：差值 `[8, 8]`，分母 `8`，`BiasNorm` 输出 **`[0.75, 0.75]`**（而 `RMSNorm` 对正常与响亮帧同样输出无差别的 `[1.00, 1.00]`）。

**第四重构 · `SwooshR / SwooshL` 平滑非零负斜率激活**：针对 `ReLU` 负区死神经元与 `SiLU` 极负区梯度趋零的问题，Zipformer 在卷积与前馈模块中组合使用 **`SwooshR`**（右侧偏置较小，用于卷积与轻量支路）与 **`SwooshL`**（左侧更平缓，用于主前馈层）：

$$
\begin{aligned}
\operatorname{SwooshR}(x) &= \ln\!\left(1 + e^{x - 1}\right) - 0.08\, x - \ln\!\left(1 + e^{-1}\right), \\
\operatorname{SwooshL}(x) &= \ln\!\left(1 + e^{x - 4}\right) - 0.08\, x - 0.035
\end{aligned}
\tag{5-23}
$$

> **符号速译与锚点实算**：两式均为右移 Softplus 叠加线性负斜率项 `-0.08x`，确保 $x \to -\infty$ 时导数恒收敛到 `-0.08` 而永不出现零梯度死区，$x \to +\infty$ 时渐近斜率为 `+0.92`；`SwooshR` 末尾减去 $\ln(1 + e^{-1}) \approx 0.313262$ 严格过原点。实数锚点核验：`x = -2 → SwooshR = -0.1047, SwooshL = +0.1275`；`x = -1 → -0.1063, +0.0517`；`x = 0 → 0.0000, -0.0169`；`x = +1 → +0.2999, -0.0664`；`x = +2 → +0.8400, -0.0681`；`x = +5 → +3.3049, +0.8783`。

**第五重构 · `ScaledAdam` 优化器与 `Eden` 调度器**：语音深网中偏置向量 $\mathbf{b}$、标量增益 $\gamma$ 与大权重矩阵的范数跨越几个数量级，标准 `Adam` 给所有参数套用相同的绝对更新量，容易造成小尺度参数震荡发散。`ScaledAdam` 按每个参数张量自身的均方根范数自适应缩放步长：

$$
\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta_t \cdot \max\!\left(\operatorname{RMS}(\boldsymbol{\theta}_t),\; \theta_{\min}\right) \cdot \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \varepsilon}
\tag{5-24}
$$

> **符号速译**：$\hat{\mathbf{m}}_t, \hat{\mathbf{v}}_t$ 为 Adam 一二阶动量偏差校正估计；$\operatorname{RMS}(\boldsymbol{\theta}_t)$ 为当前参数张量的均方根范数，$\theta_{\min}$ 为防零锁死下界（典型 `1e-3`）。所有参数由此获得一致的相对更新率，再配合随步数与轮次双轴衰减的 `Eden` 学习率调度器，显著加快收敛并省去繁琐的梯度裁剪调参。

**流式块缓存契约与失效边界**：Zipformer 流式推理要求各栈块长严格按降采样倍率 `[1, 2, 4, 8, 4, 2]` 反比缩放，确保 6 个栈对应同一物理块时长（例如 `320 ms` 块在 `Stack 4` 对应恰好 `2` 帧，总物理块长必须为 `160 ms` 的整数倍！）。其失效边界在于：最小流式块粒度受谷底 `6.25 Hz` 栈制约，无法像单一 `12.5 Hz` FastConformer 那样细切到 `80 ms` 级单帧块；且六栈多尺度缓存索引逻辑较复杂，跨框架导出 ONNX/TensorRT 工程维护成本高于等帧率架构。

---

<a name="sec-5-6"></a>

## 5.6 原生变长音频编码器前沿：Moonshine 与 Qwen3/3.5-Omni AuT

FastConformer 与 Zipformer 擅长离线与流式语音识别，但在迈向全模态音频大模型时，听觉编码器不仅要“听清字”，还要同时理解环境声景、音乐节奏、情绪副语言并对接长上下文大语言模型。本节剖析两条彻底告别 Whisper 30 秒固定补零窗的原生变长前沿范式：**Moonshine** 与 **Qwen3 / Qwen3.5-Omni AuT（Audio Transformer）**。

<a name="sec-5-6-1"></a>

### 5.6.1 Moonshine：1D RoPE 变长编码器与短句 `5×` 提速账本

**Moonshine**（Jeffries et al., `arXiv:2410.15608`）直指端侧实时语音转录中 Whisper 最大软肋——30 秒固定补零窗与固定绝对位置编码表。Moonshine 在编码器中做出两项干净利落的外科手术式改造：第一，废除固定 30 秒静音补零，输入音频按**真实物理时长**经 3 层步幅一维卷积茎（直接处理波形、总下采样步长约 `384` 点即 `24 ms` / `~41.7 Hz` 级，无需外部固定长梅尔填充表）映射为与时长严格成正比的变长帧序列；第二，将固定绝对位置编码全面替换为 §5.2.3 推导的 **1D RoPE**，令编码器在任意短句或中长句上均保持相对位置平移不变性。

| 实盘真声样本与时长 | Whisper 固定 30 s 编码器帧数 | Moonshine 变长编码器相对计算量 | 短句相对提速倍率（理论线性 / 端到端实测典型） |
|---|---:|---:|---|
| [`v4_04_vbdemand_clean_01.ogg`](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_vbdemand_clean_01.ogg)（`1.75 s`） | `1,500` 帧（`94.17%` 为零） | 仅实际 `1.75 s` 帧序列 | 线性计算直降 **`17.1×`**，端到端短句实测提速 **`~5×`** |
| [`en_conversational_pause.wav`](../assets/audio/real_voice/downloaded/en_conversational_pause.wav)（`4.64 s`） | `1,500` 帧（`84.53%` 为零） | 仅实际 `4.64 s` 帧序列 | 线性计算直降 **`6.5×`**，端侧 CPU/NPU 显存占用骤降 |
| [`v4_04_whisper_jfk_en.ogg`](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_whisper_jfk_en.ogg)（`11.01 s`） | `1,500` 帧（`63.30%` 为零） | 仅实际 `11.01 s` 帧序列 | 线性计算直降 **`2.7×`**，无截断风险 |
| [`v4_04_parakeet_tdt_long_en.ogg`](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_parakeet_tdt_long_en.ogg)（`30.01 s`） | `1,500` 帧（满载） | 完整 `30 s` 帧序列 | 与 Whisper 满窗持平（`~1.0×`），不再额外吃亏 |

**训练正则、流式边界与失效边界**：Moonshine-Tiny（`27M` 参数）与 Moonshine-Base（`61M` 参数）采用变长音频分桶批处理配合标准交叉熵监督训练，在 `2～10 s` 短指令语音助手与树莓派/手机端侧场景实现 `~5×` 级实时提速。其失效边界有二：① 它并非原生帧级双环形缓存流式编码器，实时流式部署需配合前端 VAD 切句或分块重编码；② 当输入单段语音远超训练长度分布上限时，未经频率插值的 1D RoPE 仍会出现长程注意力外推退化。

<a name="sec-5-6-2"></a>

### 5.6.2 Qwen3-Omni 与 Qwen3.5-Omni AuT：三代演进与 FlashAttention `cu_seqlens` 动态分块

面对多语种语音、强噪方言、环境声景、音乐与副语言的全模态统一感知，通义千问家族从零监督预训练了 **AuT（Audio Transformer）** 连续听觉编码器，并在三代之间完成预训练数据翻倍与帧率再减半的两次关键跨越：

| AuT 代际与一手报告 | 音频预训练规模 | 入口二维卷积结构 | 输出帧率 / 单步时长 | 折合波形视野（`16 kHz`） | 核心架构定位与演进增量 |
|---|---|---|---|---|---|
| **第一代 · Qwen3-Omni AuT**（`arXiv:2509.17765`） | 约 **2,000 万小时**（`20M h`）监督音频 | **3 层 `Conv2D(3×3, s=2)`**（`8×` 降采样） | **`12.5 Hz`** / `80 ms` | `2,640` 点（`165 ms`） | 从零监督预训练，摒弃 30 s 固定窗，引入动态块注意力 |
| **第二代 · Qwen3-ASR AuT**（`arXiv:2601.21337`） | 扩展至 **4,000 万小时**（`40M h`）多语音频 | 保持 `8×` 卷积降采样骨架 | **`12.5 Hz`** / `80 ms` | `2,640` 点（`165 ms`） | 同帧率下数据翻倍，显著强化多语种、方言、歌声伴奏鲁棒性 |
| **第三代 · Qwen3.5-Omni AuT**（`arXiv:2604.15804`） | 立足 **4,000 万小时**（`40M h`）多域音频 | 升级 **4 层 `Conv2D(3×3, s=2)`**（`16×` 降采样） | **`6.25 Hz`** / `160 ms` | `5,200` 点（`325 ms`） | 多加 1 级步幅卷积使输出步数再砍半，长上下文显存直降 `2×` |

> **空间声学演进指引**：后续 `Qwen3.8-Omni`（`arXiv:2609.25611`）在第三代 `6.25 Hz` AuT 底座上进一步扩展了多声道空间方位感知支路，一阶全景声（FOA）与空间阵列建模详见第 61 章。

并排细读下方两张一手原论文架构图 `PF-V4-086`（第一代 AuT）与 `PF-67`（第三代 AuT），可以一目了然地看清代际跃迁的唯一几何枢纽：两代均以 `10 ms` 帧移 FBank 为输入、以 `32×` 自注意力层为主干，并在独立预训练阶段挂载 `8×` 交叉注意力 `AuT Decoder` 接受海量转写文本监督（进入全模态对齐后拆除解码器、仅保留编码器）；唯一关键增量在于入口下采样从 `3× Downsampling Conv2d` 升级为 `4× Downsampling Conv2d`，直接把隐态帧率从 `12.5 Hz` 压缩至 `6.25 Hz`！

![图 5-PF-V4-086 Qwen3-Omni 第一代 AuT 编码器：3 层 Conv2d 下采样（8×）与 32 层自注意力 → 12.5 Hz 原图](../figures/papers/v4_pool/PF-V4-086_qwen3_omni_aut_v1.png)

*图 5-PF-V4-086 采编自原论文（Qwen Team, `arXiv:2509.17765`；许可协议 `arXiv non-exclusive license`）。底部从波形提取 `10 ms` 帧移 FBank，经 `3× Downsampling Conv2d` 与 `32× Self-Attention Layer` 输出 `12.5 Hz` 隐态序列，预训练期由 `8×` 自回归解码器提供监督信号。*

![图 5-PF-67 Qwen3.5-Omni 第三代 AuT 编码器：4 层 Conv2d 下采样（16×）与 32 层自注意力 → 6.25 Hz 原图](../figures/papers/tier1/PF-67.png)

*图 5-PF-67 采编自原论文（Qwen Team, `arXiv:2604.15804`, Fig. 3；许可协议 `CC BY 4.0`）。与上图逐层对照可见，入口由 `3×` 升级为 `4× Downsampling Conv2d`（总 `16×` 下采样），将输出步率减半至 `6.25 Hz`，同时保持 `32×` 主干与 `8×` 预训练解码器结构不变。*

**动态分块注意力与 FlashAttention `cu_seqlens` 免掩码真核**：AuT 如何让**同一套权重**既能做低延迟实时流式对话、又能做高精度离线长会议理解？关键在于训练期动态采样的**块对角注意力窗口** $W \in [1\ \mathrm{s}, 8\ \mathrm{s}]$：

$$
M_{W}(i, j) =
\begin{cases}
1, & \left\lfloor \dfrac{i}{N_W} \right\rfloor = \left\lfloor \dfrac{j}{N_W} \right\rfloor, \\[8pt]
0, & \text{otherwise}
\end{cases},
\qquad
N_W = W \cdot f_r,
\qquad
\mathcal{C}_{\mathrm{AuT}} = O\!\left(T \cdot N_W \cdot d_k\right)
\tag{5-25}
$$

> **符号速译**：$f_r$ 为主干帧率（`12.5 Hz` 或 `6.25 Hz`），$W \in [1\ \mathrm{s}, 8\ \mathrm{s}]$ 为单块物理时长，$N_W = W f_r$ 为单块帧数（`6.25 Hz` 下仅 `6～50` 帧，`12.5 Hz` 下为 `12～100` 帧）。块内执行全双向交互，块间严格断绝跨块依赖（等价于式 `5-19` 中 $L_{\mathrm{right}} = 0$，无多层延迟膨胀）。

**为何工程上不该构造 $O(T^2)$ 稠密掩码矩阵？** 如果在代码里按式 `(5-25)` 傻傻实例化一张形状为 `(T, T)` 的布尔掩码矩阵，当处理 `10 min` 录音（`12.5 Hz` 下 $T = 7{,}500$）时，仅单头单层掩码就高达 `5,625` 万格，完全抵消了分块稀疏红利。现代工程（基于 **FlashAttention-2 / 3**，`arXiv:2307.08691`、`arXiv:2407.08608`）采用**变长无补零紧凑拼接 + 累积边界索引 `cu_seqlens`**（跨样本分布式零填充打包与负载均衡详见第 20 章）：把所有时间块首尾紧贴拼成一维连续张量 `(Total_Frames, n_h, d_k)`，再用一维整数向量 `cu_seqlens = [0, N_1, N_1 + N_2, ..., Total_Frames]` 传入 `flash_attn_varlen_func`，GPU 核函数直接在片上 SRAM 仅计算每个子区间 `[cu_seqlens[b], cu_seqlens[b+1])` 的块内自注意力——**零补零浪费、零稠密掩码显存、严格线性复杂度 $O(T \cdot N_W)$**！

![图 5-SVG-2 AuT 动态块对角 FlashAttention 窗（W 在 1 s 至 8 s 动态切换）与三代帧率演进示意图](../figures/svg/svg_v3_v1_04_aut_dynamic_window.svg)

*图 5-SVG-2 对比了 Whisper 固定 30 s 满矩阵补零、AuT 在 $W = 1\ \mathrm{s}$ 流式低延迟档位的细粒度分块、以及 $W = 8\ \mathrm{s}$ 离线高精档位的宽块计算图，并同步标出三代 AuT 在预训练时长与 `12.5 Hz → 6.25 Hz` 步数压缩上的代际演进。*

![图13 主流语音与通用音频编码器的原生主干帧率与投影进入大语言模型的最终接口速率对照](../figures/fig13_ch02_audio_encoder_rates.png)

*图 13 汇总主流开源连续音频编码器的速率收敛趋势：实时流式交互与强转写高度收敛在 `12.5 Hz`（`80 ms`）绿带，而第三代 `6.25 Hz` AuT 进一步将长音频上下文步数再砍一半。*

**流式块契约与失效边界**：AuT 推理期无需维护跨块 KV 缓存——切到 $W = 1\ \mathrm{s}$ 档位时，每攒满 `1 s` 音频块即可独立完成全部 32 层编码输出，端到端流式算法等待死锁在窗长 $W$ 本身；切到离线高精档位则把 $W$ 拉至 `8 s`。其失效边界在于：在极短窗 $W = 1\ \mathrm{s}$ 下，跨块硬边界可能把恰好落在第 `1.0 s` 处的长元音或连读词劈成两半，编码器内部无法跨块互看，需依赖下游大语言模型主干拼接相邻块来修补跨界语义。

---

<a name="sec-5-7"></a>

## 5.7 连续编码器出口速率预算与下游接口模长校准预览

<a name="sec-5-7-1"></a>

### 5.7.1 出口速率压缩与 10 分钟音频显存总账（接口完整推导详见第 18 章）

连续音频编码器吐出特征序列 $\mathbf{H}_a \in \mathbb{R}^{B \times T' \times d_a}$ 后，若直接送入大语言模型前缀，总序列长度为 $L_{\mathrm{tot}} = T' + L_{\mathrm{txt}}$。按式 `(5-9)` 算清一笔硬核显存账：在 32 层、GQA $n_{\mathrm{kv}} = 8$、$d_k = 128$、BF16（单 token 占 `128 KiB`）主干上，一段 `10 min`（`600 s`）录音配 `128` 文本提示，若直接保留 `50 Hz`（`30,000` 步），主干自注意力 KV 缓存高达 **`3,766.0 MiB`**，配对数达 `9.08 × 10⁸`。将前缀帧率再压缩 $r$ 倍后，主干 KV 缓存呈线性缩减 $r\times$、二次自注意力配对呈平方缩减 $r^{2}\times$：

$$
\frac{\mathrm{KV}_{\mathrm{raw}}}{\mathrm{KV}_{r}}
= \frac{T' + L_{\mathrm{txt}}}{T'/r + L_{\mathrm{txt}}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r,
\qquad
\frac{\mathcal{C}_{\mathrm{raw}}}{\mathcal{C}_{r}}
= \frac{(T' + L_{\mathrm{txt}})^{2}}{(T'/r + L_{\mathrm{txt}})^{2}} \xrightarrow{T' \gg L_{\mathrm{txt}}} r^{2}
\tag{5-26}
$$

> **符号速译**：$T'$ 为原始 `50 Hz` 编码器输出帧数，$L_{\mathrm{txt}}$ 为文本提示长度，$r$ 为出口时间压缩倍率。压缩 `4×`（至 `12.5 Hz`）换来约 `15.6×` 自注意力配对节省与 `953.5 MiB` 主干 KV；压缩 `8×`（至 `6.25 Hz`）进一步压至 `484.8 MiB` 与 `60.4×` 配对节省。

工业界在编码器出口演化出五类速率压缩路线，分别对应定速拼接、自适应软积分、查询摘要与外置交叉注入（完整数学公式与源码走读分别详见第 10 章与第 18 章）：

| 出口压缩路线 | 代表工作（出处见延伸阅读） | 10 分钟音频步数 / 等效速率 | 主干自注意力 KV（`MiB`） | 核心工程取舍 |
|---|---|---|---:|---|
| 1. **帧堆叠 MLP**（`r=4 / r=8`） | SLAM-ASR、Voxtral Realtime | `7,500`（`12.5 Hz`）/ `3,750`（`6.25 Hz`） | `953.5` / `484.8` | 零信息丢弃、访存规则，适合实时交互 |
| 2. **因果步幅 Conv1D**（`s=4`） | 流式语音前缀接口 | `7,500`（`12.5 Hz`） | `953.5` | 核宽大于步长平滑过渡，保住短辅音边界 |
| 3. **窗口级 Q-Former**（详见第 18 章） | BLIP-2、SALMONN | `1,765`（`2.94 Hz`） | `236.6` | 算力压缩超 `250×`，但弱化细粒度时间戳 |
| 4. **自适应软积分 CIF**（详见第 10 章） | CIF、X-LLM C-Former | `~2,100`（`~3.5 Hz`） | `278.5` | 静音少发步、快语速加密，需配合数量损失 |
| 5. **外置门控交叉注意**（详见第 18 章） | Flamingo、Audio Flamingo 1–2 | `0` 前缀（另常驻 `234.4 MiB` 交叉 KV） | `250.4` | 消除音频自平方项，但限制深层多跳交互 |

值得留意的是，Audio Flamingo 3 最终放弃外置门控交叉注意力而回归简洁 MLP 前缀，正是为了释放编码器特征在大语言模型全部深层里的双向推理交互上限。下图直观汇总这五类出口拓扑及其算力节省曲线：

![图97 五类连续音频编码器到 LLM 的跨模态适配器拓扑对比](../figures/fig97_concept_five_adapters.png)

*图 97 将五类出口压缩路径锚定在同一段 `10 s`（`500` 帧 `50 Hz`）编码器输出上：帧堆叠与步幅卷积定速压至 `125` 步，窗口查询重采样与自适应软积分进一步压至约 `25～30` 步，外置交叉注意力则以零前缀 token 注入深层（详细推导与源码走读分别详见第 10 章与第 18 章）。*

![图 5-SVG-3 软积分水位与固定步幅多级帧率压缩对照示意图](../figures/svg/svg_ch02_cif_waterlevel.svg)

*图 5-SVG-3 直观对比定速下采样（`125` 步）与自适应跳过静音软积分压缩（`~25` 步，CIF 完整水位积分与数量损失推导详见第 10 章）在长停顿语音上的步数差异。*

![图12 每分钟音频下七种前缀投影方案的 token 压缩量与相对 50 Hz 原始序列的二次自注意力算力节省倍率](../figures/fig12_ch02_projector_compression.png)

*图 12 量化展示不同前缀压缩倍率对应的平方级自注意力算力节省：`4×` 省 `16×`、`8×` 省 `64×`，更高压缩比则以牺牲逐帧细粒度时间戳为代价。*

<a name="sec-5-7-2"></a>

### 5.7.2 Pre-RMSNorm 残差主干模长校准：残差主导与梯度倒数律

把随机初始化的线性投影直接拼到冻结的现代 Pre-RMSNorm 主干（Xiong et al., ICML 2020）词嵌入后，训练早期常出现损失横盘不降。**这一现象并非因为“入口太大导致第一层 Softmax 溢出”**——因为 §5.1.2 的 `Pre-RMSNorm` 会把送进注意力的向量强行拉回单位均方根。真正暗中锁死训练的两个几何机理，全由 §5.1.2 学过的 `RMSNorm` 性质直接推出：

$$
\mathbf{h}^{(l+1)} = \mathbf{h}^{(l)} + \mathcal{F}_l\!\left(\operatorname{RMSNorm}\!\left(\mathbf{h}^{(l)}\right)\right),
\qquad
\frac{\left\|\Delta \mathbf{h}^{(l)}\right\|_2}{\left\|\mathbf{h}^{(0)}\right\|_2}
\approx \frac{\sigma_{\mathrm{txt}}}{\left\|\mathbf{z}_a\right\|_2 / \sqrt{d_{\mathrm{llm}}}}
\tag{5-27}
$$

$$
\frac{\partial \operatorname{RMSNorm}(\mathbf{x})}{\partial \mathbf{x}}
= \frac{1}{\operatorname{RMS}(\mathbf{x})}\,\mathrm{diag}(\boldsymbol{\gamma})\!\left(\mathbf{I} - \frac{\mathbf{x}\mathbf{x}^{\top}}{\|\mathbf{x}\|_2^{2}}\right)
\implies
\left\|\nabla_{\mathbf{x}}\mathcal{L}_{\mathrm{sub}}\right\|_2 \propto \frac{1}{\operatorname{RMS}(\mathbf{x})}
\tag{5-28}
$$

> **符号速译与 15 秒反比心算**：$\mathbf{h}^{(l)}$ 为第 $l$ 层残差主干向量，$\sigma_{\mathrm{txt}}$ 为目标语言模型词嵌入均方根（典型 `0.02～0.08`），$\mathbf{z}_a$ 为音频出口投影向量。其一，**残差主导效应**：若未校准音频特征均方根高达 `0.80`（比 $\sigma_{\mathrm{txt}} = 0.04$ 大 `20×`），主干每层按文本尺度产生的增量 `0.04` 加回残差主干时相对扰动不足 `5%`，音频特征像铁柱一样僵直透传。其二，**反向梯度倒数律**：由于 `RMSNorm` 是零次齐次函数，雅可比范数严格反比于 $\operatorname{RMS}(\mathbf{x})$——入口大 `20×` 会让回传音频路的梯度同步**缩水 `20×`**；反过来若入口初始化过小 `10×`，回传梯度瞬间**暴力放大 `10×`** 引发权重飞出！

![图 5-SVG-4 出口速率压缩拓扑与 Pre-RMSNorm 残差主干模长校准几何机理](../figures/svg/svg_v3_v1_05_adapters_norm_calib.svg)

*图 5-SVG-4 左侧汇总出口压缩路线，右侧解剖 Pre-RMSNorm 残差模长校准：在投影末端显式追加一层无偏置 `RMSNorm` 与初始化为 $\sigma_{\mathrm{txt}}$ 的可学习缩放标量，将音频与文本入口 RMS 比值稳锁在 `0.8×～1.25×` 绿带内，即可一次根治残差僵直与梯度失衡。*

---

<a name="sec-5-8"></a>

## 5.8 失效边界总账、五大连续编码器选型矩阵与配套习题

<a name="sec-5-8-1"></a>

### 5.8.1 本章算子与五大连续编码器失效边界总账

| 模块 / 编码器 | 一句话可证伪失效边界 | 工程排查与补救措施 |
|---|---|---|
| **Softmax 与归一化** | 未减行最大值在 `FP16` 下打分超 `11.09` 即上溢；流式短块用 `BN` 统计量漂移；纯 `LN/RMSNorm` 将静音底噪 `[0.002, 0.002]` 拉满至 `[1, 1]` | 严格按式 `(5-1)` 减行最大值且先掩码再规约；流式卷积改 `LN/GN`；需保能量选 `BiasNorm` |
| **伪因果卷积与 `rel_shift`** | 3 层 `(k=3,s=2)` 误设居中即偷看未来 `70 ms`；流式 `RelPosMHSA` 漏传动态缓存偏移 $L_{\mathrm{hist}}$ 在 `G08` 令误差飙升至 `1.2104` | 全链左填 $d(k-1)$ 右填 `0`；核验 `shift_start = L_k - L_q - L_hist` 并用单测篡改未来帧验伪 |
| **Conformer / FastConformer** | 原版 `ConvMod` $K_c=31$ 对称填充泄漏 `15` 帧；18 层 `12.5 Hz` 每层放开 $L_{\mathrm{right}}=2$ 帧算法等待即膨胀至 `3,200 ms` | 流式锁死 $L_{\mathrm{right}}=0$ + 双环形缓存（`cache_last_channel/time`），实现 `1.33e-15` 训推等价 |
| **E-Branchformer 与 Zipformer** | E-Branchformer 双 Conv-Cache 端侧流式内存偏重；Zipformer 流式块长受谷底 `6.25 Hz` 制约须为 `160 ms` 整数倍 | 低延迟超轻量流式优先 FastConformer；吞吐/精度优先选 Zipformer 或离线 E-Branchformer |
| **Moonshine 与 AuT 动态窗** | Moonshine 无内置帧级环缓且超长句 RoPE 外推退化；AuT 在 $W=1\ \mathrm{s}$ 硬块界可能劈裂跨秒连读词，且用稠密掩码会丧失线性收益 | Moonshine 配合 VAD 切句用于短句端侧；AuT 务必走 `flash_attn_varlen_func` 的 `cu_seqlens` 变长核 |
| **未校准出口模长** | 音频投影入口均方根偏离 $\sigma_{\mathrm{txt}}$ 达 `20×` 会同时诱发残差主干僵直透传与回传梯度缩水 `20×` | 投影末端强制追加 `RMSNorm` + $\sigma_{\mathrm{txt}}$ 初始化标量，监控入口 RMS 比落于 `0.8×～1.25×` |

<a name="sec-5-8-2"></a>

### 5.8.2 五大连续声学编码器工程选型矩阵

| 目标业务场景 | 推荐连续声学编码器主干 | 输出帧率 / 延迟特征 | 核心工程权衡 |
|---|---|---|---|
| **超低延迟流式语音识别** | **Cache-Aware FastConformer** | `12.5 Hz`（`80 ms` 步移），$L_{\mathrm{right}}=0$ 锁死单块等待 | `8×` 深度可分离提速 `2.4×`，双环形缓存机器精度等价，部署最省心 |
| **高吞吐多分辨率离线/流式转写** | **Zipformer**（6 栈 U-Net） | 输出 `25 Hz`（谷底 `6.25 Hz`），流式块为 `160 ms` 倍数 | 一次 $QK^\top$ 三用 + `BiasNorm` + `ScaledAdam`，精度-吞吐帕累托极优 |
| **极高离线精度与科研强基线** | **E-Branchformer** | `25 Hz`（4× 降采样） | 并行 `cgMLP + RelPosMHSA` 梯度最稳，但参数与流式缓存高于 FastConformer |
| **端侧短指令极速转录** | **Moonshine**（1D RoPE 变长） | `~41.7 Hz` 变长，无 30 s 补零 | 短句比 Whisper 提速 `~5×`、模型极轻（`27M/61M`），配 VAD 切句落地极快 |
| **实时全模态交互与超长视听理解** | **Qwen3 / Qwen3.5-Omni AuT** | `12.5 Hz`（v1/v2）或 **`6.25 Hz`**（v3），$W \in [1\ \mathrm{s}, 8\ \mathrm{s}]$ | `20M–40M h` 全域听觉预训练，`cu_seqlens` 单权重统一流式与离线 |

> **接力棒 → 第 6 章与第 8 章**：至此，我们已经从零基础神经网络基石一路打通到五大现代连续声学编码器主干。但连续声学向量只擅长“听声理解”，若想让大模型像处理文本 token 一样把声音离散化、低码率压缩并双向生成，下一站[第 6 章 · 离散量化数学与神经音频编解码器（上）](06_discrete-quantization-neural-codecs-part1.md)将系统剖析离散向量量化与残差码本的核心机制；而如何不靠千万小时人工转写标签、直接从无标注纯音频海洋中自监督学习通用听觉表征，详见第 8 章（[自监督语音与通用音频表征学习](08_ssl-jepa-sylber-unified-encoders.md)）。

---

### 本章配套习题题干（E05-01 ～ E05-08）

> 下列 8 道分阶练习覆盖本章上下两半部的核心推导与张量账本，配套零 GPU 参考实现见 [`codes/kernels/g08_cache_aware_chunk_attn.py`](../codes/kernels/g08_cache_aware_chunk_attn.py)，基础题分步解析收录于独立习题册。

- <a id="q-e05-01"></a>**E05-01（★☆☆ · 四级卷积感受野与 Whisper 30 秒补零浪费核算）**：依据式 `(5-12)`～`(5-14)`，手工推导 `Qwen3.5-Omni AuT` 入口 4 层 `(k=3, s=2, d=1)` 二维梅尔卷积（`16 kHz`, $N_{\mathrm{win}}=400, H=160$）的时间累积步长、梅尔视野 $R_{\mathrm{mel}}$、折合原始波形视野 $R_{\mathrm{wav}}$ 与居中填充前瞻帧数；再按式 `(5-15)` 计算 `Whisper` 30 秒固定窗在 `1.5 s` 与 `6.0 s` 语音上的线性与注意力浪费比。
- <a id="q-e05-02"></a>**E05-02（★★☆ · Conformer `ConvMod` 六步张量形状与因果改造）**：设输入张量形状为 `(B=4, T=125, D=512)`，逐一写出式 `(5-17)` 六步运算的输出形状与参数量；解释为何流式部署必须将 $K_c = 9$ 的 `DWConv1D` 改为左填 `8` 右填 `0`，以及为何需用 `LayerNorm` 替代 `BatchNorm` 并保留块尾 `LayerNorm`。
- <a id="q-e05-03"></a>**E05-03（★★☆ · `G08` 多层右看延迟膨胀与双环形缓存机器精度复验）**：依据式 `(5-19)` 计算 `24` 层 `12.5 Hz` FastConformer 在主块 $L_{\mathrm{chunk}} = 4$ 帧下，分别取 $L_{\mathrm{right}} \in \{0, 1, 2\}$ 时的整网算法等待时长；运行 `codes/kernels/g08_cache_aware_chunk_attn.py` 在非整除长度 $T = 37$ 上验证 `max_abs_diff < 1e-12`，再开启 `wrong_offset=True` 观察漏减 $L_{\mathrm{hist}}$ 如何引发误差爆炸。
- <a id="q-e05-04"></a>**E05-04（★★☆ · Zipformer `BiasNorm` 能量保留与 `SwooshR` 渐近斜率）**：依据式 `(5-22)`，设 $\mathbf{b} = [-2, -2], \gamma = 0$，对比静音帧 `[0.004, 0.004]`、轻声帧 `[1, 1]` 与强元音帧 `[4, 4]` 在 `RMSNorm` 与 `BiasNorm` 下的输出及模长；再对式 `(5-23)` 求导，验证 $\operatorname{SwooshR}(0) = 0$ 与两端渐近斜率 `-0.08` / `+0.92`。
- <a id="q-e05-05"></a>**E05-05（★★☆ · AuT 动态块对角算力账与变长 `cu_seqlens` 对比）**：对比一段 `10 min`（`600 s`）录音在第三代 `6.25 Hz` AuT 中分别以 $W = 1\ \mathrm{s}$、$W = 8\ \mathrm{s}$ 块对角窗口与全序列双向注意力的单层配对数差异；说明使用 `cu_seqlens` 变长拼接相较于稠密 `(T, T)` 掩码在显存与计算上的两重收益（自适应软积分水位走查详见第 10 章配套习题）。
- <a id="q-e05-06"></a>**E05-06（★★★ · Pre-RMSNorm 残差模长校准与梯度倒数律）**：结合式 `(5-27)` 与式 `(5-28)`，定量说明当冻结 8B 语言主干词嵌入均方根为 $\sigma_{\mathrm{txt}} = 0.035$ 而未校准音频出口均方根为 `0.70` 时，浅层残差相对增量与回传梯度分别发生何种倍数畸变；写出末端 `RMSNorm + 可学习标量` 校准初始化伪代码。
- <a id="q-e05-07"></a>**E05-07（★★☆ · 数值稳定 Softmax、GQA 显存账与四步 `rel_shift` 手算）**：对 `FP16` 下的打分行 `[12.0, 15.0, 11.0]` 手算直接指数上溢与减最大值稳定 Softmax 结果；按式 `(5-9)` 核算 28 层、`n_q = 28, n_kv = 4, d_k = 128`、BF16 架构相比 MHA 的 KV 缓存压缩比；并仿照 §5.2.3 手工写出 $L_q = 2, L_{\mathrm{hist}} = 2, L_k = 4$ 流式块经 `pad → reshape → slice → slice` 四步复原相对距离矩阵 `[+2, +1, 0, -1; +3, +2, +1, 0]` 的完整中间张量。
- <a id="q-e05-08"></a>**E05-08（★★★ · 五大编码器选型与因果空洞卷积对比设计）**：针对某离线转写与实时语音助手双轨业务（短指令均长 `2.2 s`，会议长录音达 `45 min`），对比 `FastConformer`、`E-Branchformer`、`Zipformer`、`Moonshine` 与 `Qwen3.5-Omni AuT` 在入口步长、缓存形态、首包延迟与长句显存上的量化差异，并设计一组 4 层因果空洞卷积（$k = 3, d_l = 2^{l-1}$）核算其总左填充与精确波形感受野。

---

## 延伸阅读

1. **神经网络基础算子、归一化、注意力与位置编码**：Ioffe, S. & Szegedy, C. (2015), *Batch Normalization*, ICML 2015; Ba, J. L. et al. (2016), *Layer Normalization*; Ulyanov, D. et al. (2016), *Instance Normalization*; Wu, Y. & He, K. (2018), *Group Normalization*, ECCV 2018; Zhang, B. & Sennrich, R. (2019), *Root Mean Square Layer Normalization (RMSNorm)*, NeurIPS 2019; Xiong, R. et al. (2020), *On Layer Normalization in the Transformer Architecture*, ICML 2020; Howard, A. G. et al. (2017), *MobileNets: Efficient Convolutional Neural Networks*; van den Oord, A. et al. (2016), *WaveNet: A Generative Model for Raw Audio*; Dauphin, Y. N. et al. (2017), *Language Modeling with Gated Convolutional Networks*, ICML 2017; Hendrycks, D. & Gimpel, K. (2016), *Gaussian Error Linear Units (GELUs)*; Ramachandran, P. et al. (2017), *Searching for Activation Functions (Swish)*; Shazeer, N. (2020), *GLU Variants Improve Transformer (SwiGLU)*; Vaswani, A. et al. (2017), *Attention Is All You Need*, NeurIPS 2017; Ainslie, J. et al. (2023), *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, EMNLP 2023; Su, J. et al. (2021), *RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE)*; Dai, Z. et al. (2019), *Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context*, ACL 2019。
2. **Conformer、FastConformer、E-Branchformer 与 Zipformer 主干**：Gulati, A. et al. (2020), *Conformer: Convolution-augmented Transformer for Speech Recognition* ([arXiv:2005.08100](https://arxiv.org/abs/2005.08100)); Rekesh, D. et al. (2023), *Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition* ([arXiv:2305.05084](https://arxiv.org/abs/2305.05084)); Noroozi, V. et al. (2023), *Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition* ([arXiv:2312.17279](https://arxiv.org/abs/2312.17279)); Kim, K. et al. (2022), *E-Branchformer: Branchformer with Enhanced Merging for Speech Recognition* ([arXiv:2210.00077](https://arxiv.org/abs/2210.00077)); Yao, Z. et al. (2024), *Zipformer: A faster and better encoder for automatic speech recognition*, ICLR 2024 ([arXiv:2310.11230](https://arxiv.org/abs/2310.11230)); Sekoyan, N. et al. (2025), *Canary-1B-v2 & Parakeet-TDT-0.6B-v3* ([arXiv:2509.14128](https://arxiv.org/abs/2509.14128))。
3. **固定窗对照、全频切块、原生变长编码器与 FlashAttention 核**：Radford, A. et al. (2022), *Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); FunAudioLLM / Alibaba (2024), *SenseVoice* ([arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); Mistral AI (2026), *Voxtral Realtime* ([arXiv:2602.11298](https://arxiv.org/abs/2602.11298)); Jeffries, N. et al. (2024), *Moonshine: Speech Recognition for Live Transcription and Voice Commands* ([arXiv:2410.15608](https://arxiv.org/abs/2410.15608)); *Full Frequency Temporal Patching (FFTP)* (2025) ([arXiv:2508.21243](https://arxiv.org/abs/2508.21243)); Dao, T. et al. (2022–2024), *FlashAttention / FlashAttention-2 / FlashAttention-3* ([arXiv:2205.14135](https://arxiv.org/abs/2205.14135), [arXiv:2307.08691](https://arxiv.org/abs/2307.08691), [arXiv:2407.08608](https://arxiv.org/abs/2407.08608)); Xu, J. et al. / Qwen Team (2025), *Qwen3-Omni Technical Report* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Qwen Team (2026), *Qwen3-ASR Technical Report* ([arXiv:2601.21337](https://arxiv.org/abs/2601.21337)); Qwen Team (2026), *Qwen3.5-Omni Technical Report* ([arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Qwen Team (2026), *Qwen3.8-Omni: Towards Native Omni-Modal Agents* ([arXiv:2609.25611](https://arxiv.org/abs/2609.25611))。
4. **出口速率压缩与跨模态接口延伸**：Dong, L. & Xu, B. (2020), *CIF: Continuous Integrate-and-Fire for End-to-End Speech Recognition* ([arXiv:1905.11235](https://arxiv.org/abs/1905.11235)); Alayrac, J.-B. et al. (2022), *Flamingo* ([arXiv:2204.14198](https://arxiv.org/abs/2204.14198)); Li, J. et al. (2023), *BLIP-2* ([arXiv:2301.12597](https://arxiv.org/abs/2301.12597)); Chen, F. et al. (2023), *X-LLM* ([arXiv:2305.04160](https://arxiv.org/abs/2305.04160)); Tang, C. et al. (2024), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Ma, Z. et al. (2024), *SLAM-ASR* ([arXiv:2402.08846](https://arxiv.org/abs/2402.08846)); Kong, Z. / Goel, S. et al. (2024–2025), *Audio Flamingo 1–3* ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128))。
