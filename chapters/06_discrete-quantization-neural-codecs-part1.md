# 第 6 章 · 离散音频量化数学基石与神经音频 Codec（上）：失真边界、抗坍缩与超低帧率极限

🌐 **简体中文** ｜ [English](../chapters_en/06_discrete-quantization-neural-codecs-part1.md)

> **卷一中枢定位与阅读导航**：[第 5 章](05_neural-bridge-continuous-encoders.md)构建了面向理解任务的连续声学编码器主干；本章正式跨入**离散音频量化与神经音频编解码器（Neural Audio Codec）**的数学基石（上篇）。全章围绕一条核心工程主线——**如何在极低比特率与超低帧率下既不塌缩码本、又不丢失人声谐波与声调**——依次掰碎拆解：**率失真与比特率三维铁三角及 `6.25 Hz` 极限（§6.1）、多分辨率感知损失与对抗判别器及梯度均衡器（§6.2）、VQ-VAE/STE 几何误差反例与码本坍缩五大解法（§6.3）、RVQ/并行 Split-RVQ/FSQ/LFQ/BSQ 多码本与无码本全家桶（§6.4）**。
>
> - **跨章边界与精准分流**：本章聚焦离散量化算法、损失函数、梯度流与拓扑解耦底理；四代 14+ 款主力 Codec 全栈参数解剖与全频带连续 Audio-VAE [详见第 7 章](07_four-gen-codecs-and-audio-vae.md)；语义蒸馏所依赖的自监督教师预训练机理[详见第 8 章](08_ssl-jepa-sylber-unified-encoders.md)；多码本自回归调度[详见第 18 章](18_omni-backbone-multicodebook-tmrope.md)与[第 37 章](37_full-duplex-parallel-dualstream-moshi.md)；下游可插拔发声接口、前 TTS 文本卫生、Griffin-Lim 相位重建与独立流式神经声码器统一归口[详见第 34 章](34_pluggable-talker-text-frontend-vocoders.md)。
> - **双人群分流（`Skip-to-Delta`）**：已掌握 VQ-VAE 与基础 RVQ 的语音算法工程师，可速览 `§6.1.1` 与 `§6.3.1` 前半部分，重点精算 `§6.2.3` 的 EnCodec 梯度均衡器、`§6.3.1` 的 `$1/4$ vs $3/8$` STE 偏差反例、`§6.3.3–§6.3.5` 的 DAC 超球面证明/SimVQ/Rotation Trick 以及 `§6.4.2` 的并行 Split-RVQ 源码真值；纯文本大语言模型或后端工程师建议按顺序通读并跟着手算每节的 2D/整数微算例。
> - **前置自检（3 问）**：① STFT 窗长与时频不确定性为何存在矛盾（[第 2 章](02_audio-io-physics-classical-features.md)）？② 因果卷积与缓存注意力如何把 `16～24 kHz` 波形压成低帧率连续向量（[第 5 章](05_neural-bridge-continuous-encoders.md)）？③ 音频序列过长为何会在自注意力层引发二次方算力墙（[第 1 章](01_problem-definition.md)）？
> - **时间预算**：速览量化家族与拓扑图谱 **30 分钟** ｜ 逐式精读与纸笔手算 **70 分钟** ｜ 实跑 `G24`、`toy02`/`toy03`、Lab 1 与 11 段真实音频盲听 **35 分钟**。
> - **代码核与交互联动**：绑定纯 NumPy 算法核 [`codes/kernels/g24_vq_ste_ema_fsq.py`](../codes/kernels/g24_vq_ste_ema_fsq.py)，联动微玩具 [`toy02_rvq_metal.py`](../codes/toys/toy02_rvq_metal.py) 与 [`toy03_tonal_collapse.py`](../codes/toys/toy03_tonal_collapse.py)、[Lab 1 真实 RVQ/FSQ 量化与梅尔失真实验室](../assets/readme/lab/lab01_mel_rvq_codec.html) 以及 11 段官方实录真声对照。

在推第一条公式之前，先用 40 秒把离散量化的三大核心现象听进耳朵里。**试听前请将耳机或扬声器音量调低至舒适档位**。下面三组真实音频分别揭示了本章要攻克的三个数学难题：① 在 `§6.1.1` 听 `EnCodec 48 kHz` 立体声从原声压到 `12 kbps` 再压到 `3 kbps`，体会**比特率预算与高频失真**的物理权衡；② 在 `§6.1.2` 听 `rb_m2` 跨模型真实解码阶梯对照（从普通话四声未量化参考、SpeechTokenizer RVQ-1 语义层、DualCodec 12 Hz 6 码本到 EnCodec 48 kHz 高保真与 FlexiCodec 6 Hz 单码本极限压缩），配合图 6-3 与 `toy02`/`toy03` 仿真体会**超低帧率与低码率对音色、声调与清擦音的制约**；③ 在 `§6.4.2` 听 `SpeechTokenizer` 的三轨实测样本（原声 vs 仅保留第 1 层语义码 vs 仅保留第 2～8 层声学残差），亲耳验证**“说了什么词”与“谁在用什么音色说”如何在离散空间里被剥离**。

> **最小操作指标盒（完整协议与四条音频评测红线详见[第 49 章](49_eval-first-principles-metrics-derivations.md)）**
>
> - **主观与客观音质边界**：跨独立听测面板的绝对平均意见分不可直接相减，仅限同组盲听或相对差值对比；PESQ、STOI 与神经感知代理分仅作工程诊断参考，不等同于真人盲听。
> - **比特率与实时口径**：编解码比特率一律采用十进制 `bps / kbps`，模型显存采用二进制 `KiB / MiB / GiB`；因果流式 Codec 必须同时标明帧率 $f_r$、单帧物理攒帧下界 $1000/f_r$（`ms`）与算法前瞻帧数。
> - **中文与擦音伪影探针**：任何低码率量化方案在检查整体信噪比的同时，都必须同步核查普通话四声基频 $f_0$ 轮廓以及 `4～8 kHz` 高频清擦音是否出现金属嗡鸣或抹平。

### 本章核心符号速查

| 符号 | 含义与物理直觉 | 首次出现 |
|---|---|---|
| $R,\ Q,\ f_r,\ K$ | 总比特率（`bps/kbps`）、码本层数、离散帧率（`Hz`）与单层码本规模 | §6.1.1 |
| $T_{\mathrm{frame}},\ \rho_{\mathrm{VFR}}$ | 单帧物理攒帧下界 $1000/f_r$（`ms`）与变帧率序列压缩比 | §6.1.2 |
| $\mathbf{S}_m,\ \hat{\mathbf{S}}_m,\ \mathcal{L}_{\mathrm{sc}}^{(m)},\ \mathcal{L}_{\mathrm{mag}}^{(m)}$ | 第 $m$ 尺度真实/重建 STFT 幅度谱、线性谱收敛项与对数幅度 $L_1$ 项 | §6.2.1 |
| $p,\ \mathbf{g}_i,\ v_i^{(s)},\ R_{\mathrm{ref}}$ | 多周期判别器质数周期、第 $i$ 路原始梯度、梯度模长 EMA 与均衡参考尺度 | §6.2.2 |
| $\mathbf{z}_{e,t},\ \mathbf{e}_k,\ \mathbf{z}_{q,t},\ \beta_{\mathrm{cmt}}$ | 第 $t$ 帧编码器连续向量、第 $k$ 号码字、最近邻量化向量与承诺权重 | §6.3.1 |
| $N_k^{(s)},\ \mathbf{m}_k^{(s)},\ \gamma,\ \tau_{\mathrm{dead}}$ | EMA 平滑累计计数、平滑特征和、衰减系数与死码复活门槛 | §6.3.2 |
| $d_{\mathrm{code}},\ \tilde{\mathbf{C}}=\mathbf{C}\mathbf{W},\ \mathbf{R}$ | DAC 低维投影维度、SimVQ 共享重参数化码本与 Householder 保角旋转阵 | §6.3.3 |
| $\mathbf{r}_q,\ \mathbf{Z}_{\mathrm{sem}},\ \mathbf{Z}_{\mathrm{ac}}$ | 第 $q$ 级残差向量、并行 Split-RVQ 语义分支向量与声学分支向量 | §6.4.1 |
| $L_j,\ h_j,\ d_j,\ q_j,\ \hat{\mathbf{u}}$ | FSQ 第 $j$ 维级数、半宽 $(L_j-1)/2$、非负格码、中心坐标与 BSQ 球面二值向量 | §6.4.3 |

---

<a name="sec-6-1"></a>

## 6.1 率失真理论与音频离散化瓶颈

[第 5 章](05_neural-bridge-continuous-encoders.md)展示了 Conformer、FastConformer 与 Zipformer 等连续声学编码器如何把 `16 kHz` 波形压缩成 `12.5～50 Hz` 的高维浮点特征流。对于“只听不说”的语音识别与理解任务，连续特征已经足够好用；可一旦系统需要**生成语音、把声音打包进统一词表做自回归建模，或以极低带宽在网络上传输音频**，连续浮点向量就会撞上两堵墙：第一，未压缩的 `24 kHz / 16-bit` 原始单声道 PCM 码率高达 `384 kbps`，哪怕经过编码器降采样到 `12.5 Hz × 512 维 × FP16`，每秒仍占 `102.4 kbps`，既不利于长程存储，也无法直接用交叉熵做离散概率采样；第二，连续特征上的均方误差回归容易把多模态分布平均成含糊不清的“平均声”。**神经音频编解码器（Neural Audio Codec）**正是为了打破这两堵墙而生：它用编码器把波形压进低帧率潜空间，再经离散量化器映射为紧凑整数索引，最后由解码器高保真还原回连续波形。

<a name="sec-6-1-1"></a>

### 6.1.1 率失真直觉与比特率三维铁三角

香农率失真理论给出了有损压缩的普适下界：给定声源分布与失真度量 $d(\mathbf{x}, \hat{\mathbf{x}})$，在允许平均失真不超过 $D$ 的前提下，所需的最小码率 $R(D) = \min_{p(\hat{\mathbf{x}}\mid \mathbf{x}):\,\mathbb{E}[d] \le D} I(\mathbf{x}; \hat{\mathbf{x}})$ 是一条严格单调非增的凸曲线。把这条抽象边界翻译成神经音频 Codec 的工程旋钮，决定压缩预算的只有三个离散参数——**码本层数 $Q$、每秒帧率 $f_r$（单位 `Hz`）与每层码本规模 $K$（或非均匀各层规模 $K_q$）**，构成比特率三维铁三角：

$$
R = Q \cdot f_r \cdot \log_2 K, \qquad R_{\mathrm{non\text{-}unif}} = f_r \sum_{q=1}^{Q} \log_2 K_q \tag{6-1}
$$

式中 $R$ 为均匀码本总比特率（十进制 `bps`，除以 `1,000` 得 `kbps`），$R_{\mathrm{non\text{-}unif}}$ 为非均匀各层码本总比特率，$f_r$ 为每秒输出的离散时间步数，$\log_2 K$ 与 $\log_2 K_q$ 为单层单步携带的比特数。三条边彼此强约束：想保住高音质（高 $R$）又想给下游大语言模型减负（低 $f_r$），就必须拉深 $Q$（带来多码本预测开销）或扩大 $K$（带来码本坍塌与大 Softmax 词表开销）；反过来，如果强行把 $Q$ 压成 `1` 且把 $f_r$ 压低，信息容量跌破临界点后，解码器就只能靠先验“脑补”缺失的声学细节。

下表用式 `(6-1)` 完整核算了工业界最具代表性的 **6 组比特率工作点**（从 `0.40 kbps` 极低码率语音到 `24.00 kbps` 透明重建档），每一行都可以用 5 秒心算精确复核：

| 工业工作点 | 帧率 $f_r$ | 层数 $Q$ | 单层词表 $K$（比特/步） | 精确算术核算 $Q \cdot f_r \cdot \log_2 K$ | 典型工程定位与声学表现边界 |
|---:|---:|---:|---:|---|---|
| **`0.40 kbps`** | `25.0 Hz` | `1` | `65,536`（`16 bit`） | $1 \times 25 \times 16 = \mathbf{400\ \mathrm{bps}}$ | 单码本极低码率语音压缩点（如 `25 Hz` 超大隐式网格）；语义清晰但细微呼吸、背景音与复杂和声显著简化 |
| **`1.10 kbps`** | `12.5 Hz` | `8` | `2,048`（`11 bit`） | $8 \times 12.5 \times 11 = \mathbf{1{,}100\ \mathrm{bps}}$ | 实时对话甜点（对应 Mimi `8-cb` 档，整机参数[详见第 7 章](07_four-gen-codecs-and-audio-vae.md)）；`24 kHz` 人声自然可懂，兼顾超短序列与音色保真 |
| **`1.50 kbps`** | `75.0 Hz` | `2` | `1,024`（`10 bit`） | $2 \times 75 \times 10 = \mathbf{1{,}500\ \mathrm{bps}}$ | `EnCodec 24 kHz` 最低通话档；高帧率锁住时间节奏，但仅 2 层残差下高频清擦音略显发闷 |
| **`3.00 kbps`** | `75.0 Hz` | `4` | `1,024`（`10 bit`） | $4 \times 75 \times 10 = \mathbf{3{,}000\ \mathrm{bps}}$ | `SoundStream` / `EnCodec 24 kHz` 实用语音档；单人干净朗读接近透明，立体声复杂乐器仍可见高频涂抹 |
| **`6.00 kbps`** | `75.0 Hz` | `8` | `1,024`（`10 bit`） | $8 \times 75 \times 10 = \mathbf{6{,}000\ \mathrm{bps}}$ | `EnCodec 24 kHz` 8 码本高保真档（另对照 `SoundStream` `50 Hz × 12 × 10 bit = 6,000 bps`）；宽带语音与一般音乐高频通透 |
| **`24.00 kbps`** | `75.0 Hz` | `32` | `1,024`（`10 bit`） | $32 \times 75 \times 10 = \mathbf{24{,}000\ \mathrm{bps}}$ | `EnCodec 24 kHz` / `DAC 24 kHz` 32 码本透明档；瞬态打击乐、泛音尾韵与多声道空间定位高度还原 |

![图 6-1：LibriSpeech test-clean 上神经音频编解码器的离散比特率与客观重建质量（PESQ-WB）帕累托前沿对照](../figures/fig17_ch03_codec_bitrate_pesq_pareto.png)

*图 6-1 在 LibriSpeech test-clean 上把 18 组代表性神经音频 Codec 落到率失真平面上，区分因果流式、离线非流式与非均匀码本配置并绘出 4 点帕累托前沿，直观展示压缩码率与客观重建清晰度之间的凸权衡边界。*

理论数字不如耳朵诚实。下方直接挂载 **`EnCodec 48 kHz` 立体声音乐官方真声对照**（3 段同源 `6.01 s` 双声道样本，来自 `assets/audio/v4_real/01_codec_vocoder/`；**试听前请调低音量**）。请依次播放原声参考、`3 kbps` 与 `12 kbps`，重点留意镲片高频泛音与乐器瞬态起音：

| 试听样本与播放器 | 码率档位与声学属性 | 逐段听辨焦点（`MANIFEST_V4_REAL.json` 实盘口径） |
|---|---|---|
| **原声参考**<br><audio controls preload="none" src="../assets/audio/v4_real/01_codec_vocoder/v4_01_encodec48_gt.ogg"></audio> | `48 kHz` 立体声原声参考<br>`6.01 s` / `RMS -26.11 dBFS` | 透明锚点：注意高频金属打击乐的清脆空气感、稳固的声像定位（左右声道相关度 `0.9947`）以及干净的乐句起止 |
| **EnCodec `3 kbps`**<br><audio controls preload="none" src="../assets/audio/v4_real/01_codec_vocoder/v4_01_encodec48_3kbps.ogg"></audio> | 低码率立体声重建（`3 kbps`）<br>`6.01 s` / `RMS -26.02 dBFS` | 率失真瓶颈初显：主旋律与节拍完整保留，但极高频镲片光泽软化，瞬态边沿出现轻微金属涂抹与窄带收缩 |
| **EnCodec `12 kbps`**<br><audio controls preload="none" src="../assets/audio/v4_real/01_codec_vocoder/v4_01_encodec48_12kbps.ogg"></audio> | 高码率立体声重建（`12 kbps`）<br>`6.01 s` / `RMS -26.03 dBFS` | 码率放宽 `4×` 后高频空气感与瞬态锐度大幅回归，听感高度逼近原声参考，直观印证式 `(6-1)` 的率失真爬坡收益 |

<a name="sec-6-1-2"></a>

### 6.1.2 `6.25 Hz` 超低帧率物理下界、训练切片伪影与可写性边界

在铁三角的三条边里，语音语言模型架构师最执着于压低的一条边是**帧率 $f_r$**。原因非常直接：把音频帧率压低 $k$ 倍，固定时长录音对应的序列长度缩为 $1/k$，自注意力矩阵的二次方计算量与键值缓存显存立刻大幅下降。然而，时间轴压缩同时撞上了两道完全不同性质的边界——**物理声学时间下界**与**训练管线切片伪影**：

$$
T_{\mathrm{frame}} = \frac{1000}{f_r}\ (\mathrm{ms}), \qquad
\frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2 \tag{6-2}
$$

式中 $T_{\mathrm{frame}}$ 为单帧对应的物理时长（也是因果编码端吐出第 1 个 Token 之前必须等齐的最小攒帧下界，单位 `ms`），$C_{\mathrm{attn}}(f_r)$ 为固定音频时长在帧率 $f_r$ 下的自注意力计算量。用 10 秒心算标定三个关键刻度：从 `50 Hz` 压到 `12.5 Hz`（缩 `4×`），自注意力算力骤降为 **`1/16`**，单帧时长从 `20 ms` 升至 **`80 ms`**；继续压到 `6.25 Hz`（缩 `8×`），算力骤降为 **`1/64`**，单帧时长拉长至 **`160 ms`**。

当帧长拉长到 **`160 ms`（`6.25 Hz`）**时，音频离散化在声学物理上立刻暴露出两类特征性失真。人类正常语速下，单个音素的平均持续时间仅约 **`60～100 ms`**（快速辅音塞音的爆破段甚至短至 `15～30 ms`）。当单帧窗口宽达 `160 ms` 时，绝大多数离散 Token 不得不同时横跨 `2` 个乃至 `3` 个音素边界：第一，塞音 `/p, t, k/` 的瞬态能量爆发与前后元音能量混在同一个码字里，导致**快速塞音爆破模糊、发软**；第二，普通话四声的基频 $f_0$ 拐点（例如上声三声先降后升、去声四声急降）往往在 `120～200 ms` 内完成快速转折，单 Token 若既要承载跨音素辅音又要编码急剧变化的基频斜率，在低比特率下极易发生**极低码率声调基频坍塌（Ultra-Low-Bitrate Tonal $f_0$ Collapse）**——二声、三声、四声集体向平直的一声拉平！

过去一段时间，社区在尝试把神经 Codec 继续下压到 `6.25 Hz` 以下时普遍遭遇重建断崖，因而一度认为 `6.25 Hz` 是不可逾越的信息论悬崖。然而 **`Probing Low Frame Rate Degradation in Neural Audio Codecs`**（`arXiv:2606.16969`）的严格消融实验揭示了被忽视的真相：**离线重建在 `6.25 Hz` 以下崩塌的主因并非香农容量极限，而是一场典型的训练切片伪影（training artifact）**。既有训练管线习惯按“固定音频秒数”（例如每条样本裁成 `1～2 s`）切分 batch：在 `50 Hz` 下，`2 s` 音频包含 `100` 个 Token，解码器上下文充裕；但帧率降到 `6.25 Hz` 时，`2 s` 只剩 `12` 个 Token，降到 `3.125 Hz` 更是仅剩 `6` 个 Token，解码器陷入严重上下文饥饿。只要将训练采样规则改为**“按固定 Token 数量定切片秒数”**（超低帧率时成比例拉长训练音频片段），离线重建质量便可平滑下探至 **`1.6～3.1 Hz`** 而不崩溃。

即便如此，实时流式对话依然无法越过式 `(6-2)` 的物理时钟红线：人类自然对话的轮次交接静默常在 `200 ms` 左右，端到端流式首响硬预算约 `320 ms`；在 `3.125 Hz` 下，编码器仅仅攒齐第 1 帧就要空等 **`320 ms`**（`1.56 Hz` 更达 `640 ms`），算法尚未推理就已耗光全部延迟预算。因此工程界形成了清晰分流：**实时全双工通话守住 `12.5 Hz`（或 `6.25～7.5 Hz`）甜点，离线长音频检索与归档才启用 `1.6～3.1 Hz` 极限帧率**。

![图 6-2：流式 6.25 Hz 物理攒帧下界与 arXiv:2606.16969 离线 1.6–3.1 Hz 突破边界对照](../figures/svg/svg_ch03_low_fps_cliff.svg)

*图 6-2 按线性毫秒坐标标出了不同帧率对应的单帧物理攒帧下界：橙线标注 `6.25 Hz`（`160 ms`）流式边界，红线标注 `320 ms` 实时首响红线；左侧高帧率区适合低延迟流式交互，右侧超低帧率区依赖固定 Token 数长切片训练服务于离线压缩与理解。*

另一条压低平均序列长度的路径是**变帧率合并（VFR）与声学 BPE**：将连续相同或高度相似的静默、长元音帧合并成单个游程单元（如 8 帧 `[a, a, a, a, b, c, c, d]` 压为 4 个单元），或迭代合并高频相邻码对，定义压缩比 $\rho_{\mathrm{VFR}} = T_{\mathrm{fixed}} / T_{\mathrm{VFR}}$ 与 $\rho_{\mathrm{BPE}} = L_{\mathrm{raw}} / L_{\mathrm{merged}}$。二者在离线长录音理解中能省下 `30%～50%` 序列长度，但搬进实时流式通道会引入**变长封口抖动**：编码器收到第 1 帧 `a` 时无法预知后面还有几帧 `a`，必须干等到第 5 帧 `b` 到达才能封口输出，将不可控的延迟抖动直接注入实时链路。此外，在面向语言模型生成验收 Codec 时必须牢记一条反直觉铁律——**高客观重建分（如 PESQ）不等于语言模型可写性（Writability）**：把码本逼向近似白噪声的最大熵分布虽能塞进更多重建细节，却会让相邻帧条件熵过高、破坏马尔可夫可预测性，导致自回归语言模型生成时频繁吞字和跳调。

下面直接通过仓内 **`rb_m2` 跨模型真实解码阶梯对照**（`assets/audio/real_bench/part2/`，共享导出增益 **`0.539225`**；**试听前请调低音量**），从真人普通话四声未量化锚点出发，依次试听不同码本层数与帧率档位的真实神经解码输出。各段原始许可按 `MANIFEST_REAL.json` 分别标注：`rb_m2_01` 为 `CC BY 3.0`，其余 4 段为各模型官方公开研究演示。

| 试听样本与播放器 | 真实模型档位与元数据（共享导出增益 `0.539225`） | 逐段听辨焦点（`MANIFEST_REAL.json` 实盘口径） |
|---|---|---|
| **未量化参考（`rb_m2_01`）**<br><audio controls preload="none" src="../assets/audio/real_bench/part2/rb_m2_01_rvq_ref_unquantized.ogg"></audio> | 真人普通话四声未量化参考（`4.45 s`）<br>`CC BY 3.0` / `24 kbps Opus` | 真人普通话四声调（`mā, má, mǎ, mà`）原声锚点：四声基频拐点分明，字头辅音与唇齿高频清脆 |
| **SpeechTokenizer `RVQ-1`（`rb_m2_02`）**<br><audio controls preload="none" src="../assets/audio/real_bench/part2/rb_m2_02_rvq_q1.ogg"></audio> | 仅保留第 1 语义码本真实解码（`3.76 s`）<br>官方公开研究演示 / `32 kbps Opus` | 仅留 `RVQ-1` 语义层：词句内容清晰可辨，但原说话人音色细节被大量剥离，直观感受语义-声学解耦 |
| **DualCodec `12 Hz 6-cb`（`rb_m2_04`）**<br><audio controls preload="none" src="../assets/audio/real_bench/part2/rb_m2_04_rvq_q4.ogg"></audio> | `12 Hz` 6 码本双流英文真实重建（`15.00 s`）<br>官方公开研究演示 / `32 kbps Opus` | `24 kHz` 低帧率多码本实盘重建：补齐多层声学残差后，连续英文语流的自然度与共振峰厚度显著抬升 |
| **EnCodec `48 kHz 12 kbps`（`rb_m2_05`）**<br><audio controls preload="none" src="../assets/audio/real_bench/part2/rb_m2_05_rvq_q8.ogg"></audio> | Meta EnCodec `48 kHz 12 kbps` 立体声音乐高保真（`6.00 s`）<br>官方公开研究演示 / `32 kbps Opus` | 满层多码本高码率重建：乐器泛音空气感与高频细节高度逼近透明参考，体现高码率率失真上限 |
| **FlexiCodec `6 Hz 1q`（`rb_m2_06`）**<br><audio controls preload="none" src="../assets/audio/real_bench/part2/rb_m2_06_rvq_tone_collapse_probe.ogg"></audio> | FlexiCodec `6 Hz` 单码本极限压缩真实输出（`8.88 s`）<br>官方公开研究演示 / `32 kbps Opus` | **超低帧率单码本极限对照**：帧率压至 `6 Hz` 档且仅用单码本时，直观听辨极低码率下的韵律平滑与细节退化 |

![图 6-3：普通话四声 /ma/ 基频轮廓在粗语义量化下的坍塌与细量化声调恢复对比](../figures/fig80_ch18_tonal_f0_collapse.png)

*图 6-3 在可控教学仿真语境下定量刻画了粗量化抹平汉语四声基频方差的物理过程（与上表跨模型真声阶梯互为印证）。实跑仓内 [`codes/toys/toy03_tonal_collapse.py`](../codes/toys/toy03_tonal_collapse.py)（`--verify`）测得教学仿真原始四声基频标准差 `f0_std = 45.3 Hz`，1 级粗量化压平后跌至接近 `0 Hz`，恢复至 16 级细量化后回升至 `44.8 Hz`；联动 [`codes/toys/toy02_rvq_metal.py`](../codes/toys/toy02_rvq_metal.py) 亦在可控教学仿真中实测 RVQ 从 1 层加深至 4 层可将重建 SNR 从 `8.19 dB` 抬升至 `23.72 dB`。*

---

<a name="sec-6-2"></a>

## 6.2 神经音频 Codec 重建损失、多尺度判别器与梯度均衡

看清了比特率与帧率的物理约束，接下来进入神经音频 Codec 训练的第一道硬关：**究竟用什么目标函数监督解码器，才能让重建波形既抓得住清脆的爆破瞬态，又守得住低频基频与无金属噪的相位连贯性？**

<a name="sec-6-2-1"></a>

### 6.2.1 时域 MSE 反相悖论、MR-STFT 与 DAC 7 尺度 Mel 损失

如果直接拿时域均方误差 $\frac{1}{N}\sum_{n=0}^{N-1}(x[n] - \hat{x}[n])^2$ 训练编解码器，会立刻撞上**反相悖论**：将一段纯正弦波反转符号变成 $\hat{x}[n] = -x[n]$，人耳对两者的听感完全一致，时域 MSE 却暴涨为原信号能量的 `4` 倍；反过来，人声里承担清晰度的高频清擦音 `/s, sh, f/` 能量常常不到全频段总能量的 `2%`，即使被解码器全部抹平，时域 MSE 也几乎毫无察觉，听起来却像隔着厚毯子含糊说话。

因此，第一代与第二代神经 Codec 统一转向频域构造**多分辨率短时谱损失（Multi-Resolution STFT Loss, MR-STFT）**。对第 $m \in \{1, \dots, M\}$ 组 FFT 窗长下的真实幅度谱 $\mathbf{S}_m$ 与重建幅度谱 $\hat{\mathbf{S}}_m$，同时捆绑**线性谱收敛项（Spectral Convergence）**与**对数幅度 $L_1$ 项**：

$$
\mathcal{L}_{\mathrm{sc}}^{(m)} = \frac{\|\mathbf{S}_m - \hat{\mathbf{S}}_m\|_F}{\|\mathbf{S}_m\|_F + \varepsilon}, \qquad
\mathcal{L}_{\mathrm{mag}}^{(m)} = \frac{1}{N_m}\left\|\ln(\mathbf{S}_m + \varepsilon) - \ln(\hat{\mathbf{S}}_m + \varepsilon)\right\|_1, \qquad
\mathcal{L}_{\mathrm{MR\text{-}STFT}} = \frac{1}{M}\sum_{m=1}^{M}\left(\mathcal{L}_{\mathrm{sc}}^{(m)} + \mathcal{L}_{\mathrm{mag}}^{(m)}\right) \tag{6-3}
$$

式中 $\|\cdot\|_F$ 为 Frobenius 范数，$N_m$ 为第 $m$ 尺度时频单元总数，$\varepsilon = 10^{-7}$ 用于防除零与对数发散。线性谱收敛项像“粗调旋钮”，优先压稳大能量基音和第一、第二共振峰；对数幅度项则把绝对差值转化为相对比值 $\ln(\mathbf{S}_m / \hat{\mathbf{S}}_m)$，专门放大微弱高频擦音的相对误差。

**15 秒纯整数心算**：设某帧仅含两个频点，真实幅度谱为 `[10, 2]`（`10` 是响亮基音，`2` 是微弱高频擦音）；重建谱保住了基音，却把擦音漏掉一半变成 `[10, 1]`。计算线性谱收敛项：分子为 `1`，分母为 $\sqrt{10^2 + 2^2} = \sqrt{104} \approx 10.2$，相对误差仅 **`0.098`**，线性项几乎视而不见；再算对数幅度 $L_1$ 项：基音差 `0`，擦音差 $|\ln 2 - \ln 1| = \ln 2 \approx 0.693$，两点均值高达 **`0.347`**，将高频失真权重放大了 **`3.5×`** 以上。

**DAC（Descript Audio Codec，`arXiv:2306.06546`）**进一步把多尺度频谱重建收敛到听觉感知更贴合的 **7 尺度多分辨率 Mel 重建损失**：

$$
\mathcal{L}_{\mathrm{mel}}^{(7)} = \sum_{m=1}^{7} \left\|\ln\!\left(\mathbf{M}_m(x) + \varepsilon\right) - \ln\!\left(\mathbf{M}_m(\hat{x}) + \varepsilon\right)\right\|_1 \tag{6-4}
$$

式中 $\mathbf{M}_m(\cdot)$ 表示第 $m$ 组短时窗口下的梅尔滤波器组幅度谱。这 7 组窗口从短到长按 2 的幂次横跨整整 6 个倍频程：**窗长 $N_m \in \{32, 64, 128, 256, 512, 1024, 2048\}$**，帧移统一取 $H_m = N_m / 4$（75% 重叠），配套梅尔通道数同步缩放为 **$\{5, 10, 20, 40, 80, 160, 320\}$**。为什么必须同时跨越这 7 个时间尺度，少掉两端都不行？根源就在[第 2 章](02_audio-io-physics-classical-features.md)的时频不确定性原理：

- **极短窗（`32 / 64` 样点，在 `44.1 kHz` 下仅 `0.73 / 1.45 ms`）**：频率分辨率很粗，但时间定位精准到亚毫秒级，专门死死盯住塞音爆破瞬间、拨弦起振以及拼接咔哒声；如果只用长窗，持续 `1 ms` 的瞬态会被整窗平均淹没，导致鼓点和辅音发软。
- **中等窗（`128 / 256 / 512` 样点，`2.9～11.6 ms`）**：覆盖快速音节过渡、清辅音擦音纹理与声道共振峰快速滑移。
- **极长窗（`1024 / 2048` 样点，`23.2 / 46.4 ms`）**：频率分辨率锐化至 **`21.5 Hz`**，能把男声低至 `85 Hz` 的基频 $f_0$ 与其 `170 Hz, 255 Hz` 窄带谐波根根分明地拆开；若缺少长窗监督，重建人声的低频基音就会糊成一团低闷嗡鸣。

<a name="sec-6-2-2"></a>

### 6.2.2 三大对抗判别器解剖：MPD、MSD 与 MS-STFTD

纯幅度谱损失（无论是 MR-STFT 还是 7 尺度 Mel）都有一个无法靠自身弥补的盲区：**它丢掉了复数相位角，且在低码率下倾向于输出所有可能波形的条件均值，引发挥之不去的过平滑金属嗡鸣**。为了强迫解码器生成锐利、相位自洽的真实波形，现代神经音频 Codec 联合部署了三大互补的对抗判别器（Multi-Period / Multi-Scale / Multi-Scale STFT Discriminators）：

1. **MPD（多周期判别器，Multi-Period Discriminator，`HiFi-GAN` `arXiv:2010.05646`）**：把一维波形 $\mathbf{x} \in \mathbb{R}^T$ 按固定周期 $p$ 折成高度 $\lceil T/p \rceil$、宽度 $p$ 的二维矩阵（末尾补零对齐），再施加仅沿时间维跨行卷积（核宽为 `1`）的 2D 卷积栈。关键设计在于 5 个子判别器的周期必须选**互质素数集合 $p \in \{2, 3, 5, 7, 11\}$**！背后的数论机理非常清晰：如果选用合数周期如 $\{2, 4, 8\}$，任意周期为 `2` 的波形谐波同时也是周期 `4` 和 `8` 的子集，三个子判别器的频谱感受野大量重叠，而周期为 `3, 5, 7` 的基频周期毛刺则会从缝隙中彻底溜走；采用两两互质的质数集合，能以最小的重叠代价把声带周期性脉冲与谐波失真织进一张无共约数死角的检测网。
2. **MSD（多尺度时域判别器，Multi-Scale Discriminator）**：并行运行 3 个 1D 分组卷积判别器，分别作用于原始波形、2× 平均池化平滑波形与 4× 平均池化平滑波形。相比 MPD 专抓周期精细毛刺，MSD 更擅长在宏观时间包络上检查语流响度起伏与连续性。
3. **MS-STFTD（多尺度复数 STFT 判别器，Multi-Scale STFT Discriminator，`EnCodec` `arXiv:2210.13438`）**：直接对波形做 5 组不同窗长（如 `{128, 256, 512, 1024, 2048}`）的复数 STFT，将**实部与虚部拼接成 2 通道二维特征图**送入 2D 卷积网络。因为实虚部完整保留了相位信息，MS-STFTD 能够直接惩罚跨帧相位撕裂、高频金属拖尾与时频网格伪影，且单次前向计算比同时跑整套 MPD+MSD 更加紧凑。

![图 6-4：EnCodec（Défossez et al., 2022, arXiv:2210.13438）因果流式编解码、RVQ 量化、可选 Transformer 熵模型与多尺度复数 STFT 判别器架构原图](../figures/papers/v4_pool/PF-V4-006_encodec.png)

*图 6-4 采编自 `EnCodec` 一手论文原图（`PF-V4-006`，`arXiv:2210.13438`）。逐模块导读：① 左侧 `Encoder` 由起始 `Conv1D`、4 级带步长下采样的 `Conv block`、2 层序列 LSTM 与末端 `Conv1D` 组成；② 中部 `Quantizer` 展示串联多级 `vector quantization`（顶部输出码本承诺损失 $\ell_w$），底部还可选挂载 3 层轻量 `transformer` 语言模型（输出 $\ell_l$）用于进一步无损熵压缩；③ 右侧对称 `Decoder` 还原波形后，最右上方 `Discriminator` 将多尺度 `Real STFT` 与 `Imaginary STFT` 拼接送入 `6 Conv2D blocks` 计算对抗损失 $\ell_d, \ell_g$，右下角同时并入多尺度频谱损失 $\ell_s$ 与时域损失 $\ell_t$。*

<details><summary>[数学深潜] GAN Hinge 截断目标与判别器归一化特征匹配损失</summary>

记 $K_D$ 个子判别器为 $\{\mathcal{D}_{\phi, k}\}_{k=1}^{K_D}$、重建波形 $\hat{x} = \mathcal{G}_\theta(x)$。工业 Codec 普遍采用带截断边界的 Hinge 目标，防止判别器无限拉大 logit 导致生成器梯度消失：

$$
\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} = \frac{1}{K_D}\sum_{k=1}^{K_D}\Big(\mathbb{E}_{x}[\max(0, 1 - \mathcal{D}_{\phi, k}(x))] + \mathbb{E}_{\hat{x}}[\max(0, 1 + \mathcal{D}_{\phi, k}(\hat{x}))]\Big), \qquad
\mathcal{L}_{\mathcal{G}}^{\mathrm{adv}} = \frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}[\max(0, 1 - \mathcal{D}_{\phi, k}(\hat{x}))]
$$

同时，跨每个判别器的 $L_k$ 个中间卷积层对齐真假激活的归一化 $L_1$ 特征匹配损失 $\mathcal{L}_{\mathrm{FM}}$，是稳定对抗训练、消除金属电音的关键黏合剂：

$$
\mathcal{L}_{\mathrm{FM}}(\mathcal{G}_\theta) = \frac{1}{K_D}\sum_{k=1}^{K_D}\frac{1}{L_k}\sum_{l=1}^{L_k} \frac{\left\|\mathcal{D}_{\phi, k}^{(l)}(x) - \mathcal{D}_{\phi, k}^{(l)}(\hat{x})\right\|_1}{\left\|\mathcal{D}_{\phi, k}^{(l)}(x)\right\|_1 + \varepsilon}
$$

</details>

<a name="sec-6-2-3"></a>

### 6.2.3 EnCodec 梯度均衡器（Loss Balancer）零跳步推导与数值手算

把时域损失 $\ell_t$、频域重建损失 $\ell_s$、特征匹配损失 $\mathcal{L}_{\mathrm{FM}}$ 与对抗损失 $\ell_g$ 塞进同一个优化器时，新手很快会遭遇调参噩梦：**直接加权求和 $\mathcal{L} = \sum_i \lambda_i \mathcal{L}_i$ 根本控制不住各损失的真实话语权**。不同损失项的物理量纲与反向梯度模长往往相差 1～3 个数量级；训练中后期判别器稍微变强一点，对抗梯度 $\mathbf{g}_{\mathrm{adv}} = \partial \mathcal{L}_{\mathrm{adv}} / \partial \hat{\mathbf{x}}$ 的 L2 范数就会瞬间暴涨，把精细谱重建梯度彻底淹没，最终把解码器训出刺耳啸叫。

**EnCodec 梯度均衡器（Loss Balancer，`arXiv:2210.13438`）**给出了极其优雅的一劳永逸解法：**不要在标量损失层面配权重，而是在解码器输出 $\hat{\mathbf{x}}$ 处直接对各路反向梯度的 L2 范数做动态归一化重缩放**！具体步骤零跳步展开如下：

1. 对每一项作用于重建波形 $\hat{\mathbf{x}}$ 的损失 $\mathcal{L}_i$（$i=1,\dots,M$），先独立反传求得其在解码器输出处的原始梯度 $\mathbf{g}_i = \frac{\partial \mathcal{L}_i}{\partial \hat{\mathbf{x}}}$；
2. 用指数滑动平均（EMA，典型衰减系数 $\beta_{\mathrm{bal}} = 0.999$）平滑估计每一路梯度的期望 L2 范数 $\mathbb{E}[\|\mathbf{g}_i\|_2]$，避免单步异常样本把归一化因子拉爆；
3. 按预设目标相对权重 $w_i = \lambda_i / \sum_{j=1}^M \lambda_j$（满足 $\sum_i w_i = 1$）与参考梯度尺度 $R_{\mathrm{ref}}$（常取 $R_{\mathrm{ref}} = 1.0$），将每路梯度重缩放后再求和注入解码器继续向前反传：

$$
v_i^{(s)} = \beta_{\mathrm{bal}}\,v_i^{(s-1)} + (1 - \beta_{\mathrm{bal}})\,\left\|\mathbf{g}_i^{(s)}\right\|_2, \qquad
\tilde{\mathbf{g}}_i = w_i\,\frac{\mathbf{g}_i}{\mathbb{E}[\|\mathbf{g}_i\|_2] + \varepsilon} \cdot R_{\mathrm{ref}} \approx w_i\,\frac{\mathbf{g}_i}{v_i^{(s)} + \varepsilon} \cdot R_{\mathrm{ref}}, \qquad
\mathbf{g}_{\mathrm{total}} = \sum_{i=1}^{M} \tilde{\mathbf{g}}_i \tag{6-5}
$$

式中 $\mathbf{g}_i$ 为第 $i$ 项损失对解码器输出 $\hat{\mathbf{x}}$ 的原始梯度向量，$v_i^{(s)}$ 为第 $s$ 步平滑后的梯度模长估计，$\tilde{\mathbf{g}}_i$ 为重缩放后的均衡梯度，$R_{\mathrm{ref}}$ 为全局参考尺度。注意一个关键工程细节：式 `(6-5)` 仅改变各路梯度的**相对模长**，完全保留每路梯度原本的**下降方向**，因此解码器每一层参数收到的依然是严格合法的下降方向组合。

**2 项损失完整手算例（对比朴素加权 vs EnCodec 梯度均衡器）**：设某步在 2 维简化输出 $\hat{\mathbf{x}}$ 上，重建损失梯度为 $\mathbf{g}_{\mathrm{rec}} = [0.02,\; -0.015]$，对抗判别器梯度为 $\mathbf{g}_{\mathrm{adv}} = [1.5,\; 2.0]$；工程师希望重建与对抗的话语权严格保持 **`3 : 1`**。据此取 $\lambda_{\mathrm{rec}} = 3,\ \lambda_{\mathrm{adv}} = 1$，对应归一化权重 $w_{\mathrm{rec}} = 0.75,\ w_{\mathrm{adv}} = 0.25$，并设参考尺度 $R_{\mathrm{ref}} = 1.0$ 且稳态 $v_i = \|\mathbf{g}_i\|_2$：

- **第 1 步 · 算原始模长差距**：$\|\mathbf{g}_{\mathrm{rec}}\|_2 = \sqrt{0.02^2 + (-0.015)^2} = \sqrt{0.000625} = \mathbf{0.025}$；$\|\mathbf{g}_{\mathrm{adv}}\|_2 = \sqrt{1.5^2 + 2.0^2} = \sqrt{6.25} = \mathbf{2.5}$。对抗梯度天然比重建梯度大了整整 **`100×`**！
- **第 2 步 · 看朴素加权求和的失控**：直接算 $3\mathbf{g}_{\mathrm{rec}} + 1\mathbf{g}_{\mathrm{adv}} = [0.06, -0.045] + [1.5, 2.0] = \mathbf{[1.56,\; 1.955]}$。此时重建项模长仅 `0.075`，对抗项模长高达 `2.5`，对抗梯度霸占了总模长份额的 $2.5 / (0.075 + 2.5) = \mathbf{97.1\%}$！工程师设定的 `3:1` 权重完全形同虚设，重建方向被瞬间吞没。
- **第 3 步 · 看 EnCodec 梯度均衡器的精准校正**：按式 `(6-5)` 分别重缩放：
  - $\tilde{\mathbf{g}}_{\mathrm{rec}} = 0.75 \times \frac{[0.02,\; -0.015]}{0.025} \times 1.0 = 0.75 \times [0.8,\; -0.6] = \mathbf{[0.60,\; -0.45]}$（模长精确等于 **`0.75`**）；
  - $\tilde{\mathbf{g}}_{\mathrm{adv}} = 0.25 \times \frac{[1.5,\; 2.0]}{2.5} \times 1.0 = 0.25 \times [0.6,\; 0.8] = \mathbf{[0.15,\; 0.20]}$（模长精确等于 **`0.25`**）；
  - 合成注入梯度 $\mathbf{g}_{\mathrm{total}} = [0.60, -0.45] + [0.15, 0.20] = \mathbf{[0.75,\; -0.25]}$。两路贡献的模长之比精确锁定在 $0.75 : 0.25 = \mathbf{3 : 1}$，无论判别器损失怎样剧烈波动，重建梯度都不会再被淹没。

---

<a name="sec-6-3"></a>

## 6.3 VQ-VAE 数学机理与码本坍缩五大解法（`G24`）

解决了“如何监督波形重建”，接下来直面神经音频 Codec 的真正心脏：**如何把编码器输出的连续向量 $\mathbf{z}_{e,t} \in \mathbb{R}^D$ 映射成离散整数编号，还能让反向传播顺利穿过不可微的 `argmin` 查表算子，并且防止绝大部分码字在训练中死掉？** 本节从 VQ-VAE 原始机制出发，逐一掰碎码本坍缩（Codebook Collapse）的数学病根与五代工业解法。

<a name="sec-6-3-1"></a>

### 6.3.1 VQ-VAE、STE 反向雅可比与 `$1/4$ vs $3/8$` 几何误差手算反例

**向量量化变分自编码器（VQ-VAE，`arXiv:1711.00937`）**维护一张包含 $K$ 个可学习模板向量的码本 $\mathbf{E} = \{\mathbf{e}_1, \dots, \mathbf{e}_K\} \subset \mathbb{R}^D$。前向传播时，对第 $t$ 帧编码器输出 $\mathbf{z}_{e,t}$ 在码本中检索欧氏距离最近邻：$k_t^* = \arg\min_{k \in \{1,\dots,K\}} \|\mathbf{z}_{e,t} - \mathbf{e}_k\|_2^2$，取出 $\mathbf{e}_{k_t^*}$ 送入解码器。由于 `argmin` 把整个连续空间切分成离散的 Voronoi 单元，在几乎所有点上它的真实导数恒为 `0`，反向传播到达此处立刻断流。

VQ-VAE 用**直通梯度估计器（Straight-Through Estimator, STE）**架起前向精确查表、反向恒等复制的梯度桥，并叠加**码本损失**（把码字拉向编码器输出）与**承诺损失**（把编码器输出拴在码字附近、防止无界漂移）：

$$
\mathbf{z}_{q,t}^{\mathrm{STE}} = \mathbf{z}_{e,t} + \operatorname{sg}\!\left[\mathbf{e}_{k_t^*} - \mathbf{z}_{e,t}\right], \qquad
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{rec}}(\mathbf{x}, \hat{\mathbf{x}}) + \underbrace{\frac{1}{N}\sum_{t=1}^{N}\left\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\right\|_2^2}_{\mathcal{L}_{\mathrm{cb}}} + \underbrace{\frac{\beta_{\mathrm{cmt}}}{N}\sum_{t=1}^{N}\left\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\right\|_2^2}_{\mathcal{L}_{\mathrm{cmt}}} \tag{6-6}
$$

式中 $\operatorname{sg}[\cdot]$ 为停止梯度算子（前向按原数值求值，反向求导恒等于 `0`），$N$ 为当前批次总帧数，$\beta_{\mathrm{cmt}}$ 为承诺权重（工程常用 `0.25`）。对式 `(6-6)` 逐项求偏导，前向直通式的反向雅可比矩阵精确为恒等阵 $\frac{\partial \mathbf{z}_{q,t}^{\mathrm{STE}}}{\partial \mathbf{z}_{e,t}} = \mathbf{I}$，由此推得编码器输出与各码字的完整解析梯度：

$$
\frac{\partial \mathcal{L}_{\mathrm{total}}}{\partial \mathbf{z}_{e,t}} = \mathbf{I}\cdot \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}} + \frac{2\beta_{\mathrm{cmt}}}{N}\left(\mathbf{z}_{e,t} - \mathbf{e}_{k_t^*}\right), \qquad
\frac{\partial \mathcal{L}_{\mathrm{cb}}}{\partial \mathbf{e}_k} = \frac{2}{N}\sum_{t:\, k_t^* = k}\left(\mathbf{e}_k - \mathbf{z}_{e,t}\right) \tag{6-7}
$$

式中第一项 $\mathbf{I}\cdot \partial \mathcal{L}_{\mathrm{rec}} / \partial \mathbf{z}_{q,t}$ 表示 STE 直接复制解码器回传的上游重建梯度，第二项为承诺损失拉回梯度，求和下标 $t:\, k_t^* = k$ 表示本批中命中第 $k$ 号码字的全部帧集合。

**20 秒纯整数手算验证（前反向数值核对）**：设单帧编码器输出 $\mathbf{z}_e = [3, 2]$（$N=1$），码本含 2 个码字 $\mathbf{e}_0 = [2, 2]$ 与 $\mathbf{e}_1 = [10, 10]$，$\beta_{\mathrm{cmt}} = 0.25$。前向算得最近邻为 $\mathbf{e}_0$，平方距离 $\|\mathbf{z}_e - \mathbf{e}_0\|_2^2 = (3-2)^2 + (2-2)^2 = \mathbf{1.0}$；前向值 $\mathbf{z}_q^{\mathrm{STE}} = [3,2] + ([2,2]-[3,2]) = \mathbf{[2,2]}$；对应码本损失 $\mathcal{L}_{\mathrm{cb}} = \mathbf{1.0}$、承诺损失 $\mathcal{L}_{\mathrm{cmt}} = \mathbf{0.25}$、量化总损失 $\mathbf{1.25}$。

**死码零梯度病根诊断**：反向传播时，编码器除照单全收上游重建梯度外，额外获得承诺拉回梯度 $2\times 0.25\times([3,2]-[2,2]) = \mathbf{[0.5, 0]}$。再看冷门码字 $\mathbf{e}_1 = [10, 10]$：本批没有任何样本落入它的 Voronoi 单元，式 `(6-7)` 求和集为空，其梯度精确为 **`[0, 0]`**！一旦初始化稍偏或训练早期数据流形偏移，大量冷门码字就永远得不到一丝梯度推动，最终使 `1,024` 词表里只剩几十个活码——这就是**码本坍塌（Codebook Collapse）**的第一重机理。

![图 6-5：VQ-VAE 前向最近邻断点、STE 直通梯度桥与 EMA / Rotation Trick / SimVQ / FSQ 抗坍缩演进路线](../figures/fig98_concept_vq_ste_gradient.png)

*图 6-5 展示 VQ-VAE 的核心张力：中路 `argmin` 截断梯度流，顶栏 STE 通过加减 $\mathbf{z}_e$ 强行回传单位雅可比矩阵 $\mathbf{I}$，底栏列出克服死码坍塌与 STE 几何失真的四条演进路径。*

然而，**STE 自身还隐藏着第二重更隐蔽的几何缺陷——用码字处的梯度强行冒充编码器输出处的梯度**。下面用一个极其锋利的 **`$1/4$ vs $3/8$` 手算反例**把 STE 的梯度幅值错估与方向反转彻底掰开：

- **场景设定**：一维空间中有两个相邻码字 $\mathbf{e}_0 = 0$ 与 $\mathbf{e}_1 = 1$，二者的 Voronoi 中垂边界在 $x = 1/2 = 0.5$。设最优连续潜变量目标点为 $z^* = \mathbf{3/8} = 0.375$（它安全落在 $\mathbf{e}_0$ 的单元内部），重建损失为二次碗 $\mathcal{L}_{\mathrm{rec}}(z) = \frac{1}{2}\left(z - \frac{3}{8}\right)^2$。
- **位置 A（$z_e = \mathbf{1/4} = 0.25$）**：落入 $\mathbf{e}_0$ 单元，前向量化输出 $z_q = 0$。真实连续梯度应为 $\frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial z}\Big|_{z=1/4} = \frac{1}{4} - \frac{3}{8} = \mathbf{-\frac{1}{8}}$；而 STE 在 $z_q = 0$ 处求导得 $\frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial z_q}\Big|_{z_q=0} = 0 - \frac{3}{8} = \mathbf{-\frac{3}{8}}$，把梯度幅值凭空高估了 **`3×`**！
- **位置 B（$z_e = \mathbf{3/8} = 0.375$，已精确抵达最优点）**：此时真实连续梯度为 $\frac{3}{8} - \frac{3}{8} = \mathbf{0}$；但只要 $z_e < 1/2$，量化输出就死锁在 $z_q = 0$，STE 梯度仍然纹丝不动地等于 **`-3/8`**，硬生生把已经到达最优点的 $z_e$ 继续向右推离！
- **位置 C（$z_e = 7/16 = 0.4375$，已越过 $3/8$ 但仍在 $1/2$ 左侧）**：真实连续梯度已翻转为 $\frac{7}{16} - \frac{3}{8} = \mathbf{+\frac{1}{16}}$（提示应向左退回）；但 STE 梯度依然死咬 **`-3/8`**，发生**彻底的梯度方向符号反转**！它把 $z_e$ 一脚踹过边界 $1/2$ 跌入 $\mathbf{e}_1 = 1$ 的单元，重建损失瞬间从 $\frac{1}{2}(3/8)^2 = \frac{9}{128} \approx 0.0703$ 暴涨至 $\frac{1}{2}(5/8)^2 = \frac{25}{128} \approx 0.1953$（劣化 **`2.78×`**）；落入 $\mathbf{e}_1$ 后 STE 梯度又猛然跳变为 $+5/8$ 把 $z_e$ 踢回左侧，造成编码器在 Voronoi 边界附近反复剧烈震荡。

正是为了同时根治“冷门码字零梯度死锁”与“STE 单位阵几何偏差”，2021～2024 年间工业界与学术界陆续亮出了五套经典解法。

<a name="sec-6-3-2"></a>

### 6.3.2 解法一：EMA 滑动平均、拉普拉斯平滑与死码复活（`SoundStream / EnCodec`）

第一代流式编解码器（`SoundStream`、`EnCodec`）直接用在线 K-means 风格的**指数滑动平均（EMA Codebook Update）**取代码本的显式梯度下降，并配对**拉普拉斯平滑**与**死码重启（Dead-Code Revival）**。设第 $s$ 步当前批次命中第 $k$ 号码字的样本数为 $n_k^{(s)}$，则平滑累计计数 $N_k^{(s)}$、平滑特征和 $\mathbf{m}_k^{(s)}$ 以及新码字坐标按下式更新：

$$
N_k^{(s)} = \gamma N_k^{(s-1)} + (1 - \gamma) n_k^{(s)}, \qquad
\mathbf{m}_k^{(s)} = \gamma \mathbf{m}_k^{(s-1)} + (1 - \gamma)\sum_{t:\, k_t^* = k}\mathbf{z}_{e,t}, \qquad
\mathbf{e}_k^{(s)} = \frac{\mathbf{m}_k^{(s)}}{\tilde{N}_k^{(s)}} \tag{6-8}
$$

式中衰减系数 $\gamma \in [0.9, 0.99]$，拉普拉斯平滑分母定义为 $\tilde{N}_k^{(s)} = \frac{N_k^{(s)} + \varepsilon_L}{\sum_{j=1}^K N_j^{(s)} + K\varepsilon_L}\sum_{j=1}^K N_j^{(s)}$（典型 $\varepsilon_L = 10^{-5}$），确保 $N_k^{(s)} = 0$ 时不发生除零。每步更新完毕后，系统立即扫描全部 $K$ 个码字的累计计数：凡跌破活跃门槛 $N_k^{(s)} < \tau_{\mathrm{dead}}$（工业常用 `0.5～2.0`）的死码，立刻从当前批次的活跃编码器输出 $\mathbf{z}_{e,t}$ 中随机抽取一个样本并叠加微弱高斯扰动重新播种，同时重置其计数为 $\tau_{\mathrm{dead}}$，强行把被甩出数据云团的死码拽回高密度流形内部。

直接对拍本仓纯 NumPy 内核 [`codes/kernels/g24_vq_ste_ema_fsq.py`](../codes/kernels/g24_vq_ste_ema_fsq.py) 的实跑结果（确定性种子 `24`、16 帧 4 维特征、8 码字、$\beta_{\mathrm{cmt}} = 0.25$）：VQ-STE 环节测得精确量化损失 `vq_ste_loss = 3.721779`；在 EMA 死码复活测试中，脚本刻意将后 4 个码字拉远至坐标 `100.0` 并清零历史计数（`dead_threshold = 0.5`），一步调用 `vq_ema_update_with_revival()` 后精准检出并复活全部 **`ema_revived_count = 4`** 个死码，将活跃码本利用率从 `50%` 拉回 `100%`。

<a name="sec-6-3-3"></a>

### 6.3.3 解法二：DAC 低维分解投影与 $\ell_2$ 超球面归一化（几何证明）

EMA + 死码重启虽然能救活早期死码，但在多层 RVQ 的深层码本（如第 6～32 层）中，残差能量越来越微弱，高维空间中的码本香农熵仍会一路滑坡。**DAC（`arXiv:2306.06546`）**提出了一招看似极简却威力巨大的几何改造：**低维分解投影（Factorized Codebook）+ $\ell_2$ 单位超球面归一化**——先用线性投影 $\mathbf{W}_{\mathrm{in}} \in \mathbb{R}^{d_{\mathrm{code}} \times D}$ 将编码器高维特征（如 $D = 1{,}024$）压到极低维度 **`d_code = 8`**，再把投影向量与全部码字同步投影到单位超球面 $\mathbb{S}^{d_{\mathrm{code}}-1}$ 上做最近邻查找：

$$
\tilde{\mathbf{z}}_e = \frac{\mathbf{W}_{\mathrm{in}}\mathbf{z}_e}{\|\mathbf{W}_{\mathrm{in}}\mathbf{z}_e\|_2}, \qquad
\tilde{\mathbf{e}}_k = \frac{\mathbf{e}_k}{\|\mathbf{e}_k\|_2}, \qquad
\|\tilde{\mathbf{z}}_e - \tilde{\mathbf{e}}_k\|_2^2 = \|\tilde{\mathbf{z}}_e\|_2^2 + \|\tilde{\mathbf{e}}_k\|_2^2 - 2\tilde{\mathbf{z}}_e^\top \tilde{\mathbf{e}}_k = 2\!\left(1 - \tilde{\mathbf{z}}_e^\top \tilde{\mathbf{e}}_k\right) \tag{6-9}
$$

式中 $\tilde{\mathbf{z}}_e, \tilde{\mathbf{e}}_k \in \mathbb{S}^{d_{\mathrm{code}}-1}$ 分别为归一化到低维单位超球面上的编码器特征与第 $k$ 号码字，$\mathbf{W}_{\mathrm{in}}$ 为降维投影矩阵。量化查表后再经输出线性层 $\mathbf{W}_{\mathrm{out}} \in \mathbb{R}^{D \times d_{\mathrm{code}}}$ 映射回主干维度。为什么仅靠“压到 8 维 + $\ell_2$ 归一化”就能把深层码本利用率从 **`~15%`** 一举拉到 **`99%+`**？几何证明分两层展开：

1. **消除径向模长逃逸导致的 Voronoi 吞噬**：未做 $\ell_2$ 归一化时，最近邻距离展开为 $\|\mathbf{z}_e - \mathbf{e}_k\|_2^2 = \|\mathbf{z}_e\|_2^2 + \|\mathbf{e}_k\|_2^2 - 2\mathbf{z}_e^\top \mathbf{e}_k$。如果某个码字的模长 $\|\mathbf{e}_k\|_2$ 在更新中稍大于邻居，常数惩罚项 $\|\mathbf{e}_k\|_2^2$ 就会把它从原点附近的高密度数据区永久排挤出去，令小模长码字吞噬掉绝大部分 Voronoi 体积。把所有向量锁死在单位超球面 $\mathbb{S}^7$ 后，所有码字满足 $\|\tilde{\mathbf{e}}_k\|_2^2 \equiv 1$，径向偏置项完全抵消，最近邻退化为纯粹的最大余弦相似度 $\arg\max_k \tilde{\mathbf{z}}_e^\top \tilde{\mathbf{e}}_k$，任何码字都不可能靠缩小模长垄断空间。
2. **打破高维超球面的稀疏正交陷阱**：在 $D = 1{,}024$ 维空间中，任意两个随机单位向量的期望内积尺度仅为 $O(1/\sqrt{1024}) \approx 0.031$，`1,024` 个码字在 `1024` 维球面上极度稀疏，绝大多数码字远离编码器输出流形；而在 $d_{\mathrm{code}} = 8$ 维紧致超球面 $\mathbb{S}^7$ 上，`1,024` 个码字能够形成极为致密的球面覆盖网（覆盖半径紧凑），确保几乎每一个码字都落在数据流形的活跃邻域内。

![图 6-6：Descript Audio Codec（DAC，Kumar et al., 2023, arXiv:2306.06546, Fig. 1, CC BY 4.0）各 RVQ 码本层香农熵与 EnCodec 对比原图](../figures/papers/tier1/PF-97.png)

*图 6-6 采编自 `DAC` 原论文一手实验图（`PF-97`，`arXiv:2306.06546`, Fig. 1；许可协议 `CC BY 4.0`）。横轴为 RVQ 码本层索引（`0..31`），纵轴为码本香农熵（单位 `bits`，1,024 词表理论上限 `10.0 bits`）。逐曲线导读：`EnCodec`（绿色点线方标）在第 5 层触及 `~9.66 bits` 峰值后一路下坠，到第 31 层塌缩至 `8.74 bits`；`Proposed (w/ EMA)`（红色虚线加号）在第 5 层后也滑坡至 `9.55 bits`；而开启低维分解投影与 $\ell_2$ 归一化的 `Proposed`（蓝虚线）与 `Proposed (24kbps)`（橙实线）在 27 层超深 RVQ 中全程稳守 `~9.95 bits` 满熵利用，几乎零死码。*

<a name="sec-6-3-4"></a>

### 6.3.4 解法三：SimVQ 重参数化共享线性投影（`arXiv:2411.02038`）

回头再看式 `(6-7)` 暴露的死码本质：**标准 VQ 把每个码字当成彼此孤立的查找表行向量，没被选中的行天然零梯度**。**SimVQ（`arXiv:2411.02038`）**用了一行几乎零额外开销的线性代数重参数化，彻底打破了这种孤立性：**冻结随机初始化的基础码本矩阵 $\mathbf{C} \in \mathbb{R}^{K \times d}$，只训练一个共享可学习线性变换矩阵 $\mathbf{W} \in \mathbb{R}^{d \times d}$，用乘积 $\tilde{\mathbf{C}} = \mathbf{C}\mathbf{W}$ 作为实际查表码本**！

$$
\tilde{\mathbf{C}} = \mathbf{C}\mathbf{W}, \qquad
\mathcal{L}_{\mathrm{cb}}^{\mathrm{SimVQ}} = \frac{1}{N}\sum_{t=1}^{N}\left\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{c}_{k_t^*}^\top \mathbf{W}\right\|_2^2, \qquad
\frac{\partial \mathcal{L}_{\mathrm{cb}}^{\mathrm{SimVQ}}}{\partial \mathbf{W}} = \frac{2}{N}\sum_{t=1}^{N}\mathbf{c}_{k_t^*}\left(\mathbf{c}_{k_t^*}^\top \mathbf{W} - \mathbf{z}_{e,t}^\top\right) \tag{6-10}
$$

式中 $\mathbf{c}_k^\top \in \mathbb{R}^{1 \times d}$ 为冻结矩阵 $\mathbf{C}$ 的第 $k$ 行（列向量记作 $\mathbf{c}_k$）。只要当前批次里哪怕只有 1 个码字被命中，$\mathbf{W}$ 就会获得非零梯度更新为 $\mathbf{W}' = \mathbf{W} - \eta \nabla_{\mathbf{W}}\mathcal{L}_{\mathrm{cb}}^{\mathrm{SimVQ}}$；而在下一步前向时，整张有效码本 $\tilde{\mathbf{C}}' = \mathbf{C}\mathbf{W}'$ 的**全部 $K$ 行**都会随着 $\mathbf{W}$ 的旋转与拉伸整体联动向数据流形靠拢！

**15 秒 2D 矩阵手算验证（前向匹配与梯度）**：设 $K = 3, d = 2$，冻结码本 $\mathbf{C} = \begin{bmatrix}1 & 0\\ 0 & 1\\ 1 & 1\end{bmatrix}$，初始 $\mathbf{W} = \mathbf{I}_2$，单帧输入 $\mathbf{z}_e = [2, 1]$（$N = 1$）。最近邻命中 2 号码字 $\mathbf{c}_2^\top \mathbf{W} = [1, 1]$，差值向量为 $[1, 1] - [2, 1] = [-1, 0]$。按式 `(6-10)` 算得共享投影梯度 $\nabla_{\mathbf{W}}\mathcal{L}_{\mathrm{cb}} = 2\begin{bmatrix}1\\ 1\end{bmatrix}\begin{bmatrix}-1 & 0\end{bmatrix} = \begin{bmatrix}-2 & 0\\ -2 & 0\end{bmatrix}$。

**全局码字联动位移**：取学习率 $\eta = 0.1$ 更新得 $\mathbf{W}' = \begin{bmatrix}1.2 & 0\\ 0.2 & 1\end{bmatrix}$，新有效码本为 $\tilde{\mathbf{C}}' = \mathbf{C}\mathbf{W}' = \begin{bmatrix}1.2 & 0\\ 0.2 & 1\\ 1.4 & 1\end{bmatrix}$。核对位移差 $\tilde{\mathbf{C}}' - \tilde{\mathbf{C}} = \begin{bmatrix}0.2 & 0\\ 0.2 & 0\\ 0.4 & 0\end{bmatrix}$——**完全未被选中的 0 号和 1 号冷门码字都在同一拍获得了 `[+0.2, 0]` 的有效平移**，从线性代数结构上断绝了死码长期静止的可能。

<a name="sec-6-3-5"></a>

### 6.3.5 解法四与五：Rotation Trick 豪斯霍尔德保角传梯（`arXiv:2410.06424`）与五法对照

前面的 EMA、DAC 与 SimVQ 都在攻克死码坍塌，而 **Rotation Trick（豪斯霍尔德旋转梯度技巧，`arXiv:2410.06424`）**则把手术刀直接对准了 `§6.3.1` 揭露的 **STE 恒等雅可比几何失真**。当编码器输出 $\mathbf{z}_e$ 与选中码字 $\mathbf{e}_{k^*}$ 既不共线也不等长时，STE 直接拷贝 $\mathbf{g}_q = \partial \mathcal{L}_{\mathrm{rec}} / \partial \mathbf{z}_q$ 给 $\mathbf{z}_e$，完全忽略了二者之间的夹角与模长比。

Rotation Trick 提出：在前向计算中，用把 $\mathbf{z}_e$ 精确旋转并缩放到 $\mathbf{e}_{k^*}$ 的线性变换 $\mathbf{z}_q^{\mathrm{rot}} = \operatorname{sg}\!\left[\frac{\|\mathbf{e}_{k^*}\|_2}{\|\mathbf{z}_e\|_2}\mathbf{R}\right]\mathbf{z}_e$ 替代加减恒等式 $\mathbf{z}_e + \operatorname{sg}[\mathbf{e}_{k^*} - \mathbf{z}_e]$！其中 $\mathbf{R}$ 是由两个 Householder 反射复合而成的正交旋转矩阵（仅需向量点积，无需显式构造 $D \times D$ 稠密矩阵即可在 $O(D)$ 内完成）：

$$
\hat{\mathbf{e}} = \frac{\mathbf{z}_e}{\|\mathbf{z}_e\|_2},\quad
\hat{\mathbf{q}} = \frac{\mathbf{e}_{k^*}}{\|\mathbf{e}_{k^*}\|_2},\quad
\mathbf{r} = \frac{\hat{\mathbf{e}} + \hat{\mathbf{q}}}{\|\hat{\mathbf{e}} + \hat{\mathbf{q}}\|_2},\quad
\mathbf{R} = \mathbf{I} - 2\mathbf{r}\mathbf{r}^\top + 2\hat{\mathbf{q}}\hat{\mathbf{e}}^\top,\quad
\frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_e} = \frac{\|\mathbf{e}_{k^*}\|_2}{\|\mathbf{z}_e\|_2}\,\mathbf{R}^\top \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_q} \tag{6-11}
$$

式中 $\hat{\mathbf{e}}, \hat{\mathbf{q}}$ 为编码器输出与选中码字的单位方向向量，$\mathbf{r}$ 为二者夹角平分线方向的单位向量，$\mathbf{R}$ 为对应的 Householder 正交旋转矩阵。

验证前向与反向性质：因为 $\mathbf{r}$ 平分 $\hat{\mathbf{e}}$ 与 $\hat{\mathbf{q}}$ 的夹角，第一步反射 $(\mathbf{I} - 2\mathbf{r}\mathbf{r}^\top)\hat{\mathbf{e}} = -\hat{\mathbf{q}}$，加上第二项 $+2\hat{\mathbf{q}}(\hat{\mathbf{e}}^\top\hat{\mathbf{e}}) = +2\hat{\mathbf{q}}$ 后精确落回 $+\hat{\mathbf{q}}$；再乘上模长比 $\|\mathbf{e}_{k^*}\|_2 / \|\mathbf{z}_e\|_2$，前向输出精确等于 $\mathbf{e}_{k^*}$。反向传播时，因为 $\mathbf{R}$ 正交（$\mathbf{R}^\top\mathbf{R} = \mathbf{I}$），旋转后的梯度 $\mathbf{g}_{\mathrm{rot}}$ 与 $\mathbf{z}_e$ 的夹角严格等于上游梯度 $\mathbf{g}_q$ 与 $\mathbf{e}_{k^*}$ 的夹角！

**2D 向量完整手算对比（STE vs Rotation Trick）**：设 $\mathbf{z}_e = [2, 0]$（沿 $+x$ 轴，模长 `2`），选中码字 $\mathbf{e}_{k^*} = [0, 4]$（沿 $+y$ 轴，模长 `4`，与 $\mathbf{z}_e$ 逆时针夹角 $90^\circ$，模长比 `4/2 = 2`）。

先求旋转矩阵：单位向量 $\hat{\mathbf{e}} = [1, 0]$、$\hat{\mathbf{q}} = [0, 1]$，中分向量 $\mathbf{r} = \frac{1}{\sqrt{2}}[1, 1]$。于是 $\mathbf{I} - 2\mathbf{r}\mathbf{r}^\top = \begin{bmatrix}0 & -1\\ -1 & 0\end{bmatrix}$，加上 $2\hat{\mathbf{q}}\hat{\mathbf{e}}^\top = \begin{bmatrix}0 & 0\\ 2 & 0\end{bmatrix}$ 得精确逆时针 $90^\circ$ 旋转阵 $\mathbf{R} = \begin{bmatrix}0 & -1\\ 1 & 0\end{bmatrix}$，可验证 $2\mathbf{R}\mathbf{z}_e = [0, 4] = \mathbf{e}_{k^*}$。

- **对照 1（径向上游梯度 $\mathbf{g}_q = [0, 1]$）**：上游希望把 $\mathbf{e}_{k^*}$ 沿自身径向拉长（$\cos(\mathbf{g}_q, \mathbf{e}_{k^*}) = 1.0$）。**STE** 直接传回 $\mathbf{g}_{\mathrm{STE}} = \mathbf{[0, 1]}$，与 $\mathbf{z}_e = [2, 0]$ 垂直（$\cos = 0$），错误地把 $\mathbf{z}_e$ 往侧向推；**Rotation Trick** 传回 $\mathbf{g}_{\mathrm{rot}} = 2\mathbf{R}^\top[0, 1] = 2\begin{bmatrix}0 & 1\\ -1 & 0\end{bmatrix}\begin{bmatrix}0\\ 1\end{bmatrix} = \mathbf{[2, 0]}$，严格沿 $\mathbf{z}_e$ 径向拉长（$\cos(\mathbf{g}_{\mathrm{rot}}, \mathbf{z}_e) = \mathbf{1.0000}$）！

- **对照 2（斜向上游梯度 $\mathbf{g}_q = [1, 1]$）**：与 $\mathbf{e}_{k^*}$ 夹角 $45^\circ$（$\cos = 0.7071$）。**STE** 传回 `[1, 1]`；**Rotation Trick** 传回 $2\mathbf{R}^\top[1, 1] = \mathbf{[2, -2]}$，与 $\mathbf{z}_e = [2, 0]$ 保持完全一致的 $45^\circ$ 相对方向（$\cos = \mathbf{0.7071}$），精确消除梯度错向。

将本节涉及的五类抗坍缩与梯度修正机制（外加下节即将展开的无码本路线）汇于一表，工程选型依据一目了然：

| 方案 | 核心数学动作 | 解决的核心病灶 | 额外开销 | 工业适用场景 |
|---|---|---|---|---|
| **基线 VQ-STE** | 梯度下降更新 $\mathbf{E}$ + 恒等传梯 | 仅打通反传，未解死码与几何失真 | 零 | 仅作教学基线，易发生 `<20%` 利用率坍塌 |
| **EMA + 死码复活** | 平滑质心更新 + 低计数随机重播种 | 救活早期被甩出流形的孤立死码 | 极低（计数缓存） | `SoundStream / EnCodec / Mimi` 工业标配（详见[第 7 章](07_four-gen-codecs-and-audio-vae.md)） |
| **DAC 低维 + $\ell_2$ 归一** | 压至 `d_code=8` + 单位球面余弦匹配 | 消除径向模长逃逸与高维稀疏正交 | 两层轻量投影 | 深层高保真 RVQ（9～32 层稳守 `99%+` 利用率） |
| **SimVQ 重参数化** | 冻结 $\mathbf{C}$，仅训共享矩阵 $\mathbf{W}$ | 让全部未命中码字每步获非零联动梯度 | 单层 $d\times d$ 矩阵乘 | 超大词表（$K \ge 16{,}384$）防坍缩稳态训练 |
| **Rotation Trick** | Householder 旋转缩放替换恒等 STE | 保持 $\mathbf{z}_e$ 与 $\mathbf{e}_{k^*}$ 相对夹角和模长比 | $O(D)$ 向量点积 | 可正交叠加于 VQ / RVQ / SimVQ 加速收敛与保真 |

![图 6-7：流形漂移下朴素 VQ-VAE 码本坍塌、EMA 死码重启与无码本隐式 FSQ 的活跃利用率及归一化熵演化曲线](../figures/fig15_ch03_codebook_collapse_vs_fsq.png)

*图 6-7 在 64 词表、每批 512 样本的流形漂移仿真中验证了抗坍缩机制的显著差异：朴素 VQ-VAE 活跃码字利用率跌至 `15.6%`、归一化熵跌至 `52.7%`；EMA 配死码重启将二者稳守在 `98.4%` 与 `95.9%`；而下节将要推导的无码本 FSQ（`L=[4,4,4]`）全程保持 `100%` 满利用与 `97.7%` 熵占比。*

---

<a name="sec-6-4"></a>

## 6.4 多码本残差架构与隐式无码本量化全家桶

单层 VQ 即便彻底根治了码本坍塌，面对宽带音频仍会撞上一堵组合爆炸墙：想以 `50 Hz` 承载 `6 kbps`（每帧 `120 bit`），单层码本的词表规模必须达到 $2^{120} \approx 1.3\times 10^{36}$，既放不进显存也算不动距离矩阵。工业界沿两条截然不同的数学轨道绕开了这堵墙：**多级显式码本分解（RVQ 与语义-声学解耦 Split-RVQ）**以及**无显式查表网格（FSQ、LFQ、BSQ）**。

<a name="sec-6-4-1"></a>

### 6.4.1 残差向量量化（RVQ）与 Quantizer Dropout 弹性码率

**残差向量量化（Residual Vector Quantization, RVQ，`SoundStream` `arXiv:2107.03312`）**把一把需要 $2^{120}$ 刻度的巨尺，拆成 $Q$ 把只有 $K = 1{,}024$ 刻度的小尺子逐级接力：第 1 级量化原特征，把减掉后的残差交给第 2 级，如此逐级剥离误差，解码时只需把各层查表向量直接相加。更精妙的是训练期引入的 **Quantizer Dropout（量化器随机层数截断）**：在每个训练样本（或批次）上均匀采样一个激活层数 $q \sim \mathcal{U}\{1, \dots, Q\}$，仅累加前 $q$ 层送入解码器：

$$
\mathbf{r}_0 = \mathbf{z}_e, \qquad
\mathbf{q}_m = \mathcal{Q}_m(\mathbf{r}_{m-1}), \qquad
\mathbf{r}_m = \mathbf{r}_{m-1} - \mathbf{q}_m, \qquad
\hat{\mathbf{z}}^{(q)} = \sum_{m=1}^{q}\mathbf{q}_m \quad \left(q \sim \mathcal{U}\{1, \dots, Q\}\right) \tag{6-12}
$$

式中 $\mathbf{r}_m$ 为第 $m$ 级后的剩余残差，$\mathcal{Q}_m(\cdot)$ 为第 $m$ 级独立码本量化器。Quantizer Dropout 的威力在于：**强迫前 $q$ 层任意前缀都构成语义完整、分布对齐的可解码表示**。推理时，发射端无需切换模型权重，只需根据当前网络带宽或下游算力动态截断发送前 `2 / 4 / 8 / 32` 层索引，即可在单套参数上实现 `1.5～24 kbps` 弹性比特率无缝切换！退化极限自检：若训练时关闭 Quantizer Dropout（始终用满 $Q = 8$ 层），解码器会严重依赖深层残差补偿，推理时一旦截断只送前 2 层，重建声音就会严重失真甚至听不清。

核对本仓内核 `g24_vq_ste_ema_fsq.py` 中的 2 级纯整数算例：给定输入 $\mathbf{z}_e = [10, 6]$，第 1 级码本选中最近码字 $\mathbf{q}_1 = [8, 8]$，剩余残差 $\mathbf{r}_1 = [2, -2]$（测得第 1 级平方误差 `stage_mse[0] = 8.0`）；第 2 级码本精准命中 $\mathbf{q}_2 = [2, -2]$，剩余残差归零（`stage_mse[1] = 0.0`），两级相加精确还原 $[8, 8] + [2, -2] = [10, 6]$。

![图 6-8：SoundStream（Zeghidour et al., 2021, arXiv:2107.03312）带 Quantizer Dropout 弹性码率与去噪条件开关的流式 RVQ 架构原图](../figures/papers/v4_pool/PF-V4-001_soundstream.png)

*图 6-8 采编自 `SoundStream` 一手论文原图（`PF-V4-001`，`arXiv:2107.03312`）。逐模块导读：左侧 `Training` 面板展示编码器（含可选 `Denoising on/off` 去噪条件注入）→ 中央 `RVQ` 瓶颈顶部的缩放放大框直绘 Quantizer Dropout 机理：随机截断参数 $N_q$ 将 `[Q_1, Q_2, Q_3, Q_4]` 保持激活而将 `[Q_5, Q_6, ...]` 灰置丢弃 → 解码器重建波形并与原波形一同送入绿色 `Discriminator`；右侧 `Inference` 面板展示部署期 `Transmitter`（编码+RVQ）输出离散比特脉冲流给 `Receiver`（纯解码器）实时还原音频。*

![图 6-9：8 级 RVQ 残差能量随码本深度的几何衰减及累积重建信噪比边际递减曲线](../figures/fig14_ch03_rvq_residual_decay.png)

*图 6-9 定量刻画了 8 级 RVQ 的误差收敛律：左栏显示剩余残差能量随级数增加呈近似几何衰减，右栏揭示前两级码本即贡献逾半数累积重建信噪比，高阶码本的边际音质收益逐步收敛——这恰好解释了为何语义信息优先集中在浅层、声学细微纹理分布在深层。*

<a name="sec-6-4-2"></a>

### 6.4.2 语义-声学解耦三大拓扑：串联蒸馏、并行 Split-RVQ（源码真值）与两阶段冻结

普通 RVQ 虽然能高保真还原声音，但会把“语言内容（说了什么词）”和“声学细节（说话人音色、录音房混响）”杂糅在全部 8 层里，下游语言模型极难建模。为了让离散音频像文本一样好写、又像波形一样好听，第二代与第三代 Codec 演化出**语义-声学解耦蒸馏（Semantic-Acoustic Distillation）**的三条代表性拓扑路线：

**拓扑一 · 串联首层蒸馏（`SpeechTokenizer`，`arXiv:2308.16692`）**：在标准 8 级串联 RVQ 框架内，强制要求第 1 级量化输出 $\mathbf{q}_1 = \mathcal{Q}_1(\mathbf{Z})$ 去对齐冻结的外部自监督语义教师特征（HuBERT，其预训练机理[详见第 8 章](08_ssl-jepa-sylber-unified-encoders.md)），迫使第 1 层剥离出纯语言语义，而将说话人音色、基频细微起伏与背景纹理统统推入第 2～8 级串联残差 $\mathbf{r}_1 = \mathbf{Z} - \mathbf{q}_1$ 中。

![图 6-10：SpeechTokenizer（Zhang et al., 2023, arXiv:2308.16692, Fig. 2, CC BY-SA 4.0）串联 RVQ 首层语义蒸馏架构原图](../figures/papers/tier1/PF-98.png)

*图 6-10 采编自 `SpeechTokenizer` 原论文一手架构图（`PF-98`，`arXiv:2308.16692`, Fig. 2；许可协议 `CC BY-SA 4.0`）。逐模块导读：黄色 `Encoder` 输出送入蓝色 `Quantizer` 盒内的串联减法链 `VQ1 → (-) → VQ2 → (-) → ... → VQ8`，底部 `(+)` 逐级汇总送入橙色 `Decoder` 与仅训练期启用的灰色 `Discriminator`；左下角仅训练期启用的灰色 `HuBERT` 教师模块向 `VQ1` 施加 `Semantic Distillation` 监督，令首层语义与后 7 层声学残差显式分层。*

听觉验证是最直接的证据。下方挂载 **`SpeechTokenizer` 官方实测三轨分轨样本**（`assets/audio/v4_real/01_codec_vocoder/`，同源 `3.77 s` 单声道；**试听前请调低音量**），亲耳验证第 1 层与第 2～8 层各自到底装着什么信息：

| 试听样本与播放器 | 解码支路配置 | 逐段听辨焦点（`MANIFEST_V4_REAL.json` 实盘口径） |
|---|---|---|
| **原声参考**<br><audio controls preload="none" src="../assets/audio/v4_real/01_codec_vocoder/v4_01_speechtok_raw.ogg"></audio> | 原始未量化人声<br>`3.77 s` / `RMS -29.48 dBFS` | 完整参考：同时包含清晰的英文词句语义与独特的说话人音色质感 |
| **仅保留 `RVQ-1`（语义层）**<br><audio controls preload="none" src="../assets/audio/v4_real/01_codec_vocoder/v4_01_speechtok_rvq1.ogg"></audio> | 置零 `RVQ-2..8` 仅解第 1 层<br>`3.77 s` / `RMS -31.26 dBFS` | **内容可读、音色被剥离**：你依然能清晰听懂说话者在说什么词，但原说话人音色特征退化成了近似平均声线的“中性嗓音” |
| **仅保留 `RVQ-2..8`（声学残差）**<br><audio controls preload="none" src="../assets/audio/v4_real/01_codec_vocoder/v4_01_speechtok_rvq2_8.ogg"></audio> | 置零 `RVQ-1` 仅解后 7 层<br>`3.77 s` / `RMS -13.21 dBFS` | **语义彻底崩塌**：缺失首层语言骨架后，仅靠声学残差层听不出任何可辨词句，只剩模糊的声学纹理与能量残影 |

**拓扑二 · 并行分裂残差量化（Split-RVQ 关键源码真值，`arXiv:2410.00037`）**：串联蒸馏虽然漂亮地分离了语义与音色，却在低帧率（如 `12.5 Hz`）下撞上了严重的**残差梯度冲突**——由于语义教师（如 WavLM，[详见第 8 章](08_ssl-jepa-sylber-unified-encoders.md)）刻意丢弃了音色与相位，强行让第 1 层拟合语义会导致 $\mathbf{q}_1$ 与原始声学特征 $\mathbf{Z}$ 之间夹角巨大，令串联减法得到的第 1 级残差 $\mathbf{r}_1 = \mathbf{Z} - \mathbf{q}_1$ 能量暴涨；更棘手的是，语义蒸馏梯度与波形重建梯度会在减法节点正面相撞。

为彻底解开这道死结，**分裂残差向量量化（Split-RVQ）**在实时对话编解码器 Mimi（整机参数与全栈对比[详见第 7 章](07_four-gen-codecs-and-audio-vae.md)，配对双流全双工主干[详见第 37 章](37_full-duplex-parallel-dualstream-moshi.md)）中做了一项常被二次文献写错、必须对照一手源码与原图严正澄明的架构改造：**第 1 路语义码本 $Q_1$ 与第 2 路 7 级声学码本 `rvq_rest`（$Q_2 \dots Q_8$）并不是串行相减关系，而是并行直接作用于同一份原始编码器隐特征 $\mathbf{Z}$**，两路各自经独立线性投影映射回主干维度后再直接相加送入解码器：

$$
\mathbf{Z}_{\mathrm{sem}} = \mathbf{W}_{\mathrm{sem}}^{\mathrm{out}}\,\mathcal{Q}_{\mathrm{sem}}\!\left(\mathbf{W}_{\mathrm{sem}}^{\mathrm{in}}\mathbf{Z}\right), \qquad
\mathbf{Z}_{\mathrm{ac}} = \mathbf{W}_{\mathrm{ac}}^{\mathrm{out}}\,\mathrm{RVQ}_{2..8}\!\left(\mathbf{W}_{\mathrm{ac}}^{\mathrm{in}}\mathbf{Z}\right), \qquad
\hat{\mathbf{Z}} = \mathbf{Z}_{\mathrm{sem}} + \mathbf{Z}_{\mathrm{ac}} \tag{6-13}
$$

式中 $\mathbf{W}_{\mathrm{sem}}^{\mathrm{in}}, \mathbf{W}_{\mathrm{ac}}^{\mathrm{in}} \in \mathbb{R}^{d_c \times D}$ 为两路独立的输入降维投影（在仓内标本 [`08_kyutai_mimi_config.json`](../assets/configs/specimens/08_kyutai_mimi_config.json) 中为 `512 -> 256`），$\mathbf{W}_{\mathrm{sem}}^{\mathrm{out}}, \mathbf{W}_{\mathrm{ac}}^{\mathrm{out}} \in \mathbb{R}^{D \times d_c}$ 为对应的输出升维投影（`256 -> 512`），$\mathcal{Q}_{\mathrm{sem}}$ 为单层 `2,048` 词表语义量化器（经投影头对冻结 WavLM 特征计算余弦相似度蒸馏），$\mathrm{RVQ}_{2..8}$ 为 7 级内部串行残差量化器。

把**串行 RVQ**与**并行 Split-RVQ**的梯度流与算力账摆到同一张对照表上，工程收益清清楚楚：

| 对比维度 | 串行语义蒸馏 RVQ（如 `SpeechTokenizer`） | 并行 Split-RVQ（Mimi 源码真值，[详见第 7 章](07_four-gen-codecs-and-audio-vae.md)） |
|---|---|---|
| **声学分支输入** | 串行残差 $\mathbf{r}_1 = \mathbf{Z} - \mathbf{q}_1$ | **原始编码器隐特征 $\mathbf{Z}$**（经 $\mathbf{W}_{\mathrm{ac}}^{\mathrm{in}}$ 独立投射） |
| **梯度耦合路径** | 语义蒸馏梯度经减法节点直接冲刷 `RVQ 2..8` 残差分布 | 语义蒸馏梯度仅流过上支路 `VQ_sem`；高频声学重建梯度沿下支路 `rvq_rest` 独立回传，彻底消除减法节点冲突 |
| **编码关键路径** | 必须先算完 $Q_1$ 才能串行启动 $Q_2\dots Q_8$（8 步串行） | $Q_1$（1 步）与 `rvq_rest`（7 步）可**并发执行**，关键路径缩减 1 级串行查表 |
| **额外投影算力账** | 零额外支路投影 | 仅增两对轻量 `512↔256` 线性层：单帧 $4 \times 512 \times 256 = \mathbf{524{,}288\ \mathrm{MACs}}$，相对 8 层 512 维因果 Transformer 开销不足 `0.5%` |

对照仓内实存配置标本 [`08_kyutai_mimi_config.json`](../assets/configs/specimens/08_kyutai_mimi_config.json) 做 10 秒口径验算：`sampling_rate = 24000`，SEANet 下采样倍率 `upsampling_ratios = [8, 6, 5, 4]` 连乘得 `960`，先将音频压至 `25 Hz` 供 8 层 `hidden_size = 512`、`sliding_window = 250` 因果 Transformer 建模。需要留意的是，该 250 帧滑窗位于 `25 Hz` 侧，对应真实历史时长 **`250 / 25 = 10.0 s`**（而非按末级帧率错算的 `20.0 s`）；随后再经步长 `2×` 卷积最终落在 $24{,}000 / 1{,}920 = \mathbf{12.5\ \mathrm{Hz}}$。配对参数 `num_semantic_quantizers = 1`、`codebook_size = 2048`、`codebook_dim = 256`，8 码本总比特率精确闭合于 $12.5 \times 8 \times 11 = \mathbf{1{,}100\ \mathrm{bps}}$（`1.10 kbps`）。

![图 6-11：Moshi / Mimi（Défossez et al., 2024, arXiv:2410.00037, Fig. 2, CC BY-NC-SA 4.0；整机详见第 7 章）并行 Split-RVQ 与冻结 WavLM 蒸馏架构原图](../figures/papers/tier2/PF-04.png)

*图 6-11 采编自一手论文原图（`PF-04`，`arXiv:2410.00037`, Fig. 2；许可协议 `CC BY-NC-SA 4.0`；整机流式对比[详见第 7 章](07_four-gen-codecs-and-audio-vae.md)，双流全双工对话主干[详见第 37 章](37_full-duplex-parallel-dualstream-moshi.md)）。逐箭头导读：左侧 `Neural encoder`（`Convnet` + `Transformer`）将 `24 kHz` 波形编为 `12.5 Hz` 潜向量后，在中央 `Split residual vector quantization & reconstruction` 灰色框左端**明确一分为二**——上支路经 `Lin.` 进入单层 `VQ` 并向上经 `Lin.` 与带雪花冻结图标的 `WavLM`（[详见第 8 章](08_ssl-jepa-sylber-unified-encoders.md)）计算 `Cosine similarity`；下支路同步接收同一份编码输出，经 `Lin.` 进入 7 级 `RVQ` 内部求和 `(+)` 与 `Lin.` 后，在框右端与上支路 `(+)` 合并送入右侧 `Neural decoder` 与顶部 `Adversarial losses`。*

![图 6-12：串联 RVQ 语义-声学梯度冲突与并行 Split-RVQ 双支路解耦机制教学示意图](../figures/fig99_concept_split_rvq_mimi.png)

*图 6-12 从教学视角把串联 RVQ（上栏）与并行 Split-RVQ（下栏）的潜空间数据流画在了一起，直指减法节点是否处于语义支路与声学支路之间这一决定性差异。*

**拓扑三 · 两阶段冻结解耦（`XY-Tokenizer`，`arXiv:2506.23325`）**：当语义对齐与高保真声学对抗在单阶段合训中依然互相拉扯时，`XY-Tokenizer` 索性把训练拆成职责严明的两阶段：第一阶段用冻结的语义编码器支路与可训练的声学编码器支路拼接后送入共享 RVQ，同时接受文本转写交叉熵（经冻结大语言模型语义解码器）与波形重建联合监督，把离散码本锚定在强语义-声学联合流形上；第二阶段则给双编码器与共享 RVQ 全部打上冻结锁，只微调声学解码器与 GAN 判别器，在不扰动任何一个离散 Token 语义的前提下把重建音质锐化到极限。

![图 6-13：XY-Tokenizer（arXiv:2506.23325）第一阶段语义-声学联合对齐与第二阶段冻结量化器 GAN 精修两阶段架构原图](../figures/papers/v4_pool/PF-V4-028_xy_tokenizer.png)

*图 6-13 采编自 `XY-Tokenizer` 一手论文原图（`PF-V4-028`，`arXiv:2506.23325`）。逐模块导读：右栏图例标明火焰为可训练、雪花为冻结。上半框（Stage 1）同时开启语义通道（冻结 Whisper 初始化 `Semantic Encoder` + 可训 `Adapter`）与声学通道（可训 `Acoustic Encoder`），经 `C` 拼接后进入可训共享 `RVQ`，再分两路输出到冻结 `LLM-Based Semantic Decoder`（算 `Cross Entropy Loss`）与可训 `Acoustic Decoder`（算 `Reconstruct Loss`）；下半框（Stage 2）将语义/声学编码器、`Adapter` 与 `RVQ` 全部冻结为雪花，仅训练 `Acoustic Decoder` 与 `Discriminator`（`Reconstruct Loss + GAN Loss`），实现零语义漂移的声学保真精修。*

<a name="sec-6-4-3"></a>

### 6.4.3 有限标量量化（FSQ）奇偶平移与 `L=[3,3,2]` 18 码字完整双射表（`G24`）

无论是 EMA、DAC 还是 SimVQ，本质上都还在维护一张可学习的显式码本表。**有限标量量化（Finite Scalar Quantization, FSQ，`arXiv:2309.15505`）**迈出了更彻底的一步：**彻底删掉显式码本参数、删掉承诺损失、删掉死码重启**！做法极其干净：先把编码器输出线性降维到极低维度 $D_{\mathrm{fsq}} \in [4, 8]$，再对每一维独立用 $\tanh$ 压入有界区间并四舍五入吸附到固定的 $L_j$ 个整数格点上，最后按**混合基数大端双射**把 $D_{\mathrm{fsq}}$ 个格码打包成唯一的单码本整数 ID：

$$
h_j = \frac{L_j - 1}{2}, \qquad
d_j = \mathrm{clip}\!\left(\operatorname{round}\!\left(h_j\tanh(z_j) + h_j\right),\; 0,\; L_j - 1\right), \qquad
q_j = d_j - h_j, \qquad
\mathrm{ID} = \sum_{j=0}^{D_{\mathrm{fsq}}-1} d_j \prod_{r=j+1}^{D_{\mathrm{fsq}}-1} L_r \tag{6-14}
$$

式中 $L_j \ge 2$ 为第 $j$ 维的离散级数，$h_j$ 为中心半宽，$d_j \in \{0, \dots, L_j - 1\}$ 为非负整数格码，$q_j$ 为零对称中心化格坐标，隐式总词表规模为 $V_{\mathrm{FSQ}} = \prod_{j=0}^{D_{\mathrm{fsq}}-1} L_j$，反向传播在 `round` 处照旧使用 STE 恒等传梯。

写代码时有一处**偶数级预平移细节**几乎是 90% 初学者都会犯的错：当 $L_j$ 为偶数（例如 $L_j = 4$，半宽 $h_j = 1.5$）时，4 个合法的中心化格点是半整数 `{-1.5, -0.5, +0.5, +1.5}`；如果忘记先加上半宽 $h_j$，直接对 $1.5\tanh(z_j)$ 做 `round`，结果只会落到整数 `{-1, 0, +1}` 仅 3 个值，凭空丢掉 **`25%`** 的隐式词表！式 `(6-14)` 先加 $h_j$ 将值域整体平移到 `[0, L_j - 1]` 再取整，最后再减回 $h_j$，确保奇数级与偶数级都 100% 占满每个格点。实跑仓内 `g24_vq_ste_ema_fsq.py` 验证：`L = [5, 3]` 中心坐标 `q = [1, 0]` 精确映射到非负格码 `d = [3, 1]` 与 **`ID = 10`** 且无损反解；偶数网格 `L = [4, 4]` 实测覆盖全部 **`16 / 16`** 个唯一 ID。

为了让你彻底吃透混合基数双射（兼顾奇数级 `3` 与偶数级 `2`），下表给出 **`L = [3, 3, 2]`** 的**完整 18 码字双射对照表**。其隐式总词表为 $3 \times 3 \times 2 = \mathbf{18}$，半宽 $\mathbf{h} = [1.0,\; 1.0,\; 0.5]$，大端步长 $\mathbf{s} = [3\times 2,\; 2,\; 1] = \mathbf{[6,\; 2,\; 1]}$，每一行均已由 `codes/kernels/g24_vq_ste_ema_fsq.py` 实跑逐项验证：

| 整数 `ID` | 非负格码 $\mathbf{d}=[d_0,d_1,d_2]$ | 中心化坐标 $\mathbf{q}=\mathbf{d}-\mathbf{h}$ | 大端展开式 $6d_0 + 2d_1 + d_2$ |
|---:|---|---|---|
| **`0`** | `[0, 0, 0]` | `[-1.0, -1.0, -0.5]` | $0+0+0=0$ |
| **`1`** | `[0, 0, 1]` | `[-1.0, -1.0, +0.5]` | $0+0+1=1$ |
| **`2`** | `[0, 1, 0]` | `[-1.0, 0.0, -0.5]` | $0+2+0=2$ |
| **`3`** | `[0, 1, 1]` | `[-1.0, 0.0, +0.5]` | $0+2+1=3$ |
| **`4`** | `[0, 2, 0]` | `[-1.0, +1.0, -0.5]` | $0+4+0=4$ |
| **`5`** | `[0, 2, 1]` | `[-1.0, +1.0, +0.5]` | $0+4+1=5$ |
| **`6`** | `[1, 0, 0]` | `[0.0, -1.0, -0.5]` | $6+0+0=6$ |
| **`7`** | `[1, 0, 1]` | `[0.0, -1.0, +0.5]` | $6+0+1=7$ |
| **`8`** | `[1, 1, 0]` | `[0.0, 0.0, -0.5]` | $6+2+0=8$ |
| **`9`** | `[1, 1, 1]` | `[0.0, 0.0, +0.5]` | $6+2+1=9$ |
| **`10`** | `[1, 2, 0]` | `[0.0, +1.0, -0.5]` | $6+4+0=10$ |
| **`11`** | `[1, 2, 1]` | `[0.0, +1.0, +0.5]` | $6+4+1=11$ |
| **`12`** | `[2, 0, 0]` | `[+1.0, -1.0, -0.5]` | $12+0+0=12$ |
| **`13`** | `[2, 0, 1]` | `[+1.0, -1.0, +0.5]` | $12+0+1=13$ |
| **`14`** | `[2, 1, 0]` | `[+1.0, 0.0, -0.5]` | $12+2+0=14$ |
| **`15`** | `[2, 1, 1]` | `[+1.0, 0.0, +0.5]` | $12+2+1=15$ |
| **`16`** | `[2, 2, 0]` | `[+1.0, +1.0, -0.5]` | $12+4+0=16$ |
| **`17`** | `[2, 2, 1]` | `[+1.0, +1.0, +0.5]` | $12+4+1=17$ |

![图 6-14：VQ、多层残差 RVQ 与无码本有限标量量化 FSQ 的潜空间几何划分与码率对照](../figures/svg/svg_ch03_vq_rvq_fsq.svg)

*图 6-14 直观对照了三类量化器的空间切分逻辑：单层 VQ 与多层 RVQ 依赖可学习 Voronoi 球面残差逼近，FSQ 则以正交整数网格彻底免除码本参数更新与死码坍塌。*

![图 6-15：二维潜空间中的显式残差逼近（RVQ）与隐式正交整数格点（FSQ）几何机制对比](../figures/fig91_concept_rvq_fsq_geometry.png)

*图 6-15 在二维潜空间中并列对比两种离散化轨迹：左栏展示 RVQ 借多级矢量接力逐步收紧残差圆半径，右栏展示 FSQ 将有界坐标直接吸附到 $5 \times 5 = 25$ 个固定整数格点上。*

<a name="sec-6-4-4"></a>

### 6.4.4 无查表二值量化（LFQ）与球面二值量化（BSQ）

当需要把单码本隐式词表继续扩大到 $K = 2^{16} = 65{,}536$ 甚至 $2^{18} = 262{,}144$ 时，FSQ 若每一维都取二值（$L_j = 2$）就自然引出了另外两套极具代表性的无查表二值量化器——**无查表二值量化（Lookup-Free Quantization, LFQ，`arXiv:2310.05737`）**与**二值球面量化（Binary Spherical Quantization, BSQ，`arXiv:2406.07548`）**。

**LFQ** 将隐向量降维至 $L$ 维后直接逐维取符号，把向量压到超立方体 $\{-1, +1\}^L$ 的 $2^L$ 个顶点上，查找复杂度仅为每维 **$O(1)$**（整向量 $O(L)$，完全消除了传统 VQ 昂贵的 $O(KD)$ 距离矩阵计算）。为了防止超立方体大量顶点闲置同时保证每个样本分配果断，LFQ 引入了经典的双项**熵惩罚（Entropy Penalty）**：

$$
q_i = \operatorname{sign}(z_i) \in \{-1, +1\}, \qquad
\mathrm{ID} = \sum_{i=0}^{L-1} \mathbb{I}[z_i > 0]\cdot 2^i, \qquad
\mathcal{L}_{\mathrm{ent}} = \mathbb{E}_{\mathbf{z}}\!\left[H\!\left(p(\mathbf{c} \mid \mathbf{z})\right)\right] - \gamma_{\mathrm{ent}}\,H\!\left(\mathbb{E}_{\mathbf{z}}\!\left[p(\mathbf{c} \mid \mathbf{z})\right]\right) \tag{6-15}
$$

式中 $p(\mathbf{c} \mid \mathbf{z})$ 为基于负欧氏距离定义的软码字后验分布，$H(\cdot)$ 为香农熵，$\gamma_{\mathrm{ent}} \ge 1$ 控制利用率权重。两项熵形成精妙的双向推拉：第一项压低单样本条件熵，要求每个输入帧 $\mathbf{z}$ 对所属顶点的概率分布尽量尖锐、分配果断；第二项抬高批级边际熵，要求跨整个 batch 平均后的边际码字分布尽量均匀铺满全部 $2^L$ 个顶点、防止坍缩。

但 LFQ 存在两处随维度 $L$ 恶化的扩展瓶颈：第一，超立方体顶点的欧氏模长 $\|\mathbf{q}\|_2 = \sqrt{L}$ 随维度增长不断膨胀，量化误差缺乏紧上界；第二，精确计算第二项边际熵 $H(\bar{p})$ 需要对 $2^L$ 个隐式码字逐一求和，复杂度高达 $O(2^L)$，超过 $L = 18$ 后显存即告爆表。

**BSQ（二值球面量化，`arXiv:2406.07548`）**巧妙融合了 DAC 单位超球面几何与 LFQ 逐比特二值化：先将输入投影到单位超球面 $\mathbf{u} = \mathbf{z} / \|\mathbf{z}\|_2 \in \mathbb{S}^{L-1}$，再逐维取符号并缩放为 $1/\sqrt{L}$，使全部 $2^L$ 个二值顶点同样精确落在同一张单位超球面上（$\|\hat{\mathbf{u}}\|_2 \equiv 1$）：

$$
\mathbf{u} = \frac{\mathbf{z}}{\|\mathbf{z}\|_2}, \qquad
\hat{\mathbf{u}} = \frac{1}{\sqrt{L}}\operatorname{sign}(\mathbf{u}) \in \left\{-\frac{1}{\sqrt{L}}, +\frac{1}{\sqrt{L}}\right\}^L, \qquad
\|\mathbf{u} - \hat{\mathbf{u}}\|_2^2 = 2 - \frac{2}{\sqrt{L}}\|\mathbf{u}\|_1 \le 2\!\left(1 - \frac{1}{\sqrt{L}}\right) < 2 \tag{6-16}
$$

式中 $\mathbf{u} \in \mathbb{S}^{L-1}$ 为球面单位化隐向量，$\hat{\mathbf{u}}$ 为对应的球面二值量化点，$L$ 为二值投影维数。式 `(6-16)` 右侧上界的证明简洁而严密：因为 $\mathbf{u}$ 在单位球面上满足 $\sum_{i=1}^L u_i^2 = 1$ 且每个 $|u_i| \le 1$，故必有 $\|\mathbf{u}\|_1 = \sum_{i=1}^L |u_i| \ge \sum_{i=1}^L u_i^2 = 1$，代回上式可得量化平方误差永远严格受限于 $2(1 - 1/\sqrt{L})$，彻底消除维度爆炸风险！更重要的是，单位球面上的内积天然按维度可加，软分配概率可以因子分解为 $L$ 个独立伯努利比特 $p(c_i = +1/\sqrt{L} \mid u_i) = \sigma\!\left(\frac{2\tau_{\mathrm{bsq}}}{\sqrt{L}}u_i\right)$，将熵惩罚的计算复杂度从 $O(2^L)$ 剧降至 **$O(L)$**，从而轻松支撑 $K = 2^{16}$ 乃至 $2^{24}$ 的超大规模单码本音频编码（代表系统 `FocalCodec` 等[详见第 7 章](07_four-gen-codecs-and-audio-vae.md)）。

**15 秒精确有理数 BSQ 手算例（$L = 4$）**：取编码器降维向量 $\mathbf{z} = [2,\; -2,\; 1,\; -4]$，先算模长 $\|\mathbf{z}\|_2 = \sqrt{2^2 + (-2)^2 + 1^2 + (-4)^2} = \sqrt{25} = \mathbf{5}$，由此球面单位化得 $\mathbf{u} = \mathbf{z}/5 = \mathbf{[0.4,\; -0.4,\; 0.2,\; -0.8]}$；再乘因子 $1/\sqrt{4} = 0.5$ 取符号得球面二值投影 $\hat{\mathbf{u}} = \mathbf{[0.5,\; -0.5,\; 0.5,\; -0.5]}$（验证 $\|\hat{\mathbf{u}}\|_2 = \sqrt{4 \times 0.25} = 1.0$）。

核对有界误差与位运算索引：内积 $\mathbf{u}^\top \hat{\mathbf{u}} = 0.2 + 0.2 + 0.1 + 0.4 = \mathbf{0.90}$，精确平方误差 $\|\mathbf{u} - \hat{\mathbf{u}}\|_2^2 = 2 - 2\times 0.90 = \mathbf{0.20}$，远低于理论最坏上界 $2(1 - 1/\sqrt{4}) = \mathbf{1.00}$；正负号对应大端比特流 `[1, 0, 1, 0]`，单次位运算得整数索引 `ID = 1×8 + 0×4 + 1×2 + 0×1 = 10`，查表复杂度严格为 $O(1)$ 每比特。

最后把全章六大主流离散音频量化器并入一张终极对比总表，为后续拆解四代整机 Codec 与连续 Audio-VAE（[详见第 7 章](07_four-gen-codecs-and-audio-vae.md)）做好全部算法铺垫：

| 量化器家族 | 显式码本参数 | 查找复杂度 | 防坍缩核心机制 | 典型隐式/单层词表 | 核心优势与工程局限 |
|---|---|---|---|---|---|
| **基础 VQ-STE** | 有（$K \times D$） | $O(KD)$ | 仅承诺损失 | `256～1,024` | 实现最简，但极易坍塌且存在 STE 几何偏差 |
| **EMA-RVQ + Dropout** | 有（$Q \times K \times D$） | $O(QKD)$ | EMA + 死码复活 | 每层 `1,024`（$Q=2..32$） | 单模型弹性多码率；深层残差仍易熵滑坡 |
| **DAC 低维 $\ell_2$-RVQ** | 有（$Q \times K \times 8$） | $O(8QK)$ | `d_code=8` + $\mathbb{S}^7$ 单位化 | 每层 `1,024` | 32 层稳守 `99%+` 满熵；仍需多码本并行调度 |
| **并行 Split-RVQ** | 有（`1` 语义 + `7` 声学） | $O(QKD_c)$ | 并行分支 + 语义蒸馏 | 每层 `2,048` | 彻底解耦语义与声学梯度；部署需双脑/延迟排布（详见[第 18 章](18_omni-backbone-multicodebook-tmrope.md)） |
| **FSQ** | **无**（固定正交格点） | $O(D_{\mathrm{fsq}})$ | 零可训码本，天然零死码 | `1,000～65,536` | 无承诺损失、超参极少；偶数级须做半宽预平移 |
| **LFQ / BSQ** | **无**（超立方体/球面顶点） | $O(L)$（单比特 $O(1)$） | 熵惩罚 + BSQ 球面有界误差 | $2^{12} \dots 2^{18}$ | 轻松突破单码本超大词表；超低比特下高次谐波依赖强解码器 |

想立刻亲手拖动 RVQ 码本层数滑块、切换前沿编解码预设并单独试听“被量化丢弃的纯残差 $(x - \hat{x})$”，可以直接展开下方嵌入的 **Lab 1（Sim-03）** 离线微模拟器，依次勾选普通话四声 `/ma/` 反例并切换残差通道听辨高频擦音流失：

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1" data-sim-title="Lab 1 (Sim-03) 互动微模拟器：真实 RVQ / FSQ 量化与梅尔失真实验室">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 1 真实 RVQ / FSQ 量化与梅尔失真实验室
      <span class="sim-embed-sub">切换前沿编解码预设、拖动教学 RVQ 深度滑块（Q=1..8 / PCM），勾选普通话四声反例并切至量化残差通道实听</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab01_mel_rvq_codec.html" target="_blank" rel="noopener">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-6-5"></a>

## 6.5 跨章接力导引、本章自检与核心习题

> **章节演进接力箱**：
>
> - **下一步（[详见第 7 章](07_four-gen-codecs-and-audio-vae.md)）**：带着本章的比特率铁三角、抗坍缩工具箱与 Split-RVQ/FSQ/BSQ 原语，全景解剖四代 14+ 款主力神经音频 Codec 的真实配置与全频带连续 Audio-VAE（详见第 7 章）。
> - **上游语义教师（[详见第 8 章](08_ssl-jepa-sylber-unified-encoders.md)）**：深入拆解本章作为“冻结语义教师”引用的 HuBERT、WavLM、BEATs、Sylber 与 WavJEPA 自监督表征训练机理（详见第 8 章）。
> - **下游发声接口与独立声码器（[详见第 34 章](34_pluggable-talker-text-frontend-vocoders.md)）**：原属于旧版单章的可插拔发声接口、双流文本卫生、`g2pW` 多音字消歧、Griffin-Lim 相位重建、独立神经声码器（棋盘伪影与零咔哒环形缓冲）及首音延迟预算，已按“先底理、后整机、再发声服务”的顺序统一归口至[第 34 章](34_pluggable-talker-text-frontend-vocoders.md)。
> - **独立题解隔离说明**：以下保留本章 Layer 1 核心题干与核验入口，完整数值解析与非循环断言归口独立题解卷（[`exercises/ex17_pluggable-speech-output-codecs.md#e17-01`](../exercises/ex17_pluggable-speech-output-codecs.md#e17-01)）与内核 [`codes/kernels/g24_vq_ste_ema_fsq.py`](../codes/kernels/g24_vq_ste_ema_fsq.py)。

<div id="q-e06-01"></div>

1. **`E06-01`（比特率三维铁三角与 `6.25 Hz` 极限辨析）**：依据式 `(6-1)` 与 `(6-2)`，计算一套 `f_r = 12.5 Hz`、16 层码本、每层词表 `K = 2,048` 的神经 Codec 总比特率与单帧物理攒帧下界；再结合 `arXiv:2606.16969`，区分“离线按固定秒数切分引发的训练上下文饥饿”与“实时全双工对话的物理攒帧红线”这两类截然不同的 `6.25 Hz` 边界。

<div id="q-e06-02"></div>

2. **`E06-02`（MR-STFT 对数幅度放大与 DAC 7 尺度窗长）**：仿照 `§6.2.1`，设某帧真实两频点幅度谱为 `[20, 2]`，重建谱因高频衰减变为 `[20, 0.5]`（忽略 $\varepsilon$）。分别手算线性谱收敛项 $\mathcal{L}_{\mathrm{sc}}$ 与对数幅度 $L_1$ 项 $\mathcal{L}_{\mathrm{mag}}$；再结合 `44.1 kHz` 采样率，定量说明为何 DAC 7 尺度 Mel 损失必须同时保留 `32` 样点极短窗与 `2048` 样点极长窗。

<div id="q-e06-03"></div>

3. **`E06-03`（MPD 质数周期与 EnCodec 梯度均衡器手算）**：证明为何多周期判别器 MPD 选择质数集 $\{2, 3, 5, 7, 11\}$ 优于合数集 $\{2, 4, 6, 8, 10\}$；再设某步两路梯度为 $\mathbf{g}_{\mathrm{rec}} = [0.03,\; 0.04]$、$\mathbf{g}_{\mathrm{adv}} = [-3.0,\; 4.0]$，目标权重比 $\lambda_{\mathrm{rec}}:\lambda_{\mathrm{adv}} = 4:1$（$R_{\mathrm{ref}} = 1.0$），按式 `(6-5)` 手算并对比朴素加权求和与 EnCodec 梯度均衡器的最终注入梯度及模长占比。

<div id="q-e06-04"></div>

4. **`E06-04`（VQ-STE 解析梯度与 `$1/4$ vs $3/8$` 反例复现）**：给定单帧 $\mathbf{z}_e = [5, 1]$、码本 $\mathbf{e}_0 = [3, 1]$ 与 $\mathbf{e}_1 = [20, 20]$，$\beta_{\mathrm{cmt}} = 0.25$，上游梯度 $\partial \mathcal{L}_{\mathrm{rec}} / \partial \mathbf{z}_q = [0.2, -0.4]$。按式 `(6-6)`–`(6-7)` 手算全部损失与解析梯度，并用 `g24_vq_ste_ema_fsq.py::vq_ste_forward_backward` 核验；再复算 `§6.3.1` 的一维 Voronoi 反例，解释为何 STE 在 $z_e = 7/16$ 处会产生与真实梯度完全相反的更新方向。

<div id="q-e06-05"></div>

5. **`E06-05`（DAC 超球面证明、SimVQ 矩阵更新与 Rotation Trick 对拍）**：设 SimVQ 冻结码本 $\mathbf{C} = \begin{bmatrix}1 & 0\\ 0 & 1\\ 1 & 1\end{bmatrix}$、$\mathbf{W} = \mathbf{I}_2$，若单帧输入改为 $\mathbf{z}_e = [1, 3]$（学习率 $\eta = 0.1$），按式 `(6-10)` 手算新有效码本 $\tilde{\mathbf{C}}'$ 并验证未命中码字的非零位移；再对 $\mathbf{z}_e = [3, 0]$、$\mathbf{e}_{k^*} = [0, 6]$ 与上游梯度 $\mathbf{g}_q = [0, 2]$，按式 `(6-11)` 手算对比 STE 与 Rotation Trick 各自的回传梯度。

<div id="q-e06-06"></div>

6. **`E06-06`（并行 Split-RVQ 源码真值与配置标本验算）**：结合式 `(6-13)` 与图 6-11（`PF-04`），证明并行 Split-RVQ 为何能在不让声学支路吃进串联残差 $\mathbf{Z} - \mathbf{Z}_{\mathrm{sem}}$ 的前提下解耦语义蒸馏与高频重建梯度；再核对标本 [`08_kyutai_mimi_config.json`](../assets/configs/specimens/08_kyutai_mimi_config.json)，重新验算总下采样倍率 `1,920`、`25 Hz` 侧 `sliding_window = 250` 对应的真实 `10.0 s` 历史窗长以及 `1.10 kbps` 比特率。

<div id="q-e06-07"></div>

7. **`E06-07`（FSQ 奇偶预平移与 `L=[3,3,2]` 双射核验）**：借助式 `(6-14)` 验证 `L = [3, 3, 2]` 网格下 `ID = 11` 与 `ID = 14` 对应的非负格码 $\mathbf{d}$ 与中心坐标 $\mathbf{q}$；再以偶数网格 `L = [4, 4]` 为例，证明若省略预平移 $+h_j$ 将丢失 `7 / 16` 个网格点，并用 `g24_vq_ste_ema_fsq.py::fsq_quantize` 验证满覆盖 `16 / 16`。

<div id="q-e06-08"></div>

8. **`E06-08`（LFQ 熵惩罚与 BSQ 球面误差上界手算）**：解释式 `(6-15)` 中条件熵与边际熵各自在防止码本坍缩中的分工；再取 $L = 4$ 的输入向量 $\mathbf{z} = [-4,\; 2,\; 2,\; -1]$，按式 `(6-16)` 手算球面单位化向量 $\mathbf{u}$、二值球面投影 $\hat{\mathbf{u}}$、精确平方误差 $\|\mathbf{u} - \hat{\mathbf{u}}\|_2^2$ 与理论最坏上界 $2(1 - 1/\sqrt{L})$，并说明为何 BSQ 能将熵惩罚复杂度由 $O(2^L)$ 压至 $O(L)$。

<div id="cap-06"></div>

- **系统设计大题 `CAP-06`（面向普通话实时语音基座的 `12.5 Hz / 1.1 kbps` 抗坍缩离散编解码器训练方案）**：某团队计划自研一款服务于中英双语实时对话系统的因果流式神经音频 Codec，硬指标为：① 采样率 `24 kHz`、帧率锁定 `12.5 Hz`、总码率不超过 `1.2 kbps`；② 全部码本层利用率须高于 `98%`，杜绝深层死码坍塌；③ 首层语义码须与下游文本语言建模高度对齐，同时在普通话四声 `/ma/` 与 `4～8 kHz` 高频擦音上无明显声调拉平与金属嗡鸣；④ 支持按带宽弹性裁剪至 `0.55 kbps` 应急通话档。请基于本章全部数学工具，给出量化器拓扑选型（对比串联 RVQ vs 并行 Split-RVQ vs FSQ/BSQ）、损失与判别器组合（含梯度均衡策略）、训练切片长度纪律、抗坍缩与 Quantizer Dropout 调度，以及包含 `rb_m2` 听辨与下游可写性探测在内的完整验收方案。

---

## 延伸阅读与核心文献

1. **向量量化基石、抗坍缩与隐式无码本量化**：van den Oord, A. et al. (2017), *Neural Discrete Representation Learning (VQ-VAE)* (`arXiv:1711.00937`); Mentzer, F. et al. (2023), *Finite Scalar Quantization: VQ-VAE Made Simple (FSQ)* (`arXiv:2309.15505`); Yu, L. et al. (2023), *Language Model Beats Diffusion — Tokenizer is Key to Visual Generation (LFQ)* (`arXiv:2310.05737`); Zhao, Y. et al. (2024), *Image and Video Tokenization with Binary Spherical Quantization (BSQ)* (`arXiv:2406.07548`); Fifty, C. et al. (2024), *Restructuring Vector Quantization with the Rotation Trick* (`arXiv:2410.06424`); Zhu, Y. et al. (2024), *Addressing Representation Collapse in Vector Quantized Models with One Linear Layer (SimVQ)* (`arXiv:2411.02038`).
2. **神经音频 Codec 重建损失、对抗判别器与语义-声学解耦**：Kong, J. et al. (2020), *HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis* (`arXiv:2010.05646`); Zeghidour, N. et al. (2021), *SoundStream: An End-to-End Neural Audio Codec* (`arXiv:2107.03312`); Défossez, A. et al. (2022), *High Fidelity Neural Audio Compression (EnCodec)* (`arXiv:2210.13438`); Kumar, R. et al. (2023), *High-Fidelity Audio Compression with Improved RVQGAN (DAC)* (`arXiv:2306.06546`); Zhang, X. et al. (2023), *SpeechTokenizer: Unified Speech Tokenizer for Speech Large Language Models* (`arXiv:2308.16692`); Défossez, A. et al. (2024), *Moshi: a speech-text foundation model for real-time dialogue* (`arXiv:2410.00037`); *XY-Tokenizer: Mitigating the Semantic-Acoustic Conflict in Low-Bitrate Speech Codecs* (`arXiv:2506.23325`).
3. **超低帧率边界与前瞻拓展**：*Probing Low Frame Rate Degradation in Neural Audio Codecs* (`arXiv:2606.16969`); Della Libera, L. et al. (2025), *FocalCodec: Low-Bitrate Speech Coding via Focal Modulation Networks* (`arXiv:2502.04465`); Li, J. et al. (2025), *DualCodec* (`arXiv:2505.13000`); *Qwen3-TTS Technical Report* (`arXiv:2601.15621`); *MOSS-Audio-Tokenizer* (`arXiv:2602.10934`).
