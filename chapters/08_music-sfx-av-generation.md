# 第 8 章 · 音乐、音效、原生音视频生成与指令分离

🌐 **简体中文** ｜ [English](../chapters_en/08_music-sfx-av-generation.md)

推开录音棚大门，除了语音之外还有三类截然不同的听觉任务：根据一句“暴雨夜里玻璃杯摔在瓷砖上”合成全频带环境音效；把歌词与风格提示变成四分钟主歌副歌分明、人声与伴奏严丝合缝的完整立体声歌曲；或者看着无声视频配出毫秒级贴合的拟音，以及凭一句描述、一帧视觉掩码或几段时间戳把混音里的单一乐器干净剥离出来。

第 5～7 章已经覆盖语音合成、多流全模态主干与音频理解推理。本章作为第二部分收官，围绕一条统一主线展开：连续音频自编码器（VAE）配合零初始化自适应层归一化（`AdaLN-Zero`）扩散变换器（DiT）与最优传输条件流匹配（OT-CFM），如何从 10 秒音效扩展到多分钟全曲结构、原生音视频联合扩散以及双轨混音一致性分离。

为什么把音乐、音效、音视频生成与指令分离排在第 6～7 章之后？因为合成四分钟结构完整的歌曲、为无声视频对齐拟音以及按自然语言剥离单轨乐器，都需要直接复用第 6 章的双脑宏观规划与多流时钟思想，并借助第 7 章的跨模态语义理解前端（如 MLLM 声学剧本规划、CLAP/T5 与视觉编码条件）才能驾驭复杂多事件指令。

> **前置与双轨阅读指引**：本章属于 **关卡 2b（Gate 2b）**，默认读者已了解[第 0 章](00_math-foundations.md)的 STFT/梅尔谱与 RoPE、[第 3 章](03_neural-codecs-tokenizers.md)的连续 VAE 与神经编解码器，以及[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2) 的 OT-CFM 直线流、Euler/中点积分与无分类器引导（CFG）。
>
> - **双轨读法**：首遍顺读 §8.1～§8.4 主干与 5 道核心练习，二遍再展开各题提示与答案及拓展练习抽屉。
> - **代码与生态入口**：全章 16 道零 GPU 纯 NumPy 验证脚本位于 [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py)（推荐用 `scripts/omni_lab.py run E08-YY --trace` 逐题直跑），全量 268 仓模型谱系、同口径榜单与四层许可核验见[全景生态看板](../site/ecosystem.html)、[HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) 与 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。

> **最小操作指标盒 #3（音乐、音效、音视频生成与分离核心口径）**：以下五项指标贯穿全章，完整定义与四条音频评测红线见[第 15 章](15_evaluation-benchmarks-selection.md)与[附录 C §23.3](23_appendix-advanced-math.md#sec-23-3)。其中 **FAD** 可理解为把真实录音与生成音频的特征点各看作一团高维“高斯椭圆云”，同时量出两团云中心点的距离和胖瘦朝向的差异；**SI-SDR** 则是逐采样点严格对齐波形，哪怕生成音色听起来一模一样、仅整体漂移 `1 ms`，在 `250 Hz` 处波峰已撞上零点，得分仍会瞬间崩塌。
>
> | 指标 | 方向 | 最小操作含义 | 工程红线提示 |
> |---|---|---|---|
> | **FAD** | $\downarrow$ 越低越好 | 真实集与生成集在冻结音频编码器特征空间的高斯 Fréchet 距离 | 16 kHz VGGish-FAD 对高频失真不敏感，44.1/48 kHz 音乐须配文本音频对齐特征（CLAP）或全频带神经编解码特征（EnCodec） |
> | **KLD** | $\downarrow$ 越低越好 | 真实与生成音频在事件分类器输出标签分布上的 KL 散度 | 仅衡量事件类别配对，不反映立体声像与音色质感 |
> | **CLAPScore** | $\uparrow$ 越高越好 | 生成音频与文本提示在 CLAP 共享球面空间的余弦相似度 | 存在词袋偏置与顺序盲区，不能替代真人盲听 |
> | **DeSync** | 绝对偏差 $\downarrow$ 越小越好 | 音画同步判别网络（如 Synchformer）或起音互相关估计的音画时间偏移（ms） | 带符号偏移另按 ITU-R BT.1359 判窗：声滞后为负（至 $-125\ \mathrm{ms}$），声超前为正（至 $+45\ \mathrm{ms}$） |
> | **SI-SDR** | $\uparrow$ 越高越好 | 消除非零线性幅值缩放后的目标源信噪失真比（dB） | 分离任务须同时报告相对原始混音的增益 **SI-SDRi** 与残余串音，生成式相移会使原式失效 |

### 本章核心符号速查

| 符号 | 中文含义与工程角色 | 维度 / 单位 / 索引约定 |
|---|---|---|
| $\tau,\ \mathbf{z}_0,\ \mathbf{z}_1$ | 连续流时间、高斯先验噪声与干净音频潜变量 | $\tau\in[0,1]$；$\mathbf{z}_0,\mathbf{z}_1\in\mathbb{R}^{T\times D}$ |
| $\boldsymbol{\gamma},\ \boldsymbol{\beta},\ \boldsymbol{\alpha}$ | AdaLN-Zero 尺度增量、平移偏置与残差水阀 | 各 $\in\mathbb{R}^{D}$；零初始化令 $\mathbf{Y}=\mathbf{Z}=\mathbf{X}$ |
| $w_{\mathrm{cfg}},\ w_1,\ w_2$ | 单条件引导与 Dual-CFG 双模态独立引导权重 | 非负实标量；双条件安全预算通常守住 $w_1+w_2\le 9$ |
| $D,\ f_r,\ \mu_{\mathrm{bias}},\ \sigma_{\mathrm{jit}}$ | 曲目时长、潜帧率、单小节拍速偏置与随机抖动 | $D$ 单位 s；$f_r$ 单位 Hz；偏置与抖动单位 ms |
| $\Delta_{\mathrm{AV}},\ \tau_{\mathrm{lag}}$ | 全书统一 ITU-R 音画偏移与脚本声滞后量 | $\Delta_{\mathrm{AV}}=t_{\mathrm{video}}-t_{\mathrm{audio}}=-\tau_{\mathrm{lag}}$（负值声滞后，正值声超前） |
| $r_v,\ r_a,\ \theta_j$ | 视频潜帧率、音频潜帧率与 RoPE 旋转角频率 | 音频角频率乘 $r_v/r_a$ 与视频物理秒锁相 |
| $\mathbf{z}_{\mathrm{tgt}},\ \mathbf{z}_{\mathrm{res}},\ \mathbf{e}_{\mathrm{cons}}$ | SAM Audio 双轨潜变量与波形混音守恒残差 | 双轨各 128d 拼为 256d；$\mathbf{e}_{\mathrm{cons}}=\mathbf{x}_{\mathrm{mix}}-(\hat{\mathbf{s}}_{\mathrm{tgt}}+\hat{\mathbf{s}}_{\mathrm{res}})$ |

### 本章核心索引（小节 → 主干公式 / 配图 / 实验）

| 本章小节 | 主干公式 | 配套配图与试听 | 对应实验 / 练习 |
|---|---|---|---|
| §8.1 音效生成：AdaLN-Zero、$v$-预测、掩码重绘与 REPA（[§8.1](#sec-8-1)） | 式 `(8-1)`～`(8-5)` | 图 113、图 40、图 41、Lab 3 | [`E08-01`](#e08-01)～[`E08-07`](#e08-07) |
| §8.2 全曲音乐生成与长时节拍结构控制（[§8.2](#sec-8-2)） | 式 `(8-6)` | 图 42 | [`E08-08`](#e08-08)、[`E08-09`](#e08-09) |
| §8.3 视频配音（V2A）、Scaled-RoPE 与原生音视频联合生成（[§8.3](#sec-8-3)） | 式 `(8-7)`～`(8-10)` | 图 8-SVG-1、图 43、图 114、2 段 WAV | [`E08-10`](#e08-10)～[`E08-12`](#e08-12) |
| §8.4 指令音频编辑与多提示分离（Meta SAM Audio，[§8.4](#sec-8-4)） | 式 `(8-11)`～`(8-14)` | 图 115、图 44、4 段 WAV | [`E08-13`](#e08-13)～[`E08-16`](#e08-16) |

---

<a name="sec-8-1"></a>

## 8.1 潜在扩散与流匹配音效生成：AdaLN-Zero、v-预测与 REPA

与语音主要集中在 $80\ \mathrm{Hz}\sim 8\ \mathrm{kHz}$、受人类声道强约束不同，通用音效（SFX）与拟音（Foley）覆盖 $20\ \mathrm{Hz}\sim 20\ \mathrm{kHz}$ 全频带，同时包含极窄瞬态冲击、宽带噪声织体与复杂空间混响。早期工作采用 2D 卷积 U-Net 在梅尔谱上做噪声预测扩散，但把梅尔谱当图片平移存在物理失配：把 $200\ \mathrm{Hz}$ 的低频共振平移到 $4000\ \mathrm{Hz}$ 会彻底改变物体材质与听感。

换成**连续音频 VAE + 一维扩散变换器（1D DiT）+ 流匹配（OT-CFM）**后，编码器先把每帧 $40\sim 46\ \mathrm{ms}$ 的全频带状态压缩为单个连续向量，再由全局自注意力沿时间轴做任意跨度建模。流时间 $\tau \in [0, 1]$ 与条件向量在每一层通过零初始化门控调节信号幅度，使数十层深网起步稳定，并在 $10\sim 25$ 步积分内合成高保真宽带波形。

<a name="sec-8-1-1"></a>

### 8.1.1 AdaLN-Zero 零初始化水阀（核心机制 1）

**物理直觉**：把每层自注意力与前馈网络（FFN）上的三组 AdaLN-Zero 参数想象成录音台上的三排调音旋钮——$\boldsymbol{\gamma}$ 是通道增益旋钮（调信号幅度）、$\boldsymbol{\beta}$ 是直流偏置旋钮（抬高或压低基线）、出口处的 $\boldsymbol{\alpha}$ 则是一只总控水阀。训练第 0 步时把水阀拧紧（$\boldsymbol{\alpha}=\mathbf{0}$），音频潜特征直接沿残差主干原封不动流到输出，深层网络起步不会因为随机权重叠加而发散。

给定音频潜序列 $\mathbf{X} \in \mathbb{R}^{T \times D}$ 与条件汇总向量 $\mathbf{c}_{\mathrm{emb}} \in \mathbb{R}^{D_c}$（由连续流时间 $\tau \in [0, 1]$ 的正弦傅里叶嵌入与时长、全局条件相加而成），单个 DiT 块先经零初始化线性层回归六组调制参数：

$$\bigl[\boldsymbol{\gamma}_1,\; \boldsymbol{\beta}_1,\; \boldsymbol{\alpha}_1,\; \boldsymbol{\gamma}_2,\; \boldsymbol{\beta}_2,\; \boldsymbol{\alpha}_2\bigr] = \mathbf{W}_{\mathrm{mod}}\,\mathrm{SiLU}(\mathbf{c}_{\mathrm{emb}}) + \mathbf{b}_{\mathrm{mod}} \in \mathbb{R}^{6D} \tag{8-1}$$

> **符号速译**：$\mathbf{c}_{\mathrm{emb}} \in \mathbb{R}^{D_c}$ 为融合流时间 $\tau$、时长与多模态信息的条件汇总向量；$\mathrm{SiLU}(\cdot)$ 为平滑激活函数（$x\cdot\sigma(x)$，零点附近可导且梯度平顺）；$\mathbf{W}_{\mathrm{mod}}, \mathbf{b}_{\mathrm{mod}}$ 为零初始化调制投影权重与偏置；输出依次拆分为自注意力与 FFN 两级子层的尺度 $\boldsymbol{\gamma}$、平移 $\boldsymbol{\beta}$ 与残差门控 $\boldsymbol{\alpha}$（各 $\in \mathbb{R}^{D}$）。

随后在无仿射层归一化 $\mathrm{LN}(\cdot)$ 之后执行尺度平移与门控残差更新（注意六组参数只有通道维 $D$，运算时会沿时间轴全部 $T$ 帧广播共享同一排调音旋钮）：

$$\begin{aligned}
\mathbf{H}_1 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_1\bigr) \odot \mathrm{LN}(\mathbf{X}) + \boldsymbol{\beta}_1, \qquad
\mathbf{Y} = \mathbf{X} + \boldsymbol{\alpha}_1 \odot \mathrm{Attn}(\mathbf{H}_1), \\
\mathbf{H}_2 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_2\bigr) \odot \mathrm{LN}(\mathbf{Y}) + \boldsymbol{\beta}_2, \qquad
\mathbf{Z} = \mathbf{Y} + \boldsymbol{\alpha}_2 \odot \mathrm{FFN}(\mathbf{H}_2)
\end{aligned} \tag{8-2}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{X},\ \mathbf{Y},\ \mathbf{Z}$ | 状态 | 音频潜序列经过自注意力前、中、后的帧特征 | $\in \mathbb{R}^{T\times D}$，$T$ 为帧数，$D$ 为隐藏维 |
| $\mathrm{LN}(\cdot)$ | 算子 | 去掉可学习缩放偏置的无仿射层归一化 | 逐帧零均值、单位方差输出 $\in \mathbb{R}^{T\times D}$ |
| $\boldsymbol{\gamma}_1,\ \boldsymbol{\gamma}_2$ | 调控 | 相对单位缩放的增量偏移，写为 $1+\boldsymbol{\gamma}$ 防止零点锁死 | $\in \mathbb{R}^{D}$，初始化为 $\mathbf{0}$ |
| $\boldsymbol{\beta}_1,\ \boldsymbol{\beta}_2$ | 调控 | 注入条件语义的通道级平移偏置 | $\in \mathbb{R}^{D}$，初始化为 $\mathbf{0}$ |
| $\boldsymbol{\alpha}_1,\ \boldsymbol{\alpha}_2$ | 调控 | 残差支路出口门控“水阀” | $\in \mathbb{R}^{D}$，初始化为 $\mathbf{0}$ 实现严格恒等直通 |

**30 秒单帧 4 步手算与退化极限检验**：零初始化下 $\mathbf{W}_{\mathrm{mod}}=\mathbf{0}, \mathbf{b}_{\mathrm{mod}}=\mathbf{0}$，式 `(8-1)` 全零，代入式 `(8-2)` 得 $\mathbf{Y}=\mathbf{Z}=\mathbf{X}$，单块雅可比 $\partial\mathbf{Z}/\partial\mathbf{X}=\mathbf{I}$（实验 `E08-01` 测得输出误差 `0.0`、雅可比偏差 `< 1e-9`）。待训练打开阀门，取单帧二维向量 $\mathbf{h}=[1.0, 3.0]^\top$、$\boldsymbol{\gamma}=[0.5, -0.5]^\top$、$\boldsymbol{\beta}=[2.0, -1.0]^\top$，四步算清变换过程：

| 步骤 | 运算操作 | 本步算式 | 输出向量 |
|---|---|---|---|
| `1` | 原始帧输入 | $\mathbf{h}$ | `[1.0, 3.0]` |
| `2` | 无仿射 $\mathrm{LN}$ | 减均值 `2.0`、除标准差 `1.0` | `[-1.0, 1.0]` |
| `3` | 通道缩放 $(1+\boldsymbol{\gamma})\odot\bar{\mathbf{h}}$ | `[1.5×(-1.0), 0.5×1.0]` | `[-1.5, 0.5]` |
| `4` | 叠加偏置 $+\boldsymbol{\beta}$ | `[-1.5+2.0, 0.5-1.0]` | **`[0.5, -0.5]`** |

**为何必须写 `(1+γ)` 而非裸写 `γ`？** 下表直接对照两种写法在第 0 步零初始化（$\boldsymbol{\gamma}=\mathbf{0},\ \boldsymbol{\alpha}=\mathbf{0}$）时的梯度命运：

| 缩放写法 | 第 0 步支路输入 $\mathbf{H}_1$ | 门控梯度 $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1$ 与缩放梯度 | 训练起步状态 |
|---|---|---|---|
| **裸写 `γ`**：$\boldsymbol{\gamma}\odot\mathrm{LN}(\mathbf{X})$ | 恒等于 $\mathbf{0}$，注意力输入清零 | $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1=\mathbf{0}$ 且 $\partial\mathcal{L}/\partial\boldsymbol{\gamma}_1=\mathbf{0}$ | 陷入双向零梯度死锁，水阀永远拧不开 |
| **标准 `(1+γ)`**：$(\mathbf{1}+\boldsymbol{\gamma})\odot\mathrm{LN}(\mathbf{X})$ | 保持 $\mathrm{LN}(\mathbf{X})\ne\mathbf{0}$ 正常通过 | $\sum_t(\partial\mathcal{L}/\partial\mathbf{Y}_t)\odot\mathrm{Attn}(\mathrm{LN}(\mathbf{X}))_t\ne\mathbf{0}$ | 门控梯度率先推开水阀，随后带动 $\boldsymbol{\gamma}$ 正常更新 |

![图113 音频流匹配 DiT 严格左到右数据流：AdaLN-Zero 显式调制连线与块外 Dual-CFG 和 REPA](../figures/fig113_concept_adaln_zero_dit.png)

**三步读懂图 113（确认恒等映射无破坏）**：

1. **左列阶段 ①（三路输入汇总）**：顶部条件汇总嵌入 $\mathbf{c}_{\mathrm{emb}}$ 融合流时间 $\tau$、时长与多模态条件 $\mathbf{c}$，经 `SiLU + 零初始化 MLP` 生成六路调制总线；中部是 `25 Hz` 连续音频潜态 $\mathbf{X}=\mathbf{z}_\tau$；底部文本（T5/CLAP）或视频（SigLIP-2）条件经汇总调制或序列拼接送入主干。
2. **中框阶段 ②（标准 AdaLN-Zero DiT 块，零多余 Cross-Attn）**：主干依次通过 `LN(X)×(1+γ1)+β1 → Self-Attn → ×α1 → +` 与 `LN(Y)×(1+γ2)+β2 → FFN → ×α2 → +`，两条支路出口均由零初始化水阀 $\alpha_1,\alpha_2$ 护航。图中明确没有插入破坏恒等映射的多余块内 Cross-Attn——文本与视频条件通过 $\mathbf{c}_{\mathrm{emb}}$ 调制或序列拼接进入联合注意力，从而在初始步严格保持 $\mathbf{Y}=\mathbf{Z}=\mathbf{X}$ 与 $\partial\mathbf{Z}/\partial\mathbf{X}=\mathbf{I}$。
3. **右列阶段 ③（块外推理与块外训练清晰分层）**：右上角在整张网络块外执行 Dual-CFG 速度场组合与 16 步 ODE 积分；右下角在训练期从中间层引出 REPA 语义对齐损失（式 `8-5`），推理时完全移除，不增推理开销。

<a name="sec-8-1-2"></a>

### 8.1.2 v-预测无奇点反演、OT-CFM 曲率对比与 Dual-CFG 增量边界（核心机制 2）

统一采用全书流时间符号 $\tau \in [0, 1]$：起点 $\tau=0$ 为标准高斯噪声 $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，终点 $\tau=1$ 为干净音频潜变量 $\mathbf{z}_1 = \mathcal{E}(\mathbf{x})$。

**物理直觉**：在极低信噪比（$\tau \to 0$，几乎全是噪声）处，直接预测噪声 $\boldsymbol{\epsilon}$ 再反推干净信号需要除以趋近零的信号系数 $\alpha_\tau$，微小的预测偏差会被放大十几倍；改用速度预测 **$v$-预测**（Stable Audio 1/2/Open 采用），相当于在单位圆上旋转正交基，反演时只做有界线性组合，彻底消除除零奇点。

在单位圆余弦调度 $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$、$\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$（满足 $\alpha_\tau^2 + \sigma_\tau^2 = 1$）下，前向加噪、速度目标与精确反演写为：

$$\begin{aligned}
\mathbf{z}_\tau &= \alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0, \qquad
\mathbf{v}_\tau = \alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1, \\
\mathbf{z}_1 &= \alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau, \qquad
\mathbf{z}_0 = \sigma_\tau \mathbf{z}_\tau + \alpha_\tau \mathbf{v}_\tau
\end{aligned} \tag{8-3}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tau$ | 索引 | 连续流时间，从纯噪声走向干净潜态 | 无量纲实数，$\tau \in [0, 1]$ |
| $\alpha_\tau,\ \sigma_\tau$ | 调控 | 单位圆余弦调度的信号与噪声幅值系数 | $\alpha_\tau=\sin(\frac{\pi}{2}\tau),\ \sigma_\tau=\cos(\frac{\pi}{2}\tau)$，满足 $\alpha_\tau^2+\sigma_\tau^2=1$ |
| $\mathbf{z}_0,\ \mathbf{z}_1,\ \mathbf{z}_\tau$ | 状态 | 高斯先验噪声、目标干净潜变量与当前带噪潜变量 | $\in \mathbb{R}^{T\times D}$ |
| $\mathbf{v}_\tau$ | 目标 | 沿单位圆切向定义的正交速度预测目标 | $\in \mathbb{R}^{T\times D}$，消元反演无分母奇点 |

**时钟指针切向量类比与 2 行标量还原手算**：把 $(\alpha_\tau, \sigma_\tau)$ 想象成表盘上随 $\tau$ 匀速旋转的时钟指针，带噪状态 $\mathbf{z}_\tau = \alpha_\tau\mathbf{z}_1 + \sigma_\tau\mathbf{z}_0$ 指向指针方向，而速度 $\mathbf{v}_\tau = \alpha_\tau\mathbf{z}_0 - \sigma_\tau\mathbf{z}_1$ 恰好是垂直于指针的切向量。由于 $\tau$ 增大时余弦项 $\sigma_\tau = \cos(\frac{\pi}{2}\tau)$ 递减、求导天然带出负号，因此 $\mathbf{v}_\tau$ 中 $\mathbf{z}_1$ 项的符号与轨迹相反，并与 $\mathbf{z}_\tau$ 严格正交。拿单个数直观验算（取 $z_0=1,\ z_1=2,\ \tau=0.5 \implies \alpha=\sigma=\sqrt{2}/2\approx 0.707107$）：

- **前向与切向速度**：$z_{0.5} = 0.707107\times 2 + 0.707107\times 1 \approx \mathbf{2.1213}$，$v_{0.5} = 0.707107\times 1 - 0.707107\times 2 \approx \mathbf{-0.7071}$；
- **无除法精确还原**：$\alpha_{0.5} z_{0.5} - \sigma_{0.5} v_{0.5} = 0.707107\times 2.121320 - 0.707107\times(-0.707107) = 1.5 + 0.5 = \mathbf{2.0} = z_1$。

**两行三角恒等消元与 $\epsilon$-预测对比**：把式 `(8-3)` 第一行两式分别乘以 $\alpha_\tau$ 与 $\sigma_\tau$ 做加减消元，利用 $\alpha_\tau^2 + \sigma_\tau^2 = 1$ 直接得到无分母的精确反演：

$$\begin{aligned}
\alpha_\tau\mathbf{z}_\tau - \sigma_\tau\mathbf{v}_\tau &= (\alpha_\tau^2+\sigma_\tau^2)\mathbf{z}_1 + (\alpha_\tau\sigma_\tau - \sigma_\tau\alpha_\tau)\mathbf{z}_0 = \mathbf{z}_1, \\
\sigma_\tau\mathbf{z}_\tau + \alpha_\tau\mathbf{v}_\tau &= (\sigma_\tau\alpha_\tau - \alpha_\tau\sigma_\tau)\mathbf{z}_1 + (\sigma_\tau^2+\alpha_\tau^2)\mathbf{z}_0 = \mathbf{z}_0
\end{aligned}$$

其中交叉项恰好一正一负抵消，全程无需任何除法。反观传统 $\epsilon$-预测（直接预测噪声 $\hat{\boldsymbol{\epsilon}}\approx\mathbf{z}_0$），反推干净信号必须除以信号系数 $\alpha_\tau$：

$$\hat{\mathbf{z}}_1^{(\epsilon)} = \frac{\mathbf{z}_\tau - \sigma_\tau\,\hat{\boldsymbol{\epsilon}}}{\alpha_\tau}$$

式中分母 $\alpha_\tau$ 在 $\tau\to 0$ 极低信噪比区趋近于 `0`，会成倍放大预测偏差。取 $\tau=0.05$（$\alpha_{0.05}\approx 0.07846,\ \sigma_{0.05}\approx 0.99692,\ \mathrm{SNR}\approx\mathbf{-22.08\ \mathrm{dB}}$），固定 $\mathbf{z}_\tau$ 并施加 `+0.001` 预测扰动，下表对比两种预测方式（实验 `E08-02` 精确反演误差仅浮点精度 $2.22\times 10^{-16}$；退化极限 $\tau=0.5$ 时 $\alpha=\sigma=\sqrt{2}/2$，两者增益均为 `1.0`）：

| 预测目标 | 干净信号反演公式 | $\tau=0.05$ 误差放大倍数 | `+0.001` 扰动还原误差 |
|---|---|---|---|
| **$\epsilon$-预测**（预测噪声） | $(\mathbf{z}_\tau - \sigma_\tau\hat{\boldsymbol{\epsilon}})/\alpha_\tau$ | $\sigma_\tau/\alpha_\tau\approx\mathbf{12.71\times}$ | `-0.012706`（低信噪比剧烈放大） |
| **$v$-预测**（式 `8-3` 切向速度） | $\alpha_\tau\mathbf{z}_\tau - \sigma_\tau\hat{\mathbf{v}}_\tau$ | $\sigma_\tau\approx\mathbf{0.9969\times}$ | **`-0.000997`**（有界平滑无奇点） |

**与 OT-CFM 直线流的增量对比（回引[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2) 式 `5-9`～`5-10`）**：第 5 章已完整推导 OT-CFM 匀速直线插值 $\mathbf{z}_\tau=(1-\tau)\mathbf{z}_0+\tau\mathbf{z}_1$ 与常速度回归目标 $\mathbf{u}_\tau=\mathbf{z}_1-\mathbf{z}_0$。在宽带音效与长曲生成中，OT-CFM 取代式 `(8-3)` 三角弯曲路径的关键优势是**路径曲率归零**：对式 `(8-3)` 求二阶导得加速度 $\ddot{\mathbf{z}}_\tau=-(\frac{\pi}{2})^2\mathbf{z}_\tau$，正交端点弧弦曲折度 $\rho_{\mathrm{len}}=\pi/(2\sqrt{2})\approx 1.1107$；而 OT-CFM 加速度恒为零，曲折度为 `1`、曲率为 `0`。

实验 `E08-03` 在四维潜向量上验证了这一阶数律：弯曲 VP 轨迹在 4 步 Euler 下终点误差达 `0.2895`，换 4 步中点法（RK2，共 8 次前向）降至 `0.0204`，16 步中点法再压至 `0.0014`；OT-CFM 直线轨迹 1 步 Euler 即精确归零。真实网络因多条条件路径在空间交叉、平方损失输出条件期望 $\mathbb{E}[\mathbf{z}_1-\mathbf{z}_0\mid\mathbf{z}_\tau,\tau,\mathbf{c}]$ 而仍需 $10\sim 25$ 步积分，进一步压缩至 1～4 步的 MeanFlow 蒸馏见[第 14 章 §14.4](14_streaming-serving-edge.md#sec-14-4)。

**Dual-CFG 跨模态排序与削波红线（回引[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2) 式 `5-16`）**：当音频生成同时受两组异质条件 $(\mathbf{c}_1, \mathbf{c}_2)$ 控制（如视频画面 $\mathbf{c}_v$ 与文本音色 $\mathbf{c}_t$，或歌词与风格标签），把第 5 章式 `(5-16)` 的块外三路链式差分展开为三行：

$$\begin{aligned}
\tilde{\mathbf{v}}_\theta(\mathbf{z}_\tau, \tau)
&= \mathbf{v}_\theta(\varnothing, \varnothing) \\
&\quad + w_1\Bigl(\mathbf{v}_\theta(\mathbf{c}_1, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\Bigr) \\
&\quad + w_2\Bigl(\mathbf{v}_\theta(\mathbf{c}_1, \mathbf{c}_2) - \mathbf{v}_\theta(\mathbf{c}_1, \varnothing)\Bigr)
\end{aligned}$$

其中第一行是无条件底噪速度，第二行以权重 $w_1$ 单独拉入首要条件 $\mathbf{c}_1$ 的净增量，第三行在已固定 $\mathbf{c}_1$ 的前提下以权重 $w_2$ 仅提取次要条件 $\mathbf{c}_2$ 的增量语义。打个生活比方：配乐时应先让鼓手盯着无声画面踩准每一个撞击重拍（固定时序骨架 $\mathbf{c}_1$），再请音色师在不挪动鼓点的前提下按文本提示把鼓皮调成潮湿木质或清脆金属（微调音色 $\mathbf{c}_2$）；由贝叶斯链式法则可知该分解不可交换，**时序锚点更严的模态（视频帧或歌词）须排在首位 $\mathbf{c}_1$**。

实操还须盯紧 VAE 流形半径带来的削波上限：正相关双增量会斜切 $(w_v, w_t)$ 平面，当联合权重越过动态余量时引发高频金属啸叫，且每步需 3 次网络前向（为单 CFG 的 `1.5×`）。下表列出实验 `E08-05` 固定 $w_1=3.0$、截断半径 `3.5` 时的四档削波实测：

| 文本权重 $w_2$（固定 $w_1=3.0$） | 合成速度模长 $\Vert \tilde{\mathbf{v}}\Vert _2$ | 越界削波溢出量（超半径 `3.5`） | 听感状态 |
|---|---|---|---|
| `1.0` | `2.587` | **`0.000000`** | 落在流形安全区内，音色自然 |
| `3.0` | `3.836` | `0.336014` | 轻度触边，高频开始发硬 |
| `6.0` | `6.308` | `2.808328` | 明显越界，出现金属过饱和 |
| `10.0` | `9.879` | **`6.379018`** | 严重削顶啸叫，瞬态波形失真 |

![图40 Dual-CFG 双条件权重帕累托等高面与同参数三步速度矢量几何分解](../figures/fig40_ch08_dual_cfg_pareto.png)

**三步读懂图 40**：① 左图 (a) 黄色虚线 $w_v=w_t$ 为单标量 CFG 轨道，最高仅到 `(3.6, 3.6)`，再加码会撞穿红虚点线 $w_v+w_t>9$ 削波红线；放开两轴后红星 `(w_v=4.4, w_t=2.7)` 落入深蓝最优区。② 右图 (b) 以同参数矢量几何印证：绿色 Dual-CFG 在不推高音色过饱和的前提下独立放大横轴视觉节拍牵引力。③ 调参时守住 $w_v+w_t\le 9$，优先把较高权重给时序卡点模态。

<a name="sec-8-1-3"></a>

### 8.1.3 时长条件、掩码 ODE 局部重绘与 REPA 语义对齐（核心机制 3）

**时长条件与掩码 ODE 重绘**：Stable Audio（`arXiv:2402.04825`）向模型注入片段起点 `seconds_start` 与总时长 `seconds_total` 嵌入，使模型区分“180 秒长曲前奏”与“10 秒独立短音效”（实验 `E08-04` 中二者 10 秒窗口嵌入余弦仅 `0.4950`，前奏对比尾奏低至 `0.3009`）。

若要在不重生成整曲的前提下修补局部瑕疵区间（Inpainting / DAW 重绘），记已知潜序列为 $\mathbf{z}_{\mathrm{known}}$、二值掩码为 $\mathbf{m}_{\mathrm{bin}}\in\{0,1\}^{T}$（`1` 为待重绘区，`0` 为保留区）。把正在去噪的音频想象成笼罩在雾气里的雕塑：在流时间 $\tau=0.2$ 时待重绘区还有 `80%` 浓雾，如果直接把完全清晰的保留区硬贴在旁边，接缝就会像晴天撞上浓雾墙产生突变爆音；因此每一步都要按当前进度 $\tau$ 给保留区也罩上**同浓度雾气**，等 $\tau$ 走到 `1` 时全段一起散雾无缝贴合：

$$\mathbf{z}_\tau^{\mathrm{clamp}} = \mathbf{m}_{\mathrm{bin}} \odot \mathbf{z}_\tau + (\mathbf{1} - \mathbf{m}_{\mathrm{bin}}) \odot \bigl((1-\tau)\mathbf{z}_0 + \tau \mathbf{z}_{\mathrm{known}}\bigr) \tag{8-4}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{m}_{\mathrm{bin}}$ | 调控 | 时间维二值掩码，`1` 标待重绘区、`0` 标保留区 | $\in\{0,1\}^T$ |
| $\mathbf{z}_{\mathrm{known}},\ \mathbf{z}_0$ | 输入 | 保留区干净上下文潜序列与全段共享的初始高斯噪声 | 各 $\in\mathbb{R}^{T\times D}$ |
| $\mathbf{z}_\tau^{\mathrm{clamp}}$ | 目标 | 经同浓度加噪钳位后送入本步 ODE 的完整潜态 | $\in\mathbb{R}^{T\times D}$；$\tau=1$ 时保留区精确回归 $\mathbf{z}_{\mathrm{known}}$ |

> **30 秒边界修复验算**：实验 `E08-06` 抹去隐藏区 `[10, 22)`，仅由可见边界第 9、22 帧线性插值出目标 $h$，并构造一个有精确解析解的**积分器测试玩具标尺** $\mathrm{d}z/\mathrm{d}\tau=h-z$（非真实神经网络速度场，精确解为 $z(1)=h+(z_0-h)/e$，其中自然常数倒数 $1/e\approx 36.8\%$ 是单位时长衰减后残留的初始噪声占比）。16 步中点法使 20 帧保留区最大误差严格为 **`0.0`**，隐藏区相对解析解的数值积分 RMSE 仅 `0.000303`，而相对真实隐藏正弦的修复 RMSE 为 `0.694878`——借此把“ODE 数值积分误差”与“模型先验修复误差”彻底拆开。

**REPA 中间层表征对齐（核心机制 3）**：让纯随机初始化的音频 DiT 同时学会底层去噪与高层语义收敛很慢。**表征对齐损失（REPA，Yu 等，`arXiv:2410.06940`）**像给中途爬山的模型配一名向导：用轻量投影 $h_\phi$ 把 DiT 早中第 $l$ 层隐状态 $\mathbf{h}_t^{(l)}$ 对齐到冻结音频自监督教师特征 $\mathbf{y}_t^*$（如 MERT 或 ATST-Frame），仅在训练期生效、推理期完全丢弃。由于余弦相似度越大代表越对齐（上限 `+1`），而优化器执行梯度下降“最小化”损失，式前加**负号**就把“最大化相似度”转为标准的最小化目标（理想最优值 `-1`）：

$$\mathcal{L}_{\mathrm{REPA}} = -\frac{1}{T}\sum_{t=1}^{T} \frac{\big\langle h_\phi(\mathbf{h}_t^{(l)}),\; \mathbf{y}_t^* \big\rangle}{\big\|h_\phi(\mathbf{h}_t^{(l)})\big\|_2\,\big\|\mathbf{y}_t^*\big\|_2}, \qquad \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CFM}} + \lambda_{\mathrm{REPA}}\,\mathcal{L}_{\mathrm{REPA}} \tag{8-5}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{h}_t^{(l)}$ | 状态 | DiT 早中第 $l$ 层第 $t$ 帧的隐藏特征 | $\in \mathbb{R}^{D}$，$l$ 取网络前中段而非末层 |
| $h_\phi(\cdot)$ | 算子 | 轻量多层感知机对齐投影头（训练后丢弃） | $\mathbb{R}^{D} \to \mathbb{R}^{D_{\mathrm{tea}}}$ |
| $\mathbf{y}_t^*$ | 目标 | 冻结音频 SSL 教师（MERT/ATST）第 $t$ 帧特征 | $\in \mathbb{R}^{D_{\mathrm{tea}}}$，不回传梯度 |
| $\lambda_{\mathrm{REPA}}$ | 调控 | 对齐损失相对流匹配主损失的平衡系数 | 非负实标量；取 $0$ 退化为纯 OT-CFM |

> **30 秒 2D 指南针手算与位置红线**：记 $\mathbf{p}_t=h_\phi(\mathbf{h}_t^{(l)})$、单位向量 $\hat{\mathbf{p}}_t=\mathbf{p}_t/\|\mathbf{p}_t\|_2$，则单帧梯度 $-\frac{1}{\|\mathbf{p}_t\|_2}(\hat{\mathbf{y}}_t^*-\cos_t\,\hat{\mathbf{p}}_t)$ 严格垂直于 $\hat{\mathbf{p}}_t$。拿 2D 指南针代算：设学生指向正北 $\mathbf{p}=(0,1)$、教师指向东北 $\mathbf{y}^*=(1,1)$（单位化 $\hat{\mathbf{y}}^*=(0.7071, 0.7071)$、余弦 $0.7071$），算得梯度为 **`(-0.7071, 0)`**（下降步把指针向正东转），与 $\mathbf{p}=(0,1)$ 点积严格为 **`0`**——只旋转方向靠近教师、绝不拉长或缩短向量模长。
>
> 实验 `E08-07` 验证解析梯度与有限差分误差仅 $1.14\times 10^{-11}$，60 步后平均余弦由 `0.0420` 升至 `0.5843`。**位置边界**：不可将 REPA 挂在 DiT 最末层——末层须专注预测纯速度场，强拉语义会损伤波形高频瞬态。

![图41 二维向量场 OT-CFM 直线流对比弯曲扩散截断漂移及 REPA 中间层表征对齐收敛加速效应](../figures/fig41_ch08_otcfm_vs_curved_dit.png)

**三步读懂图 41**：① 左图 (a) 中绿色 OT-CFM 沿恒定速度走 4 步 Euler 准确命中目标星标，而深蓝弯曲轨迹走 4 步 Euler 沿切线外飘至 $z_2\approx 2.5$（红叉）。② 右图 (b) 为**教学示意曲线（本书参数化设定，非真实训练实测）**：在预设阈值 `CLAP-FAD = 2.5` 处，示意挂接 REPA 教师后将优化步数由 `288k` 压至 `60k`（`4.8×` 趋势加速）。③ OT-CFM 压缩**推理步数**，REPA 压缩**训练步数**，共同构成现代 1D 音频 DiT 主干配方。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab03_flow_matching_ode.html?embed=1" data-sim-title="Lab 3 互动实验室：OT-CFM 直线 ODE 轨迹、弯曲路径与高 CFG 过冲">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 3 互动实验室：OT-CFM 直线 ODE 轨迹、弯曲路径与高 CFG 过冲
      <span class="sim-embed-sub">拖动步数与引导权重滑块，直观对比直线流、弯曲 VP 漂移与高 CFG 金属削波反例</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab03_flow_matching_ode.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **离线直达与反例 A/B 观察剧本**：打开 [浏览器实验室 Lab 3：流匹配 ODE 与高 CFG 过冲交互演示](../assets/readme/lab/lab03_flow_matching_ode.html)，按两步亲眼验证边界失效：
>
> - **反例 A（少步弯曲漂移）**：切至弯曲 VP 轨迹并把步数压到 `4` 步 Euler，观察终点沿切线甩出目标区；同步数切回 OT-CFM 直线流即可准确命中，印证图 41(a) 与 `E08-03`。
> - **反例 B（高 CFG 金属削波）**：把引导权重拉高越过 `7.0` 红线，观察合成速度冲出流形圆域并试听高频发硬过冲，对照图 40 理解为何 Dual-CFG 须守住 $w_1+w_2\le 9$。

<a name="sec-8-1-4"></a>

### 8.1.4 通用音效生成（T2A）代表格局与失效边界

2022～2026 年的音效生成经历了三代跃迁：离散码本自回归/掩码并行（AudioGen、MAGNeT）→ 梅尔谱 2D U-Net 潜扩散（AudioLDM、Tango）→ 连续 VAE + 1D DiT 流匹配与思维链规划。下表收敛至 5 个架构代表（全量历史谱系、偏好优化推导及许可矩阵见[全景生态看板](../site/ecosystem.html)、[第 12 章](12_multimodal-sft-and-preference.md)与 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)）：

| 代表系统 | 核心架构与代表规格 | 关键工程突破与许可要点 |
|---|---|---|
| **AudioLDM 2**（`2308.05734`） | 梅尔 VAE + 2D U-Net 潜扩散 + 统一声学语言桥 | 第二代代表基线，统一语音、音效与音乐条件生成 |
| **Stable Audio 2.5 / Open Small**（`2407.14358` / `2505.08175`） | 44.1 kHz 立体声 21.5 Hz VAE + DiT（Open Small 341M） | Open Small 端侧 Arm CPU `<8 s` 出声；2.5 强化立体声可控生成（开源权重限 `<$1M` 年营收社区许可） |
| **TangoFlux**（`2412.21037`） | 连续 VAE + OT-CFM DiT + CLAP 排序偏好优化（CRPO） | 少步快速出声并提升多事件遵循度（权重限非商用研究许可） |
| **ThinkSound**（`2506.21448`） | MLLM 思维链声学剧本规划 + 交互式流匹配 DiT | 用显式事件剧本缓解多事件漏检与顺序错乱（非商用研究许可） |
| **MiDashengLM-Gen**（`2608.11804`） | 大语言模型驱动逐 token 自回归条件流匹配 | 理解主干直接扩展为混合声景生成器，Apache-2.0 商用友好 |

> **生态边界勘误提示**：`Meta AudioBox`（`arXiv:2312.15821`）仅开源了无参考美学评测器 **Audiobox-Aesthetics**（`arXiv:2502.05139`），并未开源其闭源音频生成权重；其余音效模型（AudioGen、Make-An-Audio、GenAu、EzAudio、AudioX、Audio-Omni 等）详见[全景生态看板](../site/ecosystem.html)。

> **§8.1 失效边界**：全局文本条件驱动的单段 DiT 在面对超过 3 个精确重叠事件的复合指令时仍易出现事件漏检、计数偏差或前后倒置；单 CFG 超过 $w_{\mathrm{cfg}}>7$ 或 Dual-CFG 越过 $w_1+w_2>9$ 时，潜变量越界引发高频金属啸叫与削波，须借助显式时间戳或思维链剧本约束。

---

<a name="sec-8-2"></a>

## 8.2 全曲音乐生成与长时节拍结构控制

把生成时长从 10 秒音效拉长到 3～5 分钟完整歌曲后，核心矛盾从局部瞬态转向全局结构：系统须在数百秒跨度内同时维持调性与和声进行一致、主歌—副歌—桥段宏观曲式再现、歌词吐字可懂，以及人声与多件伴奏乐器的微秒级节奏咬合。

> **跨章分流说明**：音乐专用自监督表征前端（`MERT`、`MuQ`）归口[第 2 章](02_acoustic-frontends-ssl.md)，音乐问答与乐理推理大模型（`Music-Flamingo` 等）归口[第 7 章](07_audio-understanding-reasoning.md)；本节聚焦全曲生成与节拍声轨控制。

<a name="sec-8-2-1"></a>

### 8.2.1 帧率预算、节拍漂移方差分解与符号帧碰撞（核心机制 4）

**物理直觉**：让纯开环自回归模型一口气写完四分钟歌曲，就像让没有节拍器和总谱的乐手闭眼即兴演奏上百小节——哪怕每小节只抢拍 $2.5\ \mathrm{ms}$ 并带一点随机抖动，误差也会逐小节累加，到第三分钟彻底脱轨；同时，高帧率多码本会把四分钟音乐拉成近五万步序列，二次注意力迅速触顶。

**先拆解节拍漂移的“均值平方 + 方差”展开**：开环自回归每小节独立引入定时误差 $\delta_k\sim(\mu_{\mathrm{bias}}, \sigma_{\mathrm{jit}}^2)$，经过 $b$ 小节累积误差 $E_b=\sum_{k=1}^{b}\delta_k$ 的均值与方差各自叠加，再利用随机变量二阶矩恒等式 $\mathbb{E}[E_b^2]=(\mathbb{E}[E_b])^2+\mathrm{Var}(E_b)$ 展开：

$$\begin{aligned}
\mathbb{E}[E_b] &= \sum_{k=1}^{b}\mathbb{E}[\delta_k] = b\,\mu_{\mathrm{bias}}, \qquad
\mathrm{Var}(E_b) = \sum_{k=1}^{b}\mathrm{Var}(\delta_k) = b\,\sigma_{\mathrm{jit}}^2, \\
\mathbb{E}[E_b^2] &= \bigl(\mathbb{E}[E_b]\bigr)^2 + \mathrm{Var}(E_b) = b^2\,\mu_{\mathrm{bias}}^2 + b\,\sigma_{\mathrm{jit}}^2
\end{aligned}$$

其中系统偏置项按 $b^2$ 增长、随机抖动项只按 $b$ 增长——小节数翻倍时固定抢拍的能量膨胀 4 倍，而随机手抖只膨胀 2 倍。将该节拍漂移方程与歌曲总序列长度预算 $L_{\mathrm{seq}}$ 合记为：

$$L_{\mathrm{seq}} = D \cdot f_r \cdot Q_{\mathrm{eff}}, \qquad \mathbb{E}\!\left[E_b^2\right] = b^2\,\mu_{\mathrm{bias}}^2 + b\,\sigma_{\mathrm{jit}}^2 \tag{8-6}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $D,\ f_r,\ Q_{\mathrm{eff}}$ | 输入 | 歌曲总时长、声学潜在帧率与有效码本层数 | $D$ 单位 s；$f_r$ 单位 Hz（5～50 Hz）；$Q_{\mathrm{eff}}\ge 1$ |
| $L_{\mathrm{seq}}$ | 目标 | 全曲展开后的总时间步或码元预算 | 正实数/整数，决定自注意力二次算力 |
| $b$ | 索引 | 当前推进到的乐曲小节序号 | 正整数（4 分钟 120 BPM 4/4 拍共 120 小节） |
| $\mu_{\mathrm{bias}},\ \sigma_{\mathrm{jit}}$ | 参数 | 单小节系统性拍速偏置与零均值随机抖动标准差 | 单位 ms；偏置按 $b$ 线性累积，抖动按 $\sqrt{b}$ 扩散 |
| $\mathbb{E}[E_b^2]$ | 目标 | 第 $b$ 小节累积节拍相位误差的均方值 | 单位 $\mathrm{ms}^2$，开方即均方根（RMS）漂移 |

**30 秒双表验算与退化极限**：① **四分钟（$D=240\ \mathrm{s}$）全曲序列长度预算对比**：

| 代表系统 / 编解码器 | 帧率 $f_r$ | 有效码本 $Q_{\mathrm{eff}}$ | 4 分钟总步数 $L_{\mathrm{seq}}$ | 相对 MusicGen 压缩比 |
|---|---|---|---|---|
| **MusicGen**（EnCodec 4 码本） | `50 Hz` | `4` | `48,000` | `1.0×`（基线） |
| **Stable Audio 2**（连续 VAE） | `21.5 Hz` | `1` | `5,160` | `9.3×` |
| **HeartCodec**（低帧率结构码） | `12.5 Hz` | `1` | `3,000` | `16.0×` |
| **DiffRhythm 2**（5 Hz VAE） | **`5 Hz`** | `1` | **`1,200`** | **`40.0×`** |

② **96 小节漂移手算**：取 $\mu_{\mathrm{bias}}=2.5\ \mathrm{ms}$、$\sigma_{\mathrm{jit}}=14.0\ \mathrm{ms}$，第 $b=96$ 小节理论 RMS 漂移达 $\sqrt{(96\times 2.5)^2 + 96\times 14^2} = \mathbf{276.43\ \mathrm{ms}}$（在 120 BPM 下已超半拍 `250 ms`）。实验 `E08-08` 64 次蒙特卡洛测得开环 AR 实测 `262.61 ms`，8 小节周期锚点压至 `24.78 ms`，全局网格混合 LM+DiT 全程钉死在 **`12.33 ms`**（缩小超 `21×`）。退化极限：$\mu_{\mathrm{bias}}=0$ 时式 `(8-6)` 退化为纯布朗扩散 $\sqrt{b}\,\sigma_{\mathrm{jit}}$。

③ **低帧率下的符号音符落格碰撞表（`E08-09`）**：压低帧率虽省算力，却会让高速音符撞进同一帧。对 $160\ \mathrm{BPM}$ 快曲中连续 8 个三十二分音符（起始间隔 $60{,}000/160/8 = 46.875\ \mathrm{ms}$），逐个映射到 `12.5 Hz`（每帧 `80 ms`）潜网格得帧号 $\lfloor t/80\rfloor$：

| 音符序号 | 起始时刻（ms） | 落入帧槽 $\lfloor t/80\rfloor$ | 落格与碰撞状态 |
|---|---|---|---|
| `1` | `0.000` | 帧 `0` | 首次占位（槽 `0`） |
| `2` | `46.875` | 帧 `0` | **碰撞 #1**（与音符 1 挤入同帧） |
| `3` | `93.750` | 帧 `1` | 新占槽 `1` |
| `4` | `140.625` | 帧 `1` | **碰撞 #2**（与音符 3 挤入同帧） |
| `5` | `187.500` | 帧 `2` | 新占槽 `2` |
| `6` | `234.375` | 帧 `2` | **碰撞 #3**（与音符 5 挤入同帧） |
| `7` | `281.250` | 帧 `3` | 新占槽 `3` |
| `8` | `328.125` | 帧 `4` | 新占槽 `4` |

8 个音符落入槽序 **`0, 0, 1, 1, 2, 2, 3, 4`**，仅占 `5` 个独立帧槽、发生 `3` 次起音碰撞，坍缩率高达 **`3 / 8 = 37.5%`**；反观 ABC/MIDI 符号总谱可零损记录半音程与拍位，因此现代旗舰普遍采用“符号/宏观结构规划 + 连续流匹配音频渲染”双层协同。

![图42 四分钟全曲调性节拍结构一致性演进与结构化全曲副歌再现自相似矩阵（机理仿真）](../figures/fig42_ch08_music_longform_drift.png)

**三步读懂图 42（机理仿真）**：① 左图 (a) 在 0～240 秒间隔 2 秒对比三条代理一致性曲线：无锚点局部自回归（红点线）在 240 秒塌至 `0.084`，8 小节周期锚点（蓝虚线）保持在 `0.687～0.910`，全局规划 + 块流匹配（绿实线）稳在 `0.864～0.943`。② 右图 (b) 为六段四小节乐曲自相似矩阵，因副歌 C1 与 C2 共享规划原型，除主对角线外出现一对对称深蓝块 `(C1, C2)` 与 `(C2, C1)`。③ 验证真实系统是否记得住副歌时，须在同提示、同时长下对比开关规划层的自相似矩阵并配合盲听。

<a name="sec-8-2-2"></a>

### 8.2.2 混合 LM–DiT 主流架构与 2026-12 全曲旗舰格局

以开源 MIT 标杆 **ACE-Step 1.5 / 1.5 XL** 为解剖锚点，当前全曲人声+伴奏系统普遍收敛至四步混合分工：

```text
[歌词文本 + 风格/乐器提示]
  -> ① 规划 LM 生成 BPM、调性、时长、曲式大纲与低帧率（5 Hz）离散结构码
  -> ② 结合风格描述、音色与歌词特征，构造全曲全局时间条件网格
  -> ③ 分块 1D DiT 在 12.5 Hz 潜网格执行 OT-CFM 合成（支持式 8-4 掩码 DAW 局部重绘）
  -> ④ 48 kHz 立体声 VAE 解码波形，再经分轨平衡、-14 LUFS 响度与低频归中母带后处理
```

下表列出截至 **`2026-12-25`** 的 5 行全曲音乐生成代表。定量评测统一采用 `Meta Audiobox-Aesthetics` 的制作质量分 `PQ`（1～10 分）、`SongEval`（1～5 分）与歌词音素错率 `PER`；完整同口径矩阵及 `MusicLM / MusicGen / JASCO / HeartMuLa / LeVo 2 / SongGen / StepAudio 3 Music` 等历史与平行分支归档于[全景生态看板](../site/ecosystem.html)与 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)：

| 代表系统 | 核心架构与代表规格 | 同口径代表指标与许可要点 |
|---|---|---|
| **ACE-Step 1.5 / 1.5 XL (4B)**（`2602.00744` + 4B 扩展） | 规划 LM + 12.5 Hz 分块 DiT（XL 版将 DiT 扩至 4B）+ DAW 局部重绘 | **MIT 全开源商用友好**；1.5 论文报 A100 `<2 s/曲`（`<4 GiB` 显存）、`PQ 8.35`、`SongEval 连贯度 4.72` |
| **MiniMax-Music3**（`2026-08-13` 开源） | 约 11B 混合权重全曲架构 | `WildSongBench` 单次采样 `SongBench 6.2830 / PQ 8.2825 / PER 0.0627`；社区许可免费商用上限 `<$20M` 年营收 |
| **YuE2**（`2609.33757`） | 单主干 AR–NAR 混合专家（MoT）+ 显式符号总谱规划 | `WildSongBench` 单次 `SongBench 6.7316 / PER 0.0844`、`Bo8` 达 `6.9632 / PQ 8.2714`（权重限非商用研究） |
| **DiffRhythm 2**（`2510.22950`） | 5 Hz 超压缩 48 kHz 音乐 VAE + 块流匹配（免手工 LRC 对齐） | RTX 4090 `25.6 s`（`RTF 0.213`）；主仓 Apache-2.0，但**默认风格条件隐形依赖非商用 `MuQ-MuLan-large`**，商用须替换 |
| **Google Lyria 4 / Suno v6（v6.1）**（商业闭源） | 企业级全曲协同制作与多轮分轨/局部重绘商业引擎 | `Lyria 4`（`2026-12-15`）：48 kHz 立体声、45 s～5 min、`$0.10/曲`（含 SynthID 水印）；`Suno` 现役至 `v6/v6.1`（`WildSongBench` 一手对照行保留 `Suno v5`：`6.8721 / PQ 8.1698 / PER 0.0810`） |

> **退役与合规警示**：Google `lyria-realtime-exp` 已于 `2026-12-15` 随 `Lyria 4` 发布永久停服；`SongBloom` 因上游仓库失效且中途由 Apache-2.0 改挂 MIT-NC 已撤出现役选型。完整停服与许可台账见[全景生态看板](../site/ecosystem.html)与 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。

**生成后的分轨平衡与母带三道工序**：端到端立体声输出通常还需三步轻量化后处理才能直接发行：

- **① 分轨平衡与局部重绘（像拍照分图层调光）**：用原生分轨或 §8.4 的 SAM Audio 拆开人声、鼓组、贝斯与和声，针对 $200\sim 500\ \mathrm{Hz}$ 中低频浑浊掩蔽做均衡器（EQ）微调，并对瑕疵乐句执行式 `(8-4)` 局部重绘。
- **② 响度与峰值余量控制（让歌单切歌不忽大忽小）**：按流媒体标准控在约 $-14\ \mathrm{LUFS}$ 感知响度与 $-1.0\ \mathrm{dBTP}$ 真峰值上限；若扩散期 CFG 过冲导致波形削顶，后置压限器无法救回被切平的瞬态。
- **③ 超低频相位归中（防手机单喇叭低音抵消）**：将立体声 VAE 在 $<120\ \mathrm{Hz}$ 生成的低频归为单声道（Mono Bass），避免手机单声道外放合并左右轨时因反相相互抵消而“低音消失”。

> **§8.2 失效边界**：缺少全局段落锚点时，纯开环自回归的拍速偏置按式 `(8-6)` 随小节数线性发散，超过 3 分钟即出现半拍级脱节；而极低帧率（5～12.5 Hz）潜网格面对高 BPM 三十二分音符华彩跑句时会产生 `12.5%～37.5%` 起音帧碰撞，须联合符号总谱或高帧率精修。

---

<a name="sec-8-3"></a>

## 8.3 视频配音（V2A Foley）与原生音视频联合生成（JAVG）

给无声视频后配音（V2A）以及单步同时生成同步画面与声音的**原生音视频联合生成（JAVG）**，面对一道比语义匹配更严苛的物理门槛：**毫秒级跨模态时间锁相**。

<a name="sec-8-3-1"></a>

### 8.3.1 ITU-R 非对称同步窗、起音互相关与 Scaled-RoPE 锁相（核心机制 5、6）

**物理直觉**：室温空气中声速约 $343\ \mathrm{m/s}$，站在 $10\ \mathrm{m}$ 外看铁锤敲击时，光线近乎瞬达而声音晚到约 $29.2\ \mathrm{ms}$。大脑早已习惯“声略晚于画”，却对“还没撞上就先出声”的因果倒置极其敏感。因此国际电信联盟 **ITU-R BT.1359** 的人耳可察觉容忍窗口呈现明显**不对称性**。

全书统一采用音频提前量符号定义 $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$（**负值 = 声滞后，正值 = 声超前**），可察觉同步安全窗为：

$$-125\ \mathrm{ms} \;\le\; \Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \;\le\; +45\ \mathrm{ms} \tag{8-7}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $t_{\mathrm{video}},\ t_{\mathrm{audio}}$ | 输入 | 同一物理事件在视频与音频轨中的起音时刻 | 单位 ms 或 s |
| $\Delta_{\mathrm{AV}}$ | 目标 | 全书统一 ITU-R 音画偏移（负值声滞后，正值声超前） | 可察觉窗 $[-125, +45]\ \mathrm{ms}$；EBU R37 严格口型窗 $[-60, +40]\ \mathrm{ms}$ |
| $\tau_{\mathrm{lag}}$ | 换算 | 互相关脚本打印的声滞后量，与 $\Delta_{\mathrm{AV}}$ 严格互为相反数 | $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}} \in [-45, +125]\ \mathrm{ms}$ |

**30 秒 5 帧对齐手算判定**：取 `25 Hz`（每帧 `40 ms`）的 5 帧序列，画面撞击在第 1 帧、拟音起音在第 3 帧：

| 帧序号（`25 Hz`） | `0`（`0 ms`） | `1`（`40 ms`） | `2`（`80 ms`） | `3`（`120 ms`） | `4`（`160 ms`） |
|---|---|---|---|---|---|
| **视频撞击 $\mathbf{v}$** | `0` | **`1`（画到）** | `0` | `0` | `0` |
| **音频起音 $\mathbf{a}$** | `0` | `0` | `0` | **`1`（声晚 2 帧）** | `0` |

声音晚到 2 帧即 $\Delta_{\mathrm{AV}}=40-120=\mathbf{-80\ \mathrm{ms}}$，落入 `[-125, +45] ms` 安全窗；若同样 `80 ms` 变为声超前（$\Delta_{\mathrm{AV}}=+80\ \mathrm{ms}>+45\ \mathrm{ms}$），立刻产生早响穿帮。验收不能只报绝对值 `|DeSync|`，须显式保留正负号。

| 国际广播同步标准 | 全书统一符号 $\Delta_{\mathrm{AV}}=t_{\mathrm{video}}-t_{\mathrm{audio}}$ | 等价脚本滞后量 $\tau_{\mathrm{lag}}=-\Delta_{\mathrm{AV}}$ | 典型适用场景 |
|---|---|---|---|
| **EBU R37（严格口型）** | **$[-60,\; +40]\ \mathrm{ms}$** | $[-40,\; +60]\ \mathrm{ms}$ | 特写人物唇形对白、近景硬瞬态拟音 |
| **ITU-R BT.1359-1（可察觉带）** | **$[-125,\; +45]\ \mathrm{ms}$**（式 `8-7`） | $[-45,\; +125]\ \mathrm{ms}$ | 广播电视与通用视频配音（V2A Foley） |
| **ITU-R BT.1359-1（可接受上限）** | **$[-185,\; +90]\ \mathrm{ms}$** | $[-90,\; +185]\ \mathrm{ms}$ | 远景环境声与宽容流媒体容错边界 |

将频谱通量音频起音包络 $a[\ell]$ 与视频运动冲击包络 $v[\ell]$ 重采样至共同帧率 $f_r$（如 $100\ \mathrm{Hz}$）并去均值，通过归一化互相关锁定整数峰 $k^*$，再用三点二次抛物线插值获得亚帧偏移 $\delta^*$：

$$R[k] = \frac{\sum_{\ell} \tilde{v}[\ell]\,\tilde{a}[\ell + k]}{\|\tilde{\mathbf{v}}\|_2\,\|\tilde{\mathbf{a}}\|_2}, \qquad
\delta^* = \frac{R[k^* - 1] - R[k^* + 1]}{2\bigl(R[k^* - 1] - 2R[k^*] + R[k^* + 1]\bigr)}, \qquad
\hat{\Delta}_{\mathrm{AV}} = -\frac{k^* + \delta^*}{f_r} \times 1000\ \mathrm{ms} \tag{8-8}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tilde{v}[\ell],\ \tilde{a}[\ell]$ | 输入 | 统一帧率 $f_r$ 下去均值后的视频运动与音频起音包络 | 实数序列，去均值避免直流能量偏置 |
| $R[k],\ k^*$ | 状态 | 偏移 $k$ 帧时的归一化互相关与整数峰值位置 | $R[k]\in[-1,1]$；$k^*>0$ 代表音频滞后 |
| $\delta^*$ | 目标 | 过峰顶与左右邻点拟合二次抛物线的亚帧微调量 | $\delta^*\in(-0.5, +0.5)$ 帧 |
| $\hat{\Delta}_{\mathrm{AV}}$ | 目标 | 末尾取负号换算回全书统一 ITU-R 口径的估计偏移 | 单位 ms（负值声滞后，正值声超前） |

> **抛物线求导人话与 3 点手算例**：把整数峰与左右邻点 $(-1, R[k^*-1]),\ (0, R[k^*]),\ (+1, R[k^*+1])$ 拟合成开口向下的抛物线 $y(x)=ax^2+bx+c$，令一阶导数 $2ax+b=0$ 求出真正顶点横坐标 $x=-b/(2a)$，代入三点坐标由此得到式 `(8-8)` 中的 $\delta^*$。例如测得 `100 Hz` 下三点相关值 $R[k^*-1]=0.80,\ R[k^*]=0.95,\ R[k^*+1]=0.86$，代入得分子 `0.80 - 0.86 = -0.06`、分母 `2×(0.80 - 1.90 + 0.86) = -0.48`，故 $\delta^* = -0.06/(-0.48) = \mathbf{+0.125}$ 帧（真实峰偏右 `1.25 ms`）。
>
> **精度验算与失效边界**：实验 `E08-10` 在 6 组偏移 `{+80, +30, 0, -40, -120, -200} ms` 上最大误差仅 **`0.0112 ms`**。遇到周期鼓点时须令搜索半窗小于半拍以防错锁一拍，雨声等平坦包络则需改用神经同步器 Synchformer（`arXiv:2401.16423`）。

**Scaled-RoPE 跨帧率物理时钟锁相（核心机制 6）**：神经网络内部同步音视频面临几何错拍——视频潜帧常为 $r_v \in \{8, 24, 25\}\ \mathrm{FPS}$，音频潜帧常为 $r_a \in \{21.5, 25, 43.07\}\ \mathrm{Hz}$。若共用相同旋转角频率，同一物理秒里音频帧号跑得比视频快，数秒内就会相位失锁。将音频侧角频率乘以帧率比 $r_v / r_a$ 后，两步代数直接锁定物理时差：

$$\begin{aligned}
\theta^{(\mathrm{aud})}\,r_a t_a &= \left(\theta^{(\mathrm{vid})}\cdot\frac{r_v}{r_a}\right) r_a t_a = \theta^{(\mathrm{vid})}\,r_v t_a, \\
\mathbf{R}\!\left(\theta^{(\mathrm{vid})}r_v t_v\right)^\top \mathbf{R}\!\left(\theta^{(\mathrm{vid})}r_v t_a\right) &= \mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v (t_a - t_v)\right)
\end{aligned}$$

其中第一步把分子分母的 $r_a$ 精确约掉，使音频转角自动换算回视频物理秒尺；第二步利用正交旋转矩阵转置相乘等于角度相减的性质，让跨模态内积严格只依赖真实物理时差 $t_a - t_v$：

$$\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})} \cdot \frac{r_v}{r_a} \implies \left\langle \mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v t_v\right)\mathbf{q}_{v,t_v},\; \mathbf{R}\!\left(\theta^{(\mathrm{aud})}\,r_a t_a\right)\mathbf{k}_{a,t_a} \right\rangle = \mathbf{q}_{v,t_v}^\top\,\mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v (t_a - t_v)\right)\mathbf{k}_{a,t_a} \tag{8-9}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $r_v,\ r_a$ | 参数 | 视频潜帧率（FPS）与音频潜帧率（Hz） | 正实数；如 $r_v=25\ \mathrm{Hz},\ r_a=43.0664\ \mathrm{Hz}$ |
| $\theta_j^{(\mathrm{vid})},\ \theta_j^{(\mathrm{aud})}$ | 调控 | 第 $j$ 对旋转通道的视频与音频角频率 | $\theta_j^{(\mathrm{vid})}=b^{-2j/D_{\mathrm{head}}}$，音频乘 $r_v/r_a$ |
| $t_v,\ t_a$ | 索引 | 视频帧与音频帧对应的连续物理秒数 | 单位 s；同帧内全部空间块共享同一 $t_v$ |
| $\mathbf{R}(\cdot)$ | 算子 | RoPE 分块二维正交旋转矩阵 | 满足 $\mathbf{R}(\phi_v)^\top\mathbf{R}(\phi_a)=\mathbf{R}(\phi_a-\phi_v)$ |
| $\mathbf{q}_{v,t_v},\ \mathbf{k}_{a,t_a}$ | 输入 | 物理时刻 $t_v$ 的视频查询向量与时刻 $t_a$ 的音频键向量 | $\in\mathbb{R}^{D_{\mathrm{head}}}$，单个注意力头的旋转前特征 |

> **30 秒手算与 Attention Sink 人话**：取 $t=2.0\ \mathrm{s}$、`24 FPS` 视频走到第 48 帧、`25 Hz` 音频走到第 50 帧；将音频角频率乘以 $24/25=0.96$，第 50 帧转角恰为 $50\times 0.96\theta=\mathbf{48\theta}$ 严丝合缝锁相。实验 `E08-11` 在 $r_v=25\ \mathrm{Hz},\ r_a=43.0664\ \mathrm{Hz}$ 上也将 `1.0 s` 的相位误差从 `3.0705 rad` 压至机器零 $10^{-15}\ \mathrm{rad}$；超出训练窗长时仍须叠加 NTK/YaRN 长时外推。
>
> **流式块的 Attention Sink（注意力汇聚槽）怎么工作？** Softmax 强制每步所有注意力权重之和必须等于 `1`；当某帧音频与历史画面都无关时，多余权重会被迫灌进早期正常帧造成噪声串扰。**OmniForcing**（`2603.11647`）在前缀放一个零旋转、值全零的“吸音废纸篓”槽位（Audio Sink Token），让无处安放的冗余权重全倒进空槽（`E08-11` 吸走 `74.08%` 冗余权重，将噪声范数由 `2.0799` 压至 `0.5390`），既守住总和为 `1` 又零污染音画。

![图 8-SVG-1 跨帧率音视频 Scaled-RoPE 锁相与 ITU-R 非对称同步窗](../figures/svg/svg_ch08_scaled_rope_av.svg)

**三问读懂图 8-SVG-1 原理图**：

1. **上栏 (a) 的跨帧率刻度对比在看什么？** 以 `24 fps` 视频（`41.7 ms`/帧）与 `12.5 Hz` 音频（`80.0 ms`/帧）为例，将音频角频率乘以缩放因子 $24/12.5 = 1.92$（$\theta_a = 1.92\,\theta_v$）后，两条异构时间轴在 `v6↔a3 (≈0.25 s)`、`v12↔a6 (≈0.50 s)`、`v19↔a10 (≈0.80 s)` 等同一物理秒刻度上严格锁相，消除跨模态相位滑移（`25 Hz` 与 `43.07 Hz` 跨帧率相位误差数值对照见 `E08-11`）。
2. **下栏 (b) 的非对称同步窗与它是什么关系？** Scaled-RoPE 是在模型内部把帧间物理时钟钉齐的**结构手段**，而 ITU-R BT.1359（`[-125, +45] ms`）与 EBU R37（`[-60, +40] ms`）非对称容忍带则是交付端的**感知验收裁判**——只有内部时钟锁死，外部输出偏移才能稳收于窄窗内而不撞穿 `+45 ms` 声超前红线。
3. **这幅图支撑哪句判断？** 音视频跨模态对齐不是靠暴力堆配对数据碰运气，而是由“统一物理时间坐标 + 严格带符号窗口验收”协同保障的（也可在[Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html) 互动核对三维时钟网格）。

![图43 ITU-R BT.1359 与 EBU R37 非对称音画同步容忍窗及跨模态起音互相关曲线（机理仿真）](../figures/fig43_ch08_av_sync_offset_curve.png)

**三步读懂图 43 与试听对照**：① 左图 (a) 用浅绿与浅蓝带标出 `ITU-R BT.1359` 与 `EBU R37` 非对称窗，绿虚线（共享时钟联合生成）稳居窗内，橙线（无对齐后配音）宽散穿帮；② 右图 (b) 中精准同步峰落在 `0 ms`，晚响 120 ms 峰左移至 `-120 ms`（紧贴 `-125 ms` 悬崖）；③ 点播下方两段由 [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) 基于真实 CC0 非洲陶土手鼓撞击母源与 `2.6 kHz` 视觉节拍参考滴答声生成的共享增益 WAV（试听前请调低音量）：

| 试听文件（2.56 s，16 kHz，共享增益 `0.8722`） | RMS / Peak（dBFS） | ITU-R 偏移 $\Delta_{\mathrm{AV}}$ | 听辨观察要点（节拍点 `0.40 / 1.00 / 1.60 / 2.20 s`） |
|---|---|---|---|
| [`ch08_av_in_sync.wav`](../codes/chapters/ch08/audio/ch08_av_in_sync.wav) | $-23.81$ / $-1.41$ | **`-0.23 ms`** | `2.6 kHz` 节拍滴答与真实陶土手鼓撞击精准锁合，听感为 4 记利落单响 |
| [`ch08_av_desync_120ms.wav`](../codes/chapters/ch08/audio/ch08_av_desync_120ms.wav) | $-23.83$ / $-3.35$ | **`-120.31 ms`** | 陶土手鼓晚至 `0.52 / 1.12 / 1.72 / 2.32 s`，呈现明显“滴—咚”双响拖拍 |

<a name="sec-8-3-2"></a>

### 8.3.2 同步 V2A Foley 配音代表表

视频配音从早期冻结 T2A 外挂语义适配器（V2A-Mapper、FoleyCrafter、MultiFoley）演进为多模态联合流匹配、思维链推理与空间运动追踪立体声（帧级发声/静音控制如 [StemCue](https://arxiv.org/html/2612.17710v1) 则为画外音与分轨剪辑留出细粒度接口；完整谱系含 AudioX、Kling-Foley 及开源评测集 `Kling-Audio-Eval` 见[全景生态看板](../site/ecosystem.html)）：

| V2A Foley 代表系统 | 核心同步与生成机制 | 同口径代表指标与许可要点 |
|---|---|---|
| **MMAudio-L**（`2412.15322`，1.03B） | MM-DiT OT-CFM + 8 FPS CLIP + 25 FPS Synchformer + Scaled-RoPE | `VGGSound`: `FD_PaSST 60.6`、`FD_PANNs 4.72`、`DeSync 0.442 s`（H100 `1.96 s`）；MIT 代码 / 非商用权重 |
| **ThinkSound**（`2506.21448`，1.30B） | MLLM 思维链声学规划 + 交互式流匹配 DiT | 原论文表 1（w/ CoT）: `FD 34.56`、`MOS-Q 4.02`、`MOS-A 4.18`（`1.07 s`）；非商用研究许可 |
| **HunyuanVideo-Foley**（`2508.16930`） | 48 kHz DAC-VAE + 混合 DiT + SigLIP-2 + ATST-Frame REPA | `Kling-Eval`: `FD_PANNs 6.07 / PQ 6.12 / DeSync 0.54 s`；`MovieGen MOS-T 4.15`；社区许可禁欧盟/英国/韩国且限 100M MAU |
| **Mirelo SFX 2.1**（2026 商业制作） | 随画面运动追踪的空间立体声拟音 + 10 分钟长镜头锁帧 | 支持保留原片人声、负向抑制与 DAW 分轨导出，面向影视后期工作流 |

<a name="sec-8-3-3"></a>

### 8.3.3 原生音视频联合扩散（JAVG，核心机制 7）与 2026-12 旗舰格局

**物理直觉**：先生成无声画面再后配音，视频分支在画嘴唇开合与乐器拨弦时听不见声音，极易在人物对白口型与物理碰撞上穿帮。**原生音视频联合生成（JAVG）**在单一联合扩散/流匹配主干内，把三维时空视频潜块 $\mathbf{z}^{(v)}$ 与一维音频潜帧 $\mathbf{z}^{(a)}$ 从高斯噪声同步去噪，让声画因果在每一步双向互锁。

但视频与音频潜态体量悬殊且信噪比衰减速率不同（2 秒素材中 3D 视频 VAE 约 `2.7k` 块，而 25 Hz 音频 VAE 仅 `50` 帧，体量差约 `54×`）。因此 JAVG 为双模态分配隔离的 QKV/AdaLN-Zero 与解耦流时间步 $(\tau_v, \tau_a)$，共享式 `(8-9)` 物理时钟做双向跨模态交互，其联合 OT-CFM 训练目标写为：

$$\mathcal{L}_{\mathrm{JAVG}}(\theta) = \mathbb{E}_{\tau_v,\tau_a,\mathbf{z}_0,\mathbf{z}_1}\!\Big[\big\|\mathbf{v}_\theta^{(v)}(\mathbf{z}_{\tau_v}^{(v)}, \mathbf{z}_{\tau_a}^{(a)}, \tau_v, \tau_a, \mathbf{c}) - (\mathbf{z}_1^{(v)} - \mathbf{z}_0^{(v)})\big\|_2^2 + \lambda_a\,\big\|\mathbf{v}_\theta^{(a)}(\mathbf{z}_{\tau_v}^{(v)}, \mathbf{z}_{\tau_a}^{(a)}, \tau_v, \tau_a, \mathbf{c}) - (\mathbf{z}_1^{(a)} - \mathbf{z}_0^{(a)})\big\|_2^2\Big] \tag{8-10}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{z}_{\tau_v}^{(v)},\ \mathbf{z}_{\tau_a}^{(a)}$ | 状态 | 经独立流时间插值的三维视频潜块与一维音频潜帧 | 视频 $(T_v H_v W_v)\times D_v$，音频 $T_a\times D_a$ |
| $\tau_v,\ \tau_a$ | 调控 | 可解耦或偏移采样的视频与音频流时间步 | $\in [0, 1]$，补偿三维视觉冗余与一维音频高密度差异 |
| $\mathbf{v}_\theta^{(v)},\ \mathbf{v}_\theta^{(a)}$ | 目标 | 联合 DiT 在共享 Scaled-RoPE 交互下同步预测的双模态速度场 | 分别匹配直线目标 $\mathbf{z}_1^{(v)}-\mathbf{z}_0^{(v)}$ 与 $\mathbf{z}_1^{(a)}-\mathbf{z}_0^{(a)}$ |
| $\lambda_a$ | 调控 | 音频分支梯度平衡权重，防止多出约 54 倍的视频 token 淹没音频 | 正实标量；若 $\lambda_a=0$ 退化为纯无声视频生成 |

> **30 秒算量与退化极限检验**：2 秒 `24 FPS` 视频经 $8\times$ 时域压缩为 6 步、每步 $16\times 28=448$ 空间块共 `2,688` token；同长 `25 Hz` 音频仅 `50` token，比值 `2,688 / 50 = 53.76×`。若将全部 `2,688` 个视频 token 与 `50` 个音频 token 混在一起按全序列总和（或统一除以总 token 数 `2,738` 均分）计算损失且取 $\lambda_a=1$，音频梯度占比仅 `50 / 2,738 ≈ 1.8%`，会被视觉淹没近 `54` 倍；因此必须先按模态各自独立对 token 求均值，再配合适度 $\lambda_a$ 加权。退化极限：固定 $\mathbf{z}_1^{(v)}$（$\tau_v\equiv 1$）且只优化第二项时，式 `(8-10)` 精确退化为同步 V2A Foley 生成。

![图114 原生联合音视频生成 JAVG：异构潜态、双塔锁相 DiT（ITU-R BT.1359 统一符号）与离线/流式解码](../figures/fig114_concept_joint_av_ltx2.png)

**三步读懂图 114**：① 阶段 ① 直观呈现 2 秒素材中视觉约 `2.7k` 块与音频 `50` 帧的 `~54×` 体量悬殊；② 阶段 ② 展示双模态隔离 QKV/AdaLN-Zero 配合 Scaled-RoPE 双向交互，把同步收束在 ITU-R 容忍窗内；③ 阶段 ③ 区分离线双向生成（如 LTX-2.5 / OpenMOSS MOVA）与块因果流式蒸馏（OmniForcing，借 Audio Sink Token 达单卡约 `25 FPS`、首块延迟约 `0.7 s`）。

**空间块如何与一维音频对齐而不依赖人脸框？** 视频第 $t_v$ 帧里的全部空间块（例如 $16\times 28=448$ 个块）在时间维共享同一个物理坐标 $p_v=r_v t_v$，只在空间通道各自携带 $(h,w)$ 位置。跨模态注意力交互时，第 $t_a$ 帧音频只与视频的时间 RoPE 通道按式 `(8-9)` 锁相，因此天然对齐到同一物理时刻正在张合的嘴唇块或敲击物体块，无需额外人脸框检测器即可涌现多人自然口型与物理拟音对齐。

下表汇总截至 **`2026-12-25`** 的 5 行原生 JAVG 现役代表（早期双塔与缝合探索 `Ovi / JavisDiT++ / UniVerse-1` 归档于[全景生态看板](../site/ecosystem.html)）：

| 原生 JAVG 现役代表 | 核心联合架构与同步机制 | 核心能力、许可与工程定位 |
|---|---|---|
| **Google Veo 3.1 / `gemini-omni-1.2-flash`**（商业闭源） | 统一时空音视频联合扩散与原生多模态音画生成编辑 | `Veo 3.1` 达 4K/48 kHz 口型对白与物理拟音；`gemini-omni-1.2-flash` 面向低延迟音视频生成与多轮编辑 |
| **Seedance 2.5 / Wan 3.0 / Kling 4.5 Preview**（2026 年底旗舰） | 统一多镜头时空音画联合主干 | 覆盖多镜头连贯叙事、复杂多人对白与高动态物理声景同步 |
| **Lightricks LTX-2.5**（`2026-08-11`，22B + Gemma-4-12B） | 开源统一 T2AV/A2V DiT + 两阶段同步超分 + FP8/NVFP4 量化 | 消费级可部署生产底座；代码 Apache-2.0，LTX-2.x 社区许可免费商用上限为合并年营收 `<$10M` |
| **OpenMOSS MOVA**（32B MoE） | 稀疏专家路由统一原生音视频联合生成 DiT | **Apache-2.0 全开源商用友好**，兼顾大规模容量与稀疏激活推理效率 |
| **OmniForcing**（`2603.11647`） | 联合自强迫块因果蒸馏 + 零旋转 Audio Sink Token | 单卡持续吞吐约 `25 FPS`，前缀与首块生成解码约 `0.7 s` |

> **停服警示**：`OpenAI Sora 2 / Pro` 已于 `2026-09-24` 永久停服且无直接 API 替代，不列入现役选型，完整生命周期记录见[全景生态看板](../site/ecosystem.html)与 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)。

> **§8.3 失效边界**：**AV-Phys Bench**（`arXiv:2605.07061`）在 8 秒片段上评测多款闭源与开源 JAVG 模型发现，环境或事件突变时同步得分明显下滑，且面对**反物理常识提示**（如羽毛落棉发出铁锤声）仍易屈服于训练视觉先验；超过 10 秒的长时流式同步漂移仍须专项验收。

---

<a name="sec-8-4"></a>

## 8.4 指令音频编辑与通用提示分离（深度解剖：Meta SAM Audio）

在后期混音与智能体前端中，用户经常需要像图像分割那样对已有录音做手术式剥离——只去掉街头采访里的鸣笛，或把乐队混音里的主音吉他单独抽出来。该领域在 2023～2026 年完成了从判别式时频掩码向生成式多模态提示双轨流匹配的跨越：

| 分离与编辑路线代表 | 范式与条件机制 | 优势与核心瓶颈 |
|---|---|---|
| **AudioSep / CLAPSep**（`2308.05037` / `2402.17455`） | 判别式 CLAP 文本/多模态查询 + 复谱掩码 ResUNet | 推理快、波形相位保真高；高密度重叠混音下易残留串音或频谱挖空 |
| **AUDIT / AudioEditor**（`2304.00830` / `2409.12466`） | 指令潜扩散编辑 / 免训练 DDIM 反演注意力编辑 | 支持自然语言增删替补；局部定位精度与背景无损保持受限于单轨扩散 |
| **FlowSep**（`2409.07614`） | 梅尔 VAE 潜空间单轨 OT-CFM 生成式分离 | 借生成先验修补被遮蔽谐波；单轨无守恒约束易丢尾音或产生幻觉 |
| **Meta SAM Audio**（`2512.18099`） | 48 kHz DAC-VAE 双轨联合 OT-CFM + 文本/视觉/跨度三提示 | 显式划分目标与残余双轨，六域感知大幅跃升；离线重排算力高（受控 SAM 许可） |

<a name="sec-8-4-1"></a>

### 8.4.1 Meta SAM Audio 架构解剖与帧级跨度/双轨流匹配（核心机制 8）

**物理直觉**：单轨生成式分离器像只交出一张抠好的前景图却不交背景，模型很容易把微弱尾音扔掉或凭空添画；**Meta SAM Audio** 强迫模型在同一张画布上同时画出**目标轨**与**残余背景轨**，让原混音里的每一份能量都有明确归属，并遵循一条简洁的多模态接线法则：**与音频 25 Hz 逐帧对齐的信号（混音、视觉掩码、时间跨度/节拍锚点）走通道拼接，变长文本语义走每层交叉注意力**。

SAM Audio 移除 Descript Audio Codec（DAC）的离散 RVQ 瓶颈，改用连续 **48 kHz / 25 Hz DAC-VAE**（时间压缩比 `1,920×`，每帧 `40 ms`，单轨 `128` 维）。

模型将目标轨 $\mathbf{z}_{\mathrm{tgt}}$ 与残余轨 $\mathbf{z}_{\mathrm{res}}$ 沿通道维拼成 `256` 维联合目标 $\mathbf{x}_1$，连同逐帧拼接的混音 $\mathbf{z}_{\mathrm{mix}}$（`128d`）、视觉掩码特征 $\mathbf{c}_{\mathrm{vis}}$（`64d`）、帧级时间跨度锚点 $\mathbf{c}_{\mathrm{span}}$（`16d`，`+`/`<sil>`）以及每层 T5-base 文本交叉注意力 $\mathbf{c}_{\mathrm{text}}$ 送入 DiT（开源 500M / 1B / 3B 三档），并叠加早中层声音事件检测（AED / SED，区别于第 4 章 ASR 语境的注意力编解码器）辅助对齐损失：

$$\begin{aligned}
\mathbf{x}_1 &= \bigl[\mathbf{z}_{\mathrm{tgt}} \;\|\; \mathbf{z}_{\mathrm{res}}\bigr] \in \mathbb{R}^{T \times 256}, \qquad
\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \\
\mathcal{L}_{\mathrm{SAM\text{-}Audio}}(\theta) &= \mathbb{E}\!\Big[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau \mid \mathbf{z}_{\mathrm{mix}}, \mathbf{c}_{\mathrm{text}}, \mathbf{c}_{\mathrm{vis}}, \mathbf{c}_{\mathrm{span}}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\Big] + \lambda_{\mathrm{aux}}\,\mathcal{L}_{\mathrm{aux}}\!\bigl(\mathrm{MLP}_l(\mathbf{h}^{(l)}),\; \mathbf{f}_{\mathrm{AED}}\bigr)
\end{aligned} \tag{8-11}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{z}_{\mathrm{tgt}},\ \mathbf{z}_{\mathrm{res}}$ | 目标 | 25 Hz DAC-VAE 目标声源与残余背景潜序列 | 各 $\in \mathbb{R}^{T\times 128}$，拼接为干净双轨 $\mathbf{x}_1\in\mathbb{R}^{T\times 256}$ |
| $\mathbf{x}_0,\ \mathbf{x}_\tau,\ \tau$ | 状态 | 双轨初始高斯噪声、流时间 $\tau\in[0,1]$ 处的插值带噪态 | $\mathbf{x}_0,\mathbf{x}_\tau\in\mathbb{R}^{T\times 256}$，速度回归目标 $\mathbf{x}_1-\mathbf{x}_0$ |
| $\mathbf{v}_\theta(\cdot)$ | 模型 | 双轨 DiT 预测的 `256d` 联合速度场 | 接收拼接后的 `464d` 帧序列与文本交叉注意力 |
| $\mathbf{z}_{\mathrm{mix}},\ \mathbf{c}_{\mathrm{vis}},\ \mathbf{c}_{\mathrm{span}}$ | 输入 | 逐帧对齐的混音、SAM 2 视觉掩码与起止时间跨度锚点 | 依次为 `128d`、`64d`、`16d`，与 `256d` 噪声态拼成 `464d` |
| $\mathbf{c}_{\mathrm{text}}$ | 输入 | 冻结 T5-base 变长自然语言描述嵌入 | 经每层 Cross-Attention 注入，不与时间帧硬绑定 |
| $\mathbf{h}^{(l)},\ \mathrm{MLP}_l,\ \mathbf{f}_{\mathrm{AED}},\ \lambda_{\mathrm{aux}}$ | 调控 | DiT 早中第 $l$ 层隐态、辅助投影头、AED/SED 教师与权重 | 第 2/4/6 块对齐监督，推理时丢弃，防语义漂移 |

**30 秒 `464d` 积木清单与 Midpoint 算力核验**：取一段 $3.0\ \mathrm{s}$ 混音，25 Hz 下共 $T=75$ 帧；标注 `[0.4, 1.0] s` 与 `[1.8, 2.4] s` 两段目标区各占 15 帧，合计活跃 `30` 帧（`40.0%`）。DiT 每帧入口恰好由五块 25 Hz 对齐通道积木拼出 **`464d`**（`E08-15`；T5 文本走每层交叉注意力，不占这 464 维）：

| 积木编号 | 拼接分量 | 通道宽度 | 物理含义 |
|---|---|---|---|
| `1` | 目标轨带噪潜态（$\mathbf{x}_\tau$ 前半） | `128d` | 正在去噪的目标声源 |
| `2` | 残余轨带噪潜态（$\mathbf{x}_\tau$ 后半） | `128d` | 同步去噪的其余背景声（1+2 合为 `256d`） |
| `3` | 原始混音潜态 $\mathbf{z}_{\mathrm{mix}}$ | `128d` | 完整混音参考基底 |
| `4` | 视觉掩码特征 $\mathbf{c}_{\mathrm{vis}}$ | `64d` | SAM 2 + Meta PE 重采至 25 Hz 的目标画面线索 |
| `5` | 时间跨度锚点 $\mathbf{c}_{\mathrm{span}}$ | `16d` | 起止时间戳编码的 `+`/`<sil>` 帧级开关（总计 **`464d`**） |

推理阶段不启用 CFG（无需额外无条件前向）。每条候选跑 **16 步二阶中点 ODE（Midpoint）**：中点法每前进一小步都要调用两次神经网络——先在起点算斜率试探走到半程中点，再在中点重算一次更准的斜率迈出整步，因此单条候选耗费 $16\times 2 = \mathbf{32\ \mathrm{NFE}}$（实验 `E08-13` 较 4 步 Euler 潜 RMSE 缩小 `37.8×`），默认并行采样 `k=8` 条重排共 **`256 NFE`**。

![图115 Meta SAM Audio 三模态统一分离架构：左到右三步走通多模态编码、双轨流匹配与双路解码重排](../figures/fig115_concept_sam_audio_dual_stem.png)

**三步读懂图 115**：① 左列把 48 kHz 混音压成 25 Hz 潜态 `z_mix`，并按需接入视觉掩码、起止时间跨度与 T5 文本；② 中框把四路 25 Hz 对齐特征沿通道拼成 `464d` 送入双轨流匹配 DiT，T5 文本走每层 Cross-Attention；③ 右列将 `256d` 输出对半切开解码为 48 kHz 目标与残余双轨，再由无参考裁判 **SAJ + CLAP** 从 $k=8$ 条候选中择优。

| 条件输入 | 前端编码器 | 潜空间规格与对齐方式 | 注入 DiT 的路径 |
|---|---|---|---|
| **原始混音基底** | 冻结 DAC-VAE 编码器 | $\mathbf{z}_{\mathrm{mix}}\in\mathbb{R}^{T\times 128}$（严格 25 Hz 帧对齐） | 与 `256d` 双轨噪声态沿**通道维拼接** |
| **视觉对象掩码** | Meta PE（配 SAM 2 掩码） | 逐帧视觉目标特征重采样至 25 Hz 得 $\mathbf{c}_{\mathrm{vis}}$（`64d`） | 沿**通道维拼接**至 25 Hz 网格 |
| **时间跨度锚点** | 帧级跨度编码器 | 起止时间戳映射为 25 Hz 帧级 `+`/`<sil>` 嵌入（`16d`） | 沿**通道维拼接**至 25 Hz 网格 |
| **文本描述提示** | 冻结 T5-base | 变长文本 token 语义序列 $\mathbf{c}_{\mathrm{text}}$ | 经每层 DiT 的**专用交叉注意力**注入 |

SAM Audio 开源三档流匹配 DiT 规格（仅计 DiT 主干参数）：`sam-audio-small`（约 500M，12 层，隐藏维 `1536`，第 2 块对齐）、`sam-audio-base`（约 1B，16 层，隐藏维 `2048`，第 4 块对齐）与 `sam-audio-large`（约 3B，22 层，隐藏维 `2816`，第 6 块对齐）；按一手论文，注意力头数与外部 AED 教师权重未公开。

<a name="sec-8-4-2"></a>

### 8.4.2 SI-SDR 分轨评估、混音守恒投影与 Best-of-k 重排边界（核心机制 9）

**物理直觉**：如果模型把人声剥离得一尘不染，只是整体音量小了一半，耳朵只需拧大旋钮就能还原，不应该算作失真。**尺度不变信号失真比（SI-SDR）**正是把估计波形 $\hat{\mathbf{s}}$ 向参考信号 $\mathbf{s}$ 做正交投影，剥离任意非零音量缩放 $c \ne 0$ 后，再比较对齐信号能量与正交残差能量之比：

$$\alpha^* = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad
\mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}}) = 10\log_{10}\frac{\|\alpha^*\mathbf{s}\|_2^2}{\|\hat{\mathbf{s}} - \alpha^*\mathbf{s}\|_2^2}, \qquad
\mathrm{SI\text{-}SDR}(\mathbf{s}, c\hat{\mathbf{s}}) = \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}})\quad (c \ne 0) \tag{8-12}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{s},\ \hat{\mathbf{s}}$ | 输入 | 非零真实参考目标波形与模型分离估计波形 | $\in \mathbb{R}^{N}$，实现前通常各自去均值 |
| $\alpha^*$ | 状态 | 使 $\Vert \hat{\mathbf{s}}-\alpha\mathbf{s}\Vert _2^2$ 最小的最优投影缩放系数 | 实标量；若估出反相波形则 $\alpha^*<0$ |
| $\hat{\mathbf{s}}-\alpha^*\mathbf{s}$ | 误差 | 与参考正交的误差分量（残余干扰 + 生成伪影） | $\in \mathbb{R}^{N}$，与 $\alpha^*\mathbf{s}$ 严格正交 |
| $c$ | 检验 | 任意非零实数增益缩放因子 | $c\ne 0$ 时分子分母同乘 $c^2$ 精确消去（单位 dB） |

**两步推懂正交投影与 `1 ms @ 250 Hz` 相移崩塌**：① **为什么 $\alpha^*$ 恰好是垂线投影？** 把误差能量写成关于缩放系数 $\alpha$ 的二次函数并求导置零：

$$J(\alpha) = \|\hat{\mathbf{s}} - \alpha\mathbf{s}\|_2^2 = \|\hat{\mathbf{s}}\|_2^2 - 2\alpha\langle\hat{\mathbf{s}},\mathbf{s}\rangle + \alpha^2\|\mathbf{s}\|_2^2 \;\Longrightarrow\; \frac{\mathrm{d}J}{\mathrm{d}\alpha}=0 \;\Longrightarrow\; \alpha^* = \frac{\langle\hat{\mathbf{s}},\mathbf{s}\rangle}{\|\mathbf{s}\|_2^2}$$

其中几何上等同于从估计点 $\hat{\mathbf{s}}$ 向参考直线 $\mathbf{s}$ 做一条垂线，垂足就是 $\alpha^*\mathbf{s}$，误差向量 $\hat{\mathbf{s}}-\alpha^*\mathbf{s}$ 与参考严格垂直。② **为何 `1 ms` 微小相移能把 SI-SDR 砸穿？** 对纯音 $s(t)=\cos(\omega t)$ 与相移 $\hat{s}(t)=\cos(\omega t+\phi)$ 按三角和角公式展开，并代入 `250 Hz`（周期 $T=1/250=4\ \mathrm{ms}$）：

$$\begin{aligned}
\hat{s}(t) &= \cos(\omega t + \phi) = \underbrace{\cos\phi\,\cos(\omega t)}_{s_\parallel = \alpha^* s} - \underbrace{\sin\phi\,\sin(\omega t)}_{e_\perp} \;\Longrightarrow\; \mathrm{SI\text{-}SDR} = 10\log_{10}\!\left(\frac{\cos^2\phi}{\sin^2\phi}\right) = 10\log_{10}\!\left(\cot^2\phi\right), \\
\Delta t &= 1\ \mathrm{ms} = \frac{1}{4}\,T_{250\mathrm{Hz}} \;\Longrightarrow\; \phi = \frac{\pi}{2} \;\Longrightarrow\; \cot^2\!\left(\frac{\pi}{2}\right) = 0 \;\Longrightarrow\; \mathrm{SI\text{-}SDR} = -\infty\ \mathrm{dB}
\end{aligned}$$

其中 $s_\parallel$ 为沿参考方向的平行投影分量、$e_\perp$ 为正交残差分量；第一步利用 $\cos(\omega t)$ 与 $\sin(\omega t)$ 在整周期内正交且等能量，第二步说明区区 `1 ms` 偏移正好让 `250 Hz` 正弦波错开四分之一周期（$\pi/2$），平行投影瞬间归零。此外实验 `E08-14` 验证 `3.7×` 增益缩放下 SI-SDR 变化精确为 `0.0 dB`，但彻底反相（$c=-1$）也会令 $(\alpha')^2=(-\alpha^*)^2$ 分数不变而混音回加抵消，须另查 $\alpha^*>0$。这正是生成式分离必须配合无参考感知裁判 **SAJ**（SAM Audio Judge，Meta 训练的 1–5 分制自动感知裁判）与真人盲听综合分 **OVR**（Overall，1–5 分制）的根本原因。

![图 8-SVG-2 SI-SDR 正交投影与 250 Hz 相移归零陷阱示意](../figures/svg/svg_ch08_sisdr_phase_trap.svg)

**两问读懂图 8-SVG-2 原理图**：

1. **左图如何直观证明尺度不变性与正交误差分解？** 从估计向量 $\hat{\mathbf{s}}$ 向参考轴 $\mathbf{s}$ 做垂线得到平行分量 $\alpha^*\mathbf{s}$ 与垂直误差 $\mathbf{e}_\perp=\hat{\mathbf{s}}-\alpha^*\mathbf{s}$；把 $\hat{\mathbf{s}}$ 整体拉伸任意非零倍数 $c$，直角三角形按等比例放大，夹角 $\theta$ 与邻边对边比 $\cot^2\theta$ 丝毫不变，故 SI-SDR 严格与音量无关。
2. **右图为何显示 `1 ms` 偏移就能把 `250 Hz` 纯音的 SI-SDR 砸成 $-\infty\ \mathrm{dB}$？** `250 Hz` 正弦波一个完整周期只有 `4 ms`，`1 ms` 延迟正好错开 `1/4` 周期（$\phi=\pi/2$），波形波峰恰好撞上参考波形零点，导致向量夹角张成 $90^\circ$、平行投影归零，哪怕人耳听感毫无差异，逐点指标也彻底失效。

**双轨线性混音守恒投影与 Best-of-$k$ 重排**：记混音一致性残差 $\mathbf{e}_{\mathrm{cons}}=\mathbf{x}_{\mathrm{mix}}-(\hat{\mathbf{s}}_{\mathrm{tgt}}+\hat{\mathbf{s}}_{\mathrm{res}})$。当电影母带单轨替换要求双轨求和零误差还原原混音时，设两轨分别修正 $\delta_1, \delta_2$ 且满足 $\delta_1+\delta_2=\mathbf{e}_{\mathrm{cons}}$；由基本不等式 $a^2+b^2\ge\frac{1}{2}(a+b)^2$ 可知，当且仅当 $\delta_1=\delta_2=\frac{1}{2}\mathbf{e}_{\mathrm{cons}}$ 时总修改平方代价最小：

$$\tilde{\mathbf{s}}_{\mathrm{tgt}} = \hat{\mathbf{s}}_{\mathrm{tgt}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}}, \qquad
\tilde{\mathbf{s}}_{\mathrm{res}} = \hat{\mathbf{s}}_{\mathrm{res}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}} \implies \tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}} \tag{8-13}$$

> **符号速译与超简手算**：$\mathbf{e}_{\mathrm{cons}}\in\mathbb{R}^N$ 为双轨预测之和与原始混音 $\mathbf{x}_{\mathrm{mix}}$ 的差值。拿单个采样点手算：若原始混音 $x_{\mathrm{mix}}=10$，预测目标 $\hat{s}_{\mathrm{tgt}}=6$、残余 $\hat{s}_{\mathrm{res}}=2$，相加只得 `8`、缺口 $e_{\mathrm{cons}}=+2$；均分各补 `+1` 得 $\tilde{s}_{\mathrm{tgt}}=7,\ \tilde{s}_{\mathrm{res}}=3$（和精确为 `10`），总平方代价 $1^2+1^2=2$ 严格小于全塞给一轨的 $2^2+0^2=4$。实验 `E08-14` 将 `9.85%` 守恒误差压至机器零 $6.71\times 10^{-17}$ 并保持 `+15.61 dB` SI-SDRi（代价是残余轨误差有一半会反灌进目标轨）。

最后，设 $k$ 条随机 ODE 候选的真实质量 $Q_j$（标准差 $\sigma_Q$）与无参考裁判综合分 $S_j$（CLAP + SAJ）的相关系数为 $\rho\in[0,1]$，择优 $j^*=\arg\max_j S_j$ 的期望真实收益满足次线性对数极值律：

$$\Delta Q_{\mathrm{Bo}k} = \mathbb{E}\!\left[Q_{j^*} - \bar{Q}\right] \approx \rho\,\sigma_Q\,\mathbb{E}\!\left[\max_{1 \le j \le k} Z_j\right] \tag{8-14}$$

> **符号速译**：$\bar{Q}=\mathbb{E}[Q_j]$ 为单次无重排采样的真实质量期望；$\rho$ 为代理裁判与真实听感的相关系数；$\sigma_Q$ 为单次采样真实质量标准差；$Z_j\sim\mathcal{N}(0,1)$ 为独立标准正态变量，其最大值期望仅按 $\sim\sqrt{2\ln k}$ 缓慢增长。下表展开 $k\in\{1,2,4,8,16\}$ 的算力与收益对照，定位 **`k = 8` 黄金拐点**：

| 候选数 $k$ | 总前向次数（`32k` NFE） | 理论极值因子 $\mathbb{E}[\max Z_j]$ | `E08-16` 校准实测增益 | 性价比结论 |
|---|---|---|---|---|
| `1` | `32` | `0.0000` | `0.000 dB` | 基准单次采样，偶发分离瑕疵 |
| `2` | `64` | `0.5642` | `+1.459 dB` | 首轮翻倍收益最显著 |
| `4` | `128` | `1.0294` | `+2.064 dB` | 收益稳步抬升，算力适中 |
| **`8`（默认拐点）** | **`256`** | **`1.4237`** | **`+2.902 dB`** | 质量与延迟平衡的黄金拐点 |
| `16` | `512`（算力再翻倍） | `1.7661`（仅增 `+0.34`） | 边际递减（图 44b 仅 `+0.62` 仿真单位） | 算力加倍而听感增量微薄 |

若分布外失配令裁判与真人听感不相关（$\rho=0$），理论期望收益直接归零（`E08-16` 实测仅 `+0.29 dB` 随机涨落），白耗 `8×` 算力。

![图44 Meta SAM Audio 六域文本提示分离实测 SAJ/主观 OVR 得分与测试期 Best-of-k 重排边际递减规律](../figures/fig44_ch08_sam_audio_stem_snr.png)

**三步读懂图 44（扫视坐标轴与拐点）**：

1. **左栏 `(a)` 扫视三组对比柱（纵轴 1–5 分制）**：引用原论文表 10 六域均值，单轨生成 `FlowSep` 仅得 `SAJ 2.27 / OVR 2.42`，判别式 `AudioSep` 为 `2.67 / 2.85`，双轨联合流匹配 `SAM Audio` 跃升至 **`SAJ 4.52 / OVR 4.09`**。
2. **右栏 `(b)` 锁定重排性价比拐点（横轴候选数 $k$ / NFE，纵轴重排增益）**：曲线沿对数极值律（式 `8-14`）先陡后平，在 **`k = 8`（`256 NFE`）** 抵达黄金拐点；若把算力再翻倍到 `k = 16`（`512 NFE`），听感仅多增 `0.62` 仿真单位。
3. **结论回锚**：离线后期追求高分离度可开到 `k = 8`，但 `256 NFE` 决定了它与实时通话降噪分属两条工程路线。

**四轨三步听法（`mixture → separated → target`；显式说明：本组试听为双轨守恒软维纳教学代理，非 SAM Audio 神经权重）**：试听前请调低音量，按“① 先听混音 `ch08_mixture_sum.wav` 听出手鼓瞬态遮蔽钢琴泛音 → ② 再听分离轨 `ch08_sam_separated_target.wav` 对照式 `(8-12)` 的 **SI-SDRi `+15.044 dB`** 与式 `(8-13)` 的零守恒残差 → ③ 最后回听纯净目标 `ch08_chord_target.wav`（及背景残余 `ch08_percussion_residual.wav`）核验音色保留与残余串音”三步盲听：

| 试听顺序与音频文件 | RMS / Peak（dBFS） | 相对目标 `SI-SDR` | 听觉与分离审计要点（回锚式 `8-12`、`8-13`） |
|---|---|---|---|
| **① 混音输入**：[`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav) | $-13.88$ / $-1.11$ | $+1.649\ \mathrm{dB}$ | 两轨线性物理叠加，低频手鼓瞬态明显遮蔽钢琴泛音 |
| **② 代理分离**：[`ch08_sam_separated_target.wav`](../codes/chapters/ch08/audio/ch08_sam_separated_target.wav) | $-16.53$ / $-3.93$ | **`+16.693 dB`** | **双轨守恒软维纳教学代理（非 SAM Audio 神经权重）**：**SI-SDRi `+15.044 dB`**，残余串音 `0.43%`（`0.004329`），式 `(8-13)` 守恒误差 `0.0` |
| **③ 目标参考**：[`ch08_chord_target.wav`](../codes/chapters/ch08/audio/ch08_chord_target.wav) | $-16.21$ / $-3.74$ | 基准锚点 | 纯净真实巴赫大钢琴乐段（目标轨） |
| **附：背景参考**：[`ch08_percussion_residual.wav`](../codes/chapters/ch08/audio/ch08_percussion_residual.wav) | $-17.79$ / $-2.64$ | 背景干扰轨 | 真实非洲陶土手鼓打击乐段（残余轨） |

> 音频生成说明：以上 4 段 `16 kHz` 试听由 [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) 基于真实 CC0 巴赫大钢琴与非洲陶土手鼓母源以共享导出增益 `0.8596` 确定性导出。

> **跨章桥接与评测提醒**：本章开放词汇提示分离（SAM Audio / AudioSep）面向离线通用音景后期；低延迟实时通话降噪、盲源分离与通用语音修复（MossFormer2、AnyEnhance、UniPASE）归口[第 18 章 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2)。同时，[语言提示分离对照研究](https://arxiv.org/html/2612.22063v1)提示验收须区分“音质清晰”与“听懂提示词”两个维度（例如提示要门铃却分离出清晰的电话铃），有参考轨时须兼查相位，无参考打分（SAJ、Audiobox-Aesthetics）不可替代盲听。

> **§8.4 失效边界**：SAM Audio 默认 `k=8` 配 16 步中点 ODE 达 `256 NFE`，属于离线高精度后期架构，无法用于 `<50 ms` 实时通话降噪；此外若无参考裁判面对冷门乐器或强混响失配（$\rho \to 0$），增大 $k$ 会放大裁判偏置而选出失真候选。

---

<a name="sec-8-5"></a>

## 8.5 全章失效边界总表与 16 道零 GPU 练习（E08-01 ～ E08-16）

<a name="sec-8-5-1"></a>

### 8.5.1 全章核心机制失效边界速查

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代/补救手段 |
|---|---|---|---|
| **AdaLN-Zero + OT-CFM + Dual-CFG** | $10\sim 25$ 步宽带音效与音乐生成 | 单 CFG $w_{\mathrm{cfg}}>7$ 或 Dual-CFG $w_1+w_2>9$ 触发 VAE 高频削波；超 3 个重叠事件易漏检倒序 | 控在 $w_1+w_2\le 9$；接入思维链剧本或显式时间戳，商用前在[生态看板](../site/ecosystem.html)核验许可 |
| **开环自回归全曲音乐 LM** | 歌词咬字强的中短乐段 | 无段落锚点时拍速偏置按式 `(8-6)` 线性发散，超 3 分钟抢拍脱轨 | 改用混合 LM+DiT 或符号规划主干（ACE-Step 1.5 XL / MiniMax-Music3 / YuE2）；核查 DiffRhythm 2 风格依赖 |
| **V2A / JAVG 跨帧率同步** | 单镜头清晰音画同步与物理拟音 | $160\ \mathrm{BPM}$ 下 8 个三十二分音符在 12.5 Hz 碰撞率达 `37.5%`；反物理常识提示易屈服视觉先验 | 配 25 FPS Synchformer + REPA + Scaled-RoPE 与 Audio Sink Token；避开已停服接口 |
| **双轨流匹配分离（SAM Audio）** | 离线多模态高精度分轨与后期编辑 | `Best-of-8` 达 `256 NFE` 无法实时流式；相移使原始 SI-SDR 失效且 $\rho\to 0$ 时重排坍塌 | 实时降噪交[第 18 章 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2)；后制叠加式 `(8-13)` 守恒投影并配 SAJ + 盲听 |

<a name="sec-8-5-2"></a>

### 8.5.2 16 道零 GPU 练习（核心 5 题 + 拓展 11 题）

全部 16 道练习均配有纯 NumPy 零 GPU 确定性脚本，在仓库根目录推荐优先通过统一语义入口 `omni_lab.py` 单题带追踪运行（或在 $0.1\ \mathrm{s}$ 内完成全量数值与音频校验）：

```bash
# 主推：按现行题号单题运行并打印分步追踪（把 E08-01 换为任意 E08-01..16）
.venv/bin/python scripts/omni_lab.py run E08-01 --trace
# 全章 16 题一键汇总与 6 段试听音频校验
.venv/bin/python scripts/omni_lab.py run ch08
.venv/bin/python -m codes.chapters.ch08.chapter08_experiments
.venv/bin/python -m codes.chapters.ch08.examples.generate_ch08_audio --check
```

正文保留覆盖全章四大核心支柱的 **5 道必做核心题**（`E08-01`、`E08-05`、`E08-08`、`E08-10`、`E08-14`），其余 **11 道拓展题**完整保留稳定锚点与手算/代码解答，收录于下方折叠抽屉中。按四阶路线刷题更顺手：

| 渐进阶梯 | 题号索引 | 题型定位 | 核心训练目标 |
|---|---|---|---|
| **第 1 阶：热身手算** | `E08-02`, `E08-05`, `E08-09`, `E08-12`, `E08-15` | 纸笔 5 分钟 | $v$-预测反演、Dual-CFG、帧碰撞、闭式 FAD、464d 拼图 |
| **第 2 阶：核心推导** | `E08-04`, `E08-08`, `E08-10`, `E08-13` | 推导与算量 | 时长消歧、全曲漂移、ITU-R 互相关、32/256 NFE |
| **第 3 阶：零 GPU 实验** | `E08-01`, `E08-03`, `E08-06`, `E08-07` | NumPy 验证 | AdaLN-Zero 雅可比、OT-CFM 曲率、掩码重绘、REPA 梯度 |
| **第 4 阶 ★：前沿综合** | `E08-11`, `E08-14`, `E08-16` | 音画与分离挑战 | Scaled-RoPE 与 Audio Sink、SI-SDR 守恒投影、Best-of-$k$ |

<a id="e08-01"></a>

#### E08-01 `[核心 · 实验]`：DiT AdaLN-Zero 零初始化恒等映射与非零调制

结合式 `(8-1)`～`(8-2)`：① 对 $\mathbf{h}=(1.0, 3.0)^\top$ 证明 $\mathbf{W}_{\mathrm{mod}}=\mathbf{0}, \mathbf{b}_{\mathrm{mod}}=\mathbf{0}$ 时整块恒满足 $\mathbf{Z}=\mathbf{X}$ 且 $\partial\mathbf{Z}/\partial\mathbf{X}=\mathbf{I}$；② 运行 `.venv/bin/python scripts/omni_lab.py run E08-01 --trace` 在 $4\times 8$ 随机潜态（种子 `801`，$\tau=0.35$）上核验零初始化误差、$8\times 8$ 雅可比偏差，以及标准差 `0.25` 非零调制后的 $\|\boldsymbol{\alpha}_1\|_2$ 与 $\|\mathbf{Z}-\mathbf{X}\|_2$。

> **做前直觉预判**：第 0 步水阀 $\boldsymbol{\alpha}$ 拧紧归零时，整块应沦为“透明直通导线”，输出差值与雅可比偏差都应贴近 `0`；打开阀门后特征位移应跃升至 `1` 的量级。

<details>
<summary>提示与答案</summary>

- **提示**：零初始化令六路参数全为零，两条支路乘以 $\boldsymbol{\alpha}_1=\boldsymbol{\alpha}_2=\mathbf{0}$ 严格关闭，且 $(1+\boldsymbol{\gamma})$ 保证第 0 步存在非零门控梯度。
- **关键一步**：$\mathbf{Y}=\mathbf{X}+\mathbf{0}=\mathbf{X}$，$\mathbf{Z}=\mathbf{Y}+\mathbf{0}=\mathbf{X}$，故输入到输出雅可比严格为单位阵 $\mathbf{I}$。
- **最终答案**：零初始化最大输出误差精确为 **`0.0`**，有限差分雅可比偏差仅 **`1.4e-10`**；非零调制激活后 $\|\boldsymbol{\alpha}_1\|_2 = \mathbf{0.410798}$，条件位移 $\|\mathbf{Z}-\mathbf{X}\|_2 = \mathbf{1.791313}$。

</details>

<a id="e08-05"></a>

#### E08-05 `[核心 · 纸笔]`：Dual-CFG 速度分解、精确收缩与削波红线

设 $\mathbf{v}(\varnothing,\varnothing)=(0.2,-0.1,0.15,0.05)^\top$、$\mathbf{v}(\mathbf{c}_1,\varnothing)=(0.8,0.3,0.15,-0.05)^\top$、$\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2)=(0.9,0.4,0.85,0.55)^\top$。① 求增量 $\Delta\mathbf{v}_1,\Delta\mathbf{v}_2$，验证 $w_1=w_2=4.0$ 时精确收缩为单 CFG 并写出相对单 CFG 的单步 NFE 倍数；② 固定 $w_1=3.0$、截断半径 $3.5$，计算 $w_2\in\{1.0, 3.0, 6.0, 10.0\}$ 时的削波溢出量 $\max(0,\|\tilde{\mathbf{v}}\|_2-3.5)$（运行 `.venv/bin/python scripts/omni_lab.py run E08-05 --trace`）。

> **做前直觉预判**：双条件每步比单 CFG 多评估 1 次条件前向（应为 `1.5×`）；当 $w_1+w_2$ 从 `4` 逼近并越过 `9` 时，溢出量应从 `0` 迅速暴涨。

<details>
<summary>提示与答案</summary>

- **提示**：将第 5 章式 `(5-16)` 展开后，令 $w_1=w_2$ 时中间速度正负抵消；每步评估 3 次前向而非 2 次。
- **关键一步**：$\Delta\mathbf{v}_1=(0.6,0.4,0.0,-0.1)^\top$，$\Delta\mathbf{v}_2=(0.1,0.1,0.7,0.6)^\top$；收缩误差 `4.44e-16`，NFE 倍数为 **`1.5×`**。
- **最终答案**：基底 $(2.0,1.1,0.15,-0.25)^\top$ 下，四档 $w_2$ 的削波溢出依次为 **`0.000000`**、**`0.336014`**、**`2.808328`** 与 **`6.379018`**（对应图 40 削波红线）。

</details>

<a id="e08-08"></a>

#### E08-08 `[核心 · 推导]`：四分钟全曲帧预算与 96 小节节拍漂移仿真

对 $D=240\ \mathrm{s}$、$120\ \mathrm{BPM}$ 的 $4/4$ 拍歌曲：① 按式 `(8-6)` 手算 MusicGen（$50\ \mathrm{Hz}\times 4$）、Stable Audio 2（$21.5\ \mathrm{Hz}$）、HeartCodec（$12.5\ \mathrm{Hz}$）与 DiffRhythm 2（$5\ \mathrm{Hz}$）的序列规模；② 取 $\mu_{\mathrm{bias}}=2.5\ \mathrm{ms}$、$\sigma_{\mathrm{jit}}=14.0\ \mathrm{ms}$，手算开环 AR 在第 $b=96$ 小节的理论 RMS 漂移，并与 `.venv/bin/python scripts/omni_lab.py run E08-08 --trace` 64 次仿真对照。

> **做前直觉预判**：单小节 `2.5 ms` 固定抢拍乘以 `96` 小节已达 `240 ms`，叠加随机抖动必然突破半拍（`250 ms`）导致整曲脱拍，而全局网格应能把漂移锁回十几毫秒。

<details>
<summary>提示与答案</summary>

- **提示**：系统偏置项 $b^2\mu_{\mathrm{bias}}^2$ 随小节数呈平方增长，随机方差项 $b\sigma_{\mathrm{jit}}^2$ 呈线性增长。
- **关键一步**：四档序列规模依次为 **`48,000`**、**`5,160`**、**`3,000`** 与 **`1,200`** 帧（DiffRhythm 2 较 MusicGen 缩减 **`40×`**）。
- **最终答案**：理论 RMS 漂移 $\sqrt{(96\times 2.5)^2 + 96\times 14^2} \approx \mathbf{276.43\ \mathrm{ms}}$；64 次仿真测得开环 AR 为 **`262.61 ms`**（超半拍 `250 ms`），8 小节锚点为 **`24.78 ms`**，混合 LM+DiT 稳在 **`12.33 ms`**（缩小超 `21×`）。

</details>

<a id="e08-10"></a>

#### E08-10 `[核心 · 推导]`：ITU-R 非对称同步窗判定与亚帧抛物线互相关

在 $100\ \mathrm{Hz}$ 网格（$3.0\ \mathrm{s}$）注入 6 组 ITU-R 偏移 $\Delta_{\mathrm{AV}}\in\{+80, +30, 0, -40, -120, -200\}\ \mathrm{ms}$（脚本以滞后量 $\tau_{\mathrm{lag}}=-\Delta_{\mathrm{AV}}$ 传参）：① 按式 `(8-7)` 逐一判定合格与穿帮；② 运行 `.venv/bin/python scripts/omni_lab.py run E08-10 --trace` 按式 `(8-8)` 核验三点抛物线细化的最大估计误差。

> **做前直觉预判**：人耳宽容声音晚到（负值至 `-125 ms`）而反感声音早到（正值仅 `+45 ms`），因此 `-120 ms` 应侥幸过关，反倒幅度更小的 `+80 ms` 会率先穿帮。

<details>
<summary>提示与答案</summary>

- **提示**：牢记“负值 = 声滞后（放宽至 `-125 ms`），正值 = 声超前（严卡 `+45 ms`）”。
- **关键一步**：合格为 `+30, 0, -40, -120 ms`；越界穿帮为 **`+80 ms`**（声超前破 `+45 ms` 红线）与 **`-200 ms`**（声滞后破 `-125 ms` 红线）。
- **最终答案**：`E08-10` 在全部 6 组偏移上的最大估计绝对误差仅 **`0.0112 ms`**，避免拿无符号绝对值误放行早响样本。

</details>

<a id="e08-14"></a>

#### E08-14 `[挑战 ★ · 核心实验]`：双轨混音一致性投影与 SI-SDR 尺度不变性

在 $16\ \mathrm{kHz}$ 合成混音（2,048 样点，种子 `814`）上：① 代数证明式 `(8-13)` 严格满足 $\tilde{\mathbf{s}}_{\mathrm{tgt}}+\tilde{\mathbf{s}}_{\mathrm{res}}\equiv\mathbf{x}_{\mathrm{mix}}$ 且为最小二乘最优修正；② 运行 `.venv/bin/python scripts/omni_lab.py run E08-14 --trace` 验证 $3.7\times$ 放大后的 SI-SDR 不变性误差、式 `(8-13)` 前后相对守恒误差与 SI-SDRi 净增益，并说明 $c=-1$ 反相时的盲区。

> **做前直觉预判**：按等比放大不应改变正交投影夹角（SI-SDR 变化应精确为 `0`），而把残差均分补回两轨应把守恒误差从百分之几压到浮点机器零。

<details>
<summary>提示与答案</summary>

- **提示**：均分 $\mathbf{e}_{\mathrm{cons}}$ 满足柯西不等式 $a^2+b^2\ge\frac{1}{2}(a+b)^2$ 等号条件；式 `(8-12)` 中 $c=-1$ 令 $(\alpha')^2=(-\alpha^*)^2$ 保持能量比不变。
- **关键一步**：$\tilde{\mathbf{s}}_{\mathrm{tgt}}+\tilde{\mathbf{s}}_{\mathrm{res}} = \hat{\mathbf{s}}_{\mathrm{tgt}}+\hat{\mathbf{s}}_{\mathrm{res}}+\mathbf{e}_{\mathrm{cons}} \equiv \mathbf{x}_{\mathrm{mix}}$；放大 $3.7\times$ 后 SI-SDR 变化量为精确 **`0.0 dB`**。
- **最终答案**：无约束相对守恒误差由 **`0.098479`**（`9.85%`）骤降至机器零 **`6.71e-17`**；目标轨 SI-SDR 由输入混音 `1.007 dB` 升至 **`16.618 dB`**（净增益 **`SI-SDRi = +15.611 dB`**）；反相 $c=-1$ 虽不降分但回加会抵消，须另检 $\alpha^*>0$。

</details>

<details>
<summary>拓展练习：其余 11 道进阶手算与零 GPU 实验（E08-02～E08-04、E08-06～E08-07、E08-09、E08-11～E08-13、E08-15～E08-16）</summary>

<a id="e08-02"></a>

#### E08-02 `[热身 · 纸笔]`：$v$-预测精确反演与极低信噪比稳健性

在余弦调度 $\alpha_\tau=\sin(\frac{\pi}{2}\tau)$、$\sigma_\tau=\cos(\frac{\pi}{2}\tau)$ 下，对 $\mathbf{z}_1=(1.2,-0.8,0.5,-1.5)^\top$ 与 $\boldsymbol{\epsilon}=(-0.4,0.9,-1.1,0.7)^\top$：① 求 $\tau\in\{0.05, 0.50, 0.95\}$ 的对数信噪比 $\mathrm{SNR}(\tau)$；② 按式 `(8-3)` 对比 $\tau=0.05$ 处 $\epsilon$-预测与 $v$-预测反演误差放大倍数。

- **答案要点**：三处信噪比依次为 **`-22.08 dB`**、**`0.0 dB`**、**`+22.08 dB`**（注意幅值系数先平方再取 $10\log_{10}$）；最大重建误差仅 **`2.22e-16`**；$\tau=0.05$ 时 $\epsilon$-预测放大 `12.7062×`，而 $v$-预测仅 `0.9969×`（二者之比 $1/\alpha_\tau\approx 12.7455$）。

<a id="e08-03"></a>

#### E08-03 `[实验 · 零 GPU]`：OT-CFM 直线流对比弯曲 VP 轨迹曲率与 ODE 误差

给定 $\mathbf{z}_0=(1.0,0.0,-0.8,0.6)^\top$、$\mathbf{z}_1=(-0.5,1.2,0.9,-0.4)^\top$ 与带反馈项速度场 $\mathbf{v}(\mathbf{z},\tau)=\dot{\mathbf{z}}_*(\tau)+0.35(\mathbf{z}-\mathbf{z}_*(\tau))$，对比 OT-CFM 直线流与三角弯曲 VP 轨迹在 $1,4,16$ 步 Euler / RK2 下的误差。

- **答案要点**：OT-CFM 曲折度 `1.0`、曲率 `0.0`、1 步 Euler 误差 `0.0`；弯曲 VP 曲折度 **`1.026693`**、曲率 **`0.462397`**，4 步 Euler 误差 **`0.289519`**，4 步中点法（8 NFE）降至 **`0.020367`**（缩 `14.2×`），16 步中点法降至 **`0.001392`**（符合 $O(h^2)$）。

<a id="e08-04"></a>

#### E08-04 `[核心 · 推导]`：Stable Audio 时长条件嵌入的乐曲段落位置消歧

用 32 维傅里叶时长编码器编码四段 10 秒窗口：前奏 `(0, 180)`、副歌 `(60, 180)`、尾奏 `(170, 180)` 与独立短音效 `(0, 10)`，手算归一化结束进度并核对脚本余弦相似度。

- **答案要点**：结束进度依次为 **`0.0556`**、**`0.3889`**、**`1.0000`**、**`1.0000`**；脚本测得嵌入余弦为：前奏对比尾奏 **`0.3009`**，前奏对比短音效 **`0.4950`**，副歌对比尾奏 **`0.0614`**。

<a id="e08-06"></a>

#### E08-06 `[实验 · 零 GPU]`：掩码 ODE 音频局部修复（Inpainting / DAW 重绘）

在 $32\times 6$ 正弦潜序列上掩蔽中部 12 帧 `[10, 22)`，按式 `(8-4)` 钳位保留区并用仅依赖可见边界第 9、22 帧线性目标的松弛速度场跑 16 步中点法修复（种子 `806`）。

- **答案要点**：20 帧保留区最大误差严格为 **`0.0`**；16 步中点法相对解析解 $h+(z_0-h)/e$ 的积分 RMSE 仅 **`0.000303`**，相对隐藏真值 RMSE 为 **`0.694878`**，第 9 到 10 帧接缝跳变由 `1.5171` 降至 `1.4831`。

<a id="e08-07"></a>

#### E08-07 `[实验 · 零 GPU]`：REPA 中间层表征对齐损失与解析梯度验算

对 $24\times 10$ 中间状态与 $24\times 8$ 冻结教师特征经线性投影（种子 `807`）计算式 `(8-5)` 负余弦对齐损失，核验 `(2, 5)` 分量中心有限差分梯度误差与 60 步（步长 `0.5`）平均余弦演进。

- **答案要点**：切空间梯度垂直于 $\hat{\mathbf{p}}_t$，`(2, 5)` 分量中心差分误差约 **`1.14e-11`**；60 步后平均余弦由 **`0.041993`** 升至 **`0.584331`**（因 $1/\|\mathbf{p}_t\|_2$ 局部曲率放大，固定大步长出现 `16` 次回落）。

<a id="e08-09"></a>

#### E08-09 `[热身 · 纸笔]`：符号乐谱精确音程对比 12.5 Hz 高速音符帧碰撞

对 $160\ \mathrm{BPM}$ 连续 8 个三十二分音符跑句，手算起始间隔 IOI 与落入 $12.5\ \mathrm{Hz}$（$80\ \mathrm{ms}$/帧）网格后的独立帧槽数和碰撞坍缩率。

- **答案要点**：四分/十六分/三十二分音符间隔依次为 **`375.0 ms`**、**`93.75 ms`**、**`46.875 ms`**；8 个时刻落入帧号 `0, 0, 1, 1, 2, 2, 3, 4`，仅占 **`5`** 槽，碰撞坍缩率 **`37.5%`**；符号 MIDI `(60, 64, 67)` 则零损记录 `[4, 7]` 半音程。

<a id="e08-11"></a>

#### E08-11 `[挑战 ★ · 综合实验]`：跨帧率 Scaled-RoPE 锁相与 Audio Sink 汇聚槽

① 视频 $r_v=25\ \mathrm{Hz}$、音频 $r_a=43.06640625\ \mathrm{Hz}$，按式 `(8-9)` 求缩放因子并核验 $1.0\ \mathrm{s}$、$3.5\ \mathrm{s}$ 相位误差；② 在 4 条查询与 12 条弱相关噪声键上检验前置零旋转零值汇聚槽的降噪与吸收质量（种子 `811`）。

- **答案要点**：缩放因子 $r_v/r_a\approx\mathbf{0.5805}$；未缩放 RoPE 在 $1.0\ \mathrm{s}$ 误差高达 **`3.0705 rad`**，缩放后在 $1.0\ \mathrm{s}$、$3.5\ \mathrm{s}$ 压至 **`1.78e-15 rad`** 与 **`7.11e-15 rad`**；Audio Sink 吸收 **`74.08%`** 冗余权重，输出噪声范数由 **`2.0799`** 降至 **`0.5390`**。

<a id="e08-12"></a>

#### E08-12 `[热身 · 纸笔]`：最小操作指标盒 #3——闭式高斯 FAD 与 CLAP 余弦

对四维对角高斯 $\mathcal{N}(\mathbf{0}, \mathrm{diag}(1.0, 0.64, 0.25, 0.16))$ 与 $\mathcal{N}((0.5,-0.3,0.2,0.1)^\top, \mathrm{diag}(1.44, 0.81, 0.36, 0.25))$ 求闭式 FAD，并算音频向量 $(0.8, 0.5, 0.2, -0.1)^\top$ 对匹配 `(0.75, 0.55, 0.25, -0.05)` 与错配 `(-0.4, 0.1, 0.7, 0.6)` 文本的 CLAP 余弦。

- **答案要点**：均值平方差 `0.39` + 标准差平方差 `0.07` 得精确 **`FAD = 0.460000`**（不可误拿方差直接相减）；CLAP 余弦匹配为 **`0.9947`**，错配为 **`-0.1940`**。

<a id="e08-13"></a>

#### E08-13 `[核心 · 推导]`：Meta SAM Audio DAC-VAE 双轨打包与 16 步中点 ODE

对 48 kHz / 25 Hz、双轨各 128 通道规格：① 求时间压缩比、单帧时长、1.0 s 拼接形状，以及无 CFG 时 16 步中点 ODE 单候选与 `Best-of-8` 总 NFE；② 核验 4 步 Euler 与 16 步中点法潜 RMSE 差距。

- **答案要点**：压缩比 **`1,920×`**、单帧 **`40.0 ms`**、1.0 s 形状 **`(25, 256)`**；单候选 `16 × 2 = 32 NFE`，`Best-of-8` 共 **`256 NFE`**；潜 RMSE 由 4 步 Euler 的 **`0.021608`** 压至 16 步中点法的 **`0.000571`**（提升 **`37.8×`**）。

<a id="e08-15"></a>

#### E08-15 `[热身 · 纸笔]`：SAM Audio 帧级时间跨度锚点与 464 维拼接

对 $3.0\ \mathrm{s}$、25 Hz 音频标注 `[0.4, 1.0] s` 与 `[1.8, 2.4] s` 两段目标区（跨度嵌入 `16d`），求总帧数、活跃帧占比与 DiT 入口单帧通道总宽度。

- **答案要点**：总计 **`75`** 帧，活跃 **`30`** 帧（占比 **`40.0%`**）；逐帧通道拼接总宽度 `256 + 128 + 64 + 16 = 464`；变长 T5 文本序列走每层 Cross-Attention 注入。

<a id="e08-16"></a>

#### E08-16 `[挑战 ★ · 综合实验]`：测试时 Best-of-$k$ 重排收益与裁判失配失效边界

在 60 次重复仿真（$Q\sim\mathcal{N}(10.0, 2.5^2)\ \mathrm{dB}$，种子 `816`）中，按式 `(8-14)` 预测 $\rho=0$ 理论收益，并核验校准裁判（CLAP+SAJ）在 $k\in\{1,2,4,8\}$ 下的增益及随机裁判表现。

- **答案要点**：$\rho=0$ 理论期望增益精确为 **`0.0 dB`**；校准裁判四档收益依次为 `0.000`、`+1.459`、`+2.064`、**`+2.902 dB`**（对数边际递减，支撑默认 `k=8`）；无关随机裁判在 `k=8`（`256 NFE`）坍缩至仅 **`+0.291 dB`** 噪声涨落。

</details>

> **本章如果只记住 3 件事 & 下一章阅读导航**
>
> 1. **连续 VAE + 1D DiT + OT-CFM / REPA 统一宽带音频生成**：AdaLN-Zero 零初始化保深网稳定，$v$-预测消除低信噪比奇点，OT-CFM 压缩推理步数、REPA 压缩训练步数，双条件调参须守住 $w_1 + w_2 \le 9$ 削波红线。
> 2. **长曲与音画同步靠“结构规划 + 物理时钟锁相”**：开环自回归会按小节平方放大拍速漂移，须配混合 LM+DiT 网格；音视频协同须用 Scaled-RoPE 按 $r_v/r_a$ 锁齐物理秒，并按带符号 ITU-R 非对称窗 $[-125, +45]\ \mathrm{ms}$ 验收。
> 3. **双轨守恒分离是离线高精度路线**：SAM Audio 用 `464d` 逐帧拼接 + 双轨混音守恒投影 + `Best-of-8`（`256 NFE`）大幅抬升感知分离度，但离线高 NFE 无法满足 `<50 ms` 实时通话要求。
>
> **下一章阅读导航（跨 Part II → Part III）**：至此，第二部分“单流听说、多流主干、音频推理与通用音频生成”（第 5～8 章）全部收官。下一站正式跨入**第三部分“实时对话与智能体系统篇”**，前往 **[第 9 章：全双工对话、轮次预测与自然打断](09_full-duplex-dialogue.md)**——从“离线生成好听的音频”，转向“像真人打电话一样在 `200 ms` 节拍内一边听、一边说、区分轻声附和与真实抢话”。

---

## 延伸阅读与核心文献

1. **音效扩散、DiT 调制与表征对齐**：Liu et al. (2023), *AudioLDM 2* (`arXiv:2308.05734`); Vyas et al. (2023), *Audiobox* (`arXiv:2312.15821`) & Tjandra et al. (2025), *Audiobox Aesthetics* (`arXiv:2502.05139`); Evans et al. (2024), *Stable Audio 1/2/Open* (`arXiv:2402.04825`, `2404.10301`, `2407.14358`) & Novack et al. (2025), *Stable Audio Open Small* (`arXiv:2505.08175`); Yu et al. (2024), *REPA* (`arXiv:2410.06940`); Hung et al. (2024), *TangoFlux* (`arXiv:2412.21037`); Liu et al. (2025), *ThinkSound* (`arXiv:2506.21448`); Sun et al. (2026), *MiDashengLM-Gen* (`arXiv:2608.11804`).
2. **全曲音乐生成与长时结构规划**：Copet et al. (2023), *MusicGen* (`arXiv:2306.05284`); Gong et al. (2025/2026), *ACE-Step* & *ACE-Step 1.5* (`arXiv:2506.00045`, `2602.00744`); Jiang et al. (2025), *DiffRhythm 2* (`arXiv:2510.22950`); Yuan et al. (2025/2026), *YuE* & *YuE2* (`arXiv:2503.08638`, `2609.33757`); Yang et al. (2026), *HeartMuLa* (`arXiv:2601.10547`); Lei et al. (2026), *LeVo 2* (`arXiv:2606.30642`); Feng et al. (2026), *StepAudio 3 Music* (`arXiv:2609.16034`).
3. **同步视频配音（V2A）与原生音视频联合生成（JAVG）**：Iashin et al. (2024), *Synchformer* (`arXiv:2401.16423`); Cheng et al. (2024), *MMAudio* (`arXiv:2412.15322`); Wang et al. (2025), *Kling-Foley* (`arXiv:2506.19774`); Shan et al. (2025), *HunyuanVideo-Foley* (`arXiv:2508.16930`); Low et al. (2025), *Ovi* (`arXiv:2510.01284`); HaCohen et al. (2026), *LTX-2* (`arXiv:2601.03233`); Su et al. (2026), *OmniForcing* (`arXiv:2603.11647`); Cui et al. (2026), *AV-Phys Bench* (`arXiv:2605.07061`); *StemCue* (`arXiv:2612.17710`).
4. **指令音频编辑与通用提示分离**：Wang et al. (2023), *AUDIT* (`arXiv:2304.00830`); Liu et al. (2023), *AudioSep* (`arXiv:2308.05037`); Ma et al. (2024), *CLAPSep* (`arXiv:2402.17455`); Yuan et al. (2024), *FlowSep* (`arXiv:2409.07614`); Shi et al. (2025), *SAM Audio* (`arXiv:2512.18099`); 语言提示分离感知评测研究 (`arXiv:2612.22063`).
5. **2026-12-25 官方发布与许可真源**：Google DeepMind (`Lyria 4` 发布与 `lyria-realtime-exp` 停服公告，2026-12-15；`Veo 3.1` / `gemini-omni-1.2-flash`)；MiniMax (`MiniMax-Music3` 开源权重与社区许可，2026-08-13)；Lightricks (`LTX-2.5` 22B 与 LTX-2.x 社区许可，2026-08-11 / rev. 2026-11-11)；OpenMOSS (`MOVA` 32B MoE Apache-2.0)；ACE-Step (`1.5 XL 4B` MIT)；Stability AI (`Stable Audio 2.5`)；Mirelo (`SFX 2.1`)；Suno (`v6 / v6.1`)；Seedance 2.5 / Wan 3.0 / Kling 4.5 Preview；OpenAI API Deprecations (`Sora 2 / Pro` 停服公告，2026-09-24)。
