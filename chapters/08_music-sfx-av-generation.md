# 第 8 章 · 音乐、音效、原生音视频生成与指令分离

🌐 **简体中文** ｜ [English](../chapters_en/08_music-sfx-av-generation.md)

推开一扇虚拟录音棚的大门，你会立刻遭遇三类与纯语音截然不同的听觉任务：第一类是根据一句“暴雨夜中玻璃杯坠落瓷砖”生成逼真的宽带环境音效；第二类是把一段歌词与风格提示变成四分钟主歌副歌分明、人声与伴奏严丝合缝的完整立体声歌曲；第三类则是看着一段无声视频为其精准配出毫秒级贴合的拟音，或者像图像分割那样，只凭一句描述、一帧视觉掩码或几段时间戳，就把混音里的单一乐器干净地剥离出来。

第 5～7 章聚焦于语音识别、语音合成与音频理解推理。本章进入第二部分的收官篇——**音乐、音效、原生音视频生成与指令分离**。全章围绕一条统一的技术主线展开：为什么 2024～2026 年的非语音生成系统几乎全部从 U-Net 潜扩散转向基于 `AdaLN-Zero` 与最优传输条件流匹配（OT-CFM）的扩散变换器（DiT），以及这一连续生成底座如何进一步扩展到多分钟全曲结构、原生音视频联合扩散与双轨混音一致性分离。

> **前置门槛与双轨阅读指引（首遍速通 vs. 二遍深挖）**：本章属于 **关卡 2b（Gate 2b）**，默认读者已掌握[第 0 章](00_math-foundations.md)的 STFT/梅尔谱与注意力/RoPE、[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2) 的 OT-CFM 直线流、Euler/中点积分与 CFG 基础，并了解第 3 章的连续 VAE 与神经编解码器。全部 16 道零 GPU 纯 NumPy 验证实验位于 [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py)。
>
> - **🌱 首遍主干必读**：§8.1（DiT AdaLN-Zero、$v$-预测与 Dual-CFG）、§8.2.1～§8.2.2（长时音乐帧率预算与全曲架构收敛）、§8.3.1～§8.3.3（音画同步容差窗口与 MMAudio/JAVG）、§8.4.2～§8.4.3（SAM Audio 提示分离与 SI-SDR）。
> - **🔬 二遍进阶与谱系选读**：§8.2.3 `[★★ 进阶选读]` 符号对齐与混音母带、各节折叠的早期模型谱系，以及配套手册 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) / [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。

> **实战手册与互动实验联动**：结合 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) 查看生成模型主干架构，并在 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 核对音乐与音效数据集许可边界；在 [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html) 对比 OT-CFM 直线 ODE 轨迹、弯曲路径与高 CFG 金属过冲现象，在 [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html) 验证三维 `TMRoPE` 音视频帧同步。

> **最小操作指标盒 #3（音乐、音效、音视频生成与分离核心口径）**：在进入各节算法前，先锚定本章反复出现的五项最小操作指标。完整数学定义、语料划分与四条音频评测红线见 **第 15 章** 与 **附录 C §23.3**。
>
> | 指标 | 方向 | 最小操作含义 | 工程红线提示 |
> |---|---|---|---|
> | **FAD** | $\downarrow$ 越低越好 | 真实集与生成集在冻结音频编码器特征空间的高斯 Fréchet 距离 | 16 kHz VGGish-FAD 对高频失真不敏感，44.1/48 kHz 音乐需配合 CLAP 或 EnCodec 特征 |
> | **KLD** | $\downarrow$ 越低越好 | 真实与生成音频在事件分类器输出标签分布上的 KL 散度 | 仅衡量事件类别配对，不反映立体声像与精细音色质感 |
> | **CLAPScore** | $\uparrow$ 越高越好 | 生成音频与文本提示在 CLAP 共享球面空间的余弦相似度 | 存在词袋偏置与顺序盲区，不能替代真人盲听 |
> | **DeSync** | 绝对偏差 $\downarrow$ 越小越好 | Synchformer 或起始点互相关估计的音画时间偏移（ms） | 带符号偏移另按 ITU-R BT.1359 判窗，声滞后为负（至 $-125\ \mathrm{ms}$）、声超前为正（至 $+45\ \mathrm{ms}$） |
> | **SI-SDR** | $\uparrow$ 越高越好 | 消除线性幅值缩放影响后的目标源信噪失真比（dB） | 分离任务需同时报告相对原始混音的增益 **SI-SDRi** 与残余泄漏 |

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 潜在扩散与流匹配音效生成：AdaLN-Zero、$v$-预测与 Dual-CFG（[§8.1](#sec-8-1)） | 式 (8-1) ～ 式 (8-9) | 图 113、图 40、图 41 | [`E08-01`](#e08-01) ～ [`E08-07`](#e08-07) |
| 全曲音乐生成、节拍调性结构控制与符号对齐（[§8.2](#sec-8-2)） | 式 (8-10) ～ 式 (8-11) | 图 42 | [`E08-08`](#e08-08)、[`E08-09`](#e08-09) |
| 视频配音（V2A Foley）、DeSync / 缩放 RoPE 与原生音视频联合生成（[§8.3](#sec-8-3)） | 式 (8-12) ～ 式 (8-16) | 图 43、图 114 | [`E08-10`](#e08-10) ～ [`E08-12`](#e08-12) |
| 指令音频编辑与多提示通用声源分离（Meta SAM Audio，[§8.4](#sec-8-4)） | 式 (8-17) ～ 式 (8-22) | 图 115、图 44 | [`E08-13`](#e08-13) ～ [`E08-16`](#e08-16) |

---

<a name="sec-8-1"></a>

## 8.1 潜在扩散与流匹配音效生成：AdaLN-Zero、v-预测与 Dual-CFG

与语音主要集中于 $80\ \mathrm{Hz}\sim 8\ \mathrm{kHz}$、受发声器官强约束不同，通用音效（SFX）与拟音（Foley）覆盖 $20\ \mathrm{Hz}\sim 20\ \mathrm{kHz}$ 全频带，同时包含极窄瞬态冲击、宽带噪声织体与复杂空间混响。早期工作采用 2D 卷积 U-Net 在梅尔谱潜空间做噪声预测扩散，但卷积受限于局部感受野，在长程节奏连贯性与可变时长控制上频频受挫。自 2024 年起，音效生成全面转向**连续音频自编码器（VAE）+ 一维扩散变换器（DiT）+ 流匹配（OT-CFM）**范式。

<a name="sec-8-1-1"></a>

### 8.1.1 物理与信息论直觉：为何音频生成从 U-Net 转向 DiT 流匹配

可以把音频潜空间生成想象成把一团三维雾气（高斯白噪声 $\mathbf{z}_0$）塑造成一座雕塑（目标音频潜表示 $\mathbf{z}_1$）。传统 2D U-Net 把梅尔谱当成静态图片处理，沿着高度（频率）和宽度（时间）共享平移不变卷积核；然而在声学物理中，频率轴并不具备平移不变性——把 $200\ \mathrm{Hz}$ 的低频共振平移到 $4000\ \mathrm{Hz}$ 会彻底改变物理材质与听感。

换成一维 DiT 后，音频编码器先将每帧 $40\sim 46\ \mathrm{ms}$ 的全频带声学状态压成单个高维连续向量 $\mathbf{z}_t \in \mathbb{R}^{D}$，再由全局自注意力沿时间轴做任意跨度的依赖建模。配合**零初始化自适应层归一化（AdaLN-Zero）**，流时间 $\tau \in [0, 1]$ 与条件向量得以在每一层精准调节信号幅度；配合 **OT-CFM 直线路径**，传输轨迹曲率归零，仅需 $10\sim 25$ 步数值积分即可生成高保真宽带音频。

<a name="sec-8-1-2"></a>

### 8.1.2 极小手算玩具例：AdaLN-Zero 零初始化、v-预测反演与双条件引导

先通过三个可纸笔复算的微型算例，建立对本节三个核心公式的肌肉记忆（分别对应实验 `E08-01`、`E08-02`、`E08-05`）。

1. **AdaLN-Zero 零初始化“恒等阀门”手算**：把残差门控 $\boldsymbol{\alpha}$ 想象成装在每层支路出口的水阀——训练第 0 步时把水阀完全拧紧（$\boldsymbol{\alpha}=\mathbf{0}$），输入潜特征直接沿残差主干原封不动流向输出，数十层深网起步零梯度衰减。具体看一个二维向量 $\mathbf{h} = [1.0, 3.0]^\top$：无仿射层归一化先减均值 $2.0$、除标准差 $1.0$ 得 $\bar{\mathbf{h}} = [-1.0, 1.0]^\top$；零初始化下三组参数全为零，支路乘零关闭，整层严格输出 $\mathbf{x}_{\mathrm{out}} = \mathbf{x}$。待训练打开阀门后，若当前流时间给出 $\boldsymbol{\gamma} = [0.5, -0.5]^\top$ 与 $\boldsymbol{\beta} = [2.0, -1.0]^\top$，调制输出为：
   $$\tilde{\mathbf{h}} = (1 + \boldsymbol{\gamma}) \odot \bar{\mathbf{h}} + \boldsymbol{\beta} = \begin{bmatrix} 1.5 \times (-1.0) + 2.0 \\ 0.5 \times 1.0 + (-1.0) \end{bmatrix} = \begin{bmatrix} 0.5 \\ -0.5 \end{bmatrix}$$
2. **低信噪比下的反演**。余弦调度取 $\alpha_\tau=\sin(\pi\tau/2)$、$\sigma_\tau=\cos(\pi\tau/2)$。当 $\tau=0.05$ 时，信噪比约为 $-22.08\ \mathrm{dB}$。固定带噪输入，给噪声预测和速度预测各加 $0.001$，还原信号分别变化约 $-0.012706$ 和 $-0.000997$。这只比较相同扰动对反演的影响。
3. **Dual-CFG 独立双模态速度矢量加法**：单标量 CFG 只能把视频节拍与文本音色按同一倍数一起拉扯；Dual-CFG 则像二维平面里的矢量分解，给视频节拍增量 $\Delta\mathbf{v}_v$ 和文本音色增量 $\Delta\mathbf{v}_t$ 分别配两只独立旋钮 $(w_v, w_t)$。设无条件速度为 $\mathbf{v}(\varnothing,\varnothing) = [0.2, -0.1]^\top$，仅给视频时为 $[0.8, 0.3]^\top$（故 $\Delta\mathbf{v}_v = [0.6, 0.4]^\top$），再叠加文本时为 $[0.9, 0.8]^\top$（故 $\Delta\mathbf{v}_t = [0.1, 0.5]^\top$）。取 $(w_v, w_t) = (2.0, 3.0)$ 直接相加：
   $$\tilde{\mathbf{v}} = \begin{bmatrix} 0.2 \\ -0.1 \end{bmatrix} + 2.0\begin{bmatrix} 0.6 \\ 0.4 \end{bmatrix} + 3.0\begin{bmatrix} 0.1 \\ 0.5 \end{bmatrix} = \begin{bmatrix} 1.7 \\ 2.2 \end{bmatrix}$$
   当 $w_v = w_t = w_{\mathrm{cfg}}$ 时，中间项 $\mathbf{v}(\mathbf{c}_v,\varnothing)$ 正负相消，精确收缩为单条件 CFG。

<a name="sec-8-1-3"></a>

### 8.1.3 零跳步数学推导：AdaLN-Zero、v-预测 vs. OT-CFM 曲率与 Dual-CFG

#### 1. DiT 与 AdaLN-Zero 条件调制

给定输入潜序列 $\mathbf{X} \in \mathbb{R}^{T \times D}$ 与条件汇总向量 $\mathbf{c}_{\mathrm{emb}} \in \mathbb{R}^{D_c}$（由连续流时间 $\tau \in [0, 1]$ 的正弦傅里叶嵌入与全局文本、时长条件相加而成），单个 DiT 块先通过零初始化线性映射回归出六组调制参数：

$$\bigl[\boldsymbol{\gamma}_1,\; \boldsymbol{\beta}_1,\; \boldsymbol{\alpha}_1,\; \boldsymbol{\gamma}_2,\; \boldsymbol{\beta}_2,\; \boldsymbol{\alpha}_2\bigr] = \mathbf{W}_{\mathrm{mod}}\,\mathrm{SiLU}(\mathbf{c}_{\mathrm{emb}}) + \mathbf{b}_{\mathrm{mod}} \in \mathbb{R}^{6D} \tag{8-1}$$

随后在无仿射层归一化 $\mathrm{LN}(\cdot)$ 之后执行尺度偏移与门控残差更新：

$$\begin{aligned}
\mathbf{H}_1 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_1\bigr) \odot \mathrm{LN}(\mathbf{X}) + \boldsymbol{\beta}_1, \qquad
\mathbf{Y} = \mathbf{X} + \boldsymbol{\alpha}_1 \odot \mathrm{Attn}(\mathbf{H}_1), \\
\mathbf{H}_2 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_2\bigr) \odot \mathrm{LN}(\mathbf{Y}) + \boldsymbol{\beta}_2, \qquad
\mathbf{Z} = \mathbf{Y} + \boldsymbol{\alpha}_2 \odot \mathrm{FFN}(\mathbf{H}_2)
\end{aligned} \tag{8-2}$$

**退化极限自检与起步唤醒机制**：初始化令 $\mathbf{W}_{\mathrm{mod}} = \mathbf{0}$、$\mathbf{b}_{\mathrm{mod}} = \mathbf{0}$，式 (8-1) 输出全零，代入式 (8-2) 得 $\mathbf{Y} = \mathbf{Z} = \mathbf{X}$。

由此单块雅可比满足 $\partial \mathbf{Z} / \partial \mathbf{X} = \mathbf{I}$，跨 $L$ 层连乘仍有 $\partial\mathbf{X}^{(L)}/\partial\mathbf{X}^{(0)} = \prod_{l=1}^{L}\mathbf{I} = \mathbf{I}$（实验 `E08-01` 测得输出误差 $0.0$、雅可比偏离 $< 10^{-9}$）。

为何写 $(1+\boldsymbol{\gamma})\odot\mathrm{LN}(\mathbf{X})$ 而非 $\boldsymbol{\gamma}\odot\mathrm{LN}(\mathbf{X})$，且 $\boldsymbol{\alpha}=\mathbf{0}$ 时块如何脱离恒等不动点？

因为 $(1+\boldsymbol{\gamma})$ 在 $\boldsymbol{\gamma}=\mathbf{0}$ 时保留 $\mathbf{H}_1=\mathrm{LN}(\mathbf{X})\ne\mathbf{0}$，使第 0 步产生非零门控梯度 $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1 = \sum_{t=1}^{T}(\partial\mathcal{L}/\partial\mathbf{Y}_t)\odot\mathrm{Attn}(\mathrm{LN}(\mathbf{X}))_t\ne\mathbf{0}$ 推开阀门。

若改写为 $\boldsymbol{\gamma}\odot\mathrm{LN}(\mathbf{X})$，零初始化会把 $\mathbf{H}_1$ 清零并把 $\boldsymbol{\alpha},\boldsymbol{\gamma}$ 锁死在零梯度鞍点；而在 $(1+\boldsymbol{\gamma})$ 下，第 1 步打开 $\boldsymbol{\alpha}_1\ne\mathbf{0}$ 后，梯度便顺畅回流至 $\boldsymbol{\gamma}_1,\boldsymbol{\beta}_1$ 与注意力、FFN 权重。

![图113 音频流匹配 DiT 严格左到右数据流：AdaLN-Zero 显式调制连线与块外 Dual-CFG 和 REPA](../figures/fig113_concept_adaln_zero_dit.png)

读**图 113** 时，请严格沿**自左向右**的 `① → ② → ③` 主流向拆解块内与块外分工：

1. **阶段 ① 三路输入进入主干**：顶部的流时间 $\tau$ 与时长嵌入经零初始化 MLP 生成六路调制总线 $(\boldsymbol{\gamma}, \boldsymbol{\beta}, \boldsymbol{\alpha})\times 2$；中部是 `25 Hz` 的连续音频潜序列 $\mathbf{X} = \mathbf{z}_\tau$；底部是文本（T5/CLAP）或视频（SigLIP-2）多模态条件 $\mathbf{c}$。
2. **阶段 ② AdaLN-Zero DiT 块内连线**：音频主干先过 `LN(X)×(1+γ1)+β1 → Self-Attn → ×α1`，与虚线残差直通相加；再经过注入多模态 `K/V = c` 的 **Cross-Attention**（式 8-2 聚焦主干调制核心，条件 DiT 在两步间插入交叉注意力以读入文本/视频）；接着过 `LN(Y)×(1+γ2)+β2 → FFN → ×α2` 并加回残差。初始 $\alpha_1 = \alpha_2 = 0$ 如关闭的水阀，保证起步精确恒等直通。
3. **阶段 ③ 块外推理与训练挂钩（切分清晰）**：右上角明确标出 **Dual-CFG 速度场组合在 DiT 块外执行**——即对整张网络跑完三路独立前向再按式 (8-7) 合成速度场并走 16 步 ODE，绝非写在某层交叉注意力内部；右下角则是在训练期从中间层引出的 **REPA 语义对齐损失**（详见下文式 8-9）。

#### 2. $v$-预测潜扩散与 OT-CFM 路径曲率定量对比

统一采用全局符号 `N2` 规定的流时间 $\tau \in [0, 1]$：起点 $\tau = 0$ 为标准高斯噪声 $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0},\mathbf{I})$，终点 $\tau = 1$ 为干净音频潜变量 $\mathbf{z}_1 = \mathcal{E}(\mathbf{x})$。

**方案 A：方差保持 $v$-预测潜扩散（Stable Audio 1/2/Open 采用）**。选取满足单位圆约束 $\alpha_\tau^2 + \sigma_\tau^2 = 1$ 的余弦调度 $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$、$\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$，构造加噪潜变量与 $v$-预测目标：

$$\mathbf{z}_\tau = \alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0, \qquad \mathbf{v}_\tau = \alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1 \tag{8-3}$$

用 $\alpha_\tau$ 与 $\sigma_\tau$ 线性组合式 (8-3) 的两式，一步步消元即可解出精确反演公式：

$$\begin{aligned}
\alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau &= \alpha_\tau(\alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0) - \sigma_\tau(\alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1) = (\alpha_\tau^2 + \sigma_\tau^2)\mathbf{z}_1 = \mathbf{z}_1, \\
\sigma_\tau \mathbf{z}_\tau + \alpha_\tau \mathbf{v}_\tau &= \sigma_\tau(\alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0) + \alpha_\tau(\alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1) = (\sigma_\tau^2 + \alpha_\tau^2)\mathbf{z}_0 = \mathbf{z}_0
\end{aligned} \tag{8-4}$$

对应训练目标为 $\mathcal{L}_{v\text{-LDM}}(\theta) = \mathbb{E}_{\tau,\mathbf{z}_0,\mathbf{z}_1}[\|\mathbf{v}_\theta(\mathbf{z}_\tau,\tau,\mathbf{c}) - \mathbf{v}_\tau\|_2^2]$。

式 (8-3) 中，系数 $(\sigma_\tau,\alpha_\tau)$ 沿单位圆走过四分之一圈。潜空间中的轨迹由两个端点向量加权合成，只有它们相互正交且均为单位向量时才是同样的单位圆弧。逐项求导得到 $\dot{\mathbf{z}}_\tau = \tfrac{\pi}{2}(\cos(\tfrac{\pi}{2}\tau)\mathbf{z}_1 - \sin(\tfrac{\pi}{2}\tau)\mathbf{z}_0)$。

**方案 B：最优传输条件流匹配（OT-CFM / Rectified Flow）**。AudioBox、TangoFlux、MMAudio、ACE-Step 与 SAM Audio 等系统均采用此路线。如[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2) 所示，OT-CFM 直接构造匀速直线插值与常速度目标：

$$\mathbf{z}_\tau = (1 - \tau)\mathbf{z}_0 + \tau \mathbf{z}_1, \qquad \mathbf{u}_\tau(\mathbf{z}_\tau \mid \mathbf{z}_0, \mathbf{z}_1) = \mathbf{z}_1 - \mathbf{z}_0, \qquad \mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{\tau,\mathbf{z}_0,\mathbf{z}_1}\!\Big[\big\|\mathbf{v}_\theta(\mathbf{z}_\tau, \tau, \mathbf{c}) - (\mathbf{z}_1 - \mathbf{z}_0)\big\|_2^2\Big] \tag{8-5}$$

对起点与终点不同的路径，定义**路径曲折度（Tortuosity）** $\rho_{\mathrm{len}}$ 与 **Rectified Flow 速度曲率泛函** $S_{\mathrm{curv}}$。前者比较路程与直线距离，后者量化瞬时速度偏离平均速度的程度。若路径绕一圈回到起点，分母为零，曲折度无定义。

$$\rho_{\mathrm{len}} = \frac{\int_0^1 \|\dot{\mathbf{z}}_\tau\|_2\,\mathrm{d}\tau}{\|\mathbf{z}_1 - \mathbf{z}_0\|_2} \ge 1, \qquad S_{\mathrm{curv}} = \int_0^1 \big\|\dot{\mathbf{z}}_\tau - (\mathbf{z}_1 - \mathbf{z}_0)\big\|_2^2\,\mathrm{d}\tau \ge 0 \tag{8-6}$$

**截断误差与退化极限**。令 $h=1/N$，设速度场光滑且对状态满足 Lipschitz 条件，常数为 $L$。Euler 从精确起点走一步，泰勒展开的首个漏项为 $\frac{h^2}{2}\ddot{\mathbf{z}}_\tau$。在单位时间内累积 $N$ 步，离散 Gronwall 不等式给出 $E_{\mathrm{Euler}}(N)\le \frac{e^L-1}{2LN}\max_\tau\|\ddot{\mathbf{z}}_\tau\|_2$。当 $L\to0$ 时，系数趋于 $1/(2N)$。

显式中点法（RK2）先用 Euler 走半步，试算中点状态误差为 $O(h^2)$，斜率误差至多为 $O(Lh^2)$。乘以 $h$，再加中点求积本身的 $O(h^3)$ 误差，累积后全局误差为 $O(N^{-2})$。例如 $z(0)=0$、$\dot z=2\tau+z-\tau^2$ 的精确解 $z=\tau^2$ 三阶导恒为零，但一步中点法在 $\tau=0.5$ 试得 $z=0$，斜率为 $1+0-0.25=0.75$，终值仍比真值 $1$ 少 $0.25$。

对式 (8-3) 的三角插值再求一次导数，得到 $\ddot{\mathbf{z}}_\tau = -(\frac{\pi}{2})^2\mathbf{z}_\tau$，加速度模长约为 $2.467\|\mathbf{z}_\tau\|_2$。若端点是二维正交单位向量 $\mathbf{z}_0=(1,0)$、$\mathbf{z}_1=(0,1)$，则弧长为 $\pi/2$，弦长为 $\sqrt{2}$，曲折度为 $\pi/(2\sqrt{2}) \approx 1.1107$。

对于端点不同的匀速 OT-CFM 直线插值，其 $\dot{\mathbf{z}}_\tau \equiv \mathbf{z}_1 - \mathbf{z}_0$ 且 $\ddot{\mathbf{z}}_\tau \equiv \mathbf{0}$，令 $\rho_{\mathrm{len}}=1$、$S_{\mathrm{curv}}=0$，一切高阶截断误差归零，单步 Euler 即可精确到站。

为何真实模型仍可能需要多步积分？式 (8-5) 给定一对端点，网络却只能看到当前位置、时间与条件。平方损失下，最优速度为 $\mathbb{E}[\mathbf{z}_1-\mathbf{z}_0\mid\mathbf{z}_\tau,\tau,\mathbf{c}]$。若多条线在这里相交，它会按条件分布对速度求平均。沿这个速度场走，方向可能随位置而变，一步 Euler 就未必能抵达目标。第 14 章 §14.4 再讨论如何用 MeanFlow 减少步数。

实验 `E08-03` 在四维潜向量上验证了上述阶数律：OT-CFM 曲率为 $0.0$、1 步 Euler 误差为 $0.0$；弯曲 VP 轨迹在 4 步 Euler 下误差达 $0.2895$，换 4 步中点法降至 $0.0204$，步数增 $4\times$ 到 16 步中点法再压 $14.6\times \approx 4^2$ 至 $0.0014$（二维几何见后文图 41(a)）。

#### 3. Dual-CFG 双条件分解、时长条件、掩码 ODE 修复与 REPA 加速

当音效或音乐生成同时受控于两组异质条件 $(\mathbf{c}_1, \mathbf{c}_2)$——例如视频画面 $\mathbf{c}_v$ 与文本提示 $\mathbf{c}_t$，或歌词 $\mathbf{c}_{\mathrm{lyr}}$ 与风格标签 $\mathbf{c}_{\mathrm{sty}}$——单一引导尺度 $w_{\mathrm{cfg}}$ 往往导致强语义模态压制弱控制模态。**双无分类器引导（Dual-CFG）**在整张 DiT 输出速度场之后，将条件差分拆为两步链式递推：

$$\tilde{\mathbf{v}}_\theta(\mathbf{z}_\tau, \tau; \mathbf{c}_1, \mathbf{c}_2) = \mathbf{v}_\theta(\varnothing, \varnothing) + w_1\bigl(\mathbf{v}_\theta(\mathbf{c}_1, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_2\bigl(\mathbf{v}_\theta(\mathbf{c}_1, \mathbf{c}_2) - \mathbf{v}_\theta(\mathbf{c}_1, \varnothing)\bigr) \tag{8-7}$$

**贝叶斯链式不重复计数与排序法则**：为何式 (8-7) 写为顺序条件差分 $\mathbf{v}_\theta(\mathbf{c}_1,\mathbf{c}_2)-\mathbf{v}_\theta(\mathbf{c}_1,\varnothing)$，而非对称相加 $\mathbf{v}_\theta(\varnothing,\mathbf{c}_2)-\mathbf{v}_\theta(\varnothing,\varnothing)$？

由贝叶斯链式法则 $\nabla\log p(\mathbf{c}_1,\mathbf{c}_2\mid\mathbf{z})=\nabla\log p(\mathbf{c}_1\mid\mathbf{z})+\nabla\log p(\mathbf{c}_2\mid\mathbf{z},\mathbf{c}_1)$ 可知，第二项仅提取已知 $\mathbf{c}_1$ 后 $\mathbf{c}_2$ 的增量信息，防止相关模态共享语义重复计数；因该分解不交换，须将时序锚点更严的模态（如视频帧或歌词）排作首位 $\mathbf{c}_1$。

**退化极限与计算开销**：令 $w_1 = w_2 = w_{\mathrm{cfg}}$，式 (8-7) 中两项中间条件速度精确抵消，退化为标准单条件 CFG；令 $w_1=w_2=1$ 恢复无引导速度 $\mathbf{v}_\theta(\mathbf{c}_1,\mathbf{c}_2)$；令 $w_1=w_2=0$ 退化为无条件先验。代价方面，Dual-CFG 每步需评估 $3$ 次网络前向（标准 CFG 为 $2$ 次，推理开销增至 $1.5\times$）。

**范数球越界几何与帕累托削波悬崖**：记 $\mathbf{v}_0=\mathbf{v}_\theta(\varnothing,\varnothing)$ 与增量 $\Delta\mathbf{v}_1,\Delta\mathbf{v}_2$，合成速度模长平方 $\|\tilde{\mathbf{v}}\|_2^2 = \|\mathbf{v}_0 + w_1\Delta\mathbf{v}_1 + w_2\Delta\mathbf{v}_2\|_2^2 \le R_{\mathrm{VAE}}^2$ 含交叉项 $2w_1w_2\langle\Delta\mathbf{v}_1,\Delta\mathbf{v}_2\rangle$。

按三角不等式更有 $\|\tilde{\mathbf{v}}\|_2 \le \|\mathbf{v}_0\|_2 + w_1\|\Delta\mathbf{v}_1\|_2 + w_2\|\Delta\mathbf{v}_2\|_2$。正相关增量斜切 $(w_v,w_t)$ 平面并形成图 40(a) 的对角削波线 $w_v+w_t>9$；实验 `E08-05` 中，$w_2$ 从 $1.0$ 增至 $10.0$ 时，截断失真由 $0.0$ 飙升至 $6.379$。

![图40 Dual-CFG 双条件权重帕累托等高面与同参数三步速度矢量几何分解](../figures/fig40_ch08_dual_cfg_pareto.png)

读**图 40** 时，按以下三步看清 Dual-CFG 为何能突破单标量 CFG 的对角线束缚：

1. **左图 (a) 找准等高面最优点与削波红线**：横轴为视频/旋律权重 $w_v$，纵轴为文本/歌词权重 $w_t$，颜色越深代表综合感知效用越高。黄色虚线 $w_v = w_t$ 是单标量 CFG 的活动轨道，最高只能走到菱形 **`(3.6, 3.6)`**；若继续沿对角线加码，就会撞穿右上方的红色虚点线 **`w_v + w_t > 9` 削波警戒线**。放开两轴独立调节后，红色五角星 **`(w_v = 4.4, w_t = 2.7)`** 精准落入最深蓝的核心甜点区。
2. **右图 (b) 用同参数矢量几何印证左图**：从原点无条件速度 $\mathbf{v}(0,0)$ 出发，紫色单 CFG 箭头 **`(w = 3.6)`** 绑定两模态同比例拉伸；绿色 Dual-CFG 箭头采用与左图完全一致的 **`(w_v = 4.4, w_t = 2.7)`**，在不推高音色过饱和的前提下独立放大了横轴的视觉节拍牵引力。
3. **工程调参守则**：在视频配音或人声伴奏场景中，守住 $w_v + w_t \le 9$ 的动态余量上限，并优先给需要精确卡点的时序模态分配略高权重。

**Stable Audio**（`arXiv:2402.04825`）采用**时长条件嵌入（Timing Conditioning）**。模型为窗口起点 `seconds_start` 与整段时长 `seconds_total` 学习时间嵌入，将其与文本特征拼接后送入扩散 U-Net 的交叉注意力层。实验 `E08-04` 用傅里叶特征演示位置差异。同样长 $10\ \mathrm{s}$ 的窗口置于前奏 `(0, 180)` 与尾奏 `(170, 180)` 时，条件向量的余弦相似度为 $0.3009$。该数值只反映编码的差别，未测量音乐是否自然收束。

若需对已生成音频的局部区间执行**音频修复（Inpainting）或 DAW 重绘（Repainting）**，记已知完整潜序列为 $\mathbf{z}_{\mathrm{known}} \in \mathbb{R}^{T\times D}$，二值生成掩码为 $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^{T}$（`1` 表示待重绘区，`0` 表示保留上下文）。

为什么保留区不能直接填干净的 $\mathbf{z}_{\mathrm{known}}$？因为在流时间 $\tau = 0.2$ 时，重绘区还浸泡在 80% 噪声里，若相邻上下文突然放进 100% 干净信号，巨大的信噪比断层会干扰 DiT 自注意力；因此必须将保留区钳位在同水位噪声的 OT-CFM 直线桥上：

$$\mathbf{z}_\tau^{\mathrm{clamp}} = \mathbf{m}_{\mathrm{bin}} \odot \mathbf{z}_\tau + (\mathbf{1} - \mathbf{m}_{\mathrm{bin}}) \odot \bigl((1-\tau)\mathbf{z}_0 + \tau \mathbf{z}_{\mathrm{known}}\bigr) \tag{8-8}$$

当 $\tau=1$ 时，式 (8-8) 保证保留区精确回到 $\mathbf{z}_{\mathrm{known}}$。隐藏区质量还取决于速度场。实验 `E08-06` 单独检验钳位，再只用可见边界构造速度场，区分积分误差和修复误差。

**表征对齐损失（REPA，Yu 等，`arXiv:2410.06940`）**原用于图像生成，将去噪网络中的带噪输入表征投影后与视觉教师的干净图像表征对齐。下面把这一思路用于音频算例。用轻量投影 $h_\phi$ 把 DiT 中间第 $l$ 层隐状态 $\mathbf{h}_{t}^{(l)}$ 对齐到冻结的自监督音频教师特征 $\mathbf{y}_t^*$（如 MERT 或 ATST-Frame）。

$$\mathcal{L}_{\mathrm{REPA}} = -\frac{1}{T}\sum_{t=1}^{T} \frac{\big\langle h_\phi(\mathbf{h}_t^{(l)}),\; \mathbf{y}_t^* \big\rangle}{\big\|h_\phi(\mathbf{h}_t^{(l)})\big\|_2\,\big\|\mathbf{y}_t^*\big\|_2}, \qquad \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CFM}} + \lambda_{\mathrm{REPA}}\,\mathcal{L}_{\mathrm{REPA}} \tag{8-9}$$

实验 `E08-07` 对投影矩阵的一个元素验证式 (8-9) 的梯度。60 步后平均余弦由 $0.0420$ 净升至 $0.5843$，其中 16 步出现回落。

![图41 二维向量场 OT-CFM 直线流对比弯曲扩散截断漂移及 REPA 中间层表征对齐收敛加速效应](../figures/fig41_ch08_otcfm_vs_curved_dit.png)

读**图 41** 时，把前文推完的 OT-CFM 直线流与 REPA 加速两项核心机制合在一处对照：

1. **左图 (a) 看推理提速（OT-CFM 消除少步漂移）**：从左下角高斯先验 $\mathbf{x}_0 = (-2, -1.5)$ 走向右上角目标潜态 $\mathbf{x}_1 = (2, 1.5)$，绿色 **OT-CFM 直线流**沿恒定速度向量走 4 步一阶 Euler 即严丝合缝命中星标；反观深蓝虚线的弯曲扩散轨迹，仅走 4 步 Euler 就会沿切线外飘至 $z_2 \approx 2.5$（红叉虚线），严重偏离目标流形。
2. **右图 (b) 看训练提速（REPA 示意性加速）**：图 (b) 是**教学示意曲线（本书参数化假设，非实测）**——两条指数衰减曲线由绘图脚本按本书选定参数手写设定，轴线原文也标注“示意收敛曲线”。按该示意设定，达到目标质量阈值 `CLAP-FAD = 2.5` 时，纯流匹配 DiT（红虚线）约需 **`288k`** 步，挂接冻结 MERT/ATST 教师的 **DiT + REPA（绿实线）**约需 **`60k`** 步，对应 **`4.8×`** 的示意性提速，并最终收敛到更低的分布距离（左下越优）。这些步数与倍率只说明 REPA 加速的相对趋势，**不代表任何真实训练实测**。
3. **双轮协同结论**：OT-CFM 负责把**推理采样步数**砍下来，REPA 负责把**预训练优化步数**砍下来，二者共同构成当代 1D 音频 DiT 的黄金训练与推理配方。

<a name="sec-8-1-4"></a>

### 8.1.4 音效生成演进三代谱系（AudioGen 至 ThinkSound）

为避免陷入十几款模型的参数泥潭，我们把 2022～2026 年的文本到音效（T2A）系统按**三代范式跃迁**分组收束（完整多维跑分与 `L06/L17/L19` 许可细则归口第 15 章 §15.5 与 [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：

> **本章开源许可代码速查提示（`L06 / L10 / L13 / L17 / L18 / L19 / L20`）**：`L06` 表示仅限非商业研究权重（如 CC-BY-NC-4.0）；`L10/L13/L17/L18` 表示带年营收上限、地域禁区或自定义商业条款的开源权重（如 `LTX-2 < USD 10M ARR`、`Stable Audio < USD 1M ARR`、`HunyuanVideo-Foley` 禁欧盟/英国/韩国）；`L19` 表示广播/野生音效语料引发的非商业许可污染；`L20` 表示同门模型变体之间的分层授权差异。完整四层核验表见[第 1 章 §1.4.5 四层开源许可速查卡](01_problem-definition.md#sec-1-4-5)。

**第一代：离散编解码器（自回归 → 掩码并行）**

| 代表模型 | 核心表示与生成主干 | 关键突破与局限 |
|---|---|---|
| **AudioGen**（`2209.15352`） | 离散声学码本 + T5 自回归 Transformer | 开创开放词汇环境音生成，但串行解码慢（NC 权重） |
| **MAGNeT**（`2401.04577`） | EnCodec 码本 + 单阶段非自回归掩码预测 | 并行解码跨度，衔接 AR 与流匹配的过渡桥梁 |

**第二代：梅尔谱潜扩散（2D U-Net → 指令文本与偏好对齐）**

| 代表模型 | 核心表示与生成主干 | 关键突破与局限 |
|---|---|---|
| **AudioLDM 1/2**（`2301.12503`/`2308.05734`） | 梅尔谱 VAE + 2D U-Net（v2 引入统一声学语言桥） | 借 CLAP 实现无文本预训练；v2 统一语音、音效与音乐 |
| **Make-An-Audio 1/2**（`2301.12661`/`2305.18474`） | 梅尔 VAE → 1D 时序结构 + LLM 时序解析 | 缓解多事件漏生成与顺序颠倒 |
| **Tango 1/2**（`2304.13731`/`2404.09956`） | 梅尔 VAE + FLAN-T5 条件 LDM + Diffusion-DPO | 初代在 AudioCaps 多数指标上优于所比 AudioLDM，v2 用偏好对训练事件覆盖与顺序 |

**第三代：连续 VAE + 1D DiT 流匹配与思维链规划（2024～2026 主流）**

| 代表模型 | 核心表示与生成主干 | 关键突破与商用定位 |
|---|---|---|
| **AudioBox**（`2312.15821`） | 连续音频潜空间 + OT-CFM + 掩码填充 | 统一语音与音效编辑，解耦内容与声学风格 |
| **Stable Audio Open / Small**（`2407.14358`/`2505.08175`） | 44.1 kHz 立体声 21.5 Hz VAE + DiT（Small 341M） | 支持 47 s 立体声；Small 端侧 Arm CPU `<8 s` 出声（`L17` `<$1M ARR`） |
| **GenAu / EzAudio**（`2406.19388`/`2409.10819`） | GenAu 用一维 VAE 编码梅尔谱，EzAudio 用波形 VAE 与 DiT | GenAu 用 AutoCap 重写字幕，EzAudio 以 AdaLN-SOLA 和长跳连改进训练效率 |
| **TangoFlux / AudioX / ThinkSound**（`2412.21037`/`2503.10522`/`2506.21448`） | 连续 VAE + OT-CFM DiT + 偏好优化 / 万物融合 / 思维链 | 兼顾极速出声、多模态条件与声学剧本规划（留意 `L19` NC 权重） |

此外，2026 年出现了把音频理解主干直接扩展为多场景生成器的融合探索：代表包括 **Audio-Omni**（`arXiv:2604.10708`）与 **MiDashengLM-Gen**（`arXiv:2608.11804`，Apache-2.0），后者由大语言模型驱动逐 token 自回归条件流匹配生成混合声景，与第 17 章连续自回归路线呼应。

> **跨章分工提示**：Tango 2（Diffusion-DPO）与 TangoFlux（CRPO）的偏好优化推导归口 **第 12 章** 与 **附录 C §23.1**；少步一致性与 MeanFlow 蒸馏归口 **第 14 章 §14.4**；`L06 / L17 / L19` 等四层许可核验见 **第 15 章 §15.5** 与 [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。

<a name="sec-8-1-5"></a>

### 8.1.5 失效边界

> **本节失效边界**：基于全局文本条件与连续 VAE 的单段 DiT 音效生成器在面对**超过 3 个精确重叠事件的复合指令**（例如“先响两次金属敲击，中间夹杂逐渐靠近的警笛，第 4 秒玻璃碎裂”）时，仍会出现事件漏检、计数偏差或前后颠倒；此外，常规单 CFG 若把引导权重推高至 $w_{\mathrm{cfg}} > 7$，或 Dual-CFG 中联合权重预算 $w_1 + w_2$ 越过安全上限（例如图 40 效用平面中的 $w_1 + w_2 \le 9$），VAE 潜空间幅值越界都会引发明显金属啸叫与高频削波伪影，必须结合 ThinkSound 式显式时序剧本拆解或时间戳条件加以约束。

---

<a name="sec-8-2"></a>

## 8.2 音乐理解、全曲生成与符号对齐（MusicGen、YuE2、ACE-Step 1.5 与 DiffRhythm 2）

如果说 10 秒音效考验的是局部瞬态与声学织体，那么一首 3～5 分钟的完整歌曲则把建模难度推向了全新维度：系统必须在数百秒跨度内同时维持**调性与和声进行一致、主歌—副歌—桥段宏观曲式重复、歌词吐字清晰可懂、以及人声旋律与多件伴奏乐器的微秒级节奏咬合**。

<a name="sec-8-2-1"></a>

### 8.2.1 长时音乐结构的数学挑战：节拍漂移、双轨耦合与帧率预算

#### 1. 物理与信息论直觉

用纯自回归模型一口气写完四分钟歌曲，就像让一位没有节拍器也没有总谱的乐手闭眼即兴演奏 96 个小节：哪怕每个小节的拍速只偏快 $2.5\ \mathrm{ms}$ 并带有一点随机抖动，误差也会像醉汉游走一样逐小节叠加，到了第三分钟就会严重抢拍、跑调甚至遗忘开头主歌的动机。更棘手的是，如果按 50 Hz × 4 码本展开四分钟音乐，自回归上下文长度会膨胀到近五万 token，二次自注意力与显存消耗瞬间见顶。

#### 2. 极小手算例与长度/漂移定量推导

设一首标准四分钟（$D = 240\ \mathrm{s}$）、拍速 $120\ \mathrm{BPM}$ 的 $4/4$ 拍歌曲，每小节 $4$ 拍，单小节时长 $T_{\mathrm{bar}} = 4 \times (60/120) = 2.0\ \mathrm{s}$，全曲共 $N_{\mathrm{bars}} = 120$ 小节（实验 `E08-08` 取 96 小节 $= 192\ \mathrm{s}$ 主体结构分析）。先对比四代音乐表征在 $D = 240\ \mathrm{s}$ 下的序列规模：

$$L_{\mathrm{seq}} = D \cdot f_r \cdot Q_{\mathrm{eff}} \tag{8-10}$$

代入四套主流音乐编解码帧率手算：

- **MusicGen（$50\ \mathrm{Hz} \times 4$ 码本）**：$240 \times 50 \times 4 = 48{,}000$ 个码元（采用第 6 章延迟模式可将主干步数压至 $12{,}003$ 步）；
- **Stable Audio 2（$21.5\ \mathrm{Hz}$ 连续立体声 VAE）**：$240 \times 21.5 = 5{,}160$ 帧；
- **HeartCodec（$12.5\ \mathrm{Hz}$ 低帧率高保真音乐编解码器）**：$240 \times 12.5 = 3{,}000$ 帧；
- **DiffRhythm 2（$5\ \mathrm{Hz}$ 超压缩音乐 VAE）**：$240 \times 5 = 1{,}200$ 帧，相较 MusicGen 码元总数缩减 $40\times$。

再严格推导开环自回归与全局网格流匹配 DiT 在第 $b$ 小节的累积节拍相位误差。假设开环自回归每生成一小节引入独立同分布的微小定时误差 $\delta_k \sim (\mu_{\mathrm{bias}}, \sigma_{\mathrm{jit}}^2)$，则第 $b$ 小节的累积漂移为 $E_b = \sum_{k=1}^{b} \delta_k$。展开其均方误差：

$$\begin{aligned}
\mathbb{E}\!\left[E_b^2\right]
&= \bigl(\mathbb{E}[E_b]\bigr)^2 + \operatorname{Var}(E_b) \\
&= \left(\sum_{k=1}^{b}\mu_{\mathrm{bias}}\right)^2 + \sum_{k=1}^{b}\operatorname{Var}(\delta_k) \\
&= b^2\,\mu_{\mathrm{bias}}^2 + b\,\sigma_{\mathrm{jit}}^2
\end{aligned} \tag{8-11}$$

因此开环自回归的均方根（RMS）节拍漂移随小节数按 $\sqrt{b^2 \mu_{\mathrm{bias}}^2 + b \sigma_{\mathrm{jit}}^2}$ 无界发散；若存在系统性微弱拍速偏置 $\mu_{\mathrm{bias}} \ne 0$，误差更呈线性 $O(b)$ 增长。反观**混合语言模型结构规划器 + 全局时间网格流匹配 DiT**（如 ACE-Step 1.5、DiffRhythm 2、LeVo 2）：全曲宏观乐段边界与节拍蓝图预先定锚，每小节只在自身全局时间坐标附近波动，故 RMS 漂移被钉死在平稳常数 $\sigma_{\mathrm{hyb}} = O(1)$。

**退化极限与实验验证**：当 $\mu_{\mathrm{bias}} = 0$ 时，式 (8-11) 退化为纯布朗扩散 $\sqrt{b}\,\sigma_{\mathrm{jit}}$。在实验 `E08-08` 中，取 $\mu_{\mathrm{bias}} = 2.5\ \mathrm{ms}$、$\sigma_{\mathrm{jit}} = 14.0\ \mathrm{ms}$、$\sigma_{\mathrm{hyb}} = 12.0\ \mathrm{ms}$，到第 96 小节时，式 (8-11) 理论漂移高达 $\sqrt{(96\times 2.5)^2 + 96\times 14^2} = 276.43\ \mathrm{ms}$。

蒙特卡洛 64 次仿真实测同样验证了这一发散趋势：开环自回归在第 96 小节实测漂移达 $262.61\ \mathrm{ms}$（已超半拍），引入 8 小节周期段落锚点可压至 $24.78\ \mathrm{ms}$，而混合规划 + 全局流匹配 DiT 全程稳定在 **$12.33\ \mathrm{ms}$**（缩小超 $21\times$）。

![图42 四分钟全曲调性节拍结构一致性演进与结构化全曲副歌再现自相似矩阵（机理仿真）](../figures/fig42_ch08_music_longform_drift.png)

读**图 42**（机理仿真，不对应单一商业/开源模型实测曲线）时，通过左右两栏把“不漂移”和“记得住副歌”这两个长曲核心判据一次看懂：

1. **左图 (a) 的三条曲线均由公式设定。** 在 0～240 秒内每隔 2 秒取一点，共 121 点。八小节时序锚点的蓝虚线介于 0.687～0.910，全局规划与块流匹配的绿实线介于 0.864～0.943。局部自回归的红点线在第 240 秒降到 0.084。这些数表示调性与节拍一致性的代理分，越高越稳。式 8-11 的毫秒漂移另见 E08-08。
2. **右图 (b) 展示全曲自相似矩阵。** 横纵轴都按六个乐段排列，每段有四个小节。两段副歌 C1、C2 共用同一个特征向量原型。给每个小节加入独立噪声并归一化，再计算小节间的余弦相似度。因此除主对角线外，矩阵中还会出现一对互为转置的深蓝色块 (C1, C2) 和 (C2, C1)。
3. **怎样检验规划层的作用？** 这里的重复结构来自预设原型。若要判断某个生成器能否召回副歌，可以固定提示词、时长和采样条件，分别启用和关闭规划层。对两组输出计算相同的矩阵，并盲听副歌的旋律与和声。

<a name="sec-8-2-2"></a>

### 8.2.2 第一代器乐模型与全曲人声+伴奏架构大收敛

音乐生成在 2023～2026 年间完成了从“纯器乐短片段”到“全曲人声+伴奏双轨协同”的代际跨越。

#### 第一代奠基：器乐与可控条件（2023～2024）

- **MusicLM**（Google, `arXiv:2301.11325`）：沿袭 AudioLM 三级层次自回归框架，借助 **MuLan** 音乐-文本联合嵌入桥接 w2v-BERT 语义 token 与 24 kHz SoundStream 声学 token，开启了文本生成长程器乐的先河。
- **MusicGen 与 MAGNeT**（Meta, `arXiv:2306.05284` / `arXiv:2401.04577`）：MusicGen 用单阶段 Transformer 建模 32 kHz、4 码本 EnCodec 序列并提出**码本延迟模式**（详见第 6 章 §6.1）与色度图旋律引导；同门 **MAGNeT** 改用单阶段非自回归掩码预测，成为迈向并行扩散/流匹配的过渡桥梁。
- **JASCO**（Meta, `arXiv:2406.10970`）与 **Stable Audio 2**（Stability AI, `arXiv:2404.10301`）：JASCO 在连续 EnCodec 潜空间用 CFM 联合注入和弦、旋律与鼓点轨道；Stable Audio 2 在 $21.5\ \mathrm{Hz}$ 的 VAE 潜序列上用带时长条件的 DiT 生成立体声音乐，最长 4 分 45 秒。

#### 第二代全曲浪潮：一个解剖锚点看懂混合 LM–DiT（2025～2026）

下面以 **ACE-Step 1.5** 为例，考察**混合 LM–DiT** 如何分配规划与合成任务。假设要生成一首带歌词的 4 分钟歌曲，可以按四步理解模型的处理过程。

```text
[歌词文本 + 风格/乐器提示]
  -> ① 规划 LM 生成速度、调性、时长和曲式等元数据，再生成音频码
  -> ② 以 5 Hz 离散码提供结构条件，结合音乐描述、音色和歌词特征
  -> ③ DiT 把 25 Hz 的潜序列分块，以 12.5 Hz 处理。局部重绘时用掩码指定区域
  -> ④ VAE 将生成的潜序列解码为 48 kHz 立体声。提取单独音轨是另一项任务
```

看懂这条四步主线后，再横向扫览 2025～2026 年主流全曲系统的差异化分支；全量同口径指标、SongBench、GPU 复现配方与许可细项详见 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) `Matrix 7` 子表 B、[`HB-02`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) §4.5/§5.3 及 [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)：

| 旗舰全曲模型 | 年份与 arXiv | 核心架构与帧率 | 核心规划标签 | 速度、许可与定位 |
|---|---|---|---|---|
| **YuE1 $\to$ YuE2** | `2503.08638` / `2609.33757` | v2 单主干 AR–NAR 混合专家 MoT | 显式符号总谱规划 | 开源质量领先（PER `0.0979`）；权重 NC |
| **ACE-Step 1.5** | `2506.00045` / `2602.00744` | 规划 LM + 约 2B DiT，滑窗与全局注意力交替 | 曲式 CoT + DAW 重绘 | MIT 代码。论文报告 A100 每首 `<2 s`，本地设备耗时需另测 |
| **DiffRhythm 2** | `2503.01183` / `2510.22950` | **5 Hz** 超压缩 VAE + 块流匹配 | 免手工 LRC 对齐 | RTX 4090 耗时 25.6 秒（`RTF 0.213`） |
| **StepAudio 3 Music** | `2609.16034` | 离散/连续混合长曲主干 | **ABC 乐谱思维链** | 先推演调性拍号总谱再渲染音频 |
| **SongGen** | `2502.13128` | 单阶段自回归 Transformer | 混音/双轨统一可控 | **Apache-2.0** 轻量可控商用基线 |
| **LeVo 2** | `2506.07520` / `2606.30642` | LeLM 规划 + 分轨 LM + 扩散解码 | 渐进多偏好 DPO | 流行编曲完成度高（PQ `8.40`，NC） |
| **SongBloom / Inspire** | `2506.07634` / `2503.00084` | 交错 AR 草图 + 块扩散 / 超分流 | 消除两阶段硬拼接 | 留意 SongBloom `L20` 改挂 MIT-NC |
| **HeartMuLa** | `2601.10547` | **12.5 Hz** HeartCodec + 7B LLM | 抗伴奏音乐 ASR 监督 | 核心 Apache-2.0（核查子权重） |

在统一美学与结构定量评测方面，2025～2026 年主流榜单普遍采用 **Meta Audiobox-Aesthetics**（`arXiv:2502.05139`）输出的四维 1～10 分（内容享受度 CE、内容实用度 CU、制作复杂度 PC、制作质量 PQ），并联合 `SongEval`（1～5 分）与歌词音素错率 `PER` 组合审计。

在 `WildSongBench` 上，开源 **YuE2（Bo8 符号规划）**以 SongBench `6.9632`、PQ `8.2714` 与 PER `0.0979` 正面追平闭源 **Suno v5**（`6.8721` / PQ `8.1698` / PER `0.0810`）；MIT 开源 **ACE-Step 1.5** 亦取得 PQ `8.35` 与 SongEval 连贯度 `4.72`。

> **闭源商业平台定位（Suno、Udio 与 Google Lyria 2 / Lyria RealTime）**：Suno v5 与 Udio 未发表同行评审架构论文，但公开工程迹象表明二者与上述混合 LM–DiT 开源旗舰高度同构。商业音乐 API 中还须重点关注 **Google DeepMind `Lyria 2` 与 `Lyria RealTime`**：`Lyria 2` 面向企业级 48 kHz 多分钟可控文本配乐（支持 BPM、调性与编配细粒度控制），而 `Lyria RealTime` 提供因果流式交互器乐接口（16-bit PCM，按实时提示权重动态转向），二者均内嵌 **SynthID** 神经水印（版权溯源与水印机理归口 **第 16 章**）。

<a name="sec-8-2-3"></a>

### 8.2.3 [★★ 进阶选读] 音乐理解、符号乐谱对齐与混音母带后处理

与通用环境音不同，**音乐理解**不仅要求听出“这是钢琴和吉他”，还必须辨认和弦进行、转调、复调对位、段落结构变更与演唱情感。

#### 1. 专用音乐表征与 Music-Flamingo

通用语音编码器（Whisper）针对单声道人声与音素设计，对复调和声与绝对音高并不敏感。音乐理解大模型因此依赖专用音乐自监督前端：
- **MERT**（`arXiv:2306.00107`）：采用**双教师掩码预测**——一个 RVQ 声学教师捕获音色与织体，另一个**恒定 Q 变换（CQT）**音乐教师专门蒸馏对数频率轴上的半音音高与和声关系（亦被 ACE-Step 选作 REPA 教师）。
- **MuQ**（`arXiv:2501.01108`）：通过梅尔残差向量量化（Mel-RVQ）自监督学习音乐表征，配对对比模型 **MuQ-MuLan** 实现音乐-文本精准对齐。

在此基础上，音乐理解模型从伪标注字幕起步，逐步补齐局部乐段时间戳定位，并收敛至带思维链与强化学习的乐理推理旗舰（完整模型谱系见 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)）。

<details>
<summary>📚 扩展阅读：音乐理解模型早期演进谱系（LP-MusicCaps 至 Music-Flamingo）</summary>

在此基础上，音乐理解模型经历了清晰的三步演进：早期由伪标注自举语料 **LP-MusicCaps**（`arXiv:2307.16372`）与问答模型 **MU-LLaMA**（`arXiv:2308.11276`）起步，中期经由带时间戳乐段描述 **FUTGA**（`arXiv:2407.20445`）打通局部结构定位，最终在 2025 年末演进为深度乐理推理旗舰 **Music-Flamingo**（NVIDIA & UMD, `arXiv:2511.10289`）。

</details>

Music-Flamingo 在 Audio Flamingo 3 统一主干上引入旋转时间编码（Rotary Time Embeddings），先借助 `MF-Skills`（和声、曲式、音色、歌词与文化语境）及 `MF-Think` 乐理思维链冷启动，再通过 GRPO 强化学习后训练（算法推导见第 13 章），在十余项音乐推理基准上实现显著跃升。

#### 2. 符号乐谱（ABC/MIDI）与原始音频 MLLM 的感知鸿沟

将 **ChatMusician**（`arXiv:2402.16153`，在纯文本 LLaMA-2 上以 **ABC 记谱法**做符号音乐理解与作曲）与 **Music-Flamingo** 等音频 MLLM 并列对照，能看清音乐智能的一道根本断层：

| 对比维度 | 符号音乐语言模型（ABC / MIDI，如 ChatMusician） | 原始音频音乐 MLLM（如 Music-Flamingo） |
|---|---|---|
| **音高、音程与乐理运算** | 离散符号精确无损（大三度 $= 4$ 半音，误差 $0\ \mathrm{cent}$），擅长对位与转调 | 依赖频谱/CQT 隐式推断，易在密集复调或失真吉他中误判和弦转位 |
| **时间与节拍颗粒度** | 显式小节线与时值分数，天然具备无限拍位精度 | 受制于低帧率池化（$12.5\ \mathrm{Hz} = 80\ \mathrm{ms}$），高速音符发生**帧碰撞坍缩** |
| **音色、微律动与混音美学** | **完全盲视**：无法感知人声气声、混响空间、压限律动与真实演奏表现力 | **核心强项**：直接听懂音色质感、唱腔情绪、声场宽窄与母带风格 |

用实验 `E08-09` 的极小手算即可直观量化音频前端的时间坍缩陷阱：一首 $160\ \mathrm{BPM}$ 的快节奏乐曲中，十六分音符起始间隔（IOI）为 $60{,}000/(160\times 4) = 93.75\ \mathrm{ms}$，而三十二分音符装饰音或高速琶音的间隔仅 $46.875\ \mathrm{ms}$。

在 `E08-09` 中，让首音落在帧边界，把各起音时刻除以 $80$ 毫秒的帧移并向下取整。八个起音的帧号为 `0、0、1、1、2、2、3、4`，碰撞率为 $1-5/8=37.5\%$。仅凭帧号无法还原同一帧内的先后顺序，学习得到的特征向量仍有可能保留更细的时间信息。可以对照 JASCO、ACE-Step 1.5 的符号条件与 **MusTBench**（`arXiv:2605.29300`）的细粒度时间任务。

#### 3. 生成后的混音、动态余量与分轨后处理

端到端生成模型输出的立体声母带往往并非直接可用于商业发行的终点。工程落地通常在生成主干之后接入三项后处理工序：

1. **分轨（Stem）独立平衡与 DAW 重绘**：利用 YuE/ACE-Step 1.5 的原生双轨或多轨能力，或用 §8.4 的 SAM Audio 剥离人声、鼓组、贝斯与和声，分别施加均衡器（EQ，按频段精调增益）削弱 $200\sim 500\ \mathrm{Hz}$ 中低频浑浊掩蔽（人声与乐器能量挤在同一频带发闷），并对瑕疵乐句执行式 (8-8) 的掩码 ODE 局部重绘。
2. **响度归一化与峰值动态余量（Headroom）**：流媒体母带通常按人耳感知响度标准（约 $-14\ \mathrm{LUFS}$）与真峰值防削波上限（$-1.0\ \mathrm{dBTP}$，防止数模转换插值削顶）控幅；模型若在扩散阶段因过高 CFG 导致波形削顶，后处理压限器也无法恢复被切平的瞬态细节。
3. **立体声相位相干检查**：44.1/48 kHz 立体声 VAE 在极低频（$< 120\ \mathrm{Hz}$）若生成左右声道反相分量，在手机单声道外放时会正负抵消导致低音突然消失，工程中常把超低频归中为单声道（Mono Bass）。

<a name="sec-8-2-4"></a>

### 8.2.4 失效边界

> **本节失效边界**。式 (8-11) 中，缺少周期锚点时，持续同向的时间误差可以逐步累积。再把起音算例的速度降到 $100$ BPM。三十二分音符间隔变为 $75$ 毫秒，每秒仍超过 $12.5$ 个音符，但八个起音占七个帧槽，碰撞率降至 $12.5\%$。碰撞比例取决于起音间隔及其与帧网格的对齐方式。

---

<a name="sec-8-3"></a>

## 8.3 视频配音（V2A Foley）与原生音视频联合生成（MMAudio、Veo 3、LTX-2 与 Ovi）

给无声视频配音（Video-to-Audio, V2A）与“一步同时生成同步画面与声音”的**原生音视频联合生成（Joint Audio-Video Generation, JAVG）**，是 2025～2026 年多模态生成领域重要的架构演进方向。两类任务共同面对一道比语义匹配苛刻得多的硬门槛：**毫秒级跨模态物理同步**。

<a name="sec-8-3-1"></a>

### 8.3.1 音画同步的感知物理门槛与 DeSync 互相关推导

#### 1. 心理声学不对称容忍窗口（全书统一 ITU-R BT.1359 符号约定）

人类视觉与听觉神经通路存在天然传导时差，且大脑习惯于物理世界里“光速远快于声速、声音略晚于画面抵达”的日常经验。依据国际电信联盟 **ITU-R BT.1359** 标准，本书与第 19 章（图 78）全书采用**统一符号约定**：定义 $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$，**负值表示声滞后于画，正值表示声超前于画**。观众对音画不同步的容忍窗口呈显著**不对称性**：

$$-125\ \mathrm{ms} \;\le\; \Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \;\le\; +45\ \mathrm{ms} \tag{8-12}$$

物理含义非常直观：声音略晚于画面（$\Delta_{\mathrm{AV}} < 0$）可放宽至 **$-125\ \mathrm{ms}$** 才感觉脱节；一旦声音早于画面（$\Delta_{\mathrm{AV}} > 0$）超过 **$+45\ \mathrm{ms}$**，大脑立刻感到“还没撞上就先出声”的因果倒置穿帮。

> **跨章标准口径统一**：ITU-R BT.1359-1 与 EBU R37 均与[第 19 章 §19.1–§19.2](19_embodied-av-avatars-gui-agents.md#sec-19-1) 及图 43/114/78 严格同号：
>
> | 国际广播同步标准 | 全书统一 ITU-R 符号 $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$ | 等价滞后量 $\tau_{\mathrm{lag}} = t_{\mathrm{audio}} - t_{\mathrm{video}} = -\Delta_{\mathrm{AV}}$ | 典型适用场景 |
> |---|---|---|---|
> | **EBU R37（严格特写口型）** | **$[-60,\; +40]\ \mathrm{ms}$**（同式 `19-4`） | $[-40,\; +60]\ \mathrm{ms}$ | 特写数字人唇形对白、近景硬瞬态拟音 |
> | **ITU-R BT.1359-1（可察觉带）** | **$[-125,\; +45]\ \mathrm{ms}$**（式 `8-12`、图 43/114） | $[-45,\; +125]\ \mathrm{ms}$ | 广播电视与通用视频配音（V2A Foley） |
> | **ITU-R BT.1359-1（可接受上限）** | **$[-185,\; +90]\ \mathrm{ms}$** | $[-90,\; +185]\ \mathrm{ms}$ | 远景环境声与宽容流媒体容错边界 |
>
> 记忆口诀：**负值 = 声滞后（宽容至 `-125 ms`），正值 = 声超前（严控在 `+45 ms`）**。工程验收必须报告带符号偏移，避免用绝对值掩盖“声先于画”的严重早响缺陷。

> **物理直觉与 5 帧 `@ 25 Hz` 互相关手算自检（声速滞后 vs. 声先于画穿帮）**：在室温空气中，声速约为 $c_{\mathrm{sound}} \approx 343\ \mathrm{m/s}$。站在 $10\ \mathrm{m}$ 外观看铁锤敲击时，光线几乎瞬间抵达（约 $33.3\ \mathrm{ns}$），声音则天然滞后 $10 / 343 \approx 29.2\ \mathrm{ms}$ 才传到耳朵。正因大脑长期适应“声略晚于画”，ITU-R BT.1359 才会呈现明显不对称：声滞后（$\Delta_{\mathrm{AV}} < 0$，滞后量 $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}} > 0$）可容忍至 **$-125\ \mathrm{ms}$**，而声超前（$\Delta_{\mathrm{AV}} > 0$，还没撞上就先响）超过 **$+45\ \mathrm{ms}$** 就会触发违和感。
>
> 取一段 $25\ \mathrm{Hz}$（每帧 $40\ \mathrm{ms}$）的 5 帧脉冲序列：光流视觉撞击 $\mathbf{v}_{\mathrm{vis}} = [0, 1, 0, 0, 0]$（第 `1` 帧，$t = 40\ \mathrm{ms}$），生成拟音起音 $\mathbf{a}_{\mathrm{aud}} = [0, 0, 0, 1, 0]$（第 `3` 帧，$t = 120\ \mathrm{ms}$）。逐一滑动计算离散互相关 $C[\Delta k] = \sum_\ell v_{\mathrm{vis}}[\ell]\,a_{\mathrm{aud}}[\ell + \Delta k]$：
>
> | 候选帧移 $\Delta k$ | $-2$（$-80\ \mathrm{ms}$） | $-1$（$-40\ \mathrm{ms}$） | $0$（$0\ \mathrm{ms}$） | $+1$（$+40\ \mathrm{ms}$） | **$+2$（$+80\ \mathrm{ms}$）** |
> |---|---:|---:|---:|---:|---:|
> | 离散互相关 $C[\Delta k]$ | $0$ | $0$ | $0$ | $0$ | **$1$（峰值）** |
>
> 峰值落在 $\Delta k^* = +2$ 帧，即声滞后 $\tau_{\mathrm{lag}} = +80\ \mathrm{ms}$（`|DeSync| = 0.080 s`），换算为本书统一 ITU-R 符号是 **$\Delta_{\mathrm{AV}} = -80\ \mathrm{ms}$**，稳稳落在 `[-125, +45] ms` 安全窗内；若同样 `80 ms` 偏移反向变成**声超前**（$\tau_{\mathrm{lag}} = -80\ \mathrm{ms}$、$\Delta_{\mathrm{AV}} = +80\ \mathrm{ms} > +45\ \mathrm{ms}$），人耳就会立刻听出“锤子未落先响”的早响穿帮。

#### 2. 起始点包络互相关 `DeSync` 估计与亚帧抛物线细化

**先用 6 帧玩具例手算跨模态互相关测延迟**。设采样帧率 $f_r = 100\ \mathrm{Hz}$（每帧 $10\ \mathrm{ms}$）：视频撞击脉冲出现在第 `2` 帧，$\mathbf{v} = [0, 0, 1, 0, 0, 0]$；音频木敲声比画面晚了 $20\ \mathrm{ms}$，出现在第 `4` 帧，$\mathbf{a} = [0, 0, 0, 0, 1, 0]$。

把音频序列向左滑动 $k$ 帧计算内积 $\sum_\ell v[\ell]\,a[\ell + k]$：只有当 $k^* = +2$ 时，$a[2+2] = a[4] = 1$ 才与 $v[2] = 1$ 重合拿到峰值 `1.0`！这说明声音比画面晚了 $20\ \mathrm{ms}$，按全书统一的 ITU-R BT.1359 符号记为 **$\Delta_{\mathrm{AV}} = -20\ \mathrm{ms}$**（落入 `[-125, +45] ms` 安全窗）。

推广到真实连续波形（对应 [`av_sync_sam_audio.py`](../codes/chapters/ch08/core/av_sync_sam_audio.py) 与实验 `E08-10`），先从音频 STFT 对数幅度谱提取半波整流**频谱通量起始点包络（Spectral Flux Onset Envelope）**：

$$a[\ell] = \frac{1}{K}\sum_{k=0}^{K-1} \max\!\Big(0,\; \ln\bigl(1 + 10|X[k,\ell]|\bigr) - \ln\bigl(1 + 10|X[k,\ell-1]|\bigr)\Big) \tag{8-13}$$

设视频运动冲击包络 $v[\ell]$ 与音频起始点包络 $a[\ell]$ 统一采样在帧率 $f_r$（如 $100\ \mathrm{Hz}$）并去均值。在候选整数位移 $k \in [-L_{\max}, +L_{\max}]$ 上计算归一化互相关函数：

$$R[k] = \frac{\sum_{\ell} \tilde{v}[\ell]\,\tilde{a}[\ell + k]}{\|\tilde{\mathbf{v}}\|_2\,\|\tilde{\mathbf{a}}\|_2}, \qquad k^* = \arg\max_{k} R[k] \tag{8-14}$$

式 (8-14) 中正位移 $k > 0$ 表示 $a[\ell + k]$ 对齐 $v[\ell]$（即声音滞后于画面），固定分母 $\|\tilde{\mathbf{v}}\|_2\|\tilde{\mathbf{a}}\|_2$ 在大位移 $|k|$ 处起到压制边界噪声的锥削稳健作用（与 `av_sync_sam_audio.py` 一致），避免无偏 $1/(n-|k|)$ 归一化在重叠缩短时引发方差爆炸。

为突破 $10\ \mathrm{ms}$ 整数帧步阶，在峰值邻域三点 $(-1, R[k^*-1])$、$(0, R[k^*])$、$(+1, R[k^*+1])$ 上拟合二次抛物线 $f(\delta)=a\delta^2+b\delta+c$，解得 $b=(R[k^*+1]-R[k^*-1])/2$ 与 $a=(R[k^*-1]-2R[k^*]+R[k^*+1])/2<0$。令 $f'(\delta^*)=2a\delta^*+b=0$ 导出 $\delta^*=-b/(2a)$，再加负号输出统一 ITU-R BT.1359 偏移 $\hat{\Delta}_{\mathrm{AV}}$：

$$\delta^* = \frac{R[k^* - 1] - R[k^* + 1]}{2\bigl(R[k^* - 1] - 2R[k^*] + R[k^* + 1]\bigr)}, \qquad \hat{\Delta}_{\mathrm{AV}} = -\frac{k^* + \delta^*}{f_r} \times 1000\ \mathrm{ms} \tag{8-15}$$

**手算检验与符号桥接**：代入三点示例 $(0.70, 0.90, 0.80)$ 可立即复算：$\delta^* = (0.70-0.80)/[2(0.70-1.80+0.80)] = +1/6$ 帧，在 $f_r=100\ \mathrm{Hz}$ 下合 $+1.67\ \mathrm{ms}$ 滞后，使 $\hat{\Delta}_{\mathrm{AV}}$ 细化 $-1.67\ \mathrm{ms}$；对称同步时 $R[k^*-1]=R[k^*+1]$ 给出 $\delta^*=0$。

注：配套脚本 `av_sync_sam_audio.py` 与 `MANIFEST.json` 输出声滞后 $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}$，故音频滞后 $120\ \mathrm{ms}$ 在 ITU-R 符号与图 43 记为 **$\Delta_{\mathrm{AV}} = -120\ \mathrm{ms}$**，脚本中打印为 `+120 ms`。

此外，起始点互相关存在两道物理边界：面对 $120\ \mathrm{BPM}$ 等周期鼓点（周期 $T_{\mathrm{beat}}=500\ \mathrm{ms}$），$R[k]$ 每隔 $500\ \mathrm{ms}$ 重复出现高副峰，搜索窗必须满足 $L_{\max} < T_{\mathrm{beat}}/2$ 才能防止错锁一拍混叠；面对雨声等平坦通量环境音时，包络方差趋零导致互相关失效，这正是 MMAudio 与 HunyuanVideo-Foley 转而采用神经同步器 **Synchformer** 的根本动因。

在实验 `E08-10` 的六组真值偏移 $\Delta_{\mathrm{AV}} \in \{+80, +30, 0, -40, -120, -200\}\ \mathrm{ms}$ 上，最大估计误差仅 **$0.0112\ \mathrm{ms}$**，精准把声超前 $+80\ \mathrm{ms}$ 与声滞后 $-200\ \mathrm{ms}$ 判为越界，而把 $+30, 0, -40, -120\ \mathrm{ms}$ 判为合格。

#### 3. 异构帧率缩放 RoPE 与流式音频汇聚 token（Audio Sink Token）

在神经网络内部同步视频与音频面临一个基础几何矛盾：视频潜帧通常运行在 $r_v \in \{8, 24, 25\}\ \mathrm{FPS}$，而音频潜序列运行在 $r_a \in \{21.5, 25, 43.07\}\ \mathrm{Hz}$。

先看一个 3 行具体算术例：设物理时刻 $t = 2.0\ \mathrm{s}$，`24 fps` 视频走到第 **`48`** 帧，`25 Hz` 音频却走到第 **`50`** 帧；若共用相同基频 $\theta_j$，10 秒后就会错开 `10` 格彻底失锁。把音频角频率乘以帧率比 $24 / 25 = 0.96$ 后，音频第 50 帧的旋转角变成 $50 \times 0.96\theta = \mathbf{48\theta}$，与视频第 48 帧严丝合缝锁死。

**MMAudio**（`2412.15322`）与 **Ovi**（`2510.01284`）都使用**缩放 RoPE（Scaled RoPE）**。当两种模态从同一起点按固定帧率计时，同一物理时刻的连续位置坐标经缩放后对应相同的旋转角。

$$\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})} \cdot \frac{r_v}{r_a} \implies \theta_j^{(\mathrm{aud})}\, p_a = \left(\theta_j^{(\mathrm{vid})} \frac{r_v}{r_a}\right)\!(r_a t_{\mathrm{sec}}) = \theta_j^{(\mathrm{vid})}\, p_v \tag{8-16}$$

实验 `E08-11` 对比 $r_v = 25\ \mathrm{Hz}$ 与 $r_a = 43.0664\ \mathrm{Hz}$：在 $t_{\mathrm{sec}} = 1.0\ \mathrm{s}$ 时，未缩放 RoPE 的最大包裹相位误差高达 $3.0705\ \mathrm{rad}$（几乎完全反相），而式 (8-16) 缩放后在 $1.0\ \mathrm{s}$ 与 $3.5\ \mathrm{s}$ 处相位误差均压至机器精度 $10^{-15}\ \mathrm{rad}$。

注意区分跨帧率缩放 RoPE 与**长时旋转外推**。式 (8-16) 仅对齐双模态物理时钟，但若推理长度超出训练窗口 $L_{\mathrm{train}}$，中频旋转对 $\theta_j = b^{-2j/D_{\mathrm{head}}}$ 会落入未见过的相位角并扭曲长程注意力——这解释了为何下文 Kling-Foley 超过 20 s 易出现音画漂移，也呼应 §8.2.1 的四分钟预算：21.5 Hz 需 `5,160` 帧而 5 Hz VAE 仅需 `1,200` 帧，后者可直接留在训练窗内。

若必须超越 $L_{\mathrm{train}}$ 按倍率 $s = L/L_{\mathrm{train}} > 1$ 外推，均匀位置插值 PI（$\theta_j/s$）会模糊高频瞬态分辨率，而 NTK 基底缩放 $b' = b\cdot s^{D_{\mathrm{head}}/(D_{\mathrm{head}}-2)}$ 或 **YaRN** 按频带分治，在拉长低频宏观曲式波长的同时保持高频节拍与撞击时刻锐利清晰。

流式块因果音视频生成还要处理可见历史过短的问题。**OmniForcing**（`2603.11647`）把双向注意力改为块因果注意力时，早期音频 token 只能看到很少的键。作者观察到 Softmax 权重过度集中，训练出现梯度不稳定。

OmniForcing 在全局前缀加入可学习的**音频汇聚 token（Audio Sink Token）**。这些 token 的 RoPE 采用恒等映射，避免引入位置旋转。实验 `E08-11` 另设一个汇聚键值对 $(\mathbf{k}_{\mathrm{sink}}, \mathbf{v}_{\mathrm{sink}})$，固定 $\mathbf{v}_{\mathrm{sink}}=\mathbf{0}$，单独考察分流权重的效果。该槽位吸收 $74.08\%$ 的注意力，噪声输出范数从 $2.0799$ 降至 $0.5390$。

![图43 ITU-R BT.1359 与 EBU R37 非对称音画同步容忍窗及跨模态起音互相关曲线（机理仿真）](../figures/fig43_ch08_av_sync_offset_curve.png)

读**图 43**（机理仿真）时，请按以下三步把国际标准容忍窗、机理偏移分布与互相关检测贯通起来：

1. **左图 (a) 锁定统一 ITU-R BT.1359 符号与双层标准窗（机理仿真）**：顶部横幅标明全书统一约定（**负值 = 声滞后 `[-125 ms]`，正值 = 声超前 `[+45 ms]`**），浅绿与浅蓝阴影带分别标出 `ITU-R BT.1359` 可察觉窗 `[-125, +45] ms` 与更严苛的 `EBU R37` 播出窗 `[-60, +40] ms`。灰蓝实线（主观接受率）向左平缓、向右在 `+45 ms` 处陡降；绿虚线“共享时间步联合音视频生成”仿真窄峰稳稳收束于窗口内，而橙色点划线“无跨模态对齐后配音生成”分布宽散易越界穿帮。
2. **右图 (b) 读取跨模态互相关检测峰值**：绿色实线对应精准同步拟音，互相关峰值精确落在 **`Δ_AV = 0 ms`**；红色虚线对应晚响 $120\ \mathrm{ms}$ 的滞后拟音，峰值整体左移至 **`Δ_AV = -120 ms`**，已紧贴 `-125 ms` 的人耳滞后悬崖边缘。
3. **立刻戴耳机盲听验证**：下方两段配套 WAV 专门加入了 **`2.6 kHz` 高频视觉节拍参考滴答声**，即使不看视频画面也能用耳朵直观听出 `0 ms` 单响与 `-120 ms` 双响的巨大差异。

> **试听对比（共享导出增益 `0.5307`，内置 `2.6 kHz` 视觉节拍参考滴答声；请先调低音量）**：以下两段由 [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) 确定性合成的 $16\ \mathrm{kHz}$ 音轨，在四个视觉撞击节拍 **`[0.40, 1.00, 1.60, 2.20] s`** 均植入了清脆的 **`2.6 kHz` 视觉节拍参考滴答声**，再叠木质拟音敲击声（均通过 `MANIFEST.json` 与 `--check` 校验）：
>
> | 音频文件（2.56 s，16 kHz） | 有效 / 峰值电平（dBFS） | ITU-R 偏移 $\Delta_{\mathrm{AV}}$（脚本滞后） | 听辨时间戳与不可错认的听觉体验 |
> |---|---|---|---|
> | [`ch08_av_in_sync.wav`](../codes/chapters/ch08/audio/ch08_av_in_sync.wav) | $-28.48$ / $-1.41$ | **`-0.02 ms`**（滞后 `0.02 ms`） | `2.6 kHz` 滴答声与木敲声严丝合缝锁死在 `0.40 / 1.00 / 1.60 / 2.20 s`，听感为 **4 记干净利落的单响** |
> | [`ch08_av_desync_120ms.wav`](../codes/chapters/ch08/audio/ch08_av_desync_120ms.wav) | $-28.36$ / $-3.75$ | **`-120.05 ms`**（滞后 `120.05 ms`） | `2.6 kHz` 滴答声仍在 `0.40 / 1.00 / 1.60 / 2.20 s`，木敲声晚至 `0.52 / 1.12 / 1.72 / 2.32 s`，形成极其明显的 **“滴—哒”双响拖拍感** |

<a name="sec-8-3-2"></a>

### 8.3.2 同步 V2A Foley 配音：从语义适配器到 MMAudio、ThinkSound、Kling-Foley 与 HunyuanVideo-Foley

**画面里没有门，能否提前听见关门声？** 视频拟音（V2A）既要跟随可见动作，也要给剪辑师留出安排画外音的空间。[StemCue](https://arxiv.org/html/2612.17710v1) 在共享视频特征上独立生成各声轨，逐帧区分“发声”“静音”“未指定”。例如只让拟音轨提前响，背景轨保持未指定。验收时分开数该响却漏掉的帧和该静却发声的帧。论文用 9 秒、16 kHz 的后期临时音轨验证，长片连续性仍需另测。

1. **早期语义桥接与适配器阶段（2023～2024）**：该阶段多在预训练文本到音效（T2A）主干外挂视觉语义映射器与起音控制器，虽能生成基础拟音，但跨模态对齐精度受限于冻结主干（完整对照见 [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md)）。
2. **多模态联合流匹配与通用条件融合（2024 末～2025）**：
   - **MMAudio**（Cheng 等，`arXiv:2412.15322`）：打破“音视频配对语料过小”的瓶颈，用 **MM-DiT** 在海量音频-文本与音视频数据上从零联合训练 OT-CFM。视觉端采用双速编码：**8 FPS CLIP** 捕获全局语义，**Synchformer**（`arXiv:2401.16423`）接收 25 FPS 视频，在论文的 8 秒和 10 秒片段上输出 24 Hz 同步特征，经逐帧 AdaLN 与式 `(8-16)` 缩放 RoPE 注入音频潜网格。在 `VGGSound` 上，`MMAudio-L-44.1kHz`（1.03B）将 `DeSync` 从 FoleyCrafter 的 `1.225 s` 压低至 **`0.442 s`**、`FD_PaSST` 由 `140.09` 降至 **`60.6`**（H100 预热后单样本耗时 `1.96 s`，不含磁盘读写；权重属 **`L06` CC-BY-NC-4.0**）。
   - **AudioX**（Tian 等，`arXiv:2503.10522`）：以多模态自适应融合（MAF）统一文本、视频、图像、音乐与音频任意组合条件生成音效与配乐，在 `VGGSound` V2A 取得 `FAD 1.15 / IS 11.69`（TV2A `IS 12.90`；须留意 **`L19` CC-BY-NC-4.0** 许可限制）。
   - **DeepSound-V1**（`arXiv:2503.22208`）用多模态推理判断画外音，研究去除不匹配人声对视频拟音的影响。**ThinkSound**（Liu 等，`arXiv:2506.21448`）以思维链（CoT）指导基础拟音、对象级交互细化和定向编辑。其表 1 在 VGGSound 测试集上对比关闭与开启 CoT 的结果，`FD` 从 `39.84` 降至 **`34.56`**，同组 `MOS-Q` 均值从 `3.91` 升至 **`4.02`**，`MOS-A` 从 `4.04` 升至 **`4.18`**（开启后单段耗时 `1.07 s`，留意 `L19` 非商用及 Stability VAE 许可）。
3. **工业级任意长度锁帧拟音与表征对齐（2025 下半～2026）**：
   - **Kling-Foley**（Wang 等，快手，`arXiv:2506.19774`）：用 MM-DiT 和条件流匹配生成拟音，以片段起点和时长控制输出，并公开评测集 **`Kling-Audio-Eval`**。作者指出，超过 20 秒的视频可能出现音画漂移。
   - **HunyuanVideo-Foley**（Shan 等，腾讯，`arXiv:2508.16930`）：在 48 kHz 连续 **DAC-VAE** 潜空间上构建“$N_1$ 层多模态融合块 + $N_2$ 层单模态音频块”混合 DiT，以 SigLIP-2 编码视频、CLAP 编码文本，并关键性引入式 `(8-9)` 的 **ATST-Frame REPA 对齐损失**抑制视觉梯度淹没声学细节。在 `Kling-Audio-Eval` 上取得 `FD_PANNs 6.07`、`PQ 6.12` 与 `DeSync 0.54 s`，并在 `MovieGen-Audio-Bench` 上以 `MOS-Q 4.14 / MOS-T 4.15` 显著超越基线。**合规红线（`L18`）**：其社区许可**明确禁止在欧盟、英国与韩国使用**并设 100M MAU 上限。
   - **Mirelo SFX 2.0（商业制作注记，2026-10）**：无公开论文，代表工业级 10 分钟长镜头锁帧拟音形态，支持**保留原片人声（Preserve Speech）**、负向提示抑制与 DAW 分轨导出。

<details>
<summary>📚 扩展阅读：早期 V2A 语义桥接与适配器代表模型（2023～2024）</summary>

1. **早期语义桥接与适配器阶段（2023～2024）**。**V2A-Mapper**（`2308.09300`）用回归式或生成式映射器把 CLIP 视觉表示转换为伪 CLAP 音频嵌入，再由 AudioLDM 生成声音。**Seeing and Hearing**（`2402.17723`）借 ImageBind 在推理时引导音视频潜表示对齐。**FoleyCrafter**（`arXiv:2407.01494`）给预训练 T2A 模型加入语义适配器和含起音检测器的时间控制器。**MultiFoley**（`2411.17698`）支持用视频、文本和可选的参考音频控制 48 kHz 拟音。

</details>

下表汇总 2024～2026 年主流 V2A Foley 系统的架构机制、同口径核心指标与四层许可边界，详见 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) **`Matrix 7` 子表 A**、[`HB-02`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) §4.5/§5.3 及 [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)：

| V2A Foley 系统 | 年份与 arXiv | 核心同步与生成机制 | 代表同口径指标（`Matrix 7` 子表 A） | 四层许可边界 |
|---|---|---|---|---|
| **FoleyCrafter** | 2024, `2407.01494` | 预训练 T2A LDM + 语义适配器 + 起始点控制 | `VGGSound`: `FD_PaSST 140.09`, `DeSync 1.225 s` | 开源研究（基线） |
| **MMAudio-L** | 2024, `2412.15322` | MM-DiT OT-CFM + 8 FPS CLIP + 25 FPS Synchformer + 缩放 RoPE | `VGGSound`: **`FD_PaSST 60.6`**, `FD_PANNs 4.72`, **`DeSync 0.442 s`**, `1.96 s` | **`L06`** MIT 代码 / CC-BY-NC-4.0 权重 |
| **AudioX** | 2025, `2503.10522` | 万物到音频 DiT + 多模态自适应融合（MAF） | `VGGSound`: V2A `FAD 1.15 / IS 11.69`; TV2A `IS 12.90` | **`L19`** CC-BY-NC-4.0 |
| **ThinkSound** | 2025, `2506.21448` | MLLM 思维链声学规划 + 交互式流匹配 DiT | 自测表 1（w/ CoT）: **`FD 34.56`**, `MOS-Q 4.02`, `MOS-A 4.18`, `1.07 s` | **`L19`** 非商用研究 + Stability VAE |
| **Kling-Foley** | 2025, `2506.19774` | 任意长度 MM-DiT 条件流匹配 + `Kling-Audio-Eval` | 发布 `Kling-Audio-Eval` 工业同步基准 | 闭源模型 / 开源评测集 |
| **HunyuanVideo-Foley** | 2025, `2508.16930` | 48 kHz DAC-VAE + 混合 DiT + SigLIP-2 + ATST-Frame REPA | `Kling-Eval`: **`FD_PANNs 6.07`**, `PQ 6.12`, `DeSync 0.54 s`; `MovieGen MOS-T 4.15` | **`L18`** **禁欧盟/英国/韩国** + 100M MAU |

<a name="sec-8-3-3"></a>

### 8.3.3 原生音视频联合生成（JAVG）：统一 DiT 跨模态对齐与 2025～2026 前沿谱系

“先生成无声视频、再由 V2A 模型后配音”的级联管线存在一道结构性天花板：视频生成器在绘制嘴唇开合、乐手拨弦、水流撞击或人物转头时对声音波形一无所知，后配音模型只能被动追赶像素，极易在人物对白口型、复杂乐器演奏与画外因果声上露馅。

2025～2026 年，行业迎来**原生音视频联合生成（Native Joint Audio-Video Generation, JAVG）**的范式拐点——在单一扩散或流匹配主干内，把时空视频潜块与一维音频潜帧从高斯噪声同步去噪，让声画因果在每一个流时间步双向互锁。

![图114 原生联合音视频生成 JAVG：异构潜态、双塔锁相 DiT（ITU-R BT.1359 统一符号）与离线/流式解码](../figures/fig114_concept_joint_av_ltx2.png)

读**图 114** 时，请按 `① → ② → ③` 自左向右追踪一段 2 秒音视频如何联合诞生：

1. **阶段 ① 异构潜态体量悬殊**：同样 2 秒素材，24 fps 3D 因果视频 VAE 经 $8\times$ 时域压缩（48 帧 $\to$ 6 步）产生 `[6×16×28] ≈ 2.7k` 个时空视觉块，而 25 Hz 1D 立体声音频 VAE 仅有 `[50, 128] = 50` 帧——视觉 token 数仍是音频的 **约 54 倍**！若不隔离权重，视频梯度会瞬间吞没音频。
2. **阶段 ② 同步联合 DiT 主干**：视频支路与音频支路各自持有独立的 QKV 与 AdaLN-Zero；中间的双向交叉注意力借助物理时钟 **Scaled-RoPE**，把跨模态同步牢牢收束在 **ITU-R BT.1359 统一符号窗口（负值 = 声滞后 `[-125 ms]`，正值 = 声超前 `[+45 ms]`）** 内。
3. **阶段 ③ 离线生成与流式蒸馏**。右上蓝框中，**LTX-2 / Ovi** 的双向注意力可以访问整段序列。右下红框中，**OmniForcing** 使用块因果注意力，左侧金色的 **Audio Sink Token** 扩充早期音频块可见的键。论文报告单卡持续吞吐约 `25 FPS`，首块延迟约 `0.7 s`。

#### 1. 统一音视频 DiT 的三项核心工程机制

结合图 114，要把三维视频潜张量（$T_v \times H_v \times W_v$）与一维音频潜序列（$T_a$）放进同一 DiT 共同去噪，必须同时攻克三项底层机制：

1. **模态隔离的 QKV / AdaLN-Zero 与双路拓扑分工**：面对上述约 54 倍的 token 体量悬殊，主流开源方案分化为两条路线——**统一多模态 DiT（如 `LTX-2`、`JavisDiT++`）**在同一联合自注意力层内为视频流与音频流分配独立的 `AdaLN-Zero` 与 `Q/K/V` 投影；**对称双塔深缝合（如 `Ovi`、`UniVerse-1`）**则复用成熟视频 DiT（如 Wan 2.1/2.2），镜像架设同规格音频 DiT 并在每个块内插入双向交叉注意力，大幅压低从零联合预训练门槛。
2. **三维视频与一维音频的共享物理时间 RoPE 锁相**：初学者常疑惑“视频每帧有几百个空间 patch、音频每帧只有 1 个向量，二者怎么对齐？”答案很简洁：视频第 $t_v$ 帧里的全部空间块（例如 $16\times 28 = 448$ 个块）**共享同一个时间坐标 $p_v = r_v t_v$**，只在空间通道各自携带 $(h, w)$ 位置；跨模态交互时，音频帧只与视频的时间 RoPE 通道对齐，自然锁定同一秒里正在张合的嘴唇块或碰撞的锤子块。按式 (8-16) 缩放音频角频率后，由旋转矩阵正交性 $\mathbf{R}(\phi_v)^\top\mathbf{R}(\phi_a)=\mathbf{R}(\phi_a-\phi_v)$ 可知，时间维旋转内积只取决于真实物理时间差 $\Delta t = t_v - t_a$：

    $$
    \left\langle \mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v t_v\right)\mathbf{q}_{v,t_v},\; \mathbf{R}\!\left(\theta^{(\mathrm{aud})}\,r_a t_a\right)\mathbf{k}_{a,t_a} \right\rangle
    = \mathbf{q}_{v,t_v}^\top\,\mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v (t_a - t_v)\right)\mathbf{k}_{a,t_a}
    $$

    这一恒等式确保音频帧与对应物理时刻的全部空间像素块保持零相位漂移，无需额外人脸框或光流检测器即可在纯数据驱动下涌现多人自然口型同步与乐器击打对齐。

3. **异构信噪比噪声调度与流式音频汇聚 token**：三维视频相邻像素高度冗余，在高噪声阶段仍能辨认轮廓；一维高压缩音频潜帧信息密度更高，同噪声水平下信噪比衰减更快。`LTX-2` 与 `Ovi` 因此为音视频分配解耦的流时间步偏移或独立速度损失权重；而在实时块因果流式化（`OmniForcing`）中，则叠加 §8.3.1 的零旋转 **Audio Sink Token** 缓解早期音频块因可见历史过短而出现的注意力过度集中。

#### 2. 2025～2026 商业与开源 JAVG 旗舰谱系

下表系统对照商业闭源先驱与开源生产级 JAVG 底座，突出各自架构、同步机制与商用许可边界：

| 代表系统 | 时间与出处 | 联合架构与同步机制 | 核心能力、许可与工程定位 |
|---|---|---|---|
| **Google Veo 3 / Veo 3.1** | 2025-05 起（闭源） | 统一时空视频块与音频潜 token 单步联合扩散 | 商业里程碑：原生同步生成多角色口型对白、物理拟音、环境声与配乐（3.1 达 4K / 48 kHz） |
| **快手 Kling 2.6 / 3.0 Omni** | 2025 末～2026（闭源） | 原生多模态统一时空音视频联合生成引擎 | 商业旗舰对标：支持最长 15 s、4K 与多镜头分镜连贯的同步对白、拟音与氛围共生成 |
| **OpenAI Sora 2 / Pro** | 2025～2026（闭源） | 物理感知音视频联合时空变换器 + 机位控制 | 原生集成场景对白、声景与运镜连贯性 |
| **LTX-2**（Lightricks） | 2026-01, `2601.03233` | 统一开源 T2AV / A2V DiT + 两阶段同步超分 + FP8/NVFP4 消费级量化 | 开源落地最广的生产级 JAVG 底座；须核查 **`L10` `<$10M ARR` 商用收入门槛** |
| **Ovi**（Character.AI & Yale） | 2025-10, `2510.01284` | **对称双塔融合**：5B Wan 2.2 视频 DiT + 5B 音频 DiT + 逐块双向交叉注意力 + **缩放 RoPE** | 纯数据驱动的多人口型同步与情境拟音，无需外部人脸框检测器 |
| **JavisDiT / JavisDiT++** | `2503.23377` / `2602.19163` | 联合音视频 DiT + 层次时空先验同步（HiST-Sypo）与联合自注意力 | 早期开源 JAVG 开拓者，配套发布评测基准 `JavisBench` |
| **UniVerse-1** | 2025-09, `2509.06155` | **专家缝合（Expert Stitching）**：逐块融合预训练视频 DiT（Wan 2.1）与音频 DiT | 规避从零联合预训练巨额成本，强化环境声与语音口型同步 |
| **OmniForcing** | 2026-03, `2603.11647` | 将离线双向 JAVG 教师（LTX-2）经**联合自强迫蒸馏**转为流式块因果 + **音频汇聚 token** | 单卡持续吞吐约 **25 FPS**，前缀与首块生成及解码约 $0.7\ \mathrm{s}$ |

<a name="sec-8-3-4"></a>

### 8.3.4 失效边界

> **本节失效边界**：**AV-Phys Bench**（`arXiv:2605.07061`，2026-05）评测了 3 个闭源和 4 个开源音视频联合生成模型。事件或环境突变时，模型得分下降。即使表现较好的闭源模型也难以遵循**反物理常识提示（Anti-AV-Physics）**，例如要求羽毛落在棉花上时发出铁锤撞击声。测试提示按 8 秒片段设计，超过 10 秒的流式生成是否出现音画漂移仍需另测。

---

<a name="sec-8-4"></a>

## 8.4 指令音频编辑与通用提示分离（深度解剖：Meta SAM Audio）

在音频后期、电影混音与智能体降噪前端中，用户常常不是想“从无到有生成一段新声音”，而是希望**精准手术式地改动一段已有录音**：把街道采访里的鸣笛去掉、把乐队排练录音里的主音吉他单独抽出来、或者只把第 3 秒到第 5 秒的掌声替换成雨声。这一领域在 2023～2026 年完成了从**判别式时频掩码**向**生成式多模态提示流匹配双轨分离**的范式跨越。

<a name="sec-8-4-1"></a>

### 8.4.1 从判别掩码到生成式流匹配编辑：AUDIT、AudioSep、FlowSep 与 InstructAudio

早期的文本查询源分离与指令编辑沿着两条互补路径演进：

1. **判别式时频掩码（AudioSep 与 CLAPSep，`arXiv:2308.05037`、`arXiv:2402.17455`）**：**AudioSep** 用冻结 CLAP 文本编码器引导 ResUNet 从混音复谱预测幅度掩码 $M(k,\ell)$ 和相位残差，分别调整幅度与相位来估计目标源；**CLAPSep**（Ma 等，`arXiv:2402.17455`）进一步支持文本与音频正负混合查询，增强目标声源抽取精确度。若简化为不校正相位，在同一复谱上使用互补实掩码 $M$ 与 $1-M$，两轨复谱可相加还原混音谱。两轨能量却未必相加等于混音能量，例如 $M=0.5$ 时两轨各有原能量的四分之一。在**高密度重叠混音**中，目标与干扰相位纠缠，纯乘法掩码易残留串音或挖空频谱，产生水下金属音。
2. **生成式潜扩散与流匹配编辑（AUDIT、AudioEditor、FlowSep、InstructAudio 与 Audio-Omni）**：
   - **AUDIT**（`arXiv:2304.00830`）：将待编辑输入音频潜变量与 T5 指令（增、删、替、补、超分）同时送入潜扩散模型，免去了用户撰写完整目标长字幕的繁琐。
   - **AudioEditor**（`arXiv:2409.12466`）：无需重训模型，先做 DDIM 反演和空文本优化，再抑制结束标记（EOT）的影响，用交叉注意力图的差异更新提示嵌入。
   - **FlowSep**（`arXiv:2409.07614`）：用梅尔 VAE 潜空间的**生成式 OT-CFM 流匹配**取代判别掩码，利用生成先验直接重绘被遮蔽的谐波细节，显著缓解密集混音中的串音与挖空伪影。
   - **InstructAudio**（`arXiv:2511.18487`）与 **Audio-Omni**（`arXiv:2604.10708`）：统一自然语言对话式指令理解与跨语音/音乐/音效的通用生成编辑。

分离与编辑还需考虑两个问题。**第一，提示能否定位到具体对象和时段**。有些系统支持文本与音频联合查询，但只给文本时仍难以定位“画面左边那个穿红衣的说话人”或“仅在第 1.2～2.8 秒响起的那一声咳嗽”；**第二，单轨生成缺乏守恒约束**——纯生成式分离器若只输出目标音轨，容易凭空幻觉出原混音里并不存在的音符或丢掉微弱背景细节。**Meta SAM Audio** 正是为一次性填补这两大缺口而生。

<a name="sec-8-4-2"></a>

### 8.4.2 Meta SAM Audio 深度架构解剖：DAC-VAE 双轨潜空间与三模态提示

**Meta SAM Audio**（`arXiv:2512.18099`，2025-12）将计算机视觉中“万物分割（Segment Anything）”的交互范式完整迁移到了 $48\ \mathrm{kHz}$ 通用音频世界，以单一流匹配 DiT 底座统一语音、音乐与环境声分离。其底层设计可拆解为四项精妙的工程架构：

#### 1. 48 kHz DAC-VAE 连续潜空间与双轨通道拼接玩具例

先用一个 3 秒音频张量拼图（对应图 115 与实验 `E08-15`）看懂 SAM Audio 的设计铁律。假设你录了一段 3 秒包含人声与敲键盘声的混音，要求系统按文本提示 **“扣出敲键盘声”** 把两路分开。SAM Audio 改造了 Descript Audio Codec（DAC），移除离散 RVQ 量化瓶颈并替换为连续高斯变分自编码器（**DAC-VAE**），把 $48\ \mathrm{kHz}$ 波形压到 **$25\ \mathrm{Hz}$**（压缩比 $1{,}920\times$，每帧 $40\ \mathrm{ms}$，3 秒正好 $T = 75$ 帧），每条音频流是 `[75, 128]` 的连续矩阵。

与以往只预测单一目标音轨的分离器不同，SAM Audio 将**目标声源潜变量** $\mathbf{z}_{\mathrm{tgt}}$（键盘声，`128d`）与**残余背景潜变量** $\mathbf{z}_{\mathrm{res}}$（干净人声，`128d`）沿通道维直接拼接为 `256d` 联合目标；再把所有**逐帧对齐的 25 Hz 模态**全部沿通道维拼在一起送进 DiT，而把**变长文本提示**送进每层 Cross-Attention：

完整的 464 维逐帧通道拼接——即 $\mathbf{x}_\tau$ `256d`、$\mathbf{z}_{\mathrm{mix}}$ `128d`、$\mathbf{c}_{\mathrm{vis}}$ `64d` 与 $\mathbf{c}_{\mathrm{span}}$ `16d`——以及冻结 T5-base 文本交叉注意力拓扑见下方 **图 115**。

这背后是一条极通用的多模态架构法则：**与音频帧逐点同步的信号走通道拼接，变长全局语义走交叉注意力**。写为标准 OT-CFM 双轨流匹配方程：

$$\mathbf{x}_1 = \bigl[\mathbf{z}_{\mathrm{tgt}} \;\|\; \mathbf{z}_{\mathrm{res}}\bigr] \in \mathbb{R}^{T \times 256}, \qquad \mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{T\times 256}) \tag{8-17}$$

双轨联合输出为何能在多域评测中把单轨流匹配基线 FlowSep 从 `SAJ 2.27` 拉升至 `4.52`？因为强迫模型把 $\mathbf{z}_{\mathrm{mix}}$ 中的每一份声学能量都归入目标或残余两轨之一，构成隐式能量划分约束，显著抑制尾音丢失与凭空幻觉。

与此同时，文本描述、视觉掩码与时间跨度三路提示分别从**声音类别、空间发声实例与起止时段**三个正交维度消歧。解码后若满足 $\mathrm{Dec}(\mathbf{z}_{\mathrm{tgt}}) + \mathrm{Dec}(\mathbf{z}_{\mathrm{res}}) \approx \mathbf{x}_{\mathrm{mix}}$ 即近似混音守恒，但联合预测本身不保证相加严格为零误差，式 (8-21) 将给出显式修正。

![图115 Meta SAM Audio 三模态统一分离架构：左到右三步走通多模态编码、双轨流匹配与双路解码重排](../figures/fig115_concept_sam_audio_dual_stem.png)

#### 2. 图 115 左到右三步走读与三模态提示注入拓扑

沿**图 115** 的严格 **`① → ② → ③`** 左到右顺序核对全部数据流：

- **① 混音与三模态提示**：左侧将 48 kHz 混音编码为 25 Hz 潜态 `z_mix`，同时按需接入 SAM 2 视觉掩码 `c_vis`、起止时间跨度 `c_span`（`+ / <sil>`）以及 T5 文本描述（`"扣出敲键盘声"`）。
- **② 双轨流匹配 DiT（500M / 1B / 3B）**：通道维拼接 25 Hz 严格对齐的四路特征，T5 文本经每层 Cross-Attention 注入，并在早中层挂接辅助对齐损失。
- **③ 通道切分双路解码与 Best-of-$k$ 重排**：把输出 $\hat{\mathbf{x}}_1$（`256d`）对半切开解码为 48 kHz 目标轨（键盘声）与残余轨（干净人声），再由无参考裁判 **SAJ + CLAP** 从默认 $k = 8$ 条候选中择优输出；GPU 复现配方详见 [`HB-02`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) §4.5/§5.3。

| 条件输入 | 前端编码器 | 潜空间维度与对齐机制 | 注入 DiT 的方式 |
|---|---|---|---|
| **原始混音基底** | 冻结 DAC-VAE 编码器 | $\mathbf{z}_{\mathrm{mix}} \in \mathbb{R}^{T \times 128}$（严格 25 Hz 帧对齐） | 与噪声状态 $\mathbf{x}_\tau \in \mathbb{R}^{T\times 256}$ 沿**通道维拼接** |
| **文本描述提示** | 冻结 **T5-base** | 变长 token 序列全局语义嵌入 $\mathbf{c}_{\mathrm{text}}$ | 经每个 DiT 块内的**专用交叉注意力层**注入 |
| **视觉对象掩码序列** | Meta **PE**（配 SAM 2 掩码） | 逐帧视觉发声目标特征重采样至 25 Hz 得到 $\mathbf{c}_{\mathrm{vis}}$ | 沿**通道维拼接**至 25 Hz 潜网格 |
| **时间跨度锚点（Span）** | 帧级跨度编码器 | 将起止时间戳映射为 25 Hz 帧级离散锚点（`+` / `<sil>`） | 沿**通道维拼接**至 25 Hz 潜网格 |

实验 `E08-15` 在一段 $3.0\ \mathrm{s}$（$75$ 帧）的音频上对两段起止跨度 $[(0.4, 1.0), (1.8, 2.4)]\ \mathrm{s}$ 执行编码，精确激活 $30$ 帧 `+` 锚点（占比 $40.0\%$）；与双轨潜状态、混音及视觉通道拼接后，DiT 单帧入口宽度正好等于 `256 + 128 + 64 + 16 = 464`。

#### 3. 模型规格、时间调制与辅助声音事件检测（AED）对齐损失

> **跨章缩写消歧（必读！）**：本小节的 **`AED`** 是原论文使用的 **Audio Event Detection（声音事件检测，与第 7 章 §7.1 所讲的声学事件检测 SED 同义）**，用于识别每一帧里出现了什么声音事件；它**完全不同于**第 4 章 ASR 语境里的 **Attention-based Encoder–Decoder（注意力编解码器，亦简称 AED）**。初学者看到“冻结 AED 教师”时，切记把它读作“冻结的声音事件检测教师网络”，而非 Whisper 式转写编解码器。

SAM Audio 开源了三档流匹配 DiT 主干（仅计 DiT 参数，视觉提示用 **PE**，`PE-AV` 仅用于裁判 `SAJ`）：**`sam-audio-small`**（约 500M，12 层，隐藏维 `1536`，第 2 块对齐）、**`sam-audio-base`**（约 1B，16 层，隐藏维 `2048`，第 4 块对齐）与 **`sam-audio-large`**（约 3B，22 层，隐藏维 `2816`，第 6 块对齐）。据原论文 Table 8，三档隐藏维已公开，但注意力头数、$\lambda_{\mathrm{aux}}$ 与外部 AED 教师 checkpoint 仍未公开。

架构细节上，DiT 使用共享 MLP 将流时间 $\tau \in [0, 1]$ 映射为全局调制向量，再叠加每层独立学习的深度偏置调制 AdaLN 与残差门控。训练损失将 OT-CFM 速度回归与早期中间层的冻结**声音事件检测（AED / SED）教师表征对齐损失**相加（与 §8.1.3 的 REPA 思想同源）：

$$\mathcal{L}_{\mathrm{SAM\text{-}Audio}}(\theta) = \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1,\mathbf{c}}\!\Big[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau \mid \mathbf{z}_{\mathrm{mix}}, \mathbf{c}_{\mathrm{text}}, \mathbf{c}_{\mathrm{vis}}, \mathbf{c}_{\mathrm{span}}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\Big] + \lambda_{\mathrm{aux}}\,\mathcal{L}_{\mathrm{aux}}\!\bigl(\mathrm{MLP}_l(\mathbf{h}^{(l)}),\; \mathbf{f}_{\mathrm{AED}}\bigr) \tag{8-18}$$

#### 4. 推理管线：无 CFG 的 16 步中点 ODE 与 $k=8$ 感知重排（SAJ）

推理阶段，SAM Audio 并行采样 $k = 8$ 条高斯起点 $\mathbf{x}_0^{(j)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，每条轨迹执行 **$N = 16$ 步二阶中点 ODE 积分**；按一手论文 §6.1，**不启用无分类器引导（CFG）**——作者报告 CFG 在其设定下未带来增益。因此每条候选只需 $16 \times 2 = 32$ 次 DiT 前向（见实验 `E08-13`），再拆分为 $\hat{\mathbf{z}}_{\mathrm{tgt}}^{(j)}, \hat{\mathbf{z}}_{\mathrm{res}}^{(j)}$ 解码为 $48\ \mathrm{kHz}$ 双轨波形。

随后，系统引入**测试时计算扩展（Test-Time Reranking）**：利用冻结 **CLAP**（或视觉任务下的 ImageBind）与专用无参考感知裁判模型 **SAM-Audio-Judge（SAJ）** 对 $k = 8$ 组候选打分，择优输出最终分离结果。

<a name="sec-8-4-3"></a>

### 8.4.3 双轨混音一致性、SI-SDR 尺度不变性与 Best-of-k 重排推导

#### 1. SI-SDR 精确推导与非零尺度不变性证明

式 (8-19) 直接作用于给定向量。实验 `E08-14` 先分别去均值，再各自除以其二范数。去均值后参考能量低于 $10^{-12}$ 时报错，估计或投影为零时返回 $-\infty$。残差能量下限为 $10^{-12}$，单位化后最高分为 $120\ \mathrm{dB}$。例如参考 $[1,-1]$、估计 $[2,0]$，原式得 $0\ \mathrm{dB}$，去均值后理论值为正无穷。仅加下限得 $10\log_{10}(2/10^{-12})=123.0103\ \mathrm{dB}$，再按程序单位化得 $120\ \mathrm{dB}$。

**尺度不变信号失真比（SI-SDR）**只衡量与参考信号方向对齐的能量相对于正交误差能量的大小。把估计波形 $\hat{\mathbf{s}}$ 向非零参考 $\mathbf{s}$ 正交投影，得到目标分量 $\mathbf{s}_{\mathrm{tgt}} = \alpha^*\mathbf{s}$ 和残差 $\mathbf{e}_{\mathrm{noise}}$。两者的能量之比取常用对数再乘 $10$，即为以分贝计的 SI-SDR。

$$\alpha^* = \arg\min_{\alpha} \|\hat{\mathbf{s}} - \alpha \mathbf{s}\|_2^2 = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad \mathbf{e}_{\mathrm{noise}} = \hat{\mathbf{s}} - \alpha^* \mathbf{s}, \qquad \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}}) = 10\log_{10}\frac{\|\alpha^*\mathbf{s}\|_2^2}{\|\hat{\mathbf{s}} - \alpha^*\mathbf{s}\|_2^2} \tag{8-19}$$

**任意非零实数增益均保持分数不变**。令 $\hat{\mathbf{s}}'=c\hat{\mathbf{s}}$，其中 $c\ne 0$。代入式 (8-19)，投影系数和残差都乘以 $c$，两项能量都乘以 $c^2$，因此原来有定义的比值不变。

$$\begin{aligned}
\alpha' &= \frac{\langle c\hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2} = c\,\alpha^*, \qquad
\mathbf{e}_{\mathrm{noise}}' = c\hat{\mathbf{s}} - (c\alpha^*)\mathbf{s} = c\,\mathbf{e}_{\mathrm{noise}}, \\
\mathrm{SI\text{-}SDR}(\mathbf{s}, c\hat{\mathbf{s}}) &= 10\log_{10}\frac{\|c\alpha^*\mathbf{s}\|_2^2}{\|c\mathbf{e}_{\mathrm{noise}}\|_2^2} = 10\log_{10}\frac{c^2\|\alpha^*\mathbf{s}\|_2^2}{c^2\|\mathbf{e}_{\mathrm{noise}}\|_2^2} = \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}})
\end{aligned} \tag{8-20}$$

**退化极限、串音分解与相移坍缩证明**：由投影正交性 $\langle \mathbf{s}_{\mathrm{tgt}}, \mathbf{e}_{\mathrm{noise}} \rangle = 0$，若 $\hat{\mathbf{s}}$ 含与 $\mathbf{s}$ 正交且功率为目标 $1/100$ 的噪声，式 (8-19) 对任意非零增益均给 $20.00\ \mathrm{dB}$；实验 `E08-14` 将估计波形放大 $3.7\times$ 后，SI-SDR 变化量为精确 $0.0\ \mathrm{dB}$。

在双轨分离诊断中，误差可拆为残余干扰投影与正交生成伪影两项 $\mathbf{e}_{\mathrm{noise}} = \mathbf{e}_{\mathrm{interf}} + \mathbf{e}_{\mathrm{artif}}$，并定义残余串音比 $\mathrm{Bleed} = \langle\hat{\mathbf{s}}_{\mathrm{tgt}},\mathbf{s}_{\mathrm{res}}\rangle^2 / (\|\hat{\mathbf{s}}_{\mathrm{tgt}}\|_2^2\|\mathbf{s}_{\mathrm{res}}\|_2^2)$（直接对应后文试听表中的 `0.36%`）。

这同时揭示了原始 SI-SDR 为何在生成式分离中容易坍缩：对纯音 $\mathbf{s}=\cos(\omega n)$ 与相移 $\phi$ 的 $\hat{\mathbf{s}}=\cos(\omega n+\phi)$，有 $\alpha^*=\cos\phi$ 与 $\mathrm{SI\text{-}SDR}=10\log_{10}(\cot^2\phi)$——仅 **$1\ \mathrm{ms}$** 相移施加在 $250\ \mathrm{Hz}$ 正弦波上即令 $\phi=\pi/2$，把 SI-SDR 直接砸向 **$-\infty\ \mathrm{dB}$**。

#### 2. 双轨线性混音守恒投影与 Best-of-$k$ 重排收益边界

对于双轨分离输出 $(\hat{\mathbf{s}}_{\mathrm{tgt}}, \hat{\mathbf{s}}_{\mathrm{res}})$，定义混音一致性残差 $\mathbf{e}_{\mathrm{cons}} = \mathbf{x}_{\mathrm{mix}} - (\hat{\mathbf{s}}_{\mathrm{tgt}} + \hat{\mathbf{s}}_{\mathrm{res}})$ 及相对守恒误差 $\epsilon_{\mathrm{cons}} = \|\mathbf{e}_{\mathrm{cons}}\|_2 / \|\mathbf{x}_{\mathrm{mix}}\|_2$。

若工程需要硬性保证双轨求和与原混音严格零失真重合（例如电影母带单轨替换），只需对无约束估计施加正交最小二乘守恒投影：

$$\tilde{\mathbf{s}}_{\mathrm{tgt}} = \hat{\mathbf{s}}_{\mathrm{tgt}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}}, \qquad \tilde{\mathbf{s}}_{\mathrm{res}} = \hat{\mathbf{s}}_{\mathrm{res}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}} \implies \tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}} \tag{8-21}$$

实验 `E08-14` 验证，式 (8-21) 可将无约束双轨 $9.85\%$ 的相对守恒误差压至机器零（$6.7\times 10^{-17}$），同时维持 $+15.61\ \mathrm{dB}$ 的高 SI-SDRi 净增益。但工程上须留意这项 `50/50` 投影的**守恒与串音权衡**：若残余轨估计 $\hat{\mathbf{s}}_{\mathrm{res}}$ 含有误差，平分 $\mathbf{e}_{\mathrm{cons}}$ 会把其中一半误差反灌进目标轨 $\tilde{\mathbf{s}}_{\mathrm{tgt}}$。

最后看测试时重排（Best-of-$k$）的统计收益与失效边界：设 $k$ 条随机 ODE 候选的真实质量 $Q_j$ 与代理裁判分 $S_j = w_{\mathrm{clap}} s_{\mathrm{clap},j} + w_{\mathrm{saj}} s_{\mathrm{saj},j}$ 服从联合正态相关分布（相关系数 $\rho \in [0, 1]$），选取 $j^* = \arg\max_j S_j$ 带来的期望真实质量提升正比于相关性乘以标准正态次序统计量期望 $\mathbb{E}[\max_{1\le j \le k} Z_j]$：

$$\Delta Q_{\mathrm{Bo}k} = \mathbb{E}\!\left[Q_{j^*} - \bar{Q}\right] \approx \rho\,\sigma_Q\,\mathbb{E}\!\left[\max_{1 \le j \le k} Z_j\right] \tag{8-22}$$

实验 `E08-16` 直观呈现了式 (8-22) 的两面性：当 CLAP + SAJ 与真实 SI-SDR 强正相关时，候选数 $k = 1 \to 2 \to 4 \to 8$ 带来单调的真实分离增益（$0.0 \to +1.46 \to +2.06 \to +2.90\ \mathrm{dB}$），同时体现出清晰的对数边际收益递减；而一旦裁判在分布外场景与真实听感脱钩（$\rho \approx 0$），重排收益坍缩至噪声水平（$+0.29\ \mathrm{dB}$），反而白白消耗 $8\times$ 推理算力。

![图44 Meta SAM Audio 六域文本提示分离实测 SAJ/主观 OVR 得分与测试期 Best-of-k 重排边际递减规律](../figures/fig44_ch08_sam_audio_stem_snr.png)

读**图 44** 时，按以下三步把原论文实测感知得分、`Best-of-8`（`256 NFE`）默认配置与紧随其后的 4 轨试听实验连成一线：

1. **左图 (a) 对照原论文六域文本提示分离实测得分（`arXiv:2512.18099` 表 10，1–5 李克特分制）**：因生成式分离会微调波形相位与幅度令逐样点 `SI-SDR` 与听感脱钩，原论文统一采用无参考感知裁判 **SAJ Overall**（绿柱）与双盲真人主观评分 **Human OVR**（蓝斜纹柱）横跨通用音效、语音、目标说话人、音乐、野生乐器与专业分轨六大任务评测。单轨流匹配基线 **FlowSep** 六域均值为 `SAJ 2.27 / OVR 2.42`，判别式时频掩码基线 **AudioSep** 为 `SAJ 2.67 / OVR 2.85`，而联合预测 $[\mathbf{z}_{\mathrm{tgt}} \Vert \mathbf{z}_{\mathrm{res}}]$ 的 **SAM Audio** 跃升至 **`SAJ 4.52 / OVR 4.09`**。
2. **右图 (b) 定位 `Best-of-8`（`256 NFE`）性价比拐点（机理仿真）**：在无 CFG 的 16 步中点 ODE（单候选 `32 NFE`）上翻倍采样候选数 $k = 1 \to 2 \to 4 \to 8 \to 16$，蓝色期望曲线呈现式 (8-22) 预言的对数边际递减——从 $k=1$ 增至 **`k = 8`**（计 `256 NFE`）净增 **`+2.54`** 仿真质量单位（与实验 `E08-16` 的 `+2.90` 次线性规律一致），再把算力翻倍到 $k = 16$（`512 NFE`）却仅多增 **`+0.62`**，这正是 SAM Audio 默认取 `k = 8` 的工程由来。
3. **亲耳验收下方四轨试听对照**：接下来依次点播下方 4 段共享增益 WAV——先听清纯净和弦目标与密集军鼓残余，再听它们线性混叠后和弦尾音如何被淹没（`+3.47 dB`），最后点开盲双轨分离结果，直观听见 `SI-SDRi +12.33 dB`、残余串音仅 `0.36%` 且守恒误差 `0.0` 的剥离质感！

> **试听对比（四轨共享导出增益 `0.7879`，请先调低音量，勿开自动播放）**：以下四段由 [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) 确定性合成的 $16\ \mathrm{kHz}$ 音频直观演示“目标和弦 + 打击乐残余 = 线性混音”以及仅凭混音执行的盲双轨守恒分离效果（无真值泄露）。
>
> | 音频文件 | 共享增益 | RMS / Peak (dBFS) | 相对目标 `SI-SDR` | 听觉与分离审计观察要点 |
> |---|---|---|---|---|
> | [`ch08_chord_target.wav`](../codes/chapters/ch08/audio/ch08_chord_target.wav) | `0.7879` | $-16.97$ / $-7.75$ | 基准锚点 | 纯净 C–F–G–C 四小节持续谐波和弦（目标轨） |
> | [`ch08_percussion_residual.wav`](../codes/chapters/ch08/audio/ch08_percussion_residual.wav) | `0.7879` | $-20.45$ / $-5.03$ | 背景干扰轨 | 16 拍宽带清脆军鼓与沙锤瞬态打击乐（残余轨） |
> | [`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav) | `0.7879` | $-15.36$ / $-1.11$ | $+3.472\ \mathrm{dB}$ | 两轨精确线性波形叠加，密集打击乐显著遮蔽和弦平稳尾音 |
> | [`ch08_sam_separated_target.wav`](../codes/chapters/ch08/audio/ch08_sam_separated_target.wav) | `0.7879` | $-18.32$ / $-7.87$ | **$+15.807\ \mathrm{dB}$** | 盲双轨软维纳分离结果：**SI-SDRi 达 $+12.334\ \mathrm{dB}$**（按未舍入原值计算），残余串音比仅 $0.36\%$，守恒误差 $0.0$ |

> **跨章架构桥接：开放词汇提示分离（本章 §8.4）↔ 语音增强与源分离（[第 18 章 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2)）**
>
> - **任务与提示边界**：本章 **SAM Audio**（受控 SAM 许可 `L13`）、**AudioSep** 与 **CLAPSep** 面向**开放词汇通用音景**（语音、乐器、环境声），通过文本、视觉掩码或时间跨度在离线后期高精度剥离任意目标；而[第 18 章 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2) 聚焦**以人声与下游 ASR 保真为核心的语音增强、盲源分离与通用修复**，涵盖判别式 `MossFormer2`（WSJ0-2mix `24.1 dB` SI-SDRi）、观测回混 OA，以及生成式 `AnyEnhance`、`LLaSE-G1`、`Miipher-2` 与 URGENT 2026 客观第一 `UniPASE`。
> - **评测要分清两个问题**。提示要的是门铃，输出却是清晰的电话铃，分离质量和提示相关性就会给出不同判断。[语言提示分离对照研究](https://arxiv.org/html/2612.22063v1) 从四个数据域各选 30 个样本，请听者分别评价这两个维度。表 4 显示，客观指标与听评的相关性随数据域和方法变化。有参考轨时保留波形对照，另查相位误差。无参考评分 **SAJ** 和 **Meta Audiobox-Aesthetics**（`arXiv:2502.05139`）可辅助筛查，仍需盲听。参见 [`Matrix 7` 子表 C](../reports/snapshots/2026-12.json)。

<a name="sec-8-4-4"></a>

### 8.4.4 失效边界

> **本节失效边界**：基于无 CFG 的 16 步中点 ODE + $k=8$ 候选重排的生成式双轨分离方案（如 Meta SAM Audio，受控 SAM 许可 `L13`）单次推理需要 $8 \times 32 = 256$ 次 DiT 前向，属于**离线高精度后制架构**，不适用于要求低于 $50\ \mathrm{ms}$ 延迟的实时通话降噪（实时与多退化语音增强归口[第 18 章 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2)）；同时，若无参考裁判模型（CLAP / SAJ）面对冷门乐器或复杂混响失准（$\rho \to 0$），增大 $k$ 值会放大偏置并选出听感失真的候选。

---

<a name="sec-8-5"></a>

## 8.5 失效边界与 16 道练习（E08-01 ～ E08-16）

<a name="sec-8-5-1"></a>

### 8.5.1 全章核心机制失效边界总表

在运行本章零 GPU 实验前，先用一张速查表收束四组核心机制的一句话可证伪失效边界与工程替代手段：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代/补救手段 |
|---|---|---|---|
| **OT-CFM + AdaLN-Zero + Dual-CFG** | $10\sim 25$ 步非自回归高保真音效与音乐生成 | 单 CFG $w_{\mathrm{cfg}} > 7$ 或 Dual-CFG 联合预算 $w_1+w_2$ 越界（如图 40 的 $>9$）触发 VAE 削波；超过 3 个重叠事件易漏检倒序 | 单 CFG 锁在 $[2.5, 5.0]$、Dual-CFG 控在 $w_1+w_2\le 9$；接入 ThinkSound 思维链或显式时间戳，留意 `L17/L19` 许可 |
| **开环自回归全曲音乐 LM** | 歌词咬字强、风格多变的中短片段 | 缺少段落锚点时拍速误差按式 (8-11) 无界累积，超过 3 分钟后出现明显抢拍与调性漂移 | 切换为符号规划 MoT 或混合 LM+DiT（YuE2 / ACE-Step 1.5 / DiffRhythm 2 / StepAudio 3 Music）；规避 `L20` SongBloom 改许可风险 |
| **低帧率音乐 MLLM 与 V2A/JAVG** | 常规节奏乐曲理解与单镜头清晰音画同步 | $160$ BPM 且首音对齐时，八个三十二分音符的起音在 $12.5\ \mathrm{Hz}$ 网格中占五个帧槽；反物理常识提示易屈服视觉先验 | 融合符号乐谱或高帧率前端；配 25 FPS Synchformer + REPA + 缩放 RoPE 与音频汇聚 token，核查 `L10/L18` 商用限制 |
| **生成式双轨流匹配分离（SAM Audio）** | 离线多模态高精度声源分离与后期编辑 | $k=8$ 候选配无 CFG 的 16 步中点 ODE 达 256 NFE 无法实时流式；生成相移令原始 SI-SDR 失效且 $\rho\approx 0$ 时重排坍塌 | 实时通话降噪改用[第 18 章 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2) 因果/生成式语音增强；后制叠加式 (8-21) 硬守恒投影并配 SAJ 评测 |

<a name="sec-8-5-2"></a>

### 8.5.2 16 道零 GPU 练习（E08-01 ～ E08-16）

以下 16 道练习均配有纯 NumPy 零 GPU 确定性实现，入口位于 [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py)，底层算法核拆分为 [`flow_matching_dit.py`](../codes/chapters/ch08/core/flow_matching_dit.py) 与 [`av_sync_sam_audio.py`](../codes/chapters/ch08/core/av_sync_sam_audio.py)，配套 6 段确定性试听音频由 [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) 生成。在仓库根目录运行以下命令即可一次性验证全部 16 组数值结果（总耗时低于 $0.1\ \mathrm{s}$）：

```bash
.venv/bin/python -m codes.chapters.ch08.chapter08_experiments
.venv/bin/python -m codes.chapters.ch08.examples.generate_ch08_audio --check
```

全部 16 道练习保留稳定编号（不破坏跨章锚点），并按**四阶渐进路线**编排。建议初学者先从第 1 阶纸笔热身题入手，再依次进入核心推导、零 GPU 实验与前沿挑战：

| 渐进阶梯 | 推荐题号 | 题型与耗时 | 核心训练目标与对应小节 |
|---|---|---|---|
| **第 1 阶：热身与直觉计算** | `E08-02`, `E08-05`, `E08-09`, `E08-12`, `E08-15` | `[热身 · 纸笔 5 分钟]` | $v$-预测低信噪比反演、Dual-CFG 收缩（§8.1）、音符帧碰撞（§8.2）、闭式 FAD/CLAP（指标盒 #3 / 附录 C §23.3）、SAM Audio 464d 拼图（§8.4） |
| **第 2 阶：核心推导与手算** | `E08-04`, `E08-08`, `E08-10`, `E08-13` | `[核心 · 纸笔推导]` | 时长条件消歧（§8.1）、全曲帧预算与节拍漂移（§8.2）、ITU-R 音画互相关（§8.3）、DAC-VAE 与 32 NFE（§8.4） |
| **第 3 阶：零 GPU 实验探究** | `E08-01`, `E08-03`, `E08-06`, `E08-07` | `[实验 · 零 GPU]` | AdaLN-Zero 零初始化雅可比、OT-CFM 曲率与中点法、掩码 ODE 重绘、REPA 球面梯度（§8.1） |
| **第 4 阶 ★：前沿音画分离挑战** | `E08-11`, `E08-14`, `E08-16` | `[挑战 ★ · 综合实验]` | 异构帧率缩放 RoPE 与 Audio Sink（§8.3）、SI-SDR 尺度不变性与守恒投影、Best-of-$k$ 重排（§8.4） |

<a id="e08-01"></a>

#### E08-01 `[实验 · 零 GPU]`：DiT AdaLN-Zero 零初始化恒等映射与非零调制

本题结合手算直觉与零 GPU 脚本检验式 (8-1)～(8-2) 的 AdaLN-Zero “恒等水阀”机制：

1. **纸笔热身**：不跑代码先手算，设单帧隐向量 $\mathbf{h} = (1.0, 3.0)^\top$，经无仿射层归一化得 $\bar{\mathbf{h}} = (-1.0, 1.0)^\top$。当 $\mathbf{W}_{\mathrm{mod}} = \mathbf{0}, \mathbf{b}_{\mathrm{mod}} = \mathbf{0}$ 时，说明为何式 (8-2) 对任意输入 $\mathbf{X}$ 恒满足 $\mathbf{Z} = \mathbf{X}$ 且雅可比矩阵 $\partial\mathbf{Z}/\partial\mathbf{X} = \mathbf{I}$。
2. **零 GPU 核验**：在 `chapter08_experiments.py` 中，脚本对 $4\times 8$ 随机潜序列 $\mathbf{X}$（种子 `801`）与 $\tau = 0.35$ 对应的 $16$ 维正弦时间步嵌入运行单个 AdaLN-Zero DiT 块。运行脚本核验零初始化输出误差、$2\times 4$ 切片中心有限差分雅可比误差，以及将调制权重改为标准差 `0.25` 后的条件位移 $\|\mathbf{Z} - \mathbf{X}\|_2$ 与门控范数 $\|\boldsymbol{\alpha}_1\|_2$。

<details>
<summary>💡 提示</summary>

把式 (8-1) 设为全零后，六路调制向量 $\boldsymbol{\gamma}_1, \boldsymbol{\beta}_1, \boldsymbol{\alpha}_1, \boldsymbol{\gamma}_2, \boldsymbol{\beta}_2, \boldsymbol{\alpha}_2$ 全部归零；式 (8-2) 中两条残差支路分别乘以 $\boldsymbol{\alpha}_1 = \mathbf{0}$ 与 $\boldsymbol{\alpha}_2 = \mathbf{0}$，不管自注意力或 FFN 内部算出什么，出口阀门都被彻底关闭！

</details>

<details>
<summary>🔑 关键一步</summary>

由式 (8-1)，$\mathbf{W}_{\mathrm{mod}} = \mathbf{0}$ 且 $\mathbf{b}_{\mathrm{mod}} = \mathbf{0}$ 推出六路调制向量恒为零。代入式 (8-2) 得 $\mathbf{Y} = \mathbf{X} + \mathbf{0} \odot \mathrm{Attn}(\mathbf{H}_1) = \mathbf{X}$，进而 $\mathbf{Z} = \mathbf{Y} + \mathbf{0} \odot \mathrm{FFN}(\mathbf{H}_2) = \mathbf{X}$，因此输入到输出的雅可比矩阵严格等于单位矩阵 $\mathbf{I}$。

</details>

<details>
<summary>✅ 最终答案</summary>

运行 `.venv/bin/python -m codes.chapters.ch08.chapter08_experiments` 查看 `E08-01`：

- 零初始化最大输出误差为精确 **`0.0`**，中心有限差分算得的 $8\times 8$ 雅可比矩阵相对 $\mathbf{I}_8$ 的最大偏差仅 **$1.4\times 10^{-10}$**；
- 切换为标准差 `0.25` 的随机非零调制权重后，门控阀门开启：$\|\boldsymbol{\alpha}_1\|_2 = \mathbf{0.410798}$，条件位移 $\|\mathbf{Z} - \mathbf{X}\|_2 = \mathbf{1.791313}$。

- **常见错误陷阱**：只把 $(\boldsymbol{\gamma}, \boldsymbol{\beta})$ 初始化为零却忘记把残差门控 $(\boldsymbol{\alpha}_1, \boldsymbol{\alpha}_2)$ 初始化为零，导致深层 DiT 起步时随机注意力输出直接注入残差流引发梯度失稳。
- **改参探究**：试在 `ch08/chapter08_experiments.py`（`_run_e08_01`）中把 `w_zero` 改成 `1.0` 标准差随机初始化并堆叠 24 层，观察输出方差如何逐层爆炸。

</details>

<a id="e08-02"></a>

#### E08-02 `[热身 · 纸笔]`：$v$-预测潜扩散的精确反演与极低信噪比稳健性

在余弦保方差调度 $\alpha_\tau = \sin(\frac{\pi}{2}\tau)$、$\sigma_\tau = \cos(\frac{\pi}{2}\tau)$ 下，取四维干净潜向量 $\mathbf{z}_1 = (1.2, -0.8, 0.5, -1.5)^\top$ 与噪声 $\boldsymbol{\epsilon} = (-0.4, 0.9, -1.1, 0.7)^\top$。

1. 在 $\tau \in \{0.05, 0.50, 0.95\}$ 处手算 $\alpha_\tau, \sigma_\tau$ 与对数信噪比 $\mathrm{SNR}(\tau) = 10\log_{10}(\alpha_\tau^2 / \sigma_\tau^2)$；
2. 利用式 (8-3)～(8-4) 对比极低信噪比 $\tau = 0.05$ 处 $\epsilon$-预测与 $v$-预测还原 $\hat{\mathbf{z}}_1$ 时的网络误差放大倍数。

<details>
<summary>💡 提示</summary>

当 $\tau = 0.05$ 时，弧度 $\frac{\pi}{2}\times 0.05 = 0.07854\ \mathrm{rad}$，小角度近似下 $\sin\theta \approx \theta \approx 0.0785$、$\cos\theta \approx 0.9969$；用 $\epsilon$-预测还原 $\mathbf{z}_1$ 时分母要除以极小的 $\alpha_\tau$，而 $v$-预测只乘以有界的 $\sigma_\tau \le 1$。

</details>

<details>
<summary>🔑 关键一步</summary>

- $\tau = 0.05$：$\alpha_{0.05} = \sin(0.025\pi) \approx 0.07846$，$\sigma_{0.05} \approx 0.99692$，$\mathrm{SNR} = 10\log_{10}(0.07846^2 / 0.99692^2) \approx \mathbf{-22.08\ \mathrm{dB}}$；
- $\tau = 0.50$：$\alpha_{0.50} = \sigma_{0.50} = \sqrt{2}/2$，$\mathrm{SNR} = 10\log_{10}(1) = \mathbf{0.0\ \mathrm{dB}}$；
- $\tau = 0.95$：由对称性 $\alpha_{0.95} = \sigma_{0.05}$，$\mathrm{SNR} \approx \mathbf{+22.08\ \mathrm{dB}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

按式 (8-4) 反演 $\hat{\mathbf{z}}_1 = \alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau$，脚本 `E08-02` 在三处测得最大重建误差仅为浮点精度 **$2.22\times 10^{-16}$**。

固定 $\mathbf{z}_\tau$，两种还原式分别给出 $\delta\hat{\mathbf{z}}_1=-(\sigma_\tau/\alpha_\tau)\delta\hat{\boldsymbol{\epsilon}}$ 与 $\delta\hat{\mathbf{z}}_1=-\sigma_\tau\delta\hat{\mathbf{v}}$。在 $\tau=0.05$ 处，绝对增益分别为 $12.7062$ 与 $0.9969$，二者之比才是 $1/\alpha_\tau\approx12.7455$，也等于整个分子受扰时的增益。到 $\tau=0.5$ 时噪声预测增益为 $1$。

- **常见错误陷阱**：误把 $\mathrm{SNR}(\tau)$ 算成 $10\log_{10}(\alpha_\tau / \sigma_\tau)$ 忘记对幅值系数平方，导致 dB 值恰好少算一半（错算为 $-11.04\ \mathrm{dB}$，而非 $-22.08\ \mathrm{dB}$）。
- **工程启示**。$v$ 预测的反演式在零信噪比端点没有除零奇点，训练稳定性还取决于优化器与网络。

</details>

<a id="e08-03"></a>

#### E08-03 `[实验 · 零 GPU]`：OT-CFM 直线流对比弯曲 VP 轨迹曲率与 ODE 截断误差

给定四维起点 $\mathbf{z}_0 = (1.0, 0.0, -0.8, 0.6)^\top$ 与终点 $\mathbf{z}_1 = (-0.5, 1.2, 0.9, -0.4)^\top$，对比式 (8-5) 的 OT-CFM 直线流与三角弯曲 VP 轨迹 $\mathbf{z}_*(\tau) = \cos(\frac{\pi}{2}\tau)\mathbf{z}_0 + \sin(\frac{\pi}{2}\tau)\mathbf{z}_1$。求解时用速度场 $\mathbf{v}(\mathbf{z},\tau)=\dot{\mathbf{z}}_*(\tau)+0.35(\mathbf{z}-\mathbf{z}_*(\tau))$。反馈项在轨迹上为零，偏离时放大误差。

1. 先按式 (8-6) 纸笔判断：为何本题匀速直线插值的曲折度 $\rho_{\mathrm{len}}$ 恒等于 $1$、速度曲率 $S_{\mathrm{curv}}$ 恒等于 $0$，且 1 步 Euler 误差为零？
2. 运行实验脚本核验两种路径的曲折度、速度曲率，以及 Euler 与二阶中点法（RK2）在 $1, 4, 16$ 步下的终点 $L_2$ 误差。

<details>
<summary>💡 提示</summary>

对于直线插值 $\mathbf{z}_\tau = (1-\tau)\mathbf{z}_0 + \tau\mathbf{z}_1$，导数 $\dot{\mathbf{z}}_\tau = \mathbf{z}_1 - \mathbf{z}_0$ 是与 $\tau$ 无关的常向量，积分弧长精确等于起终点弦长，一阶 Euler 沿常速度走一步 $\mathbf{z}_0 + 1 \cdot (\mathbf{z}_1 - \mathbf{z}_0) = \mathbf{z}_1$ 刚好一步到站。

</details>

<details>
<summary>🔑 关键一步</summary>

因 $\dot{\mathbf{z}}_\tau \equiv \mathbf{z}_1 - \mathbf{z}_0$ 为常数，代入式 (8-6) 得 $\rho_{\mathrm{len}} = \|\mathbf{z}_1 - \mathbf{z}_0\|_2 / \|\mathbf{z}_1 - \mathbf{z}_0\|_2 = \mathbf{1}$，$S_{\mathrm{curv}} = \int_0^1 \|\mathbf{0}\|_2^2\,\mathrm{d}\tau = \mathbf{0}$，故单步 Euler 误差严格为 $0.0$。

</details>

<details>
<summary>✅ 最终答案</summary>

**Step 2 · 零 GPU 数值对比**（运行脚本核验 `E08-03`）：弯曲 VP 轨迹的曲折度升至 **`1.026693`**、速度曲率达 **`0.462397`**。其在不同求解器与步数下的终点 $L_2$ 误差如下：

| 求解器与步数 | 弯曲 VP 终点 $L_2$ 误差 | 收敛特征 |
|---|---|---|
| 4 步 Euler（一阶） | $0.289519$ | 沿切线外飘，截断误差大（呼应图 41(a)） |
| 4 步中点法（二阶） | $0.020367$ | 较同步数 Euler 误差缩小 **`14.2×`** |
| 16 步中点法（二阶） | $0.001392$ | 步数增 $4\times$，误差压低约 **`14.6×`**（贴近 $O(h^2)$） |

- **换参自检**。去掉反馈项，曲线本身不变，4 步 Euler 与 4 步中点法的误差变为 `0.254954` 与 `0.017771`。可见比较少步求解器时，除了端点和精确轨迹，还要指定偏离轨迹后的速度场。
- **计算预算**。中点法每步调用两次速度场，4 步需要 8 次前向评估，Euler 只需 4 次。比较速度时要把调用次数一并列出。

</details>

<a id="e08-04"></a>

#### E08-04 `[核心 · 推导]`：Stable Audio 时长条件嵌入的乐曲段落位置消歧

利用 $32$ 维 Stable Audio 风格傅里叶时长条件编码器（最大参考时长 $512\ \mathrm{s}$），编码四段时长均为 $10\ \mathrm{s}$ 的窗口：长曲前奏 $(0, 180)$、副歌 $(60, 180)$、尾奏 $(170, 180)$，以及独立短音效 $(0, 10)$。

1. 先手算四个窗口的归一化起始进度 $t_{\mathrm{start}}/t_{\mathrm{total}}$ 与归一化结束进度 $(t_{\mathrm{start}} + 10)/t_{\mathrm{total}}$；
2. 运行实验脚本核对两两嵌入余弦相似度，解释为何同样是 $10\ \mathrm{s}$ 切片，模型不会把长曲前奏误生成为急停短音效。

<details>
<summary>💡 提示</summary>

“前奏 `(0, 180)`”和“独立短音效 `(0, 10)`”的起点都是 `0 s`，但前者只占全曲的 `5.6%`，后者在 `10 s` 处就已经到达 `100%` 曲终——结束进度的巨大落差让 DiT 立刻知道要不要在第 10 秒收尾。

</details>

<details>
<summary>🔑 关键一步</summary>

- 长曲前奏 $(0, 180)$：起点进度 $0$，结束进度 $10 / 180 \approx \mathbf{0.0556}$；
- 长曲副歌 $(60, 180)$：起点进度 $60 / 180 = 0.3333$，结束进度 $70 / 180 \approx \mathbf{0.3889}$；
- 长曲尾奏 $(170, 180)$：起点进度 $170 / 180 \approx 0.9444$，结束进度 $180 / 180 = \mathbf{1.0000}$；
- 独立短音效 $(0, 10)$：起点进度 $0$，结束进度 $10 / 10 = \mathbf{1.0000}$。

</details>

<details>
<summary>✅ 最终答案</summary>

**Step 2 · 零 GPU 余弦区分度核验**（运行脚本 `E08-04`）：三对 $10\ \mathrm{s}$ 窗口的嵌入余弦显著分离——前奏对比尾奏仅 **`0.3009`**，前奏对比独立短音效为 **`0.4950`**，副歌对比尾奏低至 **`0.0614`**。

- **常见错误陷阱**：在推理生成 30 s 音效时错误地把 `seconds_total` 设为 `180 s`，导致模型误以为这只是长曲前奏而一直铺垫、听不到完整尾音收束。
- **工程启示**：显式注入起止时间坐标，让定长窗口 DiT 彻底摆脱随机裁剪导致的拦腰截断。

</details>

<a id="e08-05"></a>

#### E08-05 `[热身 · 纸笔]`：Dual-CFG 速度分解、精确收缩与帕累托削波悬崖

设四维无条件与双条件速度向量分别为 $\mathbf{v}(\varnothing, \varnothing) = (0.2, -0.1, 0.15, 0.05)^\top$、$\mathbf{v}(\mathbf{c}_1, \varnothing) = (0.8, 0.3, 0.15, -0.05)^\top$ 与 $\mathbf{v}(\mathbf{c}_1, \mathbf{c}_2) = (0.9, 0.4, 0.85, 0.55)^\top$。

1. 先手算两条条件增量向量 $\Delta\mathbf{v}_1$ 与 $\Delta\mathbf{v}_2$，并代数验证式 (8-7) 在 $w_1 = w_2 = 4.0$ 时精确收缩为单 CFG、在 $w_1 = w_2 = 1.0$ 时恢复无引导速度，同时写出相对单 CFG 的单步 NFE 倍数；
2. 固定 $w_1 = 3.0$、截断半径 $R_{\mathrm{clip}} = 3.5$，计算 $w_2 \in \{1.0, 3.0, 6.0, 10.0\}$ 时合成速度向量模长 $\|\tilde{\mathbf{v}}\|_2$ 超出 $3.5$ 的削波溢出量 $\max(0, \|\tilde{\mathbf{v}}\|_2 - 3.5)$。

<details>
<summary>💡 提示</summary>

把 $\Delta\mathbf{v}_1 = \mathbf{v}(\mathbf{c}_1, \varnothing) - \mathbf{v}(\varnothing, \varnothing)$ 和 $\Delta\mathbf{v}_2 = \mathbf{v}(\mathbf{c}_1, \mathbf{c}_2) - \mathbf{v}(\mathbf{c}_1, \varnothing)$ 算出来之后，你会发现 $\Delta\mathbf{v}_1$ 几乎只动前两维、$\Delta\mathbf{v}_2$ 几乎只动后两维——算出合成向量 $\tilde{\mathbf{v}}$ 的欧氏模长再减 $3.5$ 就是削波失真！

</details>

<details>
<summary>🔑 关键一步</summary>

先算两条增量 $\Delta\mathbf{v}_1 = (0.6, 0.4, 0.0, -0.1)^\top$ 与 $\Delta\mathbf{v}_2 = (0.1, 0.1, 0.7, 0.6)^\top$。当 $w_1 = w_2 = w_{\mathrm{cfg}}$ 时，式 (8-7) 中两项中间速度 $\mathbf{v}(\mathbf{c}_1,\varnothing)$ 精确抵消，收缩为单 CFG（脚本误差 $4.44\times 10^{-16}$）；取 $w_{\mathrm{cfg}} = 1$ 恢复 $\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2)$。

因每步需算 3 路前向而非 2 路，Dual-CFG 的单步 NFE 开销为单 CFG 的 **$3/2 = 1.5$ 倍**。

</details>

<details>
<summary>✅ 最终答案</summary>

固定 $w_1 = 3.0$，基底 $\mathbf{v}_0 + 3\Delta\mathbf{v}_1 = (2.0, 1.1, 0.15, -0.25)^\top$：

| 第二模态权重 $w_2$ | 合成向量 $\tilde{\mathbf{v}}$ | 模长 $\|\tilde{\mathbf{v}}\|_2$ | 超出半径 `3.5` 的削波失真 |
|---|---|---|---|
| $1.0$ | $(2.1, 1.2, 0.85, 0.35)^\top$ | $2.5875$ | **`0.000000`** |
| $3.0$ | $(2.3, 1.4, 2.25, 1.55)^\top$ | $3.8360$ | **`0.336014`** |
| $6.0$ | $(2.6, 1.7, 4.35, 3.35)^\top$ | $6.3083$ | **`2.808328`** |
| $10.0$ | $(3.0, 2.1, 7.15, 5.75)^\top$ | $9.8790$ | **`6.379018`** |

- **常见错误陷阱**：误把 Dual-CFG 当成在 DiT 某层交叉注意力内部做加权——请回看图 113 阶段 ③，它是在整张网络块外对 3 次完整前向速度场做线性外推。
- **工程启示**：引导强度推至 `6～10` 会迅速冲破 VAE 流形半径触发过饱和削波，须参照图 40(a) 将 $w_1 + w_2$ 控在警戒线以内。

</details>

<a id="e08-06"></a>

#### E08-06 `[实验 · 零 GPU]`：掩码 ODE 音频局部修复（Inpainting / DAW Repainting）

在 `chapter08_experiments.py` 中，脚本构造 $32$ 帧、$6$ 通道平滑正弦潜序列 $\mathbf{z}_{\mathrm{known}}$，掩蔽中部 $12$ 帧区间 $[10, 22)$，在初始高斯噪声（种子 `806`）上执行 $16$ 步中点法掩码 ODE 修复，遵循式 (8-8) 在每步将保留区钳位在带噪直线桥上，并用仅依赖可见边界第 9、22 帧线性插值目标 $h$ 的线性松弛速度场 $v(z,\tau)=h-z$ 驱动修复。

1. 结合 §8.1.3 回答：为什么保留区必须钳位在 $(1-\tau)\mathbf{z}_0 + \tau\mathbf{z}_{\mathrm{known}}$ 上，而不是直接填干净的 $\mathbf{z}_{\mathrm{known}}$？
2. 运行脚本比较保留区误差、积分与修复 RMSE，以及第 9 帧到第 10 帧的接缝跳变。

<details>
<summary>💡 提示</summary>

流匹配 DiT 在流时间 $\tau$ 处期望看到的整段输入拥有统一的信噪比水位；把已知区也按相同 $\tau$ 加噪到直线桥上，既保证 $\tau = 1$ 终点精确归位，又避免了中间步的信噪比悬崖。

</details>

<details>
<summary>🔑 关键一步</summary>

钳位自检可以使用已知终点。真正试修时先抹掉隐藏区，在第 9、22 帧间等距线性插值得到 $h$。逐分量求解 $dz/d\tau=h-z$，由 $d[e^\tau(z-h)]/d\tau=0$ 得 $z(1)=h+(z_0-h)/e$。令 $h=1,z_0=0$，一、二步欧拉法分别给出 $1$ 和 $0.75$。

</details>

<details>
<summary>✅ 最终答案</summary>

**Step 2 · 误差比较**。`E08-06` 中 20 帧保留区最大误差为零。隐藏区 16 步中点法相对解析解的 RMSE 为 $0.000303$，相对隐藏真值却为 $0.694878$。接缝跳变 $\|\mathbf{z}[10]-\mathbf{z}[9]\|_2$ 从零截断的 $1.5171$ 降至 $1.4831$，仅衡量潜向量变化。

- **常见错误陷阱**：若速度场直接读取隐藏真值，几乎完美的恢复也无法证明能修补缺失数据。
- **改参探究**。两步欧拉法的积分 RMSE 增至 $0.142189$，修复 RMSE 反降至 $0.584875$。试解释积分偏差如何部分抵消模型偏差。

</details>

<a id="e08-07"></a>

#### E08-07 `[实验 · 零 GPU]`：REPA 中间层表征对齐损失与解析梯度验算

在 `chapter08_experiments.py` 中，脚本构造 $24\times 10$ 的 DiT 中间隐状态与 $24\times 8$ 的冻结 SSL 教师表征，经线性投影 $\mathbf{W}_{\mathrm{proj}} \in \mathbb{R}^{8\times 10}$（种子 `807`）计算式 (8-9) 的逐帧负余弦对齐损失。

1. 类比第 7 章式 (7-5) 的超球面梯度，说明为何式 (8-9) 对投影向量 $\mathbf{p}_t = h_\phi(\mathbf{h}_t^{(l)})$ 的梯度同样严格垂直于 $\hat{\mathbf{p}}_t$？
2. 运行实验脚本核验权重分量 `(2, 5)` 的解析梯度与中心有限差分（$\epsilon = 10^{-6}$）误差，以及 $60$ 步步长 `0.5` 梯度下降前后的平均余弦对齐度。

<details>
<summary>💡 提示</summary>

负余弦损失只看 $\mathbf{p}_t$ 与教师向量 $\mathbf{y}_t^*$ 的夹角、与 $\|\mathbf{p}_t\|_2$ 无关，因此求导后必然出现切空间投影项 $-\left(\hat{\mathbf{y}}_t^* - \cos_t\,\hat{\mathbf{p}}_t\right) / (T\|\mathbf{p}_t\|_2)$。

</details>

<details>
<summary>🔑 关键一步</summary>

记 $\hat{\mathbf{p}}_t = \mathbf{p}_t / \|\mathbf{p}_t\|_2$、$\cos_t = \hat{\mathbf{p}}_t^\top\hat{\mathbf{y}}_t^*$，对单帧 $-\cos_t$ 求导得 $-\frac{1}{\|\mathbf{p}_t\|_2}(\hat{\mathbf{y}}_t^* - \cos_t\,\hat{\mathbf{p}}_t)$。将其与 $\hat{\mathbf{p}}_t$ 做内积得 $-\frac{1}{\|\mathbf{p}_t\|_2}(\cos_t - \cos_t) = 0$，只旋转特征方向靠近冻结教师，不拉扯模长。

</details>

<details>
<summary>✅ 最终答案</summary>

**Step 2 · 零 GPU 核验**。`E08-07` 的 `(2, 5)` 分量中心差分误差约 $1.14\times10^{-11}$。固定种子 807、学习率 0.5，60 步后 24 帧平均余弦由 0.041993 增至 0.584331。跟踪模式记录了 16 次回落，最大一次在第 53～54 步（由 0.582974 降至 0.556709）；这是因为单位球面余弦梯度中的 $1/\|\mathbf{p}_t\|_2$ 因子会随投影模长波动放大局部曲率，使固定大步长 `lr = 0.5` 产生越冲振荡。

- **常见错误陷阱**：把 REPA 损失加在 DiT 最末层而非早中层——最末层必须保留纯噪声/速度预测能力，强行拉向语义教师会损害波形高频细节（图 113 阶段 ③ 与图 41(b) 均从中间层引出）。
- **工程启示**：REPA 以低成本把冻结 MERT/ATST 教师的声学语义注入中间层，体现图 41(b) 示意曲线所示的收敛加速趋势（该图为教学示意，非实测）。

</details>

<a id="e08-08"></a>

#### E08-08 `[核心 · 推导]`：四分钟全曲 token 预算与 96 小节节拍漂移仿真

设一首 $D = 240\ \mathrm{s}$（4 分钟）、$120\ \mathrm{BPM}$ 的 $4/4$ 拍歌曲：

1. 按式 (8-10) 手算四类方案的全曲序列规模：MusicGen（$50\ \mathrm{Hz}$、4 码本）、Stable Audio 2（$21.5\ \mathrm{Hz}$）、HeartCodec（$12.5\ \mathrm{Hz}$）与 DiffRhythm 2（$5\ \mathrm{Hz}$）；
2. 按式 (8-11) 手算开环自回归在第 $b = 96$ 小节（96 小节 $= 192\ \mathrm{s}$ 主体乐段）处的理论 RMS 节拍误差，其中每小节偏置 $\mu_{\mathrm{bias}} = 2.5\ \mathrm{ms}$、随机抖动 $\sigma_{\mathrm{jit}} = 14.0\ \mathrm{ms}$；再与脚本中 8 小节周期锚点、混合 LM+DiT（$\sigma_{\mathrm{hyb}} = 12.0\ \mathrm{ms}$）的蒙特卡洛实测对照。

<details>
<summary>💡 提示</summary>

先把总秒数 `240` 乘以各自帧率（MusicGen 再乘 4 个码本）；第 2 问中，系统偏置平方项 $b^2\mu_{\mathrm{bias}}^2$ 随小节数呈**平方增长**，而随机方差项 $b\sigma_{\mathrm{jit}}^2$ 仅呈线性增长——到第 96 小节时，小小的 `2.5 ms` 系统偏置已占据总误差的四分之三以上！

</details>

<details>
<summary>🔑 关键一步</summary>

- MusicGen：$240 \times 50 \times 4 = \mathbf{48{,}000}$ 码元；
- Stable Audio 2：$240 \times 21.5 = \mathbf{5{,}160}$ 帧；
- HeartCodec：$240 \times 12.5 = \mathbf{3{,}000}$ 帧；
- DiffRhythm 2：$240 \times 5.0 = \mathbf{1{,}200}$ 帧（较 MusicGen 缩减 **`40×`**）。

</details>

<details>
<summary>✅ 最终答案</summary>

代入式 (8-11) 计算理论 RMS 漂移：

$$
\mathrm{RMS}_{\mathrm{AR}}(96) = \sqrt{(96 \times 2.5)^2 + 96 \times 14.0^2} = \sqrt{57{,}600 + 18{,}816} = \sqrt{76{,}416} \approx \mathbf{276.43\ \mathrm{ms}}.
$$

运行脚本核验 `E08-08`：64 次蒙特卡洛测得开环 AR 漂移 **`262.61 ms`**（在 120 BPM 下半拍为 `250 ms`，已严重抢拍脱轨），每 8 小节重设锚点压低至 **`24.78 ms`**，全局网格混合 LM+DiT 稳定在 **`12.33 ms`**（缩小超 `21×`）。

- **常见错误陷阱**：误算为 $96 \times (2.5 + 14.0)$ 或忘记对 $b\mu_{\mathrm{bias}}$ 先乘 $b$ 再平方——均值漂移线性叠加，而独立随机抖动是方差相加（标准差按 $\sqrt{b}$ 增长）。
- **工程启示**：全局时间蓝图 + 低帧率流匹配 DiT 同时解决 40 倍算力瓶颈与长曲结构漂移（呼应图 42）。

</details>

<a id="e08-09"></a>

#### E08-09 `[热身 · 纸笔]`：符号乐谱精确音程对比 12.5 Hz 低帧率高速音符坍缩

一首 $160\ \mathrm{BPM}$ 的快节奏乐曲包含连续 $8$ 个三十二分音符跑句。

1. 手算四分音符、十六分音符与三十二分音符的起始时间间隔（IOI，单位 ms）；
2. 将这 $8$ 个音符的起始时刻映射到 $12.5\ \mathrm{Hz}$（每帧 $80.0\ \mathrm{ms}$）离散网格上，数出落入的独立帧槽数并计算碰撞坍缩率，再与符号 MIDI 对 C 大三和弦（编号 `60, 64, 67`）的半音程编码对照。

<details>
<summary>💡 提示</summary>

1 分钟 = `60,000 ms`，除以 `160 BPM` 得每拍（四分音符）`375 ms`；十六分音符是 1 拍拆 4 份，三十二分音符是 1 拍拆 8 份；然后把第 $k = 0,1,\dots,7$ 个音符的时刻 $k \times \mathrm{IOI}_{32}$ 除以 `80 ms` 向下取整，看出现了几个不同的整数！

</details>

<details>
<summary>🔑 关键一步</summary>

四分音符时长为 $60{,}000 / 160 = \mathbf{375.0\ \mathrm{ms}}$；十六分音符 $\mathrm{IOI}_{16} = 375.0 / 4 = \mathbf{93.75\ \mathrm{ms}}$；三十二分音符 $\mathrm{IOI}_{32} = 375.0 / 8 = \mathbf{46.875\ \mathrm{ms}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

$12.5\ \mathrm{Hz}$ 单帧步长 $1{,}000 / 12.5 = 80.0\ \mathrm{ms}$。将 8 个起始时刻除以 `80.0` 并向下取整：

- 时刻（ms）：`0, 46.875, 93.75, 140.625, 187.5, 234.375, 281.25, 328.125`；
- 对应帧号：`0, 0, 1, 1, 2, 2, 3, 4` —— 仅命中 **`5`** 个独立帧槽，3 对音符发生双音同帧碰撞！
- 碰撞坍缩率为 $(8 - 5) / 8 = \mathbf{0.375}$（**`37.5%`**）。反观符号 MIDI，C 大三和弦 `(60, 64, 67)` 精确无损记录半音程 `[4, 7]`（`400 / 700` 音分）且不受采样帧率制约。

- **常见错误陷阱**：误把三十二分音符当成 `375 / 32` 来算——`4/4` 拍里 1 拍是**四分音符**不是全音符，所以三十二分音符是四分音符的 $1/8$。
- **工程启示**：专业乐理理解与快速华彩配器宜采用“符号总谱 + 连续音频”双流互补（如 YuE2、StepAudio 3 Music）。

</details>

<a id="e08-10"></a>

#### E08-10 `[核心 · 推导]`：音画互相关起始点 DeSync 估计与统一 ITU-R 非对称窗口

按全书统一的 **ITU-R BT.1359 符号约定**，式 (8-12) 与图 43 规定 $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \in [-125, +45]\ \mathrm{ms}$，**负值 = 声滞后、正值 = 声超前**。在 $100\ \mathrm{Hz}$ 网格（$3.0\ \mathrm{s}$）上构造 4 个宽 $15\ \mathrm{ms}$ 的高斯视觉撞击包络（位于 `0.50, 1.15, 1.80, 2.35 s`），并注入 6 组已知偏移：

- **ITU-R 统一符号 $\Delta_{\mathrm{AV}}$**：`{+80, +30, 0, -40, -120, -200} ms`。注：在脚本 `chapter08_experiments.py` 中，滞后参数写为 `test_lags_ms = (-80, -30, 0, +40, +120, +200)`，满足 $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}$。

1. 不跑脚本先按式 (8-12) 逐一判定上述 6 组偏移哪些合格、哪些越界穿帮；
2. 运行实验脚本按式 (8-14)～(8-15) 核验互相关加三点抛物线细化的最大估计误差。

<details>
<summary>💡 提示</summary>

牢记统一口诀：**负值 = 声滞后（放宽至 `-125 ms`），正值 = 声超前（严卡在 `+45 ms`）**。例如 `+80 ms` 是声音比画面早响 80 ms，早就撞穿 `+45 ms` 红线；而 `-120 ms` 是声音晚响 120 ms，勉强贴在 `-125 ms` 边缘内！

</details>

<details>
<summary>🔑 关键一步</summary>

对照式 (8-12) 安全窗 `[-125, +45] ms`：

- **落入安全窗（合格）**：`+30 ms`（声超前 30 ms）、`0 ms`、`-40 ms`（声滞后 40 ms）与 `-120 ms`（声滞后 120 ms，紧贴 `-125 ms` 红线）；
- **越界穿帮（不合格）**：**`+80 ms`**（声超前 80 ms > `+45 ms`，违背物理因果）与 **`-200 ms`**（声滞后 200 ms < `-125 ms`，明显拖拍脱节）。

</details>

<details>
<summary>✅ 最终答案</summary>

**Step 2 · 零 GPU 亚帧抛物线核验**（运行脚本 `E08-10`）：互相关先以 `10 ms` 粗网格锁定整数峰 $k^*$，再按式 (8-15) 三点抛物线内插亚帧偏移 $\delta^*$，全部 6 组延迟的最大估计绝对误差仅 **`0.0112 ms`**。脚本中的 `human_tolerance_flags` 以滞后量 $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}$ 作为键名打印，合格集合与上述完全一致。

- **常见错误陷阱**：拿不带符号的绝对值 `|Δ_AV| < 100 ms` 做验收门槛，把严重早响穿帮的 `+80 ms` 放过，却误杀尚可容忍的 `-120 ms`。
- **工程启示**：跨模块对接音画延迟日志时，务必显式标注是 ITU-R 偏移 $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$ 还是滞后量 $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}$，杜绝符号反转事故。

</details>

<a id="e08-11"></a>

#### E08-11 `[挑战 ★ · 综合实验]`：★ 异构帧率缩放 RoPE 与流式音频汇聚 token（Audio Sink）

本题检验音画联合生成（§8.3.1 与 §8.3.3）的两项注意力稳定机制：

1. **Scaled RoPE 手算 + 核验**：视频帧率 $r_v = 25\ \mathrm{Hz}$，音频帧率 $r_a = 43.06640625\ \mathrm{Hz}$，头维 $64$（基数 $10{,}000$）。先按式 (8-16) 写出音频侧应乘以的缩放因子 $r_v / r_a$，再运行脚本对比未缩放与缩放 RoPE 在 $1.0\ \mathrm{s}$ 和 $3.5\ \mathrm{s}$ 的最大包裹相位误差。
2. **Audio Sink Token 核验**：在 `chapter08_experiments.py` 中，脚本对 $4$ 条查询向量与 $12$ 条弱相关噪声键（种子 `811`）对比无汇聚 token 与前置零旋转零值汇聚 token（键 $2.5\mathbf{1}$、值 $\mathbf{0}$）的输出噪声范数与汇聚吸收质量。

<details>
<summary>💡 提示</summary>

音频侧每过 1 秒走过 `43.0664` 格而视频只走 `25` 格；只要把音频旋转角速度放慢到原来的 `25 / 43.0664 ≈ 0.5805` 倍，两边在同一秒钟转过的总角度就恒相等！对于 Audio Sink，键点积够大即可在 Softmax 里抢走大部分权重，而 $\mathbf{v}_{\mathrm{sink}} = \mathbf{0}$ 让这些权重输出精确为零。

</details>

<details>
<summary>🔑 关键一步</summary>

音频侧频率缩放因子为 $r_v / r_a = 25 / 43.06640625 \approx \mathbf{0.5805}$。运行脚本核验 `E08-11`：未缩放 RoPE 在 $1.0\ \mathrm{s}$ 处最大包裹相位误差高达 **`3.0705 rad`**（逼近 $\pi$ 反相）；施加式 (8-16) 缩放后，$1.0\ \mathrm{s}$ 与 $3.5\ \mathrm{s}$ 的相位误差压低至 **$1.78\times 10^{-15}\ \mathrm{rad}$** 与 **$7.11\times 10^{-15}\ \mathrm{rad}$**（机器精度零漂移）。

</details>

<details>
<summary>✅ 最终答案</summary>

无汇聚 token 时，Softmax 被迫将 `100%` 权重全分给 12 个噪声键，输出噪声范数高达 **`2.0799`**；加入零旋转零值汇聚 token 后，汇聚槽自动吸走 **`74.08%`** 的冗余权重，输出噪声范数直降至 **`0.5390`**（降幅 `74.1%`）。

- **常见错误陷阱**：给 Audio Sink Token 也施加随时间增长的普通 RoPE——这会破坏其相对任意时间帧的恒定亲和度；必须使用单位矩阵 RoPE（零旋转）。
- **改参探究**：试把 `k_sink` 的幅度从 `2.5` 调低到 `0.5` 或调高到 `4.0`，观察吸收质量如何在“压不住底噪”与“误吞真实发声”之间权衡。

</details>

<a id="e08-12"></a>

#### E08-12 `[热身 · 纸笔]`：★ 最小操作指标盒 #3：闭式高斯 FAD 与 CLAP 余弦对齐

设两个四维对角高斯分布为 $\mathcal{N}\bigl(\mathbf{0}, \mathrm{diag}(1.0, 0.64, 0.25, 0.16)\bigr)$ 与 $\mathcal{N}\bigl((0.5, -0.3, 0.2, 0.1)^\top, \mathrm{diag}(1.44, 0.81, 0.36, 0.25)\bigr)$。

1. 利用对角协方差退化公式 $d_F^2 = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \sum_i (\sqrt{\sigma_{r,i}^2} - \sqrt{\sigma_{g,i}^2})^2$ 手算精确 FAD（完整 PSD 安全推导见 [附录 C §23.3](23_appendix-advanced-math.md#sec-23-3)）；
2. 计算音频嵌入 $\mathbf{e}_a = (0.8, 0.5, 0.2, -0.1)^\top$ 对匹配文本 $\mathbf{e}_{t+} = (0.75, 0.55, 0.25, -0.05)^\top$ 与错配文本 $\mathbf{e}_{t-} = (-0.4, 0.1, 0.7, 0.6)^\top$ 的 CLAP 余弦相似度。

<details>
<summary>💡 提示</summary>

四个对角方差都是漂亮完全平方数：`1.0, 0.64, 0.25, 0.16` 开根号是 `1.0, 0.8, 0.5, 0.4`；`1.44, 0.81, 0.36, 0.25` 开根号是 `1.2, 0.9, 0.6, 0.5`！两两标准差之差依次是 `0.2, 0.1, 0.1, 0.1`！

</details>

<details>
<summary>🔑 关键一步</summary>

- 均值平方差：$\|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 = 0.5^2 + (-0.3)^2 + 0.2^2 + 0.1^2 = 0.25 + 0.09 + 0.04 + 0.01 = \mathbf{0.39}$；
- 标准差平方差：$(1.0-1.2)^2 + (0.8-0.9)^2 + (0.5-0.6)^2 + (0.4-0.5)^2 = 0.04 + 0.01 + 0.01 + 0.01 = \mathbf{0.07}$；
- 合计 $d_F^2 = 0.39 + 0.07 = \mathbf{0.460000}$；脚本通用特征分解算法验证同分布误差与移位偏差均仅 $8.88\times 10^{-16}$。

</details>

<details>
<summary>✅ 最终答案</summary>

先算音频向量模长 $\|\mathbf{e}_a\|_2 = \sqrt{0.64 + 0.25 + 0.04 + 0.01} = \sqrt{0.94} \approx 0.9695$。

- 与匹配文本内积为 $0.93$，$\|\mathbf{e}_{t+}\|_2 = \sqrt{0.93} \approx 0.9644$，余弦得 $0.93 / (0.9695 \times 0.9644) \approx \mathbf{0.9947}$；
- 与错配文本内积为 $-0.19$，$\|\mathbf{e}_{t-}\|_2 = \sqrt{1.02} \approx 1.0100$，余弦得 **$-0.1940$**。
- **常见错误陷阱**：在对角 Fréchet 项中误将**方差**直接相减再平方，漏了对各维方差先开方取标准差。

</details>

<a id="e08-13"></a>

#### E08-13 `[核心 · 推导]`：★ Meta SAM Audio DAC-VAE 双轨打包与 16 步中点 ODE 精度

核验 Meta SAM Audio 的声学潜空间规格：原始采样率 $48\ \mathrm{kHz}$、潜帧率 $25\ \mathrm{Hz}$、目标与残余双轨各 $128$ 通道。

1. **纸笔核算**：求 DAC-VAE 时间压缩比、单帧物理时长（ms）、$1.0\ \mathrm{s}$ 双轨拼接潜张量形状，以及不启用 CFG 时 $16$ 步二阶中点 ODE（每步 2 个子步）的总前向评估次数（NFE）；若叠默认 `Best-of-8` 重排，总 NFE 是多少？
2. **零 GPU 核验**：运行脚本比较 $4$ 步 Euler 与 $16$ 步中点法（均无 CFG）的潜空间 RMSE 差距。

<details>
<summary>💡 提示</summary>

时间压缩比 = 采样率 / 潜帧率；中点 ODE 每步要算起点斜率和中点斜率共 2 次评估，而 SAM Audio 推理不启用 CFG，所以单条候选总 NFE = `步数 × 2`。

</details>

<details>
<summary>🔑 关键一步</summary>

- 时间压缩比：$48{,}000 / 25 = \mathbf{1{,}920\times}$，单帧时长 $1{,}000 / 25 = \mathbf{40.0\ \mathrm{ms}}$；
- $1.0\ \mathrm{s}$ 共 25 帧，双轨 `[25, 128]` 沿通道维拼接得形状 **`(25, 256)`**（解包误差严格 `0.0`）；
- 单条 16 步中点候选耗费 $16 \times 2 = \mathbf{32\ \mathrm{NFE}}$（无 CFG）；叠加默认 `k = 8` 并行候选重排，总算力达 $8 \times 32 = \mathbf{256\ \mathrm{NFE}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

**Step 2 · 零 GPU 采样精度对照**（运行脚本 `E08-13`）：4 步 Euler 潜空间 RMSE 为 **`0.021608`**，而 16 步中点法压低至 **`0.000571`**（精度提升 **`37.8×`**）。

- **常见错误陷阱**：误把 16 步中点法算成 `16 NFE`，漏掉二阶中点法每步内部需要 2 次速度场评估的因子；也不要误把无 CFG 的 SAM Audio 额外乘以 CFG 的 `× 2` 因子。
- **工程启示**：256 NFE 决定了 SAM Audio 定位为离线高精度后期工具，超低延迟实时降噪应转交第 18 章 §18.2 因果增强架构。

</details>

<a id="e08-14"></a>

#### E08-14 `[挑战 ★ · 综合实验]`：★ 双轨混音一致性投影与 SI-SDR 非零尺度不变性

在 `chapter08_experiments.py` 中，脚本在 $16\ \mathrm{kHz}$ 下构造 $2{,}048$ 样点合成混音 $\mathbf{x}_{\mathrm{mix}} = \mathbf{s}_{\mathrm{tgt}} + \mathbf{s}_{\mathrm{res}}$（种子 `814`），并给出带串音和幅度偏差的无约束估计。

1. **纸笔证明**：利用式 (8-21) 代数验证 $\tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}}$ 严格成立，并说明为什么式 (8-21) 恰好是满足守恒约束的最小二乘修改；
2. **零 GPU 核验**：运行脚本验证估计波形放大 $3.7\times$ 后的 SI-SDR 不变性误差，以及施加式 (8-21) 前后的相对混音误差与 SI-SDRi 净增益。

<details>
<summary>💡 提示</summary>

把 $\mathbf{e}_{\mathrm{cons}} = \mathbf{x}_{\mathrm{mix}} - (\hat{\mathbf{s}}_{\mathrm{tgt}} + \hat{\mathbf{s}}_{\mathrm{res}})$ 均分两半各加 $\frac{1}{2}\mathbf{e}_{\mathrm{cons}}$ 到两轨上，求和正好凑出整份 $\mathbf{e}_{\mathrm{cons}}$ 把缺口填平；且由柯西不等式 $a^2 + b^2 \ge \frac{1}{2}(a+b)^2$，均分修改的平方总代价最小！

</details>

<details>
<summary>🔑 关键一步</summary>

将式 (8-21) 两式相加，两个 $\frac{1}{2}\mathbf{e}_{\mathrm{cons}}$ 合并为 $\mathbf{e}_{\mathrm{cons}} = \mathbf{x}_{\mathrm{mix}} - \hat{\mathbf{s}}_{\mathrm{tgt}} - \hat{\mathbf{s}}_{\mathrm{res}}$，故 $\tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}}$ 严格成立。

记两轨修补量为 $\boldsymbol{\delta}_1, \boldsymbol{\delta}_2$ 且约束 $\boldsymbol{\delta}_1 + \boldsymbol{\delta}_2 = \mathbf{e}_{\mathrm{cons}}$，极小化平方代价 $\|\boldsymbol{\delta}_1\|_2^2 + \|\boldsymbol{\delta}_2\|_2^2$ 得唯一解 $\boldsymbol{\delta}_1 = \boldsymbol{\delta}_2 = \frac{1}{2}\mathbf{e}_{\mathrm{cons}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

**Step 2 · 零 GPU 守恒与尺度不变性核验**（运行脚本 `E08-14`）：波形放大 $3.7\times$ 后 SI-SDR 变化量为精确 **$0.0\ \mathrm{dB}$**；无约束双轨相对混音误差为 **`0.098479`**（`9.85%`），施加式 (8-21) 后骤降至 **$6.71\times 10^{-17}$**（机器零），同时目标轨 SI-SDR 由输入混音的 `1.007 dB` 跃升至 **`16.618 dB`**（净增益 **`SI-SDRi = +15.611 dB`**）。

- **常见错误陷阱（极性检查）**：取 $c=-1$，投影系数变为 $-\alpha^*$。例如式 (8-19) 中参考为 $[1,0]$、估计为 $[2,1]$，反相使系数从 $2$ 变为 $-2$，能量比仍为 $4$。SI-SDR 检不出这次反相，混音时相关分量却可能抵消。若 $c=0$，原式为 $0/0$，程序约定返回 $-\infty$。
- **混音检查**。式 (8-21) 保证两轨相加还原原混音。若给一轨加上任意波形、给另一轨减去同一波形，总和仍然正确，因此还需分别检查单轨失真。

</details>

<a id="e08-15"></a>

#### E08-15 `[热身 · 纸笔]`：★ SAM Audio 帧级时间跨度锚点与多模态通道拼接

一段 $3.0\ \mathrm{s}$ 音频经 $25\ \mathrm{Hz}$ DAC-VAE 编码后，用户标注目标声音在 $[0.4, 1.0]\ \mathrm{s}$ 与 $[1.8, 2.4]\ \mathrm{s}$ 两段区间内活跃，时间跨度锚点嵌入维度为 $16$。

1. 手算全段总帧数、两段区间的活跃帧数与活跃帧占比；
2. 若与 $256$ 维噪声双轨潜变量、$128$ 维混音潜变量及 $64$ 维视觉掩码特征按通道拼接，求 DiT 入口单帧总通道宽度，并简述为何文本提示不走通道拼接。

<details>
<summary>💡 提示</summary>

`25 Hz` 意味着每秒 25 帧，直接用秒数乘以 `25` 即可算清帧数；再按图 115 阶段 ② 的四个并排方块把通道宽度加总即可。

</details>

<details>
<summary>🔑 关键一步</summary>

总帧数 $T = 3.0 \times 25 = \mathbf{75}$ 帧；每段活跃区间时长 $0.6\ \mathrm{s}$，含 $0.6 \times 25 = 15$ 帧，两段合计活跃 **`30`** 帧，占比 $30 / 75 = \mathbf{0.4000}$（`40.0%`）。

</details>

<details>
<summary>✅ 最终答案</summary>

$$
C_{\mathrm{in}} = 256 + 128 + 64 + 16 = \mathbf{464}.
$$

上述四路特征均在 `25 Hz` 时间轴上与音频逐帧严格对齐，可直接沿通道维拼接；而自然语言文本提示（T5 token 序列）长度可变、与音频不存在逐帧一一对应关系，因此必须改走每层 DiT 的专用 Cross-Attention 注入。

- **常见错误陷阱**：误把双轨潜变量当成单轨 `128` 维导致总宽度少算 `128`（错算为 `336`）——SAM Audio 联合生成 `[tgt || res]` 占 `256` 维！
- **工程启示**：这一“帧对齐走拼接、变长语义走交叉注意力”的规则几乎通用于所有现代音频/视频多模态 DiT。

</details>

<a id="e08-16"></a>

#### E08-16 `[挑战 ★ · 综合实验]`：★ 测试时 Best-of-$k$ 重排收益与裁判失配失效边界

在 `chapter08_experiments.py` 的 $60$ 次重复采样仿真（种子 `816`）中，候选真实质量服从 $Q \sim \mathcal{N}(10.0, 2.5^2)\ \mathrm{dB}$，比较等权校准裁判（CLAP + SAJ，与真实质量强正相关）在 $k \in \{1, 2, 4, 8\}$ 下的平均真实 SI-SDR 增益，以及 $k = 8$ 时完全无关随机裁判（$\rho = 0$）的表现。

1. 先按式 (8-22) 解析预测：当代理裁判与真实听感完全无关（$\rho = 0$）时，期望重排收益 $\Delta Q_{\mathrm{Bo}k}$ 应为多少？
2. 运行实验脚本记录四档 $k$ 的重排增益与随机裁判结果，解释为何图 44(b) 与工程默认均选 `k = 8` 而非无止境增大 $k$。

<details>
<summary>💡 提示</summary>

把 $\rho = 0$ 代入式 (8-22) $\Delta Q_{\mathrm{Bo}k} \approx \rho\,\sigma_Q\,\mathbb{E}[\max_{1\le j \le k} Z_j]$，结果立刻归零！同时，标准正态最大值期望 $\mathbb{E}[\max Z_j]$ 仅按 $\sqrt{2\ln k}$ 缓慢增长，但推理算力却随 $k$ 线性翻倍！

</details>

<details>
<summary>🔑 关键一步</summary>

由式 (8-22)，当 $\rho = 0$ 时理论期望增益为精确 **`0.0 dB`**，任何非零数字都只是有限试验次数（60 次）下的零均值随机涨落。

</details>

<details>
<summary>✅ 最终答案</summary>

**Step 2 · 零 GPU 校准裁判 vs. 失配裁判核验**（运行脚本 `E08-16`）：

| 候选采样数 $k$ | 校准 CLAP+SAJ 重排增益 | 边际收益规律 |
|---|---|---|
| $1$ | $+0.000\ \mathrm{dB}$ | 单样本基线 |
| $2$ | $+1.459\ \mathrm{dB}$ | 算力翻倍即获大幅跃升 |
| $4$ | $+2.064\ \mathrm{dB}$ | 持续提升，但单倍增量缩至 `+0.605 dB` |
| $8$ | $+2.902\ \mathrm{dB}$ | 逼近对数边际拐点（呼应图 44(b) `Best-of-8`） |

而无关随机裁判（$\rho = 0$）在 $k = 8$、耗费 `256 NFE` 后平均收益坍缩至仅 **`+0.291 dB`** 的噪声涨落。

- **常见错误陷阱**：误以为只要不断加倍采样数 $k$ 就能线性拉高分离质量——极值分布的期望仅呈次线性 $\sim\sqrt{2\ln k}$ 增长，在 `k = 8` 之后算力翻倍（`256 → 512 NFE`）换来的增益往往不足 `0.6 dB`。
- **改参探究**：在代码中把 `saj_s` 的噪声标准差从 `0.06` 增大到 `0.80`（模拟分布外弱裁判），观察 `Best-of-8` 增益如何迅速缩水。

</details>

---

## 延伸阅读与核心文献

1. Kreuk, F., Synnaeve, G., Polyak, A., et al. (2022). *AudioGen: Textually Guided Audio Generation*. `arXiv:2209.15352`.
2. Liu, H., Chen, Z., Yuan, Y., et al. (2023). *AudioLDM: Text-to-Audio Generation with Latent Diffusion Models*. `arXiv:2301.12503`.
3. Liu, H., Yuan, Y., Liu, X., et al. (2023). *AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining*. `arXiv:2308.05734`.
4. Ghosal, D., Majumder, N., Mehrish, A., & Poria, S. (2023). *Text-to-Audio Generation using Instruction-Tuned LLM and Latent Diffusion Model* (Tango). `arXiv:2304.13731`.
5. Majumder, N., Hung, C.-Y., Ghosal, D., et al. (2024). *Tango 2: Aligning Diffusion-based Text-to-Audio Generations through Direct Preference Optimization*. `arXiv:2404.09956`.
6. Hung, C.-Y., Majumder, N., Kong, Z., et al. (2024). *TangoFlux: Super Fast and Faithful Text to Audio Generation with Flow Matching and Clap-Ranked Preference Optimization*. `arXiv:2412.21037`.
7. Vyas, A., Shi, B., Le, M., et al. (2023). *Audiobox: Unified Audio Generation with Natural Language Prompts*. `arXiv:2312.15821`; Tjandra, A., Wu, Y.-C., et al. (2025). *Meta Audiobox Aesthetics: Unified Automatic Quality Assessment for Speech, Music, and Sound*. `arXiv:2502.05139`.
8. Evans, Z., Carr, C., Taylor, J., Hawley, S. H., & Pons, J. (2024). *Fast Timing-Conditioned Latent Audio Diffusion* (Stable Audio 1). `arXiv:2402.04825`.
9. Evans, Z., Parker, J. D., Carr, C., et al. (2024). *Long-form Music Generation with Latent Diffusion* (Stable Audio 2) & *Stable Audio Open*. `arXiv:2404.10301`; `arXiv:2407.14358`; Novack, Z., Evans, Z., Zukowski, Z., et al. (2025). *Fast Text-to-Audio Generation with Adversarial Post-Training* (Stable Audio Open Small). `arXiv:2505.08175`.
10. Hai, J., Xu, Y., Zhang, H., et al. (2024). *EzAudio: Enhancing Text-to-Audio Generation with Efficient Diffusion Transformer*. `arXiv:2409.10819`; Ziv, A., Gat, I., Lan, G. L., et al. (2024). *Masked Audio Generation using a Single Non-Autoregressive Transformer* (MAGNeT). `arXiv:2401.04577`.
11. Tian, Z., Liu, Z., Jin, Y., et al. (2025/2026). *AudioX: A Unified Framework for Anything-to-Audio Generation* & *Audio-Omni: Extending Multi-modal Understanding to Versatile Audio Generation and Editing*. `arXiv:2503.10522`; `arXiv:2604.10708`; Sun, X., Dinkel, H., Li, G., et al. (2026). *MiDashengLM-Gen*. `arXiv:2608.11804`.
12. Liu, H., Luo, K., Wang, J., et al. (2025). *ThinkSound: Chain-of-Thought Reasoning in Multimodal Large Language Models for Audio Generation and Editing*. `arXiv:2506.21448`.
13. Agostinelli, A., Denk, T. I., Borsos, Z., et al. (2023). *MusicLM: Generating Music From Text*. `arXiv:2301.11325`.
14. Copet, J., Kreuk, F., Gat, I., et al. (2023). *Simple and Controllable Music Generation* (MusicGen). `arXiv:2306.05284`.
15. Tal, O., Ziv, A., Gat, I., Kreuk, F., & Adi, Y. (2024). *Joint Audio and Symbolic Conditioning for Temporally Controlled Text-to-Music Generation* (JASCO). `arXiv:2406.10970`.
16. Yuan, R., Lin, H., Guo, S., et al. (2025) & Yuan, R., Pan, J., Jiang, J., et al. (2026). *YuE: Scaling Open Foundation Models for Long-Form Music Generation* & *YuE2: Unifying Symbolic and Audio Music Generation at Frontier Quality*. `arXiv:2503.08638`; `arXiv:2609.33757`.
17. Gong, J., Zhao, S., Wang, S., et al. (2025) & Gong, J., Song, Y., Zhao, W., et al. (2026). *ACE-Step* & *ACE-Step 1.5: Pushing the Boundaries of Open-Source Music Generation*. `arXiv:2506.00045`; `arXiv:2602.00744`.
18. Ning, Z., Chen, H., Jiang, Y., et al. (2025) & Jiang, Y., Chen, H., Ning, Z., et al. (2025). *DiffRhythm* & *DiffRhythm 2: Efficient and High Fidelity Song Generation via Block Flow Matching*. `arXiv:2503.01183`; `arXiv:2510.22950`.
19. Lei, S., Zhang, H., Wu, D., et al. (2025/2026). *LeVo* & *LeVo 2*. `arXiv:2506.07520`; `arXiv:2606.30642`; Liu, Z., Ding, S., Zhang, Z., et al. (2025). *SongGen*. `arXiv:2502.13128`; Yang, C., Wang, S., Chen, H., et al. (2025). *SongBloom*. `arXiv:2506.07634`; Zhang, C., Ma, Y., Chen, Q., et al. (2025). *InspireMusic*. `arXiv:2503.00084`.
20. Yang, D., Xie, Y., Yin, Y., et al. (2026). *HeartMuLa: A Family of Open Sourced Music Foundation Models*. `arXiv:2601.10547`; Feng, C., Wu, Z., Song, J., et al. (2026). *StepAudio 3 Music Technical Report*. `arXiv:2609.16034`.
21. Li, Y., Yuan, R., Zhang, G., et al. (2023). *MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training*. `arXiv:2306.00107`.
22. Yuan, R., Lin, H., Wang, Y., et al. (2024). *ChatMusician: Understanding and Generating Music Intrinsically with LLM*. `arXiv:2402.16153`.
23. Ghosh, S., Kong, Z., Kumar, S., et al. (2025). *Music-Flamingo: Scaling Music Understanding in Audio Language Models*. `arXiv:2511.10289`.
24. Zhang, Y., Gu, Y., Zeng, Y., et al. (2024). *FoleyCrafter*. `arXiv:2407.01494`; Cheng, H. K., Ishii, M., Hayakawa, A., Shibuya, T., Schwing, A., & Mitsufuji, Y. (2024). *Taming Multimodal Joint Training for High-Quality Video-to-Audio Synthesis* (MMAudio). `arXiv:2412.15322`.
25. Iashin, V., Xie, W., Rahtu, E., & Zisserman, A. (2024). *Synchformer: Efficient Synchronization from Sparse Cues*. `arXiv:2401.16423`; Wang, J., Zeng, X., Qiang, C., et al. (2025). *Kling-Foley: Multimodal Diffusion Transformer for High-Quality Video-to-Audio Generation*. `arXiv:2506.19774`.
26. Shan, S., Li, Q., Cui, Y., et al. (2025). *HunyuanVideo-Foley: Multimodal Diffusion with Representation Alignment for High-Fidelity Foley Audio Generation*. `arXiv:2508.16930`.
27. Yu, S., Kwak, S., Jang, H., et al. (2024). *Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think* (REPA). `arXiv:2410.06940`.
28. Low, C., Wang, W., Katyal, C., et al. (2025). *Ovi: Twin Backbone Cross-Modal Fusion for Audio-Video Generation*. `arXiv:2510.01284`.
29. HaCohen, Y., Brazowski, B., Chiprut, N., et al. (2026). *LTX-2: Efficient Joint Audio-Visual Foundation Model*. `arXiv:2601.03233`.
30. Liu, K., Li, W., Chen, L., et al. (2025/2026). *JavisDiT* & *JavisDiT++*. `arXiv:2503.23377`; `arXiv:2602.19163`.
31. Su, Y., Li, Y., Xue, Z., et al. (2026). *OmniForcing: Unleashing Real-time Joint Audio-Visual Generation*. `arXiv:2603.11647`.
32. Wang, Y., Ju, Z., Tan, X., et al. (2023). *AUDIT: Audio Editing by Following Instructions with Latent Diffusion Models*. `arXiv:2304.00830`.
33. Liu, X., Kong, Q., Zhao, Y., et al. (2023). *Separate Anything You Describe* (AudioSep). `arXiv:2308.05037`; Ma, H., Peng, Z., Li, X., et al. (2024). *CLAPSep: Leveraging Contrastive Pre-trained Model for Multi-Modal Query-Conditioned Target Sound Extraction*. `arXiv:2402.17455`.
34. Yuan, Y., Liu, X., Liu, H., Plumbley, M. D., & Wang, W. (2024). *FlowSep: Language-Queried Sound Separation with Rectified Flow Matching*. `arXiv:2409.07614`.
35. Shi, B., Tjandra, A., Hoffman, J., et al. (2025). *SAM Audio: Segment Anything in Audio*. `arXiv:2512.18099`.
36. Huang, R., Huang, J., Yang, D., et al. (2023). *Make-An-Audio: Text-To-Audio Generation with Prompt-Enhanced Diffusion Models*. `arXiv:2301.12661`.
37. Huang, J., Ren, Y., Huang, R., et al. (2023). *Make-An-Audio 2: Temporal-Enhanced Text-to-Audio Generation*. `arXiv:2305.18474`.
38. Haji-Ali, M., Menapace, W., Siarohin, A., et al. (2024). *Taming Data and Transformers for Audio Generation* (GenAu). `arXiv:2406.19388`.
39. Doh, S., Choi, K., Lee, J., & Nam, J. (2023). *LP-MusicCaps: LLM-Based Pseudo Music Captioning*. `arXiv:2307.16372`.
40. Liu, S., Hussain, A. S., Sun, C., & Shan, Y. (2023). *Music Understanding LLaMA: Advancing Text-to-Music Generation with Question Answering and Captioning*. `arXiv:2308.11276`.
41. Wu, J., Novack, Z., Namburi, A., et al. (2024). *Futga: Towards Fine-grained Music Understanding through Temporally-enhanced Generative Augmentation*. `arXiv:2407.20445`.
42. Zhu, H., Zhou, Y., Chen, H., et al. (2025). *MuQ: Self-Supervised Music Representation Learning with Mel Residual Vector Quantization*. `arXiv:2501.01108`.
43. Kwon, D., Wu, Q., Kuriya, S., et al. (2026). *MusTBench: Benchmarking and Advancing Temporal Grounding in Music LLMs*. `arXiv:2605.29300`.
44. Wang, H., Ma, J., Pascual, S., et al. (2023). *V2A-Mapper: A Lightweight Solution for Vision-to-Audio Generation by Connecting Foundation Models*. `arXiv:2308.09300`.
45. Xing, Y., He, Y., Tian, Z., et al. (2024). *Seeing and Hearing: Open-domain Visual-Audio Generation with Diffusion Latent Aligners*. `arXiv:2402.17723`.
46. Chen, Z., Seetharaman, P., Russell, B., et al. (2024). *Video-Guided Foley Sound Generation with Multimodal Controls*. `arXiv:2411.17698`.
47. Liang, Y., Chen, Z., Ding, C., & Di, X. (2025). *DeepSound-V1: Start to Think Step-by-Step in the Audio Generation from Videos*. `arXiv:2503.22208`.
48. Wang, D., Zuo, W., Li, A., et al. (2025). *UniVerse-1: Unified Audio-Video Generation via Stitching of Experts*. `arXiv:2509.06155`.
49. Cui, Z., Liu, X., Fang, H., et al. (2026). *Do Joint Audio-Video Generation Models Understand Physics?* `arXiv:2605.07061`.
50. Jia, Y., Chen, Y., Zhao, J., et al. (2024). *AudioEditor: A Training-Free Diffusion-Based Audio Editing Framework*. `arXiv:2409.12466`.
51. Qiang, C., Yin, K., Wang, X., et al. (2025). *InstructAudio: Unified speech and music generation with natural language instruction*. `arXiv:2511.18487`.
