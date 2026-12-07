# 第 8 章 音乐、音效、原生音视频生成与指令分离

🌐 **简体中文** ｜ [English](../chapters_en/08_music-sfx-av-generation.md)

推开一扇虚拟录音棚的大门，你会立刻遭遇三类与纯语音截然不同的听觉任务：第一类是根据一句“暴雨夜中玻璃杯坠落瓷砖”生成逼真的宽带环境音效；第二类是把一段歌词与风格提示变成四分钟主歌副歌分明、人声与伴奏严丝合缝的完整立体声歌曲；第三类则是看着一段无声视频为其精准配出毫秒级贴合的拟音，或者像图像分割那样，只凭一句描述、一帧视觉掩码或几段时间戳，就把混音里的单一乐器干净地剥离出来。

第 5～7 章聚焦于语音识别、语音合成与音频理解推理。本章进入第二部分的收官篇——**音乐、音效、原生音视频生成与指令分离**。全章围绕一条统一的技术主线展开：为什么 2024～2026 年的非语音生成系统几乎全部从 U-Net 潜扩散转向基于 `AdaLN-Zero` 与最优传输条件流匹配（OT-CFM）的扩散变换器（DiT），以及这一连续生成底座如何进一步扩展到多分钟全曲结构、原生音视频联合扩散与双轨能量守恒分离。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 2b（Gate 2b）**，默认读者已掌握第 0 章的 STFT/梅尔谱、注意力/RoPE、OT-CFM 直线流、Euler/中点积分与 CFG 基础，并了解第 3 章的连续 VAE 与神经编解码器。正文采用双轨编排：**核心主干**覆盖 §8.1、§8.2.1～§8.2.2、§8.4 与 §8.5；首遍阅读可跳过标有 `[★★ 进阶选读]` 的 §8.2.3 与 §8.3。全部 16 道零 GPU 纯 NumPy 验证实验位于 [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py)。

> **最小操作指标盒 #3（音乐、音效、音视频生成与分离核心口径）**：在进入各节算法前，先锚定本章反复出现的五项最小操作指标。完整数学定义、语料划分与四条音频评测红线见 **第 13 章** 与 **附录 C §21.3**。
>
> | 指标 | 方向 | 最小操作含义 | 工程红线提示 |
> |---|---|---|---|
> | **FAD** | $\downarrow$ 越低越好 | 真实集与生成集在冻结音频编码器特征空间的高斯 Fréchet 距离 | 16 kHz VGGish-FAD 对高频失真不敏感，44.1/48 kHz 音乐需配合 CLAP 或 EnCodec 特征 |
> | **KLD** | $\downarrow$ 越低越好 | 真实与生成音频在事件分类器输出标签分布上的 KL 散度 | 仅衡量事件类别配对，不反映立体声像与精细音色质感 |
> | **CLAPScore** | $\uparrow$ 越高越好 | 生成音频与文本提示在 CLAP 共享球面空间的余弦相似度 | 存在词袋偏置与顺序盲区，不能替代真人盲听 |
> | **DeSync** | $\downarrow$ 越低越好 | Synchformer 或起始点互相关估计的音画时间偏移绝对值（ms） | 人类容忍窗口不对称：音早于画约 $45\ \mathrm{ms}$、音晚于画约 $125\ \mathrm{ms}$ |
> | **SI-SDR** | $\uparrow$ 越高越好 | 消除线性幅值缩放影响后的目标源信噪失真比（dB） | 分离任务需同时报告相对原始混音的增益 **SI-SDRi** 与残余泄漏 |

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

1. **AdaLN-Zero 调制手算**：设单个时间帧隐向量为 $\mathbf{h} = [1.0, 3.0]^\top$，无仿射层归一化将其均值 $2.0$ 减去并除以标准差 $1.0$，得到 $\bar{\mathbf{h}} = [-1.0, 1.0]^\top$。若线性调制头处于零初始化状态（$\gamma=\beta=\alpha=\mathbf{0}$），则调制输出为 $(1+\mathbf{0})\odot \bar{\mathbf{h}} + \mathbf{0} = \bar{\mathbf{h}}$，残差门控乘以 $\alpha=\mathbf{0}$ 后使整层精确退化为恒等映射 $\mathbf{x}_{\mathrm{out}} = \mathbf{x}$。当训练启动后，若当前流时间给出 $\boldsymbol{\gamma} = [0.5, -0.5]^\top$ 与 $\boldsymbol{\beta} = [2.0, -1.0]^\top$，则调制结果为：
   $$\tilde{\mathbf{h}} = (1 + \boldsymbol{\gamma}) \odot \bar{\mathbf{h}} + \boldsymbol{\beta} = \begin{bmatrix} 1.5 \times (-1.0) + 2.0 \\ 0.5 \times 1.0 + (-1.0) \end{bmatrix} = \begin{bmatrix} 0.5 \\ -0.5 \end{bmatrix}$$
2. **$v$-预测在极低信噪比下的稳健反演**：设余弦调度满足 $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$、$\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$，在噪声占主导的 $\tau = 0.05$ 处，有 $\alpha_{0.05} \approx 0.07846$、$\sigma_{0.05} \approx 0.99692$，信噪比低至 $-22.08\ \mathrm{dB}$。若采用经典 $\epsilon$-预测并通过 $\hat{\mathbf{z}}_1 = (\mathbf{z}_\tau - \sigma_\tau \hat{\boldsymbol{\epsilon}})/\alpha_\tau$ 还原信号，网络预测误差会被放大 $1/\alpha_{0.05} \approx 12.75$ 倍；改用 $v$-预测 $\hat{\mathbf{z}}_1 = \alpha_\tau \mathbf{z}_\tau - \sigma_\tau \hat{\mathbf{v}}_\tau$ 后，误差放大系数仅为 $\sigma_{0.05} \approx 0.9969 < 1$，彻底消除极低信噪比处的梯度爆炸。
3. **Dual-CFG 双模态速度合成**：设无条件速度为 $\mathbf{v}(\varnothing,\varnothing) = [0.2, -0.1]^\top$，仅给定视频条件时为 $\mathbf{v}(\mathbf{c}_v,\varnothing) = [0.8, 0.3]^\top$，同时给定视频与文本时为 $\mathbf{v}(\mathbf{c}_v,\mathbf{c}_t) = [0.9, 0.8]^\top$。取视频权重 $w_v = 2.0$、文本权重 $w_t = 3.0$，依次叠加两条模态增量向量 $\Delta\mathbf{v}_v = [0.6, 0.4]^\top$ 与 $\Delta\mathbf{v}_t = [0.1, 0.5]^\top$：
   $$\tilde{\mathbf{v}} = \begin{bmatrix} 0.2 \\ -0.1 \end{bmatrix} + 2.0\begin{bmatrix} 0.6 \\ 0.4 \end{bmatrix} + 3.0\begin{bmatrix} 0.1 \\ 0.5 \end{bmatrix} = \begin{bmatrix} 1.7 \\ 2.2 \end{bmatrix}$$
   当 $w_v = w_t = w$ 时，中间项 $\mathbf{v}(\mathbf{c}_v,\varnothing)$ 正负相消，精确收缩为单条件 CFG。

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

**退化极限自检**：初始化令 $\mathbf{W}_{\mathrm{mod}} = \mathbf{0}$、$\mathbf{b}_{\mathrm{mod}} = \mathbf{0}$，则式 `(8-1)` 输出全零向量。代入式 `(8-2)` 得到 $\mathbf{Y} = \mathbf{X}$ 且 $\mathbf{Z} = \mathbf{X}$，其对输入雅可比矩阵精确满足 $\partial \mathbf{Z} / \partial \mathbf{X} = \mathbf{I}$（实验 `E08-01` 测得零初始化输出误差 $0.0$、雅可比偏离 $< 10^{-9}$）。这一性质保证了数十层深度的音频 DiT 在训练起步时拥有无衰减的恒等梯度通道。

![图113 音频扩散变换器 DiT 的 AdaLN-Zero 六参数调制与零初始化恒等流拓扑](../figures/fig113_concept_adaln_zero_dit.png)

读**图 113** 时，注意六组调制参数各司其职：$(\boldsymbol{\gamma}_1,\boldsymbol{\beta}_1)$ 与 $(\boldsymbol{\gamma}_2,\boldsymbol{\beta}_2)$ 将当前去噪阶段 $\tau$ 的信噪比信息注入自注意力与前馈网络前端，而残差门控 $(\boldsymbol{\alpha}_1,\boldsymbol{\alpha}_2)$ 在零初始化下关闭支路，随训练逐步打开各层贡献。

#### 2. $v$-预测潜扩散与 OT-CFM 路径曲率定量对比

统一采用全局符号 `N2` 规定的流时间 $\tau \in [0, 1]$：起点 $\tau = 0$ 为标准高斯噪声 $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0},\mathbf{I})$，终点 $\tau = 1$ 为干净音频潜变量 $\mathbf{z}_1 = \mathcal{E}(\mathbf{x})$。

**方案 A：方差保持 $v$-预测潜扩散（Stable Audio 1/2/Open 采用）**。选取满足单位圆约束 $\alpha_\tau^2 + \sigma_\tau^2 = 1$ 的余弦调度 $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$、$\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$，构造加噪潜变量与 $v$-预测目标：

$$\mathbf{z}_\tau = \alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0, \qquad \mathbf{v}_\tau = \alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1 \tag{8-3}$$

用 $\alpha_\tau$ 与 $\sigma_\tau$ 线性组合式 `(8-3)` 的两式，一步步消元即可解出精确反演公式：

$$\begin{aligned}
\alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau &= \alpha_\tau(\alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0) - \sigma_\tau(\alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1) = (\alpha_\tau^2 + \sigma_\tau^2)\mathbf{z}_1 = \mathbf{z}_1, \\
\sigma_\tau \mathbf{z}_\tau + \alpha_\tau \mathbf{v}_\tau &= \sigma_\tau(\alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0) + \alpha_\tau(\alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1) = (\sigma_\tau^2 + \alpha_\tau^2)\mathbf{z}_0 = \mathbf{z}_0
\end{aligned} \tag{8-4}$$

对应训练目标为 $\mathcal{L}_{v\text{-LDM}}(\theta) = \mathbb{E}_{\tau,\mathbf{z}_0,\mathbf{z}_1}[\|\mathbf{v}_\theta(\mathbf{z}_\tau,\tau,\mathbf{c}) - \mathbf{v}_\tau\|_2^2]$。

然而观察式 `(8-3)` 的几何轨迹：$\mathbf{z}_\tau$ 沿单位四分之一圆弧从 $\mathbf{z}_0$ 摆动到 $\mathbf{z}_1$，其切向量 $\dot{\mathbf{z}}_\tau = \tfrac{\pi}{2}(\cos(\tfrac{\pi}{2}\tau)\mathbf{z}_1 - \sin(\tfrac{\pi}{2}\tau)\mathbf{z}_0)$ 随 $\tau$ 持续转弯。

**方案 B：最优传输条件流匹配（OT-CFM / Rectified Flow）**。AudioBox、TangoFlux、MMAudio、ACE-Step 与 SAM Audio 等系统均采用此路线。如第 0 章式 `(0-23)` 所示，OT-CFM 直接构造匀速直线插值与常速度目标：

$$\mathbf{z}_\tau = (1 - \tau)\mathbf{z}_0 + \tau \mathbf{z}_1, \qquad \mathbf{u}_\tau(\mathbf{z}_\tau \mid \mathbf{z}_0, \mathbf{z}_1) = \mathbf{z}_1 - \mathbf{z}_0, \qquad \mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{\tau,\mathbf{z}_0,\mathbf{z}_1}\!\Big[\big\|\mathbf{v}_\theta(\mathbf{z}_\tau, \tau, \mathbf{c}) - (\mathbf{z}_1 - \mathbf{z}_0)\big\|_2^2\Big] \tag{8-5}$$

为定量刻画两种传输路径的弯曲程度，定义**路径曲折度（Tortuosity）** $\rho_{\mathrm{len}}$ 与 **Rectified Flow 速度曲率泛函** $S_{\mathrm{curv}}$：

$$\rho_{\mathrm{len}} = \frac{\int_0^1 \|\dot{\mathbf{z}}_\tau\|_2\,\mathrm{d}\tau}{\|\mathbf{z}_1 - \mathbf{z}_0\|_2} \ge 1, \qquad S_{\mathrm{curv}} = \int_0^1 \big\|\dot{\mathbf{z}}_\tau - (\mathbf{z}_1 - \mathbf{z}_0)\big\|_2^2\,\mathrm{d}\tau \ge 0 \tag{8-6}$$

**退化极限与数值验证**：对于任意直连路径 $\dot{\mathbf{z}}_\tau \equiv \mathbf{z}_1 - \mathbf{z}_0$，有 $\rho_{\mathrm{len}} = 1$ 且 $S_{\mathrm{curv}} = 0$，一阶 Euler 求解器甚至只需 $N = 1$ 步便精确到达终点。而对二维正交端点 $\mathbf{z}_0=(1,0)$、$\mathbf{z}_1=(0,1)$ 上的余弦圆弧，弧长为 $\pi/2$、弦长为 $\sqrt{2}$，解析曲折度高达 $\pi/(2\sqrt{2}) \approx 1.1107$，在大步长下必须依赖二阶中点法（RK2）或多步细化才能压低截断误差。

实验 `E08-03` 在四维潜向量上给出定量对照：OT-CFM 曲率为 $0.0$、1 步 Euler 误差为 $0.0$；弯曲 VP 轨迹在 4 步 Euler 下误差达 $0.2895$，切换 4 步中点法降至 $0.0204$，16 步中点法进一步压至 $0.0014$。至于如何通过一致性模型或 MeanFlow 蒸馏将采样步数进一步压至 $1\sim 4$ 步，详见第 12 章 §12.4。

![图40 OT-CFM 直线流与弯曲 VP 扩散轨迹的路径曲折度及 Euler/中点 ODE 步数截断误差对比](../figures/fig40_ch08_otcfm_vs_curved_dit.png)

#### 3. Dual-CFG 双条件分解、时长条件与掩码 ODE 修复

当音效或音乐生成同时受控于两组异质条件 $(\mathbf{c}_1, \mathbf{c}_2)$——例如视频画面 $\mathbf{c}_v$ 与文本提示 $\mathbf{c}_t$，或歌词 $\mathbf{c}_{\mathrm{lyr}}$ 与风格标签 $\mathbf{c}_{\mathrm{sty}}$——单一引导尺度 $w_{\mathrm{cfg}}$ 往往导致强语义模态压制弱控制模态。**双无分类器引导（Dual-CFG）**将条件差分拆为两步链式递推：

$$\tilde{\mathbf{v}}_\theta(\mathbf{z}_\tau, \tau; \mathbf{c}_1, \mathbf{c}_2) = \mathbf{v}_\theta(\varnothing, \varnothing) + w_1\bigl(\mathbf{v}_\theta(\mathbf{c}_1, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_2\bigl(\mathbf{v}_\theta(\mathbf{c}_1, \mathbf{c}_2) - \mathbf{v}_\theta(\mathbf{c}_1, \varnothing)\bigr) \tag{8-7}$$

**退化极限与计算开销**：令 $w_1 = w_2 = w$，式 `(8-7)` 中 $w\mathbf{v}_\theta(\mathbf{c}_1,\varnothing)$ 与 $-w\mathbf{v}_\theta(\mathbf{c}_1,\varnothing)$ 精确抵消，退化为标准单条件 CFG；令 $w_1=w_2=1$ 恢复无引导条件速度 $\mathbf{v}_\theta(\mathbf{c}_1,\mathbf{c}_2)$；令 $w_1=w_2=0$ 退化为无条件先验。代价方面，Dual-CFG 每步需评估 $3$ 次网络前向（标准 CFG 为 $2$ 次，推理开销增至 $1.5\times$）。

**帕累托边界与削波悬崖**：过大的 $(w_1, w_2)$ 会将潜向量推离 VAE 训练流形并触发饱和削波失真。实验 `E08-05` 中，当 $w_2$ 从 $1.0$ 增至 $10.0$ 时，截断失真从 $0.0$ 飙升至 $6.379$。工程上常配合**帕累托前沿扫参**将 $(w_1, w_2)$ 锚定在 $2.5\sim 5.0$ 的听感甜点区，如图 41 所示。

![图41 Dual-CFG 双条件权重网格上的文本/视觉贴合度与潜空间削波失真帕累托前沿](../figures/fig41_ch08_dual_cfg_pareto.png)

为解决定长生成窗口“音乐被拦腰截断”的顽疾，**Stable Audio**（`arXiv:2402.04825`）引入了**时长条件嵌入（Timing Conditioning）**：将当前窗口起点 `seconds_start` 与整曲总时长 `seconds_total`（以及由此导出的相对进度比例）映射为傅里叶特征并拼入 DiT 条件序列。实验 `E08-04` 验证，同样 $10\ \mathrm{s}$ 的窗口置于前奏 `(0, 180)` 与尾奏 `(170, 180)` 时，条件向量余弦相似度仅 $0.3009$，模型因此能自主在前奏渐入、在尾奏自然收束。

若需对已生成音频的局部区间执行**音频修复（Inpainting）或 DAW 重绘（Repainting）**，记已知完整潜序列为 $\mathbf{z}_{\mathrm{known}} \in \mathbb{R}^{T\times D}$，二值生成掩码为 $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^{T}$（`1` 表示待重绘区，`0` 表示保留上下文）。在每步流时间 $\tau$ 推进中，将保留区域严格钳位在已知 OT-CFM 线性桥上，仅对掩码区积分速度场：

$$\mathbf{z}_\tau^{\mathrm{clamp}} = \mathbf{m}_{\mathrm{bin}} \odot \mathbf{z}_\tau + (\mathbf{1} - \mathbf{m}_{\mathrm{bin}}) \odot \bigl((1-\tau)\mathbf{z}_0 + \tau \mathbf{z}_{\mathrm{known}}\bigr) \tag{8-8}$$

当积分抵达 $\tau = 1$ 时，保留区域精确回到 $\mathbf{z}_{\mathrm{known}}$（误差 $0.0$），且待重绘区域在自注意力全局上下文约束下与边界平滑衔接。实验 `E08-06` 在 $32$ 帧潜序列中部重绘 $12$ 帧后，保留帧最大误差为 $0.0$，接缝跳变幅度较零截断拼接缩小 $74\%$。

此外，高维音频 DiT 早期收敛缓慢且易受跨模态条件干扰。**表征对齐损失（REPA，Yu 等，`arXiv:2410.06940`）**将 DiT 中间第 $\ell$ 层隐状态 $\mathbf{h}_{t}^{(\ell)}$ 经轻量投影 $h_\phi$ 对齐到冻结自监督音频教师特征 $\mathbf{y}_t^*$（如 MERT 或 ATST-Frame）：

$$\mathcal{L}_{\mathrm{REPA}} = -\frac{1}{T}\sum_{t=1}^{T} \frac{\big\langle h_\phi(\mathbf{h}_t^{(\ell)}),\; \mathbf{y}_t^* \big\rangle}{\big\|h_\phi(\mathbf{h}_t^{(\ell)})\big\|_2\,\big\|\mathbf{y}_t^*\big\|_2}, \qquad \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CFM}} + \lambda_{\mathrm{REPA}}\,\mathcal{L}_{\mathrm{REPA}} \tag{8-9}$$

实验 `E08-07` 验证了式 `(8-9)` 解析梯度与中心有限差分的一致性（误差 $1.14\times 10^{-11}$），并观察到 $60$ 步优化后平均余弦对齐度由 $0.0420$ 单调攀升至 $0.5843$。

<a name="sec-8-1-4"></a>

### 8.1.4 音效生成架构谱系与工程演进（AudioGen 至 ThinkSound）

回溯 2022～2026 年文本到音效（T2A）的架构迭代，可以清晰看到潜空间表示、主干结构与对齐机制三条主线的共同跃迁：

| 代表模型 | 年份与 arXiv | 声学潜空间与编解码器 | 生成主干与训练目标 | 核心创新与工程定位 |
|---|---|---|---|---|
| **AudioGen** | 2022, `2209.15352` | 离散神经音频编解码器 | T5 条件 + 多码本自回归 Transformer | 开创开放词汇文本生成环境音，语义组合强但串行解码慢 |
| **AudioLDM / 2** | 2023, `2301.12503` / `2308.05734` | 梅尔谱 VAE + HiFi-GAN | 2D U-Net 潜扩散（v2 引入 LOA 语言桥梁） | v1 训练期仅用 CLAP 音频嵌入实现无文本预训练；v2 统一语音、音效与音乐 |
| **Make-An-Audio 1/2** | 2023, `2301.12661` / `2305.18474` | 梅尔谱 VAE（v2 改为 1D 时序结构） | 1D 卷积/Transformer LDM + 结构化时序解析 | 借助 LLM 解析事件先后顺序，显著缓解多事件漏生成与顺序颠倒 |
| **Tango / Tango 2** | 2023, `2304.13731` / 2024, `2404.09956` | 梅尔谱 VAE | 冻结 FLAN-T5 条件 LDM + Diffusion-DPO | 证明指令微调文本编码器远胜纯 CLAP 文本塔；v2 用偏好对改善时序忠实度 |
| **AudioBox** | 2023, `2312.15821` | 连续音频潜表示 | 流匹配（CFM）+ 掩码填充 | 统一语音与音效生成/编辑，解耦文本内容与声学风格提示 |
| **Stable Audio 1 / Open** | 2024, `2402.04825` / `2407.14358` | 44.1 kHz 立体声 **21.5 Hz** 连续 VAE | 1.05B 1D DiT（$v$-预测）+ T5 + 时长条件 | Open 开放权重，支持最长达 $47\ \mathrm{s}$ 可变长立体声效与采样素材 |
| **GenAu** | 2024, `2406.19388` | 连续音频自编码器 | 1.25B DiT + AutoReCap-XL 合成重写 | 系统实证高质量重标注字幕比单纯堆叠扩散参数量更能拉升生成保真度 |
| **EzAudio** | 2024, `2409.10819` | 1D 波形潜空间 VAE | 轻量 DiT（AdaLN-Zero + 长跳跃连接 + QK-Norm） | 以低算力与小数据跑出强 T2A 质量，验证 1D 波形潜变量配 DiT 的高性价比 |
| **TangoFlux** | 2024, `2412.21037` | 44.1 kHz 立体声连续 VAE | 515M 混合 MMDiT+单流 DiT + **OT-CFM** + **CRPO** | 在单张 A40 上约 $3.7\ \mathrm{s}$ 生成 $30\ \mathrm{s}$ 音频；引入 CLAP 排序偏好优化 |
| **AudioX** | 2025, `2503.10522` | 连续多模态音频潜空间 | 万物到音频 DiT + 多模态自适应融合（MAF） | 单一模型接收文本、视频、图像、音乐与音频任意组合条件生成音效与音乐 |
| **ThinkSound** | 2025, `2506.21448` | 连续音频流匹配潜空间 | MLLM 思维链声学规划 + 交互式 DiT 生成/编辑 | 先以多模态思维链拆解场景声源与时序剧本，再驱动精细音效生成与局部编辑 |

> **偏好对齐与蒸馏的跨章归口说明**：表中的 Tango 2（Diffusion-DPO）与 TangoFlux（CRPO，用 CLAP 对同提示批量候选打分构造偏好对并优化流匹配速度差）属于离线偏好强化学习范畴，其完整数学推导与奖励黑客分析统一归口 **第 11 章** 与 **附录 C §21.1**；少步一致性与 MeanFlow 推理加速统一归口 **第 12 章 §12.4**。

<a name="sec-8-1-5"></a>

### 8.1.5 失效边界

> **本节失效边界**：基于全局文本条件与连续 VAE 的单段 DiT 音效生成器在面对**超过 3 个精确重叠事件的复合指令**（例如“先响两次金属敲击，中间夹杂逐渐靠近的警笛，第 4 秒玻璃碎裂”）时，仍会出现事件漏检、计数偏差或前后颠倒；此外，若 Dual-CFG 引导权重推高至 $w > 7$，VAE 潜空间幅值越界会引发明显金属啸叫与高频削波伪影，必须结合 ThinkSound 式显式时序剧本拆解或时间戳条件加以约束。

---

<a name="sec-8-2"></a>

## 8.2 音乐理解、全曲生成与符号对齐（SSOT：MusicGen、YuE、ACE-Step 1.5、DiffRhythm 2）

如果说 10 秒音效考验的是局部瞬态与声学织体，那么一首 3～5 分钟的完整歌曲则把建模难度推向了全新维度：系统必须在数百秒跨度内同时维持**调性与和声进行一致、主歌—副歌—桥段宏观曲式重复、歌词吐字清晰可懂、以及人声旋律与多件伴奏乐器的微秒级节奏咬合**。

<a name="sec-8-2-1"></a>

### 8.2.1 长时音乐结构的数学挑战：节拍漂移、双轨耦合与帧率预算

#### 1. 物理与信息论直觉

用纯自回归模型一口气写完四分钟歌曲，就像让一位没有节拍器也没有总谱的乐手闭眼即兴演奏 96 个小节：哪怕每个小节的拍速只偏快 $2.5\ \mathrm{ms}$ 并带有一点随机抖动，误差也会像醉汉游走一样逐小节叠加，到了第三分钟就会严重抢拍、跑调甚至遗忘开头主歌的动机。更棘手的是，如果按 50 Hz × 4 码本展开四分钟音乐，自回归上下文长度会膨胀到近五万词元，二次自注意力与显存消耗瞬间见顶。

#### 2. 极小手算例与长度/漂移定量推导

设一首标准四分钟（$D = 240\ \mathrm{s}$）、拍速 $120\ \mathrm{BPM}$ 的 $4/4$ 拍歌曲，每小节 $4$ 拍，单小节时长 $T_{\mathrm{bar}} = 4 \times (60/120) = 2.0\ \mathrm{s}$，全曲共 $N_{\mathrm{bars}} = 120$ 小节（实验 `E08-08` 取 96 小节 $= 192\ \mathrm{s}$ 主体结构分析）。先对比四代音乐表征在 $D = 240\ \mathrm{s}$ 下的序列规模：

$$L_{\mathrm{seq}} = D \cdot f_r \cdot Q_{\mathrm{eff}} \tag{8-10}$$

代入四套主流音乐编解码帧率手算：

- **MusicGen（$50\ \mathrm{Hz} \times 4$ 码本）**：$240 \times 50 \times 4 = 48{,}000$ 个码元（采用第 4 章延迟模式可将主干步数压至 $12{,}003$ 步）；
- **Stable Audio 2（$21.5\ \mathrm{Hz}$ 连续立体声 VAE）**：$240 \times 21.5 = 5{,}160$ 帧；
- **HeartCodec（$12.5\ \mathrm{Hz}$ 低帧率高保真音乐编解码器）**：$240 \times 12.5 = 3{,}000$ 帧；
- **DiffRhythm 2（$5\ \mathrm{Hz}$ 超压缩音乐 VAE）**：$240 \times 5 = 1{,}200$ 帧，相较 MusicGen 码元总数缩减 $40\times$！

再严格推导开环自回归与全局网格流匹配 DiT 在第 $b$ 小节的累积节拍相位误差。假设开环自回归每生成一小节引入独立同分布的微小定时误差 $\delta_k \sim (\mu_{\mathrm{bias}}, \sigma_{\mathrm{jit}}^2)$，则第 $b$ 小节的累积漂移为 $E_b = \sum_{k=1}^{b} \delta_k$。展开其均方误差：

$$\begin{aligned}
\mathbb{E}\!\left[E_b^2\right]
&= \bigl(\mathbb{E}[E_b]\bigr)^2 + \operatorname{Var}(E_b) \\
&= \left(\sum_{k=1}^{b}\mu_{\mathrm{bias}}\right)^2 + \sum_{k=1}^{b}\operatorname{Var}(\delta_k) \\
&= b^2\,\mu_{\mathrm{bias}}^2 + b\,\sigma_{\mathrm{jit}}^2
\end{aligned} \tag{8-11}$$

因此开环自回归的均方根（RMS）节拍漂移随小节数按 $\sqrt{b^2 \mu_{\mathrm{bias}}^2 + b \sigma_{\mathrm{jit}}^2}$ 无界发散；若存在系统性微弱拍速偏置 $\mu_{\mathrm{bias}} \ne 0$，误差更呈线性 $O(b)$ 增长。反观**混合语言模型结构规划器 + 全局时间网格流匹配 DiT**（如 ACE-Step 1.5、DiffRhythm 2、LeVo 2）：全曲宏观乐段边界与节拍蓝图预先定锚，每小节只在自身全局时间坐标附近波动，故 RMS 漂移被钉死在平稳常数 $\sigma_{\mathrm{hyb}} = O(1)$。

**退化极限与实验验证**：当 $\mu_{\mathrm{bias}} = 0$ 时，式 `(8-11)` 退化为纯布朗扩散 $\sqrt{b}\,\sigma_{\mathrm{jit}}$。在实验 `E08-08` 中，取 $\mu_{\mathrm{bias}} = 2.5\ \mathrm{ms}$、$\sigma_{\mathrm{jit}} = 14.0\ \mathrm{ms}$、$\sigma_{\mathrm{hyb}} = 12.0\ \mathrm{ms}$，到第 96 小节时，式 `(8-11)` 理论漂移高达 $\sqrt{(96\times 2.5)^2 + 96\times 14^2} = 276.43\ \mathrm{ms}$。

蒙特卡洛 64 次仿真实测同样验证了这一发散趋势：开环自回归在第 96 小节实测漂移达 $262.61\ \mathrm{ms}$（已超半拍！），引入 8 小节周期段落锚点可压至 $24.78\ \mathrm{ms}$，而混合规划 + 全局流匹配 DiT 全程稳定在 **$12.33\ \mathrm{ms}$**（缩小超 $21\times$）。

![图42 四分钟全曲生成中开环自回归节拍漂移、分段锚点与混合 LM+DiT 平稳误差演化对比](../figures/fig42_ch08_music_longform_drift.png)

<a name="sec-8-2-2"></a>

### 8.2.2 第一代器乐模型与全曲人声+伴奏架构大收敛

音乐生成在 2023～2026 年间完成了从“纯器乐短片段”到“全曲人声+伴奏双轨协同”的代际跨越。

#### 第一代奠基：器乐与可控条件（2023～2024）

- **MusicLM**（Google, `arXiv:2301.11325`）：沿袭 AudioLM 三级层次自回归框架，借助 **MuLan** 音乐-文本联合嵌入桥接 w2v-BERT 语义词元与 24 kHz SoundStream 声学词元，开启了文本生成长程器乐的先河。
- **MusicGen**（Meta, `arXiv:2306.05284`）：本节多码本音乐生成基准模型。它用单阶段自回归 Transformer 统一建模 32 kHz、4 码本 EnCodec 序列，提出经典的**码本延迟模式**（$\Delta_q = q - 1$，步数与互信息推导详见第 4 章 §4.1），并支持基于色度图（Chromagram）的旋律条件引导，无需三级级联即可生成连贯音乐。
- **JASCO**（Meta, `arXiv:2406.10970`）：转向连续 EnCodec 潜空间的**条件流匹配（CFM）**，通过时间模糊化（Temporal Blurring）在单一框架内同时注入文本描述、**和弦进行**、**旋律轮廓**、**鼓点轨道**与参考音频提示，实现了精准的多轨音乐符号-声学联合控制。
- **Stable Audio 2**（Stability AI, `arXiv:2404.10301`）：将 U-Net 升级为带 RoPE 与时长条件的 DiT，运行在 $21.5\ \mathrm{Hz}$ 高度压缩的 44.1 kHz 立体声自编码器潜空间上，首次在非自回归框架下实现长达 3 分钟完整曲式（前奏—发展—高潮—尾奏）的立体声器乐生成与音频到音频风格迁移。

#### 第二代全曲浪潮：人声+伴奏与混合 LM–DiT 大收敛（2025～2026）

真正将开源音乐推向工作室成品水准的，是 2025～2026 年爆发的**全曲人声+伴奏（Vocal + Accompaniment）**基础模型。纯自回归路线擅长复杂歌词咬字与摇滚/说唱爆发力，但推理极慢；纯非自回归扩散速度快十余倍，却在早期版本（如 DiffRhythm v1）依赖手工 LRC 时间戳且吐字易模糊。2025 下半年至 2026 年，两条路线迅速收敛为**混合范式：由离散语义 LM 负责结构蓝图与歌词对齐，由低帧率流匹配 DiT 负责高保真多轨立体声合成**：

| 旗舰全曲模型 | 日期与 arXiv | 核心架构与表征帧率 | 双轨/歌词对齐关键机制 | 工程权衡与定位 |
|---|---|---|---|---|
| **YuE / YuE2**（SSOT） | 2025-03, `2503.08638` | 7B Stage-1 + 1B Stage-2 LLaMA 自回归 + XCodec | **轨道解耦预测（Track-Decoupled NTP）**：帧级显式分离人声与伴奏双词元流 + 渐进曲式条件 + 歌词思维链规划 | 开源纯 AR 标杆：重金属、说唱与多语种人声咬字极稳，但全曲推理延迟高 |
| **ACE-Step / 1.5**（SSOT） | 2025-06, `2506.00045` / 2026-02, `2602.00744` | Sana 深度压缩自编码器（DCAE）+ 轻量线性 DiT（OT-CFM）+ **REPA**（MERT & m-HuBERT） | **v1.5 引入混合 LM 结构规划器（CoT 蓝图）+ 4B DiT**，原生支持 DAW 局部重绘、人声配乐（Vocal-to-BGM）与分轨输出 | 较全自回归模型提速约 $15\times$，可控编辑与开源生态最活跃 |
| **DiffRhythm / 2**（SSOT） | 2025-03, `2503.01183` / 2025-10, `2510.22950` | v1 整曲非自回归 DiT；**v2 升级为 $5\ \mathrm{Hz}$ 音乐 VAE + 半自回归块流匹配** | v2 彻底摆脱 v1 对手工 LRC 逐句时间戳的强依赖，引入跨对偏好优化消除长曲人声漂移与吐字粘连 | 极速整曲生成（4 分 45 秒约十秒级），兼具低显存与高歌词自然度 |
| **LeVo / LeVo 2** | 2025-06, `2506.07520` / 2026-06, `2606.30642` | v1 并行混合+双轨 AR；**v2 升级为混合 LLM–扩散架构**（LeLM 语义规划 $\to$ 分轨 LM $\to$ 扩散音乐编解码器） | 渐进多偏好对齐（DPO），统筹和声乐感与人声-器乐平衡 | 强音乐性与流行编曲完成度 |
| **SongBloom / InspireMusic** | 2025-06, `2506.07634` / 2025-03, `2503.00084` | SongBloom：**交错自回归草图 + 块级连续扩散细化**；InspireMusic：低帧率 AR + 48 kHz 超分流匹配 | 消除传统“先 AR 后扩散”两阶段硬拼接的信息瓶颈，由短及长渐进扩展上下文 | 兼顾自回归乐句逻辑与 48 kHz 扩散高音质 |
| **HeartMuLa** | 2026-01, `2601.10547` | 四件套全栈：**HeartCodec（$12.5\ \mathrm{Hz}$）** + HeartCLAP + HeartTranscriptor + 7B 层次因子化 LLM | 12.5 Hz 超紧凑音乐编解码显著压缩长曲序列，配合抗伴奏音乐 ASR 提供精准歌词监督 | 面向多语种商业级可控全曲生成的开源全栈基础套件 |

> **商业平台 Suno 与 Udio 的架构定位（闭源边界说明）**：Suno 与 Udio 未发表同行评审架构论文或开放权重。依据公开工程说明与独立分析，二者同样遵循“紧凑神经编解码器 + 层次自回归/流匹配混合解码 + 大规模人类审美偏好对齐 + 分轨后处理”的技术收敛规律，与上述开源旗舰（YuE、ACE-Step 1.5、DiffRhythm 2、LeVo 2、HeartMuLa）在原理上高度同构。此外，全曲生成面临的训练版权溯源与神经水印（SynthID Audio、AudioSeal）议题归口 **第 16 章**。

<a name="sec-8-2-3"></a>

### 8.2.3 [★★ 进阶选读] 音乐理解、符号乐谱对齐与混音母带后处理

与通用环境音不同，**音乐理解**不仅要求听出“这是钢琴和吉他”，还必须辨认和弦进行、转调、复调对位、段落结构变更与演唱情感。

#### 1. 专用音乐表征与 Music-Flamingo

通用语音编码器（Whisper）针对单声道人声与音素设计，对复调和声与绝对音高并不敏感。音乐理解大模型因此依赖专用音乐自监督前端：
- **MERT**（`arXiv:2306.00107`）：采用**双教师掩码预测**——一个 RVQ 声学教师捕获音色与织体，另一个**恒定 Q 变换（CQT）**音乐教师专门蒸馏对数频率轴上的半音音高与和声关系（亦被 ACE-Step 选作 REPA 教师）。
- **MuQ**（`arXiv:2501.01108`）：通过梅尔残差向量量化（Mel-RVQ）自监督学习音乐表征，配对对比模型 **MuQ-MuLan** 实现音乐-文本精准对齐。

在此基础上，音乐理解模型经历了清晰的三步演进：早期由伪标注自举语料 **LP-MusicCaps**（`arXiv:2307.16372`）与问答模型 **MU-LLaMA**（`arXiv:2308.11276`）起步，中期经由带时间戳乐段描述 **FUTGA**（`arXiv:2407.20445`）打通局部结构定位，最终在 2025 年末演进为深度乐理推理旗舰 **Music-Flamingo**（NVIDIA & UMD, `arXiv:2511.10289`）。

Music-Flamingo 在 Audio Flamingo 3 统一主干上引入旋转时间编码（Rotary Time Embeddings），先借助 `MF-Skills`（和声、曲式、音色、歌词与文化语境）及 `MF-Think` 乐理思维链冷启动，再通过 GRPO 强化学习后训练（算法推导见第 11 章），在十余项音乐推理基准上实现显著跃升。

#### 2. 符号乐谱（ABC/MIDI）与原始音频 MLLM 的感知鸿沟

将 **ChatMusician**（`arXiv:2402.16153`，在纯文本 LLaMA-2 上以 **ABC 记谱法**做符号音乐理解与作曲）与 **Music-Flamingo** 等音频 MLLM 并列对照，能看清音乐智能的一道根本断层：

| 对比维度 | 符号音乐语言模型（ABC / MIDI，如 ChatMusician） | 原始音频音乐 MLLM（如 Music-Flamingo） |
|---|---|---|
| **音高、音程与乐理运算** | 离散符号精确无损（大三度 $= 4$ 半音，误差 $0\ \mathrm{cent}$），擅长对位与转调 | 依赖频谱/CQT 隐式推断，易在密集复调或失真吉他中误判和弦转位 |
| **时间与节拍颗粒度** | 显式小节线与时值分数，天然具备无限拍位精度 | 受制于低帧率池化（$12.5\ \mathrm{Hz} = 80\ \mathrm{ms}$），高速音符发生**帧碰撞坍缩** |
| **音色、微律动与混音美学** | **完全盲视**：无法感知人声气声、混响空间、压限律动与真实演奏表现力 | **核心强项**：直接听懂音色质感、唱腔情绪、声场宽窄与母带风格 |

用实验 `E08-09` 的极小手算即可直观量化音频前端的时间坍缩陷阱：一首 $160\ \mathrm{BPM}$ 的快节奏乐曲中，十六分音符起始间隔（IOI）为 $60{,}000/(160\times 4) = 93.75\ \mathrm{ms}$，而三十二分音符装饰音或高速琶音的间隔仅 $46.875\ \mathrm{ms}$。

当音频送入 $12.5\ \mathrm{Hz}$（每帧 $80.0\ \mathrm{ms}$）的低帧率编码器时，连续 $8$ 个三十二分音符会落入仅仅 $5$ 个离散帧槽，**碰撞坍缩率高达 $37.5\%$**——相邻音符被压进同一特征向量，下游 LLM 无论规模多大都难以准确计数或记谱。这正是 JASCO、ACE-Step 1.5 走向“符号条件引导 + 连续声学渲染”混合路线，以及细粒度时间戳基准 **MusTBench**（`arXiv:2605.29300`）兴起的根本原因。

#### 3. 生成后的混音、动态余量与分轨后处理

端到端生成模型输出的立体声母带往往并非直接可用于商业发行的终点。工程落地通常在生成主干之后接入三项后处理工序：

1. **分轨（Stem）独立平衡与 DAW 重绘**：利用 YuE/ACE-Step 1.5 的原生双轨或多轨能力，或用 §8.4 的 SAM Audio 剥离人声、鼓组、贝斯与和声，分别施加均衡（EQ）消除中低频 $200\sim 500\ \mathrm{Hz}$ 浑浊掩蔽，并对瑕疵乐句执行式 `(8-8)` 的掩码 ODE 局部重绘。
2. **响度归一化与峰值动态余量（Headroom）**：流媒体母带通常按积分响度（如 $-14\ \mathrm{LUFS}$）与真峰值上限（$-1.0\ \mathrm{dBTP}$）控幅；模型若在扩散阶段因过高 CFG 导致波形削顶，后处理压限器也无法恢复被切平的瞬态细节。
3. **立体声相位相干检查**：44.1/48 kHz 立体声 VAE 在极低频（$< 120\ \mathrm{Hz}$）若生成左右声道反相分量，在手机单声道外放时会产生剧烈抵消，工程中常对超低频做单声道收敛处理。

<a name="sec-8-2-4"></a>

### 8.2.4 失效边界

> **本节失效边界**：纯自回归长曲模型在无周期结构锚点时，节拍相位误差按式 `(8-11)` 累积，超过 3 分钟后易出现拍速漂移、副歌旋律走样或伴奏吞噬人声；而低帧率音乐理解编码器（$\le 12.5\ \mathrm{Hz}$）在遭遇高于 $12.5$ 音符/秒的高速琶音、密集鼓滚奏或复杂复调转位时，物理采样分辨率不足会直接导致不可逆的音符碰撞与计数失准。

---

<a name="sec-8-3"></a>

## 8.3 [★★ 进阶选读] 视频配音（V2A Foley）与原生音视频联合生成（SSOT：MMAudio、LTX-2、Ovi）

给无声视频配音（Video-to-Audio, V2A）与“一步同时生成同步画面与声音”的**原生音视频联合生成（Joint Audio-Video Generation, JAVG）**，是 2025～2026 年多模态生成领域最具颠覆性的范式转移。两类任务共同面对一道比语义匹配苛刻得多的硬门槛：**毫秒级跨模态物理同步**。

<a name="sec-8-3-1"></a>

### 8.3.1 音画同步的感知物理门槛与 DeSync 互相关推导

#### 1. 心理声学不对称容忍窗口

人类视觉与听觉神经通路存在天然传导时差，且大脑习惯于物理世界里“光速远快于声速、声音通常略晚于画面抵达”的日常经验。依据国际电信联盟 ITU-R BT.1359 广播同步标准与心理声学实测，观众对音画不同步的容忍窗口呈显著**不对称性**：

$$-45\ \mathrm{ms} \;\le\; \Delta_{\mathrm{AV}} \;\le\; +125\ \mathrm{ms} \tag{8-12}$$

其中负值 $\Delta_{\mathrm{AV}} < 0$ 表示声音早于画面，正值 $\Delta_{\mathrm{AV}} > 0$ 表示声音晚于画面。对于近景敲击、关门、脚步声与口型对白等硬瞬态拟音，专业制作通常要求更严苛的 $|\Delta_{\mathrm{AV}}| \le 50\ \mathrm{ms}$。一旦声音超前画面超过 $45\ \mathrm{ms}$，大脑会立刻产生强烈的“因果倒置”违和感；而声音滞后超过 $125\ \mathrm{ms}$，口型与撞击感便彻底脱节。

#### 2. 起始点包络互相关 `DeSync` 估计与亚帧抛物线细化

为在纯 CPU 下精确测量生成拟音与视觉撞击时间轴的偏移（对应 [`av_sync_sam_audio.py`](../codes/chapters/ch08/core/av_sync_sam_audio.py) 与实验 `E08-10`），先从音频 STFT 对数幅度谱提取半波整流**频谱通量起始点包络（Spectral Flux Onset Envelope）**：

$$a[\ell] = \frac{1}{K}\sum_{k=0}^{K-1} \max\!\Big(0,\; \ln\bigl(1 + 10|X[k,\ell]|\bigr) - \ln\bigl(1 + 10|X[k,\ell-1]|\bigr)\Big) \tag{8-13}$$

设视频运动冲击包络 $v[\ell]$ 与音频起始点包络 $a[\ell]$ 统一采样在帧率 $f_r$（如 $100\ \mathrm{Hz}$，每帧 $10\ \mathrm{ms}$）并去均值。在候选整数延迟 $k \in [-L_{\max}, +L_{\max}]$ 上计算归一化互相关函数：

$$R[k] = \frac{\sum_{\ell} \tilde{v}[\ell]\,\tilde{a}[\ell + k]}{\|\tilde{\mathbf{v}}\|_2\,\|\tilde{\mathbf{a}}\|_2}, \qquad k^* = \arg\max_{k} R[k] \tag{8-14}$$

式 `(8-14)` 中正偏移 $k > 0$ 表示 $a[\ell + k]$ 对齐 $v[\ell]$，即声音比画面晚到。为突破整数帧 $10\ \mathrm{ms}$ 的量化步阶，在峰值邻域三点 $(R[k^*-1], R[k^*], R[k^*+1])$ 上拟合二次抛物线，求其导数为零的解析顶点偏移 $\delta^*$：

$$\delta^* = \frac{R[k^* - 1] - R[k^* + 1]}{2\bigl(R[k^* - 1] - 2R[k^*] + R[k^* + 1]\bigr)}, \qquad \hat{\Delta}_{\mathrm{AV}} = \frac{k^* + \delta^*}{f_r} \times 1000\ \mathrm{ms} \tag{8-15}$$

**退化极限与实验验证**：当两包络完全同步且对称时，$R[k^*-1] = R[k^*+1]$，式 `(8-15)` 给出 $\delta^* = 0$。在实验 `E08-10` 中，对 $\{-80, -30, 0, +40, +120, +200\}\ \mathrm{ms}$ 六组已知真值延迟测试，互相关加抛物线细化的最大估计误差仅为 **$0.0112\ \mathrm{ms}$**，准确将 $-80\ \mathrm{ms}$ 与 $+200\ \mathrm{ms}$ 判为超限，而将 $-30, 0, +40, +120\ \mathrm{ms}$ 判为位于人类容忍带内。

#### 3. 异构帧率缩放 RoPE 与流式音频汇聚词元（Audio Sink Token）

在神经网络内部同步视频与音频面临一个基础几何矛盾：视频潜帧通常运行在 $r_v \in \{8, 24, 25\}\ \mathrm{FPS}$，而音频潜序列运行在 $r_a \in \{21.5, 25, 43.07\}\ \mathrm{Hz}$。若两边共用相同基频 $\theta_j = 10000^{-2j/d_h}$ 的标准 1D RoPE，在同一物理时刻 $t_{\mathrm{sec}}$，视频位置编号 $p_v = r_v t_{\mathrm{sec}}$ 与音频编号 $p_a = r_a t_{\mathrm{sec}}$ 并不相等，导致跨模态注意力点积的相对相位随时间剧烈漂移。

**MMAudio**（`2412.15322`）与 **Ovi**（`2510.01284`）采用**缩放 RoPE（Scaled RoPE）**完美消除这一漂移：按帧率比值 $r_v / r_a$ 缩放音频侧旋转角频率：

$$\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})} \cdot \frac{r_v}{r_a} \implies \theta_j^{(\mathrm{aud})}\, p_a = \left(\theta_j^{(\mathrm{vid})} \frac{r_v}{r_a}\right)\!(r_a t_{\mathrm{sec}}) = \theta_j^{(\mathrm{vid})}\, p_v \tag{8-16}$$

实验 `E08-11` 对比 $r_v = 25\ \mathrm{Hz}$ 与 $r_a = 43.0664\ \mathrm{Hz}$：在 $t_{\mathrm{sec}} = 1.0\ \mathrm{s}$ 时，未缩放 RoPE 的最大包裹相位误差高达 $3.0705\ \mathrm{rad}$（几乎完全反相！），而式 `(8-16)` 缩放后在 $1.0\ \mathrm{s}$ 与 $3.5\ \mathrm{s}$ 处相位误差均压至机器精度 $10^{-15}\ \mathrm{rad}$。

在流式块因果音视频联合生成（如 **OmniForcing**，`2603.11647`）中，还存在另一类数值隐患：同一秒内视频时空块词元数远高于稀疏的音频词元，当画面静默或无发声物体时，Softmax 注意力被迫将 $100\%$ 权重硬挤到弱相关噪声音频键上，引发梯度震荡与底噪放大。

OmniForcing 在音频流前端拼接一个固定采用**单位矩阵 RoPE（零旋转）**的可学习**音频汇聚词元（Audio Sink Token）** $(\mathbf{k}_{\mathrm{sink}}, \mathbf{v}_{\mathrm{sink}})$，在无声段安全吸收冗余注意力质量。实验 `E08-11` 显示，汇聚词元吸收了 $74.08\%$ 的冗余权重，将噪声输出范数从 $2.0799$ 压降至 $0.5390$。

![图43 音画同步与 +120 ms 滞后拟音的互相关 DeSync 曲线及 ITU-R BT.1359 不对称感知容忍窗口](../figures/fig43_ch08_av_sync_offset_curve.png)

> **试听对比（共享导出增益 `0.6680`，请先调低音量，勿开自动播放）**：以下两段由 [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) 确定性合成的 $16\ \mathrm{kHz}$ 拟音对应四个视觉撞击节拍 $[0.40, 1.00, 1.60, 2.20]\ \mathrm{s}$，均通过 `MANIFEST.json` 与 `--check` 校验。
>
> | 音频文件 | 共享增益 | RMS / Peak (dBFS) | 实测 `DeSync` | 听觉与节拍观察要点 |
> |---|---|---|---|---|
> | [`ch08_av_in_sync.wav`](../codes/chapters/ch08/audio/ch08_av_in_sync.wav) | `0.6680` | $-27.22$ / $-1.11$ | **$+0.01\ \mathrm{ms}$** | 4 次敲击严格落于基准视觉撞击点，位于 $\pm 50\ \mathrm{ms}$ 拟音同步区 |
> | [`ch08_av_desync_120ms.wav`](../codes/chapters/ch08/audio/ch08_av_desync_120ms.wav) | `0.6680` | $-26.95$ / $-1.75$ | **$+119.98\ \mathrm{ms}$** | 整体后移 $+120\ \mathrm{ms}$，已贴近 $+125\ \mathrm{ms}$ 人类滞后容忍红线，对比听辨拖拍感清晰 |

<a name="sec-8-3-2"></a>

### 8.3.2 同步 Foley 配音：从语义适配器到 MMAudio 与 HunyuanVideo-Foley

视频配音（V2A）在 2023～2026 年走过了从“语义级粗配乐”到“帧级精确拟音”的两代跃迁：

1. **早期语义桥接与适配器阶段（2023～2024）**：**V2A-Mapper**（`2308.09300`）把 CLIP 视频向量线性映射到 AudioLDM 的 CLAP 文本空间，仅保语义不保同步；**Seeing and Hearing**（`2402.17723`）在推理期借助 ImageBind 潜空间分类器引导桥接冻结音视频模型；**FoleyCrafter**（`2407.01494`）首次在预训练 T2A LDM 中并行注入语义适配器与时间起始点控制器；**MultiFoley**（`2411.17698`）进一步支持“无声视频 + 文本 + 参考材质音频”三条件 48 kHz 可控拟音。
2. **专用多模态流匹配同步阶段（2024 末～2026）**：
   - **MMAudio**（SSOT，Cheng 等，`arXiv:2412.15322`）：打破“单靠音视频配对数据不够大”的瓶颈，用**多模态扩散变换器（MM-DiT）**在海量“音频—文本”与“音频—视频”语料上从零联合训练 OT-CFM。视觉端采用双速编码：**8 FPS CLIP** 负责全局场景语义，**25 FPS Synchformer**（`arXiv:2401.16423`）提取高帧率运动同步特征，并通过逐帧 AdaLN 调制与式 `(8-16)` 缩放 RoPE 注入音频潜网格，配合 BigVGAN 声码器在约 $1.23\ \mathrm{s}$ 内合成 $8\ \mathrm{s}$ 高同步 44.1 kHz 拟音。
   - **DeepSound-V1**（`arXiv:2503.22208`）：引入 MLLM 分步思维链，在生成前先识别画外音与镜头剪辑错位，剔除与画面无关的干扰文本描述。
   - **HunyuanVideo-Foley**（腾讯，`arXiv:2508.16930`）：在连续 **DAC-VAE** 潜空间上构建“$N_1$ 层多模态融合块 + $N_2$ 层单模态音频块”的混合 DiT，以 CLAP 编码文本、SigLIP-2 编码视频，并关键性地引入式 `(8-9)` 的 **REPA 对齐损失**锚定冻结 **ATST-Frame** 声学表征，有效抑制视觉梯度淹没声学细节的模态竞争。
   - **Mirelo SFX 2.0（商业制作引擎注记，2026-10）**：无公开 arXiv 论文，代表工业级锁帧拟音落地形态——支持长达 10 分钟长镜头锁帧配音，具备**保留原片人声（Preserve Speech）**、负向提示词抑制与 DAW 分轨导出能力。

<a name="sec-8-3-3"></a>

### 8.3.3 原生音视频联合生成（JAVG）：LTX-2、Ovi、JavisDiT++ 与流式 OmniForcing

“先生成无声视频、再由 V2A 模型后配音”的级联管线存在一个结构性天花板：视频生成器在画嘴唇开合、乐手拨弦或液体倾倒时并不知道对应的声音波形，后配音模型只能被动追赶画面，极易在人物对白口型、复杂乐器演奏和画外声因果关系上露馅。2025～2026 年，行业迎来**原生音视频联合生成（JAVG）**的范式拐点——在同一个扩散或流匹配主干内，把时空视频块与时间音频潜帧从噪声同步去噪出来。

![图114 原生音视频联合扩散主干（LTX-2 / Ovi 对称双塔双向跨模态注意力与缩放 RoPE 对齐）](../figures/fig114_concept_joint_av_ltx2.png)

读**图 114** 时，可以把握开源 JAVG 在两条主流拓扑间的清晰分工：一类是以 **LTX-2** 为代表的**统一混合主干**，音频与视频潜词元在共享 DiT 内部经缩放 RoPE 直接做双向联合注意力，再经两阶段同步超分输出高帧率音画；另一类是以 **Ovi** 与 **UniVerse-1** 为代表的**对称双塔深缝合（Twin-Backbone / Expert Stitching）**，复刻已有强大视频 DiT 主干并镜像一座同规格音频 DiT，在每个 Transformer 块内插入双向交叉注意力，从而最大化复用成熟视频先验并大幅压低从零共训算力。下表汇总 2025～2026 年商业与开源 JAVG 旗舰谱系：

| 代表系统 | 时间与出处 | 联合架构与同步机制 | 核心能力与工程定位 |
|---|---|---|---|
| **Veo 3 / Veo 3.1**（Google DeepMind） | 2025-05 起（闭源） | 统一时空视频块与音频潜词元同步去噪扩散 | 商业先驱，原生输出口型同步对白、物理拟音与立体声环境音（3.1 支持 4K / 48 kHz） |
| **Sora 2 / Pro**（OpenAI） | 2025～2026（闭源） | 物理感知音视频联合时空变换器 + 机位控制 | 原生集成场景对白、声景与运镜连贯性 |
| **JavisDiT / JavisDiT++** | 2025-03, `2503.23377` / 2026-02, `2602.19163` | 联合音视频 DiT + 层次时空先验同步（HiST-Sypo）与联合自注意力 | 早期开源 JAVG 开拓者，配套发布评估基准 JavisBench |
| **UniVerse-1** | 2025-09, `2509.06155` | **专家缝合（Expert Stitching）**：逐块融合预训练视频 DiT（Wan 2.1）与音频 DiT | 规避从零联合预训练巨额成本，强化环境声与语音口型同步 |
| **Ovi**（SSOT，Character.AI & Yale） | 2025-10, `2510.01284` | **双塔对称融合**：5B 预训练视频 DiT（Wan 2.2）镜像配对 5B 音频 DiT + 逐块双向交叉注意力 + **缩放 RoPE** | 纯数据驱动的多人自然口型同步与情境拟音，无需外部人脸框检测器 |
| **LTX-2**（SSOT，Lightricks） | 2026-01, `2601.03233` | 开源统一 T2AV / A2V DiT，支持两阶段同步超分与 FP8/NVFP4 消费级量化蒸馏路径 | 开源社区落地最广的生产级 JAVG 底座，兼顾高清画质与低门槛推理 |
| **OmniForcing** | 2026-03, `2603.11647` | 将离线双向 JAVG 教师（如 LTX-2）经**联合自强迫蒸馏**转为流式块因果生成器，配不对称块因果对齐与**音频汇聚词元** | 在单卡上实现约 **25 FPS 实时流式**音视频联合生成（首帧延迟约 $0.7\ \mathrm{s}$） |

<a name="sec-8-3-4"></a>

### 8.3.4 失效边界

> **本节失效边界**：**AV-Phys Bench**（`arXiv:2605.07061`，2026-05）的系统评测表明，无论是闭源旗舰还是开源 JAVG 模型，在面对**反物理常识提示（Anti-AV-Physics）**（例如“羽毛落在棉花上发出沉重铁锤撞击声”）或跨房间声学环境突变时，仍会频繁屈服于视觉先验而违背指令，或在超过 10 秒的长流式滚动中出现暴露偏差引发的音画缓漂；此外，当画面主体被遮挡、离开视野或多人同时低声交谈时，基于 2D 视觉特征的对齐信号会迅速退化。

---

<a name="sec-8-4"></a>

## 8.4 指令音频编辑与通用提示分离（SSOT：Meta SAM Audio）

在音频后期、电影混音与智能体降噪前端中，用户常常不是想“从无到有生成一段新声音”，而是希望**精准手术式地改动一段已有录音**：把街道采访里的鸣笛去掉、把乐队排练录音里的主音吉他单独抽出来、或者只把第 3 秒到第 5 秒的掌声替换成雨声。这一领域在 2023～2026 年完成了从**判别式时频掩码**向**生成式多模态提示流匹配双轨分离**的范式跨越。

<a name="sec-8-4-1"></a>

### 8.4.1 从判别掩码到生成式流匹配编辑：AUDIT、AudioSep、FlowSep 与 InstructAudio

早期的文本查询源分离与指令编辑沿着两条互补路径演进：

1. **判别式时频掩码（AudioSep，`arXiv:2308.05037`）**：用冻结 CLAP 文本编码器引导 ResUNet 在复数/幅度 STFT 上预测连续软掩码 $M(k,\ell) \in [0, 1]$，再乘以混音谱图得到目标源。这类判别方法天然满足能量守恒、计算极快，但在**高密度重叠混音**中面临根本局限——当目标声源与干扰声源在同一时频格上能量完全重叠且相位搅混时，纯乘法掩码无论怎么调节，要么残留明显串音（Bleed），要么挖空频谱造成“水下金属音”音乐噪声。
2. **生成式潜扩散与流匹配编辑（AUDIT、AudioEditor、FlowSep、InstructAudio）**：
   - **AUDIT**（`arXiv:2304.00830`）：将待编辑输入音频潜变量与 T5 指令（增、删、替、补、超分）同时送入潜扩散模型，免去了用户撰写完整目标长字幕的繁琐。
   - **AudioEditor**（`arXiv:2409.12466`）：探索无需重训的零样本编辑，通过 DDIM 零文本反演与交叉注意力图替换实现局部声源修改。
   - **FlowSep**（`arXiv:2409.07614`）：用梅尔 VAE 潜空间的**生成式 OT-CFM 流匹配**取代判别掩码，利用生成先验直接重绘被遮蔽的谐波细节，显著缓解密集混音中的串音与挖空伪影。
   - **InstructAudio**（`arXiv:2511.18487`）：统一自然语言对话式指令解析与语音/音乐联合生成编辑，向通用音频编辑智能体迈进。

然而，上述模型仍存在两大缺口：**第一，提示模态单一**——纯文本难以区分“画面左边那个穿红衣的说话人”或“仅在第 1.2～2.8 秒响起的那一声咳嗽”；**第二，单轨生成缺乏守恒约束**——纯生成式分离器若只输出目标音轨，容易凭空幻觉出原混音里并不存在的音符或丢掉微弱背景细节。**Meta SAM Audio** 正是为一次性填补这两大缺口而生。

<a name="sec-8-4-2"></a>

### 8.4.2 Meta SAM Audio 深度架构解剖：DAC-VAE 双轨潜空间与三模态提示

**Meta SAM Audio**（`arXiv:2512.18099`，2025-12）将计算机视觉中“万物分割（Segment Anything）”的交互范式完整迁移到了 $48\ \mathrm{kHz}$ 通用音频世界，以单一流匹配 DiT 底座统一语音、音乐与环境声分离。其底层设计可拆解为四项精妙的工程架构：

#### 1. 48 kHz DAC-VAE 连续潜空间与通道拼接双轨输出

SAM Audio 改造了 Descript Audio Codec（DAC），移除离散 RVQ 量化瓶颈并替换为连续高斯变分自编码器（**DAC-VAE**），把 $48\ \mathrm{kHz}$ 全频带波形压缩到 **$25\ \mathrm{Hz}$**（每帧 $40\ \mathrm{ms}$，精确压缩比 $48{,}000 / 25 = 1{,}920\times$），每条音频流表示为连续潜矩阵 $\mathbf{z} \in \mathbb{R}^{T \times 128}$。

与以往只预测单一目标音轨的分离器不同，SAM Audio 将**目标声源潜变量** $\mathbf{z}_{\mathrm{tgt}} \in \mathbb{R}^{T \times 128}$ 与**残余背景潜变量** $\mathbf{z}_{\mathrm{res}} \in \mathbb{R}^{T \times 128}$（即混音中除目标以外的全部声音）沿通道维直接拼接，构成 $\mathbb{R}^{T \times 256}$ 的联合流匹配生成目标：

$$\mathbf{x}_1 = \bigl[\mathbf{z}_{\mathrm{tgt}} \;\|\; \mathbf{z}_{\mathrm{res}}\bigr] \in \mathbb{R}^{T \times 256}, \qquad \mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{T\times 256}) \tag{8-17}$$

这一双轨联合输出结构迫使模型在每一步去噪中同时对“留下什么”和“剥离什么”负责，从几何上施加软能量守恒约束，显著抑制跨轨串音泄漏与无中生有的生成幻觉。

![图115 Meta SAM Audio 48 kHz DAC-VAE 双轨通道拼接流匹配与三模态提示注入架构](../figures/fig115_concept_sam_audio_dual_stem.png)

#### 2. 混音基底与三模态提示注入拓扑

观察**图 115**，SAM Audio 的 DiT 主干同时接收混音编码与三类可任意组合的提示信号，并依据各模态的时空属性采用差异化注入路径：

| 条件输入 | 前端编码器 | 潜空间维度与对齐机制 | 注入 DiT 的方式 |
|---|---|---|---|
| **原始混音基底** | 冻结 DAC-VAE 编码器 | $\mathbf{z}_{\mathrm{mix}} \in \mathbb{R}^{T \times 128}$（严格 25 Hz 帧对齐） | 与噪声状态 $\mathbf{x}_\tau \in \mathbb{R}^{T\times 256}$ 沿**通道维拼接** |
| **文本描述提示** | 冻结 **T5-base** | 变长词元序列全局语义嵌入 $\mathbf{c}_{\mathrm{text}}$ | 经每个 DiT 块内的**专用交叉注意力层**注入 |
| **视觉对象掩码序列** | Meta **PE-AV**（配 SAM 2 掩码） | 逐帧视觉发声目标特征重采样至 25 Hz 得到 $\mathbf{c}_{\mathrm{vis}}$ | 沿**通道维拼接**至 25 Hz 潜网格 |
| **时间跨度锚点（Span）** | 帧级跨度编码器 | 将起止时间戳映射为 25 Hz 帧级离散锚点（`+` 活跃 / `<sil>` 静默） | 沿**通道维拼接**至 25 Hz 潜网格 |

实验 `E08-15` 在一段 $3.0\ \mathrm{s}$（$75$ 帧）的音频上对两段起止跨度 $[(0.4, 1.0), (1.8, 2.4)]\ \mathrm{s}$ 执行编码，精确激活 $30$ 帧 `+` 锚点（占比 $40.0\%$）；与双轨潜状态、混音及视觉通道拼接后，输入宽度统一形成逐帧对齐的多模态潜张量。

#### 3. 模型规格、时间调制与辅助声学事件对齐（AED）损失

SAM Audio 开源了三个规模的流匹配 DiT 主干（参数量仅计 DiT，不含冻结 T5-base、PE-AV 与 DAC-VAE）：**`sam-audio-small`**（约 500M，12 层，第 2 块注入辅助对齐）、**`sam-audio-base`**（约 1B，16 层，第 4 块注入）与 **`sam-audio-large`**（约 3B，22 层，第 6 块注入）。需按一手资料严格标注边界：原论文未公开三档变体的精确隐藏维度、注意力头数、辅助损失权重 $\lambda_{\mathrm{aux}}$ 及外部 AED 教师检查点标识符。

架构细节上，DiT 使用共享 MLP 将流时间 $\tau \in [0, 1]$ 映射为全局调制向量，再叠加每层独立学习的深度偏置调制 AdaLN 与残差门控。训练损失将 OT-CFM 速度回归与早期中间层的冻结**音频事件检测（AED）教师表征对齐损失**相加（与 §8.1.3 的 REPA 思想同源）：

$$\mathcal{L}_{\mathrm{SAM\text{-}Audio}}(\theta) = \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1,\mathbf{c}}\!\Big[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau \mid \mathbf{z}_{\mathrm{mix}}, \mathbf{c}_{\mathrm{text}}, \mathbf{c}_{\mathrm{vis}}, \mathbf{c}_{\mathrm{span}}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\Big] + \lambda_{\mathrm{aux}}\,\mathcal{L}_{\mathrm{aux}}\!\bigl(\mathrm{MLP}_\ell(\mathbf{h}^{(\ell)}),\; \mathbf{f}_{\mathrm{AED}}\bigr) \tag{8-18}$$

#### 4. 推理管线：16 步中点 ODE、CFG 与 $k=8$ 感知重排（SAJ）

推理阶段，SAM Audio 并行采样 $k = 8$ 条高斯起点 $\mathbf{x}_0^{(j)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，每条轨迹执行 **$N = 16$ 步二阶中点 ODE 积分**并叠加 CFG。在 $w_{\mathrm{cfg}} = 3.0$ 时每条候选耗费 $64$ 次 DiT 前向（见实验 `E08-13`），再拆分为 $\hat{\mathbf{z}}_{\mathrm{tgt}}^{(j)}, \hat{\mathbf{z}}_{\mathrm{res}}^{(j)}$ 解码为 $48\ \mathrm{kHz}$ 双轨波形。

随后，系统引入**测试时计算扩展（Test-Time Reranking）**：利用冻结 **CLAP**（或视觉任务下的 ImageBind）与专用无参考感知裁判模型 **SAM-Audio-Judge（SAJ）** 对 $k = 8$ 组候选打分，择优输出最终分离结果。

<a name="sec-8-4-3"></a>

### 8.4.3 双轨能量守恒、SI-SDR 尺度不变性与 Best-of-k 重排推导

#### 1. SI-SDR 精确推导与正尺度不变性证明

在源分离任务中，不同模型输出增益略有差异并不会影响听感，因此评测采用**尺度不变信噪失真比（SI-SDR）**。设去均值后的真实目标波形为 $\mathbf{s} \in \mathbb{R}^{N}$，模型估计波形为 $\hat{\mathbf{s}} \in \mathbb{R}^{N}$。先在射线 $\{ \alpha \mathbf{s} \mid \alpha \in \mathbb{R} \}$ 上寻找与 $\hat{\mathbf{s}}$ 欧氏距离最小的正交投影点 $\mathbf{s}_{\mathrm{tgt}} = \alpha^* \mathbf{s}$：

$$\alpha^* = \arg\min_{\alpha} \|\hat{\mathbf{s}} - \alpha \mathbf{s}\|_2^2 = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad \mathbf{e}_{\mathrm{noise}} = \hat{\mathbf{s}} - \alpha^* \mathbf{s}, \qquad \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}}) = 10\log_{10}\frac{\|\alpha^*\mathbf{s}\|_2^2}{\|\hat{\mathbf{s}} - \alpha^*\mathbf{s}\|_2^2} \tag{8-19}$$

下面逐步验证其**严格正尺度不变性**：将估计波形整体缩放任意正倍数 $c > 0$ 得到 $\hat{\mathbf{s}}' = c\hat{\mathbf{s}}$，代入式 `(8-19)` 计算新的投影系数与误差项：

$$\begin{aligned}
\alpha' &= \frac{\langle c\hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2} = c\,\alpha^*, \qquad
\mathbf{e}_{\mathrm{noise}}' = c\hat{\mathbf{s}} - (c\alpha^*)\mathbf{s} = c\,\mathbf{e}_{\mathrm{noise}}, \\
\mathrm{SI\text{-}SDR}(\mathbf{s}, c\hat{\mathbf{s}}) &= 10\log_{10}\frac{\|c\alpha^*\mathbf{s}\|_2^2}{\|c\mathbf{e}_{\mathrm{noise}}\|_2^2} = 10\log_{10}\frac{c^2\|\alpha^*\mathbf{s}\|_2^2}{c^2\|\mathbf{e}_{\mathrm{noise}}\|_2^2} = \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}})
\end{aligned} \tag{8-20}$$

**退化极限与数值验证**：由投影正交性 $\langle \mathbf{s}_{\mathrm{tgt}}, \mathbf{e}_{\mathrm{noise}} \rangle = 0$，若 $\hat{\mathbf{s}}$ 含与 $\mathbf{s}$ 正交且功率为目标 $1/100$ 的噪声，无论缩放几倍，式 `(8-19)` 均严格给出 $10\log_{10}(100) = 20.00\ \mathrm{dB}$；实验 `E08-14` 将估计波形放大 $3.7\times$ 后，SI-SDR 差异小于 $4\times 10^{-13}\ \mathrm{dB}$。

#### 2. 双轨线性混音守恒投影与 Best-of-$k$ 重排收益边界

对于双轨分离输出 $(\hat{\mathbf{s}}_{\mathrm{tgt}}, \hat{\mathbf{s}}_{\mathrm{res}})$，定义混音一致性残差 $\mathbf{e}_{\mathrm{cons}} = \mathbf{x}_{\mathrm{mix}} - (\hat{\mathbf{s}}_{\mathrm{tgt}} + \hat{\mathbf{s}}_{\mathrm{res}})$ 及相对守恒误差 $\epsilon_{\mathrm{cons}} = \|\mathbf{e}_{\mathrm{cons}}\|_2 / \|\mathbf{x}_{\mathrm{mix}}\|_2$。

若工程需要硬性保证双轨求和与原混音严格零失真重合（例如电影母带单轨替换），只需对无约束估计施加正交最小二乘守恒投影：

$$\tilde{\mathbf{s}}_{\mathrm{tgt}} = \hat{\mathbf{s}}_{\mathrm{tgt}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}}, \qquad \tilde{\mathbf{s}}_{\mathrm{res}} = \hat{\mathbf{s}}_{\mathrm{res}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}} \implies \tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}} \tag{8-21}$$

实验 `E08-14` 验证，式 `(8-21)` 可将无约束双轨 $9.85\%$ 的相对守恒误差压至机器零（$6.7\times 10^{-17}$），同时维持 $+15.61\ \mathrm{dB}$ 的高 SI-SDRi 净增益。

最后看测试时重排（Best-of-$k$）的统计收益与失效边界：设 $k$ 条随机 ODE 候选的真实质量 $Q_j$ 与代理裁判分 $S_j = w_{\mathrm{clap}} s_{\mathrm{clap},j} + w_{\mathrm{saj}} s_{\mathrm{saj},j}$ 服从联合正态相关分布（相关系数 $\rho \in [0, 1]$），选取 $j^* = \arg\max_j S_j$ 带来的期望真实质量提升正比于相关性乘以标准正态次序统计量期望 $\mathbb{E}[\max_{1\le j \le k} Z_j]$：

$$\Delta Q_{\mathrm{Bo}k} = \mathbb{E}\!\left[Q_{j^*} - \bar{Q}\right] \approx \rho\,\sigma_Q\,\mathbb{E}\!\left[\max_{1 \le j \le k} Z_j\right] \tag{8-22}$$

实验 `E08-16` 直观呈现了式 `(8-22)` 的两面性：当 CLAP + SAJ 与真实 SI-SDR 强正相关时，候选数 $k = 1 \to 2 \to 4 \to 8$ 带来单调的真实分离增益（$0.0 \to +1.46 \to +2.06 \to +2.90\ \mathrm{dB}$），同时体现出清晰的对数边际收益递减；而一旦裁判在分布外场景与真实听感脱钩（$\rho \approx 0$），重排收益坍缩至噪声水平（$+0.29\ \mathrm{dB}$），反而白白消耗 $8\times$ 推理算力。

![图44 Meta SAM Audio 双轨混音能量守恒审计、SI-SDRi 分离提升与 Best-of-k 重排增益曲线](../figures/fig44_ch08_sam_audio_stem_snr.png)

> **试听对比（四轨共享导出增益 `0.7879`，请先调低音量，勿开自动播放）**：以下四段由 [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) 确定性合成的 $16\ \mathrm{kHz}$ 音频直观演示“目标和弦 + 打击乐残余 = 线性混音”以及仅凭混音执行的盲双轨守恒分离效果（无真值泄露）。
>
> | 音频文件 | 共享增益 | RMS / Peak (dBFS) | 相对目标 `SI-SDR` | 听觉与分离审计观察要点 |
> |---|---|---|---|---|
> | [`ch08_chord_target.wav`](../codes/chapters/ch08/audio/ch08_chord_target.wav) | `0.7879` | $-16.97$ / $-7.75$ | 基准锚点 | 纯净 C–F–G–C 四小节持续谐波和弦（目标轨） |
> | [`ch08_percussion_residual.wav`](../codes/chapters/ch08/audio/ch08_percussion_residual.wav) | `0.7879` | $-20.45$ / $-5.03$ | 背景干扰轨 | 16 拍宽带清脆军鼓与沙锤瞬态打击乐（残余轨） |
> | [`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav) | `0.7879` | $-15.36$ / $-1.11$ | $+3.47\ \mathrm{dB}$ | 两轨精确线性波形叠加，密集打击乐显著遮蔽和弦平稳尾音 |
> | [`ch08_sam_separated_target.wav`](../codes/chapters/ch08/audio/ch08_sam_separated_target.wav) | `0.7879` | $-18.32$ / $-7.87$ | **$+15.81\ \mathrm{dB}$** | 盲双轨软维纳分离结果：**SI-SDRi 达 $+12.33\ \mathrm{dB}$**，残余串音比仅 $0.36\%$，守恒误差 $0.0$ |

<a name="sec-8-4-4"></a>

### 8.4.4 失效边界

> **本节失效边界**：基于 16 步中点 ODE + CFG + $k=8$ 候选重排的生成式双轨分离方案（如 Meta SAM Audio）单次推理需要 $8 \times 64 = 512$ 次 DiT 前向，属于**离线高精度后制架构**，不适用于要求低于 $50\ \mathrm{ms}$ 延迟的实时通话降噪（实时语音增强归口第 14 章）；同时，若无参考裁判模型（CLAP / SAJ）面对冷门乐器或复杂声学混响失准（$\rho \to 0$），增加 $k$ 值不仅无法提升分离保真度，还会放大偏置选出听感失真的候选。

---

<a name="sec-8-5"></a>

## 8.5 失效边界与 16 道练习（E08-01 ～ E08-16）

<a name="sec-8-5-1"></a>

### 8.5.1 全章核心机制失效边界总表

在运行本章零 GPU 实验前，先用一张速查表收束四组核心机制的一句话可证伪失效边界与工程替代手段：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代/补救手段 |
|---|---|---|---|
| **OT-CFM + AdaLN-Zero + Dual-CFG** | $10\sim 25$ 步非自回归高保真音效与音乐生成 | 引导权重 $w > 7$ 时潜向量越界触发 VAE 削波失真；超过 3 个精确重叠事件时易漏检倒序 | 扫参锁定 $w \in [2.5, 5.0]$ 甜点区；接入 ThinkSound 思维链剧本或显式时间戳条件 |
| **开环自回归全曲音乐 LM** | 歌词咬字强、风格多变的中短片段 | 缺少段落锚点时拍速误差按式 `(8-11)` 无界累积，超过 3 分钟后出现明显抢拍与调性漂移 | 切换为混合 LM 蓝图规划 + 全局时间网格流匹配 DiT（ACE-Step 1.5 / DiffRhythm 2） |
| **低帧率音频 MLLM 与 V2A/JAVG** | 常规节奏乐曲理解与单镜头清晰音画同步 | $12.5\ \mathrm{Hz}$ 编码遇高速三十二分音符触发 $\ge 37\%$ 帧碰撞坍缩；反物理常识提示易屈服视觉先验 | 融合符号乐谱条件或高帧率前端；配 25 FPS Synchformer + REPA 与音频汇聚词元 |
| **生成式双轨流匹配分离（SAM Audio）** | 离线多模态高精度声源分离与后期编辑 | $k=8$ 候选配 16 步中点 ODE 达 512 NFE 无法实时流式；裁判与听感失配（$\rho\approx 0$）时重排失效 | 实时通话改用因果流式增强（第 14 章）；后制叠加式 `(8-21)` 硬守恒投影并人工抽检 |

<a name="sec-8-5-2"></a>

### 8.5.2 16 道零 GPU 练习（E08-01 ～ E08-16）

以下 16 道练习均配有纯 NumPy 零 GPU 确定性实现，入口位于 [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py)，底层算法核拆分为 [`flow_matching_dit.py`](../codes/chapters/ch08/core/flow_matching_dit.py) 与 [`av_sync_sam_audio.py`](../codes/chapters/ch08/core/av_sync_sam_audio.py)，配套 6 段确定性试听音频由 [`generate_ch08_audio.py`](../codes/chapters/ch08/examples/generate_ch08_audio.py) 生成。在仓库根目录运行以下命令即可一次性验证全部 16 组数值结果（总耗时低于 $0.1\ \mathrm{s}$）：

```bash
.venv/bin/python -m codes.chapters.ch08.chapter08_experiments
.venv/bin/python -m codes.chapters.ch08.examples.generate_ch08_audio --check
```

全部 16 道练习按基础建模与前沿音画/分离系统划分为两层，建议先掌握核心 DiT 与流匹配推导，再深入跨模态对齐与 SAM Audio 进阶题：

| 练习分层 | 题号范围 | 核心主题与对应小节 |
|---|---|---|
| **基础与核心练习** | `E08-01` ～ `E08-10` | AdaLN-Zero、$v$-预测与 OT-CFM、时长条件、Dual-CFG、掩码修复与 REPA（§8.1）、长曲节拍漂移与符号互补（§8.2）、音画互相关 DeSync（§8.3） |
| **★ 进阶与前沿延伸练习** | `E08-11` ～ `E08-16` | 缩放 RoPE 与音频汇聚词元、闭式 FAD/CLAP（§8.3）、SAM Audio 双轨 DAC-VAE、能量守恒投影、时间跨度锚点与 Best-of-$k$ 重排（§8.4） |

<a id="e08-01"></a>

#### E08-01：DiT AdaLN-Zero 零初始化恒等映射与非零调制

在 $4\times 8$ 随机潜序列 $\mathbf{X}$（种子 $801$）与 $\tau = 0.35$ 对应的 $16$ 维正弦时间步嵌入 $\mathbf{c}_\tau$ 上运行单个 AdaLN-Zero DiT 块，满足式 `(8-1)`～`(8-2)`。

1. 将调制层权重与偏置置零，验证输出相对输入的无穷范数误差，并在 $2\times 4$ 切片上用中心有限差分检验输入雅可比矩阵 $\partial \mathbf{Z}/\partial \mathbf{X}$ 与单位阵 $\mathbf{I}_8$ 的偏差。
2. 将调制权重改为标准差 $0.25$ 的随机初始化，测量条件输出位移 $\|\mathbf{Z} - \mathbf{X}\|_2$ 与注意力残差门控范数 $\|\boldsymbol{\alpha}_1\|_2$。

**参考答案**：当 $\mathbf{W}_{\mathrm{mod}} = \mathbf{0}$ 且 $\mathbf{b}_{\mathrm{mod}} = \mathbf{0}$ 时，六路调制向量全部恒等于零。代入式 `(8-2)` 得到 $\mathbf{Y} = \mathbf{X} + \mathbf{0} = \mathbf{X}$ 以及 $\mathbf{Z} = \mathbf{Y} + \mathbf{0} = \mathbf{X}$，实测最大绝对误差为精确 $0.0$。中心有限差分计算出的 $8\times 8$ 输入雅可比与单位阵最大偏差仅 $1.4\times 10^{-10}$，严格满足恒等梯度透传。

启用随机非零调制权重后，门控通道开启，注意力门控范数达到 $\|\boldsymbol{\alpha}_1\|_2 = 0.410798$，DiT 块对潜序列施加 $\|\mathbf{Z} - \mathbf{X}\|_2 = 1.791313$ 的非零条件位移。

零初始化确保深层音频 DiT 在训练起步阶段退化为平滑恒等通道，避免随机噪声在几十层残差块中逐层放大导致梯度失稳。

<a id="e08-02"></a>

#### E08-02：$v$-预测潜扩散的精确反演与极低信噪比稳健性

在余弦保方差调度 $\alpha_\tau = \sin(\frac{\pi}{2}\tau)$、$\sigma_\tau = \cos(\frac{\pi}{2}\tau)$ 下，取四维干净潜向量 $\mathbf{z}_1 = (1.2, -0.8, 0.5, -1.5)^\top$ 与噪声 $\boldsymbol{\epsilon} = (-0.4, 0.9, -1.1, 0.7)^\top$。在 $\tau \in \{0.05, 0.50, 0.95\}$ 处分别计算对数信噪比、验证式 `(8-4)` 还原 $\mathbf{z}_1$ 的数值误差，并对比 $\tau = 0.05$ 时 $\epsilon$-预测与 $v$-预测的重建误差放大系数。

**参考答案**：由 $\alpha_\tau^2 + \sigma_\tau^2 = 1$ 可得三处时间步对应的信噪比 $\mathrm{SNR}(\tau) = 10\log_{10}(\alpha_\tau^2/\sigma_\tau^2)$ 依次为 $-22.08\ \mathrm{dB}$、$0.0\ \mathrm{dB}$ 与 $+22.08\ \mathrm{dB}$。按式 `(8-4)` 执行 $\hat{\mathbf{z}}_1 = \alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau$，三处重建最大误差仅为浮点机器精度 $2.22\times 10^{-16}$。

考察极低信噪比终点 $\tau = 0.05$（接近纯噪声）的误差传播：$\epsilon$-预测通过 $\hat{\mathbf{z}}_1 = (\mathbf{z}_\tau - \sigma_\tau \hat{\boldsymbol{\epsilon}})/\alpha_\tau$ 还原目标，会将预测误差放大 $1/\alpha_{0.05} = 12.7455$ 倍；而 $v$-预测中 $\hat{\mathbf{z}}_1$ 对速度误差的放大系数仅为 $\sigma_{0.05} = 0.9969$（严格小于 $1$）。

正因 $v$-预测在零信噪比端点无除零奇点，Stable Audio 等音频潜扩散系统才得以在完整噪声跨度内稳定训练与采样。

<a id="e08-03"></a>

#### E08-03：OT-CFM 直线流对比弯曲 VP 轨迹曲率与 ODE 截断误差

给定四维起点 $\mathbf{z}_0 = (1.0, 0.0, -0.8, 0.6)^\top$ 与终点 $\mathbf{z}_1 = (-0.5, 1.2, 0.9, -0.4)^\top$，对比式 `(8-5)` 的 OT-CFM 直线流与三角弯曲 VP 轨迹 $\mathbf{z}(\tau) = \cos(\frac{\pi}{2}\tau)\mathbf{z}_0 + \sin(\frac{\pi}{2}\tau)\mathbf{z}_1$。按式 `(8-6)` 计算两者曲折度 $\rho_{\mathrm{len}}$ 与速度曲率 $S_{\mathrm{curv}}$，并比较 Euler 与中点法（RK2）在 $1, 4, 16$ 步下的终点误差。

**参考答案**：OT-CFM 速度场为常向量 $\mathbf{z}_1 - \mathbf{z}_0$，实测曲折度 $\rho_{\mathrm{len}} = 1.000000$、速度曲率 $S_{\mathrm{curv}} = 0.0$，单步 Euler 积分误差即为精确 $0.0$。弯曲 VP 轨迹受弧线偏转影响，曲折度升至 $1.026693$，速度曲率达 $0.462397$。

在弯曲轨迹上运行两类 ODE 求解器的终点 $L_2$ 误差如下：

| 求解器与步数 | 弯曲 VP 终点 $L_2$ 误差 | 收敛特征 |
|---|---|---|
| 4 步 Euler（一阶） | $0.289519$ | 沿切线外飘，截断误差大 |
| 4 步中点法（二阶） | $0.020367$ | 较同步数 Euler 误差缩小 $14.2\times$ |
| 16 步中点法（二阶） | $0.001392$ | 步数增 $4\times$，误差压低约 $14.6\times$（接近 $O(h^2)$） |

这一数值对照从几何上解释了为何流匹配模型用极少步数便能超越传统弯曲扩散路径：路径越直，低步数 ODE 离散截断误差越小。

<a id="e08-04"></a>

#### E08-04：Stable Audio 时长条件嵌入的乐曲段落位置消歧

利用 $32$ 维 Stable Audio 风格傅里叶时长条件编码器（最大参考时长 $512\ \mathrm{s}$），编码四段时长均为 $10\ \mathrm{s}$ 的窗口：长曲前奏 $(0, 180)$、副歌 $(60, 180)$、尾奏 $(170, 180)$，以及独立短音效 $(0, 10)$。计算各窗口的归一化结束进度与两两嵌入余弦相似度。

**参考答案**：编码器联合映射归一化起点、总时长与起止相对进度。各窗口的归一化结束进度分别为：长曲前奏 $10/180 = 0.0556$、长曲尾奏 $180/180 = 1.0000$、独立短音效 $10/10 = 1.0000$。虽然同为 $10\ \mathrm{s}$ 切片，三对窗口嵌入的余弦相似度彼此显著分离：

- 长曲前奏对比长曲尾奏：余弦相似度仅 $0.3009$；
- 长曲前奏对比独立短音效：余弦相似度为 $0.4950$；
- 长曲副歌对比长曲尾奏：余弦相似度低至 $0.0614$。

借助这组显式时间坐标，定长窗口 DiT 得以区分“乐曲起手渐入”“中途展开”与“自然收束”，彻底摆脱随机裁剪训练导致的生硬截断。

<a id="e08-05"></a>

#### E08-05：Dual-CFG 速度分解、精确收缩与帕累托削波悬崖

设四维无条件与双条件速度向量分别为 $\mathbf{v}(\varnothing, \varnothing) = (0.2, -0.1, 0.15, 0.05)^\top$、$\mathbf{v}(\mathbf{c}_1, \varnothing) = (0.8, 0.3, 0.15, -0.05)^\top$ 与 $\mathbf{v}(\mathbf{c}_1, \mathbf{c}_2) = (0.9, 0.4, 0.85, 0.55)^\top$。

1. 验证式 `(8-7)` 在 $w_1 = w_2 = 4.0$ 时精确收缩为单 CFG、在 $w_1 = w_2 = 1.0$ 时恢复无引导速度，并给出单步函数评估次数（NFE）相对单 CFG 的倍数。
2. 固定 $w_1 = 3.0$、截断半径 $3.5$，扫测 $w_2 \in \{1.0, 3.0, 6.0, 10.0\}$ 下的削波失真幅度。

**参考答案**：当 $w_1 = w_2 = 4.0$ 时，式 `(8-7)` 中两项中间条件速度精确相消，相对单 CFG 的最大元素误差仅为 $4.44\times 10^{-16}$；当 $w_1 = w_2 = 1.0$ 时精确还原 $\mathbf{v}(\mathbf{c}_1, \mathbf{c}_2)$，误差仅 $5.55\times 10^{-17}$。因为每步需评估三路速度场而非两路，Dual-CFG 的单步计算开销为单 CFG 的 $3/2 = 1.5$ 倍。

固定 $w_1 = 3.0$ 扫参第二模态引导强度 $w_2$，超出半径 $3.5$ 的削波失真变化如下：

| 第二模态权重 $w_2$ | $1.0$ | $3.0$ | $6.0$ | $10.0$ |
|---|---|---|---|---|
| 削波失真（$L_2$ 溢出量） | $0.000000$ | $0.336014$ | $2.808328$ | $6.379018$ |

可见适度引导（$w_2 \approx 3$）能增强条件贴合且失真可控，一旦盲目推高至 $6$～$10$，潜向量会冲出 VAE 训练流形并引发剧烈过饱和失真。

<a id="e08-06"></a>

#### E08-06：掩码 ODE 音频局部修复（Inpainting / DAW Repainting）

构造 $32$ 帧、$6$ 通道平滑正弦潜序列 $\mathbf{z}_{\mathrm{known}}$，掩蔽中部 $12$ 帧区间 $[10, 22)$ 并在初始高斯噪声（种子 $806$）上执行 $16$ 步中点法掩码 ODE 修复，遵循式 `(8-8)` 在每步将保留区域钳制在直线桥上。验证保留区最大误差、修复区 RMSE，以及边界帧 $9 \to 10$ 的接缝跳变对比零截断拼接的降幅。

**参考答案**：按式 `(8-8)` 在每个子步强制钳制未掩蔽上下文后，抵达 $\tau = 1$ 时全部 $20$ 个保留帧精确还原至 $\mathbf{z}_{\mathrm{known}}$，最大绝对误差严格为 $0.0$；受全局上下文引导的 $12$ 个掩蔽帧亦精确收敛，修复区 RMSE 为 $0.0$。

检查边界处相邻潜帧的欧氏跳变 $\|\mathbf{z}[10] - \mathbf{z}[9]\|_2$：朴素零截断拼接会产生高达 $1.5171$ 的剧烈阶跃（听感上形成刺耳爆音），而掩码 ODE 修复后的接缝跳变仅为 $0.3938$，降幅达 $74.0\%$。

这种不改主干结构、仅靠流桥钳制实现的局部重绘，正是 ACE-Step 与 Stable Audio 2 支撑工作站级音频精修的核心机制。

<a id="e08-07"></a>

#### E08-07：REPA 中间层表征对齐损失与解析梯度验算

给定 $24\times 10$ 的 DiT 中间隐状态与 $24\times 8$ 的冻结 SSL 教师表征，通过线性投影矩阵 $\mathbf{W}_{\mathrm{proj}} \in \mathbb{R}^{8\times 10}$（种子 $807$）计算式 `(8-9)` 的逐帧负余弦对齐损失。核对投影权重分量 $(2, 5)$ 的解析梯度与中心有限差分（$\epsilon = 10^{-6}$）偏差，并执行 $60$ 步步长 $0.5$ 的梯度下降观察对齐演化。

**参考答案**：对式 `(8-9)` 按链式法则求导，每帧投影梯度正比于 $-\left(\hat{\mathbf{y}}_t^* - \cos_t\,\hat{\mathbf{p}}_t\right)/(T\|\mathbf{p}_t\|_2)$，同样位于单位球面切空间。核对 $(2, 5)$ 分量的解析梯度与中心有限差分，绝对误差低至 $1.14\times 10^{-11}$。

随后对投影器执行 $60$ 步梯度下降，24 帧的平均余弦对齐度由初始随机态的 $0.0420$ 单调攀升至 $0.5843$。在 HunyuanVideo-Foley 与 ACE-Step 中，将冻结声学教师的强语义注入 DiT 中间层，能够大幅加速潜空间去噪收敛。

<a id="e08-08"></a>

#### E08-08：四分钟全曲词元预算与 96 小节节拍漂移仿真

设一首 $D = 240\ \mathrm{s}$（4 分钟）、$120\ \mathrm{BPM}$ 的 $4/4$ 拍歌曲：

1. 按式 `(8-10)` 核算四类代表方案的全曲序列规模：MusicGen（$50\ \mathrm{Hz}$、4 码本）、Stable Audio 2（$21.5\ \mathrm{Hz}$）、HeartCodec（$12.5\ \mathrm{Hz}$）与 DiffRhythm 2（$5\ \mathrm{Hz}$）。
2. 在 $96$ 小节（$64$ 次仿真，种子 $808$）上按式 `(8-11)` 对比三种机制在第 96 小节处的 RMS 节拍误差：开环自回归（每小节偏置 $2.5\ \mathrm{ms}$、抖动 $14.0\ \mathrm{ms}$）、每 8 小节锚点重置，以及全局网格混合 LM+DiT（平稳误差 $12.0\ \mathrm{ms}$）。

**参考答案**：四分钟全曲的序列规模跨度高达 $40$ 倍：MusicGen 需 $240\times 50\times 4 = 48{,}000$ 码元，Stable Audio 2 需 $5{,}160$ 帧，HeartCodec 需 $3{,}000$ 帧，DiffRhythm 2 仅需 $1{,}200$ 帧。

至第 96 小节时，开环自回归的理论漂移为

$$
\mathrm{RMS}_{\mathrm{AR}}(96) = \sqrt{(96 \times 2.5)^2 + 96 \times 14.0^2} = \sqrt{57{,}600 + 18{,}816} \approx 276.43\ \mathrm{ms}.
$$

仿真测得开环 AR 漂移为 $262.61\ \mathrm{ms}$（已超过半拍，节拍严重脱轨），每 8 小节重设锚点压低至 $24.78\ \mathrm{ms}$，而拥有全局时间轴约束的混合 LM+DiT 始终保持平稳的 $12.33\ \mathrm{ms}$。这定量解释了长曲生成从纯 AR 走向低帧率混合 DiT 的必然趋势。

<a id="e08-09"></a>

#### E08-09：符号乐谱精确音程对比 12.5 Hz 低帧率高速音符坍缩

一首 $160\ \mathrm{BPM}$ 的快节奏乐曲包含连续 $8$ 个三十二分音符跑句。计算十六分与三十二分音符的起始时间间隔（IOI），将这 $8$ 个音符映射到 $12.5\ \mathrm{Hz}$ 音频编解码网格上统计落入的独立帧数与碰撞坍缩率，并与符号 MIDI 对 C 大三和弦（编号 $60, 64, 67$）的编码做对照。

**参考答案**：在 $160\ \mathrm{BPM}$ 下，四分音符时长为 $375.0\ \mathrm{ms}$，故十六分音符间隔为 $60{,}000 / (160 \times 4) = 93.75\ \mathrm{ms}$，三十二分音符间隔仅 $46.875\ \mathrm{ms}$。相比之下，$12.5\ \mathrm{Hz}$ 编解码器的单帧步长高达 $1{,}000 / 12.5 = 80.0\ \mathrm{ms}$。

8 个连续三十二分音符的起始时刻依次为 $0, 46.875, 93.75, \dots, 328.125\ \mathrm{ms}$，除以 $80.0\ \mathrm{ms}$ 取整后仅覆盖第 $0, 1, 2, 3, 4$ 共 $5$ 个独立帧槽，碰撞坍缩率高达 $(8 - 5)/8 = 0.375$（$37.5\%$ 的音符起始点被吞并）。

反观符号 MIDI，大三和弦精确保持半音程 $[4, 7]$（即 $400$ 与 $700$ 音分）且不受帧率限制。因此专业乐理分析与高精度配器任务宜采用“低帧率音频 + 符号乐谱”互补双流。

<a id="e08-10"></a>

#### E08-10：音画互相关起始点 DeSync 估计与非对称感知窗口

在 $100\ \mathrm{Hz}$ 网格（$3.0\ \mathrm{s}$）上生成 $4$ 个宽度 $15\ \mathrm{ms}$ 的高斯视觉撞击包络（位于 $0.50, 1.15, 1.80, 2.35\ \mathrm{s}$），并向音频包络注入 $6$ 组已知音画延迟 $\{-80, -30, 0, +40, +120, +200\}\ \mathrm{ms}$（正值表示声晚于画）。按式 `(8-14)`～`(8-15)` 估计延迟并按式 `(8-12)` 的 ITU-R BT.1359 容忍带 $[-45, +125]\ \mathrm{ms}$ 判定是否合格。

**参考答案**：互相关先以 $10\ \mathrm{ms}$ 粗步长锁定峰值索引 $k^*$，再借三点抛物线内插求得亚帧偏移 $\delta^*$。在全部 $6$ 组测试延迟上，估计值与真值的最大绝对误差仅为 $0.0112\ \mathrm{ms}$。

依据式 `(8-12)` 的人类感知容忍带 $[-45, +125]\ \mathrm{ms}$ 判定结果如下：

- **落入容忍带（通过）**：$-30\ \mathrm{ms}$、$0\ \mathrm{ms}$、$+40\ \mathrm{ms}$ 与 $+120\ \mathrm{ms}$；
- **超出容忍带（不合格）**：$-80\ \mathrm{ms}$（声音提前过多，违背因果物理直觉）与 $+200\ \mathrm{ms}$（声画明显脱节）。

人耳对“声先于画”的容忍度不到“画先于声”的一半，因此音画同步评测必须报告带符号延迟，避免仅用绝对值掩盖早响缺陷。

<a id="e08-11"></a>

#### E08-11：★ 异构帧率缩放 RoPE 与流式音频汇聚词元（Audio Sink）

本题检验音画联合生成中的两项注意力稳定技术：

1. 视频流帧率 $r_v = 25\ \mathrm{Hz}$，音频潜流帧率 $r_a = 43.06640625\ \mathrm{Hz}$，注意力头维 $64$（基数 $10{,}000$）。比较未缩放 RoPE 与式 `(8-16)` 缩放 RoPE 在物理时刻 $1.0\ \mathrm{s}$ 与 $3.5\ \mathrm{s}$ 的最大包裹相位差。
2. 设 $4$ 条查询向量与 $12$ 条弱相关噪声音频键（值范数较大，种子 $811$）执行点积注意力，对比无汇聚词元与前置零旋转汇聚词元（键取 $2.5\mathbf{1}$，值取 $\mathbf{0}$）的输出范数与吸收质量。

**参考答案**：在未缩放 RoPE 下，同处 $1.0\ \mathrm{s}$ 的视频索引 $25$ 与音频索引 $43.07$ 产生巨大相位错位，最大包裹相位差高达 $3.0705\ \mathrm{rad}$（接近 $\pi\ \mathrm{rad}$ 反相）。按式 `(8-16)` 将音频旋转频率乘以 $r_v / r_a$ 后，$1.0\ \mathrm{s}$ 与 $3.5\ \mathrm{s}$ 处的相位误差分别压低至 $1.78\times 10^{-15}\ \mathrm{rad}$ 与 $7.11\times 10^{-15}\ \mathrm{rad}$，实现全时段精确锁定。

在静默或画外音弱对齐场景中，未设汇聚词元时 Softmax 强迫将 $100\%$ 权重分配给噪声键，输出噪声范数高达 $2.0799$。引入零值音频汇聚词元后，汇聚槽自动吸收了 $74.08\%$ 的冗余注意力质量，使输出噪声范数大幅降至 $0.5390$。

<a id="e08-12"></a>

#### E08-12：★ 最小操作指标盒 #3：闭式高斯 FAD 与 CLAP 图文余弦对齐

计算两个四维对角高斯分布 $\mathcal{N}\bigl(\mathbf{0}, \mathrm{diag}(1.0, 0.64, 0.25, 0.16)\bigr)$ 与 $\mathcal{N}\bigl((0.5, -0.3, 0.2, 0.1)^\top, \mathrm{diag}(1.44, 0.81, 0.36, 0.25)\bigr)$ 间的精确 Fréchet 距离（FAD），并检验同分布零值边界；随后计算音频向量 $(0.8, 0.5, 0.2, -0.1)^\top$ 对匹配文本 $(0.75, 0.55, 0.25, -0.05)^\top$ 与错配文本 $(-0.4, 0.1, 0.7, 0.6)^\top$ 的 CLAP 余弦相似度。

**参考答案**：两分布同为对角协方差时，Fréchet 平方距离可闭式手算为均值差平方和与标准差差平方和之和：

$$
\begin{aligned}
d_F^2 &= \left(0.5^2 + (-0.3)^2 + 0.2^2 + 0.1^2\right) + \left((1.0-1.2)^2 + (0.8-0.9)^2 + (0.5-0.6)^2 + (0.4-0.5)^2\right) \\
&= 0.39 + 0.07 = 0.460000.
\end{aligned}
$$

对称特征分解通用算法算出同分布距离为 $8.88\times 10^{-16}$（数值零），移位分布距离为 $0.460000$，与手算公式偏差仅 $8.88\times 10^{-16}$。同时，CLAP 余弦分在匹配提示上高达 $0.9947$，在错配提示上跌至 $-0.1940$。

工程评测中需将 FAD（保真度分布距离）与 CLAP（语义贴合度）成对报告，防止模型靠退化生成“干净但跑题”的音频刷高单一指标。

<a id="e08-13"></a>

#### E08-13：★ Meta SAM Audio DAC-VAE 双轨打包与 16 步中点 ODE 精度

核验 Meta SAM Audio 的声学潜空间规格：原始采样率 $48\ \mathrm{kHz}$、潜帧率 $25\ \mathrm{Hz}$、目标与残余双轨各 $128$ 通道。在 $1.0\ \mathrm{s}$（$25$ 帧，种子 $813$）随机双轨潜张量上验证式 `(8-17)` 打包解包精度，并比较 $4$ 步 Euler（无 CFG）、$16$ 步中点法（无 CFG）与 $16$ 步中点法（$\mathrm{CFG} = 3.0$）的潜空间 RMSE 与 NFE 预算。

**参考答案**：DAC-VAE 的时间压缩比为 $48{,}000 / 25 = 1{,}920\times$，每帧对应 $40.0\ \mathrm{ms}$。将两路 $(25, 128)$ 潜矩阵沿通道维拼接后得到形状 $(25, 256)$，拆分还原误差严格为 $0.0$。

在带曲率的双轨流匹配采样器上，4 步 Euler 的潜空间 RMSE 为 $0.021608$，而 16 步中点法将 RMSE 压低至 $0.000571$，精度提升达 $37.8$ 倍。启用无分类器引导（每子步同时前向条件与无条件两路）时，16 步中点法的总函数评估次数为 $16 \times 2 \times 2 = 64$ NFE。

可见高精度生成式分离在离线后期制作中表现卓越，但 $64$ NFE 的算力预算决定了它不适合超低延迟实时通话降噪。

<a id="e08-14"></a>

#### E08-14：★ 双轨能量守恒投影审计与 SI-SDR 正尺度不变性

在 $16\ \mathrm{kHz}$ 下构造 $2{,}048$ 样点合成混音 $\mathbf{x}_{\mathrm{mix}} = \mathbf{s}_{\mathrm{tgt}} + \mathbf{s}_{\mathrm{res}}$（种子 $814$）：目标含 $330/660\ \mathrm{Hz}$ 谐波，残余含 $520\ \mathrm{Hz}$ 正弦与宽带噪声，并给出带串音和幅度偏差的无约束估计。按式 `(8-19)`～`(8-21)` 核验：（1）将估计波形放大 $3.7\times$ 后的 SI-SDR 不变性；（2）施加守恒投影前后的相对混音误差与 SI-SDRi 增益。

**参考答案**：按式 `(8-20)`，将估计波形乘以正标量 $3.7$ 后分子分母同时乘以 $3.7^2$ 精确消去，实测 SI-SDR 变化量仅为 $3.62\times 10^{-13}\ \mathrm{dB}$，严格满足正尺度不变性。

在混音能量守恒审计中，无约束双轨估计之和偏离原混音的相对 $L_2$ 误差为 $0.098479$；施加式 `(8-21)` 最小二乘守恒投影后，相对误差骤降至机器精度 $6.71\times 10^{-17}$，实现严格 $\tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}}$。同时，输入混音基线 SI-SDR 为 $1.007\ \mathrm{dB}$，投影后目标 SI-SDR 达 $16.618\ \mathrm{dB}$，净获 $+15.611\ \mathrm{dB}$ 的 SI-SDRi 提升。

在影视母带单轨替换等严肃制作流中，叠加这一零参数线性投影可在不牺牲分离清晰度的前提下彻底消除能量增益漂移。

<a id="e08-15"></a>

#### E08-15：★ SAM Audio 帧级时间跨度锚点与多模态通道拼接

一段 $3.0\ \mathrm{s}$ 音频经 $25\ \mathrm{Hz}$ DAC-VAE 编码后，用户标注目标声音在 $[0.4, 1.0]\ \mathrm{s}$ 与 $[1.8, 2.4]\ \mathrm{s}$ 两段区间内活跃，时间跨度锚点嵌入维度为 $16$。计算总帧数、活跃帧数与活跃占比；若与 $256$ 维噪声双轨潜变量、$128$ 维混音潜变量及 $64$ 维视觉掩码特征按通道拼接，求 DiT 入口总通道宽度。

**参考答案**：在 $25\ \mathrm{Hz}$（每帧 $40\ \mathrm{ms}$）网格上，$3.0\ \mathrm{s}$ 音频共包含 $3.0 \times 25 = 75$ 帧。两段活跃区间各长 $0.6\ \mathrm{s}$，分别落入 $15$ 个帧中心，因此总活跃帧数为 $30$ 帧，占全长比例为 $30 / 75 = 0.4000$（$40.0\%$）。

沿帧对齐维度将四路条件直接拼接，DiT 单帧输入通道总宽为

$$
C_{\mathrm{in}} = 256 + 128 + 64 + 16 = 464.
$$

帧级时间跨度锚点让模型能够在多个同类声源共存时精准锁定指定时段发声的目标，与文本及视觉掩码形成互补控制。

<a id="e08-16"></a>

#### E08-16：★ 测试时 Best-of-$k$ 重排收益与裁判失配失效边界

在 $60$ 次重复采样（种子 $816$）上令候选真实质量服从 $Q \sim \mathcal{N}(10.0, 2.5^2)\ \mathrm{dB}$，比较等权校准裁判（CLAP 余弦 + SAJ 打分，与真实质量正相关）在 $k \in \{1, 2, 4, 8\}$ 下相对随机单抽的平均真实 SI-SDR 增益，并对比 $k = 8$ 时完全无关随机裁判的收益表现，验证式 `(8-22)`。

**参考答案**：校准裁判在 $k$ 翻倍过程中展现出式 `(8-22)` 预言的次线性单调收益：

| 候选采样数 $k$ | 校准 CLAP+SAJ 重排增益 | 边际收益规律 |
|---|---|---|
| $1$ | $+0.000\ \mathrm{dB}$ | 单样本基线 |
| $2$ | $+1.459\ \mathrm{dB}$ | 翻倍即获显著跃升 |
| $4$ | $+2.064\ \mathrm{dB}$ | 收益持续抬升，斜率放缓 |
| $8$ | $+2.902\ \mathrm{dB}$ | 接近极值分布对数增速天花板 |

相反，当代理裁判与真实质量无关（$\rho = 0$）时，即使耗费 $8\times$ 推理算力（16 步中点配 CFG 达 $512$ NFE），重排平均收益也坍缩至仅 $+0.291\ \mathrm{dB}$ 的有限样本统计涨落。测试时计算扩展的成败高度取决于裁判校准相关度 $\rho$，而非单纯堆叠候选数。

---

## 延伸阅读与核心文献

1. Kreuk, F., Synnaeve, G., Polyak, A., et al. (2022). *AudioGen: Textually Guided Audio Generation*. `arXiv:2209.15352`.
2. Liu, H., Chen, Z., Yuan, Y., et al. (2023). *AudioLDM: Text-to-Audio Generation with Latent Diffusion Models*. `arXiv:2301.12503`.
3. Liu, H., Yuan, Y., Liu, X., et al. (2023). *AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining*. `arXiv:2308.05734`.
4. Ghosal, D., Majumder, N., Mehrish, A., & Poria, S. (2023). *Text-to-Audio Generation using Instruction-Tuned LLM and Latent Diffusion Model* (Tango). `arXiv:2304.13731`.
5. Majumder, N., Hung, C.-Y., Ghosal, D., et al. (2024). *Tango 2: Aligning Diffusion-based Text-to-Audio Generations through Direct Preference Optimization*. `arXiv:2404.09956`.
6. Hung, C.-Y., Majumder, N., Kong, Z., et al. (2024). *TangoFlux: Super Fast and Faithful Text to Audio Generation with Flow Matching and Clap-Ranked Preference Optimization*. `arXiv:2412.21037`.
7. Vyas, A., Shi, B., Le, M., et al. (2023). *Audiobox: Unified Audio Generation with Natural Language Prompts*. `arXiv:2312.15821`.
8. Evans, Z., Carr, C., Taylor, J., Hawley, S. H., & Pons, J. (2024). *Fast Timing-Conditioned Latent Audio Diffusion* (Stable Audio 1). `arXiv:2402.04825`.
9. Evans, Z., Parker, J. D., Carr, C., et al. (2024). *Long-form Music Generation with Latent Diffusion* (Stable Audio 2) & *Stable Audio Open*. `arXiv:2404.10301`; `arXiv:2407.14358`.
10. Hai, J., Xu, Y., Zhang, H., et al. (2024). *EzAudio: Enhancing Text-to-Audio Generation with Efficient Diffusion Transformer*. `arXiv:2409.10819`.
11. Tian, Z., Jin, Y., Liu, Z., et al. (2025). *AudioX: Diffusion Transformer for Anything-to-Audio Generation*. `arXiv:2503.10522`.
12. Liu, H., Luo, J., et al. (2025). *ThinkSound: Chain-of-Thought Reasoning in Multimodal Large Language Models for Audio Generation and Editing*. `arXiv:2506.21448`.
13. Agostinelli, A., Denk, T. I., Borsos, Z., et al. (2023). *MusicLM: Generating Music From Text*. `arXiv:2301.11325`.
14. Copet, J., Kreuk, F., Gat, I., et al. (2023). *Simple and Controllable Music Generation* (MusicGen). `arXiv:2306.05284`.
15. Tal, O., Ziv, A., Gat, I., Kreuk, F., & Adi, Y. (2024). *Joint Audio and Symbolic Conditioning for Temporally Controlled Text-to-Music Generation* (JASCO). `arXiv:2406.10970`.
16. Yuan, R., Lin, H., Guo, S., et al. (2025). *YuE: Scaling Open Foundation Models for Long-Form Music Generation*. `arXiv:2503.08638`.
17. Gong, J., Zhao, S., Wang, S., et al. (2025/2026). *ACE-Step: A Step Towards Music Generation Foundation Model* & *ACE-Step 1.5*. `arXiv:2506.00045`; `arXiv:2602.00744`.
18. Ning, Z., Chen, H., Jiang, Y., et al. (2025). *DiffRhythm: Blazingly Fast and Embarrassingly Simple End-to-End Full-Length Song Generation* & *DiffRhythm 2*. `arXiv:2503.01183`; `arXiv:2510.22950`.
19. Lei, S., et al. (2025/2026). *LeVo: High-Quality Song Generation with Multi-Preference Alignment* & *LeVo 2*. `arXiv:2506.07520`; `arXiv:2606.30642`.
20. HeartMuLa Team (2026). *HeartMuLa: A Family of Open Sourced Music Foundation Models*. `arXiv:2601.10547`.
21. Li, Y., Yuan, R., Zhang, G., et al. (2023). *MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training*. `arXiv:2306.00107`.
22. Yuan, R., Lin, H., Wang, Y., et al. (2024). *ChatMusician: Understanding and Generating Music Intrinsically with LLM*. `arXiv:2402.16153`.
23. Ghosh, S., Kong, Z., Kumar, S., et al. (2025). *Music-Flamingo: Scaling Music Understanding in Audio Language Models*. `arXiv:2511.10289`.
24. Cheng, H. K., Ishii, M., Hayakawa, A., Shibuya, T., Schwing, A., & Mitsufuji, Y. (2024). *Taming Multimodal Joint Training for High-Quality Video-to-Audio Synthesis* (MMAudio). `arXiv:2412.15322`.
25. Iashin, V., Xie, W., Rahtu, E., & Zisserman, A. (2024). *Synchformer: Efficient Synchronization from Sparse Cues*. `arXiv:2401.16423`.
26. Tencent Hunyuan Team (2025). *HunyuanVideo-Foley: Multimodal Diffusion with Representation Alignment for High-Fidelity Foley Audio Generation*. `arXiv:2508.16930`.
27. Yu, S., Kwak, S., Jang, H., et al. (2024). *Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think* (REPA). `arXiv:2410.06940`.
28. Low, C., Wang, W., et al. (2025). *Ovi: Twin Backbone Cross-Modal Fusion for Audio-Video Generation*. `arXiv:2510.01284`.
29. Lightricks Team (2026). *LTX-2: Efficient Joint Audio-Video Foundation Generation*. `arXiv:2601.03233`.
30. JavisVerse Team (2025/2026). *JavisDiT* & *JavisDiT++: Joint Audio-Video Diffusion Transformer with Hierarchical Spatio-Temporal Synchronization*. `arXiv:2503.23377`; `arXiv:2602.19163`.
31. OmniForcing Team (2026). *OmniForcing: Real-Time Streaming Joint Audio-Video Generation via Self-Forcing Distillation*. `arXiv:2603.11647`.
32. Wang, Y., Ju, Z., Tan, X., et al. (2023). *AUDIT: Audio Editing by Following Instructions with Latent Diffusion Models*. `arXiv:2304.00830`.
33. Liu, X., Kong, Q., Zhao, Y., et al. (2023). *Separate Anything You Describe* (AudioSep). `arXiv:2308.05037`.
34. Yuan, Y., Liu, X., Liu, H., Plumbley, M. D., & Wang, W. (2024). *FlowSep: Language-Queried Sound Separation with Rectified Flow Matching*. `arXiv:2409.07614`.
35. Meta AI (2025). *SAM Audio: Segment Anything in Audio*. `arXiv:2512.18099`.
