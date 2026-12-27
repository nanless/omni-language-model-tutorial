# 第 8 章 · 音乐、音效、原生音视频生成与指令分离

🌐 **简体中文** ｜ [English](../chapters_en/08_music-sfx-av-generation.md)

> **预计阅读耗时**：主干精读 **35 分钟** ｜ 含 Audio Pack v2 听辨与动手实验 **60 分钟**
>
> **LLM 工程师快速差分通道**：如果你已经熟悉 Transformer、RoPE 与第 5 章的 OT-CFM 直线流，可直接跳过常规架构铺垫，把注意力锁定在本章真正改变游戏规则的 **4 个物理增量**——
> 1. **零初始化防死锁（§8.1）**：音频 DiT 的 `AdaLN-Zero` 缩放项必须写成 `1 + γ` 而非裸写 `γ`，否则第 0 步水阀全关时会陷入双向零梯度死锁；
> 2. **长曲节拍漂移定律（§8.2）**：开环自回归每小节哪怕只抢拍 `2.5 ms`，误差能量也按小节数平方 $b^2$ 膨胀，4 分钟全曲必须拆成“低帧率宏观规划 + 连续流匹配”；
> 3. **双表锁相（§8.3）**：`24 FPS` 视频表每秒走 `24` 格、`25 Hz` 音频表每秒走 `25` 格，原生音视频联合扩散必须用 `Scaled-RoPE` 调准两块表的步幅；
> 4. **双轨守恒与相移陷阱（§8.4）**：单轨生成分离容易把微弱尾音丢进黑洞，而且仅仅 `1 ms` 的整体相移就会让逐点波形指标 SI-SDR 直接归零。

推开录音棚大门，除了人类对话语音，声音世界里还有四类截然不同的难题：凭一句“暴雨夜里玻璃杯摔在瓷砖上”合成全频带环境音效；把歌词与风格提示变成四分钟主歌副歌分明、人声与伴奏严丝合缝的完整立体声歌曲；盯着无声画面配出毫秒级贴合的拟音，甚至单步同时生成嘴型与对白锁死的音视频；或者像图像抠图一样，凭一句话、一个视觉掩码或几段时间戳，把混音里的单一乐器干净剥离出来。

第 5～7 章已经搭好了语音合成、多流全模态主干与音频理解推理的地基。本章作为第二部分收官，顺着一条统一的工程主线展开：连续音频自编码器（VAE）配合零初始化自适应层归一化（`AdaLN-Zero`）扩散变换器（DiT）与最优传输条件流匹配（OT-CFM），如何一路从 10 秒宽带音效，长成 4 分钟全曲结构、原生音视频联合扩散，以及双轨守恒的通用提示分离系统。

> **前置门槛与工具入口**：本章属于 **关卡 2b（Gate 2b）**，默认读者已了解[第 0 章](00_math-foundations.md)的 STFT/RoPE、[第 3 章](03_neural-codecs-tokenizers.md)的连续 VAE 与神经编解码器，以及[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2) 的 OT-CFM 直线流与无分类器引导（CFG）。全章 16 道零 GPU 纯 NumPy 验证脚本位于 [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py)（可用 `.venv/bin/python scripts/omni_lab.py run E08-YY --trace` 逐题直跑），全量模型谱系、实时价格与四层许可矩阵归档于[全景生态看板 · 模型总表](../site/ecosystem.html#tab-sota)、[HB-02 §4.5](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-4-5) 与 [HB-06 §2.1](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-1)。

> **最小操作指标盒 #3（进入正文前先认准 5 把听觉尺子；完整评测红线见[第 15 章](15_evaluation-benchmarks-selection.md)与[附录 C §23.3](23_appendix-advanced-math.md#sec-23-3)）**
>
> | 指标 | 方向 | 最小操作含义 | 工程实操提示 |
> |---|---|---|---|
> | **FAD** | $\downarrow$ | 把真实与生成音频特征各看作一团高维高斯云，量出中心距离与形状差异 | `16 kHz` VGGish-FAD 对高频迟钝；`44.1/48 kHz` 音乐须改用 CLAP 或全频带 EnCodec 特征 |
> | **KLD** | $\downarrow$ | 真实与生成音频在事件分类器预测分布上的 KL 散度 | 只查事件类别是否配对，看不出立体声像与音色毛刺 |
> | **CLAPScore** | $\uparrow$ | 生成音频与文本提示在 CLAP 球面空间的余弦相似度 | 有词袋偏置与顺序盲区，不能替代真人盲听 |
> | **DeSync** | $\downarrow$ | 音画同步判别器（如 Synchformer）或起音互相关估计的音画时间偏移（`ms`） | 必须保留正负号按 ITU-R BT.1359 判窗：声滞后为负（至 `-125 ms`），声超前为正（至 `+45 ms`） |
> | **SI-SDR** | $\uparrow$ | 消除任意非零音量缩放后的目标源信噪失真比（`dB`） | 分离任务须同报相对原混音增益 **SI-SDRi** 与残余串音；生成式微小相移会让原式瞬间崩塌 |

### 本章核心符号速查

| 符号 | 含义与工程角色 | 维度 / 单位 |
|---|---|---|
| $\tau,\ \mathbf{z}_0,\ \mathbf{z}_1$ | 连续流时间、高斯噪声与干净潜态 | $\tau\in[0,1]$；$\mathbb{R}^{T\times D}$ |
| $\boldsymbol{\gamma},\ \boldsymbol{\beta},\ \boldsymbol{\alpha}$ | `AdaLN-Zero` 尺度增量、偏置与残差水阀 | $\mathbb{R}^{D}$，零初始化 |
| $w_{\mathrm{cfg}},\ w_1,\ w_2$ | 单条件与 Dual-CFG 双条件引导权重 | 非负标量，$w_1+w_2\le 9$ |
| $D,\ f_r,\ \mu_{\mathrm{bias}},\ \sigma_{\mathrm{jit}}$ | 曲长、潜帧率、拍速偏置与随机抖动 | `s`、`Hz`、`ms`、`ms` |
| $\Delta_{\mathrm{AV}},\ r_v,\ r_a$ | 音画偏移（$t_v-t_a$）与视/音频潜帧率 | `ms`、`FPS`、`Hz` |
| $\mathbf{z}_{\mathrm{tgt}},\ \mathbf{z}_{\mathrm{res}},\ \mathbf{e}_{\mathrm{cons}}$ | SAM Audio 双轨潜态与混音守恒残差 | 双轨 `128d×2` 拼 `256d` |

---

<a name="sec-8-1"></a>

## 8.1 宽带音效生成：AdaLN-Zero、v-预测与 REPA

做语音合成时，绝大部分能量都乖乖待在 `80 Hz～8 kHz` 的人类声道共振带里。一跨进通用音效（SFX）与拟音（Foley）棚，频谱瞬间撑满 `20 Hz～20 kHz`——既有玻璃炸裂那种不到几毫秒的极窄瞬态冲击，也有暴雨连绵的宽带白噪织体，还有大厅里的漫长尾混响。

早期音效模型（如 AudioLDM 系列）把梅尔谱当成一张二维灰度图，塞进 2D 卷积 U-Net 里去噪。这在物理上暗藏硬伤：图像里的猫向左平移十个像素依然是猫，但把梅尔谱里 `200 Hz` 的木头敲击共振向上平移到 `4,000 Hz`，听感就会瞬间变成尖锐的金属刮擦。换成 **连续音频 VAE + 一维扩散变换器（1D DiT）+ 流匹配（OT-CFM）** 后，编码器先把每帧 `40～46 ms` 的全频带状态压缩成单个连续向量，1D DiT 再沿时间轴用全局自注意力自由建模任意跨度的事件关系，只需 `10～25` 步积分就能吐出高保真宽带波形。

<a name="sec-8-1-1"></a>

### 8.1.1 AdaLN-Zero：为什么调音台旋钮必须写成 `1 + γ`

把数十层深的音频 DiT 想象成一排串联的录音调音台。如果第 0 步初始化时每层都在随机放大和叠加噪声，深层网络的梯度会在几个 batch 内彻底炸飞。**`AdaLN-Zero`** 的解法非常巧妙：在每一层的自注意力与前馈网络（FFN）上挂三排受条件向量控制的旋钮——通道增益 $\boldsymbol{\gamma}$、基线偏置 $\boldsymbol{\beta}$，以及出口总控水阀 $\boldsymbol{\alpha}$。训练起步时把所有水阀全部拧死（$\boldsymbol{\alpha}=\mathbf{0}$），音频特征直接顺着残差主干原封不动流向输出，整张网络在第 0 步严格退化为恒等映射，起步稳如磐石。

给定音频潜序列 $\mathbf{X} \in \mathbb{R}^{T \times D}$ 与条件汇总向量 $\mathbf{c}_{\mathrm{emb}} \in \mathbb{R}^{D_c}$（融合流时间 $\tau \in [0, 1]$、时长与全局条件），单个 DiT 块先用零初始化线性层回归六组调制旋钮：

$$\bigl[\boldsymbol{\gamma}_1,\; \boldsymbol{\beta}_1,\; \boldsymbol{\alpha}_1,\; \boldsymbol{\gamma}_2,\; \boldsymbol{\beta}_2,\; \boldsymbol{\alpha}_2\bigr] = \mathbf{W}_{\mathrm{mod}}\,\mathrm{SiLU}(\mathbf{c}_{\mathrm{emb}}) + \mathbf{b}_{\mathrm{mod}} \in \mathbb{R}^{6D} \tag{8-1}$$

式中 $\mathbf{W}_{\mathrm{mod}},\mathbf{b}_{\mathrm{mod}}$ 为零初始化调制线性层参数，$\mathbf{c}_{\mathrm{emb}}$ 为条件汇总向量，输出六组 $D$ 维旋钮 $\boldsymbol{\gamma},\boldsymbol{\beta},\boldsymbol{\alpha}$。随后在去掉了可学习缩放偏置的无仿射层归一化 $\mathrm{LN}(\cdot)$ 之后，沿时间轴全部 $T$ 帧广播施加尺度平移与残差门控更新：

$$\begin{aligned}
\mathbf{H}_1 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_1\bigr) \odot \mathrm{LN}(\mathbf{X}) + \boldsymbol{\beta}_1, \qquad
\mathbf{Y} = \mathbf{X} + \boldsymbol{\alpha}_1 \odot \mathrm{Attn}(\mathbf{H}_1), \\
\mathbf{H}_2 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_2\bigr) \odot \mathrm{LN}(\mathbf{Y}) + \boldsymbol{\beta}_2, \qquad
\mathbf{Z} = \mathbf{Y} + \boldsymbol{\alpha}_2 \odot \mathrm{FFN}(\mathbf{H}_2)
\end{aligned} \tag{8-2}$$

其中 $\mathbf{X},\mathbf{Y},\mathbf{Z}\in\mathbb{R}^{T\times D}$ 依次为块输入、自注意力残差输出与前馈网络输出，$\odot$ 为逐元素乘积。

新手写代码时最容易犯的错误，是顺手把 $(\mathbf{1} + \boldsymbol{\gamma}_1)$ 简写成裸的 $\boldsymbol{\gamma}_1$。不妨用第 0 步零初始化（$\boldsymbol{\gamma}_1=\mathbf{0},\ \boldsymbol{\alpha}_1=\mathbf{0}$）做一次反推：如果裸写 $\boldsymbol{\gamma}_1 \odot \mathrm{LN}(\mathbf{X})$，送进自注意力的 $\mathbf{H}_1$ 在第 0 步就是全零，导致 $\mathrm{Attn}(\mathbf{H}_1)=\mathbf{0}$；反向传播时，水阀的梯度 $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1$ 乘上了全零的注意力输出，而增益的梯度 $\partial\mathcal{L}/\partial\boldsymbol{\gamma}_1$ 又乘上了全零的水阀 $\boldsymbol{\alpha}_1$——两路梯度互相把对方锁死为零，水阀永远拧不开。

写成 $(\mathbf{1} + \boldsymbol{\gamma}_1)$ 后，第 0 步的 $\mathbf{H}_1 = \mathrm{LN}(\mathbf{X}) \neq \mathbf{0}$ 正常流过注意力层，出口处立刻给 $\boldsymbol{\alpha}_1$ 贡献出非零梯度，先把水阀推开一条缝，下一步再带动 $\boldsymbol{\gamma}_1$ 正常学习。取一个单帧二维向量 $\mathbf{h}=[1, 3]^\top$、旋钮 $\boldsymbol{\gamma}=[0.5, -0.5]^\top$、$\boldsymbol{\beta}=[2, -1]^\top$ 心算一遍：无仿射 $\mathrm{LN}$ 减均值 `2` 除标准差 `1` 得 `[-1, 1]`，乘 `1 + γ = [1.5, 0.5]` 得 `[-1.5, 0.5]`，再加偏置 `β` 就落到 **`[0.5, -0.5]`**（`E08-01` 验证第 0 步雅可比严格为单位阵）。

![图113 音频流匹配 DiT 严格左到右数据流：AdaLN-Zero 显式调制连线与块外 Dual-CFG 和 REPA](../figures/fig113_concept_adaln_zero_dit.png)

顺着图 113 从左往右看，音频流匹配 DiT 的三段分工一目了然：左列把流时间 $\tau$、时长与多模态条件汇总成六路调制总线；中框是纯净的 `AdaLN-Zero` 块，没有乱插会破坏第 0 步恒等映射的多余跨模态注意力，文本或视频条件统一经调制总线或序列拼接进入主干；右列把两件“块外操作”彻底分开——推理期在整网外部做 Dual-CFG 速度组合与 ODE 积分，训练期则从早中层引出 REPA 对齐损失，上线前直接剪掉，零推理开销。

<a name="sec-8-1-2"></a>

### 8.1.2 为什么 `v`-预测无奇点、OT-CFM 走直线，以及 Dual-CFG 的削波红线

统一用全书流时间 $\tau \in [0, 1]$：起点 $\tau=0$ 是纯高斯噪声 $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，终点 $\tau=1$ 是干净音频潜变量 $\mathbf{z}_1 = \mathcal{E}(\mathbf{x})$。早期扩散模型让网络直接预测噪声 $\hat{\boldsymbol{\epsilon}} \approx \mathbf{z}_0$，反推干净信号必须算 $\hat{\mathbf{z}}_1 = (\mathbf{z}_\tau - \sigma_\tau\hat{\boldsymbol{\epsilon}})/\alpha_\tau$。麻烦就出在分母 $\alpha_\tau$：在接近纯噪声的起点（如 $\tau=0.05$，$\alpha_\tau \approx 0.08,\ \sigma_\tau \approx 1.0$），除以 `0.08` 会把网络一点点微小的预测误差直接放大 **`12.5×`**，低信噪比区间极易发散。

Stable Audio 系列采用单位圆余弦调度 $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$、$\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$（恒满足 $\alpha_\tau^2 + \sigma_\tau^2 = 1$）上的 **$v$-预测**，把预测目标换成垂直于带噪轨迹的切向速度，让反演彻底摆脱除法：

$$\begin{aligned}
\mathbf{z}_\tau &= \alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0, \qquad
\mathbf{v}_\tau = \alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1, \\
\mathbf{z}_1 &= \alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau, \qquad
\mathbf{z}_0 = \sigma_\tau \mathbf{z}_\tau + \alpha_\tau \mathbf{v}_\tau
\end{aligned} \tag{8-3}$$

式中 $\mathbf{z}_\tau$ 为流时间 $\tau$ 处的带噪潜态，$\mathbf{v}_\tau$ 为正交切向速度，$\alpha_\tau=\sin(\tfrac{\pi}{2}\tau)$ 与 $\sigma_\tau=\cos(\tfrac{\pi}{2}\tau)$ 为单位圆余弦调度系数。把 $(\alpha_\tau, \sigma_\tau)$ 想象成表盘上随 $\tau$ 匀速旋转的时钟指针，用最熟悉的勾股数 **`(0.6, 0.8)`**（恰好 $0.6^2 + 0.8^2 = 0.36 + 0.64 = 1$）做一次 **5 秒心算**就能彻底服气：设干净信号 $z_1 = 10$、噪声 $z_0 = 5$，那么——

- 前向带噪态：$z_\tau = 0.6 \times 10 + 0.8 \times 5 = 6 + 4 = \mathbf{10}$；
- 正交切向速度：$v_\tau = 0.6 \times 5 - 0.8 \times 10 = 3 - 8 = \mathbf{-5}$；
- 无除法反演还原：$\alpha_\tau z_\tau - \sigma_\tau v_\tau = 0.6 \times 10 - 0.8 \times (-5) = 6 + 4 = \mathbf{10} = z_1$。

整个还原过程只有乘法和加减，分母彻底消失。就算 $\tau = 0.05$ 处信号系数跌到 `0.08`，对 $v_\tau$ 施加的误差在反演时也只是乘上 $\sigma_\tau \approx 1.0$，永远有界平滑（`E08-02` 验证精确反演误差归零）。

而最新一代音效与音乐模型普遍进一步从单位圆弯曲轨迹切向[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2)的 **OT-CFM 直线流**（$\mathbf{z}_\tau=(1-\tau)\mathbf{z}_0+\tau\mathbf{z}_1$，常速度目标 $\mathbf{u}_\tau=\mathbf{z}_1-\mathbf{z}_0$）。原因很直接：式 `(8-3)` 沿着四分之一圆弧拐弯，二阶加速度 $\ddot{\mathbf{z}}_\tau=-(\tfrac{\pi}{2})^2\mathbf{z}_\tau$ 不为零，只走 4 步 Euler 积分就会顺着切线甩出轨道（`E08-03` 终点误差 `0.29`）；而 OT-CFM 的理想轨迹加速度恒为零，单步 Euler 即可命中终点。真实网络因不同条件路径在潜空间交叉仍需 `10～25` 步积分，若要压进 `1～4` 步则需借助[第 14 章 §14.4](14_streaming-serving-edge.md#sec-14-4)的 MeanFlow 蒸馏。

当音频同时受两组异质条件 $(\mathbf{c}_1, \mathbf{c}_2)$ 控制（例如无声视频画面 $\mathbf{c}_v$ 与文本音色描述 $\mathbf{c}_t$，或歌词与风格标签），单标量 CFG 会把两股力量绑死在同一根拉杆上。**Dual-CFG** 沿贝叶斯链式法则将块外引导拆成两级净增量：

$$\begin{aligned}
\tilde{\mathbf{v}}_\theta(\mathbf{z}_\tau, \tau)
&= \mathbf{v}_\theta(\varnothing, \varnothing) \\
&\quad + w_1\Bigl(\mathbf{v}_\theta(\mathbf{c}_1, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\Bigr) \\
&\quad + w_2\Bigl(\mathbf{v}_\theta(\mathbf{c}_1, \mathbf{c}_2) - \mathbf{v}_\theta(\mathbf{c}_1, \varnothing)\Bigr)
\end{aligned}$$

其中 $\mathbf{v}_\theta(\varnothing,\varnothing)$ 为无条件速度场，$w_1,w_2$ 分别为优先条件 $\mathbf{c}_1$ 与补充条件 $\mathbf{c}_2$ 的引导权重，$\tilde{\mathbf{v}}_\theta$ 为合成引导速度。这好比给电影配乐：先让鼓手盯着无声画面踩准撞击重拍（固定时序骨架 $\mathbf{c}_1$），再让音色师按文本微调鼓皮质感（$\mathbf{c}_2$）。因为链式分解不可交换，**时序约束更严的模态必须排在首位 $\mathbf{c}_1$**。代价是每步需 3 次前向（单 CFG 的 `1.5×`），且不宜同时拉满两权重——正相关增量会斜切出 VAE 流形半径触发高频金属啸叫（`E08-05` 固定 $w_1=3$、半径 `3.5` 时，$w_2=1$ 模长 `2.6` 零削波，$w_2=6$ 冲至 `6.3` 过饱和，$w_2=10$ 飙至 `9.9` 削顶）。

![图40 Dual-CFG 双条件权重帕累托等高面与同参数三步速度矢量几何分解](../figures/fig40_ch08_dual_cfg_pareto.png)

图 40 清楚标出了调参禁区：左图黄色虚线 $w_v=w_t$ 代表单标量 CFG，最高只能停在 `(3.6, 3.6)`，再往上就会撞穿红虚点线 $w_v+w_t>9$ 的削波边界；放开双轴后，最优红星落在 `(w_v=4.4, w_t=2.7)`，对应右图绿色矢量——在不把音色推过饱和的前提下，单独拉满视觉卡点牵引力。工程落地请守住 $w_1+w_2\le 9$，优先把高权重留给时序锚点。

<a name="sec-8-1-3"></a>

### 8.1.3 时长条件、掩码 ODE 重绘与 REPA 中间层语义向导

同样是一段 10 秒音频，“独立 10 秒短音效”必须起收利落，“180 秒交响曲的前 10 秒”却只需要缓缓铺垫前奏。Stable Audio（`arXiv:2402.04825`）向模型显式注入起点 `seconds_start` 与总时长 `seconds_total` 嵌入，让模型一眼分辨乐段在全曲中的位置（`E08-04` 中前奏与尾奏的时长条件余弦仅 `0.30`）。

如果要像修图一样只重绘某几秒瑕疵而不动整首曲子（Inpainting / DAW 重绘），记已知潜序列为 $\mathbf{z}_{\mathrm{known}}$、二值掩码 $\mathbf{m}_{\mathrm{bin}}\in\{0,1\}^{T}$（`1` 待重绘、`0` 保留）。把正在去噪的音频想成一尊笼罩在浓雾里的雕塑：流时间 $\tau=0.2$ 时待重绘区还有 `80%` 浓雾，如果直接把完全清晰的保留区硬贴在旁边，接缝就会像晴天撞上浓雾墙一样炸出爆音。正确做法是每一步都按当前进度 $\tau$ 给保留区罩上**同浓度雾气**，等走到 $\tau=1$ 全段一起散雾无缝贴合：

$$\mathbf{z}_\tau^{\mathrm{clamp}} = \mathbf{m}_{\mathrm{bin}} \odot \mathbf{z}_\tau + (\mathbf{1} - \mathbf{m}_{\mathrm{bin}}) \odot \bigl((1-\tau)\mathbf{z}_0 + \tau \mathbf{z}_{\mathrm{known}}\bigr) \tag{8-4}$$

式中 $\mathbf{m}_{\mathrm{bin}}$ 为待重绘区二值掩码，$\mathbf{z}_{\mathrm{known}}$ 为保留区干净潜态，$\mathbf{z}_\tau^{\mathrm{clamp}}$ 为第 $\tau$ 步钳制后的无缝拼接态。当 $\tau=1$ 时，$(1-\tau)$ 精确归零，保留区零误差回归原声上下文 $\mathbf{z}_{\mathrm{known}}$，而重绘区在全过程注意力交互中自然吃进两侧和声与残响过渡。

解决完生成路径与局部编辑，剩下的训练难题是收敛太慢——从随机权重出发让音频 DiT 既学底层去噪又学高层声学语义，往往要烧掉几十万步。**表征对齐损失（REPA，Yu 等，`arXiv:2410.06940`）**像给半山腰的登山者派一名向导：用轻量投影 $h_\phi$ 把 DiT 早中第 $l$ 层特征 $\mathbf{h}_t^{(l)}$ 对齐到冻结音频自监督教师 $\mathbf{y}_t^*$（如 MERT 或 ATST-Frame），仅在训练期启用，推理时直接拆除。因为优化器是最小化损失，给余弦相似度加一个负号，就把“拉近方向”变成最小化目标：

$$\mathcal{L}_{\mathrm{REPA}} = -\frac{1}{T}\sum_{t=1}^{T} \frac{\big\langle h_\phi(\mathbf{h}_t^{(l)}),\; \mathbf{y}_t^* \big\rangle}{\big\|h_\phi(\mathbf{h}_t^{(l)})\big\|_2\,\big\|\mathbf{y}_t^*\big\|_2}, \qquad \mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CFM}} + \lambda_{\mathrm{REPA}}\,\mathcal{L}_{\mathrm{REPA}} \tag{8-5}$$

其中 $\mathcal{L}_{\mathrm{CFM}}$ 为主干流匹配损失，$\lambda_{\mathrm{REPA}}$ 为表征对齐权重，$\mathbf{y}_t^*$ 为冻结自监督教师特征。把 $\mathbf{p}_t = h_\phi(\mathbf{h}_t^{(l)})$ 看成一根二维指南针就能看清它的几何洁癖：设学生指针朝正北 `(0, 1)`，教师方向朝东北单位向量 `(0.71, 0.71)`，余弦损失的梯度 `(-0.71, 0)` 与 `(0, 1)` 点积恰好为 `0`——**它只把指针往东北方向轻柔旋转，绝不拉长或压扁特征模长**，不会与主干流的尺度分布打架（`E08-07` 中 60 步就把平均余弦从 `0.04` 推到 `0.58`）。切记一条位置红线：**不要把 REPA 挂在 DiT 最末层**——最末层必须专心输出高保真速度场，硬拉语义特征会糊掉高频瞬态。

![图41 二维向量场 OT-CFM 直线流对比弯曲扩散截断漂移及 REPA 中间层表征对齐收敛加速效应](../figures/fig41_ch08_otcfm_vs_curved_dit.png)

图 41 左栏直观对照了少步推理的分水岭：走 4 步 Euler 时，绿色 OT-CFM 直线命中星标，深蓝弯曲路径则顺着切线甩飞到红叉处；右栏用参数化教学曲线示意了 REPA 的收敛加速趋势——OT-CFM 省的是**推理步数**，REPA 省的是**训练步数**，两者合体就是现代 1D 音频 DiT 的黄金配方。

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

建议顺手点开上方的 [Lab 3 互动实验室](../assets/readme/lab/lab03_flow_matching_ode.html) 亲手试两个反例：先把曲线切到弯曲 VP 轨迹、步数拉到 `4` 步 Euler，看轨迹甩出目标区再切回 OT-CFM 直线命中；接着把 CFG 权重拖过 `7.0`，听一听高频金属削波如何刺耳。

<a name="sec-8-1-4"></a>

### 8.1.4 通用音效生成路线收敛与失效边界

通用音效在几年内走过了清晰的三代收敛：离散码本自回归/掩码并行（AudioGen 等）$\to$ 梅尔谱 2D U-Net 潜扩散（AudioLDM 2，`2308.05734`）$\to$ 连续 VAE + 1D DiT 流匹配与思维链剧本规划。代表架构按能力边界分列为四条路线（全量历史谱系、实时价格与许可细节见[全景生态看板 · 模型总表](../site/ecosystem.html#tab-sota)与 [HB-02 §4.5](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-4-5)）：

| 路线代表 | 核心架构特征 | 解决的工程痛点 |
|---|---|---|
| **Stable Audio Open / 2.5**（`2407.14358` / `2505.08175`） | `44.1 kHz` 立体声 `21.5 Hz` VAE + 1D DiT（Small 版仅 `341M`） | 把宽带立体声 DiT 压进端侧 Arm CPU（`<8 s` 出声） |
| **TangoFlux**（`2412.21037`） | 连续 VAE + OT-CFM DiT + CLAP 排序偏好优化 | 少步快速出声并提升多事件文本对齐度 |
| **ThinkSound**（`2506.21448`） | MLLM 思维链声学剧本规划 + 交互式流匹配 DiT | 用显式事件剧本缓解复合指令漏检与顺序错乱 |
| **MiDashengLM-Gen**（`2608.11804`） | 音频理解 LLM 驱动逐 token 条件流匹配（Apache-2.0） | 让理解主干无缝兼职混合声景生成器 |

再往横里拉通看清“从 10 秒音效到 4 分钟全曲”的架构分野——下图把离散自回归、潜空间 1D DiT、超压缩非自回归扩散与混合规划 LM–DiT 四条代表路线并排放在同一张 `4 分钟（240 s）` 标尺上：

![图 8-ARCH-1：全曲音乐与音效生成四路线架构对照（MusicGen / Stable Audio Open / DiffRhythm / ACE-Step 1.5）](../figures/svg/svg_arch_ch08_music_acestep_diffrhythm_musicgen.svg)

顺着图 8-ARCH-1 做 1-2-1 紧凑拆解：

- **MusicGen**（`2306.05284`）：以 T5 文本加色度旋律条件驱动 `50 Hz × 4` 延迟模式 4-RVQ 自回归，再由 `32 kHz` EnCodec 解码——4 分钟需跑 **`48,000` 步**，因缺少全局节拍锚点，96 小节后累计漂移可达 `276 ms`，更适合短段伴奏。
- **Stable Audio Open**：以 `seconds_start / total` 时长门控驱动 `21.5 Hz` 1D 潜空间 DiT（`5,160` 步、`9.3×` 压缩）配 `44.1 kHz` 立体声 VAE，是宽带音效标杆，但超过 3 个重叠事件须叠加显式时间剧本。
- **DiffRhythm / 2**：把歌词时间戳与风格并行送入 **`5 Hz`** 全曲非自回归潜扩散 DiT（仅 `1,200` 步、`40×` 压缩），实现极速端到端人声+伴奏直出，但 `5 Hz` 网格在快曲密集音符处易出现起音碰撞。
- **ACE-Step 1.5**（`MIT` 全开源，`<2 s/曲`）：拆为“5 Hz 结构规划 LM（定 BPM/调性/主副歌）+ 12.5 Hz 分块线性 DiT（OT-CFM 渲染，漂移 `<=12 ms`）+ 48 kHz 立体声 VAE 与 `-14 LUFS` 母带”，兼顾长曲结构、DAW 局部重绘与商用洁净（具体机制见 §8.2）。

需要特别留意一处常见误解：`Meta AudioBox`（`arXiv:2312.15821`）仅开源了无参考美学裁判 **Audiobox-Aesthetics**（`arXiv:2502.05139`），并未开源其闭源生成权重。此外，**单段全局文本驱动的音效 DiT 有一条硬边界**：面对超过 3 个精确重叠事件的复合指令时仍易漏检或倒序，而单 CFG 超过 `7` 或 Dual-CFG 越过 $w_1+w_2>9$ 时必然触发 VAE 高频削波，复杂多事件必须叠加显式时间戳或思维链剧本。

---

<a name="sec-8-2"></a>

## 8.2 全曲音乐生成与长时节拍结构控制

把音频从 10 秒音效拉长到 4 分钟完整歌曲，工程矛盾彻底变了样。局部瞬态不再是唯一主角，系统必须在几百秒跨度里同时守住四件事：调性与和声不能跑偏，主歌—副歌—桥段的宏观曲式要前后呼应，歌词吐字要听得清，而且人声必须和鼓组、贝斯咬死在同一拍子上。音乐理解前端（MERT、MuQ）与乐理问答（Music-Flamingo）分别归口[第 2 章](02_acoustic-frontends-ssl.md)与[第 7 章](07_audio-understanding-reasoning.md)，本节专攻全曲生成与节拍控制。

<a name="sec-8-2-1"></a>

### 8.2.1 帧率预算、节拍漂移方差分解与符号帧碰撞

让纯开环自回归模型一口气吐完四分钟歌曲，就像让没有节拍器和总谱的乐手闭眼即兴演奏上百小节——哪怕每小节只系统性抢拍 `2.5 ms`、外加一点 `14 ms` 的随机手抖，误差也会逐小节累加。更要命的是算力账：如果直接拿高帧率多码本硬撑四分钟，序列长度轻松突破近五万步，二次注意力直接爆显存。

把每小节定时误差记为 $\delta_k$（均值 $\mu_{\mathrm{bias}}$，方差 $\sigma_{\mathrm{jit}}^2$），经过 $b$ 小节累积误差 $E_b = \sum_{k=1}^b \delta_k$ 的均值按 $b$ 线性累加、方差按 $b$ 线性叠加。套用二阶矩恒等式 $\mathbb{E}[E_b^2]=(\mathbb{E}[E_b])^2+\mathrm{Var}(E_b)$，连同全曲序列长度预算一起写下来：

$$L_{\mathrm{seq}} = D \cdot f_r \cdot Q_{\mathrm{eff}}, \qquad \mathbb{E}\!\left[E_b^2\right] = b^2\,\mu_{\mathrm{bias}}^2 + b\,\sigma_{\mathrm{jit}}^2 \tag{8-6}$$

式中 $L_{\mathrm{seq}}$ 为总序列步数，$D$ 为曲长、$f_r$ 为帧率、$Q_{\mathrm{eff}}$ 为有效码本数，$b$ 为小节数，$\mu_{\mathrm{bias}}$ 与 $\sigma_{\mathrm{jit}}$ 分别为每小节固定拍速偏置与随机手抖标准差。

盯住第二项里的幂次差异：**固定拍速偏置按 $b^2$ 平方膨胀，而随机手抖只按 $b$ 线性增长**。小节数翻倍时，固定抢拍带来的漂移能量会暴涨 4 倍。拿一首 4 分钟（`120 BPM`、4/4 拍、约 120 小节）的流行歌代入心算：取 $\mu_{\mathrm{bias}}=2.5\ \mathrm{ms}$、$\sigma_{\mathrm{jit}}=14\ \mathrm{ms}$，走到第 `96` 小节时，固定偏置自己就攒出 `96 × 2.5 = 240 ms`，算上随机抖动后 RMS 漂移高达 **`276 ms`**——在 `120 BPM`（一拍 `500 ms`）下已经错出半拍以上，彻底脱轨！实验 `E08-08` 对照显示：开环自回归实测漂移 `263 ms`，加上 8 小节周期锚点压至 `25 ms`，而用全局网格驱动混合 LM+DiT 全程钉死在 **`12 ms`**，缩小超过 `21×`。如果 $\mu_{\mathrm{bias}}=0$，式 `(8-6)` 退化为纯随机游走 $\sqrt{b}\,\sigma_{\mathrm{jit}}$。

与此同时，压缩帧率带来的序列减负同样惊人——以 `4 分钟（240 s）` 全曲核算：

| 声学表征层级 | 帧率 $f_r$ | 有效码本 $Q_{\mathrm{eff}}$ | 4 分钟总步数 $L_{\mathrm{seq}}$ | 相对压缩比 |
|---|---|---|---|---|
| **多码本离散流**（如 MusicGen / EnCodec） | `50 Hz` | `4` | `48,000` | `1×`（基线） |
| **常规立体声连续 VAE**（如 Stable Audio 2） | `21.5 Hz` | `1` | `5,160` | `9.3×` |
| **低帧率结构网格**（如 ACE-Step / HeartCodec） | `12.5 Hz` | `1` | `3,000` | `16×` |
| **超压缩音乐 VAE**（如 DiffRhythm 2） | **`5 Hz`** | `1` | **`1,200`** | **`40×`** |

但帧率绝不是越低越没有代价。当曲速飙到 `160 BPM`、乐手奏出一串连续 8 个三十二分音符时，相邻音符间隔仅 `46.9 ms`；映射到 `12.5 Hz`（每帧 `80 ms`）潜网格上，这 8 个音符的帧槽编号会挤成 **`0, 0, 1, 1, 2, 2, 3, 4`**——8 个音符只占了 `5` 个独立帧槽，凭空撞掉 `3` 次起音（碰撞率高达 **`37.5%`**，`E08-09`）。符号乐谱（MIDI / ABC）则可以零损耗记录每一个半音程与微秒拍位，这正是旗舰音乐系统走向“符号/宏观结构规划 + 连续流匹配渲染”双层协同的根本原因。

**耳朵先钉住节拍锚点（Audio Pack v2 真实节拍参考，试听前请调低音量）**：点播下方由真实 CC0 陶土手鼓严格对齐到 `120 BPM`（精确 `500 ms` 拍格、8 拍 `4.0 s`）的参考音频 [`music_120bpm_beat_real.wav`](../assets/audio/v2/scenes/music_120bpm_beat_real.wav)，用听觉记住什么叫“零漂移全局网格”；如果开环自回归走到第 96 小节偏出 `276 ms`，下一记鼓点就会整整落到两拍正中间。

![图42 四分钟全曲调性节拍结构一致性演进与结构化全曲副歌再现自相似矩阵（机理仿真）](../figures/fig42_ch08_music_longform_drift.png)

图 42 用两幅机理仿真收束长曲规律：左栏里无锚点开环自回归（红点线）在 4 分钟末跌到 `0.08`，全局规划 + 块流匹配（绿实线）全程稳在 `0.86～0.94`；右栏的自相似矩阵里，因为副歌 C1 和 C2 共享宏观规划原型，在主对角线外对称浮现出一对深蓝区块 `(C1, C2)`。评测真实音乐模型是否真记得住副歌时，只需在同提示下对比开关规划层的自相似矩阵，再配合真人盲听。

<a name="sec-8-2-2"></a>

### 8.2.2 混合 LM–DiT 主干与发行级母带三道工序

以 MIT 开源标杆 **ACE-Step 1.5 / 1.5 XL**（`arXiv:2602.00744`）为解剖样本，现代全曲人声+伴奏架构已高度收敛到四步流水线：

```text
[歌词文本 + 风格/乐器提示]
  -> ① 规划 LM 生成 BPM、调性、曲式大纲与 5 Hz 低帧率结构码
  -> ② 结合风格描述与歌词特征，构造全曲全局时间条件网格
  -> ③ 分块 1D DiT 在 12.5 Hz 潜网格执行 OT-CFM 渲染（支持式 8-4 局部重绘）
  -> ④ 48 kHz 立体声 VAE 解码波形，经母带三道工序输出发行级立体声
```

不同开源路线在“规划层深度”与“压缩倍率”上各有侧重：

| 架构流派 | 代表开源模型 | 核心取舍与许可提醒 |
|---|---|---|
| **规划 LM + 分块 DiT** | **ACE-Step 1.5 / 1.5 XL**（`2602.00744`） | **MIT 全开源**，兼顾 `<2 s/曲` 速度与 DAW 局部重绘 |
| **AR–NAR 混合专家 + 符号总谱** | **YuE2**（`2609.33757`） | 显式符号总谱保住快曲节拍与歌词咬字（非商研究许可） |
| **超压缩潜空间直出** | **DiffRhythm 2**（`2510.22950`） | `5 Hz` 48 kHz VAE 免手工对齐，但默认依赖非商用风格编码器，商用前须替换 |

商业全曲引擎与全量模型实时榜单、价格及停服状态统一归档在[全景生态看板 · 费用定价](../site/ecosystem.html#tab-pricing)与 [HB-06 §2.1](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-1)，正文中不再堆砌易过期的版本报价。

即使 DiT 吐出了好听的立体声波形，进流媒体发行前仍需三道轻量母带工序：① **分轨平衡与局部重绘**——拆开人声、鼓组、贝斯与和声，清理 `200～500 Hz` 中低频浑浊掩蔽，瑕疵乐句按式 `(8-4)` 局部重绘；② **响度与真峰值控限**——把感知响度校到约 `-14 LUFS`、真峰值守在 `-1.0 dBTP` 以内（注意：扩散期 CFG 过冲切平的瞬态，后置压限器救不回来）；③ **超低频归中（Mono Bass）**——把 `<120 Hz` 低频归为单声道，防止手机单喇叭外放合并左右声道时因反相把低音彻底抵消。

需要牢记的工程失效边界是：无宏观锚点的纯开环自回归必然按式 `(8-6)` 在 3 分钟后脱轨，而 `5～12.5 Hz` 低帧率网格在面对高 BPM 密集音符跑句时又会产生最高 `37.5%` 起音帧碰撞，必须通过“符号总谱规划 + 连续流匹配”双层互补。

---

<a name="sec-8-3"></a>

## 8.3 视频配音（V2A）与原生音视频联合生成（JAVG）

把画面拉进战场后，生成模型面对一道比语义对齐苛刻得多的物理铁律：**毫秒级跨模态时间锁相**。

<a name="sec-8-3-1"></a>

### 8.3.1 非对称音画同步窗、互相关测偏与 Scaled-RoPE 双表锁相

站在十米外看工匠抡起铁锤砸向铁砧，光几乎瞬间抵达视网膜，而 `343 m/s` 的声波要慢上近 `30 ms` 才传到耳朵。人类大脑在漫长演化里早已习惯“声音比画面稍晚一点”，却对“锤子还没落下、响声就已经提前冒出来”的因果倒置极其警觉。国际电信联盟 **ITU-R BT.1359** 的同步容忍窗因此天然**不对称**——全书统一用音频提前量 $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$ 记账（**负值 = 声滞后，正值 = 声超前**）：

$$-125\ \mathrm{ms} \;\le\; \Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \;\le\; +45\ \mathrm{ms} \tag{8-7}$$

其中 $\Delta_{\mathrm{AV}}$ 为音画时间偏移，$t_{\mathrm{video}}$ 与 $t_{\mathrm{audio}}$ 分别为同一物理事件在画面与音频中的起音时刻（负值表示声音滞后，正值表示声音超前）。特写口型对白执行更严的 **EBU R37** 窗 **`[-60, +40] ms`**；远景环境声最宽容至 `[-185, +90] ms`。拿 `25 Hz`（每帧 `40 ms`）的 5 帧序列心算：画面撞击在第 1 帧（`40 ms`）、拟音在第 3 帧（`120 ms`），声晚 2 帧得 $\Delta_{\mathrm{AV}} = 40 - 120 = \mathbf{-80\ \mathrm{ms}}$，稳落安全窗；若同样 `80 ms` 变为声超前（`+80 ms > +45 ms`），立刻早响穿帮。**音画验收不应只报绝对值 `|DeSync|`，必须保留正负号**。

工程上量出精确偏移，是把视频运动冲击包络 $\tilde{v}[\ell]$ 与音频频谱通量起音包络 $\tilde{a}[\ell]$ 重采到共同帧率 $f_r$（如 `100 Hz`）并去均值，先做归一化互相关找到整数峰 $k^*$，再过峰顶和左右邻点画一条抛物线求顶点，拿到亚帧微调量 $\delta^*$：

$$R[k] = \frac{\sum_{\ell} \tilde{v}[\ell]\,\tilde{a}[\ell + k]}{\|\tilde{\mathbf{v}}\|_2\,\|\tilde{\mathbf{a}}\|_2}, \qquad
\delta^* = \frac{R[k^* - 1] - R[k^* + 1]}{2\bigl(R[k^* - 1] - 2R[k^*] + R[k^* + 1]\bigr)}, \qquad
\hat{\Delta}_{\mathrm{AV}} = -\frac{k^* + \delta^*}{f_r} \times 1000\ \mathrm{ms} \tag{8-8}$$

式中 $R[k]$ 为延迟 $k$ 帧的归一化互相关，$k^*$ 为整数峰位置，$\delta^*$ 为三点抛物线亚帧偏移，$\hat{\Delta}_{\mathrm{AV}}$ 为毫秒级偏移估计值。拿三点相关值代算一下就知道它有多好用：若 `100 Hz` 下测得左邻 `0.80`、峰顶 `0.95`、右邻 `0.86`，代入得分子 `-0.06`、分母 `-0.48`，微调量 $\delta^* = \mathbf{+0.125}$ 帧，把分辨率从整帧 `10 ms` 细化到 `1.25 ms`（`E08-10` 测得 6 组偏移最大误差仅 `0.01 ms`）。注意一条边界：遇到周期性鼓点时，搜索半窗必须小于半拍以免错锁到相邻一拍；而雨声、风声等无尖峰包络，则要改用神经同步器 Synchformer（`arXiv:2401.16423`）。

搞定了外部验收尺子，模型**内部**怎么把异构音视频锁死在同一时钟上？想想两块走速不同的表：**视频手表每秒走 `24` 格，音频手表每秒走 `25` 格**。如果让两块表共用同一个 RoPE 旋转角频率 $\theta$，那么同样走到第 `2` 秒，视频表针转到第 `48` 格（`48θ`），音频表针却已经冲到第 `50` 格（`50θ`）——短短几秒，跨模态注意力眼里“同一时刻的画面与声音”就彻底相位失锁。

**Scaled-RoPE** 的修法一句话就能记住：**表走得快，就把每一格的转角按比例调小**。把音频侧角频率乘以帧率比 $r_v / r_a = 24 / 25 = 0.96$ 后，第 `2` 秒音频走到第 `50` 格时，累计转角恰好是 `50 × 0.96θ = 48θ`，与视频表针严丝合缝重合！一般地，把分子分母的 $r_a$ 约掉后，跨模态注意力内积严格只依赖真实物理时差 $t_a - t_v$：

$$\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})} \cdot \frac{r_v}{r_a} \implies \left\langle \mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v t_v\right)\mathbf{q}_{v,t_v},\; \mathbf{R}\!\left(\theta^{(\mathrm{aud})}\,r_a t_a\right)\mathbf{k}_{a,t_a} \right\rangle = \mathbf{q}_{v,t_v}^\top\,\mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v (t_a - t_v)\right)\mathbf{k}_{a,t_a} \tag{8-9}$$

式中 $\theta_j^{(\mathrm{vid})},\theta_j^{(\mathrm{aud})}$ 分别为视频与音频第 $j$ 对维度的 RoPE 角频率，$r_v,r_a$ 为视音频潜帧率，$\mathbf{R}(\cdot)$ 为二维旋转矩阵，$\mathbf{q}_{v,t_v},\mathbf{k}_{a,t_a}$ 为对应物理时刻的查询与键向量。流式长视频生成还会遇到另一个巧妙细节——**Attention Sink（注意力汇聚槽）**。Softmax 强迫每一步所有注意力权重加起来必须等于 `1`；当某帧音频与之前画面毫无关联时，无处安放的冗余权重会被迫灌进早期正常帧里制造串扰。OmniForcing（`arXiv:2603.11647`）在序列前缀放一个零旋转、全零值的“吸音废纸篓”槽位，让多余权重全倒进空槽（`E08-11` 吸走 `74%` 冗余权重，噪声范数砍掉近四分之三），既满足 Softmax 总和为 `1`，又不污染正常音画。

![图 8-SVG-1 跨帧率音视频 Scaled-RoPE 锁相与 ITU-R 非对称同步窗](../figures/svg/svg_ch08_scaled_rope_av.svg)

图 8-SVG-1 把“内部结构锁相”与“外部感知裁判”上下叠在了一起：上栏以 `24 fps` 视频配 `12.5 Hz` 音频为例，将音频角频率乘以 `24/12.5 = 1.92` 后，两条异构时间轴在 `0.25 s / 0.50 s / 0.80 s` 等物理刻度上精确对齐；下栏则标出 ITU-R 与 EBU R37 的非对称窗口——只有上栏把内部时钟钉死，下栏的输出偏移才不会撞穿 `+45 ms` 的早响红线（也可在 [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html) 里互动核对三维时钟网格）。

![图43 ITU-R BT.1359 与 EBU R37 非对称音画同步容忍窗及跨模态起音互相关曲线（机理仿真）](../figures/fig43_ch08_av_sync_offset_curve.png)

结合图 43 的分布与相关峰，点播下方两组共享增益对比 WAV，用耳朵直接建立 `+120 ms` 音画脱节的真实体感（试听前请调低音量）：

| 试听文件 | 音画偏移口径 | 听辨观察要点 |
|---|---|---|
| [`av_sync_0ms.wav`](../assets/audio/v2/scenes/av_sync_0ms.wav)（Audio Pack v2） | **`0 ms` 零偏移** | 真实 CC0 陶土手鼓精准落在 `0.40～2.90 s`（`500 ms` 间隔）视觉节拍网格上 |
| [`av_sync_plus120ms_desync.wav`](../assets/audio/v2/scenes/av_sync_plus120ms_desync.wav)（Audio Pack v2） | **延迟 `+120 ms`** | 同源手鼓整体延后 `120 ms`（`0.52～3.02 s`），紧贴 ITU-R `-125 ms` 察觉悬崖 |
| [`ch08_av_in_sync.wav`](../codes/chapters/ch08/audio/ch08_av_in_sync.wav)（滴答+鼓声双轨参考） | **`-0.2 ms`** | `2.6 kHz` 视觉参考滴答与手鼓撞击锁合为 4 记利落单响 |
| [`ch08_av_desync_120ms.wav`](../codes/chapters/ch08/audio/ch08_av_desync_120ms.wav)（滴答+鼓声双轨参考） | **`-120.3 ms`** | 鼓声晚于滴答 `120 ms`，耳朵立刻分出明显的“滴—咚”双响拖拍 |

<a name="sec-8-3-2"></a>

### 8.3.2 同步视频配音（V2A Foley）主流设计

视频配音从早期“冻结音频模型 + 外挂视觉适配器”演进为多模态联合流匹配与空间运动追踪（帧级发声/静音控制如 [StemCue](https://arxiv.org/html/2612.17710v1) 则进一步打开画外音与分轨剪辑接口）：

| V2A 代表架构 | 核心同步与生成机制 | 工程特点与边界 |
|---|---|---|
| **MMAudio**（`2412.15322`，1.0B） | MM-DiT OT-CFM + `8 FPS` CLIP + `25 FPS` Synchformer + Scaled-RoPE | 开源同步配音标杆，H100 推理 `<2 s`（MIT 代码 / 非商权重） |
| **ThinkSound**（`2506.21448`，1.3B） | MLLM 思维链声学剧本 + 交互式流匹配 DiT | 多事件复杂画面更少漏配音（非商研究许可） |
| **HunyuanVideo-Foley**（`2508.16930`） | `48 kHz` DAC-VAE + 混合 DiT + SigLIP-2 + ATST-Frame REPA | 全频带质感强；采用前须核查地域与 MAU 社区许可条款 |

关于 MMAudio、ThinkSound 与 SAM Audio 的三路视频配音与提示分离深入结构对照及隔离复现脚本，归口查阅 [HB-02 §4.5](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-4-5)。

<a name="sec-8-3-3"></a>

### 8.3.3 原生音视频联合扩散（JAVG）：为什么不能先画完再配音

先生成无声视频再后配音，视频分支在画嘴唇开合、玻璃碎裂时根本“听不见”声音，特写口型和刚体碰撞极易穿帮。**原生音视频联合生成（JAVG）**在单一联合主干内，让三维时空视频潜块 $\mathbf{z}^{(v)}$ 和一维音频潜帧 $\mathbf{z}^{(a)}$ 从噪声同步起跑，每一步去噪都双向互锁因果。

但双模态直接拼进一张网络立刻暴露出悬殊的体量失衡：以 2 秒 `24 FPS` 素材为例，经 $8\times$ 时域压缩与空间下采样后视频仍有 `6 × 448 = 2,688` 个潜块，而同长 `25 Hz` 音频只有 `50` 帧——**视觉 token 数量是音频的近 `54×`**。如果把两边混在一起按总 token 数求平均损失，音频只分到不到 `2%` 的梯度，很快会被视觉信号彻底淹没。因此 JAVG 为双模态隔离各自的 QKV 与 `AdaLN-Zero` 调制层，允许解耦流时间步 $(\tau_v, \tau_a)$，在共享式 `(8-9)` 的物理时钟下分别按模态归一化损失，再用 $\lambda_a$ 平衡音频梯度：

$$\mathcal{L}_{\mathrm{JAVG}}(\theta) = \mathbb{E}_{\tau_v,\tau_a,\mathbf{z}_0,\mathbf{z}_1}\!\Big[\big\|\mathbf{v}_\theta^{(v)}(\mathbf{z}_{\tau_v}^{(v)}, \mathbf{z}_{\tau_a}^{(a)}, \tau_v, \tau_a, \mathbf{c}) - (\mathbf{z}_1^{(v)} - \mathbf{z}_0^{(v)})\big\|_2^2 + \lambda_a\,\big\|\mathbf{v}_\theta^{(a)}(\mathbf{z}_{\tau_v}^{(v)}, \mathbf{z}_{\tau_a}^{(a)}, \tau_v, \tau_a, \mathbf{c}) - (\mathbf{z}_1^{(a)} - \mathbf{z}_0^{(a)})\big\|_2^2\Big] \tag{8-10}$$

式中 $\mathbf{v}_\theta^{(v)},\mathbf{v}_\theta^{(a)}$ 分别为视频与音频分支预测的速度场，$\tau_v,\tau_a$ 为解耦流时间，$\lambda_a$ 为抵消视觉 `~54×` token 数量优势的音频损失平衡权重。当固定干净视频（$\tau_v \equiv 1$）且只优化第二项时，式 `(8-10)` 精确退化为同步 V2A 配音；令 $\lambda_a = 0$ 则退化为纯无声视频生成。更妙的是，它不需要额外的人脸检测框就能涌现多人自然口型对齐：同一视频帧里的全部 `448` 个空间块共享同一个时间坐标 $p_v = r_v t_v$，只在空间通道各自携带 $(h, w)$ 坐标；跨模态注意力只沿时间 RoPE 通道锁相，自然把第 $t_a$ 帧发声挂钩到同一瞬间正在张合的那一小块嘴唇或撞击物体上。

![图114 原生联合音视频生成 JAVG：异构潜态、双塔锁相 DiT（ITU-R BT.1359 统一符号）与离线/流式解码](../figures/fig114_concept_joint_av_ltx2.png)

图 114 完整标出了从异构潜态（`~54×` 体量差）到双塔锁相 DiT 再到解码落地的两条生产路线：离线高质量路线以 **LTX-2.5**（`22B` 开源统一音视频 DiT，社区许可上限 `$10M` 年营收）和 **OpenMOSS MOVA**（`32B` 稀疏 MoE，Apache-2.0 全开源）为代表；流式低延迟路线以 **OmniForcing**（`arXiv:2603.11647`）为代表，借块因果蒸馏与 Audio Sink Token 跑出单卡约 `25 FPS` 与 `~0.7 s` 首块延迟。商业闭源旗舰与已停服接口的实时状态统一在[全景生态看板 · 模型总表](../site/ecosystem.html#tab-sota)追踪。

> **跨模态物理失效边界**：**AV-Phys Bench**（`arXiv:2605.07061`）在 8 秒视频片段上实测多款 JAVG 系统发现，一旦镜头或物理事件突变，音画同步分立刻下滑；面对“羽毛落棉发出铁锤撞击声”这类**反物理常识提示**，模型仍常屈服于视觉先验；而超过 10 秒的长时流式同步漂移依然需要专项回归测试。

---

<a name="sec-8-4"></a>

## 8.4 指令音频编辑与通用提示分离（解剖：Meta SAM Audio）

前面三节都在“从零造声”，但在影视后期和智能体前端里，工程师同样频繁需要“从混音里做外科手术”——单抽街头采访里的救护车鸣笛，或把乐队混音里的主音吉他干净剥出来。这一方向经历了从判别式复谱掩码（AudioSep / CLAPSep）、单轨指令扩散（AUDIT / FlowSep）到**双轨联合流匹配（Meta SAM Audio，`arXiv:2512.18099`）**的跨越。全书仅在此处对 SAM Audio 做完整架构解剖。

<a name="sec-8-4-1"></a>

### 8.4.1 Meta SAM Audio：为什么非要画两张画布（`464d` 拼接法则）

单轨生成式分离器就像只让画师交出一张抠好的前景图、不要求交背景：模型很容易把微弱的琴弦尾音顺手丢进黑洞，或者凭空编造混音里根本没有的声音。**Meta SAM Audio** 强迫模型在同一张画布上同时生成**目标轨 $\mathbf{z}_{\mathrm{tgt}}$** 与**残余背景轨 $\mathbf{z}_{\mathrm{res}}$**，逼着原混音里的每一分能量都有明确去向。

为此它拆掉了 Descript Audio Codec（DAC）的离散 RVQ 瓶颈，改用连续 **`48 kHz / 25 Hz` DAC-VAE**（每帧 `40 ms`，单轨 `128d`），并遵循一条极度干净的多模态接线法则：**凡是与音频 `25 Hz` 逐帧对齐的信号，一律沿通道维直接拼接；变长文本语义则走每层交叉注意力**。目标轨 `128d` + 残余轨 `128d` 拼成 `256d` 双轨潜态，再拼上原始混音 `128d`、SAM 2 视觉掩码特征 `64d` 与帧级时间跨度开关 `16d`（`+`/`<sil>`），每帧入口恰好凑成 **`464d`** 送入 DiT（开源 `500M / 1B / 3B` 三档），并在早中层叠加声音事件检测（AED/SED）辅助对齐防语义漂移：

$$\begin{aligned}
\mathbf{x}_1 &= \bigl[\mathbf{z}_{\mathrm{tgt}} \;\|\; \mathbf{z}_{\mathrm{res}}\bigr] \in \mathbb{R}^{T \times 256}, \qquad
\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \\
\mathcal{L}_{\mathrm{SAM\text{-}Audio}}(\theta) &= \mathbb{E}\!\Big[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau, \tau \mid \mathbf{z}_{\mathrm{mix}}, \mathbf{c}_{\mathrm{text}}, \mathbf{c}_{\mathrm{vis}}, \mathbf{c}_{\mathrm{span}}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\Big] + \lambda_{\mathrm{aux}}\,\mathcal{L}_{\mathrm{aux}}\!\bigl(\mathrm{MLP}_l(\mathbf{h}^{(l)}),\; \mathbf{f}_{\mathrm{AED}}\bigr)
\end{aligned} \tag{8-11}$$

式中 $\mathbf{x}_1=[\mathbf{z}_{\mathrm{tgt}}\|\mathbf{z}_{\mathrm{res}}]$ 为目标与残余双轨潜态拼接，$\mathbf{z}_{\mathrm{mix}}$ 为原混音潜态，$\mathbf{c}_{\mathrm{text}},\mathbf{c}_{\mathrm{vis}},\mathbf{c}_{\mathrm{span}}$ 分别为文本、视觉掩码与时间跨度提示，$\mathbf{f}_{\mathrm{AED}}$ 为早中层声音事件检测辅助对齐特征。

| 入口特征 | 编码器与对齐方式 | 通道宽度 / 注入路径 |
|---|---|---|
| **双轨带噪态 $\mathbf{x}_\tau$** | 目标 `128d` + 残余 `128d` | `256d` · 通道拼接 |
| **原始混音 $\mathbf{z}_{\mathrm{mix}}$** | 冻结 DAC-VAE（`25 Hz`） | `128d` · 通道拼接 |
| **视觉掩码 $\mathbf{c}_{\mathrm{vis}}$** | SAM 2 + Meta PE 重采至 `25 Hz` | `64d` · 通道拼接 |
| **时间跨度 $\mathbf{c}_{\mathrm{span}}$** | 起止时间戳编码为 `+`/`<sil>` | `16d` · 通道拼接（合计 **`464d`**） |
| **文本描述 $\mathbf{c}_{\mathrm{text}}$** | 冻结 T5-base 变长语义序列 | 每层专用 Cross-Attention |

推理期 SAM Audio 不开 CFG，改用 **16 步二阶中点 ODE（Midpoint）**——每一步先算起点斜率试探半步、再在中点重算一次斜率迈出整步，所以单条候选消耗 `16 × 2 = 32 NFE`（`E08-13` 较 4 步 Euler 误差缩减近 `38×`）。为了挑出分离最干净的一条，它默认并行生成 `k = 8` 条候选再由无参考裁判重排，总计 **`256 NFE`**。

![图115 Meta SAM Audio 三模态统一分离架构：左到右三步走通多模态编码、双轨流匹配与双路解码重排](../figures/fig115_concept_sam_audio_dual_stem.png)

图 115 从左到右展示完整流水线：左侧编码 48 kHz 混音与视觉、跨度、文本条件；中框将 `464d` 帧对齐特征送入双轨 DiT，T5 文本走跨模态注意力；右侧将 `256d` 输出对半解码为目标与残余双轨，由 **SAJ + CLAP** 从 8 条候选中择优。拿仓内实存混音 [`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav)（巴赫钢琴 + 非洲手鼓，目标参考 [`ch08_chord_target.wav`](../codes/chapters/ch08/audio/ch08_chord_target.wav)）按 SAM Audio 推理链路做一次**端到端张量与守恒走查**（实听音频见 §8.4.2 软维纳教学代理对照 [`ch08_sam_separated_target.wav`](../codes/chapters/ch08/audio/ch08_sam_separated_target.wav)）：

| 走查环节 | 张量形状 / 核心运算（设时长 $T_{\mathrm{sec}} = 2.5\ \mathrm{s}$，`25 Hz` 对应 $T \approx 63$ 帧） | 本步物理与工程作用 |
|---|---|---|
| **① 编码拼装 `464d` 画布** | 原混音入 DAC-VAE 得 `(1, T, 128)`，拼双轨高斯噪声 `(1, T, 256)` + 视觉零占位 `(1, T, 64)` + 全段跨度 `(1, T, 16)` $\to$ **`(1, T, 464)`** | 帧对齐信号全沿通道拼接，保证毫秒级时间锁相 |
| **② 16 步 Midpoint ODE 渲染** | 提示 `"solo grand piano"` 经 T5 进每层 Cross-Attention；二阶中点法迭代 16 步（`32 NFE`/条），输出干净双轨 `(1, T, 256)` | 目标与残余同画布竞争，防止微弱钢琴尾音落入黑洞 |
| **③ Best-of-8 择优与守恒投影** | 并行采样 8 条候选（`256 NFE`），拆成 `2 × (1, T, 128)` 解码为目标/残余波形，经 `SAJ + CLAP` 择优后按式 `(8-13)` 平分残差 $\tfrac{1}{2}\mathbf{e}_{\mathrm{cons}}$ | 严格保证目标+残余零误差还原原混音（对应代理音频 SI-SDR 由 `+1.6` 跃至 **`+16.7 dB`**） |

<a name="sec-8-4-2"></a>

### 8.4.2 4 个数字证毕 SI-SDR 相移陷阱、混音守恒投影与 Best-of-`k` 拐点

评价分离波形好不好，不能因为模型把音量整体拧小了一半就判它失真。**尺度不变信号失真比（SI-SDR）**的做法是：先把估计波形 $\hat{\mathbf{s}}$ 往参考波形 $\mathbf{s}$ 上做垂线投影，算出最优缩放倍数 $\alpha^*$，剥离掉任意非零音量倍率 $c \neq 0$ 之后，再算平行信号能量与正交残差能量的对数比：

$$\alpha^* = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad
\mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}}) = 10\log_{10}\frac{\|\alpha^*\mathbf{s}\|_2^2}{\|\hat{\mathbf{s}} - \alpha^*\mathbf{s}\|_2^2}, \qquad
\mathrm{SI\text{-}SDR}(\mathbf{s}, c\hat{\mathbf{s}}) = \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}})\quad (c \ne 0) \tag{8-12}$$

式中 $\mathbf{s}$ 与 $\hat{\mathbf{s}}$ 分别为参考波形与分离估计波形，$\alpha^*$ 为最优投影缩放系数，$c\neq 0$ 为任意非零音量倍率。这个公式在判别式掩码分离里很好用，一碰到生成式分离模型却立刻暴露出一座惊人陷阱：**哪怕生成出的声音音色完美无瑕，只要波形整体漂移了区区 `1 ms`，SI-SDR 就能瞬间砸成 $-\infty\ \mathrm{dB}$**。不需要任何三角恒等式，**4 个数字直接证毕**——

1. 拿一个 `250 Hz` 正弦波（周期 `4 ms`），每隔 `1 ms` 采一个点，一个完整周期正好是 4 个数：$\mathbf{s} = [1,\ 0,\ -1,\ 0]$；
2. 把波形整体滞后仅仅 **`1 ms`**（四分之一周期），4 个数错位变成：$\hat{\mathbf{s}} = [0,\ 1,\ 0,\ -1]$；
3. 算一下它们的内积：$\langle \hat{\mathbf{s}}, \mathbf{s} \rangle = 0\times 1 + 1\times 0 + 0\times(-1) + (-1)\times 0 = \mathbf{0}$！

内积归零，投影系数 $\alpha^* = 0$，分子能量直接变成 `0`，SI-SDR 瞬间跌穿地板变成 $-\infty\ \mathrm{dB}$！此外还要小心纯反相（$c = -1$）虽然让平方比不变、但回加混音时会把声音抵消，验收须顺带查 $\alpha^* > 0$。这正是生成式分离必须配合无参考感知裁判 **SAJ**（SAM Audio Judge，1–5 分制）与真人盲听综合分 **OVR** 的根本原因。

![图 8-SVG-2 SI-SDR 正交投影与 250 Hz 相移归零陷阱示意](../figures/svg/svg_ch08_sisdr_phase_trap.svg)

图 8-SVG-2 把这两件事画成了直观几何：左图里任意拉伸估计向量 $\hat{\mathbf{s}}$，直角三角形等比缩放、夹角不变，故音量缩放不改得分；右图里 `1 ms` 延迟刚好把 `250 Hz` 波峰推到参考零点上，两向量张成直角，投影瞬间清零。

当影视后期要求分离出的目标轨与残余轨相加**零误差还原原混音**时，记守恒缺口 $\mathbf{e}_{\mathrm{cons}}=\mathbf{x}_{\mathrm{mix}}-(\hat{\mathbf{s}}_{\mathrm{tgt}}+\hat{\mathbf{s}}_{\mathrm{res}})$。由基本不等式 $a^2+b^2 \ge \tfrac{1}{2}(a+b)^2$ 可知，把缺口**均分一半**补进两轨，能在保证严格相加等于原混音的同时把总修改平方代价压到最低：

$$\tilde{\mathbf{s}}_{\mathrm{tgt}} = \hat{\mathbf{s}}_{\mathrm{tgt}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}}, \qquad
\tilde{\mathbf{s}}_{\mathrm{res}} = \hat{\mathbf{s}}_{\mathrm{res}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}} \implies \tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}} \tag{8-13}$$

其中 $\mathbf{e}_{\mathrm{cons}}=\mathbf{x}_{\mathrm{mix}}-(\hat{\mathbf{s}}_{\mathrm{tgt}}+\hat{\mathbf{s}}_{\mathrm{res}})$ 为混音守恒缺口，$\tilde{\mathbf{s}}_{\mathrm{tgt}},\tilde{\mathbf{s}}_{\mathrm{res}}$ 为平分缺口后的严格守恒双轨输出。拿单个采样点 3 秒心算：原混音 `10`，模型算出目标 `6`、残余 `2`，相加只得 `8`、缺口 `+2`；两轨各补 `+1` 变成 `7` 和 `3`，总平方代价 $1^2+1^2 = 2$ 严格小于全塞一轨的 $2^2+0^2 = 4$（`E08-14` 将 `9.9%` 守恒误差彻底清零并保持 `+15.6 dB` SI-SDRi，但代价是残余轨的一半误差会回灌进目标轨）。

最后看测试期并行采样 $k$ 条候选再重排（Best-of-$k$）的性价比。设单次采样真实质量标准差为 $\sigma_Q$、无参考裁判与真人听感的相关系数为 $\rho \in [0, 1]$，择优期望收益服从次线性极值律（$Z_j \sim \mathcal{N}(0,1)$，最大值期望只按 $\sim\sqrt{2\ln k}$ 缓慢爬坡）：

$$\Delta Q_{\mathrm{Bo}k} = \mathbb{E}\!\left[Q_{j^*} - \bar{Q}\right] \approx \rho\,\sigma_Q\,\mathbb{E}\!\left[\max_{1 \le j \le k} Z_j\right] \tag{8-14}$$

式中 $\Delta Q_{\mathrm{Bo}k}$ 为 Best-of-$k$ 重排的期望质量净增，$\rho$ 为裁判与真人听感的相关系数，$\sigma_Q$ 为单次采样质量标准差，$Z_j$ 为标准正态随机变量。

| 候选数 $k$ | 总前向次数（`32k` NFE） | 极值因子 $\mathbb{E}[\max Z_j]$ | `E08-16` 校准增益 | 性价比判定 |
|---|---|---|---|---|
| `1` | `32` | `0.00` | `0.0 dB` | 单次基线，偶发残留串音 |
| `2` | `64` | `0.56` | `+1.5 dB` | 首次翻倍收益最明显 |
| `4` | `128` | `1.03` | `+2.1 dB` | 稳步提升，算力适中 |
| **`8`（黄金拐点）** | **`256`** | **`1.42`** | **`+2.9 dB`** | **默认甜点，质量与开销平衡** |
| `16` | `512`（算力翻倍） | `1.77`（仅多 `+0.34`） | 边际骤减 | 算力翻番但耳朵几乎听不出差别 |

更致命的风险在于相关性 $\rho$：一旦碰到冷门乐器或强混响导致裁判与真人听感脱钩（$\rho \to 0$），重排期望收益直接归零，白烧 `8×` 算力甚至挑出迎合裁判偏置的失真样本。

![图44 Meta SAM Audio 六域文本提示分离实测 SAJ/主观 OVR 得分与测试期 Best-of-k 重排边际递减规律](../figures/fig44_ch08_sam_audio_stem_snr.png)

图 44 左栏引用原论文六域实测均值，双轨联合流匹配 `SAM Audio`（`SAJ 4.52 / OVR 4.09`）大幅甩开单轨生成 `FlowSep`（`2.27 / 2.42`）与判别式 `AudioSep`（`2.67 / 2.85`）；右栏直观画出了 `k = 8 (256 NFE)` 的边际拐点——离线后期追求极致分离度值得开到 `k = 8`，但 `256 NFE` 的算力账也彻底划清了它与 `<50 ms` 实时通话降噪（归口[第 18 章 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2)）的工程楚河汉界。

**四轨三步盲听打卡（试听前请调低音量；说明：本组分离轨为双轨守恒软维纳教学代理，非 SAM Audio 神经权重，四段 `16 kHz` WAV 基于真实 CC0 巴赫钢琴与陶土手鼓母源以共享增益导出）**：按“混音 $\to$ 分离 $\to$ 纯净参考”顺序听辨，亲自验证 `+15.0 dB` SI-SDRi 与零守恒残差：

| 听辨顺序与音频文件 | 相对目标 `SI-SDR` | 听觉与分离审计要点 |
|---|---|---|
| **① 混音输入**：[`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav) | `+1.6 dB` | 钢琴与手鼓物理叠加，低频鼓点瞬态明显遮蔽钢琴泛音 |
| **② 代理分离**：[`ch08_sam_separated_target.wav`](../codes/chapters/ch08/audio/ch08_sam_separated_target.wav) | **`+16.7 dB`** | **SI-SDRi `+15.0 dB`**，残余串音仅 `0.4%`，式 `(8-13)` 守恒误差严格为 `0` |
| **③ 目标参考**：[`ch08_chord_target.wav`](../codes/chapters/ch08/audio/ch08_chord_target.wav) | 基准锚点 | 纯净巴赫大钢琴乐段（目标轨） |
| **附：背景参考**：[`ch08_percussion_residual.wav`](../codes/chapters/ch08/audio/ch08_percussion_residual.wav) | 干扰参考 | 纯净非洲陶土手鼓打击乐段（残余轨） |

最后留一句评测提醒：[语言提示分离对照研究](https://arxiv.org/html/2612.22063v1)表明，验收必须把“音质干净”与“听懂提示词”拆开记分（例如提示抽门铃，模型却干干净净抽出了电话铃），无参考自动打分永远不能替代有参考相位检查与真人盲听。

---

<a name="sec-8-5"></a>

## 8.5 全章失效边界总表与 16 道零 GPU 练习（E08-01 ～ E08-16）

<a name="sec-8-5-1"></a>

### 8.5.1 全章核心机制失效边界速查

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救手段 |
|---|---|---|---|
| **AdaLN-Zero + OT-CFM + Dual-CFG** | `10～25` 步宽带音效与音乐合成 | 单 CFG $w_{\mathrm{cfg}}>7$ 或 Dual-CFG $w_1+w_2>9$ 触发高频削波；超 3 个重叠事件易漏检倒序 | 守住 $w_1+w_2\le 9$；叠加思维链剧本或显式时间戳，商用前在[生态看板 · 许可矩阵](../site/ecosystem.html#tab-license)查许可 |
| **开环自回归全曲音乐 LM** | 中短乐段强歌词咬字 | 无宏观锚点时拍速偏置按式 `(8-6)` 随小节平方膨胀，超 3 分钟脱轨 | 改用混合规划 LM + 分块 DiT 或符号总谱主干；核查风格编码器依赖许可 |
| **V2A / JAVG 跨帧率同步** | 单镜头清晰音画物理同步 | `160 BPM` 三十二分音符在 `12.5 Hz` 帧碰撞率达 `37.5%`；反物理常识提示易屈服视觉先验 | 配 Scaled-RoPE + `25 FPS` 同步特征 + Audio Sink，并保留带符号 ITU-R 窗验收 |
| **双轨流匹配分离（SAM Audio）** | 离线多模态高精度后期分轨 | `Best-of-8` 耗 `256 NFE` 无法实时流式；`1 ms` 相移即砸穿 SI-SDR 且裁判失配（$\rho\to 0$）时重排坍塌 | 实时降噪交[第 18 章 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2)；后期叠加式 `(8-13)` 守恒投影并配 SAJ + 盲听 |

### 配套动手微玩具与独立习题册（E08-01 ～ E08-16，共 16 题）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **16 道零 GPU 分阶练习（E08-01 ～ E08-16）**收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy05`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 05`，亲耳对比“CFG 过冲与音频生成引导”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **打开本章完整习题与分步解析**：[第 8 章 · 音乐、音效、原生音视频生成与指令分离 · 配套习题册（16 题）](../exercises/ex08_music-sfx-av-generation.md)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E08-01` 或 `check ch08`

> **本章 3 句接力棒（递交[第 9 章 · 全双工对话](09_full-duplex-dialogue.md)）**：
> 1. 到这里，你已经掌握了用连续 VAE、1D DiT 流匹配、Scaled-RoPE 双表锁相与双轨守恒分离去生成和拆解任意宽带声音与音视频的核心杠杆。
> 2. 但本章所有的模型都在“按一次生成键、离线或单向吐出成品”的安静棚里工作——一旦把它们搬上实时电话线，对面坐着一个随时会停顿想词、轻声附和“嗯嗯”或突然插话改口的活人，单向生成立刻全线失灵。
> 3. 下一章正式开启第三部分“实时对话与智能体系统篇”，我们走进一通真实的 5 秒航班改签电话，拆解模型如何在 `200 ms` 节拍内一边听、一边说、自然打断。

## 延伸阅读与核心文献

1. **音效扩散与表征对齐**：Liu et al. (2023), *AudioLDM 2* (`2308.05734`); Tjandra et al. (2025), *Audiobox Aesthetics* (`2502.05139`); Evans et al. (2024), *Stable Audio* (`2402.04825`, `2407.14358`) & Novack et al. (2025), *Open Small* (`2505.08175`); Yu et al. (2024), *REPA* (`2410.06940`); Hung et al. (2024), *TangoFlux* (`2412.21037`); Liu et al. (2025), *ThinkSound* (`2506.21448`); Sun et al. (2026), *MiDashengLM-Gen* (`2608.11804`).
2. **全曲音乐生成**：Copet et al. (2023), *MusicGen* (`2306.05284`); Gong et al. (2026), *ACE-Step 1.5* (`2602.00744`); Jiang et al. (2025), *DiffRhythm 2* (`2510.22950`); Yuan et al. (2026), *YuE2* (`2609.33757`).
3. **音画同步与原生 JAVG**：Iashin et al. (2024), *Synchformer* (`2401.16423`); Cheng et al. (2024), *MMAudio* (`2412.15322`); Shan et al. (2025), *HunyuanVideo-Foley* (`2508.16930`); HaCohen et al. (2026), *LTX-2* (`2601.03233`); Su et al. (2026), *OmniForcing* (`2603.11647`); Cui et al. (2026), *AV-Phys Bench* (`2605.07061`); *StemCue* (`2612.17710`).
4. **指令分离与编辑**：Liu et al. (2023), *AudioSep* (`2308.05037`); Yuan et al. (2024), *FlowSep* (`2409.07614`); Shi et al. (2025), *SAM Audio* (`2512.18099`); 语言提示分离感知评测 (`2612.22063`).
