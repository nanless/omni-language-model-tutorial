# 第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器

🌐 **简体中文** ｜ [English](../chapters_en/03_neural-codecs-tokenizers.md)

> **前置知识与复现提示**：本章承接[第 0 章](00_math-foundations.md)的信号与卷积感受野底座以及[第 2 章](02_acoustic-frontends-ssl.md)听觉前端，从零完整推导离散量化数学，系统剖析 **Mimi、Qwen-TTS-Tokenizer-12Hz、S3Tokenizer、X-Codec 2.0 与 Code2Wav**。多码本自回归排布见第 6 章，全双工调度见第 9 章，评测总账见第 15 章，无离散化的连续方案见第 17 章。全章 20 道零 GPU 实验与 8 段音频见 [`chapter03_experiments.py`](../codes/chapters/ch03/chapter03_experiments.py) 与 [`MANIFEST.json`](../codes/chapters/ch03/audio/MANIFEST.json)，强烈推荐配合交互实验室 **[Lab 1：梅尔、RVQ 与神经编解码器](../assets/readme/lab/lab01_mel_rvq_codec.html)** 边调参数边试听。
>
> **双轨阅读路线（新手建议先走首遍主干，二遍再展开进阶证明与折叠谱系）**：
>
> - **🌱 首遍主干必读**：§3.1.1–§3.2.5（重点掌握 STE、RVQ/FSQ 与合成/真实人声听觉对照）、§3.3.1–§3.3.3（Mimi Split-RVQ 与四大流派决策总表）、§3.5.3–§3.6.2（因果流式重建与章节收束）。
> - **🔬 二遍进阶与谱系选读**：§3.1.3 SimVQ 与旋转技巧双镜反射证明、§3.3.4 声调语言 $f_0$ 保调设计、§3.4 超低帧率与 VFR 抖动分析，以及 §3.3.2 / §3.4.2 折叠模型谱系与 [HB-01 编解码器源码手册](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md)。

第 2 章解决了让大模型“听懂声波”的问题；可一旦模型需要**开口说话，或在统一离散词表里同时听写与发声**，就必须打通双向离散链路——编码器把连续波形压成极低码率的整数编号，解码器或声码器再在数十毫秒内无咔哒地还原为高保真波形。

> **30 秒先看懂神经音频编解码器全貌（贯穿全章的 2 秒追踪锚点）**
>
> 在进入任何损失函数之前，先把整条流水线刻进脑海。追踪一段 **$2.0\ \mathrm{s}$、$24\ \mathrm{kHz}$ 单声道语音** `(1, 48000)`：
> `波形 (1, 48000)` →（因果编码器 $1920\times$）→ `连续潜特征 (1, 25, 512)` →（查字典 / 隐式格点）→ `整数矩阵 (1, 25, 8) ∈ [0..2047]` →（因果解码器 $1920\times$）→ `重建波形 (1, 48000)`。
>
> **先算一个 1D/2D 极小量化玩具，打通本章最核心的直觉**：
>
> - **一维直觉**：编码器吐出一个连续数 `2.3`，码本里只有整数刻度 `{0, 1, 2, 3}`，挑最近邻就变成离散值 `2.0`。
> - **二维 STE 玩具（对照图 98 顶栏）**：编码器吐出二维向量 $\mathbf{z}_e = [2.3, 1.8]$，查表命中最近码字 $\mathbf{z}_q = [2.0, 2.0]$。因为“取最近邻”像楼梯一样处处平顶，导数几乎处处为 $0$，反向梯度到这里会直接断掉！直通估计器（STE）用一句极巧的代码 $\mathbf{z}_q^{\mathrm{STE}} = \mathbf{z}_e + \operatorname{sg}[\mathbf{z}_q - \mathbf{z}_e]$ 搭起桥梁：前向时 $\mathbf{z}_e$ 抵消、输出精确等于 $[2.0, 2.0]$；反向时 $\operatorname{sg}[\cdot]$ 阻断梯度、导数恒为 $1$，把下游梯度原封不动传回 $\mathbf{z}_e$！
>
> 带着这张总览地图，整章按顺序解决把玩具流水线升级为工业级系统的 **5 项核心设计问题**：
>
> 1. **§3.1（抗相移损失与梯度回传）**：如何让重建损失对相位平移鲁棒，并消除离散查表的梯度断流与死码坍缩；
> 2. **§3.2（量化容量与码本利用率）**：单个码本精度不够时如何靠**多级残差（RVQ）**接力逼近，或改用**隐式网格（FSQ/BSQ）**免去可学习码表，并检查实际利用率；
> 3. **§3.3（语义与声学解耦）**：如何像 **Mimi Split-RVQ** 那样并行分离 `CB0` 语义蒸馏与 `CB1..7` 声学残差；
> 4. **§3.4（帧率下探与攒帧延迟）**：为什么 $6.25\ \mathrm{Hz}$ 受限于 $160\ \mathrm{ms}$ 物理攒帧底线，变帧率又会带来什么前瞻抖动；
> 5. **§3.5（低延迟无爆音重建）**：如何用因果卷积环形缓存与互补 Hann OLA 在首帧 $97\ \mathrm{ms}$ 内还原零咔哒波形。

> **最小操作指标盒（编解码器重建质量速查，完整定义见第 15 章）**
>
> - **`PESQ-WB / PESQ-NB ↑`**：ITU-T P.862 侵入式语音质量分（宽带上限 $4.64$、窄带上限 $4.55$），强依赖逐样本时间与相位对齐。
> - **`STOI ↑`**：短时客观可懂度（$[0, 1]$），衡量重建与参考语音时频包络相关性。
> - **`UTMOS ↑`**：神经网络免参考自然度预测分（$1\sim 5$）；仅作代理指标，**不等同于真人盲听 MOS**。
> - **`dWER ↓`**：以表 3-2 的 ZipCodec 为例，用同一 Whisper-small 分别转写原音与重建音，以原音转写为参考计算词错误率。若改用人工真值作参考，得到的是重建 WER。
> - **`WavLM SIM-o / SIM-r ↑`**：说话人嵌入的原始余弦范围为 $[-1,1]$。同向向量得 1，反向得 $-1$。`SIM-o` 对照原始参考音，`SIM-r` 对照同一编解码器重建后的参考音，共有的编解码染色可能抬高后者。比较前核对参考音、嵌入模型与分数映射（第 15 章 §15.3.3）。

阅读本章评测数据时请牢记两条工程底线：代理分高可能掩盖局部电子伪影，须结合试听与域外探针核查；分块流式（`streaming`）不等于严格因果（`strictly causal`），首包延迟必须拆清缓冲、前瞻与计算耗时。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 多分辨率 STFT、对抗判别器与 STE/EMA 量化基础（[§3.1](#sec-3-1)） | 式 (3-1) ～ 式 (3-10) | 图 98 | [`E03-01`](#e03-01) ～ [`E03-06`](#e03-06) |
| RVQ 码率-失真缩放与无查表标量量化 FSQ/LFQ/BSQ（[§3.2](#sec-3-2)） | 式 (3-11) ～ 式 (3-17) | 图 14、图 91、图 15 | [`E03-07`](#e03-07) ～ [`E03-09`](#e03-09) |
| 语义-声学解耦 Split-RVQ（Mimi）与声调 $f_0$ 坍塌（[§3.3](#sec-3-3)） | 式 (3-18) ～ 式 (3-24) | 图 99、图 16、图 17、图 80 | [`E03-10`](#e03-10)、[`E03-11`](#e03-11)、[`E03-19`](#e03-19)、[`E03-20`](#e03-20) |
| 超低帧率编解码与因果流式声码器抗混叠拼接（[§3.4–§3.5](#sec-3-4)） | 式 (3-25) ～ 式 (3-33) | 图 100、图 18、图 19 | [`E03-12`](#e03-12) ～ [`E03-18`](#e03-18) |

---

<a name="sec-3-1"></a>

## 3.1 神经编解码器目标函数：多分辨率 STFT、对抗 GAN 与量化梯度

明确“波形 $\to$ 潜特征 $\to$ 离散查表 $\to$ 重建波形”的骨架后，端到端训练首先要回答三个问题：为什么不能直接对波形算均方误差（MSE）？怎样防止多判别器博弈失稳？离散最近邻的梯度又该怎么传回去？本节逐项拆解。

<a name="sec-3-1-1"></a>

### 3.1.1 多分辨率 STFT 损失：为何时域 L2 会被相位偏移击垮

**两个极小微算例讲透设计动机**。先看为什么时域逐样本 $L_2$ 会失效：把一根纯正弦波 $\sin(\omega t)$ 平移半个周期变成 $-\sin(\omega t)$，人耳听感几乎毫无变化，但逐样本平方差 $\|\sin - (-\sin)\|_2^2 = \|2\sin\|_2^2 = 4\|\sin\|_2^2$ 直接暴涨为原信号能量的 **4 倍**！面对相位难以逐点预测的高频泛音，时域 $L_2$ 会逼着网络输出趋近于零的发闷平均声波。

因此工业界改在 STFT 幅度谱上算**多分辨率 STFT 损失（MR-STFT）**，并把**线性谱收敛**与**对数幅度 $L_1$** 成对捆绑。为什么两项缺一不可？看两个频点就懂：

- **响亮低频基音**（真值 `10.0` vs 预测 `9.5`）：线性差 `0.5` 很大，对数差 $|\ln 10 - \ln 9.5| \approx 0.05$ 很小——由线性项主导抓稳大能量骨架。
- **微弱高频擦音**（真值 `0.01` vs 预测 `0.001`）：线性差 `0.009` 几乎被淹没，对数差 $|\ln 0.01 - \ln 0.001| \approx 2.30$ 极为醒目——由对数项敏锐揪出微弱高频齿音与泛音失真！

记真实与重建波形为 $x[n]$、$\hat{x}[n]$，选定 $M$ 组兼顾短窗（锁瞬态）与长窗（锁谐波）的 STFT 配置 $\{(N_{\mathrm{fft}}^{(m)}, H^{(m)}, N_{\mathrm{win}}^{(m)})\}_{m=1}^{M}$。设第 $m$ 尺度线性幅度谱为 $\mathbf{S}_m = |X_m[k,\ell]|$ 与 $\hat{\mathbf{S}}_m = |\hat{X}_m[k,\ell]|$，单尺度谱收敛损失与对数幅度 $L_1$ 损失定义为：

$$\mathcal{L}_{\mathrm{sc}}^{(m)}(x, \hat{x}) = \frac{\|\mathbf{S}_m - \hat{\mathbf{S}}_m\|_{F}}{\|\mathbf{S}_m\|_{F} + \varepsilon}, \qquad \mathcal{L}_{\mathrm{mag}}^{(m)}(x, \hat{x}) = \frac{1}{N_m}\left\|\ln(\mathbf{S}_m + \varepsilon) - \ln(\hat{\mathbf{S}}_m + \varepsilon)\right\|_{1} \tag{3-1}$$

其中 $\|\cdot\|_F$ 为弗罗贝尼乌斯范数，$N_m$ 为时频网格元素总数，$\varepsilon = 10^{-7}$ 防止取对数溢出。跨 $M$ 个尺度取平均得总 MR-STFT 损失：

$$\mathcal{L}_{\mathrm{MR\text{-}STFT}}(x, \hat{x}) = \frac{1}{M}\sum_{m=1}^{M}\left(\mathcal{L}_{\mathrm{sc}}^{(m)}(x, \hat{x}) + \mathcal{L}_{\mathrm{mag}}^{(m)}(x, \hat{x})\right) \tag{3-2}$$

当 $\hat{x} \equiv x$ 时各项严格归零。在 `E03-01` 的 $16\ \mathrm{kHz}$ 双谐波信号上（三尺度 `256/512/1024`），核心函数 `multi_resolution_stft_loss` 给出鲜明对照：恒等输入损失为 **`0.0`**；纯相移（$+0.8 / -1.1\ \mathrm{rad}$）下谱收敛项仅 **`0.0021`**（总损失 `0.3490`）；改变高频谐波包络后，谱收敛项增至 **`0.4814`**（总损失 `1.3313`）。三尺度均用周期 Hann 窗，帧移为窗长的四分之一。用未舍入的两组平均谱收敛项相除得约 **224.25 倍**，用展示值反除会高估倍率。

<a name="sec-3-1-2"></a>

### 3.1.2 对抗 GAN Hinge 损失、特征匹配与梯度平衡

> **前置微桥接：GAN 对抗与流匹配直觉**。**Hinge GAN**（在离散编解码中由 VQGAN `arXiv:2012.09841` 与音频编解码器普及）让判别器给真语音打分超过 $+1$、假语音低于 $-1$，生成器则借特征匹配对齐中层声学统计；而 §3.5.2 还将遇到的 **DiT / 条件流匹配（CFM）**则把噪声沿速度场分步积分为梅尔谱（详见第 5、8 章），高保真但需多步迭代。

纯幅度谱损失抹去了相位耦合，在 $1\sim 3\ \mathrm{kbps}$ 下易出现金属嗡鸣。工业编解码器因此引入三类互补判别器：

- **多周期波形判别器（MPD）**：将长度 $L$ 的一维波形按质数周期 $p \in \{2, 3, 5, 7, 11\}$ 折叠为 $\lceil L/p \rceil \times p$ 二维矩阵，使间隔 $p$ 的采样 $x[n], x[n+p], \dots$ 排入同一纵列并由 $k_h \times 1$ 纵向卷积核扫描。选用质数而非 $\{2, 4, 8\}$ 可避免公倍数周期的冗余重叠，从而精准捕捉浊音谐波毛刺。
- **多尺度波形判别器（MSD）**：在原波形及 $2\times$、$4\times$ 平均池化降采样波形上运行步幅一维卷积，跨频带审查时域包络平滑度（§3.5.1 的 HiFi-GAN 即配对 MPD 与 MSD）。
- **多尺度复谱判别器（MS-STFTD）**：EnCodec 与 Mimi 将时域 MSD 升级为多窗长复数 STFT 的实部与虚部二维卷积，直接审计局部相位一致性。

记 $K_D$ 个判别器为 $\{\mathcal{D}_{\phi, k}\}_{k=1}^{K_D}$，生成波形为 $\hat{x} = \mathcal{G}_\theta(x)$。铰链对抗目标为：

$$\begin{aligned}
\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\left(\mathbb{E}_{x}\!\left[\max\!\left(0,\, 1 - \mathcal{D}_{\phi, k}(x)\right)\right] + \mathbb{E}_{\hat{x}}\!\left[\max\!\left(0,\, 1 + \mathcal{D}_{\phi, k}(\hat{x})\right)\right]\right), \\
\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}\!\left[\max\!\left(0,\, 1 - \mathcal{D}_{\phi, k}(\hat{x})\right)\right], \qquad
\mathcal{L}_{\mathcal{G}}^{\mathrm{std}} = -\frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}\!\left[\mathcal{D}_{\phi, k}(\hat{x})\right]
\end{aligned} \tag{3-3}$$

SoundStream、EnCodec 与 Mimi 采用带间隔截断的 $\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}}$：当 $\mathcal{D}(\hat{x}) < 1$ 时导数为 $-1$，而 $\mathcal{D}(\hat{x}) \ge 1$ 时导数归零饱和；相比 $\mathcal{L}_{\mathcal{G}}^{\mathrm{std}}$ 恒为 $-1$ 的无界推力，截断机制避免过度追分毁掉音色。

训练同时引入跨 $L_k$ 中间层的**归一化特征匹配损失**锚定听觉统计：

$$\mathcal{L}_{\mathrm{FM}}(\mathcal{G}_\theta) = \frac{1}{K_D}\sum_{k=1}^{K_D}\frac{1}{L_k}\sum_{l=1}^{L_k} \frac{\left\|\mathcal{D}_{\phi, k}^{(l)}(x) - \mathcal{D}_{\phi, k}^{(l)}(\hat{x})\right\|_{1}}{\left\|\mathcal{D}_{\phi, k}^{(l)}(x)\right\|_{1} + \varepsilon} \tag{3-4}$$

多损失联训时常出现单一项梯度量级压垮其余项的难题。例如若 MR-STFT 梯度范数为 $100$、GAN 梯度范数为 $1$，等权相加会让对抗项占比不足 $1\%$。EnCodec（`arXiv:2210.13438`）的**梯度损失平衡器**在解码器输出处先按指数滑动范数归同尺度 $\tilde{\mathbf{g}}_i = w_i \frac{\mathbf{g}_i}{\mathrm{EMA}(\|\mathbf{g}_i\|_2)}$ 再加权，使超参脱离量纲束缚。Mimi（`arXiv:2410.00037`）进一步在 $1.1\ \mathrm{kbps}$ 下省去逐点重建损失，仅凭对抗 Hinge、特征匹配与语义蒸馏即获得更锐利人声。

**手算核验（`E03-02`）**：设判别器真样本打分 `[1.2, 0.8, 0.5, 1.5]`，弱假样本 `[-0.9, -0.4, -1.3, -0.2]`，强假样本 `[0.8, 0.9, 1.1, 0.7]`。

代入式 (3-3) 得真分支均值 $0.175$、弱假分支均值 $0.375$，合计 $\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} = \mathbf{0.55}$；生成器 `codec_hinge` 从弱假样本的 $\mathbf{1.70}$ 降至强假样本的 $\mathbf{0.15}$；两层归一化特征匹配均值为 $(0.10 + 0.20)/2 = \mathbf{0.15}$。

<a name="sec-3-1-3"></a>

### 3.1.3 量化梯度流：STE 精确反传、EMA 死码重启、SimVQ 与旋转技巧

回到开篇的二维玩具 $\mathbf{z}_e = [2.3, 1.8] \to \mathbf{z}_q = [2.0, 2.0]$。标准 **VQ-VAE**（`arXiv:1711.00937`）在实际训练中面临两大顽疾：**码本坍缩**（绝大多数码字永远选不中而“死掉”，如早期 CosyVoice 1 仅用约 $23\%$）与 **STE 恒等雅可比忽略角度偏差**。2023～2025 年形成了四代系统化修复。

![图98 VQ-VAE 前向离散不可微断点与反向直通估计、旋转技巧及 SimVQ 梯度流](../figures/fig98_concept_vq_ste_gradient.png)

**三步读懂图 98**：

1. **盯紧顶栏红框与中路断点**：输入向量经 ① 编码器输出 $\mathbf{z}_e = [2.3, 1.8]$，在 ② `argmin` 查表处导数处处为 $0$（红色虚线框阻断）；顶栏 ⑤ STE 公式 $\mathbf{z}_q^{\mathrm{STE}} = \mathbf{z}_e + \operatorname{sg}[\mathbf{z}_q - \mathbf{z}_e]$ 像一座高架桥，前向把精确值 $[2.0, 2.0]$ 送进 ④ 解码器，反向让梯度 $\partial\mathcal{L}/\partial\mathbf{z}_q$ 直接跨过断点乘以 $1$ 传回 ① 编码器。
2. **用双行拆解秒懂 PyTorch 的 `.detach()` 写法**：`z_q_ste = z_e + (z_q - z_e).detach()` 为什么既不改前向值又能传梯？前向看数值：$\mathbf{z}_e + (\mathbf{z}_q - \mathbf{z}_e) = \mathbf{z}_q$（精确抵消）；反向看导数：括号加了停止梯度 $\operatorname{sg}[\cdot]$ 导数为 $0$，只剩 $\partial \mathbf{z}_e / \partial \mathbf{z}_e = \mathbf{I}$！
3. **扫览底栏三张演进卡**：卡 1 用码本/承诺损失或 EMA 重启抢救死码；卡 2 用**旋转技巧**在反传时把 $\mathbf{z}_e$ 与 $\mathbf{z}_q$ 的夹角和模长比画进雅可比矩阵；卡 3 分别通过 **SimVQ** 耦合全体码字，或彻底跳进 §3.2.4 的无查表隐式量化（FSQ / BSQ）。

#### 1. VQ-VAE 逐元素解析梯度与两项拉扯损失（`E03-03`）

最近邻映射 $k_t^*(\mathbf{z}_{e,t}) = \arg\min_k \|\mathbf{z}_{e,t} - \mathbf{e}_k\|_2^2$ 在每个 Voronoi 胞腔内部局部恒定，故 $\partial \mathbf{e}_{k_t^*}/\partial \mathbf{z}_{e,t} = \mathbf{0}$ 几乎处处成立。

STE 沿链式法则把该零雅可比替换为 $\partial \mathbf{z}_{q,t}^{\mathrm{STE}}/\partial \mathbf{z}_{e,t} = \mathbf{I}$，使重建梯度只流回编码器而不触及码本 $\mathbf{E}$。因此须配对**码本损失 $\mathcal{L}_{\mathrm{cb}}$**与**承诺损失 $\mathcal{L}_{\mathrm{cmt}}$**，设 $\mathbf{Z}_e \in \mathbb{R}^{T \times D}$、$\mathbf{E} \in \mathbb{R}^{V \times D}$ 并跨 $TD$ 元素求均值：

$$\begin{aligned}
\mathbf{z}_{q,t}^{\mathrm{STE}} &= \mathbf{z}_{e,t} + \operatorname{sg}\!\left[\mathbf{z}_{q,t} - \mathbf{z}_{e,t}\right], \\
\mathcal{L}_{\mathrm{cb}} &= \frac{1}{TD}\sum_{t=1}^{T}\left\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\right\|_2^2, \qquad
\mathcal{L}_{\mathrm{cmt}} = \frac{\beta_{\mathrm{cmt}}}{TD}\sum_{t=1}^{T}\left\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\right\|_2^2, \\
\frac{\partial \mathcal{L}}{\partial \mathbf{z}_{e,t}} &= \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}} + \frac{2\beta_{\mathrm{cmt}}}{TD}\left(\mathbf{z}_{e,t} - \mathbf{e}_{k_t^*}\right), \qquad
\frac{\partial \mathcal{L}_{\mathrm{cb}}}{\partial \mathbf{e}_k} = -\frac{2}{TD}\sum_{t:\, k_t^* = k}\left(\mathbf{z}_{e,t} - \mathbf{e}_k\right)
\end{aligned} \tag{3-5}$$

由停止梯度性质可逐项验算：$\partial\mathcal{L}_{\mathrm{cb}}/\partial\mathbf{z}_{e,t}=\mathbf{0}$ 且 $\partial\mathcal{L}_{\mathrm{cmt}}/\partial\mathbf{e}_k=\mathbf{0}$；沿 $-\eta\partial\mathcal{L}_{\mathrm{cb}}/\partial\mathbf{e}_k$ 更新时，码字严格向命中帧质心移动。

约束权重 $\beta_{\mathrm{cmt}}$ 存在双向极限：取 $0$ 时编码器输出模长 $\|\mathbf{z}_{e,t}\|_2$ 可能相对码本无限漂移；取 $\beta_{\mathrm{cmt}} \gg 1$ 时则把全体输出死锁在单个静止码字上。

**手算验证**：取 $T=2, D=2, \beta_{\mathrm{cmt}}=0.25$，$\mathbf{z}_{e,0} = [1.2, -0.7]^\top$、$\mathbf{z}_{e,1} = [-0.8, 0.9]^\top$，码本 $\mathbf{e}_0 = [1, -1]^\top$、$\mathbf{e}_1 = [-1, 1]^\top$、$\mathbf{e}_2 = [0, 0]^\top$。最近邻命中 `[0, 1]`，前向差为 $0.0$。

两帧残差平方和为 $0.04+0.09=0.13$ 与 $0.04+0.01=0.05$，合计 $0.18$ 除以 $TD=4$ 得 $\mathcal{L}_{\mathrm{cb}} = \mathbf{0.045}$。承诺偏导 $\frac{2\times 0.25}{4}\times 0.2 = 0.025$（差 $2.75 \times 10^{-12}$）；活跃码字 $\partial\mathcal{L}_{\mathrm{cb}}/\partial\mathbf{e}_0 = [-0.1, -0.15]^\top$，死码 $\partial\mathcal{L}_{\mathrm{cb}}/\partial\mathbf{e}_2 = [0, 0]^\top$。

#### 2. 码本坍缩诊断与 EMA 死码重启（`E03-04`）

观察式 (3-5) 末行：只要某个码字 $\mathbf{e}_k$ 在初始化时偏离数据分布、没被任何帧选中，它的梯度就永远是 $0$，永久沦为**死码**！工程上同步监控**活跃利用率 $U$** 与**码本困惑度 $\mathrm{PPL}$**（记批内命中频率 $p_k$）：

$$U = \frac{1}{V}\sum_{k=1}^{V}\mathbb{I}(p_k > 0), \qquad H = -\sum_{k:\, p_k > 0} p_k \ln p_k, \qquad \mathrm{PPL} = \exp(H) \in [1, V] \tag{3-6}$$

SoundStream 与 EnCodec 采用在线 $k$-均值 EMA 更新与死码重启阈值 $N_{\mathrm{dead}}$——凡是活跃计数跌破阈值的冷码字，直接重设为当批活跃编码向量：

$$\begin{aligned}
N_k^{(t)} &= \gamma N_k^{(t-1)} + (1 - \gamma)\, n_k^{(t)}, \qquad \mathbf{m}_k^{(t)} = \gamma \mathbf{m}_k^{(t-1)} + (1 - \gamma)\sum_{i:\, k_i^* = k} \mathbf{z}_{e,i}, \\
\tilde{N}_k^{(t)} &= \frac{N_k^{(t)} + \varepsilon}{N_{\mathrm{tot}}^{(t)} + V\varepsilon}\, N_{\mathrm{tot}}^{(t)}, \qquad \mathbf{e}_k^{(t)} = \frac{\mathbf{m}_k^{(t)}}{\max(\tilde{N}_k^{(t)}, \varepsilon)}, \qquad N_k^{(t)} < N_{\mathrm{dead}} \implies \mathbf{e}_k^{(t)} \leftarrow \mathbf{z}_{e, r_k}
\end{aligned} \tag{3-7}$$

采用 EMA 后可删去 $\mathcal{L}_{\mathrm{cb}}$（仅保留 $\mathcal{L}_{\mathrm{cmt}}$），相当于在有效记忆窗 $1/(1-\gamma)$ 步内求指数加权质心：$\gamma=0.99$ 对应 $100$ 步记忆；$\gamma\to 0$ 退化为高方差单批 $k$-均值，$\gamma\to 1$ 则冻结码本。拉普拉斯平滑 $\tilde{N}_k$ 满足总质量守恒 $\sum_k \tilde{N}_k = N_{\mathrm{tot}}$：活跃码字（$N_k\gg\varepsilon$）几乎不变，死码（$N_k=0$）则被托底在约 $\varepsilon>0$ 以防 `0/0` 溢出。

工程落地时有一处关键细节：重启 $\mathbf{e}_k \leftarrow \mathbf{z}_{e, r_k}$ 必须同步重置 $N_k^{(t)} \leftarrow \max(N_{\mathrm{dead}}, 1)$ 与 $\mathbf{m}_k^{(t)} \leftarrow N_k^{(t)}\mathbf{z}_{e, r_k}$，否则下步相除 $\mathbf{m}_k/\tilde{N}_k$ 会把新码字拽回陈旧死态。

例如取 $\gamma=0.8, N_{\mathrm{dead}}=1.5$，旧计数 $1.8$ 衰减至 $0.8\times 1.8=1.44<1.5$ 触发重启后，须同步写入 $N_k=1.5$ 与 $\mathbf{m}_k=1.5\mathbf{z}_{e,r_k}$。在 `E03-04`（$V=32, D=4$）中，朴素查找仅激活 $4/32$（$U=\mathbf{0.125}$、$\mathrm{PPL}=\mathbf{3.595}$）；经 $4$ 轮同步重启共 $33$ 次，利用率升至 **$1.0$**、困惑度跃至 **$29.021$**（三代曲线见图 15）。

#### 3. SimVQ：用“旋转整块棋盘”耦合全体码字（`E03-05`）

有没有办法不靠启发式重启，只改一行线性层就根治单码更新孤立？**SimVQ**（ICCV 2025，`arXiv:2411.02038`）把随机码本基底 $\mathbf{C} \in \mathbb{R}^{V \times D_c}$ **冻结不动**，只训练单一共享线性矩阵 $\mathbf{W} \in \mathbb{R}^{D_c \times D}$ 生成有效码本 $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$。

把标准 VQ 想成“棋盘上每次只挪动被选中的 1 颗棋子”，把 SimVQ 想成“所有棋子粘在同一块透明板上，优化器旋转平移整块板 $\mathbf{W}$”！记梯度 $\mathbf{G}_{\mathrm{eff}} = \frac{\partial \mathcal{L}}{\partial \mathbf{C}_{\mathrm{eff}}}$：

$$\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \mathbf{C}^\top \mathbf{G}_{\mathrm{eff}}, \qquad \Delta \mathbf{C}_{\mathrm{eff}} = \mathbf{C}\left(\mathbf{W} - \eta \frac{\partial \mathcal{L}}{\partial \mathbf{W}}\right) - \mathbf{C}\mathbf{W} = -\eta\left(\mathbf{C}\mathbf{C}^\top\right)\mathbf{G}_{\mathrm{eff}} \tag{3-8}$$

若只命中 **1 个码字**且其梯度非零，按上式更新 $\mathbf{W}$ 时，哪些行会移动取决于格拉姆矩阵 $\mathbf{C}\mathbf{C}^\top$ 中对应的一列。只有当该列每项都非零，才会牵动全部 $V$ 个有效码字。在 `E03-05` 中，直接 VQ 仅动 $1$ 个码字，SimVQ 联动全部 **$16/16$** 个；若 $\mathbf{C} = \mathbf{I}_V$ 则退回标准 VQ。与之互补的 **IBQ**（`arXiv:2412.02692`）则经全体码字软分布实现联合梯度回传。

#### 4. 旋转技巧（Rotation Trick）：保角保模梯度传输（`E03-06`）

**先看 2D 几何直觉（对照图 98 底栏卡 2）**：假设编码器输出指向正东 $\mathbf{z}_e = [2.0, 0]$，吸附到指向正北的码字 $\mathbf{z}_q = [0, 1.5]$（逆时针转 $+90^\circ$、缩放 $0.75$ 倍）。此时下游传回向东梯度 $\mathbf{g} = [1.0, 0]$。若直接对 $\mathbf{z}_q$ 做梯度下降，更新方向便是向西的 $-\mathbf{g}$。

标准 STE 把 $[1.0, 0]$ 原样传给 $\mathbf{z}_e$。若直接对 $\mathbf{z}_e$ 做一小步梯度下降，它会沿负横轴移动，长度减小。 **Rotation Trick**（ICLR 2025，`arXiv:2410.06424`）构造正交旋转 $\mathbf{R}$ 与模长缩放 $\lambda$ 使 $\mathbf{z}_q = \lambda\mathbf{R}\mathbf{z}_e$ 精确成立，再对 $\lambda\mathbf{R}$ 停梯，反传时梯度经 $\lambda\mathbf{R}^\top$ 顺时针转回 $90^\circ$ 变成 $[0, -0.75]$。因此直接对 $\mathbf{z}_e$ 做梯度下降时，更新方向朝北。

记单位向量 $\hat{\mathbf{z}}_e = \mathbf{z}_e / \|\mathbf{z}_e\|_2$、$\hat{\mathbf{z}}_q = \mathbf{z}_q / \|\mathbf{z}_q\|_2$ 与角平分单位向量 $\hat{\mathbf{r}} = \frac{\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q}{\|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2}$。

在反向退化情形 $\hat{\mathbf{z}}_q = -\hat{\mathbf{z}}_e$ 下，对 $D \ge 2$ 任取单位向量 $\hat{\mathbf{u}} \perp \hat{\mathbf{z}}_e$ 并令 $\mathbf{R} = \mathbf{I} - 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{u}}\hat{\mathbf{u}}^\top \in \mathrm{SO}(D)$。一般情形由双 Householder 反射给出：

$$\begin{aligned}
\lambda &= \frac{\|\mathbf{z}_q\|_2}{\|\mathbf{z}_e\|_2}, \qquad \mathbf{R} = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top, \\
\mathbf{z}_q^{\mathrm{rot}} &= \operatorname{sg}\!\left[\lambda \mathbf{R}\right]\mathbf{z}_e, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{z}_e} = \left(\lambda \mathbf{R}\right)^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}_q} = \lambda \mathbf{R}^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}_q}
\end{aligned} \tag{3-9}$$

**零跳步证明**：记 $c = \hat{\mathbf{z}}_e^\top \hat{\mathbf{z}}_q$，有 $\|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2^2 = 2(1 + c)$，故 $\hat{\mathbf{r}}^\top \hat{\mathbf{z}}_e = \hat{\mathbf{r}}^\top \hat{\mathbf{z}}_q = \sqrt{(1 + c)/2}$。逐项展开 $\mathbf{R}\hat{\mathbf{z}}_e$ 与 $\mathbf{R}^\top \mathbf{R}$：

$$\begin{aligned}
\mathbf{R}\hat{\mathbf{z}}_e &= \hat{\mathbf{z}}_e - 2\left(\hat{\mathbf{r}}^\top \hat{\mathbf{z}}_e\right)\hat{\mathbf{r}} + 2\hat{\mathbf{z}}_q\left(\hat{\mathbf{z}}_e^\top \hat{\mathbf{z}}_e\right) = \hat{\mathbf{z}}_e - (\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q) + 2\hat{\mathbf{z}}_q = \hat{\mathbf{z}}_q, \\
\mathbf{R}^\top \mathbf{R} &= \left(\mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top\right)\left(\mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top\right) \\
&= \mathbf{I} + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top - 4(\hat{\mathbf{r}}^\top\hat{\mathbf{z}}_q)\hat{\mathbf{r}}\hat{\mathbf{z}}_e^\top - 4(\hat{\mathbf{z}}_q^\top\hat{\mathbf{r}})\hat{\mathbf{z}}_e\hat{\mathbf{r}}^\top + 4\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top \\
&= \mathbf{I} + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top - 2(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{z}}_e(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)^\top + 4\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top = \mathbf{I}
\end{aligned} \tag{3-10}$$

当 $\mathbf{z}_e = \mathbf{z}_q$ 时 $\lambda = 1, \mathbf{R} = \mathbf{I}$，平滑退回标准 STE。`E03-06` 在上述 `[2.0, 0, 0]` 与 `[0, 1.5, 0]` 算例上测得正交与前向误差均为 **$4.44 \times 10^{-16}$**，反传梯度精确等于 **`[0.0, -0.75, 0.0]`**。

> **直观理解式 (3-9)：“潜望镜双镜反射”几何与 $2\times 2$ 手算核对（配合图 98 底栏卡 2）**
>
> 为什么式 (3-9) 要写成 $\mathbf{R} = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top$，而不是动用 $O(D^3)$ 的矩阵指数或 Givens/SVD？因为在任意 $D$ 维空间里，**两次镜面反射等于一次平面旋转**，全程只需要 $O(D)$ 向量内积：
> 1. **第一面镜子（角平分超平面 $\mathbf{H}_1 = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top$）**：把 $\hat{\mathbf{z}}_e$ 反射到 $-\hat{\mathbf{z}}_q$（同时保留垂直于 $\operatorname{span}(\hat{\mathbf{z}}_e, \hat{\mathbf{z}}_q)$ 的所有分量不变）；
> 2. **第二面镜子（垂直于 $\hat{\mathbf{z}}_q$ 的超平面 $\mathbf{H}_2 = \mathbf{I} - 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_q^\top$）**：再把 $-\hat{\mathbf{z}}_q$ 翻正为 $+\hat{\mathbf{z}}_q$。把两面镜子相乘：$\mathbf{H}_2\mathbf{H}_1 = (\mathbf{I}-2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_q^\top)(\mathbf{I}-2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top) = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top - 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)^\top = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top$，正好得到式 (3-9)！
> 3. **$2\times 2$ 手算（$\theta = 90^\circ, \lambda = 0.75$）**：取 $\mathbf{z}_e = [2.0, 0]^\top$（$\hat{\mathbf{z}}_e = [1, 0]^\top$）、$\mathbf{z}_q = [0, 1.5]^\top$（$\hat{\mathbf{z}}_q = [0, 1]^\top$），角平分向量 $\hat{\mathbf{r}} = [1/\sqrt{2}, 1/\sqrt{2}]^\top$（$45^\circ$）。于是 $\mathbf{H}_1 = \begin{bmatrix}0 & -1\\-1 & 0\end{bmatrix}$（将 $[1,0]^\top$ 映至 $[0,-1]^\top$），$\mathbf{H}_2 = \begin{bmatrix}1 & 0\\0 & -1\end{bmatrix}$（再翻至 $[0,1]^\top$），乘积 $\mathbf{R} = \mathbf{H}_2\mathbf{H}_1 = \begin{bmatrix}0 & -1\\1 & 0\end{bmatrix}$ 恰好是逆时针 $+90^\circ$ 旋转。面对向东下游梯度 $\mathbf{g}_q = [1.0, 0]^\top$，朴素 STE 传回 $[1.0, 0]^\top$（仅沿径向缩短 $\|\mathbf{z}_e\|_2$、完全不转角），而旋转技巧传回 $\lambda\mathbf{R}^\top\mathbf{g}_q = 0.75[0, -1]^\top = [0, -0.75]^\top$（**切向顺时针力矩**，沿保持模长比的方向转动 $\mathbf{z}_e$）。

**表 3-0：离散向量量化四大工程流派机制与选型决策表**

| 量化流派 | 码本参数与反向梯度通道 | 大词表利用率（$V \ge 4096$） | 典型适用场景 | 核心失效边界 |
|---|---|---|---|---|
| **VQ + EMA + 死码重启** | 显式可训练矩阵 + STE 恒等直通（仅平移缩放，零角度旋转） | 中（依赖死码阈值重启与球面 $\ell_2$ 归一化维持） | 中小码本多级 RVQ（EnCodec / DAC，$V \le 1024$） | 无重启时高维大码本数千步内易坍缩至 $<25\%$ |
| **SimVQ（冻结基底 + 线性层）** | 冻结随机码本 $\mathbf{C}_0$ + 可训练投影 $\mathbf{W}$（梯度一次性联动全部码字） | 高（天然接近 $100\%$，消除孤立死码） | 超大单本语音词表（$V = 8192 \sim 65536$）端到端训练 | $\mathbf{W}$ 秩退化时有效表达维下降，需配合正交/谱正则 |
| **FSQ / BSQ（无码本标量/球面格点）** | 零码本参数，逐维有界舍入或单位超球面二值投影 + STE | 极高（规则超立方/超球格点对称铺满） | 超低显存开销、免码本坍缩的大规模自回归声学 token | 单层自由度受格点几何刚性约束，极低码率下失真略高于学习型码本 |
| **旋转技巧（Rotation Trick）** | 双 Householder 平面旋转 + 模长缩放 $\lambda\mathbf{R}^\top\mathbf{g}_q$（注入切向力矩） | 高（保留编码器–码字夹角曲率信息） | 高保真单层/少层波形与潜空间重建量化器微调 | 当 $\|\mathbf{z}_e\|_2 \to 0$ 或对径点 $\hat{\mathbf{z}}_e \approx -\hat{\mathbf{z}}_q$ 时需数值保护分支 |

> **本节失效边界**：多判别器训练若缺乏梯度平衡器且对抗权重过高，易诱发高频嘶声；大词表（$V \ge 4096$）上使用无 EMA 重启、无 SimVQ 且无球面归一化的朴素 VQ，码本利用率常在数千步内跌破 $25\%$。

---

<a name="sec-3-2"></a>

## 3.2 声学编解码器谱系：RVQ、量化器 Dropout 与无查表标量量化

打通梯度回传后，紧接着遇到**单码本容量瓶颈**——想把 512 维连续语音向量只靠一次查表就无损压成整数，词表得大到天文数字（$10^9$ 级），既装不下也训不动。声学编解码器用两条互补思路破局：一是**多级残差接力（RVQ）**，二是干脆抛弃查找表改用**隐式整数格点（FSQ / LFQ / BSQ）**。

<a name="sec-3-2-1"></a>

### 3.2.1 离散码率算术、张量轴序桥接与多级 RVQ 衰减

设编解码器采样率为 $f_s$、累积步长为 $S$，则帧率 $f_r = f_s / S$。若每帧输出 $Q$ 层码本、各层词表大小为 $V_q$，其十进制比特率 $R$（单位 `bps`，$1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$）为：

$$f_r = \frac{f_s}{S}, \qquad R = f_r \sum_{q=1}^{Q} \log_2(V_q)\ \mathrm{bps} \tag{3-11}$$

式 (3-11) 中的三枚旋钮 $(f_r, Q, V_q)$ 代价迥异：将词表 $V_q$ 翻倍仅多出 $+1\ \mathrm{bit}$/帧（对数增长），却会让语言模型输出 Softmax 词表翻倍；而把深度 $Q$ 或帧率 $f_r$ 翻倍，码率与下游 token 序列预算都会按线性同步翻倍。

**张量轴序工程提示**：语言模型训练脚本惯用时间优先布局 `(B, T, Q)`，而 EnCodec、DAC 与 Mimi 的官方编码接口常返回码本优先布局 `(B, Q, T)`。本章 `vq_rvq_fsq.py` 提供 `swap_time_codebook_axes` 显式转置，防止把码本轴误当成时间轴送入注意力层。

**先用手算 3 级 2D RVQ 秒懂“十进制逐位逼近”**。假设连续向量 $\mathbf{z}_e = [3.7, -2.4]$，我们不用一张超大码本，而是用 $3$ 张极小的接力码本从粗到细逼近：

- **第 1 级（粗骨架）**：查码本 1 选最近点 $\mathbf{q}_1 = [3.0, -2.0]$，算出未表达干净的**残差** $\mathbf{r}_1 = \mathbf{z}_e - \mathbf{q}_1 = [0.7, -0.4]$。
- **第 2 级（中细节）**：拿着残差 $\mathbf{r}_1$ 查码本 2 选 $\mathbf{q}_2 = [0.5, -0.5]$，新残差 $\mathbf{r}_2 = \mathbf{r}_1 - \mathbf{q}_2 = [0.2, 0.1]$。
- **第 3 级（细尾数）**：拿着 $\mathbf{r}_2$ 查码本 3 选 $\mathbf{q}_3 = [0.2, 0.1]$，残差归零！还原时把三项一加 $\mathbf{q}_1 + \mathbf{q}_2 + \mathbf{q}_3 = [3.7, -2.4]$，精确复原！

这就是**残差向量量化（RVQ）**的精髓：将 $Q$ 级独立小码本的表达力按指数级相乘，例如 $8$ 级 $V=1{,}024$ 码本仅存 $8{,}192$ 个向量，却能组合出 $2^{80}$ 种细粒度状态。再叠加训练期的**量化器随机丢弃（Quantizer Dropout）**——每条样本随机只读前 $Q_{\mathrm{drop}} \sim \mathcal{U}\{1, \dots, Q\}$ 级送进解码器，强迫系统把最关键的粗骨架放在第 1 级、零头细节留在末级：

$$\begin{aligned}
\mathbf{r}_0 &= \mathbf{z}_e, \qquad \mathbf{q}_q = \mathcal{Q}_q(\mathbf{r}_{q-1}), \qquad \mathbf{r}_q = \mathbf{r}_{q-1} - \mathbf{q}_q, \\
\hat{\mathbf{z}}_{1:Q_{\mathrm{drop}}} &= \sum_{q=1}^{Q_{\mathrm{drop}}}\mathbf{q}_q, \qquad \mathrm{SNR}_q = 10\log_{10}\frac{\mathbb{E}[\|\mathbf{z}_e\|_2^2]}{\mathbb{E}[\|\mathbf{r}_q\|_2^2]}
\end{aligned} \tag{3-12}$$

> **动手互动（[Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)）**：现在打开交互实验室 **Lab 1**，把 RVQ 码本深度滑块从 $Q=1$ 一路拖到 $Q=8$，观察残差能量条如何逐级衰减，并切换对比各档码率下的频谱细节恢复！

训练期 Quantizer Dropout 实质上优化嵌套前缀目标 $\frac{1}{Q}\sum_{q=1}^Q \mathcal{L}(\hat{\mathbf{z}}_{1:q}, \mathbf{z}_e)$，迫使任意前缀截断都能独立解码。若每级残差按几何因子 $\rho$ 衰减，即 $\mathbb{E}[\|\mathbf{r}_q\|_2^2] \approx \rho^q \mathbb{E}[\|\mathbf{z}_e\|_2^2]$，代入式 (3-12) 便呈线性分贝增长 $\mathrm{SNR}_q \approx -10 q \log_{10}\rho$。

按高码率香农–格肖（Shannon–Gersho）缩放 $\rho \propto 2^{-2(\log_2 V)/D}$，各向同性 $D=8, K=8$（$3\ \mathrm{bit}$）理论斜率为 $6.02 \times 3/8 \approx \mathbf{2.26\ \mathrm{dB}}$/级，与 `E03-08` 实测 **`[2.256, 4.482, 8.975, 18.116]` dB**（且前 4 级截断严格等价）高度吻合。

![图14 RVQ 残差能量随码本深度的几何衰减与累积信噪比边际收益递减](../figures/fig14_ch03_rvq_residual_decay.png)

**三步读懂图 14**（$25\ \mathrm{Hz}, K=8$、每级 $75\ \mathrm{bps}$ 的四元音对数梅尔潜特征）：

1. **先看左图 (a) 对数百分比纵轴**：剩余残差能量比 $\|\mathbf{r}_q\|_2^2 / \|\mathbf{z}\|_2^2$ 沿着灰色衰减包络（每级因子 $\rho = 0.63$）一路从约 $30\%$ 跌至 $1.2\%$，印证了残差呈几何级数迅速收敛。
2. **再看右图 (b) 的双色纵轴**：左蓝轴看**累积重建 SNR** 折线（白底胶囊数值从 `5.4` 稳步升至 `19.4 dB`）；右青轴看**单级边际增益 $\Delta\mathrm{SNR}_q$** 绿柱。第 $1$、$2$ 级分别贡献 $+5.4\ \mathrm{dB}$ 与 $+4.4\ \mathrm{dB}$（前 $2$ 级就拿下总收益的 **$51\%$**！），第 $4\sim 8$ 级边际收益收敛至约 $+1.4\ \mathrm{dB}$/级。
3. **理解图 14 与 `E03-08` 形状差异**：真实语音相邻帧高度相关，其前几维主成分（PCA）特征值陡降，因此第 1～2 级就能吞掉 $51\%$ 的总收益；而 `E03-08` 采用各向同性白高斯向量，各维方差均等，每级增益逼近前述 $2.26\ \mathrm{dB}$ 的理论常数。

<a name="sec-3-2-2"></a>

### 3.2.2 声学编解码器演进：SoundStream、EnCodec、DAC 与组/多尺度拓扑

沿着**“因果基础版 $\to$ 球面防坍缩版 $\to$ 单码本瘦身版 $\to$ 无查表版”**的瓶颈演进线，即可一眼看穿声学编解码器家族：

- **第 1 代锚点：SoundStream（`2107.03312`）与 EnCodec（`2210.13438`）**。确立了 **SEANet + RVQ + Quantizer Dropout + 多判别器 GAN** 的工业模板。所谓 **SEANet**，就是由“因果下采样步幅卷积 + 空洞残差块 + 镜像因果转置卷积解码器”组成的对称卷积骨架。EnCodec 24 kHz 单声道为严格因果模型，下采样步长 $(2,4,5,8)$ 对应总步长 $S = 320$（$75\ \mathrm{Hz}$、$13.33\ \mathrm{ms}$/帧），配 2 层 LSTM 与 $V=1{,}024$ 码本，$Q \in \{2,\dots,32\}$ 覆盖 $1.5\sim 24\ \mathrm{kbps}$（其 **48 kHz 立体声版为非因果模型**）。但 EnCodec 面临高码率（$6\ \mathrm{kbps}$）才保真、深层易坍缩的瓶颈。
- **第 2 代高保真标杆：Descript Audio Codec（DAC，`2306.06546`）**。44.1 kHz 通用音频版步长 $(2,4,8,8) = 512$，对应 $86.13\ \mathrm{Hz}$、$Q=9, V=1024$（约 $7.75\sim 8.0\ \mathrm{kbps}$），靠三招把码本利用率拉近 $100\%$：BigVGAN Snake 激活（§3.5.1）、升级判别器，以及源于 **ViT-VQGAN**（`2110.04627`）的**低维因子化 $\ell_2$ 归一化码本**。

**推导 DAC 球面恒等式与尺度不变性（`E03-07`）**：先用 $\mathbf{W}_{\mathrm{in}} \in \mathbb{R}^{D \times d_c}$ 把特征压至低维（如 $d_c=8$），再将投影向量 $\mathbf{u}_t = \mathbf{z}_{e,t}\mathbf{W}_{\mathrm{in}}$ 与码字 $\mathbf{e}_k$ 归一化到单位超球面 $\mathbb{S}^{d_c-1}$：

$$\hat{\mathbf{u}}_t = \frac{\mathbf{u}_t}{\|\mathbf{u}_t\|_2}, \qquad \hat{\mathbf{e}}_k = \frac{\mathbf{e}_k}{\|\mathbf{e}_k\|_2}, \qquad \|\hat{\mathbf{u}}_t - \hat{\mathbf{e}}_k\|_2^2 = \|\hat{\mathbf{u}}_t\|_2^2 + \|\hat{\mathbf{e}}_k\|_2^2 - 2\langle \hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \rangle = 2 - 2\langle \hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \rangle \tag{3-13}$$

于是欧氏最近邻等价于最大余弦相似度，输入放大 $5\times$ 索引完全不变（`E03-07` 实测恒等误差 $8.88 \times 10^{-16}$）。但 DAC 接入语言模型时暴露出明显局限：**9 层高帧率码本序列负担过重，而强行截断至 $1\ \mathrm{kbps}$ 时 `PESQ-WB` 会从 `2.59` 暴跌至 `1.25`**。

围绕降低深度或拓展频宽，衍生出四类声学拓扑扩展（其中 HiFi-Codec 组残差量化把通道分成 $G$ 组并行浅层 RVQ 压至 4 层）：

$$\mathbf{z}_e = \left[\mathbf{z}_e^{(1)},\, \dots,\, \mathbf{z}_e^{(G)}\right], \qquad \hat{\mathbf{z}}_e^{(g)} = \sum_{q=1}^{Q'} \mathcal{Q}_{g,q}\!\left(\mathbf{r}_{q-1}^{(g)}\right), \qquad \hat{\mathbf{z}}_e = \left[\hat{\mathbf{z}}_e^{(1)},\, \dots,\, \hat{\mathbf{z}}_e^{(G)}\right] \tag{3-14}$$

| 声学扩展架构 | 核心拓扑亮点 | 帧率 / 频宽 / 码率 |
|---|---|---|
| **HiFi-Codec（`2305.02765`）** | 通道分组并行浅层 GRVQ（式 3-14） | 50 Hz / 16 kHz / $2.0\ \mathrm{kbps}$ |
| **APCodec / APCodec+（`2402.10533`）** | ConvNeXt v2 并行编解码幅度与相位谱 + iSTFT | 150 Hz / 48 kHz / $4.5\sim 6.0\ \mathrm{kbps}$ |
| **SNAC（`2410.14411`）** | 多尺度递进时间分辨率 RVQ（12/23/47 Hz） | 混合帧率 / 24 kHz / $0.98\ \mathrm{kbps}$ |
| **FlowDec / Oobleck VAE** | 少步 CFM 后置滤波（48k 离散）/ 立体声连续 VAE | 48 kHz 离散 / 44.1 kHz 连续（见第 8、17 章） |

<a name="sec-3-2-3"></a>

### 3.2.3 单码本浪潮：WavTokenizer、BigCodec 与 Single-Codec

为避免多码本展平或延迟模式改写大语言模型（第 6 章），三条路线验证了把深度压成**单层码本（$Q=1$）**在亚千比特上的可行性：

1. **WavTokenizer（`2408.16532`）**：单码本（$Q=1, V=4{,}096$）搭配 Vocos 风格 iSTFT 注意力解码器，在 24 kHz 上以 $40\ \mathrm{Hz}$（$0.48\ \mathrm{kbps}$）或 $75\ \mathrm{Hz}$（$0.90\ \mathrm{kbps}$）于 LibriTTS 达到 `UTMOS` $4.02 / 4.26$。
2. **BigCodec（`2409.05377`）**。模型有 $159\ \mathrm{M}$ 参数，编码器含两层单向 LSTM。单码本配置为 $Q=1,V=8{,}192,80\ \mathrm{Hz}$，理论码率 $1.04\ \mathrm{kbps}$。LibriSpeech test-clean 的 2620 句上，`PESQ-WB` 为 **$2.68$**。从中随机抽取 10 句做 `MUSHRA` 听测，29 名有效听者给 BigCodec 和 $6\ \mathrm{kbps}$ EnCodec 的均分及 $95\%$ 置信区间分别为 **$92.33\pm1.29$** 和 $70.11\pm2.32$。
3. **Single-Codec（`2406.07422`）**：用全局说话人编码器剥离音色，24 kHz 步长 $1{,}024$ 对应 $23.4375\ \mathrm{Hz}$、$V=8{,}192$（$13\ \mathrm{bit}$），精确码率低至 **$304.6875\ \mathrm{bps}$**（`E03-11`）。

<a name="sec-3-2-4"></a>

### 3.2.4 无查表隐式标量量化（FSQ、LFQ、BSQ）与 NeuCodec

EMA 重启和 SimVQ 都保留显式查找表。另一种办法是把每维标量压入有界区间，再舍入到固定格点。这样不再需要学习码本向量，但编码器仍可能把输入集中到少数格点上。

#### 1. 有限标量量化（FSQ，`arXiv:2309.15505`）与两个必会微手算

**先对照奇偶级量化边界**。奇数级 $L_j=3$（$h_j=1.0$）时，对 $u_j\in(-1,1)$ 直接 `round(u_j)` 在阈值 $\pm 0.5$ 处就可得到完整三档 `{-1, 0, 1}`，与先平移再 `round(u_j+1)-1` 完全一致。而偶数级 $L_j=4$（$h_j=1.5$）时，对 $u_j\in(-1.5,1.5)$ 直接 `round(u_j)` 因开区间端点不可达仅得 `-1, 0, 1`（丢失 $1$ 档）；必须先平移再取 `round(u_j + 1.5)`，才能得到 `0, 1, 2, 3` 并映射到等距格点 `-1, -1/3, 1/3, 1`。

注意区分均匀分布与高斯输入。平移后的 $u_j+1.5 \in (0,3)$ 分界点为 $0.5, 1.5, 2.5$（区间宽 $0.5, 1, 1, 0.5$），均匀输入下两端各占 $1/6$、中间各占 $1/3$。实际潜变量若服从 $z_j \sim \mathcal{N}(0,1)$，经 $\tanh$ 压缩后外边界 $u_j=\pm 1$ 对应 $z_j=\pm\operatorname{arctanh}(2/3)\approx\pm 0.805$，四档占有率变为更均衡的约 $21\%/29\%/29\%/21\%$。

此外，式 (3-15) 中 STE 对输入的导数为 $\partial(u_j/h_j)/\partial z_j = \operatorname{sech}^2(z_j)$，大 $|z_j|$ 处自然衰减至零，充当**隐式承诺正则**，这正是 FSQ 无需 $\mathcal{L}_{\mathrm{cb}}$ 与 $\mathcal{L}_{\mathrm{cmt}}$ 的数学根源。

**再手算一个 3D 混合进制往返编码**。设三维刻度为 $L=[3,4,3]$，词表规模 $V=3\times4\times3=36$。某帧落在整数格点 $\mathbf{d}=(2,1,2)$。

- **编码为单一整数 ID**：高位乘后续各维乘积，$I = 2 \times (4 \times 3) + 1 \times 3 + 2 = 24 + 3 + 2 = \mathbf{29}$。
- **从 ID 无损解回坐标**：$29 \bmod 3 = 2$（商 $9$），$9 \bmod 4 = 1$（商 $2$），$2 \bmod 3 = 2$ $\Rightarrow$ 精确还回 `(2, 1, 2)`！

把上述奇偶统一平移、STE 传梯与混合进制双射写成通用式：

$$\begin{aligned}
u_j &= h_j \tanh(z_j) \in (-h_j,\, +h_j), \qquad
d_j = \operatorname{clip}\!\left(\operatorname{round}(u_j + h_j),\; 0,\; L_j - 1\right), \\
\hat{z}_j &= \frac{d_j - h_j}{h_j} \in [-1, +1], \qquad
\hat{z}_j^{\mathrm{STE}} = \frac{u_j}{h_j} + \operatorname{sg}\!\left[\hat{z}_j - \frac{u_j}{h_j}\right], \\
I &= \sum_{j=1}^{d_{\mathrm{fsq}}} d_j \prod_{r = j+1}^{d_{\mathrm{fsq}}} L_r, \qquad V_{\mathrm{FSQ}} = \prod_{j=1}^{d_{\mathrm{fsq}}} L_j
\end{aligned} \tag{3-15}$$

`E03-09` 实测混合进制往返误差为精确 **$0.0$**。代表系统包括 **LFSC**（`2409.12117`，$21.5\ \mathrm{Hz}$）与 **Stable Codec**（`2411.19842`，$25\ \mathrm{Hz}, [6]^6$）。

商用洁净数据代表是 **NeuCodec**（`arXiv:2509.09550`，Apache-2.0）：输入 $16\ \mathrm{kHz}$、输出 $24\ \mathrm{kHz}$ 波形，运行于 $50\ \mathrm{Hz}$，8 维 `[4]*8` 对应 $V = 4^8 = \mathbf{65{,}536}$（$16\ \mathrm{bit}$/帧），码率 **$800.0\ \mathrm{bps}$**。

相对 $16\ \mathrm{kHz}$ 16-bit PCM（$16{,}000 \times 16 = 256{,}000\ \mathrm{bps}$），其压缩比为 $256{,}000 / 800 = \mathbf{320\times}$（`E03-09`），42M 蒸馏版编码 RTF 为 $0.003$。

需同时留意 FSQ 的两类边界与跨仓细节：过度拉大 $\prod L_j$ 会让语言模型 Softmax 词表膨胀；若编码器收缩使 $u_j = h_j\tanh(z_j)$ 落入任意单一宽为 $1$ 的取整单元，例如奇数 $L_j$ 中心格点对应的 $(-0.5, 0.5)$，各帧仍会坍缩至同一码字。此外，式 (3-15) 按大端序基书写，而 `neuphonic/neucodec` 底层 `vector-quantize-pytorch` 采用偶数级预平移与**小端序基** $\sum_{j=1}^8 d_j 4^{j-1}$，复现官方离散 ID 时须对齐端序。

#### 2. 无查表量化（LFQ，`arXiv:2310.05737`）与双项熵博弈

当每维取 $L_j = 2$ 时退化为二值 **LFQ**：$\hat{\mathbf{z}} = \operatorname{sign}(\mathbf{z}) \in \{-1, +1\}^d$（$V = 2^d$），软概率 $P(b_j=1\mid z_j) = \sigma(2z_j / T_{\mathrm{temp}})$。LFQ 用两项反向博弈的熵正则保持码本健康：第一项压低单帧不确定度（逼每帧**果断站队**），第二项拉高整批边际熵（逼全批**雨露均沾**、别全挤去同一格）：

$$\mathcal{L}_{\mathrm{ent}} = \underbrace{\mathbb{E}_{\mathbf{z}}\!\left[H\!\left(q(c \mid \mathbf{z})\right)\right]}_{\text{sample certainty}} - \gamma\, \underbrace{H\!\left(\mathbb{E}_{\mathbf{z}}\!\left[q(c \mid \mathbf{z})\right]\right)}_{\text{batch diversity}} \tag{3-16}$$

#### 3. 二值球面量化（BSQ，`arXiv:2406.07548`）与单位圆最坏角直觉

LFQ 连续输入模长无界可能令量化误差失控。**BSQ** 先把特征拉到单位球面 $\mathbf{u} = \mathbf{z}/\|\mathbf{z}\|_2$，再取符号缩放至内接超立方顶点 $\hat{\mathbf{u}} = \frac{1}{\sqrt{d}}\operatorname{sign}(\mathbf{u})$。 零向量没有方向。教学代码默认拒绝范数小于 $10^{-8}$ 的输入。若直接用这个阈值代替分母，投影结果可能不再是单位向量，下面的误差界就不适用。单个坐标恰为零时，本例取正号。

用二维单位圆看最坏情形：当 $\mathbf{u} = (1, 0)$ 落在正东坐标轴上，距最近四角顶点 $(\pm\frac{1}{\sqrt{2}}, \pm\frac{1}{\sqrt{2}})$ 夹角恰为 $45^\circ$，此时 $\|\mathbf{u}\|_1 = 1$ 取最小。由范数不等式 $\|\mathbf{u}\|_1 \ge \|\mathbf{u}\|_2 = 1$ 推出可取等的误差上界：

$$\hat{\mathbf{u}} = \frac{1}{\sqrt{d}}\operatorname{sign}\!\left(\frac{\mathbf{z}}{\|\mathbf{z}\|_2}\right), \qquad \|\mathbf{u} - \hat{\mathbf{u}}\|_2^2 = 2 - 2\langle \mathbf{u}, \hat{\mathbf{u}} \rangle = 2 - \frac{2}{\sqrt{d}}\|\mathbf{u}\|_1 \le 2\left(1 - \frac{1}{\sqrt{d}}\right) \tag{3-17}$$

$d = 1$ 时上界归零；$d = 13$（FocalCodec，$V = 8{,}192$）时理论上界为 **$1.445300$**，`E03-09` 实测最大平方误差仅 **$0.665195$**。因工作在单位球面，BSQ 与 WavLM 余弦蒸馏天然契合。

先通过图 91 从几何空间直观看清多级残差向量量化（RVQ）与隐式标量整数格点（FSQ）的哲学分野，再看三代防坍缩机制的定量演化对比：

![图91 离散音频量化的两种几何哲学：多级 RVQ 残差逼近与 FSQ 隐式整数格点](../figures/fig91_concept_rvq_fsq_geometry.png)

图 91 左栏的 **RVQ** 逐级减去选中的码字，允许学习到的码字向高密度区域集中。右栏的 **FSQ** 用有界激活和取整构造固定网格，省去码表训练。格点总数给出可选的码字数。实际使用多少个，还取决于输入分布和样本量。若所有输入都落在同一格，64 个格点中只用到 1 个，利用率仅为 $1/64$。

![图15 活跃码本利用率与归一化信息熵在朴素 VQ、EMA 死码重启与 FSQ 下的演化对比](../figures/fig15_ch03_codebook_collapse_vs_fsq.png)

**三步读懂图 15**（$V = 64$、60 步漂移训练；欢迎在 **[Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)** 中亲手调节对比）：

1. **左图 (a) 问有多少码字被用过。** 在本次模拟的最后一批中，朴素 VQ 命中 40 个码字（`62.5%`），EMA 加死码重启命中 59 个（`92.2%`），FSQ 的 $4\times4\times4$ 网格命中全部 64 个（`100%`）。换一批输入，结果可以改变。
2. **右图 (b) 问码字使用是否均匀。** 归一化熵 $H/\ln V$ 越接近 1，频数越均匀。末批朴素 VQ、EMA 重启与 FSQ 依次约为 `82.04%`、`93.23%` 和 `93.08%`。FSQ 虽然覆盖所有格点，频数仍有差异。
3. **核对实验尺度差异**：图 15 是 $V=64$、60 步的完整演化曲线；章末练习 `E03-04` 则在 $V=32$、4 步极端偏移场景下复现了从 `12.5%` 迅速恢复到 `100%` 的重启机制。

<a name="sec-3-2-5"></a>

### 3.2.5 听觉对照（Group A）：RVQ 级数递增 vs. FSQ 格点密度

**`[合成机理听觉示意]`**：本组 $6$ 段 $16\ \mathrm{kHz}$、$2.56\ \mathrm{s}$ 确定性音频由 [`generate_ch03_audio.py`](../codes/chapters/ch03/examples/generate_ch03_audio.py) 生成（共享唯一导出增益 `0.585951`，完整元数据见 [MANIFEST.json](../codes/chapters/ch03/audio/MANIFEST.json)；试听前请调低音量）。采用确定性四元音共振峰合成是为了剥离神经训练混淆变量，单独隔离纯 RVQ 残差深度与 FSQ 格点量化误差。基准信号包含 `0.00–2.56 s` 连续四元音 `/a/→/i/→/u/→/e/` 滑音，以及位于 **`t = 1.25 s`** 附近的高频清擦音爆发。

> **真实人声对照（公有领域）**：合成共振峰在演示量化台阶时过于“干净”，因此仓库另附 9 条 2.4 秒真人语音切片（LibriVox 公有领域录音，16 kHz 单声道，合计约 0.66 MiB），用于对比**真实人声的共振峰抖动、气声与浊音起始**。文件与逐条出处（来源文件、偏移、SHA-256）见 [`assets/audio/real_voice/MANIFEST.json`](../assets/audio/real_voice/MANIFEST.json)，许可边界见 [`THIRD_PARTY.md`](../codes/chapters/ch00/THIRD_PARTY.md)。

| 试听文件（2.56 s, 共享增益 `0.585951`） | RMS / Peak（dBFS） | MR-STFT 损失 | 重点聆听坐标 | 听感特征与物理机制 |
|---|---:|---:|---|---|
| [`ch03_ref_clean.wav`](../codes/chapters/ch03/audio/ch03_ref_clean.wav) | $-18.29$ / $-6.58$ | $0.0000$ | `t = 1.25 s` | 洁净四元音共振峰滑移与清擦音高频基准 |
| [`ch03_rvq_q1_50bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q1_50bps.wav) | $-22.19$ / $-8.98$ | $1.0253$ | 全段滑音 | 25 Hz RVQ $Q=1$（50 bps）：粗轮廓伴块状台阶与发闷 |
| [`ch03_rvq_q2_100bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q2_100bps.wav) | $-21.56$ / $-6.58$ | $0.9138$ | `0.5–1.5 s` | 25 Hz RVQ $Q=2$（100 bps）：共振峰轨迹立显，损失降 $10.9\%$ |
| [`ch03_rvq_q4_200bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q4_200bps.wav) | $-20.47$ / $-6.26$ | $0.8268$ | `t = 1.25 s` | 25 Hz RVQ $Q=4$（200 bps）：高频擦音亮度回升，阶梯收敛 |
| [`ch03_fsq_3level.wav`](../codes/chapters/ch03/audio/ch03_fsq_3level.wav) | $-18.12$ / $-1.41$ | $1.0672$ | 元音过渡处 | 25 Hz FSQ $[3]^6$（$V=729$）：3 档粗格点在滑音处产生跃变台阶 |
| [`ch03_fsq_8level.wav`](../codes/chapters/ch03/audio/ch03_fsq_8level.wav) | $-20.34$ / $-4.85$ | $0.7873$ | 全段对比 | 25 Hz FSQ $[8]^6$（$V=262{,}144$）：细格点平滑自然、本组损失最低 |

> **如何归因**。RVQ 的 50、100 和 200 bps 只计索引。生成器用这条语音拟合码本和 FSQ 投影，重建时借用参考相位。RVQ 三档相位扰动上限分别为 0.65、0.35、0.12 rad，FSQ 两档为 0.42、0.06 rad。听到的改善同时包含量化与相位变化。

**真实人声编码基准对照（LibriVox，Public Domain Mark 1.0；戴耳机试听前请先调低音量）**：以下两段未经过神经编解码器压缩的原始真实人声切片，用于对照上方平滑合成元音滑音；其自然清擦音爆破、换气声与基频微颤（pitch micro-tremor）通常需要更高 RVQ 层数（$Q \ge 4$）或神经声码器相位重建才能保真：

| 真实人声基准切片 | 时长 / 采样率 | 来源与许可 | 关键听觉线索（对比合成滑音） |
|---|---|---|---|
| [`rv_001_20.wav`](../assets/audio/real_voice/rv_001_20.wav) | 2.40 s / 16 kHz 单声道 | LibriVox *Sestinas* `001` @ 20 s（Public Domain Mark 1.0） | 自然换气与清擦音瞬态起点，检验高频包络与相位脆性 |
| [`rv_001_50.wav`](../assets/audio/real_voice/rv_001_50.wav) | 2.40 s / 16 kHz 单声道 | LibriVox *Sestinas* `001` @ 50 s（Public Domain Mark 1.0） | 连续语流基频微颤与共振峰抖动，对照低码率台阶感 |

---

<a name="sec-3-3"></a>

## 3.3 语义-声学解耦与统一语音 Tokenizer：Mimi、Qwen-TTS-12Hz、S3Tokenizer 与 X-Codec 2.0

纯声学编解码器直接接入大语言模型时常引发高词错误率与吞字（*Codec Does Matter*，`arXiv:2408.17175`）：同一个词因混响或音色微变就会产生完全不同的声学码元，稀释语言模型的语义建模容量。**AudioLM**（`2209.03143`）与 **SoundStorm**（`2305.09636`）最早确立“语义 token + 声学 token”分级范式，随后语音 Tokenizer 围绕**如何兼顾高层语义对齐与底层声学保真**演化出四大支柱架构。

<a name="sec-3-3-1"></a>

### 3.3.1 串联蒸馏冲突与 Mimi 因果 Split-RVQ 深度剖析

**SpeechTokenizer**（`2308.16692`，$50\ \mathrm{Hz}$ 8 层 RVQ，$4.0\ \mathrm{kbps}$）率先把冻结 HuBERT 特征蒸馏进第 0 层 `CB0`；**FACodec**（`2403.03100`）用因子化 VQ 与梯度反转拆解内容、韵律、音色与声学细节。串联 RVQ 将首级残差 $\mathbf{r}_1 = \mathbf{z}_s - \mathbf{q}_0$ 交给后级 `CB1..7`。若首级 `CB0` 侧重音素信息，剩余层还要重构声学细节。Kyutai 在 Moshi 报告表 3 中观察到**音素辨别能力与重构音质之间的权衡**，分别用 ABX 错误率和 MUSHRA 听测分数衡量。

**Mimi**（Kyutai，`arXiv:2410.00037`）用三项协同设计破局，确立了 $12.5\ \mathrm{Hz}$ 因果流式语音编解码标杆：

#### 1. 严格因果步长链与感受野逐层递推（`E03-10`）

输入 $24\ \mathrm{kHz}$ 单声道波形，Mimi 编码器全程零前瞻（`kyutai-labs/moshi` `loaders.py`）：进入注意力前的 10 层因果 SEANet 由首层 `(7,1,1)`、四组 `残差(3,1,1) + 下采样(2s,s,1)`（步幅 $4, 5, 6, 8$）与尾层 `(3,1,1)` 降至 $25\ \mathrm{Hz}$（$S_{\mathrm{SEANet}} = 960$，通道 $512$）。

随后接 8 层因果 Transformer（`250` 帧滑窗 $= 10.0\ \mathrm{s}$），再经步长 $2$ 的因果卷积 `(4,2,1)` 降至 **$12.5\ \mathrm{Hz}$**（$S_{\mathrm{Mimi}} = 1{,}920$，$80\ \mathrm{ms}$/帧）。进入注意力前的纯卷积感受野逐级递推为：

- 按卷积感受野递推式 $R_l = R_{l-1} + (k_l - 1)S_{l-1}$ 逐层核算：首层 $R_0 = 7$（$S_0 = 1$）；第 1 组残差 `(3,1)` 加 $2\times 1$ 得 $9$、下采样 `(8,4)` 加 $7\times 1$ 得 $16$（$S=4$）；第 2 组残差 `(3,1)` 加 $2\times 4$ 得 $24$、下采样 `(10,5)` 加 $9\times 4$ 得 $60$（$S=20$）；后两组同法依次扩至 $320 \to 2{,}360$，尾层 `(3,1,1)` 加上 $2\cdot 960$ 得 $R_{\mathrm{SEANet}} = \mathbf{4{,}280}$ 采样点（$4{,}280 / 24{,}000 = \mathbf{178.33\ \mathrm{ms}}$）：

$$\begin{aligned}
S_{\mathrm{SEANet}} &= 4 \times 5 \times 6 \times 8 = 960\ (25\ \mathrm{Hz}), \qquad S_{\mathrm{Mimi}} = 960 \times 2 = \mathbf{1{,}920} \implies f_r = \mathbf{12.5\ \mathrm{Hz}}\ (80\ \mathrm{ms/\text{frame}}), \\
R_{\mathrm{SEANet}} &: 7 \to 16 \to 60 \to 320 \to 2{,}360 \to \mathbf{4{,}280\ \text{samples}}\ (\mathbf{178.33\ \mathrm{ms}},\ \text{pre-attention})
\end{aligned} \tag{3-18}$$

解码器呈严格镜像：步长 $2$ 因果转置卷积 $\to$ 8 层因果 Transformer $\to$ 逆序 $(8, 6, 5, 4)$ SEANet 上采样，逐帧无咔哒还原 $24\ \mathrm{kHz}$ 波形。

#### 2. Split-RVQ 并行解耦与 WavLM 第 6 层余弦蒸馏

Mimi 在瓶颈处把 $\mathbf{z}_t \in \mathbb{R}^{512}$ 并行拆成两路独立投影：一路进入**语义 1-VQ 分支（`CB0`）**，另一路让**声学 $(Q-1)$-RVQ 分支（`CB1..7`）直接量化原始 $\mathbf{z}_t$ 而非语义残差**，两路投影回 $\mathbb{R}^{512}$ 后线性相加（工程与图 99 惯用 0-based CB0/CB1..7，对应下式 1-based q=1 与 q=2..Q）：

$$\begin{aligned}
v_{t,1} &= \arg\min_{k \in \{1,\dots,2048\}} \left\|\mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{sem}} - \mathbf{e}_{1,k}\right\|_2^2, \qquad
\hat{\mathbf{z}}_t^{\mathrm{sem}} = \mathbf{e}_{1, v_{t,1}} \mathbf{W}_{\mathrm{out}}^{\mathrm{sem}}, \\
\mathbf{r}_t^{(1)} &= \mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}, \qquad
v_{t,q} = \arg\min_{k \in \{1,\dots,2048\}} \left\|\mathbf{r}_t^{(q-1)} - \mathbf{e}_{q,k}\right\|_2^2, \qquad
\mathbf{r}_t^{(q)} = \mathbf{r}_t^{(q-1)} - \mathbf{e}_{q, v_{t,q}}\quad (q = 2,\dots,Q), \\
\hat{\mathbf{z}}_t^{\mathrm{ac}} &= \left(\sum_{q=2}^{Q}\mathbf{e}_{q, v_{t,q}}\right)\mathbf{W}_{\mathrm{out}}^{\mathrm{ac}}, \qquad
\hat{\mathbf{z}}_t = \hat{\mathbf{z}}_t^{\mathrm{sem}} + \hat{\mathbf{z}}_t^{\mathrm{ac}} \in \mathbb{R}^{512}
\end{aligned} \tag{3-19}$$

![图99 串联 RVQ 残差梯度冲突与 Mimi 因果并行 Split-RVQ 语义-声学解耦架构对比](../figures/fig99_concept_split_rvq_mimi.png)

**三步读懂图 99**：

1. **先看上栏 (a) 的砖红残差警报**：在串联 SpeechTokenizer 中，`CB0` 被迫对齐 HuBERT 语义后，剩余残差 $\mathbf{r}_1 = \mathbf{z}_s - \mathbf{q}_0$ 的能量柱暴涨，串联在后面的 `CB1..7` 不得不耗费大量码字去弥补 `CB0` 扔掉的声学信息，造成语义与声学梯度打架。
2. **再看下栏 (b) 的并行分叉**：图中 ② 框简写了因果 SEANet `(4,5,6,8)` + 8 层因果 Transformer + 末端步长 2 因果卷积（总步幅 `1,920×`），输出连续潜态 $\mathbf{z}_s$ `(B, 512, 12.5T)` 并同时分流——上方 ③a 声学分支 `CB1..7` 产出 7 级码本 `ID: (B, 7, 12.5T)` 与声学重构 $\hat{\mathbf{z}}_{\mathrm{ac}}$，下方 ③b 语义分支 `CB0` 产出 1 级码本 `ID: (B, 1, 12.5T)` 与语义重构 $\hat{\mathbf{z}}_{\mathrm{sem}}$（仅在训练期接受冻结 `WavLM-L6` 余弦蒸馏 $\mathcal{L}_{\mathrm{distill}}$），最后经圆圈 `+` 号无冲突相加送入 ④ 镜像因果解码器。
3. **区分 `+` 号上下的两套张量形状**：上方黄框标注传输/存储侧的 8 码本**离散码流索引矩阵** `ID: (B, 8, 12.5T)`，对应 `12.5 Hz × (1+7) 码本 × 11 bit = 1.1 kbps`（单帧 `1,920` 采样点 = `80 ms`）；下方白框标注码本查表求和后送入解码器的**连续潜特征** $\hat{\mathbf{z}} = \hat{\mathbf{z}}_{\mathrm{sem}} + \hat{\mathbf{z}}_{\mathrm{ac}}$，其通道维保持 `512`，形状严格为 `(B, 512, 12.5T)`。

图 99 的示例取冻结 WavLM-Large 第 6 层的 $50\ \mathrm{Hz}$ 隐态。教师路径先做线性投影，再做核宽 $8$（$160\ \mathrm{ms}$）、步幅 $4$ 的非因果平均池化，将帧率精确对齐到 $50 / 4 = 12.5\ \mathrm{Hz}$ 得 $\bar{\mathbf{h}}_t^{(6)}$（推理时仅运行严格因果学生编码器）。下式经 $\mathbf{P}\in\mathbb{R}^{512\times1024}$ 计算余弦距离：

$$\mathcal{L}_{\mathrm{distill}} = \frac{1}{T}\sum_{t=1}^{T}\left(1 - \frac{\left\langle \hat{\mathbf{z}}_t^{\mathrm{sem}}\mathbf{P},\; \bar{\mathbf{h}}_t^{(6)}\right\rangle}{\left\|\hat{\mathbf{z}}_t^{\mathrm{sem}}\mathbf{P}\right\|_2\, \left\|\bar{\mathbf{h}}_t^{(6)}\right\|_2}\right) \tag{3-20}$$

从梯度路由可见解耦机制：式 (3-20) 仅依赖语义支路 $\hat{\mathbf{z}}_t^{\mathrm{sem}}$，故对全部声学层 $q \ge 2$ 满足 $\partial\mathcal{L}_{\mathrm{distill}}/\partial\mathbf{e}_{q,k} = \mathbf{0}$ 且 $\partial\mathcal{L}_{\mathrm{distill}}/\partial\mathbf{W}_{\mathrm{in}}^{\mathrm{ac}} = \mathbf{0}$。

两路只在共享潜态 $\mathbf{z}_t$ 处汇合，使 $\mathbf{W}_{\mathrm{in}}^{\mathrm{sem}}$ 与 $\mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}$ 可切出近似正交子空间；而串联 RVQ 中残差 $\mathbf{r}_t^{(1)}=\mathbf{z}_t-\mathbf{e}_{1,v_{t,1}}$ 会把声学重建梯度直接打回 `CB0` 与蒸馏项冲突。同时，余弦距离 $1-\cos\theta \in [0, 2]$ 具备尺度不变性，比 $L_2$ MSE 更适配模长漂移的 WavLM-L6 特征。

> **跨章释疑。第 2 章图 11 的音素纯度在第 8 层达峰，为什么这里可以用另一模型的第 6 层作示例？**
> 图 11 描述一组模拟数据。教师层要按蒸馏目标实测选择。还要区分训练与推理。双向教师在训练时可以利用未来信息，学生在流式推理时只运行自己的因果网络。可以比较不同教师层对应的音素辨别误差和重构听测结果，检验哪一层更合适。

`E03-10` 在 8 维正交语义/声学潜态上复现了上述参数：进入注意力前 SEANet 步幅 `960`（`25 Hz`）、纯卷积局部感受野 **`4,280` 点（`178.33 ms`）**，注意力后总步幅 `1,920`（`12.5 Hz`）、并行重构 MSE `0.196548`、余弦蒸馏损失 `0.208828`。Mimi 自身算法延迟仅 $80\ \mathrm{ms}$，在 Moshi 中叠加 1 帧声学偏移 $\Delta_{\mathrm{ac}} = 1$ 后理论延迟 $160\ \mathrm{ms}$、实测约 $200\ \mathrm{ms}$（第 6、9 章）。

#### 3. 文献评测陷阱：Mimi 三档截断码率（0.83 / 1.10 / 2.20 kbps）

Mimi 官方权重支持最高 $Q = 32$ 并在推理期任意截断。不同论文选取的截断层数悬殊，直接跨表比较会造成巨大误判；代入式 (3-11)（$12.5\ \mathrm{Hz}, V_q = 2048 \Rightarrow 11\ \mathrm{bit}$）核算三档工作点：

$$\begin{aligned}
R_{\mathrm{Mimi}}(Q=6) &= 12.5 \times 6 \times 11 = \mathbf{825\ \mathrm{bps}}\ (\approx 0.83\ \mathrm{kbps},\ 75\ \mathrm{tok/s}), \\
R_{\mathrm{Mimi}}(Q=8) &= 12.5 \times 8 \times 11 = \mathbf{1{,}100\ \mathrm{bps}}\ (1.10\ \mathrm{kbps},\ 100\ \mathrm{tok/s},\ \text{Moshi default}), \\
R_{\mathrm{Mimi}}(Q=16) &= 12.5 \times 16 \times 11 = \mathbf{2{,}200\ \mathrm{bps}}\ (2.20\ \mathrm{kbps},\ 200\ \mathrm{tok/s},\ \text{Qwen-TTS matched})
\end{aligned} \tag{3-21}$$

![图16 Mimi 三种码本深度与 Qwen-TTS-12Hz 的码率和重建指标，Mimi 8 层取 SAC 复测结果](../figures/fig16_ch03_mimi_three_bitrates.png)

**三步读懂图 16**：

1. **先查左图 (a) 各列的出处。** 按 PESQ-WB、UTMOS 的顺序读数。Mimi 6 层在 [DualCodec 表 3 的 E5 行](https://arxiv.org/html/2505.13000v1) 为 1.99、3.43，8 层在 [SAC 表 1](https://aclanthology.org/2026.acl-long.138.pdf#page=6) 为 2.26、3.63，16 层在 [Qwen3-TTS 表 4](https://arxiv.org/html/2601.15621v1) 为 2.88、3.87。三组结果来自独立评测，无法据此分离码本数量的影响。
2. **再读右图 (b) 的两条纵轴。** 帧率固定为 12.5 Hz，分别乘以 6、8、16 个码本，得到每秒 75、100、200 个 token。Mimi 的原生采样率为 24 kHz。SAC 使用官方检查点，在含 2,620 条 16 kHz 录音的 LibriSpeech test-clean 上测得 8 层 STOI 为 0.91。
3. **在同一张表内比较。** 右侧两列都来自 Qwen3-TTS 表 4，码率同为 2.20 kbps，速率同为每秒 200 个 token。Qwen-TTS-12Hz 相对 Mimi 16 层的 PESQ-WB 差值为 3.21 − 2.88 = 0.33。

<a name="sec-3-3-2"></a>

### 3.3.2 四大解耦流派：从并行多码本到单流 FSQ 融合

围绕“如何同时让大模型好预测、让解码器高保真”，2024～2026 年的工业 Tokenizer 分化出四条清晰流派。下表先给出新手决策速查（完整开源仓、许可与复现脚本见 [HB-01 编解码器与 Tokenizer 源码手册](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md)）：

| 解耦流派 | 核心解耦机制 | 代表标杆（1–2 款） | 帧率 / 码率甜蜜点 | 首选下游任务 |
|---|---|---|---|---|
| **一、并行多码本因果流式** | `CB0` 语义蒸馏 + `CB1..Q-1` 声学残差并行量化 | Mimi、Qwen-TTS-12Hz | 12.5 Hz / 1.1–2.2 kbps | 实时全双工语音对话 |
| **二、有监督语义单流** | 在 ASR/语音编码器内插 FSQ 瓶颈，声学由后端补回 | S3Tokenizer、GLM-4-Voice | 12.5–25 Hz / 0.17–0.32 kbps | 流匹配 TTS / 语义优先 LLM |
| **三、语义-声学融合单流** | 融合 SSL 语义与声学特征再做单层 FSQ / 紧凑 RVQ | X-Codec 2.0、DualCodec | 12.5–50 Hz / 0.80–0.93 kbps | 免改词表的纯文本 LLM 接语音 |
| **四、全局音色解耦与连续桥** | 剥离全局音色 token 或保留连续 VAE 潜空间 | BiCodec、MingTok-Audio | 50 Hz / 连续或混合流 | 通用音频/音乐与连续主干（第 17 章） |

<details><summary>📚 扩展阅读：四大语义-声学解耦流派 16 款代表模型完整谱系（更多源码细节见 HB-01）</summary>

1. **流派一：并行多码本因果流式（Mimi $\to$ Qwen-TTS-12Hz $\to$ MOSS-Audio-Tokenizer）**。
    - **Qwen-TTS-Tokenizer-12Hz**（`arXiv:2601.15621`，与 Qwen3-Omni 同源）将 Mimi 的 8 层扩至 $12.5\ \mathrm{Hz} \times 16$ 层 RVQ（$2.20\ \mathrm{kbps}$，1 语义 + 15 声学），在 LibriSpeech 上取得 `PESQ-WB` **$3.21$**、`UTMOS` **$4.16$**、`SIM-o` **$0.95$**。原论文只标 `SIM`、未区分 `SIM-o` / `SIM-r`；此处按重建音对原始参考的评测协议归为 `SIM-o`（§15.3.3）。推理期主干只预测 `CB0`，再由轻量 5 层 **MTP（多 token 预测子网，本质上与第 6 章 Moshi 深度解码器同源）**在单帧内补齐 `CB1..15` 并送入因果 Code2Wav（§3.5.2）。
    - **MOSS-Audio-Tokenizer**（`arXiv:2602.10934`，Apache-2.0）进一步抛弃 CNN，采用纯因果同构 Transformer（CAT）缩放到 1.6B 参数（$12.5\ \mathrm{Hz}$），以 $2.00\ \mathrm{kbps}$（16-cb）在 LibriSpeech test-clean 上测得 `PESQ-WB` **$3.41$**。同路线还包括 $16.67\ \mathrm{Hz}$ 的 **LongCat-Audio-Codec**（`2510.15227`，MIT）、$25\ \mathrm{Hz}$ 统一语音/音乐/音效的 **Higgs Audio v2 Tokenizer**（社区许可，$2.00\ \mathrm{kbps}$ 同表 `PESQ-WB` $3.11$），以及 $12.5\ \mathrm{Hz}$ 8-RVQ（$1.00\ \mathrm{kbps}$）的 **XY-Tokenizer**（`2506.23325`）与 **FireRedTTS-2**；其中 XY-Tokenizer 在 `Qwen3-TTS`（`2601.15621` 表 4）统一 LibriSpeech test-clean 横评中 `PESQ-WB` 为 $2.41$，原论文表 1 自测子集报告 $2.49$。
2. **流派二：有监督语音编码器中的语义单流（S3Tokenizer / GLM-4-Voice / Kimi-Audio）**。**S3Tokenizer** 在 CosyVoice 2（`2412.10117`）中将 FSQ 插入 SenseVoice-Large 编码器，CosyVoice 3（`2505.17589`）则插入 MinMo 语音编码器。以 v2 为例，$25\ \mathrm{Hz}$、$3^8=6{,}561$ 个码字按词表容量计算约为 **$316.99\ \mathrm{bps}$**，按每帧 $13$ 位定长存储则为 $325\ \mathrm{bps}$。**GLM-4-Voice**（`2412.02612`）在 Whisper 编码器中引入离散瓶颈，**Kimi-Audio**（`2504.18425`）沿用其 $12.5\ \mathrm{Hz},V=16{,}384$ 的离散流（**$175.0\ \mathrm{bps}$**），输入端还叠加连续声学特征。流匹配解码见第 5 章。
3. **流派三：语义与声学特征融合（X-Codec 2.0 & DualCodec）**。**X-Codec 2.0**（Llasa，`2502.04128`）融合 w2v-BERT 2.0 语义与声学特征，采用单层 FSQ（$4^8 = 65{,}536$）在 $50\ \mathrm{Hz}$ 实现 $0.80\ \mathrm{kbps}$ 扁平单流，让纯文本 Llama 无需多码本改造即可发声（社区另提供 `xcodec2-25TPS-24k` 25 Hz 变体，`2601.20185`）。**DualCodec**（`2505.13000`）采用双流编码。表 3 的 G5 配置使用六层 RVQ，在 $12.5\ \mathrm{Hz}$、$0.93\ \mathrm{kbps}$ 下重构 LibriSpeech test-clean，`MUSHRA` 为 $88.2$。表 4 的下游 TTS 比较使用八层 RVQ，在 Seed-TTS-Eval 上的词错率低于同表的 Mimi 与 SpeechTokenizer。
4. **流派四：全局音色解耦与连续统一表征桥接**。**BiCodec**（`2503.01710`）用 32 个全局音色 token 拼接 50 Hz 语义流；**SemantiCodec**（`2405.00233`）借 Audio-MAE + 扩散覆盖音乐与环境声；**MingTok-Audio**（`2511.05516`）与 **DashengTokenizer**（`2602.23765`）采用连续潜空间，直接衔接第 17 章连续音频主干。

</details>

需要警惕的是，过度语义蒸馏可能削平汉语、越南语等声调语言的基频 $f_0$ 轮廓，普通话合成探针见[§3.3.4](#sec-3-3-4)。

<a name="sec-3-3-3"></a>

### 3.3.3 同口径基准精简矩阵与码率–质量帕累托前沿

**新手三步读表法**：① 先锁定同码率档（如 `2.0–2.2` 或 `0.8–1.1 kbps`）；② 再分清是否**因果流式**（实时对话优先看因果列）；③ 警惕不同论文评测口径差异，避免把 Mimi 6-cb（`0.83 kbps`）和 16-cb（`2.20 kbps`）混为一谈。

图 17 用 17 个配置展示码率与重建质量的关系。同一模型在不同码本深度下可占多个点。表 3-1 选取八行作对照，数据来自 LibriSpeech `test-clean`。复现入口与分协议选读见 [HB-01 §6](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md)。跨任务评测另见 Codec-SUPERB（`2402.13071`）与 DASB（`2406.14294`）。

**表 3-1　LibriSpeech `test-clean` 上的编解码器重建结果选读**

| 编解码器（代表流派） | 因果 / 帧率 | 码率（kbps） | PESQ-WB $\uparrow$ | STOI / UTMOS | 核心工程定位 |
|---|---|---:|---:|---|---|
| **Ground Truth（真值）** | — / 16 kHz | — | $4.64$ | $1.00$ / $4.09$ | 上限参考（WER $1.96\%$） |
| **MOSS-Audio-Tokenizer**（CAT） | **因果** / 12.5 Hz | $2.00$ | **$3.41$** | **$0.96$** / — | 1.6B 纯因果 Transformer 新前沿 |
| **Qwen-TTS-12Hz**（16-cb RVQ） | **因果** / 12.5 Hz | $2.20$ | $3.21$（MOSS 表 2 重测 $3.19$） | **$0.96$** / **$4.16$** | 因果流式标杆，TTS 首包 97 ms |
| **Higgs Audio v2**（8-cb RVQ） | 非流式 / 25.0 Hz | $2.00$ | $3.11$ | $0.85$ / — | 语音+音乐+音效统一（社区许可） |
| **Mimi 16 层 / 8 层**（Split-RVQ） | **因果** / 12.5 Hz | $2.20$ / $1.10$ | $2.88$ / $2.25$ | $0.94$ / $3.87$（16 层） | 8 层取 [Llasa 表 1](https://arxiv.org/html/2502.04128v1) 的 Mini 行，见下方说明 |
| **DualCodec**（G5，6 个码本，首层 16,384、其余每层 4,096 项） | 非流式 / 12.5 Hz | $0.93$ | $2.54$ | $0.92$ / $4.11$ | 亚千比特低帧率高可懂度前沿 |
| **X-Codec 2.0**（单流 FSQ $4^8$） | 非流式 / 50.0 Hz | $0.80$ | $2.43$ | $0.92$ / $4.13$ | 扁平单码本免改 LLM（WER $2.47\%$） |
| **BigCodec**（159M 单码本） | 非因果 / 80.0 Hz | $1.04$ | $2.68$ | $0.93$ / — | 离线高保真单码本（MUSHRA $92.3$） |
| **EnCodec-6k / DAC-4k**（早期声学） | 因果 / 非流式 | $6.00$ / $4.00$ | $2.72$ / $2.59$ | $0.94$ / —（EnCodec） | 历史基线；DAC-1k 骤跌至 $1.25$ |

![图17 LibriSpeech test-clean 神经音频编解码器码率–PESQ 帕累托前沿（含 MOSS-Audio-Tokenizer 与 Higgs Audio v2）](../figures/fig17_ch03_codec_bitrate_pesq_pareto.png)

**三步读懂图 17**（记住左上角角标 `↖ 左上更优：低码率 + 高音质`）：

1. **沿青绿色虚线检查前沿**。将全图 17 个配置按码率从低到高排列，同码率先排 PESQ-WB 更高者，只保留分数严格创新高的点。依次为 `X-Codec 2.0 (0.80, 2.43)`、`DualCodec (0.93, 2.54)`、`X-Codec (1.00, 2.68)`、`MOSS-Audio-Tokenizer (2.00, 3.41)`。精简表省略了 X-Codec，它与 BigCodec 同为 2.68 分，码率却低 0.04 kbps。此处仅按展示精度的两列数据筛选，未计流式约束和真人听评。
2. **同一配置为何有两个分数？** 图中的 Mimi 8 层点 (1.10, 2.26) 取 SAC 表 1。表 3-1 则采用 Llasa 表 1 的 2.25，该文 §3.1.2 把 Mini 对应到 Défossez 等人的工作。两次复测各用自己的评测流程。[Moshi 表 3、4](https://arxiv.org/html/2410.00037v1) 另报 ViSQOL、MOSNet 和 MUSHRA。
3. **区分重建与生成。** 空心环标出位置相近的 SpeechTokenizer 和 DAC-4k。图中只测重建。若要判断语言模型是否容易生成某种表示，可按 Jin 等人（`arXiv:2612.14317v1`，§3）的方法，固定训练数据、架构和步数，按语种计算文本生成语音的字错率减去录音重建的字错率。若两者分别为 5% 和 2%，差距为 3 个百分点。重建错率并非硬下界，音色和韵律另测。

---

<a name="sec-3-3-4"></a>

### 3.3.4 声调语言的低码率基频坍塌与保调分词设计

全球超过六成自然语言（普通话、粤语、越南语、泰语、约鲁巴语等）属于**声调语言**：基频 $f_0$ 的时变轨迹直接决定核心词义，例如同一音节 `/ma/` 配以赵元任五度标调的阴平（`55`）、阳平（`35`）、上声（`214`）与去声（`51`）分别代表“妈、麻、马、骂”（频率每翻倍为 $12$ 个半音，$1\ \mathrm{st} = 100\text{¢}$ 音分）。连续自监督编码器中间层虽保留了声调信息（`arXiv:2403.16865`），但量化对声调和音段的影响可能不同。普通话逐帧 K 均值实验（`arXiv:2604.07467`，表 1）中，使用 $500$ 个聚类中心后，声调分类 F1 从 $0.94$ 降至 $0.70$，音段分类 F1 仍为 $0.99$。

给定 $T\ge 3$，取采样帧 $t \in \{1, \dots, T\}$ 上的有声基频 $f_0(t) > 0$ 与说话人参考基频 $f_{\mathrm{ref}} > 0$，相对半音轨迹 $p_{\mathrm{st}}(t)$ 及中心化时间 $u_t = \frac{t-1}{T-1} - \frac{1}{2}$ 上的离散正交二次基 $\{\phi_0=1,\ \phi_1=u,\ \phi_2=u^2-\overline{u^2}\}$ 投影系数为：

$$p_{\mathrm{st}}(t) = 12\log_2\!\left(\frac{f_0(t)}{f_{\mathrm{ref}}}\right), \qquad c_0 = \frac{1}{T}\sum_{t=1}^{T} p_{\mathrm{st}}(t), \quad c_1 = \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)u_t}{\sum_{t=1}^{T} u_t^2}, \quad c_2 = \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)\phi_2(u_t)}{\sum_{t=1}^{T}\phi_2(u_t)^2} \tag{3-22}$$

式 (3-22) 具备严格的**跨说话人乘法移调不变性**：若基频按倍数缩放 $f_0 \to \kappa f_0, f_{\mathrm{ref}} \to \kappa f_{\mathrm{ref}}$，比值内 $\kappa$ 精确相消，即 $12\log_2(\kappa f_0 / (\kappa f_{\mathrm{ref}})) = p_{\mathrm{st}}(t)$。即使 $f_{\mathrm{ref}}$ 估计有偏差，也只叠加常量偏移；因正交基满足 $\sum u_t = \sum \phi_2(u_t) = \sum u_t\phi_2(u_t) = 0$，偏移完全由 $c_0$ 吸收，斜率 $c_1$ 与曲率 $c_2$ 严格不变。

因此，男声 $f_{\mathrm{ref}}=130\ \mathrm{Hz}$（阴平 $194.78\ \mathrm{Hz}$）与女声 $f_{\mathrm{ref}}=230\ \mathrm{Hz}$（阴平 $344.61\ \mathrm{Hz}$）虽相差近 $150\ \mathrm{Hz}$，却重合于同一签名：阴平 $c_0=+7.00\ \mathrm{st}$、阳平 $c_1=+5.60\ \mathrm{st}$、上声 $c_2=+16.00\ \mathrm{st}$、去声 $c_1=-10.01\ \mathrm{st}$。

然而，当联合特征 $\mathbf{x}_i = [\mathbf{s}_i;\ w_{f_0}\mathbf{p}_i]$ 送入无声调监督的 $K$-中心向量量化时：

$$\mathcal{J}_{\mathrm{VQ}} = \frac{1}{N}\sum_{i=1}^{N}\min_{k \in \{1,\dots,K\}}\Bigl(\underbrace{\lVert\mathbf{s}_i - \boldsymbol{\mu}_{k,s}\rVert_2^2}_{D_{\mathrm{seg}}} + w_{f_0}^2\underbrace{\lVert\mathbf{p}_i - \boldsymbol{\mu}_{k,p}\rVert_2^2}_{D_{f_0}}\Bigr) \tag{3-23}$$

若 $w_{f_0}^2 D_{f_0} \ll D_{\mathrm{seg}}$，聚类更受音段影响。例如 $w_{f_0}=0.05$ 时，基频误差项的系数为 $0.0025$。若四声等频且聚类结果与声调独立，仅据簇编号猜测声调的期望准确率为 $25\%$。可通过以下两种设计检验声调信息能否得到更好的保留。

1. **声调 CTC 监督 + 有界有限标量量化（ToneUnit，`arXiv:2406.08989`）**：以带声调标记的音素序列为 CTC 目标，联合微调编码器、量化器和解码器。对已知物理区间 $[-s_d, s_d]$ 上的声调通道，按等级 $L_d \ge 2$、半跨度 $h_d = (L_d-1)/2$ 均匀切分，相邻档距为 $\Delta_d = 2s_d/(L_d-1)$，故最近档取整误差严格不超 $\Delta_d/2 = s_d/(L_d-1)$（例如 $L_d=5, s_0=4.5\ \mathrm{st}$ 时上限为 $1.125\ \mathrm{st}$）；式 (3-24) 针对物理有界基频改用线性 `clip`，区别于式 (3-15) 针对无界潜变量采用的平滑 `tanh`：
   $$\tilde{z}_d = \operatorname{clip}\!\left(\frac{z_d}{s_d},\ -1,\ 1\right), \qquad b_d = \operatorname{round}\!\bigl((\tilde{z}_d + 1)h_d\bigr), \qquad \hat{z}_d = \left(\frac{b_d}{h_d} - 1\right)s_d \tag{3-24}$$
2. **两阶段音段与残差量化（`arXiv:2604.07467`）**。论文先用 $50$ 个中心聚类音段表征，再用 $450$ 个中心聚类减去音段中心后的表征残差。下图将这一思路简化为基频算例，令第 2 级码本以 $K_2=16$ 个码字量化基频残差 $\mathbf{r}_i^{(f_0)} = \mathbf{p}_i - \hat{\mathbf{p}}_i^{(1)}$。

![图80 普通话四声 /ma/ 基频轮廓在粗语义量化下的坍塌与 ToneUnit/残差 VQ 声调恢复对比](../figures/fig80_ch18_tonal_f0_collapse.png)

读图 80 并配合下方共享增益音频（练习 `E03-19`、`E03-20`）核对三项仿真结果：（1）左图 `(a)` 中粗语义 K-means（灰带点线）仅保留 **$2.40\%$** 的 $f_0$ 方差，四声被压成平坦直线；（2）右图 `(b)` 中纯语义单码本四声准确率仅 **$23.33\%$**（RMSE 达 $3.5378\ \mathrm{st} = 353.8\text{¢}$）；（3）切换到受 `ToneUnit` 启发的 $5\times 5\times 5$ FSQ 或 $16$ 码字残差基频 VQ 后，准确率均恢复至 **$100.0\%$**，RMSE 逐级骤降至 $147.7\text{¢}$ 与 **$47.7\text{¢}$**。

> **普通话四声坍塌盲听对照（共享增益 `0.8028`，请先调低音量）**
>
> | 试听音频文件 | 共享增益 | RMS / Peak (dBFS) | 关键时间戳与听觉观察要点 |
> |---|---|---|---|
> | [`ch19_mandarin_4tones_clean.wav`](../codes/chapters/ch19/audio/ch19_mandarin_4tones_clean.wav) | `0.8028` | $-14.30$ / $-1.41$ | `0.08 / 0.72 / 1.36 / 2.00 s` 依次清晰听出高平、中升、降升、全降四条旋律 |
> | [`ch19_mandarin_4tones_collapsed.wav`](../codes/chapters/ch19/audio/ch19_mandarin_4tones_collapsed.wav) | `0.8028` | $-14.62$ / $-1.81$ | 此模拟把四个 `/ma/` 的基频轨迹 $f_0$ 拉平为 192 Hz，移除声调起伏线索。两版元音共振峰均设为 730、1090、2440 Hz。 |


<a name="sec-3-4"></a>

## 3.4 超低帧率、变帧率与声学 BPE 前沿

$12.5\ \mathrm{Hz}$（$80\ \mathrm{ms}$/帧）已成为流式工业基准，但在几十分钟长音频里依然偏长。2025～2026 年的前沿研究集中探索如何在“进一步缩短序列”与“守住实时攒帧延迟底线”之间取得平衡。

<a name="sec-3-4-1"></a>

### 3.4.1 帧率与延迟的物理下界

把帧率由 $f_{r,1}$ 降至 $f_{r,2}$ 能按平方削减下游自注意力计算，却必然抬高物理攒帧底线——编码器至少得集齐一整帧样本才能吐出首个 token：

$$T_{\mathrm{frame}} = \frac{1}{f_r}, \qquad \frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2 \tag{3-25}$$

核算 `E03-12` 五档底线：$50\ \mathrm{Hz}$ 为 $20\ \mathrm{ms}$，$25\ \mathrm{Hz}$ 为 $40\ \mathrm{ms}$，$12.5\ \mathrm{Hz}$ 为 $80\ \mathrm{ms}$，$6.25\ \mathrm{Hz}$ 跳到 **$160\ \mathrm{ms}$**，$5.0\ \mathrm{Hz}$ 达 **$200\ \mathrm{ms}$**。降到 $6.25\ \mathrm{Hz}$ 虽将注意力再省 $4\times$，却在进入模型前就耗掉了 $160\ \mathrm{ms}$，紧贴人类约 $200\ \mathrm{ms}$ 的自然对话停顿门槛。

<a name="sec-3-4-2"></a>

### 3.4.2 超低定帧率与流式进展：FocalCodec、ZipCodec、TaDiCodec 与 U-Codec

在 `6.25–12.5 Hz` 超低定帧率前沿，设计核心是三项硬约束的权衡：
1. **序列压缩红利**：帧率减半可使下游自注意力计算降至 $1/4$，显著拉长长音频上下文窗口；
2. **物理攒帧底线**：定帧率 $12.5\ \mathrm{Hz}$ 与 $6.25\ \mathrm{Hz}$ 分别对应 $80\ \mathrm{ms}$ 与 $160\ \mathrm{ms}$ 的首帧等待下界，逼近实时对话停顿阈值；
3. **流式 vs. 离线分化**：因果流式路线依赖 BSQ/球面标量量化维持 `~0.80 kbps` 高可懂度，离线扩散/因子化路线则进一步下探至 `<0.1 kbps`。

<details><summary>📚 扩展阅读：超低定帧率与流式代表模型详表（FocalCodec / ZipCodec / TaDiCodec / U-Codec）</summary>

- **流式超低率编码（FocalCodec-Stream & ZipCodec）**。**FocalCodec**（`2502.04465`）的离线版直接使用 WavLM-large 前六层，结合焦点调制和 $d=13$ 的 **BSQ**（$V=8{,}192$），在 $12.5\ \mathrm{Hz}$ 下为 **$162.5\ \mathrm{bps}$**。流式版（`2509.16195`）采用因果蒸馏，理论延迟 $80\ \mathrm{ms}$。在 LibriSpeech test-clean 上，$0.80\ \mathrm{kbps}$ 的流式版 WavLM 说话人表征相似度 `Sim` 为 **$97.0\%$**。**ZipCodec**（`2609.11642`）在同一数据划分、**$6.25\ \mathrm{Hz}$**、$0.80\ \mathrm{kbps}$ 下的代理指标 `UTMOS` 为 **$3.89$**，Whisper-small `dWER` 为 **$2.83\%$**。其理论延迟为 $160\ \mathrm{ms}$，在 Intel i7-10875H 上单路流式推理每步耗时的第 99 百分位为 $124.68\ \mathrm{ms}$，不含采播缓冲和网络传输。
- **离线极限压缩（TaDiCodec & U-Codec）**：**TaDiCodec**（`2508.16790`）用文本感知扩散解码与 $d = 14$ BSQ 在 $6.25\ \mathrm{Hz}$ 做到 **$87.5\ \mathrm{bps}$**；**U-Codec**（`2510.16718`）以因子化残差量化将定帧率压至 $5.0\ \mathrm{Hz}$。

</details>

表 3-2 分开看自然度代理指标 `UTMOS`、转写差异 `dWER` 与说话人嵌入相似度 `Sim`。三者分别回答听感、内容与音色方面的问题。比较同一列时，先确认论文使用的语料划分、识别器和嵌入模型。

**表 3-2：LibriSpeech `test-clean` 超低码率与流式生成式编解码器精简对照**

| 编解码器变体 | 流式 / 延迟 | 帧率 / 码率 | 量化器配置 | UTMOS $\uparrow$ | dWER / Sim |
|---|---|---|---|---:|---|
| **Ground Truth（真值）** | — | — | — | $4.07\sim 4.09$ | $0.00\%$ / $100.0\%$ |
| **TaDiCodec**（`2508.16790`） | 离线扩散 | **$6.25\ \mathrm{Hz}$ / $0.0875\ \mathrm{kbps}$** | $1\times 16384$ BSQ | 另表口径 | 另表口径 |
| **FocalCodec @12.5**（`2502.04465`） | 离线极低率 | $12.5\ \mathrm{Hz}$ / $0.16\ \mathrm{kbps}$ | $1\times 8192$ BSQ | **$4.22$** | $7.94\%$ / $93.9\%$ |
| **FocalCodec-S @50-65k**（`2509.16195`） | **因果 / 80 ms** | $50.0\ \mathrm{Hz}$ / $0.80\ \mathrm{kbps}$ | $1\times 65536$ BSQ | $3.85$ | $3.68\%$ / **$97.0\%$** |
| **ZipCodec**（`2609.11642`） | **因果 / 160 ms** | **$6.25\ \mathrm{Hz}$ / $0.80\ \mathrm{kbps}$** | 标量球面 + WavLM | **$3.89$** | **$2.83\%$** / $98.0\%$ |

> 注：按各原表保留 `Sim` 列名。[ZipCodec 表 2](https://arxiv.org/html/2609.11642v1) 的 98.0% 来自 LibriSpeech 英语重建列。原表未区分 `SIM-o` 与 `SIM-r` 时，需要先核对参考音处理流程才能归类。

<a name="sec-3-4-3"></a>

### 3.4.3 变帧率（VFR）、RDPP 权衡与声学 BPE

**一个 8 帧玩具看懂 VFR / 声学 BPE 的收益与流式抖动陷阱**：假设 8 帧连续声学符号为 `[a, a, a, a, b, c, c, d]`。固定网格要占 8 个槽位；而**变帧率合并**把相同稳态帧缩成 `[a×4, b×1, c×2, d×1]`（4 单元，压缩 $2\times$），**声学 BPE** 则像文本子词一样把高频相邻对合成单一新词（可压缩 $2\sim 5\times$）。可一旦用于实时流式对话，当编码器刚收到第 1 个 `a` 时，**它必须一直等到第 5 帧 `b` 抵达，才能确认刚才连续发了 4 个 `a` 而不是 5 个 `a`**——这会引入随发音时长剧烈波动的变长前瞻抖动！

因此非均匀压缩主要服务于离线长音频与高吞吐合成：

- **动态变帧率（VFR）**：**FlexiCodec**（`2510.00981`）按相似度自适应合并帧至 $3\sim 12.5\ \mathrm{Hz}$；**VARSTok**（`2509.04685`）与 **DyCAST**（`2601.23174`）分别借聚类合并与软字符对齐精简序列。
- **RDPP 四难权衡与文本对齐**：除传统“码率–失真–感知”三轴外，语音大模型 Tokenizer 必须加入第四轴——**语言模型自回归可预测性（困惑度）**。**TASTE / TASTE2**（`2504.07053`、`2609.08956`）将语音聚合到文本位置；**LLM-Codec**（`2604.17852`）在训练期加未来 token 预测目标压低 LM 困惑度。
- **声学 BPE**（`2310.14580`、`2407.03892`）迭代合并常见的声学符号对，缩短序列。评估 `codec_bpe` 在 vLLM 上的收益时，应固定模型、并发与输出时长，分别测量序列缩短比例和推理耗时。

用压缩比统一度量变帧率合并与声学 BPE 的序列缩减倍率：

$$\rho_{\mathrm{VFR}} = \frac{T_{\mathrm{fixed}}}{T_{\mathrm{VFR}}}, \qquad \rho_{\mathrm{BPE}} = \frac{L_{\mathrm{raw}}}{L_{\mathrm{merged}}} \tag{3-26}$$

在 `E03-12` 中，20 帧稳态序列经上限 $L_{\max}=4$ 合并缩为 9 单元（$\rho_{\mathrm{VFR}} = \mathbf{2.2222}$）；14 token 串合并 4 次二元组 `(1, 2)` 缩为 10 token（$\rho_{\mathrm{BPE}} = \mathbf{1.4}$）。

> **本节失效边界**：$5\sim 6.25\ \mathrm{Hz}$ 定帧率存在 $160\sim 200\ \mathrm{ms}$ 物理攒帧底线，难以独立支撑亚 $200\ \mathrm{ms}$ 实时对话；跨多帧合并的 VFR 与声学 BPE 在跨度结束前无法封口，会引入变长前瞻抖动。

---

> **中场检查点（下篇导引）**：至此，上篇（§3.1–§3.4）已把 $24\ \mathrm{kHz}$ 波形稳定压成了低码率离散整数矩阵 `(B, T, Q)`。下篇（§3.5）转向逆向重建环节：**神经声码器与 Detokenizer 如何把这串离散符号在百毫秒内、零咔哒地还原为清晰声波？**

<a name="sec-3-5"></a>

## 3.5 神经声码器与流式还原：滑窗 DiT vs. 因果卷积 Code2Wav

无论上游吐出梅尔谱、单流语义 token 还是 16 层多码本，最后一公里都靠**神经声码器（Vocoder）或 Detokenizer** 把离散/频谱表示还原为 $16\sim 48\ \mathrm{kHz}$ 连续声波。

<a name="sec-3-5-1"></a>

### 3.5.1 时域 GAN vs. 频域 iSTFT：棋盘混叠与 Snake 激活

工业声码器演进出两大阵营：

- **时域转置卷积**。HiFi-GAN（`2010.05646`）结合多感受野残差模块和 MPD、MSD 两类判别器。BigVGAN（`2206.04658`）引入抗混叠表示与周期激活，论文表 1 在 24 kHz 下比较合成速度。
- **频域合成**。Vocos（`2306.00814`）直接生成傅里叶谱系数。APNet2（`2311.11545`）并行预测幅度与相位。HiFTNet（`2309.09493`）用逆短时傅里叶变换恢复波形，前级仍有转置卷积上采样。三种方法的提速幅度须按各自硬件和基线核对。

三个精炼的物理机制决定了声码器音质成败：

#### 1. 转置卷积棋盘混叠与整除判据（`E03-13`）

用 5 帧输入（内部采样 $n = 4\dots 8$，步长 $S = 2$）手数每个输出采样被多少个卷积核盖住，一眼看懂“棋盘混叠”：

- 若核宽 $K = 5$（不能被 $S = 2$ 整除），内部采样被覆盖的次数按 **`..., 3, 2, 3, 2, 3, ...`** 锯齿交替——这种周期性增益跳变会在 $f_s / S$ 处注入刺耳电子嗡声！
- 若核宽 $K = 4$（满足 $K \bmod S = 0$），内部每个输出点被覆盖的次数恒定为 **`..., 2, 2, 2, 2, ...`**，彻底抹平锯齿！

记步长 $S$、核长 $K$ 的单位权重转置卷积作用在 $N_{\mathrm{in}}$ 帧上，输出采样 $n$ 的重叠重数为：

$$m[n] = \sum_{t=0}^{N_{\mathrm{in}}-1} \mathbb{I}\!\left(tS \le n < tS + K\right) \tag{3-27}$$

将核宽写成带余除法 $K = qS + r$（$0 \le r < S$）：对内部采样 $K-1 \le n \le (N_{\mathrm{in}}-1)S$，满足 $tS \le n < tS + K$ 的整数 $t$ 个数当 $(n \bmod S) < r$ 时为 $q+1$，当 $(n \bmod S) \ge r$ 时为 $q$。这构成周期 $S$ 的方波调制，在 $f_s/S$ 及其谐波处注入频谱混叠，当且仅当 $r = 0$（即 $S \mid K$）时消失。

`E03-13` 验证 $K=5, S=2$ 内部重数在 **`[2.0, 3.0]`** 波动，而 $K=4, S=2$ 恒定为 **`[2.0, 2.0]`**。但仅满足 $S \mid K$ 仍无法阻止学习权重与逐点非线性激活产生超过 $f_s/2$ 的高频混叠，因此 BigVGAN 进一步引入下述升采低通 Snake 模块。

#### 2. BigVGAN Snake 周期激活与抗混叠滤波（`E03-13`）

语音与乐器由周期谐波组成，普通 ReLU 缺乏周期归纳偏置。BigVGAN 采用可学习频率参数 $\alpha > 0$ 的 Snake 激活，并在每次非线性激活前先 $2\times$ 升采、激活后再经凯泽低通滤除超高频混叠最后降回原采样率：

$$f_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x), \qquad f_\alpha'(x) = 1 + \frac{2\alpha\sin(\alpha x)\cos(\alpha x)}{\alpha} = 1 + \sin(2\alpha x) \ge 0 \tag{3-28}$$

函数满足 $f_\alpha(0)=0$。导数非负且只在孤立点为零，所以函数严格递增。对固定的 $x$，由 $|\sin(\alpha x)|\le |\alpha x|$ 得 $0\le f_\alpha(x)-x\le\alpha x^2$，故 $\alpha\to0^+$ 时函数趋于恒等映射。`E03-13` 在 $\alpha=2.0$ 的网格上检查函数值是否严格递增。

#### 3. 频域 iSTFT 单位圆相位预测与尾缓存（`E03-14`）

Vocos 与 HiFTNet 直接预测对数幅度 $\hat{a}[k,\ell]$ 与复相位坐标 $(\cos\hat{\phi}, \sin\hat{\phi})$——不直接回归角度 $\hat{\phi}$ 是为了避免 $-\pi$ 与 $+\pi$ 处的人为周期跳变断点！因窗长 $N_{\mathrm{fft}} > H$，流式 iSTFT 须跨块维护持久化 OLA 尾缓存：

$$\hat{X}[k,\ell] = \exp\!\left(\hat{a}[k,\ell]\right)\left(\cos\hat{\phi}[k,\ell] + \mathrm{j}\sin\hat{\phi}[k,\ell]\right), \qquad L_{\mathrm{tail}} = N_{\mathrm{fft}} - H \tag{3-29}$$

`E03-14` 核算 $N_{\mathrm{fft}} = 1024, H = 256$ 时尾长精确为 **$768$** 采样点（16 kHz 下 $48\ \mathrm{ms}$）。

<a name="sec-3-5-2"></a>

### 3.5.2 2025 架构分叉：首段 80 ms 语音的“秒表赛跑”（滑窗 DiT vs. 因果 Code2Wav）

![图100 两阶段滑窗 DiT 流匹配 Detokenizer 与零前瞻单步因果直解 Code2Wav 路线对比](../figures/fig100_concept_code2wav_vs_dit.png)

**三步读懂图 100（一场“生成首段可播波形”的秒表赛跑）**：

1. **上赛道 (a) 两阶段生成式（Qwen2.5-Omni / CosyVoice 2）**：上游只吐出单流语义 token，系统被迫先攒齐当前块 `b`（`blk = 24`）**并苦等未来前瞻块 `b+1`（红框）**，凑满窗 `[b-2, b+1]` 后再送进 22 层滑窗 DiT 跑 **10 步 Euler ODE 迭代**生成梅尔谱，最后过 BigVGAN 变成 24 kHz 波形，首包延迟拖至 **500 ms～1 秒级**。CosyVoice 2 将前瞻缩至 2～3 token 并接 HiFTNet，把纯 TTS 首包压至约 $150\ \mathrm{ms}$；SoundStorm 与 FlowDec 亦属迭代补全路线。
2. **下赛道 (b) 单步因果直解（Qwen3-Omni / Qwen3-TTS）**：把音色前移进 16 层离散码本！① MoE Talker 刚吐出第 1 帧主码本 `CB0`（仅 $80\ \mathrm{ms}$），② 轻量 5 层 MTP（约 80M）在同帧内补全 `CB1..15`，③ 约 200M 参数的严格因果卷积 **Code2Wav** 执行**单次前向卷积**——两级上采样 `[8,5,4,3]` $\times$ `[2,2]` 精确等于 $1{,}920\times$（与 Mimi 同积），④ 第 1 帧直出 1,920 个采样点即刻开播，实现约 **$97\ \mathrm{ms}$** TTS 首包与 **$234\ \mathrm{ms}$** 全模态冷启首包！
3. **把握底栏核心结论**：是否需要滑窗 DiT 取决于上游离散表示是否自带音色——单流纯语义省了 LM 预测头却把延迟账单推给了声码器，而 16 码本因果直解彻底消灭了前瞻块与多步 ODE 开销。

<a name="sec-3-5-3"></a>

### 3.5.3 零咔哒流式工程：因果环形缓存 vs. 互补 Hann OLA 交叉淡化

直接把非因果声码器按块零填充推理，会在每块边界制造剧烈相位跳变（咔哒爆音）。生产系统依靠两套数学工具根治接缝：

#### 1. 严格因果 Conv1D 与逐层环形缓存（5 帧数组追踪，`E03-14`）

对核长 $K_l$、空洞率 $d_l$ 的第 $l$ 层严格因果卷积，仅左侧零填充 $P_{\mathrm{left},l} = (K_l - 1)d_l$（右侧填 $0$）：

$$\mathbf{y}_t^{(l)} = \mathbf{b}_l + \sum_{k=0}^{K_l - 1} \mathbf{W}_{l, k}\,\mathbf{x}_{t - (K_l - 1 - k)d_l}^{(l)}, \qquad C_l = (K_l - 1)d_l \tag{3-30}$$

**5 帧极小数组追踪，秒懂比特级等价**：设 $K = 3, d = 1$，需维护长为 $C = 2$ 的环形缓存 $\mathbf{B}$（初始 `[0, 0]`）。总输入 `[x0, x1, x2, x3, x4]` 分两块到达：

- **第 1 块 `[x0, x1]` 抵达**：拼在缓存右侧得 `[0, 0, x0, x1]`，滑窗算出 `y0(读 0,0,x0)` 与 `y1(读 0,x0,x1)`，然后把末尾 2 帧 **`[x0, x1]`** 存进缓存 $\mathbf{B}$！
- **第 2 块 `[x2, x3, x4]` 抵达**：拼在缓存右侧得 `[x0, x1, x2, x3, x4]`，滑窗算出 `y2(读 x0,x1,x2)`、`y3(读 x1,x2,x3)`、`y4(读 x2,x3,x4)`，再把末尾 2 帧 `[x3, x4]` 存进 $\mathbf{B}$！

看清了吗？每帧看到的 3 个输入点与整句离线因果卷积**逐比特一模一样**，且**冗余计算严格为 $0\%$**；整个声码器缓存总量固定为 $\sum_l C_{\mathrm{in},l}(K_l - 1)d_l$，对语句长度 $T$ 与分块大小 $B$ 均为 $O(1)$ 常数显存！`E03-14` 在两层空洞因果卷积（缓存 `[2, 4]`）上按不等长分块 `[1, 3, 5, 7, 11, 13]` 推理，与离线全长最大偏差仅 **$4.44 \times 10^{-16}$**。

#### 2. 非因果分块的互补 Hann OLA 交叉淡化（`E03-15`）

复用非因果权重（标准 HiFi-GAN / BigVGAN）时，每块多算一段重叠区 $L_{\mathrm{ovl}}$，裁去零填边缘后用**半 Hann 互补淡入淡出窗**拼接：

$$\begin{aligned}
w_{\mathrm{in}}[n] &= \frac{1}{2}\!\left(1 - \cos\frac{\pi (n + 0.5)}{L_{\mathrm{ovl}}}\right), \qquad
w_{\mathrm{out}}[n] = 1 - w_{\mathrm{in}}[n] \implies w_{\mathrm{out}}[n] + w_{\mathrm{in}}[n] \equiv 1, \\
y_{\mathrm{seam}}[n] &= w_{\mathrm{out}}[n]\, y_{\mathrm{prev}}[n] + w_{\mathrm{in}}[n]\, y_{\mathrm{next}}[n], \qquad
\Omega(\rho) = \frac{\rho}{1 - \rho}
\end{aligned} \tag{3-31}$$

式 (3-31) 中半采样偏移 $(n+0.5)/L_{\mathrm{ovl}}$ 使窗值严格落在 $(0,1)$ 内，并满足镜像对称 $w_{\mathrm{in}}[L_{\mathrm{ovl}}-1-n]=w_{\mathrm{out}}[n]$。

设重叠占比 $\rho = L_{\mathrm{ovl}} / L_{\mathrm{chunk}}$，每块仅产出 $H_{\mathrm{hop}} = (1-\rho)L_{\mathrm{chunk}}$ 个新采样，算力倍率为 $L_{\mathrm{chunk}}/H_{\mathrm{hop}} = 1 + \rho/(1-\rho)$，故额外算力 $\Omega(\rho) = \rho/(1-\rho)$：$\rho=0$ 对应 $0$、$0.25$ 对应 $33.3\%$、$0.5$ 对应 $100\%$、$\rho\to 1$ 趋于无穷。

线性互补 Hann 窗在同相拼接下零增益纹波，但存在**反相失效边界**：若两块非因果输出在接缝处相差 $\Delta\phi\approx\pi$（$y_{\mathrm{next}}\approx -y_{\mathrm{prev}}$），窗中点得 $y_{\mathrm{seam}} = 0.5 y_{\mathrm{prev}} + 0.5(-y_{\mathrm{prev}}) = 0$，产生可听见的音量凹陷或梳状陷波（相干语音适用保幅 Hann 窗，非相干噪声宜改用保功率 $\sqrt{w}$ 窗）。

`E03-15` 在 4 块含 $0.75\ \mathrm{rad}$ 相移的 240 Hz 波形上验证：硬切最大差分 `0.3435`，128 点 OLA 降至 `0.0677`（压制 $5.08\times$），窗和误差严格 `0.0`。

![图18 流式声码器分块边界连续性波形对比与 OLA 冗余算力代价曲线](../figures/fig18_ch03_vocoder_streaming_ola.png)

**三步读懂图 18**：

1. **看左图 (a) `20.0 ms` 接缝断崖**：红点线（无缓存硬切）在 `20.0 ms` 边界处垂直跳崖，并在 `20–22 ms` 留下失配相位残余尖峰——这就是人耳听到的尖锐“咔哒”声！蓝虚线（4 ms Hann OLA）把断崖磨成平滑曲线；青绿实线（因果环形缓存）则与整段离线波形逐点重合。
2. **用双色纵轴看右图 (b) 的算力代价**：随 OLA 重叠比例从 `0%` 提到 `50%`，红实线（左红轴边界误差）虽从 `-6 dB` 压低至 `-58 dB`，蓝虚线（右蓝轴冗余前向算力）却同步飙升至 **`100%`**（算力翻倍）。
3. **盯紧底部绿色点划线**：严格因果状态缓存位于 `0%` 冗余算力，实测误差为精确的 **`0.0e+00`**（图中 `-70 dB` 绿线仅作对数底线示意）。

#### 3. 听觉对照（Group B）：硬切咔哒声 vs. 互补 Hann OLA

本组 $2$ 段 $16\ \mathrm{kHz}$、$2.56\ \mathrm{s}$ 谐波元音流每隔 **$160\ \mathrm{ms}$**（`0.16 s, 0.32 s, 0.48 s, ...`）交替施加 $2.2\ \mathrm{rad}$ 相移，共享导出增益 `0.861948`（见 [MANIFEST.json](../codes/chapters/ch03/audio/MANIFEST.json)；试听前调低音量）：

| 试听文件（2.56 s, 共享增益 `0.861948`） | RMS / Peak（dBFS） | 最大边界差分 / 咔哒比 | 重点聆听坐标与听感特征 |
|---|---:|---|---|
| [`ch03_chunk_hard_click.wav`](../codes/chapters/ch03/audio/ch03_chunk_hard_click.wav) | $-8.28$ / $-1.41$ | **`1.0580`** / **`57.38×`** | 每隔 `0.16 s`（`0.16 / 0.32 / 0.48 s...`）响起规律刺耳“哒、哒”爆音 |
| [`ch03_chunk_ola_smooth.wav`](../codes/chapters/ch03/audio/ch03_chunk_ola_smooth.wav) | $-8.45$ / $-1.41$ | **`0.0555`** / **`3.06×`** | `16 ms` 互补 Hann OLA 消除周期爆音，边界差分直降 $19\times$ |

> **由点及面听觉启示**：这两段音频直观证明了“离线权重不能直接按块硬切上线”——在生产流式语音管线中，若权重原生支持严格因果卷积（Mimi / Code2Wav），首选零冗余的环形状态缓存；若复用非因果声码器，则必须预留重叠区并做互补 Hann OLA 淡化。

<a name="sec-3-5-4"></a>

### 3.5.4 流式首包延迟拆解与 NFE / CFG 算力放大

合并单块缓冲、前瞻、声学偏移与计算耗时四项，总首包延迟与 Code2Wav 上采样链写作：

$$L_{\mathrm{total}} = \underbrace{\frac{B_{\mathrm{blk}}}{f_r}}_{L_{\mathrm{chunk}}} + \underbrace{\frac{B_{\mathrm{la}}}{f_r}}_{L_{\mathrm{lookahead}}} + \underbrace{\frac{\Delta_{\mathrm{ac}}}{f_r}}_{L_{\mathrm{delay}}} + L_{\mathrm{compute}}, \qquad U_{\mathrm{Code2Wav}} = (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920 \tag{3-32}$$

核算式 (3-32) 时须区分**编码端实时采集**与**解码端自回归生成**：编码端（如 Mimi）必须按物理时钟等齐 $B_{\mathrm{blk}}/f_r = 80\ \mathrm{ms}$ 采样；解码端（TTS / Talker）生成 token 远快于实时（$\mathrm{RTF}\ll 1$），等待 $B_{\mathrm{blk}}+B_{\mathrm{la}}$ 个输出 token 消耗的是 LM 计算时间而非整段音频时长。

这解释了为何 Qwen3-TTS-12Hz 实测首包为 `93 ms` LM TTFP 加 `4 ms` 解码（`97 ms`），而 CosyVoice 2 实测约 `150 ms`：图 19 对应 2 token 前瞻 `40+80+30=150 ms`，`E03-16` 另测 3 token 前瞻 `40+120=160 ms` 算法口径。

读图 19 前先明确右图两个高频术语：**NFE（神经函数评估次数）**指扩散/流匹配求解 ODE 时必须连续前向运行神经网络的步数（例如默认 $10$ 步 Euler 积分即 $\mathrm{NFE} = 10$）；**CFG（无分类器引导）**为提升生成清晰度，每步 ODE 需把“有条件 + 无条件”两路同时前向一次再外推，令单步算力直接翻倍（详见第 5、8 章）。

![图19 因果直解与滑窗 DiT 首包延迟分解以及 NFE 步数与 CFG 计算放大倍数](../figures/fig19_ch03_causal_vs_dit_latency.png)

**三步读懂图 19**（对照 `E03-16` 核算口径）：

1. **先看左图 (a) 的 `200 ms` 蓝色竖虚线（人类自然对话阈值）**：`Qwen3-TTS-12Hz Code2Wav` 的实测首包与图中的示意预算恰好同为 97 ms。图中取 80 ms 缓冲和 17 ms 计算。实测首包由 LM TTFP `93 ms` 与解码 `4 ms` 组成（0.6B 实测，1.7B 为 `101 ms`）；`CosyVoice 2 Chunk OT-CFM`（`≈150 ms`；3 token 前瞻为 $160\ \mathrm{ms}$）与 `Mimi + Moshi`（$160\ \mathrm{ms}$ 理论 / $200\ \mathrm{ms}$ 实测）均守住或逼近 200 ms 红线。延迟拆解的单一权威见第 14 章，本节只给该模型的实测值。
2. **核对 Qwen2.5-Omni 滑窗 DiT 的时钟**：首块需等 `24` 帧当前块加 `24` 帧前瞻块（共 48 帧）。HF DiT 实现通过 `repeats=2` 将 $25\ \mathrm{Hz}$ Talker token 展开为 **$50\ \mathrm{Hz}$** 梅尔帧，48 帧窗口严格对应 $48 \times 20 = 960\ \mathrm{ms}$ 缓冲，加上约 $80\ \mathrm{ms}$ ODE 计算后首包合计约 **`1,040 ms`**，大窗前瞻仍把延迟推至秒级。
3. **再看右图 (b) 的算力斜率对比**：底部绿色点划线（单步因果卷积 Code2Wav / Mimi）无视 ODE 步数，算力恒定为 **`1×`**；滑窗 DiT 则按“固定 `0.55×` BigVGAN 声码开销 + 逐 step ODE 开销”累加，在默认 10 步 Euler 竖虚线处，带 CFG 达 $0.55 + 1.65 \times 10 = \mathbf{17.05\times}$（红实线，图面标约 `17×`），单路无 CFG 亦达 $0.55 + 0.85 \times 10 = \mathbf{9.05\times}$。

> **⚠️ 多麦克风远场相位坍塌前向警示（单声道 Codec → 第 18 章空间阵列桥接）**
> 本章所有离散神经编解码器（EnCodec、DAC、Mimi、Qwen-TTS-Tokenizer）均为**单声道幅度/感知重构**设计：若在多麦克风波束形成之前对各通道独立运行 RVQ 量化与声码器，逐通道独立相位抖动会彻底摧毁通道间相位差与一阶全景声（FOA）有功声强矢量（详见 [第 18 章 §18.2 与图 70](18_spatial-array-enhancement-bridge.md#sec-18-2)）。多麦远场硬件务必遵循“先线性波束形成 + 观测回混，后入单声道神经编码器”的物理顺序。

<a id="omni-mini-2"></a>

> **🔧 Omni-Mini 零 GPU 贯通站 2 / 9（Day 4 · 残差矢量量化 RVQ 与码率账本）**
> 承接 [站 1b](02_acoustic-frontends-ssl.md#omni-mini-1b)，先在免安装浏览器实验室 [Lab 01](../assets/readme/lab/lab01_mel_rvq_codec.html) 试听码本深度对音色的影响，再亲手实现多层残差量化循环与比特率核算。
>
> - **一键核验参考解**：`python3 -m codes.chapters.ch03.chapter03_experiments --exercise E03-08` 与 `--exercise E03-11`
> - **零泄露动手填空**：补全 `codes/chapters/ch03/student/stubs.py` 中的 `todo_e03_08_rvq_loop` 与 `todo_e03_11_codec_bitrate_bps`，执行 `--mode student --check-student`。
> - **下一站衔接**：有了离散声学 token 后，前往 [第 4 章 · 站 3](04_asr-translation-speaker.md#omni-mini-3) 打通单流“怎么听（CTC 听写）”。

---

<a name="sec-3-6"></a>

## 3.6 失效边界、编解码器选型与 20 道练习（E03-01 ～ E03-20）

<a name="sec-3-6-1"></a>

### 3.6.1 域外伪影探针与全章失效边界总账

音频评测须同步核查低码率编解码器在域外声学信号（多声部音乐、强擦音、笑声与声调）上的退化。仅在干净朗读语音上训练并经语音自监督蒸馏的编解码器（如 Mimi、BigCodec、S3Tokenizer），其码本聚集在低频共振峰子空间，遇高频活跃域外样本易现和弦坍塌。定义域外信噪比跌落：

$$\Delta \mathrm{SNR}_{\mathrm{OOD}} = \mathrm{SNR}_{\mathrm{speech}} - \mathrm{SNR}_{\mathrm{OOD}} \tag{3-33}$$

在 `E03-17` 中，用低频前 4 维主导的语音数据训练 $K=16$ 码本，域内语音重建信噪比为 **`3.411 dB`**，高频活跃域外样本骤跌至 **`0.372 dB`**，系统性跌落 **`3.04 dB`**。下表收束全章六类机制的可证伪失效边界：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救 |
|---|---|---|---|
| **朴素 VQ + STE** | 低维小词表、平稳分布 | $V \ge 4096$ 漂移时缺 EMA/SimVQ/$\ell_2$ 归一易致利用率 $<25\%$，STE 忽略夹角偏差 | 改用 FSQ/BSQ，或配 SimVQ + Rotation Trick + EMA 重启 |
| **偶阶 FSQ 映射** | 任意整数刻度 $L_j \ge 2$ | 对偶数 $L_j$ 直接对 $u_j \in (-h_j, h_j)$ 取整再平移，开区间端点不可达会令每维丢失 $1$ 档刻度（如 $L_j=4$ 仅余 $3$ 档、$L_j=2$ 坍缩为单点） | 严格按式 (3-15) 先加 $h_j$ 平移再取整 |
| **串联 RVQ 蒸馏** | 兼顾语义与音质 | 首级偏重音素后，后级仍须补回声学细节，ABX 误差与同组 MUSHRA 呈拉锯 | 改用 Mimi 并行 Split-RVQ 或双流融合（DualCodec / X-Codec 2.0） |
| **Mimi 跨表横比** | 同码率、同 token 速率 | 混比 Mimi 6/8/16 层截断（$0.83 / 1.10 / 2.20\ \mathrm{kbps}$）制造 $+0.89$ PESQ 假象 | 锁定同码率与同码本层数后再横比 |
| **纯语音码本泛化** | 干净朗读或对话人声 | 纯语音蒸馏码本覆盖不到高频子空间，遇多声部音乐/音效现和弦坍塌（`E03-17`） | 通用音频选用 DAC 44.1k、APCodec 48k、SemantiCodec 或 DashengTokenizer |
| **非因果声码硬切** | 离线全句合成 | 非因果 HiFi-GAN/BigVGAN 直接硬切流式输出，块边界爆发数十倍咔哒声 | 换用因果环形缓存（Code2Wav / Mimi）或补加互补 Hann OLA |

<a name="sec-3-6-2"></a>

### 3.6.2 工程选型矩阵：六类生产场景推荐起点

结合延迟预算、声学域与开源合规边界（锁表见 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)，详表见第 15 章），下表给出六类典型场景的选型起点：

| 业务场景 | 推荐编解码器 / Tokenizer | 推荐声码器 / 解码方式 | 帧率 / 码率 / 延迟 | 核心权衡依据 |
|---|---|---|---|---|
| **超低延迟全双工对话** | **MOSS-Audio-Tokenizer** / **Mimi（8/16-cb）** / **Qwen-TTS-12Hz** | 内置因果解码器 / **Code2Wav** | 12.5 Hz · 1.1～2.2 kbps · 80～97 ms | 严格因果环形缓存零前瞻，首帧即播无咔哒（第 6、9 章） |
| **零样本高表现力 TTS** | **S3Tokenizer（$3^8$）** / **Qwen-TTS-12Hz** / **LongCat-Audio-Codec** | **CosyVoice 2/3 OT-CFM + HiFTNet** / **Code2Wav** | 12.5～25 Hz · 0.32～2.2 kbps · 97～150 ms | 语义纯净易克隆，或以 16-cb MTP 免去大窗 ODE（第 5 章） |
| **最小改动适配文本 LLM** | **NeuCodec（Apache-2.0）** / **X-Codec 2.0（$4^8$）** | 内置单流解码器 / **Vocos** | 25～50 Hz · 0.40～0.80 kbps | 单码本零坍缩，直接扩词表可训；商用优先选洁净数据的 NeuCodec |
| **极低带宽通信 / 归档** | **FocalCodec（BSQ）** / **TaDiCodec** / **ZipCodec** | 因果球面解码（ZipCodec）或扩散 | 6.25～12.5 Hz · 0.0875～0.80 kbps | 极致压缩；需接受 $\ge 160\ \mathrm{ms}$ 帧延迟或相位放宽 |
| **音乐与通用音效生成** | **DAC（44.1k）** / **Oobleck VAE** / **Higgs v2** / **FlowDec（48k）** | **BigVGAN v2** / **Vocos** / **CFM 后置滤波** | 25～150 Hz · 2.0～8.0 kbps 或连续 | 保全全频泛音与多声部相位，避开语音盲区（第 8 章） |
| **长篇有声书 / 高吞吐离线** | **FlexiCodec（VFR）** / **U-Codec（5 Hz）** / **Acoustic BPE** | 离线批处理或流式 OLA 声码器 | 3～6.25 Hz 动态或合并 | 显著压低长上下文二次算力，不追求亚百毫秒互动 |

<a name="sec-3-6-3"></a>

### 3.6.3 20 道零 GPU 练习与参考解答（`E03-01` ～ `E03-20`）

全部 20 道确定性实验（`seed = 202603`，耗时 $< 0.3\ \mathrm{s}$）算法核位于 [`vq_rvq_fsq.py`](../codes/chapters/ch03/core/vq_rvq_fsq.py)、[`vocoder_gan_flow.py`](../codes/chapters/ch03/core/vocoder_gan_flow.py) 与 [`tonal_pitch_collapse.py`](../codes/chapters/ch03/core/tonal_pitch_collapse.py)，统一入口见 [`chapter03_experiments.py`](../codes/chapters/ch03/chapter03_experiments.py)。在仓库根目录运行：

```bash
.venv/bin/python -m codes.chapters.ch03.chapter03_experiments
.venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio --check
```

以下 $20$ 道练习按**四阶渐进路线**编排，建议先独立思考与手算 2 分钟，再展开提示与参考答案核对：

| 练习层级 | 涵盖题号 | 核心训练主题 | 建议方式 |
|---|---|---|---|
| **第 1 阶 · 损失与梯度入门** | [E03-01](#e03-01)～[E03-06](#e03-06) | MR-STFT、GAN Hinge/FM、STE、EMA 重启、SimVQ 与 Rotation Trick | 手算推导 + CPU 校验 |
| **第 2 阶 · 量化器家族剖析** | [E03-07](#e03-07)～[E03-09](#e03-09) | DAC 球面恒等、8 级 RVQ 衰减与截断、FSQ/LFQ/BSQ 隐式量化 | 公式手算 + Lab 1 联动 |
| **第 3 阶 · 解耦与低帧率算术** | [E03-10](#e03-10)～[E03-12](#e03-12)、[E03-19](#e03-19)～[E03-20](#e03-20) | Mimi Split-RVQ 与蒸馏、三档码率陷阱、超低/变帧率与声学 BPE | 指标核对 + 脚本实测 |
| **第 4 阶 · 流式声码与闭环** | [E03-13](#e03-13)～[E03-18](#e03-18) | 棋盘混叠与 Snake、因果缓存、互补 OLA、首包预算、域外跌落与总闭环 | 端到端工程验收 |

<a id="e03-01"></a>

#### E03-01：多分辨率 STFT 损失对相移与包络畸变的敏感度

**题目**（零 GPU 代码实验）：在 $f_s = 16\ \mathrm{kHz}$ 下生成长度 $2{,}048$ 采样点的双谐波参考信号 $y(t) = 0.6\sin(2\pi\cdot 220 t) + 0.3\sin(2\pi\cdot 880 t)$，构造纯相移信号（两谐波分别偏移 $+0.8$、$-1.1\ \mathrm{rad}$）与包络畸变信号（第二谐波改为 $0.12\sin(2\pi\cdot 1200 t)$）。按式 (3-1)～(3-2) 在三尺度 $(256, 64, 256)$、$(512, 128, 512)$、$(1024, 256, 1024)$ 上计算相同信号、纯相移与包络畸变下的谱收敛项和总 MR-STFT 损失。

<details>
<summary>💡 提示</summary>

1. 运行 `chapter03_experiments` 观察三组信号的 `sc`（谱收敛）与 `mag`（对数幅度）两项各自变化。
2. **易错点**：纯相移下谱收敛几乎为零，但总损失不为零（`0.349`），因为有限窗长截断会在极低能量基底上诱发微弱对数幅度抖动。

</details>

<details>
<summary>🔑 关键一步</summary>

- **相同信号与纯相移**：相同信号总损失严格为 **`0.0`**；纯相移的谱收敛项仅 **`0.0021`**，总损失 **`0.3490`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **包络畸变**：高频谐波位置与幅值改变后，谱收敛项跃升至 **`0.4814`**（放大逾 $200\times$），总 MR-STFT 损失升至 **`1.3313`**。

</details>

<a id="e03-02"></a>

#### E03-02：GAN Hinge 对抗目标与归一化特征匹配损失手算核验

**题目**（纯手算 + 核验）：设判别器对真实样本打分为 $[1.2, 0.8, 0.5, 1.5]$，对弱假样本为 $[-0.9, -0.4, -1.3, -0.2]$，对强假样本为 $[0.8, 0.9, 1.1, 0.7]$。另给两层特征图：第 1 层真值 $\begin{bmatrix}1.0 & -2.0\\ 0.5 & 1.5\end{bmatrix}$ 与生成 $\begin{bmatrix}0.9 & -1.8\\ 0.6 & 1.4\end{bmatrix}$，第 2 层真值 $[0.8, 0.2]$ 与生成 $[0.7, 0.3]$。按式 (3-3)～(3-4) 手算判别器 Hinge 损失、弱/强生成器 Codec Hinge 损失与两层平均归一化特征匹配损失。

<details>
<summary>💡 提示</summary>

1. Hinge 算子含 $\max(0, \cdot)$ 截断：判别器真样本超过 $+1$、假样本低于 $-1$ 时对应项归零。
2. **易错点**：特征匹配损失式 (3-4) 每一层要先拿该层 $L_1$ 误差除以该层真值 $L_1$ 范数，再跨层求平均，不要把两层分子分母混相加！

</details>

<details>
<summary>🔑 关键一步</summary>

- **Hinge 损失**：弱生成器下，真分支 $\operatorname{mean}([0, 0.2, 0.5, 0]) = 0.175$，假分支 $\operatorname{mean}([0.1, 0.6, 0, 0.8]) = 0.375$，合计判别器损失 **`0.55`**；Codec 生成器损失由弱假样本的 **`1.70`** 降至强假样本的 **`0.15`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **特征匹配损失**：第 1 层 $0.125 / 1.25 = 0.10$，第 2 层 $0.10 / 0.50 = 0.20$，跨两层平均得 **`0.15`**。

</details>

<a id="e03-03"></a>

#### E03-03：VQ-VAE 直通估计前向等价与承诺损失解析梯度验证

**题目**（纯手算 + 核验）：给定 $2 \times 2$ 编码潜态 $\mathbf{Z}_e = \begin{bmatrix}1.2 & -0.7\\ -0.8 & 0.9\end{bmatrix}$、三码字码本 $\mathbf{E} = \begin{bmatrix}1.0 & -1.0\\ -1.0 & 1.0\\ 0.0 & 0.0\end{bmatrix}$ 及 $\beta_{\mathrm{cmt}} = 0.25$。依据式 (3-5)，求最近邻索引、直通替代与 $\mathbf{Z}_q$ 的前向最大偏差、码本损失，并用中心有限差分（$\epsilon = 10^{-6}$）核验 $z_{e,0,0}$ 的承诺损失解析梯度。

<details>
<summary>💡 提示</summary>

1. 算每帧到 3 个码字的欧氏平方距离，挑最小者；按全张量均值口径，记得分母除以 $TD = 2 \times 2 = 4$。
2. 承诺损失对 $z_{e,0,0}$ 求导记得带上系数 $2\beta_{\mathrm{cmt}} / (TD)$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **最近邻与前向等价**：第 0 帧距码字 0 平方距离 $0.13$ 最小，第 1 帧距码字 1 平方距离 $0.05$ 最小，索引为 **`[0, 1]`**；前向直通替代最大偏差为 **`0.0`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **损失与梯度**：码本损失 $(0.13 + 0.05)/4 = \mathbf{0.045}$；解析偏导 $\frac{2\times 0.25}{4}\times 0.2 = \mathbf{0.025}$，与有限差分偏差仅 **$2.75 \times 10^{-12}$**。

</details>

<a id="e03-04"></a>

#### E03-04：码本坍缩与 EMA 加死码过期重启机制修复

**题目**（零 GPU 代码实验）：设码本规模 $V = 32$、潜维 $D = 4$，训练批含 $160$ 帧零均值高斯特征（标准差 $0.5$），初始化时将 $28$ 个码字整体偏移 $+6.0$ 脱离流形。按式 (3-6)～(3-7)，对比朴素查找与执行 $4$ 轮 EMA 死码重启（$\gamma = 0.8$、阈值 $1.5$）前后的码本利用率、困惑度与累计重启次数。

<details>
<summary>💡 提示</summary>

1. $28$ 个码字被推到 $+6.0$ 远离原点后几乎不可能赢下任何最近邻竞争，只有剩下的 $4$ 个码字会被选中，初始利用率恰为 $4/32 = 12.5\%$。
2. 观察每轮死码重启如何把冷码字拉回活跃数据分布。

</details>

<details>
<summary>🔑 关键一步</summary>

- **初始坍缩**：仅 $4/32$ 活跃，利用率 **`0.125`**（$12.5\%$），有效困惑度 **`3.595`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **EMA 重启修复**：经 $4$ 轮迭代与累计 **$33$** 次死码重置后，利用率回满至 **`1.0`**（$100\%$），困惑度升至 **`29.021`**（逼近满熵 $32$）。

</details>

<a id="e03-05"></a>

#### E03-05：SimVQ 线性重参数化 $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$ 的全局耦合更新

**题目**（手算推导 + 零 GPU 核验）：取冻结随机基底 $\mathbf{C} \in \mathbb{R}^{16 \times 4}$ 与可学习矩阵 $\mathbf{W} \in \mathbb{R}^{4 \times 4}$（初始 $\mathbf{W} = \mathbf{I}_4$），按式 (3-8) 构造 $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$。当单个输入仅命中第 $0$ 号码字并执行一步学习率 $0.5$ 梯度下降时，对比直接 VQ 与 SimVQ 中发生移动的有效码字总数。

<details>
<summary>💡 提示</summary>

1. 看清式 (3-8) 的位移式 $\Delta\mathbf{C}_{\mathrm{eff}} = -\eta (\mathbf{C}\mathbf{C}^\top)\mathbf{G}_{\mathrm{eff}}$：只要 $\mathbf{C}$ 其余各行与第 $0$ 行内积非零，就会全部同步移动！
2. 设梯度非零。若只命中第 $0$ 行，只需该行与所有其他行正交，更新就局限于它自身。要对任意单行命中都保证孤立更新，才要求 $\mathbf{C}$ 的各行两两正交。单位阵是另一种尺寸下的示例，本题的 $16$ 个非零行向量在 $4$ 维空间里做不到两两正交。

</details>

<details>
<summary>🔑 关键一步</summary>

- **直接 VQ vs SimVQ**：直接 VQ 仅第 0 行有梯度，只移动 **`1`** 个码字；SimVQ 经共享线性矩阵 $\mathbf{W}$ 联动全部非正交基底，实测同步移动全部 **`16 / 16`** 个有效码字。

</details>

<details>
<summary>✅ 最终答案</summary>

- **物理启示**：SimVQ 仅添一层共享线性投影就把“单点孤立更新”变成“全体码本协同旋转缩放”，从代数结构上根治死码。

</details>

<a id="e03-06"></a>

#### E03-06：Rotation Trick 正交旋转等价性与反向梯度转角验证

**题目**（纯手算 + 核验）：按式 (3-9)～(3-10)，在第 $0$ 帧取 $\mathbf{z}_e = [2.0, 0.0, 0.0]^\top$、$\mathbf{z}_q = [0.0, 1.5, 0.0]^\top$、上游梯度 $\mathbf{g} = [1.0, 0.0, 0.0]^\top$。计算范数缩放系数 $\lambda_0$、旋转矩阵 $\mathbf{R}_0$ 的正交与前向误差，并手算传回编码器的梯度 $\nabla_{\mathbf{z}_e}\mathcal{L}$。

<details>
<summary>💡 提示</summary>

1. $\mathbf{z}_e$ 在 $+x$ 轴、$\mathbf{z}_q$ 在 $+y$ 轴，故 $\mathbf{R}_0$ 是把 $+x$ 逆时针转 $+90^\circ$ 到 $+y$ 的旋转矩阵。
2. **易错点**：反向公式用的是转置 $\mathbf{R}_0^\top$（顺时针转 $-90^\circ$），不要漏掉转置符号，否则方向会错成 $+y$ 而不是 $-y$！

</details>

<details>
<summary>🔑 关键一步</summary>

- **缩放与正交验证**：$\lambda_0 = 1.5 / 2.0 = \mathbf{0.75}$；正交误差与前向误差均为 **$4.44 \times 10^{-16}$**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **反传梯度**：$\mathbf{R}_0^\top [1, 0, 0]^\top = [0, -1, 0]^\top$，乘以 $\lambda_0$ 得 **`[0.0, -0.75, 0.0]^\top`**。

</details>

<a id="e03-07"></a>

#### E03-07：DAC 因子化 $\ell_2$ 归一化 VQ 的球面恒等与尺度不变性

**题目**（手算 + 零 GPU 核验）：构造 $24$ 帧 $16$ 维潜态，经 $\mathbf{W}_{\mathrm{in}} \in \mathbb{R}^{16 \times 8}$ 降维后，在 $8$ 维、词表 $32$ 的码本上执行 $\ell_2$ 单位球面归一化 VQ（式 3-13）。核验：（1）平方距离与 $2 - 2\langle\hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k\rangle$ 恒等式的最大误差；（2）将所有输入整体放大 $5\times$ 后，最近邻索引是否逐帧一致。

<details>
<summary>💡 提示</summary>

1. 展开 $\|\hat{\mathbf{u}} - \hat{\mathbf{e}}\|_2^2 = \|\hat{\mathbf{u}}\|_2^2 + \|\hat{\mathbf{e}}\|_2^2 - 2\langle\hat{\mathbf{u}}, \hat{\mathbf{e}}\rangle$，代入单位模长 $1$ 即可验证。
2. 对正标量 $c = 5$，归一化 $(c\mathbf{u}) / \|c\mathbf{u}\|_2$ 中 $c$ 上下约去。

</details>

<details>
<summary>🔑 关键一步</summary>

- **球面恒等与尺度不变**：实测全部 $24 \times 32$ 对的最大恒等偏差仅 **$8.88 \times 10^{-16}$**；输入整体放大 $5\times$ 后，$24$ 帧索引 **$100\%$ 严格一致**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **物理启示**：因子化低维投影加 $\ell_2$ 球面归一化使编码器免疫模长漂移，是 DAC 实现近满利用率的核心几何保障。

</details>

<a id="e03-08"></a>

#### E03-08：8 级 RVQ 残差信噪比递进、截断等价与轴序桥接

**题目**（零 GPU 代码实验）：对 $128$ 帧 $8$ 维高斯潜态训练 $8$ 级 RVQ（每级 $8$ 码字），按式 (3-12) 记录 $Q \in \{1, 2, 4, 8\}$ 级累积重构信噪比（$\mathrm{dB}$）。随后仅启用前 $Q_{\mathrm{drop}} = 4$ 级推理，验证重构 MSE 与全 8 级第 4 级是否相等；并将时间优先形状 $(128, 8)$ 转为码本优先布局。

<details>
<summary>💡 提示</summary>

1. 运行 `chapter03_experiments` 观察各向同性高斯特征的每级增益（约 $+2.2\ \mathrm{dB}$/级），并与图 14 真实相关语音的前两级暴涨对比。
2. 语言模型惯用 `(T, Q)`，而 EnCodec / Mimi 编解码器常输出 `(Q, T)`，对接时须显式转置。

</details>

<details>
<summary>🔑 关键一步</summary>

- **信噪比递进**：$Q = 1, 2, 4, 8$ 级累积 SNR 依次为 **`2.256`、`4.482`、`8.975`、`18.116 dB`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **截断等价与轴序**：前 4 级截断 MSE 与完整 8 级第 4 级之差 $< 10^{-12}$（严格一致）；转置为码本优先后形状为 **`(8, 128)`**。

</details>

<a id="e03-09"></a>

#### E03-09：隐式无查表量化器综合检验（FSQ、LFQ 与 BSQ 误差上界）

**题目**（手算 + 零 GPU 核验）：按式 (3-15)～(3-17) 完成四项检验：（1）求 S3Tokenizer $[3]^8$、X-Codec 2.0 $[4]^8$ 与 NeuCodec `[4]*8` 的隐式词表规模及 NeuCodec 在 $50\ \mathrm{Hz}$ 下的十进制码率；（2）检验 NeuCodec 混合进制往返误差；（3）在 $d = 13$ 维 $64$ 帧潜态上运行 BSQ，对比实测最大平方误差与理论上界 $2(1 - 1/\sqrt{d})$；（4）在 $d = 6, \gamma = 1.0$ 下验证 LFQ 均匀样本熵正则损失低于坍缩常数样本。

<details>
<summary>💡 提示</summary>

1. 第（1）问全靠手算：$3^8 = 6{,}561$，$4^8 = 2^{16} = 65{,}536$，每帧 $16\ \mathrm{bit}$ 乘以 $50\ \mathrm{Hz}$。
2. 第（3）问计算 $2(1 - 1/\sqrt{13}) \approx 2(1 - 0.27735)$；注意偶数刻度 $L_j = 4$ 务必先加半宽 $1.5$ 再取整。

</details>

<details>
<summary>🔑 关键一步</summary>

- **（1）–（2）FSQ 词表、码率与双射**：词表分别为 **`6,561`**、**`65,536`**、**`65,536`**；NeuCodec 码率 $50 \times 16 = \mathbf{800.0\ \mathrm{bps}}$；混合进制往返最大误差严格 **`0.0`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **（3）–（4）BSQ 上界与 LFQ 熵正则**：$d = 13$ 理论上界 **`1.4453`**，实测最大误差 **`0.665195`** 严格受控；LFQ 均匀分布因高批边缘熵使总惩罚显著低于常数坍缩输入。六维 LFQ 取幅度 2，遍历全部 64 种符号，再把全正向量重复 64 次。两组损失分别为 −3.6183 和约 0。混合进制 FSQ、16 维 LFQ 与 18 维 BSQ 另作扩展。

</details>

<a id="e03-10"></a>

#### E03-10：Mimi 注意力前十层、并行 Split-RVQ 解耦与 WavLM 余弦蒸馏

**题目**。在 24 kHz 下按式 (3-18) 追踪 Mimi。卷积参数 `(核宽, 步长, 膨胀率)` 先取 `(7,1,1)`，依次对步长 4、5、6、8 各接一对 `(3,1,1)` 与 `(2s,s,1)`，最后接 `(3,1,1)`。求注意力前的步长、帧率与局部感受野，以及注意力后再降采样两倍的总步长与帧率。另算两套对照，简化五层仅按步长 4、5、6、8、2 堆叠 `(2s,s,1)`，EnCodec 十层则把中间四级步长换成 2、4、5、8。

再按式 (3-19)～(3-20) 检验脚本中 64 帧八维潜态的并行 Split-RVQ，语义 1 级、声学 3 级，每级 8 码字，报告重构 MSE 与 WavLM 余弦损失。

<details>
<summary>💡 提示</summary>

1. 从 `R=S=1` 开始，每层先给 R 加上 `(k−1)S`，再把 S 乘以本层步长。前缀步长 `1, 4, 20, 120, 960` 仅对应简化五层对照。
2. Split-RVQ 重构 MSE 与蒸馏损失需运行 `chapter03_experiments` 核对（固定种子 `202603`）。

</details>

<details>
<summary>🔑 关键一步</summary>

- **Mimi 时空几何**：进入注意力前 10 层因果 SEANet 步长 $4\times 5\times 6\times 8 = 960$（$25\ \mathrm{Hz}$）、纯卷积局部感受野 **`4,280`** 采样点（**$178.33\ \mathrm{ms}$**）；后接 8 层 $10\ \mathrm{s}$ 因果滑窗注意力与 $s=2$ 下采样，总步长 **`1,920`** 点，输出帧率 **`12.5 Hz`**。简化五层步长 1920、跨度 4944；EnCodec 十层步长 320、跨度 1438。跨度单位均为采样点，两套对照均未计入滑窗注意力。

</details>

<details>
<summary>✅ 最终答案</summary>

- **Split-RVQ 与蒸馏指标**：脚本实测并行重构 MSE 为 **`0.196548`**，WavLM-L6 余弦蒸馏损失为 **`0.208828`**。

</details>

<a id="e03-11"></a>

#### E03-11：Mimi 三档码率评测陷阱与主流 Tokenizer 比特率算术

**题目**（纯手算 + 核验）：按十进制比特率口径（$1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$，式 3-11）核算四组多码本配置：Mimi 在 $12.5\ \mathrm{Hz}, V_q = 2{,}048$ 下启用 $6$、$8$、$16$ 码本，以及 Qwen3-TTS-12Hz（$12.5\ \mathrm{Hz}, 16 \times 2{,}048$）。

同时核算四套单流配置：Single-Codec（$24{,}000/1{,}024\ \mathrm{Hz}, V = 8{,}192$）、S3Tokenizer（$25\ \mathrm{Hz}, V = 3^8$）、FocalCodec（$12.5\ \mathrm{Hz}, V = 2^{13}$）与 TaDiCodec（$6.25\ \mathrm{Hz}, V = 2^{14}$）。

<details>
<summary>💡 提示</summary>

1. 先算每码本比特数 $\log_2 V_q$：$2048 \to 11$，$8192 \to 13$，$16384 \to 14$，$3^8 = 6561 \to 8\log_2 3 \approx 12.6797$。
2. **易错点**：音频通信比特率恒用十进制 $1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$，不是二进制 $1{,}024$！

</details>

<details>
<summary>🔑 关键一步</summary>

- **Mimi 三档与 Qwen3-TTS-12Hz**：Mimi 6/8/16-cb 依次为 **`0.825`、`1.10`、`2.20 kbps`**；Qwen3-TTS-12Hz 同样为 **`2.20 kbps`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **超低码率单流**：Single-Codec **`304.6875 bps`**；S3Tokenizer **`316.9925 bps`**；FocalCodec **`162.5 bps`**；TaDiCodec **`87.5 bps`**。以上按词表大小的对数计算理论载荷。S3 逐码整位打包要取 13 位，每秒 25 码即 325 bps，未含封包。另列的 Mimi 32 码本扩展为 4.40 kbps。

</details>

<a id="e03-12"></a>

#### E03-12：超低固定帧率物理延迟底线、变帧率合并与声学 BPE 压缩

**题目**（纯手算 + 核验）：（1）按式 (3-25) 求 $50$、$25$、$12.5$、$6.25$ 与 $5\ \mathrm{Hz}$ 的单帧物理延迟底线（$\mathrm{ms}$）；（2）对 $20$ 帧序列 `[0,0,0,0, 1, 2,2,2, 3, 4,4,4,4, 5,5, 0,0,0, 6, 7]` 按最大跨度 $4$ 合并相邻相同帧，求式 (3-26) 的 $\rho_{\mathrm{VFR}}$；（3）对 $14$ token 串 `[1,2,3, 1,2,3, 4, 1,2,3, 5, 1,2,3]` 合并高频对 `(1, 2)`，求 $\rho_{\mathrm{BPE}}$。

<details>
<summary>💡 提示</summary>

1. 单帧物理延迟底线即帧周期 $1000 / f_r\ \mathrm{ms}$。
2. 第（2）问按连续相同数字分段数出 9 组：`0×4, 1, 2×3, 3, 4×4, 5×2, 0×3, 6, 7`。

</details>

<details>
<summary>🔑 关键一步</summary>

- **（1）物理延迟底线**：依次为 **`20.0`、`40.0`、`80.0`、`160.0`、`200.0 ms`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **（2）–（3）压缩比**：VFR 缩为 $9$ 单元，$\rho_{\mathrm{VFR}} = 20 / 9 \approx \mathbf{2.2222\times}$；BPE 合并 $4$ 次 `(1, 2)` 后缩为 $10$ token，$\rho_{\mathrm{BPE}} = 14 / 10 = \mathbf{1.4\times}$。

</details>

<a id="e03-13"></a>

#### E03-13：转置卷积棋盘混叠与 BigVGAN Snake 周期激活单调性

**题目**（手算 + 零 GPU 核验）：（1）在 $N_{\mathrm{in}} = 8$、上采样步幅 $S = 2$ 下，按式 (3-27) 分别计算 $K = 5$ 与 $K = 4$ 的转置卷积输出重叠重数，比较内部最小/最大重数；（2）在 $[-2, 2]$ 的 $9$ 点等距网格上验证 $\alpha = 2.0$ 的 Snake 激活（式 3-28）零点值与单调递增性。

<details>
<summary>💡 提示</summary>

1. 画一排格点，把宽 $K$ 的区间从 $0, 2, 4, \dots$ 叠上去数每个点的覆盖次数，就能直观看到 $K \bmod S = 0$ 的整除法则。
2. 利用倍角公式 $\sin(2\alpha x) = 2\sin(\alpha x)\cos(\alpha x)$ 求导，立见 $1 + \sin(2\alpha x) \ge 0$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **（1）棋盘混叠**：$K = 5, S = 2$ 内部重数在 **`[2.0, 3.0]`** 锯齿跳变，注入周期伪影；$K = 4, S = 2$ 恒定为 **`[2.0, 2.0]`**，彻底平齐。

</details>

<details>
<summary>✅ 最终答案</summary>

- **（2）Snake 激活**：$f_2(0) = \mathbf{0.0}$，一阶导数 $1 + \sin(4x) \ge 0$ 处处非负，网格差分全为严格正值。

</details>

<a id="e03-14"></a>

#### E03-14：两层空洞因果 Conv1D 环形缓存等价性与流式 iSTFT 尾长

**题目**（手算 + 零 GPU 核验）：长度 $T = 40$、通道 $3$ 的特征流依次经过两层严格因果卷积：第 1 层 $(K_1 = 3, d_1 = 1)$，第 2 层 $(K_2 = 3, d_2 = 2)$。按式 (3-30) 求两层最小环形缓存帧数 $C_l = (K_l - 1)d_l$，并在按不等长分块 `[1, 3, 5, 7, 11, 13]` 流式推理后与离线全长比对最大偏差；再按式 (3-29) 求 $N_{\mathrm{fft}} = 1{,}024, H = 256$ 的流式 iSTFT 最小尾长。

<details>
<summary>💡 提示</summary>

1. 空洞率 $d_l$ 会把有效核宽拉长至 $(K_l - 1)d_l + 1$，所以历史缓存须乘以 $d_l$。
2. 流式 iSTFT 每步向前挪动 $H$ 点，窗内其余 $N_{\mathrm{fft}} - H$ 点要留到下一帧叠加。

</details>

<details>
<summary>🔑 关键一步</summary>

- **环形缓存与等价性**：两层缓存帧数分别为 **`2`** 与 **`4`**；不等长分块流式输出与离线因果全长最大偏差仅 **$4.44 \times 10^{-16}$**（机器零）。

</details>

<details>
<summary>✅ 最终答案</summary>

- **流式 iSTFT 尾长**：$L_{\mathrm{tail}} = 1{,}024 - 256 = \mathbf{768}$ 采样点（16 kHz 下 $48\ \mathrm{ms}$）。

</details>

<a id="e03-15"></a>

#### E03-15：块边界硬切 vs. 互补 Hann 窗 OLA 交叉淡化压制咔哒声

**题目**（零 GPU 代码实验）：在 $f_s = 16\ \mathrm{kHz}$ 下生成 $4$ 段幅值 $0.7$、$240\ \mathrm{Hz}$ 分块正弦波（步长 $640$ 点即 $40\ \mathrm{ms}$），奇数块注入 $0.75\ \mathrm{rad}$ 相位失配。使用 $128$ 点（$8\ \mathrm{ms}$）互补半 Hann 窗按式 (3-31) 执行 OLA 交叉淡化，核验互补窗和误差、硬切与 OLA 的最大接缝一阶差分及压制倍率。

<details>
<summary>💡 提示</summary>

1. 检查 $w_{\mathrm{out}}[n] = 1 - w_{\mathrm{in}}[n]$ 的逐点恒等性；运行 `chapter03_experiments` 观察硬切与 OLA 在接缝处的一阶差分峰值。
2. 记住代偿关系：重叠比例 $\rho$ 越大，接缝越平滑，但冗余算力 $\rho/(1-\rho)$ 也会同步增加。

</details>

<details>
<summary>🔑 关键一步</summary>

- **互补恒等**：$\max|w_{\mathrm{out}} + w_{\mathrm{in}} - 1| = \mathbf{0.0}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **咔哒压制**：硬切最大边界差分达 **`0.3435`**，经 $8\ \mathrm{ms}$ 互补 Hann OLA 降至 **`0.0677`**，咔哒幅度压低 **`5.08×`**。

</details>

<a id="e03-16"></a>

#### E03-16：流式声码器上采样链与四类旗舰系统首包延迟预算

**题目**（纯手算 + 核验）：按式 (3-32) 与 Qwen3-TTS 官方实测完成两组核算：（1）核对 Qwen3-Omni Code2Wav 上采样链 `(8,5,4,3)` 叠 `(2,2)` 与 Mimi `(2,8,6,5,4)` 的总倍率，验证均将 $12.5\ \mathrm{Hz}$ 恢复至 $24\ \mathrm{kHz}$。

（2）求四套系统首包或算法延迟：Mimi+Moshi 取 $12.5\ \mathrm{Hz}, B_{\mathrm{blk}}=1, B_{\mathrm{la}}=0, \Delta_{\mathrm{ac}}=1$；Code2Wav 取 0.6B 官方实测 $97\ \mathrm{ms}$（含 LM TTFP 93 ms 与解码 4 ms，1.7B 为 101 ms）；

另两套为 CosyVoice 2（$25\ \mathrm{Hz}, B_{\mathrm{blk}}=1, B_{\mathrm{la}}=3$）与 Qwen2.5-Omni 滑窗 DiT（$50\ \mathrm{Hz}$ 梅尔帧，$B_{\mathrm{blk}}=B_{\mathrm{la}}=24$），且 $L_{\mathrm{compute}}\approx 80\ \mathrm{ms}$。

<details>
<summary>💡 提示</summary>

1. 先把各自帧率换算成单帧时长：$12.5\ \mathrm{Hz} \to 80\ \mathrm{ms}$，$25\ \mathrm{Hz} \to 40\ \mathrm{ms}$，$50\ \mathrm{Hz} \to 20\ \mathrm{ms}$。
2. **易错点**：Qwen2.5-Omni 的 DiT 通过 `repeats=2` 将 $25\ \mathrm{Hz}$ Talker token 展开为 $50\ \mathrm{Hz}$ 梅尔帧，48 帧窗口严格对应 $48 \times 20 + 80 = 1{,}040\ \mathrm{ms}$。

</details>

<details>
<summary>🔑 关键一步</summary>

- **（1）上采样乘积**：Code2Wav $480 \times 4 = \mathbf{1{,}920}$，Mimi $2\times 8\times 6\times 5\times 4 = \mathbf{1{,}920}$，乘以 $12.5\ \mathrm{Hz}$ 均得 $24\ \mathrm{kHz}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **（2）首包延迟账本**：Code2Wav（0.6B 实测）**`97.0 ms`**（LM TTFP `93.0 ms` + 解码 `4.0 ms`；1.7B 为 `101.0 ms`）；Mimi+Moshi 算法延迟 **`160.0 ms`**；CosyVoice 2 算法延迟 **`160.0 ms`**；Qwen2.5-Omni 滑窗 DiT（50 Hz 梅尔帧，含 80 ms ODE）**`1,040.0 ms`**。

</details>

<a id="e03-17"></a>

#### E03-17：域外伪影探针——语音码本在音乐与强擦音上的失真跌落

**题目**（零 GPU 代码实验）：在 $8$ 维合成潜空间中，令语音训练集能量集中于低频前 $4$ 维（标准差 $1.2$，后 $4$ 维 $0.1$）并拟合 $16$ 码字码本；再构造域内语音与域外音乐/强擦音测试集（后 $4$ 维标准差升至 $1.5$，前 $4$ 维 $0.8$）。按式 (3-33) 求域内与域外量化信噪比及跌落值 $\Delta\mathrm{SNR}_{\mathrm{OOD}}$。

<details>
<summary>💡 提示</summary>

1. 训练码本全部 16 个质心都被吸引到前 4 维构成的低维子空间里，后 4 维坐标几乎全为 $0$。
2. 当域外样本激活后 4 维能量时，量化误差几乎等于后 4 维全部能量，导致 SNR 断崖式下跌。

</details>

<details>
<summary>🔑 关键一步</summary>

- **域内 vs 域外 SNR**：域内语音达 **`3.411 dB`**，高频活跃域外样本骤跌至 **`0.372 dB`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **域外跌落**：$\Delta\mathrm{SNR}_{\mathrm{OOD}} = 3.411 - 0.372 = \mathbf{3.04\ \mathrm{dB}}$。

</details>

<a id="e03-18"></a>

#### E03-18：全章端到端综合闭环校验

**题目**（零 GPU 综合验收实验，请运行 `chapter03_experiments`）：将本章五大核心模块串联回归，逐项核对五道健康门槛：（1）Mimi 风格 Split-RVQ 在 $64 \times 8$ 正交潜态上的重构 MSE；（2）$6$ 维 FSQ $[4]^6$（词表 $4{,}096$）在 $64$ 帧潜态上的活跃码字数；（3）两层空洞因果卷积环形缓存不等长流式与离线最大偏差；（4）互补 Hann OLA 与硬切的接缝咔哒比；（5）$12.5\ \mathrm{Hz}$ 严格因果 Code2Wav 的首包延迟。

<details>
<summary>💡 提示</summary>

1. 本题汇集全章五条核心验收红线：语义声学解耦、零坍缩利用、流式比特等价、无咔哒接缝与亚百毫秒首包。
2. 注意本题 OLA 测试信号的咔哒比定义是“接缝峰值差分 / 内部中位差分”，因此数值（`7.281 → 1.469`）与 `E03-15` 的绝对差分值（`0.3435 → 0.0677`）量纲不同。

</details>

<details>
<summary>🔑 关键一步</summary>

- **离散量化健康度**：Split-RVQ 重构 MSE **`0.196548`**；$6$ 维 FSQ 在 $64$ 帧中自然激活 **`63`** 个互异码字，零坍缩。

</details>

<details>
<summary>✅ 最终答案</summary>

- **流式还原与延迟闭环**：环形缓存最大偏差 **`4.44 × 10⁻¹⁶`**；互补 Hann OLA 将接缝咔哒比从硬切 **`7.281`** 压低至 **`1.469`**；严格因果 Code2Wav 首包延迟锁定 **`97.0 ms`**（按 80 ms 帧周期 + 17 ms 计算示意预算）。

</details>

<a id="e03-19"></a>

#### E03-19：普通话四声基频轮廓正交多项式刻画与跨说话人半音移调不变性

**题目**（零 GPU 手算与代码实验）：在 $40$ 帧时长内按式 (3-22) 合成赵元任五度标调 `55`（阴平，恒为 $+7.0\ \mathrm{st}$）、`35`（阳平）、`214`（上声）与 `51`（去声）基频轮廓，分别设定男声参考基频 $f_{\mathrm{ref}} = 130\ \mathrm{Hz}$ 与女声参考基频 $f_{\mathrm{ref}} = 230\ \mathrm{Hz}$。求四声正交多项式签名 $(c_0, c_1, c_2)$、男女声阴平绝对赫兹频率及跨说话人重投影回半音域的最大绝对偏差。

<details>
<summary>💡 提示</summary>

1. 由式 (3-22) 反解 $f_0 = f_{\mathrm{ref}}\cdot 2^{p_{\mathrm{st}}/12}$，代入 $+7.0\ \mathrm{st}$ 即可手算男女声绝对频率。
2. **易错点**：线性赫兹域近 $150\ \mathrm{Hz}$ 的男女音域差只是乘法常数 $230/130$，经 $\log_2(f_0/f_{\mathrm{ref}})$ 归一化后精确相消。

</details>

<details>
<summary>🔑 关键一步</summary>

- **正交矩签名**：阴平高平 $c_0 = \mathbf{+7.0000\ \mathrm{st}}$；阳平上扬 $c_1 = \mathbf{+5.5953\ \mathrm{st}}$；上声凹谷二阶曲率 $c_2 = \mathbf{+16.0000\ \mathrm{st}}$；去声陡降 $c_1 = \mathbf{-10.0132\ \mathrm{st}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **绝对基频与不变性**：男声阴平 $130 \times 2^{7/12} \approx \mathbf{194.78\ \mathrm{Hz}}$，女声阴平 $\mathbf{344.61\ \mathrm{Hz}}$；重投影回相对半音域的最大偏差仅 **`3.55 × 10⁻¹⁵ st`**（机器零）。

</details>

<a id="e03-20"></a>

#### E03-20：极低码率语义量化声调坍塌 vs. ToneUnit FSQ 与残差基频码本恢复

**题目**（零 GPU 代码实验）：在 $120$ 条混入强共振峰音色干扰的普通话四声样本（每声调 $30$ 条）上，按式 (3-23)～(3-24) 对比三种离散化架构：（1）$4$ 簇粗语义 K-means（基频隐式权重 $w_{f_0} = 0.05$）；（2）`ToneUnit` $5 \times 5 \times 5$ 有界 FSQ；（3）叠加 $16$ 码字残差基频 VQ。比较三者的 $f_0$ 重建 RMSE（半音与音分）及四声分类准确率。

<details>
<summary>💡 提示</summary>

1. 式 (3-23) 中 $w_{f_0}^2 = 0.0025$ 令基频项在欧氏距离中不足万分之四，单码本中心被音段共振峰完全垄断。
2. 注意单位换算：$1\ \mathrm{st} = 100\text{¢}$（图 80(b) 右轴以音分 $\text{¢}$ 标注）。

</details>

<details>
<summary>🔑 关键一步</summary>

- **粗语义单码本坍塌**：仅保留 **`2.40%`** 的 $f_0$ 方差，重建 RMSE 高达 **`3.5378 st`（`353.8¢`）**，四声准确率跌至随机水平 **`23.33%`**。

</details>

<details>
<summary>✅ 最终答案</summary>

- **显式保调恢复**：`ToneUnit` $5\times 5\times 5$ FSQ 将 RMSE 压至 **`1.4773 st`（`147.7¢`）**、准确率跃升至 **`100.0%`**；叠加 $16$ 码字残差基频 VQ 进一步将 RMSE 降至 **`0.4768 st`（`47.7¢`）**（误差缩减逾 $7.4\times$），证明中文与东亚声调语音产品必须避开无声调监督的极低码率单流语义 Tokenizer。

</details>

---

## 原始资料与延伸阅读

1. **量化与梯度稳定化**：van den Oord, A. et al. (2017), *VQ-VAE* (`arXiv:1711.00937`); Esser, P. et al. (2020), *VQGAN* (`arXiv:2012.09841`); Yu, J. et al. (2021), *ViT-VQGAN* (`arXiv:2110.04627`); Mentzer, F. et al. (2023), *FSQ* (`arXiv:2309.15505`); Yu, L. et al. (2023), *LFQ / MAGVIT-v2* (`arXiv:2310.05737`); Zhao, Y. et al. (2024), *BSQ* (`arXiv:2406.07548`); Fifty, C. et al. (2024), *Rotation Trick* (`arXiv:2410.06424`); Zhu, Y. et al. (2024), *SimVQ* (`arXiv:2411.02038`); Shi, F. et al. (2024), *IBQ* (`arXiv:2412.02692`).
2. **声学编解码器谱系**：SoundStream (`arXiv:2107.03312`); EnCodec (`arXiv:2210.13438`); HiFi-Codec (`arXiv:2305.02765`); DAC (`arXiv:2306.06546`); APCodec / APCodec+ (`arXiv:2402.10533`, `2410.22807`); Single-Codec (`arXiv:2406.07422`); Evans, Z. et al. (2024), *Stable Audio Open* (`arXiv:2407.14358`); WavTokenizer (`arXiv:2408.16532`); Xin, D. et al. (2024), *BigCodec* (`arXiv:2409.05377`); Casanova, E. et al. (2024), *LFSC* (`arXiv:2409.12117`); SNAC (`arXiv:2410.14411`); Stable Codec (`arXiv:2411.19842`); Welker, S. et al. (2025), *FlowDec* (`arXiv:2503.01485`); Julian, H. et al. (2025), *Finite Scalar Quantization Enables Redundant and Transmission-Robust Neural Audio Compression at Low Bit-rates (NeuCodec)* (`arXiv:2509.09550`).
3. **语义-声学解耦、统一 Tokenizer 与基准**：Borsos, Z. et al. (2022/2023), *AudioLM & SoundStorm* (`arXiv:2209.03143`, `2305.09636`); SpeechTokenizer (`arXiv:2308.16692`); Wu, H. et al. (2024), *Codec-SUPERB* (`arXiv:2402.13071`); Ju, Z. et al. (2024), *NaturalSpeech 3 / FACodec* (`arXiv:2403.03100`); SemantiCodec (`arXiv:2405.00233`); Mousavi, P. et al. (2024), *DASB* (`arXiv:2406.14294`); CosyVoice 1/2/3 & S3 Tokenizer (`arXiv:2407.05407`, `2412.10117`, `2505.17589`); Ye, Z. et al. (2024/2025), *X-Codec 1.0 & 2.0* (`arXiv:2408.17175`, `2502.04128`); Zolkepli, H. (2026), *Improving X-Codec-2.0 for Multi-Lingual Speech* (`arXiv:2601.20185`); Moshi & Mimi (`arXiv:2410.00037`); GLM-4-Voice (`arXiv:2412.02612`); Spark-TTS / BiCodec (`arXiv:2503.01710`); Kimi-Audio (`arXiv:2504.18425`); DualCodec (`arXiv:2505.13000`); Gong, Y. et al. (2025), *XY-Tokenizer* (`arXiv:2506.23325`); Xie, K. et al. (2025), *FireRedTTS-2* (`arXiv:2509.02020`); Qwen3-Omni & Qwen3-TTS-12Hz (`arXiv:2509.17765`, `2601.15621`); Zhao, X. et al. (2025), *LongCat-Audio-Codec* (`arXiv:2510.15227`); Yan, C. et al. (2025), *Ming-UniAudio / MingTok-Audio* (`arXiv:2511.05516`); Gong, Y. et al. (2026), *MOSS-Audio-Tokenizer* (`arXiv:2602.10934`); DashengTokenizer (`arXiv:2602.23765`).
4. **超低帧率、变帧率与声学 BPE**：Acoustic BPE (`arXiv:2310.14580`, `2407.03892`); FocalCodec / Stream / ZipCodec (`arXiv:2502.04465`, `2509.16195`, `2609.11642`); TASTE / Streaming / TASTE2 (`arXiv:2504.07053`, `2603.12350`, `2609.08956`); TaDiCodec (`arXiv:2508.16790`); VARSTok (`arXiv:2509.04685`); FlexiCodec (`arXiv:2510.00981`); U-Codec (`arXiv:2510.16718`); DyCAST (`arXiv:2601.23174`); LLM-Codec (`arXiv:2604.17852`).
5. **神经声码器与流式还原**：HiFi-GAN (`arXiv:2010.05646`); BigVGAN (`arXiv:2206.04658`); Vocos (`arXiv:2306.00814`); HiFTNet (`arXiv:2309.09493`); APNet2 (`arXiv:2311.11545`); Qwen2.5-Omni Sliding-Window DiT (`arXiv:2503.20215`).
6. **声调语言量化坍塌与保调分词**：Shen, G. et al. (2024), *Encoding of Lexical Tone in Self-Supervised Models of Spoken Language* (`arXiv:2403.16865`); Tao, D. et al. (2024), *ToneUnit: A Speech Discretization Approach for Tonal Language Speech Synthesis* (`arXiv:2406.08989`); Osakuade, O. & King, S. (2026), *Lexical Tone is Hard to Quantize: Probing Discrete Speech Units in Mandarin and Yorùbá* (`arXiv:2604.07467`).
