# 第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器

🌐 **简体中文** ｜ [English](../chapters_en/03_neural-codecs-tokenizers.md)

> **阅读耗时预估**：零基础精读约 **40～50 分钟**；熟悉 Transformer 的工程师按下方差分通道速读约 **18 分钟**。
>
> **LLM 工程师快速差分通道**：如果你已熟悉文本 Tokenizer 与自回归解码，本章与文本世界真正不同的核心只有三点：① **音频没有无损 BPE 字典**（§3.1–§3.2：连续潜特征查表不可导，需用 STE 传梯、RVQ 残差接力或无死码 FSQ 网格）；② **语义与声学必须解耦且护住声调**（§3.3：粗语义量化会把普通话四声压平，并行 Split-RVQ 与 VQ+FSQ 混合才不互打）；③ **为什么全模态工业界收敛为“输入连续编码 + 输出离散 Token”的不对称架构**（§3.3.2 决策卡），以及因果环形缓存如何把首包压进 `100 ms`（§3.5）。
>
> **前置与动手入口**：本章承接[第 2 章](02_acoustic-frontends-ssl.md)听觉前端，配套两套 10 秒可听微玩具——`.venv/bin/python scripts/omni_lab.py toy 02`（听 RVQ `Q=1` 金属电音与 `160 ms` 硬切喀哒声）与 `omni_lab.py toy 03`（听普通话四声基频压平），默认均基于 Audio Pack v2 现代干声 [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) 及真实四声母源，并可联动 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html) 与 [HB-01 §1](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-1)。多码本自回归排布见[第 6 章](06_multistream-omni-architectures.md)，连续无 Tokenizer 主干见[第 17 章](17_continuous-and-diffusion-audio-lm.md)。

每秒 `24,000` 个采样点的连续声波没法交给纯离散词表“边听边说”。**神经音频编解码器（Neural Audio Codec）**架起双向压缩桥：编码器把 `2.0 s · 24 kHz` 波形 `(1, 48000)` 按 `1,920×` 因果下采样压成 `25` 帧连续潜特征 `(1, 25, 512)`（每帧 `80 ms`），量化为整数矩阵 `(1, 25, Q)`；解码器或声码器再在数十毫秒内无咔哒还原回 `(1, 48000)` 声波。

### 本章核心符号速查

| 符号 | 含义与工程角色 | 常见维度 / 单位 |
|---|---|---|
| $f_s,\; f_r,\; S$ | 波形采样率、离散 token 帧率与总下采样步幅（$f_r = f_s / S$） | `Hz`、`Hz`、正整数 |
| $Q,\; V_q,\; R$ | 码本层数、第 $q$ 层词表大小与十进制比特率（$1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$） | 整数、整数、`bps / kbps` |
| $\mathbf{z}_{e,t},\; \mathbf{z}_{q,t},\; \mathbf{e}_{q,k}$ | 第 $t$ 帧编码器输出、量化向量与第 $q$ 层第 $k$ 号码字 | $\mathbb{R}^{D}$ |
| $\operatorname{sg}[\cdot],\; \beta_{\mathrm{cmt}}$ | 停止梯度算子（前向恒等、反向零梯度）与承诺损失权重 | 算子、标量（常用 `0.25`） |
| $D_{\mathrm{fsq}},\; L_j,\; h_j,\; d_j$ | FSQ 瓶颈维数、第 $j$ 维档数、半跨度 $(L_j-1)/2$ 与取整坐标 | 正整数、整数、半整数 |
| $K_l,\; d_l,\; C_l,\; B_{\mathrm{blk}},\; B_{\mathrm{la}}$ | 卷积核宽、空洞率、因果环形缓存帧数、流式块长与前瞻帧数 | 采样 / 帧数 |

---

<a name="sec-3-1"></a>

## 3.1 重建损失与量化梯度：如何把连续潜特征稳定映射为整数

端到端训通“波形 $\to$ 潜特征 $\to$ 整数 $\to$ 波形”要过两关：第一，时域均方误差会被微小相位偏移击垮，须用频域多尺度幅度损失配对抗判别器守住听感；第二，最近邻查表处处导数为零，须借直通估计器与码本约束打通反向传播。

<a name="sec-3-1-1"></a>

### 3.1.1 多分辨率 STFT 损失：兼顾大能量基音与微弱高频擦音

把纯正弦波平移半周期变成反相波形，人耳听感几乎不变，时域平方差却暴涨为原能量的 `4` 倍。因此工程上在 $M$ 组兼顾短窗（锁瞬态）与长窗（锁谐波）的 STFT 幅度谱上构造**多分辨率 STFT 损失（MR-STFT）**，把**线性谱收敛项**与**对数幅度 $L_1$ 项**配对捆绑：响亮基音由线性项托底，微弱高频擦音由对数项放大相对失真。

> **15 秒整数心算**：设真实两频点幅度谱为 `[10, 2]`（强基音配弱擦音），重建谱把擦音漏掉一半变成 `[10, 1]`。线性谱收敛项只差 `1 / 10.2 ≈ 0.10`；换到对数幅度项，高频差 $|\ln 2 - \ln 1| = \ln 2 \approx \mathbf{0.69}$，两点均值达 **`0.35`**，把微弱高频漏失放大了数倍（需要听高频擦音塌陷时，可对照 Audio Pack v2 密集擦音干声 [`broadcast_sibilant_zh.wav`](../assets/audio/v2/scenes/broadcast_sibilant_zh.wav)）。

$$
\begin{aligned}
\mathcal{L}_{\mathrm{sc}}^{(m)} &= \frac{\|\mathbf{S}_m - \hat{\mathbf{S}}_m\|_{F}}{\|\mathbf{S}_m\|_{F} + \varepsilon}, \\
\mathcal{L}_{\mathrm{mag}}^{(m)} &= \frac{1}{N_m}\left\|\ln(\mathbf{S}_m + \varepsilon) - \ln(\hat{\mathbf{S}}_m + \varepsilon)\right\|_{1}
\end{aligned} \tag{3-1}
$$

> **符号速译**：$\mathbf{S}_m, \hat{\mathbf{S}}_m$ 为第 $m$ 组窗长下真/重建幅度谱；$\|\cdot\|_F$ 为矩阵所有元素差值平方累加再开方；$N_m$ 为时频网格总数；$\varepsilon = 10^{-7}$ 防除零与对数溢出。跨 $M$ 组窗长取均值便得到总损失 $\mathcal{L}_{\mathrm{MR\text{-}STFT}}$（见下方折叠式 3-2）。`E03-01` 验证：纯相移下谱收敛项仅 `0.002`，高频包络畸变时跃至 `0.48`。

<a name="sec-3-1-2"></a>

### 3.1.2 对抗判别器与梯度平衡：消除低码率金属嗡鸣

仅靠幅度谱会丢掉频点间相位耦合，在 `1～3 kbps` 低码率下容易听出金属嗡鸣。工业编解码器引入三类互补判别器联手打假：**多周期判别器（MPD）**按质数周期 $p \in \{2,3,5,7,11\}$ 把波形折成二维条纹抓谐波毛刺；**多尺度判别器（MSD）**在降采样波形上查宏观包络；**多尺度复谱判别器（MS-STFTD）**在复数 STFT 实虚部上把关相位一致。多损失联训时，EnCodec 用梯度范数平衡器拉齐各支路量级；Mimi 在 `1.1 kbps` 下甚至撤掉逐点重建项，仅靠对抗 Hinge、特征匹配与语义蒸馏获得更锐利人声。

<details data-pdf-mode="open-compact"><summary>推导证明：多尺度 MR-STFT 聚合、GAN Hinge 截断与归一化特征匹配（式 3-2 ～ 3-4）</summary>

$$
\mathcal{L}_{\mathrm{MR\text{-}STFT}}(x, \hat{x}) = \frac{1}{M}\sum_{m=1}^{M}\left(\mathcal{L}_{\mathrm{sc}}^{(m)} + \mathcal{L}_{\mathrm{mag}}^{(m)}\right) \tag{3-2}
$$

记 $K_D$ 个判别器为 $\{\mathcal{D}_{\phi, k}\}_{k=1}^{K_D}$、重建波形 $\hat{x} = \mathcal{G}_\theta(x)$。带截断的 Hinge 目标让真样本过 `+1`、假样本跌破 `-1` 后即止损，生成器截断版 $\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}}$ 也在假样本达 `+1` 时归零以防过度追分毁音色：

$$
\begin{aligned}
\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\Big(\mathbb{E}_{x}[\max(0, 1 - \mathcal{D}_{\phi, k}(x))] \\
&\qquad + \mathbb{E}_{\hat{x}}[\max(0, 1 + \mathcal{D}_{\phi, k}(\hat{x}))]\Big), \\
\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}[\max(0, 1 - \mathcal{D}_{\phi, k}(\hat{x}))], \\
\mathcal{L}_{\mathcal{G}}^{\mathrm{std}} &= -\frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}[\mathcal{D}_{\phi, k}(\hat{x})]
\end{aligned} \tag{3-3}
$$

归一化特征匹配跨每个判别器的 $L_k$ 层对齐中间激活稳定训练（`E03-02` 核验值：`0.55 / 0.15 / 0.15`）：

$$
\mathcal{L}_{\mathrm{FM}}(\mathcal{G}_\theta) = \frac{1}{K_D}\sum_{k=1}^{K_D}\frac{1}{L_k}\sum_{l=1}^{L_k} \frac{\|\mathcal{D}_{\phi, k}^{(l)}(x) - \mathcal{D}_{\phi, k}^{(l)}(\hat{x})\|_{1}}{\|\mathcal{D}_{\phi, k}^{(l)}(x)\|_{1} + \varepsilon} \tag{3-4}
$$

</details>

<a name="sec-3-1-3"></a>

### 3.1.3 量化与梯度回传：最近邻 VQ、直通估计 STE 与承诺拉扯

把连续潜向量 $\mathbf{z}_{e,t} \in \mathbb{R}^D$ 变成整数，最直接的做法是在含 $V$ 个模板的码本 $\mathbf{E}$ 中查最近邻：$k_t^* = \arg\min_{k \in \{1,\dots,V\}} \|\mathbf{z}_{e,t} - \mathbf{e}_k\|_2^2$、$\mathbf{z}_{q,t} = \mathbf{e}_{k_t^*}$。但最近邻查找像阶梯一样局部导数为零，反向传播在此断流。**直通估计器（STE）**用停止梯度算子 $\operatorname{sg}[\cdot]$ 构造前向等价、反向直通的替代项：

$$
\mathbf{z}_{q,t}^{\mathrm{STE}} = \mathbf{z}_{e,t} + \operatorname{sg}[\mathbf{z}_{q,t} - \mathbf{z}_{e,t}], \qquad
\frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{e,t}} = \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}}
$$

式中 $\mathbf{z}_{e,t}$ 与 $\mathbf{z}_{q,t}$ 分别为第 $t$ 帧编码器连续输出与最近邻码字，$\operatorname{sg}[\cdot]$ 为停止梯度算子，$\mathbf{z}_{q,t}^{\mathrm{STE}}$ 为前向等价替换向量，$\mathcal{L}_{\mathrm{rec}}$ 为重建损失。

> **15 秒整数心算**：设编码器输出 $\mathbf{z}_e = [3, 2]$，最近码字 $\mathbf{z}_q = [2, 2]$。前向计算 $\mathbf{z}_q^{\mathrm{STE}} = [3, 2] + ([2, 2] - [3, 2]) = \mathbf{[2, 2]}$，精确等于真码字；反向求导时 $\operatorname{sg}[\cdot]$ 导数为 `0`，下游梯度原样回传给编码器。之所以不走歪，是靠下式承诺损失把 $\mathbf{z}_e$ 紧紧拴在 $\mathbf{z}_q$ 附近。

![图98 VQ-VAE 前向离散不可微断点与反向直通估计、旋转技巧及 SimVQ 梯度流](../figures/fig98_concept_vq_ste_gradient.png)

*图 98 展示中路 `argmin` 的梯度断点与顶栏 STE 高架桥（前向加减 $\mathbf{z}_e$ 抵消只传 $\mathbf{z}_q$，反向截断差值只传单位阵），底栏并列防死码（EMA）、保角传梯（Rotation Trick）与全局耦合/无查表量化（SimVQ / FSQ）三条演进路线。*

STE 救活了编码器，却绕开了字典里的码字。标准 **VQ-VAE**（`arXiv:1711.00937`）用一对对称拉扯损失同时更新两边——**码本损失 $\mathcal{L}_{\mathrm{cb}}$ 钉死编码器**、只拽被抽中的码字追向编码器；**承诺损失 $\mathcal{L}_{\mathrm{cmt}}$ 钉死码字**、以较小权重 $\beta_{\mathrm{cmt}}=0.25$ 轻拉编码器防止特征模长漂移：

$$
\begin{aligned}
\mathcal{L} &= \mathcal{L}_{\mathrm{rec}} + \mathcal{L}_{\mathrm{cb}} + \mathcal{L}_{\mathrm{cmt}}, \\
\mathcal{L}_{\mathrm{cb}} &= \frac{1}{TD}\sum_{t=1}^{T}\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\|_2^2, \\
\mathcal{L}_{\mathrm{cmt}} &= \frac{\beta_{\mathrm{cmt}}}{TD}\sum_{t=1}^{T}\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\|_2^2, \\
\frac{\partial \mathcal{L}}{\partial \mathbf{z}_{e,t}} &= \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}} + \frac{2\beta_{\mathrm{cmt}}}{TD}(\mathbf{z}_{e,t} - \mathbf{e}_{k_t^*}), \\
\frac{\partial \mathcal{L}_{\mathrm{cb}}}{\partial \mathbf{e}_k} &= -\frac{2}{TD}\sum_{t:\, k_t^* = k}(\mathbf{z}_{e,t} - \mathbf{e}_k)
\end{aligned} \tag{3-5}
$$

> **符号速译与死码判决**：$T, D$ 为批内帧数与特征维；$\beta_{\mathrm{cmt}}$ 常用 `0.25`。留意末行求和条件 $t:\,k_t^*=k$——**一旦某个冷门码字本批无人抽中，求和为空、梯度恒为 `0`，从此纹丝不动沦为死码**。在 1 帧 2 维手算中，取 $\mathbf{z}_e=[3, 2], \mathbf{e}_1=[2, 2]$（平方差 `1`）、$TD=2, \beta_{\mathrm{cmt}}=0.25$：$\mathcal{L}_{\mathrm{cb}} = 1/2 = \mathbf{0.5}$，$\mathcal{L}_{\mathrm{cmt}} = 0.25\times 0.5 = \mathbf{0.125}$，承诺梯度为 $0.25\times(3-2) = \mathbf{0.25}$，未抽中码字梯度为 `0`（完整检验见 `E03-03`）。

**表 3-0　离散向量量化四大工程流派对照**

| 量化流派 | 码本参数与梯度通道 | 大词表利用率（$V \ge 4096$） | 适用场景与关键边界 |
|---|---|---|---|
| **VQ + EMA 死码重启** | 显式矩阵 + STE + 过期重置 | 中（依赖死码阈值与 $\ell_2$ 归一） | 中小码本多级 RVQ（EnCodec / DAC）；无重启易坍缩 |
| **SimVQ（冻结基底）** | 冻结随机基底 $\mathbf{C}$ + 共享矩阵 $\mathbf{W}$ | 高（近 `100%`，全体码字联动） | 超大单本词表（$V \ge 8192$）；防 $\mathbf{W}$ 秩退化 |
| **FSQ / BSQ（无码本）** | 零码本参数，逐维有界取整 + STE | 极高（对称格点无孤儿死码） | 零坍缩低显存流（X-Codec 2.0 / Voxtral / NanoCodec） |
| **Rotation Trick** | 保角旋转矩阵 $\lambda\mathbf{R}^\top$ 传梯 | 高（保留编码与码字夹角信息） | 少层精细微调；零向量或反向时需数值保护 |

<details data-pdf-mode="open-compact"><summary>推导证明：码本利用率诊断、EMA 死码重启、SimVQ 全局耦合与 Rotation Trick 双镜反射（式 3-6 ～ 3-10）</summary>

**（1）活跃利用率与有效困惑度（`E03-04`）**：

$$
\begin{aligned}
U &= \frac{1}{V}\sum_{k=1}^{V}\mathbb{I}(p_k > 0), \\
H &= -\sum_{k:\, p_k > 0} p_k \ln p_k, \qquad \mathrm{PPL} = \exp(H) \in [1, V]
\end{aligned} \tag{3-6}
$$

式中 $V$ 为码本大小，$p_k$ 为第 $k$ 个码字的经验命中概率，$U$ 为活跃利用率，$H$ 为经验信息熵，$\mathrm{PPL}$ 为有效困惑度。

**（2）EMA 更新与死码过期重启（`E03-04`）**：计数跌破 $N_{\mathrm{dead}}$ 的冷码字直接替换为当批活跃编码向量（须同步重置 $N_k$ 与 $\mathbf{m}_k$）：

$$
\begin{aligned}
N_k^{(t)} &= \gamma N_k^{(t-1)} + (1 - \gamma)\, n_k^{(t)}, \\
\mathbf{m}_k^{(t)} &= \gamma \mathbf{m}_k^{(t-1)} + (1 - \gamma)\sum_{i:\, k_i^* = k} \mathbf{z}_{e,i}, \\
\tilde{N}_k^{(t)} &= \frac{N_k^{(t)} + \varepsilon}{N_{\mathrm{tot}}^{(t)} + V\varepsilon}\, N_{\mathrm{tot}}^{(t)}, \qquad \mathbf{e}_k^{(t)} = \frac{\mathbf{m}_k^{(t)}}{\max(\tilde{N}_k^{(t)}, \varepsilon)}, \\
N_k^{(t)} &< N_{\mathrm{dead}} \implies \mathbf{e}_k^{(t)} \leftarrow \mathbf{z}_{e, r_k}
\end{aligned} \tag{3-7}
$$

式中 $\gamma$ 为滑动衰减系数，$n_k^{(t)}$ 与 $N_k^{(t)}$ 分别为第 $k$ 个码字的当批与平滑命中计数，$\mathbf{m}_k^{(t)}$ 为平滑特征和，$\tilde{N}_k^{(t)}$ 为拉普拉斯平滑分母（$\varepsilon > 0$ 防除零），$N_{\mathrm{tot}}^{(t)} = \sum_k N_k^{(t)}$，$N_{\mathrm{dead}}$ 为死码重启门限，$\mathbf{z}_{e, r_k}$ 为随机抽取的当批活跃编码向量。

**（3）SimVQ 线性重参数化（`arXiv:2411.02038`，`E03-05`）**：冻结基底 $\mathbf{C}$、只训共享矩阵 $\mathbf{W}$，单码字梯度通过格拉姆矩阵 $\mathbf{C}\mathbf{C}^\top$ 联动更新全部 $V$ 个码字：

$$
\begin{aligned}
\mathbf{C}_{\mathrm{eff}} &= \mathbf{C}\mathbf{W}, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \mathbf{C}^\top \mathbf{G}_{\mathrm{eff}}, \\
\Delta \mathbf{C}_{\mathrm{eff}} &= -\eta\left(\mathbf{C}\mathbf{C}^\top\right)\mathbf{G}_{\mathrm{eff}}
\end{aligned} \tag{3-8}
$$

式中 $\mathbf{C}$ 为冻结基底矩阵，$\mathbf{W}$ 为可训练共享线性变换，$\mathbf{C}_{\mathrm{eff}}$ 为等效码本矩阵，$\mathbf{G}_{\mathrm{eff}} = \partial \mathcal{L}/\partial \mathbf{C}_{\mathrm{eff}}$ 为对其的梯度，$\eta$ 为学习率。

**（4）Rotation Trick 双 Householder 反射（`arXiv:2410.06424`，`E03-06`）**：记单位向量 $\hat{\mathbf{z}}_e, \hat{\mathbf{z}}_q$ 与角平分向量 $\hat{\mathbf{r}} = (\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)/\|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2$（对径退化时用正交向量 $\hat{\mathbf{u}}$ 补正交反射）：

$$
\begin{aligned}
\lambda &= \frac{\|\mathbf{z}_q\|_2}{\|\mathbf{z}_e\|_2}, \qquad \mathbf{R} = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top, \\
\mathbf{z}_q^{\mathrm{rot}} &= \operatorname{sg}[\lambda \mathbf{R}]\mathbf{z}_e, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{z}_e} = \lambda \mathbf{R}^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}_q}
\end{aligned} \tag{3-9}
$$

$$
\begin{aligned}
\mathbf{R}\hat{\mathbf{z}}_e &= \hat{\mathbf{z}}_e - 2(\hat{\mathbf{r}}^\top\hat{\mathbf{z}}_e)\hat{\mathbf{r}} + 2\hat{\mathbf{z}}_q(\hat{\mathbf{z}}_e^\top\hat{\mathbf{z}}_e) \\
&= \hat{\mathbf{z}}_e - (\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q) + 2\hat{\mathbf{z}}_q = \hat{\mathbf{z}}_q, \\
\mathbf{R}^\top \mathbf{R} &= \mathbf{I} + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top + 4\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top \\
&\quad - 2(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{z}}_e(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)^\top = \mathbf{I}
\end{aligned} \tag{3-10}
$$

</details>

---

<a name="sec-3-2"></a>

## 3.2 量化架构与码率算术：RVQ、非均匀码本、FSQ 与混合量化

单张小码本装不下 512 维语音细节，把单表扩到百万级又会拖垮语言模型输出头。工程界分化出三条互补路线：**多级残差接力（RVQ）**、**无查表标量网格（FSQ / BSQ）**，以及 **语义 VQ + 声学 FSQ 混合双支路（Voxtral Codec）**。

![图 3-SVG-1 神经音频离散化四代范式对照：单码本 VQ vs 残差 RVQ vs 隐式网格 FSQ vs Voxtral 混合](../figures/svg/svg_ch03_vq_rvq_fsq.svg)

*图 3-SVG-1 自左向右对照四代离散化范式：VQ/RVQ 靠可学习中心贴合数据分布，FSQ 靠固定超立方网格免去死码维护，Voxtral 混合架构把 1 级语义 VQ 与多维声学 FSQ 合并发挥各自长处。*

![图 3-ARCH-1：三代神经音频编解码谱系整机架构对照（EnCodec / DAC / S3Tokenizer / X-Codec 2.0 / Voxtral Codec）](../figures/svg/svg_arch_ch03_codec_lineage_encodec_dac_s3.svg)

*图 3-ARCH-1 从整机数据流视角并排对照三代神经编解码谱系：一代声学 RVQ（EnCodec / DAC，`50–86 Hz`、`8–9` 层残差，高保真但多流难建模）、二代语义单流 FSQ（S3Tokenizer 按 `25/50 Hz` 引入 ASR 语义监督，X-Codec 2.0 融合 WavLM 与 `[4]^8` 单码本 `65,536` 网格零死码直入文本 LLM），以及三代混合双支路（Voxtral `12.5 Hz` 将 `7.6%` 语义 VQ 交给主干、把 `36` 维声学 FSQ 拆给并行头）。*

<a name="sec-3-2-1"></a>

### 3.2.1 均匀与非均匀比特率算术与奠基声学支柱（EnCodec / DAC / MiMo）

对比任意编解码器，先用统一尺子折算**十进制比特率**（$1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$）。给一本 $V_q$ 页字典编二进制页码需 $\log_2(V_q)$ 比特（如 $1{,}024$ 页占 `10 bit`）。对接下游语言模型时须留意轴序：LM 惯用时间优先 `(B, T, Q)`，而 EnCodec、DAC、Mimi 官方接口多返回码本优先 `(B, Q, T)`。

$$
\begin{aligned}
f_r &= \frac{f_s}{S}, \\
R_{\mathrm{RVQ}} &= f_r \sum_{q=1}^{Q} \log_2(V_q)\ \mathrm{bps}
\end{aligned} \tag{3-11}
$$

> **符号速译与 15 秒心算（`E03-11`）**：$f_s, S, f_r$ 为采样率、总步幅与帧率；$Q, V_q$ 为码本层数与第 $q$ 层词表大小（各层不等即**非均匀码本**）。以 `MiMo-Audio-Tokenizer`（`arXiv:2512.23808`，`25 Hz`，`2×1024 + 18×128`）为例：前 2 层各 `10 bit` 保语义骨架、后 18 层各 `7 bit` 补细部；取 12 层（`2×10 + 10×7 = 90 bit/帧`）得 $25 \times 90 = \mathbf{2{,}250\ \mathrm{bps}}$（`2.25 kbps`），20 层全开为 `3.65 kbps`，比均匀 1024 词表省去 `25%～27%` 载荷。

两条奠基声学支柱确立了后续架构骨架：**EnCodec**（`arXiv:2210.13438`）确立 `SEANet + RVQ + Quantizer Dropout + 多判别器 GAN` 范式，其 `24 kHz` 单声道版为严格因果（步长 `[2,4,5,8]=320`，`75 Hz`，`1.5～24 kbps`）；**DAC**（`arXiv:2306.06546`）靠低维 $\ell_2$ 球面归一化与 Snake 周期激活把利用率拉近 `100%`——其 `16 kHz` 语音版步长 `[2,4,5,8]=320`（`50 Hz`，12 层，截前 8 层 `4.0 kbps` 得 `PESQ-WB 2.72`，强截至 `1.0 kbps` 则跌至 `1.13～1.25`），`44.1 kHz` 版步长 `512`（`7.75 kbps`）至今仍是全频音乐与音效基线。

<a name="sec-3-2-2"></a>

### 3.2.2 残差向量量化（RVQ）递归与量化器随机丢弃

**残差向量量化（RVQ）**像十进制逐位逼近小数：第 1 级只抓粗轮廓，把没表达干净的残差交给第 2 级，依此类推，最后把各级码字累加还原。训练期配套**量化器随机丢弃（Quantizer Dropout）**——每条样本随机只保留前 $Q_{\mathrm{drop}}$ 级送进解码器，强迫主干信息排在前面，实现一套权重推理期按需弹性截断：

$$
\begin{aligned}
\mathbf{r}_0 &= \mathbf{z}_e, \qquad \mathbf{q}_q = \mathcal{Q}_q(\mathbf{r}_{q-1}), \\
\mathbf{r}_q &= \mathbf{r}_{q-1} - \mathbf{q}_q, \\
\hat{\mathbf{z}}_{1:Q_{\mathrm{drop}}} &= \sum_{q=1}^{Q_{\mathrm{drop}}}\mathbf{q}_q, \\
\mathrm{SNR}_q &= 10\log_{10}\frac{\mathbb{E}[\|\mathbf{z}_e\|_2^2]}{\mathbb{E}[\|\mathbf{r}_q\|_2^2]}
\end{aligned} \tag{3-12}
$$

> **符号速译与 15 秒整数心算（`E03-08`）**：$\mathbf{r}_q$ 为扣完前 $q$ 级后的残差，$\mathcal{Q}_q$ 为第 $q$ 级量化器，$\mathrm{SNR}_q$ 衡量重建信噪比（误差能量每降为 `1/10`、SNR 涨 `+10 dB`）。用 2 维向量看懂 **2 级 RVQ 整数接力**：设编码器吐出原向量 $\mathbf{z}_e = [10, 6]$——第 1 级粗码本挑出最近邻 $\mathbf{q}_1 = [8, 8]$，算出没吃干净的残差 $\mathbf{r}_1 = [10, 6] - [8, 8] = \mathbf{[+2, -2]}$；第 2 级细码本不再看原向量，只专吃这份残差并精准命中 $\mathbf{q}_2 = [+2, -2]$（残差归零）；解码端把两级相加 $\hat{\mathbf{z}} = [8, 8] + [+2, -2] = \mathbf{[10, 6]}$ 丝毫不差！标量直觉同理：逼近 `100` 时第 1 级选 `90`（残差 `10`，SNR 恰为 `20 dB`），第 2 级选 `9`（累计 `99`、残差 `1`，SNR 跃升至 `40 dB`）。

![图14 RVQ 残差能量随码本深度的几何衰减与累积信噪比边际收益递减](../figures/fig14_ch03_rvq_residual_decay.png)

*图 14（`25 Hz` 四元音梅尔特征）左栏显示残差能量按包络从 `30%` 衰减至 `1.2%`，右栏显示前两级就贡献了 `51%` 的总 SNR 增益，直观印证为何弹性截断总从前端保留码本。*

> **Lab 1 三步交互验证**：展开下方 `Lab 1`（或打开[独立全屏版](../assets/readme/lab/lab01_mel_rvq_codec.html)），先拖动滑块 `Q = 8 → 1` 边听音频边看 SNR 骤降；再勾选普通话四声 `/ma/` 反例观察基频塌成两档阶梯；最后切至 `X-Codec 2.0 FSQ` 预设对比无死码格点误差谱。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1" data-sim-title="Lab 1 真核实验室：RVQ / FSQ / Voxtral 混合量化与实测波形 SNR">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 1 真核实验室——RVQ / FSQ / Voxtral 混合量化与实测波形 SNR
      <span class="sim-embed-sub">按需加载 · 实时拖动 RVQ 级数 Q 并切换 Mimi、X-Codec 2.0 FSQ、Voxtral 12.5 Hz 混合码率、MiMo 非均匀码本与 VibeVoice 7.5 Hz 预设，实算重建波形 SNR</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/lab01_mel_rvq_codec.html" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<details data-pdf-mode="open-compact"><summary>推导证明：DAC 因子化 L2 归一化单位球面恒等式（式 3-13）</summary>

DAC 先把特征投影至低维 $d_c = 8$ 再与码字同归一至单位球面 $\mathbb{S}^{d_c-1}$，令欧氏最近邻等价于最大余弦相似度且对整体幅值缩放严格不变（`E03-07`）：

$$
\begin{aligned}
\hat{\mathbf{u}}_t &= \frac{\mathbf{u}_t}{\|\mathbf{u}_t\|_2}, \qquad \hat{\mathbf{e}}_k = \frac{\mathbf{e}_k}{\|\mathbf{e}_k\|_2}, \\
\|\hat{\mathbf{u}}_t - \hat{\mathbf{e}}_k\|_2^2 &= 2 - 2\langle \hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \rangle
\end{aligned} \tag{3-13}
$$

</details>

<a name="sec-3-2-3"></a>

### 3.2.3 单码本亚千比特路线

为让纯文本大语言模型免改结构直接发声，单码本路线（$Q=1$）靠增大单表容量与更强解码器在亚千比特站稳脚跟：**BigCodec**（`arXiv:2409.05377`，`80 Hz`，单码本 $V=8{,}192$，`1.04 kbps`）在 LibriSpeech `test-clean` 上取得 `PESQ-WB 2.68`；**WavTokenizer** 在 `40/75 Hz` 以 `0.48/0.90 kbps` 实现高自然度单流；**Kanade / MioCodec**（`arXiv:2602.00594`）进一步将单层内容–音色解耦压至 **`171～341 bps`**。其余早期多路分组、频域改型与历史过渡编解码器谱系已完整归档至课程站 [`ecosystem.html`](../site/ecosystem.html#tab-repos) 与 [HB-01 §4](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-4)。

<a name="sec-3-2-4"></a>

### 3.2.4 无查表标量量化（FSQ / BSQ）与 Voxtral 混合 VQ+FSQ

**有限标量量化（FSQ，`arXiv:2309.15505`）**彻底扔掉可训练字典：把特征压进低维瓶颈后，给每一维配一把有界刻度尺并四舍五入卡进 $L_j$ 个整数格点。总隐式词表就是各维档数连乘 $\prod L_j$，因为没有可训练码字参数，天生消灭孤儿死码。

2026 年的 **Voxtral Codec**（`arXiv:2603.25551`）把 VQ 与 FSQ 合二为一：在 `12.5 Hz` 下分设两支——语义支路保留 **1 级可学习 VQ**（$V_{\mathrm{sem}}=8{,}192$）精准抓语言内容，声学支路用 **36 维 21 档 FSQ** 无死码刻画音色与环境细节：

$$
\begin{aligned}
b_{\mathrm{sem}} &= Q_{\mathrm{sem}} \log_2 V_{\mathrm{sem}}, \\
b_{\mathrm{fsq}} &= \sum_{j=1}^{D_{\mathrm{fsq}}} \log_2 L_j, \\
R_{\mathrm{hyb}} &= f_r (b_{\mathrm{sem}} + b_{\mathrm{fsq}})\ \mathrm{bps}, \\
\eta_{\mathrm{sem}} &= \frac{b_{\mathrm{sem}}}{b_{\mathrm{sem}} + b_{\mathrm{fsq}}}
\end{aligned} \tag{3-14}
$$

> **符号速译与 15 秒心算（`E03-11`）**：$b_{\mathrm{sem}}, b_{\mathrm{fsq}}$ 为每帧语义与声学比特数，$\eta_{\mathrm{sem}}$ 为语义占比。对 Voxtral Codec（`12.5 Hz`、`1×8192` VQ + `36×21` FSQ）：语义每帧 `13 bit`（`162.5 bps`），声学每维 $\log_2 21 \approx 4.39\ \mathrm{bit}$、36 维共 `158.1 bit`（`1,976.5 bps`），合计 **`2.14 kbps`**——主语言模型只需轻装预测占比 **`7.6%`** 的语义流，其余 **`92.4%`** 声学细节交由并行声学头补齐。

FSQ 的逐维映射分三步：先用 $h_j \tanh(z_j)$ 压进对称开区间 $(-h_j, h_j)$（顺带省掉承诺损失），再**先加 $h_j$ 平移后取整**得非负格点 $d_j \in \{0,\dots,L_j-1\}$（对偶数档如 $L_j=4, h_j=1.5$，漏掉 `+h_j` 会丢掉 1 档刻度！），最后按混合进制（类似时–分–秒换算总秒数）打包为单一编号 $I$：

$$
\begin{aligned}
u_j &= h_j \tanh(z_j), \qquad h_j = \frac{L_j - 1}{2}, \\
d_j &= \operatorname{clip}\!\left(\operatorname{round}(u_j + h_j),\; 0,\; L_j - 1\right), \\
\hat{z}_j &= \frac{d_j - h_j}{h_j}, \qquad V_{\mathrm{FSQ}} = \prod_{j=1}^{D_{\mathrm{fsq}}} L_j, \\
I &= \sum_{j=1}^{D_{\mathrm{fsq}}} d_j \prod_{r = j+1}^{D_{\mathrm{fsq}}} L_r
\end{aligned} \tag{3-15}
$$

> **符号速译与 15 秒整数心算（`E03-09`）**：$z_j, \hat{z}_j$ 为第 $j$ 维量化前后标量，$L_j, h_j$ 为档数与半跨度，$I \in \{0,\dots,V_{\mathrm{FSQ}}-1\}$ 为打包索引（反向仍用 STE 传梯）。① **3D 混合进制打包**：档数 `L = [2, 5, 3]`（$V_{\mathrm{FSQ}} = 30$），格点 `(1, 2, 1)` 对应 $I = 1\times(5\times 3) + 2\times 3 + 1 = 15 + 6 + 1 = \mathbf{22}$；② **工业标杆**：**X-Codec 2.0**（`arXiv:2502.04128`）与 **NeuCodec**（`arXiv:2509.09550`，Apache-2.0，蒸馏编码 `RTF = 0.003`）均采用 `50 Hz`、`[4]*8` 单流 FSQ（$4^8 = 65{,}536$、`16 bit/帧`、`800 bps`）；**NVIDIA NanoCodec**（`arXiv:2508.05835`）则提供 `12.5 Hz` 因果 FSQ 流式标杆。

![图91 离散音频量化的两种几何哲学：多级 RVQ 残差逼近与 FSQ 隐式整数格点](../figures/fig91_concept_rvq_fsq_geometry.png)

*图 91 对照 RVQ 可学习残差折线与 FSQ 固定超立方网格：FSQ 无死码参数，但仍需编码器分布覆盖格点才算真正高利用率。*

![图15 活跃码本利用率与归一化信息熵在朴素 VQ、EMA 死码重启与 FSQ 下的演化对比](../figures/fig15_ch03_codebook_collapse_vs_fsq.png)

*图 15（$V=64$ 漂移仿真）对比活跃利用率与归一化熵：朴素 VQ 掉至 `62.5%`，EMA 重启恢复至 `92.2%`，FSQ `[4,4,4]` 稳居 `100%` 且归一化熵达 `93.1%`。*

<details data-pdf-mode="open-compact"><summary>推导证明：LFQ 双项熵博弈与 BSQ 球面二值误差上界（式 3-16、3-17）</summary>

**LFQ**（`arXiv:2310.05737`）取每维二值符号并以双项熵压低单帧不确定度、拉高批边缘多样性；**BSQ**（`arXiv:2406.07548`，`E03-09`）先投至单位球面再取内接超立方顶点，给出紧致误差上界（FocalCodec $D_{\mathrm{fsq}}=13$ 理论上界 `1.45`，实测最大 `0.67`）：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{ent}} &= \mathbb{E}_{\mathbf{z}}\!\left[H\!\left(q(c \mid \mathbf{z})\right)\right] \\
&\quad - \gamma\, H\!\left(\mathbb{E}_{\mathbf{z}}\!\left[q(c \mid \mathbf{z})\right]\right)
\end{aligned} \tag{3-16}
$$

式中 $\mathbf{z}$ 为连续编码向量，$q(c \mid \mathbf{z})$ 为编码映射到离散码字 $c$ 的条件分布，$H(\cdot)$ 为信息熵，$\gamma > 0$ 为批边缘熵多样性权重。

$$
\begin{aligned}
\hat{\mathbf{u}} &= \frac{1}{\sqrt{D_{\mathrm{fsq}}}}\operatorname{sign}\!\left(\frac{\mathbf{z}}{\|\mathbf{z}\|_2}\right), \\
\|\mathbf{u} - \hat{\mathbf{u}}\|_2^2 &= 2 - \frac{2}{\sqrt{D_{\mathrm{fsq}}}}\|\mathbf{u}\|_1 \le 2\left(1 - \frac{1}{\sqrt{D_{\mathrm{fsq}}}}\right)
\end{aligned} \tag{3-17}
$$

式中 $\mathbf{u} = \mathbf{z}/\|\mathbf{z}\|_2$ 为投影至单位球面的归一化特征，$D_{\mathrm{fsq}}$ 为二值球面维度，$\hat{\mathbf{u}}$ 为其内接超立方顶点上的球面二值量化向量。

</details>

<a name="sec-3-2-5"></a>

### 3.2.5 听觉对照（Group A）：亲耳听出 RVQ 深度与 FSQ 格点失真

先跑 10 秒微玩具 `.venv/bin/python scripts/omni_lab.py toy 02`（基于 Audio Pack v2 [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) 对比 RVQ `Q=1` 金属电音、`Q=4` 清晰重建与 `160 ms` 硬切喀哒声）。下表 6 段 `16 kHz`、`2.56 s` 确定性对照基于公有领域真实英文女声 `en_female_clean.wav`（[`MANIFEST.json`](../codes/chapters/ch03/audio/MANIFEST.json)，共享导出增益 `0.341`；**`ch03_fsq_3level.wav` 偏响，试听前请调低音量**）：

| 试听文件（真实英文女声，共享增益） | RMS / Peak（dBFS） | MR-STFT 损失 | 聆听焦点 |
|---|---:|---:|---|
| [`ch03_ref_clean.wav`](../codes/chapters/ch03/audio/ch03_ref_clean.wav) | $-27.7$ / $-11.3$ | $0.00$ | 干净基准：齿擦音亮度与自然共振峰 |
| [`ch03_rvq_q1_50bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q1_50bps.wav) | $-34.7$ / $-21.6$ | $1.75$ | 单级 RVQ：仅留粗包络，高频发闷 |
| [`ch03_rvq_q2_100bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q2_100bps.wav) | $-30.9$ / $-14.9$ | $1.59$ | 2 级 RVQ：补回主共振峰，发闷减轻 |
| [`ch03_rvq_q4_200bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q4_200bps.wav) | $-31.0$ / $-15.4$ | $1.41$ | 4 级 RVQ：补齐细节纹理，本组失真最低 |
| [`ch03_fsq_3level.wav`](../codes/chapters/ch03/audio/ch03_fsq_3level.wav) | $-22.7$ / $-1.4$ | $2.43$ | 3 档粗 FSQ：音节过渡带明显粗糙台阶感 |
| [`ch03_fsq_8level.wav`](../codes/chapters/ch03/audio/ch03_fsq_8level.wav) | $-30.5$ / $-16.2$ | $1.43$ | 8 档细 FSQ：过渡平滑，听感紧贴 `RVQ Q=4` |

对照两段公有领域真人切片 [`rv_001_20.wav`](../assets/audio/real_voice/rv_001_20.wav) 与 [`rv_001_50.wav`](../assets/audio/real_voice/rv_001_50.wav)（[`MANIFEST.json`](../assets/audio/real_voice/MANIFEST.json)）可见真实气声与微颤极为脆弱，生产环境通常需要 $Q \ge 4$ 或神经声码器补齐相位。

---

<a name="sec-3-3"></a>

## 3.3 语义-声学解耦、不对称工业共识与主流架构支柱

纯声学编解码器直接送入语言模型容易吞字：同一个词换个音色或混响，声学编号就会大变，消耗语言模型大量容量。现代 Tokenizer 的关键是把**“说了什么（语义）”**和**“怎么说的（音色与声学细节）”**拆解清楚。

<a name="sec-3-3-1"></a>

### 3.3.1 Mimi 并行 Split-RVQ 与 WavLM 余弦蒸馏

串联方案（如早期语义蒸馏先驱 **SpeechTokenizer**）把语义蒸馏压在第 0 层 `CB0`，再把残差 $\mathbf{z}_t - \mathbf{q}_0$ 交给声学层 `CB1..7`，声学重建梯度会顺着减号倒灌进 `CB0` 把语义码字染脏。**Mimi**（Kyutai，`arXiv:2410.00037`）改用严格因果 `12.5 Hz`（步幅 `1,920`、每帧 `80 ms`）并行 **Split-RVQ**：把共享潜特征 $\mathbf{z}_t \in \mathbb{R}^{512}$ 分两路投影，语义 1-VQ（$q=1$）与声学独立 RVQ（$q=2,\dots,Q$）互不吃对方残差，查表投回后直接相加送入因果解码器：

```text
串联 RVQ（残差打架）:   z_t ──→ CB0(语义) ──→ 残差 r1 = z_t - q0 ──→ CB1..7(声学)   [声学梯度沿减号倒灌 CB0]
并行 Split-RVQ（Mimi）: z_t ──┬─→ W_in^sem ─→ CB0(语义) ──────────→ W_out^sem ─┐
                              └─→ W_in^ac  ─→ CB1..7(独立声学RVQ) ─→ W_out^ac  ─┴─→ (+) ─→ 因果解码器
```

<details data-pdf-mode="open-compact"><summary>推导证明：Mimi 10 层因果 SEANet 步幅链与纯卷积感受野递推（式 3-18）</summary>

10 层因果 SEANet 步幅 `4 × 5 × 6 × 8 = 960`（`25 Hz`），末端 `(4,2,1)` 降至 `12.5 Hz`，进入 8 层 `10 s` 滑窗因果 Transformer 前的纯卷积感受野精确为 `4,280` 点（`178.3 ms`，`E03-10`）：

$$
\begin{aligned}
S_{\mathrm{SEANet}} &= 4 \times 5 \times 6 \times 8 = 960\ (25\ \mathrm{Hz}), \\
S_{\mathrm{Mimi}} &= 960 \times 2 = 1{,}920\ (12.5\ \mathrm{Hz}), \\
R_{\mathrm{SEANet}} &: 7 \to 16 \to 60 \to 320 \to 2{,}360 \to 4{,}280\ \mathrm{smp}
\end{aligned} \tag{3-18}
$$

</details>

$$
\begin{aligned}
v_{t,1} &= \arg\min_{k} \|\mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{sem}} - \mathbf{e}_{1,k}\|_2^2, \\
\hat{\mathbf{z}}_t^{\mathrm{sem}} &= \mathbf{e}_{1, v_{t,1}} \mathbf{W}_{\mathrm{out}}^{\mathrm{sem}}, \\
\mathbf{r}_t^{(1)} &= \mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}, \\
v_{t,q} &= \arg\min_{k} \|\mathbf{r}_t^{(q-1)} - \mathbf{e}_{q,k}\|_2^2, \qquad \mathbf{r}_t^{(q)} = \mathbf{r}_t^{(q-1)} - \mathbf{e}_{q, v_{t,q}} \quad (q = 2,\dots,Q), \\
\hat{\mathbf{z}}_t^{\mathrm{ac}} &= \Big(\sum_{q=2}^{Q}\mathbf{e}_{q, v_{t,q}}\Big)\mathbf{W}_{\mathrm{out}}^{\mathrm{ac}}, \\
\hat{\mathbf{z}}_t &= \hat{\mathbf{z}}_t^{\mathrm{sem}} + \hat{\mathbf{z}}_t^{\mathrm{ac}}
\end{aligned} \tag{3-19}
$$

> **符号速译与 15 秒心算（`E03-10`）**：$\mathbf{W}_{\mathrm{in/out}}^{\mathrm{sem/ac}}$ 为把主干 $D=512$ 压入子空间 $d_c=256$ 再还原的投影矩阵；$v_{t,1}$ 为语义 token（`CB0`，`2,048` 词表 `11 bit`），$v_{t,2\dots Q}$ 为独立声学残差 token；两路重构 $\hat{\mathbf{z}}_t^{\mathrm{sem}}$ 与 $\hat{\mathbf{z}}_t^{\mathrm{ac}}$ 无残差冲突相加。例如共享特征前 2 维语义投影为 `[2, 0]`（查中 `[2, 0]`）、后 2 维声学投影为 `[0, 3]`（不吃语义残差，查中 `[0, 3]`），相加精确得 `[2, 3]`，且声学层对下方蒸馏损失梯度严格为零。

![图99 串联 RVQ 残差梯度冲突与 Mimi 因果并行 Split-RVQ 语义-声学解耦架构对比](../figures/fig99_concept_split_rvq_mimi.png)

*图 99 对比串联残差梯度冲突（上栏）与 Mimi 并行解耦（下栏）：离线非因果教师 `WavLM-L6` 仅在训练期批改语义支路，上线推理彻底退出，不破坏编码器严格因果性。*

训练期用冻结 WavLM-Large 第 6 层（核宽 8、步幅 4 池化对齐至 `12.5 Hz`）对语义支路做余弦距离蒸馏（只比方向、不受模长缩放干扰）：

$$
\begin{aligned}
\mathbf{p}_t &= \hat{\mathbf{z}}_t^{\mathrm{sem}}\mathbf{P}, \\
\mathcal{L}_{\mathrm{distill}} &= \frac{1}{T}\sum_{t=1}^{T}\left(1 - \frac{\langle \mathbf{p}_t,\; \bar{\mathbf{h}}_t^{(6)}\rangle}{\|\mathbf{p}_t\|_2\, \|\bar{\mathbf{h}}_t^{(6)}\|_2}\right)
\end{aligned} \tag{3-20}
$$

> **符号速译**：$\mathbf{P} \in \mathbb{R}^{512 \times 1024}$ 为线性对齐矩阵，$\bar{\mathbf{h}}_t^{(6)}$ 为对齐至 `12.5 Hz` 的 WavLM-L6 教师特征。Mimi 在推理期按截断深度 $Q \in \{6, 8, 16\}$ 对应三档载荷（式 `3-21`，`E03-11`）：`6` 层 `825 bps`（`75 tok/s`）、`8` 层 `1,100 bps`（`100 tok/s`）、`16` 层 `2,200 bps`（`200 tok/s`）。

<details data-pdf-mode="open-compact"><summary>公式锚点：Mimi 三档推理期截断码率核算（式 3-21）</summary>

$$
\begin{aligned}
R_{\mathrm{Mimi}}(6) &= 12.5 \times 6 \times 11 = 825\ \mathrm{bps}\ (75\ \mathrm{tok/s}), \\
R_{\mathrm{Mimi}}(8) &= 12.5 \times 8 \times 11 = 1{,}100\ \mathrm{bps}\ (100\ \mathrm{tok/s}), \\
R_{\mathrm{Mimi}}(16) &= 12.5 \times 16 \times 11 = 2{,}200\ \mathrm{bps}\ (200\ \mathrm{tok/s})
\end{aligned} \tag{3-21}
$$

</details>

![图16 Mimi 三种码本深度与 Qwen-TTS-12Hz 的码率和重建指标（Mimi 8 层整列取自 SAC 表 1 单源）](../figures/fig16_ch03_mimi_three_bitrates.png)

*图 16 对比 Mimi `6/8/16` 层截断（分别来自 DualCodec、SAC 与 Qwen3-TTS 单源）与右端同表对比：同在 `2.20 kbps / 200 tok/s` 下，`Qwen3-TTS-Tokenizer-12Hz` 的 `PESQ-WB` 比 Mimi 16 层高出 `0.33`（`3.21` vs `2.88`）。*

![图 3-ARCH-2：Mimi 12.5 Hz Split-RVQ 整机解剖与低帧率新秀对照（Mimi / MOSS / FocalCodec）](../figures/svg/svg_arch_ch03_mimi_moss_focalcodec.svg)

*图 3-ARCH-2 完整解剖 Mimi 端到端因果并行 Split-RVQ 信号流与红线梯度隔离边界，并在底栏紧凑对照无卷积纯因果 Transformer 与单二值码本两条新秀路线。*

#### Mimi 旗舰整机解剖与两路新秀紧凑对照

- **旗舰主讲 · Mimi（12.5 Hz 因果 Split-RVQ）**：输入端 `24 kHz` 波形每攒满 `80 ms`（`1,920` 点）送入 10 层因果 SEANet（步长 `4×5×6×8` 配末端 `2×`，纯卷积视野 `178.3 ms`）与 8 层 `10 s` 滑窗因果 Transformer，产出 `(B, 12.5T, 512)` 潜特征；中段兵分两路并行量化——语义支路经 $\mathbf{W}_{\mathrm{in}}^{\mathrm{sem}}$ 投至 `256` 维过 1 级 `2,048` 码本（`11 bit/帧`，训练期受冻结 `WavLM-L6` 余弦蒸馏、上线剥离），声学支路经 $\mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}$ 进独立 7 级残差 RVQ（`77 bit/帧`，红线斩断残差反传进语义层），两路投回 `512` 维相加后由镜像因果解码器与环形缓存直出 `24 kHz` 波形。**失效边界**：8 层 `1.1 kbps` 专攻全双工极低延迟但重建 `PESQ-WB` 为 `2.25`（升至 16 层 `2.2 kbps` 达 `2.88`）；压至 `<1 kbps` 时声调基频与微弱气声易发闷（源码逐行剖析见 [`HB-01 §2.1`](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-2-1)）。
- **新秀对照 A · MOSS-Audio-Tokenizer（Cat-Transformer 纯因果无卷积）**：抛弃 SEANet 卷积，改用 `1.6B` 纯因果 Patch 加 Transformer 端到端建模，在 `12.5 Hz / 16-cb / 2.00 kbps` 达 `PESQ-WB 3.41`（轻量 `22M Nano` 亦达 `2.89`），代价是满血版参数与推理算力高于轻量卷积 Codec。
- **新秀对照 B · FocalCodec（单二值码本 BSQ 50→12.5 Hz）**：以单流球面二值量化（`V=8,192 / 65,536`）兼顾流式与极低码率——`50 Hz / 0.80 kbps` 因果流式仅 `80 ms` 延迟，离线 `@12.5 Hz` 更压至 `0.16 kbps`（`UTMOS 4.22 / dWER 7.94%`），代价是极低码率下回译错词率明显高于 `2 kbps` 档。

<a name="sec-3-3-2"></a>

### 3.3.2 工业共识决策卡与现役核心支柱

读完第 2 章连续编码器与本章离散编解码器，工程师常问一个架构级决策题：**既然离散 Codec 既能编又能解，为什么 `Qwen3/3.5-Omni`、`MiniCPM-o 4.5` 等主力全模态模型仍坚持“输入用连续编码器、输出用离散 Token”的不对称设计？** 下面这张决策对照卡一次点破底层原因：

> **高价值决策对照卡：为什么全模态工业界收敛为“输入连续 + 输出离散”不对称共识？**
>
> | 维度 | 输入侧（听觉理解） | 输出侧（语音生成） |
> |---|---|---|
> | **工业界主流选择** | **连续编码器**（如 AuT / Whisper / OpenBEATs） | **离散 Token + 因果声码器**（如 Qwen3-TTS-12Hz / Mimi / Voxtral Codec） |
> | **核心物理原因** | 声音是连续多源叠加，**零量化损**才能保住背景环境声、音乐和声、微弱笑叹与复杂口音；理解任务只做“多对一”判别，不需要在输入端采样 | 同一句话有无数种合法语速、停顿与音高（**强多峰分布**）；直接对连续波形回归 MSE 会糊成发闷平均声，离散 Softmax 天然支持多峰温度采样、并行深度预测头与 `<100 ms` 因果直解 |
> | **何时打破不对称？** | 仅需极低延迟纯音频双工闭环时，可采用 **双向离散**（如 Moshi 全程走 Mimi）；追求极致无缝语音编辑或长播客高保真时，输出侧可走 **连续流匹配/扩散**（如 VibeVoice `7.5 Hz` $\sigma$-VAE，见[第 17 章](17_continuous-and-diffusion-audio-lm.md)） | 同左；若强行在输入侧也走低码率离散码本，环境声与副语言细节会在进模型前就被永久截断 |

在输出与双向离散领域，现役核心支柱收敛为四条清晰路线（完整 268 仓与四层许可索引见 [HB-01 §5](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-5) 与 [`ecosystem.html`](../site/ecosystem.html#tab-license)）：

- **因果高保真多码本流式**：**`MOSS-Audio-Tokenizer`**（Apache-2.0，1.6B 纯因果 Transformer 在 `12.5 Hz / 2.00 kbps` 达 `PESQ-WB 3.41`，轻量 22M `Nano` 版达 `2.89`）、**`Qwen3-TTS-Tokenizer-12Hz`**（`arXiv:2601.15621`，16 层 `2.20 kbps` 配 5 层 MTP 与因果 Code2Wav 实现 `97 ms` 首包、`PESQ-WB 3.21 / UTMOS 4.16`）、**`Mimi`**（`12.5 Hz` Split-RVQ 模板）与奠基支柱 **`EnCodec / DAC`**。
- **无死码 FSQ 与混合双支路**：**`X-Codec 2.0`**（`50 Hz · 0.80 kbps` 单流 FSQ 免改文本 LLM）、**`NeuCodec`**（Apache-2.0，`RTF=0.003`）、**`NVIDIA NanoCodec`**（`arXiv:2508.05835`，`12.5 Hz` 因果 FSQ）与 **`Voxtral Codec`**（`12.5 Hz` 混合 1 语义 VQ + 36 维声学 FSQ，`2.14 kbps`）。
- **极低码率通信与单流解耦**：**`ZipCodec`**（`arXiv:2609.11642`，`6.25 Hz / 0.80 kbps` 因果球面标量，`UTMOS 3.89 / dWER 2.83%`）、**`FocalCodec`**（BSQ 单码本）与 **`Kanade / MioCodec`**（`171～341 bps` 单层内容–音色解耦）。
- **连续潜空间桥接**：**`VibeVoice` `7.5 Hz`**（`arXiv:2508.19205`，连续 $\sigma$-VAE 双路）与 **`MingTok-Audio`**（`50 Hz` 统一连续表征），直连[第 17 章](17_continuous-and-diffusion-audio-lm.md)。

<a name="sec-3-3-3"></a>

### 3.3.3 同口径基准对照与码率–质量帕累托前沿

> **最小操作指标盒（详见[第 15 章](15_evaluation-benchmarks-selection.md)）**：`PESQ-WB ↑`（宽带音质，上限 `4.64`）、`STOI ↑`（可懂度 `[0,1]`）、`UTMOS ↑`（免参考自然度代理 `1～5`，不等同真人盲听）、`dWER ↓`（同一 ASR 回译词错率）、`SIM-o / SIM-r ↑`（原音/重建音说话人余弦相似度）。

**表 3-1　LibriSpeech `test-clean` 核心支柱重建对照（严格锁单源）**

| 编解码器支柱 | 因果 / 帧率 | 码率（kbps） | PESQ-WB $\uparrow$ | STOI / UTMOS / SIM | 核心定位 |
|---|---|---:|---:|---|---|
| **Ground Truth** | — / 16 kHz | — | $4.64$ | $1.00$ / $4.09$ / $1.00$ | 上限参考（WER `1.96%`） |
| **MOSS-Audio-Tokenizer**（16-cb） | **因果** / 12.5 Hz | $2.00$ | **$3.41$** | **$0.96$** / — / $0.95$ | 纯因果 Transformer 前沿（`Nano` `2.89`） |
| **Qwen3-TTS-Tokenizer-12Hz**（16-cb） | **因果** / 12.5 Hz | $2.20$ | $3.21$ | **$0.96$** / **$4.16$** / **$0.95$** | `2601.15621` 表 4；首包 `97 ms` |
| **MiMo-Audio-Tokenizer**（12-cb） | 非流式 / 25.0 Hz | $2.25$ | $3.05$ | $0.95$ / — / $0.89$ | 非均匀码本 `2×1024+18×128` 截断 |
| **Mimi 16-cb / 8-cb**（Split-RVQ） | **因果** / 12.5 Hz | $2.20$ / $1.10$ | $2.88$ / $2.25$ | $0.94$ / $3.87$（16）；$0.91$ / $3.56$ / $0.73$（8） | 8-cb 锚定 Llasa 单源（多源复测见 `ecosystem.html`） |
| **X-Codec 2.0**（单流 FSQ $4^8$） | 非流式 / 50.0 Hz | $0.80$ | $2.43$ | $0.92$ / $4.13$ / $0.82$ | 扁平单流免改文本 LLM（WER `2.47%`） |
| **EnCodec-6k / DAC-4k**（奠基） | 因果 / 非流式 | $6.00$ / $4.00$ | $2.77$ / $2.72$ | $0.94$ / — / $0.89$（$0.87$） | 经典基线；DAC `1.0 kbps` 跌至 `1.13–1.25` |

<!-- ECOSYSTEM_SLICE: ch03 max=5 -->

![图17 LibriSpeech test-clean 神经音频编解码器码率–PESQ 帕累托前沿（含 MOSS-Audio-Tokenizer 与 Higgs Audio v2）](../figures/fig17_ch03_codec_bitrate_pesq_pareto.png)

*图 17（左上更优）标出青绿帕累托前沿：`X-Codec 2.0 (0.80, 2.43)`、`DualCodec (0.93, 2.54)`、`X-Codec (1.00, 2.68)` 与 `MOSS-Audio-Tokenizer (2.00, 3.41)`。注意重建分高不自动代表语言模型好学，仍需固定数据核验生成 WER 与重建 WER 的落差（`arXiv:2612.14317`）。*

<a name="sec-3-3-4"></a>

### 3.3.4 声调语言的低码率基频坍塌与保调分词设计

全球超六成自然语言（普通话、粤语、越语、泰语等）靠基频 $f_0$ 轨迹辨义（如 `/ma/` 的阴平、阳平、上声、去声）。普通话探针实验（`arXiv:2604.07467`）表明：无声调监督的 500 簇 K-means 上，音段 F1 仍达 `0.99`，声调 F1 却从 `0.94` 跌至 `0.70`。

为在男女声跨八度间用同一把尺子描述声调，先把浊音基频 $f_0(t)$ 除以说话人基准音高 $f_{\mathrm{ref}}$ 换算成**相对半音** $p_{\mathrm{st}}(t) = 12\log_2(f_0/f_{\mathrm{ref}})$（每高八度恰为 `12 st`），再向 3 块互不打架的正交基 $\{\phi_0=1,\ \phi_1=u,\ \phi_2=u^2-\overline{u^2}\}$（$u_t = \frac{t-1}{T-1}-\frac{1}{2}$）投影，分别拆出**整体高低 $c_0$**（抓阴平）、**升降斜率 $c_1$**（抓阳平/去声）与**中间凹谷曲率 $c_2$**（抓上声弯钩）：

$$
\begin{aligned}
p_{\mathrm{st}}(t) &= 12\log_2\!\left(\frac{f_0(t)}{f_{\mathrm{ref}}}\right), \\
c_0 &= \frac{1}{T}\sum_{t=1}^{T} p_{\mathrm{st}}(t), \\
c_1 &= \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)u_t}{\sum_{t=1}^{T} u_t^2}, \qquad
c_2 = \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)\phi_2(u_t)}{\sum_{t=1}^{T}\phi_2(u_t)^2}
\end{aligned} \tag{3-22}
$$

> **符号速译与 15 秒整数心算（`E03-19`）**：男女声整体移调 $f_0 \to \kappa f_0$ 时比值中 $\kappa$ 精确相消。在 3 帧 $u = [-0.5, 0, +0.5]$ 上（$\sum u_t^2 = 0.5$），纯升调 $p_{\mathrm{st}} = [-2, 0, +2]\ \mathrm{st}$ 的均值 $c_0 = 0$、斜率 $c_1 = (1 + 0 + 1)/0.5 = \mathbf{+4\ \mathrm{st}}$、曲率 $c_2 = 0$，把升降特征干脆拎出。清辅音或静音处须先做清浊音掩码与跳频滤波。

<details data-pdf-mode="open-compact"><summary>推导证明：粗语义 VQ 声调权重淹没与 ToneUnit 有界 FSQ 恢复（式 3-23、3-24）</summary>

无声调监督下基频方差权重平方极小（$w_{f_0}^2 = 0.0025$），聚类中心被音段共振峰垄断；**ToneUnit**（`arXiv:2406.08989`）通过声调 CTC 监督或物理有界 FSQ / 16 码字残差基频码本把四声准确率拉回 `100%`：

$$
\begin{aligned}
\mathcal{J}_{\mathrm{VQ}} &= \frac{1}{N}\sum_{i=1}^{N}\min_{k \in \{1,\dots,K\}} \Bigl(\lVert\mathbf{s}_i - \boldsymbol{\mu}_{k,s}\rVert_2^2 \\
&\qquad + w_{f_0}^2\lVert\mathbf{p}_i - \boldsymbol{\mu}_{k,p}\rVert_2^2\Bigr)
\end{aligned} \tag{3-23}
$$

$$
\begin{aligned}
\tilde{z}_d &= \operatorname{clip}\!\left(\frac{z_d}{s_d},\ -1,\ 1\right), \\
b_d &= \operatorname{round}\!\bigl((\tilde{z}_d + 1)h_d\bigr), \qquad \hat{z}_d = \left(\frac{b_d}{h_d} - 1\right)s_d
\end{aligned} \tag{3-24}
$$

</details>

![图80 普通话四声 /ma/ 基频轮廓在粗语义量化下的坍塌与 ToneUnit/残差 VQ 声调恢复对比](../figures/fig80_ch18_tonal_f0_collapse.png)

*图 80（`E03-20`）显示粗语义 K-means 仅留 `2.4%` 基频方差，四声准确率跌至 `23.3%`；加装 `ToneUnit` $5\times 5\times 5$ FSQ 或 16 码字残差 VQ 后准确率恢复 `100%`。可运行 `.venv/bin/python scripts/omni_lab.py toy 03` 或对比试听 [`ch19_mandarin_4tones_clean.wav`](../codes/chapters/ch19/audio/ch19_mandarin_4tones_clean.wav) 与 [`ch19_mandarin_4tones_collapsed.wav`](../codes/chapters/ch19/audio/ch19_mandarin_4tones_collapsed.wav)（共享增益 `0.563`，请调低音量）。*

---

<a name="sec-3-4"></a>

## 3.4 超低帧率辨析、训练伪影纠偏与变帧率代价

<a name="sec-3-4-1"></a>

### 3.4.1 “6.25 Hz 悬崖”的训练伪影根因（`arXiv:2606.16969`）与物理攒帧下界

降低帧率 $f_r$ 按平方削减自注意力算力，却线性抬高实时采集时的**物理攒帧延迟**（麦克风必须先等齐一整帧采样，编码器才能产出第 1 个 token）：

$$
\begin{aligned}
T_{\mathrm{frame}} &= \frac{1}{f_r}, \\
\frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} &= \left(\frac{f_{r,1}}{f_{r,2}}\right)^2
\end{aligned} \tag{3-25}
$$

式中 $f_r$ 为编解码器帧率，$T_{\mathrm{frame}}$ 为单帧物理攒帧时长，$C_{\mathrm{attn}}(f_r)$ 为对应帧率下的二次自注意力计算量。

> **15 秒整数心算**：帧率从 `50 Hz` 压 `4×` 到 `12.5 Hz`，注意力算力降至 **`1/16`**，单帧物理底线从 `20 ms` 升至 **`80 ms`**；压到 `6.25 Hz` 算力降至 **`1/64`**，但单帧底线升至 **`160 ms`**。

> **关键纠偏：6.25 Hz 质量悬崖本质是“训练伪影（training artifact）”**。早期社区普遍误以为自然语速每秒约 10～15 个音素，一旦帧率跌破 `6.25 Hz` 就会撞上信息论“音素碰撞悬崖”。**`Probing Low Frame Rate`（`arXiv:2606.16969`）**系统排查后揭穿了真正的根因：**传统编解码器训练习惯按“固定短音频秒数”（例如固定 `1～2 s` 切片）切样本；在 `50 Hz` 下 `2 s` 切片包含 `100` 个 token，但压到 `6.25 Hz` 只剩 `12` 个 token，降到 `3.125 Hz` 更是只剩 `6` 个 token！** 序列骤减令解码器陷入严重的上下文饥饿，导致重建质量断崖下跌。**因此，训练超低帧率 Codec 必须改为“按 token 数量定切片长度”**（保证每个训练样本包含充足的 token 上下文，例如低帧率时拉长切片秒数）。一旦消除这一训练伪影，离线重建质量即可平滑下探至 **`1.6～3.1 Hz`** 而不坍塌。
>
> 真正把**实时全双工对话**卡在 `6.25～12.5 Hz` 的不是信息容量，而是物理时钟：人类自然轮次交接常见停顿约 `200 ms`，全双工端到端首响工程红线约 `320 ms`；在 `3.125 Hz` 下仅攒齐第 1 帧就要等 `320 ms`（`1.56 Hz` 更达 `640 ms`），还没进模型推理就耗光预算。

![图 3-SVG-2 流式 6.25 Hz 攒帧物理下界 vs arXiv:2606.16969 离线 1.6–3.1 Hz 突破](../figures/svg/svg_ch03_low_fps_cliff.svg)

*图 3-SVG-2 按线性毫秒绘制单帧物理攒帧时长：橙线为 `6.25 Hz`（`160 ms`）流式边界，红线为 `320 ms` 全双工首响红线；实时对话守 `12.5 Hz`（或 `6.25～7.5 Hz`），离线长录音理解与检索可按 token 长度切片放心启用 `1.6～3.1 Hz`。*

<a name="sec-3-4-2"></a>

### 3.4.2 超低定帧率现役标杆：ZipCodec、FocalCodec 与 Kanade

**表 3-2　LibriSpeech `test-clean` 超低码率现役代表对照**

| 编解码器 | 流式与帧延迟 | 帧率 / 码率 | 量化方案 | UTMOS $\uparrow$ | dWER / Sim |
|---|---|---|---|---:|---|
| **Ground Truth** | — | — | — | $4.07\sim 4.09$ | $0.0\%$ / $100\%$ |
| **ZipCodec**（`2609.11642`） | **因果 / 160 ms** | **$6.25\ \mathrm{Hz}$ / $0.80\ \mathrm{kbps}$** | 球面标量 + WavLM | **$3.89$** | **$2.83\%$** / $98.0\%$ |
| **FocalCodec-S**（`2509.16195`） | **因果 / 80 ms** | $50.0\ \mathrm{Hz}$ / $0.80\ \mathrm{kbps}$ | $1\times 65536$ BSQ | $3.85$ | $3.68\%$ / **$97.0\%$** |
| **Kanade / MioCodec**（`2602.00594`） | 低率解耦 | 单流 / **$0.17\sim 0.34\ \mathrm{kbps}$** | 内容–音色解耦单层 | 另表口径 | 亚 350 bps 极简单流 |
| **FocalCodec @12.5**（`2502.04465`） | 离线极低率 | $12.5\ \mathrm{Hz}$ / $0.16\ \mathrm{kbps}$ | $1\times 8192$ BSQ | **$4.22$** | $7.94\%$ / $93.9\%$ |

<a name="sec-3-4-3"></a>

### 3.4.3 变帧率（VFR）与声学 BPE 的流式抖动代价

固定网格对长静音和拖长元音一视同仁。把 `8` 帧 `[a, a, a, a, b, c, c, d]` 做**变帧率合并（VFR）**可缩成 `4` 个游程单元 `[a×4, b×1, c×2, d×1]`，**声学 BPE** 则迭代合并高频相邻码对（具体变体与开源实现见 [`ecosystem.html`](../site/ecosystem.html#tab-repos) 与 [HB-01 §4](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-4)）。二者适合离线长音频归档，但一旦搬到实时流式就会引发**变长封口抖动**：编码器收到第 1 个 `a` 时必须等到第 5 帧 `b` 抵达才能封口确认连发了 4 个 `a`。

<details data-pdf-mode="open-compact"><summary>推导证明：变帧率合并与声学 BPE 压缩比定义（式 3-26）</summary>

$$
\begin{aligned}
\rho_{\mathrm{VFR}} &= \frac{T_{\mathrm{fixed}}}{T_{\mathrm{VFR}}}, \\
\rho_{\mathrm{BPE}} &= \frac{L_{\mathrm{raw}}}{L_{\mathrm{merged}}}
\end{aligned} \tag{3-26}
$$

`E03-12` 实测：20 帧序列按最大跨度 4 合并为 9 单元得 $\rho_{\mathrm{VFR}} = 2.22\times$；14 token 串合并 4 次高频对缩为 10 token 得 $\rho_{\mathrm{BPE}} = 1.4\times$。

</details>

---

<a name="sec-3-5"></a>

## 3.5 神经声码器与流式还原：零咔哒与 97 ms 首包的工程机理

最后一公里由**神经声码器（Vocoder）或 Detokenizer** 完成：如何把稀疏的离散编号或梅尔谱在数十毫秒内、零咔哒地还原为清晰的 `24 kHz` 连续声波？

<a name="sec-3-5-1"></a>

### 3.5.1 时域转置卷积棋盘伪影与频域 iSTFT 路线

声码器分**时域上采样**（HiFi-GAN、BigVGAN）与**频域复谱 + iSTFT**（Vocos、HiFTNet）两派。时域转置卷积好比拿一把宽 $K$ 格的橡皮印章、每步右移 $S$ 格盖章：只有当步幅 $S$ 整除核宽 $K$（$S \mid K$）时，每个输出采样点被盖到的层数才处处齐平；一旦不整除，相邻采样点叠盖层数一厚一薄交替跳变，在 $f_s / S$ 处注入刺耳电子嗡声（**棋盘伪影**）：

$$
\begin{aligned}
m[n] &= \sum_{t=0}^{N_{\mathrm{in}}-1} \mathbb{I}\!\left(tS \le n < tS + K\right), \\
K &= qS + r\ (0 \le r < S) \implies \text{uniform} \iff S \mid K
\end{aligned} \tag{3-27}
$$

> **符号速译与 15 秒整数心算（`E03-13`）**：$m[n]$ 为输出点 $n$ 被印章覆盖的重数。取步幅 $S=2$ 观察内部点 `n = 4, 5, 6, 7, 8`：核宽 $K=5$（余数 `1`）导致叠盖重数在 **`3, 2, 3, 2, 3`** 间锯齿跳变；改为 $K=4$（$2 \mid 4$）则处处齐平为 **`2, 2, 2, 2, 2`**，棋盘嗡声归零。

![图 3-SVG-3：转置卷积印章重叠棋盘伪影（K=5, S=2 锯齿 vs K=4, S=2 齐平）与 Vocos 频域 iSTFT 路线对照](../figures/svg/svg_ch03_checkerboard_istft.svg)

*图 3-SVG-3 对比 $K=5, S=2$ 锯齿叠盖与 $K=4, S=2$ 齐平叠盖，下栏展示以 **ConvNeXt** 一维深度可分离卷积为骨干的 Vocos 频域声码器直接预测复谱并经固定 iSTFT 还原，彻底绕开转置卷积上采样；声码器与编解码器详细参数红线卡（`ARCH-32` 与流式契约对照）详见 [`HB-01 §3`](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-3)。*

<details data-pdf-mode="open-compact"><summary>推导证明：BigVGAN Snake 周期激活与频域 iSTFT 单位圆相位尾缓存（式 3-28、3-29）</summary>

BigVGAN 引入单调递增的周期激活 **Snake**（配升采低通防混叠）拟合谐波；Vocos / HiFTNet 改预测对数幅度与单位圆坐标 $(\cos\hat{\phi}, \sin\hat{\phi})$ 避开相位 $-\pi/+\pi$ 断崖跳变，流式分块须保留 $L_{\mathrm{tail}} = N_{\mathrm{fft}} - H$ 点 OLA 尾缓存（`1024 - 256 = 768` 点，`E03-14`）：

$$
\begin{aligned}
f_\alpha(x) &= x + \frac{1}{\alpha}\sin^2(\alpha x), \\
f_\alpha'(x) &= 1 + \sin(2\alpha x) \ge 0
\end{aligned} \tag{3-28}
$$

$$
\begin{aligned}
\hat{X}[k,\ell] &= \exp(\hat{a}[k,\ell])\left(\cos\hat{\phi}[k,\ell] + \mathrm{j}\sin\hat{\phi}[k,\ell]\right), \\
L_{\mathrm{tail}} &= N_{\mathrm{fft}} - H
\end{aligned} \tag{3-29}
$$

</details>

<a name="sec-3-5-2"></a>

### 3.5.2 架构分叉：两阶段滑窗 DiT vs. 单步因果直解 Code2Wav

两阶段滑窗 DiT 像慢工出细活的画师：上游只给纯语义 token，声码端须先攒齐当前块与未来前瞻块，再从噪声跑 `10` 步 ODE 雕出梅尔谱（开 CFG 算力近翻倍）才转波形；而单步因果直解（如 **Code2Wav**）把音色前移进 16 层码本，拿到第 1 帧编号即单步直出 `1,920` 个 `24 kHz` 采样点，彻底砍掉前瞻块与多步 ODE。

![图100 两阶段滑窗 DiT 流匹配 Detokenizer 与零前瞻单步因果直解 Code2Wav 路线对比](../figures/fig100_concept_code2wav_vs_dit.png)

*图 100 对比两阶段滑窗 DiT（攒前瞻块 + 多步 ODE）与 `Qwen3-TTS-Tokenizer-12Hz` 因果直解（5 层 MTP + 单步 Code2Wav 实现 `97 ms` 首包）；CosyVoice 2 通过把前瞻压至 `2～3 token` 配 HiFTNet 把流匹配首包压至 `150 ms`。*

<a name="sec-3-5-3"></a>

### 3.5.3 零咔哒流式拼接：因果环形状态缓存 vs. 互补 Hann OLA

把非因果声码器按块零填充硬切上线，会在每块边界制造相位断崖听出周期“哒、哒”咔哒声。生产系统按权重是否因果分两条路：

**1. 严格因果 Conv1D 与逐层环形缓存（`E03-14`）**：第 $l$ 层核宽 $K_l$、空洞率 $d_l$ 的严格因果卷积只向左回看历史，跨块只需保存上一块末尾的 $C_l = (K_l - 1)d_l$ 帧进环形缓存——例如 $K=3, d=2$ 计算当前帧 $t$ 需读 `t-4, t-2, t`，只需留 `4` 帧缓存，显存 $O(1)$、冗余算力 **`0%`**、与离线因果输出逐比特等价：

$$
\begin{aligned}
\mathbf{y}_t^{(l)} &= \mathbf{b}_l + \sum_{k=0}^{K_l - 1} \mathbf{W}_{l, k}\,\mathbf{x}_{t - (K_l - 1 - k)d_l}^{(l)}, \\
C_l &= (K_l - 1)d_l
\end{aligned} \tag{3-30}
$$

> **符号速译**：$\mathbf{x}_t^{(l)}, \mathbf{y}_t^{(l)}$ 为第 $l$ 层帧 $t$ 的输入与输出特征；$k \in \{0,\dots,K_l-1\}$ 为卷积核抽头（$k=K_l-1$ 对准当前帧）；$C_l$ 为跨块必须持久化的环形历史缓存帧数。

**2. 非因果分块的互补 Hann OLA（`E03-15`）**：复用非因果声码器时，相邻块多算重叠区 $L_{\mathrm{ovl}}$ 并用和恒为 `1` 的半 Hann 窗交叉淡化；但重叠占比 $\rho = L_{\mathrm{ovl}} / L_{\mathrm{chunk}}$ 会带来 $\Omega(\rho) = \rho/(1-\rho)$ 的冗余算力——例如每块 `100 ms` 中拿 `50 ms` 重叠（$\rho=50\%$），有效推进仅 `50 ms`，算力开销直接翻倍（`+100%`）：

$$
\begin{aligned}
w_{\mathrm{in}}[n] &= \frac{1}{2}\!\left(1 - \cos\frac{\pi (n + 0.5)}{L_{\mathrm{ovl}}}\right), \\
w_{\mathrm{out}}[n] &= 1 - w_{\mathrm{in}}[n], \\
y_{\mathrm{seam}}[n] &= w_{\mathrm{out}}[n]y_{\mathrm{prev}}[n] + w_{\mathrm{in}}[n]y_{\mathrm{next}}[n], \\
\Omega(\rho) &= \frac{\rho}{1 - \rho}
\end{aligned} \tag{3-31}
$$

> **符号速译**：$w_{\mathrm{in}}, w_{\mathrm{out}}$ 为互补淡入/淡出窗（和恒为 `1`），$y_{\mathrm{prev}}, y_{\mathrm{next}}$ 为前块尾与后块头波形，$\Omega(\rho)$ 为冗余算力倍率（若两块接缝恰好反相，线性混合仍会在中点产生短时音量凹陷）。

![图18 流式声码器分块边界连续性波形对比与 OLA 冗余算力代价曲线](../figures/fig18_ch03_vocoder_streaming_ola.png)

*图 18 左栏在 `20 ms` 接缝处对比硬切跳崖（红）、`4 ms` Hann OLA 过渡（蓝）与零误差因果环形缓存（青绿）；右栏揭示 OLA 重叠至 `50%` 时冗余算力飙至 `100%`，而因果缓存保持零冗余与零误差。*

> **听觉对照（Group B，真实英文女声，共享增益 `0.944`，请调低音量）**：对比每隔 `0.16 s` 反相分块的硬切版 [`ch03_chunk_hard_click.wav`](../codes/chapters/ch03/audio/ch03_chunk_hard_click.wav)（`0.16 / 0.32 / 0.48 s` 处清晰周期爆音，峰值跳变 `1.10`）与 `16 ms` Hann OLA 平滑版 [`ch03_chunk_ola_smooth.wav`](../codes/chapters/ch03/audio/ch03_chunk_ola_smooth.wav)（周期咔哒消失，边界跳变直降 `28.8×` 至 `0.038`）。

<a name="sec-3-5-4"></a>

### 3.5.4 因果流式首帧延迟拆解与 Code2Wav 实测账本

首包总延迟等于“块等待 + 前瞻等待 + 错帧偏移”换算的毫秒数加上模型计算实耗。注意口径区分：**编码端采真人语音必须按物理时钟等齐 $1000\cdot B_{\mathrm{blk}}/f_r$，解码端则由实测语言模型首包耗时 TTFP 替代物理块长**：

$$
\begin{aligned}
L_{\mathrm{total}} &= 1000\cdot\frac{B_{\mathrm{blk}} + B_{\mathrm{la}} + \Delta_{\mathrm{ac}}}{f_r} + L_{\mathrm{compute}}, \\
U_{\mathrm{Code2Wav}} &= (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920
\end{aligned} \tag{3-32}
$$

> **符号速译**：$B_{\mathrm{blk}}, B_{\mathrm{la}}, \Delta_{\mathrm{ac}}$ 为单块帧数、前瞻帧数与语义/声学错帧偏移；$L_{\mathrm{compute}}$ 为前向计算实耗（`ms`）；$U_{\mathrm{Code2Wav}} = 1{,}920$ 恰好将 `12.5 Hz` 还原至 `24 kHz`（`E03-16`）。

| 旗舰系统（帧率与口径） | 块等待 / LM TTFP | 前瞻等待 | 错帧等待 | 声码器计算 | 总首包延迟 |
|---|---|---|---|---|---|
| **`Qwen3-TTS-12Hz`**（`12.5 Hz`，0.6B 解码） | `93 ms`（TTFP） | `0 ms`（因果） | `0 ms` | `4 ms` | **`97 ms`**（1.7B `101 ms`） |
| **`CosyVoice 2`**（`25.0 Hz`，Chunk OT-CFM） | `40 ms`（1 帧） | `80 ms`（2-tok） | `0 ms` | `30 ms` | **`150 ms`** |
| **`Mimi + Moshi`**（`12.5 Hz`，编码端双工） | `80 ms`（物理采集） | `0 ms`（因果） | `80 ms`（$\Delta_{\mathrm{ac}}=1$） | `40 ms` | **`200 ms`**（算法下界 `160 ms`） |
| **`Qwen2.5-Omni`**（`50.0 Hz`，滑窗 DiT） | `480 ms`（24 帧） | `480 ms`（24 帧） | `0 ms` | `80 ms` | **`1,040 ms`**（慢逾 `10×`） |

此外，单声道离散编解码器会破坏多麦克风通道间的微秒级相位差，远场阵列必须遵守“先阵列、后编码”律——先完成线性波束形成再送入单声道编码器（详证见[第 18 章 §18.1.2](18_spatial-array-enhancement-bridge.md#sec-18-1-2)）。

![图19 因果直解与滑窗 DiT 首包延迟分解以及 NFE 步数与 CFG 计算放大倍数](../figures/fig19_ch03_causal_vs_dit_latency.png)

*图 19 左栏以 `200 ms` 蓝线标出人类自然停顿阈值：`Qwen3-TTS-12Hz`、`CosyVoice 2` 与 `Mimi + Moshi` 均守在 `200 ms` 以内，大窗前瞻 DiT 则跳至 `1,040 ms`；右栏显示因果直解算力恒为 `1×`，而 10 步 Euler DiT 开 CFG 后计算放大至 `17.1×`。*

<a id="omni-mini-2"></a>

> **Omni-Mini 贯通站 2 / 9（Day 4 · RVQ 与码率账本）**：承接[第 2 章站 1b](02_acoustic-frontends-ssl.md#omni-mini-1b)，运行 `.venv/bin/python scripts/omni_lab.py run E03-08` 与 `E03-11` 并补全 `codes/chapters/ch03/student/stubs.py` 对应填空。下一站前往[第 4 章站 3](04_asr-translation-speaker.md#omni-mini-3)打通 CTC 听写。

---

<a name="sec-3-6"></a>

## 3.6 域外退化、工程选型与配套练习

<a name="sec-3-6-1"></a>

### 3.6.1 域外伪影探针与全章失效边界总账

纯语音码本在遇多声部音乐或强高频擦音时会爆发和弦坍塌，用域外信噪比跌落量化该退化（`E03-17` 实测域内 `3.41 dB` 骤跌至域外 `0.37 dB`，净跌 `3.04 dB`）：

$$
\Delta \mathrm{SNR}_{\mathrm{OOD}} = \mathrm{SNR}_{\mathrm{speech}} - \mathrm{SNR}_{\mathrm{OOD}} \tag{3-33}
$$

式中 $\mathrm{SNR}_{\mathrm{speech}}$ 与 $\mathrm{SNR}_{\mathrm{OOD}}$ 分别为域内语音与域外非语音信号的重建信噪比，$\Delta\mathrm{SNR}_{\mathrm{OOD}}$ 为域外退化跌落幅值。

| 机制模块 | 一句话可证伪失效边界 | 工程替代 / 补救 |
|---|---|---|
| **朴素 VQ + STE** | 大词表（$V \ge 4096$）缺重启易致利用率 `<25%`，STE 忽略夹角偏差 | 改用 FSQ / BSQ，或配 SimVQ + Rotation Trick + EMA |
| **偶阶 FSQ 映射** | 偶数 $L_j$ 漏掉先加 $h_j$ 再取整，开区间端点不可达导致每维丢 1 档刻度 | 严格按式 (3-15) 先加 $h_j$ 平移再取整 |
| **串联 RVQ 蒸馏** | 声学残差梯度倒灌语义层 `CB0`，音素辨别与音质彼此拉锯 | 改用 Mimi 并行 Split-RVQ 或 Voxtral 混合 VQ+FSQ |
| **超低帧率切片与流式** | 按固定短秒数切训超低帧率触发上下文饥饿伪影（`2606.16969`）；`<6.25 Hz` 攒帧 `>160 ms` 击穿实时对话 | 训低帧率按 token 数定切片；实时守 `12.5 Hz`（或 `6.25–7.5 Hz`），离线再探 `1.6–3.1 Hz` |
| **非因果硬切声码** | 离线声码器按块硬切上线，块边界爆发数十倍相位咔哒声 | 首选因果环形缓存（Code2Wav / Mimi），否则配互补 Hann OLA |

<a name="sec-3-6-2"></a>

### 3.6.2 六类生产场景编解码器选型起点

| 业务场景 | 推荐编解码器 / Tokenizer | 推荐声码器 / 解码器 | 帧率 / 码率 / 首包 | 核心依据 |
|---|---|---|---|---|
| **超低延迟全双工对话** | **MOSS-Audio-Tokenizer**（含 Nano）/ **Qwen3-TTS-12Hz** / **Mimi** | 内置因果解码 / **Code2Wav** | 12.5 Hz · 1.1～2.2 kbps · 80～97 ms | 严格因果环形缓存零前瞻（第 6、9 章） |
| **多语高保真全模态** | **Voxtral Codec**（1×VQ + 36D FSQ）/ **MiMo-Audio-Tokenizer** | 并行声学解码 / 因果卷积 | 12.5～25 Hz · 2.14～2.25 kbps | 规避深层 RVQ 漂移，语义仅占 `7.6%` |
| **免改文本 LLM 单流** | **NeuCodec（Apache-2.0）** / **X-Codec 2.0** / **NVIDIA NanoCodec** | 内置单流解码 / **Vocos** | 12.5～50 Hz · 0.80 kbps | 无死码 FSQ 扁平单流，直接扩词表可训 |
| **极低带宽通信 / 归档** | **ZipCodec** / **Kanade (MioCodec)** / **FocalCodec (BSQ)** | 因果球面或轻量解码 | 6.25～12.5 Hz · 0.17～0.80 kbps | 亚千比特高可懂度，接受 `80～160 ms` 帧周期 |
| **连续主干与长播客** | **VibeVoice 7.5 Hz**（$\sigma$-VAE）/ **MingTok-Audio** | 连续流匹配 / 扩散解码 | 7.5～50 Hz · 连续潜空间 | 避开量化失真，直连[第 17 章](17_continuous-and-diffusion-audio-lm.md) |
| **音乐与通用全频音效** | **DAC（44.1 kHz）** / **Oobleck VAE** / **Higgs v2** | **BigVGAN v2** / **Vocos** | 25～86 Hz · 2.0～7.75 kbps | 保全全频泛音与多声部相位（[第 8 章](08_music-sfx-av-generation.md)） |

> **接力棒 → 第 4 章**：第 2 章与本章联手配齐了全模态听觉的“输入连续编码”与“输出离散编解码”两座底层地基，把声波与整数、连续向量之间的双向转换彻底打通。接下来我们正式走出底层信号表示，进入语言智能的第一场实战——单流怎么精准地“听”。下一章[第 4 章 · 语音识别、后处理文本层、同声传译与说话人智能](04_asr-translation-speaker.md)将从“5 帧拼 `"book"` 撞墙”的直觉出发，拆透 CTC / RNN-T / TDT / LLM-ASR 四大听写范式、流式防幻觉文本层、实时同声传译，以及鸡尾酒会里的声纹注册目标说话人提取。

### 配套动手微玩具与独立习题册（E03-01 ～ E03-20，共 20 题，含 CAP-03）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **20 道零 GPU 分阶练习（E03-01 ～ E03-20）**及独立系统设计大题 **`CAP-03`** 收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy02` & `toy03`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 02` 对比 RVQ `Q=1` 金属电音与 `160 ms` 硬切喀哒声；运行 `.venv/bin/python scripts/omni_lab.py toy 03` 对比粗语义量化压平普通话四声 $f_0$（均支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **打开本章完整习题与分步解析**：[第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器 · 配套习题册（20 题，含 CAP-03）](../exercises/ex03_neural-codecs-tokenizers.md)（直达 [CAP-03 系统设计大题](../exercises/ex03_neural-codecs-tokenizers.md#cap-03)）
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E03-01` 或 `check ch03`

## 原始资料与延伸阅读

1. **量化与梯度稳定化**：VQ-VAE (`arXiv:1711.00937`); FSQ (`arXiv:2309.15505`); LFQ (`arXiv:2310.05737`); BSQ (`arXiv:2406.07548`); Rotation Trick (`arXiv:2410.06424`); SimVQ (`arXiv:2411.02038`).
2. **因果流式与声学支柱**：SoundStream (`arXiv:2107.03312`); EnCodec (`arXiv:2210.13438`); DAC (`arXiv:2306.06546`); BigCodec (`arXiv:2409.05377`); Moshi & Mimi (`arXiv:2410.00037`); Qwen3-TTS-Tokenizer-12Hz (`arXiv:2601.15621`); MOSS-Audio-Tokenizer (`arXiv:2602.10934`); MiMo-Audio-Tokenizer (`arXiv:2512.23808`); SAC (`arXiv:2510.16841`).
3. **FSQ、混合量化与连续桥接**：X-Codec 2.0 (`arXiv:2502.04128`); NVIDIA NanoCodec (`arXiv:2508.05835`); NeuCodec (`arXiv:2509.09550`); VibeVoice (`arXiv:2508.19205`, `2601.18184`); MingTok-Audio (`arXiv:2511.05516`); Voxtral Codec (`arXiv:2603.25551`); Kanade / MioCodec (`arXiv:2602.00594`); Writability Probe (`arXiv:2612.14317`).
4. **超低帧率与声调保真**：FocalCodec & Stream (`arXiv:2502.04465`, `2509.16195`); Probing Low Frame Rate (`arXiv:2606.16969`); ZipCodec (`arXiv:2609.11642`); ToneUnit (`arXiv:2406.08989`); Lexical Tone Quantization (`arXiv:2604.07467`).
5. **神经声码器与流式还原**：HiFi-GAN (`arXiv:2010.05646`); BigVGAN (`arXiv:2206.04658`); Vocos (`arXiv:2306.00814`); HiFTNet (`arXiv:2309.09493`); Qwen2.5-Omni Sliding-Window DiT (`arXiv:2503.20215`).
