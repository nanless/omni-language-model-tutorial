# 第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器

🌐 **简体中文** ｜ [English](../chapters_en/03_neural-codecs-tokenizers.md)

> **前置与阅读指引**：本章承接[第 0 章](00_math-foundations.md)卷积感受野与[第 2 章](02_acoustic-frontends-ssl.md)听觉前端，建立离散音频编解码、语义-声学解耦与流式声码器的核心数学直觉。多码本自回归排布见[第 6 章](06_multistream-omni-architectures.md)，全双工调度见[第 9 章](09_full-duplex-dialogue.md)，评测口径见[第 15 章](15_evaluation-benchmarks-selection.md)，连续潜空间主干见[第 17 章](17_continuous-and-diffusion-audio-lm.md)。全章 20 道零 GPU 实验见 [`chapter03_experiments.py`](../codes/chapters/ch03/chapter03_experiments.py)，源码手册见 [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md)。

每秒 `24,000` 个采样点的连续声波不能直接送入大语言模型——一段 10 秒对话就展开为 `240,000` 步，既撑爆自注意力显存，又难以用离散词表同步完成“听写”与“开口说话”。**神经音频编解码器（Neural Audio Codec）**承担双向压缩桥的角色：编码器按数百至上千倍下采样把声波压成每秒 `6.25～50` 帧的整数编号，解码器或声码器再在数十毫秒内无咔哒还原为高保真波形。追踪贯穿本章的 `2.0 s`、`24 kHz` 单声道样例：`(1, 48000)` 波形经 `1,920×` 因果下采样变成 `(1, 25, 512)` 连续潜特征，再量化为整数矩阵 `(1, 25, Q)`，最后由因果解码器恢复为 `(1, 48000)` 波形——换成人话说，就是把 2 秒里的 `48,000` 个音量波动按每 `80 ms` 切一刀压成 `25` 帧，每帧先变成 `512` 个连续小数，再查字典压成 $Q$ 个整数页码。

### 本章核心符号速查

| 符号 | 含义与直觉 | 常见维度 / 单位 |
|---|---|---|
| $f_s,\; f_r,\; S$ | 波形采样率、离散 token 帧率与总下采样步幅（$f_r = f_s / S$） | `Hz`、`Hz`、无量纲整数 |
| $Q,\; V_q,\; R$ | 码本层数、第 $q$ 层词表大小与十进制比特率（$1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$） | 整数、整数、`bps / kbps` |
| $\mathbf{z}_{e,t},\; \mathbf{z}_{q,t},\; \mathbf{e}_{q,k}$ | 第 $t$ 帧编码器连续输出、量化后向量与第 $q$ 层第 $k$ 号码字 | $\mathbb{R}^{D}$ |
| $\operatorname{sg}[\cdot],\; \beta_{\mathrm{cmt}}$ | 停止梯度算子（前向恒等、反向导数为零）与承诺损失权重 | 算子、标量（常用 $0.25$） |
| $\mathbf{r}_q,\; Q_{\mathrm{drop}}$ | 第 $q$ 级残差向量与训练期随机截断保留的码本层数 | $\mathbb{R}^{D}$、$\{1,\dots,Q\}$ |
| $D_{\mathrm{fsq}},\; L_j,\; h_j,\; d_j$ | FSQ 瓶颈维数、第 $j$ 维离散档数、半跨度 $(L_j-1)/2$ 与取整后格点坐标 | 正整数、整数、半整数、$\{0,\dots,L_j-1\}$ |
| $K_l,\; d_l,\; C_l$ | 第 $l$ 层一维卷积核宽、空洞率与严格因果环形状态缓存帧数 | 采样/帧数 |
| $B_{\mathrm{blk}},\; B_{\mathrm{la}},\; L_{\mathrm{total}}$ | 流式解码块长、前瞻帧数与端到端首包总延迟 | 帧、帧、`ms` |

---

<a name="sec-3-1"></a>

## 3.1 重建损失与量化梯度：如何把连续潜特征稳定映射为整数

要把“波形 $\to$ 潜特征 $\to$ 离散编号 $\to$ 波形”端到端训通，必须跨过两道门槛：第一，时域均方误差会被微小相位偏移击垮，需要频域多尺度幅度损失与对抗判别器稳住听感；第二，“取最近邻编号”像阶梯一样处处平坦、导数为零，必须借助直通估计器与码本约束打通反向传播。

<a name="sec-3-1-1"></a>

### 3.1.1 多分辨率 STFT 损失：兼顾大能量基音与微弱高频擦音

把一根纯正弦波 $\sin(\omega t)$ 平移半个周期变成 $-\sin(\omega t)$，人耳听感几乎不变，但时域逐样本平方差 $\|\sin - (-\sin)\|_2^2 = 4\|\sin\|_2^2$ 直接暴涨为原信号能量的 4 倍。面对相位难以逐点对齐的高频泛音，直接优化时域 $L_2$ 会迫使网络输出趋近于零的发闷平均声波。

工程上转而在 $M$ 组不同窗长的短时傅里叶幅度谱上构造**多分辨率 STFT 损失（MR-STFT）**，把**线性谱收敛项**与**对数幅度 $L_1$ 项**成对捆绑：响亮低频基音由线性项抓稳大能量骨架，微弱高频擦音由对数项放大相对误差。拿一个 2 频点极简手算例一眼看穿：设真实幅度谱为 `[1.0, 0.01]`（强基音配微弱擦音），重建谱把擦音漏掉一半变成 `[1.0, 0.005]`——在线性谱收敛项里，差值平方和开根号再除以原范数仅为 `0.005 / 1.00005 ≈ 0.005`，几乎隐形；换到对数幅度项，第 1 频点差 `0`，第 2 频点差 $|\ln 0.01 - \ln 0.005| = \ln 2 \approx \mathbf{0.693}$，两点均值 **`0.347`**，瞬间把微弱高频失真放大近 70 倍拉到聚光灯下。

$$
\begin{aligned}
\mathcal{L}_{\mathrm{sc}}^{(m)} &= \frac{\|\mathbf{S}_m - \hat{\mathbf{S}}_m\|_{F}}{\|\mathbf{S}_m\|_{F} + \varepsilon}, \\
\mathcal{L}_{\mathrm{mag}}^{(m)} &= \frac{1}{N_m}\left\|\ln(\mathbf{S}_m + \varepsilon) - \ln(\hat{\mathbf{S}}_m + \varepsilon)\right\|_{1}
\end{aligned} \tag{3-1}
$$

> **符号速译**：$x,\hat{x}$ 为真实与重建波形；$X_m[k,\ell]$ 为第 $m$ 组短时傅里叶变换在频率索引 $k$、时间帧索引 $\ell$ 处的复数谱系数；$\mathbf{S}_m = |X_m[k,\ell]|$ 与 $\hat{\mathbf{S}}_m$ 为对应的线性幅度谱；$\|\cdot\|_F$ 为弗罗贝尼乌斯范数（就是把整张时频图每个格子的差值平方全部累加再开根号）；$N_m$ 为时频网格元素总数；$\varepsilon = 10^{-7}$ 防止除零与对数溢出。跨 $M$ 组窗长取平均便得到总损失 $\mathcal{L}_{\mathrm{MR\text{-}STFT}}$（定义见下节折叠式 3-2）。

在 `E03-01` 的 `16 kHz` 双谐波测试上（三尺度 `256 / 512 / 1024`，周期 Hann 窗与四分之一帧移），恒等输入损失为 `0.0`；纯相移下谱收敛项仅 `0.0021`（总损失 `0.3490`）；高频包络发生畸变时谱收敛项跃升至 `0.4814`（总损失 `1.3313`），清晰分辨了无害相移与真实频谱失真。

> **失效边界**：式 `(3-1)` 仅衡量幅度谱而丢弃相邻频点间的相位耦合，单独使用在 `1～3 kbps` 低码率下仍会产生明显金属嗡鸣，须与 §3.1.2 的判别器联训；同时若只取单一 STFT 窗长，短窗会糊掉低频谐波、长窗会拖糊爆破音瞬态，必须多尺度联合覆盖。

<a name="sec-3-1-2"></a>

### 3.1.2 对抗判别器与梯度平衡：消除低码率金属嗡鸣

仅靠幅度谱损失会丢弃相位耦合，在 `1～3 kbps` 低码率下容易听出金属嗡鸣。工业编解码器引入对抗训练（GAN），好比让一位**“假画师”**（声码器生成器）同时接受**三位专长不同的“鉴定专家”**（互补判别器）联合打假，倒逼重建波形以假乱真：**多周期波形判别器（MPD）**像拿质数宽度的折纸尺（周期 $p \in \{2,3,5,7,11\}$）把一维波形折成二维纸面，规律声波排成笔直竖纹、任何浊音谐波毛刺立刻露馅；**多尺度波形判别器（MSD）**退远一步，在降采样波形上审查大轮廓包络平滑度；**多尺度复谱判别器（MS-STFTD）**则拿放大镜直接对复数 STFT 实虚部做二维卷积，把关局部相位一致性。

多损失联训时若 MR-STFT 梯度范数比对抗项高出两个量级，对抗训练会形同虚设。EnCodec 采用**梯度损失平衡器**，在解码器输出端将各项梯度按滑动范数归同尺度后再加权；Mimi 进一步在 `1.1 kbps` 下取消逐点重建损失，仅凭对抗 Hinge、特征匹配与语义蒸馏获得更锐利人声。

<details data-pdf-mode="open-compact"><summary>推导证明：多尺度 MR-STFT 聚合、GAN Hinge 截断与归一化特征匹配（式 3-2 ～ 3-4）</summary>

**（1）多尺度聚合**：将式 (3-1) 在 $M$ 组兼顾短窗（锁瞬态）与长窗（锁谐波）的 STFT 配置上求均值：

$$
\mathcal{L}_{\mathrm{MR\text{-}STFT}}(x, \hat{x}) = \frac{1}{M}\sum_{m=1}^{M}\left(\mathcal{L}_{\mathrm{sc}}^{(m)} + \mathcal{L}_{\mathrm{mag}}^{(m)}\right) \tag{3-2}
$$

**（2）带间隔截断的 Hinge 对抗目标**：记 $K_D$ 个判别器为 $\{\mathcal{D}_{\phi, k}\}_{k=1}^{K_D}$、重建波形 $\hat{x} = \mathcal{G}_\theta(x)$。`max(0, 1 - D(x))` 与 `max(0, 1 + D(x̂))` 是典型的“达标即止损”铰链罚分——真样本打分越过 `+1`、假样本跌破 `-1` 后损失立刻归零，不再强推。SoundStream、EnCodec 与 Mimi 对生成器同样采用截断版 $\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}}$，当假样本打分达 `+1` 时导数归零，防止生成器过度追分毁掉音色：

$$
\begin{aligned}
\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\Big(\mathbb{E}_{x}[\max(0, 1 - \mathcal{D}_{\phi, k}(x))] \\
&\qquad + \mathbb{E}_{\hat{x}}[\max(0, 1 + \mathcal{D}_{\phi, k}(\hat{x}))]\Big), \\
\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}[\max(0, 1 - \mathcal{D}_{\phi, k}(\hat{x}))], \\
\mathcal{L}_{\mathcal{G}}^{\mathrm{std}} &= -\frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}[\mathcal{D}_{\phi, k}(\hat{x})]
\end{aligned} \tag{3-3}
$$

**（3）归一化特征匹配损失**：跨每个判别器的 $L_k$ 个中间层对齐激活统计量，稳定对抗博弈：

$$
\mathcal{L}_{\mathrm{FM}}(\mathcal{G}_\theta) = \frac{1}{K_D}\sum_{k=1}^{K_D}\frac{1}{L_k}\sum_{l=1}^{L_k} \frac{\|\mathcal{D}_{\phi, k}^{(l)}(x) - \mathcal{D}_{\phi, k}^{(l)}(\hat{x})\|_{1}}{\|\mathcal{D}_{\phi, k}^{(l)}(x)\|_{1} + \varepsilon} \tag{3-4}
$$

在 `E03-02` 手算核验中，真样本打分 `[1.2, 0.8, 0.5, 1.5]` 配弱假样本 `[-0.9, -0.4, -1.3, -0.2]` 给出 $\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} = 0.55$；生成器 `codec_hinge` 从弱假样本 `1.70` 降至强假样本 `0.15`；两层归一化特征匹配均值为 `(0.10 + 0.20) / 2 = 0.15`。

</details>

<a name="sec-3-1-3"></a>

### 3.1.3 量化与梯度回传：最近邻 VQ、直通估计 STE 与承诺拉扯

把连续语音特征变成整数，最直接的做法就像“给身高按厘米四舍五入”：提前准备一本包含 $V$ 个标准模板向量的字典（**码本** $\mathbf{E}$），每来一帧连续向量，就在字典里找距离最近的那个模板并记下它的页码。

#### 核心式 1：最近邻向量量化（VQ）

$$
\begin{aligned}
k_t^* &= \arg\min_{k \in \{1,\dots,V\}} \left\|\mathbf{z}_{e,t} - \mathbf{e}_k\right\|_2^2, \\
\mathbf{z}_{q,t} &= \mathbf{e}_{k_t^*}
\end{aligned}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $D$ | 调控 | 编码器与码本共享的单帧特征向量维度 | 正整数，常见 $256 \sim 512$ |
| $\mathbf{z}_{e,t}$ | 输入 | 编码器在第 $t$ 帧吐出的连续语音特征向量 | $\mathbb{R}^{D}$，实数向量 |
| $\mathbf{e}_k$ | 状态 | 码本中第 $k$ 号模板向量（码字） | $\mathbb{R}^{D}$，$k \in \{1,\dots,V\}$ |
| $V$ | 调控 | 码本词表大小（字典总页数） | 正整数，常用 $1{,}024 \sim 8{,}192$ |
| $k_t^*$ | 目标 | 第 $t$ 帧命中的离散整数 token 编号 | 整数，$k_t^* \in \{1,\dots,V\}$ |
| $\mathbf{z}_{q,t}$ | 目标 | 查表取出的量化后向量，送往解码器还原波形 | $\mathbb{R}^{D}$ |

> **30 秒代入验算**：沿用公式的 $1$-based 编号，设二维码本（$D=2$）有 3 个码字 $\mathbf{e}_1 = [1, -1]^\top$、$\mathbf{e}_2 = [-1, 1]^\top$、$\mathbf{e}_3 = [0, 0]^\top$，编码器第 1 帧输出 $\mathbf{z}_{e,1} = [1.2, -0.7]^\top$。分别算平方距离：到 $\mathbf{e}_1$ 为 $(0.2)^2 + (0.3)^2 = \mathbf{0.13}$；到 $\mathbf{e}_2$ 为 $(2.2)^2 + (-1.7)^2 = 7.73$；到 $\mathbf{e}_3$ 为 $1.44 + 0.49 = 1.93$。最小值在 $k=1$，因此 $k_1^* = 1$、$\mathbf{z}_{q,1} = [1.0, -1.0]^\top$（在 Python/NumPy 数组实现中按 `0`-based 下标对应帧 `0` 与码字 `0, 1, 2`，即输出索引 `0`）。

> **失效边界**：当词表 $V \ge 4{,}096$ 且未做归一化或重启保护时，远离数据分布的码字永远赢不了最近邻竞争，利用率会在数千步内跌破 `25%`（即**码本坍缩**）。

最近邻查找在每个 Voronoi 区域（特征空间里离某个码字最近的一块地盘）内部输出恒定，就像一段段水平台阶：你在台阶面上把输入向量挪动 `0.01`，落脚点依然是同一个台阶，输出变化量精确为 `0`，因此斜率（导数）几乎处处为 `0`，反向传播走到这里会彻底断流。**直通估计器（STE）**通过停止梯度算子 $\operatorname{sg}[\cdot]$ 搭起一座“前向走真值、反向走直通”的桥梁。

初学读者常会追问：**既然 STE 硬把零导数假装成单位阵 $\mathbf{I}$，为什么训练不会走歪、真的能收敛？**答案在于后文立刻配套的承诺损失——只要承诺损失把编码器输出 $\mathbf{z}_{e,t}$ 紧紧拴在最近码字 $\mathbf{z}_{q,t}$ 附近，两点靠得很近，在 $\mathbf{z}_{q,t}$ 处让重建声音变好听的梯度方向，近似也就是让 $\mathbf{z}_{e,t}$ 往好方向移动的梯度。

#### 核心式 2：直通估计器（STE）

$$
\begin{aligned}
\mathbf{z}_{q,t}^{\mathrm{STE}} &= \mathbf{z}_{e,t} + \operatorname{sg}[\mathbf{z}_{q,t} - \mathbf{z}_{e,t}], \\
\frac{\partial \mathbf{z}_{q,t}^{\mathrm{STE}}}{\partial \mathbf{z}_{e,t}} &= \mathbf{I}, \\
\frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{e,t}} &= \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}}
\end{aligned}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{z}_{q,t}^{\mathrm{STE}}$ | 目标 | 送入解码器的前向等价替代向量 | $\mathbb{R}^{D}$，数值与 $\mathbf{z}_{q,t}$ 相等 |
| $\operatorname{sg}[\cdot]$ | 调控 | 停止梯度算子（PyTorch 中的 `.detach()`） | 前向恒等，反向偏导恒为 $\mathbf{0}$ |
| $\mathcal{L}_{\mathrm{rec}}$ | 目标 | 解码器端重建损失（如 MR-STFT 加对抗损失） | 标量，非负实数 |
| $\mathbf{I}$ | 状态 | 直通替代雅可比矩阵（即多元函数的导数矩阵，此处取单位阵） | $\mathbb{R}^{D \times D}$ |

> **30 秒代入验算**：对照图 98 顶栏，设 $\mathbf{z}_e = [2.3, 1.8]$、最近码字 $\mathbf{z}_q = [2.0, 2.0]$。前向计算：$\mathbf{z}_q^{\mathrm{STE}} = [2.3, 1.8] + ([2.0, 2.0] - [2.3, 1.8]) = [2.3, 1.8] + [-0.3, 0.2] = \mathbf{[2.0, 2.0]}$，与真码字零误差；反向求导时后项加了 $\operatorname{sg}[\cdot]$ 导数为 $0$，于是 $\partial \mathbf{z}_q^{\mathrm{STE}} / \partial \mathbf{z}_e = \mathbf{I}$，下游梯度 $[0.5, -0.25]$ 原样传回编码器。

> **失效边界**：STE 强制把多元导数矩阵设为单位阵 $\mathbf{I}$，忽略了 $\mathbf{z}_e$ 与 $\mathbf{z}_q$ 之间的夹角与模长比；当两者偏差较大时，传回编码器的方向会丢失旋转力矩，可在精细微调阶段改用折叠推导中的 Rotation Trick。

![图98 VQ-VAE 前向离散不可微断点与反向直通估计、旋转技巧及 SimVQ 梯度流](../figures/fig98_concept_vq_ste_gradient.png)

**三问读懂图 98**：① **看哪条路径？** 盯紧中路 ② `argmin` 的红色断点与顶栏 ⑤ STE 高架桥；② **前反向为何不冲突？** 前向加减 $\mathbf{z}_e$ 精确抵消只传 $\mathbf{z}_q$，反向括号内梯度被 `.detach()` 截断只传单位阵；③ **底栏三张卡证明什么？** 分别对应防死码（EMA / 码本承诺）、保角传梯（Rotation Trick）与全局耦合 / 无查表量化（SimVQ / FSQ）的演进路线。

STE 救活了编码器，却把码本 $\mathbf{E}$ 绕开了——重建梯度根本碰不到字典里的码字。标准 **VQ-VAE**（`arXiv:1711.00937`）设计了一对极其精巧的对称拉扯损失：

$$
\mathcal{L}_{\mathrm{cb}} = \frac{1}{TD}\sum_{t=1}^{T}\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\|_2^2, \qquad
\mathcal{L}_{\mathrm{cmt}} = \frac{\beta_{\mathrm{cmt}}}{TD}\sum_{t=1}^{T}\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\|_2^2
$$

这里最值得拍案叫绝的机关在于 **`sg[·]` 钉住了谁**：抛开权重 $\beta_{\mathrm{cmt}}$ 不谈，这两项算出来的数值一模一样，唯一差别是反向传播时各自把一方钉死——**码本损失 $\mathcal{L}_{\mathrm{cb}}$ 钉死 $\mathbf{z}_{e,t}$**，只拽着被选中的码字 $\mathbf{e}_{k_t^*}$ 朝编码器输出跑；**承诺损失 $\mathcal{L}_{\mathrm{cmt}}$ 钉死 $\mathbf{e}_{k_t^*}$**，只拽着编码器输出朝码字靠拢（而且乘以较小的 $\beta_{\mathrm{cmt}}=0.25$ 轻拉，防止编码器太保守不敢探索特征空间）。下面两行梯度里的系数 `+2` 和 `-2` 只用高中求导就能看懂：把平方差 $\|\mathbf{z}_{e,t} - \mathbf{e}_{k}\|_2^2$ 当成 $(x - a)^2$，对 $x$ 求导得 $+2(x-a)$（承诺损失梯度带 `+2`），对 $a$ 求导因括号里带负号得 $-2(x-a)$（码本损失梯度带 `-2`）。把总损失、两项分损失及两边各自的解析梯度合并，便得到完整式 (3-5)：

#### 核心式 3：码本损失、承诺损失与解析梯度（`E03-03`）

$$
\begin{aligned}
\mathcal{L} &= \mathcal{L}_{\mathrm{rec}} + \mathcal{L}_{\mathrm{cb}} + \mathcal{L}_{\mathrm{cmt}}, \\
\mathcal{L}_{\mathrm{cb}} &= \frac{1}{TD}\sum_{t=1}^{T}\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\|_2^2, \\
\mathcal{L}_{\mathrm{cmt}} &= \frac{\beta_{\mathrm{cmt}}}{TD}\sum_{t=1}^{T}\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\|_2^2, \\
\frac{\partial \mathcal{L}}{\partial \mathbf{z}_{e,t}} &= \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}} + \frac{2\beta_{\mathrm{cmt}}}{TD}(\mathbf{z}_{e,t} - \mathbf{e}_{k_t^*}), \\
\frac{\partial \mathcal{L}_{\mathrm{cb}}}{\partial \mathbf{e}_k} &= -\frac{2}{TD}\sum_{t:\, k_t^* = k}(\mathbf{z}_{e,t} - \mathbf{e}_k)
\end{aligned} \tag{3-5}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $T,\; D$ | 输入 | 批内时间帧数与单帧特征维度（用于按元素求均值） | 正整数，元素总数 $TD$ |
| $\mathcal{L},\; \mathcal{L}_{\mathrm{rec}}$ | 目标 | 训练总损失与下游波形重建损失（经 STE 反传至编码器） | 标量，$\ge 0$ |
| $\mathcal{L}_{\mathrm{cb}}$ | 目标 | 码本损失：钉死编码器，只拽被命中的码字追赶编码器 | 标量，$\ge 0$ |
| $\mathcal{L}_{\mathrm{cmt}}$ | 目标 | 承诺损失：钉死码字，只轻拉编码器防特征模长漂移 | 标量，$\ge 0$ |
| $\beta_{\mathrm{cmt}}$ | 调控 | 承诺损失权重，平衡“编码器跟码本”的拉扯力度 | 标量，常用 $0.25$ |
| $\partial \mathcal{L}_{\mathrm{cb}} / \partial \mathbf{e}_k$ | 状态 | 第 $k$ 号码字的梯度；本批无人命中则求和为空、梯度恒为 $\mathbf{0}$ | $\mathbb{R}^{D}$ |

留意式 (3-5) 的最后一行——它正是**码本坍缩的数学判决书**：求和条件 $t:\, k_t^* = k$ 意味着“只有本批抽中了第 $k$ 号码字的帧才会给它贡献梯度”。一旦某个冷门码字远离数据云、整批没人抽中，求和项为空，它的梯度精确为 $\mathbf{0}$；从此它纹丝不动、永远赢不了下一次竞争，彻底沦为死码。

> **30 秒代入验算**：承接核心式 1 的 $1$-based 编号，取 $T=2, D=2, \beta_{\mathrm{cmt}} = 0.25$，两帧为 $\mathbf{z}_{e,1} = [1.2, -0.7]^\top$（命中 $\mathbf{e}_1 = [1,-1]^\top$，平方差 $0.13$）与 $\mathbf{z}_{e,2} = [-0.8, 0.9]^\top$（命中 $\mathbf{e}_2 = [-1,1]^\top$，平方差 $0.05$）。合计平方差 $0.18$ 除以 $TD = 4$，得 $\mathcal{L}_{\mathrm{cb}} = \mathbf{0.045}$、$\mathcal{L}_{\mathrm{cmt}} = 0.25 \times 0.045 = \mathbf{0.01125}$。承诺损失对第 1 帧第 1 维分量（`E03-03` 按 `0`-based 数组记为 $z_{e,0,0}$，命中索引记为 `[0, 1]`）的偏导为 $\frac{2 \times 0.25}{4} \times (1.2 - 1.0) = \mathbf{0.025}$，与有限差分偏差仅 $2.75 \times 10^{-12}$；未被选中的 $\mathbf{e}_3 = [0,0]^\top$ 梯度精确为 $[0,0]^\top$。

> **失效边界**：$\beta_{\mathrm{cmt}} = 0$ 时编码器模长可能相对码本无限发散；$\beta_{\mathrm{cmt}} \gg 1$ 则把全体编码输出死锁在单个静止码字上；同时，式 (3-5) 末行显示死码梯度恒为零，必须依赖 EMA 死码重启、SimVQ 或无查表量化打破僵局。

**表 3-0　离散向量量化四大工程流派机制与选型对照**

| 量化流派 | 码本参数与梯度通道 | 大词表利用率（$V \ge 4096$） | 典型适用场景 | 核心失效边界 |
|---|---|---|---|---|
| **VQ + EMA 死码重启** | 显式矩阵 + STE 直通 + 过期重置 | 中（依赖死码阈值与 $\ell_2$ 归一） | 中小码本多级 RVQ（EnCodec / DAC） | 无重启时大码本数千步内易坍缩至 $<25\%$ |
| **SimVQ（冻结基底）** | 冻结随机基底 $\mathbf{C}$ + 可训矩阵 $\mathbf{W}$ | 高（近 $100\%$，全体码字联动） | 超大单本词表（$V = 8192 \sim 65536$） | $\mathbf{W}$ 秩退化时有效表达维收缩 |
| **FSQ / BSQ（无码本）** | 零码本参数，逐维有界取整 + STE | 极高（规则格点对称铺满） | 零坍缩低显存声学/混合流（X-Codec2 / Voxtral） | 单层受刚性网格约束，极低码率略逊学习码本 |
| **Rotation Trick** | 保角旋转矩阵 $\lambda\mathbf{R}^\top$ 传梯（推导见下折页） | 高（保留编码与码字夹角信息） | 高保真少层波形与潜空间微调 | $\Vert \mathbf{z}_e\Vert _2 \to 0$ 或与码字完全反向时需数值保护 |

<details data-pdf-mode="open-compact"><summary>推导证明：码本利用率诊断、EMA 死码重启、SimVQ 全局耦合与 Rotation Trick 双镜反射（式 3-6 ～ 3-10）</summary>

**（1）码本活跃利用率与困惑度诊断（`E03-04`）**：记批内各码字命中频率为 $p_k$，活跃利用率 $U$ 与有效困惑度 $\mathrm{PPL}$ 定义为：

$$
\begin{aligned}
U &= \frac{1}{V}\sum_{k=1}^{V}\mathbb{I}(p_k > 0), \\
H &= -\sum_{k:\, p_k > 0} p_k \ln p_k, \qquad \mathrm{PPL} = \exp(H) \in [1, V]
\end{aligned} \tag{3-6}
$$

**（2）在线 EMA 更新与死码过期重启（`E03-04`）**：SoundStream 与 EnCodec 用指数滑动平均取代 $\mathcal{L}_{\mathrm{cb}}$（保留 $\mathcal{L}_{\mathrm{cmt}}$），并把计数跌破 $N_{\mathrm{dead}}$ 的冷码字直接重置为当批活跃编码向量：

$$
\begin{aligned}
N_k^{(t)} &= \gamma N_k^{(t-1)} + (1 - \gamma)\, n_k^{(t)}, \\
\mathbf{m}_k^{(t)} &= \gamma \mathbf{m}_k^{(t-1)} + (1 - \gamma)\sum_{i:\, k_i^* = k} \mathbf{z}_{e,i}, \\
\tilde{N}_k^{(t)} &= \frac{N_k^{(t)} + \varepsilon}{N_{\mathrm{tot}}^{(t)} + V\varepsilon}\, N_{\mathrm{tot}}^{(t)}, \qquad \mathbf{e}_k^{(t)} = \frac{\mathbf{m}_k^{(t)}}{\max(\tilde{N}_k^{(t)}, \varepsilon)}, \\
N_k^{(t)} &< N_{\mathrm{dead}} \implies \mathbf{e}_k^{(t)} \leftarrow \mathbf{z}_{e, r_k}
\end{aligned} \tag{3-7}
$$

符号速译：$\gamma \in (0, 1)$ 为滑动衰减率（常用 $0.99$）；$n_k^{(t)}$ 为当前批命中第 $k$ 号码字的帧数；$N_k^{(t)}$ 与 $N_{\mathrm{tot}}^{(t)} = \sum_k N_k^{(t)}$ 为滑动命中计数与总计数；$\mathbf{m}_k^{(t)}$ 为对应特征向量的滑动累积和；$\tilde{N}_k^{(t)}$ 为拉普拉斯平滑计数（$\varepsilon > 0$ 防除零）；$N_{\mathrm{dead}}$ 为死码阈值；$\mathbf{z}_{e, r_k}$ 为从当批活跃帧随机抽取的重启替换向量。

重启 $\mathbf{e}_k \leftarrow \mathbf{z}_{e, r_k}$ 时必须同步写入 $N_k^{(t)} \leftarrow \max(N_{\mathrm{dead}}, 1)$ 与 $\mathbf{m}_k^{(t)} \leftarrow N_k^{(t)}\mathbf{z}_{e, r_k}$，否则下步相除会把新码字拽回陈旧死态。在 `E03-04`（$V=32, D=4$）中，朴素查找仅激活 `4/32`（$U=0.125$、$\mathrm{PPL}=3.595$）；经 4 轮共 33 次重启后，利用率升至 `1.0`、困惑度跃至 `29.021`。

**（3）SimVQ 线性重参数化（ICCV 2025，`arXiv:2411.02038`，`E03-05`）**：直接 VQ 像 `1,000` 颗彼此散落的棋子（抽中哪颗才挪哪颗）；SimVQ 则像把所有棋子焊在一张弹性渔网上，冻结随机基底 $\mathbf{C} \in \mathbb{R}^{V \times D_c}$，只训练拉伸旋转渔网的单一共享矩阵 $\mathbf{W} \in \mathbb{R}^{D_c \times D}$ 生成有效码本 $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$，哪怕只拉动 1 颗棋子，整张网也会带着全部棋子一起变阵。记 $\mathbf{G}_{\mathrm{eff}} = \partial\mathcal{L}/\partial\mathbf{C}_{\mathrm{eff}}$：

$$
\begin{aligned}
\mathbf{C}_{\mathrm{eff}} &= \mathbf{C}\mathbf{W}, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \mathbf{C}^\top \mathbf{G}_{\mathrm{eff}}, \\
\Delta \mathbf{C}_{\mathrm{eff}} &= -\eta\left(\mathbf{C}\mathbf{C}^\top\right)\mathbf{G}_{\mathrm{eff}}
\end{aligned} \tag{3-8}
$$

符号速译：$\mathbf{C}$ 为冻结基底矩阵，$\mathbf{W}$ 为共享可训投影矩阵，$\mathbf{G}_{\mathrm{eff}}$ 为有效码本梯度，$\eta > 0$ 为学习率，$\Delta \mathbf{C}_{\mathrm{eff}}$ 为单步梯度下降引起的有效码本整体位移。哪怕本批只命中 1 个码字，只要基底内积矩阵（格拉姆矩阵）$\mathbf{C}\mathbf{C}^\top$ 对应列非零，优化器就会联动旋转全部 $V$ 个码字（`E03-05` 中直接 VQ 仅动 1 个码字，SimVQ 联动全部 `16/16` 个）。

**（4）Rotation Trick 保角保模梯度传输（ICLR 2025，`arXiv:2410.06424`，`E03-06`）**：当 $\mathbf{z}_e$ 和 $\mathbf{z}_q$ 歪着夹角时，STE 直接平移搬运梯度会偏方向；Rotation Trick 先按夹角把梯度转正、按模长比例缩放再送回编码器。记单位向量 $\hat{\mathbf{z}}_e = \mathbf{z}_e / \|\mathbf{z}_e\|_2$、$\hat{\mathbf{z}}_q = \mathbf{z}_q / \|\mathbf{z}_q\|_2$ 与角平分向量 $\hat{\mathbf{r}} = (\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q) / \|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2$。

对径退化 $\hat{\mathbf{z}}_q = -\hat{\mathbf{z}}_e$ 时另取正交单位向量 $\hat{\mathbf{u}} \perp \hat{\mathbf{z}}_e$，令 $\mathbf{R} = \mathbf{I} - 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{u}}\hat{\mathbf{u}}^\top \in \mathrm{SO}(D)$。一般情形由双 Householder 镜面反射在 $O(D)$ 复杂度内构造：

$$
\begin{aligned}
\lambda &= \frac{\|\mathbf{z}_q\|_2}{\|\mathbf{z}_e\|_2}, \qquad \mathbf{R} = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top, \\
\mathbf{z}_q^{\mathrm{rot}} &= \operatorname{sg}[\lambda \mathbf{R}]\mathbf{z}_e, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{z}_e} = \lambda \mathbf{R}^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}_q}
\end{aligned} \tag{3-9}
$$

记 $c = \hat{\mathbf{z}}_e^\top\hat{\mathbf{z}}_q$，有 $\|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2^2 = 2(1+c)$ 与 $\hat{\mathbf{r}}^\top\hat{\mathbf{z}}_e = \hat{\mathbf{r}}^\top\hat{\mathbf{z}}_q = \sqrt{(1+c)/2}$，逐项展开可证前向精确映射与正交性：

$$
\begin{aligned}
\mathbf{R}\hat{\mathbf{z}}_e &= \hat{\mathbf{z}}_e - 2(\hat{\mathbf{r}}^\top\hat{\mathbf{z}}_e)\hat{\mathbf{r}} + 2\hat{\mathbf{z}}_q(\hat{\mathbf{z}}_e^\top\hat{\mathbf{z}}_e) \\
&= \hat{\mathbf{z}}_e - (\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q) + 2\hat{\mathbf{z}}_q = \hat{\mathbf{z}}_q, \\
\mathbf{R}^\top \mathbf{R} &= \mathbf{I} + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top + 4\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top \\
&\quad - 2(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{z}}_e(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)^\top = \mathbf{I}
\end{aligned} \tag{3-10}
$$

当 $\mathbf{z}_e = [2.0, 0, 0]^\top$、$\mathbf{z}_q = [0, 1.5, 0]^\top$、上游梯度 $\mathbf{g} = [1.0, 0, 0]^\top$ 时（`E03-06`），$\lambda = 0.75$，正交与前向误差均为 $4.44 \times 10^{-16}$，反传梯度经 $\lambda\mathbf{R}^\top$ 顺时针转回 $90^\circ$ 精确得 `[0.0, -0.75, 0.0]`。

</details>

---

<a name="sec-3-2"></a>

## 3.2 量化架构与码率算术：RVQ、非均匀码本、FSQ 与混合量化

单张小码本无法无损容纳 512 维语音特征，把单表扩大到百万级又会拖垮训练与语言模型输出头。工程界发展出三条互补路径：**多级残差接力（RVQ）**、**无查表隐式标量网格（FSQ / BSQ）**，以及 2026 年异军突起的**语义 VQ + 声学 FSQ 混合双支路（Voxtral Codec）**。

![图3-A 神经音频离散化四代范式对照：单码本 VQ vs 残差 RVQ vs 隐式网格 FSQ vs Voxtral 混合](../figures/svg/svg_ch03_vq_rvq_fsq.svg)

**三问读懂图 3-A**：① **四栏按什么轴演进？** 从左到右依次为单码本 VQ、多级残差 RVQ、无码本规则格点 FSQ，以及 2026 混合 VQ+FSQ（`Voxtral Codec`）；② **几何本质差在哪？** VQ/RVQ 靠可学习的非均匀中心贴合数据分布，FSQ 靠固定超立方网格免去码本表与死码维护；③ **实际选型怎么落脚？** 极简单流选单码本/FSQ，全双工低码率弹性流选 Split-RVQ，高保真多语全模态重点关注混合 VQ+FSQ。

<a name="sec-3-2-1"></a>

### 3.2.1 均匀与非均匀比特率算术与奠基声学支柱（EnCodec / DAC / MiMo）

对比任意编解码器之前，先把帧率、层数与每层词表折算到同一把尺子——**十进制比特率**（$1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$）。为什么词表大小 $V_q$ 恰好占 $\log_2(V_q)$ 比特？因为给一本 `1,024` 页的字典编二进制 `0/1` 页码，恰好需要 `10` 位开关（$2^{10} = 1{,}024$）。工程里语言模型常使用时间优先轴序 `(B, T, Q)`，而 EnCodec、DAC、Mimi 官方接口多输出码本优先 `(B, Q, T)`，对接时需用 `swap_time_codebook_axes` 显式转置。

#### 核心式 4：均匀与非均匀 RVQ 比特率算术（`E03-11`）

$$
\begin{aligned}
f_r &= \frac{f_s}{S}, \\
R_{\mathrm{RVQ}} &= f_r \sum_{q=1}^{Q} \log_2(V_q)\ \mathrm{bps}
\end{aligned} \tag{3-11}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $f_s,\; S$ | 输入 | 输入波形采样率与编码器总下采样步幅 | `Hz`、正整数 |
| $f_r$ | 状态 | 离散 token 帧率（每秒输出几帧） | `Hz`，$f_r = f_s / S$ |
| $Q$ | 调控 | 实际启用的码本层数 | 正整数 |
| $V_q$ | 调控 | 第 $q$ 层码本的词表大小（各层可不等，即**非均匀码本**） | 正整数 $\ge 2$，贡献 $\log_2 V_q$ 比特/帧 |
| $R_{\mathrm{RVQ}}$ | 目标 | 理论载荷比特率（不含封装头） | `bps`（除以 $1{,}000$ 得 `kbps`） |

> **30 秒代入验算**：`MiMo-Audio-Tokenizer`（`arXiv:2512.23808`）在 `25 Hz` 下采用**非均匀码本 `2×1024 + 18×128`**——前 2 层各占 $\log_2 1024 = 10\ \mathrm{bit}$ 保住核心语义与粗声学，后 18 层各占 $\log_2 128 = 7\ \mathrm{bit}$ 专补细节。代入式 (3-11) 逐档核算：
>
> - **4 层截断**（`2×1024 + 2×128`）：每帧 $2\times 10 + 2\times 7 = 34\ \mathrm{bit}$，码率 $25 \times 34 = \mathbf{850\ \mathrm{bps}}$（**`0.85 kbps`**，比均匀 1024 省 `15.0%`）；
> - **8 层截断**（`2×1024 + 6×128`）：每帧 $20 + 42 = 62\ \mathrm{bit}$，码率 $25 \times 62 = \mathbf{1{,}550\ \mathrm{bps}}$（**`1.55 kbps`**，省 `22.5%`）；
> - **12 层截断**（`2×1024 + 10×128`）：每帧 $20 + 70 = 90\ \mathrm{bit}$，码率 $25 \times 90 = \mathbf{2{,}250\ \mathrm{bps}}$（**`2.25 kbps`**，省 `25.0%`）；
> - **20 层全开**（`2×1024 + 18×128`）：每帧 $20 + 126 = 146\ \mathrm{bit}$，码率 $25 \times 146 = \mathbf{3{,}650\ \mathrm{bps}}$（**`3.65 kbps`**，省 `27.0%`）。

> **失效边界**：词表 $V_q$ 翻倍仅多出 $+1\ \mathrm{bit}$/帧，却会让下游语言模型输出 Softmax 词表翻倍；非整数次幂词表（如 $3^8 = 6{,}561$）若按字节或定长位宽打包，实际存储码率会高于 $\log_2 V_q$ 理论熵下界。

声学编解码器的两大奠基支柱确立了后续所有系统的架构骨架：

- **EnCodec（`arXiv:2210.13438`）**：沿用 SoundStream 的对称卷积骨架 **SEANet + RVQ + Quantizer Dropout + 多判别器 GAN**。其 `24 kHz` 单声道版为**严格因果**结构，下采样步长 `[2, 4, 5, 8] = 320`（`75 Hz`、每帧 `13.33 ms`），配 2 层 LSTM 与 $V = 1{,}024$ 码本，$Q \in \{2,\dots,32\}$ 覆盖 `1.5～24 kbps`（`48 kHz` 立体声版为非因果模型）。
- **Descript Audio Codec（DAC，`arXiv:2306.06546`）**：通过低维因子化 $\ell_2$ 球面归一化码本与 Snake 激活（一种叠加正弦波浪的周期激活函数，天然贴合声波谐波振动，详式见 §3.5.1）把利用率推近 `100%`。需严格区分两套步长配置：**`16 kHz` 语音版**下采样步长为 **`[2, 4, 5, 8] = 320`**（`50 Hz`，12 层 RVQ，全开 `6.0 kbps`），评测表常截取前 8 层得 `4.0 kbps`（LibriSpeech `test-clean` `PESQ-WB` 达 `2.72`，`PESQ-WB` 为宽带客观音质打分、越高越清晰、满分 `4.64`），但强行截断到 `1.0 kbps`（前 2 层）时 `PESQ-WB` 会暴跌至 `1.13～1.25`；**`44.1 kHz` 通用音频版**步长为 `[2, 4, 8, 8] = 512`（`86.13 Hz`，9 层 RVQ，约 `7.75 kbps`），至今仍是音乐与全频音效重建的重要基线。

<a name="sec-3-2-2"></a>

### 3.2.2 残差向量量化（RVQ）递归与量化器随机丢弃

**残差向量量化（RVQ）**就像用十进制一位一位逼近小数：第 1 级只抓整数粗轮廓，把没表达干净的零头（残差）交给第 2 级，第 2 级的零头再交给第 3 级，最后把各级选中的码字加起来还原。8 级各含 `1,024` 码字的小字典仅需存储 `8,192` 个向量，却能组合出 $2^{80}$ 种细粒度状态。

训练期还要配套**量化器随机丢弃（Quantizer Dropout）**——如果不随机砍掉后几层，前几层就会偷懒把主干声学信息全推给后几层；每条样本随机只读前 $Q_{\mathrm{drop}}$ 级送进解码器，能强迫最重要的声学骨架老老实实排在最前面，从而一套权重即可在推理时按网速任意截断。下式末行用分贝信噪比 $\mathrm{SNR}_q$ 度量保真度：记一句直观口诀——**剩余误差能量每降到原来的 `1/10`，SNR 涨 `+10 dB`；降到 `1/100`，涨 `+20 dB`**。

#### 核心式 5：残差向量量化（RVQ）递归与分贝信噪比（`E03-08`）

$$
\begin{aligned}
\mathbf{r}_0 &= \mathbf{z}_e, \qquad \mathbf{q}_q = \mathcal{Q}_q(\mathbf{r}_{q-1}), \\
\mathbf{r}_q &= \mathbf{r}_{q-1} - \mathbf{q}_q, \\
\hat{\mathbf{z}}_{1:Q_{\mathrm{drop}}} &= \sum_{q=1}^{Q_{\mathrm{drop}}}\mathbf{q}_q, \\
\mathrm{SNR}_q &= 10\log_{10}\frac{\mathbb{E}[\|\mathbf{z}_e\|_2^2]}{\mathbb{E}[\|\mathbf{r}_q\|_2^2]}
\end{aligned} \tag{3-12}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{r}_{q-1},\; \mathbf{r}_q$ | 状态 | 进入第 $q$ 级前的剩余误差与扣除本级码字后的新残差 | $\mathbb{R}^{D}$，初始 $\mathbf{r}_0 = \mathbf{z}_e$ |
| $\mathcal{Q}_q(\cdot),\; \mathbf{q}_q$ | 调控 | 第 $q$ 级独立码本的最近邻量化器及其输出码字 | $\mathbb{R}^{D}$，$q \in \{1,\dots,Q\}$ |
| $Q_{\mathrm{drop}}$ | 调控 | 本次前向实际启用的前缀码本层数 | 整数，$\in \{1,\dots,Q\}$ |
| $\hat{\mathbf{z}}_{1:Q_{\mathrm{drop}}}$ | 目标 | 前 $Q_{\mathrm{drop}}$ 级码字累加得到的重建潜特征 | $\mathbb{R}^{D}$ |
| $\mathrm{SNR}_q$ | 目标 | 用前 $q$ 级重建后的信号与剩余误差功率比 | `dB`，每降 `10×` 误差涨 `+10 dB` |

> **30 秒手算验算（3 级残差接力表）**：用 1 维连续数 $z_e = 3.74$ 走完 3 级残差接力，直观看见误差如何逐级缩水、SNR 如何节节跃升（在 `E03-08` 的 8 维白高斯 8 级 RVQ 实测中，前 1 / 2 / 4 / 8 级累积 SNR 稳定递进为 `2.256 / 4.482 / 8.975 / 18.116 dB`，每级约 `+2.26 dB`）：

| 级数 $q$（码本步长） | 输入残差 $r_{q-1}$ | 选中码字 $q_q$ | 剩余误差 $r_q$ | 累积还原 $\hat{z}_{1:q}$ | 累积 $\mathrm{SNR}_q$ |
|---|---|---|---|---|---|
| 第 1 级（步长 `1.0`） | $3.74$ | $3.00$ | $\mathbf{0.74}$ | $3.00$ | $10\log_{10}(3.74^2/0.74^2) = \mathbf{14.07\ \mathrm{dB}}$ |
| 第 2 级（步长 `0.1`） | $0.74$ | $0.70$ | $\mathbf{0.04}$ | $3.70$ | $10\log_{10}(3.74^2/0.04^2) = \mathbf{39.42\ \mathrm{dB}}$ |
| 第 3 级（步长 `0.05`） | $0.04$ | $0.05$ | $\mathbf{-0.01}$ | **$3.75$** | $10\log_{10}(3.74^2/0.01^2) = \mathbf{51.46\ \mathrm{dB}}$ |

> **失效边界**：多级 RVQ 把单帧展成 $Q$ 层整数，下游自回归语言模型若不引入延迟模式（Delay Pattern）或轻量深度预测头（第 6 章），会导致序列长度暴涨 $Q$ 倍；此外，训练期未启用 Quantizer Dropout 的 RVQ 在推理截断时会剧烈失真。

![图14 RVQ 残差能量随码本深度的几何衰减与累积信噪比边际收益递减](../figures/fig14_ch03_rvq_residual_decay.png)

**三问读懂图 14**（`25 Hz` 四元音对数梅尔潜特征）：① **左图看哪条线？** 剩余残差能量比沿衰减包络（$\rho = 0.63$）从约 `30%` 跌至 `1.2%`；② **右图双轴对应什么？** 左蓝轴为累积 SNR（`5.4 → 19.4 dB`），右青轴为单级增益柱，第 1～2 级贡献了 `51%` 的总收益；③ **为何与 `E03-08` 线性增益不同？** 真实语音相邻帧高度相关、前几主成分集中大部分能量，而 `E03-08` 的各向同性高斯向量各维方差均等。

> **Lab 1 三步交互剧本（点击下方展开或打开全屏版）**：（1）先拖动码本层数滑块 `Q = 8 → 1`，边听音频边看实测波形 SNR 逐级跌落、音色发闷；（2）勾选「**关键反例：切换为普通话四声 /ma/ 声调轮廓**」并在 `Q=1` 下试听，直击四声基频红线如何塌成两档阶梯；（3）点击「**X-Codec 2.0 FSQ (50 Hz · 0.80 kbps)**」预设，对照无死码隐式格点在高频段留下的误差频谱。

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

> **独立全屏版**：[浏览器实验室 Lab 1：梅尔频谱与 RVQ/FSQ 实测模拟器](../assets/readme/lab/lab01_mel_rvq_codec.html)（支持离线零安装打开与共享增益试听）。

<details data-pdf-mode="open-compact"><summary>推导证明：DAC 因子化 L2 归一化单位球面恒等式（式 3-13）</summary>

1. **DAC 因子化 $\ell_2$ 归一化球面恒等式（`E03-07`）**：为消除高维查找中的码本坍缩与尺度漂移，DAC 先经线性矩阵 $\mathbf{W}_{\mathrm{in}} \in \mathbb{R}^{D \times d_c}$ 将特征投影至低维 $d_c = 8$ 得 $\mathbf{u}_t = \mathbf{z}_{e,t}\mathbf{W}_{\mathrm{in}}$，再与码字一同归一化到单位超球面 $\mathbb{S}^{d_c - 1}$：

$$
\begin{aligned}
\hat{\mathbf{u}}_t &= \frac{\mathbf{u}_t}{\|\mathbf{u}_t\|_2}, \qquad \hat{\mathbf{e}}_k = \frac{\mathbf{e}_k}{\|\mathbf{e}_k\|_2}, \\
\|\hat{\mathbf{u}}_t - \hat{\mathbf{e}}_k\|_2^2 &= 2 - 2\langle \hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \rangle
\end{aligned} \tag{3-13}
$$

符号速译：$\hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \in \mathbb{S}^{d_c - 1}$ 为单位长度投影特征与码字，$\langle \cdot,\cdot\rangle$ 为内积。欧氏最近邻等价于最大余弦相似度，输入整体放大 $5\times$ 后最近邻索引完全不变（`E03-07` 恒等误差 $8.88 \times 10^{-16}$）。

</details>

<a name="sec-3-2-3"></a>

### 3.2.3 单码本压缩与过渡代际脉络

为了避免多码本改写纯文本语言模型，单码本路线（$Q=1$）通过放大单表容量与增强解码器在亚千比特站稳了脚跟：**BigCodec**（`arXiv:2409.05377`，159M 参数，`80 Hz`，单码本 $V=8{,}192$，`1.04 kbps`）在 LibriSpeech `test-clean` 上取得 `PESQ-WB 2.68` 与 `MUSHRA 92.33`；**WavTokenizer** 在 `40/75 Hz` 以 `0.48/0.90 kbps` 做到单流高自然度；而 **Kanade / MioCodec**（`arXiv:2602.00594`）进一步将单层内容-音色解耦推向 **`171～341 bps`**，把极低码率单流带入实用区间。

早期围绕降层数、改频域或因子化拆分的探索——如 `HiFi-Codec`（分组并行浅层 RVQ）、`APCodec`（48 kHz 幅度/相位双路 iSTFT）、`Single-Codec`（`304.69 bps` 剥离全局音色）、`LFSC`（早代 21.5 Hz FSQ，已被 **NVIDIA NanoCodec** 取代）、`SpeechTokenizer`（串联语义蒸馏）、`FACodec`（多因子梯度反转）与 `U-Codec`（5 Hz 因子化残差）——共同铺平了向现代低帧率、无坍缩与混合架构过渡的道路（完整谱系与开源仓见课程站 [ecosystem.html](../site/ecosystem.html) 与 [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md)）。

<a name="sec-3-2-4"></a>

### 3.2.4 无查表隐式标量量化（FSQ / BSQ）与 Voxtral 混合 VQ+FSQ

在进入混合量化算账前，先用 3 句大白话看懂 **FSQ（有限标量量化，`arXiv:2309.15505`）**的精髓：传统 VQ 费劲维护一张上千行的可训练字典，容易饿死冷门码字；FSQ 干脆扔掉字典，直接给每一维连续小数配一把固定刻度尺，先压进有界区间，再**四舍五入卡进固定整数格**。因为每维独立切 $L_j$ 个格点天然对应 $\log_2 L_j$ 比特，所以 `D` 维组合出的隐式词表规模直接是各维档数连乘 $\prod L_j$，压根没有可训练词条，也就天生免于死码烦恼（具体逐维取整公式见下方核心式 7）。

2026 年的 **Voxtral Codec**（`arXiv:2603.25551`）把 VQ 与 FSQ 的优势直接合二为一：在 `12.5 Hz` 下拆成两条异构支路——语义支路保留 **1 级可学习 VQ**（$V_{\mathrm{sem}} = 8{,}192$）精确对齐语言内容，声学支路改用 **36 维 21 档 FSQ** 无死码刻画音色、韵律与环境细节，既避免深层 RVQ 的残差漂移，又兼顾多语高保真。先用统一的十进制比特率尺子核算混合架构的载荷分配：

#### 核心式 6：混合语义 VQ + 多维声学 FSQ 比特率算术（`E03-11`）

$$
\begin{aligned}
b_{\mathrm{sem}} &= Q_{\mathrm{sem}} \log_2 V_{\mathrm{sem}}, \\
b_{\mathrm{fsq}} &= \sum_{j=1}^{D_{\mathrm{fsq}}} \log_2 L_j, \\
R_{\mathrm{hyb}} &= f_r (b_{\mathrm{sem}} + b_{\mathrm{fsq}})\ \mathrm{bps}, \\
\eta_{\mathrm{sem}} &= \frac{b_{\mathrm{sem}}}{b_{\mathrm{sem}} + b_{\mathrm{fsq}}}
\end{aligned} \tag{3-14}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $f_r$ | 调控 | 离散 token 时间帧率 | 正实数，`Hz`（Voxtral 取 $12.5\ \mathrm{Hz}$） |
| $Q_{\mathrm{sem}},\; V_{\mathrm{sem}}$ | 调控 | 语义 VQ 支路的码本层数与词表大小 | 正整数（Voxtral 取 $1$ 与 $8{,}192$） |
| $D_{\mathrm{fsq}},\; j,\; L_j$ | 调控 | 声学 FSQ 瓶颈维数、轴索引与第 $j$ 维离散档数 | $j \in \{1,\dots,D_{\mathrm{fsq}}\}$（Voxtral 取 $D_{\mathrm{fsq}}=36, L_j=21$） |
| $b_{\mathrm{sem}},\; b_{\mathrm{fsq}}$ | 状态 | 每帧语义 VQ 比特数与声学 FSQ 比特数 | `bit / frame` |
| $R_{\mathrm{hyb}},\; \eta_{\mathrm{sem}}$ | 目标 | 合计十进制比特率与语义支路信息占比 | `bps`、`0%～100%`（对应 `hybrid_vq_fsq_bitrate`） |

> **30 秒代入验算**：核算 **`Voxtral Codec`**（$f_r = 12.5\ \mathrm{Hz}$、$Q_{\mathrm{sem}} = 1, V_{\mathrm{sem}} = 8{,}192$、$D_{\mathrm{fsq}} = 36, L_j = 21$）：
>
> - 语义支路：每帧 $b_{\mathrm{sem}} = \log_2 8{,}192 = 13.0\ \mathrm{bit}$，码率 $12.5 \times 13.0 = \mathbf{162.50\ \mathrm{bps}}$；
> - 声学支路：每维 $\log_2 21 \approx 4.3923\ \mathrm{bit}$，36 维共 $b_{\mathrm{fsq}} = 158.1234\ \mathrm{bit}$/帧，码率 $12.5 \times 158.1234 = \mathbf{1{,}976.54\ \mathrm{bps}}$；
> - 合计载荷：$162.50 + 1{,}976.54 = \mathbf{2{,}139.04\ \mathrm{bps}}$（**`2.14 kbps`**），其中语义仅占 $\eta_{\mathrm{sem}} = 13.0 / 171.1234 = \mathbf{7.60\%}$，声学占 **`92.40%`**——主语言模型只需轻装预测 `7.6%` 的语义流，再由并行声学头高效补齐 FSQ 格点。

> **失效边界**：声学 FSQ 若一次性展开过多维度（如 36 维独立预测），后端解码器须采用分组预测或连续流匹配辅助建模，否则逐维自回归开销会抵消低帧率收益。

算清了比特预算，再把 FSQ 拆成**三小步**看透——它不仅省掉了码本矩阵，而且因为压根没有可训练字典，也就**天生不存在“无人选中就零梯度”的孤儿死码参数**：

- **第 1 步 · 有界压缩（为什么乘 $h_j\tanh(z_j)$）**：$\tanh(z_j)$ 把任意实数平滑压进 $(-1, +1)$，再乘半跨度 $h_j = (L_j - 1)/2$ 刚好落进对称盒子 $(-h_j, h_j)$，既防止编码器输出跑飞（直接省掉承诺损失 $\mathcal{L}_{\mathrm{cmt}}$），又为等距切档做好准备。
- **第 2 步 · 平移取整再还原（以偶数档 $L_j = 4,\ h_j = 1.5$ 正面演示为何必须先 `+ h_j`）**：如果漏掉 `+ 1.5`，直接对开区间 $(-1.5, 1.5)$ 四舍五入，结果只能落在 `{-1, 0, +1}` 仅仅 3 档，平白丢掉 1 档刻度！先加 `1.5` 把开区间平移到 $(0, 3)$ 再四舍五入，就能稳稳拿到 `{0, 1, 2, 3}` 整整 4 个编号，最后减 `1.5` 除以 `1.5` 还原回对称坐标 `{-1, -1/3, +1/3, +1}`：

$$
u_j = h_j \tanh(z_j) \in (-h_j, h_j) \;\longrightarrow\; d_j = \operatorname{clip}\!\left(\operatorname{round}(u_j + h_j),\, 0,\, L_j - 1\right) \;\longrightarrow\; \hat{z}_j = \frac{d_j - h_j}{h_j}
$$

式中 $h_j = (L_j - 1)/2$ 为半跨度，$d_j \in \{0,\dots,L_j-1\}$ 为平移取整后的非负格点整数，$\hat{z}_j \in [-1, +1]$ 为还原后的对称离散坐标。

- **第 3 步 · 混合进制打包（像“小时–分钟–秒”换算总秒数）**：把 $D_{\mathrm{fsq}}$ 维整数坐标 $(d_1,\dots,d_{D_{\mathrm{fsq}}})$ 编成单个 token 编号 $I$ 时，就像把“小时–分钟–秒”换算成总秒数——每一位乘以后面所有位的进率连乘 $\prod_{r=j+1}^{D_{\mathrm{fsq}}} L_r$ 再相加。三步合并得到式 (3-15)：

#### 核心式 7：有限标量量化（FSQ）隐式网格与混合进制双射（`E03-09`）

$$
\begin{aligned}
u_j &= h_j \tanh(z_j), \qquad h_j = \frac{L_j - 1}{2}, \\
d_j &= \operatorname{clip}\!\left(\operatorname{round}(u_j + h_j),\; 0,\; L_j - 1\right), \\
\hat{z}_j &= \frac{d_j - h_j}{h_j}, \qquad V_{\mathrm{FSQ}} = \prod_{j=1}^{D_{\mathrm{fsq}}} L_j, \\
I &= \sum_{j=1}^{D_{\mathrm{fsq}}} d_j \prod_{r = j+1}^{D_{\mathrm{fsq}}} L_r
\end{aligned} \tag{3-15}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $D_{\mathrm{fsq}},\; j,\; r$ | 调控 | FSQ 瓶颈总维数、当前维索引与进位连乘高位索引 | $j \in \{1,\dots,D_{\mathrm{fsq}}\}$，$r \in \{j+1,\dots,D_{\mathrm{fsq}}\}$；末项 $j=D_{\mathrm{fsq}}$ 空乘积约定为 $1$ |
| $z_j$ | 输入 | 编码器投射到 FSQ 低维瓶颈后的第 $j$ 维连续标量 | 实数 |
| $L_j,\; h_j$ | 调控 | 第 $j$ 维划分的离散档数与对称半跨度 $(L_j - 1)/2$ | 整数 $\ge 2$、半整数 |
| $u_j,\; d_j$ | 状态 | 有界压缩值 $(-h_j, h_j)$ 与平移取整后的非负格点整数 | $u_j \in (-h_j, h_j)$、$d_j \in \{0,\dots,L_j-1\}$ |
| $\hat{z}_j$ | 目标 | 还原到 $[-1, +1]$ 的离散格点坐标（反向仍用 STE 传梯） | $\{-1, \dots, +1\}$ |
| $I,\; V_{\mathrm{FSQ}}$ | 目标 | 混合进制打包出的单一 token 编号与总隐式词表规模 | $I \in \{0,\dots,V_{\mathrm{FSQ}}-1\}$ |

> **30 秒手算验算**：
>
> **① 2 维连续输入走完 `tanh → +h → round → 还原` 全流程**：取 2 维连续特征 $\mathbf{z} = [1.2,\ -0.5]$、均匀四档 `L = [4, 4]`（半跨度 $h_j = (4-1)/2 = 1.5$，总隐式词表 $V_{\mathrm{FSQ}} = 4\times 4 = 16$），逐列代入式 `(3-15)` 得格点 `(3, 1)`，打包编号 $I = 3\times 4 + 1 = \mathbf{13}$：

| 维度 $j$ | 连续输入 $z_j$ | 有界压缩 $u_j = 1.5\tanh(z_j)$ | 平移 $u_j + 1.5$ | 取整格点 $d_j$ | 还原坐标 $\hat{z}_j = (d_j - 1.5)/1.5$ |
|---:|---:|---:|---:|---:|---:|
| $j=1$ | $+1.20$ | $1.5 \times 0.8337 = +1.2505$ | $2.7505$ | **`3`** | **`+1.0000`** |
| $j=2$ | $-0.50$ | $1.5 \times (-0.4621) = -0.6932$ | $0.8068$ | **`1`** | **`-0.3333`**（$-1/3$） |

> **② 算 X-Codec 2.0 / NeuCodec 词表与 3D 混合进制打包**：取 $D_{\mathrm{fsq}} = 8$ 维均匀四档 `levels = [4]*8`（每维 $h_j = 1.5$），总词表 $V_{\mathrm{FSQ}} = 4^8 = \mathbf{65{,}536}$（每帧 $\log_2 65536 = 16\ \mathrm{bit}$）；在 `50 Hz` 下码率为 $50 \times 16 = \mathbf{800.0\ \mathrm{bps}}$，相对 `16 kHz / 16-bit` PCM（`256,000 bps`）压缩达 **`320×`**。再看 3D 混合进制 `L = [3, 4, 3]`（$V_{\mathrm{FSQ}} = 36$），将格点坐标 `(2, 1, 2)` 逐位拆表核算得总编号 **`29`**（反解 $29 \bmod 3 = 2$、$9 \bmod 4 = 1$、$2 \bmod 3 = 2$，往返误差精确为 `0.0`）：

| 维度 $j$ | 档数 $L_j$ | 格点坐标 $d_j$ | 后位进率连乘 $\prod_{r>j} L_r$ | 本位贡献 |
|---|---|---|---|---|
| $j=1$（高位） | $3$ | $2$ | $4 \times 3 = 12$ | $2 \times 12 = 24$ |
| $j=2$（中位） | $4$ | $1$ | $3$ | $1 \times 3 = 3$ |
| $j=3$（低位） | $3$ | $2$ | $1$（空乘积） | $2 \times 1 = 2$ |
| **合计编号 $I$** | **$V_{\mathrm{FSQ}} = 36$** | **`(2, 1, 2)`** | — | **$24 + 3 + 2 = \mathbf{29}$** |

> **失效边界**：对偶数档位（如 $L_j = 4, h_j = 1.5$），若漏掉“先加 $h_j$ 平移再取整”，开区间 $(-1.5, 1.5)$ 端点不可达会导致每维丢失 1 档刻度（$4$ 档退化成 $3$ 档、$2$ 档直接坍缩为单点）；此外，过度拉大 $\prod L_j$ 会使单流 Softmax 词表膨胀，且 `neucodec` 底层实现采用小端序基，复现官方 ID 时须对齐端序。

FSQ 催生了多款低显存工业标杆：**X-Codec 2.0**（`arXiv:2502.04128`）融合语义与声学特征后接 `[4]*8` 单流 FSQ，让纯文本 LLM 免改结构即可发声；**NeuCodec**（`arXiv:2509.09550`，Apache-2.0）同样采用 8 维 `[4]*8` 在 `50 Hz` 达 `800 bps`，其 42M 蒸馏版编码实时率 **RTF**（Real-Time Factor，计算耗时除以音频时长，越小于 `1` 越快于实时）仅 `0.003`，即处理 1 秒音频仅耗 3 毫秒；**NVIDIA NanoCodec**（`arXiv:2508.05835`）则以 `12.5 Hz` 因果 FSQ 正式接替旧代 LFSC，成为低帧率 FSQ 实时标杆。

![图91 离散音频量化的两种几何哲学：多级 RVQ 残差逼近与 FSQ 隐式整数格点](../figures/fig91_concept_rvq_fsq_geometry.png)

**三问读懂图 91**：① **左右两图画了什么空间？** 左图是可学习码本的逐级残差折线，右图是固定超立方标量网格；② **为何 FSQ 不存在永久死码参数？** 因为格点由取整运算隐式生成，无需单独更新每个中心；③ **满格点是否自动等于高利用率？** 不是，若编码器把全部帧压进同一格点，64 个格点依然只会命中 1 个。

![图15 活跃码本利用率与归一化信息熵在朴素 VQ、EMA 死码重启与 FSQ 下的演化对比](../figures/fig15_ch03_codebook_collapse_vs_fsq.png)

**三问读懂图 15**（$V = 64$、60 步漂移仿真）：① **左图看哪三条曲线？** 末批活跃利用率：朴素 VQ 仅 `62.5%`（40/64），EMA 重启恢复至 `92.2%`（59/64），FSQ `[4,4,4]` 达 `100%`（64/64）；② **右图纵轴说明什么？** 归一化熵 $H / \ln V$ 衡量命中均匀度，三者分别为 `82.04%`、`93.23%` 与 `93.08%`；③ **实验结论是什么？** 既要看覆盖多少格点，也要看频数是否均匀。

<details data-pdf-mode="open-compact"><summary>推导证明：LFQ 双项熵博弈与 BSQ 球面二值误差上界（式 3-16、3-17）</summary>

**（1）无查表量化（LFQ，`arXiv:2310.05737`）双项熵正则**：每维取 $L_j = 2$ 得二值符号 $\hat{\mathbf{z}} = \operatorname{sign}(\mathbf{z}) \in \{-1, +1\}^{D_{\mathrm{fsq}}}$，软概率 $P(b_j=1\mid z_j) = \sigma(2z_j / T_{\mathrm{temp}})$。第一项压低单帧不确定度，第二项拉高批边缘熵：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{ent}} &= \mathbb{E}_{\mathbf{z}}\!\left[H\!\left(q(c \mid \mathbf{z})\right)\right] \\
&\quad - \gamma\, H\!\left(\mathbb{E}_{\mathbf{z}}\!\left[q(c \mid \mathbf{z})\right]\right)
\end{aligned} \tag{3-16}
$$

符号速译：$q(c \mid \mathbf{z})$ 为隐式二值码字 $c$ 的软分配概率分布，$H(\cdot)$ 为香农熵，$\gamma > 0$ 为批多样性权重。

**（2）二值球面量化（BSQ，`arXiv:2406.07548`，`E03-09`）**：先投射到单位球面 $\mathbf{u} = \mathbf{z} / \|\mathbf{z}\|_2$（需排除零向量），再取符号缩至内接超立方顶点 $\hat{\mathbf{u}} = \frac{1}{\sqrt{D_{\mathrm{fsq}}}}\operatorname{sign}(\mathbf{u})$。由范数不等式 $\|\mathbf{u}\|_1 \ge \|\mathbf{u}\|_2 = 1$ 得紧致平方误差上界：

$$
\begin{aligned}
\hat{\mathbf{u}} &= \frac{1}{\sqrt{D_{\mathrm{fsq}}}}\operatorname{sign}\!\left(\frac{\mathbf{z}}{\|\mathbf{z}\|_2}\right), \\
\|\mathbf{u} - \hat{\mathbf{u}}\|_2^2 &= 2 - \frac{2}{\sqrt{D_{\mathrm{fsq}}}}\|\mathbf{u}\|_1 \le 2\left(1 - \frac{1}{\sqrt{D_{\mathrm{fsq}}}}\right)
\end{aligned} \tag{3-17}
$$

在 FocalCodec 的 $D_{\mathrm{fsq}}=13$（$V=8{,}192$）上，理论上界为 `1.445300`，`E03-09` 实测最大平方误差为 `0.665195`。

</details>

<a name="sec-3-2-5"></a>

### 3.2.5 听觉对照（Group A）：亲耳听出 RVQ 深度与 FSQ 格点失真

> **听觉对照（Group A，回锚式 `3-12` 与式 `3-15`）**：本组 6 段 `16 kHz`、`2.56 s` 确定性对照音频基于真实英文女声 `en_female_clean.wav`（LibriVox Public Domain Mark 1.0）经 `25 Hz` 梅尔谱 RVQ 与 FSQ 量化重建生成（[`MANIFEST.json`](../codes/chapters/ch03/audio/MANIFEST.json)，共享唯一导出增益 `0.341059`）。**音量提醒：`ch03_fsq_3level.wav`（RMS `-22.73 dBFS`、Peak `-1.41 dBFS`）体感明显偏响，播放前请先调低音量！** 推荐按三步试听：① 先听干净基准 `0.00～2.56 s` 记住清亮齿擦音；② 顺听 `Q=1 → Q=2 → Q=4`，盯紧 `0.40～1.80 s` 连续语流感受发闷感逐级退去；③ 对比 `fsq_3level`（`0.60～1.60 s` 粗糙台阶感）与 `fsq_8level`（平滑贴近 `RVQ Q=4`），最后用 2 段公有领域真人切片（[`MANIFEST.json`](../assets/audio/real_voice/MANIFEST.json)）对照自然气声与微颤。

| 试听文件（真实英文女声 `en_female_clean.wav`，共享增益 `0.341059`） | RMS / Peak（dBFS） | MR-STFT 损失 | 该听哪一处失真 |
|---|---:|---:|---|
| [`ch03_ref_clean.wav`](../codes/chapters/ch03/audio/ch03_ref_clean.wav) | $-27.67$ / $-11.28$ | $0.0000$ | 真实英文女声基准：听清辅音擦音亮度与自然语流共振峰 |
| [`ch03_rvq_q1_50bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q1_50bps.wav) | $-34.74$ / $-21.59$ | $1.7461$ | 全段语流：单级 RVQ 仅留粗谱包络，高频发闷且能量回落 |
| [`ch03_rvq_q2_100bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q2_100bps.wav) | $-30.92$ / $-14.89$ | $1.5924$ | 连续音节段：第 2 级补回主要共振峰轨迹，发闷感明显减轻 |
| [`ch03_rvq_q4_200bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q4_200bps.wav) | $-30.95$ / $-15.39$ | $1.4067$ | 全段对照：4 级残差补齐细部纹理，为本组 MR-STFT 损失最低 |
| [`ch03_fsq_3level.wav`](../codes/chapters/ch03/audio/ch03_fsq_3level.wav) | $-22.73$ / $-1.41$ | $2.4343$ | 音节过渡处：3 档粗 FSQ 格点大幅跳变，听出明显粗糙台阶感 |
| [`ch03_fsq_8level.wav`](../codes/chapters/ch03/audio/ch03_fsq_8level.wav) | $-30.54$ / $-16.21$ | $1.4251$ | 全段对照：8 档细 FSQ 过渡平滑自然，失真紧贴 `RVQ Q=4` |

注：RVQ 的 `50 / 100 / 200 bps` 只计索引载荷；本组实测中 **`RVQ Q=4`（`1.4067`）略优于 `FSQ 8-level`（`1.4251`）**，且重建同时带有分级相位扰动（RVQ 上限 `0.65 / 0.35 / 0.12 rad`，FSQ 上限 `0.42 / 0.06 rad`），听感改善反映量化与相位协同提升。真人对照切片 [`rv_001_20.wav`](../assets/audio/real_voice/rv_001_20.wav)（重点听自然换气与擦音瞬态）与 [`rv_001_50.wav`](../assets/audio/real_voice/rv_001_50.wav)（重点听连续语流基频微颤）进一步说明真实人声高频细节脆弱，生产环境通常需要 $Q \ge 4$ 或神经声码器重建相位。

---

<a name="sec-3-3"></a>

## 3.3 语义-声学解耦与主流架构支柱：Mimi、Qwen3-TTS-12Hz 与 MOSS

纯声学编解码器直接送入语言模型容易引发高词错率与吞字：同一个词只要混响或音色略微变化，产生的声学码元就会大相径庭，消耗语言模型的语义建模容量。现代语音 Tokenizer 的核心任务，是在极低帧率下把**“说了什么（语义）”**和**“怎么说的（音色与声学细节）”**拆解清楚。

<a name="sec-3-3-1"></a>

### 3.3.1 Mimi 并行 Split-RVQ 与 WavLM 余弦蒸馏

早期串联方案（如 SpeechTokenizer）把语义蒸馏压在第 0 层 `CB0`，再把残差 $\mathbf{r}_1 = \mathbf{z}_t - \mathbf{q}_0$ 交给后续层 `CB1..7`。因为后层吃的是“原特征减掉语义码字”，声学重建梯度会顺着减号直接倒灌进 `CB0` 把语义码字染脏，导致音素辨别与音质彼此拉锯。**Mimi**（Kyutai，`arXiv:2410.00037`）改用严格因果 `12.5 Hz`（每帧 `80 ms`，总步幅 `1,920`）并行 **Split-RVQ**：相当于把共享潜特征 $\mathbf{z}_t \in \mathbb{R}^{512}$ 复印两份，分别送给语义支路与声学支路各量化各的，最后直接相加送入因果解码器。两种拓扑一对比便一目了然：

```text
串联 RVQ（残差打架）:   z_t ──→ CB0(语义) ──→ 残差 r1 = z_t - q0 ──→ CB1..7(声学)   [声学梯度沿减号倒灌 CB0]
并行 Split-RVQ（Mimi）: z_t ──┬─→ W_in^sem ─→ CB0(语义) ──────────→ W_out^sem ─┐
                              └─→ W_in^ac  ─→ CB1..7(独立声学RVQ) ─→ W_out^ac  ─┴─→ (+) ─→ 因果解码器
```

为免 0-based 代码习惯与 1-based 数学公式打架，先明确两套编号对应：语义支路 `CB0` 对应公式里的 $q=1$，声学支路 `CB1..Q-1` 对应 $q=2,\dots,Q$；而声学支路入口处的初始输入记作 $\mathbf{r}_t^{(1)} = \mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}$（上标 `(1)` 表示刚进入声学支路第 1 站、尚未扣除任何声学码字，与式 3-12 的 $\mathbf{r}_0$ 角色一致）。把 6 条方程拆成三小步读懂：

- **第 1 步（语义支路 1-VQ）**：只用 $\mathbf{W}_{\mathrm{in}}^{\mathrm{sem}}$ 投影查 `CB0`（$q=1$），再经 $\mathbf{W}_{\mathrm{out}}^{\mathrm{sem}}$ 投回主干维度得 $\hat{\mathbf{z}}_t^{\mathrm{sem}}$；
- **第 2 步（声学支路独立 RVQ）**：绕开语义残差，直接从 $\mathbf{r}_t^{(1)} = \mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}$ 起步做 $q=2,\dots,Q$ 残差递推并累加投回得 $\hat{\mathbf{z}}_t^{\mathrm{ac}}$；
- **第 3 步（无残差冲突相加）**：把两路重建向量直接相加得到总特征：

$$
\hat{\mathbf{z}}_t = \hat{\mathbf{z}}_t^{\mathrm{sem}} + \hat{\mathbf{z}}_t^{\mathrm{ac}}
$$

式中 $\hat{\mathbf{z}}_t^{\mathrm{sem}}$ 与 $\hat{\mathbf{z}}_t^{\mathrm{ac}}$ 分别承载语义与声学重建分量。将三步合并写成完整式 (3-19)：

<details data-pdf-mode="open-compact"><summary>推导证明：Mimi 10 层因果 SEANet 步幅链与纯卷积感受野递推（式 3-18）</summary>

1. **严格因果步长链与感受野（`E03-10`）**：Mimi 在进入 8 层 `10 s` 滑窗因果 Transformer 产出 $\mathbf{z}_t$ 之前，先经过 10 层因果 SEANet：首层 `(7,1,1)`、四组 `残差(3,1,1) + 下采样(2s,s,1)`（步幅 `4, 5, 6, 8`）与尾层 `(3,1,1)`，步幅累积 $960$（`25 Hz`），再经末端步长 `2` 卷积 `(4,2,1)` 降至 `12.5 Hz`。按 $R_l = R_{l-1} + (k_l - 1)S_{l-1}$ 逐级递推，进入注意力前的纯卷积感受野精确为 `4,280` 采样点（`178.33 ms`）：

$$
\begin{aligned}
S_{\mathrm{SEANet}} &= 4 \times 5 \times 6 \times 8 = 960\ (25\ \mathrm{Hz}), \\
S_{\mathrm{Mimi}} &= 960 \times 2 = 1{,}920\ (12.5\ \mathrm{Hz}), \\
R_{\mathrm{SEANet}} &: 7 \to 16 \to 60 \to 320 \to 2{,}360 \to 4{,}280\ \mathrm{smp}
\end{aligned} \tag{3-18}
$$

符号速译：$S_{\mathrm{SEANet}}$ 与 $S_{\mathrm{Mimi}}$ 为 10 层 SEANet 累计步幅与整网总下采样步幅；$R_{\mathrm{SEANet}}$ 为逐级递推得到的纯卷积感受野采样点数（`smp`）。

</details>

#### 核心式 8：Mimi Split-RVQ 语义-声学并行双流（`E03-10`）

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

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{z}_t$ | 输入 | 因果 SEANet + Transformer 在第 $t$ 帧输出的共享潜特征 | $\mathbb{R}^{D}$（Mimi 取 $D=512$，12.5 Hz） |
| $d_c$ | 调控 | 码本压缩子空间维度（先投影进低维空间 $\mathbb{R}^{d_c}$ 查表，再投回 $\mathbb{R}^{D}$） | 正整数，$d_c \le D$（Mimi 默认 $d_c = 256$） |
| $\mathbf{W}_{\mathrm{in}}^{\mathrm{sem}},\; \mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}$ | 调控 | 切分语义与声学子空间的并行输入线性投影矩阵 | $\mathbb{R}^{D \times d_c}$ |
| $\mathbf{W}_{\mathrm{out}}^{\mathrm{sem}},\; \mathbf{W}_{\mathrm{out}}^{\mathrm{ac}}$ | 调控 | 查表后将低维码字还原回主干维度的输出线性投影矩阵 | $\mathbb{R}^{d_c \times D}$ |
| $\mathbf{e}_{q,k},\; \mathbf{r}_t^{(q-1)}$ | 状态 | 第 $q$ 层第 $k$ 号低维码字，以及声学支路进入第 $q$ 级前的残差向量 | 均在 $\mathbb{R}^{d_c}$；上标 `(1)` 标示刚进入声学支路、尚未减任何声学码字的初值 $\mathbf{r}_t^{(1)}$ |
| $v_{t,1},\; v_{t,q}$ | 目标 | 第 $t$ 帧的语义 token（`CB0`，即 $q=1$）与声学残差 token（`CB1..Q-1`，即 $q=2\dots Q$） | 整数 $\in \{1,\dots,2048\}$（11 bit） |
| $\hat{\mathbf{z}}_t^{\mathrm{sem}},\; \hat{\mathbf{z}}_t^{\mathrm{ac}}$ | 状态 | 两条支路在 $\mathbb{R}^{d_c}$ 查表并经输出投影还原回 $\mathbb{R}^{D}$ 的重建向量 | $\mathbb{R}^{D}$ |
| $\hat{\mathbf{z}}_t$ | 目标 | 语义与声学支路无残差冲突相加后的总重建特征 | $\mathbb{R}^{D}$，送入因果解码器 |

> **30 秒代入验算**：先做一个 2 维真查表热身——设共享潜态经两条投影切出语义子向量 $\mathbf{u}^{\mathrm{sem}} = [0.9, -0.2]$（查语义码本 `CB0` 的 2 个候选 `[1, 0]` 与 `[0, 1]`，到 `[1, 0]` 平方距 `0.05` 最小，命中 `[1, 0]`）与声学子向量 $\mathbf{r}^{(1)} = [-0.8, 0.7]$（完全不吃语义残差 `[-0.1, -0.2]`，查声学码本 `CB1` 的 `[-1, 1]` 与 `[1, 1]`，到 `[-1, 1]` 平方距 `0.13` 最小，命中 `[-1, 1]`），两路各自投回原空间后直接相加即可。同理看 8 维共享潜态 $\mathbf{z}_t = [1.2, -0.5, 0.8, 0.3,\; 2.0, -1.1, 0.4, -0.9]$（$D=8, d_c=4$）：语义支路 `CB0` 只读前 4 维产出 $[1.0, -0.5, 0.8, 0.2, 0, 0, 0, 0]$；声学支路取 $\mathbf{r}_t^{(1)} = [2.0, -1.1, 0.4, -0.9]$（跳过语义残差 $[0.2, 0, 0, 0.1]$）顺次量化为 `CB1..3` 产出 $[0, 0, 0, 0, 1.9, -1.0, 0.4, -0.8]$；两路相加得 $[1.0, -0.5, 0.8, 0.2, 1.9, -1.0, 0.4, -0.8]$。在 `E03-10`（64 帧 8 维）实测中，并行重构 MSE 为 `0.196548`，且声学码本对语义蒸馏损失的梯度严格为零。

> **失效边界**：并行相加不自动保证两条支路统计独立；若不施加下方的语义蒸馏目标，网络会把大量声学信息塞进 `CB0`，导致语义流退化。

![图99 串联 RVQ 残差梯度冲突与 Mimi 因果并行 Split-RVQ 语义-声学解耦架构对比](../figures/fig99_concept_split_rvq_mimi.png)

**三问读懂图 99**：① **上下两栏核心差别在哪？** 上栏串联 RVQ 中 `CB0` 的残差直接灌给 `CB1..7` 造成梯度打架；下栏并行 Split-RVQ 让两路直接各自读取共享潜态 $\mathbf{z}_t$ 后在 `+` 号汇合；② **`+` 号上下两个框为何形状不同？** 上方黄框是传输用离散索引 `(B, 8, 12.5T)`（`1.1 kbps`），下方白框是查表求和后的连续潜特征 `(B, 512, 12.5T)`；③ **教师模型会影响流式因果性吗？** 不会，非因果 `WavLM-L6` 只在训练期计算蒸馏损失，线上推理仅运行严格因果编码器。

训练期 Mimi 用冻结的离线教师 WavLM-Large 第 6 层（核宽 8、步幅 4 池化对齐至 `12.5 Hz`）监督语义支路。这里有两个关键点：第一，采用**余弦距离**而非欧氏距离，是因为余弦只比两个特征向量的方向是否一致，不受向量模长缩放干扰；第二，离线双向教师 WavLM **绝不破坏线上因果性**——老师只在训练期负责批改卷子，上线推理时老师直接下班不进场：

$$
\begin{aligned}
\mathbf{p}_t &= \hat{\mathbf{z}}_t^{\mathrm{sem}}\mathbf{P}, \\
\mathcal{L}_{\mathrm{distill}} &= \frac{1}{T}\sum_{t=1}^{T}\left(1 - \frac{\langle \mathbf{p}_t,\; \bar{\mathbf{h}}_t^{(6)}\rangle}{\|\mathbf{p}_t\|_2\, \|\bar{\mathbf{h}}_t^{(6)}\|_2}\right)
\end{aligned} \tag{3-20}
$$

> **符号速译**：$\mathbf{P} \in \mathbb{R}^{512 \times 1024}$ 为可训练线性对齐矩阵；$\bar{\mathbf{h}}_t^{(6)}$ 为池化对齐到 `12.5 Hz` 的 WavLM-Large 第 6 层教师特征；余弦距离值域 $[0, 2]$，`E03-10` 实测蒸馏损失为 `0.208828`，且对声学层 $q \ge 2$ 梯度恒为零。

<details data-pdf-mode="open-compact"><summary>推导证明：Mimi 三档推理期截断码率核算（式 3-21）</summary>

1. **Mimi 三档截断码率陷阱（`E03-11`）**：Mimi 官方权重支持最高 $Q = 32$ 并在推理期任意截断（$f_r = 12.5\ \mathrm{Hz}, V_q = 2{,}048 \Rightarrow 11\ \mathrm{bit}$）：

$$
\begin{aligned}
R_{\mathrm{Mimi}}(6) &= 12.5 \times 6 \times 11 = 825\ \mathrm{bps}\ (75\ \mathrm{tok/s}), \\
R_{\mathrm{Mimi}}(8) &= 12.5 \times 8 \times 11 = 1{,}100\ \mathrm{bps}\ (100\ \mathrm{tok/s}), \\
R_{\mathrm{Mimi}}(16) &= 12.5 \times 16 \times 11 = 2{,}200\ \mathrm{bps}\ (200\ \mathrm{tok/s})
\end{aligned} \tag{3-21}
$$

符号速译：$R_{\mathrm{Mimi}}(Q)$ 为截断保留前 $Q$ 层码本时的十进制载荷比特率（`bps`），括号内为对应的每秒 token 发射速率（`tok/s`）。

</details>

![图16 Mimi 三种码本深度与 Qwen-TTS-12Hz 的码率和重建指标（Mimi 8 层整列取自 SAC 表 1 单源）](../figures/fig16_ch03_mimi_three_bitrates.png)

**三问读懂图 16**：① **左图为何不能直接把 6/8/16 层当单变量曲线？** 三列来自不同论文的独立复测管线——6 层出自 DualCodec 表 3，8 层整列均取自 SAC 表 1 单源（`arXiv:2510.16841`，`PESQ-WB 2.26 / STOI 0.91 / UTMOS 3.63`），16 层出自 Qwen3-TTS 表 4（与 Llasa 表 1 及 FlowTokenizer 表 8 的单源完整列对照见下方表 3-1 注记）；② **右图双纵轴说明什么？** `12.5 Hz` 下码本数从 6 扩到 16，token 速率从 `75` 线性涨至 `200 tok/s`；③ **唯一严格同表对比在哪？** 最右侧两列均来自 `Qwen3-TTS` 表 4（同为 `2.20 kbps / 200 tok/s`），`Qwen3-TTS-Tokenizer-12Hz` 的 `PESQ-WB` 比 Mimi 16 层高出 `0.33`（`3.21` vs `2.88`）。

<a name="sec-3-3-2"></a>

### 3.3.2 2026 八大核心支柱：四因果流式 + 四低码率/FSQ/连续路线

在逐个展开前，先用一张 **2×2 四象限定位卡** 10 秒看清截至 `2026-12-25` 的 8 个代表支柱各自站在什么位置（完整开源仓、四层许可与复现脚本见 [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md) 与 [ecosystem.html](../site/ecosystem.html)）：

| | **多码本 RVQ / 混合架构（追求高音质与弹性截断）** | **单流 FSQ / 极低码率 / 连续潜空间（追求极简主干）** |
|---|---|---|
| **严格因果流式**（实时全双工对话主力） | `MOSS-Audio-Tokenizer`（含 `Nano`）、`Qwen3-TTS-Tokenizer-12Hz`、`Mimi`、`EnCodec` | `NVIDIA NanoCodec`（因果 FSQ）、`ZipCodec`（6.25 Hz 因果）、`Voxtral Codec`（混合 VQ+FSQ） |
| **非流式 / 离线高保真或连续桥接** | `DAC`（语音/音乐奠基）、`MiMo-Audio-Tokenizer`（非均匀码本） | `X-Codec 2.0`、`Kanade / MioCodec`、`VibeVoice 7.5 Hz`（连续 $\sigma$-VAE）、`MingTok-Audio` |

**一、四条因果流式支柱**：

**（1）`MOSS-Audio-Tokenizer`（含 `Nano`，Apache-2.0）**：抛弃卷积，用纯因果同构 Transformer（CAT，1.6B 参数）在 `12.5 Hz / 2.00 kbps`（16-cb）刷新 LibriSpeech `PESQ-WB 3.41`；其 22M 参数、48 kHz 立体声轻量变体 **`MOSS-Audio-Tokenizer-Nano`** 在同码率下仍达 `PESQ-WB 2.89 / STOI 0.95`，直指端侧全双工。

**（2）`Qwen3-TTS-Tokenizer-12Hz`（`arXiv:2601.15621`）**：将因果并行 RVQ 扩至 `12.5 Hz × 16 层`（1 语义 + 15 声学，`2.20 kbps`），主干只预测 `CB0`、轻量 5 层 **MTP**（Multi-Token Prediction，单步并行预测多个后续码本层的轻预测头）补齐 `CB1..15`，配合因果 **Code2Wav** 实现 `97 ms` 首包，在 LibriSpeech 上取得 `PESQ-WB 3.21 / UTMOS 4.16 / SIM-o 0.95`（另有 `25 Hz` 变体服务慢速精细合成）。

**（3）`Mimi`（Kyutai，`arXiv:2410.00037`）**：确立 `12.5 Hz` Split-RVQ 与 WavLM-L6 并行解耦模板，8-cb 默认 `1.10 kbps`（`80 ms` 帧延迟），广泛作为 Moshi 等全双工主干标准前端。

**（4）`EnCodec` 与 `DAC`**：确立 SEANet + RVQ + Quantizer Dropout 与低维 $\ell_2$ 球面防坍缩的声学基座（`16 kHz` DAC 步长 `[2,4,5,8]` 为 `50 Hz` 12-RVQ，`44.1 kHz` 版为音乐与音效常青基线）。

**二、四条低码率、FSQ 混合与连续潜空间支柱**：

**（5）`X-Codec 2.0` 与 `NVIDIA NanoCodec`**：`X-Codec 2.0`（`50 Hz`，`[4]*8` 单流 FSQ，`0.80 kbps`）让纯文本 LLM 零架构改造即可发声；`NVIDIA NanoCodec`（`arXiv:2508.05835`）以 `12.5 Hz` 因果 FSQ 全面接替旧 LFSC。

**（6）`Voxtral Codec`（`arXiv:2603.25551`）**：`12.5 Hz` 混合 1 级语义 VQ（`8,192`）+ 36 维声学 FSQ（`21` 档），总码率 `2.14 kbps`（式 3-14），规避深层 RVQ 残差漂移。

**（7）`ZipCodec` 与 `Kanade / MioCodec`**：`ZipCodec`（`arXiv:2609.11642`）在 `6.25 Hz / 0.80 kbps` 因果流式下做到 `UTMOS 3.89 / dWER 2.83%`；`Kanade / MioCodec`（`arXiv:2602.00594`）把单层解耦推至 `171～341 bps`。

**（8）`VibeVoice` 7.5 Hz 与 `MingTok-Audio`**：`VibeVoice`（`arXiv:2508.19205`）采用 **`7.5 Hz`（`133.3 ms`/帧）连续 $\sigma$-VAE 语义-声学双路 Tokenizer**，直接避开离散量化损失；`MingTok-Audio` 提供 `50 Hz` 统一连续表征，共同衔接[第 17 章](17_continuous-and-diffusion-audio-lm.md)连续音频主干（语义单流 `S3Tokenizer` / `GLM-4-Voice` 及 `DualCodec` 归口第 5 章与 [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md)）。

<a name="sec-3-3-3"></a>

### 3.3.3 同口径基准对照与码率–质量帕累托前沿

> **符号速译**：下表核心指标完整定义见[第 15 章](15_evaluation-benchmarks-selection.md)：`PESQ-WB ↑`（宽带语音质量，上限 `4.64`，强依赖逐样本对齐）、`STOI ↑`（短时可懂度，`[0,1]`）、`UTMOS ↑`（免参考自然度代理分 `1～5`，不等同于真人盲听）、`dWER ↓`（同一 ASR 对原音与重建音转写的词错率）、`SIM-o / SIM-r ↑`（说话人余弦相似度；`SIM-o` 对照原始参考音，`SIM-r` 对照重建参考音，可能受编解码染色虚抬）。

**表 3-1　LibriSpeech `test-clean` 核心支柱单源重建对照（严格锁口径）**

| 编解码器（架构支柱） | 因果 / 帧率 | 码率（kbps） | PESQ-WB $\uparrow$ | STOI / UTMOS / SIM | 单源出处与工程定位 |
|---|---|---:|---:|---|---|
| **Ground Truth** | — / 16 kHz | — | $4.64$ | $1.00$ / $4.09$ / $1.00$ | 上限参考（重建 WER `1.96%`） |
| **MOSS-Audio-Tokenizer**（16-cb） | **因果** / 12.5 Hz | $2.00$ | **$3.41$** | **$0.96$** / — / $0.95$ | 1.6B 纯因果 Transformer 前沿（`Nano` 22M 为 `2.89`） |
| **Qwen3-TTS-Tokenizer-12Hz**（16-cb） | **因果** / 12.5 Hz | $2.20$ | $3.21$ | **$0.96$** / **$4.16$** / **$0.95$** | `arXiv:2601.15621` 表 4；TTS 首包 `97 ms` |
| **MiMo-Audio-Tokenizer**（12-cb） | 非流式 / 25.0 Hz | $2.25$ | $3.05$ | $0.95$ / — / $0.89$ | 非均匀码本 `2×1024+18×128` 截断 |
| **Mimi 16-cb / 8-cb**（Split-RVQ） | **因果** / 12.5 Hz | $2.20$ / $1.10$ | $2.88$ / $2.25$ | $0.94$ / $3.87$（16）；$0.91$ / $3.56$ / $0.73$（8） | 8-cb 单源锚定 Llasa 表 1（见下注） |
| **X-Codec 2.0**（单流 FSQ $4^8$） | 非流式 / 50.0 Hz | $0.80$ | $2.43$ | $0.92$ / $4.13$ / $0.82$ | 扁平单流免改文本 LLM（WER `2.47%`） |
| **EnCodec-6k / DAC-4k**（奠基） | 因果 / 非流式 | $6.00$ / $4.00$ | $2.77$ / $2.72$ | $0.94$ / — / $0.89$（$0.87$） | 经典声学基线；DAC `1.0 kbps` 骤跌至 `1.13–1.25` |

<details>
<summary>展开查看：Mimi 8-cb 跨论文单源复测口径注记（PESQ-WB 2.25 vs 2.26 勘误对照）</summary>

`Mimi 8-cb` 在不同论文的评测管线下存在细微漂移——主表（表 3-1）统一锚定 Llasa 表 1（`arXiv:2502.04128v1`，原文印作 `Mini`）单源完整列 **`PESQ-WB 2.25 / STOI 0.91 / UTMOS 3.56 / SIM 0.73`**（WER `2.96%`）；图 16 与图 17 统一采用 SAC 表 1（`arXiv:2510.16841` / ACL 2026）单源完整列 **`PESQ-WB 2.26 / STOI 0.91 / UTMOS 3.63 / SIM 0.74`**（WER `3.24%`）；FlowTokenizer 表 8（Findings ACL 2026）独立复测完整列为 `PESQ-WB 2.26 / STOI 0.90 / UTMOS 3.50 / SIM 0.70`（WER `6.91%`）。横向引用或复核时请严格以各单源完整列为准，不要混拼。

</details>

<!-- ECOSYSTEM_SLICE: ch03 max=5 -->

![图17 LibriSpeech test-clean 神经音频编解码器码率–PESQ 帕累托前沿（含 MOSS-Audio-Tokenizer 与 Higgs Audio v2）](../figures/fig17_ch03_codec_bitrate_pesq_pareto.png)

**三问读懂图 17**（左上角更优：更低码率 + 更高音质）：① **青绿色虚线帕累托前沿连了哪四个点？** 依次为 `X-Codec 2.0 (0.80, 2.43)`、`DualCodec (0.93, 2.54)`、`X-Codec (1.00, 2.68)` 与 `MOSS-Audio-Tokenizer (2.00, 3.41)`；② **图中 `MiMo-Audio-Tokenizer (2.25, 3.05)` 位于何处？** 以非均匀 12-cb 紧贴 `2.2 kbps` 第一梯队，略低于因果的 `Qwen3-TTS-12Hz (2.20, 3.21)` 与 `MOSS (2.00, 3.41)`；③ **重建高分等于语言模型好学吗？** 不一定，还须固定训练数据与步数核对“生成 WER − 重建 WER”的可预测性落差（`arXiv:2612.14317`）。

<a name="sec-3-3-4"></a>

### 3.3.4 声调语言的低码率基频坍塌与保调分词设计

全球超过六成自然语言（普通话、粤语、越南语、泰语、约鲁巴语等）靠基频 $f_0$ 轨迹辨义，例如 `/ma/` 配阴平 `55`、阳平 `35`、上声 `214`、去声 `51` 分别对应“妈、麻、马、骂”。普通话逐帧 K-means 探针实验（`arXiv:2604.07467`）表明：用 500 个簇中心聚类后，音段分类 F1 仍高达 `0.99`，声调分类 F1 却从 `0.94` 跌至 `0.70`。

怎么用一套统一尺度刻画男低音和女高音的声调曲线？看懂式 (3-22) 只需两句大白话：第一，**为什么取 $12\log_2(f_0/f_{\mathrm{ref}})$？** 钢琴键盘每升高一个八度，声波频率翻倍、正好跨过 `12` 个半音；先把有声基频 $f_0(t)$ 除以说话人自己的基准音高 $f_{\mathrm{ref}}$ 再取以 2 为底的对数，男女声念同一个声调的曲线就会完全重合。第二，**为什么投影到 3 块正交基 $\{\phi_0=1,\ \phi_1=u,\ \phi_2=u^2-\overline{u^2}\}$？** 就是把声调曲线拆成 3 块互不打架的积木：$c_0$ 管**整体高低**（抓阴平 `55`），$c_1$ 管**上升还是下降斜率**（抓阳平 `35` 与去声 `51`），$c_2$ 管**中间凹坑弯曲度**（专门抓上声 `214` 的弯钩）；其中 $\phi_2$ 刻意减去均值 $\overline{u^2}$，正是为了防止“弯曲度”偷走“整体高低”的功劳（中心化时间 $u_t = \frac{t-1}{T-1} - \frac{1}{2}$）：

$$
\begin{aligned}
p_{\mathrm{st}}(t) &= 12\log_2\!\left(\frac{f_0(t)}{f_{\mathrm{ref}}}\right), \\
c_0 &= \frac{1}{T}\sum_{t=1}^{T} p_{\mathrm{st}}(t), \\
c_1 &= \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)u_t}{\sum_{t=1}^{T} u_t^2}, \qquad
c_2 = \frac{\sum_{t=1}^{T} p_{\mathrm{st}}(t)\phi_2(u_t)}{\sum_{t=1}^{T}\phi_2(u_t)^2}
\end{aligned} \tag{3-22}
$$

> **符号速译**：$p_{\mathrm{st}}(t)$ 为相对半音轨迹（每翻倍频程为 `12 st = 1,200¢`）；$c_0, c_1, c_2$ 依次刻画音高均值、升降斜率与凹谷曲率。对男女声移调缩放 $f_0 \to \kappa f_0$，比值中 $\kappa$ 精确相消——`E03-19` 中男声（$f_{\mathrm{ref}}=130\ \mathrm{Hz}$）与女声（$230\ \mathrm{Hz}$）阴平相差近 `150 Hz`，在半音域完全重合于 $c_0 = +7.00\ \mathrm{st}$（重投影偏差 $3.55 \times 10^{-15}\ \mathrm{st}$）。

> **30 秒代入验算与失效边界**：取 3 帧中心化时间 $u = [-0.5, 0, +0.5]$，先算好两项分母：$\sum u_t^2 = 0.5$，均值 $\overline{u^2} = (0.25+0+0.25)/3 = 1/6$，于是曲率基 $\phi_2(u) = u^2 - 1/6 = [+1/12,\ -2/12,\ +1/12]$、平方和 $\sum \phi_2^2 = 6/144 = 1/24$。下面做双行手算：
>
> - **阳平纯升调** $p_{\mathrm{st}} = [-2, 0, +2]\ \mathrm{st}$：得 $c_0 = 0$、$c_1 = [(-2)(-0.5) + 0 + (+2)(+0.5)] / 0.5 = \mathbf{+4.0\ \mathrm{st}}$、$c_2 = 0$，精确分离线性斜率；
> - **上声弯钩** $p_{\mathrm{st}} = [+2, -4, +2]\ \mathrm{st}$：对称故 $c_0 = 0, c_1 = 0$；分子 $2(1/12) + (-4)(-2/12) + 2(1/12) = 12/12 = 1$，除以 $1/24$ 得 $c_2 = \mathbf{+24.0\ \mathrm{st}}$，把中间凹谷曲率干脆拎了出来。
>
> **失效边界**：式 `(3-22)` 要求浊音段 $f_0(t) > 0$，清辅音或静音处 $\log_2 0$ 无定义，且若基频追踪器发生半倍频跳变（$-12\ \mathrm{st}$ 伪跳），会直接污染 $c_0, c_1, c_2$，投影前必须先做清浊音掩码与跳频滤波。

<details data-pdf-mode="open-compact"><summary>推导证明：粗语义 VQ 声调权重淹没与 ToneUnit 有界 FSQ 恢复（式 3-23、3-24）</summary>

**（1）无监督聚类的音段垄断机制**：把音段向量 $\mathbf{s}_i$ 与加权基频 $\mathbf{p}_i$ 拼成联合特征 $[\mathbf{s}_i;\, w_{f_0}\mathbf{p}_i]$ 做 $K$-均值量化：

$$
\begin{aligned}
\mathcal{J}_{\mathrm{VQ}} &= \frac{1}{N}\sum_{i=1}^{N}\min_{k \in \{1,\dots,K\}} \Bigl(\lVert\mathbf{s}_i - \boldsymbol{\mu}_{k,s}\rVert_2^2 \\
&\qquad + w_{f_0}^2\lVert\mathbf{p}_i - \boldsymbol{\mu}_{k,p}\rVert_2^2\Bigr)
\end{aligned} \tag{3-23}
$$

当 $w_{f_0} = 0.05$ 时基频权重平方仅 `0.0025`，聚类中心被音段共振峰垄断，四声准确率退化至随机 `25%` 附近。

**（2）声调 CTC 监督 + 物理有界 FSQ（`ToneUnit`，`arXiv:2406.08989`）**：对物理有界通道 $[-s_d, s_d]$ 按 $L_d$ 档线性裁剪取整（单档最大误差严格不超 $s_d / (L_d - 1)$），或追加两阶段 16 码字残差基频码本：

$$
\begin{aligned}
\tilde{z}_d &= \operatorname{clip}\!\left(\frac{z_d}{s_d},\ -1,\ 1\right), \\
b_d &= \operatorname{round}\!\bigl((\tilde{z}_d + 1)h_d\bigr), \qquad \hat{z}_d = \left(\frac{b_d}{h_d} - 1\right)s_d
\end{aligned} \tag{3-24}
$$

</details>

![图80 普通话四声 /ma/ 基频轮廓在粗语义量化下的坍塌与 ToneUnit/残差 VQ 声调恢复对比](../figures/fig80_ch18_tonal_f0_collapse.png)

**三问读懂图 80**（`E03-20`）：① **左图灰点线发生了什么？** 无声调监督的粗语义 K-means 仅保留 `2.40%` 基频方差，四声被压平；② **右图柱状对比证明了什么？** 单码本四声准确率跌至 `23.33%`（RMSE `353.8¢`），改用 `ToneUnit` $5\times 5\times 5$ FSQ 或 16 码字残差 VQ 后准确率均回到 `100.0%`，RMSE 骤降至 `147.7¢` 与 `47.7¢`；③ **试听如何验证？** 对比 [`ch19_mandarin_4tones_clean.wav`](../codes/chapters/ch19/audio/ch19_mandarin_4tones_clean.wav)（声道共振峰提取自真实普通话四声录音 `zh_four_tones.wav`，CC BY 3.0；`0.08 / 0.72 / 1.36 / 2.00 s` 清晰听出四声旋律）与 [`ch19_mandarin_4tones_collapsed.wav`](../codes/chapters/ch19/audio/ch19_mandarin_4tones_collapsed.wav)（同声道基频拉平至 `192 Hz`，四声辨义彻底消失；共享增益 `0.56301`，试听前请调低音量）。

---

<a name="sec-3-4"></a>

## 3.4 超低帧率辨析、变帧率与声学 BPE 前沿

<a name="sec-3-4-1"></a>

### 3.4.1 流式攒帧物理下界 vs. 离线破 6.25 Hz 突破（`arXiv:2606.16969`）

降低帧率 $f_r$ 能按平方削减下游自注意力计算量，却会线性抬高因果编码器的**物理攒帧延迟**——实时麦克风输入必须先等齐一整帧采样，编码器才能产出第 1 个 token：

$$
\begin{aligned}
T_{\mathrm{frame}} &= \frac{1}{f_r}, \\
\frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} &= \left(\frac{f_{r,1}}{f_{r,2}}\right)^2
\end{aligned} \tag{3-25}
$$

> **符号速译**：$T_{\mathrm{frame}}$ 为单帧物理攒帧时长（`s`，乘 $1{,}000$ 得 `ms`）；$C_{\mathrm{attn}}(f_r)$ 为同等语音时长下的自注意力二次计算量。帧率从 `50 Hz` 降到 `12.5 Hz`（$4\times$ 压缩），注意力算力降至 $1/16$，单帧底线由 `20 ms` 升至 `80 ms`；继续降到 `7.5 Hz`（VibeVoice）和 `6.25 Hz`（ZipCodec / AuT）则分别耗去 `133.3 ms` 与 `160.0 ms`。

> **直觉锚点**：**理论纠偏——`Probing Low Frame Rate`（`arXiv:2606.16969`）证伪“6.25 Hz 音素碰撞悬崖”**。早期业界常以为自然语速下每秒约 10～15 个音素，一旦帧率低于 `6.25 Hz` 就会触发不可逆的音素信息坍塌。`arXiv:2606.16969` 通过高容量编码与上下文重建探针证明：**声学与语义信息并不存在 6.25 Hz 悬崖，离线压缩可平滑下探至 `1.6～3.1 Hz` 仍保持高可懂度重建**。真正把实时全双工对话卡在 `6.25～12.5 Hz` 的不是信息论容量，而是物理时钟——人类自然轮次交接的常见停顿阈值仅约 `200 ms`，留给全双工端到端首响的工程红线约 `320 ms`，而 `3.125 Hz` 仅攒齐第 1 帧就要等 `320 ms`（`1.56 Hz` 更达 `640 ms`），还没进入模型推理就已耗尽整条预算。

![图3-B 流式 6.25 Hz 攒帧物理下界 vs arXiv:2606.16969 离线 1.6–3.1 Hz 突破](../figures/svg/svg_ch03_low_fps_cliff.svg)

**三问读懂图 3-B**：① **横轴按什么比例画？** 严格按线性毫秒绘制单帧物理攒帧时长 $\Delta t = 1{,}000 / f_r$（不含模型计算与网络）；② **橙色与红色两条竖虚线分别代表什么？** 橙线是 `6.25 Hz`（`160 ms`）流式物理边界，红线是约 `320 ms` 的全双工端到端首响红线（高于 `200 ms` 人类自然轮次停顿阈值，留出含网络与解码计算的工程上限）；③ **两条路线如何分工？** 实时对话坚守 `12.5 Hz`（`80 ms` 甜点）或 `6.25～7.5 Hz`；离线长录音理解、会议摘要与检索可放心启用 `1.6～3.1 Hz` 压短上下文。

<a name="sec-3-4-2"></a>

### 3.4.2 超低定帧率代表：ZipCodec、FocalCodec、Kanade 与 TaDiCodec

**表 3-2　LibriSpeech `test-clean` 超低码率代表模型精简对照**

| 编解码器 | 流式与帧延迟 | 帧率 / 码率 | 量化方案 | UTMOS $\uparrow$ | dWER / Sim |
|---|---|---|---|---:|---|
| **Ground Truth** | — | — | — | $4.07\sim 4.09$ | $0.00\%$ / $100.0\%$ |
| **ZipCodec**（`2609.11642`） | **因果 / 160 ms** | **$6.25\ \mathrm{Hz}$ / $0.80\ \mathrm{kbps}$** | 球面标量 + WavLM | **$3.89$** | **$2.83\%$** / $98.0\%$ |
| **FocalCodec-S**（`2509.16195`） | **因果 / 80 ms** | $50.0\ \mathrm{Hz}$ / $0.80\ \mathrm{kbps}$ | $1\times 65536$ BSQ | $3.85$ | $3.68\%$ / **$97.0\%$** |
| **Kanade / MioCodec**（`2602.00594`） | 低率解耦 | 单流 / **$0.17\sim 0.34\ \mathrm{kbps}$** | 内容-音色解耦单层 | 另表口径 | 主打亚 350 bps 极简单流 |
| **FocalCodec @12.5**（`2502.04465`） | 离线极低率 | $12.5\ \mathrm{Hz}$ / $0.16\ \mathrm{kbps}$ | $1\times 8192$ BSQ | **$4.22$** | $7.94\%$ / $93.9\%$ |
| **TaDiCodec**（`2508.16790`） | 离线扩散 | **$6.25\ \mathrm{Hz}$ / $0.0875\ \mathrm{kbps}$** | $1\times 16384$ BSQ | 另表口径 | 文本感知扩散极限压缩 |

注：各行保留原表 `Sim` 口径；ZipCodec 在 Intel i7-10875H 上单路流式推理第 99 百分位每步耗时 `124.68 ms`（不含采播与网络）。

<a name="sec-3-4-3"></a>

### 3.4.3 变帧率（VFR）与声学 BPE 的流式抖动代价

固定网格对长静音和拖长元音一视同仁，造成大量重复 token。假设 8 帧符号为 `[a, a, a, a, b, c, c, d]`：**变帧率合并（VFR）**将其缩成 4 个游程单元 `[a×4, b×1, c×2, d×1]`（如 `FlexiCodec`、`VARSTok`、`DyCAST`），**声学 BPE** 则像文本分词一样迭代合并高频二元组（如 `TASTE2`、`LLM-Codec` 兼顾压低 LM 困惑度）。但两者用于实时流式时会触发**变长前瞻抖动**：编码器收到第 1 个 `a` 时必须等到第 5 帧 `b` 抵达才能封口确认连发了 4 个 `a`。

<details data-pdf-mode="open-compact"><summary>推导证明：变帧率合并与声学 BPE 压缩比定义（式 3-26）</summary>

用序列缩减倍率统一度量 VFR 与声学 BPE 的压缩收益：

$$
\begin{aligned}
\rho_{\mathrm{VFR}} &= \frac{T_{\mathrm{fixed}}}{T_{\mathrm{VFR}}}, \\
\rho_{\mathrm{BPE}} &= \frac{L_{\mathrm{raw}}}{L_{\mathrm{merged}}}
\end{aligned} \tag{3-26}
$$

在 `E03-12` 中，20 帧稳态序列按最大跨度 $L_{\max} = 4$ 合并为 9 单元得 $\rho_{\mathrm{VFR}} = 2.2222\times$；14 token 串合并 4 次高频对 `(1, 2)` 缩为 10 token 得 $\rho_{\mathrm{BPE}} = 1.4\times$。

</details>

> **失效边界**：离线长音频可借助 `1.6～3.1 Hz` 或 VFR / BPE 压缩序列；实时互动场景若直接套用跨帧合并 VFR，会引入随发音时长剧烈波动的封口抖动。

---

<a name="sec-3-5"></a>

## 3.5 神经声码器与流式还原：零咔哒与 97 ms 首包的工程机理

前四节把声波压缩成了低帧率整数矩阵。现在进入逆向还原的最后一公里：**神经声码器（Vocoder）或 Detokenizer 如何把稀疏的离散编号或频谱，在数十毫秒内、零咔哒地还原为清晰的 `24 kHz` 连续声波？**

<a name="sec-3-5-1"></a>

### 3.5.1 时域转置卷积棋盘伪影与频域 iSTFT 路线

工业声码器分为**时域上采样**（HiFi-GAN、BigVGAN）与**频域直接预测复谱 + iSTFT**（Vocos、HiFTNet）两条主线。时域转置卷积最经典的陷阱是**棋盘伪影**：把转置卷积想象成**拿着一枚宽度为 $K$ 格的橡皮印章，每步向右挪 $S$ 格盖一次章**。如果印章宽度 $K$ 刚好是步幅 $S$ 的整数倍，每个位置被印章叠盖的层数处处齐平；一旦 $K$ 凑不齐 $S$ 的整数倍，相邻输出采样点被盖到的印章层数就会一厚一薄交替跳变，在 $f_s / S$ 处注入刺耳电子嗡声。

#### 核心式 9：转置卷积棋盘伪影重叠条件（`E03-13`）

$$
\begin{aligned}
m[n] &= \sum_{t=0}^{N_{\mathrm{in}}-1} \mathbb{I}\!\left(tS \le n < tS + K\right), \\
K &= qS + r\ (0 \le r < S) \implies \text{uniform} \iff S \mid K
\end{aligned} \tag{3-27}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $N_{\mathrm{in}},\; t$ | 输入 | 输入特征帧数与帧索引 | 正整数、$t \in \{0,\dots,N_{\mathrm{in}}-1\}$ |
| $S,\; K$ | 调控 | 转置卷积上采样步幅（每次挪几格）与卷积核宽度（印章有多宽） | 正整数（常用 $K = 2S$） |
| $\mathbb{I}(\cdot)$ | 调控 | 指示函数：括号内不等式成立时取 $1$，不成立时取 $0$ | $\{0, 1\}$ |
| $m[n]$ | 目标 | 输出波形第 $n$ 个采样点被多少枚印章叠盖 | 非负整数 |
| $q,\; r,\; S \mid K$ | 状态 | $K$ 除以 $S$ 的商与余数；$S \mid K$ 表示“$S$ 整除 $K$”（即 $r = 0$） | $r \in \{0,\dots,S-1\}$ |

> **30 秒手算验算（印章覆盖重数表）**：取步幅 $S = 2$、追踪内部输出采样点 $n = 4, 5, 6, 7, 8$，对比 $K = 5$（余数 $r = 1$）与 $K = 4$（$S \mid K$）的叠盖次数（表中 `1` 表示该帧印章覆盖此点，与 `E03-13` 实测完全一致）：

| 输入帧 $t$（$K=5$ 覆盖区间 / $K=4$ 覆盖区间） | $n=4$ | $n=5$ | $n=6$ | $n=7$ | $n=8$ |
|---|---|---|---|---|---|
| $t=0$（$[0,4]$ / $[0,3]$） | `1` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` |
| $t=1$（$[2,6]$ / $[2,5]$） | `1` / `1` | `1` / `1` | `1` / `0` | `0` / `0` | `0` / `0` |
| $t=2$（$[4,8]$ / $[4,7]$） | `1` / `1` | `1` / `1` | `1` / `1` | `1` / `1` | `1` / `0` |
| $t=3$（$[6,10]$ / $[6,9]$） | `0` / `0` | `0` / `0` | `1` / `1` | `1` / `1` | `1` / `1` |
| $t=4$（$[8,12]$ / $[8,11]$） | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` | `1` / `1` |
| **合计重数 $m[n]$（$K=5$ vs $K=4$）** | **`3` / `2`** | **`2` / `2`** | **`3` / `2`** | **`2` / `2`** | **`3` / `2`** |

看表底一行即可分明：$K=5$ 导致内部叠盖重数在 **`3, 2, 3, 2, 3`** 间锯齿交替，$K=4$ 则处处齐平为 **`2, 2, 2, 2, 2`**，棋盘嗡声彻底消失。

![图 3-SVG-2：转置卷积印章重叠棋盘伪影（K=5, S=2 锯齿 vs K=4, S=2 齐平）与 Vocos 频域 iSTFT 路线对照](../figures/svg/svg_ch03_checkerboard_istft.svg)

*图 3-SVG-2 导读（三步看穿棋盘嗡声）*：① **先看上栏左图**：印章宽 $K=5$、步幅 $S=2$ 时，采样点被重复叠盖 `2, 3, 2, 3` 次，周期高低差直接变成金属蜂鸣；② **再看上栏右图**：满足整除 $S \mid K$（如 $K=4, S=2$）后，每个采样点齐平叠盖 `2` 次，锯齿归零；③ **最后看下栏**：Vocos 等频域声码器直接预测复谱并经固定 iSTFT 还原，彻底绕开时域转置卷积上采样。

> **失效边界**：满足 $S \mid K$ 只消除了静态重叠不均，无法阻止逐点非线性激活产生超过奈奎斯特频率 $f_s / 2$（采样率 $f_s$ 下无失真记录的最高频率上限）的高频混叠，因此 BigVGAN 还需配对升采低通 Snake 周期激活模块。

<details data-pdf-mode="open-compact"><summary>推导证明：BigVGAN Snake 周期激活与频域 iSTFT 单位圆相位尾缓存（式 3-28、3-29）</summary>

**（1）BigVGAN Snake 激活（`E03-13`）**：针对语音周期谐波引入可学习频率参数 $\alpha > 0$，并在激活前后做 $2\times$ 升采与凯泽低通滤波抑制混叠：

$$
\begin{aligned}
f_\alpha(x) &= x + \frac{1}{\alpha}\sin^2(\alpha x), \\
f_\alpha'(x) &= 1 + \sin(2\alpha x) \ge 0
\end{aligned} \tag{3-28}
$$

满足 $f_\alpha(0) = 0$、导数仅在孤立点归零故严格递增，且 $\alpha \to 0^+$ 时平滑退化为恒等映射。

**（2）频域 iSTFT 复谱预测与持久化尾缓存（`E03-14`）**：如果让网络直接预测相位角度 $\hat{\phi}$，角度会在 $-180^\circ$ 与 $+180^\circ$（$-\pi$ 与 $+\pi$）之间断崖跳变导致梯度爆炸；Vocos 与 HiFTNet 改预测对数幅度 $\hat{a}[k,\ell]$ 与单位圆圆周坐标 $(\cos\hat{\phi}, \sin\hat{\phi})$，使输出彻底连续，流式分块须跨块保留 $L_{\mathrm{tail}}$ 点 **OLA**（Overlap-Add，重叠相加）尾缓存：

$$
\begin{aligned}
\hat{X}[k,\ell] &= \exp(\hat{a}[k,\ell])\left(\cos\hat{\phi}[k,\ell] + \mathrm{j}\sin\hat{\phi}[k,\ell]\right), \\
L_{\mathrm{tail}} &= N_{\mathrm{fft}} - H
\end{aligned} \tag{3-29}
$$

对 $N_{\mathrm{fft}} = 1{,}024, H = 256$，最小尾长精确为 `768` 采样点（`16 kHz` 下 `48 ms`）。

</details>

<a name="sec-3-5-2"></a>

### 3.5.2 架构分叉：两阶段滑窗 DiT vs. 单步因果直解 Code2Wav

把两阶段滑窗 DiT 想成一位精雕细琢的画师：每生成一小段梅尔频谱，都要从一团纯噪声出发连画 `10` 笔（10 步 Euler ODE）才雕出清晰轮廓；开启无分类器引导（`CFG`）时，每落 1 笔还要同时画“照条件画”和“无条件瞎画”两个版本再放大差值，算力几乎翻倍。相比之下，单步因果直解（如 Code2Wav）把音色塞进 16 层码本，拿到第 1 帧编号直接一步吐波，省去了前瞻等待与多步反复雕琢。

![图100 两阶段滑窗 DiT 流匹配 Detokenizer 与零前瞻单步因果直解 Code2Wav 路线对比](../figures/fig100_concept_code2wav_vs_dit.png)

**三问读懂图 100**：① **上赛道为何首包拖到半秒至一秒？** 上游只输出单流纯语义 token 时，两阶段滑窗 DiT 必须先攒齐当前块与未来前瞻块（红框），再跑 10 步 Euler ODE 迭代生成梅尔谱并过声码器（CosyVoice 2 将前瞻压至 2～3 token 并接 HiFTNet，才把 TTS 首包压至 `150 ms`）；② **下赛道如何做到 `97 ms` 首包？** `Qwen3-TTS-Tokenizer-12Hz` 把音色前移进 16 层离散码本，主干吐出第 1 帧 `CB0` 后由 5 层 MTP 补齐 `CB1..15`，严格因果卷积 **Code2Wav** 单步直出 `1,920` 个 `24 kHz` 采样点即刻开播；③ **核心工程权衡是什么？** 单流语义省了 LM 预测头却把延迟账单转嫁给声码器，16 码本因果直解彻底消灭前瞻块与多步 ODE。

<a name="sec-3-5-3"></a>

### 3.5.3 零咔哒流式拼接：因果环形状态缓存 vs. 互补 Hann OLA

直接把非因果声码器按块零填充切开推理，会在每个块边界制造相位断崖，听出周期性“哒、哒”咔哒声。生产系统按权重是否严格因果分流处理：

#### 1. 严格因果 Conv1D 与逐层环形状态缓存（`E03-14`）

对核宽 $K_l$、空洞率 $d_l$ 的第 $l$ 层严格因果卷积，仅在历史左侧填零、右侧填零量为 `0`。别被下方公式里的下标 $t - (K_l - 1 - k)d_l$ 吓住——代入一个具体例子立刻就懂：当核宽 $K=3$、空洞率 $d=2$（隔一帧看一帧）时，计算当前帧 $t$ 恰好需要读取历史上的 **`t-4, t-2, t`** 这三帧；因此两块交接时，只要把上一块末尾的 $(3-1)\times 2 = \mathbf{4}$ 帧存进环形缓存，下一块开头就不会“失忆”，整网缓存显存对句长恒为 $O(1)$：

$$
\begin{aligned}
\mathbf{y}_t^{(l)} &= \mathbf{b}_l + \sum_{k=0}^{K_l - 1} \mathbf{W}_{l, k}\,\mathbf{x}_{t - (K_l - 1 - k)d_l}^{(l)}, \\
C_l &= (K_l - 1)d_l
\end{aligned} \tag{3-30}
$$

> **符号速译**：$\mathbf{x}_t^{(l)}$ 与 $\mathbf{y}_t^{(l)}$ 为第 $l$ 层在第 $t$ 帧的输入与输出特征向量；$k \in \{0,\dots,K_l-1\}$ 为卷积核抽头位置索引（$k = K_l - 1$ 对准当前帧 $t$，其余只回看更早历史帧）；$\mathbf{W}_{l,k}, \mathbf{b}_l$ 为第 $l$ 层卷积权重与偏置；$K_l, d_l$ 为核宽与空洞率；$C_l$ 为跨块流式推理必须保留的历史环形缓存帧数。

> **30 秒手算验算（分块拼接表）**：设 $K = 3, d = 1$（缓存长 $C = 2$，初始 `[0, 0]`），输入 `[x0, x1, x2, x3, x4]` 分两块到达，逐块查看缓存如何无缝衔接（与离线因果卷积逐比特等价、冗余算力严格为 `0%`；`E03-14` 两层空洞卷积缓存 `[2, 4]` 实测偏差仅 `4.44 × 10⁻¹⁶`）：

| 到达块 | 拼接后卷积窗口（旧缓存 + 新块） | 输出帧与各自读取的 3 帧 | 更新后的环形缓存 |
|---|---|---|---|
| 第 1 块 `[x0, x1]` | `[0, 0, x0, x1]` | `y0(0,0,x0)`、`y1(0,x0,x1)` | `[x0, x1]` |
| 第 2 块 `[x2, x3, x4]` | `[x0, x1, x2, x3, x4]` | `y2(x0,x1,x2)`、`y3(x1,x2,x3)`、`y4(x2,x3,x4)` | `[x3, x4]` |

#### 2. 非因果分块的互补 Hann OLA 交叉淡化（`E03-15`）

复用非因果权重（如标准 HiFi-GAN / BigVGAN）时，相邻块采用**重叠相加（OLA，Overlap-Add）**策略——多算一段重叠区 $L_{\mathrm{ovl}}$，裁去零填边缘后按和恒为 $1$ 的半 Hann 窗平滑交叉淡化过渡。式 (3-31) 里有两处实用巧思：第一，余弦分子写成 `n + 0.5` 是做半格对称采样，让首尾两点既贴近 `0` 和 `1`、又不完全踩死端点；第二，冗余算力为什么是 $\Omega(\rho) = \rho/(1-\rho)$ 而不是 $\rho$？举个直白例子：每块算 `100 ms`、其中 `50 ms` 拿来做重叠（$\rho = 50\%$），每块其实只向前推进了 `50 ms` 的有效新声音，多白算的那 `50 ms` 除以有效推进的 `50 ms`，算力开销直接翻倍到 **`100%`**！

$$
\begin{aligned}
w_{\mathrm{in}}[n] &= \frac{1}{2}\!\left(1 - \cos\frac{\pi (n + 0.5)}{L_{\mathrm{ovl}}}\right), \\
w_{\mathrm{out}}[n] &= 1 - w_{\mathrm{in}}[n], \\
y_{\mathrm{seam}}[n] &= w_{\mathrm{out}}[n]y_{\mathrm{prev}}[n] + w_{\mathrm{in}}[n]y_{\mathrm{next}}[n], \\
\Omega(\rho) &= \frac{\rho}{1 - \rho}
\end{aligned} \tag{3-31}
$$

> **符号速译**：$n \in \{0,\dots,L_{\mathrm{ovl}}-1\}$ 为重叠区内的采样点索引；$L_{\mathrm{ovl}}$ 与 $L_{\mathrm{chunk}}$ 分别为重叠区长度与单块总长；$y_{\mathrm{prev}}[n], y_{\mathrm{next}}[n]$ 为相邻前块尾部与后块头部的重建波形，$y_{\mathrm{seam}}[n]$ 为交叉淡化后的接缝输出波形；$w_{\mathrm{in}}, w_{\mathrm{out}}$ 为互补淡入/淡出窗（严格满足 $w_{\mathrm{out}}[n] + w_{\mathrm{in}}[n] \equiv 1$）；$\rho = L_{\mathrm{ovl}} / L_{\mathrm{chunk}}$ 为重叠占比；$\Omega(\rho)$ 为额外冗余算力（$\rho = 25\%$ 增耗 `33.3%` 算力，$\rho = 50\%$ 算力直接翻倍）。若相邻非因果块在接缝处恰好反相（$\Delta\phi \approx \pi$），线性加权会在中点抵消产生音量凹陷。

![图18 流式声码器分块边界连续性波形对比与 OLA 冗余算力代价曲线](../figures/fig18_ch03_vocoder_streaming_ola.png)

**三问读懂图 18**：① **左图 `20.0 ms` 处哪条线跳崖？** 红点线（无缓存硬切）垂直断裂，蓝虚线（`4 ms` Hann OLA）磨平接缝，青绿实线（因果环形缓存）与离线真值完全重合；② **右图双轴揭示什么代价？** 重叠比例升至 `50%` 时 OLA 误差压低至 `-58 dB`，但蓝虚线冗余算力飙升至 `100%`；③ **为何绿线位于零冗余最底端？** 因果状态缓存以 `0%` 冗余算力实现精确 `0.0` 误差。

> **听觉对照（Group B，回锚式 `3-31`，真实英文女声 `en_female_clean.wav`，共享增益 `0.944352`，请调低音量）**：在 `16 kHz` 真实英文女声母源上每隔 `0.16 s` 分块并对奇数块施加 $\pi\ \mathrm{rad}$ 反相。建议三步试听：① 先听硬切版 [`ch03_chunk_hard_click.wav`](../codes/chapters/ch03/audio/ch03_chunk_hard_click.wav)（电平 `-17.64 / -1.41 dBFS`），盯紧 `0.16 s`、`0.32 s`、`0.48 s` 等规律节拍点，清楚听出刺耳“哒、哒”周期爆音（`max_seam_diff = 1.0958`、`click_ratio = 94.713`）；② 再切平滑版 [`ch03_chunk_ola_smooth.wav`](../codes/chapters/ch03/audio/ch03_chunk_ola_smooth.wav)（电平 `-17.82 / -1.41 dBFS`），重听同一组 `0.16 s` 接缝点，确认周期咔哒彻底消失；③ 对照数值验证 `16 ms` 互补 Hann OLA 将 `max_seam_diff` 直降 `28.8×` 至 `0.0380`、`click_ratio` 降 `27.2×` 至 `3.482`。

<a name="sec-3-5-4"></a>

### 3.5.4 因果流式首帧延迟拆解与 Code2Wav 实测账本

拆解实时语音系统的首包延迟，只要记住两个独立公式：先用总帧等待（块等待 + 前瞻等待 + 错帧偏移）换算毫秒再加上模型前向计算实耗得 $L_{\mathrm{total}}$，再核对声码器上采样链 $U_{\mathrm{Code2Wav}}$ 是否把 `12.5 Hz` 精确恢复到 `24 kHz`。注意一项关键口径差异：**编码端采集真人语音时必须按物理时钟等齐 $1000\cdot B_{\mathrm{blk}}/f_r\ \mathrm{ms}$ 采样；而 TTS 或对话解码端由实测语言模型首包耗时 TTFP（Time to First Packet）直接替换物理块长项**。

#### 核心式 10：流式首包总延迟拆解与 Code2Wav 上采样链（`E03-16`）

$$
\begin{aligned}
L_{\mathrm{total}} &= 1000\cdot\frac{B_{\mathrm{blk}} + B_{\mathrm{la}} + \Delta_{\mathrm{ac}}}{f_r} + L_{\mathrm{compute}}, \\
U_{\mathrm{Code2Wav}} &= (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920
\end{aligned} \tag{3-32}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $L_{\mathrm{total}}$ | 目标 | 端到端流式首包总延迟（三项帧缓冲换算毫秒 + 模型计算耗时） | `ms` |
| $B_{\mathrm{blk}},\; f_r$ | 输入 | 流式处理单块帧数与 token 帧率（编码端为物理块周期 $1000\cdot B_{\mathrm{blk}}/f_r$，解码端替换为实测 LM TTFP） | 帧、`Hz`（换算后单位为 `ms`） |
| $B_{\mathrm{la}}$ | 调控 | 为平滑边界而额外等待的未来前瞻帧数（严格因果时为 `0`） | 帧（换算 $1000\cdot B_{\mathrm{la}}/f_r\ \mathrm{ms}$） |
| $\Delta_{\mathrm{ac}}$ | 调控 | 语义流与声学流之间的刻意错帧偏移（如 Moshi 设 $\Delta_{\mathrm{ac}} = 1$） | 帧（换算 $1000\cdot \Delta_{\mathrm{ac}}/f_r\ \mathrm{ms}$） |
| $L_{\mathrm{compute}}$ | 状态 | 声码器 / ODE / 神经网络前向计算实耗 | `ms` |
| $U_{\mathrm{Code2Wav}}$ | 目标 | Code2Wav 两级因果转置卷积总上采样倍率（$12.5\ \mathrm{Hz} \times 1{,}920 = 24\ \mathrm{kHz}$） | 无量纲整数 `1,920` |

> **30 秒手算验算（四套旗舰系统首包横向账本）**：对照图 19 左栏，记住单帧换算（`12.5 Hz → 80 ms/帧`、`25 Hz → 40 ms/帧`、`50 Hz → 20 ms/帧`），四套系统的分项延迟对比如表所示：

| 代表系统（帧率与口径） | 块等待 / LM TTFP | 前瞻等待 | 错帧等待 | 声码器计算 | 总首包延迟 |
|---|---|---|---|---|---|
| **`Qwen3-TTS-12Hz`**（`12.5 Hz`，0.6B 解码实测） | `93 ms`（LM TTFP） | `0 ms`（严格因果） | `0 ms` | `4 ms`（Code2Wav） | **`97 ms`**（1.7B 为 `101 ms`） |
| **`CosyVoice 2`**（`25.0 Hz`，Chunk OT-CFM） | `40 ms`（1 帧） | `80 ms`（2-tok） | `0 ms` | `30 ms`（CFM+HiFT） | **`150 ms`**（3-tok 缓冲 `160 ms`） |
| **`Mimi + Moshi`**（`12.5 Hz`，编码端全双工） | `80 ms`（物理采集） | `0 ms`（严格因果） | `80 ms`（$\Delta_{\mathrm{ac}}=1$） | `40 ms`（推理计算） | **`200 ms`**（算法下界 `160 ms`） |
| **`Qwen2.5-Omni`**（`50.0 Hz`，滑窗 DiT） | `480 ms`（24 帧） | `480 ms`（24 帧） | `0 ms` | `80 ms`（10 步 ODE） | **`1,040 ms`**（慢逾 `10×`） |

> **失效边界**：编码端必须按物理时钟等齐 $1000\cdot B_{\mathrm{blk}} / f_r\ \mathrm{ms}$ 实时采样，而解码端生成速度远快于实时（$\mathrm{RTF} \ll 1$），混用“物理帧周期”与“LM 实测 TTFP”会导致延迟预算错位；同时，单声道离散编解码器会破坏多麦通道间相位差，远场阵列必须先完成线性波束形成再送入单声道编码器（见[第 18 章 §18.2](18_spatial-array-enhancement-bridge.md#sec-18-2)）。

![图19 因果直解与滑窗 DiT 首包延迟分解以及 NFE 步数与 CFG 计算放大倍数](../figures/fig19_ch03_causal_vs_dit_latency.png)

**三问读懂图 19**：① **左图蓝色 `200 ms` 竖虚线意味着什么？** 人类自然轮次停顿阈值，`Qwen3-TTS-12Hz`（`93 + 4 = 97 ms`）、`CosyVoice 2`（`40 + 80 + 30 = 150 ms`）与 `Mimi + Moshi`（`200 ms`）均压在 `200 ms` 以内，为网络与系统抖动留出余量、远低于图 3-B 中的 `320 ms` 全双工端到端首响红线，而大窗前瞻 DiT 跳到 `1,040 ms`；② **右图 `NFE` 与 `CFG` 是什么？** `NFE` 指流匹配求解 ODE 的迭代步数，`CFG`（无分类器引导）每步须并行跑有条件/无条件两路令算力翻倍；③ **右图斜率差多大？** 底部绿色因果直解恒定为 `1×`，10 步 Euler 竖虚线处无 CFG DiT 为 `9.05×`、带 CFG 高达 `17.05×`。

<a id="omni-mini-2"></a>

> **微模拟器**：**Omni-Mini 零 GPU 贯通站 2 / 9（Day 4 · RVQ 与码率账本）**——承接[第 2 章站 1b](02_acoustic-frontends-ssl.md#omni-mini-1b)，先在上方 Lab 1 交互体验码本深度，再运行 `python3 -m codes.chapters.ch03.chapter03_experiments --exercise E03-08` 与 `--exercise E03-11`，并补全 `codes/chapters/ch03/student/stubs.py` 中对应填空。下一站前往[第 4 章站 3](04_asr-translation-speaker.md#omni-mini-3)打通 CTC 听写。

---

<a name="sec-3-6"></a>

## 3.6 域外退化、工程选型与分阶练习（E03-01 ～ E03-20）

<a name="sec-3-6-1"></a>

### 3.6.1 域外伪影探针与全章失效边界总账

仅在干净语音上训练并经语音自监督蒸馏的编解码器，其码本高度聚集在低频共振峰子空间，遇多声部音乐或强高频擦音时会爆发和弦坍塌。用域外信噪比跌落量化该退化：

$$
\Delta \mathrm{SNR}_{\mathrm{OOD}} = \mathrm{SNR}_{\mathrm{speech}} - \mathrm{SNR}_{\mathrm{OOD}} \tag{3-33}
$$

> **符号速译**：$\mathrm{SNR}_{\mathrm{speech}}$ 与 $\mathrm{SNR}_{\mathrm{OOD}}$ 分别为同一码本在域内语音与高频域外样本上的重建信噪比（`dB`）。`E03-17` 实测域内 `3.411 dB`、域外骤跌至 `0.372 dB`，净跌落 `3.04 dB`。

| 机制模块 | 一句话可证伪失效边界 | 工程替代 / 补救 |
|---|---|---|
| **朴素 VQ + STE** | 大词表（$V \ge 4096$）缺重启/归一化易致利用率 $<25\%$，STE 忽略夹角偏差 | 改用 FSQ / BSQ，或配 SimVQ + Rotation Trick + EMA |
| **偶阶 FSQ 映射** | 偶数 $L_j$ 漏掉先加 $h_j$ 再取整，开区间端点不可达导致每维丢 1 档刻度 | 严格按式 (3-15) 先加 $h_j$ 平移再取整 |
| **串联 RVQ 蒸馏** | 语义残差直接回冲声学层，导致音素辨别与音质拉锯 | 改用 Mimi 并行 Split-RVQ 或 Voxtral 混合 VQ+FSQ |
| **超低帧率流式** | `<6.25 Hz` 虽无离线音素悬崖（`2606.16969`），但 `>160 ms` 攒帧延迟击穿实时对话 | 实时对话守 `12.5 Hz`（或 `6.25–7.5 Hz`），离线再探 `1.6–3.1 Hz` |
| **非因果硬切声码** | 离线声码器直接按块硬切上线，块边界爆发数十倍相位咔哒声 | 首选因果环形缓存（Code2Wav / Mimi），否则配互补 Hann OLA |

<a name="sec-3-6-2"></a>

### 3.6.2 六类生产场景编解码器选型起点

| 业务场景 | 推荐编解码器 / Tokenizer | 推荐声码器 / 解码器 | 帧率 / 码率 / 首包 | 核心选型依据 |
|---|---|---|---|---|
| **超低延迟全双工对话** | **MOSS-Audio-Tokenizer**（含 Nano）/ **Qwen3-TTS-12Hz** / **Mimi** | 内置因果解码 / **Code2Wav** | 12.5 Hz · 1.1～2.2 kbps · 80～97 ms | 严格因果环形缓存零前瞻，首帧即播无咔哒（第 6、9 章） |
| **多语高保真全模态** | **Voxtral Codec**（1×VQ + 36D FSQ）/ **MiMo-Audio-Tokenizer** | 并行声学解码器 / 因果卷积 | 12.5～25 Hz · 2.14～2.25 kbps | 规避深层 RVQ 漂移，语义仅占 `7.6%` 载荷 |
| **免改文本 LLM 单流** | **NeuCodec（Apache-2.0）** / **X-Codec 2.0** / **NVIDIA NanoCodec** | 内置单流解码 / **Vocos** | 12.5～50 Hz · 0.80 kbps | 无死码 FSQ 扁平单流，直接扩词表可训 |
| **极低带宽通信 / 归档** | **ZipCodec** / **Kanade (MioCodec)** / **FocalCodec (BSQ)** | 因果球面或轻量解码 | 6.25～12.5 Hz · 0.17～0.80 kbps | 亚千比特高可懂度，需接受 `80～160 ms` 帧周期 |
| **连续主干与长播客** | **VibeVoice 7.5 Hz**（$\sigma$-VAE）/ **MingTok-Audio** | 连续流匹配 / 扩散解码 | 7.5～50 Hz · 连续潜空间 | 避开离散量化失真，直接衔接第 17 章连续主干 |
| **音乐与通用全频音效** | **DAC（44.1 kHz）** / **Oobleck VAE** / **Higgs v2** | **BigVGAN v2** / **Vocos** | 25～86 Hz · 2.0～7.75 kbps | 保全全频泛音与多声部相位，避开语音码本盲区（第 8 章） |

<a name="sec-3-6-3"></a>

### 3.6.3 20 道零 GPU 练习：5 道核心必做 + 15 道分阶拓展（`E03-01` ～ `E03-20`）

全部 20 道确定性实验（`seed = 202603`，纯 CPU 耗时 `< 0.3 s`）算法核位于 [`vq_rvq_fsq.py`](../codes/chapters/ch03/core/vq_rvq_fsq.py)、[`vocoder_gan_flow.py`](../codes/chapters/ch03/core/vocoder_gan_flow.py) 与 [`tonal_pitch_collapse.py`](../codes/chapters/ch03/core/tonal_pitch_collapse.py)。在仓库根目录推荐优先使用统一语义入口 `scripts/omni_lab.py` 逐题运行并查看分步演算：

```bash
.venv/bin/python scripts/omni_lab.py run ch03 --list
.venv/bin/python scripts/omni_lab.py run E03-11 --trace
.venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio --check
```

以下先列出首遍必做的 **5 道骨架核心题**，其余 15 道分阶推导与代码核验收入紧随其后的折叠抽屉（全部 20 个题号锚点完整保留）。

<a id="e03-03"></a>

#### E03-03（核心 1）：VQ-VAE 直通估计前向等价与承诺损失解析梯度验证

**题目**：给定 $\mathbf{Z}_e = \begin{bmatrix}1.2 & -0.7\\ -0.8 & 0.9\end{bmatrix}$、码本 $\mathbf{E} = \begin{bmatrix}1.0 & -1.0\\ -1.0 & 1.0\\ 0.0 & 0.0\end{bmatrix}$ 及 $\beta_{\mathrm{cmt}} = 0.25$。按式 (3-5) 求最近邻索引、直通替代与 $\mathbf{Z}_q$ 的前向最大偏差、码本损失，并用中心有限差分（$\epsilon = 10^{-6}$）核验 $z_{e,0,0}$ 的承诺损失解析偏导。

<details><summary>提示</summary>

按全张量均值口径分母取 $TD = 4$；承诺损失对 $z_{e,0,0}$ 求导系数为 $2\beta_{\mathrm{cmt}} / (TD)$。

</details>
<details><summary>关键一步</summary>

第 0 帧距码字 0 平方差 $0.13$ 最小，第 1 帧距码字 1 平方差 $0.05$ 最小，命中 `[0, 1]`，前向最大偏差 `0.0`。

</details>
<details><summary>最终答案</summary>

码本损失 $(0.13 + 0.05)/4 = \mathbf{0.045}$；解析偏导 $\frac{2\times 0.25}{4}\times 0.2 = \mathbf{0.025}$，与有限差分偏差仅 `2.75 × 10⁻¹²`。

</details>

<a id="e03-08"></a>

#### E03-08（核心 2）：8 级 RVQ 残差信噪比递进、截断等价与轴序桥接

**题目**：对 128 帧 8 维高斯潜态训练 8 级 RVQ（每级 8 码字），按式 (3-12) 记录 $Q \in \{1, 2, 4, 8\}$ 级累积重建 SNR（`dB`）。仅启用前 $Q_{\mathrm{drop}} = 4$ 级推理，核验其 MSE 与全 8 级第 4 级是否一致，并将 `(128, 8)` 转为码本优先布局。

<details><summary>提示</summary>

各向同性高斯特征每级理论增益约 $6.02 \times 3 / 8 \approx 2.26\ \mathrm{dB}$；语言模型惯用 `(T, Q)`，编解码接口常返回 `(Q, T)`。

</details>
<details><summary>关键一步</summary>

$Q = 1, 2, 4, 8$ 级累积 SNR 依次为 `2.256`、`4.482`、`8.975`、`18.116 dB`。

</details>
<details><summary>最终答案</summary>

前 4 级截断 MSE 与完整 8 级第 4 级差值 `< 10⁻¹²`（严格等价）；轴序转置后形状为 `(8, 128)`。

</details>

<a id="e03-11"></a>

#### E03-11（核心 3）：非均匀码本与混合 VQ+FSQ 的信息密度算术

**题目**：按十进制口径（式 3-11、式 3-14 与式 3-21），结合 `vq_rvq_fsq.py` 中的 `codec_bitrate_bps`、`nonuniform_rvq_bitrate` 与 `hybrid_vq_fsq_bitrate` 完成三组核算：（1）**混合 VQ+FSQ**：`Voxtral Codec`（`12.5 Hz`，1 级 `8,192` 语义 VQ + 36 维 `21` 档声学 FSQ）的语义/声学分项码率、总码率与语义信息占比；（2）**非均匀 RVQ**：`MiMo-Audio-Tokenizer`（`25 Hz`，`2×1024 + 18×128`）在 `4 / 8 / 12 / 20` 层截断下的码率及相比均匀 `1,024` 码本的节省比例；（3）**均匀基线对照**：`Mimi` 6/8/16/32-cb、`Qwen3-TTS-12Hz`（16-cb）与四套单流（Single-Codec、S3Tokenizer、FocalCodec、TaDiCodec）码率。

<details><summary>提示</summary>

先记每维比特数：$\log_2 8192 = 13$、$\log_2 21 \approx 4.3923$、$\log_2 1024 = 10$、$\log_2 128 = 7$、$\log_2 2048 = 11$；音频码率一律按 $1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$ 换算。

</details>
<details><summary>关键一步</summary>

- **Voxtral 混合**：语义 `162.50 bps`（`7.60%`）+ 声学 `1,976.54 bps`（`92.40%`）= **`2,139.04 bps`（`2.14 kbps`）**；
- **MiMo 非均匀**：4/8/12/20-cb 依次为 **`0.85 / 1.55 / 2.25 / 3.65 kbps`**，相对均匀 `1,024` 码本依次省 **`15.0% / 22.5% / 25.0% / 27.0%`**。

</details>
<details><summary>最终答案</summary>

Mimi 6/8/16/32-cb 为 `0.825 / 1.10 / 2.20 / 4.40 kbps`（Qwen3-TTS-12Hz 同为 `2.20 kbps`）；单流理论载荷为 Single-Codec `304.6875 bps`、S3Tokenizer `316.9925 bps`（13-bit 定长打包为 `325 bps`）、FocalCodec `162.5 bps`、TaDiCodec `87.5 bps`。

</details>

<a id="e03-12"></a>

#### E03-12（核心 4）：超低帧率攒帧下界、破 6.25 Hz 辨析与 VFR / BPE 压缩

**题目**：（1）按式 (3-25) 核算 `50 / 25 / 12.5 / 7.5（VibeVoice）/ 6.25 / 5.0 / 3.125 / 1.5625 Hz` 的单帧物理攒帧底线（`ms`），并结合 `arXiv:2606.16969` 说明为何离线可破 `6.25 Hz` 而实时全双工仍受阻；（2）对 20 帧序列 `[0,0,0,0, 1, 2,2,2, 3, 4,4,4,4, 5,5, 0,0,0, 6, 7]` 按 $L_{\max}=4$ 合并求式 (3-26) 的 $\rho_{\mathrm{VFR}}$；（3）对 14 token 串 `[1,2,3, 1,2,3, 4, 1,2,3, 5, 1,2,3]` 合并 `(1,2)` 求 $\rho_{\mathrm{BPE}}$。

<details><summary>提示</summary>

物理攒帧底线为 $1{,}000 / f_r\ \mathrm{ms}$；区分“离线音素可重建性”与“实时因果等待延迟”两个维度。

</details>
<details><summary>关键一步</summary>

八档帧周期依次为 **`20.0 / 40.0 / 80.0 / 133.33 / 160.0 / 200.0 / 320.0 / 640.0 ms`**；`2606.16969` 证伪了 `6.25 Hz` 音素碰撞悬崖，离线可平滑下探至 `1.6～3.1 Hz`，但 `320～640 ms` 单帧攒帧时长超出实时全双工互动红线。

</details>
<details><summary>最终答案</summary>

VFR 合并缩为 9 单元得 $\rho_{\mathrm{VFR}} = 20 / 9 \approx \mathbf{2.2222\times}$；BPE 合并 4 次 `(1, 2)` 缩为 10 token 得 $\rho_{\mathrm{BPE}} = 14 / 10 = \mathbf{1.4\times}$。

</details>

<a id="e03-16"></a>

#### E03-16（核心 5）：流式上采样链与四类旗舰系统首包延迟账本

**题目**：按式 (3-32) 完成两组核算：（1）核对 `Code2Wav` `(8,5,4,3)` 叠 `(2,2)` 与 `Mimi` `(2,8,6,5,4)` 的总上采样倍率，验证均将 `12.5 Hz` 恢复至 `24 kHz`；（2）核算四套系统首包延迟：`Qwen3-TTS-Tokenizer-12Hz`（0.6B 实测 `93 ms` LM TTFP + `4 ms` 解码；1.7B 为 `101 ms`）、`Mimi + Moshi`（`12.5 Hz`, $B_{\mathrm{blk}}=1, B_{\mathrm{la}}=0, \Delta_{\mathrm{ac}}=1$）、`CosyVoice 2`（2-token 前瞻 `150 ms` 实测口径与 3-token 前瞻 `160 ms` 算法口径）及 `Qwen2.5-Omni` 滑窗 DiT（`50 Hz` 梅尔帧 `24 + 24` 帧 + `80 ms` ODE）。

<details><summary>提示</summary>

`Qwen2.5-Omni` 的 DiT 通过 `repeats = 2` 将 `25 Hz` Talker token 展成 `50 Hz` 梅尔帧，48 帧严格对应 `960 ms` 缓冲。

</details>
<details><summary>关键一步</summary>

`Code2Wav` $480 \times 4 = 1{,}920$、`Mimi` $2\times 8\times 6\times 5\times 4 = 1{,}920$，乘以 `12.5 Hz` 均得 `24 kHz`。

</details>
<details><summary>最终答案</summary>

`Qwen3-TTS-12Hz` **`97.0 ms`**（`93 + 4`，1.7B 为 `101 ms`）；`CosyVoice 2` 实测 **`150.0 ms`**（3-token 前瞻算法下界 `160.0 ms`）；`Mimi + Moshi` 算法下界 **`160.0 ms`**（含计算实测约 `200 ms`）；`Qwen2.5-Omni` 滑窗 DiT **`1,040.0 ms`**。

</details>

<details><summary>扩展阅读：其余 15 道分阶实验与参考解答（E03-01、02、04～07、09、10、13～15、17～20）</summary>

<a id="e03-01"></a>

#### E03-01：多分辨率 STFT 损失对相移与包络畸变的敏感度

**题目**：在 `16 kHz` 下生成 `2,048` 点双谐波信号 $0.6\sin(2\pi\cdot 220 t) + 0.3\sin(2\pi\cdot 880 t)$，对比相同信号、纯相移（$+0.8, -1.1\ \mathrm{rad}$）与高频包络畸变（改至 `0.12`, `1200 Hz`）在三尺度 `(256/512/1024)` 下的式 (3-1)～(3-2) 损失。

<details><summary>提示</summary>

纯相移下谱收敛几乎归零，对数幅度项受有限窗截断保留微弱基底。

</details>
<details><summary>最终答案</summary>

恒等信号为 `0.0`；纯相移谱收敛 `0.0021`（总损失 `0.3490`）；包络畸变谱收敛升至 `0.4814`（总损失 `1.3313`）。

</details>

<a id="e03-02"></a>

#### E03-02：GAN Hinge 对抗目标与归一化特征匹配损失手算核验

**题目**：设真样本打分 `[1.2, 0.8, 0.5, 1.5]`，弱假样本 `[-0.9, -0.4, -1.3, -0.2]`，强假样本 `[0.8, 0.9, 1.1, 0.7]`；第 1 层真/假特征为 $\begin{bmatrix}1.0 & -2.0\\ 0.5 & 1.5\end{bmatrix}$ 与 $\begin{bmatrix}0.9 & -1.8\\ 0.6 & 1.4\end{bmatrix}$，第 2 层真/假为 $[0.8, 0.2]$ 与 $[0.7, 0.3]$。按式 (3-3)～(3-4) 手算损失。

<details><summary>提示</summary>

特征匹配须先逐层做 $L_1$ 归一化再跨层平均。

</details>
<details><summary>最终答案</summary>

判别器 Hinge `0.55`（真 `0.175` + 假 `0.375`）；生成器 `codec_hinge` 从 `1.70` 降至 `0.15`；归一化特征匹配 `(0.10 + 0.20)/2 = 0.15`。

</details>

<a id="e03-04"></a>

#### E03-04：码本坍缩与 EMA 加死码过期重启机制修复

**题目**：设 $V = 32, D = 4$，160 帧零均值高斯特征（标准差 `0.5`），将 28 个码字偏移 `+6.0`。按式 (3-6)～(3-7) 对比朴素查找与 4 轮 EMA 重启（$\gamma = 0.8, N_{\mathrm{dead}} = 1.5$）。

<details><summary>最终答案</summary>

初始仅 `4/32` 活跃（利用率 `0.125`、困惑度 `3.595`）；经 4 轮累计 33 次重启后利用率回满 `1.0`、困惑度升至 `29.021`。

</details>

<a id="e03-05"></a>

#### E03-05：SimVQ 线性重参数化 $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$ 的全局耦合更新

**题目**：冻结 $\mathbf{C} \in \mathbb{R}^{16 \times 4}$，初始 $\mathbf{W} = \mathbf{I}_4$，按式 (3-8) 在单帧仅命中第 0 号码字时做一步学习率 `0.5` 更新，对比直接 VQ 与 SimVQ 移动的有效码字数。

<details><summary>最终答案</summary>

直接 VQ 仅移动 `1` 个码字；SimVQ 经格拉姆耦合 $\mathbf{C}\mathbf{C}^\top$ 同步移动全部 `16/16` 个码字。

</details>

<a id="e03-06"></a>

#### E03-06：Rotation Trick 正交旋转等价性与反向梯度转角验证

**题目**：按式 (3-9)～(3-10)，取 $\mathbf{z}_e = [2.0, 0, 0]^\top$、$\mathbf{z}_q = [0, 1.5, 0]^\top$、$\mathbf{g} = [1.0, 0, 0]^\top$，求 $\lambda_0$、正交与前向误差及反传梯度。

<details><summary>最终答案</summary>

$\lambda_0 = 0.75$；正交与前向误差均为 `4.44 × 10⁻¹⁶`；反传梯度 $\lambda_0\mathbf{R}_0^\top\mathbf{g} = [0.0, -0.75, 0.0]^\top$。

</details>

<a id="e03-07"></a>

#### E03-07：DAC 因子化 $\ell_2$ 归一化 VQ 的球面恒等与尺度不变性

**题目**：24 帧 16 维潜态降维至 8 维并在 32 码字上执行式 (3-13)，核验球面平方距离恒等误差与输入放大 $5\times$ 后的索引一致性。

<details><summary>最终答案</summary>

恒等最大偏差 `8.88 × 10⁻¹⁶`；输入放大 $5\times$ 后 24 帧索引 `100%` 一致。

</details>

<a id="e03-09"></a>

#### E03-09：隐式无查表量化器综合检验（FSQ、LFQ 与 BSQ 误差上界）

**题目**：按式 (3-15)～(3-17) 核验：（1）`[3]^8` 与 `[4]^8` 词表及 NeuCodec `50 Hz` 码率；（2）混合进制往返误差；（3）13 维 BSQ 实测最大误差 vs 理论上界 $2(1-1/\sqrt{13})$；（4）6 维 LFQ 均匀 vs 坍缩熵损失。

<details><summary>最终答案</summary>

词表分别为 `6,561` 与 `65,536`，NeuCodec 码率 `800.0 bps`，往返误差 `0.0`；13 维 BSQ 上界 `1.4453`、实测最大误差 `0.665195`；6 维 LFQ 均匀损失 `-3.6183` 远低于坍缩输入（约 `0`）。

</details>

<a id="e03-10"></a>

#### E03-10：Mimi 注意力前十层感受野、并行 Split-RVQ 与 WavLM 余弦蒸馏

**题目**：按式 (3-18) 核算 Mimi 注意力前 10 层因果 SEANet（对照简化 5 层与 EnCodec 10 层），再按式 (3-19)～(3-20) 检验 64 帧 8 维潜态的并行 Split-RVQ 重构 MSE 与 WavLM 余弦损失。

<details><summary>最终答案</summary>

Mimi 注意力前步幅 `960`（`25 Hz`）、感受野 `4,280` 点（`178.33 ms`），总步幅 `1,920`（`12.5 Hz`）；简化 5 层为 `1,920 / 4,944` 点，EnCodec 10 层为 `320 / 1,438` 点；Split-RVQ 重构 MSE `0.196548`，余弦蒸馏损失 `0.208828`。

</details>

<a id="e03-13"></a>

#### E03-13：转置卷积棋盘混叠与 BigVGAN Snake 周期激活单调性

**题目**：按式 (3-27) 比较 $N_{\mathrm{in}}=8, S=2$ 下 $K=5$ 与 $K=4$ 的内部重叠重数；按式 (3-28) 在 `[-2, 2]` 9 点网格验证 $\alpha=2.0$ 的 Snake 激活单调性。

<details><summary>最终答案</summary>

$K=5, S=2$ 内部重数在 `[2.0, 3.0]` 交替跳变，$K=4, S=2$ 恒为 `[2.0, 2.0]`；Snake 满足 $f_2(0)=0.0$ 且差分严格为正。

</details>

<a id="e03-14"></a>

#### E03-14：两层空洞因果 Conv1D 环形缓存等价性与流式 iSTFT 尾长

**题目**：40 帧 3 通道输入经 $(K_1=3, d_1=1)$ 与 $(K_2=3, d_2=2)$ 两层因果卷积，按式 (3-30) 求缓存帧数并比对分块 `[1,3,5,7,11,13]` 流式与离线误差；按式 (3-29) 求 $N_{\mathrm{fft}}=1024, H=256$ 的 iSTFT 尾长。

<details><summary>最终答案</summary>

两层缓存帧数分别为 `2` 与 `4`，不等长分块流式最大误差 `4.44 × 10⁻¹⁶`；流式 iSTFT 最小尾长 `768` 点（`48 ms`）。

</details>

<a id="e03-15"></a>

#### E03-15：块边界硬切 vs. 互补 Hann 窗 OLA 交叉淡化压制咔哒声

**题目**：`16 kHz` 下 4 段 `40 ms` 分块 `240 Hz` 正弦波（奇数块相移 `0.75 rad`），按式 (3-31) 用 128 点（`8 ms`）互补 Hann OLA 拼接并比较最大边界差分。

<details><summary>最终答案</summary>

窗和误差 `0.0`；硬切最大边界差分 `0.3435`，经 OLA 降至 `0.0677`（咔哒压制 `5.08×`）。

</details>

<a id="e03-17"></a>

#### E03-17：域外伪影探针——语音码本在音乐与强擦音上的失真跌落

**题目**：用低频前 4 维主导语音拟合 16 码字码本，按式 (3-33) 比较域内语音与高频活跃域外音乐/擦音的量化 SNR。

<details><summary>最终答案</summary>

域内语音 `3.411 dB`，域外骤跌至 `0.372 dB`，净跌落 `3.04 dB`。

</details>

<a id="e03-18"></a>

#### E03-18：全章端到端综合校验

**题目**：运行 `chapter03_experiments --exercise E03-18`，一次性核对 Split-RVQ MSE、6 维 FSQ `[4]^6` 活跃码字数、因果环形缓存误差、互补 OLA 咔哒比与 `12.5 Hz` 首包延迟。

<details><summary>最终答案</summary>

Split-RVQ MSE `0.196548`；FSQ 64 帧自然激活 `63` 个互异码字；因果流式偏差 `4.44 × 10⁻¹⁶`；OLA 将咔哒比由硬切 `7.281` 压至 `1.469`；首包延迟锁定 `97.0 ms`。

</details>

<a id="e03-19"></a>

#### E03-19：普通话四声基频轮廓正交多项式刻画与跨说话人半音移调不变性

**题目**：按式 (3-22) 在 40 帧内合成普通话四声轮廓，对比男声 $f_{\mathrm{ref}}=130\ \mathrm{Hz}$ 与女声 $230\ \mathrm{Hz}$ 的正交矩签名、阴平绝对频率及半音重投影偏差。

<details><summary>最终答案</summary>

阴平 $c_0 = +7.0000\ \mathrm{st}$、阳平 $c_1 = +5.5953\ \mathrm{st}$、上声 $c_2 = +16.0000\ \mathrm{st}$、去声 $c_1 = -10.0132\ \mathrm{st}$；男女声阴平分别为 `194.78 Hz` 与 `344.61 Hz`，跨说话人半音偏差 `3.55 × 10⁻¹⁵ st`。

</details>

<a id="e03-20"></a>

#### E03-20：极低码率语义量化声调坍塌 vs. ToneUnit FSQ 与残差基频码本恢复

**题目**：在 120 条含共振峰干扰的四声样本上，按式 (3-23)～(3-24) 对比 4 簇粗语义 K-means（$w_{f_0}=0.05$）、`ToneUnit` $5\times 5\times 5$ FSQ 与叠加 16 码字残差基频 VQ 的 RMSE 与准确率。

<details><summary>最终答案</summary>

粗语义单码本仅留 `2.40%` 基频方差，RMSE `3.5378 st`（`353.8¢`）、准确率 `23.33%`；`ToneUnit` FSQ 与残差 VQ 均将准确率恢复至 `100.0%`，RMSE 依次降至 `1.4773 st`（`147.7¢`）与 `0.4768 st`（`47.7¢`）。

</details>

</details>

> **本章如果只记住 3 件事 & 下一章阅读导航**：
>
> 1. **离散量化的三道防线**：用直通估计（STE）加对称拉扯（式 `3-5`）打通反向传播；靠 EMA 重启、SimVQ 或无字典的 FSQ 格点（式 `3-15`）彻底告别码本坍缩；对普通话等声调语言须单列基频监督防止四声拉平（式 `3-22`）。
> 2. **语义-声学并行解耦与帧率边界**：Mimi 并行 Split-RVQ（式 `3-19`）与 Voxtral 混合 VQ+FSQ（式 `3-14`）避免了语义与声学梯度打架；离线可破 `6.25 Hz` 下探 `1.6～3.1 Hz`，但实时全双工因物理攒帧预算坚守 `12.5 Hz`（`80 ms`）甜点。
> 3. **零咔哒声码器与亚百毫秒首包**：转置卷积满足 $S \mid K$ 消棋盘伪影（式 `3-27`）；严格因果环形缓存（式 `3-30`）配合 16 码本直解 `Code2Wav` 将首包压至 `97 ms`，非因果分块则须用互补 Hann OLA（式 `3-31`）消除接缝爆音。
> - **下一章怎么读（为何第 4 章回接第 2 章，而第 5～6 章全面用本章）**：接下来进入[第 4 章（语音识别、语音翻译与说话人日志）](04_asr-translation-speaker.md)——因为“听写转文字”只需要**单向听懂声音、不用把声音再合回去**，工业 ASR 会直接回接**第 2 章**零量化损失的连续梅尔谱与自监督前端；而从[第 5 章（语音合成与发声生成）](05_tts-speech-generation.md)与[第 6 章（全模态多流主干架构）](06_multistream-omni-architectures.md)开始，模型必须自己“开口说话”，届时本章的离散码本与因果声码器将全面上场。

---

## 原始资料与延伸阅读

1. **量化与梯度稳定化**：van den Oord, A. et al. (2017), *VQ-VAE* (`arXiv:1711.00937`); Mentzer, F. et al. (2023), *FSQ* (`arXiv:2309.15505`); Yu, L. et al. (2023), *LFQ / MAGVIT-v2* (`arXiv:2310.05737`); Zhao, Y. et al. (2024), *BSQ* (`arXiv:2406.07548`); Fifty, C. et al. (2024), *Rotation Trick* (`arXiv:2410.06424`); Zhu, Y. et al. (2024), *SimVQ* (`arXiv:2411.02038`).
2. **因果流式与声学支柱**：SoundStream (`arXiv:2107.03312`); EnCodec (`arXiv:2210.13438`); DAC (`arXiv:2306.06546`); BigCodec (`arXiv:2409.05377`); Moshi & Mimi (`arXiv:2410.00037`); Qwen3-TTS-Tokenizer-12Hz (`arXiv:2601.15621`); MOSS-Audio-Tokenizer (`arXiv:2602.10934`); MiMo-Audio-Tokenizer (`arXiv:2512.23808`); SAC (`arXiv:2510.16841`).
3. **FSQ、混合量化与连续桥接**：X-Codec 2.0 / Llasa (`arXiv:2502.04128`); NVIDIA NanoCodec (`arXiv:2508.05835`); NeuCodec (`arXiv:2509.09550`); VibeVoice (`arXiv:2508.19205`, `2601.18184`); MingTok-Audio (`arXiv:2511.05516`); Voxtral Codec (`arXiv:2603.25551`); Kanade / MioCodec (`arXiv:2602.00594`); Writability Probe (`arXiv:2612.14317`).
4. **超低帧率辨析、变帧率与声调保真**：FocalCodec & Stream (`arXiv:2502.04465`, `2509.16195`); TaDiCodec (`arXiv:2508.16790`); FlexiCodec (`arXiv:2510.00981`); Probing Low Frame Rate (`arXiv:2606.16969`); ZipCodec (`arXiv:2609.11642`); ToneUnit (`arXiv:2406.08989`); Lexical Tone Quantization (`arXiv:2604.07467`).
5. **神经声码器与流式还原**：HiFi-GAN (`arXiv:2010.05646`); BigVGAN (`arXiv:2206.04658`); Vocos (`arXiv:2306.00814`); HiFTNet (`arXiv:2309.09493`); Qwen2.5-Omni Sliding-Window DiT (`arXiv:2503.20215`).
