# 第 0 章 · 声音信号、信息论与序列注意力按需基石

🌐 **简体中文** ｜ [English](../chapters_en/00_math-foundations.md)

语音与全模态大模型横跨声学信号处理、信息论与序列神经网络三套记号。本章只讲读懂第 1～2 章及全书工程账本真正必需的最小数学底座，按“时间采样 → 幅度量化 → 概率分布 → 时频变换 → 因果卷积 → 注意力与位置编码”线性推进，不设任何前向依赖；其余专题数学（VQ/RVQ/FSQ、CTC、OT-CFM、TMRoPE 与音频强化学习 RL）一律归口至对应主讲章节就地推导，索引见 [§0.3.1](#sec-0-3-1)。

> **前置与阅读指引**：本章分两关推进——**关卡 1A（[§0.1](#sec-0-1)）**仅用实数采样、对数分贝、向量点积与概率熵，读完即可无障碍进入[第 1 章](01_problem-definition.md)；**关卡 1B（[§0.2](#sec-0-2)）**补齐短时傅里叶变换、梅尔谱、1D 因果卷积、GQA 显存账与 1D RoPE，直接解锁[第 2 章](02_acoustic-frontends-ssl.md)及后续架构主线。全章 4 处长证明均折叠在可展开抽屉中，首遍可先抓正文五件套与手算例，再按需展开推导。全部手算例均由纯 NumPy 核 [`math_foundations.py`](../codes/chapters/ch00/core/math_foundations.py) 与练习入口 [`chapter00_exercises.py`](../codes/chapters/ch00/chapter00_exercises.py) 离线复现；配合查阅 [HB-00 源码与实战手册索引](../codes/chapters/ch00/research/README.md)、[HB-05 练习、试听与实验手册](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md) 与零安装浏览器实验室 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)、[Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html)、[Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html)、[Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html) 效果更佳。

### 本章核心符号速查

> 首遍阅读不必背诵下表，可先跳过正文遇到再回查。

| 符号 | 含义与角色定位 | 典型维度 / 单位 / 取值 | 易混边界提醒 |
|---|---|---|---|
| $x[n], f_s$ | 离散声波采样序列与采样率（输入） | $n\in\mathbb{Z}_{\ge 0}$，单位 $\mathrm{Hz}$ | $f_s$ 表示采样率，不与人声基频 $f_0$ 混淆 |
| $B_{\mathrm{bit}}, \Delta_{\mathrm{pcm}}$ | 均匀量化位深与相邻刻度步长（调控） | $B_{\mathrm{bit}}\in\mathbb{Z}_{>0}$，$\Delta_{\mathrm{pcm}}=2A_{\max}/2^{B_{\mathrm{bit}}}$ | 码率用十进制 `kbps`，显存用二进制 `GiB` |
| $\mathbf{z}, T_{\mathrm{temp}}, \mathbf{p}, \mathbf{q}$ | 模型给各候选项打出的原始分数（可正可负，尚未换算为概率）、温度、真实与预测分布 | $\mathbf{z}\in\mathbb{R}^V$，$T_{\mathrm{temp}}>0$，$\sum p_i=1$ | 温度固定写 $T_{\mathrm{temp}}$，不与步数 $T$ 混写 |
| $X[k, \ell], H$ | 短时傅里叶（STFT）复频谱与帧移（状态/调控） | 形状 `(F, L)`，$k$ 为频点、$\ell$ 为帧号 | 帧号用 $\ell$，网络层号用 $l$ |
| $\mathbf{W}_{\mathrm{mel}}, \mathbf{M}_{\mathrm{mel}}$ | 三角梅尔滤波器矩阵与对数梅尔谱 | $\mathbf{W}_{\mathrm{mel}}\in\mathbb{R}^{B_{\mathrm{mel}}\times F}$，输出 `(B_mel, L)` | 只压缩频率维，不改变时间帧率 $f_s/H$ |
| $k_l, s_l, d_l, S_l, R_l$ | 第 $l$ 层卷积核宽、步长、空洞率、累计步长与感受野 | 均为正整数，$S_0=1, R_0=1$ | 感受野增量乘**输入**步长 $S_{l-1}$ 而非 $S_l$ |
| $H_q, H_{\mathrm{kv}}, d_k, d_h, M_{\mathrm{KV}}$ | 查询头数、键值头数、单头维度与 KV 缓存字节数 | $d_k=d_v=d_h$，$g_{\mathrm{gqa}}=H_q/H_{\mathrm{kv}}$，单位 `GiB` | 单头维度 $d_k=d_h$，显存按二进制 `GiB` 记账 |
| $\mathbf{R}_{\Theta, m}^{(i)}, \theta_i, B_{\mathrm{rope}}$ | 一维旋转位置编码第 $i$ 平面旋转矩阵、每步转角与基频底数 | $\theta_i=B_{\mathrm{rope}}^{-2i/d_h}$（弧度/步） | 内积只依赖相对位移 $n-m$，旋转不改变向量长度 |

---

> **零基础 3 分钟看懂深度学习 4 个零件**（完全没学过神经网络，先看这 4 条生活类比再进正文）：
>
> - **张量形状 `(B, T, D)` = 一叠 Excel 表格**：`B` 是这一叠里同时处理的录音条数（批次大小，几张工作表）；`T` 是每条录音切出的时间步行数；`D` 是每一行里用来描述声音特征的列数（维度）。比如 `(2, 100, 80)` 就是同时放着 2 张表，每张 100 行时间帧、每行 80 列声音数字。
> - **损失、梯度与反向传播 = 蒙眼下山找最低谷**：**损失（Loss）**是模型当前所处的海拔高度（越低猜得越准）；**梯度**是脚底感受到的坡度方向（往哪边迈步下坡最快）；**反向传播**就是把山脚下的误差信号一层层往回传，告诉每个零件该往哪个方向微调。
> - **权重矩阵与冻结 = 调音台旋钮与加盖防护罩**：神经网络里密密麻麻的参数叫**权重矩阵**，每次矩阵乘法相当于按旋钮刻度把输入特征重新混合；训练就是反复拧旋钮压低损失；**冻结**某个模块等于给这片旋钮扣上透明罩子，只允许拧新接上的旋钮，防止把原来学好的本事拧坏。
> - **预训练、SFT、蒸馏与 GAN = 四种学艺方式**：**预训练**是自己狂刷海量无答案“完形填空题”练出语感与听觉通识；**监督微调（SFT）**是拿带标准答案的考卷由老师逐题批改；**蒸馏**是让强壮的大老师给每题打出完整细分布，带着轻量学生抄近道模仿；**对抗训练（GAN）**则是让假画师（生成器）与鉴定师（判别器）互相找茬，倒逼假画师越画越真。

<a name="sec-0-1"></a>

## 0.1 关卡 1A：采样定理、量化信噪比、分贝与信息论概率

大自然里的声音是空气压强的连续波动，而显卡只能处理离散整数与有限精度浮点张量。关卡 1A 按四步把连续声波送入概率空间：**时间轴切片（采样）→ 幅度轴刻尺（量化与分贝）→ 向量空间打分（点积、余弦与稳定 Softmax）→ 概率空间度量差距（熵、交叉熵与非对称 KL）**。

![图88 四关卡数学进阶路线与全书章节依赖地图](../figures/fig88_concept_gate_roadmap.png)

*图 88 导读：看什么——五列五色卡片对应四级数学关卡（阶段 1 拆为 1A 蓝与 1B 绿两列，中段为关卡 2a/2b，右端为关卡 3 扩展）；轴/方向是什么——从左向右表示先修依赖流向（连线不代表耗时）；证明哪句结论——左端关卡 1A→1B 构成本章最小底座，中段关卡 2a→2b 按需归口第 3～6 章主讲节，右端紫色虚线关卡 3 收录于[附录 C](23_appendix-advanced-math.md)，初学者无需一次硬啃全书公式。*

<a name="sec-0-1-1"></a>

### 0.1.1 采样定理、奈奎斯特混叠折返与吉布斯现象

电影里加速的汽车轮毂常在镜头中显得倒转，并不是车轮真的反转，而是摄像机每秒拍的帧数有限，两帧之间辐条转过超过半圈后，人眼会按“转角更短的近路”脑补出低速倒转。音频时间采样遵循完全相同的三角周期机制：麦克风每隔 $T_s = 1 / f_s$ 秒记录一次连续声压 $x(t_{\mathrm{c}})$ 的瞬时电压，得到离散序列 $x[n] = x(n T_s)$。

为什么高于一半采样率的频率会折返？从高中三角函数的周期性就能看明白：频率每差一个 $f_s$，相邻两个采样点之间的相位差就刚好差整整一圈 $2\pi$，采出的正弦或余弦数值分毫不差。如果把真实频率 $f$ 减去离它最近的 $f_s$ 整数倍后得到负数（例如 $6500 - 8000 = -1500$），负频率只表示波形反相倒转，听感上的频率高低仍是它的绝对值。因此，一旦原始高频超过折叠频率 $f_{\mathrm{nyq}} = f_s / 2$，它在离散点上就会与某个低频替身逐点重合，发生不可逆的**混叠**：

$$
\begin{aligned}
f_s &> 2 f_{\max}, \\
f_{\mathrm{alias}}(f)
&= \left\lvert f - f_s \cdot
   \operatorname{round}\!\left(\frac{f}{f_s}\right) \right\rvert
\end{aligned}
\tag{0-1}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $f_s$ | 调控 | 采样率，即每秒采集的声音快照次数 | 实标量，单位 $\mathrm{Hz}$（常见 $8\text{–}48\ \mathrm{kHz}$） |
| $f_{\max}$ | 输入 | 原始连续信号中非零能量的最高频率 | 实标量，单位 $\mathrm{Hz}$，$f_{\max} \ge 0$ |
| $f$ | 输入 | 待检测的某个单一正弦成分的真实频率 | 实标量，单位 $\mathrm{Hz}$，$f \ge 0$ |
| $\operatorname{round}(\cdot)$ | 状态 | 四舍五入取最近整数，找最近的采样率整数倍 | 整数映射，$\mathbb{R}\to\mathbb{Z}$ |
| $f_{\mathrm{alias}}(f)$ | 输出·目标 | 混叠后在离散序列中呈现的表观假频率 | 实标量，单位 $\mathrm{Hz}$，落入 $[0, f_s/2]$ |

> **30 秒代入验算**：设采样率 $f_s = 8000\ \mathrm{Hz}$（折叠频率 $4000\ \mathrm{Hz}$），对真实频率 $f = 6500\ \mathrm{Hz}$ 的正弦波 $\sin(2\pi \cdot 6500\,t_{\mathrm{c}})$ 直接采样。
>
> - **① 算假频率**：先算比值 $f / f_s = 6500 / 8000 = 0.8125$；再取最近整数 $\operatorname{round}(0.8125) = 1$；代入式 `(0-1)` 得 $f_{\mathrm{alias}} = \lvert 6500 - 8000 \times 1 \rvert = 1500\ \mathrm{Hz}$。
> - **② 看低频替身为何带负号**：把采样时刻 $t_{\mathrm{c}} = n / 8000$ 代入相位角，约分得 $2\pi \cdot 6500 \cdot (n/8000) = 13\pi n / 8$。拆成整圈与剩余角：$13\pi n / 8 = 2\pi n - 3\pi n / 8$。由高中诱导公式 $\sin(2\pi n - \alpha) = -\sin\alpha$，直接得到 $\sin(13\pi n/8) = -\sin(3\pi n/8)$，负号正来自减完 $8000\ \mathrm{Hz}$ 后的反相。
> - **③ 前 4 个采样点逐点核对**：

| 采样序号 $n$ | 真实高频 $\sin(13\pi n / 8)$ | 反相低频替身 $-\sin(3\pi n / 8)$ | 两者差值 |
|---|---|---|---|
| $n = 0$ | $0.000000$ | $0.000000$ | $0$ |
| $n = 1$ | $-0.923880$ | $-0.923880$ | $0$ |
| $n = 2$ | $-0.707107$ | $-0.707107$ | $0$ |
| $n = 3$ | $+0.382683$ | $+0.382683$ | $0$ |

四个采样点小数点后六位逐点重合，任何后续神经网络都无法把这串数字再分辨回 $6.5\ \mathrm{kHz}$。

为什么不能只设 $f_s = 2 f_{\max}$？因为恰好落在折叠边界 $f = f_s / 2$ 时，每步相位刚好走 $\pi$ 弧度：对正弦波有 $\sin(\pi n) = 0$，整段波形在离散序列里凭空消失为静音；对余弦波有 $\cos(\pi n + \phi) = (-1)^n\cos\phi$，初始相位 $\phi$ 与振幅缩放 $\cos\phi$ 彻底混在一起。因此语音工程按目标频带留出余量：电话窄带 $8\ \mathrm{kHz}$（可用带宽 $4\ \mathrm{kHz}$，覆盖声带振动音高即基频 $f_0 \approx 80\text{–}300\ \mathrm{Hz}$ 与前三个口腔共鸣峰 $F_1\text{–}F_3$，但声音发闷）、宽带 ASR $16\ \mathrm{kHz}$（保留 `/s/, /f/` 等清脆齿擦音）、高质量对话与 TTS $24\ \mathrm{kHz}$（自然还原气声唇齿音）、音乐制作 $44.1 / 48\ \mathrm{kHz}$（超出人耳极限 $20\ \mathrm{kHz}$ 并预留过渡带）。

更进一步，为了在降采样前挡住高于 $f_s / 2$ 的高频，也不能采用“一刀切”的理想陡峭滤网：数学上强行垂直截断高频，相当于把突变的波形边缘拉扯出不断来回晃动的余波。遇到 `/p/, /t/, /k/` 等瞬间炸开的爆破音时，无论滤网设计得多精细，阶跃边缘旁始终会甩出约 **8.95%** 的恒定多余波纹（双边 $-1\to +1$ 跳变合计峰峰值过冲 $17.90\%$），称为**吉布斯现象**。工程抗混叠重采样器因此都会在 $0.45 f_s \to 0.50 f_s$ 预留平滑过渡带，在把无用高频能量压低到亿分之一以下（下一节用分贝记）的同时消解爆破音前的振铃（其频域截断与时域振荡的精确对应在学完 [§0.2.1](#sec-0-2-1) 的傅里叶变换后就会清晰呈现）。注意区分：**吉布斯现象**是硬截断高频导致的波形振铃，[§0.1.4](#sec-0-1-4) 的**吉布斯不等式**则是 KL 散度非负的信息论定理。

<details data-pdf-mode="open-compact">
<summary>推导证明：混叠三角折叠恒等式、理想低通 sinc 逆变换与吉布斯常数 Si(π)</summary>

> 本折叠框中的“推导 2”会用到逆傅里叶变换，零基础读者可先看“推导 1”，待学完 [§0.2.1](#sec-0-2-1) 后再回头选读“推导 2”。

**推导 1 · 任意整数倍折返代数**：对正整数 $k$ 与频率 $f' = k f_s \pm f$，因 $2\pi k n$ 恒为 $2\pi$ 的整数倍，由三角函数周期性与奇偶性得：

$$
\begin{aligned}
\cos\!\left(2\pi \frac{k f_s \pm f}{f_s} n\right)
&= \cos\!\left(\pm 2\pi \frac{f}{f_s} n\right)
 = \cos\!\left(2\pi \frac{f}{f_s} n\right), \\
\sin\!\left(2\pi \frac{k f_s \pm f}{f_s} n\right)
&= \sin\!\left(\pm 2\pi \frac{f}{f_s} n\right)
 = \pm \sin\!\left(2\pi \frac{f}{f_s} n\right)
\end{aligned}
$$

余弦分量在 $k f_s - f$ 折返时同相，而正弦分量发生相位反转（复频谱共轭翻转）。

**推导 2 · 理想砖墙低通核与 8.95% 过冲极限**：设 $\mathrm{j} = \sqrt{-1}$ 为虚数单位，$f_c$ 为低通截止频率，$\mathbb{I}(\cdot)$ 为示性函数（括号内条件成立取 $1$，否则取 $0$）。将矩形频率响应 $H_{\mathrm{ideal}}(f)=\mathbb{I}(\lvert f\rvert\le f_c)$ 做逆傅里叶变换，得到时域冲激响应：

$$
\begin{aligned}
h_{\mathrm{ideal}}(t_{\mathrm{c}})
&= \int_{-f_c}^{+f_c} e^{\mathrm{j} 2\pi f t_{\mathrm{c}}}\,\mathrm{d}f \\
&= \frac{e^{\mathrm{j} 2\pi f_c t_{\mathrm{c}}}
   - e^{-\mathrm{j} 2\pi f_c t_{\mathrm{c}}}}{\mathrm{j} 2\pi t_{\mathrm{c}}} \\
&= 2 f_c \frac{\sin(2\pi f_c t_{\mathrm{c}})}{2\pi f_c t_{\mathrm{c}}}
 = 2 f_c \operatorname{sinc}(2 f_c t_{\mathrm{c}})
\end{aligned}
$$

当单位阶跃信号通过该核卷积后，在首个极值点 $t_{\mathrm{c}} = 1 / (2 f_c)$ 处的超调由威尔布拉汉姆–吉布斯常数决定：

$$
\begin{aligned}
G_{\mathrm{Gibbs}}
&= \frac{1}{\pi}\int_{0}^{\pi} \frac{\sin u}{u}\,\mathrm{d}u - \frac{1}{2} \\
&= \frac{\operatorname{Si}(\pi)}{\pi} - \frac{1}{2}
 \approx \frac{1.851937}{3.141593} - 0.5 \approx 0.08949
\end{aligned}
$$

</details>

![图1 奈奎斯特欠采样时域混叠折返与均匀 PCM 位深信噪比对比](../figures/fig01_ch00_sampling_aliasing.png)

*图 1 导读：看什么——左栏追踪高频正弦波与低频反相替身在欠采样点上的交汇，右栏展示均匀量化位深与信噪比的线性斜率；轴是什么——左栏横轴为时间、纵轴为归一化幅值，右栏横轴为位深 $B_{\mathrm{bit}}$、纵轴为 $\mathrm{SQNR}\ (\mathrm{dB})$；证明哪句结论——直观验证式 `(0-1)` 的逐点重合不可逆性，并预告式 `(0-2)` 每多 $1\ \mathrm{bit}$ 抬升 $6.02\ \mathrm{dB}$ 的直线规律。*

> **失效边界**：直接用切片 `wav[::2]` 将 $16\ \mathrm{kHz}$ 音频降采样至 $8\ \mathrm{kHz}$ 而不加抗混叠低通滤波时，$4\text{–}8\ \mathrm{kHz}$ 齿擦音 `/s/` 会镜像折返进 $0\text{–}4\ \mathrm{kHz}$ 语音频带并产生无法修复的金属嗡鸣；反之，若强行采用零过渡带的陡峭砖墙滤波，爆破音前会出现可闻的“预回声”振铃。

<a name="sec-0-1-2"></a>

### 0.1.2 均匀 PCM 量化积分推导、波峰因数、码率与分贝

采样解决了“多久记一次”，**量化**解决“每次电压允许记几位二进制数”。把连续幅值 $[-A_{\max}, +A_{\max}]$ 划分成 $2^{B_{\mathrm{bit}}}$ 格等距刻度，相当于用一把有限刻度的阶梯尺去量身高——每个采样点四舍五入到最近刻度，丢掉的零头就是量化误差 $e[n] = \hat{x}[n] - x[n]$。语音编码通常采用**中平型（mid-tread）**刻度，把 `0` 直接设为一条刻度线（例如 `..., -0.25, 0, +0.25, ...`），使 $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$ 内的微弱底噪归零，而不是像中升型（把 `0` 夹在 `-0.125` 与 `+0.125` 之间）那样在静音时上下跳变。

在 Bennett 高分辨率四假设下（无削波、位深足够高、单台阶内幅值分布平滑、信号变化足够丰富使丢掉的零头表现得像随机噪声），相邻台阶步长为 $\Delta_{\mathrm{pcm}} = 2 A_{\max} / 2^{B_{\mathrm{bit}}}$，量化误差均匀分布在 $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$，方差恒为 $\sigma_e^2 = \Delta_{\mathrm{pcm}}^2 / 12$。为什么分母是 `12` 而不是最大误差平方对应的 `4`？因为误差在区间里均匀铺开，大多数样本都落在靠近 `0` 的中间地带，只有少数样本贴到 $\pm \Delta_{\mathrm{pcm}}/2$ 边缘，平方求平均自然缩成最大平方 $(\Delta_{\mathrm{pcm}}/2)^2 = \Delta_{\mathrm{pcm}}^2/4$ 的三分之一，也就是 $\Delta_{\mathrm{pcm}}^2/12$（完整积分见下方折页）。满幅正弦平均功率为 $P_s = A_{\max}^2 / 2$，代入分贝比值后振幅 $A_{\max}$ 上下消去，再用对数乘法拆加法：

$$
\begin{aligned}
\mathrm{SQNR}_{\mathrm{dB}}
&= 10\log_{10}\!\left(\frac{P_s}{\sigma_e^2}\right) \\
&= 10\log_{10}\!\left(
   \frac{A_{\max}^2 / 2}{(4 A_{\max}^2 / 2^{2 B_{\mathrm{bit}}}) / 12}
   \right) \\
&= 10\log_{10}\!\left(\frac{3}{2}\right)
 + B_{\mathrm{bit}}\cdot 10\log_{10}(4) \\
&\approx 6.0206\,B_{\mathrm{bit}} + 1.7609
\end{aligned}
\tag{0-2}
$$

这两个常见数字都有直白的物理来历：**$6.0206 = 10\log_{10}(4)$** 来自“每多 1 bit，刻度数量翻倍、台阶步长减半，误差能量 $\Delta_{\mathrm{pcm}}^2/12$ 缩成原来的 $1/4$”，因此每加 1 bit 稳赚 $6.02\ \mathrm{dB}$；**$1.7609 = 10\log_{10}(3/2)$** 则来自满幅正弦波功率系数 $1/2$ 除以均匀误差系数 $4/12 = 1/3$ 所得的比值 $3/2$。

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $A_{\max}$ | 调控 | 量化器不削波的满量程幅值上限 | 实标量，归一化常取 $1.0$，对应 `0 dBFS`（相对数字满量程分贝） |
| $B_{\mathrm{bit}}$ | 调控 | 均匀 PCM 每个采样点的量化位深 | 正整数，单位 `bit`（语音常用 $16$ 或 $24$） |
| $\Delta_{\mathrm{pcm}}$ | 状态 | 相邻两级量化台阶之间的电压间距 | 实标量，$\Delta_{\mathrm{pcm}} > 0$，每增 $1\ \mathrm{bit}$ 减半 |
| $P_s$ | 输入 | 满量程正弦信号的平均功率 | 实标量，$P_s = A_{\max}^2 / 2 > 0$ |
| $\sigma_e^2$ | 状态 | 均匀量化误差的均方功率（噪声方差） | 实标量，$\sigma_e^2 = \Delta_{\mathrm{pcm}}^2 / 12 > 0$ |
| $\mathrm{SQNR}_{\mathrm{dB}}$ | 输出·目标 | 信号与量化噪声功率比的分贝值 | 实标量，单位 $\mathrm{dB}$，越大越纯净 |

> **30 秒代入验算**：先看 `3-bit` 有符号补码阶梯尺（$A_{\max} = 1.0$，共 $2^3 = 8$ 格，步长 $\Delta_{\mathrm{pcm}} = 2.0 / 8 = 0.25$，误差盒宽 $\pm 0.125$）。因为有符号整数要分出 1 格给 `0`，负半轴占 4 格（`-4` 到 `-1`）、正半轴只剩 3 格（`+1` 到 `+3`），所以 8 个合法刻度分别是 `[-1.00, -0.75, -0.50, -0.25, 0.00, +0.25, +0.50, +0.75]`——右端到 `+0.75` 就封顶，而不是 `+1.00`。三个典型样点的落点如下表：

| 3-bit 原始样点 $x[n]$ | 最近合法刻度 $\hat{x}[n]$（补码整数） | 量化误差 $e = \hat{x} - x$ | 是否越界削波 |
|---|---|---|---|
| $+0.31$ | $+0.25$（`+1`） | $-0.06$ | 否（在 $\pm 0.125$ 内） |
| $-0.62$ | $-0.50$（`-2`） | $+0.12$ | 否（贴近边界） |
| $+0.95$ | $+0.75$（`+3`） | $-0.20$ | 是（超出正半轴顶格，触发削波） |

再把常见录音位深代入式 `(0-2)`：`4-bit`（16 级）仅 $25.84\ \mathrm{dB}$；`8-bit`（256 级）为 $49.93\ \mathrm{dB}$；标准 `16-bit`（$65{,}536$ 级，$\Delta_{\mathrm{pcm}} \approx 0.00003052$）为 $6.0206 \times 16 + 1.7609 =$ **$98.09\ \mathrm{dB}$**；`24-bit`（$16{,}777{,}216$ 级）达 $146.26\ \mathrm{dB}$。

<details data-pdf-mode="open-compact">
<summary>推导证明：均匀量化噪声方差 Δ²/12 与满量程正弦功率定积分</summary>

**推导 1 · 误差方差 $\Delta_{\mathrm{pcm}}^2 / 12$**：在 $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$ 上概率密度为常数 $p_E(e) = 1 / \Delta_{\mathrm{pcm}}$，由奇函数对称性知 $\mathbb{E}[E] = 0$，故方差等于二阶矩定积分：

$$
\begin{aligned}
\sigma_e^2
&= \int_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2}
   \frac{1}{\Delta_{\mathrm{pcm}}}\, e^2\,\mathrm{d}e \\
&= \frac{1}{\Delta_{\mathrm{pcm}}}
   \left[\frac{e^3}{3}\right]_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2} \\
&= \frac{1}{3\Delta_{\mathrm{pcm}}}
   \left(\frac{\Delta_{\mathrm{pcm}}^3}{8}
   + \frac{\Delta_{\mathrm{pcm}}^3}{8}\right)
 = \frac{\Delta_{\mathrm{pcm}}^2}{12}
\end{aligned}
$$

**推导 2 · 满量程正弦波平均功率**：对 $x(t_{\mathrm{c}}) = A_{\max}\sin(2\pi f_0 t_{\mathrm{c}})$ 利用倍角恒等式 $\sin^2\theta = (1 - \cos 2\theta)/2$ 在一个整周期 $T_0 = 1/f_0$ 上求平均：

$$
\begin{aligned}
P_s
&= \frac{1}{T_0}\int_{0}^{T_0}
   A_{\max}^2 \sin^2(2\pi f_0 t_{\mathrm{c}})\,\mathrm{d}t_{\mathrm{c}} \\
&= \frac{A_{\max}^2}{2 T_0}\int_{0}^{T_0}
   \bigl(1 - \cos(4\pi f_0 t_{\mathrm{c}})\bigr)\,\mathrm{d}t_{\mathrm{c}}
 = \frac{A_{\max}^2}{2}
\end{aligned}
$$

两周期余弦积分为零，剩下常数 $1$ 的均值 $1/2$。

</details>

![图168 [教学 SVG] 声波均匀量化台阶、±Δ/2 锯齿误差与过载削波对比](../figures/svg/svg_ch00_quant_clipping.svg)

*图 168 导读：看什么——从左到右依次观察 3-bit 阶梯逼近、正常区间内的有界锯齿误差以及超幅后的硬削波削顶；轴是什么——三栏横轴均为时间采样序列，纵轴分别为声压幅值、量化误差 $e[n]$ 与相对 $\pm A_{\max}$ 的过载幅值；证明哪句结论——正常未削波时误差严格受限于 $[-\Delta/2, +\Delta/2]$（方差 $\Delta^2/12$），而一旦瞬时峰值撞破 $\pm A_{\max}$，波形顶部被硬砍平并激发出刺耳高次奇次谐波，因此真实语音必须预留净空。*

真实人声并不是平稳正弦波。衡量一段声音的平均响度，用均方根振幅 $A_{\mathrm{rms}} = \sqrt{\frac{1}{N}\sum_{n} x[n]^2}$（各点电压平方求平均再开根号）；最高峰与平均响度之比称为**波峰因数** $\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}(A_{\mathrm{peak}} / A_{\mathrm{rms}})$。满幅正弦波的有效值恰为 $A_{\mathrm{peak}} / \sqrt{2}$，波峰因数仅 $20\log_{10}\sqrt{2} \approx 3.01\ \mathrm{dB}$；而自然语音平时电平低、爆破音才冲尖峰，波峰因数达 $12\text{–}18\ \mathrm{dB}$。

为防尖峰削波而调低录音电平，相当于少用 $(\mathrm{CF}_{\mathrm{dB}} - 3.01)\ \mathrm{dB}$ 有效动态。`16-bit` PCM 录真实语音的有效信噪比随之下降：$\mathrm{CF} = 12\ \mathrm{dB}$ 时约 $98.09 + (3.01 - 12.0) = 89.10\ \mathrm{dB}$（$14.51\ \mathrm{bit}$）；$15\ \mathrm{dB}$ 时约 $86.10\ \mathrm{dB}$（$14.01\ \mathrm{bit}$）；$18\ \mathrm{dB}$ 时约 $83.10\ \mathrm{dB}$（$13.51\ \mathrm{bit}$）。

专业棚录采用 `24-bit` 并将常规峰值留在 `-18 dBFS`（低于满刻度 $18\ \mathrm{dB}$ 的净空），既防大笑削波，又保留超 `18 bit` 纯净动态；降至 `16-bit` 时常加微小随机抖动（`TPDF dither`，故意掺入一丝人耳几乎听不见的极微弱随机底噪，把规律性阶梯截断失真打散成平稳沙声）。前节抗混叠滤网把无用高频能量压低到亿分之一以下，按分贝记正是压低 80 dB 至 100 dB。

| 音频格式 / 编解码器 | 采样率 $f_s$ | 声道与位深 / 帧率 | 比特率（`kbps`） | 每小时体积（`MiB/hr`） | 典型用途 |
|---|---|---|---|---|---|
| 电话窄带 PCM | $8\ \mathrm{kHz}$ | 单声道，`8-bit` | $64.0$ | $27.47$ | 早期窄带通话对照 |
| ASR 标准 PCM | $16\ \mathrm{kHz}$ | 单声道，`16-bit` | $256.0$ | $109.86$ | Whisper 等识别前端 |
| 对话与 TTS PCM | $24\ \mathrm{kHz}$ | 单声道，`16-bit` | $384.0$ | $164.79$ | 高保真波形与声码器目标 |
| CD 立体声 / 棚录 PCM | $44.1 / 48\ \mathrm{kHz}$ | 双声道 `16-bit` / 单声道 `24-bit` | $1411.2 / 1152.0$ | $605.62 / 494.38$ | 音乐母带 / 大动态采集 |
| Mimi（8 层 RVQ） | $24\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz} \times 8 \times 11\ \mathrm{bit}$ | $1.1$ | $\approx 0.47$ | 全双工离散声学 Token |
| GLM-4-Voice（单码） | $16\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz} \times 1 \times 14\ \mathrm{bit}$ | $0.175$ | $\approx 0.08$ | 超低比特率语义语音大模型 |

分贝把跨越十几个数量级的乘除比值变成加减法。因为功率与振幅平方成正比（$P \propto A^2$），利用高中对数性质 $\log_{10}(A^2) = 2\log_{10} A$，功率比乘 `10` 而振幅比乘 `20`：

$$
\begin{aligned}
\mathrm{SNR}_{\mathrm{dB}}
&= 10\log_{10}\!\left(\frac{P_{\mathrm{signal}}}{P_{\mathrm{noise}}}\right)
 = 10\log_{10}\!\left(\frac{A_{\mathrm{rms,sig}}^2}{A_{\mathrm{rms,noise}}^2}\right) \\
&= 20\log_{10}\!\left(\frac{A_{\mathrm{rms,sig}}}{A_{\mathrm{rms,noise}}}\right)
\end{aligned}
\tag{0-3}
$$

> **符号速译**：$P_{\mathrm{signal}}, P_{\mathrm{noise}}$ 为信号与噪声平均功率（输入，$>0$）；$A_{\mathrm{rms,sig}}, A_{\mathrm{rms,noise}}$ 为对应均方根振幅（输入，$>0$）；$\mathrm{SNR}_{\mathrm{dB}}$ 为分贝信噪比（输出）。量级锚点：功率翻 $4\times$ 为 $+6.02\ \mathrm{dB}$，振幅翻 $4\times$ 为 $+12.04\ \mathrm{dB}$。

> **30 秒代入验算**：不要把不同音频的分贝值直接做算术平均——对数刻度越往高处越挤，把大数字压缩得很扁，先取对数再平均会系统性拉低真实结果。设片段 A 为 $0\ \mathrm{dB}$（线性功率比 $10^0 = 1$），片段 B 为 $20\ \mathrm{dB}$（线性功率比 $10^2 = 100$）。直接平均 dB 得 $(0 + 20) / 2 = 10.00\ \mathrm{dB}$；先回线性域求平均得 $(1 + 100) / 2 = 50.50$，再取对数 $10\log_{10}(50.50) \approx 17.03\ \mathrm{dB}$，两者相差整整 **$7.03\ \mathrm{dB}$**。

> **听觉对照**：佩戴耳机依次对比两组确定性 WAV，边听边对照式 `(0-1)` 与式 `(0-2)`：① **受控线性扫频混叠组（回锚式 0-1）**：2.0 s 内音高从 `400 Hz` 匀速升到 `3,600 Hz`（共享导出增益 `0.50`）。纯净基准 [ch00_alias_clean_16k.wav](../codes/chapters/ch00/audio/ch00_alias_clean_16k.wav)（$16\ \mathrm{kHz}$）全程一路平稳升调；欠采样反例 [ch00_alias_folded_4k.wav](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav)（$4\ \mathrm{kHz}$ 抽取，折叠线为 `2,000 Hz`）在 **第 1.00 秒** 撞上 `2,000 Hz` 拐点后立刻掉头降调，越往后听起来越低沉。② **真实中文女声量化组（回锚式 0-2）**：2.0 s 真实女声 `zh_female_clean.wav`（LibriVox PD，波峰因数 $\mathrm{CF} = 16.08\ \mathrm{dB}$，共享导出增益 `0.65`），对比 `16-bit` [ch00_pcm_16bit.wav](../codes/chapters/ch00/audio/ch00_pcm_16bit.wav)（满幅正弦理论上限 $98.09\ \mathrm{dB}$，实测 SQNR **$85.04\ \mathrm{dB}$**）与 `4-bit` [ch00_pcm_4bit_quant.wav](../codes/chapters/ch00/audio/ch00_pcm_4bit_quant.wav)（理论上限 $25.84\ \mathrm{dB}$，实测仅 **$13.70\ \mathrm{dB}$**，字尾带明显颗粒沙沙声）。

> **失效边界**：对于 `1-bit`/`2-bit` 极低位深、持续静音或过载削波信号，Bennett 四假设全部失效，不能套用式 `(0-2)`；在评测脚本中直接对多句 dB 做算术平均会系统性低估高能量线性比值的真实均值。

<a name="sec-0-1-3"></a>

### 0.1.3 向量点积、余弦相似度与半精度数值稳定 Softmax

声音切帧送入神经网络后，每帧特征和每个 token 都变成高维向量 $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$。衡量两个向量“有多像”有两把尺子：**点积**同时感受夹角与长度，**余弦相似度**先除以模长把向量投到单位球面上，只比方向夹角。全书的线性变换（如梅尔投影、注意力投影）本质上都是多个目标方向与输入向量并行做点积。

$$
\begin{aligned}
\langle \mathbf{u}, \mathbf{v} \rangle
&= \sum_{i=1}^{d} u_i v_i
 = \lVert \mathbf{u} \rVert_2 \lVert \mathbf{v} \rVert_2 \cos\theta, \\
\operatorname{sim}(\mathbf{u}, \mathbf{v})
&= \frac{\langle \mathbf{u}, \mathbf{v} \rangle}
   {\lVert \mathbf{u} \rVert_2 \lVert \mathbf{v} \rVert_2}
\end{aligned}
\tag{0-4}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $\mathbf{u}, \mathbf{v}$ | 输入 | 待比较的两个特征向量（如声纹、词嵌入） | 列向量 $\mathbb{R}^d$，分量为 $u_i, v_i \in \mathbb{R}$ |
| $d$ | 调控 | 向量特征维度 | 正整数（语音隐状态常取 $256\text{–}4096$） |
| $\lVert \mathbf{u} \rVert_2, \lVert \mathbf{v} \rVert_2$ | 状态 | 向量的欧氏模长（$\sqrt{\sum u_i^2}$） | 非负实标量，要求均大于 $0$ |
| $\theta$ | 状态 | 两向量在 $d$ 维空间中的方向夹角 | 弧度 $\theta \in [0, \pi]$ |
| $\langle \mathbf{u}, \mathbf{v} \rangle, \operatorname{sim}(\mathbf{u}, \mathbf{v})$ | 输出·目标 | 原始点积与归一化余弦相似度 | 点积 $\in \mathbb{R}$；余弦相似度 $\in [-1, 1]$ |

> **30 秒代入验算**：取基准 $\mathbf{u} = [3, 4]^\top$（模长 $\sqrt{3^2+4^2}=5$），分别对比放大 2 倍的同向向量 $\mathbf{v}_1 = [6, 8]^\top$（模长 $10$）与同长偏转向量 $\mathbf{v}_2 = [4, 3]^\top$（模长 $5$）：点积分别为 $3\times 6 + 4\times 8 = 50$ 与 $3\times 4 + 4\times 3 = 24$，而余弦相似度分别为 $50/(5\times 10) = 1.0000$ 与 $24/(5\times 5) = 0.9600$。这就是为何音色相似度指标 `SIM-o` 必须除以模长防音量干扰，而分类头点积会因隐状态模长膨胀改变 `Logit`（模型给各候选项打出的未归一化原始分数）的分布锐度。

模型最后一层输出的原始打分向量（`Logit`）$\mathbf{z} \in \mathbb{R}^V$ 可正可负，需转为全正且和为 `1` 的概率。不直接算 $z_i / \sum_j z_j$，是因为负分会出负概率或零分母，且整体加常数会改变比值；套上指数 $e^{z_i}$ 可一次做到全正、拉开差距与平移不变。

显卡半精度动态范围有限：`float16` 最大正数仅 $65{,}504$（对应指数安全上限 $\ln 65{,}504 \approx 11.09$），只要 $z_i = 12$，算 $\exp(12) \approx 162{,}755$ 就会立刻上溢成 `Inf` 并炸出 `NaN`（`bfloat16`/`float32` 阈值约 $88.72$）。分子分母同乘 $e^{-m / T_{\mathrm{temp}}}$（$m = \max_j z_j$），即可把最大指数压到 $e^0 = 1$：

$$
p_i
= \frac{e^{z_i / T_{\mathrm{temp}}}}{\sum_{j=1}^{V} e^{z_j / T_{\mathrm{temp}}}}
= \frac{e^{z_i / T_{\mathrm{temp}}} \cdot e^{-m / T_{\mathrm{temp}}}}
       {\sum_{j=1}^{V} e^{z_j / T_{\mathrm{temp}}} \cdot e^{-m / T_{\mathrm{temp}}}}
= \frac{e^{(z_i - m) / T_{\mathrm{temp}}}}
       {\sum_{j=1}^{V} e^{(z_j - m) / T_{\mathrm{temp}}}}
\tag{0-5}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $\mathbf{z}, z_i$ | 输入 | 模型输出的未归一化原始打分向量及第 $i$ 项 | $\mathbf{z} \in \mathbb{R}^V$，$z_i \in \mathbb{R}$ |
| $V$ | 调控 | 候选词表或码本总大小 | 正整数（多模态合并词表可达 $152{,}000$） |
| $m$ | 状态 | 本次打分向量的最大分量，用于平移防溢出 | 实标量，使所有 $z_j - m \le 0$ |
| $T_{\mathrm{temp}}$ | 调控 | 采样温度系数，控制概率分布尖锐程度 | 实标量，$T_{\mathrm{temp}} > 0$（低温尖锐、高温平缓） |
| $Z$ | 状态 | 平移后的归一化分母（配分函数），$Z = \sum_{j=1}^{V} e^{(z_j - m)/T_{\mathrm{temp}}}$ | 正实标量，须升维至 `float32` 归约防上溢 |
| $p_i$ | 输出·目标 | 第 $i$ 类的归一化预测概率 | $p_i \in (0, 1]$ 且 $\sum_{i=1}^V p_i = 1$ |

训练算交叉熵需取 $\ln p_i$。先算 $p_i$ 再取 $\ln$ 会在下溢成 `0` 时触发 $\ln(0)=-\infty$；工程上在 $T_{\mathrm{temp}}=1$ 时改用对数求和指数 $\operatorname{LSE}(\mathbf{z}) = \ln\!\bigl(\sum_{j=1}^V e^{z_j}\bigr)$ 直接算出对数概率，两步拆分如下——先把最大项 $e^m$ 提到求和外，再用对数乘法变加法拆成两项：

$$
\operatorname{LSE}(\mathbf{z}) = \ln\!\left(e^m \sum_{j=1}^{V} e^{z_j - m}\right) = m + \ln\!\left(\sum_{j=1}^{V} e^{z_j - m}\right),
\qquad
\ln p_i = z_i - \operatorname{LSE}(\mathbf{z})
$$

式中 $m = \max_j z_j$ 为最大分量；把 $e^m$ 提到对数外后求和内每项均 $\le 1$，兼防上溢与下溢。

> **30 秒代入验算**：对比 $\mathbf{z} = [2.0, 1.0, 0.0]^\top$ 与加 98 后的 $\mathbf{z}' = [100.0, 99.0, 98.0]^\top$。直接算 $\exp(100)$ 会立即上溢；减最大值 $m$ 后均变为 $[0, -1, -2]^\top$。在 $T_{\mathrm{temp}}=1.0$ 下，$Z = 1 + e^{-1} + e^{-2} = 1.503215$，得 $\mathbf{p} = [0.665241, 0.244728, 0.090031]^\top$。不同温度 $T_{\mathrm{temp}}$ 对照如下（不确定度度量见下节）：

| 温度 $T_{\mathrm{temp}}$ | 缩放后平移打分 $(z - m)/T_{\mathrm{temp}}$ | 输出概率 $\mathbf{p}$ | 分布形态 |
|---|---|---|---|
| $0.25$（低温） | $[0,\ -4,\ -8]^\top$ | $[0.9817,\ 0.0180,\ 0.0003]^\top$ | 极度尖锐，几乎只选第一名 |
| $1.0$（常温） | $[0,\ -1,\ -2]^\top$ | $[0.6652,\ 0.2447,\ 0.0900]^\top$ | 保持原始相对差距 |
| $4.0$（高温） | $[0,\ -0.25,\ -0.50]^\top$ | $[0.4192,\ 0.3265,\ 0.2543]^\top$ | 明显摊平，趋近均匀三分 $[0.333, 0.333, 0.333]^\top$ |

> **失效边界**：即使完成了减最大值平移，若在 $V \approx 152{,}000$ 的多模态超大词表上用 `float16` 累加分母 $\sum_j e^{z_j - m}$，初始化阶段各项接近 $1.0$，累加到第 $65{,}505$ 项仍会突破 $65{,}504$ 溢出为 `Inf`。因此 Softmax 分母归约、$\operatorname{LSE}$ 与交叉熵损失必须升维到 `float32` 计算；另外在极小温度 $T_{\mathrm{temp}} \to 0^+$ 时须**先减最大值 $m$ 再除以 $T_{\mathrm{temp}}$**，防止先除触发 `Inf - Inf = NaN`。

<a name="sec-0-1-4"></a>

### 0.1.4 惊讶度、信息熵、交叉熵、吉布斯不等式与非对称 KL

把一个事件发生的“意外程度”记作惊讶度 $I(x) = -\ln p(x)$（以自然对数计，单位称 `nats`；换用 $\log_2$ 单位为 `bits`，$1\ \mathrm{nat} \approx 1.4427\ \mathrm{bits}$）：沙漠晴天（$p=0.99$）几乎不意外（$0.0145\ \mathrm{bits}$），沙漠暴雪（$p=0.01$）含金量极高（$6.6439\ \mathrm{bits}$）。先看两个基础平均量：按真实概率 $\mathbf{p}$ 对自身惊讶度求平均是**信息熵** $H(\mathbf{p})$；改用模型预测 $\mathbf{q}$ 的惊讶度按真实 $\mathbf{p}$ 求平均则是**交叉熵** $H(\mathbf{p}, \mathbf{q})$：

$$
H(\mathbf{p}) = -\sum_{i} p_i \ln p_i, \qquad
H(\mathbf{p}, \mathbf{q}) = -\sum_{i} p_i \ln q_i
$$

其中 $p_i$ 是第 $i$ 类的真实概率，$q_i$ 是模型的预测概率；以前一节 $T_{\mathrm{temp}}=1.0$ 算出的 $[0.6652, 0.2447, 0.0900]^\top$ 为例，其信息熵为 $0.8324\ \mathrm{nats}$，低温 $T_{\mathrm{temp}}=0.25$ 压低至 $0.0930\ \mathrm{nats}$，高温 $T_{\mathrm{temp}}=4.0$ 升至 $1.0781\ \mathrm{nats}$（逼近 3 类均匀最大熵 $\ln 3 \approx 1.0986\ \mathrm{nats}$）。

交叉熵高出真实信息熵的那部分“猜错弯路代价”，就是衡量两个分布差距的**KL 散度**（双竖线 `||` 有方向性，口诀是：**$D_{\mathrm{KL}}(\mathbf{A}\parallel\mathbf{B})$ 中谁站在左边，就按谁的概率权重给每一项算账**）：

$$
D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})
= \sum_{i} p_i \ln\frac{p_i}{q_i}
= H(\mathbf{p}, \mathbf{q}) - H(\mathbf{p})
\tag{0-6}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $\mathbf{p}, p_i$ | 输入 | 真实数据（目标）的概率分布及第 $i$ 类概率 | 一组非负且和为 1 的概率数，$p_i \ge 0$，$\sum_i p_i = 1$ |
| $\mathbf{q}, q_i$ | 状态 | 模型给出的预测概率分布及第 $i$ 类概率 | 一组非负且和为 1 的概率数，$q_i \ge 0$，$\sum_i q_i = 1$ |
| $H(\mathbf{p})$ | 状态 | 真实分布自身固有不确定度（训练中为常数） | 非负实标量，单位 `nats`，$H(\mathbf{p}) \in [0, \ln V]$ |
| $H(\mathbf{p}, \mathbf{q})$ | 输出·目标 | 用模型 $\mathbf{q}$ 编码真实分布 $\mathbf{p}$ 的平均代价（交叉熵损失） | 非负实标量，单位 `nats`，恒有 $H(\mathbf{p}, \mathbf{q}) \ge H(\mathbf{p})$ |
| $D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})$ | 输出·目标 | 按左边 $\mathbf{p}$ 的权重度量 $\mathbf{q}$ 偏离 $\mathbf{p}$ 的相对熵（约定 $0\ln 0 = 0$） | 非负实标量，单位 `nats`，非对称 $\mathrm{KL}(\mathbf{p}\parallel\mathbf{q}) \neq \mathrm{KL}(\mathbf{q}\parallel\mathbf{p})$ |

把前向 KL 中的 $\mathbf{p}, \mathbf{q}$ 角色对调，就得到**反向 KL** $D_{\mathrm{KL}}(\mathbf{q} \parallel \mathbf{p}) = \sum_i q_i \ln(q_i / p_i)$：因为左边站着模型 $\mathbf{q}$，求和权重改成了 $q_i$。只要真实分布低谷处 $p_i \approx 0$ 而模型放了非零概率 $q_i > 0$，比值 $q_i / p_i$ 就会急剧膨胀并重罚该项；相反，在另一座真峰上令 $q_i \approx 0$ 几乎不受罚，于是模型干脆“避谷锁单峰”，放弃一侧而只锁住清晰的一座峰。这也决定了监督微调（SFT，最小化前向 KL）倾向铺开覆盖所有合法发音，而强化学习（RL，引入反向 KL 约束）倾向锁死单个清晰韵律。

> **30 秒代入验算（含锚点手算 0-1）**：
>
> - **① 锚点手算 0-1（交叉熵与困惑度 PPL）**：监督训练的真值常用 **one-hot 向量**表示（唯一正确类填 `1`，其余填 `0`）。用 $\mathbf{z} = [2.0, 1.0, 0.0]^\top$ 与 $\mathbf{p} = [1, 0, 0]^\top$，由上节 $Z = 1.503215$ 得 $q_0 = 0.665241$，交叉熵 $\mathrm{CE} = -\ln q_0 = 0.407606\ \mathrm{nats}$（$0.588051\ \mathrm{bits}$），困惑度 $\mathrm{PPL} = e^{\mathrm{CE}} = 1.503215$（等效在 1.50 面均匀骰子里盲猜）。
> - **② 双峰正反 KL 反转**：取真实双峰 $\mathbf{p} = [0.49, 0.02, 0.49]^\top$（$H(\mathbf{p}) = 0.7773\ \mathrm{nats}$，类别 2 为低谷），对比宽分布 $\mathbf{q}_{\mathrm{broad}} = [0.34, 0.32, 0.34]^\top$ 与单峰 $\mathbf{q}_{\mathrm{mode}} = [0.96, 0.02, 0.02]^\top$：

| 类别 | 真实 $p_i$ | 宽分布 $q_{\mathrm{broad}}$ | 单峰 $q_{\mathrm{mode}}$ | 前向 $p_i\ln(p_i/q_i)$（宽 / 单） | 反向 $q_i\ln(q_i/p_i)$（宽 / 单） |
|---|---|---|---|---|---|
| 1（左峰） | $0.49$ | $0.34$ | $0.96$ | $+0.1791$ / $-0.3295$ | $-0.1243$ / $+0.6456$ |
| 2（低谷） | $0.02$ | $0.32$ | $0.02$ | $-0.0555$ / $0.0000$ | **$+0.8872$** / $0.0000$ |
| 3（右峰） | $0.49$ | $0.34$ | $0.02$ | $+0.1791$ / **$+1.5673$** | $-0.1243$ / $-0.0640$ |
| **合计（`nats`）** | $1.00$ | $1.00$ | $1.00$ | **0.3027**（宽胜）/ 1.2378 | 0.6387 / **0.5817**（单胜） |

加粗两项道破反转：前向 KL 按 $p_i$ 算账，漏右峰罚 **$+1.5673$**，宽分布 $0.3027$ 胜 $1.2378$；反向 KL 按 $q_i$ 算账，跨低谷罚 **$+0.8872$**，单峰 $0.5817$ 反超 $0.6387$。

<details data-pdf-mode="open-compact">
<summary>推导证明：利用对数切线不等式 ln u ≤ u - 1 证明吉布斯不等式</summary>

对 $u > 0$，函数 $\ln u$ 在 $u = 1$ 处值为 $0$、导数为 $1$，切线为 $y = u - 1$。令 $g(u) = (u - 1) - \ln u$，导数 $g'(u) = 1 - 1/u$ 在 $(0,1)$ 严格负、在 $(1,+\infty)$ 严格正，故 $u = 1$ 是唯一全局最小点且 $g(1)=0$，即 $\ln u \le u - 1$（等号当且仅当 $u = 1$）。记正支撑集 $S = \{i : p_i > 0\}$；若存在 $i\in S$ 使 $q_i = 0$ 则散度为 $+\infty$ 平凡成立；若处处 $q_i > 0$，令 $u_i = q_i / p_i$ 代入：

$$
-D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})
= \sum_{i \in S} p_i \ln\!\left(\frac{q_i}{p_i}\right)
\le \sum_{i \in S} p_i \left(\frac{q_i}{p_i} - 1\right)
= \sum_{i \in S} q_i - 1 \le 0
$$

两侧同乘 $-1$ 并翻转不等号，便得到 $D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) \ge 0$，等号成立当且仅当 $\mathbf{p} = \mathbf{q}$。

</details>

![图169 [教学 SVG] 从余弦打分到稳定 Softmax 与非对称 KL 散度一图通](../figures/svg/svg_ch00_softmax_kl.svg)

*图 169 导读：看什么——左栏单位圆夹角余弦、中栏低温/高温柱状分布对比、右栏双峰真实分布下前向与反向 KL 的不同拟合曲线；轴是什么——左栏为归一化二维特征坐标，中栏横轴为候选类别、纵轴为概率，右栏横轴为连续韵律/声学特征、纵轴为概率密度；证明哪句结论——将式 `(0-4)`、`(0-5)`、`(0-6)` 串成完整概率链条，并直观解释为什么纯 SFT（前向 KL）会跨过双峰低谷吐出模糊平均音，而引入反向 KL 约束的 RL 能锁定清晰单峰。*

> **失效边界**：代码中直接手写 `p * log(p / q)` 会在某个 $q_i$ 下溢为 `0` 时触发 `NaN` 污染整步梯度，应当改用基于 `log_softmax` 的对数域差值 `p * (log_p - log_q)` 或 `F.kl_div`；同时若在多峰语音生成任务上只用单模前向 KL 拟合，模型会被迫在合法韵律之间的低谷分配高概率，造成语音发闷或含糊。

> **关卡 1A 通关分流闸门（新手可在此先跳读第 1 章）**：恭喜你已经拿齐了关卡 1A 的全部实数尺子（采样、分贝、点积、稳定 Softmax 与熵/KL）。如果是第一次系统阅读全书，**现在可以直接跳去读[第 1 章（问题定义与六大范式）](01_problem-definition.md)**建立全书宏观地图，等准备攻克[第 2 章（听觉前端与编码器）](02_acoustic-frontends-ssl.md)时，再回到下方通关关卡 1B；当然，也可以现在一鼓作气顺读下去。

---

<a name="sec-0-2"></a>

## 0.2 关卡 1B：时频分析、因果卷积感受野、注意力与 1D 旋转位置编码

大模型无法直接吞下每秒 $16{,}000\text{–}24{,}000$ 个原始波形采样点：序列过长会撞上自注意力的二次方复杂度墙，单个采样点的瞬时电压又几乎不含独立语义。关卡 1B 依次建立五根支柱：**短时傅里叶与窗函数重建 → 梅尔矩阵投影 → 1D 因果卷积下采样与感受野 → 因果注意力与 GQA 显存账本 → 1D RoPE 相对位置旋转**。

<a name="sec-0-2-1"></a>

### 0.2.1 复数相量、4 点 DFT 手算、时频不确定性与 Hann NOLA / COLA 重建

如果只拿一根余弦尺去测一段纯正弦波的能量，两者在一个整周期内正负抵消，内积会直接归零——波形只要平移四分之一周期，单尺就会“彻底瞎掉”。把复数 $a + b\mathrm{j}$ 想象成二维平面上的一支小箭头：实部 $a$ 是横轴坐标（由余弦尺量出），虚部 $b$ 是竖轴坐标（由负正弦尺量出）。离散傅里叶变换（DFT）借欧拉公式 $e^{-\mathrm{j}\theta} = \cos\theta - \mathrm{j}\sin\theta$ 同时派出这支正交的双尺箭头：无论波形沿时间平移多少，箭头长度（幅度）恒定不变，而箭头指向的夹角（相位）忠实记录了平移量。

先看最小规模的 **4 点单帧 DFT**：对于长度为 $N_{\mathrm{fft}}=4$ 的一小段波形，基础旋转因子为 $W_4 = e^{-\mathrm{j}\pi/2} = -\mathrm{j}$（连续相乘依次循环 $1, -\mathrm{j}, -1, \mathrm{j}$），第 $k$ 个频点就是把波形与第 $k$ 根复数尺子做点积（见下表）。整段语音的音高和音色每秒都在变化，因此我们再把单帧 DFT 套上一只长度为 $N_{\mathrm{win}}$ 的平滑窗口 $w[m]$，每次向右滑动步长 $H$ 点，就得到**短时傅里叶变换（STFT）**。工程里常把 `400` 点（`25 ms`）语音窗口右侧补 `112` 个零凑到 $N_{\mathrm{fft}} = 512$，因为 `512` 是 2 的整数次幂（$2^9$），能让快速傅里叶变换（FFT）算得飞快，同时顺便加密频率网格。全书统一与 `torch.stft`、`librosa`、第 2 章及附录 A 对齐为 `(F, L)` 轴序，写作 $X[k, \ell]$：

$$
\begin{aligned}
X[k, \ell]
&= \sum_{m=0}^{N_{\mathrm{win}}-1}
   x[\ell H + m] \, w[m] \,
   e^{-\mathrm{j}\frac{2\pi}{N_{\mathrm{fft}}} k m}, \\
k &= 0, \dots, N_{\mathrm{fft}}-1
\end{aligned}
\tag{0-7}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $x[n]$ | 输入 | 原始离散时域波形序列 | 一维实序列，$n \in \mathbb{Z}_{\ge 0}$ |
| $w[m]$ | 调控 | 长度为 $N_{\mathrm{win}}$ 的分析窗函数（常用周期 Hann 窗） | 实序列，$0 \le m < N_{\mathrm{win}}$，两端平滑归零 |
| $m$ | 状态 | 当前分析窗内的局部采样点求和索引 | 非负整数，$m \in \{0, 1, \dots, N_{\mathrm{win}} - 1\}$ |
| $H, N_{\mathrm{win}}, N_{\mathrm{fft}}$ | 调控 | 帧移（步长）、真实窗长与 FFT 网格点数 | 正整数，$N_{\mathrm{fft}} \ge N_{\mathrm{win}}$；单边频点数 $F = N_{\mathrm{fft}}/2 + 1$（`+1` 因同时含 $0\ \mathrm{Hz}$ 直流与 $f_s/2$ 两端点） |
| $k, \ell$ | 状态 | 频率格子索引 $k$ 与 STFT 时间帧索引 $\ell$ | 非负整数，对应物理频率 $k f_s / N_{\mathrm{fft}}$ 与帧率 $f_s / H$ |
| $L$ | 输出·目标 | 整段波形经分帧后的 STFT 总时间帧数 | 正整数，按 `torch.stft(..., center=False)` 以 $N_{\mathrm{fft}}$ 为槽长切分时不补零帧数 $L = \lfloor (N - N_{\mathrm{fft}}) / H \rfloor + 1$（$N$ 为总采样点数） |
| $\mathrm{j}$ | 状态 | 虚数单位 $\sqrt{-1}$，正体书写不与下标混用 | 常数，$\mathrm{j}^2 = -1$ |
| $X[k, \ell]$ | 输出·目标 | 第 $\ell$ 帧、第 $k$ 频点的复数谱（含幅度与相位） | 复矩阵 $\mathbb{C}^{F \times L}$；实信号满足 $X[N_{\mathrm{fft}}-k,\ell]=X^*[k,\ell]$（上标 `*` 表示共轭即虚部取反） |

> **30 秒代入验算**：
>
> - **① 4 点单帧 DFT 尺子逐行点积**（矩形窗 $w[m]\equiv 1$，对比仅差 $1/4$ 周期的余弦相 $x = [1, 0, -1, 0]^\top$ 与正弦相 $x_{\mathrm{shift}} = [0, 1, 0, -1]^\top$）：

| 频点 $k$ | 4 点 DFT 复数尺子 $W_4^{km}$ | 与 $x=[1,0,-1,0]^\top$ 点积 $X[k]$ | 与 $x_{\mathrm{shift}}=[0,1,0,-1]^\top$ 点积 $X_{\mathrm{shift}}[k]$ |
|---|---|---|---|
| $k = 0$ | $[1,\ 1,\ 1,\ 1]$ | $1 + 0 - 1 + 0 = 0$ | $0 + 1 + 0 - 1 = 0$ |
| $k = 1$ | $[1,\ -\mathrm{j},\ -1,\ \mathrm{j}]$ | $1 + 0 + 1 + 0 = \mathbf{2}$ | $0 - \mathrm{j} + 0 - \mathrm{j} = \mathbf{-2\mathrm{j}}$ |
| $k = 2$ | $[1,\ -1,\ 1,\ -1]$ | $1 + 0 - 1 + 0 = 0$ | $0 - 1 + 0 + 1 = 0$ |
| $k = 3$ | $[1,\ \mathrm{j},\ -1,\ -\mathrm{j}]$ | $1 + 0 + 1 + 0 = 2$ | $0 + \mathrm{j} + 0 + \mathrm{j} = +2\mathrm{j}$ |

从表里一眼验证三条规律：主峰幅度 $\lvert X[1] \rvert = \lvert X_{\mathrm{shift}}[1] \rvert = 2$（平移不改幅度）；相角从 $0$ 精确转到 $-\pi/2$（相位编码时移）；且 $X[3] = X^*[1]$（对称冗余，故实信号只需存单边 $F = N_{\mathrm{fft}}/2 + 1$ 个频点，如 $N_{\mathrm{fft}}=512$ 存 $257$ 点）。

> - **② 10 秒语音帧数手算**：对长度 $N$ 点的音频，按 `torch.stft(..., center=False)` 以 $N_{\mathrm{fft}}$ 为槽长切分，不补零帧数为 $L = \lfloor(N - N_{\mathrm{fft}})/H\rfloor + 1$。取 `10 s`、`16 kHz` 语音（$N=160{,}000$）、$N_{\mathrm{win}}=400, N_{\mathrm{fft}}=512, H=160$：
>   - `center=False`（首尾不补零）：$L = \lfloor(160000 - 512)/160\rfloor + 1 = \mathbf{997}$ 帧，输出形状 `[257, 997]`；
>   - `center=True`（首尾各补 $N_{\mathrm{fft}}/2 = 256$ 点，总长 $160{,}512$）：$L = \lfloor(160512 - 512)/160\rfloor + 1 = \mathbf{1001}$ 帧，输出形状 `[257, 1001]`。

窗长 $N_{\mathrm{win}}$ 受 **Gabor 时频不确定性原理** $\Delta t \cdot \Delta f \ge 1 / (4\pi)$ 刚性制约（其中 $\Delta t, \Delta f$ 分别为窗函数能量分布在时间轴与频率轴上的标准差）：把窗口缩到 $5\ \mathrm{ms}$（$N_{\mathrm{win}}=80, H=40$，帧率 $400\ \mathrm{Hz}$）能定住 `/p/, /t/, /k/` 爆破瞬态，但频率主瓣宽达 $200\ \mathrm{Hz}$ 分不开男声基频谐波；拉长到 $64\ \mathrm{ms}$（$N_{\mathrm{win}}=1024, H=256$，帧率 $62.5\ \mathrm{Hz}$）可把谐波分辨细到 $15.6\ \mathrm{Hz}$，却会把快速过渡音糊成一团；$25\ \mathrm{ms}$ 标准窗（$N_{\mathrm{win}}=400, H=160$，帧率 $100\ \mathrm{Hz}$，相邻可分辨频率的最小间隔即瑞利间距为 $40\ \mathrm{Hz}$）是 ASR 最经典的折中，而声码器训练常联合短、中、长三套窗口计算多分辨率 STFT 损失。

同时，直接用矩形窗硬切波形会在窗两端制造陡峭台阶，导致能量溅出到周围本来不存在的假频率上（称为**频谱泄漏**）。改用两端平滑归零的周期 Hann 窗后，最强假频率副峰（第一旁瓣）从 $-13.3\ \mathrm{dB}$ 压低到 $-31.5\ \mathrm{dB}$（单帧能量比 $\frac{1}{N_{\mathrm{win}}}\sum w^2 = 3/8 = 0.3750$；Hamming 旁瓣 $-42.7\ \mathrm{dB}$，Blackman $-58.1\ \mathrm{dB}$）。注意 $N_{\mathrm{fft}} > N_{\mathrm{win}}$ 的零填充只会加密频率网格，不会提高真实物理分辨率。

![图89 Gabor 时频不确定性原理：短窗、标准窗与长窗的三栏铺砌与多分辨率 STFT 动机](../figures/fig89_concept_stft_uncertainty.png)

*图 89 导读：看什么——三栏对比短窗（$5\ \mathrm{ms}$）、标准窗（$25\ \mathrm{ms}$）与长窗（$64\ \mathrm{ms}$）在时频平面铺出的矩形瓦片形状；轴是什么——横轴为时间分辨率、纵轴为频率分辨率，单格瓦片面积受不确定性下界锁定；证明哪句结论——单一窗长无法兼得瞬态定位与谐波分辨，这是语音识别偏向 $25\ \mathrm{ms}$ 而声码器必须用多分辨率 STFT 损失的物理根源。*

要把 STFT 逆变换回波形（`torch.istft` 或 Griffin-Lim），为什么不在逆变换后直接“除以分析窗 $w[m]$”，反而要在合成端**再乘一次窗函数**变成 $w^2[m]$ 再错位相加（加权叠加相加 **WOLA**）？原因有二：其一，Hann 窗两端恰为 `0`，直接相除会在端点除零爆炸；其二，神经模型修改频谱后相邻帧边缘往往衔接不上，合成时再乘一次窗相当于给每帧两端做淡入淡出，把接缝撕裂的咔嗒声抹平。滑窗重叠示意图如下（每帧宽 8 格，每 2 格代表 $N_{\mathrm{win}}/4$ 长度）：

```text
50% 重叠 (H = N_win/2，逐帧右移 4 格；内部列 2 帧交叠，W_2 有波纹):
  帧0  [========]
  帧1      [========]
  帧2          [========]
  帧3              [========]
75% 重叠 (H = N_win/4，逐帧右移 2 格；内部列 4 帧交叠，W_2 恒为 1.5):
  帧0  [========]
  帧1    [========]
  帧2      [========]
  帧3        [========]
```

决定能否无失真还原波形的核心指标，正是所有重叠帧的**平方窗累加包络** $W_2[n]$：

$$
W_2[n] = \sum_{\ell} w^2[n - \ell H]
\begin{cases}
> 0, & \mathrm{NOLA} \\
= C\ (C > 0), & \mathrm{COLA}
\end{cases}
\tag{0-8}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $w[\cdot]$ | 输入 | 周期分析/合成窗函数（两端等距采样） | 实序列，$w[m] = \frac{1}{2}(1 - \cos(2\pi m / N_{\mathrm{win}}))$ |
| $n, \ell, H$ | 状态 | 时域采样点索引 $n$、帧号 $\ell$ 与帧移 $H$ | 整数，重叠率为 $1 - H / N_{\mathrm{win}}$ |
| $W_2[n]$ | 输出·目标 | 覆盖采样点 $n$ 的所有重叠帧窗函数平方之和 | 非负实序列，满足 $>0$（NOLA）即可逐点相除还原 |
| $C$ | 输出·目标 | 与时间位置 $n$ 无关的平坦正值常数（COLA） | 正实标量，周期 Hann 75% 重叠恒等于 $1.5$ |

> **30 秒代入验算**：先用极简 **4 点周期 Hann 窗**亲手加一遍——窗值为 $w = [0,\ 0.5,\ 1.0,\ 0.5]$，逐项平方得 $w^2 = [0,\ 0.25,\ 1.0,\ 0.25]$。看两种错位叠法：

| 4 点平方窗叠法 | 样点 `n=4` | 样点 `n=5` | 样点 `n=6` | 样点 `n=7` | 结论（NOLA vs COLA） |
|---|---:|---:|---:|---:|---|
| **50% 重叠（每次右移 2 格）** | `1.0 + 0 = 1.0` | `0.25 + 0.25 = 0.5` | `0 + 1.0 = 1.0` | `0.25 + 0.25 = 0.5` | 在 `0.5～1.0` 起伏但处处 $>0$，满足 **NOLA** |
| **75% 重叠（每次右移 1 格）** | `0+0.25+1+0.25 = 1.5` | `0.25+1+0.25+0 = 1.5` | `1+0.25+0+0.25 = 1.5` | `0.25+0+0.25+1 = 1.5` | 列列精确恒等 **`1.5`**，满足严格 **COLA** |

一般地，对任意窗长周期 Hann 窗 $w^2[m] = \frac{3}{8} - \frac{1}{2}\cos\phi_m + \frac{1}{8}\cos(2\phi_m)$（$\phi_m = 2\pi m / N_{\mathrm{win}}$）：① 50% 重叠（$H = N_{\mathrm{win}}/2$）下，基频余弦相位差 $\pi$ 抵消，二倍频余弦同相翻倍得 $W_2^{(50\%)}[n] = 0.75 + 0.25\cos(4\pi n / N_{\mathrm{win}}) \in [0.5, 1.0]$，满足 **NOLA**（逐点除 $W_2[n]$ 无损还原）；② 75% 重叠（$H = N_{\mathrm{win}}/4$）下四相余弦和全部归零，恒得 $W_2^{(75\%)}[n] = 4 \times 3/8 = 1.5$，满足免除法的严格 **COLA**。

<details data-pdf-mode="open-compact">
<summary>推导证明：周期 Hann 窗 50% NOLA 与 75% 常数 COLA（W₂[n] = 1.5）三角恒等式证明</summary>

设周期 Hann 窗 $w_{\mathrm{Hann}}[m] = \frac{1}{2}(1 - \cos\phi_m)$，$\phi_m = \frac{2\pi m}{N_{\mathrm{win}}}$。利用 $\cos^2\phi = \frac{1 + \cos(2\phi)}{2}$ 展开平方窗：

$$
\begin{aligned}
w_{\mathrm{Hann}}^2[m]
&= \frac{1}{4}\!\left(1 - 2\cos\phi_m
   + \frac{1 + \cos(2\phi_m)}{2}\right) \\
&= \frac{3}{8} - \frac{1}{2}\cos\phi_m
   + \frac{1}{8}\cos(2\phi_m)
\end{aligned}
$$

- **50% 重叠（$H = N_{\mathrm{win}}/2$）**：两帧相位为 $\phi$ 与 $\phi + \pi$，相加得：

$$
\begin{aligned}
W_2^{(50\%)}[n]
&= \frac{3}{4} - \frac{1}{2}(\cos\phi - \cos\phi)
   + \frac{1}{8}(\cos 2\phi + \cos 2\phi) \\
&= \frac{3}{4} + \frac{1}{4}
   \cos\!\left(\frac{4\pi n}{N_{\mathrm{win}}}\right)
   \in [0.5, 1.0]
\end{aligned}
$$

- **75% 重叠（$H = N_{\mathrm{win}}/4$）**：四帧相位为 $\phi + r\pi/2\ (r=0,1,2,3)$，基频和与二倍频和满足 $\sum_{r=0}^3 \cos(\phi + r\pi/2) = 0$ 与 $\sum_{r=0}^3 \cos(2\phi + r\pi) = 0$，故 $W_2^{(75\%)}[n] = 4 \times \frac{3}{8} = 1.5$。同时可得单帧窗能量常数 $\sum_{m=0}^{N_{\mathrm{win}}-1} w_{\mathrm{Hann}}^2[m] = \frac{3}{8}N_{\mathrm{win}}$（如 $N_{\mathrm{win}}=256$ 时精确为 $96.0$）。

</details>

> **失效边界**：周期 Hann 窗必须开启 `periodic=True`（分母用 $N_{\mathrm{win}}$）；若误用对称窗 `sym=True`（分母 $N_{\mathrm{win}}-1$），$N_{\mathrm{win}}=256$、75% 重叠下 $W_2[n]$ 会漂移至 $[1.4939, 1.4944]$。若把帧移设为 $H = N_{\mathrm{win}}$（0% 重叠），由于 $w[0]=0$，每个帧接缝处 $W_2[\ell N_{\mathrm{win}}]=0$，接缝处的原始信号会被永久抹零。

<a name="sec-0-2-2"></a>

### 0.2.2 梅尔滤波器组矩阵投影、对数压缩与双重不可逆性

人类耳蜗对频率和响度的感知都是非线性的：低频 $100\ \mathrm{Hz} \to 200\ \mathrm{Hz}$ 听感跨度整整一个八度，而高频 $4000\ \mathrm{Hz} \to 4100\ \mathrm{Hz}$ 同差 $100\ \mathrm{Hz}$ 却几乎听不出差别；元音与清擦音的能量相差上万倍，直接送入网络会让强元音主导全部梯度。

**对数梅尔谱**先按心理声学曲线把物理频率换算到梅尔标度（常数 `700` 控制低频近线性向高频对数弯曲的拐点，常数 `2595` 标定刻度使 $1000\ \mathrm{Hz} \approx 1000\ \mathrm{Mel}$）。接着，一组“低频窄、高频宽”的三角带通滤波器组成固定投影矩阵 $\mathbf{W}_{\mathrm{mel}}$，把 $F$ 个线性功率频点（由复谱算 $\lvert X[k,\ell]\rvert^2 = \mathrm{Re}^2 + \mathrm{Im}^2$）压缩成 $B_{\mathrm{mel}}$ 个梅尔频带（40、80 或 128 维），再取自然对数把 `10,000` 倍动态范围压进约 `9.21` 个对数单位（整体音量放大 $a$ 倍只变成全局常数 $+2\ln a$）：

$$
\begin{aligned}
m_{\mathrm{mel}}(f)
&= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
\mathbf{M}_{\mathrm{mel}}[\ell]
&= \ln\!\left(\max\!\left(
   \mathbf{W}_{\mathrm{mel}}
   \lvert \mathbf{X}[\cdot, \ell] \rvert^2,\,
   \varepsilon\right)\right)
\end{aligned}
\tag{0-9}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $f$ | 输入 | 线性物理频率（单位 $\mathrm{Hz}$） | 非负实标量，$f \in [0, f_s / 2]$ |
| $m_{\mathrm{mel}}(f)$ | 状态 | 经 HTK 非线性压缩后的梅尔感知频率 | 非负实标量，单位 `Mel`（$1000\ \mathrm{Hz} \approx 999.99\ \mathrm{Mel}$） |
| $\lvert \mathbf{X}[\cdot, \ell] \rvert^2$ | 输入 | 第 $\ell$ 帧的单边线性功率谱列向量（已丢弃相位） | 非负列向量 $\mathbb{R}_{\ge 0}^{F}$，$F = N_{\mathrm{fft}}/2 + 1$ |
| $\mathbf{W}_{\mathrm{mel}}$ | 调控 | 固定三角梅尔滤波器组投影矩阵（零可学参数） | 非负矩阵 $\mathbb{R}_{\ge 0}^{B_{\mathrm{mel}} \times F}$，$B_{\mathrm{mel}} < F$（秩压缩） |
| $B_{\mathrm{mel}}$ | 调控 | 目标梅尔频带通道数 | 正整数，语音模型常用 $40, 80, 128$ |
| $L$ | 状态 | 谱图的时间总帧数（与 STFT 帧数一致，投影不改帧率） | 正整数，对应帧率 $f_s / H$ |
| $\varepsilon$ | 调控 | 静音段防 $\ln(0)$ 与梯度爆炸的截断下限 | 极小正实常数，工程常用 $10^{-5}$（对应约 $-100\ \mathrm{dB}$） |
| $\mathbf{M}_{\mathrm{mel}}[\ell]$ | 输出·目标 | 第 $\ell$ 帧的对数梅尔特征列向量 | 实列向量 $\mathbb{R}^{B_{\mathrm{mel}}}$，拼成 `(B_mel, L)` 谱图 |

> **30 秒代入验算**：先验 HTK 压缩强度：$100\to 200\ \mathrm{Hz}$ 从 $150.49$ 跳至 $283.23\ \mathrm{Mel}$（跨度 $132.74\ \mathrm{Mel}$），而 $4000\to 4100\ \mathrm{Hz}$ 仅从 $2146.06$ 移至 $2169.79\ \mathrm{Mel}$（跨度 $23.73\ \mathrm{Mel}$，相差超 $5.5\times$）。再手算 $2\times 5$ 矩阵投影：设 $f_s = 8\ \mathrm{kHz}, N_{\mathrm{fft}} = 8$（单边 5 个频点依次对应 $0, 1, 2, 3, 4\ \mathrm{kHz}$），复谱 $\mathbf{X} = [0, 2\mathrm{j}, 1+3\mathrm{j}, \sqrt{6}, -\sqrt{2}]^\top$，逐项算 $\mathrm{Re}^2+\mathrm{Im}^2$ 得功率谱 $\mathbf{p} = \lvert\mathbf{X}\rvert^2 = [0, 4, 10, 6, 2]^\top$，滤波矩阵取 $\mathbf{W}_{\mathrm{mel}} = \begin{bmatrix} 0 & 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 0.5 & 0 \end{bmatrix}$。把正常谱 $\mathbf{p}$ 与人为在 $4\ \mathrm{kHz}$ 塞入强啸叫的 $\mathbf{p}' = [0, 4, 7, 12, 99]^\top$ 并排投影：
>
> - **正常功率谱 $\mathbf{p}$**：$\mathbf{e} = \mathbf{W}_{\mathrm{mel}}\mathbf{p} = [4,\ 10 + 0.5\times 6]^\top = [4,\ 13]^\top \;\Rightarrow\; \mathbf{M}_{\mathrm{mel}} \approx [1.3863,\ 2.5649]^\top$；
> - **篡改功率谱 $\mathbf{p}'$**：$\mathbf{e}' = \mathbf{W}_{\mathrm{mel}}\mathbf{p}' = [4,\ 7 + 0.5\times 12]^\top = [4,\ 13]^\top \;\Rightarrow\; \mathbf{M}'_{\mathrm{mel}} \approx [1.3863,\ 2.5649]^\top$。
>
> 两组截然不同的原始频谱算出了分毫不差的梅尔特征！

道理与初中解方程组一模一样：**2 个方程解不出 5 个未知数**。扁平矩阵 $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times F}$（如 Whisper-v3 将 $F=201$ 压到 $B_{\mathrm{mel}}=128$、压缩比 $1.57\times$；Kaldi 将 $257$ 压到 $40/80$、压缩比 $6.43\times / 3.21\times$）把高维频点压进低维通道后，有无穷多种不同的原始功率谱会得到完全相同的梅尔输出（在线性代数中称为零空间塌缩）。加上第一步取模平方已丢弃全部相位信息，对数梅尔谱是**双重不可逆的单行道**——从梅尔谱恢复人声只能靠 HiFi-GAN / BigVGAN 等神经声码器（第 3 章）用数据先验“脑补”相位与高频谐波。同时切记：**梅尔滤波只压缩频率轴，时间帧率严格保持 $f_s / H$ 不变**（如 $H=160$ @ $16\ \mathrm{kHz}$ 仍为 $100\ \mathrm{Hz}$，`30 s` 语音仍有 $3{,}000$ 帧）。

![图2 周期 Hann 平方窗 NOLA 与 75% 常数 COLA 对照、40 通道 HTK 梅尔滤波器组与对数梅尔谱](../figures/fig02_ch00_stft_cola_mel.png)

*图 2 导读：看什么——左栏对照 50% 重叠 NOLA 波纹与 75% 重叠平坦 COLA 线，中栏展示 40 个低密高疏的三角梅尔滤波器，右栏呈现最终对数梅尔谱图；轴是什么——左栏横轴为采样点、纵轴为 $W_2[n]$，中栏横轴为频率（$\mathrm{Hz}$）、纵轴为滤波权重，右栏横轴为时间帧 $\ell$、纵轴为梅尔通道；证明哪句结论——串起式 `(0-8)` 重建条件与式 `(0-9)` 频率压缩机制，展示为何梅尔谱既省参数又保留声道共振峰轮廓。*

> **失效边界**：静音段若直接取 $\ln(0)$ 会立即产出 $-\infty$ 与 `NaN`；若把保护下限 $\varepsilon$ 设得过小（如 $10^{-12}$），触底时对数导数 $1/\varepsilon = 10^{12}$ 会引发梯度爆炸，应使用安全下限 $\varepsilon = 10^{-5}$ 并配合 `clamp(min=eps)` 在截断区置零导数。

<a name="sec-0-2-3"></a>

### 0.2.3 1D 因果空洞卷积感受野、未来泄漏审计与 Mimi SEANet 全链路账本

要把每秒 $16{,}000\text{–}24{,}000$ 点的原始波形或 $100\ \mathrm{Hz}$ 梅尔谱压缩到 $12.5\text{–}50\ \mathrm{Hz}$ 以送入大模型，同时让每个输出 token 覆盖几十到几百毫秒历史，最常用的工具是**一维（1D）卷积**。所谓 1D 卷积，就是拿一把宽度为 $k_l$ 的滑动加权尺沿着时间轴从左向右滑，每次把盖住的 $k_l$ 个数乘以权重相加算出 1 个输出。它有三个核心旋钮：**核宽 $k_l$**（尺子有几个触点）、**步长 $s_l$**（算完一点后往右跳几格）、**空洞率 $d_l$**（相邻触点间留 $d_l - 1$ 个空格，不增参数就拉宽视野）：

```text
输入序列:   x0   x1   x2   x3   x4   x5   x6
k=3,s=1,d=1: [w0   w1   w2]  -> 下一步右移 1 格盖住 [x1, x2, x3]
k=3,s=2,d=1: [w0   w1   w2]  -> 下一步右移 2 格盖住 [x2, x3, x4] (帧率减半)
k=3,s=1,d=2: [w0   .    w1   .    w2]  (3 个权重横跨 5 格输入)
```

在实时流式对话中，未来音频尚未录出，当前输出只能回望过去：以 $k=3, d=1$ 为例，算起点 $t=0$ 时核的右端对齐 $x_0$，左边两个触点会悬空落到 $-1, -2$，因此在时间轴**左侧补 $(k_l-1)d_l = 2$ 个零**、右侧补 `0` 个零，即可做到严格因果（算式写作 $y[t] = \sum_{j=0}^{k_l - 1} w[j]\, x[t s_l - j d_l]$，负索引处取 `0`）。我们先写出单层的左填充量与累计步长更新规则：

$$
p_l^{\mathrm{left}} = (k_l - 1) d_l, \qquad S_l = S_{l-1} s_l \qquad (S_0 = 1)
$$

其中 $p_l^{\mathrm{left}}$ 是第 $l$ 层维持严格因果所需的左侧补零数，$S_l$ 是经过前 $l$ 层后的累计总下采样步长。

接着看最关键的一步：**为什么第 $l$ 层的新增感受野必须乘上一层步长 $S_{l-1}$，而不是本层步长 $s_l$ 或 $S_l$？** 道理很朴素：第 $l$ 层的输入网格里，相邻两格在最底层原始音频上已经相隔 $S_{l-1}$ 个采样点；本层卷积核在输入上跨过 $(k_l - 1)d_l$ 个间隔，折回最底层自然要乘 $S_{l-1}$。至于本层自己的步长 $s_l$，只决定“算完当前点后，下一个输出点往右跳多远”，它不影响当前这个输出点自己看到了多宽，要到**下一层**把这些跳着采出的点拼接起来时才会生效：

$$
R_l = R_{l-1} + (k_l - 1) d_l S_{l-1} \qquad (R_0 = 1)
\tag{0-10}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $l, L_{\mathrm{lyr}}$ | 状态 | 当前卷积层号与卷积总层数 | 正整数，$l \in \{1, \dots, L_{\mathrm{lyr}}\}$（区别于 STFT 帧号 $\ell$） |
| $k_l, s_l, d_l$ | 调控 | 第 $l$ 层的卷积核宽度、下采样步长与空洞率 | 正整数，$k_l, s_l, d_l \ge 1$ |
| $p_l^{\mathrm{left}}$ | 调控 | 维持严格因果所需的左侧补零点数（右侧恒为 `0`） | 非负整数，流式推理即该层环形缓存长度 |
| $S_{l-1}, S_l$ | 状态 | 进入第 $l$ 层前与离开后的累计总下采样步长 | 正整数，输出帧率为 $f_s / S_l$ |
| $R_{l-1}, R_l$ | 输出·目标 | 单个输出特征点覆盖的底层原始波形采样点数 | 正整数，物理历史时长 $\tau_{\mathrm{hist}} = R_l / f_s$ |

> **30 秒代入验算**：
>
> - **① 3 层空洞栈（$k=3, s=1, d=[1,2,4]$）**：各层步长均为 $1$ 故 $S_l \equiv 1$，依次累加得 $R_1 = 1 + 2\times 1 = 3$、$R_2 = 3 + 2\times 2 = 7$、$R_3 = 7 + 2\times 4 = 15$ 点。若用对称 `padding="same"`，第 3 层覆盖 $[t_0-7, t_0+7]$（偷看未来 $+7$ 点）；改用因果左填充 $p^{\mathrm{left}}=[2,4,8]$ 后，第 3 层严格覆盖 $[t_0-14, t_0]$，总视野仍为 $15$ 点且零未来泄漏。
> - **② wav2vec 2.0 七层前端（$16\ \mathrm{kHz}, d_l=1$）**：`(k, s)` 依次为 `(10,5)`、四层 `(3,2)`、两层 `(2,2)`，从 $(S_0, R_0) = (1, 1)$ 逐层代入式 `(0-10)` 如下表：

| 层号 $l$ | 核宽与步长 $(k_l, s_l)$ | 进入步长 $S_{l-1}$ | 感受野增量 $(k_l-1)S_{l-1}$ | 累计感受野 $R_l$ | 离开步长 $S_l$ |
|---|---|---|---|---|---|
| $1$ | $(10, 5)$ | $1$ | $9 \times 1 = 9$ | $1 + 9 = 10$ | $5$ |
| $2$ | $(3, 2)$ | $5$ | $2 \times 5 = 10$ | $10 + 10 = 20$ | $10$ |
| $3$ | $(3, 2)$ | $10$ | $2 \times 10 = 20$ | $20 + 20 = 40$ | $20$ |
| $4$ | $(3, 2)$ | $20$ | $2 \times 20 = 40$ | $40 + 40 = 80$ | $40$ |
| $5$ | $(3, 2)$ | $40$ | $2 \times 40 = 80$ | $80 + 80 = 160$ | $80$ |
| $6$ | $(2, 2)$ | $80$ | $1 \times 80 = 80$ | $160 + 80 = 240$ | $160$ |
| $7$ | $(2, 2)$ | $160$ | $1 \times 160 = 160$ | $240 + 160 = \mathbf{400}$ | $\mathbf{320}$ |

最终 $R_7 = 400$ 点恰等于 **$25.0\ \mathrm{ms}$**（对齐传统梅尔窗），帧率精确降为 $16000 / 320 = \mathbf{50.0\ \mathrm{Hz}}$。

![图145 3 层空洞 1D 卷积感受野对比：对称 Same 填充未来泄漏与严格因果左填充](../figures/fig145_concept_conv1d_causal_padding.png)

*图 145 导读：看什么——左栏红色高亮的未来偷看区与右栏纯历史蓝色依赖树；轴是什么——横轴为时间采样点索引、纵轴自底向上为卷积层深 $l = 1, 2, 3$；证明哪句结论——同样参数量与 $15$ 点总感受野，对称 `same` 填充会向未来泄漏 $+7$ 点导致流式切片爆音，而按式 `(0-10)` 做纯左侧补零可实现零未来泄漏。*

把式 `(0-10)` 施加到生产级全双工编解码器 **Mimi `24 kHz` SEANet**（10 层前置因果卷积 + 8 层因果 Transformer + 第 11 层 `(4,2,1)` 瓶颈下采样）上，会得出一条极反直觉的架构规律：前 9 层把步长从 $1$ 累乘到 $S_9 = 4\times 5\times 6\times 8 = 960$（帧率 $25.0\ \mathrm{Hz}$，感受野 $2{,}360$ 点），紧接着第 10 层看似不起眼的 `(k=3, s=1)` 尾卷积，竟然一口气往感受野里塞进了 $\Delta R_{10} = (3-1)\times 1\times 960 = 1{,}920$ 点（整整 $80.0\ \mathrm{ms}$），将纯卷积历史视野推至 **$4{,}280$ 点（$178.33\ \mathrm{ms}$）**！而在第 11 层下采样后，全链路总步长为 $S_{\mathrm{tot}} = 1{,}920$（帧率 **$12.5\ \mathrm{Hz}$**）。

![图3 多级卷积感受野与步长演化曲线及七大主流音频前端对比](../figures/fig03_ch00_conv_rf_scaling.png)

*图 3 导读：看什么——各主流音频前端随层数加深时累计步长与物理感受野的指数级抬升轨迹；轴是什么——横轴为网络层深，纵轴为等效采样点数与毫秒跨度（跨模型对比须换算为毫秒）；证明哪句结论——在深层大步长处加一层小核卷积比在波形入口堆大核更能猛烈扩张历史视野。*

这里必须澄清流式工程中排名第一的概念误区：**“历史感受野宽度”绝不等于“流式算法等待延迟”**。对严格因果卷积，感受野全部朝过去延伸（每层只维护长度为 $p_l^{\mathrm{left}}$ 的微型环形状态缓存，如第 1 层存 `6` 点、第 10 层仅存 `2` 帧且每帧对应 40 ms 声学历史），过去看 $178.33\ \mathrm{ms}$ 不会增加一毫秒未来等待；真正迫使系统“攒满一帧才能算”的最小帧缓冲周期，是累计步长决定的 $\tau_{\mathrm{alg}} = S_{\mathrm{tot}} / f_s = 1{,}920 / 24{,}000 = \mathbf{80.0\ \mathrm{ms}}$。

<details>
<summary>扩展阅读：Mimi 24 kHz SEANet 11 级因果卷积逐层感受野表与四大音频前端选型对照</summary>

| 层号与模块 | $(k_l, s_l, d_l)$ | 左填充 $p_l^{\mathrm{left}}$ | 步长 $S_{l-1}\to S_l$（帧率） | $\Delta R_l$ | 累计感受野 $R_l$（时长） |
|---|---|---|---|---|---|
| $1$ · Stem Conv | $(7, 1, 1)$ | $6$ | $1 \to 1$（$24{,}000.0\ \mathrm{Hz}$） | $6$ | $7$（$0.29\ \mathrm{ms}$） |
| $2$ · ResBlock-1 | $(3, 1, 1)$ | $2$ | $1 \to 1$（$24{,}000.0\ \mathrm{Hz}$） | $2$ | $9$（$0.38\ \mathrm{ms}$） |
| $3$ · Downsample-1 | $(8, 4, 1)$ | $7$ | $1 \to 4$（$6{,}000.0\ \mathrm{Hz}$） | $7$ | $16$（$0.67\ \mathrm{ms}$） |
| $4$ · ResBlock-2 | $(3, 1, 1)$ | $2$ | $4 \to 4$（$6{,}000.0\ \mathrm{Hz}$） | $8$ | $24$（$1.00\ \mathrm{ms}$） |
| $5$ · Downsample-2 | $(10, 5, 1)$ | $9$ | $4 \to 20$（$1{,}200.0\ \mathrm{Hz}$） | $36$ | $60$（$2.50\ \mathrm{ms}$） |
| $6$ · ResBlock-3 | $(3, 1, 1)$ | $2$ | $20 \to 20$（$1{,}200.0\ \mathrm{Hz}$） | $40$ | $100$（$4.17\ \mathrm{ms}$） |
| $7$ · Downsample-3 | $(12, 6, 1)$ | $11$ | $20 \to 120$（$200.0\ \mathrm{Hz}$） | $220$ | $320$（$13.33\ \mathrm{ms}$） |
| $8$ · ResBlock-4 | $(3, 1, 1)$ | $2$ | $120 \to 120$（$200.0\ \mathrm{Hz}$） | $240$ | $560$（$23.33\ \mathrm{ms}$） |
| $9$ · Downsample-4 | $(16, 8, 1)$ | $15$ | $120 \to 960$（$25.0\ \mathrm{Hz}$） | $1{,}800$ | $2{,}360$（$98.33\ \mathrm{ms}$） |
| $10$ · Latent Tail | $(3, 1, 1)$ | $2$ | $960 \to 960$（**$25.0\ \mathrm{Hz}$**） | $1{,}920$ | **4,280**（**178.33 ms**） |
| $11$ · Post-Attn Down\* | $(4, 2, 1)$ | $3$ | $960 \to 1{,}920$（**$12.5\ \mathrm{Hz}$**） | $2{,}880$ | **7,160**\*（**298.33 ms**\*） |

\*注：第 11 行仅计纯卷积骨架下界；真实 Mimi 在第 10 与第 11 层之间夹有 8 层因果 Transformer，将有效历史上下文拉长至数秒。

| 前端方案 | $f_s$ | 输出帧率（步长 $S$） | 局部视野 | 最小帧缓冲延迟 | 典型代表 |
|---|---|---|---|---|---|
| 周期 Hann STFT（75% 重叠） | $16\ \mathrm{kHz}$ | $100\text{–}200\ \mathrm{Hz}$ | $25\ \mathrm{ms}$ | $H/f_s$（$5\text{–}10\ \mathrm{ms}$） | 语音增强、ISTFT 声码器 |
| 对数梅尔谱（80 / 128 维） | $16\ \mathrm{kHz}$ | $100\ \mathrm{Hz}$（$H=160$） | $25\ \mathrm{ms}$ | $10.0\ \mathrm{ms}$（加半窗） | Whisper、Qwen-Audio 前端 |
| wav2vec 2.0 7 层 CNN | $16\ \mathrm{kHz}$ | $50\ \mathrm{Hz}$（$S=320$） | $25.0\ \mathrm{ms}$ | 非因果（整句） | wav2vec 2.0、HuBERT |
| Mimi SEANet（10+1 级） | $24\ \mathrm{kHz}$ | $12.5\ \mathrm{Hz}$（$S=1{,}920$） | $178.33\ \mathrm{ms}$ 纯卷积 | $80.0\ \mathrm{ms}$ | Moshi、实时全双工编解码 |

</details>

> **失效边界**：手算感受野时最常误把 $(k_l-1)d_l$ 乘以本层输出步长 $S_l$（应乘输入步长 $S_{l-1}$）；训练阶段图省事开启对称 `padding="same"`、流式上线时又因无未来帧强行补零，会在每一块接缝处诱发持续“咔嗒”爆音或首字吞音。

<a name="sec-0-2-4"></a>

### 0.2.4 缩放点积注意力、因果掩码、增量 KV 缓存与 GQA 显存账本

拿到每秒 $12.5\text{–}50$ 个语音 token 后，模型靠**缩放点积注意力**在长序列中建立跨帧关联。先把输入特征矩阵 $\mathbf{X} \in \mathbb{R}^{T\times d_{\mathrm{model}}}$ 乘以三组可学习权重，映射成三套不同角色，就像在会议录音档案室检索：**查询 $\mathbf{Q}$** 是当前时刻提出的检索问题（“上文说的那个方案指什么？”），**键 $\mathbf{K}$** 是每个旧文件夹封皮上的索引标签，**值 $\mathbf{V}$** 是文件夹内部真正要取出的声学与语义载荷：

$$
\mathbf{Q} = \mathbf{X}\mathbf{W}_Q, \qquad
\mathbf{K} = \mathbf{X}\mathbf{W}_K, \qquad
\mathbf{V} = \mathbf{X}\mathbf{W}_V
$$

其中 $\mathbf{W}_Q, \mathbf{W}_K \in \mathbb{R}^{d_{\mathrm{model}}\times d_k}$ 与 $\mathbf{W}_V \in \mathbb{R}^{d_{\mathrm{model}}\times d_v}$ 为单个注意力头的可学习投影矩阵。把“按标签匹配”与“取出载荷”解耦，模型就能用查询去匹配停顿韵律标签、同时从值里取出情绪或意图特征。

算出匹配打分 $\mathbf{Q}\mathbf{K}^\top$ 时，为什么一定要把 $\mathbf{K}$ 转置成 $\mathbf{K}^\top$？因为 $\mathbf{Q}$ 每一行是一个问题向量（共 $T$ 行），$\mathbf{K}$ 每一行是一个标签向量（也是 $T$ 行）；把 $\mathbf{K}$ 竖过来转置成 `(d_k, T)`，矩阵乘法才能一次性算出所有 $T$ 个问题与 $T$ 个标签两两配对的 `T × T` 相似度表，再拿这张权重表右乘 $\mathbf{V}$ 取回载荷。整条维度变换路径一眼就能追踪：

```text
打分成绩单:  Q (T, d_k)  ×  K^T (d_k, T)  ──→  权重矩阵 A (T, T)
加权取载荷:  A (T, T)    ×  V   (T, d_v)  ──→  注意力输出 (T, d_v)
```

拿到打分矩阵后，还要做两道关键处理：一是**除以 $\sqrt{d_k}$**——因为 $d_k$ 个维度相加会让点积幅度随 $\sqrt{d_k}$ 膨胀（如 $d_k = 128$ 时波动放大 $11.31$ 倍），不缩放就会把 Softmax 压成非 `0` 即 `1` 的极端分布，导致梯度几乎归零；二是**在 Softmax 之前给未来位置加上 $-\infty$**——之所以加 $-\infty$ 而不是乘 `0`，是因为 $e^{-\infty} = 0$，既能把未来权重严格归零，又能让合法历史位置的权重自动重新归一化为 `1`：

$$
\begin{aligned}
\mathbf{A} &= \operatorname{softmax}\!\left(
   \frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}
   + \mathbf{M}^{\mathrm{causal}}\right), \qquad
\operatorname{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V}) = \mathbf{A}\mathbf{V}, \\
M^{\mathrm{causal}}_{t,s}
&= \begin{cases}
0, & s \le t,\\
-\infty, & s > t.
\end{cases}
\end{aligned}
\tag{0-11}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ | 输入 | 单头查询、键与值矩阵（由输入 $\mathbf{X}$ 经投影矩阵变换得到） | $\mathbf{Q},\mathbf{K}\in\mathbb{R}^{T\times d_k}$，$\mathbf{V}\in\mathbb{R}^{T\times d_v}$（常取 $d_k=d_v=d_h$） |
| $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ | 调控 | 将输入隐状态线性映射为查询、键、值的可学习投影矩阵 | 权重矩阵 $\in\mathbb{R}^{d_{\mathrm{model}}\times d_k}$（$\mathbf{W}_V$ 输出维为 $d_v$） |
| $d_{\mathrm{model}}, H_q$ | 调控 | 模型总隐藏维度与查询注意力头数 | 正整数，满足 $d_k = d_h = d_{\mathrm{model}} / H_q$（如 $4096 / 32 = 128$） |
| $T, d_k$ | 调控 | 序列 token 总长度与单注意力头维度（即图 90 / 第 1 章的 $d_h$） | 正整数（典型 $d_k = d_h = 128$） |
| $\mathbf{M}^{\mathrm{causal}}$ | 调控 | 下三角零、严格上三角 $-\infty$ 的因果遮罩矩阵 | 矩阵 $\mathbb{R}^{T\times T}$，$t$ 为当前步、$s$ 为被检索历史步 |
| $\mathbf{A}$ | 状态 | 经逐行稳定 Softmax 归一化后的注意力权重矩阵 | 矩阵 $[0,1]^{T\times T}$，每行之和精确等于 $1$ |
| $\operatorname{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V})$ | 输出·目标 | 各历史值向量按注意力权重加权融合后的输出表示 | 矩阵 $\mathbb{R}^{T\times d_h}$，第 $t$ 行仅依赖 $s \le t$ |

> **30 秒代入验算（不对称 $2\times 2$ 因果注意力 5 步手算）**：取 $T=2, d_h=2$，$\mathbf{Q}=\begin{bmatrix}1&0\\1&1\end{bmatrix}$，$\mathbf{K}=\begin{bmatrix}1&-1\\2&0\end{bmatrix}$，$\mathbf{V}=\begin{bmatrix}2&4\\6&0\end{bmatrix}$。
>
> 1. **原始点积**：$\mathbf{S}=\mathbf{Q}\mathbf{K}^\top=\begin{bmatrix}1&2\\0&2\end{bmatrix}$；
> 2. **除以 $\sqrt{2}$**：$\mathbf{S}/\sqrt{2} \approx \begin{bmatrix}0.7071&1.4142\\0&1.4142\end{bmatrix}$；
> 3. **Softmax 前加因果掩码**：第 1 行未来位改 $-\infty$ 得 $[0.7071,\ -\infty]$，第 2 行全为历史保持 $[0,\ 1.4142]$；
> 4. **逐行稳定 Softmax**：第 1 行精确得 $[1,\ 0]$；第 2 行减去最大值 $\sqrt{2}$ 得 $[e^{-\sqrt{2}},\ 1] = [0.243117,\ 1]$，除以总和 $1.243117$ 得 $[0.195570,\ 0.804430]$；
> 5. **右乘值矩阵 $\mathbf{V}$**：$\mathbf{O} = \mathbf{A}\mathbf{V} \approx \begin{bmatrix}2.0000&4.0000\\5.2177&0.7823\end{bmatrix}$。
>
> 核对第 1 行恰为 $\mathbf{v}_1^\top$，即使把 $\mathbf{v}_2$ 改成 `[999, -999]` 也丝毫不受影响。若错把上三角在 Softmax **之后**才清零，第 1 行合法权重仅剩 $0.330238 \ne 1$，既毁归一化又会泄漏未来梯度。

实战中不会只用 1 组注意力，而是把总维度拆成 $H_q$ 组独立并行的**多头注意力（MHA）**——好比派出 32 位专家同时听一段录音，有人专盯语调起伏、有人专盯代词指代、有人专盯句末停顿，最后再把结果拼合。此外，因果掩码锁死了历史帧 $\mathbf{k}_s, \mathbf{v}_s$ 永不随未来新帧改变，自回归解码只需把已算过的 $(\mathbf{K}_{1:t-1}, \mathbf{V}_{1:t-1})$ 存入显存（**KV 缓存**），第 $t$ 步仅算一行新向量，避免每步从头重算（累计计算量从 $\sum_{t=1}^T t^2 \approx T^3/3$ 的 $\mathcal{O}(T^3 d_h)$ 压回 $\mathcal{O}(T^2 d_h)$）。

但单步解码每层都要把整份历史 KV 缓存从显存搬运一次，长语音实时推理很快翻转成**显存带宽受限**。**分组查询注意力（GQA）**保留 $H_q$ 个独立查询头提多样问题，但每 $g_{\mathrm{gqa}} = H_q / H_{\mathrm{kv}}$ 个查询头共享同一对键值头，直接把显存与带宽砍成 $1/g_{\mathrm{gqa}}$（$H_{\mathrm{kv}}=H_q$ 为 MHA，$H_{\mathrm{kv}}=1$ 为多查询注意力 MQA）。以下二进制显存账本与图 90 及[第 1 章式 (1-5)](01_problem-definition.md#sec-1-2) 同源且符号完全统一：

$$
\begin{aligned}
M_{\mathrm{KV}}
&= 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot H_{\mathrm{kv}}
   \cdot T \cdot d_h \cdot b_{\mathrm{elem}}, \\
g_{\mathrm{gqa}} &= \frac{H_q}{H_{\mathrm{kv}}}
\end{aligned}
$$

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $L_{\mathrm{lyr}}, B$ | 调控 | Transformer 解码器总层数与并发批次规模（batch size） | 正整数（典型 $L_{\mathrm{lyr}}=32$，$B\in\{1, 16\}$） |
| $H_q, H_{\mathrm{kv}}$ | 调控 | 查询头数与实际存储的键/值头数 | 正整数，要求 $H_{\mathrm{kv}}$ 整除 $H_q$ |
| $T, d_h$ | 输入/调控 | 当前会话序列长度与单头维度 | 正整数（1 小时 $12.5\ \mathrm{Hz}$ 为 $T=45{,}000$，与 Ch01 $N$ 同义） |
| $b_{\mathrm{elem}}$ | 调控 | 单个缓存标量占用的字节数 | 正整数，FP16/BF16 为 $2\ \mathrm{B}$，FP8/INT8 为 $1\ \mathrm{B}$ |
| $M_{\mathrm{KV}}, g_{\mathrm{gqa}}$ | 输出·目标 | 全模型 KV 缓存总字节数（乘 `2` 因 K 与 V 各存一份）与压缩倍数 | 严格按二进制 $1024$ 换算为 `KiB / MiB / GiB` |

> **30 秒代入验算（1 小时会话 $16\times$ 显存压缩）**：取典型音频大模型 $L_{\mathrm{lyr}}=32, H_q=32, d_h=128$，FP16（$b_{\mathrm{elem}}=2\ \mathrm{B}$），$B=1$。① **单 token 占用（GQA-4，$H_{\mathrm{kv}}=8$）**：$2 \times 32 \times 1 \times 8 \times 1 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128.00\ \mathrm{KiB}}$；② **1 小时 $12.5\ \mathrm{Hz}$（$T=45{,}000$）**：$131{,}072 \times 45{,}000 = 5{,}898{,}240{,}000\ \mathrm{B} \div 1024^3 \approx$ **5.49 GiB**；③ **对照 $50\ \mathrm{Hz}$ MHA（$T=180{,}000, H_{\mathrm{kv}}=32$）**：帧率 $4\times$ 乘头数 $4\times$ 等于 $16\times$，暴涨至 **87.89 GiB**（$B=16$ 高达 $1{,}406.25\ \mathrm{GiB}$；而极限 MQA 压缩 32× 后单路仅 $0.69\ \mathrm{GiB}$）。实时跟上 $12.5\ \mathrm{Hz}$ 节拍时，GQA-4 单路末端仅读 KV 就需 $5.49 \times 12.5 \approx 68.66\ \mathrm{GiB/s}$ 带宽，$B=16$ 并发需 $1{,}098.63\ \mathrm{GiB/s}$；而在训练阶段，朴素落盘单层 32 头 $45{,}000\times 45{,}000$ FP16 注意力矩阵需 $120.70\ \mathrm{GiB}$，须靠 FlashAttention 片上分块在线 Softmax 压回 $\mathcal{O}(T)$。

| 配置方案（$L_{\mathrm{lyr}}=32, H_q=32, d_h=128$, FP16） | 帧率 / 长度 $T$ | $H_{\mathrm{kv}}$（压缩比 $g_{\mathrm{gqa}}$） | 单 token 开销 | $B=1$ 显存 | $B=16$ 显存 |
|---|---|---|---|---|---|
| MHA 基线（高频） | $50\ \mathrm{Hz}$ / $180{,}000$ | $32$（$1\times$） | $512.00\ \mathrm{KiB}$ | $87.89\ \mathrm{GiB}$ | $1{,}406.25\ \mathrm{GiB}$ |
| MHA（低帧率） | $12.5\ \mathrm{Hz}$ / $45{,}000$ | $32$（$1\times$） | $512.00\ \mathrm{KiB}$ | $21.97\ \mathrm{GiB}$ | $351.56\ \mathrm{GiB}$ |
| GQA-4（主流甜点） | $12.5\ \mathrm{Hz}$ / $45{,}000$ | $8$（$4\times$） | $128.00\ \mathrm{KiB}$ | $5.49\ \mathrm{GiB}$ | $87.89\ \mathrm{GiB}$ |
| MQA（极限压缩） | $12.5\ \mathrm{Hz}$ / $45{,}000$ | $1$（$32\times$） | $16.00\ \mathrm{KiB}$ | $0.69\ \mathrm{GiB}$ | $10.99\ \mathrm{GiB}$ |

![图90 因果掩码注意力矩阵、分组查询注意力（GQA）与增量 KV Cache 复用机理](../figures/fig90_concept_causal_gqa.png)

*图 90 导读：看什么——左栏深色下三角可见区与浅色上三角 $-\infty$ 遮罩区，中栏 $H_q=8$ 个查询头分组共享 $H_{\mathrm{kv}}=2$ 对键值头，右栏增量解码单步仅追加一行新键值；轴是什么——左栏行轴为查询 $q_t$、列轴为历史键 $k_s$，中/右栏为张量维度与缓存流向；证明哪句结论——把式 `(0-11)` 的因果遮罩、GQA 的 $H_q / H_{\mathrm{kv}}$ 压缩与增量缓存复用串联在一张工程图内。*

把上述模块串联起来，一座 32 层音频大模型就是把四步重复 32 遍：先用均方根归一化（`RMSNorm`，按向量均方根缩放稳住数值尺度）→ 因果 GQA 注意力与 `RoPE`（[§0.2.5](#sec-0-2-5)）→ 残差跳连 $\mathbf{h} = \mathbf{x} + \operatorname{Attn}(\operatorname{RMSNorm}(\mathbf{x}))$（把原始输入直接加回输出，防止深层网络梯度消失）→ 再经 `RMSNorm` 与逐帧非线性变换的前馈网络（FFN）做一次残差相加。

> **失效边界**：手写 GQA 张量扩展时，若将 $H_{\mathrm{kv}}=2$ 扩至 $H_q=4$ 时误用循环平铺 `tile`（头索引 `[0,1,0,1]`）而非连续分组复制 `repeat_interleave`（`[0,0,1,1]`），张量形状完全合法不会报错，却会彻底打乱预训练查询/键值配对导致隐蔽语义崩塌（排障见附录 A `E21-14`）。

<a name="sec-0-2-5"></a>

### 0.2.5 一维旋转位置编码（1D RoPE）：相对距离正交旋转与长音频频段衰减

纯注意力点积对顺序完全盲目——把语音 token 倒序打乱，输出也只是跟着打乱。如果直接把绝对位置向量加到内容特征上，点积展开为 $(\mathbf{x}_m+\mathbf{p}_m)^\top(\mathbf{x}_n+\mathbf{p}_n) = \mathbf{x}_m^\top\mathbf{x}_n + \mathbf{x}_m^\top\mathbf{p}_n + \mathbf{p}_m^\top\mathbf{x}_n + \mathbf{p}_m^\top\mathbf{p}_n$，其中间两项会把“内容”和“绝对坐标”胡乱交叉成噪声，且长语音滑动窗口淘汰旧缓存后会破坏平移不变性。

**一维旋转位置编码（1D RoPE）**改用高中平面旋转公式：把二维点 $(x, y)$ 逆时针转过角度 $\alpha$，新坐标是 $(x\cos\alpha - y\sin\alpha,\ x\sin\alpha + y\cos\alpha)$，写成矩阵就是下方 $\mathbf{R}_{\Theta, m}^{(i)}$。RoPE 把偶数维 $d_h$ 两两配对拆成 $d_h/2$ 个互不干扰的二维平面，每个平面就像一只不同转速的时钟指针：因为一共有 $d_h/2$ 对平面，所以频率指数写成 $i / (d_h/2) = 2i/d_h$（这就是指数里因子 `2` 的来历），刚好让角速度从 $i=0$ 的最快短针（$\theta_0=1\ \mathrm{rad/token}$，每 $2\pi \approx 6.28$ 帧转一圈，分辨相邻辅音与 200 ms 内次序）均匀降到 $i=d_h/2-1$ 的超慢长针（跨越数分钟追踪段落）。给位置 $m$ 的查询与位置 $n$ 的键各自乘上旋转矩阵，绝对坐标在点积里自动相消，只剩**相对距离 $n - m$**：

$$
\begin{aligned}
\mathbf{R}_{\Theta, m}^{(i)} &=
\begin{bmatrix}
\cos(m\theta_i) & -\sin(m\theta_i) \\
\sin(m\theta_i) & \cos(m\theta_i)
\end{bmatrix}, \qquad
\theta_i = B_{\mathrm{rope}}^{-2i/d_h}, \\
\bigl(\mathbf{R}_{\Theta, m}^{(i)}\mathbf{q}_m^{(i)}\bigr)^\top
\bigl(\mathbf{R}_{\Theta, n}^{(i)}\mathbf{k}_n^{(i)}\bigr)
&= \bigl(\mathbf{q}_m^{(i)}\bigr)^\top
   \mathbf{R}_{\Theta, n-m}^{(i)} \mathbf{k}_n^{(i)}
\end{aligned}
\tag{0-12}
$$

这一等式之所以消去绝对坐标 $m, n$，只需两步三角恒等式：第一步，旋转矩阵的转置等于反方向转回去，即 $\bigl(\mathbf{R}_{\Theta, m}^{(i)}\bigr)^\top = \mathbf{R}_{\Theta, -m}^{(i)}$；第二步，用和角公式把 $\mathbf{R}_{\Theta, -m}^{(i)} \mathbf{R}_{\Theta, n}^{(i)}$ 逐项相乘，左上角为 $\cos(-m\theta_i)\cos(n\theta_i) - \sin(-m\theta_i)\sin(n\theta_i) = \cos((n-m)\theta_i)$，恰好合成单次相对旋转 $\mathbf{R}_{\Theta, n-m}^{(i)}$。

| 符号 | 角色 | 中文人话含义 | 维度、单位与取值范围 |
|---|---|---|---|
| $m, n$ | 输入 | 查询 token 位置索引 $m$ 与键 token 位置索引 $n$ | 非负整数，流式分块须保持全局单调递增 |
| $d_h, i$ | 调控/状态 | 单注意力头维度（与式 0-11 的 $d_k = d_h$ 同一数值）及二维旋转子平面编号 | 偶正整数 $d_h$；$i \in \{0, 1, \dots, d_h/2 - 1\}$ |
| $B_{\mathrm{rope}}$ | 调控 | 旋转基频底数（控制长上下文最慢指针波长） | 正实数，常见 $10^4$（标准）或 $10^6$（超长音频） |
| $\Theta, \theta_i$ | 状态 | 各二维平面旋转角速度集合 $\Theta = \{\theta_i\}_{i=0}^{d_h/2-1}$ 及第 $i$ 项角速度 | $\theta_i = B_{\mathrm{rope}}^{-2i/d_h}$，单位 $\mathrm{rad/token}$，波长 $\lambda_i = 2\pi / \theta_i$ |
| $\mathbf{R}_{\Theta, m}^{(i)}$ | 状态 | 位置 $m$ 的 $2\times 2$ 保长二维旋转矩阵（转置即反向旋转） | 正交矩阵，行列式恒为 $1$，严格保持向量模长不变 |
| $\mathbf{q}_m^{(i)}, \mathbf{k}_n^{(i)}$ | 输入 | 位置 $m, n$ 在第 $i$ 对坐标上的二维子向量 | 列向量 $\mathbb{R}^2$，内积只依赖相对位移 $n - m$ |

![图 0-SVG-3 1D RoPE 二维指针旋转与相对夹角不变直觉图](../figures/svg/svg_ch00_rope_clock.svg)

*图 0-SVG-3 导读：先看什么——左右两只表盘分别对应 $(m,n)=(2,3)$ 与整体平移 100 格后的 $(102,103)$，两根指针同步转过 $100\theta_i$；证明什么——虽然绝对指向彻底改变，但 $\mathbf{R}_m\mathbf{q}$ 与 $\mathbf{R}_n\mathbf{k}$ 之间的夹角始终锁死在 $\phi_0 + (n-m)\theta_i$（$\phi_0$ 为原始内容夹角，与绝对位置无关；若两者同向则恰为 $(n-m)\theta_i$），因此点积值严格不变。*

> **30 秒代入验算（锚点手算 0-2：直接用 $n-m$ 检验相对距离不变性）**：设单平面 $d_h=2$、角速度 $\theta_0 = \pi/2$，固定内容 $\mathbf{q}=[2, 0]^\top$、$\mathbf{k}=[0, 3]^\top$，直接按式 `(0-12)` 计算 $\mathbf{q}^\top \mathbf{R}_{\Theta, n-m} \mathbf{k}$：
>
> 1. **位置 $(m, n)=(2, 3)$**：相对位移 $n - m = +1$，旋转角 $+\pi/2$，把 $\mathbf{k}$ 逆时针转 $90^\circ$：$\mathbf{R}_{+1}\mathbf{k} = \begin{bmatrix}0&-1\\1&0\end{bmatrix}\begin{bmatrix}0\\3\end{bmatrix} = \begin{bmatrix}-3\\0\end{bmatrix}$，再与 $\mathbf{q}=[2, 0]^\top$ 点积得 **$-6$**；
> 2. **整体平移 100 帧到 $(m, n)=(102, 103)$**：相对位移 $n - m$ 依然是 $+1$，旋转矩阵与结果原封不动，点积精确保持 **$-6$**；
> 3. **调换前后顺序令 $(m, n)=(3, 2)$**：相对位移翻成 $n - m = -1$，旋转角变为 $-\pi/2$，$\mathbf{R}_{-1}\mathbf{k} = [3, 0]^\top$，点积精确翻号为 **$+6$**。
>
> 再看基频 $B_{\mathrm{rope}}$ 对最慢时针（$d_h=128, i=63$）波长 $\lambda_i = 2\pi B_{\mathrm{rope}}^{2i/d_h}$ 的拉长效果：$B_{\mathrm{rope}}=10^4$ 时 $\lambda_{63} \approx 54{,}410$ 帧，升到 $10^6$ 时暴增至 **$5{,}063{,}256$ 帧**——1 小时 $12.5\ \mathrm{Hz}$ 语音（$45{,}000$ 帧）连 $1\%$ 圈都走不完，避免慢针绕圈混淆。

因为 $\mathbf{R}_{\Theta, m}^{(i)}$ 行列式恒为 $\cos^2(m\theta_i) + \sin^2(m\theta_i) = 1$，旋转严格保持向量模长不变，不会破坏式 `(0-11)` 的 $1/\sqrt{d_h}$ 方差缩放律。当进入第 6 章的多流全模态架构（音画同框）时，1D RoPE 会自然推广为沿时间、高度、宽度三轴分配频段的 **3D `TMRoPE`**。

![图4 1D RoPE 相对距离衰减与帧率/GQA 联合降低长音频 KV 显存](../figures/fig04_ch00_rope_kv_growth.png)

*图 4 导读：先看大白话主旨——左图说明把旋转底数 $B_{\mathrm{rope}}$ 调大能让慢指针走得更慢、撑起超长音频的远距记忆，右图说明“压低帧率 + 共享键值头”联手把 1 小时语音的显存直接砍掉 16 倍。细节刻度如下：左图 (a) 绘制 $d_h=128$ 时 64 个旋转平面的平均余弦随相对距离 $\Delta = \lvert m - n \rvert$ 的变化，可见多频叠加并非单调递减——$\Delta=128$ 时 $B_{\mathrm{rope}}=10^5$ 的 $0.58218$ 高于 $10^6$ 的 $0.53751$，而后者在图右端 $\Delta=255$ 回弹至 $0.57905$（$\Delta=256$ 达 $0.58911$）；右图 (b) 为 1 小时语音在不同帧率与 GQA 配置下的显存柱状对比，直观坐实从 $50\ \mathrm{Hz}$ MHA 降到 $12.5\ \mathrm{Hz}$ GQA-4 带来的 `16×` 显存压降（$87.89 \to 5.49\ \mathrm{GiB}$）。*

> **失效边界**：工程中应在**写入 KV 缓存前**给 $\mathbf{k}_n$ 施加绝对位置旋转，避免每步重算数万历史键；做流式分块推理时，若第 2 块音频（全局起点 $t=500$）错误地把局部位置索引重置回 $m=0$，会让第 500 帧误以为自己与第 0 帧重叠，瞬间摧毁相对距离 $n-m$。正确做法是维护全局单调递增位置索引，或滑窗淘汰前缀后对缓存键统一施加反向平移旋转。

> **微模拟器**：下面嵌入的纯浏览器数学真核支持离线交互验证本章三大高频难点，建议按三步动手操作：（1）在采样面板先点「**Ch00 手算混叠 (6.5k @ 8k)**」按钮，亲眼核对 $6.5\ \mathrm{kHz}$ 怎样沿 $4\ \mathrm{kHz}$ 折叠线精确折返到 $1.5\ \mathrm{kHz}$，再拖动频率滑块跨过 $f_s / 2$；（2）切到 STFT 面板，把窗长从 $4\ \mathrm{ms}$（`64` 点）滑到 $64\ \mathrm{ms}$（`1024` 点）对比瞬态与谐波清晰度的此消彼长；（3）切到 RoPE 面板，先点「**Ch00 锚点 θ = π/2**」与「**Ch00 手算向量 q=[2,0], k=[0,3]**」，再把 $(m, n)$ 整体平移 $+100$ 格，确认表盘夹角 $(n-m)\theta_i$ 与内积 `-6` 精确不变。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim01_math_sampling_stft_rope.html?embed=1" data-sim-title="Sim-01 数学真核实验室：采样混叠 FFT · STFT 窗长权衡 · RoPE 复平面旋转">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-01 数学真核实验室——采样混叠 FFT · STFT 窗长权衡 · RoPE 复平面旋转
      <span class="sim-embed-sub">按需加载 · 实时调节采样频率、STFT 窗长（4 ms / 64 点至 64 ms / 1024 点）与 RoPE 位置索引，交互验算式 0-1、式 0-7 与式 0-12</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim01_math_sampling_stft_rope.html" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a id="omni-mini-1a"></a>

> **直觉锚点**：**Omni-Mini 零 GPU 贯通站 1a / 9（Day 1 · 信号量化与因果注意力底座）**——本站是全书 9 站纯 CPU/NumPy 造物主线的起点。一键核验参考解：`python3 -m codes.chapters.ch00.chapter00_exercises --exercise E00-01` 与 `--exercise E00-08`；零泄露动手填空：在 `codes/chapters/ch00/student/stubs.py` 中补全 `todo_e00_01_pcm_sqnr_and_db` 与 `todo_e00_08_causal_sdpa`，运行 `--mode student --check-student` 验证；下一站前往[第 2 章 · 站 1b](02_acoustic-frontends-ssl.md#omni-mini-1b)。

---

<a name="sec-0-3"></a>

## 0.3 全书按需数学工具即时索引与零 GPU 基础练习

<a name="sec-0-3-1"></a>

### 0.3.1 本章公式与后续章节专用数学归口检索表

| 知识模块 | 核心公式或定理 | 唯一主讲归口位置 | 主要服务章节 |
|---|---|---|---|
| 采样混叠、吉布斯振铃与均匀 PCM / 分贝 | 式 (0-1)–(0-3) $f_{\mathrm{alias}}$、$6.0206\,B_{\mathrm{bit}}+1.7609\ \mathrm{dB}$ | 本章 [§0.1.1](#sec-0-1-1)–[§0.1.2](#sec-0-1-2) | 第 1、2、3、10、14、18、20 章 |
| 余弦相似度、稳定 Softmax、吉布斯不等式与非对称 KL | 式 (0-4)–(0-6) $\operatorname{LSE}$ 与 $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ | 本章 [§0.1.3](#sec-0-1-3)–[§0.1.4](#sec-0-1-4) | 全书分类、蒸馏与 RL 对齐 |
| STFT $X[k,\ell]$、Hann WOLA 与对数梅尔投影 | 式 (0-7)–(0-9) $W_2[n]=1.5$ 与 $\mathbf{W}_{\mathrm{mel}}\lvert\mathbf{X}\rvert^2$ | 本章 [§0.2.1](#sec-0-2-1)–[§0.2.2](#sec-0-2-2)（HTK/Slaney 见[第 2 章 §2.1](02_acoustic-frontends-ssl.md#sec-2-1)） | 第 2、3、4、5、8 章 |
| 1D 因果卷积感受野、因果 GQA 与 1D RoPE | 式 (0-10)–(0-12) $R_l$、$M_{\mathrm{KV}}$ 与 $\mathbf{R}_{\Theta, n-m}$ | 本章 [§0.2.3](#sec-0-2-3)–[§0.2.5](#sec-0-2-5) | 全书编码器与 Transformer 主干 |
| VQ-VAE、STE、RVQ 与 FSQ/LFQ 隐式格点 | 承诺损失、EMA 重启、混合进制双射 | **归口[第 3 章 §3.1–§3.2](03_neural-codecs-tokenizers.md#sec-3-1)** | 第 3、4、5、6、8 章离散编解码 |
| 连接主义时序分类（CTC）与前后向动态规划 | $\mathcal{B}$ 折叠算子与前缀束搜索 | **归口[第 4 章 §4.1](04_asr-translation-speaker.md#sec-4-1)** | 第 2、4 章语音识别与翻译 |
| 最优传输条件流匹配（OT-CFM）与 CFG | 直线条件速度场、ODE 积分与 $w_{\mathrm{cfg}}$ | **归口[第 5 章 §5.2](05_tts-speech-generation.md#sec-5-2)** | 第 5、8、14、17 章连续生成 |
| 多码本 Delay Pattern、3D TMRoPE 与双流 KV | 阶梯延迟 $T_a+Q-1$、毫秒时钟与双流 KV | **归口[第 6 章 §6.1、§6.3–§6.4](06_multistream-omni-architectures.md#sec-6-1)** | 第 6、9、14、19 章全模态主干 |
| 序列决策与音频强化学习 | 离策略比率、裁剪目标与组内相对优势 | **归口[第 13 章 §13.1](13_audio-reinforcement-learning.md#sec-13-1)** | 第 7、13 章音频推理与 RL |
| 关卡 3 高阶定理与边界证明 | GSPO 方差界、CTMC ELBO、FOA 球谐与海森量化 | **按需查阅[附录 C](23_appendix-advanced-math.md)** | 前沿专题与高阶选读节 |

<details>
<summary>扩展阅读：关卡 1A / 1B 高频排障对照表与 60 秒 6 问口试通关自检</summary>

| 观察到的异常现象 | 最可能的数学 / 张量根因 | 一步修复方法 |
|---|---|---|
| 降采样后高频爆破音附近出现预振铃波纹或低频啸叫 | 抽样前未加低通滤波引发混叠，或零过渡带砖墙截断触发 $8.95\%$ 吉布斯过冲 | 抽样前施加带平滑过渡带的多相抗混叠低通滤波器 |
| 超大词表初始化阶段 Softmax 前向直接冒出 `Inf / NaN` | 平移后在 `float16` 累加 $152{,}000$ 项突破 $65{,}504$ 上限 | 将 Softmax 分母归约、$\operatorname{LSE}$ 与交叉熵升维至 `float32` |
| 流式卷积离线指标很好，逐块上线后接缝处满是咔嗒声 | 训练误用对称 `padding="same"` 偷看未来，推理无未来帧导致分布错位 | 改为严格左侧因果补零 $p_l^{\mathrm{left}}=(k_l-1)d_l$，右侧补 `0` |
| 验证集困惑度异常虚高，但训练损失骤降接近 `0` | 在 Softmax *之后*才将上三角置零，或漏加因果掩码 $-\infty$ | 在 Softmax 之前执行 `scores.masked_fill(mask, float("-inf"))` |
| GQA 推理输出乱码，但张量形状与显存占用完全正常 | 把 K/V 头用 `tile` 循环平铺（`[0,1,0,1]`）而非分组复制 | 改用 `repeat_interleave(g_gqa, dim=1)` 分组复制（`[0,0,1,1]`） |
| 流式语音进入第 2 块后长程上下文突然断片、复读首句 | 分块推理时将 RoPE 局部位置索引重置回 $m=0$，摧毁相对位移 $n-m$ | 维持全局单调递增位置索引，或滑窗淘汰后对缓存键统一反向平移 |

**60 秒 6 问口试通关自检（进入第 1 章前）**：

1. **吉布斯双概念区分**：吉布斯现象是频域硬截断导致时域 $\operatorname{sinc}$ 卷积与 $\approx 8.95\%$ 阶跃过冲；吉布斯不等式由 $\ln u \le u-1$ 导出 $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) \ge 0$。
2. **均匀量化 `6.02 dB/bit` 来源**：位深每加 $1\ \mathrm{bit}$，步长 $\Delta_{\mathrm{pcm}}$ 减半，噪声方差 $\Delta_{\mathrm{pcm}}^2/12$ 缩为 $1/4$，对应 $10\log_{10} 4 \approx 6.0206\ \mathrm{dB}$。
3. **Hann 窗 50% 与 75% 重叠差异**：平方窗含二倍频项 $\frac{1}{8}\cos 2\phi$；50% 重叠相位差 $2\pi$ 同相翻倍仅满足 NOLA，75% 重叠四相正负抵消恒得 $W_2[n]=1.5$ 满足 COLA。
4. **SEANet 深层核宽放大效应**：Mimi 第 10 层 `(k=3, s=1)` 的前置累计步长已达 $S_9=960$，故感受野增量 $2\times 960 = 1{,}920$ 点（$80.0\ \mathrm{ms}$）。
5. **因果掩码与 GQA 显存账**：$-\infty$ 必须加在 Softmax 之前以保归一且零未来梯度；从 $50\ \mathrm{Hz}$ MHA 切到 $12.5\ \mathrm{Hz}$ GQA-4 共降 $16\times$（$87.89 \to 5.49\ \mathrm{GiB}$）。
6. **1D RoPE 相对位置内积与流式分块边界**：因正交旋转满足 $\mathbf{R}_{\Theta, m}^\top \mathbf{R}_{\Theta, n} = \mathbf{R}_{\Theta, n-m}$ 且行列式为 $1$，内积只依赖相对距离 $n-m$ 且不改变点积方差；流式分块必须保持全局单调递增索引，不可每块归零。

</details>

<a name="sec-0-3-2"></a>

### 0.3.2 本章练习（4 道核心必做 + 4 道拓展折叠，共 E00-01 ～ E00-08）

以下 8 道零 GPU 练习全部采用与正文手算例不同的工程参数。正文直接展示 4 道核心必做题（覆盖量化分贝、稳定 Softmax、Mimi 感受野、因果注意力与 RoPE），其余 4 道拓展题收于下方折叠区。在仓库根目录推荐优先使用统一语义入口 `scripts/omni_lab.py` 逐题运行并查看分步追踪（也可直接调用 `chapter00_exercises`）：

```bash
.venv/bin/python scripts/omni_lab.py run ch00 --list
.venv/bin/python scripts/omni_lab.py run E00-07 --trace
```

<a id="e00-01"></a>

#### E00-01：宽动态语音下 12-bit 与 24-bit PCM 的有效信噪比及功率/幅值分贝换算

**题目**：设某段带轻声停顿的真实语音峰均比为 $\mathrm{CF}_{\mathrm{dB}} = 12.0\ \mathrm{dB}$。求 `12-bit` 与 `24-bit` 均匀 PCM 在满幅正弦标尺下的理论 SQNR 及该语音下的有效 SQNR，并对比功率放大 $4\times$ 与幅值放大 $4\times$ 的分贝增益。*先猜直觉：位深从 12 翻倍到 24，信噪比大约多出几十 dB？功率和幅值同放大 4 倍，谁涨的 dB 翻了一番？*

<details>
<summary>提示</summary>

满幅正弦基准套用式 (0-2)；宽动态真实语音的有效 SQNR 取决于峰均比偏移 $4.7712 - \mathrm{CF}_{\mathrm{dB}}$（其中 $4.7712 = 10\log_{10}(3) \approx 1.7609 + 3.0103$，即合并满幅正弦截距与正弦波峰因数）；分贝换算需区分功率量（$10\log_{10}$）与幅值量（$20\log_{10}$）。

</details>

<details>
<summary>关键一步</summary>

先写出位深每增加 $1\ \mathrm{bit}$ 带来的量化信噪比增量 $20\log_{10} 2 \approx 6.0206\ \mathrm{dB}$，以及真实语音相对满幅正弦的峰均比落差 $\Delta_{\mathrm{CF}} = 12.0 - 3.0103 = 8.9897\ \mathrm{dB}$；再分别代入 $B_{\mathrm{bit}} \in \{12, 24\}$ 与增益倍数 $4\times$。

</details>

<details>
<summary>最终答案</summary>

- **`12-bit` / `24-bit` SQNR**：`12-bit` 满幅正弦 **$74.0081\ \mathrm{dB}$**、有效语音 **$65.0184\ \mathrm{dB}$**；`24-bit` 满幅正弦 **$146.2553\ \mathrm{dB}$**、有效语音 **$137.2656\ \mathrm{dB}$**（差值精确为 **$72.2472\ \mathrm{dB}$**）。
- **分贝增益**：功率放大 $4\times \Rightarrow \mathbf{+6.0206\ \mathrm{dB}}$；幅值放大 $4\times \Rightarrow \mathbf{+12.0412\ \mathrm{dB}}$。

</details>

<a id="e00-02"></a>

#### E00-02：高温蒸馏 vs. 常温下的稳定 Softmax、`fp16` 防溢出平移与交叉熵重算

**题目**：区别于锚点手算 0-1，设大边距三分类 logits $\mathbf{z} = [4.0, 1.0, 0.0]^\top$，真实类别 $y = 0$。分别在常温 $T_{\mathrm{temp}} = 1.0$ 与知识蒸馏高温 $T_{\mathrm{temp}} = 2.0$ 下求预测概率 $\mathbf{p}$、交叉熵 $\mathcal{L}_{\mathrm{CE}}$ 与困惑度 $\mathrm{PPL}$，并验证整体平移 $+80.0$（直接取指数在 `float16` 下必溢出）后最大绝对误差为 `0.0`。*先猜直觉：温度翻倍把分布摊平后，第一名的概率会变高还是变低？整体加上 80 后概率会不会变？*

<details>
<summary>提示</summary>

为避免 `float16` 指数上溢，先减去最大分量 $m = \max_k z_k = 4.0$，再按温度 $T_{\mathrm{temp}}$ 缩放后计算归一化配分函数 $Z_T = \sum_k \exp((z_k - m)/T_{\mathrm{temp}})$。

</details>

<details>
<summary>关键一步</summary>

平移后向量为 $[0, -3, -4]^\top$：在 $T_{\mathrm{temp}} = 1.0$ 时配分函数 $Z_1 = 1 + e^{-3} + e^{-4} \approx 1.068103$；在 $T_{\mathrm{temp}} = 2.0$ 时缩放向量变为 $[0, -1.5, -2.0]^\top$，配分函数 $Z_2 = 1 + e^{-1.5} + e^{-2} \approx 1.358465$，且 $\mathcal{L}_{\mathrm{CE}} = \ln Z_T$（因 $z_y = m$）。

</details>

<details>
<summary>最终答案</summary>

- **常温 $T_{\mathrm{temp}} = 1.0$**：$\mathbf{p}_1 = [\mathbf{0.936240},\ 0.046613,\ 0.017148]^\top$，$\mathcal{L}_{\mathrm{CE}} = \mathbf{0.065884\ \mathrm{nats}}$，$\mathrm{PPL} = \mathbf{1.068103}$。
- **高温 $T_{\mathrm{temp}}=2$**：$\mathbf{p}_2=[0.736125,0.164252,0.099624]^\top$，交叉熵为 $0.306356\ \mathrm{nats}$，$\mathrm{PPL}=1/p_{2,0}\approx1.358465$。在 `float64` 下检验平移 $+80$ 最大绝对误差为 `0.0`；另用 `float16` 与 `float32` 分别累加 $70{,}000$ 个 `1`，`float16` 溢出而 `float32` 精确等于 $70{,}000$。

</details>

<a id="e00-07"></a>

#### E00-07：Mimi 编解码器进入注意力前的 25 Hz 十层 SEANet 真实感受野与 12.5 Hz 总步长

**题目**：Mimi（$f_s = 24\ \mathrm{kHz}$）在进入 8 层因果 Transformer 前包含完整的 **10 层因果 SEANet 卷积链** `[(7,1), (3,1), (8,4), (3,1), (10,5), (3,1), (12,6), (3,1), (16,8), (3,1)]`（$d_l=1$），经注意力后再过一层 `(4, 2)` 因果下采样至 $12.5\ \mathrm{Hz}$。求进入注意力前的累积步长 $S_{\mathrm{pre}}$、纯卷积感受野 $R_{\mathrm{pre}}$（点数与毫秒）及全链路总步长 $S_{\mathrm{tot}}$。*先猜直觉：第 10 层只是一个步长为 1、核宽为 3 的小卷积，它对感受野的贡献是大还是小？*

<details>
<summary>提示</summary>

不可漏算 `4` 个残差层 + `1` 个尾层共 `5` 个步长为 `1`、核宽为 `3` 的卷积层——它们虽不改变累积步长 $S$，却会按当时的 $2 S_{l-1}$ 大幅扩张感受野；注意力之后的 `(4, 2)` 层需单独计入总步长。

</details>

<details>
<summary>关键一步</summary>

10 层前置 SEANet 的步长乘积为 $S_{\mathrm{pre}} = 1\times 1\times 4\times 1\times 5\times 1\times 6\times 1\times 8\times 1 = 960$；逐层累加 $(k_l - 1)S_{l-1}$ 在第 9、10 层分别为 $560 + 15\times 120 = 2{,}360$ 与 $2{,}360 + 2\times 960 = 4{,}280$ 点。

</details>

<details>
<summary>最终答案</summary>

- **注意力前 10 层纯卷积链**：$S_{\mathrm{pre}} = \mathbf{960}$（前置帧率 **$25.0\ \mathrm{Hz}$**），$R_{\mathrm{pre}} = \mathbf{4{,}280}$ 点（**$178.3333\ \mathrm{ms}$** @ $24\ \mathrm{kHz}$）。
- **全链路总步长**：$S_{\mathrm{tot}} = 960 \times 2 = \mathbf{1{,}920}$（输出帧率 **$12.5\ \mathrm{Hz}$**，帧移 $80.0\ \mathrm{ms}$）。

</details>

<a id="e00-08"></a>

#### E00-08：非对称 $2\times 2$ 因果缩放点积注意力手算与 1D RoPE 相对位移不变性检验

**题目**：设 $d_h = 2$，查询 $\mathbf{Q} = \begin{bmatrix}1 & 1\\ 0 & 1\end{bmatrix}$、键 $\mathbf{K} = \mathbf{I}_2$、值 $\mathbf{V} = \begin{bmatrix}4 & 0\\ 0 & 8\end{bmatrix}$，求施加因果掩码后的注意力权重矩阵 $\mathbf{A}$ 与输出矩阵 $\mathbf{A}\mathbf{V}$。再取默认基频 $B_{\mathrm{rope}} = 10{,}000$，对四维向量 $\mathbf{a} = [1.0, 2.0, -1.0, 0.5]^\top, \mathbf{b} = [0.5, -1.5, 2.0, 1.0]^\top$ 验证 $\langle \mathbf{R}_0\mathbf{a}, \mathbf{R}_3\mathbf{b}\rangle = \langle \mathbf{R}_7\mathbf{a}, \mathbf{R}_{10}\mathbf{b}\rangle$。*先猜直觉：因为第 0 行只能看自己，不用按计算器能不能一眼报出输出矩阵的第 0 行？*

<details>
<summary>提示</summary>

因果掩码将上三角未来位置 $s > t$ 的打分置为 $-\infty$，使第 $0$ 行无需指数运算即可锁定权重；1D RoPE 利用正交旋转矩阵的群同态性质 $\mathbf{R}_m^\top \mathbf{R}_n = \mathbf{R}_{n-m}$。

</details>

<details>
<summary>关键一步</summary>

计算缩放打分矩阵 $\mathbf{Q}\mathbf{K}^\top / \sqrt{2}$：第 $0$ 行掩码后为 $[1/\sqrt{2}, -\infty]$；第 $1$ 行为 $[0, 1/\sqrt{2}]$，对应二元 Softmax 权重 $[1/(1+e^{1/\sqrt{2}}),\ e^{1/\sqrt{2}}/(1+e^{1/\sqrt{2}})]$，再右乘 $\mathbf{V} = \mathrm{diag}(4, 8)$。

</details>

<details>
<summary>最终答案</summary>

- **因果注意力**：权重 $\mathbf{A} \approx \begin{bmatrix}\mathbf{1.0} & \mathbf{0.0}\\ \mathbf{0.330238} & \mathbf{0.669762}\end{bmatrix}$，输出矩阵 $\approx \begin{bmatrix}\mathbf{4.0000} & \mathbf{0.0000}\\ \mathbf{1.3210} & \mathbf{5.3581}\end{bmatrix}$。
- **1D RoPE**：以 $10{,}000$ 为基数、按相邻坐标配对，两组位置相对位移均为 $3$，两平面分别转 $3$ 与 $0.03$ 弧度。第一对贡献 $-2.5\cos(3)+2.5\sin(3)$，第二对贡献 $-1.5\cos(0.03)+2\sin(0.03)$，相加得 **`1.388447211432`**，从 $(0,3)$ 平移至 $(7,10)$ 后内积精确不变。

</details>

<details>
<summary>扩展阅读：4 道拓展练习（E00-03 ～ E00-06：非对称 KL、WOLA 重建破裂、128 维梅尔投影与 DAC 感受野）</summary>

<a id="e00-03"></a>

#### E00-03：尖锐分布下前向与反向 KL 散度的不对称性量化

**题目**：设高置信真实分布 $\mathbf{p} = [0.90, 0.10]^\top$ 与平坦近似分布 $\mathbf{q} = [0.50, 0.50]^\top$，分别计算前向散度 $D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q})$ 与反向散度 $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p})$（单位 $\mathrm{nats}$）。

<details>
<summary>提示</summary>

按式 (0-6) 逐类展开 $\sum_i p_i \ln(p_i / q_i)$；注意对调 $\mathbf{p}, \mathbf{q}$ 时，求期望的概率权重与对数似然比分子分母会同时反转。

</details>

<details>
<summary>关键一步</summary>

列出两式的精确对数项：$D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = 0.9\ln(0.9/0.5) + 0.1\ln(0.1/0.5)$，而 $D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p}) = 0.5\ln(0.5/0.9) + 0.5\ln(0.5/0.1) = 0.5\ln(25/9)$。

</details>

<details>
<summary>最终答案</summary>

- **前向 KL**：$D_{\mathrm{KL}}(\mathbf{p}\parallel\mathbf{q}) = \mathbf{0.368064\ \mathrm{nats}}$。
- **反向 KL**：$D_{\mathrm{KL}}(\mathbf{q}\parallel\mathbf{p}) = \mathbf{0.510826\ \mathrm{nats}}$（反向散度显著大于前向散度）。

</details>

<a id="e00-04"></a>

#### E00-04：周期 Hann 窗 WOLA 在 60% 重叠（NOLA）与零重叠破裂下的重建对比

**题目**：取 $f_s=16000\ \mathrm{Hz}$，构造 1680 点信号 $x[n]=\sin(2\pi\,440n/f_s)+0.5\cos(2\pi\,1000n/f_s)$。采用 400 点周期 Hann 窗和 400 点 FFT。帧移 160 点时使用全段，帧移 400 点时只用前 1600 点以保留完整帧。两组各去掉首尾 400 点，比较剩余区间的平方窗和最小值和最大重建绝对误差。

<details>
<summary>提示</summary>

完美 WOLA 逆变换的充要条件是式 (0-8) 分母平方窗累加包络处处满足 NOLA（$W_2[n] > 0$），而非必须恒等于常数 COLA；重点检查周期 Hann 窗在帧起点 $m = 0$ 处的取值。

</details>

<details>
<summary>关键一步</summary>

周期 Hann 窗首点满足 $w_{\mathrm{Hann}}[0] = 0$：当 `hop_length = 160` 时相邻帧 $60\%$ 交叠补偿了零点，使内部 $W_2[n] > 0$；当 `hop_length = 400` 零重叠时，所有边界点 $n = 400k$ 仅由单帧覆盖，导致 $W_2[400k] = 0$ 不可逆抹零。

</details>

<details>
<summary>最终答案</summary>

- **帧移 160 点**：内部区间 $400\le n<1280$ 的平方窗和最小值为 `0.856762746`、最大值为 `1.018237254`，满足 NOLA，最大重建误差小于 $10^{-13}$。
- **帧移 400 点**：内部区间 $400\le n<1200$ 的接缝处 $W_2[400k]=0$，每 400 点恰含 11 个正弦周期与 25 个余弦周期使 $x[400k]=0.5$，重建将该点置零，最大绝对误差约为 `0.5`。

</details>

<a id="e00-05"></a>

#### E00-05：128 维对数梅尔投影的频率维压缩比与时间帧率守恒检验

**题目**：将上述 $16\ \mathrm{kHz}$ 波形经 $N_{\mathrm{fft}}=400, H=160$ 的功率 STFT 投影至现代大模型常用的 $B_{\mathrm{mel}} = 128$ 通道对数梅尔谱（如 Whisper-v3 / Qwen3-ASR 频带数），求单帧频点压缩比、输出矩阵形状与输出时间帧率。

<details>
<summary>提示</summary>

区分频率轴的线性子空间投影与时间轴的分帧步移：左乘梅尔滤波矩阵 $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times F}$ 仅压缩频率行数，不改变时间帧列数 $L$。

</details>

<details>
<summary>关键一步</summary>

由 $N_{\mathrm{fft}} = 400$ 得单边非负频点数 $F = 400/2 + 1 = 201$，由 $1{,}680$ 点信号在 $N_{\mathrm{win}}=400, H=160$ 下分帧数 $L = (1680 - 400)/160 + 1 = 9$。

</details>

<details>
<summary>最终答案</summary>

- **输出形状与频域压缩比**：矩阵形状 **`(128, 9)`**，单帧频点压缩比 $201 / 128 \approx \mathbf{1.5703\times}$。
- **时间帧率**：严格守恒为 $16000 / 160 = \mathbf{100.0\ \mathrm{Hz}}$（帧移 $10.0\ \mathrm{ms}$）。

</details>

<a id="e00-06"></a>

#### E00-06：递推音乐编解码器 DAC（44.1 kHz）五级步长骨架的帧率与感受野

**题目**：区别于正文 wav2vec 2.0 算例，给定高保真音频编解码器 **DAC `44.1 kHz`** 的五级一维因果下采样主干 `[(7, 1), (4, 2), (8, 4), (16, 8), (16, 8)]`（扩张率 $d_l = 1$）。用式 (0-10) 逐步递推总累积步长 $S_5$、潜空间帧率（$\mathrm{Hz}$）及主干卷积感受野 $R_5$（采样点数与毫秒数）。

<details>
<summary>提示</summary>

按式 (0-10) 从 $S_0 = 1, R_0 = 1$ 自底向上递推：注意每层感受野增量 $(k_l - 1) d_l S_{l-1}$ 必须乘**进入该层前**的旧累积步长 $S_{l-1}$，随后再更新 $S_l = S_{l-1} s_l$。

</details>

<details>
<summary>关键一步</summary>

前四级递推依次给出 $(R_1,S_1)=(7,1) \to (10,2) \to (24,8) \to (144,64)$；第五级 `(16, 8)` 的感受野增量为 $(16 - 1)\times 64 = 960$ 点，并由 $f_s / S_5$ 与 $R_5 / f_s$ 换算物理帧率与毫秒跨度。

</details>

<details>
<summary>最终答案</summary>

- **总步长与潜空间帧率**：$S_5 = \mathbf{512}$，帧率 $44100 / 512 = \mathbf{86.1328\ \mathrm{Hz}}$（帧移 $11.61\ \mathrm{ms}$）。
- **五级卷积感受野**：$R_5 = \mathbf{1{,}104}$ 采样点，折合 **$25.0340\ \mathrm{ms}$**。

</details>

</details>

---

> **本章如果只记住 3 件事 & 下一章阅读导航**：
>
> 1. **声音数字化的底线**：采样率高于最高频率两倍防高频折返混叠（式 `0-1`）；量化每多 1 bit 稳赚 `6.02 dB` 信噪比（式 `0-2`），分贝必须回线性域再求平均。
> 2. **序列压缩与因果底线**：对数梅尔谱丢相位、压频带（式 `0-9`），是不可逆单行道；流式卷积只在左侧补零、注意力必须在 Softmax 之前加 $-\infty$ 屏蔽未来（式 `0-10`、`0-11`），历史视野宽不等于等待未来延迟。
> 3. **长音频省显存的两把斧**：压低帧率配合分组共享键值头（GQA）把 1 小时显存压掉 `16×`；一维旋转位置编码（RoPE）让点积只认相对距离 $n - m$（式 `0-12`）。
> - **下一章怎么读**：带好这三把数学尺子进入[第 1 章（从波形到全模态智能）](01_problem-definition.md)，用一句话看懂五类语音系统，算清 6,000 倍速率鸿沟、六大架构范式与“语音税”。
