# 第 2 章 · 数字音频封装、时钟同步（ASRC）、流式 WOLA 与经典声学特征

🌐 **简体中文** ｜ [English](../chapters_en/02_audio-io-physics-classical-features.md)

> **阅读节奏**：精读 60 分钟 · 试听 6 分钟 · 互动微模拟器与 G01～G05 内核核验 20 分钟
>
> **工程排障快速导览**：若你已熟悉离散傅里叶变换，可重点精读 **PCM/WAV/FLAC/Opus/G.711 封装账本（§2.1）、双晶振 `50 ppm` 漂移与 WACD + PI-PLL + 三次 Farrow ASRC 闭环（§2.2）、离线 `center=True` 未来泄露与流式双环形缓冲 WOLA（§2.3）、Whisper / Kaldi / 声码器三大工业 Mel 契约对照与死带诊断（§2.4）、Levinson–Durbin $p=2$ 线性预测（§2.5）以及 YIN 与嘎吱音跳变（§2.6）**，约 30 分钟即可排清语音生产线最常见的隐形前端事故。

几乎每位将语音系统搬上真实生产线的工程师，都曾遭遇“离线测试神准、线上骤然崩盘”的怪象：同一套声学管线在实验室干净录音上表现优异，可一接入电话线路、廉价 USB 麦克风或第三方音频流，通话几分钟后回声对消彻底失锁、高频齿擦音被涂抹成气泡杂音、甚至识别输出满屏乱码。追根溯源，绝大多数事故并非出在下游识别或推理环节，而是潜伏在**声音进入后续计算之前的数字封装、硬件晶振时钟与经典信号处理层**。

本章严格恪守**纯物理与数字信号处理边界**，按声波从麦克风振膜走进特征矩阵的因果顺序，彻底掰碎七大硬核模块：数字音频封装与量化噪声；硬件病灶、时钟漂移与三次 Farrow 异步重采样（`G03`）；流式短时傅里叶变换与加权叠加重建（`G01`）；三大工业梅尔频谱契约与死带黑洞诊断（`G02`）；线性预测编码与正交倒谱特征（`G05`）；基频估计与异常发声态解剖（`G04`）；以及六段实盘真声多角度听诊与排障决策树。每一模块均按“物理直觉 → 极小纸笔手算例 → 零跳步推导 → 流式实现与失效边界”展开，五个核心算法均配有独立离线纯 NumPy 教学内核 [`codes/kernels/g01..g05_*.py`](../codes/kernels/README.md) 供即时验算。

---

<a name="sec-2-1"></a>

## 2.1 数字音频采样、量化噪声与封装容器解剖

声波进入计算机必须依次完成四道手续：时间离散化（采样）、幅度离散化（量化）、字节流封装（容器与压缩编解码）以及采样率统一（重采样）。这四步中的任意一处实现失误，都会把不可逆的物理失真永久写进数据底稿。

<a name="sec-2-1-1"></a>

### 2.1.1 采样定理、奈奎斯特混叠折返与吉布斯过冲

麦克风输出的电压波形 $x(t)$ 在时间上连续，模数转换器（ADC）每隔固定周期 $T_s = 1 / f_s$ 截取一次瞬时幅值，得到离散序列 $x[n] = x(n T_s)$。由正弦函数的周期性可知，频率每相差一个采样率 $f_s$，相邻采样点的相位差恰好转满一整圈 $2\pi$，采样数值逐点重合。一旦原始声波含有超过折叠频率（奈奎斯特频率）$f_{\mathrm{nyq}} = f_s / 2$ 的高频分量，就会在离散域折返回低频区，伪装成根本不存在的假频率，引发不可逆的**频谱混叠（Aliasing）**：

$$
\begin{aligned}
f_s &> 2 f_{\max}, \\
f_{\mathrm{alias}}(f)
&= \left\lvert f - f_s \cdot
   \operatorname{round}\!\left(\frac{f}{f_s}\right) \right\rvert
\end{aligned}
\tag{2-1}
$$

其中 $f_s$ 是采样率（单位 $\mathrm{Hz}$），$f_{\max}$ 是信号最高频率，$f$ 是待考察正弦成分的真实频率，$\operatorname{round}(\cdot)$ 表示四舍五入至最近整数，$f_{\mathrm{alias}}(f) \in [0, f_s / 2]$ 是混叠后的假频率。条件必须严格大于 $2 f_{\max}$：恰好踩在 $f = f_s / 2$ 的正弦波满足 $\sin(\pi n) = 0$，整段能量会在采样瞬间归零。

> **15 秒手算（电话窄带齿擦音混叠折返）**：设采样率 $f_s = 8\ \mathrm{kHz}$（奈奎斯特线 `4 kHz`），若未经抗混叠低通滤波直接采样人类清脆齿擦音中的 $f = 6.5\ \mathrm{kHz}$ 分量，先算 $6.5 / 8 = 0.8125$ 四舍五入为 `1`，代入式 `(2-1)` 得 $f_{\mathrm{alias}} = \lvert 6.5 - 8 \times 1 \rvert = \mathbf{1.5\ \mathrm{kHz}}$——高频摩擦声被永久折返成 `1.5 kHz` 刺耳怪音，后续任何算法都无法复原。

降采样前必须串联抗混叠低通滤波器。然而该滤波器在频域上也不能做成“垂直一刀切”的理想砖墙：频域硬截断等价于时域与衰减缓慢的 $\operatorname{sinc}$ 脉冲做卷积，遇到 `/p/, /t/, /k/` 等陡峭爆破音阶跃时，波形边缘恒定甩出约 **`8.95%`** 的振铃过冲（**吉布斯现象**，源于 $\operatorname{Si}(\pi)/\pi - 1/2 \approx 0.0895$）。工程重采样器均在 $0.45 f_s \to 0.50 f_s$ 预留平滑过渡带，在阻带衰减与时域振铃之间取得平衡。

![图1 奈奎斯特欠采样时域混叠折返与均匀 PCM 位深信噪比对比](../figures/fig01_ch00_sampling_aliasing.png)

图 1 左栏展示了高频正弦波与低频假象如何在欠采样节点上逐点重合，右栏则直观呈现了均匀量化位深每增加 `1 bit`、信噪比线性抬升约 `6 dB` 的物理规律。运行 `.venv/bin/python scripts/omni_lab.py toy 01` 可亲耳检验中文口语跳过抗混叠滤波直接 `4×` 抽点后的混叠怪音。

<a name="sec-2-1-2"></a>

### 2.1.2 均匀 PCM 量化噪声零跳步推导、`S16LE` 除数与补码回绕

时间离散之后，模数转换器把连续电压范围 $[-A_{\max}, +A_{\max}]$ 均匀切分为 $2^{B_{\mathrm{bit}}}$ 级整数台阶，记作**脉冲编码调制（PCM）**，相邻台阶间距为 $\Delta_{\mathrm{pcm}} = 2 A_{\max} / 2^{B_{\mathrm{bit}}}$。在未削波过载且位深足够大（$B_{\mathrm{bit}} \ge 6$）时，四舍五入量化误差 $e = \hat{x} - x$ 在 $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$ 上近似均匀分布，概率密度为 $p(e) = 1 / \Delta_{\mathrm{pcm}}$。由此零跳步积分求得量化噪声方差 $\sigma_e^2$，并与满量程正弦波平均功率 $P_s = A_{\max}^2 / 2$ 作比，推出经典的**信号量化噪声比（SQNR）**：

$$
\begin{aligned}
\sigma_e^2 &= \int_{-\Delta_{\mathrm{pcm}}/2}^{+\Delta_{\mathrm{pcm}}/2} \frac{e^2}{\Delta_{\mathrm{pcm}}}\,\mathrm{d}e
            = \frac{\Delta_{\mathrm{pcm}}^2}{12}
            = \frac{A_{\max}^2}{3 \cdot 2^{2 B_{\mathrm{bit}}}}, \\
\mathrm{SQNR}_{\mathrm{dB}}
&= 10\log_{10}\!\left(\frac{P_s}{\sigma_e^2}\right)
 = 10\log_{10}\!\left(\frac{3}{2} \cdot 2^{2 B_{\mathrm{bit}}}\right)
 = 20\log_{10}(2)\,B_{\mathrm{bit}} + 10\log_{10}(1.5) \\
&\approx 6.02\,B_{\mathrm{bit}} + 1.76
\end{aligned}
\tag{2-2}
$$

其中 $B_{\mathrm{bit}}$ 是量化位深（单位 `bit`），$P_s$ 是满幅正弦波功率，$\sigma_e^2$ 是量化噪声方差，$\mathrm{SQNR}_{\mathrm{dB}}$ 是分贝信噪比。由于自然语音的**波峰因数（Crest Factor）** $\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}(A_{\mathrm{peak}} / A_{\mathrm{rms}})$ 常达 `12～18 dB`（远高于正弦波的 `3.01 dB`），真实 `16-bit` 语音的实测有效动态通常比理论上限 `98.08 dB` 低 `9～15 dB`。音频功率与振幅的分贝换算遵循：

$$
\mathrm{SNR}_{\mathrm{dB}}
= 10\log_{10}\!\left(\frac{P_{\mathrm{signal}}}{P_{\mathrm{noise}}}\right)
= 20\log_{10}\!\left(\frac{A_{\mathrm{rms,sig}}}{A_{\mathrm{rms,noise}}}\right)
\tag{2-3}
$$

其中 $P_{\mathrm{signal}}, P_{\mathrm{noise}}$ 是信号与噪声平均功率，$A_{\mathrm{rms,sig}}, A_{\mathrm{rms,noise}}$ 是均方根振幅。心算锚点：功率翻 `2` 倍约 `+3 dB`、翻 `10` 倍是 `+10 dB`、翻 `100` 倍是 `+20 dB`。

工程中裸 PCM 最常见的两种内存布局是小端 16 位有符号整数 **`S16LE`**（`int16`，范围 `[-32768, +32767]`）与小端 32 位浮点 **`F32LE`**（`float32`，标称范围 `[-1.0, +1.0]`）。两者转换潜伏着两道高频算术陷阱：

- **非对称除数 `32768.0`**：`int16` 负半轴比正半轴多出一个刻度。规范写法是 `x_f32 = x_i16.astype(np.float32) / 32768.0`，映射至 `[-1.0, +0.99996948]` 严格不越界；若误除以 `32767.0`，负满幅 `-32768` 会越界为 **`-1.0000305`**，在严格校验 `[-1, 1]` 的声卡或编码器中触发截断异常。反向写回 `S16LE` 时须先 `np.clip(x, -1.0, 1.0)` 再按 `np.round(x * 32767.0)` 截断到 `[-32768, 32767]`。
- **补码整数回绕（Wrap-Around）**：在无饱和保护的 `int16` 数组上直接做加法混音，正满幅 `+32767`（二进制 `0111_1111_1111_1111`）只要再加 `1`，立刻翻转为 `1000_0000_0000_0000` 即 **`-32768`**！原本平滑的波峰瞬间产生幅度 `65,535` 的垂直断崖，炸出刺耳宽频脉冲。因此全部混音、滤波与增益缩放必须留在 `F32LE` 或 `float64` 域执行。

![图168 教学图示：声波均匀量化台阶、±Δ/2 锯齿误差与过载削波对比](../figures/svg/svg_ch00_quant_clipping.svg)

图 168 对照了正常量化的有界锯齿误差与硬削波的平台截断：前者能量均匀可控，后者在平台尖角处激发密集奇次谐波。

<a name="sec-2-1-3"></a>

### 2.1.3 容器解剖与编解码延迟账本（WAV / FLAC / Opus / MP3 / G.711）

生产音频极少以裸 PCM 传输，而须封装于容器或压缩码流中。下面逐一解剖五大工业格式：

- **WAV 容器的 `RIFF` 分块结构**：WAV 由 `4` 字节块标识（FourCC）加 `4` 字节小端长度加数据载荷顺序拼接而成。仅当文件只含 `RIFF + fmt  + data` 时，数据区才碰巧从第 `44` 字节开始；专业录音工具与 FFmpeg 常在 `fmt ` 与 `data` 之间插入 `LIST`（元信息）、`JUNK`（对齐填充）或 `fact` 块，头长轻松超过 `78～256` 字节。硬跳 `44` 字节会把文本标签当 PCM 读入，在句首炸出满幅白噪并导致整段时间戳前移。工程代码必须用标准解析器逐块扫描直到命中 `data` 块。
- **FLAC 无损压缩**：通过逐帧线性预测（详见 §2.5）拟合语音短时相关性，仅对微小残差施加 **Rice 熵编码**，可将 `16 kHz` 语音无损压至原 WAV 体积的 **`35%～55%`**，是离线语料归档首选；但其典型块长高达 `4,096` 样点（`16 kHz` 下 `256 ms`），不适合超低延迟双向流式通话。
- **Opus（IETF RFC 6716）**：现代 WebRTC 实时语音的绝对主力。它在单一码流内融合了擅长低码率语音线性预测的 **SILK** 与擅长宽带音乐瞬态的 **CELT** 两套引擎，支持 **`2.5 / 5 / 10 / 20 / 40 / 60 ms`** 六档帧长（通话默认 `20 ms` 帧加 `2.5～6.5 ms` 编码前瞻，固有算法延迟仅 **`22.5～26.5 ms`**）。特别注意三条工程铁律：① **Opus 内部时间戳时钟强制锁定 `48 kHz`**，哪怕输入是 `16 kHz` 语音，解码默认也会以 `48 kHz` 输出，送入 `16 kHz` 前端前必须做抗混叠重采样；② 开启 **DTX（不连续传输）** 时，静音段仅发极低频舒适噪声描述包，可省 `70%` 以上带宽，但解包端须维持时钟计数防时间戳断档；③ 开启带内 **FEC（前向纠错）** 会把上一帧的低码率备份塞进下一帧载荷，允许接收端在丢单包时平滑恢复，代价是额外引入 1 帧（`20 ms`）缓冲。
- **MP3（MPEG-1 Layer III）**：基于 32 频带多相滤波器与修正离散余弦变换（MDCT），天然存在 **`25～50 ms`** 帧缓冲与首端编码器填充静音（典型 `576～1,152` 样点）。若对齐语料混用 MP3 与 WAV 而未按 `LAME/Xing` 头扣除填充，词边界会整体漂移 `2～5` 帧。
- **G.711（ITU-T $\mu$-law / A-law）**：传统电话网（PSTN）与 SIP 呼叫中心存量标准，固定 **`8 kHz`、`8-bit`、`64 kbps`**，模拟滤波器将通带截断在 **`300～3,400 Hz`**。它逐样本无缓冲压扩，算法延迟仅单样点 **`0.125 ms`**。为用 `8 bit` 兼顾小音量清晰度与大音量动态，北美与日本通用的 $\mu$-law（$\mu = 255$）对归一化样本 $x \in [-1, 1]$ 施加对数压扩：

$$
y_{\mu}(x) = \operatorname{sgn}(x)\,\frac{\ln\!\left(1 + \mu \lvert x \rvert\right)}{\ln(1 + \mu)}, \qquad \mu = 255
\tag{2-4}
$$

其中 $\operatorname{sgn}(x)$ 为符号函数。小手算验证压扩增益：当极轻声样点 $x = 0.01$ 输入时，线性量化仅占总动态的 `1%`，而代入式 `(2-4)` 得 $y_{\mu}(0.01) = \ln(3.55) / \ln(256) \approx \mathbf{0.2285}$——微小声音被放大了近 **`23×`**，分配到远多于线性量化的刻度位；代价则是彻底切除了 `3,400 Hz` 以上高频清擦音与 `300 Hz` 以下低基频（详见 §2.4.3 通道黑洞测算）。

| 音频格式 | 压缩性质与内核 | 典型采样率与码率 | 固有算法延迟 | 实时流式适用性 | 高频工程失效边界 |
|---|---|---|---|---|---|
| **WAV (`S16LE`/`F32LE`)** | 无压缩裸采样 | 任意；`16k/16b = 256 kbps` | `0 ms`（逐样本） | 内网与本地 | 硬跳 `44 B` 误把 `LIST/JUNK` 当音频 |
| **FLAC** | 无损（LPC + Rice） | 任意；约 `90～140 kbps` | 块级（`100～256 ms`） | 仅宜离线归档 | 大块长不适合超低延迟实时交互 |
| **Opus（RFC 6716）** | 有损（SILK + CELT） | 内部锁 `48 kHz`；`16～64 kbps` | **`22.5～26.5 ms`** | **WebRTC 首选** | 忘做 `48→16 kHz` 重采样；开启 FEC 多加 1 帧缓冲 |
| **MP3** | 有损（MDCT） | `16～48 kHz`；`64～320 kbps` | **`25～50 ms`**（含填充） | 不宜实时交互 | 首端静音填充破坏帧级时间戳对齐 |
| **G.711（$\mu$/A-law）** | 对数压扩有损 | 固定 `8 kHz`；`64 kbps` | **`0.125 ms`**（1 样点） | 传统电话/SIP | `300～3,400 Hz` 窄带击穿 16k 梅尔前端 |

<a name="sec-2-1-4"></a>

### 2.1.4 四大重采样库避坑表

将 `48 kHz`（Opus / 声卡默认）或 `8 kHz`（电话）转换为 `16 kHz / 24 kHz` 时，重采样滤波器直接决定混叠底噪与跨块无缝性：

| 重采样库与接口 | 核心算法与默认配置 | 相位与抗混叠特性 | 流式状态支持 | 避坑建议 |
|---|---|---|---|---|
| **`soxr` (`soxr.resample`)** | SIMD 加速多相 FIR（默认 `HQ`） | 线性相位，阻带衰减 `> 120 dB` | 支持 `ResampleStream` | 速度与精度双优；流式管线务必复用 `ResampleStream` 防块缝咔嗒声 |
| **`scipy.signal.resample_poly`** | 整数比有理数多相 FIR（Kaiser 窗） | 线性相位，无周期边界振铃 | 离线批处理 | 优于频域 `scipy.signal.resample`（FFT 周期延拓会在首尾炸出振铃） |
| **`torchaudio.functional.resample`** | 原生多相 `sinc`（默认宽 `6`） | 支持批量加速 | 无内置跨块状态 | 默认 `lowpass_filter_width=6` 过渡带偏宽，离线清洗宜调至 `16～64` |
| **`librosa.resample`** | 新版默认走 `soxr_hq` | 高精度抗混叠 | 离线整句处理 | 禁用 `wav[::3]` 切片抽点替代抗混叠重采样 |

---

<a name="sec-2-2"></a>

## 2.2 硬件采集病灶、双晶振时钟漂移（SRO）与三次 Farrow 异步重采样（`G03`）

解开容器与采样率之后，真实设备采集链路又在声波上叠加了五类硬物理失真。实验室语料多出自消声棚与同步时钟专业声卡，而真实用户面对的是笔记本阵列麦、廉价 USB 外接麦、系统默认音效与硬墙混响房间。

![图 2-1：真实采集链路五大硬件物理病灶与双晶振采样率偏移机理](../figures/svg/svg_v3_v1_01_hardware_pathologies.svg)

图 2-1 串起了麦克风采集到前端同步的五道失真源：前四类扭曲单路波形幅度与包络，第五类（双晶振独立振荡造成的采样率偏移 SRO）则会悄无声息地把两路参考时钟彻底撕裂。

<a name="sec-2-2-1"></a>

### 2.2.1 前四大硬件病灶：AGC 泵吸、硬削波奇次谐波、去直流高通与 4 抽头 RIR 卷积

**病灶一：操作系统自动增益（OS AGC）泵吸效应**。当用户停顿静默时，系统或浏览器默认 AGC 会在数百毫秒内把底噪拉高 `20～30 dB`，空调风声瞬间轰鸣；用户开口吐出首个音节时来不及回退先撞出削波，随后急剧压低增益把句尾按瘪。这种周期性底噪呼吸浪会直接击垮固定能量语音活动检测（详见第 4 章）。生产前端须显式关闭系统级 `autoGainControl`，改用慢时间常数可控响度规整。

**病灶二：前置放大硬削波与三阶奇次谐波推导**。当电压撞破模数转换上限 $\pm 1.0$ 时波峰被砍平。因对称截断是**奇函数** $g(-u) = -g(u)$，单频正弦波会裂变出无穷多**奇次谐波**（$3f, 5f, 7f, \dots$）。用三阶软饱和近似 $g(u) = u - \frac{1}{3} u^3$ 代入恒等式 $\sin^3\theta = \frac{3}{4}\sin\theta - \frac{1}{4}\sin(3\theta)$：

$$
\begin{aligned}
g(A\sin\omega t)
&= A\sin\omega t - \frac{A^3}{3}\left(\frac{3}{4}\sin\omega t - \frac{1}{4}\sin 3\omega t\right) \\
&= \left(A - \frac{A^3}{4}\right)\sin\omega t + \frac{A^3}{12}\sin 3\omega t
\end{aligned}
\tag{2-5}
$$

其中 $A$ 是输入幅值，$\omega = 2\pi f$ 是角频率。当驱动到 $A = 1$ 时，基波跌至 `0.75`，同时在 $3f$ 处凭空生出幅值 $1/12 \approx 0.0833$ 的三倍频失真（功率比 `-19.1 dB`）；在强硬削波极限下，一条 `300 Hz` 基频会在 `900 / 1,500 / 2,100 / 2,700 Hz` 泼洒大量杂散能量（§2.7 实盘样本 [rb_t0_08.ogg](../assets/audio/real_bench/part1/rb_t0_08.ogg) 实测高频能量占比暴涨 `2.49×`）。

**病灶三：直流（DC）偏置与一阶高通去直流滤波**。偏置电路漏电会在波形上叠加非零常数偏移 $c$，它虽不可闻，却会在频谱零频点 $k = 0$ 处拉出巨峰并通过窗主瓣向低频泄漏。标准前端在分帧前串联一阶 IIR 高通滤波器：

$$
y[n] = x[n] - x[n-1] + \alpha_{\mathrm{dc}}\, y[n-1], \qquad f_c \approx \frac{(1 - \alpha_{\mathrm{dc}}) f_s}{2\pi}
\tag{2-6}
$$

其中 $\alpha_{\mathrm{dc}} \in [0.99, 0.999]$。当输入为恒定直流 $x[n] \equiv c$ 时差分项归零、稳态输出 $y[\infty] = 0$；在 `16 kHz` 下取 $\alpha_{\mathrm{dc}} = 0.995$，`-3 dB` 截止频率仅 **`12.7 Hz`**，彻底清零直流而无损 `60 Hz` 以上男声基频。

**病灶四：房间脉冲响应（RIR）与 4 抽头卷积手算**。室内麦克风录到的混响声是干声 $x[n]$ 与房间多径反射序列（**房间脉冲响应 RIR**）$h[m]$ 的线性离散卷积，每个延迟加权节点 $h[m]$ 称为一个**抽头（Tap）**：

$$
y[n] = (x * h)[n] = \sum_{m=0}^{M-1} h[m]\, x[n - m]
\tag{2-7}
$$

其中 $x[n]$ 是无混响干声，$h[m]$ 是长为 $M$ 的有限房间脉冲响应系数，$y[n]$ 是麦克风录到的含混响离散信号。

> **15 秒手算（4 抽头 RIR 卷积）**：设干声 $x = [4, 1, 0, 0]$、房间响应 $h = [1,\; 0.5,\; 0.25,\; 0]$。逐拍计算（越界补零）：$y[0] = 1 \times 4 = \mathbf{4.0}$；$y[1] = 1 \times 1 + 0.5 \times 4 = \mathbf{3.0}$；$y[2] = 0 + 0.5 \times 1 + 0.25 \times 4 = \mathbf{1.5}$；$y[3] = 0.25 \times 1 = \mathbf{0.25}$；$n \ge 4$ 归零。两拍干声 `[4, 1]` 被拖尾涂抹为 `[4.0, 3.0, 1.5, 0.25]`。真实会议室混响时间 `RT60` 达 `300～800 ms`，对应 `16 kHz` 下 `4,800～12,800` 抽头。

<a name="sec-2-2-2"></a>

### 2.2.2 第五大病灶：为何 `50 ppm` 晶振漂移会在 10 分钟内击垮回声消除？

普通电脑或会议终端上，扬声器数模转换（DAC）与 USB 麦克风模数转换（ADC）常由两颗独立石英晶振驱动。受温漂与制造公差影响，两颗标称同为 `48,000 Hz` 的晶振之间天然存在 `±20～100 ppm` 的微小频偏，称为**采样率偏移（SRO）**。时间一长，两路流的相对采样点差值线性单调累积：

$$
\begin{aligned}
\varepsilon_{\mathrm{sro}} &= \frac{f_{s,\mathrm{act}} - f_{s,\mathrm{nom}}}{f_{s,\mathrm{nom}}},
\qquad \mathrm{SRO}_{\mathrm{ppm}} = 10^6\,\varepsilon_{\mathrm{sro}}, \\
\Delta N(D) &= \varepsilon_{\mathrm{sro}}\, f_{s,\mathrm{nom}}\, D,
\qquad \Delta t(D) = \varepsilon_{\mathrm{sro}}\, D,
\qquad \Delta L_{\mathrm{tap}}(D) = \Delta t(D)\cdot f_{s,\mathrm{proc}}
\end{aligned}
\tag{2-8}
$$

其中 $f_{s,\mathrm{nom}}$ 是名义参考采样率，$f_{s,\mathrm{act}}$ 是实际采集采样率，$D$ 是连续通话时长（单位 `s`），$\Delta N(D)$ 是累计漂移采样点数，$\Delta t(D)$ 是累计时间漂移，$\Delta L_{\mathrm{tap}}(D)$ 是折算至下游工作采样率 $f_{s,\mathrm{proc}}$ 上的抽头位移。

> **15 秒手算（`50 ppm` 10 分钟崩溃账对比 `G03` `62.5 ppm` 3 分钟账）**：
>
> - **`50 ppm` 连续通话 10 分钟（$D = 600\ \mathrm{s}$）**：时间漂移 $\Delta t = 50 \times 10^{-6} \times 600 = \mathbf{30.00\ \mathrm{ms}}$！在 `48 kHz` 原始域累计错位 **`1,440` 个样点**，折算到 `16 kHz` 回声消除模块（详见第 3 章）高达 **`480` 个抽头**！而端侧回声消除自适应滤波窗常仅设 `128～256` 抽头（`8～16 ms`），主反射峰整条滑出滤波器视野，回声消除在 10 分钟内彻底崩溃并引发剧烈啸叫或自打断。
> - **`G03` 内核基准（`48,000 Hz` 对比 `48,003 Hz`，即 `62.5 ppm`）**：通话仅 `3 min`（`180 s`）即漂移 **`540.0` 点**（`11.25 ms`、`16 kHz` 下 **`180.0` 抽头**）。运行 [`codes/kernels/g03_sro_clock_drift.py`](../codes/kernels/g03_sro_clock_drift.py) 实测：即便在第 `10 s`（仅错位 `30` 点），未补偿的回声返回损耗增强（ERLE，详见第 3 章）已跌至 **`-4.29 dB`**，经异步重采样补偿后立刻回升至 **`+58.18 dB`**，挽回 **`+62.47 dB`** 抑制增益！

<a name="sec-2-2-3"></a>

### 2.2.3 完整闭环同步链：WACD 相位盲估 + PI-PLL 环路滤波 + 三次 Farrow ASRC

生产级时钟同步不能靠人工预设已知频偏，而必须构建“**在线盲估计 SRO（WACD）→ 环路平滑跟踪（PI-PLL）→ 连续可变分数延迟插值（三次 Farrow ASRC）**”的全自动闭环：

```mermaid
flowchart LR
    Ref["远端参考流 x_ref(n)\n名义时钟 48000 Hz"] --> WACD["WACD 相位漂移估计\n跨块互功率谱斜率求微小时移"]
    Mic["麦克风采集流 x_mic(n)\n偏移时钟 48000*(1+eps) Hz"] --> Farrow["三次 Farrow 多项式插值\n4 抽头霍纳求值对齐名义网格"]
    Farrow --> Out["同步对齐输出 x_hat(n)\n稳态零抽头漂移"]
    Out --> WACD
    WACD -->|"相位误差 e[m]"| PLL["PI-PLL 环路滤波器\n比例跟踪相偏 + 积分消除频偏静差"]
    PLL -->|"分数步长增量 du[m]"| NCO["相位累加器 NCO\n拆分整数索引 k 与小数 mu in [0,1)"]
    NCO -->|"k 与 mu"| Farrow
```

**第一步：WACD（加权平均互相关相位漂移估计）**。设相隔 $B$ 帧的两个分析块中，参考流与重采样后采集流的单边频域互功率谱为 $P_{xy}[k, m] = X_{\mathrm{ref}}[k, m]\,\hat{X}^*[k, m]$。若采集流相对参考流存在微小分数采样率偏移 $\delta_{\mathrm{sro}}$，经过时间跨度 $B H$ 样点后，第 $k$ 频点的跨块互谱相位差线性正比于频率 $k$：$\angle\!\left(P_{xy}[k, m]\,P_{xy}^*[k, m - B]\right) \approx -\frac{2\pi k}{N_{\mathrm{fft}}}\,(\delta_{\mathrm{sro}} B H)$。利用各频点相干功率作权重做加权平均（WACD），即可稳健滤除噪声频点并输出瞬时漂移误差：

$$
\begin{aligned}
\Phi_m[k] &= P_{xy}[k, m]\, P_{xy}^*[k, m - B], \\
e[m] &= -\frac{N_{\mathrm{fft}}}{2\pi B H}\cdot
        \frac{\sum_{k=k_{\min}}^{k_{\max}} w_k\, k\, \angle\Phi_m[k]}{\sum_{k=k_{\min}}^{k_{\max}} w_k\, k^2}
\end{aligned}
\tag{2-9}
$$

其中 $w_k = \lvert \Phi_m[k] \rvert$ 是频点幅度权重（聚焦高信噪比语音频带 $k_{\min} \dots k_{\max}$），$\angle\Phi_m[k] \in (-\pi, \pi]$ 是跨块相位增量，$e[m]$ 是当前块估计出的残余相对采样率误差。

**第二步：PI-PLL（比例-积分锁相环路滤波器）**。单块 WACD 估计易受双讲或突发瞬态抖动干扰，直接驱动重采样会产生音高颤音。引入二阶 **PI 锁相环**，用比例支路 $K_p$ 快速拉回瞬时相偏、用积分支路 $K_i$ 锁定恒定晶振频偏的稳态零静差，驱动数控振荡器（NCO）逐样点更新采样指针 $u_n$：

$$
\begin{aligned}
I[m] &= I[m - 1] + K_i\, e[m], \\
\hat{\varepsilon}[m] &= K_p\, e[m] + I[m], \\
u_n &= u_{n - 1} + \left(1 + \hat{\varepsilon}[m]\right), \qquad k_0 = \lfloor u_n \rfloor, \qquad \mu_n = u_n - k_0 \in [0, 1)
\end{aligned}
\tag{2-10}
$$

其中 $K_p, K_i > 0$ 为环路阻尼与自然频率决定的增益系数（典型取过阻尼配置防音调过冲），$k_0$ 与 $\mu_n$ 分别是每一输出名义时刻 $n$ 在输入环形缓存中对应的整数基索引与连续可变小数延迟。

**第三步：三次 Farrow 多项式插值 ASRC**。分段线性插值虽轻（见 `g03` 基准），但在接近奈奎斯特频带时存在较明显的高频滚降。**Farrow 结构**的精妙之处在于：无需随小数延迟 $\mu_n$ 实时重算滤波器表，而是固定用 4 个相邻样点 $[x[k_0 - 1],\; x[k_0],\; x[k_0 + 1],\; x[k_0 + 2]]$ 经一组常数系数矩阵线性组合出三次拉格朗日多项式系数 $c_0, c_1, c_2, c_3$，再用霍纳法则仅花 `3` 次乘法算出任意分数位置 $\mu \in [0, 1)$ 的插值结果：

$$
\begin{aligned}
\begin{bmatrix} c_0 \\ c_1 \\ c_2 \\ c_3 \end{bmatrix}
&=
\begin{bmatrix}
0 & 1 & 0 & 0 \\
-\frac{1}{3} & -\frac{1}{2} & 1 & -\frac{1}{6} \\
\frac{1}{2} & -1 & \frac{1}{2} & 0 \\
-\frac{1}{6} & \frac{1}{2} & -\frac{1}{2} & \frac{1}{6}
\end{bmatrix}
\begin{bmatrix} x[k_0 - 1] \\ x[k_0] \\ x[k_0 + 1] \\ x[k_0 + 2] \end{bmatrix}, \\[6pt]
\hat{x}[n] &= c_0 + c_1 \mu + c_2 \mu^2 + c_3 \mu^3
            = \left(\left(c_3 \mu + c_2\right)\mu + c_1\right)\mu + c_0
\end{aligned}
\tag{2-11}
$$

其中 $\mu \in [0, 1)$ 是相对 $k_0$ 的小数步进偏移。验证两端点退化：当 $\mu = 0$ 时 $\hat{x} = c_0 = x[k_0]$；当 $\mu = 1$ 时 $c_0 + c_1 + c_2 + c_3 = 0 \cdot x[k_0-1] + 0 \cdot x[k_0] + 1 \cdot x[k_0+1] + 0 \cdot x[k_0+2] = x[k_0 + 1]$，严格穿过全部 4 个已知采样节点！

> **30 秒纸笔手算（三次 Farrow 4 抽头对比分段线性插值）**：设某波峰附近的 4 个连续采样点为 $x[-1] = 0,\; x[0] = 6,\; x[1] = 12,\; x[2] = 6$，求中点 $\mu = 0.5$ 处的重采样值。
>
> - 代入式 `(2-11)` 矩阵逐行心算：
>   - $c_0 = 6$；
>   - $c_1 = -\frac{1}{3}(0) - \frac{1}{2}(6) + 1(12) - \frac{1}{6}(6) = -3 + 12 - 1 = \mathbf{8}$；
>   - $c_2 = \frac{1}{2}(0) - 1(6) + \frac{1}{2}(12) = \mathbf{0}$；
>   - $c_3 = -\frac{1}{6}(0) + \frac{1}{2}(6) - \frac{1}{2}(12) + \frac{1}{6}(6) = 3 - 6 + 1 = \mathbf{-2}$；
> - 霍纳法则求值：$\hat{x}(0.5) = ((-2 \times 0.5 + 0)\times 0.5 + 8)\times 0.5 + 6 = (-0.5 + 8)\times 0.5 + 6 = 3.75 + 6 = \mathbf{9.75}$。
> - 对比分段线性插值 $\hat{x}_{\mathrm{lin}}(0.5) = 0.5 \times 6 + 0.5 \times 12 = \mathbf{9.0}$：三次 Farrow 顺应四点曲率把中点自然抬高了 `0.75`，大幅缓解线性插值在波峰处削顶造成的高频衰减。

**失效边界**：若远端参考流长期静音（$P_{xy} \approx 0$），WACD 失去互相关激励，此时必须冻结 PI-PLL 的积分器维持上一稳态频偏估值 $\hat{\varepsilon}$，否则噪声随机相位会把环路拉偏发散；此外三次 Farrow 在 $f > 0.35 f_s$ 处仍有数分贝衰减，高保真音乐母带须升至 6～8 抽头多相 Farrow 结构。

---

<a name="sec-2-3"></a>

## 2.3 流式短时傅里叶变换（STFT）与 WOLA 完美重建（`G01`）

完成封装、重采样与时钟对齐后，一维时域波形仍不直观：单个瞬时采样值看不出音高与共振峰。将一维声波展开为“哪一时刻、在哪个频率、有多少幅值与相位”的二维时频矩阵，依靠**短时傅里叶变换（STFT）**；而将修改后的频谱无缝还原回时域波形，则依靠**加权重叠相加（WOLA）**。

<a name="sec-2-3-1"></a>

### 2.3.1 复数相量、4 点 DFT 手算与 Gabor 时频不确定性

傅里叶变换之所以采用复指数 $e^{-\mathrm{j}\theta} = \cos\theta - \mathrm{j}\sin\theta$，是因为单把余弦尺在声波平移四分之一周期时会内积归零失明；余弦实部与负正弦虚部组成二维正交双尺箭头（相量），令箭头长度（幅度）对时间平移保持不变，箭头角度（相位）精确记录时移。给非平稳语音套上长为 $N_{\mathrm{win}}$ 的平滑窗 $w[m]$，每次右移帧移 $H$ 样点并在必要时补零至 $N_{\mathrm{fft}} \ge N_{\mathrm{win}}$，得到 **STFT**（全书约定频谱轴序 `(F, L)`，$\ell$ 专指 STFT 帧号）：

$$
\begin{aligned}
X[k, \ell]
&= \sum_{m=0}^{N_{\mathrm{win}}-1}
   x[\ell H + m]\, w[m]\,
   e^{-\mathrm{j}\frac{2\pi}{N_{\mathrm{fft}}} k m}, \\
k &= 0, 1, \dots, N_{\mathrm{fft}} - 1
\end{aligned}
\tag{2-12}
$$

其中 $f_k = k f_s / N_{\mathrm{fft}}$ 是第 $k$ 频点物理频率，$\mathrm{j} = \sqrt{-1}$。实信号频谱满足共轭对称，单边仅存 $F = N_{\mathrm{fft}} / 2 + 1$ 个频点（$N_{\mathrm{fft}} = 512$ 对应 `257` 频点）。

> **15 秒手算（4 点复数相量 DFT 与平移不变性）**：取 $N_{\mathrm{fft}} = 4$，旋转因子 $W_4 = -\mathrm{j}$，对照余弦 $x = [1, 0, -1, 0]^\top$ 与右移 1/4 周期的正弦 $x_{\mathrm{shift}} = [0, 1, 0, -1]^\top$：$k = 0$ 与 $k = 2$ 两段均为 `0`；$k = 1$（基向量 `[1, -j, -1, j]`）上 $x$ 得 `2`、$x_{\mathrm{shift}}$ 得 **`-2j`**；$k = 3$ 分别为 `2` 与 `+2j`（$k = 1$ 共轭镜像）。幅度主峰恒为 `2`，相位精准旋转 $-\pi/2$。

窗长受 **Gabor 时频不确定性原理** $\Delta t \cdot \Delta f \ge 1 / (4\pi)$ 刚性约束：短窗（`5 ms`）抓得住爆破瞬态却糊成 `200 Hz` 粗频网，拆不开 `120 Hz` 间距谐波；长窗（`64 ms`）频率细至 `15.6 Hz` 却拖糊快速辅音过渡。因此宽带语音经典取 `25 ms` 窗加 `10 ms` 帧移（`100 Hz`），Hann 窗相对矩形硬切可将第一旁瓣泄漏从 `-13.3 dB` 压至 `-31.5 dB`。

![图89 Gabor 时频不确定性原理：短窗、标准窗与长窗的三栏铺砌与多分辨率 STFT 动机](../figures/fig89_concept_stft_uncertainty.png)

图 89 用三块等面积时频砖块直观呈现了时间分辨率与频率分辨率的此消彼长关系。

<a name="sec-2-3-2"></a>

### 2.3.2 离线 `center=True` 未来泄露 vs 流式 `center=False` 与双环形缓冲延迟证明

PyTorch `torch.stft` 与 Librosa 默认开启 **`center=True`**——在整段音频首尾各反射填充（Reflect Pad）$N_{\mathrm{fft}} / 2$ 个采样点，使第 $\ell$ 帧窗中心对准样点 $\ell H$。这一默认设置在实时流式系统中埋下致命陷阱：**反射填充会让第 0 帧凭空把未来第 $1 \dots N_{\mathrm{fft}}/2$ 样点对称镜像到负时刻，严重引入半窗未来泄露**！并且逐块推流时无法获取整句尾端，导致离线训练特征与在线流式特征在句首与块界系统性失配。

严格因果流式处理必须强制 **`center=False`**，并维护两只长度均为 $N_{\mathrm{win}}$ 的**流式环形缓冲**：**分析缓冲**（存最近 $N_{\mathrm{win}}$ 个原始输入样点，每到 $H$ 个新样点左移 $H$ 格、末尾写入新块、乘分析窗做 FFT）与**综合叠加缓冲（OLA FIFO）**（每帧逆 FFT 后乘综合窗，与 FIFO 现有内容累加，随即弹出最左端已集齐全部重叠帧的 $H$ 个最终样点，右侧补 $H$ 个零）。

> **30 秒步进表手算（$N_{\mathrm{win}} = 4,\; H = 1$ 流式双环形缓冲与 $L_{\mathrm{alg}} = N_{\mathrm{win}}$ 证明）**：追踪输入首样点 $x[0]$ 从进入分析缓冲到正式输出的时间轴（设每步到达 $H = 1$ 个新样点）：

| 时刻 $n$ | 新到达样点 | 分析缓冲内容（长 `4`） | 触发帧号 $\ell$ | OLA FIFO 弹出样点 | 说明 |
|---:|---|---|---|---|---|
| `0` | $x[0]$ | `[0, 0, 0, x[0]]` | 帧 0（仅含 `x[0]` 在尾位） | 帧 0 缓冲槽 `[0]` 排出 | 首样点尚在槽位 `3`，未集齐 4 次叠加 |
| `1` | $x[1]$ | `[0, 0, x[0], x[1]]` | 帧 1（`x[0]` 移至槽 `2`） | 槽 `[0]` 排出 | `x[0]` 累计完成第 2 次叠加 |
| `2` | $x[2]$ | `[0, x[0], x[1], x[2]]` | 帧 2（`x[0]` 移至槽 `1`） | 槽 `[0]` 排出 | `x[0]` 累计完成第 3 次叠加 |
| `3` | $x[3]$ | `[x[0], x[1], x[2], x[3]]` | 帧 3（`x[0]` 抵槽 `0`） | **`x[0]` 集齐 4 帧弹出！** | 从 $n=0$ 进样到 $n=3$ 算完弹出，历时 `4` 样点 |

由此直接得到流式 WOLA 的**精确算法延迟证明**：对任意窗口 $N_{\mathrm{win}}$ 与帧移 $H$（令重叠因子 $K = N_{\mathrm{win}} / H$），一个新样点刚进入长度为 $H$ 的采集块时须先等齐块内 $H$ 个样点，随后依次经过 $K - 1$ 帧叠加才能从 OLA FIFO 左端无损吐出，因此流式分析-综合端到端稳态总算法延迟恒为：

$$
L_{\mathrm{alg}}^{\mathrm{WOLA}} = H + (K - 1) H = K H = N_{\mathrm{win}} \quad [\text{samples}]
\tag{2-13}
$$

其中 $H$ 是流式帧移步长，$K = N_{\mathrm{win}} / H$ 是重叠因子，$N_{\mathrm{win}}$ 是单帧分析窗长，$L_{\mathrm{alg}}^{\mathrm{WOLA}}$ 是端到端流式加权重叠相加的稳态总算法延迟。这意味着 `16 kHz` 下 `512` 点窗、`128` 点帧移（`8 ms` 步进）的流式 WOLA 链路，物理算法延迟并非仅 `8 ms`，而是整整 **`512 / 16,000 = 32.0 ms`**！只有把 $N_{\mathrm{win}}$ 缩窄或采用非对称低延迟窗，才能压低这一物理硬下界。

<a name="sec-2-3-3"></a>

### 2.3.3 平方 COLA、Hann vs $\sqrt{\mathrm{Hann}}$ 分析-综合窗与对称窗反例

频域修改后若直接错位相加，帧边界会出现跳变“咔嗒声”。WOLA 在分析端乘分析窗 $w_a[m]$、逆 FFT 后在综合端再乘综合窗 $w_s[m]$，于是每个时域样点 $n$ 累计的总增益包络为 $W_{\mathrm{as}}[n] = \sum_{\ell} w_a[n - \ell H]\, w_s[n - \ell H]$：

$$
W_{\mathrm{as}}[n] = \sum_{\ell} w_a[n - \ell H]\, w_s[n - \ell H]
\begin{cases}
> 0, & \mathrm{NOLA}, \\
= C\;(C > 0), & \mathrm{COLA}
\end{cases}
\tag{2-14}
$$

其中 $w_a[\cdot]$ 与 $w_s[\cdot]$ 分别是分析窗与综合窗，$H$ 是帧移步长，$W_{\mathrm{as}}[n]$ 是覆盖样点 $n$ 的窗口乘积累加包络。稳态处处满足 $W_{\mathrm{as}}[n] > 0$ 称 **NOLA**（逐点相除可重构），恒等于正常数 $C$ 称 **严格 COLA**（无需逐点除法且噪声增益全时均匀）。工程上存在两套经典配对方案：

- **方案一：双向周期 Hann 窗（$w_a = w_s = w_{\mathrm{hann}}$）与 75% 重叠**。设周期（DFT-even）Hann 窗 $w[m] = \frac{1}{2}(1 - \cos\phi_m)$，$\phi_m = \frac{2\pi m}{N}$（分母严格为 $N$ 而非 $N - 1$）。用降幂恒等式 $\cos^2\theta = \frac{1 + \cos(2\theta)}{2}$ 零跳步展开平方窗：

$$
\begin{aligned}
w^2[m]
&= \frac{1}{4}\left(1 - 2\cos\phi_m + \frac{1 + \cos(2\phi_m)}{2}\right) \\
&= \frac{3}{8} - \frac{1}{2}\cos\phi_m + \frac{1}{8}\cos(2\phi_m)
\end{aligned}
\tag{2-15}
$$

其中 $\phi_m = 2\pi m / N$ 是样点 $m$ 在周期 Hann 窗中的圆周相角，$w^2[m]$ 是平方窗权重分解结果。

> **15 秒手算（$N = 4$ 周期 Hann 窗：50% NOLA 对比 75% 严格平方 COLA）**：$w = [0,\; 0.5,\; 1,\; 0.5]$，$w^2 = [0,\; 0.25,\; 1,\; 0.25]$。在 **50% 重叠（$H = 2$）** 下，二倍频余弦同相翻倍，包络在 **`0.5` 与 `1.0`** 之间剧烈起伏（波纹 `0.5`，仅属 NOLA）；而在 **75% 重叠（$H = 1$）** 下，四帧基频与二倍频余弦同时抵消，任意样点恒等于 $4 \times \frac{3}{8} = \mathbf{1.5}$（零波纹严格平方 COLA）。

- **方案二：双边 $\sqrt{\mathrm{Hann}}$ 窗（$w_a = w_s = \sqrt{w_{\mathrm{hann}}}$）与 50% 重叠**。分析与综合各乘一次平方根 Hann 窗，乘积 $w_a[m] w_s[m] = w_{\mathrm{hann}}[m] = \frac{1}{2}(1 - \cos\phi_m)$ 直接退化为不含二倍频项的**线性 Hann 窗**！因此在 **50% 重叠（$H = N/2$）** 下即可精确满足 $W_{\mathrm{as}}[n] \equiv \mathbf{1.0}$ 严格 COLA，把单秒 FFT 算力直接砍半，是 WebRTC 与低功耗端侧增强框架的标配；其代价是单边分析窗的主瓣旁瓣压制（约 `-23 dB`）弱于完整 Hann 窗（`-31.5 dB`）。

**代码实证对称窗反例（`N = 16, H = 4`）**：`numpy.hanning(N)` 默认生成分母为 $N - 1$ 的对称窗，首尾两点同时为零破坏了圆周旋转对称性。运行 [`codes/kernels/g01_stft_cola_ola.py`](../codes/kernels/g01_stft_cola_ola.py) 可精确核验：在 `N = 16, H = 4` 下，周期窗稳态精确锁定 **`1.500000`**（波纹 $< 10^{-15}$），误用对称窗后包络在 **`1.402627` 与 `1.409873`** 之间震荡，留下 **`0.007246`** 波纹，击穿严格 COLA；周期窗往返重构最大误差达到机器精度级（$< 10^{-12}$）。

播放前请先调低音量，可在共享增益 `0.6` 下听辨 Ch02 随章对照音轨，核验周期 Hann 窗严格 COLA 往返是否零咔嗒无失真：

| 随章对照音轨（`16 kHz` WAV，共享增益 `0.6`） | 试听控件 | 时长 | 均方根 / 峰值（dBFS） | 听辨焦点 |
|---|---|---:|---:|---|
| [ch02_vowel_clean.wav](../codes/chapters/ch02/audio/ch02_vowel_clean.wav) | <audio controls preload="none" src="../codes/chapters/ch02/audio/ch02_vowel_clean.wav"></audio> | `2.02 s` | `-22.71` / `-6.60` | 中文女声洁净干声原音基准 |
| [ch02_stft_cola_recon.wav](../codes/chapters/ch02/audio/ch02_stft_cola_recon.wav) | <audio controls preload="none" src="../codes/chapters/ch02/audio/ch02_stft_cola_recon.wav"></audio> | `2.02 s` | `-22.71` / `-6.60` | 严格平方 COLA 往返重建，与原音零咔嗒一致 |

<details>
<summary>展开证明（泊松求和定理）：任意周期窗满足平方 COLA 的频域充要条件</summary>

将长为 $N$ 的平方窗 $g[m] = w^2[m]$ 视为支撑在 $\{0, \dots, N-1\}$ 的离散序列，其 $N$ 点 DFT 系数记为 $G[r] = \sum_{m=0}^{N-1} g[m]\,e^{-\mathrm{j}2\pi r m / N}$。当帧移 $H$ 整除 $N$ 且重叠因子 $K = N / H \in \mathbb{Z}_{>0}$ 时，应用离散泊松求和公式得：

$$W_2[n] = \frac{1}{H} \sum_{p=0}^{H-1} G[p K]\, e^{\mathrm{j}\frac{2\pi}{H} p n}$$

由此可见，$W_2[n] \equiv G[0] / H$ 恒成立的充要条件是所有非零倍频点满足 $G[p K] = 0$（$p = 1, \dots, H-1$）。周期 Hann 平方窗的非零谱线严格局限在 $r \in \{0, \pm 1, \pm 2\} \pmod N$：取 $K = 2$ 时 $p = 1$ 踩中 $G[2] = N/16 \ne 0$ 必生波纹；取 $K = 4$ 时所有 $pK$ 为 `4` 的倍数，完美避开 $\{\pm 1, \pm 2\}$，故 $W_2[n] \equiv 1.5$ 恒成立。

</details>

---

<a name="sec-2-4"></a>

## 2.4 三大工业 Mel 频谱契约对照与死带/通道黑洞诊断（`G02`）

拿到复频谱 $X[k, \ell]$ 后，模拟人耳“低频分辨密、高频分辨疏、响度呈对数”的生理特性，工程上用三角滤波器矩阵 $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times F}$ 对频谱加权并取对数，得到**对数梅尔频谱图（Log-Mel Spectrogram）**。

<a name="sec-2-4-1"></a>

### 2.4.1 双重不可逆性与 HTK 对比 Slaney 双标度定义

梅尔谱本质是一条**双重不可逆单行道**：取模或平方先丢光全部复相位，再用扁平矩阵 $\mathbf{W}_{\mathrm{mel}}$ 压缩频点等价于拿少方程解多未知数。取极简 $2 \times 5$ 压缩矩阵 $\mathbf{W}_{\mathrm{mel}} = \begin{bmatrix} 0 & 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 1 & 0 \end{bmatrix}$，左乘正常谱 $[0, 3, 5, 5, 2]^\top$ 与带高频强啸叫 $[0, 3, 2, 8, 99]^\top$ 均精确输出 `[3, 10]`，高频差异已被彻底抹平。

播放前请先调低音量，在共享增益 `0.6` 下可对比 40 通道梅尔伪逆还原 [ch02_mel_40bin_inv.wav](../codes/chapters/ch02/audio/ch02_mel_40bin_inv.wav)（<audio controls preload="none" src="../codes/chapters/ch02/audio/ch02_mel_40bin_inv.wav"></audio>）与 8 通道粗粒度反例 [ch02_mel_8bin_coarse.wav](../codes/chapters/ch02/audio/ch02_mel_8bin_coarse.wav)（<audio controls preload="none" src="../codes/chapters/ch02/audio/ch02_mel_8bin_coarse.wav"></audio>），亲耳听辨过粗频带对元音共振峰与谐波结构的涂抹失真。

![图2 周期 Hann 平方窗 NOLA 与 75% 常数 COLA 对照、40 通道 HTK 梅尔滤波器组与对数梅尔谱](../figures/fig02_ch00_stft_cola_mel.png)

图 2 将上节 COLA 包络与三角梅尔滤波器组串联呈现。工业界在频率-梅尔映射与三角形高度归一化上分化为两大流派——**HTK 标度**与 **Slaney（Auditory Toolbox / Librosa）标度**：

$$
\begin{aligned}
m_{\mathrm{htk}}(f) &= 2595\,\log_{10}\!\left(1 + \frac{f}{700}\right), \\
m_{\mathrm{slaney}}(f) &=
\begin{cases}
\dfrac{3 f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln 6.4}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}
\end{cases}
\end{aligned}
\tag{2-16}
$$

其中 $f \ge 0$ 是物理频率（单位 $\mathrm{Hz}$），$m_{\mathrm{htk}}(f)$ 与 $m_{\mathrm{slaney}}(f)$ 分别是 HTK 全对数刻度与 Slaney 分段线性-对数刻度。将 $[m(f_{\min}), m(f_{\max})]$ 均分为 $B_{\mathrm{mel}} + 2$ 个断点反算回物理频率 $f_0 < f_1 < \dots < f_{B_{\mathrm{mel}}+1}$，第 $m$ 个三角滤波器定义为：

$$
H_m(f) = \gamma_m \cdot \max\!\left(0,\; \min\!\left(\frac{f - f_m}{f_{m+1} - f_m},\; \frac{f_{m+2} - f}{f_{m+2} - f_{m+1}}\right)\right),
\qquad
\gamma_m =
\begin{cases}
1, & \mathrm{HTK}, \\[4pt]
\dfrac{2}{f_{m+2} - f_m}, & \mathrm{Slaney}
\end{cases}
\tag{2-17}
$$

其中 $f_m, f_{m+1}, f_{m+2}$ 是第 $m$ 个滤波器的左边界、中心与右边界频率，$\gamma_m$ 是归一化系数，$H_m(f)$ 是频率 $f$ 处的三角滤波权重。Slaney 因子 $\gamma_m = 2 / (f_{m+2} - f_m)$ 使每个三角滤波器的连续面积恒为 **`1.0`**，而 HTK 保持所有三角形顶点等高为 `1.0`。

<a name="sec-2-4-2"></a>

### 2.4.2 死带几何诊断（`16 kHz / 400 / 128-Mel`）与 `G.711` 通道黑洞

> **30 秒极简口算（为何凭空撞出全零死带）**：设离散频点间隔 $\Delta f = f_s / N_{\mathrm{fft}} = 100\ \mathrm{Hz}$（频点落在 `0, 100, 200, ... Hz`）。若一个低频三角滤波器左脚在 `15 Hz`、右脚在 `85 Hz`（总宽 `70 Hz < 100 Hz`），它在 `0 Hz` 与 `100 Hz` 上权重同为 `0`，完美漏过全部离散网格点，形成永久全零的**死带（Dead Band）**。

在主流高频配置 **`16 kHz / N_fft = 400 / 128-Mel`** 上运行 [`codes/kernels/g02_mel_filterbank_diag.py`](../codes/kernels/g02_mel_filterbank_diag.py) 实测：

| 滤波器组配置（`16 kHz, 128-Mel`） | 频点间隔 $\Delta f$ | 第 0 频带全宽 | 死带数量与精确下标 | 连续面积顶/底八分位倾斜 | 白噪实测能量倾斜 |
|---|---:|---:|---|---:|---:|
| **HTK（`N_fft = 400`，等峰高）** | `40.0 Hz` | **`27.89 Hz`** | **`4` 个：`[0, 3, 6, 13]`** | **`+9.59 dB`（`9.09×`）** | `+8.24 dB` |
| **Slaney（`N_fft = 400`，等面积）** | `40.0 Hz` | **`46.77 Hz`** | **`0` 个（`[]`）** | **`0.00 dB`（`1.00×`）** | `+0.05 dB` |
| **HTK（`N_fft = 1024`，补零加密）** | `15.625 Hz` | `27.89 Hz` | **`0` 个（`[]`）** | `+9.59 dB`（倾斜仍在） | `+9.28 dB` |

HTK 在 `N_fft = 400` 下把第 0 带压至 `27.89 Hz < 40 Hz`，精确砸出 **`[0, 3, 6, 13]` 四个死带**，且即使补零至 `1024` 消除死带，高频顶八分位与低频底八分位的面积比仍高达 **`9.09×`（`+9.59 dB`）**；而 Slaney 凭借 `1 kHz` 以下线性步长把第 0 带撑宽至 `46.77 Hz`，实现 **`0` 死带**与 **`0.00 dB`** 平坦响应。

![图9 HTK 与 Slaney 梅尔标度频率映射对比及 40 通道等峰高对比等面积归一化高频增益倾斜](../figures/fig09_ch02_htk_vs_slaney_mel.png)

图 9 直观对照了两种标度：右栏显示混用 HTK 等峰高与 Slaney 等面积会在第 39 通道制造高达 `10.76 dB` 的倾斜偏差。同样由 `g02` 复算 **`G.711` 窄带（`300～3,400 Hz`）升采样入 `16 kHz / 80-Mel`** 的通道黑洞：Slaney 下严格不重叠的失能通道高达 **`26 / 80`（`32.5%`）**（`f_min = 0` 下中心出界达 `30 / 80` 即 `37.5%`），HTK 下中心出界高达 **`35 / 80`（`43.8%`）**！超过三成特征行沦为常量黑洞，正是宽带模型直面电话流时精度骤崩的物理根因。

<a name="sec-2-4-3"></a>

### 2.4.3 三大工业 Mel 频谱契约逐算子对照表（为何混用必崩盘？）

工业界三套统治级声学前端——**Whisper 系列（详见第 11 章）**、**Kaldi / FBank 系列**以及 **HiFi-GAN / BigVGAN 声码器系列（详见第 34 章）**——全都自称“对数梅尔谱”，但在预加重、窗函数、功率谱还是幅度谱、对数底数与动态裁剪等全部 10 个算子上暗藏剧烈分歧：

| 算子环节 | Whisper 前端契约（详见第 11 章） | Kaldi / FBank 前端契约 | 声码器 Mel 契约（如 HiFi-GAN/BigVGAN，详见第 34 章） |
|---|---|---|---|
| **采样率 $f_s$** | `16,000 Hz` | `16,000 Hz`（或电话 `8,000 Hz`） | `22,050 Hz` 或 `24,000 Hz` |
| **预加重（Pre-emphasis）** | **无**（系数 `0.0`） | **`0.97`**（$x[n] - 0.97 x[n-1]$） | **无**（系数 `0.0`） |
| **分帧对齐与边界** | `center=True`（反射填充，舍末帧对齐 `3000`） | **`snip_edges=True`**（等价 `center=False` 不补零） | `center=False` 手动对称反射补 `(N_fft - H)/2` |
| **窗函数与窗长/帧移** | 周期 Hann，`N=400 / H=160`（`25 / 10 ms`） | **Povey 窗** $\sin^{0.85}(\cdot)$，`N=400 / H=160` | 周期 Hann，`N=1024 / H=256` |
| **梅尔标度与归一化** | **Slaney** 等面积，`80` 或 `128` 通道 | **HTK** 等峰高，`80` 通道 | **Slaney** 等面积，`80` 或 `100` 通道 |
| **频带截断 $[f_{\min}, f_{\max}]$** | `[0, 8000] Hz` | 典型 `[20, 7600]` 或 `[20, 8000] Hz` | `[0, 8000]` 或 `[0, 12000] Hz` |
| **频谱输入幂次** | **功率谱** $\lvert X \rvert^2$ | **功率谱** $\lvert X \rvert^2$（默认 `use_power=True`） | **幅度谱** $\lvert X \rvert^1$（线性模值！） |
| **对数底数与下界截断** | 以 10 为底 $\log_{10}(\max(E, 10^{-10}))$ | 自然对数 $\ln(\max(E, \varepsilon))$ | 自然对数 $\ln(\max(A, 10^{-5}))$ |
| **后处理与数值量程** | **动态裁剪 `max(y, y.max() - 8.0)` 再 `(y + 4.0) / 4.0`** | 全局或滑动 **CMVN**（零均值单位方差） | 直接输出未标准化 $\ln$ 值（约 `[-11.51, +2.0]`） |
| **典型数值分布区间** | 严格压缩在约 **`[-1.0, +1.0]`** | 均值 `0.0`，标准差 `1.0` | 非零中心负值主导（静音底噪锁死 `-11.51`） |

> **30 秒算账（把 Kaldi FBank 错送入 Whisper 或声码器为何直接崩盘？）**：
>
> 1. **Kaldi 错送入 Whisper（三重叠加偏移）**：第一，Kaldi 的 `0.97` 一阶预加重在奈奎斯特频点把高频能量抬高了 $20\log_{10}(1.97 / 0.03) \approx \mathbf{+36.3\ \mathrm{dB}}$，叠加上 HTK 等峰高相对 Slaney 的 `+9.59 dB` 倾斜，高低频斜率彻底扭曲；第二，Kaldi 取自然对数 $\ln$ 而 Whisper 取 $\log_{10}$，两者天然相差 **`ln(10) ≈ 2.3026×`** 的缩放倍率；第三，Whisper 对输入期望经过 `max - 8.0` 动态范围截断与 `(x + 4.0) / 4.0` 映射至 `[-1, +1]`，而 Kaldi CMVN 零均值输出与它不仅中心错位、且截断底噪分布截然不同，直接输入会导致识别输出空白或重复乱码。
> 2. **功率谱错送入声码器（动态范围凭空翻倍 `2×`）**：声码器按幅度谱 $\ln\lvert X \rvert$ 训练，若推理端误送功率谱 $\ln\lvert X \rvert^2 = 2\ln\lvert X \rvert$，所有数值瞬间放大 **`2.0×`**（静音底从 `-11.51` 坠至 `-23.03`），合成波形立刻爆出刺耳金属啸叫或全静音。

读者可在下方微模拟器中亲手调节采样率、FFT 窗长与梅尔流派，直观观测死带与高频倾斜：

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim01_math_sampling_stft_rope.html?embed=1&amp;tab=mel_rf" data-sim-title="Sim-01 声学真核实验室：采样混叠 · STFT 窗长 · Mel 死带">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-01 声学真核实验室——采样混叠 · STFT 窗长 · Mel 死带诊断
      <span class="sim-embed-sub">按需加载 · 交互调节采样率、STFT 窗长与 HTK/Slaney 标度，实时验算式 2-1、式 2-12 与式 2-16</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim01_math_sampling_stft_rope.html?tab=mel_rf" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-2-5"></a>

## 2.5 线性预测编码（LPC）、声道共振峰、倒谱与正交 MFCC（`G05`）

理解人类发声的物理结构，能帮工程师读懂梅尔谱与波形背后的共振峰与声带周期。语音学中经典的**源-滤波器模型（Source–Filter Model）**把发声拆成两半：肺部气流驱动声带以基频 $f_0$ 周期性开合，输出宽频梳状脉冲激励 $e[n]$（决定音高）；激励穿过口腔与鼻腔组成的共振腔滤波器 $h_{\mathrm{vt}}[n]$（其谐振峰即**声道共振峰 $F_1, F_2, F_3$**，决定元音音色），在频域表现为乘积 $X(e^{\mathrm{j}\omega}) = E(e^{\mathrm{j}\omega}) \cdot H_{\mathrm{vt}}(e^{\mathrm{j}\omega})$。

<a name="sec-2-5-1"></a>

### 2.5.1 实倒谱同态解卷与全极点 LPC（Yule–Walker 与 Levinson–Durbin 递推）

**实倒谱（Real Cepstrum）**：对幅度谱取对数把乘法变为加法 $\ln\lvert X \rvert = \ln\lvert E \rvert + \ln\lvert H_{\mathrm{vt}} \rvert$，再做逆傅里叶变换进入**倒频率（Quefrency）** $q$：

$$
c[q] = \frac{1}{N_{\mathrm{fft}}} \sum_{k=0}^{N_{\mathrm{fft}}-1}
       \ln\!\left(\max\!\left(\lvert X[k] \rvert,\, \varepsilon\right)\right)
       e^{\mathrm{j}\frac{2\pi}{N_{\mathrm{fft}}} k q}
\tag{2-18}
$$

其中 $\lvert X[k] \rvert$ 是第 $k$ 频点的短时幅度谱，$\varepsilon > 0$ 是防对数下溢常量，$q$ 是倒频率样点索引，$c[q]$ 是实倒谱序列。平滑的声道包络落在低倒频率区（$q < 20$），声带谐波梳则在基音周期 $q_0 = f_s / f_0$ 处拉出尖峰。运行 [`codes/kernels/g05_cepstrum_lpc_mfcc.py`](../codes/kernels/g05_cepstrum_lpc_mfcc.py) 对 `16 kHz / 160 Hz` 过滤脉冲串解卷，精确在 $q_0 = \mathbf{100}$ 样点处锁出基音孤峰。

**线性预测编码（LPC）与 Yule–Walker 方程**：把声道建模为 $p$ 阶全极点共振滤波器 $H(z) = G / A(z)$，其中逆滤波器 $A(z) = 1 + \sum_{k=1}^{p} a_k z^{-k}$。用前 $p$ 个历史样点线性预测当前样点 $\hat{x}[n] = -\sum_{k=1}^{p} a_k x[n - k]$，预测残差 $e[n] = x[n] - \hat{x}[n] = x[n] + \sum_{k=1}^{p} a_k x[n - k]$ 正是把观测语音送过逆滤波器 $A(z)$ 后**滤出的声门激励信号**！最小化均方残差能量 $E = \sum_n e^2[n]$，对每个 $a_m$ 求偏导令其为零，零跳步推导出由短时自相关 $r[m] = \sum_n x[n] x[n + m]$ 组成的对称 Toeplitz 方程组——**Yule–Walker 方程**：

$$
\frac{\partial}{\partial a_m}\sum_n \left(x[n] + \sum_{k=1}^{p} a_k x[n-k]\right)^2 = 0
\implies \sum_{k=1}^{p} a_k\, r\!\left[\lvert m - k \rvert\right] = -r[m], \qquad m = 1, \dots, p
\tag{2-19}
$$

其中 $a_1, \dots, a_p$ 是 $p$ 阶预测滤波器系数，$r[m]$ 是滞后 $m$ 的短时自相关值。直接求逆 $p \times p$ 矩阵需要 $O(p^3)$ 算力。利用 Toeplitz 矩阵沿对角线相等的对称结构，**Levinson–Durbin 递推**只需 $O(p^2)$ 即可从 $0$ 阶逐阶推至 $p$ 阶（初始化 $E_0 = r[0]$，对 $m = 1, 2, \dots, p$ 依次迭代）：

$$
\begin{aligned}
k_m &= -\frac{r[m] + \sum_{j=1}^{m-1} a_j^{(m-1)}\, r[m - j]}{E_{m-1}}, \\
a_m^{(m)} &= k_m, \qquad a_j^{(m)} = a_j^{(m-1)} + k_m\, a_{m-j}^{(m-1)}\quad (j = 1, \dots, m - 1), \\
E_m &= E_{m-1}\left(1 - k_m^2\right)
\end{aligned}
\tag{2-20}
$$

其中 $k_m$ 为第 $m$ 阶**反射系数（PARCOR）**，$a_j^{(m)}$ 为 $m$ 阶最优预测系数，$E_m$ 为 $m$ 阶最小预测残差能量。只要自相关序列正定，必有 $\lvert k_m \rvert < 1$，从而保证声道全极点滤波器 $1 / A(z)$ 的全部极点严格落在复平面单位圆内部（合成绝对稳定），且极点在单位圆附近的辐角 $\theta_r$ 精确对应声道共振峰频率 $F_r = \frac{\theta_r f_s}{2\pi}$！

> **30 秒纸笔手算（完整 $p = 2$ 阶 Levinson–Durbin 递推与验算）**：给定自相关序列 $r = [10,\; 6,\; 2]$（即 $r[0] = 10,\; r[1] = 6,\; r[2] = 2$），求 $p = 2$ 阶全部预测系数与残差能量。
>
> - **初始化**：$E_0 = r[0] = \mathbf{10.0}$；
> - **第 1 阶（$m = 1$）**：
>   - 反射系数 $k_1 = -r[1] / E_0 = -6 / 10 = \mathbf{-0.6}$；
>   - 系数 $a_1^{(1)} = \mathbf{-0.6}$；
>   - 残差能量 $E_1 = 10 \times (1 - 0.36) = \mathbf{6.4}$；
> - **第 2 阶（$m = 2$）**：
>   - 分子 $r[2] + a_1^{(1)} r[1] = 2 + (-0.6)\times 6 = 2 - 3.6 = -1.6$；
>   - 反射系数 $k_2 = -(-1.6) / 6.4 = \mathbf{+0.25}$；
>   - 更新系数：$a_2^{(2)} = k_2 = \mathbf{+0.25}$，$a_1^{(2)} = a_1^{(1)} + k_2 a_1^{(1)} = -0.6 + 0.25 \times (-0.6) = \mathbf{-0.75}$；
>   - 最终残差能量 $E_2 = 6.4 \times (1 - 0.25^2) = 6.4 \times 0.9375 = \mathbf{6.0}$。
> - **代回式 `(2-19)` 验算**：行 1 得 $(-0.75)(10) + (0.25)(6) = -7.5 + 1.5 = -6 = -r[1]$；行 2 得 $(-0.75)(6) + (0.25)(10) = -4.5 + 2.5 = -2 = -r[2]$，零误差闭合！调用 `g05.levinson_durbin([10.0, 6.0, 2.0], order=2)` 同样精确返回 `a = [1.0, -0.75, 0.25]`、`k = [-0.6, 0.25]`、`E = 6.0`（一阶 $r = [4, 2]$ 检验返回 `a1 = -0.5, E1 = 3.0`）。

**失效边界**：自相关法 LPC 对浊音元音（全极点特性强）拟合极佳，但在鼻音（`/m/, /n/` 含声道零点反共振）和清擦音（非周期湍流激励）上全极点假设偏离真实声道物理，需要增高阶数（常用 $p \approx f_s / 1000 + 2$，如 `16 kHz` 取 `18` 阶）或改用极零点模型。

<a name="sec-2-5-2"></a>

### 2.5.2 正交 DCT-II 梅尔频率倒谱系数（MFCC）与倒谱均值方差归一化（CMVN）

对 $M$ 维对数梅尔谱 $M_{\mathrm{mel}}[b, \ell]$ 施加**正交 II 型离散余弦变换（DCT-II）**并截留前 $C$ 维（常用 `13` 维）低倒频率分量，得到经典去相关特征 **MFCC**：

$$
\mathrm{MFCC}[k, \ell] = c_k \sum_{b=0}^{M-1} M_{\mathrm{mel}}[b, \ell]\,\cos\!\left(\frac{\pi k (2b + 1)}{2M}\right),
\qquad
c_k =
\begin{cases}
\sqrt{\dfrac{1}{M}}, & k = 0, \\[8pt]
\sqrt{\dfrac{2}{M}}, & k = 1, \dots, C - 1
\end{cases}
\tag{2-21}
$$

其中 $M$ 是输入梅尔通道数，$C \le M$ 是保留的倒谱阶数，$b$ 与 $k$ 分别是梅尔带下标与倒谱下标，$c_k$ 是分段正交归一化因子。漏写 $c_0 = \sqrt{1/M}$ 或 $\sqrt{2/M}$ 会破坏行正交性 $\mathbf{D}\mathbf{D}^\top = \mathbf{I}_C$，使第 0 维总能量与其余维尺度失衡（`g05.ortho_dct2_matrix(13, 40)` 实测正交误差 $< 10^{-12}$）。为了消除不同麦克风频响染色（时域卷积 $\to$ 频域相乘 $\to$ 对数梅尔/倒谱域的加性固定偏置），经典管线普遍附加**倒谱均值方差归一化（CMVN）**：

$$
\tilde{z}[k, \ell] = \frac{z[k, \ell] - \mu_k}{\sqrt{\sigma_k^2 + \varepsilon_{\mathrm{var}}}}
\tag{2-22}
$$

其中 $\mu_k, \sigma_k^2$ 为第 $k$ 维特征在整句（离线）或最近滑动窗口（流式，如 `3 s` 历史窗）上的均值与方差。流式系统切忌把整句全局 CMVN 当成在线统计，否则会偷看未来全部静音与响度信息，导致推理阶段在线滑窗均值冷启动剧烈漂移。

---

<a name="sec-2-6"></a>

## 2.6 基频估计（YIN）与异常发声态（Creaky Voice）解剖（`G04`）

普通话四声调（`mā / má / mǎ / mà`）、第 1 章反讽语调与语音合成韵律分析，都依赖高精度基频 $f_0$ 追踪。全书约定基频搜索的离散样点滞后全程记作 $k_{\mathrm{lag}}$。

<a name="sec-2-6-1"></a>

### 2.6.1 差分函数、CMNDF 零跳步推导与三点抛物线插值

朴素自相关峰值法易被零滞后巨峰淹没并频繁发生倍频/半频跳变。de Cheveigné 与 Kawahara（2002）提出的 **YIN 算法**用平方差函数 $d[k_{\mathrm{lag}}]$ 替代自相关（真周期 $P$ 处 $d[P] = 0$），再除以此前全部滞后的**累积均值**，得到**累积均值归一化差分函数（CMNDF）** $d'[k_{\mathrm{lag}}]$：

$$
\begin{aligned}
d[k_{\mathrm{lag}}] &= \sum_{j=0}^{W-1} \left(x[j] - x[j + k_{\mathrm{lag}}]\right)^2, \\
d'[k_{\mathrm{lag}}] &=
\begin{cases}
1, & k_{\mathrm{lag}} = 0, \\[6pt]
\dfrac{d[k_{\mathrm{lag}}]}{\dfrac{1}{k_{\mathrm{lag}}} \sum_{u=1}^{k_{\mathrm{lag}}} d[u]}, & k_{\mathrm{lag}} \ge 1
\end{cases}
\end{aligned}
\tag{2-23}
$$

其中 $W$ 是积分窗口长度，$k_{\mathrm{lag}}$ 是离散样点滞后，$d[k_{\mathrm{lag}}]$ 是平方差分函数，$d'[k_{\mathrm{lag}}]$ 是无量纲累积均值归一化差分曲线。强制 $d'[0] = 1$ 直接封死零滞后伪极小；滞后小于真周期时曲线徘徊在 `1.0` 附近，一旦踩中真周期 $P$ 便骤降出深谷。随后按顺序扫描搜索**第一个低于绝对阈值**（典型 `0.10～0.15`）的谷底（并配安全循环上界 `while k_lag + 1 <= k_max and d'[k_lag + 1] < d'[k_lag]` 防清音越界），再对谷底及左右邻点 $(y_{-1}, y_0, y_{+1})$ 拟合三点抛物线求亚样点修正量 $\delta$：

$$
\delta = \frac{1}{2}\cdot\frac{y_{-1} - y_{+1}}{y_{-1} - 2 y_0 + y_{+1}},
\qquad
\hat{f}_0 = \frac{f_s}{k_{\mathrm{lag}} + \delta}
\tag{2-24}
$$

其中 $y_{-1}, y_0, y_{+1}$ 分别是整数谷底左侧、谷底与右侧的 CMNDF 取值，$\delta \in [-0.5, 0.5]$ 是亚样点精细偏移量，$\hat{f}_0$ 是最终基频估计值（单位 $\mathrm{Hz}$）。

> **15 秒手算（周期 `4` 方波验证）**：设 $x = [1, 1, -1, -1, 1, 1, -1, -1, \dots]$、$W = 4$。算得 $d[0] = 0 \implies d'[0] = \mathbf{1.0}$；$d[1] = 8 \implies d'[1] = \mathbf{1.0}$；$d[2] = 16$（累计均值 `12`）$\implies d'[2] = \mathbf{1.333}$；$d[3] = 8$（累计均值 `10.67`）$\implies d'[3] = \mathbf{0.75}$；$d[4] = \mathbf{0} \implies d'[4] = \mathbf{0.0}$，深谷一眼锁死真周期 $P = 4$！运行 [`codes/kernels/g04_pitch_yin_cmndf.py`](../codes/kernels/g04_pitch_yin_cmndf.py) 实测：`125 Hz` 与 `200 Hz` 谐波浊音帧误差分别仅 **`0.0047 Hz`** 与 **`0.0130 Hz`**。

<a name="sec-2-6-2"></a>

### 2.6.2 Creaky Voice（嘎吱音/声门紧缩）与倍频/半频跳变的物理击穿机理

YIN 在标准清亮元音上误差低于 `0.02 Hz`，却在真实口语中频繁遭遇两类臭名昭著的崩溃——**半频跳变（$f_0 \to f_0 / 2$）与倍频跳变（$f_0 \to 2 f_0$）**，其头号物理元凶正是人类日常对话中高频出现的**嘎吱音（Creaky Voice / Vocal Fry）**（常见于普通话三声低谷、英文句尾放松下沉与疲惫叹息）。

嘎吱音的物理本质是声带处于低气压紧缩状态，导致声门开合出现两大畸变：**第一，剧烈周期抖动（Jitter）**——相邻两个声门脉冲间隔不再相等，例如交替出现 `6 ms` 与 `10 ms` 的不规则周期（双周期脉动 / Diplophonia）；**第二，强烈次谐波（Subharmonic）**——偶数脉冲幅值远小于奇数脉冲。此时代入式 `(2-23)` 会立刻触发系统性误判：

- **半频下跳（$f_0 / 2$）**：因第 1 周期与第 2 周期幅值或间隔明显不等，在真周期 $P$ 处差分能量 $d[P]$ 依然很大，导致 $d'[P]$ 超过绝对门限 `0.10`（如抬升至 `0.28`）；搜索算法跳过真谷底继续向右找，直到在双周期 $2P$ 处（奇数脉冲再次对齐奇数脉冲）才跌破门限，基频瞬间腰斩为 $f_0 / 2$！
- **倍频上跳（$2 f_0$）或无周期失锁**：当声门能量极低、声道第一共振峰 $F_1$ 或某强二倍频谐波压倒衰减的基波时，短滞后 $P / 2$ 处反倒率先出现低于门限的深谷，导致 $\hat{f}_0$ 骤跳至 $2 f_0$ 甚至撞上搜索上限 `f_max`（如下节 `zh_four_tones.wav` 三声低谷实测中，局部谷底直接从 `70.7 Hz` 尖刺跳至 `400.0 Hz`！）。

**流式防跳变工程对策**：单帧无记忆 YIN 无法根治嘎吱音跳变。工程标准做法是在逐帧 CMNDF 之上增加两道防线：① 同时输出非周期度置信度 $1 - d'[k^*]$，对 $d'[k^*] > 0.20$ 的极弱清音或嘎吱音帧标记为低置信；② 在相邻多帧候选谷底（含 $P,\; 2P,\; P/2$）上运行短窗口中值滤波或带平滑转移代价的维特比动态规划，抑制单帧突发八度尖刺。

---

<a name="sec-2-7"></a>

## 2.7 多角度实盘真实音频听诊室与失效边界决策树

理论与手算必须接受真实声波的检验。下表汇总分配给本章的 **6 段磁盘实存真实音频**，涵盖 `44.1 / 48 kHz` 高频齿擦音、`6-bit` 量化阶梯噪声、ADC 硬削波非线性失真、普通话四声 YIN 轨迹与嘎吱音谷底、以及真实网络丢包断帧不连续。全部物理统计指标均基于 `16 kHz` 实测重算，可直接用纯 NumPy 脚本复核。

> **听诊提示**：点击播放前请先调低音量；`rb_t0_04.ogg` 与 `rb_t0_08.ogg` 与第 1 章基准 `rb_t0_01.ogg` 出自同一母带并采用共享增益 `0.955112` 导出，便于客观对比失真物理量变化。

| 实盘真声样本与来源 | 试听控件 | 时长 / 源采样率 | 实测均方根 / 峰值 | 波峰因数 `CF` | `4～8 kHz` 能量占比 | 物理诊断与听辨焦点 |
|---|---|---:|---:|---:|---:|---|
| [broadcast_sibilant_zh.wav](../assets/audio/v2/scenes/broadcast_sibilant_zh.wav)（AISHELL-3 中文播音） | <audio controls preload="none" src="../assets/audio/v2/scenes/broadcast_sibilant_zh.wav"></audio> | `4.35 s` / `44.1 kHz` 源 | `-18.00` / `-3.01 dBFS` | `14.99 dB` | 全段 `0.70%`（擦音峰帧 **`88.48%`**） | 检验 `4～8 kHz` 齿擦音保留度；切至 `8 kHz` 窄带立即发闷 |
| [broadcast_sibilant_en.wav](../assets/audio/v2/scenes/broadcast_sibilant_en.wav)（Meta Expresso 英文） | <audio controls preload="none" src="../assets/audio/v2/scenes/broadcast_sibilant_en.wav"></audio> | `3.69 s` / `48 kHz` 源 | `-18.00` / `-2.83 dBFS` | `15.17 dB` | 全段 `3.12%`（擦音峰帧 **`96.59%`**） | *"Sixth Street"* 密集 `/s/, /θ/` 擦音，检验重采样抗混叠能力 |
| [rb_t0_04.ogg](../assets/audio/real_bench/part1/rb_t0_04.ogg)（6-bit 均匀量化对照） | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t0_04.ogg"></audio> | `3.77 s` / 共享增益母带 | `-18.88` / `-0.66 dBFS` | `18.22 dB` | `3.46%`（宽带量化底噪抬升） | 对照式 `(2-2)`：`6-bit` 理论 `37.88 dB` 上限下句间出现明显沙沙底噪 |
| [rb_t0_08.ogg](../assets/audio/real_bench/part1/rb_t0_08.ogg)（ADC 硬削波对照） | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t0_08.ogg"></audio> | `3.77 s` / 共享增益母带 | `-14.41` / `-3.43 dBFS` | **`10.99 dB`**（较基准跌 `6.97 dB`） | **`8.00%`**（较基准 `3.21%` 暴涨 **`2.49×`**） | 实证式 `(2-5)`：波峰被砍平压扁波峰因数，奇次谐波向高频疯狂泼洒 |
| [zh_four_tones.wav](../assets/audio/real_voice/downloaded/zh_four_tones.wav)（普通话四声母带） | <audio controls preload="none" src="../assets/audio/real_voice/downloaded/zh_four_tones.wav"></audio> | `4.44 s` / `16 kHz` WAV | `-18.00` / `-2.00 dBFS` | `16.01 dB` | `0.01%`（纯浊音基频主导） | `g04` 实测：`mā` 中位 `192.8 Hz`，`má` 升 `100.9～155.6 Hz`，`mǎ` 探 **`70.7 Hz`** 嘎吱音谷底触发跳变，`mà` 急坠 `73.0 Hz` |
| [v4_02_urgent2_plc_in.ogg](../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_urgent2_plc_in.ogg)（URGENT 2 真实丢包断帧） | <audio controls preload="none" src="../assets/audio/v4_real/02_frontend_se_aec_eou/v4_02_urgent2_plc_in.ogg"></audio> | `6.32 s` / `48 kHz` Opus | `-27.23` / `-6.02 dBFS` | `21.21 dB` | `1.21%`（帧断点激发宽带脉冲） | 直观听辨未做平滑窗化与丢包补偿时，帧边界硬截断炸出的断续咔嗒声 |

当线上语音管线突发异常时，可沿下方**物理前端排障与失效边界决策树**在 5 分钟内定位根因，避免盲目调参或重训模型：

```mermaid
flowchart TD
    Start["线上语音精度骤降或杂音异常"] --> Q1{"句首爆噪或时间戳整体前移?"}
    Q1 -->|"是"| Fix1["排查 WAV LIST/JUNK 头硬跳 44 B\n与 MP3 25-50 ms 编码填充延迟"]
    Q1 -->|"否"| Q2{"通话数分钟后回声失锁或自打断?"}
    Q2 -->|"是"| Fix2["排查双晶振 SRO 时钟漂移\n接入 WACD + PI-PLL + 三次 Farrow ASRC"]
    Q2 -->|"否"| Q3{"音频发闷、怪音或齿擦音崩坏?"}
    Q3 -->|"是"| Q3a{"频谱 3.4 kHz 以上全空还是有折返假峰?"}
    Q3a -->|"全空黑洞"| Fix3a["确认 G.711 8 kHz 窄带输入\n适配窄带前端或注入窄带退化"]
    Q3a -->|"高频折返或谐波泼洒"| Fix3b["核查抗混叠重采样与波峰因数 CF\n排查硬削波或补码回绕"]
    Q3 -->|"否"| Q4{"流式重建有周期嗡鸣或句首失配?"}
    Q4 -->|"是"| Fix4["强制 center=False 双环形缓冲\n核查周期 Hann 75% 或 sqrt-Hann 50% COLA"]
    Q4 -->|"否"| Fix5["逐行对账三大工业 Mel 契约\n核查预加重、HTK/Slaney、幂次与对数裁剪"]
```

---

<a name="sec-2-8"></a>

## 2.8 本章小结、纯 NumPy 内核工具链地图与核心练习

<a name="sec-2-8-1"></a>

### 2.8.1 五大内核、微玩具与工程事故对照总表

本章严格驻留在纯信号处理物理层，完整打通了从麦克风采集到经典声学特征的七道关卡。下表汇总全部离线纯 NumPy 教学内核与线上故障的精确对应关系：

| 教学资产路径 | 对应核心机制 | 实测可复现数字锚点 | 直接排查的线上事故 |
|---|---|---|---|
| [`g01_stft_cola_ola.py`](../codes/kernels/g01_stft_cola_ola.py) | 周期对比对称 Hann 平方 COLA 与 WOLA 重建 | `N=16, H=4` 周期稳态 `1.5` 对比对称波纹 `0.007246`；重构误差 $< 10^{-12}$ | 流式增强与重建周期嗡鸣、增益抖动与接缝咔嗒声 |
| [`g02_mel_filterbank_diag.py`](../codes/kernels/g02_mel_filterbank_diag.py) | `128-Mel` 死带与 `G.711` 通道黑洞 | `16k/400/128-Mel` HTK `4` 死带 `[0,3,6,13]` 与 `+9.59 dB` 倾斜；`G.711` 失能 `32.5%～43.8%` | 训练/推理梅尔契约漂移与电话客服识别骤崩 |
| [`g03_sro_clock_drift.py`](../codes/kernels/g03_sro_clock_drift.py) | 双晶振时钟漂移与 ASRC 补偿 | `62.5 ppm` 3 min 漂移 `540` 点（`180` 抽头）；ASRC 将 ERLE（详见第 3 章）从 `-4.29 dB` 挽回至 `+58.18 dB` | USB 麦加扬声器通话数分钟后回声消除彻底失效 |
| [`g04_pitch_yin_cmndf.py`](../codes/kernels/g04_pitch_yin_cmndf.py) | YIN 基频 $f_0$ 与有界 CMNDF 搜索 | `125 Hz` 误差 `0.0047 Hz`、`200 Hz` 误差 `0.0130 Hz`；实测三声 `70.7 Hz` 嘎吱音探针 | 声调评测八度跳变与清音段越界死循环 |
| [`g05_cepstrum_lpc_mfcc.py`](../codes/kernels/g05_cepstrum_lpc_mfcc.py) | 实倒谱、Levinson–Durbin LPC 与正交 MFCC | $p=2$ `r=[10,6,2]` 得 `a=[1,-0.75,0.25], E2=6.0`；`13×40` DCT-II 正交误差 $< 10^{-12}$ | 声道共振峰合成发散与倒谱特征尺度失衡 |
| `omni_lab.py toy 01 / 03` | 混叠折返与汉语四声基频压平 | `4×` 无抗混叠抽点怪音；四声 $f_0$ 压平声调崩塌 | 粗暴切片降采样与低码率前端声调丢失听辨 |

![图88 全书学习路线与声学物理底座位置示意图](../figures/fig88_concept_gate_roadmap.png)

图 88 标出了本章纯物理与经典信号处理底座在全书体系中的承重起点。物理封装、时钟同步、流式时频重建与声学特征契约全部夯实之后，真实房间里的背景噪声、混响涂抹与扬声器强回声仍横亘在麦克风与下游识别之间。下一章[第 3 章（前端门控上：在线噪声跟踪、因果流式增强与双路回声消除）](03_front-end-enhancement-aec.md)将接过本章的流式 WOLA 频谱与同步参考流，深入剖析如何把噪声与回声在毫秒级实时链路中彻底清除。

<a name="sec-2-8-2"></a>

### 2.8.2 本章核心练习（核心题干速览）

所有内核可在仓库根目录通过 `.venv/bin/python -c "from codes.kernels import g01_stft_cola_ola as g; print(g.run_demo())"`（替换 `g01..g05`）一键验算，微玩具通过 `.venv/bin/python scripts/omni_lab.py toy 01` 与 `toy 03` 运行。以下列出本章 6 道核心纸笔与代码验证题干（完整分步解析详见[第 2 章配套习题册](../exercises/ex02_audio-io-physics-classical-features.md#e02-01)）：

<a id="q-e02-01"></a>

1. **核心题 1（PCM 量化噪声、非对称除数与容器解剖）**：由均匀分布误差方差 $\sigma_e^2 = \Delta^2 / 12$ 完整推出式 `(2-2)` $\mathrm{SQNR}_{\mathrm{dB}} \approx 6.02 B_{\mathrm{bit}} + 1.76$；计算 `S16LE` 负满幅 `-32768` 误除以 `32767.0` 时的越界值，并说明硬跳 `44` 字节读取含 `LIST/JUNK` 块 WAV 与忘做 Opus `48 kHz → 16 kHz` 重采样的后果。

<a id="q-e02-02"></a>

2. **核心题 2（硬削波奇次谐波、去直流高通与 4 抽头 RIR 卷积）**：按式 `(2-7)` 逐拍手算干声 $x = [4, 1, 0, 0]$ 与房间响应 $h = [1,\; 0.5,\; 0.25,\; 0]$ 的卷积输出；再按式 `(2-6)` 验算 `16 kHz` 下 $\alpha_{\mathrm{dc}} = 0.995$ 去直流高通的 `-3 dB` 截止频率，并结合式 `(2-5)` 解释 `rb_t0_08.ogg` 为何波峰因数骤跌而 `4～8 kHz` 高频占比暴涨。

<a id="q-e02-03"></a>

3. **核心题 3（`G03` 双晶振 `50 ppm` 漂移与三次 Farrow ASRC 4 抽头手算）**：按式 `(2-8)` 计算 `50 ppm` 晶振漂移持续 `10 min` 后的时间漂移、在 `48 kHz` 下的漂移样点数及在 `16 kHz` 下折合的抽头偏移量；再取 4 抽头样点 $[0,\; 6,\; 12,\; 6]$，按式 `(2-11)` 手算三次 Farrow 系数 $c_0, c_1, c_2, c_3$ 与 $\mu = 0.5$ 处的插值结果，并与线性插值对比。

<a id="q-e02-04"></a>

4. **核心题 4（`G01` 流式 `center=False` 延迟证明与平方 COLA）**：说明离线 `center=True` 反射填充为何造成未来泄露，推导流式双环形缓冲 WOLA 的稳态算法延迟 $L_{\mathrm{alg}} = N_{\mathrm{win}}$；用降幂公式验证周期 Hann 窗 $N = 4$ 在 50% NOLA 与 75% 严格平方 COLA 下的包络差异，并调用 `g01_stft_cola_ola.py` 复现对称窗 `N = 16, H = 4` 的波纹反例。

<a id="q-e02-05"></a>

5. **核心题 5（`G02` 死带、`G.711` 黑洞与三大工业 Mel 契约对账）**：结合 $\Delta f = f_s / N_{\mathrm{fft}}$ 解释 `16 kHz / 400 / 128-Mel` 下 HTK 产生 `[0, 3, 6, 13]` 死带与 `+9.59 dB` 面积倾斜的几何机理；再定量说明把 Kaldi FBank 错送入 Whisper 或把功率谱错送入期望幅度谱的声码器会引发哪几项倍数与斜率崩盘。

<a id="q-e02-06"></a>

6. **核心题 6（`G05` Levinson–Durbin $p = 2$ 与 `G04` YIN / 嘎吱音跳变）**：对自相关 $r = [10,\; 6,\; 2]$ 零跳步完成 $p = 2$ 阶 Levinson–Durbin 递推手算并代回 Yule–Walker 方程验算，再检验正交 DCT-II 分段系数 $c_k$；最后手算周期 `4` 方波的 YIN CMNDF 曲线，并从声门抖动与次谐波机理解释嘎吱音为何引发半频/倍频跳变。

---

## 参考文献与延伸阅读

1. **Cooley, J. W., & Tukey, J. W.** (1965). *An Algorithm for the Machine Calculation of Complex Fourier Series*. Mathematics of Computation, 19(90), 297–301.
2. **Harris, F. J.** (1978). *On the Use of Windows for Harmonic Analysis with the Discrete Fourier Transform*. Proceedings of the IEEE, 66(1), 51–83.
3. **Griffin, D. W., & Lim, J. S.** (1984). *Signal Estimation from Modified Short-Time Fourier Transform*. IEEE Transactions on Acoustics, Speech, and Signal Processing, 32(2), 236–243.
4. **Farrow, C. W.** (1988). *A continuously variable digital delay element*. Proceedings of the IEEE International Symposium on Circuits and Systems (ISCAS), 2641–2645.
5. **Davis, S. B., & Mermelstein, P.** (1980). *Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences*. IEEE Transactions on ASSP, 28(4), 357–366.
6. **Slaney, M.** (1998). *Auditory Toolbox: A MATLAB Toolbox for Auditory Modeling Work* (Version 2). Interval Research Corporation Technical Report 1998-010.
7. **de Cheveigné, A., & Kawahara, H.** (2002). *YIN, a fundamental frequency estimator for speech and music*. The Journal of the Acoustical Society of America, 111(4), 1917–1930.
8. **Makhoul, J.** (1975). *Linear Prediction: A Tutorial Review*. Proceedings of the IEEE, 63(4), 561–580.
9. **ITU-T Recommendation G.711** (1988). *Pulse Code Modulation (PCM) of Voice Frequencies*. International Telecommunication Union.
10. **Valin, J.-M., Vos, K., & Terriberry, T.** (2012). *Definition of the Opus Audio Codec*. IETF RFC 6716.
11. **Schmalenstroeer, J., Ullmann, J., Haeb-Umbach, R.** (2018). *Multi-Stage Coherence Drift Based Sampling Rate Synchronization for Acoustic Beamforming*. IEEE MMSP.
12. **Radford, A., Kim, J. W., Xu, T., et al.** (2022). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper). `arXiv:2212.04356`.
