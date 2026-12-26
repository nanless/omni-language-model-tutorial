# 第 18 章 · 扩展专题 Ⅱ：空间音频、麦克风阵列前端衔接与生成式语音增强

🌐 **简体中文** ｜ [English](../chapters_en/18_spatial-array-enhancement-bridge.md)

在真实会议室或嘈杂街头部署语音助手时，工程师常撞上两桩看似反直觉的反常现象：给 Whisper 或语音大模型前直接串一个单麦神经降噪器，客观分（PESQ、SI-SDR）明明涨了一大截，下游词错率（WER）却反比原始带噪录音更差；把四通道全景声混缩成单声道送进大模型，模型参数再大也分不清说话人在左边还是右边。承接第 17 章的无 Tokenizer 与离散扩散专题，本章与姊妹书《麦克风阵列信号处理》无缝衔接，系统打通**“物理麦克风阵列前端 $\to$ 生成式语音增强 $\to$ 3D 空间音频与助听器低延迟接口”**全链路。

> **轻量化阅读指引与实验联动（关卡 3）**：默认已掌握[第 2 章](02_acoustic-frontends-ssl.md)、[第 3 章](03_neural-codecs-tokenizers.md)、[第 9 章](09_full-duplex-dialogue.md)与[第 10 章](10_voice-agent-engineering.md)基础。
>
> - **双轨路径**：**§18.1～§18.3 与 §18.5** 为核心主干；首遍可跳过 `[★★ 进阶选读]` 的 **§18.4**（球谐 $\mathrm{SO}(3)$ 旋转、助听器 `≤5 ms` 延迟墙与双耳共享掩码）。完整阵列推导归口姊妹书，高阶 Wigner-D 理论见[附录 C §23.4](23_appendix-advanced-math.md#sec-23-4)。
> - **交互实验室**：配套零安装浏览器沙盒 [**Lab 6（面板 B：FOA 方位罗盘与单声道坍缩实时试听）**](../assets/readme/lab/lab06_quantization_vram_spatial.html)。
> - **目录编号兼容说明**：因全书章节重排保持脚本向后兼容，本章（第 18 章）纯 NumPy 核与试听音频沿用历史编号 `ch15`——核 [`spatial_foa_bridge.py`](../codes/chapters/ch15/core/spatial_foa_bridge.py)、入口 [`chapter15_experiments.py`](../codes/chapters/ch15/chapter15_experiments.py) 与 8 段立体声 `ch15_*.wav`（[`generate_ch15_audio.py`](../codes/chapters/ch15/examples/generate_ch15_audio.py)，请佩戴耳机调低音量试听）；正文题号与统一 CLI `omni_lab.py` 均使用 `E18-01`～`E18-14`。

### 本章空间坐标总表（全章、公式与 Lab 6B 统一约定）

| 角度 / 向量符号 | 物理定义与零点 | 正负方向与阵列对应约定 |
|---|---|---|
| 方位角 $\phi$ | 水平面来波方向，正前方 $+x$ 轴为 $0^\circ$ | **左正右负**：$+90^\circ$ 正左（$+y$ 轴），$-90^\circ$ 正右（$-y$ 轴），$\pm 180^\circ$ 正后 |
| 仰角 $\theta_{\mathrm{el}}$ | 相对水平面的俯仰方向，水平面为 $0^\circ$ | **上正下负**：$+90^\circ$ 正上（$+z$ 轴），$-90^\circ$ 正下（$-z$ 轴） |
| 单位来波向量 $\mathbf{u}$ | $\mathbf{u}(\phi, \theta_{\mathrm{el}}) = [\cos\theta_{\mathrm{el}}\cos\phi,\, \cos\theta_{\mathrm{el}}\sin\phi,\, \sin\theta_{\mathrm{el}}]^\top$ | 与 AmbiX 及 `Lab 6B` 严格一致；1D 均匀线阵沿 $-y$ 轴从左向右排列 $y_m = -m d$，故左侧来波（$\phi > 0$）相对 Mic 0 产生正时延 $\Delta\tau_m = m d \sin\phi / c$ |

> **右手系站位锚定**：想象站在原点面朝正前方（$+x$ 轴），伸出左手指向 $+y$（左正），右手指向 $-y$（右负），头顶为 $+z$（上正）。均匀线阵从左向右排开，各阵元自然落在 $-y$ 轴上；由于远场平面波阵面垂直于来波方向，第 $m$ 支麦比最左侧 Mic 0 多走的一段直角边，恰好等于斜边 $m d$ 乘以 $\sin\phi$。

### 本章核心符号速查

| 符号 | 含义 | 首次出现 / 关键直觉 |
|---|---|---|
| $\mathbf{a}_s,\ \mathbf{a}_i,\ \mathbf{R}_n$ | 目标/干扰平面波导向矢量与噪声空间协方差阵 | §18.1.2：描述多麦相位表针与跨麦噪声相关性 |
| $\mathbf{w}_{\mathrm{MVDR}},\ \sigma_\phi$ | 最小方差无失真权重与独立编解码相位抖动半宽 | §18.1.2：先波束后编码，`60°` 抖动漏能 `31.6%` |
| $\mathbf{e}_{\mathrm{art}},\ \alpha,\ \omega$ | 正交处理伪影分量、增强权重与原声回混比例 | §18.1.3：观测回混令伪影按 $\alpha^2$ 骤降 |
| $\mathrm{AB\text{-}SDR},\ \lambda_{\mathrm{art}}$ | 伪影加权失真比与正交伪影惩罚权重 | §18.1.3：专治高 SDR 却劣化 WER 的失配悖论 |
| $\tau_{\mathrm{ITD}},\ \alpha_{\mathrm{lat}}$ | 双耳到达时间差与侧向折返角 $\arcsin(\sin\phi)$ | §18.3.1：前后混淆锥的代数根源 |
| $W_{\mathrm{FOA}},\ \mathbf{v},\ \mathbf{I}_a,\ \psi$ | AmbiX 全向声压、偶极振速、有功声强与扩散度 | §18.3.1：$\psi=0$ 自由直达声，$\psi=1$ 漫反射 |
| $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$ | 一阶 FOA 球谐 $\mathrm{SO}(3)$ 块对角旋转矩阵 | §18.4.1：随头动精确旋回世界坐标系 |
| $\tau_p,\ \Delta f_{\mathrm{comb}},\ M_{\mathrm{shared}}$ | 助听器群延迟、梳状凹口间距与双耳共享实数掩码 | §18.4.2–§18.4.3：`≤ 5 ms` 控染色，共享掩码保声像 |

### 本章要点快速索引

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 物理麦克风阵列波束形成、SE–ASR 失配与观测回混桥接（[§18.1](#sec-18-1)） | 式 (18-1) ～ 式 (18-10) | 图 18-SVG、图 130、图 69 | [`E18-01`](#e18-01) ～ [`E18-04`](#e18-04) |
| 判别式高效骨干、单步流匹配增强与通用语音修复的幻觉边界（[§18.2](#sec-18-2)） | —（承接流匹配速度场） | 图 162 | [`E18-05`](#e18-05)、[`E18-06`](#e18-06) |
| 双耳 ITD/ILD 混淆锥、一阶全景声 FOA/AmbiX、Stereo SELD 与单麦微结构（[§18.3](#sec-18-3)） | 式 (18-11) ～ 式 (18-19) | 图 153、图 70、图 131、Lab 6B | [`E18-07`](#e18-07) ～ [`E18-10`](#e18-10) |
| FOA 球谐 $\mathrm{SO}(3)$ 旋转等变、助听器 `≤5 ms` 示例预算与双耳掩码（[§18.4](#sec-18-4)） | 式 (18-20) ～ 式 (18-29) | 图 71 | [`E18-11`](#e18-11) ～ [`E18-14`](#e18-14) |

---

<a name="sec-18-1"></a>

## 18.1 姊妹书物理阵列前端与全模态模型的系统衔接

把传统声学前端和现代全模态大模型拼在一起，常被误解为旧模块给新模型做简单预处理。事实相反：声波传播的时空几何规律决定了一批物理信息在单通道波形或离散语音 token 空间里无法凭空恢复。

设想一个典型落地现场：一间 12 平方米的玻璃会议室中央放着一台 4 麦智能音箱，背面扬声器正在播放大模型回复，正前方有主讲人发言，左侧 $+45^\circ$ 还有同事翻书并低声插话。如果把任意一支麦克风的波形直接送入神经编解码器与全模态大模型，系统会同时撞上三道物理死结：扬声器外放回声会触发错误打断；单麦分不清正前主讲人与左侧插话者；玻璃墙面的混响拖尾会把清辅音糊成一片。

<a name="sec-18-1-1"></a>

### 18.1.1 姊妹书阵列前端到全模态大模型的三阶段接口地图

姊妹书《麦克风阵列信号处理》系统推导了 9 大物理前端算法。对接全模态大模型时，只需按物理因果将它们归纳为三道顺次衔接的接口关卡，具体数学推导与自适应实现详见姊妹书对应章节：

| 物理阶段与姊妹书归口 | 核心任务与代表算法 | 对全模态大模型与 Voice Agent 的接口价值 |
|---|---|---|
| **阶段 1 · 消已知回声与混响**<br>姊妹书第 6 章 AEC · 第 7 章 WPE | 声学回声消除（AEC，利用已知扬声器参考）与线性去混响（WPE，跳过保护间隔 $\Delta$） | 全双工对话（第 9 章）与远场音箱的前提：先剔除已知外放回声与晚期反射拖尾，保住清辅音瞬态与共振峰 |
| **阶段 2 · 几何定向与空间分离**<br>姊妹书第 4–5 章 DOA/波束 · 第 8–9 章分离 | 声源定位（GCC-PHAT/SRP-PHAT）、线性无失真波束（DSB/MVDR）与空间盲分离 | 靠多麦几何相位差压制旁向干扰而不引入非线性频谱孔洞，并为空间音频大模型提供 3D 方向线索 |
| **阶段 3 · 硬件同步与边缘接入**<br>姊妹书第 10–11 章实时工程 · 第 14–15 章空间 | 级联次序、采样率频偏（SRO）补偿、一阶全景声（FOA）与低延迟微阵列 | 将前端耗时控在 `10～30 ms` 内（为第 10 章 `<300 ms` 对话轮次留余量），直连本章 §18.2～§18.4 |

> **零基础术语速记**：首次接触表内缩写只需记住四个主力名称——**AEC** 消音箱回声，**WPE** 消房间混响拖尾，**MVDR** 是保持目标方向不变形的线性空间滤波器，**SRO** 是两支独立晶振麦克风之间的微小采样率漂移。由此确立贯穿全章的系统分工：**线性物理前端解决几何与因果可分离问题，神经大模型后端解决语义与声学流形先验问题**。

<a name="sec-18-1-2"></a>

### 18.1.2 核心组 1 与组 2：平面波导向矢量、MVDR 无失真波束与“先阵列、后编码”律

> **零基础速懂：复数箭头就是时钟表针**
>
> 看到阵列公式里的复数 $e^{-\mathrm{j}\theta}$ 与空间协方差矩阵 $\mathbf{R}_n$ 不必发怵，记住两个生活画面就够了：
>
> - **相位对齐就像拨时钟表针**：每个麦克风在某频点收到的声波都可以画成一根时钟表针（长度是响度，指向是相位）。如果两支麦的表针都指向 **12 点**，相加音量翻倍；如果一支指向 **12 点**、另一支指向 **6 点**（反相 $180^\circ$），两根针头尾相抵正好归零——波束形成本质上就是给每支麦拨表针，让目标说话人的表针全齐指 12 点、同时让干扰声的表针拼成闭环互相抵消。
> - **协方差矩阵 $\mathbf{R}_n$ 就是“跨麦噪音相关性合照”**：对角线格子记着每支麦自己听到的底噪大小，非对角线格子记着“两支麦是不是听到了同一个方向传来的干扰声”。MVDR 正是看着这张合照，才精准知道该朝哪个方向挖深坑（零陷）。

在多设备边缘部署中，常出现一种看似省带宽的方案：先把阵列里每支麦克风分别通过 Mimi 或 EnCodec 压成低码率离散 token，传到云端解码后再做波束形成。下面用精确物理方程证明：**独立通道神经编解码会系统性摧毁跨麦相位一致性，令空域零陷彻底塌陷**。

#### 核心式 1：远场平面波导向矢量与多麦频域观测模型（`E18-01`）

**直觉画面**：把 $M_{\mathrm{mic}}$ 支间距为 $d$ 的麦克风沿 $-y$ 轴从左向右排成一排（$y_m = -m d$）。当远场声波从水平方位角 $\phi$（正前 $0^\circ$，左正右负）斜射过来时，声波先到达最左边的 Mic 0，再多走一段直角三角形投影路程 $\Delta r_m = m d \sin\phi$ 才撞上第 $m$ 支麦。路程除以声速 $c$ 得到到达时延 $\Delta\tau_m$。对频率为 $f$ 的单频正弦波，晚到 $\Delta\tau_m$ 秒等价于相位落后 $2\pi f\Delta\tau_m$ 弧度；在复平面上，这相当于把复数箭头顺时针旋转同一角度，记作乘以单位复旋转因子 $e^{-\mathrm{j}2\pi f\Delta\tau_m}$。

**极小手算玩具例**：取 4 麦均匀线阵，参数 $M_{\mathrm{mic}}=4,\ d=0.04\ \mathrm{m},\ c=343.0\ \mathrm{m/s},\ f=2{,}000\ \mathrm{Hz}$。此时半波长 $\lambda/2 = 0.08575\ \mathrm{m} > d$，避免空间栅瓣混叠（波长短于两倍麦距时会冒出假主瓣）。目标在正前 $\phi_s = 0^\circ$ 时导向矢量为 $\mathbf{a}_s = [1, 1, 1, 1]^\top$；左前 $\phi_i = +45^\circ$ 干扰相邻多走 $2.83\ \mathrm{cm}$、时延 $82.46\ \mu\mathrm{s}$、相移 $1.036\ \mathrm{rad}$（$59.37^\circ$），得 $\mathbf{a}_i = [1, e^{-\mathrm{j}1.036}, e^{-\mathrm{j}2.072}, e^{-\mathrm{j}3.109}]^\top$。

对远场水平方位角 $\phi$，在采样率 $f_s$、点长 $N_{\mathrm{FFT}}$ 的第 $k$ 个 STFT 窄带频点 $f = k f_s / N_{\mathrm{FFT}}$ 处，平面波导向矢量各分量为：

$$a_m(f, \phi) = \exp\!\left(-\mathrm{j}\frac{2\pi f m d \sin\phi}{c}\right), \qquad m = 0, 1, \dots, M_{\mathrm{mic}} - 1$$

> **符号速译**：$\phi$ 为统一坐标方位角（正前 $0^\circ$，左正右负），$m$ 为沿 $-y$ 轴从左向右排列的阵元编号，$d$ 为阵元间距，$c = 343.0\ \mathrm{m/s}$ 为声速；各分量模长恒为 `1`，仅编码相对 Mic 0 的微秒级传播相移。

将目标、干扰与独立白噪声叠加，4 麦同步频域观测矢量模型写作：

$$\mathbf{x}[k, \ell] = \mathbf{a}_s(f)\,S[k, \ell] + \mathbf{a}_i(f)\,I[k, \ell] + \mathbf{n}[k, \ell] \tag{18-1}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{a}_s(f),\; \mathbf{a}_i(f)$ | 传递 | 目标方位 $\phi_s$ 与干扰方位 $\phi_i$ 对应的复数平面波导向矢量 | $\mathbb{C}^{M_{\mathrm{mic}}}$，模长逐元为 `1` |
| $S[k,\ell],\; I[k,\ell]$ | 声源 | 频点 $k$、帧 $\ell$ 处的目标说话人与干扰声源复数频谱 | $\mathbb{C}$，功率分别为 $\sigma_s^2, \sigma_i^2$ |
| $\mathbf{x}[k,\ell],\; \mathbf{n}[k,\ell]$ | 观测 | 多麦同步复频谱矢量与各麦独立传感器白噪声矢量 | $\mathbb{C}^{M_{\mathrm{mic}}}$，白噪功率 $\sigma_n^2$ |

> **术语先定再算**：**信干比** $\mathrm{SIR} = 10\log_{10}(\sigma_s^2/\sigma_i^2)$ 只比较目标与干扰功率；**信干噪比** $\mathrm{SINR} = 10\log_{10}\frac{\sigma_s^2|\mathbf{w}^H\mathbf{a}_s|^2}{\sigma_i^2|\mathbf{w}^H\mathbf{a}_i|^2 + \sigma_n^2\|\mathbf{w}\|_2^2}$ 同时计入干扰与传感器白噪；上标共轭转置 $(\cdot)^H$ 表示“先转置再把虚部变号”，用于将权重与导向矢量的相移相减对齐。

设 $\sigma_s^2 = 1,\ \sigma_i^2 = 1$（输入 $\mathrm{SIR}=0\ \mathrm{dB}$）、$\sigma_n^2 = 0.01$（输入 $\mathrm{SNR}=20\ \mathrm{dB}$）。单麦 Mic 0 输出 $\mathrm{SINR}_0 = 10\log_{10}\frac{1}{1+0.01} = \mathbf{-0.043\ \mathrm{dB}}$。延迟求和（DSB）取 $\mathbf{w}_{\mathrm{DSB}} = \frac{1}{4}[1,1,1,1]^\top$，把 $+45^\circ$ 干扰在 4 支麦上的复数箭头逐支展开相加再除以 4：

| 阵元编号 | 相对 Mic 0 路程差 | 到达时延 $\Delta\tau_m$ | 相位滞后角 | 复数分量 $a_{i,m}$（实部 + 虚部） |
|---|---:|---:|---:|---:|
| Mic 0 | `0.00 cm` | `0.00 μs` | `0.00°`（`0.000 rad`） | `+1.000 + 0.000j` |
| Mic 1 | `2.83 cm` | `82.46 μs` | `59.37°`（`1.036 rad`） | `+0.509 - 0.860j` |
| Mic 2 | `5.66 cm` | `164.92 μs` | `118.74°`（`2.072 rad`） | `-0.481 - 0.877j` |
| Mic 3 | `8.49 cm` | `247.38 μs` | `178.12°`（`3.109 rad`） | `-0.999 - 0.033j` |
| **4 麦均值** $\mathbf{w}_{\mathrm{DSB}}^H\mathbf{a}_i$ | — | — | 四项相加除以 4 | **`+0.007 - 0.443j`**（功率 `0.1959`） |

上表最后一行显示，4 根箭头的实部近乎抵消、虚部仍留下一截，残余干扰功率 `0.1959` 仅衰减 **`-7.080 dB`**，使输出 SINR 仅升至 **`7.025 dB`**。退化极限自检：当 $d \to 0$ 或 $f \to 0$ 时，所有导向矢量退化为全 `1` 向量，阵列丧失空间分辨力。

![图 18-SVG 统一空间坐标、FOA 球谐极性与 MVDR 零陷指向](../figures/svg/svg_ch18_foa_beamforming.svg)

**三问读懂图 18-SVG**：

1. **左栏 `(a)` 上半为何把方位角 $\phi$ 统一为“正前 $0^\circ$、左正右负”？** 它直接对齐右手坐标系（$+x$ 正前、$+y$ 正左、$+z$ 正上），让 1D 线阵、双耳 ITD/ILD、4 通道 AmbiX FOA 与 `Lab 6B` 罗盘共享同一角度原点与正方向，消除同章符号反转。
2. **左栏 `(a)` 下半 2×2 卡片怎样打破前后盲区？** 卡片中 `S(k,l)` 表示 STFT 时频谱，全向圆 $W_{\mathrm{FOA}}$ 四面为正，偶极子 $X$ 前正后负、$Y$ 左正右负、$Z$ 上正下负，声压与三维振速共轭相乘取实部即可单帧定方向。
3. **右栏 `(b)` 极坐标波束图为何忌讳独立编解码？** 右栏采用与 `E18-01` 一致的物理参数（$M_{\mathrm{mic}}=4, d=0.04\,\mathrm{m}, f=2{,}000\,\mathrm{Hz}$），MVDR 靠微秒级跨麦相干相位在 $+45^\circ$ 切出 `-57.254 dB` 真实深零陷（极坐标绘底截断至 `-35 dB`，对比 DSB `-7.080 dB`）；独立通道相位抖动一旦达 `60°`，零陷立刻击穿且 SINR 跌落 `14.721 dB`。

#### 核心式 2：MVDR 最小方差无失真响应与独立编解码相位破坏律（`E18-01`、`E18-02`）

**直觉画面**：DSB 只管把目标方向的 4 根箭头排齐，不管干扰方向的 4 根箭头有没有首尾闭合，因此干扰泄漏很重。最小方差无失真响应（MVDR）波束形成器同时做两件事：一方面要求目标方向总响应 $\mathbf{w}^H \mathbf{a}_s = 1$（保证目标说话人响度与音色零失真）；另一方面尽量压低输出端的干扰加噪声总功率 $\mathbb{E}[|\mathbf{w}^H(\mathbf{a}_i I + \mathbf{n})|^2] = \mathbf{w}^H \mathbf{R}_n \mathbf{w}$。这里的空间协方差矩阵 $\mathbf{R}_n = \sigma_i^2 \mathbf{a}_i \mathbf{a}_i^H + \sigma_n^2 \mathbf{I}_{M_{\mathrm{mic}}}$ 记录着各麦干扰与噪声的统计画像：对角线是每支麦自身噪声功率，非对角线记录两支麦接收到同一干扰源的跨通道相关性。

在约束 $\mathbf{w}^H\mathbf{a}_s = 1$ 下最小化 $\mathbf{w}^H\mathbf{R}_n\mathbf{w}$，闭式最优权重写作：

$$\mathbf{w}_{\mathrm{MVDR}} = \frac{\mathbf{R}_n^{-1} \mathbf{a}_s}{\mathbf{a}_s^H \mathbf{R}_n^{-1} \mathbf{a}_s}. \tag{18-2}$$

> **三步读懂式 (18-2)**：式 `(18-2)` 的物理动作拆开只有三步：① 左乘逆协方差 $\mathbf{R}_n^{-1}$ 相当于“空间白化”，专把高能量干扰方向狠狠压扁；② 再对准目标导向矢量 $\mathbf{a}_s$ 做匹配相加，把目标从压扁后的背景里捞出来；③ 最后除以标量分母 $\mathbf{a}_s^H\mathbf{R}_n^{-1}\mathbf{a}_s$，把目标方向的总增益精确拉回 `1`。在 `E18-01` 实测中，MVDR 保持目标幅值 **`1.0000`** 零失真、`+45°` 干扰零陷深达 **`-57.254 dB`**、输出 SINR 跃至 **`25.076 dB`**（较单麦净增 **`+25.119 dB`**，较 DSB 净增 **`+18.051 dB`**）。

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{R}_n$ | 统计 | 干扰加传感器白噪声的空间协方差矩阵（实作加 $10^{-6}\mathbf{I}$ 微量白噪防逆矩阵发散） | $\mathbb{C}^{M_{\mathrm{mic}}\times M_{\mathrm{mic}}}$，共轭对称正定 |
| $\mathbf{w},\; \mathbf{w}_{\mathrm{MVDR}}$ | 目标 | 线性空域复权重向量及最小方差无失真最优解 | $\mathbb{C}^{M_{\mathrm{mic}}}$，满足 $\mathbf{w}^H\mathbf{a}_s = 1$ |
| $\mathbf{a}_s$ | 约束 | 目标说话人方向的平面波导向矢量 | $\mathbb{C}^{M_{\mathrm{mic}}}$，模长逐元为 `1` |

<details>
<summary>进阶推导：Wirtinger 复梯度求极值与 Sherman-Morrison 深零陷机理</summary>

构造拉格朗日函数 $\mathcal{J}(\mathbf{w}, \lambda) = \mathbf{w}^H \mathbf{R}_n \mathbf{w} - \lambda(\mathbf{w}^H \mathbf{a}_s - 1)$，利用 Wirtinger 复梯度（将 $\mathbf{w}$ 与共轭 $\mathbf{w}^*$ 视作独立变量）对 $\mathbf{w}^*$ 求导置零并代回约束：

$$
\begin{aligned}
\nabla_{\mathbf{w}^*}\mathcal{J} &= \mathbf{R}_n \mathbf{w} - \lambda \mathbf{a}_s = \mathbf{0} \implies \mathbf{w} = \lambda \mathbf{R}_n^{-1} \mathbf{a}_s, \\
\mathbf{w}^H \mathbf{a}_s &= 1 \implies \lambda^* (\mathbf{a}_s^H \mathbf{R}_n^{-1} \mathbf{a}_s) = 1 \implies \lambda = \frac{1}{\mathbf{a}_s^H \mathbf{R}_n^{-1} \mathbf{a}_s}.
\end{aligned}
$$

其中 $\lambda$ 为拉格朗日乘子，$\nabla_{\mathbf{w}^*}$ 为复共轭梯度算子。进一步对秩 1 加单位阵结构的 $\mathbf{R}_n = \sigma_i^2\mathbf{a}_i\mathbf{a}_i^H + \sigma_n^2\mathbf{I}_{M_{\mathrm{mic}}}$ 应用 Sherman–Morrison 矩阵求逆恒等式，可得：

$$\mathbf{R}_n^{-1} = \frac{1}{\sigma_n^2}\!\left(\mathbf{I}_{M_{\mathrm{mic}}} - \frac{\sigma_i^2}{\sigma_n^2 + M_{\mathrm{mic}}\sigma_i^2}\,\mathbf{a}_i\mathbf{a}_i^H\right).$$

其中 $M_{\mathrm{mic}}$ 为阵元数。将该逆矩阵代回式 `(18-2)` 并与 $\mathbf{a}_i$ 做内积，可见干扰残留幅值被乘上极小因子 $\sigma_n^2/(\sigma_n^2 + M_{\mathrm{mic}}\sigma_i^2) \approx 0.01/4$，取平方即达 `-52 dB` 量级，连同导向夹角形成 `-57.254 dB` 深零陷。

</details>

现在检验“先独立编码、后波束”的反例。假设 4 支麦先经独立神经音频编解码，各通道在频点 $f$ 注入独立均匀随机相位抖动 $\Delta\phi_m \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$，等效导向矢量变为逐元素相乘 $\tilde{\mathbf{a}}_i = \mathbf{a}_i \odot e^{\mathrm{j}\Delta\boldsymbol{\phi}}$（其中 $\odot$ 表示同位置分量两两相乘）。先求单通道随机相移的期望积分：

$$\mathbb{E}\!\left[e^{\mathrm{j}\Delta\phi_m}\right] = \frac{1}{2\sigma_\phi}\int_{-\sigma_\phi}^{\sigma_\phi}(\cos\theta + \mathrm{j}\sin\theta)\,\mathrm{d}\theta = \frac{\sin\sigma_\phi}{\sigma_\phi} \triangleq \operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi).$$

> **符号速译**：上式利用了奇函数 $\sin\theta$ 在对称区间积分归零的性质，$\operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi)$ 表示弧度制辛格衰减因子。

展开 $|\mathbf{w}_{\mathrm{MVDR}}^H\tilde{\mathbf{a}}_i|^2 = \sum_{m,n} w_m^* w_n a_{i,m} a_{i,n}^* e^{\mathrm{j}(\Delta\phi_m - \Delta\phi_n)}$：对角项（$m=n$）中相位差 $\Delta\phi_m-\Delta\phi_m=0$ 自我抵消，系数恒为 `1`；交叉项（$m\neq n$）中两通道相位独立，各自乘出一个 $\operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi)$。把交叉项补齐再减去多补的对角项（利用 $|a_{i,m}|^2=1$），合并同类项得到线性期望功率闭式律（详见姊妹书第 5 章）：

$$\mathbb{E}\!\left[\bigl|\mathbf{w}_{\mathrm{MVDR}}^H \tilde{\mathbf{a}}_i\bigr|^2\right] = \left|\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_i\right|^2 \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi) + \bigl(1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)\bigr)\,\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2 \tag{18-3}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tilde{\mathbf{a}}_i$ | 失相输入 | 经独立通道随机相位抖动 $\Delta\boldsymbol{\phi}$ 破坏后的等效干扰导向矢量 | $\mathbb{C}^{M_{\mathrm{mic}}}$，$\tilde{\mathbf{a}}_i = \mathbf{a}_i \odot e^{\mathrm{j}\Delta\boldsymbol{\phi}}$ |
| $\sigma_\phi$ | 扰动参数 | 单通道均匀相位抖动半宽（代入公式必须使用弧度） | 弧度 $\in [0, \pi]$（如 $60^\circ = \pi/3\ \mathrm{rad}$） |
| $\operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi)$ | 衰减因子 | 相干保留系数 $\sin(\sigma_\phi)/\sigma_\phi$（平方即为相干功率保留率） | 无量纲 $\in [0, 1]$ |
| $\lVert\mathbf{w}_{\mathrm{MVDR}}\rVert_2^2$ | 放大系数 | 波束权重白噪增益，决定打散能量漏进输出端的底噪地板 | 正实标量（$4$ 麦理想阵下界为 $1/4 = 0.25$） |

> **物理直觉、$\sigma_\phi = \pi/3$ 手算与退化极限**：式 `(18-3)` 说明相位抖动会把原本精确反相抵消的相干干扰，按漏能比例 $1-\operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$ 打散成无法相消的白噪状能量，顺着 $\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2$ 漏进输出端。以典型神经声码器相位抖动 $\sigma_\phi = 60^\circ = \pi/3\ \mathrm{rad}$ 为例：$\operatorname{sinc}_{\mathrm{rad}}(\pi/3) = \frac{\sin(\pi/3)}{\pi/3} = \frac{3\sqrt{3}}{2\pi} \approx 0.8270$，相干功率保留率 $0.8270^2 \approx 0.6839$，故足足 **`31.6%`**（精确 `31.61%`）的干扰能量脱离零陷控制直接泄漏！退化自检：$\sigma_\phi \to 0$ 时 $\operatorname{sinc}_{\mathrm{rad}}(0)=1$，第二项归零，完整恢复 `-57.254 dB` 零陷；$\sigma_\phi \to \pi$ 时 $\operatorname{sinc}_{\mathrm{rad}}(\pi)=0$，空域零陷彻底消失。

式 `(18-3)` 预测线性功率期望；以 `E18-02`（`300` 次试验，种子 `1402`）在 `60°` 档为例，先平均功率再取分贝得 `-10.0703 dB`，先逐次转分贝再平均得 `-12.3774 dB`，因对数凹性（Jensen 差）后者偏低 `2.3071 dB`。打个数字比方：对 `100` 和 `1` 两个数，先求平均 `50.5` 再算 $10\log_{10}(50.5)$ 得 `17.03 dB`，而先取对数 `20.00 dB` 与 `0.00 dB` 再求平均只得 `10.00 dB`。下表按逐次分贝均值给出五档扫描：

| 独立通道相位抖动 $\sigma_\phi$ | 目标平均幅值 $\mathbb{E}[\lvert\mathbf{w}^H\tilde{\mathbf{a}}_s\rvert]$ | 干扰零陷泄漏均值（dB） | 输出平均 SINR（dB） | 相对相干 PCM 损失（dB） |
|---:|---:|---:|---:|---:|
| **`0°`（先波束，后编码）** | **`1.0000`** | **`-57.254`** | **`25.076`** | `0.000` |
| `15°`（轻度相位抖动） | `0.9923` | `-23.545` | `20.556` | `-4.520` |
| `30°`（中度编解码失真） | `0.9642` | `-18.719` | `16.845` | `-8.231` |
| `60°`（典型神经声码器） | `0.8598` | `-12.377` | `10.355` | **`-14.721`** |
| `90°`（低码率独立 RVQ） | `0.7201` | `-9.674` | `5.823` | **`-19.253`** |

仅 `15°` 的跨麦相位抖动便把 `-57.254 dB` 零陷抬升至 `-23.545 dB`；达到 `60°` 时，输出 SINR 暴跌 **`14.721 dB`** 且目标自身被相消近 `14%`。因此多麦系统必须遵守级联次序：**相干多麦原始 PCM $\to$ AEC $\to$ WPE $\to$ 线性 MVDR $\to$ 神经音频编解码器 / 全模态大模型**。

![图130 麦克风阵列物理前端（AEC/WPE/MVDR）到神经编解码与全模态大模型的系统衔接图](../figures/fig130_concept_array_to_omni_bridge.png)

> **图 130 三步导读（对齐本章统一坐标系与三栏工程分工）**：
>
> - **顶部端到端张量流**：`M=4` 同源时钟同步麦原始波形 `(4, 160000)` 必须先经线性 MVDR 波束收敛为无失真单通道 `(1, 160000)`，再过衔接层（OA 回混或生成式增强），最后才压成 `12.5 Hz` 神经编解码序列（10 秒音频 125 帧）。
> - **三栏模块分工**：① 左栏物理域执行 AEC、WPE 与无失真 MVDR，图内方向图记号 $\phi_0, \phi_i$ 与 $\mathbf{d}(\phi_0, \theta_{\mathrm{el}})$ 分别对应本章正文的目标/干扰方位角 $\phi_s, \phi_i$ 与导向矢量 $\mathbf{a}_s$；② 中栏衔接层化解单麦非线性 SE 的 OPD 伪影——路径 A 用观测回混 $\hat{\mathbf{y}} = \alpha\hat{\mathbf{s}} + (1-\alpha)\mathbf{y}$（回混率 $\omega = 1-\alpha$）保护 ASR，路径 B 转向生成式语音增强；③ 右栏交给全模态大模型，并用声纹与语义先验反哺前端提取。
> - **底部助听器预警**：直达声与处理声相干叠加时，`10 ms` 延迟产生 `100 Hz` 间距梳状凹口；§18.4.2 将以 `5 ms` 为示例预算解析可穿戴低延迟约束。

> **本节失效边界**：当多支麦克风采用独立廉价晶振且存在 `>50 ppm` 未补偿采样率频偏（SRO），或工作频率超越半波长间距（$d > \lambda/2$）引发空间栅瓣混叠时，即使未经神经编解码，跨通道相干性也会在数百毫秒内失效，须先做在线 SRO 重采样补偿并约束高频阵元间距。

<a name="sec-18-1-3"></a>

### 18.1.3 核心组 3：SE–ASR 失配悖论、Iwamoto OPD 分解与观测回混（OA）

单麦手机或耳机无法部署多麦线阵时，工程师常在 Whisper 或语音大模型前端串联 Conv-TasNet（`arXiv:1809.07454`）、Demucs 或 DeepFilterNet3（`arXiv:2305.08227`）。然而业界反复出现 **SE–ASR 失配悖论**：降噪把客观听感与标准 SDR 拉高好几个分贝，下游 ASR 词错率反而恶化。Iwamoto 等人（Interspeech 2022，`arXiv:2201.06685`）用**正交投影分解（OPD）**给出了几何根因，Ochiai 等人（`arXiv:2404.14860`）据此提出伪影加权失真比（AB-SDR）。

#### 核心式 3：Iwamoto 正交投影分解、AB-SDR 与观测回混单调增 SAR 定律（`E18-03`、`E18-04`）

**直觉画面**：把 1 秒 `16,000` 采样语音看作 `16,000` 维空间里的一根向量。原始带噪观测 $\mathbf{y} = \mathbf{s} + \mathbf{n}$ 完全躺在干净语音 $\mathbf{s}$ 与自然噪声 $\mathbf{n}$ 张成的二维物理平面（“画纸”）里，经多条件预训练的语音编码器早已见过这张画纸上的平稳底噪。但单麦非线性掩码强压低信噪比频点时，会雕出“水泡状”音乐噪声与清辅音频谱孔洞——它们垂直刺出画纸平面，落在正交补空间里，属于识别器从未见过的分布外畸变。

**3 维极小手算玩具例**：设干净语音 $\mathbf{s} = [1.0, 0.0, 0.0]^\top$、非正交噪声 $\mathbf{n} = [0.2, 1.0, 0.0]^\top$，原始观测 $\mathbf{y} = \mathbf{s} + \mathbf{n} = [1.2, 1.0, 0.0]^\top$。非线性增强输出为 $\hat{\mathbf{s}} = 0.8\mathbf{s} + 0.25\mathbf{n} + [0, 0, 0.4]^\top = [0.85, 0.25, 0.40]^\top$。留意第一维为何是 `0.85` 而非 `0.80`：因为有限长噪声 $\mathbf{n}$ 沿语音轴带有 `0.2` 分量，$0.25\times 0.2 = 0.05$ 被一并投影进语音轴，合得 `0.80 + 0.05 = 0.85`。取伪影惩罚 $\lambda_{\mathrm{art}} = 10$，将纯增强（$\alpha = 1.0$）与对半回混原声（$\alpha = 0.5$）展开逐项对照：

| 指标项 | 纯增强 $\hat{\mathbf{s}}$（$\alpha = 1.0$） | 观测回混 $\hat{\mathbf{y}}(0.5) = 0.5\hat{\mathbf{s}} + 0.5\mathbf{y}$ |
|---|---|---|
| 三维坐标（语音、地噪、伪影） | `[0.850, 0.250, 0.400]` | `[1.025, 0.625, 0.200]` |
| 目标语音功率 $P_t$ | `0.85² = 0.7225` | `1.025² = 1.0506` |
| 面内残余噪声功率 $P_n$ | `0.25² = 0.0625` | `0.625² = 0.3906` |
| 垂直伪影功率 $P_a$ | `0.40² = 0.1600` | `0.20² = 0.0400`（缩为 `1/4`） |
| 勾股能量和 $P_t + P_n + P_a$ | `0.9450`（等于 $\lVert\hat{\mathbf{s}}\rVert_2^2$） | `1.4813`（等于 $\lVert\hat{\mathbf{y}}\rVert_2^2$） |
| 标准 $\mathrm{SDR} = 10\log_{10}\frac{P_t}{P_n+P_a}$ | `10log10(0.7225/0.2225) = +5.115 dB` | `10log10(1.0506/0.4306) = +3.873 dB` |
| $\mathrm{AB\text{-}SDR} = 10\log_{10}\frac{P_t}{P_n+10P_a}$ | `10log10(0.7225/1.6625) =` **`-3.619 dB`** | `10log10(1.0506/0.7906) =` **`+1.235 dB`** |
| 目标信伪比 $\mathrm{SAR}_{\mathrm{tgt}} = 10\log_{10}\frac{P_t}{P_a}$ | `10log10(0.7225/0.1600) = 6.55 dB` | `10log10(1.0506/0.0400) =` **`14.19 dB`** |

**几何分解定义**：由于有限长语音 $\mathbf{s}$ 与噪声 $\mathbf{n}$ 并不完全垂直，不能直接把两根轴的投影简单相加，必须把二者并排组成矩阵 $\mathbf{A} = [\mathbf{s}, \mathbf{n}] \in \mathbb{R}^{N\times 2}$（列满秩），用最小二乘投影 $\mathbf{P}_{sn} = \mathbf{A}(\mathbf{A}^\top \mathbf{A})^{-1}\mathbf{A}^\top$ 投向二维“画纸”，再用 $\mathbf{P}_s = \frac{\mathbf{s}\mathbf{s}^\top}{\|\mathbf{s}\|_2^2}$ 投向语音轴（满足 $\mathbf{P}_s \mathbf{P}_{sn} = \mathbf{P}_s$）。OPD 将任意增强输出 $\hat{\mathbf{s}}$ 精确拆为三项两两正交的分量：

$$
\begin{aligned}
\mathbf{s}_{\mathrm{target}} &= \mathbf{P}_s \hat{\mathbf{s}} = \gamma_s \mathbf{s}, \qquad \gamma_s = \frac{\mathbf{s}^\top \hat{\mathbf{s}}}{\|\mathbf{s}\|_2^2}, \\
\mathbf{e}_{\mathrm{noise}} &= (\mathbf{P}_{sn} - \mathbf{P}_s)\,\hat{\mathbf{s}}, \\
\mathbf{e}_{\mathrm{art}} &= (\mathbf{I}_N - \mathbf{P}_{sn})\,\hat{\mathbf{s}}.
\end{aligned} \tag{18-4}
$$

> **符号速译**：$\mathbf{P}_s$ 与 $\mathbf{P}_{sn}$ 分别为干净语音轴与“语音+噪声”二维子空间的正交投影阵，$\gamma_s$ 为目标幅度增益，三向量严格满足 $\mathbf{s}_{\mathrm{target}} + \mathbf{e}_{\mathrm{noise}} + \mathbf{e}_{\mathrm{art}} = \hat{\mathbf{s}}$。

因 $\mathbf{P}_s(\mathbf{P}_{sn}-\mathbf{P}_s) = \mathbf{0}$ 且 $\mathbf{P}_{sn}(\mathbf{I}_N-\mathbf{P}_{sn}) = \mathbf{0}$，三项两两内积恒为零，有限长非正交样本上亦严格成立**勾股能量守恒**：

$$\|\hat{\mathbf{s}}\|_2^2 = \|\mathbf{s}_{\mathrm{target}}\|_2^2 + \|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \|\mathbf{e}_{\mathrm{art}}\|_2^2. \tag{18-5}$$

> **符号速译**：$\|\hat{\mathbf{s}}\|_2^2$ 为增强波形总能量，右侧依次为目标语音能量 $P_t$、残余噪声能量 $P_n$ 与正交伪影能量 $P_a$。

由此定义残余信噪比 $\mathrm{SNR}_{\mathrm{res}}$、目标信伪比 $\mathrm{SAR}_{\mathrm{tgt}}$ 与伪影加权失真比 $\mathrm{AB\text{-}SDR}$（对应 Ochiai 等人 `arXiv:2404.14860` 式 (18) 伪影幅度权重 $b > 1$ 的平方 $\lambda_{\mathrm{art}} = b^2$）：

$$
\begin{aligned}
\mathrm{SNR}_{\mathrm{res}} &= 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2}, \qquad
\mathrm{SAR}_{\mathrm{tgt}} = 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \\
\mathrm{AB\text{-}SDR}(\lambda_{\mathrm{art}}) &= 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \lambda_{\mathrm{art}}\|\mathbf{e}_{\mathrm{art}}\|_2^2}.
\end{aligned} \tag{18-6}
$$

> **符号速译**：$\lambda_{\mathrm{art}} > 1$ 放大正交处理伪影的功率惩罚权重；当 $\lambda_{\mathrm{art}} = 1$ 时式 `(18-6)` 退化为标准 SDR。

无需重训前后端，**观测回混（Observation Adding, OA）**只做一行线性混合：

$$\hat{\mathbf{y}}(\alpha) = \alpha\,\hat{\mathbf{s}} + (1 - \alpha)\,\mathbf{y}, \qquad \alpha \in [0, 1]. \tag{18-7}$$

> **符号速译与两条直觉规律**：式中 $\alpha$ 为增强语音保留权重，$\omega = 1 - \alpha$ 为原始带噪观测 $\mathbf{y}$ 的回混比例。把原声混回增强语音 $\hat{\mathbf{s}}$，立刻发生两件事：① 原声完全躺在物理画纸里、伪影为零，所以回混权重 $\alpha$ 让正交伪影能量按 $\alpha^2$ 骤降（对半混合 $\alpha = 0.5$ 时伪影功率立减四分之三）；② 原声把语音拉大、同时也把一部分自然噪声带回画面，两相权衡自然走出 U 型最优谷底。

<details>
<summary>进阶推导：OA 伪影二次衰减、信伪比单调闭式与最优点求导</summary>

因原始观测 $\mathbf{y} \in \operatorname{col}(\mathbf{A})$ 满足 $(\mathbf{I}_N - \mathbf{P}_{sn})\mathbf{y} = \mathbf{0}$，对 $\hat{\mathbf{y}}(\alpha)$ 施加伪影投影算子可得伪影功率二次衰减律：

$$\mathbf{e}_{\mathrm{art}}(\alpha) = (\mathbf{I}_N - \mathbf{P}_{sn})\bigl(\alpha\hat{\mathbf{s}} + (1 - \alpha)\mathbf{y}\bigr) = \alpha\,\mathbf{e}_{\mathrm{art}} \implies \|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2 = \alpha^2 \|\mathbf{e}_{\mathrm{art}}\|_2^2. \tag{18-8}$$

其中 $\mathbf{e}_{\mathrm{art}}(\alpha)$ 为回混后的正交伪影分量，其能量按 $\alpha^2$ 精确缩放。令样本相关投影系数 $c = \mathbf{s}^\top \mathbf{n} / \|\mathbf{s}\|_2^2$，则 $\mathbf{P}_s\mathbf{y} = (1+c)\mathbf{s}$，故目标分量随 $\alpha$ 线性变化：

$$\mathbf{s}_{\mathrm{target}}(\alpha) = \mathbf{P}_s\bigl(\alpha\hat{\mathbf{s}} + (1 - \alpha)\mathbf{y}\bigr) = \bigl(\alpha\gamma_s + (1 - \alpha)(1+c)\bigr)\,\mathbf{s}. \tag{18-9}$$

其中 $c$ 度量有限长语音与噪声的非正交相关项（完全正交时 $c = 0$），括号内系数给出回混后的有效语音幅度增益。将式 `(18-9)` 与式 `(18-8)` 能量相除，得到回混后目标信伪比的精确闭合式：

$$\frac{\|\mathbf{s}_{\mathrm{target}}(\alpha)\|_2^2}{\|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2} = \left(\gamma_s + (1+c)\frac{1 - \alpha}{\alpha}\right)^{\!2}\,\frac{\|\mathbf{s}\|_2^2}{\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \qquad \alpha \in (0, 1]. \tag{18-10}$$

其中当 $\omega = 1-\alpha$ 增大时 $(1-\alpha)/\alpha$ 严格递增，保证 $\mathrm{SAR}_{\mathrm{tgt}}$ 随回混单调爬升。设 $\mathbf{n}_\perp = (\mathbf{I}_N - \mathbf{P}_s)\mathbf{n}$ 为噪声垂直于语音轴的分量，残余噪声写作 $\mathbf{e}_{\mathrm{noise}}(\alpha) = \alpha\mathbf{e}_{\mathrm{noise}} + (1-\alpha)\mathbf{n}_\perp$。在低相关区（$\mathbf{e}_{\mathrm{noise}}^\top\mathbf{n}_\perp \approx 0$）构造伪影加权失真代价函数 $L(\alpha) = \alpha^2(\|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \lambda_{\mathrm{art}}\|\mathbf{e}_{\mathrm{art}}\|_2^2) + (1-\alpha)^2\|\mathbf{n}_\perp\|_2^2$，对 $\alpha$ 求导并令 $L'(\alpha) = 0$：

$$2\alpha\bigl(\|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \lambda_{\mathrm{art}}\|\mathbf{e}_{\mathrm{art}}\|_2^2\bigr) - 2(1-\alpha)\|\mathbf{n}_\perp\|_2^2 = 0 \implies \alpha^\star = \frac{\|\mathbf{n}_\perp\|_2^2}{\|\mathbf{n}_\perp\|_2^2 + \|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \lambda_{\mathrm{art}}\|\mathbf{e}_{\mathrm{art}}\|_2^2}.$$

其中唯一内部最优点 $\alpha^\star \in (0, 1)$ 对应下表中的 U 型谷底。

</details>

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\alpha,\; \omega = 1 - \alpha$ | 调控 | 增强语音权重与原始带噪观测回混权重 | 标量 $\in [0, 1]$，工程甜点常落 $\alpha \in [0.5, 0.7]$ |
| $\gamma_s,\; c$ | 状态 | 增强器语音增益与有限长样本语噪投影系数 | 实标量（正常增强 $\gamma_s > 0,\ 1 + c > 0$） |
| $\mathbf{s}_{\mathrm{target}}(\alpha),\; \mathbf{e}_{\mathrm{art}}(\alpha)$ | 分解 | 回混后在语音轴与正交伪影子空间上的投影分量 | $\mathbb{R}^N$，功率分别为 $P_t(\alpha), P_a(\alpha)$ |
| $\lambda_{\mathrm{art}}$ | 指标 | AB-SDR 中对正交处理伪影的功率惩罚倍数 | 实数 $> 1$（原论文取 $b \in \{1.5, 2.0\}$，本节算例取 `10.0`） |

> **网格验算（`E18-03`、`E18-04`）**：在 `E18-03` 与 `E18-04` 算例（自设 $\lambda_{\mathrm{art}}=10$ 与模拟词错率 $\mathrm{WER}_{\mathrm{proxy}} = 5.0 + 26.0 P_n/P_t + 260.0 P_a/P_t$，实际识别率须独立评测）中，纯线性 MVDR 伪影为 `0.0` 且 `SDR = AB-SDR = 13.0302 dB`；单麦激进 SE 的全网格扫描如下（伪影 $\alpha^2$ 缩放最大误差 `1.42e-14`）：

| 增强权重 $\alpha$（回混 $\omega = 1-\alpha$） | 标准 SDR（dB） | $\mathrm{SNR}_{\mathrm{res}}$（dB） | $\mathrm{SAR}_{\mathrm{tgt}}$（dB） | AB-SDR（dB） | ASR 代理 WER（%） |
|---:|---:|---:|---:|---:|---:|
| `0.0`（$\omega = 1.0$，纯原始带噪） | `3.074` | `3.074` | $+\infty$（无伪影） | `3.074` | `17.810` |
| `0.4`（$\omega = 0.6$，偏保守回混） | `6.205` | `6.358` | `20.806` | `5.026` | `13.173` |
| **`0.5`（$\omega = 0.5$，粗网格最优）** | `7.171` | `7.482` | `18.771` | **`5.068`** | **`13.094`** |
| `0.6`（$\omega = 0.4$，工程甜点） | `8.203` | `8.804` | `17.089` | `4.852` | `13.507` |
| `0.8`（$\omega = 0.2$，轻度回混） | `10.283` | `12.418` | `14.391` | `3.755` | `15.951` |
| `1.0`（$\omega = 0.0$，纯激进 SE） | **`11.446`** | **`19.174`** | `12.248` | `2.161` | **`20.809`**（逊于原声） |

![图69 SE-ASR 失配悖论：Iwamoto 正交投影分解、观测回混（OA）单调增 SAR 与 U 型 WER 曲线](../figures/fig69_ch14_se_asr_opd_oa.png)

> **图 69 两步导读**：① 左图 `(a)` 柱状对比中，原始带噪与线性 MVDR 伪影为零，标准 SDR 与 AB-SDR 等高（`3.07` 与 `13.03 dB`）；唯独单麦非线性 SE 的标准 SDR 冲到 `11.45 dB`，AB-SDR 却因正交伪影骤跌 `-9.3 dB` 至 `2.16 dB`。② 右图 `(b)` 以原声回混比例 $\omega = 1-\alpha$ 为横轴，绿虚线 SAR 单调攀升，红实线代理 WER 走出 U 型并在连续细扫最优点 `ω* = 0.53 (α* = 0.47)` 触底 **`13.07%`**（粗网格 `α = 0.5` 为 `13.094%`）。在 NOTSOFAR-1 与 CHiME-8（`arXiv:2401.08887`、`2407.16447`）等远场会议评测中，多麦线性前端优先；纯单麦场景则对比 OA 回混与端到端联训（如 ESPnet-SE++，`arXiv:2207.09514`）。

**耳机试听实验室（Group A：4 段增强对比，先调低音量再播放）**：四段 `3.20 s`、`16 kHz` 双声道音频采用真实普通话女声母源（`zh_female_clean.wav`）叠加真实咖啡厅人声噪声（`env_cafe_babble_real.wav`），并共享统一导出增益 `0.7594`，请重点听辨停顿间隙与清辅音过渡处的底噪质地差异：

| 试听音频链接（统一增益 `0.7594`） | 左/右耳电平（dBFS） | 听音要点与 OPD / OA 诊断 |
|---|---:|---|
| [ch15_01_noisy_reverb_input.wav](../codes/chapters/ch15/audio/ch15_01_noisy_reverb_input.wav) | `-18.33` / `-18.22` | 真实女声叠加真实咖啡厅人声噪声（`+2 dB SNR`）与 $0.35\ \mathrm{s}$ 混响尾，语流共振峰连贯完整 |
| [ch15_02_aggressive_se_musical_noise.wav](../codes/chapters/ch15/audio/ch15_02_aggressive_se_musical_noise.wav) | `-20.91` / `-20.69` | 激进非线性谱减压低背景声却在间隙爆出“金属水泡”音乐噪声与辅音孔洞（目标 $\mathrm{SAR} = 4.42\ \mathrm{dB}$） |
| [ch15_03_observation_adding_balanced.wav](../codes/chapters/ch15/audio/ch15_03_observation_adding_balanced.wav) | `-20.05` / `-19.87` | 回混 `40%` 原声（$\alpha = 0.60$）：温和底噪填平孔洞，目标 $\mathrm{SAR}$ 跃升 **`+5.12 dB`** 至 **`9.54 dB`** |
| [ch15_04_generative_clean_recon.wav](../codes/chapters/ch15/audio/ch15_04_generative_clean_recon.wav) | `-20.35` / `-20.35` | 真实普通话女声干声参考（`zh_female_clean.wav`，未运行增强模型），作为 §18.2 重建目标对照 |

> **本节失效边界**：观测回混假设增强输出与原始观测严格时间对齐且无频带相位反转（$\gamma_s > 0$）；若前端存在未对齐群延迟，线性相加会在部分频点产生相消；且在 `SNR < -5 dB` 或强竞争人声干扰下，回混原声会淹没目标词义，须转向空间分离或条件提取。

---

<a name="sec-18-2"></a>

## 18.2 生成式语音增强、单步流匹配与通用语音修复

想象给两张截然不同的清晰人像取像素平均，结果只会得到一张重影模糊的虚像；生成式增强则像从清晰人像库里挑出一张锐利照片，画面清晰，却存在挑错人的风险。在强噪声掩蔽下，同一帧带噪清辅音可能对应 `/s/`（高频峰偏低）也可能对应 `/f/`（高频峰偏高），令该帧真实干净频带值为条件随机变量 $Y$、模型单点输出为 $a$，平方风险 $\mathbb{E}[(Y-a)^2]$ 在条件均值处最小，绝对风险 $\mathbb{E}|Y-a|$ 在条件中位数处最小：

| 条件分布场景 | 最优均方估计（均值） | 最优绝对值估计（中位数） | 听感与风险对照 |
|---|---|---|---|
| 两个等概率清晰峰 `[0, 10, 0]` 与 `[0, 0, 10]` | `[0, 5, 5]`（两峰摊半） | 任一单峰或区间内点 | MSE 取平均把清辅音糊成两个半峰，听感发闷 |
| 某频带 `80%` 取 `0`、`20%` 取 `10` | 均值 `2.0`（绝对风险 `3.2`） | 中位数 `0.0`（绝对风险 `2.0`） | 均值把本应安静的频带拉出底噪，中位数更保稀疏 |

生成式增强通过学习干净语音流形分布直接从多峰条件分布中采样，避开了均值模糊，却必须回答同一道核心权衡：**如何在低信噪比下压住语言先验乱编词（音素幻觉），同时把推理步数压进实时预算？**

<a name="sec-18-2-1"></a>

### 18.2.1 三类前沿架构代表对照（2026-12 格局）

顺着“判别式高效主干 $\to$ 连续扩散与单步流匹配 $\to$ 语音大模型与语料清洗”三条主线，下表浓缩三类最具工程代表性的架构坐标（任意声音事件/乐器的提示分离见[第 8 章 §8.4](08_music-sfx-av-generation.md#sec-8-4)的 AudioSep、CLAPSep 与 Meta SAM Audio）：

| 路线类别 | 代表模型与一手出处 | 输入 $\to$ 输出载体 | 核心机制与关键取舍 | 典型适用场景 |
|---|---|---|---|---|
| **类 1 · 判别式与线性注意力骨干** | **TF-GridNet**（`2211.12433`）、**TIGER**（`2410.01469`）、**SepReformer**（`2406.05983`）、**FLASepformer**（`2508.19528`） | 波形或复数 STFT $\to$ 复数掩码 / 分离波形 | 时频全子带交互与非对称重构；`TIGER` 较 TF-GridNet 降参 `94.3%`、降算 `95.3%`；`FLASepformer` 用门控聚焦线性注意力把长音频分离压至 $\mathcal{O}(N)$ | 中高信噪比实时降噪与低延迟鸡尾酒会分离（需防 OPD 伪影） |
| **类 2 · 连续扩散、流匹配与单步修复** | **Diffiner**（`2210.17287`）、**FlowSE**（`2505.19476` / `2508.06840`）、**MeanFlowSE**（`2509.23299`）、**SonicMaster**（`2508.03448`） | 带噪谱、SSL 条件或前端粗输出 $\to$ 干净复谱 / 梅尔谱 / 潜表征 | `Diffiner` 即插即用洗掉任意前端伪影；**`MeanFlowSE`** 基于 SSL 条件与潜空间用平均速度场和 JVP 实现免蒸馏 **1-NFE 单步生成**；**`SonicMaster`** 以文本指令做音乐与全带音频母带修复（非 ASR 语音前端） | 实时低延迟流形保真（1-NFE）与指令可控音乐/全带音频母带 |
| **类 3 · 离散/混合语音大模型与清洗引擎** | **SELM**（`2312.09747`）、**LLaSE-G1**（`2503.00493`）、**UniSE**（`2510.20441`）、**Miipher-2**（`2505.04457`）、**UniPASE**（`2604.14606`） | 连续 SSL（WavLM / USM）$\to$ 编解码 token 或声码器波形 | 从纯离散 `SELM` 演进为连续特征输入；`LLaSE-G1` 双通道免任务 ID 五合一；`UniSE` 加渐进式 RL；`Miipher-2` 并行适配器离线 `RTF=0.0078`；`UniPASE` 多采样率低幻觉 | 多退化通用语音修复、多任务统一与百万小时语料离线清洗 |

<a name="sec-18-2-2"></a>

### 18.2.2 五项核心设计取舍剖析

从上表三类路线中提炼出四项核心架构演进与一项许可红线：

- **1. 连续特征输入取代硬离散量化（`SELM` $\to$ `LLaSE-G1` / `UniSE`）**：`SELM` 先对带噪 WavLM 特征做 $k$-means 硬量化再送入语言模型，低信噪比下丢失连续声学置信度，易引发说话人音色漂移与音素幻觉。`LLaSE-G1` 改用连续 WavLM 特征输入并预测 X-Codec2 输出，以双通道 I/O 免任务 ID 统一去噪、目标说话人提取（TSE）、丢包隐藏、回声消除与双人分离五大任务。
- **2. 渐进式强化学习补齐感知与保真（`UniSE`）**：`UniSE` 预测 BiCodec 离散码，并在两阶段渐进式强化学习中依次按 DNSMOS 与 WavLM 特征距离构造偏好（偏好优化推导见[第 12 章](12_multimodal-sft-and-preference.md)与[附录 C §23.1](23_appendix-advanced-math.md#sec-23-1)）。
- **3. 即插即用精修与 1-NFE 单步平均流匹配（`Diffiner` $\to$ `MeanFlowSE`）**：`Diffiner` 仅在干净语音上训练扩散先验，可串接在既有判别式前端之后替换畸变片段，但多步迭代拖累实时率。2025～2026 年的 **`MeanFlowSE`**（`arXiv:2509.23299`）衔接[第 14 章 §14.4](14_streaming-serving-edge.md#sec-14-4)的 MeanFlow 平均速度场——不再像传统扩散一步步摸黑找路，而是借 Jacobian-vector 乘积（JVP）直接学会从噪声直达干净潜表征的“区间平均直达速度”，在基于 SSL 条件与潜空间的增强中免教师蒸馏实现 **1-NFE（仅 1 次前向推理）**高保真生成，将延迟与多步音素漂移压至最低。同期 `SonicMaster`（`arXiv:2508.03448`）将条件流匹配用于音乐与全带音频母带修复（去混响、去削波、均衡与立体声修复），定位为音乐/母带工具而非 ASR 语音前端。
- **4. 百万小时离线吞吐（`Miipher-2`）与多采样率低幻觉（`UniPASE`）**：Google DeepMind 的 `Miipher-2`（`arXiv:2505.04457`）冻结覆盖 300 余语种的通用语音模型（USM），仅用并行适配器预测干净特征并由 WaveFit 还原波形；单颗 TPU v4i（bfloat16，16 kHz、30 秒片段）单段 `RTF = 0.0555`，批 8（240 秒音频）离线吞吐达 **`RTF = 0.0078`**。按 `E18-06` 64 卡满载核算清洗 $1{,}000{,}000$ 小时语料，自回归增强器（`RTF = 0.15`）需 `150,000` 加速器小时（`97.66` 天），而 `Miipher-2` 仅需 `7,800` 加速器小时（`5.08` 天，算力比 `19.23×`；真实集群须另计 I/O 与调度开销）。南京大学 `UniPASE`（`arXiv:2604.14606`）先合成 `16 kHz` 波形再经 PostNet 扩至 `48 kHz` 并重采样回原采样率，其扩展系统获 ICASSP 2026 URGENT 客观评估第一，但高客观分仍须单独复核带噪词级保真度。

> **开源许可分层警示（`X-Codec2` 传染边界）**：`LLaSE-G1`（ASLP-Lab）代码仓虽然标明 Apache-2.0，但其默认依赖的上游 **X-Codec2 权重附带 `CC-BY-NC-4.0` 非商业许可**。商用部署前须替换为商业清白编解码器并复核四层依赖（完整清单见[第 15 章 §15.5.2](15_evaluation-benchmarks-selection.md#sec-15-5-2)与 [`HB-06`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）。

<a name="sec-18-2-3"></a>

### 18.2.3 低信噪比音素幻觉边界与 URGENT 指标—感知裂谷

在 `-5 dB` 街头车流中，用户报出人名 `"Kobe"` 或验证码 `"3-7-2"`。若前端硬量化丢掉了微弱声学置信度，语言模型便会凭高频语法先验自信地合成出音质清脆却内容篡改的 `"code"`。

零 GPU 实验 `E18-05` 在 $\mathbb{R}^4$ 单位超球面 $V=8$ 个音素原型与二元语法转移先验（含 `35%` 偏离高频习惯的专有名词/数字跳转，`60` 句×`16` 帧，种子 `1405`）上，横跨 `-10` 至 `+10 dB` 对比了判别式 MMSE 收缩、硬离散输入 SELM 与连续高斯似然混合 LM：

| 输入 SNR | 判别式（离流形 MSE / 错误率） | 离散输入 SELM（错误率 / 幻觉率） | 连续混合输入（错误率 / 幻觉率） | 生成式离流形 MSE |
|---:|---:|---:|---:|---:|
| **`-10 dB`** | `0.1638` / `74.79%` | `81.46%` / **`58.78%`** | `72.29%` / **`28.56%`** | **`0.0000`** |
| **`-5 dB`** | **`0.1271`** / `53.96%` | `71.15%` / **`48.22%`** | `50.42%` / **`15.11%`** | **`0.0000`** |
| `0 dB` | `0.0981` / `29.27%` | `48.96%` / `31.44%` | `25.42%` / `4.00%` | `0.0000` |
| `+5 dB` | `0.0563` / `2.92%` | `26.77%` / `19.11%` | **`2.60%`** / **`0.00%`** | `0.0000` |
| `+10 dB` | `0.0230` / `0.00%` | `19.38%` / `14.89%` | **`0.00%`** / **`0.00%`** | `0.0000` |

![图162 生成式语音增强在 -10 至 +10 dB 信噪比下的音素幻觉悬崖与 -5 dB 多维 URGENT 评测剖面](../figures/fig162_ch15_gen_se_hallucination_urgent.png)

> **图 162 双栏导读（从“幻觉悬崖”看懂“URGENT 多维剖面”）**：
>
> - **左栏 `(a)` 跨信噪比幻觉悬崖**：离散输入 SELM 在 `-10 dB` 与 `-5 dB` 幻觉率飙升至 **`58.78%`** 与 **`48.22%`**；保留连续声学似然的混合架构在 `-5 dB` 把幻觉压降 **`3.19×`** 至 `15.11%`，于 `+5 dB` 清零且音素错率（`2.60%`）反超判别式基线（`2.92%`）。
> - **右栏 `(b)` `-5 dB` 多维 URGENT 剖面拆解**：右图把四项原始指标统一换算到 `0–100%`（越高越好：流形自然度与信号重建按 `(1 - MSE)×100%`，内容保真与零幻觉按 `100% - 错率`）。重点盯住两处反差——两类生成模型在**流形自然度**上稳拿满分 `100%`（离流形 MSE `0.0000`，代表听感像极了干净真人，即便说错了词；判别式仅 `0.1271` 折合 `87%`），但在**信号重建与内容保真**维度，SELM（重建 MSE `0.3917` 折合 `61%`）与混合方案（`0.2495` 折合 `75%`）均落后于判别式（`0.1851` 折合 `81%`）。这正是“听起来很清脆、其实悄悄改了字”的直观几何画像。

这一结构直接对应 **URGENT 2024～2026 挑战赛**（`2506.01611`、`2505.23212`、`2601.13531`）揭示的**指标—感知裂谷**：在客观评估中判别式与判别—生成混合系统占优，而在主观盲听中部分生成式系统更受听者偏好；`E18-06` 的 6 系统算例给出侵入式 SI-SDR 与模拟 MOS 的 Spearman 秩相关系数为 **`-0.4857`**。对照[第 15 章](15_evaluation-benchmarks-selection.md)四条音频评测红线，生成式增强上线必须把同口径 WER/PER、说话人相似度（区分 `SIM-o` 与 `SIM-r`）与同组盲听三线并查；在法庭、医疗与金融报数场景须加挂保真门控。

---

<a name="sec-18-3"></a>

## 18.3 空间音频大模型、一阶全景声（FOA/AmbiX）与单麦微结构传感

人类靠双耳和头部微动感知三维声场，而多数主流音频大模型在入口处会把多通道音频强行混缩为单声道，瞬间擦除全部三维几何线索。本节按章首统一的右手坐标系（方位角 $\phi$ 正前 $0^\circ$、左正右负；仰角 $\theta_{\mathrm{el}}$ 水平 $0^\circ$、上正下负），从双耳混淆锥过渡到 **AmbiX 一阶全景声（FOA）**与空间音频大模型谱系。

<a name="sec-18-3-1"></a>

### 18.3.1 核心组 4 与组 5：双耳混淆锥、AmbiX FOA 编码与有功声强 3D 定位

人类定位声源依赖三条物理线索（详参姊妹书第 2 章与第 18 章）：低频（`< 1.5 kHz`）主导的**双耳时间差（ITD）**、高频（`> 1.5–2 kHz`）头颅遮挡产生的**双耳声级差（ILD）**（高频头影典型 `10–20 dB`，过渡频段约 `6 dB` 起），以及外耳廓褶皱刻出的**头部相关传递函数（HRTF）**（工程封装标准为 SOFA 2.1 / AES69-2022）。按球头半径 $a_{\mathrm{head}} = 0.0875\ \mathrm{m}$、声速 $c = 343.0\ \mathrm{m/s}$，令水平方位角 $\phi$ 对应的横向角 $\alpha_{\mathrm{lat}} = \arcsin(\sin\phi) \in [-\pi/2, +\pi/2]$，**Woodworth 球头衍射公式**由自由空间切线段 $a_{\mathrm{head}}\sin\alpha_{\mathrm{lat}}$ 与贴头爬行弧长 $a_{\mathrm{head}}\alpha_{\mathrm{lat}}$ 相加给出：

$$\tau_{\mathrm{ITD}}(\phi) = \frac{a_{\mathrm{head}}}{c}\bigl(\alpha_{\mathrm{lat}} + \sin\alpha_{\mathrm{lat}}\bigr). \tag{18-11}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\tau_{\mathrm{ITD}}(\phi)$ | 输出 | 声源位于水平方位角 $\phi$ 时的双耳到达时间差（左耳早到取正） | 秒（常换算为毫秒），$[-0.656, +0.656]\ \mathrm{ms}$ |
| $a_{\mathrm{head}}$ | 几何 | 成人等效刚性球头半径 | 米，标准取值 $0.0875\ \mathrm{m}$ |
| $c$ | 物理 | 空气声速 | 米/秒，常温标准取值 $343.0\ \mathrm{m/s}$ |
| $\alpha_{\mathrm{lat}}$ | 角度 | 声源相对双耳正中面的侧向夹角 $\arcsin(\sin\phi)$，**代入必须用弧度** | 弧度 $\in [-\pi/2, +\pi/2]$（如 $+45^\circ$ 取 $\pi/4$） |

> **符号速译与两项防呆注**：
>
> - **不可约掉 $\arcsin(\sin\phi)$**：正因为 $\sin 135^\circ = \sin 45^\circ$，$\arcsin(\sin 135^\circ) = 45^\circ$ 会把背后声源镜像折返到前半球，这正是纯双耳分不清前后的代数根源。代入式 `(18-11)` 时首项 $\alpha_{\mathrm{lat}}$ 必须取**弧度**：以正左 $\phi = +90^\circ$ 为例，$\alpha_{\mathrm{lat}} = \pi/2 \approx 1.5708\,\mathrm{rad}$，算得 $\frac{0.0875}{343}(\pi/2 + 1) \approx \mathbf{0.656\,\mathrm{ms}}$。
> - **低频与高频双工边界**：式 `(18-11)` 适用于中高频衍射；低频（`< 500 Hz`）Kuhn 近似为 $\tau_{\mathrm{ITD}}^{\mathrm{LF}} \approx 3\frac{a_{\mathrm{head}}}{c}\sin\alpha_{\mathrm{lat}}$（小角斜率 `1.5×`）。频率越过 `~0.8–1.5 kHz` 后半波长短于两耳 `17.5 cm` 间距，晚到 `0.1` 与 `1.1` 周期波峰重合（相位缠绕），定位主导权交棒给头影 ILD（双工理论）。

**前后混淆锥（Cone of Confusion）**：将左前 $\phi = +45^\circ$ 与左后 $\phi = +135^\circ$ 代入式 `(18-11)`，二者共享 $\sin\phi = \sqrt{2}/2$、$\alpha_{\mathrm{lat}} = \pi/4$，给出完全相等的 $\tau_{\mathrm{ITD}} = \mathbf{+0.3807\ \mathrm{ms}}$（同理 `+30°` 与 `+150°` 均给出 **`+0.2611 ms`**，前后差精确为 **`0.0 ms`**）。缺少个体化耳廓 HRTF 或转头动作时，纯双耳无法区分前后。

![图153 双耳定位物理直觉：ITD 路径差与 ILD 头影、前后混淆锥及 4 通道 FOA 破局](../figures/fig153_concept_binaural_itd_ild_cone.png)

> **图 153 两步导读**：① 左图 `(a)` 展示近耳直达与远耳绕射路程差 $\Delta d = d_L - d_R$ 产生 ITD，阴影区阻挡高频形成 ILD；② 右图 `(b)` 中红色圆锥面同时穿过对称前后两点 $S_1, S_2$（$\Delta d_1 = \Delta d_2$），构成双耳盲区；右侧 4 通道 FOA 在单声源主导时借助 $\operatorname{Re}(W_{\mathrm{FOA}}^* X)$ 的前正后负符号（交叉项为零时不判前后）单帧破局。

#### 核心式 4：AmbiX（ACN/SN3D）一阶全景声四通道编码（`E18-07`）

**直觉画面**：为了摆脱个体耳廓差异、单帧覆盖全三维球面，工业界采用 **AmbiX 一阶全景声（FOA）**——在空间同一点放 1 支全向声压话筒 $W_{\mathrm{FOA}}$（四面增益恒为 `+1`）和 3 支互相垂直的 8 字形偶极子振速话筒 $(X, Y, Z)$。8 字形偶极子的物理特性是双面反相拾音：声波从正面撞击振膜输出**正电压**，从背面撞击反推振膜输出**负电压**，从正侧面掠过则两侧气压抵消输出 `0`。其中 **ACN** 规定通道顺序固定为 $[W_{\mathrm{FOA}}, Y, Z, X]$，**SN3D** 规定零阶与一阶峰值归一化系数全为 `1`（不必像旧 FuMa 对 $W_{\mathrm{FOA}}$ 乘 $1/\sqrt{2}$）。全局符号 `N6` 约定用 $W_{\mathrm{FOA}}$ 避免与权重矩阵 $\mathbf{W}$ 冲突，粗体 $\mathbf{u}, \mathbf{v}, \mathbf{I}_a$ 对应[附录 C §23.4](23_appendix-advanced-math.md#sec-23-4)的矢量记号。

**极小手算玩具例**：一束窄带平面波从正左方水平来波 $(\phi = +90^\circ, \theta_{\mathrm{el}} = 0^\circ)$，单位来波向量 $\mathbf{u} = [0, 1, 0]^\top$，四通道即刻等于 $[W_{\mathrm{FOA}}, Y, Z, X]^\top = [s, s, 0, 0]^\top$；若移到左前 $(\phi = +45^\circ, \theta_{\mathrm{el}} = 0^\circ)$ 则为 $[1, 0.707, 0, +0.707]^\top s$，移到左后 $(\phi = +135^\circ, \theta_{\mathrm{el}} = 0^\circ)$ 时 $X$ 立刻反号为 `-0.707 s`，一眼区分前后。

对任意三维方向 $(\phi, \theta_{\mathrm{el}})$ 入射的单声源 $s[n]$，AmbiX（ACN/SN3D）编码方程为：

$$
\mathbf{b}_{\mathrm{AmbiX}}[n] = \begin{bmatrix} W_{\mathrm{FOA}}[n] \\ Y[n] \\ Z[n] \\ X[n] \end{bmatrix} = \begin{bmatrix} 1 \\ \cos\theta_{\mathrm{el}}\sin\phi \\ \sin\theta_{\mathrm{el}} \\ \cos\theta_{\mathrm{el}}\cos\phi \end{bmatrix} s[n] = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} s[n]. \tag{18-12}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{b}_{\mathrm{AmbiX}}[n]$ | 输出 | 采样点 $n$ 处的 4 通道 AmbiX 一阶全景声信号矢量 | $\mathbb{R}^4$，严格按 ACN 通道序 `[0:W, 1:Y, 2:Z, 3:X]` |
| $W_{\mathrm{FOA}}[n]$ | 全向 | 零阶球谐声压通道（各向同性，携带声源响度与相位参考） | 标量，SN3D 增益恒为 `1` |
| $Y[n],\; Z[n],\; X[n]$ | 偶极子 | 一阶三轴 8 字形通道（依次指向正左 $+y$、正上 $+z$、正前 $+x$） | 实标量，幅值比由单位方向向量分量给出 |
| $\mathbf{u} = [u_x, u_y, u_z]^\top$ | 几何 | 由统一坐标 $(\phi, \theta_{\mathrm{el}})$ 决定的三维单位来波方向向量 | $\mathbb{R}^3$，$\Vert \mathbf{u}\Vert _2 = 1$ |
| $s[n]$ | 声源 | 单通道干声源时域波形 | 实标量 |

#### 核心式 5：有功声强矢量三维定位与声场扩散度（`E18-07`）

**直觉画面**：全向通道 $W_{\mathrm{FOA}}$ 对应声压，偶极子三元组 $\mathbf{v} = [X, Y, Z]^\top$ 对应三维空气质点振速（反号归一化）。为什么要把 $W_{\mathrm{FOA}}$ 先取复共轭、乘以 $\mathbf{v}$ 再取实部？声波向前传播时，气压高低（$W_{\mathrm{FOA}}$）与空气前后推挤速度（$\mathbf{v}$）步调一致（同相位），复共轭相乘让两者的公共相位 $e^{-\mathrm{j}\theta}e^{+\mathrm{j}\theta} = 1$ 抵消，实部留下纯粹的能量流方向（声学坡印廷矢量）。反之，墙面来回反弹形成的原地晃动驻波相位差恰好为 $90^\circ$，相乘变成纯虚数，取实部后自动归零，从而干净滤除无功驻波干扰。

在 STFT 时频域令声压谱为 $W_{\mathrm{FOA}}[k, \ell]$、振速谱矢量为 $\mathbf{v}[k, \ell] = [X[k,\ell], Y[k,\ell], Z[k,\ell]]^\top$，定义有功声强矢量与声能密度：

$$
\begin{aligned}
\mathbf{I}_a[k, \ell] &= \operatorname{Re}\!\Bigl(W_{\mathrm{FOA}}^*[k, \ell]\,\mathbf{v}[k, \ell]\Bigr) \in \mathbb{R}^3, \\
E[k, \ell] &= \frac{1}{2}\Bigl(\bigl|W_{\mathrm{FOA}}[k, \ell]\bigr|^2 + \|\mathbf{v}[k, \ell]\|_2^2\Bigr) \ge 0.
\end{aligned} \tag{18-13}
$$

> **符号速译**：$\mathbf{I}_a[k,\ell]$ 为时频点 $(k,\ell)$ 处的三维有功声强矢量，上标 $*$ 表示复共轭，$E[k,\ell]$ 为归一化局部声能密度。

代入单平面波模型 $W_{\mathrm{FOA}}[k,\ell] = S[k,\ell]$、$\mathbf{v}[k,\ell] = \mathbf{u}\,S[k,\ell]$（$\|\mathbf{u}\|_2^2 = 1$），零跳步化简得：

$$
\begin{aligned}
\mathbf{I}_a[k, \ell] &= \operatorname{Re}\!\bigl(|S[k, \ell]|^2 \mathbf{u}\bigr) = |S[k, \ell]|^2 \mathbf{u}, \\
E[k, \ell] &= \frac{1}{2}\bigl(|S[k, \ell]|^2 + \|\mathbf{u}\|_2^2 |S[k, \ell]|^2\bigr) = |S[k, \ell]|^2.
\end{aligned} \tag{18-14}
$$

> **符号速译**：单平面波下每个时频点的声强模长与声能密度严格相等，均等于源功率谱 $|S[k,\ell]|^2$，方向精确指向 $\mathbf{u}$。

对时频网格求和得全局声强 $\bar{\mathbf{I}}_a = [I_x, I_y, I_z]^\top = \sum_{k,\ell} \mathbf{I}_a[k, \ell]$ 与总声能 $\bar{E} = \sum_{k,\ell} E[k, \ell]$，反解三维方位角、仰角与**声场扩散度** $\psi$：

$$\hat{\phi} = \operatorname{atan2}(I_y, I_x), \qquad \hat{\theta}_{\mathrm{el}} = \operatorname{atan2}\!\left(I_z,\ \sqrt{I_x^2 + I_y^2}\right), \qquad \psi = 1 - \frac{\|\bar{\mathbf{I}}_a\|_2}{\bar{E}}. \tag{18-15}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\bar{\mathbf{I}}_a = [I_x, I_y, I_z]^\top$ | 中间量 | 跨时频网格累加的三维全局有功声强矢量 | $\mathbb{R}^3$，指向主导直达声方向 |
| $\bar{E}$ | 中间量 | 跨时频网格累加的总声能密度（恒满足 $\Vert \bar{\mathbf{I}}_a\Vert _2 \le \bar{E}$） | 非负实标量 |
| $\hat{\phi},\; \hat{\theta}_{\mathrm{el}}$ | 目标 | 估计的水平方位角（左正右负）与仰角（上正下负） | 弧度或度，$\hat{\phi}\in(-180^\circ,180^\circ]$，$\hat{\theta}_{\mathrm{el}}\in[-90^\circ,90^\circ]$ |
| $\psi$ | 诊断 | 声场扩散度（衡量直达声清晰度与房间混响漫反射比例） | 无量纲 $\in [0, 1]$，自由场为 `0`，各向同性漫反射为 `1` |

> **风向仪直觉与有界核验（`E18-07`）**：扩散度 $\psi = 1 - \|\bar{\mathbf{I}}_a\|_2/\bar{E}$ 就像一台三维风速仪——四面刮乱风时各向风矢抵消、净风向为 `0`，得 $\psi = 1$（强混响漫反射）；单方向吹直风时净风向等于总风能，得 $\psi = 0$（无混响直达声）。由柯西与均值不等式，逐频点有 $\|\mathbf{I}_a[k,\ell]\|_2 \le |W_{\mathrm{FOA}}|\|\mathbf{v}\|_2 \le \frac{1}{2}(|W_{\mathrm{FOA}}|^2 + \|\mathbf{v}\|_2^2) = E[k,\ell]$，跨时频累加再套三角不等式无条件保证 $\psi \in [0, 1]$。自由场单源代入 `E18-07` 三组方向 `(45°, 0°)`、`(-60°, 30°)`、`(135°, -20°)`，最大大圆角误差精确 **`0.0000°`**、$\psi = \mathbf{0.0000}$；而在 24 源斐波那契球面漫反射场中，$\mathbb{E}[\mathbf{u}] = \mathbf{0}$，实测扩散度高达 **`0.9783`**，逼近理想极限 `1.0`。

<a name="sec-18-3-2"></a>

### 18.3.2 单声道混缩空间坍缩与独立通道编码伪扩散度

用两组角度的算术检验单声道混缩的后果：同一段语音 $s[n]$ 放在正前 $(\phi=0^\circ, \theta_{\mathrm{el}}=0^\circ)$ 得 $\mathbf{b}(0^\circ) = [s, 0, 0, s]^\top$，放在正左 $(\phi=+90^\circ, \theta_{\mathrm{el}}=0^\circ)$ 得 $\mathbf{b}(90^\circ) = [s, s, 0, 0]^\top$。若仅保留全向 $W_{\mathrm{FOA}}$，两方向波形逐点相同；若四通道求算术平均，两者均产出 $0.5\,s[n]$，相距 $90^\circ$ 的说话人混缩后连振幅都完全一致。这背后是三条严格的空间坍缩规律（`E18-08`）：

- **单通道 $W_{\mathrm{FOA}}$ 零 Fisher 信息**：Fisher 信息本质上是“测量信号随角度变化的灵敏度平方”。自由场中 $W_{\mathrm{FOA}}[n] = s[n]$ 与来波角度无关，偏导恒为零；按数据处理不等式，上游灵敏度一旦归零，后续网络参数再大也凭空变不出方向信息（均匀方位先验下最短圆弧误差期望退化至 $90^\circ$）：

$$\frac{\partial W_{\mathrm{FOA}}[n]}{\partial \phi} \equiv 0, \qquad \frac{\partial W_{\mathrm{FOA}}[n]}{\partial \theta_{\mathrm{el}}} \equiv 0 \implies \mathcal{I}_{\mathrm{Fisher}}(\phi, \theta_{\mathrm{el}}) = \mathbf{0}_{2\times 2}. \tag{18-16}$$

> **符号速译**：$\mathcal{I}_{\mathrm{Fisher}}(\phi, \theta_{\mathrm{el}})$ 为关于方位角与仰角的 $2\times 2$ 费舍尔信息矩阵；矩阵全零意味着方向互信息归零。

- **四通道标量平均等值锥**：算术平均 $\bar{x}[n] = \frac{1}{4}(1 + u_x + u_y + u_z)s[n]$ 把二维球面压成单一增益标量，`(30°, 15°)` 与 `(60°, 15°)` 共享同一 $u_x + u_y$，`E18-08` 实测两方向混缩波形 $L_2$ 差精确为 **`0.0`**。
- **四通道独立编码伪扩散度**：即使保留 4 通道，若各通道分别经过独立声码器引入均匀相位误差 $\Delta\phi_c \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$，把相位差用欧拉公式和两角差余弦拆开，再利用两通道独立及奇函数期望 $\mathbb{E}[\sin\Delta\phi_c] = 0$，有功声强期望按 $\operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$ 衰减：

$$
\begin{aligned}
\mathbb{E}\!\left[\operatorname{Re}\!\left(W_{\mathrm{FOA}}^* \mathbf{v} e^{\mathrm{j}(\Delta\phi_v - \Delta\phi_w)}\right)\right]
&= |S|^2 \mathbf{u}\,\mathbb{E}\!\left[\cos(\Delta\phi_v - \Delta\phi_w)\right] \\
&= |S|^2 \mathbf{u}\,\Bigl(\mathbb{E}[\cos\Delta\phi_v]\,\mathbb{E}[\cos\Delta\phi_w] + \underbrace{\mathbb{E}[\sin\Delta\phi_v]}_{0}\underbrace{\mathbb{E}[\sin\Delta\phi_w]}_{0}\Bigr)
= |S|^2 \mathbf{u}\,\left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2}.
\end{aligned} \tag{18-17}
$$

> **符号速译**：$\Delta\phi_w, \Delta\phi_v$ 分别为 $W_{\mathrm{FOA}}$ 与偶极子通道的独立随机相位误差，$|S|^2$ 为源功率，相位抖动不削减声能密度 $\bar{E}$ 却直接压低有功声强模长。

由此在自由场干声中凭空造出**伪扩散度（Artificial Diffuseness）**：

$$\psi_{\mathrm{art}}(\sigma_\phi) = 1 - \left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2}. \tag{18-18}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathcal{I}_{\mathrm{Fisher}}(\phi, \theta_{\mathrm{el}})$ | 信息量 | 关于水平方位角与仰角的 $2\times 2$ 费舍尔信息矩阵 | $\mathbb{R}^{2\times 2}$，全零即方向信息归零 |
| $\Delta\phi_w,\; \Delta\phi_v$ | 扰动 | $W_{\mathrm{FOA}}$ 与偶极子通道各自独立的随机编码相位误差 | 弧度，均服从 $\mathcal{U}[-\sigma_\phi, +\sigma_\phi]$ |
| $\sigma_\phi$ | 参数 | 独立通道均匀相位抖动半宽，**公式代入必须用弧度** | 弧度 $\in [0, \pi]$（如 $90^\circ = \pi/2\ \mathrm{rad}$） |
| $\psi_{\mathrm{art}}(\sigma_\phi)$ | 指标 | 独立通道编码在自由场干声上凭空制造的虚假混响扩散度 | 无量纲 $\in [0, 1]$，理想保相为 `0` |

> **符号速译与手算例**：$\sigma_\phi$ 代入式 `(18-17)`～`(18-18)` 必须换算为弧度；取 $\sigma_\phi = 90^\circ = \pi/2\,\mathrm{rad}$ 时，$\frac{\sin(\pi/2)}{\pi/2} = \frac{2}{\pi} \approx 0.6366$，平方得 $0.4053$，故 $\psi_{\mathrm{art}}(\pi/2) = 1 - 4/\pi^2 = \mathbf{0.5947}$。

在 `E18-08` 中（跨时频先平均声强矢量再求范数），四档相位抖动实测与理论值紧密吻合：

| 独立通道相位抖动 $\sigma_\phi$ | 声强保留率 $\lVert\bar{\mathbf{I}}_a\rVert/\bar{E}$ | 实测伪扩散度 $\psi$ | 理论伪扩散度 $1 - (\sin\sigma_\phi/\sigma_\phi)^2$ | 3D 方位角误差 |
|---:|---:|---:|---:|---:|
| `0°`（联合保相 FOA） | `1.0000` | `0.0000` | `0.0000` | `0.000°` |
| `20°` | `0.9599` | `0.0401` | `0.0400` | `0.040°` |
| `45°` | `0.8136` | `0.1864` | `0.1894` | `0.198°` |
| **`90°`（独立 RVQ 声码器）** | **`0.4046`** | **`0.5954`** | **`0.5947`**（$= 1 - 4/\pi^2$） | `0.858°`（单帧发散） |

![图70 一阶全景声（FOA/AmbiX）有功声强定位、单声道混缩空间坍缩与独立编码伪扩散度曲线](../figures/fig70_ch14_foa_spatial_collapse.png)

> **图 70 两步导读**：① 左图 `(a)` 极坐标按统一右手系以正前 `0°` 朝上、逆时针左正右负（图内周向刻度按 `0°–360°` 排布，右前 `-60°` 同步注为 `300°`，径向刻度 `0.25–1.0` 为归一化声强模长 $\|\bar{\mathbf{I}}_a\|_2/\bar{E}$），绘出 `+45°`、`+135°` 与 `-60°` 的完整 FOA 声强箭头；一旦单声道混缩仅留 $W_{\mathrm{FOA}}$，箭头瞬间塌缩至圆心红叉 `||I_a|| = 0`。② 右图 `(b)` 横轴最大相位抖动记号 $\Delta\phi$ 对应正文 $\sigma_\phi$，蓝线为理论式 `(18-18)`，红点为每次 `4,000` 抽样的独立相位扰动实测，`90°` 处分别落于 `0.5947` 与 `0.5965`，把干声扭曲成近 `60%` 扩散度的强混响大厅。

**耳机试听实验室（Group B：3 段 AmbiX FOA 双耳空间对比，请佩戴立体声耳机并先调低音量）**：三段 `3.20 s`、`16 kHz` 双声道音频（`Ch0=左 / Ch1=右`）基于真实普通话女声母源（`zh_female_clean.wav`）并共享统一导出增益 `1.1134`，依次切换即可亲耳对比左前、右前与单声道塌缩回颅内正中：

| 双耳试听链接（统一增益 `1.1134`） | 左/右耳电平（dBFS） | 双耳声级差 ILD（dB） | 听音要点与物理指标 |
|---|---:|---:|---|
| [ch15_05_binaural_left_45deg_foa.wav](../codes/chapters/ch15/audio/ch15_05_binaural_left_45deg_foa.wav) | `-19.87` / `-23.03` | **`+3.166`** | FOA `+45°` 左前真实女声：左耳更响且早到 `+0.38 ms` ITD，声像清晰锁在左前 |
| [ch15_06_binaural_right_45deg_foa.wav](../codes/chapters/ch15/audio/ch15_06_binaural_right_45deg_foa.wav) | `-23.03` / `-19.87` | **`-3.166`** | FOA `-45°` 右前精确镜像：右耳更响且早到 `-0.38 ms` ITD，声像跳至右前 |
| [ch15_07_mono_downmix_spatial_collapse.wav](../codes/chapters/ch15/audio/ch15_07_mono_downmix_spatial_collapse.wav) | `-22.53` / `-22.53` | **`0.000`** | 同一 `+45°` 音频仅留 $W_{\mathrm{FOA}}$ 单声道混缩：左右耳逐点相同，声像塌回正中 |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1" data-sim-title="Lab 6B 互动微模拟器：4 通道 FOA 空间声场与单声道坍缩实时试听">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 6B 4 通道 FOA 方位罗盘与单声道坍缩实时试听
      <span class="sim-embed-sub">展开后请切换至面板 B（Tab 6B），在 4 通道 FOA 模式下交替点击 +45° FL 与 +135° BL 验证混淆锥破局（ITD 冻结在 +0.381 ms 而 X 由 +0.71 翻为 -0.71）、拖动仰角滑块核对 Z = sin θ_el，再切换单声道混缩反例观察方向 Fisher 信息清空与声像缩回正中</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 6B 三步动手验证（戴耳机并先调低音量）**：① 先点 `+45° FL` 与 `+135° BL` 对比 ITD 冻结与 $X$ 符号翻转；② 点击顶部红色反例按钮 **`反例 B：单声道混缩`**（页面自动切入 6B 面板），再按播放键——立刻亲耳听到原本定位在侧方的 3D 声像瞬间塌陷回大脑正中（`ITD = 0.000 ms, ILD = 0.00 dB`，有功声强矢量归零）；③ 恢复 4 通道并拖动仰角滑块核对 $Z = \sin\theta_{\mathrm{el}}$ 变化。

<a name="sec-18-3-3"></a>

### 18.3.3 空间音频大模型谱系、DCASE Stereo SELD 与 SING 单麦物理微结构

2024～2026 年的空间音频感知与生成沿着双耳、4 通道 FOA 与单麦物理微结构三条路径并行演进。同期 DCASE 挑战赛把定位基准从专用全景阵拓展到日常双声道视频：**DCASE 2025 Task 3 Stereo SELD**（`arXiv:2507.12042`）引入立体声距离估计与画面内外判断，同期 SELD 研究向全景语义声学成像演进（代表方法如 `SAID`，`arXiv:2609.31492`）：

| 代表模型 / 基准（一手出处） | 空间输入形态 | 核心空间编码与融合机制 | 解锁的核心能力 |
|---|---|---|---|
| **Spatial-AST & BAT**（`2402.01591`） | 双耳 2 通道 | 左右梅尔谱与 IPD 正余弦梅尔投影 $\to$ Spatial-AST $\to$ LLaMA-2-7B | 声音类别、方向、距离与空间问答 |
| **ELSA**（`2409.11369`）与 `2406.07914` | 4 通道 FOA / 多麦 | 空间对比学习（Spatial CLAP）与显式有功声强适配器 | 联合编码语义、3D 方向、距离与混响，按方向提取语音 |
| **SING**（`2504.08907`） | **单麦 + 物理微腔** | 非对称微腔 `2–7.5 kHz` 方向性谱凹口 + Whisper + LoRA LLaMA-3.2-3B | 零多麦阵列实现可穿戴定位与识别（*OmniTalk* `25.72°` / `5.3` WER） |
| **DCASE 2025 Stereo SELD 与 SAID**（`2507.12042` / `2609.31492`） | 消费级立体声视频 / 4 通道全景 | 立体声方位距离与画面内外检测；同期 SELD 研究向全景语义声学成像演进（代表方法如 `SAID`） | 贴近普通双声道手机与全景相机的三维声源事件定位基准 |
| **Sci-Phi**（`2510.05542`）与 **Spatial-Omni**（`2606.10738`） | 4 通道 FOA（AmbiX） | 空间—频谱双编码器 / 热插拔轻量 FOA 声强编码器（SO-Encoder） | 多声源方位距离响度与 $C_{50}/T_{60}$ 描述；免重训主干注入三维感知 |
| **MiDashengLM-Spatial**（`2610.11156`，代码与权重 Apache-2.0，训练数据以各自上游许可为准） | 双耳 / 多通道 + 单声道兼容 | 保留原语义分支，向新增 `Spatial-Dasheng` 空间编码器多深度注入语义条件 | 开源统一模型兼顾通用单声道理解与双耳方位、距离和运动推理 |
| **SAIL**（`2609.34347`）与 **HLR-LLM**（`2610.21588`） | 双耳 / 视听双耳分支 | 声学—空间解耦双流 Q-Former（SAIL）；听辨 $\to$ 定位 $\to$ 推理（HLR） | 声源属性精准绑定与跨视角三维场景空间推理 |

在空间音频生成与动态评测侧，2022～2026 年的代表系统可收束为三行微型矩阵：

| 延伸方向 | 代表系统与一手出处 | 核心能力与评测焦点 |
|---|---|---|
| **单声道 $\to$ 双耳合成** | **BinauralGrad**（`2205.14807`）$\to$ **BinauralFlow**（`2505.22865`） | 从两阶段扩散演进至流式条件流匹配双耳渲染 |
| **文本 / 全景 3D 音频生成** | **SpatialSonic**、**OmniAudio**（`2504.14906`）、**Audible World Models**（`2609.38444`） | 从文本或 360° 全景视频端到端生成 4 通道 FOA 声场 |
| **多人交互与听者运动评测** | **SAVVY**、方向性多说话人 LLM（`2506.05414`、`2602.07211`）、**MovingListenerBench**（`2612.19604`） | 多人定向对话与听者转头后的相对方位推理校验 |

#### SING 单麦物理微结构传感机制与窄带失效边界（`E18-10`）

超轻眼镜或胸针难以容纳 4～8 支同步麦。**SING**（`arXiv:2504.08907`）仅用 1 支单麦，在外部包裹 3D 打印的非对称微腔壳体（程差 $\Delta L \approx 1\text{–}4\ \mathrm{cm}$），受人耳廓 HRTF 启发在 `2–7.5 kHz` 刻出随水平方位角 $\phi$ 唯一漂移的方向性频谱凹口：

$$Y_{\mathrm{SING}}(f) = H_{\mathrm{SING}}(f, \phi)\,S(f) + N(f) \tag{18-19}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $Y_{\mathrm{SING}}(f)$ | 观测 | 单麦经微腔壳体拾取到的频域复频谱 | $\mathbb{C}$，频率 $f$ 单位为 Hz |
| $H_{\mathrm{SING}}(f, \phi)$ | 传递 | 非对称声学微腔的方向相关传递函数，在 `2–7.5 kHz` 刻出角度凹口 | $\mathbb{C}$，随水平方位角 $\phi$ 唯一漂移 |
| $S(f),\; N(f)$ | 输入 | 原始宽带声源频谱与环境背景噪声频谱 | $\mathbb{C}$，需在凹口频段具备有效声能 |

> **声学条形码直觉与极简手算**：声波钻进非对称微腔后，一路直达振膜，另一路在壳内折返多走声程差 $\Delta L(\phi)$。当程差恰好等于半个波长（$\Delta L = \lambda/2$）时，两路波峰撞波谷相互抵消，在频谱上挖出随入射角唯一漂移的深凹槽，宛如为每个方向贴上专属的“声学条形码”。首道凹口位于 $f_{\mathrm{notch}} = c/(2\Delta L)$：取声速 $c = 343.0\,\mathrm{m/s}$、微腔程差 $\Delta L = 4\,\mathrm{cm} = 0.04\,\mathrm{m}$，代入算出 $f_{\mathrm{notch}} = \frac{343.0}{2\times 0.04} = \mathbf{4{,}287.5\,\mathrm{Hz} \approx 4.29\,\mathrm{kHz}}$，正好落在 `2–7.5 kHz` 宽带敏感区内；对数梅尔谱直接保留该凹口指纹，无需改动 Whisper 与 LLM 单通道接口，但电话窄带 `3.4 kHz` 截止会直接抹去这道方向特征。

实验 `E18-10`（单麦 $M_{\mathrm{mic}}=1$，3 条凹口分布于 `2.0–6.8 kHz`，8 个 $45^\circ$ 扇区每区 25 次共 200 次，种子 `1410`；随机基线 `12.5%` / MAE `90°`）验证了其优势与可证伪失效边界（宽带组 `15 dB` 噪声，电话代理将 `>3.4 kHz` 源幅压至 `0.02` 并与纯音组分别叠加系数 `0.18` / `0.08` 的半正态噪声，即取绝对值保非负的幅值噪声）：

| 测试声学条件（单麦 8 扇区 $360^\circ$） | 命中次数 / 总次 | 扇区准确率 | 平均角误差 MAE | 物理成因诊断 |
|---|---:|---:|---:|---|
| **`16 kHz` 宽带语音**（`0.1～7.8 kHz`） | `196 / 200` | **`98.00%`** | **`1.57°`** | 宽带完整照亮 3 条高频凹口，单麦打破前后左右歧义 |
| **电话频谱代理**（`<= 3.4 kHz`） | `117 / 200` | `58.50%` | `39.60°` | 高频衰减削弱 3 条凹口中的 2 条，可辨识度骤降 |
| **`1 kHz` 纯音窄带声源** | `24 / 200` | **`12.00%`** | **`86.40°`** | 凹口频段零能量，单麦失明（多麦相位阵仍可定位） |

![图131 FOA 一阶全景声 SO(3) 球谐旋转等变与 SING 单麦物理微结构频谱凹口传感对比](../figures/fig131_concept_foa_so3_sing_sensing.png)

> **图 131 两步导读**：① 左蓝框 `(a)` 展示 4 通道 FOA 球谐极性与 $\mathrm{SO}(3)$ 块对角旋转矩阵 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$（图中俯仰角记号 $\theta$ 对应本章统一仰角 $\theta_{\mathrm{el}}$），适合会议室、VR 与机器人；② 右橙框 `(b)` 展示 SING 单麦非对称微腔在 `2–7.5 kHz` 刻出角度指纹直接接入 Whisper + LLM，硬件仅 1 路 ADC，须避开蓝牙 HFP `8 kHz` 窄带截断。

> **本节失效边界**：多强声源同时发声且在时频上完全重叠时，单帧有功声强矢量指向合成方向而非单个声源；SING 方案在窄带纯音激励下准确率跌至 `12.00%`（随机基线 `12.5%`），此时须回退多麦相位阵列。

---

<a name="sec-18-4"></a>

## 18.4 [★★ 进阶选读] FOA 球谐 $\mathrm{SO}(3)$ 旋转等变与助听器 `≤ 5 ms` 声学延迟墙

本节聚焦可穿戴设备的两道硬物理约束：一是佩戴者转头时，如何借 $\mathrm{SO}(3)$ 群线性旋转保持三维声场与世界坐标系对齐；二是开放式助听器耳道中直达漏声与处理声叠加时，相对延迟如何决定梳状滤波凹口密度与双耳声像保真度（以下统一采用 `≤ 5 ms` 作为直通路径工程示例预算，并与练习 `E18-12` 保持一致）。

<a name="sec-18-4-1"></a>

### 18.4.1 [★★ 进阶选读] $\mathrm{SO}(3)$ Wigner-D 一阶旋转等变与头动稳定化

佩戴智能眼镜的用户向左转头 $45^\circ$ 时，原本在左方的发言人会跑进机载正前方，破坏多轮对话的声源身份绑定。一阶全景声天然构成三维旋转群 $\mathrm{SO}(3)$ 的线性表示：只需对 4 通道信号左乘一个由 IMU 姿态角决定的 $4\times 4$ 实正交矩阵，即可无损旋回世界坐标系（高阶 $n\ge 2$ 推导见[附录 C §23.4](23_appendix-advanced-math.md#sec-23-4)）。

任意三维刚体旋转由内禀 Z-Y-X 欧拉角（偏航 $\alpha_{\mathrm{yaw}}$、俯仰 $\beta_{\mathrm{pitch}}$、横滚 $\gamma_{\mathrm{roll}}$）参数化为特殊正交阵 $\mathbf{R} \in \mathrm{SO}(3)$：

$$\mathbf{R}(\alpha_{\mathrm{yaw}}, \beta_{\mathrm{pitch}}, \gamma_{\mathrm{roll}}) = \mathbf{R}_z(\alpha_{\mathrm{yaw}})\,\mathbf{R}_y(\beta_{\mathrm{pitch}})\,\mathbf{R}_x(\gamma_{\mathrm{roll}}), \qquad \mathbf{R}^\top \mathbf{R} = \mathbf{I}_3, \quad \det(\mathbf{R}) = +1. \tag{18-20}$$

> **符号速译**：$\mathbf{R}_z, \mathbf{R}_y, \mathbf{R}_x$ 依次为绕竖直、左右、前后轴的基本旋转矩阵，满足正交性与行列式 `+1` 保手性。

因零阶标量 $W_{\mathrm{FOA}}$ 在旋转下不变，而 AmbiX 采用 ACN 序 $[W_{\mathrm{FOA}}, Y, Z, X]^\top$，右下角子块写成“三步夹心翻译” $\mathbf{P}_{\mathrm{ACN}}\,\mathbf{R}\,\mathbf{P}_{\mathrm{ACN}}^\top$：从右向左作用时，① 最右边 $\mathbf{P}_{\mathrm{ACN}}^\top$ 先把 ACN 通道序 $(Y, Z, X)$ 排回常规笛卡尔序 $(X, Y, Z)$；② 中间 $\mathbf{R}$ 按日常 3D 几何完成旋转；③ 最左边 $\mathbf{P}_{\mathrm{ACN}}$ 再把结果换回 ACN 序 $(Y, Z, X)$。由此构造 $4\times 4$ 一阶 Wigner-D 旋转阵：

$$\mathbf{P}_{\mathrm{ACN}} = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) = \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{P}_{\mathrm{ACN}}\,\mathbf{R}\,\mathbf{P}_{\mathrm{ACN}}^\top \end{bmatrix} \in \mathrm{SO}(4). \tag{18-21}$$

> **符号速译与 `R_z(90°)` 分步手算**：$\mathbf{P}_{\mathrm{ACN}}$ 负责坐标轴顺序对齐。以水平左转 $\alpha_{\mathrm{yaw}} = 90^\circ$、正前声源 $\mathbf{b} = [1, 0, 0, 1]^\top$（$W_{\mathrm{FOA}}=1, Y=0, Z=0, X=1$）为例，分三步手算：
> 1. **笛卡尔旋转阵**：$\mathbf{R}_z(90^\circ) = \begin{bmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}$（把正前 $+x$ 转到正左 $+y$）。
> 2. **夹心换序**：$\mathbf{P}_{\mathrm{ACN}}\mathbf{R}_z(90^\circ)\mathbf{P}_{\mathrm{ACN}}^\top = \begin{bmatrix} 0 & 0 & 1 \\ 0 & 1 & 0 \\ -1 & 0 & 0 \end{bmatrix}$。
> 3. **四通道相乘**：$\mathbf{b}' = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 1 & 0 \\ 0 & -1 & 0 & 0 \end{bmatrix}\begin{bmatrix} 1 \\ 0 \\ 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 1 \\ 1 \\ 0 \\ 0 \end{bmatrix}$，精确对应正左方向（$W_{\mathrm{FOA}}=1, Y=1, Z=0, X=0$），且 $W_{\mathrm{FOA}}$ 与 $Z$ 严格不变。

用一句话区分“等变”与“不变”：转头 $90^\circ$ 时，声源箭头跟着转 $90^\circ$ 叫做**等变**（式 18-23），而总声能和房间混响程度纹丝不动叫做**不变**（式 18-24）。对 4 通道矩阵 $\mathbf{B}\in\mathbb{R}^{4\times N}$ 施加 $\mathbf{B}' = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\mathbf{B}$，由正交性与 STFT 线性性推出三条精确代数与物理守恒律：

$$
\begin{aligned}
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})^\top \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) &= \mathbf{I}_4, \qquad \det\!\bigl(\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\bigr) = \det(\mathbf{R}) = +1, \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2 \mathbf{R}_1) &= \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2)\,\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_1).
\end{aligned} \tag{18-22}
$$

> **符号速译**：式 `(18-22)` 保证旋转变换严格正交且满足群同态律，连续两次三维旋转等价于矩阵连乘。

$$\mathbf{I}_a\!\bigl(\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\mathbf{B}\bigr) = \operatorname{Re}\!\Bigl(W_{\mathrm{FOA}}^*\,(\mathbf{R}\mathbf{v})\Bigr) = \mathbf{R}\,\operatorname{Re}\!\bigl(W_{\mathrm{FOA}}^* \mathbf{v}\bigr) = \mathbf{R}\,\mathbf{I}_a(\mathbf{B}). \tag{18-23}$$

> **符号速译**：式 `(18-23)` 表明有功声强矢量随声场做严格同步三维旋转（$\mathrm{SO}(3)$ 等变性）。

$$E(\mathbf{B}') = \frac{1}{2}\Bigl(|W_{\mathrm{FOA}}|^2 + \|\mathbf{R}\mathbf{v}\|_2^2\Bigr) = E(\mathbf{B}), \qquad \psi(\mathbf{B}') = 1 - \frac{\|\mathbf{R}\bar{\mathbf{I}}_a\|_2}{\bar{E}} = \psi(\mathbf{B}). \tag{18-24}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $\mathbf{R}(\alpha_{\mathrm{yaw}},\beta_{\mathrm{pitch}},\gamma_{\mathrm{roll}})$ | 姿态 | 由偏航、俯仰、横滚三欧拉角合成的 3D 刚体旋转阵 | $\mathrm{SO}(3)\subset\mathbb{R}^{3\times 3}$，正交且 $\det = +1$ |
| $\mathbf{P}_{\mathrm{ACN}}$ | 置换 | 将笛卡尔轴序 $(X, Y, Z)$ 重排为 ACN 轴序 $(Y, Z, X)$ 的置换阵 | $\mathbb{R}^{3\times 3}$，满足 $\mathbf{P}_{\mathrm{ACN}}^\top \mathbf{P}_{\mathrm{ACN}} = \mathbf{I}_3$ |
| $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$ | 算子 | 作用于 4 通道 AmbiX 信号的一阶 Wigner-D 块对角旋转阵 | $\mathrm{SO}(4)\subset\mathbb{R}^{4\times 4}$，保 $W_{\mathrm{FOA}}$ 不变 |
| $\mathbf{B},\; \mathbf{B}'$ | 信号 | 旋转前后的 4 通道时域（或频域）AmbiX 信号矩阵 | $\mathbb{R}^{4\times N}$，$\mathbf{B}' = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\mathbf{B}$ |

> **符号速译与数值核验（`E18-11`）**：正交阵保欧氏范数，故总声能密度 $E$ 与扩散度 $\psi$ 在任意三维旋转下严格不变。`E18-11` 对初始方向 `(35°, 15°)` 施加复合欧拉旋转，测得正交误差 `2.22e-16`、群同态误差 `1.11e-16`、声强等变误差 `8.66e-17`、声能与扩散度误差均为 `0.0`，方位精准旋至 **`(77.5524°, 39.8134°)`**。该变换可直接用于在线 IMU 头动补偿与免重录全向数据增强。

> **本小节失效边界**：式 `(18-21)` 要求 4 通道 FOA 物理共点且低于四面体胶囊的空间混叠截止频率（半径 `1.5 cm` 胶囊在 `> 4～5 kHz` 出现有限差分偏差）；若 IMU 与音频帧时间戳失步超 `30～50 ms`，快速甩头时会引入方向拖影。

<a name="sec-18-4-2"></a>

### 18.4.2 [★★ 进阶选读] 开放式助听器的梳状滤波与低延迟神经增强

在开放式助听器或通透模式耳机中，环境直达声经通气孔直抵鼓膜（增益 $g_d$），处理通路声经麦克风、增强算法与受话器晚到 $\tau_p$ 秒（增益 $g_p$，在频域相当于乘上旋转相移因子 $e^{-\mathrm{j}2\pi f\tau_p}$）。在相差奇数个半周期的频率上，两路声反相抵消，在频谱上刻出等间距深沟——即**前馈梳状滤波**。

两路相干叠加的连续频率传递函数与幅度响应为：

$$H_{\mathrm{comb}}(f; \tau_p) = g_d + g_p\,e^{-\mathrm{j} 2\pi f \tau_p}. \tag{18-25}$$

> **符号速译**：$g_d, g_p$ 分别为直达漏声与处理通路幅度增益，$\tau_p$ 为两路相对群延迟（秒），$f$ 为频率（Hz）。

展开欧拉公式并取模：

$$
\begin{aligned}
\bigl|H_{\mathrm{comb}}(f; \tau_p)\bigr| &= \sqrt{\bigl(g_d + g_p\cos(2\pi f \tau_p)\bigr)^2 + \bigl(-g_p\sin(2\pi f \tau_p)\bigr)^2} \\
&= \sqrt{g_d^2 + g_p^2 + 2 g_d g_p \cos(2\pi f \tau_p)}.
\end{aligned} \tag{18-26}
$$

> **符号速译与峰谷过渡**：式中余弦项取最大 $\cos(2\pi f\tau_p) = +1$ 时，根号内化为 $(g_d+g_p)^2$ 得相长波峰 $g_d+g_p$；取最小 $\cos(2\pi f\tau_p) = -1$ 时，根号内化为 $(g_d-g_p)^2$ 得相消波谷 $|g_d-g_p|$，此时相位必满足 $2\pi f\tau_p = (2m+1)\pi$。

由此解出第 $m$ 道凹口频率、相邻凹口间距与理想峰谷染色深度：

$$
\begin{aligned}
f_{\mathrm{notch}, m} &= \frac{2m + 1}{2\tau_p}, \quad m = 0, 1, 2, \dots, \qquad \Delta f_{\mathrm{comb}} = \frac{1}{\tau_p}, \\
D_{\mathrm{p2v}} &= 20\log_{10}\frac{g_d + g_p}{\lvert g_d - g_p \rvert}\ \mathrm{dB}.
\end{aligned} \tag{18-27}
$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $H_{\mathrm{comb}}(f;\tau_p)$ | 响应 | 耳道直达漏声与处理通路声叠加后的前馈梳状传递函数 | 复标量，频率 $f$ 单位为 Hz |
| $g_d,\; g_p$ | 增益 | 直达漏声幅度增益与处理通路幅度增益 | 正实标量（本节算例取 `1.0` 与 `0.85`） |
| $\tau_p$ | 延迟 | 处理通路相对直达漏声的群延迟 | 秒（常写为毫秒，公式代入须化为秒） |
| $f_{\mathrm{notch},m},\; \Delta f_{\mathrm{comb}}$ | 凹口 | 第 $m$ 道反相相消凹口频率与相邻凹口等间距 | Hz，延迟越长则凹口越密集 |
| $D_{\mathrm{p2v}}$ | 染色 | 相长峰与相消谷之间的理想峰谷幅度差 | dB，仅由 $g_d, g_p$ 比值决定 |

> **$\tau_p = 2\,\mathrm{ms}$ 7 道凹口手算与端点提示**：
>
> - **手算步骤**：取 $g_d=1.0, g_p=0.85$，理想峰谷深度恒为 $20\log_{10}(1.85/0.15) = \mathbf{21.82\ \mathrm{dB}}$（增益比决定深浅，延迟决定密疏）。将 $\tau_p = 2\,\mathrm{ms} = 0.002\,\mathrm{s}$ 代入式 `(18-27)`：首凹口 $f_{\mathrm{notch},0} = \frac{1}{2\times 0.002} = 250\,\mathrm{Hz}$，间距 $\Delta f_{\mathrm{comb}} = \frac{1}{0.002} = 500\,\mathrm{Hz}$，依次列出凹口 `250, 750, 1250, 1750, 2250, 2750, 3250, 3750, 4250 Hz`——落入语音频带 `[300, 4000] Hz` 的恰好是 `750` 至 `3750 Hz` 这 **`7`** 道。
> - **端点统计提示**：将延迟从 `5.000 ms` 微增至 `5.001 ms` 会把恰落 `300 Hz` 端点的凹口移出统计区间，不能单凭端点进出断定听感突变；实际延迟偏好须结合配对听评（如 Súsonnudóttir 等人，`PubMed 39668739`）。下表列出 `E18-12` 五档及读图补充档 `1.5 ms`：

| 相对延迟 $\tau_p$ | 示例条件 | 首凹口（Hz） | 凹口间距（Hz） | `[300, 4000] Hz` 凹口数 | `≤ 5 ms` 预算检查 |
|---:|---|---:|---:|---:|---|
| **`1.0 ms`** | 短延迟 DSP | `500.00` | `1,000.00` | **`4`** | 满足，余 `4 ms` |
| `1.5 ms` | 补充读图示例 | `333.33` | `666.67` | `6` | 满足，余 `3.5 ms` |
| **`2.0 ms`** | 可穿戴低延迟前端 | `250.00` | `500.00` | **`7`** | 满足，余 `3 ms` |
| `5.0 ms` | 恰好用完预算 | `100.00` | `200.00` | `19`（严格内部 `18`） | 满足，余 `0 ms` |
| **`12.0 ms`** | 短帧 STFT 降噪 | `41.67` | `83.33` | **`44`** | 超出 `7 ms` |
| **`80.0 ms`** | 假设等待一帧 Mimi | `6.25` | `12.50` | **`296`** | 超出 `75 ms` |

若直通路径要求 `≤ 5 ms`，单帧 `20～80 ms` 的神经编解码器无法放进直通链路。Wu 与 Braun（`arXiv:2409.10358`）比较了非对称窗、可学习窗与未来帧预测：非对称 STFT 的诀窍在于“分析看长历史、合成切短尾窗”——分析时回看较长一段历史音频以保住频率分辨率且零未来等待，重建发声时仅用很短的尾窗叠加输出，从而将无前瞻 STFT 延迟压至短合成窗决定（$\tau_{\mathrm{STFT}} = L_{\mathrm{syn}}/f_s$，缩至 `1–2 ms`）。生产设计中将低延迟波束与掩码留在耳道直通路径，把较慢的场景识别与说话人选择置于旁路异步更新控制参数。

![图71 开放式助听器的梳状滤波与示例预算。比较 1、2、5、12 ms 的凹口密度及不同路径的时延](../figures/fig71_ch14_hearing_aid_comb_wall.png)

> **图 71 两步导读与试听对照（Group C）**：① 左图 `(a)` 曲线峰谷深均为 `21.8 dB`，延迟从 `1 ms` 增至 `12 ms` 时语音频带凹口由 `4` 道增至 `44` 道；② 右图 `(b)` 在对数轴标出绿色 `<5 ms` 余量区与 `5 ms` 红虚线边界，对比 `80 / 160 ms` 编解码帧移时间尺度。佩戴耳机调低音量试听 [**ch15_08_hearing_aid_comb_12ms_vs_2ms.wav**](../codes/chapters/ch15/audio/ch15_08_hearing_aid_comb_12ms_vs_2ms.wav)（真实语音母源 `zh_female_clean.wav`，`3.20 s`、增益 `0.8339`、双耳 `-18.53 dBFS`）：前半 `[0.10, 1.432] s` 为 `12 ms` 延迟（`44` 道凹口，明显铁罐空洞染色），经静默段后 `[1.78, 3.102] s` 切为 `2 ms` 延迟（`7` 道凹口），音色立刻通透。

> **本小节失效边界**：式 `(18-27)` 成立的前提是两路相干且处理通路近似定增益纯延迟；当闭塞式耳塞使直达漏声极弱（$g_d \ll g_p$）时，峰谷差趋近于零，梳状染色消失。

<a name="sec-18-4-3"></a>

### 18.4.3 [★★ 进阶选读] Semantic Hearing 与共享双耳实数掩码

**Semantic Hearing**（Veluri 等人，UIST 2023，`arXiv:2311.00320`）与 Clarity 助听挑战赛（CEC/CPC）提出用自然语言实时编程真实声场（如只留警笛与同伴说话声），同时保住声源三维来向。由于两个复数相除在极坐标下等于“模长相除、相位相减”，直接把左右耳复频谱相除便一次打包了声级差（ILD）与相位差（IPD）。在右耳目标频谱非零（$S_R[k,\ell] \neq 0$）的时频点上，目标声源的双耳传递函数比（ITF）定义为：

$$\mathrm{ITF}_{\mathrm{tgt}}[k, \ell] = \frac{S_L[k, \ell]}{S_R[k, \ell]} \implies \mathrm{ILD}_{\mathrm{tgt}}[k, \ell] = 20\log_{10}\left|\frac{S_L[k, \ell]}{S_R[k, \ell]}\right|, \quad \mathrm{IPD}_{\mathrm{tgt}}[k, \ell] = \angle\!\left(\frac{S_L[k, \ell]}{S_R[k, \ell]}\right). \tag{18-28}$$

> **符号速译**：式 `(18-28)` 要求分母 $S_R[k,\ell] \neq 0$（计算 $\mathrm{ILD}_{\mathrm{tgt}}$ 同时要求 $S_L[k,\ell] \neq 0$）；在目标无声零能量点不做比值定义。

融合双耳特征预测**同一份非负实数掩码** $M_{\mathrm{shared}}[k,\ell] \in [0, 1]$ 并同步乘以左右耳，则在 $M_{\mathrm{shared}}[k,\ell] > 0$ 且 $S_L[k,\ell] \neq 0,\ S_R[k,\ell] \neq 0$ 的有效点上掩码精确约去，目标声像零畸变：

$$\frac{M_{\mathrm{shared}}[k, \ell]\,S_L[k, \ell]}{M_{\mathrm{shared}}[k, \ell]\,S_R[k, \ell]} = \frac{S_L[k, \ell]}{S_R[k, \ell]} = \mathrm{ITF}_{\mathrm{tgt}}[k, \ell] \implies \Delta\mathrm{ILD}[k,\ell] \equiv 0, \quad \Delta\mathrm{IPD}[k,\ell] \equiv 0. \tag{18-29}$$

| 符号 | 角色 | 中文人话 | 维度与单位・取值范围 |
|---|---|---|---|
| $S_L[k,\ell],\; S_R[k,\ell]$ | 观测 | 目标声源在左右耳的 STFT 复频谱（定义 ITF 需 $S_R \neq 0$） | $\mathbb{C}$，频点 $k$、帧 $\ell$ |
| $\mathrm{ITF}_{\mathrm{tgt}}[k,\ell]$ | 比值 | 目标声源左右耳复频谱之比（同时编码声级差与相位差） | $\mathbb{C}$，要求 $S_R[k,\ell] \neq 0$ |
| $\mathrm{ILD}_{\mathrm{tgt}},\; \mathrm{IPD}_{\mathrm{tgt}}$ | 线索 | 目标在时频点处的双耳声级差与双耳相位差 | dB、弧度 $\in (-\pi, \pi]$ |
| $M_{\mathrm{shared}}[k,\ell]$ | 掩码 | 左右耳共享的同一份非负实数时频掩码 | 实标量 $\in [0, 1]$，非零处精确约去 |
| $\Delta\mathrm{ILD},\; \Delta\mathrm{IPD}$ | 畸变 | 掩码增强前后目标双耳声级差与相位差的偏移量 | dB、弧度，共享掩码下恒为 `0` |

> **手算对比与实测核验（`E18-13`）**：设目标在某频点 $|S_L|=1.0,\ |S_R|=0.5$（真实 ILD 为 $20\log_{10}(1.0/0.5) = +6.02\ \mathrm{dB}$），对比共享掩码与独立分耳掩码的输出声像：

| 掩码策略 | 左右耳乘数 $(M_L, M_R)$ | 输出幅值 $(\lvert\hat{S}_L\rvert, \lvert\hat{S}_R\rvert)$ | 输出 ILD | ILD 畸变 $\Delta\mathrm{ILD}$ |
|---|---:|---:|---:|---:|
| **共享实数掩码** | `(0.6, 0.6)` | `(0.60, 0.30)` | **`+6.02 dB`** | **`+0.00 dB`**（零畸变） |
| 独立分耳掩码 | `(0.9, 0.3)` | `(0.90, 0.15)` | `+15.56 dB` | **`+9.54 dB`**（声像严重拉偏） |

在 `E18-13`（`-3.582 dB` 输入 SINR）全频段实测中，共享掩码将 SINR 提至 **`+4.741 dB`**（净增 `+8.323 dB`）且时频 ILD 误差仅 **`7.46e-8 dB`**（全局 `0.365 dB`）；独立掩码虽换得 `+6.082 dB` SINR，却引入 **`5.238 dB`** 时频 ILD 畸变（全局 `2.095 dB`）。

> **本小节失效边界**：共享实数掩码按相同比例保留残余干扰相位，在强干扰完全时频重叠时降噪上限弱于双耳多通道维纳滤波（MWF-ITF，见姊妹书第 18 章），高要求助听设备常将二者级联。

---

<a name="sec-18-5"></a>

## 18.5 系统选型验收矩阵与 14 道零 GPU 练习

<a name="sec-18-5-1"></a>

### 18.5.1 五大真实声学场景的硬约束选型与失效红线总表

实验 `E18-14` 用 6 级固定路由规则为五大典型场景匹配前端—全模态栈（实际部署还须另计硬件 I/O 与缓冲开销），并将全章关键防错红线收束如下：

| 部署场景与硬件约束 | 场景预算 | 推荐栈 ID（`E18-14`）与架构要点 | 关键防错与失效红线 |
|---|---|---|---|
| **1. 开放式助听器 / 通透耳机**<br>双耳 2～4 麦，通气耳道 | `2.0 ms`（严于 `≤5 ms` 壁） | `ULTRA_LOW_LATENCY_HEARABLE`（算法 `1.3 ms`）：非对称 STFT 因果网络 + 共享双耳掩码 | 核算剩余 `0.7 ms`，直通路径不等待 `20～80 ms` 编解码整帧；场景理解放旁路 |
| **2. 远场智能音箱 / 会议室**<br>4～8 麦同步阵或 4 通道 FOA | `20～40 ms` 前端 | `FOA_OR_ARRAY_SPATIAL_OMNI`（`20.0 ms`）：相干 PCM 域 AEC $\to$ WPE $\to$ MVDR / FOA 声强接入空间大模型 | 坚持先线性阵列后编码（`60°` 相位抖动跌 `14.72 dB` SINR）；保留 4 通道保相，杜绝混缩单声道 |
| **3. 超轻单麦眼镜 / 胸针**<br>仅 1 支麦 + 物理微腔 | `30～50 ms` 前端 | `SING_MONAURAL_MICROSTRUCTURE`（`30.0 ms`）：`16 kHz` 宽带非对称壳体 + Whisper + LoRA LLM | 保住 `2–7.5 kHz` 宽带（避开 HFP `8 kHz` 截断）；面对纯音窄带源回退多麦阵列 |
| **4. 手机免提全双工 Agent**<br>1～2 支麦 + 外放扬声器 | `<= 32 ms` 前端 | `SINGLE_MIC_CONTINUOUS_GEN_SE_OA`（`32.0 ms`）：线性 AEC + 连续输入增强（LLaSE-G1 / MeanFlowSE / UniPASE）+ OA 回混（$\alpha \approx 0.5\text{–}0.7$） | 未联训 ASR 前不裸串激进谱减（防 OPD 伪影拉高 WER）；`-5 dB` 以下对生成增强加内容保真门控 |
| **5. 百万小时离线语料清洗**<br>多卡 GPU/TPU 离线集群 | 吞吐优先（极低 RTF） | `MIIPHER2_CORPUS_CLEANER`（`0.0 ms` 离线标记）：Miipher-2（冻结 USM + 并行适配器 + WaveFit，批 8 `RTF = 0.0078`） | 避开高 RTF 自回归模型拖垮集群；抽检 WER 与 `SIM-o` 防音素篡改 |

<a name="sec-18-5-2"></a>

### 18.5.2 14 道零 GPU 练习（E18-01 ～ E18-14）与 8 段试听复现

全部 14 道练习由纯 NumPy 确定性脚本实现（历史目录 `codes/chapters/ch15/`：核 [`spatial_foa_bridge.py`](../codes/chapters/ch15/core/spatial_foa_bridge.py)，入口 [`chapter15_experiments.py`](../codes/chapters/ch15/chapter15_experiments.py)，8 段 WAV 校验 [`generate_ch15_audio.py`](../codes/chapters/ch15/examples/generate_ch15_audio.py)）。日常单题精练**推荐优先使用统一语义入口 `omni_lab.py` 并加 `--trace` 观察逐步中间量**，也可一键全量复现：

```bash
# 推荐单题带过程追踪运行（将 E18-01 替换为 E18-01～E18-14 任意题号）
.venv/bin/python scripts/omni_lab.py run E18-01 --trace
# 全量 14 题回归（约 0.5 s）与 8 段立体声 WAV 校验
.venv/bin/python -m codes.chapters.ch15.chapter15_experiments
.venv/bin/python -m codes.chapters.ch15.examples.generate_ch15_audio --check
```

正文精选 **5 道覆盖全章五条主线的核心练习**（按统一坐标系与代码核验对齐），其余 **9 道拓展练习**收入下方折叠区。

<a id="e18-01"></a>

#### E18-01：`[热身 · 纸笔与实验]` 姊妹书桥接 —— 4 麦 ULA 延迟求和与无失真 MVDR 对比

**题目**：设 4 麦均匀线阵沿 $-y$ 轴从左向右排布（$y_m = -m d,\ m=0,1,2,3$），间距 $d = 0.04\,\mathrm{m}$、频率 $f = 2000\,\mathrm{Hz}$、声速 $c = 343\,\mathrm{m/s}$；目标位于正前 $\phi_s = 0^\circ$（$\sigma_s^2 = 1$）、强干扰位于左前 $\phi_i = +45^\circ$（$\sigma_i^2 = 1$，$\mathrm{SIR} = 0\,\mathrm{dB}$）、各麦白噪声 $\mathrm{SNR} = 20\,\mathrm{dB}$（$\sigma_n^2 = 0.01$）。按式 `(18-1)`～`(18-2)`（MVDR 对角加载 $10^{-6}$）运行 `.venv/bin/python scripts/omni_lab.py run E18-01 --trace`，计算原始单麦（Mic-0）、延迟求和（DSB）与 MVDR 的输出 SINR、目标幅值响应与干扰衰减，求 MVDR 相对单麦及 DSB 的净增益。

> **直觉预判**：DSB 只对齐正前目标、对 `+45°` 干扰听天由命，SINR 增益最多几个 dB；而 MVDR 主动给 `+45°` 拨反相表针挖深零陷，输出 SINR 应能飙升到 20+ dB 且目标幅度纹丝不动。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示与关键一步**：导向矢量 $a_m(\phi) = \exp(-\mathrm{j}2\pi f m d \sin\phi / c)$，$\mathbf{a}_s = [1,1,1,1]^\top$，$\phi_i = +45^\circ$ 相邻相移约 `1.036 rad`。单麦 Mic-0 输出 $\mathrm{SINR}_{\mathrm{raw}} = 10\log_{10}\frac{1}{1+0.01} = \mathbf{-0.043\,\mathrm{dB}}$。
- **最终答案**：DSB 目标幅值 `1.0`、干扰残留功率 `0.1959`（**`-7.080 dB`**）、输出 $\mathrm{SINR}_{\mathrm{DSB}} = \mathbf{7.025\,\mathrm{dB}}$；MVDR 保持目标幅值 **`1.0000`** 零失真，在 `+45°` 挖出 **`-57.254 dB`** 深零陷，输出 SINR 达 **`25.076 dB`**，较单麦净增 **`+25.119 dB`**、较 DSB 净增 **`+18.051 dB`**。

</details>

<a id="e18-04"></a>

#### E18-04：`[挑战 ★ · 推导与实验]` 观测回混（OA）的单调信伪比规律与 U 型 WER 谷底

**题目**：对 `E18-03` 的单麦非线性增强输出 $\hat{\mathbf{s}}_{\mathrm{SE}}$ 与原始观测 $\mathbf{y}$ 施加式 `(18-7)` 的观测回混 $\hat{\mathbf{y}}(\alpha) = \alpha\hat{\mathbf{s}}_{\mathrm{SE}} + (1 - \alpha)\mathbf{y}$，运行 `.venv/bin/python scripts/omni_lab.py run E18-04 --trace` 扫描离散网格 $\alpha \in \{0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}$。校验式 `(18-8)`～`(18-10)` 的伪影能量 $\alpha^2$ 缩放与目标信伪比单调性，并在 $\lambda_{\mathrm{art}} = 10.0$ 与代理词错率模型 $\mathrm{WER}_{\mathrm{proxy}}(\alpha) = 5.0 + 26.0\,\frac{P_n(\alpha)}{P_t(\alpha)} + 260.0\,\frac{P_a(\alpha)}{P_t(\alpha)}$（%）下寻找最优混合系数 $\alpha^\star$。

> **直觉预判**：回混一半原声（$\alpha=0.5$）时，因为原声正交伪影为零，增强伪影能量瞬间缩为原来的 `1/4`，同时又不会像纯原声那样噪声太大，因此代理 WER 必然在中间某个点走出 U 型最低谷。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示与关键一步**：原始观测伪影为零，故 $P_a(\alpha) = \alpha^2 P_a(1)$，全网格最大解析误差仅 **`1.42e-14`**；目标信伪比随回混比例 $1-\alpha$ 严格单调上升，从 $\alpha=1.0$ 的 **`12.2479 dB`** 升至 $\alpha=0.6$ 的 **`17.0890 dB`** 与 $\alpha=0.5$ 的 `18.771 dB`。
- **最终答案**：纯原声（$\alpha=0.0$）代理 WER 为 `17.810%`，纯激进 SE（$\alpha=1.0$）反恶化至 `20.809%`；**粗网格最优点 $\alpha^\star = 0.5$** 将代理 WER 压至 **`13.094%`**、AB-SDR 达峰值 **`5.0684 dB`**（图 69(b) 连续细扫在 $\alpha^\star = 0.47$ 处触底 `13.07%`）。

</details>

<a id="e18-06"></a>

#### E18-06：`[热身 · 纸笔与实验]` Miipher-2 百万小时清洗预算、MeanFlowSE 1-NFE 权衡与 URGENT 指标裂谷

**题目**：运行 `.venv/bin/python scripts/omni_lab.py run E18-06 --trace` 并完成两项核算：（1）用 `64` 卡满载清洗 $1{,}000{,}000$ 小时语料（忽略 I/O 开销），对比批 8 `Miipher-2`（$\mathrm{RTF} = 0.0078$）与自回归增强模型（$\mathrm{RTF} = 0.15$）的总加速器小时、64 卡墙钟天数与加速比；并延展比较流式场景下 16 步扩散精修（单步耗时 `2.5 ms`、帧移 `20 ms`）与 `MeanFlowSE` 1-NFE 单步流匹配（同单步耗时）的实时率及延迟—幻觉权衡。（2）在 6 系统 URGENT 算例中，SI-SDR 为 `[14.8, 13.9, 12.6, 10.2, 8.9, 7.4]` dB，模拟 MOS 为 `[3.55, 3.68, 4.18, 4.35, 4.12, 3.95]`，求 Spearman 秩相关系数 $\rho_S$。

> **直觉预判**：RTF 差近 20 倍，百万小时集群账单就会从 3 个多月缩成不到一周；而 6 系统里 SI-SDR 一路下降、MOS 却先涨后微跌，秩相关系数必然是负数，直观印证波形指标与听感的裂谷。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示与关键一步**：算力账为 $H_{\mathrm{GPU}} = H_{\mathrm{audio}}\times\mathrm{RTF}$，墙钟天数 $= H_{\mathrm{GPU}}/(64\times 24)$；无并列秩 Spearman 公式 $\rho_S = 1 - \frac{6\sum d_i^2}{n(n^2-1)}$。
- **最终答案**：① `Miipher-2` 需 **`7,800`** 加速器小时（**`5.08`** 天），自回归模型需 **`150,000`** 加速器小时（**`97.66`** 天），加速比 **`19.23×`**。流式延展对照：16 步扩散每 `20 ms` 块需 `40.0 ms`（$\mathrm{RTF}=2.0$ 无法实时），而 `MeanFlowSE` 1-NFE 单步仅需 `2.5 ms`（$\mathrm{RTF}=0.125$ 稳落实时区）并减少多步采样漂移，但 `-5 dB` 以下仍须配内容保真抽检。② 升序秩 $r_x=[6,5,4,3,2,1]$、$r_y=[1,2,5,6,4,3]$，$\sum d_i^2 = 52$，故 $\rho_S = 1 - 52/35 = -17/35 = \mathbf{-0.4857}$——重合成改变波形相位拉低 SI-SDR 却可能提升主观听感，评测须并查 WER、相似度与盲听。

</details>

<a id="e18-09"></a>

#### E18-09：`[实验 · 零 GPU]` 双耳混淆锥（ITD / ILD）对比 4 通道 FOA 单帧无歧义定位

**题目**：按统一坐标系与式 `(18-11)`（$a_{\mathrm{head}} = 0.0875\,\mathrm{m},\ c = 343\,\mathrm{m/s}$），手算左前/左后/右前两组对称方位角：（A）纸笔主算组 $\phi \in \{+45^\circ, +135^\circ, -45^\circ\}$；（B）配套实验脚本核验组 $\phi \in \{+30^\circ, +150^\circ, -60^\circ\}$ 的 Woodworth ITD 及前后混淆差。再运行 `.venv/bin/python scripts/omni_lab.py run E18-09 --trace`（`seed=1409`、`4096` 点 `16 kHz` 白噪声）对比两组角度的双耳 ILD、单声道混缩 ILD，以及 4 通道 FOA 单帧分辨前后声源的结果。

> **直觉预判**：因为 $\sin 45^\circ = \sin 135^\circ$，纯双耳对左前和左后算出的 ITD 必然分毫不差（混淆锥）；只有 4 通道 FOA 靠前后偶极子 $X$ 的正负号，才能在一帧之内把前后拆开。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示与关键一步**：系数 $a_{\mathrm{head}}/c \approx 0.2551\,\mathrm{ms}$。对 `+45°` 与 `+135°`，$\alpha_{\mathrm{lat}} = \pi/4$，算得 $\tau_{\mathrm{ITD}} = 0.2551\times(\pi/4 + \sqrt{2}/2) = \mathbf{+0.3807\,\mathrm{ms}}$；对 `+30°` 与 `+150°`，$\alpha_{\mathrm{lat}} = \pi/6$，算得 $0.2551\times(\pi/6 + 0.5) = \mathbf{+0.2611\,\mathrm{ms}}$。
- **最终答案**：① **混淆锥验证**：两组前后 ITD 差均精确为 **`0.0 ms`**；镜像右前 `-45°` 得 **`-0.3807 ms`**，`-60°` 得 **`-0.4881 ms`**。② **双耳 ILD 与单声道坍缩**：白噪声在 $\pm 45^\circ$ 形成精确镜像 **`+4.688 dB` / `-4.688 dB`**（`ch15_05/06` 真实女声因高频占比略低为 `+3.166 dB` / `-3.166 dB`），在脚本核验组 $\pm 30^\circ$ 形成 **`+3.766 dB` / `-3.766 dB`**；单声道混缩均归零 **`0.000 dB`**。③ **4 通道 FOA 破局**：借 $\operatorname{Re}(W_{\mathrm{FOA}}^* X)$ 前正后负符号与式 `(18-15)`，单帧精准分辨 `[45.0°, 135.0°]` 与脚本组 **`[30.0°, 150.0°]`**。

</details>

<a id="e18-14"></a>

#### E18-14：`[系统 · 选型与实验]` 五大真实声学场景的前端—全模态硬约束架构选型

**题目**：运行 `.venv/bin/python scripts/omni_lab.py run E18-14 --trace`，依据 §18.5.1 的硬约束与 `select_frontend_omni_stack` 的 6 级路由优先级——① 开放式耳道或 $\le 5\,\mathrm{ms}$ 走 `1.3 ms` 助听栈（场景预算须 $\ge 1.5\,\mathrm{ms}$ 预留 `0.2 ms`）；② 离线清洗走 `0.0 ms` Miipher-2；③ $\ge 4$ 麦且定位走 `20.0 ms` 空间栈；④ 单麦定位走 `30.0 ms` SING；⑤ $\ge 2$ 麦走 `24.0 ms` 线性阵列栈（`LINEAR_ARRAY_PLUS_OA_OMNI`）；⑥ 单麦实时非空间默认走 `32.0 ms` 连续 SE+OA——为五大真实场景给出选中的栈 ID、算法延迟与可行性：

- （1）开放式助听器（预算 `2.0 ms`、2 麦、需定位）；（2）远场会议室（`40 ms`、4 麦、需定位）；（3）单麦可穿戴眼镜（`50 ms`、1 麦、需定位）；（4）免提手机全双工智能体（`40 ms`、1 麦、非空间）；（5）百万小时离线语料清洗。

> **直觉预判**：开放式助听器被 `2.0 ms` 延迟墙一票锁死到助听栈；单麦眼镜只能靠物理微腔 SING 破局；手机免提单麦非空间走连续增强配观测回混，百万小时清洗则直接分流至低 RTF 离线栈。

<details>
<summary>提示 / 关键一步 / 最终答案</summary>

- **提示与关键一步**：逐场景核对麦克风数、空间定位需求、开放式耳道标记与延迟预算，若 4 麦定位预算收紧至 `19.99 ms`（低于 `20.0 ms`）可行性闸门将翻转报警。
- **最终答案**：（1）**`ULTRA_LOW_LATENCY_HEARABLE`**（`1.3 ms <= 2.0 ms`，可行，余 `0.7 ms`）；（2）**`FOA_OR_ARRAY_SPATIAL_OMNI`**（`20.0 ms <= 40 ms`，可行）；（3）**`SING_MONAURAL_MICROSTRUCTURE`**（`30.0 ms <= 50 ms`，可行）；（4）**`SINGLE_MIC_CONTINUOUS_GEN_SE_OA`**（`32.0 ms <= 40 ms`，可行）；（5）**`MIIPHER2_CORPUS_CLEANER`**（`0.0 ms` 离线标记，可行，按批 8 `RTF = 0.0078` 核算吞吐）。

</details>

<details>
<summary>拓展练习：相位破坏、OPD 分解、FOA 定位、SING 微结构与助听器延迟墙（共 9 题）</summary>

> 收录题号：`E18-02`、`E18-03`、`E18-05`、`E18-07`、`E18-08`、`E18-10` 至 `E18-13`。

<a id="e18-02"></a>

#### E18-02：`[实验 · 零 GPU]` 先阵列后编码与独立编解码相位破坏的级联次序

沿用 [E18-01](#e18-01) 的 4 麦 MVDR 固定权重 $\mathbf{w}_{\mathrm{MVDR}}$，设波束前各麦经独立编解码注入均匀相位抖动 $\Delta\phi_m \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$，$\sigma_\phi \in \{0^\circ, 15^\circ, 30^\circ, 60^\circ, 90^\circ\}$（`300` 次试验，`seed=1402`），对照式 `(18-3)` 统计各档平均 SINR 并求 `60°` 档跌落与泄漏。

- **参考答案**：五档平均 SINR 依次为 **`25.076` / `20.556` / `16.845` / `10.355` / `5.823 dB`**；`60°` 档 SINR 跌落 **`14.721 dB`**（目标幅值跌至 `0.8598`），泄漏功率先平均再转分贝为 **`-10.0703 dB`**（对照式 `18-3`），先转分贝再平均为 **`-12.3774 dB`**（Jensen 差 `2.3071 dB`）。

<a id="e18-03"></a>

#### E18-03：`[实验 · 零 GPU]` Iwamoto OPD 正交投影分解与 AB-SDR 伪影惩罚

在 `16 kHz`、$N = 4096$ 点单位均方根谐波语音 $\mathbf{s}$ 与 `+3 dB` 白噪声 $\mathbf{n}$（`seed=1403`）上，按式 `(18-4)`～`(18-6)`（$\lambda_{\mathrm{art}} = 10.0$）对比原始带噪 $\mathbf{y} = \mathbf{s} + \mathbf{n}$、线性 MVDR $\hat{\mathbf{s}}_{\mathrm{MVDR}} = \mathbf{s} + 0.316\mathbf{n}$ 与非线性 SE $\hat{\mathbf{s}}_{\mathrm{SE}} = 0.90\mathbf{s} + 0.14\mathbf{n} + 0.22\mathbf{a}_\perp$ 的 SDR、AB-SDR 与勾股守恒误差。

- **参考答案**：原始带噪与线性 MVDR 伪影功率均为 **`0.0`**，`SDR = AB-SDR` 依次为 **`3.0742 dB`** 与 **`13.0302 dB`**；非线性 SE 的 `SNR_res = 19.1744 dB`、标准 `SDR = 11.4455 dB`、`SAR_tgt = 12.2479 dB`（脚本 `nonlin_sar_db = 12.3001 dB`，二者为 BSS Eval 口径差：前者分子仅计 $P_t$，后者分子计入 $P_t + P_n$），但 `AB-SDR` 骤跌至 **`2.1606 dB`**（低于原始带噪）；勾股误差 **`9.09e-13`**、最大正交误差 **`8.35e-13`**。

<a id="e18-05"></a>

#### E18-05：`[挑战 ★ · 推导与实验]` 生成式增强低信噪比音素幻觉悬崖对比

在 $\mathbb{R}^4$ 单位超球面 8 个音素原型与二元语法先验（`60` 句×`16` 帧，含 `35%` 专有名词/数字跳转，`seed=1405`）上，运行 `chapter15_experiments.py` 跨 $\mathrm{SNR} \in \{-10, -5, 0, +5, +10\}\,\mathrm{dB}$ 对比判别式 MMSE、硬离散输入 SELM（强 LM 权重 `1.35`）与连续高斯似然混合 LM（权重 `0.45`）的离流形 MSE、重建 MSE、PER 与幻觉率。

- **参考答案**：`-5 dB` 下判别式离流形 MSE 为 **`0.1271`**（重建 `0.1851`），生成式离流形 MSE 恒为 **`0.0000`**（重建 `0.3917` / `0.2495`）；SELM 在 `-10 / -5 dB` 幻觉率高达 **`58.78%` / `48.22%`**（`-5 dB` PER `71.15%`），连续混合输入压降至 **`28.56%` / `15.11%`**（`-5 dB` PER `50.42%`），并在 `+5 dB` 以 **`2.60%`** PER（`0.00%` 幻觉）反超判别式 `2.92%`（SELM 仍为 `26.77%`）。

<a id="e18-07"></a>

#### E18-07：`[实验 · 零 GPU]` AmbiX（ACN/SN3D）一阶全景声有功声强 3D 定位与扩散度

按式 `(18-12)`～`(18-15)`（Hann 窗 STFT，`N_FFT=512`、帧移 `256`，`seed=1407`），编码自由场平面波 $(\phi, \theta_{\mathrm{el}}) \in \{(45^\circ, 0^\circ), (-60^\circ, 30^\circ), (135^\circ, -20^\circ)\}$ 并求反解 3D 到达角、最大大圆角误差与扩散度；再合成 `24` 源斐波那契球面各向同性漫反射场并求扩散度。

- **参考答案**：三组自由场反解依次为 **`(45.0°, 0.0°)`**、**`(-60.0°, 30.0°)`**、**`(135.0°, -20.0°)`**，最大角误差精确 **`0.0000°`**，扩散度均为 **`0.0000`**；`24` 源球面各向同性漫反射场实测扩散度达 **`0.9783`**（精确 `0.978337`）。

<a id="e18-08"></a>

#### E18-08：`[挑战 ★ · 推导与实验]` 单声道混缩空间坍缩与独立通道编码伪扩散度公式

对 $(45^\circ, 20^\circ)$ 处 `16 kHz`、`0.32 s` 声源（`seed=1408`）编码为 AmbiX FOA，依次验证完整 4 通道定位误差、仅留 $W_{\mathrm{FOA}}$ 与 $(160^\circ, -35^\circ)$ 的 $L_2$ 差及式 `(18-16)` Fisher 信息、4 通道均值在 $(30^\circ, 15^\circ)$ 与 $(60^\circ, 15^\circ)$ 的 $L_2$ 差，以及 $\sigma_\phi \in \{0^\circ, 20^\circ, 45^\circ, 90^\circ\}$ 独立相位抖动伪扩散度对比式 `(18-18)`。

- **参考答案**：完整 4 通道定位误差 **`0.0000°`**、扩散度 `0.0000`；单留 $W_{\mathrm{FOA}}$ 波形 $L_2$ 差与 Fisher 信息均精确为 **`0.0`**；`30°` 与 `60°` 四通道均值 $L_2$ 差亦为 **`0.0`**；`45°` 抖动实测伪扩散度 **`0.1864`**（理论 `0.1894`），`90°` 抖动实测 **`0.5954`**，贴合理论值 $1 - 4/\pi^2 = \mathbf{0.5947}$。

<a id="e18-10"></a>

#### E18-10：`[挑战 ★ · 推导与实验]` SING 单麦物理微结构定位与窄带/电话带宽失效边界

运行 `chapter15_experiments.py` 的 `E18-10`（式 `18-19` 三凹口单麦模型，`seed=1410`，8 扇区每区 25 次共 200 次，随机基线 `12.5%`），对比 `16 kHz` 宽带（`15 dB` SNR）、电话频谱代理（`<=3.4 kHz`）与 `1 kHz` 窄带纯音的命中数、准确率与平均角误差 MAE。

- **参考答案**：宽带命中 `196/200`（准确率 **`98.0%`**，MAE **`1.57°`**）；电话频谱代理命中 `117/200`（**`58.5%`**，MAE **`39.60°`**）；`1 kHz` 纯音命中 `24/200`（**`12.0%`**，接近随机 `12.5%`，MAE **`86.40°`**）。

<a id="e18-11"></a>

#### E18-11：`[实验 · 零 GPU]` $\mathrm{SO}(3)$ Wigner-D 球谐旋转等变与能量不变性检验

对 $(35^\circ, 15^\circ)$ 处 `2048` 点 AmbiX FOA 信号（`seed=1411`），按式 `(18-20)`～`(18-24)` 构造内禀 Z-Y-X 旋转 $\mathbf{R}_1(40^\circ, -20^\circ, 15^\circ)$ 与 $\mathbf{R}_2(-55^\circ, 25^\circ, -10^\circ)$ 及 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$，核验正交误差、行列式、群同态误差、声强等变误差、能量/扩散度不变误差与旋转后到达角。

- **参考答案**：正交误差 **`2.22e-16`**、行列式 **`+1.0`**、群同态误差 **`1.11e-16`**、声强相对等变误差 **`8.66e-17`**、总声能与扩散度误差均为 **`0.0`**，到达角精准旋至 **`(77.5524°, 39.8134°)`**。

<a id="e18-12"></a>

#### E18-12：`[实验 · 零 GPU]` 开放式助听器的梳状滤波与 5 ms 示例预算

在 $g_d = 1.0, g_p = 0.85$ 的前馈叠加模型式 `(18-25)`～`(18-27)` 下，针对相对延迟 $\tau_p \in \{1, 2, 5, 12, 80\}\,\mathrm{ms}$ 手算首凹口 $f_{\mathrm{notch},0}$、凹口间距 $\Delta f$、闭区间 `[300, 4000] Hz` 内凹口数及峰谷深度 $D_{\mathrm{p2v}}$，并判断是否满足 `≤5 ms` 预算。

- **参考答案**：五档峰谷深恒为 **`21.82 dB`**。满足预算：`1 ms`（`500 / 1000 Hz`，**`4`** 道）、`2 ms`（`250 / 500 Hz`，**`7`** 道）、`5 ms`（`100 / 200 Hz`，闭区间 **`19`** 道，严格内部 `18` 道，余量 `0 ms`）；超出预算：`12 ms`（`41.67 / 83.33 Hz`，**`44`** 道）、`80 ms`（`6.25 / 12.50 Hz`，**`296`** 道，触发 `≥20 ms` 时间标记）。

<a id="e18-13"></a>

#### E18-13：`[挑战 ★ · 推导与实验]` Semantic Hearing 共享双耳实数掩码对比独立分耳掩码

在 `16 kHz`、`0.40 s`（`24` 帧 STFT，`seed=1413`）双耳鸡尾酒会中（目标 `+45°` 参考 ILD `+3.279 dB`，干扰 `-40°`，混合输入 SINR `-3.582 dB`），按式 `(18-28)`～`(18-29)` 对比共享掩码 $M_{\mathrm{shared}}$ 与独立分耳维纳掩码 $M_L, M_R$ 的输出 SINR、全局 ILD 误差与时频加权 ILD 畸变。

- **参考答案**：共享实数掩码将 SINR 提至 **`+4.741 dB`**（净增 **`+8.323 dB`**），时频点加权 ILD 畸变仅 **`7.46e-8 dB`**（全局 `0.365 dB`）；独立分耳掩码虽达 **`+6.082 dB`** SINR（高 `1.341 dB`），却把时频 ILD 畸变拉偏至 **`5.238 dB`**（全局 `2.095 dB`），严重撕裂声像。

</details>

> **本章如果只记住 3 件事 & 下一章阅读导航**
>
> 1. **必须先做相干线性阵列，再进神经编解码**：独立通道编码只要带来 `60°` 相位抖动，就会打散 `31.6%` 干扰能量并令 MVDR 的 `-57.25 dB` 零陷瞬间塌陷、SINR 暴跌 `14.72 dB`；
> 2. **单麦非线性降噪防 OPD 伪影，生成式增强防低噪幻觉**：未联训 ASR 时用观测回混（$\alpha \approx 0.5\text{–}0.7$）按 $\alpha^2$ 压灭正交伪影；生成式增强在 `-5 dB` 以下须留连续声学特征并三线并查 WER、相似度与盲听；
> 3. **空间感知绝不混缩单声道，可穿戴直通必守 `≤ 5 ms` 与共享掩码**：4 通道 FOA 凭 $W_{\mathrm{FOA}}^* X$ 单帧打破前后混淆锥，而开放式助听器必须将低延迟波束与双耳共享实数掩码留在直通通路、把慢速语义理解放到旁路。
>
> **下一章阅读导航**：完成空间声学前端与生成式语音增强衔接后，进入 **[第 19 章：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA](19_embodied-av-avatars-gui-agents.md)**，将三维听觉、唇动同步与急停安全接入物理世界交互。

---

## 延伸阅读与核心文献

1. **阵列衔接与 SE–ASR 失配**：Luo & Mesgarani (2019), *Conv-TasNet* (`arXiv:1809.07454`); Iwamoto et al. (2022), *OPD* (`arXiv:2201.06685`); Lu et al. (2022), *ESPnet-SE++* (`arXiv:2207.09514`); Ochiai et al. (2024), *AB-SDR* (`arXiv:2404.14860`).
2. **远场会议基准与低延迟增强**：Schröter et al. (2023), *DeepFilterNet3* (`arXiv:2305.08227`); Vinnikov et al. (2024), *NOTSOFAR-1* (`arXiv:2401.08887`); Cornell et al. (2024), *CHiME-8 DASR* (`arXiv:2407.16447`); Wu & Braun (2024), *Ultra-Low Latency SE* (`arXiv:2409.10358`).
3. **判别式与线性注意力骨干**：Wang et al. (2023), *TF-GridNet* (`arXiv:2211.12433`); Shin et al. (2024), *SepReformer* (`arXiv:2406.05983`); Xu et al. (2025), *TIGER* (`arXiv:2410.01469`); Li et al. (2025), *FLASepformer* (`arXiv:2508.19528`).
4. **连续扩散、流匹配与单步修复**：Sawata et al. (Sony AI, 2023), *Diffiner* (`arXiv:2210.17287`); Wang et al. / Lee et al. (2025), *FlowSE* (`arXiv:2505.19476`, `arXiv:2508.06840`); Melechovsky et al. (2025), *SonicMaster* (`arXiv:2508.03448`); Wang et al. (2025), *MeanFlowSE* (`arXiv:2509.23299`).
5. **生成式语音大模型、语料清洗与 URGENT**：Wang et al. (2024), *SELM* (`arXiv:2312.09747`); Kang et al. (2025), *LLaSE-G1* (`arXiv:2503.00493`); Karita et al. (DeepMind, 2025), *Miipher-2* (`arXiv:2505.04457`); Yan et al. (Alibaba, 2025), *UniSE* (`arXiv:2510.20441`); Rong et al. (NJU, 2026), *UniPASE* (`arXiv:2604.14606`); Zhang et al. (2025–2026), *URGENT Challenges* (`arXiv:2506.01611`, `arXiv:2505.23212`, `arXiv:2601.13531`).
6. **空间声学标准、双耳与可穿戴听觉**：AES (2022), *AES69-2022 (SOFA 2.1)*; Veluri et al. (2023), *Semantic Hearing* (`arXiv:2311.00320`); Mishra, Roy et al. (2025), *SING* (`arXiv:2504.08907`).
7. **空间音频大模型与 DCASE Stereo SELD**：Zheng et al. (2024), *Spatial-AST & BAT* (`arXiv:2402.01591`); Tang et al. (2024), *Can LLMs Understand Spatial Audio?* (`arXiv:2406.07914`); Devnani et al. (2024), *ELSA* (`arXiv:2409.11369`); Shimada et al. (2025), *DCASE 2025 Stereo SELD* (`arXiv:2507.12042`); Jiang et al. (2025), *Sci-Phi* (`arXiv:2510.05542`); Zhu et al. (2026), *Spatial-Omni* (`arXiv:2606.10738`); Wang et al. (2026), *SAID: Semantic Acoustic Imaging* (`arXiv:2609.31492`); Luo et al. (2026), *SAIL* (`arXiv:2609.34347`); Xiaomi Research (2026), *MiDashengLM-Spatial* (`arXiv:2610.11156`，代码与权重 Apache-2.0，训练数据以各自上游许可为准); Kim et al. (2026), *HLR-LLM* (`arXiv:2610.21588`).
8. **空间音频生成与动态评测**：Leng et al. (2022), *BinauralGrad* (`arXiv:2205.14807`); Sun et al. (2024), *SpatialSonic* (`arXiv:2410.10676`); Liu et al. (2025), *OmniAudio* (`arXiv:2504.14906`); Liang et al. (Meta, 2025), *BinauralFlow* (`arXiv:2505.22865`); Chen et al. (2025), *SAVVY* (`arXiv:2506.05414`); Xie et al. / Lin et al. (Meta, 2025–2026), *Directional Multi-Talker LLMs* (`arXiv:2506.14973`, `arXiv:2602.07211`); Chen et al. (2026), *Audible World Models* (`arXiv:2609.38444`); *MovingListenerBench* (`arXiv:2612.19604`).
