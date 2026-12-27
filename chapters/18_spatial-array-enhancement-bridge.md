# 第 18 章 · 扩展专题 Ⅱ：空间音频、麦克风阵列前端衔接与生成式语音增强

🌐 **简体中文** ｜ [English](../chapters_en/18_spatial-array-enhancement-bridge.md)

> **卷二定位与阅读建议**：本章属于**本书《卷二 · 前沿扩展专题》独立进阶章节（不影响卷一主干顺读，按研究/业务方向选修）**，预计精读耗时 **40～55 分钟**（资料截止：`2026-12-25`）。
>
> - **与姊妹书及卷一分工**：底层阵列几何、波束推导与助听器多通道维纳滤波已完整归口姊妹书《麦克风阵列信号处理》（第 4～9、14、18 章），本章不再重复推导，仅保留对接语音与全模态大模型的**物理接口契约、相位破坏律、生成式 SE 幻觉边界与空间大模型接口**；多说话人目标提取（TSE）与声纹个性化增强（PSE）主线呼应卷一[第 4 章](04_asr-translation-speaker.md)。模型年份清单与四层许可详见[生态与合规总库](../site/ecosystem.html#tab-repos)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)。
> - **代码、微玩具与交互联动**：纯 NumPy 核与试听音频沿用历史编号 `ch15`（入口 [`chapter15_experiments.py`](../codes/chapters/ch15/chapter15_experiments.py)、音频 [`generate_ch15_audio.py`](../codes/chapters/ch15/examples/generate_ch15_audio.py)）；正文题号与统一 CLI 使用 `E18-01`～`E18-14`，可运行 `.venv/bin/python scripts/omni_lab.py toy 11` 亲耳对比过度降噪空洞与 `2 ms` 梳状滤波，并联动浏览器沙盒 [Lab 6B（FOA 方位罗盘与单声道坍缩）](../assets/readme/lab/lab06_quantization_vram_spatial.html)。

在会议室或街头部署语音助手时，工程师常撞上两桩反常现象：给 ASR 或语音大模型前直接串一个单麦神经降噪器，客观分（PESQ、SI-SDR）涨了一大截，下游词错率（WER）却反比原始带噪录音更差；把四通道全景声混缩成单声道送进大模型，模型参数再大也分不清说话人在左边还是右边。本章沿着**“阵列接口契约 $\to$ SE–ASR 失配与生成式 SE 幻觉边界 $\to$ 空间音频大模型接口与可穿戴延迟墙”**主线，把物理前端与神经大模型干净接通。

### 统一空间坐标与核心符号速查

全章与 `Lab 6B` 统一采用右手系：正前 $+x$ 轴方位角 $\phi = 0^\circ$（**左正右负**，$+90^\circ$ 正左 $-90^\circ$ 正右），水平面仰角 $\theta_{\mathrm{el}} = 0^\circ$（**上正下负**），三维单位来波向量 $\mathbf{u}(\phi, \theta_{\mathrm{el}}) = [\cos\theta_{\mathrm{el}}\cos\phi,\, \cos\theta_{\mathrm{el}}\sin\phi,\, \sin\theta_{\mathrm{el}}]^\top$。

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $\mathbf{w}_{\mathrm{MVDR}},\ \sigma_\phi$ | 最小方差无失真线性波束权重与独立编解码相位抖动半宽（弧度） | §18.1.2 |
| $\mathbf{e}_{\mathrm{art}},\ \alpha,\ \omega$ | 正交处理伪影分量、增强语音权重与原声回混比例（$\omega = 1 - \alpha$） | §18.1.3 |
| $\mathrm{AB\text{-}SDR},\ \lambda_{\mathrm{art}}$ | 伪影加权失真比与正交伪影惩罚倍数（专治高 SDR 劣化 WER） | §18.1.3 |
| $\tau_{\mathrm{ITD}},\ \alpha_{\mathrm{lat}}$ | 双耳到达时间差与侧向折返角 $\arcsin(\sin\phi)$（前后混淆锥根源） | §18.3.1 |
| $W_{\mathrm{FOA}},\ \mathbf{v},\ \mathbf{I}_a,\ \psi$ | AmbiX 全向声压、偶极振速、有功声强矢量与声场扩散度 | §18.3.1 |
| $\tau_p,\ \Delta f_{\mathrm{comb}},\ M_{\mathrm{shared}}$ | 助听器群延迟、梳状凹口间距（$1/\tau_p$）与双耳共享实数掩码 | §18.4.2 |

---

<a name="sec-18-1"></a>

## 18.1 物理阵列前端与全模态模型的接口契约

线性物理前端与神经大模型并非新旧替代关系，而是明确分工：**线性物理前端解决多麦几何相位与因果可分离问题，神经大模型解决语义与声学流形先验问题**。声波的跨麦微秒级相位信息一旦在入口处被混缩或独立编码破坏，后续网络参数再大也无法凭空还原。

![图 18-ARCH-1：四麦阵列物理前级、Spatial AuT 保相双流注入与助听器低延迟旁路架构](../figures/svg/svg_arch_ch18_spatial_array_aut_hearing_aid.svg)

**图 18-ARCH-1** 刻画了多通道相干阵列经物理前级分叉至空间大模型与低延迟助听器双支路的完整契约。左侧物理前级在同源时钟相干 PCM 域内以 `10～30 ms` 预算顺次完成多通道 AEC、WPE 去混响、MVDR 零陷波束与 OA 原音回混，明确回避“先独立编解码、后波束”这一红线（`60°` 抖动即跌 `14.7 dB` SINR，`90°` 抖动造 `59.5%` 伪扩散度）。右侧按延迟需求清晰分流：上方支路将 `[Mel, Ix, Iy, Iz]` 保相特征借 Spatial AuT 适配器多层注入冻结大模型，下方支路则守住 `<= 2 ms` 非对称 STFT 直通并把慢速场景理解放至异步旁路。落地判据明确：只要系统依赖跨麦相位零陷或开放式耳道直通，所有 `20～80 ms` 神经编解码均须位于物理前级之后或旁路异步侧。

<a name="sec-18-1-1"></a>

### 18.1.1 姊妹书物理前端到全模态大模型的三阶段接口地图

对接全模态大模型与全双工 Voice Agent（第 9～10 章）时，姊妹书《麦克风阵列信号处理》中的九类算法可按因果次序收束为三道接口关卡：

| 物理阶段与姊妹书归口 | 核心任务与代表算法 | 对全模态大模型与 Voice Agent 的接口价值 |
|---|---|---|
| **阶段 1 · 消已知回声与混响**<br>姊妹书第 6 章 AEC · 第 7 章 WPE | 声学回声消除（AEC，利用扬声器参考）与线性去混响（WPE） | 全双工对话前提：剔除外放回声防自打断，清除晚期混响保清辅音瞬态 |
| **阶段 2 · 几何定向与空间分离**<br>姊妹书第 4–5 章 DOA/波束 · 第 8–9 章分离 | 声源定位（GCC/SRP-PHAT）、线性无失真波束（DSB/MVDR）与空间分离 | 靠多麦相位差压制旁向干扰而不造频谱孔洞，输出 3D 方向线索 |
| **阶段 3 · 硬件同步与边缘接入**<br>姊妹书第 10–11、14–15 章 | 采样率频偏（SRO）补偿、一阶全景声（FOA）与低延迟微阵列 | 将前端耗时控在 `10～30 ms` 内，为端到端对话轮次留足预算 |

<a name="sec-18-1-2"></a>

### 18.1.2 “先阵列、后编码”相位破坏律与接口契约

边缘部署中常出现一种省带宽误区：先把阵列里每支麦克风分别经 Mimi 或 EnCodec 压成低码率 token，传到云端解码后再做波束形成。平面波导向矢量建模、4 麦均匀线阵时延表及最小方差无失真响应（MVDR）的 Wirtinger 复梯度闭式推导均完整归口于**姊妹书《麦克风阵列信号处理》第 4～5 章**；此处直接考察对接神经编解码时的核心物理禁令——**独立通道编解码如何系统性摧毁跨麦空域零陷**。

在相干 PCM 域（`E18-01`：$M_{\mathrm{mic}}=4$ 均匀线阵、间距 `4 cm`、`2 kHz`、正前目标与 `+45°` 同功率干扰），线性 MVDR 借微秒级跨麦相位对齐在 `+45°` 切出 **`-57.3 dB`** 深零陷，将输出 SINR 从单麦 `-0.04 dB` 推升至 **`25.1 dB`**（零失真保住目标幅值 `1.0`）。

用一则 4 麦均匀线阵纸笔口算即可看清这一空间零陷的物理机理：在声速 $c = 343\ \mathrm{m/s}$ 下，`2 kHz` 声波波长 $\lambda = c / f = 343 / 2000 \approx \mathbf{17.15\ \mathrm{cm}}$（近似取 `17 cm`），4 支麦克风相邻间距 $d = 4\ \mathrm{cm}$。当目标语音来自正前方 $0^\circ$ 时，声波同时抵达 4 支麦、程差与相位差均为 `0`，4 路信号同相叠加直接放大至单麦幅度的 **`4×`**（相对独立白噪带来 `+6.0 dB` 增益）。

当侧向干扰来自 $+45^\circ$ 时，相邻麦克风声程依次多走 $\Delta L = d\sin 45^\circ \approx 4 \times 0.707 = \mathbf{2.8\ \mathrm{cm}}$，相邻相位差约 $360^\circ \times (2.8 / 17) \approx \mathbf{59.3^\circ}$；MVDR 复权重在保持 $0^\circ$ 合成为 `1` 的前提下对 4 路干扰复矢量精细转相与配幅，令四个首尾相连的干扰矢量在复平面闭合归零，由此切出 `-57.3 dB` 深零陷。相关前端降噪失真与 `±45°` 空间方位听觉效果，可试听本节及 §18.3.2 音频 [`ch15_01_noisy_reverb_input.wav`](../codes/chapters/ch15/audio/ch15_01_noisy_reverb_input.wav)～[`ch15_06_binaural_right_45deg_foa.wav`](../codes/chapters/ch15/audio/ch15_06_binaural_right_45deg_foa.wav)。

现在假设 4 支麦先经独立神经编解码，各通道在频点 $f$ 引入独立均匀随机相位抖动 $\Delta\phi_m \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$（等效干扰导向矢量变为 $\tilde{\mathbf{a}}_i = \mathbf{a}_i \odot e^{\mathrm{j}\Delta\boldsymbol{\phi}}$）。令弧度制衰减因子 $\operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi) = \sin(\sigma_\phi)/\sigma_\phi$，展开期望功率可得**独立编解码相位破坏律**（`E18-02`）：

$$\mathbb{E}\!\left[\bigl|\mathbf{w}_{\mathrm{MVDR}}^H \tilde{\mathbf{a}}_i\bigr|^2\right] = \left|\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_i\right|^2 \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi) + \bigl(1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)\bigr)\,\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2 \tag{18-3}$$

其中 $\mathbf{a}_i$ 为原始干扰导向矢量，$\tilde{\mathbf{a}}_i$ 为失相后的等效导向矢量，$\sigma_\phi \in [0, \pi]$ 为相位抖动半宽（弧度），$\operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi) = \sin(\sigma_\phi)/\sigma_\phi$ 为相干保留因子，$\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2$ 为波束白噪增益。

式 `(18-3)` 揭示了独立的随机相位抖动如何瓦解空间零陷：原本精确反相抵消的相干干扰，会按漏能比 $1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$ 被打散成非相干白噪状能量并顺着白噪增益漏进输出端。当典型神经声码器引入 $\sigma_\phi = 60^\circ = \pi/3\ \mathrm{rad}$ 抖动时，$\operatorname{sinc}_{\mathrm{rad}}(\pi/3) = \frac{3\sqrt{3}}{2\pi} \approx 0.827$，相干功率保留率仅 `68.4%`，足足 **`31.6%`** 的干扰能量脱离零陷控制。退化自检同样清晰：$\sigma_\phi \to 0$ 时 $\operatorname{sinc}_{\mathrm{rad}}(0) = 1$，第二项归零并恢复 `-57.3 dB` 深零陷；$\sigma_\phi \to \pi$ 时 $\operatorname{sinc}_{\mathrm{rad}}(\pi) = 0$，空域零陷彻底消失。

`E18-02`（`300` 次仿真）按逐次分贝均值扫描五档相位抖动的结果如下（注意因对数函数的凹性，先算功率均值再取分贝得到的 `-10.1 dB` 与逐次转分贝再平均得到的 `-12.4 dB` 在 `60°` 档存在 `2.3 dB` 的琴生差，评测对比时须保持同一聚合口径）：

| 独立通道相位抖动 $\sigma_\phi$ | 目标保留幅值 | 干扰零陷泄漏（dB） | 输出平均 SINR（dB） | 相对相干 PCM 损失（dB） |
|---:|---:|---:|---:|---:|
| **`0°`（先波束，后编码）** | **`1.000`** | **`-57.3`** | **`25.1`** | `0.0` |
| `15°`（轻度抖动） | `0.992` | `-23.5` | `20.6` | `-4.5` |
| `30°`（中度编解码失真） | `0.964` | `-18.7` | `16.8` | `-8.2` |
| `60°`（典型神经声码器） | `0.860` | `-12.4` | `10.4` | **`-14.7`** |
| `90°`（低码率独立 RVQ） | `0.720` | `-9.7` | `5.8` | **`-19.3`** |

仅 `15°` 抖动就会把 `-57.3 dB` 深零陷抬升 `33.7 dB`；达 `60°` 时 SINR 暴跌 **`14.7 dB`** 且目标语音自身被相消近 `14%`。由此确立多麦系统必须遵守的**物理接口契约**：**同源时钟相干多麦原始 PCM $\to$ AEC $\to$ WPE $\to$ 线性 MVDR $\to$ 神经音频编解码器 / 全模态大模型**。

从工程链路落地上看，这条接口契约还隐含三项交付约束：第一，麦克风硬件必须共享同一主时钟晶振（如 TDM / I2S 同步采样），避免 USB 多声卡各自独立晶振造成数十 ppm 的采样率漂移；第二，前端输出到语音编码器的音频必须标明采样率与帧对齐时间戳，防止下游 VAD 或流式切片误吞声学前导帧；第三，若后端是全双工对话系统（第 9 章），AEC 参考信号须取自功率放大器前或真实硬件回采回路，避免非线性喇叭失真击穿线性回声抵消。

![图 18-SVG 统一空间坐标、FOA 球谐极性与 MVDR 零陷指向](../figures/svg/svg_ch18_foa_beamforming.svg)

![图130 麦克风阵列物理前端（AEC/WPE/MVDR）到神经编解码与全模态大模型的系统衔接图](../figures/fig130_concept_array_to_omni_bridge.png)

**图 18-SVG** 与 **图 130** 展示了这一前端接口全景：图 18-SVG 统一了全章右手坐标系、4 通道 FOA 极性与 MVDR 在 `+45°` 切出的深零陷（极坐标绘底截断至 `-35 dB`）；图 130 标明了 `(4, 160000)` 同步 PCM 必须先在左栏物理域收敛为单通道 `(1, 160000)`，再经中栏观测回混或生成式增强，最后才进入 `12.5 Hz` 神经编解码序列与全模态大模型（并用声纹/语义先验反哺前端提取）。

> **失效边界**：若多支麦克风采用独立廉价晶振且存在 `> 50 ppm` 未补偿采样率频偏（SRO），或工作频率超过半波长间距（$d > \lambda/2$）引发空间栅瓣混叠，即便未经神经编解码，跨麦相干性也会在数百毫秒内瓦解，须先执行在线 SRO 重采样补偿。

<a name="sec-18-1-3"></a>

### 18.1.3 SE–ASR 失配悖论、Iwamoto OPD 分解与观测回混（OA）

单麦手机或耳机无法部署多麦线阵时，给 Whisper 或语音大模型前端直接串接激进非线性降噪器，常出现 **SE–ASR 失配悖论**：客观听感与标准 SDR 大涨，下游 ASR 词错率反而升高。Iwamoto 等人（`arXiv:2201.06685`）用**正交投影分解（OPD）**揭示了几何根因：原始带噪观测 $\mathbf{y} = \mathbf{s} + \mathbf{n}$ 完全躺在干净语音 $\mathbf{s}$ 与自然噪声 $\mathbf{n}$ 张成的二维物理平面内（矩阵 $\mathbf{A} = [\mathbf{s}, \mathbf{n}]$ 的列空间），多条件预训练的 ASR 已见过这片平面上的平稳底噪；而单麦非线性掩码强压频点会雕出“水泡状”音乐噪声与辅音孔洞，垂直刺出二维平面成为识别器陌生的正交伪影。

用 $\mathbf{P}_s = \mathbf{s}\mathbf{s}^\top/\|\mathbf{s}\|_2^2$ 与 $\mathbf{P}_{sn} = \mathbf{A}(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ 将任意增强输出 $\hat{\mathbf{s}}$ 精确拆为两两正交的三项（`E18-03`）：

$$
\begin{aligned}
\mathbf{s}_{\mathrm{target}} &= \mathbf{P}_s \hat{\mathbf{s}} = \gamma_s \mathbf{s}, \qquad \gamma_s = \frac{\mathbf{s}^\top \hat{\mathbf{s}}}{\|\mathbf{s}\|_2^2}, \\
\mathbf{e}_{\mathrm{noise}} &= (\mathbf{P}_{sn} - \mathbf{P}_s)\,\hat{\mathbf{s}}, \\
\mathbf{e}_{\mathrm{art}} &= (\mathbf{I}_N - \mathbf{P}_{sn})\,\hat{\mathbf{s}}.
\end{aligned} \tag{18-4}
$$

其中 $\mathbf{P}_s$ 与 $\mathbf{P}_{sn}$ 分别为语音轴与“语音+噪声”二维画纸的正交投影阵，$\gamma_s$ 为语音幅度增益，$\mathbf{s}_{\mathrm{target}}, \mathbf{e}_{\mathrm{noise}}, \mathbf{e}_{\mathrm{art}}$ 依次为目标语音、面内残余噪声与垂直正交伪影。因为三向量两两内积恒为零，有限长非正交样本上依然严格满足勾股能量守恒：

$$\|\hat{\mathbf{s}}\|_2^2 = \|\mathbf{s}_{\mathrm{target}}\|_2^2 + \|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \|\mathbf{e}_{\mathrm{art}}\|_2^2. \tag{18-5}$$

其中右侧三项依次记作目标功率 $P_t$、残余噪声功率 $P_n$ 与正交伪影功率 $P_a$。据此定义残余信噪比 $\mathrm{SNR}_{\mathrm{res}}$、目标信伪比 $\mathrm{SAR}_{\mathrm{tgt}}$ 以及 Ochiai 等人（`arXiv:2404.14860`）提出的伪影加权失真比 $\mathrm{AB\text{-}SDR}$：

$$
\begin{aligned}
\mathrm{SNR}_{\mathrm{res}} &= 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2}, \qquad
\mathrm{SAR}_{\mathrm{tgt}} = 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \\
\mathrm{AB\text{-}SDR}(\lambda_{\mathrm{art}}) &= 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \lambda_{\mathrm{art}}\|\mathbf{e}_{\mathrm{art}}\|_2^2}.
\end{aligned} \tag{18-6}
$$

其中 $\lambda_{\mathrm{art}} > 1$ 为正交处理伪影的功率惩罚倍数（取 $\lambda_{\mathrm{art}} = 1$ 时退回标准 SDR）。无需重训前后端，**观测回混（Observation Adding, OA）**只做一行线性混合：

$$\hat{\mathbf{y}}(\alpha) = \alpha\,\hat{\mathbf{s}} + (1 - \alpha)\,\mathbf{y}, \qquad \alpha \in [0, 1]. \tag{18-7}$$

其中 $\alpha$ 为增强输出保留权重，$\omega = 1 - \alpha$ 为原始带噪观测 $\mathbf{y}$ 的回混比例。因为原始观测完全躺在物理画纸里、正交伪影恒为零，回混后伪影功率按 $\alpha^2$ 骤降（对半混合 $\alpha = 0.5$ 时伪影能量立减四分之三）：

$$\mathbf{e}_{\mathrm{art}}(\alpha) = (\mathbf{I}_N - \mathbf{P}_{sn})\bigl(\alpha\hat{\mathbf{s}} + (1 - \alpha)\mathbf{y}\bigr) = \alpha\,\mathbf{e}_{\mathrm{art}} \implies \|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2 = \alpha^2 \|\mathbf{e}_{\mathrm{art}}\|_2^2. \tag{18-8}$$

其中 $\mathbf{e}_{\mathrm{art}}(\alpha)$ 为回混后的正交伪影分量。同时目标分量随回混线性回升，令有限长样本的语噪投影相关系数为 $c = \mathbf{s}^\top\mathbf{n}/\|\mathbf{s}\|_2^2$，目标信伪比随回混比例 $\omega = 1 - \alpha$ 单调爬升（`E18-04`）：

$$\frac{\|\mathbf{s}_{\mathrm{target}}(\alpha)\|_2^2}{\|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2} = \left(\gamma_s + (1+c)\frac{1 - \alpha}{\alpha}\right)^{\!2}\,\frac{\|\mathbf{s}\|_2^2}{\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \qquad \alpha \in (0, 1]. \tag{18-10}$$

其中 $\mathbf{s}_{\mathrm{target}}(\alpha)$ 为回混后的目标语音投影，$(1-\alpha)/\alpha$ 随原声回混严格递增。

用一个 3 维极小手算例直观核对这一机制：设干净语音 $\mathbf{s} = [1.0, 0, 0]^\top$、噪声 $\mathbf{n} = [0.2, 1.0, 0]^\top$，原始观测 $\mathbf{y} = [1.2, 1.0, 0]^\top$；某非线性增强输出为 $\hat{\mathbf{s}} = [0.85, 0.25, 0.40]^\top$，第三维 `0.40` 即刺出二维画纸的正交伪影。在 $\lambda_{\mathrm{art}} = 10$ 下，纯增强（$\alpha = 1.0$）虽然标准 SDR 达 `+5.12 dB`，AB-SDR 却被正交伪影拖垮至 **`-3.62 dB`**；只需对半回混原声（$\alpha = 0.5$），向量变为 `[1.025, 0.625, 0.200]`，伪影功率从 `0.16` 缩为 `0.04`，标准 SDR 略降至 `+3.87 dB`，AB-SDR 却跃升 **`+4.85 dB`** 至 **`+1.24 dB`**，目标 $\mathrm{SAR}_{\mathrm{tgt}}$ 更从 `6.55 dB` 飙升至 **`14.19 dB`**。

在 `E18-03 / E18-04`（$\lambda_{\mathrm{art}} = 10$）全网格扫描中，线性 MVDR 伪影为零、`SDR = AB-SDR = 13.03 dB`；单麦激进 SE 的各档观测回混对比如下：

| 增强权重 $\alpha$（回混 $\omega = 1 - \alpha$） | 标准 SDR（dB） | 目标 $\mathrm{SAR}_{\mathrm{tgt}}$（dB） | AB-SDR（dB） | ASR 代理 WER（%） |
|---:|---:|---:|---:|---:|
| `0.0`（纯原始带噪） | `3.07` | $+\infty$（无伪影） | `3.07` | `17.8` |
| **`0.5`（粗网格最优）** | `7.17` | `18.8` | **`5.07`** | **`13.1`** |
| `0.6`（工程常用甜点） | `8.20` | `17.1` | `4.85` | `13.5` |
| `1.0`（纯激进 SE） | **`11.45`** | `12.2` | `2.16` | **`20.8`**（劣于原声） |

![图69 SE-ASR 失配悖论：Iwamoto 正交投影分解、观测回混（OA）单调增 SAR 与 U 型 WER 曲线](../figures/fig69_ch14_se_asr_opd_oa.png)

**图 69** 对照了上述反差：左图 `(a)` 直观展示单麦非线性 SE 的标准 SDR 与 AB-SDR 裂开 `-9.3 dB` 鸿沟；右图 `(b)` 中原声回混比例 $\omega$ 拉高 SAR 并使代理 WER 在最优点 $\omega^* = 0.53$ 处走出 U 型谷底（`13.07%`）。

**耳机试听实验室（Group A：4 段增强对照，共享增益 `0.7594`，试听前请调低音量）**：基于真实普通话女声（`zh_female_clean.wav`）叠加真实咖啡厅人声噪声（`env_cafe_babble_real.wav`），重点听辨停顿间隙与清辅音处的底噪质地：

| 试听音频链接（`3.20 s / 16 kHz`） | 左/右耳电平（dBFS） | 听音要点与 OPD / OA 诊断 |
|---|---:|---|
| [ch15_01_noisy_reverb_input.wav](../codes/chapters/ch15/audio/ch15_01_noisy_reverb_input.wav) | `-18.3` / `-18.2` | 真实女声叠咖啡厅底噪（`+2 dB SNR`）与 `0.35 s` 混响，共振峰连贯 |
| [ch15_02_aggressive_se_musical_noise.wav](../codes/chapters/ch15/audio/ch15_02_aggressive_se_musical_noise.wav) | `-20.9` / `-20.7` | 激进非线性谱减压低背景却爆出“金属水泡”与辅音空洞（$\mathrm{SAR} = 4.4\ \mathrm{dB}$） |
| [ch15_03_observation_adding_balanced.wav](../codes/chapters/ch15/audio/ch15_03_observation_adding_balanced.wav) | `-20.1` / `-19.9` | 回混 `40%` 原声（$\alpha = 0.60$）：温和底噪填平孔洞，$\mathrm{SAR}$ 跃升至 **`9.5 dB`** |
| [ch15_04_generative_clean_recon.wav](../codes/chapters/ch15/audio/ch15_04_generative_clean_recon.wav) | `-20.4` / `-20.4` | 真实女声干声参考（未跑增强模型），作 §18.2 流形重建目标对照 |

> **立即动手（`omni-lab toy 11`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 11`（支持 `--in your_voice.wav`），10 秒内亲耳对比激进过度降噪制造的“金属空洞”与下节 `2 ms` 梳状滤波染色。
>
> **衔接卷一第 4 章 TSE / PSE 与失效边界**：观测回混要求增强输出与原声严格时间对齐；更重要的是，在 `SNR < -5 dB` 或**存在清晰竞争人声（鸡尾酒会）**时，回混原声会把干扰人声一并拉回，使单麦降噪与 OA 双双失效——此时必须衔接卷一[第 4 章](04_asr-translation-speaker.md)的**目标说话人提取（TSE）与声纹个性化语音增强（PSE）**，以注册声纹或视听线索定向锁定目标说话人，再交由后端 ASR / 全模态模型解码。

---

<a name="sec-18-2"></a>

## 18.2 生成式语音增强的幻觉边界与多说话人前端衔接

把两张清晰人像做像素平均只会得到模糊虚像；同理，强噪声掩蔽下同一帧带噪清辅音可能对应 `/s/` 也可能对应 `/f/`，判别式 MSE 回归取条件均值会把两个高频峰摊平成发闷的半峰。**生成式语音增强**改从干净语音流形分布中采样，避开了均值模糊，却引入一道更隐蔽的工程风险：**在极低信噪比下，语言先验会自信地把听不清的词“脑补”成另一个音质清脆却完全错误的词（音素幻觉）**。

![图 18-ARCH-2：神经语音增强与多说话人分离四路线架构对照（TF-GridNet-BSRNN / MeanFlowSE / Miipher-2-UniSE / LLaSE-G1）](../figures/svg/svg_arch_ch18_neural_se_separation_routes.svg)

**图 18-ARCH-2** 将当代神经语音增强与多说话人分离横向划为四条互补架构路线。左侧判别式时频骨干（`TF-GridNet / BSRNN / SpatialNet`）直接在复数 STFT 域回归掩码，保证 `0%` 音素幻觉却在极低 SNR 下易出现均值模糊；中间两栏分别以 `MeanFlowSE`（平均速度场加 JVP 拉直为 1-NFE 单步）平衡实时延迟与流形锐度，以及 `Miipher-2 / UniSE`（冻结 USM 加并行适配器，`RTF = 0.0078`）撬动百万小时级离线语料提纯，同时警示硬离散输入 `SELM` 在 `-5 dB` 高达 `48.2%` 的幻觉悬崖；最右栏 `LLaSE-G1` 借双通道连续 WavLM 特征免任务 ID 统一五类增强分离任务并把 `-5 dB` 幻觉压降 `3.2×` 至 `15.1%`，但默认 `X-Codec 2.0` 权重带非商用许可约束。工程选型应按任务容错底线对号入座：验证码与医疗场景优先判别式或观测回混，实时通话选 1-NFE 流匹配，离线语料清洗选冻结 SSL 并行适配器，统一多任务前端则须同步查清四层许可。

<a name="sec-18-2-1"></a>

### 18.2.1 三条演进主线与多说话人前端协作（年份名录见 `ecosystem.html`）

当前语音增强与修复的完整模型年份谱系、公开基准分数及四层许可账本均已统一归口[生态与合规总库](../site/ecosystem.html#tab-repos)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)（通用声音与乐器提示分离见[第 8 章 §8.4](08_music-sfx-av-generation.md#sec-8-4)）。从系统架构看，语音前端增强与修复正沿三条路线分工：

- **路线一 · 高效判别式与线性注意力骨干**：面向中高信噪比实时降噪与低延迟鸡尾酒会分离，将时频全子带交互的算力压入端侧预算，但在单麦激进压噪时容易引入 §18.1.3 的 OPD 伪影。
- **路线二 · 连续扩散与 1-NFE 单步流匹配**：在频谱或 SSL 潜空间学习干净语音流形分布，避开判别式均值模糊，通过平均速度场（如 `MeanFlowSE`）将推理压缩至单步前向。
- **路线三 · 连续输入语音大模型与离线语料清洗**：放弃易丢声学置信度的硬离散量化，改由连续 SSL 特征驱动统一多任务修复（去噪、目标提取、丢包隐藏与回声抑制），或采用冻结大编码器配轻量并行适配器完成百万小时级离线语料清洗。

在真实会议、课堂与家庭场景中，环境干扰往往不只是空调或街道稳态底噪，而是**与目标说话人能量相当的清晰竞争人声**。常规无条件语音增强既无法判断哪一路人声属于目标用户，也会在强人声串扰下触发严重的文本幻觉。此时必须与卷一[第 4 章](04_asr-translation-speaker.md)的**声纹注册个性化语音增强（PSE）**与**目标说话人提取（TSE）**形成两级衔接：多麦设备先用线性空间前端锁定目标方位，再交由条件 PSE/TSE 滤除同方向或近旁干扰者；单麦设备则直接以注册声纹嵌入或唇动视觉提示引导连续输入增强器，把干净目标语音送入后端 ASR 或全模态大模型，而非盲目叠加通用单麦降噪与观测回混。

<a name="sec-18-2-2"></a>

### 18.2.2 四项核心取舍、许可红线与多说话人前端衔接

1. **连续特征输入取代硬离散量化（`SELM` $\to$ `LLaSE-G1 / UniSE`）**：`SELM`（`2312.09747`）先对带噪 WavLM 做 $k$-means 硬量化再送入 LM，低信噪比下丢掉了连续声学置信度，极易诱发音色漂移与音素篡改。`LLaSE-G1`（`2503.00493`）改用连续 WavLM 输入并以双通道 I/O 免任务 ID 统一去噪、**目标说话人提取（TSE）**、回声消除、丢包隐藏与双人分离五大任务，直接呼应卷一[第 4 章](04_asr-translation-speaker.md)的 TSE / PSE 前端统一趋势。
2. **1-NFE 单步平均流匹配破除延迟墙（`MeanFlowSE`）**：传统多步扩散精修（如 `Diffiner`）实时率吃紧；衔接[第 14 章 §14.4](14_streaming-serving-edge.md#sec-14-4)的 **`MeanFlowSE`**（`2509.23299`）借平均速度场与 JVP 实现免教师蒸馏 **1-NFE 单步生成**，兼顾实时延迟与流形锐度。
3. **百万小时语料离线清洗看吞吐（`Miipher-2`）**：`Miipher-2`（`2505.04457`）冻结多语 USM、仅用并行适配器配合 WaveFit 在 TPU v4i 批 8 跑出 **`RTF = 0.0078`**；按 64 卡满载清洗百万小时语料核算（`E18-06`），仅需约 `5.1` 天，较自回归增强器（`RTF = 0.15`，`97.7` 天）省算力 **`19.2×`**。
4. **开源许可分层警示**：`LLaSE-G1` 代码虽为 Apache-2.0，默认依赖的 **X-Codec2 权重附带 `CC-BY-NC-4.0`**，商用前须替换为商业清白编解码器并查清四层依赖（见 [HB-06 §3.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3)）。

<a name="sec-18-2-3"></a>

### 18.2.3 低信噪比音素幻觉悬崖与 URGENT 指标—感知裂谷

在 `-5 dB` 街头车流中，用户报出人名 `"Kobe"` 或验证码 `"3-7-2"`，强语言先验的生成式模型可能输出音质极佳的 `"code"`。零 GPU 实验 `E18-05` 在 8 音素原型与含 `35%` 专有名词跳转的序列上横跨 `-10` 至 `+10 dB` 对比了判别式 MMSE、硬离散输入 SELM 与连续似然混合 LM：

| 输入 SNR | 判别式（离流形 MSE / 错率） | 离散输入 SELM（错率 / 幻觉率） | 连续混合输入（错率 / 幻觉率） | 生成式离流形 MSE |
|---:|---:|---:|---:|---:|
| **`-10 dB`** | `0.164` / `74.8%` | `81.5%` / **`58.8%`** | `72.3%` / **`28.6%`** | **`0.000`** |
| **`-5 dB`** | `0.127` / `54.0%` | `71.2%` / **`48.2%`** | `50.4%` / **`15.1%`** | **`0.000`** |
| `+5 dB` | `0.056` / `2.9%` | `26.8%` / `19.1%` | **`2.6%`** / **`0.0%`** | `0.000` |

![图162 生成式语音增强在 -10 至 +10 dB 信噪比下的音素幻觉悬崖与 -5 dB 多维 URGENT 评测剖面](../figures/fig162_ch15_gen_se_hallucination_urgent.png)

**图 162** 精准刻画了 **URGENT 2024～2026 挑战赛**（`2506.01611`、`2601.13531`）揭示的**指标—感知裂谷**：左栏显示保留连续声学似然在 `-5 dB` 把音素幻觉压降 **`3.2×`**（由 `48.2%` 降至 `15.1%`），于 `+5 dB` 清零；右栏 `-5 dB` 剖面则暴露了两类生成模型在“流形自然度”拿满分 `100%`（听感像干净真人），但在“内容保真与信号重建”反落后于判别式基线的本质矛盾（`E18-06` 算例中侵入式 SI-SDR 与模拟 MOS 的 Spearman 相关系数为 **`-0.49`**）。

工程上线前，如何把生成式 SE 的听感优势与低幻觉要求兼得？实践中可采用三道协同防线：

| 业务场景与信噪比区间 | 前端与增强配置 | 保真防幻觉验收动作 |
|---|---|---|
| **高保真报数 / 医疗问诊（任意 SNR）** | 多麦线性前端优先；单麦用观测回混（$\alpha \in [0.5, 0.6]$）或卷一 Ch04 注册声纹 PSE | 关闭无约束生成式补全，以同口径 WER/CER 与数字串精确率为一票否决线 |
| **日常语音通话与会议（`0～+15 dB`）** | 连续输入生成式 SE（如 `MeanFlowSE` / `LLaSE-G1`）衔接后端 ASR/LLM | 并行核验 `SIM-o / SIM-r` 音色漂移与同组盲听，防止副语言与高频擦音畸变 |
| **极噪街头或强竞争人声（`< -5 dB`）** | 先经阵列波束或视听 TSE 锁定目标说话人，再启用置信度门控 | 当输入声学置信度低于阈值时主动回退“请重说”提示，避免靠语言先验编造词句 |

对照[第 15 章](15_evaluation-benchmarks-selection.md)四条音频评测红线，任何前端增强器的上线验收均须同时提供侵入式内容保真（WER/PER）、说话人一致性（区分 `SIM-o` 与 `SIM-r`）与同组盲听三线证据，不可仅凭单维 UTMOS 或 DNSMOS 放行。

---

<a name="sec-18-3"></a>

## 18.3 空间音频坍缩规律、Spatial AuT 接口与 SING 单麦概览

多数通用音频大模型在入口处把多通道录音强行混缩成单声道，瞬间擦除全部三维几何线索。本节精简双耳与一阶全景声基础（完整推导见姊妹书第 2、14、18 章），聚焦**单声道混缩空间坍缩、空间大模型接口契约与 SING 单麦微结构**。

<a name="sec-18-3-1"></a>

### 18.3.1 双耳前后混淆锥与 AmbiX 一阶全景声（FOA）核心表达

人耳定位依靠低频（`< 1.5 kHz`）双耳时间差 **ITD**、高频（`> 1.5 kHz`）头颅遮挡声级差 **ILD** 与外耳廓 **HRTF**（工程标准 SOFA 2.1）。按球头半径 $a_{\mathrm{head}} = 0.0875\ \mathrm{m}$、声速 $c = 343.0\ \mathrm{m/s}$ 及侧向折返角 $\alpha_{\mathrm{lat}} = \arcsin(\sin\phi) \in [-\pi/2, +\pi/2]$，Woodworth 衍射公式给出双耳时间差：

$$\tau_{\mathrm{ITD}}(\phi) = \frac{a_{\mathrm{head}}}{c}\bigl(\alpha_{\mathrm{lat}} + \sin\alpha_{\mathrm{lat}}\bigr). \tag{18-11}$$

其中 $a_{\mathrm{head}} = 0.0875\ \mathrm{m}$ 为等效刚性球头半径，$c = 343.0\ \mathrm{m/s}$ 为声速，$\alpha_{\mathrm{lat}} = \arcsin(\sin\phi) \in [-\pi/2, +\pi/2]$ 为侧向折返角（代入须用弧度）。因为 $\sin 135^\circ = \sin 45^\circ$，左前 $+45^\circ$ 与左后 $+135^\circ$ 共享完全相同的 $\tau_{\mathrm{ITD}} = \mathbf{+0.381\ \mathrm{ms}}$（正左 $+90^\circ$ 达峰值 `0.656 ms`），构成纯双耳无法分辨的**前后混淆锥**；且当频率越过约 `1.5 kHz`、半波长短于两耳间距后，ITD 出现相位缠绕，定位主导权交棒给高频头影 ILD。

![图153 双耳定位物理直觉：ITD 路径差与 ILD 头影、前后混淆锥及 4 通道 FOA 破局](../figures/fig153_concept_binaural_itd_ild_cone.png)

为单帧覆盖全三维球面并彻底打破前后盲区，工业界采用 **AmbiX（ACN 通道序 `[W, Y, Z, X]` / SN3D 归一化）一阶全景声（FOA）**：由 1 支全向声压话筒 $W_{\mathrm{FOA}}$ 配 3 支正交 8 字形偶极振速话筒 $(Y, Z, X)$ 组成：

$$\mathbf{b}_{\mathrm{AmbiX}}[n] = \begin{bmatrix} W_{\mathrm{FOA}}[n] \\ Y[n] \\ Z[n] \\ X[n] \end{bmatrix} = \begin{bmatrix} 1 \\ \cos\theta_{\mathrm{el}}\sin\phi \\ \sin\theta_{\mathrm{el}} \\ \cos\theta_{\mathrm{el}}\cos\phi \end{bmatrix} s[n] = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} s[n]. \tag{18-12}$$

式中 $s[n]$ 为干声源，$\mathbf{u} = [u_x, u_y, u_z]^\top$ 为三维单位来波方向。左前 $+45^\circ$ 时 $X = +0.707\,s$，左后 $+135^\circ$ 时 $X = -0.707\,s$，符号翻转一眼区分前后。在 STFT 时频域令振速谱 $\mathbf{v}[k,\ell] = [X, Y, Z]^\top$，取声压复共轭与振速乘积实部即可过滤驻波、得到三维**有功声强矢量** $\mathbf{I}_a$ 与声能密度 $E$，跨时频累加为 $\bar{\mathbf{I}}_a = [I_x, I_y, I_z]^\top$ 与 $\bar{E}$ 后直接反解三维来向与**声场扩散度** $\psi \in [0, 1]$（自由直达声 $\psi=0$，各向同性强混响 $\psi\to 1$，`E18-07`）：

$$\mathbf{I}_a[k, \ell] = \operatorname{Re}\!\Bigl(W_{\mathrm{FOA}}^*[k, \ell]\,\mathbf{v}[k, \ell]\Bigr), \qquad E[k, \ell] = \frac{1}{2}\Bigl(\bigl|W_{\mathrm{FOA}}[k, \ell]\bigr|^2 + \|\mathbf{v}[k, \ell]\|_2^2\Bigr). \tag{18-13}$$

其中 $W_{\mathrm{FOA}}^*$ 为全向声压谱的复共轭，$\mathbf{v}[k,\ell] = [X, Y, Z]^\top$ 为三维偶极振速谱，实部运算天然滤除相位差 $90^\circ$ 的原地晃动驻波。跨时频累加为全局声强 $\bar{\mathbf{I}}_a = [I_x, I_y, I_z]^\top$ 与总声能 $\bar{E}$ 后，即可直接反解三维方位角 $\hat{\phi}$、仰角 $\hat{\theta}_{\mathrm{el}}$ 与声场扩散度 $\psi$：

$$\hat{\phi} = \operatorname{atan2}(I_y, I_x), \qquad \hat{\theta}_{\mathrm{el}} = \operatorname{atan2}\!\left(I_z,\ \sqrt{I_x^2 + I_y^2}\right), \qquad \psi = 1 - \frac{\|\bar{\mathbf{I}}_a\|_2}{\bar{E}}. \tag{18-15}$$

其中 $\psi \in [0, 1]$ 刻画直达声清晰度与房间漫反射比例：自由场单源下 $\psi = 0$（`E18-07` 三组方向大圆角误差均为 `0.0°`），而 24 源各向同性漫反射场中实测扩散度高达 **`0.978`**，逼近理想极限 `1.0`。

<a name="sec-18-3-2"></a>

### 18.3.2 单声道混缩空间坍缩与独立通道编码伪扩散度

将 4 通道 FOA 压成单声道送入大模型会触发不可逆的信息坍缩（`E18-08`）：

- **单通道 $W_{\mathrm{FOA}}$ 零 Fisher 信息**：自由场中全向压力 $W_{\mathrm{FOA}}[n] = s[n]$ 与来波角度无关，按数据处理不等式，上游偏导归零后任何大模型都凭空变不出方向（均匀方位先验下圆弧误差退化至 `90°`）：

$$\frac{\partial W_{\mathrm{FOA}}[n]}{\partial \phi} \equiv 0, \qquad \frac{\partial W_{\mathrm{FOA}}[n]}{\partial \theta_{\mathrm{el}}} \equiv 0 \implies \mathcal{I}_{\mathrm{Fisher}}(\phi, \theta_{\mathrm{el}}) = \mathbf{0}_{2\times 2}. \tag{18-16}$$

其中 $\mathcal{I}_{\mathrm{Fisher}}(\phi, \theta_{\mathrm{el}})$ 为关于方位角与仰角的 $2 \times 2$ 费舍尔信息矩阵；信息阵全零意味着方向互信息归零。

- **四通道算术平均等值锥**：求均值 $\frac{1}{4}(1+u_x+u_y+u_z)s[n]$ 把三维球面压成单一增益，`(30°, 15°)` 与 `(60°, 15°)` 混缩波形完全相同。
- **四通道独立编码伪扩散度**：即使保留 4 通道，若各自经独立声码器引入均匀相位抖动半宽 $\sigma_\phi$（弧度），有功声强模长会按 $\operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$ 衰减，在干声中凭空造出**伪扩散度**：

$$\psi_{\mathrm{art}}(\sigma_\phi) = 1 - \left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2}. \tag{18-18}$$

其中 $\sigma_\phi \in [0, \pi]$ 为独立通道相位抖动半宽（弧度），$\psi_{\mathrm{art}} \in [0, 1]$ 为凭空制造的虚假扩散度。下表对比 `E18-08` 四档相位抖动的理论与实测偏差：

| 独立通道相位抖动 $\sigma_\phi$ | 声强保留率 $\lVert\bar{\mathbf{I}}_a\rVert/\bar{E}$ | 实测伪扩散度 $\psi$ | 理论伪扩散度式 (18-18) |
|---:|---:|---:|---:|
| `0°`（联合保相 FOA） | `1.000` | `0.000` | `0.000` |
| `20°`（轻度相位偏移） | `0.960` | `0.040` | `0.040` |
| `45°`（中度编码失真） | `0.814` | `0.186` | `0.189` |
| **`90°`（独立 RVQ 声码器）** | **`0.405`** | **`0.595`** | **`0.595`**（$= 1 - 4/\pi^2$） |

当独立 RVQ 声码器引入 `90°` 相位抖动时，近 `60%` 的直达声强被抹平，把消声室干声扭曲成强混响大厅。

![图70 一阶全景声（FOA/AmbiX）有功声强定位、单声道混缩空间坍缩与独立编码伪扩散度曲线](../figures/fig70_ch14_foa_spatial_collapse.png)

**图 70** 左栏展示单声道混缩如何让 `+45° / +135° / -60°` 的声强箭头瞬间塌缩至圆心红叉 `||I_a|| = 0`；右栏绘出式 `(18-18)` 理论蓝线与独立相位扰动实测红点的紧密吻合。

**耳机试听实验室（Group B：3 段 AmbiX FOA 双耳对照，共享增益 `1.1134`，请戴耳机并先调低音量）**：

| 双耳试听链接（`3.20 s / 16 kHz`） | 左/右耳电平（dBFS） | 双耳 ILD（dB） | 听音要点 |
|---|---:|---:|---|
| [ch15_05_binaural_left_45deg_foa.wav](../codes/chapters/ch15/audio/ch15_05_binaural_left_45deg_foa.wav) | `-19.9` / `-23.0` | **`+3.17`** | FOA `+45°` 左前真实女声：左耳更响且早到 `+0.38 ms`，声像锁左前 |
| [ch15_06_binaural_right_45deg_foa.wav](../codes/chapters/ch15/audio/ch15_06_binaural_right_45deg_foa.wav) | `-23.0` / `-19.9` | **`-3.17`** | FOA `-45°` 右前精确镜像：右耳更响且早到 `-0.38 ms`，声像跳右前 |
| [ch15_07_mono_downmix_spatial_collapse.wav](../codes/chapters/ch15/audio/ch15_07_mono_downmix_spatial_collapse.wav) | `-22.5` / `-22.5` | **`0.00`** | 仅留 $W_{\mathrm{FOA}}$ 单声道混缩：左右耳逐点相同，声像塌回颅内正中 |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1" data-sim-title="Lab 6B 互动微模拟器：4 通道 FOA 空间声场与单声道坍缩实时试听">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 6B 4 通道 FOA 方位罗盘与单声道坍缩实时试听
      <span class="sim-embed-sub">展开后切至面板 B（Tab 6B），交替点击 +45° FL 与 +135° BL 验证混淆锥破局（ITD 冻结在 +0.381 ms 而 X 翻号），再点击反例 B 亲耳体验单声道混缩空间坍缩</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-18-3-3"></a>

### 18.3.3 Spatial AuT 空间大模型接口契约与 SING 单麦物理微结构概览

为了让语音与全模态大模型原生读懂三维声景而不破坏通用单声道能力，2024～2026 年的**空间音频编码器与 Spatial AuT / 空间大模型接口**收敛出两条清晰工程契约（完整模型年份表如 Spatial-AST、ELSA、Sci-Phi、Spatial-Omni、MiDashengLM-Spatial、SAIL、HLR-LLM、DCASE Stereo SELD 与空间音频生成谱系详见[生态与合规总库](../site/ecosystem.html#tab-repos)）：

- **契约一 · 保相双流注入（不替换原单声道语义干路）**：双耳场景输入“左右梅尔谱 + 跨耳相位差 IPD 正余弦”，4 通道 FOA 场景输入“全向梅尔谱 + 归一化三维有功声强矢量”，经轻量空间编码器（如 `SO-Encoder`、`Spatial-Dasheng` 等热插拔 Spatial AuT 风格适配器）按时间帧对齐并多深度注入冻结语义主干。这一接口契约既保住原有单声道 ASR 与语音理解精度，又为模型注入方位、距离、房间混响 $T_{60}$ 推理及多声源属性绑定能力。
- **契约二 · 联合多通道编码与标准格式对齐**：面向双耳或 4 通道 FOA 生成时，须避免对各通道分别套用独立声码器（否则按式 18-18 引入高达 `59.5%` 的伪扩散度），应联合预测单源内容与空间传递特征；同时在数据管线入口统一校验 `AmbiX (ACN/SN3D)` 通道序与右手坐标系符号，防止训练与推理出现左右镜像或前后翻转。
- **契约三 · 立体声日常视频迁移（DCASE Stereo SELD）**：当终端只有普通手机双声道录音而非 4 通道全景阵时，遵循 DCASE Stereo SELD 协议输出“画面内/外判定 + 水平方位 + 距离估计”，并与第 19 章视觉主动说话人检测（ASD）互补解决前后混淆锥。

**`SING` 单麦物理微结构概览（`arXiv:2504.08907`，`E18-10`）**：超轻眼镜或胸针放不下 4 支同步麦时，**SING** 仅用 1 支单麦套上 3D 打印非对称微腔壳体（程差 $\Delta L \approx 1\text{–}4\ \mathrm{cm}$），借直达波与壳内折返波的半波长干涉（$f_{\mathrm{notch}} = c/(2\Delta L)$，如 $\Delta L = 4\ \mathrm{cm}$ 对应 `4.29 kHz`），在 `2–7.5 kHz` 刻出随水平方位角 $\phi$ 唯一漂移的“声学条形码”凹口，无需改动 Whisper + LLM 单通道输入即可实现定位：

$$Y_{\mathrm{SING}}(f) = H_{\mathrm{SING}}(f, \phi)\,S(f) + N(f) \tag{18-19}$$

其中 $Y_{\mathrm{SING}}(f)$ 为单麦拾取复频谱，$H_{\mathrm{SING}}(f, \phi)$ 为随方位角漂移的微腔传递函数，$S(f), N(f)$ 分别为宽带声源与环境底噪频谱。`E18-10`（8 扇区 `200` 次仿真，随机基线 `12.5%`）检验了宽带优势与窄带失效边界：

| 测试声学条件（单麦 8 扇区 $360^\circ$） | 命中次数 / 总次 | 扇区准确率 | 平均角误差 MAE | 物理诊断 |
|---|---:|---:|---:|---|
| **`16 kHz` 宽带语音（`0.1～7.8 kHz`）** | `196 / 200` | **`98.0%`** | **`1.57°`** | 宽带完整照亮 3 条高频凹口，单麦打破前后歧义 |
| **电话窄带代理（`<= 3.4 kHz`）** | `117 / 200` | `58.5%` | `39.6°` | 高频截断抹去 2 条凹口，分辨力骤降 |
| **`1 kHz` 纯音窄带声源** | `24 / 200` | **`12.0%`** | **`86.4°`** | 凹口频段零能量，退化至随机盲猜 |

![图131 FOA 一阶全景声 SO(3) 球谐旋转等变与 SING 单麦物理微结构频谱凹口传感对比](../figures/fig131_concept_foa_so3_sing_sensing.png)

**图 131** 左右对照了两条硬件形态路线：左栏 4 通道 FOA 适合会议室、VR 与机器人，右栏 SING 单麦微腔仅需 1 路 ADC 却必须守住 `16 kHz` 宽带（防止蓝牙 HFP `8 kHz` 窄带抹平高频凹口）。

把本节三种空间传感形态放进同一张接口对照表，便于系统架构师按设备形态快速落地：

| 空间采集形态 | 硬件通道与采样率 | 送入空间大模型的标准保相特征 | 核心盲区与备选对策 |
|---|---|---|---|
| **双耳立体声 / 耳机** | `2` 通道、`16～48 kHz` | 左右对数梅尔谱 + 跨耳相位差 IPD 正余弦 | 前后混淆锥（`+45°` 与 `+135°` 同 ITD）；靠头动 IMU 或视觉 ASD 消歧 |
| **一阶全景声 FOA（AmbiX）** | `4` 通道、`16～48 kHz` | $W_{\mathrm{FOA}}$ 梅尔谱 + 归一化三维有功声强矢量 | 多强源完全时频重叠时合成声强偏折；靠时频掩码分离或高阶阵补强 |
| **SING 单麦微腔壳体** | `1` 通道、必须 `>= 16 kHz` | 标准单通道对数梅尔谱（自带 `2–7.5 kHz` 凹口） | 窄带纯音或 `8 kHz` 蓝牙截断致方位失明；受限频段回退多麦相位阵 |

---

<a name="sec-18-4"></a>

## 18.4 [★★ 进阶选读] 头动旋转接口、助听器 `≤ 5 ms` 延迟墙与双耳掩码

本节保留可穿戴场景对接大模型必须守住的三条物理边界，省略与姊妹书重叠的矩阵与欧拉公式冗长推导。

<a name="sec-18-4-1"></a>

### 18.4.1 FOA 球谐 $\mathrm{SO}(3)$ 旋转等变接口概览

佩戴智能眼镜向左转头时，机载坐标下的声源会同步跑偏，破坏多轮对话的身份绑定。一阶 FOA 天然构成三维旋转群 $\mathrm{SO}(3)$ 的线性表示：按 IMU 姿态角构造 $4 \times 4$ 块对角实正交矩阵 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$ 左乘 4 通道信号，即可零失真把声场旋回世界坐标系（完整 Wigner-D 旋转矩阵推导、FuMa 到 AmbiX 换算矩阵及高阶 $n \ge 2$ 全景声 HOA 理论统一归口于[附录 C §23.4.3](23_appendix-advanced-math.md#sec-23-4-3)并衔接姊妹书第 14 章，数值验证见 `E18-11`）。工程上只需记住两条守恒律：有功声强矢量随声场做严格同步旋转（**等变**），而全向压力 $W_{\mathrm{FOA}}$、总声能密度 $E$ 与扩散度 $\psi$ 在任意三维转头下纹丝不动（**不变**）。失效边界在于四面体胶囊高频混叠（约 `> 4～5 kHz`）以及 IMU 与音频帧时间戳失步（超 `30～50 ms` 会致甩头方向拖影）。

<a name="sec-18-4-2"></a>

### 18.4.2 开放式助听器的 `≤ 5 ms` 声学延迟墙与旁路架构

在开放式助听器或通透模式耳机中，环境直达漏声（增益 $g_d$）与经过麦克风、降噪算法晚到 $\tau_p$ 秒的处理声（增益 $g_p$）在耳道相干叠加，会在相差奇数个半周期的频点反相抵消，形成**前馈梳状滤波**（全套复传递函数展开见姊妹书第 15 章）。核心工程结论高度简洁——相邻凹口间距严格反比于相对延迟 $\tau_p$，峰谷染色深度仅取决于两路增益比：

$$f_{\mathrm{notch}, m} = \frac{2m + 1}{2\tau_p}, \quad m = 0, 1, 2, \dots, \qquad \Delta f_{\mathrm{comb}} = \frac{1}{\tau_p}, \qquad D_{\mathrm{p2v}} = 20\log_{10}\frac{g_d + g_p}{\lvert g_d - g_p \rvert}\ \mathrm{dB}. \tag{18-27}$$

其中 $f_{\mathrm{notch}, m}$ 为第 $m$ 道反相凹口频率，$\Delta f_{\mathrm{comb}}$ 为相邻凹口间距，$D_{\mathrm{p2v}}$ 为理想峰谷染色深度（仅由直达漏声增益 $g_d$ 与处理通路增益 $g_p$ 比值决定）。取 $g_d = 1.0, g_p = 0.85$ 时峰谷深恒为 **`21.8 dB`**，而延迟 $\tau_p$ 决定语音频带 `[300, 4000] Hz` 内的凹口疏密（`E18-12`）。

拿 $\tau_p = 2\ \mathrm{ms} = 0.002\ \mathrm{s}$ 代入式 `(18-27)` 口算前两道反相抵消坑：$m=0$ 对应 $f_{\mathrm{notch},0} = 1/(2\times 0.002) = \mathbf{250\ \mathrm{Hz}}$，$m=1$ 对应 $f_{\mathrm{notch},1} = 3/(2\times 0.002) = \mathbf{750\ \mathrm{Hz}}$，凹口间距为 `500 Hz`，语音频带内共 `7` 道；若把延迟拉长到 `12 ms`，首坑跌至 `41.7 Hz`、间距缩窄至 `83.3 Hz`，语音频带被切出 `44` 道密坑，与下方 [`ch15_08_hearing_aid_comb_12ms_vs_2ms.wav`](../codes/chapters/ch15/audio/ch15_08_hearing_aid_comb_12ms_vs_2ms.wav) 中前半“铁罐染色”与后半“清亮通透”的听感落差直接对应：

| 相对延迟 $\tau_p$ | 典型系统形态 | 凹口间距（Hz） | `[300, 4000] Hz` 凹口数 | `≤ 5 ms` 预算核验 |
|---:|---|---:|---:|---|
| **`1.0 ms`** | 短延迟硬件 DSP | `1,000.0` | **`4`** | 满足，余 `4 ms` |
| **`2.0 ms`** | 非对称 STFT 低延迟前端 | `500.0` | **`7`** | 满足，余 `3 ms` |
| `5.0 ms` | 直通预算红线 | `200.0` | `19` | 恰好用完 |
| **`12.0 ms`** | 常规短帧 STFT 降噪 | `83.3` | **`44`** | 超出 `7 ms`（明显铁罐染色） |
| **`80.0 ms`** | 等待一帧 Mimi 编解码 | `12.5` | **`296`** | 远超预算，不宜置入直通路径 |

因此 `20～80 ms` 帧移的神经编解码与大模型不适合直接串联进开放式耳道直通链路：直通路径须采用短合成窗非对称 STFT（`arXiv:2409.10358`，分析看长历史保频分、合成切 `1–2 ms` 短尾窗），把较慢的场景理解与说话人选择置于**旁路异步更新**控制参数。

![图71 开放式助听器的梳状滤波与示例预算。比较 1、2、5、12 ms 的凹口密度及不同路径的时延](../figures/fig71_ch14_hearing_aid_comb_wall.png)

**图 71** 与试听 [ch15_08_hearing_aid_comb_12ms_vs_2ms.wav](../codes/chapters/ch15/audio/ch15_08_hearing_aid_comb_12ms_vs_2ms.wav)（真实女声母源，统一增益 `0.8339`，请戴耳机调低音量）直观看听这一差距：前半 `12 ms` 延迟（`44` 道凹口）呈现明显空洞铁罐染色，后半切至 `2 ms`（`7` 道凹口）音色立刻通透；亦可直接运行 `.venv/bin/python scripts/omni_lab.py toy 11` 亲耳对比（闭塞式耳塞直达漏声 $g_d \ll g_p$ 时梳状染色消失）。

<a name="sec-18-4-3"></a>

### 18.4.3 Semantic Hearing 与共享双耳实数掩码

**Semantic Hearing**（`arXiv:2311.00320`）用自然语言实时选择保留声源（如只留警笛与同伴说话声），同时须保住双耳声像不飘移。只要把双耳特征融合后预测**同一份非负实数掩码** $M_{\mathrm{shared}}[k,\ell] \in [0, 1]$ 并同步乘以左右耳复频谱 $S_L, S_R$，在非零有效时频点上掩码精确约去，目标双耳声级差与相位差偏移恒为零（`E18-13`）：

$$\frac{M_{\mathrm{shared}}[k, \ell]\,S_L[k, \ell]}{M_{\mathrm{shared}}[k, \ell]\,S_R[k, \ell]} = \frac{S_L[k, \ell]}{S_R[k, \ell]} = \mathrm{ITF}_{\mathrm{tgt}}[k, \ell] \implies \Delta\mathrm{ILD}[k,\ell] \equiv 0, \quad \Delta\mathrm{IPD}[k,\ell] \equiv 0. \tag{18-29}$$

其中 $M_{\mathrm{shared}}[k,\ell] \in [0, 1]$ 为左右耳共用的实数掩码，$\mathrm{ITF}_{\mathrm{tgt}}$ 为目标声源左右耳传递函数比，$\Delta\mathrm{ILD}, \Delta\mathrm{IPD}$ 分别为增强前后的双耳声级差与相位差偏移。设某频点目标幅值为 $(\lvert S_L \rvert, \lvert S_R \rvert) = (1.0, 0.5)$（真实 ILD 为 `+6.02 dB`）：共享掩码 `(0.6, 0.6)` 输出 `(0.60, 0.30)`、保持 `+6.02 dB` 零畸变；而独立分耳掩码 `(0.9, 0.3)` 会把输出拉偏至 `+15.56 dB`（引入 **`+9.54 dB`** 声像畸变）。在 `E18-13`（`-3.58 dB` 输入 SINR）实测中，共享掩码将 SINR 提至 `+4.74 dB` 且几乎零 ILD 畸变；而左右独立分耳掩码虽换来 `+6.08 dB` SINR，却造成 **`5.24 dB`** 时频 ILD 畸变。在强干扰完全时频重叠场景，可将共享掩码与双耳多通道维纳滤波（MWF-ITF，见姊妹书第 18 章）级联。

---

<a name="sec-18-5"></a>

## 18.5 系统选型验收矩阵与独立习题册

<a name="sec-18-5-1"></a>

### 18.5.1 五大真实声学场景的硬约束选型与失效红线总表

| 部署场景与硬件约束 | 场景预算 | 推荐栈（`E18-14`）与架构要点 | 关键防错与失效红线 |
|---|---|---|---|
| **1. 开放式助听器 / 通透耳机**<br>双耳 2～4 麦，通气耳道 | `2.0 ms`（严于 `≤5 ms`） | 非对称 STFT 因果网络 + 共享双耳掩码（算法 `1.3 ms`） | 直通路径避免等待 `20～80 ms` 编解码整帧；场景理解放旁路 |
| **2. 远场智能音箱 / 会议室**<br>4～8 麦同步阵或 4 通道 FOA | `20～40 ms` 前端 | 相干 PCM 域 AEC $\to$ WPE $\to$ MVDR / FOA 接入空间大模型 | 坚持先阵列后编码（`60°` 抖动跌 `14.7 dB` SINR）；保留 4 通道保相，避免混缩单声道 |
| **3. 超轻单麦眼镜 / 胸针**<br>仅 1 支麦 + 物理微腔 | `30～50 ms` 前端 | SING `16 kHz` 非对称壳体 + Whisper + LoRA LLM | 保住 `2–7.5 kHz` 宽带（避开 HFP `8 kHz`）；纯音窄带回退多麦阵 |
| **4. 手机免提全双工 Agent**<br>1～2 支麦 + 外放扬声器 | `<= 32 ms` 前端 | 线性 AEC + 连续特征增强（LLaSE-G1 / MeanFlowSE）+ OA 回混 / Ch04 TSE-PSE | 裸串激进谱减致 OPD 推高 WER；强竞争人声与 `<-5 dB` 改用 TSE/PSE 与保真门控 |
| **5. 百万小时离线语料清洗**<br>多卡 GPU/TPU 集群 | 吞吐优先 | Miipher-2（冻结 USM + 并行适配器 + WaveFit，`RTF = 0.0078`） | 避开高 RTF 自回归模型；抽检 WER 与 `SIM-o` 防音素篡改 |

### 配套动手微玩具与独立习题册（E18-01 ～ E18-14，共 14 题）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **14 道零 GPU 分阶练习（E18-01 ～ E18-14）**收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy11`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 11`，亲耳对比“过度降噪空洞与 2ms 梳状滤波”（支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **打开本章完整习题与分步解析**：[第 18 章 · 扩展专题 Ⅱ：空间音频、麦克风阵列前端衔接与生成式语音增强 · 配套习题册（14 题）](../exercises/ex18_spatial-array-enhancement-bridge.md)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E18-01` 或 `check ch18`

## 延伸阅读与核心文献

1. **姊妹书与 SE–ASR 衔接**：姊妹书《麦克风阵列信号处理》第 4～9、14、15、18 章；Iwamoto et al. (2022), *OPD* (`arXiv:2201.06685`); Ochiai et al. (2024), *AB-SDR* (`arXiv:2404.14860`); Wu & Braun (2024), *Ultra-Low Latency SE* (`arXiv:2409.10358`).
2. **生成式语音增强、单步流匹配与 URGENT**：SELM (`arXiv:2312.09747`); LLaSE-G1 (`arXiv:2503.00493`); Miipher-2 (`arXiv:2505.04457`); MeanFlowSE (`arXiv:2509.23299`); URGENT Challenges (`arXiv:2506.01611`, `2601.13531`).
3. **空间声学、双耳与空间音频大模型**：Semantic Hearing (`arXiv:2311.00320`); Spatial-AST (`arXiv:2402.01591`); ELSA (`arXiv:2409.11369`); SING (`arXiv:2504.08907`); DCASE 2025 Stereo SELD (`arXiv:2507.12042`); MiDashengLM-Spatial (`arXiv:2610.11156`); 完整 SE 与空间大模型年份谱系、基准与许可清册见[生态与合规总库](../site/ecosystem.html#tab-repos)与 [HB-06 §3.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3).
