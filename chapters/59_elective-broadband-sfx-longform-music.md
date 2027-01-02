# 第 59 章 · 选修专论 8B（一）：宽带立体声连续音效（T2A/SFX）与分钟级长曲音乐生成（T2M）

🌐 **简体中文** ｜ [English](../chapters_en/59_elective-broadband-sfx-longform-music.md)

> **Vol.6 选修扩展卷定位**：本章属于 **Vol.6（卷六 · 选修扩展）** 第二篇选修章，不阻塞卷一至卷五的语音大模型与全双工主干顺读。通用最优传输条件流匹配（OT-CFM）的连续性方程、双峰闭式速度场与 Euler/Heun 求解器已归口[第 35 章 §35.2](56_elective-ar-hybrid-codec-tts.md#sec-56-2)（配套核 [`g39_otcfm_bimodal_euler_heun.py`](../codes/kernels/g39_otcfm_bimodal_euler_heun.py)），本章仅作 3 句衔接，聚焦宽带音频与音视频的**四大独有机制**：
> 1. **宽带音效 DiT 数学（§59.1）**：`AdaLN-Zero` 缩放项 `1 + γ` 防零梯度死锁、`v`-预测高噪声无奇点推导、掩码 ODE 局部重绘与训练期 `REPA` 语义向导；
> 2. **长曲结构与母带工艺（§59.2）**：4 分钟长曲帧率与 Token 预算表、节拍漂移方差分解 $b^2\mu_{\mathrm{bias}}^2 + b\sigma_{\mathrm{jit}}^2$，以及 `-14 LUFS` / `-1 dBTP` / `<120 Hz` 低频归中三道母带工序；
> 3. **音画同步与 V2A Foley（§59.3）**：物理因果延迟造就的非对称 ITU-R 容忍窗、`Scaled-RoPE` 双表锁相推导与 MMAudio / AudioX / ThinkSound 对比；
> 4. **原生 JAVG 与 `Meta SAM Audio 464d` 完整解剖（§59.4）**：双塔 `54×` 体量失衡加权、`464d` 通道拼接、`2.5 s` 逐层张量走查、16 步 Midpoint ODE、4 数字证毕 SI-SDR 相移陷阱、混音守恒平分与 `Best-of-8` 拐点。
>
> - **双人群分流（`Skip-to-Delta`）**：熟悉流匹配与扩散基础的音频/视频算法工程师可速览 §59.1.1 导语，直奔 `AdaLN-Zero` / `v`-预测与 `REPA`、长曲节拍漂移方差分解、`Scaled-RoPE` 音画锁相与 `Meta SAM Audio 464d` 守恒投影；初学者建议按 §59.1 → §59.4 顺读并同步实跑 `omni_lab.py run E08-YY --trace`。
> - **代码与生态入口**：本章全部零 GPU 纯 NumPy 验证脚本位于 [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py)（直跑 `.venv/bin/python scripts/omni_lab.py run E08-YY --trace`）；全量商用价格与四层许可清册归档于[全景生态看板](../site/ecosystem.html#tab-sota)、[HB-02 §4.5](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-4-5) 与 [HB-06 §2.1](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-1)。

推开录音棚大门，除了人类对话语音，声音世界还有四类截然不同的工程考题：凭一句“暴雨夜玻璃杯摔在瓷砖上”合成覆满 `20 Hz～20 kHz` 的宽带音效；把歌词与风格提示变成 4 分钟主副歌分明、人声与鼓组咬死的完整立体声歌曲；盯着无声画面配出毫秒级贴合的拟音，甚至单步联合生成口型锁死的原声视频；或者像图像抠图一样，凭文本、视觉掩码或时间戳把混音里的单一乐器干净剥离出来。

这四类任务底层已收敛到同一工程主干：以全频带连续音频自编码器（VAE）压缩波形，用 `AdaLN-Zero` 一维扩散变换器（1D DiT）配条件流匹配完成去噪与跨模态对齐，再用守恒投影与感知裁判兜住客观指标盲区。

![图 36-1（36-SVG-1）：宽带音效 AdaLN-Zero 与 v-预测/REPA、四分钟长曲节拍漂移、Scaled-RoPE 音画锁相与 Meta SAM Audio 464d 双轨分离全景图](../figures/svg/svg_v3_v6_03_music_v2a_sam_audio_464d.svg)

*图 36-1（36-SVG-1）将全章四条脉络收束为一图：AdaLN-Zero 与 `v`-预测/REPA 负责宽带音效训练推理稳健性，低帧率规划与母带三工序锁住 4 分钟长曲结构，`Scaled-RoPE` 对齐异构音画时钟，而 `Meta SAM Audio 464d` 通过双轨流匹配与守恒投影完成开放指令分离。*

> **最小操作指标盒（完整四条评测红线与八要素口径见[第 31 章](49_eval-first-principles-metrics-derivations.md)）**
>
> | 指标 | 方向 | 最小操作含义 | 工程实操提醒 |
> |---|---|---|---|
> | **FAD** | $\downarrow$ | 真实与生成音频特征高斯云的中心与协方差距离 | `16 kHz` VGGish 对高频迟钝；`44.1/48 kHz` 音乐须换 CLAP 或全频带编码器并做 $\mathrm{FAD}_\infty$ 减偏 |
> | **KLD** | $\downarrow$ | 真实与生成音频在事件分类器预测分布上的 KL 散度 | 只查事件类别配对，看不出立体声像与高频毛刺 |
> | **CLAPScore** | $\uparrow$ | 生成音频与文本提示在 CLAP 球面空间的余弦相似度 | 存在词袋偏置与事件顺序盲区，不能替代真人盲听 |
> | **DeSync** | $\downarrow$ | Synchformer 或起音互相关估计的音画时间偏移（`ms`） | 保留正负号按 ITU-R BT.1359 判窗：声滞后为负（至 `-125 ms`），声超前为正（至 `+45 ms`） |
> | **SI-SDR** | $\uparrow$ | 剥离任意非零音量倍率后的目标源信噪失真比（`dB`） | 须同报净增 **SI-SDRi** 与残余串音；生成式微小相移会让原式瞬间归零 |

### 本章核心符号速查

| 符号 | 含义与工程角色 | 维度 / 单位 |
|---|---|---|
| $\tau,\ \mathbf{z}_0,\ \mathbf{z}_1$ | 连续流时间、标准高斯噪声与干净潜态 | $\tau\in[0,1]$；$\mathbb{R}^{T\times D}$ |
| $\boldsymbol{\gamma},\ \boldsymbol{\beta},\ \boldsymbol{\alpha}$ | `AdaLN-Zero` 尺度增量、偏置与残差出口水阀 | $\mathbb{R}^{D}$，零初始化 |
| $\alpha_\tau,\ \sigma_\tau,\ \mathbf{v}_\tau$ | 单位圆余弦调度系数与正交切向 `v`-预测目标 | $\alpha_\tau^2+\sigma_\tau^2=1$ |
| $w_{\mathrm{cfg}},\ w_1,\ w_2$ | 单条件与 Dual-CFG 双条件引导权重 | 非负标量，$w_1+w_2\le 9$ |
| $D,\ f_r,\ Q_{\mathrm{eff}},\ \mu_{\mathrm{bias}},\ \sigma_{\mathrm{jit}}$ | 曲长、潜帧率、有效码本数、拍速偏置与随机抖动 | `s`、`Hz`、整数、`ms`、`ms` |
| $\Delta_{\mathrm{AV}},\ r_v,\ r_a,\ \theta_j$ | 音画偏移（$t_{\mathrm{video}}-t_{\mathrm{audio}}$）、视/音频潜帧率与 RoPE 角频率 | `ms`、`FPS`、`Hz`、`rad` |
| $\mathbf{z}_{\mathrm{tgt}},\ \mathbf{z}_{\mathrm{res}},\ \mathbf{e}_{\mathrm{cons}}$ | SAM Audio 双轨潜态与混音守恒残差 | 双轨 `128d×2` 拼 `256d` |

---

<a name="sec-59-1"></a>

## 59.1 宽带音效生成数学：AdaLN-Zero、v-预测无奇点与 REPA

语音合成的大部分能量集中在 `80 Hz～8 kHz` 的人类声道共振带内，发声体也始终是同一套声带与口腔。一跨进通用音效（SFX）与拟音（Foley）棚，频谱立刻撑满 `20 Hz～20 kHz` 整条可听带宽——既有持续不足几毫秒的玻璃炸裂瞬态冲击，也有连绵宽带雨声织体，还有大厅里拖曳数秒的漫长尾混响。

早期音效扩散模型（如 AudioLDM 与 AudioLDM 2）把梅尔频谱当作一张二维灰度图塞进 2D 卷积 U-Net 去噪。这种借用视觉架构的做法暗藏物理硬伤：图像里的猫向左平移十个像素依然是猫，但卷积核沿频率轴共享权重并默认平移等变，却违背声学基本规律——人耳对不同频带的谐波间距与临界频带宽度极度不均匀，把 `200 Hz` 的木头敲击共振抬高到 `4,000 Hz`，听感就会瞬间变成尖锐的金属刮擦。

换成**全频带连续音频 VAE + 一维扩散变换器（1D DiT）+ 条件流匹配**后，这道瓶颈迎刃而解：编码器先把每帧 `40～46 ms` 的完整频带压缩成单个连续潜向量，在通道维上打破僵硬的频率平移假设；1D DiT 再沿时间轴用全局自注意力自由关联任意跨度的撞击与混响，只需 `10～25` 步积分就能吐出高保真宽带立体声波形。

<a name="sec-59-1-1"></a>

### 59.1.1 AdaLN-Zero：为什么缩放旋钮必须写成 `1 + γ`

把深层音频 DiT 想成一排串联的录音调音台。若第 0 步随机放大叠加噪声，深层梯度会在几个 batch 内发散。**`AdaLN-Zero`** 在每层自注意力与前馈子层上挂接三排条件旋钮——尺度增量 $\boldsymbol{\gamma}$、基线偏置 $\boldsymbol{\beta}$ 与残差出口水阀 $\boldsymbol{\alpha}$，起步时零初始化把水阀拧死，让深层网络在第 0 步严格退化为恒等映射。

给定音频潜序列 $\mathbf{X} \in \mathbb{R}^{T \times D}$ 与条件汇总向量 $\mathbf{c}_{\mathrm{emb}} \in \mathbb{R}^{D_c}$（融合流时间 $\tau$、时长与全局条件），单个 DiT 块先经零初始化线性层回归六组 $D$ 维旋钮：

$$\bigl[\boldsymbol{\gamma}_1,\; \boldsymbol{\beta}_1,\; \boldsymbol{\alpha}_1,\; \boldsymbol{\gamma}_2,\; \boldsymbol{\beta}_2,\; \boldsymbol{\alpha}_2\bigr] = \mathbf{W}_{\mathrm{mod}}\,\mathrm{SiLU}(\mathbf{c}_{\mathrm{emb}}) + \mathbf{b}_{\mathrm{mod}} \in \mathbb{R}^{6D} \tag{59-1}$$

式中 $\mathbf{W}_{\mathrm{mod}}, \mathbf{b}_{\mathrm{mod}}$ 为全零初始化调制参数，$\mathbf{c}_{\mathrm{emb}}$ 为条件汇总向量，输出六组旋钮 $\boldsymbol{\gamma}_{1,2}, \boldsymbol{\beta}_{1,2}, \boldsymbol{\alpha}_{1,2} \in \mathbb{R}^D$。随后在无仿射层归一化 $\mathrm{LN}(\cdot)$ 后沿时间轴广播执行尺度平移与残差门控更新：

$$\begin{aligned}
\mathbf{H}_1 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_1\bigr) \odot \mathrm{LN}(\mathbf{X}) + \boldsymbol{\beta}_1, \qquad
\mathbf{Y} = \mathbf{X} + \boldsymbol{\alpha}_1 \odot \mathrm{Attn}(\mathbf{H}_1), \\
\mathbf{H}_2 &= \bigl(\mathbf{1} + \boldsymbol{\gamma}_2\bigr) \odot \mathrm{LN}(\mathbf{Y}) + \boldsymbol{\beta}_2, \qquad
\mathbf{Z} = \mathbf{Y} + \boldsymbol{\alpha}_2 \odot \mathrm{FFN}(\mathbf{H}_2)
\end{aligned} \tag{59-2}$$

式中 $\mathbf{X}, \mathbf{Y}, \mathbf{Z} \in \mathbb{R}^{T\times D}$ 为块输入、自注意力输出与前馈输出，$\odot$ 为逐元素乘积，$\mathbf{1} \in \mathbb{R}^D$ 为全一向量。

新手最容易顺手把 $(\mathbf{1} + \boldsymbol{\gamma}_1)$ 错写成裸的 $\boldsymbol{\gamma}_1$。写出第 0 步零初始化（$\boldsymbol{\gamma}_1 = \mathbf{0}, \boldsymbol{\alpha}_1 = \mathbf{0}$）的反向梯度，死锁原因一目了然：

$$\begin{aligned}
\mathbf{H}_1^{\mathrm{bad}} = \boldsymbol{\gamma}_1 \odot \mathrm{LN}(\mathbf{X})\Big|_{\mathbf{0}}
&\implies \mathbf{H}_1^{\mathrm{bad}} = \mathbf{0},\quad
\frac{\partial \mathcal{L}}{\partial \boldsymbol{\alpha}_1} = \frac{\partial \mathcal{L}}{\partial \mathbf{Y}} \odot \mathrm{Attn}(\mathbf{0}) = \mathbf{0},\quad
\frac{\partial \mathcal{L}}{\partial \boldsymbol{\gamma}_1} = \mathbf{0}, \\
\mathbf{H}_1 = (\mathbf{1}+\boldsymbol{\gamma}_1) \odot \mathrm{LN}(\mathbf{X})\Big|_{\mathbf{0}}
&\implies \mathbf{H}_1 = \mathrm{LN}(\mathbf{X}) \neq \mathbf{0},\quad
\frac{\partial \mathcal{L}}{\partial \boldsymbol{\alpha}_1} = \frac{\partial \mathcal{L}}{\partial \mathbf{Y}} \odot \mathrm{Attn}\bigl(\mathrm{LN}(\mathbf{X})\bigr) \neq \mathbf{0}
\end{aligned} \tag{59-3}$$

式中 $\partial\mathcal{L}/\partial\mathbf{Y}$ 为上游回传至出口的梯度，$\mathrm{Attn}(\cdot)$ 为无偏置注意力算子。裸写 $\boldsymbol{\gamma}_1$ 时，注意力输入恒为零，水阀梯度 $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1$ 乘上零输出归零，而 $\boldsymbol{\gamma}_1$ 梯度又乘上零水阀 $\boldsymbol{\alpha}_1$ 同样归零，两路参数互相锁死。加上 $\mathbf{1}$ 后，第 0 步特征正常穿过注意力层，先给 $\boldsymbol{\alpha}_1$ 贡献非零梯度拧开水阀，下一步立即唤醒 $\boldsymbol{\gamma}_1$。

取单帧 $\mathbf{x}=[1, 3]^\top$、$\boldsymbol{\gamma}_1=[0.5, -0.5]^\top$、$\boldsymbol{\beta}_1=[2, -1]^\top$ 心算：无仿射 $\mathrm{LN}$ 得 `[-1, 1]`，乘 `1 + γ = [1.5, 0.5]` 得 `[-1.5, 0.5]`，加 $\boldsymbol{\beta}_1$ 落到 **`[0.5, -0.5]`**。实跑仓内 `E08-01` 确认：零初始化恒等误差 `0.0`，雅可比偏离单位阵仅 `1.40e-10`，激活条件后输出变化范数 `1.7913`。

![图 36-2（原图 113）：音频流匹配 DiT 严格左到右数据流：AdaLN-Zero 显式调制连线与块外 Dual-CFG 和 REPA](../figures/fig113_concept_adaln_zero_dit.png)

*图 36-2（原图 113）清晰隔离“块内”与“块外”职责：左列汇总流时间、时长与条件至调制总线；中框保持纯净 `AdaLN-Zero` 块不破坏第 0 步恒等映射；右列将推理期块外 Dual-CFG 与训练期早中层 REPA 分流，上线前直接剪除 REPA 投影头，零推理开销。*

<a name="sec-59-1-2"></a>

### 59.1.2 `v`-预测无奇点参数化、OT-CFM 直线衔接与 Dual-CFG 红线

全书统一流时间 $\tau \in [0, 1]$：$\tau=0$ 为高斯噪声 $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，$\tau=1$ 为干净潜态 $\mathbf{z}_1 = \mathcal{E}(\mathbf{x})$。早期噪声预测（$\epsilon$-预测）按 $\hat{\mathbf{z}}_1 = (\mathbf{z}_\tau - \sigma_\tau\hat{\boldsymbol{\epsilon}})/\alpha_\tau$ 反推干净信号，误差被放大 $\sigma_\tau/\alpha_\tau$ 倍；在接近纯噪声的起点（如 $\tau = 0.05$，SNR `-22.08 dB`，$\alpha_\tau \approx 0.0785,\ \sigma_\tau \approx 0.9969$），除以 $\alpha_\tau$ 会将微小预测误差放大 **`12.71×`**，逼近 $\tau \to 0^+$ 时触发数值奇点发散。

**`v`-预测**采用单位圆余弦调度 $\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$、$\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$（满足 $\alpha_\tau^2 + \sigma_\tau^2 = 1$），将预测目标换为正交切向速度，让反演彻底摆脱除法：

$$\begin{aligned}
\mathbf{z}_\tau &= \alpha_\tau \mathbf{z}_1 + \sigma_\tau \mathbf{z}_0, \qquad
\mathbf{v}_\tau = \alpha_\tau \mathbf{z}_0 - \sigma_\tau \mathbf{z}_1, \\
\mathbf{z}_1 &= \alpha_\tau \mathbf{z}_\tau - \sigma_\tau \mathbf{v}_\tau, \qquad
\mathbf{z}_0 = \sigma_\tau \mathbf{z}_\tau + \alpha_\tau \mathbf{v}_\tau
\end{aligned} \tag{59-4}$$

式中 $\mathbf{z}_\tau$ 为带噪潜态，$\mathbf{v}_\tau$ 为单位圆正交切向速度，$\alpha_\tau = \sin(\tfrac{\pi}{2}\tau)$ 与 $\sigma_\tau = \cos(\tfrac{\pi}{2}\tau)$ 为调度系数。

将前向定义代入反演项直接展开，可得 $\alpha_\tau\mathbf{z}_\tau - \sigma_\tau\mathbf{v}_\tau = (\alpha_\tau^2+\sigma_\tau^2)\mathbf{z}_1 + (\alpha_\tau\sigma_\tau - \sigma_\tau\alpha_\tau)\mathbf{z}_0 \equiv \mathbf{z}_1$。整个还原链路只有乘法和加减，分母彻底消失——即便在 $\tau \to 0^+$ 极高噪声起点，网络对 $\mathbf{v}_\tau$ 的预测误差在还原 $\mathbf{z}_1$ 时也只乘以有界系数 $\sigma_\tau \le 1$，永远平滑可控。

用最熟悉的勾股数 $(\alpha_\tau, \sigma_\tau) = (0.6, 0.8)$ 配干净信号 $z_1 = 10$、纯噪声 $z_0 = 5$ 做 5 秒心算：前向带噪态 $z_\tau = 0.6 \times 10 + 0.8 \times 5 = \mathbf{10}$，正交速度 $v_\tau = 0.6 \times 5 - 0.8 \times 10 = \mathbf{-5}$；代入反演得 $0.6\times 10 - 0.8\times(-5) = 6 + 4 = \mathbf{10} = z_1$。下表结合仓内 `E08-02` 实跑数据，直观对照四个流时间点上两种参数化的误差放大倍数：

| 流时间 $\tau$ | 瞬时信噪比（`dB`） | $\alpha_\tau / \sigma_\tau$ | $\epsilon$-预测误差放大（$\sigma_\tau/\alpha_\tau$） | `v`-预测误差放大（$\sigma_\tau$） |
|---:|---:|---|---:|---:|
| `0.01` | `-36.08` | `0.0157 / 0.9999` | **`63.66×`（奇点逼近）** | **`0.9999×`** |
| `0.05` | `-22.08` | `0.0785 / 0.9969` | **`12.71×`（实跑 `E08-02`）** | **`0.9969×`** |
| `0.50` | `0.00` | `0.7071 / 0.7071` | `1.00×` | `0.7071×` |
| `0.95` | `+22.08` | `0.9969 / 0.0785` | `0.08×` | `0.0785×` |

在 $\tau = 0.05$ 处，`v`-预测对高噪声区预测误差的稳健性较 $\epsilon$-预测高出 **`12.75×`**，同时精确反演最大数值误差达到机器精度级（$< 10^{-12}$）。

虽然 `v`-预测消除了高噪声奇点，单位圆轨迹仍具非零弯曲加速度；将其与卷六第 35 章详述的 **OT-CFM 直线流**并置比较：

$$\ddot{\mathbf{z}}_\tau = -\left(\frac{\pi}{2}\right)^2 \mathbf{z}_\tau \neq \mathbf{0}, \qquad
\mathbf{z}_\tau^{\mathrm{OT}} = (1-\tau)\mathbf{z}_0 + \tau \mathbf{z}_1, \qquad
\ddot{\mathbf{z}}_\tau^{\mathrm{OT}} \equiv \mathbf{0} \tag{59-5}$$

式中 $\ddot{\mathbf{z}}_\tau$ 为单位圆路径二阶加速度，$\mathbf{z}_\tau^{\mathrm{OT}}$ 为直线插值路径。通用 OT-CFM 的边际速度与 Heun 求解器归口第 35 章（核 [`g39_otcfm_bimodal_euler_heun.py`](../codes/kernels/g39_otcfm_bimodal_euler_heun.py)）；实跑 `E08-03` 量化了宽带音效上的曲率税——弯曲圆弧走 4 步 Euler 终点误差高达 **`0.2895`**（需 16 步中点法压至 `0.0014`），理想直线流则单步零误差命中（真实条件网络仍需 `10～25` 步，压至 `1～4` 步须借[第 22 章](41_streaming-serving-epd-cache-specdecode.md)步数蒸馏）。因此新一代音效与音乐模型全面切向连续 VAE + OT-CFM。

当生成同时受两组异质条件 $(\mathbf{c}_1, \mathbf{c}_2)$ 驱动（如画面 $\mathbf{c}_v$ 与文本 $\mathbf{c}_t$），**Dual-CFG** 沿贝叶斯链式分解在块外给出两级净增量：

$$\tilde{\mathbf{v}}_\theta(\mathbf{z}_\tau, \tau) = \mathbf{v}_\theta(\varnothing, \varnothing) + w_1\Bigl(\mathbf{v}_\theta(\mathbf{c}_1, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\Bigr) + w_2\Bigl(\mathbf{v}_\theta(\mathbf{c}_1, \mathbf{c}_2) - \mathbf{v}_\theta(\mathbf{c}_1, \varnothing)\Bigr) \tag{59-6}$$

式中 $\mathbf{v}_\theta(\varnothing, \varnothing)$ 为无条件速度，$w_1, w_2 \ge 0$ 分别为优先与补充条件引导权重。当 $w_1 = w_2 = w_{\mathrm{cfg}}$ 时精确收缩为单标量 CFG；因分解不可交换，**时序锚定更严的模态必须排在首位 $\mathbf{c}_1$**。每步需 3 次前向（单 CFG 的 `1.5×`），且两权重同时拉高会冲出 VAE 流形半径引发高频削波——实跑 `E08-05`（$w_1 = 3$、半径 `3.5`）显示：$w_2 = 1$ 零削波，$w_2 = 6$ 过饱和（`clip_dist = 2.808`），$w_2 = 10$ 削顶飙至 `6.379`。

![图 36-3（原图 40）：Dual-CFG 双条件权重帕累托等高面与同参数三步速度矢量几何分解](../figures/fig40_ch08_dual_cfg_pareto.png)

*图 36-3（原图 40）标出了调参禁区：单标量 CFG 沿 $w_v = w_t$ 止步于 `(3.6, 3.6)`，解耦双轴后最优红星落于 `(4.4, 2.7)`，单独拉满视觉卡点而不推爆高频音色。工程落地守住 $w_1 + w_2 \le 9$（单 CFG 守住 $w_{\mathrm{cfg}} \le 7$）。*

<a name="sec-59-1-3"></a>

### 59.1.3 时长条件、掩码 ODE 局部重绘与 `REPA` 中间层语义向导

同样 10 秒片段，“独立雷声”需起收利落，“240 秒交响曲前奏”只需铺垫。Stable Audio（`arXiv:2402.04825`）显式注入 `seconds_start` 与 `seconds_total` 嵌入消歧位置（`E08-04` 前奏与尾奏嵌入余弦仅 `0.30`）。若要在 DAW 中仅重绘局部瑕疵（掩码 $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^T$，`1` 待重绘、`0` 保留干净 $\mathbf{z}_{\mathrm{known}}$），直接把清晰保留区硬贴在浓雾重绘区旁会在接缝炸出爆音；**同雾度掩码 ODE 钳制**在每步 $\tau$ 给保留区罩上相同浓度噪声，至 $\tau = 1$ 全段同步散雾无缝贴合：

$$\mathbf{z}_\tau^{\mathrm{clamp}} = \mathbf{m}_{\mathrm{bin}} \odot \mathbf{z}_\tau + (\mathbf{1} - \mathbf{m}_{\mathrm{bin}}) \odot \Bigl((1 - \tau)\mathbf{z}_0 + \tau \mathbf{z}_{\mathrm{known}}\Bigr) \tag{59-7}$$

式中 $\mathbf{m}_{\mathrm{bin}}$ 为重绘掩码，$\mathbf{z}_\tau$ 为演化潜态，$\mathbf{z}_0$ 为初始噪声，$\mathbf{z}_{\mathrm{known}}$ 为保留区潜态。

当 $\tau = 1$ 时 $(1 - \tau)$ 精确归零，保留区以机器精度回归原声 $\mathbf{z}_{\mathrm{known}}$，而待重绘区在整个去噪积分期间借全局自注意力吃进了左右上下文的和声进行、空间残响与底噪纹理（`E08-06` 验证保留区零误差复归与平滑接缝）。工程实操中若待修乐句紧贴强混响尾音，建议把掩码边界向外适度放宽 `0.25～0.50 s` 让重绘区承接自然混响衰减，避免在干湿交界处留下可听断层。

至于前文提到的 `seconds_start` 与 `seconds_total` 时长条件，其物理作用可由 `E08-04` 直接印证：同样生成一段 `10 s` 片段，当起止标记为 `(0 s, 10 s)` 时模型会完整铺排出起音与收尾，而标记为 `(0 s, 240 s)`（前奏）与 `(230 s, 240 s)`（尾奏）时两者条件嵌入余弦相似度仅 `0.30`，从根源杜绝长曲分段生成时每段都贸然淡出收尾的断片毛病。

训练期从随机权重同时学底层去噪与高层语义极为耗时。**表征对齐损失（REPA，Yu et al., `arXiv:2410.06940`）**用轻量投影 $h_\phi$ 将 DiT 早中第 $l$ 层特征 $\mathbf{h}_t^{(l)}$ 对齐到冻结音频自监督教师 $\mathbf{y}_t^*$（如 MERT 或 ATST-Frame），上线前彻底拆除：

$$\mathcal{L}_{\mathrm{REPA}} = -\frac{1}{T}\sum_{t=1}^{T} \frac{\big\langle h_\phi(\mathbf{h}_t^{(l)}),\; \mathbf{y}_t^* \big\rangle}{\big\|h_\phi(\mathbf{h}_t^{(l)})\big\|_2\,\big\|\mathbf{y}_t^*\big\|_2}, \qquad
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{CFM}} + \lambda_{\mathrm{REPA}}\,\mathcal{L}_{\mathrm{REPA}} \tag{59-8}$$

式中 $\mathcal{L}_{\mathrm{CFM}}$ 为主干流匹配损失，$\lambda_{\mathrm{REPA}} > 0$ 为对齐权重，$\mathbf{y}_t^*$ 为冻结自监督教师特征。记 $\mathbf{p}_t = h_\phi(\mathbf{h}_t^{(l)})$、单位化教师 $\hat{\mathbf{y}}_t^* = \mathbf{y}_t^*/\|\mathbf{y}_t^*\|_2$，求单帧解析梯度可见其球面切向正交性：

$$\nabla_{\mathbf{p}_t}\mathcal{L}_{\mathrm{REPA}}^{(t)} = -\frac{1}{\|\mathbf{p}_t\|_2}\left(\mathbf{I} - \frac{\mathbf{p}_t \mathbf{p}_t^\top}{\|\mathbf{p}_t\|_2^2}\right)\hat{\mathbf{y}}_t^* \implies \big\langle \nabla_{\mathbf{p}_t}\mathcal{L}_{\mathrm{REPA}}^{(t)},\; \mathbf{p}_t \big\rangle \equiv 0 \tag{59-9}$$

式中 $\mathbf{I} - \mathbf{p}_t\mathbf{p}_t^\top/\|\mathbf{p}_t\|_2^2$ 为切平面投影阵。梯度与径向严格正交，只拨动特征方向不扭曲模长分布：学生 `(0, 1)` 对教师 `(0.71, 0.71)` 的梯度 `(-0.71, 0)` 点积恰为 `0`（`E08-07` 有限差分误差 `1.14e-11`，60 步余弦由 `0.042` 升至 `0.5843`）。REPA 须挂在前中约 `1/3` 深度，不可挂在最末层，否则会糊掉高频瞬态。

![图 36-4（原图 41）：二维向量场 OT-CFM 直线流对比弯曲扩散截断漂移及 REPA 中间层表征对齐收敛加速效应](../figures/fig41_ch08_otcfm_vs_curved_dit.png)

*图 36-4（原图 41）对照了双加速杠杆：OT-CFM 省推理步数（4 步直线落靶），REPA 省训练步数（早中层语义引导提速收敛）。*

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

推荐打开上方 [Lab 3 互动实验室](../assets/readme/lab/lab03_flow_matching_ode.html) 亲手试两个反例：先看弯曲 VP 4 步 Euler 甩飞再切 OT-CFM 直线落靶，再把 CFG 拖过 `7.0` 听辨高频金属削波。

<a name="sec-59-1-4"></a>

### 59.1.4 宽带音效与全曲架构家族收敛

主流开源音效与音乐架构已从离散 RVQ 自回归、梅尔谱 2D U-Net 收敛至连续立体声 VAE + 1D DiT 流匹配与规划混合主干：

| 代表模型 | 核心表征与生成主干 | 关键亮点与工程边界 |
|---|---|---|
| **AudioLDM 2**（`arXiv:2308.05734`） | 梅尔谱 2D U-Net + AudioMAE 统一声学条件 | 奠定潜扩散音效基线；2D 频轴平移假设制约高频瞬态 |
| **Stable Audio Open / 2.5**（`arXiv:2407.14358` / `2505.08175`） | `44.1 kHz` 立体声 `21.5 Hz` VAE + 1D DiT（Small 仅 `341M`） | `v`-预测与时长条件标杆；Small 版端侧 Arm CPU `<8 s` 出声 |
| **TangoFlux**（`arXiv:2412.21037`） | 连续 VAE + OT-CFM 1D DiT + CLAP 排序偏好优化 | 少步出声且多事件对齐强；商用前须核查 VAE 与语料许可 |
| **ThinkSound / MiDashengLM-Gen**（`arXiv:2506.21448` / `2608.11804`） | MLLM 思维链声学剧本 / 理解主干直驱逐 token 流匹配 | 缓解 `>3` 个重叠事件漏检；后者以 Apache-2.0 统一理解生成 |
| **MusicGen**（`arXiv:2306.05284`） | `32 kHz` EnCodec `50 Hz × 4` 延迟模式自回归 + 色度条件 | 旋律可控性佳，但 4 分钟需 `48,000` 步且开环长曲节拍易漂移 |
| **DiffRhythm 2 / ACE-Step 1.5**（`arXiv:2510.22950` / `2602.00744`） | `5 Hz` 非自回归 DiT / `5 Hz` 规划 LM + `12.5 Hz` 分块 DiT | 面向 4 分钟完整人声+伴奏歌曲，兼顾全局曲式与 DAW 局部重绘 |

![图 36-5（原图 8-ARCH-1）：全曲音乐与音效生成四路线架构对照（MusicGen / Stable Audio Open / DiffRhythm / ACE-Step 1.5）](../figures/svg/svg_arch_ch08_music_acestep_diffrhythm_musicgen.svg)

*图 36-5（原图 8-ARCH-1）在统一 `4 分钟（240 s）` 标尺下并列四条路线，呈现 `48,000` 步离散自回归至 `1,200` 步超压缩及双层规划渲染的帧率压缩与起音精度权衡。*

顺着图 36-5 做四路线逐项拆解，可以清楚看到各自锁定的场景区间：

- **MusicGen**：以 T5 文本叠加色度旋律条件驱动 `50 Hz × 4` 延迟模式 4-RVQ 自回归，经 `32 kHz` EnCodec 解码——4 分钟需跑 **`48,000` 步**，因缺少全局节拍锚点，第 96 小节后累计漂移可达 `276 ms`，更适合短乐段旋律续写。
- **Stable Audio Open / 2.5**：以 `seconds_start / total` 时长条件门控 `21.5 Hz` 立体声 1D DiT（`5,160` 步、`9.3×` 压缩）配 `44.1 kHz` 连续 VAE，是宽带立体声音效与配乐标杆，但面对超过 `3` 个精确重叠事件须叠加显式时间剧本。
- **DiffRhythm 2**：把歌词时间戳与曲风并行送入 **`5 Hz`** 全曲非自回归潜扩散 DiT（仅 `1,200` 步、`40×` 压缩），实现极速端到端人声+伴奏直出，代价是 `5 Hz` 粗网格在快曲密集音符处易出现起音帧碰撞。
- **ACE-Step 1.5**：拆成“`5 Hz` 结构规划 LM（定 BPM、调性与主副歌大纲）+ `12.5 Hz` 分块线性 DiT（OT-CFM 渲染，实测节拍漂移 `<= 12.3 ms`）+ `48 kHz` 立体声 VAE 与 `-14 LUFS` 母带”，兼顾长曲结构、DAW 局部重绘与 MIT 商用洁净。

注意避开一处常见误传：`Meta AudioBox`（`arXiv:2312.15821`）仅开源了无参考美学裁判 **Audiobox-Aesthetics**（`arXiv:2502.05139`），并未开源其闭源生成权重；此外单段全局文本音效 DiT 面对超过 `3` 个精确重叠事件时仍易漏检或倒序，复杂剧本须叠加显式时间戳或思维链规划。

---

<a name="sec-59-2"></a>

## 59.2 长曲结构控制、节拍漂移方差分解与发行级母带工艺

把音频拉长至 4 分钟完整歌曲后，核心挑战转向跨数百秒锁住调性和声、主歌—副歌—桥段宏观呼应、歌词咬字清晰度以及人声鼓组节拍咬合。音乐理解与乐理问答分别归口卷一第 4 章与卷二第 10、15 章，本节专攻全曲长时结构与发行级母带闭环。

<a name="sec-59-2-1"></a>

### 59.2.1 四分钟帧率预算、节拍漂移方差分解与高速帧碰撞

让纯开环自回归一口气续写 4 分钟歌曲，就像让没有节拍器和总谱的乐手闭眼演奏上百小节。记第 $k$ 小节定时误差为独立同分布随机变量 $\delta_k$（均值 $\mu_{\mathrm{bias}}$、方差 $\sigma_{\mathrm{jit}}^2$），则 $b$ 小节累积偏移 $E_b = \sum_{k=1}^{b}\delta_k$ 的期望为 $b\mu_{\mathrm{bias}}$、方差为 $b\sigma_{\mathrm{jit}}^2$。套用 $\mathbb{E}[E_b^2]=(\mathbb{E}[E_b])^2+\mathrm{Var}(E_b)$，连同总步数预算一并写出：

$$L_{\mathrm{seq}} = D \cdot f_r \cdot Q_{\mathrm{eff}}, \qquad
\mathbb{E}\!\left[E_b^2\right] = b^2\,\mu_{\mathrm{bias}}^2 + b\,\sigma_{\mathrm{jit}}^2 \tag{59-10}$$

式中 $L_{\mathrm{seq}}$ 为整曲总步数，$D$ 为曲长（`s`），$f_r$ 为潜帧率（`Hz`），$Q_{\mathrm{eff}}$ 为有效码本数，$b$ 为小节数，$\mu_{\mathrm{bias}}$ 与 $\sigma_{\mathrm{jit}}$ 分别为固定拍速偏置与随机手抖标准差（`ms`）。

盯住第二式幂次差异：**固定拍速偏置按 $b^2$ 平方膨胀，随机抖动仅按 $b$ 线性增长**（退化检验：若 $\mu_{\mathrm{bias}} = 0$，则退化为纯随机游走 $\sqrt{b}\,\sigma_{\mathrm{jit}}$）。代入 `120 BPM`（一拍 `500 ms`、每小节 `2.0 s`）流行歌心算：取 $\mu_{\mathrm{bias}} = 2.5\ \mathrm{ms}$、$\sigma_{\mathrm{jit}} = 14\ \mathrm{ms}$，至第 `96` 小节时偏置累积 `96 × 2.5 = 240 ms`（平方 `57,600`），随机方差 `96 × 196 = 18,816`，理论 RMS 漂移高达 $\sqrt{76{,}416} \approx \mathbf{276.4\ \mathrm{ms}}$——超过半拍彻底脱轨！实跑 `E08-08` 精确对拍：无锚点开环实测 `262.61 ms`，8 小节周期锚点压至 `24.78 ms`，全局网格混合 LM+DiT 全程钉死在 **`12.33 ms`**（缩减超 `21×`）。

同步核算四档表征在 **`4 分钟（240 s）`** 全曲下的 Token 与帧预算（`E08-08`）：

| 声学表征层级 | 潜帧率 $f_r$ | 有效码本 $Q_{\mathrm{eff}}$ | 4 分钟总步数 $L_{\mathrm{seq}}$ | 相对压缩比 |
|---|---:|---:|---:|---:|
| **多码本离散流**（MusicGen / EnCodec） | `50 Hz` | `4` | `48,000` | `1×`（基线） |
| **立体声连续 VAE**（Stable Audio 2） | `21.5 Hz` | `1` | `5,160` | `9.3×` |
| **低帧率结构网格**（ACE-Step / HeartCodec） | `12.5 Hz` | `1` | `3,000` | `16×` |
| **超压缩音乐 VAE**（DiffRhythm 2） | **`5 Hz`** | `1` | **`1,200`** | **`40×`** |

帧率压缩并非没有代价。实跑 `E08-09`：当 `160 BPM` 快曲奏出连续 8 个三十二分音符，相邻间隔仅 `46.875 ms`；落进 `12.5 Hz`（`80 ms/帧`）网格时，8 个音符被挤入帧槽 **`[0, 0, 1, 1, 2, 2, 3, 4]`**，仅占 `5` 个独立帧槽，**起音碰撞率达 `37.5%`**。因此旗舰系统必然走向“符号/宏观结构规划 + 连续流匹配渲染”双层协同。

**耳朵先钉住节拍锚点（Audio Pack v2 真实参考，试听前请调低音量）**：点击播放由真实 CC0 陶土手鼓严格锁相到 `120 BPM`（`500 ms` 拍格、8 拍 `4.0 s`）的 [`music_120bpm_beat_real.wav`](../assets/audio/v2/scenes/music_120bpm_beat_real.wav)，记住零漂移全局网格的稳定听感——若开环模型在第 96 小节偏出 `276 ms`，鼓点会直接落到两拍正中间。

![图 36-6（原图 42）：四分钟全曲调性节拍结构一致性演进与结构化全曲副歌再现自相似矩阵（机理仿真）](../figures/fig42_ch08_music_longform_drift.png)

*图 36-6（原图 42）左栏对照无锚点开环跌至 `0.08` 与全局规划稳在 `0.86～0.94`；右栏自相似矩阵因副歌 C1 与 C2 共享宏观原型，在非对角线对称浮现深蓝区块 `(C1, C2)`。*

<a name="sec-59-2-2"></a>

### 59.2.2 混合 LM–DiT 对比与发行级母带三道工序

以 MIT 全开源标杆 **ACE-Step 1.5 / 1.5 XL**（`arXiv:2602.00744`，`<2 s/曲`）为例，现代全曲人声+伴奏流水线已稳定收敛为四步协作链：

```text
[歌词文本 + 风格/乐器提示]
  -> ① 规划 LM 生成 BPM、调性、曲式大纲与 5 Hz 低帧率结构码
  -> ② 结合风格描述与对齐歌词，拼装全曲全局时间条件网格
  -> ③ 分块 1D DiT 在 12.5 Hz 潜网格执行 OT-CFM 渲染（支持式 36-7 局部重绘）
  -> ④ 48 kHz 立体声 VAE 解码波形，经母带三道工序输出发行级立体声
```

三条开源全曲路线在规划深度、帧率压缩与商用许可上的核心取舍如下：

| 开源流派 | 代表模型 | 规划与渲染分工 | 工程取舍与许可提醒 |
|---|---|---|---|
| **规划 LM + 分块 DiT** | **ACE-Step 1.5 / 1.5 XL**（`arXiv:2602.00744`） | `5 Hz` 规划 LM + `12.5 Hz` 分块 OT-CFM DiT | **MIT 全开源**，`<2 s/曲` 且原生支持 DAW 局部重绘 |
| **AR–NAR + 符号总谱** | **YuE2**（`arXiv:2609.33757`） | 显式符号总谱驱动混合专家生成 | 强保快曲节拍与歌词咬字；受非商研究许可约束 |
| **超压缩潜空间直出** | **DiffRhythm 2**（`arXiv:2510.22950`） | `5 Hz` 48 kHz VAE + 非自回归 DiT | 仅 `1,200` 步免手工对齐，但快曲易碰撞且默认风格编码器非商 |

商业全曲引擎与实时报价统一归档于[全景生态看板 · 费用定价](../site/ecosystem.html#tab-pricing)与 [HB-06 §2.1](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-1)，正文不堆砌易过期版本价格。即使神经网络输出了动听的立体声波形，进流媒体平台正式发行前仍必须走完**发行级母带三道工序**：

1. **分轨平衡与 `200～500 Hz` 掩蔽清理**：将人声、鼓组、贝斯与和声拆轨核对，在 `200～500 Hz` 中低频拥挤区做适度动态均衡削峰，防止人声吐字被伴奏闷糊；遇到局部咬字瑕疵或跑调乐句，直接回退式 `(36-7)` 掩码 ODE 局部重绘，而无需整曲重抽。
2. **响度规范化（`-14 LUFS`）与真峰值限幅（`-1.0 dBTP`）**：依据 ITU-R BS.1770-4 积分门控响度标尺（详见[第 31 章 §31.2.1](49_eval-first-principles-metrics-derivations.md#sec-49-2-1)）将整曲响度校至主流流媒体参考目标 **`-14 LUFS`**；再用 `4×` 过采样真峰值限幅器把帧间重建真峰值严锁在 **`-1.0 dBTP`** 以下，防止 AAC 或 Opus 有损压缩因采样点间插值过冲产生数字爆音。切记物理铁律：扩散期 CFG 过冲已把鼓瞬态切平失真时，后置压限器无法挽救。
3. **立体声低频单声道化（`<120 Hz` Mono Bass）**：将左右声道 $(L, R)$ 经正交中/侧（Mid/Side）变换拆分为居中能量 $M$ 与左右宽度差 $S$，清空低于 `120 Hz` 的侧声道后再逆变换还原：

$$\begin{bmatrix} M(f) \\ S(f) \end{bmatrix} = \frac{1}{\sqrt{2}}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}\begin{bmatrix} L(f) \\ R(f) \end{bmatrix}, \qquad
\tilde{S}(f) = \begin{cases} 0, & |f| < 120\ \mathrm{Hz}, \\ S(f), & |f| \ge 120\ \mathrm{Hz}, \end{cases} \qquad
\begin{bmatrix} \tilde{L}(f) \\ \tilde{R}(f) \end{bmatrix} = \frac{1}{\sqrt{2}}\begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}\begin{bmatrix} M(f) \\ \tilde{S}(f) \end{bmatrix} \tag{59-11}$$

式中 $L(f), R(f)$ 为原左右声道复频谱，$M(f), S(f)$ 为中/侧声道频谱，$\tilde{L}(f), \tilde{R}(f)$ 为低频归中后的发行级立体声频谱。3 秒心算即可看清其工程必要性：若 `60 Hz` 底鼓左右反相（$L = +1, R = -1$），双耳耳机里听着很宽阔，可一上手机单喇叭或商场公共广播做单声道求和 $(L+R)/2 = \mathbf{0}$，低音瞬间凭空消失；清空 `<120 Hz` 侧声道后超低频严格同相零损失，同时 `>= 120 Hz` 的和声与空间混响依然完整保留立体声宽度。

| 发行母带工序 | 目标参数门禁 | 防御的真实发行事故 | 不可逆上游边界 |
|---|---|---|---|
| **① 分轨与局部重绘** | `200～500 Hz` 掩蔽清理 + 式 `(36-7)` 重绘 | 人声闷糊、局部错词或伴奏跑调 | 无法弥补全局调性脱轨 |
| **② 响度与真峰值** | 综合响度 **`-14 LUFS`**、真峰值 **`<= -1.0 dBTP`** | 平台强降音量或转码采样点间爆音 | 救不回扩散期高 CFG 切平瞬态 |
| **③ 超低频归中** | `<120 Hz` 置零侧分量 $\tilde{S}(f) = 0$ | 手机单喇叭/公放反相抵消底鼓 | 切频过高（`>250 Hz`）会窄化人声声场 |

---

<a name="sec-59-3"></a>

## 59.3 音画同步与同步视频配音（V2A Foley）

将无声视频引入生成后，系统遭遇比语义对齐苛刻得多的物理铁律：**毫秒级跨模态时间锁相**。

<a name="sec-59-3-1"></a>

### 59.3.1 物理因果延迟、非对称同步窗与亚帧互相关测偏

十米外铁锤砸向铁砧，反射光瞬时抵达眼睛，`343 m/s` 的声波却天然慢上 `29.2 ms`。人脑早已习惯“声比画略晚”，却对“锤子未落、响声抢先”的因果倒置极其敏感。国际电信联盟 **ITU-R BT.1359** 同步容忍窗因此天然**不对称**——统一记音频提前量 $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}}$（**负值 = 声滞后，正值 = 声超前**）：

$$-125\ \mathrm{ms} \;\le\; \Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \;\le\; +45\ \mathrm{ms} \tag{59-12}$$

式中 $\Delta_{\mathrm{AV}}$ 为带符号音画偏移，$t_{\mathrm{video}}, t_{\mathrm{audio}}$ 为同一物理事件在画面与音频中的起音时刻。特写口型执行更严的 **EBU R37** 窗 **`[-60, +40] ms`**，远景环境声宽容至 `[-185, +90] ms`。拿 `25 Hz`（`40 ms/帧`）5 帧序列心算：画面撞击在第 1 帧（`40 ms`）、拟音在第 3 帧（`120 ms`），声晚 2 帧得 $\Delta_{\mathrm{AV}} = -80\ \mathrm{ms}$ 安全通过；若翻转为声超前 `+80 ms > +45 ms` 立刻早响穿帮。**验收必须保留正负号，不可只看 `|DeSync|`**。

工程测偏将视频运动包络 $\tilde{v}[\ell]$ 与音频起音包络 $\tilde{a}[\ell]$ 重采到共同细网格 $f_r$（如 `100 Hz`）并去均值，先找归一化互相关整数峰 $k^*$，再用三点抛物线插值求亚帧微调 $\delta^*$：

$$R[k] = \frac{\sum_{\ell} \tilde{v}[\ell]\,\tilde{a}[\ell + k]}{\|\tilde{\mathbf{v}}\|_2\,\|\tilde{\mathbf{a}}\|_2}, \qquad
\delta^* = \frac{R[k^* - 1] - R[k^* + 1]}{2\bigl(R[k^* - 1] - 2R[k^*] + R[k^* + 1]\bigr)}, \qquad
\hat{\Delta}_{\mathrm{AV}} = -\frac{k^* + \delta^*}{f_r} \times 1000\ \mathrm{ms} \tag{59-13}$$

式中 $R[k]$ 为滞后 $k$ 帧的归一化互相关，$k^*$ 为整数峰索引，$\delta^*$ 为抛物线亚帧偏移，$\hat{\Delta}_{\mathrm{AV}}$ 为毫秒级带符号偏移估计。5 秒心算：`100 Hz` 下若左邻 `0.80`、峰顶 `0.95`、右邻 `0.86`，代入得分子 `-0.06`、分母 `-0.48`，微调量 $\delta^* = \mathbf{+0.125}$ 帧（精度从 `10 ms` 细化至 `1.25 ms`）；实跑 `E08-10` 测得 6 组偏移最大误差仅 **`0.0112 ms`**。周期鼓点须将半窗限在半拍内防错锁，无尖峰雨风声改用 **Synchformer**（`arXiv:2401.16423`）。

<a name="sec-59-3-2"></a>

### 59.3.2 `Scaled-RoPE` 双表锁相推导与流式 Attention Sink

模型内部如何锁死异构帧率？设**视频表每秒跳 `24` 格，音频表每秒跳 `25` 格**。若共用同一 RoPE 角频率 $\theta$，走到第 `2.0 s` 时视频转到 `48θ`、音频冲到 `50θ`，几秒内跨模态注意力相位失锁。**`Scaled-RoPE`** 把走得更快的音频表每格转角按帧率比 $r_v / r_a$ 缩小（如 `24/25 = 0.96`），分子分母的 $r_a$ 精确约消，使跨模态内积只依赖真实物理时差 $t_a - t_v$：

$$\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})} \cdot \frac{r_v}{r_a}
\implies
\left\langle \mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v t_v\right)\mathbf{q}_{v,t_v},\; \mathbf{R}\!\left(\theta^{(\mathrm{aud})}\,r_a t_a\right)\mathbf{k}_{a,t_a} \right\rangle
= \mathbf{q}_{v,t_v}^\top\,\mathbf{R}\!\left(\theta^{(\mathrm{vid})}\,r_v (t_a - t_v)\right)\mathbf{k}_{a,t_a} \tag{59-14}$$

式中 $\theta_j^{(\mathrm{vid})}, \theta_j^{(\mathrm{aud})}$ 为第 $j$ 维对的视/音频 RoPE 角频率，$r_v, r_a$ 为潜帧率，$\mathbf{R}(\cdot)$ 为二维旋转矩阵，$\mathbf{q}_{v,t_v}, \mathbf{k}_{a,t_a}$ 为物理时刻 $t_v, t_a$ 的查询与键向量。代回算例：第 `2.0 s` 音频累计角 `50 × 0.96θ = 48θ`，零误差重合！实跑 `E08-11` 对拍：未缩放 RoPE 仅 `1.0 s` 即漂出 `3.0705 rad`，缩放后在 `1.0 s / 3.5 s` 保持机器精度级零漂移（$< 10^{-12}\ \mathrm{rad}$）。

长时流式生成还会遇到 Softmax 归一引发的冗余权重串扰。**OmniForcing**（`arXiv:2603.11647`）在前缀放置零旋转全零值的 **Audio Sink（注意力汇聚槽）**，吸收静默空镜的多余权重——`E08-11` 实测吸走 **`74.08%`** 冗余注意力质量，把串扰输出范数从 `2.0799` 砍至 **`0.5390`**。

![图 36-7（原图 8-SVG-1）：跨帧率音视频 Scaled-RoPE 锁相与 ITU-R 非对称同步窗](../figures/svg/svg_ch08_scaled_rope_av.svg)

*图 36-7（原图 8-SVG-1）上下叠合了内部时钟锁相（`24 FPS` 配 `12.5 Hz` 缩放 `1.92×`）与外部 ITU-R / EBU R37 非对称同步窗（另可在 [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html) 互动核验三维时钟网格）。*

![图 36-8（原图 43）：ITU-R BT.1359 与 EBU R37 非对称音画同步容忍窗及跨模态起音互相关曲线（机理仿真）](../figures/fig43_ch08_av_sync_offset_curve.png)

*图 36-8（原图 43）展示非对称同步窗通过率与跨模态起音互相关曲线。*

**听觉直检 `+120 ms` 音画脱节体感（共享增益对照 WAV，试听前请调低音量）**：

| 试听音频文件 | 音画偏移口径 | 听辨观察要点 |
|---|---|---|
| [`av_sync_0ms.wav`](../assets/audio/v2/scenes/av_sync_0ms.wav)（Audio Pack v2） | **`0 ms` 零偏移** | CC0 陶土手鼓精准卡在 `0.40～2.90 s`（`500 ms` 间隔）拍格 |
| [`av_sync_plus120ms_desync.wav`](../assets/audio/v2/scenes/av_sync_plus120ms_desync.wav)（Audio Pack v2） | **滞后 `120 ms`** | 同源手鼓整体延后 `120 ms`，紧贴 ITU-R `-125 ms` 察觉悬崖 |
| [`ch08_av_in_sync.wav`](../codes/chapters/ch08/audio/ch08_av_in_sync.wav)（滴答+鼓声双轨） | **`-0.2 ms`** | `2.6 kHz` 视觉参考滴答与手鼓咬合为 4 记干脆单响 |
| [`ch08_av_desync_120ms.wav`](../codes/chapters/ch08/audio/ch08_av_desync_120ms.wav)（滴答+鼓声双轨） | **`-120.3 ms`** | 鼓声晚于滴答 `120 ms`，耳朵立刻分出“滴—咚”双响拖拍 |

<a name="sec-59-3-3"></a>

### 59.3.3 V2A Foley 主流架构与物理因果延迟对照

| V2A Foley 代表架构 | 视觉同步与融合机制 | 物理因果与工程边界 |
|---|---|---|
| **MMAudio**（`arXiv:2412.15322`，1.0B） | MM-DiT OT-CFM + `8 FPS` CLIP + `25 FPS` Synchformer + `Scaled-RoPE` | 开源卡点标杆，H100 `<2 s`；MIT 代码但默认权重非商 |
| **AudioX**（多模态自适应融合 MAF） | 统一 Anything-to-Audio DiT，以 MAF 同时融接文本、视频、图像、参考音频与音乐 | 支持跨模态参考迁移；四层许可存在复合传染（[HB-06 L19](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3)），商用须换洁净 VAE 与语料重训 |
| **ThinkSound**（`arXiv:2506.21448`，1.3B） | MLLM 思维链写分镜声学剧本 + 交互流匹配 DiT | 减少复杂多事件画面漏配与倒序；非商研究许可 |
| **HunyuanVideo-Foley**（`arXiv:2508.16930`） | `48 kHz` DAC-VAE + 混合 DiT + SigLIP-2 + ATST-Frame `REPA` | 全频带高频质感强；采用前须核查地域与 MAU 条款 |
| **StemCue**（`arXiv:2612.17710`） | 帧级发声/静音分轨控制注入视频配音流匹配 | 解锁画外音与多声源精准起停剪辑 |

Foley 拟音要达到以假乱真的影视级质感，仅仅对齐“画面碰撞那一帧”还不够，工程验收必须同时检验两项**Foley 物理因果约束**：

1. **材质刚度与起音斜率耦合**：金属敲击与陶瓷碎裂在 `<5 ms` 内瞬间拉升至高频尖峰，而厚布料摩擦或雪地脚步声则在 `30～80 ms` 内平缓爬坡。如果生成音频的起音包络违背画面材质刚度，即便时间偏移为 `0 ms`，观众仍会感到明显的“贴片塑料感”。
2. **景深距离、空气延迟与直达混响比（DRR）**：对于距离镜头 $d$ 米处的室外碰撞，声波不仅按 $d / 343\ \mathrm{s}$ 天然微滞后，高频空气吸收与环境早期反射也会同步拉低直达混响比。**MMAudio** 把低帧率 `8 FPS` CLIP（看懂“是什么材质与场景”）和高帧率 `25 FPS` Synchformer（钉死“哪一毫秒撞击”）解耦注入多模态 DiT，而 **AudioX** 则通过多模态自适应融合（MAF）把视频、文本、静态图像与参考音乐统一映射进共享条件门控，支持跨模态音色迁移。三路代表架构的源码级拆解与复现脚本详见 [HB-02 §4.5](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-4-5)。

---

<a name="sec-59-4"></a>

## 59.4 原生音视频联合扩散（JAVG）与 Meta SAM Audio 464d 完整解剖

<a name="sec-59-4-1"></a>

### 59.4.1 原生音视频联合扩散（JAVG）：54× 体量失衡与架构对比

先画无声视频再后配音，视频分支在画嘴唇开合与刚体撞击时“听不见”声音，口型极易穿帮。**原生 JAVG** 在同一双塔 DiT 内让三维视频潜块 $\mathbf{z}^{(v)}$ 与一维音频潜帧 $\mathbf{z}^{(a)}$ 从噪声同步去噪，每步双向互锁因果。

直接拼接会暴露出 **`53.8×`** 体量失衡：`2 s` `24 FPS` 视频经 $8\times$ 时域压缩与空间分块后仍有 `6 × 448 = 2,688` 个潜块，而同长 `25 Hz` 音频只有 `50` 帧。若混算全局 MSE，音频仅分到 `1.8%` 梯度并迅速被视觉淹没。因此 JAVG 隔离双塔 QKV 与 `AdaLN-Zero`、解耦流时间 $(\tau_v, \tau_a)$，并在共享式 `(36-14)` 物理时钟下按模态归一化损失并用 $\lambda_a$ 平衡音频梯度：

$$\mathcal{L}_{\mathrm{JAVG}}(\theta) = \mathbb{E}_{\tau_v,\tau_a,\mathbf{z}_0,\mathbf{z}_1}\!\Big[\big\|\mathbf{v}_\theta^{(v)}\!\bigl(\mathbf{z}_{\tau_v}^{(v)}, \mathbf{z}_{\tau_a}^{(a)}, \tau_v, \tau_a, \mathbf{c}\bigr) - (\mathbf{z}_1^{(v)} - \mathbf{z}_0^{(v)})\big\|_2^2 + \lambda_a\,\big\|\mathbf{v}_\theta^{(a)}\!\bigl(\mathbf{z}_{\tau_v}^{(v)}, \mathbf{z}_{\tau_a}^{(a)}, \tau_v, \tau_a, \mathbf{c}\bigr) - (\mathbf{z}_1^{(a)} - \mathbf{z}_0^{(a)})\big\|_2^2\Big] \tag{59-15}$$

式中 $\mathbf{v}_\theta^{(v)}, \mathbf{v}_\theta^{(a)}$ 为视/音频速度场，$\tau_v, \tau_a$ 为解耦流时间，$\lambda_a > 0$ 为音频损失平衡权重。

解耦时间步 $(\tau_v, \tau_a)$ 带来了一项极具实用价值的架构红利——**单一联合权重兼容三种生产任务**：让 $\tau_v = \tau_a$ 从 `0` 同步走到 `1` 即原生音视频联合生成；将干净视频锁死在 $\tau_v \equiv 1$ 而只把 $\tau_a$ 从 `0` 积分到 `1`，零微调即可化身同步 V2A 配音引擎；反过来将干净对白锁死在 $\tau_a \equiv 1$ 而演进 $\tau_v$，又能无缝切换为音频驱动视频（A2V），令 $\lambda_a = 0$ 则退化为纯无声视频扩散。

更巧妙的是多人口型对齐的自然涌现：同一视频帧里的全部 `448` 个空间块共享同一个时间坐标 $p_v = r_v t_v$，只在空间位置编码上区分 $(h, w)$。跨模态注意力沿时间轴借式 `(36-14)` `Scaled-RoPE` 严格锁相后，第 $t_a$ 帧发声特征会自动把高权重聚焦到同一物理瞬间正在张合的那一小块嘴唇或发生撞击的刚体区域，无需外挂人脸检测框与口型裁剪管线即可在多人同框场景下稳住口型。

![图 36-9（原图 114）：原生联合音视频生成 JAVG：异构潜态、双塔锁相 DiT（ITU-R BT.1359 统一符号）与离线/流式解码](../figures/fig114_concept_joint_av_ltx2.png)

*图 36-9（原图 114）梳理了原生 JAVG 从异构潜态、双塔锁相 DiT 到离线高质量与流式低延迟两条落地的完整拓扑。*

| 原生 JAVG 代表 | 核心主干与交互机制 | 推理形态与工程边界 |
|---|---|---|
| **LTX-2 / LTX-2.5**（`arXiv:2601.03233`） | `22B` 统一非对称双塔音视频 DiT + 共享 `Scaled-RoPE` | 离线影视级标杆；社区许可设 `$10M` 年营收商用门槛 |
| **OpenMOSS MOVA** | `32B` 稀疏 MoE 双塔音视频联合扩散主干 | **Apache-2.0 全开源**无营收门槛，推理激活参数更轻 |
| **OmniForcing**（`arXiv:2603.11647`） | 块因果蒸馏（Block-Causal）+ `Audio Sink` 汇聚槽 | 流式路线：单卡约 `25 FPS`、`~0.7 s` 首块延迟，超 `10 s` 须防漂回归 |

> **跨模态物理失效边界**：**AV-Phys Bench**（`arXiv:2605.07061`）实测发现，硬切镜头或复杂撞击突变会令 JAVG 同步分骤降；面对“羽毛落棉发出铁锤声”等**反物理常识提示**，模型仍高度屈服于视觉先验。

<a name="sec-59-4-2"></a>

### 59.4.2 Meta SAM Audio `464d` 完整解剖：通道拼接、`2.5 s` 张量走查与 16 步 Midpoint

开放指令分离先后跨越判别式复谱掩码（AudioSep，`arXiv:2308.05037`）、单轨流匹配（FlowSep，`arXiv:2409.07614`）与**双轨联合流匹配（Meta SAM Audio，`arXiv:2512.18099`）**。全书仅在此处对 SAM Audio 做完整解剖。

单轨生成式分离只交前景不交背景，极易把微弱尾音丢进黑洞或凭空编造声音。**Meta SAM Audio** 强迫模型在同一画布同时演化**目标轨 $\mathbf{z}_{\mathrm{tgt}}$** 与**残余轨 $\mathbf{z}_{\mathrm{res}}$**。它拆掉 DAC 的离散 RVQ，改用连续 **`48 kHz / 25 Hz` DAC-VAE**（总压缩比 `1,920×`、每帧 `40 ms`、单轨 `128d`），并遵循极简接线法则：**凡 `25 Hz` 帧对齐信号一律沿通道拼接，变长文本走每层交叉注意力**，逐帧凑成 **`464d`** 入口：

| 入口特征 | 编码器与物理对齐方式 | 通道宽度 / 注入路径 |
|---|---|---|
| **双轨带噪态 $\mathbf{x}_\tau$** | 目标轨 `128d` + 残余轨 `128d` 拼接 | `256d` · 通道拼接 |
| **原始混音 $\mathbf{z}_{\mathrm{mix}}$** | 冻结连续 `48 kHz / 25 Hz` DAC-VAE | `128d` · 通道拼接 |
| **视觉目标掩码 $\mathbf{c}_{\mathrm{vis}}$** | SAM 2 + Meta PE 重采至 `25 Hz`（无视频填零） | `64d` · 通道拼接 |
| **时间跨度提示 $\mathbf{c}_{\mathrm{span}}$** | 帧级发声区间开关编码（`+` / `<sil>`） | `16d` · 通道拼接（逐帧合计 **`464d`**） |
| **自然语言描述 $\mathbf{c}_{\mathrm{text}}$** | 冻结 T5-base 变长 token 语义序列 | 每层专用 Cross-Attention |

训练在双轨流匹配损失之上叠加早中层声音事件检测（AED/SED）辅助对齐防止语义漂移：

$$\begin{aligned}
\mathbf{x}_1 &= \bigl[\mathbf{z}_{\mathrm{tgt}} \;\|\; \mathbf{z}_{\mathrm{res}}\bigr] \in \mathbb{R}^{T \times 256}, \qquad
\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \\
\mathcal{L}_{\mathrm{SAM\text{-}Audio}}(\theta) &= \mathbb{E}\!\Big[\big\|\mathbf{v}_\theta\bigl(\mathbf{x}_\tau, \tau \mid \mathbf{z}_{\mathrm{mix}}, \mathbf{c}_{\mathrm{text}}, \mathbf{c}_{\mathrm{vis}}, \mathbf{c}_{\mathrm{span}}\bigr) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\Big] + \lambda_{\mathrm{aux}}\,\mathcal{L}_{\mathrm{aux}}\!\bigl(\mathrm{MLP}_l(\mathbf{h}^{(l)}),\; \mathbf{f}_{\mathrm{AED}}\bigr)
\end{aligned} \tag{59-16}$$

式中 $\mathbf{x}_1 \in \mathbb{R}^{T\times 256}$ 为双轨干净潜态拼接，$\mathbf{x}_0$ 为高斯噪声，$\mathbf{v}_\theta$ 为三档开源 DiT（`500M / 1B / 3B`）速度场，$\mathbf{f}_{\mathrm{AED}}$ 为早中层声音事件检测对齐特征，$\lambda_{\mathrm{aux}} > 0$ 为辅助权重。

这三路提示（文本 $\mathbf{c}_{\mathrm{text}}$、视觉掩码 $\mathbf{c}_{\mathrm{vis}}$、时间跨度 $\mathbf{c}_{\mathrm{span}}$）的互补威力在复杂现场录音中尤为突出：当画面里两位乐手同时拉小提琴时，单靠文本 `"violin"` 根本无法指明保留哪一把，叠加 SAM 2 框选左侧乐手的 `64d` 视觉掩码流就能按弓弦同步运动精准剥离；若没有视频、只有一段人声穿插三段伴奏的长录音，标注时间跨度 `+`/`<sil>` 的 `16d` 帧级开关即可引导模型锁定指定时间窗口内的目标声色并贯通全段。

推理期 SAM Audio 关闭 CFG，改用 **16 步二阶中点 ODE（Midpoint）**——记步长 $h = 1/16$，每步先算起点斜率试探半步，再在中点重算斜率迈整步：

$$\mathbf{k}_1 = \mathbf{v}_\theta\bigl(\mathbf{x}_{\tau_m},\; \tau_m \mid \mathcal{C}\bigr), \qquad
\mathbf{x}_{\mathrm{mid}} = \mathbf{x}_{\tau_m} + \frac{h}{2}\mathbf{k}_1, \qquad
\mathbf{x}_{\tau_{m+1}} = \mathbf{x}_{\tau_m} + h\,\mathbf{v}_\theta\!\left(\mathbf{x}_{\mathrm{mid}},\; \tau_m + \frac{h}{2} \;\Big|\; \mathcal{C}\right) \tag{59-17}$$

式中 $\mathcal{C} = (\mathbf{z}_{\mathrm{mix}}, \mathbf{c}_{\mathrm{text}}, \mathbf{c}_{\mathrm{vis}}, \mathbf{c}_{\mathrm{span}})$ 为条件集合，$\mathbf{k}_1$ 与 $\mathbf{x}_{\mathrm{mid}}$ 为起点斜率与中点试探态。每步前向 2 次，故单条候选耗 **`16 × 2 = 32 NFE`**，默认并行 `k = 8` 条候选重排共计 **`256 NFE`**。实跑 `E08-13` 对拍：16 步中点潜空间 RMSE 仅 **`0.000571`**，较 4 步 Euler（`0.021608`）缩减 **`37.8×`**！

![图 36-10（原图 115）：Meta SAM Audio 三模态统一分离架构：左到右三步走通多模态编码、双轨流匹配与双路解码重排](../figures/fig115_concept_sam_audio_dual_stem.png)

*图 36-10（原图 115）左到右展示三模态编码、`464d` 双轨流匹配 DiT 与双路解码及 SAJ + CLAP 择优重排。*

以仓内实存混音 [`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav)（$T_{\mathrm{sec}} = 2.5\ \mathrm{s}$，`48 kHz` 共 `120,000` 点，经 `1,920×` 压缩得 $T = \mathbf{63}$ 帧，提示 `"solo grand piano"`）为例，给出 **`2.5 s` 逐层张量走查表**：

| 走查阶段 | 输入张量形状 | 核心算子与输出形状（并行 `k = 8`） | 本层物理与工程作用 |
|---|---|---|---|
| **① DAC-VAE 编码** | `(1, 1, 120000)` | 冻结连续 DAC-VAE $\to$ $\mathbf{z}_{\mathrm{mix}}$ **`(1, 63, 128)`** | 避开离散 RVQ 失真，每 `40 ms` 压成 `128d` 连续潜帧 |
| **② 条件编码** | 文本 + 视觉 + 跨度 | T5 `(1, L_txt, 768)`；视觉零占位 `(1, 63, 64)`；跨度 `+` `(1, 63, 16)` | 帧对齐信号准备通道拼接，变长语义进 Cross-Attention |
| **③ `464d` 拼装** | 双轨噪声 `(8, 63, 256)` + 条件 | 末维拼接 `[x_tau \| z_mix \| c_vis \| c_span]` $\to$ **`(8, 63, 464)`** | `256+128+64+16=464`，锁定每 `40 ms` 逐帧对齐 |
| **④ 入口投影与 RoPE** | `(8, 63, 464)` | 线性投影至隐藏宽 $D$ + 1D RoPE $\to$ `(8, 63, D)` | 融合混音上下文与双轨演化态，建立时间位置基坐标 |
| **⑤ DiT 16 步中点迭代** | `(8, 63, D)` + T5 序列 | `AdaLN-Zero` 自注意力 + T5 Cross-Attention，式 `(36-17)` 跑 **`256 NFE`** | 双轨同画布竞争混音能量，防弱钢琴尾音落入黑洞 |
| **⑥ 对半拆分与解码** | 干净双轨 `(8, 63, 256)` | 拆出 `2 × (8, 63, 128)` $\to$ DAC-VAE 解码 8 对 `(8, 1, 120000)` 波形 | 将连续双轨潜态还原为 `48 kHz` 宽带双轨波形 |
| **⑦ 择优与守恒平分** | 8 对候选波形 | `SAJ + CLAP` 择优后按式 `(36-19)` 平分残差 $\tfrac{1}{2}\mathbf{e}_{\mathrm{cons}}$ | 选出最干净分离轨并保证目标+残余零误差还原原混音 |

<a name="sec-59-4-3"></a>

### 59.4.3 4 数字证毕 SI-SDR 相移陷阱、混音守恒平分与 Best-of-`k` 拐点

**尺度不变信噪失真比（SI-SDR）**通过垂线投影剥离任意非零音量倍率 $c \neq 0$，再算平行信号与正交残差能量的分贝比：

$$\alpha^* = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}, \qquad
\mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}}) = 10\log_{10}\frac{\|\alpha^*\mathbf{s}\|_2^2}{\|\hat{\mathbf{s}} - \alpha^*\mathbf{s}\|_2^2}, \qquad
\mathrm{SI\text{-}SDR}(\mathbf{s}, c\hat{\mathbf{s}}) = \mathrm{SI\text{-}SDR}(\mathbf{s}, \hat{\mathbf{s}})\quad (c \neq 0) \tag{59-18}$$

式中 $\mathbf{s}, \hat{\mathbf{s}}$ 为参考与估计波形，$\alpha^*$ 为最优投影缩放因子，$c \neq 0$ 为非零音量倍率。

但在生成式分离中，该式藏有两座致命相位陷阱。第一座**只需 4 个数字当场证毕**：取 `250 Hz` 正弦波（周期 `4 ms`）每 `1 ms` 采一点得 $\mathbf{s} = [1,\ 0,\ -1,\ 0]$；若生成音色完美、仅整体滞后人耳完全无感的 **`1 ms`**（四分之一周期），序列变为 $\hat{\mathbf{s}} = [0,\ 1,\ 0,\ -1]$，内积 $\langle\hat{\mathbf{s}},\mathbf{s}\rangle = 0\times 1 + 1\times 0 + 0\times(-1) + (-1)\times 0 = \mathbf{0}$，于是 $\alpha^* = 0$，**SI-SDR 瞬间跌穿地板变成 $-\infty\ \mathrm{dB}$**！第二座是纯相位反转（$c = -1$）：平方比不变看似满分，回加混音却会彻底抵消目标声，故须同检 $\alpha^* > 0$ 并配无参考裁判 **SAJ**（1–5 分制）与真人盲听 **OVR**。

![图 36-11（原图 8-SVG-2）：SI-SDR 正交投影与 250 Hz 相移归零陷阱示意](../figures/svg/svg_ch08_sisdr_phase_trap.svg)

*图 36-11（原图 8-SVG-2）左栏展示等比缩放不改夹角，右栏展示 `1 ms` 延迟把 `250 Hz` 波峰推到过零点令两向量垂直、投影归零。*

当影视后期要求分离出的两轨相加**零误差还原原混音 $\mathbf{x}_{\mathrm{mix}}$** 时，记守恒缺口 $\mathbf{e}_{\mathrm{cons}} = \mathbf{x}_{\mathrm{mix}} - (\hat{\mathbf{s}}_{\mathrm{tgt}} + \hat{\mathbf{s}}_{\mathrm{res}})$。由基本不等式 $a^2 + b^2 \ge \tfrac{1}{2}(a+b)^2$ 可知，把缺口**均分一半**补入两轨能在满足严格守恒的同时把总修改平方代价压至最低：

$$\tilde{\mathbf{s}}_{\mathrm{tgt}} = \hat{\mathbf{s}}_{\mathrm{tgt}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}}, \qquad
\tilde{\mathbf{s}}_{\mathrm{res}} = \hat{\mathbf{s}}_{\mathrm{res}} + \frac{1}{2}\mathbf{e}_{\mathrm{cons}}
\implies
\tilde{\mathbf{s}}_{\mathrm{tgt}} + \tilde{\mathbf{s}}_{\mathrm{res}} \equiv \mathbf{x}_{\mathrm{mix}} \tag{59-19}$$

式中 $\mathbf{e}_{\mathrm{cons}}$ 为混音守恒残差，$\tilde{\mathbf{s}}_{\mathrm{tgt}}, \tilde{\mathbf{s}}_{\mathrm{res}}$ 为投影后的严格守恒双轨。单点 3 秒心算：原混音 `10`，模型输出目标 `6`、残余 `2`，缺口 `+2`；两轨各补 `+1` 变为 `7` 和 `3`，总修改代价 $1^2+1^2=\mathbf{2}$ 严格小于全塞一轨的 `4`。实跑 `E08-14` 将 `9.85%` 守恒误差压至机器精度级（$< 10^{-12}$）并维持 `+15.61 dB` SI-SDRi（代价是残余轨一半误差回灌目标轨）。

最后核算测试期并行采样 $k$ 条候选重排（**Best-of-$k$**）的边际规律。设单次质量标准差为 $\sigma_Q$、裁判与真人听感相关系数为 $\rho \in [0, 1]$，择优期望净增服从次线性极值律（增速仅约 $\sqrt{2\ln k}$）：

$$\Delta Q_{\mathrm{Bo}k} = \mathbb{E}\!\left[Q_{j^*} - \bar{Q}\right] \approx \rho\,\sigma_Q\,\mathbb{E}\!\left[\max_{1 \le j \le k} Z_j\right], \qquad Z_j \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, 1) \tag{59-20}$$

式中 $\Delta Q_{\mathrm{Bo}k}$ 为 Best-of-$k$ 期望质量净增，$\rho$ 为裁判与真人听感相关性，$\sigma_Q$ 为单次采样质量标准差，$Z_j$ 为标准正态随机变量。

| 候选数 $k$ | 总前向次数（`32k` NFE） | 极值因子 $\mathbb{E}[\max Z_j]$ | `E08-16` 校准增益 | 工程性价比判定 |
|---:|---:|---:|---:|---|
| `1` | `32` | `0.00` | `0.00 dB` | 单次基线，偶发背景串音 |
| `2` | `64` | `0.56` | `+1.46 dB` | 首次翻倍收益最陡峭 |
| `4` | `128` | `1.03` | `+2.06 dB` | 稳步提升，算力适中 |
| **`8`（拐点）** | **`256`** | **`1.42`** | **`+2.90 dB`** | **官方默认甜点，质量与算力平衡** |
| `16` | `512`（算力翻倍） | `1.77`（仅多 `+0.35`） | 边际骤减 | 算力翻番但盲听几乎无感 |

若遇冷门民族乐器或强混响大厅导致重排裁判与真人听感脱钩（$\rho \to 0$），式 `(36-20)` 的期望增益瞬间塌陷归零——`E08-16` 实测无相关裁判下狂烧 `8×` 算力净增仅 **`+0.29 dB`**，甚至专挑迎合裁判偏置的失真样本。因此在工程部署中，影视后期精修建议默认开 **`k = 8`**（`256 NFE`）配合式 `(36-19)` 守恒平分；高吞吐离线批处理可退守 **`k = 2` 或 `k = 4`**（`64～128 NFE`）拿走过半重排收益；一旦业务要求 `<50 ms` 实时通话降噪，则应直接切换流式阵列或判别式增强前端，不在通话链路上硬跑多步流匹配重排。

![图 36-12（原图 44）：Meta SAM Audio 六域文本提示分离实测 SAJ/主观 OVR 得分与测试期 Best-of-k 重排边际递减规律](../figures/fig44_ch08_sam_audio_stem_snr.png)

*图 36-12（原图 44）左栏显示 `SAM Audio`（`SAJ 4.52 / OVR 4.09`）大幅领先 `FlowSep` 与 `AudioSep`；右栏标出 `k = 8 (256 NFE)` 拐点，划清了离线后期分轨与 `<50 ms` 实时通话降噪（归口卷六第 37 章与[第 18 章 §18.2](35_full-duplex-16step-asrc-aec3.md#sec-35-2)）的工程边界。*

**四轨三步盲听打卡（试听前请调低音量；说明：分离轨由双轨守恒软维纳教学代理生成，非 SAM Audio 神经权重，四段 `16 kHz` WAV 基于真实 CC0 巴赫钢琴与陶土手鼓共享增益导出）**：

| 听辨顺序与仓内实存 WAV | 相对目标 `SI-SDR` | 听觉与分离守恒要点 |
|---|---:|---|
| **① 混音输入**：[`ch08_mixture_sum.wav`](../codes/chapters/ch08/audio/ch08_mixture_sum.wav) | `+1.6 dB` | 钢琴与手鼓叠加，鼓点瞬态明显遮蔽钢琴泛音 |
| **② 代理分离**：[`ch08_sam_separated_target.wav`](../codes/chapters/ch08/audio/ch08_sam_separated_target.wav) | **`+16.7 dB`** | **SI-SDRi `+15.0 dB`**，残余串音 `0.4%`，式 `(36-19)` 守恒误差为 `0` |
| **③ 目标参考**：[`ch08_chord_target.wav`](../codes/chapters/ch08/audio/ch08_chord_target.wav) | 基准锚点 | 纯净巴赫大钢琴乐段（目标前景轨） |
| **附：背景参考**：[`ch08_percussion_residual.wav`](../codes/chapters/ch08/audio/ch08_percussion_residual.wav) | 干扰参考 | 纯净非洲陶土手鼓打击乐段（背景残余轨） |

最后提醒：在生产环境验收生成式分离模型时，建议同时记录四把互补标尺并联合[语言提示分离感知评测](https://arxiv.org/html/2612.22063v1)的拆分解耦原则，避免任何单一指标掩盖故障：

1. **有参考测试集上拆开相位与音色**：并报 `SI-SDR / SI-SDRi`、投影符号正率（核查 $\alpha^* > 0$ 排除反相）与多分辨率 STFT 幅度谱距离，防止 `1 ms` 微小群延迟错杀高质量生成轨；
2. **无参考线上抽检盯紧语义对齐与守恒缺口**：并报无参考感知裁判 **SAJ**、文本匹配 **CLAPScore** 与双轨相对守恒残差 $\|\mathbf{e}_{\mathrm{cons}}\|_2 / \|\mathbf{x}_{\mathrm{mix}}\|_2$，将“分离干净”与“听懂提示词”（避免要门铃却干净抽出电话铃）明确分开计分，关键版本上线前仍须配合真人双盲抽听。

---

<a name="sec-59-5"></a>

## 59.5 全章可证伪失效边界总表与核心练习题干

<a name="sec-59-5-1"></a>

### 59.5.1 全章核心机制失效边界速查

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程补救 / 替代路线 |
|---|---|---|---|
| **`AdaLN-Zero` + `v`-预测 / `REPA`** | 1D 连续 VAE 宽带音效 DiT | 裸写 $\boldsymbol{\gamma}$ 第 0 步双向死锁；$\epsilon$-预测在 $\tau=0.05$ 放大误差 `12.7×`；REPA 挂末层糊高频 | 缩放必写 `1+γ`；采 `v`-预测或 OT-CFM；REPA 仅挂前中 `1/3` 层且推理拆除 |
| **Dual-CFG 与全局音效** | `10～25` 步双条件宽带合成 | 单 CFG $>7$ 或 $w_1+w_2>9$ 触发高频削波；超 `3` 个重叠事件易漏检倒序 | 守住 $w_1+w_2\le 9$ 且时序条件居首；复杂剧本叠时间戳或思维链 |
| **长曲结构与母带工序** | 4 分钟立体声完整歌曲 | 开环 `2.5 ms/小节` 偏置至 96 小节漂移 `276 ms`；`12.5 Hz` 对 `160 BPM` 三十二分音符碰撞 `37.5%` | 切用“规划 LM/符号总谱 + 分块 DiT”；发行前做 `-14 LUFS` / `-1 dBTP` / `<120 Hz` 归中 |
| **V2A Foley 与原生 JAVG** | 单镜头跨模态音画生成 | 只看 `|DeSync|` 放过 `+80 ms` 声超前；视觉 `54×` token 淹没音频梯度；反物理提示屈服视觉先验 | 带符号按 ITU-R `[-125, +45] ms` 验窗；配 `Scaled-RoPE` + $\lambda_a$ + Audio Sink |
| **Meta SAM Audio 分离** | 离线多模态后期分轨 | `1 ms` 相移即令 `250 Hz` SI-SDR 归零；`Best-of-8` 耗 `256 NFE` 难实时；$\rho\to 0$ 重排失效 | 实时降噪交阵列/流式增强；后期叠式 `(36-19)` 守恒并配 SAJ + 真人盲听 |
| **四层许可洁净度** | 开源权重商用落地 | 代码标 MIT/Apache-2.0，但若内嵌非商 VAE、非商风格编码器或含 BBC SFX 语料即触发传染 | 立项前按[生态看板 · 许可矩阵](../site/ecosystem.html#tab-license)与 [HB-06 L19](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3) 四层排雷 |

<a name="sec-59-5-2"></a>

### 59.5.2 本章核心练习题干（`E36-01` ～ `E36-11`，共 11 题）

> 完整分步解析、非循环断言与零 GPU 实验入口物理隔离在独立习题卷与 [`chapter08_experiments.py`](../codes/chapters/ch08/chapter08_experiments.py) 中；配套 10 秒可听微玩具可直跑 `.venv/bin/python scripts/omni_lab.py toy 05`（CFG 过冲高频削波）。

<a id="q-e36-01"></a>

1. **`E36-01`（`AdaLN-Zero` 死锁反证与手算）**：按式 `(36-1)`～`(36-3)` 证明裸写 $\boldsymbol{\gamma}_1$ 为何令第 0 步 $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1$ 与 $\partial\mathcal{L}/\partial\boldsymbol{\gamma}_1$ 同时为零；对 $\mathbf{x}=[2,6]^\top$、$\boldsymbol{\gamma}_1=[0.25,-0.25]^\top$、$\boldsymbol{\beta}_1=[1,-1]^\top$ 手算 $\mathbf{H}_1$ 并对拍 `E08-01`。

<a id="q-e36-02"></a>

2. **`E36-02`（`v`-预测高噪声无奇点推导）**：由 $\alpha_\tau=\sin(\tfrac{\pi}{2}\tau), \sigma_\tau=\cos(\tfrac{\pi}{2}\tau)$ 推导出式 `(36-4)` 的无除法反演，比较 $\tau=0.01$ 时 $\epsilon$-预测与 `v`-预测对单位预测误差的放大倍数（核验：`E08-02`）。

<a id="q-e36-03"></a>

3. **`E36-03`（Dual-CFG 退化与削波边界）**：按式 `(36-6)` 证明当 $w_1 = w_2 = w_{\mathrm{cfg}}$ 时精确收缩为单标量 CFG；构造一组视频与文本偏移矢量说明条件排序不可交换，并在 `E08-05` 中定位削波临界权重和。

<a id="q-e36-04"></a>

4. **`E36-04`（同雾度掩码 ODE 与 REPA 切向梯度）**：由式 `(36-7)` 说明 $\tau=0.3$ 时直接硬拼干净 $\mathbf{z}_{\mathrm{known}}$ 为何诱发接缝爆音；由式 `(36-8)` 推导式 `(36-9)` 证明 $\langle\nabla_{\mathbf{p}}\mathcal{L}_{\mathrm{REPA}},\mathbf{p}\rangle=0$，解释为何不宜把 REPA 挂在 DiT 最末层（核验：`E08-06`、`E08-07`）。

<a id="q-e36-05"></a>

5. **`E36-05`（四分钟全曲预算与 96 小节漂移分解）**：用式 `(36-10)` 核算 `240 s` 曲目在四档帧率下的总步数；取 $\mu_{\mathrm{bias}}=2.5\ \mathrm{ms},\ \sigma_{\mathrm{jit}}=14\ \mathrm{ms}$，手算第 `48` 与 `96` 小节理论 RMS 漂移及 $\mu_{\mathrm{bias}}=0$ 退化值（核验：`E08-08`）。

<a id="q-e36-06"></a>

6. **`E36-06`（高 BPM 碰撞率与低频单声道化）**：求 `180 BPM` 下连续 8 个三十二分音符映射到 `12.5 Hz` 与 `25 Hz` 网格的起音碰撞率（核验：`E08-09`）；再按式 `(36-11)` 对 `60 Hz` 反相底鼓 $L=+1, R=-1$ 做 `<120 Hz` 归中，验证单声道求和能量变化。

<a id="q-e36-07"></a>

7. **`E36-07`（非对称 ITU-R 窗与抛物线亚帧互相关）**：若脚本仅查 $|\Delta_{\mathrm{AV}}|\le 100\ \mathrm{ms}$，按式 `(36-12)` 指出它会漏放哪类穿帮样本；在 `100 Hz` 网格测得 $k^*=2$、$R[1]=0.78, R[2]=0.94, R[3]=0.88$，按式 `(36-13)` 手算 $\hat{\Delta}_{\mathrm{AV}}$（核验：`E08-10`）。

<a id="q-e36-08"></a>

8. **`E36-08`（`Scaled-RoPE` 锁相与 Audio Sink）**：当 $r_v=24\ \mathrm{FPS},\ r_a=12.5\ \mathrm{Hz}$ 时按式 `(36-14)` 求音频角频率缩放因子，验算 $t_v=t_a=3.5\ \mathrm{s}$ 时相位差；结合 `E08-11` 说明零值汇聚槽如何在不破坏 Softmax 归一化的前提下砍掉串扰范数。

<a id="q-e36-09"></a>

9. **`E36-09`（JAVG 体量失衡与 `SAM Audio 464d` 张量核算）**：计算 `4.0 s` `24 FPS`（8× 时域压缩、每帧 `448` 块）视频配 `25 Hz` 音频的 token 比并说明式 `(36-15)` 中 $\lambda_a$ 的作用；参照 §59.4.2 写出该 `4.0 s` 音频进 `SAM Audio 464d` 的入口形状及 `Best-of-4` 总 NFE（核验：`E08-13`）。

<a id="q-e36-10"></a>

10. **`E36-10`（4 数字证毕 SI-SDR 相移陷阱与混音守恒）**：仿 §59.4.3 构造 `500 Hz` 四点序列，求出令 SI-SDR 归零的最小延迟毫秒数；设原混音 `12`、估计目标 `5`、残余 `3`，按式 `(36-19)` 算出平分结果并证明其总修改平方代价最小（核验：`E08-14`）。

<a id="q-e36-11"></a>

11. **`E36-11`（`Best-of-k` 拐点与实时工程边界）**：据式 `(36-20)` 与拐点表比较 `k=8` 扩至 `k=16` 的边际增益，对比 $\rho=0.85$ 与 $\rho=0.05$ 两种裁判质量下的真实期望收益（核验：`E08-16`），论证为何 `<50 ms` 实时通话降噪不宜直接套用 `SAM Audio Best-of-8`。

> **Vol.6 选修接力棒（递交第 37 章 · 空间声场、麦克风阵列与具身音视频交互）**：本章收束了宽带音效、4 分钟全曲母带、V2A/JAVG 锁相与 `Meta SAM Audio 464d` 离线分轨。当系统步入真实物理房间，需用多麦阵列在 `<50 ms` 实时延迟内做声源定位、波束成形、三维空间渲染与具身屏幕交互急停时，请继续选读卷六下一章。

---

## 延伸阅读与核心文献

1. **宽带音效扩散、流匹配与表征对齐**：Liu et al. (2023), *AudioLDM 2* (`arXiv:2308.05734`); Evans et al. (2024), *Stable Audio* (`arXiv:2402.04825`, `arXiv:2407.14358`) & Novack et al. (2025), *Stable Audio Open Small* (`arXiv:2505.08175`); Yu et al. (2024), *REPA* (`arXiv:2410.06940`); Hung et al. (2024), *TangoFlux* (`arXiv:2412.21037`); Liu et al. (2025), *ThinkSound* (`arXiv:2506.21448`); Sun et al. (2026), *MiDashengLM-Gen* (`arXiv:2608.11804`); Vyas et al. (2023), *AudioBox* (`arXiv:2312.15821`) & Tjandra et al. (2025), *Audiobox-Aesthetics* (`arXiv:2502.05139`).
2. **全曲音乐生成与长时结构**：Copet et al. (2023), *MusicGen* (`arXiv:2306.05284`); Jiang et al. (2025), *DiffRhythm 2* (`arXiv:2510.22950`); Gong et al. (2026), *ACE-Step 1.5* (`arXiv:2602.00744`); Yuan et al. (2026), *YuE2* (`arXiv:2609.33757`).
3. **音画同步、V2A Foley 与原生 JAVG**：Iashin et al. (2024), *Synchformer* (`arXiv:2401.16423`); Cheng et al. (2024), *MMAudio* (`arXiv:2412.15322`); Shan et al. (2025), *HunyuanVideo-Foley* (`arXiv:2508.16930`); HaCohen et al. (2026), *LTX-2* (`arXiv:2601.03233`); Su et al. (2026), *OmniForcing* (`arXiv:2603.11647`); Cui et al. (2026), *AV-Phys Bench* (`arXiv:2605.07061`); *StemCue* (`arXiv:2612.17710`).
4. **开放指令分离与双轨流匹配**：Liu et al. (2023), *AudioSep* (`arXiv:2308.05037`); Yuan et al. (2024), *FlowSep* (`arXiv:2409.07614`); Shi et al. (2025), *SAM Audio* (`arXiv:2512.18099`); 语言提示分离感知评测 (`arXiv:2612.22063`).
