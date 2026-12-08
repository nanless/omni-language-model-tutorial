# 第 14 章 扩展专题 Ⅰ：空间音频、麦克风阵列前端衔接与生成式语音增强

🌐 **简体中文** ｜ [English](../chapters_en/14_spatial-array-enhancement-bridge.md)

前十三章已经完整建立起全模态与语音语言模型的底层表征、核心任务、实时对话工程、训练对齐与评测验收体系。从本章起进入第四部分——**前沿扩展专题**，首先正面回答真实物理世界落地的第一道大门：**当语音不再来自安静录音棚的近讲单麦克风，而是来自混响会议室、街头噪声、多人交叠的鸡尾酒会、智能眼镜或开放式助听器时，经典麦克风阵列信号处理前端应当如何与神经音频编解码器及全模态大模型精密衔接**。

本教程与姊妹书《麦克风阵列信号处理》构成完整的“物理声学前端 $\to$ 全模态智能主干”双书课程体系。在许多真实部署现场，工程师把现成的单通道神经降噪模块直接串联到 Whisper 或语音大模型之前，却惊讶地发现客观感知分（PESQ、SI-SDR）涨了一大截，下游识别词错率（WER）反而比直接输入原始带噪音频更差；另一些团队把四通道全景声录音直接混缩为单声道送入多模态大模型，结果模型无论参数多大，对声源方位与仰角的判断都会瞬间退化为随机猜测。

本章沿着“阵列衔接与 SE-ASR 失配机制 $\to$ 生成式语音增强与修复 $\to$ 空间音频大模型、FOA 与单麦微结构 $\to$ 球谐旋转等变与助听器低延迟墙 $\to$ 选型验收与 14 道零 GPU 练习”五条主线层层推进，彻底打通物理声学与生成式语言模型之间的接口盲区。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 3（Gate 3）**，默认读者已掌握第 2 章的 STFT 与梅尔频谱、第 3 章的神经音频编解码器、第 9 章的全双工回声与打断机制，以及第 10 章的实时语音智能体延迟预算。正文采用双轨编排：**§14.1～§14.3 与 §14.5** 为核心主干，覆盖姊妹书前端映射、线性波束与编解码相位耦合、Iwamoto 正交投影分解与观测回混、五大生成式语音增强旗舰模型、AmbiX 一阶全景声与单麦微结构 **SING**；首遍阅读可跳过标有 [★★ 进阶选读] 的 **§14.4**，该节深入探讨旋转等变、助听器低延迟墙与双耳掩码。本章全部纯 NumPy 零 GPU 算法核位于 [`spatial_foa_bridge.py`](../codes/chapters/ch14/core/spatial_foa_bridge.py)，14 道练习入口为 [`chapter14_experiments.py`](../codes/chapters/ch14/chapter14_experiments.py)，并配套 8 段双耳与增强对比立体声 WAV（[`generate_ch14_audio.py`](../codes/chapters/ch14/examples/generate_ch14_audio.py)），以及进阶交互实验 `Lab 6`（异构量化、显存预算与 FOA 空间坍缩）。

> **本章核心归属与姊妹书防重复边界**：本章集中剖析**生成式语音增强与修复**（SELM、LLaSE-G1、UniSE、Miipher-2、UniPASE）、**空间音频大模型与 FOA/AmbiX 接口**（Spatial-AST/BAT、Spatial-Omni、SING）及**助听器 `<5 ms` 声学延迟墙与 Semantic Hearing**。传统麦克风阵列算法的完整推导归口姊妹书《麦克风阵列信号处理》，本章仅提炼接口物理量与和神经编解码/大模型的耦合定律，不重复推导阵列基础公式；高阶 $\mathrm{SO}(3)$ Wigner-D 球谐理论详见[附录 C §21.4](21_appendix-advanced-math.md#sec-21-4)。

---

<a name="sec-14-1"></a>

## 14.1 姊妹书物理阵列前端与全模态模型的系统衔接

把传统声学前端和现代全模态大模型简单拼在一起，常被误解为“老算法给新模型做个前菜”。事实恰恰相反：声波传播的时空几何规律决定了一批物理信息在单通道波形或离散语音 token 空间里根本无法凭空恢复。只有在架构层明确物理阵列与神经网络各自不可替代的分工边界，端到端系统才能在远场、混响和全双工外放场景下同时兼顾低词错率与高听感自然度。

<a name="sec-14-1-1"></a>

### 14.1.1 姊妹书九大阵列模块到语音/全模态大模型的接口地图

姊妹书《麦克风阵列信号处理》从底层波动方程出发，系统构建了声源定位、波束形成、声学回声消除、盲去混响、语音分离、声源追踪与可穿戴微阵列六大核心及四篇前沿模块。下表给出姊妹书各章物理输出与本书全模态大模型和实时语音智能体的精确接口映射，方便具备阵列背景或大模型背景的两类读者双向速查：

| 姊妹书《麦克风阵列信号处理》章节 | 核心物理算法与输出信号 | 在本书语音/全模态大模型与 Voice Agent 中的不可替代作用 |
|---|---|---|
| **第 4 章 · 声源定位（DOA）** | GCC-PHAT、SRP-PHAT、MUSIC、ESPRIT 输出三维方位角与仰角 | 向空间语音大模型（BAT、Spatial-Omni、方向性多说话人 LLM）注入显式方向 token 或空间条件特征 |
| **第 5 章 · 波束形成（Beamforming）** | DSB、MVDR、LCMV、MWF 输出目标方向无失真空间滤波音频 | 对语音大模型最安全的前端降噪手段：线性空域零陷压制旁向干扰，几乎不引入非线性频谱孔洞伪影 |
| **第 6 章 · 声学回声消除（AEC）** | NLMS、PBFDAF、FDKF 与双讲检测输出去回声近端语音 | 全双工对话模型（第 9 章）与免提 Voice Agent（第 10 章）的刚性生命线，消除扬声器外放诱发的自打断死循环 |
| **第 7 章 · 盲去混响（WPE）** | 跳过保护间隔 $\Delta$ 的多通道线性预测输出去晚期混响语音 | 远场会议与智能音箱接入全模态大模型的首选去混响层，线性滤波器保住清辅音瞬态与共振峰包络 |
| **第 8 章 · 语音分离（Separation）** | IVA、ILRMA、GSS、PIT 与流式 CSS 输出解混后多路说话人轨 | 为多人会议转写（CHiME-8 / NOTSOFAR-1）提供分离音轨，或与第 5 章串行输出训练（SOT）解码器协同工作 |
| **第 9 章 · 声源追踪（Tracking）** | Kalman、粒子滤波、IMM 输出平滑连续的说话人三维轨迹 | 维持走动说话人跨轮次身份连贯性，防止发言人转头或停顿期间波束失锁与对话日志串人 |
| **第 10～11 章 · 实时工程与选型** | AEC → WPE/BF 级联次序、采样率频偏（SRO）补偿、定点与延迟预算 | 约束语音智能体声学前端总算法延迟在 `10～30 ms` 以内，为第 10 章 `<300 ms` 端到端轮次响应留足余量 |
| **第 14 章 · 空间与可穿戴阵列** | 一阶/高阶全景声（Ambisonics）、智能眼镜与 TWS 耳机微阵列 | 直连本章 `§14.3` 的 FOA 空间大模型与 `§14.4` 的助听器 `<5 ms` 低延迟双耳交互系统 |
| **第 15 章 · 条件目标提取与多通道日志** | 声纹/方向引导的目标说话人提取与多通道说话人日志 | 衔接传统物理引导提取与本章 `§14.2` 的大模型目标提取（TSELM、LauraTSE、LLaSE-G1、UniSE） |

从这张接口地图中可以提炼出一条贯穿全章的**系统协同总原则**：**线性物理前端负责解决几何与因果可分离问题**（扬声器已知参考回声、不同空间方向的并发干扰、房间晚期指数反射拖尾），**神经大模型后端负责解决语义与流形先验问题**（极低信噪比下的音素恢复、宽带修复、多模态指令理解与全双工轮次决策）。两者并非彼此替代，而是按物理因果次序首尾相接。

<a name="sec-14-1-2"></a>

### 14.1.2 线性空域滤波 vs. 神经编解码相位破坏：为何必须“先阵列、后编码”

在多设备边缘部署或云端全模态网关设计中，常出现一种看似诱人的带宽压缩方案：先把阵列里每一支麦克风的信号各自通过 Mimi 或 EnCodec 压缩成低码率离散 token，再传到云端解码后做波束形成。然而，物理波动光学与阵列信号处理立刻指出：**对各通道独立实施神经编解码会系统性摧毁通道间相位一致性，导致空域零陷彻底坍塌**。下面严格按五步展开协议给出定量证明。

#### 第一步：物理与几何直觉

均匀线性阵列之所以能在目标方向保持原声不失真、同时在旁向干扰方向挖出深达数十 dB 的空域零陷，依赖的是声波到达相邻麦克风之间精确到微秒级的相位差。传统线性波束形成器通过精确复数权重对齐目标相位、反相抵消干扰相位；而单通道神经音频编解码器的训练目标偏向人耳对数幅度谱与局部波形感知，并不会锁死跨通道亚毫秒级绝对相位。一旦各麦分别经过独立量化与声码器重建，通道间相位立刻出现随机抖动，原本精确对消的干扰波束便四散泄漏，甚至把目标人声自己相消。

#### 第二步：极小手算玩具例（4 麦均匀线阵）

考虑一根经典 $M_{\mathrm{mic}} = 4$ 支麦克风的均匀线性阵列（ULA），阵元间距 $d = 0.04\ \mathrm{m}$，声速 $c = 343.0\ \mathrm{m/s}$，工作频率 $f = 2{,}000\ \mathrm{Hz}$（半波长 $\lambda/2 = 0.08575\ \mathrm{m} > d$，无空间栅瓣混叠）。设阵元坐标为 $x_m = m d$（$m = 0, 1, 2, 3$），远场平面波到达角 $\theta = 0^\circ$ 为法线正前方，$\theta > 0^\circ$ 偏向右侧：

- 目标说话人位于正前方 $\theta_s = 0^\circ$：各麦到达时延均为 $0$，导向矢量 $\mathbf{a}_s = [1, 1, 1, 1]^\top$。
- 强旁向干扰位于 $\theta_i = +45^\circ$：相邻阵元时延差 $\Delta\tau_i = \frac{0.04 \sin 45^\circ}{343} \approx 8.246 \times 10^{-5}\ \mathrm{s}$，对应相邻相位差 $\Delta\varphi_i = 2\pi \cdot 2000 \cdot \Delta\tau_i \approx 1.036\ \mathrm{rad}$（约 $59.37^\circ$），导向矢量 $\mathbf{a}_i = [1, e^{-\mathrm{j}1.036}, e^{-\mathrm{j}2.073}, e^{-\mathrm{j}3.109}]^\top$。
- 设目标功率 $\sigma_s^2 = 1$、干扰功率 $\sigma_i^2 = 1$（输入信干比 $\mathrm{SIR}_{\mathrm{in}} = 0\ \mathrm{dB}$）、各麦独立白噪声 $\sigma_n^2 = 0.01$（输入信噪比 $20\ \mathrm{dB}$）。

此时单麦（Mic 0）输入信干噪比 $\mathrm{SINR}_0 = 10\log_{10}\frac{1}{1 + 0.01} = \mathbf{-0.043\ \mathrm{dB}}$。

延迟求和波束（DSB）取等权重 $\mathbf{w}_{\mathrm{DSB}} = \frac{1}{4}[1,1,1,1]^\top$，它对目标保持 $|\mathbf{w}_{\mathrm{DSB}}^H \mathbf{a}_s| = 1$，而对 $+45^\circ$ 干扰的响应幅值平方约为 $0.1959$（仅衰减 `-7.080 dB`），输出 SINR 仅升至 `7.025 dB`。

#### 第三步：零跳步推导与独立通道相位抖动坍塌

对远场窄带 STFT 频点 $f$，4 麦观测矢量模型为：

$$\mathbf{x}[k, \ell] = \mathbf{a}_s(f)\,S[k, \ell] + \mathbf{a}_i(f)\,I[k, \ell] + \mathbf{n}[k, \ell] \tag{14-1}$$

其中干扰加噪声空间协方差矩阵为 $\mathbf{R}_n = \sigma_i^2 \mathbf{a}_i \mathbf{a}_i^H + \sigma_n^2 \mathbf{I}_{M_{\mathrm{mic}}}$。最小方差无失真响应（MVDR）波束形成器在满足目标方向**严格无失真约束** $\mathbf{w}^H \mathbf{a}_s = 1$ 的前提下，最小化输出干扰与噪声总功率 $\mathbf{w}^H \mathbf{R}_n \mathbf{w}$。

构造拉格朗日函数 $\mathcal{J}(\mathbf{w}, \lambda) = \mathbf{w}^H \mathbf{R}_n \mathbf{w} - \lambda(\mathbf{w}^H \mathbf{a}_s - 1)$，对 $\mathbf{w}^*$ 求 Wirtinger 梯度并令其为零：

$$\begin{aligned}
\nabla_{\mathbf{w}^*}\mathcal{J} &= \mathbf{R}_n \mathbf{w} - \lambda \mathbf{a}_s = \mathbf{0} \implies \mathbf{w} = \lambda \mathbf{R}_n^{-1} \mathbf{a}_s, \\
\mathbf{w}^H \mathbf{a}_s &= 1 \implies \lambda^* (\mathbf{a}_s^H \mathbf{R}_n^{-1} \mathbf{a}_s) = 1 \implies \lambda = \frac{1}{\mathbf{a}_s^H \mathbf{R}_n^{-1} \mathbf{a}_s}, \\
\mathbf{w}_{\mathrm{MVDR}} &= \frac{\mathbf{R}_n^{-1} \mathbf{a}_s}{\mathbf{a}_s^H \mathbf{R}_n^{-1} \mathbf{a}_s}.
\end{aligned} \tag{14-2}$$

由于 $\mathbf{w}_{\mathrm{MVDR}}$ 在每个频点仅作用于线性复数加权且恒满足 $\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_s = 1$，目标说话人的相位与频谱包络被原封不动地传递到下游语音大模型，而干扰被精确钉死在零陷中。在实验 `E14-01` 中，MVDR 在目标处保持精确 `1.0000` 幅度无失真，将 $+45^\circ$ 干扰深度压制至 **`-57.254 dB`**，输出 SINR 跃升至 **`25.076 dB`**（相对原始单麦净增 `+25.119 dB`，相对 DSB 净增 `+18.051 dB`）。

现在检验反例：如果先对 4 支麦克风分别执行独立神经音频编解码，各通道在频点 $f$ 引入独立相位量化与声码器重建抖动 $\Delta\phi_m \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$，等效导向矢量变为 $\tilde{\mathbf{a}}_s = \mathbf{a}_s \odot e^{\mathrm{j}\Delta\boldsymbol{\phi}}$ 与 $\tilde{\mathbf{a}}_i = \mathbf{a}_i \odot e^{\mathrm{j}\Delta\boldsymbol{\phi}}$。此时原本精确对消的干扰内积满足：

$$\mathbb{E}\!\left[\bigl|\mathbf{w}_{\mathrm{MVDR}}^H \tilde{\mathbf{a}}_i\bigr|^2\right] = \left|\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_i\right|^2 \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi) + \bigl(1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)\bigr)\,\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2 \tag{14-3}$$

其中 $\operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi) = \frac{\sin\sigma_\phi}{\sigma_\phi}$。式 `(14-3)` 清晰地揭示了相位失配的两重惩罚：第一项按 $\operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$ 衰减原本的精确零陷，第二项则按 $1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$ 把整个干扰能量乘以波束权重范数平方 $\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2$ 直接灌入输出端。

**退化极限自检**：当编解码绝对保相（$\sigma_\phi \to 0$）时，$\operatorname{sinc}_{\mathrm{rad}}(0) = 1$，第二项归零，完整恢复 `-57.254 dB` 零陷；当独立声码器彻底打乱绝对相位（$\sigma_\phi \to \pi$）时，$\operatorname{sinc}_{\mathrm{rad}}(\pi) = 0$，零陷彻底消失，空间滤波器退化为只按权重范数泄露能量的无方向混合器。

在实验 `E14-02` 的 300 次蒙特卡洛相位抖动扫描中，这一物理定律得到了精确复现：

| 独立通道编解码相位抖动 $\sigma_\phi$ | MVDR 目标平均幅值 $\mathbb{E}[\lvert\mathbf{w}^H\tilde{\mathbf{a}}_s\rvert]$ | 干扰零陷泄漏均值（dB） | 输出平均 SINR（dB） | 相对相干 PCM 的 SINR 损失（dB） |
|---:|---:|---:|---:|---:|
| **`0°`（先波束，后编码）** | **`1.0000`** | **`-57.254`** | **`25.076`** | `0.000` |
| `15°`（轻度相位抖动） | `0.9923` | `-23.545` | `20.556` | `-4.520` |
| `30°`（中度编解码失真） | `0.9642` | `-18.719` | `16.845` | `-8.231` |
| `60°`（典型神经声码器） | `0.8598` | `-12.377` | `10.355` | **`-14.721`** |
| `90°`（低码率独立 RVQ） | `0.7201` | `-9.674` | `5.823` | **`-19.253`** |

哪怕仅有 `15°` 的微小跨通道相位抖动，干扰零陷便瞬间从 `-57.25 dB` 抬升至 `-23.55 dB`；当抖动达到 `60°` 时，MVDR 输出 SINR 暴跌 **`14.721 dB`**，且目标说话人自身也被相消近 `14%`。因此，多麦前端必须遵循刚性级联律：**相干多麦原始 PCM → AEC → WPE → 线性 MVDR/空域提取 → 神经音频编解码器 / 全模态大模型**。

#### 第四步与第五步：架构图示导读与本节失效边界

![图130 麦克风阵列物理前端（AEC/WPE/MVDR）到神经编解码与全模态大模型的系统衔接图](../figures/fig130_concept_array_to_omni_bridge.png)

观察 **图 130** 的全链路信号流，可以一眼看清三条核心边界：左侧物理域严格运行在采样时钟同步、相位相干的多通道 PCM 与复数 STFT 域内；中间衔接层负责控制非线性伪影（通过线性无失真滤波或观测回混）；右侧则进入第 3～4 章的低帧率离散 token 或连续音频编码器世界。

> **本节失效边界**：当多支麦克风采用各自独立的廉价晶振且存在 `>50 ppm` 未补偿采样率频偏（SRO），或麦克风阵列在高频超越半波长间距（$d > \lambda/2$）引发空间栅瓣混叠时，即使尚未经过神经编解码器，跨通道相位相干性也会在数百毫秒内漂移失效，必须先执行姊妹书第 10 章的在线 SRO 重采样补偿并限制高频阵列孔径。

<a name="sec-14-1-3"></a>

### 14.1.3 SE-ASR 失配悖论：Iwamoto 正交投影分解（OPD）与观测回混（OA）

多麦阵列并非总能配备；在手机、耳机或单麦录音场景中，工程师常在 Whisper 或语音大模型前端串联 Conv-TasNet（`arXiv:1809.07454`）、Demucs 或 DeepFilterNet3（`arXiv:2305.08227`）等单通道神经降噪模型。然而学术界与工业界反复撞上一堵令人费解的墙——**SE-ASR 失配悖论（SE-ASR Mismatch）**：单通道神经增强明明把主观听感和客观 PESQ / SI-SDR 提高了许多分贝，下游 ASR 或 Speech LLM 的词错率（WER）却不降反升。

Iwamoto 等人（Interspeech 2022，`arXiv:2201.06685`）提出的**正交投影分解（Orthogonal Projection-Based Decomposition, OPD）**与 Ochiai 等人（2024，`arXiv:2404.14860`）进一步发展的**伪影加权信噪失真比（AB-SDR）**，用极其干净的线性代数揭开了这一悖论的数学真相。

#### 第一步：物理与几何直觉

原始带噪语音 $\mathbf{y} = \mathbf{s} + \mathbf{n}$ 虽然吵杂，但里面的误差全部落在“干净语音与原始背景噪声”张成的二维物理子空间之内。经过大规模多条件噪声数据预训练的现代语音编码器（如 Whisper、WavLM 与 Qwen-AuT），对背景平稳噪声具有很强的容忍力。然而，单通道非线性时频掩码在强压低信噪比频点时，会雕凿出大量原始自然界从未出现过的**非线性处理伪影**——音乐噪声孤立谱峰、清辅音擦音孔洞与相位扭曲。这些伪影落在信号与噪声子空间的**正交补空间**里，对大模型来说属于陌生的分布外（OOD）畸变，对词错率的杀伤力远高于残余平稳噪声。

#### 第二步：极小 3D 手算玩具例（含非正交语音与噪声）

设干净语音矢量 $\mathbf{s} = [1.0, 0.0, 0.0]^\top$，噪声矢量 $\mathbf{n} = [0.2, 1.0, 0.0]^\top$；此处特意令内积 $\mathbf{s}^\top \mathbf{n} = 0.2 \ne 0$，以检验有限长非正交样本。设某非线性单麦增强器输出 $\hat{\mathbf{s}} = 0.8\mathbf{s} + 0.25\mathbf{n} + [0, 0, 0.4]^\top = [0.85, 0.25, 0.40]^\top$：

1. 将 $\hat{\mathbf{s}}$ 投影到干净语音方向 $\operatorname{span}\{\mathbf{s}\}$：$\mathbf{s}_{\mathrm{target}} = \frac{\mathbf{s}^\top \hat{\mathbf{s}}}{\|\mathbf{s}\|_2^2}\mathbf{s} = [0.85, 0.0, 0.0]^\top$，功率 $P_t = 0.7225$。
2. 将 $\hat{\mathbf{s}}$ 投影到二维物理子空间 $\operatorname{span}\{\mathbf{s}, \mathbf{n}\}$（即前两维平面）：$\mathbf{p}_{sn} = [0.85, 0.25, 0.0]^\top$。
3. 拆得残余噪声分量 $\mathbf{e}_{\mathrm{noise}} = \mathbf{p}_{sn} - \mathbf{s}_{\mathrm{target}} = [0.0, 0.25, 0.0]^\top$（功率 $P_n = 0.0625$），以及正交伪影分量 $\mathbf{e}_{\mathrm{art}} = \hat{\mathbf{s}} - \mathbf{p}_{sn} = [0.0, 0.0, 0.40]^\top$（功率 $P_a = 0.1600$）。
4. 立即核验三者**严格两两正交**且总能量守恒：$P_t + P_n + P_a = 0.7225 + 0.0625 + 0.1600 = 0.9450 = \|\hat{\mathbf{s}}\|_2^2$。此时标准 $\mathrm{SDR} = 10\log_{10}(0.7225 / 0.2225) = +5.115\ \mathrm{dB}$，但若按 Ochiai 等人的伪影惩罚系数 $\lambda_{\mathrm{art}} = 10$ 计算 $\mathrm{AB\text{-}SDR}$，则暴跌至 $10\log_{10}\frac{0.7225}{0.0625 + 10 \times 0.1600} = \mathbf{-3.619\ \mathrm{dB}}$。

#### 第三步：零跳步 OPD 分解与观测回混（OA）单调增 SAR 定理推导

令原始带噪观测为 $\mathbf{y} = \mathbf{s} + \mathbf{n} \in \mathbb{R}^N$，矩阵 $\mathbf{A} = [\mathbf{s}, \mathbf{n}] \in \mathbb{R}^{N \times 2}$ 列满秩。定义一维语音正交投影 $\mathbf{P}_s = \frac{\mathbf{s}\mathbf{s}^\top}{\|\mathbf{s}\|_2^2}$ 与二维物理子空间正交投影 $\mathbf{P}_{sn} = \mathbf{A}(\mathbf{A}^\top \mathbf{A})^{-1}\mathbf{A}^\top$。

由于 $\operatorname{span}\{\mathbf{s}\} \subset \operatorname{col}(\mathbf{A})$，两算子满足复合恒等式 $\mathbf{P}_s \mathbf{P}_{sn} = \mathbf{P}_s$。对任意增强输出 $\hat{\mathbf{s}}$，OPD 正交分解为：

$$\begin{aligned}
\mathbf{s}_{\mathrm{target}} &= \mathbf{P}_s \hat{\mathbf{s}} = \gamma_s \mathbf{s}, \qquad \gamma_s = \frac{\mathbf{s}^\top \hat{\mathbf{s}}}{\|\mathbf{s}\|_2^2}, \\
\mathbf{e}_{\mathrm{noise}} &= (\mathbf{P}_{sn} - \mathbf{P}_s)\,\hat{\mathbf{s}}, \\
\mathbf{e}_{\mathrm{art}} &= (\mathbf{I}_N - \mathbf{P}_{sn})\,\hat{\mathbf{s}}.
\end{aligned} \tag{14-4}$$

三者精确相加还原 $\hat{\mathbf{s}} = \mathbf{s}_{\mathrm{target}} + \mathbf{e}_{\mathrm{noise}} + \mathbf{e}_{\mathrm{art}}$。检验两两内积：

- $\mathbf{s}_{\mathrm{target}}^\top \mathbf{e}_{\mathrm{noise}} = \hat{\mathbf{s}}^\top \mathbf{P}_s (\mathbf{P}_{sn} - \mathbf{P}_s)\hat{\mathbf{s}} = \hat{\mathbf{s}}^\top (\mathbf{P}_s - \mathbf{P}_s)\hat{\mathbf{s}} = 0$；
- $\mathbf{s}_{\mathrm{target}}^\top \mathbf{e}_{\mathrm{art}} = \hat{\mathbf{s}}^\top \mathbf{P}_s(\mathbf{I}_N - \mathbf{P}_{sn})\hat{\mathbf{s}} = 0$，且 $\mathbf{e}_{\mathrm{noise}}^\top \mathbf{e}_{\mathrm{art}} = 0$。

由此即使在有限长非正交样本上，**勾股能量守恒恒精确成立**：

$$\|\hat{\mathbf{s}}\|_2^2 = \|\mathbf{s}_{\mathrm{target}}\|_2^2 + \|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \|\mathbf{e}_{\mathrm{art}}\|_2^2. \tag{14-5}$$

据此定义标准 $\mathrm{SDR}$、残余信噪比 $\mathrm{SNR}_{\mathrm{res}}$、信伪比 $\mathrm{SAR}$、纯目标信伪比 $\mathrm{SAR}_{\mathrm{tgt}}$，以及 Ochiai 等人（`arXiv:2404.14860`）专门对齐 ASR 性能的伪影加权 $\mathrm{AB\text{-}SDR}(\lambda_{\mathrm{art}})$（$\lambda_{\mathrm{art}} > 1$）：

$$\begin{aligned}
\mathrm{SNR}_{\mathrm{res}} &= 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2}, \qquad
\mathrm{SAR}_{\mathrm{tgt}} = 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \\
\mathrm{AB\text{-}SDR}(\lambda_{\mathrm{art}}) &= 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \lambda_{\mathrm{art}}\|\mathbf{e}_{\mathrm{art}}\|_2^2}.
\end{aligned} \tag{14-6}$$

无需重训前端增强模型或后端大模型，Iwamoto 等人提出的**观测回混（Observation Adding, OA）**只做一行零算力线性混合——按权重 $\alpha \in [0, 1]$ 将增强语音 $\hat{\mathbf{s}}$ 与原始带噪观测 $\mathbf{y} = \mathbf{s} + \mathbf{n}$ 相加：

$$\hat{\mathbf{y}}(\alpha) = \alpha\,\hat{\mathbf{s}} + (1 - \alpha)\,\mathbf{y}, \qquad \alpha \in [0, 1]. \tag{14-7}$$

下面零跳步证明为什么这行简单公式能够**单调提升信伪比并挽救下游语音大模型**：

1. 因为原始观测 $\mathbf{y} = \mathbf{s} + \mathbf{n} \in \operatorname{col}(\mathbf{A})$，故 $(\mathbf{I}_N - \mathbf{P}_{sn})\mathbf{y} = \mathbf{0}$——原始带噪波形的非线性伪影严格为零。
2. 对 $\hat{\mathbf{y}}(\alpha)$ 施加伪影投影算子，立即可得伪影矢量严格按 $\alpha$ 线性缩放：

$$\mathbf{e}_{\mathrm{art}}(\alpha) = (\mathbf{I}_N - \mathbf{P}_{sn})\bigl(\alpha\hat{\mathbf{s}} + (1 - \alpha)\mathbf{y}\bigr) = \alpha\,\mathbf{e}_{\mathrm{art}} \implies \|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2 = \alpha^2 \|\mathbf{e}_{\mathrm{art}}\|_2^2. \tag{14-8}$$

3. 同时检验目标语音分量；在近似正交 $\mathbf{s}^\top \mathbf{n} \approx 0$ 条件下，有 $\mathbf{P}_s \mathbf{y} \approx \mathbf{s}$，进而可得：

$$\mathbf{s}_{\mathrm{target}}(\alpha) = \mathbf{P}_s\bigl(\alpha\hat{\mathbf{s}} + (1 - \alpha)\mathbf{y}\bigr) = \bigl(\alpha\gamma_s + (1 - \alpha)\bigr)\,\mathbf{s}. \tag{14-9}$$

4. 将式 `(14-8)` 与式 `(14-9)` 相除，得到目标信伪比的精确闭合解析式：

$$\frac{\|\mathbf{s}_{\mathrm{target}}(\alpha)\|_2^2}{\|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2} = \left(\gamma_s + \frac{1 - \alpha}{\alpha}\right)^{\!2}\,\frac{\|\mathbf{s}\|_2^2}{\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \qquad \alpha \in (0, 1]. \tag{14-10}$$

记原始观测回混比例为 $\omega = 1 - \alpha \in [0, 1]$，其中 $\omega = 0$ 为纯增强、$\omega = 1$ 为原始带噪。当 $\gamma_s > 0$ 且 $\omega$ 从 $0$ 向 $1$ 单调递增（即 $\alpha$ 从 $1$ 向 $0$ 减小）时，$\frac{\omega}{1-\omega} = \frac{1-\alpha}{\alpha}$ 从 $0$ 严格递增至 $+\infty$，因此 **$\mathrm{SAR}_{\mathrm{tgt}}$ 随回混权重 $\omega$ 严格单调上升**。

同时，混回少量原始观测能以温和底噪填平频谱上的非线性零值孔洞，令下游 Whisper 或全模态编码器脱离 OOD 伪影区。

**退化极限与数字复算（`E14-03` 与 `E14-04`）**：

- $\alpha = 1$（$\omega = 0$）：退化为纯增强 $\hat{\mathbf{s}}$，残余噪声最低（`SNR_res = 19.1744 dB`），标准 $\mathrm{SDR} = 11.4455\ \mathrm{dB}$ 比原始带噪（`3.0742 dB`）高出 `+8.37 dB`；但正交伪影令 `AB-SDR`（$\lambda_{\mathrm{art}} = 10$）骤跌 **`-9.3 dB`** 至 **`2.1606 dB`**，反低于原始带噪，ASR 代理词错率随之从 **`17.810%`** 恶化至 **`20.809%`**。
- $\alpha = 0$（$\omega = 1$）：退化为原始带噪观测 $\mathbf{y}$，伪影功率精确归零（`0.0`），但残余噪声保持高位（`WER = 17.810%`）。
- 中间最优混合区间（`E14-04`）：扫描 $\alpha \in [0, 1]$（即回混权重 $\omega = 1 - \alpha$）呈现清晰的 **U 型 WER 曲线**，如下表所示（伪影二次缩放误差最大仅 `1.42e-14`）：

| 增强权重 $\alpha$（回混权重 $\omega = 1-\alpha$） | 标准 SDR（dB） | 残余信噪比 $\mathrm{SNR}_{\mathrm{res}}$（dB） | 目标信伪比 $\mathrm{SAR}_{\mathrm{tgt}}$（dB） | 伪影加权 AB-SDR（dB） | ASR 代理 WER（%） |
|---:|---:|---:|---:|---:|---:|
| `0.0`（$\omega = 1.0$，纯原始带噪） | `3.074` | `3.074` | $+\infty$（无伪影） | `3.074` | `17.810` |
| `0.4`（$\omega = 0.6$，偏保守回混） | `6.205` | `6.358` | `20.806` | `5.026` | `13.173` |
| **`0.5`（$\omega = 0.5$，全局最优 OA）** | `7.171` | `7.482` | `18.771` | **`5.068`** | **`13.094`** |
| `0.6`（$\omega = 0.4$，典型工程甜点） | `8.203` | `8.804` | `17.089` | `4.852` | `13.507` |
| `0.8`（$\omega = 0.2$，轻度回混） | `10.283` | `12.418` | `14.391` | `3.755` | `15.951` |
| `1.0`（$\omega = 0.0$，纯激进 SE） | **`11.446`** | **`19.174`** | `12.248` | `2.161` | **`20.809`**（不如原始） |

对比同场景下线性 MVDR 波束形成（`E14-03`）：MVDR 在保持伪影功率精确为 **`0.0`** 的前提下，将标准 SDR 与 AB-SDR 同步推高至 **`13.030 dB`**。这解释了 CHiME-8 / NOTSOFAR-1（`arXiv:2401.08887`、`2407.16447`）远场会议竞赛的一条铁律：**能用多麦线性空间滤波解决的干扰，优先交给线性前端；必须使用单麦非线性增强时，若后端模型未联合微调，则务必加挂观测回混（OA）或端到端联合训练（如 ESPnet-SE++，`arXiv:2207.09514`）**。

#### 第四步与第五步：图示导读、4 段增强对比试听与失效边界

![图69 SE-ASR 失配悖论：Iwamoto 正交投影分解、观测回混（OA）单调增 SAR 与 U 型 WER 曲线](../figures/fig69_ch14_se_asr_opd_oa.png)

结合 **图 69** 可对照两条核心规律：左图展示非线性单麦 SE 虽将标准 SDR 推升至 `11.4 dB`，但伪影加权 AB-SDR 骤降 `-9.3 dB` 至 `2.2 dB`（反逊于原始带噪 `3.1 dB`）；右图以原始观测回混权重 $\omega = 1 - \alpha$ 为横轴，可见信伪比 SAR 从左到右严格单调递增，同时 ASR WER 在 $\omega^* = 0.5$（$\alpha^* = 0.5$）处取得 U 型谷底 `13.1%`。

读者可佩戴耳机试听下表中的 **4 段确定性双耳增强对比音频**。四段音频共用统一导出增益 `0.7506`（未做逐文件峰值归一化），试听前请先调低音量，重点细听 `ch14_02` 静音段与尾音处刺耳的水泡状音乐噪声孔洞，再对比 `ch14_03` 回混 $40\%$ 原声后听感与信伪比的立竿见影改善：

| 试听音频链接（`3.20 s`，`16 kHz` 双声道，共享增益 `0.7506`） | 左耳有效电平（dBFS） | 右耳有效电平（dBFS） | 听觉现象与 OPD / OA 诊断 |
|---|---:|---:|---|
| [ch14_01_noisy_reverb_input.wav](../codes/chapters/ch14/audio/ch14_01_noisy_reverb_input.wav) | `-15.311` | `-15.514` | 原始带噪混响输入（`+2 dB` 信噪比，房间混响 $T_{60} \approx 0.35\ \mathrm{s}$），背景平稳嘈杂但共振峰连续完整 |
| [ch14_02_aggressive_se_musical_noise.wav](../codes/chapters/ch14/audio/ch14_02_aggressive_se_musical_noise.wav) | `-18.205` | `-18.522` | 激进非线性谱减输出：底噪大幅削弱，但引入明显“金属水泡”音乐噪声与辅音孔洞（目标 $\mathrm{SAR} = 3.31\ \mathrm{dB}$） |
| [ch14_03_observation_adding_balanced.wav](../codes/chapters/ch14/audio/ch14_03_observation_adding_balanced.wav) | `-17.290` | `-17.559` | 观测回混平衡输出（$\alpha = 0.60$）：以温和底噪填补频谱孔洞，目标 $\mathrm{SAR}$ 跃升至 **`8.33 dB`**（净增 **`+5.03 dB`**） |
| [ch14_04_generative_clean_recon.wav](../codes/chapters/ch14/audio/ch14_04_generative_clean_recon.wav) | `-17.329` | `-17.329` | 生成式干净语音流形重建：零残余噪声、零频谱孔洞，体现生成式修复的高自然度上限（详见 `§14.2`） |

> **本节失效边界**：观测回混（OA）假设增强输出与原始观察严格时间对齐且无相位反转（$\gamma_s > 0$）；若非线性前端引入了超过半个样本周期的未对齐群延迟或频带级相位翻转，线性相加会反过来触发梳状抵消与语音失真；此外，在极低信噪比（`SNR < -5 dB`）或高并发强竞争人声干扰下，把原始干扰重新混回也会淹没目标词义，此时需转向空间分离或条件生成式目标提取。

---

<a name="sec-14-2"></a>

## 14.2 生成式语音增强与通用语音修复

当单通道音频同时遭受极低信噪比（`< 0 dB`）、重度混响、削波失真、网络丢包（PLC）、8 kHz 窄带截断与低码率编解码压缩等多重退化时，传统判别式掩码模型会撞上一堵根本的统计墙：**均方误差（MSE / L1）回归在高度不确定区域输出后验条件均值，导致高频共振峰被抹平，语音听起来发闷、机械且充满金属味**。2024～2026 年，语音增强全面步入**生成式语音增强与通用语音修复（Generative SE & Universal Speech Restoration, USR）**时代——借助语音大模型的语言与声学流形先验，直接从退化观测中重新合成清晰自然的干净语音。

<a name="sec-14-2-1"></a>

### 14.2.1 从判别式骨干到生成式修复：技术谱系与任务统一

在迈入生成式语音增强之前，有必要先锚定构成工业 Voice Agent 前端与 URGENT 挑战赛强基线的**六座判别式增强/分离里程碑**。它们依次突破了时域相位耦合、双路径长程依赖、全频带-子带复数谱建模与端侧算力压缩四道关口：

| 判别式骨干与核验出处 | 核心架构机制 | 开源资源与许可 | 工程定位与关键里程碑 |
|---|---|---|---|
| **Conv-TasNet**（`arXiv:1809.07454`） | 可学习超短编码器 + 扩张 TCN 时域掩码 | `speechbrain/speechbrain`（Apache-2.0） | 打破传统 STFT 幅度掩码相位失配上限的时域端到端奠基架构 |
| **SepFormer**（`arXiv:2010.13154`） | 块内/块间双路径纯 Transformer（无 RNN） | `speechbrain/speechbrain`（Apache-2.0） | 将长程自注意力引入单通道盲语音分离的经典双路径标杆 |
| **TF-GridNet**（`arXiv:2211.12433`） | 复数时频全带 + 子带交替双向扫描与跨帧注意力 | `espnet/espnet`（Apache-2.0） | 单/多通道增强、去混响与 URGENT 挑战赛的长期判别式 SOTA 强基线 |
| **BSRNN**（`2212.00406` / `2209.15174`） | 感知非均匀子带切分 + 频带/时间交替 RNN | `wenet-e2e/wesep` 等开源实现 | 广泛落地的 `48 kHz` 全频带语音增强与音乐分轨工程骨干 |
| **MossFormer2**（`arXiv:2312.11825`） | 门控单头 Transformer + 无 RNN 扩张 FSMN 混合 | `modelscope/ClearerVoice-Studio`（**Apache-2.0**） | `ClearerVoice-Studio` 统一工业套件的核心骨干，一站覆盖 SE/SS/SR/AV-TSE |
| **TIGER**（`arXiv:2410.01469`，ICLR 2025） | 频带压缩 + 多尺度选择性注意力（F-T 交错重建） | `JusperLee/TIGER`（**MIT** 代码 / **Apache-2.0** 权重） | 参数与 MACs 较 TF-GridNet 锐减 **`94–95%`**，并提出混响噪声基准 **EchoSet** |

然而，当退化叠加至负信噪比、重度混响与窄带截断时，判别式回归受限于条件均值模糊。生成式语音增强与修复由此分化为三条互补的技术路线：

1. **连续扩散与流匹配修复路线**：早期由 **VoiceFixer**（`arXiv:2109.13731`、`2204.05841`）以 ResUNet 接神经声码器打通多退化修复；随后 **SGMSE+**（`arXiv:2208.05830`，`sp-uhh/sgmse`，**MIT**）在复数 STFT 上建立分数匹配 SDE 扩散增强范式，**StoRM**（`arXiv:2212.11851`，`sp-uhh/storm`，**MIT**）进一步以“判别预测 + 随机扩散再生”显著提速。在此基础上，**AudioSR**（`arXiv:2309.07314`）将潜扩散推至 `48 kHz` 全带超分，**SpeechFlow**（`arXiv:2310.16338`，ICML 2024）以 6 万小时无转写语音掩码流匹配预训练统一 SE、SS 与零样本 TTS，**FlowSE**（`arXiv:2505.19476`、`2508.06840`）则用 OT-CFM（第 0 章 `§0.5.1`）实现高保真少步连续增强。
2. **掩码生成语言模型（Masked Generative LM）路线**：为兼顾语音先验与并行低延迟解码，**MaskSR**（`arXiv:2406.02092`）在离散声学编解码 token 上执行迭代非自回归掩码去噪，一次性修复噪声、混响、带宽与编解码损伤；**AnyEnhance**（`arXiv:2501.15417`）进一步引入上下文音色提示（prompt-guidance）与自评判（self-critic）迭代精修，实现跨语音与歌声的免微调通用修复；**Metis**（`arXiv:2502.03128`）则把语音增强、目标提取与 TTS、声音转换统一纳入同一掩码生成语音基础模型中。
3. **离散/混合语音语言模型路线**：把语音增强直接表述为“带噪表征 $\to$ 干净语音 token”的条件语言建模，涵盖开创性工作 **SELM**、采用离散神经编解码 token 与 df-Conformer 以更好保留音色与内容的 **Genhancer**（Yang 等，Interspeech 2024）、目标说话人提取延伸 **TSELM**（`arXiv:2409.07841`）与 **LauraTSE**（`arXiv:2504.07402`）、两阶段分层解决音色漂移的 **GenSE**（`arXiv:2502.02942`），以及五大标志性旗舰架构 **LLaSE-G1**、**Miipher-2**、**UniSE** 与 **UniPASE**。

下表汇总了生成式语音增强与修复的关键模型谱系，突出输入表征、输出载体与任务泛化能力的核心差异：

| 模型名称 | 年份与核验出处 | 输入表征 $\to$ 输出载体 | 生成范式与核心机制 | 支持修复任务 |
|---|---|---|---|---|
| **SGMSE+ / StoRM** | 2023，`2208.05830` / `2212.11851` | 复数 STFT $\to$ 复数 STFT（`sp-uhh/sgmse`，**MIT**） | 复数谱分数 SDE 扩散 / 判别-生成随机再生 | 连续域去噪与去混响 |
| **SpeechFlow** | 2024，`arXiv:2310.16338` | 掩码梅尔谱 $\to$ 连续梅尔谱（60k h 无标注预训练） | 生成式掩码流匹配预训练 + 任务微调 | 统一 SE、SS 与零样本 TTS |
| **SELM / Genhancer** | 2024，`2312.09747` / Interspeech 2024 | WavLM $k$-means（SELM）或编解码 token（Genhancer） | 离散语音 token 条件语言建模（Genhancer 提升音色保真） | 单通道生成式去噪与修复 |
| **MaskSR** | 2024，`arXiv:2406.02092` | 带噪梅尔/特征 $\to$ 离散声学编解码 token | 并行掩码迭代反掩蔽，绕开自回归慢解码 | 去噪、去混响、BWE、编解码修复 |
| **AnyEnhance** | 2025，`arXiv:2501.15417` | 退化音频 + 音色提示 $\to$ 离散编解码 token | 提示引导掩码 LM + 自评判（self-critic）精修 | 去噪、去混响、去削波、BWE、TSE（含歌声） |
| **GenSE** | 2025，`arXiv:2502.02942` | 带噪特征 $\to$ 语义 token（XLSR）$\to$ SimCodec token | 分层两阶段 LM + token 链提示（缓解音色漂移） | 保音色生成式语音增强 |
| **LLaSE-G1** | 2025，`arXiv:2503.00493` | **连续 WavLM 特征** $\to$ 离散 **X-Codec2** token | LLaMA 骨干 + 双通道输入输出，**无需任务 ID** | **SE、TSE、PLC、AEC、SS 五合一** |
| **Miipher-2** | 2025，`arXiv:2505.04457` | 冻结 300 语种 **USM** 特征 $\to$ WaveFit 声码器 | 并行轻量适配器，免条件超高速（**`RTF ≈ 0.0078`**） | 百万小时级多语种预训练语料清洗 |
| **FlowSE** | 2025，`2505.19476` / `2508.06840` | 连续频谱/潜特征 $\to$ 连续干净频谱/潜变量 | 最优传输条件流匹配（OT-CFM）常微分方程积分 | 高保真少步连续生成式增强 |
| **UniSE** | 2025，`arXiv:2510.20441` | **连续 WavLM 特征** $\to$ **BiCodec** token | 无提示解码器自回归 LM + **渐进式强化学习** | 通用修复（SR）、目标提取（TSE）、分离（SS） |
| **UniPASE** | 2026，`arXiv:2604.14606` | 多采样率连续特征 $\to$ 保真生成重建 | 低幻觉通用生成式增强（URGENT 2026 客观第一） | 多采样率、多退化低幻觉通用增强 |

> **跨章桥接：从语音增强/分离到开放词汇多模态提示分离（→ [第 8 章 §8.4](08_music-sfx-av-generation.md#sec-8-4)）**：本节聚焦语音恢复与说话人级提取；当场景扩展至任意通用声音事件、音乐乐器与视频目标的开放指令分离时，技术主线由判别式文本查询 **AudioSep**（`arXiv:2308.05037`）与支持**正负向多模态文本/音频提示**的 **CLAPSep**（`arXiv:2402.17455`）自然衔接至支持文本、视觉掩码与时间跨度三模态提示的 **Meta SAM Audio**（`arXiv:2512.18099`），其双轨能量守恒与 16 步中点 ODE 深度解剖归口[第 8 章 §8.4](08_music-sfx-av-generation.md#sec-8-4)。

<a name="sec-14-2-2"></a>

### 14.2.2 五大旗舰架构解剖：SELM、LLaSE-G1、UniSE、Miipher-2 与 UniPASE

这五款模型分别代表了生成式增强从“概念验证”走向“大一统低幻觉生产系统”的五块里程碑，值得逐一解剖其设计取舍。

#### 1. SELM（`arXiv:2312.09747`，ICASSP 2024）：离散 token 增强的奠基与局限

**SELM**（全称基于离散 token 与语言模型的语音增强）首次提出用三阶段离散语言模型取代传统掩码网络：第一阶段用自监督编码器 WavLM 提取帧特征并经 $k$-means 聚类为离散带噪 token 序列 $\tilde{\mathbf{c}}$；第二阶段训练语言模型预测对应的干净 token 序列 $\hat{\mathbf{c}} = \arg\max_{\mathbf{c}} P_\theta(\mathbf{c} \mid \tilde{\mathbf{c}})$；第三阶段经由 detokenizer 与 HiFi-GAN 合成干净波形。

SELM 证明了 token 级语言建模可以彻底消除残余背景噪声并合成悦耳的人声，但也同时暴露了纯离散输入路线的两大硬伤：第一，前端 $k$-means 硬量化在噪声环境下直接丢弃了说话人细腻音色与连续声学置信度，导致重建人声容易出现**说话人身份漂移**；第二，低信噪比下错误硬 token 会诱发后端语言模型自由发挥，产生**音素级幻觉**。

#### 2. LLaSE-G1（`arXiv:2503.00493`，ASLP-Lab）：连续输入消除声学不一致，双通道统一五大任务

为根治 SELM 离散输入的声学失真与单任务局限，**LLaSE-G1**（官方仓 `ASLP-lab/LLaSE-G1`，Apache-2.0 代码）做出两项关键架构革新。首先，它放弃把带噪音频硬量化为离散 token，而是直接将**连续 WavLM 特征**送入 LLaMA 语言模型骨干，仅在输出端预测单码本 **X-Codec2**（见第 3 章）的干净离散语音 token。工程部署须留意传递许可陷阱：尽管代码仓采用 Apache-2.0，其上游 X-Codec2 权重附带 **CC-BY-NC-4.0** 非商用限制，商用落地需替换为合规声学编解码器。这种“连续入、离散出”的非对称设计既保留了输入端微弱的声学细节与说话人音色，又保住了输出端生成式流形先验的干净听感。

其次，LLaSE-G1 引入了极简的**双通道统一输入输出接口（Dual-Channel I/O）**，完全取消了人工任务 ID 提示符：在常规去噪（SE）或丢包隐藏（PLC）任务中，第二参考通道置零；在目标说话人提取（TSE）中，第二通道传入目标注册语音；在声学回声消除（AEC）中，第二通道传入远端扬声器参考信号；而在双人语音分离（SS）中，双输出通道同步生成两位说话人。单一模型无需切换任务标签，就能在测试时展现跨任务的涌现泛化能力。

#### 3. UniSE（`arXiv:2510.20441`，阿里巴巴）：无提示自回归统一与渐进式强化学习

**UniSE** 在连续 WavLM 特征输入与 **BiCodec** 离散输出的基础上，进一步用单一无提示（prompt-free）解码器自回归语言模型统一了语音修复（SR）、目标说话人提取（TSE）与语音分离（SS）。更有启发意义的是它的后训练策略：纯最大似然交叉熵训练往往无法直接对齐人耳主观听感与说话人相似度，因此 UniSE 引入了**渐进式强化学习（Progressive RL）**微调（关于音频强化学习的数学推导归口第 11 章 `§11.4` 与附录 C `§21.1`），把感知质量与内容保真直接转化为序列级优化信号，显著缩小了自回归增强与真人盲听偏好的差距。

#### 4. Miipher-2（`arXiv:2505.04457`，Google DeepMind）：面向百万小时语料清洗的超高速工业引擎

前面三款模型主要面向实时交互或推理增强，而全模态大模型训练中还有一个同等庞大的需求：**在预训练之前，如何把从互联网抓回来的百万小时野生带噪多语语音洗干净，同时不拖垮 GPU 预算**。Google DeepMind 的 **Miipher-2** 正是为此打造的工业级引擎。

Miipher-2 冻结了一个覆盖 **300 余种语言**的通用语音模型（USM）作为特征提取器，仅在各层之间插入轻量**并行适配器（Parallel Adapters）**，将退化特征直接映射为干净表征，再交给高速非自回归声码器 **WaveFit** 还原波形。它完全不需要说话人文本或注册音频作为条件提示，单卡实测实时因子低至 **`RTF ≈ 0.0078`**（即处理速度约为实时的 `128×`）。

在实验 `E14-06` 中，我们核算了清洗 **`1,000,000` 小时**多语预训练语料的真实算力账本：
- 若使用 `RTF = 0.15` 的自回归离散语音大模型增强器，累计需消耗 `150,000` 加速器小时，即便动用 `64` 张加速卡并行满载，也需要整整 **`97.66` 天**（超过三个月）；
- 改用 `RTF = 0.0078` 的 **Miipher-2**，总消耗骤降至 **`7,800` 加速器小时**，`64` 卡集群仅需 **`5.08` 天**即可全部洗完，实现 **`19.23×`** 的端到端吞吐跃升。

#### 5. UniPASE（`arXiv:2604.14606`，南京大学）：直面多采样率与低幻觉挑战

面对生成式增强在严苛场景下容易编造音素的顽疾，2026 年 4 月发布的 **UniPASE** 专门聚焦高保真、跨采样率通用性与低幻觉生成，并在 ICASSP 2026 URGENT 挑战赛的客观综合指标上斩获第一名。它证明生成式增强无需在“听感自然”和“词义忠实”之间做非此即彼的牺牲——关键在于以连续声学证据锚定生成轨迹，抑制语言先验在低信噪比下的越界接管。

<a name="sec-14-2-3"></a>

### 14.2.3 低信噪比音素幻觉边界与 URGENT 指标—感知裂谷

生成式语音增强绝非无条件银弹。为了让学生和工程师看清它的真实风险边界，我们用零 GPU 实验 `E14-05` 构建了一个严格可控的声学—语言解码模型：设定 $V = 8$ 个单位球面上的干净音素原型 $\mathbf{c}_k \in \mathbb{R}^4$，以及带强二元语法转移偏好的语音语言模型先验 $\mathbf{T}_{\mathrm{LM}}$。测试语句混入 $35\%$ 偏离高频习惯的“专有名词或数字”跳转，并在 $\mathrm{SNR} \in \{-10, -5, 0, +5, +10\}\ \mathrm{dB}$ 下横向对比三条路线：

1. **判别式 MMSE 收缩掩码**：$\hat{\mathbf{z}}_t = \frac{\mathrm{SNR}}{\mathrm{SNR} + 1}\tilde{\mathbf{z}}_t$；
2. **纯离散输入 SELM 风格 LM**：先把带噪特征硬量化为最近原型 $\tilde{y}_t = \arg\min_k \|\tilde{\mathbf{z}}_t - \mathbf{c}_k\|_2$，丢失连续距离置信度，再经强语言模型先验做 Viterbi 序列解码；
3. **连续输入 LLaSE-G1 / UniPASE 风格混合 LM**：保留完整连续高斯对数似然 $-\frac{1}{2\sigma_n^2}\|\tilde{\mathbf{z}}_t - \mathbf{c}_k\|_2^2$，并施加受控置信度语言权重。

实验 `E14-05` 的定量扫描结果揭示出生成式增强最核心的两大物理现象：

| 输入信噪比 SNR | 判别式离流形 MSE（$\downarrow$） | 判别式重建 MSE（$\downarrow$） | 判别式音素错误率（%） | 离散输入 SELM 音素错误率（%） | 离散输入 SELM 幻觉率（%） | 连续混合输入音素错误率（%） | 连续混合输入幻觉率（%） | 生成式离流形 MSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`-10 dB`** | `0.1638` | `0.2322` | `74.79` | `81.46` | **`58.78`** | `72.29` | **`28.56`** | **`0.0000`** |
| **`-5 dB`** | **`0.1271`** | `0.1851` | `53.96` | `71.15` | **`48.22`** | `50.42` | **`15.11`** | **`0.0000`** |
| `0 dB` | `0.0981` | `0.1262` | `29.27` | `48.96` | `31.44` | `25.42` | `4.00` | `0.0000` |
| `+5 dB` | `0.0563` | `0.0577` | `2.92` | `26.77` | `19.11` | **`2.60`** | **`0.00`** | `0.0000` |
| `+10 dB` | `0.0230` | `0.0230` | `0.00` | `19.38` | `14.89` | **`0.00`** | **`0.00`** | `0.0000` |

读懂这张表就读懂了生成式语音增强的全部危险与解法：

- **流形保真 vs. 重建失真与幻觉悬崖**：两类生成式模型到最近干净原型的离流形 MSE 恒为精确 `0.0000`（对比 `-5 dB` 下判别式离流形 MSE 为 **`0.1271`**）——无论噪音多大，输出的都是清晰饱满的干净人声。但若直接对干净目标计算重建 MSE，`-5 dB` 下判别式仅 **`0.1851`**，而离散 SELM 与连续混合分别为 **`0.3917`** 与 **`0.2495`**；更致命的是，硬量化离散输入 SELM 在 `-5 dB` 下有高达 **`48.22%`** 的位置被语言先验接管，编造出发音流利却词义完全错误的替代音素。
- **连续输入是第一道止损墙**：改用连续声学似然（LLaSE-G1 / UniPASE 思路）后，`-5 dB` 处的幻觉率从 `48.22%` 锐减超过三倍至 **`15.11%`**，在 `+5 dB` 时直接清零（`0.00%`），同时错误率（`2.60%`）还优于判别式基线（`2.92%`）。

这一机制也精准呼应了 **URGENT 2024～2026 通用语音增强挑战赛**揭示的**指标与感知大裂谷**。该系列赛事历经 NeurIPS 2024（`arXiv:2506.01611`）、Interspeech 2025（`arXiv:2505.23212`）与 ICASSP 2026（`arXiv:2601.13531`），首次把噪声、混响、削波、丢包、编解码失真与带宽扩展叠加在同一样本上，并在 2025 年实证发现：

- **波形级侵入式指标（PESQ、SI-SDR、STOI）由判别式与混合模型霸榜**，因为生成式模型重新合成的语音相位与微秒级共振峰对齐未必逐采样贴合原始参考波形，在逐点减法的 SI-SDR 上天然吃亏；
- **真人主观盲听偏好却压倒性地倾向生成式与混合模型**，因为人类听众更反感判别式模型的发闷感与残余金属伪影。在实验 `E14-06` 的六系统 URGENT 风格对照面板中，SI-SDR 与人类主观评分之间的 Spearman 秩相关甚至跌至负值 **`-0.4857`**。

严格对照全书四条音频评测红线（第 13 章）：评价生成式语音增强模型，既不可只凭 SI-SDR 抹杀生成式系统的听感突破，也不可只凭无参考代理分（DNSMOS、UTMOS）放行高幻觉模型——**必须把内容保真指标（同归一化口径下游 WER / 音素错误率）、说话人相似度（区分 `SIM-o` 与 `SIM-r`）与同组盲听测试三线并查**。在法庭取证、医疗问诊、金融报数与严格逐字转写场景中，不应未经保真门控而直接部署无约束生成式增强模型。

---

<a name="sec-14-3"></a>

## 14.3 空间音频语言模型、一阶全景声（FOA/AmbiX）与单麦微结构传感

人类活在三维声学空间里，闭上眼睛也能听出左边有人叫自己、身后有救护车靠近、头顶空调在嗡鸣。然而绝大多数主流音频与全模态大模型（从 Whisper、Audio Flamingo 到 Qwen2-Audio）在音频入口处都会执行一步看似无害的预处理——**将多通道音频强制混缩为单声道**。这一行代码在瞬间抹去了全部三维空间几何。本节从双耳听觉物理与一阶全景声（FOA）出发，定量证明单声道混缩为何造成不可逆的空间坍缩，并梳理 2024～2026 年空间音频大模型的完整谱系与单麦微结构突破。

<a name="sec-14-3-1"></a>

### 14.3.1 双耳线索混淆锥 vs. 一阶全景声（FOA / AmbiX）五步推导

人类双耳定位三维声源依赖三条物理线索（详见姊妹书第 2 章与第 14 章）：

1. **双耳时间差（ITD）**：低频（`< 1.5 kHz`）占主导。按经典 Woodworth 球头衍射模型，取头半径 $a_{\mathrm{head}} \approx 0.0875\ \mathrm{m}$ 与声速 $c = 343\ \mathrm{m/s}$，方位角 $\phi$（$0^\circ$ 正前、$+90^\circ$ 正左）对应的横向角为 $\alpha_{\mathrm{lat}} = \arcsin(\sin\phi) \in [-\pi/2, +\pi/2]$，ITD 为：

$$\tau_{\mathrm{ITD}}(\phi) = \frac{a_{\mathrm{head}}}{c}\bigl(\alpha_{\mathrm{lat}} + \sin\alpha_{\mathrm{lat}}\bigr). \tag{14-11}$$

2. **双耳声级差（ILD）**：高频（`> 1.5 kHz`）因头颅衍射遮蔽占主导，声源越偏向一侧，对侧耳高频能量衰减越深（通常可达 `6～15 dB`）。
3. **头部相关传递函数（HRTF）耳廓谱凹口与 SOFA 容器标准**：外耳廓与肩部褶皱产生依赖仰角与前后的高频共振凹口，用于分辨上下高度与前后方向。在工程交换层面，音频工程学会 **SOFA 2.1 / AES69-2022** 标准以自描述 NetCDF-4 容器统一封装 HRTF、双耳房间脉冲响应（BRIR）、连续球谐指向性与多输入多输出（MIMO）空间 RIR，为 FOA 双耳解码与 XR 渲染引擎提供跨平台互操作接口。

然而双耳 ITD 与球头 ILD 天生存在一条几何盲区——**混淆锥（Cone of Confusion）**。把左前 $\phi = +45^\circ$ 与左后 $\phi = +135^\circ$ 代入式 `(14-11)`（对应实验 `E14-09`）：两者具有完全相同的 $\sin\phi = \frac{\sqrt{2}}{2}$，算出完全相等的 $\tau_{\mathrm{ITD}} = \mathbf{+0.3807\ \mathrm{ms}}$（差值精确为 `0.0000 ms`）。如果双耳模型缺少精准匹配听者耳廓的个体化 HRTF 或头部微小转动，就极易发生“把身后声音听成身前”的前后反转。

为了给全模态大模型提供一种**设备无关、无个体耳廓失配、且单帧即可覆盖全三维球面**的空间表征，工业界与空间音频大模型普遍采用 **AmbiX（ACN 通道序 + SN3D 归一化）标准的一阶全景声（First-Order Ambisonics, FOA）**。下面严格按五步展开协议剖析其数学机制。

#### 第一步：物理与几何直觉

一阶全景声用 4 条共点同步通道完整记录空间中某一点的声场：一条全向声压通道 $W_{\mathrm{FOA}}$（如同把一支无方向球形话筒放在原点），以及三条互相正交的“8 字形”质点振速梯度通道 $(X, Y, Z)$，分别指向正前、正左与正上。就像风标同时记录气压波动和三维风速矢量一样，把声压与三维振速做共轭乘积并取实部，便得到空间能流的方向箭头——**有功声强矢量**，直接指向声源的三维来波方向。

> **全局符号防冲突提醒（`N3` / `N6`）**：全书使用带下标的 **$W_{\mathrm{FOA}}$** 表示一阶全景声全向声压通道，不使用裸矩阵符号 $\mathbf{W}$（保留给神经网络投影权重矩阵）或文本 token $w_i$；本节采用粗体 $\mathbf{u}, \mathbf{v}, \mathbf{I}_a$ 表示三维空间物理矢量，与[附录 C §21.4](21_appendix-advanced-math.md#sec-21-4) 中的箭头记号 $\vec{u}, \vec{V}, \vec{I}_a$ 一一对应。

#### 第二步：极小手算玩具例（AmbiX 编码与 3D 来波还原）

设定三维右手坐标系：正前为 $+x$（$\phi = 0^\circ$），正左为 $+y$（$\phi = +90^\circ$），正上为 $+z$（仰角 $\theta = +90^\circ$）。单位来波方向矢量（由原点指向声源）为 $\mathbf{u}(\phi, \theta) = [\cos\theta\cos\phi,\ \cos\theta\sin\phi,\ \sin\theta]^\top$。

设有一束强度为单位 $1$ 的自由场平面波 $s[n]$ 从正左方 $(\phi = +90^\circ, \theta = 0^\circ)$ 抵达，此时 $\mathbf{u} = [0, 1, 0]^\top$。按 AmbiX 的 ACN 序 $[W_{\mathrm{FOA}}, Y, Z, X]^\top$ 与 SN3D 归一化，零阶与一阶系数均为 $1$（有别于老式 FuMa 的 $1/\sqrt{2}$），四通道直接等于 $[s, s, 0, 0]^\top$。

取振速矢量 $\mathbf{v} = [X, Y, Z]^\top = [0, s, 0]^\top$，则有功声强 $\mathbf{I}_a = \operatorname{Re}(W_{\mathrm{FOA}}^* \mathbf{v}) = |s|^2 [0, 1, 0]^\top$，进而反解出方位角 $\hat{\phi} = \operatorname{atan2}(1, 0) = +90^\circ$ 与仰角 $\hat{\theta} = 0^\circ$，单帧即可无歧义精确还原。

#### 第三步：零跳步 AmbiX 编码、有功声强矢量与声场扩散度推导

在 AmbiX（ACN/SN3D）标准下，来自方向 $(\phi, \theta)$ 的单声源 $s[n]$ 对应的 4 通道一阶球谐编码矢量为：

$$\mathbf{b}_{\mathrm{AmbiX}}[n] = \begin{bmatrix} W_{\mathrm{FOA}}[n] \\ Y[n] \\ Z[n] \\ X[n] \end{bmatrix} = \begin{bmatrix} 1 \\ \cos\theta\sin\phi \\ \sin\theta \\ \cos\theta\cos\phi \end{bmatrix} s[n] = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} s[n]. \tag{14-12}$$

转换至 STFT 时频域，令声压谱为 $W_{\mathrm{FOA}}[k, \ell]$，三维质点振速谱矢量为 $\mathbf{v}[k, \ell] = [X[k, \ell], Y[k, \ell], Z[k, \ell]]^\top$。定义来波方向约定的**有功声强矢量（Active Intensity Vector）**与归一化**声能密度（Acoustic Energy Density）**为：

$$\begin{aligned}
\mathbf{I}_a[k, \ell] &= \operatorname{Re}\!\Bigl(W_{\mathrm{FOA}}^*[k, \ell]\,\mathbf{v}[k, \ell]\Bigr) \in \mathbb{R}^3, \\
E[k, \ell] &= \frac{1}{2}\Bigl(\bigl|W_{\mathrm{FOA}}[k, \ell]\bigr|^2 + \|\mathbf{v}[k, \ell]\|_2^2\Bigr) \ge 0.
\end{aligned} \tag{14-13}$$

将单平面波模型 $W_{\mathrm{FOA}}[k, \ell] = S[k, \ell]$、$\mathbf{v}[k, \ell] = \mathbf{u}\,S[k, \ell]$（满足 $\|\mathbf{u}\|_2^2 = 1$）代入式 `(14-13)`：

$$\begin{aligned}
\mathbf{I}_a[k, \ell] &= \operatorname{Re}\!\bigl(|S[k, \ell]|^2 \mathbf{u}\bigr) = |S[k, \ell]|^2 \mathbf{u}, \\
E[k, \ell] &= \frac{1}{2}\bigl(|S[k, \ell]|^2 + \|\mathbf{u}\|_2^2 |S[k, \ell]|^2\bigr) = |S[k, \ell]|^2.
\end{aligned} \tag{14-14}$$

对时频网格求和得到全局声强 $\bar{\mathbf{I}}_a = [I_x, I_y, I_z]^\top = \sum_{k,\ell} \mathbf{I}_a[k, \ell]$ 与总声能 $\bar{E} = \sum_{k,\ell} E[k, \ell]$，进而反解三维来波方向与**声场扩散度（Diffuseness）** $\psi \in [0, 1]$：

$$\hat{\phi} = \operatorname{atan2}(I_y, I_x), \qquad \hat{\theta} = \operatorname{atan2}\!\left(I_z,\ \sqrt{I_x^2 + I_y^2}\right), \qquad \psi = 1 - \frac{\|\bar{\mathbf{I}}_a\|_2}{\bar{E}}. \tag{14-15}$$

**退化极限与物理自检（`E14-07` 与 `E14-09`）**：

- **纯自由场单声源**：由式 `(14-14)` 得 $\|\bar{\mathbf{I}}_a\|_2 = \bar{E} \implies \psi = \mathbf{0.0000}$。实验 `E14-07` 对三组三维方向 $(45^\circ, 0^\circ)$、$(-60^\circ, 30^\circ)$ 与 $(135^\circ, -20^\circ)$ 的最大球面角误差均为精确 **`0.0000°`**，扩散度均为 **`0.0000`**；同时 `E14-09` 证实 FOA 在单帧内无歧义区分 `+45.0°` 与 `+135.0°`，彻底打破双耳混淆锥。
- **三维各向同性漫反射混响场**：设球面上均匀分布大量互不相关声源，由球对称性知 $\mathbb{E}[\mathbf{u}] = \mathbf{0} \implies \mathbb{E}[\mathbf{I}_a] = \mathbf{0}$，而各轴二阶矩 $\mathbb{E}[u_x^2] = \mathbb{E}[u_y^2] = \mathbb{E}[u_z^2] = \frac{1}{3}$，故 $\mathbb{E}[\|\mathbf{v}\|^2] = \mathbb{E}[|W_{\mathrm{FOA}}|^2]$，$\psi = 1 - 0 = \mathbf{1.0}$。在 `E14-07` 用 24 路 Fibonacci 球面非相干源合成的有限样本漫反射场中，实测扩散度高达 **`0.9783`**，为下游大模型提供了精准的混响与直达混响比（DRR）物理探针。

<a name="sec-14-3-2"></a>

### 14.3.2 单声道混缩空间坍缩与独立通道编码相位坍塌

现在我们可以用极其简明的数学，彻底证明为什么把多通道空间音频直接混缩成单声道输入给普通音频大模型（或者对 4 个 FOA 通道独立过有损编解码）必定触发灾难性的**空间坍缩（Spatial Collapse）**。

1. **取 $W_{\mathrm{FOA}}$ 单通道混缩（零 Fisher 信息）**：仅保留 ACN 0 通道时，观测信号 $W_{\mathrm{FOA}}[n] = s[n]$ 对方位角 $\phi$ 与仰角 $\theta$ 的偏导数恒等于零：

$$\frac{\partial W_{\mathrm{FOA}}[n]}{\partial \phi} \equiv 0, \qquad \frac{\partial W_{\mathrm{FOA}}[n]}{\partial \theta} \equiv 0 \implies \mathcal{I}_{\mathrm{Fisher}}(\phi, \theta) = \mathbf{0}_{2\times 2}. \tag{14-16}$$

由信息论数据加工不等式与 Cramér–Rao 下界，任何下游神经网络（哪怕拥有万亿参数）从单通道 $W_{\mathrm{FOA}}$ 提取的关于声源三维方向的互信息 $I(W_{\mathrm{FOA}}; \phi, \theta) = 0$，估计精度只能退化为全向随机盲猜（水平面均值绝对误差 $90^\circ$）。实验 `E14-08` 核验了两个相差逾 $115^\circ$ 且仰角相反的声源在单声道 $W_{\mathrm{FOA}}$ 下的波形 $L_2$ 差异精确为 **`0.0`**。

2. **四通道标量平均混缩（二维球面塌缩为一维等值锥）**：若把 4 通道直接算术平均 $\bar{x}[n] = \frac{1}{4}(1 + u_x + u_y + u_z)s[n]$，三维方向信息被压缩成单一标量增益，它既与未知声源响度完全耦合，又在球面上存在无穷多组不可区分的等值圆锥——例如实验 `E14-08` 中方位角相差 $30^\circ$ 的 $(30^\circ, 15^\circ)$ 与 $(60^\circ, 15^\circ)$ 具有完全相同的 $u_x + u_y$，混缩后的波形 $L_2$ 差异依然为精确 **`0.0`**。

3. **四通道独立编解码相位坍塌（伪扩散度定量规律）**：即便保留 4 条 FOA 通道，但若用单通道神经编解码器分别压缩 $(W_{\mathrm{FOA}}, Y, Z, X)$，令每条通道引入独立均匀相位误差 $\Delta\phi_c \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$，则声压与任一振速通道之间的相位差为 $\delta = \Delta\phi_v - \Delta\phi_w$。对式 `(14-13)` 取期望：

$$\mathbb{E}\!\left[\operatorname{Re}\!\left(W_{\mathrm{FOA}}^* \mathbf{v} e^{\mathrm{j}(\Delta\phi_v - \Delta\phi_w)}\right)\right] = |S|^2 \mathbf{u}\,\mathbb{E}[\cos\Delta\phi_v]\,\mathbb{E}[\cos\Delta\phi_w] = |S|^2 \mathbf{u}\,\left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2}. \tag{14-17}$$

由于声能密度 $\bar{E}$ 仅依赖通道幅值平方而不受相位抖动影响，独立通道相位失真不会削减能量，却会把有功声强缩小至 $(\sin\sigma_\phi / \sigma_\phi)^2$，凭空制造出**伪扩散度（Artificial Diffuseness）**：

$$\psi_{\mathrm{art}}(\sigma_\phi) = 1 - \left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2}. \tag{14-18}$$

在实验 `E14-08` 中，理论式 `(14-18)` 与纯 NumPy 仿真在四档相位抖动上贴合至小数点后三位：

| 独立 FOA 通道相位抖动 $\sigma_\phi$ | 有功声强保留率 $\lVert\bar{\mathbf{I}}_a\rVert/\bar{E}$ | 实测伪扩散度 $\psi$ | 理论伪扩散度 $1 - (\sin\sigma_\phi/\sigma_\phi)^2$ | 3D 方位角误差（度） |
|---:|---:|---:|---:|---:|
| `0°`（联合保相 FOA） | `1.0000` | `0.0000` | `0.0000` | `0.000°` |
| `20°` | `0.9599` | `0.0401` | `0.0400` | `0.040°` |
| `45°` | `0.8136` | `0.1864` | `0.1894` | `0.198°` |
| **`90°`（独立 RVQ 声码器）** | **`0.4046`** | **`0.5954`** | **`0.5947`**（$= 1 - 4/\pi^2$） | `0.858°`（且单帧方向严重发散） |

在 `90°` 独立相位抖动下，干爽的自由场声源被扭曲成接近 $60\%$ 扩散度的“强混响大厅”，单帧时频点声强四散，导致下游空间音频大模型对直达声、房间混响与多声源分离的判断全面失真。

![图70 一阶全景声（FOA/AmbiX）有功声强定位、单声道混缩空间坍缩与独立编码伪扩散度曲线](../figures/fig70_ch14_foa_spatial_collapse.png)

读者现在可以佩戴耳机，直接试听由 **AmbiX FOA 经 4 虚拟扬声器 Woodworth ITD + 球头 ILD 渲染**生成的 **3 段双耳空间对比音频**（共享统一导出增益 `0.9566`，试听前请调低音量）。请特别留意从左前 `+45°` 切到右前 `-45°` 时清脆的左右声像切换，再切到 `ch14_07` 感受单声道混缩一瞬间“整座三维声场塌陷回大脑正中”的听觉冲击：

| 双耳试听链接（`3.20 s`，`16 kHz`，`Ch0=左耳 / Ch1=右耳`，共享增益 `0.9566`） | 左耳有效电平（dBFS） | 右耳有效电平（dBFS） | 双耳声级差 ILD（dB） | 空间听觉现象与物理指标 |
|---|---:|---:|---:|---|
| [ch14_05_binaural_left_45deg_foa.wav](../codes/chapters/ch14/audio/ch14_05_binaural_left_45deg_foa.wav) | `-15.850` | `-19.019` | **`+3.169`** | AmbiX FOA `+45°` 左前声源双耳解码：左耳更响且早到 `+0.38 ms` ITD，声像清晰落在左前方 |
| [ch14_06_binaural_right_45deg_foa.wav](../codes/chapters/ch14/audio/ch14_06_binaural_right_45deg_foa.wav) | `-19.019` | `-15.850` | **`-3.169`** | AmbiX FOA `-45°` 右前声源精确镜像解码：右耳更响且早到 `-0.38 ms` ITD，声像落在右前方 |
| [ch14_07_mono_downmix_spatial_collapse.wav](../codes/chapters/ch14/audio/ch14_07_mono_downmix_spatial_collapse.wav) | `-18.391` | `-18.391` | **`0.000`** | 同一 `+45°` 录音经单声道混缩（仅留 $W_{\mathrm{FOA}}$，$Y=Z=X=0$）：左右耳采样逐点相等，声像彻底塌陷正中 |

<a name="sec-14-3-3"></a>

### 14.3.3 空间音频大模型谱系与 SING 单麦物理微结构剖析

为了避免单声道坍缩并赋予大语言模型“既听清是什么、又知道在哪里”的三维声学智能，2024～2026 年涌现出两条清晰的技术路线：**多通道/双耳/FOA 空间编码器接入大模型**，以及**面向极致轻量化可穿戴设备的单麦物理微结构协同传感（SING）**。下表系统梳理了这一前沿谱系：

| 代表模型 / 论文 | 年份与核验 arXiv 编号 | 空间输入形态与传感器 | 核心架构与空间编码机制 | 解锁的核心能力 |
|---|---|---|---|---|
| **Spatial-AST & BAT** | 2024，`arXiv:2402.01591` | 双耳 2 通道音频 | 双耳频谱 + 跨耳相位差（IPD）/ ILD 特征 $\to$ **Spatial-AST** $\to$ LLaMA-2-7B | 首个空间音频 LLM：联合预测事件类别、方位角、仰角、距离并执行空间问答 |
| *Can LLMs Understand Spatial Audio?* | 2024，`arXiv:2406.07914` | 多通道 / FOA 空间特征 | 向听觉 LLM 显式注入有功声强矢量与空间特征适配器 | 证实单声道预训练 LLM 零空间能力；解锁声源定位、远场识别与方向提示提取 |
| **ELSA** | 2024，`arXiv:2409.11369` | 双耳 / FOA 多通道 | 空间感知对比学习（Spatially-Aware CLAP）+ 辅助 DOA 回归损失 | 在共享音频—文本超球面内同步编码语义、3D 方向、距离与混响 |
| **SING** | 2025，`arXiv:2504.08907` | **单支单声道麦克风 + 物理微结构** | 非对称微结构方向性谱凹口 + Whisper 编码器 + LoRA `LLaMA-3.2-3B` | **无需多麦阵列**，单麦可穿戴空间定位与语音识别（*OmniTalk* `25.72°` 均误、`5.3` WER） |
| **SAVVY** | 2025，`arXiv:2506.05414` | 第一视角视频 + 空间音频 | 视听联合 3D 空间推理框架 | 定位视野外（off-screen）三维发声目标与说话人坐标 |
| *Thinking in Directivity* / 方向性多说话人 LLM | 2025–2026，`2506.14973`、`2602.07211` | 智能眼镜多麦阵列 | 阵列方向线索 + 串行输出训练（SOT）或级联分离接入 Speech LLM | 鸡尾酒会多说话人方向选择性转写与语音翻译 |
| **Sci-Phi** | 2025，`arXiv:2510.05542` | 4 通道 FOA | 双路空间 + 频谱编码器 $\to$ LLM | 单次前向估计声源数、3D 方位、距离、响度与房间混响 $T_{60}$ / DRR |
| **Spatial-Omni** | 2026，`arXiv:2606.10738` | 4 通道 FOA（AmbiX） | 轻量 FOA 声强编码器（**SO-Encoder**）热插拔接入通用全模态 LLM | 无需从零重训大模型主干，即插即用注入三维方向感知 |
| **SAIL** / **HLR-LLM** | 2026，`2609.34347`、`2610.21588` | FOA / 双耳 + 视觉 | 语义—空间解耦双流 Q-Former（SAIL）；听 $\to$ 定位 $\to$ 推理分层（HLR） | 消除“是什么”与“在哪里”的注意力特征互相干扰，支撑动态轨迹与跨视角推理 |

此外，在空间音频生成侧，**BinauralGrad**（`arXiv:2205.14807`，`microsoft/NeuralSpeech`，**MIT**）率先以两阶段条件扩散建立单声道转双耳生成基线，为后续流式条件流匹配模型 **BinauralFlow**（`arXiv:2505.22865`）奠定基础；**SpatialSonic**（*Both Ears Wide Open*，`arXiv:2410.10676`）则借方位状态矩阵实现语言驱动的立体声/双耳空间潜扩散生成。

面向三维物理世界，**OmniAudio**（`arXiv:2504.14906`）从 $360^\circ$ 全景视频直接合成 4 通道 FOA 空间音频，而 **Audible World Models**（`arXiv:2609.38444`）将三维场景生成与几何声学传播耦合，使声场混响与遮挡随听者移动实时演化。

#### 深度解剖：SING（`arXiv:2504.08907`）如何用“单麦 + 物理微结构”实现空间定位？

在可穿戴智能耳机、胸针或超轻眼镜上，部署 4～8 支同步麦克风阵列不仅受限于厘米级孔径物理下限，还会大幅推高多路 ADC 与蓝牙上行功耗。Mishra、Roy 等人提出的可穿戴空间音频大模型 **SING**（`arXiv:2504.08907`）另辟蹊径：**它并不使用多麦克风阵列，而是在单支单声道麦克风外部包裹一枚工程化非对称物理微结构（声学超构壳体）**，用低成本无源声学物理直接代替多通道硬件。

其底层物理灵感直接来自人类耳廓，但通过非对称多腔室声学路径将方向编码扩展到了完整的水平 $360^\circ$：当宽带声波从不同方位角 $\phi$ 入射微结构壳体时，内部不同长度的微通道引发角度相关的多径干涉与亥姆霍兹谐振，在单通道接收频谱上刻画出独一无二的**方向性频谱凹口特征（Spectral Notches）**：

$$Y_{\mathrm{SING}}(f) = H_{\mathrm{SING}}(f, \phi)\,S(f) + N(f) \tag{14-19}$$

其中传递函数幅值 $|H_{\mathrm{SING}}(f, \phi)|$ 在中高频段（约 `2～7.5 kHz`）分布着随方位角 $\phi$ 单调且非对称漂移的多个凹口中心频率 $f_{\mathrm{notch},p}(\phi)$。由于对数梅尔谱天然保留高频谱凹口模式，单声道微结构调制后的音频无需任何多通道架构改动，即可直接送入冻结或轻调的 **Whisper 编码器**与 LoRA 微调的 **`LLaMA-3.2-3B`**。论文在合成多说话人基准 *OmniTalk* 上实测取得了 **`25.72°`** 平均定位误差与 **`5.3`** 的低词错率。

在实验 `E14-10` 中，我们用单支麦克风（$M_{\mathrm{mic}} = 1$）3 凹口非对称微结构模型在 8 个 $45^\circ$ 扇区上直接检验了单麦微结构传感的物理优势与**可证伪失效边界**：

| 测试声学条件（单支单声道麦克风，8 扇区 $360^\circ$ 定位） | 扇区分类准确率（%） | 平均绝对角度误差 MAE（度） | 物理成因剖析 |
|---|---:|---:|---|
| **`16 kHz` 宽带语音**（`0.1～7.8 kHz`） | **`98.00%`** | **`1.57°`** | 宽带声激励完整照亮 3 条高频微结构凹口，单麦即可打破前后与左右混淆 |
| **`8 kHz` 电话 / HFP 窄带截断**（`<= 3.4 kHz`） | `58.50%` | `39.60°` | 切掉 `3.4 kHz` 以上频带直接抹去 3 条凹口中的 2 条，方向可辨识度骤降 |
| **`1 kHz` 纯音窄带声源** | **`12.00%`**（随机基准 `12.5%`） | **`86.40°`** | 声源在微结构凹口频段零能量，单麦频谱法彻底失明（多麦阵列凭相位差仍可定位） |

这组对照实验精准划定了 **FOA/多麦阵列** 与 **SING 单麦微结构** 的物理选型边界：多麦阵列靠跨通道相位差工作，对窄带声源与强混响更稳健，但受孔径与多路功耗约束；SING 单麦微结构以零多通道硬件换来极低功耗和与现有单麦编码器的无缝兼容，但高度依赖宽带高频能量（须避开第 10 章提到的蓝牙 HFP 窄带截断与过度平滑编解码）。

![图131 FOA 一阶全景声 SO(3) 球谐旋转等变与 SING 单麦物理微结构频谱凹口传感对比](../figures/fig131_concept_foa_so3_sing_sensing.png)

观察 **图 131** 可以直观对比这两种空间感知物理机制：左侧 FOA 通过 4 路球谐正交通道承载完整的三维几何流形，并可在头部转动时通过线性正交矩阵做无损旋转校准；右侧 SING 则通过单麦外壳的亚厘米微腔把空间角度折叠进频谱凹口，再借由大模型解码器同时解译词义与方向。

> **本节失效边界**：一阶全景声（FOA）的角分辨率受限于一阶球谐的宽波束主瓣，当同一时频点存在超过 2 个等强并发声源或强早期镜面反射时，单一有功声强矢量会指向加权合成伪方向，需升级为高阶全景声（HOA）或配合时频稀疏掩码（如 SAIL/Spatial-Omni 的逐帧空间特征）；而 SING 单麦微结构一旦遭遇窄带声源、声道高频截断（`< 4 kHz`）或被强低码率神经编解码器抹平高频谱凹口，其定位能力即刻退化为随机猜测。


---

<a name="sec-14-4"></a>

## 14.4 [★★ 进阶选读] FOA 球谐 $\mathrm{SO}(3)$ 旋转等变与助听器 `<5 ms` 声学延迟墙

本节面向深入研究可穿戴空间感知、头戴式 AR/VR 全模态交互与临床助听算法的读者（首遍通读可跳至 §14.5）。我们将从两个截然不同却同样冷峻的物理定律切入：一是当智能眼镜佩戴者转头时，全景声球谐场如何在三维旋转群 $\mathrm{SO}(3)$ 下保持精确等变而不失锁；二是当语音增强进入开放式助听器耳道时，空气直达漏声如何筑起全音频工程界最苛刻的 **`<5 ms` 声学梳状滤波墙**。

<a name="sec-14-4-1"></a>

### 14.4.1 [★★ 进阶选读] $\mathrm{SO}(3)$ Wigner-D 一阶旋转等变与头动稳定化

#### 第一步：物理与几何直觉

智能眼镜或头戴耳机佩戴者每说一句话都可能伴随着抬头、摇头与侧耳倾听。如果在空间大模型中直接用原始麦克风坐标下的声强矢量去记忆“左边那位发言人”，用户只要向左转头 $45^\circ$，同一个发言人在机载坐标系里就瞬间跑到了正前方，导致多轮对话的身份绑定与空间记忆全盘错乱。幸运的是，一阶全景声（AmbiX FOA）天然构成三维旋转群 $\mathrm{SO}(3)$ 的线性表示：无论头部怎么转动，只需要对 4 通道音频左乘一个由 IMU 姿态角决定的 $4 \times 4$ 实正交矩阵，就能把机载声场无损旋转回世界固定坐标系（或反之），且总能量与混响扩散度丝毫不变。

#### 第二步：极小手算玩具例（$+90^\circ$ 纯偏航旋转）

设三维空间中有一声源位于正前方 $\mathbf{u} = [1, 0, 0]^\top$，在 AmbiX ACN 序 $[W_{\mathrm{FOA}}, Y, Z, X]^\top$ 下其单样本向量为 $\mathbf{b} = [1, 0, 0, 1]^\top$。现将声场绕竖直 $+z$ 轴逆时针旋转 $+90^\circ$（等效于佩戴者向右转头 $90^\circ$，于是原正前方的声源落到佩戴者正左方 $+y$ 轴）。

三维旋转矩阵为 $\mathbf{R}_z(90^\circ) = \begin{bmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}$，它把 $(X, Y, Z) = (1, 0, 0)$ 映射到 $(X', Y', Z') = (0, 1, 0)$。

保持全向声压 $W'_{\mathrm{FOA}} = W_{\mathrm{FOA}} = 1$ 不变，按 ACN 顺序重排得到旋转后的全景声矢量 $\mathbf{b}' = [1, 1, 0, 0]^\top$，与 §14.3.1 玩具例中的正左方平面波完全一致。

#### 第三步：零跳步 $\mathrm{SO}(3)$ 等变与不变性推导

任意三维刚体旋转可由内禀 Z-Y-X 欧拉角——偏航 $\alpha_{\mathrm{yaw}}$、俯仰 $\beta_{\mathrm{pitch}}$、横滚 $\gamma_{\mathrm{roll}}$——唯一参数化为特殊正交群元素 $\mathbf{R} \in \mathrm{SO}(3)$：

$$\mathbf{R}(\alpha_{\mathrm{yaw}}, \beta_{\mathrm{pitch}}, \gamma_{\mathrm{roll}}) = \mathbf{R}_z(\alpha_{\mathrm{yaw}})\,\mathbf{R}_y(\beta_{\mathrm{pitch}})\,\mathbf{R}_x(\gamma_{\mathrm{roll}}), \qquad \mathbf{R}^\top \mathbf{R} = \mathbf{I}_3, \quad \det(\mathbf{R}) = +1. \tag{14-20}$$

在实球谐函数展开下，第 $n$ 阶球谐子空间在三维旋转下封闭，其变换矩阵即著名的**实 Wigner-D 矩阵** $\mathbf{D}^{(n)}(\mathbf{R}) \in \mathrm{SO}(2n+1)$（高阶 $n \ge 2$ 证明详见[附录 C §21.4](21_appendix-advanced-math.md#sec-21-4)）。对于一阶全景声（$n \in \{0, 1\}$）：

- 零阶标量声压 $W_{\mathrm{FOA}}$（球对称常函数 $Y_0^0 = 1$）在任意三维旋转下严格不变，对应 $\mathbf{D}^{(0)}(\mathbf{R}) = [1]$；
- 一阶偶极子按笛卡尔顺序 $\mathbf{v}_{\mathrm{xyz}} = [X, Y, Z]^\top$ 严格遵循物理矢量旋转 $\mathbf{v}'_{\mathrm{xyz}} = \mathbf{R}\mathbf{v}_{\mathrm{xyz}}$。

由于 AmbiX 采用 ACN 序 $[W_{\mathrm{FOA}}, Y, Z, X]^\top$，引入正交置换矩阵 $\mathbf{P}_{\mathrm{ACN}}$ 将 $(X, Y, Z)$ 映射为 $(Y, Z, X)$：

$$\mathbf{P}_{\mathrm{ACN}} = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) = \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{P}_{\mathrm{ACN}}\,\mathbf{R}\,\mathbf{P}_{\mathrm{ACN}}^\top \end{bmatrix} \in \mathrm{SO}(4). \tag{14-21}$$

将 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$ 作用于 4 通道 FOA 矩阵 $\mathbf{B} \in \mathbb{R}^{4 \times N}$ 得到 $\mathbf{B}' = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\mathbf{B}$。利用 $\mathbf{P}_{\mathrm{ACN}}^\top \mathbf{P}_{\mathrm{ACN}} = \mathbf{I}_3$ 与 $\mathbf{R}^\top \mathbf{R} = \mathbf{I}_3$，立即验证以下四条核心代数性质：

1. **严格正交与群同态性**：

$$\begin{aligned}
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})^\top \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) &= \mathbf{I}_4, \qquad \det\!\bigl(\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\bigr) = \det(\mathbf{R}) = +1, \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2 \mathbf{R}_1) &= \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2)\,\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_1).
\end{aligned} \tag{14-22}$$

2. **有功声强矢量严格 $\mathrm{SO}(3)$ 等变性**：因为 STFT 是逐通道线性算子且 $\mathbf{R}$ 为实矩阵，旋转后 $W'_{\mathrm{FOA}}[k,\ell] = W_{\mathrm{FOA}}[k,\ell]$、$\mathbf{v}'[k,\ell] = \mathbf{R}\mathbf{v}[k,\ell]$，代入式 `(14-13)` 得：

$$\mathbf{I}_a\!\bigl(\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\mathbf{B}\bigr) = \operatorname{Re}\!\Bigl(W_{\mathrm{FOA}}^*\,(\mathbf{R}\mathbf{v})\Bigr) = \mathbf{R}\,\operatorname{Re}\!\bigl(W_{\mathrm{FOA}}^* \mathbf{v}\bigr) = \mathbf{R}\,\mathbf{I}_a(\mathbf{B}). \tag{14-23}$$

3. **声能密度与扩散度严格 $\mathrm{SO}(3)$ 不变性**：因正交变换保欧氏范数 $\|\mathbf{R}\mathbf{v}\|_2^2 = \|\mathbf{v}\|_2^2$ 且 $\|\mathbf{R}\bar{\mathbf{I}}_a\|_2 = \|\bar{\mathbf{I}}_a\|_2$，故：

$$E(\mathbf{B}') = \frac{1}{2}\Bigl(|W_{\mathrm{FOA}}|^2 + \|\mathbf{R}\mathbf{v}\|_2^2\Bigr) = E(\mathbf{B}), \qquad \psi(\mathbf{B}') = 1 - \frac{\|\mathbf{R}\bar{\mathbf{I}}_a\|_2}{\bar{E}} = \psi(\mathbf{B}). \tag{14-24}$$

**数值自检（`E14-11`）**：对初始方向 $(35^\circ, 15^\circ)$ 的 FOA 信号施加两次三维复合旋转 $\mathbf{R}_1(40^\circ, -20^\circ, 15^\circ)$ 与 $\mathbf{R}_2(-55^\circ, 25^\circ, -10^\circ)$，纯 NumPy 验证均达双精度机器零：正交误差 $2.22\times 10^{-16}$、行列式 $+1.0$、群同态误差 $1.11\times 10^{-16}$、声强等变误差 $8.66\times 10^{-17}$，声能与扩散度误差 $0.0$，方位同步旋至 $(77.5524^\circ, 39.8134^\circ)$。

这意味着，在空间音频大模型（如 Spatial-Omni 与可穿戴头戴系统）中，我们可以在**数据增强**与**在线头动补偿**两个层面直接复用式 `(14-21)`：训练期对同一条 4 通道 FOA 录音随机施加连续 $\mathrm{SO}(3)$ 旋转并同步变换文本提示中的方向坐标，无需重录任何真机数据即可获得全向覆盖；推理期读取眼镜 IMU 四元数逆旋回世界坐标系，确保用户边走边转头时，大模型的空间记忆坐标始终纹丝不动。

> **本小节失效边界**：式 `(14-21)` 成立的前提是 4 通道 FOA 物理共点且频率低于四面体阵列的**空间混叠截止频率**；半径 $r \approx 1.5\ \mathrm{cm}$ 的小型胶囊在 `> 4～5 kHz` 会出现有限差分偏差。此外，若 IMU 姿态流与音频帧时间戳失步超过 `30～50 ms`，快速甩头期间的滞后逆旋会反向引入方向拖影。

<a name="sec-14-4-2"></a>

### 14.4.2 [★★ 进阶选读] 开放式助听器 `<5 ms` 声学梳状滤波墙与超低延迟神经增强

在全书第 9～10 章中，我们习惯把 `200～300 ms` 视为语音对话的黄金延迟门槛，第 3 章的 Mimi 编解码器 `80 ms` 帧步在普通 Voice Agent 中已属极速。然而，只要把同一个语音增强或全模态听觉模型塞进**开放式或带通气孔的助听器（Open-Fit / Vented Hearing Aid）**以及**通透模式可穿戴耳机（Hearables）**，工程师会一头撞上整个音频领域最冷酷的物理红线——**`<5 ms` 声学梳状滤波墙（Acoustic Comb-Filtering Wall）**。

#### 第一步：物理与听觉直觉

为了消除堵塞耳道带来的“自身说话轰鸣感（堵耳效应）”，绝大多数轻中度听损助听器采用开放式耳塞或留有通气孔。这样一来，外界环境声会以几乎为零的延迟（`< 0.1 ms`）直接透过气孔漏进耳膜；与此同时，经麦克风采集、ADC、STFT 分帧、神经网络增强再经 DAC 与受话器播出的处理声，则晚到了 $\tau_p$ 毫秒。两路几乎同源却错开 $\tau_p$ 毫秒的声波在耳膜前发生**线性声学干涉**：凡是半波长整数倍的频率两两反相抵消，在语音共振峰频段里挖出一排密密麻麻的尖锐深沟——形似一把钢梳，耳朵立刻听到刺耳空洞的“铁罐回音”与剧烈听觉疲劳。

#### 第二步：极小手算玩具例（`12 ms` vs. `2 ms` 延迟对比）

设直达漏声增益 $g_d = 1.0$、助听器处理通路增益 $g_p = 0.85$。检查两个延迟工作点在人类语音核心频带 `[300, 4000] Hz` 内的干涉凹口：

- **典型低延迟神经降噪帧长 $\tau_p = 12.0\ \mathrm{ms}$**：首个完全反相凹口落在 $f_{\mathrm{notch},0} = \frac{1}{2 \times 0.012} = \mathbf{41.67\ \mathrm{Hz}}$，相邻凹口间距仅 $\Delta f = \frac{1}{0.012} = \mathbf{83.33\ \mathrm{Hz}}$。于是 `[300, 4000] Hz` 频带被切出 **`44` 道深度高达 `21.82 dB` 的干涉深沟**，每个元音共振峰都被密集割裂。
- **超低延迟助听器目标 $\tau_p = 2.0\ \mathrm{ms}$**：首个凹口推远至 $f_{\mathrm{notch},0} = \frac{1}{2 \times 0.002} = \mathbf{250.0\ \mathrm{Hz}}$，相邻间距扩大六倍至 $\Delta f = \mathbf{500.0\ \mathrm{Hz}}$，整个语音频带仅剩 **`7` 道宽缓起伏**（助听器 DSP 典型 `1.5 ms` 为 `6` 道，`1.0 ms` 仅剩 `4` 道），听感染色微弱得多。

#### 第三步：零跳步梳状滤波频率响应推导与工程突破路线

将直达漏声与延迟 $\tau_p$ 秒、增益 $g_p$ 的处理声在鼓膜处叠加，系统的连续频率传递函数为典型前馈梳状滤波器：

$$H_{\mathrm{comb}}(f; \tau_p) = g_d + g_p\,e^{-\mathrm{j} 2\pi f \tau_p}. \tag{14-25}$$

对其取模平方并展开欧拉公式 $e^{-\mathrm{j} 2\pi f \tau_p} = \cos(2\pi f \tau_p) - \mathrm{j}\sin(2\pi f \tau_p)$：

$$\begin{aligned}
\bigl|H_{\mathrm{comb}}(f; \tau_p)\bigr| &= \sqrt{\bigl(g_d + g_p\cos(2\pi f \tau_p)\bigr)^2 + \bigl(-g_p\sin(2\pi f \tau_p)\bigr)^2} \\
&= \sqrt{g_d^2 + g_p^2 + 2 g_d g_p \cos(2\pi f \tau_p)}.
\end{aligned} \tag{14-26}$$

当 $\cos(2\pi f \tau_p) = -1$ 即 $2\pi f \tau_p = (2m + 1)\pi$ 时，出现相消干涉凹口；当 $\cos(2\pi f \tau_p) = +1$ 时，出现相长干涉峰。由此得到精确凹口位置、凹口间距与峰谷染色深度：

$$\begin{aligned}
f_{\mathrm{notch}, m} &= \frac{2m + 1}{2\tau_p}, \quad m = 0, 1, 2, \dots, \qquad \Delta f_{\mathrm{comb}} = \frac{1}{\tau_p}, \\
D_{\mathrm{p2v}} &= 20\log_{10}\frac{g_d + g_p}{\lvert g_d - g_p \rvert}\ \mathrm{dB}.
\end{aligned} \tag{14-27}$$

代入 $g_d = 1.0, g_p = 0.85$，无论延迟是多少，每道凹口的峰谷深度均为 $20\log_{10}(1.85 / 0.15) = \mathbf{21.82\ \mathrm{dB}}$；当 $g_p = g_d = 1.0$ 时，凹口更会深达 $-\infty\ \mathrm{dB}$ 完全归零。因此，决定听众是否产生金属罐染色与疲劳的关键变量正是延迟 $\tau_p$ 决定的**语音频带凹口密度**。实验 `E14-12` 横向核对了五档真实系统延迟：

| 系统延迟档位 $\tau_p$ | 对应代表架构 | 首个凹口 $f_{\mathrm{notch},0}$（Hz） | 凹口间距 $\Delta f$（Hz） | 语音频带 `[300, 4000] Hz` 凹口数 | 是否满足 `<5 ms` 开放式助听墙 |
|---:|---|---:|---:|---:|---|
| **`1.0 ms`** | 超低延迟最小相位助听器 DSP / RNN | `500.00` | `1,000.00` | **`4`** | 是（临床理想区） |
| **`1.5 ms`** | 临床数字助听器典型通路 | `333.33` | `666.67` | **`6`** | 是（临床理想区） |
| **`2.0 ms`** | 助听器可穿戴低延迟神经前端 | `250.00` | `500.00` | **`7`** | 是（临床可接受区） |
| `5.0 ms` | 开放式助听器心理声学耐受上限 | `100.00` | `200.00` | `19`（严格内部 `(300, 4000) Hz` 为 `18`） | 临界上限 |
| **`12.0 ms`** | 常规短帧 STFT 神经降噪 / 10 ms 帧移 | `41.67` | `83.33` | **`44`** | **否（明显金属空洞染色）** |
| **`80.0 ms`** | Mimi `12.5 Hz` 流式音频编解码单帧 | `6.25` | `12.50` | **`296`** | **否（且远超 `20 ms` 哈斯回声阈）** |

这张表清楚地解释了为什么标准神经音频编解码器（`20～80 ms` 帧步）和自回归语音大模型无法直接串进助听器的直通声学链路。为了击穿 `<5 ms` 物理壁垒并压入 `1～2 ms` 区间，Wu 与 Braun（NTU / Microsoft）的超低延迟增强系统研究（`arXiv:2409.10358`）梳理出四项核心底层技术：

1. **非对称分析/合成 STFT 窗（Asymmetric STFT Windows）**：保留较长的过去历史分析窗（例如 `16～32 ms`）以维持频率分辨率，却将重构合成窗紧缩到尾部极短区段（例如 `1～2 ms`），把算法帧延迟与频率分辨率解耦。
2. **可学习超短滤波器组与最小相位 FIR 滤波**：放弃对称线性相位（必然付出半滤长群延迟），改用最小相位脉冲响应把能量集中在因果前沿。
3. **严格因果轻量循环与状态空间网络（Causal RNN / Mamba）**：部署在超低功耗 MCU / DSP 芯片上，将端到端算法延迟压低至 **`0.3～1.3 ms`**。
4. **双轨异构协同（助听器与大模型的正确分工）**：在微秒—毫秒级耳道实时通路上仅运行 `<2 ms` 超低延迟多麦波束与掩码，而把重型多模态语音大模型放在旁路（延迟 `200～500 ms`）负责**慢时间尺度的场景识别、指令控制与目标说话人意图切换**，以低频控制参数动态调控高速前端，从而在不触碰梳状滤波墙的前提下享受大模型语义智能。

#### 第四步与第五步：图示导读、梳状滤波 A/B 试听与失效边界

![图71 开放式助听器 <5 ms 声学梳状滤波墙：1/2/5/12 ms 幅频凹口密度与神经编解码延迟对比](../figures/fig71_ch14_hearing_aid_comb_wall.png)

**图 71** 的左图按 `[300, 4000] Hz` 语带标出 `1/2/5/12 ms` 对应的 `4/7/18`（含端点 `300 Hz` 为 `19`）与 `44` 道凹口，右图则展示从 `1.5 ms` 助听器 DSP（`6` 道凹口）至 `80/160 ms` 编解码器的对数攀升。读者可对照图示试听下表中的 **1 段 A/B 双段对比音频**（等导出增益 `0.6381`，试听前请调低音量）。前半段 `[0.10, 1.42] s` 演示 `12 ms` 延迟引发的 `44` 道密集凹口金属空洞感，停顿 `0.36 s` 后，后半段 `[1.78, 3.10] s` 立刻切换为 `2 ms` 超低延迟路径的清澈自然听感：

| 试听音频链接（`3.20 s`，`16 kHz` 双声道，增益 `0.6381`） | 左/右耳有效电平（dBFS） | 分段 A/B 听觉对照 |
|---|---:|---|
| [ch14_08_hearing_aid_comb_12ms_vs_2ms.wav](../codes/chapters/ch14/audio/ch14_08_hearing_aid_comb_12ms_vs_2ms.wav) | `-16.675` / `-16.675` | `[0.10, 1.42] s`：`12 ms` 延迟（`44` 道语音频带凹口，空洞金属罐声） vs. `[1.78, 3.10] s`：`2 ms` 超低延迟（`7` 道宽缓起伏，通透自然） |

> **本小节失效边界**：当佩戴者使用高隔音封闭式入耳耳塞（直达漏声增益 $g_d \ll g_p$，漏声衰减 `> 20 dB`）时，外部环境声的梳状滤波显著减弱，但佩戴者自身骨传导语音仍会在低频与处理延迟发生“自身声音梳状染色”，因此即便是封闭式助听器，行业通常仍需将端到端延迟控制在 `<= 6～8 ms` 以内。

<a name="sec-14-4-3"></a>

### 14.4.3 [★★ 进阶选读] Semantic Hearing 与可穿戴双耳目标声提取

除了“降噪提清晰度”，可穿戴耳机与助听器还面临一个更具全模态特色的交互命题：**用户想用自然语言或语义类别动态编程自己听到的真实世界**——例如在繁忙街头“只保留救护车警笛和身边同伴的说话声，静音其余人声与车流”，或者在咖啡馆“只放大正前方说话人，保留其真实空间方位感”。

这一前沿方向以 **Semantic Hearing**（Veluri 等人，UIST 2023，`arXiv:2311.00320`）和 **Clarity 助听器挑战赛（CEC 与 CPC2/CPC3）**为代表。Clarity 生态一方面在增强赛道（CEC）把多麦复数/幅度神经波束与头部转动追踪融合进动态鸡尾酒会场景，另一方面在可懂度预测赛道（CPC2/CPC3）直接利用冻结语音基础模型表征（Whisper、HuBERT、M2D-CLAP）接轻量注意力/Bi-LSTM 头预测听损人士的语音可懂度，大幅降低昂贵真人测听面板的迭代成本；在人工耳蜗（CI）领域，神经前端也被部署在电脉冲序列编码之前以降低用户的持续听觉负荷。

而 Semantic Hearing 在算法设计上揭示了一条极易被忽视的**双耳空间线索保真法则**：当智能耳机需要从双耳混合语音 $X_L[k,\ell], X_R[k,\ell]$ 中提取特定语义目标时，如果对左耳和右耳分别运行两套独立的单耳神经掩码网络 $M_L[k,\ell], M_R[k,\ell]$，即便两耳各自的局部信干比（SINR）都被提得很高，却会毁掉声源原本的三维定位感。

其数学机制几行即可看透。目标声源在左右耳之间的**双耳传递函数比（Interaural Transfer Function, ITF）**为：

$$\mathrm{ITF}_{\mathrm{tgt}}[k, \ell] = \frac{S_L[k, \ell]}{S_R[k, \ell]} \implies \mathrm{ILD}_{\mathrm{tgt}}[k, \ell] = 20\log_{10}\left|\frac{S_L[k, \ell]}{S_R[k, \ell]}\right|, \quad \mathrm{IPD}_{\mathrm{tgt}}[k, \ell] = \angle\!\left(\frac{S_L[k, \ell]}{S_R[k, \ell]}\right). \tag{14-28}$$

1. **共享双耳实数掩码（Semantic Hearing 准则）**：使用融合双耳特征预测出的**同一份非负实数掩码** $M_{\mathrm{shared}}[k, \ell] \in [0, 1]$ 同时乘以左右耳复数频谱，即 $\hat{S}_L = M_{\mathrm{shared}} X_L$、$\hat{S}_R = M_{\mathrm{shared}} X_R$。考察透过掩码后的目标分量之比：

$$\frac{M_{\mathrm{shared}}[k, \ell]\,S_L[k, \ell]}{M_{\mathrm{shared}}[k, \ell]\,S_R[k, \ell]} = \frac{S_L[k, \ell]}{S_R[k, \ell]} = \mathrm{ITF}_{\mathrm{tgt}}[k, \ell] \implies \Delta\mathrm{ILD}[k,\ell] \equiv 0, \quad \Delta\mathrm{IPD}[k,\ell] \equiv 0. \tag{14-29}$$

分子分母中的 $M_{\mathrm{shared}}[k, \ell]$ 精确约去——**每一个时频点上目标声源的 ILD 与 ITD 均得到零畸变保全**。

2. **独立分耳掩码的 ILD 畸变**：反之，若左右耳各自按本侧局部信干比计算独立维纳掩码 $M_L[k, \ell] \ne M_R[k, \ell]$，透过后的目标声级差立刻叠加人为偏移 $\Delta\mathrm{ILD}[k, \ell] = 20\log_{10}\bigl(M_L[k,\ell] / M_R[k,\ell]\bigr)$。在左前 `+45°` 目标与右前 `-40°` 强干扰的鸡尾酒会中，右耳干扰更强导致 $M_R \ll M_L$，把原本 `+45°` 的声源硬生生拽偏到耳旁极端位置。

实验 `E14-13` 在 `-3.582 dB` 恶劣双耳鸡尾酒会混合场中验证了这一精准定理：

- **共享双耳实数掩码**：将输出 SINR 从 `-3.582 dB` 提升至 `+4.741 dB`（净增 **`+8.32 dB`**），同时时频点加权 ILD 误差低至 **`7.46e-8 dB`**（数值精确零畸变），全局 ILD 误差仅 `0.365 dB`（仅源于宽带频率重加权）；
- **独立分耳掩码**：虽多换得 `1.34 dB` 局部 SINR（`+6.082 dB`），却把时频点 ILD 严重拉偏 **`5.238 dB`**（全局 ILD 偏离 **`2.095 dB`**），令佩戴者在街头听错警笛或说话人的真实方向。

> **本小节失效边界**：共享实数掩码虽然对目标声源的 ITF 实现零畸变，但它同时也按相同比例保留了残余干扰的相位，且在目标与强干扰于同一时频点完全能量重叠时，降噪上限弱于带空间约束的双耳多通道维纳滤波器（Binaural MWF-ITF，见姊妹书第 14 章）；高要求助听系统常将“共享掩码 + 双耳多麦复数波束”组合使用。

---

<a name="sec-14-5"></a>

## 14.5 系统选型验收矩阵、全章失效边界与 14 道零 GPU 练习

<a name="sec-14-5-1"></a>

### 14.5.1 五大真实声学场景的硬约束选型与失效边界总表

回到工程落地：面对五花八门的麦克风形态、延迟预算与大模型任务，研发团队不应凭直觉盲目堆叠模型。对照实验 `E14-14` 的确定性硬约束选型器，下表给出五大典型场景的唯一可行前端—全模态架构组合：

| 部署场景 | 麦克风与硬件约束 | 核心延迟红线 | 推荐前端—全模态衔接栈（`E14-14` ID） | 关键防错红线 |
|---|---|---|---|---|
| **1. 开放式助听器 / 通透耳机** | 双耳 2～4 麦，开放式通气耳道 | **`<= 2.0 ms`**（`<5 ms` 梳状墙） | `ULTRA_LOW_LATENCY_HEARABLE`：非对称 STFT / 最小相位因果网络（`1.3 ms`）+ 共享双耳掩码；大模型仅走慢速控制旁路 | 不可把 `20～80 ms` 神经编解码器直接串进耳道直通路径 |
| **2. 远场智能音箱 / 会议室** | 4～8 麦同步阵列或 4 通道 FOA | `20～40 ms` 前端预算 | `FOA_OR_ARRAY_SPATIAL_OMNI`：相干 PCM 域 AEC → WPE → MVDR/FOA 声强接入 Spatial-Omni / 方向性 LLM | 不可先做单通道编码再波束，也不可混缩单声道抹除 FOA 方向 |
| **3. 超轻单麦可穿戴眼镜 / 胸针** | 仅 `1` 支单声道麦克风 + 物理微结构 | `30～50 ms` 前端预算 | `SING_MONAURAL_MICROSTRUCTURE`：`16 kHz` 宽带微结构壳体 + Whisper + LoRA LLM | 避开 `8 kHz` HFP 窄带截断与过度平滑的高频压制 |
| **4. 手机免提全双工 Voice Agent** | `1～2` 支近/中场麦克风 + 外放扬声器 | `<= 32 ms` 前端（保 `<300 ms` V2V） | `SINGLE_MIC_CONTINUOUS_GEN_SE_OA`：线性 AEC + 连续输入增强（LLaSE-G1 / UniPASE）+ 观测回混（$\alpha \approx 0.5\text{–}0.7$） | 不可在未联训 ASR 前裸串激进谱减掩码，也不可省去参考回采 AEC |
| **5. 百万小时预训练语料清洗** | 离线多卡 GPU/TPU 集群 | 离线吞吐优先（追求极低 RTF） | `MIIPHER2_CORPUS_CLEANER`：Miipher-2（冻结 300 语种 USM + 并行适配器 + WaveFit，`RTF = 0.0078`） | 不可使用高 RTF 自回归增强器拖垮集群，须配音素忠实度抽检防止污染训练词表 |

下表将本章六大核心物理与算法机制的一句话可证伪失效边界集中收束，供架构评审与线上排障快速核验：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程补救手段 |
|---|---|---|---|
| **多麦 MVDR 线性波束** | 同步时钟相干 PCM，阵列无空间混叠（$d \le \lambda/2$） | 若各通道先经独立神经编解码器引入 `>= 60°` 随机相位抖动，MVDR 输出 SINR 暴跌 `>14 dB` 且 `-57 dB` 零陷塌陷至 `-12 dB` | 严格遵守“先线性阵列滤波、后神经编解码”级联次序，并开启在线 SRO 补偿 |
| **单麦非线性 SE 直连 ASR / SLM** | 后端识别或语言模型已与该前端端到端联合微调 | 未联训时，激进谱减虽把标准 SDR 推高 `+8.4 dB`，却因正交伪影令 `AB-SDR` 低于原始带噪、ASR 词错率反升 `3` 个百分点 | 加挂零重训观测回混 $\hat{\mathbf{y}} = \alpha\hat{\mathbf{s}} + (1-\alpha)\mathbf{y}$（$\alpha \approx 0.5\text{–}0.7$）或采用 ESPnet-SE++ 联合微调 |
| **离散 token 生成式 SE（SELM 类）** | 中高信噪比且允许轻微音色微调的听感场景 | 当输入信噪比跌至 `<= -5 dB` 时，硬离散量化丢失连续声学置信度，语言模型先验接管并制造近半数流利但错误的音素幻觉 | 改用连续 SSL 输入（LLaSE-G1 / UniSE）+ 低幻觉保真约束（UniPASE）并加 WER 门控 |
| **FOA / AmbiX 空间表征** | 4 通道同步保相传输，单时频点稀疏主导声源 | 将 FOA 混缩为单通道 $W_{\mathrm{FOA}}$ 使方向 Fisher 信息恒为零；独立通道 `90°` 相位失真凭空制造 `0.595` 伪扩散度 | 向空间大模型显式输入有功声强矢量与扩散度（Spatial-Omni / SAIL），或采用联合保相编码 |
| **SING 单麦物理微结构** | `16 kHz` 以上宽带发声目标与校准壳体 | 面对 `1 kHz` 窄带纯音或 `8 kHz` 电话带宽截断（`<= 3.4 kHz`），高频微结构凹口缺失使定位精度由 `98%` 骤降至 `12%`（随机水平） | 保障宽带采集链路（避开蓝牙 HFP），在强窄带工业监测场景改用多麦相位阵列 |
| **开放式助听器神经增强** | 总通路群延迟严格压制在 `<5 ms`（理想 `1～2 ms`） | 延迟一旦放宽至 `12 ms` 或接入 `80 ms` 神经编解码，漏声干涉在 `[300, 4000] Hz` 切出 `44～296` 道 `21.8 dB` 深沟，引发强烈金属染色 | 采用非对称 STFT / 最小相位因果网络（`0.3～1.3 ms`）+ 共享双耳实数掩码（Semantic Hearing） |

<a name="sec-14-5-2"></a>

### 14.5.2 14 道零 GPU 练习（E14-01 ～ E14-14）与 8 段立体声试听复现

本章全部 14 道练习由纯 NumPy 零 GPU 确定性脚本实现，算法核位于 [`spatial_foa_bridge.py`](../codes/chapters/ch14/core/spatial_foa_bridge.py)，统一入口为 [`chapter14_experiments.py`](../codes/chapters/ch14/chapter14_experiments.py)，8 段立体声/双耳试听音频与校验清单由 [`generate_ch14_audio.py`](../codes/chapters/ch14/examples/generate_ch14_audio.py) 确定性合成。在仓库根目录执行以下命令可在 0.5 秒内复现全部 14 组数值结果并完成 8 段 WAV 的字节级校验：

```bash
.venv/bin/python -m codes.chapters.ch14.chapter14_experiments
.venv/bin/python -m codes.chapters.ch14.examples.generate_ch14_audio --check
```

| 练习层级 | 题号范围 | 核心训练主题 |
|---|---|---|
| **基础与核心练习** | [E14-01](#e14-01)～[E14-10](#e14-10)、[E14-14](#e14-14) | 4 麦 ULA 波束与编解码相位破坏、Iwamoto OPD 与观测回混、生成式 SE 低信噪比幻觉与 Miipher-2 预算、FOA 声强定位与坍缩、双耳混淆锥、SING 单麦微结构及场景选型 |
| **★ 进阶与前沿延伸练习** | [E14-11](#e14-11)～[E14-13](#e14-13) | $\mathrm{SO}(3)$ Wigner-D 球谐旋转等变验证、开放式助听器 5 ms 梳状滤波墙与 Semantic Hearing 共享双耳掩码 |

<a id="e14-01"></a>

#### E14-01：姊妹书桥接 —— 4 麦 ULA 延迟求和与无失真 MVDR 对比

**题目**：设 4 麦均匀线阵间距 $d = 0.04\,\mathrm{m}$、工作频率 $f = 2000\,\mathrm{Hz}$、声速 $c = 343\,\mathrm{m/s}$，目标位于 $0^\circ$、强干扰位于 $+45^\circ$，输入干信比 $\mathrm{SIR} = 0\,\mathrm{dB}$、白噪声 $\mathrm{SNR} = 20\,\mathrm{dB}$。按式 `(14-1)`～`(14-2)` 计算原始单麦、延迟求和（DSB）与 MVDR 的输出 SINR 与干扰方向响应，求 MVDR 相对原始单麦及 DSB 的净增益。

**参考答案**：单麦（Mic-0）无空间选择性，在等功率干扰叠加白噪声下输出 SINR 仅为 $-0.043\,\mathrm{dB}$。延迟求和波束虽对准 $0^\circ$ 目标，但主瓣较宽，对 $+45^\circ$ 干扰仅压制 $-7.080\,\mathrm{dB}$，输出 SINR 升至 $7.025\,\mathrm{dB}$。

线性无失真 MVDR 严格满足 $|\mathbf{w}_{\mathrm{MVDR}}^H\mathbf{a}_s| = 1.0000$，并在 $+45^\circ$ 处精准挖出 $-57.254\,\mathrm{dB}$ 深零陷，使输出 SINR 跃升至 $25.076\,\mathrm{dB}$。相较原始单麦与 DSB，MVDR 分别取得 $+25.119\,\mathrm{dB}$ 与 $+18.051\,\mathrm{dB}$ 净增益，同时保持目标波形相位零畸变，为下游全模态模型提供洁净输入。

<a id="e14-02"></a>

#### E14-02：先阵列后编码与独立编解码相位破坏的级联次序

**题目**：沿用 [E14-01](#e14-01) 的 4 麦 MVDR 权重，假设各通道在波束成形前分别经过独立神经音频编解码器，在 $[-\sigma_\phi, +\sigma_\phi]$ 内引入随机相位抖动。取 $\sigma_\phi \in \{0^\circ, 15^\circ, 30^\circ, 60^\circ, 90^\circ\}$ 且每档 300 次蒙特卡洛试验，按式 `(14-3)` 统计各档平均输出 SINR，并求 $\sigma_\phi = 60^\circ$ 时的 SINR 跌落与干扰泄漏电平。

**参考答案**：随着各通道独立相位抖动增大，相干抵消条件迅速瓦解，MVDR 平均输出 SINR 单调滑落：从相干基线 $0^\circ$ 的 $25.076\,\mathrm{dB}$ 依次跌至 $15^\circ$ 的 $20.556\,\mathrm{dB}$、$30^\circ$ 的 $16.845\,\mathrm{dB}$、$60^\circ$ 的 $10.355\,\mathrm{dB}$ 与 $90^\circ$ 的 $5.823\,\mathrm{dB}$。

当相位抖动仅达 $60^\circ$ 时，输出 SINR 便暴跌 $14.721\,\mathrm{dB}$，原本 $-57.254\,\mathrm{dB}$ 的干扰深零陷被抬升至 $-12.377\,\mathrm{dB}$ 严重泄漏。工程系统必须严守“先在相干 PCM 域完成多麦线性阵列滤波，再进入神经编解码或语音大模型”的级联顺序。

<a id="e14-03"></a>

#### E14-03：Iwamoto OPD 正交投影分解与 AB-SDR 伪影惩罚

**题目**：在输入信噪比 $+3\,\mathrm{dB}$ 的 $N = 4096$ 点谐波语音上，按式 `(14-4)`～`(14-6)` 对原始带噪信号、线性 MVDR 输出（$\mathbf{s} + 0.316\mathbf{n}$）与激进非线性增强输出（$0.90\mathbf{s} + 0.14\mathbf{n} + 0.22\mathbf{a}_\perp$）执行正交分解，并计算标准 SDR、残余 SNR、SAR 及 $\lambda_{\mathrm{art}} = 10.0$ 下的伪影加权 AB-SDR，同时校验勾股守恒与正交误差。

**参考答案**：原始带噪与线性 MVDR 均不含正交非线性伪影（伪影功率精确为 $0.0$），故两者的标准 SDR 与 AB-SDR 完全相等：原始信号为 $3.0742\,\mathrm{dB}$，线性 MVDR 同步提升至 $13.0302\,\mathrm{dB}$。

激进非线性增强虽将残余信噪比推高至 $19.1744\,\mathrm{dB}$、把标准 SDR 抬升至 $11.4455\,\mathrm{dB}$（$\mathrm{SAR} = 12.3001\,\mathrm{dB}$），但因引入正交音乐噪声伪影，在 $\lambda_{\mathrm{art}} = 10.0$ 惩罚下 AB-SDR 骤降至 $2.1606\,\mathrm{dB}$，反而不如未增强的原始带噪输入。其勾股守恒误差仅 $9.09 \times 10^{-13}$、最大两两内积正交误差仅 $8.35 \times 10^{-13}$，精准揭示了传统 SDR 与后端 ASR 词错率背离的根源。

<a id="e14-04"></a>

#### E14-04：观测回混（OA）的单调信伪比规律与 U 型 WER 谷底

**题目**：对 [E14-03](#e14-03) 的非线性增强输出施用式 `(14-7)` 的观测回混 $\hat{\mathbf{y}}(\alpha) = \alpha\hat{\mathbf{s}} + (1 - \alpha)\mathbf{y}$，扫描 $\alpha \in \{0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}$。验证式 `(14-8)`～`(14-10)` 的伪影能量 $\alpha^2$ 缩放与目标信伪比单调性，并在 $\lambda_{\mathrm{art}} = 10.0$ 与代理词错率模型下寻找最优回混系数 $\alpha^\star$。

**参考答案**：全扫描区间内，混合信号的正交伪影功率严格服从 $\alpha^2 \|\mathbf{e}_{\mathrm{art}}\|_2^2$ 缩放规律，最大解析误差仅 $1.42 \times 10^{-14}$。随着观测回混比例 $1 - \alpha$ 增大，目标信伪比单调上升，从纯增强（$\alpha = 1.0$）的 $12.2479\,\mathrm{dB}$ 升至 $\alpha = 0.6$ 时的 $17.0890\,\mathrm{dB}$。

后端 ASR 代理词错率随之走出清晰的 U 型曲线：原始带噪（$\alpha = 0$）为 $17.810\%$，纯非线性增强（$\alpha = 1$）因伪影冲击恶化至 $20.809\%$，而在 $\alpha^\star = 0.5$ 处降至谷底 $13.094\%$，同时 AB-SDR 升至 $5.0684\,\mathrm{dB}$。观测回混无需重训后端模型即可有效平抑非线性前端伪影。

<a id="e14-05"></a>

#### E14-05：生成式增强低信噪比音素幻觉悬崖对比

**题目**：在 $\mathbb{R}^4$ 单位超球面的 8 音素原型与结构化双元语言模型先验上（60 句、每句 16 帧），横跨 $\mathrm{SNR} \in \{-10, -5, 0, +5, +10\}\,\mathrm{dB}$ 对比判别式 MMSE 收缩、硬离散 token 输入 SELM 与连续特征混合输入（LLaSE-G1 / UniPASE）的离流形均方误差、干净目标重建 MSE、音素错误率与先验驱动幻觉率。

**参考答案**：在 $-5\,\mathrm{dB}$ 低信噪比下，判别式收缩到最近原型的离流形 MSE 为 $0.1271$（干净目标重建 MSE 为 $0.1851$，听感浑浊），而两条生成式路线均严格落在声学流形上（离流形 MSE 恒为 $0.0$），但干净目标重建 MSE 分别为 $0.3917$（SELM）与 $0.2495$（连续混合）。硬离散输入 SELM 在量化阶段丢弃了连续声学不确定度，致使强语言模型先验在低信噪比全面接管：$-10\,\mathrm{dB}$ 时幻觉率达 $58.78\%$，$-5\,\mathrm{dB}$ 时仍高达 $48.22\%$（音素错误率 $71.15\%$）。

保留连续高斯声学似然并克制先验权重的混合路线将幻觉率压低逾三倍：$-10\,\mathrm{dB}$ 降至 $28.56\%$，$-5\,\mathrm{dB}$ 降至 $15.11\%$（音素错误率同步降至 $50.42\%$）；当信噪比升至 $+5\,\mathrm{dB}$ 时，混合路线音素错误率更由 SELM 的 $26.77\%$ 大幅降至 $2.60\%$。生产级生成式增强应保留连续 SSL 证据并设声学保真约束。

<a id="e14-06"></a>

#### E14-06：Miipher-2 百万小时语料清洗预算与 URGENT 指标裂谷

**题目**：核算在 64 卡加速器集群上离线清洗 $1{,}000{,}000$ 小时预训练语料时，Miipher-2（$\mathrm{RTF} = 0.0078$）对比典型自回归生成增强模型（$\mathrm{RTF} = 0.15$）的总卡时、墙钟天数与加速比。再于 6 系统 URGENT 风格对照面板上计算侵入式 SI-SDR（$[14.8, 13.9, 12.6, 10.2, 8.9, 7.4]\,\mathrm{dB}$）与人类盲听 MOS（$[3.55, 3.68, 4.18, 4.35, 4.12, 3.95]$）的 Spearman 秩相关系数。

**参考答案**：清洗百万小时语料时，Miipher-2 仅需 $10^6 \times 0.0078 = 7{,}800$ 加速器小时，折合 64 卡墙钟时间 $7800 / (64 \times 24) = 5.08$ 天；而 $\mathrm{RTF} = 0.15$ 的自回归模型需耗费 $150{,}000$ 加速器小时，即 $97.66$ 天，Miipher-2 带来 $19.23\times$ 吞吐加速。

在 6 系统质量评测面板上，侵入式波形指标 SI-SDR 与人类盲听 MOS 的 Spearman 秩相关系数跌至负值 $\rho_S = -0.4857$。这是因为判别式模型靠保相位刷高 SI-SDR 却残留粗糙感，而生成式重合成微调了波形相位导致 SI-SDR 下滑、却显著提升听感自然度。大规模清洗需兼顾超低 RTF 与非侵入式/音素保真双轨验收。

<a id="e14-07"></a>

#### E14-07：AmbiX（ACN/SN3D）一阶全景声有功声强 3D 定位与扩散度

**题目**：按式 `(14-12)`～`(14-15)` 对三组自由场平面波方向 $(45^\circ, 0^\circ)$、$(-60^\circ, 30^\circ)$ 与 $(135^\circ, -20^\circ)$ 编码为 4 通道 AmbiX FOA 信号 $[W_{\mathrm{FOA}}, Y, Z, X]^\top$，求 STFT 有功声强矢量的 3D 到达角与最大大圆角误差及扩散度 $\psi$；再构造 24 个斐波那契球面均匀分布的独立声源合成各向同性漫反射场，求其扩散度。

**参考答案**：对三组自由场单声源，有功声强矢量精确指向真实三维到达方向，三组恢复结果依次为 $(45.0^\circ, 0.0^\circ)$、$(-60.0^\circ, 30.0^\circ)$ 与 $(135.0^\circ, -20.0^\circ)$，最大三维大圆角误差为 $0.0000^\circ$，扩散度 $\psi$ 均为精确的 $0.0000$，印证纯平面波满足 $\|\bar{\mathbf{I}}_a\|_2 = \bar{E}$。

在 24 源斐波那契球面各向同性漫反射场中，来自四面八方的声强矢量彼此抵消而声能累加，测得全局扩散度 $\psi = 0.9783$（$0.978337$），逼近理想漫反射极限 $1$。将有功声强矢量与扩散度显式输入全模态模型，可同时赋予模型三维定向与混响感知能力。

<a id="e14-08"></a>

#### E14-08：单声道混缩空间坍缩与独立通道编码伪扩散度公式

**题目**：取位于 $(45^\circ, 20^\circ)$ 的 AmbiX FOA 声源，验证：（1）完整 4 通道恢复误差；（2）仅保留全向通道 $W_{\mathrm{FOA}}$ 时与其它方向波形的 $L_2$ 差异及式 `(14-16)` 的方向 Fisher 信息；（3）4 通道等权标量平均在 $(30^\circ, 15^\circ)$ 与 $(60^\circ, 15^\circ)$ 两方向上的波形差异；（4）对 4 通道 STFT 独立注入 $45^\circ$ 与 $90^\circ$ 随机相位抖动时的实测扩散度，并与式 `(14-17)`～`(14-18)` 的理论公式核对。

**参考答案**：完整 4 通道 FOA 定位误差为 $0.0000^\circ$。一旦丢弃三偶极子仅保留单通道 $W_{\mathrm{FOA}}$，不同方向对应的单声道波形 $L_2$ 差精确为 $0.0$，方向 Fisher 信息恒为 $0.0$；即便做 4 通道标量平均，$(30^\circ, 15^\circ)$ 与 $(60^\circ, 15^\circ)$ 因共享相同 $u_x + u_y + u_z$ 仍产生精确 $0.0$ 的波形差异，形成球面等值锥歧义。

当 4 个通道分别经过非保相编码器引入独立随机相位误差时，有功声强被因子 $\operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$ 衰减：在 $45^\circ$ 抖动下实测伪扩散度为 $0.1864$，在 $90^\circ$（$\pi/2$）抖动下升至 $0.5954$，与闭合理论值 $1 - (2/\pi)^2 = 0.5947$ 高度吻合。空间音频链路必须保留 4 通道相干相位，杜绝独立单通道编解码或盲目混缩。

<a id="e14-09"></a>

#### E14-09：双耳混淆锥（ITD / ILD）对比 4 通道 FOA 单帧无歧义定位

**题目**：按式 `(14-11)` 的 Woodworth 球头公式，取头半径 $a_{\mathrm{head}} = 0.0875\,\mathrm{m}$、声速 $c = 343\,\mathrm{m/s}$，计算方位角 $+45^\circ$、$+135^\circ$ 与 $-45^\circ$ 处的双耳时间差 ITD 及其前后混淆差；再利用 4 虚拟扬声器将 FOA 解码为 $16\,\mathrm{kHz}$ 双耳立体声，求 $+45^\circ$、$-45^\circ$ 与单声道混缩下的双耳声级差 ILD，并与 4 通道 FOA 区分 $+45^\circ$ 和 $+135^\circ$ 的结果对比。

**参考答案**：由侧向角对称性 $\sin(45^\circ) = \sin(135^\circ) = \sqrt{2}/2$，Woodworth 公式在 $+45^\circ$ 与 $+135^\circ$ 处给出完全相同的 $\tau_{\mathrm{ITD}} = +0.3807\,\mathrm{ms}$（差值精确 $0.0\,\mathrm{ms}$），构成典型的双耳前后混淆锥；$-45^\circ$ 则对称翻转至 $-0.3807\,\mathrm{ms}$。

FOA 双耳解码在 $+45^\circ$ 与 $-45^\circ$ 处分别形成精确镜像的头影声级差 $+4.688\,\mathrm{dB}$ 与 $-4.688\,\mathrm{dB}$，若输入被混缩为单声道则立即坍缩至 $0.000\,\mathrm{dB}$。相比静态双耳仅凭 ITD 无法分辨前后，4 通道 FOA 借助 $X$ 轴前后偶极子符号，单帧即可无歧义还原 $45.0^\circ$ 与 $135.0^\circ$。

<a id="e14-10"></a>

#### E14-10：SING 单麦物理微结构定位与窄带/电话带宽失效边界

**题目**：依据式 `(14-19)` 的单麦克风非对称声学腔体微结构模型（仅 $1$ 支麦克风，8 方位扇区、每扇区 25 次试验、$15\,\mathrm{dB}$ 信噪比），分别统计在 $16\,\mathrm{kHz}$ 宽带语音（覆盖 $0.1\text{–}7.8\,\mathrm{kHz}$）、$8\,\mathrm{kHz}$ 电话带宽截断（$\le 3.4\,\mathrm{kHz}$）以及 $1\,\mathrm{kHz}$ 窄带纯音三种输入下的扇区定位准确率与平均绝对角误差，并解释失效机理。

**参考答案**：SING 微结构靠随方位角唯一漂移的三组高频腔体共振凹口（$2.0\text{–}6.8\,\mathrm{kHz}$）编码空间方位。在 $16\,\mathrm{kHz}$ 宽带语音激励下，单麦即可精准读出三凹口指纹，8 扇区准确率高达 $98.0\%$，平均角误差仅 $1.57^\circ$。

一旦链路受蓝牙 HFP 或电话网截断至 $3.4\,\mathrm{kHz}$ 以下，三组凹口中有两组被直接切除，准确率暴跌至 $58.5\%$、平均角误差恶化至 $39.60^\circ$；面对能量仅集中在 $1\,\mathrm{kHz}$ 的窄带纯音，声波完全未照亮微结构凹口频段，准确率坍塌至接近随机猜测的 $12.0\%$（均误 $86.40^\circ$）。单麦微结构方案高度依赖全宽带声学激励，窄带场景仍须回退多麦相位阵列。

<a id="e14-11"></a>

#### E14-11：★ $\mathrm{SO}(3)$ Wigner-D 球谐旋转等变与能量不变性检验

**题目**：对位于 $(35^\circ, 15^\circ)$ 的 AmbiX FOA 声源，按式 `(14-20)`～`(14-24)` 构造两组一般三维欧拉旋转 $\mathbf{R}_1(40^\circ, -20^\circ, 15^\circ)$ 与 $\mathbf{R}_2(-55^\circ, 25^\circ, -10^\circ)$ 及对应 $4 \times 4$ 变换矩阵 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$。检验矩阵正交误差、行列式、群同态误差、有功声强矢量相对等变误差，以及总声能与扩散度的旋转不变误差，并给出旋转后的三维到达角。

**参考答案**：数值检验在双精度机器零级全部精确闭合：$\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_1)$ 的正交误差 $\|\mathbf{D}_1^\top \mathbf{D}_1 - \mathbf{I}_4\|_\infty = 2.22 \times 10^{-16}$，行列式严格等于 $1.0$；复合旋转的群同态误差 $\|\mathbf{D}(\mathbf{R}_2\mathbf{R}_1) - \mathbf{D}(\mathbf{R}_2)\mathbf{D}(\mathbf{R}_1)\|_\infty = 1.11 \times 10^{-16}$。

对编码信号施加 $\mathbf{D}_1$ 旋转后，有功声强矢量严格满足 $\mathbf{I}_a(\mathbf{D}_1\mathbf{B}) = \mathbf{R}_1\mathbf{I}_a(\mathbf{B})$，相对等变误差仅 $8.66 \times 10^{-17}$；总声能密度与扩散度相对误差均为精确 $0.0$，声源到达角由 $(35.0^\circ, 15.0^\circ)$ 精准变换至 $(77.5524^\circ, 39.8134^\circ)$。头显与机器人端可直接利用该闭式变换做零畸变头动补偿与等变数据增强。

<a id="e14-12"></a>

#### E14-12：★ 开放式助听器 5 ms 声学梳状滤波墙定量扫描

**题目**：在开放式助听器直达漏声增益 $g_d = 1.0$、处理通路增益 $g_p = 0.85$ 的声学叠加模型式 `(14-25)`～`(14-27)` 下，针对通路总延迟 $\tau_p \in \{1, 2, 5, 12, 80\}\,\mathrm{ms}$ 五档设置，分别计算首个频谱凹口 $f_{\mathrm{notch},0}$、相邻凹口间距 $\Delta f$、语音频带 $[300, 4000]\,\mathrm{Hz}$ 内凹口总数及峰谷深度，判断各档是否突破 $5\,\mathrm{ms}$ 物理延迟墙。

**参考答案**：由于 $g_d = 1.0$ 与 $g_p = 0.85$ 固定，所有延迟档位均产生高达 $20\log_{10}((1 + 0.85)/(1 - 0.85)) = 21.82\,\mathrm{dB}$ 的恒定峰谷深度，但延迟决定了凹口在语音频带内的密集程度：

- **$1\,\mathrm{ms} / 2\,\mathrm{ms} / 5\,\mathrm{ms}$（墙内安全区）**：首凹口依次位于 $500 / 250 / 100\,\mathrm{Hz}$，凹口间距 $1000 / 500 / 200\,\mathrm{Hz}$，闭区间 $[300, 4000]\,\mathrm{Hz}$ 内依次为 $4 / 7 / 19$ 道凹口。其中 $5\,\mathrm{ms}$ 在 $300\,\mathrm{Hz}$ 端点恰落一凹口，严格内部 $(300, 4000)\,\mathrm{Hz}$ 为 $18$ 道，而 $1.5\,\mathrm{ms}$ 助听器 DSP 为 $6$ 道；$1\text{–}2\,\mathrm{ms}$ 几乎无金属染色。
- **$12\,\mathrm{ms} / 80\,\mathrm{ms}$（破墙失真区）**：首凹口下探至 $41.67\,\mathrm{Hz}$ 与 $6.25\,\mathrm{Hz}$，间距缩窄至 $83.33\,\mathrm{Hz}$ 与 $12.5\,\mathrm{Hz}$，在语音频带内密集切出 $44$ 道与 $296$ 道深沟（$80\,\mathrm{ms}$ 神经编解码同时跨越 $20\,\mathrm{ms}$ Haas 回声门限）。开放式助听器直通路径不可串联常规 20–80 ms 神经编解码器，必须采用 1–2 ms 非对称因果网络。

<a id="e14-13"></a>

#### E14-13：★ Semantic Hearing 共享双耳实数掩码对比独立分耳掩码

**题目**：在 $16\,\mathrm{kHz}$、时长 $0.40\,\mathrm{s}$（24 帧 STFT）的双耳鸡尾酒会混合场景中，目标位于 $+45^\circ$（参考目标 ILD 为 $+3.279\,\mathrm{dB}$）、干扰位于 $-40^\circ$，混合输入 SINR 为 $-3.582\,\mathrm{dB}$。按式 `(14-28)`～`(14-29)` 比较共享双耳实数掩码 $M_{\mathrm{shared}}[k, \ell]$ 与左右耳独立维纳掩码的输出 SINR、全局 ILD 误差与时频点能量加权 ILD 畸变。

**参考答案**：左右耳独立维纳掩码虽能各自压榨局部信噪比，将输出 SINR 提升至 $6.082\,\mathrm{dB}$（较共享掩码的 $4.741\,\mathrm{dB}$ 高出 $1.341\,\mathrm{dB}$），却因在各时频点对左右耳施以不等缩放，引发严重的双耳空间线索畸变：全局 ILD 偏移达 $2.095\,\mathrm{dB}$，时频点加权 ILD 误差更飙升至 $5.238\,\mathrm{dB}$，令佩戴者产生目标声像飘移与空间撕裂感。

反观 Semantic Hearing 共享实数掩码，分子分母同乘 $M_{\mathrm{shared}}[k, \ell]$ 严格约去，在取得 $+8.323\,\mathrm{dB}$ 稳健 SINR 净增益的同时，将时频点 ILD 畸变压至机器精度 $7.46 \times 10^{-8}\,\mathrm{dB}$（全局跨频带加权微差仅 $0.365\,\mathrm{dB}$）。可穿戴双耳听觉增强须优先守护双耳传递函数不变性，避免以空间坍塌换取微弱单耳 SNR。

<a id="e14-14"></a>

#### E14-14：五大真实声学场景的前端—全模态硬约束架构选型

**题目**：利用本章硬约束路由决策器，为以下五大真实场景给出唯一可行的前端—全模态衔接栈标识与算法延迟边界：（1）开放式助听器（预算 $2.0\,\mathrm{ms}$、2 麦、需空间定位）；（2）远场会议室（$40\,\mathrm{ms}$、4 麦、需空间定位）；（3）单麦可穿戴眼镜（$50\,\mathrm{ms}$、1 麦、需空间定位）；（4）免提手机全双工智能体（$40\,\mathrm{ms}$、1 麦、非空间）；（5）百万小时离线语料清洗。

**参考答案**：依据物理硬件与硬延迟闸门，五大场景分别路由至唯一可行且全部通过可行性校验的架构组合：

1. **开放式助听器**：路由至 `ULTRA_LOW_LATENCY_HEARABLE`（$1.3\,\mathrm{ms}$ 算法延迟），采用非对称 STFT 因果网络与共享双耳掩码，避开 5 ms 梳状墙。
2. **远场会议室**：路由至 `FOA_OR_ARRAY_SPATIAL_OMNI`（$20.0\,\mathrm{ms}$），在相干 PCM 域串联 AEC、WPE 与 MVDR/FOA 声强编码接入空间全模态模型。
3. **单麦可穿戴眼镜**：路由至 `SING_MONAURAL_MICROSTRUCTURE`（$30.0\,\mathrm{ms}$），依托 16 kHz 宽带非对称壳体微结构解码空间凹口。
4. **免提手机全双工智能体**：路由至 `SINGLE_MIC_CONTINUOUS_GEN_SE_OA`（$32.0\,\mathrm{ms}$），以线性 AEC 衔接连续输入增强与观测回混保护后端识别。
5. **百万小时离线清洗**：路由至 `MIIPHER2_CORPUS_CLEANER`（离线 $0.0\,\mathrm{ms}$ 实时延迟约束），凭借冻结多语 USM 与并行适配器实现万倍吞吐清洗。

---

## 延伸阅读与核心文献

1. Luo, Y., & Mesgarani, N. (2019). *Conv-TasNet: Surpassing Ideal Time-Frequency Magnitude Masking for Speech Separation*. IEEE/ACM TASLP, `arXiv:1809.07454`.
2. Subakan, C., Ravanelli, M., Cornell, S., Bronzi, M., & Zhong, J. (2021). *Attention is All You Need in Speech Separation* (SepFormer). IEEE ICASSP 2021, `arXiv:2010.13154`.
3. Iwamoto, K., Ochiai, T., Delcroix, M., Ikeshita, R., Sato, H., Araki, S., & Katagiri, S. (2022). *How Bad Are Artifacts?: Analyzing the Impact of Speech Enhancement Errors on ASR*. Interspeech 2022, `arXiv:2201.06685`.
4. Leng, Y., Chen, Z., Guo, J., Liu, H., Chen, J., et al. (2022). *BinauralGrad: A Two-Stage Conditional Diffusion Probabilistic Model for Binaural Audio Synthesis*. NeurIPS 2022, `arXiv:2205.14807`.
5. Lu, Y.-J., Chang, X., Li, C., Zhang, W., Cornell, S., Ni, Z., Wang, Z.-Q., & Watanabe, S. (2022). *ESPnet-SE++: Speech Enhancement for Robust Speech Recognition, Translation, and Understanding*. `arXiv:2207.09514`.
6. Richter, J., Welker, S., Lemercier, J.-M., Lay, B., & Gerkmann, T. (2023). *Speech Enhancement and Dereverberation with Diffusion-based Generative Models* (SGMSE+, MIT). IEEE/ACM TASLP, `arXiv:2208.05830`; Lemercier, J.-M., Richter, J., Welker, S., & Gerkmann, T. (2023), *StoRM: A Diffusion-based Stochastic Regeneration Model for Speech Enhancement and Dereverberation*, `arXiv:2212.11851`.
7. Liu, H., Kong, Q., Tian, Q., Zhao, Y., Wang, D., Huang, C., & Wang, Y. (2022). *VoiceFixer: Toward General Speech Restoration with Neural Vocoder*. `arXiv:2109.13731`; `arXiv:2204.05841`.
8. Wang, Z.-Q., Cornell, S., Choi, S., Lee, Y., Kim, B.-Y., & Watanabe, S. (2023). *TF-GridNet: Integrating Full- and Sub-Band Modeling for Speech Separation*. IEEE/ACM TASLP, `arXiv:2211.12433`.
9. Yu, J., Luo, Y., Chen, H., Gu, R., & Weng, C. (2023). *High Fidelity Speech Enhancement with Band-split RNN* (BSRNN). `arXiv:2212.00406`; Luo, Y., & Yu, J. (2023), *Music Source Separation with Band-split RNN*, `arXiv:2209.15174`.
10. Audio Engineering Society (2022). *AES69-2022: AES Standard for File Exchange — Spatial Acoustic Data File Format (SOFA 2.1)*.
11. Schröter, H., Escalante-B., A. N., Rosenkranz, T., & Maier, A. (2023). *DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement* (DeepFilterNet3). `arXiv:2305.08227`.
12. Liu, X., Kong, Q., Zhao, Y., Liu, H., Yuan, Y., et al. (2023). *Separate Anything You Describe* (AudioSep). `arXiv:2308.05037`.
13. Liu, H., Chen, K., Tian, Q., Wang, W., & Plumbley, M. D. (2023). *AudioSR: Versatile Audio Super-Resolution at Scale*. `arXiv:2309.07314`.
14. Liu, A. H., Le, M., Vyas, A., Shi, B., Tjandra, A., & Hsu, W.-N. (2024). *Generative Pre-training for Speech with Flow Matching* (SpeechFlow). ICML 2024, `arXiv:2310.16338`.
15. Veluri, B., Itani, M., Chan, J., Yoshioka, T., & Gollakota, S. (2023). *Semantic Hearing: Programming Acoustic Scenes with Binaural Hearables*. ACM UIST 2023, `arXiv:2311.00320`.
16. Wang, Z., Zhu, X., Zhang, Z., Lv, Y., Jiang, N., Zhao, G., & Xie, L. (2024). *SELM: Speech Enhancement Using Discrete Tokens and Language Models*. IEEE ICASSP 2024, `arXiv:2312.09747`; Yang, H., Su, J., Kim, M., & Jin, Z. (2024), *Genhancer: High-Fidelity Speech Enhancement via Generative Modeling on Discrete Codec Tokens*, Interspeech 2024.
17. Zhao, S., Ma, Y., Ni, C., Zhang, C., Wang, H., et al. (2024). *MossFormer2: Combining Transformer and RNN-Free Recurrent Network for Enhanced Time-Domain Monaural Speech Separation* (`ClearerVoice-Studio`, Apache-2.0). IEEE ICASSP 2024, `arXiv:2312.11825`.
18. Vinnikov, A., Ivry, A., Hurvitz, A., Abramovski, I., Koubi, S., Gurvich, I., et al. (2024). *NOTSOFAR-1 Challenge: New Datasets, Baseline, and Tasks for Distant Meeting Transcription*. `arXiv:2401.08887`; Cornell, S., Park, T., Huang, S., Boeddeker, C., Chang, X., ... & Watanabe, S. (2024), *The CHiME-8 DASR Challenge for Generalizable and Array Agnostic Distant Automatic Speech Recognition and Diarization*, `arXiv:2407.16447`.
19. Zheng, Z., Peng, P., Ma, Z., Chen, X., Choi, E., & Harwath, D. (2024). *BAT: Learning to Reason about Spatial Sounds with Large Language Models* (Spatial-AST & BAT). ICML 2024, `arXiv:2402.01591`.
20. Ma, H., Peng, Z., Li, X., Shao, M., Wu, X., & Liu, J. (2024). *CLAPSep: Leveraging Contrastive Pre-trained Model for Multi-Modal Query-Conditioned Target Sound Extraction*. IEEE/ACM TASLP, `arXiv:2402.17455`.
21. Ochiai, T., Iwamoto, K., Delcroix, M., Ikeshita, R., Sato, H., Araki, S., & Katagiri, S. (2024). *Rethinking Processing Distortions: Disentangling the Impact of Speech Enhancement Errors on Speech Recognition Performance* (AB-SDR). `arXiv:2404.14860`.
22. Li, X., Wang, Q., & Liu, X. (2024). *MaskSR: Masked Language Model for Full-Band Speech Restoration*. `arXiv:2406.02092`.
23. Tang, C., Yu, W., Sun, G., Chen, X., Tan, T., Li, W., Lu, L., Ma, Z., & Zhang, C. (2024). *Can Large Language Models Understand Spatial Audio?* `arXiv:2406.07914`.
24. Tang, B., Zeng, B., & Li, M. (2024). *TSELM: Target Speaker Extraction using Discrete Tokens and Language Models*. `arXiv:2409.07841`.
25. Wu, H., & Braun, S. (2024). *Ultra-Low Latency Speech Enhancement - A Comprehensive Study*. `arXiv:2409.10358`.
26. Devnani, B., Seto, S., Aldeneh, Z., Toso, A., Menyaylenko, E., et al. (2024). *Learning Spatially-Aware Language and Audio Embeddings* (ELSA). `arXiv:2409.11369`.
27. Xu, M., Li, K., Chen, G., & Hu, X. (2025). *TIGER: Time-frequency Interleaved Gain Extraction and Reconstruction for Efficient Speech Separation*. ICLR 2025, `arXiv:2410.01469`.
28. Sun, P., Cheng, S., Li, X., Ye, Z., Liu, H., et al. (2024). *Both Ears Wide Open: Towards Language-Driven Spatial Audio Generation* (SpatialSonic). `arXiv:2410.10676`.
29. Zhang, J., Yang, J., Fang, Z., Wang, Y., Zhang, Z., Wang, Z., Fan, F., & Wu, Z. (2025). *AnyEnhance: A Unified Generative Model with Prompt-Guidance and Self-Critic for Voice Enhancement*. `arXiv:2501.15417`.
30. Yao, J., Liu, H., Chen, C., Hu, Y., Chng, E. S., & Xie, L. (2025). *GenSE: Generative Speech Enhancement via Language Models using Hierarchical Modeling*. `arXiv:2502.02942`.
31. Wang, Y., Zhan, H., Liu, L., Zeng, R., Guo, H., Zheng, J., Zhang, Q., Zhang, S., & Wu, Z. (2025). *Metis: A Foundation Speech Generation Model with Masked Generative Pre-training*. `arXiv:2502.03128`.
32. Kang, B., Zhu, X., Zhang, Z., Ye, Z., Liu, M., Wang, Z., Zhu, Y., Ma, G., Chen, J., Xiao, L., Weng, C., Xue, W., & Xie, L. (2025). *LLaSE-G1: Incentivizing Generalization Capability for LLaMA-based Speech Enhancement*. `arXiv:2503.00493`.
33. Tang, B., et al. (2025). *LauraTSE: Target Speaker Extraction using Auto-Regressive Decoder-Only Language Models*. `arXiv:2504.07402`.
34. Mishra, A., Roy, N., et al. (2025). *Spatial Audio Processing with Large Language Model on Wearable Devices* (SING). `arXiv:2504.08907`.
35. Liu, H., et al. (2025). *OmniAudio: Generating Spatial Audio from 360-Degree Video*. `arXiv:2504.14906`.
36. Karita, S., Koizumi, Y., Zen, H., Ishikawa, H., Scheibler, R., & Bacchiani, M. (2025). *Miipher-2: A Universal Speech Restoration Model for Million-Hour Scale Data Restoration*. Google DeepMind, `arXiv:2505.04457`.
37. Wang, Z., Xie, L., et al. (2025). *FlowSE: Efficient and High-Quality Speech Enhancement via Flow Matching* (`arXiv:2505.19476`); Lee, S., et al. (2025). *FlowSE: Flow Matching-based Speech Enhancement* (`arXiv:2508.06840`).
38. Liang, S., Markovic, D., Gebru, I. D., Krenn, S., Xu, C., & Richard, A., et al. (2025). *BinauralFlow: A Causal and Streamable Approach for High-Quality Binaural Speech Synthesis with Flow Matching Models*. Meta, `arXiv:2505.22865`.
39. Zhang, W., Saijo, K., Li, C., et al. (2025–2026). *URGENT Speech Enhancement Challenges*: 2024 Lessons (`arXiv:2506.01611`), Interspeech 2025 (`arXiv:2505.23212`), and ICASSP 2026 (`arXiv:2601.13531`).
40. Chen, M., et al. (2025). *SAVVY: Spatial Awareness via Audio-Visual LLMs through Seeing and Hearing*. `arXiv:2506.05414`.
41. Xie, J., Lin, J., Huang, Y., Vuong, T., Lin, Z., Yang, Z., Su, P., Rawat, P., Srivastava, S., Sun, M., & Metze, F. (2025). *Thinking in Directivity: Speech Large Language Model for Multi-Talker Directional Speech Recognition*. Meta, `arXiv:2506.14973`.
42. Jiang, X., Gamper, H., & Braun, S. (2025). *Sci-Phi: A Large Language Model Spatial Audio Descriptor*. `arXiv:2510.05542`.
43. Yan, H., Liu, C., Xue, S., Liang, X., Liu, Y., Kong, Y., & Xue, Z. (2025). *UniSE: A Unified Framework for Decoder-Only Autoregressive LM-Based Speech Enhancement*. Alibaba Group, `arXiv:2510.20441`.
44. Shi, B., Tjandra, A., Hoffman, J., Wang, H., Wu, Y.-C., et al. (2025). *SAM Audio: Segment Anything in Audio*. Meta, `arXiv:2512.18099`.
45. Lin, J., Pan, J., Li, R., Sun, M., Liu, Y., Hassan, A., Zheng, J., & Metze, F. (2026). *Equipping LLM with Directional Multi-Talker Speech Understanding Capabilities*. Meta, `arXiv:2602.07211`.
46. Rong, X., et al. (2026). *UniPASE: A Generative Model for Universal Speech Enhancement with High Fidelity and Low Hallucinations*. Nanjing University, `arXiv:2604.14606`.
47. Zhu, Z., Chen, Y., Shao, Y., Bo, L., Zhao, Z., et al. (2026). *Spatial-Omni: Spatial Audio Understanding Integration in Multimodal LLMs via FOA Encoding*. `arXiv:2606.10738`.
48. Chen, D., He, J., KV, G., Venkatesh, S. B., & Zhu, B. (2026). *Audible World Models: Spatially Aware Sound Generation for 3D Worlds*. NeurIPS 2026, `arXiv:2609.38444`.
49. Luo, Z., Wu, J., Ma, H., Zhou, Y., Gan, W.-S., & Wang, W. (2026). *SAIL: Spatial Audio Intelligence with Large Language Models via Disentangled Acoustic-Spatial Encoding and Dual-Stream Q-Former*. `arXiv:2609.34347`.
50. Kim, S.-B., Lee, J.-M., Jung, J., Oh, H.-B., Ryu, H., Harwath, D., & Oh, T.-H. (2026). *Hear, Localize, and Reason: Spatially Aware Scene Understanding for Audio-Visual LLMs* (HLR-LLM). `arXiv:2610.21588`.
