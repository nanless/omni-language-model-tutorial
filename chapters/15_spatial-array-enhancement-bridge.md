# 第 15 章 扩展专题 Ⅰ：空间音频、麦克风阵列前端衔接与生成式语音增强

🌐 **简体中文** ｜ [English](../chapters_en/15_spatial-array-enhancement-bridge.md)

前十四章已经建立起全模态与语音语言模型的底层表征、核心任务、实时对话工程、训练对齐与评测验收体系。从本章起进入第四部分——**前沿扩展专题**，首先正面回答真实物理世界落地的第一道大门：**当语音来自混响会议室、街头噪声、多人交叠的鸡尾酒会、智能眼镜或开放式助听器时，经典麦克风阵列前端应当如何与神经音频编解码器及全模态大模型精密衔接**。

本教程与姊妹书《麦克风阵列信号处理》构成完整的“物理声学前端 $\to$ 全模态智能主干”双书体系。在真实部署现场，工程师常遭遇两类看似反直觉的挫折：把现成的单通道神经降噪模块直接串在 Whisper 或语音大模型之前，客观感知分（PESQ、SI-SDR）涨了一大截，下游词错率（WER）却反比原始带噪音频更差；把四通道全景声录音混缩为单声道送入多模态大模型，模型无论参数多大，对声源方位与仰角的判断都会瞬间退化为随机猜测。

本章沿着“阵列衔接与 SE-ASR 失配机制 $\to$ 生成式语音增强与修复 $\to$ 空间音频大模型、FOA 与单麦微结构 $\to$ 球谐旋转等变与助听器低延迟墙 $\to$ 选型验收与 14 道零 GPU 练习”五条主线层层推进，先用极小手算直觉立住物理画面，再展开严谨方程与工程边界。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 3（Gate 3）**，默认读者已掌握第 2 章的 STFT 与梅尔频谱、第 3 章的神经音频编解码器、第 11 章的全双工回声与打断机制，以及第 12 章的实时语音智能体延迟预算。正文采用双轨编排：**§15.1～§15.3 与 §15.5** 为核心主干；首遍阅读可跳过标有 [★★ 进阶选读] 的 **§15.4**（旋转等变、助听器低延迟墙与双耳掩码）。
>
> **配套代码、音频与交互实验**：纯 NumPy 零 GPU 算法核位于 [`spatial_foa_bridge.py`](../codes/chapters/ch15/core/spatial_foa_bridge.py)，14 道练习入口为 [`chapter15_experiments.py`](../codes/chapters/ch15/chapter15_experiments.py)，配套 8 段双耳与增强对比立体声 WAV（[`generate_ch15_audio.py`](../codes/chapters/ch15/examples/generate_ch15_audio.py)，建议佩戴耳机试听），以及零安装的浏览器交互实验 [**Lab 6（面板 B：FOA 方位罗盘与单声道坍缩实时试听）**](../assets/readme/lab/lab06_quantization_vram_spatial.html)。

> **本章核心归属与姊妹书防重复边界**：本章集中剖析**生成式语音增强与修复**（SELM、LLaSE-G1、UniSE、Miipher-2、UniPASE）、**空间音频大模型与 FOA/AmbiX 接口**（Spatial-AST/BAT、Spatial-Omni、SING）及**助听器 `<5 ms` 声学延迟墙与 Semantic Hearing**。传统麦克风阵列算法的完整推导归口姊妹书《麦克风阵列信号处理》，高阶 $\mathrm{SO}(3)$ Wigner-D 球谐理论详见[附录 C §22.4](22_appendix-advanced-math.md#sec-22-4)。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 物理麦克风阵列波束形成、SE–ASR 失配与观测叠加桥接（[§15.1](#sec-15-1)） | 式 (15-1) ～ 式 (15-10) | 图 130、图 69 | [`E15-01`](#e15-01) ～ [`E15-04`](#e15-04) |
| 生成式语音增强与带宽扩展修复的幻觉边界（[§15.2](#sec-15-2)） | —（承接流匹配速度场） | 图 162 | [`E15-05`](#e15-05)、[`E15-06`](#e15-06) |
| 双耳 ITD/ILD 前后锥混淆、一阶全景声 FOA/AmbiX 与 SELD（[§15.3](#sec-15-3)） | 式 (15-11) ～ 式 (15-19) | 图 153、图 70、图 131 | [`E15-07`](#e15-07) ～ [`E15-10`](#e15-10) |
| FOA 球谐 $\mathrm{SO}(3)$ 旋转等变、助听器 `<5 ms` 梳状滤波墙与语义听觉（[§15.4](#sec-15-4)） | 式 (15-20) ～ 式 (15-29) | 图 71 | [`E15-11`](#e15-11) ～ [`E15-14`](#e15-14) |

---

<a name="sec-15-1"></a>

## 15.1 姊妹书物理阵列前端与全模态模型的系统衔接

把传统声学前端和现代全模态大模型简单拼在一起，常被误解为“老算法给新模型做个前菜”。事实恰恰相反：声波传播的时空几何规律决定了一批物理信息在单通道波形或离散语音 token 空间里根本无法凭空恢复。

先看一个最具体的落地画面：**一间 12 平方米的玻璃会议室中央放着一台 4 麦智能音箱，背面扬声器正在播放大模型回复，正前方有主讲人发言，右侧 $45^\circ$ 还有同事在翻书和低声插话**。如果把其中任意一支麦克风的波形直接送入神经编解码器与全模态大模型，系统会同时撞上三道物理死结：

1. **扬声器回声死结**：模型会把自己的外放声音当成用户打断，立刻闭嘴或自言自语；
2. **空间方向死结**：单支麦克风分不清正前方主讲人与右侧插话者谁是目标；
3. **房间混响拖尾死结**：玻璃墙面反复反射拉长尾音，把清辅音糊成一片。

只有在架构层明确物理阵列与神经网络各自不可替代的分工边界，端到端系统才能在远场、混响和全双工外放场景下同时兼顾低词错率与高听感自然度。

<a name="sec-15-1-1"></a>

### 15.1.1 姊妹书阵列前端到全模态大模型的三阶段接口地图

姊妹书《麦克风阵列信号处理》涵盖 9 大物理前端模块。若你此前没有阵列信号处理背景，无需死背二十多个英文缩写，只需把它们归入**三道按物理因果排列的关卡**——先消已知回声、再按空间几何提人声、最后适配硬件与可穿戴边缘：

| 物理阶段与姊妹书章节 | 核心任务与代表算法（详参姊妹书） | 在全模态大模型与 Voice Agent 中的不可替代作用 |
|---|---|---|
| **阶段 1 · 消已知回声与混响**<br>第 6 章 AEC · 第 7 章 WPE | 声学回声消除（AEC，如自适应滤波）与线性去混响（WPE，跳过保护间隔 $\Delta$） | 全双工对话（第 11 章）与远场音箱的生命线：先剔除已知扬声器回声与晚期反射拖尾，保住清辅音瞬态与共振峰 |
| **阶段 2 · 几何定向与空间分离**<br>第 4 章 DOA · 第 5 章波束 · 第 8～9 章分离/追踪 | 声源定位（GCC-PHAT/SRP-PHAT）、线性波束（DSB/MVDR）、盲分离与轨迹追踪 | 最安全的前端降噪层：靠多麦几何相位差压制旁向干扰而不引入非线性频谱孔洞，并为空间大模型提供 3D 方向线索 |
| **阶段 3 · 硬件同步与可穿戴边缘**<br>第 10～11 章实时工程 · 第 14～15 章空间/提取 | 级联次序、采样率频偏（SRO）补偿、一阶全景声（FOA）、微阵列与条件目标提取 | 守住前端 `10～30 ms` 延迟预算（为第 12 章 `<300 ms` 轮次留余量），直连本章 `§15.2` 条件提取、`§15.3` FOA 与 `§15.4` 助听器 |

> **零基础术语速记**：首次见到表内缩写只需记住四个主力名字——**AEC** 消音箱回声，**WPE** 消房间回音拖尾，**MVDR** 是保持目标方向不变形的线性空间滤波器，**SRO** 是两支独立晶振麦克风之间的微小采样率漂移。其余细分算法（如 MUSIC、ILRMA、Kalman）均属于这三阶段的工具箱变体，需要时回查姊妹书即可。

由此提炼出一条贯穿全章的**系统协同总原则**：**线性物理前端解决几何与因果可分离问题**（扬声器已知参考回声、不同空间方向的并发干扰、房间晚期指数拖尾），**神经大模型后端解决语义与流形先验问题**（极低信噪比下的音素恢复、宽带修复、多模态指令理解与全双工轮次决策）。

<a name="sec-15-1-2"></a>

### 15.1.2 线性空域滤波 vs. 神经编解码相位破坏：为何必须“先阵列、后编码”

在多设备边缘部署或云端网关设计中，常出现一种看似省带宽的方案：先把阵列里每一支麦克风的信号各自通过 Mimi 或 EnCodec 压缩成低码率离散 token，再传到云端解码后做波束形成。然而波动物理立刻指出：**对各通道独立实施神经编解码会系统性摧毁通道间相位一致性，导致空域零陷彻底坍塌**。下面给出严格定量证明。

均匀线性阵列之所以能在目标方向保持原声不失真、同时在旁向干扰方向挖出深达数十 dB 的空域零陷，依赖的是声波到达相邻麦克风之间精确到微秒级的路径差。

为什么路径差会变成复数指数？把两支相距 $d$ 的麦克风排在 $x$ 轴上，远场声波从偏离法线 $\theta$ 角的方向斜射过来，到达后一支麦克风要多走一小段直角三角形斜边投影 $\Delta r = d\sin\theta$。这段路程除以声速 $c$ 就是到达时延 $\Delta\tau = \frac{d\sin\theta}{c}$；而在 STFT 频域中，时域延迟 $\Delta\tau$ 精确等价于乘上一个单位复数旋转因子 $e^{-\mathrm{j}2\pi f\Delta\tau}$——这正是**导向矢量（Steering Vector）**的来历。

线性波束形成器通过精确复数权重对齐目标相位、反相抵消干扰相位；而单通道神经音频编解码器的训练目标偏向对数幅度谱与单耳感知，并不会锁死跨通道亚毫秒级绝对相位。一旦各麦分别经过独立量化与声码器重建，通道间相位出现随机抖动，原本精确对消的干扰波束便四散泄漏，甚至把目标人声自己相消。


考虑一根经典 $M_{\mathrm{mic}} = 4$ 支麦克风的均匀线性阵列（ULA），阵元间距 $d = 0.04\ \mathrm{m}$，声速 $c = 343.0\ \mathrm{m/s}$，工作频率 $f = 2{,}000\ \mathrm{Hz}$（半波长 $\lambda/2 = 0.08575\ \mathrm{m} > d$，无空间栅瓣混叠）。设阵元坐标为 $x_m = m d$（$m = 0, 1, 2, 3$），远场平面波到达角 $\theta = 0^\circ$ 为法线正前方，$\theta > 0^\circ$ 偏向右侧：

- **正前方目标 $\theta_s = 0^\circ$**：各麦路程差为 $0$，导向矢量 $\mathbf{a}_s = [1, 1, 1, 1]^\top$。
- **右侧强干扰 $\theta_i = +45^\circ$**：相邻阵元时延差 $\Delta\tau_i = \frac{0.04 \sin 45^\circ}{343} \approx 8.246 \times 10^{-5}\ \mathrm{s}$，对应相邻相位差 $\Delta\varphi_i = 2\pi \cdot 2000 \cdot \Delta\tau_i \approx 1.036\ \mathrm{rad}$（约 $59.37^\circ$），导向矢量 $\mathbf{a}_i = [1, e^{-\mathrm{j}1.036}, e^{-\mathrm{j}2.073}, e^{-\mathrm{j}3.109}]^\top$。
- **功率设定**：目标功率 $\sigma_s^2 = 1$、干扰功率 $\sigma_i^2 = 1$（输入信干比 $\mathrm{SIR}_{\mathrm{in}} = 0\ \mathrm{dB}$）、各麦独立白噪声 $\sigma_n^2 = 0.01$（输入信噪比 $20\ \mathrm{dB}$）。

单麦（Mic 0）毫无方向选择性，输入信干噪比 $\mathrm{SINR}_0 = 10\log_{10}\frac{1}{1 + 0.01} = \mathbf{-0.043\ \mathrm{dB}}$。

现在手算最朴素的**延迟求和波束（DSB）** $\mathbf{w}_{\mathrm{DSB}} = \frac{1}{4}[1,1,1,1]^\top$：它对目标保持 $|\mathbf{w}_{\mathrm{DSB}}^H \mathbf{a}_s| = 1$；对 $+45^\circ$ 干扰，相当于把 4 根每次顺时针转 $59.37^\circ$ 的单位小箭头首尾相加再除以 4：

$$\mathbf{w}_{\mathrm{DSB}}^H \mathbf{a}_i = \frac{1}{4}\bigl[(1 + 0.509 - 0.482 - 1.000) - \mathrm{j}(0 + 0.860 + 0.876 + 0.032)\bigr] \approx 0.007 - 0.442\mathrm{j}.$$

这根合矢量的长度平方为 $0.007^2 + 0.442^2 \approx \mathbf{0.1959}$（仅衰减 `-7.080 dB`），因为 4 根等长箭头没能闭合回原点，剩余干扰仍很强，输出 SINR 仅升至 `7.025 dB`。相比之下，下面推导的 **MVDR** 会精心调整 4 根箭头的长短与转角，让目标方向的 4 根箭头依然稳稳加出 `1.0`，同时把 $+45^\circ$ 干扰的 4 根箭头掰成一条几乎闭合的多边形——合矢量模长压到 `0.00137`（功率衰减 **`-57.254 dB`**）！


对远场窄带 STFT 频点 $f = k f_s / N_{\mathrm{FFT}}$，4 麦观测矢量模型为：

$$\mathbf{x}[k, \ell] = \mathbf{a}_s(f)\,S[k, \ell] + \mathbf{a}_i(f)\,I[k, \ell] + \mathbf{n}[k, \ell] \tag{15-1}$$

其中干扰加噪声空间协方差矩阵为 $\mathbf{R}_n = \sigma_i^2 \mathbf{a}_i \mathbf{a}_i^H + \sigma_n^2 \mathbf{I}_{M_{\mathrm{mic}}}$。最小方差无失真响应（MVDR）波束形成器在满足目标方向**严格无失真约束** $\mathbf{w}^H \mathbf{a}_s = 1$ 的前提下，最小化输出干扰与噪声总功率 $\mathbf{w}^H \mathbf{R}_n \mathbf{w}$。

构造拉格朗日函数 $\mathcal{J}(\mathbf{w}, \lambda) = \mathbf{w}^H \mathbf{R}_n \mathbf{w} - \lambda(\mathbf{w}^H \mathbf{a}_s - 1)$。对复向量求极值采用 **Wirtinger 梯度**——直观上把 $\mathbf{w}$ 与其共轭 $\mathbf{w}^*$ 视作两个独立变量，对 $\mathbf{w}^*$ 求导就像实数空间里求 $\nabla_{\mathbf{w}}(\mathbf{w}^\top \mathbf{R}_n \mathbf{w})$ 一样直接消去左侧 $\mathbf{w}^H$：

$$\begin{aligned}
\nabla_{\mathbf{w}^*}\mathcal{J} &= \mathbf{R}_n \mathbf{w} - \lambda \mathbf{a}_s = \mathbf{0} \implies \mathbf{w} = \lambda \mathbf{R}_n^{-1} \mathbf{a}_s, \\
\mathbf{w}^H \mathbf{a}_s &= 1 \implies \lambda^* (\mathbf{a}_s^H \mathbf{R}_n^{-1} \mathbf{a}_s) = 1 \implies \lambda = \frac{1}{\mathbf{a}_s^H \mathbf{R}_n^{-1} \mathbf{a}_s}, \\
\mathbf{w}_{\mathrm{MVDR}} &= \frac{\mathbf{R}_n^{-1} \mathbf{a}_s}{\mathbf{a}_s^H \mathbf{R}_n^{-1} \mathbf{a}_s}.
\end{aligned} \tag{15-2}$$

由于 $\mathbf{w}_{\mathrm{MVDR}}$ 在每个频点仅做线性复数加权且恒满足 $\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_s = 1$，目标说话人的相位与频谱包络被原封不动送往后端大模型。

为什么 $\mathbf{R}_n^{-1}$ 能挖出如此深的零陷？对秩 1 加单位阵结构的 $\mathbf{R}_n$ 应用 Sherman–Morrison 求逆恒等式，可得 $\mathbf{R}_n^{-1} = \sigma_n^{-2}\bigl(\mathbf{I}_{M_{\mathrm{mic}}} - \frac{\sigma_i^2}{\sigma_n^2 + M_{\mathrm{mic}}\sigma_i^2}\mathbf{a}_i\mathbf{a}_i^H\bigr)$。

将该式代入式 `(15-2)` 与 $\mathbf{a}_i$ 做内积，立刻看出 $\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_i \propto \frac{\sigma_n^2}{\sigma_n^2 + M_{\mathrm{mic}}\sigma_i^2}(\mathbf{a}_s^H \mathbf{a}_i)$。

代入本例参数，$(\sigma_n^2/(M_{\mathrm{mic}}\sigma_i^2))^2 = (0.01/4)^2 \approx -52\ \mathrm{dB}$，再乘导向内积因子便给出实验 `E15-01` 中的 **`-57.254 dB`** 干扰零陷与 **`25.076 dB`** 输出 SINR（相对单麦净增 `+25.119 dB`，相对 DSB 净增 `+18.051 dB`）。

现在检验反例：如果先对 4 支麦克风分别执行独立神经音频编解码，各通道在频点 $f$ 引入独立相位抖动 $\Delta\phi_m \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$，等效导向矢量变为 $\tilde{\mathbf{a}}_i = \mathbf{a}_i \odot e^{\mathrm{j}\Delta\boldsymbol{\phi}}$。将干扰输出功率展开为对角项与交叉项：

$$\bigl|\mathbf{w}_{\mathrm{MVDR}}^H \tilde{\mathbf{a}}_i\bigr|^2 = \sum_{m=0}^{M_{\mathrm{mic}}-1} |w_m|^2 |a_{i,m}|^2 + \sum_{m \ne m'} w_m^* w_{m'} a_{i,m} a_{i,m'}^* e^{\mathrm{j}(\Delta\phi_m - \Delta\phi_{m'})}.$$

利用交叉项拆分恒等式 $\sum_{m \ne m'} w_m^* w_{m'} a_{i,m} a_{i,m'}^* = |\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_i|^2 - \sum_{m=0}^{M_{\mathrm{mic}}-1} |w_m|^2 |a_{i,m}|^2$，并代入 $|a_{i,m}|^2 = 1$。

因各麦相位误差独立且 $\mathbb{E}[e^{\mathrm{j}\Delta\phi_m}] = \frac{\sin\sigma_\phi}{\sigma_\phi} \triangleq \operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi)$，交叉项取期望乘 $\operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$、对角项保持权重 $1$，合并同类项得到闭合律：

$$\mathbb{E}\!\left[\bigl|\mathbf{w}_{\mathrm{MVDR}}^H \tilde{\mathbf{a}}_i\bigr|^2\right] = \left|\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_i\right|^2 \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi) + \bigl(1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)\bigr)\,\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2 \tag{15-3}$$

式 `(15-3)` 揭示了相位失配的两重惩罚：第一项按 $\operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$ 衰减原本的精确零陷，第二项则按 $1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$ 把整个干扰能量乘以权重范数平方 $\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2$ 直接灌入输出端。

**退化极限自检**：当编解码绝对保相（$\sigma_\phi \to 0$）时，$\operatorname{sinc}_{\mathrm{rad}}(0) = 1$，第二项归零，完整恢复 `-57.254 dB` 零陷；当独立声码器彻底打乱相位（$\sigma_\phi \to \pi$）时，$\operatorname{sinc}_{\mathrm{rad}}(\pi) = 0$，零陷消失，空间滤波器退化为只按权重范数漏能量的无方向混合器。

式 `(15-3)` 预测线性功率的期望。以 `E15-02` 的同一批 300 次试验为例，令 $P$ 为干扰功率增益。在 `60°`、种子 1402 下，先平均再取对数得 $10\log_{10}\bar P=-10.0703$ dB，先逐次转成 dB 再平均得 $\overline{10\log_{10}P}=-12.3774$ dB。对数为凹函数，后者低 2.3071 dB。下表的泄漏与 SINR 均按逐次分贝取平均。

| 独立通道编解码相位抖动 $\sigma_\phi$ | MVDR 目标平均幅值 $\mathbb{E}[\lvert\mathbf{w}^H\tilde{\mathbf{a}}_s\rvert]$ | 干扰零陷泄漏均值（dB） | 输出平均 SINR（dB） | 相对相干 PCM 的 SINR 损失（dB） |
|---:|---:|---:|---:|---:|
| **`0°`（先波束，后编码）** | **`1.0000`** | **`-57.254`** | **`25.076`** | `0.000` |
| `15°`（轻度相位抖动） | `0.9923` | `-23.545` | `20.556` | `-4.520` |
| `30°`（中度编解码失真） | `0.9642` | `-18.719` | `16.845` | `-8.231` |
| `60°`（典型神经声码器） | `0.8598` | `-12.377` | `10.355` | **`-14.721`** |
| `90°`（低码率独立 RVQ） | `0.7201` | `-9.674` | `5.823` | **`-19.253`** |

哪怕仅有 `15°` 的微小跨通道相位抖动，干扰零陷便从 `-57.25 dB` 抬升至 `-23.55 dB`；抖动达到 `60°` 时，MVDR 输出 SINR 暴跌 **`14.721 dB`**，且目标人声自身被相消近 `14%`。因此，多麦前端必须遵循刚性级联律：**相干多麦原始 PCM → AEC → WPE → 线性 MVDR/空域提取 → 神经音频编解码器 / 全模态大模型**。


![图130 麦克风阵列物理前端（AEC/WPE/MVDR）到神经编解码与全模态大模型的系统衔接图](../figures/fig130_concept_array_to_omni_bridge.png)

> **图 130 三步导读（由顶到底、从左到右看懂物理前端到全模态大模型的接口分工）**：
>
> 1. **先看顶部端到端张量流**：`M=4` 同步麦原始波形 `(4, 16000)` 必须先经线性 MVDR 波束收敛为相位无损单通道 `(1, 16000)`，再过衔接层（OA 回混或生成式增强），最后才压成 `12.5 Hz` 神经编解码序列（10 秒音频仅 125 帧）——严守“先阵列、后编码”。
> 2. **再看三栏模块分工**：① **物理域**（左蓝框）在同源时钟下执行 AEC、WPE 与无失真 MVDR（图内方向图 `d(θ_0)` 对应正文导向矢量 $\mathbf{a}_s$）；② **衔接层**（中绿框）专门化解单麦非线性 SE 的 Iwamoto OPD 伪影——路径 A 用式 `(15-7)` 观测回混 $\hat{\mathbf{y}} = \alpha\hat{\mathbf{s}} + (1-\alpha)\mathbf{y}$（回混率 $\omega = 1-\alpha$）救回 ASR，路径 B 转向 SELM / UniSE / Miipher-2 生成式流形重建；③ **全模态域**（右紫框）交给 Whisper/AuT 或 Mimi/Qwen 驱动 Thinker-Talker，并可把语义先验反哺前端。
> 3. **最后盯住底部红条警示**：只要进入开放式助听器耳道场景，`10 ms` 级延迟就会在耳膜前切出密集梳状滤波凹口，直通通路必须压在 `< 5 ms` 以内（详见 `§15.4.2`）。

> **本节失效边界**：当多支麦克风采用独立廉价晶振且存在 `>50 ppm` 未补偿采样率频偏（SRO），或高频超越半波长间距（$d > \lambda/2$）引发空间栅瓣混叠时，即使尚未经过编解码器，跨通道相干性也会在数百毫秒内失效，须先执行姊妹书第 12 章的在线 SRO 重采样补偿并约束高频孔径。

<a name="sec-15-1-3"></a>

### 15.1.3 SE-ASR 失配悖论：Iwamoto 正交投影分解（OPD）与观测回混（OA）

多麦阵列并非总能配备；在手机或单麦录音中，工程师常在 Whisper 或语音大模型前端串联 Conv-TasNet（`arXiv:1809.07454`）、Demucs 或 DeepFilterNet3（`arXiv:2305.08227`）等单通道降噪模型。然而业界反复遇到一个反直觉现象——**SE-ASR 失配悖论（SE-ASR Mismatch）**：单通道降噪明明把听感和 PESQ / SI-SDR 提高了许多分贝，下游 ASR 或 Speech LLM 的词错率却不降反升。

Iwamoto 等人（Interspeech 2022，`arXiv:2201.06685`）以正交投影分解（OPD）分析增强误差。Ochiai 等人（2024，`arXiv:2404.14860`）提出伪影加权信号失真比（AB-SDR），在训练目标中加大对伪影的惩罚。


把一段 $16{,}000$ 采样的 1 秒语音想象成 $16{,}000$ 维空间里的一根箭。原始带噪观测 $\mathbf{y} = \mathbf{s} + \mathbf{n}$ 虽然吵杂，但它完全躺在“干净语音 $\mathbf{s}$”与“自然背景噪声 $\mathbf{n}$”张成的**二维物理平面**里——就像画纸本身。经过海量多条件噪声预训练的现代语音编码器（Whisper、WavLM、Qwen-AuT）早已见过这张画纸上的平稳底噪，抗噪韧性极强。

然而，单通道非线性时频掩码在强压低信噪比频点时，会凭空雕凿出自然界从未出现过的**非线性处理伪影**——孤立跳动的“水泡状”音乐噪声、被硬切空的清辅音擦音孔洞与相位撕裂。从几何上看，这些伪影垂直刺出画纸平面，落在信号与噪声子空间的**正交补空间**里。这类畸变可能影响语音识别。下文的模拟词错率给伪影功率分配了残余噪声功率十倍的权重，真实影响需要用识别实验测量。


把 $16{,}000$ 维空间浓缩为 3 维便于手算：设干净语音 $\mathbf{s} = [1.0, 0.0, 0.0]^\top$，噪声 $\mathbf{n} = [0.2, 1.0, 0.0]^\top$；此处特意令 $\mathbf{s}^\top \mathbf{n} = 0.2 \ne 0$ 以检验非正交样本，二者仍张成前两维“地面” $x\text{-}y$ 平面。设非线性单麦增强器输出 $\hat{\mathbf{s}} = 0.8\mathbf{s} + 0.25\mathbf{n} + [0, 0, 0.4]^\top = [0.85, 0.25, 0.40]^\top$，第三维 `[0, 0, 0.4]` 就是刺出地面的刺耳音乐噪声伪影：

1. **投影到语音轴** $\operatorname{span}\{\mathbf{s}\}$：$\mathbf{s}_{\mathrm{target}} = \frac{\mathbf{s}^\top \hat{\mathbf{s}}}{\|\mathbf{s}\|_2^2}\mathbf{s} = [0.85, 0.0, 0.0]^\top$，目标功率 $P_t = 0.7225$。
2. **投影到地面** $\operatorname{span}\{\mathbf{s}, \mathbf{n}\}$：$\mathbf{p}_{sn} = [0.85, 0.25, 0.0]^\top$；一般非坐标轴情形下，最小二乘投影算子 $\mathbf{P}_{sn} = \mathbf{A}(\mathbf{A}^\top \mathbf{A})^{-1}\mathbf{A}^\top$ 同样给出垂足。
3. **拆分残余噪声与垂直伪影**：$\mathbf{e}_{\mathrm{noise}} = \mathbf{p}_{sn} - \mathbf{s}_{\mathrm{target}} = [0.0, 0.25, 0.0]^\top$（功率 $P_n = 0.0625$）；$\mathbf{e}_{\mathrm{art}} = \hat{\mathbf{s}} - \mathbf{p}_{sn} = [0.0, 0.0, 0.40]^\top$（功率 $P_a = 0.1600$）。
4. **能量守恒与分数反差**：三者两两垂直，$P_t + P_n + P_a = 0.7225 + 0.0625 + 0.1600 = 0.9450 = \|\hat{\mathbf{s}}\|_2^2$。标准 $\mathrm{SDR} = 10\log_{10}(0.7225 / 0.2225) = +5.115\ \mathrm{dB}$ 看似不错，但按伪影惩罚系数 $\lambda_{\mathrm{art}} = 10$ 算 $\mathrm{AB\text{-}SDR}$，立刻暴跌至 $10\log_{10}\frac{0.7225}{0.0625 + 10 \times 0.1600} = \mathbf{-3.619\ \mathrm{dB}}$！

**神奇的 1 行解药（OA 回混手算）**：现在把原始带噪观测 $\mathbf{y} = \mathbf{s} + \mathbf{n} = [1.2, 1.0, 0.0]^\top$（注意其第三维伪影严格为 `0`！）与增强输出 $\hat{\mathbf{s}}$ 按对半权重 $\alpha = 0.5$ 线性相加：

$$\hat{\mathbf{y}}(0.5) = 0.5\,\hat{\mathbf{s}} + 0.5\,\mathbf{y} = [1.025,\ 0.625,\ 0.200]^\top.$$

看清刚刚发生了什么：**目标功率从 $0.85^2 = 0.7225$ 反而涨到 $1.025^2 = 1.0506$，而第三维伪影功率从 $0.40^2 = 0.1600$ 暴降四倍至 $0.20^2 = 0.0400$**！目标信伪比（$\mathrm{SAR}_{\mathrm{tgt}}$）瞬间从 $6.55\ \mathrm{dB}$ 猛增 `+7.65 dB` 至 **`14.19 dB`**，$\mathrm{AB\text{-}SDR}$ 也从 `-3.619 dB` 逆转为 **`+1.235 dB`**——无需重训任何神经网络，一行加法就压死了 OOD 伪影。


令原始带噪观测为 $\mathbf{y} = \mathbf{s} + \mathbf{n} \in \mathbb{R}^N$，矩阵 $\mathbf{A} = [\mathbf{s}, \mathbf{n}] \in \mathbb{R}^{N \times 2}$ 列满秩。定义一维语音正交投影 $\mathbf{P}_s = \frac{\mathbf{s}\mathbf{s}^\top}{\|\mathbf{s}\|_2^2}$ 与二维物理子空间正交投影 $\mathbf{P}_{sn} = \mathbf{A}(\mathbf{A}^\top \mathbf{A})^{-1}\mathbf{A}^\top$。

由于 $\operatorname{span}\{\mathbf{s}\} \subset \operatorname{col}(\mathbf{A})$，两算子满足复合恒等式 $\mathbf{P}_s \mathbf{P}_{sn} = \mathbf{P}_s$。对任意增强输出 $\hat{\mathbf{s}}$，OPD 正交分解为：

$$\begin{aligned}
\mathbf{s}_{\mathrm{target}} &= \mathbf{P}_s \hat{\mathbf{s}} = \gamma_s \mathbf{s}, \qquad \gamma_s = \frac{\mathbf{s}^\top \hat{\mathbf{s}}}{\|\mathbf{s}\|_2^2}, \\
\mathbf{e}_{\mathrm{noise}} &= (\mathbf{P}_{sn} - \mathbf{P}_s)\,\hat{\mathbf{s}}, \\
\mathbf{e}_{\mathrm{art}} &= (\mathbf{I}_N - \mathbf{P}_{sn})\,\hat{\mathbf{s}}.
\end{aligned} \tag{15-4}$$

三者精确相加还原 $\hat{\mathbf{s}} = \mathbf{s}_{\mathrm{target}} + \mathbf{e}_{\mathrm{noise}} + \mathbf{e}_{\mathrm{art}}$。检验两两内积：

- $\mathbf{s}_{\mathrm{target}}^\top \mathbf{e}_{\mathrm{noise}} = \hat{\mathbf{s}}^\top \mathbf{P}_s (\mathbf{P}_{sn} - \mathbf{P}_s)\hat{\mathbf{s}} = \hat{\mathbf{s}}^\top (\mathbf{P}_s - \mathbf{P}_s)\hat{\mathbf{s}} = 0$；
- $\mathbf{s}_{\mathrm{target}}^\top \mathbf{e}_{\mathrm{art}} = \hat{\mathbf{s}}^\top \mathbf{P}_s(\mathbf{I}_N - \mathbf{P}_{sn})\hat{\mathbf{s}} = 0$，且 $\mathbf{e}_{\mathrm{noise}}^\top \mathbf{e}_{\mathrm{art}} = 0$。

由此即使在有限长非正交样本上，**勾股能量守恒恒精确成立**：

$$\|\hat{\mathbf{s}}\|_2^2 = \|\mathbf{s}_{\mathrm{target}}\|_2^2 + \|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \|\mathbf{e}_{\mathrm{art}}\|_2^2. \tag{15-5}$$

以下给出残余信噪比 $\mathrm{SNR}_{\mathrm{res}}$、目标信伪比 $\mathrm{SAR}_{\mathrm{tgt}}$ 和伪影加权分数 $\mathrm{AB\text{-}SDR}$。Ochiai 等（`arXiv:2404.14860`）的式 (18) 最小化分数的相反数。把原文的伪影幅度系数记作 $b>1$，在本例正交分解下，伪影功率系数为 $\lambda_{\mathrm{art}}=b^2$。

$$\begin{aligned}
\mathrm{SNR}_{\mathrm{res}} &= 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2}, \qquad
\mathrm{SAR}_{\mathrm{tgt}} = 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \\
\mathrm{AB\text{-}SDR}(\lambda_{\mathrm{art}}) &= 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \lambda_{\mathrm{art}}\|\mathbf{e}_{\mathrm{art}}\|_2^2}.
\end{aligned} \tag{15-6}$$

无需重训前端增强或后端大模型，Iwamoto 等人提出的**观测回混（Observation Adding, OA）**只做一行零算力线性混合——按权重 $\alpha \in [0, 1]$ 将增强语音 $\hat{\mathbf{s}}$ 与原始带噪观测 $\mathbf{y} = \mathbf{s} + \mathbf{n}$ 相加：

$$\hat{\mathbf{y}}(\alpha) = \alpha\,\hat{\mathbf{s}} + (1 - \alpha)\,\mathbf{y}, \qquad \alpha \in [0, 1]. \tag{15-7}$$

下面零跳步证明为什么这行简单公式能够**单调提升信伪比并挽救下游语音大模型**：

1. 因为原始观测 $\mathbf{y} = \mathbf{s} + \mathbf{n} \in \operatorname{col}(\mathbf{A})$，故 $(\mathbf{I}_N - \mathbf{P}_{sn})\mathbf{y} = \mathbf{0}$——原始带噪波形的非线性伪影严格为零。
2. 对 $\hat{\mathbf{y}}(\alpha)$ 施加伪影投影算子，伪影矢量严格按 $\alpha$ 线性缩放：

$$\mathbf{e}_{\mathrm{art}}(\alpha) = (\mathbf{I}_N - \mathbf{P}_{sn})\bigl(\alpha\hat{\mathbf{s}} + (1 - \alpha)\mathbf{y}\bigr) = \alpha\,\mathbf{e}_{\mathrm{art}} \implies \|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2 = \alpha^2 \|\mathbf{e}_{\mathrm{art}}\|_2^2. \tag{15-8}$$

3. 令 $c=\mathbf{s}^\top\mathbf{n}/\|\mathbf{s}\|_2^2$。由投影的线性性，$\mathbf P_s\mathbf y=\mathbf s+\mathbf P_s\mathbf n=(1+c)\mathbf s$。上例 $c=0.2$，目标系数为 $0.5\times0.85+0.5\times1.2=1.025$，故加权分数为 $10\log_{10}(1.025^2/(0.625^2+10\times0.2^2))=1.235$ dB。仅在正交情形 $c=0$ 才简化为 $0.925$。一般情形为

$$\mathbf{s}_{\mathrm{target}}(\alpha) = \mathbf{P}_s\bigl(\alpha\hat{\mathbf{s}} + (1 - \alpha)\mathbf{y}\bigr) = \bigl(\alpha\gamma_s + (1 - \alpha)(1+c)\bigr)\,\mathbf{s}. \tag{15-9}$$

4. 将式 `(15-8)` 与式 `(15-9)` 相除，得到目标信伪比的精确闭合解析式：

$$\frac{\|\mathbf{s}_{\mathrm{target}}(\alpha)\|_2^2}{\|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2} = \left(\gamma_s + (1+c)\frac{1 - \alpha}{\alpha}\right)^{\!2}\,\frac{\|\mathbf{s}\|_2^2}{\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \qquad \alpha \in (0, 1]. \tag{15-10}$$

令原始观测权重 $\omega=1-\alpha$。在 $\gamma_s>0$、$1+c>0$、初始伪影功率非零时，$\omega/(1-\omega)$ 在 $[0,1)$ 上严格递增，式 `(15-10)` 中的目标信伪比也严格递增。但为什么 AB-SDR 与下游 WER 会走出内部极小值的 U 型曲线？

对 $\hat{\mathbf{y}}(\alpha)$ 施加残余噪声投影算子 $(\mathbf{P}_{sn}-\mathbf{P}_s)$，可得闭合式 $\mathbf{e}_{\mathrm{noise}}(\alpha) = \alpha\mathbf{e}_{\mathrm{noise}} + (1-\alpha)\mathbf{n}_\perp$，其中 $\mathbf{n}_\perp = (\mathbf{P}_{sn}-\mathbf{P}_s)\mathbf{n}$ 为正交于干净语音的底噪分量。

在低相关区 $\langle \mathbf{e}_{\mathrm{noise}}, \mathbf{n}_\perp\rangle \approx 0$ 下，伪影加权失真代价等于 $\alpha^2(\|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \lambda_{\mathrm{art}}\|\mathbf{e}_{\mathrm{art}}\|_2^2) + (1-\alpha)^2\|\mathbf{n}_\perp\|_2^2$。

对该二次函数求导归零，得到唯一内部最优点 $\alpha^\star = \frac{\|\mathbf{n}_\perp\|_2^2}{\|\mathbf{n}_\perp\|_2^2 + \|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \lambda_{\mathrm{art}}\|\mathbf{e}_{\mathrm{art}}\|_2^2} \in (0, 1)$；当 $\lambda_{\mathrm{art}} \to \infty$ 时 $\alpha^\star \to 0$，解释了 U 型谷底成因（实际词错率仍须独立评测）。

**数值复算（`E15-03` 与 `E15-04`）**。原论文在单人和多人场景选用的幅度系数分别为 1.5 和 2.0。为演示伪影惩罚如何改变排序，`E15-04` 自设功率权重 $\lambda_{\mathrm{art}}=10$。本例用 $\mathrm{WER}_{\mathrm{proxy}}=5.0+26.0\,P_n/P_t+260.0\,P_a/P_t$ 计算模拟词错率（%）。十倍权重来自算例设定，不能据此推断 Whisper 的实际敏感度。

- $\alpha = 1$（$\omega = 0$，纯激进 SE）：残余噪声最低（`SNR_res = 19.1744 dB`），标准 $\mathrm{SDR} = 11.4455\ \mathrm{dB}$ 比原始带噪高出 `+8.37 dB`；但正交伪影令 `AB-SDR` 骤跌 **`-9.3 dB`** 至 **`2.1606 dB`**，代理 WER 从 **`17.810%`** 恶化至 **`20.809%`**。
- $\alpha = 0$（$\omega = 1$，纯原始带噪）：伪影功率精确归零（`0.0`），但残余噪声保持高位（`WER = 17.810%`）。
- 中间最优区间（`E15-04`）：扫描 $\alpha \in [0, 1]$ 走出清晰 **U 型 WER 曲线**（伪影二次缩放最大解析误差仅 `1.42e-14`）：

| 增强权重 $\alpha$（回混权重 $\omega = 1-\alpha$） | 标准 SDR（dB） | 残余信噪比 $\mathrm{SNR}_{\mathrm{res}}$（dB） | 目标信伪比 $\mathrm{SAR}_{\mathrm{tgt}}$（dB） | AB-SDR（dB） | ASR 代理 WER（%） |
|---:|---:|---:|---:|---:|---:|
| `0.0`（$\omega = 1.0$，纯原始带噪） | `3.074` | `3.074` | $+\infty$（无伪影） | `3.074` | `17.810` |
| `0.4`（$\omega = 0.6$，偏保守回混） | `6.205` | `6.358` | `20.806` | `5.026` | `13.173` |
| **`0.5`（$\omega = 0.5$，粗网格最优）** | `7.171` | `7.482` | `18.771` | **`5.068`** | **`13.094`** |
| `0.6`（$\omega = 0.4$，工程甜点） | `8.203` | `8.804` | `17.089` | `4.852` | `13.507` |
| `0.8`（$\omega = 0.2$，轻度回混） | `10.283` | `12.418` | `14.391` | `3.755` | `15.951` |
| `1.0`（$\omega = 0.0$，纯激进 SE） | **`11.446`** | **`19.174`** | `12.248` | `2.161` | **`20.809`**（不如原始） |

对比同场景下线性 MVDR 波束形成（`E15-03`）：MVDR 在保持伪影功率精确为 **`0.0`** 的前提下，将标准 SDR 与 AB-SDR 同步推高至 **`13.030 dB`**。NOTSOFAR-1 和 CHiME-8（`arXiv:2401.08887`、`2407.16447`）都评测远场会议转写。工程上可先试多麦线性空间滤波。若只能用单麦非线性增强，可比较观测回混（OA）与前后端联合训练（如 ESPnet-SE++，`arXiv:2207.09514`）的下游词错率。


![图69 SE-ASR 失配悖论：Iwamoto 正交投影分解、观测回混（OA）单调增 SAR 与 U 型 WER 曲线](../figures/fig69_ch14_se_asr_opd_oa.png)

> **图 69 两步导读（`(a) → (b)` 完整拆解 SE-ASR 失配与 OA 挽救机制）**：
>
> 1. **先看 `(a)` 左图（OPD 分解柱状对比）**：最左原始带噪与最右线性 MVDR 均零非线性伪影，故浅蓝标准 SDR 与深蓝 AB-SDR 高度完全相等（`3.07 / 3.07 dB` 与 `13.03 / 13.03 dB`）；唯独中间的非线性单麦 SE 出现剧烈落差——标准 SDR 冲高至 `11.45 dB`，AB-SDR 却因正交伪影骤跌 `-9.3 dB` 至 `2.16 dB`，反逊于未降噪原声！
> 2. **再看 `(b)` 右图（观测回混 OA 权衡曲线）**：横轴为原始观测回混比例 $\omega = 1 - \alpha$（最左 `0.0` 为纯 SE、最右 `1.0` 为纯原声）。绿虚线信伪比 SAR 从左到右严格单调爬升；红实线 ASR 词错率走出清晰 U 型，两端分别因伪影重（`20.8%`）与噪声重（`17.8%`）而偏高，在连续细扫最优点 `ω* = 0.53 (α* = 0.47)` 触底 **`13.07%`**（对应上表 `E15-04` 步长 `0.1` 粗网格的 `α = 0.5 / 13.09%`）。

**🎧 耳机试听实验室（Group A：4 段增强对比，先调低音量再播放）**：四段 `3.20 s` 双声道音频（6 个元音音节位于 `0.18–3.04 s`）共享统一导出增益 `0.7506`（未做逐文件峰值归一化）。试听时请盯住**片头 `0.00–0.18 s`、音节间隙（`0.58–0.64 s`、`1.56–1.68 s`）以及尾音 `3.04–3.20 s`**，亲耳捕捉 `ch15_02` 的“水泡状”音乐噪声与 `ch15_03` 回混后的瞬间平滑：

| 试听音频链接（`3.20 s`，`16 kHz` 双声道，增益 `0.7506`） | 左/右耳电平（dBFS） | 精确听音时间点与 OPD / OA 诊断 |
|---|---:|---|
| [ch15_01_noisy_reverb_input.wav](../codes/chapters/ch15/audio/ch15_01_noisy_reverb_input.wav) | `-15.31` / `-15.51` | 听 `0.00–0.18 s` 与 `3.04–3.20 s`：`+2 dB SNR` 咖啡馆平稳底噪与 $0.35\ \mathrm{s}$ 混响尾，但 `0.18–3.04 s` 共振峰连贯完整 |
| [ch15_02_aggressive_se_musical_noise.wav](../codes/chapters/ch15/audio/ch15_02_aggressive_se_musical_noise.wav) | `-18.21` / `-18.52` | 听 `0.58–0.64 s`、`1.56–1.68 s` 与 `3.04–3.20 s`：底噪压低却爆出刺耳“金属水泡”音乐噪声与辅音孔洞（目标 $\mathrm{SAR} = 3.31\ \mathrm{dB}$） |
| [ch15_03_observation_adding_balanced.wav](../codes/chapters/ch15/audio/ch15_03_observation_adding_balanced.wav) | `-17.29` / `-17.56` | 同一间隙处回混 `40%` 原声（$\alpha = 0.60$）：温和底噪立刻填平刺耳孔洞，目标 $\mathrm{SAR}$ 跃升 **`+5.03 dB`** 至 **`8.33 dB`** |
| [ch15_04_generative_clean_recon.wav](../codes/chapters/ch15/audio/ch15_04_generative_clean_recon.wav) | `-17.33` / `-17.33` | 听全段 `0.00–3.20 s`：背景彻底安静、零频谱孔洞，呈现生成式干净语音流形重建的听感上限（详见 `§15.2`） |

> **本节失效边界**：观测回混（OA）假设增强输出与原始观测严格时间对齐且无相位反转（$\gamma_s > 0$）；若非线性前端引入未对齐群延迟或频带级相位翻转，线性相加可能导致部分频率的分量相互抵消；此外，在极低信噪比（`SNR < -5 dB`）或强竞争人声干扰下，混回原声也会淹没目标词义，此时需转向空间分离或条件生成式提取。

---

<a name="sec-15-2"></a>

## 15.2 生成式语音增强与通用语音修复

固定一帧受损语音，令 $Y$ 为对应的干净频带值，以下概率和期望均以该观测为条件。平方风险 $\mathbb E[(Y-a)^2]=\operatorname{Var}(Y)+(a-\mathbb E Y)^2$ 在条件均值处最小。绝对风险 $\mathbb E|Y-a|$ 的左右导数是 $2P(Y<a)-1$ 和 $2P(Y\le a)-1$，两者夹住零时 $a$ 为条件中位数。逐频带 L1 取这种中位数。

两种干净对数梅尔帧 `[0,10,0]` 和 `[0,0,10]` 等概率时，平方误差最优解 `[0,5,5]` 会摊平峰值。逐坐标绝对误差允许后两维各取 0～10 之间任意值，两个原峰也最优。若某维以 80% 概率取 0、20% 取 10，取均值 2 的绝对风险为 0.8×2+0.2×8=3.2，取中位数 0 则为 2。生成模型能从不同解释中采样，仍需检验语义保真。

2024～2026 年，语音增强由此全面步入**生成式语音增强与通用语音修复（Generative SE & USR）**时代。

<a name="sec-15-2-1"></a>

### 15.2.1 从判别式骨干到生成式修复：一条主问拆清三大路线

三类判别式前端处理时间和频率的方式不同。**Conv-TasNet**（`1809.07454`）直接处理时域短窗。**SepFormer**（`2010.13154`）用双路径注意力处理长短期依赖，其 WSJ0 混音实验采用 8 kHz 波形。**BSRNN**（`2212.00406`）则按子带建模，语音增强实验包含 48 kHz 全带设置。

**TF-GridNet**（`2211.12433`）在复数时频域结合全带、子带和跨帧注意力模块。**MossFormer2**（`2312.11825`，`ClearerVoice-Studio`）结合自注意力与序列记忆模块。**TIGER**（`2410.01469`）在 EchoSet 与真实录音实验中以 TF-GridNet 为对照，参数量和乘加次数分别减少 94.3% 与 95.3%。

面对负信噪比与多退化叠加，生成式语音增强的所有架构创新都在回答同一个设计问题：**如何在避开 MSE 均值模糊的同时，不让语言模型在强噪声下乱编词（音素幻觉）且跑得够快？** 顺着这一问题，业界分化出三条清晰路线：

- **路线 A · 连续表示的生成式修复**。VoiceFixer（`2109.13731`）先分析再用声码器合成。扩散方法包括 SGMSE+ 和 StoRM（`2208.05830`、`2212.11851`）以及 AudioSR（`2309.07314`）。流匹配方法包括 SpeechFlow（`2310.16338`）和两项同名的 FlowSE 工作。Wang 等（`2505.19476`）使用梅尔谱及可选转写，Lee 等（`2508.06840`）则处理复数频谱。
- **路线 B · 并行掩码生成 LM（兼顾语义先验与并行速度）**：**MaskSR**（`2406.02092`）在离散编解码 token 上并行反掩蔽，**AnyEnhance**（`2501.15417`）加入音色提示与自评判精修，**Metis**（`2502.03128`）进一步把增强、提取与 TTS 统一到同一掩码基础模型。
- **路线 C · 离散/混合语音大模型（统一多任务与百万小时清洗）**：从离散输入先驱 **SELM**（`2312.09747`）、编解码改进 **Genhancer** / **TSELM** / **LauraTSE** / **GenSE**（`2502.02942`），跃迁至**连续特征输入**的四大工业旗舰——**LLaSE-G1**、**UniSE**、**Miipher-2** 与 **UniPASE**。

下表浓缩了初学者最值得记住的 8 个生成式修复核心坐标（突出“输入 $\to$ 输出载体”与任务边界）：

| 代表模型（核验出处） | 所属路线 | 输入表征 $\to$ 输出载体 | 核心创新机制 | 典型适用场景 |
|---|---|---|---|---|
| **SGMSE+ / StoRM**（`2208.05830` / `2212.11851`） | A · 连续扩散 | 复数 STFT $\to$ 复数 STFT（MIT） | 复数谱分数 SDE / 判别+扩散再生 | 连续域去噪与去混响 |
| **FlowSE**（`2505.19476` / `2508.06840`） | A · 流匹配 | 带噪谱 $\to$ 增强谱 | Wang 等用梅尔谱和可选转写，Lee 等用复数 STFT | 两种条件流匹配增强方案 |
| **MaskSR / AnyEnhance**（`2406.02092` / `2501.15417`） | B · 掩码 LM | 退化特征（+提示）$\to$ 离散编解码 token | 并行反掩蔽 + 自评判迭代精修 | 去噪/混响/削波/BWE/歌声 |
| **SELM**（`2312.09747`，ICASSP 2024） | C · 离散 LM | WavLM $k$-means 离散 token $\to$ 干净 token | 三阶段离散语音语言建模先驱 | 教学基准（易音色漂移/幻觉） |
| **LLaSE-G1**（`2503.00493`，ASLP-Lab） | C · 连续入离散出 | **连续 WavLM** $\to$ 离散 **X-Codec2** | LLaMA 骨干 + 双通道 I/O，**免任务 ID** | **SE/TSE/PLC/AEC/SS 五合一** |
| **Miipher-2**（`2505.04457`，DeepMind） | C · 并行适配器 | 冻结 **USM** $\to$ WaveFit 声码器 | TPU v4i 每批 8 段，离线 `RTF = 0.0078` | 大规模语料清洗 |
| **UniSE**（`2510.20441`，阿里巴巴） | C · 自回归 + RL | **连续 WavLM** $\to$ **BiCodec** token | 按模式自回归生成 + **渐进式强化学习** | 通用修复（SR）、TSE、SS |
| **UniPASE**（`2604.14606`，南京大学） | C · 低幻觉保真 | 多采样率连续特征 $\to$ 保真生成重建 | 扩展系统获 URGENT 2026 客观评估第一 | 多采样率高保真低幻觉增强 |

> **跨章桥接（→ [第 8 章 §8.4](08_music-sfx-av-generation.md#sec-8-4)）**：本节聚焦语音恢复与说话人提取；若需按文本、视觉掩码或时间跨度分离任意声音事件与乐器，主线从 **AudioSep**（`2308.05037`）与 **CLAPSep**（`2402.17455`）自然衔接至 **Meta SAM Audio**（`2512.18099`），详见第 8 章 §8.4。

<a name="sec-15-2-2"></a>

### 15.2.2 五大旗舰架构解剖：SELM、LLaSE-G1、UniSE、Miipher-2 与 UniPASE

这五款模型分别代表了生成式增强从“概念验证”走向“大一统低幻觉生产系统”的五块里程碑，值得逐一解剖其设计取舍。

#### 1. SELM（`arXiv:2312.09747`，ICASSP 2024）：离散 token 增强的奠基与局限

**SELM**（基于离散 token 与语言模型的语音增强）首次用三阶段离散语言模型取代传统掩码网络：先用自监督编码器 WavLM 提取帧特征并经 $k$-means 聚类为离散带噪 token 序列 $\tilde{\mathbf{c}}$；再用语言模型预测干净 token 序列 $\hat{\mathbf{c}} = \arg\max_{\mathbf{c}} P_\theta(\mathbf{c} \mid \tilde{\mathbf{c}})$；最后经 detokenizer 与 HiFi-GAN 合成波形。

SELM 证明了语言建模可以彻底消除背景噪声并合成悦耳人声，但也暴露出纯离散输入的两大硬伤：第一，前端 $k$-means 硬量化在噪声下丢弃了细腻音色与连续置信度，容易诱发**说话人身份漂移**；第二，低信噪比下错误的硬 token 会放任语言模型自由发挥，引发**音素级幻觉**。

#### 2. LLaSE-G1（`arXiv:2503.00493`，ASLP-Lab）：连续输入消除声学不一致，双通道统一五大任务

为根治 SELM 离散输入的失真与单任务局限，**LLaSE-G1**（官方仓 `ASLP-lab/LLaSE-G1`，Apache-2.0 代码）做出两项关键革新。首先，它放弃对带噪音频做硬量化，直接把**连续 WavLM 特征**送入 LLaMA 骨干，仅在输出端预测单码本 **X-Codec2**（第 3 章）的干净离散 token。这种“连续入、离散出”的设计既留住了输入端微弱的声学证据与音色，又保留了输出端的干净流形先验。

> **商用许可提醒**：尽管 LLaSE-G1 代码仓采用 Apache-2.0，其上游 X-Codec2 权重附带 **CC-BY-NC-4.0** 非商用限制（详见[第 14 章 §14.5.2](14_evaluation-benchmarks-selection.md#sec-14-5-2)与 [`HB-06 §3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)），商用落地须替换为合规声学编解码器。

其次，LLaSE-G1 引入极简的**双通道统一输入输出（Dual-Channel I/O）**，彻底取消人工任务 ID：去噪（SE）或丢包隐藏（PLC）时第二参考通道置零；目标说话人提取（TSE）时第二通道传入目标注册语音；回声消除（AEC）时第二通道传入远端扬声器参考；双人分离（SS）时双输出通道同步生成两位说话人。单一模型不靠任务提示词即可展现跨任务泛化。

#### 3. UniSE（`arXiv:2510.20441`，阿里巴巴）：多任务自回归建模与渐进式强化学习

这里的“无提示”指无需自然语言指令。**UniSE** 以 WavLM 连续特征为条件，自回归预测 **BiCodec** 离散码。语音修复（SR）和目标提取（TSE）使用不同模式标记，后者还要输入参考语音。双人分离（SS）依次调用修复、目标提取和反向目标提取模式。

UniSE 的**渐进式强化学习**分两阶段构造偏好。先按 DNSMOS 对候选语音排序，再加入 WavLM 特征距离，偏好更接近目标语音的候选。两者都属于代理信号，仍需同组盲听验证。偏好优化的推导见[第 10 章 §10.3～§10.4](10_sft-preference-and-audio-rl.md#sec-10-3)和[附录 C §22.1](22_appendix-advanced-math.md#sec-22-1)。

#### 4. Miipher-2（`arXiv:2505.04457`，Google DeepMind）：面向百万小时语料清洗的超高速工业引擎

前三款模型主要面向推理增强，而全模态预训练还有一个同等庞大的工程难题：**如何在开训前把百万小时野生带噪多语语音洗干净，同时不拖垮 GPU 预算**？Google DeepMind 的 **Miipher-2** 正是为此打造的工业引擎。

Miipher-2 冻结覆盖 300 余种语言的通用语音模型（USM），用并行适配器估计干净特征，再由 WaveFit 还原波形。它无需文本或音色提示。[论文表 1](https://arxiv.org/html/2505.04457v1)在单颗 TPU v4i 上用 bfloat16 激活处理 16 kHz、30 秒语音，每批 1 段的 RTF 为 0.0555，每批 8 段为 0.0078。后者按一批共 240 秒音频核算，只描述离线吞吐。

在实验 `E15-06` 中，假设每台加速器都保持给定的批处理吞吐，64 台均匀分工，忽略读写和调度开销。清洗 1,000,000 小时语料的预算如下。
- 假设自回归增强器的 `RTF = 0.15`，需 150,000 加速器小时。除以 64 和每天 24 小时，得到 97.66 天。
- 取 Miipher-2 每批 8 段时的 `RTF = 0.0078`，需 7,800 加速器小时，约为 5.08 天。两项预算之比为 19.23，实际集群加速比还要计入数据传输与负载不均。

#### 5. UniPASE（`arXiv:2604.14606`，南京大学）：直面多采样率与低幻觉挑战

针对多采样率语音，**UniPASE** 先估计语音表征，由适配器和声码器合成 16 kHz 波形，再由 PostNet 提升到 48 kHz，最后重采样到输入采样率。以 UniPASE 为主干的扩展系统在 ICASSP 2026 URGENT 挑战赛客观评估中获得第一。

在带噪录音上仍须单独核验词级内容保真度；高感知客观分本身无法证明模型完整保留了每一个词。

<a name="sec-15-2-3"></a>

### 15.2.3 低信噪比音素幻觉边界与 URGENT 指标—感知裂谷

生成式语音增强绝非无条件银弹。想象一个真实场景：用户在 `-5 dB` 街头车流中对着语音助手报出人名 **`"Kobe"`** 或验证码 **`"3-7-2"`**。如果前端用 $k$-means 把嘈杂帧硬压成一个离散编号，原本微弱的声学置信度被一刀切光；后端语言模型只看见一个“模糊但和常见词沾边”的 token，便凭高频二元语法先验自信地合成出清晰悦耳却南辕北辙的 **`"code"`**——听起来像录音棚直出，实则把关键信息彻底篡改！

为定量刻画这一边界，零 GPU 实验 `E15-05` 构建了严格可控的声学—语言解码模型：设定 $V = 8$ 个单位球面上的干净音素原型 $\mathbf{c}_k \in \mathbb{R}^4$ 与强二元语法转移先验 $\mathbf{T}_{\mathrm{LM}}$，测试语句混入 $35\%$ 偏离高频习惯的“专有名词/数字”跳转，在 $\mathrm{SNR} \in \{-10, -5, 0, +5, +10\}\ \mathrm{dB}$ 下对比三条路线：

1. **判别式 MMSE 收缩掩码**：$\hat{\mathbf{z}}_t = \frac{\mathrm{SNR}}{\mathrm{SNR} + 1}\tilde{\mathbf{z}}_t$；
2. **纯离散输入 SELM 风格 LM**：先硬量化为最近原型 $\tilde{y}_t = \arg\min_k \|\tilde{\mathbf{z}}_t - \mathbf{c}_k\|_2$（丢弃连续置信度），再经强语言先验做 Viterbi 解码；
3. **连续输入 LLaSE-G1 / UniPASE 风格混合 LM**：保留完整连续高斯对数似然 $-\frac{1}{2\sigma_n^2}\|\tilde{\mathbf{z}}_t - \mathbf{c}_k\|_2^2$ 与受控语言权重。

实验 `E15-05` 的定量扫描浓缩为下表 5 列核心对比（完整重建 MSE 数值可运行脚本复核）：

| 输入 SNR | 判别式（离流形 MSE / 音素错误率） | 离散输入 SELM（错误率 / 幻觉率） | 连续混合输入（错误率 / 幻觉率） | 生成式离流形 MSE |
|---:|---:|---:|---:|---:|
| **`-10 dB`** | `0.1638` / `74.79%` | `81.46%` / **`58.78%`** | `72.29%` / **`28.56%`** | **`0.0000`** |
| **`-5 dB`** | **`0.1271`** / `53.96%` | `71.15%` / **`48.22%`** | `50.42%` / **`15.11%`** | **`0.0000`** |
| `0 dB` | `0.0981` / `29.27%` | `48.96%` / `31.44%` | `25.42%` / `4.00%` | `0.0000` |
| `+5 dB` | `0.0563` / `2.92%` | `26.77%` / `19.11%` | **`2.60%`** / **`0.00%`** | `0.0000` |
| `+10 dB` | `0.0230` / `0.00%` | `19.38%` / `14.89%` | **`0.00%`** / **`0.00%`** | `0.0000` |

![图162 生成式语音增强在 -10 至 +10 dB 信噪比下的音素幻觉悬崖与 -5 dB 多维 URGENT 评测剖面](../figures/fig162_ch15_gen_se_hallucination_urgent.png)

图 162 直观展开了上表的数据结构：左栏 `(a)` 显示离散输入 SELM 在 `-10 dB` 与 `-5 dB` 的音素幻觉率飙升至 `58.78%` 与 `48.22%`，而保留连续声学似然的混合架构在 `-5 dB` 实现 **`3.19×`** 幻觉压降（`15.11%`）并于 `+5 dB` 起清零；右栏 `(b)` 呈现 `-5 dB` 下的四维剖面，直观揭示为何纯离散生成式模型能在流形自然度拿满分却在内容真实性上严重失守。

读懂这张表就读懂了生成式语音增强的全部危险与解法：

- **流形保真 vs. 幻觉悬崖**：两类生成式模型到最近干净原型的离流形 MSE 恒为 `0.0000`（对比 `-5 dB` 下判别式 `0.1271`）——无论多吵，输出的都是饱满干净的人声；但 `-5 dB` 下判别式干净目标重建 MSE 仅 `0.1851`，离散 SELM 与连续混合分别为 `0.3917` 与 `0.2495`。更致命的是，硬离散输入 SELM 在 `-5 dB` 下有 **`48.22%`** 的转移被语言先验接管，编造流利但错误的替代音素。
- **连续输入是第一道止损墙**：保留连续声学似然（LLaSE-G1 / UniPASE 思路）后，`-5 dB` 幻觉率锐减超过三倍至 **`15.11%`**，`+5 dB` 时清零（`0.00%`），错误率（`2.60%`）甚至优于判别式基线（`2.92%`）。

这一机制也精准呼应了 **URGENT 2024～2026 挑战赛**（`2506.01611`、`2505.23212`、`2601.13531`）揭示的**指标—感知裂谷**：

- **客观评估**。URGENT 2025 报告表现最佳的系统采用判别式模型，多数其他有竞争力的系统采用混合方案。2026 年第一赛道的领先方案多结合判别与生成分支。
- **主观评估**。2025 年有些生成式或混合系统比排名靠前的判别式系统更受听者偏好。`E15-06` 另设六个系统，用模拟 MOS 演示排序差异，得到 SI-SDR 与模拟 MOS 的 Spearman 秩相关系数 **`−0.4857`**。

严格对照[第 14 章](14_evaluation-benchmarks-selection.md)四条音频评测红线（`URGENT` 细表见 [`HB-06 §1B.6`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：评价生成式语音增强模型，既不可只凭 SI-SDR 抹杀生成式听感突破，也不可只凭无参考代理分（DNSMOS、UTMOS）放行高幻觉模型——**必须将内容保真（同口径 WER / PER）、说话人相似度（区分 `SIM-o` 与 `SIM-r`）与同组盲听三线并查**。在法庭取证、医疗问诊与金融报数场景中，须加挂保真门控后再上线生成式增强。

---

<a name="sec-15-3"></a>

## 15.3 空间音频语言模型、一阶全景声（FOA/AmbiX）与单麦微结构传感

人类活在三维声学空间里，闭上眼睛也能听出左边有人叫自己、身后有救护车靠近、头顶空调在嗡鸣。然而绝大多数主流音频与全模态大模型（从 Whisper、Audio Flamingo 到 Qwen2-Audio）在入口处都会执行一步看似无害的预处理——**把多通道音频强制混缩为单声道**。这一行代码瞬间抹去了全部三维空间几何。

本节先用一把直尺和两只耳朵建立三维定位的物理直觉，再引入 **AmbiX 一阶全景声（FOA）**，定量证明单声道混缩为何造成不可逆的空间坍缩，并梳理空间音频大模型谱系与单麦微结构 **SING**。

<a name="sec-15-3-1"></a>

### 15.3.1 双耳线索混淆锥与一阶全景声（FOA / AmbiX）编码

在写任何方程之前，先明确本节的三维右手系方位角约定：**正前方 $\phi = 0^\circ$、向左为正（$+90^\circ$ 正左），与 §15.1 线阵“向右为正”的 $\theta$ 符号相反**。拿直尺量一下人头双耳间距：两耳中心相距约 $d_{\mathrm{ear}} \approx 0.18\ \mathrm{m}$，对应球头半径 $a_{\mathrm{head}} = 0.0875\ \mathrm{m}$、直径 $0.175\ \mathrm{m}$。假设有人站在正左侧 $\phi = +90^\circ$ 开口说话，声波先撞上左耳，再绕过半个头颅才到达右耳：

- 如果按直线穿透算，路程差是直径 $0.175\ \mathrm{m}$，时差 $0.175 / 343 \approx 0.51\ \mathrm{ms}$；
- 实际上声波必须**先走一段自由空间切线，再贴着头骨曲面绕射到对侧耳**——这正是 **Woodworth 球头衍射公式**由两项相加的原因。在正左侧（横向角 $\alpha_{\mathrm{lat}} = \pi/2$）时，自由空间项 $a_{\mathrm{head}}\sin\alpha_{\mathrm{lat}} = 0.0875\ \mathrm{m}$ 加上贴头绕射弧长 $a_{\mathrm{head}}\alpha_{\mathrm{lat}} = 0.1374\ \mathrm{m}$，总路程差 $\Delta d = 0.2249\ \mathrm{m}$，除以声速 $c = 343\ \mathrm{m/s}$ 得到最大双耳时间差 $\tau_{\mathrm{ITD}} \approx \mathbf{0.656\ \mathrm{ms}}$。

人类双耳定位三维声源正是依靠这三条物理线索（详参姊妹书第 2 章与第 15 章）：

1. **双耳时间差（ITD）**：低频（`< 1.5 kHz`）占主导。按 Woodworth 球头模型，方位角 $\phi$（$0^\circ$ 正前、$+90^\circ$ 正左）对应的横向角为 $\alpha_{\mathrm{lat}} = \arcsin(\sin\phi) \in [-\pi/2, +\pi/2]$，到达时差为：

$$\tau_{\mathrm{ITD}}(\phi) = \frac{a_{\mathrm{head}}}{c}\bigl(\alpha_{\mathrm{lat}} + \sin\alpha_{\mathrm{lat}}\bigr). \tag{15-11}$$

   **几何推导**：从球心向掠过远侧头表的切线作垂线，远场平面波从近耳到远侧切点的自由空间直达段长为 $a_{\mathrm{head}}\sin\alpha_{\mathrm{lat}}$，随后贴球面绕过圆心角 $\alpha_{\mathrm{lat}}$ 的爬行弧长为 $a_{\mathrm{head}}\alpha_{\mathrm{lat}}$，两段相加除以 $c$ 得到式 `(15-11)`。

   **频段分界**：Woodworth 模型适用于高频（$f \gtrsim 1.5\ \mathrm{kHz}$）；在低频瑞利衍射区（$f < 500\ \mathrm{Hz}$），Kuhn 近似给出 $\tau_{\mathrm{ITD}}^{\mathrm{LF}} \approx 3\frac{a_{\mathrm{head}}}{c}\sin\alpha_{\mathrm{lat}}$，小角斜率是其 $3/2$ 倍。

   **双工理论交棒**：频率越过 `~0.8–1.0 kHz` 且半波长 $\lambda/2 = c/(2f) < d_{\mathrm{ear}} \approx 17.5\ \mathrm{cm}$ 时，纯音相位差开始出现 $\pm\pi$ 歧义；至 `~1.5 kHz` 附近波长 $\lambda \approx \Delta d_{\max} \approx 22.5\ \mathrm{cm}$，整周期 $2\pi$ 缠绕叠加听神经锁相滚降，定位主导权交棒给头影 ILD（**双工理论，Duplex Theory**）。

2. **双耳声级差（ILD）**：高频（`> 1.5–2 kHz`）因波长短于头颅直径、无法绕射而在对侧耳形成“高频头影区”，声级衰减通常达 `6～20 dB`。
3. **头部相关传递函数（HRTF）与 SOFA 标准**：外耳廓褶皱制造依赖仰角与前后的高频谱凹口，用于分辨上下与前后。工程交换统一采用 **SOFA 2.1 / AES69-2022** NetCDF-4 容器封装 HRTF、双耳房间脉冲响应（BRIR）与空间 RIR。

**为何纯双耳存在“前后混淆锥（Cone of Confusion）”？** 把左前 $\phi = +45^\circ$ 与左后 $\phi = +135^\circ$ 代入式 `(15-11)`（实验 `E15-09`）：因为 $\sin 45^\circ = \sin 135^\circ = \frac{\sqrt{2}}{2}$，两个方向对称地落在以双耳轴为中心的同一圆锥面上，算出的路径差完全相等，给出分毫不差的 $\tau_{\mathrm{ITD}} = \mathbf{+0.3807\ \mathrm{ms}}$（差值精确 `0.0000 ms`）！缺少个体化耳廓 HRTF 或头部微动时，纯双耳系统根本分不清声音来自前侧还是后侧。

![图153 双耳定位物理直觉：ITD 路径差与 ILD 头影、前后混淆锥及 4 通道 FOA 破局](../figures/fig153_concept_binaural_itd_ild_cone.png)

> **图 153 三步导读（从“两只耳朵的几何盲区”过渡到“4 通道 FOA 破局”）**：
>
> 1. **先看 `(a)` 左图（双耳 ITD 与 ILD 分工）**：声源 $S$ 偏向右前方，近路 $d_R$ 直达右耳，远路 $d_L$ 须沿金色弧线绕过头颅到达左耳，多走的路程差 $\Delta d = d_L - d_R$ 产生低频时差 $\mathrm{ITD} = \Delta d / c$；同时左耳外侧的浅红阴影区阻挡短波高频，产生 `10–20 dB` 高频声级差 ILD。
> 2. **再看 `(b)` 左半（前后混淆锥死结）**：水平虚线为双耳轴，红色虚线双曲圆锥同时穿过前侧 $S_1$（侧向角 $45^\circ$）与后侧 $S_2$（$135^\circ$）——由于两点到左右耳的对称距离差完全相同（$\Delta d_1 = \Delta d_2$），纯双耳系统陷入前后盲区。
> 3. **图 (b) 的 FOA 线索。** 水平面以正前为零点，此处方位角向左为正，与 §15.1 向右为正的阵列角换号。单一声源主导时，用 $\operatorname{Re}(W_{\mathrm{FOA}}^* X)$ 区分前正后负，星号表示复共轭。前方采样 $-1$ 和后方采样 $+1$ 都会给出 $X=-1$，但 $W_{\mathrm{FOA}}$ 符号相反。交叉项为零时不判前后。

为了给全模态大模型提供**设备无关、无个体耳廓失配、且单帧覆盖全三维球面**的空间表征，工业界普遍采用 **AmbiX 标准的一阶全景声（First-Order Ambisonics, FOA）**。这里的两个术语极好记：**ACN**（Ambisonic Channel Number）规定四条通道固定按 $[W_{\mathrm{FOA}}, Y, Z, X]$ 编号排列；**SN3D**（Schmidt Semi-Normalized 3D）规定零阶与一阶球谐基函数峰值归一化系数恰好全为 `1`（不必像老式 FuMa 那样对 $W_{\mathrm{FOA}}$ 额外乘 $1/\sqrt{2}$）。下面剖析其空间编码数学机制。

一阶全景声在空间同一点放置 4 个虚拟拾音头：1 支全向声压话筒 $W_{\mathrm{FOA}}$（四面八方一视同仁，增益恒为 `+1`），加上 3 支互相垂直的“8 字形”偶极子振速话筒 $(X, Y, Z)$。所谓 **8 字形极性**是指：声波从正前方来时 $X$ 输出 `+1`、从正后方来时输出 `-1`（反相）、从正左右侧面来时输出 `0`；$Y$ 对正左输出 `+1`、正右输出 `-1`；$Z$ 对正上输出 `+1`、正下输出 `-1`。

把声压与三维振速做共轭乘积并取实部，就像风标结合气压计与三维风速仪，立刻指出来波能流的三维箭头——**有功声强矢量**。

> **全局符号防冲突提醒（`N3` / `N6`）**：全书用 **$W_{\mathrm{FOA}}$** 表示全景声全向声压通道，避免与神经网络权重矩阵 $\mathbf{W}$ 或文本 token $w_i$ 混淆；本节用粗体 $\mathbf{u}, \mathbf{v}, \mathbf{I}_a$ 表示三维空间矢量，与[附录 C §22.4](22_appendix-advanced-math.md#sec-22-4) 中的箭头记号 $\vec{u}, \vec{V}, \vec{I}_a$ 一一对应。


设定三维右手坐标系：正前 $+x$（方位角 $\phi = 0^\circ$），正左 $+y$（$\phi = +90^\circ$），正上 $+z$（仰角 $\theta = +90^\circ$）。单位来波方向矢量为 $\mathbf{u}(\phi, \theta) = [\cos\theta\cos\phi,\ \cos\theta\sin\phi,\ \sin\theta]^\top$。

设一束窄带自由场平面波从正左方 $(\phi = +90^\circ, \theta = 0^\circ)$ 抵达，复振幅相量为 $S[k,\ell]$，此时 $\mathbf{u} = [0, 1, 0]^\top$。按 AmbiX 的 ACN 序 $[W_{\mathrm{FOA}}, Y, Z, X]^\top$ 与 SN3D 系数，四通道直接等于 $[S, S, 0, 0]^\top$。

取振速矢量 $\mathbf{v} = [X, Y, Z]^\top = [0, S, 0]^\top$，算得有功声强 $\mathbf{I}_a = \operatorname{Re}(W_{\mathrm{FOA}}^* \mathbf{v}) = |S|^2 [0, 1, 0]^\top$，反解出 $\hat{\phi} = \operatorname{atan2}(1, 0) = +90^\circ$ 与 $\hat{\theta} = 0^\circ$，单帧无歧义还原。

这一构造源于物理声学的**声学坡印廷矢量** $\vec{I} = p\,\vec{u}_p$（其中 $\vec{u}_p$ 为三维质点振速，以区别于上文的单位来波方向矢量 $\mathbf{u}$）：全向通道 $W_{\mathrm{FOA}} \propto p$，偶极子三元组 $\mathbf{v} = [X, Y, Z]^\top \propto -\rho_0 c\,\vec{u}_p$。

取实部 $\operatorname{Re}(W_{\mathrm{FOA}}^*\mathbf{v})$ 精确提取同相传播的**有功能流**，而将驻波与近场中相位差 $90^\circ$、只来回震荡的**无功声强** $\operatorname{Im}(W_{\mathrm{FOA}}^*\mathbf{v})$ 干净剔除。


在 AmbiX（ACN/SN3D）标准下，来自方向 $(\phi, \theta)$ 的单声源 $s[n]$ 对应的 4 通道一阶球谐编码矢量为：

$$\mathbf{b}_{\mathrm{AmbiX}}[n] = \begin{bmatrix} W_{\mathrm{FOA}}[n] \\ Y[n] \\ Z[n] \\ X[n] \end{bmatrix} = \begin{bmatrix} 1 \\ \cos\theta\sin\phi \\ \sin\theta \\ \cos\theta\cos\phi \end{bmatrix} s[n] = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} s[n]. \tag{15-12}$$

转换至 STFT 时频域，令声压谱为 $W_{\mathrm{FOA}}[k, \ell]$，三维质点振速谱矢量为 $\mathbf{v}[k, \ell] = [X[k, \ell], Y[k, \ell], Z[k, \ell]]^\top$。定义来波约定的**有功声强矢量**与归一化**声能密度**：

$$\begin{aligned}
\mathbf{I}_a[k, \ell] &= \operatorname{Re}\!\Bigl(W_{\mathrm{FOA}}^*[k, \ell]\,\mathbf{v}[k, \ell]\Bigr) \in \mathbb{R}^3, \\
E[k, \ell] &= \frac{1}{2}\Bigl(\bigl|W_{\mathrm{FOA}}[k, \ell]\bigr|^2 + \|\mathbf{v}[k, \ell]\|_2^2\Bigr) \ge 0.
\end{aligned} \tag{15-13}$$

将单平面波模型 $W_{\mathrm{FOA}}[k, \ell] = S[k, \ell]$、$\mathbf{v}[k, \ell] = \mathbf{u}\,S[k, \ell]$（满足 $\|\mathbf{u}\|_2^2 = 1$）代入式 `(15-13)`：

$$\begin{aligned}
\mathbf{I}_a[k, \ell] &= \operatorname{Re}\!\bigl(|S[k, \ell]|^2 \mathbf{u}\bigr) = |S[k, \ell]|^2 \mathbf{u}, \\
E[k, \ell] &= \frac{1}{2}\bigl(|S[k, \ell]|^2 + \|\mathbf{u}\|_2^2 |S[k, \ell]|^2\bigr) = |S[k, \ell]|^2.
\end{aligned} \tag{15-14}$$

对时频网格求和得到全局声强 $\bar{\mathbf{I}}_a = [I_x, I_y, I_z]^\top = \sum_{k,\ell} \mathbf{I}_a[k, \ell]$ 与总声能 $\bar{E} = \sum_{k,\ell} E[k, \ell]$，进而反解三维来波方向与**声场扩散度（Diffuseness）** $\psi \in [0, 1]$：

$$\hat{\phi} = \operatorname{atan2}(I_y, I_x), \qquad \hat{\theta} = \operatorname{atan2}\!\left(I_z,\ \sqrt{I_x^2 + I_y^2}\right), \qquad \psi = 1 - \frac{\|\bar{\mathbf{I}}_a\|_2}{\bar{E}}. \tag{15-15}$$

**为何 $\psi \in [0, 1]$ 对任意声场恒成立？** 由复向量实部模长上界、标量齐次性与 AM-GM 不等式，逐频点均有 $\|\mathbf{I}_a[k,\ell]\|_2 = \|\operatorname{Re}(W_{\mathrm{FOA}}^*\mathbf{v})\|_2 \le |W_{\mathrm{FOA}}|\,\|\mathbf{v}\|_2 \le \frac{1}{2}(|W_{\mathrm{FOA}}|^2 + \|\mathbf{v}\|_2^2) = E[k,\ell]$。

再跨时频点应用三角不等式，推出 $\|\bar{\mathbf{I}}_a\|_2 \le \sum_{k,\ell}\|\mathbf{I}_a[k,\ell]\|_2 \le \bar{E}$，从而无条件保证 $0 \le \psi \le 1$。

**退化极限与物理自检（`E15-07` 与 `E15-09`）**：

- **纯自由场单声源**：由式 `(15-14)` 得 $\|\bar{\mathbf{I}}_a\|_2 = \bar{E} \implies \psi = \mathbf{0.0000}$。实验 `E15-07` 对 $(45^\circ, 0^\circ)$、$(-60^\circ, 30^\circ)$ 与 $(135^\circ, -20^\circ)$ 的最大大圆角误差精确为 **`0.0000°`**，扩散度均为 **`0.0000`**；`E15-09` 同步证实 FOA 单帧无歧义区分 `+45.0°` 与 `+135.0°`。
- **三维各向同性漫反射混响场**：球面均匀分布大量互不相关声源时，$\mathbb{E}[\mathbf{u}] = \mathbf{0} \implies \mathbb{E}[\mathbf{I}_a] = \mathbf{0}$，而 $\mathbb{E}[u_x^2] = \mathbb{E}[u_y^2] = \mathbb{E}[u_z^2] = \frac{1}{3}$，故 $\psi = 1 - 0 = \mathbf{1.0}$。在 `E15-07` 的 24 路 Fibonacci 球面漫反射场中，实测扩散度高达 **`0.9783`**，为大模型提供了精准的房间混响探针。

<a name="sec-15-3-2"></a>

### 15.3.2 单声道混缩空间坍缩与独立通道编码相位坍塌

先不做任何高深信息论推导，用 **2 个角度的 4 行小学算术**亲眼看看把 4 通道 FOA 混缩为单声道会发生什么灾难。取同一段语音 $s[n]$ 分别放在**正前方** $(\phi = 0^\circ, \theta = 0^\circ)$ 与**正左方** $(\phi = +90^\circ, \theta = 0^\circ)$：

$$\mathbf{b}(0^\circ) = [W_{\mathrm{FOA}}, Y, Z, X]^\top = [s,\ 0,\ 0,\ s]^\top, \qquad \mathbf{b}(90^\circ) = [W_{\mathrm{FOA}}, Y, Z, X]^\top = [s,\ s,\ 0,\ 0]^\top.$$

现在尝试音频管线里最常见的两种单声道混缩操作：
- **混缩方式 A（只留全向 $W_{\mathrm{FOA}}$）**：$0^\circ$ 产出 $s[n]$，$90^\circ$ 也产出 $s[n]$——两段波形逐采样点完全相同！
- **混缩方式 B（4 通道求平均）**：$\bar{x}(0^\circ) = \frac{s + 0 + 0 + s}{4} = 0.5\,s[n]$，而 $\bar{x}(90^\circ) = \frac{s + s + 0 + 0}{4} = 0.5\,s[n]$——相距整整 $90^\circ$ 的两个说话人，混缩完连振幅都一模一样！

这个触目惊心的算术事实，在信息论与信号处理中对应三条严格的**空间坍缩（Spatial Collapse）**定律：

1. **取 $W_{\mathrm{FOA}}$ 单通道混缩（零 Fisher 信息）**：在本例自由场中，设声源信号与观测噪声的联合分布不随方向改变。仅保留 ACN 0 通道时，无噪信号 $W_{\mathrm{FOA}}[n] = s[n]$ 对方位角 $\phi$ 与仰角 $\theta$ 的偏导数恒等于零：

$$\frac{\partial W_{\mathrm{FOA}}[n]}{\partial \phi} \equiv 0, \qquad \frac{\partial W_{\mathrm{FOA}}[n]}{\partial \theta} \equiv 0 \implies \mathcal{I}_{\mathrm{Fisher}}(\phi, \theta) = \mathbf{0}_{2\times 2}. \tag{15-16}$$

此时 $W_{\mathrm{FOA}}$ 的条件分布对所有方向相同，方向互信息为零。由数据处理不等式，任何只读此通道的网络都无法恢复方向。若方位角在整圆上均匀分布，最短圆弧绝对误差的期望为 $90^\circ$。实验 `E15-08` 验证了相距逾 $115^\circ$ 且仰角相反的两声源在单声道下的波形 $L_2$ 差精确为 **`0.0`**。

2. **四通道标量平均混缩（二维球面塌缩为一维等值锥）**：算术平均 $\bar{x}[n] = \frac{1}{4}(1 + u_x + u_y + u_z)s[n]$ 将二维球面压成单一标量增益，不仅与未知响度耦合，还在球面上留下无穷多组不可区分的等值圆锥——如实验 `E15-08` 中 $(30^\circ, 15^\circ)$ 与 $(60^\circ, 15^\circ)$ 共享相同 $u_x + u_y$，混缩波形 $L_2$ 差仍精确为 **`0.0`**。

3. **四通道独立编解码相位坍塌（伪扩散度定量规律）**：单声道混缩直接丢弃偶极子通道，使 $X=Y=Z=0$、$\mathbf{v}=\mathbf{0}$ 且 $\|\mathbf{I}_a\|_2 = 0, \psi = 1$，尚未量化便已归零。即便保留 4 通道，独立压缩注入均匀相位误差 $\Delta\phi_c \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$ 后，展开 $\operatorname{Re}(e^{\mathrm{j}(\Delta\phi_v - \Delta\phi_w)}) = \cos\Delta\phi_v\cos\Delta\phi_w + \sin\Delta\phi_v\sin\Delta\phi_w$；由奇函数对称性 $\mathbb{E}[\sin\Delta\phi_v] = \mathbb{E}[\sin\Delta\phi_w] = 0$，对式 `(15-13)` 取期望得到：

$$\mathbb{E}\!\left[\operatorname{Re}\!\left(W_{\mathrm{FOA}}^* \mathbf{v} e^{\mathrm{j}(\Delta\phi_v - \Delta\phi_w)}\right)\right] = |S|^2 \mathbf{u}\,\mathbb{E}[\cos\Delta\phi_v]\,\mathbb{E}[\cos\Delta\phi_w] = |S|^2 \mathbf{u}\,\left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2}. \tag{15-17}$$

由于声能密度 $\bar{E}$ 仅依赖幅值平方而不受相位抖动影响，独立通道相位失真不削减能量，却将有功声强缩小为 $(\sin\sigma_\phi / \sigma_\phi)^2$，凭空造出**伪扩散度（Artificial Diffuseness）**：

$$\psi_{\mathrm{art}}(\sigma_\phi) = 1 - \left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2}. \tag{15-18}$$

在 `E15-08` 中，先跨时频点平均声强矢量再求范数，并除以平均能量。若先求各点范数再平均，会丢失不同方向的抵消。式 `(15-18)` 对应前一种聚合在大量样本下的极限。

| 独立 FOA 通道相位抖动 $\sigma_\phi$ | 有功声强保留率 $\lVert\bar{\mathbf{I}}_a\rVert/\bar{E}$ | 实测伪扩散度 $\psi$ | 理论伪扩散度 $1 - (\sin\sigma_\phi/\sigma_\phi)^2$ | 3D 方位角误差（度） |
|---:|---:|---:|---:|---:|
| `0°`（联合保相 FOA） | `1.0000` | `0.0000` | `0.0000` | `0.000°` |
| `20°` | `0.9599` | `0.0401` | `0.0400` | `0.040°` |
| `45°` | `0.8136` | `0.1864` | `0.1894` | `0.198°` |
| **`90°`（独立 RVQ 声码器）** | **`0.4046`** | **`0.5954`** | **`0.5947`**（$= 1 - 4/\pi^2$） | `0.858°`（且单帧方向发散） |

在 `90°` 独立相位抖动下，干爽的自由场声源被扭曲成接近 $60\%$ 扩散度的“强混响大厅”，单帧声强四散，导致下游空间音频大模型对直达声与房间混响的判断全面失真。

![图70 一阶全景声（FOA/AmbiX）有功声强定位、单声道混缩空间坍缩与独立编码伪扩散度曲线](../figures/fig70_ch14_foa_spatial_collapse.png)

> **图 70 两步导读（`(a) → (b)` 对照双耳音频看懂空间坍缩与伪扩散度）**：
>
> 1. **先看 `(a)` 左图（逆时针右手系极坐标声强箭头 vs. 圆心坍缩）**：按 AmbiX 三维右手系约定（正前 `0°` 在顶、左半平面为正角），完整 4 通道 FOA 算出的有功声强矢量清晰指向左前 `+45°`、左后 `+135°` 与右前 `−60° (300°)`（模长贴近单位圆 `1.0`，与下方试听 `ch15_05` 左耳更响及 `Lab 6` 罗盘方位完全一致）；一旦执行单声道混缩仅留 $W_{\mathrm{FOA}}$，所有声强矢量瞬间塌缩到圆心红色叉号 `||I_a|| = 0`（对应 `ch15_07` 声音钻回大脑正中）。
> 2. **再看 `(b)` 右图（独立通道编码伪扩散度曲线）**：横轴为单通道独立编解码引入的相位抖动 $\Delta\phi$（即正文 $\sigma_\phi$），纵轴为伪扩散度（`↓ 越接近 0 空间越保真`）。蓝线按公式 $\psi = 1 - \operatorname{sinc}^2(\Delta\phi)$ 计算。红点用独立相位扰动模拟 RVQ 的影响，每个非零抖动幅度抽样 4,000 次。在 `90°` 处，蓝线为 **`0.5947`**（$= 1 - 4/\pi^2$），红点为 `0.5965`。

**🎧 耳机必戴试听（Group B：3 段 AmbiX FOA 双耳空间对比）**：**本组试听必须佩戴左右声道分明的立体声耳机**（扬声器外放会因双耳串扰削弱空间感），试听前请先调低音量。三段 `3.20 s` 音频（6 个明亮音节分布在 `0.18–3.04 s`）由 AmbiX FOA 经 4 虚拟扬声器 Woodworth ITD + 球头 ILD 渲染，共享统一导出增益 `0.9566`。请按顺序先听 `ch15_05`（左前），立刻切 `ch15_06`（右前），最后切 `ch15_07` 亲耳感受整座三维声场“啪”地塌陷回颅内的震撼：

| 双耳试听链接（`3.20 s`，`16 kHz`，`Ch0=左 / Ch1=右`，增益 `0.9566`） | 左/右耳电平（dBFS） | 双耳声级差 ILD（dB） | 听音要点（`0.18–3.04 s` 六音节）与物理指标 |
|---|---:|---:|---|
| [ch15_05_binaural_left_45deg_foa.wav](../codes/chapters/ch15/audio/ch15_05_binaural_left_45deg_foa.wav) | `-15.85` / `-19.02` | **`+3.169`** | FOA `+45°` 左前声源双耳解码：左耳更响且早到 `+0.38 ms` ITD，声像清晰锁在左前方 |
| [ch15_06_binaural_right_45deg_foa.wav](../codes/chapters/ch15/audio/ch15_06_binaural_right_45deg_foa.wav) | `-19.02` / `-15.85` | **`-3.169`** | FOA `-45°` 右前声源精确镜像解码：右耳更响且早到 `-0.38 ms` ITD，声像跳至右前方 |
| [ch15_07_mono_downmix_spatial_collapse.wav](../codes/chapters/ch15/audio/ch15_07_mono_downmix_spatial_collapse.wav) | `-18.39` / `-18.39` | **`0.000`** | 同一 `+45°` 音频单声道混缩（仅留 $W_{\mathrm{FOA}}$，$Y=Z=X=0$）：左右耳逐点相等，声像瞬间塌回大脑正中 |

> **🧪 动手交互实验（1 分钟玩懂 FOA 罗盘与空间坍缩）：[打开 Lab 6 面板 B（FOA 方位罗盘与单声道坍缩实时试听）](../assets/readme/lab/lab06_quantization_vram_spatial.html)**
>
> 1. 戴上耳机，切到 **面板 B**，把方位角滑块拖到 **`+45°`（左前）** 并点击试听，观察四通道柱状图 $[W_{\mathrm{FOA}}, Y, Z, X]$ 的正负号变化；
> 2. 勾选 **反例 B（Mono Downmix 单声道混缩）**，亲眼看着声强保留率 $\|\bar{\mathbf{I}}_a\|/\bar{E}$ 从 `1.00` 瞬间归零 `0.00`，同时耳中的声音从左前方猛地缩回正中；
> 3. 再拖动相位抖动滑块至 `90°`，验证伪扩散度实时跳到 `0.595`，与上方 `图 70(b)` 及 `ch15_05 / ch15_07` 完全对应！

<a name="sec-15-3-3"></a>

### 15.3.3 空间音频大模型谱系与 SING 单麦物理微结构剖析

为了避免单声道坍缩并赋予大模型“既听清是什么、又知道在哪里”的三维听觉智能，2024～2026 年的空间音频大模型沿着**三条清晰支柱**演进：

- **传感器输入形态**：从 2 通道双耳（`Spatial-AST/BAT`）扩展到 4 通道 FOA（`Sci-Phi/Spatial-Omni`）与单麦物理微结构（`SING`）；
- **语义—空间融合方式**：从早期特征适配器演进至语义—空间解耦双流 Q-Former（`SAIL`）与分层推理（`HLR-LLM`）；
- **空间音频生成**：从双耳扩散与流匹配（`BinauralGrad/BinauralFlow`）与 `SpatialSonic`，跃迁至全景 `OmniAudio` 与 `Audible World Models`。

下表按“传感器形态 $\to$ 融合机制”梳理最核心的 8 个空间音频大模型坐标：

| 代表模型 / 论文（核验出处） | 空间输入形态 | 核心架构与空间编码机制 | 解锁的核心能力 |
|---|---|---|---|
| **Spatial-AST & BAT**（`2402.01591`，ICML 2024） | 双耳 2 通道音频 | [式 (5)](https://arxiv.org/html/2402.01591v1) 的左右耳梅尔谱与 IPD 正余弦的梅尔投影 $\to$ **Spatial-AST** $\to$ LLaMA-2-7B | 声音类别、方向、距离与空间问答 |
| *Can LLMs Understand Spatial Audio?*（`2406.07914`） | 多通道 / FOA | 向听觉 LLM 显式注入有功声强与空间适配器 | 比较有无声强矢量时的定位误差，并按方向提示提取语音 |
| **ELSA**（`2409.11369`） | 空间音频用四通道 FOA，另支持单声道 | 空间感知对比学习（Spatial CLAP）+ DOA 回归 | 在音频—文本超球面同步编码语义、3D 方向、距离与混响 |
| **SING**（`2504.08907`） | **单麦 + 物理微结构** | 非对称微腔方向性谱凹口 + Whisper + LoRA `LLaMA-3.2-3B` | **零多麦阵列**，单麦可穿戴定位与识别（*OmniTalk* `25.72°` / `5.3` WER） |
| **SAVVY** / 方向性多说话人 LLM（`2506.05414`、`2506.14973`、`2602.07211`） | 视听空间 / 眼镜阵列 | 第一视角视听 3D 推理或阵列方向线索 + SOT 解码 | 视野外发声体定位、鸡尾酒会方向选择性转写与翻译 |
| **Sci-Phi**（`2510.05542`） | 4 通道 FOA | 空间和频谱双编码器 $\to$ LLM | 一次描述至多四个方向性声源，包括方位、距离、响度和清晰度 $C_{50}$，并估计房间体积与混响时间 $T_{60}$ |
| **Spatial-Omni**（`2606.10738`） | 4 通道 FOA（AmbiX） | 轻量 FOA 声强编码器（**SO-Encoder**）热插拔接入全模态 LLM | 免从零重训大模型主干，即插即用注入三维方向感知 |
| **SAIL** / **HLR-LLM**（`2609.34347`、`2610.21588`） | 双耳音频 / 视听输入与双耳分支 | 声学与空间双流 Q-Former（SAIL），听辨 $\to$ 定位 $\to$ 推理（HLR） | SAIL 按声源关联事件和空间属性，HLR 跨视角推理场景关系 |

从单声道合成双耳语音时，**BinauralGrad**（`2205.14807`）分两阶段扩散生成，**BinauralFlow**（`2505.22865`）用因果网络和条件流匹配支持流式推理。**SpatialSonic**（`2410.10676`）用方位状态矩阵引导文本生成立体声。**OmniAudio**（`2504.14906`）从 $360^\circ$ 视频生成四通道 FOA。**Audible World Models**（`2609.38444`）把声源固定在重建的三维几何上，沿听者轨迹离线渲染空间声。 [MovingListenerBench](https://arxiv.org/html/2612.19604v1) 分双耳与 FOA、有无反射四种条件。听者右转会让静止声源相对左移，给出文字方位再测试可排查推理错误。

#### 深度解剖：SING（`arXiv:2504.08907`）如何用“单麦 + 物理微结构”实现空间定位？

在超轻智能眼镜或胸针上，部署 4～8 支同步麦克风受限于厘米级孔径下限与多路 ADC 功耗。Mishra、Roy 等人提出的可穿戴空间音频大模型 **SING**（`arXiv:2504.08907`）另辟蹊径：**它只用 1 支单声道麦克风，但在外部包裹一枚 3D 打印的非对称声学微腔壳体**，用无源声学物理直接代替多通道硬件。

其灵感来自人耳廓 HRTF，物理机制只需一行四分之一波长公式就能看懂：当声波从不同水平方位角 $\phi$ 射入非对称微腔，内部不同长度的亚厘米通道（典型程差 $\Delta L \approx 1\text{–}4\ \mathrm{cm}$）引发角度相关的多径干涉与谐振，在 $f \approx c / (2\Delta L)$ 到 $c / (4\Delta L)$ 对应的中高频段（约 **`2～7.5 kHz`**）刻出随方位角唯一漂移的**方向性频谱凹口（Spectral Notches）**：

$$Y_{\mathrm{SING}}(f) = H_{\mathrm{SING}}(f, \phi)\,S(f) + N(f) \tag{15-19}$$

由于对数梅尔谱天然保留高频谱凹口指纹，单麦调制后的音频无需改动任何多通道接口，直接送入 **Whisper 编码器**与 LoRA 微调的 **`LLaMA-3.2-3B`** 即可同时输出语义转写与 3D 方位（*OmniTalk* 实测 `25.72°` 平均定位误差、`5.3` WER）。

在实验 `E15-10` 中，我们用单麦（$M_{\mathrm{mic}} = 1$）3 凹口非对称微结构模型（凹口分布在 `2.0–6.8 kHz`）在 8 个 $45^\circ$ 扇区上检验了它的物理优势与**可证伪失效边界**：

| 测试声学条件（单麦 8 扇区 $360^\circ$ 定位） | 扇区分类准确率（%） | 平均绝对角误差 MAE（度） | 物理成因剖析 |
|---|---:|---:|---|
| **`16 kHz` 宽带语音**（`0.1～7.8 kHz`） | **`98.00%`** | **`1.57°`** | 宽带声完整照亮 3 条高频微结构凹口，单麦即可打破前后与左右混淆 |
| **电话频谱代理**（`<= 3.4 kHz`） | `58.50%` | `39.60°` | 压低 `3.4 kHz` 以上幅度削弱 3 条凹口中的 2 条，可辨识度骤降 |
| **`1 kHz` 纯音窄带声源** | **`12.00%`**（随机基准 `12.5%`） | **`86.40°`** | 声源在凹口频段零能量，单麦频谱法失明（多麦相位阵列仍可定位） |

种子 1410 下，三组各 200 次依次命中 196、117、24 次。八选一随机基线为 12.5%，平均角误差为 90°。电话代理把 3.4 kHz 以上的源幅度设为 0.02，保留同一频率网格，未做完整电话编解码。宽带组按 15 dB 设噪声强度，电话与纯音组分别叠加系数为 0.18、0.08 的半正态噪声，差值不能全归因于带宽。

![图131 FOA 一阶全景声 SO(3) 球谐旋转等变与 SING 单麦物理微结构频谱凹口传感对比](../figures/fig131_concept_foa_so3_sing_sensing.png)

> **图 131 两步导读（左右对照看懂两条空间感知物理路线的硬件与算法边界）**：
>
> 1. **先看 `(a)` 左蓝框（4 通道一阶 FOA + $\mathrm{SO}(3)$ 旋转等变）**：左上标明球面方向 $(\phi, \theta)$（方位 $\phi$、俯仰 $\theta$）与来波向量 $\mathbf{u} = [\cos\theta\cos\phi, \cos\theta\sin\phi, \sin\theta]^\top$；右上绘出 AmbiX 一阶 4 通道 `W(0), Y(1), Z(2), X(3)` 极性；中绿框给出 $4\times 4$ 块对角正交阵 $\mathbf{b}' = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\mathbf{b} = \operatorname{diag}(1, \mathbf{D}^{(1)}(\mathbf{R}))\mathbf{b}$，其中 ACN 序对应 $\mathbf{D}^{(1)}(\mathbf{R}) = \mathbf{P}_{\mathrm{ACN}}\mathbf{R}\mathbf{P}_{\mathrm{ACN}}^\top$（见式 `15-21`）；底部指出 **Sci-Phi / Spatial-Omni** 等 4 路 FOA 同步系统（区别于 **Spatial-AST / BAT** 的 2 路双耳路线）强抗混响、适用会议室/VR/机器人，并须严防与旧 FuMa 通道序混用。
> 2. **再看 `(b)` 右橙框（SING 单麦微结构频谱凹口传感）**：单支麦克风加非对称微腔壳（仅 1 路 ADC、零多麦同步），不同入射方向 $(\phi_1, \theta_1)$ 与 $(\phi_2, \theta_2)$ 在 **`2–7.5 kHz`** 宽带频谱上刻出位置迥异的凹口指纹，直接以单通道梅尔谱送入 Whisper + LLM 联合解码 `[语义转写] + (φ, θ)`；底部红线强调须保留 `2–7.5 kHz` 高频、避开蓝牙 HFP 窄带截断，最适合超轻耳机与智能眼镜。

> **失效边界**。多个强声源重叠时，单个声强矢量可能指向合成方向。在本例中，SING 电话代理仍有 58.5% 准确率，只有 1 kHz 纯音的 12% 接近随机水平。


---

<a name="sec-15-4"></a>

## 15.4 [★★ 进阶选读] FOA 球谐 $\mathrm{SO}(3)$ 旋转等变与助听器 `<5 ms` 声学延迟墙

本节面向深入研究可穿戴空间感知、头戴式 AR/VR 全模态交互与临床助听算法的读者（首遍通读可跳至 §15.5）。我们将从两个截然不同却同样冷峻的物理定律切入：一是当智能眼镜佩戴者转头时，全景声球谐场如何在三维旋转群 $\mathrm{SO}(3)$ 下保持精确等变而不失锁；二是当语音增强进入开放式助听器耳道时，空气直达漏声如何筑起全音频工程界最苛刻的 **`<5 ms` 声学梳状滤波墙**。

<a name="sec-15-4-1"></a>

### 15.4.1 [★★ 进阶选读] $\mathrm{SO}(3)$ Wigner-D 一阶旋转等变与头动稳定化


智能眼镜或头戴耳机佩戴者每说一句话都可能伴随着抬头、摇头与侧耳倾听。如果在空间大模型中直接用机载坐标系下的声强矢量去记忆“左边那位发言人”，用户只要向左转头 $45^\circ$，同一个发言人就会跑进正前方，导致多轮对话的身份绑定全盘错乱。

幸运的是，一阶全景声（AmbiX FOA）天然构成三维旋转群 $\mathrm{SO}(3)$ 的线性表示：无论头部怎么转动，只需要对 4 通道音频左乘一个由 IMU 姿态角决定的 $4 \times 4$ 实正交矩阵，就能把机载声场无损旋转回世界坐标系（或反之），且总能量与混响扩散度丝毫不变。


设声源位于正前方 $\mathbf{u} = [1, 0, 0]^\top$，在 AmbiX ACN 序 $[W_{\mathrm{FOA}}, Y, Z, X]^\top$ 下单样本向量为 $\mathbf{b} = [1, 0, 0, 1]^\top$。现将声场绕竖直 $+z$ 轴逆时针旋转 $+90^\circ$（等效于佩戴者向右转头 $90^\circ$，原正前方声源落到佩戴者正左方 $+y$ 轴）。

三维旋转矩阵为 $\mathbf{R}_z(90^\circ) = \begin{bmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}$，它把 $(X, Y, Z) = (1, 0, 0)$ 映射到 $(X', Y', Z') = (0, 1, 0)$。保持全向声压 $W'_{\mathrm{FOA}} = 1$ 不变，按 ACN 顺序重排得到旋转后的全景声矢量 $\mathbf{b}' = [1, 1, 0, 0]^\top$，与 §15.3.1 玩具例中的正左方平面波完全一致。


任意三维刚体旋转可由内禀 Z-Y-X 欧拉角——偏航 $\alpha_{\mathrm{yaw}}$、俯仰 $\beta_{\mathrm{pitch}}$、横滚 $\gamma_{\mathrm{roll}}$——唯一参数化为特殊正交群元素 $\mathbf{R} \in \mathrm{SO}(3)$：

$$\mathbf{R}(\alpha_{\mathrm{yaw}}, \beta_{\mathrm{pitch}}, \gamma_{\mathrm{roll}}) = \mathbf{R}_z(\alpha_{\mathrm{yaw}})\,\mathbf{R}_y(\beta_{\mathrm{pitch}})\,\mathbf{R}_x(\gamma_{\mathrm{roll}}), \qquad \mathbf{R}^\top \mathbf{R} = \mathbf{I}_3, \quad \det(\mathbf{R}) = +1. \tag{15-20}$$

在实球谐函数展开下，第 $n$ 阶球谐子空间在三维旋转下封闭，其变换矩阵即**实 Wigner-D 矩阵** $\mathbf{D}^{(n)}(\mathbf{R}) \in \mathrm{SO}(2n+1)$（高阶 $n \ge 2$ 详见[附录 C §22.4](22_appendix-advanced-math.md#sec-22-4)）。对于一阶全景声（$n \in \{0, 1\}$）：

- 零阶标量声压 $W_{\mathrm{FOA}}$（球对称常函数 $Y_0^0 = 1$）在任意三维旋转下严格不变，对应 $\mathbf{D}^{(0)}(\mathbf{R}) = [1]$；
- 一阶偶极子按笛卡尔顺序 $\mathbf{v}_{\mathrm{xyz}} = [X, Y, Z]^\top$ 遵循物理矢量旋转 $\mathbf{v}'_{\mathrm{xyz}} = \mathbf{R}\mathbf{v}_{\mathrm{xyz}}$。

由于 AmbiX 采用 ACN 序 $[W_{\mathrm{FOA}}, Y, Z, X]^\top$，引入正交置换矩阵 $\mathbf{P}_{\mathrm{ACN}}$ 将 $(X, Y, Z)$ 映射为 $(Y, Z, X)$：

$$\mathbf{P}_{\mathrm{ACN}} = \begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) = \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{P}_{\mathrm{ACN}}\,\mathbf{R}\,\mathbf{P}_{\mathrm{ACN}}^\top \end{bmatrix} \in \mathrm{SO}(4). \tag{15-21}$$

**把它展开看一眼就彻底透明**：对于最常见的水平转头偏航角 $\alpha$（即 $\mathbf{R} = \mathbf{R}_z(\alpha)$），按 $[W_{\mathrm{FOA}}, Y, Z, X]^\top$ 排列的完整 $4\times 4$ 矩阵写出来只有四个非零三角项：

$$\mathbf{D}_{\mathrm{AmbiX}}\bigl(\mathbf{R}_z(\alpha)\bigr) = \begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & \cos\alpha & 0 & \sin\alpha \\ 0 & 0 & 1 & 0 \\ 0 & -\sin\alpha & 0 & \cos\alpha \end{bmatrix}.$$

对照看极好懂：第 1 行 $W_{\mathrm{FOA}}$ 和第 3 行 $Z$（竖直轴）纹丝不动，只有水平偶极子 $(Y, X)$ 同步转动——$Y' = \cos\alpha\,Y + \sin\alpha\,X$、$X' = -\sin\alpha\,Y + \cos\alpha\,X$。代入 $\alpha = 90^\circ$ 和 $\mathbf{b} = [1, 0, 0, 1]^\top$，一秒心算就给出 $[1, 1, 0, 0]^\top$！

将 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$ 作用于 4 通道 FOA 矩阵 $\mathbf{B} \in \mathbb{R}^{4 \times N}$ 得到 $\mathbf{B}' = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\mathbf{B}$。利用 $\mathbf{P}_{\mathrm{ACN}}^\top \mathbf{P}_{\mathrm{ACN}} = \mathbf{I}_3$ 与 $\mathbf{R}^\top \mathbf{R} = \mathbf{I}_3$，立即验证以下三条核心代数性质：

1. **严格正交与群同态性**：

$$\begin{aligned}
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})^\top \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) &= \mathbf{I}_4, \qquad \det\!\bigl(\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\bigr) = \det(\mathbf{R}) = +1, \\
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2 \mathbf{R}_1) &= \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_2)\,\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}_1).
\end{aligned} \tag{15-22}$$

2. **有功声强矢量严格 $\mathrm{SO}(3)$ 等变性**：因为 STFT 是逐通道线性算子且 $\mathbf{R}$ 为实矩阵，旋转后 $W'_{\mathrm{FOA}}[k,\ell] = W_{\mathrm{FOA}}[k,\ell]$、$\mathbf{v}'[k,\ell] = \mathbf{R}\mathbf{v}[k,\ell]$，代入式 `(15-13)` 得：

$$\mathbf{I}_a\!\bigl(\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\mathbf{B}\bigr) = \operatorname{Re}\!\Bigl(W_{\mathrm{FOA}}^*\,(\mathbf{R}\mathbf{v})\Bigr) = \mathbf{R}\,\operatorname{Re}\!\bigl(W_{\mathrm{FOA}}^* \mathbf{v}\bigr) = \mathbf{R}\,\mathbf{I}_a(\mathbf{B}). \tag{15-23}$$

3. **声能密度与扩散度严格 $\mathrm{SO}(3)$ 不变性**：因正交变换保欧氏范数 $\|\mathbf{R}\mathbf{v}\|_2^2 = \|\mathbf{v}\|_2^2$ 且 $\|\mathbf{R}\bar{\mathbf{I}}_a\|_2 = \|\bar{\mathbf{I}}_a\|_2$，故：

$$E(\mathbf{B}') = \frac{1}{2}\Bigl(|W_{\mathrm{FOA}}|^2 + \|\mathbf{R}\mathbf{v}\|_2^2\Bigr) = E(\mathbf{B}), \qquad \psi(\mathbf{B}') = 1 - \frac{\|\mathbf{R}\bar{\mathbf{I}}_a\|_2}{\bar{E}} = \psi(\mathbf{B}). \tag{15-24}$$

**数值自检（`E15-11`）**：对初始方向 $(35^\circ, 15^\circ)$ 的 FOA 信号施加复合旋转 $\mathbf{R}_1(40^\circ, -20^\circ, 15^\circ)$ 与 $\mathbf{R}_2(-55^\circ, 25^\circ, -10^\circ)$，纯 NumPy 验证全部达双精度机器零：正交误差 $2.22\times 10^{-16}$、行列式 $+1.0$、群同态误差 $1.11\times 10^{-16}$、声强等变误差 $8.66\times 10^{-17}$，声能与扩散度误差 $0.0$，方位精准旋至 $(77.5524^\circ, 39.8134^\circ)$。

在空间音频大模型中，式 `(15-21)` 可直接复用于**等变数据增强**（随机旋 4 通道并同步改文本坐标，零成本实现全向覆盖）与**在线头动补偿**（读取眼镜 IMU 四元数逆旋回世界坐标系，确保佩戴者转头时不丢空间记忆）。

> **本小节失效边界**：式 `(15-21)` 要求 4 通道 FOA 物理共点且频率低于四面体胶囊的**空间混叠截止频率**；半径 $r \approx 1.5\ \mathrm{cm}$ 的小型胶囊在 `> 4～5 kHz` 会出现有限差分偏差。若 IMU 与音频帧时间戳失步超过 `30～50 ms`，快速甩头期间的滞后逆旋会反向引入方向拖影。

<a name="sec-15-4-2"></a>

### 15.4.2 [★★ 进阶选读] 开放式助听器 `<5 ms` 声学梳状滤波墙与超低延迟神经增强

第 11～12 章关注话轮交接的等待时间，第 3 章 Mimi 的 `80 ms` 是相邻帧之间的时间。**开放式助听器（Open-Fit Hearing Aid）**与**通透模式耳机**还要考虑耳膜处直达声与处理声的相对延迟。以下用梳状滤波模型解释为什么这里要考察 `<5 ms` 的处理预算。

为消除堵塞耳道引发的“自身说话轰鸣感（堵耳效应）”，轻中度听损助听器多采用开放式耳塞或留通气孔。这样外界环境声以 `< 0.1 ms` 延迟直接漏进耳膜；经麦克风、ADC、神经网络增强再由受话器播出的处理声则晚到 $\tau_p$ 毫秒。两路同源却错开 $\tau_p$ 毫秒的声波在鼓膜前发生线性干涉：凡是半波长奇数倍的频率两两反相抵消，在语音频带挖出一排密密麻麻的深沟——形似钢梳，人耳立刻听到刺耳空洞的“铁罐回音”。


设直达漏声增益 $g_d = 1.0$、处理通路增益 $g_p = 0.85$。手算三档延迟在人类语音核心频带 `[300, 4000] Hz` 内刻出的干涉凹口：

- **常规短帧降噪 $\tau_p = 12.0\ \mathrm{ms}$**：首凹口在 $f_{\mathrm{notch},0} = \frac{1}{2 \times 0.012} = \mathbf{41.67\ \mathrm{Hz}}$，凹口间距仅 $\Delta f = \frac{1}{0.012} = \mathbf{83.33\ \mathrm{Hz}}$，整个语音频带被切出 **`44` 道深度 `21.82 dB` 的深沟**，每个元音共振峰都被割裂。
- **临界红线 $\tau_p = 5.0\ \mathrm{ms}$**：首凹口 $f_{\mathrm{notch},0} = \frac{1}{2 \times 0.005} = \mathbf{100.0\ \mathrm{Hz}}$，间距 $\Delta f = \frac{1}{0.005} = \mathbf{200.0\ \mathrm{Hz}}$。于是凹口正好钉在 **`100, 300, 500, 700, 900, …, 3900 Hz`**——闭区间 `[300, 4000] Hz` 内整整切出 **`19` 道深沟**（其中 `300 Hz` 恰落端点，严格内部 `(300, 4000) Hz` 为 `18` 道），密集横穿 $F_1 / F_2 / F_3$ 共振峰，成为心理声学耐受的最后边界。
- **超低延迟目标 $\tau_p = 2.0\ \mathrm{ms}$**：首凹口推远至 **`250.0 Hz`**，间距扩至 **`500.0 Hz`**，整个语音频带仅剩 **`7` 道宽缓起伏**（典型 DSP `1.5 ms` 为 `6` 道，`1.0 ms` 仅 `4` 道），听感染色微弱得多。


将直达漏声与延迟 $\tau_p$ 秒、增益 $g_p$ 的处理声在鼓膜处叠加，系统的连续频率传递函数为前馈梳状滤波器：

$$H_{\mathrm{comb}}(f; \tau_p) = g_d + g_p\,e^{-\mathrm{j} 2\pi f \tau_p}. \tag{15-25}$$

取模平方并展开欧拉公式 $e^{-\mathrm{j} 2\pi f \tau_p} = \cos(2\pi f \tau_p) - \mathrm{j}\sin(2\pi f \tau_p)$：

$$\begin{aligned}
\bigl|H_{\mathrm{comb}}(f; \tau_p)\bigr| &= \sqrt{\bigl(g_d + g_p\cos(2\pi f \tau_p)\bigr)^2 + \bigl(-g_p\sin(2\pi f \tau_p)\bigr)^2} \\
&= \sqrt{g_d^2 + g_p^2 + 2 g_d g_p \cos(2\pi f \tau_p)}.
\end{aligned} \tag{15-26}$$

当 $\cos(2\pi f \tau_p) = -1$ 即 $2\pi f \tau_p = (2m + 1)\pi$ 时出现相消凹口；当 $\cos(2\pi f \tau_p) = +1$ 时出现相长峰。由此得到凹口位置、间距与峰谷染色深度：

$$\begin{aligned}
f_{\mathrm{notch}, m} &= \frac{2m + 1}{2\tau_p}, \quad m = 0, 1, 2, \dots, \qquad \Delta f_{\mathrm{comb}} = \frac{1}{\tau_p}, \\
D_{\mathrm{p2v}} &= 20\log_{10}\frac{g_d + g_p}{\lvert g_d - g_p \rvert}\ \mathrm{dB}.
\end{aligned} \tag{15-27}$$

当 $g_d=1.0$、$g_p=0.85$ 时，理想峰谷深度为 $20\log_{10}(1.85/0.15)=21.82\,\mathrm{dB}$。两路增益趋于相等时，理想反相点的幅度趋于零，谷底电平趋于负无穷，而峰值减谷底所得的深度趋于正无穷。延迟决定相邻凹口的频率间隔。

**为何 `5 ms`（$\Delta f_{\mathrm{comb}} = 200\ \mathrm{Hz}$）会成为心理声学悬崖？** 在人声核心频段 `1～2 kHz`，人耳听觉等效矩形带宽（ERB 临界频带）约为 `130～240 Hz`。

一旦 $\tau_p \gtrsim 5\text{–}10\ \mathrm{ms}$ 使 $\Delta f_{\mathrm{comb}} \le \mathrm{ERB}$，多道峰谷挤进单个或相邻临界频带，立刻诱发金属染色与频率为 $1/\tau_p$ 的重复音高感；反观 `1.5 ms`（$\Delta f = 667\ \mathrm{Hz}$），凹口远宽于 ERB，自然融入房间声学。实验 `E15-12` 核对了各档延迟：

| 系统延迟档位 $\tau_p$ | 对应代表架构 | 首凹口（Hz） | 凹口间距（Hz） | `[300, 4000] Hz` 凹口数 | 是否满足 `<5 ms` 墙 |
|---:|---|---:|---:|---:|---|
| **`1.0 ms`** | 超低延迟最小相位 DSP / RNN | `500.00` | `1,000.00` | **`4`** | 是（临床理想区） |
| **`1.5 ms`** | 临床数字助听器典型通路 | `333.33` | `666.67` | **`6`** | 是（临床理想区） |
| **`2.0 ms`** | 可穿戴低延迟神经前端 | `250.00` | `500.00` | **`7`** | 是（临床可接受区） |
| `5.0 ms` | 开放式助听心理声学耐受上限 | `100.00` | `200.00` | `19`（内部为 `18`） | 临界上限 |
| **`12.0 ms`** | 常规短帧 STFT 降噪 | `41.67` | `83.33` | **`44`** | **否（金属空洞染色）** |
| **`80.0 ms`** | Mimi `12.5 Hz` 流式编解码单帧 | `6.25` | `12.50` | **`296`** | **否（且超 `20 ms` 回声阈）** |

若耳道直通路径的预算小于 5 ms，仅一个 20～80 ms 的编解码帧就会超出预算。Wu 与 Braun（`arXiv:2409.10358`）比较了非对称窗、可学习窗、自适应时域滤波器组和未来帧预测。以下把研究观察与本书的工程设想分开。

1. **非对称分析与合成窗**。无未来前瞻时，非对称 STFT 的算法延迟由合成窗长决定：$\tau_{\mathrm{STFT}} = (L_{\mathrm{syn}} - H)/f_s + H/f_s = L_{\mathrm{syn}}/f_s$。因此缩小 $L_{\mathrm{syn}} \ll L_{\mathrm{ana}}$ 可将延迟压至 `1–2 ms`，同时保留长分析窗 $L_{\mathrm{ana}}$ 的历史频率分辨率；论文实验中，小模型收益比强基线更明显。
2. **可学习窗和未来帧预测**。可学习窗允许模型调整分析与重建方式。若用预测补偿延迟，还需检查真实录音，论文在相同延迟下没有观察到预测带来一致改善。
3. **低延迟网络**。Wu 与 Braun 的 Mamba 模型在 20 ms 时表现较好，缩短延迟后性能下降。比较不同网络时要固定延迟，并在目标设备上另测处理时间。
4. **工程示例**。在耳道直通路径上只运行低延迟波束形成与掩码处理。把场景识别和说话人选择放在旁路，较慢的模型只更新控制参数，前端不等待它返回。


![图71 开放式助听器 <5 ms 声学梳状滤波墙：1/2/5/12 ms 幅频凹口密度与神经编解码延迟对比](../figures/fig71_ch14_hearing_aid_comb_wall.png)

> **图 71 两步导读（`(a) → (b)` 对比单条梳齿谱与全音频生态延迟天梯）**：
>
> 1. **先看 `(a)` 左图（四档延迟梳状滤波曲线，纵轴各错开 `26 dB` 方便对比）**：每条曲线峰谷深均为 **`21.8 dB`**，从上到下随着延迟由 `1 ms → 2 ms → 5 ms → 12 ms` 放宽，语音频带 `[300, 4000] Hz` 的凹口数从 `4 → 7 → 19`（`5 ms` 恰在左端点 `300 Hz` 落 1 凹口，严格内部 `18` 道）暴增至 `44` 道，曲线迅速密集成锯齿状钢梳。
> 2. **再看 `(b)` 右图（对数横轴下的 `<5 ms` 物理壁垒）**：绿色阴影为 `<5 ms` 安全区，仅 `1.5 ms` 临床助听器 DSP（`6` 凹口）安全过关；越过红虚线后，`12 ms` 超低延迟流（`44` 凹口）、`80 ms` 的 Mimi / Qwen-12Hz 与 `160 ms` 的 **ZipCodec**（第 3 章介绍的 `6.25 Hz` 极低帧率编解码器）凹口数一路飙升，彻底无法直连开放式耳道。

> **🎧 耳机 A/B 对比试听（Group C：请先调低音量并戴耳机）**：[**ch15_08_hearing_aid_comb_12ms_vs_2ms.wav**](../codes/chapters/ch15/audio/ch15_08_hearing_aid_comb_12ms_vs_2ms.wav)（`3.20 s`、`16 kHz` 双声道，增益 `0.6381`），左/右耳有效电平均为 `-16.68 dBFS`。
>
> - **前半段 `[0.10, 1.42] s`（`12 ms` 延迟，`44` 道凹口）**：三个元音音节带着明显“扣在铁皮罐里说话”的空洞金属染色；
> - **过渡段 `[1.42, 1.78] s`**。开头还有前一段的延迟尾音。
> - **后半段 `[1.78, 3.10] s`**。延迟为 `2 ms`，有 7 道凹口。两段合成的元音顺序相同，但基频和相位不同。要单独比较延迟，须把同一条干声复制两次再施加处理。

> **本小节失效边界**：使用高隔音封闭式耳塞（直达漏声衰减 `> 20 dB`）时，外部漏声梳状滤波减弱，但佩戴者自身骨传导语音仍会在低频与处理声干涉产生“自身声音梳状染色”，因此封闭式助听器通常仍须将端到端延迟压在 `<= 6～8 ms`。

<a name="sec-15-4-3"></a>

### 15.4.3 [★★ 进阶选读] Semantic Hearing 与可穿戴双耳目标声提取

除了“降噪提清晰度”，可穿戴耳机与助听器还面临一个更具全模态特色的命题：**用自然语言动态编程自己听到的真实世界**——例如在繁忙街头“只保留救护车警笛与同伴说话声，静音其余车流”，同时保住警笛原本的三维来向。

这一方向以 **Semantic Hearing**（Veluri 等人，UIST 2023，`arXiv:2311.00320`）与 **Clarity 助听器挑战赛（CEC / CPC2 / CPC3）**为代表。Clarity 在增强赛道融合多麦波束与头动追踪，在可懂度预测赛道直接用冻结语音基础模型（Whisper、HuBERT、M2D-CLAP）接轻量头预测听损人士可懂度；人工耳蜗（CI）前端也正引入低延迟神经增强以降低持续听觉负荷。

Semantic Hearing 在算法层揭示了一条极易被忽视的**双耳空间线索保真法则**：从双耳混合语音 $X_L[k,\ell], X_R[k,\ell]$ 提取目标时，若对左右耳各自跑一套独立的单耳神经掩码 $M_L[k,\ell], M_R[k,\ell]$，即便单耳局部信干比更高，也会直接撕裂声源的三维定位。

目标声源在左右耳之间的**双耳传递函数比（ITF）**定义为：

$$\mathrm{ITF}_{\mathrm{tgt}}[k, \ell] = \frac{S_L[k, \ell]}{S_R[k, \ell]} \implies \mathrm{ILD}_{\mathrm{tgt}}[k, \ell] = 20\log_{10}\left|\frac{S_L[k, \ell]}{S_R[k, \ell]}\right|, \quad \mathrm{IPD}_{\mathrm{tgt}}[k, \ell] = \angle\!\left(\frac{S_L[k, \ell]}{S_R[k, \ell]}\right). \tag{15-28}$$

1. **共享双耳实数掩码（Semantic Hearing 准则）**：融合双耳特征预测**同一份非负实数掩码** $M_{\mathrm{shared}}[k, \ell] \in [0, 1]$，同步乘以左右耳频谱得到 $\hat{S}_L = M_{\mathrm{shared}} X_L$ 与 $\hat{S}_R = M_{\mathrm{shared}} X_R$。考察其中的目标分量。只有在 $M_{\mathrm{shared}}[k,\ell]>0$ 且目标双耳频谱均非零时，才能约去掩码并比较 ILD 与 IPD。掩码为零时两耳都静音，比值无定义。对保留的有效点有

$$\frac{M_{\mathrm{shared}}[k, \ell]\,S_L[k, \ell]}{M_{\mathrm{shared}}[k, \ell]\,S_R[k, \ell]} = \frac{S_L[k, \ell]}{S_R[k, \ell]} = \mathrm{ITF}_{\mathrm{tgt}}[k, \ell] \implies \Delta\mathrm{ILD}[k,\ell] \equiv 0, \quad \Delta\mathrm{IPD}[k,\ell] \equiv 0. \tag{15-29}$$

2. **独立分耳掩码的 ILD 畸变（2 组数字手算看清）**：设左前 `+45°` 目标在某时频点的真实双耳幅值为 $|S_L| = 1.0, |S_R| = 0.5$，真实声级差 $\mathrm{ILD}_{\mathrm{true}} = 20\log_{10}(1.0/0.5) = \mathbf{+6.02\ \mathrm{dB}}$。设右前方有强干扰，手算中不另加噪声。根据左右耳各自的信干比，取掩码 $M_L = 0.9, M_R = 0.3$，导致透过后的幅值比变成 $\frac{0.9 \times 1.0}{0.3 \times 0.5} = 6.0$，声级差瞬间扭曲为 **`+15.56 dB`**——凭空叠出 **`+9.54 dB`** 的假偏置，把说话人硬生生拽贴到左耳外侧！反观共享掩码 $M_{\mathrm{shared}} = 0.6$，透过后的幅值比为 $\frac{0.6 \times 1.0}{0.6 \times 0.5} = 2.0$，声级差保持分毫不差的 **`+6.02 dB`**。

实验 `E15-13` 在 `-3.582 dB` 恶劣双耳鸡尾酒会中复现了这一定理：
- **共享双耳实数掩码**：输出 SINR 从 `-3.582 dB` 升至 `+4.741 dB`（净增 **`+8.32 dB`**），时频点加权 ILD 误差低至 **`7.46e-8 dB`**（机器零畸变），全局 ILD 误差仅 `0.365 dB`（仅来自宽带频率重加权）；
- **独立分耳掩码**：虽多换得 `1.34 dB` 局部 SINR（`+6.082 dB`），却把时频点 ILD 严重拉偏 **`5.238 dB`**（全局 ILD 偏离 **`2.095 dB`**），令佩戴者在街头听错警笛方向。

> **本小节失效边界**：共享实数掩码虽然在保留的有效点保持目标声源 ITF，但也按相同比例保留了残余干扰的相位，且在目标与强干扰完全时频重叠时降噪上限弱于双耳多通道维纳滤波器（Binaural MWF-ITF，见姊妹书第 15 章）；高要求助听系统常将“共享掩码 + 双耳多麦复数波束”组合使用。

---

<a name="sec-15-5"></a>

## 15.5 系统选型验收矩阵、全章失效边界与 14 道零 GPU 练习

<a name="sec-15-5-1"></a>

### 15.5.1 五大真实声学场景的硬约束选型与失效边界总表

回到工程落地：面对五花八门的麦克风形态、延迟预算与大模型任务，研发团队不应凭直觉盲目堆叠模型。对照实验 `E15-14` 的确定性硬约束选型器，下表给出五大典型场景的唯一可行前端—全模态架构组合：

| 部署场景 | 麦克风与硬件约束 | 核心延迟红线 | 推荐前端—全模态衔接栈（`E15-14` ID） | 关键防错红线 |
|---|---|---|---|---|
| **1. 开放式助听器 / 通透耳机** | 双耳 2～4 麦，开放式通气耳道 | **`<= 2.0 ms`**（`<5 ms` 梳状墙） | `ULTRA_LOW_LATENCY_HEARABLE`：非对称 STFT / 最小相位因果网络（`1.3 ms`）+ 共享双耳掩码；大模型走慢速旁路 | 不可把 `20～80 ms` 神经编解码器直接串进耳道直通路径 |
| **2. 远场智能音箱 / 会议室** | 4～8 麦同步阵列或 4 通道 FOA | `20～40 ms` 前端预算 | `FOA_OR_ARRAY_SPATIAL_OMNI`：相干 PCM 域 AEC → WPE → MVDR/FOA 声强接入 Spatial-Omni / 方向性 LLM | 不可先做单通道编码再波束，也不可混缩单声道抹除 FOA 方向 |
| **3. 超轻单麦可穿戴眼镜 / 胸针** | 仅 `1` 支单声道麦克风 + 物理微结构 | `30～50 ms` 前端预算 | `SING_MONAURAL_MICROSTRUCTURE`：`16 kHz` 宽带微结构壳体 + Whisper + LoRA LLM | 避开 `8 kHz` HFP 窄带截断与过度平滑的高频压制 |
| **4. 手机免提全双工 Voice Agent** | `1～2` 支近/中场麦克风 + 外放扬声器 | `<= 32 ms` 前端（保 `<300 ms` V2V） | `SINGLE_MIC_CONTINUOUS_GEN_SE_OA`：线性 AEC + 连续输入增强（LLaSE-G1 / UniPASE）+ 观测回混（$\alpha \approx 0.5\text{–}0.7$） | 不可在未联训 ASR 前裸串激进谱减掩码，也不可省去参考回采 AEC |
| **5. 百万小时预训练语料清洗** | 离线多卡 GPU/TPU 集群 | 离线吞吐优先（极低 RTF） | `MIIPHER2_CORPUS_CLEANER`：Miipher-2（冻结 300 余语种 USM + 并行适配器 + WaveFit，TPU v4i 批量 8，`RTF = 0.0078`） | 不可使用高 RTF 自回归增强器拖垮集群，须配音素保真抽检 |

下表将本章六大核心物理与算法机制的一句话可证伪失效边界集中收束，供架构评审与线上排障快速核验：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程补救手段 |
|---|---|---|---|
| **多麦 MVDR 线性波束** | 同步时钟相干 PCM，阵列无空间混叠（$d \le \lambda/2$） | 若各通道先经独立神经编解码器引入 `>= 60°` 随机相位抖动，MVDR 输出 SINR 暴跌 `>14 dB` 且 `-57 dB` 零陷塌陷至 `-12 dB` | 严格遵守“先线性阵列滤波、后神经编解码”级联次序，并开启在线 SRO 补偿 |
| **单麦非线性 SE 直连 ASR / SLM** | 后端识别或语言模型已与该前端端到端联合微调 | 未联训时，激进谱减虽把标准 SDR 推高 `+8.4 dB`，却因正交伪影令 `AB-SDR` 低于原始带噪、ASR 词错率反升 `3` 个百分点 | 加挂零重训观测回混 $\hat{\mathbf{y}} = \alpha\hat{\mathbf{s}} + (1-\alpha)\mathbf{y}$（$\alpha \approx 0.5\text{–}0.7$）或采用 ESPnet-SE++ 联合微调 |
| **离散 token 生成式 SE（SELM 类）** | 中高信噪比且允许轻微音色微调的听感场景 | 当输入信噪比跌至 `<= -5 dB` 时，硬离散量化丢失连续声学置信度，语言模型先验接管并制造近半数流利但错误的音素幻觉 | 改用连续 SSL 输入（LLaSE-G1 / UniSE）+ 低幻觉保真约束（UniPASE）并加 WER 门控 |
| **FOA / AmbiX 空间表征** | 4 通道同步保相传输，单时频点稀疏主导声源 | 将 FOA 混缩为单通道 $W_{\mathrm{FOA}}$ 使方向 Fisher 信息恒为零；独立通道 `90°` 相位失真凭空制造 `0.595` 伪扩散度 | 向空间大模型显式输入有功声强矢量与扩散度（迁移方案，SAIL 原生输入为双耳信号），或采用联合保相编码 |
| **SING 单麦物理微结构** | 校准壳体、宽带激励 | 宽带 98%，电话频谱代理 58.5%，1 kHz 纯音 12%，随机基线 12.5% | 核查凹口频段的有效激励，强窄带环境可比较多麦阵列 |
| **开放式助听器神经增强** | 总通路群延迟严格压制在 `<5 ms`（理想 `1～2 ms`） | 延迟一旦放宽至 `12 ms` 或接入 `80 ms` 神经编解码，漏声干涉在 `[300, 4000] Hz` 切出 `44～296` 道 `21.8 dB` 深沟，引发强烈金属染色 | 采用非对称 STFT / 最小相位因果网络（`0.3～1.3 ms`）+ 共享双耳实数掩码（Semantic Hearing） |

<a name="sec-15-5-2"></a>

### 15.5.2 14 道零 GPU 练习（E15-01 ～ E15-14）与 8 段立体声试听复现

本章全部 14 道练习由纯 NumPy 零 GPU 确定性脚本实现，算法核位于 [`spatial_foa_bridge.py`](../codes/chapters/ch15/core/spatial_foa_bridge.py)，统一入口为 [`chapter15_experiments.py`](../codes/chapters/ch15/chapter15_experiments.py)，8 段立体声/双耳试听音频与校验清单由 [`generate_ch15_audio.py`](../codes/chapters/ch15/examples/generate_ch15_audio.py) 确定性合成。在仓库根目录执行以下命令可在 `0.5 s` 内复现全部 14 组数值并完成 8 段 WAV 字节级校验：

```bash
.venv/bin/python -m codes.chapters.ch15.chapter15_experiments
.venv/bin/python -m codes.chapters.ch15.examples.generate_ch15_audio --check
```

- **🎧 全章 8 段立体声试听快速回溯（请佩戴耳机）**：① 增强与 OA 回混四连听（`§15.1.3`）：`ch15_01` 带噪 $\to$ `ch15_02` 水泡伪影 $\to$ `ch15_03` OA 回混救场 $\to$ `ch15_04` 生成式流形重建；② FOA 双耳与单声道坍缩三连听（`§15.3.2` + [**Lab 6 面板 B**](../assets/readme/lab/lab06_quantization_vram_spatial.html)）：`ch15_05` 左前 `+45°` $\to$ `ch15_06` 右前 `-45°` $\to$ `ch15_07` 单声道坍缩正中；③ 助听器梳状滤波墙 A/B（`§15.4.2`）：`ch15_08` 前半 `12 ms` 铁罐声 vs. 后半 `2 ms` 清澈声。

#### 本章 4 阶练习导览表（初学者推荐按阶梯由浅入深刷题）

| 阶梯层级 | 建议顺序与题号 | 题型定位与建议用时 | 核心训练目标 |
|---|---|---|---|
| **阶梯 1 · 零负担热身** | [E15-06](#e15-06)、[E15-09](#e15-09)、[E15-14](#e15-14) | 算术预算 + 物理直觉 + 选型路由（约 `10 min`） | 无需复数矩阵！先练通 Miipher-2 算力账、双耳混淆锥对称性与五大场景选型红线 |
| **阶梯 2 · 核心手算与分解** | [E15-03](#e15-03)、[E15-04](#e15-04)、[E15-07](#e15-07)、[E15-12](#e15-12) | 线性代数投影 + FOA 声强 + 梳状凹口（约 `20 min`） | 亲手验证 OPD 勾股守恒、OA 伪影 $\alpha^2$ 缩放、FOA 自由场/漫反射极限与 `5 ms` 凹口密度 |
| **阶梯 3 · 反例排查与边界** | [E15-01](#e15-01)、[E15-02](#e15-02)、[E15-05](#e15-05)、[E15-08](#e15-08)、[E15-10](#e15-10) | 复数阵列 + 蒙特卡洛反例实验（约 `30 min`） | 实证独立编解码相位破坏、低信噪比音素幻觉悬崖、单声道坍缩与 SING 窄带失效 |
| **阶梯 4 · ★ 进阶系统挑战** | [E15-11](#e15-11)、[E15-13](#e15-13) | 群表示 $\mathrm{SO}(3)$ + 双耳 ITF 掩码（约 `20 min`） | 检验 Wigner-D 旋转等变机器零精度与 Semantic Hearing 双耳声像零畸变定律 |

> **给初学者的 E15-01 前置热身提示**：按章节顺序排第一的 `E15-01` 涉及 $4\times 4$ 复数协方差矩阵求逆，对纯 ML 背景读者略陡。建议先花 3 分钟做完 **阶梯 1**（`E15-06 / E15-09 / E15-14`）热身，或者先用 `E15-01` 的折叠思路提示把 4 根复数导向箭头画在纸上，再运行脚本复核！

<a id="e15-01"></a>

#### E15-01：姊妹书桥接 —— 4 麦 ULA 延迟求和与无失真 MVDR 对比

**题目**：设 4 麦均匀线阵（ULA）阵元坐标 $x_m = m d$（$m=0,1,2,3$），间距 $d = 0.04\,\mathrm{m}$、工作频率 $f = 2000\,\mathrm{Hz}$、声速 $c = 343\,\mathrm{m/s}$；目标位于法线 $\theta_s = 0^\circ$（$\sigma_s^2 = 1$）、强干扰位于 $\theta_i = +45^\circ$（$\sigma_i^2 = 1$，$\mathrm{SIR} = 0\,\mathrm{dB}$）、各麦白噪声 $\mathrm{SNR} = 20\,\mathrm{dB}$（$\sigma_n^2 = 0.01$）。

按式 `(15-1)`～`(15-2)`（MVDR 对角加载取 $10^{-6}$）计算原始单麦（Mic-0）、延迟求和（DSB）与 MVDR 的输出 SINR、目标幅值响应与干扰衰减，求 MVDR 相对原始单麦及 DSB 的净增益。

<details>
<summary>💡 提示</summary>

1. 远场导向矢量按 $a_m(\theta) = \exp\!\bigl(-\mathrm{j}2\pi f m d \sin\theta / c\bigr)$ 构造：$\theta_s = 0^\circ$ 得 $\mathbf{a}_s = [1, 1, 1, 1]^\top$，$\theta_i = +45^\circ$ 的相邻相移约 $1.036\,\mathrm{rad}$。
2. 干扰加噪声协方差矩阵 $\mathbf{R}_n = \sigma_i^2 \mathbf{a}_i \mathbf{a}_i^H + \sigma_n^2 \mathbf{I}_4$，再按式 `(15-2)` 求解 $\mathbf{w}_{\mathrm{MVDR}}$。
3. 任一权重 $\mathbf{w}$ 的输出信干噪比为 $\mathrm{SINR} = 10\log_{10}\frac{\sigma_s^2 |\mathbf{w}^H\mathbf{a}_s|^2}{\sigma_i^2 |\mathbf{w}^H\mathbf{a}_i|^2 + \sigma_n^2 \|\mathbf{w}\|_2^2}$。可运行 `.venv/bin/python -m codes.chapters.ch15.chapter15_experiments` 核对 `E15-01`。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **原始单麦（Mic-0，$\mathbf{w}_{\mathrm{raw}} = [1, 0, 0, 0]^\top$）**：无任何方向抑制，目标与干扰增益均为 $1$，白噪声功率 $0.01$，输出信干噪比：

   $$\mathrm{SINR}_{\mathrm{raw}} = 10\log_{10}\frac{1}{1 + 0.01} = \mathbf{-0.043\,\mathrm{dB}}.$$

</details>

<details>
<summary>✅ 最终答案</summary>

2. **延迟求和（DSB）**：取等权重 $\mathbf{w}_{\mathrm{DSB}} = \frac{1}{4}[1, 1, 1, 1]^\top$，目标幅值 $|\mathbf{w}_{\mathrm{DSB}}^H\mathbf{a}_s| = 1.0$，白噪声功率缩至 $\frac{1}{4}\times 0.01 = 0.0025$；对 $+45^\circ$ 干扰的四箭头矢量和模长平方为 $|\mathbf{w}_{\mathrm{DSB}}^H\mathbf{a}_i|^2 = 0.1959$（干扰响应 **`-7.080 dB`**），故输出 $\mathrm{SINR}_{\mathrm{DSB}} = 10\log_{10}\frac{1}{0.1959 + 0.0025} = \mathbf{7.025\,\mathrm{dB}}$。
3. **无失真 MVDR**：由式 `(15-2)` 算得权重严格保持目标幅值 $|\mathbf{w}_{\mathrm{MVDR}}^H\mathbf{a}_s| = \mathbf{1.0000}$ 零失真，并在 $+45^\circ$ 处挖出 **`-57.254 dB`** 深零陷，输出信干噪比跃升至 **`25.076 dB`**。
4. **净增益总结**：MVDR 相对单麦净增 **`+25.119 dB`**，相对 DSB 净增 **`+18.051 dB`**，且不破坏目标人声相位与频谱包络。

</details>

<a id="e15-02"></a>

#### E15-02：先阵列后编码与独立编解码相位破坏的级联次序

**题目**：沿用 [E15-01](#e15-01) 算得的 4 麦 MVDR 固定权重 $\mathbf{w}_{\mathrm{MVDR}}$，假设各麦克风在波束成形前分别经过独立神经音频编解码器，每通道引入均匀随机相位抖动 $\Delta\phi_m \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$，令等效导向矢量变为 $\tilde{\mathbf{a}} = \mathbf{a} \odot e^{\mathrm{j}\Delta\boldsymbol{\phi}}$。

取 $\sigma_\phi \in \{0^\circ, 15^\circ, 30^\circ, 60^\circ, 90^\circ\}$、每档 `300` 次蒙特卡洛试验（`seed=1402`），对照式 `(15-3)` 统计各档平均输出 SINR，并求 $\sigma_\phi = 60^\circ$ 时的 SINR 跌落与干扰泄漏电平。

<details>
<summary>💡 提示</summary>

1. 先用闭合式 `(15-3)` 心算趋势：当 $\sigma_\phi = 60^\circ = \pi/3$ 时，$\operatorname{sinc}_{\mathrm{rad}}(\pi/3) = \frac{\sin(\pi/3)}{\pi/3} = \frac{3\sqrt{3}}{2\pi} \approx 0.8270$，平方约 $0.6839$，意味着 $1 - 0.6839 \approx 31.6\%$ 的干扰功率乘以 $\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2$ 直接灌穿零陷！
2. 同时目标导向矢量 $\tilde{\mathbf{a}}_s$ 也会失配，导致 $|\mathbf{w}_{\mathrm{MVDR}}^H\tilde{\mathbf{a}}_s| < 1$（目标自相消）。
3. 运行 `chapter15_experiments.py` 复核 300 次蒙特卡洛均值。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **五档抖动平均 SINR 扫描结果（`seed=1402`，`n_trials=300`）**：
   - `0°`（相干 PCM 先阵列后编码）：**`25.076 dB`**（干扰零陷 `-57.254 dB`，目标幅值 `1.0000`）；
   - `15°`：`20.556 dB`（干扰抬升至 `-23.545 dB`，跌落 `-4.520 dB`）；
   - `30°`：`16.845 dB`（干扰 `-18.719 dB`，跌落 `-8.231 dB`）；
   - **`60°`**：**`10.355 dB`**（目标幅值跌至 `0.8598`）；
   - `90°`：`5.823 dB`（干扰 `-9.674 dB`，目标幅值仅 `0.7201`）。

</details>

<details>
<summary>✅ 最终答案</summary>

2. **60° 诊断**。平均 SINR 下降 14.721 dB。300 次泄漏功率先平均后转分贝为 −10.0703 dB，先转分贝后平均为 −12.3774 dB。与式 `(15-3)` 对照应取前者。
3. **工程结论**：多麦系统必须坚持“相干 PCM 域先做 AEC/WPE/MVDR，再送入神经音频编解码器或大模型”。

</details>

<a id="e15-03"></a>

#### E15-03：Iwamoto OPD 正交投影分解与 AB-SDR 伪影惩罚

**题目**：在 $16\,\mathrm{kHz}$、$N = 4096$ 点单位均方根谐波语音 $\mathbf{s}$ 与 `+3 dB` 平稳白噪声 $\mathbf{n}$（`seed=1403`）上，构造三路输出：

- （1）原始带噪 $\mathbf{y} = \mathbf{s} + \mathbf{n}$；（2）线性 MVDR 输出 $\hat{\mathbf{s}}_{\mathrm{MVDR}} = \mathbf{s} + 0.316\mathbf{n}$；（3）激进非线性增强输出 $\hat{\mathbf{s}}_{\mathrm{SE}} = 0.90\mathbf{s} + 0.14\mathbf{n} + 0.22\mathbf{a}_\perp$，其中 $\mathbf{a}_\perp$ 为正交于 $\operatorname{span}\{\mathbf{s}, \mathbf{n}\}$ 的单位均方根伪影。

按式 `(15-4)`～`(15-6)` 计算三者的标准 SDR、残余 $\mathrm{SNR}_{\mathrm{res}}$、目标信伪比 $\mathrm{SAR}_{\mathrm{tgt}}$ 及 $\lambda_{\mathrm{art}} = 10.0$ 下的 AB-SDR，并校验非线性输出的勾股守恒与正交误差。

<details>
<summary>💡 提示</summary>

1. 原始带噪 $\mathbf{y}$ 与线性 MVDR 均完全落在二维物理子空间 $\operatorname{span}\{\mathbf{s}, \mathbf{n}\}$ 内，故投影到正交补空间的伪影分量 $\mathbf{e}_{\mathrm{art}} \equiv \mathbf{0}$，标准 SDR 与 AB-SDR 必然严格相等。
2. 对激进非线性输出 $\hat{\mathbf{s}}_{\mathrm{SE}}$，近似正交下可先估算：$P_t \approx 0.90^2 = 0.81$、$P_n \approx 0.14^2 \times 0.501 = 0.0098$、$P_a = 0.22^2 = 0.0484$。标准分母仅 $0.0098 + 0.0484 = 0.0582$（SDR 高达 `~11.4 dB`），而 AB-SDR 分母把 $P_a$ 放大 10 倍变为 $0.0098 + 0.484 = 0.4938$，立刻拖垮至 `~2.15 dB`！
3. 运行 `chapter15_experiments.py` 核对含有限长弱相关性（`seed=1403`）的四位精确结果。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **零伪影两路（标准 SDR = AB-SDR）**：
   - 原始带噪 $\mathbf{y}$：$\|\mathbf{e}_{\mathrm{art}}\|_2^2 = \mathbf{0.0}$，$\mathrm{SDR} = \mathrm{AB\text{-}SDR} = \mathbf{3.0742\,\mathrm{dB}}$；
   - 线性 MVDR：$\|\mathbf{e}_{\mathrm{art}}\|_2^2 = \mathbf{0.0}$，噪声功率压低约 `10 dB`，$\mathrm{SDR} = \mathrm{AB\text{-}SDR} = \mathbf{13.0302\,\mathrm{dB}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

2. **激进非线性单麦 SE**：
   - 残余信噪比 $\mathrm{SNR}_{\mathrm{res}} = \mathbf{19.1744\,\mathrm{dB}}$，标准 $\mathrm{SDR} = \mathbf{11.4455\,\mathrm{dB}}$（高出原始 `+8.37 dB`），$\mathrm{SAR}_{\mathrm{tgt}} = \mathbf{12.2479\,\mathrm{dB}}$。脚本另报的 `nonlin_sar_db` 为 12.3001 dB，分子把残余噪声功率也计入了。
   - 施加 $\lambda_{\mathrm{art}} = 10.0$ 伪影惩罚后，$\mathrm{AB\text{-}SDR}$ 骤跌 `-9.28 dB` 至 **`2.1606 dB`**，反而低于原始带噪输入（`3.0742 dB`）！
3. **严格正交与守恒核验**：勾股能量守恒误差仅 **`9.09e-13`**，最大两两内积正交误差仅 **`8.35e-13`**（双精度机器零级），从几何上彻底解释了“高 SDR 却高 WER”的 SE-ASR 失配悖论。

</details>

<a id="e15-04"></a>

#### E15-04：观测回混（OA）的单调信伪比规律与 U 型 WER 谷底

**题目**：对 [E15-03](#e15-03) 的非线性增强输出 $\hat{\mathbf{s}}_{\mathrm{SE}}$ 与原始观测 $\mathbf{y}$ 施用式 `(15-7)` 的观测回混 $\hat{\mathbf{y}}(\alpha) = \alpha\hat{\mathbf{s}}_{\mathrm{SE}} + (1 - \alpha)\mathbf{y}$，扫描离散网格 $\alpha \in \{0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}$。

校验式 `(15-8)`～`(15-10)` 的伪影能量 $\alpha^2$ 缩放与目标信伪比单调性，并在 $\lambda_{\mathrm{art}} = 10.0$ 与确定性代理词错率模型 $\mathrm{WER}_{\mathrm{proxy}}(\alpha) = 5.0 + 26.0\,\frac{P_n(\alpha)}{P_t(\alpha)} + 260.0\,\frac{P_a(\alpha)}{P_t(\alpha)}$（单位 `%`）下寻找最优混合系数 $\alpha^\star$。

<details>
<summary>💡 提示</summary>

1. 由式 `(15-8)`，原始观测 $\mathbf{y}$ 伪影为零，因此混合后的伪影功率精确等于 $\alpha^2 P_a(1)$：当 $\alpha$ 从 `1.0` 降到 `0.5` 时，伪影功率立刻砍掉四分之三！
2. 目标增益为 $\alpha\gamma_s+(1-\alpha)(1+c)$。在本例中目标信伪比随回混率上升。中间出现的 WER 谷底取决于本题的识别代理。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **伪影缩放与单调性校验**：全网格内正交伪影功率精确满足 $P_a(\alpha) = \alpha^2 P_a(1)$，最大解析误差仅 **`1.42e-14`**；随着回混比例 $1 - \alpha$ 增大，目标信伪比严格单调上升——从纯增强（$\alpha = 1.0$）的 **`12.2479 dB`** 升至 $\alpha = 0.6$ 的 **`17.0890 dB`** 与 $\alpha = 0.5$ 的 `18.771 dB`。

</details>

<details>
<summary>✅ 最终答案</summary>

2. **U 型代理 WER 曲线与最优甜点**：
   - 纯原始带噪（$\alpha = 0.0$）：`WER = 17.810%`（无伪影但噪声高）；
   - 纯激进 SE（$\alpha = 1.0$）：`WER = 20.809%`（伪影冲击令词错率反恶化 `+3.0 pp`）；
   - **粗网格最优解 $\alpha^\star = 0.5$**（回混 $50\%$ 原声）：`WER` 降至谷底 **`13.094%`**，`AB-SDR` 升至峰值 **`5.0684 dB`**；对照图 69(b) 连续细扫，最优点在 $\alpha^\star = 0.47$ 处达 `13.07%`。
3. **实践意义**：观测回混零重训、零额外延迟，是未联训 ASR 前端最稳妥的止损防线。

</details>

<a id="e15-05"></a>

#### E15-05：生成式增强低信噪比音素幻觉悬崖对比

**题目**：在 $\mathbb{R}^4$ 单位超球面 8 个音素原型与结构化二元语言模型先验（主转移 `0.56`、自环 `0.26`）上生成 `60` 句×`16` 帧（含 $35\%$ 偏离高频先验的专有名词/数字跳转，`seed=1405`）。

横跨 $\mathrm{SNR} \in \{-10, -5, 0, +5, +10\}\,\mathrm{dB}$，运行 `chapter15_experiments.py` 对比：（1）判别式 MMSE 收缩；（2）硬离散量化输入 SELM（强 LM 权重 `1.35`）；（3）连续高斯似然输入混合 LM（克制权重 `0.45`）的离流形 MSE、干净重建 MSE、音素错误率（PER）与先验驱动幻觉率。

<details>
<summary>💡 提示</summary>

1. 判别式 MMSE 收缩把向量往原点拉，必离开单位超球面（离流形 MSE $> 0$，对应听感发闷）；而两条生成式路线均输出单位球面上的干净原型，故**离流形 MSE 恒精确为 `0.0`**。
2. 关键对照点落在 **`-5 dB`** 与 **`+5 dB`**：看硬离散量化丢失连续高斯置信度后，强 LM 先验如何制造近半数幻觉，以及保留连续特征后幻觉率缩减了几倍。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **流形距离 vs. 干净重建误差（以 `-5 dB` 为例）**：
   - 判别式 MMSE：离流形 MSE 为 **`0.1271`**（发闷模糊），干净目标重建 MSE 仅 `0.1851`；
   - 两条生成式路线：离流形 MSE 恒为精确 **`0.0000`**（听感清脆饱满），但因硬跳变至错误原型，干净重建 MSE 分别为 **`0.3917`**（SELM）与 **`0.2495`**（连续混合）。

</details>

<details>
<summary>✅ 最终答案</summary>

2. **低信噪比音素幻觉悬崖**：
   - 硬离散输入 SELM：`-10 dB` 幻觉率高达 **`58.78%`**，`-5 dB` 仍达 **`48.22%`**（PER `71.15%`）；
   - 连续特征混合输入（LLaSE-G1 / UniPASE）：`-10 dB` 幻觉率腰斩至 **`28.56%`**，`-5 dB` 锐减逾三倍至 **`15.11%`**（PER 同步降至 `50.42%`）。
3. **中高信噪比（`+5 dB`）收官优势**：连续混合输入 PER 由 SELM 的 `26.77%` 剧降至 **`2.60%`**（幻觉率清零 `0.00%`），甚至优于判别式基线（`2.92%`）。结论：生产级生成式增强必须保留连续 SSL 声学证据并约束先验权重。

</details>

<a id="e15-06"></a>

#### E15-06：Miipher-2 百万小时语料清洗预算与 URGENT 指标裂谷

**题目**：（1）用 `64` 卡清洗 $1{,}000{,}000$ 小时语料，假设满载且无额外开销。对比每批 8 段的 Miipher-2（$\mathrm{RTF} = 0.0078$）与假设的自回归离散语音增强模型（$\mathrm{RTF} = 0.15$）的总加速器小时、64 卡墙钟天数与端到端加速比。（2）用一组自设的 6 系统 URGENT 风格算例，侵入式波形指标 SI-SDR 依次为 $[14.8, 13.9, 12.6, 10.2, 8.9, 7.4]\,\mathrm{dB}$，对应的模拟 MOS 为 $[3.55, 3.68, 4.18, 4.35, 4.12, 3.95]$，计算二者的 Spearman 秩相关系数 $\rho_S$ 并解释为何出现负相关。

<details>
<summary>💡 提示</summary>

1. 算力公式极简：总卡时 $H_{\mathrm{GPU}} = H_{\mathrm{audio}} \times \mathrm{RTF}$（语料小时乘实时率），墙钟天数 $= H_{\mathrm{GPU}} / (64 \times 24)$，加速比 $= \mathrm{RTF}_{\mathrm{AR}} / \mathrm{RTF}_{\mathrm{M2}}$。
2. 无并列秩的 Spearman 公式为 $\rho_S = 1 - \frac{6\sum_{i=1}^n d_i^2}{n(n^2 - 1)}$，其中 $n = 6$，$d_i$ 为两个数列按升序排名的秩次差（注意 SI-SDR 严格递减，其升序秩就是 `[6, 5, 4, 3, 2, 1]`！）。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **百万小时语料清洗算力账本**：
   - **Miipher-2（$\mathrm{RTF} = 0.0078$）**：总卡时 $10^6 \times 0.0078 = \mathbf{7{,}800}$ 加速器小时；64 卡墙钟时间 $7800 / (64 \times 24) = \mathbf{5.08}$ 天。
   - **自回归模型（$\mathrm{RTF} = 0.15$）**：总卡时 $10^6 \times 0.15 = \mathbf{150{,}000}$ 加速器小时；64 卡墙钟时间 $150000 / 1536 = \mathbf{97.66}$ 天。
   - **吞吐加速比**：$0.15 / 0.0078 = \mathbf{19.23\times}$。

</details>

<details>
<summary>✅ 最终答案</summary>

2. **URGENT 指标—感知裂谷手算（$n = 6$）**：
   - SI-SDR 升序秩 $r_x = [6, 5, 4, 3, 2, 1]$，模拟 MOS 升序秩 $r_y = [1, 2, 5, 6, 4, 3]$。
   - 秩差 $d = [5, 3, -1, -3, -2, -2]$，平方和 $\sum d_i^2 = 25 + 9 + 1 + 9 + 4 + 4 = 52$；
   - 代入公式得 $\rho_S = 1 - \frac{6 \times 52}{6 \times 35} = 1 - \frac{52}{35} = -\frac{17}{35} = \mathbf{-0.4857}$！
3. **解释**。这组模拟值中，SI-SDR 最高的系统在模拟 MOS 中排名最低。波形重合成可能改变相位，降低与参考波形的逐点一致性。实际听感和内容保真度仍须另测。

</details>

<a id="e15-07"></a>

#### E15-07：AmbiX（ACN/SN3D）一阶全景声有功声强 3D 定位与扩散度

**题目**：按式 `(15-12)`～`(15-15)`（Hann 窗 STFT，`N_FFT=512`、帧移 `256`，`seed=1407`），将三组自由场平面波方向 $(45^\circ, 0^\circ)$、$(-60^\circ, 30^\circ)$ 与 $(135^\circ, -20^\circ)$ 编码为 4 通道 AmbiX FOA 信号 $[W_{\mathrm{FOA}}, Y, Z, X]^\top$，求有功声强矢量反解的 3D 到达角、最大大圆角误差及扩散度 $\psi$。

再在单位球面上用 `24` 个斐波那契螺旋均匀分布的独立非相干声源叠加合成各向同性漫反射场，求其全局扩散度。

<details>
<summary>💡 提示</summary>

1. 先核对 AmbiX 编码式 `(15-12)` 的通道顺序：$[W_{\mathrm{FOA}}, Y, Z, X] = [1, \cos\theta\sin\phi, \sin\theta, \cos\theta\cos\phi] \cdot s$，切莫与旧 FuMa 顺序混淆。
2. 对单平面波，式 `(15-14)` 已证明每个时频点都有 $\mathbf{I}_a = |S|^2\mathbf{u}$ 且 $E = |S|^2$，故 $\|\bar{\mathbf{I}}_a\|_2 / \bar{E} \equiv 1$、$\psi \equiv 0$。
3. 对 24 个球面均匀独立源，声强矢量方向四散相消而声能标量叠加，扩散度应逼近理论极限 `1.0`。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **三组自由场单声源精准还原**：
   - 有功声强矢量反解结果依次为 **`(45.0°, 0.0°)`**、**`(-60.0°, 30.0°)`** 与 **`(135.0°, -20.0°)`**；
   - 三组最大三维大圆角误差精确为 **`0.0000°`**，扩散度 $\psi$ 均为精确 **`0.0000`**。

</details>

<details>
<summary>✅ 最终答案</summary>

2. **24 源斐波那契球面各向同性漫反射场**：
   - 来自四面八方的声强矢量彼此抵消，而四通道声能持续累加，实测全局扩散度高达 **`0.9783`**（精确 `0.978337`），紧贴理想漫反射极限 `1.0`。
3. **大模型应用**：向空间音频 LLM 显式注入有功声强矢量与扩散度 $\psi$，可同时赋予模型 3D 声源定向与房间混响（DRR）感知能力。

</details>

<a id="e15-08"></a>

#### E15-08：单声道混缩空间坍缩与独立通道编码伪扩散度公式

**题目**：对位于 $(45^\circ, 20^\circ)$ 的 $16\,\mathrm{kHz}$、$0.32\,\mathrm{s}$ 高斯声源（`seed=1408`）编码为 AmbiX FOA，逐项验证：

- （1）完整 4 通道恢复误差；（2）仅保留 $W_{\mathrm{FOA}}$ 时与方向 $(160^\circ, -35^\circ)$ 的波形 $L_2$ 差及式 `(15-16)` 的方向 Fisher 信息；
- （3）4 通道等权标量平均在 $(30^\circ, 15^\circ)$ 与 $(60^\circ, 15^\circ)$ 两方向上的波形 $L_2$ 差；
- （4）对 4 通道 STFT 独立注入 $\sigma_\phi \in \{0^\circ, 20^\circ, 45^\circ, 90^\circ\}$ 均匀随机相位抖动时的实测伪扩散度，并与式 `(15-18)` 核对。

<details>
<summary>💡 提示</summary>

1. 第（3）问无需跑代码也能手算验证：$(30^\circ, 15^\circ)$ 与 $(60^\circ, 15^\circ)$ 仰角相同，且 $\cos 30^\circ + \sin 30^\circ = \sin 60^\circ + \cos 60^\circ$，故 4 通道均值系数 $\frac{1}{4}(1 + u_x + u_y + u_z)$ 严格相等！
2. 第（4）问代入 $\sigma_\phi = 90^\circ = \pi/2$：$\frac{\sin(\pi/2)}{\pi/2} = \frac{2}{\pi}$，平方为 $\frac{4}{\pi^2} \approx 0.4053$，理论伪扩散度 $1 - 4/\pi^2 = \mathbf{0.5947}$。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **完整 4 通道基线**：定位误差 **`0.0000°`**，扩散度 `0.0000`。

</details>

<details>
<summary>✅ 最终答案</summary>

2. **单通道 $W_{\mathrm{FOA}}$ 混缩**：由于 $W_{\mathrm{FOA}}[n] = s[n]$ 与角度完全无关，$(45^\circ, 20^\circ)$ 与相距逾 $115^\circ$ 的 $(160^\circ, -35^\circ)$ 波形 $L_2$ 差精确为 **`0.0`**，方向 Fisher 信息矩阵 $\mathcal{I}_{\mathrm{Fisher}}(\phi, \theta) \equiv \mathbf{0}$。
3. **4 通道等权标量平均**：$(30^\circ, 15^\circ)$ 与 $(60^\circ, 15^\circ)$ 共享完全相同的 $u_x + u_y + u_z$，平均波形 $L_2$ 差依然精确为 **`0.0`**（形成球面不可区分等值锥）。
4. **独立通道编码相位坍塌**：
   - `45°` 抖动：实测伪扩散度 **`0.1864`**（理论 $1 - (\frac{\sqrt{2}/2}{\pi/4})^2 = 0.1894$）；
   - `90°` 抖动：实测伪扩散度 **`0.5954`**，与理论闭合值 $1 - 4/\pi^2 = \mathbf{0.5947}$ 吻合至小数点后三位——干声被凭空扭曲成强混响大厅。空间音频链路必须联合保相编码，杜绝独立单通道压缩或盲目混缩。

</details>

<a id="e15-09"></a>

#### E15-09：双耳混淆锥（ITD / ILD）对比 4 通道 FOA 单帧无歧义定位

**题目**：按式 `(15-11)` 的 Woodworth 球头衍射公式，取头半径 $a_{\mathrm{head}} = 0.0875\,\mathrm{m}$、声速 $c = 343\,\mathrm{m/s}$，手算方位角 $+45^\circ$、$+135^\circ$ 与 $-45^\circ$ 处的双耳时间差 ITD 及其前后混淆差。

再利用 4 虚拟扬声器（$\pm 45^\circ, \pm 135^\circ$）将 `seed=1409` 的 4096 点 $16\,\mathrm{kHz}$ 宽带白噪声 FOA 解码为双耳立体声，对比 $+45^\circ$、$-45^\circ$ 与单声道混缩下的 ILD，以及 4 通道 FOA 区分 $+45^\circ$ 和 $+135^\circ$ 的结果。

同号配套实验另取 $+30^\circ$、$+150^\circ$ 与 $-60^\circ$ 计算 ITD，取 $\pm30^\circ$ 计算 ILD。两组都可检查前后混淆，复算下列数值时须用本题给出的角度。

<details>
<summary>💡 提示</summary>

1. 先手算横向角 $\alpha_{\mathrm{lat}} = \arcsin(\sin\phi)$：对 $\phi = +45^\circ$ 与 $\phi = +135^\circ$，$\sin\phi$ 均等于 $\frac{\sqrt{2}}{2} \approx 0.7071$，因此 $\alpha_{\mathrm{lat}} = \frac{\pi}{4} \approx 0.7854\,\mathrm{rad}$！
2. 代入系数 $\frac{a_{\mathrm{head}}}{c} = \frac{0.0875}{343} \approx 0.2551\,\mathrm{ms}$，乘以 $(\frac{\pi}{4} + \frac{\sqrt{2}}{2}) \approx 1.4925$ 立刻心算出 ITD。
3. 注意与 `§15.3.2` 语音试听表对比：本题测试的是全频平坦宽带白噪声，高频占比高于元音语音，思考这会如何影响整体 ILD 数值。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **Woodworth ITD 手算与前后混淆锥**：
   - $+45^\circ$ 与 $+135^\circ$ 共享 $\alpha_{\mathrm{lat}} = \pi/4$，给出完全相等的：

     $$\tau_{\mathrm{ITD}} = \frac{0.0875}{343}\left(\frac{\pi}{4} + \frac{\sqrt{2}}{2}\right) = 0.2551 \times 1.4925 = \mathbf{+0.3807\,\mathrm{ms}},$$

</details>

<details>
<summary>✅ 最终答案</summary>

前后时差严格为 **`0.0 ms`**，形成典型前后混淆锥；$-45^\circ$ 对称翻转至 **`-0.3807 ms`**。
2. **双耳声级差 ILD 与单声道坍缩**：
   - FOA 双耳解码在 $+45^\circ$ 与 $-45^\circ$ 形成精确镜像头影声级差 **`+4.688 dB`** 与 **`-4.688 dB`**；单声道混缩后立刻归零至 **`0.000 dB`**。

   - *跨节一致注记*：为何此处为 `+4.688 dB` 而 `§15.3.2` 试听表 `ch15_05` 为 `+3.169 dB`？因为本题输入是全频平坦宽带白噪声，受头影衰减最深的高频能量占比更高；而 `ch15_05` 是能量偏重中低频共振峰的语音短语，故宽带总 ILD 略小，两者完全出自同一物理头影滤波器！
3. **4 通道 FOA 定位**。在本题的单声源非静音帧上，对 $\operatorname{Re}(W_{\mathrm{FOA}}^*X)$ 跨频点求和。$+45^\circ$ 时和为正，$+135^\circ$ 时和为负。结合水平声强的两个分量，用式 `(15-15)` 得 **`45.0°`** 与 **`135.0°`**。

</details>

<a id="e15-10"></a>

#### E15-10：SING 单麦物理微结构定位与窄带/电话带宽失效边界

**题目**。运行 `chapter15_experiments.py` 的 `E15-10`，按式 `(15-19)` 的三凹口单麦模型，对照宽带、电话频谱代理及 1 kHz 纯音。种子 1410，每种条件各 8 个扇区，每区 25 次。只有宽带按 15 dB 设置噪声。参照 §15.3 的模拟条件，分别计算命中数、准确率和平均绝对角误差。

<details>
<summary>💡 提示</summary>

1. 盯住 3 条微结构凹口的工作频带（`2.0–6.8 kHz`）：
   - `16 kHz` 宽带（Nyquist `8 kHz`）完整覆盖全部 3 条凹口；
   - 电话代理将 3.4 kHz 以上源幅度降至 0.02，高频两条凹口的可辨性下降；
   - `1 kHz` 纯音在 `2.0 kHz` 以上几乎零能量，8 扇区随机瞎猜的基线准确率正是 $1/8 = 12.5\%$（平均角误差 $90^\circ$）。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **三档激励实测对照（`seed=1410`，每组 $8 \times 25 = 200$ 次试验）**：
   - **`16 kHz` 宽带语音**：准确率 **`98.0%`**，平均角误差 MAE 仅 **`1.57°`**——宽带频谱完整照亮全部 3 条非对称凹口，单麦即可打破前后与左右歧义；
   - **电话频谱代理（`<= 3.4 kHz`）**：准确率骤跌至 **`58.5%`**，MAE 恶化至 **`39.60°`**——高频衰减削弱了 3 条凹口中的 2 条；
   - **`1 kHz` 窄带纯音**：准确率坍塌至 **`12.0%`**（随机基线 `12.5%`），MAE 达 **`86.40°`**——声源未照亮任何微腔凹口，单麦彻底失明。

</details>

<details>
<summary>✅ 最终答案</summary>

2. **选型边界**：SING 方案须保障全宽带采集（避开蓝牙 HFP 与平滑高频的极低码率编码）；面对纯音/窄带工业监测源，须回退多麦相位阵列。

</details>

<a id="e15-11"></a>

#### E15-11：★ $\mathrm{SO}(3)$ Wigner-D 球谐旋转等变与能量不变性检验

**题目**：对位于 $(35^\circ, 15^\circ)$ 的 2048 点 AmbiX FOA 声源（`seed=1411`），按式 `(15-20)`～`(15-24)` 构造两组内禀 Z-Y-X 三维欧拉旋转 $\mathbf{R}_1(40^\circ, -20^\circ, 15^\circ)$ 与 $\mathbf{R}_2(-55^\circ, 25^\circ, -10^\circ)$ 及对应 $4 \times 4$ 矩阵 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$。

检验 $\mathbf{D}_1$ 的正交误差、行列式、群同态误差 $\|\mathbf{D}(\mathbf{R}_2\mathbf{R}_1) - \mathbf{D}_2\mathbf{D}_1\|_\infty$、有功声强矢量相对等变误差，以及声能与扩散度的不变误差，并给出 $\mathbf{R}_1$ 作用后的三维到达角。

<details>
<summary>💡 提示</summary>

1. 构造 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$ 时切忌直接把 $\mathbf{R}$ 填进右下角！因为 AmbiX ACN 顺序是 $[W_{\mathrm{FOA}}, Y, Z, X]$ 而非 $[W_{\mathrm{FOA}}, X, Y, Z]$，必须用置换阵 $\mathbf{P}_{\mathrm{ACN}}$ 做相似变换 $\mathbf{P}_{\mathrm{ACN}}\mathbf{R}\mathbf{P}_{\mathrm{ACN}}^\top$（式 `15-21`）。
2. 由于正交矩阵保范数、保内积，所有代数误差与物理不变误差理论上均为精确 `0`，双精度浮点下应落在 `10^-16` 量级。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **群代数性质（双精度机器零）**：
   - 正交误差 $\|\mathbf{D}_1^\top\mathbf{D}_1 - \mathbf{I}_4\|_\infty = \mathbf{2.22 \times 10^{-16}}$，行列式 $\det(\mathbf{D}_1) = \mathbf{+1.0}$；
   - 群同态误差 $\|\mathbf{D}(\mathbf{R}_2\mathbf{R}_1) - \mathbf{D}(\mathbf{R}_2)\mathbf{D}(\mathbf{R}_1)\|_\infty = \mathbf{1.11 \times 10^{-16}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

2. **声场物理等变与不变性**：
   - 有功声强矢量严格满足 $\mathbf{I}_a(\mathbf{D}_1\mathbf{B}) = \mathbf{R}_1\mathbf{I}_a(\mathbf{B})$，相对等变误差仅 **`8.66 × 10^-17`**；
   - 总声能密度与扩散度相对误差均为精确 **`0.0`**；
   - 声源到达角由 $(35.0^\circ, 15.0^\circ)$ 精准变换至 **`(77.5524°, 39.8134°)`**。
3. **工程价值**：头显与机器人端可直接凭 IMU 四元数左乘此 $4\times 4$ 阵做零畸变头动补偿，也可在训练期免重录做全向等变增强。

</details>

<a id="e15-12"></a>

#### E15-12：★ 开放式助听器 5 ms 声学梳状滤波墙定量扫描

**题目**：在开放式助听器直达漏声增益 $g_d = 1.0$、处理通路增益 $g_p = 0.85$ 的前馈叠加模型式 `(15-25)`～`(15-27)` 下，针对通路总延迟 $\tau_p \in \{1, 2, 5, 12, 80\}\,\mathrm{ms}$ 五档设置，逐档手算首个频谱凹口 $f_{\mathrm{notch},0}$、相邻凹口间距 $\Delta f$、闭区间语音频带 $[300, 4000]\,\mathrm{Hz}$ 内的凹口总数及峰谷深度 $D_{\mathrm{p2v}}$，并判断各档是否突破 `5 ms` 物理延迟墙。

<details>
<summary>💡 提示</summary>

1. 峰谷深度只取决于增益比：$D_{\mathrm{p2v}} = 20\log_{10}\frac{g_d + g_p}{|g_d - g_p|} = 20\log_{10}\frac{1.85}{0.15}$，与延迟无关！
2. 对每一档延迟（转为秒 $\tau_p$），首凹口 $f_0 = \frac{1}{2\tau_p}$，间距 $\Delta f = \frac{1}{\tau_p}$；落入闭区间 $[300, 4000]\,\mathrm{Hz}$ 的整数序数 $m$ 满足 $m_{\min} = \lceil 300\tau_p - 0.5 \rceil$、$m_{\max} = \lfloor 4000\tau_p - 0.5 \rfloor$，总数为 $m_{\max} - \max(0, m_{\min}) + 1$。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **恒定峰谷染色深度**：五档延迟下峰谷深均为 $20\log_{10}(1.85 / 0.15) = \mathbf{21.82\,\mathrm{dB}}$。

</details>

<details>
<summary>✅ 最终答案</summary>

2. **墙内安全区（$\tau_p \le 5\,\mathrm{ms}$）**：
   - **`1 ms`**：$f_0 = 500\,\mathrm{Hz}$，$\Delta f = 1000\,\mathrm{Hz}$，凹口落在 `500, 1500, 2500, 3500 Hz`，共 **`4`** 道（清澈）；
   - **`2 ms`**：$f_0 = 250\,\mathrm{Hz}$，$\Delta f = 500\,\mathrm{Hz}$，凹口落在 `750, 1250, …, 3750 Hz`，共 **`7`** 道（安全）；
   - **`5 ms`（临界墙）**：$f_0 = 100\,\mathrm{Hz}$，$\Delta f = 200\,\mathrm{Hz}$，凹口落在 `300, 500, …, 3900 Hz`，闭区间共 **`19`** 道（`300 Hz` 恰在端点，严格内部 `(300, 4000) Hz` 为 `18` 道）。
3. **破墙失真区（$\tau_p > 5\,\mathrm{ms}$）**：
   - **`12 ms`**：$f_0 = 41.67\,\mathrm{Hz}$，$\Delta f = 83.33\,\mathrm{Hz}$，共 **`44`** 道密集深沟（强烈金属罐染色，见试听 `ch15_08`）；
   - **`80 ms`（Mimi 单帧）**：$f_0 = 6.25\,\mathrm{Hz}$，$\Delta f = 12.50\,\mathrm{Hz}$，共 **`296`** 道深沟，同时跨越 `20 ms` Haas 回声阈。开放式耳道直通必须采用 `1–2 ms` 非对称因果网络，大模型仅走慢速旁路。

</details>

<a id="e15-13"></a>

#### E15-13：★ Semantic Hearing 共享双耳实数掩码对比独立分耳掩码

**题目**：在 $16\,\mathrm{kHz}$、时长 $0.40\,\mathrm{s}$（24 帧 STFT，`seed=1413`）的双耳鸡尾酒会中，目标位于 $+45^\circ$（参考 ILD `+3.279 dB`）、干扰位于 $-40^\circ$，混合输入 SINR 为 `-3.582 dB`。

令目标与干扰在左右耳的功率谱为 $P_{t,L}, P_{t,R}, P_{i,L}, P_{i,R}$，按式 `(15-28)`～`(15-29)` 对比共享掩码 $M_{\mathrm{shared}} = \frac{P_{t,L}+P_{t,R}}{P_{t,L}+P_{t,R}+P_{i,L}+P_{i,R}}$ 与独立维纳掩码 $M_L, M_R$ 的输出 SINR、全局 ILD 误差与时频点加权 ILD 畸变。

<details>
<summary>💡 提示</summary>

1. 由式 `(15-29)`，在掩码为正且目标双耳频谱均非零的时频点上，共享掩码同时乘在分子与分母上会精确约去，因此时频点加权 ILD 畸变理论上必须等于精确 **`0.0 dB`**（浮点下仅 `10^-8` 量级）。
2. 独立掩码在右耳干扰更强的频点会给出 $M_R \ll M_L$，必然叠加人为声级差偏移 $20\log_{10}(M_L/M_R)$，以微小局部 SNR 换取惨重声像撕裂。

</details>

<details>
<summary>🔑 关键一步</summary>

1. **左右耳独立维纳掩码**：输出 SINR 升至 **`+6.082 dB`**（较共享掩码高 `1.341 dB`），但因左右耳增益不等，引发严重空间畸变——全局 ILD 偏离 **`2.095 dB`**，时频点加权 ILD 误差飙升至 **`5.238 dB`**，目标声像明显漂移撕裂。

</details>

<details>
<summary>✅ 最终答案</summary>

2. **Semantic Hearing 共享实数掩码**：输出 SINR 稳健升至 **`+4.741 dB`**（相对 `-3.582 dB` 输入净增 **`+8.323 dB`**），同时时频点加权 ILD 误差压至机器零 **`7.46 × 10^-8 dB`**（全局跨频带加权微差仅 **`0.365 dB`**）。
3. **可穿戴设计法则**：双耳语义听觉增强须优先守护双耳传递函数（ITF）不变性，不可用空间坍塌换取微弱单耳 SNR。

</details>

<a id="e15-14"></a>

#### E15-14：五大真实声学场景的前端—全模态硬约束架构选型

**题目**：依据 §15.5.1 的硬约束与 `select_frontend_omni_stack` 的 6 级路由优先级——① 开放式耳道或 $\le 5\,\mathrm{ms}$ 走 `1.3 ms` 助听栈；② 离线清洗走 `0.0 ms` Miipher-2；③ $\ge 4$ 麦且定位走 `20 ms` 空间栈；④ 单麦定位走 `30 ms` SING；⑤ $\ge 2$ 麦走 `24.0 ms` 线性阵列栈（`LINEAR_ARRAY_PLUS_OA_OMNI`）；⑥ 单麦实时非空间默认回退 `32 ms` 连续 SE+OA——为五大真实场景给出唯一可行栈 ID 与算法延迟：

- （1）开放式助听器（预算 `2.0 ms`、2 麦、需定位）；（2）远场会议室（`40 ms`、4 麦、需定位）；（3）单麦可穿戴眼镜（`50 ms`、1 麦、需定位）；（4）免提手机全双工智能体（`40 ms`、1 麦、非空间）；（5）百万小时离线语料清洗。

<details>
<summary>💡 提示</summary>

1. 逐条对照每场景的三项硬输入（延迟预算、麦克风数、是否开放式耳道/需空间定位/离线规模），不仅要选对栈 ID，还要核验“算法延迟 $\le$ 场景预算”（其中助听器需满足 `预算 >= 1.5 ms`）。

</details>

<details>
<summary>🔑 关键一步</summary>

五大场景全部通过可行性校验，唯一可行架构栈如下：

1. **开放式助听器**（`2.0 ms`, 2 麦, 开放式）：路由至 **`ULTRA_LOW_LATENCY_HEARABLE`**（算法延迟 **`1.3 ms`** $\le 2.0\,\mathrm{ms}$，可行），采用非对称 STFT 因果网络 + 共享双耳掩码，避开 `5 ms` 梳状滤波墙。

</details>

<details>
<summary>✅ 最终答案</summary>

2. **远场会议室**（`40 ms`, 4 麦, 需定位）：路由至 **`FOA_OR_ARRAY_SPATIAL_OMNI`**（**`20.0 ms`** $\le 40\,\mathrm{ms}$，可行），在相干 PCM 域串联 AEC → WPE → MVDR/FOA 声强编码接入空间全模态模型。
3. **单麦可穿戴眼镜**（`50 ms`, 1 麦, 需定位）：路由至 **`SING_MONAURAL_MICROSTRUCTURE`**（**`30.0 ms`** $\le 50\,\mathrm{ms}$，可行），依托 `16 kHz` 宽带非对称壳体凹口解码空间方向。
4. **免提手机全双工智能体**（`40 ms`, 1 麦, 非空间）：路由至 **`SINGLE_MIC_CONTINUOUS_GEN_SE_OA`**（**`32.0 ms`** $\le 40\,\mathrm{ms}$，可行），线性 AEC 衔接连续输入增强与观测回混保护后端识别。
5. **百万小时离线清洗**。选择 `MIIPHER2_CORPUS_CLEANER`。此处 `0.0 ms` 表示没有在线时延约束。按 TPU v4i 每批 8 段的 `RTF = 0.0078` 估算离线预算。

</details>

---

## 延伸阅读与核心文献

1. Luo, Y., & Mesgarani, N. (2019). *Conv-TasNet: Surpassing Ideal Time-Frequency Magnitude Masking for Speech Separation*. IEEE/ACM TASLP, `arXiv:1809.07454`.
2. Subakan, C., Ravanelli, M., Cornell, S., Bronzi, M., & Zhong, J. (2021). *Attention is All You Need in Speech Separation* (SepFormer). IEEE ICASSP 2021, `arXiv:2010.13154`.
3. Iwamoto, K., Ochiai, T., Delcroix, M., Ikeshita, R., Sato, H., Araki, S., & Katagiri, S. (2022). *How Bad Are Artifacts?: Analyzing the Impact of Speech Enhancement Errors on ASR*. Interspeech 2022, `arXiv:2201.06685`.
4. Leng, Y., Chen, Z., Guo, J., Liu, H., Chen, J., et al. (2022). *BinauralGrad: A Two-Stage Conditional Diffusion Probabilistic Model for Binaural Audio Synthesis*. NeurIPS 2022, `arXiv:2205.14807`.
5. Lu, Y.-J., Chang, X., Li, C., Zhang, W., Cornell, S., Ni, Z., Wang, Z.-Q., & Watanabe, S. (2022). *ESPnet-SE++: Speech Enhancement for Robust Speech Recognition, Translation, and Understanding*. `arXiv:2207.09514`.
6. Richter, J., Welker, S., Lemercier, J.-M., Lay, B., & Gerkmann, T. (2023). *Speech Enhancement and Dereverberation with Diffusion-based Generative Models* (SGMSE+, MIT). IEEE/ACM TASLP, `arXiv:2208.05830`; Lemercier, J.-M., Richter, J., Welker, S., & Gerkmann, T. (2023), *StoRM: A Diffusion-based Stochastic Regeneration Model for Speech Enhancement and Dereverberation*, `arXiv:2212.11851`.
7. Liu, H., et al. *VoiceFixer: Toward General Speech Restoration with Neural Vocoder*. `arXiv:2109.13731`. Liu, H., Liu, X., et al. *VoiceFixer: A Unified Framework for High-Fidelity Speech Restoration*. `arXiv:2204.05841`.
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
