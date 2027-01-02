# 第 61 章 · 选修专论 8C（一）：自包含空间麦克风阵列、生成式增强、神经 HRTF/FOA 大模型与超低延迟助听器

🌐 **简体中文** ｜ [English](../chapters_en/61_elective-spatial-arrays-gense-hrtf-foa.md)

> **卷八选修扩展定位**：本章属于**《卷八 · 选修专论：声学生成、音乐分离、空间具身与科学声学》选修专章（不影响前七卷顺读，按方向选修）**，预计精读 **50～65 分钟**（资料截止：`2026-12-25`）。
>
> - **与姊妹书的物理分工**：深层阵列几何、波束闭式推导、WPE 去混响与助听器多通道维纳滤波（MWF-ITF）均完整归口姊妹书《麦克风阵列信号处理》（第 4～9、14、15、18 章），本章不重复底层阵列数学，专注多麦前端与跨时钟外设对接大模型的**物理接口契约**。模型谱系、费率与四层许可见[生态与合规总库](../site/ecosystem.html#tab-repos)与 [HB-06 §2.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3)。
> - **代码核、微玩具与交互联动**：配套独立纯 NumPy 核 [`g40_gcc_phat_mvdr_foa.py`](../codes/kernels/g40_gcc_phat_mvdr_foa.py)（`G40`）、历史核 [`chapter15_experiments.py`](../codes/chapters/ch15/chapter15_experiments.py) 与 [`chapter18_experiments.py`](../codes/chapters/ch18/chapter18_experiments.py)、微玩具 [`toy11_spatial_comb_se.py`](../codes/toys/toy11_spatial_comb_se.py)（`omni_lab.py toy 11`）与 `toy 12`，以及 [Lab 6B](../assets/readme/lab/lab06_quantization_vram_spatial.html)、[Sim-16](../assets/readme/lab/sim16_av_lipsync_estop.html) 与 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html)。

当全模态语音大模型接入真实声学空间与实体外设，工程师常撞上三类反直觉故障：给 ASR 串接单麦降噪器，客观分大涨而词错率反升；将多麦或全景声混缩或独立编码后，再大参数也分辨不出方位；在数字人、看屏 GUI 或机械臂场景中，慢速渲染与动作块阻塞会引发口型失步、误触付款乃至急停撞击。三者共享同一条底律：**微秒级跨麦相位、毫秒级耳道直通与本地安全急停须留在物理快回路，语义理解与规划位于其后或旁路**。

![图 37-1（37-SVG-1）：空间阵列前端 G40 接口契约、开放式助听器 5 ms 延迟墙与 Case-09 数字人及机械臂急停全景](../figures/svg/svg_v3_v6_04_spatial_mvdr_foa_embodied_estop.svg)

*图 37-1（37-SVG-1）汇总全章三大红线：左栏标定 `G40` 三项物理锚点（`GCC-PHAT` $k_{\mathrm{lag}} = +2$、2 麦半波长 `MVDR` $\mathbf{w}=[0.5,0.5]^\top$、FOA `SO(3)` 旋转能量守恒与声强等变）；中栏刻画开放式助听器 `≤ 5 ms` 梳状延迟墙；右栏对照 `Case-09` 数字人 `[-125, +45] ms` 窗口与机械臂本地急停（`65 ms / 4.73 cm` 或 `35 ms / 28.5 cm`）相对云端阻塞的净空生死线。*

> **最小操作指标盒与跨界术语**
>
> - **口型提前量** $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$（等价记作 $\Delta_{\mathrm{sync}}$）：正值表示声超前、负值表示声滞后；**ITU-R BT.1359 安全窗为 `[-125, +45] ms`**，**EBU R37 严格窗为 `[-60, +40] ms`**，滞后量 $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}$。
> - **SyncNet `LSE-D` ($\downarrow$) / `LSE-C` ($\uparrow$)**：跨帧搜索音画最小距离与相对中位数的裕度；高 `LSE-C` 不代表无恒定滞后，须同报 $d(0)$ 与 $\hat{\Delta}_{\mathrm{sync}}$。
> - **术语与消歧**：**Blendshape** 为 52 组面部肌肉权重；**3DGS** 以三维椭球光点做 `60～90 FPS` 光栅化；**DOM / WAI-ARIA** 为网页无障碍树（区别于多模态交错架构 ARIA）；**VLA** 以 `5～10 Hz` 吐出未来 `0.5～2.0 s` 轨迹块即 **Action Chunking**。

### 统一空间坐标与核心符号速查

全章与 `Lab 6B` 统一采用右手坐标系：正前 $+x$ 轴方位角 $\phi = 0^\circ$（左正右负，$+90^\circ$ 正左），水平仰角 $\theta_{\mathrm{el}} = 0^\circ$（上正下负），来波单位向量 $\mathbf{u}(\phi, \theta_{\mathrm{el}}) = [\cos\theta_{\mathrm{el}}\cos\phi,\, \cos\theta_{\mathrm{el}}\sin\phi,\, \sin\theta_{\mathrm{el}}]^\top$。

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $k_{\mathrm{lag}},\ \mathbf{w}_{\mathrm{MVDR}},\ \sigma_\phi$ | GCC-PHAT 离散滞后索引（避开流时间 $\tau$）、MVDR 权重与独立编码相位抖动半宽 | §61.1.1 |
| $\mathbf{e}_{\mathrm{art}},\ \alpha,\ \mathrm{AB\text{-}SDR}$ | 正交处理伪影、增强权重（原声回混 $\omega = 1 - \alpha$）与伪影加权失真比 | §61.2.1 |
| $\tau_{\mathrm{ITD}},\ W_{\mathrm{FOA}},\ \mathbf{I}_a,\ \psi$ | 双耳时间差、AmbiX 全向声压、有功声强矢量与声场扩散度 | §61.2.3 |
| $\tau_p,\ \Delta f_{\mathrm{comb}},\ M_{\mathrm{shared}}$ | 助听器群延迟、梳状凹口间距（$1/\tau_p$）与双耳共享实数掩码 | §61.2.4 |
| $\delta_{\mathrm{drift},k}(T),\ \tau_{\mathrm{hold}}^*,\ \mathrm{TTFA}_{\mathrm{AV}}$ | 异构时钟累计漂移、共享 PTS 持音缓冲与音画首包时延 | §61.3.1 |
| $\Delta_{\mathrm{AV}},\ \mathrm{LSE\text{-}D/C},\ w(u_k)$ | BT.1359 音画提前量、SyncNet 距离/裕度与打断 $C^1$ 升余弦权重 | §61.3.2 |
| $f_{\mathrm{eff}},\ R_{\mathrm{save}},\ t_{\mathrm{react}},\ d_{\mathrm{stop}},\ v_{\max}$ | 看屏有效帧率、token 节约比、急停反应时间、制动距离与最高安全臂速 | §61.4.1 |

---

<a name="sec-61-1"></a>

## 61.1 物理阵列接口契约、“先阵列、后编码”律与 `G40` 核心推导

线性物理前端与神经大模型分工明确：**物理前端在同源相干 PCM 域解决跨麦相位与因果可分离问题，神经模型在下游提供语义与声学流形先验**。跨麦微秒级相位一旦在入口被破坏，后端参数再大也无法复原空间零陷。

![图 37-2（18-ARCH-1）：四麦阵列物理前级、Spatial AuT 保相双流注入与助听器低延迟旁路架构](../figures/svg/svg_arch_ch18_spatial_array_aut_hearing_aid.svg)

*图 37-2（18-ARCH-1）给出多通道阵列分流契约：左侧在 `10～30 ms` 相干 PCM 域内顺次完成 AEC、WPE、MVDR 与 OA 回混；右侧上方借 Spatial AuT 双流注入冻结大模型，下方守住 `<= 2 ms` 非对称 STFT 耳道直通。*

对接全模态大模型与全双工 Voice Agent 时，姊妹书中的九类前端算法收束为三道因果关卡：

| 物理阶段与姊妹书归口 | 核心任务与代表算法 | 对全模态大模型与 Voice Agent 的接口价值 |
|---|---|---|
| **阶段 1 · 消已知回声与混响**<br>姊妹书第 6 章 AEC · 第 7 章 WPE | 声学回声消除（扬声器参考）与线性去混响（WPE） | 剔除外放回声防自打断，清除晚期混响保清辅音瞬态 |
| **阶段 2 · 几何定向与空间分离**<br>姊妹书第 4–5 章 DOA/波束 · 第 8–9 章分离 | 声源定位（GCC/SRP-PHAT）、线性无失真波束（DSB/MVDR） | 靠跨麦相位压制旁向干扰而不造频谱孔洞，输出 3D 方位线索 |
| **阶段 3 · 硬件同步与边缘接入**<br>姊妹书第 10–11、14–15 章 | 采样率频偏（SRO）补偿、一阶全景声（FOA）与微阵列 | 将前端耗时控在 `10～30 ms` 内，为对话轮次留足预算 |

<a name="sec-61-1-1"></a>

### 61.1.1 “先阵列、后编码”相位破坏律与零陷泄漏表

边缘部署常误把阵列每支麦分别经 Mimi 或 EnCodec 压成 token，传至云端解码后再波束形成。平面波导向矢量与多麦 MVDR 复梯度推导已归口姊妹书第 4～5 章，此处直接剖析独立通道编解码对空域零陷的破坏机理。

以 4 麦均匀线阵口算建立直觉（`E18-01`：间距 $d = 4\ \mathrm{cm}$、`2 kHz`、声速 $c = 343\ \mathrm{m/s}$）：波长 $\lambda = c/f \approx \mathbf{17.15\ \mathrm{cm}}$。正前 $0^\circ$ 目标声波同时抵达 4 麦，同相叠加将幅度放大至单麦 `4×`（对白噪获 `+6.0 dB` 增益）。来自 $+45^\circ$ 的干扰相邻程差 $\Delta L = d\sin 45^\circ \approx \mathbf{2.8\ \mathrm{cm}}$、相位差约 **`59.3°`**；相干 PCM 域内线性 MVDR 复权重令四路干扰复矢量闭合归零，切出 **`-57.3 dB`** 深零陷，将 SINR 由 `-0.04 dB` 推至 **`25.1 dB`**。

若 4 路先经独立神经编解码，每通道引入均匀随机相位抖动 $\Delta\phi_m \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$，等效干扰导向矢量变为 $\tilde{\mathbf{a}}_i = \mathbf{a}_i \odot e^{\mathrm{j}\Delta\boldsymbol{\phi}}$。令 $\operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi) = \sin(\sigma_\phi)/\sigma_\phi$，求期望功率可得**独立编解码相位破坏律**（`E18-02`）：

$$\mathbb{E}\!\left[\bigl|\mathbf{w}_{\mathrm{MVDR}}^H \tilde{\mathbf{a}}_i\bigr|^2\right] = \left|\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_i\right|^2 \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi) + \bigl(1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)\bigr)\,\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2 \tag{61-1}$$

其中 $\mathbf{a}_i$ 为原始干扰导向矢量，$\tilde{\mathbf{a}}_i$ 为失相后导向矢量，$\sigma_\phi \in [0, \pi]$ 为相位抖动半宽（弧度），$\operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi)$ 为相干保留因子，$\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2$ 为白噪增益。

式 `(37-1)` 表明，原本反相抵消的相干干扰会按漏能比 $1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$ 散成非相干能量并顺着白噪增益漏出。在典型声码器 $\sigma_\phi = 60^\circ = \pi/3\ \mathrm{rad}$ 下，$\operatorname{sinc}_{\mathrm{rad}}(\pi/3) \approx 0.827$，相干保留率仅 `68.4%`，足足 **`31.6%`** 干扰能量脱离零陷控制。退化自检自洽：$\sigma_\phi \to 0$ 恢复 `-57.3 dB` 深零陷；$\sigma_\phi \to \pi$ 零陷彻底消失。

`E18-02`（`300` 次仿真）逐次分贝均值结果如下（因对数凹性，先求功率均值转分贝的 `-10.1 dB` 与逐次转分贝均值的 `-12.4 dB` 在 `60°` 档存在 `2.3 dB` 琴生差，评测须统一口径）：

| 独立通道相位抖动 $\sigma_\phi$ | 目标保留幅值 | 干扰零陷泄漏（dB） | 输出平均 SINR（dB） | 相对相干 PCM 损失（dB） |
|---:|---:|---:|---:|---:|
| **`0°`（先波束，后编码）** | **`1.000`** | **`-57.3`** | **`25.1`** | `0.0` |
| `15°`（轻度抖动） | `0.992` | `-23.5` | `20.6` | `-4.5` |
| `30°`（中度编解码失真） | `0.964` | `-18.7` | `16.8` | `-8.2` |
| `60°`（典型神经声码器） | `0.860` | `-12.4` | `10.4` | **`-14.7`** |
| `90°`（低码率独立 RVQ） | `0.720` | `-9.7` | `5.8` | **`-19.3`** |

仅 `15°` 抖动就把深零陷抬升 `33.7 dB`；达 `60°` 时 SINR 暴跌 **`14.7 dB`**。由此确立多麦前端的**物理接口契约**：**同源时钟相干多麦原始 PCM $\to$ AEC $\to$ WPE $\to$ 线性 MVDR $\to$ 神经音频编解码器 / 全模态大模型**。落地须保证硬件 TDM/I2S 共享主晶振、输出带统一帧对齐时间戳，且全双工 AEC 参考信号取自功放前或硬件回采回路。

![图 37-3（18-SVG）：统一空间坐标、FOA 球谐极性与 MVDR 零陷指向](../figures/svg/svg_ch18_foa_beamforming.svg)

![图 37-4（图 130）：麦克风阵列物理前端（AEC/WPE/MVDR）到神经编解码与全模态大模型的系统衔接图](../figures/fig130_concept_array_to_omni_bridge.png)

*图 37-3（18-SVG）与图 37-4（图 130）汇总前端全景：`(4, 160000)` 同步 PCM 须先在左栏物理域收敛为单路 `(1, 160000)`，再经增强回混进入 `12.5 Hz` 神经编解码序列。*

> **失效边界**：多麦若用独立廉价晶振且存在 `> 50 ppm` 未补偿 SRO 频偏，或频率越过 $d > \lambda/2$ 触发空间栅瓣混叠，即便未编码，跨麦相干性也会在数百毫秒内瓦解，须先做在线 SRO 重采样补偿。

<a name="sec-61-1-2"></a>

### 61.1.2 `G40` 核心三联推导：GCC-PHAT 符号、2 麦半波长 MVDR 与 FOA 旋转守恒

配合独立纯 NumPy 核 [`codes/kernels/g40_gcc_phat_mvdr_foa.py`](../codes/kernels/g40_gcc_phat_mvdr_foa.py)，本节完成三项零跳步手算闭式推导，供大模型工程师在十行代码内亲手验明阵列接口的数学不变量。

#### 推导一：`GCC-PHAT` 互谱符号约定与离散滞后索引 $k_{\mathrm{lag}}$

为避免与全书连续流时间 $\tau \in [0, 1]$ 撞车，此处严格以离散整数滞后变量 $k_{\mathrm{lag}} \in \mathbb{Z}$ 表示“通道 2 相对通道 1 晚到的采样点数”。给定等长信号 $x_1[n], x_2[n]$ 的 $N_{\mathrm{FFT}}$ 点 DFT 频谱 $X_1(\omega_m), X_2(\omega_m)$（$\omega_m = 2\pi m / N_{\mathrm{FFT}}$），相位变换广义互相关（`GCC-PHAT`）严格采用 $X_2 X_1^*$ 符号约定：

$$
R_{\mathrm{PHAT}}(\omega_m) = \frac{X_2(\omega_m)\,X_1^*(\omega_m)}{\lvert X_2(\omega_m)\,X_1^*(\omega_m)\rvert + \varepsilon}, \qquad
\hat{k}_{\mathrm{lag}} = \arg\max_{k_{\mathrm{lag}}} \frac{1}{N_{\mathrm{FFT}}} \sum_{m=0}^{N_{\mathrm{FFT}}-1} R_{\mathrm{PHAT}}(\omega_m)\,e^{\mathrm{j}\omega_m k_{\mathrm{lag}}}
\tag{61-2}
$$

其中 $X_1^*(\omega_m)$ 为通道 1 频谱复共轭，$\varepsilon > 0$ 为防零除小常数（`G40` 取 `1e-12`），$k_{\mathrm{lag}}$ 为离散采样滞后索引，$\hat{k}_{\mathrm{lag}}$ 为相关峰锁定的整数时延。

零跳步推导：设通道 2 比通道 1 晚到 `2` 个采样点，即 $x_2[n] = x_1[n - 2]$。由 DFT 时移定理有 $X_2(\omega_m) = X_1(\omega_m)\,e^{-\mathrm{j} 2\omega_m}$。代入分子展开互谱：$X_2(\omega_m) X_1^*(\omega_m) = \lvert X_1(\omega_m)\rvert^2 e^{-\mathrm{j} 2\omega_m}$；除以模长（$\varepsilon \to 0^+$）白化语音彩色功率谱，仅留纯相位因子 $R_{\mathrm{PHAT}}(\omega_m) = e^{-\mathrm{j} 2\omega_m}$；代入式 `(37-2)` 逆 DFT 求和得 $\frac{1}{N_{\mathrm{FFT}}}\sum_{m=0}^{N_{\mathrm{FFT}}-1} e^{\mathrm{j}\omega_m(k_{\mathrm{lag}} - 2)} = \delta[k_{\mathrm{lag}} - 2]$。仅当 $k_{\mathrm{lag}} = +2$ 时全频段同相叠成尖峰 `1`；若工程代码将互谱反写为 $X_1 X_2^*$，相关峰会落到 `-2` 并致阵列左右镜像反转。

#### 推导二：2 麦半波长（$d = \lambda/2$）`MVDR` 精确手算权重

考察半波长频点 $d = \lambda/2$ 的两麦线阵：宽边目标位于 $\phi_s = 0^\circ$，两麦零程差，导向矢量 $\mathbf{a}_s = [1, 1]^\top$；端射干扰位于 $\phi_i = +90^\circ$，程差恰好 $\lambda/2$（相位差 $\pi$，$e^{-\mathrm{j}\pi} = -1$），导向矢量 $\mathbf{a}_i = [1, -1]^\top$，与 $\mathbf{a}_s$ 严格正交（$\mathbf{a}_s^H \mathbf{a}_i = 0$）。

设干扰功率为 $\sigma_i^2$、传感器白噪功率为 $\sigma_w^2 > 0$，协方差阵 $\mathbf{R}_{nn} = \sigma_i^2 \mathbf{a}_i \mathbf{a}_i^H + \sigma_w^2 \mathbf{I}_2$。右乘 $\mathbf{a}_s$ 时因 $\mathbf{a}_i^H \mathbf{a}_s = 0$，干扰外积项精确消去，得 $\mathbf{R}_{nn}\mathbf{a}_s = \sigma_w^2 \mathbf{a}_s$，两边左乘 $\mathbf{R}_{nn}^{-1}$ 并除以 $\sigma_w^2$ 得到 $\mathbf{R}_{nn}^{-1}\mathbf{a}_s = \sigma_w^{-2}\mathbf{a}_s$。代入 MVDR 闭式解：

$$
\mathbf{w}_{\mathrm{MVDR}} = \frac{\mathbf{R}_{nn}^{-1}\mathbf{a}_s}{\mathbf{a}_s^H \mathbf{R}_{nn}^{-1}\mathbf{a}_s}
= \frac{\sigma_w^{-2}\,\mathbf{a}_s}{\sigma_w^{-2}\,(\mathbf{a}_s^H \mathbf{a}_s)}
= \frac{1}{2}\begin{bmatrix}1\\1\end{bmatrix}
= \begin{bmatrix}0.5\\0.5\end{bmatrix}
\tag{61-3}
$$

其中 $\mathbf{R}_{nn} \in \mathbb{C}^{2\times 2}$ 为干扰加白噪协方差阵，$\mathbf{a}_s = [1, 1]^\top$ 为宽边目标导向矢量，$\mathbf{w}_{\mathrm{MVDR}} = [0.5, 0.5]^\top$ 为无失真最小方差权重。

代入 `G40` 参数（$\sigma_i^2 = 10.0,\ \sigma_w^2 = 0.1$）逐项验算：无失真响应 $\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_s = 0.5 + 0.5 = \mathbf{1.0}$；端射干扰零陷 $\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_i = 0.5 - 0.5 = \mathbf{0.0}$；输出残余噪声功率 $\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{R}_{nn} \mathbf{w}_{\mathrm{MVDR}} = 0.5\sigma_w^2 = 0.05$（白噪降 `3 dB`，端射强干扰彻底归零）。

#### 推导三：AmbiX FOA 经 `SO(3)` 旋转的守恒律与声强等变性

头显或智能眼镜转头对应三维旋转 $\mathbf{R} \in \mathrm{SO}(3)$（$\mathbf{R}^\top\mathbf{R} = \mathbf{I}_3,\ \det(\mathbf{R}) = +1$）。AmbiX ACN/SN3D 通道序为 $\mathbf{b}[n] = [W_{\mathrm{FOA}}[n], Y[n], Z[n], X[n]]^\top$，其偶极分量与笛卡尔坐标由正交置换阵 $\mathbf{P}$ 关联：$(y, z, x)^\top = \mathbf{P}(x, y, z)^\top$（$\mathbf{P}^\top\mathbf{P} = \mathbf{I}_3$）。4 通道旋转算子为块对角实正交阵：

$$
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) = \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{P}\mathbf{R}\mathbf{P}^\top \end{bmatrix}, \qquad
\mathbf{b}'[n] = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\,\mathbf{b}[n]
\tag{61-4}
$$

其中 $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) \in \mathbb{R}^{4\times 4}$ 为 AmbiX 旋转矩阵，$\mathbf{b}[n]$ 与 $\mathbf{b}'[n]$ 为旋转前后的 4 通道 FOA 帧向量。

三项物理守恒逐行证毕：

1. **全向声压 $W_{\mathrm{FOA}}$ 严格不变**：$\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$ 第 1 行恒为 $[1, 0, 0, 0]$，故任意帧均有 $W'_{\mathrm{FOA}}[n] = W_{\mathrm{FOA}}[n]$；
2. **逐帧能量与总能量严格守恒**：因 $\mathbf{R}^\top\mathbf{R} = \mathbf{I}_3$ 且 $\mathbf{P}^\top\mathbf{P} = \mathbf{I}_3$，故 $\mathbf{D}^\top\mathbf{D} = \mathrm{diag}(1, \mathbf{P}\mathbf{R}^\top\mathbf{P}^\top\mathbf{P}\mathbf{R}\mathbf{P}^\top) = \mathbf{I}_4$，因此 $\|\mathbf{b}'[n]\|_2^2 = \mathbf{b}[n]^\top\mathbf{D}^\top\mathbf{D}\mathbf{b}[n] = \|\mathbf{b}[n]\|_2^2$；
3. **主动声强矢量严格 $\mathrm{SO}(3)$ 等变**：记笛卡尔偶极向量 $\mathbf{d}[n] = [X, Y, Z]^\top = \mathbf{P}^\top[Y, Z, X]^\top$，旋转后 $\mathbf{d}'[n] = \mathbf{P}^\top(\mathbf{P}\mathbf{R}\mathbf{P}^\top)\mathbf{P}\mathbf{d}[n] = \mathbf{R}\mathbf{d}[n]$，结合声压不变性得 $\mathbf{I}'_{\mathrm{xyz}} = \frac{1}{T}\sum_n W'_{\mathrm{FOA}}[n]\mathbf{d}'[n] = \mathbf{R}\mathbf{I}_{\mathrm{xyz}}$。高阶 HOA 与球谐 Wigner-D 变换详见《卷十》附录 C（`66_appendix-proofs-derivation.md`）；工程失效边界为胶囊 `> 4～5 kHz` 混叠与 IMU 失步超 `30～50 ms`。

运行 `.venv/bin/python codes/kernels/g40_gcc_phat_mvdr_foa.py` 的实测校验结果如下：

| `G40` 核验项目 | 理论闭式解 | `g40_gcc_phat_mvdr_foa.py` 实测输出 | 工程判据 |
|---|---|---|---|
| `GCC-PHAT`（$x_2[n]=x_1[n-2]$） | $k_{\mathrm{lag}} = +2$ | `gcc_phat_k_lag = 2` | 互谱 $X_2 X_1^*$ 符号精确对齐 |
| 2 麦半波长 `MVDR` 权重与零陷 | $\mathbf{w}=[0.5, 0.5]^\top$，目标 `1`、干扰 `0` | `w=[0.5, 0.5]`，`resp_s=1.0`，`abs(resp_i)=0.0` | 无失真约束与端射零陷双闭合 |
| FOA `SO(3)` 旋转能量守恒 | 总误差 `0`、帧误差 `0` | `total_err = 0.0`，`max_frame_err` $< 10^{-12}$（双精度机器精度） | 满足机器零精度（$< 10^{-12}$） |
| FOA 主动声强矢量等变性 | $\|\mathbf{I}' - \mathbf{R}\mathbf{I}\|_\infty = 0$ | `intensity_equivariance_err` $< 10^{-12}$（双精度机器精度） | 任意转头零失真锁世界方位 |

---

<a name="sec-61-2"></a>

## 61.2 增强—识别裂谷、双耳空间接口与助听器延迟墙

退回单麦或双耳耳机，或要把三维声场送入大模型时，工程师面临四道关键边界：单麦降噪的 SE–ASR 失配、低信噪比音素幻觉、双耳混淆锥与单声道坍缩，以及开放式助听器的 `≤ 5 ms` 延迟墙。

<a name="sec-61-2-1"></a>

### 61.2.1 Iwamoto OPD 正交分解与观测回混（OA）

给 ASR 前端直串激进单麦非线性降噪器，常出现 **SE–ASR 失配悖论**：客观分大涨，下游词错率却反劣于原声。Iwamoto 等人（`arXiv:2201.06685`）的**正交投影分解（OPD）**指出：原始带噪观测 $\mathbf{y} = \mathbf{s} + \mathbf{n}$ 完整躺在 $\mathbf{A} = [\mathbf{s}, \mathbf{n}]$ 张成的二维物理平面内，识别器熟悉这片平面上的平稳底噪；而单麦非线性掩码强压频点雕出的音乐噪声与辅音孔洞，垂直刺出画纸成为识别器陌生的正交伪影。

利用投影阵 $\mathbf{P}_s = \mathbf{s}\mathbf{s}^\top/\|\mathbf{s}\|_2^2$ 与 $\mathbf{P}_{sn} = \mathbf{A}(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$，任意增强输出 $\hat{\mathbf{s}}$ 可精确拆为两两正交的三项并满足勾股能量守恒（`E18-03`）：

$$
\begin{aligned}
\mathbf{s}_{\mathrm{target}} &= \mathbf{P}_s \hat{\mathbf{s}} = \gamma_s \mathbf{s}, \qquad
\mathbf{e}_{\mathrm{noise}} = (\mathbf{P}_{sn} - \mathbf{P}_s)\,\hat{\mathbf{s}}, \qquad
\mathbf{e}_{\mathrm{art}} = (\mathbf{I}_N - \mathbf{P}_{sn})\,\hat{\mathbf{s}}, \\
\|\hat{\mathbf{s}}\|_2^2 &= \|\mathbf{s}_{\mathrm{target}}\|_2^2 + \|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \|\mathbf{e}_{\mathrm{art}}\|_2^2
\end{aligned}
\tag{61-5}
$$

其中 $\gamma_s = \mathbf{s}^\top\hat{\mathbf{s}}/\|\mathbf{s}\|_2^2$ 为语音幅度增益，$\mathbf{s}_{\mathrm{target}}$、$\mathbf{e}_{\mathrm{noise}}$ 与 $\mathbf{e}_{\mathrm{art}}$ 依次为目标语音、面内残余噪声与垂直正交伪影。

结合 Ochiai 等人（`arXiv:2404.14860`）的伪影加权失真比 $\mathrm{AB\text{-}SDR}$，无需重训前后端的一行**观测回混（Observation Adding, OA）** $\hat{\mathbf{y}}(\alpha) = \alpha\,\hat{\mathbf{s}} + (1 - \alpha)\,\mathbf{y}$ 可将伪影能量按 $\alpha^2$ 压低（`E18-04`）：

$$
\begin{aligned}
\mathrm{AB\text{-}SDR}(\lambda_{\mathrm{art}}) &= 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \lambda_{\mathrm{art}}\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \qquad
\|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2 = \alpha^2 \|\mathbf{e}_{\mathrm{art}}\|_2^2, \\
\frac{\|\mathbf{s}_{\mathrm{target}}(\alpha)\|_2^2}{\|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2} &= \left(\gamma_s + (1 + c)\frac{1 - \alpha}{\alpha}\right)^{\!2}\,\frac{\|\mathbf{s}\|_2^2}{\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \qquad \alpha \in (0, 1]
\end{aligned}
\tag{61-6}
$$

其中 $\lambda_{\mathrm{art}} > 1$ 为伪影惩罚倍数（取 `1` 退回标准 SDR），$\alpha$ 为增强保留权重（回混比例 $\omega = 1 - \alpha$），$c = \mathbf{s}^\top\mathbf{n}/\|\mathbf{s}\|_2^2$ 为有限长语噪相关系数。

以 3 维手算例验核：设 $\mathbf{s} = [1.0, 0, 0]^\top$、$\mathbf{n} = [0.2, 1.0, 0]^\top$、$\mathbf{y} = [1.2, 1.0, 0]^\top$，增强输出 $\hat{\mathbf{s}} = [0.85, 0.25, 0.40]^\top$（第三维 `0.40` 为正交伪影）。取 $\lambda_{\mathrm{art}} = 10$，纯增强（$\alpha = 1.0$）标准 SDR 达 `+5.12 dB`，AB-SDR 却跌至 **`-3.62 dB`**；对半回混（$\alpha = 0.5$）得 `[1.025, 0.625, 0.200]`，伪影功率缩为四分之一（`0.16 → 0.04`），AB-SDR 跃升 **`+4.85 dB`** 至 **`+1.23 dB`**，$\mathrm{SAR}_{\mathrm{tgt}}$ 由 `6.55 dB` 飙至 **`14.19 dB`**。

在 `E18-03 / E18-04`（$\lambda_{\mathrm{art}} = 10$）全网格扫描中，线性 MVDR 零伪影（`SDR = AB-SDR = 13.03 dB`），而单麦激进 SE 的观测回混对比如下：

| 增强权重 $\alpha$（回混 $\omega = 1 - \alpha$） | 标准 SDR（dB） | 目标 $\mathrm{SAR}_{\mathrm{tgt}}$（dB） | AB-SDR（dB） | ASR 代理 WER（%） |
|---:|---:|---:|---:|---:|
| `0.0`（纯原始带噪） | `3.07` | $+\infty$（无伪影） | `3.07` | `17.8` |
| **`0.5`（粗网格最优）** | `7.17` | `18.8` | **`5.07`** | **`13.1`** |
| `0.6`（工程常用甜点） | `8.20` | `17.1` | `4.85` | `13.5` |
| `1.0`（纯激进 SE） | **`11.45`** | `12.2` | `2.16` | **`20.8`**（劣于原声） |

![图 37-5（图 69）：SE-ASR 失配悖论——Iwamoto 正交投影分解、观测回混单调增 SAR 与 U 型 WER 曲线](../figures/fig69_ch14_se_asr_opd_oa.png)

*图 37-5（图 69）对照了单麦非线性 SE 的 `-9.3 dB` AB-SDR 鸿沟与原声回混拉出 U 型 WER 谷底（$\omega^* = 0.53$ 达 `13.07%`）的规律。*

**耳机试听实验室（Group A：4 段增强对照，共享导出增益 `0.7594`，试听前请调低音量）**：基于真实女声叠加咖啡厅底噪（`+2 dB SNR`、`0.35 s` 混响），重点听辨辅音孔洞与底噪质地：

| 试听音频链接（`3.20 s / 16 kHz`） | 左/右耳电平（dBFS） | 听音要点与 OPD / OA 诊断 |
|---|---:|---|
| [ch15_01_noisy_reverb_input.wav](../codes/chapters/ch15/audio/ch15_01_noisy_reverb_input.wav) | `-18.3` / `-18.2` | 真实女声叠咖啡厅底噪与混响，共振峰连贯 |
| [ch15_02_aggressive_se_musical_noise.wav](../codes/chapters/ch15/audio/ch15_02_aggressive_se_musical_noise.wav) | `-20.9` / `-20.7` | 激进谱减压低背景却爆出“金属水泡”与辅音空洞（$\mathrm{SAR} = 4.4\ \mathrm{dB}$） |
| [ch15_03_observation_adding_balanced.wav](../codes/chapters/ch15/audio/ch15_03_observation_adding_balanced.wav) | `-20.1` / `-19.9` | 回混 `40%` 原声（$\alpha = 0.60$）：温和底噪填平孔洞，$\mathrm{SAR}$ 跃至 **`9.5 dB`** |
| [ch15_04_generative_clean_recon.wav](../codes/chapters/ch15/audio/ch15_04_generative_clean_recon.wav) | `-20.4` / `-20.4` | 真实女声干声参考（未跑增强模型），作 §61.2.2 流形重建对照 |

> **失效边界与 TSE / PSE 衔接**：OA 要求严格逐样对齐；在 `SNR < -5 dB` 或**存在清晰竞争人声**时，回混原声会把干扰人声一并拉回，此时须衔接注册声纹个性化增强（PSE）或视听目标说话人提取（TSE，见[第 14 章](14_speaker-verification-diarization-mtasr.md)）定向锁定目标说话人。

<a name="sec-61-2-2"></a>

### 61.2.2 低 SNR 音素幻觉悬崖与 URGENT 指标—感知裂谷

强噪声下判别式 MSE 回归取条件均值会把清辅音高频峰摊平发闷；**生成式语音增强**改从干净流形采样，却引入更隐蔽的**音素幻觉风险**：在极低信噪比下，语言先验会把人名 `"Kobe"` 或验证码 `"3-7-2"` 自信脑补成音质清脆却完全错误的 `"code"`。

![图 37-6（18-ARCH-2）：神经语音增强与多说话人分离四路线架构对照（TF-GridNet-BSRNN / MeanFlowSE / Miipher-2-UniSE / LLaSE-G1）](../figures/svg/svg_arch_ch18_neural_se_separation_routes.svg)

*图 37-6（18-ARCH-2）横向划分四条路线：判别式骨干（`TF-GridNet / BSRNN`）零音素幻觉但极噪发闷；`MeanFlowSE`（`arXiv:2509.23299`）借平均速度场实现 `1-NFE` 单步流匹配；`Miipher-2`（`arXiv:2505.04457`）在 TPU v4i 批 8 跑出 `RTF = 0.0078`（64 卡洗百万小时约 `5.1` 天，较自回归省 `19.2×`）；`LLaSE-G1`（`arXiv:2503.00493`）弃用硬离散 `SELM`（`arXiv:2312.09747`）改用双通道连续 WavLM 特征统一五类任务，但默认 `X-Codec 2.0` 权重带 `CC-BY-NC-4.0` 约束，商用前须核清四层许可。*

零 GPU 实验 `E18-05` 横跨 `-10` 至 `+10 dB` 对比了判别式 MMSE、硬离散 `SELM` 与连续似然混合 LM：

| 输入 SNR | 判别式（离流形 MSE / 错率） | 离散输入 SELM（错率 / 幻觉率） | 连续混合输入（错率 / 幻觉率） | 生成式离流形 MSE |
|---:|---:|---:|---:|---:|
| **`-10 dB`** | `0.164` / `74.8%` | `81.5%` / **`58.8%`** | `72.3%` / **`28.6%`** | **`0.000`** |
| **`-5 dB`** | `0.127` / `54.0%` | `71.2%` / **`48.2%`** | `50.4%` / **`15.1%`** | **`0.000`** |
| `+5 dB` | `0.056` / `2.9%` | `26.8%` / `19.1%` | **`2.6%`** / **`0.0%`** | `0.000` |

![图 37-7（图 162）：生成式语音增强在 -10 至 +10 dB 信噪比下的音素幻觉悬崖与 -5 dB 多维 URGENT 评测剖面](../figures/fig162_ch15_gen_se_hallucination_urgent.png)

*图 37-7（图 162）刻画了 **URGENT 挑战赛**（`arXiv:2506.01611`、`arXiv:2601.13531`）揭示的**指标—感知裂谷**：连续声学似然在 `-5 dB` 将音素幻觉压低 **`3.2×`**（`48.2% → 15.1%`）并于 `+5 dB` 清零；右栏则暴露生成模型流形自然度拿满分却内容保真落后的矛盾（`E18-06` 算例中 SI-SDR 与模拟 MOS 的 Spearman 相关为 **`-0.49`**）。*

工程分级防线明确：报数、验证码与医疗问诊优先多麦线性前端、OA 回混或注册声纹 PSE，禁用无约束生成补全；日常通话（`0～+15 dB`）可选 `MeanFlowSE / LLaSE-G1` 并核验 `SIM-o` 与盲听；`< -5 dB` 极噪下加置信度门控提示重说，不可仅凭 UTMOS 放行。

<a name="sec-61-2-3"></a>

### 61.2.3 双耳前后混淆锥、AmbiX FOA 伪扩散度、Spatial AuT 与 `SING`

人耳水平定位在低频（`< 1.5 kHz`）靠双耳时间差 **ITD**，高频（`> 1.5 kHz`）相位缠绕后交棒给头影声级差 **ILD** 与外耳廓 **HRTF**。按刚性球头半径 $a_{\mathrm{head}} = 0.0875\ \mathrm{m}$、声速 $c = 343.0\ \mathrm{m/s}$ 与侧向折返角 $\alpha_{\mathrm{lat}} = \arcsin(\sin\phi) \in [-\pi/2, +\pi/2]$，Woodworth 衍射公式给出：

$$\tau_{\mathrm{ITD}}(\phi) = \frac{a_{\mathrm{head}}}{c}\bigl(\alpha_{\mathrm{lat}} + \sin\alpha_{\mathrm{lat}}\bigr) \tag{61-7}$$

其中 $a_{\mathrm{head}}$ 为球头半径，$c$ 为声速，$\alpha_{\mathrm{lat}}$ 为弧度制侧向折返角。因 $\sin 135^\circ = \sin 45^\circ$，左前 $+45^\circ$ 与左后 $+135^\circ$ 共享完全相同的 $\tau_{\mathrm{ITD}} = \mathbf{+0.381\ \mathrm{ms}}$（正左 $+90^\circ$ 达峰值 `0.656 ms`），构成纯双耳**前后混淆锥**。

![图 37-8（图 153）：双耳定位物理直觉——ITD 路径差与 ILD 头影、前后混淆锥及 4 通道 FOA 破局](../figures/fig153_concept_binaural_itd_ild_cone.png)

*图 37-8（图 153）展示双耳混淆锥与 4 通道 FOA 破局：加入前后偶极通道 $X$ 后，`+45°`（$X=+0.707\,s$）与 `+135°`（$X=-0.707\,s$）符号翻转即可解歧。*

**AmbiX（ACN `[W, Y, Z, X]` / SN3D）FOA** 用全向声压 $W_{\mathrm{FOA}}[n] = s[n]$ 配三支正交偶极振速 $[Y, Z, X]^\top = [u_y, u_z, u_x]^\top s[n]$ 覆盖全三维空间。在 STFT 域记振速谱 $\mathbf{v}[k,\ell] = [X, Y, Z]^\top$，有功声强 $\mathbf{I}_a$、声能密度 $E$ 及跨时频累加后的来向与**声场扩散度** $\psi$ 为（`E18-07`）：

$$
\begin{aligned}
\mathbf{I}_a[k, \ell] &= \operatorname{Re}\!\Bigl(W_{\mathrm{FOA}}^*[k, \ell]\,\mathbf{v}[k, \ell]\Bigr), \qquad
E[k, \ell] = \frac{1}{2}\Bigl(\bigl|W_{\mathrm{FOA}}[k, \ell]\bigr|^2 + \|\mathbf{v}[k, \ell]\|_2^2\Bigr), \\
\hat{\phi} &= \operatorname{atan2}(I_y, I_x), \qquad
\hat{\theta}_{\mathrm{el}} = \operatorname{atan2}\!\left(I_z,\ \sqrt{I_x^2 + I_y^2}\right), \qquad
\psi = 1 - \frac{\|\bar{\mathbf{I}}_a\|_2}{\bar{E}}
\end{aligned}
\tag{61-8}
$$

其中 $W_{\mathrm{FOA}}^*$ 为全向声压复共轭（取实部滤除 $90^\circ$ 驻波），$\bar{\mathbf{I}}_a = [I_x, I_y, I_z]^\top$ 与 $\bar{E}$ 为累加声强与总声能，$\psi \in [0, 1]$ 度量漫反射比例（自由场单源 $\psi = 0$、`E18-07` 误差 `0.0°`；24 源漫反射实测 $\psi = \mathbf{0.978}$）。

将 FOA 混缩单声道或经独立声码器压缩会触发不可逆坍缩（`E18-08`）：单通道 $W_{\mathrm{FOA}}$ 的费舍尔信息阵为零阵（均匀先验下角误差跌回 `90°`）；而 4 通道各自引入相位抖动半宽 $\sigma_\phi$ 会在干声中造出**伪扩散度** $\psi_{\mathrm{art}}$：

$$\mathcal{I}_{\mathrm{Fisher}}(\phi, \theta_{\mathrm{el}}) = \mathbf{0}_{2\times 2}\ (\text{mono } W_{\mathrm{FOA}}), \qquad \psi_{\mathrm{art}}(\sigma_\phi) = 1 - \left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2} \tag{61-9}$$

其中 $\mathcal{I}_{\mathrm{Fisher}}$ 为方位—仰角费舍尔信息矩阵，$\sigma_\phi \in [0, \pi]$ 为相位抖动半宽（弧度），$\psi_{\mathrm{art}} \in [0, 1]$ 为独立编码凭空制造的虚假扩散度。

| 独立通道相位抖动 $\sigma_\phi$ | 声强保留率 $\lVert\bar{\mathbf{I}}_a\rVert/\bar{E}$ | 实测伪扩散度 $\psi$ | 理论伪扩散度式 (61-9) |
|---:|---:|---:|---:|
| `0°`（联合保相 FOA） | `1.000` | `0.000` | `0.000` |
| `20°`（轻度相位偏移） | `0.960` | `0.040` | `0.040` |
| `45°`（中度编码失真） | `0.814` | `0.186` | `0.189` |
| **`90°`（独立 RVQ 声码器）** | **`0.405`** | **`0.595`** | **`0.595`**（$= 1 - 4/\pi^2$） |

![图 37-9（图 70）：一阶全景声（FOA/AmbiX）有功声强定位、单声道混缩空间坍缩与独立编码伪扩散度曲线](../figures/fig70_ch14_foa_spatial_collapse.png)

*图 37-9（图 70）左栏展示单声道混缩令声强箭头塌缩至圆心 `||I_a|| = 0`；右栏证实式 `(37-9)` 与实测紧密吻合，`90°` 抖动抹平近 `60%` 直达声强。*

**耳机试听实验室（Group B：3 段 AmbiX FOA 双耳对照，共享导出增益 `1.1134`，请戴耳机并调低音量）**：

| 双耳试听链接（`3.20 s / 16 kHz`） | 左/右耳电平（dBFS） | 双耳 ILD（dB） | 听音要点 |
|---|---:|---:|---|
| [ch15_05_binaural_left_45deg_foa.wav](../codes/chapters/ch15/audio/ch15_05_binaural_left_45deg_foa.wav) | `-19.9` / `-23.0` | **`+3.17`** | FOA `+45°` 左前女声：左耳更响且早到 `+0.38 ms`，声像锁左前 |
| [ch15_06_binaural_right_45deg_foa.wav](../codes/chapters/ch15/audio/ch15_06_binaural_right_45deg_foa.wav) | `-23.0` / `-19.9` | **`-3.17`** | FOA `-45°` 右前精确镜像：右耳更响且早到 `-0.38 ms`，声像跳右前 |
| [ch15_07_mono_downmix_spatial_collapse.wav](../codes/chapters/ch15/audio/ch15_07_mono_downmix_spatial_collapse.wav) | `-22.5` / `-22.5` | **`0.00`** | 仅留 $W_{\mathrm{FOA}}$ 单声道混缩：左右耳相同，声像塌回颅内正中 |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1" data-sim-title="Lab 6B 互动微模拟器：4 通道 FOA 空间声场与单声道坍缩实时试听">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 6B 4 通道 FOA 方位罗盘与单声道坍缩实时试听
      <span class="sim-embed-sub">展开切至 Tab 6B，交替点击 +45° FL 与 +135° BL 验证混淆锥破局（ITD 同为 +0.381 ms 而 X 翻号），再点反例 B 体验单声道坍缩</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

**Spatial AuT 空间大模型接口与 `MiDashengLM-Spatial`**：为在不损伤单声道通用理解的前提下注入 3D 方位、距离与房间 $T_{60}$ 感知，当代空间接口收敛于**保相双流注入契约**——代表工作包括 `Spatial-AST`（`arXiv:2402.01591`）、`ELSA`（`arXiv:2409.11369`）、`DCASE 2025 Stereo SELD`（`arXiv:2507.12042`）与 **`MiDashengLM-Spatial`**（`arXiv:2610.11156`）。双耳输入“左右梅尔谱 + 跨耳 IPD 正余弦”，FOA 输入“$W_{\mathrm{FOA}}$ 梅尔谱 + 归一化三维有功声强矢量”，经热插拔 `Spatial AuT` 风格适配器按帧注入冻结语义主干；在 `MiDashengLM-Spatial` 中，单声道主干保持不变，多通道输入自动激活空间旁路——详细架构图可通过站内文字链接查阅[MiDashengLM-Spatial 架构原图（PF-90，Tier-2，CC BY 4.0，Hu et al., arXiv:2610.11156 Fig. 2）](../figures/papers/tier2/PF-90.png)。

**`SING` 单麦物理微结构（`arXiv:2504.08907`，`E18-10`）**：超轻眼镜仅用 1 支麦配非对称 3D 打印微腔壳体（程差 $\Delta L \approx 1\text{–}4\ \mathrm{cm}$），借半波长干涉（$f_{\mathrm{notch}} = c/(2\Delta L)$，如 `4 cm` 对应 `4.29 kHz`）在 `2–7.5 kHz` 刻出随水平方位 $\phi$ 唯一漂移的凹口条形码，直接复用单通道编码器：

$$Y_{\mathrm{SING}}(f) = H_{\mathrm{SING}}(f, \phi)\,S(f) + N(f) \tag{61-10}$$

其中 $Y_{\mathrm{SING}}(f)$ 为单麦复频谱，$H_{\mathrm{SING}}(f, \phi)$ 为方位相关微腔传递函数，$S(f), N(f)$ 为声源与底噪频谱。`E18-10`（8 扇区 `200` 次仿真，随机基线 `12.5%`）对照如下：

| 测试声学条件（单麦 8 扇区 $360^\circ$） | 命中次数 / 总次 | 扇区准确率 | 平均角误差 MAE | 物理诊断 |
|---|---:|---:|---:|---|
| **`16 kHz` 宽带语音（`0.1～7.8 kHz`）** | `196 / 200` | **`98.0%`** | **`1.57°`** | 完整照亮 3 条高频凹口，打破前后歧义 |
| **电话窄带代理（`<= 3.4 kHz`）** | `117 / 200` | `58.5%` | `39.6°` | 高频截断抹去 2 条凹口，分辨骤降 |
| **`1 kHz` 纯音窄带声源** | `24 / 200` | **`12.0%`** | **`86.4°`** | 凹口频段零能量，退化至随机盲猜 |

![图 37-10（图 131）：FOA 一阶全景声 SO(3) 球谐旋转等变与 SING 单麦物理微结构频谱凹口传感对比](../figures/fig131_concept_foa_so3_sing_sensing.png)

*图 37-10（图 131）对比 4 通道 FOA 球谐等变与 `SING` 单麦微腔方案，后者须死守 `>= 16 kHz` 宽带防蓝牙 HFP `8 kHz` 截断。*

<a name="sec-61-2-4"></a>

### 61.2.4 开放式助听器 `≤ 5 ms` 延迟墙与 `Semantic Hearing` 共享双耳掩码

开放式助听器或通透耳机中，直达漏声（增益 $g_d$）与晚到 $\tau_p$ 的处理声（增益 $g_p$）在耳道干涉形成**前馈梳状滤波**（完整复传递函数见姊妹书第 15 章），相邻凹口间距反比于 $\tau_p$，峰谷深度取决于两路增益比（`E18-12`）：

$$f_{\mathrm{notch}, m} = \frac{2m + 1}{2\tau_p}, \quad m = 0, 1, 2, \dots, \qquad \Delta f_{\mathrm{comb}} = \frac{1}{\tau_p}, \qquad D_{\mathrm{p2v}} = 20\log_{10}\frac{g_d + g_p}{\lvert g_d - g_p \rvert}\ \mathrm{dB} \tag{61-11}$$

其中 $f_{\mathrm{notch}, m}$ 为第 $m$ 道反相凹口频率，$\Delta f_{\mathrm{comb}}$ 为凹口间距，$D_{\mathrm{p2v}}$ 为理想峰谷深度。取 $g_d = 1.0, g_p = 0.85$ 时峰谷深恒为 **`21.8 dB`**；取 `toy11` 的 $g_d = 1.0, g_p = 0.88$ 与 $\tau_p = 2\ \mathrm{ms}$ 时，首陷波 $f_{\mathrm{notch},0} = \mathbf{250\ \mathrm{Hz}}$（$|H(250)| = 0.12$）、首峰 `500 Hz`（$|H(500)| = 1.88$）、峰谷深实测 **`23.90 dB`**，语音频带 `[300, 4000] Hz` 内仅 `7` 道凹口；延迟拉至 `12 ms` 时首坑跌至 `41.7 Hz`，语音频带切出 **`44` 道**密坑，形成明显铁罐腔。

| 相对延迟 $\tau_p$ | 典型系统形态 | 凹口间距（Hz） | `[300, 4000] Hz` 凹口数 | `≤ 5 ms` 预算核验 |
|---:|---|---:|---:|---|
| **`1.0 ms`** | 短延迟硬件 DSP | `1,000.0` | **`4`** | 满足，余 `4 ms` |
| **`2.0 ms`** | 非对称 STFT 低延迟前端 | `500.0` | **`7`** | 满足，余 `3 ms` |
| `5.0 ms` | 开放耳道直通预算红线 | `200.0` | `19` | 恰好用完 |
| **`12.0 ms`** | 常规短帧 STFT 降噪 | `83.3` | **`44`** | 超出 `7 ms`（铁罐染色） |
| **`80.0 ms`** | 等待一帧 Mimi 编解码 | `12.5` | **`296`** | 远超预算，不宜直通串联 |

故 `20～80 ms` 编解码与大模型不能直串开放式耳道通路，直通须用短合成窗非对称 STFT（`arXiv:2409.10358`，合成切 `1–2 ms` 尾窗），慢速理解放至旁路异步控制。

![图 37-11（图 71）：开放式助听器梳状滤波与示例延迟预算（1 / 2 / 5 / 12 ms 凹口密度对比）](../figures/fig71_ch14_hearing_aid_comb_wall.png)

*图 37-11（图 71）与试听 [ch15_08_hearing_aid_comb_12ms_vs_2ms.wav](../codes/chapters/ch15/audio/ch15_08_hearing_aid_comb_12ms_vs_2ms.wav)（统一增益 `0.8339`，请调低音量）对照 `12 ms` 铁罐腔与 `2 ms` 通透音色；亦可运行 `.venv/bin/python scripts/omni_lab.py toy 11`（[`toy11_spatial_comb_se.py`](../codes/toys/toy11_spatial_comb_se.py)）并加 `--verify` 复验 `250 Hz` 与 `23.90 dB` 常数。*

**`Semantic Hearing`（`arXiv:2311.00320`）共享双耳实数掩码**：双耳特征融合后预测**同一份非负实数掩码** $M_{\mathrm{shared}}[k,\ell] \in [0, 1]$ 并同步乘以左右耳谱 $S_L, S_R$，掩码在传递比中精确约去，目标双耳声像零畸变守恒（`E18-13`）：

$$\frac{M_{\mathrm{shared}}[k, \ell]\,S_L[k, \ell]}{M_{\mathrm{shared}}[k, \ell]\,S_R[k, \ell]} = \frac{S_L[k, \ell]}{S_R[k, \ell]} = \mathrm{ITF}_{\mathrm{tgt}}[k, \ell] \implies \Delta\mathrm{ILD}[k,\ell] \equiv 0, \quad \Delta\mathrm{IPD}[k,\ell] \equiv 0 \tag{61-12}$$

其中 $M_{\mathrm{shared}}$ 为双耳共享实数掩码，$\mathrm{ITF}_{\mathrm{tgt}}$ 为目标双耳传递函数比，$\Delta\mathrm{ILD}, \Delta\mathrm{IPD}$ 为声级差与相位差偏移。目标幅值 `(1.0, 0.5)`（真实 ILD `+6.02 dB`）下，共享掩码 `(0.6, 0.6)` 零畸变，分耳掩码 `(0.9, 0.3)` 却将 ILD 拉偏 `+9.54 dB`；`E18-13`（`-3.58 dB` 输入 SINR）实测共享掩码提 SINR 至 `+4.74 dB` 且几乎零畸变，分耳掩码虽达 `+6.08 dB` 却造出 **`5.24 dB`** ILD 畸变（强重叠时可级联姊妹书第 18 章 MWF-ITF）。

---

<a name="sec-61-3"></a>

## 61.3 实时音频驱动数字人：多时钟锁相、双锚点防漂移与 `Case-09` 上半场

为全双工对话装上动态面孔，系统立刻跨越五个数量级的异构时钟网：`16～24 kHz` PCM、`12.5～50 Hz` 编解码、`25～30 FPS` 口型、`60～90 FPS` 3DGS、`0.3～10 FPS` 看屏与 `50～1,000 Hz` 具身伺服。

![图 37-12（19-ARCH-1）：具身数字人三路线、Voice-to-GUI 双系统与 Audio-VLA 硬件急停全景](../figures/svg/svg_arch_ch19_avatar_vgui_audiovla_systems.svg)

*图 37-12（19-ARCH-1）展示跨时钟统一法则：慢速渲染与规划不阻塞快感知与安全回路。上栏对照数字人三路线，中下栏分别部署不可逆 GUI 确认闸门与 `< 50 ms` 具身急停旁路。*

<a name="sec-61-3-1"></a>

### 61.3.1 异构多时钟、晶振漂移、重采样与共享 PTS 锁相复用律

在**零阶保持（ZOH）**下，周期 $T_k$ 的低速流最坏陈旧 $T_k$、平均陈旧 $T_k/2$、抖动标准差 $T_k/\sqrt{12}$（`E19-03`）：

| 子系统 | 频率 $f_k$ / 周期 $T_k$ | ZOH 最坏陈旧度 | ZOH 抖动标准差 | 核心物理约束 |
|---|---|---:|---:|---|
| **音频 PCM 波形** | `16～24 kHz` / `0.04～0.06 ms` | `0.06 ms` | `0.02 ms` | 连续声压与声道共振保真 |
| **神经语音编解码帧** | `12.5～50 Hz` / `20～80 ms` | `80.0 ms` | `23.1 ms` | 语义压缩与流式自回归 |
| **口型运动潜在码** | `25～30 FPS` / `33.3～40 ms` | `40.0 ms` | `11.5 ms` | 协同发音与 `[-60, +40] ms` 窗 |
| **AR / 3DGS 高刷渲染** | `60～90 FPS` / `11.1～16.7 ms` | `16.7 ms` | `4.8 ms` | 头显 `< 20 ms` 动到光防眩晕 |
| **云端屏幕抽帧** | `0.3～10 FPS` / `100～3,333 ms` | `3,333 ms` | `962 ms` | 视觉 token 成本与上下文上限 |
| **具身 VLA / 伺服控制** | `50 Hz`（伺服 `1,000 Hz`） | `20.0 ms` | `5.8 ms` | 接触阻抗稳定与物理急停距离 |

两独立晶振频偏差 $\epsilon_k - \epsilon_{\mathrm{ref}}$（`ppm`）在时长 $T$（秒）后的累计漂移与标称频率无关；将源流 $\mathbf{x}[m]$（$f_{\mathrm{src}}$）升频至目标时刻 $t_j$（$m_j = \lfloor t_j f_{\mathrm{src}} \rfloor$、$\eta_j = t_j f_{\mathrm{src}} - m_j$）的三类算子为：

$$
\begin{aligned}
\delta_{\mathrm{drift},k}(T) &= 10^{-3}\,T\,(\epsilon_k - \epsilon_{\mathrm{ref}})\ \mathrm{ms}, &
\hat{\mathbf{x}}_{\mathrm{ZOH}}(t_j) &= \mathbf{x}[m_j]\ \bigl(\bar{\tau}_{\mathrm{grp}} = \tfrac{1}{2f_{\mathrm{src}}}\bigr), \\
\hat{\mathbf{x}}_{\mathrm{FOH}}(t_j) &= \mathbf{x}[m_j] + \eta_j\bigl(\mathbf{x}[m_j] - \mathbf{x}[m_j - 1]\bigr), &
\hat{\mathbf{x}}_{\mathrm{lin}}(t_j) &= (1 - \eta_j)\,\mathbf{x}[m_j] + \eta_j\,\mathbf{x}[m_j + 1]
\end{aligned}
\tag{61-13}
$$

其中 $\delta_{\mathrm{drift},k}$ 为累计时钟偏移，$\hat{\mathbf{x}}_{\mathrm{ZOH}}$、$\hat{\mathbf{x}}_{\mathrm{FOH}}$ 与 $\hat{\mathbf{x}}_{\mathrm{lin}}$ 依次为零阶保持、因果一阶外推与 1 帧前瞻线性插值。`+100 ppm` 频偏经 `3,600 s` 漂移 **`360.0 ms`**（`+40 ms` 红线的 `9×`），长通话须用 PLL 或 ASRC 持续校正。对 `25 Hz` 轨迹 `[0.2, 0.8, 0.2]` 在 `60 ms`（$\eta_j = 0.5$）手算：ZOH 输出 `0.8`（平均陈旧 `20 ms`），FOH 输出 `1.1`（拐点过冲），前瞻线性输出 `0.5`（挂钟等 `40 ms`，`25 → 90 Hz` RMSE 由 ZOH `0.125`、FOH `0.065` 压至 **`0.013`**）。

快慢分支合流须守**共享 PTS 锁相复用律**：音频侧注入与视觉前瞻及渲染等量的持音缓冲 $\tau_{\mathrm{hold}}^*$ 同拍播发（`E19-01`）：

$$\tau_{\mathrm{hold}}^* = \frac{L_{\mathrm{la}}}{f_v} + \tau_{\mathrm{ren}}, \qquad \bigl|\Delta_{\mathrm{sync}}^{\mathrm{mux}}\bigr| \le \frac{1}{2 f_v}, \qquad \mathrm{TTFA}_{\mathrm{AV}} = t_{\mathrm{aud}}^{(0)} + \tau_{\mathrm{hold}}^* + \tau_{\mathrm{net}} \tag{61-14}$$

其中 $L_{\mathrm{la}}$ 为视觉前瞻帧数，$f_v$ 为视频帧率，$\tau_{\mathrm{ren}}$ 与 $\tau_{\mathrm{net}}$ 为渲染耗时与网络抖动，$t_{\mathrm{aud}}^{(0)}$ 为音频首包时刻。按 `E19-01` 工况取 $t_{\mathrm{aud}}^{(0)} = 140\ \mathrm{ms}$、$L_{\mathrm{la}} = 3$ 帧、$f_v = 25\ \mathrm{FPS}$、$\tau_{\mathrm{ren}} = 130\ \mathrm{ms}$ 与 $\tau_{\mathrm{net}} = 15\ \mathrm{ms}$：裸发 TTS 会致 **`+250.0 ms`** 声超前，经 $\tau_{\mathrm{hold}}^* = \mathbf{250.0\ \mathrm{ms}}$ 锁相后残余偏斜压入 `<= 20 ms`，总首包为 **`405.0 ms`**。

![图 37-13（图 136）：实时数字人多时钟锁相接口——24 kHz 音频主时钟、共享 PTS 持音锁相与 SRO 锁相环防漂移](../figures/fig136_concept_avatar_multiclock_sync.png)

*图 37-13（图 136）展示 WebRTC 生产锁相：以 `24 kHz` 硬件 PCM 为唯一 PTS 原点，音频按渲染耗时持音后同拍输出，绿色 PLL 将 `30 min` 内 `+60 ppm`（`+108 ms`）漂移压回容差带。*

<a name="sec-61-3-2"></a>

### 61.3.2 ITU-R BT.1359 不对称容忍窗、SyncNet 亚帧细化与 19-A 试听

因声速远低于光速，大脑对“声音早于嘴动”极为苛刻。全书统一采用 **ITU-R BT.1359 / EBU R37** 提前量 $\Delta_{\mathrm{sync}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$：

$$
\begin{aligned}
\text{EBU R37 Tight Window:} &\quad -60\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +40\ \mathrm{ms}, \\
\text{ITU-R BT.1359 Detectability:} &\quad -125\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +45\ \mathrm{ms}, \\
\text{ITU-R BT.1359 Acceptability:} &\quad -185\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +90\ \mathrm{ms}
\end{aligned}
\tag{61-15}
$$

其中 $\Delta_{\mathrm{sync}} > 0$ 为声超前、$< 0$ 为声滞后。同为 `60 ms` 偏移，`-60 ms` 稳落严格窗，`+60 ms` 却双破 `+40 ms` 与 `+45 ms` 红线。

SyncNet / Wav2Lip（`arXiv:2008.10010`）在候选帧移 $s \in [-S, S]$ 上求音画嵌入欧氏距离 $d(s)$ 与谷底 $s^* = \arg\min_s d(s)$，经三点抛物线细化亚帧偏移 $\delta^*$ 反解提前量（`E19-02`）：

$$
\begin{aligned}
\mathrm{LSE\text{-}D} &= d(s^*), \qquad
\mathrm{LSE\text{-}C} = \mathrm{median}_{s \in [-S, S]} d(s) - d(s^*), \\
\delta^* &= \frac{d(s^*-1) - d(s^*+1)}{2\bigl(d(s^*-1) - 2d(s^*) + d(s^*+1)\bigr)}, \qquad
\hat{\Delta}_{\mathrm{sync}} = -\frac{s^* + \delta^*}{f_v}\times 1000\ \mathrm{ms}
\end{aligned}
\tag{61-16}
$$

其中 $\mathrm{LSE\text{-}D}$ 越小越贴合，$\mathrm{LSE\text{-}C}$ 越大谷底越尖锐，$\delta^* \in [-0.5, 0.5]$ 为亚帧校正量。手算验算：$s^*=+3$、$d(+2)=0.72, d(+3)=0.30, d(+4)=0.70$ 得 $\delta^* \approx +0.012$ 帧、$\hat{\Delta}_{\mathrm{sync}} \approx \mathbf{-120.5\ \mathrm{ms}}$。`E19-02` 三工况对照如下：

| `E19-02` 测试工况（`4.8 s / 25 FPS`） | 锁定帧移 $s^*$ | 恢复提前量 $\hat{\Delta}_{\mathrm{sync}}$ | `LSE-D`（越低越好） | `LSE-C`（越高越好） |
|---|---:|---:|---:|---:|
| **工况 A · 零偏移同步** | `0` | `0.0 ms` | **`0.000`** | **`1.41`** |
| **工况 B · 滞后 3 帧加噪** | `+3` | **`-119.8 ms`**（误差 `0.2 ms`） | `0.298` | **`1.10`**（掩盖失步） |
| **工况 C · 随机无关嘴型** | 任意 | 无物理同步意义 | `1.37` | **`0.031`**（近零塌陷） |

工况 B 揭示了一个常见评测盲点：仅报 `LSE-C` 会完全掩盖整条音轨 `-120 ms` 的恒定滞后，线上门禁必须同时核验 $\lvert\hat{\Delta}_{\mathrm{sync}}\rvert$ 落窗与零偏移距离 $d(0)$。

![图 37-14（图 78）：ITU-R BT.1359 统一符号约定下的数字人单帧音超前红线与 SyncNet −120 ms 滞后盲点警示](../figures/fig78_ch17_lipsync_itu_bt1359.png)

*图 37-14（图 78）展示 `TaoAvatar (11.1 ms)`、`LivePortrait (18.0 ms)`、`MuseTalk 1.5 (32.0 ms)` 稳落 `+40 ms` 绿带，而右栏警示高 `LSE-C` 会掩盖 `-120 ms` 恒定滞后。*

> **即学即听 19-A `[Audio Pack v2 打击乐对照]`：精确 `0 ms` 对齐 vs `120 ms` 音画失步（共享增益 `0.7616`，试听前请调低音量）**
>
> 两段 `3.60 s / 16 kHz` 源自 CC0 真实陶鼓单次打击重排，RMS 同为 `-18.0 dBFS`。配合 `omni_lab.py toy 12` 视觉节拍灯（`0.40 / 0.90 / 1.40 / 1.90 / 2.40 / 2.90 s`）辨别 `120 ms`（`+1,920` 采样）滞后：
>
> | 试听音频（Audio Pack v2） | 敲击时间戳序列 | 相对视觉网格偏移 | 盲听与同步诊断 |
> |---|---|---|---|
> | [`av_sync_0ms.wav`](../assets/audio/v2/scenes/av_sync_0ms.wav) | `0.40, 0.90, 1.40, 1.90, 2.40, 2.90 s` | $\Delta_{\mathrm{sync}} = \mathbf{0.0\ \mathrm{ms}}$ | 鼓点与视觉节拍重合，稳落 `[-60, +40] ms` 绿带 |
> | [`av_sync_plus120ms_desync.wav`](../assets/audio/v2/scenes/av_sync_plus120ms_desync.wav) | `0.52, 1.02, 1.52, 2.02, 2.52, 3.02 s` | 延迟 `+120.0 ms`（BT.1359 **`-120.0 ms`**） | 画面先亮、空拍后再出声，超严格窗 `60 ms` |

<a name="sec-61-3-3"></a>

### 61.3.3 双锚点防漂移、`Case-09` 上半场与 `120 ms` 升余弦阻尼

音频驱动数字人按动作桥梁分为三条路线，检索时另须消歧两篇近名工作（空格分隔的 **`Avatar Forcing`** `arXiv:2601.00664` 侧重边听边点头双工临场感；连写的 **`AvatarForcing`** `arXiv:2603.14331` 侧重 1.3B 单卡分钟级零漂移渲染）：

- **路线一 · 3DGS 与隐式关键点**（`TaoAvatar` `arXiv:2503.17032`、`Ditto` `arXiv:2411.19509`、`LivePortrait` `arXiv:2407.03168`）：单卡或头显达 `30～90 FPS`（`11～45 ms`），零漂移但大幅侧转受限（商用须替换非商用人脸检测器）。
- **路线二 · 电影级 2D 扩散 DiT**（`Wan2.2-S2V` `arXiv:2508.18621`、`InfiniteTalk` `arXiv:2508.14033`）：全身手势与质感上限高，属离线或秒级延迟。
- **路线三 · 实时流式扩散**（`Live Avatar` `arXiv:2512.04677` 及上述双近名方案）：借滑窗单步蒸馏与双锚点压低延迟，14B 级实时多依赖多卡集群口径。

流式扩散的头号顽疾是**分钟级身份漂移**：开环自回归每步叠入独立扰动 $\boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I}_D)$，偏移 $\mathbf{e}_t = \mathbf{x}_t - \mathbf{x}_0$ 按 $\sqrt{t}$ 无界发散；而双锚点时间强制每步以拉回强度 $\alpha \in (0, 1)$ 拉回第 0 帧参考原照，将无限时长方差锁死在稳态常数上界（`E19-04`）：

$$
\begin{aligned}
\text{Open-loop AR:} &\quad \mathbf{e}_t = \mathbf{e}_{t-1} + \boldsymbol{\varepsilon}_t \implies \mathrm{RMSE}_{\mathrm{AR}}(t) = \sigma\sqrt{t}, \\
\text{Dual-Anchor:} &\quad \mathbf{e}_t = (1 - \alpha)\,\mathbf{e}_{t-1} + \boldsymbol{\varepsilon}_t \implies
\mathbb{E}\!\left[\frac{1}{D}\|\mathbf{e}_t\|_2^2\right] = \sigma^2\,\frac{1 - (1 - \alpha)^{2t}}{2\alpha - \alpha^2} \;\xrightarrow{t \to \infty}\; \frac{\sigma^2}{2\alpha - \alpha^2}
\end{aligned}
\tag{61-17}
$$

其中 $\mathbf{e}_t \in \mathbb{R}^D$ 为潜状态偏移，$\sigma$ 为单步扰动标准差，$\alpha$ 为参考锚点拉回强度。代入 `25 FPS` 持续 `60 s`（`1,500` 帧）、$\sigma = 0.025$、$\alpha = 0.18$：开环理论漂移飙至 **`0.968`**（实测 `1.005`），双锚点稳态上界仅 **`0.044`**（实测 `0.045`），压降 **`22.2×`**。大角度转身时须按需刷新局部锚点防重影。

![图 37-15（图 164）：60 秒自回归数字人开环漂移方差发散对比双锚点时间强制稳态收敛及三大架构路线延迟-表现力对照](../figures/fig164_ch18_avatar_drift_and_paradigms.png)

*图 37-15（图 164）左栏对比 60 秒开环发散与双锚点稳态锁死（$\alpha = 0.15$ 降 `20.4×`）；右栏对照 3DGS 绿带与 `Hallo3 / Sonic / OmniHuman-1.5` 离线扩散路线。*

#### `Case-09` 上半场：1 秒数字人两路线逐帧对比与四段实听对照

承接 **Case-09** 上半场：系统在 `t = 0～1,000 ms` 播出一句 `1.0 s` 应答（TTS 首包 `140 ms` 到达），按 $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ 逐帧对比“路线 A：2D 像素扩散（`380 ms` 块渲染、不持音直发）”与“路线 B：3DGS / Blendshape 90 Hz（单帧 `11.1 ms`、总渲染 `28 ms`）”：

| 墙钟时刻 | 路线 A：2D 扩散（`380 ms` 渲染，不持音直发） | 路线 B：3DGS / Blendshape 90 Hz（`28 ms` 渲染） | 口型同步判定（$\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$） |
|---:|---|---|---|
| `0 ms` | TTS 开始推理，视频等待首段特征 | 同左，90 Hz 光栅化管线常驻待命 | 尚未出声，基准 PTS 起点 |
| `140 ms` | 音频首包直发扬声器；2D 扩散仍在去噪 | 音频首包就绪，送入 Blendshape 求解 | 路线 A 先出声而面部静止 |
| `168 ms` | 2D 扩散继续去噪（声超前 `+28 ms` 且扩大） | 90 Hz 首帧口型上屏（仅差 `28 ms`） | 路线 B 裸跑 $\Delta_{\mathrm{AV}} = \mathbf{+28\ \mathrm{ms}}$，落 EBU 绿带 |
| `250 ms` | 音频已播 `110 ms`，嘴唇纹丝不动 | 已刷新 `8` 帧（微持音 `28 ms` 后 $\lvert\Delta_{\mathrm{AV}}\rvert \le 5.6\ \mathrm{ms}$） | 路线 A 逼近 BT.1359 上界，路线 B 贴合 |
| `520 ms` | 2D 首块上屏，$\Delta_{\mathrm{AV}} = \mathbf{+380\ \mathrm{ms}}$ | 持续 90 Hz 平滑口型推进，无漂移 | 路线 A 远破 **BT.1359 `+45 ms`**（改憋音则首包 `520 ms`） |
| `1,000 ms` | 尾音收束而画面仍拖尾 `380 ms` | 第 90 帧随尾音同步收口 | 路线 B 兼得 `< 190 ms` 首包与零穿帮 |

除上方 19-A 两段打击乐外，还可收听真实男声口型锚点 [`ch18_avatar_lipsync_anchor.wav`](../codes/chapters/ch18/audio/ch18_avatar_lipsync_anchor.wav) 与滞后 3 帧对照 [`ch18_avatar_desync_lag120ms.wav`](../codes/chapters/ch18/audio/ch18_avatar_desync_lag120ms.wav)（共享增益 `1.1806`，视觉节拍 `0.32 / 0.80 / 1.28 / 1.76 / 2.24 s`）。

#### 全双工打断 `120 ms` 升余弦阻尼防无声空嚼

打断瞬间音频 `< 50 ms` 静音而渲染队列常积压 `4～12` 帧：硬丢队列致下巴抽搐，排空队列留 `320 ms` 无声空嚼。在运动潜空间用 $K = 3$ 帧（`120 ms`）按 $u_k = k/(K+1)$ 施加起止导数归零的 **$C^1$ 升余弦阻尼**（`E19-05`）：

$$\mathbf{m}(t_{\mathrm{int}} + k - 1) = \bigl(1 - w(u_k)\bigr)\,\mathbf{m}_{\mathrm{spk}}(t_{\mathrm{int}} + k - 1) + w(u_k)\,\mathbf{m}_{\mathrm{lst}}(t_{\mathrm{int}} + k - 1), \qquad w(u_k) = \frac{1}{2}\bigl(1 - \cos(\pi u_k)\bigr) \tag{61-18}$$

其中 $t_{\mathrm{int}}$ 为打断帧，$\mathbf{m}_{\mathrm{spk}}, \mathbf{m}_{\mathrm{lst}}$ 为说话与倾听运动潜码，$w(u_k)$ 为升余弦权重。取 $K = 3$ 得权重 `{0.146, 0.500, 0.854}`，张嘴 `0.80` 平滑收口为 `0.68 → 0.40 → 0.12`。`E19-05` 三策略对照如下：

| 打断过渡策略（`25 FPS`，余 8 帧队列） | 无声空嚼时长 | 峰值过渡速度 | 峰值过渡加速度 | 工程诊断 |
|---|---:|---:|---:|---|
| **硬截断（丢弃预渲染帧）** | **`0 ms`** | `0.57` | `0.57` | 下巴瞬时弹回，肉眼可见抽搐 |
| **排空队列（播完 8 帧）** | `320 ms` | 平缓 | 平缓 | 音频已停却继续空嚼近三分之一秒 |
| **`120 ms` 升余弦阻尼（$K=3$）** | **`60 ms` 半衰窗** | **`0.30`**（降 `1.91×`） | **`0.15`**（降 `3.74×`） | 起止速度归零，自然闭口无空嚼 |

同时倾听态改用用户韵律 `200 ms` 因果驱动点头，与短语边界互相关由静态循环的 `-0.015` 跃至 **`0.480`**（大幅转头姿态角改用球面插值 SLERP）。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim16_av_lipsync_estop.html?embed=1" data-sim-title="Sim-16 真核实验室：跨帧率重采样口型锁相与具身语音急停阻尼净空">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-16 真核实验室——跨帧率重采样口型锁相与具身语音急停阻尼净空
      <span class="sim-embed-sub">Tab 1 交互拖动 ITU/EBU 口型提前量；Tab 2 对比 25→90 Hz 重采样与 VoiceGuard 本地急停 vs 动作块阻塞净空包络</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim16_av_lipsync_estop.html" target="_blank" rel="noopener">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **互动剧本（[全屏打开 Sim-16](../assets/readme/lab/sim16_av_lipsync_estop.html) ｜ 联动 [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html)）**：Tab 1 点 `反例 A（+75 ms）` 与 `反例 B（裸发 +250 ms）` 验 PTS 持音；Tab 2 点 `反例 C（云端 + 1.0 s 动作块撞击 50.9 cm）` 对比本地急停 `4.7 cm` 余量。

<a name="sec-61-3-4"></a>

### 61.3.4 `[选读]` 音视感知融合边界：ASD 归属与 AV-ASR 同口型天花板

多人嘈杂现场中，视觉唇动相关得分经 Softmax 与音频 VAD 概率融合（`E19-06`），在三人同框（$p_{\mathrm{vad}}=0.92, c=(0.08, 0.78, 0.14), T_{\mathrm{temp}}=0.18$）下将真说话人归属后验由 `0.307` 提至 **`0.877`**（贡献 **`1.27 bit`** 信息增益）。但在极噪下唇读受制于双唇音 `/p, b, m/` **同口型冲突**：在目标错率 `20%` 处唇读带来 **`+5.36 dB`** 等效增益（`-5 dB` WER 由 `72.0%` 降至 `26.5%`），但 `-15 dB` 仍卡在 **`35.4%`**（逼近 `36%` 物理天花板）；遇口罩或侧脸须回退 §61.1 阵列 DOA 校验。

![图 37-16（19-SVG-1）：三人同框主动说话人检测（ASD）唇动聚焦与双唇音 /p,b,m/ 同视素坍缩对照](../figures/svg/svg_ch19_asd_viseme_fusion.svg)

*图 37-16（19-SVG-1）对照唇动聚焦增益与 `/p, b, m/` 同口型物理错误下限。*

---

<a name="sec-61-4"></a>

## 61.4 实时看屏、Voice-to-GUI 三级门控与具身硬件急停

进入实时看屏与物理机械臂后，跨时钟矛盾转化为视觉 token 成本、不可逆写入权限与物理碰撞净空三道硬门禁。

<a name="sec-61-4-1"></a>

### 61.4.1 实时看屏自适应抽帧节流与 Voice-to-GUI 三级风险门控

直推 `30 FPS` 录屏（每帧 `258` token）每分钟即耗 `464,400` token。无论商用 API 还是开源方案（如 `MiniCPM-o 4.5` `arXiv:2604.27393`、`MoshiVis` `arXiv:2503.15633`，费率见[生态与合规总库](../site/ecosystem.html#tab-pricing)），底层均收敛于**活跃 / 空闲双态自适应抽帧 + 拥塞丢旧保新**。设总时长 $T$、活跃占比 $\rho_{\mathrm{act}}$、活跃/空闲帧率 $f_{\mathrm{act}}, f_{\mathrm{idle}}$ 与单帧 token 数 $N_{\mathrm{tok}}$，则有效帧率、节约比与视觉 token 数为（`E19-07`）：

$$f_{\mathrm{eff}} = \rho_{\mathrm{act}}\,f_{\mathrm{act}} + (1 - \rho_{\mathrm{act}})\,f_{\mathrm{idle}}, \qquad R_{\mathrm{save}} = 1 - \frac{f_{\mathrm{eff}}}{f_{\mathrm{fix}}}, \qquad N_{\mathrm{vis}} = T\,f_{\mathrm{eff}}\,N_{\mathrm{tok}} \tag{61-19}$$

其中 $f_{\mathrm{eff}}$ 为有效帧率，$R_{\mathrm{save}}$ 为相对固定帧率 $f_{\mathrm{fix}}$ 的节约比，$N_{\mathrm{vis}}$ 为总视觉 token 数。1 小时会话（$N_{\mathrm{tok}}=258$）采用 `1.0 / 0.3 FPS` 自适应：纯空闲仅 `0.300 FPS`（`278,640` token，省 `70.0%`）；典型办公（$\rho_{\mathrm{act}}=25\%$）为 **`0.475 FPS`**（`441,180` token），较 `1 FPS` 省 **`52.5%`**、较 `5 FPS` 省 **`90.5%`**；拥塞时须**丢旧保新**防错位点击。

Voice-to-GUI 领域中，`UITron-Speech`（`arXiv:2506.11127`）联合原始语音与截图端到端输出动作以消除 ASR 级联误差；生产编排则恪守**DOM / WAI-ARIA 树优先（`0.2～0.6 s`），自绘画布再回退视觉像素定位（`1.0～2.5 s`）**，并固化**三级风险门控**：

| 操作风险分级 | 典型动作示例 | 语音交互与双因子确认策略 | 中途语音打断处理 |
|---|---|---|---|
| **一级 · 只读查询** | 滚动页面、筛选报表、展开详情 | 后台异步执行并口语简报 | 立即中止查询，无需回滚 |
| **二级 · 可逆草稿修改** | 填写草稿表单、切换标签、暂存草稿 | 边做边播报关键字段，允许改口 | 取消未执行步并逆序补偿还原 |
| **三级 · 不可逆外部写入** | 银行汇款、删除数据库、发送外信 | 硬阻塞，朗读金额/目标并双因子确认 | 确认前随时取消，绝不预提交 |

`E19-08` 四步发票流（DOM `0.45 s` → DOM `0.35 s` → 画布像素回退 `1.40 s` → 不可逆电汇 `0.40 s`）验证：未授权时在 `2.20 s` 自动拦截；获授权总耗时 **`2.60 s`**（单步像素回退占 `53.8%`）；`1.10 s` 插话取消则立刻中止后两步并逆序回滚 `[步 2, 步 1]`。

![图 37-17（图 137）：看屏 Voice-to-GUI 数字确认闸门与智能眼镜功耗对比，以及具身 Audio-VLA 本地检测预算示意（<50 ms）](../figures/fig137_concept_voice_gui_audiovla.png)

*图 37-17（图 137）上下并列数字确认闸门、智能眼镜功耗对比与 `< 50 ms` 具身本地急停旁路。*

<a name="sec-61-4-2"></a>

### 61.4.2 动作块急停盲区、接触声学峰度 `10.4` 与 `Case-09` 下半场

主流具身 VLA 为弥合 `5～10 Hz` 规划与 `1,000 Hz` 伺服鸿沟，一次输出未来 `0.5～2.0 s` 的**动作块（Action Chunking）**开环执行。一旦工人在 `0.2 s` 喊停，等待当前动作块演完叠加云端延迟会令机械臂直接撞穿安全线。

此外，夹爪被遮挡时麦克风充当高频触觉信道：电机发出 `60～800 Hz` 低频嗡鸣，卡扣咬合则产生 `~1 ms` 宽带瞬态冲击并铺展至 `2～8 kHz`。取 `>= 2 kHz` 高频带通可抑嗡 **`37.5 dB`**（`E19-09`）；基于前 `80` 帧静音 MAD（× `1.4826`）算异常分 $z[\ell]$，在 $z \ge 5.5$ 活跃段计算原始四阶峰度 $\kappa_{\mathrm{raw}}$：**瞬态卡扣撞击**持续 `10 ms`、峰度高达 **`10.4`**，而**持续打滑**长达 `445 ms`、峰度仅 **`3.71`**（贴近高斯基准 `3.0`；高速打磨强噪环境须与接触麦及力矩传感器交叉校验）。

破解动作块盲区的唯一出路，是在高层 VLA 外铺设**直连伺服总线的本地硬件急停旁路**（`VoiceGuard`，`arXiv:2611.19984` 托盘初测中位 `210 ms`）。设总反应时间 $t_{\mathrm{react}}$、末端初速 $v_0 \ge 0$ 与制动减速度 $a_{\mathrm{brake}} > 0$，总制动距离 $d_{\mathrm{stop}}$ 与给定净空 $d_{\mathrm{clear}}$ 下的最高安全臂速 $v_{\max}$ 为（`E19-10`，教学模型不替代 ISO/TS 15066 实体认证）：

$$
\begin{aligned}
t_{\mathrm{react}} &= t_{\mathrm{frame}} + t_{\mathrm{det}} + t_{\mathrm{bus}} + t_{\mathrm{llm}} + t_{\mathrm{chunk}}, \qquad
d_{\mathrm{stop}}(v_0) = \underbrace{v_0\,t_{\mathrm{react}}}_{d_{\mathrm{react}}} + \underbrace{\frac{v_0^2}{2\,a_{\mathrm{brake}}}}_{d_{\mathrm{decel}}}, \\
v_{\max} &= a_{\mathrm{brake}}\!\left(\sqrt{t_{\mathrm{react}}^2 + \frac{2\,d_{\mathrm{clear}}}{a_{\mathrm{brake}}}} - t_{\mathrm{react}}\right)
\end{aligned}
\tag{61-20}
$$

其中 $d_{\mathrm{react}}$ 为反应滑行位移，$d_{\mathrm{decel}}$ 为匀减速位移；长延迟下 $v_{\max} \approx d_{\mathrm{clear}}/t_{\mathrm{react}}$，速度被延迟死锁。在 `E19-10` 标定工况下取 $v_0 = 0.35\ \mathrm{m/s}$、$a_{\mathrm{brake}} = 2.5\ \mathrm{m/s^2}$、安全净空 $d_{\mathrm{clear}} = 15.0\ \mathrm{cm}$（机械减速段恒为 `2.45 cm`），三种架构高下立判：

| 急停通信架构方案（`E19-10` 慢速标定） | 总反应时间 $t_{\mathrm{react}}$ | 反应滑行 $d_{\mathrm{react}}$ | 总制动距离 vs `15 cm` 红线 | 最大安全速度 $v_{\max}$ |
|---|---:|---:|---|---:|
| **本地硬件旁路** | **`65 ms`** | `2.28 cm` | **`4.73 cm`**（安全余量 `10.3 cm`） | **`0.719 m/s`** |
| **云端 + 平均半块** | `885 ms` | `30.98 cm` | **`33.43 cm`**（冲出红线 `18.4 cm`） | `0.163 m/s` |
| **云端 + 满动作块** | **`1,385 ms`** | `48.48 cm` | **`50.93 cm`**（冲出红线 `35.9 cm`） | **`0.107 m/s`**（降 `6.7×`） |

`SocialVLA`（`arXiv:2610.02360`）进一步在停止词说完前，累加惊呼 $g$、退缩 $v$ 与口头停止 $s$ 三路净对数似然比（`E19-11`）：

$$\mathrm{LLR}_{\mathrm{fused}}(t) = \sum_{c \in \{g, v, s\}} \left(\ln\frac{p_c(t)}{1 - p_c(t)} - \ln\frac{\pi_0}{1 - \pi_0}\right) \ge \theta_{\mathrm{hold}} \tag{61-21}$$

其中 $p_g, p_v, p_s$ 为三路概率，$\pi_0 = 0.05$ 为先验（先验对数几率 `-2.94`），$\theta_{\mathrm{hold}} = 3.5\ \mathrm{nat}$ 为门限。`E19-11`（`25 FPS`）逐帧融合对照如下：

| 关键帧与时刻 | 各通道概率 $(p_g, p_v, p_s)$ | 净证据分 $(\mathrm{LLR}_g, \mathrm{LLR}_v, \mathrm{LLR}_s)$ | 融合总分 vs 门限 `3.5` |
|---|---|---|---|
| 第 5 帧（`200 ms`） | `(0.42, 0.05, 0.05)` | `(2.62, 0.00, 0.00)` | `2.62 < 3.5`（暂不触发） |
| **第 6 帧（`240 ms`）** | `(0.68, 0.35, 0.05)` | `(3.70, 2.33, 0.00)` | **`6.02 >= 3.5`**（多模态提前急停） |
| 第 14 帧（`560 ms`） | `(0.05, 0.05, 0.88)` | `(0.00, 0.00, 4.94)` | **`4.94 >= 3.5`**（纯口头至此触发） |

惊呼与退缩协同于 `240 ms` 触发，较纯口头停止（`560 ms`）抢出 **`320 ms`**，在 `0.35 m/s` 下省下 **`11.2 cm`** 滑行净空。

![图 37-18（19-SVG-2）：跨帧率 25→90 Hz 重采样与具身语音急停阻尼净空轨迹](../figures/svg/svg_ch19_av_sync_estop.svg)

![图 37-19（图 79）：具身 Audio-VLA >2 kHz 接触微瞬态检测（峰度 κ=10.37）及 65 ms 本地制动运动学包络](../figures/fig79_ch17_audiovla_multiclock_control.png)

*图 37-18（19-SVG-2）与图 37-19（图 79）印证 `> 2 kHz` 峰度 `10.37` 撞击检出，以及 `65 ms / 4.73 cm` 本地急停、满动作块 `50.93 cm` 与提前 `320 ms` 净空对比。*

> **即学即听 19-B `[Audio Pack v2 车间急停]`：强工业底噪下的紧迫语音急停口令（试听前请调低音量）**
>
> 该 `2.60 s / 16 kHz` 音频由离线合成急停口令（“停！立刻停止！”，`controlled_tts_demo`）叠加 CWRU `135.mat` 真实外圈故障轴承噪声按 `+3.0 dB` 活跃 SNR 混制（增益 `1.058`，RMS `-18.3 dBFS`）：
>
> | 试听音频（Audio Pack v2） | 起音与信噪比 | 听音要点与边界提示 |
> |---|---|---|
> | [`estop_urgent_zh.wav`](../assets/audio/v2/scenes/estop_urgent_zh.wav) | `0.45 s` 起音，`+3.0 dB` SNR（CWRU 故障轴承背景） | 亲耳体验强金属冲击噪声下的急停口令掩蔽环境（仅作情景体验，不测定实体停机时长） |

#### `Case-09` 下半场：`1,500 ms` 机械臂急停时间线与三段实听对照

将 **Case-09** 推向高速巡航：机械臂以 $v_0 = \mathbf{1.0\ \mathrm{m/s}}$ 逼近操作员，$a_{\mathrm{brake}} = \mathbf{2.0\ \mathrm{m/s^2}}$，安全红线 **`40.0 cm`**，固定机械匀减速段 $d_{\mathrm{decel}} = 1.0^2/4.0 = \mathbf{25.0\ \mathrm{cm}}$（耗时 `500 ms`）。下表对照方案 A（本地旁路 `35 ms` 触发）与方案 B（云端加动作块 `730 ms` 触发），与上文 `E19-10` 慢速标定（`65 ms / 4.73 cm` vs `50.93 cm`）互证：

| 时刻区间 | 方案 A：本地硬件急停旁路（`35 ms` 触发） | 方案 B：云端 LLM + 动作块阻塞（`730 ms` 触发） | 安全净空判定（红线 `40.0 cm`） |
|---|---|---|---|
| `0 ms` | 工人喊“停！”起音，臂速 `1.0 m/s` | 同左，开始音频切片上传云端 | 距人 `40.0 cm` |
| `0 → 35 ms` | 本地检测 + 硬总线中断触发，滑行 `3.5 cm` | 音频仍在上传，滑行 `3.5 cm` | 方案 A 满载制动，余 `36.5 cm` |
| `35 → 400 ms` | 匀减速持续减速，累计位移 `26.7 cm` | 云端与动作块未完，以 `1.0 m/s` 冲出 **`40.0 cm`** | **方案 B 于 `400 ms` 撞穿红线** |
| `400 → 535 ms` | 减速完成（`25.0 cm`），在 **`28.5 cm`** 刹停 | 继续失控前冲，位移达 `53.5 cm` | **方案 A 稳留 `11.5 cm` 净空** |
| `535 → 730 ms` | 抱闸锁定等待人工复位 | `730 ms` 迟到指令下达，反应滑行已 **`73.0 cm`** | 方案 B 反应段即越线 `33.0 cm` |
| `730 → 1,500 ms` | 全程锁定安全静止 | `1,230 ms` 停在 **`98.0 cm`**（越线 `58.0 cm`） | 安全回路不可串联云端与动作块 |

配合三段实听建立完整直觉：除 `estop_urgent_zh.wav` 外，可听 [`ch18_robot_contact_slip_impact.wav`](../codes/chapters/ch18/audio/ch18_robot_contact_slip_impact.wav)（增益 `1.3056`，辨 `0.80 s` 撞击与 `1.55–2.00 s` 打滑，高频带通抑嗡 `85.0 dB`）与车间急停口令 [`ch18_voiceguard_estop_workshop.wav`](../codes/chapters/ch18/audio/ch18_voiceguard_estop_workshop.wav)（`1.20–1.56 s`、`+3.0 dB` SNR）。

<a name="sec-61-4-3"></a>

### 61.4.3 智能眼镜端云门控预算与三线统一验收门槛

智能眼镜（电池 `770 mWh`）受皮肤温升（`41～43°C` 对应持续功耗 `<= 800 mW`）硬约束：全时推流功耗高达 **`1,655 mW`**、续航仅 **`27.9 min`**；前置本地低功耗唤醒与帧变更门控将云端占空比压至 **`8%`** 后，平均功耗回落至 **`321 mW`**，续航拉长 **`5.16×`** 至 **`143.9 min`**（图 37-17a，`E19-12`）。可穿戴与具身联调须过三线门槛：数字人口型稳落 `-60～+40 ms`（不单凭 `LSE-C`）；高危 GUI 操作全经双因子口语确认且支持逆序回滚；具身急停彻底绕开云端与动作块并实测停机净空。

---

<a name="sec-61-5"></a>

## 61.5 跨界选型失效总表与章尾配套习题

<a name="sec-61-5-1"></a>

### 61.5.1 六大空间与具身场景硬约束选型与失效边界总表

| 部署场景与硬件约束 | 核心预算 / 红线 | 推荐接口栈与架构要点 | 一句话可证伪失效边界与补救 |
|---|---|---|---|
| **1. 开放式助听器 / 耳机**<br>双耳 2～4 麦，通气耳道 | `2.0 ms`（`≤ 5 ms`） | 非对称 STFT + 共享双耳掩码（慢理解放旁路） | `12 ms` 造 `44` 坑铁罐染色；分耳掩码致 `5.24 dB` ILD 畸变 |
| **2. 远场会议室 / FOA**<br>4～8 麦同源同步阵 | `10～30 ms` 前端 | 相干 PCM 域 AEC $\to$ WPE $\to$ MVDR / Spatial AuT | 先独立编码 `60°` 跌 `14.7 dB`，`90°` 造 `59.5%` 伪扩散度 |
| **3. 超轻单麦智能眼镜**<br>1 麦 + `770 mWh` 电池 | `>= 16 kHz`、`<= 800 mW` | `SING` 非对称微腔 + 端侧 `8%` 唤醒门控（`143.9 min`） | `8 kHz` 窄带抹凹口；全时推流 `1,655 mW` 仅撑 `27.9 min` |
| **4. 手机免提与语料清洗**<br>1～2 麦或云端多卡 | `<= 32 ms` / 高吞吐 | AEC + `MeanFlowSE`/`LLaSE-G1` + OA / `Miipher-2` | 激进谱减借 OPD 升 WER，`SELM` `-5 dB` 幻觉 `48.2%`；强串扰用 TSE/PSE |
| **5. 实时音频驱动数字人**<br>`24 kHz` + `25～90 FPS` | EBU `[-60, +40] ms` | 3DGS 90 Hz 或双锚点流式扩散 + PTS 持音 + `120 ms` 阻尼 | 裸发破 `+45 ms`；开环 60 s 溶脸；单报 `LSE-C` 掩盖 `-120 ms` 滞后 |
| **6. 看屏 GUI 与具身机械臂**<br>`0.3–1 FPS` / `1 kHz` 伺服 | 三级门控 / `< 50 ms` | `1.0/0.3 FPS` 丢旧保新 + DOM 优先 + 本地硬件急停旁路 | 云端加满动作块制动冲至 `50.93 cm`（高速 `98.0 cm`）撞穿净空 |

<a name="sec-61-5-2"></a>

### 61.5.2 本章核心练习题干（`E37-01`～`E37-11`，共 11 题）

> 本章 **11 道零 GPU 核心题（`E37-01`～`E37-11`）** 完整解析与校验脚本收口于卷十独立习题册 [`ex37_elective-spatial-arrays-avatars-embodied.md`](../exercises/ex37_elective-spatial-arrays-avatars-embodied.md#e37-01) 与系统设计大题 [`CAP-16`](../exercises/capstones.md#cap-16)（兼容 `omni_lab.py check ch18` / `check ch19`）；实操可执行 `omni_lab.py toy 11` / `toy 12` 及 `codes/kernels/g40_gcc_phat_mvdr_foa.py`。

<a id="q-e37-01"></a>

1. **`E37-01`（`G40` GCC-PHAT 互谱符号与 $k_{\mathrm{lag}}$）**：对 $x_2[n] = x_1[n - 2]$ 按式 `(37-2)` 比较互谱 $X_2 X_1^*$ 与 $X_1 X_2^*$ 的相关峰落点，运行 `g40_gcc_phat_mvdr_foa.py` 核对 `gcc_phat_k_lag = +2`，说明为何此处不可裸用流时间 $\tau$。

<a id="q-e37-02"></a>

2. **`E37-02`（2 麦半波长 MVDR 与相位破坏律）**：按式 `(37-3)` 推导 $\mathbf{a}_s = [1, 1]^\top, \mathbf{a}_i = [1, -1]^\top$ 的权重 $\mathbf{w}_{\mathrm{MVDR}} = [0.5, 0.5]^\top$ 并验算无失真与零陷；再按式 `(37-1)` 求 $\sigma_\phi = 60^\circ$ 的相干保留率与漏能比，阐明“先阵列、后编码”物理律。

<a id="q-e37-03"></a>

3. **`E37-03`（AmbiX FOA `SO(3)` 旋转守恒与声强等变）**：基于式 `(37-4)` 证明任意 $\mathbf{R}\in\mathrm{SO}(3)$ 下全向声压 $W_{\mathrm{FOA}}$ 不变、逐帧能量守恒及主动声强等变 $\mathbf{I}'_{\mathrm{xyz}} = \mathbf{R}\mathbf{I}_{\mathrm{xyz}}$，并核对 `G40` 误差（`< 1e-12`）。

<a id="q-e37-04"></a>

4. **`E37-04`（OPD 分解与观测回混 OA）**：按式 `(37-5)`–`(37-6)` 复算 §61.2.1 三维手算例在 $\alpha = 1.0$ 与 `0.5` 下的 SDR、$\mathrm{SAR}_{\mathrm{tgt}}$ 与 `AB-SDR`，说明竞争人声场景为何 OA 失效而须转 TSE/PSE。

<a id="q-e37-05"></a>

5. **`E37-05`（低 SNR 音素幻觉、URGENT 与四层许可）**：对比 `-5 dB` 下判别式、`SELM`（`48.2%`）与 `LLaSE-G1`（`15.1%`）取舍，解释 SI-SDR 与 MOS 负相关（`-0.49`），指出商用部署 `LLaSE-G1` 须核查哪一层权重许可。

<a id="q-e37-06"></a>

6. **`E37-06`（前后混淆锥、FOA 伪扩散度与 `SING` 宽带）**：按式 `(37-7)` 算 $+45^\circ$ 与 $+135^\circ$ 的 $\tau_{\mathrm{ITD}}$；按式 `(37-9)` 证 $\sigma_\phi = 90^\circ$ 时 $\psi_{\mathrm{art}} = 1 - 4/\pi^2 \approx 0.595$；按式 `(37-10)` 说明蓝牙 `8 kHz` 为何致 `SING` 失效。

<a id="q-e37-07"></a>

7. **`E37-07`（助听器 `≤ 5 ms` 延迟墙与共享双耳掩码）**：按式 `(37-11)` 求 `2 ms` 与 `12 ms` 的 `[300, 4000] Hz` 凹口数并跑 `toy11_spatial_comb_se.py --verify`；按式 `(37-12)` 对比 `(0.6, 0.6)` 共享掩码与 `(0.9, 0.3)` 分耳掩码的 ILD 畸变。

<a id="q-e37-08"></a>

8. **`E37-08`（晶振漂移、重采样与共享 PTS 锁相）**：按式 `(37-13)`–`(37-14)` 算 `+100 ppm` 一小时漂移、手算 `[0.2, 0.8, 0.2]` 在 `60 ms` 的 ZOH/FOH/线性输出，并复算 `E19-01` 最优持音 `250.0 ms` 与总首包 `405.0 ms`。

<a id="q-e37-09"></a>

9. **`E37-09`（SyncNet 盲点、双锚点漂移与升余弦阻尼）**：按式 `(37-16)` 复算 `-120.5 ms` 并解释高 `LSE-C` 盲点；按式 `(37-17)` 对比 60 s 开环与 $\alpha = 0.18$ 稳态漂移；按式 `(37-18)` 算 $K = 3$ 阻尼收口三帧值。

<a id="q-e37-10"></a>

10. **`E37-10`（自适应抽帧节流与 Voice-to-GUI 三级门控）**：按式 `(37-19)` 算 `1.0 / 0.3 FPS` 在 `25%` 活跃下 1 小时的 $f_{\mathrm{eff}}$、token 数与节约比；结合四步发票流设计三级确认与逆序补偿回滚状态机。

<a id="q-e37-11"></a>

11. **`E37-11`（`Case-09` 机械臂急停与眼镜热预算）**：按式 `(37-20)` 复算 `E19-10`（`65 ms / 4.73 cm` vs `50.93 cm`）与 `Case-09` 高速工况（`35 ms / 28.5 cm` vs `730 ms` 于 `400 ms` 撞穿红线），并结合式 `(37-21)` 与 `770 mWh` 眼镜预算提炼端侧常驻门控原则。

---

## 延伸阅读与核心文献

1. **姊妹书、SE–ASR 衔接与低延迟助听器**：姊妹书《麦克风阵列信号处理》第 4～9、14、15、18 章；Iwamoto et al. (2022), *OPD* (`arXiv:2201.06685`); Ochiai et al. (2024), *AB-SDR* (`arXiv:2404.14860`); Wu & Braun (2024), *Ultra-Low Latency SE* (`arXiv:2409.10358`); Semantic Hearing (`arXiv:2311.00320`).
2. **生成式语音增强、单步流匹配与空间音频大模型**：SELM (`arXiv:2312.09747`); LLaSE-G1 (`arXiv:2503.00493`); Miipher-2 (`arXiv:2505.04457`); MeanFlowSE (`arXiv:2509.23299`); URGENT Challenges (`arXiv:2506.01611`, `arXiv:2601.13531`); Spatial-AST (`arXiv:2402.01591`); ELSA (`arXiv:2409.11369`); SING (`arXiv:2504.08907`); DCASE 2025 Stereo SELD (`arXiv:2507.12042`); MiDashengLM-Spatial (`arXiv:2610.11156`).
3. **音画同步、实时数字人、看屏 GUI 与具身安全急停**：ITU-R Recommendation BT.1359-1 (1998); EBU Recommendation R37 (2007); Wav2Lip (`arXiv:2008.10010`); LivePortrait (`arXiv:2407.03168`); Ditto (`arXiv:2411.19509`); TaoAvatar (`arXiv:2503.17032`); InfiniteTalk (`arXiv:2508.14033`); Wan2.2-S2V (`arXiv:2508.18621`); Live Avatar (`arXiv:2512.04677`); Avatar Forcing (`arXiv:2601.00664`); AvatarForcing (`arXiv:2603.14331`); MoshiVis (`arXiv:2503.15633`); UITron-Speech (`arXiv:2506.11127`); MiniCPM-o 4.5 (`arXiv:2604.27393`); SocialVLA (`arXiv:2610.02360`); VoiceGuard (`arXiv:2611.19984`).
