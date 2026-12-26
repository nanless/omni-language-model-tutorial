# 配套习题册 · 第 0 章 · 声音信号、信息论与序列注意力按需基石

🌐 **简体中文** ｜ [English](../exercises_en/ex00_math-foundations.md)

> 本文档为 [第 0 章 · 声音信号、信息论与序列注意力按需基石](../chapters/00_math-foundations.md) 的独立配套习题与零 GPU 分层解析（共 **8** 道题：E00-01 ～ E00-08）。在 2.0 三卷结构中，全部章末练习已与主干正文物理分离，正文聚焦原理与直觉，本册统一归入《卷三：习题解析、微玩具与速查手册》。
>
> - **返回主干正文**：[第 0 章 · 声音信号、信息论与序列注意力按需基石](../chapters/00_math-foundations.md)
> - **一键核验填空**：`.venv/bin/python scripts/omni_lab.py check ch00`
> - **运行全章实验核**：`.venv/bin/python scripts/omni_lab.py run ch00 --list`

---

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

- **帧移 160 点**：内部区间 $400\le n<1280$ 的平方窗和最小值为 `0.856762746`、最大值为 `1.018237254`，满足 NOLA，数值重建误差为零（机器精度级）。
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
> - **下一章怎么读**：带好这三把数学尺子进入[第 1 章（从波形到全模态智能）](../chapters/01_problem-definition.md)，用一句话看懂五类语音系统，算清 6,000 倍速率鸿沟、六大架构范式与“语音税”。
