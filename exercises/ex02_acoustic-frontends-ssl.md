# 配套习题册 · 第 2 章 · 听觉前端、自监督编码器与跨模态投影

🌐 **简体中文** ｜ [English](../exercises_en/ex02_acoustic-frontends-ssl.md)

> 本文档为 [第 2 章 · 听觉前端、自监督编码器与跨模态投影](../chapters/02_acoustic-frontends-ssl.md) 的独立配套习题与零 GPU 分层解析（共 **16** 道题：E02-01 ～ E02-16）。在 2.0 三卷结构中，全部章末练习已与主干正文物理分离，正文聚焦原理与直觉，本册统一归入《卷三：习题解析、微玩具与速查手册》。
>
> - **返回主干正文**：[第 2 章 · 听觉前端、自监督编码器与跨模态投影](../chapters/02_acoustic-frontends-ssl.md)
> - **一键核验填空**：`.venv/bin/python scripts/omni_lab.py check ch02`
> - **运行全章实验核**：`.venv/bin/python scripts/omni_lab.py run ch02 --list`

---

### 2.5.3 本章 16 道零 GPU 练习：5 道核心必做 + 11 道分阶拓展（`E02-01` ～ `E02-16`）

在仓库根目录推荐优先用统一语义入口 `scripts/omni_lab.py` 逐题运行并查看分步追踪（`--trace`），约 `0.2 s` 即可在纯 CPU 上复现全部 16 道确定性实验（算法核位于 `codes/chapters/ch02/core/`）：

```bash
.venv/bin/python scripts/omni_lab.py run ch02 --list
.venv/bin/python scripts/omni_lab.py run E02-05 --trace
.venv/bin/python -m codes.chapters.ch02.examples.generate_ch02_audio --check
```

以下先列出覆盖全章四阶主线的 **5 道核心必做题**，其余 11 道分阶练习与参考答案收入紧随其后的折叠抽屉（全部 16 个锚点与数值完整保留）。

<a id="e02-01"></a>

#### E02-01（核心 1）：128 通道 HTK/Slaney 梅尔滤波器组空带陷阱（`N_fft=256/400/512`）与 `N_fft=1024` 修复

**题目**：设 $B_{\mathrm{mel}} = 128$、$f_s = 16\ \mathrm{kHz}$、通带 $[0, 8{,}000]\ \mathrm{Hz}$。依据式 `(2-1)` 与 `(2-2)` 求：（1）HTK 与 Slaney 第 0 号三角滤波器完整底宽 $W_0 = f_2 - f_0$；（2）$N_{\mathrm{fft}} \in \{256, 400, 512\}$（$\Delta f \in \{62.5, 40.0, 31.25\}\ \mathrm{Hz}$）下两套标度各自的全零空带数；（3）零填充至 $N_{\mathrm{fft}} = 1{,}024$ 后的空带数与平坦白噪声顶/底 $1/4$ 通道均值比。

<details><summary>提示</summary>

第 $b$ 带非空当且仅当存在整数 $k$ 满足 $f_b < k\Delta f < f_{b+2}$。HTK 在 `8,000 Hz` 为 `2840.0237 mel`（首步 `13.8088 Hz`），Slaney 在 `1 kHz` 以下线性步长恒为 `23.3828 Hz`。

</details>
<details><summary>关键一步</summary>

第 0 号三角完整底宽：HTK 为 $W_{\mathrm{HTK},0} = \mathbf{27.8901\ \mathrm{Hz}}$，Slaney 为 $W_{\mathrm{Slaney},0} = 2 \times 23.3828 = \mathbf{46.7655\ \mathrm{Hz}}$。

</details>
<details><summary>最终答案</summary>

按 `N_fft = 256 / 400 / 512 / 1024` 排列，HTK 空带数为 **`14 / 4 / 1 / 0`**，Slaney 为 **`13 / 0 / 0 / 0`**。零填充至 `1024` 点（$\Delta f = \mathbf{15.625\ \mathrm{Hz}}$）后空带全归零；白噪声顶/底 $1/4$ 均值比 Slaney 为 **`1.001×`**，HTK 为 **`6.525×`**。

</details>

<a id="e02-05"></a>

#### E02-05（核心 2）：Qwen3.5-Omni AuT 四级二维梅尔卷积 $16\times$ 下采样与波形感受野

**题目**：超低帧率听觉前端（Qwen3.5/3.8-Omni AuT `6.25 Hz` 档）在 `100 Hz` 梅尔谱（`16 kHz` PCM，$N_{\mathrm{win}}=400, H=160$）上串联 **4 层居中二维卷积 `Conv2D(k=(3,3), s=(2,2), d=(1,1))`**。按式 `(2-5)` 计算：（1）累积步幅 $S_4$、输出帧率与帧移毫秒数；（2）梅尔双轴感受野 $(R_{4,t}, R_{4,f})$；（3）折合原始波形采样点数 $R_{\mathrm{wav}}$、毫秒数与相邻输出 token 重叠时长。

<details><summary>提示</summary>

前缀步幅依次为 $1, 2, 4, 8$；换算波形视野必须用 $R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)H$，不要漏加首帧多出的 `240` 点（`15 ms`）。

</details>
<details><summary>关键一步</summary>

$S_4 = 2^4 = \mathbf{16} \Rightarrow \mathbf{6.25\ \mathrm{Hz}}$（步移 **`160.0 ms`** = `2,560` 点）；双轴感受野 $R_{4,t} = R_{4,f} = 1 + 2(1+2+4+8) = \mathbf{31}$。

</details>
<details><summary>最终答案</summary>

原始波形感受野 $R_{\mathrm{wav}} = 400 + 30 \times 160 = \mathbf{5{,}200}$ 点（**`325.0 ms`**）；相邻 `6.25 Hz` 输出 token 视野重叠 $325.0 - 160.0 = \mathbf{165.0\ \mathrm{ms}}$。

</details>

<a id="e02-10"></a>

#### E02-10（核心 3）：wav2vec 2.0 掩码对比 InfoNCE 与正交退化极限

**题目**：依据第 2 章 §2.3.2 的 wav2vec 2.0 在线对比 InfoNCE 损失 $\mathcal{L}_m = -\ln\frac{\exp(\mathrm{sim}(\mathbf{c}_t,\mathbf{q}_t)/\kappa)}{\exp(\mathrm{sim}(\mathbf{c}_t,\mathbf{q}_t)/\kappa)+\sum_{j=1}^{N_{\mathrm{neg}}}\exp(\mathrm{sim}(\mathbf{c}_t,\tilde{\mathbf{q}}_j)/\kappa)}$，设负样本数 $N_{\mathrm{neg}} = 3$、温度 $\kappa = 0.1$。手算以下两构型的损失值（`nats`）：（1）上下文与正例余弦 `1.0`、与 3 个负例均为 `0.0`；（2）上下文与正负例全正交，验证其与 $\ln(1 + N_{\mathrm{neg}})$ 的偏差。

<details><summary>提示</summary>

余弦相似度先除以 $\kappa = 0.1$ 再代入 Softmax 负对数似然，单位为自然对数 `nats`。

</details>
<details><summary>关键一步</summary>

完全对齐时 logits 为 `(10, 0, 0, 0)`，损失 $\ln(1 + 3e^{-10}) \approx \mathbf{0.000136\ \mathrm{nats}}$。

</details>
<details><summary>最终答案</summary>

全正交退化极限严格等于 $\ln 4 \approx \mathbf{1.386294\ \mathrm{nats}}$，与理论式偏差严格为 **`0.0`**。

</details>

<a id="e02-14"></a>

#### E02-14（核心 4）：CIF 自适应静音跳过与权重精确守恒验证

**题目**：给定 $T' = 10$ 帧权重序列 $\boldsymbol{\alpha} = [0.05, 0.05, 0.05, 0.40, 0.50, 0.30, 0.05, 0.05, 0.60, 0.70]$，阈值 $\beta_{\mathrm{cif}} = 1.0$。按式 `(2-14)` 逐帧手算累积水位 $a$，求总权重、发射 token 数、触发帧下标、尾部残余权重与守恒误差。

<details><summary>提示</summary>

每次越过 `1.0` 时把超出部分 $\alpha_{t,2} = a + \alpha_t - 1.0$ 结转入下一轮，扫描完毕用 $\tilde{L}\cdot 1.0 + a_{\mathrm{rem}} = \sum \alpha_t$ 验算。

</details>
<details><summary>关键一步</summary>

前 3 帧静音累加 `0.15`；`t = 4` 达 `1.05` 首次发放（结转 `0.05`）；`t = 5～7` 累至 `0.45`；`t = 8` 达 `1.05` 第二次发放（结转 `0.05`）；末帧 `t = 9` 残余 **`0.75`**。

</details>
<details><summary>最终答案</summary>

总权重 **`2.75`**，发射 **$\tilde{L} = 2$** 个 token（索引 **`[4, 8]`**），尾部残余 **`0.75`**，$2 \times 1.0 + 0.75 = 2.75$，守恒误差 **`0.0`**。

</details>

<a id="e02-16"></a>

#### E02-16（核心 5）：全章综合——10 分钟音频下五类适配器的算力与 KV 缓存总账

**题目**：`10 min`（`600 s`）语音经 `50 Hz` 编码器输出原始帧流，配 $L_{\mathrm{txt}} = 128$ 文本 token 进入 32 层、$H_{\mathrm{kv}}=8$、$d_h=128$、FP16（单 token `128 KiB = 0.125 MiB`）主干。按式 `(2-16)` 核算原始 `50 Hz`、`4×` MLP（`12.5 Hz`）、窗口 Q-Former（`W=17, N_q=1`）及门控交叉注意力（`12.5 Hz` 外置）的音频 token 数、注意力缩减比与自注意力 KV 显存（`MiB`）。

<details><summary>提示</summary>

外置交叉注意力模式下，主干自注意力仅包含 $L_{\mathrm{txt}}=128$ 文本 token，音频 `7,500` 帧只参与交叉项 $L_{\mathrm{txt}} T_a$。

</details>
<details><summary>关键一步</summary>

无压缩 `50 Hz` 基线：`30,000` 音频 token、总长 `30,128`、注意力配对 **`9.08 × 10⁸`**、KV **`3,766.0 MiB`**；`4×` MLP：`7,500` 音频 token、配对 **`5.82 × 10⁷`**（缩减 **`15.6×`**）、KV **`953.5 MiB`**。

</details>
<details><summary>最终答案</summary>

窗口 Q-Former 仅保留 $\lceil 30{,}000/17 \rceil = \mathbf{1{,}765}$ token（缩减 **`253.3×`**，KV **`236.6 MiB`**）；门控交叉注意力仅需 `976,384` 次配对（缩减 **`929.7×`**），主干自注意力 KV 锁定为 **`16.0 MiB`**。

</details>

<details>
<summary>拓展练习：其余 11 道分阶实验与参考解答（E02-02～04、E02-06～09、E02-11～13、E02-15）</summary>

<a id="e02-02"></a>

#### E02-02：STFT 汉宁窗 WOLA 完美重建与频率分辨率网格

**题目**：在 $f_s = 16\ \mathrm{kHz}$ 下生成 80 帧浊音元音轨迹（总长 $N = 13{,}040$ 点），用 $N_{\mathrm{fft}}=400, H=160$ 周期 Hann 窗做 STFT 与 WOLA 逆变换（[第 0 章式 0-7～0-8](../chapters/00_math-foundations.md#sec-0-2-1)）。求复谱形状、内部区 `[400, N-400)` 最大重建误差及 $N_{\mathrm{fft}} \in \{256, 512, 1024\}$ 的频点间隔 $\Delta f$。

<details><summary>提示与参考答案</summary>

非负频点数 $400/2+1 = 201$，故复谱形状 **`201 × 80`**；内部区逐点窗平方和归一化误差为零（机器精度级）；$\Delta f = f_s / N_{\mathrm{fft}}$ 依次为 **`62.50 Hz`**、**`31.25 Hz`** 与 **`15.625 Hz`**（脚本格式化输出 `15.62 Hz`）。

</details>

<a id="e02-03"></a>

#### E02-03：正交 DCT-II 矩阵与 39 维 MFCC 协方差去相关验证

**题目**：在 `E02-02` 的 80 帧语音上提取 40 频带对数梅尔谱，构造 $40 \times 40$ 正交 DCT-II 矩阵并拼接前 13 维静态倒谱及 $\Delta, \Delta^2$（$W_\Delta = 2$）得 39 维 MFCC。核验正交误差、矩阵形状与非对角协方差范数比 $\rho_{\mathrm{off}}$ 变化。

<details><summary>提示与参考答案</summary>

正交误差 $\max|\mathbf{C}\mathbf{C}^\top - \mathbf{I}_{40}|$ 达机器精度级，MFCC 形状 **`39 × 80`**；非对角协方差范数比由 **`0.9225`** 降至 **`0.7821`**（弗罗贝尼乌斯范数严格守恒）。

</details>

<a id="e02-04"></a>

#### E02-04：帧能量、自相关基频追踪与 40/8 通道梅尔反演探针

**题目**：在 `16 kHz`、`0.815 s` 四元音浊音信号（$f_0(t)=150+25\sin(2\pi\cdot 1.2 t)\ \mathrm{Hz}$）上运行三项探针：帧 RMS 能量（$N_{\mathrm{win}}=400, H=160$）、自相关加抛物线插值基频估计（$N_{\mathrm{win}}=512$），以及 40/8 通道梅尔伪逆配 16 轮 Griffin-Lim 对数谱距离（LSD）。

<details><summary>提示与参考答案</summary>

平均帧 RMS 能量 **`-12.56 dB`**；浊音占比 **`1.0`**，抛物线插值 $f_0$ 平均绝对误差 **`0.092 Hz`**；40 通道反演 LSD **`26.428 dB`**，压至 8 通道恶化为 **`47.777 dB`**（退化 `+21.35 dB`）。

</details>

<a id="e02-06"></a>

#### E02-06：Whisper 编码器与 SenseVoice LFR 前端的帧率及波形视野对比

**题目**：两者均输入 `100 Hz` 80 维梅尔/Fbank 谱（$N_{\mathrm{win}}=400, H=160, f_s=16\ \mathrm{kHz}$）。Whisper 为两层居中卷积 `[(3,1,1),(3,2,1)]`；SenseVoice 为 LFR（$m=7, n=6$）。按式 `(2-5)` 求输出帧率、帧移、波形感受野时长及 LFR 拼接通道维。

<details><summary>提示与参考答案</summary>

**Whisper**：`50.0 Hz`（`20.0 ms`），$R_{\mathrm{mel}}=5$ 帧，波形感受野 **`1,040` 点（`65.0 ms`）**。**SenseVoice LFR**：`16.67 Hz`（`60.0 ms`），$R_{\mathrm{mel}}=7$ 帧，波形感受野 **`1,360` 点（`85.0 ms`）**，拼接通道维 $7 \times 80 = \mathbf{560}$。

</details>

<a id="e02-07"></a>

#### E02-07：Qwen3-Omni AuT 二维下采样 vs. Voxtral Realtime 严格因果前端

**题目**：两者均输入 `100 Hz` 梅尔谱并以 `12.5 Hz` 对接主干。AuT 用 3 层居中 `Conv2D(k=(3,3), s=(2,2))`；Voxtral Realtime 入口用 2 层因果 Stem `[(3,1,1),(3,2,1)]` 降至 `50 Hz`，经 32 层 `15.0 s` 因果滑窗注意力后出口 `4×` 帧拼接至 `12.5 Hz`。按式 `(2-4)`～`(2-5)` 求双轴视野、局部波形视野与卷积前瞻。

<details><summary>提示与参考答案</summary>

**Qwen3-Omni AuT**：`12.5 Hz`，双轴梅尔感受野均为 **`15`**，折合波形 **`2,640` 点（`165.0 ms`）**。**Voxtral Realtime**：入口因果 Stem 降为 `50 Hz`，$R_{\mathrm{mel}} = \mathbf{5}$ 帧，局部波形感受野 **`1,040` 点（`65.0 ms`）**，卷积前瞻严格 **`0.0 ms`**；出口 `4×` 帧拼接输出 **`12.5 Hz`（`80.0 ms` 步长）**。

</details>

<a id="e02-08"></a>

#### E02-08：因果与居中填充的输入区间差异及朴素时间下采样失真

**题目**：（1）对三层一维卷积链 `[(3,2,1)]×3`（$S_3=8, R_3=15$），按式 `(2-4)` 求严格因果与居中填充在 $t=2$ 的精确输入闭区间与右前瞻帧数；（2）在 `E02-02` 的 80 帧幅度谱上做朴素分段均值降至 `50 Hz` 与 `12.5 Hz` 再还原，求相对弗罗贝尼乌斯幅度误差。

<details><summary>提示与参考答案</summary>

严格因果（$P_3=14$）前瞻 **`0` 帧**、区间 **`[2, 16]`**；居中（$P_3=7$）前瞻 **`7` 帧**、区间 **`[9, 23]`**。朴素平均降至 `50 Hz` 相对误差 **`0.1196`**，降至 `12.5 Hz` 暴涨至 **`0.3570`**。

</details>

<a id="e02-09"></a>

#### E02-09：确定性 $k$-means++ 惯量单调下降与四元音聚类纯度

**题目**：在 `E02-03` 的 `80 × 40` 四元音对数梅尔谱上，以种子 `2026`、$K=4$ 运行 $k$-means++ 与 Lloyd 迭代（式 2-6）。核验收敛步数、惯量单调性及元音聚类纯度。

<details><summary>提示与参考答案</summary>

仅 **`3` 步**收敛，类内平方和惯量从 **`19,467.87`** 严格单调降至 **`7,392.66`**；四元音聚类纯度为 **`0.70`**（`70%`）。

</details>

<a id="e02-11"></a>

#### E02-11：HuBERT 掩码交叉熵与浅、中、顶三层表征纯度演化

**题目**：构造 $T=64$ 帧、4 音素 × 4 说话人正交合成表征（浅层说话人权重 `0.85`、中层音素权重 `0.85`、顶层音素权重 `0.65`），依据 §2.3.2–§2.3.3 的 HuBERT 低温余弦掩码交叉熵（以聚类原型余弦除以 $T_{\mathrm{hub}}=0.1$ 做 Softmax 负对数似然，对比式 `(2-9)` 的混叠扩展形式）对中层偶数掩码帧求交叉熵，并对比三层 $K=4$ 聚类纯度演化。

<details><summary>提示与参考答案</summary>

中层 32 个掩码偶数帧平均交叉熵 **`0.0111 nats`**；浅、中、顶层音素纯度 **`0.2500 → 1.0000 → 0.7969`**，说话人纯度 **`1.0000 → 0.2500 → 0.390625`**（注意本题为 3 层 4 音素最小可控探针，区别于图 11 的 12 层仿真）。

</details>

<a id="e02-12"></a>

#### E02-12：帧堆叠 MLP 与严格因果步幅 Conv1D 的未来泄漏测试

**题目**：输入 `(B=2, T'=100, d_a=16)`、目标 $d_{\mathrm{llm}}=24, r=4$。按式 `(2-12)` 求帧堆叠 MLP（隐层 32）与严格因果卷积（$k=5, r=4, p_L=4, p_R=0$）输出形状；在输入 $t\ge 41$ 注入 `+10.0` 扰动检验前 11 步（`0～10`）最大变化，并求流末尾补零覆盖尾帧后的形状。

<details><summary>提示与参考答案</summary>

两者输出形状均为 **`(2, 25, 24)`**；前 11 步仅访问 $t \le 40$，最大绝对变化严格为 **`0.0`**；流结束右补 1 帧零后形状为 **`(2, 26, 24)`**。

</details>

<a id="e02-13"></a>

#### E02-13：SALMONN 风格窗口 Q-Former 压缩比与注意力归一化

**题目**：给定 $T'=102, d_a=16$ 单条音频，按式 `(2-13)` 构造 $W=17, N_q=1, d_q=12, d_{\mathrm{llm}}=24$ 的窗口 Q-Former，求输出张量形状、时间压缩倍率及第 0 窗交叉注意力权重和。

<details><summary>提示与参考答案</summary>

窗口数 $M_w = 102/17 = 6$，输出形状 **`(1, 6, 24)`**，时间压缩倍率 **`17.0×`**（`50 Hz → 2.94 Hz`）；第 0 窗 17 帧权重之和严格等于 **`1.0`**。

</details>

<a id="e02-15"></a>

#### E02-15：门控交叉注意力 XATTN-Dense 的零初始化恒等性检验

**题目**：参照式 `(2-15)`，给定文本隐状态 `(1, 8, 16)` 与音频上下文 `(1, 25, 16)`，分别在 $\gamma=0.0$ 与 $\gamma=0.8$ 下求输出相对原文本的最大绝对变化量及交叉注意力矩阵形状。

<details><summary>提示与参考答案</summary>

$\gamma=0.0$ 时 $\tanh(0)=0$，最大变化严格为 **`0.0`**；$\gamma=0.8$ 时 $\tanh(0.8)\approx 0.6640$，最大隐状态变化 **`0.43639`**，交叉注意力矩阵形状 **`8 × 25`**。

</details>

</details>

> **本章如果只记住 3 件事 & 下一章阅读导航**：
>
> 1. **前端掉点的两颗暗雷**：混用 HTK 等峰高与 Slaney 等面积会让白噪声高频偏 `+8.1 dB`（式 `2-2`）；128-Mel 搭配 `N_fft=400` 会让低频出现 4 个全零死带；流式卷积只要漏掉一处左补零，就会偷看未来帧（式 `2-4`）。
> 2. **编码器别盲抽顶层**：wav2vec 2.0 / HuBERT / WavLM 共用完形填空框架，浅层留音色、中高层音素最纯、顶层回落，宜逐层探测或用式 `(2-10)` 层加权融合；多声部音乐与声景须搭配 OpenBEATs / EAT / MERT·MuQ。
> 3. **适配器锁定速率与显存**：固定 `12.5 Hz`（帧堆叠 MLP / 因果 Conv1D）兼顾帧级对齐与流式甜点；超长录音按需切换窗口 Q-Former、CIF 或外置交叉注意力（式 `2-16`）。
> - **下一章怎么读**：本章所有前端输出的都是**连续浮点向量**——这已经够让大模型“听懂”声音，但模型如果想自己“开口说话”，就需要像预测离散汉字一样预测离散声音编号。下一篇进入[第 3 章（神经音频编解码器、离散 Tokenizer 与流式声码器）](../chapters/03_neural-codecs-tokenizers.md)，看清如何把连续声音压成离散码本，再无咔哒声还原回波形。

---
