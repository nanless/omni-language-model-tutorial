# 附录 A · 全局符号基准、张量轴序桥接、术语词典与数值陷阱

🌐 **简体中文** ｜ [English](../chapters_en/21_appendix-symbols-math.md)

> **实战手册与互动实验联动**：通过 [HB-00](../codes/chapters/ch00/research/README.md) 连接第一层 NumPy 核与第二层上游源码，在 [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md) 核对 `(B,Q,T)` 与 `(B,T,Q)` 布局及 Split-RVQ/FSQ 约定，并在 [HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md) 浏览 338 道习题与 36 个实验核总表；配合 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)、[Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html) 与 [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html) 交互验证 Mel/RVQ、Delay Pattern/TMRoPE 及二进制 `GiB` KV 与量化陷阱。

阅读跨越数字信号处理、神经网络架构、神经音频编解码器、最优传输流匹配、强化学习对齐与空间声学六大领域的系统教材时，最大的认知阻力往往不是单个定理本身的难度，而是同一字母在不同论文里反复变换含义。例如字母 $t$ 在扩散论文里指连续噪声时刻，在语音识别里指声学帧号，在信号处理里又指物理秒数；字母 $Q$ 在注意力公式里是查询矩阵，在残差向量量化里是码本层数，在离散扩散里又代表吸收态马尔可夫转移矩阵。

本附录是全书 26 篇主文档（含数据工程专题第 11 章与拆分后的第 12～13 章）的**权威全局符号基准**与跨仓库工程查阅手册。全篇由五部分构成：§21.1 给出消除六大领域撞车的全局符号铁律 `N1`～`N9` 与完整分类符号表；§21.2 构建跨仓库张量轴序与实现约定桥接表；§21.3 提供贯通第 0～23 篇的中英双语核心术语词典；§21.4 凝练四张单页可打印的核心公式速查卡；§21.5 则通过 15 道纯 NumPy 零 GPU 数值陷阱复算题（`E21-01`～`E21-15`），把论文与开源实现中最容易静默出错的约定偏差逐一拆解并量化验证。

> **零 GPU 核验入口与使用指引**：本附录所有 15 道数值与工程约定陷阱均由纯 NumPy 核 [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py) 确定性实现，并由独立校验入口 [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py) 在 40 毫秒内完成全部断言验证。工程团队在接入新编解码器、移植流匹配推理循环或对比外部评测榜单前，建议优先检索 §21.2 与 §21.5 核对轴序、流时间方向与归一化口径。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 全局九条无冲突符号铁律（`N1`～`N9`）与跨学科记号基准（[§21.1](#sec-21-1)） | —（全局符号表） | — | [`E21-01`](#e21-01) ～ [`E21-03`](#e21-03) |
| 跨开源仓库张量内存轴序、时间方向与球谐归一化桥接（[§21.2](#sec-21-2)） | 式 (21-1) ～ 式 (21-6) | 图 140 | [`E21-04`](#e21-04) ～ [`E21-10`](#e21-10) |
| 全书双语核心术语词典与 `docs/glossary.md` 151 词条总索引（[§21.3](#sec-21-3)） | — | — | `docs/glossary.md` |
| 四张单页核心公式速查卡与 15 道工程数值口径陷阱核验（[§21.4](#sec-21-4)、[§21.5](#sec-21-5)） | 式 (21-7) ～ 式 (21-18) | 图 83 | [`E21-11`](#e21-11) ～ [`E21-15`](#e21-15) |

---

<a name="sec-21-1"></a>

## 21.1 全书权威全局符号基准（N1–N9）与冲突消歧表

本节集中登记全书各章共同遵守的符号规范。正文写作过程中，凡涉及跨章复用的记号均以本节定义为最终准绳；若个别章节因承接原始论文记号而在局部小节使用临时变体，该小节必在首次出现时给出与本表的显式映射关系。

<a name="sec-21-1-1"></a>

### 21.1.1 九条全局符号消歧铁律（N1–N9）

为根治多学科记号混用，本教程建立九条全局无冲突命名规则 `N1`～`N9`。规则 `N1`～`N8` 锁定正文数学排版与物理量纲，规则 `N9` 专门桥接公式下标顺序与上游开源代码库的实际张量内存布局。

| 规则编号 | 规范维度 | 全书统一记号与量纲约定 | 明确排除与防混用约束 |
|---|---|---|---|
| **N1** | 离散时间与六类索引分离 | 物理连续时间 $t_{\mathrm{c}}$（$\mathrm{s}$）；波形采样点 $n\in\{0,\dots,N_{\mathrm{sig}}-1\}$（采样率 $f_s$）；STFT 频点与帧号 $[k,\ell]$（窗长 $N_{\mathrm{win}}$、FFT 点数 $N_{\mathrm{fft}}$、帧移 $H$）；离散音频 token 步 $t\in\{1,\dots,T\}$（帧率 $f_r$）；码本层 $q\in\{1,\dots,Q\}$（token $a_{t,q}$）；文本 token 索引 $i\in\{1,\dots,I\}$（$w_i$）；RNN-T 输出标签索引 $u\in\{0,\dots,U\}$ | 不得用 $t$ 表示连续流匹配或扩散时间；不得把 $N_w$ 既当窗长又当文本词数；网络/卷积层指标统一记 $l\in\{1,\dots,L_{\mathrm{lyr}}\}$（或 $\ell_{\mathrm{lyr}}$），不得与 STFT 帧号 $\ell$ 混写 |
| **N2** | 连续流时间与流式延迟分离 | 连续流匹配时间恒记 $\tau\in[0,1]$，默认采用 OT-CFM 噪声到数据方向（$\tau=0$ 为高斯先验 $\mathbf{x}_0$，$\tau=1$ 为目标数据 $\mathbf{x}_1$）；吸收态离散扩散前向掩码时间专记 $\tau_{\mathrm{mask}}=1-\tau\in[0,1]$（$0$ 洁净 $\to 1$ 全掩码）；MeanFlow 与 Shortcut 两端时间记 $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$；多流延迟偏移恒记 $\Delta\in\mathbb{Z}_{\ge 0}$（第 $q$ 层码本延迟 $\Delta_q$，物理延迟 $\Delta/f_r$） | 不得与离散 token 步 $t$ 或采样索引 $n$ 混用；引用 DDPM 逆向 $t:T\to 0$ 论文时，必须在公式旁显式标明方向换算 |
| **N3** | 张量、向量、掩码与词表 | 列向量用粗体小写 $\mathbf{h}_t,\mathbf{z}_t,\mathbf{e}_{q,k}$；矩阵用粗体大写 $\mathbf{W},\mathbf{Q},\mathbf{K},\mathbf{V}$；梅尔谱矩阵记 $\mathbf{M}_{\mathrm{mel}}$；二值掩码记 $\mathbf{m}_{\mathrm{bin}}\in\{0,1\}^T$；码本向量记 $\mathbf{e}_{q,k}$ 或 $\mathbf{e}_k^{(q)}$；文本与音频词表大小分别记 $V_{\mathrm{txt}},V_{\mathrm{aud}}$（第 $q$ 级码表 $V_q$） | 仅在第 18 章与附录 C §23.4 的三维欧氏空间声学中保留顶箭头向量 $\vec{u},\vec{I}_a$；严格区分标量码本数 $Q$、查询矩阵 $\mathbf{Q}$ 与离散扩散转移阵 $\mathbf{Q}_{\mathrm{abs}}$ |
| **N4** | 双流交互与双系统上标 | 全双工对话中用户与系统双流统一使用括号上标 $^{(\mathrm{usr})},^{(\mathrm{sys})}$；Thinker–Talker 解耦主干隐状态统一使用正体上标 $\mathbf{h}^{\mathrm{think}},\mathbf{h}^{\mathrm{talk}}$ | 不使用下标 $u,s$ 区分用户与系统，以免与 RNN-T 标签下标 $u$ 及采样率下标 $s$ 发生碰撞 |
| **N5** | 引导权重、温度与强化学习 | 无分类器引导权重记 $w_{\mathrm{cfg}}\ge 1$（$w_{\mathrm{cfg}}=1$ 表示无引导）；Softmax 采样温度记 $T_{\mathrm{temp}}$，DiffRO Gumbel-Softmax 温度记 $T_g$，多域数据混合温度记 $T_{\mathrm{mix}}$；策略与参考策略记 $\pi_\theta,\pi_{\mathrm{ref}},\pi_{\mathrm{old}}$；组相对优势记 $\hat{A}_j$；各类 $\beta$ 均须带下标：$\beta_{\mathrm{cmt}},\beta_{\mathrm{KL}},\beta_{\mathrm{DPO}},\beta_\tau$ | 不得裸写无下标的 $T$ 表示温度，以免与音频序列长度 $T$ 混淆；不得裸写 $w$ 表示 CFG 权重，以免与文本 token $w_i$ 及窗函数 $w_{\mathrm{win}}[n]$ 混淆 |
| **N6** | 声学基频、空间通道与判别器 | 基频音高恒记 $f_0$（$\mathrm{Hz}$）；一阶全景声压力通道记 $W_{\mathrm{FOA}}$；对抗训练判别器记 $\mathcal{D}_\phi$；WER 编辑距离替换、删除、插入数记 $N_S,N_D,N_I$（简写语境需注明对应非负整数计数） | 区分基频 $f_0$ 与采样率 $f_s$、token 帧率 $f_r$；区分全景声压力通道 $W_{\mathrm{FOA}}$ 与权重矩阵 $\mathbf{W}$；区分判别器 $\mathcal{D}_\phi$ 与 WER 删除数 $N_D$ |
| **N7** | 国际十进制码率、二进制显存与帧移 RTF | 音频码率与网络带宽采用十进制 `bps / kbps`（$1\ \mathrm{kbps}=1000\ \mathrm{bps}$）；显存、内存与权重文件体积采用二进制 `KiB / MiB / GiB`（$1\ \mathrm{GiB}=2^{30}\ \mathrm{B}$）；实时因子 $\mathrm{RTF}=T_{\mathrm{comp}}/D_{\mathrm{hop}}$ 严格按**新增帧移时长** $D_{\mathrm{hop}}$ 归一化，$\mathrm{RTFx}=1/\mathrm{RTF}$ | 不得把 `GiB` 混作十进制 `GB`（偏差 `7.37%`）；不得把流式处理耗时除以重叠窗长 $D_{\mathrm{win}}$ 虚报实时率；位宽 $b_w,b_{\mathrm{kv}}$ 与 PCM 位深 $B_{\mathrm{bit}}$ 分离 |
| **N8** | 数学算符与 TeX 排版卫生 | 虚数单位用正体 `\mathrm{j}`；实转置用 `^\top`，共轭转置用 `^H`；期望用 `\mathbb{E}[\cdot]`；Hadamard 逐元素乘用 `\odot`；停止梯度用 `\operatorname{sg}[\cdot]`；仅使用 `$` 与 `$$` 定界符；章内公式编号 `\tag{c-k}` 严格单调递增 | 公式内禁止任何中文汉字与中文全角标点；正体下标统一用 `\mathrm{...}`；禁用过时 `\rm` 命令与未转义下划线 |
| **N9** | 跨仓库张量轴序与实现桥接 | 本书纯 NumPy 内核默认采用时间优先布局：波形 `(B, C, N_sig)`、STFT `(C, F, L_stft)`、Log-Mel `(B, B_mel, L_stft)`、离散音频 token `(B, T, Q)`、隐状态 `(B, T, d_model)`；凡对接外部仓库均在 §21.2 给出显式轴交换与公式换算 | 禁止使用 `reshape` 替代 `swapaxes / transpose` 转换 `(B, Q, T)` 与 `(B, T, Q)`；禁止混淆 `np.repeat` 与 `np.tile` 展开 GQA 键值头 |

<a name="sec-21-1-2"></a>

### 21.1.2 跨学科高频撞车符号总对照表

下表专门整理文献调研中撞车频率最高的 16 组字母与希腊符号，标注其在不同子领域原始论文中的冲突用法以及本书执行的唯一消歧方案。查阅外部论文或复现代码时，可将本表置于案头逐项映射。

| 原始撞车符号 | 跨领域文献常见冲突含义 | 本书唯一消歧记号 | 主要出现章节 |
|---|---|---|---|
| $t,\ \tau$ | 扩散时间 vs. 离散 token 步 vs. 连续物理秒数 vs. 阵元时延差 | $t$：离散 token 步；$\tau,\tau_{\mathrm{mask}}\in[0,1]$：连续流/离散掩码时间；$t_{\mathrm{c}}$：连续秒数；$\tau_{ij}$：双麦到达时延差 | 全书；Ch 17–18 |
| $T$ | 音频帧长 vs. Softmax 温度 vs. 混响时间 vs. 文本集合 | $T$：音频 token 长度；$T_{\mathrm{temp}}$：采样温度；$T_g$：Gumbel 温度；$T_{\mathrm{mix}}$：混合温度；$T_{60}$：混响时间 | Ch 0, 6, 9, 10, 15 |
| $w,\ W,\ \mathbf{W}$ | 文本 token vs. STFT 窗 vs. CFG 系数 vs. 投影权重 vs. FOA 压力 | $w_i$：文本 token；$w_{\mathrm{win}}[n]$：窗函数；$w_{\mathrm{cfg}}$：引导权重；$\mathbf{W}$：权重矩阵；$W_{\mathrm{FOA}}$：全景声压力 | Ch 0, 2, 5, 8, 15 |
| $Q,\ \mathbf{Q}$ | RVQ 码本层数 vs. 注意力查询矩阵 vs. 马尔可夫生成元 | $Q$：码本层数；$\mathbf{Q}$：注意力查询矩阵；$\mathbf{Q}_{\mathrm{abs}}$：离散扩散生成元；$\mathbf{Q}_{\mathrm{ctmc}}$：轮次生成元 | Ch 0, 3, 6, 11, 16, App C |
| $B,\ b$ | batch size vs. PCM 位深 vs. 梅尔带数 vs. 权重量化比特 | $B$：batch size；$B_{\mathrm{bit}}$：PCM 位深；$B_{\mathrm{mel}}$：梅尔频带数；$b_w,b_{\mathrm{kv}}$：权重与 KV 比特宽 | Ch 0, 2, 13 |
| $L,\ \mathcal{L}$ | Transformer 层数 vs. 损失函数 vs. 延迟 vs. STFT 帧数 vs. FSQ 级数 | $L_{\mathrm{lyr}}$：网络层数；$\mathcal{L}$：损失函数；$L_{\mathrm{V2V}}$：端到端延迟；$L_{\mathrm{stft}}$：STFT 帧数；$L_j$：FSQ 第 $j$ 维级数 | Ch 0, 3, 10, 12, 13 |
| $\beta$ | VQ 承诺系数 vs. RL KL 惩罚 vs. DPO 逆温 vs. 噪声调度 | $\beta_{\mathrm{cmt}}$（VQ）、$\beta_{\mathrm{KL}}$（KL 正则）、$\beta_{\mathrm{DPO}}$（DPO）、$\beta_\tau$（扩散噪声率），从不裸写 | Ch 3, 10, 16, App C |
| $D,\ \mathcal{D}$ | 隐维度 vs. GAN 判别器 vs. 距离/散度 vs. WER 删除错误 | $d_{\mathrm{model}}$：模型维度；$\mathcal{D}_\phi$：判别器；$D_{\mathrm{KL}}$：KL 散度；$N_D$：WER 删除数；$D_{\mathrm{hop}}$：帧移时长 | Ch 0, 3, 4, 10, 13, 14 |
| $M,\ \mathbf{M}$ | 梅尔谱 vs. 掩码矩阵 vs. 麦克风数 vs. 说话人数 | $\mathbf{M}_{\mathrm{mel}}$：梅尔谱；$\mathbf{m}_{\mathrm{bin}}$：二值掩码；$M_{\mathrm{mic}}$：阵元数；$M_{\mathrm{spk}}$：说话人数 | Ch 0, 2, 4, 8, 15 |
| $f$ | 连续频率 vs. 采样率 vs. token 帧率 vs. 语音基频 | $f$：频率（$\mathrm{Hz}$）；$f_s$：采样率；$f_{\mathrm{stft}}$：STFT 帧率；$f_r$：token 帧率；$f_0$：基频音高 | Ch 0, 1, 2, 3, 5, 19 |
| $r,\ \rho,\ s$ | 奖励 vs. 残差向量 vs. 重要性比率 vs. 参考似然比、回放比与利用率 | $r(x,y)$：奖励；$\mathbf{r}_{t,q}$：RVQ 残差；$\rho_{j,t}$：token 比率；$\rho_{\mathrm{ref}}$：$k_3$ 参考似然比；$s_j$：GSPO 序列比率；$\rho_{\mathrm{txt}}$：文本回放比；$\rho_{\mathrm{util}}$：利用率 | Ch 3, 11, 13, 14, App C |
| $\alpha$ | 余弦调度信号幅值 vs. 存活概率 vs. CTC 前向变量 vs. 采样指数 | $\alpha_\tau,\bar{\alpha}_{\tau_{\mathrm{mask}}}$：扩散调度/洁净存活率；$\alpha_t(s)$：CTC 前向概率；$\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$：偏移型引导；$\alpha_{\mathrm{mix}}=1/T_{\mathrm{mix}}$ | Ch 4, 5, 8, 11, 13, 17, App C |
| $H,\ \mathbf{H}$ | STFT 帧移 vs. 香农熵 vs. 海森矩阵 vs. 空间高度 | $H$：STFT 帧移采样点；$H(p)$：香农熵；$\mathbf{H}_l$：第 $l$ 层海森矩阵；$H_{\mathrm{img}}$：视频帧高 | Ch 0, 2, 6, 13, App C |
| $V,\ \mathcal{V}$ | 码本/词表大小 vs. 注意力值矩阵 vs. 粒子速度 | $V_{\mathrm{txt}},V_q$：词表/码本大小；$\mathbf{V}$：注意力值矩阵；$\vec{V}$：声学粒子速度矢量 | Ch 0, 3, 6, 15, App C |
| $K,\ \mathbf{K}$ | 卷积核宽 vs. 负样本数 vs. 迭代步数 vs. 注意力键矩阵 | $k_l$：第 $l$ 层卷积核宽；$K$：batch size/负例数或采样步数；$\mathbf{K}$：注意力键矩阵 | Ch 0, 2, 6, 7, 16, App C |
| $u,\ \vec{u}$ | RNN-T 输出步 vs. 条件速度场 vs. 声源单位方向矢量 | $u$：RNN-T 文本标签步；$\mathbf{u}_\tau$：OT-CFM 条件速度；$\vec{u}$：三维声源单位方向矢量 | Ch 4, 5, 8, 15, App C |

<a name="sec-21-1-3"></a>

### 21.1.3 全书六大领域分层符号速查手册

为方便按章节快速检索，以下按技术模块将全书核心记号拆分为六张紧凑速查表，每条均给出精确符号、数学定义或物理含义、典型单位与真实工程数值锚点，以及首次主讲章节。

#### 1. 信号前端、时频变换与自监督表征（第 0～2 章）

| 符号 | 含义与数学定义 | 单位 / 真实数值锚点 | 归属章节 |
|---|---|---|---|
| $x[n]$ | 离散时域音频波形采样序列，$x[n]=x_{\mathrm{c}}(n/f_s)$ | 无量纲，$[-1, 1]$（归一化 PCM 振幅） | Ch 0 §0.1 |
| $f_s,\ f_{\mathrm{Nyq}}$ | 采样率与奈奎斯特频率，$f_{\mathrm{Nyq}}=f_s/2$ | $16\ \mathrm{kHz}$（ASR，$f_{\mathrm{Nyq}}=8\ \mathrm{kHz}$）；$24\ \mathrm{kHz}$（Mimi）；$48\ \mathrm{kHz}$（音乐） | Ch 0 §0.1 |
| $B_{\mathrm{bit}},\ \mathrm{SQNR}_{\mathrm{dB}}$ | 均匀 PCM 位深与满幅正弦波量化信噪比 | `16 bit` $\approx 98.09\ \mathrm{dB}$；`24 bit` $\approx 146.26\ \mathrm{dB}$ | Ch 0 §0.1 |
| $X[k,\ell]$ | 短时傅里叶变换（STFT）复频谱，频点 $k$、帧号 $\ell$ | 复数 $\mathbb{C}$（含幅度谱与相位谱） | Ch 0 §0.2, Ch 2 |
| $w_{\mathrm{win}}[n],\ N_{\mathrm{win}},\ H,\ N_{\mathrm{fft}}$ | 分析窗、窗长、帧移步长与 FFT 长度 | Whisper `16 kHz`：$N_{\mathrm{win}}=400$（$25\ \mathrm{ms}$）、$H=160$（$10\ \mathrm{ms}$）、$N_{\mathrm{fft}}=512$ | Ch 0 §0.2, Ch 2 |
| $\mathbf{W}_{\mathrm{mel}},\ \mathbf{M}_{\mathrm{mel}},\ B_{\mathrm{mel}}$ | 三角梅尔滤波器组矩阵、对数梅尔谱与梅尔频带数 | $\mathbb{R}^{B_{\mathrm{mel}}\times (N_{\mathrm{fft}}/2+1)}$；传统 ASR $B_{\mathrm{mel}}=80$，Whisper v3 为 $128$ | Ch 0 §0.2, Ch 2 |
| $k_l,\ s_l,\ d_l,\ S_l,\ R_l$ | 第 $l$ 层 1D 卷积核宽、步幅、膨胀率、累积步幅与感受野 | 正整数采样点（如 3 层 $k=3, d\in\{1,2,4\} \Rightarrow R_3=15$） | Ch 0 §0.2, Ch 2 |
| $f_r,\ S_{\mathrm{stride}}$ | 编码器或编解码器输出 token 帧率及总下采样步幅 $f_s/f_r$ | Mimi：$f_r=12.5\ \mathrm{Hz}$（$80\ \mathrm{ms}$/帧，$S_{\mathrm{stride}}=1920$）；HuBERT：$50\ \mathrm{Hz}$ | Ch 1–3 |

#### 2. 神经音频编解码器、量化与声码器（第 3 章）

| 符号 | 含义与数学定义 | 单位 / 真实数值锚点 | 归属章节 |
|---|---|---|---|
| $\mathbf{z}_t,\ \hat{\mathbf{z}}_t$ | 量化前连续隐向量与量化后重建隐向量 | $\mathbb{R}^{d_z}$（典型 $d_z\in\{128, 256, 512\}$） | Ch 3 §3.1–3.2 |
| $\mathbf{e}_{q,k},\ a_{t,q}$ | 第 $q$ 层第 $k$ 号码本向量与第 $t$ 帧离散 token 编号 | $\mathbb{R}^{d_z}$；$\{1,\dots,V_q\}$（常见 $V_q=1024$ 或 $2048$） | Ch 3 §3.1–3.2 |
| $\mathbf{r}_{t,q}$ | RVQ 第 $q$ 级后残差，$\mathbf{r}_{t,q}=\mathbf{r}_{t,q-1}-\mathbf{e}_{q,a_{t,q}}$ | $\mathbb{R}^{d_z}$，最优质心下期望能量不增，见式 `(21-10)` | Ch 3 §3.1–3.2 |
| $\beta_{\mathrm{cmt}},\ \operatorname{sg}[\cdot]$ | VQ 承诺损失权重与直通估计停止梯度算子 | 常见 $\beta_{\mathrm{cmt}}=0.25$（取值域 $[0.1, 1.0]$） | Ch 3 §3.1–3.2 |
| $L_j,\ V_{\mathrm{FSQ}}$ | FSQ 第 $j$ 维量化级数与隐式总词表 $\prod_{j=1}^{d_{\mathrm{fsq}}} L_j$ | 例：`[8, 5, 5, 5]` $\Rightarrow V_{\mathrm{FSQ}}=1000$ | Ch 3 §3.1–3.2 |
| $R_{\mathrm{aud}}$ | 离散音频 token 比特率，$R_{\mathrm{aud}}=f_r\sum_{q=1}^Q \log_2 V_q$ | Mimi 8 码本 $\times 11\ \mathrm{bit}\times 12.5\ \mathrm{Hz} = 1.1\ \mathrm{kbps}$（十进制） | Ch 0 §0.1, Ch 3 |
| $\mathcal{D}_\phi,\ \mathrm{Snake}_\alpha(x)$ | GAN 多尺度/多周期判别器与周期激活 $x+\alpha^{-1}\sin^2(\alpha x)$ | 标量判别分 / 周期波形激活（BigVGAN、DAC 核心） | Ch 3, Ch 14 |

#### 3. 全模态主干、注意力、位置编码与语音对齐（第 4～6 章）

| 符号 | 含义与数学定义 | 单位 / 真实数值锚点 | 归属章节 |
|---|---|---|---|
| $\mathbf{Q},\mathbf{K},\mathbf{V},\ d_k$ | 注意力查询、键、值矩阵与单头维度 $d_{\mathrm{model}}/n_h$ | $\mathbb{R}^{T\times d_k}$（7B 模型常用 $d_k=128$） | Ch 0 §0.2, Ch 6 |
| $n_h,\ n_{\mathrm{kv}},\ g_{\mathrm{gqa}}$ | 查询头数、键值头数与 GQA 分组复用倍率 $n_h/n_{\mathrm{kv}}$ | 例：Qwen 7B $n_h=28,\ n_{\mathrm{kv}}=4,\ g_{\mathrm{gqa}}=7$ | Ch 0 §0.2, Ch 6, 13 |
| $\mathbf{R}(\theta_j m),\ \theta_{\mathrm{base}}$ | RoPE 二维旋转矩阵与旋转频率基数 | $\mathrm{SO}(2)$ 矩阵；短窗 $10^4$，长音频上下文 $10^6$ | Ch 0 §0.2, Ch 6, 13 |
| $(t_{\mathrm{clk}}, h_{\mathrm{pos}}, w_{\mathrm{pos}})$ | 3D TMRoPE 共享物理时钟坐标与空间坐标 | 非负整数三元组（Qwen2.5-Omni 取 $40\ \mathrm{ms}$/格） | Ch 6 §6.3 |
| $\Delta_q,\ \Delta_{\mathrm{ac}}$ | 多流延迟模式中第 $q$ 层码本延迟偏移步数 | Moshi 声学流滞后 $\Delta_{\mathrm{ac}}=1$ 帧（$80\ \mathrm{ms}$） | Ch 6 §6.1, Ch 9 |
| $\mathbf{h}^{\mathrm{think}},\ \mathbf{h}^{\mathrm{talk}}$ | Thinker 语义推理隐状态与 Talker 声学生成隐状态 | $\mathbb{R}^{d_{\mathrm{model}}}$（双系统解耦传递语义条件） | Ch 6, Ch 10, Ch 14 |
| $\mathcal{B}(\boldsymbol{\pi}),\ \varnothing$ | CTC 多对一路径折叠映射与空白符 | 字符序列（先合并相邻重复，再移除空白符 $\varnothing$） | Ch 4 §4.1 |
| $\alpha_t(s),\ \beta_t(s)$ | CTC 前向与后向动态规划概率变量 | $[0, 1]$ 或对数域（`logsumexp` 防下溢） | Ch 4 §4.1 |
| $\mathrm{AL},\ \mathrm{LAAL}$ | 同声传译平均滞后（Average Lagging）与长度自适应滞后 | 词数或 $\mathrm{ms}$（实时同传常控在 $1.5\sim 3.0\ \mathrm{s}$） | Ch 4 §4.3 |

#### 4. 生成式流匹配、对比学习与离散扩散（第 5、7、8、17 章）

| 符号 | 含义与数学定义 | 单位 / 真实数值锚点 | 归属章节 |
|---|---|---|---|
| $\tau,\ \tau_{\mathrm{mask}}\in[0,1]$ | 连续流匹配归一化时间（$\tau=0$ 噪声 $\to \tau=1$ 数据）；吸收态离散扩散前向掩码时间 $\tau_{\mathrm{mask}}=1-\tau$（$0$ 洁净 $\to 1$ 全掩码） | 无量纲 $[0, 1]$（Euler / 并行解蔽 $4\sim 32$ 步） | Ch 5, 8, 14, 17 |
| $\mathbf{x}_\tau,\ \mathbf{u}_\tau,\ \mathbf{v}_\theta$ | OT-CFM 线性插值状态、条件速度与神经预测速度场 | $\mathbb{R}^{T\times D}$（$\mathbf{u}_\tau=\mathbf{x}_1-\mathbf{x}_0$ 恒定速度） | Ch 5, 8 |
| $w_{\mathrm{cfg}},\ (w_1, w_2)$ | 单条件无分类器引导权重与 Dual-CFG 双模态权重 | $w_{\mathrm{cfg}}\ge 1$（语音/音效常用 $2.0\sim 4.5$） | Ch 5, 8 |
| $\rho_{\mathrm{len}},\ S_{\mathrm{curv}}$ | ODE 轨迹路径曲折度与 Rectified Flow 速度曲率泛函 | 直线轨迹 $\rho_{\mathrm{len}}=1.0,\ S_{\mathrm{curv}}=0$；越大轨迹越弯 | Ch 8 §8.1 |
| $\tau_{\mathrm{src}},\ \tau_{\mathrm{dst}}$ | 少步蒸馏（MeanFlow / Shortcut）起点与终点流时间 | $0\le \tau_{\mathrm{src}}\le \tau_{\mathrm{dst}}\le 1$（1～4 步直达数据） | Ch 14 §14.4 |
| $\mathcal{L}_{\mathrm{InfoNCE}},\ I(A;T)$ | 跨模态对比损失（CLAP）与音频-文本互信息 | $\mathrm{nats}$；下界严格受限于 $\ln K$（如 $K=64 \Rightarrow \le 4.16$） | Ch 7 §7.1, App C §23.3 |
| $\mathbf{Q}_{\mathrm{abs}},\ \bar{\alpha}_{\tau_{\mathrm{mask}}}$ | 吸收态离散扩散转移速率生成元与洁净 token 存活概率 | $\mathbf{Q}_{\mathrm{abs}}^2=-\mathbf{Q}_{\mathrm{abs}}$（反幂等）；$\bar{\alpha}_{\tau_{\mathrm{mask}}}\in[0,1]$ | Ch 17 §17.3, App C §23.2 |

#### 5. 全双工对话、Voice Agent 工程与流式 Serving（第 9、10、14 章）

| 符号 | 含义与数学定义 | 单位 / 真实数值锚点 | 归属章节 |
|---|---|---|---|
| $a_{t,q}^{(\mathrm{usr})},\ a_{t,q}^{(\mathrm{sys})}$ | 全双工双流同步时钟下的用户与系统音频 token | 离散 token 索引（Moshi 在 $12.5\ \mathrm{Hz}$ 时钟对齐） | Ch 9 §9.3 |
| $\Delta_{\mathrm{TRP}},\ T_{\mathrm{plan}},\ T_{\mathrm{lead}}$ | 人类轮次转换间隔、构思启动耗时与前瞻预规划提前量 | 人类平均 $\Delta_{\mathrm{TRP}}\approx 200\ \mathrm{ms}$，$T_{\mathrm{plan}}\approx 600\ \mathrm{ms}$ | Ch 9 §9.1 |
| $L_{\mathrm{V2V}},\ \mathrm{TTFA},\ \mathrm{ITL}$ | 端到端语音往返延迟、首音抵达延迟与块间延迟 | 流畅交互红线：$L_{\mathrm{V2V}}<500\ \mathrm{ms}$，$\mathrm{TTFA}<250\ \mathrm{ms}$ | Ch 1, 11, 12, 13 |
| $\rho_{\mathrm{phantom}},\ g_j$ | 打断未播幻影 token 占比与 `TaskLedger` 任务主执行代际 | $[0, 1]$；$\mathbb{Z}_+$（每次打断代际递增 $+1$） | Ch 10 §10.1, §10.3 |
| $\mathrm{ERLE},\ c_{\mathrm{min}},\ M^*$ | 回声返回损耗增强、单分钟综合成本与自建盈亏平衡分钟量 | 合格 AEC 需 $\mathrm{ERLE}>15\sim 20\ \mathrm{dB}$；$\mathrm{USD/min}$ | Ch 10 §10.3, §10.4 |
| $I,\ I^*,\ B_{\mathrm{HBM}}$ | 算术强度、硬件 Roofline 拐点与显存峰值带宽 | H100 SXM：$B_{\mathrm{HBM}}=3.35\ \mathrm{TB/s}$，FP16 $I^*\approx 295\ \mathrm{FLOP/B}$ | Ch 14 §14.1 |
| $C_{\max},\ \mathrm{RTF},\ \mathrm{RTFx}$ | HBM 带宽实时并发上限、帧移归一化实时率与反实时率 | 实时底线：$\mathrm{RTF}_{\mathrm{hop}}<1.0$（$\mathrm{RTFx}>1.0$） | Ch 14 §14.1, Ch 15 |
| $\mathbf{H}_l,\ \operatorname{Tr}(\mathbf{H}_l),\ \kappa$ | 第 $l$ 层损失海森矩阵、海森迹与激活分布峰度 | 高斯基线 $\kappa=3$；音频编码器离群激活常达 $\kappa>30$ | Ch 14 §14.3, App C §23.6 |

#### 6. 数据工程、强化学习、评测指标、空间声学与前沿专题（第 11～13、15、16、18～20 章）

| 符号 | 含义与数学定义 | 单位 / 真实数值锚点 | 归属章节 |
|---|---|---|---|
| $\rho_{\mathrm{txt}},\ J(A,B),\ P_{\mathrm{cand}}$ | 文本回放占比、声学 shingle Jaccard 相似度与 LSH 碰撞概率 $1-(1-s^r)^b$ | $[0, 1]$（均衡 SFT 取 $15\%\sim 30\%$，持续预训练/重音频 LoRA 约 $50\%$，见[附录 B](22_appendix-guide.md)） | Ch 11, Ch 12 |
| $\pi_\theta,\ \pi_{\mathrm{ref}},\ \pi_{\mathrm{old}}$ | 当前优化策略、冻结参考策略与采样旧策略 | 条件概率分布（在线与离线 RL 锚点） | Ch 12–13 §12.3–§13.2, App C §23.1 |
| $\hat{A}_j,\ \rho_{j,t},\ s_j(\theta)$ | GRPO 组相对优势、token 重要性比率与 GSPO 序列几何均值比率 | GSPO 截断边界 $\varepsilon_{\mathrm{GSPO}}\approx 3\times 10^{-4}\sim 4\times 10^{-4}$ | Ch 13 §13.2, App C §23.1 |
| $\widehat{D}_{\mathrm{KL}}^{(k_3)}$ | 按策略采样、同支撑且对数比可积时无偏的非负 KL 估计量 $\rho_{\mathrm{ref}}-\ln\rho_{\mathrm{ref}}-1$（$\rho_{\mathrm{ref}}=\pi_{\mathrm{ref}}/\pi_\theta$） | $\ge 0\ \mathrm{nats}$（$\rho_{\mathrm{ref}}=1$ 处精确归零） | Ch 13 §13.2, App C §23.1 |
| $\mathrm{WER},\ \mathrm{CER},\ \mathrm{cpWER}$ | 词错率、字错率与多说话人最优置换拼接词错率 | $\%$（$\downarrow$；LibriSpeech clean SOTA $<2\%$） | Ch 4, Ch 15 |
| $\mathrm{SIM\text{-}o},\ \mathrm{SIM\text{-}r}$ | 相对原始提示波形 vs. 相对编解码重建提示的说话人余弦相似度 | $[-1, 1]$（$\uparrow$；跨模型对比锁定 $\mathrm{SIM\text{-}o}$） | Ch 3, Ch 5, Ch 15 |
| $\mathrm{FAD},\ \mathrm{FAD}_\infty$ | 高斯嵌入 Fréchet 音频距离与总体极限，$1/n$ 外推需检验拟合 | $\ge 0$（$\downarrow$；同一总体自比为 $0$） | Ch 8, Ch 15, App C §23.3 |
| $[W_{\mathrm{FOA}}, Y, Z, X]^\top,\ \vec{I}_a,\ \psi$ | AmbiX ACN/SN3D 一阶全景声四通道、有功声强矢量与扩散度 | 自由场 $\psi=0$，各向同性扩散场 $\psi=1$ | Ch 18, App C §23.4 |
| $\mathbf{D}^{(1)}(\mathbf{R}),\ \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}),\ \mathrm{SO}(3)$ | 一阶 Wigner-D 偶极旋转阵（$3\times 3$）与 AmbiX 四通道块对角算子 $\operatorname{diag}(1,\mathbf{D}^{(1)}(\mathbf{R}))$ | $3\times 3$ / $4\times 4$ 正交阵（$\det=+1$） | Ch 18, App C §23.4 |
| $\mathrm{EER},\ \mathrm{tIoU}$ | 防伪等错误率（$\mathrm{FAR}=\mathrm{FRR}$）与局部伪造时间交并比 | $\%$（$\downarrow$）；$[0,1]$（$\uparrow$） | Ch 16 |
| $\Delta_{\mathrm{sync}},\ \mathrm{LSE\text{-}D/C}$ | 音画时间偏移与 SyncNet 唇形同步距离 / 置信度 | ITU-R BT.1359 安全窗 $[-125, +45]\ \mathrm{ms}$（EBU R37 $[-60, +40]\ \mathrm{ms}$）；$\mathrm{LSE\text{-}D}$ 越低越齐 | Ch 19 §19.1–19.2 |
| $\mathrm{TCR}$ | 具身 Audio-VLA 接触操作任务完成率 | $\%$（$\uparrow$；遮挡装配/拧盖等物理终态达标率） | Ch 19 §19.5 |
| $f_0,\ F_1 / F_2$ | 语音基频音高与口腔声道第一、二元音共振峰频率 | 男声 $f_0\approx 85\sim 180\ \mathrm{Hz}$；`/a/` $(F_1,F_2)\approx(730,1090)\ \mathrm{Hz}$ | Ch 3 §3.3.4, Ch 5, Ch 20 §20.1 |
| $\mathrm{VSA},\ \mathrm{FCR},\ \mathrm{CMI}$ | 元音三角形面积、共振峰集中比与语码转换混合指数 | 健康 $\mathrm{FCR}\approx 1.0$（构音塌缩时升高）；$\mathrm{CMI}\in[0,50]$ | Ch 20 §20.1, Ch 4 §4.2.5 |
| $\mathrm{BPFO},\ \mathrm{pAUC}_{0.1}$ | 滚动轴承外圈故障通过频率与低误报区局部 ROC 面积 | 例：$\mathrm{BPFO}=107.3\ \mathrm{Hz}$；$\mathrm{pAUC}_{0.1}$ 仅积分 $\mathrm{FPR}\in[0,0.1]$ | Ch 20 §20.3 |

#### 快速按字母与希腊符号反查索引（A–Z / $\alpha$–$\omega$）

在正文遇到陌生符号时，可按首字母或希腊字母区段直接定位上文六张分类表（`表 1`～`表 6`）与撞车消歧表（`§21.1.2`）：

| 字母 / 希腊区段 | 高频符号快速定位（→ 对应表号） |
|---|---|
| **A – D** | $a_{t,q}$（表 2/5）、$\hat{A}_j$（表 6）、$\mathrm{AL/LAAL}$（表 3）、$B_{\mathrm{bit}}, B_{\mathrm{mel}}$（表 1）、$B_{\mathrm{HBM}}$（表 5）、$\mathrm{BPFO}$（表 6）、$\mathcal{B}(\boldsymbol{\pi})$（表 3）、$C_{\max}, c_{\mathrm{min}}$（表 5）、$\mathrm{CMI}$（表 6）、$d_k$（表 3）、$\mathcal{D}_\phi$（表 2）、$\mathbf{D}^{(1)}(\mathbf{R})$（表 6） |
| **E – H** | $\mathbf{e}_{q,k}$（表 2）、$\mathrm{EER}$（表 6）、$\mathrm{ERLE}$（表 5）、$f_s, f_{\mathrm{Nyq}}, f_r$（表 1）、$f_0, F_1/F_2, \mathrm{FAD}, \mathrm{FCR}$（表 6）、$g_{\mathrm{gqa}}$（表 3）、$g_j$（表 5）、$H$（表 1）、$\mathbf{H}_l$（表 5）、$\mathbf{h}^{\mathrm{think}/\mathrm{talk}}$（表 3） |
| **I – N** | $I, I^*$（表 5）、$I(A;T)$（表 4）、$\vec{I}_a$（表 6）、$\mathrm{ITL}$（表 5）、$J(A,B)$（表 6）、$k_l$（表 1）、$\mathbf{K}$、$n_h, n_{\mathrm{kv}}$（表 3）、$L_j$（表 2）、$L_{\mathrm{V2V}}$（表 5）、$\mathrm{LSE\text{-}D/C}$（表 6）、$\mathbf{M}_{\mathrm{mel}}, N_{\mathrm{win}}, N_{\mathrm{fft}}$（表 1） |
| **P – S** | $\mathrm{pAUC}_{0.1}, P_{\mathrm{cand}}$（表 6）、$\mathbf{Q}$（表 3）、$\mathbf{Q}_{\mathrm{abs}}$（表 4）、$\mathbf{r}_{t,q}, R_{\mathrm{aud}}$（表 2）、$\mathbf{R}(\theta_j m)$（表 3）、$\mathrm{RTF/RTFx}$（表 5）、$s_j(\theta), \mathrm{SIM\text{-}o/r}, \mathrm{SO}(3)$（表 6）、$S_{\mathrm{curv}}$（表 4）、$\mathrm{SQNR}_{\mathrm{dB}}$（表 1） |
| **T – Z** | $\mathrm{TCR}, \mathrm{tIoU}$（表 6）、$\mathrm{TTFA}$（表 5）、$T_{\mathrm{temp}}, T_g, T_{\mathrm{mix}}$（§21.1.2）、$\mathbf{u}_\tau, \mathbf{v}_\theta, w_{\mathrm{cfg}}$（表 4）、$\mathbf{V}$、$V_{\mathrm{FSQ}}$（表 2/3）、$\mathrm{VSA}, \mathrm{WER}, W_{\mathrm{FOA}}$（表 6）、$x[n], X[k,\ell]$（表 1）、$\mathbf{z}_t, \hat{\mathbf{z}}_t$（表 2） |
| **希腊 $\alpha$ – $\kappa$** | $\alpha_t(s), \beta_t(s)$（表 3）、$\bar{\alpha}_{\tau_{\mathrm{mask}}}$（表 4）、$\beta_{\mathrm{cmt}}$（表 2）、$\beta_{\mathrm{KL}}, \beta_{\mathrm{DPO}}$（§21.1.2）、$\Delta_q$（表 3）、$\Delta_{\mathrm{TRP}}$（表 5）、$\Delta_{\mathrm{sync}}$（表 6）、$\theta_{\mathrm{base}}$（表 3）、$\kappa$（表 5） |
| **希腊 $\pi$ – $\psi$** | $\pi_\theta, \pi_{\mathrm{ref}}, \pi_{\mathrm{old}}$（表 6）、$\rho_{\mathrm{len}}$（表 4）、$\rho_{\mathrm{phantom}}$（表 5）、$\rho_{\mathrm{ref}}, \rho_{\mathrm{txt}}, \rho_{j,t}$（表 6）、$\tau, \tau_{\mathrm{mask}}, \tau_{\mathrm{src}}, \tau_{\mathrm{dst}}$（表 4）、$\psi$（表 6）、$\varnothing$（表 3） |

---

<a name="sec-21-2"></a>

## 21.2 跨仓库张量轴序与实现约定桥接表（N9）

真实工程落地时，算法工程师几乎不可能从头训练全套音频编码器、编解码器、全模态语言模型与流式声码器，而是必须把来自不同机构的开源组件拼接成一条流水线——例如把 `Mimi` 编解码器接到 `Moshi` 或自定义 `Qwen` 主干，把 `Whisper` 特征提取器接到 `FunASR` 或 `ESPnet` 解码器，或者把 `F5-TTS` 流匹配速度场接入 `CosyVoice` 声码器。此时最隐蔽的线上事故并非程序崩溃，而是**形状偶然兼容、代码静默通过但声学语义完全错位**。

![图140 跨仓库音频张量轴序、流时间方向与 CFG 参数化桥接拓扑](../figures/fig140_concept_tensor_axis_bridge.png)

**三步读图 140（放大版四交界速查海报）**：

1. **先横扫顶部四幅机制微图**：从左到右依次核对四处高频交界。`交界 1` 对比 2D 梅尔谱转置 `(B_mel, L) ↔ (L, B_mel)` 与 `center=False` 因果截断；`交界 2` 以 3D 立方体演示 `(B, Q, T) → (B, T, Q)` 必用 `swap` 禁 `reshape`，以及 GQA 必用 `repeat` 禁 `tile`；`交界 3` 对比 OT-CFM 正向 $\tau: 0\to 1$、EDM 逆向 $s = 1 - \tau$ 速度反号及 $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$ 换算；`交界 4` 给出 FuMa 到 AmbiX 通道重排、$W\times\sqrt{2}$ 缩放与互补 OLA 消爆音。
2. **再自上而下对照每栏中段规则与底部红框事故**：每列中段浓缩 3 条可直接写入断言的规则，红框点出漏检引发的典型事故，例如 $T = Q$ 时 `reshape` 静默通过却令 SNR 跌破 $0\ \mathrm{dB}$，或声道错序导致声源偏转 $90^\circ$。
3. **最后落眼最底栏全局防线**：把 `F = N_fft/2 + 1`、`cu_seqlens` 变长隔离与 `T = Q` 边界单测写入仓库 CI，即可把四类静默错位拦在上线前。

<a name="sec-21-2-1"></a>

### 21.2.1 主流音频与全模态开源框架张量轴序总对照

| 数学对象与符号 | 本书纯 NumPy 规范轴序 | 主流上游开源库实际布局 | 安全桥接转换操作 | 高危静默失效场景 |
|---|---|---|---|---|
| 原始波形 $x[n]$ | `(B, C, N_sig)` | `torchaudio` / `Mimi`：`(B, C, N)`；`soundfile` / `scipy.io.wavfile`：`(N, C)` | `wav.T` 后扩维；单声道显式 `reshape(1, 1, -1)` | 把双声道 `(N, 2)` 错当 `(C, N)` 导致时间轴仅剩 2 采样点 |
| STFT 复谱 $X[k,\ell]$ | `(C, F, L_stft)` | `torch.stft` / `librosa`：`(..., F, L)`；部分自研 C++ 引擎：`(L, F)` | 固定 `F = N_fft // 2 + 1` 并用断言锁死轴长 | `center=True` 反射填充导致流式首帧泄漏未来半窗采样 |
| 对数梅尔谱 $\mathbf{M}_{\mathrm{mel}}$ | `(B, B_mel, L_stft)` | `Whisper` / `Qwen-Audio`：`(B, 80/128, L)`；`ESPnet` / `WeNet`：`(B, L, 80)` | `np.swapaxes(mel, 1, 2)` 并校验 `B_mel` 与 `HTK/Slaney` 标度 | 混用 HTK 与 Slaney 导致低频共振峰整体错位 $2\sim 3$ 频带 |
| 离散音频 token $a_{t,q}$ | `(B, T, Q)`（时间优先） | `EnCodec` / `DAC` / `Mimi`：`(B, Q, T)`；`Moshi` LM / `Qwen-TTS`：`(B, T, Q)` | 强制 `np.swapaxes(codes, 1, 2)`，禁止 `reshape` | $T = Q$ 时 `reshape` 静默通过，重建 SNR 跌破 $0\ \mathrm{dB}$ |
| Transformer 隐状态 $\mathbf{h}_t$ | `(B, T, d_model)` | `HF Transformers`：`(B, T, D)`；`FlashAttention varlen`：`(T_total, D)` + `cu_seqlens` | 拆包时按 `cu_seqlens` 逐样本还原，核对 `max_seqlen` | 跨样本注意力未传 `cu_seqlens` 引发不同说话人串音泄漏 |
| GQA 键值缓存 | `(L_lyr, 2, B, n_kv, T, d_k)` | `vLLM-Omni` PagedAttention：`(num_blocks, block_size, n_kv, d_k)`；HF：`(B, n_kv, T, d_k)` | 组展开用 `np.repeat(K, n_h // n_kv, axis=head_axis)` | 错用 `np.tile` 令一半查询头配对到错误键值头 |
| 一阶全景声 FOA | `(4, N_sig)` ACN $[W_{\mathrm{FOA}}, Y, Z, X]$ | AmbiX（ACN/SN3D）：$[W_{\mathrm{FOA}}, Y, Z, X]$；FuMa：$[W_{\mathrm{FOA}}/\sqrt{2}, X, Y, Z]$ | 通道重排 `[0, 2, 3, 1]` 并对 FuMa $W$ 乘以 $\sqrt{2}$ | 通道未换算导致声源方位角偏转 $90^\circ$ 且俯仰角反转 |
| 3D TMRoPE 与视频帧张量 | 位置 `(3, B, T)`；视频 `(B, T_vid, C, H, W)` | `Qwen2.5/3-Omni`：位置 `(3, B, T)`；`LTX-2` / 视频 VAE：`(B, C, T_vid, H, W)` | 显式 `np.moveaxis(vid, 1, 2)` 转换 `T_vid` 与 `C`，按共享墙钟校验 `t_clk` | `T_vid` 与 `C` 错位把颜色通道当时间步，或 TMRoPE 截断致音画脱节 |
| 全双工双流音频 token $a_{t,q}^{(\mathrm{usr/sys})}$ | `(B, 2, T, Q)`（双流显式分轴） | `Moshi` / `PersonaPlex`：拼接 `(B, T, Q_usr + Q_sys)` 或 `(B, Q_tot, T)` | 先 `swapaxes` 再按 `Q_usr` 与 `Q_sys` 显式切片拆流 | 切片错位把用户流当系统流解码，触发回声复读或打断错乱 |

**变长打包与 `cu_seqlens` 直观说明**：训练或推理时把多条长短不一的音频首尾拼成一条一维长序列 `(T_total, D)`（省去大量无效 `<pad>` 算力），`cu_seqlens = [0, L1, L1 + L2, ...]` 记录每条样本的累积起止边界，告诉 FlashAttention 算子在何处切断注意力掩码、防止不同说话人互相串音。

**2×2 玩具张量切片演示：为什么 `reshape` 会静默绞碎音频码本？** 设单个样本（$B=1$）包含 $Q=2$ 层码本（第 0 层为语义流 `s`，第 1 层为声学细节流 `a`）与 $T=2$ 个时间帧，编解码器输出 `(Q=2, T=2)` 的行优先一维底层内存依次存放 `s0, s1, a0, a1`。调用 `reshape(2, 2)` 不会移动任何内存，原样切出两行，竟把第 1 帧的语义 token `s1` 误当成第 0 帧的声学 token；唯有 `swapaxes(1, 2)` 按语义重排步幅，才把同一时刻的语义与声学配对在一起：

```python
import numpy as np

# 编解码器输出 (B=1, Q=2, T=2): 行 0 为语义 [s0, s1], 行 1 为声学 [a0, a1]
codes_bqt = np.array([[["s0", "s1"], ["a0", "a1"]]])  # 底层内存: [s0, s1, a0, a1]

# ❌ 错误: reshape 仅改视图不换轴，第 0 帧变成 [s0, s1]，第 1 帧变成 [a0, a1]
bad_btq = codes_bqt.reshape(1, 2, 2)      # frame0=['s0','s1'], frame1=['a0','a1']

# ✅ 正确: swapaxes(1, 2) 真正交换 Q 与 T 轴，每帧精确配齐 (语义, 声学)
good_btq = np.swapaxes(codes_bqt, 1, 2)   # frame0=['s0','a0'], frame1=['s1','a1']
```

<a name="sec-21-2-2"></a>

### 21.2.2 跨仓数学约定精确换算公式

在代码审查与复现比对中，六类最常见的跨仓约定差异均可用闭式恒等式精确转换，彻底杜绝凭直觉猜测参数：

1. **HTK 与 Slaney 梅尔标度换算**：HTK 全频带采用单一对数曲线，而 Whisper 与 `librosa` 默认的 Slaney 标度在 $1000\ \mathrm{Hz}$ 以下为线性分段、以上为对数分段，且对每个三角滤波器施加面积归一化因子 $2 / (f_{m+1} - f_{m-1})$：

    $$\begin{aligned}
    m_{\mathrm{HTK}}(f) &= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
    m_{\mathrm{Slaney}}(f) &= \begin{cases}
    \dfrac{3 f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
    15 + \dfrac{27}{\ln 6.4}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}.
    \end{cases}
    \end{aligned} \tag{21-1}$$

2. **偶数级 FSQ 预平移取整（Mentzer 规范 vs. 第 3 章 §3.2.4 规范）**：当某维级数 $L_j$ 为偶数（例如 $L_j = 4$，半宽 $h_j = (L_j - 1)/2 = 1.5$）时，直接对 $h_j\tanh(z)$ 四舍五入只能覆盖 $\{-1, 0, +1\}$ 三个整数，丢失全部边界码点。必须采用先平移再取整，或引入 Mentzer 偏移 $\delta_j = 0.5$ 与 $\psi_j = \operatorname{atanh}(\delta_j / \tilde{h}_j)$（其中缩放因子 $1-\varepsilon$ 防止 $\tanh$ 饱和区踩在半整数跳变悬崖或越界）：

    $$\begin{aligned}
    d_j^{\mathrm{pre}} &= \operatorname{clip}\!\left(\operatorname{round}\!\bigl(h_j\tanh(z) + h_j\bigr),\; 0,\; L_j - 1\right) \in \{0, 1, \dots, L_j - 1\}, \\
    \hat{z}_j^{\mathrm{Mentzer}} &= \operatorname{round}\!\bigl(\tilde{h}_j\tanh(z + \psi_j) - \delta_j\bigr),\qquad \tilde{h}_j = \frac{(L_j - 1)(1 - \varepsilon)}{2}.
    \end{aligned} \tag{21-2}$$

3. **OT-CFM 正向时间 $\tau:0\to 1$ 与 DDPM/Rectified 逆向时间 $s:1\to 0$ 换算**：令 $s = 1 - \tau$，当从噪声 $\mathbf{x}_0$ 走向数据 $\mathbf{x}_1$ 时，两种约定下的速度场严格互为相反数：

    $$\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} = \mathbf{v}_{\mathrm{OT}}(\mathbf{x}_\tau, \tau) = -\,\mathbf{v}_{\mathrm{rev}}(\mathbf{x}_{1-s}, s) = \mathbf{x}_1 - \mathbf{x}_0 \tag{21-3}$$

4. **无分类器引导（CFG）两套等价参数化换算**：本书全局采用以无条件速度为锚点的形式 A（$w_{\mathrm{cfg}} = 1$ 为无引导）；部分扩散与音乐仓库采用以条件速度为锚点的形式 B（$\alpha_{\mathrm{cfg}} = 0$ 为无引导），二者精确换算为 $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$：

    $$\tilde{\mathbf{v}}_{\mathrm{A}}(w_{\mathrm{cfg}}) = \mathbf{v}_u + w_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u) = \mathbf{v}_c + (w_{\mathrm{cfg}} - 1)(\mathbf{v}_c - \mathbf{v}_u) = \tilde{\mathbf{v}}_{\mathrm{B}}(\alpha_{\mathrm{cfg}}) \tag{21-4}$$

5. **流式实时因子帧移归一化与队列积压律**：对窗长 $D_{\mathrm{win}}$、帧移 $D_{\mathrm{hop}}$、单步计算耗时 $T_{\mathrm{comp}}$ 的流式系统，真实实时率与持续 $T_{\mathrm{stream}}$ 秒后的累积队列滞后满足：

    $$\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{comp}}}{D_{\mathrm{hop}}} = \frac{D_{\mathrm{win}}}{D_{\mathrm{hop}}}\,\mathrm{RTF}_{\mathrm{win}}, \qquad L_{\mathrm{queue}}(T_{\mathrm{stream}}) = \max\!\left(0,\; \bigl(\mathrm{RTF}_{\mathrm{hop}} - 1\bigr)\,T_{\mathrm{stream}}\right) \tag{21-5}$$

6. **十进制比特率与二进制显存精确换算系数**：在显存核算与带宽估算中，必须严格区分 $10^3$ 幂次与 $2^{10}$ 幂次：

    $$\frac{1\ \mathrm{MiB}}{1\ \mathrm{MB}} = \frac{2^{20}}{10^6} \approx 1.048576, \qquad \frac{1\ \mathrm{GiB}}{1\ \mathrm{GB}} = \frac{2^{30}}{10^9} \approx 1.073742, \qquad \frac{1\ \mathrm{KiB/s}}{1\ \mathrm{kbps}} = \frac{8 \times 1024}{1000} = 8.192 \tag{21-6}$$

---

<a name="sec-21-3"></a>

## 21.3 全书中英双语核心术语词典与 `docs/glossary.md` 总索引（覆盖第 0～23 篇）

本节提供核心专业术语的**大白话释义与工程直觉**速查，并与全书独立标准术语表 [`docs/glossary.md`](../docs/glossary.md)（151 项词条）双向联动，作为阅读正文与撰写双语工程设计文档的统一命名基准。

> **独立完整术语表索引（[`docs/glossary.md`](../docs/glossary.md)，共 151 条 + A–Z 缩写速查）**：除本节精选的工程直觉词条外，全书完整的 **151 项**规范双语术语（含中英对照、一句话精确定义、首次出现章节与 [A–Z 英文缩写索引](../docs/glossary.md#az-index)）统一收录于 [`docs/glossary.md`](../docs/glossary.md)，按下列七大板块快速检索：

| 词条区间 | 术语表分组入口 | 覆盖章节 | 收录数 |
|---|---|---|---:|
| [`#001–#030`](../docs/glossary.md#group-1) | **一、信号处理、数学底座与听觉前端** | 第 0～2 章 | `30` |
| [`#031–#047`](../docs/glossary.md#group-2) | **二、神经音频编解码器、离散化与流式声码器** | 第 3 章 | `17` |
| [`#048–#078`](../docs/glossary.md#group-3) | **三、多流全模态主干、识别翻译、语音合成与音视频生成** | 第 4～8 章 | `31` |
| [`#079–#092`](../docs/glossary.md#group-4) | **四、数据工程、多模态预训练、偏好优化与音频强化学习** | 第 11～13 章 | `14` |
| [`#093–#109`](../docs/glossary.md#group-5) | **五、全双工口语对话与实时语音智能体工程** | 第 9～10 章 | `17` |
| [`#110–#124`](../docs/glossary.md#group-6) | **六、流式推理服务、边缘异构量化与评测基准体系** | 第 14～15 章 | `15` |
| [`#125–#151`](../docs/glossary.md#group-7) | **七、空间声学、连续扩散、安全水印、具身数字人、临床科学声学与高阶定理** | 第 16～23 章 | `27` |

#### 组 1：信号处理、听觉前端与自监督表征（第 0～2 章）

| 中文规范术语 | 英文规范术语 | 大白话释义与工程直觉 | 常用简称 | 主讲章节 |
|---|---|---|---|---|
| 奈奎斯特采样定理 / 频谱混叠 | Nyquist Sampling Theorem / Spectral Aliasing | 采样率必须高于最高频率的 2 倍，否则高频像拍车轮倒转一样折返成虚假低频噪声（如 `16 kHz` 上限 `8 kHz`） | — | Ch 0 §0.1 |
| 脉冲编码调制 / 量化信噪比 | Pulse-Code Modulation / Signal-to-Quantization-Noise Ratio | 把连续声波振幅按等距刻度取整成数字样本；每多 1 bit 精度约涨 `6.02 dB` 信噪比（16-bit 约 `98 dB`） | PCM / SQNR | Ch 0 §0.1 |
| 短时傅里叶变换 / 恒定重叠相加 | Short-Time Fourier Transform / Constant Overlap-Add | 把长音频切成重叠短窗逐帧看频率成分；还原波形时相邻窗权重叠加必须恒为常数，否则音量周期性起伏 | STFT / COLA | Ch 0 §0.2, Ch 2 |
| 对数梅尔频谱图 | Log-Mel Spectrogram | 模拟人耳“低频分辨细、高频分辨粗”的听觉特性，把能量压成对数热力图（Whisper 常用 80 或 128 频带） | Log-Mel | Ch 0 §0.2, Ch 2 |
| 倒谱均值方差归一化 | Cepstral Mean and Variance Normalization | 把每条录音的频谱特征减均值、除标准差，消除麦克风音量和录制信道差异，相当于给音频做标准化 | CMVN | Ch 2 §2.1 |
| 因果空洞一维卷积 | Causal Dilated 1D Convolution | 卷积核只看当前与过去（左侧零填充防偷看未来），并隔点采样拉长视野，是流式音频编码器的标配积木 | Causal Conv1d | Ch 0 §0.2, Ch 2 |
| 模态速率鸿沟 | Modality Rate Mismatch | 原始波形每秒上万采样点、语音帧每秒几十帧、文本每秒仅几个字，三者步频相差数个数量级的对齐难题 | — | Ch 1 §1.2 |
| 语音税（口语推理退化） | Voice Tax | 同一个大模型看文字能轻松做对数学或指令题，换成语音输入却明显变笨的推理与遵循精度落差 | — | Ch 1 §1.4, Ch 12 |
| 听觉语言模型 / 语音语言模型 | Audio Language Model / Speech Language Model | 把通用声音（含音乐、环境音）或纯人声直接当作序列输入输出的生成式基础模型 | ALM / SLM | Ch 1 §1.1 |
| 全模态语言模型 | Omni Language Model (Any-to-Any MLLM) | 单一统一主干同时听懂并实时生成文本、语音、通用音频与视频流的任意到任意多模态大模型 | OLM | Ch 1 §1.1, Ch 6 |
| 自监督语音表征学习 | Self-Supervised Speech Representation Learning | 不需要人工写转写稿，靠遮住一段音频让模型猜被遮内容（如 HuBERT、WavLM）自学音素与语义特征 | Speech SSL | Ch 2 §2.3 |
| 跨模态投影适配器 | Cross-Modal Projector / Audio Adapter | 站在音频编码器与文本 LLM 之间的“翻译桥梁”，通常把帧率下采样并投影到 LLM 隐空间维度 | Adapter | Ch 2 §2.4 |
| 连续积分激发压缩 | Continuous Integrate-and-Fire | 像滴水装满水杯就倒出一杯：逐帧累加信息权重，每凑满 `1.0` 就切出一个可变长度的语音 token 边界 | CIF | Ch 2 §2.4 |
| 滑动窗口查询变换器 | Window-Level Querying Transformer | 用固定数量的查询向量对一小段音频窗做交叉注意力，把几十帧声学特征压成寥寥几个紧凑嵌入 | Q-Former | Ch 2 §2.4 |

#### 组 2：神经音频编解码器、离散 Tokenizer 与声码器（第 3 章）

| 中文规范术语 | 英文规范术语 | 大白话释义与工程直觉 | 常用简称 | 主讲章节 |
|---|---|---|---|---|
| 向量量化变分自编码器 | Vector-Quantized Variational Autoencoder | 把连续音频特征在有限字典（码本）里找最近邻编号，从而把声波压缩成离散音频 token | VQ-VAE | Ch 3 §3.1–3.2 |
| 直通梯度估计器 | Straight-Through Estimator | 四舍五入或找最近邻本身没有导数；反向传播时直接把解码器梯度原样抄给编码器，打通端到端训练 | STE | Ch 3 §3.1–3.2 |
| 指数滑动平均码本更新 | Exponential Moving Average Codebook Update | 用历史落入该码字的特征滑动平均来更新码本中心，比直接梯度下降更稳，大幅降低训练震荡 | EMA | Ch 3 §3.1–3.2 |
| 码本坍塌 / 死码重启 | Codebook Collapse / Dead-Code Reset | 码本里大部分编号长期没人选中沦为“僵尸码”；把闲置码字重置到当前活跃特征附近即可复活利用率 | — | Ch 3 §3.1–3.2 |
| 残差向量量化 | Residual Vector Quantization | 像先画粗轮廓再逐层精修细节：第 1 层码本抓主干，后续每层专门量化上一层剩下的误差残差 | RVQ | Ch 3 §3.1–3.2 |
| 分裂残差向量量化 | Split Residual Vector Quantization | 把第 1 条码流单独拆出来学语义内容，其余残差流专管音色和音质（Mimi 编解码器的标志性设计） | Split-RVQ | Ch 3 §3.3 |
| 有限标量量化 / 无查表量化 | Finite Scalar Quantization / Lookup-Free Quantization | 不再维护显式大码本，直接把每个维度压缩到固定整数格点拼成隐式词表，天然免疫码本坍塌 | FSQ / LFQ | Ch 3 §3.1–3.2 |
| 二值球面量化 | Binary Spherical Quantization | 把特征投影到单位超球面后逐维只保留正负号（`±1`），用极简比特流严格封顶量化失真 | BSQ | Ch 3 §3.2 |
| 语义-声学解耦蒸馏 | Semantic-Acoustic Distillation | 用强语义教师模型（如 WavLM）指导第 1 层码本只记“说什么”，让深层码本专注“谁在说、怎么说” | — | Ch 3 §3.3 |
| 多分辨率频谱损失 | Multi-Resolution STFT Loss | 同时用长短不同的多个 FFT 窗口比对频谱，兼顾长窗的频率细腻度与短窗的瞬态打击感 | MR-STFT | Ch 3 §3.1 |
| 棋盘格混叠伪影 | Checkerboard Upsampling Artifacts | 转置卷积核宽不能被步幅整除时产生的周期性重叠不均，听起来像尖锐的高频金属蜂鸣杂音 | — | Ch 3 §3.5 |
| 互补重叠相加流式解码 | Complementary Overlap-Add Streaming Decoding | 流式分块合成波形时在块边缘做淡出淡入交叉混合，彻底消除分块拼接处的“咔嗒”相位爆音 | OLA | Ch 3 §3.5, Ch 14 |
| 神经声码器 | Neural Vocoder | 把梅尔谱或编解码器隐特征还原成高保真可听时域波形的最后一棒神经网络（如 HiFi-GAN、BigVGAN） | — | Ch 3 §3.5 |

#### 组 3：全模态主干、ASR、TTS、通用理解与音视频生成（第 4～8 章）

| 中文规范术语 | 英文规范术语 | 大白话释义与工程直觉 | 常用简称 | 主讲章节 |
|---|---|---|---|---|
| 分组查询注意力 | Grouped-Query Attention | 让每组多个查询头共享同一份键值（KV）头，在几乎不掉精度的前提下把流式 KV 缓存显存与带宽砍掉数倍 | GQA | Ch 0 §0.2, Ch 6 |
| 旋转位置编码 | Rotary Position Embedding | 把向量两两成对在复平面上按位置角度旋转，使点积天然只取决于两个 token 的相对距离 | RoPE | Ch 0 §0.2, Ch 6 |
| 三维时间对齐多模态旋转位置编码 | Time-Aligned Multimodal RoPE | 给文本、音频和视频帧挂上同一张物理挂钟网格（如 `40 ms` 一格），让跨模态事件按真实时间轴对齐 | TMRoPE | Ch 6 §6.3 |
| 延迟模式多流自回归 | Multi-Stream Delay Pattern | 故意把精细声学码本比粗粒度语义码本晚排几步，让模型每步并行吐全层时细层能因果看见粗层 | — | Ch 6 §6.1 |
| 层次时间-深度变换器 | Residual Quantization Transformer (Temporal + Depth) | 大脑管时间步推进、小脑专管单帧内多层码本展开的双层主干，大幅缩短长音频序列展开长度 | RQ-Transformer | Ch 6 §6.1 |
| 内部独白文本前缀 | Inner Monologue Text Prefix | 让模型开口吐出音频 token 前先默念对齐的文本 token，显著减少胡言乱语、漏字和事实幻觉 | — | Ch 6 §6.2, Ch 9 §9.3 |
| 思考者-发声者解耦双系统 | Thinker–Talker Decoupled Architecture | 把“想清楚说什么”的语义大脑（Thinker）与“低延迟发声”的声学嘴巴（Talker）拆开部署，兼顾智商与语速 | Thinker–Talker | Ch 6 §6.3 |
| 稀疏混合专家路由 | Sparse Mixture-of-Experts Routing | 每个 token 仅由门控路由器挑出少数几个前馈专家激活计算，参数扩容数倍而单步计算量不变 | MoE | Ch 6 §6.4, Ch 12–13 |
| 门控增量网络混合注意力 | Gated DeltaNet Hybrid Attention | 将线性复杂度的门控状态更新层与少量全局注意力层交替混排，在超长音视频流上省下巨量 KV 缓存 | — | Ch 6 §6.4 |
| 连接主义时序分类 | Connectionist Temporal Classification | 不需逐帧人工标字边界，借空白符把所有单调重复帧路径折叠相加来训练语音识别（如 `h_e_l_l_o`） | CTC | Ch 4 §4.1 |
| 循环神经网络换能器 | Recurrent Neural Network Transducer | 由声学编码器、文本预测网和联合网格组成，一边听音频一边流式吐字，是端侧流式 ASR 经典架构 | RNN-T | Ch 4 §4.1 |
| 逆文本归一化 | Inverse Text Normalization | 把语音识别出的口语文字整理成标准书面格式，例如把“二零二六年二十美元”转为 `2026年 $20` | ITN | Ch 4 §4.2 |
| 置换不变训练 / 串行输出训练 | Permutation Invariant / Serialized Output Training | 解决多人同时讲话“谁对应哪条标签”的歧义：前者枚举最优配对，后者按开口先后串成单条序列 | PIT / SOT | Ch 4 §4.4 |
| 说话人日志 / 声纹验证 | Speaker Diarization / Speaker Verification | 前者回答多人在场时“谁在什么时间说话”，后者比对两段语音声纹确认“是不是同一个人” | SD / SV | Ch 4 §4.4 |
| 最优传输条件流匹配 | Optimal-Transport Conditional Flow Matching | 让随机噪声沿笔直匀速路线直奔目标声学特征，无需迭代采样即可回归速度场，推理仅需数步 ODE | OT-CFM | Ch 5, 8 |
| 无分类器引导 / 双条件引导 | Classifier-Free Guidance / Dual-CFG | 推理时把“有条件预测减去无条件预测”的方向放大 $w_{\mathrm{cfg}}$ 倍，让生成音频更紧贴文本或画面提示 | CFG / Dual-CFG | Ch 5, 8 |
| 零样本音色克隆 | Zero-Shot Voice Cloning | 无需微调模型参数，仅给 `3～10` 秒陌生人参考录音就能用该音色朗读任意新文本 | — | Ch 5 §5.1–5.2 |
| 字素到音素转换 | Grapheme-to-Phoneme Conversion | 把书面文字翻译成准确读音音标，专治多音字与异读词（如中文“银行”与“行走”、英文 `read`） | G2P | Ch 5 §5.3 |
| 计算机辅助发音评测 | Computer-Assisted Pronunciation Training | 借助强制对齐与音素后验概率，像外语私教一样逐个音素打分并挑出发音偏误（GOP 指标） | CAPT / GOP | Ch 5 §5.4 |
| 对比语言-音频预训练 | Contrastive Language-Audio Pretraining | 用音频和文本双编码器把配对声音与描述拉近、不配对的推远，是音频检索与零样本分类基石 | CLAP | Ch 7 §7.1 |
| 语音情感与副语言识别 | Speech Emotion Recognition & Paralinguistics | 识别字面之外的喜怒哀乐、笑声、叹气、犹豫停顿与重音语气，决定对话是否富有共情力 | SER | Ch 7 §7.3 |
| 声学思维链倒置扩展 | Audio Chain-of-Thought Inverted Scaling | 音频问答中让模型写越长的文字思考过程，反而越容易遗忘原始声音细节导致答错的反直觉退化 | Audio-CoT | Ch 7 §7.4 |
| 音频机理可解释性 / 稀疏自编码器 | Mechanistic Interpretability / Audio Sparse Autoencoder | 打开音频模型黑盒，把混杂在一起的神经元激活拆成各自只响应单一概念（如男声、警笛）的稀疏特征 | AudioSAE | Ch 7 §7.5 |
| 零初始化自适应层归一化扩散变换器 | Diffusion Transformer with AdaLN-Zero | 用时间步和条件向量动态调节 Transformer 归一化缩放，并零初始化残差门控，稳训大规模音频扩散 | DiT / AdaLN-Zero | Ch 8 §8.1 |
| 提示驱动通用音频分离 | Promptable Universal Audio Separation | 像声音版“一键抠图”，按文字描述、画面框选或时间点提示从嘈杂混音中精准抽出目标音轨 | SAM Audio | Ch 8 §8.4 |

#### 组 4：全双工对话、Voice Agent 与生产工程（第 9～10 章）

| 中文规范术语 | 英文规范术语 | 大白话释义与工程直觉 | 常用简称 | 主讲章节 |
|---|---|---|---|---|
| 口语对话模型 | Spoken Dialogue Model | 跳过繁琐级联或面向实时口语轮次优化的对话模型，直接处理带有停顿、插话与语气的交互语音 | SDM | Ch 1, Ch 9 |
| 轮次构造单元 / 转换相关位置 | Turn-Constructional Unit / Transition-Relevance Place | 人类聊天中完整表意的一小句及其末尾最自然、最不显突兀的“换人接话窗口” | TCU / TRP | Ch 9 §9.1 |
| 全双工五态决策状态机 | Five-State Full-Duplex FSM (`IDLE/LISTEN/WAIT/SPEAK/DUAL`) | 像十字路口红绿灯一样明确管控空闲、倾听、等待、发言和双讲五个状态，防止乱抢话或死锁 | 5-State FSM | Ch 9 §9.1 |
| 声学语音活动检测 | Voice Activity Detection | 逐帧判断麦克风里此刻究竟是有人开口说话，还是安静或背景空调噪音的轻量前哨分类器 | VAD | Ch 9 §9.2 |
| 语义轮次结束预测 | Semantic End-of-Turn Prediction | 听懂话有没有说完，区分“想词时的半秒换气停顿”与“真正问完等你回答”，大幅减少半路抢话 | EOT | Ch 9 §9.2 |
| 非打断附和回馈词 | Backchanneling | 听别人说话时轻声回应“嗯、对、明白”来表示在听，但无意打断对方、不抢发言权 | BC | Ch 9 §9.1 |
| 自然打断与插话退让 | Barge-In & Interruption Handling | 用户在系统还没说完时突然插话，系统须在百毫秒内立刻收声停播并顺畅切换回复新意图 | Barge-In | Ch 9–10 |
| 时分复用全双工控制 | Time-Division Multiplexing Full-Duplex | 在同一条因果时间线上交替交错排列用户与系统的音频时间片，让单路自回归模型也能边听边说 | TDM | Ch 9 §9.3 |
| 连续时间马尔可夫轮次风险 | Continuous-Time Markov Chain Turn Hazard | 用瞬时跳转速率矩阵刻画沉默、用户说、系统说与双讲四态随时间演化的随机概率动力学 | CTMC | Ch 9 §9.4, App C §23.5 |
| 语音智能体 | Real-Time Voice Agent | 把实时传输、语音理解合成、工具函数调用与打断恢复拧成一体的生产级语音交互系统 | Voice Agent | Ch 1, Ch 10 |
| 小脑-大脑混合双系统 | Cerebellum–Brain Dual-System Agent (`Gander`) | 快脑（小脑）在百毫秒内先稳住口语接话与寒暄，慢脑（大脑）在后台异步查库推理再无缝汇报 | — | Ch 10 §10.1 |
| 执行代际围栏与任务账本 | Execution-Generation Fencing & `TaskLedger` | 每次用户打断就把全局代际号加一；旧代际异步工具晚返回的结果直接作废，杜绝“答非所问” | — | Ch 10 §10.1 |
| 幻影未播上下文回滚 | Phantom Unplayed Context Rollback | 被打断时把模型已经算完、但其实根本没放进用户耳朵里的音频和文字从对话历史中精准剪掉 | — | Ch 10 §10.3 |
| 丢包隐藏 / 抖动缓冲 | Packet-Loss Concealment / Jitter Buffer | 网络丢包时本地平滑补齐缺失声音碎片；抖动缓冲则蓄一小段水把忽快忽慢的语音包理平播放 | PLC / JB | Ch 10 §10.2 |
| 蓝牙免提窄带配置文件 | Bluetooth Hands-Free Profile (SCO/CVSD/mSBC) | 蓝牙耳机一开麦克风就会降级到的低带宽通话协议，把采样砍到 `8/16 kHz`，令高清音频瞬间变闷 | HFP | Ch 10 §10.2, §10.3 |
| 回声消除与回声返回损耗增强 | Acoustic Echo Cancellation / Echo Return Loss Enhancement | 从麦克风录音里扣掉自己扬声器放出的声音防止自言自语；`ERLE` 衡量回声压掉多少分贝（常需 `>15 dB`） | AEC / ERLE | Ch 10 §10.3, Ch 18 |
| 端到端语音往返延迟 | Voice-to-Voice Latency | 从用户说完最后一个音节，到耳朵听见智能体回复第一个音节的物理挂钟总耗时（流畅红线 `<500 ms`） | V2V | Ch 1, Ch 10 |

#### 组 5：数据工程、预训练、音频强化学习、流式推理、量化与评测（第 11～15 章）

| 中文规范术语 | 英文规范术语 | 大白话释义与工程直觉 | 常用简称 | 主讲章节 |
|---|---|---|---|---|
| 声学 MinHash 近似去重与 LSH 分桶 | Acoustic MinHash Near-Deduplication & LSH Banding | 给百万小时音频片段生成紧凑指纹并分桶碰撞，快速筛出高度重复的语料，避免预训练死记硬背 | MinHash / LSH | Ch 11 |
| 温度缩放多域混合采样 | Temperature-Scaled Multi-Domain Sampling | 按语料规模的 $1/T_{\mathrm{mix}}$ 次幂配比采样，适当抬高稀缺语种和场景权重、避免被大语料淹没 | — | Ch 11, Ch 12 §12.1 |
| 灾难性遗忘与文本回放 | Catastrophic Forgetting & Text Replay | 猛训语音数据容易把模型原本聪明的文本推理忘光；均衡 SFT 按 `15%～30%`、持续预训练或重音频 LoRA 约 `50%` 混回纯文本语料可稳住智商（见[§21.1.3 表 6](#sec-21-1-3)） | — | Ch 11, Ch 12 §12.1 |
| 混合低秩路由适配器 | Mixture of LoRA Experts | 为不同模态或任务挂上多组轻量低秩旁路并按输入路由激活，冻结文本主干权重防止互相打架 | MoLoRA | Ch 11, Ch 12 §12.1 |
| 直接偏好优化 / 简单偏好优化 | Direct / Simple Preference Optimization | 不用单独训练奖励模型，直接拿“好回答 vs. 差回答”成对数据拉大概率差；SimPO 还去参考模型并除句长 | DPO / SimPO | Ch 12 §12.3, App C §23.1 |
| 群体相对策略优化 | Group Relative Policy Optimization | 省去昂贵的价值网络，对同一提示采一组多条语音回答，谁分数高于本组均值就奖励谁 | GRPO | Ch 13 §13.2, App C §23.1 |
| 群体序列策略优化 | Group Sequence Policy Optimization | 把 GRPO 的逐 token 比率改成整句几何平均比率，在 E23-01 的路由抖动仿真中，线性比率方差降至原来的 1/249.5 | GSPO | Ch 13 §13.2, App C §23.1 |
| 零方差坍塌 | Zero-Variance Collapse | GRPO 同组采出的回答恰好全对或全错，大家得分一模一样导致优势全为零、整批梯度彻底躺平 | — | Ch 13 §13.2, App C §23.1 |
| 可微奖励优化（直通 Gumbel-Softmax） | Differentiable Reward Optimization | 用 Gumbel-Softmax 软化离散音频 token 采样，把冻结多任务奖励模型的梯度直接反传回语言模型 | DiffRO | Ch 13 §13.2, App C §23.1 |
| 模态锚定推理蒸馏 | Modality-Grounded Reasoning Distillation | 要求模型每一步思维链都紧扣真实听到的声学线索来蒸馏，防止光靠文本常识“闭眼瞎猜” | MGRD | Ch 7, Ch 13 §13.3 |
| 因子化动态奖励全双工对齐 | Factorized Dynamic Reward Duplex Alignment | 把全双工打分拆成响应快慢、误打断与对话内容多条独立奖励通路，各算各的账互不冲刷 | DuplexPO / FCDR | Ch 9, Ch 13 §13.3 |
| Prefill–Decode Roofline 模型 | Prefill–Decode Hardware Roofline Model | 用硬件算力天花板与显存带宽斜坡判断推理到底卡在算得慢（Prefill）还是搬权重慢（Decode） | Roofline | Ch 14 §14.1 |
| 思考-发声解耦服务与 SM 空间切分 | Disaggregated Serving & SM Spatial Partitioning | 把重算力的思考主干与轻快发声模块拆到不同 GPU 或不同流多处理器核组，互不争抢尾延迟 | — | Ch 14 §14.2 |
| 少步一致性与均值流蒸馏 | Few-Step Consistency / MeanFlow / LSD Distillation | 把原本要跑 20～50 步的流匹配 ODE 轨迹压直成 `1～4` 步直达，实现超低延迟实时语音合成 | MeanFlow / LSD | Ch 14 §14.4 |
| 滑窗 KV 淘汰与 RoPE 后缀平移 | Sliding-Window KV Eviction & RoPE Suffix Shift | 长对话显存满时丢弃最老的中间 KV 缓存，并同步平移剩余缓存的旋转位置相角以保持长稳输出 | — | Ch 14 §14.5 |
| 三子系统异构混合精度量化 | Three-Subsystem Heterogeneous Quantization | 按二阶曲率敏感度分档配位宽：庞大 LLM 主干压到 4～6 bit，娇贵的声码器末层锁在 FP16 防破音 | — | Ch 14 §14.3, App C §23.6 |
| 词义盲点（量化副语言坍塌） | Lexical Blindspot | 量化后语音转文字 WER 看似纹丝不动，实则情感、声调与微弱叹气已被悄悄磨平的隐蔽评测陷阱 | — | Ch 14 §14.3 |
| 实时率与首音抵达延迟 | Real-Time Factor / Time-to-First-Audio | `RTF` 是处理耗时除以新增音频时长（必须 `<1` 才不积压）；`TTFA` 是开口前等待第一声的延迟 | RTF / TTFA | Ch 14, Ch 15 |
| 弗雷歇音频距离 | Fréchet Audio Distance | 把真实音频与生成音频的特征拟合为高斯分布后量出的分布间距，数值越低说明音质与多样性越逼近真声 | FAD | Ch 8, Ch 15, App C §23.3 |
| 停顿接管率与回馈恢复率 | Pause Take-Over Rate / Backchannel Resumption | 衡量全双工礼仪的两把尺子：用户换气时是否误抢话（TOR 越低越好）、听完附和词能否顺畅续说（BAR） | TOR / BAR | Ch 9, Ch 15 |

#### 组 6：空间声学、连续与扩散模型、安全合规与跨域前沿（第 17～20 章）

| 中文规范术语 | 英文规范术语 | 大白话释义与工程直觉 | 常用简称 | 主讲章节 |
|---|---|---|---|---|
| 一阶全景声（AmbiX ACN/SN3D） | First-Order Ambisonics (AmbiX ACN/SN3D) | 用全向声压 `W` 加三维正交偶极 `Y, Z, X` 四通道完整记录 3D 声场，转头只需乘一个 `4×4` 旋转矩阵 | FOA | Ch 18, App C §23.4 |
| 有功声强矢量与声场扩散度 | Active Sound Intensity Vector & Diffuseness | 前者像三维罗盘直接指向声源方位，后者衡量直达声还是混响占主导（空旷直达 `0`，全向混响 `1`） | $\vec{I}_a / \psi$ | Ch 18, App C §23.4 |
| 空间声源定位与事件检测 | Sound Event Localization and Detection | 让模型一边听出“发出了什么声音”（如警笛、敲门），一边实时报出它在三维空间的方位角与俯仰角 | SELD | Ch 18, Ch 19 |
| 增强-识别失配与观测叠加 | SE–ASR Mismatch & Observation Adding | 强降噪容易把语音抹出怪异失真反而害 ASR 认错；把少量原始含噪音频重新混回（OA）可挽回识别率 | OA | Ch 18 §18.1 |
| 生成式语音增强与恢复 | Generative Speech Enhancement & Restoration | 不靠简单滤除噪声，而是用流匹配或扩散模型像“声音修复师”一样重新画回残缺、削波或失真的频段 | Gen-SE | Ch 18 §18.2 |
| 无 Tokenizer 连续潜空间语言模型 | Tokenizer-Free Continuous Latent Audio LM | 绕开离散量化带来的信息损失，直接让自回归模型借助扩散或流匹配头逐帧预测连续声学向量 | CALM / MELLE | Ch 17 §17.2 |
| 吸收态掩码离散扩散语言模型 | Absorbing-Mask Discrete Diffusion Audio LM | 从一排全 `[M]` 掩码出发，像做完形填空一样多轮并行揭开高置信音频 token，打破逐帧自回归瓶颈 | MDLM / DIFFA | Ch 17 §17.3, App C §23.2 |
| 方差缩减离散扩散偏好优化 | Variance-Reduced Preference Optimization | 给离散扩散的胜负样本共享相同随机掩码时刻并配对偶对 $(u, 1-u)$，在 E23-02 的二次曲线算例中，偏好差估计量方差降至原来的 1/12,475 | VRPO | Ch 17 §17.3, App C §23.2 |
| 音频越狱与声学提示注入 | Audio Jailbreak & Acoustic Prompt Injection | 在正常语音或背景噪音里藏入对抗扰动或隐秘指令，绕过安全护栏诱导语音模型吐出违规回复 | — | Ch 16 §16.1 |
| 局部篡改时间定位 | Partial-Spoof Temporal Forgery Localization | 不只判整段录音真假，而是精确揪出真录音里被悄悄剪接替换的那零点几秒伪造关键词（如篡改金额） | PartialSpoof | Ch 16 §16.2 |
| 编解码潜空间内生水印 | Codec-Latent / Token-Intrinsic Watermarking | 在音频生成或编解码采样阶段直接织入人耳听不出的隐秘溯源信号，经剪辑和有损压缩仍可验明真身 | — | Ch 16 §16.3 |
| 实时音频驱动数字人 | Real-Time Audio-Driven Talking Avatar | 边接收流式语音边在几十毫秒内驱动虚拟人脸口型、眨眼与倾听微表情，保持严丝合缝的唇音同步 | — | Ch 19 §19.2 |
| 具身听觉-视觉-语言-动作模型 | Embodied Audio-Vision-Language-Action Model | 把碰撞卡扣声、倒水音高与口头急停指令融入视觉-语言机器人策略，补上机械臂视觉遮挡盲区 | Audio-VLA | Ch 19 §19.5 |
| 声调 $f_0$ 坍塌与语码转换 | Tonal Pitch Collapse & Code-Switching | 低码率编码磨平汉语等语言的音高声调曲线；语码转换则指说话人在一句话内自然夹杂多门语言 | CS | Ch 3 §3.3.4, Ch 4 §4.2.5 |
| 神经语音解码与构音反演 | Neural Speech Decoding & Articulatory Inversion | 从脑电或面部肌电信号重建无声意图，或从普通录音反推舌头、嘴唇等声道构音器官的物理轨迹 | ECoG / sEMG | Ch 20 §20.2 |
| 生物声学与工业声学异常检测 | Bioacoustics & Industrial Anomaly Detection | 把音频基础模型拓展到人声之外，用于雨林鸟鸣鲸歌生态监测以及工厂轴承电机早期异响预警 | ASD | Ch 20 §20.3 |

---

<a name="sec-21-4"></a>

## 21.4 四张核心公式速查卡

本节将全书最常被翻阅的核心方程压缩为四张按子系统划分的速查卡，每条公式均保持全局符号 `N1`～`N8` 严格一致，便于复习推导、设计系统容量与现场排障。

<a name="sec-21-4-1"></a>

### 21.4.1 速查卡一：信号前端、STFT、梅尔谱与卷积感受野

1. **奈奎斯特混叠、PCM 量化信噪比与码率**：采样率 $f_s$、位深 $B_{\mathrm{bit}}$、通道数 $C$ 的原始音频与 $Q$ 级离散 token 的码率对照关系如下：

    $$\begin{aligned}
    f_{\mathrm{alias}}(f, f_s) &= \left\lvert f - \operatorname{round}\!\left(\frac{f}{f_s}\right) f_s \right\rvert, \qquad
    \mathrm{SQNR}_{\mathrm{dB}} \approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}, \\
    R_{\mathrm{PCM}} &= f_s B_{\mathrm{bit}} C, \qquad
    R_{\mathrm{aud}} = f_r \sum_{q=1}^{Q} \log_2 V_q.
    \end{aligned} \tag{21-7}$$

2. **STFT 完美重建（COLA）与稳定对数梅尔谱**：周期（DFT-even）Hann 窗在 $50\%$ 重叠（$H = N_{\mathrm{win}}/2$）下满足线性 COLA $\sum_\ell w_{\mathrm{win}}[n - \ell H] = 1.0$；若分析与合成同窗，平方和 $\sum_\ell w_{\mathrm{win}}^2[n - \ell H]$ 在 $50\%$ 重叠下于 $[0.5, 1.0]$ 振荡而不恒定，须取 $75\%$ 重叠（$25\%$ 帧移，$C = 1.5$）或 $50\%$ 重叠的根号 Hann 窗（$C = 1.0$）。对数梅尔特征采用下界钳位防止静音区负无穷与梯度爆炸：

    $$\begin{aligned}
    X[k,\ell] &= \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w_{\mathrm{win}}[n]\, e^{-\mathrm{j} 2\pi k n / N_{\mathrm{fft}}}, \\
    \mathbf{M}_{\mathrm{mel}} &= \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2,\; \varepsilon_{\mathrm{floor}}\right)\right).
    \end{aligned} \tag{21-8}$$

3. **多层 1D 卷积累积步幅、感受野与因果左填充**：给定 $L$ 层核宽 $k_l$、步幅 $s_l$、膨胀率 $d_l$，初值 $S_0 = 1, R_0 = 1$：

    $$S_l = \prod_{j=1}^{l} s_j, \qquad R_l = R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad P_{\mathrm{left}}^{(l)} = (k_l - 1)\, d_l, \qquad P_{\mathrm{right}}^{(l)} = 0 \tag{21-9}$$

<a name="sec-21-4-2"></a>

### 21.4.2 速查卡二：神经编解码、多流自回归、GQA 与 3D TMRoPE

1. **VQ-VAE 直通估计器与 RVQ 残差能量**。对该级残差分布，若每个分区的码字取条件均值，它最小化区内均方误差，因而不劣于用零向量重建。按分区概率加权，便得到式 `(21-10)` 的期望不等式。若最近邻候选含零向量，每个样本也都可以选择零，故逐样本能量不增。

    例如，残差 $0.1$ 和 $1.9$ 等概率出现。只有一个质心 $1$ 时，均方从 $(0.01+3.61)/2=1.81$ 降为 $0.81$，第一项却由 $0.01$ 升至 $0.81$。若增添零码字，第一项选零，平方误差维持 $0.01$。

    $$\begin{aligned}
    \mathbf{r}_{t,0} &= \mathbf{z}_t, \qquad a_{t,q} = \arg\min_{k} \|\mathbf{r}_{t,q-1} - \mathbf{e}_{q,k}\|_2^2, \qquad \mathbf{r}_{t,q} = \mathbf{r}_{t,q-1} - \mathbf{e}_{q,a_{t,q}}, \\
    \hat{\mathbf{z}}_t &= \mathbf{z}_t + \operatorname{sg}\!\left[\sum_{q=1}^{Q}\mathbf{e}_{q,a_{t,q}} - \mathbf{z}_t\right], \qquad \mathbb{E}\!\left[\|\mathbf{r}_{t,q}\|_2^2\right] \le \mathbb{E}\!\left[\|\mathbf{r}_{t,q-1}\|_2^2\right].
    \end{aligned} \tag{21-10}$$

2. **多流延迟模式（Delay Pattern）联合概率与流式延迟**：设第 $q$ 层码本偏移 $\Delta_q \in \mathbb{Z}_{\ge 0}$，总步数为 $T + \max_q \Delta_q$，首帧全码本可解码附加延迟为 $\max_q \Delta_q / f_r$：

    $$P(\mathbf{a}_{1:T,1:Q}) = \prod_{s=1}^{T + \Delta_{\max}} \prod_{q=1}^{Q} P\!\left(a_{s-\Delta_q,\, q} \,\Big|\, \{a_{s'-\Delta_{q'},\, q'} : s' < s\}\right) \tag{21-11}$$

3. **GQA 注意力、1D RoPE 相对位移不变性与 KV 缓存字节账本**：旋转频率 $\theta_j = \theta_{\mathrm{base}}^{-2(j-1)/d_k}$，纯文本 3D TMRoPE 取 $(t,t,t)$ 精确退化为 1D RoPE：

    $$\begin{aligned}
    \mathbf{R}(\theta_j m)^\top \mathbf{R}(\theta_j n) &= \mathbf{R}\!\bigl(\theta_j(n - m)\bigr), \\
    \mathrm{VRAM}_{\mathrm{KV}} &= 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot n_{\mathrm{kv}} \cdot T \cdot d_k \cdot \frac{b_{\mathrm{kv}}}{8}\ \mathrm{bytes}.
    \end{aligned} \tag{21-12}$$

<a name="sec-21-4-3"></a>

### 21.4.3 速查卡三：CTC/RNN-T 对齐、OT-CFM 流匹配与音频强化学习

1. **CTC 路径折叠概率与精确对数几率梯度**：扩展标签序列 $\mathbf{y}' = (\varnothing, y_1, \varnothing, \dots, y_U, \varnothing)$，前向后向求和得总似然：

    $$P(\mathbf{y}\mid \mathbf{X}) = \sum_{\boldsymbol{\pi}\in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p_{t,\pi_t}, \qquad \frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = p_{t,k} - \frac{1}{P(\mathbf{y}\mid \mathbf{X})}\sum_{s:\, y'_s = k} \alpha_t(s)\,\beta_t(s) \tag{21-13}$$

    此处与第 4 章统一采用**排他型（exclusive）**后向变量 $\beta_t(s)$，不含第 $t$ 步发射概率 $p_{t,y'_s}$；若改用 Graves 包含型定义，上式求和项须再除以 $p_{t,k}$。

2. **OT-CFM 直线流匹配与 Dual-CFG**：遵循铁律 `N2` 默认方向，流时间 $\tau \in [0, 1]$ 从高斯噪声 $\mathbf{x}_0$ 匀速直达目标数据 $\mathbf{x}_1$：

    $$\begin{aligned}
    \mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1}\!\left[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau,\tau,\mathbf{c}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\right], \\
    \tilde{\mathbf{v}} &= \mathbf{v}(\varnothing,\varnothing) + w_1\bigl(\mathbf{v}(\mathbf{c}_1,\varnothing) - \mathbf{v}(\varnothing,\varnothing)\bigr) + w_2\bigl(\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2) - \mathbf{v}(\mathbf{c}_1,\varnothing)\bigr).
    \end{aligned} \tag{21-14}$$

    **吸收态离散扩散（MDLM）ELBO（铁律 `N2` 反向时间换算）**：与 OT-CFM 相反，第 17 章 §17.3 与附录 C 式 `(23-20)` 统一采用前向掩码时间 $\tau_{\mathrm{mask}} = 1 - \tau \in [0, 1]$（$0$ 洁净 $\to 1$ 全掩码，方向与 OT-CFM 的 $\tau$ 相反）将洁净离散 token 序列 $\mathbf{x}_0$ 逐步吸收为 `[M]`，连续时间变分上界为：

    $$-\ln p_\theta(\mathbf{x}_0) \le \int_0^1 \frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i:\, x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}} -\ln p_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right]\mathrm{d}\tau_{\mathrm{mask}}.$$

3. **DPO、GRPO、GSPO 与 DiffRO 核心目标**（完整证明见附录 C §23.1）：

    $$\begin{aligned}
    \mathcal{L}_{\mathrm{DPO}}(\theta) &= -\mathbb{E}\!\left[\ln \sigma\!\left(\beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right], \\
    \hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad s_j(\theta) = \left(\frac{\pi_\theta(y_j\mid x)}{\pi_{\mathrm{old}}(y_j\mid x)}\right)^{1/|y_j|}, \\
    \frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} &= \frac{1}{T_g}\,\tilde{y}_{t,k}\!\left(\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,k}} - \sum_{v=1}^{V}\tilde{y}_{t,v}\,\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}\right).
    \end{aligned} \tag{21-15}$$

式 `(21-15)` 最后一行在软输出处求损失导数。硬前向直通估计在独热输出处求损失导数，仍使用软雅可比，偏差反例见附录 C §23.1.6。

<a name="sec-21-4-4"></a>

### 21.4.4 速查卡四：流式 Serving、异构量化、延迟队列与评测口径

1. **Roofline 算术强度与 HBM 带宽并发上限**：硬件拐点 $I^* = P_{\max}/B_{\mathrm{HBM}}$，权重与激活位宽 $b_w, b_a$ 均以比特（$\mathrm{bit}$）计（按 $b_w/8,\ b_a/8$ 折算字节），帧率 $f_r$ 下每路保持上下文长度 $S$：

    $$\begin{aligned}
    I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) &= \frac{2}{\dfrac{b_w / 8}{M} + \dfrac{b_a}{8}\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)} \\
    &= \frac{16}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)}, \\
    C_{\max} &= \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor
    \end{aligned} \tag{21-16}$$

    其中 $M$ 为单步并行处理的 batch token 总数，$d_{\mathrm{in}}, d_{\mathrm{out}}$ 为线性层输入与输出维度，$\eta_{\mathrm{bw}}$ 为有效显存带宽利用率，$W_{\mathrm{bytes}}$ 为模型权重总字节数，$K_{\mathrm{tok}} = 2 L_{\mathrm{lyr}} n_{\mathrm{kv}} d_k (b_{\mathrm{kv}}/8)$ 为单 token KV 缓存字节数。

2. **二阶海森量化损失上界、KKT 最优混合比特分配与 Kingman 排队延迟**（完整证明见附录 C §23.5–§23.6）：

    $$\begin{aligned}
    \mathbb{E}[\Delta\mathcal{L}_l] &\approx \frac{\Delta_l^2}{24}\operatorname{Tr}(\mathbf{H}_l), \qquad
    B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_m \rho_m^{N_m / N_{\mathrm{tot}}}}\right), \\
    W_q^{\mathrm{Kingman}} &\approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S].
    \end{aligned} \tag{21-17}$$

3. **音频评测核心口径与 PSD 安全 FAD**：严格区分原始参考 `SIM-o` 与重建参考 `SIM-r`，并在对称化特征分解后截断微负特征值 $\lambda_k^+ = \max(\lambda_k, 0)$：

    $$\begin{aligned}
    \mathrm{WER} &= \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}}, \qquad \mathrm{SIM\text{-}o} = \frac{\mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{orig}}}{\|\mathbf{e}_{\mathrm{gen}}\|_2 \|\mathbf{e}_{\mathrm{orig}}\|_2}, \\
    \mathrm{FAD}_{\mathrm{PSD}} &= \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\sum_{k=1}^{d}\sqrt{\lambda_k^+\!\left(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\right)}.
    \end{aligned} \tag{21-18}$$

---

<a name="sec-21-5"></a>

## 21.5 十五道数值与工程口径陷阱复算题（E21-01～E21-15）

理论公式写成纸面代码时，最昂贵的故障往往不是算法选型错误，而是**半精度溢出、静音下溢、标度偏移、轴序误改、符号反转与评测口径错配**。本节精选全模态与语音工程中复发率最高的 15 类真实陷阱，每道题均给出问题设定、错误写法与规范写法的定量对照，以及由 [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py) 确定的可复算数值。

![图83 十五类高频音频与全模态数值/约定陷阱的误差量级对比](../figures/fig83_appa_numerical_traps_error.png)

**三步读图 83**：

1. **先看左图 `(a)` 三色分层全景**：横轴标示相对危害指数，每条右侧明示真实物理/数值量级。锈红组（`E21-01–05`）覆盖前端、量化与张量内存（如 `NaN` 崩溃、梯度 $10^{12}$、`68.4%` 死码与 `-2.2 dB`）；土金组（`E21-06–10`）覆盖流匹配、RTF、单位与 `SIM`（如 `2×` 弦长反冲 `7.21`、`10 s` 积压 `2500 ms`）；深蓝组（`E21-11–15`）覆盖 CTC、因果卷积、RoPE、GQA 与 WER（高达 `100 pp` 幽灵波动）。
2. **右图 `(b)` 的排队曲线**。`E21-08` 的新增帧移为 `80 ms`。单步耗时 `100 ms` 若误除以 `320 ms` 窗长，只得 `0.31`。实际 RTF 为 `1.25`，红线在 `10 s` 内积压 $125\times(100-80)=2500\ \mathrm{ms}$。设初始队列为空且单步固定耗时 `64.8 ms`，则 RTF 为 `0.81`，绿虚线积压始终为零，每步空余 `15.2 ms`。
3. **最后放大右图 `(b)` 左上角嵌入式柱图（`E21-04` 偶数 FSQ 死码）**：当偶数级 FSQ 漏掉预平移时，单维仅损失 $1/4$ 码点，但随维度从 `1D` 增至 `6D`，死码率按 $1 - (3/4)^D$ 迅速膨胀，在 `4D` 处即飙升至标红的 `68.4%`。

作为**查阅型附录**，以下 15 张约定核对卡（保留稳定锚点 `E21-01`～`E21-15`，配“提示 / 关键一步 / 最终答案”三级折叠）面向跨仓移植或复核榜单时**按需翻查**，无需从头顺序通刷（高阶定理证明练习另见[附录 C](23_appendix-advanced-math.md)）；运行 `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a` 可一次性核验全部数值：

| 练习阶梯 | 题号范围 | 核心排查主题与跨章螺旋回链 |
|---|---|---|
| **[T1 热身] 热身直觉** | [E21-01](#e21-01)、[E21-09](#e21-09)、[E21-11](#e21-11)、[E21-15](#e21-15) | 半精度上溢、`GiB/GB` 与 `kbps`、CTC 折叠次序、WER 归一化（回链 `E04-01` / `E15-01`） |
| **[T2 推导] 手算推导** | [E21-04](#e21-04)、[E21-06](#e21-06)、[E21-07](#e21-07)、[E21-08](#e21-08)、[E21-10](#e21-10)、[E21-12](#e21-12) | 偶数 FSQ 死码、OT-CFM 符号、CFG 换算、帧移 RTF（回链 `E15-09`）、`SIM-o/r`、因果卷积 |
| **[T3 实验] 代码实验** | [E21-02](#e21-02)、[E21-03](#e21-03)、[E21-05](#e21-05)、[E21-14](#e21-14) | Log-Mel 静音梯度、HTK vs Slaney、`(B,Q,T)` `reshape` 负 SNR、GQA `tile` 错配 |
| **[T4 系统] 系统设计** | [E21-13](#e21-13) | 长上下文 RoPE 基数混用与高频退相干错相 |

<a name="sec-21-5-1"></a>

### 21.5.1 前端数值稳定性、量化与张量轴序陷阱（E21-01～E21-05）

<a id="e21-01"></a>

#### E21-01：`[T1 热身]` 半精度 Softmax 指数上溢与对数和指数稳定化

**题目**：设原始对数几率 $\mathbf{z} = [2.0, 1.0, 0.0]^\top$，在混合精度训练中因残差平移变为 $\mathbf{z} + 100$（`float16`）与 $\mathbf{z} + 1000$（`float64`）。已知 `float16` 最大有限数为 $65{,}504$。

求 `float16` 指数安全上限、直接计算 $\exp(z_i) / \sum_j \exp(z_j)$ 的故障现象，以及采用最大值平移稳定化后的参考概率与两精度最大绝对误差。

<details>
<summary>💡 提示</summary>

- **解题抓手**：求 `float16` 安全上限只需算 $\ln 65504$；Softmax 对任意常数平移具有精确不变性，即 $\exp(z_i - m) / \sum_j \exp(z_j - m)$ 与原式恒等。
- **常见误区**：以为只要把模型切成 `bfloat16` 就万事大吉——虽然 `bfloat16` 动态范围与 `float32` 相同，但直接求指数在大对数几率或交叉熵归一化中仍会产生极端下溢或精度坍塌，最大值平移始终不可省。

</details>

<details>
<summary>🔑 关键一步</summary>

`float16` 指数运算不发生上溢的临界阈值仅为 $\ln 65504 \approx 11.0899$；类似地，`float64` 临界阈值为 $\ln(1.7977 \times 10^{308}) \approx 709.78$。因此平移后的 $\mathbf{z} + 100$（`float16`）与 $\mathbf{z} + 1000$（`float64`）在朴素指数求值下全部溢成 $+\infty$，相除后双双产出 `NaN`。

</details>

<details>
<summary>✅ 最终答案</summary>

利用 Softmax 的平移不变性，先减去每行最大值 $m = \max_j z_j$，再在高精度下累加分母：

$$
\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}} = \frac{[e^0, e^{-1}, e^{-2}]_i}{1 + e^{-1} + e^{-2}} \approx [0.665241,\; 0.244728,\; 0.090031].
$$

稳定实现在 `float16` 与 `float64` 平移输入上的最大误差均为 $0.0$。凡在混合精度下计算概率归一化或交叉熵，必须始终内置最大值平移与 `float32/float64` 归约。

同理，单精度 `float32` 两步式 $\ln(\mathrm{softmax}(z)_i)$ 在 $z_i - m < -87.34$（$\ln 2^{-126}$ 正规数下界 / FTZ 清零）处触及正规数下界，越过最小次正规数 $\ln 2^{-149}\approx -103.28$ 并在 $-103.97$（$\ln 2^{-150}$）处将 $e^{z_i - m}$ 舍入为精确 `0`，产出 $\ln 0 = -\infty$。交叉熵须用融合式 $\operatorname{log\_softmax}(z)_i = (z_i - m) - \ln\sum_j e^{z_j - m}$ 保真。

```python
# ❌ 错误：直接求指数，float16 下超过 11.09 即溢出为 NaN
probs_bad = np.exp(z_fp16) / np.sum(np.exp(z_fp16))
# ✅ 正确：先升精度并减去每行最大值，平移不变且零误差
z64 = z_fp16.astype(np.float64); ex = np.exp(z64 - z64.max(axis=-1, keepdims=True))
probs_ok = ex / ex.sum(axis=-1, keepdims=True)
```

</details>

<a id="e21-02"></a>

#### E21-02：`[T3 实验]` Log-Mel 静音零点对数下溢与梯度爆炸

**题目**：某短句的梅尔帧能量序列为 $\mathbf{E} = [1.0, 0.25, 10^{-4}, 0.0]$，尾帧为精确数字静音。比较三种对数前端：（a）直接取 $\ln E$；（b）加极小常数 $\ln(E + 10^{-12})$；（c）下限钳位 $\ln\max(E, 10^{-5})$。

核算各方案的静音对数值、动态范围、$E = 0$ 处导数，以及两种安全写法对整句 CMVN 标准化后前 3 个语音帧造成的 $L_2$ 特征偏移。

<details>
<summary>💡 提示</summary>

- **解题抓手**：分别求 $\frac{\mathrm{d}}{\mathrm{d}E}\ln(E + \varepsilon) = \frac{1}{E + \varepsilon}$ 在 $E = 0$ 处的值，以及分段函数 $\ln\max(E, 10^{-5})$ 在钳位区 $E < 10^{-5}$ 内的导数。
- **常见误区**：以为加的 $\varepsilon$ 越小（如 $10^{-12}$）越精确——恰恰相反，加性常数越小，静音点对数越负、越拉偏整句 CMVN 统计量，反向传播梯度 $1/\varepsilon$ 也越大。

</details>

<details>
<summary>🔑 关键一步</summary>

直接取 $\ln 0$ 立即产生 $-\infty$，污染整批前向传播。两种防下溢策略的定量对比如下：

| 保护写法 | 静音帧对数值 | 帧内动态范围 | $E=0$ 处梯度 | 特征与训练影响 |
|---|---|---|---|---|
| 加常数 $\ln(E + 10^{-12})$ | $-27.6310\ \mathrm{nats}$ | $27.6310\ \mathrm{nats}$ | $1.0 \times 10^{12}$ | 极端负值拖偏均值方差，反向传播梯度爆炸 |
| 钳位 $\ln\max(E, 10^{-5})$ | $-11.5129\ \mathrm{nats}$ | $11.5129\ \mathrm{nats}$ | $0.0$ | 两种有限对数跨度之比约为 $2.4\times$，静音死区零梯度 |

</details>

<details>
<summary>✅ 最终答案</summary>

实测表明，极小加性常数将有效语音帧经整句 CMVN 标准化后的特征拉偏了 $0.825242$（$L_2$ 范数）。声学前端应当使用能量下限钳位（如 $10^{-5}$），兼顾动态范围收敛与数值梯度的零泄漏保护。

```python
# ❌ 错误：log(0) 得 -inf，加 1e-12 则静音梯度爆至 1e12 且拉偏 CMVN
log_bad = np.log(mel_energy + 1e-12)
# ✅ 正确：能量下限钳位，收窄动态范围且静音死区导数为 0
log_ok = np.log(np.maximum(mel_energy, 1e-5))
```

</details>

<a id="e21-03"></a>

#### E21-03：`[T3 实验]` HTK 与 Slaney 梅尔滤波器组混用偏移

**题目**：在 $f_s = 16\ \mathrm{kHz}$、$N_{\mathrm{fft}} = 512$、$B_{\mathrm{mel}} = 80$ 下，对同一段含三组共振峰（$700 / 1{,}200 / 2{,}500\ \mathrm{Hz}$、基频 $140\ \mathrm{Hz}$）的合成浊音帧分别计算 HTK 标度与 Slaney 标度（含面积归一化 $2 / (f_r - f_l)$）对数梅尔谱。

对比第 $10$ 频带中心频率、全频段最大中心频差及其频带索引、$F_1$ 能量主峰频带号以及全谱平均绝对误差（MAE）。

<details>
<summary>💡 提示</summary>

- **解题抓手**：对照式 `(21-1)` 可知，HTK 全频段对数压缩，而 Slaney 在 $1\ \mathrm{kHz}$ 以下采用线性等距分格并叠加三角面积归一化，因此低频中心频点与幅值基准会同时漂移。
- **常见误区**：只核对 `n_mels = 80` 和 `n_fft = 512` 就认为两套特征库一致，忽略了 `htk=False` 与 `norm="slaney"` 这两个默认参数开关。

</details>

<details>
<summary>🔑 关键一步</summary>

HTK 全频段沿用对数公式 $2595\log_{10}(1 + f / 700)$，而 Slaney（Whisper 默认）在 $1\ \mathrm{kHz}$ 以下线性分格、以上改用自然对数步进并乘以面积归一化因子，导致同一音频产生显著频谱漂移：

- **中心频率偏移**：第 $10$ 频带中心由 HTK 的 $285.65\ \mathrm{Hz}$ 跳升至 Slaney 的 $409.63\ \mathrm{Hz}$；全频段最大频差出现在第 $63$ 频带，高达 $262.15\ \mathrm{Hz}$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **能量峰与幅度偏移**：$700\ \mathrm{Hz}$ 的 $F_1$ 主峰由第 $21$ 频带滑移至第 $18$ 频带；叠加面积归一化缩放后，两者对数梅尔谱 MAE 达 $3.4452\ \mathrm{nats}$。

</details>

<a id="e21-04"></a>

#### E21-04：`[T2 推导]` ★ 偶数级 FSQ 先取整后平移导致的 68.36% 死码陷阱

**题目**：在连续输入 $z \in [-6, 6]$ 上实现偶数级数 $L = 4$（半宽 $h = 1.5$）的有限标量量化（FSQ）。对比四种实现：（a）直接对 $1.5\tanh(z)$ 取整；（b）对 $2.0\tanh(z)$ 取整；（c）预平移取整 $\operatorname{round}(1.5\tanh(z) + 1.5) - 1.5$；（d）Mentzer 偏移 $\psi = \operatorname{atanh}(0.5 / \tilde{h})$。

求各实现的实际量化级数、四维配置 `[4, 4, 4, 4]` 下实现（a）的死码率、预平移的对称均值误差及 Mentzer 方案在 $z = 0$ 处的输出值。

<details>
<summary>💡 提示</summary>

- **解题抓手**：对有限实数 $z$，$\tanh(z)$ 严格落在 $(-1,1)$，所以 $1.5\tanh(z)$ 达不到 $\pm1.5$。单维可达格点比例为 $3/4$，$D$ 维直积的可达比例为 $(3/4)^D$。对照**图 83(b)** 的插图与[第 3 章 §3.2.4](03_neural-codecs-tokenizers.md#sec-3-2-4)。
- **常见误区**：为凑齐 4 级而把乘数随手改成 $L/2 = 2.0$，结果在 $(-2, +2)$ 上取整吐出 $5$ 个整数，直接击穿词表索引上界。

</details>

<details>
<summary>🔑 关键一步</summary>

因为 $\tanh(z)$ 严格落在开区间 $(-1, +1)$ 内，乘以半宽 $1.5$ 后取值范围为 $(-1.5, +1.5)$，开端点测度为零，直接四舍五入永远只能产出 $\{-1, 0, +1\}$ 共 $3$ 级。在四维词表上，有效码字从 $4^4 = 256$ 萎缩至 $3^4 = 81$，死码率高达：

$$
R_{\mathrm{dead}} = \left(1 - \frac{3^4}{4^4}\right)\times 100\% = \frac{175}{256}\times 100\% = 68.3594\%.
$$

</details>

<details>
<summary>✅ 最终答案</summary>

若盲目改乘 $L / 2 = 2.0$ 再取整，则会产出 $\{-2, -1, 0, +1, +2\}$ 共 $5$ 级，直接导致嵌入表索引越界。采用预平移取整或 Mentzer 偏移后，两者均精确覆盖全部 $4$ 级：前者在 $\{-1.5, -0.5, +0.5, +1.5\}$ 上对称均值误差精确为 $0.0$，后者在 $z = 0$ 处精确输出 $0.0$，平稳避开半整数跳变悬崖。

```python
# ❌ 错误：对 (-1.5, +1.5) 直接取整仅得 {-1, 0, +1}，4D 死码率 68.36%
q_bad = np.round(1.5 * np.tanh(z))
# ✅ 正确：先加半宽 h=1.5 平移到 (0, 3) 再取整，完整覆盖 4 级码点
q_ok = np.clip(np.round(1.5 * np.tanh(z) + 1.5), 0, 3) - 1.5
```

</details>

<a id="e21-05"></a>

#### E21-05：`[T3 实验]` `(B, Q, T)` 与 `(B, T, Q)` 误用 `reshape` 触发静默负信噪比

**题目**：设某 `EnCodec / Mimi` 风格编解码器输出离散码流张量形状为 $(B, Q, T) = (2, 8, 8)$，其中 $Q = 8$ 级残差向量量化（RVQ）码本按 $0.65^q$ 几何衰减，下游声学解码器期望时间优先布局 $(B, T, Q)$。

对比误用内存视图重塑（`reshape`）与规范轴转置（`swapaxes` / `transpose`）后的 token 错配率、重建特征信噪比与无损还原误差。

<details>
<summary>💡 提示</summary>

- **解题抓手**：回顾 §21.2.1 的 $2\times 2$ 切片示例——`reshape` 只改元数据形状、不交换底层元素步幅，所以当 $Q = T$ 时把第 0 帧语义与第 1 帧语义拼成了同一帧的粗细层。
- **常见误区**：只在单元测试里用 $Q = 8,\ T = 8$ 校验输出形状是否为 `(2, 8, 8)`——形状断言完全无法揪出静默转置错位，必须使用 $Q \ne T$（如 $Q = 8,\ T = 13$）并断言元素值。

</details>

<details>
<summary>🔑 关键一步</summary>

由于码本层数 $Q = 8$ 恰好等于帧数 $T = 8$，调用 `reshape(2, 8, 8)` 不会抛出任何维度异常，却按行优先顺序将原本属于不同时间帧的粗细层码字错误交错映射。

</details>

<details>
<summary>✅ 最终答案</summary>

实测显示，这种静默错配污染了 $82.81\%$ 的 token 位置，使解码重建特征的信噪比由无穷大直接崩塌至 $-2.2324\ \mathrm{dB}$（误差功率反超真实信号功率）。换用规范转置操作后，重建误差精确归零（$0.0$）。凡涉及方阵或等长张量维度的布局切换，必须显式转置并辅以非对称维度单元测试（直观切片见 §21.2.1）。

```python
# ❌ 错误：Q==T 时 reshape 静默通过，82.81% 位置错乱且 SNR 跌至 -2.23 dB
codes_bad = codes_bqt.reshape(B, T, Q)
# ✅ 正确：显式交换 Q 轴与 T 轴，重建误差严格为 0.0
codes_ok = np.swapaxes(codes_bqt, 1, 2)  # 等价于 np.transpose(codes_bqt, (0, 2, 1))
```

</details>

<a name="sec-21-5-2"></a>

### 21.5.2 流匹配方向、CFG、实时率、单位与说话人指标陷阱（E21-06～E21-10）

<a id="e21-06"></a>

#### E21-06：`[T2 推导]` ★ OT-CFM $\tau:0\to 1$ 与 DDPM $t:1\to 0$ 速度符号反转

**题目**：设二维高斯噪声起点 $\mathbf{x}_0 = [-1.0, 0.5]^\top$，目标数据点 $\mathbf{x}_1 = [2.0, -1.5]^\top$，采用 $4$ 步 Euler 积分（步长 $\Delta \tau = 0.25$）。

按式 `(21-3)` 对比三种积分写法：（a）正向积分 $\mathbf{v}_{\mathrm{OT}} = \mathbf{x}_1 - \mathbf{x}_0$；（b）逆向减去 $\mathbf{v}_{\mathrm{rev}} = \mathbf{x}_0 - \mathbf{x}_1$；（c）将 $\mathbf{v}_{\mathrm{rev}}$ 误送入正向 `+ dt * v` 循环。求三者的终点坐标与终点误差。

<details>
<summary>💡 提示</summary>

- **解题抓手**：常速度场的 4 步 Euler 积分（$4 \times 0.25 = 1$）精确等于在起点加上整段速度向量；把反向速度加到起点上相当于沿起点做对称反射。
- **常见误区**：误以为反号只是“走回原点 $\mathbf{x}_0$”，实际上从 $\mathbf{x}_0$ 出发再走 $\mathbf{x}_0 - \mathbf{x}_1$ 会冲到镜像点 $2\mathbf{x}_0 - \mathbf{x}_1$，距真值高达 $2\times$ 弦长。

</details>

<details>
<summary>🔑 关键一步</summary>

真实路径向量 $\mathbf{x}_1 - \mathbf{x}_0 = [3.0, -2.0]^\top$，其欧氏弦长为 $\sqrt{3^2 + (-2)^2} = \sqrt{13} \approx 3.6056$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **规范写法（a）与（b）**：按式 `(21-3)` 正向累加 $\Delta\tau(\mathbf{x}_1 - \mathbf{x}_0)$ 或逆向减去 $\Delta\tau(\mathbf{x}_0 - \mathbf{x}_1)$，4 步后均精确落于 $\mathbf{x}_1 = [2.0, -1.5]^\top$，终点误差严格为 $0.0$。
- **符号反转故障（c）**：将反向速度直接送入正向循环，终点被推至镜像反点：

$$
\mathbf{x}_{\mathrm{flip}} = \mathbf{x}_0 + (\mathbf{x}_0 - \mathbf{x}_1) = 2\mathbf{x}_0 - \mathbf{x}_1 = [-4.0,\; 2.5]^\top.
$$

由此产生的终点误差 $\|\mathbf{x}_{\mathrm{flip}} - \mathbf{x}_1\|_2 = 2\|\mathbf{x}_1 - \mathbf{x}_0\|_2 = 2\sqrt{13} \approx 7.211103$，精确等于两倍弦长。混用流匹配与扩散代码库时，必须在接口文档锁定时间轴方向与速度符号。

```python
# ❌ 错误：把逆向速度 v_rev = x0 - x1 直接加进正向 +dt 循环，终点反冲 2 倍弦长
x_bad = x_bad + dt * v_rev
# ✅ 正确：正向 OT-CFM 加 (x1 - x0)，若接入逆向速度场则取负号相减
x_ok = x_ok - dt * v_rev  # 等价于 x_ok + dt * v_otcfm
```

</details>

<a id="e21-07"></a>

#### E21-07：`[T2 推导]` ★ CFG 形式 A（$w$）与形式 B（$\alpha = w - 1$）错配过引导

**题目**：给定无条件速度 $\mathbf{v}_u = [0.4, -0.2]^\top$、条件速度 $\mathbf{v}_c = [1.6, 0.8]^\top$ 及目标引导强度 $w_{\mathrm{cfg}} = 3.0$。形式 A 定义为 $\mathbf{v}_u + w(\mathbf{v}_c - \mathbf{v}_u)$，形式 B 定义为 $\mathbf{v}_c + \alpha(\mathbf{v}_c - \mathbf{v}_u)$。

按式 `(21-4)` 验证 $\alpha = w - 1$ 换算后的等价精度，并计算直接把 $w = 3.0$ 误传给形式 B、以及传入 $1.0$ 试图关闭引导时的实际生效权重与 $L_2$ 速度误差。

<details>
<summary>💡 提示</summary>

- **解题抓手**：把 $\mathbf{v}_c$ 拆写成 $\mathbf{v}_u + (\mathbf{v}_c - \mathbf{v}_u)$，代入形式 B 立即可见 $\mathbf{v}_c + \alpha(\mathbf{v}_c - \mathbf{v}_u) = \mathbf{v}_u + (\alpha + 1)(\mathbf{v}_c - \mathbf{v}_u)$，故 $w_{\mathrm{eff}} = \alpha + 1$。
- **常见误区**：消融实验关闭 CFG 时习惯性把参数设为 `1.0`——在形式 A 中 `1.0` 确实关闭引导，但在形式 B 中必须传 `0.0`。

</details>

<details>
<summary>🔑 关键一步</summary>

记差向量 $\Delta \mathbf{v} = \mathbf{v}_c - \mathbf{v}_u = [1.2, 1.0]^\top$，其模长为 $\|\Delta\mathbf{v}\|_2 = \sqrt{1.44 + 1.00} \approx 1.562050$。

</details>

<details>
<summary>✅ 最终答案</summary>

- **规范换算**：按式 `(21-4)` 向形式 B 传入 $\alpha = 3.0 - 1.0 = 2.0$，与形式 A 均给出 $[4.0, 2.8]^\top$（范数 $4.882622$），两者偏差仅为浮点舍入 $8.88 \times 10^{-16}$。
- **直接错传 $3.0$**：形式 B 实际等价于 $w_{\mathrm{eff}} = 3.0 + 1.0 = 4.0$，输出向量膨胀至 $[5.2, 3.8]^\top$（范数 $6.440497$），$L_2$ 误差精确等于 $\|\Delta\mathbf{v}\|_2 = 1.562050$，极易导致声码器高频过饱和。
- **误关引导**：向形式 B 传入 $1.0$ 期望得到无引导 $\mathbf{v}_c$，实际却悄悄施加了 $2\times$ 引导，产生同样的 $1.562050$ 误差。跨仓移植超参数前务必核实无引导对应的零点是 $1$ 还是 $0$。

```python
# ❌ 错误：直接把形式 A 的 w=3.0 传给形式 B，实际变成 w_eff=4.0 过引导
v_bad = v_c + w_target * (v_c - v_u)
# ✅ 正确：按式 (20-4) 换算 alpha = w - 1，与形式 A 精度偏差仅 8.88e-16
v_ok = v_c + (w_target - 1.0) * (v_c - v_u)
```

</details>

<a id="e21-08"></a>

#### E21-08：`[T2 推导]` 流式实时率误除重叠窗长而非新增帧移时长

**题目**：某流式语音推理模块采用重叠分帧，分析窗长 $D_{\mathrm{win}} = 320\ \mathrm{ms}$，帧移 $D_{\mathrm{hop}} = 80\ \mathrm{ms}$，实测每步计算耗时 $T_{\mathrm{comp}} = 100\ \mathrm{ms}$（进阶回链：与第 15 章 `E15-09` 红线 3 互为印证）。

对比误除窗长与按规范 `N7`（式 `(21-5)`）除帧移得到的实时率（$\mathrm{RTF}$）及倒数速率（$\mathrm{RTFx}$），并计算连续推流 $T_{\mathrm{stream}} = 10\ \mathrm{s}$ 后积压的排队死延迟。

<details>
<summary>💡 提示</summary>

- **解题抓手**：把流式解码想象成传送带——每 $80\ \mathrm{ms}$ 必然送来一块新音频，若每次处理要花 $100\ \mathrm{ms}$，则每步净欠账 $20\ \mathrm{ms}$，10 秒共有 $10000 / 80 = 125$ 步。
- **常见误区**：看到 $\mathrm{RTF}_{\mathrm{win}} = 0.3125 < 1$ 就误判为“三倍实时”，忘记了相邻重叠窗共享了 $240\ \mathrm{ms}$ 历史音频，并不代表每秒推进了 $320\ \mathrm{ms}$ 新语音（见**图 83(b)**）。

</details>

<details>
<summary>🔑 关键一步</summary>

若错误地按分析窗长归一化，会算出虚假的乐观指标：

$$
\mathrm{RTF}_{\mathrm{win}} = \frac{100}{320} = 0.3125 \quad (\mathrm{RTFx}_{\mathrm{win}} = 3.20).
$$

</details>

<details>
<summary>✅ 最终答案</summary>

但系统每 $80\ \mathrm{ms}$ 就必须消费一帧新音频，按式 `(21-5)` 除以帧移才能反映真实吞吐：

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{100}{80} = 1.2500 > 1 \quad (\mathrm{RTFx}_{\mathrm{hop}} = 0.80).
$$

由于单步净欠账 $100 - 80 = 20\ \mathrm{ms}$，在 $10\ \mathrm{s}$（共 $125$ 个帧移步）连续语音内，积压队列延迟无界攀升至：

$$
L_{\mathrm{queue}}(10\ \mathrm{s}) = (1.25 - 1.0) \times 10{,}000 = 2{,}500.0\ \mathrm{ms}.
$$

流式模块必须按新增音频时长（帧移）核算 $\mathrm{RTF}_{\mathrm{hop}}$，否则纸面“3 倍实时”的模型上线几秒即发生拥塞雪崩。

```python
# ❌ 错误：除以重叠窗长 320 ms，虚报 RTF=0.3125（假 3.2x 实时）
rtf_bad = t_comp_ms / d_win_ms
# ✅ 正确：除以新增帧移 80 ms，如实暴露 RTF=1.25 > 1（10 s 积压 2500 ms）
rtf_ok = t_comp_ms / d_hop_ms
```

</details>

<a id="e21-09"></a>

#### E21-09：`[T1 热身]` 二进制 `MiB/GiB` 与十进制 `MB/GB` 显存及码率换算失算

**题目**：（1）按式 `(21-6)` 核算 `GiB` 相对 `GB`、`MiB` 相对 `MB` 的百分比差额；若某模型服务分配了 $23.0\ \mathrm{GiB}$ 显存，却误判可装入按十进制标称的 $24\ \mathrm{GB}$ 内存池，求其实际十进制容量与溢出赤字（$\mathrm{MiB}$），同时换算 $24.5\ \mathrm{GB}$ 对应的 `GiB` 值。（2）将 `Mimi` 8 码本的 $1.1\ \mathrm{kbps}$ 码率换算为真实字节速率（$\mathrm{B/s}$），并求误当成 $1.1\ \mathrm{KiB/s}$ 时的系统放大倍数。

<details>
<summary>💡 提示</summary>

- **解题抓手**：牢记两个基本系数——$1\ \mathrm{GiB} = 1024^3 \approx 1.07374 \times 10^9\ \mathrm{B}$，而码率里的小写 `b` 是比特（bit）、大写 `B` 是字节（Byte，$1\ \mathrm{B} = 8\ \mathrm{b}$）。
- **常见误区**：把 `kbps` 中的 `k` 按 `1024` 算、或忘记除以 `8` 换算字节，瞬间把网络带宽预算算错 $8.192\times$。

</details>

<details>
<summary>🔑 关键一步</summary>

（1）由式 `(21-6)` 可得二进制相对十进制的固有溢价：`GiB` 高出 `GB` $7.3742\%$，`MiB` 高出 `MB` $4.8576\%$。据此核算显存账目：

- $24.5\ \mathrm{GB}$ 换算为二进制仅合 $24.5 \times 10^9 / 2^{30} \approx 22.8174\ \mathrm{GiB}$。
- 分配 $23.0\ \mathrm{GiB}$ 实际占用 $23.0 \times 2^{30} / 10^9 \approx 24.6961\ \mathrm{GB}$，放入十进制 $24\ \mathrm{GB}$ 池内直接触发 $(24 \times 10^9 - 23 \times 2^{30}) / 2^{20} \approx -663.82\ \mathrm{MiB}$ 的显存溢出（OOM）。

</details>

<details>
<summary>✅ 最终答案</summary>

（2）网络与编解码码率遵循十进制比特约定，$1.1\ \mathrm{kbps}$ 对应真实字节流为 $1.1 \times 1000 / 8 = 137.50\ \mathrm{B/s}$。若误当成 $1.1\ \mathrm{KiB/s} = 1{,}126.4\ \mathrm{B/s}$，流量与存储预算将被系统性放大 $1126.4 / 137.50 = 8.192\times$。

</details>

<a id="e21-10"></a>

#### E21-10：`[T2 推导]` ★ `SIM-o` 与 `SIM-r` 说话人参考基准错配虚增相似度

**题目**：在 $192$ 维单位声纹空间中，设原始参考音色为单位向量 $\mathbf{e}_o$，编解码器引入正交信道染色 $\alpha_{\mathrm{codec}} \mathbf{u}_c$（$\alpha_{\mathrm{codec}} = 0.55$），合成声学主干另引入正交误差 $\beta_{\mathrm{syn}} \mathbf{u}_s$（$\beta_{\mathrm{syn}} = 0.40$）。

其中经编解码重建的参考向量为 $\mathbf{e}_r \propto \mathbf{e}_o + \alpha_{\mathrm{codec}}\mathbf{u}_c$，合成向量为 $\mathbf{e}_g \propto \mathbf{e}_o + \alpha_{\mathrm{codec}}\mathbf{u}_c + \beta_{\mathrm{syn}}\mathbf{u}_s$。推导并计算 $\mathrm{SIM\text{-}o}$、$\mathrm{SIM\text{-}r}$ 及虚增幅度。

<details>
<summary>💡 提示</summary>

- **解题抓手**：因为 $\mathbf{e}_o, \mathbf{u}_c, \mathbf{u}_s$ 两两正交且为单位向量，各向量模长直接由勾股定理给出，内积只保留相同基底系数的乘积之和。
- **常见误区**：看到论文表里写着 `SIM = 0.94` 就直接和另一篇的 `0.83` 比较——若前者测的是 `SIM-r`（拿同款编解码器重建后的音频作参考），编解码器自身的染色失真 $\alpha_{\mathrm{codec}}^2$ 反而会被当成“相似度加分项”。

</details>

<details>
<summary>🔑 关键一步</summary>

利用 $\mathbf{e}_o$、$\mathbf{u}_c$、$\mathbf{u}_s$ 两两正交且均为单位向量，闭式求出两个余弦相似度：

$$
\mathrm{SIM\text{-}o} = \mathbf{e}_g^\top \mathbf{e}_o = \frac{1}{\sqrt{1 + \alpha_{\mathrm{codec}}^2 + \beta_{\mathrm{syn}}^2}} = \frac{1}{\sqrt{1 + 0.3025 + 0.16}} \approx 0.826898,
$$

$$
\mathrm{SIM\text{-}r} = \mathbf{e}_g^\top \mathbf{e}_r = \frac{1 + \alpha_{\mathrm{codec}}^2}{\sqrt{1 + \alpha_{\mathrm{codec}}^2}\sqrt{1 + \alpha_{\mathrm{codec}}^2 + \beta_{\mathrm{syn}}^2}} = \sqrt{1 + \alpha_{\mathrm{codec}}^2}\,\mathrm{SIM\text{-}o} \approx 0.943715.
$$

</details>

<details>
<summary>✅ 最终答案</summary>

仿真结果与解析值偏差仅 $3.33 \times 10^{-16}$。由于 $\mathbf{e}_g$ 与 $\mathbf{e}_r$ 共享同一编解码器的信道偏置 $\alpha_{\mathrm{codec}} \mathbf{u}_c$，内积中平白多出 $\alpha_{\mathrm{codec}}^2$ 的同源迎合项，将分数凭空虚抬 $+0.116817$。跨模型对比声音克隆保真度时，必须统一以原始提示音频核算 $\mathrm{SIM\text{-}o}$。

</details>

<a name="sec-21-5-3"></a>

### 21.5.3 CTC 折叠、因果卷积、RoPE 基数、GQA 广播与 WER 归一化陷阱（E21-11～E21-15）

<a id="e21-11"></a>

#### E21-11：`[T1 热身]` CTC 空白折叠顺序颠倒吞噬全部双写字母

**题目**：已知四条 CTC 帧级对齐路径（下划线表示空白符 $\varnothing$）：`["a","a","_"]`、`["a","_","a"]`、`["h","e","l","l","_","l","o"]` 与 `["b","o","_","o","k"]`。

分别按标准 CTC 折叠映射 $\mathcal{B}$（先合并相邻重复字符、再移除空白符）与错误逆序（先删空白符、再合并重复）解码四条路径，统计错误条数并解释双写字母丢失机理。

<details>
<summary>💡 提示</summary>

- **解题抓手**：拿纸笔逐条模拟两步操作，尤其盯住 `l, l, _, l` 与 `o, _, o` 中的下划线——先合并时下划线像一堵墙把左右相同字母隔开。
- **常见误区**：误把空白符 $\varnothing$ 当成普通静音占位符，觉得“先删后删都一样”——在 CTC 里它同时承担“双写字符分隔符”的角色。

</details>

<details>
<summary>🔑 关键一步</summary>

两种折叠顺序的逐例解码结果对比如下：

| 原始对齐路径 | 规范顺序（先合并再去空白） | 逆序写法（先去空白再合并） | 是否一致 |
|---|---|---|---|
| `["a","a","_"]` | `"a"` | `"a"` | 一致 |
| `["a","_","a"]` | `"aa"` | `"a"` | 错误（吞双字母） |
| `["h","e","l","l","_","l","o"]` | `"hello"` | `"helo"` | 错误（漏 `l`） |
| `["b","o","_","o","k"]` | `"book"` | `"bok"` | 错误（漏 `o`） |

</details>

<details>
<summary>✅ 最终答案</summary>

在 CTC 设计中，空白符 $\varnothing$ 的核心职责之一正是分隔相邻的同种字符（如 `l_l` 与 `o_o`）。若先滤除空白符，原本被隔开的两个独立字符立刻紧挨在一起，随后的去重步骤便将其错误合并，导致 $4$ 条中多达 $3$ 条漏字。手写解码器务必严格遵循“先去重、后删空”次序。

```python
# ❌ 错误：先去空白再合并重复，"book" 的 ["b","o","_","o","k"] 坍缩成 "bok"
no_b = [x for x in path if x != "_"]
bad = "".join(c for i, c in enumerate(no_b) if i == 0 or c != no_b[i - 1])
# ✅ 正确：先合并相邻重复字符，再移除空白符 "_"
dedup = [c for i, c in enumerate(path) if i == 0 or c != path[i - 1]]
ok = "".join(c for c in dedup if c != "_")
```

</details>

<a id="e21-12"></a>

#### E21-12：`[T2 推导]` 对称 Same 填充 1D 卷积引发 7 采样点未来泄漏

**题目**：构造三层膨胀 1D 卷积，核长与膨胀率分别为 $(3,1)$、$(3,2)$、$(3,4)$。用种子 `2026` 先生成长度为 $40$ 的标准正态输入，再依次生成均值为零、标准差为 $0.5$ 的三个核。取 $t_0=20$，仅在 $t_0+1$ 处加 $5.0$，形成单点脉冲扰动。

按式 `(21-9)` 对比对称 `same` 填充与严格因果左填充在 $t \le t_0$ 区间内的未来前瞻采样数、受污染步数与最大泄漏幅值。

<details>
<summary>💡 提示</summary>

- **解题抓手**：单层核宽 $k_l$、膨胀率 $d_l$ 的总填充量为 $(k_l - 1)d_l$；对称 `same` 填充向左右各分一半，三层前瞻直接线性相加。
- **常见误区**：看到 PyTorch 的 `padding="same"` 觉得很方便就直接用于流式音频——它悄悄在右侧塞入未来采样点，上线逐块流式推理时因拿不到未来帧导致音质暴跌。

</details>

<details>
<summary>🔑 关键一步</summary>

采用对称填充时，每层向右侧借用 $(k_l - 1) d_l / 2$ 个未来采样点，三层累计右前瞻为：

$$
L_{\mathrm{right}} = \frac{(3-1)\times 1}{2} + \frac{(3-1)\times 2}{2} + \frac{(3-1)\times 4}{2} = 1 + 2 + 4 = 7.
$$

</details>

<details>
<summary>✅ 最终答案</summary>

三层累计向右前瞻 $7$ 个采样点。本例中，单点脉冲影响 $t\le t_0$ 的 $7$ 个输出，泄漏峰值为 $1.410685$。若改成从 $t_0+1$ 到序列末尾每点都加 $5.0$ 的持续阶跃，受影响的位置仍有 $7$ 个，峰值变为 $5.450844$。

改按式 `(21-9)` 在每层施加严格左填充 $P_{\mathrm{left}}^{(l)} = (k_l - 1)d_l$、$P_{\mathrm{right}}^{(l)} = 0$ 后，未来脉冲无法跨越 $t_0$ 边界，$t \le t_0$ 上的最大泄漏严格为 $0.0$。

```python
# ❌ 错误：左右对称填充，三层膨胀卷积偷偷前瞻 7 个未来采样点
x_bad = np.pad(x, (pad // 2, pad // 2))
# ✅ 正确：严格因果左填充 P_left = (k - 1) * d、右侧零填充，未来泄漏为 0.0
x_ok = np.pad(x, ((k - 1) * d, 0))
```

</details>

<a id="e21-13"></a>

#### E21-13：`[T4 系统]` ★ 长上下文 RoPE 基数混用与高频退相干错相

**题目**：在 $d = 64$ 维注意力头与 $5\ \mathrm{min}$ 长度的 $25\ \mathrm{Hz}$ 音频上下文中（查询位置 $m = 4{,}000$），取相同语义向量 $\mathbf{q} = \mathbf{k}$。用 NumPy 生成 `q = np.random.default_rng(2026).normal(size=64) / 8`，再令 `k = q.copy()`。按相邻坐标两两旋转，计算未经缩放的点积。

（1）比较长窗基数 $\theta_{\mathrm{base}} = 10^6$ 与旧默认值 $\theta_{\mathrm{base}} = 10^4$ 在滞后 $1{,}024$ 与 $3{,}000$ 步处的自点积得分。（2）比较同基数与混基数（查询用 $10^6$、缓存键用 $10^4$）在位置 $100$ 与 $500$ 处的零滞后点积的绝对差。

<details>
<summary>💡 提示</summary>

- **解题抓手**：RoPE 各维角频率为 $\omega_i = \theta_{\mathrm{base}}^{-2i/d}$；当 $\mathbf{q}$ 与 $\mathbf{k}$ 使用同一基数时，旋转内积只依赖相对距离 $m - n$，而混用两套基数后绝对位置 $m$ 无法抵消。
- **常见误区**。仅给出 $\mathbf{q}=\mathbf{k}$ 无法确定数值。例如只保留第一个坐标并取值 1，首对坐标的角频率恒为 1，两种基数在滞后 3,000 步处都得 $\cos(3000)\approx-0.975682$，此时检不出混基数错误。

</details>

<details>
<summary>🔑 关键一步</summary>

（1）在位置 $m = 4{,}000$ 处，两种 RoPE 基数的长距离自相关得分如下：

| 相对滞后步数 | 长窗基数 $\theta_{\mathrm{base}} = 10^6$ | 旧默认基数 $\theta_{\mathrm{base}} = 10^4$ | 物理表现 |
|---|---|---|---|
| 滞后 $1{,}024$ 步 | $+0.703245$ | $+0.382638$ | 低基数高频分量快速失相 |
| 滞后 $3{,}000$ 步 | $+0.635807$ | $-0.164554$ | 低基数远程自相关直接翻负 |

</details>

<details>
<summary>✅ 最终答案</summary>

（2）按旋转分块展开内积：当 $\mathbf{q} = \mathbf{k}$ 且查询与键共享同一基数时，$\langle \mathbf{R}_m\mathbf{q}, \mathbf{R}_n\mathbf{k}\rangle = \sum_{i=0}^{d/2-1}\|\mathbf{q}^{(i)}\|^2\cos(\omega_i(m - n))$ 仅依赖相对滞后 $m - n$，位置 $100$ 与 $500$ 的零滞后点积差严格为 $0.0$；高频分量在 $\Delta m \gtrsim \frac{\pi}{2}\theta_{\mathrm{base}}^{2i/d}$ 处率先出现反相退相干。

一旦增量解码期混用两套基数，即使零滞后 $m = n$，各项也退化为 $\|\mathbf{q}^{(i)}\|^2\cos((\omega_i^{(q)} - \omega_i^{(k)})m)$，此时点积通常随绝对位置 $m$ 改变。位置 $100$ 与 $500$ 的点积分别约为 $0.568470$ 和 $0.607666$。先用未舍入的点积计算绝对差，再保留六位小数，得到 $0.039195$。部署长上下文模型时，推理引擎必须与训练权重逐字对齐 `rope_theta`。

</details>

<a id="e21-14"></a>

#### E21-14：`[T3 实验]` ★ GQA 键值头展开误用 `tile` 替代 `repeat` 导致半数头错配

**题目**：某分组查询注意力（GQA）层含 $n_h = 8$ 个查询头与 $n_{\mathrm{kv}} = 2$ 个键值头（每组 $4$ 个查询头共享 $1$ 个键值头），两个键值头的值特征分别恒为 $+1.0$ 与 $-3.0$。

对比规范按组重复（`np.repeat`）与误用周期平铺（`np.tile`）生成的头映射序列，找出被污染的查询头索引、查询头 $1$ 的输出变化及最大绝对误差。

<details>
<summary>💡 提示</summary>

- **解题抓手**：在纸上写出两个长度为 8 的下标数组——`repeat([0, 1], 4)` 是连续分块，`tile([0, 1], 4)` 是整串交替复制，逐位对比即可清点错配索引。
- **常见误区**：两者输出的张量形状完全相同，代码不报任何错误；在自研 C++/CUDA 注意力算子或 ONNX 导出时，必须对每个查询头的分组编号做显式单元测试。

</details>

<details>
<summary>🔑 关键一步</summary>

两种展开方式将两个键值头映射到 $8$ 个查询头的顺序截然不同：

- **规范分组展开**（`repeat`）：映射为 $[0, 0, 0, 0, 1, 1, 1, 1]$，前 $4$ 个查询头绑定值 $+1.0$，后 $4$ 个绑定值 $-3.0$；查询头 $1$ 精确输出 $+1.0$。
- **错误平铺展开**（`tile`）：映射变为交替周期 $[0, 1, 0, 1, 0, 1, 0, 1]$，直接污染索引为 $\{1, 3, 4, 6\}$ 的 $4$ 个查询头（占全部头的 $50\%$），使查询头 $1$ 翻转为 $-3.0$，最大绝对误差高达 $|1.0 - (-3.0)| = 4.0$。

</details>

<details>
<summary>✅ 最终答案</summary>

由于两类展开输出张量形状完全一致，该缺陷不会引发任何运行时报错；导出或重写注意力算子时必须对每个查询头的分组索引做显式断言。

```python
# ❌ 错误：np.tile 周期交错 [0,1,0,1,0,1,0,1]，静默污染 50% 查询头
kv_bad = np.tile(kv_heads, (1, n_h // n_kv, 1, 1))
# ✅ 正确：np.repeat 按组连续复制 [0,0,0,0,1,1,1,1]，各查询头精确对齐
kv_ok = np.repeat(kv_heads, n_h // n_kv, axis=1)
```

</details>

<a id="e21-15"></a>

#### E21-15：`[T1 热身]` 自定义正则与通用规则：高达 100 pp 的幽灵 WER 波动

**题目**：考察语义与读音完全等价的英文参考句 `"In 2026, Dr. Lee is going to buy the color kit for $20."`（原始 $N = 13$ 词）与转写结果 `"in two thousand twenty six uh doctor lee is gonna buy the colour kit for twenty dollars"`。

本题承接第 4 章 `E04-01` 与第 15 章 `E15-01`，对比原始逐词比对、基础去标点小写、为该句对临时定制的 7 条正则与第 15 章 §15.3.2 的通用 `whisper_style_normalize` 四种流水线的编辑操作与词错率（WER），说明归一化口径不同为何会让同一句对在 $100.00\%$、$0.00\%$ 与 $28.57\%$ 之间切换。

<details>
<summary>💡 提示</summary>

- **解题抓手**：逐词列出两句话里的每一处表面差异——大小写、逗号句号、阿拉伯数字 `2026`、称谓缩写 `Dr.`、口语连读 `going to / gonna`、犹豫填充词 `uh`、英美拼写 `color / colour` 以及货币 `$20`；再逐条对照两套归一化实现的行为。
- **常见误区**：把不同论文公布的 WER 直接放进同一张对比表，却没有核对各自启用了哪一版归一化脚本；更隐蔽的是为单个句对临时写死正则直至 WER 归零，再把它当作 `Whisper EnglishTextNormalizer` 的实测结果。仅靠脚本切换就能凭空差出数十甚至上百个百分点。

</details>

<details>
<summary>🔑 关键一步</summary>

同一对参考与转写文本在四套文本预处理下的实测 WER 差异悬殊：

| 文本归一化流水线 | 替换 / 删除 / 插入（$N$） | 实测 WER | 误差根源 |
|---|---|---|---|
| 原始逐词比对 | $S=9,\ D=0,\ I=4$（$N=13$） | $100.00\%$ | 大小写、标点、数字、货币、缩写与英美拼写全判错 |
| 基础去标点小写 | $S=5,\ D=1,\ I=5$（$N=13$） | $84.62\%$ | 仍将 `2026`、`Dr.`、`$20`、`colour`、`gonna` 与 `uh` 计为错词 |
| 定制 7 条正则（本题专用） | $S=0,\ D=0,\ I=0$（$N=13$） | $0.00\%$ | 逐条删除 `uh`、展开 `gonna`、把 `Dr.` 改写为 `doctor`；规则为该句对量身定制，不可跨题复用 |
| 第 15 章通用 `whisper_style_normalize` | $S=2,\ D=1,\ I=1$（$N=14$） | $28.57\%$ | 通用规则完成年份、货币与英美拼写归一，但仍保留 `uh`、`gonna` 与 `Dr.` 的差异；ITN 把 `$20` 展开为两词，故 $N=14$ |

</details>

<details>
<summary>✅ 最终答案</summary>

$0.00\%$ 只来自为该句对逐条设计的 7 条正则，并不是 Whisper 官方归一化规则，也不等同于本书第 15 章的通用规则；换用后者仍剩 4 处编辑，WER 为 $4/14 = 28.57\%$。相对原始逐词比对的 $100.00\%$，定制口径制造了 $100.00\ \mathrm{pp}$ 的幽灵波动，通用口径也仍有 $71.43\ \mathrm{pp}$。跨模型与跨论文对比 ASR 精度时，必须固定并披露同一版本的归一化脚本，禁止为个别句对临时定制规则。

</details>

下表汇总全部 15 道复算题的核验指标与快速复现方式，读者可运行 `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a` 逐行复查：

| 练习编号 | 陷阱类别 | 错用基线实测结果 | 规范修正实测结果 | 关联章节 |
|---|---|---|---|---|
| `E21-01` | Softmax 上溢 | `fp16/fp64` 均 `NaN`（指数自变量上限约 `11.09/709.78`） | 误差 `0.0`，概率 `[0.6652, 0.2447, 0.0900]` | Ch 0 §0.1 |
| `E21-02` | Log-Mel 静音下溢 | `log(0)=-inf`；`+1e-12` 导数 `1e12` | `max(E,1e-5)` 静区 `-11.51`，导数 `0.0` | Ch 0 §0.2, Ch 2 |
| `E21-03` | HTK vs. Slaney | 最大频差 `262.15 Hz`，MAE `3.45 nats` | 统一标度与面积归一化，峰位对齐 | Ch 0 §0.2, Ch 2 |
| `E21-04` | 偶数 FSQ 取整 | 仅 3 级（4D 死码 `68.36%`）或 5 级越界 | 预平移 / Mentzer 精确 4 级，对称误差 `0.0` | Ch 3 §3.1–3.2 |
| `E21-05` | `(B,Q,T)` `reshape` | 静默错配 `82.81%`，SNR `-2.23 dB` | `swapaxes(1, 2)` 零误差还原（`0.0`） | Ch 3–4 |
| `E21-06` | OT-CFM 符号反转 | 终点反冲，误差 `7.2111`（$2\times$ 弦长） | 统一 $\tau:0\to 1$ 方向，误差 `0.0` | Ch 5, 8 |
| `E21-07` | CFG $w$ vs. $w-1$ | 隐式放大至 $w=4$，误差 `1.5621` | 换算 $\alpha=w-1$，偏差 `8.88e-16` | Ch 5, 8 |
| `E21-08` | RTF 除窗长 vs. 帧移 | 虚报 `0.3125`（`3.2×` 实时） | 真实 `1.2500`，10 s 积压 `2500 ms` | Ch 1, 12, 13 |
| `E21-09` | `GiB` vs. `GB` / `kbps` | `23 GiB` 装 `24 GB` 爆 `-663.82 MiB`；`8.192×` 码率错 | 二进制算显存、十进制算码率 | Ch 3, 13 |
| `E21-10` | `SIM-o` vs. `SIM-r` | `SIM-r = 0.9437` 虚高 `+0.1168` | 统一锁定原声参考 `SIM-o = 0.8269` | Ch 3, 5, 14 |
| `E21-11` | CTC 折叠顺序 | 错删双字母（`"book"→"bok"`，`3/4` 错） | 先合并重复后去空白，`4/4` 精确 | Ch 4 §4.1 |
| `E21-12` | 因果 vs. 对称卷积 | 对称填充泄漏 7 步未来，幅值 `1.4107` | 严格左填充，未来泄漏 `0.0` | Ch 0 §0.2, Ch 2–3 |
| `E21-13` | RoPE 基数混用 | 滞后 3000 翻负 `-0.1646`，失平移不变 | 同用 $\theta_{\mathrm{base}}=10^6$，误差 `0.0` | Ch 0 §0.2, Ch 6, 13 |
| `E21-14` | GQA `tile` vs. `repeat` | 污染 4/8 查询头，误差 `4.0` | `np.repeat` 精确分组配对 | Ch 0 §0.2, Ch 6, 13 |
| `E21-15` | WER 归一化陷阱 | 原始 `100.0%` vs. 基本 `84.62%` | 通用规则 `28.57%`；定制 7 条正则 `0.0%`（仅作反例，波动 `100 pp`） | Ch 4, Ch 15 |

<a name="sec-21-5-4"></a>

### 21.5.4 四条音频评测红线与八要素定量口径速查卡

在跨章复核论文表格或验收线上语音模型时，除上述 15 项代码级约定陷阱外，所有定量性能主张还须同时满足全书统一的**四条音频评测红线**与**八要素口径检查单**（详细协议、代理校准曲线与选型树见[第 15 章](15_evaluation-benchmarks-selection.md)）。

| 核查项目 | 强制验收标准 | 典型违规反例 |
|---|---|---|
| **红线 1：听测面板边界** | 仅在同组盲听、CMOS、MUSHRA 或 Bradley-Terry 置信区间内比较主观分 | 把不同论文、不同听众面板的绝对 MOS 直接相减宣称领先 |
| **红线 2：代理指标边界** | 将 UTMOS、FAD、Whisper 裁判视作趋势辅助而非真人盲听替代 | 只看 UTMOS 上涨或混用 `SIM-r` 宣称音色克隆优于真人 |
| **红线 3：流式实时口径** | 明确标注前瞻帧数、硬件型号、并发路数与按帧移归一化之 $\mathrm{RTF}_{\mathrm{hop}}$ | 把带 $320\ \mathrm{ms}$ 前瞻且按窗长算出的 $\mathrm{RTF}_{\mathrm{win}}$ 标为严格因果实时 |
| **红线 4：伪影探针放行** | 降噪、低比特量化与低码率编解码同步核查情感、声调与高频擦音 | 仅凭文本翻译 chrF 或干净集 WER 放行量化模型，忽略情感暴跌 |
| **八要素完整度** | 齐备数据集划分、声学条件、因果前瞻、指标方向、同条件基线、统计聚合、算力延迟与一手出处 | 仅给出单一裸分且省略文本归一化版本、采样率或置信区间 |

若团队希望把本附录全部 15 项陷阱接入持续集成门禁，可在仓库根目录执行以下零 GPU 命令并在 0.1 秒内输出完整 JSON 核验报告：

```bash
.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a
```
