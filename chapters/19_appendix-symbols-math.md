# 附录 A 全局符号基准、张量轴序桥接、术语词典与数值陷阱

🌐 **简体中文** ｜ [English](../chapters_en/19_appendix-symbols-math.md)

阅读跨越数字信号处理、神经网络架构、神经音频编解码器、最优传输流匹配、强化学习对齐与空间声学六大领域的系统教材时，最大的认知阻力往往不是单个定理本身的难度，而是同一字母在不同论文里反复变换含义。例如字母 $t$ 在扩散论文里指连续噪声时刻，在语音识别里指声学帧号，在信号处理里又指物理秒数；字母 $Q$ 在注意力公式里是查询矩阵，在残差向量量化里是码本层数，在离散扩散里又代表吸收态马尔可夫转移矩阵。

本附录是全书 24 篇主文档的**单一符号事实来源（SSOT）**与跨仓库工程查阅手册。全篇由五部分构成：§19.1 给出消除六大领域撞车的全局符号铁律 `N1`～`N9` 与完整分类符号表；§19.2 构建跨仓库张量轴序与实现约定桥接表；§19.3 提供贯通第 0～21 篇的中英双语核心术语词典；§19.4 凝练四张单页可打印的核心公式速查卡；§19.5 则通过 15 道纯 NumPy 零 GPU 数值陷阱复算题（`E19-01`～`E19-15`），把论文与开源实现中最容易静默出错的约定偏差逐一拆解并量化验证。

> **零 GPU 核验入口与使用指引**：本附录所有 15 道数值与工程约定陷阱均由纯 NumPy 核 [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py) 确定性实现，并由独立校验入口 [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py) 在 40 毫秒内完成全部断言验证。工程团队在接入新编解码器、移植流匹配推理循环或对比外部评测榜单前，建议优先检索 §19.2 与 §19.5 核对轴序、流时间方向与归一化口径。

---

<a name="sec-19-1"></a>

## 19.1 全书权威全局符号基准（N1–N9）与冲突消歧表

本节集中登记全书各章共同遵守的符号规范。正文写作过程中，凡涉及跨章复用的记号均以本节定义为最终准绳；若个别章节因承接原始论文记号而在局部小节使用临时变体，该小节必在首次出现时给出与本表的显式映射关系。

<a name="sec-19-1-1"></a>

### 19.1.1 九条全局符号消歧铁律（N1–N9）

为根治多学科记号混用，本教程建立九条全局无冲突命名规则 `N1`～`N9`。规则 `N1`～`N8` 锁定正文数学排版与物理量纲，规则 `N9` 专门桥接公式下标顺序与上游开源代码库的实际张量内存布局。

| 规则编号 | 规范维度 | 全书统一记号与量纲约定 | 明确排除与防混用约束 |
|---|---|---|---|
| **N1** | 离散时间与六类索引分离 | 物理连续时间 $t_{\mathrm{c}}$（$\mathrm{s}$）；波形采样点 $n\in\{0,\dots,N_{\mathrm{sig}}-1\}$（采样率 $f_s$）；STFT 频点与帧号 $[k,\ell]$（窗长 $N_{\mathrm{win}}$、FFT 点数 $N_{\mathrm{fft}}$、帧移 $H$）；离散音频词元步 $t\in\{1,\dots,T\}$（帧率 $f_r$）；码本层 $q\in\{1,\dots,Q\}$（词元 $a_{t,q}$）；文本词元索引 $i\in\{1,\dots,I\}$（$w_i$）；RNN-T 输出标签索引 $u\in\{0,\dots,U\}$ | 不得用 $t$ 表示连续流匹配或扩散时间；不得把 $N_w$ 既当窗长又当文本词数；不得将帧号 $\ell$ 与网络层号 $\ell_{\mathrm{lyr}}$ 混写 |
| **N2** | 连续流时间与流式延迟分离 | 流匹配与连续/离散扩散时间恒记 $\tau\in[0,1]$，默认采用 OT-CFM 噪声到数据方向（$\tau=0$ 为高斯先验 $\mathbf{x}_0$，$\tau=1$ 为目标数据 $\mathbf{x}_1$）；MeanFlow 与 Shortcut 两端时间记 $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$；多流延迟偏移恒记 $\Delta\in\mathbb{Z}_{\ge 0}$（第 $q$ 层码本延迟 $\Delta_q$，物理延迟 $\Delta/f_r$） | 不得与离散词元步 $t$ 或采样索引 $n$ 混用；引用 DDPM 逆向 $t:T\to 0$ 论文时，必须在公式旁显式标明方向换算 |
| **N3** | 张量、向量、掩码与词表 | 列向量用粗体小写 $\mathbf{h}_t,\mathbf{z}_t,\mathbf{e}_{q,k}$；矩阵用粗体大写 $\mathbf{W},\mathbf{Q},\mathbf{K},\mathbf{V}$；梅尔谱矩阵记 $\mathbf{M}_{\mathrm{mel}}$；二值掩码记 $\mathbf{m}_{\mathrm{bin}}\in\{0,1\}^T$；码本向量记 $\mathbf{e}_{q,k}$ 或 $\mathbf{e}_k^{(q)}$；文本与音频词表大小分别记 $V_{\mathrm{txt}},V_{\mathrm{aud}}$（第 $q$ 级码表 $V_q$） | 仅在第 14 章与附录 C §21.4 的三维欧氏空间声学中保留顶箭头向量 $\vec{u},\vec{I}_a$；严格区分标量码本数 $Q$、查询矩阵 $\mathbf{Q}$ 与离散扩散转移阵 $\mathbf{Q}_{\mathrm{abs}}$ |
| **N4** | 双流交互与双系统上标 | 全双工对话中用户与系统双流统一使用括号上标 $^{(\mathrm{usr})},^{(\mathrm{sys})}$；Thinker–Talker 解耦主干隐状态统一使用正体上标 $\mathbf{h}^{\mathrm{think}},\mathbf{h}^{\mathrm{talk}}$ | 不使用下标 $u,s$ 区分用户与系统，以免与 RNN-T 标签下标 $u$ 及采样率下标 $s$ 发生碰撞 |
| **N5** | 引导权重、温度与强化学习 | 无分类器引导权重记 $w_{\mathrm{cfg}}\ge 1$（$w_{\mathrm{cfg}}=1$ 表示无引导）；Softmax 采样温度记 $T_{\mathrm{temp}}$，DiffRO Gumbel-Softmax 温度记 $T_g$，多域数据混合温度记 $T_{\mathrm{mix}}$；策略与参考策略记 $\pi_\theta,\pi_{\mathrm{ref}},\pi_{\mathrm{old}}$；组相对优势记 $\hat{A}_j$；各类 $\beta$ 均须带下标：$\beta_{\mathrm{cmt}},\beta_{\mathrm{KL}},\beta_{\mathrm{DPO}},\beta_\tau$ | 不得裸写无下标的 $T$ 表示温度，以免与音频序列长度 $T$ 混淆；不得裸写 $w$ 表示 CFG 权重，以免与文本词元 $w_i$ 及窗函数 $w_{\mathrm{win}}[n]$ 混淆 |
| **N6** | 声学基频、空间通道与判别器 | 基频音高恒记 $f_0$（$\mathrm{Hz}$）；一阶全景声压力通道记 $W_{\mathrm{FOA}}$；对抗训练判别器记 $\mathcal{D}_\phi$；WER 编辑距离替换、删除、插入数记 $N_S,N_D,N_I$（简写语境需注明对应非负整数计数） | 区分基频 $f_0$ 与采样率 $f_s$、词元帧率 $f_r$；区分全景声压力通道 $W_{\mathrm{FOA}}$ 与权重矩阵 $\mathbf{W}$；区分判别器 $\mathcal{D}_\phi$ 与 WER 删除数 $N_D$ |
| **N7** | 国际十进制码率、二进制显存与帧移 RTF | 音频码率与网络带宽采用十进制 `bps / kbps`（$1\ \mathrm{kbps}=1000\ \mathrm{bps}$）；显存、内存与权重文件体积采用二进制 `KiB / MiB / GiB`（$1\ \mathrm{GiB}=2^{30}\ \mathrm{B}$）；实时因子 $\mathrm{RTF}=T_{\mathrm{comp}}/D_{\mathrm{hop}}$ 严格按**新增帧移时长** $D_{\mathrm{hop}}$ 归一化，$\mathrm{RTFx}=1/\mathrm{RTF}$ | 不得把 `GiB` 混作十进制 `GB`（偏差 `7.37%`）；不得把流式处理耗时除以重叠窗长 $D_{\mathrm{win}}$ 虚报实时率；位宽 $b_w,b_{\mathrm{kv}}$ 与 PCM 位深 $B_{\mathrm{bit}}$ 分离 |
| **N8** | 数学算符与 TeX 排版卫生 | 虚数单位用正体 `\mathrm{j}`；实转置用 `^\top`，共轭转置用 `^H`；期望用 `\mathbb{E}[\cdot]`；Hadamard 逐元素乘用 `\odot`；停止梯度用 `\operatorname{sg}[\cdot]`；仅使用 `$` 与 `$$` 定界符；章内公式编号 `\tag{c-k}` 严格单调递增 | 公式内禁止任何中文汉字与中文全角标点；正体下标统一用 `\mathrm{...}`；禁用过时 `\rm` 命令与未转义下划线 |
| **N9** | 跨仓库张量轴序与实现桥接 | 本书纯 NumPy 内核默认采用时间优先布局：波形 `(B, C, N_sig)`、STFT `(C, F, L_stft)`、Log-Mel `(B, B_mel, L_stft)`、离散音频词元 `(B, T, Q)`、隐状态 `(B, T, d_model)`；凡对接外部仓库均在 §19.2 给出显式轴交换与公式换算 | 禁止使用 `reshape` 替代 `swapaxes / transpose` 转换 `(B, Q, T)` 与 `(B, T, Q)`；禁止混淆 `np.repeat` 与 `np.tile` 展开 GQA 键值头 |

<a name="sec-19-1-2"></a>

### 19.1.2 跨学科高频撞车符号总对照表

下表专门整理文献调研中撞车频率最高的 16 组字母与希腊符号，标注其在不同子领域原始论文中的冲突用法以及本书执行的唯一消歧方案。查阅外部论文或复现代码时，可将本表置于案头逐项映射。

| 原始撞车符号 | 跨领域文献常见冲突含义 | 本书唯一消歧记号 | 主要出现章节 |
|---|---|---|---|
| $t,\ \tau$ | 扩散时间 vs. 离散词元步 vs. 连续物理秒数 vs. 阵元时延差 | $t$：离散词元步；$\tau\in[0,1]$：流/扩散时间；$t_{\mathrm{c}}$：连续秒数；$\tau_{ij}$：双麦到达时延差 | 全书；Ch 14 |
| $T$ | 音频帧长 vs. Softmax 温度 vs. 混响时间 vs. 文本集合 | $T$：音频词元长度；$T_{\mathrm{temp}}$：采样温度；$T_g$：Gumbel 温度；$T_{\mathrm{mix}}$：混合温度；$T_{60}$：混响时间 | Ch 0, 4, 11, 14 |
| $w,\ W,\ \mathbf{W}$ | 文本词元 vs. STFT 窗 vs. CFG 系数 vs. 投影权重 vs. FOA 压力 | $w_i$：文本词元；$w_{\mathrm{win}}[n]$：窗函数；$w_{\mathrm{cfg}}$：引导权重；$\mathbf{W}$：权重矩阵；$W_{\mathrm{FOA}}$：全景声压力 | Ch 0, 2, 6, 8, 14 |
| $Q,\ \mathbf{Q}$ | RVQ 码本层数 vs. 注意力查询矩阵 vs. 马尔可夫生成元 | $Q$：码本层数；$\mathbf{Q}$：注意力查询矩阵；$\mathbf{Q}_{\mathrm{abs}}$：离散扩散生成元；$\mathbf{Q}_{\mathrm{ctmc}}$：轮次生成元 | Ch 0, 3, 4, 9, 15, App C |
| $B,\ b$ | 批大小 vs. PCM 位深 vs. 梅尔带数 vs. 权重量化比特 | $B$：批大小；$B_{\mathrm{bit}}$：PCM 位深；$B_{\mathrm{mel}}$：梅尔频带数；$b_w,b_{\mathrm{kv}}$：权重与 KV 比特宽 | Ch 0, 2, 12 |
| $L,\ \mathcal{L}$ | Transformer 层数 vs. 损失函数 vs. 延迟 vs. STFT 帧数 vs. FSQ 级数 | $L_{\mathrm{lyr}}$：网络层数；$\mathcal{L}$：损失函数；$L_{\mathrm{V2V}}$：端到端延迟；$L_{\mathrm{stft}}$：STFT 帧数；$L_j$：FSQ 第 $j$ 维级数 | Ch 0, 3, 10, 12 |
| $\beta$ | VQ 承诺系数 vs. RL KL 惩罚 vs. DPO 逆温 vs. 噪声调度 | $\beta_{\mathrm{cmt}}$（VQ）、$\beta_{\mathrm{KL}}$（KL 正则）、$\beta_{\mathrm{DPO}}$（DPO）、$\beta_\tau$（扩散噪声率），从不裸写 | Ch 0, 3, 11, 15, App C |
| $D,\ \mathcal{D}$ | 隐维度 vs. GAN 判别器 vs. 距离/散度 vs. WER 删除错误 | $d_{\mathrm{model}}$：模型维度；$\mathcal{D}_\phi$：判别器；$D_{\mathrm{KL}}$：KL 散度；$N_D$：WER 删除数；$D_{\mathrm{hop}}$：帧移时长 | Ch 0, 3, 5, 11, 12, 13 |
| $M,\ \mathbf{M}$ | 梅尔谱 vs. 掩码矩阵 vs. 麦克风数 vs. 说话人数 | $\mathbf{M}_{\mathrm{mel}}$：梅尔谱；$\mathbf{m}_{\mathrm{bin}}$：二值掩码；$M_{\mathrm{mic}}$：阵元数；$M_{\mathrm{spk}}$：说话人数 | Ch 0, 2, 5, 8, 14 |
| $f$ | 连续频率 vs. 采样率 vs. 词元帧率 vs. 语音基频 | $f$：频率（$\mathrm{Hz}$）；$f_s$：采样率；$f_{\mathrm{stft}}$：STFT 帧率；$f_r$：词元帧率；$f_0$：基频音高 | Ch 0, 1, 2, 3, 6, 18 |
| $r,\ \rho,\ s$ | 奖励 vs. 残差向量 vs. 重要性比率 vs. 排队利用率 | $r(x,y)$：标量奖励；$\mathbf{r}_{t,q}$：RVQ 残差；$\rho_{j,t}$：词元比率；$s_j$：GSPO 序列比率；$\rho_{\mathrm{util}}$：排队利用率 | Ch 3, 10, 11, App C |
| $\alpha$ | 余弦调度信号幅值 vs. 存活概率 vs. CTC 前向变量 vs. 采样指数 | $\alpha_\tau,\bar{\alpha}_\tau$：扩散调度/存活率；$\alpha_t(s)$：CTC 前向概率；$\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$：偏移型引导；$\alpha_{\mathrm{mix}}=1/T_{\mathrm{mix}}$ | Ch 0, 5, 8, 11, 15, App C |
| $H,\ \mathbf{H}$ | STFT 帧移 vs. 香农熵 vs. 海森矩阵 vs. 空间高度 | $H$：STFT 帧移采样点；$H(p)$：香农熵；$\mathbf{H}_\ell$：第 $\ell$ 层海森矩阵；$H_{\mathrm{img}}$：视频帧高 | Ch 0, 2, 4, 12, App C |
| $V,\ \mathcal{V}$ | 码本/词表大小 vs. 注意力值矩阵 vs. 粒子速度 | $V_{\mathrm{txt}},V_q$：词表/码本大小；$\mathbf{V}$：注意力值矩阵；$\vec{V}$：声学粒子速度矢量 | Ch 0, 3, 4, 14, App C |
| $K,\ \mathbf{K}$ | 卷积核宽 vs. 负样本数 vs. 迭代步数 vs. 注意力键矩阵 | $k_l$：第 $l$ 层卷积核宽；$K$：批大小/负例数或采样步数；$\mathbf{K}$：注意力键矩阵 | Ch 0, 2, 4, 7, 15, App C |
| $u,\ \vec{u}$ | RNN-T 输出步 vs. 条件速度场 vs. 声源单位方向矢量 | $u$：RNN-T 文本标签步；$\mathbf{u}_\tau$：OT-CFM 条件速度；$\vec{u}$：三维声源单位方向矢量 | Ch 0, 5, 6, 8, 14, App C |

<a name="sec-19-1-3"></a>

### 19.1.3 全书六大领域分层符号速查手册

为方便按章节快速检索，以下按技术模块将全书核心记号拆分为六张紧凑速查表，每条均给出精确符号、数学定义或物理含义、典型单位与首次主讲章节。

#### 1. 信号前端、时频变换与自监督表征（第 0～2 章）

| 符号 | 含义与数学定义 | 单位 / 取值域 | 归属章节 |
|---|---|---|---|
| $x[n]$ | 离散时域音频波形采样序列，$x[n]=x_{\mathrm{c}}(n/f_s)$ | 无量纲，$[-1, 1]$ | Ch 0 §0.1 |
| $f_s,\ f_{\mathrm{Nyq}}$ | 采样率与奈奎斯特频率，$f_{\mathrm{Nyq}}=f_s/2$ | $\mathrm{Hz}$（常用 $16\text{k}/24\text{k}/48\text{k}$） | Ch 0 §0.1 |
| $B_{\mathrm{bit}},\ \mathrm{SQNR}_{\mathrm{dB}}$ | 均匀 PCM 位深与满幅正弦波量化信噪比 | $\mathrm{bit}$；$\mathrm{dB}$ | Ch 0 §0.1 |
| $X[k,\ell]$ | 短时傅里叶变换（STFT）复频谱，频点 $k$、帧号 $\ell$ | 复数 $\mathbb{C}$ | Ch 0 §0.2, Ch 2 |
| $w_{\mathrm{win}}[n],\ N_{\mathrm{win}},\ H,\ N_{\mathrm{fft}}$ | 分析窗、窗长、帧移步长与 FFT 长度 | 采样点数 | Ch 0 §0.2, Ch 2 |
| $\mathbf{W}_{\mathrm{mel}},\ \mathbf{M}_{\mathrm{mel}},\ B_{\mathrm{mel}}$ | 三角梅尔滤波器组矩阵、对数梅尔谱与梅尔频带数 | $\mathbb{R}^{B_{\mathrm{mel}}\times (N_{\mathrm{fft}}/2+1)}$ | Ch 0 §0.2, Ch 2 |
| $k_l,\ s_l,\ d_l,\ S_l,\ R_l$ | 第 $l$ 层 1D 卷积核宽、步幅、膨胀率、累积步幅与感受野 | 正整数采样点 | Ch 0 §0.2, Ch 2 |
| $f_r,\ S_{\mathrm{stride}}$ | 编码器或编解码器输出词元帧率及总下采样步幅 $f_s/f_r$ | $\mathrm{Hz}$（常见 $5\sim 50\ \mathrm{Hz}$） | Ch 1–3 |

#### 2. 神经音频编解码器、量化与声码器（第 3 章）

| 符号 | 含义与数学定义 | 单位 / 取值域 | 归属章节 |
|---|---|---|---|
| $\mathbf{z}_t,\ \hat{\mathbf{z}}_t$ | 量化前连续隐向量与量化后重建隐向量 | $\mathbb{R}^{d_z}$ | Ch 0 §0.3, Ch 3 |
| $\mathbf{e}_{q,k},\ a_{t,q}$ | 第 $q$ 层第 $k$ 号码本向量与第 $t$ 帧离散词元编号 | $\mathbb{R}^{d_z}$；$\{1,\dots,V_q\}$ | Ch 0 §0.3, Ch 3 |
| $\mathbf{r}_{t,q}$ | RVQ 第 $q$ 级后残差，$\mathbf{r}_{t,q}=\mathbf{r}_{t,q-1}-\mathbf{e}_{q,a_{t,q}}$ | $\mathbb{R}^{d_z}$ | Ch 0 §0.3, Ch 3 |
| $\beta_{\mathrm{cmt}},\ \operatorname{sg}[\cdot]$ | VQ 承诺损失权重与直通估计停止梯度算子 | $\beta_{\mathrm{cmt}}\in[0.1,1.0]$ | Ch 0 §0.3, Ch 3 |
| $L_j,\ V_{\mathrm{FSQ}}$ | FSQ 第 $j$ 维量化级数与隐式总词表 $\prod_{j=1}^{d_{\mathrm{fsq}}} L_j$ | 正整数 | Ch 0 §0.3, Ch 3 |
| $R_{\mathrm{aud}}$ | 离散音频词元比特率，$R_{\mathrm{aud}}=f_r\sum_{q=1}^Q \log_2 V_q$ | $\mathrm{bps / kbps}$（十进制） | Ch 0 §0.1, Ch 3 |
| $\mathcal{D}_\phi,\ \mathrm{Snake}_\alpha(x)$ | GAN 多尺度/多周期判别器与周期激活 $x+\alpha^{-1}\sin^2(\alpha x)$ | 标量判别分 / 激活值 | Ch 3, Ch 12 |

#### 3. 全模态主干、注意力、位置编码与语音对齐（第 4～6 章）

| 符号 | 含义与数学定义 | 单位 / 取值域 | 归属章节 |
|---|---|---|---|
| $\mathbf{Q},\mathbf{K},\mathbf{V},\ d_k$ | 注意力查询、键、值矩阵与单头维度 $d_{\mathrm{model}}/n_h$ | $\mathbb{R}^{T\times d_k}$ | Ch 0 §0.2, Ch 4 |
| $n_h,\ n_{\mathrm{kv}},\ g_{\mathrm{gqa}}$ | 查询头数、键值头数与 GQA 分组复用倍率 $n_h/n_{\mathrm{kv}}$ | 正整数 | Ch 0 §0.2, Ch 4, 12 |
| $\mathbf{R}(\theta_j m),\ \theta_{\mathrm{base}}$ | RoPE 二维旋转矩阵与旋转频率基数（$10^4$ 或 $10^6$） | $\mathrm{SO}(2)$ 矩阵 | Ch 0 §0.2, Ch 4, 12 |
| $(t_{\mathrm{clk}}, h_{\mathrm{pos}}, w_{\mathrm{pos}})$ | 3D TMRoPE 共享物理时钟坐标（如 $40\ \mathrm{ms}$/格）与空间坐标 | 非负整数三元组 | Ch 0 §0.2, Ch 4 |
| $\Delta_q,\ \Delta_{\mathrm{ac}}$ | 多流延迟模式中第 $q$ 层码本延迟偏移步数 | $\mathbb{Z}_{\ge 0}$ 帧步 | Ch 0 §0.4, Ch 4, 9 |
| $\mathbf{h}^{\mathrm{think}},\ \mathbf{h}^{\mathrm{talk}}$ | Thinker 语义推理隐状态与 Talker 声学生成隐状态 | $\mathbb{R}^{d_{\mathrm{model}}}$ | Ch 4, Ch 10, Ch 12 |
| $\mathcal{B}(\boldsymbol{\pi}),\ \varnothing$ | CTC 多对一路径折叠映射与空白符 | 字符序列 | Ch 0 §0.4, Ch 5 |
| $\alpha_t(s),\ \beta_t(s)$ | CTC 前向与后向动态规划概率变量 | $[0, 1]$ 或对数域 | Ch 0 §0.4, Ch 5 |
| $\mathrm{AL},\ \mathrm{LAAL}$ | 同声传译平均滞后（Average Lagging）与长度自适应滞后 | 词数或 $\mathrm{ms}$ | Ch 5 §5.3 |

#### 4. 生成式流匹配、对比学习与离散扩散（第 6、7、8、15 章）

| 符号 | 含义与数学定义 | 单位 / 取值域 | 归属章节 |
|---|---|---|---|
| $\tau\in[0,1]$ | 连续流匹配与扩散归一化时间（$\tau=0$ 噪声，$\tau=1$ 数据） | 无量纲 $[0, 1]$ | Ch 0 §0.5, Ch 6, 8, 15 |
| $\mathbf{x}_\tau,\ \mathbf{u}_\tau,\ \mathbf{v}_\theta$ | OT-CFM 线性插值状态、条件速度与神经预测速度场 | $\mathbb{R}^{T\times D}$ | Ch 0 §0.5, Ch 6, 8 |
| $w_{\mathrm{cfg}},\ (w_1, w_2)$ | 单条件无分类器引导权重与 Dual-CFG 双模态权重 | $w_{\mathrm{cfg}}\ge 1$ | Ch 0 §0.5, Ch 6, 8 |
| $\rho_{\mathrm{len}},\ S_{\mathrm{curv}}$ | ODE 轨迹路径曲折度与 Rectified Flow 速度曲率泛函 | $\rho_{\mathrm{len}}\ge 1$；$S_{\mathrm{curv}}\ge 0$ | Ch 8 §8.1 |
| $\tau_{\mathrm{src}},\ \tau_{\mathrm{dst}}$ | 少步蒸馏（MeanFlow / Shortcut）起点与终点流时间 | $0\le \tau_{\mathrm{src}}\le \tau_{\mathrm{dst}}\le 1$ | Ch 12 §12.4 |
| $\mathcal{L}_{\mathrm{InfoNCE}},\ I(A;T)$ | 跨模态对比损失（CLAP）与音频-文本互信息 | $\mathrm{nats}$ | Ch 7 §7.1, App C §21.3 |
| $\mathbf{Q}_{\mathrm{abs}},\ \bar{\alpha}_\tau$ | 吸收态离散扩散转移速率生成元与洁净词元存活概率 | $\bar{\alpha}_\tau\in[0,1]$ | Ch 15 §15.2, App C §21.2 |

#### 5. 全双工对话、Voice Agent 工程与流式 Serving（第 9、10、12 章）

| 符号 | 含义与数学定义 | 单位 / 取值域 | 归属章节 |
|---|---|---|---|
| $a_{t,q}^{(\mathrm{usr})},\ a_{t,q}^{(\mathrm{sys})}$ | 全双工双流同步时钟下的用户与系统音频词元 | 离散词元索引 | Ch 9 §9.2 |
| $\Delta_{\mathrm{TRP}},\ T_{\mathrm{plan}},\ T_{\mathrm{lead}}$ | 人类轮次转换间隔、构思启动耗时与前瞻预规划提前量 | $\mathrm{ms}$ | Ch 9 §9.1 |
| $L_{\mathrm{V2V}},\ \mathrm{TTFA},\ \mathrm{ITL}$ | 端到端语音往返延迟、首音抵达延迟与块间延迟 | $\mathrm{ms}$ | Ch 1, 9, 10, 12 |
| $\rho_{\mathrm{phantom}},\ g_j$ | 打断未播幻影词元占比与 `TaskLedger` 任务主执行代际 | $[0, 1]$；$\mathbb{Z}_+$ | Ch 10 §10.1, §10.3 |
| $\mathrm{ERLE},\ c_{\mathrm{min}},\ M^*$ | 回声返回损耗增强、单分钟综合成本与自建盈亏平衡分钟量 | $\mathrm{dB}$；$\$/\mathrm{min}$；$\mathrm{min/mo}$ | Ch 10 §10.4, §10.6 |
| $I,\ I^*,\ B_{\mathrm{HBM}}$ | 算术强度、硬件屋顶拐点与显存峰值带宽 | $\mathrm{FLOP/B}$；$\mathrm{TB/s}$ | Ch 12 §12.1 |
| $C_{\max},\ \mathrm{RTF},\ \mathrm{RTFx}$ | HBM 带宽实时并发上限、帧移归一化实时率与反实时率 | 路数；无量纲 | Ch 12 §12.1, Ch 13 |
| $\mathbf{H}_\ell,\ \operatorname{Tr}(\mathbf{H}_\ell),\ \kappa$ | 第 $\ell$ 层损失海森矩阵、海森迹与激活分布峰度 | $\kappa=3$ 为高斯基线 | Ch 12 §12.3, App C §21.6 |

#### 6. 强化学习、评测指标、空间声学与前沿专题（第 11、13、14、16～18 章）

| 符号 | 含义与数学定义 | 单位 / 取值域 | 归属章节 |
|---|---|---|---|
| $\pi_\theta,\ \pi_{\mathrm{ref}},\ \pi_{\mathrm{old}}$ | 当前优化策略、冻结参考策略与采样旧策略 | 条件概率分布 | Ch 11 §11.3–11.4, App C §21.1 |
| $\hat{A}_j,\ \rho_{j,t},\ s_j(\theta)$ | GRPO 组相对优势、词元重要性比率与 GSPO 序列几何均值比率 | 实数 / 正实数 | Ch 11 §11.4, App C §21.1 |
| $\widehat{D}_{\mathrm{KL}}^{(k_3)}$ | Schulman 非负无偏 KL 估计量 $r-\ln r -1$（$r=\pi_{\mathrm{ref}}/\pi_\theta$） | $\ge 0\ \mathrm{nats}$ | Ch 11 §11.4, App C §21.1 |
| $\mathrm{WER},\ \mathrm{CER},\ \mathrm{cpWER}$ | 词错率、字错率与多说话人最优置换拼接词错率 | $\%$（$\downarrow$） | Ch 5, Ch 13 |
| $\mathrm{SIM\text{-}o},\ \mathrm{SIM\text{-}r}$ | 相对原始提示波形 vs. 相对编解码重建提示的说话人余弦相似度 | $[-1, 1]$（$\uparrow$） | Ch 3, Ch 6, Ch 13 |
| $\mathrm{FAD},\ \mathrm{FAD}_\infty$ | 高斯嵌入 Fréchet 音频距离与 $1/n$ 外推无偏渐近估计 | $\ge 0$（$\downarrow$） | Ch 8, Ch 13, App C §21.3 |
| $[W_{\mathrm{FOA}}, Y, Z, X]^\top,\ \vec{I}_a,\ \psi$ | AmbiX ACN/SN3D 一阶全景声四通道、有功声强矢量与扩散度 | $\psi\in[0,1]$ | Ch 14, App C §21.4 |
| $\mathbf{D}^{(1)}(\mathbf{R}),\ \mathrm{SO}(3)$ | 一阶 Wigner-D 空间旋转矩阵与三维特殊正交群 | $4\times 4$ 正交阵 | Ch 14, App C §21.4 |
| $\mathrm{EER},\ \mathrm{tIoU}$ | 防伪等错误率（$\mathrm{FAR}=\mathrm{FRR}$）与局部伪造时间交并比 | $\%$（$\downarrow$）；$[0,1]$（$\uparrow$） | Ch 16 |

---

<a name="sec-19-2"></a>

## 19.2 跨仓库张量轴序与实现约定桥接表（N9）

真实工程落地时，算法工程师几乎不可能从头训练全套音频编码器、编解码器、全模态语言模型与流式声码器，而是必须把来自不同机构的开源组件拼接成一条流水线——例如把 `Mimi` 编解码器接到 `Moshi` 或自定义 `Qwen` 主干，把 `Whisper` 特征提取器接到 `FunASR` 或 `ESPnet` 解码器，或者把 `F5-TTS` 流匹配速度场接入 `CosyVoice` 声码器。此时最隐蔽的线上事故并非程序崩溃，而是**形状偶然兼容、代码静默通过但声学语义完全错位**。

![图140 跨仓库音频张量轴序、流时间方向与 CFG 参数化桥接拓扑](../figures/fig140_concept_tensor_axis_bridge.png)

读 **图 140** 时，请沿数据从声卡流入到波形流出的四个交界处核查以下桥接规则：

- **波形与频谱接口**：`soundfile` 读取立体声为 `(N_sig, C)`，而 `torchaudio` 与本书内核约定 `(C, N_sig)`；梅尔谱在 `Whisper` 为 `(B, B_mel, L_stft)`，而在 `ESPnet` 与 `Kaldi` 习惯 `(B, L_stft, B_mel)`。
- **编解码器与语言模型接口**：`EnCodec`、`DAC` 与 `Mimi` 输出离散码本索引的默认轴序是码本优先 `(B, Q, T)`，而自回归多流语言模型与延迟模式排布要求时间优先 `(B, T, Q)`；当某批音频恰好满足 $T = Q$ 时，错用 `reshape` 不会抛出任何异常，却会把粗粒度语义码本与细粒度声学码本沿时间轴彻底绞碎。
- **生成式 ODE 与引导接口**：OT-CFM 沿 $\tau:0\to 1$ 正向积分 $\mathbf{v}=\mathbf{x}_1-\mathbf{x}_0$，而经典 DDPM/EDM 沿 $t:T\to 0$ 反向积分；CFG 存在 $w_{\mathrm{cfg}}$ 与 $\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$ 两套参数化。
- **空间音频声道接口**：现代空间音频 LLM 普遍采用 AmbiX（ACN/SN3D：`[W, Y, Z, X]`），而早期传统声学数据集使用 FuMa（`[W, X, Y, Z]` 且 $W$ 含 $1/\sqrt{2}$ 缩放）。

<a name="sec-19-2-1"></a>

### 19.2.1 主流音频与全模态开源框架张量轴序总对照

| 数学对象与符号 | 本书纯 NumPy 规范轴序 | 主流上游开源库实际布局 | 安全桥接转换操作 | 高危静默失效场景 |
|---|---|---|---|---|
| 原始波形 $x[n]$ | `(B, C, N_sig)` | `torchaudio` / `Mimi`：`(B, C, N)`；`soundfile` / `scipy.io.wavfile`：`(N, C)` | `wav.T` 后扩维；单声道显式 `reshape(1, 1, -1)` | 把双声道 `(N, 2)` 错当 `(C, N)` 导致时间轴仅剩 2 采样点 |
| STFT 复谱 $X[k,\ell]$ | `(C, F, L_stft)` | `torch.stft` / `librosa`：`(..., F, L)`；部分自研 C++ 引擎：`(L, F)` | 固定 `F = N_fft // 2 + 1` 并用断言锁死轴长 | `center=True` 反射填充导致流式首帧泄漏未来半窗采样 |
| 对数梅尔谱 $\mathbf{M}_{\mathrm{mel}}$ | `(B, B_mel, L_stft)` | `Whisper` / `Qwen-Audio`：`(B, 80/128, L)`；`ESPnet` / `WeNet`：`(B, L, 80)` | `np.swapaxes(mel, 1, 2)` 并校验 `B_mel` 与 `HTK/Slaney` 标度 | 混用 HTK 与 Slaney 导致低频共振峰整体错位 $2\sim 3$ 频带 |
| 离散音频词元 $a_{t,q}$ | `(B, T, Q)`（时间优先） | `EnCodec` / `DAC` / `Mimi`：`(B, Q, T)`；`Moshi` LM / `Qwen-TTS`：`(B, T, Q)` | 强制 `np.swapaxes(codes, 1, 2)`，禁止 `reshape` | $T = Q$ 时 `reshape` 静默通过，重建 SNR 跌破 $0\ \mathrm{dB}$ |
| Transformer 隐状态 $\mathbf{h}_t$ | `(B, T, d_model)` | `HF Transformers`：`(B, T, D)`；`FlashAttention varlen`：`(T_total, D)` + `cu_seqlens` | 拆包时按 `cu_seqlens` 逐样本还原，核对 `max_seqlen` | 跨样本注意力未传 `cu_seqlens` 引发不同说话人串音泄漏 |
| GQA 键值缓存 | `(L_lyr, 2, B, n_kv, T, d_k)` | `vLLM-Omni` PagedAttention：`(num_blocks, block_size, n_kv, d_k)`；HF：`(B, n_kv, T, d_k)` | 组展开用 `np.repeat(K, n_h // n_kv, axis=head_axis)` | 错用 `np.tile` 令一半查询头配对到错误键值头 |
| 一阶全景声 FOA | `(4, N_sig)` ACN `[W, Y, Z, X]` | AmbiX（ACN/SN3D）：`[W, Y, Z, X]`；FuMa：`[W/\sqrt{2}, X, Y, Z]` | 通道重排 `[0, 2, 3, 1]` 并对 FuMa $W$ 乘以 $\sqrt{2}$ | 通道未换算导致声源方位角偏转 $90^\circ$ 且俯仰角反转 |

<a name="sec-19-2-2"></a>

### 19.2.2 跨仓数学约定精确换算公式

在代码审查与复现比对中，六类最常见的跨仓约定差异均可用闭式恒等式精确转换，彻底杜绝凭直觉猜测参数：

1. **HTK 与 Slaney 梅尔标度换算**：HTK 全频带采用单一对数曲线，而 Whisper 与 `librosa` 默认的 Slaney 标度在 $1000\ \mathrm{Hz}$ 以下为线性分段、以上为对数分段，且对每个三角滤波器施加面积归一化因子 $2 / (f_{m+1} - f_{m-1})$：

$$\begin{aligned}
m_{\mathrm{HTK}}(f) &= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
m_{\mathrm{Slaney}}(f) &= \begin{cases}
\dfrac{3 f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln 6.4}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}.
\end{cases}
\end{aligned} \tag{19-1}$$

2. **偶数级 FSQ 预平移取整（Mentzer 规范 vs. 第 0 章规范）**：当某维级数 $L_j$ 为偶数（例如 $L_j = 4$，半宽 $h_j = (L_j - 1)/2 = 1.5$）时，直接对 $h_j\tanh(z)$ 四舍五入只能覆盖 $\{-1, 0, +1\}$ 三个整数，丢失全部边界码点。必须采用先平移再取整，或引入 Mentzer 偏移 $\delta_j = 0.5$ 与 $\psi_j = \operatorname{atanh}(\delta_j / \tilde{h}_j)$：

$$\begin{aligned}
d_j^{\mathrm{pre}} &= \operatorname{clip}\!\left(\operatorname{round}\!\bigl(h_j\tanh(z) + h_j\bigr),\; 0,\; L_j - 1\right) \in \{0, 1, \dots, L_j - 1\}, \\
\hat{z}_j^{\mathrm{Mentzer}} &= \operatorname{round}\!\bigl(\tilde{h}_j\tanh(z + \psi_j) - \delta_j\bigr),\qquad \tilde{h}_j = \frac{(L_j - 1)(1 - \varepsilon)}{2}.
\end{aligned} \tag{19-2}$$

3. **OT-CFM 正向时间 $\tau:0\to 1$ 与 DDPM/Rectified 逆向时间 $s:1\to 0$ 换算**：令 $s = 1 - \tau$，当从噪声 $\mathbf{x}_0$ 走向数据 $\mathbf{x}_1$ 时，两种约定下的速度场严格互为相反数：

$$\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} = \mathbf{v}_{\mathrm{OT}}(\mathbf{x}_\tau, \tau) = -\,\mathbf{v}_{\mathrm{rev}}(\mathbf{x}_{1-s}, s) = \mathbf{x}_1 - \mathbf{x}_0 \tag{19-3}$$

4. **无分类器引导（CFG）两套等价参数化换算**：本书全局采用以无条件速度为锚点的形式 A（$w_{\mathrm{cfg}} = 1$ 为无引导）；部分扩散与音乐仓库采用以条件速度为锚点的形式 B（$\alpha_{\mathrm{cfg}} = 0$ 为无引导），二者精确换算为 $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$：

$$\tilde{\mathbf{v}}_{\mathrm{A}}(w_{\mathrm{cfg}}) = \mathbf{v}_u + w_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u) = \mathbf{v}_c + (w_{\mathrm{cfg}} - 1)(\mathbf{v}_c - \mathbf{v}_u) = \tilde{\mathbf{v}}_{\mathrm{B}}(\alpha_{\mathrm{cfg}}) \tag{19-4}$$

5. **流式实时因子帧移归一化与队列积压律**：对窗长 $D_{\mathrm{win}}$、帧移 $D_{\mathrm{hop}}$、单步计算耗时 $T_{\mathrm{comp}}$ 的流式系统，真实实时率与持续 $T_{\mathrm{stream}}$ 秒后的累积队列滞后满足：

$$\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{comp}}}{D_{\mathrm{hop}}} = \frac{D_{\mathrm{win}}}{D_{\mathrm{hop}}}\,\mathrm{RTF}_{\mathrm{win}}, \qquad L_{\mathrm{queue}}(T_{\mathrm{stream}}) = \max\!\left(0,\; \bigl(\mathrm{RTF}_{\mathrm{hop}} - 1\bigr)\,T_{\mathrm{stream}}\right) \tag{19-5}$$

6. **十进制比特率与二进制显存精确换算系数**：在显存核算与带宽估算中，必须严格区分 $10^3$ 幂次与 $2^{10}$ 幂次：

$$\frac{1\ \mathrm{MiB}}{1\ \mathrm{MB}} = \frac{2^{20}}{10^6} \approx 1.048576, \qquad \frac{1\ \mathrm{GiB}}{1\ \mathrm{GB}} = \frac{2^{30}}{10^9} \approx 1.073742, \qquad \frac{1\ \mathrm{KiB/s}}{1\ \mathrm{kbps}} = \frac{8 \times 1024}{1000} = 8.192 \tag{19-6}$$

---

<a name="sec-19-3"></a>

## 19.3 全书中英双语核心术语词典（覆盖第 0～21 篇）

本词典收录全书最核心的 120 余项中英双语专业术语，按技术主题分六组排列，并标注规范英文简称与主讲归属章节（SSOT），既可作为阅读英文顶会论文时的速查表，也可作为撰写双语工程设计文档的命名基准。

#### 组 1：信号处理、听觉前端与自监督表征（第 0～2 章）

| 中文规范术语 | 英文规范术语 | 常用简称 | 主讲章节 |
|---|---|---|---|
| 奈奎斯特采样定理 / 频谱混叠 | Nyquist Sampling Theorem / Spectral Aliasing | — | Ch 0 §0.1 |
| 脉冲编码调制 / 量化信噪比 | Pulse-Code Modulation / Signal-to-Quantization-Noise Ratio | PCM / SQNR | Ch 0 §0.1 |
| 短时傅里叶变换 / 恒定重叠相加 | Short-Time Fourier Transform / Constant Overlap-Add | STFT / COLA | Ch 0 §0.2, Ch 2 |
| 对数梅尔频谱图 | Log-Mel Spectrogram | Log-Mel | Ch 0 §0.2, Ch 2 |
| 倒谱均值方差归一化 | Cepstral Mean and Variance Normalization | CMVN | Ch 2 §2.1 |
| 因果空洞一维卷积 | Causal Dilated 1D Convolution | Causal Conv1d | Ch 0 §0.2, Ch 2 |
| 模态速率鸿沟 | Modality Rate Mismatch | — | Ch 1 §1.2 |
| 语音税（口语推理退化） | Voice Tax | — | Ch 1 §1.4, Ch 11 |
| 听觉语言模型 / 语音语言模型 | Audio Language Model / Speech Language Model | ALM / SLM | Ch 1 §1.1 |
| 全模态语言模型 | Omni Language Model (Any-to-Any MLLM) | OLM | Ch 1 §1.1, Ch 4 |
| 自监督语音表征学习 | Self-Supervised Speech Representation Learning | Speech SSL | Ch 2 §2.3 |
| 跨模态投影适配器 | Cross-Modal Projector / Audio Adapter | Adapter | Ch 2 §2.5 |
| 连续积分激发压缩 | Continuous Integrate-and-Fire | CIF | Ch 2 §2.5 |
| 滑动窗口查询变换器 | Window-Level Querying Transformer | Q-Former | Ch 2 §2.5 |

#### 组 2：神经音频编解码器、离散 Tokenizer 与声码器（第 3 章）

| 中文规范术语 | 英文规范术语 | 常用简称 | 主讲章节 |
|---|---|---|---|
| 向量量化变分自编码器 | Vector-Quantized Variational Autoencoder | VQ-VAE | Ch 0 §0.3, Ch 3 |
| 直通梯度估计器 | Straight-Through Estimator | STE | Ch 0 §0.3, Ch 3 |
| 指数滑动平均码本更新 | Exponential Moving Average Codebook Update | EMA | Ch 0 §0.3, Ch 3 |
| 码本坍塌 / 死码重启 | Codebook Collapse / Dead-Code Reset | — | Ch 0 §0.3, Ch 3 |
| 残差向量量化 | Residual Vector Quantization | RVQ | Ch 0 §0.3, Ch 3 |
| 分裂残差向量量化 | Split Residual Vector Quantization | Split-RVQ | Ch 3 §3.3 |
| 有限标量量化 / 无查表量化 | Finite Scalar Quantization / Lookup-Free Quantization | FSQ / LFQ | Ch 0 §0.3, Ch 3 |
| 二值球面量化 | Binary Spherical Quantization | BSQ | Ch 3 §3.2 |
| 语义-声学解耦蒸馏 | Semantic-Acoustic Distillation | — | Ch 3 §3.3 |
| 多分辨率频谱损失 | Multi-Resolution STFT Loss | MR-STFT | Ch 3 §3.1 |
| 棋盘格混叠伪影 | Checkerboard Upsampling Artifacts | — | Ch 3 §3.5 |
| 互补重叠相加流式解码 | Complementary Overlap-Add Streaming Decoding | OLA | Ch 3 §3.5, Ch 12 |
| 神经声码器 | Neural Vocoder | — | Ch 3 §3.5 |

#### 组 3：全模态主干、ASR、TTS、通用理解与音视频生成（第 4～8 章）

| 中文规范术语 | 英文规范术语 | 常用简称 | 主讲章节 |
|---|---|---|---|
| 分组查询注意力 | Grouped-Query Attention | GQA | Ch 0 §0.2, Ch 4 |
| 旋转位置编码 | Rotary Position Embedding | RoPE | Ch 0 §0.2, Ch 4 |
| 三维时间对齐多模态旋转位置编码 | Time-Aligned Multimodal RoPE | TMRoPE | Ch 0 §0.2, Ch 4 |
| 延迟模式多流自回归 | Multi-Stream Delay Pattern | — | Ch 0 §0.4, Ch 4 |
| 层次时间-深度变换器 | Residual Quantization Transformer (Temporal + Depth) | RQ-Transformer | Ch 4 §4.1 |
| 内部独白文本前缀 | Inner Monologue Text Prefix | — | Ch 4 §4.2, Ch 9 |
| 思考者-发声者解耦双系统 | Thinker–Talker Decoupled Architecture | Thinker–Talker | Ch 4 §4.3 |
| 稀疏混合专家路由 | Sparse Mixture-of-Experts Routing | MoE | Ch 4 §4.4, Ch 11 |
| 门控增量网络混合注意力 | Gated DeltaNet Hybrid Attention | — | Ch 4 §4.4 |
| 连接主义时序分类 | Connectionist Temporal Classification | CTC | Ch 0 §0.4, Ch 5 |
| 循环神经网络换能器 | Recurrent Neural Network Transducer | RNN-T | Ch 5 §5.1 |
| 逆文本归一化 | Inverse Text Normalization | ITN | Ch 5 §5.2 |
| 置换不变训练 / 串行输出训练 | Permutation Invariant / Serialized Output Training | PIT / SOT | Ch 5 §5.4 |
| 说话人日志 / 声纹验证 | Speaker Diarization / Speaker Verification | SD / SV | Ch 5 §5.4 |
| 最优传输条件流匹配 | Optimal-Transport Conditional Flow Matching | OT-CFM | Ch 0 §0.5, Ch 6, 8 |
| 无分类器引导 / 双条件引导 | Classifier-Free Guidance / Dual-CFG | CFG / Dual-CFG | Ch 0 §0.5, Ch 6, 8 |
| 零样本音色克隆 | Zero-Shot Voice Cloning | — | Ch 6 §6.2 |
| 字素到音素转换 | Grapheme-to-Phoneme Conversion | G2P | Ch 6 §6.3 |
| 计算机辅助发音评测 | Computer-Assisted Pronunciation Training | CAPT / GOP | Ch 6 §6.4 |
| 对比语言-音频预训练 | Contrastive Language-Audio Pretraining | CLAP | Ch 7 §7.1 |
| 语音情感与副语言识别 | Speech Emotion Recognition & Paralinguistics | SER | Ch 7 §7.3 |
| 声学思维链倒置扩展 | Audio Chain-of-Thought Inverted Scaling | Audio-CoT | Ch 7 §7.4 |
| 音频机理可解释性 / 稀疏自编码器 | Mechanistic Interpretability / Audio Sparse Autoencoder | AudioSAE | Ch 7 §7.5 |
| 零初始化自适应层归一化扩散变换器 | Diffusion Transformer with AdaLN-Zero | DiT / AdaLN-Zero | Ch 8 §8.1 |
| 提示驱动通用音频分离 | Promptable Universal Audio Separation | SAM Audio | Ch 8 §8.4 |

#### 组 4：全双工对话、Voice Agent 与生产工程（第 9～10 章）

| 中文规范术语 | 英文规范术语 | 常用简称 | 主讲章节 |
|---|---|---|---|
| 口语对话模型 | Spoken Dialogue Model | SDM | Ch 1, Ch 9 |
| 轮次构造单元 / 转换相关位置 | Turn-Constructional Unit / Transition-Relevance Place | TCU / TRP | Ch 9 §9.1 |
| 全双工五态决策状态机 | Five-State Full-Duplex FSM (`IDLE/LISTEN/WAIT/SPEAK/DUAL`) | 5-State FSM | Ch 9 §9.1 |
| 声学语音活动检测 | Voice Activity Detection | VAD | Ch 9 §9.4 |
| 语义轮次结束预测 | Semantic End-of-Turn Prediction | EOT | Ch 9 §9.4 |
| 非打断附和回馈词 | Backchanneling | BC | Ch 9 §9.1 |
| 自然打断与插话退让 | Barge-In & Interruption Handling | Barge-In | Ch 9–10 |
| 时分复用全双工控制 | Time-Division Multiplexing Full-Duplex | TDM | Ch 9 §9.3 |
| 连续时间马尔可夫轮次风险 | Continuous-Time Markov Chain Turn Hazard | CTMC | Ch 9 §9.4, App C §21.5 |
| 语音智能体 | Real-Time Voice Agent | Voice Agent | Ch 1, Ch 10 |
| 小脑-大脑混合双系统 | Cerebellum–Brain Dual-System Agent (`Gander`) | — | Ch 10 §10.1 |
| 执行代际围栏与任务账本 | Execution-Generation Fencing & `TaskLedger` | — | Ch 10 §10.1 |
| 幻影未播上下文回滚 | Phantom Unplayed Context Rollback | — | Ch 10 §10.3 |
| 丢包隐藏 / 抖动缓冲 | Packet-Loss Concealment / Jitter Buffer | PLC / JB | Ch 10 §10.2 |
| 蓝牙免提窄带配置文件 | Bluetooth Hands-Free Profile (SCO/CVSD/mSBC) | HFP | Ch 10 §10.4 |
| 回声消除与回声返回损耗增强 | Acoustic Echo Cancellation / Echo Return Loss Enhancement | AEC / ERLE | Ch 10 §10.4, Ch 14 |
| 端到端语音往返延迟 | Voice-to-Voice Latency | V2V | Ch 1, Ch 10 |

#### 组 5：预训练、音频强化学习、流式推理、量化与评测（第 11～13 章）

| 中文规范术语 | 英文规范术语 | 常用简称 | 主讲章节 |
|---|---|---|---|
| 温度缩放多域混合采样 | Temperature-Scaled Multi-Domain Sampling | — | Ch 11 §11.1 |
| 灾难性遗忘与文本回放 | Catastrophic Forgetting & Text Replay | — | Ch 11 §11.1 |
| 混合低秩路由适配器 | Mixture of LoRA Experts | MoLoRA | Ch 11 §11.1 |
| 直接偏好优化 / 简单偏好优化 | Direct / Simple Preference Optimization | DPO / SimPO | Ch 11 §11.3, App C §21.1 |
| 群体相对策略优化 | Group Relative Policy Optimization | GRPO | Ch 11 §11.4, App C §21.1 |
| 群体序列策略优化 | Group Sequence Policy Optimization | GSPO | Ch 11 §11.4, App C §21.1 |
| 零方差坍塌 | Zero-Variance Collapse | — | Ch 11 §11.4, App C §21.1 |
| 可微奖励优化（直通 Gumbel-Softmax） | Differentiable Reward Optimization | DiffRO | Ch 11 §11.4, App C §21.1 |
| 模态锚定推理蒸馏 | Modality-Grounded Reasoning Distillation | MGRD | Ch 7, Ch 11 §11.5 |
| 因子化动态奖励全双工对齐 | Factorized Dynamic Reward Duplex Alignment | DuplexPO / FCDR | Ch 9, Ch 11 §11.5 |
| 预填充-解码屋顶线模型 | Prefill–Decode Hardware Roofline Model | Roofline | Ch 12 §12.1 |
| 思考-发声解耦服务与 SM 空间切分 | Disaggregated Serving & SM Spatial Partitioning | — | Ch 12 §12.2 |
| 少步一致性与均值流蒸馏 | Few-Step Consistency / MeanFlow / LSD Distillation | MeanFlow / LSD | Ch 12 §12.4 |
| 滑窗 KV 淘汰与 RoPE 后缀平移 | Sliding-Window KV Eviction & RoPE Suffix Shift | — | Ch 12 §12.5 |
| 三子系统异构混合精度量化 | Three-Subsystem Heterogeneous Quantization | — | Ch 12 §12.3, App C §21.6 |
| 词义盲点（量化副语言坍塌） | Lexical Blindspot | — | Ch 12 §12.3 |
| 实时率与首音抵达延迟 | Real-Time Factor / Time-to-First-Audio | RTF / TTFA | Ch 12, Ch 13 |
| 弗雷歇音频距离 | Fréchet Audio Distance | FAD | Ch 8, Ch 13, App C §21.3 |
| 停顿接管率与回馈恢复率 | Pause Take-Over Rate / Backchannel Resumption | TOR / BAR | Ch 9, Ch 13 |

#### 组 6：空间声学、连续与扩散模型、安全合规与跨域前沿（第 14～18 章）

| 中文规范术语 | 英文规范术语 | 常用简称 | 主讲章节 |
|---|---|---|---|
| 一阶全景声（AmbiX ACN/SN3D） | First-Order Ambisonics (AmbiX ACN/SN3D) | FOA | Ch 14, App C §21.4 |
| 有功声强矢量与声场扩散度 | Active Sound Intensity Vector & Diffuseness | $\vec{I}_a / \psi$ | Ch 14, App C §21.4 |
| 空间声源定位与事件检测 | Sound Event Localization and Detection | SELD | Ch 14, Ch 17 |
| 增强-识别失配与观测叠加 | SE–ASR Mismatch & Observation Adding | OA | Ch 14 §14.1 |
| 生成式语音增强与恢复 | Generative Speech Enhancement & Restoration | Gen-SE | Ch 14 §14.2 |
| 无 Tokenizer 连续潜空间语言模型 | Tokenizer-Free Continuous Latent Audio LM | CALM / MELLE | Ch 15 §15.1 |
| 吸收态掩码离散扩散语言模型 | Absorbing-Mask Discrete Diffusion Audio LM | MDLM / DIFFA | Ch 15 §15.2, App C §21.2 |
| 方差缩减离散扩散偏好优化 | Variance-Reduced Preference Optimization | VRPO | Ch 15 §15.3, App C §21.2 |
| 音频越狱与声学提示注入 | Audio Jailbreak & Acoustic Prompt Injection | — | Ch 16 §16.1 |
| 局部篡改时间定位 | Partial-Spoof Temporal Forgery Localization | PartialSpoof | Ch 16 §16.2 |
| 编解码潜空间内生水印 | Codec-Latent / Token-Intrinsic Watermarking | — | Ch 16 §16.3 |
| 实时音频驱动数字人 | Real-Time Audio-Driven Talking Avatar | — | Ch 17 §17.1 |
| 具身听觉-视觉-语言-动作模型 | Embodied Audio-Vision-Language-Action Model | Audio-VLA | Ch 17 §17.4 |
| 声调 $f_0$ 坍塌与语码转换 | Tonal Pitch Collapse & Code-Switching | CS | Ch 18 §18.1 |
| 神经语音解码与构音反演 | Neural Speech Decoding & Articulatory Inversion | ECoG / sEMG | Ch 18 §18.3 |
| 生物声学与工业声学异常检测 | Bioacoustics & Industrial Anomaly Detection | ASD | Ch 18 §18.4 |

---

<a name="sec-19-4"></a>

## 19.4 四张核心公式速查卡

本节将全书最常被翻阅的核心方程压缩为四张按子系统划分的速查卡，每条公式均保持全局符号 `N1`～`N8` 严格一致，便于复习推导、设计系统容量与现场排障。

<a name="sec-19-4-1"></a>

### 19.4.1 速查卡一：信号前端、STFT、梅尔谱与卷积感受野

1. **奈奎斯特混叠、PCM 量化信噪比与码率**：采样率 $f_s$、位深 $B_{\mathrm{bit}}$、通道数 $C$ 的原始音频与 $Q$ 级离散词元的码率对照关系如下：

$$\begin{aligned}
f_{\mathrm{alias}}(f, f_s) &= \left\lvert f - \operatorname{round}\!\left(\frac{f}{f_s}\right) f_s \right\rvert, \qquad
\mathrm{SQNR}_{\mathrm{dB}} \approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}, \\
R_{\mathrm{PCM}} &= f_s B_{\mathrm{bit}} C, \qquad
R_{\mathrm{aud}} = f_r \sum_{q=1}^{Q} \log_2 V_q.
\end{aligned} \tag{19-7}$$

2. **STFT 完美重建（COLA）与稳定对数梅尔谱**：使用对称 Hann 窗与 $50\%$ 重叠满足 $\sum_\ell w_{\mathrm{win}}^2[n - \ell H] = C$，对数梅尔特征采用下界钳位防止静音区负无穷与梯度爆炸：

$$\begin{aligned}
X[k,\ell] &= \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w_{\mathrm{win}}[n]\, e^{-\mathrm{j} 2\pi k n / N_{\mathrm{fft}}}, \\
\mathbf{M}_{\mathrm{mel}} &= \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2,\; \varepsilon_{\mathrm{floor}}\right)\right).
\end{aligned} \tag{19-8}$$

3. **多层 1D 卷积累积步幅、感受野与因果左填充**：给定 $L$ 层核宽 $k_l$、步幅 $s_l$、膨胀率 $d_l$，初值 $S_0 = 1, R_0 = 1$：

$$S_l = \prod_{j=1}^{l} s_j, \qquad R_l = R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad P_{\mathrm{left}}^{(l)} = (k_l - 1)\, d_l, \qquad P_{\mathrm{right}}^{(l)} = 0 \tag{19-9}$$

<a name="sec-19-4-2"></a>

### 19.4.2 速查卡二：神经编解码、多流自回归、GQA 与 3D TMRoPE

1. **VQ-VAE 直通估计器与 RVQ 能量单调递减**：给定编码潜向量 $\mathbf{z}_t$，每级残差更新与直通反向路径写为：

$$\begin{aligned}
\mathbf{r}_{t,0} &= \mathbf{z}_t, \qquad a_{t,q} = \arg\min_{k} \|\mathbf{r}_{t,q-1} - \mathbf{e}_{q,k}\|_2^2, \qquad \mathbf{r}_{t,q} = \mathbf{r}_{t,q-1} - \mathbf{e}_{q,a_{t,q}}, \\
\hat{\mathbf{z}}_t &= \mathbf{z}_t + \operatorname{sg}\!\left[\sum_{q=1}^{Q}\mathbf{e}_{q,a_{t,q}} - \mathbf{z}_t\right], \qquad \|\mathbf{r}_{t,q}\|_2^2 \le \|\mathbf{r}_{t,q-1}\|_2^2.
\end{aligned} \tag{19-10}$$

2. **多流延迟模式（Delay Pattern）联合概率与流式延迟**：设第 $q$ 层码本偏移 $\Delta_q \in \mathbb{Z}_{\ge 0}$，总步数为 $T + \max_q \Delta_q$，首帧全码本可解码附加延迟为 $\max_q \Delta_q / f_r$：

$$P(\mathbf{a}_{1:T,1:Q}) = \prod_{s=1}^{T + \Delta_{\max}} \prod_{q=1}^{Q} P\!\left(a_{s-\Delta_q,\, q} \,\Big|\, \{a_{s'-\Delta_{q'},\, q'} : s' < s\}\right) \tag{19-11}$$

3. **GQA 注意力、1D RoPE 相对位移不变性与 KV 缓存字节账本**：旋转频率 $\theta_j = \theta_{\mathrm{base}}^{-2(j-1)/d_k}$，纯文本 3D TMRoPE 取 $(t,t,t)$ 精确退化为 1D RoPE：

$$\begin{aligned}
\mathbf{R}(\theta_j m)^\top \mathbf{R}(\theta_j n) &= \mathbf{R}\!\bigl(\theta_j(n - m)\bigr), \\
\mathrm{VRAM}_{\mathrm{KV}} &= 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot n_{\mathrm{kv}} \cdot T \cdot d_k \cdot \frac{b_{\mathrm{kv}}}{8}\ \mathrm{bytes}.
\end{aligned} \tag{19-12}$$

<a name="sec-19-4-3"></a>

### 19.4.3 速查卡三：CTC/RNN-T 对齐、OT-CFM 流匹配与音频强化学习

1. **CTC 路径折叠概率与精确对数几率梯度**：扩展标签序列 $\mathbf{y}' = (\varnothing, y_1, \varnothing, \dots, y_U, \varnothing)$，前向后向求和得总似然：

$$P(\mathbf{y}\mid \mathbf{X}) = \sum_{\boldsymbol{\pi}\in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p_{t,\pi_t}, \qquad \frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = p_{t,k} - \frac{1}{P(\mathbf{y}\mid \mathbf{X})}\sum_{s:\, y'_s = k} \alpha_t(s)\,\beta_t(s) \tag{19-13}$$

2. **OT-CFM 直线流匹配、Dual-CFG 与吸收态离散扩散 ELBO**：流时间 $\tau \in [0, 1]$，从高斯噪声 $\mathbf{x}_0$ 匀速直达数据 $\mathbf{x}_1$：

$$\begin{aligned}
\mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1}\!\left[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau,\tau,\mathbf{c}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\right], \\
\tilde{\mathbf{v}} &= \mathbf{v}(\varnothing,\varnothing) + w_1\bigl(\mathbf{v}(\mathbf{c}_1,\varnothing) - \mathbf{v}(\varnothing,\varnothing)\bigr) + w_2\bigl(\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2) - \mathbf{v}(\mathbf{c}_1,\varnothing)\bigr), \\
-\ln p_\theta(\mathbf{x}_0) &\le \int_0^1 \frac{-\bar{\alpha}'_\tau}{1 - \bar{\alpha}_\tau}\,\mathbb{E}_{q(\mathbf{x}_\tau\mid \mathbf{x}_0)}\!\left[\sum_{i:\, x_{\tau,i}=\mathrm{[M]}} -\ln p_\theta(x_{0,i}\mid \mathbf{x}_\tau)\right]\mathrm{d}\tau.
\end{aligned} \tag{19-14}$$

3. **DPO、GRPO、GSPO 与 DiffRO 核心目标**（完整证明见附录 C §21.1）：

$$\begin{aligned}
\mathcal{L}_{\mathrm{DPO}}(\theta) &= -\mathbb{E}\!\left[\ln \sigma\!\left(\beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right], \\
\hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad s_j(\theta) = \left(\frac{\pi_\theta(y_j\mid x)}{\pi_{\mathrm{old}}(y_j\mid x)}\right)^{1/|y_j|}, \\
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} &= \frac{1}{T_g}\,\tilde{y}_{t,k}\!\left(\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,k}} - \sum_{v=1}^{V}\tilde{y}_{t,v}\,\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}\right).
\end{aligned} \tag{19-15}$$

<a name="sec-19-4-4"></a>

### 19.4.4 速查卡四：流式 Serving、异构量化、延迟队列与评测口径

1. **Roofline 算术强度与 HBM 带宽并发上限**：硬件拐点 $I^* = P_{\max}/B_{\mathrm{HBM}}$，在帧率 $f_r$ 下每路保持上下文长度 $S$：

$$I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{2}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)}, \qquad C_{\max} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{19-16}$$

2. **二阶海森量化损失上界、KKT 最优混合比特分配与 Kingman 排队延迟**（完整证明见附录 C §21.5–§21.6）：

$$\begin{aligned}
\mathbb{E}[\Delta\mathcal{L}_\ell] &\approx \frac{\Delta_\ell^2}{24}\operatorname{Tr}(\mathbf{H}_\ell), \qquad
B_\ell^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_\ell}{\prod_m \rho_m^{N_m / N_{\mathrm{tot}}}}\right), \\
W_q^{\mathrm{Kingman}} &\approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S].
\end{aligned} \tag{19-17}$$

3. **音频评测核心口径与 PSD 安全 FAD**：严格区分原始参考 `SIM-o` 与重建参考 `SIM-r`，并在对称化特征分解后截断微负特征值 $\lambda_k^+ = \max(\lambda_k, 0)$：

$$\begin{aligned}
\mathrm{WER} &= \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}}, \qquad \mathrm{SIM\text{-}o} = \frac{\mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{orig}}}{\|\mathbf{e}_{\mathrm{gen}}\|_2 \|\mathbf{e}_{\mathrm{orig}}\|_2}, \\
\mathrm{FAD}_{\mathrm{PSD}} &= \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\sum_{k=1}^{d}\sqrt{\lambda_k^+\!\left(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\right)}.
\end{aligned} \tag{19-18}$$

---

<a name="sec-19-5"></a>

## 19.5 十五道数值与工程口径陷阱复算题（E19-01～E19-15）

理论公式写成纸面代码时，最昂贵的故障往往不是算法选型错误，而是**半精度溢出、静音下溢、标度偏移、轴序误改、符号反转与评测口径错配**。本节精选全模态与语音工程中复发率最高的 15 类真实陷阱，每道题均给出问题设定、错误写法与规范写法的定量对照，以及由 [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py) 确定的可复算数值。

![图83 十五类高频音频与全模态数值/约定陷阱的误差量级对比](../figures/fig83_appa_numerical_traps_error.png)

读 **图 83** 时，建议将 15 个陷阱按三大失效机理分组审视：第一组（`E19-01`～`E19-05`）发生在声学前端、量化与张量内存层，极易诱发 `NaN`、死码或负信噪比；第二组（`E19-06`～`E19-10`）发生在生成式 ODE、吞吐实时率、显存计费与说话人指标层，常表现为“程序正常跑完但结论完全反向”；第三组（`E19-11`～`E19-15`）潜伏在 CTC 解码、流式因果卷积、长窗 RoPE、GQA 注意力与 ASR 文本归一化内部，是最容易漏过常规冒烟测试的隐蔽缺陷。

<a name="sec-19-5-1"></a>

### 19.5.1 前端数值稳定性、量化与张量轴序陷阱（E19-01～E19-05）

- **`E19-01`（半精度 Softmax 指数上溢与对数和指数稳定化）**：取基准对数几率 $\mathbf{z} = [2.0, 1.0, 0.0]^\top$，在混合精度训练中常因残差累积产生平移 $\mathbf{z} + 100$（`float16`）或 $\mathbf{z} + 1000$（`float64`）。由于 `float16` 最大有限数为 $65504$，其指数安全上限仅为 $\ln 65504 \approx \mathbf{11.0899}$，朴素 `exp(z)/sum(exp(z))` 在 `fp16` 和 `fp64` 平移后均产生 `inf / inf = NaN`。改用最大值减法 $\mathbf{z} - \max(\mathbf{z})$ 并在 `float32/float64` 累积后，精确恢复参考概率 `[0.665241, 0.244728, 0.090031]`，两精度最大误差均为 **`0.0`**。
- **`E19-02`（Log-Mel 静音零点对数下溢与梯度爆炸）**：给定含数字静音帧 `0.0` 的梅尔能量 `[1.0, 0.25, 1e-4, 0.0]`，直接取对数立刻输出 `-inf`。若按习惯写成 `np.log(E + 1e-12)`，静音帧落至 **`-27.6310 nats`**，单帧动态范围膨胀至 `27.6310 nats`，且在 $E=0$ 处导数 $1/\varepsilon$ 飙升至 **`1.0e12`**，同时把整句 CMVN 标准化后的有效语音帧偏移 **`0.825242`**（$L_2$ 范数）。改用能量下限钳位 `np.log(np.maximum(E, 1e-5))` 后，静音压平在 **`-11.5129 nats`**，动态范围收窄逾 $2.4\times$，且静音死区梯度精确归 **`0.0`**。
- **`E19-03`（HTK 与 Slaney 梅尔滤波器组混用偏移）**：在 $f_s = 16\ \mathrm{kHz}$、$N_{\mathrm{fft}} = 512$、$B_{\mathrm{mel}} = 80$ 条件下，对同一段含三组共振峰（$700 / 1200 / 2500\ \mathrm{Hz}$）的合成浊音帧分别计算 HTK 与 Slaney（Whisper 默认）对数梅尔谱。第 10 号频带中心频率从 HTK 的 **`285.65 Hz`** 剧烈偏移至 Slaney 的 **`409.63 Hz`**，全频段最大中心频差高达 **`262.15 Hz`**（位于第 63 频带），$F_1$ 能量主峰频带号由 **`21`** 滑移到 **`18`**，且因 Slaney 施加面积归一化，对数梅尔谱平均绝对误差高达 **`3.4452 nats`**。跨仓复用预训练声学编码器时，必须逐字节核对梅尔标度与面积归一化开关。
- **`E19-04`（偶数级 FSQ 先取整后平移导致的 68.36% 死码陷阱）**：对偶数级数 $L = 4$（半宽 $h = 1.5$）在 $[-6, 6]$ 上做有限标量量化。若错误地先对 $1.5\tanh(z)\in(-1.5, +1.5)$ 直接 `round`，由于区间开端点测度为零，输出永远只覆盖 `{-1, 0, +1}` 仅 **3 级**；在常见四维配置 `[4, 4, 4, 4]` 下，有效词表萎缩至 $3^4 = 81$，高达 **`68.3594%`** 的词表永久死亡！反之若改乘 $L/2 = 2.0$ 再 `round`，又会产生 `{-2, -1, 0, +1, +2}` 共 **5 级**导致查表索引越界。采用第 0 章的**预平移取整** `round(bounded + 1.5)` 或 Mentzer 偏移 $\psi = \operatorname{atanh}(0.5 / \tilde{h})$ 后，均精确覆盖全部 **4 级**，前者在对称网格 `{-1.5, -0.5, +0.5, +1.5}` 上对称均值误差为 **`0.0`**，后者在 $z=0$ 处精确映射到 **`0.0`** 从而避开半整数跳变悬崖。
- **`E19-05`（`(B, Q, T)` 与 `(B, T, Q)` 误用 `reshape` 触发静默负信噪比）**：构造批大小 $B=2$、$Q=8$ 级几何衰减 RVQ 码本、且恰好 $T=8$ 帧的 `EnCodec / Mimi` 风格张量 `(2, 8, 8)`。用 `codes.reshape(2, 8, 8)` 冒充转置送入时间优先解码器时，代码无任何报错静默运行，但词元位置错配率高达 **`82.81%`**，重建特征信噪比从无损直接崩塌至 **`-2.2324 dB`**（误差能量超过信号本身）。改用 `np.swapaxes(codes, 1, 2)` 或 `np.transpose(codes, (0, 2, 1))` 后，重建误差严格为 **`0.0`**。

<a name="sec-19-5-2"></a>

### 19.5.2 流匹配方向、CFG、实时率、单位与说话人指标陷阱（E19-06～E19-10）

- **`E19-06`（OT-CFM $\tau:0\to 1$ 与 DDPM $t:1\to 0$ 速度符号反转）**：设二维噪声起点 $\mathbf{x}_0 = [-1.0, 0.5]^\top$、数据终点 $\mathbf{x}_1 = [2.0, -1.5]^\top$（弦长 $\sqrt{13} \approx 3.6056$）。正确按式 `(19-3)` 用 4 步 Euler 积分 $\mathbf{v}_{\mathrm{OT}} = \mathbf{x}_1 - \mathbf{x}_0$ 或逆向减去 $\mathbf{v}_{\mathrm{rev}} = \mathbf{x}_0 - \mathbf{x}_1$，终点误差均精确为 **`0.0`**。一旦把 DDPM 约定的预测速度 $\mathbf{x}_0 - \mathbf{x}_1$ 直接送入正向 `+ dt * v` 积分循环，样本会被推向对称反方向 $2\mathbf{x}_0 - \mathbf{x}_1 = [-4.0, 2.5]^\top$，终点误差精确等于两倍弦长 **`7.211103`**。
- **`E19-07`（CFG 形式 A $w$ 与形式 B $\alpha = w - 1$ 错配过引导）**：取无条件速度 $\mathbf{v}_u = [0.4, -0.2]^\top$、条件速度 $\mathbf{v}_c = [1.6, 0.8]^\top$，目标引导强度 $w_{\mathrm{cfg}} = 3.0$。按式 `(19-4)` 将 $\alpha = w - 1 = 2.0$ 传入形式 B，与形式 A 的偏差仅为浮点舍入 **`8.88e-16`**（速度范数 `4.882622`）。若直接把 `3.0` 误传给形式 B，实际生效引导权重暗升至 **`4.0`**，速度向量的 $L_2$ 偏差达 **`1.562050`**（范数膨胀至 `6.440497`，引发声码器高频过饱和）；更隐蔽的是，向形式 B 传入 `1.0` 期望关闭引导时，实际却悄悄施加了 $2\times$ 引导，偏差同样达 **`1.562050`**。
- **`E19-08`（流式 RTF 误除重叠窗长而非新增帧移时长）**：设某流式语音模块窗长 $D_{\mathrm{win}} = 320\ \mathrm{ms}$、帧移 $D_{\mathrm{hop}} = 80\ \mathrm{ms}$、单步实测耗时 $T_{\mathrm{comp}} = 100\ \mathrm{ms}$。若按常见错误公式除以窗长，得出 $\mathrm{RTF}_{\mathrm{win}} = 100/320 = \mathbf{0.3125}$（号称 `3.2×` 快于实时）；但按 `N7` 规范除以帧移后，真实实时率为 $\mathrm{RTF}_{\mathrm{hop}} = 100/80 = \mathbf{1.2500} > 1$（`RTFx = 0.8`），每步净欠账 $20\ \mathrm{ms}$，仅连续通话 $10\ \mathrm{s}$ 就会在线上积压 **`2500.0 ms`** 无法消化的排队死延迟。
- **`E19-09`（二进制 `MiB/GiB` 与十进制 `MB/GB` 显存及码率换算失算）**：`GiB` 相对 `GB` 存在 **`+7.3742%`** 差额，`MiB` 相对 `MB` 存在 **`+4.8576%`** 差额。若某全模态服务按二进制分配 `23.0 GiB`（约 `24.6961` 十进制 `GB`）却误以为能装进按十进制标称的 `24 GB` 内存池，上线立刻触发 **`-663.82 MiB`** 显存溢出（OOM）；同时，若把 `Mimi` 8 码本的 `1.1 kbps`（真实字节速率 **`137.50 B/s`**）错按 `1.1 KiB/s` 估算存储与网络流量，系统误差高达 **`8.1920×`**。
- **`E19-10`（`SIM-o` 与 `SIM-r` 说话人参考基准错配虚增相似度）**：在 192 维单位声纹空间中，设低码率编解码器对原始音色引入正交信道偏移 $\alpha_{\mathrm{codec}} = 0.55$，合成声学主干另引入独立误差 $\beta_{\mathrm{syn}} = 0.40$。按真实原始参考波形计算的 **`SIM-o = 0.826898`**；若改用经过同一编解码器重建后的参考波形计算 `SIM-r`，共享的信道偏移在点积中彼此相互“迎合”，将分数凭空虚抬 **`+0.116817`** 至 **`0.943715`**（与闭式解析值误差仅 `3.33e-16`）。跨模型对比音色克隆时，必须锁定全员报告 `SIM-o`。

<a name="sec-19-5-3"></a>

### 19.5.3 CTC 折叠、因果卷积、RoPE 基数、GQA 广播与 WER 归一化陷阱（E19-11～E19-15）

- **`E19-11`（CTC 空白折叠顺序颠倒吞噬全部双写字母）**：标准 CTC 映射 $\mathcal{B}$ 必须**先合并相邻重复字符、再删去空白符 $\varnothing$**。在四组标准路径 `["a","a","_"]`、`["a","_","a"]`、`["h","e","l","l","_","l","o"]` 与 `["b","o","_","o","k"]` 上，规范顺序 100% 精确还原为 `"a"`、`"aa"`、`"hello"`、`"book"`。若手写后处理时先过滤空白再合并重复，后三条路径全部出错（错误数 `3 / 4`），分别被破坏为 `"a"`、`"helo"` 与 `"bok"`，造成系统性漏字。
- **`E19-12`（对称 Same 填充 1D 卷积引发 7 采样点未来泄漏）**：构造三层膨胀卷积 `[(k=3, d=1), (3, 2), (3, 4)]`，仅对严格未来时刻 $t_0 + 1$ 施加幅值 `+5.0` 的阶跃微扰。采用对称填充时，右侧填充累计前瞻 $\sum (k_l - 1)d_l / 2 = 1 + 2 + 4 = \mathbf{7}$ 个采样点，导致 $t \le t_0$ 区间内有 **7 个历史/当前输出步**被未来信息污染，最大泄漏幅值达 **`1.410685`**；这种模型离线测试分高，一旦改为逐帧流式推理却会瞬间崩塌。换用严格左填充（$P_{\mathrm{left}} = (k_l - 1)d_l, P_{\mathrm{right}} = 0$）后，过去与当前输出的最大未来泄漏精确为 **`0.0`**。
- **`E19-13`（长上下文 RoPE 基数混用错相）**：在 64 维注意力头与 5 分钟 $25\ \mathrm{Hz}$ 音频上下文（位置 $m = 4000$）中，同一语义向量的自点积在正确长窗基数 $\theta_{\mathrm{base}} = 10^6$ 下，于滞后 `1024` 与 `3000` 步处仍分别维持正向强相关 **`+0.703245`** 与 **`+0.635807`**；若部署引擎沿用旧默认值 $\theta_{\mathrm{base}} = 10^4$，高频通道快速退相干，使滞后 `1024` 处跌至 **`+0.382638`**、滞后 `3000` 处直接翻转为负值 **`-0.164554`**。更致命的是，若增量解码期查询向量与缓存键向量使用了不同基数，RoPE 相对平移不变性彻底破坏（同基数平移误差 **`0.0`**，混基数在位置 100 与 500 处偏差 **`0.039195`**）。
- **`E19-14`（GQA 键值头展开误用 `tile` 替代 `repeat` 导致半数头错配）**：设 $n_h = 8$ 查询头、$n_{\mathrm{kv}} = 2$ 键值头（每组 4 个查询头共享 1 个键值头），两个键值头的值特征分别为 `+1.0` 与 `-3.0`。规范展开 `np.repeat(KV, 4, axis=0)` 形成分组 `[0, 0, 0, 0, 1, 1, 1, 1]`，查询头 1 输出 **`+1.0`**；而误用 `np.tile(KV, (4, 1, 1))` 会生成交替排列 `[0, 1, 0, 1, 0, 1, 0, 1]`，直接污染索引为 **`[1, 3, 4, 6]`** 的 **4 个查询头**（占比 50%），使查询头 1 翻转输出 **`-3.0`**，最大绝对误差达 **`4.0`**。
- **`E19-15`（Whisper 文本归一化器制造高达 100 pp 的幽灵 WER 波动）**：对声学内容完全等价的英文参考句 `"In 2026, Dr. Lee is going to buy the color kit for $20."` 与识别转写 `"in two thousand twenty six uh doctor lee is gonna buy the colour kit for twenty dollars"` 分别施加三套打分流水线。原始逐词比对产出 9 替换 + 4 插入，**`WER = 100.00%`**；仅去标点小写后仍高达 **`84.62%`**；经过 Whisper 英文规则归一化（数字、货币、缩写、连读、英美拼写与语气词同步标准化）后，编辑错误清零至 **`0.00%`**，三者之间凭空拉开高达 **`100.00 pp`** 的幽灵落差。跨论文比较 ASR 模型时，必须锁定同版本文本归一化脚本。

下表汇总全部 15 道复算题的核验指标与快速复现方式，读者可运行 `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a` 逐行复查：

| 练习编号 | 陷阱类别 | 错用基线实测结果 | 规范修正实测结果 | 关联章节 |
|---|---|---|---|---|
| `E19-01` | Softmax 上溢 | `fp16/fp64` 均 `NaN`（上限 `11.09`） | 误差 `0.0`，概率 `[0.6652, 0.2447, 0.0900]` | Ch 0 §0.1 |
| `E19-02` | Log-Mel 静音下溢 | `log(0)=-inf`；`+1e-12` 导数 `1e12` | `max(E,1e-5)` 静区 `-11.51`，导数 `0.0` | Ch 0 §0.2, Ch 2 |
| `E19-03` | HTK vs. Slaney | 最大频差 `262.15 Hz`，MAE `3.45 nats` | 统一标度与面积归一化，峰位对齐 | Ch 0 §0.2, Ch 2 |
| `E19-04` | 偶数 FSQ 取整 | 仅 3 级（4D 死码 `68.36%`）或 5 级越界 | 预平移 / Mentzer 精确 4 级，对称误差 `0.0` | Ch 0 §0.3, Ch 3 |
| `E19-05` | `(B,Q,T)` `reshape` | 静默错配 `82.81%`，SNR `-2.23 dB` | `swapaxes(1, 2)` 零误差还原（`0.0`） | Ch 3–4 |
| `E19-06` | OT-CFM 符号反转 | 终点反冲，误差 `7.2111`（$2\times$ 弦长） | 统一 $\tau:0\to 1$ 方向，误差 `0.0` | Ch 0 §0.5, Ch 6, 8 |
| `E19-07` | CFG $w$ vs. $w-1$ | 隐式放大至 $w=4$，误差 `1.5621` | 换算 $\alpha=w-1$，偏差 `8.88e-16` | Ch 0 §0.5, Ch 6, 8 |
| `E19-08` | RTF 除窗长 vs. 帧移 | 虚报 `0.3125`（`3.2×` 实时） | 真实 `1.2500`，10 s 积压 `2500 ms` | Ch 1, 12, 13 |
| `E19-09` | `GiB` vs. `GB` / `kbps` | `23 GiB` 装 `24 GB` 爆 `-663.82 MiB`；`8.192×` 码率错 | 二进制算显存、十进制算码率 | Ch 3, 12 |
| `E19-10` | `SIM-o` vs. `SIM-r` | `SIM-r = 0.9437` 虚高 `+0.1168` | 统一锁定原声参考 `SIM-o = 0.8269` | Ch 3, 6, 13 |
| `E19-11` | CTC 折叠顺序 | 错删双字母（`"book"→"bok"`，`3/4` 错） | 先合并重复后去空白，`4/4` 精确 | Ch 0 §0.4, Ch 5 |
| `E19-12` | 因果 vs. 对称卷积 | 对称填充泄漏 7 步未来，幅值 `1.4107` | 严格左填充，未来泄漏 `0.0` | Ch 0 §0.2, Ch 2–3 |
| `E19-13` | RoPE 基数混用 | 滞后 3000 翻负 `-0.1646`，失平移不变 | 同用 $\theta_{\mathrm{base}}=10^6$，误差 `0.0` | Ch 0 §0.2, Ch 4, 12 |
| `E19-14` | GQA `tile` vs. `repeat` | 污染 4/8 查询头，误差 `4.0` | `np.repeat` 精确分组配对 | Ch 0 §0.2, Ch 4, 12 |
| `E19-15` | WER 归一化陷阱 | 原始 `100.0%` vs. 基本 `84.62%` | Whisper 英文规则 `0.0%`（波动 `100 pp`） | Ch 5, Ch 13 |

<a name="sec-19-5-4"></a>

### 19.5.4 四条音频评测红线与八要素定量口径速查卡

在跨章复核论文表格或验收线上语音模型时，除上述 15 项代码级约定陷阱外，所有定量性能主张还须同时满足全书统一的**四条音频评测红线**与**八要素口径检查单**（详细协议、代理校准曲线与选型树见[第 13 章](13_evaluation-benchmarks-selection.md)）。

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

