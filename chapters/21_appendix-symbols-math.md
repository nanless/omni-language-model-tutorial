# 附录 A · 全局符号基准、张量轴序桥接、术语速查与数值陷阱

🌐 **简体中文** ｜ [English](../chapters_en/21_appendix-symbols-math.md)

> **实战手册与互动实验联动**：通过 [HB-00](../codes/chapters/ch00/research/README.md) 连接第一层 NumPy 核与第二层上游源码，在 [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md) 核对 `(B,Q,T)` 与 `(B,T,Q)` 布局及 Split-RVQ/FSQ 约定，在 [HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md) 浏览 338 道习题与 36 个实验核总表；完整 151 条双语术语检索请直达 [交互术语词典](../site/glossary.html) 与 [`docs/glossary.md`](../docs/glossary.md)，并配合 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)、[Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html) 与 [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html) 交互验证 Mel/RVQ、延迟模式、TMRoPE 及二进制 `GiB` 显存账本。

阅读跨越数字信号处理、神经架构、神经音频编解码器、流匹配、强化学习对齐与空间声学六大领域的教材时，常见阻力来自同一字母在不同论文里反复变换含义——例如 $t$ 既可能指扩散时刻，也可能指声学帧号或秒数；$Q$ 既指查询矩阵，又指码本层数或离散扩散转移矩阵。

本附录是全书 26 篇主文档的**全局符号基准**与工程速查手册：§21.1 给出全局铁律 `N1`–`N9`、18 组撞车消歧表与全书唯一 `A–Z / α–ω` 符号单表；§21.2 构建跨仓库张量轴序与公式换算桥接；§21.3 提供 Top-25 核心术语速查并与 [交互词典](../site/glossary.html) 单源联动；§21.4 凝练四张公式速查卡；§21.5 通过 15 道纯 NumPy 陷阱核对卡（`E21-01`～`E21-15`）量化验证工程约定偏差。

> **零 GPU 核验入口**：全部 15 道陷阱由 [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py) 实现，运行 `.venv/bin/python scripts/omni_lab.py run appendix_a`（或 `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a`）可在 40 毫秒内完成全量断言。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 / 实验室 | 对应实验 / 练习 |
|---|---|---|---|
| 全局符号铁律（`N1`–`N9`）与 `A–Z / α–ω` 符号总表（[§21.1](#sec-21-1)） | — | Lab 1 | [`E21-01`](#e21-01) ～ [`E21-03`](#e21-03) |
| 跨仓张量轴序、流时间方向与球谐桥接（[§21.2](#sec-21-2)） | 式 (21-1) ～ 式 (21-6) | 图 140 | [`E21-04`](#e21-04) ～ [`E21-10`](#e21-10) |
| Top-25 术语速查与 151 条双语词典单源入口（[§21.3](#sec-21-3)） | — | Lab 2 | [`../site/glossary.html`](../site/glossary.html) |
| 四张公式速查卡与 15 道数值陷阱核验（[§21.4](#sec-21-4)、[§21.5](#sec-21-5)） | 式 (21-7) ～ 式 (21-18) | 图 83、Lab 6 | [`E21-11`](#e21-11) ～ [`E21-15`](#e21-15) |

---

<a name="sec-21-1"></a>

## 21.1 全书权威全局符号基准（N1–N9）与冲突消歧表

<a name="sec-21-1-1"></a>

### 21.1.1 九条全局符号消歧铁律（N1–N9）

规则 `N1`–`N8` 锁定正文数学记号与物理量纲，规则 `N9` 桥接公式下标顺序与上游开源仓的实际内存轴序。

| 规则编号 | 规范维度 | 全书统一记号与量纲约定 | 明确排除与防混用约束 |
|---|---|---|---|
| **N1** | 时间与六类索引分离 | 连续时间 $t_{\mathrm{c}}$（$\mathrm{s}$）；采样点 $n\in\{0,\dots,N_{\mathrm{sig}}-1\}$（$f_s$）；STFT 频点/帧 $[k,\ell]$（$N_{\mathrm{win}},N_{\mathrm{fft}},H$）；离散音频 token 步 $t\in\{1,\dots,T\}$（$f_r$）；码本层 $q\in\{1,\dots,Q\}$（$a_{t,q}$）；文本索引 $i$（$w_i$）；RNN-T 标签 $u$ | 不用 $t$ 表示连续流/扩散时间；不把 $N_w$ 既当窗长又当词数；网络层记 $l\in\{1,\dots,L_{\mathrm{lyr}}\}$（或 $\ell_{\mathrm{lyr}}$），不与 STFT 帧号 $\ell$ 混写 |
| **N2** | 流时间与流式延迟 | 连续流时间 $\tau\in[0,1]$（OT-CFM：$\tau=0$ 噪声 $\mathbf{x}_0\to\tau=1$ 数据 $\mathbf{x}_1$）；离散扩散掩码时间 $\tau_{\mathrm{mask}}=1-\tau$（$0$ 洁净 $\to 1$ 全掩码）；少步蒸馏两端 $\tau_{\mathrm{src}},\tau_{\mathrm{dst}}$；门限/软温类记 $\tau_{\mathrm{dns}},\tau_{\mathrm{lsh}},\tau_{\mathrm{sapo}},\tau_{\mathrm{lag}}$；延迟偏移 $\Delta\in\mathbb{Z}_{\ge 0}$（$\Delta_q$） | 不与离散步 $t$ 或采样 $n$ 混用；引用 DDPM 逆向 $t:T\to 0$ 须旁注方向换算 |
| **N3** | 张量、向量、掩码与词表 | 列向量 $\mathbf{h}_t,\mathbf{z}_t,\mathbf{e}_{q,k}$；矩阵 $\mathbf{W},\mathbf{Q},\mathbf{K},\mathbf{V}$；梅尔谱 $\mathbf{M}_{\mathrm{mel}}$；二值掩码 $\mathbf{m}_{\mathrm{bin}}\in\{0,1\}^T$；词表大小 $V_{\mathrm{txt}},V_{\mathrm{aud}}$（第 $q$ 层 $V_q$） | 仅附录 C §23.4 三维声学保留顶箭头 $\vec{u},\vec{I}_a$（第 18 章采用等价粗体 $\mathbf{u},\mathbf{I}_a$）；区分码本数 $Q$、查询阵 $\mathbf{Q}$ 与转移阵 $\mathbf{Q}_{\mathrm{abs}}$ |
| **N4** | 双流交互与双系统上标 | 全双工用户/系统双流用括号上标 $^{(\mathrm{usr})},^{(\mathrm{sys})}$；Thinker–Talker 隐状态用正体上标 $\mathbf{h}^{\mathrm{think}},\mathbf{h}^{\mathrm{talk}}$ | 不用下标 $u,s$ 区分用户与系统，避免撞车 RNN-T 标签 $u$ 与采样率下标 $s$ |
| **N5** | 引导权重、温度与 RL | CFG 权重 $w_{\mathrm{cfg}}\ge 1$（$1$ 为无引导）；温度均带下标 $T_{\mathrm{temp}},T_g,T_{\mathrm{mix}}$；策略 $\pi_\theta,\pi_{\mathrm{ref}},\pi_{\mathrm{old}}$；组相对优势 $\hat{A}_j$；$\beta$ 均带下标 $\beta_{\mathrm{cmt}},\beta_{\mathrm{KL}},\beta_{\mathrm{DPO}},\beta_\tau$ | 不得裸写无下标 $T$ 表温度（防撞序列长 $T$）；不得裸写 $w$ 表 CFG（防撞文本 $w_i$ 与窗函数 $w_{\mathrm{win}}[n]$） |
| **N6** | 基频、空间角、峰度与判别器 | 基频恒记 $f_0$（$\mathrm{Hz}$）；FOA 压力通道记 $W_{\mathrm{FOA}}$；空间方位/俯仰角记 $(\phi,\theta_{\mathrm{el}})$；峰度分原始 $\kappa_{\mathrm{raw}}$ 与超额 $\kappa_{\mathrm{ex}}=\kappa_{\mathrm{raw}}-3$；判别器记 $\mathcal{D}_\phi$；WER 编辑数记 $N_S,N_D,N_I$ | 区分 $f_0$ 与 $f_s,f_r$；区分 $W_{\mathrm{FOA}}$ 与 $\mathbf{W}$；区分俯仰角 $\theta_{\mathrm{el}}$ 与参数 $\theta$、基数 $\theta_{\mathrm{base}}$；区分 $\mathcal{D}_\phi$ 与 $N_D$ |
| **N7** | 码率、二进制显存与帧移 RTF | 码率/带宽用十进制 `bps/kbps`（$1000\ \mathrm{bps}$）；显存/内存/权重体积用二进制 `KiB/MiB/GiB`（$2^{30}\ \mathrm{B}$）；实时因子 $\mathrm{RTF}=T_{\mathrm{comp}}/D_{\mathrm{hop}}$ 按**新增帧移时长** $D_{\mathrm{hop}}$ 归一化，$\mathrm{RTFx}=1/\mathrm{RTF}$ | 不混 `GiB` 与十进制 `GB`（差 `7.37%`）；不除以重叠窗长 $D_{\mathrm{win}}$ 虚报实时率；位宽 $b_w,b_{\mathrm{kv}}$ 与 PCM 位深 $B_{\mathrm{bit}}$ 分离 |
| **N8** | 算符与 TeX 卫生 | 虚数 $\mathrm{j}$；实转置 $^{\top}$、共轭转置 $^{H}$；期望 $\mathbb{E}[\cdot]$；逐元素乘 $\odot$；停梯度 $\operatorname{sg}[\cdot]$；仅用单/双美元符定界公式；式号 `\tag{c-k}` 单调递增 | 公式内禁止汉字与全角标点；正体下标用 `\mathrm{...}`；禁用过时 `\rm` 与未转义下划线 |
| **N9** | 跨仓张量轴序桥接 | 本书 NumPy 核默认时间优先：波形 `(B,C,N_sig)`、STFT `(C,F,L_stft)`、Log-Mel `(B,B_mel,L_stft)`、token `(B,T,Q)`、隐状态 `(B,T,d_model)`；对接外部仓均在 §21.2 显式桥接 | 禁用 `reshape` 替代 `swapaxes/transpose` 转换 `(B,Q,T)` 与 `(B,T,Q)`；禁混 `np.repeat` 与 `np.tile` 展开 GQA 头 |

<a name="sec-21-1-2"></a>

### 21.1.2 跨学科高频撞车符号总对照表

下表整理文献中撞车率最高的 18 组符号及本书唯一消歧记号。

| 原始撞车符号 | 文献常见冲突含义 | 本书唯一消歧记号 | 归属章节 |
|---|---|---|---|
| $t,\ \tau$ | 扩散时间 / token 步 / 秒数 / 门限温度 | $t$：token 步；$\tau,\tau_{\mathrm{mask}}$：流/掩码时间；$t_{\mathrm{c}}$：秒；$\tau_{\mathrm{dns}},\tau_{\mathrm{lsh}},\tau_{\mathrm{sapo}}$：门限/软温；$\tau_{ij},\tau_{\mathrm{lag}}$：时延 | 全书；Ch 11, 13, 17–19 |
| $T$ | 帧长 / 温度 / 混响时间 / 文本集 | $T$：音频长；$T_{\mathrm{temp}},T_g,T_{\mathrm{mix}}$：采样/Gumbel/混合温度；$T_{60}$：混响时间 | Ch 0, 6, 11, 13, 18 |
| $w,\ W,\ \mathbf{W}$ | 文本 / 窗函数 / CFG / 权重 / FOA 压力 | $w_i$：文本；$w_{\mathrm{win}}[n]$：窗；$w_{\mathrm{cfg}}$：引导；$\mathbf{W}$：权重阵；$W_{\mathrm{FOA}}$：全景声压 | Ch 0, 2, 5, 8, 18 |
| $Q,\ \mathbf{Q}$ | 码本数 / 查询阵 / 马尔可夫生成元 | $Q$：码本层数；$\mathbf{Q}$：查询阵；$\mathbf{Q}_{\mathrm{abs}}$：扩散生成元；$\mathbf{Q}_{\mathrm{ctmc}}$：轮次生成元 | Ch 0, 3, 6, 9, 17, App C |
| $B,\ b$ | batch / 位深 / 梅尔带 / 量化位宽 | $B$：batch；$B_{\mathrm{bit}}$：PCM 位深；$B_{\mathrm{mel}}$：梅尔带；$b_w,b_{\mathrm{kv}}$：权重与 KV 位宽 | Ch 0, 2, 14 |
| $L,\ \mathcal{L}$ | 层数 / 损失 / 延迟 / 帧数 / FSQ 级数 | $L_{\mathrm{lyr}}$：层数；$\mathcal{L}$：损失；$L_{\mathrm{V2V}}$：往返延迟；$L_{\mathrm{stft}}$：STFT 帧；$L_j$：FSQ 级数 | Ch 0, 3, 10, 12–14 |
| $\beta$ | 承诺 / KL 惩罚 / DPO 逆温 / 噪声率 | $\beta_{\mathrm{cmt}},\beta_{\mathrm{KL}},\beta_{\mathrm{DPO}},\beta_\tau$，从不裸写 | Ch 3, 12–13, 17, App C |
| $D,\ \mathcal{D}$ | 隐维 / 判别器 / 散度 / 删除数 / 帧移 | $d_{\mathrm{model}}$：模型维；$\mathcal{D}_\phi$：判别器；$D_{\mathrm{KL}}$：散度；$N_D$：删除数；$D_{\mathrm{hop}}$：帧移 | Ch 0, 3, 4, 12–15 |
| $M,\ \mathbf{M}$ | 梅尔谱 / 掩码 / 麦克风数 / 说话人数 | $\mathbf{M}_{\mathrm{mel}}$：梅尔谱；$\mathbf{m}_{\mathrm{bin}}$：掩码；$M_{\mathrm{mic}}$：阵元数；$M_{\mathrm{spk}}$：说话人数 | Ch 0, 2, 4, 8, 18 |
| $f$ | 频率 / 采样率 / 帧率 / 语音基频 | $f$：频率；$f_s$：采样率；$f_{\mathrm{stft}}$：STFT 帧率；$f_r$：token 帧率；$f_0$：基频 | Ch 0–3, 5, 20 |
| $r,\ \rho,\ s$ | 奖励 / 残差 / 比率 / 回放比 / 利用率 | $r(x,y)$：奖励；$\mathbf{r}_{t,q}$：残差；$\rho_{j,t},\rho_{\mathrm{ref}},s_j$：三类比率；$\rho_{\mathrm{txt}}$：回放比；$\rho_{\mathrm{util}}$：利用率 | Ch 3, 11, 13, 14, App C |
| $\alpha$ | 存活率 / CTC 前向 / 偏移 CFG / 轴承角 | $\alpha_\tau,\bar{\alpha}_{\tau_{\mathrm{mask}}}$：存活率；$\alpha_t(s)$：CTC；$\alpha_{\mathrm{cfg}}$：偏移引导；$\alpha_c$：轴承接触角（Ch 2 另作 DCT-II 系数） | Ch 2, 4, 5, 8, 11, 17, 20, App C |
| $H,\ \mathbf{H}$ | 帧移 / 香农熵 / 海森阵 / 帧高 | $H$：STFT 帧移；$H(p)$：熵；$\mathbf{H}_l$：海森阵；$H_{\mathrm{img}}$：帧高 | Ch 0, 2, 6, 14, App C |
| $V,\ \mathcal{V}$ | 词表 / 注意力值阵 / 粒子速度 | $V_{\mathrm{txt}},V_q$：词表/码本；$\mathbf{V}$：值矩阵；$\vec{V}$：声学粒子速度（第 18 章采用等价粗体 $\mathbf{v}$） | Ch 0, 3, 6, 18, App C |
| $K,\ \mathbf{K}$ | 核宽 / 负样本数 / 步数 / 键矩阵 | $k_l$：卷积核宽；$K$：负例数或采样步数；$\mathbf{K}$：键矩阵 | Ch 0, 2, 6, 7, 17, App C |
| $u,\ \vec{u}$ | RNN-T 步 / 条件速度 / 方向矢量 | $u$：RNN-T 标签步；$\mathbf{u}_\tau$：OT-CFM 速度；$\vec{u}$：3D 单位方向矢量（第 18 章采用等价粗体 $\mathbf{u}$） | Ch 4, 5, 8, 18, App C |
| $\theta,\ \phi$ | 参数 / RoPE 基数 / 空间角 / 锚定门限 | $\theta$：参数；$\theta_{\mathrm{base}}$：RoPE 基数；$(\phi,\theta_{\mathrm{el}})$：方位/俯仰角；$\theta_g$：MGRD 门限 | Ch 0, 6, 13, 18, App C |
| $\kappa$ | 原始峰度 / 超额峰度 / 稀释倍率 / 复位 | $\kappa_{\mathrm{raw}}$：原始峰度（高斯 $=3$）；$\kappa_{\mathrm{ex}}=\kappa_{\mathrm{raw}}-3$；$\kappa_{\mathrm{dil}}$：稀释倍率；$\kappa_{\mathrm{ref}}$：`SPAR-K` 复位 | Ch 11, 14, 19–20, App C |

为兼顾第 0～6 章入门直觉与全书统一口径，正文前半部在局部小节保留了若干领域习惯别名，下表将其与全局基准符号逐一锁定，避免翻阅前后章节时产生“两张皮”困惑：

| 正文前半部高频别名 | 全书全局基准符号 | 统一含义与量纲 | 常见出场章节 |
|---|---|---|---|
| $H_q,\ H_{\mathrm{kv}},\ d_h$ | $n_h,\ n_{\mathrm{kv}},\ d_k$ | 查询头数、键值头数与单头维度（正整数，$g_{\mathrm{gqa}}=H_q/H_{\mathrm{kv}}$） | Ch 0, Ch 1, Ch 2, Ch 6 |
| $B_{\mathrm{rope}}$ | $\theta_{\mathrm{base}}$ | RoPE 旋转频率基数（旧默认 $10^4$，长窗常用 $10^6$） | Ch 0 §0.2.5 |
| $T_{\mathrm{hop}},\ T_{\mathrm{win}}$ | $D_{\mathrm{hop}},\ D_{\mathrm{win}}$ | 流式新增帧移时长与重叠分析窗长（$\mathrm{ms}$；第 1 章 $T_{\mathrm{proc}}$ 对应 $T_{\mathrm{comp}}$） | Ch 1 §1.4, Ch 2 §2.2 |
| $M_{\mathrm{KV}}$ | $\mathrm{VRAM}_{\mathrm{KV}}$ | 对话历史 KV 缓存总显存占用（二进制 `KiB / MiB / GiB`） | Ch 0, Ch 1, Ch 14 §14.1 |
| $(p_t,\ p_h,\ p_w)$ | $(t_{\mathrm{clk}},\ h_{\mathrm{pos}},\ w_{\mathrm{pos}})$ | 3D TMRoPE 物理时空网格坐标（时间格、行坐标、列坐标） | Ch 6 §6.3 |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1" data-sim-title="Lab 1 互动微模拟器：梅尔标度、RVQ 残差衰减与偶数级 FSQ 死码实验">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 1 梅尔标度与 RVQ/FSQ 量化直觉验证
      <span class="sim-embed-sub">对照 N1/N3/N7 记号，实时切换 HTK/Slaney 梅尔滤波器组、RVQ 码本层数 Q 与偶数级 FSQ 预平移开关</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab01_mel_rvq_codec.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-21-1-3"></a>

### 21.1.3 全书符号 A–Z / $\alpha$–$\omega$ 字典序速查总表

> **首字母快速定位**：全表按拉丁字母 **`A–C`**（$a_{t,q}\dots \mathrm{cpWER}$）→ **`D–G`**（$d_h\dots g_j$）→ **`H–M`**（$H\dots M_{\mathrm{KV}}$）→ **`N–R`**（$n_h\dots \mathrm{RTF}$）→ **`S–Z`**（$s_j\dots \mathbf{z}_t$）→ **希腊字母 `α–ω`**（$\alpha_c\dots \varnothing$）单表顺排，每个独立符号与正文前半部别名均单独成行或给出显式交叉索引；如需带交互搜索与中英悬停提示的网页索引，请直达 [交互词典与符号库](../site/glossary.html)。

| 符号 | 含义与数学定义 | 单位 / 典型数值锚点 | 归属章节 | 物理直觉 |
|---|---|---|---|---|
| $a_{t,q}$ | 第 $t$ 帧第 $q$ 层离散音频 token 编号 | $\{1,\dots,V_q\}$（$V_q=1024/2048$） | Ch 3 §3.2 | 离散声学音符编号 |
| $a_{t,q}^{(\mathrm{usr})},a_{t,q}^{(\mathrm{sys})}$ | 全双工用户与系统同步音频 token | $12.5\ \mathrm{Hz}$ 双流网格 | Ch 9 §9.3 | 听筒与话筒同步帧 |
| $\mathbf{a}(\phi,\theta_{\mathrm{el}})$ | 麦克风阵列远场平面波导向矢量 | $\mathbb{C}^{M_{\mathrm{mic}}}$，单位幅值 | Ch 18 §18.1 | 各麦到达相位指纹 |
| $\hat{A}_j$ | GRPO 组相对优势 $(r_j-\mu_R)/(\sigma_R+\delta)$ | 无量纲，组内均值 $0$ | Ch 13 §13.2 | 相对同组均分的优劣 |
| $\mathrm{AL},\ \mathrm{LAAL}$ | 同声传译平均滞后与长度自适应滞后 | 词数或 $1.5\sim 3.0\ \mathrm{s}$ | Ch 4 §4.3 | 同传开口落后多久 |
| $B_{\mathrm{bit}}$ | 均匀 PCM 采样位深（另见 $\mathrm{SQNR}_{\mathrm{dB}}$） | 常用 `16 bit` | Ch 0 §0.1 | 声波纵轴刻度有多细 |
| $B_{\mathrm{HBM}}$ | GPU 显存峰值带宽 | H100 SXM $3.35\ \mathrm{TB/s}$ | Ch 14 §14.1 | 搬运权重水管口径 |
| $B_{\mathrm{mel}}$ | 梅尔滤波器组频带数量 | ASR `80`，Whisper v3 `128` | Ch 0 §0.2, Ch 2 | 频率轴纵切格数 |
| $B_{\mathrm{rope}}$ | 正文前半部 RoPE 基频底数别名，对齐 $\theta_{\mathrm{base}}$ | 旧默认 $10^4$，长窗 $10^6$ | Ch 0 §0.2.5 | 见 $\theta_{\mathrm{base}}$，位置波长基准 |
| $b_w,\ b_{\mathrm{kv}}$ | 模型权重与 KV 缓存量化位宽 | `4/8/16 bit` | Ch 14 §14.3 | 参数压缩精度档位 |
| $\mathrm{BAR}$ | 全双工短回馈词顺畅续说率（另见 $\mathrm{TOR}$） | $\%$（$\uparrow$） | Ch 9 §9.1, Ch 15 | 听见“嗯/好”不误停的比例 |
| $\mathrm{BPFO}$ | 滚动轴承外圈故障特征通过频率 | 例：$107.3\ \mathrm{Hz}$ | Ch 20 §20.3 | 滚珠撞伤疤节拍 |
| $\mathcal{B}(\boldsymbol{\pi})$ | CTC 多对一路径折叠映射 | 字符序列 | Ch 4 §4.1 | 先去重后删空白 |
| $c_a^2,\ c_s^2$ | 到达间隔与服务时间平方变异系数 | `0`＝完全定长，`1`＝指数随机 | Ch 14 §14.2, App C §23.5 | 到达与耗时起伏有多剧烈（`0`定长、`1`指数随机） |
| $C_{\max}$ | HBM 带宽约束下的实时并发路数上限 | H100 7.6B FP16 带宽上限 `173` 路（VRAM 约 `61` 路） | Ch 14 §14.1 | 单卡能扛几路通话 |
| $c_{\mathrm{min}}$ | 单分钟语音智能体综合成本（另见 $M^*$） | `USD/min` | Ch 10 §10.4 | 每聊一分钟花多少钱 |
| $\mathrm{CER}$ | 字符错误率（中文等无空格语种主指标，另见 $\mathrm{WER}$） | $\%$（$\downarrow$） | Ch 4, Ch 15 | 听写错了百分之几的汉字 |
| $\mathrm{CMI}$ | 语码转换混合指数 | $[0, 50]$，越高混说越密 | Ch 4 §4.2.5 | 一句话中英掺杂度 |
| $\mathrm{cpWER}$ | 多说话人最优配对拼接词错率（另见 $\mathrm{WER}$） | $\%$（$\downarrow$） | Ch 4 §4.4, Ch 15 | 多人会议归对说话人后的听写错率 |
| $d_h$ | 正文前半部注意力单头维度别名，对齐 $d_k$ | 7B 常用 `128` | Ch 0, Ch 1, Ch 2, Ch 6 | 见 $d_k$，单注意力头通道宽 |
| $d_k,\ d_{\mathrm{model}}$ | 注意力单头维（对齐 $d_h$）与主干隐藏维 | 7B 常用 $d_k=128$ | Ch 0 §0.2, Ch 6 | 特征向量通道宽度 |
| $D_{\mathrm{hop}},\ D_{\mathrm{win}}$ | 流式新增帧移时长与重叠分析窗长（对齐 $T_{\mathrm{hop}}, T_{\mathrm{win}}$） | 例：$80\ \mathrm{ms}$ vs. $320\ \mathrm{ms}$ | Ch 1 §1.4, Ch 14 | 传送带每次新进料步幅与观测窗宽 |
| $\mathcal{D}_\phi$ | GAN 多尺度/多周期判别器 | 标量判别分 | Ch 3 §3.1 | 听辨真假波形裁判 |
| $\mathbf{D}^{(1)}(\mathbf{R}),\mathbf{D}_{\mathrm{AmbiX}}$ | Wigner-D 偶极旋转阵与 AmbiX 块对角算子 | $3\times 3$ / $4\times 4$ $\mathrm{SO}(3)$ 阵 | Ch 18 §18.3–18.4, App C §23.4 | 转头时声场同步转 |
| $\mathrm{DER}$ | 说话人日志总错误率（漏检+误报+混淆） | $\%$（$\downarrow$） | Ch 4 §4.4, Ch 15 | 谁在何时说的误差 |
| $\mathbf{e}_{q,k}$ | 第 $q$ 层第 $k$ 号码本嵌入向量 | $\mathbb{R}^{d_z}$ | Ch 3 §3.2 | 声学字典第 $k$ 词条 |
| $\mathrm{EER}$ | 语音防伪等错误率（误拒率等于误受率处） | $\%$（$\downarrow$） | Ch 16 §16.2 | 真假声音最容易看走眼的门槛 |
| $\mathrm{ERLE}$ | 回声返回损耗增强 | 合格 AEC $>15\sim 20\ \mathrm{dB}$ | Ch 10 §10.3, Ch 18 | 回声压低了多少分贝 |
| $f_0,\ F_1/F_2$ | 语音基频音高与口腔一、二共振峰 | $f_0\approx 85\sim 300\ \mathrm{Hz}$ | Ch 3 §3.3.4, Ch 20 §20.1 | 声调高低与嘴型共鸣 |
| $f_r,\ S_{\mathrm{stride}}$ | 离散 token 帧率与总下采样步幅 $f_s/f_r$ | Mimi `12.5 Hz`（$1920\times$） | Ch 1–3 | 每秒吐几个声学字 |
| $f_s,\ f_{\mathrm{Nyq}}$ | 采样率与奈奎斯特上限 $f_s/2$ | `16/24/48 kHz` | Ch 0 §0.1 | 每秒切帧与最高频 |
| $\mathrm{FAD},\ \mathrm{FAD}_\infty$ | 高斯嵌入 Fréchet 音频距离与无偏外推 | $\ge 0$（$\downarrow$，自比 $0$） | Ch 8, Ch 15, App C §23.3 | 生成分布离真声多远 |
| $\mathrm{FCR}$ | 共振峰集中比（另见 $\mathrm{VSA}$） | 健康 $\approx 0.84$（塌缩 $\to 2.0$） | Ch 20 §20.1 | 吐字口腔是否僵硬缩团 |
| $g_{\mathrm{gqa}}$ | GQA 查询头对键值头分组倍率 $n_h/n_{\mathrm{kv}}$ | Qwen 7B 为 `7` | Ch 0 §0.2, Ch 6, 14 | 几个查询共用一套 KV |
| $g_j$ | `TaskLedger` 任务主执行代际编号 | $\mathbb{Z}_+$，改口递增 $+1$ | Ch 10 §10.1 | 防旧工具串台的序号 |
| $H$ | STFT 帧移采样点数 | Whisper `160`（`10 ms`） | Ch 0 §0.2, Ch 2 | 相邻频谱窗滑动步 |
| $H_q,\ H_{\mathrm{kv}}$ | 正文前半部查询头数与键值头数别名，对齐 $n_h, n_{\mathrm{kv}}$ | Qwen 7B `28 / 4`；8B 常见 `32 / 8` | Ch 0, Ch 1, Ch 2 | 见 $n_h, n_{\mathrm{kv}}$，多视角检索头配比 |
| $\mathbf{H}_l,\ \operatorname{Tr}(\mathbf{H}_l)$ | 第 $l$ 层损失海森矩阵及其迹 | 非负实数 | Ch 14 §14.3, App C §23.6 | 权重微调一下损失抖多狠 |
| $\mathbf{h}^{\mathrm{think}},\ \mathbf{h}^{\mathrm{talk}}$ | Thinker 语义隐状态与 Talker 声学隐状态 | $\mathbb{R}^{d_{\mathrm{model}}}$ | Ch 6 §6.3, Ch 14 | 想说什么 vs 怎么发声 |
| $I,\ I^*$ | 算术强度与硬件 Roofline 拐点 | H100 FP16 $I^*\approx 295\ \mathrm{FLOP/B}$ | Ch 14 §14.1 | 卡算力还是卡带宽 |
| $I(A;T),\ \mathcal{L}_{\mathrm{InfoNCE}}$ | 音文互信息与跨模态对比损失 | $\mathrm{nats}$，上界 $\ln K$ | Ch 7 §7.1, App C §23.3 | 音文配对携信息量 |
| $\vec{I}_a$ | 有功声强矢量（第 18 章用等价粗体 $\mathbf{I}_a$；扩散度见 $\psi$） | $\mathbb{R}^3$，指向直达来波 | Ch 18 §18.3, App C §23.4 | 指向声源的三维声学罗盘 |
| $\mathrm{ICL}_i$ | 第 $i$ 块与上一块音频到达间隔 $t_{\mathrm{arr},i}-t_{\mathrm{arr},i-1}$（块间延迟抖动基准） | $\mathrm{ms}$（理想值 $=D_{\mathrm{hop}}$） | Ch 14 §14.1–§14.2 | 连续吐块是否忽快忽慢卡顿 |
| $\mathrm{ITL}$ | 块间输出延迟（相邻音频块吐出间隔，另见 $\mathrm{TTFA}$） | $\mathrm{ms}$（须稳低于帧移） | Ch 1, 9, 10, 14 | 开口后吐字是否均匀顺滑 |
| $J(A,B),\ P_{\mathrm{cand}}$ | 声学 shingle Jaccard 相似度与 LSH 碰撞率 | $[0, 1]$，$1-(1-s^r)^b$ | Ch 11 §11.4 | 两段录音像不像 |
| $k_l,\ s_l,\ d_l,\ R_l$ | 第 $l$ 层 1D 卷积核宽、步幅、膨胀与感受野 | 正整数采样点 | Ch 0 §0.2, Ch 2 | 卷积一次看多长过去 |
| $\mathbf{K}$ | 注意力键矩阵（查询与值矩阵分别见 $\mathbf{Q},\ \mathbf{V}$） | $\mathbb{R}^{T\times d_k}$ | Ch 0 §0.2, Ch 6 | 检索字典的索引标签 |
| $L_{\mathrm{alg}}$ | 流式算法延迟（窗口与前瞻决定的理论延迟下限） | $\mathrm{ms}$（助听器红线 $\le 5\ \mathrm{ms}$） | Ch 1 §1.4, Ch 14, Ch 18 | 还没算推理耗时就先欠下的物理延迟 |
| $L_j$ | FSQ 第 $j$ 维离散量化级数（隐式总词表见 $V_{\mathrm{FSQ}}$） | 例：`[8,5,5,5]` | Ch 3 §3.2 | 把连续数四舍五入卡进几档整数格子 |
| $L_{\mathrm{lyr}},\ L_{\mathrm{stft}}$ | 网络总层数与 STFT 总帧数 | 7B 常见 $L_{\mathrm{lyr}}=28/32$ | Ch 0, 6, 14 | 模型深度与频谱长度 |
| $L_{\mathrm{V2V}}$ | 端到端语音往返挂钟延迟 | 流畅红线 `<500 ms` | Ch 1, 9, 10, 14 | 说完到听回复总等待 |
| $\mathrm{LSE\text{-}D/C}$ | SyncNet 唇形同步距离与置信度 | 距离越低口型越齐 | Ch 19 §19.2 | 嘴型和声音对多准 |
| $M^*$ | 商业 API 与自建 GPU 集群月度盈亏平衡通话量 | `34.7万～111.9万 min/mo` | Ch 10 §10.4, App B | 每月聊满多少分钟自建才比买 API 划算 |
| $M_{\mathrm{KV}}$ | 正文前半部及第 14 章 KV 缓存显存别名，对齐 $\mathrm{VRAM}_{\mathrm{KV}}$ | 二进制 `KiB / MiB / GiB` | Ch 0, Ch 1, Ch 14 §14.1 | 见 $\mathrm{VRAM}_{\mathrm{KV}}$，对话历史显存账单 |
| $\mathbf{M}_{\mathrm{mel}},\ \mathbf{m}_{\mathrm{bin}}$ | 对数梅尔谱矩阵与二值掩码向量 | $\mathbb{R}^{B_{\mathrm{mel}}\times L_{\mathrm{stft}}}$; $\{0,1\}^T$ | Ch 0 §0.2, Ch 2, 8 | 听觉热力图与开关罩 |
| $M_{\mathrm{mic}},\ M_{\mathrm{spk}}$ | 麦克风阵元个数与同场说话人数 | 常见 $M_{\mathrm{mic}}=4/8$ | Ch 4 §4.4, Ch 18 | 几只耳朵听几人说 |
| $\mathrm{MER}$ | 语码转换中英混合错误率 | $\%$（$\downarrow$，中字英词混计） | Ch 4 §4.2.5 | 混说转写错字词比 |
| $n_h,\ n_{\mathrm{kv}}$ | 注意力查询头数与键值头数（对齐 $H_q, H_{\mathrm{kv}}$） | Qwen 7B `28 / 4` | Ch 0 §0.2, Ch 6, 14 | 多视角检索头配比 |
| $N_{\mathrm{look}}$ | 流式编码器/模型前瞻帧数 | 帧（$N_{\mathrm{look}}=0$ 才称严格因果） | Ch 1 §1.4, Ch 14 | 动手前偷看几帧未来音频 |
| $N_S,\ N_D,\ N_I$ | WER 编辑距离替换、删除、插入计数 | 非负整数 | Ch 4 §4.1, Ch 15 | 改错漏字多字三笔账 |
| $N_{\mathrm{win}},\ N_{\mathrm{fft}}$ | STFT 分析窗长与 FFT 点数 | `400 / 512`（`16 kHz`） | Ch 0 §0.2, Ch 2 | 切音切片宽与频率格 |
| $(p_t,\ p_h,\ p_w)$ | 第 6 章 3D TMRoPE 时空网格坐标别名，对齐 $(t_{\mathrm{clk}}, h_{\mathrm{pos}}, w_{\mathrm{pos}})$ | 非负整数三元组 | Ch 6 §6.3 | 见 $(t_{\mathrm{clk}}, h_{\mathrm{pos}}, w_{\mathrm{pos}})$，音画时空坐标 |
| $\mathrm{pAUC}_{0.1}$ | 低误报区 $\mathrm{FPR}\in[0,0.1]$ 局部 ROC 面积 | $[0, 1]$（$\uparrow$） | Ch 20 §20.3 | 工厂低误报抓故障 |
| $\mathrm{PESQ}$ | 传统语音感知质量客观打分（另见 $\mathrm{STOI}$） | `-0.5–4.5`（$\uparrow$） | Ch 3, Ch 15 | 电话时代沿用的听感保真分 |
| $Q$ | 残差向量量化（RVQ）码本总层数 | Mimi `8` 层；EnCodec `8/32` 层 | Ch 3 §3.2, Ch 6 | 逐层修补音质的码本级数 |
| $\mathbf{Q}$ | 注意力查询矩阵（键、值分别见 $\mathbf{K},\ \mathbf{V}$） | $\mathbb{R}^{T\times d_k}$ | Ch 0 §0.2, Ch 6 | 拿着当前问题去翻历史字典的查询向量 |
| $\mathbf{Q}_{\mathrm{abs}}$ | 吸收态离散扩散速率生成元（满足 $\mathbf{Q}_{\mathrm{abs}}^2=-\mathbf{Q}_{\mathrm{abs}}$） | $\mathbb{R}^{(V+1)\times(V+1)}$，行和为 $0$ | Ch 17 §17.3, App C §23.2 | 每秒把干净词条盖进 `[M]` 黑洞的概率速度表 |
| $\mathbf{Q}_{\mathrm{ctmc}}$ | 全双工轮次连续时间马尔可夫链生成元 | $\mathbb{R}^{4\times 4}$，行和为 $0$ | Ch 9 §9.4, App C §23.5 | 每秒在静默/你讲/我讲/双讲间跳转的概率速度表 |
| $\mathbf{r}_{t,q},\ R_{\mathrm{aud}}$ | RVQ 第 $q$ 级残差与离散音频码率 | Mimi 8 层 `1.1 kbps` | Ch 3 §3.2 | 逐层修补余量与码率 |
| $\mathbf{R}(\theta_j m)$ | RoPE 二维平面旋转矩阵 | $\mathrm{SO}(2)$ 正交阵 | Ch 0 §0.2, Ch 6, 14 | 把位置刻进旋转相角 |
| $\mathrm{RTF},\ \mathrm{RTFx}$ | 帧移归一化实时率 $T_{\mathrm{comp}}/D_{\mathrm{hop}}$ 与倒数 | 实时底线 $\mathrm{RTF}<1.0$ | Ch 1 §1.4, Ch 14, 15 | 算得比说得快不快 |
| $s_j(\theta)$ | GSPO 序列级几何均值重要性比率 | 截断 $\varepsilon_{\mathrm{GSPO}}\approx 4\times 10^{-4}$ | Ch 13 §13.2, App C §23.1 | 整句平均抗路由抖动 |
| $\mathbf{S}_t$ | Gated DeltaNet 定长磁力黑板状态矩阵 | $\mathbb{R}^{d_v\times d_k}$，FP32 固定显存 | Ch 6 §6.4.3, Ch 14 | 边擦旧字边写新字的定长记忆黑板 |
| $\mathrm{SI\text{-}SDR}$ | 尺度不变信号失真比 | $\mathrm{dB}$（$\uparrow$） | Ch 8 §8.4, Ch 18 | 分离/增强干净程度 |
| $\mathrm{SIM\text{-}o},\ \mathrm{SIM\text{-}r}$ | 相对原声 vs. 编解码重建的音色余弦相似 | $[-1, 1]$（跨模锁 `SIM-o`） | Ch 3, Ch 5, Ch 15 | 克隆像本人还是像码 |
| $\mathrm{Snake}_\alpha(x)$ | 周期谐波激活 $x+\alpha^{-1}\sin^2(\alpha x)$ | BigVGAN / DAC 声码器 | Ch 3 §3.5, Ch 14 | 帮声码器稳延基频波 |
| $\mathrm{SQNR}_{\mathrm{dB}}$ | 均匀量化满幅信号量化噪声比（另见 $B_{\mathrm{bit}}$） | `16 bit` $\approx 98.09\ \mathrm{dB}$ | Ch 0 §0.1, Ch 14 | 真实信号比量化底噪高出多少分贝 |
| $\mathrm{STOI}$ | 短时客观语音可懂度（另见 $\mathrm{PESQ}$） | $[0, 1]$（$\uparrow$） | Ch 3, Ch 15 | 噪杂里还能听清几个字 |
| $S_{\mathrm{curv}},\ \rho_{\mathrm{len}}$ | Rectified Flow 曲率泛函与路径曲折度 | 直线 $S_{\mathrm{curv}}=0,\rho_{\mathrm{len}}=1$ | Ch 8 §8.1 | 噪声去数据的路直不直 |
| $(t_{\mathrm{clk}},h_{\mathrm{pos}},w_{\mathrm{pos}})$ | 3D TMRoPE 物理时钟与空间网格坐标（对齐 $(p_t,p_h,p_w)$） | Qwen-Omni `40 ms`/格 | Ch 6 §6.3 | 音画共用物理墙钟 |
| $T_{\mathrm{hop}},\ T_{\mathrm{win}}$ | 正文前半部帧移与分析窗长别名，对齐 $D_{\mathrm{hop}}, D_{\mathrm{win}}$ | 例：`10 / 25 ms` 或 `80 / 320 ms` | Ch 1 §1.4, Ch 2 §2.2 | 见 $D_{\mathrm{hop}}, D_{\mathrm{win}}$，流式步幅与窗宽 |
| $T_{\mathrm{temp}},T_g,T_{\mathrm{mix}}$ | Softmax、Gumbel-Softmax 与多域混合温度 | 正实数（常用 $0.7\sim 2.0$） | Ch 0, 11, 13 | 采样平滑或稀缺抬权 |
| $T_{60}$ | 房间声压级衰减 `60 dB` 的混响时间 | 会议室 `0.3–0.8 s` | Ch 18 §18.1 | 房间回声拖尾多长 |
| $\mathrm{TCR}$ | 具身 Audio-VLA 接触操作任务完成率 | $\%$（$\uparrow$） | Ch 19 §19.5 | 靠听觉反馈完成精细操作 |
| $\mathrm{tIoU}$ | 局部音频伪造篡改区间时间交并比（另见 $\mathrm{EER}$） | $[0, 1]$（$\uparrow$） | Ch 16 §16.2 | 框住哪几秒被换声的定位准度 |
| $\mathrm{TOR}$ | 全双工停顿抢话率（另见 $\mathrm{BAR}$） | $\%$（$\downarrow$） | Ch 9 §9.1, Ch 15 | 用户刚喘气就被插嘴的频率 |
| $\mathrm{TTFA}$ | 首音抵达延迟（发起请求到听见首包音频，另见 $\mathrm{ITL}$） | 流畅红线 `<250 ms` | Ch 1, 9, 10, 14 | 说完等多久才听见第一个音节 |
| $\mathbf{u}_\tau,\ \mathbf{v}_\theta$ | OT-CFM 条件速度 $\mathbf{x}_1-\mathbf{x}_0$ 与预测场 | $\mathbb{R}^{T\times D}$ | Ch 5 §5.2, Ch 8 | 沿直线走向目标速度 |
| $\mathrm{UTMOS}$ | 无参考神经主观听感代理预测分 | `1–5`（不可代盲听） | Ch 11, Ch 15 | 自动听感趋势参考 |
| $\mathbf{V}$ | 注意力值矩阵（键、查询分别见 $\mathbf{K},\ \mathbf{Q}$） | $\mathbb{R}^{T\times d_k}$ | Ch 0 §0.2, Ch 6 | 查到索引后真正取出的内容向量 |
| $V_{\mathrm{FSQ}}$ | FSQ 隐式词表总大小 $\prod_j L_j$（各维级数见 $L_j$） | `[8,5,5,5]` $\Rightarrow 1000$ | Ch 3 §3.2 | 各维整数格子相乘拼出的隐式字典页数 |
| $V_{\mathrm{txt}},\ V_{\mathrm{aud}}$ | 文本词表与音频码本总大小 | 文本约 `15万`，码本 `1024–4096` | Ch 3, Ch 6 | 文字与声音字典页数 |
| $\mathrm{VRAM}_{\mathrm{KV}}$ | KV 缓存总显存占用（对齐 $M_{\mathrm{KV}}$） | 二进制 `KiB / MiB / GiB` | Ch 0, 1, 14, App A | 对话越长越吃显存的记忆本大小 |
| $\mathrm{VSA}$ | 元音声学三角形面积（另见 $\mathrm{FCR}$） | $\mathrm{Hz}^2$（$\uparrow$ 吐字更舒展） | Ch 20 §20.1 | 元音发音时口腔张开的饱满度 |
| $w_{\mathrm{cfg}},\ (w_1,w_2)$ | 单条件与 Dual-CFG 无分类器引导权重 | $w_{\mathrm{cfg}}\ge 1$（常用 `2.0–4.5`） | Ch 5 §5.2, Ch 8 | 紧贴提示词的拉力 |
| $w_{\mathrm{win}}[n]$ | STFT 有限长分析/合成窗函数 | Hann 窗 $50\%$ 满足线性 COLA | Ch 0 §0.2, Ch 2 | 切帧边缘柔和淡入淡出 |
| $\mathrm{WER}$ | 词错误率（字错与多说话人口径分见 $\mathrm{CER},\ \mathrm{cpWER}$） | $\%$（$\downarrow$） | Ch 4, Ch 15 | 英文等分词语言的听写错词占比 |
| $W_{\mathrm{FOA}},Y,Z,X$ | AmbiX ACN/SN3D 一阶全景声四通道 | 全向声压 + 三轴偶极 | Ch 18 §18.3, App C §23.4 | 3D 声场四路底片 |
| $x[n],\ X[k,\ell]$ | 离散时域波形采样与 STFT 复频谱 | $[-1,1]$；$\mathbb{C}$ | Ch 0 §0.1–0.2, Ch 2 | 声波样本与时频复谱 |
| $\mathbf{z}_t,\ \hat{\mathbf{z}}_t$ | 量化前连续隐向量与量化重建向量 | $\mathbb{R}^{d_z}$（`128/256/512`） | Ch 3 §3.2 | 进出码本前后的特征 |
| $\alpha_c$ | 滚动轴承接触角（影响 $\mathrm{BPFO}$ 几何系数） | 弧度/度（例 $0^\circ\sim 25^\circ$） | Ch 20 §20.3 | 滚珠受力倾斜角 |
| $\alpha_t(s),\ \beta_t(s)$ | CTC 前向与排他型后向动态规划概率 | $[0, 1]$（对数域 `logsumexp`） | Ch 4 §4.1 | 前后两端汇聚路径和 |
| $\bar{\alpha}_{\tau_{\mathrm{mask}}}$ | 吸收态离散扩散洁净 token 存活率 | $[0, 1]$，单调递减 | Ch 17 §17.3, App C §23.2 | 没被 `[M]` 盖住的比例 |
| $\beta_{\mathrm{cmt}}$ | VQ-VAE 承诺损失权重 | 常用 `0.25` | Ch 3 §3.2 | VQ 承诺拉力：把编码器输出拽向码本中心，防乱漂 |
| $\beta_{\mathrm{KL}}$ | 在线强化学习 KL 正则惩罚系数 | 常用 `0.01–0.1` | Ch 13 §13.2, App C §23.1 | RL 防跑偏绳：拴住现模型别离参考锚模型太远 |
| $\beta_{\mathrm{DPO}}$ | DPO 离线偏好优化逆温系数 | 常用 `0.1–0.25` | Ch 12 §12.3, App C §23.1 | DPO 奖励锐度：调大越死守参考分布，调小越激进拉开胜负 |
| $\Delta_q,\ \Delta_{\mathrm{TRP}}$ | 多流码本延迟步与人类轮次转换间隔 | Moshi 声学 `1` 帧；TRP `200 ms` | Ch 6 §6.1, Ch 9 §9.1 | 码本错拍与换人空隙 |
| $\Delta_{\mathrm{sync}}\ (\Delta_{\mathrm{AV}})$ | 音画时间偏移 $t_{\mathrm{vid}}-t_{\mathrm{aud}}$（音频提前量） | BT.1359 `[-125,+45] ms` | Ch 8, Ch 11, Ch 19 §19.2 | 声音比嘴型早或晚 |
| $\eta_{\mathrm{sem}}$ | 声学流有效文本语义占比（稀释倍率见 $\kappa_{\mathrm{dil}}$） | Mimi 8 层 `2.73%` | Ch 11 §11.1 | 声学帧里纯文字语义占几成 |
| $\theta_{\mathrm{base}},\ \theta_g$ | RoPE 旋转频率基数（对齐 $B_{\mathrm{rope}}$）与 MGRD 声学锚定门限 | 长窗 $10^6$；$\theta_g\approx 0.65$ | Ch 6, 13, 14 | 位置波长与防瞎猜闸 |
| $\kappa_{\mathrm{dil}}$ | 声学流语义稀释倍率 $1/\eta_{\mathrm{sem}}$（Ch 11 简记 $\kappa$） | Mimi 8 层 `36.67×` | Ch 11 §11.1 | 同样一句话声音比文字多占几倍长度 |
| $\kappa_{\mathrm{raw}},\ \kappa_{\mathrm{ex}}$ | 原始峰度与超额峰度 $\kappa_{\mathrm{raw}}-3$ | 高斯 $\kappa_{\mathrm{raw}}=3,\kappa_{\mathrm{ex}}=0$ | Ch 19 §19.5.2, Ch 20 §20.3, App C §23.6 | 瞬态冲击或离群激活尖峰 |
| $\kappa_{\mathrm{ref}}$ | `SPAR-K` 周期全深刷新残余漂移复位系数 | $(0, 1)$（典型 `0.08`） | Ch 14 §14.5 | 满层刷新把误差压回 |
| $\pi_\theta,\ \pi_{\mathrm{ref}},\ \pi_{\mathrm{old}}$ | 当前优化策略、冻结参考策略与旧采样策略 | 条件概率分布 | Ch 12–13, App C §23.1 | 现模型、锚模型、旧版 |
| $\rho_{\mathrm{phantom}}$ | 打断时刻已生成未播幻影 token 占比 | $1-\mathrm{RTF}_{\mathrm{tts}}\in[0,1]$ | Ch 10 §10.3 | 说了没播进耳的比例 |
| $\rho_{\mathrm{ref}},\ \widehat{D}_{\mathrm{KL}}^{(k_3)}$ | 参考似然比 $\pi_{\mathrm{ref}}/\pi_\theta$ 与非负 $k_3$ KL 估计 | $\rho_{\mathrm{ref}}-\ln\rho_{\mathrm{ref}}-1\ge 0$ | Ch 13 §13.2, App C §23.1 | 稳态非负防跑偏尺 |
| $\rho_{\mathrm{txt}}$ | 音频训练中混入纯文本回放语料占比 | 均衡 SFT `15%～30%`，持续预训练/重音频 LoRA 约 `50%` | Ch 11 §11.5, Ch 12 §12.1 | 锁住语言智商的压舱石 |
| $\tau,\ \tau_{\mathrm{mask}}$ | OT-CFM 正向流时间与离散扩散前向掩码时间 | $[0, 1]$，$\tau_{\mathrm{mask}}=1-\tau$ | Ch 5, 8, 17, App C §23.2 | 噪声到数据进度条 |
| $\tau_{\mathrm{dns}},\ \tau_{\mathrm{lsh}}$ | 清洗 DNSMOS 门限与 LSH 近似去重门限 | $\tau_{\mathrm{dns}}=3.0$；$\tau_{\mathrm{lsh}}=0.80$ | Ch 11 §11.3–11.4 | 挑好音与筛重录闸门 |
| $\tau_{\mathrm{lag}}$ | 互相关音画时间滞后 $t_{\mathrm{aud}}-t_{\mathrm{vid}}=-\Delta_{\mathrm{sync}}$ | BT.1359 `[-45,+125] ms` | Ch 8, Ch 11, Ch 19 §19.2 | 声音比画面晚到多少毫秒 |
| $\tau_{\mathrm{sapo}}$ | SAPO 强化学习软门控温度 | $\tau_{\mathrm{sapo}}>0$ | Ch 13 §13.2 | 策略偏离时平滑限幅的缓冲坡度 |
| $(\phi,\ \theta_{\mathrm{el}})$ | 三维空间声源方位角与俯仰角 | $\phi\in[-180^\circ,180^\circ)$；$\theta_{\mathrm{el}}\in[-90^\circ,90^\circ]$ | Ch 18 §18.1, §18.3, App C §23.4 | 声音来自前后左右上下 |
| $\psi$ | 三维声场扩散度 $1-\lVert\mathbb{E}[\vec{I}_a]\rVert_2/\mathbb{E}[E]$ | 自由场 $0$，全混响 $1$ | Ch 18 §18.3, App C §23.4 | 房间混响漫射占几成（`0`＝直达、`1`＝全混响） |
| $\varnothing$ | CTC 路径空白分隔符 | 扩展词表额外符号 | Ch 4 §4.1 | 隔开双写字母的挡板 |

---

<a name="sec-21-2"></a>

## 21.2 跨仓库张量轴序与实现约定桥接表（N9）

真实工程落地时，算法工程师常需要把不同机构的开源组件拼成一条流水线——例如把 `Mimi` 编解码器接到 `Moshi` 或自定义 `Qwen` 主干，把 `Whisper` 特征提取器接到 `FunASR` 或 `ESPnet` 解码器，或把 `F5-TTS` 流匹配速度场接入 `CosyVoice` 声码器。此时最隐蔽的线上事故并非程序崩溃，而是**形状偶然兼容、代码静默通过但声学语义完全错位**。

![图140 跨仓库音频张量轴序、流时间方向与 CFG 参数化桥接拓扑](../figures/fig140_concept_tensor_axis_bridge.png)

**三步读图 140（四交界速查海报）**：

1. **横扫顶部四幅机制微图**：从左到右核对四处高频交界。`交界 1` 对比 2D 梅尔谱转置 `(B_mel, L) ↔ (L, B_mel)` 与 `center=False` 因果截断；`交界 2` 以 3D 立方体演示 `(B, Q, T) → (B, T, Q)` 必用 `swap` 禁 `reshape`，以及 GQA 必用 `repeat` 禁 `tile`；`交界 3` 对比 OT-CFM 正向 $\tau: 0\to 1$、EDM 逆向 $s = 1 - \tau$ 速度反号及 $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$ 换算；`交界 4` 给出 FuMa 到 AmbiX 通道重排、$W_{\mathrm{FOA}}\times\sqrt{2}$ 缩放与互补 OLA 消爆音。
2. **自上而下对照中段规则与红框事故**：每列中段浓缩 3 条可直接写入断言的规则，红框点出漏检引发的典型事故，如 $T = Q$ 时 `reshape` 静默通过却令 SNR 跌破 $0\ \mathrm{dB}$，或声道错序导致方位角偏转 $90^\circ$。
3. **落眼最底栏全局防线**：把 `F = N_fft/2 + 1`、`cu_seqlens` 变长隔离与 `T = Q` 边界单测写入 CI，把四类静默错位拦在上线前。

<a name="sec-21-2-1"></a>

### 21.2.1 主流音频与全模态开源框架张量轴序总对照

| 数学对象与符号 | 本书纯 NumPy 规范轴序 | 主流上游开源库实际布局 | 安全桥接转换操作 | 高危静默失效场景 |
|---|---|---|---|---|
| 原始波形 $x[n]$ | `(B, C, N_sig)` | `torchaudio` / `Mimi`：`(B, C, N)`；`soundfile` / `scipy`：`(N, C)` | `wav.T` 后扩维；单声道显式 `reshape(1, 1, -1)` | 双声道 `(N, 2)` 错当 `(C, N)` 令时间轴仅剩 2 采样点 |
| STFT 复谱 $X[k,\ell]$ | `(C, F, L_stft)` | `torch.stft` / `librosa`：`(..., F, L)`；部分 C++ 引擎：`(L, F)` | 固定 `F = N_fft // 2 + 1` 并断言锁死轴长 | `center=True` 反射填充令流式首帧泄漏未来半窗 |
| 对数梅尔谱 $\mathbf{M}_{\mathrm{mel}}$ | `(B, B_mel, L_stft)` | `Whisper` / `Qwen-Audio`：`(B, 80/128, L)`；`ESPnet` / `WeNet`：`(B, L, 80)` | `np.swapaxes(mel, 1, 2)` 并校验 `B_mel` 与标度 | 混用 HTK 与 Slaney 致低频共振峰错位 $2\sim 3$ 频带 |
| 离散音频 token $a_{t,q}$ | `(B, T, Q)`（时间优先） | `EnCodec` / `DAC` / `Mimi`：`(B, Q, T)`；`Moshi` / `Qwen-TTS`：`(B, T, Q)` | 强制 `np.swapaxes(codes, 1, 2)`，禁止 `reshape` | $T = Q$ 时 `reshape` 静默通过，SNR 跌破 $0\ \mathrm{dB}$ |
| Transformer 隐状态 $\mathbf{h}_t$ | `(B, T, d_model)` | `HF Transformers`：`(B, T, D)`；`FlashAttention varlen`：`(T_total, D)` + `cu_seqlens` | 按 `cu_seqlens` 逐样本拆包，核对 `max_seqlen` | 漏传 `cu_seqlens` 引发跨样本说话人串音泄漏 |
| GQA 键值缓存 | `(L_lyr, 2, B, n_kv, T, d_k)` | `vLLM-Omni`：`(num_blocks, block_size, n_kv, d_k)`；HF：`(B, n_kv, T, d_k)` | 用 `np.repeat(K, n_h // n_kv, axis=head_axis)` | 错用 `np.tile` 令一半查询头配对到错误键值头 |
| 一阶全景声 FOA | `(4, N_sig)` ACN $[W_{\mathrm{FOA}}, Y, Z, X]$ | AmbiX（ACN/SN3D）：$[W_{\mathrm{FOA}}, Y, Z, X]$；FuMa：$[W_{\mathrm{FOA}}/\sqrt{2}, X, Y, Z]$ | 重排 `[0, 2, 3, 1]` 并对 FuMa 压力通道乘 $\sqrt{2}$ | 通道未换算导致方位角偏转 $90^\circ$ 且俯仰反转 |
| 3D TMRoPE 与视频张量 | 位置 `(3, B, T)`；视频 `(B, T_vid, C, H, W)` | `Qwen2.5/3-Omni`：位置 `(3, B, T)`；`LTX-2` / 视频 VAE：`(B, C, T_vid, H, W)` | 显式 `np.moveaxis(vid, 1, 2)` 并校验 `t_clk` | `T_vid` 与 `C` 错位把颜色当时间步或音画脱节 |
| 全双工双流 token $a_{t,q}^{(\mathrm{usr/sys})}$ | `(B, 2, T, Q)`（双流分轴） | `Moshi` / `PersonaPlex`：拼接 `(B, T, Q_usr + Q_sys)` 或 `(B, Q_tot, T)` | 先 `swapaxes` 再按 `Q_usr` 与 `Q_sys` 显式切片 | 切片错位把用户流当系统流解码，触发回声复读 |

**变长打包与 `cu_seqlens` 说明**：训练或推理时把多条长短不一的音频首尾拼成一维长序列 `(T_total, D)` 以省去无效 `<pad>` 计算，`cu_seqlens = [0, L1, L1 + L2, ...]` 记录每条样本的累积边界，告诉 FlashAttention 算子在此切断注意力掩码、隔离不同说话人。

**2×2 玩具张量切片演示：为什么 `reshape` 会静默绞碎码本？** 设单个样本（$B=1$）含 $Q=2$ 层码本（行 0 语义 `s`，行 1 声学 `a`）与 $T=2$ 帧，行优先底层内存依次为 `s0, s1, a0, a1`。`reshape(1, 2, 2)` 不移动任何内存，把第 1 帧语义 `s1` 错当第 0 帧声学；唯有 `swapaxes(1, 2)` 才能把同一时刻的语义与声学对齐：

```python
import numpy as np

# 编解码器输出 (B=1, Q=2, T=2): 行 0 为语义 [s0, s1], 行 1 为声学 [a0, a1]
codes_bqt = np.array([[["s0", "s1"], ["a0", "a1"]]])  # 底层内存: [s0, s1, a0, a1]

# 错误: reshape 仅改视图不换轴，frame0=['s0','s1'], frame1=['a0','a1']
bad_btq = codes_bqt.reshape(1, 2, 2)

# 正确: swapaxes(1, 2) 真正交换 Q 与 T 轴，每帧配齐 (语义, 声学)
good_btq = np.swapaxes(codes_bqt, 1, 2)   # frame0=['s0','a0'], frame1=['s1','a1']
```

<a name="sec-21-2-2"></a>

### 21.2.2 跨仓数学约定精确换算公式

以下六条闭式恒等式精确转换跨开源仓库最高发的数学口径差异，每条附紧邻符号释义：

**（1）HTK 与 Slaney 梅尔标度换算**：HTK 全频带采用单一对数曲线，而 Whisper 与 `librosa` 默认的 Slaney 标度在 $1000\ \mathrm{Hz}$ 以下为线性分段、以上为对数分段，并对三角滤波器施加面积归一化 $2 / (f_{m+1} - f_{m-1})$：

$$\begin{aligned}
m_{\mathrm{HTK}}(f) &= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
m_{\mathrm{Slaney}}(f) &= \begin{cases}
\dfrac{3 f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln 6.4}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}.
\end{cases}
\end{aligned} \tag{21-1}$$

式中：$f$ 为物理频率（$\mathrm{Hz}$），$m_{\mathrm{HTK}}(f)$ 与 $m_{\mathrm{Slaney}}(f)$ 分别为两套标度的梅尔刻度值；在 $f = 1000\ \mathrm{Hz}$ 处 Slaney 两段精确连续等于 `15.0`。

**（2）偶数级 FSQ 预平移取整（Mentzer 规范 vs. 第 3 章 §3.2.4 规范）**：当某维级数 $L_j$ 为偶数时，格点关于原点半格对称（无 `0` 码点），直接对 $h_j\tanh(z)$ 取整会截掉两端码点，须预平移或加 Mentzer 偏移：

$$\begin{aligned}
d_j^{\mathrm{pre}} &= \operatorname{clip}\!\left(\operatorname{round}\!\bigl(h_j\tanh(z) + h_j\bigr),\; 0,\; L_j - 1\right) \in \{0, 1, \dots, L_j - 1\}, \\
\hat{z}_j^{\mathrm{Mentzer}} &= \operatorname{round}\!\bigl(\tilde{h}_j\tanh(z + \psi_j) - \delta_j\bigr),\qquad \tilde{h}_j = \frac{(L_j - 1)(1 - \varepsilon)}{2}.
\end{aligned} \tag{21-2}$$

式中：$z$ 为待量化标量，$L_j$ 为第 $j$ 维离散级数，$h_j = (L_j - 1)/2$ 为半宽，$\delta_j = 0.5$、$\psi_j = \operatorname{atanh}(\delta_j / \tilde{h}_j)$ 为偶数级中心偏置，$\varepsilon \ll 1$ 防止 $\tanh$ 饱和区踩在半整数跳变点或越界。10 秒验算：取 $L_j=4$（$h_j=1.5$）与 $z=2.0$，有 $1.5\tanh(2.0)\approx 1.4460$，未平移取整得 `1`（丢失顶档），预平移得 $\operatorname{round}(1.4460+1.5)=3$ 完整覆盖 4 级。

**（3）OT-CFM 正向时间 $\tau:0\to 1$ 与 DDPM/Rectified 逆向时间 $s:1\to 0$ 换算**：把生成过程看作噪声与数据之间的匀速直线搬运，反转时间轴即反转速度矢量方向；令 $s = 1 - \tau$：

$$\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} = \mathbf{v}_{\mathrm{OT}}(\mathbf{x}_\tau, \tau) = -\,\mathbf{v}_{\mathrm{rev}}(\mathbf{x}_{1-s}, s) = \mathbf{x}_1 - \mathbf{x}_0 \tag{21-3}$$

式中：$\mathbf{x}_0$ 为先验高斯噪声，$\mathbf{x}_1$ 为目标声学特征，$\tau \in [0, 1]$ 为正向流时间，$s = 1 - \tau$ 为逆向扩散时间，$\mathbf{v}_{\mathrm{OT}}$ 与 $\mathbf{v}_{\mathrm{rev}}$ 分别为正向与逆向速度场。10 秒验算：$\mathbf{x}_0=[-1.0,0.5]^\top,\ \mathbf{x}_1=[2.0,-1.5]^\top$ 得 $\mathbf{v}_{\mathrm{OT}}=[3.0,-2.0]^\top=-\mathbf{v}_{\mathrm{rev}}$，4 步（$\Delta\tau=0.25$）正向积分恰到 $[2.0,-1.5]^\top$，反号则反冲至 $[-4.0,2.5]^\top$。

**（4）无分类器引导（CFG）两套等价参数化换算**：把“条件减无条件”差向量视作提词拉力，形式 A 从无条件锚点出发拉 $w_{\mathrm{cfg}}$ 倍（$w_{\mathrm{cfg}} = 1$ 无引导），形式 B 从条件锚点继续外推 $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$ 倍（$\alpha_{\mathrm{cfg}} = 0$ 无引导）：

$$\tilde{\mathbf{v}}_{\mathrm{A}}(w_{\mathrm{cfg}}) = \mathbf{v}_u + w_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u) = \mathbf{v}_c + (w_{\mathrm{cfg}} - 1)(\mathbf{v}_c - \mathbf{v}_u) = \tilde{\mathbf{v}}_{\mathrm{B}}(\alpha_{\mathrm{cfg}}) \tag{21-4}$$

式中：$\mathbf{v}_u$ 为无条件速度场，$\mathbf{v}_c$ 为条件速度场，$w_{\mathrm{cfg}} \ge 1$ 为形式 A 引导权重，$\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1 \ge 0$ 为形式 B 偏移权重。10 秒验算：取 $v_u=0.4,\ v_c=1.6,\ w_{\mathrm{cfg}}=3.0$，形式 A 得 $0.4+3.0\times 1.2=4.0$，形式 B 传 $\alpha_{\mathrm{cfg}}=2.0$ 同样得 $1.6+2.0\times 1.2=4.0$（误直接传 `3.0` 会膨胀至 `5.2`）。

**（5）流式实时因子帧移归一化与队列积压律**：流式吞吐取决于每段新增帧移能否在到达间隔内算完，而非重叠整窗长度；只要单步耗时超帧移，欠账就会随推流时长线性累积：

$$\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{comp}}}{D_{\mathrm{hop}}} = \frac{D_{\mathrm{win}}}{D_{\mathrm{hop}}}\,\mathrm{RTF}_{\mathrm{win}}, \qquad L_{\mathrm{queue}}(T_{\mathrm{stream}}) = \max\!\left(0,\; \bigl(\mathrm{RTF}_{\mathrm{hop}} - 1\bigr)\,T_{\mathrm{stream}}\right) \tag{21-5}$$

式中：$T_{\mathrm{comp}}$ 为单步推理挂钟耗时，$D_{\mathrm{hop}}$ 为相邻两次触发间新增音频时长，$D_{\mathrm{win}}$ 为重叠分析窗长，$T_{\mathrm{stream}}$ 为连续推流时长，$L_{\mathrm{queue}}$ 为无界排队积压滞后。10 秒验算：$D_{\mathrm{win}}=320\ \mathrm{ms},\ D_{\mathrm{hop}}=80\ \mathrm{ms},\ T_{\mathrm{comp}}=100\ \mathrm{ms}$ 时，真实 $\mathrm{RTF}_{\mathrm{hop}}=100/80=1.25$（非窗长虚值 `0.3125`），推流 $10\ \mathrm{s}$ 即积压 $(1.25-1)\times 10\ \mathrm{s}=2.5\ \mathrm{s}$。

**（6）十进制比特率与二进制显存精确换算系数**：通信带宽按十进制 $10^3$ 计比特，显存芯片按二进制 $2^{10}$ 计字节，两套体系混用会系统性错估显存余量与码率预算：

$$\frac{1\ \mathrm{MiB}}{1\ \mathrm{MB}} = \frac{2^{20}}{10^6} \approx 1.048576, \qquad \frac{1\ \mathrm{GiB}}{1\ \mathrm{GB}} = \frac{2^{30}}{10^9} \approx 1.073742, \qquad \frac{1\ \mathrm{KiB/s}}{1\ \mathrm{kbps}} = \frac{8 \times 1024}{1000} = 8.192 \tag{21-6}$$

式中：`MiB`/`GiB` 为二进制容量单位（$2^{20}$ / $2^{30}$ 字节），`MB`/`GB` 为十进制容量单位（$10^6$ / $10^9$ 字节），`kbps` 为十进制千比特每秒（$1000\ \mathrm{bit/s}$），`KiB/s` 为二进制千字节每秒（$8192\ \mathrm{bit/s}$）。10 秒验算：$23.0\ \mathrm{GiB}\times 1.073742=24.696\ \mathrm{GB}$，装入十进制 `24 GB` 池溢出 `663.82 MiB`；`1.1 kbps` 实为 `137.5 B/s`，误当 `1.1 KiB/s` 会放大 `8.192×`。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?embed=1" data-sim-title="Lab 2 互动微模拟器：多流延迟模式网格与 3D TMRoPE 音画同步时钟">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 2 多流延迟模式与 3D TMRoPE 时钟网格
      <span class="sim-embed-sub">对照式 (21-11) 与 (21-12)，可视化 MusicGen 阶梯延迟 vs. Moshi 单步延迟，以及 40 ms 物理墙钟截断漂移</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab02_delay_pattern_tmrope.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-21-3"></a>

## 21.3 Top-25 最核心术语速查与双语词典单源入口

为避免与独立词典重复维护造成口径漂移，全书完整的 **151 条中英双语规范术语**（含 A–Z 英文缩写索引、一句话定义、常见误区与首次主讲章节）实行单源维护：

- **交互式在线检索（推荐）**：直接打开 **[交互术语与符号词典](../site/glossary.html)**，支持按中英文关键词实时过滤、字母跳转与 18 组撞车警告联动查看；
- **Markdown 源文件直查**：查阅 [`docs/glossary.md`](../docs/glossary.md)（按七大板块与 [A–Z 索引](../docs/glossary.md#az-index) 编目）。

下表精选跨章出现频率最高、初学者最容易绊脚的 **Top-25 核心术语**作案头直查；其余 126 条词条请查阅紧随的七大板块直达总表或上方 [交互术语词典](../site/glossary.html)：

| 中文规范术语 | 英文规范术语 | 大白话释义与工程直觉 | 常用简称 | 主讲章节 |
|---|---|---|---|---|
| 模态速率鸿沟 | Modality Rate Mismatch | 波形每秒数万采样、语音帧每秒几十帧、文本每秒数词，三者步频相差数个量级 | — | Ch 1 §1.2 |
| 语音税 | Voice Tax | 同一大模型看文字能做对推理题，换语音输入却明显掉分的跨模态落差 | — | Ch 1 §1.4, Ch 12 |
| 对数梅尔频谱图 | Log-Mel Spectrogram | 模拟人耳低频细、高频粗的听觉特性，把功率谱压缩为对数热力图（80/128 频带） | Log-Mel | Ch 0 §0.2, Ch 2 |
| 残差向量量化 | Residual Vector Quantization | 第 1 层码本抓主干轮廓，后续每层专门量化上一层剩下的误差残差 | RVQ | Ch 3 §3.2 |
| 分裂残差向量量化 | Split Residual Vector Quantization | 将语义蒸馏码本与声学残差码本拆为独立支路，防止重建损失挤占语义（如 Mimi） | Split-RVQ | Ch 3 §3.3 |
| 有限标量量化 | Finite Scalar Quantization | 取消显式码本，把每维连续值压到固定整数格点拼成隐式词表，天然防死码 | FSQ | Ch 3 §3.2 |
| 互补重叠相加流式解码 | Complementary Overlap-Add Decoding | 分块合成波形时在交界施加相加恒为 `1` 的淡出淡入窗，消除块边界咔哒爆音 | OLA | Ch 3 §3.5, Ch 14 |
| 分组查询注意力 | Grouped-Query Attention | 多个查询头共享同一键值头，大幅压低流式 KV 显存与带宽；展开必用 `repeat` | GQA | Ch 0 §0.2, Ch 6 |
| 三维时间对齐旋转位置编码 | Time-Aligned Multimodal RoPE | 文本、音频、视频共享同一物理挂钟网格（如 `40 ms`/格），对齐跨模态事件 | TMRoPE | Ch 6 §6.3 |
| 多码本延迟排布模式 | Multi-Stream Delay Pattern | 让精细声学码本比粗语义码本晚排几步，并行吐全层同时保持因果依赖 | — | Ch 6 §6.1 |
| 思考者-发声者解耦架构 | Thinker–Talker Decoupled Architecture | 重语义大脑（Thinker）与轻低延迟声学嘴（Talker）拆开缩放与部署 | Thinker–Talker | Ch 6 §6.3 |
| 连接主义时序分类 | Connectionist Temporal Classification | 引入空白符 $\varnothing$ 折叠单调帧路径，免逐帧人工对齐训练 ASR（先去重再删空） | CTC | Ch 4 §4.1 |
| 最优传输条件流匹配 | Optimal-Transport Conditional Flow Matching | 令高斯噪声沿笔直匀速路线走向目标声学特征，几步欧拉积分即可高质量合成 | OT-CFM | Ch 5 §5.2, Ch 8 |
| 无分类器引导 | Classifier-Free Guidance | 把“条件预测减无条件预测”放大 $w_{\mathrm{cfg}}$ 倍，增强文本与音色贴合度 | CFG | Ch 5 §5.2, Ch 8 |
| 全双工五态决策状态机 | Five-State Full-Duplex FSM | 显式区分空闲、倾听、等待、发言、双讲五态，借 `WAIT/DUAL` 避免误抢话 | 5-State FSM | Ch 9 §9.1 |
| 语义轮次结束预测 | Semantic End-of-Turn Prediction | 区分思考换气停顿与真正问完，降低全双工停顿抢话率（TOR） | EOT | Ch 9 §9.2 |
| 执行代际围栏与幻影回滚 | Execution-Generation Fencing & Rollback | 打断即递增代际 $g_j$ 拦截过时异步工具，并按已播毫秒裁剪未播幻影历史 | — | Ch 10 §10.1, §10.3 |
| 灾难性遗忘与文本回放 | Catastrophic Forgetting & Text Replay | 猛训语音易遗忘文本推理；均衡 SFT 按 `15%～30%`、持续预训练或重音频 LoRA 约 `50%` 混回纯文本语料稳住智商（见[§21.1.3 符号总表](#sec-21-1-3)） | — | Ch 11 §11.5, Ch 12 §12.1 |
| 群体相对与序列策略优化 | GRPO / Group Sequence Policy Optimization | 省去价值网络做组内相对打分；GSPO 改用序列几何均值比率，滤除 MoE 路由抖动 | GRPO / GSPO | Ch 13 §13.2, App C §23.1 |
| 可微奖励优化 | Differentiable Reward Optimization | 借直通 Gumbel-Softmax 将冻结多任务奖励模型梯度直接反传回音频 LM | DiffRO | Ch 13 §13.2, App C §23.1 |
| 三子系统异构混合精度量化 | Three-Subsystem Heterogeneous Quantization | 按二阶海森敏感度配位宽：LLM 压至 4–8 bit，声码器末层锁死 FP16/FP32 防破音 | — | Ch 14 §14.3, App C §23.6 |
| 量化词义盲点 | Quantization Lexical Blindspot | 量化后干净 ASR WER 看似不变，情感、声调与微弱副语言却已坍塌的评测盲区 | — | Ch 14 §14.3 |
| 实时率与首音抵达延迟 | Real-Time Factor / Time-to-First-Audio | `RTF` 须按新增帧移时长 $D_{\mathrm{hop}}$ 归一化（须 `<1`）；`TTFA` 衡量开口等待 | RTF / TTFA | Ch 1 §1.4, Ch 14, 15 |
| 原声 vs. 重建音色相似度 | Codec Coloration Bias (`SIM-o` vs. `SIM-r`) | 跨模型克隆评测须对齐原始提示 `SIM-o`，用同编解码重建 `SIM-r` 会虚增分数 | SIM-o / SIM-r | Ch 3, Ch 5, Ch 15 |
| 一阶全景声与吸收态掩码离散扩散 | First-Order Ambisonics / Absorbing-Mask MDLM | FOA 四通道记录 3D 旋转等变声场；MDLM 从全 `[MASK]`（公式简记 `[M]`）多轮并行揭开音频 token | FOA / MDLM | Ch 17 §17.3, Ch 18 §18.3 |

按七大专题板块直达 [`docs/glossary.md`](../docs/glossary.md) 全部 **151 条**词典记录：

| 词条区间 | 完整词典分组直达（`docs/glossary.md`） | 覆盖章节 | 收录数 |
|---|---|---|---:|
| [`#001–#030`](../docs/glossary.md#group-1) | 信号处理、数学底座与听觉前端 | 第 0～2 章 | `30` |
| [`#031–#047`](../docs/glossary.md#group-2) | 神经音频编解码器、离散化与流式声码器 | 第 3 章 | `17` |
| [`#048–#078`](../docs/glossary.md#group-3) | 多流全模态主干、识别翻译、合成与音视频生成 | 第 4～8 章 | `31` |
| [`#079–#092`](../docs/glossary.md#group-4) | 数据工程、多模态预训练、偏好优化与音频 RL | 第 11～13 章 | `14` |
| [`#093–#109`](../docs/glossary.md#group-5) | 全双工口语对话与实时语音智能体工程 | 第 9～10 章 | `17` |
| [`#110–#124`](../docs/glossary.md#group-6) | 流式推理服务、边缘异构量化与评测基准体系 | 第 14～15 章 | `15` |
| [`#125–#151`](../docs/glossary.md#group-7) | 空间声学、连续扩散、安全水印、具身、临床与证明 | 第 16～23 章 | `27` |

---

<a name="sec-21-4"></a>

## 21.4 四张核心公式速查卡

本节将全书最高频的核心方程浓缩为四张按子系统划分的速查卡，全部遵守 `N1`–`N8` 符号规范并在每条公式紧邻下方给出符号速译，便于推导复习、容量核算与线上排障。

<a name="sec-21-4-1"></a>

### 21.4.1 速查卡一：信号前端、STFT、梅尔谱与卷积感受野

**（1）奈奎斯特混叠、PCM 量化信噪比与码率**：

$$\begin{aligned}
f_{\mathrm{alias}}(f, f_s) &= \left\lvert f - \operatorname{round}\!\left(\frac{f}{f_s}\right) f_s \right\rvert, \qquad
\mathrm{SQNR}_{\mathrm{dB}} \approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}, \\
R_{\mathrm{PCM}} &= f_s B_{\mathrm{bit}} C, \qquad
R_{\mathrm{aud}} = f_r \sum_{q=1}^{Q} \log_2 V_q.
\end{aligned} \tag{21-7}$$

式中：$f$ 为原始频率，$f_s$ 为采样率，$B_{\mathrm{bit}}$ 为 PCM 位深，$C$ 为声道数，$f_r$ 为 token 帧率，$Q$ 为码本层数，$V_q$ 为第 $q$ 层码本大小。快算：高频超 $f_s/2$ 折返、位深每增 1 bit 降噪 `6.02 dB`；$f=9\ \mathrm{kHz}, f_s=16\ \mathrm{kHz}\Rightarrow f_{\mathrm{alias}}=7\ \mathrm{kHz}$；16 bit 约 `98.09 dB`；Mimi $12.5\times 8\times \log_2 2048=1.1\ \mathrm{kbps}$。

**（2）STFT 复谱与钳位对数梅尔谱**：周期（DFT-even）Hann 窗在 $50\%$ 重叠（$H = N_{\mathrm{win}}/2$）下满足线性 COLA $\sum_\ell w_{\mathrm{win}}[n - \ell H] = 1.0$；若分析与合成同窗，平方和须取 $75\%$ 重叠（$C = 1.5$）或 $50\%$ 重叠的根号 Hann 窗（$C = 1.0$）。

$$\begin{aligned}
X[k,\ell] &= \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w_{\mathrm{win}}[n]\, e^{-\mathrm{j} 2\pi k n / N_{\mathrm{fft}}}, \\
\mathbf{M}_{\mathrm{mel}} &= \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2,\; \varepsilon_{\mathrm{floor}}\right)\right).
\end{aligned} \tag{21-8}$$

式中：$x[\cdot]$ 为时域采样，$w_{\mathrm{win}}[n]$ 为窗函数，$N_{\mathrm{win}}, H, N_{\mathrm{fft}}$ 为窗长、帧移与 FFT 点数，$\mathbf{W}_{\mathrm{mel}}$ 为梅尔滤波器矩阵，$\varepsilon_{\mathrm{floor}}$（常用 $10^{-5}$）为静音钳位下限。快算：$f_s=16\ \mathrm{kHz}, N_{\mathrm{fft}}=512$ 频宽 `31.25 Hz`；静音 $E=0$ 钳位得 $\ln(10^{-5})\approx -11.51\ \mathrm{nats}$ 且零梯度。

**（3）多层 1D 卷积累积步幅、感受野与因果左填充**：仅向历史补零防未来泄漏，给定初值 $S_0 = 1,\ R_0 = 1$：

$$S_l = \prod_{j=1}^{l} s_j, \qquad R_l = R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad P_{\mathrm{left}}^{(l)} = (k_l - 1)\, d_l, \qquad P_{\mathrm{right}}^{(l)} = 0 \tag{21-9}$$

式中：$k_l, s_l, d_l$ 为第 $l$ 层核宽、步幅与膨胀率，$S_l, R_l$ 为累积步幅与感受野，$P_{\mathrm{left}}^{(l)}, P_{\mathrm{right}}^{(l)}$ 为严格因果左/右填充量。快算：三层 $(k_l,s_l,d_l)=(3,1,1),(3,1,2),(3,1,4)$ 得 $P_{\mathrm{left}}=2,4,8$、$R_3=1+2+4+8=15$ 点。

<a name="sec-21-4-2"></a>

### 21.4.2 速查卡二：神经编解码、多流自回归、GQA 与 3D TMRoPE

**（1）VQ-VAE 直通估计器与 RVQ 残差能量**：对该级残差分布，若每个分区的码字取条件均值，它最小化区内均方误差，不劣于零向量重建，按分区概率加权可得期望能量不增；若码本含零码字则逐样本不增。例如残差 $0.1$ 与 $1.9$ 等概率出现且仅有一质心 $1$ 时，均方从 $1.81$ 降至 $0.81$，首项却由 $0.01$ 升至 $0.81$；增添零码字后首项选零，误差维持 $0.01$。

$$\begin{aligned}
\mathbf{r}_{t,0} &= \mathbf{z}_t, \qquad a_{t,q} = \arg\min_{k} \|\mathbf{r}_{t,q-1} - \mathbf{e}_{q,k}\|_2^2, \qquad \mathbf{r}_{t,q} = \mathbf{r}_{t,q-1} - \mathbf{e}_{q,a_{t,q}}, \\
\hat{\mathbf{z}}_t &= \mathbf{z}_t + \operatorname{sg}\!\left[\sum_{q=1}^{Q}\mathbf{e}_{q,a_{t,q}} - \mathbf{z}_t\right], \qquad \mathbb{E}\!\left[\|\mathbf{r}_{t,q}\|_2^2\right] \le \mathbb{E}\!\left[\|\mathbf{r}_{t,q-1}\|_2^2\right].
\end{aligned} \tag{21-10}$$

式中：$\mathbf{z}_t$ 与 $\hat{\mathbf{z}}_t$ 为量化前后特征向量，$\mathbf{e}_{q,k}$ 为第 $q$ 层第 $k$ 号码字，$\mathbf{r}_{t,q}$ 为第 $q$ 级残差，$a_{t,q}$ 为选定索引，$\operatorname{sg}[\cdot]$ 为停止梯度算子。

**（2）多流延迟模式（Delay Pattern）联合概率**：各层码本阶梯错拍换单步并行吐字，偏移 $\Delta_q \in \mathbb{Z}_{\ge 0}$，总步数 $T + \Delta_{\max}$，附加延迟 $\Delta_{\max}/f_r$：

$$P(\mathbf{a}_{1:T,1:Q}) = \prod_{s=1}^{T + \Delta_{\max}} \prod_{q=1}^{Q} P\!\left(a_{s-\Delta_q,\, q} \,\Big|\, \{a_{s'-\Delta_{q'},\, q'} : s' < s\}\right) \tag{21-11}$$

式中：$s$ 为调度步号，$T$ 为帧长，$Q$ 为码本层数，$\Delta_q$ 为第 $q$ 层延迟步数，$\Delta_{\max} = \max_q \Delta_q$。快算：Moshi $f_r=12.5\ \mathrm{Hz},\ \Delta_{\max}=1$，附加延迟 $1/12.5=80\ \mathrm{ms}$，$T=100$ 帧走 `101` 步。

**（3）GQA 注意力、1D RoPE 相对位移不变性与 KV 缓存字节账本**：旋转正交性使内积仅看相对距 $n-m$，频率 $\theta_j = \theta_{\mathrm{base}}^{-2(j-1)/d_k}$，纯文本 3D TMRoPE 取 $(t,t,t)$ 退化为 1D RoPE：

$$\begin{aligned}
\mathbf{R}(\theta_j m)^\top \mathbf{R}(\theta_j n) &= \mathbf{R}\!\bigl(\theta_j(n - m)\bigr), \\
\mathrm{VRAM}_{\mathrm{KV}} &= 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot n_{\mathrm{kv}} \cdot T \cdot d_k \cdot \frac{b_{\mathrm{kv}}}{8}\ \mathrm{bytes}.
\end{aligned} \tag{21-12}$$

式中：$\mathbf{R}(\cdot)$ 为二维旋转阵，$m,n$ 为查询与键位置，$L_{\mathrm{lyr}}$ 为层数，$B$ 为批次样本数，$n_{\mathrm{kv}}$ 为键值头数，$d_k$ 为单头维度，$b_{\mathrm{kv}}$ 为 KV 位宽（`2` 计 K/V 两份）。快算：$L_{\mathrm{lyr}}=28, B=1, n_{\mathrm{kv}}=4, T=1024, d_k=128, b_{\mathrm{kv}}=16\Rightarrow 56.0\ \mathrm{MiB}$。

<a name="sec-21-4-3"></a>

### 21.4.3 速查卡三：CTC/RNN-T 对齐、OT-CFM 流匹配与音频强化学习

**（1）CTC 路径折叠概率与精确对数几率梯度**：梯度即“预测概率减对齐后验占有率”；扩展标签 $\mathbf{y}' = (\varnothing, y_1, \varnothing, \dots, y_U, \varnothing)$，前向后向求和得总似然：

$$P(\mathbf{y}\mid \mathbf{X}) = \sum_{\boldsymbol{\pi}\in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p_{t,\pi_t}, \qquad \frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = p_{t,k} - \frac{1}{P(\mathbf{y}\mid \mathbf{X})}\sum_{s:\, y'_s = k} \alpha_t(s)\,\beta_t(s) \tag{21-13}$$

式中：$p_{t,k}, z_{t,k}$ 为第 $t$ 帧标签 $k$ 概率与对数几率，$\alpha_t(s)$ 为前向变量，$\beta_t(s)$ 与第 4 章统一取**排他型**后向变量（不含 $p_{t,y'_s}$；Graves 包含型须再除以 $p_{t,k}$）。快算：$T=2$ 标 `a`、每帧 $p(\mathrm{a})=p(\varnothing)=0.5$，三路径和 $P=0.75$，帧 1 梯度 $0.5-0.5/0.75=-1/6$。

**（2）OT-CFM 直线流匹配与 Dual-CFG**：回归恒定直线速度并叠加两路条件外推；遵循铁律 `N2`，$\tau \in [0, 1]$ 从噪声 $\mathbf{x}_0$ 走向数据 $\mathbf{x}_1$：

$$\begin{aligned}
\mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1}\!\left[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau,\tau,\mathbf{c}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\right], \\
\tilde{\mathbf{v}} &= \mathbf{v}(\varnothing,\varnothing) + w_1\bigl(\mathbf{v}(\mathbf{c}_1,\varnothing) - \mathbf{v}(\varnothing,\varnothing)\bigr) + w_2\bigl(\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2) - \mathbf{v}(\mathbf{c}_1,\varnothing)\bigr).
\end{aligned} \tag{21-14}$$

式中：$\mathbf{v}_\theta$ 为预测速度场，$\mathbf{c}_1,\mathbf{c}_2$ 为双模态条件（如文本与画面），$w_1,w_2 \ge 1$ 为两路引导权重。快算：$\mathbf{v}(\varnothing,\varnothing)=0,\ \mathbf{v}(\mathbf{c}_1,\varnothing)=1,\ \mathbf{v}(\mathbf{c}_1,\mathbf{c}_2)=1.5,\ w_1=2, w_2=3\Rightarrow \tilde{\mathbf{v}}=0+2(1)+3(0.5)=3.5$。

**吸收态离散扩散（MDLM）ELBO（复述自附录 C 式 `(23-20)`，铁律 `N2` 反向时间）**：前向掩码时间 $\tau_{\mathrm{mask}} = 1 - \tau \in [0, 1]$（$0$ 洁净 $\to 1$ 全掩码）将洁净序列 $\mathbf{x}_0$ 吸收为 `[MASK]`（公式简记 `[M]`）：

$$-\ln p_\theta(\mathbf{x}_0) \le \int_0^1 \frac{-\bar{\alpha}'_{\tau_{\mathrm{mask}}}}{1 - \bar{\alpha}_{\tau_{\mathrm{mask}}}}\,\mathbb{E}_{q(\mathbf{x}_{\tau_{\mathrm{mask}}}\mid \mathbf{x}_0)}\!\left[\sum_{i:\, x_{\tau_{\mathrm{mask}},i}=\mathrm{[M]}} -\ln \hat{p}_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})\right]\mathrm{d}\tau_{\mathrm{mask}}.$$

式中：$\bar{\alpha}_{\tau_{\mathrm{mask}}}$ 为洁净 token 存活率，$\bar{\alpha}'_{\tau_{\mathrm{mask}}}$ 为其导数，$\hat{p}_\theta(x_{0,i}\mid \mathbf{x}_{\tau_{\mathrm{mask}}})$ 为去噪网络预测概率。快算：线性调度 $\bar{\alpha}_{\tau_{\mathrm{mask}}}=1-\tau_{\mathrm{mask}}$ 下外层 $1/\tau_{\mathrm{mask}}$ 与掩码概率 $\tau_{\mathrm{mask}}$ 奇点相消，单 token 交叉熵 $0.40+1.20\tau_{\mathrm{mask}}$ 积分恒得 `1.0000 nats`。

**（3）DPO、GRPO、GSPO 与 DiffRO 核心目标**（DPO 拉开胜负对数比、GSPO 按长度开方抑 MoE 路由抖动；完整证明见附录 C §23.1）：

$$\begin{aligned}
\mathcal{L}_{\mathrm{DPO}}(\theta) &= -\mathbb{E}\!\left[\ln \sigma\!\left(\beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right], \\
\hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad s_j(\theta) = \left(\frac{\pi_\theta(y_j\mid x)}{\pi_{\mathrm{old}}(y_j\mid x)}\right)^{1/|y_j|}, \\
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} &= \frac{1}{T_g}\,\tilde{y}_{t,k}\!\left(\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,k}} - \sum_{v=1}^{V}\tilde{y}_{t,v}\,\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}\right).
\end{aligned} \tag{21-15}$$

式中：$y_w, y_l$ 为胜负回复，$\beta_{\mathrm{DPO}}$ 为逆温系数，$\mu_R, \sigma_R$ 为组内均值与标准差，$s_j(\theta)$ 为 GSPO 序列比率，$T_g$ 为 Gumbel 温度，$\tilde{y}_{t,k}$ 为软概率（硬前向直通偏差反例见附录 C §23.1.2）。快算：$\beta_{\mathrm{DPO}}=0.1$ 配对数比差 `10` 得 $-\ln\sigma(1)\approx 0.3133$；4 步比率积 `1.04` 得 $s_j=1.04^{1/4}\approx 1.0099$。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1" data-sim-title="Lab 6 互动微模拟器：二进制 GiB 显存并发计算器与异构量化试听">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 6 二进制 GiB 显存并发与三子系统异构量化验证
      <span class="sim-embed-sub">对照式 (21-16) 与 (21-17)，实时调节帧率、上下文长度与三子系统位宽，核验 H100 并发上限与量化失真</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-21-4-4"></a>

### 21.4.4 速查卡四：流式 Serving、异构量化、延迟队列与评测口径

**（1）Roofline 算术强度与 HBM 带宽并发上限**：算术强度 $I < I^* = P_{\max}/B_{\mathrm{HBM}}$ 时推理卡在显存搬运而非算力，并发上限即每帧可用带宽扣除权重后平分给各路 KV；权重与激活位宽 $b_w, b_a$ 按比特计（除以 8 得字节）：

$$\begin{aligned}
I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) &= \frac{2}{\dfrac{b_w / 8}{M} + \dfrac{b_a}{8}\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)} = \frac{16}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)}, \\
C_{\max} &= \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor
\end{aligned} \tag{21-16}$$

式中：$M$ 为单步并行 batch token 总数，$d_{\mathrm{in}}, d_{\mathrm{out}}$ 为线性层输入/输出维度，$\eta_{\mathrm{bw}}$ 为有效显存带宽利用率，$W_{\mathrm{bytes}}$ 为权重总字节数，$S$ 为每路上下文长度，$K_{\mathrm{tok}} = 2 L_{\mathrm{lyr}} n_{\mathrm{kv}} d_k (b_{\mathrm{kv}}/8)$ 为单 token KV 字节数。10 秒验算：$M=1,\ b_w=b_a=16,\ d_{\mathrm{in}}=d_{\mathrm{out}}=4096$ 得 $I\approx 1.0\ \mathrm{FLOP/B}\ll I^*\approx 295$（严格访存受限）；H100 7.6B FP16 在 $12.5\ \mathrm{Hz}$ 下单帧有效带宽减权重余量约 `173.0 GiB`、单路 8K KV 占 `1.00 GiB`，得 $C_{\max}=173$ 路（80 GiB 显存墙先卡在约 `61` 路）。

**（2）二阶海森量化损失上界、KKT 最优混合比特分配与 Kingman 排队延迟**：二阶曲率越高的子系统越怕量化噪声故应按对数增配位宽，而排队尾延迟在利用率 $\rho_{\mathrm{util}}\to 1$ 时呈双曲发散（完整证明见附录 C §23.5–§23.6）：

$$\begin{aligned}
\mathbb{E}[\Delta\mathcal{L}_l] &\approx \frac{\Delta_l^2}{24}\operatorname{Tr}(\mathbf{H}_l), \qquad
B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_m \rho_m^{N_m / N_{\mathrm{tot}}}}\right), \\
W_q^{\mathrm{Kingman}} &\approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S].
\end{aligned} \tag{21-17}$$

式中：$\Delta_l$ 为第 $l$ 层量化步长，$\operatorname{Tr}(\mathbf{H}_l)$ 为海森迹，$\bar{B}$ 为平均目标位宽，$\rho_l$ 为第 $l$ 子系统曲率敏感度密度，$N_m/N_{\mathrm{tot}}$ 为参数占比；$\rho_{\mathrm{util}}$ 为服务器利用率，$c_a^2, c_s^2$ 为到达与服务变异系数，$\mathbb{E}[S]$ 为平均服务时间。10 秒验算：敏感度密度为均值 $16\times$ 时最优位宽增配 $\frac{1}{2}\log_2 16=+2\ \mathrm{bit}$；$\rho_{\mathrm{util}}=0.8,\ c_a^2=c_s^2=1,\ \mathbb{E}[S]=50\ \mathrm{ms}$ 得排队等待 $(0.8/0.2)\times 1\times 50=200\ \mathrm{ms}$。

**（3）音频评测核心口径与 PSD 安全 FAD**：WER 统计编辑操作占比、`SIM-o` 锚定原始录音余弦相似度、`FAD` 对称特征分解后截断微负特征值 $\lambda_k^+ = \max(\lambda_k, 0)$ 以防浮点舍入引出虚数：

$$\begin{aligned}
\mathrm{WER} &= \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}}, \qquad \mathrm{SIM\text{-}o} = \frac{\mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{orig}}}{\|\mathbf{e}_{\mathrm{gen}}\|_2 \|\mathbf{e}_{\mathrm{orig}}\|_2}, \\
\mathrm{FAD}_{\mathrm{PSD}} &= \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\sum_{k=1}^{d}\sqrt{\lambda_k^+\!\left(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\right)}.
\end{aligned} \tag{21-18}$$

式中：$N_S, N_D, N_I$ 为替换、删除、插入词数，$N_{\mathrm{ref}}$ 为参考总词数；$\mathbf{e}_{\mathrm{gen}}, \mathbf{e}_{\mathrm{orig}}$ 为合成与原始参考声纹嵌入；$(\boldsymbol{\mu}_r,\boldsymbol{\Sigma}_r)$ 与 $(\boldsymbol{\mu}_g,\boldsymbol{\Sigma}_g)$ 分别为真实与生成音频嵌入均值和协方差矩阵。10 秒验算：$N_{\mathrm{ref}}=20$ 词中发生 $N_S=2, N_D=1, N_I=1$ 得 $\mathrm{WER}=20.0\%$；一维同方差高斯 $\mu_r=0,\ \mu_g=1,\ \sigma_r^2=\sigma_g^2=4$ 得 $\mathrm{FAD}_{\mathrm{PSD}}=1^2+(4+4)-2\sqrt{16}=1.0$。

---

<a name="sec-21-5"></a>

## 21.5 配套数值陷阱复算题库（独立习题册）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **15 道零 GPU 分阶练习（E21-01 ～ E21-15）**已独立迁入《卷三》配套习题册。
>
- **打开本章完整习题与分步解析**：[附录 A · 全局符号基准、张量轴序桥接、术语速查与数值陷阱 · 配套习题册（15 题）](../exercises/ex21_appendix-symbols-math.md)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E21-01` 或 `check appendix_a`
