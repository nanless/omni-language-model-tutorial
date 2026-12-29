# 附录 A · 全局符号基准、红队防撞规则与 11 旗舰张量轴序总纲

🌐 **简体中文** ｜ [English](../chapters_en/38_appendix-symbols-math.md)

> **卷七总纲定位与单源联动**：本附录隶属 **Vol.7 习题与附录卷**，是全书 **`1 + 8` 九册**（`Vol.0`～`Vol.8`）唯一的数学符号基准、红队防撞宪章、跨仓张量轴序词典与公式命名空间总表。全书 **137 条权威符号**、**30 条红队防线**与 **12 组局部消歧清单**均以 [`schema/symbols_ssot.json`](../schema/symbols_ssot.json)（`v3.0.0`）为唯一机器真源；双语术语托管于 [交互词典](../site/glossary.html) 与 [`docs/glossary.md`](../docs/glossary.md)；联动 [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-2-3)、`Lab 1/2/6` 与 [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py)（`.venv/bin/python scripts/omni_lab.py run appendix_a`）。

| 模块 | 核心内容 | 联动入口 |
|---|---|---|
| 全局基准与旧别名（[§A.1](#sec-38-1)） | `N1`～`N9` 铁律与 `P3` 旧别名收口 | `Lab 1` / [`symbols_ssot.json`](../schema/symbols_ssot.json) |
| 137 条权威符号（[§A.2](#sec-38-2)） | 6 组符号速查 + 12 组 Tier C 局部消歧 | `Lab 2` / [交互词典](../site/glossary.html) |
| 30 条红队防撞（[§A.3](#sec-38-3)） | 30 项必锁红线与跨章易混补遗 | 图 140 / `sync_ssot_artifacts.py` |
| 11 旗舰与 9 级贯通（[§A.4](#sec-38-4)） | `N9` 基础表、11 旗舰与 Case-10 第一部分 | `Lab 6` / [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py) |
| 90 命名空间与 20 式（[§A.5](#sec-38-5)、[§A.6](#sec-38-6)） | 式 (A-1) ～ 式 (A-20) 与正则防撞证明 | [卷七习题总索引](../exercises/README.md) · `omni_lab.py check appendix_a` |

---

<a id="sec-38-1"></a>

## A.1 全局符号基准（N1–N9）与 P3 历史旧别名收口

全书符号治理遵守三项原则：跨卷无歧义时保留社区通用记号；触及流时间 $\tau$、温度族 $T_*$、禁裸 $\beta$、矩阵 $\mathbf{Q}$ 六轨、异步策略 $\pi_{\mathrm{beh}}$ 或同章撞车病灶时锁定唯一单下标权威记号；不滥造三重下标。

<a id="sec-38-1-1"></a>

### A.1.1 九条全局符号基准（N1–N9）

| 编号 | 维度 | 全书权威记号 | 防冲突规则 |
|---|---|---|---|
| **N1** | 时间与索引 | $t_{\mathrm{c}}$、$n$、$[k,\ell]$、$t$、$q$、$i$、$u$ | 网络层号恒记 $l \in \{1,\dots,L_{\mathrm{lyr}}\}$，不以 $\ell$ 标层；不以 $t$ 表流时间 |
| **N2** | 流时间与延迟 | $\tau \in [0,1]$、$\tau_{\mathrm{rev}}$、$\tau_{\mathrm{mask}}$、$k_{\mathrm{lag}}$、$\Delta t_{\mathrm{tdoa}}$、$\Delta_q$ | 裸 $\tau$ 仅指正向 OT-CFM；温度归 $T_*$；声学滞后必用 $k_{\mathrm{lag}}$ |
| **N3** | 张量与词表 | $\mathbf{h}_t,\mathbf{z}_t,\mathbf{e}_{q,k}$、$\mathbf{W},\mathbf{Q},\mathbf{K},\mathbf{V}$、$\mathbf{M}_{\mathrm{mel}}$、$\mathbf{m}_{\mathrm{bin}}$、$V_{\mathrm{txt}},V_q$ | 矩阵 $\mathbf{Q}$ 六轨：$\mathbf{Q}$、$\mathbf{Q}_{\mathrm{int}}$、$\mathbf{Q}_{\mathrm{rot}}$、$\mathbf{Q}_{\mathrm{safe}}$、$\mathbf{Q}_{\mathrm{abs}}$、$\mathbf{Q}_{\mathrm{ctmc}}$ |
| **N4** | 双流与双脑 | 用户/系统 $^{(\mathrm{usr})},^{(\mathrm{sys})}$；双脑 $\mathbf{h}^{\mathrm{think}},\mathbf{h}^{\mathrm{talk}}$ | 不用下标 $u,s$，防撞 RNN-T 标签 $u$ 与采样率下标 $s$ |
| **N5** | 引导、温与 RL | $w_{\mathrm{cfg}}$、$T_{\mathrm{temp}},T_g,T_{\mathrm{mix}},T_{\mathrm{nce}}$、$\pi_\theta,\pi_{\mathrm{ref}},\pi_{\mathrm{old}},\pi_{\mathrm{beh}}$、$\hat{A}_j$、$\beta_*$ | 不得裸写温度 $T$、引导 $w$ 或 $\beta$；弃用冗长 $\pi_{\mathrm{behavior}}$ |
| **N6** | 基频与空间 | $f_0$、$W_{\mathrm{FOA}}$、$(\phi,\theta_{\mathrm{el}})$、$\kappa_{\mathrm{raw}},\kappa_{\mathrm{ex}}$、$\mathcal{D}_\phi$、$N_S,N_D,N_I$ | 大写 $F_1,F_2$ 仅表共振峰；区分 $W_{\mathrm{FOA}}$ 与 $\mathbf{W}$、$\theta_{\mathrm{el}}/\theta_{\mathrm{sv}}/\theta_{\mathrm{jmp},j}$ 与 $\theta$ |
| **N7** | 码率、显存与 RTF | 十进制 `bps/kbps`；二进制 `KiB/MiB/GiB`；$\mathrm{RTF}=T_{\mathrm{comp}}/D_{\mathrm{hop}}$ | 不混 `GiB/GB`（差 `7.37%`）；不除窗长 $D_{\mathrm{win}}$；区分 $b_w,b_{\mathrm{kv}}$ 与 $B_{\mathrm{bit}}$ |
| **N8** | 算符与卫生 | $\mathrm{j}$、$^{\top}$、$^{H}$、$\mathbb{E}[\cdot]$、$\odot$、$\operatorname{sg}[\cdot]$ | 公式无汉字与全角标点；表格行内公式用 `\lvert` 与 `\mid` |
| **N9** | 张量轴序 | `(B,C,N_sig)`、`(C,F,L_stft)`、`(B,B_mel,L_stft)`、`(B,T,Q)`、`(B,T,d_model)` | `(B,Q,T) ↔ (B,T,Q)` 必用 `swapaxes`；GQA 必用 `repeat` |

<a id="sec-38-1-2"></a>

### A.1.2 P3 历史旧别名收口与跨章缩写消歧

| 已废止旧别名 / 违规裸写 | 权威记号 | 收口理由 |
|---|---|---|
| $H_q,\ H_{\mathrm{kv}}$；$d_h$；$M_{\mathrm{KV}}$ | $n_h,\ n_{\mathrm{kv}}$；$d_k$；$\mathrm{VRAM}_{\mathrm{KV}}$ | 避让帧移 $H$ 与梅尔谱 $\mathbf{M}_{\mathrm{mel}}$，绑定二进制 `GiB` |
| $B_{\mathrm{rope}}$；$(p_t,p_h,p_w)$；层号 $\ell$ | $\theta_{\mathrm{base}}$；$(t_{\mathrm{clk}},h_{\mathrm{pos}},w_{\mathrm{pos}})$；$l$ | 避让位深 $B_{\mathrm{bit}}$，强调物理墙钟，留 $\ell$ 给 STFT 帧号 |
| $T_{\mathrm{hop}}, T_{\mathrm{win}}$；$\tau_{\mathrm{gumbel}},\tau_{\mathrm{hub}},\tau_{\mathrm{remask}}$ | $D_{\mathrm{hop}}, D_{\mathrm{win}}$；$T_g, T_{\mathrm{hub}}, T_{\mathrm{remask}}$ | 释放 $T$ 专供帧长；全书温度归 $T_*$，不以 $\tau_*$ 造温 |
| 滞后裸 $\tau$；$\pi_{\mathrm{behavior}}$；$C_L,C_M,C_R$ | $k_{\mathrm{lag}}, \Delta t_{\mathrm{tdoa}}$；$\pi_{\mathrm{beh}}$；$C_{\mathrm{left}},C_{\mathrm{chunk}},C_{\mathrm{right}}$ | 保护流时间 $\tau\in[0,1]$；精简异步策略并废除歧义 $C_M$ |
| 裸 $T$（温）/ $w$（CFG）/ $W$（FOA）/ $F_0$ | $T_{\mathrm{temp}}$ / $w_{\mathrm{cfg}}$ / $W_{\mathrm{FOA}}$ / $f_0$ | 禁裸写温/引导/声压；基频恒小写区别共振峰 $F_1,F_2$ |

跨章同名缩写 **`ARIA`** 在全模态主干语境专指自适应速率交错架构（Adaptive Rate Interleaving Architecture），在具身界面语境则固定写 **`WAI-ARIA`**（网页无障碍控件树标准）。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1" data-sim-title="Lab 1 梅尔标度与 RVQ/FSQ 量化直觉验证">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">微模拟器：Lab 1 梅尔标度与 RVQ/FSQ 量化直觉验证<span class="sim-embed-sub">对照 N1/N3/N7 切换 HTK/Slaney、RVQ 层数 Q 与偶数级 FSQ 预平移</span></div>
    <div class="sim-embed-actions"><button type="button" class="sim-activate-btn" aria-expanded="false">展开微模拟器</button><a class="btn-link" href="../assets/readme/lab/lab01_mel_rvq_codec.html">全屏打开</a></div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a id="sec-38-2"></a>

## A.2 全书 137 条权威符号分组速查总表

本节按 6 个主题完整列出 `schema/symbols_ssot.json`（v3.0.0）全部 **`137` 条权威符号**，LaTeX 写法与机器单源 100% 一致；标星（`★`）者属于 §A.3 的 30 条红队必锁防线。

<a id="sec-38-2-1"></a>

### A.2.1 声学物理、时间索引与流时间（26 条）

| 符号 | 含义与锚点 | 章 |
|---|---|---|
| $t_{\mathrm{c}}$ | 连续物理时间（`s/ms`） | 00 |
| $n$ | 波形采样点序号（$\{0,\dots,N_{\mathrm{sig}}-1\}$） | 00 |
| $[k, \ell]$ | STFT 频点与帧号索引 | 00 |
| $t$ | 离散音频帧 / Token 步（$\{1,\dots,T\}$） | 17 |
| $T$ | 音频帧或序列总长度 | 01 |
| $l,\ L_{\mathrm{lyr}}$ | 网络层号与总层数（7B 常 `28/32`） | 12 |
| $\tau$ ★ | OT-CFM 正向流时间（$[0,1]$，噪到数） | 35 |
| $\tau_{\mathrm{rev}}$ ★ | 逆向扩散时间（$\tau_{\mathrm{rev}}=1-\tau$） | 35 |
| $\tau_{\mathrm{mask}}$ ★ | 离散扩散掩码时间（0 净到 1 全掩） | 35 |
| $f_s$ | 采样率（`16/24/48 kHz`） | 02 |
| $f_{\mathrm{Nyq}}$ | 奈奎斯特上限（$f_s/2$） | 02 |
| $f_r$ | 离散 Token 帧率（`7.5/12.5/25/50 Hz`） | 17 |
| $f_0$ | 语音基频/音高（小写，`85～300 Hz`） | 02 |
| $B_{\mathrm{bit}}$ | PCM 位深（常 `16 bit`） | 02 |
| $\mathrm{SQNR}_{\mathrm{dB}}$ | 量化信噪比（16-bit 约 `98.09 dB`） | 02 |
| $x[n]$ | 时域波形（$[-1,1]$，`(B,C,N_sig)`） | 02 |
| $X[k, \ell]$ | STFT 复谱（$\mathbb{C}$，`(C,F,L_stft)`） | 02 |
| $N_{\mathrm{win}},\ N_{\mathrm{fft}}$ | 窗长与 FFT 点数（`400/512`） | 02 |
| $H$ | STFT 帧移样点数（`16 kHz` 下 `160`） | 02 |
| $w_{\mathrm{win}}[n]$ | 分析/合成窗函数（如 Hann 窗） | 02 |
| $B_{\mathrm{mel}}$ | 梅尔频带数（`80/128`） | 02 |
| $\mathbf{M}_{\mathrm{mel}}$ | 对数梅尔谱阵（$\mathbb{R}^{B_{\mathrm{mel}}\times L_{\mathrm{stft}}}$） | 02 |
| $D_{\mathrm{hop}}$ | 流式新增帧移时长（RTF 唯一分母） | 22 |
| $D_{\mathrm{win}}$ | 重叠分析窗时长（如 `320 ms`） | 22 |
| $N_{\mathrm{look}}$ | 前瞻帧数（`0` 为因果） | 04 |
| $\delta_{\mathrm{ppm}}$ ★ | 双晶振采样率相对漂移率（`ppm`） | 02 |

<a id="sec-38-2-2"></a>

### A.2.2 神经编解码、量化与语音识别对齐（17 条）

| 符号 | 含义与锚点 | 章 |
|---|---|---|
| $Q$ | RVQ 码本总层数（Mimi `8`） | 17 |
| $a_{t,q}$ | 第 $t$ 帧第 $q$ 层 Token（`(B,T,Q)`） | 17 |
| $R_{\mathrm{aud}}$ | 离散音频码率（十进制 `bps/kbps`） | 17 |
| $\mathbf{z}_t,\ \hat{\mathbf{z}}_t$ | 量化前后隐向量（$\mathbb{R}^{d_z}$） | 17 |
| $\mathbf{e}_{q,k}$ | 第 $q$ 层第 $k$ 号码本嵌入 | 17 |
| $\mathbf{r}_{t,q}$ | RVQ 第 $q$ 级残差向量 | 17 |
| $L_j,\ V_{\mathrm{FSQ}}$ | FSQ 各维级数与总词表（`[8,5,5,5]`→`1000`） | 17 |
| $\beta_{\mathrm{cmt}}$ | VQ 承诺损失权重（常 `0.25`） | 17 |
| $V_{\mathrm{txt}},\ V_{\mathrm{aud}},\ V_q$ | 文本词表（`15万`）与码本（`1024～4096`） | 17 |
| $\mathcal{D}_\phi$ | 声码器对抗判别器 | 17 |
| $\varnothing$ | CTC 空白分隔符 | 06 |
| $\alpha_t(s),\ \beta_t(s)$ | CTC 前向与排他后向概率 | 06 |
| $u$ | RNN-T 输出标签步（$\{0,\dots,U\}$） | 06 |
| $\mathrm{AL},\ \mathrm{LAAL}$ | 同传平均/长度自适应滞后（`1.5～3.0 s`） | 08 |
| $C_{\mathrm{left}},\ C_{\mathrm{chunk}},\ C_{\mathrm{right}}$ ★ | 流式左上下文、块宽与右前瞻帧数 | 04 |
| $\lambda_{\mathrm{ILM}},\ \lambda_{\mathrm{ELM}}$ | 内部 LM 扣除与外部 LM 浅融合权 | 06 |
| $\Delta_{\mathrm{lat}}$ | 流式延迟条件化目标偏移（`ms`） | 07 |

![图 A-1：声学编解码量化与六大流式语音输出接口符号锚定总览](../figures/svg/svg_v3_v3_01_codec_vq_fsq_6interfaces.svg)

*图 A-1 将表 A.2.2 的核心记号（$Q$、$a_{t,q}$、$L_j$、$\beta_{\mathrm{cmt}}$、$\mathcal{D}_\phi$）锚定到六类发声接口。*

<a id="sec-38-2-3"></a>

### A.2.3 全模态主干、注意力、3D TMRoPE、DeltaNet 与显存（15 条）

| 符号 | 含义与锚点 | 章 |
|---|---|---|
| $n_h$ ★ | 查询头数（7B/8B 常 `28/32`） | 12 |
| $n_{\mathrm{kv}}$ ★ | 键值头数（Qwen 7B 为 `4`） | 12 |
| $d_k$ | 单头通道维（常 `128`） | 12 |
| $d_{\mathrm{model}}$ | 主干隐藏维（常 `3584/4096`） | 12 |
| $g_{\mathrm{gqa}}$ | GQA 共享倍率（$n_h/n_{\mathrm{kv}}$） | 12 |
| $\mathbf{Q}$ ★ | 注意力查询阵（$\mathbb{R}^{T\times d_k}$） | 12 |
| $\mathbf{K}$ | 注意力键阵（$\mathbb{R}^{T\times d_k}$） | 12 |
| $\mathbf{V}$ | 注意力值阵（$\mathbb{R}^{T\times d_k}$） | 12 |
| $\theta_{\mathrm{base}}$ | RoPE 频率基数（$10^4/10^6$） | 12 |
| $(t_{\mathrm{clk}},\ h_{\mathrm{pos}},\ w_{\mathrm{pos}})$ | 3D TMRoPE 物理时空坐标 | 12 |
| $\mathbf{h}^{\mathrm{think}},\ \mathbf{h}^{\mathrm{talk}}$ | Thinker 与 Talker 隐状态 | 13 |
| $\mathbf{S}_t$ | DeltaNet 定长状态阵（FP32） | 12 |
| $\Delta_q\ (\Delta_a)$ | 码本延迟偏移（Moshi $\Delta_a=1$） | 19 |
| $\mathrm{cu\_seqlens}$ | 变长打包前缀和（`int32`, $B+1$） | 23 |
| $\mathrm{VRAM}_{\mathrm{KV}}$ ★ | KV 显存占用（二进制 `MiB/GiB`） | 22 |

<a id="sec-38-2-4"></a>

### A.2.4 全双工交互、Voice Agent、流式 Serving 与量化（25 条）

| 符号 | 含义与锚点 | 章 |
|---|---|---|
| $a_{t,q}^{(\mathrm{usr})},\ a_{t,q}^{(\mathrm{sys})}$ | 全双工用户/系统双流 Token（`12.5 Hz`） | 19 |
| $\mathbf{Q}_{\mathrm{ctmc}}$ | 全双工轮次马尔可夫生成元（$4\times 4$） | 18 |
| $\Delta_{\mathrm{TRP}}$ | 自然轮次转换间隔（约 `200 ms`） | 18 |
| $L_{\mathrm{V2V}}$ | 端到端往返挂钟延迟（`< 500 ms`） | 18 |
| $M_{\mathrm{hop}}$ ★ | 关键路径串联跳步数（`8` vs `4`） | 21 |
| $M_{\mathrm{vol}},\ M^*$ ★ | 月话务量与盈亏线（`34.7万～111.9万 min/mo`） | 21 |
| $g_j$ | TaskLedger 执行代际编号 | 21 |
| $\rho_{\mathrm{phantom}}$ | 打断未播幻影占比（$\approx 1-\mathrm{RTF}_{\mathrm{tts}}$） | 21 |
| $\mathrm{ERLE}$ | 回声返回损耗增强（`> 15～20 dB`） | 21 |
| $p_{\mathrm{shift}},\ c_t$ | VAP 切换概率与 256 态编号 | 18 |
| $\mathrm{RTF},\ \mathrm{RTFx}$ | 帧移归一化实时率与倒数（`< 1.0`） | 22 |
| $\mathrm{TTFA}$ | 首音频抵达延迟（`< 250 ms`） | 22 |
| $\mathrm{ITL},\ \mathrm{ICL}_i$ | 块间延迟与间隔（须 `< D_hop`） | 22 |
| $I,\ I^*$ | 算术强度与拐点（H100 `295 FLOP/B`） | 22 |
| $B_{\mathrm{HBM}}$ | GPU 峰值带宽（H100 `3.35 TB/s`） | 22 |
| $C_{\max}$ | 实时并发路数上限 | 22 |
| $S_{\mathrm{step}}$ ★ | 单步每路处理 Token 数（解码 `1`） | 22 |
| $S_{\mathrm{spec}}$ ★ | 投机解码净有效加速比（`> 1`） | 22 |
| $S_{\mathrm{LM}},\ S_{\mathrm{cod}},\ S_{\mathrm{tot}}$ ★ | GPU 流多处理器切分数（H100 `132`） | 22 |
| $\mathbf{Q}_{\mathrm{int}}$ ★ | 定点量化整数张量（`4/8-bit`） | 22 |
| $\mathbf{Q}_{\mathrm{rot}}$ ★ | 量化消峰正交旋转阵 | 22 |
| $b_w,\ b_{\mathrm{kv}}$ | 权重与 KV 量化位宽（`4/8/16 bit`） | 22 |
| $\mathbf{H}_l,\ \operatorname{Tr}(\mathbf{H}_l)$ | 第 $l$ 层损失海森阵及其迹 | 22 |
| $c_a^2,\ c_s^2$ | 到达/服务平方变异系数 | 22 |
| $L_{\mathrm{alg}}$ | 算法理论延迟下限（助听 `<= 5 ms`） | 22 |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?embed=1" data-sim-title="Lab 2 多流延迟模式与 3D TMRoPE 时钟网格">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">微模拟器：Lab 2 多流延迟模式与 3D TMRoPE 时钟网格<span class="sim-embed-sub">对照式 (A-8) 与 (A-9) 可视化多流延迟与 40 ms 墙钟漂移</span></div>
    <div class="sim-embed-actions"><button type="button" class="sim-activate-btn" aria-expanded="false">展开微模拟器</button><a class="btn-link" href="../assets/readme/lab/lab02_delay_pattern_tmrope.html">全屏打开</a></div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a id="sec-38-2-5"></a>

### A.2.5 数据治理、SFT、音频 RL 与安全鉴伪（30 条）

| 符号 | 含义与锚点 | 章 |
|---|---|---|
| $\rho_{\mathrm{txt}}$ | 纯文本回放占比（`15%～50%`） | 23 |
| $\kappa_{\mathrm{dil}}$ | 语义稀释倍率（Mimi `36.67×`） | 23 |
| $\pi_\theta,\ \pi_{\mathrm{ref}},\ \pi_{\mathrm{old}},\ \pi_{\mathrm{beh}}$ | 当前、参考、旧快照与异步行为策略 | 25 |
| $\beta_{\mathrm{DPO}}$ | DPO 逆温系数（`0.1～0.25`） | 24 |
| $\beta_{\mathrm{KL}}$ | 在线 RL 的 KL 惩罚系数（`0.01～0.1`） | 25 |
| $\hat{A}_j$ | GRPO 组相对优势（组均值 `0`） | 25 |
| $\sigma_R$ ★ | GRPO 组奖励标准差（`ddof=0`） | 25 |
| $\operatorname{sigmoid}(\cdot)$ ★ | 逻辑斯谛 Sigmoid 函数 | 24 |
| $s_j(\theta)$ | GSPO 序列级几何均值比率 | 25 |
| $\rho_{\mathrm{ref}},\ \widehat{D}_{\mathrm{KL}}^{(k_3)}$ | 参考似然比与非负 $k_3$ KL 估计 | 25 |
| $\tau_{\mathrm{sapo}}^+,\ \tau_{\mathrm{sapo}}^-$ | SAPO 正负优势软门控双温 | 25 |
| $\sigma_{\mathrm{inj}}$ ★ | $\sigma$-VAE 潜空间注入噪声标准差 | 35 |
| $\mathbf{Q}_{\mathrm{abs}}$ | 吸收态离散扩散生成元 | 35 |
| $I(A; T),\ \mathcal{L}_{\mathrm{InfoNCE}}$ | 音文互信息与对比损失 | 23 |
| $\tau_{\mathrm{dns}},\ \tau_{\mathrm{lsh}}$ | DNSMOS (`3.0`) 与 LSH (`0.80`) 门限 | 23 |
| $\pi_{\mathrm{beh}},\ w_{\mathrm{stale}}$ ★ | 异步行为策略与漂移比（$\pi_{\mathrm{old}}/\pi_{\mathrm{beh}}$）；第 25 章异步管线中对应记作等价符号 $\pi_{\mathrm{rollout}} \equiv \pi_{\mathrm{beh}}$ 与 $\eta_{\mathrm{drift}} \equiv w_{\mathrm{stale}}$ | 25 |
| $\theta_g,\ \lambda_g$ ★ | MGRD 遮音门限（`0.65`）与惩罚权 | 26 |
| $r_{\mathrm{lora}},\ \alpha_{\mathrm{lora}}$ ★ | LoRA 秩与缩放系数 | 24 |
| $\epsilon_{\mathrm{low}},\ \epsilon_{\mathrm{high}},\ \varepsilon_{\mathrm{GSPO}}$ ★ | DAPO (`0.20/0.28`) 与 GSPO (`4e-4`) 裁剪 | 25 |
| $R_{\mathrm{rubric}},\ w_k,\ \lambda_{\mathrm{rub}}$ | AudioRubrics 奖励、有符号细则权与融合权 | 26 |
| $\Delta_{\mathrm{sync}},\ \tau_{\mathrm{lag}}$ | 音画偏移与滞后（`[-125,+45] ms`） | 37 |
| $\mathrm{EER},\ \mathrm{tIoU}$ | 防伪等错率与篡改时间交并比 | 28 |
| $\kappa_{\mathrm{raw}},\ \kappa_{\mathrm{ex}}$ | 原始峰度与超额峰度（高斯 `3/0`） | 37 |
| $\mathrm{VSA},\ \mathrm{FCR}$ | 元音空间面积与共振峰集中比（`0.84`） | Ext |
| $\mathrm{BPFO},\ \mathrm{pAUC}_{0.1}$ | 轴承外圈特征频与局部 ROC 面积 | Ext |
| $\mathbf{Q}_{\mathrm{safe}},\ \mathbf{P}_\perp$ ★ | 良性子空间正交基与正交投影阵 | 16 |
| $\theta_{\mathrm{jmp},j}$ ★ | AudioSAE JumpReLU 第 $j$ 特征门限 | 16 |
| $\beta_{\mathrm{dcf}}$ ★ | minDCF 有效代价比（ASVspoof 5 `1.90`） | 28 |
| $\pi_{\mathrm{tar}},\ \pi_{\mathrm{spf}}$ | 声纹目标先验与防伪冒名先验 | 09 / 28 |
| $\boldsymbol{\delta}_{\mathrm{adv}},\ \epsilon_{\mathrm{adv}}$ | 对抗波形扰动向量与 $\ell_\infty$ 预算 | 27 |

> 注：表中归口标为 `Ext` 的临床与工业声学符号对应独立网站延伸专题（`docs/extensions/clinical-neuro-scientific-acoustics.md`）。

![图 A-2：音频强化学习六大优化器、异步离策漂移与关键符号锚定](../figures/svg/svg_v3_v4_03_rlvr_6optimizers_offpolicy.svg)

*图 A-2 将表 A.2.5 中的在线 RL 核心记号（$\pi_{\mathrm{beh}}$、$w_{\mathrm{stale}}$、裁剪护栏与双温）对齐到六大优化器流向。*

<a id="sec-38-2-6"></a>

### A.2.6 声学生成引导、评测基准与空间阵列（24 条）

| 符号 | 含义与锚点 | 章 |
|---|---|---|
| $\mathbf{u}_\tau,\ \mathbf{v}_\theta(\mathbf{x}_\tau, \tau)$ | OT-CFM 目标与预测速度场 | 35 |
| $w_{\mathrm{cfg}}$ | CFG 引导权重（`2.0～4.5`） | 35 |
| $T_{\mathrm{temp}},\ T_g,\ T_{\mathrm{mix}},\ T_{\mathrm{nce}}$ ★ | 采样、Gumbel、混合与对比温度 | 35 |
| $S_{\mathrm{curv}},\ \rho_{\mathrm{len}}$ | 流路径曲率泛函与曲折度（`0/1`） | 35 |
| $\sigma_{\min}$ | OT-CFM 终点最小噪声尺度（$10^{-4}$） | 35 |
| $\mathrm{WER},\ \mathrm{CER},\ \mathrm{MER}$ | 词错、字错与混说混合错率（`%` $\downarrow$） | 31 |
| $\mathrm{cpWER},\ \mathrm{tcpWER}$ | 多说话人拼接/时间约束词错率 | 31 |
| $\mathrm{SIM\text{-}o},\ \mathrm{SIM\text{-}r}$ | 原声 vs 重建参考音色相似度（锁 `SIM-o`） | 34 |
| $\mathrm{TOR},\ \mathrm{BAR}$ | 抢话率（$\downarrow$）与回馈续说率（$\uparrow$） | 31 |
| $\mathrm{FAD},\ \mathrm{FAD}_\infty$ | 弗雷歇音频距离与无偏外推（$\downarrow$） | 34 |
| $\mathrm{SI\text{-}SDR}$ | 尺度不变信号失真比（`dB` $\uparrow$） | 31 |
| $N_S,\ N_D,\ N_I$ | WER 替换、删除、插入编辑数 | 31 |
| $\theta_{\mathrm{sv}}$ ★ | 声纹验证决策阈值（余弦/LLR） | 09 |
| $\alpha_{\mathrm{proj}}$ ★ | SI-SDR 尺度不变正交投影系数 | 31 |
| $\mathrm{DER},\ \mathrm{MS},\ \mathrm{FA},\ \mathrm{SC}$ | 日志错率与漏检/虚警/混淆三分解 | 09 |
| $\pi_{\mathrm{perm}}^*$ | 多说话人最优置换（$\in\mathcal{S}_S$） | 09 |
| $\Delta_{\mathrm{blind}},\ \Delta_{\mathrm{audio}}$ | 反事实遮音似然差与净声学增益 | 31 |
| $\Gamma_a,\ \Gamma_r,\ \mathrm{LUFS}$ | BS.1770 绝对/相对门控与响度 | 31 |
| $W_{\mathrm{FOA}},\ Y,\ Z,\ X$ | 一阶全景声 AmbiX 四通道 | 37 |
| $(\phi,\ \theta_{\mathrm{el}})$ | 声源方位角与俯仰角 | 37 |
| $\mathbf{I}_a\ (\vec{I}_a),\ \psi$ | 有功声强矢量与声场扩散度 | 37 |
| $T_{60}$ | 房间混响时间（`0.3～0.8 s`） | 37 |
| $M_{\mathrm{mic}},\ M_{\mathrm{spk}}$ | 阵元数（`4/8`）与说话人数 | 37 |
| $\Delta t_{\mathrm{tdoa}},\ k_{\mathrm{lag}}$ ★ | 到达时间差与离散样点滞后 | 37 |

<a id="sec-38-2-7"></a>

### A.2.7 Tier C 局部作用域消歧清单（12 组，不滥造三重下标）

| 章节 | 局部规范符号 | 局部含义与避让说明 |
|---|---|---|
| Ch 02 / 03 | $c_k$；$\xi,\ \alpha_{\mathrm{os}},\ \theta_{\mathrm{on}},\ \theta_{\mathrm{off}}$ | DCT 系数（替旧 $\alpha_c$）；先验 SNR、过减因子与 VAD 滞回双门限 |
| Ch 05 / 06 | $\lambda_{\mathrm{div}},\ \mathcal{Q}_t,\ \alpha_{\mathrm{mask}},\ \mathbf{C}$；$\gamma_t(c),\ \beta_{\mathrm{len}},\ P_{\mathrm{gen}}$ | SSL 对比与码本；CTC 后验、ILME 长度权与 TCPGen 门 |
| Ch 09 | $\theta_{y_i},\ m,\ u_t(s),\ \boldsymbol{\gamma}_{\mathrm{film}},\ \boldsymbol{\beta}_{\mathrm{film}},\ \theta_v,\ \theta_a,\ \alpha_g$ | AAM 夹角/间隔、Sortformer 排他分、PSE FiLM、AV-TSE 门限与零门 |
| Ch 12 / 16 | $\alpha_t,\ \beta_t,\ \lambda_j^{\mathrm{sec}},\ \lambda_m$；$\gamma_{\mathrm{sae}},\ r_{\mathrm{safe}}$ | DeltaNet 门、TMRoPE 波长、MoE 权；AudioSAE 干预系数与安全秩 |
| Ch 21 / 25–26 | $\theta_{\mathrm{cov}}$；$C_{\mathrm{is}},\ \lambda_{\mathrm{len}}$ | `played_ms` 词覆盖阈值；异步截断上限与 AudioRubrics 长度惩罚 |
| Ch 28 / 31 / 35–36 | $C_{\mathrm{llr}},\ \alpha_{\mathrm{mc}}$；$\beta_{\mathrm{clip}}$；$s,\ w_{\mathrm{spk}},\ w_{\mathrm{txt}},\ \lambda_{\mathrm{aux}}$ | ASVspoof 校准与 McAdams；STOI 限幅；Sway、Dual-CFG 与 SAM 权 |

---

<a id="sec-38-3"></a>

## A.3 30 条红队防撞符号总表

`schema/symbols_ssot.json`（v3.0.0）锁定 **`30` 条 `red_team_required_ids` 高危防线**（18 条基线 + 12 条新增 P0 防线）：

| # | 法定符号（SSOT ID） | 易混对象 | 一眼区分法则 | 典型误用后果 |
|---:|---|---|---|---|
| **1** | $\tau$ (`tau_flow`) | $t$、温度、滞后 | 无下标 $\tau\in[0,1]$ 仅指正向 OT-CFM | 方向反或混滞后致 ODE 发散 |
| **2** | $\tau_{\mathrm{rev}}$ (`tau_rev`) | $\tau$、裸 $s$ | 带 `rev` 表 $1-\tau$ 且速度反号 | 拼接 DDPM/CFM 速度翻转出噪 |
| **3** | $\tau_{\mathrm{mask}}$ (`tau_mask`) | $\tau$、$\tau_{\mathrm{rev}}$ | 带 `mask` 表离散掩码比，0 洁净到 1 全掩 | 起终点看反致掩码步进错位 |
| **4** | $\sigma_R$ (`sigma_r_std`) | $\operatorname{sigmoid}$、$\sigma_{\mathrm{inj}}$ | 下标 $R$ 专指 GRPO 组奖励标准差 | 同章把标准差误读为激活函数 |
| **5** | $\operatorname{sigmoid}(\cdot)$ (`sigmoid_fn`) | $\sigma_R$、$\sigma_{\mathrm{inj}}$ | 正体函数名（或 $\sigma_{\mathrm{sig}}$）不裸写 $\sigma$ | 同式与方差粘连引发梯度推错 |
| **6** | $\sigma_{\mathrm{inj}}$ (`sigma_inj`) | 激活、$\sigma_{\min}$ | 带 `inj` 专指 $\sigma$-VAE 潜空间注入噪声 | 混同终态平滑致自回归崩塌 |
| **7** | $M_{\mathrm{hop}}$ (`m_hops`) | $M_{\mathrm{vol}}$、$\mathbf{M}_{\mathrm{mel}}$ | 带 `hop` 专指串联关键路径跳步数 | 与月话务混写令尾延迟失效 |
| **8** | $M_{\mathrm{vol}},\ M^*$ (`m_vol`) | $M_{\mathrm{hop}}$、$M_{\mathrm{mic}}$ | 带 `vol` 表月通话分钟，$M^*$ 盈亏点 | 跳步数代入成本账算错盈亏线 |
| **9** | $S_{\mathrm{step}}$ (`s_step`) | $S_{\mathrm{spec}}$、$S_{\mathrm{LM}}$ | 带 `step` 表单步每路处理 token 数 | 与加速比混用算错算术强度 |
| **10** | $S_{\mathrm{spec}}$ (`s_spec`) | $S_{\mathrm{step}}$、$s_j(\theta)$ | 大写带 `spec` 专指投机解码净加速比 | 漏扣草稿开销虚报吞吐收益 |
| **11** | $S_{\mathrm{LM}},\ S_{\mathrm{cod}},\ S_{\mathrm{tot}}$ (`s_sm_part`) | $S_{\mathrm{step}}$、$S_{\mathrm{spec}}$ | 模块下标专指 GPU 流多处理器切分数 | 算错主干与声码器 SM 触发欠载 |
| **12** | $\mathbf{Q}$ (`q_attn`) | $Q$、$\mathbf{Q}_{\mathrm{int}}$ | 裸粗体 $\mathbf{Q}$ 唯一保留给注意力查询阵 | 与量化或旋转阵撞车致维错 |
| **13** | $\mathbf{Q}_{\mathrm{int}}$ (`q_int_tensor`) | $\mathbf{Q}$、$\mathbf{Q}_{\mathrm{rot}}$ | 带 `int` 专指定点 4/8-bit 整数张量 | 浮点查询与量化整数混算溢出 |
| **14** | $\mathbf{Q}_{\mathrm{rot}}$ (`q_rot_matrix`) | $\mathbf{Q}$、$\mathbf{Q}_{\mathrm{safe}}$ | 带 `rot` 专指消峰正交旋转矩阵 | 当低秩投影破坏正交恒等重构 |
| **15** | $n_h$ (`n_h`) | STFT $H$、旧 $H_q$ | 小写 $n$ 加 $h$ 专指注意力查询头数 | 旧名 $H_q$ 与帧移 $H$ 撞车 |
| **16** | $n_{\mathrm{kv}}$ (`n_kv`) | $n_h$、旧 $H_{\mathrm{kv}}$ | 带 `kv` 专指 GQA 落显存键值头数 | 错用 $n_h$ 高估 KV 显存数倍 |
| **17** | $\mathrm{VRAM}_{\mathrm{KV}}$ (`vram_kv`) | `GB`、旧 $M_{\mathrm{KV}}$ | 强绑定二进制 `MiB/GiB` 口径 | 混用 `GB/GiB` 差 `7.37%` 爆显存 |
| **18** | $T_{\mathrm{temp}},T_g,T_{\mathrm{mix}},T_{\mathrm{nce}}$ (`t_temp`) | $T$、$T_{60}$、$\tau$ | 一切温度带下标归入 $T_*$ 家族 | 裸 $T$ 撞帧长，用 $\tau$ 污染流时间 |
| **19** | $\pi_{\mathrm{beh}},\ w_{\mathrm{stale}}$ (`pi_beh_stale`) | $\pi_{\mathrm{old}},\ \pi_\theta$ | `beh` 表异步推理引擎行为策略；第 25 章异步管线中对应记作等价符号 $\pi_{\mathrm{rollout}} \equiv \pi_{\mathrm{beh}}$ 与 $\eta_{\mathrm{drift}} \equiv w_{\mathrm{stale}}$ | 忽略陈旧漂移比致异步 RL 崩 |
| **20** | $\mathbf{Q}_{\mathrm{safe}},\ \mathbf{P}_\perp$ (`q_safe_proj`) | $\mathbf{Q}$、$\mathbf{Q}_{\mathrm{rot}}$ | 矩阵 $\mathbf{Q}$ 第六轨：良性子空间正交基 | 裸 $\mathbf{Q}$ 撞查询，投影错伤正常音 |
| **21** | $\theta_{\mathrm{sv}}$ (`theta_sv`) | $\theta$、$\theta_{y_i}$ | 带 `sv` 专指声纹验证决策阈值 | 同节混淆夹角与阈值致误识失控 |
| **22** | $\theta_{\mathrm{jmp},j}$ (`theta_jmp`) | $\theta$、$\theta_{\mathrm{sv}}$ | 带 `jmp,j` 专指 JumpReLU 稀疏门限 | 阈值与权重混用破坏稀疏性 |
| **23** | $\theta_g,\ \lambda_g$ (`theta_g_mgrd`) | $\theta$、$\lambda_k^+$ | 下标 `g` 专指 MGRD 声学忠实门控 | 误调门限放任模型靠文字猜题 |
| **24** | $r_{\mathrm{lora}},\ \alpha_{\mathrm{lora}}$ (`r_alpha_lora`) | $r_\theta$、投机 $\alpha$ | 带 `lora` 专指低秩秩与缩放因子 | 同章撞隐式奖励 $r_\theta$ 算错步长 |
| **25** | $\epsilon_{\mathrm{low}},\ \epsilon_{\mathrm{high}},\ \varepsilon_{\mathrm{GSPO}}$ (`eps_dapo_gspo`) | $\epsilon_{\mathrm{adv}}$、$\varepsilon_{\mathrm{floor}}$ | DAPO (`0.20/0.28`) 隔离 GSPO (`4e-4`) | 把 `0.2` 误填 GSPO 致信任域崩塌 |
| **26** | $C_{\mathrm{left}},\ C_{\mathrm{chunk}},\ C_{\mathrm{right}}$ (`c_cache_aware`) | $C_{\max}$、声道 $C$ | 全拼下标明确左缓存、块宽与右前瞻 | 误填右前瞻破坏因果或虚报延迟 |
| **27** | $\beta_{\mathrm{dcf}}$ (`beta_dcf`) | $\beta_{\mathrm{KL}},\ \beta_{\mathrm{DPO}}$ | 带 `dcf` 专指防伪评测有效代价比 | 裸 $\beta$ 撞 RL 惩罚误算风控代价 |
| **28** | $\Delta t_{\mathrm{tdoa}},\ k_{\mathrm{lag}}$ (`delta_tdoa_klag`) | 流时间 $\tau$、$\Delta_{\mathrm{sync}}$ | 物理时差 $\Delta t_{\mathrm{tdoa}}$，样点滞后 $k_{\mathrm{lag}}$ | 阵列/基频裸写 $\tau$ 污染流时间轴 |
| **29** | $\delta_{\mathrm{ppm}}$ (`delta_ppm_sro`) | GRPO $\delta$、$\boldsymbol{\delta}_{\mathrm{adv}}$ | 标量带 `ppm` 表双晶振时钟漂移率 | 忽略漂移致长通话 AEC 失锁 |
| **30** | $\alpha_{\mathrm{proj}}$ (`alpha_proj_sisdr`) | 投机 $\alpha$、$\alpha_{\mathrm{lora}}$ | 带 `proj` 表 SI-SDR 最优正交缩放 | 漏投影令单纯调大音量虚高分数 |

跨卷易混补遗：① 声压 $W_{\mathrm{FOA}}$ vs 权重 $\mathbf{W}$ vs 词数 $N_{\mathrm{ref}}$ vs 文本 $w_i$ vs 引导 $w_{\mathrm{cfg}}$；② 判别器 $\mathcal{D}_\phi$ vs 删除数 $N_D$ vs $D_{\mathrm{KL}}$ vs 帧移 $D_{\mathrm{hop}}$；③ 基频 $f_0$ vs 共振峰 $F_1,F_2$；④ 交错架构 `ARIA` vs 无障碍树 `WAI-ARIA`。

![图 140 跨仓库音频张量轴序、流时间方向与 CFG 参数化桥接拓扑](../figures/fig140_concept_tensor_axis_bridge.png)

**三步读图 140**：先看顶部四处交界（梅尔转置与 `center=False`、`(B,Q,T) ↔ (B,T,Q)` 必 `swapaxes`、正逆流时间反号、FuMa 到 AmbiX 重排）；再对照中段红框事故；最后把 `F=N_fft/2+1`、`cu_seqlens` 与 $T=Q$ 边界单测写入持续集成。

---

<a id="sec-38-4"></a>

## A.4 N9 跨仓张量轴序总对照与 11 大旗舰模型轴序速查

<a id="sec-38-4-1"></a>

### A.4.1 九类基础音频张量跨框架轴序对照

| 对象 | 本书轴序 | 上游常见布局 | 安全转换 | 典型静默失效 |
|---|---|---|---|---|
| 波形 $x[n]$ | `(B,C,N_sig)` | `torchaudio`/`Mimi` `(B,C,N)`；`soundfile` `(N,C)` | `wav.T` 后扩维 | `(N,2)` 错当 `(C,N)` 剩 2 点 |
| STFT $X[k,\ell]$ | `(C,F,L_stft)` | `torch.stft`/`librosa` `(...,F,L)` | 断言 `F=N_fft//2+1` | `center=True` 漏未来半窗 |
| 梅尔 $\mathbf{M}_{\mathrm{mel}}$ | `(B,B_mel,L_stft)` | Whisper `(B,80/128,L)`；ESPnet `(B,L,80)` | `swapaxes(mel,1,2)` | 混 HTK/Slaney 致低频偏移 |
| Token $a_{t,q}$ | `(B,T,Q)` | EnCodec/Mimi `(B,Q,T)`；Moshi `(B,T,Q)` | 必用 `swapaxes(1,2)` | $T=Q$ 时 `reshape` 绞码本 |
| 隐态 $\mathbf{h}_t$ | `(B,T,d_model)` | HF `(B,T,D)`；FlashAttn `varlen` + `cu_seqlens` | 按 `cu_seqlens` 拆包 | 漏传 `cu_seqlens` 跨样本串音 |
| GQA KV | `(L,2,B,n_kv,T,d_k)` | vLLM paged；HF `(B,n_kv,T,d_k)` | `np.repeat` 展开 | 误 `np.tile` 令一半头错配 |
| FOA 全景声 | `(4,N_sig)` | AmbiX $[W_{\mathrm{FOA}},Y,Z,X]$；FuMa $[W_{\mathrm{FOA}}/\sqrt{2},X,Y,Z]$ | 重排 `[0,2,3,1]`，仅 $W$ 通道 $\times\sqrt{2}$ | 方位偏转 `90°` 俯仰反转 |
| TMRoPE/视频 | `(3,B,T)`；`(B,T,C,H,W)` | Qwen `(3,B,T)`；视频 `(B,C,T,H,W)` | `moveaxis(vid,1,2)` | 颜色维与时间维错位 |
| 双工双流 | `(B,2,T,Q)` | Moshi 拼 `(B,T,Q_usr+Q_sys)` | `swapaxes` 后切片 | 用户流当系统流触发回声 |

<a id="sec-38-4-2"></a>

### A.4.2 11 大核心旗舰模型张量轴序速查对照表

| 旗舰模型 | 前端输入轴序 | 主干 / 缓存轴序 | 输出张量轴序 | 安全转换 | 典型静默失效 |
|---|---|---|---|---|---|
| **Qwen3 / 3.5-Omni** | `128-Mel` `(B,1,128,L)` 经 `AuT` 至 `12.5/6.25 Hz` | Thinker `(B,T,d)` + `cu_seqlens`；TMRoPE `(3,B,T)` | Talker `(B,T_a,Q)` 送 `Code2Wav` | Conv2D 先 `permute(0,3,1,2)`；跨样本归零 | 漏 `permute` 绞频时；多轮归零撞位置 |
| **Moshi / Mimi** | `24 kHz` 经 Mimi 编为 `(B,Q,T)`（`12.5 Hz`, `Q=8/32`） | Temporal `(B,T,4096)`（17 路相加）；Depth 纵扫 `q` | 下行 `(B,T,Q_sys)` 换回 `(B,Q_sys,T)` | 必用 `swapaxes(1,2)` 禁 `reshape`；$\Delta_a=1$ | $T=Q=8$ 时 `reshape` 静默绞碎码本 |
| **MiniCPM-o 4.5** | `80-Mel` 经 Whisper 池化至 `10 Hz` `(B,T_10,D)` | `1 Hz` TDM `<unit>` 交错单流 `(B,T_seq,d)` | 驱动 `25 Hz` 语音 Token `(B,T_tts,Q)` | `1 s` 切片内池化并按模板拼 `<unit>` | 跨 `1 s` 池化破因果致听答错拍 |
| **Step-Audio 2** | `128-Mel` 进冻结 `25 Hz` 连续编码器 `(B,T_25,1280)` | `2×` 卷积至 `12.5 Hz` `(B,T_12.5,3584)` 进扩词表底座 | 离散流 `(B,T_out)` 经 Flow-Matching 出波 | 保留连续输入；校验 `vocab=158,720` | 离散接连续适配器或词表偏移越界 |
| **Kimi-Audio** | 双路：Whisper 连续 + `12.5 Hz`（`16,384`）离散流 | 对齐相加为 `(B,T_12.5,3584)`（`vocab=168,448`） | 双头出文本与语义流 `(B,T_out)` | 断言双路帧长相等；显式开远程代码 | 差 1 帧强截断致音义错位 |
| **MiMo-Audio** | `24 kHz` 编为 `25 Hz×8-RVQ` `(B,T_25,8)` | 6L Patch Enc `32:1` 折为 `6.25 Hz` `(B,T_6.25,4096)` | 16L Patch Dec 展开回 `(B,T_25,8)` | 4 帧整除右填；守 `(T_patch,4,8)` | 颠倒 8 码与 4 帧；超 `8,192` 溢出 |
| **Audio Flamingo 3** | `128-Mel` 进 `AF-Whisper` (`50 Hz`, `d=1280`) | `stride=2` 至 `25 Hz` + MLP `(B,T_25,3584)` 前缀拼 | 纯理解 `(B,L_txt,V_txt)`，按需挂 `think/` LoRA | 多窗拼接传 `audio_attention_mask` | 漏掩码把静音填进前缀注意力 |
| **Meta SAM Audio** | `48 kHz` DAC-VAE `25 Hz` `(B,128,T_25)` | 换轴拼 `464d` `[z_tgt,z_res,z_mix,c_vis,c_span]` 得 `(B,T_25,464)` | 双轨速度场 `(B,T_25,256)` 拆双 `(B,T_25,128)` | 视觉 `30→25 Hz`；必用 `split([128,128])` | 误 `reshape(B,T,2,128)` 绞碎双轨 |
| **F5-TTS / CosyVoice 3** | 梅尔+字符 `(B,T_mel,D)` / `25 Hz` 语义流 | OT-CFM DiT 时间优先 `(B,T_mel,B_mel)` | `Conv1d` 声码器须通道优先 `(B,B_mel,T_mel)` | 进声码器前 `swapaxes(1,2)` + 互补 OLA | $T_{\mathrm{mel}}=B_{\mathrm{mel}}$ 漏换轴出啸叫 |
| **VibeVoice** | `24 kHz` 经 `7.5 Hz` 双连续 Tokenizer `(B,T_7.5,d_lat)` | 全连续主干 `(B,T_7.5,d_model)`（无码本维 `Q`） | Next-Token Diffusion 逐帧出 `(B,1,d_lat)` | 对齐双流归一化；锁正向 $\tau\in[0,1]$ | 当离散查表或统计失配致音色发虚 |
| **ReDimNet2** | 对数梅尔 `(B,1,F_mel,L_stft)` | 2D `(B,C_2d,F',L')` 与 1D `(B,C_2d·F',L')` 交替重塑 | L2 归一化声纹向量 `(B,192)` | 保持 `L'` 在末维；跨尺度对齐 `L'` | 互换 `L'` 与 `F'` 毁共振峰拓扑 |

> **四项 ASR/日志特例排雷**：`Zipformer` 主干时间维在前 `(T,B,D)`，对接须 `swapaxes(0,1)`；`Granite-Speech-5.0-TurboCTC` 输入 `80-Mel (B,L,80)` 送 `CTCLoss` 须转 `(T_sub,B,V)`；`DiariZen` 输出 `Powerset` 7 类 `(B,T_50,7)`，仅用单人纯净帧 `c* ∈ {1,2,3}` 抽声纹；`Streaming Sortformer` 的 AOSC 必守 `[spkcache, fifo, chunk]` 沿 `dim=1` 拼接。

**五句转置排雷口诀**：编解码换轴用 `swapaxes` 不碰 `reshape`；GQA 用 `repeat` 不碰 `tile`；双轨输出用 `split` 不交错切维；变长打包必传 `cu_seqlens` 并复位 `TMRoPE`；单测必加 $T=Q$、$B=T$ 与 $T_{\mathrm{mel}}=B_{\mathrm{mel}}$ 方阵陷阱。

```python
import numpy as np

codes_bqt = np.array([[["s0", "s1"], ["a0", "a1"]]])          # Mimi (B=1, Q=2, T=2)
good_btq = np.swapaxes(codes_bqt, 1, 2)                       # 正确: frame0=['s0','a0']
z_btd = np.swapaxes(np.arange(12).reshape(2, 2, 3), 0, 1)     # Zipformer (T,B,D)->(B,T,D)
v_dual = np.concatenate([np.ones((1, 25, 128)), -np.ones((1, 25, 128))], axis=-1)
v_tgt, v_res = np.split(v_dual, [128], axis=-1)               # SAM Audio 256d 双轨拆分
assert good_btq[0, 0, 1] == "a0" and z_btd.shape == (2, 2, 3) and np.all(v_tgt == 1.0)
```

<a id="sec-38-4-3"></a>

### A.4.3 Case-10 第一部分：2.00 s 真实音频 9 级端到端张量形状贯通表

截取随仓真实母源 [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)（`16 kHz` `16-bit PCM`）前 **`2.00 s`（`32,000` 点，$B=1$）**，串联全书 9 级形状尺标：

| 级次 | 管线环节 | 张量形状 | 采样/帧率 | 单步粒度 | 契约与主责章 |
|---:|---|---|---|---|---|
| **1** | 16 kHz 原始 PCM | `(1, 32000)` | `16,000 Hz` | `0.0625 ms` | 扩声道 `(1,1,32000)`，Ch 02 |
| **2** | 因果 STFT 与梅尔 | `(1, 80, 200)` | `100 Hz` | `10 ms` | 窗 `400` 移 `160`，左补 $N_{\mathrm{win}}-H=240$ 点因果环形缓冲 + `center=False` 精确得 `200` 帧（无前补零则为 `198` 帧），Ch 02 |
| **3** | Whisper / SSL 编码 | `(1, 100, 1280)` | `50 Hz` | `20 ms` | $2\times$ 下采样转时间优先，Ch 04/05 |
| **4** | AuT / 适配器压缩 | `(1, 25, 1280)` | `12.5 Hz` | `80 ms` | $4\times$ 时序压缩对齐时钟，Ch 04/12 |
| **5** | Mimi Split-RVQ | `(1, 8, 25)` | `12.5 Hz` | `80 ms` | 重采样 `24 kHz`，上游 `(B,Q,T)`，Ch 17 |
| **6** | **红灯 `N9` 转置** | `(1, 8, 25) → (1, 25, 8)` | `12.5 Hz` | `80 ms` | 必 `swapaxes(1,2)` 防 $T=Q=8$ 绞碎，§A.4.2 |
| **7** | Moshi 多流 LM | `(1, 25, 8)` | `12.5 Hz` | `80 ms` | 声学 $\Delta_a=1$ 步延迟对齐，Ch 19 |
| **8** | 17 路隐态融合 | `(1, 25, 4096)` | `12.5 Hz` | `80 ms` | 1 文 + 8 系统 + 8 用户聚合，Ch 19 |
| **9** | Mimi 解码 24 kHz | `(1, 48000)` | `24,000 Hz` | `0.0417 ms` | `25×1920` 还原 `2.00 s`，环形缓存+OLA，Ch 17 |

线上多红灯并发排障承接详见《卷七》[附录 B](39_appendix-triage-and-review.md)。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1" data-sim-title="Lab 6 二进制 GiB 显存并发与异构量化验证">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">微模拟器：Lab 6 二进制 GiB 显存并发与三子系统异构量化验证<span class="sim-embed-sub">对照式 (A-17) 与 (A-18)，核验 H100 并发上限与量化失真</span></div>
    <div class="sim-embed-actions"><button type="button" class="sim-activate-btn" aria-expanded="false">展开微模拟器</button><a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html">全屏打开</a></div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a id="sec-38-5"></a>

## A.5 全书 90 个互斥公式命名空间与高频数学恒等式速查

<a id="sec-38-5-1"></a>

### A.5.1 全书九卷 90 个严格互斥公式命名空间总表

| 分卷 | 涵盖文件 | 文件数 | 法定编号前缀 | HTML 锚点 | 隔离边界 |
|---|---|---:|---|---|---|
| **Vol.0 预科** | `00_overview`、`00a`、`00b`、`00c` | `4` | `0-k`、`0a-k`～`0c-k` | `eq-0-k`、`eq-0a-k`～`eq-0c-k` | 子后缀限 `a/b/c`，同卷 4 文件 `1..N` 自治 |
| **Vol.1–Vol.6** | `01_*.md` ～ `37_*.md` | `37` | `1-k` ～ `37-k`（禁前导零） | `eq-1-k` ～ `eq-37-k` | 正整数 `1..37`，禁用 `38/39/40` |
| **Vol.7 附录** | 附录 A (`38`)、B (`39`)、C (`40`) | `3` | `A-k`、`B-k`、`C-k` | `eq-A-k`、`eq-B-k`、`eq-C-k` | 单大写 `{A,B,C}` 与数字和 `S/H` 互斥 |
| **Vol.7 题解** | `ex01_*.md` ～ `ex38_*.md` | `38` | `S1-k` ～ `S38-k`（禁前导零） | `eq-S1-k` ～ `eq-S38-k` | `S` 仅用于题解衍生式，引正文写 `式 (c-k)` |
| **Vol.8 手册** | `HB-00` ～ `HB-07` | `8` | `H0-k` ～ `H7-k`（禁前导零） | `eq-H0-k` ～ `eq-H7-k` | `H` 封堵手册公式与第 1～7 章撞号 |
| **合计** | **全集含公式源文件** | **`90`** | **90 个互斥前缀集合** | **`eq-<prefix>-<k>`** | 任意两集合交集为空，中英 `1:1` 同序 |

四条跨卷防撞规则：单文件仅用其唯一法定前缀；序号 $k\ge 1$ 不得从 `0` 起步并拦截前导零与越界号；小写子号须紧跟前置基础号；中英镜像逐式 `1:1` 对齐。

```python
V3_EQ_PREFIX_PAT = r"(?:0[a-c]?|[1-9]|[12]\d|3[0-7]|[ABC]|S(?:[1-9]|[12]\d|3[0-8])|H[0-7])"
EQ_TAG_RE = rf"\\tag\{{({V3_EQ_PREFIX_PAT}-[1-9]\d*[a-z]?)\}}"
EQ_ANCHOR_ID_RE = rf"^eq-({V3_EQ_PREFIX_PAT})-([1-9]\d*)([a-z]?)$"
```

<a id="sec-38-5-2"></a>

### A.5.2 高频核心数学恒等式速查卡（式 A-1 ～ 式 A-20）

#### 卡一：前端信号、STFT/Parseval、梅尔与神经量化（式 A-1 ～ 式 A-6）

**（1）奈奎斯特混叠、PCM 量化信噪比、码率与二/十进制换算**：

$$\begin{aligned}
f_{\mathrm{alias}}(f, f_s) &= \left\lvert f - \operatorname{round}\!\left(\frac{f}{f_s}\right) f_s \right\rvert, \qquad
\mathrm{SQNR}_{\mathrm{dB}} \approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}, \\
R_{\mathrm{aud}} &= f_r \sum_{q=1}^{Q} \log_2 V_q, \qquad
\frac{1\ \mathrm{GiB}}{1\ \mathrm{GB}} = \frac{2^{30}}{10^9} \approx 1.073742, \qquad
\frac{1\ \mathrm{KiB/s}}{1\ \mathrm{kbps}} = 8.192.
\end{aligned} \tag{A-1}$$

式中：$f, f_s$ 为频率与采样率，$B_{\mathrm{bit}}$ 为位深，$f_r, Q, V_q$ 为帧率、码本数与词表大小，`GiB/GB` 为二/十进制容量。

**（2）HTK 与 Slaney 梅尔标度精确换算**：

$$\begin{aligned}
m_{\mathrm{HTK}}(f) &= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
m_{\mathrm{Slaney}}(f) &= \begin{cases}
\dfrac{3 f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln 6.4}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}.
\end{cases}
\end{aligned} \tag{A-2}$$

式中：$f$ 为物理频率（$\mathrm{Hz}$），$m_{\mathrm{HTK}}, m_{\mathrm{Slaney}}$ 为两套梅尔刻度，在 $1000\ \mathrm{Hz}$ 处 Slaney 两段精确连续为 `15.0`。

**（3）STFT 复谱、对数梅尔谱与 Parseval 能量守恒**：

$$\begin{aligned}
X[k,\ell] &= \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w_{\mathrm{win}}[n]\, e^{-\mathrm{j} 2\pi k n / N_{\mathrm{fft}}}, \qquad
\mathbf{M}_{\mathrm{mel}} = \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2,\; \varepsilon_{\mathrm{floor}}\right)\right), \\
\sum_{n=0}^{N_{\mathrm{win}}-1} \bigl\lvert x[\ell H + n]\, w_{\mathrm{win}}[n] \bigr\rvert^2 &= \frac{1}{N_{\mathrm{fft}}} \sum_{k=0}^{N_{\mathrm{fft}}-1} \bigl\lvert X[k,\ell] \bigr\rvert^2.
\end{aligned} \tag{A-3}$$

式中：$x[\cdot]$ 为波形，$w_{\mathrm{win}}[n]$ 为窗函数，$N_{\mathrm{win}}, H, N_{\mathrm{fft}}$ 为窗长、帧移与 FFT 点数，$\mathbf{W}_{\mathrm{mel}}$ 为梅尔阵，$\varepsilon_{\mathrm{floor}}$ 为下限。

**（4）多层 1D 因果卷积感受野与严格因果左填充**（$S_0=1, R_0=1$）：

$$S_l = \prod_{j=1}^{l} s_j, \qquad R_l = R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad P_{\mathrm{left}}^{(l)} = (k_l - 1)\, d_l, \qquad P_{\mathrm{right}}^{(l)} = 0 \tag{A-4}$$

式中：$k_l, s_l, d_l$ 为第 $l$ 层核宽、步幅与膨胀率，$S_l, R_l$ 为累积步幅与感受野，$P_{\mathrm{left}}^{(l)}, P_{\mathrm{right}}^{(l)}$ 为因果左/右填充。

**（5）VQ-VAE 直通估计器与 RVQ 残差能量单调不增**：

$$\begin{aligned}
\mathbf{r}_{t,0} &= \mathbf{z}_t, \qquad a_{t,q} = \arg\min_{k} \|\mathbf{r}_{t,q-1} - \mathbf{e}_{q,k}\|_2^2, \qquad \mathbf{r}_{t,q} = \mathbf{r}_{t,q-1} - \mathbf{e}_{q,a_{t,q}}, \\
\hat{\mathbf{z}}_t &= \mathbf{z}_t + \operatorname{sg}\!\left[\sum_{q=1}^{Q}\mathbf{e}_{q,a_{t,q}} - \mathbf{z}_t\right], \qquad \mathbb{E}\!\left[\|\mathbf{r}_{t,q}\|_2^2\right] \le \mathbb{E}\!\left[\|\mathbf{r}_{t,q-1}\|_2^2\right].
\end{aligned} \tag{A-5}$$

式中：$\mathbf{z}_t, \hat{\mathbf{z}}_t$ 为量化前后特征，$\mathbf{e}_{q,k}$ 为码字，$\mathbf{r}_{t,q}$ 为第 $q$ 级残差，$a_{t,q}$ 为索引，$\operatorname{sg}[\cdot]$ 为停梯度算子。

**（6）偶数级 FSQ 预平移取整与 Mentzer 居中公式**：

$$\begin{aligned}
d_j^{\mathrm{pre}} &= \operatorname{clip}\!\left(\operatorname{round}\!\bigl(h_j\tanh(z) + h_j\bigr),\; 0,\; L_j - 1\right), \\
\hat{z}_j^{\mathrm{Mentzer}} &= \operatorname{round}\!\bigl(\tilde{h}_j\tanh(z + \psi_j) - \delta_j\bigr),\qquad \tilde{h}_j = \frac{(L_j - 1)(1 - \varepsilon)}{2}.
\end{aligned} \tag{A-6}$$

式中：$z$ 为待量化标量，$L_j$ 为级数，$h_j=(L_j-1)/2$ 为半宽，$\tilde{h}_j$ 为防饱和微缩半宽，$\varepsilon \ll 1$；偶数级 $L_j$ 取 $\delta_j = 0.5$、半整数预平移 $\psi_j = \operatorname{atanh}(\delta_j/\tilde{h}_j)$，奇数级取 $\delta_j = 0,\ \psi_j = 0$（防最高级截断丢失）。

#### 卡二：数值稳定 Softmax/LSE、RoPE 复数旋转、多流延迟与矩阵微积分（式 A-7 ～ 式 A-10）

**（7）数值稳定 Softmax、LogSumExp 平移不变性与雅可比梯度**：

$$\begin{aligned}
\operatorname{LSE}(\mathbf{z}) &= z_{\max} + \ln\sum_{k=1}^{V} e^{z_k - z_{\max}}, \qquad p_k = \frac{e^{(z_k - z_{\max})/T_{\mathrm{temp}}}}{\sum_{v=1}^{V} e^{(z_v - z_{\max})/T_{\mathrm{temp}}}}, \\
\frac{\partial \operatorname{LSE}(\mathbf{z})}{\partial z_k} &= \operatorname{softmax}(\mathbf{z})_k, \qquad \frac{\partial p_i}{\partial z_j} = \frac{1}{T_{\mathrm{temp}}}\,p_i(\delta_{ij} - p_j).
\end{aligned} \tag{A-7}$$

式中：$\mathbf{z}\in\mathbb{R}^V$ 为对数几率，$z_{\max}=\max_k z_k$ 防指数上溢，$T_{\mathrm{temp}}>0$ 为温度，$p_k$ 为概率，$\delta_{ij}$ 为克罗内克函数。

**（8）RoPE 复数旋转表示、相对位移不变性与 KV 缓存字节账本**：

$$\begin{aligned}
\tilde{q}_{m,j} &= q_{m,j}\,e^{\mathrm{j} m \theta_j}, \qquad \operatorname{Re}\!\left(\tilde{q}_{m,j}\,\tilde{k}_{n,j}^*\right) = \mathbf{q}_{m,j}^\top \mathbf{R}\!\bigl(\theta_j(n - m)\bigr)\,\mathbf{k}_{n,j}, \\
\theta_j &= \theta_{\mathrm{base}}^{-2(j-1)/d_k}, \qquad \mathrm{VRAM}_{\mathrm{KV}} = 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot n_{\mathrm{kv}} \cdot T \cdot d_k \cdot \frac{b_{\mathrm{kv}}}{8}\ \mathrm{bytes}.
\end{aligned} \tag{A-8}$$

式中：$q_{m,j}, k_{n,j}\in\mathbb{C}$ 为通道复配对，$\mathbf{R}(\cdot)$ 为旋转阵，$m,n$ 为位置，$\theta_{\mathrm{base}}$ 为基数，$L_{\mathrm{lyr}},B,n_{\mathrm{kv}},T,d_k,b_{\mathrm{kv}}$ 为层数、批次大小、KV 头数、帧长、单头维与位宽。

**（9）多流码本延迟模式联合概率分解**（总步数 $T + \Delta_{\max}$）：

$$P(\mathbf{a}_{1:T,1:Q}) = \prod_{s=1}^{T + \Delta_{\max}} \prod_{q=1}^{Q} P\!\left(a_{s-\Delta_q,\, q} \,\Big|\, \{a_{s'-\Delta_{q'},\, q'} : s' < s\}\right) \tag{A-9}$$

式中：$s$ 为调度步号，$T,Q$ 为帧长与码本数，$\Delta_q\in\mathbb{Z}_{\ge 0}$ 为第 $q$ 层延迟步数（Moshi $\Delta_a=1$），$\Delta_{\max}=\max_q\Delta_q$。

**（10）高频矩阵微积分与良性子空间正交投影**：

$$\begin{aligned}
\frac{\partial \operatorname{Tr}(\mathbf{A}\mathbf{X})}{\partial \mathbf{X}} &= \mathbf{A}^\top, \qquad \frac{\partial (\mathbf{x}^\top \mathbf{A} \mathbf{x})}{\partial \mathbf{x}} = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, \qquad \frac{\partial \ln\lvert \det \mathbf{X}\rvert}{\partial \mathbf{X}} = (\mathbf{X}^{-1})^\top, \\
\mathbf{P}_\perp &= \mathbf{I}_d - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top, \qquad \mathbf{P}_\perp^\top = \mathbf{P}_\perp = \mathbf{P}_\perp^2, \qquad \mathbf{P}_\perp \mathbf{Q}_{\mathrm{safe}} = \mathbf{0}.
\end{aligned} \tag{A-10}$$

式中：$\mathbf{A},\mathbf{X}$ 为方阵或可逆阵，$\mathbf{x}$ 为列向量，$\mathbf{Q}_{\mathrm{safe}}$ 为 SARSteer 良性正交基，$\mathbf{P}_\perp$ 为对称幂等正交投影阵。

#### 卡三：CTC 对齐、流匹配连续性方程与音频强化学习（式 A-11 ～ 式 A-15）

**（11）CTC 路径折叠概率与排他型前后向精确梯度**：

$$P(\mathbf{y}\mid \mathbf{X}) = \sum_{\boldsymbol{\pi}\in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p_{t,\pi_t}, \qquad \frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = p_{t,k} - \frac{1}{P(\mathbf{y}\mid \mathbf{X})}\sum_{s:\, y'_s = k} \alpha_t(s)\,\beta_t(s) \tag{A-11}$$

式中：$\mathcal{B}(\boldsymbol{\pi})$ 为折叠映射，$p_{t,k}, z_{t,k}$ 为概率与对数几率，$\alpha_t(s),\beta_t(s)$ 为前向与排他型后向概率，$\mathbf{y}'$ 为插空序列。

**（12）连续性方程与 OT-CFM 正逆流时间速度场换算**：

$$\begin{aligned}
\frac{\partial p_\tau(\mathbf{x})}{\partial \tau} + \nabla_{\mathbf{x}} \cdot \bigl(p_\tau(\mathbf{x})\,\mathbf{v}_\tau(\mathbf{x})\bigr) &= 0, \\
\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} &= \mathbf{v}_{\mathrm{OT}}(\mathbf{x}_\tau, \tau) = -\,\mathbf{v}_{\mathrm{rev}}(\mathbf{x}_{1-\tau_{\mathrm{rev}}}, \tau_{\mathrm{rev}}) = \mathbf{x}_1 - \mathbf{x}_0.
\end{aligned} \tag{A-12}$$

式中：$p_\tau(\mathbf{x})$ 为 $\tau\in[0,1]$ 处概率密度，$\mathbf{x}_0,\mathbf{x}_1$ 为噪声与数据，$\tau_{\mathrm{rev}}=1-\tau$ 为逆向时间，$\mathbf{v}_{\mathrm{OT}},\mathbf{v}_{\mathrm{rev}}$ 互反号。

**（13）OT-CFM 直线速度回归与两套等价 CFG / Dual-CFG 参数化**：

$$\begin{aligned}
\mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1}\!\left[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau,\tau,\mathbf{c}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\right], \\
\tilde{\mathbf{v}}_{\mathrm{A}}(w_{\mathrm{cfg}}) &= \mathbf{v}_u + w_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u) = \mathbf{v}_c + \alpha_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u), \\
\tilde{\mathbf{v}}_{\mathrm{dual}} &= \mathbf{v}(\varnothing,\varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing) - \mathbf{v}(\varnothing,\varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}}) - \mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)\bigr).
\end{aligned} \tag{A-13}$$

式中：$\mathbf{v}_\theta$ 为预测速度场，$\mathbf{x}_0,\mathbf{x}_1$ 为噪声与数据，$\mathbf{c}$ 为通用条件，$\mathbf{v}_u,\mathbf{v}_c$ 为无条件与条件速度场，$w_{\mathrm{cfg}}\ge 1$ 与 $\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$ 等价，$\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}}$ 为文本与音色条件，$\mathbf{v}(\varnothing,\varnothing),\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing),\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}})$ 依次为无条件、仅文本与联合条件速度场，$w_{\mathrm{txt}},w_{\mathrm{spk}}$ 为文本与音色引导权。

**（14）Schulman 非负无偏 $k_3$ KL 散度估计量恒等式**：

$$\rho_{\mathrm{ref}}(y\mid x) = \frac{\pi_{\mathrm{ref}}(y\mid x)}{\pi_\theta(y\mid x)}, \qquad \widehat{D}_{\mathrm{KL}}^{(k_3)}(\pi_\theta \Vert \pi_{\mathrm{ref}}) = \rho_{\mathrm{ref}} - \ln \rho_{\mathrm{ref}} - 1 \ge 0, \qquad \mathbb{E}_{y\sim \pi_\theta}\!\left[\widehat{D}_{\mathrm{KL}}^{(k_3)}\right] = D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}}) \tag{A-14}$$

式中：$\pi_\theta,\pi_{\mathrm{ref}}$ 为当前与参考策略，$\rho_{\mathrm{ref}}$ 为参考似然比，由 $e^u \ge 1 + u$ 可得逐样本非负且精确无偏。

**（15）DPO、GRPO、GSPO 与 DiffRO 核心策略目标**：

$$\begin{aligned}
\mathcal{L}_{\mathrm{DPO}}(\theta) &= -\mathbb{E}\!\left[\ln \operatorname{sigmoid}\!\left(\beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right], \\
\hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad s_j(\theta) = \left(\frac{\pi_\theta(y_j\mid x)}{\pi_{\mathrm{old}}(y_j\mid x)}\right)^{1/\lvert y_j\rvert}, \qquad w_{\mathrm{stale}} = \frac{\pi_{\mathrm{old}}(y_j\mid x)}{\pi_{\mathrm{beh}}(y_j\mid x)}, \\
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} &= \frac{1}{T_g}\,\tilde{y}_{t,k}\!\left(\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,k}} - \sum_{v=1}^{V}\tilde{y}_{t,v}\,\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}\right).
\end{aligned} \tag{A-15}$$

式中：$y_w,y_l$ 为胜负回复，$\beta_{\mathrm{DPO}}$ 为逆温，$\mu_R,\sigma_R$ 为组均值与标准差，$s_j(\theta)$ 为 GSPO 比率，$w_{\mathrm{stale}}$ 为异步漂移比，$T_g,\tilde{y}_{t,k}$ 为 Gumbel 温度与软概率；第 25 章异步管线中对应记作等价符号 $\pi_{\mathrm{rollout}} \equiv \pi_{\mathrm{beh}}$ 与 $\eta_{\mathrm{drift}} \equiv w_{\mathrm{stale}}$。

![图 A-3：三子系统异构量化四探针与 Roofline 并发上限符号联动图](../figures/svg/svg_v3_v3_10_quant_4probes_roofline.svg)

*图 A-3 对应下方卡四的式 (A-16) ～ 式 (A-18)，将算术强度 $I$、并发上限 $C_{\max}$ 与海森迹 $\operatorname{Tr}(\mathbf{H}_l)$ 收束到同一决策面。*

#### 卡四：流式 Serving、异构量化、评测口径与空间声学（式 A-16 ～ 式 A-20）

**（16）流式帧移归一化实时率与排队积压律**：

$$\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{comp}}}{D_{\mathrm{hop}}} = \frac{D_{\mathrm{win}}}{D_{\mathrm{hop}}}\,\mathrm{RTF}_{\mathrm{win}}, \qquad L_{\mathrm{queue}}(T_{\mathrm{stream}}) = \max\!\left(0,\; \bigl(\mathrm{RTF}_{\mathrm{hop}} - 1\bigr)\,T_{\mathrm{stream}}\right) \tag{A-16}$$

式中：$T_{\mathrm{comp}}$ 为单步耗时，$D_{\mathrm{hop}},D_{\mathrm{win}}$ 为帧移与窗长，$T_{\mathrm{stream}}$ 为推流时长，$L_{\mathrm{queue}}$ 为排队积压滞后。

**（17）Roofline 算术强度与 HBM 带宽并发上限**：

$$I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) = \frac{16}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)}, \qquad C_{\max} = \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor \tag{A-17}$$

式中：$M$ 为并行 token 数，$b_w,b_a$ 为权重与激活位宽，$d_{\mathrm{in}},d_{\mathrm{out}}$ 为层维，$\eta_{\mathrm{bw}},B_{\mathrm{HBM}},W_{\mathrm{bytes}}$ 为带宽利用率、峰值带宽与权重字节，$S,K_{\mathrm{tok}}$ 为上下文长与单 token KV 字节；此处按 SSOT 取位宽 $b_w,b_a$（单位 bit），故分子为 `16 = 2×8`；若如第 22 章式 (22-2) 按字节宽（Byte）计，则对应分子为 `2`。

**（18）二阶海森量化损失、KKT 最优异构位宽与 Kingman 尾延迟**：

$$\mathbb{E}[\Delta\mathcal{L}_l] \approx \frac{\Delta_l^2}{24}\operatorname{Tr}(\mathbf{H}_l), \qquad B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_m \rho_m^{N_m / N_{\mathrm{tot}}}}\right), \qquad W_q^{\mathrm{Kingman}} \approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S] \tag{A-18}$$

式中：$\Delta_l$ 为量化步长，$\operatorname{Tr}(\mathbf{H}_l)$ 为海森迹，$\bar{B},\rho_l,N_m/N_{\mathrm{tot}}$ 为均位宽、灵敏度密度与参数占比，$\rho_{\mathrm{util}},c_a^2,c_s^2,\mathbb{E}[S]$ 为利用率、变异系数与均耗时。

**（19）音频评测核心口径：WER、尺度不变 SI-SDR、SIM-o 与 PSD 安全 FAD**：

$$\begin{aligned}
\mathrm{WER} &= \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}}, \qquad \alpha_{\mathrm{proj}} = \frac{\langle \hat{\mathbf{s}}, \mathbf{s}\rangle}{\|\mathbf{s}\|_2^2}, \qquad \mathrm{SI\text{-}SDR} = 10\log_{10}\frac{\|\alpha_{\mathrm{proj}}\mathbf{s}\|_2^2}{\|\hat{\mathbf{s}} - \alpha_{\mathrm{proj}}\mathbf{s}\|_2^2}, \\
\mathrm{SIM\text{-}o} &= \frac{\mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{orig}}}{\|\mathbf{e}_{\mathrm{gen}}\|_2 \|\mathbf{e}_{\mathrm{orig}}\|_2}, \qquad \mathrm{FAD}_{\mathrm{PSD}} = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\sum_{k=1}^{d}\sqrt{\lambda_k^+\!\left(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\right)}.
\end{aligned} \tag{A-19}$$

式中：$N_S,N_D,N_I,N_{\mathrm{ref}}$ 为编辑与参考词数，$\hat{\mathbf{s}},\mathbf{s},\alpha_{\mathrm{proj}}$ 为估计/参考波与投影缩放，$\mathbf{e}_{\mathrm{gen}},\mathbf{e}_{\mathrm{orig}}$ 为声纹，$(\boldsymbol{\mu},\boldsymbol{\Sigma})$ 为真伪分布，$\lambda_k^+=\max(\lambda_k,0)$。

**（20）一阶全景声 AmbiX 换算与阵列 TDOA 几何关系**：

$$\begin{bmatrix} W_{\mathrm{FOA}} \\ Y \\ Z \\ X \end{bmatrix}_{\mathrm{AmbiX}} = \begin{bmatrix} \sqrt{2}\,W_{\mathrm{FuMa}} \\ Y_{\mathrm{FuMa}} \\ Z_{\mathrm{FuMa}} \\ X_{\mathrm{FuMa}} \end{bmatrix}, \qquad \Delta t_{\mathrm{tdoa}} = \frac{d_{\mathrm{mic}}\sin\phi\cos\theta_{\mathrm{el}}}{c_{\mathrm{snd}}}, \qquad k_{\mathrm{lag}} = \operatorname{round}\!\left(f_s\,\Delta t_{\mathrm{tdoa}}\right) \tag{A-20}$$

式中：$W_{\mathrm{FOA}},Y,Z,X$ 为 AmbiX 四通道，$W_{\mathrm{FuMa}}$ 为旧 FuMa 压力通道，$d_{\mathrm{mic}}$ 为阵元距，$(\phi,\theta_{\mathrm{el}})$ 为方位/俯仰角，$c_{\mathrm{snd}}\approx 343\ \mathrm{m/s}$，$f_s$ 为采样率，$\Delta t_{\mathrm{tdoa}}$ 与 $k_{\mathrm{lag}}$ 为时差与离散滞后；此处水平线阵沿 $y$ 轴放置、宽边正前方 $+x$ 轴为 $\phi=0^\circ$（与第 37 章坐标系一致）；一般任意阵元矢量 $\Delta\mathbf{p}$ 则为 $\Delta\mathbf{p}^\top\mathbf{u}(\phi,\theta_{\mathrm{el}})/c_{\mathrm{snd}}$（$\mathbf{u}$ 为单位来波方向矢量）。

![图 83：附录 A 十五类数值与口径陷阱真实失效率总览、帧移 RTF 排队积压与偶数级数 FSQ 死码率攀升](../figures/fig83_appa_numerical_traps_error.png)

*图 83 将前文 30 条红队符号与式 (A-1) ～ 式 (A-20) 对应的 15 类数值与口径陷阱按真实失效量级分组汇总，右侧重点剖开两类无报错暗伤：流式 RTF 误除 `320 ms` 窗长而非 `80 ms` 帧移会在 10 秒内积压 `2,500.0 ms` 延迟，而偶数级数 FSQ（$L = 4$）漏做预平移会令 4D 码本死码率攀升至 `68.4%`。*

---

<a id="sec-38-6"></a>

## A.6 双语术语词典单源与配套数值陷阱复算题库

全书双语术语单源托管于 **[交互词典](../site/glossary.html)** 与 **[`docs/glossary.md`](../docs/glossary.md)**；配套 **15 道零 GPU 数值陷阱练习**由 [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py) 与 [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py) 驱动校验，全书 38 册独立习题册与 16 道系统设计大题总入口见 [`exercises/README.md`](../exercises/README.md) 与 [`capstones.md`](../exercises/capstones.md#cap-01)：

```bash
.venv/bin/python scripts/omni_lab.py run appendix_a
.venv/bin/python scripts/omni_lab.py check appendix_a
```
