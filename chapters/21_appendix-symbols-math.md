# 附录 A · 全局符号基准、张量轴序桥接与核心公式口袋书

🌐 **简体中文** ｜ [English](../chapters_en/21_appendix-symbols-math.md)

> **单源与互动联动**：全书 **113 个权威符号**以 [`schema/symbols_ssot.json`](../schema/symbols_ssot.json) 为机器单源，**151 条双语术语**托管于 [交互词典](../site/glossary.html) 与 [`docs/glossary.md`](../docs/glossary.md)；配合 [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-2-3)、[Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)、[Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html) 与 [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html) 核验轴序、延迟与 `GiB` 显存。

本附录是全书 **全局符号口袋书**：§21.1 锁定 `N1`–`N9` 铁律、红队消歧与 A–Z 字典；§21.2 给出跨框架张量轴序与六条换算式；§21.3 直达词典单源；§21.4 浓缩四张公式速查卡；§21.5 指向独立习题册（15 题由 [`numerical_traps.py`](../codes/chapters/appendix_a/core/numerical_traps.py) 实现，运行 `.venv/bin/python scripts/omni_lab.py run appendix_a` 40 ms 全量核验）。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 / 实验室 | 对应实验 / 练习 |
|---|---|---|---|
| 全局铁律（`N1`–`N9`）、红队消歧与 `A–Z / α–ω` 口袋字典（[§21.1](#sec-21-1)） | — | Lab 1 | [`E21-01`](../exercises/ex21_appendix-symbols-math.md#e21-01) ～ [`E21-03`](../exercises/ex21_appendix-symbols-math.md#e21-03) |
| 跨仓张量轴序与六条跨口径换算式（[§21.2](#sec-21-2)） | 式 (21-1) ～ 式 (21-6) | 图 140、Lab 2 | [`E21-04`](../exercises/ex21_appendix-symbols-math.md#e21-04) ～ [`E21-10`](../exercises/ex21_appendix-symbols-math.md#e21-10) |
| 双语术语词典单源直达（[§21.3](#sec-21-3)） | — | [交互词典](../site/glossary.html) | [`docs/glossary.md`](../docs/glossary.md) |
| 四张核心公式速查卡与独立习题册入口（[§21.4](#sec-21-4)、[§21.5](#sec-21-5)） | 式 (21-7) ～ 式 (21-18) | Lab 6 | [`E21-11`](../exercises/ex21_appendix-symbols-math.md#e21-11) ～ [`E21-15`](../exercises/ex21_appendix-symbols-math.md#e21-15) |

---

<a name="sec-21-1"></a>

## 21.1 全局符号基准（N1–N9）、红队消歧与 A–Z 口袋字典

本节与 [`schema/symbols_ssot.json`](../schema/symbols_ssot.json)（`schema_version: 2.0.0`）保持 100% 同步：保留语音与机器学习跨章无歧义习惯记号，同时锁定三类红队病灶：

- **流时间方向统一**：正向 OT-CFM 统一用 $\tau\in[0,1]$（噪声 $0\to$ 数据 $1$）；逆向 DDPM/EDM 用 $\tau_{\mathrm{rev}}=1-\tau$ 且速度反号；第 17 章掩码扩散逆向时间统一记为 $\tau_{\mathrm{rev}}$，与早期离散掩码记号 $\tau_{\mathrm{mask}}=1-\tau$ 数值等价（皆满足 $0$ 洁净 $\to 1$ 全掩码）。
- **同章贴脸撞车与跨章缩写消歧**：Ch 13/17 区分 $\operatorname{sigmoid}/\sigma_{\mathrm{sig}}$ 与 $\sigma_R,\sigma_{\mathrm{inj}},\sigma_\tau$；Ch 10 区分 $M_{\mathrm{hop}}$ 与 $M_{\mathrm{vol}}$；Ch 14 区分 $S_{\mathrm{step}}/S_{\mathrm{spec}}/S_{\mathrm{LM}}$ 及 $\mathbf{Q}/\mathbf{Q}_{\mathrm{int}}/\mathbf{Q}_{\mathrm{rot}}$；跨章区分 Ch 6/11 的自适应速率交错架构 `ARIA` 与 Ch 19 的网页无障碍树标准 `WAI-ARIA`。
- **旧别名收口与禁裸写**：旧别名统一收口至全局基准，禁止裸写温度、CFG、$\beta$ 与 FOA 声压。

<a name="sec-21-1-1"></a>

### 21.1.1 九条全局符号基准（N1–N9）

| 规则编号 | 维度 | 全书统一记号与量纲 | 防冲突规则 |
|---|---|---|---|
| **N1** | 时间与索引 | 物理时间 $t_{\mathrm{c}}$；采样 $n$；STFT $[k,\ell]$；token 步 $t$；码本 $q$；文本 $i$；RNN-T $u$ | 不以 $t$ 表流时间；网络层记 $l\in\{1,\dots,L_{\mathrm{lyr}}\}$，不撞 STFT 帧号 $\ell$ |
| **N2** | 流时间与延迟 | 正向 $\tau\in[0,1]$；逆向 $\tau_{\mathrm{rev}}=1-\tau$（Ch 17 掩码扩散逆向时间统一记为 $\tau_{\mathrm{rev}}$，等价早期 $\tau_{\mathrm{mask}}$）；门限 $\tau_{\mathrm{dns}},\tau_{\mathrm{lsh}},\tau_{\mathrm{sapo}},\tau_{\mathrm{lag}}$；延迟 $\Delta_q$ | 不与 $t,n$ 混用；逆向 DDPM/EDM 与 Ch 17 掩码扩散均写 $\tau_{\mathrm{rev}}$ 并注与 $\tau$ 互逆 |
| **N3** | 张量与词表 | 向量 $\mathbf{h}_t,\mathbf{z}_t,\mathbf{e}_{q,k}$；矩阵 $\mathbf{W},\mathbf{Q},\mathbf{K},\mathbf{V}$；梅尔谱 $\mathbf{M}_{\mathrm{mel}}$；掩码 $\mathbf{m}_{\mathrm{bin}}$；词表 $V_{\mathrm{txt}},V_q$ | 区分 $Q$（码本数）、$\mathbf{Q}$（查询）、$\mathbf{Q}_{\mathrm{int}}$（定点）、$\mathbf{Q}_{\mathrm{rot}}$（旋转）与 $\mathbf{Q}_{\mathrm{abs}}$ |
| **N4** | 双流与双系统 | 用户/系统用上标 $^{(\mathrm{usr})},^{(\mathrm{sys})}$；Thinker–Talker 用 $\mathbf{h}^{\mathrm{think}},\mathbf{h}^{\mathrm{talk}}$ | 不用下标 $u,s$，防撞 RNN-T 标签 $u$ 与采样率下标 $s$ |
| **N5** | 引导、温度与 RL | $w_{\mathrm{cfg}}\ge 1$；$T_{\mathrm{temp}},T_g,T_{\mathrm{mix}}$；$\pi_\theta,\pi_{\mathrm{ref}},\pi_{\mathrm{old}}$；$\hat{A}_j$；$\beta_{\mathrm{cmt}},\beta_{\mathrm{KL}},\beta_{\mathrm{DPO}},\beta_\tau$ | 不得裸写无下标 $T$ 表温度、裸写 $w$ 表 CFG 或裸写 $\beta$ |
| **N6** | 基频与空间角 | 基频恒小写 $f_0$；FOA 声压 $W_{\mathrm{FOA}}$；空间角 $(\phi,\theta_{\mathrm{el}})$；峰度 $\kappa_{\mathrm{raw}},\kappa_{\mathrm{ex}}$；判别器 $\mathcal{D}_\phi$；编辑数 $N_S,N_D,N_I$ | 大写 $F_1,F_2$ 仅表共振峰；区分 $W_{\mathrm{FOA}}$ 与 $\mathbf{W}$、$\theta_{\mathrm{el}}$ 与 $\theta$ |
| **N7** | 码率、显存与 RTF | 码率十进制 `bps/kbps`；显存二进制 `KiB/MiB/GiB`；$\mathrm{RTF}=T_{\mathrm{comp}}/D_{\mathrm{hop}}$ 按帧移归一化 | 不混 `GiB/GB`（差 `7.37%`）；不除窗长 $D_{\mathrm{win}}$；分离 $b_w,b_{\mathrm{kv}}$ 与 $B_{\mathrm{bit}}$ |
| **N8** | 算符与 TeX | $\mathrm{j}$、$^{\top}$、$^{H}$、$\mathbb{E}[\cdot]$、$\odot$、$\operatorname{sg}[\cdot]$；`\tag{c-k}` 单调递增 | 公式禁汉字/全角标点与 `\rm`；表格行内公式用 `\lvert`/`\mid` |
| **N9** | 张量轴序 | 时间优先：`(B,C,N_sig)`、`(C,F,L_stft)`、`(B,B_mel,L_stft)`、`(B,T,Q)`、`(B,T,d_model)` | `(B,Q,T)↔(B,T,Q)` 必用 `swapaxes`；GQA 必用 `repeat` |

<a name="sec-21-1-2"></a>

### 21.1.2 高频撞车符号与旧别名收口对照表

| 原始撞车符号 | 常见冲突 | 本书唯一约定 | 适用章节 |
|---|---|---|---|
| $t,\ \tau$ | 扩散时间 / token 步 / 秒 / 门限 | $t$：token 步；$\tau$：正向流时间；$\tau_{\mathrm{rev}}=1-\tau$：逆向扩散与 Ch 17 掩码扩散统一时间（等价早期 $\tau_{\mathrm{mask}}$）；$t_{\mathrm{c}}$：秒；$\tau_{\mathrm{dns}},\tau_{\mathrm{lsh}},\tau_{\mathrm{sapo}},\tau_{\mathrm{lag}}$ | 全书 |
| `ARIA` | 交错架构 / 网页无障碍树 | Ch 6、11 专指自适应速率交错（Adaptive Rate Interleaving Architecture）；Ch 19 专指网页无障碍树（WAI-ARIA） | Ch 6, 11, 19 |
| $T$ | 帧长 / 温度 / 混响时间 | $T$：帧长；$T_{\mathrm{temp}},T_g,T_{\mathrm{mix}}$：温度；$T_{60}$：混响 | Ch 0, 6, 11, 13, 18 |
| $\sigma$ | Sigmoid / 标准差 / 噪声尺度 | $\operatorname{sigmoid}/\sigma_{\mathrm{sig}}$；标准差与扩散系数记 $\sigma_R,\sigma_{\mathrm{inj}},\sigma_\tau$ | Ch 0, 12, 13, 17 |
| $w,\ W,\ \mathbf{W}$ | 文本 / 窗 / CFG / 权重 / FOA | $w_i$：文本；$w_{\mathrm{win}}[n]$：窗；$w_{\mathrm{cfg}}$：引导；$\mathbf{W}$：权重；$W_{\mathrm{FOA}}$：声压 | Ch 0, 2, 5, 8, 18 |
| $Q,\ \mathbf{Q}$ | 码本 / 查询 / 量化 / 旋转 / 生成元 | $Q$：码本；$\mathbf{Q}$：查询；$\mathbf{Q}_{\mathrm{int}}$：定点；$\mathbf{Q}_{\mathrm{rot}}$：旋转；$\mathbf{Q}_{\mathrm{abs}},\mathbf{Q}_{\mathrm{ctmc}}$ | Ch 0, 3, 6, 9, 14, 17 |
| $M,\ \mathbf{M},\ S$ | 梅尔 / 掩码 / 跳数 / 月量 / SM 切分 | $\mathbf{M}_{\mathrm{mel}},\mathbf{m}_{\mathrm{bin}}$；Ch 10：$M_{\mathrm{hop}},M_{\mathrm{vol}},M^*$；Ch 14：$S_{\mathrm{step}},S_{\mathrm{spec}},S_{\mathrm{LM}}$ | Ch 0, 2, 10, 14, 18 |
| $B,\ b,\ L,\ \mathcal{L}$ | batch / 位深 / 梅尔 / 层数 / 损失 / 延迟 | $B,B_{\mathrm{bit}},B_{\mathrm{mel}},b_w,b_{\mathrm{kv}}$；$L_{\mathrm{lyr}},\mathcal{L},L_{\mathrm{V2V}},L_{\mathrm{stft}},L_j$ | Ch 0, 2, 3, 10, 14 |
| $\beta,\ D,\ \mathcal{D}$ | 承诺 / KL / DPO；隐维 / 判别器 / 帧移 | $\beta_{\mathrm{cmt}},\beta_{\mathrm{KL}},\beta_{\mathrm{DPO}},\beta_\tau$；$d_{\mathrm{model}},\mathcal{D}_\phi,D_{\mathrm{KL}},N_D,D_{\mathrm{hop}},D_{\mathrm{win}}$ | Ch 0, 3, 4, 12–15 |
| $f,\ F,\ r,\ \rho,\ s$ | 频率 / 基频 / 共振峰；奖励 / 比率 | $f,f_s,f_r,f_0,F_1/F_2$；$r(x,y),\mathbf{r}_{t,q},\rho_{j,t},\rho_{\mathrm{ref}},s_j,\rho_{\mathrm{txt}},\rho_{\mathrm{util}}$ | Ch 0–3, 11, 13, 14, 20 |
| $\alpha,\ H,\ V,\ \theta,\ \kappa$ | 存活 / CTC / 帧移 / 熵 / 词表 / 峰度 | $\bar{\alpha}_{\tau_{\mathrm{mask}}},\alpha_t(s),H,\mathbf{H}_l,V_{\mathrm{txt}},\mathbf{V},\theta_{\mathrm{base}},\theta_{\mathrm{el}},\kappa_{\mathrm{raw}},\kappa_{\mathrm{ex}}$ | 全书 |

**跨章常见别名对照速查**（与 `schema/symbols_ssot.json` `P3` 一致）：部分章节沿用的常见习惯别名与全局权威记号对照如下，跨章查阅时可按此换算——$H_q \to n_h$、$H_{\mathrm{kv}} \to n_{\mathrm{kv}}$、$d_h \to d_k$、$M_{\mathrm{KV}} \to \mathrm{VRAM}_{\mathrm{KV}}$、$B_{\mathrm{rope}} \to \theta_{\mathrm{base}}$、$T_{\mathrm{hop}}/T_{\mathrm{win}} \to D_{\mathrm{hop}}/D_{\mathrm{win}}$、$(p_t,p_h,p_w) \to (t_{\mathrm{clk}},h_{\mathrm{pos}},w_{\mathrm{pos}})$、$F_0 \to f_0$。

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

### 21.1.3 全书符号 A–Z / $\alpha$–$\omega$ 口袋字典

> 全表按 **`A–Z → α–ω`** 字典序精简排列，覆盖全书全部高频符号与 `schema/symbols_ssot.json` 权威口径；需要中英实时搜索与悬停释义，请打开 [交互术语与符号词典](../site/glossary.html)。

| 符号 | 含义 | 量纲 / 锚点 | 主责章节 |
|---|---|---|---|
| $a_{t,q}$ | 第 $t$ 帧第 $q$ 层离散音频 token | $\{1,\dots,V_q\}$（$1024/2048$） | Ch 3 |
| $a_{t,q}^{(\mathrm{usr})},a_{t,q}^{(\mathrm{sys})}$ | 全双工用户 / 系统双流音频 token | `12.5 Hz` 双流 | Ch 9 |
| $\mathbf{a}(\phi,\theta_{\mathrm{el}})$ | 麦克风阵列远场平面波导向矢量 | $\mathbb{C}^{M_{\mathrm{mic}}}$ | Ch 18 |
| $\hat{A}_j$ | GRPO 组相对优势 $(r_j-\mu_R)/(\sigma_R+\delta)$ | 无量纲，零均值 | Ch 13 |
| $\mathrm{AL},\ \mathrm{LAAL}$ | 同声传译平均 / 长度自适应滞后 | 词或 `1.5–3.0 s` | Ch 4 |
| `ARIA` / `WAI-ARIA` | 跨章同名缩写消歧：自适应速率交错 vs. 网页无障碍控件树 | Ch 6/11 音频-文本交错；Ch 19 DOM 控件定位 | Ch 6, 11, 19 |
| $B_{\mathrm{bit}},\ B_{\mathrm{mel}},\ B_{\mathrm{HBM}}$ | PCM 位深、梅尔频带数与 HBM 带宽 | `16 bit` / `80,128` / `3.35 TB/s` | Ch 0, 2, 14 |
| $b_w,\ b_{\mathrm{kv}}$ | 权重与 KV 缓存量化位宽 | `4 / 8 / 16 bit` | Ch 14 |
| $\mathrm{BAR},\ \mathrm{TOR}$ | 全双工回馈续说率（$\uparrow$）与抢话率（$\downarrow$） | $\%$ | Ch 9, 15 |
| $\mathrm{BPFO}$ | 滚动轴承外圈故障特征频率 | 例：`107.3 Hz` | Ch 20 |
| $\mathcal{B}(\boldsymbol{\pi})$ | CTC 路径折叠映射（先去重再删 $\varnothing$） | 字符序列 | Ch 4 |
| $c_a^2,\ c_s^2,\ C_{\max}$ | 到达/服务平方变异系数与并发路数上限 | `0/1`；H100 `173` 路 | Ch 14, App C |
| $\mathrm{CER},\ \mathrm{WER},\ \mathrm{cpWER}$ | 字错率、词错率与多说话人拼接词错率 | $\%$（$\downarrow$） | Ch 4, 15 |
| $\mathrm{CMI},\ \mathrm{MER}$ | 语码转换混合指数与中英混合错率 | $[0,50]$；$\%$（$\downarrow$） | Ch 4 |
| $d_k,\ d_{\mathrm{model}}$ | 注意力单头维与主干隐藏维 | 7B 常用 `128` | Ch 0, 6 |
| $D_{\mathrm{hop}},\ D_{\mathrm{win}}$ | 流式新增帧移时长与重叠窗长 | `80 ms` vs. `320 ms` | Ch 1, 14 |
| $\mathcal{D}_\phi,\ \mathrm{DER}$ | GAN 判别器；说话人日志总错率 | 标量；$\%$（$\downarrow$） | Ch 3, 4, 15 |
| $\mathbf{D}^{(1)}(\mathbf{R}),\mathbf{D}_{\mathrm{AmbiX}}$ | Wigner-D 偶极与 AmbiX 旋转算子 | $\mathrm{SO}(3)/\mathrm{SO}(4)$ | Ch 18, App C |
| $\mathbf{e}_{q,k},\ \mathrm{EER},\ \mathrm{tIoU}$ | 码本嵌入；防伪等错率与篡改定位交并比 | $\mathbb{R}^{d_z}$；$\%$；$[0,1]$ | Ch 3, 16 |
| $\mathrm{ERLE}$ | 回声返回损耗增强 | 合格 `> 15–20 dB` | Ch 10, 18 |
| $f_0,\ F_1/F_2,\ f_r,\ f_s,\ f_{\mathrm{Nyq}}$ | 基频、共振峰、token 帧率、采样率与奈奎斯特限 | `85–300 Hz`；`12.5 Hz`；`16/24/48 kHz` | Ch 0–3, 20 |
| $\mathrm{FAD},\ \mathrm{FAD}_\infty$ | 高斯嵌入 Fréchet 音频距离与无偏外推 | $\ge 0$（$\downarrow$） | Ch 8, 15, App C |
| $\mathrm{FCR},\ \mathrm{VSA}$ | 共振峰集中比与元音三角形面积 | `0.84`；$\mathrm{Hz}^2$ | Ch 20 |
| $g_{\mathrm{gqa}},\ g_j,\ H$ | GQA 倍率 $n_h/n_{\mathrm{kv}}$、任务代际、STFT 帧移 | `7`；$\mathbb{Z}_+$；`160` | Ch 0, 6, 10 |
| $\mathbf{H}_l,\ \mathbf{h}^{\mathrm{think}},\ \mathbf{h}^{\mathrm{talk}}$ | 海森阵；Thinker 语义与 Talker 声学隐状态 | 曲率；$\mathbb{R}^{d_{\mathrm{model}}}$ | Ch 6, 14, App C |
| $I,\ I^*,\ I(A;T)$ | 算术强度与 Roofline 拐点；音文互信息 | `295 FLOP/B`；$\mathrm{nats}$ | Ch 7, 14, App C |
| $\vec{I}_a,\ \mathrm{ITL},\ \mathrm{TTFA}$ | 有功声强矢量；块间延迟与首音延迟 | $\mathbb{R}^3$；`TTFA < 250 ms` | Ch 1, 9, 14, 18 |
| $J(A,B),\ P_{\mathrm{cand}}$ | 声学 shingle Jaccard 与 LSH 碰撞率 | $[0,1]$，$1-(1-s^r)^b$ | Ch 11 |
| $k_l,\ s_l,\ d_l,\ R_l$ | 1D 卷积核宽、步幅、膨胀与感受野 | 正整数采样点 | Ch 0, 2 |
| $L_{\mathrm{alg}},\ L_{\mathrm{V2V}},\ L_{\mathrm{lyr}},\ L_{\mathrm{stft}}$ | 算法延迟、往返延迟、总层数与 STFT 帧数 | `< 500 ms`；`28/32` | Ch 0, 1, 10, 14 |
| $L_j,\ V_{\mathrm{FSQ}}$ | FSQ 第 $j$ 维级数与隐式总词表 $\prod_j L_j$ | `[8,5,5,5]` $\Rightarrow 1000$ | Ch 3 |
| $M_{\mathrm{hop}},\ M_{\mathrm{vol}},\ M^*$ | Ch 10 串联跳数、月通话量与盈亏平衡点 | `34.7万–111.9万 min/mo` | Ch 10, App B |
| $\mathbf{M}_{\mathrm{mel}},\ \mathbf{m}_{\mathrm{bin}},\ M_{\mathrm{mic}},\ M_{\mathrm{spk}}$ | 对数梅尔谱、二值掩码、阵元数与说话人数 | `4/8` 阵元 | Ch 0, 2, 4, 18 |
| $n_h,\ n_{\mathrm{kv}},\ N_{\mathrm{look}},\ N_{\mathrm{win}},\ N_{\mathrm{fft}}$ | 查询/键值头数、前瞻帧、窗长与 FFT 点数 | `28/4`；`0` 因果；`400/512` | Ch 0, 1, 6, 14 |
| $N_S,\ N_D,\ N_I$ | WER 替换、删除、插入编辑计数 | 非负整数 | Ch 4, 15 |
| $\mathrm{PESQ},\ \mathrm{STOI},\ \mathrm{UTMOS}$ | 感知质量、短时可懂度与无参考代理分 | `-0.5–4.5`；`[0,1]`；`1–5` | Ch 3, 11, 15 |
| $Q,\ \mathbf{Q},\ \mathbf{Q}_{\mathrm{int}},\ \mathbf{Q}_{\mathrm{rot}}$ | RVQ 层数、查询阵、定点整张量与消峰旋转阵 | Mimi `8` 层 | Ch 3, 6, 14 |
| $\mathbf{Q}_{\mathrm{abs}},\ \mathbf{Q}_{\mathrm{ctmc}}$ | 吸收态离散扩散与全双工轮次生成元 | 行和为 $0$ | Ch 9, 17, App C |
| $\mathbf{r}_{t,q},\ R_{\mathrm{aud}},\ \mathbf{R}(\theta_j m)$ | RVQ 残差、码率与 RoPE 二维旋转阵 | Mimi `1.1 kbps`；$\mathrm{SO}(2)$ | Ch 0, 3, 6 |
| $\mathrm{RTF},\ \mathrm{RTFx}$ | 帧移归一化实时率 $T_{\mathrm{comp}}/D_{\mathrm{hop}}$ 与倒数 | 实时 `< 1.0` | Ch 1, 14, 15 |
| $s_j(\theta),\ \mathbf{S}_t,\ S_{\mathrm{step}},\ S_{\mathrm{spec}},\ S_{\mathrm{LM}}$ | GSPO 比率、GDN 状态阵；Ch 14 步长/加速比/SM 切分 | $\varepsilon_{\mathrm{GSPO}}\approx 4\times 10^{-4}$ | Ch 6, 13, 14 |
| $\mathrm{SI\text{-}SDR},\ \mathrm{SQNR}_{\mathrm{dB}},\ \mathrm{SIM\text{-}o}/\mathrm{r}$ | 信号失真比、量化信噪比与原声/重建音色相似 | `16 bit ≈ 98.09 dB`；锁 `SIM-o` | Ch 0, 3, 8, 15 |
| $(t_{\mathrm{clk}},h_{\mathrm{pos}},w_{\mathrm{pos}})$ | 3D TMRoPE 物理时钟与空间网格坐标 | `40 ms`/格 | Ch 6 |
| $T_{\mathrm{temp}},T_g,T_{\mathrm{mix}},T_{60}$ | Softmax/Gumbel/混合温度与混响时间 | `0.7–2.0`；`0.3–0.8 s` | Ch 0, 11, 13, 18 |
| $\mathbf{u}_\tau,\ \mathbf{v}_\theta,\ V_{\mathrm{txt}},\ V_{\mathrm{aud}},\ \mathrm{VRAM}_{\mathrm{KV}}$ | OT-CFM 速度场；词表大小与 KV 显存 | `MiB / GiB` | Ch 3, 5, 6, 14 |
| $w_{\mathrm{cfg}},\ w_{\mathrm{win}}[n],\ W_{\mathrm{FOA}},Y,Z,X$ | CFG 权重、STFT 窗与 AmbiX FOA 四通道 | $w_{\mathrm{cfg}}\ge 1$；Hann 窗 | Ch 0, 5, 8, 18 |
| $x[n],\ X[k,\ell],\ \mathbf{z}_t,\hat{\mathbf{z}}_t$ | 时域波形、STFT 复谱与量化前后隐向量 | $[-1,1]$；$\mathbb{C}$；$\mathbb{R}^{d_z}$ | Ch 0, 2, 3 |
| $\alpha_t(s),\ \beta_t(s),\ \bar{\alpha}_{\tau_{\mathrm{mask}}}$ | CTC 前后向变量与离散扩散洁净存活率 | $[0,1]$ | Ch 4, 17, App C |
| $\beta_{\mathrm{cmt}},\ \beta_{\mathrm{KL}},\ \beta_{\mathrm{DPO}}$ | VQ 承诺、RL KL 惩罚与 DPO 逆温 | `0.25`；`0.01–0.1`；`0.1–0.25` | Ch 3, 12–13 |
| $\Delta_q,\ \Delta_{\mathrm{AV}},\ \eta_{\mathrm{sem}},\ \kappa_{\mathrm{dil}}$ | 延迟步、音画提前量、语义占比与稀释倍率 | `[-125,+45] ms`；`36.67×` | Ch 6, 11, 19 |
| $\theta_{\mathrm{base}},\ \theta_g,\ \kappa_{\mathrm{raw}},\ \kappa_{\mathrm{ex}},\ \kappa_{\mathrm{ref}}$ | RoPE 基数、MGRD 门限、峰度与复位系数 | $10^6$；`0.65`；高斯 $3/0$ | Ch 6, 13, 14, 20 |
| $\pi_\theta,\ \pi_{\mathrm{ref}},\ \pi_{\mathrm{old}},\ \rho_{\mathrm{phantom}},\ \rho_{\mathrm{ref}},\ \rho_{\mathrm{txt}}$ | 三类策略、幻影占比、似然比与文本回放比 | `15%–50%` 回放 | Ch 10–13, App C |
| $\sigma_{\mathrm{sig}},\ \sigma_R,\ \sigma_{\mathrm{inj}},\ \sigma_\tau$ | Sigmoid、组奖励标准差、VAE 注入噪声与扩散系数 | 分轨消歧 | Ch 12, 13, 17 |
| $\tau,\ \tau_{\mathrm{rev}},\ \tau_{\mathrm{mask}},\ \tau_{\mathrm{dns}},\ \tau_{\mathrm{lsh}},\ \tau_{\mathrm{lag}},\ \tau_{\mathrm{sapo}}$ | 正/逆流时间（Ch 17 掩码扩散统一记 $\tau_{\mathrm{rev}}$，等价早期 $\tau_{\mathrm{mask}}$）与四类门限/滞后 | $[0,1]$；$\tau_{\mathrm{rev}}=1-\tau$；$\tau_{\mathrm{lag}}=-\Delta_{\mathrm{AV}}$ | Ch 5, 8, 11, 13, 17 |
| $(\phi,\ \theta_{\mathrm{el}}),\ \psi,\ \varnothing$ | 三维方位/仰角、声场扩散度与 CTC 空白符 | $[-180^\circ,180^\circ)$；$[0,1]$ | Ch 4, 18, App C |

---

<a name="sec-21-2"></a>

## 21.2 跨仓库张量轴序与实现约定桥接表（N9）

拼接不同开源组件时，最隐蔽的线上事故往往不是报错崩溃，而是**形状偶然兼容、代码静默通过但声学语义彻底错位**。

![图140 跨仓库音频张量轴序、流时间方向与 CFG 参数化桥接拓扑](../figures/fig140_concept_tensor_axis_bridge.png)

**三步读图 140**：先横扫顶部四处高频交界——梅尔谱转置与 `center=False`、`(B,Q,T)↔(B,T,Q)` 必用 `swapaxes` 与 GQA 必用 `repeat`、正向 $\tau$ 与逆向 $\tau_{\mathrm{rev}}$ 速度反号及 $\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$、FuMa 到 AmbiX 通道重排与互补 OLA；再自上而下对照中段断言与红框事故；最后把 `F = N_fft/2 + 1`、`cu_seqlens` 变长隔离与 $T = Q$ 边界单测写入 CI。

<a name="sec-21-2-1"></a>

### 21.2.1 主流音频与全模态开源框架张量轴序总对照

| 对象 | 本书轴序 | 主流上游布局 | 安全转换 | 典型静默失效 |
|---|---|---|---|---|
| 波形 $x[n]$ | `(B,C,N_sig)` | `torchaudio`/`Mimi` `(B,C,N)`；`soundfile` `(N,C)` | `wav.T` 后扩维 | `(N,2)` 错当 `(C,N)` 时间轴剩 2 点 |
| STFT $X[k,\ell]$ | `(C,F,L_stft)` | `torch.stft`/`librosa` `(...,F,L)` | 断言 `F=N_fft//2+1` | `center=True` 泄漏未来半窗 |
| 梅尔 $\mathbf{M}_{\mathrm{mel}}$ | `(B,B_mel,L_stft)` | Whisper `(B,80/128,L)`；ESPnet `(B,L,80)` | `swapaxes(mel,1,2)` | 混用 HTK/Slaney 致低频偏移 |
| Token $a_{t,q}$ | `(B,T,Q)` | EnCodec/Mimi `(B,Q,T)`；Moshi `(B,T,Q)` | 强制 `swapaxes(1,2)` | $T=Q$ 时 `reshape` 静默绞碎码本 |
| 隐状态 $\mathbf{h}_t$ | `(B,T,d_model)` | HF `(B,T,D)`；FlashAttn `varlen` + `cu_seqlens` | 按 `cu_seqlens` 拆包 | 漏传 `cu_seqlens` 跨样本串音 |
| GQA KV | `(L,2,B,n_kv,T,d_k)` | vLLM paged blocks；HF `(B,n_kv,T,d_k)` | `np.repeat` 展开头 | 错用 `np.tile` 令一半头错配 |
| FOA | `(4,N_sig)` $[W_{\mathrm{FOA}},Y,Z,X]$ | AmbiX $[W_{\mathrm{FOA}},Y,Z,X]$；FuMa $[W_{\mathrm{FOA}}/\sqrt{2},X,Y,Z]$ | 重排 `[0,2,3,1]` 且 $W_{\mathrm{FOA}}\times\sqrt{2}$ | 方位角偏转 `90°` 且俯仰反转 |
| TMRoPE / 视频 | `(3,B,T)`；`(B,T,C,H,W)` | Qwen `(3,B,T)`；LTX-2 `(B,C,T,H,W)` | `moveaxis(vid,1,2)` | 颜色维与时间维错位 |
| 全双工双流 | `(B,2,T,Q)` | Moshi 拼接 `(B,T,Q_usr+Q_sys)` | `swapaxes` 后显式切片 | 用户流错当系统流触发回声 |

```python
import numpy as np
# 编解码器输出 (B=1, Q=2, T=2): 行 0 语义 [s0, s1], 行 1 声学 [a0, a1]
codes_bqt = np.array([[["s0", "s1"], ["a0", "a1"]]])
bad_btq = codes_bqt.reshape(1, 2, 2)      # 错误: 仅改视图, frame0=['s0','s1'] 绞碎码本
good_btq = np.swapaxes(codes_bqt, 1, 2)   # 正确: 真实换轴, frame0=['s0','a0']
```

<a name="sec-21-2-2"></a>

### 21.2.2 跨仓数学约定六条精确换算公式

**（1）HTK 与 Slaney 梅尔标度**（Slaney 在 $1000\ \mathrm{Hz}$ 以下线性、以上对数，且三角滤波器做面积归一化 $2/(f_{m+1}-f_{m-1})$）：

$$\begin{aligned}
m_{\mathrm{HTK}}(f) &= 2595 \log_{10}\!\left(1 + \frac{f}{700}\right), \\
m_{\mathrm{Slaney}}(f) &= \begin{cases}
\dfrac{3 f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln 6.4}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}.
\end{cases}
\end{aligned} \tag{21-1}$$

式中：$f$ 为物理频率（$\mathrm{Hz}$），$m_{\mathrm{HTK}},m_{\mathrm{Slaney}}$ 为两套梅尔刻度值，$f=1000\ \mathrm{Hz}$ 处 Slaney 两段精确连续等于 `15.0`。

**（2）偶数级 FSQ 预平移取整**（偶数 $L_j$ 无 `0` 码点，须预平移防丢失两端码点）：

$$\begin{aligned}
d_j^{\mathrm{pre}} &= \operatorname{clip}\!\left(\operatorname{round}\!\bigl(h_j\tanh(z) + h_j\bigr),\; 0,\; L_j - 1\right) \in \{0, 1, \dots, L_j - 1\}, \\
\hat{z}_j^{\mathrm{Mentzer}} &= \operatorname{round}\!\bigl(\tilde{h}_j\tanh(z + \psi_j) - \delta_j\bigr),\qquad \tilde{h}_j = \frac{(L_j - 1)(1 - \varepsilon)}{2}.
\end{aligned} \tag{21-2}$$

式中：$z$ 为待量化标量，$L_j$ 为级数，$h_j=(L_j-1)/2$ 为半宽，$\delta_j=0.5,\ \psi_j=\operatorname{atanh}(\delta_j/\tilde{h}_j)$ 为中心偏置，$\varepsilon\ll 1$ 防饱和越界。

**（3）正向流时间 $\tau:0\to 1$ 与逆向扩散时间 $\tau_{\mathrm{rev}}=1-\tau$ 换算**：

$$\mathbf{x}_\tau = (1 - \tau)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \frac{\mathrm{d}\mathbf{x}_\tau}{\mathrm{d}\tau} = \mathbf{v}_{\mathrm{OT}}(\mathbf{x}_\tau, \tau) = -\,\mathbf{v}_{\mathrm{rev}}(\mathbf{x}_{1-\tau_{\mathrm{rev}}}, \tau_{\mathrm{rev}}) = \mathbf{x}_1 - \mathbf{x}_0 \tag{21-3}$$

式中：$\mathbf{x}_0$ 为先验高斯噪声，$\mathbf{x}_1$ 为目标特征，$\tau\in[0,1]$ 为正向流时间，$\tau_{\mathrm{rev}}=1-\tau$ 为逆向扩散时间，$\mathbf{v}_{\mathrm{OT}},\mathbf{v}_{\mathrm{rev}}$ 分别为正逆速度场。

**（4）无分类器引导（CFG）两套等价参数化**（$\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1$）：

$$\tilde{\mathbf{v}}_{\mathrm{A}}(w_{\mathrm{cfg}}) = \mathbf{v}_u + w_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u) = \mathbf{v}_c + (w_{\mathrm{cfg}} - 1)(\mathbf{v}_c - \mathbf{v}_u) = \tilde{\mathbf{v}}_{\mathrm{B}}(\alpha_{\mathrm{cfg}}) \tag{21-4}$$

式中：$\mathbf{v}_u,\mathbf{v}_c$ 为无条件与条件速度场，$w_{\mathrm{cfg}}\ge 1$ 为形式 A 权重（`1` 无引导），$\alpha_{\mathrm{cfg}}=w_{\mathrm{cfg}}-1\ge 0$ 为形式 B 偏移权重（`0` 无引导）。

**（5）流式帧移实时因子与排队积压律**：

$$\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{comp}}}{D_{\mathrm{hop}}} = \frac{D_{\mathrm{win}}}{D_{\mathrm{hop}}}\,\mathrm{RTF}_{\mathrm{win}}, \qquad L_{\mathrm{queue}}(T_{\mathrm{stream}}) = \max\!\left(0,\; \bigl(\mathrm{RTF}_{\mathrm{hop}} - 1\bigr)\,T_{\mathrm{stream}}\right) \tag{21-5}$$

式中：$T_{\mathrm{comp}}$ 为单步推理耗时，$D_{\mathrm{hop}}$ 为新增帧移时长，$D_{\mathrm{win}}$ 为重叠分析窗长，$T_{\mathrm{stream}}$ 为推流总时长，$L_{\mathrm{queue}}$ 为排队积压滞后。

**（6）十进制码率与二进制显存精确换算系数**：

$$\frac{1\ \mathrm{MiB}}{1\ \mathrm{MB}} = \frac{2^{20}}{10^6} \approx 1.048576, \qquad \frac{1\ \mathrm{GiB}}{1\ \mathrm{GB}} = \frac{2^{30}}{10^9} \approx 1.073742, \qquad \frac{1\ \mathrm{KiB/s}}{1\ \mathrm{kbps}} = \frac{8 \times 1024}{1000} = 8.192 \tag{21-6}$$

式中：`MiB`/`GiB` 为二进制容量（$2^{20}/2^{30}\ \mathrm{B}$），`MB`/`GB` 为十进制容量（$10^6/10^9\ \mathrm{B}$），`kbps` 为十进制千比特每秒，`KiB/s` 为二进制千字节每秒。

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

<a name="sec-21-2-3"></a>

### 21.2.3 Case-10 第一部分：2.00 s 真实音频全书 9 级端到端张量形状贯通表

为把各章独立的张量维度串成一条可逐点心算的物理管道，本节截取随仓真实母源 [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)（`16 kHz` 单声道 `16-bit PCM`，全长 `3.20 s`）的**前 `2.00 s`（精确 `32,000` 个采样点，$B = 1$）**，追踪它从声学前端、编解码器、多流主干到 `24 kHz` 重建波形的完整 9 级张量形状演进。

| 级次 | 管线环节 | 张量形状 | 采样率 / 帧率 | 单步时间粒度 | 关键维度契约与主责章节 |
|---:|---|---|---|---|---|
| **1** | 16 kHz 原始 PCM 波形 | `(1, 32000)` | `16,000 Hz` | `0.0625 ms` | 单声道截齐前 `2.00 s`（按 `N9` 扩声道为 `(1, 1, 32000)`），Ch 0 / Ch 2 |
| **2** | 因果 STFT 与对数梅尔谱 | `(1, 80, 200)` | `100 Hz` | `10 ms` | 窗长 `400` 点、帧移 `160` 点、`80` 梅尔带；`center=False` 避免泄漏未来半窗，Ch 2 |
| **3** | Whisper / SSL 声学编码器 | `(1, 100, 1280)` | `50 Hz` | `20 ms` | $2\times$ 卷积下采样并转至时间优先 `(B, T, d_model)`，隐维 `1280`，Ch 2 |
| **4** | AuT / 音频适配器压缩 | `(1, 25, 1280)` | `12.5 Hz` | `80 ms` | 再做 $4\times$ 时序压缩，与低帧率多模态语言主干时钟对齐，Ch 2 / Ch 6 |
| **5** | Mimi Split-RVQ 编码输出 | `(1, 8, 25)` | `12.5 Hz` | `80 ms` | 先重采样至 `24 kHz`（`48,000` 点），总步幅 `1920` 下采样；上游输出 `(B, Q, T)`，Ch 3 / [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-2-1) |
| **6** | **红灯 `N9` 轴序转置边界** | `(1, 8, 25) → (1, 25, 8)` | `12.5 Hz` | `80 ms` | 强制 `np.swapaxes(codes, 1, 2)`；若误用 `reshape`，在 `0.64 s`（$T=Q=8$）下静默通过并绞碎码本，§21.2.1 / [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-2-3) |
| **7** | Moshi 多流 LM 输入序列 | `(1, 25, 8)` | `12.5 Hz` | `80 ms` | 转为 `(B, T, Q)` 后按声学 1 步延迟对齐，每步承载 1 帧 8 层码本，Ch 6 / Ch 9 |
| **8** | 17 路隐态主干融合表征 | `(1, 25, 4096)` | `12.5 Hz` | `80 ms` | `1` 路文本流 + `8` 路系统流 + `8` 路用户流共 `17` 路嵌入聚合进 `d_model=4096` 主干，Ch 6 / Ch 9 |
| **9** | Mimi 因果解码 24 kHz 波形 | `(1, 48000)` | `24,000 Hz` | `0.0417 ms` | `25` 帧 × `1920` 点还原精确 `2.00 s` 波形（完整 `(1, 1, 48000)`）；需环形状态缓存 + 互补 Hann OLA，Ch 3 |

这条 9 级链路构成全书端到端排障的几何尺标：第 1→2 级锁死采样率与梅尔标度，第 5→6 级卡住 `N9` 轴序红灯，第 7→8 级决定 15 分钟通话的 KV 显存预算，第 8→9 级守住流式解码实时率与块边界零爆音。线上多红灯并发故障的逐级取证与修复闭环，承接见 [附录 B §22.3.3（Case-10 第二部分）](22_appendix-guide.md#sec-22-3-3)。

---

<a name="sec-21-3"></a>

## 21.3 双语术语词典单源入口（151 条）

为保证全书术语零重复维护、零口径漂移，全部 **151 条中英双语规范术语**（含 A–Z 缩写索引、大白话释义、常见误区与主讲章节）单源托管于以下两处入口：

- **交互式检索（推荐）**：**[交互术语与符号词典](../site/glossary.html)**（支持中英文即时过滤、字母跳转与撞车警告联动）；
- **Markdown 源文件**：[`docs/glossary.md`](../docs/glossary.md) 按七大板块编目全部 `#001–#151` 词条，覆盖信号前端、编解码、主干与任务、数据与 RL、全双工、Serving 评测及安全空间临床。

---

<a name="sec-21-4"></a>

## 21.4 四张核心公式速查卡

<a name="sec-21-4-1"></a>

### 21.4.1 速查卡一：信号前端、STFT、梅尔谱与卷积感受野

**（1）奈奎斯特混叠、PCM 量化信噪比与码率**：

$$\begin{aligned}
f_{\mathrm{alias}}(f, f_s) &= \left\lvert f - \operatorname{round}\!\left(\frac{f}{f_s}\right) f_s \right\rvert, \qquad
\mathrm{SQNR}_{\mathrm{dB}} \approx 6.0206\,B_{\mathrm{bit}} + 1.7609\ \mathrm{dB}, \\
R_{\mathrm{PCM}} &= f_s B_{\mathrm{bit}} C, \qquad
R_{\mathrm{aud}} = f_r \sum_{q=1}^{Q} \log_2 V_q.
\end{aligned} \tag{21-7}$$

式中：$f,f_s$ 为原始频率与采样率，$B_{\mathrm{bit}},C$ 为位深与声道数，$f_r,Q,V_q$ 为 token 帧率、码本层数与第 $q$ 层词表大小（Mimi 8 层 $12.5\times 8\times 11=1.1\ \mathrm{kbps}$）。

**（2）STFT 复谱与钳位对数梅尔谱**（周期 Hann 窗 $50\%$ 重叠满足线性 COLA，分析与合成同窗须取 $75\%$ 重叠或 $50\%$ 根号 Hann 窗）：

$$\begin{aligned}
X[k,\ell] &= \sum_{n=0}^{N_{\mathrm{win}}-1} x[\ell H + n]\, w_{\mathrm{win}}[n]\, e^{-\mathrm{j} 2\pi k n / N_{\mathrm{fft}}}, \\
\mathbf{M}_{\mathrm{mel}} &= \ln\!\left(\max\!\left(\mathbf{W}_{\mathrm{mel}} \lvert \mathbf{X}\rvert^2,\; \varepsilon_{\mathrm{floor}}\right)\right).
\end{aligned} \tag{21-8}$$

式中：$x[\cdot]$ 为时域采样，$w_{\mathrm{win}}[n]$ 为窗函数，$N_{\mathrm{win}},H,N_{\mathrm{fft}}$ 为窗长、帧移与 FFT 点数，$\mathbf{W}_{\mathrm{mel}}$ 为梅尔滤波器矩阵，$\varepsilon_{\mathrm{floor}}$（常用 $10^{-5}$）为静音钳位下限。

**（3）多层 1D 卷积感受野与严格因果左填充**（初值 $S_0=1, R_0=1$）：

$$S_l = \prod_{j=1}^{l} s_j, \qquad R_l = R_{l-1} + (k_l - 1)\, d_l\, S_{l-1}, \qquad P_{\mathrm{left}}^{(l)} = (k_l - 1)\, d_l, \qquad P_{\mathrm{right}}^{(l)} = 0 \tag{21-9}$$

式中：$k_l,s_l,d_l$ 为第 $l$ 层核宽、步幅与膨胀率，$S_l,R_l$ 为累积步幅与感受野，$P_{\mathrm{left}}^{(l)},P_{\mathrm{right}}^{(l)}$ 为因果左/右填充量。

<a name="sec-21-4-2"></a>

### 21.4.2 速查卡二：神经编解码、多流自回归、GQA 与 3D TMRoPE

**（1）VQ-VAE 直通估计器与 RVQ 残差期望不增**（每级分区码字取条件均值时满足期望能量单调不增；含零码字则逐样本不增）：

$$\begin{aligned}
\mathbf{r}_{t,0} &= \mathbf{z}_t, \qquad a_{t,q} = \arg\min_{k} \|\mathbf{r}_{t,q-1} - \mathbf{e}_{q,k}\|_2^2, \qquad \mathbf{r}_{t,q} = \mathbf{r}_{t,q-1} - \mathbf{e}_{q,a_{t,q}}, \\
\hat{\mathbf{z}}_t &= \mathbf{z}_t + \operatorname{sg}\!\left[\sum_{q=1}^{Q}\mathbf{e}_{q,a_{t,q}} - \mathbf{z}_t\right], \qquad \mathbb{E}\!\left[\|\mathbf{r}_{t,q}\|_2^2\right] \le \mathbb{E}\!\left[\|\mathbf{r}_{t,q-1}\|_2^2\right].
\end{aligned} \tag{21-10}$$

式中：$\mathbf{z}_t,\hat{\mathbf{z}}_t$ 为量化前后特征，$\mathbf{e}_{q,k}$ 为码字，$\mathbf{r}_{t,q}$ 为第 $q$ 级残差，$a_{t,q}$ 为码本索引，$\operatorname{sg}[\cdot]$ 为停梯度算子。

**（2）多流延迟模式联合概率**（偏移 $\Delta_q\in\mathbb{Z}_{\ge 0}$，总步数 $T+\Delta_{\max}$，附加延迟 $\Delta_{\max}/f_r$）：

$$P(\mathbf{a}_{1:T,1:Q}) = \prod_{s=1}^{T + \Delta_{\max}} \prod_{q=1}^{Q} P\!\left(a_{s-\Delta_q,\, q} \,\Big|\, \{a_{s'-\Delta_{q'},\, q'} : s' < s\}\right) \tag{21-11}$$

式中：$s$ 为调度步号，$T,Q$ 为帧长与码本层数，$\Delta_q$ 为第 $q$ 层延迟步数，$\Delta_{\max}=\max_q\Delta_q$。

**（3）1D RoPE 相对位移不变性与 KV 缓存字节账本**（$\theta_j=\theta_{\mathrm{base}}^{-2(j-1)/d_k}$，纯文本 3D TMRoPE 取 $(t,t,t)$ 退化为 1D RoPE）：

$$\begin{aligned}
\mathbf{R}(\theta_j m)^\top \mathbf{R}(\theta_j n) &= \mathbf{R}\!\bigl(\theta_j(n - m)\bigr), \\
\mathrm{VRAM}_{\mathrm{KV}} &= 2 \cdot L_{\mathrm{lyr}} \cdot B \cdot n_{\mathrm{kv}} \cdot T \cdot d_k \cdot \frac{b_{\mathrm{kv}}}{8}\ \mathrm{bytes}.
\end{aligned} \tag{21-12}$$

式中：$\mathbf{R}(\cdot)$ 为二维旋转阵，$m,n$ 为查询与键位置，$L_{\mathrm{lyr}},B,n_{\mathrm{kv}},d_k,b_{\mathrm{kv}}$ 为层数、批次大小、键值头数、单头维与 KV 位宽。

<a name="sec-21-4-3"></a>

### 21.4.3 速查卡三：CTC 对齐、OT-CFM 流匹配与音频强化学习

**（1）CTC 路径折叠概率与精确梯度**（$\beta_t(s)$ 取与第 4 章一致的排他型后向变量）：

$$P(\mathbf{y}\mid \mathbf{X}) = \sum_{\boldsymbol{\pi}\in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} p_{t,\pi_t}, \qquad \frac{\partial \mathcal{L}_{\mathrm{CTC}}}{\partial z_{t,k}} = p_{t,k} - \frac{1}{P(\mathbf{y}\mid \mathbf{X})}\sum_{s:\, y'_s = k} \alpha_t(s)\,\beta_t(s) \tag{21-13}$$

式中：$p_{t,k},z_{t,k}$ 为第 $t$ 帧标签 $k$ 概率与对数几率，$\alpha_t(s),\beta_t(s)$ 为前向与排他型后向变量，$\mathbf{y}'$ 为插空扩展序列。

**（2）OT-CFM 直线流匹配与 Dual-CFG**（正向 $\tau\in[0,1]$：噪声 $\mathbf{x}_0\to$ 数据 $\mathbf{x}_1$；吸收态离散扩散 ELBO 见附录 C 式 `(23-20)`）：

$$\begin{aligned}
\mathcal{L}_{\mathrm{CFM}}(\theta) &= \mathbb{E}_{\tau,\mathbf{x}_0,\mathbf{x}_1}\!\left[\big\|\mathbf{v}_\theta(\mathbf{x}_\tau,\tau,\mathbf{c}) - (\mathbf{x}_1 - \mathbf{x}_0)\big\|_2^2\right], \\
\tilde{\mathbf{v}} &= \mathbf{v}(\varnothing,\varnothing) + w_1\bigl(\mathbf{v}(\mathbf{c}_1,\varnothing) - \mathbf{v}(\varnothing,\varnothing)\bigr) + w_2\bigl(\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2) - \mathbf{v}(\mathbf{c}_1,\varnothing)\bigr).
\end{aligned} \tag{21-14}$$

式中：$\mathbf{v}_\theta$ 为预测速度场，$\mathbf{c}_1,\mathbf{c}_2$ 为双模态条件，$w_1,w_2\ge 1$ 为两路引导权重。

**（3）DPO、GRPO、GSPO 与 DiffRO 核心目标**（完整证明见附录 C §23.1）：

$$\begin{aligned}
\mathcal{L}_{\mathrm{DPO}}(\theta) &= -\mathbb{E}\!\left[\ln \operatorname{sigmoid}\!\left(\beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} - \beta_{\mathrm{DPO}}\ln\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right], \\
\hat{A}_j &= \frac{r_j - \mu_R}{\sigma_R + \delta}, \qquad s_j(\theta) = \left(\frac{\pi_\theta(y_j\mid x)}{\pi_{\mathrm{old}}(y_j\mid x)}\right)^{1/|y_j|}, \\
\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial z_{t,k}} &= \frac{1}{T_g}\,\tilde{y}_{t,k}\!\left(\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,k}} - \sum_{v=1}^{V}\tilde{y}_{t,v}\,\frac{\partial \mathcal{L}_{\mathrm{MTR}}}{\partial \tilde{y}_{t,v}}\right).
\end{aligned} \tag{21-15}$$

式中：$y_w,y_l$ 为胜负回复，$\beta_{\mathrm{DPO}}$ 为逆温，$\mu_R,\sigma_R$ 为组内均值与标准差，$s_j(\theta)$ 为 GSPO 序列比率，$T_g,\tilde{y}_{t,k}$ 为 Gumbel 温度与软输出概率。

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

**（1）Roofline 算术强度与 HBM 带宽并发上限**：

$$\begin{aligned}
I(M, d_{\mathrm{in}}, d_{\mathrm{out}}) &= \frac{2}{\dfrac{b_w / 8}{M} + \dfrac{b_a}{8}\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)} = \frac{16}{\dfrac{b_w}{M} + b_a\!\left(\dfrac{1}{d_{\mathrm{in}}} + \dfrac{1}{d_{\mathrm{out}}}\right)}, \\
C_{\max} &= \left\lfloor \frac{\dfrac{\eta_{\mathrm{bw}} B_{\mathrm{HBM}}}{f_r} - W_{\mathrm{bytes}}}{S \cdot K_{\mathrm{tok}}} \right\rfloor
\end{aligned} \tag{21-16}$$

式中：$M$ 为并行 batch token 总数，$b_w,b_a$ 为权重与激活位宽，$d_{\mathrm{in}},d_{\mathrm{out}}$ 为线性层维度，$\eta_{\mathrm{bw}}$ 为有效显存带宽利用率，$W_{\mathrm{bytes}}$ 为权重字节数，$S,K_{\mathrm{tok}}$ 为每路上下文长度与单 token KV 字节数。

**（2）二阶海森量化损失、KKT 最优位宽与 Kingman 排队延迟**（证明见附录 C §23.5–§23.6）：

$$\begin{aligned}
\mathbb{E}[\Delta\mathcal{L}_l] &\approx \frac{\Delta_l^2}{24}\operatorname{Tr}(\mathbf{H}_l), \qquad
B_l^* = \bar{B} + \frac{1}{2}\log_2\!\left(\frac{\rho_l}{\prod_m \rho_m^{N_m / N_{\mathrm{tot}}}}\right), \\
W_q^{\mathrm{Kingman}} &\approx \frac{\rho_{\mathrm{util}}}{1 - \rho_{\mathrm{util}}}\cdot\frac{c_a^2 + c_s^2}{2}\cdot\mathbb{E}[S].
\end{aligned} \tag{21-17}$$

式中：$\Delta_l$ 为量化步长，$\operatorname{Tr}(\mathbf{H}_l)$ 为海森迹，$\bar{B},\rho_l,N_m/N_{\mathrm{tot}}$ 为平均位宽、曲率灵敏度密度与参数占比；$\rho_{\mathrm{util}},c_a^2,c_s^2,\mathbb{E}[S]$ 为利用率、到达/服务变异系数与平均服务耗时。

**（3）音频评测核心口径与 PSD 安全 FAD**：

$$\begin{aligned}
\mathrm{WER} &= \frac{N_S + N_D + N_I}{N_{\mathrm{ref}}}, \qquad \mathrm{SIM\text{-}o} = \frac{\mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{orig}}}{\|\mathbf{e}_{\mathrm{gen}}\|_2 \|\mathbf{e}_{\mathrm{orig}}\|_2}, \\
\mathrm{FAD}_{\mathrm{PSD}} &= \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g) - 2\sum_{k=1}^{d}\sqrt{\lambda_k^+\!\left(\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}\right)}.
\end{aligned} \tag{21-18}$$

式中：$N_S,N_D,N_I,N_{\mathrm{ref}}$ 为替换、删除、插入与参考总词数；$\mathbf{e}_{\mathrm{gen}},\mathbf{e}_{\mathrm{orig}}$ 为合成与原声声纹嵌入；$(\boldsymbol{\mu}_r,\boldsymbol{\Sigma}_r),(\boldsymbol{\mu}_g,\boldsymbol{\Sigma}_g)$ 为真伪分布均值与协方差，$\lambda_k^+=\max(\lambda_k,0)$ 防浮点负根。

---

<a name="sec-21-5"></a>

## 21.5 配套数值陷阱复算题库（独立习题册）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **15 道零 GPU 分阶练习（E21-01 ～ E21-15）**收录于《卷三》配套习题册。
>
- **打开本章完整习题与分步解析**：[附录 A · 全局符号基准、张量轴序桥接、术语速查与数值陷阱 · 配套习题册（15 题）](../exercises/ex21_appendix-symbols-math.md)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E21-01` 或 `check appendix_a`
