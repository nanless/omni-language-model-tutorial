# 第 15 章 · 数据集、定量榜单、评测红线与系统选型验收

🌐 **简体中文** ｜ [English](../chapters_en/15_evaluation-benchmarks-selection.md)

> **预计阅读耗时**：核心主干（§15.1～§15.6）约 **40 分钟**；含进阶盲测统计与 $\mathrm{FAD}_\infty$（§15.7）及动手实验约 **65 分钟**。
>
> **LLM 工程师快速差分通道**：纯文本评测里习以为常的四套习惯，直接照搬到语音与全模态评审会集体失灵——① **文本归一化藏雷**：把逗号一抹，语义完全相反的 `"不要，转五百"` 与 `"不要转，五百"` 会被判成 `0%` 假满分；② **绝对打分漂移 + 代理指标反转**：换一批参照音频，同一模型的绝对 MOS 凭空涨跌 `0.8` 分，近真人区 UTMOS 甚至把“播音机”捧成第一；③ **代码 MIT 不等于可商用**：语音模型叠压“代码 × 权重 × 语料遗传 × 依赖”四层法律红线，仓库 MIT 壳子里常藏非商训练语料；④ **不能只看准确率**：听感、语义智力与实时交互延迟构成三维帕累托权衡，必须先过硬约束闸门，再看三维前沿落点。带着这四条差异往下读即可。

在前十四章里，我们把模型训出来、对齐好，又一路从 H100 优化到了手机端侧。但在语音与全模态工程中，**失真的评测比没有评测更危险**。本章先用 **5 场真实评审事故**串起全部打假主线，再系统给出评测防污染、客观内核、三维统一帕累托坐标系、四层许可审计与硬约束选型树：

1. **事故一 · 归一化洗出 `0%` 假满分（[§15.3.2](#sec-15-3-2)）**：银行转账录音原文是 `"不要，转五百"`，模型断成 `"不要转，五百"`——语义彻底反转，Whisper 归一化器却把标点一抹，评测脚本高高兴兴打出 **`0.00%` 假满分**；反过来若漏洗参考句，同一份转写又会凭空炸出 **`+68 pp`** 幽灵错率。
2. **事故二 · `SIM-r` 染色反超真冠军（[§15.3.3](#sec-15-3-3)）**：一款有损编解码器把原声洗掉大半，却因为把参考音也重编码了一遍，双方共享厚重的“电子味”染色，在 `SIM-r` 上硬生生反超高保真冠军 **`+0.06`**。
3. **事故三 · MIT 壳子藏 NC 语料（[§15.5](#sec-15-5)）**：开源仓库根目录挂着闪亮的 MIT 许可证，临上线前法务一查：训练语料混进了原版 `Emilia` 非商分片，推理依赖里还嵌着非商的 `InsightFace` 或 `MuQ-MuLan`，整条语音栈惨遭一票否决。
4. **事故四 · 小样本 FAD 虚高毙掉好模型（[§15.7.3](#sec-15-7-3)）**：两组同分布音频只抽 `40` 条算朴素 Fréchet 音频距离，随机抽样抖动税把距离顶高超 **`200%`**，让团队误杀表现优秀的候选版本。
5. **事故五 · 盲测样本不够靠蒙（[§15.7.1](#sec-15-7-1)）**：600 场盲测里领先十几 Elo 分就急着发战报宣布登顶，一算 95% 置信区间宽近 90 分——连抛硬币的随机涨落都没跑赢。

全书 88 项语料/基准、完整 7 赛道动态榜单切片、商业 API 价目与 `L01–L29` 四层许可全账统一归档于课程站 [**全景生态看板（ecosystem.html）**](../site/ecosystem.html#tab-sota)、实战研究手册 [**`HB-06 §1`**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-1) 与快照 [`2026-12.json`](../reports/snapshots/2026-12.json)。配套零 GPU 代码位于 [`chapter14_experiments.py`](../codes/chapters/ch14/chapter14_experiments.py)，互动微模拟器为 [**Sim-12：WER/CER/MER 归一化陷阱实验室**](../assets/readme/lab/sim12_wer_cer_mer_diff.html)。

### 本章核心符号速查

| 符号 | 含义与工程角色 | 单位 / 典型范围 |
|---|---|---|
| $\rho_{\mathrm{conf}},\; \mathbf{P}_\perp$ | 采集设备混杂相关度与类内正交去混杂投影算子 | $[0.5,1)$、对称幂等阵 |
| $T_{\mathrm{compute}},\; D_{\mathrm{hop}},\; L_{\mathrm{la}},\; L_{\mathrm{algo}}$ | 单步计算耗时、新增帧移时长、前瞻帧数与算法延迟下界 | `ms`、`ms`、非负整数、`ms` |
| $N_C,\; N_S,\; N_D,\; N_I,\; N$ | 编辑距离匹配/替换/删除/插入计数与参考总长度 | 非负整数（$N_C+N_S+N_D=N$） |
| $\pi \in \mathfrak{S}_K,\; \Delta_{\mathrm{tol}}$ | 多说话人最小置换映射与 `tcpWER` 时间容差窗 | $K!$ 置换群、非负实数 `s` |
| $\beta_{\mathrm{col}},\; \mathrm{SIM\text{-}o},\; \mathrm{SIM\text{-}r}$ | 编解码染色强度、对原始参考与对重建参考的余弦相似度 | $\beta_{\mathrm{col}}\ge 0$；$[-1, 1]$ |
| $r_{m,l}(\mathcal{P}),\; R_{\mathrm{sys}}$ | 单组件单层许可风控与全栈四层最严一票否决结论 | $\{0:\mathrm{PASS},\; 1:\mathrm{WARN},\; 2:\mathrm{BLOCK}\}$ |
| $g_r(x) \le 0,\; \mathcal{F},\; x \prec y,\; \mathcal{P}^*$ | 硬约束不等式、可行集、严格支配关系与帕累托前沿 | 标量不等式、集合、偏序、集合 |
| $\beta_i,\; R_i,\; \mathrm{FAD}_\infty$ | Bradley–Terry 对数实力、400 分制 Elo 与 $1/n$ 减偏音频距离 | 实标量、分值、$\ge 0$ |

---

<a name="sec-15-1"></a>

## 15.1 评测数据防污染、三隔离划分与设备混杂正交消除

<a name="sec-15-1-1"></a>

### 15.1.1 五类评测污染排查、三隔离铁律与设备混杂正交消除

一份看似漂亮的测试集得分，常常只是模型记住了文本答案、撞上了训练原声，或者偷看了麦克风底噪。评测集入库前先过五道防污染安检（大规模训练语料去重见[第 11 章](11_data-engineering-and-multimodal-pretraining.md)，88 项语料明细见 [`HB-06 §1`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-1)）：

| 污染类型 | 典型症状与代表语料 | 第一排查动作 |
|---|---|---|
| **1. TTS 文本捷径** | 音频置零、只送文字仍答对 `85%`（如 `VoiceBench`、`OpenAudioBench`） | 同测纯文本与原生音频，核验音频净增益 |
| **2. 训测声学重叠** | 公开集高分、私集崩盘（`LibriSpeech` 混入大语料） | 入库前跑 MinHash 离散 token 查重与声学指纹碰撞 |
| **3. 外链存活漂移** | 视频外链集随年衰减 `15%～25%+`（`AudioSet`、`VGGSound`） | 锁定本地冻结快照，披露存活样本量 $N$ 并重跑基线 |
| **4. 混分片 NC 传染** | 一键整库带入非商分片（原版 `Emilia`、`WavCaps` BBC） | 分片级白名单隔离（只取洁净 `Emilia-YODAS` CC-BY-4.0） |
| **5. 设备与人群混杂** | 随机划分 AUC 超 `0.85`，换一台手机或安静棚外立刻跌破 `0.50` | 强制执行**三隔离划分** + **类内正交去混杂审计** |

#### 通用声学评测铁律：三隔离划分与设备混杂类内正交消除

第 5 类“设备混杂捷径”不仅出现在医疗健康声学，而是所有语音分类、情感、方言、反欺骗与工业声学评测的通病：如果正样本大多用 A 款手机在安静诊室录、负样本大多用 B 款手机在嘈杂大厅录，模型根本不必理解语音内容，只认麦克风频响和房间底噪就能刷出 `0.86～0.98` 的虚假高 AUC——一旦换到设备均衡或反转的新场景，AUC 立刻暴跌回随机猜线甚至反转为 `0.11`（典型临床复现案例见[第 20 章 §20.1.4 `E20-03`](20_clinical-neuro-and-scientific-acoustics.md#sec-20-1-4)）。

防住这类捷径必须并行落死两条通用准则：

1. **说话人、设备、站点三隔离划分**：训练/验证/测试集绝不可按录音条随机打散，必须按**说话人 ID、录音硬件型号、采集站点/房间**三轴严格互斥切分，并同步报告与非音频元信息（如设备标签、年龄/性别）基线的对比，确保声学表征带来真实增量。
2. **类内正交消除（“只抹设备影子，不伤目标信号”）**：设声学特征 $\mathbf{x} \in \mathbb{R}^D$ 同时混有目标信号与设备偏移，绝不可直接把设备 1 全局均值减设备 0 全局均值——当设备与类别标签高度绑定（如相关度 $\rho_{\mathrm{conf}} = 0.90$）时，全局差向量是歪斜的，一刀砍下去会白白削掉大量真实目标信号。正确做法是在**同一类别 $y=c$ 内部**先分别算出两台设备的均值差再取平均，抓出纯净的单位设备方向 $\hat{\mathbf{u}}_{\mathrm{dev}}$，然后从每个特征中减掉它在这根设备轴上的“影子”：

$$
\mathbf{v}_{\mathrm{within}} = \frac{1}{2}\sum_{c \in \{0, 1\}}\bigl(\boldsymbol{\mu}_{d=1,y=c} - \boldsymbol{\mu}_{d=0,y=c}\bigr), \qquad \hat{\mathbf{u}}_{\mathrm{dev}} = \frac{\mathbf{v}_{\mathrm{within}}}{\|\mathbf{v}_{\mathrm{within}}\|_2}, \qquad \tilde{\mathbf{x}} = \mathbf{P}_\perp \mathbf{x} = \mathbf{x} - \bigl(\hat{\mathbf{u}}_{\mathrm{dev}}^\top \mathbf{x}\bigr)\hat{\mathbf{u}}_{\mathrm{dev}}
$$

式中 $\boldsymbol{\mu}_{d,y}$ 为设备 $d$ 且标签 $y$ 的子群特征均值，$\mathbf{v}_{\mathrm{within}}$ 与 $\hat{\mathbf{u}}_{\mathrm{dev}}$ 分别为类内平均设备偏移向量及其单位方向，$\mathbf{P}_\perp = \mathbf{I} - \hat{\mathbf{u}}_{\mathrm{dev}}\hat{\mathbf{u}}_{\mathrm{dev}}^\top$ 为设备轴正交补投影，$\tilde{\mathbf{x}}$ 为去混杂特征。用一个极简 2D 玩具就能看清为何不能全局直接相减：设横轴是真实目标信号 $[1, 0]^\top$、纵轴是设备偏移 $[0, 3]^\top$。若设备 1 里 `90%` 是正类、设备 0 里 `90%` 是负类，跨类全局相减会算出歪斜向量 $[0.8, 3.0]^\top$——沿它扣减均值会白白抹掉 **`80%`** 的目标横坐标，即使单位化后再做正交投影也会削掉 `6.6%` 目标能量并折出反向设备残留。而类内相减先在正类内部和负类内部各自抵消目标差异、精准抓出纯竖直设备轴 $[0, 3]^\top$，拍扁纵轴后只去设备、不伤目标信号，在跨设备与反转测试集上把分类器拉回真实泛化轨。

<a name="sec-15-1-2"></a>

### 15.1.2 真实母源衍生 + 共享导出增益的双轨试听策略

音频主观与客观听辨评测须坚持**双轨纪律**：优先基于真实人声与真实声学母源施加可控单因素变换（保留自然谐波与齿擦音底纹），仅在需要隔离纯物理边界时用机理合成；同时**同一对照组严格共用显式导出增益**，禁止逐文件做峰值归一化，否则响度差与削波失真会被静默抹平。全书随仓真实母源与对照音频资产总账统一归档于 [导读 `00_overview.md`](00_overview.md) 与 [`THIRD_PARTY.md`](../codes/chapters/ch00/THIRD_PARTY.md)。

---

<a name="sec-15-2"></a>

## 15.2 四条音频评测红线与八要素报告口径

<a name="sec-15-2-1"></a>

### 15.2.1 八要素同口径底座与 30 秒评审找茬

没有上下文的数字毫无意义。凡上线评审单给出定量声学指标，必须齐备**八要素**：① 数据集与精确版本划分；② 任务与声学条件（零样本/微调、有无字幕、思考开关）；③ 模型与因果前瞻配置；④ 指标定义与归一化脚本；⑤ 同条件基线；⑥ 聚合方式、样本量 $N$ 与 95% CI；⑦ 硬件 SKU、并发路数 $C$ 与延迟语境；⑧ 一手出处或日期戳。用这八把尺子 30 秒就能戳穿典型病态对比：

| 评审单宣称指标 | 新模型 X | 竞品基线 Y | 30 秒找茬定性 |
|---|---:|---:|---|
| **MMAU 音频推理** | `76.8%`（`v05.15.25`） | `71.4%`（原版） | 违背要素 1：修订版与原版天然差 `5～6 pp`，不可混比 |
| **说话人相似度** | `0.86`（`SIM-r`） | `0.79`（`SIM-o`） | 违背红线 2：`SIM-r` 叠加编解码染色红利，跨模型只认 `SIM-o` |
| **Video-MME 理解** | `78.5%`（`w/ sub`） | `72.0%`（`w/o sub`） | 违背要素 2：开启字幕提供文本捷径，与纯音画不可比 |
| **6 路并发流式 RTF** | `0.28`（除 320 ms 窗） | `0.82`（除 80 ms 帧移） | 违背红线 3：误除 4 倍窗长把真实超时 `RTF = 1.14` 伪装成实时 |

<a name="sec-15-2-2"></a>

### 15.2.2 四条不可妥协的音频评测红线

![图128 四条音频评测红线（视觉机理证明）与八要素同口径底座](../figures/fig128_concept_four_eval_redlines.png)

**看懂图 128**：上排揭示绝对 MOS 跨面板漂移 `+0.83` 分、UTMOS 高分反转与模型裁判 `52%` 换序翻转；左下拆穿误除窗长把真实超载伪装成实时的 4 倍骗局；右下锁定量化与低码率必须同步过关的情感、声调 $f_0$ 与高频擦音三探针。

- **红线一 · 禁跨听测面板直接比绝对 MOS**：同一盘番茄炒蛋，端上全是泡面的餐桌拿 `3.8` 分，端上满桌米其林菜肴的餐桌只得 `3.0` 分——变的不是菜，是评委心里的参照尺（`E15-05` 中同一系统在弱/强面板虚差高达 **`+0.83` 分**）。正确做法是同面板配对做 **CMOS** 差值（评委个人宽严偏移 $b_u$ 精确相消，30 人即可把 95% 区间半宽压至 `±0.09`）或按 ITU-R BS.1534-3 跑带隐藏参考与 `3.5/7.0 kHz` 低通锚点的 **MUSHRA** 盲听。
- **红线二 · 代理指标与模型裁判绝不等同真人盲听**：① `UTMOS` 在近真人区（`MOS > 4.1`）偏爱平直单调的“播音机”，反把含自然气声韵律的真人参考判成倒数第一（详见 §15.7.2）；② 跨模型音色对比只认 `SIM-o`；③ 音频大模型裁判存在严重文本劫持与位置偏置——当录音咬牙切齿怒吼“我真开心”时，模型裁判有 **`84%`** 跟着字面文字误判，且仅把 A/B 播放顺序互换就有 **`52%`** 当场反判（`E15-07`），必须双序互换复评并锚定人工抽检。
- **红线三 · 严格区分 `streaming`、`strictly causal` 与帧移 `RTF`**：流式吞吐必须按新增帧移 $D_{\mathrm{hop}}$ 而非滑窗总长 $D_{\mathrm{win}}$ 核算（回引第 1 章式 `(1-6)`，`E15-09`）：

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{compute}}}{D_{\mathrm{hop}}}, \qquad \mathrm{RTFx}_{\mathrm{hop}} = \frac{1}{\mathrm{RTF}_{\mathrm{hop}}}
$$

式中 $T_{\mathrm{compute}}$ 为指定硬件与并发路数 $C$ 下的单步有效耗时，$D_{\mathrm{hop}}$ 为新增音频帧移时长，持续实时须满足 $\mathrm{RTF}_{\mathrm{hop}} \le 1$。再核算算法成帧延迟下界（括号里的 `+1` 表示哪怕零前瞻 $L_{\mathrm{la}}=0$，也须先攒齐当前一块语音才可开算）：

$$
L_{\mathrm{algo}} = D_{\mathrm{hop}}\,(1 + L_{\mathrm{la}}) \tag{15-1}
$$

式中 $L_{\mathrm{la}}$ 为模型依赖的未来前瞻帧数（严格因果须 $L_{\mathrm{la}} = 0$），$L_{\mathrm{algo}}$ 为算法延迟下界。75% 重叠滑窗（窗长 `320 ms`、帧移 `80 ms`、前瞻 `2` 帧）在 6 路并发下单步耗 `91 ms`，真实 $\mathrm{RTF}_{\mathrm{hop}} = 91/80 = \mathbf{1.14} > 1$（每秒净积压 `137.5 ms`，算法延迟 `240 ms` 非严格因果）；误除 `320 ms` 窗长会伪造出 `0.28` 的假实时。

- **红线四 · 量化与低码率必须过伪影三探针**：词错率稳如泰山不代表声音没坏（第 14 章已证实 Qwen2-Audio 6-bit 翻译持平但情感骤跌 `-3.71 pp`，全 INT4 声码器爆出刺耳蜂鸣）。放行前须同步试听并核验基频 $f_0$ 声调、副语言情感与 4–8 kHz 齿擦音（可直接对比第 14 章 [FP32 参考](../codes/chapters/ch13/audio/ch13_ref_fp32_speech.wav) vs [全 INT4 蜂鸣](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav)，以及 [W4A8 安全档](../codes/chapters/ch13/audio/ch13_encoder_w4a8_fricative_clean.wav) vs [W4A4 擦音糊化](../codes/chapters/ch13/audio/ch13_encoder_w4a4_fricative_degraded.wav)）。

---

<a name="sec-15-3"></a>

## 15.3 客观指标内核：归一化陷阱、直角三角形秒懂 `SIM-r` 与 `pass^k`

<a name="sec-15-3-1"></a>

### 15.3.1 最小编辑距离 WER / CER / MER 与多说话人 cpWER / tcpWER

机器转写漏掉开头一个词，逐位比对会让整句错位。最小编辑距离（Levenshtein Distance）用动态规划逐格计算前 $i$ 个参考词改写为前 $j$ 个假设词的最少步数（取左上匹配/替换、正上删除、正左插入三方向最小值），回溯最优路径统计正确匹配 $N_C$、替换 $N_S$、删除 $N_D$ 与插入 $N_I$ 步数，满足两条长度守恒律并定义错误率（`E15-01`、`E15-03`）：

$$
N_C + N_S + N_D = N, \qquad N_C + N_S + N_I = M, \qquad \mathrm{WER} = \frac{N_S + N_D + N_I}{N} \tag{15-2, 15-3, 15-4}
$$

其中 $N$ 与 $M$ 分别为参考与假设序列长度。先看一张 `4×4` 动态规划（DP）整数填表走查，比较参考 `"我爱唱歌"`（$N=4$）与假设 `"我唱歌了"`（$M=4$）：字符相等取左上角 $D[i-1,j-1]$，不等则取左上（替换）、正上（删除）、正左（插入）三格最小值加 `1`：

| 参考 \ 假设 | `∅` | `我` | `唱` | `歌` | `了` | 回溯步与操作 |
|---|---:|---:|---:|---:|---:|---|
| **`∅`** | **`0`** | `1` | `2` | `3` | `4` | 起点 `(0,0)` |
| **`我`** | `1` | **`0`** | `1` | `2` | `3` | `(1,1)` 匹配 `"我"`（$N_C=1$） |
| **`爱`** | `2` | **`1`** | `1` | `2` | `3` | `(2,1)` 正下走，**删除 `"爱"`**（$N_D=1$） |
| **`唱`** | `3` | `2` | **`1`** | `2` | `3` | `(3,2)` 匹配 `"唱"`（$N_C=2$） |
| **`歌`** | `4` | `3` | `2` | **`1`** | **`2`** | `(4,3)` 匹配 `"歌"` → `(4,4)` **插入 `"了"`**（$N_I=1$） |

核对守恒律：$N_C=3,\ N_S=0,\ N_D=1,\ N_I=1$，满足 $3+0+1=4=N$ 与 $3+0+1=4=M$，总编辑距离 `2`，得 $\mathrm{CER} = (0+1+1)/4 = \mathbf{50.0\%}$。再看 6 词英文句对 `["turn","on","living","room","warm","lights"]` 对 `["turn","off","living","warm","white","lights"]`：$N_C=4$，`on→off` 占 1 次替换，漏 `room` 占 1 次删除，多 `white` 占 1 次插入，守恒 $4+1+1=6=N$，得 $\mathrm{WER} = 3/6 = \mathbf{50.0\%}$。由 $\mathrm{WER} - 1 = (N_I - N_C)/N$ 可见：**错误率没有 `100%` 上限**，只要静音循环幻觉导致插入数 $N_I > N_C$ 就会突破 `100%`（2 词参考后多插 8 词得 `400%`）。汉语按单字切算 **CER**；中英混说按“汉字逐字 + 英文数字按词”切算 **MER**。

判断两套 ASR 相差 `0.3 pp` 是否显著时，**禁用逐句 $t$ 检验**（短长句权重悬殊且零错句严重偏态），改用 **Paired Bootstrap 配对自助法**（同批句子绑定有放回重抽 10,000 轮词数加权 $\Delta\mathrm{WER}$，95% 区间不含 `0` 才算真领先）；整场会议则用 NIST `MAPSSWE`。

多人会议转写中，聚类轨道号与真实身份顺序任意，须先由匈牙利算法在全部 $K!$ 种配对中找最小错词和，即 **cpWER**；若再要求对齐词的时间戳偏差不超容差窗 $\Delta_{\mathrm{tol}}$（如 CHiME-8 取 `5 s`），则得到 **tcpWER**（`E15-04`，轨道互换直算虚高 `72%`，最小置换精确还原真值 `4.0%`）：

$$
\mathrm{cpWER} = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} |R_s|}, \qquad
\mathrm{tcpWER}(\Delta_{\mathrm{tol}}) = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}_{\Delta_{\mathrm{tol}}}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} |R_s|} \tag{15-5}
$$

式中 $K$ 为说话人通道数，$R_s$ 与 $H_{\pi(s)}$ 分别为第 $s$ 位真实说话人与配对预测轨道，$\pi \in \mathfrak{S}_K$ 遍历全部说话人置换映射，$\Delta_{\mathrm{tol}}$ 为允许的时间容差窗。

<a name="sec-15-3-2"></a>

### 15.3.2 事故一复盘：Whisper 归一化五大陷阱与 Sim-12 实验

回到开篇的**事故一**：银行客服语音原话是 `"不要，转五百"`，模型断成了 `"不要转，五百"`——该转的钱被拦了下来，可评测脚本顺手套了 Whisper 文本归一化器，把逗号统统一抹，两句全变成 `"不要转五百"`，竟打出 **`0.00%` 假满分**！

Whisper 英文归一化器在实战中埋着五大雷区：① **ITN 数字货币掩盖**（`"$500"` vs `"five hundred dollars"`）；② **标点断句失明**（如上例）；③ **英文空格正则粘连中英混说汉字**；④ **单边归一化错配**（只洗模型输出、忘洗参考真值）；⑤ **静音循环插入拉爆微平均**。

![图65 Whisper 文本归一化器五大陷阱与中英混读 MER 偏差实测](../figures/fig65_ch13_wer_normalizer_bias.png)

**看懂图 65**：左图 `(a)` 对含 1/33 真错（`Boston → Austin`，真值 `3.03%`）的 5 句英语句对测试：原始未洗高达 `62.5%`，双边同步洗回 **`3.03%`**，一旦误做单边清洗立刻炸出 **`71.9%`**（`+68.8 pp` 幽灵错率）。右图 `(b)` 拆解 `"请打开 Whisper 模型"` 错认成 `"请打开 WavLM 模型"`：空格 WER 把汉字粘成 3 词算成 `33.3%`，纯字符 CER 按字母连罚 6 次算成 `50.0%`，只有标准 **MER**（`1/6`）准确给出 **`16.7%`**。上线评审须锁死双边幂等脚本 $\mathcal{N}(\mathcal{N}(x))=\mathcal{N}(x)$，并同步披露原始与归一化两套读数。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim12_wer_cer_mer_diff.html?embed=1" data-sim-title="Sim-12 真核实验室：中英混说 WER / CER / MER 归一化陷阱真编辑距离 Diff">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-12 真核实验室——中英混说 WER / CER / MER 归一化陷阱与动态规划对齐
      <span class="sim-embed-sub">内置 4 组偏差预设、6 枚幂等归一化开关与单边错配反例开关（sw_asymmetric），一键复现并修复 +68 pp 幽灵 WER</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/sim12_wer_cer_mer_diff.html">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-15-3-3"></a>

### 15.3.3 事故二复盘：直角三角形 `3-4-5` 10 秒看穿 `SIM-r` 染色反超

为什么一款有损编解码器能在 `SIM-r` 上反超高保真冠军？不用啃高维超球面，画一个初中**直角三角形 `3-4-5`**，10 秒就彻底明白：

- **正北方向（竖边长 `4`）**代表真实说话人音色 $\mathbf{u}_s$；
- **正东方向（横边长 `3`）**代表编解码器强加的“电子味”染色 $\mathbf{c}$；
- **斜边（长 $\sqrt{4^2+3^2} = 5$）**就是带染色的生成语音向量。

现在算两种相似度：① 拿斜边和正北的**原始真人参考**比（**`SIM-o`**），余弦值等于邻边比斜边：**`4 / 5 = 0.80`**，老老实实扣掉了染色失真；② 如果你把真人参考也塞进同一个有损编解码器重建一遍再比（**`SIM-r`**），参考向量也被掰斜到了同一条 `3-4-5` 斜边上！两条重合斜边夹角为 `0°`，余弦值瞬间虚飙成 **`5 / 5 = 1.00`**！

放进带新句内容分量 $\eta \mathbf{v}_1$ 的三维正交模型里，就能精准写出 `SIM-o` 与 `SIM-r`（`E15-06`，完整声码器共偏有理化证明已收入[附录 C §23.3.2](23_appendix-advanced-math.md#sec-23-3-2)）：

$$
\mathrm{SIM\text{-}o} = \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{ref}} = \frac{\gamma}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathrm{SIM\text{-}r} = \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{resyn}} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}} \tag{15-6, 15-7}
$$

式中 $\mathbf{e}_{\mathrm{ref}}, \mathbf{e}_{\mathrm{resyn}}, \mathbf{e}_{\mathrm{gen}}$ 分别为原始参考、重编码参考与生成语音的单位声纹向量，$\alpha, \gamma$ 为真实音色分量权重，$\eta$ 为新句内容权重，$\beta_{\mathrm{col}}$ 为编解码染色强度。看分子多出的共同染色平方项 **$+\beta_{\mathrm{col}}^2$**：哪怕真实音色彻底归零（$\alpha,\gamma\to 0$），`SIM-o` 忠实归零报警，而 `SIM-r` 仅靠共同电子味就能刷到 **`0.78`**！在 `E15-06` 里，高保真 A 的 `SIM-o = 0.79` 完胜强染色 B 的 `0.60`，一换成 `SIM-r`，B 立刻凭借 `+0.26` 染色红利飙至 **`0.86`** 反超 A（`0.79`）。**铁律：跨模型与跨编解码器对比只认 `SIM-o`，`SIM-r` 仅限同一编解码器内部消融**。

![图 15-SVG SIM-o 与 SIM-r 超球面染色反超几何对比](../figures/svg/svg_ch15_sim_sphere_bias.svg)

![图66 音频评测三大红线：跨面板 MOS 漂移、UTMOS 过优化秩反转（7 点 vs. 8 点）与 SIM-r 染色反转](../figures/fig66_ch13_proxy_vs_human_mos.png)

**看懂图 15-SVG 与图 66**：图 15-SVG 直观画出了参考向量被染色轴 $\mathbf{c}$ 掰弯后与有损生成向量夹角骤缩的几何真相；图 66 三联板把跨面板 MOS 虚差（`+0.83`）、高保真区 UTMOS 秩反转（Top-4 跌至 $\rho=-1.00$）与 `SIM-r` 反超钉在同一页证据墙上。

<a name="sec-15-3-4"></a>

### 15.3.4 全栈客观指标刻度尺与重复通过率 $\mathrm{pass}^k$

| 指标族 | 代表指标与方向 | 工程体感刻度尺 | 适用场景与核心盲区 |
|---|---|---|---|
| **全参考信号级** | SI-SDR（$\uparrow$）、PESQ-WB（$\uparrow$）、STOI（$\uparrow$） | `PESQ > 3.2` 清晰、`STOI > 0.90` 可懂、`SI-SDR > 20 dB` 透明 | 编解码与降噪；生成式相位重写令原始 SI-SDR 失效 |
| **无参考感知打分** | UTMOS/v2、DNSMOS、Audiobox-Aesthetics（均 $\uparrow$） | `UTMOS > 4.1` 进反转警戒区；`Audiobox > 7.5` 偏优 | 初筛排序；近真人区必须配真人盲听 |
| **分布与同步指标** | `fadtk` $\mathrm{FAD}_\infty$（$\downarrow$）、CLAP（$\uparrow$）、TTSDS2（$\uparrow$）、DeSync（$\downarrow$） | `DeSync < 0.4 s` 音画紧锁；$\mathrm{FAD}_\infty$ 须查拟合区间 | 音效音乐逼真度与同步；CLAP 缺事件顺序感知 |
| **全双工与智能体** | TOR/FIR（$\downarrow$）、止语延迟（$\downarrow$）、$\mathrm{pass}^k$（$\uparrow$） | 单次 `0.8` 时 4 次全通仅 `0.41`；必报 p50 + p95/p99 | 实时对话与工具调用；区分独立通话与同通话话轮 |

按 $\tau$-bench 定义，同一任务独立完整执行 $k$ 次全部成功才记通过（`E15-08`）：

$$
\mathrm{pass}^k = p^k \tag{15-8}
$$

其中 $p \in [0,1]$ 为单次独立通话成功率。多任务汇总时须**先逐任务乘方再平均**（$N^{-1}\sum_i p_i^k$），不可先均值再乘方（一胜一负两任务真实 $\mathrm{pass}^4 = 0.50$，先平均再乘方会误压成 `0.06`）。

---

<a name="sec-15-4"></a>

## 15.4 榜单取证示范与三维统一帕累托坐标系

动态榜单和云端商业报价每季度都在洗牌，正文不堆砌会迅速过时的 6 赛道切片和价目表——**其余 6 赛道完整动态榜单、七项已饱和老基线与最新商业 API 价目已统一迁至课程站 [`ecosystem.html#tab-sota`](../site/ecosystem.html#tab-sota) 与 [`HB-06 §2.1`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-1)**。本节只做两件不过期的事：先拿 **Open ASR** 做一套完整的榜单取证示范，再建立贯穿全书六大范式 A–F 的**“听感 × 语义 × 交互延迟”三维统一帕累托坐标系**。

<a name="sec-15-4-1"></a>

### 15.4.1 榜单取证示范：四步拆解 Open ASR 经典 8 集 vs 2026 `URGENT24` 9 集

Hugging Face Open ASR Leaderboard 存在三套**不可混排**的版本：经典 8 集（`arXiv:2510.06961`，单卡 A100）、2026-06 去 TED-LIUM 7 集，以及 2026-12 修订 9 集（纳入强噪 `URGENT24` 与 2 个私有集，单卡 H200 测速仅计 7 个公开集）。拿 5 款代表支柱演示怎么读表防骗：

| 现役 ASR 支柱（规模） | 经典 8 集（$\downarrow$） | 2026 9 集（$\downarrow$） | `URGENT24`（$\downarrow$） | RTFx（$\uparrow$，标明硬件） | 许可与定位 |
|---|---:|---:|---:|---:|---|
| **Cohere Transcribe 2**（2.0B / Nano） | N/A | **`4.97`** / `5.77` | **`6.77`** / `9.82` | H200 `8,718` / **`20,472`** | Apache-2.0；抗噪前沿 |
| **Qwen3-ASR-1.7B**（AuT+LLM） | N/A | `6.15` | `9.93` | H200 `836` | Apache-2.0；30 语 + 22 方言 |
| **Granite 5.0 TurboCTC**（470M） | N/A | `7.41` | `11.79` | H100 `13,715` / H200 `21,435` | Apache-2.0；非自回归超快吞吐 |
| **Parakeet-TDT-0.6B**（v2 / v3） | `6.05` / `6.32` | N/A / `6.95` | N/A / `11.50` | A100 `3,386` / H200 v3 `14,320` | CC-BY-4.0；经典 8 集速度前沿 |
| **Whisper-large-v3**（1.55B 基线） | `7.44` | `8.24` | `13.73` | A100 `145.5` / H200 `471` | MIT；99 语跨版锚定基线 |

**四步取证法（适用于任何音频榜单）**：① **先盯跨版锚点**：同一款 `Whisper-large-v3` 从 8 集 `7.44%` 涨到 9 集 `8.24%`（`+0.80 pp`），证明跨列不可直接相减；② **死守 `N/A` 隔离**：缺同口径读数的模型只在有共同读数的列内对比（如 9 集内比 Cohere、Qwen3 与 Whisper）；③ **核对硬件与批规模**：A100 经典 8 集前沿是 `Canary-Qwen-2.5B`（`5.63%`）与 `Parakeet v2`（`6.05%`），不能把 H100 批 128 测速直接拿去压 A100 单批；④ **中文与前沿任务换专用集**：中文看 `FireRedASR2S` / `Qwen3-ASR`（AISHELL-2 / SpeechIO），音频推理、全双工、零样本 TTS、编解码、音视频与音乐防伪全赛道动态榜请直达 [`ecosystem.html#tab-sota`](../site/ecosystem.html#tab-sota)。

> **Case-07 · 6 大标杆评测集真实样题 × 自动裁判防骗卡片**
>
> 下表为全书六大赛道各配一条实存音频探针与对应自动裁判防骗红线，上线验收前可直接拉取同源样本逐项实听核验：
>
> | 标杆评测集与赛道 | 真实样题描述与实存音频探针 | 自动裁判主指标与防骗红线 |
> |---|---|---|
> | **1. Open ASR / AISHELL-2（转写）** | 3.2 s 咖啡馆自然中文朗读：[`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) | 原始 + 双边幂等归一化 WER/MER 与 Paired Bootstrap；防标点抹除假 `0%` |
> | **2. Seed-TTS-Eval / CV3-Eval（克隆 TTS）** | 纯净中文女声参考母源：[`zh_female_clean.wav`](../assets/audio/real_voice/downloaded/zh_female_clean.wav) | 跨模型只认 **`SIM-o`** + 同面板 CMOS；禁用 `SIM-r` 染色跨栈排榜 |
> | **3. DEAF / MMAU-Pro（副语言理解）** | 字面褒义配反讽语调样本：[`sarcasm_zh_ironic.wav`](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav) | 强制双序互换 AudioJudge + 音频置零消融；防 `84%` 文本劫持与 `52%` 换序翻转 |
> | **4. Full-Duplex-Bench v2/v3（全双工）** | 双声道实时打断礼让样题：[`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav) | 核查抢话接管率 TOR、止语延迟与帧移 $\mathrm{RTF}_{\mathrm{hop}}$；防除滑窗总长低报 `4×` |
> | **5. 静音幻觉 + 声景理解（CHiME / AudioCaps）** | 静音复读触发源 [`ch05_silence_halluc_trigger.wav`](../codes/chapters/ch05/audio/ch05_silence_halluc_trigger.wav) 与警报叠人声 [`ch07_scene_alarm_plus_voice.wav`](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav) | 紧盯插入数 $N_I$ 突破 `100%` 上界与非语音事件忠实度，不靠单一微平均遮掩 |
> | **6. ASVspoof 5 / PartialSpoof（防伪定位）** | `1.06–1.50 s` 局部拼接篡改样题：[`ch17_partial_spoof_spliced.wav`](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav) | 锁死固定阈值 `Seg-F1@0.5` 与串联 `min-tDCF`；防浮动 EER 掩盖跨域定位归零 |

![图67 2026-12 跨任务 SOTA 帕累托前沿全景图（四图自然递增坐标：(a) ↘右下、(b) ↗右上、(c) ↙左下、(d) ↖左上更优）](../figures/fig67_ch13_sota_pareto_2026_12.png)

**看懂图 67**：四张子图均保留自然递增坐标轴（零反向轴），因此各图帕累托更优角标方向不同——`(a)` ASR 速度–错率 **↘右下更优**、`(b)` 理解–推理 **↗右上更优**、`(c)` TTS 中英双语错率 **↙左下更优**、`(d)` 编解码码率–质量 **↖左上更优**，读图时务必先核对角标方向。左下方 `(c)` 中领先模型在洁净朗读上已低于星标真人转写错率，说明单看清晰度早已饱和，真正拉开差距的在下面这座三维坐标系里。

<a name="sec-15-4-2"></a>

### 15.4.2 听感 × 语义 × 交互延迟：六大范式 A–F 三维统一帕累托坐标系

选架构时最常犯的错，是拿一把单轴尺子给所有全模态模型排队——结果拿 ASR/知识问答一考，级联管线拿第一；拿抢话速度一考，同步全双工拿第一；拿播客音质一考，连续潜空间扩散拿第一。其实[第 1 章 §1.3](01_problem-definition.md#sec-1-3)推导出的**六大范式（范式 A～F）**根本不在同一条直线上竞争，而是占据着同一座**三维统一帕累托坐标系**的不同角点：

- **X 轴 · 听感与副语言保真（Acoustic Fidelity）**：同面板盲听 CMOS、`SIM-o` 音色忠实度、高频齿擦音与情感/呼吸/环境声保留度；
- **Y 轴 · 语义智力与复杂工具执行（Semantic & Task Intelligence）**：跨模态问答、长链推理零“语音税”、多轮记忆与工具精确填参率 $\mathrm{pass}^k$；
- **Z 轴 · 交互与流式实时延迟（Interactive Latency）**：帧移归一化 $\mathrm{RTF}_{\mathrm{hop}}$、首包 `TTFA`、打断止语延迟及 L0–L2 全双工自然度。

```text
          Y 轴：语义智力与零语音税 (高)
          ^
          |   [A] 级联管线（顶配文本智力，但丢韵律、慢首包 700-1500ms）
          |   [B] 编码器+适配器（高语义 + 原生听感理解，唯独不会开口）
          |
          |              ★ [E] Thinker-Talker 双脑（三维均衡主力：零语音税 + 210-250ms + L1/L2-TDM）
          |
          +------------------------------------------------> X 轴：听感与副语言保真 (高)
         /         [C] 单流交错 AR（折中简单，低码率单码本略损音质）   [F] 连续潜块 / 扩散流
        /                                                           （顶配听感与局部编辑，多步拉高延迟）
       v           [D] 多流/时间-深度分层 AR（极速 160-250ms 全双工 L2，刚性时钟略损深思）
    Z 轴：实时交互敏捷度 (快)
```

把六大范式 A–F 落进同一三维帕累托前沿，每一种范式的非支配位置与唯一短板一目了然：

| 范式（第 1 章锚定） | 代表系统 | X · 听感保真 | Y · 语义智力 | Z · 交互延迟 | 三维帕累托角点定位与主短板 |
|---|---|---|---|---|---|
| **范式 A · 级联管线** | `ASR + LLM + TTS` | 中（转写丢语气） | **顶（零语音税）** | 慢（`700–1,500 ms`） | 强审计合规与复杂工具填参首选；两道文本窄门抹杀韵律 |
| **范式 B · 编码器+适配器** | `Qwen2-Audio / AF3 / Voxtral` | 高（原生听觉） | **高（理解推理）** | 仅理解无发声 | 纯音频理解、检索与质检最优；不能直接开口对话 |
| **范式 C · 单流离散 AR** | `GLM-4-Voice / Step-Audio` | 中（单码本限） | 中高（需文本回放） | 中（`300–800 ms`） | 单主干极简原生发声；低码率音色较粗且全参联训易有语音税 |
| **范式 D · 多流/时间-深度** | `Moshi / PersonaPlex-7B` | 高（8-RVQ） | 中（刚性时钟） | **极快（`160–250 ms` L2）** | 电话级极速抢话与原生全双工前沿；锁步发声难停下来深思 |
| **范式 E · Thinker–Talker** | `Qwen3/3.5-Omni / MiniCPM-o 4.5` | **高（直连旁路）** | **顶（脑嘴分离）** | **快（`210–250 ms`）** | 工业三维均衡主力（云端高并发 + 端侧 `<12 GiB`）；双脑状态回写复杂 |
| **范式 F · 连续潜块/扩散** | `CALM / VibeVoice / MaskGCT` | **顶（零离散量化）** | 中（偏生成编辑） | 中慢（多步去噪） | 播客级音质与无缝局部改词前沿；需少步蒸馏（§14.4）才能实时 |

**这座三维坐标系的选型核心结论**：六大范式互相**不被支配**——没有哪一个模型在三个轴上同时拿第一。先按业务划出不可妥协的硬红线，再直接对号入座对应三维角点：

| 业务需求画像 | 锁死的第一维红线 | 首选范式角点 | 关键权衡与配套手段 |
|---|---|---|---|
| **金融/政务合规外呼与复杂查库** | Y 轴精确填参 + 完整审计日志 | **范式 A（级联）** 或 **范式 E（双脑）** | 容忍稍高首包换取零语音税与文本可审 |
| **电话级实时陪聊与极速打断** | Z 轴 `< 250 ms` 首包 + L2 全双工 | **范式 D（多流）** 或 **范式 E（双脑）** | 复杂工具调用交由异步后台代理协同 |
| **高保真有声书、播客与局部改词** | X 轴顶配听感 + 零量化失真 | **范式 F（连续潜块 / 扩散）** | 借助第 14 章 `2–4 NFE` 少步蒸馏补足速度 |
| **全天候音视频质检与情绪分析** | X 原生听感 + Y 跨模态理解 | **范式 B（编码器 + 适配器）** | 无需发声头，省去 Talker 与声码器算力 |

---

<a name="sec-15-5"></a>

## 15.5 事故三复盘：开源四层许可证一票否决审计

<a name="sec-15-5-1"></a>

### 15.5.1 四层一票否决风险模型与商用扫雷

回到**事故三**：买了一台允许商用的 MIT 烤面包机（**L1 代码许可**），但烤面包用的却是写明“禁止商用”的 NC 面粉（**L3 训练语料遗传许可**），再配上一枚限指定超市使用的包装盒（**L4 依赖与框架锁定**），这只面包照样不准上架。任意组件在代码、权重、数据、依赖四层中只要有一格亮红灯，整条语音栈即拒签（Fail-Closed，缺证即判阻断，`E15-10`、`E15-11`）：

$$
R_{\mathrm{sys}} = \max_{m \in \{1,\dots,M\}} \; \max_{l \in \{\mathrm{code},\,\mathrm{weight},\,\mathrm{data},\,\mathrm{dep}\}} r_{m,l}(\mathcal{P}) \tag{15-9}
$$

式中 $r_{m,l}(\mathcal{P}) \in \{0:\mathrm{PASS},\; 1:\mathrm{WARN},\; 2:\mathrm{BLOCK}\}$ 随部署策略 $\mathcal{P}$（商用/学术、云/端、年营收、框架）动态变化。拿一条典型商用客服栈做 10 秒扫雷：`F5-TTS`（L1 为 MIT，但 L2/L3 沾原版 `Emilia` NC 判 `2`）+ `LiveKit Turn-Det`（L2/L4 限框架判 `2`）导致全栈 $R_{\mathrm{sys}} = 2$（拒签）；把两者分别换成 `Qwen3-TTS-12Hz`（Apache-2.0）与 `smart-turn-v3 + silero-vad`（BSD/MIT）后四层全零，全栈放行。

| 审计层级 | 核心审查动作 | 高发雷区案例 | 洁净商用替代 |
|---|---|---|---|
| **L1 代码层** | 核查根 `LICENSE` 与传染性著佐权（GPL/AGPL） | `unsloth Studio`（AGPL）、`Seed-VC`（GPL）、`TEN-VAD`（禁端侧与反竞业） | 纯 Apache-2.0 / MIT 仓；端侧 VAD 选 `silero-vad` / `FireRedVAD` |
| **L2 权重层** | 逐个 checkpoint 查 Model Card，勿以大模型推小模型 | `Qwen2.5-Omni-3B`（NC vs 7B）、`Voxtral-4B-TTS`（NC）、`Fish S2-Pro`（Research NC） | 全权重 Apache-2.0 / CC-BY-4.0（`Qwen3-Omni`、`Qwen3-TTS`、`CosyVoice 3`） |
| **L3 数据遗传层** | 追查论文数据表与上游 VAE 预训练语料 | 原版 `Emilia` NC（`F5-TTS / X-Codec 2.0`）、`WavCaps` BBC NC、`WHAM!` NC | 隔离清洗的 `Emilia-YODAS`（CC-BY-4.0）或全洁净语料模型 |
| **L4 依赖与门槛层** | 扫 `requirements.txt` 隐藏权重、营收/地域上限 | `LivePortrait`（内嵌 `InsightFace` NC）、`DiffRhythm 2`（`MuQ-MuLan` NC）、`LTX-2.5`（`<10M USD`） | 替换非商插件（如 MediaPipe）；在 CI 写入营收与地域红线门禁 |

<a name="sec-15-5-2"></a>

### 15.5.2 三项易误判的洁净案例与 268 仓全量审计

法务审查同样要避免“错杀无辜”——三项常被误以为非商用的主流组件经一手核验均商用洁净（评测总门禁见 [`HB-06 §1 · ARCH-43`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-1)，纠偏明细查 [`HB-06 §3.2`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-2)）：① `NVIDIA Streaming Sortformer v2 / v2.1` 与 `Canary-Qwen-2.5B` 为 CC-BY-4.0 / NVIDIA Open Model License（仅旧离线 `v1` 为 NC）；② `pyannote 3.1 / community-1`（MIT）与 `Kyutai Pocket-TTS`（CC-BY-4.0）的 HF 门控仅作合规登记，不等同非商；③ 隔离清洗后的 `Emilia-YODAS` 为 CC-BY-4.0，`XY-Tokenizer` 官方 README 与模型卡已确认 Apache-2.0。

同时区分三类条款：`GPL-3.0` 允许商用但分发客户端/衍生权重须同协议开源，`AGPL-3.0` 将开源义务扩至 SaaS 网络服务，而 `NC` 直接禁止商业变现。完整 `L01–L29` 逐仓台账与四层合规门禁归档于 [`ecosystem.html#tab-license`](../site/ecosystem.html#tab-license) 与 [`HB-06 §3.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3)，正文嵌入动态前 5 条切片：

<!-- ECOSYSTEM_SLICE: ch15 max=5 -->

![图68 开源音频栈四层许可合规风险矩阵与 268 仓审计分布](../figures/fig68_ch13_license_4layer_risk.png)

**看懂图 68**：左图 `(a)` 直观展示单层命中即整行阻断的一票否决效果；右图 `(b)` 汇总全书锁定的 **`268` 个上游仓**——`201` 个默认可拉取（197 宽松 + 4 弱著佐权）与 `67` 个显式授权隔离（65 非商 + 2 强著佐权）。

---

<a name="sec-15-6"></a>

## 15.6 硬约束帕累托选型树与四大场景验收

<a name="sec-15-6-1"></a>

### 15.6.1 两步拍板法：硬约束闸门 → 多目标非支配前沿

用“精度 40% + 延迟 30% + 成本 30%”做线性加权打分有两大硬伤：一是允许高分掩盖致命短板（比如超内存直接闪退或法务拒签），二是会漏掉非凸凹槽里的优秀折中点（正权直线永远只切外凸顶点）。规范选型必须严格走两步（`E15-12`、`E15-13`）：先把每条硬红线写成 $g_r(x) \le 0$ 一票否决筛出可行集 $\mathcal{F}$；再在 $\mathcal{F}$ 里删去所有被对手全面压制（分量支配 $x \prec y$）的劣势方案，留下与量纲无关的非支配帕累托前沿 $\mathcal{P}^*$（缺失同口径读数的候选隔离进 `pending`，不臆填估值）：

$$
\mathcal{F} = \bigl\{\,x \in \mathcal{C} \;\big|\; g_r(x) \le 0,\ r = 1, \dots, R\,\bigr\}, \qquad
\mathcal{P}^* = \mathrm{NonDominated}\!\left(\mathcal{F},\, \mathbf{f}\right) \tag{15-10}
$$

式中 $\mathcal{C}$ 为全部候选方案集，$g_r(x)\le 0$ 为第 $r$ 条硬约束红线，$\mathcal{F}$ 为可行集，$\mathbf{f}$ 为极小化目标向量，$\mathcal{P}^*$ 为非支配帕累托前沿。用 4 候选会议转写演练验证两步淘汰：`GPT-4o-Transcribe` 违背本地私有化在第 1 步淘汰；`Qwen3-ASR-1.7B` 缺同口径 8 集读数隔离入 `pending`；`Whisper-large-v3`（`7.44%`, `145.5×`）被 `Parakeet-TDT-0.6B v2`（`6.05%`, `3,386×`）在错率与速度两维同时压制而淘汰，最终 `Parakeet v2` 与 `Canary-Qwen-2.5B` 组成帕累托前沿。

![图129 语音与全模态开源系统选型决策树（硬约束过滤 → Yes/No 分支拍板）](../figures/fig129_concept_selection_decision_tree.png)

**看懂图 129**：顶栏深灰闸门先用四层许可、时延、内存与预算一票否决淘汰不合格候选；左侧实时全双工按端侧内存（`< 8 GiB`）与云端月呼量（约 `30 万分/月` 盈亏平衡线）分流；右侧离线/单任务则按商用闸门落位到洁净的 TTS 与 ASR 栈。

<a name="sec-15-6-2"></a>

### 15.6.2 四大真实场景验收（含 `MiniCPM-o 4.5` 双口径内存核对）

云端各梯队实时语音 API 的最新单分钟报价与自建 H100 盈亏平衡测算（含 MLOps 固定成本）归口于[第 10 章 §10.4](10_voice-agent-engineering.md#sec-10-4)及动态看板 [`ecosystem.html#tab-pricing`](../site/ecosystem.html#tab-pricing)。此处直接用 `E15-12`、`E15-13` 求解器对照四大真实落地场景的硬约束门禁与帕累托胜出栈：

| 真实落地场景 | 不可妥协硬约束 | 闸门淘汰 / 被支配项 | 帕累托胜出栈 $\mathcal{P}^*$ | 不可省略验收动作 |
|---|---|---|---|---|
| **A. 低延迟商业客服**（`E15-12` S1） | 商用合规、TTFA $\le 400\ \mathrm{ms}$、单分成本 $\le 0.08\ \mathrm{USD}$、任务 $\ge 70\%$ | 淘汰高价 API、PSTN 级联、NC `Freeze-Omni` | **`gemini-live-1`** / **`gpt-live-1.2`** / **自建 FP8 `vLLM-Omni`** | FDB v3 + $\tau^3$-Voice + JSON 校验 + 双序裁判 |
| **B. 离线手机端侧**（`E15-12` S2） | 商用合规、纯离线、活跃内存 $\le 3.0\ \mathrm{GiB}$、单块 $\le 100\ \mathrm{ms}$ | 淘汰云端、NC `Qwen2.5-3B` 与 `MiniCPM-o 4.5`（见下方双口径注） | **`Sherpa(Parakeet+Kokoro)`** / **`Gemma 3n E2B`** / **`Gemma 4 Edge INT4`** | 手机热节流压测 + `T-Mimi` 末层 FP32 核查 |
| **C. 商用多语配音 TTS**（`E15-13` S3） | 零 Emilia NC、EN $\le 2.2\%$、ZH $\le 1.3\%$ | 淘汰 NC `F5-TTS`/`Voxtral-4B-TTS`、`CosyVoice 2` | **`Qwen3-TTS-12Hz-1.7B`**（101 ms）/ **`CosyVoice 3`** | 同面板 CMOS + `SIM-o` + 抗重编码水印核验 |
| **D. 企业会议转写**（`E15-13` S4） | 本地私有、合规、8 集 WER $\le 7.5\%$ | 排除云端与非商；`Qwen3-ASR` 缺 8 集待测；`Whisper` 被支配 | **`Canary-Qwen-2.5B`** / **`Parakeet-TDT v2`**（配 `pyannote` MIT） | 同条件测速 + `cpWER / tcpWER` + 中英 `MER` |

> **跨章内存口径显式对齐（`MiniCPM-o 4.5`）**：表内场景 B 淘汰 `MiniCPM-o 4.5`（9B），是因为它在严格 `<= 3.0 GiB` 的低配手机线之外。全书跨章涉及该模型内存时严格区分两套口径：**`6.5 GiB`** 指 4-bit 量化后的**纯权重静态体积**（含多模态编码器与声学模块）；而加上双脑多模态 KV 缓存与滑窗运行缓冲后，**运行态总内存约为 `10–12 GiB`**（与[第 9 章 §9.3.4](09_full-duplex-dialogue.md#sec-9-3-4)的 `<12 GiB` 端侧红线及[第 14 章 §14.1.3](14_streaming-serving-edge.md#sec-14-1-3)的 `9.7 GiB` 9B 单路总账完全一致）。它属于笔记本、高配桌面或 16 GiB 旗舰终端标杆，而非 3 GiB 入门手机档位。

<a name="sec-15-6-3"></a>

### 15.6.3 六类系统上线前最小必测清单

| 待交付系统类型 | 最小必跑基准栈 | 核心自动指标 | 不可省略的人工与合规签收 |
|---|---|---|---|
| **ASR 语音识别** | Open ASR 9 集（含 `URGENT24`）+ FLEURS + CHiME-8 + 中文集 | 原始/双边归一化 WER/CER/MER、`cpWER/tcpWER`、RTFx | 金融/医疗 ITN 抽检 + 静音循环核查 |
| **零样本 / 表现力 TTS** | Seed-TTS-Eval + `CV3-Eval` + EmergentTTS + TTSDS2 | WER/CER、**`SIM-o`**、TTSDS2、Audiobox | 同面板盲听 **CMOS** + 四层许可 + 水印合规 |
| **音频理解推理 LALM** | MMAU-Pro + MMAR + SpeechR + AcousticBench + DEAF | 多跳准确率、幻觉 F1、声学忠实度 | 纯文本消融 + 量化情感与声调探针 |
| **实时全双工 Agent** | FDB v2/v3 + $\tau^3$-Voice + ProactiveAudioBench + Cekura | TOR、p50/p95 `TTFA`、$\mathrm{pass}^k$ | 双序互换裁判 + 盲测竞技场核验 |
| **全模态与长音频** | WorldSense + Daily-Omni + Video-MME + VoiceGiraffe | 模态消融准确率、小时级检索与多轮记忆 | 显式标明 `w/ audio`，禁混 `w/ sub` |
| **音乐 / 拟音 / 增强 / 防伪** | AudioCaps + WildSongBench + URGENT 2026 + ASVspoof 5 | `fadtk` $\mathrm{FAD}_\infty$、DeSync、SAJ、min-tDCF | **MUSHRA**（含隐藏参考与低通锚点）+ 三隔离审查 |

> **工程路线进阶入口**：学完第 15 章即具备评测与选型验收闭环能力，可进入实战研究手册综合工坊 [**`HB-07 §1`**](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#sec-1) 落地端到端语音智能体。

---

<a name="sec-15-7"></a>

## 15.7 `[★★ 进阶选读]` 盲测样本量、UTMOS 反转与减偏 $\mathrm{FAD}_\infty$

<a name="sec-15-7-1"></a>

### 15.7.1 事故五复盘：丢硬币法则 1 句算清盲测样本量与 Bradley–Terry Elo

回到开篇的**事故五**：为什么 600 场盲测领先 `16` 个 Elo 分根本不能宣布登顶？用**丢硬币经验法则**一句话就能算穿——**两款实力相近的模型直面对决就像抛一枚略微偏心的硬币，胜率抽样标准误为 $0.5/\sqrt{n}$；换算成 400 分制 Elo，95% 置信区间半宽约为 $681/\sqrt{n}$ 分——想可靠分辨 `20` Elo 差距（约 `3%` 胜率差）至少要约 `1,160` 场直接投票，分辨 `10` Elo 差距要翻四倍到约 `4,640` 场！**

现代盲听竞技场（`TTS-Arena-V2`、`Voice Arena`、`Speech Agent Arena`）放弃会随录入顺序漂移的在线动态 Elo，改用顺序无关的 **Bradley–Terry 极大似然估计**（图拉普拉斯海森阵、秩一锚定与费雪信息完整推导已收入卷二进阶数学库[附录 C §23.3.3](23_appendix-advanced-math.md#sec-23-3-3)），以 $400/\ln 10 \approx 173.7$ 换算为 400 分制 Elo，并经非参数自助法掐掉首尾各 `2.5%` 给出 95% 置信区间（`E15-14`）：

$$
\begin{aligned}
P(i \succ j) &= \sigma(\beta_i - \beta_j) = \frac{1}{1 + \exp\!\big(-(\beta_i - \beta_j)\big)} = \frac{1}{1 + 10^{(R_j - R_i)/400}}, \\
R_i &= R_0 + \frac{400}{\ln 10}\left(\beta_i - \frac{1}{M}\sum_{k=1}^{M}\beta_k\right), \qquad
\mathrm{CI}_{1-\alpha}(R_i) = \Big[Q_{\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right),\; Q_{1-\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right)\Big]
\end{aligned} \tag{15-11, 15-12, 15-15}
$$

式中 $P(i\succ j)$ 为模型 $i$ 胜过 $j$ 的理论胜率，$\beta_i$ 为隐含对数实力，$R_i$ 为锚定在海平面 $R_0 = 1000$ 的 400 分制 Elo 评分，$Q_{\alpha/2}$ 与 $Q_{1-\alpha/2}$ 为 $B$ 轮自助法重抽样本 $\hat{R}_i^{(b)}$ 掐头去尾后的分位数边界（95% 区间取 $\alpha=0.05$）。40 场手算验证直觉：A 胜 30 场、B 胜 10 场（胜率 `0.75`），实力差 $\Delta\beta = \ln 3 \approx 1.10$，乘 `173.7` 得 Elo 差 **`190.9` 分**（基准 `1000` 下为 `1095` 对 `905`）。而在 `E15-14` 的 6 模型 600 场盲测里，自助法 95% 区间宽达 `85～93` 分，第 2 名（`1068`）与第 3 名（`1052`）大幅重叠，毫无统计显著性。

<a name="sec-15-7-2"></a>

### 15.7.2 近真人区 UTMOS 秩反转（`E15-15`）

在 MOS `2.45～4.65` 的 8 个系统上，UTMOS 全局 Spearman 相关 `0.76`，多维 `TTSDS2` 达 `0.98`。但只看近真人 Top-4（`MOS > 4.0`），UTMOS 偏爱过平滑“播音机”而把含自然气声的真人参考压到末尾，排名彻底倒挂（$\rho_S = \mathbf{-1.00}$），`TTSDS2` 则稳守 **`+1.00`**：

| 真人盲听排名 | 系统类型 | 真人 MOS（$\uparrow$） | UTMOS 代理分（误判排名） | `TTSDS2` 排名 |
|---:|---|---:|---|---:|
| **`#1`** | 真人自然参考（含气声韵律） | **`4.65`** | `4.18`（误判为 **`#4`**） | **`#1`** |
| **`#2`** | 强表现力合成系统 | `4.48` | `4.24`（误判为 `#3`） | `#2` |
| **`#3`** | 均衡流式合成系统 | `4.28` | `4.29`（误判为 `#2`） | `#3` |
| **`#4`** | 过平滑单调“播音机” | `4.06` | **`4.38`**（误判为 **`#1`**） | `#4` |

<a name="sec-15-7-3"></a>

### 15.7.3 事故四复盘：小样本 FAD 抽样抖动税与减偏 $\mathrm{FAD}_\infty$（`E15-16`）

回到**事故四**：Fréchet 音频距离（FAD）把真实集与生成集的嵌入近似成两团高维高斯云，度量两者间的 2-Wasserstein 距离平方：

$$
\mathrm{FAD} = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2\!\left(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g\right)^{1/2}\right) \tag{15-16}
$$

式中 $\boldsymbol{\mu}_r,\boldsymbol{\mu}_g$ 与 $\boldsymbol{\Sigma}_r,\boldsymbol{\Sigma}_g$ 分别为参考集与生成集在嵌入空间的样本均值向量与协方差矩阵，$\operatorname{Tr}(\cdot)$ 为矩阵迹。为什么只抽 40 条样本就会把距离顶高超 `200%`？想一个一维玩具：即使真实集和生成集完全同分布 $\mathcal{N}(0, 1)$（真值距离为 `0`），只抽 4 个点 `[+1.2, -0.4, +0.8, +0.4]`，样本均值也会随机飘到 `+0.50`，光均值平方差就凭空多出 `+0.25` 假距离！这笔按 $1/n$ 衰减的虚假增量就是“抽样抖动税”。参照 `fadtk`（`2311.01616`），在多档样本量上对 $1/n$ 做线性拟合、读取 $n \to \infty$ 截距，即可剥离小样本正偏（秩亏时对对称相似阵截断负特征值防虚数，详见[附录 C §23.3.1](23_appendix-advanced-math.md#sec-23-3-1)）：

$$
\widehat{\mathrm{FAD}}(n) \approx \mathrm{FAD}_\infty + \frac{c}{n} \tag{15-17}
$$

式中 $n$ 为抽样量，$\widehat{\mathrm{FAD}}(n)$ 为有限样本朴素估计，$\mathrm{FAD}_\infty$ 为外推无偏截距，斜率 $c > 0$ 刻画小样本抽样抖动税。

在 `E15-16` 12 维实验（解析真值 **`1.25`**）中，$n=40$ 朴素 FAD 虚高达 **`3.93`**（正偏 `+214%`），哪怕 $n=800$ 仍偏高到 `1.46`；经 $1/n$ 线性外推（$R^2 = 0.998$）后 $\mathrm{FAD}_\infty = \mathbf{1.31}$，直接把绝对误差压掉 **`98%`**。

![图160 Bradley-Terry Elo 95% 自助法置信区间重叠判定与有限样本 FAD(n) 按 1/n 线性外推至 FAD_∞](../figures/fig160_ch14_bt_elo_ci_fad_inf.png)

**看懂图 160**：左图 `(a)` 一眼看穿区间重叠的伪领先；右图 `(b)` 用一条高拟合直线把 $n=40$ 的小样本虚高拉回真值附近。两图共同立下一条统计底线：**有限样本下不带置信区间或外推拟合域的点估计，一律不能当作模型突破的证据**。

<a id="omni-mini-9b"></a>

> **Omni-Mini 零 GPU 贯通站 9b / 9（收官 · 双边归一化 WER/MER 与四层许可签收）**
> 承接[站 9a](14_streaming-serving-edge.md#omni-mini-9a)，用纯 NumPy 完成双边一致编辑距离核验与四层商用许可一票否决签收（代码包 `ch14`）：
>
> - **一键核验**：`.venv/bin/python -m codes.chapters.ch14.chapter14_experiments --exercise E15-01` 与 `--exercise E15-10`；
> - **动手填空**：补全 `codes/chapters/ch14/student/stubs.py` 的 `todo_e14_01_levenshtein_wer_cer` 与 `todo_e14_10_four_layer_license_audit`，运行 `--mode student --check-student`；
> - **后续延伸**：进入[第 16 章安全与水印门禁](16_safety-watermarking-privacy.md)与 [`HB-07` 营 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-02) 评测验收实战。

---

<a name="sec-15-8"></a>

## 15.8 上线验收速查、失效边界与配套习题

<a name="sec-15-8-1"></a>

### 15.8.1 六维上线验收防错速查表

| 验收维度 | 唯一推荐主指标 | 头号失真陷阱 | 一句话上线防错动作 |
|---|---|---|---|
| **1. 数据与划分** | 人/机/院三隔离 + 类内正交去混杂 | 随机划分靠麦克风底噪刷出假高 AUC | 三轴互斥切分，用 $\mathbf{P}_\perp$ 审计设备泄漏 |
| **2. 转写与语义** | 原始/双边归一化双套 WER/CER/MER + `cpWER/tcpWER` | 标点失明洗出 `0%` 假满分、单边洗出 `+68 pp` | 锁死双边幂等脚本 + Paired Bootstrap 检验 |
| **3. 音色与自然度** | **`SIM-o`** + 同面板 **CMOS/MUSHRA** + `TTSDS2` | `SIM-r` 染色反超、跨面板 MOS 漂 `0.8`、UTMOS 反转 | 跨模型禁用 `SIM-r`，模型裁判强制双序互换 |
| **4. 实时与并发** | 帧移 **`RTF_hop`** + $L_{\mathrm{algo}}$ + p95/p99 `TTFA` | 误除窗长低报 4 倍、44 B WAV 头假首包 | 同步披露 SKU、并发 $C$ 与零卡顿 `Goodput` |
| **5. 分布与盲测** | `fadtk` **$\mathrm{FAD}_\infty$** + 95% CI 样本量校验 | 40 样本 FAD 正偏 `>200%`、600 场区间重叠瞎排榜 | 多档 $1/n$ 外推报 $R^2$；辨 20 Elo 备足 `~1,160` 场 |
| **6. 法律与选型** | 四层许可 $R_{\mathrm{sys}}$ + 三维帕累托前沿 $\mathcal{P}^*$ | 只看 MIT 壳子漏 NC 语料、单轴排名漏三维权衡 | 先四层 Fail-Closed 闸门，再按三维角点定范式 |

### 配套动手微玩具与独立习题册（E15-01 ～ E15-16，共 16 题，含 CAP-15）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **16 道零 GPU 分阶练习（E15-01 ～ E15-16）**及独立系统设计大题 **`CAP-15`** 收录于《卷三》配套习题册。
>
- **10 秒评测陷阱微玩具（`toy14`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 14`，亲手复现并拆除本章三大评测暗雷——单边归一化幽灵 WER、静音复读突破 `100%` 上界与 `SIM-r` 染色反转（绑定 `E15-01` / `ch14::todo_e14_01_levenshtein_wer_cer`，支持 `--in your_voice.wav` 与 `--student` 填坑验通）。
- **打开本章完整习题与分步解析**：[第 15 章 · 数据集、定量榜单、评测红线与系统选型验收 · 配套习题册（16 题 + CAP-15）](../exercises/ex15_evaluation-benchmarks-selection.md) ｜ 直达 [CAP-15 系统设计大题](../exercises/ex15_evaluation-benchmarks-selection.md#cap-15)
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E15-01` 或 `check ch15`

> **本章 3 句接力棒**
>
> 1. 承接第 14 章的推理与量化调优，本章借 5 场真实失真评审会立起了“三隔离去混杂 + 四红线 + 四层许可 + 三维帕累托坐标系”的工程验收标尺。
> 2. 永远记住三条打假口诀：转写看双边归一化、音色只认 `SIM-o`、选型先过四层合规与硬约束闸门再落三维帕累托角点。
> 3. 模型算得快、测得准、许可清，但放到开放互联网上遭遇声学越狱、200 ms 局部改词和神经编解码水印洗白怎么办？走进核心主干收官章[第 16 章](16_safety-watermarking-privacy.md)，筑牢四层音频安全与水印防线。

## 原始资料与延伸阅读

> 全书 88 项语料/基准、完整 268 仓与 `L01–L29` 许可全账归档于 [`ecosystem.html#tab-repos`](../site/ecosystem.html#tab-repos)、[**`HB-06 §2.3`**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-2-3) 与 [`2026-12.json`](../reports/snapshots/2026-12.json)。

1. Srivastav, V. et al. (2025). *Open ASR Leaderboard* (`arXiv:2510.06961`); Shi, X. et al. (2026). *Qwen3-ASR* (`arXiv:2601.21337`); Kingsbury, B. et al. (2026). *IBM Granite 5.0 TurboCTC* (`arXiv:2609.20104`); Xu, K.-T. et al. (2026). *FireRedASR2S* (`arXiv:2603.10420`).
2. Anastassiou, P. et al. (2024). *Seed-TTS* (`arXiv:2406.02430`); Du, Z. et al. (2025). *CosyVoice 3* (`arXiv:2505.17589`); Hu, H. et al. (2026). *Qwen3-TTS* (`arXiv:2601.15621`); Minixhofer, C. et al. (2025). *TTSDS2* (`arXiv:2506.19441`).
3. He, H. et al. (2024/2025). *Emilia & Emilia-YODAS* (`arXiv:2407.05361`, `arXiv:2501.15907`); Wu, H. et al. (2026). *T-Mimi* (`arXiv:2601.20094`).
4. Sakshi, S. et al. (2024). *MMAU* (`arXiv:2410.19168`); Kumar, S. et al. (2025). *MMAU-Pro* (`arXiv:2508.13992`); Lin, G.-T. et al. (2025/2026). *Full-Duplex-Bench v1–v3* (`arXiv:2503.04721`, `arXiv:2604.04847`).
5. Kilgour, K. et al. (2019). *Fréchet Audio Distance* (`arXiv:1812.08466`); Gui, A. et al. (2024). *`fadtk`* (`arXiv:2311.01616`).
6. Manakul, P. et al. (2025). *AudioJudge* (`arXiv:2507.12705`); Xiong, J. et al. (2026). *DEAF* (`arXiv:2603.18048`); VoiceJudge (`arXiv:2612.18832`); Geng, M. et al. (2026). *Qwen2-Audio Quantization* (`arXiv:2609.26823`).
7. Coppock, H. et al. (2024). *Audio-based COVID-19 detection confounding audit* (Nature Machine Intelligence); Bisani, M. & Ney, H. (2004). *Bootstrap CI for ASR* (ICASSP); ITU-R BS.1534-3 (*MUSHRA*).
