# 第 17 章 · 人类副语言声学指纹、说话人去偏、解耦情感反讽与四轨听觉场景图（ASG）

🌐 **简体中文** ｜ [English](../chapters_en/17_paralinguistics-emotion-sarcasm-asg.md)

> **卷二核心副语言专章定位与双人群导航（Skip-to-Delta）**：本章承接第 10 章对通用环境声与音乐的感知拓展，将镜头收窄回人类发声本身与多人复合声场，是全书**数据处理不等式（DPI）信息漏斗完整数学推导（§17.1）、副语言声学四维指纹与说话人级 z-norm 校准（§17.2）、情感解耦与多模态推理模型 `emotion2vec / SECap / Emotion-LLaMA / SD-Eval`（§17.3）及四轨多说话人听觉场景分析（ASA，§17.4）**的唯一事实归口。
>
> - **语音识别与文本 NLP 工程师快速通道**：可快速扫过 §17.1.1 基础熵记号，重点细读 `[教学合成例 · 25% 反讽率二元对称信道]` 下 `81.13%` 意图信息蒸发与有噪信道 `4×` 差距（§17.1.2）、反讽文本权重劫持临界 $\alpha^*$（§17.2.3）以及 `SECap` 利用 CLUB 互信息上界遏制词义偷懒的机理（§17.3.2）。
> - **多模态大模型算法工程师快速通道**：重点关注说话人级 $z$-score 归一化如何消除跨性别基线偏置（§17.2.2）、`SD-Eval` 评测集 `7,303` 句 / `8.76 h` 与训练集的口径边界（§17.3.4），以及四轨听觉场景图（ASG）如何拦截多方对话中的链式归因故障（§17.4）。
> - **阅读时间预算**：速览抓骨架 **18 min** ｜ 逐节精读与口算 **50 min** ｜ 试听 7 段真声、实跑 `toy13` 与体验 `Sim-17` **20 min**。

第 10 章教会了听觉系统辨识警笛、雨点、钢琴和声与犬吠，但即便走进一间绝对安静的录音棚、把背景噪声降到零、把语音识别词错率（WER）做到 `0.0%`，纯文字转写依然会把人类日常交流里最关键的弦外之音漏个精光。一句字面完全相同的“行啊，那你可真棒！”，短促上扬是真诚夸奖，前导轻叹加低平拖腔则是冷漠反讽；窗外雷雨交加时问一句“现在出门安全吗？”，忽略环境声的文本模型只会给出荒谬建议。本章要解答的核心问题是：**如何从信息论上定量刻画“纯文本漏斗”的副语言信息损失，怎样提取并校准不受个体音色偏差污染的声学指纹，如何防止情感模型偷看文字作弊，并最终在多人抢话的复杂声场里构建“是谁 + 说了什么 + 什么情绪反讽 + 背景发生何事”的四轨听觉场景图？**

> **最小操作指标盒（完整情感与对话评测协议见卷五评测专章）**
>
> - **离散情绪分类**：数据集常由中性语调占多数，仅报微平均加权准确率 `WA ↑` 易产生虚高错觉；必须同步报告各类召回率等权宏平均 `UA ↑` 与 `Macro-F1 ↑`。
> - **连续情绪维度**：针对效价（Valence）、唤醒度（Arousal）与支配度（Dominance），使用一致性相关系数 `CCC ↑`（同时惩罚相关性不足与整体均值偏移），不用只看趋势的皮尔逊相关系数替代。
> - **广谱副语言与场景绑定**：`SD-Eval`（`arXiv:2406.13340`）评测情绪、口音、年龄、环境四维语用响应（严格锁定测试集 `7,303` 句 / `8.76 h`）；多轨听觉场景分析以跨轨时间重叠度 `IoU_ovl ↑` 衡量说话人情绪突升与背景事件的因果对齐精度。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $Y,\ X,\ \hat{W},\ H_2(p)$ | 真实意图、完整声波、纯文本转写与二元香农熵 | §17.1.2 |
| $p_{\mathrm{irony}},\ \epsilon_a,\ \epsilon_w$ | 合成信道反讽先验概率、声学误判率与转写误字率 | §17.1.2 |
| $\mathrm{Jitter}_{\mathrm{rel}},\ \mathrm{Shimmer}_{\mathrm{rel}},\ \mathrm{HFR}$ | 相对基频微扰、相对振幅微扰与 `4–8 kHz` 气声能量比 | §17.2.1 |
| $z_s(x),\ \mu_s,\ \sigma_s,\ \alpha^*$ | 说话人级 z-norm 标准化特征、个体均值标准差与文本劫持临界权重 | §17.2.2 |
| $\mathcal{L}_{\mathrm{utt}},\ \mathcal{L}_{\mathrm{frame}},\ \hat{I}_{\mathrm{CLUB}}$ | `emotion2vec` 句帧双粒蒸馏损失与 `SECap` 互信息对比对数比上界 | §17.3.1 |
| $\mathcal{G}_{\mathrm{ASA}},\ \mathrm{IoU}_{\mathrm{ovl}}$ | 四轨听觉场景图（说话人/话语/背景/因果边）与跨轨时间重叠度 | §17.4.1 |

---

<a name="sec-17-1"></a>

## 17.1 数据处理不等式（DPI）与文本漏斗的定量信息损失

在正式推演公式之前，先用耳朵建立最直接的证据。下方两组随仓音频分别来自副语言真实基准组 `rb_t4`（`48 kHz` 单声道 Opus，7 段严格共享导出增益 `0.83032`）以及 Audio Pack v2 的同人同句反讽对照（`16 kHz` WAV，严格共享导出增益 `1.007`）。请重点留意：`rb_t4_01` 与 `rb_t4_02` 展现基频跨度近 `6×` 的情绪反差，`rb_t4_03` 与 `rb_t4_04` 演示语速拖腔与焦点重音移位如何改写句意，而 `rb_t4_06` 与 `rb_t4_07` 中的真实笑声与咳嗽在常规转写文本里往往直接消失。

> **盲听对照：副语言声学四维与非言语事件 7 联实听（`rb_t4`，共享导出增益 `0.83032`，试听前请调低音量）**

| 试听音轨（`48 kHz` Opus） | 时长 | 真实声学内容与许可来源 | 核心副语言听辨焦点 |
|---|---:|---|---|
| [rb_t4_01.ogg](../assets/audio/real_bench/part1/rb_t4_01.ogg) | `4.59 s` | 平静低起伏中性陈述语调（`Public Domain Mark 1.0`） | 基频四分位距 `f0 IQR` 仅 `13.8 Hz`，音高曲线平缓克制 |
| [rb_t4_02.ogg](../assets/audio/real_bench/part1/rb_t4_02.ogg) | `4.13 s` | 高起伏戏剧兴奋情绪语调（`Public Domain Mark 1.0`） | `f0 IQR` 骤增至 `81.5 Hz`（近 `6×` 跨度），高唤醒动态强 |
| [rb_t4_03.ogg](../assets/audio/real_bench/part1/rb_t4_03.ogg) | `5.31 s` | 句尾拉长低降反讽韵律对照（`Public Domain Mark 1.0`） | `0.78×` 拖腔降调收尾，纯文字完全看不出讽刺意味 |
| [rb_t4_04.ogg](../assets/audio/real_bench/part1/rb_t4_04.ogg) | `4.71 s` | 同句焦点重音前移与后移对比（`Public Domain Mark 1.0`） | 字面完全一致，仅靠重音能量与时长落点翻转语义焦点 |
| [rb_t4_05.ogg](../assets/audio/real_bench/part1/rb_t4_05.ogg) | `4.65 s` | 自然口语句中停顿与换气边界（`Public Domain Mark 1.0`） | 清晰吸气声与语义停顿窗，反映犹豫、思考与话轮切换意图 |
| [rb_t4_06.ogg](../assets/audio/real_bench/part1/rb_t4_06.ogg) | `4.21 s` | 真实人类笑声非言语副语言事件（ESC-50，`CC0-1.0`） | 典型脉冲式非言语人声爆发，标准 ASR 常漏检或误转拟声词 |
| [rb_t4_07.ogg](../assets/audio/real_bench/part1/rb_t4_07.ogg) | `4.97 s` | 语音穿插真实咳嗽声副语言干扰（`Public Domain Mark 1.0`） | 声道生理干扰与正常语音无缝交错，需区分病理/提示与话语 |

<a name="sec-17-1-1"></a>

### 17.1.1 第 0 代朴素直觉为何失效：零错字转写不等于零信息损失

刚从纯文本大模型切入语音领域的工程团队，几乎都会提出同一个极其自然的第一代方案：“既然文本大语言模型已经足够聪明，我们只要把上游 ASR 词错率压到接近 `0%`，再把转写出的文字送进最强文本大模型，不就彻底听懂人类说话了吗？”

上述 7 段实听直接证伪了这一直觉。文本正字法（文字拼写）本身是一个有损极度压缩的符号协议：它在发明之初只负责记录词素顺序，刻意丢弃了基频调型、语速伸缩、吸气叹息、重音落点与背景声景。即便 ASR 系统一字不差地还原了每个汉字，所有落在文字之外的副语言信号都在“声音转文字”这道窄门处被物理裁切。更关键的是，信息论中的**数据处理不等式（Data-Processing Inequality, DPI）**严格证明：一旦信息在中间转写层被不可逆地剥离，后端语言模型即便参数量扩大到十万亿，也绝不可能凭空把丢掉的声学证据重新算回来。

<a name="sec-17-1-2"></a>

### 17.1.2 数据处理不等式（DPI）完整数学推导与合成前提声明

在给出具体百分比之前，必须先亮明严格的**证据前提边界**：下文推导中得出的 **`81.13%`** 信息蒸发比例，严格属于**零 GPU 教学合成基准与可控信道假设**——即 **`[教学合成例 · 25% 反讽率二元对称信道]`**（与卷一第 1 章及纯 NumPy 核 [`codes/chapters/ch01/core/rate_mismatch.py`](../codes/chapters/ch01/core/rate_mismatch.py) 保持完全一致的数字口径）。该结果以极简可手算的信息论模型揭示纯文本级联管道的理论信息天花板，绝不意味着真实开放域日常语音的反讽占比恒定为 `25%`，也不等同于某真实语料库上的实测绝对分类准确率。

![图 11-SVG-0：数据处理不等式与反讽语气纯文本信息漏斗](../figures/svg/svg_ch01_dpi_prosody_funnel.svg)

*图 11-SVG-0 先行勾勒本节的信息论总账：左侧完整声波承载 `1.00 bit` 真实意图，经过纯文本 ASR 窄缝后，副语言线索被整块拦截，无论无噪极限还是现实有噪，纯文本出口只剩不到四分之一的有效意图信息。*

设说话人脑中的真实交际意图为离散随机变量 $Y$，麦克风录下的完整声波为 $X$，经语音识别系统输出的纯文本转写为 $\hat{W}$。因为语音识别器只能听着声波 $X$ 进行转写，无法绕过声音直接窥视说话人内心，三者严格构成一条**马尔可夫链** $Y \to X \to \hat{W}$——即给定完整声波 $X$ 后，纯文本 $\hat{W}$ 与真实意图 $Y$ 条件独立，满足 $P(\hat{W} \mid X, Y) = P(\hat{W} \mid X)$。用香农熵 $H(Y)$ 衡量未听声音前对意图的总不确定度，用条件熵 $H(Y \mid \hat{W})$ 衡量读完纯文本后心中残留的疑惑，两者的差值便是纯文本保留下来的意图互信息 $I(Y; \hat{W})$：

$$
\begin{aligned}
H(Y) &= -\sum_{y} P(y)\log_2 P(y), \qquad
H(Y \mid \hat{W}) = -\sum_{w} P(w)\sum_{y} P(y \mid w)\log_2 P(y \mid w), \\
I(Y; \hat{W}) &= H(Y) - H(Y \mid \hat{W}), \qquad
H_2(p) = -\bigl(p\log_2 p + (1 - p)\log_2(1 - p)\bigr)
\end{aligned} \tag{17-1}
$$

其中 $H(Y)$ 与 $H(Y \mid \hat{W})$ 单位均为比特（`bit`），$I(Y; \hat{W})$ 为纯文本转写保留的意图互信息，$H_2(p)$ 为伯努利随机变量的二元香农熵函数（$p \in [0, 1]$，约定 $0\log_2 0 = 0$）。对联合互信息 $I(Y; X, \hat{W})$ 分别按先 $X$ 后 $\hat{W}$ 与先 $\hat{W}$ 后 $X$ 两种顺序展开链式法则，即可得到数据处理不等式的完整解析形式：

$$
\begin{aligned}
I(Y; X, \hat{W}) &= I(Y; X) + I(Y; \hat{W} \mid X) = I(Y; \hat{W}) + I(Y; X \mid \hat{W}), \\
Y \to X \to \hat{W} &\implies I(Y; \hat{W} \mid X) = 0, \\
I(Y; \hat{W}) &= I(Y; X) - I(Y; X \mid \hat{W}) \le I(Y; X)
\end{aligned} \tag{17-2}
$$

式中 $I(Y; \hat{W} \mid X)$ 因马尔可夫条件独立恒等于 `0`，而残余条件互信息 $I(Y; X \mid \hat{W}) \ge 0$ 精确量化了“读完文字之后，原始声波 $X$ 里仍然独占的副语言与声景信息量”。等号仅在 $I(Y; X \mid \hat{W}) = 0$ 时成立——也就是说，只有当字面文字已经构成真实意图的充分统计量、语气和背景声完全不携带任何额外信息时，纯文本管线才没有信息损耗。

现在代入 **`[教学合成例 · 25% 反讽率二元对称信道]`** 执行 15 秒手算。设字面褒贬正负各占一半 $W \in \{0, 1\}$（$P(W=1)=0.5$），独立反讽标志 $S \in \{0, 1\}$ 以概率 $p_{\mathrm{irony}} = 0.25$ 翻转字面极性，真实意图服从异或关系 $Y = W \oplus S$：

- **无噪理想极限（`0% WER`，声学完美可分）**：由对称性知真实正负意图各半，总先验熵 $H(Y) = H_2(0.5) = \mathbf{1.0\ \mathrm{bit}}$。完整声波 $X = (W, S)$ 同时承载字面与反讽语调，给定 $X$ 后 $Y$ 完全确定，$H(Y \mid X) = 0$，故保留满格互信息 $I(Y; X) = \mathbf{1.0\ \mathrm{bit}}$（理论判别准确率 `100%`）。一旦把 $X$ 压成零错字纯文本 $\hat{W} = W$，由于不知是否反讽，字面仍有 $0.25$ 概率发生语义反转，残留条件熵精确等于 $H(Y \mid \hat{W}) = H_2(0.25) = -(0.25 \log_2 0.25 + 0.75 \log_2 0.75) = 0.50 + 0.75(2 - \log_2 3) \approx \mathbf{0.811278\ \mathrm{bit}}$。纯文本出口仅剩 $I(Y; \hat{W}) = 1 - 0.811278 \approx \mathbf{0.188722\ \mathrm{bit}}$——**在零错字前提下依然永久蒸发了 `81.13%` 的意图互信息**，且任意只读纯文本的大模型贝叶斯最优准确率均被数学硬封顶在 $1 - 0.25 = \mathbf{75\%}$。若极端情景下反讽率升至 `50%`，则 $H_2(0.5) = 1.0\ \mathrm{bit}$，纯文本互信息彻底归零（`0.0 bit`）。

- **有噪真实声学信道扩展（$\epsilon_a = 0.10,\ \epsilon_w = 0.05$）**：现实中声学反讽判别器存在错率 $\epsilon_a$，语音识别也存在词错翻转率 $\epsilon_w$。令声学判别输出为 $A \in \{0, 1\}$（满足 $P(A \neq S) = \epsilon_a$），字面独立受转写误码影响 $P(\hat{W} \neq W) = \epsilon_w$。纯文本通道的有效翻转概率为两次独立翻转的异或合成 $p_{\mathrm{eff}} = p_{\mathrm{irony}}(1-\epsilon_w) + (1-p_{\mathrm{irony}})\epsilon_w$；完整声波通道则按贝叶斯后验联合利用 $(W, A)$ 计算条件熵：

$$
\begin{aligned}
I_{\mathrm{noisy}}(Y; \hat{W}) &= 1 - H_2\!\bigl(p_{\mathrm{irony}}(1 - \epsilon_w) + (1 - p_{\mathrm{irony}})\epsilon_w\bigr), \\
I_{\mathrm{noisy}}(Y; X) &= 1 - \sum_{a \in \{0, 1\}} P(A = a)\, H_2\!\bigl(P(S = 1 \mid A = a)\bigr)
\end{aligned} \tag{17-3}
$$

其中 $p_{\mathrm{eff}}$ 为叠加反讽与转写误码后的纯文本总翻转概率，$P(A=a)$ 与 $P(S=1 \mid A=a)$ 分别为声学判别器的边缘概率与后验概率。代入 $\epsilon_a = 0.10, \epsilon_w = 0.05$（与卷一第 1 章及 `rate_mismatch.py` 数值严格对齐）：纯文本通道 $p_{\mathrm{eff}} = 0.25 \times 0.95 + 0.75 \times 0.05 = \mathbf{0.275}$，互信息进一步跌至 $1 - H_2(0.275) \approx \mathbf{0.151\ \mathrm{bit}}$；而声学通道由下方 2×2 联合概率表可知 $P(A=1)=0.300$（后验 $0.225/0.300 = 0.75$）、$P(A=0)=0.700$（后验 $0.025/0.700 = 1/28$），加权条件熵 $0.30\,H_2(0.75) + 0.70\,H_2(1/28) \approx 0.399\ \mathrm{bit}$，完整声波通道依然稳握 **`0.601 bit`**——即便声学前端有 `10%` 错率，其保留的有效意图信息仍接近纯文本管线的 **`4×`**！

| 真实反讽 $S$ 与声学判别 $A$（$\epsilon_a = 0.10$） | 声学判为反讽 $A = 1$ | 声学判为正常 $A = 0$ | 行合计（先验） |
|---|---:|---:|---:|
| **真反讽 $S = 1$** | $0.25 \times 0.90 = \mathbf{0.225}$ | $0.25 \times 0.10 = 0.025$ | `0.250` |
| **真正常 $S = 0$** | $0.75 \times 0.10 = 0.075$ | $0.75 \times 0.90 = 0.675$ | `0.750` |
| **列合计（边缘概率）** | $P(A=1) = \mathbf{0.300}$ | $P(A=0) = \mathbf{0.700}$ | `1.000` |

<details>
<summary>展开推导：有噪信道精确数值核验与多维副语言联合条件熵推广</summary>

将 $p_{\mathrm{eff}} = 0.275$ 代入二元熵：$H_2(0.275) = -(0.275\log_2 0.275 + 0.725\log_2 0.725) \approx 0.848548\ \mathrm{bit}$，因此 $I_{\mathrm{noisy}}(Y; \hat{W}) \approx 0.151452\ \mathrm{bit}$。声学通道中，$H_2(0.75) = H_2(0.25) \approx 0.811278\ \mathrm{bit}$，$H_2(1/28) \approx 0.222285\ \mathrm{bit}$，加权条件熵 $0.30 \times 0.811278 + 0.70 \times 0.222285 \approx 0.398983\ \mathrm{bit}$，于是 $I_{\mathrm{noisy}}(Y; X) \approx 0.601017\ \mathrm{bit}$。

当交际意图扩展至 $K$ 维广谱副语言状态 $\mathbf{S} = (S_{\mathrm{emo}}, S_{\mathrm{irony}}, S_{\mathrm{age}}, S_{\mathrm{acc}}, S_{\mathrm{env}})$ 时，依据条件熵链式法则，纯文本转写丢失的总副语言互信息可写为 $I(\mathbf{S}; X \mid \hat{W}) = \sum_{k=1}^{K} I(S_k; X \mid \hat{W}, S_{<k})$，意味着情绪、反讽、年龄、口音与环境声景五类线索在纯文本窄门处同步叠加流失。

</details>

既然数据压缩窄门已经定量证伪了纯文本级联方案，接下来我们必须把藏在声波里的副语言信息拆成可测量、可解释的物理维度，并解决跨人泛化时最大的个体基线偏差难题。

---

<a name="sec-17-2"></a>

## 17.2 副语言声学四维指纹、说话人去偏与反讽劫持临界

<a name="sec-17-2-1"></a>

### 17.2.1 副语言声学四维物理指纹

人类发声是由肺部气流推动声带周期振动、再经咽喉与口腔声道共鸣滤波完成的物理过程。说话人的情绪激动、敷衍反讽、生理疲惫乃至年龄差异，会毫无保留地刻录在四个相互补充的声学物理维度上。

**第一维：基频 $f_0$ 轮廓与微扰（Jitter）**。声带紧张度直接决定基频高低与波动跨度。回顾章首试听：平静陈述 `rb_t4_01.ogg` 的基频四分位距（IQR）仅 `13.8 Hz`，高唤醒兴奋语调 `rb_t4_02.ogg` 的基频 IQR 立刻跃升至 `81.5 Hz`，而反讽拖腔 `rb_t4_03.ogg` 则呈现整体压低与句尾平缓下坠。除了宏观轮廓，声带在紧张、恐惧或犹豫时的微观发颤由**相对基频微扰（Jitter）**度量——用相邻有声帧的音高跳变均值除以说话人平均基频 $\bar{f}_0$，消去男女声天生音高基线差异：

$$
\mathrm{Jitter}_{\mathrm{rel}} = \frac{1}{\lvert\mathcal{V}_{\mathrm{pair}}\rvert\,\bar{f}_0}\sum_{\ell \in \mathcal{V}_{\mathrm{pair}}} \left\lvert f_0[\ell + 1] - f_0[\ell] \right\rvert \tag{17-4}
$$

其中 $\mathcal{V}_{\mathrm{pair}}$ 为连续有效浊音帧对的集合，$\bar{f}_0$ 为该段语音的平均基频，$f_0[\ell]$ 为第 $\ell$ 帧的基频估计值。**10 秒手算**：若连续 3 帧基频为 `[100, 106, 100] Hz`（平均基频约 `102 Hz`），两步跳变绝对值均为 `6 Hz`，则 $\mathrm{Jitter}_{\mathrm{rel}} = 6 / 102 \approx \mathbf{5.9\%}$，属于明显的声带发颤区间（正常平稳朗读通常低于 `1%～2%`）。

**第二维：能量动态、振幅微扰（Shimmer）与高频气声比（HFR）**。声门闭合紧密度与呼吸驱动力反映在逐帧振幅包络 $A[\ell]$ 和高频气声湍流上。愤怒与高支配度情绪声门紧闭、能量陡升且低频谐波饱满；悲伤、叹息、耳语与敷衍冷笑则伴随声门不完全闭合，高频 `4–8 kHz` 湍流气声比例显著抬高。**相对振幅微扰（Shimmer）**与**高频气声比（HFR）**定义如下：

$$
\mathrm{Shimmer}_{\mathrm{rel}} = \frac{1}{\lvert\mathcal{V}_{\mathrm{pair}}\rvert\,\bar{A}}\sum_{\ell \in \mathcal{V}_{\mathrm{pair}}} \left\lvert A[\ell + 1] - A[\ell] \right\rvert, \qquad
\mathrm{HFR} = \frac{\sum_{f_k \in [4, 8]\ \mathrm{kHz}} \lvert X[k, \ell]\rvert^2}{\sum_{k=0}^{N_{\mathrm{fft}}/2} \lvert X[k, \ell]\rvert^2 + \epsilon} \tag{17-5}
$$

其中 $A[\ell]$ 与 $\bar{A}$ 分别为第 $\ell$ 帧局部峰值振幅与段均振幅，$\lvert X[k, \ell]\rvert^2$ 为第 $\ell$ 帧第 $k$ 频点的功率谱密度，$f_k$ 为对应物理频率，$\epsilon$ 为防除零极小值。在 `rb_t4_04.ogg` 的焦点重音对比中，重音所在词不仅基频抬高，其短时能量峰值也同步高出邻词 `4～6 dB`，从而无需改动一个汉字即可改变整句话的逻辑强调点。

**第三维：语速、停顿分布与非言语人声瞬态**。音节速率、句中换气停顿占比（`rb_t4_05.ogg`）以及持续仅 `80～300 ms` 的非言语人声瞬态——包括笑声（`rb_t4_06.ogg`）、叹息、抽泣、犹豫填充词（`uh / um`）与生理咳嗽（`rb_t4_07.ogg`）——对实时对话意图具有决定性指示作用。一句带 `350 ms` 句前停顿与轻微叹气的“好吧”，表达的是勉强妥协而非爽快答应；如果前端静音裁剪把超过 `200 ms` 的停顿和叹息全部切掉，下游模型就会误读用户态度。

**第四维：声道共振峰偏移（$F_1, F_2, F_3$）与说话人画像**。声道物理长度决定了共振峰频率缩放：儿童声道短，基频常达 `250～400 Hz` 且共振峰整体大幅上移；老年说话人伴随声带萎缩与气声加重；口音与方言则表现为元音共振峰分布位移与核重音错位。在语音助手工程中，听出儿童或长者声学画像的目标是执行**自然语用适配**（面对儿童改用更通俗直观的类比与温和语速），而不是机械复读一句“系统检测到你的年龄约为 8 岁”。

<a name="sec-17-2-2"></a>

### 17.2.2 说话人级 $z$-score 归一化（z-norm）：20 秒口算消除个体基线偏差

直接拿原始基频 $f_0$ 或能量绝对值去训练跨人情感分类器，一上线就会撞上严重的**跨性别与跨语料基线偏置**。男声正常说话的基频往往落在 `90～140 Hz`，而女声正常说话落在 `180～240 Hz`。如果模型只记住了“基频高 = 激动、基频低 = 悲伤/低落”，它就会把天生嗓音低沉的男性用户系统性地误判成“悲伤”，把高音女声误判成“持续兴奋”，从演播室语料（`IEMOCAP`）裸迁移到自然播客（`MSP-Podcast`）时宏平均召回率 `UA` 常暴跌 `15～30` 个百分点。

最简单且立竿见影的工程解方是**说话人级 $z$-score 归一化（Speaker-level z-norm）**：以该说话人自身的多轮历史或当前会话统计出的个体均值 $\mu_s$ 与标准差 $\sigma_s$ 为标尺，将所有绝对声学量转化为相对自身基线的偏移倍数：

$$
z_s(x) = \frac{x - \mu_s}{\sigma_s + \epsilon} \tag{17-6}
$$

其中 $x$ 为待归一化的声学特征（如帧级或句级 $\ln f_0$、短时能量或语速），$\mu_s, \sigma_s$ 分别为说话人 $s$ 的个体基线均值与标准差，$\epsilon$ 为防止单调静音段除零的极小平滑项。退化检验：当某位说话人处于常态基准发声 $x = \mu_s$ 时，无论其天生嗓音多低沉或多尖细，归一化结果恒为 $z_s = 0$。

> **20 秒口算：z-norm 如何瞬间翻转跨性别情绪误判？**
>
> 设男声 A 天生低沉，平时说话基频均值 $\mu_A = 100\ \mathrm{Hz}$、标准差 $\sigma_A = 10\ \mathrm{Hz}$；今天他情绪高度激动，基频冲到 **`130 Hz`**。再设女声 B 平静基频均值 $\mu_B = 220\ \mathrm{Hz}$、标准差 $\sigma_B = 20\ \mathrm{Hz}$；今天她情绪低落，基频降到 **`180 Hz`**。
>
> - **不做 z-norm（看绝对值）**：`180 Hz > 130 Hz`！分类器看着裸数字，把低落的女声判得比暴怒的男声“更兴奋”，结论彻底颠倒。
> - **执行说话人级 z-norm**：男声 A 的标准分 $z_A = (130 - 100) / 10 = \mathbf{+3.0\sigma}$（罕见剧烈高唤醒！）；女声 B 的标准分 $z_B = (180 - 220) / 20 = \mathbf{-2.0\sigma}$（显著低落！）。两人的真实情绪状态瞬间归位。在线上流式通话中，只需利用开场前 `5～10 s` 中性寒暄（或滑动指数均值更新）建立个体基线，免重训即可挽回超过 **`15 pp`** 的跨语料掉点（仓内实验 `E07-08` 将裸迁移 `UA 0.70` 恢复至 **`0.88`**，源码见 [`codes/chapters/ch07/chapter07_experiments.py`](../codes/chapters/ch07/chapter07_experiments.py)）。

![图 37：仅看转写文本的情感中性坍塌、联合声学韵律后的混淆矩阵恢复与效价—唤醒度连续情感空间](../figures/fig37_ch07_ser_prosody_confusion.png)

*图 37 展示纯文本与声学联合的分类混淆矩阵对比：丢弃韵律仅读文字时，约四成高兴、愤怒与悲伤样本全部塌缩进“中性黑洞”；补回经校准的基频、能量与语速线索后，四类召回率齐刷刷恢复至 `84%～87%`。*

> **随仓 6 联试听：韵律基频/语速对照与 SER 三态情绪听诊（播放前请先调低音量；两子组分别锁死组内共享导出增益）**

| 随仓对照音轨（`16 kHz` WAV） | 组别与增益 | 时长 | RMS（dBFS） | 韵律与 SER 听辨焦点 |
|---|---|---:|---:|---|
| [ch06_prosody_neutral.wav](../codes/chapters/ch06/audio/ch06_prosody_neutral.wav) | 韵律 `0.885` | `2.40 s` | `-18.78` | 中性英语女声基线（`1.00×` 语速，`f0 ≈ 200.0 Hz`，平稳调型） |
| [ch06_prosody_happy_high_f0.wav](../codes/chapters/ch06/audio/ch06_prosody_happy_high_f0.wav) | 韵律 `0.885` | `1.92 s` | `-17.77` | 明快表现力语调（`1.25×` 快语速、宽音域起伏与明亮共振峰） |
| [ch06_prosody_sad_slow.wav](../codes/chapters/ch06/audio/ch06_prosody_sad_slow.wav) | 韵律 `0.885` | `3.20 s` | `-22.88` | 低沉缓慢语调（`0.75×` 慢语速、`f0 ≈ 92.5 Hz`、暗淡低能量包络） |
| [ch07_ser_calm_slow.wav](../codes/chapters/ch07/audio/ch07_ser_calm_slow.wav) | SER `0.55` | `2.40 s` | `-21.79` | 低唤醒平静人声（慢语速、低稳基频与柔和副语言过渡） |
| [ch07_ser_excited_fast.wav](../codes/chapters/ch07/audio/ch07_ser_excited_fast.wav) | SER `0.55` | `2.40 s` | `-17.93` | 高唤醒激动人声（快语速、大跨度音域与高动态能量峰值） |
| [ch07_ser_hesitant_pause.wav](../codes/chapters/ch07/audio/ch07_ser_hesitant_pause.wav) | SER `0.55` | `2.40 s` | `-24.85` | 犹豫停顿对话人声（显著句间停顿与语调起伏，避免 VAD 粗暴截断） |

<a name="sec-17-2-3"></a>

### 17.2.3 同句反讽文本权重劫持临界与 `toy13` 实查联动

解决了个体基线偏移，现代多模态语言模型还会撞上第二道更隐蔽的暗礁——**同句反讽的文本权重劫持**。请先直接对比 Audio Pack v2 中同一说话人、完全相同文字（“行啊，那你可真棒！”）的两段受控教学对照音频（按真实元数据标明为 `controlled_tts_demo` 离线受控合成对照，两段严格共享导出增益 `export_gain = 1.007`）：

| 试听音轨（`16 kHz` WAV，同句：“行啊，那你可真棒！”） | 时长 | 精算中位 $f_0$ / IQR | RMS（dBFS） | 听辨焦点（字面完全一字不差） |
|---|---:|---:|---:|---|
| [sarcasm_zh_sincere.wav](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav) | `1.22 s` | **`303 Hz` / `158 Hz`** | `-18.0` | 短促明快、音高跃动上扬——**真诚赞扬** |
| [sarcasm_zh_ironic.wav](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav) | **`3.14 s`** | **`139 Hz` / `30 Hz`** | `-18.0` | 时长拉长 `2.58×`、前导轻叹 + `360 ms` 冷漠停顿——**低平反讽** |

为什么前端编码器明明已经听到了长达 `360 ms` 的停顿和大幅压低的基频，许多端到端语音大模型依然把第二段判成“真诚夸奖”？因为后端语言主干在数万亿纯文本 Token 上预训练出极强的词义惯性。记模型最终判据为声学证据与文本证据的凸组合 $\mathbf{z}(\alpha) = (1 - \alpha)\mathbf{z}_{\mathrm{aud}} + \alpha\mathbf{z}_{\mathrm{txt}}$，其中 $\alpha \in [0, 1]$ 为文本模态权重；在反讽句上，声学分支给真实反讽类领先边距 $\Delta_a > 0$，而褒义字面给误导真诚类领先边距 $\Delta_t > 0$。令两类融合净分打平 $(1 - \alpha)\Delta_a - \alpha\Delta_t = 0$，即可解出**文本劫持临界权重 $\alpha^*$**：

$$
\Delta_{\mathrm{net}}(\alpha) = (1 - \alpha)\Delta_a - \alpha\Delta_t, \qquad
\alpha > \alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t} \implies \text{Textual Hijacking} \tag{17-7}
$$

其中 $\Delta_{\mathrm{net}}(\alpha)$ 为融合后真实反讽类相对字面真诚类的净优势，$\Delta_a, \Delta_t > 0$ 分别为声学与文本的局部判别边距，$\alpha^*$ 为发生误判翻转的临界阈值。**30 秒纯整数口算**：面对强褒义句子“那你可真棒！”，文本先验给出极大优势 $\Delta_t = 3$，而声学轻叹反讽给出边距 $\Delta_a = 1$。代入式 `(11-7)` 立刻算出临界点 $\alpha^* = \frac{1}{1 + 3} = \mathbf{0.25}$——也就是说，**只要后端融合给文字分配了区区 `30%` 的权重（$\alpha = 0.30 > 0.25$）**，净余量就会跌成 $0.70 \times 1 - 0.30 \times 3 = \mathbf{-0.20} < 0$，引发高置信度的彻底误判；同理，在仓内实验 `E07-09`（源码见 [`codes/chapters/ch07/chapter07_experiments.py`](../codes/chapters/ch07/chapter07_experiments.py)）中取 $\Delta_a = 3.2, \Delta_t = 4.0$ 时，临界点则为 $\alpha^* = 4/9 \approx 0.44$。

> **动手实查微玩具 `toy13`（[`codes/toys/toy13_sarcasm_audio_blind.py`](../codes/toys/toy13_sarcasm_audio_blind.py)）**：
>
> 在仓库根目录运行零 GPU 微玩具：
> ```bash
> .venv/bin/python scripts/omni_lab.py toy 13
> .venv/bin/python codes/toys/toy13_sarcasm_audio_blind.py --break audio_blind
> .venv/bin/python codes/toys/toy13_sarcasm_audio_blind.py --verify
> ```
> 默认模式会直接读取上述两段音频，用 `40 ms` 帧自相关追踪中位基频与 `rms < 0.015` 停顿占比，并输出严格可复现的实测读数：真诚版 `sarcasm_zh_sincere.wav` 测得 **`f0 = 266.7 Hz`、停顿 `4.2%` → 反讽分 `0.00`（`[GREEN PRAISE]`）**；反讽版 `sarcasm_zh_ironic.wav` 测得 **`f0 = 137.9 Hz`、停顿 `18.4%` → 反讽分 `0.84`（`[GREEN SARCASM 反转!]`）**，并按 `-18 dBFS` 共享增益导出对照音频。打开 `--break audio_blind` 模拟纯文本捷径后，系统对两段音频均直接判为 **`PRAISE +0.92`**，直观复现文字失明现场。顺带留心一个极有价值的工程细节：`toy13` 轻量自相关测得的真诚版中位基频 `266.7 Hz` 与上表精细音高追踪工具的 `303 Hz` 存在算法口径差异——这正印证了全书的评测口径铁律：跨实验对比副语言指标必须锁定同一提取工具与参数配置。

从纯物理特征与阈值走向通用语音大模型时代，核心挑战升级为：**如何自动学出既能捕获 200 ms 瞬态笑声与叹气、又绝不偷看字面词义的深度情感表征，并用严谨的多维基准验收它？**

---

<a name="sec-17-3"></a>

## 17.3 情感表征与副语言核心模型：`emotion2vec`、`SECap`、`Emotion-LLaMA` 与 `SD-Eval`

<a name="sec-17-3-1"></a>

### 17.3.1 `emotion2vec`：50 Hz 逐帧加逐句双粒自监督情感表征

传统语音情感识别习惯在 `HuBERT` 或 `wav2vec 2.0` 顶部直接做一次整句平均池化，再微调线性分类头。这种“只留整句平均值”的做法在真实对话里存在明显盲区：整段 `6 s` 发言里，说话人可能只有最后 `200 ms` 发出了一声冷笑或轻叹；整句平均池化会把这 `10` 帧关键瞬态稀释在 `290` 帧平淡背景里。

**`emotion2vec`**（Ma et al., `arXiv:2312.15185`）针对这一痛点，基于约 `90M` 参数的 Transformer 编码器在 **`50 Hz`（`20 ms`/帧）**分辨率上构建在线师生自蒸馏预训练框架。教师网络为学生权重的指数滑动平均（EMA）并读取完整无掩码语音，学生网络读取被高比例掩码的语音并额外拼接若干可学习的话语级全局 Token；训练损失同时监督**整句级宏观情绪一致性 $\mathcal{L}_{\mathrm{utt}}$** 与**被掩码局部帧的瞬态韵律重建 $\mathcal{L}_{\mathrm{frame}}$**：

$$
\mathcal{L}_{\mathrm{e2v}} = \mathcal{L}_{\mathrm{utt}} + \alpha_{\mathrm{e2v}}\,\mathcal{L}_{\mathrm{frame}}, \qquad
\mathcal{L}_{\mathrm{utt}} = \left\lVert \bar{\mathbf{z}}_{\mathrm{utt}}^{\mathrm{stu}} - \bar{\mathbf{z}}_{\mathrm{utt}}^{\mathrm{tea}} \right\rVert_2^2, \qquad
\mathcal{L}_{\mathrm{frame}} = \frac{1}{\lvert\mathcal{M}\rvert}\sum_{t \in \mathcal{M}} \left\lVert \mathbf{z}_t^{\mathrm{stu}} - \mathbf{z}_t^{\mathrm{tea}} \right\rVert_2^2 \tag{17-8}
$$

其中 $\bar{\mathbf{z}}_{\mathrm{utt}}^{\mathrm{stu}}, \bar{\mathbf{z}}_{\mathrm{utt}}^{\mathrm{tea}}$ 为学生与 EMA 教师的整句池化隐态，$\mathcal{M}$ 为掩码帧索引集合，$\mathbf{z}_t^{\mathrm{stu}}, \mathbf{z}_t^{\mathrm{tea}}$ 为第 $t$ 帧的局部表征，$\alpha_{\mathrm{e2v}} > 0$ 为帧级损失权重。当 $\alpha_{\mathrm{e2v}} = 0$ 时模型退化为仅捕捉句级基调的粗粒聚合；引入 $\mathcal{L}_{\mathrm{frame}}$ 后，单套表征既能支撑整句情感分类，又能以 `20 ms` 粒度精确定位笑声、叹气、哭腔等微瞬态事件。

在科研对比与生产选型中，必须严格区分该家族的两个不同版本口径：**原版基座 `emotion2vec`** 仅使用 **`262 h`** 无标注公开语音数据自监督预训练，擅长作通用跨任务冻结特征提取器；而衍生扩展版本 **`emotion2vec+`**（含 `seed / base / large` 档位）则引入了约 **`4 万 h`** 级多语种带标注与半监督筛选情感语料进行大规模微调，直接开箱输出多类情绪概率。评测汇报时须标明精确版本号，不可把 `4 万 h` 扩展版的监督成绩误记到 `262 h` 自监督基座头上。

<a name="sec-17-3-2"></a>

### 17.3.2 `SECap`：借 CLUB 互信息上界切断“偷看词义作弊”

把语音情绪从封闭的“高兴/愤怒/悲伤/中性”四分类升级为开放自然语言描述（例如“说话人语速放缓、带着一丝压抑的委屈与勉强”），就是**语音情感字幕（Speech Emotion Captioning）**任务。第 0 代朴素做法是把语音编码器直接接上语言大模型、用“录音 → 情感描述句”端到端微调。结果很快撞上了严重的**词义捷径作弊**：因为训练集里“字面开心”和“语气开心”高度共现，模型很快学会了只听懂字面意思就直接按文本套话写情绪——一旦遇到带哭腔说“我真的太开心了”或冷笑说“那你可真棒”，它依然稳稳输出“说话人非常开心”。

**`SECap`**（Xu et al., `arXiv:2312.10381`）抓住根因动了精准手术：**强迫情感编码分支在隐空间里与语音文字内容统计解耦**。具体而言，`SECap` 将预训练语音编码器提取的特征一分为二，由情感投影器提取情感隐向量 $\mathbf{z}_{\mathrm{emo}}$，由文本内容编码器提取语音对应文字的内容向量 $\mathbf{z}_{\mathrm{txt}}$，在最小化情感描述生成损失的同时，引入信息瓶颈式的互信息惩罚——以 **CLUB（Contrastive Log-ratio Upper Bound，对比对数比上界）**估计器压低 $\mathbf{z}_{\mathrm{emo}}$ 与 $\mathbf{z}_{\mathrm{txt}}$ 之间的互信息：

$$
\min_{\theta}\;\mathcal{L}_{\mathrm{cap}}\!\bigl(Y_{\mathrm{cap}} \mid \mathbf{z}_{\mathrm{emo}}\bigr) + \lambda_{\mathrm{mi}}\,\hat{I}_{\mathrm{CLUB}}\!\bigl(\mathbf{z}_{\mathrm{emo}};\, \mathbf{z}_{\mathrm{txt}}\bigr), \qquad
\hat{I}_{\mathrm{CLUB}} = \frac{1}{N}\sum_{i=1}^{N}\left[
\ln q_\psi(\mathbf{z}_{\mathrm{txt},i} \mid \mathbf{z}_{\mathrm{emo},i})
- \frac{1}{N}\sum_{j=1}^{N} \ln q_\psi(\mathbf{z}_{\mathrm{txt},j} \mid \mathbf{z}_{\mathrm{emo},i})
\right] \tag{17-9}
$$

其中 $\mathcal{L}_{\mathrm{cap}}$ 为语言模型根据情感向量生成自然语言情绪描述的交叉熵损失，$\lambda_{\mathrm{mi}} > 0$ 为去词义惩罚系数，$N$ 为批内样本数，$q_\psi(\mathbf{z}_{\mathrm{txt}} \mid \mathbf{z}_{\mathrm{emo}})$ 为辅助变分条件分布网络（通常建模为对角高斯）。公式内部形成了一场精妙的极小极大博弈：第一项要求 $\mathbf{z}_{\mathrm{emo}}$ 足够丰富以准确写出细粒度情绪描述；第二项中，辅助网络 $q_\psi$ 拼命尝试从 $\mathbf{z}_{\mathrm{emo}}$ 里猜出说话人念了什么词，而情感编码器 $\theta$ 则反其道而行之，把一切只和字面内容相关的词义信息挤出 $\mathbf{z}_{\mathrm{emo}}$，直至同句正例对数似然与跨句随机负例对数似然持平（$\hat{I}_{\mathrm{CLUB}} \to 0$）。经过这道解耦隔离后，哪怕台词字面全是褒义词，模型也只能老老实实听着基频、停顿与气声写下真实情绪。

<details>
<summary>展开推导：CLUB 互信息上界的双阶段交替更新机理</summary>

真实的互信息 $I(\mathbf{z}_{\mathrm{emo}}; \mathbf{z}_{\mathrm{txt}})$ 在高维连续空间中难以直接积分计算，常规对比学习 InfoNCE 给出的是互信息**下界**（适用于最大化对齐，却无法直接最小化压低）。CLUB 的数学价值在于构造了一个可微的互信息**上界**估计：

1. **内层更新辅助网络 $\psi$**：固定情感编码器 $\theta$，最大化变分条件对数似然 $\frac{1}{N}\sum_{i=1}^{N}\ln q_\psi(\mathbf{z}_{\mathrm{txt}, i} \mid \mathbf{z}_{\mathrm{emo}, i})$，使 $q_\psi$ 尽可能逼近真实条件分布 $p(\mathbf{z}_{\mathrm{txt}} \mid \mathbf{z}_{\mathrm{emo}})$，从而收紧上界；
2. **外层更新情感编码器 $\theta$**：固定 $q_\psi$，沿梯度下降联合最小化 $\mathcal{L}_{\mathrm{cap}} + \lambda_{\mathrm{mi}}\,\hat{I}_{\mathrm{CLUB}}$，令同一样本的情感与内容特征不再比随机错配样本更相关。若省略内层更新导致 $q_\psi$ 欠拟合，上界会退化为无效噪声；因此两步必须按固定步频交替收敛。

</details>

![图 11-SVG-2：`emotion2vec` 双粒在线蒸馏、`SECap` CLUB 互信息去词义解耦与 `SD-Eval` 四维副语言评测基准全景](../figures/svg/svg_v3_v2_03_emotion2vec_secap.svg)

*图 11-SVG-2 以“上双栏 + 底部总评”呈现副语言表征到评测的完整闭环：上左 A 区为 `emotion2vec` 的句级+帧级双粒度在线师生自蒸馏；上右 B 区为 `SECap` 借助 `CLUB` 互信息上界剥离文本词义捷径的情感描述解耦流水线；底部 C 区锚定 `SD-Eval`（`7,303 句 · 8.76 h · 4 维度`：情绪、口音、年龄、环境）对话级基准评测面板。*

<a name="sec-17-3-3"></a>

### 17.3.3 多模态情感推理：`Emotion-LLaMA v1/v2`、`Omni-Emotion` 与核心语料口径

在真实视频通话和面对面交流里，单凭音频有时仍存在固有歧义（例如压抑哽咽与感冒鼻音高度相似），需要把声学韵律与面部微表情、肢体姿态联合归因。**`Emotion-LLaMA`**（Cheng et al., `arXiv:2406.11161`）及升级版 **`Emotion-LLaMA v2`**（`arXiv:2601.16449`）同步接入音频韵律编码器、局部面部动作单元/表情编码器与全局画面场景编码器，借助多模态情感指令集让语言主干先陈述音画两路各自观察到的微证据，再执行跨模态冲突消解（例如“嘴角勉强上扬但眉毛紧锁且声音发颤 → 强颜欢笑下的焦躁”）。**`Omni-Emotion`**（`arXiv:2501.09502`）则进一步面向通用视频全模态大模型强化精细面部与音频联合建模，将开放式情感推理无缝纳入统一多模态框架。

在使用经典情感语料训练或评测上述模型时，必须严守三项真实数据口径边界：第一，**`IEMOCAP`** 总计约 `12 h` 双人多模态表演，社区常用的四分类子集（常将兴奋并入高兴）不可直接冒充全库表现，且表演语音韵律普遍偏夸张；第二，**`MELD`**（`arXiv:1810.02508`）涵盖约 `1.3 万` 句、源自 `1,433` 场情景喜剧多方对话，富含上下文对话情绪流转；第三，**`MSP-Podcast v2.0`** 包含 **`264,705` 个**带情绪评定的自然播客说话轮次、总时长 **`409 h`**，更能检验模型在野外非表演语境下的泛化，但统计样本规模时须将“轮次数”与“独立说话人数”严格分开报告。

<a name="sec-17-3-4"></a>

### 17.3.4 `SD-Eval` 四维副语言评测基准与 `UA / WA / CCC` 指标防线

为了全面考验语音大模型是否真正听懂了“字面之外的副语言”并据此生成得体的对话回复，**`SD-Eval`**（Ao et al., `arXiv:2406.13340`）构造了面向口语对话理解的四维评测基准，覆盖**情绪（Emotion）、口音（Accent）、年龄（Age）与声学环境（Environment）**四个真实维度——在每道测试题里，用户说出的文字内容基本一致，但声音里携带的情绪、口音、年龄或背景环境（如雷雨、医院、嘈杂街头）会彻底改变助手应当给出的正确回应。

引用 `SD-Eval` 必须守住一条铁律：**严格区分评测集与训练集规模**——依据官方论文与仓内基准事实表核验，`SD-Eval` **测试集精确包含 `7,303` 句、总时长 `8.76 h`**，而其配套训练集规模为 `1,052.72 h`，两者在任何报表或实验说明中都不可混并！同时，对于开放对话回复常用大模型作自动裁判（LLM-as-a-Judge）的做法，必须锁定裁判模型版本号与固定提示词模板，防止上游 API 静默升级带来不可复现的分数漂移。

在底层情感指标汇报上，也必须同时列出 `WA`（加权准确率）与 `UA`（未加权平均召回率），以及连续情绪维度的 `CCC`（一致性相关系数）：

$$
\mathrm{WA} = \frac{\sum_{c=1}^{C} \mathrm{TP}_c}{\sum_{c=1}^{C} N_c}, \qquad
\mathrm{UA} = \frac{1}{C}\sum_{c=1}^{C}\frac{\mathrm{TP}_c}{N_c} \tag{17-10}
$$

其中 $C$ 为情感类别数，$N_c$ 为第 $c$ 类的真实样本总数，$\mathrm{TP}_c$ 为第 $c$ 类被正确召回的样本数。**10 秒口算识破 `WA` 陷阱**：设客服质检集有 `90` 条中性来电与 `10` 条愤怒投诉。一个偷懒模型闭着眼睛把全部 `100` 条全猜成“中性”，它的微平均准确率 `WA = 90 / 100 = 90%`，看似极高；但算一下宏平均 `UA = (90/90 + 0/10) / 2 = 50%`，愤怒类漏报率 `100%` 的致命缺陷立刻现形！

而评估效价与唤醒度等连续打分时，不能只看皮尔逊相关系数 $\rho$——哪怕模型把所有人的情绪得分系统性压低 `0.5` 分，$\rho$ 依然能拿到 `1.0` 满分。**一致性相关系数（CCC）**在分母中显式加入均值差平方 $(\mu_y - \mu_{\hat{y}})^2$ 与方差失配项，迫使预测分布与真值分布完全重合：

$$
\mathrm{CCC} = \frac{2\,\rho\,\sigma_y\,\sigma_{\hat{y}}}{\sigma_y^2 + \sigma_{\hat{y}}^2 + (\mu_y - \mu_{\hat{y}})^2} \tag{17-11}
$$

其中 $\rho$ 为预测值 $\hat{y}$ 与人类真值 $y$ 的皮尔逊相关系数，$\mu_y, \mu_{\hat{y}}$ 为两者均值，$\sigma_y, \sigma_{\hat{y}}$ 为两者标准差。只要预测存在恒定系统偏移（$\mu_{\hat{y}} \ne \mu_y$）或幅度坍缩（$\sigma_{\hat{y}} \ll \sigma_y$），`CCC` 分数就会立刻大幅扣减。

| 代表副语言系统 / 基准 | 核心结构与解耦机制 | 数据规模与口径核验 | 擅长场景与工程边界 |
|---|---|---|---|
| **`emotion2vec` / `emotion2vec+`**（`arXiv:2312.15185`） | `50 Hz` 句级+帧级双粒 EMA 自蒸馏（`~90M`） | 原基座 `262 h` 无标；`+` 版约 `4 万 h` 级扩展 | 兼捕瞬态笑声叹气与全局情绪；须严分原版与扩展版口径 |
| **`SECap`**（`arXiv:2312.10381`） | 情感/内容双路 + CLUB 互信息上界解耦 | 情感自然语言描述配对语料 | 有效遏制反讽与哭腔句偷看词义作弊；需稳定交替训练 $q_\psi$ |
| **`Emotion-LLaMA v1/v2`**（`2406.11161` / `2601.16449`） | 音频韵律 + 面部微表情 + 全局视觉融合 | `MELD / IEMOCAP` 等多模态情感指令集 | 擅长视听冲突归因与长推理；依赖同步视频画面 |
| **`Omni-Emotion`**（`arXiv:2501.09502`） | 视频全模态大模型精细面部+音频联合建模 | 多模态情感理解与归因评测集 | 融入通用视频 MLLM 生态；纯音频场景退化为单模态 |
| **`SD-Eval`**（`arXiv:2406.13340`） | 情绪 / 口音 / 年龄 / 环境四维对话响应评测 | **测试集 `7,303` 句 / `8.76 h`**（训练集 `1,052.72 h`） | 检验副语言到得体对话策略的闭环；自动裁判须锁版本 |

至此，我们已经分别掌握了第 9 章的“分清是谁”、第 10 章的“听懂背景发生了什么事件”，以及本章前三节的“听出情绪、反讽与副语言”。当这四股信息流在同一个真实房间里同时涌入麦克风时，孤立的单任务模型仍会各自为战——把四条轨道统一编织进一张带时间戳与因果关系的图结构，正是听觉场景分析的终极拼图。

---

<a name="sec-17-4"></a>

## 17.4 四轨听觉场景分析（ASA）与听觉场景图建构

<a name="sec-17-4-1"></a>

### 17.4.1 四轨听觉场景图（ASG）形式化定义与跨轨时间绑定

心理学先驱 Bregman 提出的**听觉场景分析（Auditory Scene Analysis, ASA）**指出，人类听觉皮层并不是把混在一起的声波当成单条流来读，而是实时将混合气压拆解成若干并行的“听觉流”，并推断它们之间的因果关系。面向现代全模态语音智能体，我们将完整场景理解形式化为一张**四轨听觉场景图（Auditory Scene Graph, ASG）**——同步追踪**是谁（说话人节点）、说了什么（话语内容）、什么情绪与反讽（副语言状态）以及背景发生了什么声学事件（环境事件轨）**（注意全书符号约定：时间起止点统一使用 $t^{\mathrm{start}}, t^{\mathrm{end}}$，绝不与连续流时间 $\tau$ 混用）：

$$
\mathcal{G}_{\mathrm{ASA}} = \Bigl(\mathcal{V}_{\mathrm{spk}},\;
\mathcal{E}_{\mathrm{utt}} = \bigl\{(s_k,\, w_k,\, t_k^{\mathrm{start}},\, t_k^{\mathrm{end}},\, \mathbf{e}_k)\bigr\},\;
\mathcal{E}_{\mathrm{bg}} = \bigl\{(c_m,\, t_m^{\mathrm{start}},\, t_m^{\mathrm{end}},\, \mathrm{snr}_m)\bigr\},\;
\mathcal{R}_{\mathrm{causal}}\Bigr) \tag{17-12}
$$

其中 $\mathcal{V}_{\mathrm{spk}}$ 为经声纹日志锁定的活跃说话人集合；$\mathcal{E}_{\mathrm{utt}}$ 为第 $k$ 条带时间戳的话语事件，绑定说话人身份 $s_k \in \mathcal{V}_{\mathrm{spk}}$、转写文字 $w_k$、起止时刻 $[t_k^{\mathrm{start}}, t_k^{\mathrm{end}}]$ 及经过说话人级 z-norm 校准后的副语言情感向量 $\mathbf{e}_k$（含情绪类、唤醒度、反讽置信度与非言语瞬态）；$\mathcal{E}_{\mathrm{bg}}$ 为第 $m$ 条由第 10 章 SED 模型检出的背景声学事件，记录类别 $c_m$、起止时刻与局部信噪比 $\mathrm{snr}_m$；$\mathcal{R}_{\mathrm{causal}}$ 为跨越话语轨与背景轨的有向因果关联边（如“火警响起 → 说话人停顿并高声呼吁撤离”）。

判断某条情绪突变话语 $k$ 与某条背景突发事件 $m$ 是否构成实时触发关系，不能只靠整段摘要里的关键词共现，而须以时间轴上的**跨轨重叠度 $\mathrm{IoU}_{\mathrm{ovl}}$** 与先后偏移 $\Delta t_{k,m} = t_k^{\mathrm{start}} - t_m^{\mathrm{start}}$ 做硬几何校验：

$$
\mathrm{IoU}_{\mathrm{ovl}}(k, m) = \frac{\max\!\bigl(0,\; \min(t_k^{\mathrm{end}}, t_m^{\mathrm{end}}) - \max(t_k^{\mathrm{start}}, t_m^{\mathrm{start}})\bigr)}
{\max(t_k^{\mathrm{end}}, t_m^{\mathrm{end}}) - \min(t_k^{\mathrm{start}}, t_m^{\mathrm{start}})} \tag{17-13}
$$

其中分子为话语区间 $[t_k^{\mathrm{start}}, t_k^{\mathrm{end}}]$ 与背景事件区间 $[t_m^{\mathrm{start}}, t_m^{\mathrm{end}}]$ 的交集时长，分母为两者的并集跨度。当背景警报先于说话人情绪骤升 `0.2～1.5 s` 响起且 $\mathrm{IoU}_{\mathrm{ovl}} > 0$ 时，因果图边即可稳健建立“背景突发事件触发说话人中断”的逻辑链接。

![图 11-SVG-1：四轨听觉场景分析（ASA）并行解耦视图与说话人级 z-norm 去偏前后对比](../figures/svg/svg_v3_v2_02_dpi_asa_scene.svg)

*图 11-SVG-1 采用左右双栏布局：左侧为四轨听觉场景分析（ASA）并行解耦视图，将混合声波同步拆分为说话人身份、文本词面、副语言/反讽与背景声学事件四条并行轨以规避 DPI 文本漏斗；右侧为说话人级 z-norm 去偏前后对比，线上借助开场 `5～10 s` 滑动窗口估计个体基线，消除高音平静说话人被全局门限误判为愤怒的基线混叠。*

<a name="sec-17-4-2"></a>

### 17.4.2 双真实冲突场景 8 秒四轨走查

把式 `(11-12)` 放到两个极具代表性的 `8.0 s` 复杂声场里逐秒走查，能立刻看清四轨协同为何远胜各自为战的单模块拼盘。

**场景 A · 三人冲突会议抢话叠加建筑火警渐强（`[0.0, 8.0] s`）**。会议室内 `SPK_A`、`SPK_B`、`SPK_C` 围绕预算争论，同时走廊火警在 **`3.2 s`** 突然拉响并持续增强：

| 时间窗口 | 轨 1 · 说话人身份（Diarization） | 轨 2 · 发言文字（ASR） | 轨 3 · 副语言情绪（z-norm 校准） | 轨 4 · 背景事件（SED）与因果边 $\mathcal{R}_{\mathrm{causal}}$ |
|---|---|---|---|---|
| `0.0–3.0 s` | `SPK_A` 单人 | “三季度研发预算我们还是维持原案……” | 基频平稳（$z_{f_0} = +0.2\sigma$），语速正常，中性 | 空调低频稳态底噪（`-28 dBFS`），无告警 |
| `3.0–5.2 s` | `SPK_A ∩ SPK_B` 双人重叠抢话 | `A`: “等等别打断——” / `B`: “不行，现在必须……” | `SPK_B` 基频骤升 **`+45 Hz`**（$z_{f_0} = +2.8\sigma$），高唤醒焦躁 | `3.2 s` 起检出 **`+6 dB` 双音高频火警**持续鸣响（当前 `3.0–5.2 s` 窗口内交并比 $\mathrm{IoU}_{\mathrm{ovl}} = 2.0/2.2 \approx 0.91$；若按火警全程 `[3.2, 8.0] s` 计算则为 `0.40`） |
| `5.2–8.0 s` | `SPK_C` 接入，`A/B` 戛然停顿 | `C`: “别吵了！门外着火警报响了，快撤！” | `SPK_C` 极高唤醒紧迫声门（$z_{f_0} = +3.1\sigma$），伴急促吸气 | 火警持续 + `6.4–7.8 s` 密集**推椅摩擦与急促脚步声** → 因果边锁定“火警触发会议中止撤离” |

如果系统只跑纯 ASR + 会议纪要摘要，它会把这段录音总结成“A 与 B 讨论了三季度预算分歧，C 提议暂停”，完全错失火警与人员撤离这一最高优先级的物理事实；而四轨听觉场景图在 `5.2 s` 前后将火警轨、基频突升轨与推椅撤离轨绑定，能够立刻驱动实时智能体切换至应急安全播报模式。

**场景 B · 四人餐馆反讽争执叠加餐具坠落：Diarization Swap 链式认知故障**。假设餐馆圆桌前 `SPK_A` 用低沉拖腔反讽 `SPK_B`：“你定的这家店可真划算啊”，就在最后一秒旁桌传来一声响亮的陶瓷盘子碎裂声，导致说话人日志在重叠杂音里发生一次**说话人标签对调（Diarization Swap）**，错把 `SPK_A` 的反讽句归到了 `SPK_B` 名下。结果立刻引发三连环认知雪崩：第一，系统拿 `SPK_B` 的高音基线去给 `SPK_A` 的低沉男声做 z-norm，算出极端负标准分并误判为“悲伤自责”；第二，对话归因反转成“B 在自我嘲讽”；第三，后端智能体据此给出完全站错队的调解回复。这一反例直接呼应了卷一第 9 章强调的 `Powerset` 纯净单人声纹掩码与 `tcpWER` 时间容差评测——**说话人归属精度是四轨场景图绝不可松动的地基**。

<a name="sec-17-4-3"></a>

### 17.4.3 六类高频副语言与听觉场景失效剖面诊断表

在将副语言与场景理解能力投入生产前，以下六类高频故障几乎覆盖了 `80%` 以上的线上错判现场，可作为回归测试的必检清单：

| 失效剖面编号与场景 | 典型诱发输入示例 | 朴素系统出错表现 | 根因定位与工程根治手段 |
|---|---|---|---|
| **F1 · 背景声景策略盲区**（`SD-Eval test-env`） | 暴雨雷鸣或救护车警笛背景里问“现在出门散步合适吗？” | 只读文字答“天气不错可以去走走” | 缺背景 SED 轨注入场景图 → 联合 $\mathcal{E}_{\mathrm{bg}}$ 与话语执行条件决策 |
| **F2 · 年龄画像机械复读**（`SD-Eval test-age`） | 7 岁高基频童声问“为什么天会打雷？” | 要么给出满屏麦克斯韦方程，要么生硬回复“检测到你是儿童” | 缺语用降维指令对齐 → 在 SFT 中按年龄画像隐式调整解释粒度与语速 |
| **F3 · 口音叠加犹豫致字面跑偏**（`VoiceBench` / `SD-Eval test-acc`） | 非母语口音夹杂 `uh` 犹豫念出 `"placebo"` | 级联 ASR 误转成 `"please bow"`，后续回答彻底离题 | 过早丢弃原始声学特征 → 让 Thinker 直接看连续音频帧联合上下文纠错 |
| **F4 · 同句反讽文本劫持**（`toy13` / `sarcasm_zh_ironic`） | 前导轻叹 + 低平降调念出“行啊，那你可真棒！” | 文本权重越过临界 $\alpha^*$，高置信误判真诚夸奖 | 文本先验压过韵律 → 引入 `SECap` CLUB 去词义解耦与声学锚定推理 |
| **F5 · 跨性别未校准情绪偏置** | 低沉男声基频升至 `130 Hz` vs 高音女声降至 `180 Hz` | 绝对基频比大小，将激动男声判为悲伤、低落女声判为兴奋 | 缺个体基线参照 → 强制启用说话人级 z-norm（式 `11-6`）挽回 `>15 pp` `UA` |
| **F6 · 多方场景说话人互换雪崩** | 餐馆嘈杂声中 4 人抢话发生 `Diarization Swap` | 把 A 的反讽怒气张冠李戴给 B，且用错 z-norm 基线 | 重叠帧污染声纹 → 前端坚持 `Powerset` 纯净单人掩码与 `tcpWER` 回归 |

---

<a name="sec-17-5"></a>

## 17.5 交互微仿真实战、失效边界总表与配套练习

<a name="sec-17-5-1"></a>

### 17.5.1 交互微模拟器 `Sim-17` 与 `toy13` 双轨实战

展开下方内嵌交互微模拟器 **Sim-17（音频反讽推理与 Audio-CoT / SARSteer 仿真器）**，实听 4 段中英同句真诚/反讽对照 WAV，调节**音高反差系数**、**句末拉长倍数**、**文本先验偏差强度**与 **`SARSteer` 转向强度 $\alpha$**，实时观察 `Text-Only (Audio-Blind)`、`Audio-CoT` 与 `SARSteer` 三条推理管线在式 `(11-7)` 文本劫持临界前后的概率分叉（合成信道下式 `(11-2)` `81.13%` 信息蒸发与式 `(11-3)` 有噪 `0.601 vs 0.151 bit` 精确复现见 [`codes/chapters/ch01/core/rate_mismatch.py`](../codes/chapters/ch01/core/rate_mismatch.py)）：

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?embed=1" data-sim-title="Sim-17 音频反讽推理与 Audio-CoT / SARSteer 仿真器">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-17 音频反讽推理与 Audio-CoT / SARSteer 仿真器
      <span class="sim-embed-sub">按需加载 · 试听 4 段中英真诚/反讽对照 WAV，实时调节音高反差系数、句末拉长倍数、文本先验偏差强度与 SARSteer 转向强度 α，直观看清同句反讽翻转与正交纠偏（合成信道下 81.13% DPI 信息蒸发由 ch01 rate_mismatch.py 复现）</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **动手剧本（[全屏打开 Sim-17](../assets/readme/lab/sim17_audio_reasoning_sarcasm.html) 与 `toy13`）**
>
> 1. **在 Sim-17 实听 4 段 WAV 并验证三管线翻转**：先在样本区切换播放 4 段中英同句真诚/反讽 WAV（中文 `303 Hz` vs `139 Hz`、英文 `245 Hz` vs `109 Hz`）；再依次点击顶部 3 个预设按钮——“反例 A：强文本先验劫持（Audio-Blind 误差 > 95%）”“反例 B：长链 TSR 倒置扩展（Audio-CoT 跌破 50%）”“正例 C：SARSteer 正交甜点（α=1.20 纠偏零漂移）”；随后手动拖动**音高反差系数**、**句末拉长倍数**、**文本先验偏差强度**与 **`SARSteer` 转向强度 $\alpha$**，观察 `Text-Only`、`Audio-CoT` 与 `SARSteer` 三管线判别结果如何跨临界翻转。
> 2. **在终端复现合成信道 DPI 与实跑 `toy13`**：运行 [`codes/chapters/ch01/core/rate_mismatch.py`](../codes/chapters/ch01/core/rate_mismatch.py) 精确复现合成信道下无噪 `81.13%` 信息蒸发与有噪 `0.601 vs 0.151 bit` 对账；运行 `.venv/bin/python scripts/omni_lab.py toy 13` 核对默认输出（真诚 `f0 = 266.7 Hz, 停顿 4.2%, 反讽分 0.00` vs 反讽 `f0 = 137.9 Hz, 停顿 18.4%, 反讽分 0.84`）；再运行 `.venv/bin/python codes/toys/toy13_sarcasm_audio_blind.py --in your_ironic.wav` 用自录语音检验反讽反转，并执行 `--student` 完成 `E07-01` 对称 InfoNCE 编程验收（题目入口与填空存根见 [`codes/chapters/ch07/chapter07_experiments.py`](../codes/chapters/ch07/chapter07_experiments.py) 与 [`codes/chapters/ch07/student/stubs.py`](../codes/chapters/ch07/student/stubs.py)）。

<a name="sec-17-5-2"></a>

### 17.5.2 全章核心机制失效边界与工程补救总表

| 核心机制 | 一句话可证伪失效边界 | 工程替代或补救手段 |
|---|---|---|
| **纯文本级联对话管道** | 在 `[教学合成例 · 25% 反讽率二元对称信道]` 下，即便 `0% WER` 仍蒸发 `81.13%` 意图互信息且准确率硬封顶 `75%` | 改用连续声学特征直连的全模态 Thinker 或至少透传副语言/事件旁路标签 |
| **绝对基频跨人情感分类** | 男声激动 `130 Hz` 低于女声低落 `180 Hz`，裸特征跨性别完全判反、跨域 `UA` 掉 `>15 pp` | 执行说话人级 z-norm（式 `11-6`），在线滑动维护个体均值与标准差基线 |
| **高文本权重的声文融合** | 当 $\Delta_a = 1, \Delta_t = 3$ 时，文本权重仅达 `30%`（超过临界 `0.25`）即在反讽句上全错 | 在副语言模块引入 `SECap` CLUB 去词义解耦（式 `11-9`），对话侧引入声学锚定思考 |
| **仅用整句池化做情感表征** | `6 s` 话语中仅持续 `200 ms` 的冷笑或叹息被整句平均稀释，导致瞬态副语言漏检 | 采用 `emotion2vec` `50 Hz` 句帧双粒表征（式 `11-8`）保留局部瞬态分辨率 |
| **单报 `WA` 或皮尔逊 $\rho$ 验收 SER** | `90` 中性 + `10` 愤怒全猜中性仍得 `WA = 90%`；整体偏低 `0.5` 分仍得 $\rho = 1.0$ | 离散任务强制并报 `UA` 与 `Macro-F1`，连续维度强制使用 `CCC`（式 `11-11`） |
| **孤立单轨模块处理多方冲突** | 单看文字漏掉建筑火警撤离事实，或因 `Diarization Swap` 触发情绪归属与 z-norm 双重错乱 | 构建四轨听觉场景图 $\mathcal{G}_{\mathrm{ASA}}$（式 `11-12`），锁定 `Powerset` 纯净声纹与跨轨 $\mathrm{IoU}_{\mathrm{ovl}}$ |

> **跨章接力棒 → 第 12 章**：至此，第 10 章与第 11 章共同证明了现代语音大模型不可退回“只读纯文字”的级联老路——它必须直接听清环境事件、音乐结构、副语言韵律乃至多人冲突场景的连续声学特征。可一旦把每秒数百甚至上千个音视频连续特征直接塞进千亿参数大语言模型，序列长度爆炸、音画时空错位、纯文本智商塌方（语音税）与显存悬崖四座大山会立刻扑面而来。下一章（第 12 章）将正式揭开全模态语言模型主干（Thinker）的机盖，逐一拆解多帧率前端张量账、三维交错位置编码（3D TMRoPE）、稀疏专家分模态路由与混合线性注意力（Gated DeltaNet）四大核心机制。

<a name="sec-17-5-3"></a>

### 17.5.3 本章核心练习题干（E11-01 ～ E11-05）

> 以下为本章 5 道防剧透核心题干（完整分步解析与参考数值见卷七对应独立习题册 `E11-01` ～ `E11-05` 概念锚点）。

<div id="q-e11-01"></div>

1. **`E11-01`（DPI 合成基准与有噪信道验算）**：在 `[教学合成例 · 25% 反讽率二元对称信道]` 下，依据式 `(11-1)` 与 `(11-2)` 手算无噪极限中纯文本保留的互信息与 `81.13%` 损失率，并验证当反讽率升至 `50%` 时纯文本互信息为何归零；再依据式 `(11-3)` 计算 $\epsilon_a = 0.10, \epsilon_w = 0.05$ 时两路信道的有效互信息比值，并说明为何该 `81.13%` 不可直接宣称为真实开放域对话的绝对准确率。
   <details><summary>可选思路提示</summary>先求 $p_{\mathrm{eff}} = 0.25 \times 0.95 + 0.75 \times 0.05 = 0.275$；声学通道利用 2×2 联合概率表求边缘 $P(A=1)=0.30$ 与 $P(A=0)=0.70$ 再求后验二元熵加权。</details>

<div id="q-e11-02"></div>

2. **`E11-02`（说话人级 z-norm 消除跨性别偏置）**：设男声基线 $\mu_A = 100\ \mathrm{Hz}, \sigma_A = 10\ \mathrm{Hz}$ 激动升至 `130 Hz`，女声基线 $\mu_B = 220\ \mathrm{Hz}, \sigma_B = 20\ \mathrm{Hz}$ 低落降至 `180 Hz`。依据式 `(11-6)` 分别计算两者的 $z_s$ 分数并对比归一化前后的排序反转；若一段实时通话刚接通仅 `1.2 s`、尚未收集到足够中性语音，提出一种避免冷启动误判的工程折中策略。
   <details><summary>可选思路提示</summary>分别代入 $(x-\mu_s)/\sigma_s$ 得 `+3.0` 与 `-2.0`；冷启动期可先用性别/声道先验均值做贝叶斯收缩平滑，随通话时长增长平滑过渡至个体在线均值。</details>

<div id="q-e11-03"></div>

3. **`E11-03`（反讽文本劫持临界与 `SECap` CLUB 解耦）**：给定反讽句声学边距 $\Delta_a = 1$、文本误导边距 $\Delta_t = 3$，依据式 `(11-7)` 求出临界文本权重 $\alpha^*$ 并计算 $\alpha = 0.30$ 时的融合净分；随后结合式 `(11-9)` 解释为何 `SECap` 需要采用 CLUB 互信息上界而非 InfoNCE 下界来防止情感编码器偷看字面词义。
   <details><summary>可选思路提示</summary>InfoNCE 是互信息下界，最小化下界无法保证真实互信息被压低；CLUB 提供可微上界，并通过内层更新辅助网络 $q_\psi$ 收紧上界后再外层压低互信息。</details>

<div id="q-e11-04"></div>

4. **`E11-04`（`emotion2vec` 口径辨析、`SD-Eval` 防线与 `UA / WA / CCC` 检验）**：某不平衡情感测试集含 `90` 条中性、`10` 条愤怒。若系统将全部 `100` 条均预测为中性，依据式 `(11-10)` 分别计算 `WA` 与 `UA`；若连续唤醒度预测恒比真值偏低 `0.5`（均值差 `0.5`、两者标准差均为 `0.5`、皮尔逊相关系数 $\rho = 1.0$），依据式 `(11-11)` 计算 `CCC` 跌落幅度，并说明汇报 `emotion2vec` 与 `SD-Eval` 成绩时必须核查哪两项口径边界。
   <details><summary>可选思路提示</summary>将 $\rho=1, \sigma_y=\sigma_{\hat{y}}=0.5, \mu_y-\mu_{\hat{y}}=0.5$ 代入式 `(11-11)` 得 $0.50 / (0.25+0.25+0.25) = 2/3 \approx 0.667$；口径边界分别对应 `262 h` 原基座 vs `4 万 h` `emotion2vec+`，以及 `SD-Eval` `7,303` 句 / `8.76 h` 测试集 vs `1,052.72 h` 训练集。</details>

<div id="q-e11-05"></div>

5. **`E11-05`（四轨听觉场景图与跨轨重叠度排障）**：在会议室火警场景中，话语抢话段为 `[3.0, 5.2] s`，背景火警段为 `[3.2, 5.8] s`。依据式 `(11-13)` 计算两者的跨轨时间重叠度 $\mathrm{IoU}_{\mathrm{ovl}}$；结合式 `(11-12)` 与场景 B，分析一次 `Diarization Swap` 为何会同时污染说话人归属、z-norm 情绪判定与最终对话决策三条链路。
   <details><summary>可选思路提示</summary>交集区间为 `[3.2, 5.2] s`（长 `2.0 s`），并集区间为 `[3.0, 5.8] s`（长 `2.8 s`），比值为 `2.0 / 2.8 ≈ 0.714`。</details>

---

## 延伸阅读与核心文献

1. **信息论与语音副语言核心模型**：Ma, Z. et al. (2024), *emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation* (`arXiv:2312.15185`); Xu, Y. et al. (2024), *SECap: Speech Emotion Captioning with Large Language Model* (`arXiv:2312.10381`); Cheng, Z. et al. (2024), *Emotion-LLaMA: Multimodal Emotion Recognition and Reasoning with Instruction Tuning* (`arXiv:2406.11161`); *Emotion-LLaMAv2 and MMEVerse* (`arXiv:2601.16449`); *Omni-Emotion: Extending Video MLLM with Detailed Face and Audio Modeling for Multimodal Emotion Analysis* (`arXiv:2501.09502`).
2. **副语言语料与口语对话基准**：Poria, S. et al. (2019), *MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations* (`arXiv:1810.02508`); Busso, C. et al. (2008), *IEMOCAP: Interactive Emotional Dyadic Motion Capture Database* (LREC / Language Resources and Evaluation); Lotfian, R. & Busso, C. (2019), *Building Naturalistic Emotionally Balanced Speech Corpus by Retrieving Emotional Speech from Existing Podcast Recordings (MSP-Podcast)* (IEEE TAC); Ao, J. et al. (2024), *SD-Eval: A Benchmark Dataset for Spoken Dialogue Understanding Beyond Words* (`arXiv:2406.13340`); Chen, Y. et al. (2024), *VoiceBench: Benchmarking LLM-Based Voice Assistants* (`arXiv:2410.17196`).
3. **听觉场景分析与跨章节多说话人关联**：Bregman, A. S. (1990), *Auditory Scene Analysis: The Perceptual Organization of Sound* (MIT Press); Cheng, P. et al. (2020), *CLUB: A Contrastive Log-ratio Upper Bound of Mutual Information* (ICML 2020); Han, J. et al. (2024), *DiariZen* (`arXiv:2409.09408`); Medennikov, I. et al. (2025), *Streaming Sortformer* (`arXiv:2507.18446`); von Neumann, T. et al. (2023), *MeetEval* (`arXiv:2307.11394`).
