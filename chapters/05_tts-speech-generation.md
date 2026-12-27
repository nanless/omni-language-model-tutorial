# 第 5 章 · 语音合成、零样本克隆、流匹配与对话式发声

🌐 **简体中文** ｜ [English](../chapters_en/05_tts-speech-generation.md)

> **预计精读耗时**：约 45 分钟（速览核心主干约 18 分钟）｜**前置门槛**：[第 0 章](00_math-foundations.md)信号与注意力、[第 3 章](03_neural-codecs-tokenizers.md)离散编解码、[第 4 章 §4.1–§4.2](04_asr-translation-speaker.md#sec-4-1) CTC 对齐与 `Post-ASR ITN`。
>
> **LLM 工程师快速差分通道**
>
> - **可快速略过（与文本 LLM 同构）**：标准因果 Transformer 解码、温度 Softmax 与基础重复惩罚框架。
> - **本章真正新增的声学壁垒**：① 高帧率音频连续多帧高度自相似，暴露偏差会分化为**低熵卡带复读**与**高熵漏字**，须配步级熵与光标监控（§5.1）；② **OT-CFM 流匹配 + Sway Sampling + Dual-CFG** 在连续声谱空间用 2～16 步并行雕琢波形，过冲 $w_{\mathrm{cfg}} > 3.5$ 会直接引发削波金属声（§5.2，全书流匹配核心主讲）；③ **句级标点切分**与**双向流式交错输入**的 300–500 ms 首包鸿沟（§5.1.3 末）；④ 与第 4 章 `Post-ASR ITN` 严格互逆的**前 TTS 文本卫生层**（§5.3）及同人同句情感解耦（§5.4）。

想象一句普通的话：“行啊，那你可真棒”。低沉男声放慢拖腔念出是冷嘲热讽，清亮女声轻快上扬则是真诚夸赞——文字一字未改，背后的梅尔谱、基频轨迹与停顿节奏却判若云泥。[第 4 章](04_asr-translation-speaker.md)解决“连续声波 → 离散文本”的多对一归约，本章直面完全相反的**一对多逆问题**：只凭 `3 秒` 参考音频，把任意文本合成为听得清、像本人、起播快、少出错的连续人声。现代零样本 TTS 绕开传统五段式级联误差，收敛为**自回归/混合流式（§5.1）**与**非自回归流匹配/掩码生成（§5.2）**两条主干，再经**前 TTS 文本卫生（§5.3）**、**属性解耦与多人播客（§5.4）**以及**四维奖励接口（§5.5）**闭环。连续无 Tokenizer 路线归口[第 17 章](17_continuous-and-diffusion-audio-lm.md)，强化学习算法归口[第 13 章 §13.2](13_audio-reinforcement-learning.md#sec-13-2)，全量生态榜单与商业价目见课程站 [`ecosystem.html#tab-sota`](../site/ecosystem.html#tab-sota) 与 [`HB-02 §4`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-4)。

> **最小操作指标盒（TTS 四组评测速查，完整协议见[第 15 章 §15.4](15_evaluation-benchmarks-selection.md#sec-15-4)）**
>
> - **可懂度 `WER` / `CER`（%，$\downarrow$）**：由固定参考 ASR（英 `Whisper-large-v3`、中 `Paraformer-zh`）回译打分；跨系统对比须锁定同一识别器与规整脚本。
> - **音色相似度 `SIM-o` vs. `SIM-r`（$[-1,1]$，$\uparrow$）**：均由 `WavLM-large` 提取嵌入；`SIM-o` 对照原始参考音，`SIM-r` 对照编解码重建音，后者因叠上同一压缩滤镜会被人为拉高。
> - **主观代理 `UTMOS` / `TTSDS2`（$\uparrow$）**：`TTSDS2` 用 2-Wasserstein 分布距离贴近真人听测（`2506.19441`），二者均不可替代同组盲听 MOS 或 CMOS。
> - **首包延迟 `TTFA`（`ms`，$\downarrow$）与稳态实时率 `RTF`（$\downarrow$）**：`RTF < 1` 才快于实时，分母只按本块新增可播音频时长归一化，不含重复前瞻帧。

---

<a name="sec-5-1"></a>

## 5.1 自回归语音合成与混合流式架构：从 VALL-E 到 Qwen3-TTS 与 CosyVoice 3

从零搭建零样本语音合成系统，把文字变成像真人的音频，要依次答好四个问题：怎样念准符号与多音字（§5.3）、怎样只听 `3 秒` 参考音就“像本人”（上下文续写或全局音色前缀）、怎样把离散文字变成连续声波（逐帧自回归或并行流匹配），以及怎样防卡带复读或金属爆音。

<a name="sec-5-1-1"></a>

### 5.1.1 物理与信息论直觉：暴露偏差为何引发“卡带”与“漏字”

把语音合成想成即兴朗诵。非自回归模型先定好整句拍子再整体填色，工整但语调易偏平；自回归语音语言模型像真人边念边听自己上一秒的声音，能自然安排换气、轻重读和停顿。

这份自由度的代价是**暴露偏差（Exposure Bias）**。训练期采用教师强制，每一步看到的都是标准历史语音 token；线上推理却只能顺着自己上一步采样出的偏斜 token 往下续写。在 `75 Hz` 等高帧率编解码器中，相邻帧原本高度相似，微小抖动会向两个极端分裂：若生成片段碰巧与前文雷同，模型越听越像在复读，概率坍塌到单点，陷入**低熵复读循环（卡带）**；若滑进训练未见的陌生状态，词表概率被摊平，注意力光标失焦跳过实词，酿成**高熵漏字**。

<a name="sec-5-1-2"></a>

### 5.1.2 两条自回归工程主线与代表选型

![图107 零样本语音合成三大架构从左到右并排对照：AR 暴露偏差、并行 OT-CFM 直线流与并行 MaskGCT](../figures/fig107_concept_ar_vs_cfm_maskgct.png)

图 107 并排拆出零样本合成的三条骨架：三者共用 `3 s` 参考音与文本输入，分水岭在生成顺序——左栏 AR 逐帧依赖前步输出并传递暴露偏差，中栏 OT-CFM 沿直线速度场整句并行积分，右栏 MaskGCT 按余弦掩码率分轮解蔽离散码。

![图 5-ARCH-1：自回归与流式声学 TTS 旗舰架构对照（CosyVoice 2/3 / Qwen3-TTS / VALL-E）](../figures/svg/svg_arch_ch05_cosyvoice3_qwen3tts_pipeline.svg)

*图 5-ARCH-1 对照三代自回归与混合流式 TTS 拓扑：从初代整句级 AR+NAR（`VALL-E/2`），演进至 `5:15` 双向流式 25 Hz 单码本配分块因果流匹配（`CosyVoice 2/3`），再至 12.5 Hz 双轨 MTP 因果卷积直出波形（`Qwen3-TTS-12Hz`）。*

**三代自回归旗舰 1-2-1 架构剖析**：

- **一条演进主线**：三条架构围绕“**怎样在保留零样本自然韵律的同时，把首包延迟从整句秒级压进 `100–150 ms`**”逐代解开瓶颈。
- **两组关键对比**：① **整句 AR+NAR（`VALL-E / VALL-E 2`）vs. 混合流式 AR+CFM（`CosyVoice 2/3`）**——初代 `VALL-E` 先用自回归解码器吐完整句主码本 `CB1`，再靠 7 轮整句非自回归补齐残差 `CB2..8`，虽然奠定了 3 秒离散续写范式（`VALL-E 2` 再补 RAS 抑制复读），却只能整句出声；`CosyVoice 2/3` 改用单一 `25 Hz` 有限标量量化（FSQ）语义码配 `5:15` 双向流式交错输入，后端接分块因果 OT-CFM 声学解码与 HiFTNet 流式声码器，首包直降至 `150 ms`（并支持可微奖励对齐 DiffRO）。② **混合流式 CFM vs. 纯离散双轨直出（`Qwen3-TTS-12Hz`）**——`Qwen3-TTS-12Hz` 在 `12.5 Hz` 双轨主干上同步产出主语义码 `CB0` 与 15 层多步预测残差码（MTP），再由轻量化因果卷积 `Code2Wav` 一步直出 `24 kHz` 波形，省去多步 ODE 积分且原生适配 vLLM（同系列亦保留 `25 Hz` 单码本 + 分块 CFM 版作声学对照）。
- **一句选型边界**：追求高并发 vLLM 复用与极低 `100 ms` 级首包优先 `Qwen3-TTS-12Hz`；看重中文细粒度韵律微调与开源 `0.5B` 流式生态则选 `CosyVoice 2/3`（须严格区分闭源 1.5B 与开源 `0.5B-2512`）。

工程上，自回归与混合流式 TTS 收敛为**纯离散 Codec AR**（主干直接预测离散语音 token，由因果卷积直出波形、免多步 ODE，原生契合 vLLM）与**混合流式 AR + 因果流匹配**（主干先吐低帧率语义码，再由分块因果流匹配补全声学细节）。下表保留 5 个代表架构锚点；完整开源/商业价目、退市记录与四层许可矩阵（`L03/L05/L10/L16/L22/L24`）归口 [`ecosystem.html#tab-license`](../site/ecosystem.html#tab-license)：

| 代表体系（状态与许可） | 路线与语音表示 | 核心工程特性 | 代表延迟 / 精度口径 |
|---|---|---|---|
| **Qwen3-TTS-12Hz**（开源，**Apache-2.0**；同系列另含 **`25Hz`** 单码本 + 分块流匹配版） | 纯离散双轨 AR，`12.5 Hz`（1 语义 + 15 RVQ）；`25Hz` 版走混合流式 CFM | `12Hz` 因果卷积直出波形、免多步 ODE 且原生适配 vLLM；`25Hz` 版对照分块流匹配路线 | 官方单并发首包 `0.6B = 97 ms`（`93 + 4`），`1.7B = 101 ms` |
| **CosyVoice 3**（1.5B 闭源 / `0.5B-2512` **Apache-2.0**） | 混合流式，`25 Hz` 有限标量量化 FSQ + 分块因果 CFM | 上下文续写 + 可微奖励对齐 DiffRO/RL；区分闭源 1.5B 与开源 0.5B | CosyVoice 2 实测 `150 ms`（2-token 前瞻）；1.5B RL `ZH 0.71%` |
| **FireRedTTS-2** / **MOSS-TTS**（**Apache-2.0**） | `12.5 Hz` 因果离散 AR（双 Transformer / MOSS Tokenizer） | 原生长对话上下文、多说话人播客与跨轮音色锚定 | FireRedTTS-2 首包约 `140 ms`；Seed-TTS-Eval `ZH 1.14% / EN 1.95%` |
| **Fish Audio S2-Pro / Drama 3**（`L10` 分化） | 纯 LLM 双层离散 AR + `44.1 kHz` 流式声码器 DAC | 强多语克隆与戏剧表现力 | `S2-Pro` 为 Research License，`Drama 3` 为 FACL（`<$500k` 营收） |
| **VibeVoice-Realtime-0.5B** / **Kyutai Pocket TTS** | 轻量连续流式 AR（`7.5 Hz` / CALM，Pocket 为门控 CC-BY-4.0） | 打破离散量化上限，面向纯 CPU 与轻量流式 | Pocket 100M 纯 CPU `6×` 实时、首包约 `200 ms`；详见第 17 章 |

<a name="sec-5-1-3"></a>

### 5.1.3 核心数学推导：零样本续写、步级熵与 RAS、流式 TTFA 预算

#### 核心式 1：上下文声学续写条件概率（`E05-03`）

零样本克隆最直接的做法，是把参考文本 $\mathbf{w}_p$ 与目标文本 $\mathbf{w}_y$ 拼接，再把 3～5 秒参考语音的离散码 $\mathbf{a}_{1:T_p}^{(p)}$ 拼在音频前缀，让模型把目标句当作“同一个人继续往下念”来逐帧续写。参考文本 $\mathbf{w}_p$ 不可省，模型须对照“参考字 ↔ 参考声”校准吐字习惯与语速。先把参考时长 $D_p$ 与目标时长 $D_y$（秒）按编解码帧率 $f_r$（`Hz`）换算为整数帧数 $T_p = \mathrm{round}(D_p f_r)$、$T_y = \mathrm{round}(D_y f_r)$，目标语音联合概率按时间步连乘：

$$
P_{\theta}\!\left(\mathbf{a}_{1:T_y} \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}\right) = \prod_{t=1}^{T_y} P_{\theta}\!\left(a_t \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}, \mathbf{a}_{<t}\right) \tag{5-1}
$$

式中 $a_t$ 为第 $t$ 步待预测语音码，$\mathbf{a}_{<t}$ 为前 $t-1$ 步历史语音码，$\theta$ 为自回归权重参数。

**15 秒纯整数心算**：取参考文本 `15` 词、目标文本 `20` 词，参考音频 `4 s`、目标语音 `4 s`。在 `50 Hz` 下参考音占 `200` 帧、目标占 `200` 帧，总步数 `435`（参考侧占 `215/435 ≈ 49%`）；把帧率压到 `12.5 Hz` 后参考与目标各缩至 `50` 帧，总步数直降到 `135`（二次注意力缩为约 `1/10`）；若再改用 `32` 步全局音色前缀省掉参考文本与逐帧提示，总步数仅剩 `32 + 20 + 50 = 102` 步（`E05-03` 在 `5 s / 4 s` 下算得相对 `12.5 Hz` 拼接再省 `51.85%` 二次注意力）。注意上下文续写会把参考音尾部的底噪和参考转写错字原样带入目标句（提示泄漏）。

<details data-pdf-mode="open-compact"><summary>推导证明：提示拼接步数占比与全局说话人前缀二次注意力节约（式 5-2、5-3，E05-03）</summary>

记参考与目标文本长度为 $L_{\mathrm{txt},p}, L_{\mathrm{txt},y}$，参考与目标声学帧数为 $T_p, T_y$，拼接总步数 $S_{\mathrm{concat}}$ 与提示步数占比 $r_{\mathrm{prompt}} \in [0, 1)$ 为：

$$
S_{\mathrm{concat}} = L_{\mathrm{txt},p} + L_{\mathrm{txt},y} + T_p + T_y, \qquad r_{\mathrm{prompt}} = \frac{L_{\mathrm{txt},p} + T_p}{S_{\mathrm{concat}}} \tag{5-2}
$$

改用定长 $K_{\mathrm{spk}}$ 全局说话人前缀时，总步数降为 $S_{\mathrm{global}} = K_{\mathrm{spk}} + L_{\mathrm{txt},y} + T_y$；按自注意力 $\mathcal{O}(S^2)$ 计，理论二次节约率 $\eta_{\mathrm{quad}} \in [0, 1)$ 为：

$$
\eta_{\mathrm{quad}} = 1 - \left(\frac{S_{\mathrm{global}}}{S_{\mathrm{concat}}}\right)^2 \tag{5-3}
$$

退化极限：长文朗读 $T_y \gg T_p$ 时 $r_{\mathrm{prompt}} \to 0$；短回复对话（$1\sim 3\ \mathrm{s}$）中提示占比超半数，宜改用低帧率或全局音色前缀。

</details>

#### 核心式 2：自回归步级香农熵与重复感知采样 RAS（`E05-01`、`E05-02`）

线上秒级捕捉“卡带复读”与“失焦漏字”，最轻量的探针是解码第 $t$ 步词表分布 $\mathbf{p}_t$（词表大小 $V$）的香农熵 $H_t$：把 $-\ln p_{t,k}$ 视作选中词 $k$ 的“意外度”，全词表期望意外度即为香农熵（单位 `nats`，均匀分布时取上限 $\ln V$）：

$$
H_t = -\sum_{k=1}^{V} p_{t,k}\ln p_{t,k} \in [0, \ln V], \qquad \tilde{H}_t = \frac{H_t}{\ln V} \in [0, 1] \tag{5-4}
$$

式中 $p_{t,k}$ 为第 $t$ 步词表索引 $k$ 的预测概率，$V$ 为离散码表大小，$H_t$ 与 $\tilde{H}_t$ 分别为原始香农熵（单位 `nats`）和归一化熵。**15 秒心算直觉**：若词表 $V = 16$，最大熵 $\ln 16 \approx 2.77\ \mathrm{nats}$（完全瞎猜 $\tilde{H}_t = 100\%$）。概率集中在单点（如 `96%` 押中同一词）时归一化熵跌至 `10%` 触发低熵复读告警；概率摊平（最高词仅 `14%`）时飙到 `99%` 触发失焦漏字告警（`E05-01`）。单凭低熵会误杀正常长元音，线上须联合滑窗 $n$-gram 复现或交叉注意力光标停滞判定（见下方折叠式 5-5）。

<details data-pdf-mode="open-compact"><summary>推导证明：交叉注意力文本光标位置、速度与对角聚焦度（式 5-5，E05-02）</summary>

给定行归一化交叉注意力矩阵 $\mathbf{A} \in \mathbb{R}^{T_y \times L_{\mathrm{txt}}}$（$\sum_{i=0}^{L_{\mathrm{txt}}-1} A_{t,i} = 1$），第 $t$ 步的期望文本光标位置 $\mu_t$（token 索引）与步间推进速度 $\Delta\mu_t$ 定义为：

$$
\mu_t = \sum_{i=0}^{L_{\mathrm{txt}}-1} i \cdot A_{t,i}, \qquad \Delta\mu_t = \mu_t - \mu_{t-1} \quad (t \ge 1) \tag{5-5}
$$

归一化进度 $\hat{t} = t/(T_y-1)$ 与 $\hat{i} = i/(L_{\mathrm{txt}}-1)$ 构成对角聚焦度 $F_{\mathrm{diag}} = \frac{1}{T_y}\sum_{t,i} A_{t,i}\exp\!\bigl(-(\hat{t}-\hat{i})^2/(2\sigma_{\mathrm{diag}}^2)\bigr)$（$\sigma_{\mathrm{diag}} = 0.18$）。在 `E05-02` 中健康朗读 $F_{\mathrm{diag}} = 0.90$，结巴停滞跌至 `0.73`。

</details>

一旦滑窗历史 $\mathcal{W}_t$ 出现局部环路，VALL-E 2 的**重复感知采样（RAS）**在 Softmax 前两步干预原始打分 $z_{t,k}$：若最近连续 $M_{\max}$ 步全吐同一词 $k$，直接把打分置为 $-\infty$ 清零概率；其余在滑窗出现 $\mathrm{count}_{\mathcal{W}_t}(k)$ 次的词按步长 $\lambda_{\mathrm{rep}} \ge 0$ 线性扣分，再经采样温度 $T_{\mathrm{temp}} > 0$ 转概率：

$$
\begin{aligned}
\text{Step 1 (Adjust logits):}\quad \tilde{z}_{t,k} &= \begin{cases} -\infty, & \text{if } a_{t-M_{\max}:t-1} = (k,\dots,k), \\ z_{t,k} - \lambda_{\mathrm{rep}}\,\mathrm{count}_{\mathcal{W}_t}(k), & \text{otherwise}, \end{cases} \\
\text{Step 2 (Softmax):}\quad \tilde{p}_{t,k} &= \frac{\exp(\tilde{z}_{t,k}/T_{\mathrm{temp}})}{\sum_{j} \exp(\tilde{z}_{t,j}/T_{\mathrm{temp}})}
\end{aligned} \tag{5-6}
$$

式中 $z_{t,k}$ 与 $\tilde{z}_{t,k}$ 分别为惩罚前后的打分，$\mathcal{W}_t$ 为历史滑窗，$M_{\max}$ 为允许连续吐出同一词的最大步数，$\lambda_{\mathrm{rep}}$ 为重复惩罚系数，$T_{\mathrm{temp}}$ 为采样温度，$\tilde{p}_{t,k}$ 为重整后的采样概率。**15 秒整数心算**：设最高词原始打分 `z_1 = 5`、次优词 `z_2 = 3`，滑窗内词 `1` 已连吐 `2` 次，取惩罚系数 $\lambda_{\mathrm{rep}} = 2$。仅做软惩罚时，词 `1` 被扣掉 `2 × 2 = 4` 分，从 `5` 跌到 **`1`**，反而落后未出现的次优词 `2`（`3` 分）整整 2 分，主概率立刻让给次优词；若再触发 $M_{\max}=2$ 硬屏蔽，词 `1` 概率直接归零（`E05-01`）。高帧率（`75 Hz`）下切忌把 $M_{\max}$ 设为 `1`，否则会折断正常长元音与笑声。

#### 核心式 3：流式首包延迟（TTFA）四段加法预算与稳态实时率（`E05-04`）

流式 TTS 从收到首字到吐出首帧可播波形的墙钟耗时（`TTFA`，单位 `ms`）由四段严格累加：等上游 LLM（吐字速率 $R_{\mathrm{txt}}$ `tokens/s`）攒够 $N_{\mathrm{txt}}^{\mathrm{wait}}$ 个起播词；自回归主干生成首块 $N_{\mathrm{chunk}}$ 帧及协同发音前瞻 $N_{\mathrm{la}}$ 帧（单帧耗时 $t_{\mathrm{LM}}$ `ms`）；因果声码器解码耗时 $t_{\mathrm{dec}}$；以及防拼接“咔哒”声的重叠相加交叉淡化窗 $t_{\mathrm{ola}}$：

$$
\mathrm{TTFA} = \underbrace{1000\cdot\frac{N_{\mathrm{txt}}^{\mathrm{wait}}}{R_{\mathrm{txt}}}}_{L_{\mathrm{txt\_wait}}} + \underbrace{(N_{\mathrm{chunk}} + N_{\mathrm{la}})\,t_{\mathrm{LM}}}_{L_{\mathrm{LM\_gen}}} + \underbrace{t_{\mathrm{dec}}}_{L_{\mathrm{dec}}} + \underbrace{t_{\mathrm{ola}}}_{L_{\mathrm{ola}}} \tag{5-7}
$$

其中四项依次对应等字耗时 $L_{\mathrm{txt\_wait}}$、首块加前瞻自回归生成耗时 $L_{\mathrm{LM\_gen}}$、声学/声码器解码耗时 $L_{\mathrm{dec}}$ 与交叉淡化缓冲 $L_{\mathrm{ola}}$。进入第二包后的稳态续播时，上游文本已在后台抵达、淡化窗被流水线掩盖，前一块提前偷看过的 $N_{\mathrm{la}}$ 帧直接滚入下一块复用——每块只需新算 $N_{\mathrm{chunk}}$ 帧并解码。只要该块算力耗时短于它新播出的音频时长 $N_{\mathrm{chunk}}/f_r$，播放队列便永不欠载：

$$
\mathrm{RTF}_{\mathrm{steady}} = \frac{(N_{\mathrm{chunk}}\,t_{\mathrm{LM}} + t_{\mathrm{dec}})/1000}{N_{\mathrm{chunk}} / f_r} = \frac{f_r\,(t_{\mathrm{LM}} + t_{\mathrm{dec}}/N_{\mathrm{chunk}})}{1000} < 1 \tag{5-8}
$$

式中 $f_r$ 为离散语音帧率（`Hz`），$N_{\mathrm{chunk}}/f_r$ 为每块新增可播音频时长（秒），分母不含复用前瞻帧 $N_{\mathrm{la}}$。

**15 秒整数心算**：设 LLM 吐字 `40 tok/s`（每词 `25 ms`），攒 `2` 词起播（`50 ms`）；`12.5 Hz` 下单帧音频 `80 ms`，首块 `2` 帧加 `2` 帧前瞻、单帧 LM 耗时 `15 ms`（共 `60 ms`）；解码 `20 ms`、淡化 `10 ms`——四段心算 `50 + 60 + 20 + 10 = 140 ms` 轻松守住 `200 ms` 红线。稳态每块只需新算 `2` 帧耗时 `2 × 15 + 20 = 50 ms`，却能播 `2 × 80 = 160 ms` 音频，`RTF = 50 / 160 ≈ 0.31 < 1`。对比官方实测：`Qwen3-TTS-12Hz (0.6B)` 单并发零前瞻实测 `97 ms = 93 ms (LM) + 4 ms (Code2Wav)`，`FireRedTTS-2` 约 `140 ms`，`CosyVoice 2`（2-token 前瞻）约 `150 ms`；而离线全句 NAR 须先等 `24` 词（约 `800 ms`）再整句积分（约 `260 ms`），合计约 `1,060 ms`，慢近一个数量级。

**实例精算：`CosyVoice 2` 读“你好世界”4 字（25 Hz 语义流）200 ms 首包流式出声账本**。假设上游 LLM 以 `40 tok/s`（每字 `25 ms`）吐出 `"你 | 好 | 世 | 界"` 4 个字，整句语速约 `0.80 s`（对应 `25 Hz × 0.80 s = 20` 帧语义码，每帧 `40 ms`）。`CosyVoice 2` 在 `5:15` 双向交错流下无需等完 4 个字——上游刚吐完前 2 字 `"你好"`（`t = 50 ms`），主干立刻按 `25 Hz` 自回归产出首块 `3` 帧加 `2` 帧前瞻共 `5` 帧语义码（按单帧 LM 耗时 `14 ms` 计占 `70 ms`），随即送入 10 步分块因果 OT-CFM 与 HiFTNet 声码器合出首批 `120 ms` 波形（解码 `65 ms` + 淡化 `15 ms`）：四段累加 `50 + 70 + 65 + 15 = 200 ms` 即刻开口说出“你”字首包（若直接以单字/首批 `2` 帧起播且高算力 GPU 压低解码耗时，即可触达官方 `150 ms` 口径）；而第 `200 ms` 扬声器正在播放首批 `120 ms` 声音的间隙里，后台同步收齐 `"世界"` 二字并续算剩余 `17` 帧，全程无缝衔接、零卡顿。

![图 5-SVG-1 流式 TTS 首包延迟 TTFA 瀑布拆解](../figures/svg/svg_ch05_ttfa_waterfall.svg)

图 5-SVG-1 直观对比了三类起播瀑布：前两行流式方案在 `100–150 ms` 内即开启绿色首包播放窗，并在后台并发续算（青绿虚框短于播放窗即满足 $\mathrm{RTF}_{\mathrm{steady}} < 1$）；底行离线 NAR 的砖红长条暴露了整句等待的决定性瓶颈。

**关键工程分水岭：句级标点切分单向 TTS vs. 双向流式交错输入 TTS**。不少线上语音助手明明选用了 `100 ms` 级低延迟 TTS 引擎，端到端首声却仍卡在半秒开外——病灶几乎都藏在式 `(5-7)` 的第一项 $L_{\mathrm{txt\_wait}}$ 里。二者差异立见高下：

- **句级标点切分单向 TTS（Sentence-Level Chunking）**：在 LLM 与 TTS 之间放一个标点切分器，必须等上游 LLM 攒满一整段逗号/句号分句（通常 8～15 个汉字，耗时 **`300–500 ms`**）才一次性送入 TTS。它的好处是右侧上下文完整，多音字消歧与句末疑问升调最稳，代价是直接把式 `(5-7)` 第一项焊死在 `300–500 ms` 以上，无法跨进自然对话门槛。
- **双向流式交错输入 TTS（Bidirectional Streaming / Interleaved-Input）**：CosyVoice 2/3、Qwen3-TTS 等现代流式引擎打破“收齐全句再开口”的限制，上游 LLM 只要吐出 **`2–5` 个文本 token**（约 `50–120 ms`）就立即启动第一包发声，随后在播放首包的同时持续接收增量新词，借内部固定比例交错（如 CosyVoice 2 的 `5:15` 文本–语音交错）与少量前瞻帧 $N_{\mathrm{la}}$ 动态衔接后续韵律。这一步把端到端 TTFA 从半秒压回 `100–150 ms`，代价是极早切句偶发句末语调偏平，需与 §5.3 的流式文本卫生协同调优。

<a name="sec-5-1-4"></a>

### 5.1.4 暴露偏差诊断图与边界提示

![图30 AR 语音合成暴露偏差熵坍塌复读陷阱及温度与编解码帧率联合失稳曲线](../figures/fig30_ch06_ar_tts_entropy_loop.png)

图 30 补全了自回归失稳的全景证据：左图 `(a)` 贪婪解码在第 `46` 步跌破 `1.1–2.6 nats` 健康走廊并锁死在 `< 0.25 nats` 复读吸引子，而 RAS + Top-$p$ 全程稳居走廊内；右图 `(b)` 的 U 形曲线显示温度甜点落在 `T ∈ [0.65, 0.95]`，且在 $T_{\mathrm{temp}} = 0.8$ 时 `12.5 Hz` 失稳率（`0.70%`）显著低于 `25 Hz`（`1.26%`）与 `75 Hz`（`2.09%`）。若用户中途打断重复数字串，仍须以[第 10 章 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2)的客户端实际已播时钟回滚对话状态（`AFTER`，`2612.21839`）。

---

<a name="sec-5-2"></a>

## 5.2 非自回归流匹配与掩码生成 TTS：OT-CFM、Sway Sampling 与 Dual-CFG

自回归是“边说边听”，整句非自回归（NAR）则是“先定篇幅、再把白噪声沿平滑路径并行雕成声谱”。固定总帧数能消除无限复读循环，但仍依赖准确的时长估计；像 `LongCat-AudioDiT2-AR-2.5B` 这类块自回归变体则在块内并行流匹配、块间依序衔接。

<a name="sec-5-2-1"></a>

### 5.2.1 物理与信息论直觉：1D 直线平均速度场、DiT 与“前密后疏”网格

把一张梅尔声谱想象成连续空间里的一枚点 $\mathbf{x}_\tau$：$\tau=0$ 是纯白噪声，$\tau=1$ 是清晰语音。传统扩散（VP-SDE）走的路线弯弯曲曲，须几十步小步跟进才不冲出跑道；**最优传输条件流匹配（OT-CFM，Lipman et al., `arXiv:2210.02747`）**直接把已知噪声 $\mathbf{x}_0$ 与目标声谱 $\mathbf{x}_1$ 连成匀速直线，神经网络只回答一件事：“在当前位置和时刻，该朝哪边推、推多快？”

**为什么拿笔直的训练轨迹教网络，推理时走出的路仍会在起点拐弯？** 用一条 **1D 直线平均速度场**画面立刻看透：假设 1D 数轴上只有两个对称目标语音点 $-2$ 和 $+2$，所有粒子从噪声出发沿各自直线匀速飞向目标。训练时每条单样本轨迹都是笔直的；可推理时终点未知，同一时空点 $(x, \tau)$ 会同时被飞向 $-2$ 与飞向 $+2$ 的直线穿过。在均方误差（MSE）损失下，网络学到的最优解正是**所有路过该点的条件直线的条件平均速度**——在多路交汇的起点十字路口（$\tau \approx 0$），向左与向右的拉力彼此抵消，平均速度接近零且剧烈转向；一旦粒子稍微偏进右半边，飞往 $+2$ 的直线权重压倒性胜出，平均速度瞬间拐向 $+2$ 并一路拉直。这种“早期路口急弯、后期单道拉直”的几何特征，正是 **Sway Sampling** 把有限步数压进早期的物理根源。

> **架构速译**：本节主干多采用 **DiT（扩散 Transformer）**——把带噪梅尔谱按帧排成序列，由双向 Transformer 全局并行预测每帧速度，并经 **AdaLN-Zero** 把时间 $\tau$ 与条件注入每层归一化缩放，同时给残差支路装一扇初始闭合为 `0` 的门以稳住深层起步（详推见[第 8 章 §8.1](08_music-sfx-av-generation.md#sec-8-1)）。离散非自回归 **MaskGCT** 则按余弦掩码率分轮解蔽高置信度语音 token（连续时间离散扩散理论归口[第 17 章 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)）。

![图92 最优传输条件流匹配（OT-CFM）直线路径与弯曲扩散路径对比及 CFG 引导几何](../figures/fig92_concept_otcfm_vs_diffusion.png)

图 92 对比了三条核心几何关系：传统扩散高曲率弯道迫使小步迭代，OT-CFM 拉直单样本条件路径大幅减步，而右栏 CFG 则从无条件速度出发沿条件差矢量外推锐化特征。

<a name="sec-5-2-2"></a>

### 5.2.2 非自回归与端侧轻量代表锚点

![图 5-ARCH-2：非自回归流匹配与极速轻量 TTS 架构对照（F5-TTS / MaskGCT / ZipVoice / Kokoro-82M）](../figures/svg/svg_arch_ch05_f5tts_maskgct_kokoro.svg)

*图 5-ARCH-2 拆解免显式音素时长对齐的三类非自回归架构：连续直线流匹配（`F5-TTS`）、两阶段余弦掩码离散生成（`MaskGCT`），以及 4 步平均速度蒸馏与 82M 无扩散前馈双极速端侧路线（`ZipVoice-Distill` / `Kokoro-82M`）。*

**非自回归三路线 1-2-1 架构剖析**：

- **一条演进主线**：三条路线共同甩掉了传统 TTS 脆弱的外部音素时长预测器与强制对齐，改在连续谱、离散码或轻量前馈空间里整句并行发声。
- **两组关键对比**：① **连续直线流（`F5-TTS`）vs. 离散余弦解蔽（`MaskGCT`）**——`F5-TTS` 直接用 `<filler>` 占位符把文本拉齐到声学帧长，经 ConvNeXt V2 精修文本特征后由掩码 DiT 按 OT-CFM + Sway Sampling + Dual-CFG 积分（默认 32 NFE）再交 Vocos 出波形；`MaskGCT` 则全程留在离散域，分 Stage 1（文本 → 语义码）与 Stage 2（语义码 → 多层声学码）按余弦掩码率分轮并行解蔽，天然免疫自回归暴露偏差。② **少步蒸馏（`ZipVoice-Distill`）vs. 无扩散纯前馈（`Kokoro-82M`）**——当端侧算力吃紧时，`ZipVoice-Distill` 借平均速度蒸馏把流匹配压至 4 NFE 提速 `23.7×`，而 `Kokoro-82M`（Apache-2.0）则沿 StyleTTS 路线彻底省去多步 ODE 迭代，仅凭 82M 参数在纯 CPU 上跑出远超实时吞吐。
- **一句选型边界**：追求高表现力离线零样本克隆选 `F5-TTS` / `MaskGCT` / `LongCat-AudioDiT2`；端侧低延迟与纯 CPU 商用基线优先 `ZipVoice-Distill`（4 NFE）或 `Kokoro-82M`（免 ODE、Apache-2.0）。

近年非自回归与端侧 TTS 沿着“少步蒸馏”“免显式音素对齐”与“十兆级超轻端侧”三条线并行推进（完整谱系与四层许可矩阵归口 [`ecosystem.html#tab-repos`](../site/ecosystem.html#tab-repos)）：

| 代表模型（发布与许可） | 范式与核心机制 | 步数 / 速度与规模 | 关键实测锚点与合规提醒 |
|---|---|---|---|
| **LongCat-AudioDiT2**（`2026-12`，**MIT**） | NAR 3.5B / 块 AR 2.5B DiT + **NFT + DMDR 2 步蒸馏** | **2 步**达 **`33.6× RTFx`** | Seed-TTS-Eval `ZH CER 1.08%`、`ZH SIM-o 0.822`、`ZH-Hard 5.01%` |
| **F5-TTS**（`2410.06885`，`L05` NC） / **Matcha-TTS**（MIT） | ConvNeXt V2 + DiT + **Sway Sampling** / MAS + 1D U-Net | F5 默认 32 NFE；ZipVoice-Distill 4 NFE 提速 `23.7×` | F5-TTS 权重继承 Emilia CC-BY-NC-4.0 |
| **Chatterbox-Flash**（`2605.30748`，MIT） / **MaskGCT** | 先验校准块扩散 / 两阶段余弦掩码生成 | Chatterbox-Flash **8 步**流式块扩散 | EN WER `1.96%`（流式 `1.73%`，UTMOS `4.09`）；免显式音素对齐 |
| **Gradium Phonon**（`2026-12-15`） | 超轻量端侧合成（`4.5M / 6.8M / 13M` + `2.7M` 编解码） | 总下载体积低至 **`11.5 MB`**，15 语 | 面向浏览器、穿戴设备与 MCU 极低存储预算 |
| **KittenTTS 2**（`L22`） / **Kokoro-82M**（**Apache-2.0**） | `1.6-bit` 三值 1.7B / 82M 无扩散前馈 | 纯 CPU 远快于实时，免多步 ODE | `KittenTTS 2` 含 `<$1M` 营收社区条款，商用基线选 `Kokoro-82M` |

<a name="sec-5-2-3"></a>

### 5.2.3 零跳步数学推导：OT-CFM、ODE 求解器、Sway Sampling 与 Dual-CFG

全书统一记连续流时间为 $\tau \in [0, 1]$（`N2`）、无分类器引导强度为 $w_{\mathrm{cfg}}$（`N5`）。先看图 147 建立“掩码条件 → Sway 网格 → CFG 引导”的三步协作全景：

![图147 现代流匹配 TTS 推理三步曲：掩码上下文条件、Sway 非均匀采样与 CFG 速度矢量引导](../figures/fig147_concept_masked_otcfm_sway_cfg.png)

图 147 串起推理三步：左栏固定参考梅尔谱（$m=0$）、仅在目标区（$m=1$）去噪；中栏 `Sway (s=-1)` 把超半数节点压进早期 $\tau < 0.30$；右栏标明 $w_{\mathrm{cfg}} > 3.5$ 越界后沿条件差矢量冲入过冲失真区。

#### 核心式 4：OT-CFM 直线路径与掩码语音填空损失（`E05-05`、`E05-06`）

给定标准高斯噪声 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与目标声学帧 $\mathbf{x}_1 \in \mathbb{R}^{L \times D}$，在终点保留极微残余噪声标准差 $\sigma_{\min} = 10^{-4}$ 以免分布塌缩成零宽尖峰。对线性插值位置 $\psi_\tau$ 求导，直接得全程恒定的条件目标速度 $\mathbf{u}_\tau$：

$$
\begin{aligned}
\text{Position:}\quad \psi_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) &= \bigl(1 - (1 - \sigma_{\min})\tau\bigr)\mathbf{x}_0 + \tau \mathbf{x}_1, \\
\text{Velocity:}\quad \mathbf{u}_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) &= \frac{\mathrm{d}\psi_\tau}{\mathrm{d}\tau} = \mathbf{x}_1 - (1 - \sigma_{\min})\mathbf{x}_0
\end{aligned} \tag{5-9}
$$

式中 $\tau \in [0, 1]$ 为连续流时间，$\psi_\tau$ 为线性插值状态，$\mathbf{u}_\tau$ 为全程恒定的条件目标速度，$\sigma_{\min} = 10^{-4}$ 为终点微残余噪声标准差。零样本克隆训练时配帧级二值掩码 $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^L$（$0$ 保留参考提示帧，$1$ 盖住待生成目标帧）：网络读入带噪画布 $\psi_\tau$、时刻 $\tau$、文本条件 $\mathbf{c}$ 与未遮蔽参考半边 $(1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1$，损失仅对目标半边的 $\|\mathbf{m}_{\mathrm{bin}}\|_1 D$ 个活跃格子求均方误差（$\odot$ 为逐元素乘，$\Vert\cdot\Vert_F^2$ 为全部元素误差平方和）：

$$
\mathcal{L}_{\mathrm{OT\text{-}CFM}}(\theta) = \mathbb{E}_{\tau \sim \mathcal{U}[0,1],\, \mathbf{x}_0,\, (\mathbf{x}_1, \mathbf{c})}\!\left[\frac{1}{\|\mathbf{m}_{\mathrm{bin}}\|_1 D} \Bigl\| \mathbf{m}_{\mathrm{bin}} \odot \Bigl(\mathbf{v}_\theta\bigl(\psi_\tau, \tau, \mathbf{c}, (1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1\bigr) - \mathbf{u}_\tau\Bigr) \Bigr\|_F^2 \right] \tag{5-10}
$$

其中 $\mathbf{v}_\theta$ 为参数化速度场网络，$\|\mathbf{m}_{\mathrm{bin}}\|_1 D$ 为待生成掩码区总元素数，$(1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1$ 为零遮挡参考语音上下文。**15 秒纯整数心算**：取 $\sigma_{\min} \approx 0$ 极限，设起点噪声 $x_0 = 2$、目标声谱 $x_1 = 6$。中点 $\tau = 0.5$ 处插值恰为 $(2+6)/2 = \mathbf{4}$，全程目标速度恒为 $u = 6 - 2 = \mathbf{4}$。若参考半边（$m=0$）预测误差任意大，掩码直接将其清零；目标半边（$m=1$）两格速度偏差分别为 `1` 和 `-1`，平方和 `1 + 1 = 2` 除以格数 `2`，掩码均方误差就是精确的 **`1`**（零梯度泄漏至参考帧，见 `E05-05`）。

**1D 十字路口拉锯验证“条件直、边缘弯”（`E05-06`）**：回到 §5.2.1 的对称双峰 $\mu_1 = -2$ 与 $\mu_2 = +2$（各占 50%，$\sigma_1 = \sigma_{\min} = 0$）。任意经过点 $(\tau, x)$ 奔向 $\mu_m$ 的直线，其匀速速度正是“剩余距离除以剩余时间” $u = (\mu_m - x)/(1-\tau)$：

- **起点路口 $(\tau = 0,\; x = 0)$**：左右两峰等权重各 `50%`，左拉力 `-2`、右拉力 `+2`，平均速度恰好抵消为 **`0`**；略微偏右到 $x = 0.2$，左拉力 `-2.2`、右拉力 `+1.8`，净速度仍只有 `-0.2`；
- **半程选道 $(\tau = 0.5,\; x = 0.5)$**：两峰中点分别落在 $-1$ 与 $+1$，距右峰仅 `0.5`、距左峰达 `1.5`（距离差 3 倍，方差 $0.25$ 下高斯指数差整整 `+4`），右峰后验权重骤跳至 $e^4/(1+e^4) \approx \mathbf{98\%}$，速度瞬间拐为 **`+2.86`** 直奔 $+2$。

<details data-pdf-mode="open-compact"><summary>推导证明：多峰 GMM 闭式边缘弯曲速度场完整推导（式 5-11，E05-06）</summary>

设多峰高斯混合目标 $p_1(\mathbf{x}_1) = \sum_{m=1}^{M} \pi_m \mathcal{N}(\boldsymbol{\mu}_m, \sigma_1^2 \mathbf{I})$。在插值 $\mathbf{X}_\tau = a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1$（$a_\tau = 1 - (1-\sigma_{\min})\tau$）下，条件方差 $s_\tau^2 = a_\tau^2 + \tau^2\sigma_1^2$。由二元联合高斯条件期望公式按贝叶斯后验 $p(m\mid \mathbf{x}, \tau)$ 加权，得闭式边缘速度场：

$$
\begin{aligned}
p(m \mid \mathbf{x}, \tau) &= \frac{\pi_m \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_m\|_2^2 / (2 s_\tau^2)\right)}{\sum_{j=1}^{M} \pi_j \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_j\|_2^2 / (2 s_\tau^2)\right)}, \\
\mathbf{v}_\tau(\mathbf{x}) &= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\,\mathbb{E}\!\left[\mathbf{X}_1 - (1-\sigma_{\min})\mathbf{X}_0 \;\middle|\; \mathbf{X}_\tau = \mathbf{x},\, m\right] \\
&= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\left[\boldsymbol{\mu}_m + \frac{\tau \sigma_1^2 - (1-\sigma_{\min}) a_\tau}{s_\tau^2}(\mathbf{x} - \tau \boldsymbol{\mu}_m)\right]
\end{aligned} \tag{5-11}
$$

令 $\sigma_1 = \sigma_{\min} = 0$ 即退化为正文一维公式 $(\mu_m - x)/(1-\tau)$。

</details>

#### 核心式 5：ODE 积分器（Euler vs. 中点法）与 Sway Sampling（`E05-06`、`E05-07`）

推理即从白噪声 $\mathbf{x}_0$ 沿网格 $0 = \tau_0 < \dots < \tau_N = 1$（步长 $\Delta\tau_k = \tau_{k+1} - \tau_k$）按速度场 $\tilde{\mathbf{v}}_\theta$ 积分至 $\tau = 1$。**一阶 Euler** 蒙头按起点斜率直冲，遇弯易外漂；**二阶中点法（RK2）**先探半步看清弯道中点斜率再跨整步，收敛阶从 $\mathcal{O}(1/N)$ 跃至 $\mathcal{O}(1/N^2)$：

$$
\begin{aligned}
\mathrm{Euler:}\quad & \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
\mathrm{Midpoint:}\quad & \mathbf{x}_{k+1/2} = \mathbf{x}_k + \frac{\Delta\tau_k}{2}\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
& \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta\!\left(\mathbf{x}_{k+1/2},\, \tau_k + \frac{\Delta\tau_k}{2}\right)
\end{aligned} \tag{5-12}
$$

式中 $\mathbf{x}_k$ 与 $\mathbf{x}_{k+1/2}$ 分别为第 $k$ 步起点与半步试探状态，$\Delta\tau_k = \tau_{k+1}-\tau_k$ 为步长，$\tilde{\mathbf{v}}_\theta$ 为带引导的推理速度场。**15 秒心算**：用弯曲标量方程 $\dot{x} = x,\ x(0)=1$（真解 $e \approx 2.72$）走 1 步——Euler 得 `1 + 1 = 2.0`（差 `0.72`），中点法先探半步得 `1.5` 再跨整步得 `1 + 1.5 = 2.5`（误差直降逾 `3×`）；在 `E05-06` 等算力 `NFE = 32` 下中点法精度领先 Euler **`12.7×`**。当总步数进一步压至 1～2 NFE 时，**MeanFlow** 改让网络直接预测区间平均速度，配合蒸馏一步跨弯（详推见[第 14 章](14_streaming-serving-edge.md)）。

既然拐弯集中在早期 $\tau \approx 0$，F5-TTS（`arXiv:2410.06885`）的 **Sway Sampling** 用“四分之一余弦弧减去斜直线”造一座两端钉死为零的拱桥 $h(u) = \cos(\frac{\pi}{2}u) - 1 + u$，乘以负系数 $s \in [-1, 0)$ 向下压，零额外算力把节点密布在早期分叉区：

$$
f_{\mathrm{sway}}(u; s) = u + s\left(\cos\!\left(\frac{\pi}{2} u\right) - 1 + u\right), \qquad u \in [0, 1] \tag{5-13}
$$

式中 $u \in [0, 1]$ 为原始均匀网格坐标，$s \in [-1, 0)$ 为压密系数，$f_{\mathrm{sway}}(u; s)$ 为映射后的非均匀流时间刻度。取默认 $s = -1$ 时化简为 $1 - \cos(\frac{\pi}{2}u)$：8 步推理中前 4 个内部节点全落进 $\tau < 0.30$（占比从 `29%` 翻倍至 **`57%`**），在 `E05-07` 零新增 NFE 降误差 `7.0%`。若 $s < -1$ 会导致起点导数为负、流时间非法倒退（完整单调边界见下抽屉）。

<details data-pdf-mode="open-compact"><summary>推导证明：Sway Sampling 一阶导数与不倒流单调区间边界（式 5-14，E05-07）</summary>

对式 (5-13) 求导得：

$$
f'_{\mathrm{sway}}(u; s) = 1 + s\left(1 - \frac{\pi}{2}\sin\!\left(\frac{\pi}{2} u\right)\right) \tag{5-14}
$$

括号项在 $u \in [0, 1]$ 值域为 $[1-\pi/2, 1]$，令全区间导数非负可以得到严格合法域 $s \in [-1,\, 2/(\pi-2)] \approx [-1, 1.75]$；$s=0$ 退回均匀网格。

</details>

#### 核心式 6：无分类器引导（CFG）与 MegaTTS 3 双路解耦 Dual-CFG（`E05-08`）

推理时，**CFG**（`arXiv:2207.12598`）以训练期随机丢弃条件学到的无条件速度 $\mathbf{v}_\theta(\cdot, \varnothing)$ 为起点，沿条件差矢量外推 $w_{\mathrm{cfg}}$ 倍以锐化音素边界（开源脚本常用 `cfg_strength` $\alpha = w_{\mathrm{cfg}} - 1$，例如 `cfg_strength = 2.0` 对应本书 $w_{\mathrm{cfg}} = 3.0$）：

$$
\tilde{\mathbf{v}}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = (1 - w_{\mathrm{cfg}})\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\bigl(\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)\bigr) \tag{5-15}
$$

式中 $\mathbf{v}_\theta(\cdot, \varnothing)$ 与 $\mathbf{v}_\theta(\cdot, \mathbf{c})$ 分别为无条件与条件速度预测，$w_{\mathrm{cfg}}$ 为无分类器引导外推倍率，$\tilde{\mathbf{v}}_\theta$ 为最终引导速度。**15 秒纯整数心算**：设目标元音在 `10`，无条件速度 `v_u = 2`，偏模糊条件速度 `v_c = 6`（差值 `4`）。$w_{\mathrm{cfg}} = 1$ 停在 `6` 偏闷；$w_{\mathrm{cfg}} = 2$ 精确命中 `2 + 2 × 4 = 10`；拉到 $w_{\mathrm{cfg}} = 8$ 则冲至 `2 + 8 × 4 = 34` 爆表过冲——对应物理上把共振峰推出 `0 dBFS` 触发刺耳削波（安全甜点 $w_{\mathrm{cfg}} \in [2.0, 3.0]$）。

单标量 $w_{\mathrm{cfg}}$ 同时拉扯文字清晰度与口音浓重度。**MegaTTS 3**（`arXiv:2502.18924`）把条件拆为文本 $\mathbf{c}_{\mathrm{txt}}$ 与音色 $\mathbf{c}_{\mathrm{spk}}$，以“望远镜首尾抵消”独立施加 $w_{\mathrm{txt}}$ 与 $w_{\mathrm{spk}}$（第二项减中间速度 $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)$ 而非纯无条件，确保同取 `1` 时精确还原联合速度、不重复叠加文本方向）：

$$
\tilde{\mathbf{v}}_\theta = \mathbf{v}_\theta(\varnothing, \varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}}) - \mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)\bigr) \tag{5-16}
$$

其中 $w_{\mathrm{txt}}$ 与 $w_{\mathrm{spk}}$ 分别独立放大纯文本方向增量与纯音色方向增量，$\mathbf{v}_\theta(\varnothing, \varnothing)$ 为双无条件基线速度。**15 秒纯整数心算**：设无条件 `0`、仅文本 `3`（纯文本增量 `+3`）、文本加音色 `5`（纯音色增量 `+2`）。取 $w_{\mathrm{txt}} = 2,\ w_{\mathrm{spk}} = 3$，立刻心算出 `0 + 2 × 3 + 3 × 2 = 12`。Dual-CFG 每步需三次前向评估（比标准 CFG 多 50% 算力），且训练期须独立随机丢弃两路条件。

![图 5-SVG-2 OT-CFM 十字路口拉锯与 Dual-CFG 矢量拉伸示意](../figures/svg/svg_ch05_flow_crossroads.svg)

图 5-SVG-2 左栏把双峰拉锯的“前弯后直”可视化，右栏则用首尾相接的折线演示 Dual-CFG 如何把文本清晰度与音色浓淡拆进两条互不重复叠加的方向。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab03_flow_matching_ode.html?embed=1" data-sim-title="Lab 3：OT-CFM 直线流、1–2 步蒸馏与 CFG 过冲">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 3：OT-CFM 直线流、1–2 步蒸馏与 CFG 过冲
      <span class="sim-embed-sub">按需加载 · 切换五种预设，调 NFE 与 w_cfg 滑块并试听双反例</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab03_flow_matching_ode.html" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 3 动手提示**（[离线直达](../assets/readme/lab/lab03_flow_matching_ode.html)）：先在 `NFE = 2/4/8` 对比 `OT-CFM` 与 `VP-SDE` 弯道漂移，再切 `2 步 MeanFlow` 观察蒸馏省步，最后把 $w_{\mathrm{cfg}}$ 拉到 `8.0` 亲耳试听共振峰削波。

离散非自回归 **MaskGCT**（`arXiv:2409.00750`）省去音素时长对齐，分 `T2S` 与 `S2A` 两阶段按余弦掩码率 $\gamma(r/R) = \cos(\frac{\pi r}{2R})$ 经 $R$ 轮迭代保留 $M_r = \mathrm{round}(L \cdot \gamma(r/R))$ 个掩码——前两轮只锁定最高置信度重读元音骨架（`E05-09` 中 $L=100, R=8$ 时仅揭 `8` 格），最后两轮加速填满 `38` 格细节，既防早期误判放大又天然免疫复读死循环。

<a name="sec-5-2-4"></a>

### 5.2.4 配套定量图、CFG 试听与 `omni-lab toy 05` 实战

![图31 不同向量场与少步蒸馏的 ODE 步数–误差收敛曲线及去 CFG 蒸馏延迟压缩](../figures/fig31_ch06_otcfm_nfe_tradeoff.png)

图 31 左栏印证了 Euler 一阶 $\mathcal{O}(1/N)$ 与中点法二阶 $\mathcal{O}(1/N^2)$ 的收敛斜率差，右栏显示去 CFG 蒸馏叠加 1～2 步流蒸馏如何将声学积分压进 `31 ms` 以内。

![图32 CFG 引导强度从 1 到 8 的共振峰对数谱包络放大、高频纹波与失真–对齐权衡曲线](../figures/fig32_ch06_cfg_formant_overshoot.png)

图 32 把公式 `(5-15)` 落在频谱上：$w_{\mathrm{cfg}} = 2.0$ 位于 `0 dBFS` 上限下方、峰谷清晰，而 $w_{\mathrm{cfg}} = 5.0 / 8.0$ 冲破满刻度并诱发 `3–8 kHz` 高频剧烈纹波。

> **10 秒动手微玩具（`omni-lab toy 05`）+ Group B 真实女声 CFG 过冲试听（共享增益 `0.9565`）**：播放 `w8` 前请调低音量！运行 `.venv/bin/python scripts/omni_lab.py toy 05`（支持 `--in your_voice.wav` 传入自录声音；加上 `--student` 标志将复用并校验[第 8 章 `E08-05`](../exercises/ex08_music-sfx-av-generation.md#e08-05) 的双条件 CFG 速度场学生填空），可直接生成 `w=1 发闷 / w=3 甜点 / w=8 削波刺耳` 三段对比 WAV。下方三段随仓音频由 [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py) 基于真实英语女声调制，亦可对照两段 LibriVox 真人朗读（Public Domain Mark 1.0，[rv_002_50.wav](../assets/audio/real_voice/rv_002_50.wav)、[rv_002_80.wav](../assets/audio/real_voice/rv_002_80.wav)）体会自然气息：

| 试听文件（2.40 s，真实女声母源调制） | $w_{\mathrm{cfg}}$ | RMS / Peak（dBFS） | 削波 / 高频占比（≥ 2.4 kHz） | 听辨焦点 |
|---|---|---|---|---|
| [ch06_cfg_w1_under.wav](../codes/chapters/ch06/audio/ch06_cfg_w1_under.wav) | $1.0$ | `-20.10` / `-3.74` | `0.00%` / `0.25%` | 高频滚降、声音偏闷发糊 |
| [ch06_cfg_w3_balanced.wav](../codes/chapters/ch06/audio/ch06_cfg_w3_balanced.wav) | $3.0$ | `-18.02` / `-1.90` | `0.00%` / `3.72%` | 清晰自然、零削波基准 |
| [ch06_cfg_w8_overshoot.wav](../codes/chapters/ch06/audio/ch06_cfg_w8_overshoot.wav) | $8.0$ | **`-5.60`** / `-1.11` | **`14.36%`** / **`17.14%`** | 相对 `w3` 响度飙升 `+12.42 dB`，金属硬削波刺耳 |

![图33 Seed-TTS-Eval 零样本语音克隆可懂度与说话人相似度前沿帕累托图](../figures/fig33_ch06_seed_tts_frontier.png)

图 33（青绿圆点开源、蓝色三角闭源、砖红星真人基准，两栏均右上更优）揭示两条评测铁律：第一，客观 `SIM-o` 高于真人 `0.755` 不等于更自然，可能是死贴参考音静态声纹；第二，洁净朗读集已近饱和，选型须补看困难集 `test-hard`、多语 `CV3-Eval`、`TTSDS2`（同面板 `F5-TTS` $3.33\pm 0.14$ 与 `MaskGCT` $3.28\pm 0.14$ 置信区间高度重叠，再次印证不可跨面板比绝对 MOS）及动态盲听榜。全量季度指标与商业模型对照已归口 [`ecosystem.html#tab-sota`](../site/ecosystem.html#tab-sota) 与 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)。

---

<a name="sec-5-3"></a>

## 5.3 前 TTS 文本卫生层：口语改写、多音字 G2P 与禁用 token 屏蔽

即便声学模型字错率压进 `1%`，线上过半尴尬事故仍出在 LLM 与 TTS 的接口处：把 `**重点**` 念成“星号星号重点”、逐字拼读 URL，或把“银行行业”错读成 *xíng yè*。LLM 习惯输出二维视觉排版，而语音是一维不可回看的线性流；陌生排版符还会直接诱发 §5.1 的熵峰跳词。

<a name="sec-5-3-1"></a>

### 5.3.1 三层纵深防御：原生口语对齐、解码硬屏蔽与两阶段文本规整

工业 Voice Agent 在声学合成前布设三道防线：

- **上游原生口语对齐**：`Ready to Speak`（`arXiv:2609.01246`）经口语偏好微调让 LLM 直接写出适合朗读的句式，减少硬切导致的语义断层。
- **中游解码期硬门禁（`forbidden_tokens`）**：在 MiniCPM-o 4.5（`2604.27393`）或 vLLM 中，每步 Softmax 前将 `*`、`#`、`` ` ``、`|` 等排版符 logits 强制置 $-\infty$，数学上零泄漏。
- **下游非标准词规整（TN）与字素转音素（G2P）**：**NSW（非标准词）**指日期、金额、版本号等不能按字面直念的符号，微秒级确定性状态机 **WFST**（如 `WeTextProcessing`，与[第 4 章 §4.2.4](04_asr-translation-speaker.md#sec-4-2-4)的 `Post-ASR ITN` 严格互逆，另见端到端 ASR 规整方案 `CPPF` `2309.07413`）展开常规模式，歧义语境（如 `1/2` 读分数还是日期）交由少样本神经规整器 `PolyNorm`（`2511.03080`）。

<a name="sec-5-3-2"></a>

### 5.3.2 核心数学推导：禁用屏蔽精确重归一化与 `g2pW` 候选掩码

#### 核心式 7：解码期 `forbidden_tokens` 屏蔽与重归一化恒等式（`E05-11`）

记原始单步分布为 $P_{\mathrm{raw}}(k) = \exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}$，禁用排版集合 $\mathcal{F}$ 占据总概率 $P_{\mathcal{F}} = \sum_{j \in \mathcal{F}} P_{\mathrm{raw}}(j) < 1$。将禁用项 logit 置为 $-\infty$ 后，其余合法口语词按严格等比例放大重归一，合法词间的相对比值纹丝不动：

$$
\begin{aligned}
P_{\mathrm{masked}}(k)
&= \frac{\exp(\tilde{z}_k / T_{\mathrm{temp}})}{\sum_{j \notin \mathcal{F}} \exp(z_j / T_{\mathrm{temp}}) + \sum_{j \in \mathcal{F}} \exp(-\infty)}
= \frac{\exp(z_k / T_{\mathrm{temp}})}{Z_{\mathrm{raw}}(1 - P_{\mathcal{F}})} \\
&= \frac{P_{\mathrm{raw}}(k)}{1 - P_{\mathcal{F}}}, \qquad P_{\mathrm{masked}}(j) = 0 \quad (\forall j \in \mathcal{F})
\end{aligned} \tag{5-17}
$$

式中 $\mathcal{F}$ 为禁用排版符集合，$P_{\mathcal{F}}$ 为禁用集原占总概率，$Z_{\mathrm{raw}}$ 为原始配分函数，$P_{\mathrm{masked}}(k)$ 为重归一化后的合法词概率。**15 秒纯整数心算**：假设原始概率中 `**` 与 `#` 两个禁用符一共抢走 `60%`，合法词 `你好` 占 `24%`、`世界` 占 `16%`（两者比例 `3:2`）。封禁排版符后合法总池剩 `40%`，每项同除以 `0.4`（放大 `2.5×`），`你好` 立刻升为 **`60%`**、`世界` 升为 **`40%`**，`3:2` 比例丝毫不差（`E05-11`）。若前端屏幕还需渲染富文本表格或调用 JSON 工具，必须拆开“屏幕展示流”与“语音播报流”，不可在单一文本流粗暴封禁 `{}` 或 `*`。

#### 核心式 8：中文多音字 `g2pW` 候选掩码条件加权 Softmax（`E05-12`）

在 1,300 余个带调音节全表 $\mathcal{P}_{\mathrm{all}}$ 上做无约束分类时，生僻语境可能把汉字判成字典里根本没有的读音。**`g2pW`**（`arXiv:2203.10430`）结合语境向量 $\mathbf{h}_i$、音节模板 $\mathbf{u}_p$ 与词典频率先验 $w_{c_i,p} \ge 0$，用指示函数 $\mathbb{I}[p \in \mathcal{C}(c_i)]$ 把输出锁死在当前汉字 $c_i$ 的合法读音集 $\mathcal{C}(c_i)$ 内：

$$
P_{\mathrm{g2pW}}\!\left(p \;\middle|\; \mathbf{h}_i, c_i\right) = \frac{\mathbb{I}[p \in \mathcal{C}(c_i)]\, w_{c_i, p}\exp\!\left(\mathbf{u}_p^\top \mathbf{h}_i\right)}{\sum_{q \in \mathcal{C}(c_i)} w_{c_i, q}\exp\!\left(\mathbf{u}_q^\top \mathbf{h}_i\right)} \tag{5-18}
$$

其中 $\mathcal{C}(c_i)$ 为当前汉字 $c_i$ 在词典中的合法读音集合，$\mathbf{h}_i$ 为上下文隐态，$\mathbf{u}_p$ 为音节 $p$ 的原型向量，$w_{c_i,p}$ 为词典先验权重。**15 秒心算直觉**：在 `E05-12` 中，汉字“行”仅允许 `xíng / háng`，无约束 Softmax 被一个非法高分音节劫走 `70%` 概率导致误判；加上候选掩码后非法项全部清零，直接锁定 `háng`（`69%` 对 `31%`）。面对罕见姓氏或新品牌名，工业引擎（CosyVoice 3、IndexTTS）再叠加**内联拼音覆写**（`E05-13`）免重训补充覆盖。

![图108 前 TTS 文本卫生四级管线：口语对齐、forbidden_tokens 屏蔽、NSW 规整与多音字修补](../figures/fig108_concept_pre_tts_text_hygiene.png)

图 108 串起前 TTS 四级防线，底栏明确标出它与第 4 章 `ASR Post-ITN` 的严格互逆关系，生产测试须成对回归验收。

---

<a name="sec-5-4"></a>

## 5.4 副语言情感解耦、多人播客合成与声音编辑

做到“念准、像本人、不念乱码”后，高阶发声能力由三项能力拉开差距：**属性解耦**（把内容、韵律、音色拆开控制）、**多人播客合成**（还原自然抢话与基频呼应）与**零样本局部语音编辑**。

<a name="sec-5-4-1"></a>

### 5.4.1 属性因子分解与 Audio Pack v2 同人同句四情实听

普通克隆把音色、情绪和语速糊在一段参考音里，换用开心参考音时连陌生嗓音都会一并串进来。**NaturalSpeech 3**（`arXiv:2403.03100`）的 **FACodec** 借音素/$f_0$/说话人瓶颈与梯度反转层把三类属性压进近似正交的子空间，**Vevo / Vevo2**（`2502.07243`、`2508.16332`）进一步以自监督码本免标注解耦。实验 `E05-14` 验证，正交解耦把跨属性线性可预测方差 $R^2$ 从 `75.9%` 压至 **`3.8%`**（音色泄漏削减 `95%`）。

> **Audio Pack v2 同人同句四情对照试听（同一说话人、完全相同句子、严格共享 `export_gain = 1.004`）**：播放前请调低音量。下表四段 `16 kHz` WAV 来自本仓 `omni_audio_pack_v2`（`controlled_tts_demo` 离线受控合成教学对照，按真实来源如实标注，绝不冒充真人实录），文本一字未改——**“今天下午三点在会议室讨论新方案。”**。按从上到下依次试听，亲耳验证**在音色与字面完全锁定时**，单纯情绪韵律如何令三项声学物理量呈现严格单调分离（时长 `悲伤 > 中性 > 开心 > 愤怒`，中位 $f_0$ 与 $f_0$ 四分位距 IQR 则严格 `悲伤 < 中性 < 开心 < 愤怒`）：

| 试听音轨（16 kHz，同人同句，共享增益） | 时长 | 中位 $f_0$ / $f_0$ IQR | RMS（dBFS） | 听辨焦点（锁定同一声线与字面） |
|---|---:|---:|---:|---|
| [emo_same_text_sad.wav](../assets/audio/v2/scenes/emo_same_text_sad.wav) | **`4.99 s`** | `148 Hz` / `71 Hz` | `-18.5` | 语速最慢、音高最低、音调最平窄、高频最暗沉 |
| [emo_same_text_neutral.wav](../assets/audio/v2/scenes/emo_same_text_neutral.wav) | `3.24 s` | `237 Hz` / `104 Hz` | `-18.1` | 正常会议通知语速与平稳基频基准 |
| [emo_same_text_happy.wav](../assets/audio/v2/scenes/emo_same_text_happy.wav) | `2.57 s` | `310 Hz` / `146 Hz` | `-17.8` | 语速明显加快、基频抬升、音高起伏更活泼 |
| [emo_same_text_angry.wav](../assets/audio/v2/scenes/emo_same_text_angry.wav) | **`2.09 s`** | **`356 Hz` / `183 Hz`** | `-17.6` | 语速最急促、重音音高最高、4–8 kHz 锐度飙升 |

> **跨说话人对照补充**：若改用不同说话人的真实英语实录对照（如 [`MANIFEST.json`](../codes/chapters/ch06/audio/MANIFEST.json) 中的跨人唤醒度三轨），高唤醒男声绝对 $f_0$ 反而可能低于中性女声，这正是为何解耦体系必须把“说话人音域本底”与“语速/音高起伏/频谱亮度”拆进独立抽屉。

<a name="sec-5-4-2"></a>

### 5.4.2 多人播客对话与零样本局部语音编辑

单句 TTS 间硬插 `500 ms` 静音拼出的播客一听就僵硬。真实对话同时包含**非对称话轮转换偏移（FTO）**（自然换轮约 `+150～250 ms`，附和抢话呈负 FTO 重叠）与**跨轮基频协同**（接话方音高向对方柔和靠拢）。**Sesame CSM**、**Dia / Dia2**、**FireRedTTS-2**、**MOSS-TTS** 与第 17 章的 **VibeVoice / VoxCPM2** 均将多轮文本与历史音频并入统一上下文，单次推理调度双轨重叠（对话式多轮 TTS 的隔离部署与复现配方 `ARCH-35` 深入见 [`HB-02 §4`](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-4)）。

![图109 多人对话与播客合成的 A/B 双平行声轨负 FTO 重叠调度与跨轮基频协同对照](../figures/fig109_concept_podcast_dialogue_prosody.png)

图 109 直观拆开了“机械拼盘”与“自然播客”的差距：底栏的三段彩色负 FTO 重叠带（附和 `-700 ms`、笑声抢话 `-260 ms` 等，总重叠 `11.6%`）与协同系数 $\alpha_{\mathrm{ent}} = 0.25$ 的柔和基频靠拢，消除了中栏生硬的阶跃切音。

**单向因果 Transformer 怎样做到“双向可见”局部改词？——VoiceCraft 4 步走查例**。只靠从左到右单向注意力，为什么能在一段录好的话正中间改词，既无缝贴合左文语速与右文尾音，又能自由换成一个字数完全不同的新词？结合本仓实存原音 [`hero_zh_cafe_clean_3200ms.wav`](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)（3.20 s，`-18.4 dBFS`，尾句为 `"...送到 [三楼咖啡馆] 吧"`，播放前请调低音量），演示把其中 5 字区间 **`[三楼咖啡馆]`**（设占 10 帧码本）改为长度不同的 7 字新词 **`"四楼会议室大厅"`**（生成 14 帧）的 4 步重排全过程（形式化式 5-21 见下方折叠与 `E05-16`）：

1. **切段标记（原序拆三块）**：按时间轴把整段离散码本切成左文 $\mathbf{L}$（`"送到"`，6 帧）、待改段 $\mathbf{E}$（`"三楼咖啡馆"`，10 帧）与右文 $\mathbf{R}$（`"吧"`，4 帧），原总长 `20` 帧。
2. **尾部搬家（把洞挪到最右端）**：丢弃旧段 $\mathbf{E}$，用单个 `<MASK>` 占位留在原地，把右文 $\mathbf{R}$ 提前拼到 `<MASK>` 右侧，再追加第二个 `<MASK>` 作为新词生成起点——送入单向因果 Transformer 的重排前缀变成 **`[ L("送到") , <MASK> , R("吧") , <MASK> ]`**。
3. **变长续写（单向瞬间变双向）**：因果解码器从第二个 `<MASK>` 往后逐帧续写新文本 `"四楼会议室大厅"` 对应的声学码本 $\mathbf{E}_{\mathrm{new}}$，直到自主吐出 `<END>`（共 14 帧）。因为 $\mathbf{L}$ 和 $\mathbf{R}$ 全都在当前生成位置**左侧**，标准因果下三角掩码天然同时看见左文尾音和右文起音，而且不受原 `10` 帧定长牢笼限制！
4. **无损插回（还原变长成片）**：剥离 `<MASK>` 与 `<END>`，把新生成的 14 帧 $\mathbf{E}_{\mathrm{new}}$ 填回 $\mathbf{L}$ 与 $\mathbf{R}$ 之间，得到总长 `6 + 14 + 4 = 24` 帧的新序列 **`[ L("送到") , E_new("四楼会议室大厅") , R("吧") ]`**——左右未编辑声波逐帧零失真，衔接处韵律与呼吸自然连续。

零样本换声与局部修补的工程路线按场景归为三类：

| 应用路线 | 代表模型与出处 | 核心机制与许可提醒 |
|---|---|---|
| **零样本声音转换（VC）** | `kNN-VC`（MIT）、`OpenVoice`、`Vevo`、`Seed-VC` | 覆盖免训近邻、跨语换色、解耦与流匹配；留意 `Seed-VC` 的 `GPL-3.0`（`L23`） |
| **单向因果局部改词** | **VoiceCraft**（`2403.16973`） | 把待改区间挪到序列末尾实现单向因果下的双向可见插回（`E05-16`）；注意 CPML 非商权重（`L24`） |
| **指令编辑与溯源水印** | `FluentEditor2`、`SSR-Speech`、**Step-Audio-EditX**（`2511.03601`） | 覆盖局部修补、带水印编辑及开源 Apache-2.0 自然语言迭代改情绪与笑声 |

<details data-pdf-mode="open-compact"><summary>推导证明：属性正交探针、播客 FTO/基频协同调度与 VoiceCraft 双向重排（式 5-19 ～ 5-21）</summary>

**（1）属性正交性与线性泄漏探针（式 5-19，`E05-14`）**：对 $N$ 条样本标准化属性嵌入 $\tilde{\mathbf{Z}}_a \in \mathbb{R}^{N \times d_a}$ 与 $\tilde{\mathbf{Z}}_b \in \mathbb{R}^{N \times d_b}$，归一化互相关 Frobenius 范数与跨子空间岭回归解释方差 $R^2$ 为：

$$
\|\mathbf{R}_{ab}\|_F^{\mathrm{norm}} = \frac{1}{\sqrt{d_a d_b}}\left\|\frac{1}{N}\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_b\right\|_F \in [0, 1], \qquad R^2(a \to b) = 1 - \frac{\|\tilde{\mathbf{Z}}_b - \tilde{\mathbf{Z}}_a \hat{\mathbf{W}}_{a\to b}\|_F^2}{\|\tilde{\mathbf{Z}}_b\|_F^2} \tag{5-19}
$$

其中 $\hat{\mathbf{W}}_{a\to b} = (\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_a + \lambda N \mathbf{I})^{-1}\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_b$（$\lambda = 10^{-4}$）。

**（2）播客话轮偏移与跨轮基频协同（式 5-20，`E05-15`）**：第 $m$ 轮相对上一主话轮结束时刻 $t_{\mathrm{end}}^{\mathrm{prev}}$ 偏移 $\mathrm{FTO}_m$（负值表示重叠），跨说话人协同系数 $\alpha_{\mathrm{ent}} \in [0, 0.35]$ 下：

$$
t_{\mathrm{start}}^{(m)} = \max\!\left(0,\; t_{\mathrm{end}}^{\mathrm{prev}} + \mathrm{FTO}_m\right), \qquad f_0^{(m),\mathrm{eff}} = \begin{cases} (1 - \alpha_{\mathrm{ent}}) f_0^{(m),\mathrm{base}} + \alpha_{\mathrm{ent}} f_0^{\mathrm{prev},\mathrm{eff}}, & \text{if } m \ge 1 \text{ and } \mathrm{spk}_m \ne \mathrm{spk}_{\mathrm{prev}}, \\ f_0^{(m),\mathrm{base}}, & \text{otherwise} \end{cases} \tag{5-20}
$$

短附和轮若在上一主话轮结束前说完，不抢占主话轮时钟与前序主话者参考。

**（3）VoiceCraft 双向可见 token 重排（式 5-21，`E05-16`）**：将码本网格 $\mathbf{C} \in \mathbb{Z}^{T \times Q}$ 按待改区间 $[a, b)$ 切为左文 $\mathbf{L}$、待改段 $\mathbf{E}$ 与右文 $\mathbf{R}$，挪至序列末尾由因果 Transformer 生成变长替换段 $\mathbf{E}_{\mathrm{new}}$：

$$
\tilde{\mathbf{C}}_{\mathrm{VC}} = \bigl[\,\mathbf{L},\; \langle\mathrm{MASK}\rangle,\; \mathbf{R},\; \langle\mathrm{MASK}\rangle,\; \mathbf{E}_{\mathrm{new}},\; \langle\mathrm{END}\rangle\,\bigr] \tag{5-21}
$$

生成后剥离哨兵即可无损插回。

</details>

<a id="sec-5-4-3"></a>
<a id="sec-5-4-4"></a>

<details data-pdf-mode="open-compact"><summary>进阶选读：发音评测（CAPT）、无切分 GOP-SF 与歌唱质检（式 5-22 ～ 5-24）</summary>

`GOP-SF` 既用于外语自动纠音，也常作为 **TTS 上线前的自动发音质检探针**，免音素硬切分即可抓出多音字错读与吞音。经典强制对齐 $\mathrm{GOP}_{\mathrm{FA}}$ 依赖先验帧窗 $[t_1, t_2)$，在非空白音素表 $\mathcal{V}$ 上计算目标音素 $p$ 与帧内最强竞争音素 $q$ 的平均自然对数后验差（满分 `0`，落后越多越负）：

$$
\mathrm{GOP}_{\mathrm{FA}}(p;\, t_1, t_2) = \frac{1}{t_2 - t_1}\sum_{t=t_1}^{t_2-1}\left(\ln P(p \mid \mathbf{x}_t) - \max_{q \in \mathcal{V}} \ln P(q \mid \mathbf{x}_t)\right) \le 0 \tag{5-22}
$$

语速起伏导致切分偏移一两帧就会让 $\mathrm{GOP}_{\mathrm{FA}}$ 误杀正确发音。Cao 等人（`arXiv:2507.16838`）提出**无切分 CTC-GOP（`GOP-SF`）**：借[第 4 章 §4.1.1](04_asr-translation-speaker.md#sec-4-1-1)的 CTC 前向–后向变量 $\alpha_t(s), \beta_t(s)$（扩展序列长 $S = 2U + 1$）核算整句全路径边际对数似然：

$$
\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) = \mathrm{logsumexp}\!\bigl(\alpha_{T-1}(S-1),\; \alpha_{T-1}(S-2)\bigr), \qquad \sum_{s=0}^{S-1}\exp\!\bigl(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y}\mid\mathbf{X})\bigr) = 1 \tag{5-23}
$$

随后把待测第 $u$ 槽依次替换成每个候选音素 $q \in \mathcal{V}$ 得到 $\mathbf{y}_{u \leftarrow q}$，按“整句完形填空贝叶斯后验比取对数”得无切分 `GOP-SF` 与最大竞争变体 `GOP-SF-max`：

$$
\begin{aligned}
\mathrm{GOP}_{\mathrm{SF}}(u;\, \mathbf{y}, \mathbf{X}) &= \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \mathrm{logsumexp}_{q \in \mathcal{V}}\!\left(\ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})\right) \le 0, \\
\mathrm{GOP}_{\mathrm{SF\text{-}max}}(u;\, \mathbf{y}, \mathbf{X}) &= \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \max_{q \in \mathcal{V}} \ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X}) \le 0
\end{aligned} \tag{5-24}
$$

在 `E05-17` 算例中，当 `/ae/` 因语速右移 1 帧时，陈旧窗下的 $\mathrm{GOP}_{\mathrm{FA}}$ 跌至 `-1.51` 误报，而全路径边缘化的 $\mathrm{GOP}_{\mathrm{SF}}$ 稳守 `-0.01`，仅在真错读为 `/e/` 时给出 `-4.76` 强罚。线上可配 Top-$K$ 竞争剪枝控耗时；可解释纠音与歌唱评估另见 `TextPA`（`2509.14187`）、`VocalCritic`（`2512.02523`）与 `Sing-MD`（`2512.06999`）。

![图34 强制对齐 GOP-FA 与无切分 GOP-SF 在切分漂移下的对比](../figures/fig34_ch06_capt_gop_scoring.png)

图 34 展示旧窗 `[2, 4)` 错吃 `/k/` 帧导致 `GOP-FA` 误判，而 `GOP-SF` 自动覆盖漂移区间 `[3, 5)` 稳守满分附近。

</details>

---

<a name="sec-5-5"></a>

## 5.5 失效模式总览、奖励接口（零 RL 推导）与独立习题册

<a name="sec-5-5-1"></a>

### 5.5.1 向上游 RL 暴露的四维奖励接口与流匹配后训练衔接

现代旗舰（CosyVoice 3、IndexTTS 2.5、LongCat-AudioDiT2）普遍在预训练后接入奖励对齐。本章不推导强化学习策略梯度（归口[第 13 章 §13.2](13_audio-reinforcement-learning.md#sec-13-2)），仅明确 TTS 向上游暴露的四维归一化奖励接口 $R_{\mathrm{TTS}} = \sum_{j=1}^{4} w_j r_j$ 与单指标刷分反例：

| TTS 典型失效 | 暴露给第 13 章的归一化奖励信号 | 单指标过度优化引发的反例 |
|---|---|---|
| **漏字 / 吞音** | 可懂度 $r_{\mathrm{intel}} = \mathrm{clip}(1 - \mathrm{WER}, 0, 1)$ | 纯追低 WER 诱使语速拖慢为机械播音腔 |
| **音色漂移** | 音色保真 $r_{\mathrm{sim}} = \mathrm{clip}(\mathrm{SIM\text{-}o}, 0, 1)$ | 纯追高 `SIM-o` 复读参考音底噪与死板平调 |
| **时长失控** | 时长贴合 $r_{\mathrm{dur}} = \exp(-2\lvert\ln(D_{\mathrm{gen}}/D_{\mathrm{ref}})\rvert)$ | 机械锁死总时长吞掉换气停顿，显得急促窒息 |
| **复读 / 嗡鸣** | 稳定性 $r_{\mathrm{stab}} = \exp(-0.75\, N_{\mathrm{loop}})$ | 过度惩罚重复会误伤叠词、绕口令与自然笑声 |

面向连续流匹配 TTS 的后训练沿两条路消费该接口：**`FlowTTS-GRPO`** 将确定性 ODE 转为等价 SDE 注入随机探索以算组相对优势；**`DiffusionNFT`**（`LongCat-AudioDiT2` 与 DMDR 联动）则直接在前向速度目标上做正负奖励加权，避开反向噪声调度伤高频。无论哪条路线，都必须叠加**四维最小值短板护栏**：`E05-18` 复现显示，在重 WER 权重下，音色崩塌至 `0.35` 且拖慢 `1.65×` 的机械样本能刷出 `0.95` 虚高总分，甚至反超健康人声。

<a name="sec-5-5-2"></a>

### 5.5.2 全章五组核心机制可证伪失效边界总表

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程补救方案 |
|---|---|---|---|
| **高帧率上下文 AR** | 洁净参考音配精确转写 | `75 Hz` 下 5 s 参考音令提示占比超 `54%`，且底噪与错字原样泄漏 | 降帧至 `12.5 Hz` 或改全局音色前缀 |
| **句级标点切分流式** | 容忍 `> 500 ms` 起播延迟 | 攒满 8～15 字标点分句引入 `300–500 ms` 死等，卡死交互红线 | 切双向流式交错输入（2–5 词即起播） |
| **OT-CFM + Sway + CFG** | 早期分叉剧烈的并行合成 | $s < -1$ 致流时间倒退；$w_{\mathrm{cfg}} > 3.5$ 致共振峰削波刺耳 | 锁定 $s \in [-1,0]$、$w_{\mathrm{cfg}} \in [2,3]$ 或 2 步去 CFG 蒸馏 |
| **前 TTS 卫生与 `g2pW`** | LLM 驱动的实时语音播报 | 裸排版符诱发拼读与熵峰；无候选掩码 G2P 会输出非法音节 | 拆分展示/播报流 + `forbidden_tokens` + 候选掩码与内联拼音 |
| **奖励对齐与多轮播客** | 后训练优化与 10 分钟+ 对话 | 纯 WER 单目标诱发机械腔；长播客缺状态锚定易角色漂移 | 绑四维最小值短板监控；配跨轮音色锚定 |

<a id="omni-mini-4"></a>

> **Omni-Mini 零 GPU 贯通站 4 / 9（Day 6 · 单流发声贯通）**：承接[第 4 章 · 站 3](04_asr-translation-speaker.md#omni-mini-3)，先在 [Lab 3](../assets/readme/lab/lab03_flow_matching_ode.html) 观察 OT-CFM 与 CFG 过冲，再运行 `.venv/bin/python -m codes.chapters.ch06.chapter06_experiments --exercise E05-07` 与 `--mode student --check-student` 补全 `codes/chapters/ch06/student/stubs.py`；完成后前往[第 6 章 · 站 5](06_multistream-omni-architectures.md#omni-mini-5)。

> **下一章接力棒（`Ch 5 → Ch 6`）**：至此，你已把单流“听写（第 4 章）”与单流“发声（第 5 章）”彻底打通，也看清了流式首包与韵律保真的全部护栏。但如果把听、说、看装进同一个全模态大脑，单流自回归立刻会撞上多层码本排布、词表概率争夺与长对话显存爆炸三道新墙。下一章[第 6 章 · 多流自回归与统一全模态主干架构](06_multistream-omni-architectures.md)先从“原生早融合 vs 适配器拼接”第一性原理对决开篇，带你亲手拆解 Thinker–Talker 双脑解耦、3D TMRoPE 挂钟与定长磁力黑板。

### 配套动手微玩具与独立习题册（E05-01 ～ E05-18，共 18 题，含 CAP-05）

> 为保持主干正文聚焦核心原理、避免题干下方直接剧透解答，本章全部 **18 道零 GPU 分阶练习（E05-01 ～ E05-18）**及独立系统设计大题 **`CAP-05`** 收录于《卷三》配套习题册。
>
- **10 秒可听崩塌微玩具（`toy05`）**：运行 `.venv/bin/python scripts/omni_lab.py toy 05`，亲耳对比“OT-CFM 流匹配 CFG 过冲刺耳”（支持 `--in your_voice.wav`；`--student` 对应并校验[第 8 章 `E08-05`](../exercises/ex08_music-sfx-av-generation.md#e08-05)的双条件 CFG 速度场填空）。
- **打开本章完整习题与分步解析**：[第 5 章 · 语音合成、零样本克隆、流匹配与对话式发声 · 配套习题册（18 题，含 CAP-05）](../exercises/ex05_tts-speech-generation.md)（直达 [CAP-05 系统设计大题](../exercises/ex05_tts-speech-generation.md#cap-05)）
- **按题号一键校验学生填空**：`.venv/bin/python scripts/omni_lab.py check E05-01` 或 `check ch05`

## 延伸阅读与核心文献

1. **离散自回归与混合流式 TTS**：VALL-E / X / 2 (`arXiv:2301.02111`, `2303.03926`, `2406.05370`); XTTS-v2 (`arXiv:2406.04904`); Seed-TTS (`arXiv:2406.02430`); CosyVoice 1–3 (`arXiv:2407.05407`, `2412.10117`, `2505.17589`); Qwen3-TTS (`arXiv:2601.15621`); Spark-TTS (`arXiv:2503.01710`); IndexTTS 1–2.5 (`arXiv:2502.05512`, `2506.21619`, `2601.03888`); MiniMax-Speech (`arXiv:2505.07916`); Voxtral TTS (`arXiv:2603.25551`); Fish Audio S1/S2/Drama 3 (`arXiv:2411.01156`, `2603.08823`, `2610.18010`); StepAudio 3 Gen (`arXiv:2609.12945`); FireRedTTS-2 (`arXiv:2509.02020`); Kyutai DSM-TTS & Pocket TTS (`arXiv:2509.08753`, `2509.06926`); AFTER (`arXiv:2612.21839`).
2. **流匹配、引导、掩码扩散与轻量化**：OT-CFM (`arXiv:2210.02747`); CFG (`arXiv:2207.12598`); Voicebox (`arXiv:2306.15687`); Matcha-TTS (`arXiv:2309.03199`); E2-TTS (`arXiv:2406.18009`); DiTTo-TTS (`arXiv:2406.11427`); F5-TTS (`arXiv:2410.06885`); MegaTTS 3 (`arXiv:2502.18924`); ZipVoice (`arXiv:2506.13053`); SupertonicTTS (`arXiv:2503.23108`); SoundStorm (`arXiv:2305.09636`); MaskGCT (`arXiv:2409.00750`); Chatterbox-Flash (`arXiv:2605.30748`); StyleTTS 2 & iSTFTNet (`arXiv:2306.07691`, `2203.02395`); VibeVoice (`arXiv:2508.19205`); VoxCPM2 (`arXiv:2606.06928`).
3. **前 TTS 文本卫生与多音字消歧**：Ready to Speak (`arXiv:2609.01246`); MiniCPM-o 4.5 (`arXiv:2604.27393`); PolyNorm (`arXiv:2511.03080`); GPT-TN (`arXiv:2309.13426`); CPPF (`arXiv:2309.07413`); g2pW (`arXiv:2203.10430`).
4. **解耦控制、声音编辑、发音评测与基准**：NaturalSpeech 2/3 (`arXiv:2304.09116`, `2403.03100`); Vevo / Vevo2 (`arXiv:2502.07243`, `2508.16332`); FreeVC (`arXiv:2210.15418`); kNN-VC (`arXiv:2305.18975`); OpenVoice (`arXiv:2312.01479`); Seed-VC (`arXiv:2411.09943`); VoiceCraft (`arXiv:2403.16973`); FluentEditor 1–2 (`arXiv:2309.11725`, `2410.03719`); SSR-Speech (`arXiv:2409.07556`); Step-Audio-EditX (`arXiv:2511.03601`); GOP-SF (`arXiv:2507.16838`); TextPA (`arXiv:2509.14187`); VocalCritic (`arXiv:2512.02523`); Sing-MD / VocalVerse (`arXiv:2512.06999`); Singing Survey (`arXiv:2601.12153`); EmergentTTS-Eval (`arXiv:2505.23009`); TTSDS2 (`arXiv:2506.19441`); InstructTTSEval (`arXiv:2506.16381`); DiffRO (`arXiv:2507.05911`).
