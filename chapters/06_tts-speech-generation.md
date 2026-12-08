# 第 6 章 语音合成、零样本克隆与对话式发声

🌐 **简体中文** ｜ [English](../chapters_en/06_tts-speech-generation.md)

如果说第 5 章解决的是“让模型把声音准确听懂并转成结构化文本”，那么本章面对的则是完全相反却同样棘手的逆问题：**一对多映射（One-to-Many Mapping）**。同一句“你真厉害”，既可以由低沉男声以讽刺语调缓慢说出，也可以由清亮女声带着笑意飞快吐出，背后对应的梅尔频谱与基频曲线截然不同。

传统级联语音合成把问题切碎为文本规整、字素转音素、声学模型、时长预测与声码器五个孤立模块，误差逐级放大且丢弃上下文语用。进入大语言模型时代后，现代零样本语音合成收敛为三大技术主线：以离散语音 token 为核心的**自回归与混合流式架构**、以最优传输条件流匹配为核心的**非自回归并行合成**，以及面向超长播客与极简端到端渲染的**连续无 Tokenizer 与离散扩散前沿**（后者完整理论归口第 15 章）。

本章围绕“能听清、像本人、够自然、低延迟、不出错”五项核心指标，依次拆解自回归与混合流式 TTS（§6.1）、非自回归流匹配与掩码生成（§6.2）、生产管线中最易被忽视的前 TTS 文本卫生层与多音字消歧（§6.3）、副语言情感控制、多人对话合成、声音编辑与发音评测（§6.4），并在 §6.5 系统收束失效模式与面向第 11 章的奖励信号接口。

> **前置门槛与双轨阅读指引**：本章属于 **关卡 2b（Gate 2b）**，默认读者已完成[第 0 章](00_math-foundations.md)中的 CTC 前向动态规划、OT-CFM 流匹配与无分类器引导（CFG）预备知识，并了解第 3 章的 RVQ/FSQ 语音编解码与第 4 章的多流自回归基础。首遍通读可跳过 §6.4.4 标有 `[★★ 进阶选读]` 的无切分 CTC-GOP 发音评测与歌唱评估专题；所有纯 NumPy 零 GPU 验证实验位于 [`chapter06_experiments.py`](../codes/chapters/ch06/chapter06_experiments.py)，两套统一增益试听音频位于 [`codes/chapters/ch06/audio/`](../codes/chapters/ch06/audio/MANIFEST.json)。

---

<a name="sec-6-1"></a>

## 6.1 自回归语音合成与混合流式架构：VALL-E、CosyVoice 2/3、Qwen3-TTS 与 Spark-TTS

在进入架构剖析与定量指标前，先把本章高频出现的六项核心评测指标做最小操作定义，避免“先用后定义”。完整评测协议、听测置信区间与数据集陷阱统一归口第 13 章。

> **最小操作指标盒（TTS 评测六要素，详见第 13 章）**
>
> 1. **可懂度 `WER` / `CER`（%，$\downarrow$）**：将合成语音送入固定参考 ASR（英文常用 `Whisper-large-v3`，中文常用 `Paraformer-zh`）识别后与目标文本计算的词错率或字错率；依赖文本归一化脚本，跨论文对比须核验同一 ASR 裁判。
> 2. **说话人相似度 `SIM-o` 与 `SIM-r`（$[0, 1]$，$\uparrow$）**：使用微调 `WavLM-large` 说话人验证模型提取嵌入后的余弦相似度。`SIM-o` 与**原始真实参考音频**比对，反映端到端克隆保真；`SIM-r` 与**编解码器重建参考音频**比对，会系统性偏高且掩盖编解码失真。
> 3. **客观自然度代理 `UTMOS`（$1\sim 5$，$\uparrow$）与分布距离 `TTSDS2`（$\uparrow$）**：`UTMOS` 预测平均意见分但仅作粗筛代理；`TTSDS2`（`arXiv:2506.19441`）在多维度声学分布上计算 2-Wasserstein 得分，与真人主观评分相关性更稳健，但**任何客观代理指标都不等同于真人盲听 MOS/CMOS**。
> 4. **首包音频延迟 `TTFA`（$\mathrm{ms}$，$\downarrow$）与实时率 `RTF`（$\downarrow$）**：`TTFA` 指从收到首个可合成文本片段至吐出第一帧可播波形的墙钟耗时；`RTF` 按**新增输出音频时长**归一化，小于 $1.0$ 代表快于实时播放，须同步注明并发路数与硬件型号。

在深入具体公式之前，先用一张**2026 语音合成四象限全景图**锁定全书全部 TTS 范式的坐标与章节分工，避免读者在离散自回归、流匹配、掩码扩散与无 Tokenizer 连续方案之间迷失：

| 架构象限 | 生成空间与时序范式 | 2023～2026 代表旗舰 | 核心权衡与全书归口 |
|---|---|---|---|
| **象限 Ⅰ：离散自回归与混合流式** | 离散语义/声学 token + 因果 AR（直出或配因果 CFM） | VALL-E / X / 2、XTTS-v2、CosyVoice 1～3、Qwen3-TTS、Spark-TTS、Llasa、Fish S1/S2/Drama 3、Higgs v2/v3、Kyutai DSM、StepAudio 3 Gen、IndexTTS 2/2.5、MiniMax 2.5/2.6、Voxtral-4B-TTS、Zonos、NeuTTS | 韵律最活、流式 TTFA 最低（~$97\sim 150\ \mathrm{ms}$），须防暴露偏差与四层许可陷阱（**本节 §6.1 核心**） |
| **象限 Ⅱ：非自回归掩码离散扩散** | 离散 token + 并行余弦解蔽或块扩散 | **SoundStorm**（`2305.09636`）、**MaskGCT**（`2409.00750`）、**Chatterbox-Flash**（`2605.30748`）、LLaDA-TTS | 并行免复读、可与块因果结合流式化（§6.2 概念预览，完整 CTMC/ELBO 推导见[第 15 章 §15.3](15_continuous-and-diffusion-audio-lm.md#sec-15-3)） |
| **象限 Ⅲ：连续非自回归流匹配 / DiT** | 连续梅尔谱或 VAE 潜变量 + OT-CFM / 轻量前馈 | **NaturalSpeech 2**（`2304.09116`）、**StyleTTS 2**（`2306.07691`）/ Kokoro-82M、Voicebox、Matcha-TTS、E2-TTS、**DiTTo-TTS**（`2406.11427`）、F5-TTS、MegaTTS 3、**Supertonic-3**（`2503.23108`）、ZipVoice | 零循环、高吞吐与显式时长控制，需预估总长与控制 CFG 过冲（**§6.2 核心**） |
| **象限 Ⅳ：无 Tokenizer 连续潜空间 AR** | 连续 VAE/梅尔帧 + 因果 AR（高斯 / 局域扩散 / 单步流头） | **MELLE**（`2407.08551`）、**FELLE**（`2502.11128`）、**VibeVoice**（`2508.19205`）、**Kyutai Pocket TTS / CALM**（`2509.06926`）、**VoxCPM2**（`2606.06928`） | 打破离散量化上限、原生高采样或超低帧率长播客（完整理论推导见[第 15 章 §15.2](15_continuous-and-diffusion-audio-lm.md#sec-15-2)） |

<a name="sec-6-1-1"></a>

### 6.1.1 物理与信息论直觉：为何自回归语言模型天然擅长韵律，却容易“卡带”和“漏字”？

把语音合成看作一场即兴朗诵。非自回归模型像事先画好完整五线谱再一次涂色，拍子绝对整齐却容易显得刻板；自回归语音语言模型则像真人一边念一边听自己刚发出的声音，自然地决定在哪里停顿换气、哪里拖长重读、何时带出轻笑。

这种自由度背后的信息论代价叫**暴露偏差（Exposure Bias）**。训练时模型每一步看到的都是教师强制的完美历史语音 token；推理时模型必须消费自己上一步采样出来的 token。由于高帧率编解码器（如 $75\ \mathrm{Hz}$）中相邻帧高度冗余，一旦声学历史里出现微小抖动，注意力光标就可能产生两种互补灾难：要么原地打转陷入低熵死循环（“卡带/复读”），要么高熵失焦直接跨过中间字词（“漏字/跳词”）。

<a name="sec-6-1-2"></a>

### 6.1.2 零样本克隆与两条自回归主干路线：纯 Codec AR vs. 混合 AR + 因果流匹配

自 Microsoft 提出 **VALL-E**（`arXiv:2301.02111`）与跨语种先驱 **VALL-E X**（`arXiv:2303.03926`），以及早期开源多语克隆里程碑 **XTTS-v2**（`arXiv:2406.04904`，代码 MPL-2.0 而权重为 **CPML 非商用 `L24`**）以来，现代自回归 TTS 围绕**零样本声音克隆**分化出两条清晰路线：

- **纯离散编解码自回归（Pure Codec AR）**：文本 token 经大语言模型直接预测离散音频 token，再由因果声码解码器还原波形，跳过迭代流匹配，天然适配低延迟流式与标准 LLM 推理栈。代表体系涵盖 **Llasa**（`2502.04128`）、**Orpheus-TTS**、**Fish Audio S1 / S2 / Drama 3**（`2411.01156`、`2603.08823`、`2610.18010`，营收低于 50 万美元许可 `L10`）、**Kyutai DSM-TTS**（`arXiv:2509.08753`，MIT 代码配 **CC-BY-4.0 商用权重**）、**StepAudio 3 Gen**（`arXiv:2609.12945`，中文拟人 TTS 榜单榜首 `1755.3 Elo`），以及 **Higgs Audio v2 / v3**——Boson AI 5.8B DualFFN 与 ~4B 25 Hz 8-RVQ 100+ 语种表现力路线，但须警惕 **`L16` 非商用与活跃用户上限**。端侧轻量路线则有 **Zyphra Zonos-v0.1**（1.6B Transformer/Mamba，Apache-2.0，须隔离 GPLv3 `espeak-ng`）与 **NeuTTS**（0.5B Qwen2 配 `NeuCodec`），后者 `Air` 为 Apache-2.0 而 `Nano/2E` 受 `L22` 营收条款约束。
- **混合两阶段（Hybrid AR + 因果流匹配 / 声学解码）**：第一阶段由 AR LLM 只预测高语义密度、低冗余的离散语义 token；第二阶段由条件流匹配（OT-CFM）或流式声学模块结合参考声学提示渲染梅尔谱与波形，兼顾长句稳健度与高音色保真。除 CosyVoice、IndexTTS 与 MiniMax 外，Mistral 开源的 **Voxtral-4B-TTS**（`arXiv:2603.25551`）同样采用 AR 语义 + 流匹配声学，但权重受 EARS/IndicVoices-R 数据血统限制为 **CC-BY-NC-4.0**（`L03`），商用须改用商业 API `Voxtral Mini TTS 3`。

下表汇总两条路线的代表体系在 token 帧率、声学还原、克隆接口与许可/延迟口径上的关键分野：

| 代表模型 | 论文 / 许可要点 | 语音 token 与帧率 | 声学还原路线 | 零样本克隆与可控特性 | 公开延迟 / 吞吐口径 |
|---|---|---|---|---|---|
| **VALL-E / X / 2** | `2301.02111` / `2303.03926` / `2406.05370`（闭源） | EnCodec 8-RVQ，$75\ \mathrm{Hz}$ | AR（RVQ-1）+ NAR（RVQ-2..8） | 3 s 续写；X 开启跨语克隆，v2 引入重复感知采样 | 离线全句生成 |
| **Spark-TTS** | `2503.01710`（权重 CC-BY-NC-SA `L05`） | **BiCodec** 语义流 + 固定全局说话人 token | 单流 Qwen2.5-0.5B 直接解码（无 CFM） | 全局属性 token + CoT 调节性别、音高、语速 | 单主干流式友好 |
| **Qwen3-TTS-12Hz** | `2601.15621`（**Apache-2.0** 0.6B/1.7B） | 16 码本（1 语义 + 15 RVQ），**$12.5\ \mathrm{Hz}$** | 双轨 AR + **轻量因果 ConvNet**（500 万小时、10 语种） | 3 s 续写 + 自然语言音色设计（VoiceDesign） | 首包延迟约 **$97\ \mathrm{ms}$**（vLLM-Omni $64\ \mathrm{ms}$） |
| **StepAudio 3 Gen** | `2609.12945`（阶跃星辰） | 离散多码本 RVQ | 统一音频离散 AR + 理解适配器 | 中文拟人 TTS 榜首 `1755.3 Elo`、音色设计 `1668.5 Elo` | 统一语音/音效/音乐生成 |
| **Kyutai DSM-TTS** & **Pocket TTS** | `2509.08753` / `2509.06926`（**CC-BY-4.0** 商用友好） | Mimi $12.5\ \mathrm{Hz}$ 离散 / 连续 CALM | 延迟流 AR（750M/1.6B）/ 1 步流映射（~100M） | DSM 长句 EN 1.72%；Pocket TTS 仅 100M CPU 6× 实时 | Pocket CPU TTFA 约 **$200\ \mathrm{ms}$** |
| **Fish Audio S2 / Drama 3** | `2603.08823` / `2610.18010`（`<$500k` 许可 `L10`） | GFSQ / 多层离散音频 token | 纯 LLM 双层 AR（去传统 G2P） | S2 多语强健（ZH 2.65% / EN 2.43%）；Drama 3 多角色戏剧 | 适配标准 LLM 流式引擎 |
| **Higgs Audio v2 / v3** | Boson AI（**NC / 100k AAU 陷阱 `L16`**） | 25 Hz 8-RVQ 离散码本 | DualFFN 5.8B（v2）/ ~4B Qwen3 AR（v3） | 100+ 语种、自动韵律与内联情绪/音效标签 | SGLang-Omni 亚 268 ms TTFA |
| **Voxtral-4B-TTS** | `2603.25551`（**CC-BY-NC-4.0 `L03`**） | Voxtral Codec 语义 + 声学 | AR 语义流 + 流匹配声学还原 | EN WER `1.23%`、UTMOS `4.11`（商业 API 35 语 ~90 ms） | 流式语音代理优化 |
| **CosyVoice 1 / 2 / 3** | `2407.05407` / `2412.10117` / `2505.17589`（**Apache-2.0**） | ASR/FSQ/多任务监督语义，$25\ \mathrm{Hz}$ | AR LLM + **块感知因果 OT-CFM** + **HiFTNet** | 上下文续写、内联拼音修补与可微奖励对齐（§11.4） | 双向流式首包约 **$150\ \mathrm{ms}$** |
| **IndexTTS / 2 / 2.5** | `2502.05512` / `2506.21619` / `2601.03888`（`L10`） | 语义 token，$25\ \mathrm{Hz}$（v2.5 压缩至 0.8B） | AR T2S（显式时长）+ NAR S2M（v2.5 用 Zipformer） | 精确配音时长控制 + **音色-情感解耦**双参考 | v2.5 RTF 较 v2 提速 $2.28\times$ |
| **MiniMax Speech 2.5 / 2.6** | 承袭 `2505.07916`（商用 API） | 可学习说话人编码器 + AR 语音流 | AR Transformer + Flow-VAE | **免参考音频转写**零样本克隆、40+ 语种 Fluent LoRA + 原生 TN | 商用流式 **$<250\ \mathrm{ms}$** |
| **FireRedTTS-2** | `2509.02020`（**Apache-2.0**） | 流式语义 Tokenizer，**$12.5\ \mathrm{Hz}$** | 文本-语音交错双 Transformer | 长对话播客上下文与参考音色保持 | 首包延迟约 **$140\ \mathrm{ms}$** |

> **商业云端 TTS 2026-12 锚点（详见 `2026-12.json`）**：**MiniMax Speech 2.5 / 2.6** 按 `$60/$100` 每百万字计费，且需澄清论文 `2505.07916` 中的“免转写”仅指参考音频免文本标注而非输入文本免写。**Google Gemini 3.8 Flash / Flash-Lite TTS** 覆盖 130 / 101 语种，2026 年底前定价 `$9` / `$6` 每百万输出音频 token，全面取代旧版 2.5 Flash Preview TTS；**ElevenLabs Eleven v4 / v4 Turbo** 支持 90+ 语种与 10,000 字上下文，`v4 Turbo` 约 $100\ \mathrm{ms}$ TTFA，定价 `$0.04` / `$0.08` 每千字。

<a name="sec-6-1-3"></a>

### 6.1.3 零跳步数学推导：提示拼接开销、熵坍缩与熵峰检测、及流式 TTFA 预算

我们从数学上定量刻画自回归 TTS 的三项核心工程机制，并在退化极限下自检，所有数值均与实验 `E06-01`～`E06-04` 严格一致。

#### 1. 零样本上下文续写 vs. 全局说话人前缀的序列成本

设参考文本含 $L_{\mathrm{txt},p}$ 个 token、目标文本含 $L_{\mathrm{txt},y}$ 个 token，参考音频时长 $D_p$、目标合成时长 $D_y$，声学分词帧率为 $f_r$，多码本总层数为 $Q$。

在**上下文声学续写（In-Context Prompt Continuation）**范式下，系统把参考文本与目标文本拼作前缀，再把参考音频帧拼在目标语音帧之前，生成联合条件概率：

$$P_{\theta}\!\left(\mathbf{a}_{1:T_y} \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}\right) = \prod_{t=1}^{T_y} P_{\theta}\!\left(a_t \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}, \mathbf{a}_{<t}\right), \qquad T_p = \mathrm{round}(D_p f_r),\; T_y = \mathrm{round}(D_y f_r) \tag{6-1}$$

时间主干总序列步数与提示前缀占比分别为：

$$S_{\mathrm{concat}} = L_{\mathrm{txt},p} + L_{\mathrm{txt},y} + T_p + T_y, \qquad r_{\mathrm{prompt}} = \frac{L_{\mathrm{txt},p} + T_p}{S_{\mathrm{concat}}} \tag{6-2}$$

若改用**全局固定说话人前缀**，例如 Spark-TTS 的 $K_{\mathrm{spk}} = 32$ 个全局 token 或 MiniMax 的可学习说话人嵌入，则无须拼入参考文本与逐帧声学提示。此时总步数缩减为 $S_{\mathrm{global}} = K_{\mathrm{spk}} + L_{\mathrm{txt},y} + T_y$，自回归主干二次注意力开销的理论节约为：

$$\eta_{\mathrm{quad}} = 1 - \left(\frac{S_{\mathrm{global}}}{S_{\mathrm{concat}}}\right)^2 \tag{6-3}$$

**极小手算与实验核验（`E06-03`）**：取 $L_{\mathrm{txt},p} = 15,\ L_{\mathrm{txt},y} = 20,\ D_p = 5.0\ \mathrm{s},\ D_y = 4.0\ \mathrm{s}$，逐项核算：

- 若沿用 $75\ \mathrm{Hz}$ EnCodec，$5\ \mathrm{s}$ 提示即占 $T_p = 375$ 帧，总步数高达 $S_{\mathrm{concat}} = 15 + 20 + 375 + 300 = \mathbf{710}$ 步，提示占比 $r_{\mathrm{prompt}} = \mathbf{54.93\%}$；
- 帧率降至 $25\ \mathrm{Hz}$ 后，总步数跌至 $260$ 步；
- 降至 $12.5\ \mathrm{Hz}$（Qwen3-TTS-12Hz / FireRedTTS-2）后，$T_p = 62,\ T_y = 50$，总步数仅 $\mathbf{147}$ 步，较 $75\ \mathrm{Hz}$ 缩短 $\mathbf{4.83\times}$；
- 替换为 $K_{\mathrm{spk}} = 32$ 全局前缀后，$S_{\mathrm{global}} = 32 + 20 + 50 = \mathbf{102}$ 步，二次注意力再省 $\eta_{\mathrm{quad}} = 1 - (102/147)^2 = \mathbf{51.85\%}$。

**退化极限自检**：当目标合成很长（$T_y \gg T_p$）时，$r_{\mathrm{prompt}} \to 0$，提示开销被摊薄；但在实时对话短回复（$D_y \approx 1\sim 3\ \mathrm{s}$）场景下，高帧率上下文续写会把超过一半的 Prefill 算力浪费在重复编码参考音色上。

#### 2. 步级香农熵诊断、注意力单调性探针与重复感知采样

记自回归声学解码器在第 $t$ 步输出的离散 token 概率分布为 $\mathbf{p}_t \in \Delta^{V-1}$，其步级香农熵与归一化熵定义为：

$$H_t = -\sum_{k=1}^{V} p_{t,k}\ln p_{t,k} \in [0, \ln V], \qquad \tilde{H}_t = \frac{H_t}{\ln V} \in [0, 1] \tag{6-4}$$

结合每步发射的 token 序列 $a_{1:T_y}$ 与交叉注意力矩阵 $\mathbf{A} \in \mathbb{R}^{T_y \times L_{\mathrm{txt}}}$（每行归一化求和为 $1$），定义文本期望光标位置 $\mu_t$ 与光标速度 $\Delta\mu_t$：

$$\mu_t = \sum_{i=0}^{L_{\mathrm{txt}}-1} i \cdot A_{t,i}, \qquad \Delta\mu_t = \mu_t - \mu_{t-1} \quad (t \ge 1) \tag{6-5}$$

据此可把自回归 TTS 的两类经典听觉故障严格量化为可实时监控的线上告警信号：

- **对齐漂移与漏字（Entropy Spike + Forward Jump）**：当某步概率平坦化（$\tilde{H}_t \ge \eta_{\mathrm{high}}$）且光标发生大跨步跃迁（$\Delta\mu_t > \Delta_{\mathrm{skip}}$）时，中间文本列最大注意力覆盖 $\max_t A_{t,i} < \eta_{\mathrm{cov}}$，对应字词在波形中彻底消失。
- **复读死循环（Entropy Collapse + $n$-gram Loop）**：当模型锁定在极低熵局部环路（连续多步 $\tilde{H}_t \le \eta_{\mathrm{low}}$），同时滑窗内重复出现相同 $n$-gram 语音 token 且光标停滞（$|\Delta\mu_t| \le \Delta_{\mathrm{stall}}$）时，输出退化为无限结巴或嗡鸣。

针对复读死循环，**重复感知采样**（VALL-E 2 思路）在采样前对最近滑窗 $\mathcal{W}_t$ 内已出现 token 施加线性频次惩罚，并对达到连续重复上限 $M_{\max}$ 的尾部 token 施加硬屏蔽：

$$\tilde{z}_{t,k} = \begin{cases} -\infty, & \text{if } a_{t-M_{\max}:t-1} = (k,\dots,k), \\ z_{t,k} - \lambda_{\mathrm{rep}}\,\mathrm{count}_{\mathcal{W}_t}(k), & \text{otherwise}, \end{cases} \qquad \tilde{p}_{t,k} = \frac{\exp(\tilde{z}_{t,k}/T_{\mathrm{temp}})}{\sum_{j} \exp(\tilde{z}_{t,j}/T_{\mathrm{temp}})} \tag{6-6}$$

在实验 `E06-01` 中（$V=16,\ \ln 16 = 2.7726\ \mathrm{nats}$），健康解码步熵为 $1.3512\ \mathrm{nats}$；第 4 步对齐松动时熵骤飙至 $\mathbf{2.7339\ \mathrm{nats}}$ 触发尖峰告警；第 $8\sim 11$ 步陷入二元环路时熵骤降至 $\mathbf{0.2763\ \mathrm{nats}}$。施加式 (6-6) 后，连续重复两次的 token 1 概率由 $0.7305$ 直接压零（$0.0$）。

实验 `E06-02` 进一步在交叉注意力矩阵上验证：正常朗读对角聚焦度为 $0.9026$ 且漏词为空，跳词故障准确检出漏掉的 `[2, 3]` 号 token 与第 5 步跃迁，结巴故障准确检出第 `[5, 6, 7, 8]` 步停滞。

#### 3. 流式首包音频延迟（TTFA）的精确加法分解

在线语音助手要求双向流式：大语言模型每吐出几个字，TTS 就要立刻合成可播放波形。需要区分 **ASR 采集等待**与 **TTS 生成等待**——TTS 无需等待物理录音流过一帧，首包延迟由四项墙钟耗时累加决定：

$$\mathrm{TTFA} = \underbrace{\frac{N_{\mathrm{txt}}^{\mathrm{wait}}}{R_{\mathrm{txt}}}}_{L_{\mathrm{txt\_wait}}} + \underbrace{(N_{\mathrm{chunk}} + N_{\mathrm{la}})\cdot t_{\mathrm{LM}}}_{L_{\mathrm{LM\_gen}}} + \underbrace{t_{\mathrm{dec}}}_{L_{\mathrm{dec}}} + \underbrace{t_{\mathrm{ola}}}_{L_{\mathrm{ola}}} \tag{6-7}$$

其中首段文本等待 $L_{\mathrm{txt\_wait}}$ 取决于起播文本 token 数 $N_{\mathrm{txt}}^{\mathrm{wait}}$ 与上游速率 $R_{\mathrm{txt}}$；自回归生成耗时 $L_{\mathrm{LM\_gen}}$ 取决于首块帧数 $N_{\mathrm{chunk}}$、前瞻帧数 $N_{\mathrm{la}}$ 与单帧耗时 $t_{\mathrm{LM}}$；$t_{\mathrm{dec}}$ 为因果声学/声码耗时，$t_{\mathrm{ola}}$ 为重叠相加缓冲。

对应稳态流式实时率须按**单块新增音频时长** $D_{\mathrm{chunk}} = N_{\mathrm{chunk}} / f_r$ 归一化（呼应音频评测红线 3）：

$$\mathrm{RTF}_{\mathrm{steady}} = \frac{N_{\mathrm{chunk}}\cdot t_{\mathrm{LM}} + t_{\mathrm{dec}}}{N_{\mathrm{chunk}} / f_r} < 1 \tag{6-8}$$

在实验 `E06-04` 的参数化瀑布对比中，四类代表管线的首包延迟差距清晰可见：

- **Qwen3-TTS-12Hz**：$12.5\ \mathrm{Hz}$、$N_{\mathrm{chunk}}=1$、零前瞻与因果卷积解码器，$25 + 48 + 24 + 0 = \mathbf{97.0\ \mathrm{ms}}$；
- **FireRedTTS-2**：$12.5\ \mathrm{Hz}$ 双 Transformer 交错流，首包为 $\mathbf{140.0\ \mathrm{ms}}$；
- **CosyVoice 2/3**：$25\ \mathrm{Hz}$ 语义流配块感知因果流匹配（$N_{\mathrm{chunk}}=5,\ N_{\mathrm{la}}=3$），首包约 $\mathbf{150.0\ \mathrm{ms}}$；
- **离线全句 NAR 模型**：须等完 $24$ token 整句文本加全句 DiT 积分，$800 + 260 = \mathbf{1{,}060.0\ \mathrm{ms}}$，Qwen3-TTS-12Hz 首包响应快了 **$\mathbf{10.93\times}$**。

**退化极限自检**：当模型要求整句双向注意力（$N_{\mathrm{la}} \to T_y$）时，式 (6-7) 中首包延迟线性随句长膨胀，彻底退化为离线模式；反之若仅靠压缩 $N_{\mathrm{chunk}}=1$ 但 $t_{\mathrm{LM}} + t_{\mathrm{dec}} > 1/f_r$，则 $\mathrm{RTF}_{\mathrm{steady}} > 1$，首包虽快却会在第二包起持续卡顿断音。

<a name="sec-6-1-4"></a>

### 6.1.4 配套图示导读

阅读以下两张图时，建议将微观动态故障曲线与宏观架构谱系对照理解：

![图30 自回归 TTS 步级香农熵曲线：健康解码、跳词熵峰与复读低熵坍缩对照](../figures/fig30_ch06_ar_tts_entropy_loop.png)

![图107 自回归编解码 LM、非自回归 OT-CFM 流匹配与 MaskGCT 掩码生成范式对照](../figures/fig107_concept_ar_vs_cfm_maskgct.png)

- 在**图 30** 中，横轴为自回归解码步 $t$，纵轴为步级香农熵 $H_t$。健康朗读稳定落在中熵走廊；对齐松动处出现逼近 $\ln V$ 的尖锐熵峰；一旦陷入局部重复循环，曲线骤跌至近零熵地板并锁死，直观呈现“过平（跳词）”与“过尖（复读）”两种互补失稳机制。
- 在**图 107** 中，自上而下对比三条主流 TTS 信息流：上排为 AR Codec / 混合流式（强韵律自由度、天然流式、需防暴露偏差）；中排为非自回归 OT-CFM（并行生成无复读、靠 ODE 轨迹一步步拉向目标频谱）；下排为 MaskGCT 迭代掩码解蔽（粗语义与细声学两阶段并行填空，衔接第 15 章离散扩散）。

<a name="sec-6-1-5"></a>

### 6.1.5 失效边界

> **本节失效边界**：纯自回归与上下文续写 TTS 虽然零样本表现力最强、流式首包可压至 $100\sim 150\ \mathrm{ms}$，但只要未施加重复感知约束或后期奖励对齐，在绕口令、重复数字串与超长句上仍存在不可忽视的跳词与复读概率；同时，上下文声学续写会把参考音频里的背景底噪、混响与 ASR 转写错误一并复制进合成结果。

---

<a name="sec-6-2"></a>

## 6.2 非自回归流匹配与掩码生成 TTS：F5-TTS、Matcha-TTS、MaskGCT 与 Kokoro

自回归路线擅长灵活停顿与流式响应，却绕不开逐帧串行解码与暴露偏差。非自回归（NAR）路线反向发力：把整段目标梅尔谱或连续潜变量视为一张并行张量，通过常微分方程（ODE）数值积分或并行掩码填空一次性还原全部声学帧，天然杜绝无限复读，并在批量吞吐与确定性时长控制上占据优势。

<a name="sec-6-2-1"></a>

### 6.2.1 物理与信息论直觉：为何直线流场配“前密后疏”时间网格能大幅压缩推理步数？

把从随机高斯噪声生成清晰语音想象成把一团杂乱无章的雾气搬运成一座棱角分明的共振峰雕塑。传统扩散模型走的是弯弯曲曲的随机布朗路径，走大步就会偏离雕塑表面，因此需要几十甚至上百步微调；**最优传输条件流匹配（OT-CFM）**（Lipman 等，`arXiv:2210.02747`）在训练时强迫每对起点与终点沿匀速直线搬运，使得整体边缘速度场也大幅拉直。

> **前置微引桥（DiT 与并行掩码预测）**：下文高频出现两种主干机制，在此给出零前向依赖的最小直觉定义。**扩散 Transformer（DiT）**以标准双向 Transformer 替代传统卷积 U-Net 来预测连续速度场，并在每一层通过**自适应层归一化（AdaLN-Zero）**将流时间 $\tau$ 与文本/说话人条件映射为缩放、平移与残差门控向量（完整结构推导见[第 8 章 §8.1](08_music-sfx-av-generation.md#sec-8-1)）。**并行掩码 token 预测（Masked Token Prediction）**则放弃从左到右逐帧自回归，令双向 Transformer 在 $R$ 轮迭代中按余弦比例逐步解蔽最高置信度的离散语音 token（完整连续时间吸收态离散扩散理论见[第 15 章 §15.3](15_continuous-and-diffusion-audio-lm.md#sec-15-3)）。

不过，即使单样本条件路径笔直，把成千上万种不同元音、音高和说话人的直线叠加成**边缘速度场**后，交叉路口处仍然存在弯曲——而且弯曲最剧烈的“分叉选择期”恰恰发生在流时间 $\tau \approx 0$ 附近，此时噪声团刚要决定落入哪个音素与韵律骨架。一旦过了前半程、各分支各行其道，后半段轨迹几乎变回直线。因此把有限的 ODE 步数往 $\tau \approx 0$ 倾斜（即 F5-TTS 的 **Sway Sampling**），就能把宝贵的算力花在刀刃上。

<a name="sec-6-2-2"></a>

### 6.2.2 四类非自回归标杆架构谱系（Matcha-TTS、F5-TTS、MaskGCT、Kokoro-82M）

2023～2026 年非自回归 TTS 围绕“消除强制对齐”“拉直流轨迹并加速采样”与“极简边缘部署”三大工程目标，分化为对齐引导 OT-CFM、零对齐填充 DiT/Zipformer、全离散并行掩码生成以及无扩散轻量化四类路线。其中前两类依托连续速度场回归，第三类通过余弦掩码迭代衔接第 15 章离散扩散（连续无 Tokenizer **VibeVoice** / **VoxCPM2** 亦归口第 15 章），第四类则以纯前馈声码架构稳守纯 CPU 边缘场景。

| 范式分组 | 代表模型与出处 | 核心机制与架构亮点 | 对齐、步数与四层许可定位 |
|---|---|---|---|
| **潜扩散 / 风格扩散先驱** | **NaturalSpeech 2**（`2304.09116`）& **StyleTTS 2**（`2306.07691`） | 前者首将 RVQ 编解码与潜扩散结合实现零样本语音/歌声；后者以风格扩散 + WavLM 对抗判别器达人类级自然度 | **StyleTTS 2**（MIT）是 `Kokoro-82M` 的直接架构前身 |
| **对齐引导 OT-CFM** | **Voicebox**（`2306.15687`）& **Matcha-TTS**（`2309.03199`） | Voicebox 以二值掩码 $\mathbf{m}_{\mathrm{bin}}$ 统一填空与去噪；Matcha 以 RoPE + MAS + 1D U-Net 实现 $2\sim 10$ 步合成 | Matcha-TTS（MIT）为 CosyVoice CFM 蓝本 |
| **零对齐填充 OT-CFM** | **E2-TTS**（`2406.18009`）& **DiTTo-TTS**（`2406.11427`） | 取消 G2P 与显式时长对齐器，以 `<pad>` 填齐梅尔帧数或潜空间 DiT 隐式学习音素边界 | 奠定对齐自由 DiT-TTS 路线 |
| **零对齐填充 OT-CFM** | **F5-TTS**（`2410.06885`）& **MegaTTS 3**（`2502.18924`） | F5-TTS 用 ConvNeXt V2 + DiT + 零训练 **Sway Sampling**；MegaTTS 3 用 WaveVAE 潜 DiT + **多条件 CFG** | 注意 F5-TTS 权重继承 Emilia **CC-BY-NC-4.0**（`L05`） |
| **极速端侧流匹配** | **ZipVoice**（`2506.13053`）& **Supertonic-3**（`2503.23108`） | ZipVoice（123M Zipformer）提速 DiT $30\times$；Supertonic（44M～99M G2P-free 44.1 kHz ONNX）实现手机 CPU 实时合成 | ZipVoice 权重 `L05`；Supertonic 代码 MIT 而权重受 **BigScience Open RAIL-M** 约束（`L22`） |
| **离散掩码 / 块扩散** | **SoundStorm**（`2305.09636`）、**MaskGCT**（`2409.00750`）& **Chatterbox-Flash**（`2605.30748`） | SoundStorm 与 MaskGCT 以余弦比例并行解蔽离散 token；Chatterbox-Flash 在 0.5B MIT Chatterbox（已归档，内嵌 PerTh 水印）上提出**先验校准块扩散**实现流式零样本合成 | MaskGCT 免显式对齐；Chatterbox-Flash 8 步 EN WER `1.96%`（流式 `1.73%`） |
| **无扩散超轻量端侧** | **Kokoro-82M**（Apache-2.0，基于 `2306.07691` / `2203.02395`） | 82M 参数 StyleTTS 2 + ISTFTNet 声码器，无扩散/无多步 ODE | 纯 CPU 远快于实时，商用干净的边缘常青基线 |

<a name="sec-6-2-3"></a>

### 6.2.3 零跳步数学推导：掩码 OT-CFM、Euler vs. 中点法阶数、Sway Sampling 单调域与 CFG 过冲

本章严格遵循全书全局符号 `N2` 与 `N5`：连续流时间记为 $\tau \in [0, 1]$，引导强度记为 $w_{\mathrm{cfg}}$。其中 $w_{\mathrm{cfg}}=0$ 为纯无条件，$w_{\mathrm{cfg}}=1$ 为标准无引导条件，$w_{\mathrm{cfg}}>1$ 为外推强化。

#### 1. 掩码 OT-CFM 语音填空目标与梯度检验

给定高斯噪声起点 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与目标语音梅尔谱或潜变量 $\mathbf{x}_1 \in \mathbb{R}^{L \times D}$，最小噪声下界 $\sigma_{\min} \ll 1$（通常取 $10^{-4}$），OT 线性条件路径与常条件速度场为：

$$\psi_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \bigl(1 - (1 - \sigma_{\min})\tau\bigr)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \mathbf{u}_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \frac{\mathrm{d}\psi_\tau}{\mathrm{d}\tau} = \mathbf{x}_1 - (1 - \sigma_{\min})\mathbf{x}_0 \tag{6-9}$$

在零样本语音填空训练中，引入二值帧掩码 $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^{L}$（$m_\ell = 0$ 表示保留原样的参考音频提示帧，$m_\ell = 1$ 表示待合成的目标语音帧）。网络以带噪插值 $\psi_\tau$、流时间 $\tau$、文本/语义条件 $\mathbf{c}$ 以及未掩蔽参考提示 $(1 - \mathbf{m}_{\mathrm{bin}}) \odot \mathbf{x}_1$ 为输入，最小化**仅覆盖待生成区域的掩码均方误差**：

$$\mathcal{L}_{\mathrm{OT\text{-}CFM}}(\theta) = \mathbb{E}_{\tau \sim \mathcal{U}[0,1],\, \mathbf{x}_0,\, (\mathbf{x}_1, \mathbf{c})}\!\left[\frac{1}{\|\mathbf{m}_{\mathrm{bin}}\|_1 D} \Bigl\| \mathbf{m}_{\mathrm{bin}} \odot \Bigl(\mathbf{v}_\theta\bigl(\psi_\tau, \tau, \mathbf{c}, (1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1\bigr) - \mathbf{u}_\tau\Bigr) \Bigr\|_F^2 \right] \tag{6-10}$$

对预测速度 $\mathbf{v}_\theta$ 求偏导可知，凡 $m_\ell = 0$ 的参考提示帧梯度恒为零，模型不会在已知提示段上浪费容量。实验 `E06-05` 验证：任意剧烈扰动参考提示帧上的预测速度，掩码损失变化精确为 $0.0$，待生成帧解析梯度与有限差分误差仅 $3.24 \times 10^{-12}$。

#### 2. 多峰边缘流场的真实弯曲：Euler（一阶）vs. 显式中点法（二阶）

第 0 章在单点恒速路径上验证了 Euler 法一步精确，但真实语音对应多音素、多说话人的**多峰混合分布**。不妨构造可解析求值的二维共振峰混合分布 $p_1(\mathbf{x}_1) = \sum_{m=1}^{M} \pi_m \mathcal{N}(\boldsymbol{\mu}_m, \sigma_1^2 \mathbf{I})$，以四元音归一化 $(F_1, F_2)$ 为中心。

在 OT 线性插值 $\mathbf{X}_\tau = a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1$（$a_\tau = 1 - (1-\sigma_{\min})\tau$）下，边缘分布在各分量下仍为高斯分布 $\mathcal{N}(\tau \boldsymbol{\mu}_m,\, s_\tau^2 \mathbf{I})$，方差 $s_\tau^2 = a_\tau^2 + \tau^2 \sigma_1^2$。由贝叶斯公式与联合高斯条件期望，可推出严格闭式的边缘速度场：

$$\begin{aligned}
p(m \mid \mathbf{x}, \tau) &= \frac{\pi_m \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_m\|_2^2 / (2 s_\tau^2)\right)}{\sum_{j=1}^{M} \pi_j \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_j\|_2^2 / (2 s_\tau^2)\right)}, \\
\mathbf{v}_\tau(\mathbf{x}) &= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\,\mathbb{E}\!\left[\mathbf{X}_1 - (1-\sigma_{\min})\mathbf{X}_0 \;\middle|\; \mathbf{X}_\tau = \mathbf{x},\, m\right] \\
&= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\left[\boldsymbol{\mu}_m + \frac{\tau \sigma_1^2 - (1-\sigma_{\min}) a_\tau}{s_\tau^2}(\mathbf{x} - \tau \boldsymbol{\mu}_m)\right]
\end{aligned} \tag{6-11}$$

由于后验权重 $p(m \mid \mathbf{x}, \tau)$ 随 $(\mathbf{x}, \tau)$ 非线性切换，式 (6-11) 给出的真实边缘速度场必然弯曲。设离散网格 $0 = \tau_0 < \tau_1 < \dots < \tau_N = 1$、步长 $\Delta\tau_k = \tau_{k+1} - \tau_k$，对比一阶 Euler（每步 1 次评估）与二阶显式中点法 RK2（每步 2 次评估）：

$$\begin{aligned}
\mathrm{Euler:}\quad & \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
\mathrm{Midpoint:}\quad & \mathbf{x}_{k+1/2} = \mathbf{x}_k + \frac{\Delta\tau_k}{2}\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
& \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta\!\left(\mathbf{x}_{k+1/2},\, \tau_k + \frac{\Delta\tau_k}{2}\right)
\end{aligned} \tag{6-12}$$

当启用双前向 CFG 时，总函数评估次数（NFE）须再乘以 $2$：即 $N$ 步 Euler 消耗 $\mathrm{NFE} = 2N$，$N$ 步中点法消耗 $\mathrm{NFE} = 4N$。

在实验 `E06-06` 的四元音 2D 共振峰流场上，我们精确测得两种求解器的收敛曲线：

- **Euler 法**在 $N = 8, 16, 32$ 步的终点误差依次为 $0.135961 \to 0.070153 \to 0.035787$，实证收敛阶为 $\mathbf{0.971}$（贴合理论一阶 $\mathcal{O}(\Delta\tau)$）；
- **中点法**在 $N = 8, 16, 32$ 步的误差依次为 $\mathbf{0.005540} \to 0.001456 \to 0.000373$，实证收敛阶为 $\mathbf{1.965}$（贴合理论二阶 $\mathcal{O}(\Delta\tau^2)$）；
- **等算力对比**：$N=8$ 步中点法与 $N=16$ 步 Euler 均消耗 $\mathrm{NFE}=32$（含 CFG），但中点法误差小了 **$12.7\times$**（$0.005540$ vs. $0.070153$），解释了为何 F5-TTS 与 Matcha-TTS 偏爱中点法。

#### 3. F5-TTS Sway Sampling 时间弯曲函数与单调性边界推导

针对均匀网格在弯曲最剧烈的早期流时间 $\tau \approx 0$ 采样过疏的问题，F5-TTS（`arXiv:2410.06885`）把均匀参数 $u \in [0, 1]$ 映射为非均匀流时间网格：

$$f_{\mathrm{sway}}(u; s) = u + s\left(\cos\!\left(\frac{\pi}{2} u\right) - 1 + u\right), \qquad u \in [0, 1] \tag{6-13}$$

逐步检验端点与一阶导数单调性：

1. **端点守恒**：代入 $u = 0$ 得 $f_{\mathrm{sway}}(0; s) = 0$；代入 $u = 1$ 得 $f_{\mathrm{sway}}(1; s) = 1$，无论 $s$ 取何值都严格锁定起止边界。
2. **严格单调不减充要条件**：对 $u$ 求导得：

$$f'_{\mathrm{sway}}(u; s) = 1 + s\left(1 - \frac{\pi}{2}\sin\!\left(\frac{\pi}{2} u\right)\right) \tag{6-14}$$

由于 $u \in [0, 1]$ 时 $\sin(\frac{\pi}{2} u) \in [0, 1]$，括号内项 $g(u) = 1 - \frac{\pi}{2}\sin(\frac{\pi}{2}u)$ 严格单调递减，值域为 $[1 - \frac{\pi}{2},\, 1] \approx [-0.5708,\, 1]$。为保证全体 $u \in [0, 1]$ 均满足 $f'_{\mathrm{sway}}(u; s) \ge 0$，分正负号核查端点极值：

- 当 $s \le 0$ 时，导数最小值在 $u=0$ 处取得：$f'(0; s) = 1 + s \ge 0 \iff s \ge -1$；
- 当 $s > 0$ 时，导数最小值在 $u=1$ 处取得：$f'(1; s) = 1 + s(1 - \frac{\pi}{2}) > 0 \iff s < \frac{2}{\pi - 2} \approx 1.7519$。

因此时间网格不倒流的合法区间为 $s \in \bigl[-1,\, \frac{2}{\pi - 2}\bigr)$。取论文推荐值 $s = -1.0$ 时，式 (6-13) 化简为 $f_{\mathrm{sway}}(u; -1) = 1 - \cos(\frac{\pi}{2} u)$。

实验 `E06-07` 表明，在 $N=8$ 步下第一步流时间从均匀网格的 $0.125$ 加密至 $\mathbf{0.01921}$，落在早期区间 $\tau < 0.30$ 的节点比例从 $28.57\%$ 翻倍至 $\mathbf{57.14\%}$，在早分叉多模态流场上把 8 步 Euler 平均误差降低了 **$\mathbf{7.04\%}$**（$0.36503 \to 0.33934$）。

**退化极限自检**：当 $s = 0$ 时，$f_{\mathrm{sway}}(u; 0) \equiv u$ 退化为标准均匀网格；当 $s < -1$ 时，起点导数变负，流时间出现非法倒退。

#### 4. CFG 引导外推、多条件解耦与共振峰过冲失真

沿用全书 `N5` 记法，无分类器引导（Ho & Salimans，`arXiv:2207.12598`）在推理时把条件速度与无条件速度线性外推：

$$\tilde{\mathbf{v}}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = (1 - w_{\mathrm{cfg}})\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\bigl(\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)\bigr) \tag{6-15}$$

> **跨仓库超参换算提醒**：部分开源代码（如原始 F5-TTS 与 Matcha-TTS 命令行参数 `cfg_strength`）使用等价记法 $\tilde{\mathbf{v}}_\theta = \mathbf{v}_c + \alpha_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u)$，二者换算关系为 $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$。因此本书讨论的甜点区间 $w_{\mathrm{cfg}} \in [2.0, 3.0]$ 恰好对应开源脚本里的 `cfg_strength` $\in [1.0, 2.0]$，而极端的 $w_{\mathrm{cfg}} = 8.0$ 对应 `cfg_strength` $= 7.0$。

MegaTTS 3（`arXiv:2502.18924`）进一步把条件 $\mathbf{c}$ 拆解为文本 $\mathbf{c}_{\mathrm{txt}}$ 与说话人声学提示 $\mathbf{c}_{\mathrm{spk}}$，引入独立可控的**多条件 CFG**：

$$\tilde{\mathbf{v}}_\theta = \mathbf{v}_\theta(\varnothing, \varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}}) - \mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)\bigr) \tag{6-16}$$

当 $w_{\mathrm{txt}} = w_{\mathrm{spk}} = 1$ 时中间项两两抵消，严格退化为无引导联合条件速度 $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}})$。

为何语音合成既不能只用 $w_{\mathrm{cfg}}=1$，又不宜盲目拉大 $w_{\mathrm{cfg}}$？在真实训练数据中，条件分布 $p(\mathbf{x}_1 \mid \mathbf{c})$ 仍带有说话人状态与声学模糊度。实验 `E06-08` 在含 $40\%$ 条件模糊度的二维共振峰流场上扫描 $w_{\mathrm{cfg}} \in \{0, 1, 2, 3, 5, 8\}$，精确复现了 **U 形误差-过冲曲线**：

- **$w_{\mathrm{cfg}} = 0$（无条件）**：终点偏离目标元音达 $2.6406$，彻底丢失字词辨识度；
- **$w_{\mathrm{cfg}} = 1$（弱/无引导）**：受条件模糊拖累，终点滞留在目标内侧（距目标 $0.1933$），听感发闷；
- **$w_{\mathrm{cfg}} = 2 \sim 3$（平衡甜点）**：外推项恰好抵消条件模糊，$w_{\mathrm{cfg}}=2$ 距目标骤降至 $\mathbf{0.0179}$，$w_{\mathrm{cfg}}=3$ 轻度锐化（过冲 $0.1427$、零削波）；
- **$w_{\mathrm{cfg}} = 8$（严重过冲）**：轨迹冲破生理共振峰包络，误差反弹至 $0.4990$，径向过冲 $0.4980$，能量虚增 $+2.58\ \mathrm{dB}$，轨迹削波占比达 $\mathbf{47.06\%}$，呈现刺耳金属过饱和失真。

#### 5. 概念预览：MaskGCT 并行余弦解蔽（完整离散扩散见第 15 章）

对于长度为 $L$ 的离散 token 序列，MaskGCT 在 $R$ 轮迭代中遵循余弦掩码率 $\gamma(r/R) = \cos(\frac{\pi}{2}\frac{r}{R})$（$r=1,\dots,R$）。实验 `E06-09` 对 $L=100,\ R=8$ 计算可见：前两轮合计仅固化 $2 + 6 = \mathbf{8}$ 个最高置信度骨架 token，最后两轮则并行填完 $18 + 20 = \mathbf{38}$ 个声学细节 token——这种“先慢定全局韵律骨架、后快填局部细节”的非对称调度，避免早期低置信度误判在后续轮次中雪球式扩散。

<a name="sec-6-2-4"></a>

### 6.2.4 配套图示、CFG 统一增益试听与定量前沿榜单（Seed-TTS-Eval / EmergentTTS-Eval / TTSDS2）

阅读以下三张图与听觉对照表，将数值误差、听觉失真与真实模型榜单串联起来：

![图31 不同向量场与少步蒸馏的 ODE 步数–误差收敛曲线及去 CFG 蒸馏延迟压缩](../figures/fig31_ch06_otcfm_nfe_tradeoff.png)

![图32 CFG 引导强度从 1 到 8 的共振峰对数谱包络放大、高频纹波与失真–对齐权衡曲线](../figures/fig32_ch06_cfg_formant_overshoot.png)

![图33 Seed-TTS-Eval 零样本语音克隆可懂度与说话人相似度前沿帕累托图](../figures/fig33_ch06_seed_tts_frontier.png)

- 在**图 31** 中，左子图双对数坐标对比了弯曲扩散 Euler（斜率 $-1$）、Midpoint（斜率 $-2$）、OT-CFM 直线流与少步蒸馏的终点误差收敛规律；右子图则量化了去 CFG 蒸馏如何显著压缩单块声学解码延迟。
- 在**图 32** 中，左子图对比不同 $w_{\mathrm{cfg}}$ 下的引导后对数谱包络：$w_{\mathrm{cfg}}=1$ 共振峰偏平、$w_{\mathrm{cfg}}=2$ 落在实用甜点且保持在削波警戒线以内、$w_{\mathrm{cfg}}=5\sim 8$ 则将共振峰与高频纹波大幅推过饱和上限；右子图呈现频谱过冲 RMS 失真与文本对齐度随 $w_{\mathrm{cfg}}$ 变化的权衡曲线。

> **试听提示（Group B：CFG 过冲听觉对比，共享导出增益 `0.9565`）**：播放前请先调低设备音量。以下三段 $16\ \mathrm{kHz}$ 单声道 WAV 由 [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py) 直接调用 `cfg_overshoot_probe` 驱动四元音共振峰合成，**同组严格共用单一导出增益 `0.9565`（不做逐文件峰值归一化）**，以真实暴露 $w_{\mathrm{cfg}}=8$ 的能量抬升与削波失真：

| 试听文件（$16\ \mathrm{kHz},\ 2.40\ \mathrm{s}$） | $w_{\mathrm{cfg}}$ | 均方根响度（dBFS） | 峰值电平（dBFS） | 波形削波占比 | 高频能量占比（$\ge 2.4\ \mathrm{kHz}$） | 听觉辨识要点 |
|---|---|---|---|---|---|---|
| [ch06_cfg_w1_under.wav](../codes/chapters/ch06/audio/ch06_cfg_w1_under.wav) | $1.0$ | $-13.806$ | $-3.166$ | $0.00\%$ | $5.46\%$ | 引导偏弱：共振峰带宽发宽、元音边界柔和发闷 |
| [ch06_cfg_w3_balanced.wav](../codes/chapters/ch06/audio/ch06_cfg_w3_balanced.wav) | $3.0$ | $-13.107$ | $-2.523$ | $0.00\%$ | $10.13\%$ | 平衡甜点：四元音音色清晰自然、零削波失真 |
| [ch06_cfg_w8_overshoot.wav](../codes/chapters/ch06/audio/ch06_cfg_w8_overshoot.wav) | $8.0$ | $-5.838$ | $-1.110$ | **$14.36\%$** | **$28.85\%$** | 严重过冲：响度显著抬升、奇次谐波刺耳金属感明显 |

再看**图 33** 与下方遵循**八要素定量口径**整理的帕累托核心锚点。完整动态榜单（含 Fish Audio S2 多语表、Kyutai Pocket TTS 端侧表与全部开源许可细则）统一归口 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)、[手册 06 HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 及[第 13 章 §13.4](13_evaluation-benchmarks-selection.md#sec-13-4)：

#### 定量表 6A：Seed-TTS-Eval 零样本语音克隆帕累托锚点（2025–2026 一手出处）

- **数据集与划分**：`Seed-TTS-Eval`，含 Common Voice EN `test-en`、DiDiSpeech ZH `test-zh` 与中文难句 `test-hard`。洁净朗读集已逼近饱和（低于真实人声上限），2026 年评测须同步辅以 **CV3-Eval**（`2505.17589`，9+ 语种及方言野外克隆）与 **InstructTTSEval**（`arXiv:2506.16381`，6,000 条中英分层自然语言风格控制用例）。
- **声学与裁判口径**：零样本单句克隆；ASR 裁判为英文 `Whisper-large-v3`（WER %，$\downarrow$）与中文 `Paraformer-zh`（CER %，$\downarrow$）；`SIM-o` 为微调 `WavLM-large` 与**原始参考音频**的余弦相似度（$0\sim 1$，$\uparrow$）；未公开项标 `N/A`。

| 模型 | 开源 | 参数量 | 架构范式 | `test-en` WER $\downarrow$ | `test-en` SIM-o $\uparrow$ | `test-zh` CER $\downarrow$ | `test-zh` SIM-o $\uparrow$ | `test-hard` CER $\downarrow$ | 一手出处与许可要点 |
|---|---|---|---|---|---|---|---|---|---|
| **Human（真实人声）** | — | — | 真实录音 | $2.14\%$ | $0.734$ | $1.26\%$ | $0.755$ | `N/A` | Seed-TTS-Eval 官方基线 |
| **Seed-TTS**（基线） | 否 | 未公开 | AR + Diffusion | $2.25\%$ | **$0.762$** | $1.12\%$ | **$0.796$** | $7.59\%$ | `2406.02430` / `2601.15621` |
| **MiniMax-Speech** | 否 | 未公开 | 闭源 AR + Flow-VAE | $1.65\%$ | $0.692$ | $0.83\%$ | $0.783$ | `N/A` | `2505.07916` / `2601.15621` Tab. 5 |
| **Voxtral-4B-TTS** | 是 | $4.0\ \mathrm{B}$ | AR 语义 + 流匹配声学 | **$1.23\%$** | $0.628$ | `N/A` | `N/A` | `N/A` | `2603.25551` Tab. 4（**CC-BY-NC `L03`**） |
| **Qwen3-TTS-12Hz-1.7B** | 是 | $1.7\ \mathrm{B}$ | 双轨 12.5Hz 多码本 AR | $1.24\%$ | `N/A` | $0.77\%$ | `N/A` | `N/A` | `2601.15621` Tab. 5（**Apache-2.0**） |
| **CosyVoice 3**（RL 版） | 是 | $0.5\sim 1.5\ \mathrm{B}$ | AR LLM + 因果 CFM | $1.45\%$（Tab. 5）；$2.22\%$（1.5B） | $0.720$ | **$0.71\%$**（Tab. 5）；$1.12\%$（1.5B） | $0.781$ | **$5.83\%$** | `2505.17589` / `2601.15621`（**Apache-2.0**） |
| **IndexTTS 2** | 是 | $1.5\ \mathrm{B}$ | AR T2S + NAR S2M | $2.23\%$ | $0.706$ | $1.03\%$ | $0.765$ | $7.12\%$ | `2506.21619`（商业条款 `L10`） |
| **F5-TTS** | 是 | $0.3\ \mathrm{B}$ | NAR DiT + OT-CFM | $1.83\%$ | $0.647$ | $1.56\%$ | $0.741$ | $8.67\%$ | `2410.06885`（Emilia NC 权重 `L05`） |
| **Chatterbox-Flash** | 是 | $0.5\ \mathrm{B}$ | 先验校准块扩散（8 步） | $1.96\%$（流式 $1.73\%$） | $0.704$ | `N/A` | `N/A` | `N/A` | `2605.30748` Tab. 1–2（MIT 谱系） |
| **MaskGCT** | 是 | 约 $1.0\ \mathrm{B}$ | 两阶段掩码生成 | $2.62\%$ | $0.714$ | $2.27\%$ | $0.774$ | `N/A` | `2409.00750` / `2601.15621` |
| **VoxCPM2**（见第 15 章） | 是 | $2.0\ \mathrm{B}$ | 无 Tokenizer 48kHz DiT-AR | $1.84\%$ | $0.753$ | $0.97\%$ | $0.795$ | $8.13\%$ | `2606.06928`（**Apache-2.0**） |

#### 定量表 6B：复杂表现力（EmergentTTS-Eval）与分布保真（TTSDS2）补充锚点

仅看朗读式 `Seed-TTS-Eval` 会掩盖情感起伏、疑问句升调与副语言短板。以下两项互补评测分别检验高难表现力与跨域真人相关性：

1. **EmergentTTS-Eval**（`arXiv:2505.23009`）：以 LALM 为裁判，相对 `gpt-4o-mini-tts` 基线（Alloy $= 50.00\%$）计算胜率（$\uparrow$）：
   - **GPT-4o-audio-preview**（强提示 Ballad）：总胜率 **$65.17\%$**，情感 **$88.84\%$**，副语言 **$82.14\%$**，疑问句 $47.85\%$；
   - **Qwen2.5-Omni**（强提示 Chelsie）：情感 $41.60\%$，疑问句 **$51.78\%$**；
   - **MiniMax `speech-02-hd`**：情感 $40.86\%$，疑问句 $47.32\%$；
   - **ElevenLabs Multilingual v2**：总胜率 $35.53\%$，情感 $30.35\%$，副语言 $35.53\%$，复杂句法 $14.48\%$；
   - **Sesame CSM-1B**：情感 $15.96\%$，疑问句 $31.78\%$，说明缺显式强情感指令的会话小模型在极端情绪上仍弱于大型全模态模型。
2. **TTSDS2 跨听测分布评测**（`arXiv:2506.19441`）：汇集 200 名听众逾 $11{,}000$ 条评分，横跨洁净、噪声、野外与儿童四域。在 16 种客观指标中，仅 **TTSDS2** 在全部四域的 MOS、CMOS、SMOS 均达 Spearman $\rho > 0.50$（均值 $\rho = \mathbf{0.67}$）。同面板带 $95\%$ 置信区间的真人静态得分中：**F5-TTS** 为 $\mathrm{MOS} = 3.33 \pm 0.14$（$\mathrm{CMOS} = -0.34 \pm 0.18$），**MaskGCT** 为 $\mathrm{MOS} = 3.28 \pm 0.14$（$\mathrm{CMOS} = -0.17 \pm 0.17$），**Fish Speech** 为 $\mathrm{MOS} = 3.24 \pm 0.15$（$\mathrm{CMOS} = -0.43 \pm 0.21$）——三者置信区间高度重叠，印证跨面板直接比较绝对 MOS 毫无统计意义（音频评测红线 1）。

<a name="sec-6-2-5"></a>

### 6.2.5 失效边界

> **本节失效边界**：非自回归 OT-CFM 与 MaskGCT 虽然彻底消除自回归复读死循环，但必须预先估计整句总时长，一旦语速或总帧数预估偏差过大就会出现硬性抢读或拖腔；同时标准双前向 CFG 使推理算力翻倍，且当 $w_{\mathrm{cfg}} > 3.5$（或 Sway 系数在晚分叉流场上错误偏向负极端）时，会诱发明显的共振峰过冲与高频金属削波失真。

---

<a name="sec-6-3"></a>

## 6.3 前 TTS 文本卫生层：口语改写、多音字 G2P 与禁用 token 屏蔽

许多工程师花费数周把 TTS 声学模型的 `Seed-TTS-Eval` 字错率压到 $1\%$ 以下，一上线接入真实大语言模型却立刻口碑崩盘：模型把 `**重要提示**` 逐字念成“星号星号重要提示星号星号”，把 Markdown 表格竖线读成一串杂音，把 `https://example.com/docs/tts` 拼读半分钟，或者把“行业”念成“xíng yè”。**生产级语音系统一半以上的尴尬播报，根源不在声学解码器，而在 LLM 与 TTS 之间失守的文本卫生边界。**

<a name="sec-6-3-1"></a>

### 6.3.1 物理与信息论直觉：书面视觉排版符号与口语线性流的结构冲突

大语言模型在海量网页、代码与学术文档上预训练，天生偏好用**二维视觉语法**组织信息：标题 `#`、粗体 `**`、表格 `|`、代码块 `` ``` ``、LaTeX 公式与裸 URL 在屏幕上赏心悦目，却没有任何对应发声动作。语音则是一维不可回看的线性时间流。如果直接把书面 Markdown 送入流式 TTS，就像让广播员照着网页 HTML 源码一字不漏地朗读标签，既破坏听众工作记忆，又会触发声学模型从未见过的 token 分布，进而诱发第 6.1 节分析的熵峰跳词。

<a name="sec-6-3-2"></a>

### 6.3.2 三层防御体系：原生口语对齐、解码期 `forbidden_tokens` 屏蔽与两阶段文本规整

现代工业 Voice Agent 不再把文本清理寄托在脆弱的几行正则表达式上，而是自上游到下游构建三层纵深防御：

1. **上游原生口语对齐——`Ready to Speak`（Thonet et al., EMNLP 2026，`arXiv:2609.01246`）**：与其让 LLM 先写出满屏 Markdown 再由后处理硬砍（经常破坏语义连贯性），不如在对齐阶段直接教会 LLM 生成“天生适合朗读”的口语回答。NAVER LABS Europe 提出 **CORA**（点单）与 **Recipe**（菜谱）口语偏好数据集，并通过**特征感知采样与微调（FaST）**联合优化回答有用性与可解释口语特征（缩写密度、数字口语化、句式流畅度），从源头压低非口语文本比例。
2. **中游解码期硬门禁——`forbidden_tokens` Logits 屏蔽**：即使做了口语提示或微调，长尾采样下 LLM 仍可能偶发吐出 `*`、`#`、`` ` ``、`|`、`[`、`]` 等排版符号。在开源与自托管语音助手推理栈（如 **MiniCPM-o 4.5** `arXiv:2604.27393`、vLLM 与自定义 logits 处理器）中，工程标配是在每步 Softmax 之前维护一张禁用 token 表 $\mathcal{F}$，把全部不可发声排版 token 的 logits 强制置为 $-\infty$，在数学上实现**零泄漏硬保证**。
3. **下游非标准词规整（TN）与流式切句**：面对合法数字与实体——如日期 `2026-12-07`、货币 `$1,250.50` / `¥98.5`、百分比 `15.5%`、版本号 `v2.5` 与代码段——系统按延迟预算选择两条规整路线：
   - **确定性加权有限状态机（WFST）**：如开源 **WeTextProcessing**（基于 OpenFst/Pynini，基准评测见 `arXiv:2309.07413`），微秒级延迟、规则完全可审计，但跨语种与歧义缩写维护成本高；
   - **少样本神经/LLM 文本规整**：延续 NVIDIA GPT-TN（`arXiv:2309.13426`）思路，**`PolyNorm`**（EMNLP Industry 2025，`arXiv:2511.03080`）利用少样本 LLM 统一多语种非标准词口语展开，在复杂上下文歧义（如 `"1/2"` 读“二分之一”还是“一月二日”）上显著优于静态规则图。

<a name="sec-6-3-3"></a>

### 6.3.3 零跳步数学推导：`forbidden_tokens` 精确重归一化与 `g2pW` 候选掩码多音字消歧

#### 1. 解码期 `forbidden_tokens` 屏蔽的精确重归一化恒等式

设语言模型在当前步输出原始 logits 向量 $\mathbf{z} \in \mathbb{R}^{V}$，原始温度 Softmax 分布为 $P_{\mathrm{raw}}(k) = \exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}$，禁用 token 集合为 $\mathcal{F} \subsetneq \{1, \dots, V\}$，记禁用集合原本占据的总概率质量为 $P_{\mathcal{F}} = \sum_{j \in \mathcal{F}} P_{\mathrm{raw}}(j) < 1$。

施加硬屏蔽 $\tilde{z}_k = -\infty\ (\forall k \in \mathcal{F})$ 且 $\tilde{z}_k = z_k\ (\forall k \notin \mathcal{F})$ 后，对任意合法 token $k \notin \mathcal{F}$，新分布逐步推导如下：

$$\begin{aligned}
P_{\mathrm{masked}}(k)
&= \frac{\exp(\tilde{z}_k / T_{\mathrm{temp}})}{\sum_{j \notin \mathcal{F}} \exp(z_j / T_{\mathrm{temp}}) + \sum_{j \in \mathcal{F}} \exp(-\infty)} \\
&= \frac{\exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}}{\bigl(Z_{\mathrm{raw}} - \sum_{j \in \mathcal{F}} \exp(z_j / T_{\mathrm{temp}})\bigr) / Z_{\mathrm{raw}}} \\
&= \frac{P_{\mathrm{raw}}(k)}{1 - P_{\mathcal{F}}}, \qquad P_{\mathrm{masked}}(j) = 0 \quad (\forall j \in \mathcal{F})
\end{aligned} \tag{6-17}$$

式 (6-17) 揭示一条极佳的工程性质：**`forbidden_tokens` 屏蔽不仅保证禁用符号泄漏率严格为零，而且严格保持所有合法口语 token 之间的相对概率比值 $P_{\mathrm{masked}}(k_1)/P_{\mathrm{masked}}(k_2) = P_{\mathrm{raw}}(k_1)/P_{\mathrm{raw}}(k_2)$ 不变**，不会扭曲原本的语言语义排序。

**极小手算与实验核验（`E06-11`）**：设 6 词微型词表，其中口语 token 为 `你好`（$z=2.4$）与 `世界`（$z=1.8$），四个禁用 Markdown 符号为 `**`（$z=3.1$）、`#`（$z=1.5$）、```` ``` ````（$z=0.9$）与 `|`（$z=1.2$），温度 $T_{\mathrm{temp}}=1.0$。

未屏蔽时，粗体符 `**` 反而占据最高 logit，四个禁用符共夺去 $P_{\mathcal{F}} = \mathbf{65.532\%}$ 概率，`你好` 仅占 $22.255\%$。施加式 (6-17) 后，禁用集合概率精确归零，`你好` 概率精确抬升至 $0.22255 / (1 - 0.65532) = \mathbf{64.566\%}$，数值误差仅 $2.22 \times 10^{-16}$。

**退化极限自检**：当 $\mathcal{F} = \varnothing$ 时，$P_{\mathcal{F}}=0$，严格还原原始分布；当所有 token 被误加入 $\mathcal{F}$ 时分母为零，推理引擎必须抛出异常而非静默输出 `NaN`。

#### 2. 中文多音字消歧：`g2pW` 条件加权 Softmax 与内联拼音修补

中文语音合成的高频失效点在于多音字，例如“行”（*háng/xíng*）、“长”（*zhǎng/cháng*）、“重”（*zhòng/chóng*）与“乐”（*yuè/lè*），以及英文同形异音词（如 `read`、`lead`）。若在全量 1,300 余个汉语带调音节词表 $\mathcal{P}_{\mathrm{all}}$ 上做无约束 Softmax，模型在生僻语境下甚至会预测出该汉字根本不存在的非法读音。

**`g2pW`**（Chen et al., `arXiv:2203.10430`）在预训练 BERT 语境隐状态 $\mathbf{h}_i$ 之上引入字符专属**合法候选掩码** $\mathcal{C}(c_i) \subseteq \mathcal{P}_{\mathrm{all}}$ 与条件先验权重 $w_{c_i, p} \ge 0$，将多音字读音后验严格约束在合法候选集合内：

$$P_{\mathrm{g2pW}}\!\left(p \;\middle|\; \mathbf{h}_i, c_i\right) = \frac{\mathbb{I}[p \in \mathcal{C}(c_i)]\, w_{c_i, p}\exp\!\left(\mathbf{u}_p^\top \mathbf{h}_i\right)}{\sum_{q \in \mathcal{C}(c_i)} w_{c_i, q}\exp\!\left(\mathbf{u}_q^\top \mathbf{h}_i\right)} \tag{6-18}$$

实验 `E06-12` 在测试句“银行行业并行执行重要重建任务，校长在漫长音乐会上感到快乐”上，通过上下文规则准确标注全部 10 处多音字，正确区分“银行/行业”（*háng*）与“并行/执行”（*xíng*）以及“重要”（*zhòng*）与“重建”（*chóng*）。

在 6 音节微型分类头上对照可见：当无约束 Softmax 在非法音节 4 上飙出最高 logit（$3.6$）时，分配给非法读音的概率高达 **$74.85\%$** 且预测出错；施加式 (6-18) 的候选掩码后，非法读音概率严格归零，模型精准命中合法候选 `háng`（索引 2）。

然而，面对训练语料未曾收录的**新造品牌名、罕见姓氏或古诗词异读**（如“重轻科技”要求读作 *chóng*、“长林工作室”要求读作 *zhǎng*），任何统计或大模型 G2P 都可能失手。因此 CosyVoice 3 与 IndexTTS 等工业引擎普遍支持**混合字素 + 内联拼音/CMU 音素修补（Inline Phoneme Inpainting）**：允许业务方在文本中局部嵌入 `重[chóng]轻科技与长[zhǎng]林工作室`（实验 `E06-13`），前端解析器在保持展示文本无损的同时，将指定字位强制覆盖为精确音素，无需重新微调模型权重。

<a name="sec-6-3-4"></a>

### 6.3.4 配套图示导读与完整清洗验证

![图108 前 TTS 文本卫生四级管线：口语对齐、forbidden_tokens 屏蔽、NSW 规整与多音字修补](../figures/fig108_concept_pre_tts_text_hygiene.png)

观察**图 108** 中的端到端数据流：左侧 LLM 输出在进入分词与采样时先受 `forbidden_tokens` 闸门拦截，随后进入流式清洗与 NSW 口语展开，最后经 `g2pW` 与内联拼音覆盖交付给 TTS 声学引擎。实验 `E06-10` 针对一段混合标题、粗体、版本号 `v2.5`、百分比 `15.5%`、美元/人民币、Markdown 表格、裸 URL 与 Python 代码块的真实 LLM 回答执行完整清洗：原始文本含 **$23$ 个不可发声视觉符号**，经清洗后残留非口语符号严格降为 **$0$ 个**（削减率 $100\%$），日期 `2026-12-07` 与版本号 `v2.5` 均平滑转为“二零二六年十二月七日”“第二点五版”。

<a name="sec-6-3-5"></a>

### 6.3.5 失效边界

> **本节失效边界**：解码期 `forbidden_tokens` 硬屏蔽虽能彻底杜绝 Markdown 与表格符号泄漏，但若过度封禁数学算符或标点，会损害后端需要同步展示屏幕富文本或工具 JSON 参数的多用途对话界面（工程上应分离“展示文本流”与“播报口语流”）；而静态词典规则 G2P 在无词表覆盖的罕见人名、地名与方言专词上必然回退到默认先验读音，需配合上下文神经模型（`g2pW` / LLM）与内联音素修补机制联合防护。

---

<a name="sec-6-4"></a>

## 6.4 副语言情感控制、多人对话合成、声音编辑与发音评测（CAPT）

当系统已经能够“读准字、像本人、不念乱码”之后，区分“普通语音播报”与“真正有温度的人类沟通”的分水岭在于四项高阶能力：**解耦可控的情感副语言**、**有来有往的多人播客对话**、**无缝隙的局部语音编辑**，以及反向服务于教育与声乐评估的**发音与歌唱质量评测**。

<a name="sec-6-4-1"></a>

### 6.4.1 物理与信息论直觉：声学解耦如何让“谁在说”“说什么”“怎么说”互不串台？

普通零样本克隆把参考音频里的音色、语调、情绪和语速揉进同一段声学提示，往往牵一发而动全身：想让一位温和的客服音色用惊喜语气说话，却不小心把惊喜参考音频里的另一位陌生人嗓音也克隆了过来。**因子分解表征（Factorized Representation）**的核心直觉，是在潜空间里把语音拆进彼此正交的独立抽屉——**语言内容、韵律情感、说话人音色与细粒度声学细节**——使更改“情感抽屉”时，“音色抽屉”纹丝不动。

代表性的 **NaturalSpeech 3**（Microsoft，`arXiv:2403.03100`）提出 **FACodec**，通过音素、$f_0$/能量与说话人分类监督瓶颈叠加**梯度反转层（GRL）**抑制跨属性泄漏，再配合因子化扩散分别生成各子空间。

**Vevo**（Zhang 等，ICLR 2025，`arXiv:2502.07243`）与 **Vevo2**（`arXiv:2508.16332`）进一步借助自监督码本信息瓶颈解耦内容、风格与音色，无需强标注即可统一风格可控 TTS、声音转换与免乐谱歌声生成（权重继承 Emilia **CC-BY-NC-4.0**）。为定量检验解耦是否成功，我们对标准化后的内容矩阵 $\tilde{\mathbf{Z}}_c$、韵律矩阵 $\tilde{\mathbf{Z}}_p$ 与音色矩阵 $\tilde{\mathbf{Z}}_s$ 计算归一化互相关矩阵 Frobenius 范数与线性岭回归预测解释方差 $R^2$：

$$\|\mathbf{R}_{ab}\|_F^{\mathrm{norm}} = \frac{1}{\sqrt{d_a d_b}}\left\|\frac{1}{N}\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_b\right\|_F \in [0, 1], \qquad R^2(a \to b) = 1 - \frac{\|\tilde{\mathbf{Z}}_b - \tilde{\mathbf{Z}}_a \hat{\mathbf{W}}_{a\to b}\|_F^2}{\|\tilde{\mathbf{Z}}_b\|_F^2} \tag{6-19}$$

在实验 `E06-14` 中，未解耦的强耦合表征跨子空间平均互相关范数高达 $0.3741$，线性探针仅凭内容向量就能预测出 $R^2 = \mathbf{75.90\%}$ 的韵律/音色方差；而经正交因子分解后，跨子空间平均 $R^2$ 骤降至 $\mathbf{3.81\%}$（泄漏削减 **$94.98\%$**），从根源上支撑了 IndexTTS 2 式“跨参考音色-情感任意混搭”。

> **试听提示（Group A：副语言情感控制对比，共享导出增益 `0.8712`）**：播放前请先调低设备音量。以下三段 $16\ \mathrm{kHz}$ 单声道 WAV 由 [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py) 保持完全相同的四元音内容骨架，仅操纵基频 $f_0$ 轮廓、语速倍率、谐波滚降亮度与 $1{,}200\ \mathrm{Hz}$ 低通呼吸气声，且**严格共享单一导出增益 `0.8712`**，完整保留低唤醒悲伤语气的真实响度回落：

| 试听文件（$16\ \mathrm{kHz}$） | 时长 / 语速 | 基准基频 $f_0$ | 均方根响度（dBFS） | 峰值电平（dBFS） | 副语言听觉特征对照 |
|---|---|---|---|---|---|
| [ch06_prosody_neutral.wav](../codes/chapters/ch06/audio/ch06_prosody_neutral.wav) | $2.40\ \mathrm{s}$ / $1.00\times$ | $148\ \mathrm{Hz}$ | $-13.869$ | $-3.567$ | 中性基线：温和句末下倾、均衡共振峰亮度（频谱质心 $1{,}743.8\ \mathrm{Hz}$） |
| [ch06_prosody_happy_high_f0.wav](../codes/chapters/ch06/audio/ch06_prosody_happy_high_f0.wav) | $1.92\ \mathrm{s}$ / $1.25\times$ | $228\ \mathrm{Hz}$ | $-11.386$ | $-1.412$ | 高唤醒欣喜：基频显著抬高、语调起伏宽、音色明亮响亮（质心 $1{,}748.4\ \mathrm{Hz}$） |
| [ch06_prosody_sad_slow.wav](../codes/chapters/ch06/audio/ch06_prosody_sad_slow.wav) | $3.20\ \mathrm{s}$ / $0.75\times$ | $108\ \mathrm{Hz}$ | $-17.499$ | $-5.467$ | 低唤醒低落：基频下沉平缓、语速拖慢，1200 Hz 低通气声使频谱质心降至 $975.4\ \mathrm{Hz}$，高频暗淡轻柔 |

<a name="sec-6-4-2"></a>

### 6.4.2 多人对话与播客合成：轮次重叠、话轮转换偏移与跨轮基频协同

把单句 TTS 逐句生成后中间硬塞 $500\ \mathrm{ms}$ 静音拼成播客，听众三秒钟就能听出机械感。真实人类对话包含三大声学规律：**非对称话轮转换偏移（FTO）**（自然接话约 $150\sim 250\ \mathrm{ms}$，附和回馈与打断则呈**负 FTO 重叠**）、**内联非语言发声**（笑声、叹气、咳嗽）以及**跨轮韵律协同**——说话人 2 的语速与基频会向说话人 1 刚说完的话语产生适度靠近。

2025～2026 年的多人对话合成引擎直接把完整多轮脚本与历史音频放进统一序列建模：

- **Sesame CSM**（基于 Mimi 分离 RVQ 与双层 Llama AR）：将过去多轮的文本转写与历史音频 token 一并送入上下文，使当前回复的语气停顿自然承接前文对话氛围；
- **Dia / Dia2**（1.6B 离线 / 2B 流式 Mimi 解码器）：在单次生成序列内原生支持 `[S1]`、`[S2]` 角色切换与 `(laughs)`、`(sighs)` 等副语言标记；
- **FireRedTTS-2**（`arXiv:2509.02020`）：以 $12.5\ \mathrm{Hz}$ 文本-语音交错双 Transformer 统筹长时多说话人播客与低延迟对话机器人；超长 90 分钟 4 人连续播客与 48 kHz 无 Tokenizer 路线（**VibeVoice** `2508.19205` 与 **VoxCPM2** `2606.06928`）详见第 15 章。

在数学上，记第 $m$ 轮的计划时长为 $D_m = N_{\mathrm{words},m} / (R_0 \cdot \gamma_m)$，相对前一主话轮结束时刻 $t_{\mathrm{end}}^{\mathrm{prev}}$ 的话轮偏移为 $\mathrm{FTO}_m$，则第 $m$ 轮起止时刻与跨说话人基频协同模型可写为：

$$t_{\mathrm{start}}^{(m)} = \max\!\left(0,\; t_{\mathrm{end}}^{\mathrm{prev}} + \mathrm{FTO}_m\right), \qquad f_0^{(m),\mathrm{eff}} = (1 - \alpha_{\mathrm{ent}}) f_0^{(m),\mathrm{base}} + \alpha_{\mathrm{ent}} f_0^{(m-1),\mathrm{eff}} \quad (\mathrm{spk}_m \ne \mathrm{spk}_{m-1}) \tag{6-20}$$

其中 $\mathrm{FTO}_m > 0$ 代表自然停顿间隔，$\mathrm{FTO}_m < 0$ 代表附和回馈或打断重叠；协同系数 $\alpha_{\mathrm{ent}} \in [0, 0.35]$ 既能带来融洽的语调呼应，又避免双方基频趋同引发音色混淆。

实验 `E06-15` 设 S1 基准 $135\ \mathrm{Hz}$、S2 基准 $215\ \mathrm{Hz}$、$\alpha_{\mathrm{ent}} = 0.25$，调度含 $-700\ \mathrm{ms}$ 附和与 $-260\ \mathrm{ms}$ 打断的四轮播客。总长 $7{,}146.1\ \mathrm{ms}$ 中重叠占 $831.4\ \mathrm{ms}$（**$11.63\%$**），跨轮基频平滑移至 $195.0\ \mathrm{Hz}$ 与 $150.0\ \mathrm{Hz}$，保留 $45\ \mathrm{Hz}$ 音色区隔。

![图109 多人对话与播客合成的 FTO 正负重叠调度与跨轮基频协同示意](../figures/fig109_concept_podcast_dialogue_prosody.png)

读**图 109** 时，留意两条平行声轨上的阴影重叠带：单句拼接方案的阴影面积恒为零且每轮基频呈僵硬阶跃；统一对话模型则在附和与打断处自然形成负 FTO 交叠，并呈现出随互动起伏的平滑基频协同曲线。

<a name="sec-6-4-3"></a>

### 6.4.3 零样本声音转换与文本引导语音编辑（Vevo / Seed-VC / Step-Audio-EditX / VoiceCraft）

生产录音中经常出现“只改一句话里的两个词”“保留演员节奏但更换音色或情绪”的需求，演化出零样本声音转换（VC）与文本/指令语音编辑两条主线：

- **零样本声音转换（Voice Conversion, VC）**：保留源语音内容与韵律，仅置换说话人音色。**FreeVC**（`arXiv:2210.15418`）借 WavLM 信息瓶颈与频谱缩放增强剥离源说话人特征；**kNN-VC**（Baas 等，`arXiv:2305.18975`，MIT）给出极简免训练对照——直接把源语音 WavLM 第 6 层帧向量替换为目标说话人特征库中的 $k$ 近邻平均再送入 HiFi-GAN；**OpenVoice**（`arXiv:2312.01479`）以可逆流音色转换器实现瞬时跨语种换声；**Vevo / Vevo2**（`arXiv:2502.07243`、`arXiv:2508.16332`）以自监督码本信息瓶颈统一口音转换、情绪模仿与歌声换声。**Seed-VC**（Liu，`arXiv:2411.09943`）结合扩散 Transformer 与条件流匹配实现低延迟语音/歌声转换，但**商业合规硬预警（`L23`）**：`Plachtaa/seed-vc` 采用 **`GPL-3.0` 强传染 Copyleft 许可**，直接静态链接或打包进闭源商业产品将触发整包开源传染义务，须严格进程隔离或替换许可清晰底座。
- **文本引导与指令式语音编辑**：传统严格因果 AR 模型只能看到编辑区左侧历史，无法看见右侧延续波形，导致编辑区右边界出现突兀音高断层。**VoiceCraft**（Peng 等，`arXiv:2403.16973`；注意其预训练权重为 **CPML 非商用许可 `L24`**）提出巧妙的**token 重排（Token Rearrangement）**机制：把原声学网格 $\mathbf{C}_{0:T}$ 拆为左上下文 $\mathbf{L} = \mathbf{C}_{0:a}$、待改区间 $\mathbf{E} = \mathbf{C}_{a:b}$ 与右上下文 $\mathbf{R} = \mathbf{C}_{b:T}$，推理前将待改区间挪到序列最末尾：

$$\tilde{\mathbf{C}}_{\mathrm{VC}} = \bigl[\,\mathbf{L},\; \langle\mathrm{MASK}\rangle,\; \mathbf{R},\; \langle\mathrm{MASK}\rangle,\; \mathbf{E}_{\mathrm{new}},\; \langle\mathrm{END}\rangle\,\bigr] \tag{6-21}$$

这样，一个**纯因果自回归 Transformer**在末尾自回归生成 $\mathbf{E}_{\mathrm{new}}$（且长度可自由伸缩）时，左侧因果视野已同时装下完整的 $\mathbf{L}$ 与 $\mathbf{R}$。生成完毕再把 $\mathbf{E}_{\mathrm{new}}$ 嵌回 $[\mathbf{L},\, \mathbf{E}_{\mathrm{new}},\, \mathbf{R}]$，未编辑区间保持逐 token 无损（实验 `E06-16` 在 10 帧网格上验证双向视野与无损回环）。

后续生态从纯文本增删拓展至声学平滑与自然语言副语言编辑：**FluentEditor / FluentEditor2**（`arXiv:2309.11725`、`arXiv:2410.03719`）显式建模多尺度声学与全局韵律一致性以抹平编辑缝隙；**SSR-Speech**（`arXiv:2409.07556`）叠加推理期 CFG 与内嵌水印编解码器以支持防伪溯源（水印与局部伪造定位见第 16 章）。

面向高层表现力编辑，**Step-Audio-EditX**（Yan 等，`arXiv:2511.03601`，**Apache-2.0**）以 3B 音频大模型配合大间隔合成强化学习，无需外挂风格嵌入即可按自然语言指令迭代修改情绪、语速、笑声与副语言爆发。歌唱合成如 **DiffSinger**（`2105.02446`）与全曲模型 **YuE2**、**ACE-Step 1.5** 归口第 8 章。

<a name="sec-6-4-4"></a>

### 6.4.4 `[★★ 进阶选读]` 计算机辅助发音评测（CAPT）：无切分 CTC-GOP、诊断式 LLM 与歌唱质量评价

> **ASR↔TTS 闭环桥接与选读定位**：发音评测在算法底层属于**识别对齐诊断**，直接复用[第 5 章 §5.1–§5.2](05_asr-translation-speaker.md#sec-5-1) 的 CTC 前向–后向格点与强制对齐原理；将其安放在本章发声模块末尾，正是为了打通“人类学习者纠音”与“TTS 合成发音/多音字闭环质检”的同一把声学标尺。首遍学习通用 TTS 工程主线时可先跳过，直接进入 §6.5。

发声生成的镜像任务是**自动评价学习者发得准不准**。传统**发音优度（Goodness of Pronunciation, GOP）**依赖隐马尔可夫或强制对齐器先把学习者语音切分为每个音素的硬起止帧 $[t_1, t_2)$，再计算目标音素 $p$ 相对每帧最优竞争音素的平均对数后验差：

$$\mathrm{GOP}_{\mathrm{FA}}(p;\, t_1, t_2) = \frac{1}{t_2 - t_1}\sum_{t=t_1}^{t_2-1}\left(\ln P(p \mid \mathbf{x}_t) - \max_{q \in \mathcal{V}} \ln P(q \mid \mathbf{x}_t)\right) \le 0 \tag{6-22}$$

#### 1. 强制对齐陷阱与无切分 CTC-GOP（`GOP-SF`）零跳步推导

式 (6-22) 存在致命软肋：**学习者本身发音不准或语速变化时，强制对齐边界 $[t_1, t_2)$ 最容易发生偏移**。一旦偏移哪怕一两帧，真实正确发音的音素窗口就会混入相邻音素帧，导致 $\mathrm{GOP}_{\mathrm{FA}}$ 暴跌并错判为发音错误。此外，现代 CTC 声学编码器的后验呈极度尖峰状（大部分帧输出空白符 $\varnothing$），经典帧平均法在 CTC 上几乎失效。

Cao 等人（IEEE TASLP 2025，`arXiv:2507.16838`）提出**无切分 CTC 发音优度（Segmentation-Free GOP, `GOP-SF`）**，彻底摒弃硬帧切分。

回顾第 0 章的 CTC 扩展标签 $\mathbf{y}' = (\varnothing, y_0, \varnothing, \dots, y_{U-1}, \varnothing)$（长度 $S = 2U+1$），设帧级对数发射概率为 $\ell_{t, k} = \ln P(k \mid \mathbf{x}_t)$，定义对数空间前向变量 $\alpha_t(s)$ 与不含当前帧发射的后向变量 $\beta_t(s)$（越界状态取 $-\infty$，不写作对数空间的 $0=\ln 1$）：

$$\begin{aligned}
\alpha_t(s) &= \ell_{t, y'_s} + \mathrm{logsumexp}\!\Bigl(\alpha_{t-1}(s),\; \alpha_{t-1}(s-1),\; a_{t-1}^{\mathrm{skip}}(s)\Bigr), \\
\beta_t(s) &= \mathrm{logsumexp}\!\Bigl(\beta_{t+1}(s) + \ell_{t+1, y'_s},\; \beta_{t+1}(s+1) + \ell_{t+1, y'_{s+1}},\; b_{t+1}^{\mathrm{skip}}(s)\Bigr), \\
a_{t-1}^{\mathrm{skip}}(s) &= \begin{cases}
\alpha_{t-1}(s-2), & \text{if } s \ge 2 \wedge y'_s \ne \varnothing \wedge y'_s \ne y'_{s-2}, \\
-\infty, & \text{otherwise},
\end{cases} \\
b_{t+1}^{\mathrm{skip}}(s) &= \begin{cases}
\beta_{t+1}(s+2) + \ell_{t+1, y'_{s+2}}, & \text{if } s \le S-3 \wedge y'_{s+2} \ne \varnothing \wedge y'_{s+2} \ne y'_s, \\
-\infty, & \text{otherwise}.
\end{cases}
\end{aligned} \tag{6-23}$$

在任意时间帧 $t \in \{0, \dots, T-1\}$，全部状态占据概率满足严格归一化恒等式 $\sum_{s=0}^{S-1}\exp(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y}\mid \mathbf{X})) = 1$，其中 $\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) = \mathrm{logsumexp}(\alpha_{T-1}(S-1), \alpha_{T-1}(S-2))$ 对**所有合法对齐路径求和**，完全不锁定任何单一帧边界。

现在评估标准音素序列 $\mathbf{y} = (y_0, \dots, y_{U-1})$ 中第 $u$ 个槽位的发音质量：将槽位 $u$ 依次替换为非空白词表中的任意竞争音素 $q \in \mathcal{V}$，得到替换序列 $\mathbf{y}_{u \leftarrow q}$。分别用精确 CTC 前向动态规划算出边缘似然 $P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})$，定义**无切分对数后验比 `GOP-SF`**（以及最大竞争变体 `GOP-SF-max`）：

$$\begin{aligned}
&\mathrm{GOP}_{\mathrm{SF}}(u;\, \mathbf{y}, \mathbf{X}) = \ln \frac{P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})}{\sum_{q \in \mathcal{V}} P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})} \\
&\qquad = \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \mathrm{logsumexp}_{q \in \mathcal{V}}\!\left(\ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})\right) \le 0, \\
&\mathrm{GOP}_{\mathrm{SF\text{-}max}}(u;\, \mathbf{y}, \mathbf{X}) = \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \max_{q \in \mathcal{V}} \ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X}) \le 0
\end{aligned} \tag{6-24}$$

**退化极限与可证伪性质自检**：

1. **严格非正性**：因为 $\mathbf{y}$ 本身就是 $q = y_u$ 对应的求和项，故分母必不小于分子，$\mathrm{GOP}_{\mathrm{SF}} \le 0$ 恒成立，且越接近 $0$ 发音越标准；
2. **自然错音诊断**：使得 $P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})$ 最大的 $q^* = \arg\max_q \ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})$ 直接指明学习者把目标音素错发成了哪个音素；
3. **边界漂移免疫性**：无论音素 $y_u$ 在时间轴上提前、拖长还是后移，只要单调顺序仍在，CTC 路径求和都会自动覆盖其真实落点，彻底消除强制对齐错位导致的误杀。

**极小 6 帧算例与实验核验（`E06-17`）**：设词表含 4 个音素（1:`/k/`、2:`/ae/`、3:`/t/`、4:`/e/`）加空白符 0，标准词为 `/k/ /ae/ /t/`，共 $T=6$ 帧：

- **场景 A（标准对齐发音）**：前向-后向逐帧后验和误差为 $2.22 \times 10^{-16}$（机器精度）；元音 `/ae/` 的 $\mathrm{GOP}_{\mathrm{FA}} = 0.0$，$\mathrm{GOP}_{\mathrm{SF}} = \mathbf{-0.01029}$；
- **场景 B（元音替换错误，把 `/ae/` 发成 `/e/`）**：$\mathrm{GOP}_{\mathrm{SF}}$ 骤跌至 **$\mathbf{-4.7633}$**，并自动诊断出替代音素正是 4 号 `/e/`；
- **场景 C（音素发对，但 `/k/` 拖长 1 帧致 `/ae/` 右移至 `[3, 4]`）**：套用过期强制对齐窗口 `[2, 4)` 时，经典 $\mathrm{GOP}_{\mathrm{FA}}$ 从 $0.0$ 暴跌至 **$\mathbf{-1.5102}$** 触发误报；无切分 $\mathrm{GOP}_{\mathrm{SF}}$ 依然稳守 **$\mathbf{-0.00994}$**，与未偏移前几乎一致。

![图34 强制对齐 GOP 与无切分 CTC-GOP（GOP-SF）在正确、错音与边界偏移三种场景下的评分对照](../figures/fig34_ch06_capt_gop_scoring.png)

读**图 34** 时，左图呈现逐帧音素后验与错音落点，右图则对比逐音素 GOP 得分：当强制对齐窗口偏移 $+1$ 帧时，经典 $\mathrm{GOP}_{\mathrm{FA}}$ 在正确音素上跌入负区触发误报，而对全路径边缘化的 `GOP-SF` 紧贴零线保持稳健。

#### 2. 零样本诊断式语言模型（TextPA）与歌唱质量评估（VocalCritic / VocalVerse）

标量 GOP 分数只能告诉学生“这个音扣了分”，却解释不清“舌位偏高还是气息不足”。2025～2026 年 CAPT 与自动歌唱评价（SQA）迅速迈向**可解释多维诊断**：

- **零样本可解释发音诊断 `TextPA`**（Chen et al., `arXiv:2509.14187`）：将声学与音素统计特征转译为结构化文本描述送入大语言模型，在零微调下同步输出准确度/流利度评分与自然语言纠音建议。
- **多维歌唱评价框架**：30 年自动歌唱评估综述（`arXiv:2601.12153`）指出，歌唱评测须将歌词清晰度与音准、颤音、转音、呼吸控制解耦。**`VocalCritic`**（`arXiv:2512.02523`）微调音频语言模型输出旋律、乐句、歌词与音质多维点评；**`Sing-MD` 与 `VocalVerse`**（`arXiv:2512.06999`）实现无参考多维歌唱评估，并以人机分层感知排序缓解整曲长上下文显存压力。
- **感知鸿沟警示**：前沿多模态模型在符号化 MIDI/乐谱上表现接近满分，但直接听取原始歌声判断精细音程与声乐技巧时仍明显退化——教学评分产品中，多模态裁判须与专业 DSP 基频提取或 `GOP-SF` 声学证据耦合，不宜纯凭黑箱生成打分。

<a name="sec-6-4-5"></a>

### 6.4.5 失效边界

> **本节失效边界**：属性因子分解若缺少对抗或互信息惩罚，在跨性别、极端情绪迁移时仍会出现音色泄露；多人播客合成在超过 $10\sim 15$ 分钟的超长轮次后易发说话人角色漂移（需长上下文或持续状态锚定）；而无切分 `GOP-SF` 虽然彻底免疫帧边界偏移，但每次槽位替换需重跑一次 CTC 前向动态规划（复杂度与词表大小 $|\mathcal{V}|$ 线性成正比），在超长句子上需采用 Top-$K$ 竞争音素剪枝或对数格（lattice）复用以控制在线延迟。

---

<a name="sec-6-5"></a>

## 6.5 TTS 失效模式、奖励信号接口（零 RL 推导）与 18 道练习（E06-01 ～ E06-18）

<a name="sec-6-5-1"></a>

### 6.5.1 TTS 生产失效模式总览与奖励信号接口（零强化学习公式推导）

监督微调（最大似然下一 token 预测或流匹配均方误差）只能教会模型“模仿训练分布的局部平均”，却无法直接优化句级可懂度、长尾绕口令稳定与主观自然度。正因如此，CosyVoice 3（`2505.17589`）、IndexTTS 2.5（`2601.03888`）、Seed-TTS（`2406.02430`）与 OpenAudio S1 等现代旗舰均在预训练后接入了强化学习或可微奖励对齐（如 DiffRO `arXiv:2507.05911`、GRPO 与 GSPO）。

为保持各章内容分工清晰，本章**不做强化学习目标函数、策略梯度或可微松弛的数学推导**（全部算法推导与代码实现统一归口第 11 章 §11.4 与附录 C §21.1），这里仅明确界定 **TTS 任务端向上游对齐算法暴露的四维可验证奖励信号接口**，以及工程师必须警惕的**单指标 reward hacking**陷阱：

| TTS 典型失效模式 | 线上可听症状 | 暴露给第 11 章 RL 的标量信号接口 | 单指标过度优化引发的 reward hacking 反例 |
|---|---|---|---|
| **跳词 / 漏字 / 吞音** | 中间实词或数字消失 | 可懂度奖励 $r_{\mathrm{intel}} = \mathrm{clip}(1 - \mathrm{WER}, 0, 1)$ | 仅追极低 WER 会诱使模型放慢成播音腔机械拼读、丢失自然口语连读与情感 |
| **音色漂移 / 克隆失真** | 后半句嗓音变脸或串味 | 说话人相似度 $r_{\mathrm{sim}} = \mathrm{clip}(\mathrm{SIM\text{-}o}, 0, 1)$ | 仅追极高 `SIM-o` 会令模型死板复读参考音频底噪与固定语调，牺牲情绪表现力 |
| **时长失控 / 抢读拖腔** | 语速忽快忽慢、配音失步 | 时长贴合度 $r_{\mathrm{dur}} = \exp(-2\lvert\ln(D_{\mathrm{gen}}/D_{\mathrm{ref}})\rvert)$ | 机械锁死时长会迫使模型吞掉必要换气停顿，使复杂长句显得急促窒息 |
| **复读死循环 / 尾音嗡鸣** | 结巴卡带、句末无限拖音 | 稳定性奖励 $r_{\mathrm{stab}} = \exp(-0.75\, N_{\mathrm{loop}})$ | 过度惩罚重复会误伤真实叠词、绕口令与笑声（如“哈哈哈”“人人人”） |

将四维归一化信号通过凸组合权重 $\mathbf{w} = (w_1, w_2, w_3, w_4)$（$\sum w_j = 1$）聚合为标量接口 $R_{\mathrm{TTS}} = \sum_{j=1}^{4} w_j r_j$ 后，实验 `E06-18` 定量复现了一起典型的 reward hacking 事故：

- **均衡健康候选**（`WER=1.5%`、`SIM-o=0.78`、时长比 `1.03`、零循环）：在均衡权重 $(0.45, 0.30, 0.15, 0.10)$ 下得综合分 $\mathbf{0.9186}$；
- **机械拼读黑客候选**：为刷低 WER 强行把语速拉长 $1.65\times$、音色崩塌至 `SIM-o=0.35`，虽换得 `WER=0.5%`，但在均衡权重下仅得 $0.7078$；若改用重 WER 偏置权重 $(0.90, 0.04, 0.03, 0.03)$，该劣质语音竟拿到 **$\mathbf{0.9505}$** 的虚假高分，与最差短板（$0.35$）之间的**黑客裂口高达 $\mathbf{0.6005}$**。

因此，交付给第 11 章 §11.4 策略优化器的奖励接口必须同时上报**各分项最小值监控与反作弊护栏**，才能在压低 `test-hard` 难句错字率的同时保住真人质感。

<a name="sec-6-5-2"></a>

### 6.5.2 全章核心机制一句话可证伪失效边界总表

在运行 18 道零 GPU 练习前，先用一张速查表收束本章五组核心机制的适用前提、可证伪边界与工程补救方案：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代/补救手段 |
|---|---|---|---|
| **高帧率上下文续写 AR TTS** | 长句离线合成、参考音频洁净且配精确转写 | 当参考时长 $5\ \mathrm{s}$ 且帧率 $75\ \mathrm{Hz}$ 时提示占比超 $54\%$，且底噪与转写错字会直接复制到输出 | 降至 $12.5\ \mathrm{Hz}$ 编解码（Qwen3-TTS）或改用全局说话人前缀（Spark-TTS / MiniMax） |
| **OT-CFM + Sway Sampling** | 早期流时间 $\tau \approx 0$ 弯曲剧烈的并行梅尔/潜变量合成 | 当目标分布弯曲集中在末期 $\tau \to 1$ 或 $s < -1$ 时，负 Sway 系数会放大末步截断误差甚至引发时间倒流 | 使用二阶中点法 + 合法区间 $s \in [-1, 0]$，或采用少步流蒸馏（第 12 章） |
| **无分类器引导（CFG）** | 条件分布存在模糊度、算力允许双前向或已蒸馏 | 当 $w_{\mathrm{cfg}} > 3.5$（即 $\alpha_{\mathrm{cfg}} > 2.5$）时共振峰外推越界，波形削波与高频金属感急剧攀升 | 锁定 $w_{\mathrm{cfg}} \in [2.0, 3.0]$，改用多条件解耦 CFG（MegaTTS 3）或去 CFG 蒸馏 |
| **前 TTS 卫生层与 `g2pW`** | LLM 驱动的开放域实时语音播报 | 裸输出 Markdown 与 URL 会诱发逐字拼读与熵峰失稳；无候选掩码 G2P 会在生僻语境预测出该汉字不存在的非法音节 | 实施 `forbidden_tokens` 解码屏蔽 + NSW 规整 + 候选掩码 `g2pW` 与内联拼音修补 |
| **强制对齐 GOP vs. `GOP-SF`** | 发音评测与声乐诊断 | 仅 $1\sim 2$ 帧强制对齐边界偏移即可使经典 $\mathrm{GOP}_{\mathrm{FA}}$ 暴跌误杀正确发音；全词表无剪枝 `GOP-SF` 开销随 $\lvert\mathcal{V}\rvert$ 线性增长 | 采用无切分 `GOP-SF` 配 Top-$K$ 竞争音素剪枝，并辅以可解释诊断提示（`TextPA` / `VocalCritic`） |

<a name="sec-6-5-3"></a>

### 6.5.3 18 道零 GPU 练习（E06-01 ～ E06-18）

以下 18 道练习全部配有纯 NumPy 零 GPU 确定性实现，入口位于 [`chapter06_experiments.py`](../codes/chapters/ch06/chapter06_experiments.py)，底层算法核拆分为 [`tts_align_prosody.py`](../codes/chapters/ch06/core/tts_align_prosody.py) 与 [`tts_flow_g2p.py`](../codes/chapters/ch06/core/tts_flow_g2p.py)，音频生成与校验入口为 [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py)。在仓库根目录运行以下命令可在 $0.3\ \mathrm{s}$ 内一次性复现全部 18 组数值结果并校验 6 段试听 WAV：

```bash
.venv/bin/python -m codes.chapters.ch06.chapter06_experiments
.venv/bin/python -m codes.chapters.ch06.examples.generate_ch06_audio --check
```

下表按学习梯度将 $18$ 道练习划分为两个层级，便于结合正文按需选做：

| 练习层级 | 涵盖题号 | 核心训练主题 | 对应正文小节 |
|---|---|---|---|
| **基础与核心练习** | [E06-01](#e06-01)～[E06-13](#e06-13) | AR 熵与对齐探针、提示拼接与 TTFA、OT-CFM/Sway/CFG、MaskGCT 与前 TTS 文本卫生/G2P | §6.1～§6.3 |
| **★ 进阶与前沿延伸练习** | [E06-14](#e06-14)～[E06-18](#e06-18) | 属性正交解耦、多人播客基频协同、VoiceCraft 双向重排、无切分 `GOP-SF` 与多目标奖励接口 | §6.4～§6.5 |

<a id="e06-01"></a>

#### E06-01：自回归 TTS 步级熵峰、低熵复读循环与重复感知采样

**题目**：在词表 $V = 16$ 的 12 步自回归解码序列中，第 $0\text{–}3$ 步健康发声（最大概率 $0.72$），第 $4$ 步对齐松动（最大概率跌至 $0.14$），第 $5\text{–}11$ 步陷入二元环路 `(5, 6)`（最大概率 $0.96$）。按式 (6-4) 与 (6-6) 求：（1）最大熵 $\ln V$、三阶段代表步熵及告警步号；（2）对连续重复两次的 token `1` 施加重复感知硬屏蔽前后的概率变化。

**参考答案**：代入香农熵定义与式 (6-6) 重复惩罚规则核算：

- **三态熵指纹**：最大熵为 $\ln 16 = 2.7726\ \mathrm{nats}$。健康第 $0$ 步熵为 $1.3512\ \mathrm{nats}$；第 $4$ 步熵骤飙至 $2.7339\ \mathrm{nats}$（占比 $98.6\%$），精准触发熵峰告警 `[4]`；第 $8$ 步熵坍缩至 $0.2763\ \mathrm{nats}$ 且二元组复现，触发高置信度循环告警 `[8, 9, 10, 11]`。
- **重复感知硬截断**：对历史尾部 `[3, 1, 1]` 施加 $M_{\max} = 2$ 硬掩码与 $\lambda_{\mathrm{rep}} = 1.5$ 惩罚，将连续重复 token `1` 的概率由 $0.7305$ 精确压零至 $0.0$。

工程启示：步级熵同时捕获“高熵对齐走失”与“低熵复读死锁”两类截然相反的失稳，是自回归 TTS 在线早停与重采样的廉价仪表盘。

<a id="e06-02"></a>

#### E06-02：交叉注意力单调性、漏词跳跃与结巴停滞探针

**题目**：在 $T_a = 12$ 音频帧、$L_{\mathrm{txt}} = 6$ 文本 token 的对齐矩阵上，分别构造正常朗读、跳过 token `[2, 3]`（第 $5$ 步由 token $1$ 跳至 $4$）以及在 token $2$ 停滞 $6$ 帧三组对照。依据式 (6-5) 核算期望光标速度 $\Delta\mu_t$，提取对角聚焦度、漏词索引、跳跃步与停滞步。

**参考答案**：逐帧计算期望文本光标 $\mu_t$ 与列最大覆盖率：

- **正常朗读基准**：对角聚焦度高达 $0.9026$，漏词列表为空，光标沿主对角线平稳推进。
- **漏词跳跃故障**：列覆盖探针精准检出漏读 token `[2, 3]`，且光标速度在步 `[5]` 出现正向尖峰跳跃。
- **结巴停滞故障**：光标在 token $2$ 附近近零速滞留，检出停滞步 `[5, 6, 7, 8]`，对角聚焦度跌至 $0.7250$。

工程启示：用 $\Delta\mu_t$ 与列覆盖率构成的无参考对齐探针无需调用外部 ASR，即可在推理侧毫秒级筛查并重采样漏字或结巴样本。

<a id="e06-03"></a>

#### E06-03：零样本上下文续写对比全局说话人前缀的开销算术

**题目**：设提示文本 $15$ token、目标文本 $20$ token、提示音频 $5.0\ \mathrm{s}$、目标音频 $4.0\ \mathrm{s}$。依据式 (6-1)～(6-3)，分别核算 $75\ \mathrm{Hz}$、$25\ \mathrm{Hz}$ 与 $12.5\ \mathrm{Hz}$ 编解码器的上下文拼接总步数、$75\ \mathrm{Hz}$ 提示占比、$75\ \mathrm{Hz}$ 至 $12.5\ \mathrm{Hz}$ 缩减倍率，以及 $12.5\ \mathrm{Hz}$ 换用 $32$ token 全局说话人前缀后的步数与二次注意力节约率。

**参考答案**：先将时长换算为音频帧数再累加总序列步数：

- **降帧率压缩**：$75\ \mathrm{Hz}$ 下拼接总步数为 $15 + 20 + 375 + 300 = 710$ 步（提示占 $390/710 = 54.93\%$）；$25\ \mathrm{Hz}$ 降至 $260$ 步；$12.5\ \mathrm{Hz}$ 进一步降至 $15 + 20 + 62 + 50 = 147$ 步，较 $75\ \mathrm{Hz}$ 缩短 $4.83\times$。
- **全局前缀节约**：将参考声学提示替换为免转写的 $32$ token 全局音色前缀后，总步数由 $147$ 压至 $32 + 20 + 50 = 102$ 步，二次注意力开销节约 $1 - (102/147)^2 = 51.85\%$。

工程启示：降低声学帧率与定长全局音色前缀双向发力，将零样本语音克隆的 Prefill 冗余压缩逾半，显著提升短句并发吞吐。

<a id="e06-04"></a>

#### E06-04：流式 TTS 首包延迟（TTFA）瀑布对比

**题目**：依据式 (6-7) 的四段加法模型，核算并对比下列四类架构的端到端首包延迟（TTFA）及最快流式方案相对离线模型的倍率：

- **Qwen3-TTS-12Hz**：$1$ 词等待（$40\ \mathrm{tps}$）、$1$ 帧 $\times 48\ \mathrm{ms}$ LM、$24\ \mathrm{ms}$ 解码；
- **FireRedTTS-2**：$2$ 词等待、$2\times 30\ \mathrm{ms}$ LM、$22\ \mathrm{ms}$ 解码、$8\ \mathrm{ms}$ OLA；
- **CosyVoice 2/3**：$2$ 词等待、$(5+3)\times 7.5\ \mathrm{ms}$ LM、$30\ \mathrm{ms}$ 解码、$10\ \mathrm{ms}$ OLA；
- **离线 NAR**：等待全句 $24$ 词（$30\ \mathrm{tps}$）加 $260\ \mathrm{ms}$ 求解。

**参考答案**：逐项累加文本等待、语言模型生成、声学解码与交叉淡化四段耗时：

- **三款流式模型**：Qwen3-TTS-12Hz 为 $25 + 48 + 24 + 0 = 97.0\ \mathrm{ms}$；FireRedTTS-2 为 $50 + 60 + 22 + 8 = 140.0\ \mathrm{ms}$；CosyVoice 2/3 为 $50 + 60 + 30 + 10 = 150.0\ \mathrm{ms}$。
- **离线全句瓶颈**：离线 NAR 仅等上游 LLM 吐完全句便耗去 $800.0\ \mathrm{ms}$，叠加 $260.0\ \mathrm{ms}$ 求解达 $1{,}060.0\ \mathrm{ms}$，比 Qwen3-TTS-12Hz 慢 $10.93\times$。

工程启示：实测 TTFA 中最大的隐形杀手往往不是声码器算力，而是必须等齐整句文本或前瞻帧的算法缓冲墙。

<a id="e06-05"></a>

#### E06-05：掩码 OT-CFM 直线路径与语音填空梯度核验

**题目**：设 4 帧 2 维语音特征的掩码为 $[0, 0, 1, 1]$（前 2 帧为提示帧，后 2 帧待生成），$\sigma_{\min} = 10^{-4}$，第 2 帧噪声与目标为 $\mathbf{x}_0 = [0.2, -0.6]^\top$、$\mathbf{x}_1 = [1.4, 0.8]^\top$。按式 (6-9) 与 (6-10) 计算：（1）$\tau = 0.5$ 处的插值点 $\psi_{0.5}$ 与精确目标速度 $\mathbf{u}$；（2）掩码填空损失及剧烈扰动提示帧预测时的损失变化；（3）活跃元解析梯度与中心有限差分偏差。

**参考答案**：代入最优传输直线条件路径与掩码均方误差公式：

- **直线路径与速度**：在 $\tau = 0.5$ 时，$\psi_{0.5} = [0.80001, 0.09997]^\top$，恒定目标速度 $\mathbf{u} = \mathbf{x}_1 - (1 - 10^{-4})\mathbf{x}_0 = [1.20002, 1.39994]^\top$。
- **提示帧严格不变**：当前预测的掩码损失为 $0.024993$；将前两提示帧预测剧烈改为 $-100.0$ 后，因掩码权重为零，损失变化严格为 $0.0$。
- **梯度数值校验**：活跃位置 $(2, 0)$ 的解析梯度与 $\epsilon = 10^{-6}$ 中心有限差分偏差仅 $3.24 \times 10^{-12}$。

工程启示：OT-CFM 用恒定直线速度场取代弯曲扩散路径，而提示掩码使梯度完全聚焦于待填补语音区域，避免浪费容量拟合已知参考声学。

<a id="e06-06"></a>

#### E06-06：弯曲 2D 共振峰流场上 Euler 对比中点法收敛阶与等 NFE 审计

**题目**：在四元音高斯混合边缘 OT-CFM 速度场上（式 (6-11) 与 (6-12)），分别以 $N \in \{8, 16, 32\}$ 步运行 Euler 与 RK2 中点法并与 $1{,}024$ 步参考解对比。计算：（1）两类求解器在三组步数下的端点 RMSE 及由 $N=16 \to 32$ 估算的实证收敛阶；（2）在 2-pass CFG 等计算预算（$\mathrm{NFE} = 32$）下，$N = 8$ 中点法相对 $N = 16$ Euler 的精度优势。

**参考答案**：统计不同步长下的轨迹终点均方根误差：

- **Euler 一阶收敛**：$N = 8, 16, 32$ 的 RMSE 依次为 $0.135961$、$0.070153$、$0.035787$，步长减半误差近乎减半，实证收敛阶 $\log_2(0.070153/0.035787) = 0.971$。
- **中点法二阶收敛**：对应 RMSE 骤降至 $0.005540$、$0.001456$、$0.000373$，实证收敛阶 $1.965$。
- **等 NFE 对比**：开启双前向 CFG 时，$N = 8$ 中点法耗时 $8 \times 2 \times 2 = 32$ 次 NFE，与 $N = 16$ Euler 算力持平，但误差低达 $0.070153 / 0.005540 = 12.66\times$。

工程启示：真实多模态语音流场存在曲率而非理想直线，低步数在线合成应优先选用二阶中点求解器而非盲目堆叠一阶 Euler 步数。

<a id="e06-07"></a>

#### E06-07：F5-TTS Sway Sampling（$s = -1.0$）时间网格密度与低 NFE 收益

**题目**：对 $N = 8$ 步 ODE 积分对比均匀网格与式 (6-13) 的 Sway Sampling（$s = -1.0$）。计算：（1）首步流时间 $\tau_1$ 的压缩幅度；（2）落在早期粗结构分叉窗 $\tau \in (0, 0.30)$ 内的内部节点比例；（3）在四元音宽分离多模态流场上 $32$ 个样本的 8 步 Euler 平均终点误差及降幅。

**参考答案**：将 $s = -1.0$ 代入 $f_{\mathrm{sway}}(u; -1) = 1 - \cos(\pi u / 2)$ 核对节点分布：

- **早期加密效果**：首步流时间由均匀网格的 $0.125$ 压缩至 $1 - \cos(\pi/16) = 0.01921$；$7$ 个内部节点落入 $\tau < 0.30$ 的比例由 $2/7 = 28.57\%$ 翻倍至 $4/7 = 57.14\%$。
- **零成本精度增益**：在早分叉多模态流场上，8 步 Euler 平均终点误差由 $0.36503$ 降至 $0.33934$，不增加任何 NFE 即削减 $7.04\%$ 误差。

工程启示：语音的宏观音素归属与对齐在流时间初期便已完成分叉，Sway Sampling 将有限步数重分配到高曲率前期，零成本换取低 NFE 音质提升。

<a id="e06-08"></a>

#### E06-08：CFG 引导强度扫描与 MegaTTS 3 多条件解耦 CFG

**题目**：（1）在含条件模糊度的 2D 共振峰流场上按式 (6-15) 扫描 $w_{\mathrm{cfg}} \in \{0, 1, 2, 3, 5, 8\}$，记录目标距离、径向过冲、能量比与削波占比的 U 形变化；（2）设无条件速度 $[0.2, -0.1]^\top$、仅文本速度 $[1.0, -0.4]^\top$ 与文本+音色速度 $[1.3, -0.9]^\top$，取 $w_{\mathrm{txt}} = 2.0, w_{\mathrm{spk}} = 3.0$ 按式 (6-16) 手算多条件引导速度。

**参考答案**：量化单条件 CFG 甜点区与极端过冲，再核对多条件分解：

- **U 形误差与削波退化**：$w_{\mathrm{cfg}} = 0$ 脱离目标偏离 $2.6406$；$w_{\mathrm{cfg}} = 1$ 受模糊牵引留有 $0.1933$ 偏差；$w_{\mathrm{cfg}} = 2$ 抵达最佳甜点 $0.0179$；$w_{\mathrm{cfg}} = 3$ 起出现外推反弹（距离 $0.1434$、过冲 $0.1427$）；$w_{\mathrm{cfg}} = 8$ 剧烈过冲至距离 $0.4990$、过冲 $0.4980$、能量抬升 $+2.58\ \mathrm{dB}$ 且轨迹削波占比达 $47.06\%$。
- **多条件解耦速度**：$\tilde{\mathbf{v}} = [0.2,-0.1]^\top + 2.0[0.8,-0.3]^\top + 3.0[0.3,-0.5]^\top = [2.7, -2.2]^\top$。

工程启示：生产 CFG 应稳守 $w_{\mathrm{cfg}} \in [2.0, 3.0]$ 甜点区；若需独立调节发音清晰度与音色还原度，可切换至多条件解耦 CFG。

<a id="e06-09"></a>

#### E06-09：MaskGCT 余弦迭代解蔽调度对比线性调度

**题目**：对长度为 $L = 100$、迭代 $R = 8$ 轮的并行掩码语音生成模型（衔接第 15 章），分别写出余弦调度 $\gamma(r/R) = \cos(\pi r / 2R)$ 与线性调度每轮剩余掩码数及每轮解蔽 token 数，对比余弦调度前两轮与后两轮释放 token 的非对称比例。

**参考答案**：逐轮取整计算剩余掩码与增量解蔽序列：

- **余弦调度轨迹**：剩余掩码数为 `[100, 98, 92, 83, 71, 56, 38, 20, 0]`，每轮解蔽 token 依次为 `[2, 6, 9, 12, 15, 18, 18, 20]`。
- **线性对照与非对称性**：线性调度每轮匀速释放 `[12, 13, 13, 12, 12, 13, 13, 12]`；而余弦调度前两轮仅敲定 $2 + 6 = 8$ 个高置信度骨架 token，后两轮在全局语境锁定后并行填满 $18 + 20 = 38$ 个精细声学细节。

工程启示：并行掩码生成早期条件不确定性极高，余弦调度“先慢定骨架、后快填细节”的节奏可显著压低声学 token 冲突。

<a id="e06-10"></a>

#### E06-10：前 TTS 文本卫生清洗器实战审计

**题目**：将一段含二级标题、粗体、版本号 `v2.5`、日期 `2026-12-07`、双币种金额、百分比 `15.5%`、Markdown 表格、裸 URL 与 Python 代码块的真实 LLM 输出送入前 TTS 文本卫生清洗器，核算清洗前后的不可发声符号数量、消除率、各类模式命中计数及口语预览文本。

**参考答案**：依次剥离代码块、URL、表格边框与 Markdown 修饰符，并展开非标准词：

- **不可发声符号清零**：原始文本含 $23$ 个不可发声视觉符号，清洗后残留严格降至 $0$，消除率达 $100\%$（$1.0$）。
- **分类命中与展开**：准确拦截 $1$ 处代码块、$1$ 条 URL、$1$ 组日期、$2$ 处货币、$1$ 处百分比、$1$ 处版本号与 $3$ 行 Markdown 结构，口语前段规整为 `"报价汇总。截至 二零二六年十二月七日，Qwen3-TTS 第二点五版 降价 百分之十五点五，单价 一千二百五..."`。

工程启示：未经卫生层直接把 LLM 富文本送入声学模型，必然诱发逐字拼读符号、停顿错乱与高熵幻觉，文本卫生层是语音助手的必备闸门。

<a id="e06-11"></a>

#### E06-11：解码期 `forbidden_tokens` 屏蔽与精确重归一化恒等式

**题目**：设 LLM 词表含两个可发声词（`0:'你好'`、`1:'世界'`）与四个 Markdown 符号（`2:'**'`、`3:'#'`、`4:'```'`、`5:'|'`），原始 logits 为 $[2.4, 1.8, 3.1, 1.5, 0.9, 1.2]$（温度 $1.0$）。按式 (6-17) 将后四项置为 $-\infty$，计算屏蔽前后的禁用总概率、`'你好'` 的概率跃升及重归一化恒等误差。

**参考答案**：先算未屏蔽 Softmax，再按式 (6-17) 剔除禁用 token 并验证条件重归一化：

- **屏蔽前分布**：四个禁用视觉符号合力吸走 $65.532\%$（$0.65532$）概率质量，合法 token `'你好'` 概率仅 $22.255\%$（$0.22255$）。
- **屏蔽后重归一化**：禁用概率质量精确归零（$0.0$），`'你好'` 概率按 $0.22255 / (1 - 0.65532)$ 精确跃升至 $64.566\%$（$0.64566$），与解析恒等式偏差仅为 $2.22 \times 10^{-16}$。

工程启示：相较事后正则删除可能遗留语法残缺，在解码 logits 层直接硬屏蔽不可发声 token 能以严格条件分布引导 LLM 生成天然口语化句式。

<a id="e06-12"></a>

#### E06-12：中文多音字语境消歧与 `g2pW` 候选掩码加权 Softmax

**题目**：（1）对含 $10$ 处多音字的测试句 `"银行行业并行执行重要重建任务，校长在漫长音乐会上感到快乐。"`，写出全部 $10$ 组语境消歧拼音；（2）在 $6$ 类全局音素 logits $[-0.5, 1.4, 2.2, 0.3, 3.6, -1.0]$ 上，汉字 `'行'` 仅允许候选索引 `{1:'xíng', 2:'háng'}`。对比无约束 Softmax 与式 (6-18) 候选掩码 Softmax 的预测结果与非法音节概率质量。

**参考答案**：先验证上下文词典消歧，再核对候选掩码对非法读音的硬隔离：

- **10 处语境消歧**：依次精准定音为 `(行, háng)`、`(行, háng)`、`(行, xíng)`、`(行, xíng)`、`(重, zhòng)`、`(重, chóng)`、`(长, zhǎng)`、`(长, cháng)`、`(乐, yuè)`、`(乐, lè)`。
- **候选掩码截断**：无约束头被全局最大 logit $3.6$ 误导，将 $74.85\%$ 概率质量投给 `'行'` 不存在的非法读音并错判索引 `4`；式 (6-18) 掩码屏蔽非法类后，非法概率严格归零（$0.0$），精准命中索引 `2`（`háng`）。

工程启示：`g2pW` 候选掩码在概率空间筑起硬词典边界，彻底杜绝神经 G2P 在长尾语境下给汉字安上“字典里根本不存在”的荒谬读音。

<a id="e06-13"></a>

#### E06-13：混合内联拼音修补挽救未登录专有名词

**题目**：面对未登录品牌名 `"欢迎来到重轻科技与长林工作室。"`，默认多音字先验会误读为 `重(zhòng)` 与 `长(cháng)`。演示引入内联拼音覆写串 `"欢迎来到重[chóng]轻科技与长[zhǎng]林工作室。"` 后的解析结果，验证展示文本无损保留与覆写计数。

**参考答案**：解析器剥离方括号内的音素覆写标签并绑定到紧邻目标汉字：

- **默认误读 vs. 精准覆写**：原始串命中默认先验 `(重, zhòng)` 与 `(长, cháng)`；加入内联标记后精准触发 $2$ 处覆写，产出 `(重, chóng)` 与 `(长, zhǎng)`，彻底修复专名读音。
- **展示文本无损**：去除内联注音后还原出的纯文本与原始展示文本逐字完全一致，前端字幕与发音管线各司其职。

工程启示：再强的 G2P 模型也无法猜中未登录人名与新品牌名的约定读音，内联拼音修补为生产业务提供了零重训、秒级生效的精准纠错通道。

<a id="e06-14"></a>

#### E06-14：★ NaturalSpeech 3 属性因子分解正交性探针

**题目**：在 $N = 128$ 个样本的 $6$ 维内容、$4$ 维韵律与 $4$ 维音色表征上，对比两类系统：（1）完全独立的解耦正交表征；（2）韵律混入 $0.75$ 内容、音色混入 $0.80$ 内容的耦合基线。依据式 (6-19) 核算两者的平均归一化互相关 Frobenius 范数、线性岭回归探针 $R^2$ 及泄漏降幅。

**参考答案**：对三组属性两两标准化并运行式 (6-19) 线性探针：

- **耦合表征严重串扰**：平均互相关 Frobenius 范数为 $0.3741$，跨属性平均线性可预测度 $R^2$ 高达 $0.7590$，说明改换说话人参考极易连带污染语调或吐字。
- **解耦正交表征**：Frobenius 范数骤降至 $0.0827$，平均线性 $R^2$ 压低至 $0.0381$，跨属性线性泄漏削减 $94.98\%$。

工程启示：零样本语音编辑与跨说话人情绪迁移能否稳定，取决于声学编码器是否真正把内容、韵律与音色压入近似正交的子空间。

<a id="e06-15"></a>

#### E06-15：★ 多人播客话轮重叠与跨轮基频协同调度

**题目**：一段四轮双人播客对话中，说话人 S1 基础基频 $135.0\ \mathrm{Hz}$、S2 基础基频 $215.0\ \mathrm{Hz}$，基础语速 $2.8\ \mathrm{words/s}$，跨轮基频协同系数 $\alpha_{\mathrm{ent}} = 0.25$。其中第 1 轮为 S2 内嵌附和（$\mathrm{FTO} = -700\ \mathrm{ms}$），第 3 轮为 S1 抢话打断（$\mathrm{FTO} = -260\ \mathrm{ms}$）。按式 (6-20) 计算总时长、总重叠时长、重叠占比及第 2、3 轮的有效基频。

**参考答案**：按话轮起止时钟累加负 FTO 重叠并代入跨轮基频滑动平均：

- **时间轴与重叠**：全段总时长为 $7{,}146.1\ \mathrm{ms}$，包含 $2$ 处重叠区间（内嵌附和与抢话打断），累计重叠 $831.4\ \mathrm{ms}$，重叠占比为 $11.63\%$。
- **跨轮基频协同**：第 2 轮 S2 承接 S1 主话轮（$135.0\ \mathrm{Hz}$），有效基频自然下靠至 $0.75 \times 215.0 + 0.25 \times 135.0 = 195.0\ \mathrm{Hz}$；第 3 轮 S1 打断 S2 时有效基频相应抬升至 $0.75 \times 135.0 + 0.25 \times 195.0 = 150.0\ \mathrm{Hz}$。

工程启示：真实双人播客并非“一人说完静默等下一人”，负 FTO 重叠与适度跨轮基频趋同正是消除机械拼接感的核心韵律机制。

<a id="e06-16"></a>

#### E06-16：★ VoiceCraft 语音编辑双向 token 重排无损回环

**题目**：给定 $10$ 帧、$4$ 码本的离散语音网格，计划把原第 `[3:5)`（$2$ 帧）编辑段替换为新的 $3$ 帧语音段。依据式 (6-21) 写出 VoiceCraft 重排序列结构，核算重排后总长度、前缀长度与还原后总长度，并验证因果视野双向可达性与未编辑帧的无损还原。

**参考答案**：把待编辑区间移至序列末尾并插入起止哨兵 token：

- **序列维度核对**：原始网格长 $10$ 帧（左上下文 $3$ 帧、原编辑段 $2$ 帧、右上下文 $5$ 帧）。重排为 `[左(3), MASK(1), 右(5), MASK(1), 编辑段(2), END(1)]`，总长 $13$ 帧，其中未编辑双侧前缀长 $3 + 1 + 5 + 1 = 10$ 帧。
- **双向视野与无损还原**：新编辑段从索引 $10$ 起自回归生成，严格因果注意力天然覆盖全部左右上下文（双向可见为真）；将 $3$ 帧新段插回左右段之间，还原序列长 $3 + 3 + 5 = 11$ 帧，未编辑左右声学码元逐元素精确保持一致。

工程启示：token 重排技巧无需改动标准因果 Transformer 解码器架构，就能让纯自回归模型完成变长、双侧语境连贯的局部语音编辑。

<a id="e06-17"></a>

#### E06-17：★ `[★★ 进阶选读]` 无切分 `GOP-SF` 对比强制对齐 GOP 边界偏移鲁棒性

**题目**：在 $T = 6$ 帧的单词 `/k/ /ae/ /t/`（token `[1, 2, 3]`，干扰元音 `/e/` 为 `4`）上设计三组对照：干净对齐、元音错读为 `/e/`、以及正确发音但边界右移 1 帧（沿用过期强制对齐 `[0:2), [2:4), [4:6)`）。依据式 (6-22)～(6-24) 核算 CTC 前向–后向逐帧后验和误差，并对比 `GOP-SF` 与经典 $\mathrm{GOP}_{\mathrm{FA}}$ 在三组情形下的元音得分。

**参考答案**：分别计算全路径边缘概率比与硬切分帧均值对数似然比：

- **前向–后向守恒**：所有 $6$ 帧状态占有后验之和与 $1.0$ 的最大偏差仅为 $2.22 \times 10^{-16}$，确保动态规划数值精确。
- **干净与错音检测**：干净发音下 $\mathrm{GOP}_{\mathrm{FA}} = 0.0$、`GOP-SF` $= -0.01029$；当元音误读为 `/e/` 时，`GOP-SF` 骤降至 $-4.7633$ 并精准锁定替换音素 `4`（`/e/`）。
- **边界偏移鲁棒性**：正确发音仅因 `/k/` 拖长 1 帧侵入过期 `/ae/` 窗，经典 $\mathrm{GOP}_{\mathrm{FA}}$ 立刻误杀暴跌至 $-1.5102$；而对全对齐路径边缘化的 `GOP-SF` 稳守 $-0.00994$。

工程启示：传统强制对齐 GOP 对帧边界误差极度敏感；无切分 `GOP-SF` 通过 CTC 边缘积分把“读错音”与“拉长音”彻底解耦。

<a id="e06-18"></a>

#### E06-18：★ TTS 多目标奖励接口与单指标 reward hacking 反例（零 RL 推导）

**题目**：TTS 奖励接口将可懂度 $1 - \mathrm{WER}$、音色相似度 $\mathrm{SIM\text{-}o}$、时长惩罚与循环稳定度加权汇总。比较均衡权重 `(0.45, 0.30, 0.15, 0.10)` 与重 WER 权重 `(0.90, 0.04, 0.03, 0.03)` 下下列三类候选的得分反转：

- **均衡语音**：$\mathrm{WER} = 1.5\%$、$\mathrm{SIM\text{-}o} = 0.78$、时长比 $1.03$、$0$ 循环；
- **机械崩音黑客样本**：$\mathrm{WER} = 0.5\%$、$\mathrm{SIM\text{-}o} = 0.35$、拉长 $1.65\times$、$0$ 循环；
- **复读样本**：$\mathrm{WER} = 22\%$、$\mathrm{SIM\text{-}o} = 0.76$、时长比 $1.40$、$3$ 次循环。

**参考答案**：先将四项指标归一至 $[0, 1]$ 再按权重聚合（完整 RL 推导见第 11 章 §11.4）：

- **均衡权重正确排序**：优质均衡语音得分 $0.9186$，远高于机械崩音样本（$0.7078$）与复读循环样本（$0.6661$）。
- **单指标 reward hacking 反转**：切换至 $90\%$ 重 WER 权重后，机械崩音样本凭极低 WER 飙升至虚假高分 $0.9505$，反超优质样本，而其音色短板仅 $0.35$，暴露出高达 $0.9505 - 0.35 = 0.6005$ 的 reward hacking 裂口。

工程启示：后训练优化器会无情放大单一代理指标的漏洞；TTS 对齐必须坚持多目标均衡奖励并监控最弱分项下界，防止听感退化为清晰却失真的机械音。

---

## 延伸阅读与核心文献

1. Wang, C., Chen, S., Wu, Y., et al. (2023). *Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers* (VALL-E, `arXiv:2301.02111`); Zhang, Z., Zhou, L., Wang, C., et al. (2023). *Speak Foreign Languages with Your Own Voice: Cross-Lingual Neural Codec Language Modeling* (VALL-E X, `arXiv:2303.03926`); Chen, S., Liu, S., Zhou, L., et al. (2024). *VALL-E 2: Neural Codec Language Models are Human Parity Zero-Shot Text to Speech Synthesizers* (`arXiv:2406.05370`).
2. Anastassiou, P., Chen, J., Chen, J., et al. (ByteDance Seed) (2024). *Seed-TTS: A Family of High-Quality Versatile Speech Generation Models*. `arXiv:2406.02430`.
3. Du, Z., Chen, Q., Zhang, S., et al. (2024–2025). *CosyVoice* (`arXiv:2407.05407`), *CosyVoice 2* (`arXiv:2412.10117`), & *CosyVoice 3* (`arXiv:2505.17589`).
4. Hu, H., Zhu, X., He, T., et al. (Qwen Team) (2026). *Qwen3-TTS Technical Report* (`arXiv:2601.15621`); Lin, B., Zhao, B., Wang, B., et al. (2026). *StepAudio 3 Gen Technical Report* (`arXiv:2609.12945`).
5. Wang, X., Jiang, M., Ma, Z., et al. (SparkAudio) (2025). *Spark-TTS: An Efficient LLM-Based Text-to-Speech Model with Single-Stream Decoupled Speech Tokens* (`arXiv:2503.01710`); Casanova, E., Davis, K., Gölge, E., et al. (2024). *XTTS: a Massively Multilingual Zero-Shot Text-to-Speech Model* (`arXiv:2406.04904`).
6. Deng, W., Zhou, S., Shu, J., et al. (2025). *IndexTTS* (`arXiv:2502.05512`); Zhou, S., Zhou, Y., He, Y., et al. (2025). *IndexTTS2* (`arXiv:2506.21619`); Li, Y., Zhou, X., Wang, J., et al. (2026). *IndexTTS 2.5 Technical Report* (`arXiv:2601.03888`).
7. Xie, K., Shen, F., Li, J., et al. (FireRedTeam) (2025). *FireRedTTS-2: Towards Long Conversational Speech Generation for Podcast and Chatbot* (`arXiv:2509.02020`); Liao, S., Wang, Y., Li, T., et al. (2024). *Fish-Speech* (`arXiv:2411.01156`); Liao, S., Wang, Y., Liu, S., et al. (2026). *Fish Audio S2 Technical Report* (`arXiv:2603.08823`); Han, D., Li, S., Liao, S., et al. (2026). *Fish Audio Drama 3 Technical Report* (`arXiv:2610.18010`).
8. Zhang, B., Guo, C., Yang, G., et al. (2025). *MiniMax-Speech: Intrinsic Zero-Shot Text-to-Speech with a Learnable Speaker Encoder* (`arXiv:2505.07916`); Liu, A. H., et al. (Mistral AI) (2026). *Voxtral TTS* (`arXiv:2603.25551`).
9. Zeghidour, N., Kharitonov, E., Orsini, M., et al. (2025). *Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling* (Kyutai DSM-TTS, `arXiv:2509.08753`); Rouard, S., Orsini, M., & Roebel, A. (2025). *Continuous Audio Language Models* (Pocket TTS / CALM, `arXiv:2509.06926`).
10. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., et al. (2022). *Flow Matching for Generative Modeling* (`arXiv:2210.02747`); Ho, J., & Salimans, T. (2022). *Classifier-Free Diffusion Guidance* (`arXiv:2207.12598`).
11. Le, M., Vyas, A., Shi, B., et al. (2023). *Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale* (`arXiv:2306.15687`); Mehta, S., Tu, R., Beskow, J., et al. (2023). *Matcha-TTS: A fast TTS architecture with conditional flow matching* (`arXiv:2309.03199`); Kim, H., Yang, J., Yu, Y., et al. (2025). *SupertonicTTS* (`arXiv:2503.23108`).
12. Eskimez, S. E., Wang, X., Thakker, M., et al. (2024). *E2 TTS: Embarrassingly Easy Fully Non-Autoregressive Zero-Shot TTS* (`arXiv:2406.18009`); Lee, K., Kim, D. W., Kim, J., et al. (2024). *DiTTo-TTS* (`arXiv:2406.11427`); Chen, Y., Niu, Z., Ma, Z., et al. (2024). *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching* (`arXiv:2410.06885`).
13. Borsos, Z., Sharifi, M., Vincent, D., et al. (2023). *SoundStorm* (`arXiv:2305.09636`); Wang, Y., Zhan, H., Liu, L., et al. (2024). *MaskGCT: Zero-Shot Text-to-Speech with Masked Generative Codec Transformer* (`arXiv:2409.00750`); Seo, D., Park, G., Nam, K., et al. (2026). *Chatterbox-Flash: Prior-Calibrated Block Diffusion for Streaming Zero-Shot TTS* (`arXiv:2605.30748`); Zhu, H., Kang, W., Yao, Z., et al. (2025). *ZipVoice: Fast and High-Quality Zero-Shot Text-to-Speech with Flow Matching* (`arXiv:2506.13053`).
14. Jiang, Z., Ren, Y., Li, R., et al. (2025). *MegaTTS 3: Sparse Alignment Enhanced Latent Diffusion Transformer for Zero-Shot Speech Synthesis* (`arXiv:2502.18924`); Shen, K., Ju, Z., Tan, X., et al. (2023). *NaturalSpeech 2* (`arXiv:2304.09116`); Ju, Z., Wang, Y., Shen, K., et al. (2024). *NaturalSpeech 3: Zero-Shot Speech Synthesis with Factorized Codec and Diffusion Models* (FACodec, `arXiv:2403.03100`).
15. Li, Y. A., Han, C., Raghavan, V. S., et al. (2023). *StyleTTS 2* (`arXiv:2306.07691`) & Kaneko, T., et al. (2022). *iSTFTNet* (`arXiv:2203.02395`), Kokoro-82M 架构基础; Meng, L., et al. (2024). *MELLE* (`arXiv:2407.08551`); Wang, H., et al. (2025). *FELLE* (`arXiv:2502.11128`).
16. Manku, R. R., Tang, Y., Shi, X., Li, M., & Smola, A. (2025). *EmergentTTS-Eval* (`arXiv:2505.23009`); Minixhofer, C., Klejch, O., & Bell, P. (2025). *TTSDS2* (`arXiv:2506.19441`); Huang, K., Tu, Q., Fan, L., et al. (2025). *InstructTTSEval* (`arXiv:2506.16381`).
17. Thonet, T., Rozen, J., & Besacier, L. (EMNLP 2026). *Ready to Speak: Aligning LLMs for TTS-Friendly Text Generation*. `arXiv:2609.01246`.
18. Wong, M., Alshehri, A., Kao, S., & He, H. (EMNLP Industry 2025). *PolyNorm: Few-Shot LLM-Based Text Normalization for Text-to-Speech* (`arXiv:2511.03080`); Chen, Y.-C., Chang, Y.-C., Chang, Y.-C., & Yeh, Y.-R. (2022). *g2pW: A Conditional Weighted Softmax BERT for Polyphone Disambiguation in Mandarin* (`arXiv:2203.10430`).
19. Zhang, X., Zhang, X., Peng, K., et al. (2025). *Vevo: Controllable Zero-Shot Voice Imitation with Self-Supervised Disentanglement* (`arXiv:2502.07243`); Zhang, X., Zhang, J., Wang, Y., et al. (2025). *Vevo2* (`arXiv:2508.16332`); Liu, S. (2024). *Zero-shot Voice Conversion with Diffusion Transformers* (Seed-VC, `arXiv:2411.09943`).
20. Baas, M., van Niekerk, B., & Kamper, H. (2023). *Voice Conversion With Just Nearest Neighbors* (kNN-VC, `arXiv:2305.18975`); Peng, P., Huang, P.-Y., Li, S.-W., et al. (2024). *VoiceCraft* (`arXiv:2403.16973`); Wang, H., Yu, M., Hai, J., et al. (2024). *SSR-Speech* (`arXiv:2409.07556`); Liu, R., et al. (2023–2024). *FluentEditor* (`arXiv:2309.11725`) & *FluentEditor2* (`arXiv:2410.03719`); Yan, C., Wu, B., Yang, P., et al. (2025). *Step-Audio-EditX Technical Report* (`arXiv:2511.03601`).
21. Cao, X., Fan, Z., Svendsen, T., & Salvi, G. (IEEE TASLP 2025). *Segmentation-free Goodness of Pronunciation* (`arXiv:2507.16838`); Chen, Y.-W., Ma, M., & Hirschberg, J. (2025). *Read to Hear: A Zero-Shot Pronunciation Assessment Using Textual Descriptions and LLMs* (TextPA, `arXiv:2509.14187`).
22. Li, X., Wang, Y., Jiang, M., et al. (2025). *Generative Multi-modal Feedback for Singing Voice Synthesis Evaluation* (VocalCritic, `arXiv:2512.02523`); Wang, Z., Yuan, R., Geng, Z., et al. (2025). *Singing Timbre Popularity Assessment Based on Multimodal Large Foundation Model* (Sing-MD / VocalVerse, `arXiv:2512.06999`); Santos, A. N. dos, & Masiero, B. S. (2026). *A Survey on 30+ Years of Automatic Singing Assessment and Singing Information Processing* (`arXiv:2601.12153`); Gao, C., Du, Z., & Zhang, S. (2025). *DiffRO*（完整 RL 推导归口第 11 章 §11.4, `arXiv:2507.05911`）.
23. Ye, Z., Zhu, X., Chan, C.-M., et al. (2025). *Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis*. `arXiv:2502.04128`.
24. Peng, Z., Yu, J., Wang, W., et al. (2025). *VibeVoice Technical Report*. `arXiv:2508.19205`.
25. Zhou, Y., Zeng, G., Liu, X., et al. (2026). *VoxCPM2 Technical Report*. `arXiv:2606.06928`.
26. Cui, J., Xu, B., Wang, C., et al. (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
27. Zhang, L., Tian, Z., Chen, X., et al. (2023). *CPPF: A contextual and post-processing-free model for automatic speech recognition*. `arXiv:2309.07413`.
28. Zhang, Y., Bartley, T. M., Graterol-Fuenmayor, M., et al. (2023). *A Chat About Boring Problems: Studying GPT-based text normalization*. `arXiv:2309.13426`.
29. Li, J., Tu, W., & Xiao, L. (2022). *FreeVC: Towards High-Quality Text-Free One-Shot Voice Conversion*. `arXiv:2210.15418`.
30. Qin, Z., Zhao, W., Yu, X., & Sun, X. (2023). *OpenVoice: Versatile Instant Voice Cloning*. `arXiv:2312.01479`.
31. Liu, J., Li, C., Ren, Y., et al. (2021). *DiffSinger: Singing Voice Synthesis via Shallow Diffusion Mechanism*. `arXiv:2105.02446`.
