# 第 17 章 · 可插拔流式语音输出接口与神经音频编解码基础

🌐 **简体中文** ｜ [English](../chapters_en/17_pluggable-speech-output-codecs.md)

> **卷三入口定位与阅读导航**：本章开启《卷三 · 可插拔发声接口、全双工交互、语音智能体与流式服务》，确立全书“**Thinker-First（理解主干优先）**”的输出工程原则——把语音发声抽象为全模态理解主干下游的可插拔流式接口，聚焦发声解耦契约、离散量化与重建底理，而将高阶连续扩散与多说话人播客精修交由选修生成卷展开。全章依次打通 **Thinker→Talker 六类解耦接口协议与双流卫生隔离（§17.1）、MR-STFT 与 VQ-STE/EMA/RVQ/FSQ 核心算法（§17.2）、6.25 Hz 训练伪影纠偏与四代神经 Codec 演进（§17.3）、Griffin-Lim 相位重建与零咔哒声码器 TTFA 预算（§17.4）**。
>
> - **双人群分流（`Skip-to-Delta`）**：已熟悉 VQ-VAE、RVQ 与神经音频编解码器的语音算法工程师，可速览 `§17.2.2–§17.2.3`，重点精读 `§17.1` 六类接口与双流卫生公式、`§17.3.1` 的 `6.25 Hz` 悬崖根因以及 `§17.4.3` 的 TTFA 四段预算；纯文本大语言模型与后端系统工程师可直接按顺序精读 `§17.1`、`§17.3.2` 配置标本解剖与 `§17.4.2–§17.4.3`，`§17.2` 量化推导按需精算。
> - **前置自检（3 问）**：① 为何 `12.5 Hz` 与 `6.25 Hz` 是全模态音频进入 Thinker 主干的帧率甜点（[卷二第 12 章 §12.1](12_omni-backbone-tmrope-deltanet.md#sec-12-1)）？② STFT 幅度谱与相位谱各自的物理含义是什么（[卷一第 2 章](02_audio-io-physics-classical-features.md)）？③ 为什么单凭文字转写会丢失副语言与反讽线索（[卷二第 11 章](11_paralinguistics-emotion-asa.md)）？
> - **时间预算**：速览接口框架与四代演进 **25 分钟** ｜ 完整精读推导与手算 **60 分钟** ｜ 实跑 `G24` / `G25`、`toy02` / `toy03` 与 13 段真声盲听 **30 分钟**。
> - **跨章接力棒**：卷二已经把连续声学特征、长时记忆与可解释干预装进了 Thinker 大脑，解决了“听得清、想得深”；本章解决如何把大脑的决定以亚 `150 ms` 首音延迟、清晰且不牺牲文本智力地念出声；一旦单向播报跑顺，下一章（[第 18 章](18_full-duplex-16step-webrtc-svad.md)）将正面迎战双方同时开口时的外放回声自打断、弱网传输黑洞与毫秒级轮次仲裁。
> - **代码核与交互联动**：内置 2 套纯 NumPy 算法核——[`g24_vq_ste_ema_fsq.py`](../codes/kernels/g24_vq_ste_ema_fsq.py) 与 [`g25_griffin_lim_phase.py`](../codes/kernels/g25_griffin_lim_phase.py)，联动 [`toy02_rvq_metal.py`](../codes/toys/toy02_rvq_metal.py)、[`toy03_tonal_collapse.py`](../codes/toys/toy03_tonal_collapse.py)、[Lab 1 真实 RVQ/FSQ 量化与梅尔失真实验室](../assets/readme/lab/lab01_mel_rvq_codec.html) 及 13 段共享增益真声（`rb_m1_01..07` 与 `rb_m2_01..06`）。

在动手推导编解码数学之前，先用 30 秒把问题听进耳朵里。请先将耳机或扬声器音量调至舒适档位，依次点击下方 `rb_m2` 共享增益对照里的前四段真声（`rb_m2_01` 未量化真人普通话四声 → `rb_m2_02` 仅保留 1 层码本的 `Q=1` → `rb_m2_04` 4 层码本 `Q=4` → `rb_m2_06` 压平基频的四声坍缩探针），再对比 `rb_m1_07`（100% 精确幅度谱叠加随机相位）。你会立刻听见三种截然不同的失真：`Q=1` 让音色发闷并丢失擦音，`F0` 压平把普通话“妈麻马骂”拧成含糊的平调，而相位随机化即便幅度谱分毫不差也会炸出刺耳沙哑金属噪。

这三段听觉反差浓缩了语音输出工程的核心矛盾：下游发声模块既要把离散声学单元压得越短越省，力争在 `100～150 ms` 内开口，又不能把声学拟合梯度倒灌回 Thinker 主干毁掉推理智商；同时压缩过猛会引发码本坍塌、声调抹平与帧率涂抹，切块不慎则会在接缝处爆出周期咔哒声。本章把“从 Thinker 决策到连续声波出口”的接口契约与编解码底理一次讲透。

> **最小操作指标盒（完整协议与四条音频评测红线见卷五评测专章）**
>
> - **主观与代理音质边界**：跨独立听测面板的绝对 MOS 分不可直接相减，仅限同组盲听、CMOS 或 MUSHRA 对比；UTMOS、DNSMOS、FAD 与 ASR 词错率（dWER / WER）仅为工程代理指标，不等同于真人盲听。
> - **首音延迟与实时率口径**：**首音延迟（TTFA）**计为从首个可读文本或语义单元产生到声码器吐出首帧可播 PCM 的总耗时；实时率 `RTF` 须按**新增帧移时长**归一化，并同时标明因果/前瞻帧数、硬件 SKU 与并发路数 $C$。
> - **码率、显存与伪影探针**：编解码码率一律使用十进制 `bps / kbps`，模型显存使用二进制 `KiB / MiB / GiB`；任何低码率压缩与声码器加速都须同步核查汉语四声 $f_0$ 轮廓与 `4～8 kHz` 高频清擦音是否畸变。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $\mathcal{F},\ P_{\mathcal{F}},\ \mathcal{C}(c_i)$ | 禁用排版 Token 集合、禁用集原占总概率、汉字 $c_i$ 的合法读音候选集 | §17.1.3 |
| $\mathbf{S}_m,\ \hat{\mathbf{S}}_m,\ \mathcal{L}_{\mathrm{sc}}^{(m)},\ \mathcal{L}_{\mathrm{mag}}^{(m)}$ | 第 $m$ 尺度真/重建 STFT 幅度谱、线性谱收敛项与对数幅度 $L_1$ 项 | §17.2.1 |
| $\mathbf{z}_{e,t},\ \mathbf{e}_k,\ \mathbf{z}_{q,t},\ \beta_{\mathrm{cmt}}$ | 第 $t$ 帧编码器输出、第 $k$ 号码字、最近邻量化向量与承诺损失系数 | §17.2.2 |
| $\mathbf{r}_q,\ Q,\ V_q,\ R_{\mathrm{bps}}$ | 第 $q$ 级残差向量、RVQ 码本总层数、第 $q$ 层词表大小与总码率 | §17.2.3 |
| $L_j,\ h_j,\ d_j,\ q_j$ | FSQ 第 $j$ 维量化级数、半宽 $(L_j-1)/2$、非负整数格码与中心化格坐标 | §17.2.3 |
| $f_r,\ T_{\mathrm{frame}},\ \rho_{\mathrm{VFR}}$ | 离散声学帧率（`Hz`）、单帧物理攒帧下界（`ms`）与变帧率压缩比 | §17.3.1 |
| $P_{\mathcal{A}},\ P_{\mathcal{C}},\ \mathrm{SC}$ | Griffin-Lim 固定幅度投影、一致 STFT 子空间投影与谱收敛相对误差 | §17.4.1 |
| $K,\ S,\ C_l,\ \Omega(\rho),\ T_{\mathrm{TTFA}}$ | 卷积核宽、上采样步幅、因果环形缓存帧数、OLA 冗余算力比与首音延迟 | §17.4.2 |

---

<a name="sec-17-1"></a>

## 17.1 架构收敛共识与 Thinker→Talker 六类标准解耦接口协议

很多初学者第一次搭建全模态语音助手时，都会顺理成章地产生一个想法：“既然输入端用连续音频编码器直连大模型能听懂反讽和背景声，那输出端也把语音码本直接并进同一个大模型主干联合微调，岂不是最纯粹的端到端？”这个看似顺眼的对称直觉，在真实生产基准上却反复撞出严重的“智力塌方”。

<a name="sec-17-1-1"></a>

### 17.1.1 为什么“输入端到端”不等于“输出必须紧耦合”？

输入与输出在信息论上存在根本不对称。输入端面对的是“多对一压缩”：把每秒数万采样点的声波连同重音、叹息、环境事件浓缩进语义理解空间，一旦用纯文本 ASR 做硬截断，丢失的副语言信息下游再也补不回来。输出端面对的却是“一对多展开”：Thinker 已经想清楚要回答什么内容以及用什么语气回应，接下来的声学细节（共振峰过渡、气声微扰、声带周期相位）占据了 `90%` 以上的比特流，却几乎不承载逻辑推理信息。

如果强行让同一个语言模型主干既承担数学推理、工具调用和安全拒答，又直接拟合多码本高频声学帧，大量低语义、高局部相关的声学梯度会迅速冲刷主干权重。**`VoiceBench`**（`arXiv:2410.17196`）在同一 `LLaMA-3.1-8B` 底座上给出了极具警示意义的实证：相比 `Whisper-v3 + LLaMA-3.1-8B` 级联基线，强耦合语音微调后的 `LLaMA-Omni` 在指令遵循（IFEval）上从 `69.53` 跌至 **`14.87`**（骤降 **`54.66 pp`**），安全拒答（AdvBench）从 `98.08` 跌至 **`11.35`**（骤降 **`86.73 pp`**），复杂推理（BBH）从 `69.70` 跌至 **`49.20`**（下降 **`20.50 pp`**）。

原生强耦合双流代表 `Moshi`（`arXiv:2410.00037`）在同一基准上的 AlpacaEval 仅 `2.01`、SD-QA 仅 `15.64`。多跳推理基准 `VERA`（`arXiv:2509.26542`）与口语对话基准 `WavBench`（`arXiv:2602.12135`）以及 `SD-Eval`、`URO-Bench` 均从不同维度印证了这一“语音税”规律。

工业界由此迅速收敛到 **Thinker–Talker 解耦范式**。以 `Qwen2.5-Omni`（`arXiv:2503.20215`）演进至 `Qwen3-Omni`（`arXiv:2509.17765`）为例，工程团队主动削弱了 Talker 对 Thinker 顶层文本隐态的紧耦合反向牵连，改由 Thinker 专注输出离散文本与受控底层多模态特征旁路，而让独立轻量的 Talker 负责流式发声；在全双工侧，Kyutai 也在 `Unmute / DSM`（`arXiv:2509.08753`）中将强文本大模型与独立语音流式编解码接口解耦，保住了 RAG 检索、函数调用与内容安全审计能力零退化。下表清晰划定了 Thinker 主干与 Talker 紧耦合旁路各自的能力归属边界：

| 归属域 | 核心能力项 | 工程机制与设计结论 |
|---|---|---|
| **100% 归 Thinker** | 逻辑推理、工具调用、RAG 与安全合规 | 依赖纯文本与理解预训练规模及结构化生成护栏，声学梯度合训只带来负迁移 |
| **100% 归 Thinker** | 副语言反讽理解、背景声事件与长对话记忆 | 由输入侧连续音频编码器保真送入 Thinker 并驻留主干 KV，与输出是否共权无关 |
| **100% 归 Thinker** | 话术风格、情感指令与停顿意图下达 | 高层交互意图由 Thinker 决策，Talker 仅充当下游声学执行器 |
| **Talker 旁路边际收益** | 句中无缝拟声与跨语种同传原声韵律延续 | 轻笑、叹息与输入语速起伏经隐态旁路直传，减少显式标签生硬过渡 |
| **Talker 旁路边际收益** | 省去 `50～100 ms` 文本队列与极限双工同步 | 跳过独立 TTS 文本分句序列化，支撑 `160～200 ms` 微韵律对齐 |

<a name="sec-17-1-2"></a>

### 17.1.2 Thinker→Talker 六类标准解耦接口协议

看清“输出层应当可插拔”之后，架构师面临的第一个实操选择就是：**Thinker 与 Talker 之间究竟传什么信号？** 对照图 17-1 右侧（B 区）的六条通路，主流语音系统的跨脑通信协议收敛为 **6 类标准解耦接口**，沿着“纯文本 → 隐态旁路 → 离散语义与分层 RVQ → 连续潜向量与端到端声码”构成一条清晰的延迟与可控性光谱。

![图 17-1：神经音频量化演进、Thinker 到 Talker 六类流式接口与 6.25 Hz 帧率边界](../figures/svg/svg_v3_v3_01_codec_vq_fsq_6interfaces.svg)

*图 17-1 左侧（A 区）对照了 VQ-VAE（STE + EMA）、多层残差 RVQ 与无码本 FSQ 的离散化演进机理；右侧（B 区）并列拆解了 Thinker 到 Talker 的六类可插拔流式发声接口，并在底部标出 `6.25 Hz` 低帧率的物理攒帧底线与切片伪影警示。*

| 协议类型 | Thinker 传出契约 | 代表系统与拓扑 | 首音延迟潜力 | 文本智商保持与工程优缺点 |
|---|---|---|---|---|
| **协议 1 · 纯文本流式 TTS** | UTF-8 词流 + 显式情感/停顿控制标签 | `LiveKit / Pipecat` 级联、`CosyVoice 2/3`、`Kokoro` | `150～320 ms`（词级流式） | **零语音税**、任意换底座且支持 RAG/工具审计；无法句中无缝拟声，存在文本队列与多音字规整税 |
| **协议 2 · 文本 + 隐态条件** | 离散文本 Token + Thinker 指定层隐向量（经 `detach()` 截断） | `Qwen2.5/3-Omni` Thinker–Talker、`Freeze-Omni` | `100～240 ms` | 保留 Thinker 原生推理力，同时借隐态传递细微语气与副语言倾向；跨服务部署时需传高维浮点向量 |
| **协议 3 · 语义 Token 交错** | 单路文本与离散语义音频码按固定比例交错（如 `R:W`） | `GLM-4-Voice` (`13:26`)、`LLaMA-Omni 2` (`3:10`) | `150～580 ms` | 无需改写标准单流自回归主干即可边写字边出声；若主干全参合训易产生语音税，须配双脑隔离或文本回放 |
| **协议 4 · 分层 RVQ 双脑** | 时间主干吐第 1 语义码/独白，纵向子网同拍展开其余 $Q-1$ 声学码 | `Moshi / Mimi`、`Qwen3-TTS-12Hz`（28L 主干 + 5L MTP） | **`97～200 ms`** | 把多码本序列长度压缩 $Q$ 倍、避开 $Q^2$ 注意力爆炸；对首层语义与后续声学码的损失配比与帧错位极敏感 |
| **协议 5 · 连续潜向量扩散/流匹配** | 离散文本或语义前缀驱动分块因果 DiT / OT-CFM 预测连续梅尔或潜流 | `CosyVoice 2` 滑窗 CFM、`Qwen2.5-Omni` DiT、`VibeVoice` | `150～1,040 ms`（取决于块长与步数） | 避开离散量化金属感与码本坍塌，音色自然度高；多步 ODE 采样与块前瞻显著抬高计算与延迟 |
| **协议 6 · 端到端隐式声码直出** | 主干特征或 16 层紧凑码经单步因果解码器直出 `24 kHz` PCM | `Qwen3-TTS-12Hz Code2Wav`、因果 `HiFi-GAN / Vocos` | **`97～150 ms`** | 零前瞻帧、单步直出波形，省去独立多步扩散阶段；须由上游码本提前承载足量音色与精细谐波 |

在工程选型时，不需要把上述 6 类协议当成非此即彼的排他选项。实际上，现代旗舰系统常将它们两两组合：例如 `Qwen3-TTS-12Hz`（`arXiv:2601.15621`）在内部同时使用**协议 4**（28 层 Talker 预测首层语义码 + 5 层 Code Predictor 预测其余 15 层声学码）与**协议 6**（因果 `Code2Wav` 单步直出 `24 kHz` 波形），从而将流式首包压至 **`97 ms`**；而需要同时服务屏幕文字、函数调用与高质量播音的企业级 Voice Agent，则优先采用**协议 1** 或带 `detach()` 梯度截断门的**协议 2**，先锁死 Thinker 的零语音税底线，再按并发预算决定是否引入隐态旁路。

<a name="sec-17-1-3"></a>

### 17.1.3 双向流式起播、双流卫生隔离与背压回写契约

选定接口协议后，真正把生产系统拖入故障的往往不是声码器权重，而是跨脑衔接处的四项契约细节：**起播节奏、文本卫生、异步背压与截断回写**。

**第一项契约：告别“等整句标点”，改用双向流式读写交错起播**。传统级联 TTS 往往等 Thinker 吐出句号才开始合成，一句 25 字的回复光等句号就要多耗 `500～700 ms`。流式输出接口改为**词/Token 级读写交错**：例如 `CosyVoice 2`（`arXiv:2412.10117`）以“每读 `5` 个文本 Token 立即写 `15` 个语音 Token，文本未到时插入填充符”启动播音；**`LLaMA-Omni 2`**（`arXiv:2505.02625`，需准确归类为**半双工流式读写交错合成接口**而非原生全双工）采用 **`R:W = 3:10`** 交错协议，在实测中实现首包约 `582.91 ms`、转写 WER `3.26%`（优于离线完整生成的 `3.40%`）且 UTMOS 达 `4.19`；`Qwen3-TTS-12Hz` 进一步通过双轨掩码实现首词抵达即可起播。为保证稳态流播不断流（无欠载卡顿），读写交错必须满足一条简洁的吞吐不等式：

$$
r_{\mathrm{think}} \cdot \frac{W_{\mathrm{step}}}{R_{\mathrm{step}}} \ge f_r \quad \Longleftrightarrow \quad \frac{R_{\mathrm{step}}}{W_{\mathrm{step}}} \le \frac{r_{\mathrm{think}}}{f_r} \tag{17-1}
$$

式中 $r_{\mathrm{think}}$ 为 Thinker 稳态生成文本 Token 的速率（`tok/s`），$R_{\mathrm{step}}$ 与 $W_{\mathrm{step}}$ 分别为每轮交错读取的文本 Token 数与写出的声学 Token 数，$f_r$ 为下游声学帧率（`Hz`）。用一组口算验证直觉：设 $f_r = 25\ \mathrm{Hz}$、交错比 `R:W = 3:10`，则稳态不断流要求 Thinker 吐字速率至少达到 $25 \times (3/10) = \mathbf{7.5\ \mathrm{tok/s}}$；一旦后端排队把 $r_{\mathrm{think}}$ 压跌到 `5 tok/s`，即使首包很快，播报 2 秒后也会必然欠载卡壳。

**第二项契约：双流卫生隔离、`forbidden_tokens` 屏蔽与多音字 `g2pW` 掩码**。Thinker 面向现代前端既要输出 Markdown 标题、加粗星号 `**`、代码块反引号 `` ` ``、LaTeX 公式与 JSON 工具参数，又要让语音出口念出自然口语。如果把同一条文本流直接送给 Talker，用户耳朵里就会听见“星号星号第一点，反引号 python”的灾难事故。因此，工业接口必须执行**屏幕展示流（Display Stream）与语音播报流（Speech Stream）硬隔离**，并在语音播报流布设三层卫生防线：① 上游口语化微调（如 `Ready to Speak`，`arXiv:2609.01246`）；② 解码期 `forbidden_tokens` 硬屏蔽；③ 下游非标准词规整（NSW/WFST 与 `PolyNorm`，`arXiv:2511.03080`，与 ASR 后处理逆文本规整如 `CPPF` `arXiv:2309.07413` 严格互逆）叠加多音字消歧。

![图 17-2：前 TTS 文本卫生四级防线——口语对齐、forbidden_tokens 硬屏蔽、NSW 规整与中文多音字消歧](../figures/fig108_concept_pre_tts_text_hygiene.png)

*图 17-2 汇总了语音播报流进入声学合成前的四级文本卫生管线，并标明它与上游 ASR 后处理规整之间的互逆测试关系。*

解码期硬屏蔽并非简单地“把禁用符删掉不输出”，而是在 Softmax 归一化之前将禁用集合 $\mathcal{F}$ 对应的 logit 强制置为 $-\infty$。设未屏蔽前的原始单步概率分布为 $P_{\mathrm{raw}}(k) = \exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}$，禁用集所占总概率质量为 $P_{\mathcal{F}} = \sum_{j \in \mathcal{F}} P_{\mathrm{raw}}(j) < 1$，则屏蔽后剩余合法口语词的概率精确按统一缩放因子重归一化，合法词间的相对比值丝毫不变：

$$
P_{\mathrm{masked}}(k) = \frac{\exp(\tilde{z}_k / T_{\mathrm{temp}})}{\sum_{j \notin \mathcal{F}} \exp(z_j / T_{\mathrm{temp}}) + \sum_{j \in \mathcal{F}} \exp(-\infty)} = \frac{P_{\mathrm{raw}}(k)}{1 - P_{\mathcal{F}}}, \qquad P_{\mathrm{masked}}(j) = 0 \quad (\forall j \in \mathcal{F}) \tag{17-2}
$$

式中 $\tilde{z}_k$ 为施加 $-\infty$ 遮罩后的单步 logit，$T_{\mathrm{temp}}$ 为采样温度，$Z_{\mathrm{raw}}$ 为原始配分函数，$P_{\mathrm{masked}}(k)$ 为重归一化后的合法词概率。用 10 秒纯整数心算核对：假设原本 `**` 与 `#` 两个排版符一共抢走了 `60%` 概率，合法词“你好”占 `24%`、“世界”占 `16%`（相对比例 `3:2`）；将禁用符置 $-\infty$ 后，合法总概率池剩 `40%`，所有合法项同除以 `0.4`（即乘以 `2.5`），“你好”升至 **`60%`**、“世界”升至 **`40%`**，`3:2` 比例分毫不差。切记，若同一对话还需在界面渲染富文本或发起 JSON 工具调用，必须在独立分叉出的语音流上施加屏蔽，避免在全局主干流里封禁 `{}` 或 `*`。

到了中文字素转音素（G2P）环节，若在全部 1,300 余个带调音节表 $\mathcal{P}_{\mathrm{all}}$ 上做无约束 Softmax 分类，生僻上下文可能给某个汉字判出字典里根本不存在的读音。**`g2pW`**（`arXiv:2203.10430`）用词典合法候选集 $\mathcal{C}(c_i)$ 施加硬指示掩码，并融合上下文隐态 $\mathbf{h}_i$、音节原型 $\mathbf{u}_p$ 与词典先验权重 $w_{c_i,p} \ge 0$：

$$
P_{\mathrm{g2pW}}\!\left(p \mid \mathbf{h}_i, c_i\right) = \frac{\mathbb{I}[p \in \mathcal{C}(c_i)]\, w_{c_i, p}\exp\!\left(\mathbf{u}_p^\top \mathbf{h}_i\right)}{\sum_{q \in \mathcal{C}(c_i)} w_{c_i, q}\exp\!\left(\mathbf{u}_q^\top \mathbf{h}_i\right)} \tag{17-3}
$$

式中 $\mathbb{I}[\cdot]$ 为示性函数，$c_i$ 为第 $i$ 个输入汉字，$\mathcal{C}(c_i)$ 为该字在发音词典中的所有合法读音，$p, q$ 为带调音节编号。以“银行”中的“行”字为例，其合法集合锁定为 `{xíng, háng}`，任何外部高分音节都被示性函数直接清零，避免念出离谱错音；面对新品牌或罕见姓氏，工程引擎（如 `CosyVoice 3`，`arXiv:2505.17589`）再叠加内联拼音覆写作为免重训补充。

**第三与第四项契约：异步背压水位与 `played_ms` 截断回写**。现代 GPU 上的流式 Talker 合成速率通常比真人实时语速快 `4×～8×`（`RTF ≈ 0.12～0.25`）。如果不设流量控制，用户还在听第 1 秒时，后端已经把长达 15 秒的整段回答全部合成完毕；一旦用户在第 1.5 秒插话打断，后面 `13.5 s` 已经算完的声学 Token 与波形全数作废，造成逾 `200%` 的无效算力燃烧。工程上必须在 Talker 出口维护一个**高低水位背压缓冲**（典型高水位 `H_buf = 1.5～2.0 s` 暂停合成、低水位 `L_buf = 0.5 s` 恢复合成），将单次打断的算力浪费硬性封顶在 $H_{\mathrm{buf}}$ 以内；同时，Talker 接口必须随每块 PCM 同步输出词/字符级起止时间戳，供下游客户端上报真实已播时长 `played_ms`，从而在打断瞬间精准裁切 Thinker 对话历史（完整回滚协议归口第 21 章）。

接口契约已经把“Thinker 怎么把话递出去”划清了边界，但无论是协议 3、4 还是 6，只要涉及把连续声波压缩成离散声学单元再还原回来，就立刻撞上神经音频编解码器最核心的算法关口：时域均方误差失效怎么办？查码本不可微怎么办？码本越训越死又怎么救活？下面我们直接掀开引擎盖，用纯 NumPy 内核 `G24` 把这套底层算法逐行算透。

---

<a name="sec-17-2"></a>

## 17.2 神经编解码核心算法：重建损、VQ-STE、EMA、RVQ 与 FSQ（`G24`）

要把一段 `24 kHz` 连续波形压成每秒仅几十个整数、再几乎无损地还原回人耳听不出破绽的波形，编解码器训练必须连续闯过三道数学关：**频域听感重建关（MR-STFT + 判别器）、不可微查表反传关（VQ-STE + 承诺损失 + EMA 死码复活）以及码率-复杂度缩放关（RVQ 与无码本 FSQ）**。

<a name="sec-17-2-1"></a>

### 17.2.1 多分辨率 STFT 损失（MR-STFT）与对抗判别器梯度平衡

新手写音频自编码器时，最自然的第一个尝试是用时域均方误差 $\frac{1}{N}\sum_n (x[n] - \hat{x}[n])^2$ 直接监督重建波形。这个做法很快就会碰壁：把一段纯正弦波平移半个周期变成反相波形 $\hat{x}[n] = -x[n]$，人耳听感几乎完全相同，时域均方误差却暴涨为原信号能量的 `4` 倍；反过来，若高频擦音（能量仅占全频段的 `1%～2%`）被全部抹平，时域 MSE 几乎毫无察觉，听起来却像蒙着厚棉被说话。

工业神经编解码器（`SoundStream` `arXiv:2107.03312`、`EnCodec` `arXiv:2210.13438`、`DAC` `arXiv:2306.06546`）统一在 $M$ 组兼顾短窗（锁瞬态爆破）与长窗（锁窄带谐波）的 STFT 幅度谱上构建**多分辨率 STFT 损失（MR-STFT）**，把**线性谱收敛项**与**对数幅度 $L_1$ 项**配对捆绑：大能量基音与第一共振峰由线性项压稳，微弱高频擦音则靠对数项按相对比值放大惩罚：

$$
\mathcal{L}_{\mathrm{sc}}^{(m)} = \frac{\|\mathbf{S}_m - \hat{\mathbf{S}}_m\|_{F}}{\|\mathbf{S}_m\|_{F} + \varepsilon}, \qquad
\mathcal{L}_{\mathrm{mag}}^{(m)} = \frac{1}{N_m}\left\|\ln(\mathbf{S}_m + \varepsilon) - \ln(\hat{\mathbf{S}}_m + \varepsilon)\right\|_{1} \tag{17-4}
$$

式中 $\mathbf{S}_m, \hat{\mathbf{S}}_m$ 分别为第 $m$ 组 FFT 窗长下的真实与重建 STFT 幅度谱，$\|\cdot\|_F$ 为 Frobenius 范数（所有时频网格差值平方求和再开方），$N_m$ 为该尺度的时频单元总数，$\varepsilon = 10^{-7}$ 用于防除零与对数发散。跨全部 $M$ 组窗长取均值即可得到总 MR-STFT 损失。

**15 秒纯整数心算**：设真实音频在某帧只有两个频点，幅度谱为 **`[10, 2]`**（`10` 代表响亮基音，`2` 代表微弱高频擦音）；重建谱保住了基音，却把擦音漏掉一半变成 **`[10, 1]`**。先算线性谱收敛项：分子仅差 `1`，分母为 $\sqrt{10^2 + 2^2} = \sqrt{104} \approx 10.2$，相对误差只有 **`0.098`**（不到 10%），线性项几乎“视而不见”；换看对数幅度 $L_1$ 项：基音差 `0`，擦音差 $|\ln 2 - \ln 1| = \ln 2 \approx \mathbf{0.693}$，两点均值高达 **`0.347`**，把高频擦音的相对失真放大了 `3.5×` 以上。

不过，单靠幅度谱仍有一处盲区：它不约束相邻频点与相邻帧之间的相位耦合。当码率压到 `1～3 kbps` 时，仅用 MR-STFT 训练的解码器常带有一层挥之不去的金属嗡鸣。为此，现代编解码器都会叠加三类互补对抗判别器联手把关：**多周期判别器（MPD）**按质数周期 $p \in \{2, 3, 5, 7, 11\}$ 把一维波形折成二维矩阵抓周期谐波毛刺；**多尺度判别器（MSD）**在降采样波形上查宏观能量包络；**多尺度复谱判别器（MS-STFTD）**直接在复数 STFT 实虚部上检查相位连续性。多路损失联合反向传播时，如果某个判别器梯度量级瞬间压过重建损失，训练就会发散；`EnCodec` 引入梯度范数平衡器按目标权重重标各支路回传梯度，而 `Mimi` 在 `1.1 kbps` 极低码率下甚至撤掉逐点幅度重建项，仅凭对抗 Hinge 损失、归一化特征匹配与语义蒸馏换取更清脆的人声质感。

<details><summary>[数学深潜] MR-STFT 多尺度聚合、GAN Hinge 截断损失与归一化特征匹配</summary>

$$
\mathcal{L}_{\mathrm{MR\text{-}STFT}}(x, \hat{x}) = \frac{1}{M}\sum_{m=1}^{M}\left(\mathcal{L}_{\mathrm{sc}}^{(m)} + \mathcal{L}_{\mathrm{mag}}^{(m)}\right)
$$

记 $K_D$ 个判别器为 $\{\mathcal{D}_{\phi, k}\}_{k=1}^{K_D}$、重建波形 $\hat{x} = \mathcal{G}_\theta(x)$。带截断的 Hinge 目标让真样本得分超过 `+1`、假样本跌破 `-1` 后即止损，避免判别器无限拉大分值导致梯度消失：

$$
\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} = \frac{1}{K_D}\sum_{k=1}^{K_D}\Big(\mathbb{E}_{x}[\max(0, 1 - \mathcal{D}_{\phi, k}(x))] + \mathbb{E}_{\hat{x}}[\max(0, 1 + \mathcal{D}_{\phi, k}(\hat{x}))]\Big), \qquad
\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}} = \frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}[\max(0, 1 - \mathcal{D}_{\phi, k}(\hat{x}))]
$$

同时，跨每个判别器的 $L_k$ 个隐藏层对齐真假激活的归一化 $L_1$ 特征匹配损失 $\mathcal{L}_{\mathrm{FM}}$ 可显著稳定对抗收敛：

$$
\mathcal{L}_{\mathrm{FM}}(\mathcal{G}_\theta) = \frac{1}{K_D}\sum_{k=1}^{K_D}\frac{1}{L_k}\sum_{l=1}^{L_k} \frac{\|\mathcal{D}_{\phi, k}^{(l)}(x) - \mathcal{D}_{\phi, k}^{(l)}(\hat{x})\|_{1}}{\|\mathcal{D}_{\phi, k}^{(l)}(x)\|_{1} + \varepsilon}
$$

</details>

<a name="sec-17-2-2"></a>

### 17.2.2 VQ-VAE、直通估计器（STE）、EMA 更新与死码复活（`G24`）

解决了“如何衡量波形像不像”，第二道关直面离散化本身。把编码器输出的连续特征向量 $\mathbf{z}_{e,t} \in \mathbb{R}^D$ 映射成整数编号，最直观的动作是在包含 $K$ 个模板向量的码本 $\mathbf{E} = \{\mathbf{e}_1, \dots, \mathbf{e}_K\}$ 里找欧氏距离最近邻：$k_t^* = \arg\min_{k} \|\mathbf{z}_{e,t} - \mathbf{e}_k\|_2^2$，取 $\mathbf{z}_{q,t} = \mathbf{e}_{k_t^*}$ 送入解码器。可最近邻查表是一条阶梯函数，在绝大多数位置导数恒为 `0`，反向传播到这里瞬间断流，编码器完全收不到解码器的重建误差信号。

**VQ-VAE**（`arXiv:1711.00937`）用一行极为精巧的**直通估计器（Straight-Through Estimator, STE）**架起反向传播的高架桥，并配对一组双向拉扯损失（码本损失 + 承诺损失）同时稳定编码器与码本：

$$
\mathbf{z}_{q,t}^{\mathrm{STE}} = \mathbf{z}_{e,t} + \operatorname{sg}\!\left[\mathbf{e}_{k_t^*} - \mathbf{z}_{e,t}\right], \qquad
\mathcal{L}_{\mathrm{VQ}} = \underbrace{\frac{1}{N}\sum_{t=1}^{N}\left\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\right\|_2^2}_{\mathcal{L}_{\mathrm{cb}}} + \underbrace{\frac{\beta_{\mathrm{cmt}}}{N}\sum_{t=1}^{N}\left\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\right\|_2^2}_{\mathcal{L}_{\mathrm{cmt}}} \tag{17-5}
$$

式中 $\operatorname{sg}[\cdot]$ 为停止梯度算子（前向按原值计算，反向求导恒视为 `0`），$N$ 为批内帧数，$\mathbf{z}_{q,t}^{\mathrm{STE}}$ 为送入解码器的前向等价向量，$\mathcal{L}_{\mathrm{cb}}$ 为拉动码字贴近编码器的码本损失，$\mathcal{L}_{\mathrm{cmt}}$ 为约束编码器不向无穷远处漂移的承诺损失，$\beta_{\mathrm{cmt}}$ 为承诺权重（工程默认 `0.25`）。对其分别求解析梯度，可得两条核心反传规则：

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{z}_{e,t}} = \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}} + \frac{2\beta_{\mathrm{cmt}}}{N}\left(\mathbf{z}_{e,t} - \mathbf{e}_{k_t^*}\right), \qquad
\frac{\partial \mathcal{L}_{\mathrm{cb}}}{\partial \mathbf{e}_k} = \frac{2}{N}\sum_{t:\, k_t^* = k}\left(\mathbf{e}_k - \mathbf{z}_{e,t}\right) \tag{17-6}
$$

式中 $\partial \mathcal{L}_{\mathrm{rec}} / \partial \mathbf{z}_{q,t}$ 为解码器回传的上游重建梯度，$t:\, k_t^* = k$ 表示本批中被分配到第 $k$ 号码字的帧下标集合。

![图 17-3：VQ-VAE 前向最近邻断点、STE 直通梯度桥与 EMA / Rotation Trick / SimVQ / FSQ 演进路线](../figures/fig98_concept_vq_ste_gradient.png)

*图 17-3 对比了中路 `argmin` 阶梯断点与顶栏 STE 直通桥（前向加减 $\mathbf{z}_e$ 抵消仅输出 $\mathbf{e}_{k^*}$，反向截断差值仅回传单位阵），底栏并列展示对抗死码坍塌的四条演进分支。*

**20 秒纯整数手算**：设单帧编码器输出 $\mathbf{z}_e = [3, 2]$（$N=1$），码本含 2 个码字 $\mathbf{e}_0 = [2, 2]$ 与 $\mathbf{e}_1 = [10, 10]$，取 $\beta_{\mathrm{cmt}} = 0.25$。前向算得最近邻为 $\mathbf{e}_0$，平方误差 $\|\mathbf{z}_e - \mathbf{e}_0\|_2^2 = (3-2)^2 + (2-2)^2 = \mathbf{1.0}$；前向直通式给出 $\mathbf{z}_q^{\mathrm{STE}} = [3, 2] + ([2, 2] - [3, 2]) = \mathbf{[2, 2]}$，与真实码字分毫不差。再算损失：$\mathcal{L}_{\mathrm{cb}} = \mathbf{1.0}$，$\mathcal{L}_{\mathrm{cmt}} = 0.25 \times 1.0 = \mathbf{0.25}$，合计 $\mathcal{L}_{\mathrm{VQ}} = \mathbf{1.25}$。

**死码梯度诊断**：反向传播时，编码器除原样接住上游重建梯度外，额外收到承诺拉回梯度 $2\times 0.25\times([3,2]-[2,2]) = \mathbf{[0.5, 0]}$。而冷门码字 $\mathbf{e}_1 = [10, 10]$ 因为本批没有样本命中它，式 `(17-6)` 的求和集为空，梯度精确为 **`[0, 0]`**。若它一直落不到数据云团附近，就会永久沦为“死码”，令 `1,024` 大小的码本实际只剩几十个活码，即所谓**码本坍塌**。

为了根治死码并加快码本收敛，工业编解码器（`SoundStream` / `EnCodec` / `Mimi`）广泛用**指数滑动平均（EMA）配拉普拉斯平滑与死码重启**替代显式梯度更新码本：

$$
N_k^{(s)} = \gamma N_k^{(s-1)} + (1 - \gamma) n_k^{(s)}, \qquad
\mathbf{m}_k^{(s)} = \gamma \mathbf{m}_k^{(s-1)} + (1 - \gamma)\sum_{t:\, k_t^* = k}\mathbf{z}_{e,t}, \qquad
\mathbf{e}_k^{(s)} = \frac{\mathbf{m}_k^{(s)}}{\tilde{N}_k^{(s)}} \tag{17-7}
$$

式中 $\gamma \in [0.9, 0.99]$ 为 EMA 衰减系数，$n_k^{(s)}$ 为第 $s$ 步命中第 $k$ 号码字的样本数，$N_k^{(s)}$ 与 $\mathbf{m}_k^{(s)}$ 分别为平滑累计计数与平滑特征和，$\tilde{N}_k^{(s)} = \frac{N_k^{(s)} + \varepsilon_L}{\sum_j N_j^{(s)} + K\varepsilon_L}\sum_j N_j^{(s)}$ 为拉普拉斯平滑分母以防除零。每步更新后，凡累计计数跌破阈值（$N_k^{(s)} < \tau_{\mathrm{dead}}$）的死码，立刻从当前批次活跃的编码器输出 $\mathbf{z}_{e,t}$ 中随机抽取样本叠加微弱扰动重新播种，强行把死码拽回数据流形内部。此外，近年来还出现了用线性共享矩阵联动全体码字的 **SimVQ**（`arXiv:2411.02038`）与保角传梯的 **Rotation Trick**（`arXiv:2410.06424`）用于超大词表稳态训练。

实跑纯 NumPy 内核 [`codes/kernels/g24_vq_ste_ema_fsq.py`](../codes/kernels/g24_vq_ste_ema_fsq.py) 的 `run_demo()`（确定性种子 `24`，16 帧 4 维特征、8 码字、`beta_cmt=0.25`）：VQ-STE 环节测得 `vq_ste_loss = 3.721779`；在 EMA 死码复活测试中，刻意将后 4 个码字拉远至坐标 `100.0` 且清零历史计数（`dead_threshold = 0.5`），一步更新后内核精确检出并复活全部 **`ema_revived_count = 4`** 个死码，将码本利用率从 `50%` 瞬间拉回 `100%`。

<a name="sec-17-2-3"></a>

### 17.2.3 残差向量量化（RVQ）与无码本有限标量量化（FSQ）

单层 VQ 在面对高保真声波时很快撞上**组合爆炸墙**：想要每秒承载 `6 kbps`（假设帧率 `50 Hz`，每帧需 `120 bit`），单层码本的词表规模必须达到 $2^{120} \approx 1.3\times 10^{36}$，既存不下也算不动。工业界沿着两条截然不同的路线拆解了这堵墙——**多级残差接力（RVQ）**与**无码本标量网格（FSQ）**。

**路线 A · 残差向量量化（RVQ）**：既然一把粗尺子量不准，就串联 $Q$ 级码本接力修正误差——第 1 级量化原特征，把减掉后的残差交给第 2 级，如此逐级剥离，解码时只需把 $Q$ 级码字直接相加：

$$
\mathbf{r}_0 = \mathbf{z}_e, \qquad
\mathbf{q}_m = \mathcal{Q}_m(\mathbf{r}_{m-1}), \qquad
\mathbf{r}_m = \mathbf{r}_{m-1} - \mathbf{q}_m, \qquad
\hat{\mathbf{z}} = \sum_{m=1}^{Q}\mathbf{q}_m, \qquad
R_{\mathrm{bps}} = f_r \sum_{m=1}^{Q}\log_2 V_m \tag{17-8}
$$

式中 $\mathbf{r}_m$ 为经过第 $m$ 级后的剩余残差，$\mathcal{Q}_m(\cdot)$ 为第 $m$ 级最近邻量化器，$V_m$ 为第 $m$ 级码本词表大小，$R_{\mathrm{bps}}$ 为编解码总比特率（`bps`）。核对 `G24` 里的 2 级纯整数算例：设输入 $\mathbf{z}_e = [10, 6]$，第 1 级码本选出最近码字 $\mathbf{q}_1 = [8, 8]$，残差为 $\mathbf{r}_1 = [2, -2]$（第 1 级平方误差 `stage_mse[0] = 8.0`）；第 2 级码本恰好命中 $\mathbf{q}_2 = [2, -2]$，残差归零（`stage_mse[1] = 0.0`），两级相加精确还原 $[8, 8] + [2, -2] = [10, 6]$。

**路线 B · 有限标量量化（FSQ，`arXiv:2309.15505`）**：如果觉得维护可训练码本、调 $\beta_{\mathrm{cmt}}$ 和复活死码仍然脆弱，FSQ 干脆彻底取消显式码本参数——先用线性层把高维特征压到极低维度（例如 $D_{\mathrm{fsq}} \in [5, 8]$ 维），再对每一维独立做有界四舍五入映射到固定整数格点 $L_j$，最后用**混合进制双射**打包成唯一的单码本整数 ID：

$$
h_j = \frac{L_j - 1}{2}, \qquad
d_j = \mathrm{clip}\!\left(\operatorname{round}\!\left(h_j\tanh(z_j) + h_j\right),\; 0,\; L_j - 1\right), \qquad
\mathrm{ID} = \sum_{j=0}^{D_{\mathrm{fsq}}-1} d_j \prod_{r=j+1}^{D_{\mathrm{fsq}}-1} L_r \tag{17-9}
$$

式中 $L_j \ge 2$ 为第 $j$ 维的离散量化级数，$h_j$ 为中心半宽，$d_j \in \{0, \dots, L_j - 1\}$ 为非负整数格码，中心化格坐标为 $q_j = d_j - h_j$，隐式总词表规模为 $V_{\mathrm{FSQ}} = \prod_j L_j$。

这里藏着一处写代码极易踩中的**偶数级预平移细节**：当 $L_j$ 为偶数（例如 `L = [4, 4]`、$h_j = 1.5$）时，合法中心坐标是半整数 `{-1.5, -0.5, +0.5, +1.5}`；若直接对 $h_j\tanh(z_j)$ 四舍五入，结果只会落到整数 `{-1, 0, +1}` 仅 3 档，凭空丢掉 25% 词表。式 `(17-9)` 先加上半宽 $h_j$ 把值域平移到 `[0, L_j - 1]` 再取整，确保无论奇偶都能 100% 占满每个格点。

用一组 15 秒心算与 `G24` 实跑双重验证：取 $\mathbf{L} = [5, 3]$（半宽 $[2, 1]$，隐式词表 $5 \times 3 = 15$，大端步长 $[3, 1]$），给定中心化落格 $\mathbf{q} = [1, 0]$，先加半宽得非负格码 $\mathbf{d} = [3, 1]$，算出混合进制编号 $\mathrm{ID} = 3 \times 3 + 1 \times 1 = \mathbf{10}$；反解 `divmod(10, 3) = (3, 1)`，减去半宽精确还原 `[1.0, 0.0]`。`G24` 在 `L = [4, 4]` 网格上也实测覆盖 **`16 / 16`** 满词表，零死码、零承诺损失。

![图 17-4：VQ、多层残差 RVQ 与无码本有限标量量化 FSQ 的几何划分与码率对照](../figures/svg/svg_ch03_vq_rvq_fsq.svg)

*图 17-4 直观对比了 VQ、RVQ 与 FSQ 对潜空间的几何切分方式：RVQ 靠逐级缩小残差球半径提升精度，FSQ 则用正交固定网格彻底绕开码本更新与死码坍塌。*

![图 17-5：离散音频量化的两种几何机制——显式残差逼近（RVQ）与隐式整数格点（FSQ）](../figures/fig91_concept_rvq_fsq_geometry.png)

*图 17-5 在二维潜空间中对照两种离散化路径：左栏展示 RVQ 借多级码本矢量接力逐步收紧残差半径，右栏展示 FSQ 将有界坐标直接吸附到 $5 \times 5 = 25$ 个隐式整数格点上，免去可训练码本维护。*

![图 17-6：流形漂移下朴素 VQ-VAE 码本坍塌、EMA 死码重启与隐式 FSQ 的活跃利用率及归一化熵演化曲线](../figures/fig15_ch03_codebook_collapse_vs_fsq.png)

*图 17-6 在 64 词表、每批 512 样本的漂移仿真中对比三类量化器：朴素 VQ-VAE 活跃码字利用率跌至 `15.6%`、归一化熵降至 `52.7%`，而 EMA 配死码重启维持在 `98.4%` 与 `95.9%`，无码本隐式 FSQ（`L = [4, 4, 4]`）全程保持 `100%` 利用率与 `97.7%` 熵占比。*

![图 17-7：RVQ 残差能量随码本深度的几何衰减及累积重建信噪比边际递减曲线](../figures/fig14_ch03_rvq_residual_decay.png)

*图 17-7 量化刻画 8 级 RVQ 的误差收敛规律：左栏显示残差能量随码本深度呈几何衰减，右栏表明前两级码本即贡献超半数累积重建信噪比收益，后级码本的边际增益逐步收敛。*

理论之外，听感是最好的裁判。下表完整挂载随仓 **`rb_m2_01..06`** 全 6 段共享增益真声（`assets/audio/real_bench/part2/`，单声道 `24 kbps Opus`，全组严格共享导出增益 **`0.539225`**，杜绝逐文件峰值归一化遮掩动态差异），配合普通话四声 `/ma/` 坍缩探针与 `toy02` / `toy03` 实测数据，让你一次听清码本深度与基频保护的物理边界：

| 试听编号与文件路径 | 时长 / 共享增益 | 重建指标与听辨焦点（`MANIFEST_REAL.json` 实查口径） |
|---|---|---|
| [`rb_m2_01_rvq_ref_unquantized.ogg`](../assets/audio/real_bench/part2/rb_m2_01_rvq_ref_unquantized.ogg) | `4.45 s` / `0.539225` | **未量化基准**：真人普通话四声（`mā, má, mǎ, mà`）透明参考，四声基频拐点与高频唇齿清晰 |
| [`rb_m2_02_rvq_q1.ogg`](../assets/audio/real_bench/part2/rb_m2_02_rvq_q1.ogg) | `4.45 s` / `0.539225` | **RVQ `Q=1`（`SNR/SDR = 3.18 dB`）**：仅用第 1 层粗包络，音色显著趋同且高频擦音严重丢失 |
| [`rb_m2_03_rvq_q2.ogg`](../assets/audio/real_bench/part2/rb_m2_03_rvq_q2.ogg) | `4.45 s` / `0.539225` | **RVQ `Q=2`（`SNR/SDR = 5.67 dB`）**：叠加第 2 层残差后共振峰主轮廓恢复，但三声转折仍带粗糙量化噪 |
| [`rb_m2_04_rvq_q4.ogg`](../assets/audio/real_bench/part2/rb_m2_04_rvq_q4.ogg) | `4.45 s` / `0.539225` | **RVQ `Q=4`（`SNR/SDR = 7.25 dB`）**：4 层残差令四声轮廓与自然度大幅改善，逼近语音大模型中低码率实用点 |
| [`rb_m2_05_rvq_q8.ogg`](../assets/audio/real_bench/part2/rb_m2_05_rvq_q8.ogg) | `4.45 s` / `0.539225` | **RVQ `Q=8`（`SNR/SDR = 9.01 dB`）**：8 层残差高度逼近未量化原声，四声拐点与细腻泛音完整保留 |
| [`rb_m2_06_rvq_tone_collapse_probe.ogg`](../assets/audio/real_bench/part2/rb_m2_06_rvq_tone_collapse_probe.ogg) | `4.45 s` / `0.539225` | **声调坍缩探针（`Q=2` + `F0` 压平至 `140 Hz`）**：二/三/四声集体向一声塌缩，直观暴露汉语低码率失效边界 |

为了把图 17-6 的隐式 FSQ 网格与图 17-7 的 RVQ 残差衰减曲线一并落到同一条真实英文女声母源上，下表补充挂载随仓 **`ch03`** 教学对照组的 6 段 `16 kHz` 单声道 WAV（每段 `2.56 s`，全组严格共享导出增益 **`0.341059`**；**试听前请调低音量**，注：本组使用参考相位并随档位收紧相位抖动上限，属于联合对比）：

| 试听文件（`ch03` 共享增益组） | 参数与 `MR-STFT` | 听辨焦点（呼应图 17-6 与图 17-7） |
|---|---|---|
| [ch03_ref_clean.wav](../codes/chapters/ch03/audio/ch03_ref_clean.wav) | 未量化参考 / `0.0000` | **原声基准**：真实英文女声透明参考（`RMS = -27.67 dBFS`），先记住清晰吐字与高频齿擦音 |
| [ch03_rvq_q1_50bps.wav](../codes/chapters/ch03/audio/ch03_rvq_q1_50bps.wav) | `25 Hz` RVQ `Q=1` (`50 bps`) / `1.7461` | **单层粗包络**：仅保留低阶谱轮廓，声音明显发闷发糊、高频辅音细节严重坍塌 |
| [ch03_rvq_q2_100bps.wav](../codes/chapters/ch03/audio/ch03_rvq_q2_100bps.wav) | `25 Hz` RVQ `Q=2` (`100 bps`) / `1.5924` | **双层残差精修**：叠加第 2 级残差后元音共振峰清晰回归，对应图 17-7 前两级的主要收益段 |
| [ch03_rvq_q4_200bps.wav](../codes/chapters/ch03/audio/ch03_rvq_q4_200bps.wav) | `25 Hz` RVQ `Q=4` (`200 bps`) / `1.4067` | **四层残差细节**：进一步补齐高频辅音与气声纹理，同时体现高阶码本边际增益递减 |
| [ch03_fsq_3level.wav](../codes/chapters/ch03/audio/ch03_fsq_3level.wav) | `25 Hz` FSQ 3 级 (`V=729`) / `2.4343` | **粗粒度正交网格**：`[3]^6` 标量阶跃量化噪显著偏高，声音偏硬偏粗 |
| [ch03_fsq_8level.wav](../codes/chapters/ch03/audio/ch03_fsq_8level.wav) | `25 Hz` FSQ 8 级 (`V=262,144`) / `1.4251` | **细粒度隐式网格**：`[8]^6` 无需可训练码本即可把 `MR-STFT` 压回 `1.4251`，听感平滑贴近四层 RVQ |

![图 17-8：普通话四声 /ma/ 基频轮廓在粗语义量化下的坍塌与细量化声调恢复对比](../figures/fig80_ch18_tonal_f0_collapse.png)

*图 17-8 定量展示了粗语义量化如何抹平汉语四声基频方差。实跑 `toy03_tonal_collapse.py --verify` 测得原始四声 `f0_std = 45.3 Hz`，1 级粗量化压平后跌至接近 `0 Hz`，接入 16 级细量化后恢复至 `44.8 Hz`；同仓库 `toy02_rvq_metal.py --verify` 亦证实 RVQ 4 层相对 1 层将重建 SNR 从 `8.19 dB` 抬升至 `23.72 dB`。*

想亲手拖动码本深度滑块并单独试听“被量化丢弃的纯残差 $(x - \hat{x})$”，可以直接展开下方嵌入的 **Lab 1（Sim-03）**。打开后请依次体验三个真实控件：① 在顶栏一键切换 `Mimi 8-cb`、`X-Codec 2.0 FSQ`、`Voxtral Codec`、`MiMo-Audio-Tokenizer` 与 `VibeVoice 7.5 Hz` 前沿预设；② 勾选下方「普通话四声 `/ma/` 声调轮廓」开关并对比 `Q=1` 与 `Q=8`；③ 将播放器试听通道切至「量化残差 $(x - \hat{x})$」或点击「WebAudio 一键 A/B 对比」，直接听辨流失的高频擦音与泛音误差。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1" data-sim-title="Lab 1 (Sim-03) 互动微模拟器：真实 RVQ / FSQ 量化与梅尔失真实验室">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab 1 真实 RVQ / FSQ 量化与梅尔失真实验室
      <span class="sim-embed-sub">切换 5 个前沿编解码预设、拖动教学 RVQ 深度滑块（Q=1..8 / PCM），勾选普通话四声反例并切至量化残差通道实听</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a class="btn-link" href="../assets/readme/lab/lab01_mel_rvq_codec.html" target="_blank" rel="noopener">全屏打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

掌握了 MR-STFT、VQ-STE、EMA、RVQ 与 FSQ 五块底层积木后，我们把视线从单个量化层抬高到整机编解码器架构：为什么早期社区普遍认为 `6.25 Hz` 以下是语音编解码的“不可逾越悬崖”？四代神经音频编解码器又是怎样围绕“语义-声学解耦、低帧率与可写性”一步步演进到今天的？

---

<a name="sec-17-3"></a>

## 17.3 超低帧率辨析与四代神经 Codec 演进

在语音大模型出现之前，传统音频编解码器只有一个目标：码率尽量低、重建波形尽量像原声。可一旦离散声学码变成了 Thinker 或 Talker 的读写语言，评价标准瞬间多出了两条严苛约束：**帧率要低**（压缩自回归步数与二次方注意力算力）以及**语义与声学要解耦**（避免语言模型被底层波形相位牵着鼻子走）。

<a name="sec-17-3-1"></a>

### 17.3.1 “6.25 Hz 悬崖”的训练伪影根因（`arXiv:2606.16969`）与变帧率代价

降低编解码帧率 $f_r$ 对自回归语言模型而言收益惊人：把 $f_r$ 压低 $k$ 倍，同样时长的音频序列长度缩为 $1/k$，二次方自注意力计算量直接降为 $1/k^2$。然而物理时钟给实时流式对话画下了一道不可违背的底线——编码端必须先等齐一整帧采样才能吐出第 1 个 Token：

$$
T_{\mathrm{frame}} = \frac{1000}{f_r}\ (\mathrm{ms}), \qquad
\frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2 \tag{17-10}
$$

式中 $T_{\mathrm{frame}}$ 为单帧物理攒帧下界（单位 `ms`），$f_r$ 为帧率（单位 `Hz`），$C_{\mathrm{attn}}(f_r)$ 为对应帧率下固定时长音频的自注意力计算量。做一条 10 秒心算：从 `50 Hz` 降到 `12.5 Hz`（缩 `4×`），自注意力算力降为 **`1/16`**，单帧物理底线从 `20 ms` 升至 **`80 ms`**；再降到 `6.25 Hz`（缩 `8×`），算力降为 **`1/64`**，单帧物理底线升至 **`160 ms`**。

过去几年，社区在尝试把神经 Codec 压到 `6.25 Hz` 以下时普遍遭遇重建质量断崖下跌，于是流传起一种直觉解释：“人类每秒说 10～15 个音素，跌破 `6.25 Hz` 必然撞上信息论音素碰撞悬崖。”但 **`Probing Low Frame Rate Degradation in Neural Audio Codecs`**（`arXiv:2606.16969`）通过对照消融揪出了真正的罪魁祸首——**这并非香农容量悬崖，而是一场典型的训练切片伪影（training artifact）**。现有编解码器训练管线习惯按“固定音频秒数”（例如 `1～2 s` 短切片）切分训练样本：在 `50 Hz` 下，`2 s` 切片含 `100` 个 Token，解码器上下文充裕；但压到 `6.25 Hz` 时，`2 s` 切片只剩 `12` 个 Token，降到 `3.125 Hz` 更是只剩 `6` 个 Token，解码器在训练期陷入严重的上下文饥饿，导致重建能力塌陷。只要把训练采样纪律改为**“按固定 Token 数量定切片时长”**（超低帧率时同步拉长音频切片秒数），离线重建质量即可平滑下探至 **`1.6～3.1 Hz`** 而不崩塌。

那么，真正把**实时全双工对话**挡在 `6.25～12.5 Hz` 门外的究竟是什么？答案回到了式 `(17-10)` 的物理时钟：真人轮次交接停顿常在 `200 ms` 左右，全双工端到端首响红线约 `320 ms`；在 `3.125 Hz` 下，仅攒齐第 1 帧就要空等 **`320 ms`**（`1.56 Hz` 更达 `640 ms`），还没启动推理就耗光了全部延迟预算。

![图 17-9：流式 6.25 Hz 物理攒帧下界与 arXiv:2606.16969 离线 1.6–3.1 Hz 突破边界对照](../figures/svg/svg_ch03_low_fps_cliff.svg)

*图 17-9 按线性毫秒绘制了单帧物理攒帧时长：橙线标示 `6.25 Hz`（`160 ms`）流式边界，红线标示 `320 ms` 全双工首响预算；实时通话优先守住 `12.5 Hz`（或 `6.25～7.5 Hz`），而离线长音频归档与检索则可按固定 Token 长度切片放心启用 `1.6～3.1 Hz`。*

除了降低固定帧率，另一条缩减序列长度的思路是**变帧率合并（VFR）与声学 BPE**：将连续相同或高相似度的静默/拖长元音帧合并成单个游程单元（例如把 8 帧 `[a, a, a, a, b, c, c, d]` 压成 4 个单元），或用 BPE 迭代合并高频相邻码对，其压缩比分别定义为 $\rho_{\mathrm{VFR}} = T_{\mathrm{fixed}} / T_{\mathrm{VFR}}$ 与 $\rho_{\mathrm{BPE}} = L_{\mathrm{raw}} / L_{\mathrm{merged}}$。二者在离线长录音理解与归档中非常省算力，可一旦搬进实时流式通道，就会立刻暴露出**变长封口抖动**：编码器在收到第 1 帧 `a` 时无法预知后面还有几帧 `a`，必须干等到第 5 帧 `b` 抵达才能封口确认并吐出游程单元，直接把不确定延迟注入实时链路。

<a name="sec-17-3-2"></a>

### 17.3.2 四代神经音频 Codec 演进与实仓配置标本解剖

为了不把编解码器发展史写成一堆互不关联的型号简历，我们用一条贯穿始终的技术主线——**“如何同时破解低码率清晰度、码本熵坍塌与语义-声学耦合冲突”**——把 2021～2026 年的代表系统收束为四代演进，并直接打开仓库中的两份真实模型配置标本（`#08` Kyutai Mimi 与 `#19` Qwen3-TTS-12Hz）逐项核对工程参数：

1. **第一代奠基 · 因果 RVQ 与抗坍塌（`SoundStream` `2107.03312` / `EnCodec` `2210.13438` → `DAC` `2306.06546`）**：`SoundStream` 与 `EnCodec` 用因果 SEANet 卷积配多层 RVQ 和量化器随机丢弃建立了流式神经音频压缩的基线；随后 **`DAC`**（Descript Audio Codec，见图 17-PF-97）针对 EnCodec 在高维码本中普遍出现的死码坍塌，引入**低维投影 + $\ell_2$ 向量归一化**与周期 **Snake 激活**，把高码率重构的码本利用率拉近 `100%`，奠定了高保真声学重建底座。
2. **第二代语义-声学显式解耦（`SpeechTokenizer` `2308.16692` → `Mimi` `2410.00037`）**：纯声学 RVQ 虽能把声音还原得很像，却把“说了什么词”和“说话人音色”混杂在所有层里，语言模型极难学习。**`SpeechTokenizer`** 率先将 RVQ 第 1 层向自监督语义模型（HuBERT）蒸馏，让第 1 层专注语言内容，第 2～8 层专注残差声学与音色（见图 17-10 Tier-1 原图 `PF-98`）。Kyutai 的 **`Mimi`**（[Moshi/Mimi 原图](../figures/papers/tier2/PF-04.png)）进一步将这一思想因果化并引入 **Split-RVQ**：把 1 层语义码本（向 WavLM 蒸馏）与剩余声学 RVQ 支路在潜空间显式分叉后再求和，并搭配 8 层因果 Transformer 瓶颈上下文，把 `24 kHz` 人声压至 **`12.5 Hz / 1.1 kbps`**（8 码本），成为原生全双工对话的标杆底座。
3. **第三代低帧率双流协同与极简单码本（`DualCodec` `2505.13000` / `FocalCodec` `2502.04465` / `X-Codec 2.0` `2601.20185` / `Qwen3-TTS-12Hz` `2601.15621`）**：低帧率下语义蒸馏与声学保真极易打架。**`DualCodec`**（[DualCodec 原图](../figures/papers/tier2/PF-99.png)）在 `12.5 Hz` 下以双流架构显式分离语义与声学路径；**`FocalCodec`**（[FocalCodec 原图](../figures/papers/tier2/PF-132.png)）及其因果流式版 **`FocalCodec-Stream`**（`arXiv:2509.16195`）用焦点调制网络配单码本二值球面量化（BSQ）把码率压至 `0.16～0.80 kbps`（类似极低率流式代表还有 **`ZipCodec`** `arXiv:2609.11642` 的 `6.25 Hz / 0.80 kbps` 与解耦单流 **`Kanade`** `arXiv:2602.00594`）；**`X-Codec 2.0`** 与 `WavTokenizer`（Ji 等，2024）探索用大词表单码本（如 `25 Hz / 24 kHz` 65,536 级 FSQ）把多码本拍平为一维序列；**`Qwen3-TTS-12Hz`** 则在 `12.5 Hz` 上用 16 层紧凑码本配合 5 层 Code Predictor 与单步因果声码器，在零前瞻下实现 sub-100 ms 级高质量流式起播。
4. **第四代大一统音频基座扩展（`MOSS-Audio-Tokenizer` `2602.10934`）**：面向未来统一音频基座，**`MOSS-Audio-Tokenizer`（v1 / v2 / Nano 家族）**（[MOSS-Audio-Tokenizer 原图](../figures/papers/tier2/PF-130.png)）采用纯 Transformer 因果编码器-解码器框架并抛弃外部预训练 SSL 教师依赖，按大参数与大规模语料直接遵循 Scaling Law 扩展音频 Tokenizer（从云端高保真大模型覆盖到端侧轻量 `Nano` 变体），验证了“同构纯 Transformer 音频 Tokenizer 可随算力与数据单调提升语义理解与声学重建上限”。

![图 17-PF-97：Descript Audio Codec（DAC，Kumar et al., 2023, arXiv:2306.06546, Fig. 1, CC BY 4.0）各 RVQ 码本层香农熵与 EnCodec 码本坍塌对比原图](../figures/papers/tier1/PF-97.png)

*图 17-PF-97 采编自原论文（Kumar et al., 2023, `arXiv:2306.06546`, Fig. 1；许可协议 `CC BY 4.0`）。横轴为 RVQ 码本层号，纵轴为码本香农熵（`bits`，1024 码表上限 `10.0 bits`）：`EnCodec`（绿虚线）从第 6 层起单调滑坡至 `8.74 bits`，而 `DAC`（橙/蓝实线）凭借低维分解投影与 $\ell_2$ 归一化在全部码本层稳守 `~9.95 bits` 满熵利用，实证破解深层死码坍塌。*

![图 17-10：SpeechTokenizer（arXiv:2308.16692, CC BY-SA 4.0）统一语义-声学层级解耦架构原图](../figures/papers/tier1/PF-98.png)

*图 17-10 为 `SpeechTokenizer`（`PF-98`）一手原图：RVQ-1 接受自监督语音表征蒸馏以剥离纯语言语义，RVQ-2 至 RVQ-8 逐级吸收说话人音色与环境残差声学纹理，奠定了第二代起“语义-声学显式分层”的统一范式。同谱系其余三代代表架构原图可按需点阅站内归档：[Moshi/Mimi 原图](../figures/papers/tier2/PF-04.png)、[DualCodec 原图](../figures/papers/tier2/PF-99.png)、[FocalCodec 原图](../figures/papers/tier2/PF-132.png) 与 [MOSS-Audio-Tokenizer 原图](../figures/papers/tier2/PF-130.png)。*

为了避免“只背论文口号、看不懂真实权重配置”，我们直接把仓库里入库的两份权威 JSON 标本做关键字段核验。首先看 **标本 `#08`：[`08_kyutai_mimi_config.json`](../assets/configs/specimens/08_kyutai_mimi_config.json)**（以下为原文件关键字段节选，完整 49 行见源文件）：

```json
{
  "architectures": ["MimiModel"],
  "sampling_rate": 24000,
  "frame_rate": 12.5,
  "upsampling_ratios": [8, 6, 5, 4],
  "use_causal_conv": true,
  "num_hidden_layers": 8,
  "hidden_size": 512,
  "sliding_window": 250,
  "codebook_size": 2048,
  "codebook_dim": 256,
  "num_semantic_quantizers": 1
}
```

用 10 秒口算交叉验算这份配置里的核心时钟与码率：`upsampling_ratios = [8, 6, 5, 4]` 的连乘积为 $8 \times 6 \times 5 \times 4 = \mathbf{960}$，先把 `sampling_rate = 24000 Hz` 压至 `25 Hz`，再经步长 `2×` 因果降采（总倍率 `1,920`）精确落在 $24{,}000 / 1{,}920 = \mathbf{12.5\ \mathrm{Hz}}$（与 `"frame_rate": 12.5` 严丝合缝）。`codebook_size: 2048` 意味着每层每帧占 $\log_2 2048 = 11\ \mathrm{bit}$，8 码本总码率为 $12.5 \times 8 \times 11 = \mathbf{1{,}100\ \mathrm{bps}}$（`1.1 kbps`），且 `num_semantic_quantizers: 1` 锁定首层为独立语义量化器。

需要特别留意 `use_causal_conv: true` 与 `sliding_window: 250` 的时钟基准：8 层 512 维因果 Transformer 运行在 SEANet `960×` 后的 **`25 Hz`** 侧、位于 `2×` 降采样至 `12.5 Hz` 之前，因此 250 帧滑窗对应的真实局部历史为 **`250 / 25 = 10.0 s`**（与本仓 `HB-01` 源码解剖口径完全一致；若误按最终帧率 `12.5 Hz` 换算会高估为 `20.0 s`）。

![图 17-11：串联 RVQ 语义-声学梯度冲突与 Mimi 并行 Split-RVQ 解耦架构对照](../figures/fig99_concept_split_rvq_mimi.png)

*图 17-11 对照了串联 RVQ 与 Mimi 并行 Split-RVQ 的潜空间拓扑：上栏展示语义蒸馏放在串联首层时引发的大残差与梯度竞争，下栏展示 Mimi 将语义量化支路与声学 RVQ 支路并行分叉后再求和的流式解耦路径。*

再看 **标本 `#19`：[`19_qwen3_tts_12hz_1_7b_config.json`](../assets/configs/specimens/19_qwen3_tts_12hz_1_7b_config.json)** 与配套 Tokenizer 配置 **[`19_qwen3_tts_12hz_tokenizer_config.json`](../assets/configs/specimens/19_qwen3_tts_12hz_tokenizer_config.json)**（以下为两份源文件的关键字段节选）：

```json
// 19_qwen3_tts_12hz_1_7b_config.json（关键字段节选）
{
  "architectures": ["Qwen3TTSForConditionalGeneration"],
  "tokenizer_type": "qwen3_tts_tokenizer_12hz",
  "speaker_encoder_config": { "enc_dim": 2048, "sample_rate": 24000 },
  "talker_config": {
    "model_type": "qwen3_tts_talker",
    "num_hidden_layers": 28,
    "hidden_size": 2048,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_code_groups": 16,
    "vocab_size": 3072,
    "text_vocab_size": 151936,
    "position_id_per_seconds": 13,
    "rope_scaling": { "interleaved": true, "mrope_section": [24, 20, 20] },
    "code_predictor_config": {
      "model_type": "qwen3_tts_talker_code_predictor",
      "num_hidden_layers": 5,
      "hidden_size": 1024,
      "num_code_groups": 16,
      "vocab_size": 2048
    }
  }
}
```

对照两份 `#19` 配置文件，工业级分层双脑接口的工程细节跃然纸上：第一，主干 `qwen3_tts_talker` 是 28 层、宽度 `2048`、GQA `16:8`（`head_dim = 128`）的 Qwen3 架构，完整继承了交错 3D MRoPE 配置（`interleaved: true, mrope_section: [24, 20, 20]`）；第二，它不把 `num_code_groups = 16` 层声学码直接展平给 28 层主干，而是将剩余 15 层外包给仅 5 层、宽度 `1024`、单层词表 `2048` 的轻量 `code_predictor`，将单拍延迟压缩在毫秒级。

核对 `19_qwen3_tts_12hz_tokenizer_config.json` 还能看到零歧义的跨脑边界：文本侧沿用 `Qwen2Tokenizer`（`151,936` 基础词表），并在特殊控制区显式分配 `<|audio_start|>`（`151669`）、`<|audio_end|>`（`151670`）、`<tts_pad>`（`151671`）、`<tts_text_bos>`（`151672`）、`<tts_text_eod>`（`151673`）与 `<|audio_pad|>`（`151675`），与主配置里的 `tts_pad_token_id: 151671`、`tts_bos_token_id: 151672`、`tts_eos_token_id: 151673` 逐位严格对齐。

![图 17-12：前沿低帧率神经音频编解码器（Mimi / FocalCodec / MOSS-Audio-Tokenizer）因果架构与量化拓扑对照](../figures/svg/svg_arch_ch03_mimi_moss_focalcodec.svg)

*图 17-12 横向对照了 Mimi Split-RVQ、FocalCodec 单码本调制与 MOSS-Audio-Tokenizer 纯 Transformer 扩展三条前沿路线的数据流与因果边界。*

| 代际与代表 Codec | 采样率 / 帧率 | 量化与码本结构 | 典型码率 | 语义-声学解耦方式 | 工程定位与边界 |
|---|---|---|---|---|---|
| **1 代 · `EnCodec` / `DAC`** | `24 / 44.1 kHz`<br>`75 / 86 Hz` | 多级 RVQ（`DAC` 加 $\ell_2$ 归一 + Snake） | `1.5～8.0 kbps` | 无显式语义蒸馏 | 通用高保真音频压缩基线；高帧率且语义混杂，直接给 LM 写容易吐字失真 |
| **2 代 · `SpeechTokenizer`** | `16 kHz / 50 Hz` | 8 级 RVQ（`1024`/级） | `4.0 kbps` | RVQ-1 蒸馏 HuBERT 语义 | 首个统一语义-声学分层开源标杆；`50 Hz` 仍偏长，偏离线或半流式 |
| **2 代 · `Mimi`**（标本 `#08`） | `24 kHz / 12.5 Hz` | Split-RVQ（`1` 语义 + `7` 声学，`2048`/级） | `1.1 kbps` | 首层蒸馏 WavLM + 因果 Transformer | 原生全双工 `80 ms` 锁步黄金底座；单卡高并发时 8 码本须配 Depth 子网 |
| **3 代 · `DualCodec` / `FocalCodec`** | `16–24 kHz`<br>`12.5–50 Hz` | 双流 RVQ / 单本 BSQ（`8192–65536`） | `0.16～0.80 kbps` | 双流并行或焦点调制语义压缩 | 极低码率与单流精简代表；`<0.5 kbps` 下复杂音乐与极细微音色退化明显 |
| **3 代 · `X-Codec 2.0` / `Qwen3-TTS-12Hz`** | `24 kHz`<br>`25 / 12.5 Hz` | 65,536 单本 FSQ / 16 组紧凑码本 | `0.8～2.2 kbps` | FSQ 语义融合 / 1 语义 + 15 声学 MTP | 兼顾零坍缩与亚 `100 ms` 流式直出；`Qwen3-TTS-12Hz` 需配套 5L Code Predictor |
| **4 代 · `MOSS-Audio-Tokenizer`** | `24 kHz`<br>多档帧率 | 纯 Transformer 因果量化（v1/v2/Nano） | 可缩放多档 | 无外部 SSL 教师，端到端 Scaling | 面向统一音频基座的可扩展 Tokenizer 家族；超大版编码开销高于轻量卷积前端 |

![图 17-13：Mimi 三档码本深度（6/8/16-cb）与同速率 Qwen-TTS-12Hz 的重建指标、token 速率及 STOI 对比](../figures/fig16_ch03_mimi_three_bitrates.png)

*图 17-13 对比了 `Mimi` 三档码本配置（`6/8/16-cb`，对应 `0.83 / 1.10 / 2.20 kbps`、`75 / 100 / 200 tok/s`）与同速率 `Qwen-TTS-12Hz`（`16-cb / 2.20 kbps`）：加深码本令 Mimi 的 PESQ-WB 由 `1.99` 升至 `2.88`、STOI 由 `0.89` 升至 `0.94`，而在同表 `200 tok/s` 口径下 `Qwen-TTS-12Hz` 以 `3.21` PESQ-WB（`+0.33`）与 `0.96` STOI 领先（UTMOS 为感知代理分，前三档分属独立评测表）。*

<a name="sec-17-3-3"></a>

### 17.3.3 高重建 PESQ 不等于语言模型可写性（Writability）

工程实践中反复出现一个反直觉的教训：某套新训的编解码器在客观重建分（PESQ、STOI、Mel 谱距离）上全面压倒老版本，可把它接进自回归 Talker 训练后，合成出来的语音却频繁吞字、结巴、冒电音。根源在于**“编解码器的重建保真度”与“语言模型对离散码的可写性（Writability）”是两个并不单调一致的目标**。

一个对语言模型“好写”的离散序列，必须满足三项统计特性：① **单步条件熵受控且相邻帧具强马尔可夫自相关性**，这样自回归主干才能根据前文稳稳预测下一拍；② **高层语义与底层声学分离**，不会因为说话人换气相位微变就让整段语义编号大跳变；③ **长尾冷门码字比例低**，避免采样时偶发落入训练稀缺区引发崩溃。相反，纯追求高重建 PESQ 的 Codec 往往把码本逼向近似白噪声的最大熵分布——每一个时间片都像独立随机暗号，重建时信息满满，让语言模型逐拍自回归生成时却无律可循。因此，验收新一代输出 Codec 时，不应只看重建波形的 PESQ/UTMOS，必须同步跑小规模 Talker 续写探测，检查条件困惑度、中文四声 $f_0$ 保持率与生成音频的 dWER。

![图 17-14：LibriSpeech test-clean 神经音频 Codec 码率与 PESQ-WB 帕累托前沿对照](../figures/fig17_ch03_codec_bitrate_pesq_pareto.png)

*图 17-14 在 LibriSpeech test-clean 上汇总 18 组神经音频编解码配置的离散码率与 PESQ-WB 重建质量，区分因果流式、离线非流式与非均匀码本路线，并标出该快照下的 4 点帕累托前沿；工程选型须将此客观重建曲线与下游语言模型可写性联合验收。*

离散码本已经把声音的高层蓝图与声学指令交付给最后一公里，接下来所有压力都落在了**声码器（Vocoder）与流式还原链路**上：如果丢掉了相位信息，声波会退化成什么样？为什么某些卷积声码器会发出像老电视一样的电子嗡鸣？流式分块输出怎样才能彻底消灭边界咔哒声，并把首音延迟稳压在 `150 ms` 以内？

---

<a name="sec-17-4"></a>

## 17.4 声码器相位重建（`G25`）、棋盘伪影、零咔哒拼接与 TTFA 预算

<a name="sec-17-4-1"></a>

### 17.4.1 为什么相位缺失必生金属音：Griffin-Lim 交替投影与 `G25` 对拍

很多声学模型或流匹配解码器首先输出的是梅尔幅度谱（只记录每个频带有多响，完全丢掉了复数相位角）。新手常问：“既然人耳主要按频带能量听辨语音，那拿到精确的幅度谱后，随便填一组随机相位做逆 STFT 不就能拼回波形了吗？”

先听仓库中 **`rb_m1_01..07`** 全部 7 段共享增益真声对照（`assets/audio/real_bench/part2/`，单声道 `24–32 kbps Opus`，全组严格共享导出增益 **`0.633105`**），答案瞬间清晰无误：

| 试听编号与文件路径 | 时长 / 共享增益 | 物理对照变量与听辨焦点（`MANIFEST_REAL.json` 实查口径） |
|---|---|---|
| [`rb_m1_01_ref_wideband_32k.ogg`](../assets/audio/real_bench/part2/rb_m1_01_ref_wideband_32k.ogg) | `3.81 s` / `0.633105` | **宽带透明基准（`32 kbps`）**：`16 kHz` 中文真人女声参考，作为其余 6 段架构与声码对照的零失真锚点 |
| [`rb_m1_02_mid_bitrate_12k_bottleneck.ogg`](../assets/audio/real_bench/part2/rb_m1_02_mid_bitrate_12k_bottleneck.ogg) | `3.81 s` / `0.633105` | **码率瓶颈（`12 kbps` Opus）**：真实有损信道压解，高频擦音轻微软化，语义与自然度仍清晰可懂 |
| [`rb_m1_03_ultralow_bitrate_6k_bottleneck.ogg`](../assets/audio/real_bench/part2/rb_m1_03_ultralow_bitrate_6k_bottleneck.ogg) | `3.81 s` / `0.633105` | **极低码率瓶颈（`6 kbps` Opus）**：窄带化收缩与早期低码率语音编码机械感清晰浮现 |
| [`rb_m1_04_framerate_50hz_20ms.ogg`](../assets/audio/real_bench/part2/rb_m1_04_framerate_50hz_20ms.ogg) | `3.81 s` / `0.633105` | **帧率对比（`50 Hz / 20 ms` 帧移）**：精细时间分辨率幅度包络重建，辅音起振与语流节奏锐利清晰 |
| [`rb_m1_05_framerate_12p5hz_80ms.ogg`](../assets/audio/real_bench/part2/rb_m1_05_framerate_12p5hz_80ms.ogg) | `3.81 s` / `0.633105` | **超低帧率对比（`12.5 Hz / 80 ms` 帧移）**：辅音爆破出现明显时间涂抹，揭示超低帧率必须依赖强解码器补偿的根因 |
| [`rb_m1_06_vocoder_griffinlim_15iter.ogg`](../assets/audio/real_bench/part2/rb_m1_06_vocoder_griffinlim_15iter.ogg) | `3.81 s` / `0.633105` | **相位重建对比（Griffin-Lim 15 轮）**：仅保留真实 STFT 幅度谱迭代恢复相位，呈现典型轻度空洞混响与水下感 |
| [`rb_m1_07_vocoder_random_phase_collapse.ogg`](../assets/audio/real_bench/part2/rb_m1_07_vocoder_random_phase_collapse.ogg) | `3.81 s` / `0.633105` | **相位坍缩反例（精确幅度 + 随机相位）**：幅度谱 100% 无损却炸出强烈沙哑金属噪，彻底证伪“相位不重要”误解 |

为什么精确幅度配随机相位会听出强烈沙哑金属噪？因为 STFT 相邻两帧在时间上有 `75%` 的重叠窗口！任意填上去的随机相位无法满足“相邻重叠帧来自同一条连续一维声波”的几何自洽约束：做逆 STFT 重叠相加时，相邻帧在声带周期脉冲处互相抵消撕裂，把清脆的谐波冲击打散成了无规沙噪声。

在神经声码器普及之前，经典的无参解法是 **Griffin-Lim 交替投影算法（GLA）**：把复数频谱 $\mathbf{Z}^{(k)}$ 轮流投影到两个集合上——**固定幅度流形** $P_{\mathcal{A}}$（强制把幅值拉回目标幅度 $\mathbf{A}$，保留当前相位角）与**一致 STFT 子空间** $P_{\mathcal{C}}$（先逆变换拼回一维合法波形，再重新做正变换强迫相邻重叠帧自洽）：

$$
P_{\mathcal{A}}(\mathbf{Z}) = \mathbf{A} \odot \frac{\mathbf{Z}}{|\mathbf{Z}| + \varepsilon}, \qquad
P_{\mathcal{C}}(\mathbf{Z}) = \mathrm{STFT}\!\left(\mathrm{iSTFT}(\mathbf{Z})\right), \qquad
\mathbf{Z}^{(k+1)} = P_{\mathcal{C}}\!\left(P_{\mathcal{A}}(\mathbf{Z}^{(k)})\right) \tag{17-11}
$$

式中 $\mathbf{A}$ 为目标非负幅度谱，$\odot$ 为逐元素乘积，$\varepsilon = 10^{-12}$ 防止零幅点除零（零幅点直接映射至零相位 $A + 0\mathrm{j}$），$\mathrm{iSTFT}$ 为精确 Moore-Penrose 伪逆帧重构算子。衡量复谱一致性的指标为相对全谱 Frobenius 谱收敛误差 $\mathrm{SC} = \|\,|\mathbf{Z}| - \mathbf{A}\,\|_F / \|\mathbf{A}\|_F$。加入 Nesterov 动量 $\alpha_{\mathrm{mom}} \in (0, 1)$ 即可升级为 **Fast Griffin-Lim（FGLA）**：$\tilde{\mathbf{Z}}^{(k+1)} = \mathbf{Y}^{(k+1)} + \alpha_{\mathrm{mom}}(\mathbf{Y}^{(k+1)} - \mathbf{Y}^{(k)})$。

**20 秒 `3-4-5` 勾股数复投影心算（与内核 [`codes/kernels/g25_griffin_lim_phase.py`](../codes/kernels/g25_griffin_lim_phase.py) 精确对拍）**：设某时频格的目标幅度为 $A = 5$，经过一次逆正变换邻帧妥协后，复谱落在了 $Z_{\mathrm{in}} = 1.5 + 2.0\mathrm{j}$。心算当前模长 $|Z_{\mathrm{in}}| = \sqrt{1.5^2 + 2.0^2} = \sqrt{2.25 + 4.00} = \mathbf{2.5}$；保留单位相位方向 $Z_{\mathrm{in}} / |Z_{\mathrm{in}}| = (1.5 + 2.0\mathrm{j})/2.5 = \mathbf{0.6 + 0.8\mathrm{j}}$；再乘回目标幅度 $A = 5$，得到投影结果 $Z_{\mathrm{out}} = 5 \times (0.6 + 0.8\mathrm{j}) = \mathbf{3.0 + 4.0\mathrm{j}}$，模长精确回到 $\sqrt{3^2 + 4^2} = \mathbf{5.0}$。

实跑 `G25` 内核在 **`16 kHz`、`440 Hz + 880 Hz` 双音信号**（`512` 样点 = `32 ms`，`n_fft = 128, hop = 32`）上的 30 步重建验证：经典 GLA 的谱收敛误差从初始 **`0.562138`** 严格单调不增地降至 **`0.130207`**（`monotone_non_increasing = True`，最大单步增量 `-0.002110`）；开启 `momentum = 0.99` 的 FGLA 同样仅用 30 步，便把最终误差进一步压低逾一半至 **`0.056820`**。尽管如此，Griffin-Lim 面临两道结构性失效边界：其一，它只能恢复**相对自洽相位**而无法学到人类声门脉冲的真实最小相位统计先验，听感上总带有一层 `rb_m1_06` 里的水下空洞金属味；其二，30～60 轮前后向重叠迭代天然是非因果整段操作，无法满足实时流式低延迟播报。这正是现代语音系统全面转向**神经声码器**的根本动因。

<details><summary>[数学深潜] 经典 Griffin-Lim 光谱一致误差单调非增机理与 FGLA 动量边界</summary>

记一致 STFT 子空间为 $\mathcal{C} = \operatorname{Im}(\mathrm{STFT})$、固定幅度流形为 $\mathcal{A} = \{\mathbf{Z}: |\mathbf{Z}| = \mathbf{A}\}$。因为精确 Moore-Penrose 逆 $\mathrm{iSTFT} = (\mathbf{S}^*\mathbf{S})^{-1}\mathbf{S}^*$ 使 $P_{\mathcal{C}} = \mathbf{S}\mathbf{S}^+$ 构成正交投影，对任意 $\mathbf{Z}$ 均有 $\|\mathbf{Z} - P_{\mathcal{C}}(\mathbf{Z})\|_F \le \|\mathbf{Z} - \mathbf{C}\|_F\ (\forall \mathbf{C} \in \mathcal{C})$。

同时，$P_{\mathcal{A}}$ 是到非凸流形 $\mathcal{A}$ 的最近点欧氏投影，满足 $\|\mathbf{Z} - P_{\mathcal{A}}(\mathbf{Z})\|_F \le \|\mathbf{Z} - \mathbf{X}\|_F\ (\forall \mathbf{X} \in \mathcal{A})$。于是每轮交替投影必然满足链式不等式：

$$
\left\|\mathbf{Z}^{(k+1)} - P_{\mathcal{A}}(\mathbf{Z}^{(k+1)})\right\|_F \le \left\|\mathbf{Z}^{(k+1)} - P_{\mathcal{A}}(\mathbf{Z}^{(k)})\right\|_F = \left\|P_{\mathcal{C}}(P_{\mathcal{A}}(\mathbf{Z}^{(k)})) - P_{\mathcal{A}}(\mathbf{Z}^{(k)})\right\|_F \le \left\|\mathbf{Z}^{(k)} - P_{\mathcal{A}}(\mathbf{Z}^{(k)})\right\|_F
$$

这就从几何上保证了经典 GLA 目标函数严格单调非增；而 FGLA 因引入非单调动量外推项 $\alpha_{\mathrm{mom}} \in (0, 1)$，可能出现局部震荡，工程中通常取 $\alpha_{\mathrm{mom}} \in [0.8, 0.99]$ 并在末步切回一次无动量投影收口。

</details>

<a name="sec-17-4-2"></a>

### 17.4.2 神经声码器棋盘伪影、因果流式对比与零咔哒环形缓冲

把低帧率特征（如 `12.5 Hz` 或 `50 Hz`）上采样到 `24 kHz` 连续声波，现代神经声码器分化为两条主流技术路线：**时域转置卷积上采样**（`HiFi-GAN` `arXiv:2010.05646`、`BigVGAN` `arXiv:2206.04658`、`Code2Wav`）与**频域复谱预测 + iSTFT**（`Vocos` `arXiv:2306.00814`、`HiFTNet`）。

时域转置卷积有一个极易引入高频电子嗡鸣的经典几何缺陷——**棋盘伪影（Checkerboard Artifact）**。把核宽为 $K$、步幅为 $S$ 的一维转置卷积想象成拿一把宽 $K$ 格的橡皮印章，每步向右移动 $S$ 格连续盖章：只有当步幅 $S$ 整除核宽 $K$（$S \mid K$）时，内部每个输出采样点被印章盖到的重数才处处齐平；一旦不整除，相邻采样点的重叠次数就会一厚一薄交替锯齿跳变，在频率 $f_s / S$ 及其谐波处注入清晰机械嗡声：

$$
m[n] = \sum_{t=0}^{N_{\mathrm{in}}-1} \mathbb{I}\!\left(tS \le n < tS + K\right), \qquad
K = qS + r\ (0 \le r < S) \implies \text{uniform overlap} \iff S \mid K \tag{17-12}
$$

式中 $m[n]$ 为输出位置 $n$ 被卷积核覆盖的重数，$N_{\mathrm{in}}$ 为输入帧数，$q, r$ 为带余除法商与余数。**10 秒纯整数心算**：取步幅 $S = 2$ 观察内部输出点 `n = 4, 5, 6, 7, 8`——核宽 $K = 5$（余数 `1`）时，五点覆盖重数依次为 **`3, 2, 3, 2, 3`** 呈锯齿抖动；把核宽改为 $K = 4$（$2 \mid 4$）后，五点覆盖重数处处齐平为 **`2, 2, 2, 2, 2`**，棋盘伪影彻底归零。`BigVGAN` 进一步结合抗混叠升采滤波与单调递增的周期 **Snake 激活** $f_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x)$（导数 $1 + \sin(2\alpha x) \ge 0$）强力拟合语音谐波；而 `Vocos` 则直接用 ConvNeXt 主干预测对数幅度与单位圆相位坐标 $(\cos\hat{\phi}, \sin\hat{\phi})$，再走固定 iSTFT 一步还原波形，从架构上彻底绕开了转置卷积上采样。

![图 17-15：转置卷积印章重叠棋盘伪影（K=5, S=2 锯齿 vs K=4, S=2 齐平）与 Vocos 频域 iSTFT 路线对照](../figures/svg/svg_ch03_checkerboard_istft.svg)

*图 17-15 对照了转置卷积不整除步幅引发的锯齿叠盖与 Vocos 频域复谱直出路线。*

除了单帧怎么画波形，流式播报还面临另一重拓扑分叉：上游只吐语义 Token 时，需要**两阶段滑窗 DiT / 流匹配**先攒齐当前块与未来前瞻块再跑多步 ODE 雕出梅尔谱；而 **`Code2Wav`（Qwen3-TTS-12Hz）** 等单步因果直解路线把精细声学信息前置进 16 层码本，收到第 1 帧编号即以总倍率 $U = (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920$ 零前瞻直出 `24 kHz` 波形（见图 17-16）。

![图 17-16：两阶段滑窗 DiT 流匹配 Detokenizer 与零前瞻单步因果直解 Code2Wav 路线对比](../figures/fig100_concept_code2wav_vs_dit.png)

*图 17-16 展示流式声码端的核心延迟分水岭：两阶段滑窗 DiT 须等待前瞻块并串联多步 ODE，而单步因果 Code2Wav 零前瞻直出波形。*

最后是线上最容易被听出来的工程细节：**如何实现“零咔哒”流式拼接？** 如果把一个训练好的声码器按块切开、每块独立零填充送入推理再直接首尾相接，相邻两块在接缝处的波形幅度与斜率就会出现垂直断崖，耳朵里每隔几十到一百多毫秒就会响起节拍器般的“哒、哒”爆音（实跑 `toy02_rvq_metal.py --verify` 证实，`160 ms` 硬切拼接的接缝跳变幅值是平滑窗处理的 **`5.72×`**）。生产部署按声码器权重是否严格因果，提供两条标准解法：

1. **严格因果 Conv1D + 逐层环形状态缓存（零冗余最优解）**：第 $l$ 层核宽 $K_l$、空洞率 $d_l$ 的严格因果卷积只向左回看历史，因此跨块推理时只需把上一块末尾的 $C_l = (K_l - 1)d_l$ 帧原样存入环形缓存（Ring Buffer），供下一块开头无缝读取。以 $K = 3, d = 2$ 为例，计算当前帧 $t$ 需读取 `t-4, t-2, t`，跨块仅需保留 **`4` 帧**历史缓存，显存 $O(1)$、**冗余算力严格为 `0%`**，且输出与离线整段因果推理逐比特一致：

$$
\mathbf{y}_t^{(l)} = \mathbf{b}_l + \sum_{k=0}^{K_l - 1} \mathbf{W}_{l, k}\,\mathbf{x}_{t - (K_l - 1 - k)d_l}^{(l)}, \qquad
C_l = (K_l - 1)d_l \tag{17-13}
$$

式中 $\mathbf{x}_t^{(l)}, \mathbf{y}_t^{(l)}$ 为第 $l$ 层帧 $t$ 的输入输出特征，$\mathbf{W}_{l, k}$ 与 $\mathbf{b}_l$ 为卷积核权重与偏置，$C_l$ 为每层必须持久化的环形缓存长度。若采用频域 iSTFT 声码器（如流式 `Vocos`），则额外在时域保留长度为 $L_{\mathrm{tail}} = N_{\mathrm{fft}} - H$ 的重叠相加尾缓存（如 `1024 - 256 = 768` 点）。

2. **非因果权重复用 + 互补 Hann 重叠相加（Overlap-Add, OLA）**：若业务必须复用现成的非因果声码器权重，则在相邻块之间多算一段重叠区 $L_{\mathrm{ovl}}$，并用和恒等于 `1` 的互补半 Hann 窗做交叉淡化；但重叠占比 $\rho = L_{\mathrm{ovl}} / L_{\mathrm{chunk}}$ 会直接引发 $\Omega(\rho) = \rho / (1 - \rho)$ 的额外算力税：

$$
w_{\mathrm{in}}[n] = \frac{1}{2}\!\left(1 - \cos\frac{\pi (n + 0.5)}{L_{\mathrm{ovl}}}\right), \quad
w_{\mathrm{out}}[n] = 1 - w_{\mathrm{in}}[n], \quad
y_{\mathrm{seam}}[n] = w_{\mathrm{out}}[n]y_{\mathrm{prev}}[n] + w_{\mathrm{in}}[n]y_{\mathrm{next}}[n], \quad
\Omega(\rho) = \frac{\rho}{1 - \rho} \tag{17-14}
$$

式中 $w_{\mathrm{in}}, w_{\mathrm{out}}$ 分别为淡入/淡出互补窗，$y_{\mathrm{prev}}, y_{\mathrm{next}}$ 为前块尾与后块头波形，$\Omega(\rho)$ 为冗余算力倍率。心算一目了然：若每 `100 ms` 块里拿出 `50 ms` 重叠（$\rho = 50\%$），每步有效推进只剩 `50 ms`，声码器 GPU 算力直接翻倍（`+100%`）；且若两块在接缝处相位恰好反相，线性交叉淡化还会在中点出现短暂音量凹陷。因此，面向高并发流式发声，**优先训练原生严格因果声码器配环形缓存，仅在原型期或离线权重救急时使用短窗 OLA**。

![图 17-17：流式声码器分块硬切跳崖、互补 Hann OLA 与零冗余因果环形缓存对比及算力代价曲线](../figures/fig18_ch03_vocoder_streaming_ola.png)

*图 17-17 左栏直观对比了 `20 ms` 接缝处的硬切跳崖（红）、`4 ms` 互补 Hann OLA（蓝）与零误差因果环形缓存（青绿）；右栏刻画了 OLA 重叠占比达 `50%` 时冗余算力跃升至 `100%` 的代价曲线。读者可对比试听仓内 Group B 真声：硬切咔哒版 [`ch03_chunk_hard_click.wav`](../codes/chapters/ch03/audio/ch03_chunk_hard_click.wav) 与平滑 OLA 版 [`ch03_chunk_ola_smooth.wav`](../codes/chapters/ch03/audio/ch03_chunk_ola_smooth.wav)（共享增益 `0.944`，请调低音量）。*

<a name="sec-17-4-3"></a>

### 17.4.3 TTFA 首音延迟四段精确预算与六维流式 TTS 选型标尺

把全章涉及的文本起播、卫生队列、声学生成与因果声码四段拼成一条精确的延迟账本，就得到流式语音输出接口的核心工程算账式——**TTFA 四段预算方程**：

$$
T_{\mathrm{TTFA}} = \underbrace{\frac{R_{\min}}{r_{\mathrm{think}}}}_{T_{\mathrm{think}}} + \underbrace{\left(t_{\mathrm{hyg}} + t_{\mathrm{ipc}}\right)}_{T_{\mathrm{hyg}}} + \underbrace{\left(\frac{W_{\mathrm{first}}}{f_r}\cdot\mathrm{RTF}_{\mathrm{ac}} + \Delta_{\mathrm{look}}\right)}_{T_{\mathrm{ac}}} + \underbrace{t_{\mathrm{voc}}}_{T_{\mathrm{voc}}} \tag{17-15}
$$

式中四项依次对应首词攒齐 $T_{\mathrm{think}}$、卫生与跨脑通信 $T_{\mathrm{hyg}}$、首块声学与前瞻 $T_{\mathrm{ac}}$ 以及因果声码首帧 $T_{\mathrm{voc}}$；其中 $R_{\min}$ 为触发首音合成所需的最小文本 Token 数，$r_{\mathrm{think}}$ 为 Thinker 首段吐字速率，$t_{\mathrm{hyg}}$ 与 $t_{\mathrm{ipc}}$ 分别为文本卫生规整与进程队列耗时，$W_{\mathrm{first}}$ 为首块声学 Token 数，$\mathrm{RTF}_{\mathrm{ac}}$ 为声学解码实时率，$\Delta_{\mathrm{look}} = 1000\cdot(B_{\mathrm{la}} + \Delta_{\mathrm{ac}})/f_r$ 为算法前瞻与语义-声学错帧引入的等待时长，$t_{\mathrm{voc}}$ 为声码器单帧前向耗时。

**15 秒整数口算验收**：设 Thinker 稳态吐字 $r_{\mathrm{think}} = 40\ \mathrm{tok/s}$，接口采用词级起播攒齐 $R_{\min} = 4$ 个 Token（耗 `100 ms`）；卫生规整加 IPC 队列共耗 `10 ms`；下游因果 Talker 零前瞻（$\Delta_{\mathrm{look}} = 0$），首块声学计算实耗 `30 ms`；因果 `Code2Wav` 声码器吐出首帧 `24 kHz` PCM 实耗 `10 ms`。四段相加精确等于 **`150 ms`**。如果把首段规整错误地改成“等满一句 `20` 个 Token 的标点才发”，仅第一项就会瞬间暴涨至 `500 ms`，后面声码器优化到 `1 ms` 也无济于事。

![图 17-18：TTFA 首音延迟四段预算瀑布与神经声码器相位及棋盘伪影治理](../figures/svg/svg_v3_v3_02_ttfa_4stage_vocoder.svg)

*图 17-18 上方（A 区）以纯音频单并发参考账本绘制了 TTFA 四段预算瀑布（Thinker 首语义块 `72 ms` + Talker 首声学帧 `88 ms` + 声码器因果块合成 `57 ms` + Hann OLA 淡化 `17 ms`，合计 `234 ms < 300 ms` 实时红线）。它与上方采用词级极速起播与零前瞻因果直解的式 `(17-15)` `150 ms` 心算例口径互补：两者差额源自首块声学/前瞻耗时与分块拼接方式——原生严格因果声码器配环形缓存零 OLA 额外延迟，仅在复用非因果分块或端侧块尾淡化时才计入 Hann OLA 窗口开销。下方（B1/B2 区）左右对照了 Griffin-Lim 相位缺失引发的金属混响音与因果神经声码器的棋盘伪影治理。*

把四套公开口径清晰的旗舰系统拉进同一张首包拆解表（另见图 17-19），不同架构选择的物理代价一目了然：

| 旗舰系统（帧率与口径） | 块等待 / LM TTFP | 前瞻等待 | 错帧等待 | 声码器计算 | 总首包延迟 |
|---|---:|---:|---:|---:|---:|
| **`Qwen3-TTS-12Hz`**（`12.5 Hz`，0.6B 因果解码） | `93 ms`（TTFP） | `0 ms`（因果） | `0 ms` | `4 ms` | **`97 ms`**（1.7B `101 ms`） |
| **`CosyVoice 2`**（`25.0 Hz`，Chunk OT-CFM） | `40 ms`（1 帧） | `80 ms`（2-tok） | `0 ms` | `30 ms` | **`150 ms`** |
| **`Mimi + Moshi`**（`12.5 Hz`，编码端双工口径） | `80 ms`（物理采集） | `0 ms`（因果） | `80 ms`（$\Delta_{\mathrm{ac}}=1$） | `40 ms` | **`200 ms`**（算法下界 `160 ms`） |
| **`Qwen2.5-Omni`**（`50.0 Hz`，滑窗 DiT） | `480 ms`（24 帧） | `480 ms`（24 帧） | `0 ms` | `80 ms` | **`1,040 ms`**（超因果直解逾 `10×`） |

![图 17-19：因果直解与滑窗 DiT 首包延迟分解及多步扩散 NFE 与 CFG 计算放大对照](../figures/fig19_ch03_causal_vs_dit_latency.png)

*图 17-19 直观对比了零前瞻因果声码与多步滑窗 DiT 的延迟构成分歧，揭示为何全双工场景必须优先消灭前瞻块与多步迭代。*

遵循全书“四层半衰期物理隔离”铁律，本主干章不硬编码随季度翻新的商业云 TTS 价格表与瞬时榜单，而是沉淀一套 5～10 年不变的**流式语音输出六维选型标尺**（实时型号速率、开源权重许可与价格快照统一查阅 Layer 4 活体看板 [`ecosystem.html`](../site/ecosystem.html#tab-sota) 与 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)）：

1. **首音延迟地板（TTFA）**：按式 `(17-15)` 核验算法前瞻 $\Delta_{\mathrm{look}}$ 与最小攒词量 $R_{\min}$，全双工实时场景须锁定 `<= 150～200 ms`；
2. **读写起播与抗欠载能力**：确认是否支持词/Token 级增量流式喂入而非整句标点切分，并用式 `(17-1)` 校验稳态吞吐余量；
3. **词级时间戳与背压回写接口**：是否原生返回词/字级起止毫秒时间戳以支撑打断后的 `played_ms` 精准截断；
4. **中文声调、多音字与擦音保真**：在 `rb_m2` 与密集擦音干声上核查四声 $f_0$ 轮廓与 `4～8 kHz` 齿擦音，确认支持 `g2pW` 候选掩码或内联拼音覆写；
5. **硬件算力档位与因果环形拼接**：明确纯 CPU 轻量档位 vs 单卡 GPU 并发档位，核验流式输出采用因果环形缓存零咔哒拼接而非大重叠 OLA 浪费算力；
6. **四层许可与合规边界**：同步核查代码、预训练权重、参考音色克隆合规性及数据依赖协议（详查 [`HB-06 §3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3)）。

> **失效边界**：单向流式语音输出接口即使把 TTFA 压进了 `100 ms`，也只解决了“AI 自己开口有多快”。一旦用户摘下耳机打开外放，或者在 AI 播音途中轻声附和“嗯嗯”或突然插话改口，单向接口瞬间就会撞上声学回声自打断、公网丢包冻结与话权冲突三堵高墙——这正是下一章 [第 18 章](18_full-duplex-16step-webrtc-svad.md) 要用 16 步逐毫秒主链彻底拆解的战场。

---

<a name="sec-17-5"></a>

## 17.5 本章自检与核心习题

> **独立题解隔离说明**：以下仅呈现 Layer 1 核心题干与核验入口，完整解析、参考实现与非循环数值断言归口独立习题卷（`exercises/ex17_pluggable-speech-output-codecs.md`，按《卷七》独立习题册同步发布；亦可运行 `.venv/bin/python scripts/omni_lab.py` 对应命令核验内核），以保住独立思考空间。

<div id="q-e17-01"></div>

1. **`E17-01`（Thinker–Talker 解耦与读写交错吞吐边界）**：依据 `§17.1.1` 与式 `(17-1)`，说明为何将多码本声学拟合梯度直接反向传播进语言主干会触发 `VoiceBench` 上的语音税；若流式输出采用 `R:W = 5:15` 交错协议驱动 `25 Hz` 声学序列，计算 Thinker 不断流的最低稳态吐字速率 $r_{\mathrm{think}}$，并分析当后端拥塞跌破该阈值时的听觉表现。

<div id="q-e17-02"></div>

2. **`E17-02`（双流卫生屏蔽与 `g2pW` 候选掩码手算）**：设某步原始文本分布中，禁用排版符 `**`、`#`、`` ` `` 共占 `50%` 概率，合法词“方案”占 `30%`、“路线”占 `20%`。依据式 `(17-2)` 手算屏蔽后的重归一化分布并验证相对比例不变性；再结合式 `(17-3)` 解释为什么不能在同时承载 JSON 工具调用的单一文本流上直接封禁 `{}`。

<div id="q-e17-03"></div>

3. **`E17-03`（MR-STFT 对数幅度放大量化心算）**：仿照 `§17.2.1`，设真实两频点幅度谱为 `[20, 2]`，重建谱高频擦音完全衰减为 `[20, 0.5]`（忽略 $\varepsilon$）。分别手算线性谱收敛项 $\mathcal{L}_{\mathrm{sc}}$ 与对数幅度 $L_1$ 项 $\mathcal{L}_{\mathrm{mag}}$，定量说明为何低码率编解码器必须把二者捆绑使用。

<div id="q-e17-04"></div>

4. **`E17-04`（VQ-STE 前反向手算与 EMA 死码复活）**：给定 1 帧 2 维编码输出 $\mathbf{z}_e = [5, 1]$、码本 $\mathbf{e}_0 = [3, 1]$ 与 $\mathbf{e}_1 = [20, 20]$，取 $\beta_{\mathrm{cmt}} = 0.25$、上游梯度 $\partial \mathcal{L}_{\mathrm{rec}} / \partial \mathbf{z}_q = [0.2, -0.4]$。依据式 `(17-5)`–`(17-6)` 手算 $\mathbf{z}_q^{\mathrm{STE}}$、$\mathcal{L}_{\mathrm{cb}}$、$\mathcal{L}_{\mathrm{cmt}}$、$\partial \mathcal{L} / \partial \mathbf{z}_e$ 以及 $\mathbf{e}_0, \mathbf{e}_1$ 各自梯度，并用 `g24_vq_ste_ema_fsq.py::vq_ste_forward_backward` 与 `vq_ema_update_with_revival` 核验死码复活机制。

<div id="q-e17-05"></div>

5. **`E17-05`（FSQ 奇偶级数映射与混合进制双射）**：对 `L = [5, 3]` 与中心格坐标 `q = [1, 0]` 复算 `ID = 10` 的编码与反解过程；再以偶数级 `L = [4, 4]` 为例，手算比较“直接对 $h_j\tanh(z_j)$ 取整”与式 `(17-9)`“先加半宽 $h_j$ 再取整”各自能覆盖的不同 ID 个数，并用 `g24_vq_ste_ema_fsq.py::fsq_quantize` 核验。

<div id="q-e17-06"></div>

6. **`E17-06`（`6.25 Hz` 悬崖纠偏与 `Mimi` 配置参数核算）**：结合 `arXiv:2606.16969` 说明为何按固定秒数切训练样本会在 `3.125 Hz` 引发重建塌陷，以及流式全双工为何仍受限于式 `(17-10)` 的物理攒帧下界；依据标本 `#08`（`08_kyutai_mimi_config.json`）重新验算 `Mimi` 从 `24 kHz` 到 `12.5 Hz` 的总下采样倍数、位于 `25 Hz` 侧的 8 层 Transformer `sliding_window = 250` 对应的真实历史秒数（`250 / 25 = 10.0 s`，说明为何不是 `20.0 s`）与 8 码本比特率。

<div id="q-e17-07"></div>

7. **`E17-07`（Griffin-Lim 3-4-5 复投影与棋盘伪影条件）**：给定目标幅度 $A = 10$ 与当前复谱 $Z = 3.0 + 4.0\mathrm{j}$，按式 `(17-11)` 手算投影输出并用 `g25_griffin_lim_phase.py::project_magnitude` 核验；再对步幅 $S = 4$ 的转置卷积分别检查核宽 $K = 7$ 与 $K = 8$ 在内部输出点 `n = 8..15` 的覆盖重数 $m[n]$，验证式 `(17-12)` 的整除消噪判据。

<div id="q-e17-08"></div>

8. **`E17-08`（因果环形缓存 vs OLA 算力税与 TTFA 预算拆解）**：某 4 层严格因果声码器各层卷积参数为 $K_l = 3$、空洞率 $d_l \in \{1, 2, 4, 8\}$，按式 `(17-13)` 计算总环形缓存帧数；若改用非因果声码器配合 `40%` 重叠率的互补 Hann OLA，按式 `(17-14)` 计算冗余算力倍率；最后用式 `(17-15)` 为一条目标 `TTFA <= 140 ms` 的线上语音接口分配四段预算。

<div id="cap-17"></div>

- **系统设计大题 `CAP-17`（面向中文智能客服的可插拔低延迟流式语音输出子系统设计）**：某企业已部署强推理中文全模态 Thinker（支持 RAG、工单 JSON 函数调用与 Markdown 屏幕展示），现需在其下游挂载一套可插拔流式语音输出子系统，硬约束为：① Thinker 文本与工具推理零退化；② `TTFA <= 150 ms`；③ 杜绝朗读 Markdown 符号与中文金融/地名多音字误读；④ 播报被用户中途打断时，合成算力浪费不超过 `1.5 s` 且能回写精确已播字偏移。请基于本章协议、算法与标本参数，给出完整的端到端接口架构、编解码与声码器选型理由、双流卫生与背压状态机设计，以及上线前包含 `rb_m1 / rb_m2` 听辨与四声 $f_0$ 探针的验收清单。

---

## 延伸阅读与核心文献

1. **语音税诊断与 Thinker–Talker 解耦接口**：Chen, Y. et al. (2024), *VoiceBench: Benchmarking LLM-Based Voice Assistants* (`arXiv:2410.17196`); Ao, J. et al. (2024), *SD-Eval* (`arXiv:2406.13340`); Yan, R. et al. (2025), *URO-Bench* (`arXiv:2502.17810`); Xu, J. et al. (2025), *Qwen2.5-Omni Technical Report* (`arXiv:2503.20215`); Xu, J. et al. (2025), *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); Fang, Q. et al. (2025), *LLaMA-Omni2* (`arXiv:2505.02625`); Zeghidour, N. et al. (2025), *Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling* (`arXiv:2509.08753`); *VERA* (`arXiv:2509.26542`); *WavBench* (`arXiv:2602.12135`).
2. **离散量化与神经音频编解码器四代演进**：van den Oord, A. et al. (2017), *Neural Discrete Representation Learning (VQ-VAE)* (`arXiv:1711.00937`); Zeghidour, N. et al. (2021), *SoundStream* (`arXiv:2107.03312`); Défossez, A. et al. (2022), *EnCodec* (`arXiv:2210.13438`); Kumar, R. et al. (2023), *DAC* (`arXiv:2306.06546`); Zhang, X. et al. (2023), *SpeechTokenizer* (`arXiv:2308.16692`); Mentzer, F. et al. (2023), *Finite Scalar Quantization (FSQ)* (`arXiv:2309.15505`); Défossez, A. et al. (2024), *Moshi / Mimi* (`arXiv:2410.00037`); Zhu, Y. et al. (2024), *SimVQ* (`arXiv:2411.02038`); Fifty, C. et al. (2024), *Rotation Trick* (`arXiv:2410.06424`); Li, J. et al. (2025), *DualCodec* (`arXiv:2505.13000`); Della Libera, L. et al. (2025), *FocalCodec / FocalCodec-Stream* (`arXiv:2502.04465`, `arXiv:2509.16195`); *X-Codec 2.0* (`arXiv:2601.20185`); *Qwen3-TTS Technical Report* (`arXiv:2601.15621`); *MOSS-Audio-Tokenizer* (`arXiv:2602.10934`); *Probing Low Frame Rate Degradation in Neural Audio Codecs* (`arXiv:2606.16969`); *ZipCodec* (`arXiv:2609.11642`); *Kanade* (`arXiv:2602.00594`).
3. **流式声码器与前 TTS 文本卫生**：Kong, J. et al. (2020), *HiFi-GAN* (`arXiv:2010.05646`); Lee, S.-g. et al. (2022), *BigVGAN* (`arXiv:2206.04658`); Siuzdak, H. (2023), *Vocos* (`arXiv:2306.00814`); Chen, Y.-C. et al. (2022), *g2pW* (`arXiv:2203.10430`); Du, Z. et al. (2024–2025), *CosyVoice 2 / 3* (`arXiv:2412.10117`, `arXiv:2505.17589`); *PolyNorm* (`arXiv:2511.03080`); *Ready to Speak* (`arXiv:2609.01246`); Perraudin, N. et al. (2013), *A Fast Griffin-Lim Algorithm* (IEEE WASPAA 2013).
