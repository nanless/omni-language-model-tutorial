# 第 13 章 数据集、定量榜单、评测红线与系统选型验收

🌐 **简体中文** ｜ [English](../chapters_en/13_evaluation-benchmarks-selection.md)

> **前置门槛与双轨阅读指引**：本章属于 **关卡 1A + 2b（Gate 1A+2b）**，默认读者已了解第 0 章的基础概率、线性代数与信息论概念，并熟悉第 3～12 章（含[第 10a 章](10a_data-engineering-and-multimodal-pretraining.md)数据工程与全模态预训练）的核心流程。本章集中呈现全书 **25 章 + 8 册手册** 体系中关于**评测数据污染审计、七大定量榜单、四条评测红线、247 仓四层许可审计与帕累托选型验收**的核心原理与验收框架。正文采用双轨编排：**§13.1～§13.6** 为工程必修主干，首遍阅读可跳过标有 [★★ 进阶选读] 的 **§13.7**（Bradley-Terry 极大似然置信区间、代理指标校准曲线与非半正定 FAD 计算）。全部纯 NumPy 零 GPU 验证代码位于 [`chapter13_experiments.py`](../codes/chapters/ch13/chapter13_experiments.py)，日期戳隔离的 2026 年 12 月七大榜单与商业价格快照归档于 [`2026-12.json`](../reports/snapshots/2026-12.json)。

在前十三章里（含第 10a 章数据工程），我们依次拆解了听觉前端、神经编解码器、全模态主干、语音识别与合成、通用音频推理、全双工对话、多模态预训练与强化学习以及流式推理部署。当工程团队真正要把一套语音或全模态系统推向生产时，最棘手的问题往往不再是“能否跑通一次演示”，而是三个更为冷峻的现实追问：如何审计评测数据污染与分片泄漏、如何辨别真伪难分的榜单分数、以及怎样在延迟、成本、精度与法律合规的四重硬约束下做出经得起复盘的选型决策。

在语音与音频人工智能领域，失真的评测比没有评测更具误导性。一份忽略文本归一化口径的词错率表格，能凭空抹掉数个百分点的真实格式错误；一段跨听测面板拼凑的绝对平均意见分（MOS），可能仅仅反映听评员的参考锚点漂移；一款在公开仓库标着宽松代码许可的零样本合成模型，其预训练权重可能因训练语料条款而无法合法用于商业产品。

本章沿着“数据审计 → 评测红线 → 指标数学 → 七大同口径榜单 → 四层许可 → 帕累托选型 → 统计进阶”七步主线展开。读完本章后，读者不仅能够读懂 2026 年底主流语音与全模态榜单背后的协议细节，更能直接使用一套可复算、可审计、可证伪的验收框架，为真实业务筛选出处于帕累托前沿且合规无虞的技术栈。

---

<a name="sec-13-1"></a>

## 13.1 评测数据污染审计、分片防漏与双轨试听策略

<a name="sec-13-1-1"></a>

### 13.1.1 评测数据污染、分片泄漏与跨语料溯源审计

2024 至 2026 年底，语音与全模态模型已全面转向百万小时级野生多语网络音频、双通道真实全双工对话与多跳声学推理语料。大规模训练语料的清洗漏斗、去重算法与四模态预训练配比统一归口于[**第 10a 章**](10a_data-engineering-and-multimodal-pretraining.md)，88 项单行单实体的权威语料完整参数、规模与访问边界则完整归档于 Layer-2 研究手册 [**`HB-06 §1A`**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。本节不再重复罗列原始训练语料清单，而是聚焦评测工程最容易忽视的**五大污染与泄漏风险面**：

| 审计维度 | 高发污染 / 漂移机理 | 代表受影响语料与基准 | 强制防漏与审计对策 |
|---|---|---|---|
| **1. TTS 重配文本污染** | 直接用 TTS 将 MMLU、TriviaQA、BBH、AlpacaEval 等纯文本集转语音，使大语言模型凭文本预训练记忆刷高“音频分” | `VoiceBench`、`OpenAudioBench`、`Big-Bench Audio`、`VoxEval` | 同步执行纯文本输入 vs. 原生音频输入消融，核验是否存在“盲听高分”现象 |
| **2. 公开训练/测试集重叠** | 经典评测集内嵌于大规模爬虫或开放聚合语料，未做声学去重会直接污染 Open ASR 8 集或克隆测试集 | `LibriSpeech`、`VoxPopuli`、`GigaSpeech`、`AMI` 混入 `YODAS v3`（`2609.29448`，110 万+ h / 48 kHz CC-BY-3.0）、`Granary`（`2505.13404`）与 `Common Voice`（`1912.06670`，v25.0 达 290→300+ 语种 CC0） | 训练入库前按[第 10a 章](10a_data-engineering-and-multimodal-pretraining.md)强制运行 MinHash 离散 token 去重与声学指纹碰撞排查 |
| **3. 外链失效与存活漂移** | 依赖外部视频链接的语料随时间自然衰减 15%～25%+，不同年份下载到的有效测试子集早已失配 | `AudioSet`、`AudioCaps`（仅存约 46k）、`VGGSound`、`WorldSense`、`VoxConverse` | 跨论文对比时须披露实际存活样本数 $N$，并在同一本地冻结快照上重跑基线 |
| **4. 复合分片与非商用传染** | 同一仓库混装宽松分片与非商用/SA 分片，整库一键加载会在无意间触发权重遗传传染 | `Emilia-YODAS`（`2501.15907`，CC-BY-4.0）vs. 原版 `Emilia`（`2407.05361`）/ `Emilia2`（`2611.13614`，229k h，CC-BY-NC）；`The People's Speech`（`2111.09344`，CC-BY + CC-BY-SA）；`WavCaps`（`2303.17395`，BBC SFX NC）；`LibriMix` 含噪 WHAM! NC；`AudioSkills-XL`（OneWay NC）；`SynParaSpeech`（`2509.14946`）vs. `NonSpeech7k` | 在数据编目阶段按分片粒度强制声明许可白名单；严格隔离 `Emilia-YODAS`、`DuplexChat`（`2607.04941`，415k h CC-BY-4.0）等商用洁净分片与门控/NC 语料（`Seamless Interaction` `2506.22554`、`CANDOR`、`Fisher`） |
| **5. 声学域与群体盲区** | 仅用棚录朗读或健康成人英语评测，完全掩盖真实噪声、打断重叠、方言口音、病理构音与跨物种域偏移 | `LibriSpeech test-clean`、`LJSpeech` vs. `SAP`（415 h / 524 人 / 5 类构音障碍）、`URGENT24`、`HumDial-FDBench`、`BirdSet` | 强制采用“洁净基线 + 真实野生/含噪/口音分片”双轨评测，淘汰已饱和单一测试集 |

上述五维审计直接服务于上线评审：在对比任何模型分数之前，先确认训练端已完成[第 10a 章](10a_data-engineering-and-multimodal-pretraining.md)的声学指纹防泄漏，并在 [`HB-06 §1A`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 核查所涉全部语料的真实分片许可。

<a name="sec-13-1-2"></a>

### 13.1.2 102 段交付合成 WAV 与 16 段规划真实短语音锚点的双轨试听策略

本教程的零 GPU 代码仓库面向本地离线可复现设计，仓库现已随书交付 **102 段纯 NumPy 确定性合成 WAV**，并配套制定了 **16 段规划真实人声短语音锚点规范**，两条互补听觉资产线的许可登记与核验规则统一记录在 [`THIRD_PARTY.md`](../codes/chapters/ch00/THIRD_PARTY.md)。

合成音频线的优势在于**完全确定、字节级可复现且机制解耦**。我们在全书各实验章节中通过精确控制谐波、共振峰、相位截断、量化噪声或回声延迟，让读者用耳朵直接听见混叠、高频擦音损失、块边界爆音与全双工打断抢话的物理成因；同一组对比音频严格共用显式导出增益，避免逐文件峰值归一化掩盖响度与失真差异。

然而，纯数学合成信号无法覆盖真实人类声道的微细抖动、自然呼吸停顿、地域口音以及复杂汉英混读时的协同发音，因此不能单独作为感知自然度的终极参考。为此，仓库制定了**16 段规划真实短语音锚点规范**：每段锚点严格控制在 2～4 秒，只从许可清晰且允许再分发的 **CC0 或 CC-BY-4.0** 公开语料中裁取，涵盖男女多音色、清浊高频擦音（`/s/`、`/sh/`）、普通话四声变调、中英代码转换、自然笑声/叹气副语言以及轻度真实环境底噪。

在工程治理上，引入这 16 段真实锚点遵循三条透明原则：第一，绝不虚构或外链失效的第三方下载网址；第二，每一段入仓锚点都须在 [`THIRD_PARTY.md`](../codes/chapters/ch00/THIRD_PARTY.md) 中同步登记原始公开文件出处、裁剪起止秒数、校验摘要与完整原作者署名，并严格保留其原许可而不重新许可；第三，在发布验收与人工抽检时，将真实锚点与合成探针配对盲听，确保模型既不违背信号物理规律，也在真实人声上无金属感或韵律塌缩。

---

<a name="sec-13-2"></a>

## 13.2 四条音频评测红线与八要素性能报告口径

<a name="sec-13-2-1"></a>

### 13.2.1 八要素同口径性能报告协议

为什么两篇同样宣称在“LibriSpeech 上测得 2.4% WER”或“在 MMAU 上拿到 72%”的论文，把它们的数字放进同一张对比表里往往毫无意义？根源在于缺失上下文口径。为了把不可比的数字泡沫挤干，本教程约定：凡正文、技术报告或上线评审单中给出任何定量指标，都须齐备以下**八要素**：

1. **数据集与精确划分**：写明语料版本与切分，例如 LibriSpeech `test-clean` 共 2,620 句，MMAU 原始 `test-mini` 与修订版 `v05.15.25` 不可混用。
2. **声学与任务条件**：注明零样本或微调、干净近讲或远场混响、纯音频或音视频联合、直接解码或开启思维链（`+Think`）。
3. **算法与因果配置**：写清精确 checkpoint、参数量、量化器层数 $Q$、码本大小 $V$、帧率（Hz）、码率（kbps）与前瞻帧数。
4. **指标精确定义与优劣方向**：明确是 `PESQ-WB` 还是 `PESQ-NB`、是 `SIM-o` 还是 `SIM-r`、文本归一化器版本、以及越高越好（$\uparrow$）或越低越好（$\downarrow$）。
5. **同条件基线**：提供人类/真值上限、随机下限或同一评测脚本下重跑的经典基线（如 Whisper-large-v3 或级联基线）。
6. **统计聚合与置信度**：注明微平均还是宏平均、样本量 $N$、随机种子或 95% 置信区间（CI），避免拿单次抖动当显著提升。
7. **硬件与延迟语境**：标明推理硬件型号（GPU SKU 或手机芯片）、并发路数 $C$、首包延迟（TTFA）与实时率（RTF / RTFx）。
8. **一手出处**：精确到论文 arXiv 编号与具体表格号、官方模型卡或带日期戳的公开榜单快照。

<a name="sec-13-2-2"></a>

### 13.2.2 四条不可妥协的音频评测红线

在八要素口径之上，音频与语音系统的物理特性和人类听觉心理决定了四条不可逾越的评测红线。

![图128 四条音频评测红线与八要素同口径报告协议概念图](../figures/fig128_concept_four_eval_redlines.png)

读图 128 时，请将四条红线视为上线前的四道串联闸门——只要任意一道闸门失守，即便其他榜单分数再漂亮，线上听感或交互体验依然可能溃败。

**红线一：不可跨听测面板直接比较绝对 MOS 分**。依据 ITU-T P.800 / P.808 绝对等级评分（ACR，1～5 分），人类听评员的打分并非固定标尺，而是强烈的**上下文相对锚定行为**（范围均衡化偏置，Range-Equalizing Bias）。当同一套待测语音合成系统被放进一组较差基线中盲听时，听评员会把它推向接近 4 分；若将完全相同的音频放进一组接近真人录音的高质量面板里，听评员会把它压低至 3 分左右。

在实验 `E13-05` 中，我们将真实质量为 3.6 的同一系统同时放入低质量面板与高质量面板（各 30 名听评员），其绝对 MOS 分别录得 **`3.818`** 与 **`2.989`**，仅因面板组合不同就凭空产生 **`+0.830` 分**的虚假落差。相比之下，在同一面板内执行并排对比平均意见分（CMOS，$-3$～$+3$）或带隐藏参考与低通锚点的 **MUSHRA**（ITU-R BS.1534，0～100 连续标尺，自动剔除未能识别隐藏参考的无效评委），能把配对 95% 置信区间半宽收紧至 **`0.091`**，稳健复原真实排位。

**红线二：代理指标与 Audio-LLM 裁判不等同于真人盲听**。无参考神经 MOS 预测器（如 UTMOS）、分布距离（如 VGGish-FAD）、说话人相似度以及多模态大模型裁判，各自都存在系统性失真区：

- **UTMOS 天花板压缩**：当语音合成质量逼近真人（MOS $> 4.1$）时，UTMOS 倾向奖励过度平滑、语调平淡的合成声音，反而惩罚带有自然气声、笑声或强韵律起伏的真人参考（`E13-15` 将展示前 4 名高质量系统的 UTMOS 秩相关性可反转为 `-1.0`）。
- **VGGish-FAD 高频失聪与小样本正偏**：传统 FAD 依赖 16 kHz 单声道 VGGish 编码器，对 8 kHz 以上高频（齿音、镲片空气感）完全盲区；且样本数 $N$ 偏小时存在显著正偏（须改用 `fadtk` 的 CLAP/EnCodec 特征与 $\mathrm{FAD}_\infty$ 外推）。
- **`SIM-o` 与 `SIM-r` 不可混用**：将生成语音与经过自身编解码器重合成的提示音比较（`SIM-r`），会把编解码器的失真染色误算成“说话人相似”，导致高失真编解码器反而击败高保真编解码器（详见 §13.3.3 与 `E13-06`）。
- **Audio-LLM 裁判的声学盲区与顺序偏置**：2025～2026 年多项审计研究——包括 **DEAF**（`arXiv:2603.18048`）、**AudioJudge**（`arXiv:2507.12705`）、NAVER Cloud 发布的 **ParaPairAudioBench**（`arXiv:2606.24648`，Jeon 等人，5,175 对副语言成对音频，涵盖风格、语速、重音、年龄与性别）与 **LALM-as-a-Judge**（`arXiv:2602.04796`）——共同证实：当语调情绪或背景声与文字转写发生冲突时，音频大模型裁判往往被文字语义劫持（`E13-07` 中文本劫持率达 **`84.0%`**）；在成对 A/B 评测中存在显著首位偏好，交换顺序 `(A, B)` 与 `(B, A)` 后翻转率可达 **`52.0%`**。工程上必须拆分语义、声学与时序三轴独立打分，执行双顺序互换一致性校验，并在 100～200 条真人锚点集上核对秩相关性。

**红线三：严格区分 `streaming`、`strictly causal` 与实测实时**。许多模型宣称支持“流式推理”，实际却在编码器或声码器里藏了数帧甚至数百毫秒的**未来前瞻（Lookahead）**，属于分块流式而非严格因果（前瞻帧数为 0）。更隐蔽的口径陷阱发生在实时率（Real-Time Factor，RTF）的分母选择上。

设流式滑窗处理的感受野窗长为 $D_{\mathrm{win}}$、每次前进的新增音频帧移时长为 $D_{\mathrm{hop}}$（沿用附录 A 式 `(19-5)` 与第 12 章的流式时延符号，避免与熵 $H$ 或排队等待时间 $W$ 混淆）、单次前向耗时为 $T_{\mathrm{compute}}$，则按**新增音频帧移时长**归一化的真实实时率应为：

$$
\mathrm{RTF}_{\mathrm{hop}} = \frac{T_{\mathrm{compute}}}{D_{\mathrm{hop}}}, \qquad
\mathrm{RTFx}_{\mathrm{hop}} = \frac{1}{\mathrm{RTF}_{\mathrm{hop}}}
\tag{13-1}
$$

若误将窗长 $D_{\mathrm{win}}$ 当作分母，计算出的虚假实时率 $\mathrm{RTF}_{\mathrm{win}} = T_{\mathrm{compute}} / D_{\mathrm{win}}$ 会被人为缩小 $D_{\mathrm{win}} / D_{\mathrm{hop}}$ 倍。在实验 `E13-09` 中，一段帧移 $D_{\mathrm{hop}} = 80\ \mathrm{ms}$、窗长 $D_{\mathrm{win}} = 320\ \mathrm{ms}$、前瞻 2 帧的非严格因果模型（算法延迟 $240\ \mathrm{ms}$）在 6 路并发下有效耗时升至 $91.0\ \mathrm{ms}$。

此时该模型真实 $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{1.1375} > 1$（必然发生播放卡顿），但按窗长误算的 $\mathrm{RTF}_{\mathrm{win}}$ 仅为 `0.2844`，造成极具欺骗性的“虚假达标”。相比之下，Meta **T-Mimi**（`arXiv:2601.20094`）在手机端解码 80 ms 严格因果块仅耗 4.4 ms，真实 $\mathrm{RTF}_{\mathrm{hop}} = \mathbf{0.055}$，这才是站得住脚的实测实时。

**红线四：伪影探针强制放行**。面向语音增强、模型量化或超低码率编解码的评测，只看词错率或翻译分极易漏掉灾难性的听觉退化（详见第 12 章 §12.3.2 与 §12.3.4）。Geng 等人（`arXiv:2609.26823`）对 Qwen2-Audio 实施混合精度后训练量化时发现，6-bit 量化令 FLEURS 语音翻译反升 `+2.36 chrF`，而同模型在 RAVDESS 说话人无关情感识别上已显著暴跌 **`-3.91 pp`**（$p = 0.0148$），4-bit 更是骤降约 **`-10 pp`**。

类似现象也出现在编解码与声调语言中：Meta T-Mimi（`arXiv:2601.20094`）证实全 4-bit 量化令 PESQ 从 `3.21` 骤降至 `2.32`，唯有将贴近波形输出端的末两层与线性头保留 FP32 方能保住 `3.16`；Osakuade 与 King（`arXiv:2604.07467`）证明离散 k-means 语音单元会系统性剥离普通话与约鲁巴语的声调信息。因此，任何前端降噪、压缩或量化改动在放行前，都必须同步通过**副语言情感、声调基频轮廓与 4～8 kHz 高频擦音**三类伪影探针核查。

---

<a name="sec-13-3"></a>

## 13.3 客观指标数学内核、WER 归一化陷阱与相似度失真剖析

<a name="sec-13-3-1"></a>

### 13.3.1 五步法推导：最小编辑距离 WER / CER / MER 与多说话人 cpWER

**第一步：信息论与对齐直觉**。衡量机器转写与人工真值有多接近，不能只做逐位字符比对——只要机器漏掉开头一个词，后面整句就会错位成全错。最小编辑距离（Levenshtein Distance）把序列比对转化为寻找最少修改步数的动态规划路径，将一切差异精确拆解为替换、删除与插入三类原子错误，再除以参考序列长度得到可跨句比较的错误率。

**第二步：极小手算玩具例**（严格对应实验 `E13-01`）。设参考句（8 词）与识别假设句（8 词）分别为：

- 参考序列 $R$：`["we", "test", "clean", "speech", "models", "on", "real", "data"]`（长度 $N = 8$）；
- 假设序列 $H$：`["we", "build", "clean", "speech", "on", "real", "audio", "data"]`（长度 $M = 8$）。

逐段对齐可见：`"we"`、`"clean"`、`"speech"`、`"on"`、`"real"`、`"data"` 共 6 词精确匹配（$N_C = 6$）；`"test"` 误识为 `"build"` 计 1 次替换（$N_S = 1$）；`"models"` 被漏识计 1 次删除（$N_D = 1$）；`"audio"` 为多识词计 1 次插入（$N_I = 1$）。由于每一处错误之间都由两个以上匹配词隔开，该最优对齐路径严格唯一，总编辑步数为 $1 + 1 + 1 = 3$，从而词错率：

$$
\mathrm{WER} = \frac{N_S + N_D + N_I}{N} = \frac{1 + 1 + 1}{8} = 0.3750 \quad (37.50\%)
\tag{13-2}
$$

**第三步：零跳步推导与多说话人扩展**。遵循全书全局符号规范 `N6`（以 $N_D$ 表示删除数，与第 3 章判别器 $\mathcal{D}_\phi$ 严格区分），记参考 token 序列 $R = (r_1, \dots, r_N)$、假设 token 序列 $H = (h_1, \dots, h_M)$。定义前缀最小编辑代价表 $D(i, j)$ 表示将前 $i$ 个参考 token 改写为前 $j$ 个假设 token 所需的最少操作次数。初始化边界条件 $D(i, 0) = i$（连续 $i$ 次删除）与 $D(0, j) = j$（连续 $j$ 次插入），对任意 $1 \le i \le N$、$1 \le j \le M$ 递推：

$$
D(i, j) = \min\!\Big\{
D(i-1, j-1) + \mathbb{I}[r_i \neq h_j],\;
D(i-1, j) + 1,\;
D(i, j-1) + 1
\Big\}
\tag{13-3}
$$

从终点 $(N, M)$ 沿取到最小值的转移分支回溯至 $(0, 0)$，分别统计对角匹配步数 $N_C$、对角失配替换步数 $N_S$、纵向删除步数 $N_D$ 与横向插入步数 $N_I$。由于参考序列的每一个 token 要么被匹配、要么被替换、要么被删除，而假设序列的每一个 token 要么匹配、要么替换、要么属于插入，必然满足两条严格守恒律：

$$
N_C + N_S + N_D = N, \qquad
N_C + N_S + N_I = M, \qquad
\mathrm{WER} = \frac{N_S + N_D + N_I}{N_C + N_S + N_D}
\tag{13-4}
$$

将 token 粒度替换为单个字符即可得到**字错率（CER）**，它是汉语、日语、泰语等无空格分词文字的必选口径。例如在 `E13-01` 中，参考 `"今天天气非常好"` 与假设 `"今天气非常的好"` 共有 $N = 7$ 字，漏 `"天"`、插 `"的"`，精确 $\mathrm{CER} = 2/7 = 0.2857$。

针对中英混读（Code-Switching）语音，则采用**混合错误率（MER）**：汉字逐字切分、英文与数字串按词切分，防止一个 7 字母英文词的替换被 CER 放大成 6 次字符惩罚，同时防止整段中文在空格分词 WER 下被黏成单个巨型 token。

在多说话人会议转写中，由于聚类得到的说话人编号（`spk_0`, `spk_1`）与真实人名（`spk_A`, `spk_B`）不存在固定对应，直接逐轨算 WER 会因标签互换而崩溃。标准会议工具包 **MeetEval** 定义了**拼接最小置换词错率（cpWER）**：先将每位说话人的所有语段按时间顺序拼接为单条序列 $R_s$ 与 $H_s$（不足 $K$ 人的通道补空串），再遍历全部 $K!$ 种一一映射 $\pi \in \mathfrak{S}_K$ 寻优：

$$
\mathrm{cpWER} = \frac{\min_{\pi \in \mathfrak{S}_K} \sum_{s=1}^{K} \mathrm{Edit}\!\left(R_s,\, H_{\pi(s)}\right)}{\sum_{s=1}^{K} |R_s|}
\tag{13-5}
$$

**第四步：退化极限与数值自检**。第一，当模型在静音或强噪声段陷入重复幻觉（例如参考仅 2 词 `"hello world"`，假设在其后重复 4 遍 `"thank you"`），此时 $N_I = 8$、$N = 2$，得 $\mathrm{WER} = 4.00$（即 **400%**，`E13-01` 验证），说明 WER 上界无封顶，单条极端幻觉句即可拉爆整个语料库的微平均 WER；第二，在 `E13-04` 的 3 人 25 词会议样本中，仅因两位说话人标签互换且有 1 词替换，朴素未置换 WER 飙升至 **`72.00%`**，而按式 `(13-5)` 求得的 `cpWER` 精确回落至 **`4.00%`**（$1/25$）。

**第五步：工程失效边界**。单报语料级微平均 WER 会被极端静音循环插入与单边文本归一化偏差同时掩盖；工程评测应按语种固定选用 WER/CER/MER，多说话人会议固定改用 `cpWER`，并同步披露 $N_S / N_D / N_I$ 分项与中位数。

<a name="sec-13-3-2"></a>

### 13.3.2 Whisper 文本归一化器的五大实证陷阱

Hugging Face Open ASR Leaderboard 默认在计算 WER 前先经过 OpenAI Whisper 英文文本归一化器，统一大小写、标点、英美拼写与数字表达。这一工具虽有助于剥离纯格式差异，却在工程评审中频繁诱发**五大陷阱**：

1. **逆文本归一化（ITN）数字与货币掩盖**：将 `"$500"` 改写为 `"500 dollars"` 或把 `"twenty twenty six"` 改写为 `"2026"`，能将跨格式句子的 WER 凭空压低数个百分点；但在金融转账、医疗剂量或电话号码业务中，ITN 规则本身的格式化错误恰恰是用户最敏感的线上故障。
2. **标点、连字符与缩略词失明**：剥离逗号、句号、连字符与展开缩略词（`don't` $\to$ `do not`、`thirty-five` $\to$ `35`）后，可读性、断句边界与下游大语言模型分句质量在归一化 WER 里完全隐形。
3. **中英混读与全半角符号破坏**：把面向英文设计的空格分词和 ASCII 标点正则直接套用到中英混读句子上，会把整句无空格中文压成一个 token，或遗漏中文全角标点 `，`/`。` 造成大面积假错。
4. **单边归一化错配**：不慎仅对假设输出做归一化、却忘了以相同规则处理参考真值（或双方采用不同版本归一化脚本），会令语义完全正确的句子凭空多出数十个百分点的虚假错词率。
5. **静音循环插入主导微平均**：编解码器型模型（如 Whisper）在长静音处容易反复吐出高频致谢词，单条长插入会严重扭曲语料库级微平均 WER，必须同时检查中位数与 $N_S / N_D / N_I$ 分项。

![图65 Whisper 文本归一化器五大陷阱与中英混读 MER 偏差实测](../figures/fig65_ch13_wer_normalizer_bias.png)

读图 65 时，请对照实验 `E13-02` 与 `E13-03` 的精确输出。在包含货币、年份、缩略词、英美拼写与 1 处真实地名误识（`Boston` $\to$ `Austin`）的 5 句对照集上，原始未归一化微平均 WER 高达 **`62.50%`**，基础去标点小写降至 `44.12%`，双边 Whisper 归一化精准还原出唯一的真实词错 **`3.03%`**，而单边归一化错配则暴涨至 **`71.88%`**。

在中英混读实验 `E13-03` 中，语义完全一致的混读句在不安全英文正则下录得 **`40.00%`** 假错、含标点 CER 为 `9.09%`，唯有 `MER` 精确给出 **`0.00%`**。当仅把单个英文词 `"Whisper"` 误识为 `"WavLM"` 时，CER 将其夸大为 **`50.00%`**（6/12 字符），而 `MER` 客观度量出 **`16.67%`**（1/6 token）。因此，工程报告应始终**双边同步归一化**，并同时披露原始与归一化两套 WER/MER。

<a name="sec-13-3-3"></a>

### 13.3.3 五步法推导：`SIM-o` 与 `SIM-r` 的超球面染色偏置与排名反转

**第一步：几何直觉**。评测零样本语音克隆时，人们用说话人验证编码器（如 WavLM-Large TDNN 或 ECAPA-TDNN）把生成语音与提示语音映射为单位超球面上的向量，以余弦内积度量音色相似度。如果把参考提示音先送进待测模型自己的神经编解码器压缩再还原，再和生成语音比对（即 `SIM-r`），两段音频就共同携带了该编解码器的“电子味”染色特征——即使编解码器把原说话人音色毁掉了一大半，仅靠共同的失真底色也能刷出极高的虚假相似度。

**第二步：极小手算玩具例**（严格对应实验 `E13-06`）。设单位超球面中存在三个相互正交的单位方向：真实说话人方向 $\mathbf{u}_s$、待合成新句子内容/韵律方向 $\mathbf{v}_1$、以及编解码器特有的频谱染色方向 $\mathbf{c}$。原始提示音嵌入 $\mathbf{e}_{\mathrm{ref}} = \mathbf{u}_s$；经编解码器重合成的提示音与生成的目标句嵌入分别建模为：

$$
\mathbf{e}_{\mathrm{resyn}} = \frac{\alpha \mathbf{u}_s + \beta_{\mathrm{col}} \mathbf{c}}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}}, \qquad
\mathbf{e}_{\mathrm{gen}} = \frac{\gamma \mathbf{u}_s + \eta \mathbf{v}_1 + \beta_{\mathrm{col}} \mathbf{c}}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
\tag{13-6}
$$

其中 $\alpha, \gamma > 0$ 为重合成与生成语音保留的说话人权重，$\eta > 0$ 为文本内容差异权重，$\beta_{\mathrm{col}} \ge 0$ 为编解码器染色强度，采用显式下标以区别于偏好优化逆温度 $\beta_{\mathrm{DPO}}$ 与 §13.7.1 实力参数 $\beta_i$。比较两款编解码器：高保真编解码器 A 取 $\alpha = 0.95, \gamma = 0.78, \eta = 0.60, \beta_{\mathrm{col}} = 0.10$；强染色有损编解码器 B 取 $\alpha = 0.72, \gamma = 0.66, \eta = 0.55, \beta_{\mathrm{col}} = 0.68$。

先算对原始真值提示音的 `SIM-o`：对 A 有 $0.78 / \sqrt{0.78^2 + 0.60^2 + 0.10^2} = 0.78 / 0.9891 \approx \mathbf{0.7886}$；对 B 有 $0.66 / \sqrt{0.66^2 + 0.55^2 + 0.68^2} = 0.66 / 1.0957 \approx \mathbf{0.6024}$。可见 A 的真实音色保真度大幅领先 B 逾 `0.186`。

再算对重合成提示音的 `SIM-r`：分子出现交叉项 $\alpha\gamma + \beta_{\mathrm{col}}^2$。对 A 有 $(0.95 \times 0.78 + 0.01) / (0.9552 \times 0.9891) \approx \mathbf{0.7948}$；而对 B 有 $(0.72 \times 0.66 + 0.4624) / (0.9904 \times 1.0957) = 0.9376 / 1.0851 \approx \mathbf{0.8641}$。原本落后一大截的有损编解码器 B，在 `SIM-r` 上反超高质量编解码器 A 高达 `+0.069`。

**第三步：闭式偏置零跳步推导**。直接取式 `(13-6)` 与 $\mathbf{e}_{\mathrm{ref}}$、$\mathbf{e}_{\mathrm{resyn}}$ 的内积，利用 $\mathbf{u}_s \perp \mathbf{v}_1 \perp \mathbf{c}$，得到 `SIM-o`、`SIM-r` 及其系统性膨胀偏置 $\Delta_{\mathrm{SIM}}$ 的闭式表达：

$$
\begin{aligned}
\mathrm{SIM\text{-}o} &= \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{ref}} = \frac{\gamma}{\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \\
\mathrm{SIM\text{-}r} &= \mathbf{e}_{\mathrm{gen}}^\top \mathbf{e}_{\mathrm{resyn}} = \frac{\alpha\gamma + \beta_{\mathrm{col}}^2}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}, \\
\Delta_{\mathrm{SIM}} &= \mathrm{SIM\text{-}r} - \mathrm{SIM\text{-}o} = \frac{\beta_{\mathrm{col}}^2 - \gamma\!\left(\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} - \alpha\right)}{\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2}\,\sqrt{\gamma^2 + \eta^2 + \beta_{\mathrm{col}}^2}}
\end{aligned}
\tag{13-7}
$$

**第四步：退化极限与数值自检**。第一，当编解码器完全透明无染色（$\beta_{\mathrm{col}} \to 0$）时，$\sqrt{\alpha^2 + \beta_{\mathrm{col}}^2} \to \alpha$，式 `(13-7)` 分子两项同时归零，得到 $\Delta_{\mathrm{SIM}} = 0$，`SIM-r` 精确退化为 `SIM-o`。

第二，对分子第二项做有理化，化为 $\sqrt{\alpha^2+\beta_{\mathrm{col}}^2} - \alpha = \frac{\beta_{\mathrm{col}}^2}{\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}+\alpha}$，代回式 `(13-7)` 分子整理可得 $\beta_{\mathrm{col}}^2 \left(1 - \frac{\gamma}{\sqrt{\alpha^2+\beta_{\mathrm{col}}^2}+\alpha}\right)$。

只要满足自然能量界 $\gamma < \alpha + \sqrt{\alpha^2+\beta_{\mathrm{col}}^2}$，括号项恒正，从而证明只要存在非零染色（$\beta_{\mathrm{col}} > 0$），`SIM-r` 必然系统性高于 `SIM-o`。

在 64 维超球面含随机扰动的实验 `E13-06`（120 句）中，编解码器 A 实测 `SIM-o = 0.7867`、`SIM-r = 0.7911`；强染色编解码器 B 实测 `SIM-o = 0.6019`、`SIM-r = 0.8609`（理论偏置 `+0.2617`），精准复现了跨系统排名反转。因此，跨论文或跨模型对比说话人相似度时，**应当只采纳 `SIM-o`**，`SIM-r` 仅可用于同一编解码器内部的声学模型消融。

**第五步：图示导读与失效边界**。

![图66 代理指标天花板压缩、SIM-o/SIM-r 排名反转与跨面板 MOS 漂移](../figures/fig66_ch13_proxy_vs_human_mos.png)

读图 66 时，可把三联子图视为红线一与红线二的视觉速查卡：左侧展示 UTMOS 在 MOS $> 4.1$ 高保真区间的天花板压缩与过平滑失真（对比分布指标 TTSDS2 仍维持单调）；中间直观呈现编解码器 B 借助 $\beta_{\mathrm{col}}^2$ 染色项在 `SIM-r` 上反超 A 的假象；右侧揭示同一系统在弱锚点与强锚点面板间 `+0.83` 分的漂移，以及同面板配对 `CMOS` 的窄置信区间优势。

> **本节失效边界**：若在未核对文本归一化规则与 `SIM-o`/`SIM-r` 参照源的情况下直接拼贴多篇论文的 WER 或相似度数字，仅格式化差异或编解码器染色即可制造超过 5 个百分点的假 WER 落差与完全相反的说话人相似度排位。

<a name="sec-13-3-4"></a>

### 13.3.4 全栈客观评测指标速查总览

除上述编辑距离与说话人相似度外，2026 年底音频与全模态评测体系还涵盖信号级、无参考感知、分布生成与全双工交互四大指标族，下表给出统一定义与适用边界（完整概率分布指标推导见 §13.7 与附录 C §21.3）：

| 指标族 | 代表指标与公式/工具 | 优劣方向 | 核心用途与适用边界 |
|---|---|---|---|
| **全参考信号级** | **SI-SDR**（尺度不变信噪比，单位 dB）、**PESQ-WB/NB**、**STOI**、**ViSQOL v3**、**MCD**、对数 $f_0$ 音分 RMSE | SI-SDR/PESQ/STOI/ViSQOL $\uparrow$；MCD/$f_0$ $\downarrow$ | 适用于编解码器重构、语音增强与声源分离；不直接适用于生成式 TTS（除非经 DTW 对齐），且 PESQ 上限仅 16 kHz |
| **无参考感知打分** | **UTMOS / UTMOSv2**（`2409.09305`）、**DNSMOS P.835**（`2110.01763`，SIG/BAK/OVRL）、**NISQA**（`2104.09494`）、**SCOREQ**（`2410.06675`）、**Meta Audiobox-Aesthetics**（CE/CU/PC/PQ，1～10 分，`arXiv:2502.05139`） | 均 $\uparrow$ | 适合无参考合成语音、音效与音乐自动初筛；UTMOS 在 $>4.2$ 区间易遭平滑语音刷分，应与 Audiobox-Aesthetics 及盲听联用 |
| **分布与同步指标** | **`fadtk` $\mathrm{FAD}_\infty$**（CLAP/EnCodec/MERT，`arXiv:2311.01616`）、**KLD**（PaSST/PANNs）、**CLAP Score**、**TTSDS2**（`arXiv:2506.19441`）、**Synchformer DeSync**（`arXiv:2401.16423`） | FAD/KLD/DeSync $\downarrow$；CLAP/TTSDS2 $\uparrow$ | 衡量生成音频分布逼真度、图文语义匹配与音画同步误差（秒）；CLAP 缺乏事件顺序感知，须配 CompA 或时序探针 |
| **全双工与智能体** | **停顿/回馈词抢话率 TOR**、**止语延迟**、**误打断率 FIR**、**回馈词 JSD**、**工具选择 TS / 参数填充 PF**、**多次一致成功率 $\mathrm{pass}^k = p^k$** | TOR/延迟/FIR/JSD $\downarrow$；TS/PF/$\mathrm{pass}^k$ $\uparrow$ | 面向实时对话与语音智能体；必须同时报告 p50 与 p95/p99 尾延迟，并用 $\mathrm{pass}^k$ 刻画企业连续稳定性 |

特别值得强调 $\mathrm{pass}^k$ 的乘法放大效应（源自 $\tau$-Voice `arXiv:2603.13686`）：假设单次通话任务成功率为 $p$，则连续 $k$ 次独立重复测试全部达标的概率为：

$$
\mathrm{pass}^k = p^k
\tag{13-8}
$$

在实验 `E13-08` 中，文本客服模型单次成功率 `85.0%` 对应 $\mathrm{pass}^4 = \mathbf{52.20\%}$；2026 年底前沿原生语音模型（如 `gemini-4-live` 在 Tau Voice v2 达 `79.6%`）的 $\mathrm{pass}^4 = \mathbf{40.15\%}$、$\mathrm{pass}^8 = \mathbf{16.12\%}$；而一旦在口音、噪声与中途改口下退化到中档语音模型的 `38.0%`，其 $\mathrm{pass}^4$ 直接塌缩至 **`2.09%`**。这解释了为何企业级语音智能体上线验收不能只盯着单次 `pass@1`。

---

<a name="sec-13-4"></a>

## 13.4 七大严格同口径定量 SOTA 基准矩阵与前沿评测全景（2026-12 快照）

动态榜单与商业 API 定价会随季度快速刷新，将时变数字直接冒充恒久原理是教材的大忌。为此，本节所有表格均严格锚定 **`2026-12 快照`**，按七大核心赛道提炼帕累托前沿，原始完整记录存档于 [`2026-12.json`](../reports/snapshots/2026-12.json)，88 项单行基准全谱与完整子表详归 [**`HB-06 §1B/§2`**](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。跨论文尚未评测的交集一律标注 `N/A`，绝不插值或臆测。

<a name="sec-13-4-1"></a>

### 13.4.1 矩阵 1：自动语音识别（Open ASR 经典 8 集 vs. 2026 `URGENT24` 抗噪演进）

- **八要素口径**：严分两套不可混比口径——**经典 8 集 Open ASR**（`arXiv:2510.06961`），涵盖 AMI、Earnings22、GigaSpeech、LibriSpeech `clean/other`、SPGISpeech、TED-LIUM v3 与 VoxPopuli；以及 **2026 修订 9 集（v1.18.0）**，引入 **`URGENT24` 成对含噪赛道**与 2 项私有集以遏制刷榜，同一模型切换口径后 WER 通常抬升 `+0.5～+1.8 pp`。指标为 Whisper 英文归一化平均 **WER（%，$\downarrow$）** 与 **RTFx（$\uparrow$）**，基线为 `Whisper-large-v3`（经典 7.44% / 9 集 8.24%）；出处另含 `arXiv:2609.20104`、`arXiv:2601.21337`、`arXiv:2503.01743` 与 Cohere Transcribe 2 官方模型卡。

| 模型名称 | 参数 / 架构 | 经典 8 集 WER $\downarrow$ | 2026 9 集 WER $\downarrow$ | `URGENT24` 含噪 $\downarrow$ | RTFx（H200/榜单）$\uparrow$ | 许可与帕累托定位 |
|---|---|---:|---:|---:|---:|---|
| **Cohere Transcribe 2 / 2 Nano** | 2.0B / 450M | N/A | **4.97** / 5.77 | **6.77** / 9.82 | 8,718 / **20,472** | Apache-2.0；公开 7 集 4.39% / 5.22%，2026 抗噪前沿 |
| **IBM Granite 5.0 TurboCTC** | 470M / NAR CTC | N/A（7 集 **5.51–5.72**） | 7.41（EN-v1） | 11.79 | 13,715 / **21,435** | Apache-2.0（`2609.20104`）；17$\times$ 缩参超越 Granite 3.3-8B |
| **Qwen3-ASR-1.7B** | 1.7B / AuT+LLM | **5.59** | 6.15 | 9.93 | 836（0.6B $C=128$ 达 2,000$\times$） | Apache-2.0；30 语种 + 22 中文方言（`2601.21337`） |
| **NVIDIA Canary-Qwen-2.5B** | 2.5B / FC+Qwen | 5.63 | N/A | N/A | 418.28 | **CC-BY-4.0**；经典 8 集高精度 LLM 混合标杆 |
| **NVIDIA Parakeet-TDT-0.6B v2 / v3** | 0.6B / FC+TDT | 6.05 / 6.32 | N/A / 6.95 | N/A / 11.50 | 3,386 / **14,320** | **CC-BY-4.0**；v2 英语 / v3 覆盖 25 欧语帕累托标杆 |
| **Microsoft Phi-4-Multimodal** | 5.6B / MoLoRA | 6.14 | N/A | N/A | N/A | MIT；多模态联合识别基线 |
| **OpenAI Whisper-large-v3** | 1.55B / Enc-Dec | 7.44 | 8.24 | 13.73 | 145.51 / 471 | MIT；99 语种经典参照基线（`v3-turbo` 经典 7.83%） |

中文与多语同脚本对比（分数据集明细见 [`HB-06 §2.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 与 `2026-12.json`）：在 `Qwen3-ASR` 表 3 同框测试中，`Qwen3-ASR-1.7B` 在 AISHELL-2（**2.71%**）、SpeechIO（**2.88%**）与 FLEURS-zh（**2.41%**）全面领先 `Whisper-large-v3`（5.06% / 7.56% / 4.09%）。

在中文 4 集同口径基准上，**`FireRedASR2S`**（`FireRedASR2-LLM`，`arXiv:2603.10420`）以 **2.89%** 均 CER 刷新 `FireRedASR-LLM`（`2501.14350`，3.05%）与 `SenseVoice-L`（4.47%）；闭源 API 中 `Voxtral Small Transcribe 3`（9 集 5.89%）与 `ElevenLabs Scribe v3`（7 集 5.38%）亦进入第一梯队。

<a name="sec-13-4-2"></a>

### 13.4.2 矩阵 2：零样本 TTS、表现力控制与美学评估

- **八要素口径**：主表采用 **Seed-TTS-Eval**（`arXiv:2406.02430`），包含 `test-en` 1,088 句、`test-zh` 约 2,000 句与 `test-hard` 400 句绕口令；测 `Whisper-large-v3` EN WER（$\downarrow$）、`Paraformer-zh` ZH/Hard CER（$\downarrow$）及对原始提示音的 WavLM **`SIM-o`**（$\uparrow$）；出处含 `arXiv:2601.15621`、`arXiv:2505.17589`、`arXiv:2606.06928`、`arXiv:2603.25551`、`arXiv:2605.30748` 与 `arXiv:2603.08823`。

| 模型名称 | 开源 / 参数 | 核心路线 | `test-en` WER $\downarrow$ | `test-en` SIM-o $\uparrow$ | `test-zh` CER $\downarrow$ | `test-zh` SIM-o $\uparrow$ | `test-hard` CER $\downarrow$ | 许可与口径要点 |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Human（真值参考）** | — | 真实人声 | 2.14 | 0.734 | 1.26 | 0.755 | N/A | 人类朗读含自然口误 |
| **Seed-TTS / MiniMax-Speech** | 闭源 | AR+扩散 / AR | 2.25 / 1.65 | **0.762** / 0.692 | 1.12 / 0.83 | **0.796** / 0.783 | 7.59 / N/A | 闭源商用参照线 |
| **Qwen3-TTS-12Hz-1.7B** | 开源 1.7B | 12.5 Hz 双轨 | **1.24** | N/A | 0.77 | N/A | N/A | Apache-2.0；97 ms TTFA；0.6B 为 1.32/0.92 |
| **CosyVoice 3（RL）** | 开源 0.5–1.5B | LLM+CFM+DiffRO | 1.45 | 0.720 | **0.71** | 0.781 | **5.83** | Apache-2.0（`2505.17589`） |
| **VoxCPM2（48 kHz）** | 开源 2.0B | 无 token 连续 DiT-AR | 1.84 | 0.753 | 0.97 | 0.795 | 8.13 | Apache-2.0（`2606.06928`）；48 kHz 全频带 |
| **Voxtral-4B-TTS / Chatterbox-Flash** | 开源 4B / 0.5B | AR+FM / 块扩散 | **1.23** / 1.96 | 0.628 / 0.704 | N/A | N/A | N/A | `2603.25551`（NC `L03`）/ `2605.30748` |
| **F5-TTS / IndexTTS 2** | 开源 0.3B / 1.5B | NAR-CFM / GPT | 1.83 / 2.23 | 0.647 / 0.706 | 1.56 / 1.03 | 0.741 / 0.765 | 8.67 / 7.12 | 分别受 `L05`（NC）与 `L10` 限制 |

由于 `Seed-TTS-Eval` 洁净 EN/ZH 已被头部模型突破人类基线而趋于饱和，2025～2026 年的 TTS 验收必须联合以下**五大前沿表现力与美学基准**：

- **`EmergentTTS-Eval`**（`arXiv:2505.23009`，1,645 条情感、副语言、疑问语调、外来词与复杂句法压力题）：以 `gpt-4o-mini-tts`（50% 持平线）作裁判基准，`GPT-4o-audio-preview` 综合胜率达 **65.17%**（情感 88.84%），远超仅看洁净朗读表现不俗的 `ElevenLabs Multilingual v2`（35.53%）。
- **`TTSDS` 与 `TTSDS2`**（`arXiv:2407.12707` / `arXiv:2506.19441`）：经 200 名评委逾 11,000 条人工评分验证，从通用 SSL、可懂度、韵律、音色与环境五轴度量合成与真实语音的分布距离，是 16 项指标中唯一跨维度均超 $\rho > 0.50$（均值 **$\rho = 0.67$**）的客观套件。
- **`CV3-Eval`**（`arXiv:2505.17589`，CosyVoice 3 提出）：覆盖 **9+ 语种、中文方言与野外口音**的零样本克隆与情感续写评测，直接补齐 `Seed-TTS-Eval` 仅含洁净中英朗读的盲区；多语长词错率对照亦可结合 `Fish Audio S2`（`arXiv:2603.08823`）的 MiniMax 多语测试集。
- **`InstructTTSEval`**（`arXiv:2506.16381`，6,000 条中英双语分层指令）：按声学参数、风格指令与角色扮演三档系统考核自然语言提示可控 TTS。
- **`Meta Audiobox-Aesthetics`**（`arXiv:2502.05139`，CC-BY-4.0）：跨语音、音乐与音效的统一 4 轴无参考美学评估模型——内容愉悦度（**CE**）、内容实用性（**CU**）、制作复杂度（**PC**）与制作质量（**PQ**，1～10 分），是现代生成音频自动初筛标配。

<a name="sec-13-4-3"></a>

### 13.4.3 矩阵 3：神经音频编解码器重构同口径矩阵

- **八要素口径**：主表在 **LibriSpeech `test-clean`**（2,620 句）上评测零样本编解码重构，报告 `PESQ-WB`、`STOI`、`UTMOS`、`SIM` 与 `MUSHRA`（超低码率生成式编解码器放松相位对齐，统一报告 `UTMOS`、`dWER` 与 `SIM`）；出处含 `arXiv:2602.10934`、`arXiv:2601.15621`、`arXiv:2410.00037`、`arXiv:2502.04128`、`arXiv:2409.05377`、`arXiv:2509.09550`、`arXiv:2508.16790`、`arXiv:2502.04465`、`arXiv:2509.16195` 与 `arXiv:2609.11642`。注意 Kyutai **Mimi** 支持 6/8/16 码本三档截断，对比时须同时锁定帧率、码本数与码率。

| 编解码器 / Tokenizer | 因果与算法帧长 | 采样率 / 帧率 | 量化配置（$Q \times V$） | 码率（kbps） | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ | 关键口径与许可 |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| **Ground Truth（真值）** | — | 16 kHz / — | — | — | 4.64 | 1.00 | 4.09 | 1.00 | MUSHRA 91.84 |
| **MOSS-Audio-Tokenizer** | 因果 / 80 ms | 24 kHz / 12.5 Hz | 16-cb / 8-cb RVQ | 2.00 / 1.00 | **3.41** / 2.87 | **0.96** / 0.94 | N/A | **0.95** / 0.88 | Apache-2.0（`2602.10934`）；32-cb 达 3.69 |
| **Qwen-TTS-Tokenizer-12Hz** | 因果 / 80 ms | 24 kHz / 12.5 Hz | $16\times 2048$ | 2.20 | 3.21 | **0.96** | **4.16** | **0.95** | Apache-2.0 因果标杆 |
| **Mimi（16 / 8 / 6 码本）** | 因果 / 80 ms | 24 kHz / 12.5 Hz | $16/8/6\times 2048$ | 2.20 / 1.10 / 0.83 | 2.88 / 2.26 / 1.99 | 0.94 / 0.90 / 0.89 | 3.87 / 3.50 / 3.43 | 0.87 / 0.70 / N/A | CC-BY-4.0；8-cb 为 Moshi 默认 |
| **DualCodec / X-Codec2** | 非因果离线 | 24 / 16 kHz | 6-RVQ / FSQ $65536$ | 0.93 / 0.80 | 2.54 / 2.44 | 0.92 / 0.92 | 4.11 / 4.13 | N/A / 0.82 | DualCodec MUSHRA 88.2；X-Codec2 `L05` NC |
| **BigCodec / EnCodec-6k** | 非因果 / 因果 | 16 / 24 kHz | $1\times 8192$ / $8\times 1024$ | 1.04 / 6.00 | 2.68 / 2.72 | 0.93 / 0.94 | N/A | 0.84 / 0.92 | BigCodec MUSHRA 92.33；EnCodec 48k 非因果 |
| **FocalCodec-S@50 / ZipCodec** | 因果 80 / 160 ms | 50 / **6.25 Hz** | 生成式超低码率 | **0.80** / **0.80** | N/A（免相位） | N/A | 3.85 / **3.89** | **0.97** / N/A | dWER 3.68% / **2.83%**（离线 `@12.5` 0.16 kbps） |

另须记录两项独立分集前沿：商用洁净 **NeuCodec**（`arXiv:2509.09550`，Apache-2.0）采用 8 维 FSQ `[4]*8`（$4^8=65{,}536$，50 Hz / 0.80 kbps），在 CMU-Arctic 24 kHz 上以 42M 蒸馏版达 RTF 0.003；**TaDiCodec**（`arXiv:2508.16790`）则以 6.25 Hz 文本感知扩散把语音码率压至 **87.5 bps**。

<a name="sec-13-4-4"></a>

### 13.4.4 矩阵 4：音频理解、副语言、幻觉与声学推理前沿

- **八要素口径**：主表聚焦 **MMAU**（`arXiv:2410.19168`，10,000 题；原版与 `v05.15.25` 差 5～6 pp）、**MMAU-Pro**（`arXiv:2508.13992`，5,305 题 / 49 技能）、**MMAR**（`arXiv:2505.13032`，1,000 题四层推理）、**MMSU**（`arXiv:2506.04779`，5,000 题 / 47 项语言学推理）与 **VoiceBench**（`arXiv:2410.17196`，6,783 条，0～100）；出处含 `arXiv:2604.15804`、`arXiv:2604.25719`、`arXiv:2512.20156`、`arXiv:2511.15848`、`arXiv:2509.17765`、`arXiv:2604.10905`、`arXiv:2507.08128` 与 `arXiv:2508.03983`。

| 模型名称 | 开源与规模 | MMAU（%）$\uparrow$ | MMAU-Pro（%）$\uparrow$ | MMAR（%）$\uparrow$ | MMSU（%）$\uparrow$ | VoiceBench $\uparrow$ | 关键架构与许可提示 |
|---|---|---|---:|---:|---:|---:|---|
| **Qwen3.5-Omni-Plus** | 闭源 API | **82.2**（Tab. 5） | N/A | 80.0 | 82.8 | **93.1** | 3:1 GDN 混合 MoE + ARIA；WildSpeech 75.4 |
| **Gemini 3.1 Pro（Preview）** | 闭源 API | 81.1（Tab. 5） | **72.2** | **83.7** | 81.3 | 88.9 | 闭源深推理前沿（Flash 80.4 / 74.0） |
| **Step-Audio-R1.5** | 闭源权重 32B | 77.9（Tab. 1） | N/A | N/A | **98.3** | N/A | `2604.25719`；8 集均 77.97；Audio RLHF 破 RLVR 陷阱 |
| **Fun-Audio-Chat-30B-A3B** | 开源 MoE（3B 激活） | **77.9**（Tab. 3） | 59.9 | N/A | 70.1 | 85.63 | Apache-2.0（`2512.20156`）；OpenAudioBench 80.59 |
| **Step-Audio-R1** | 开源 33B | 77.7（Tab. 1） | N/A | N/A | N/A | N/A | Big-Bench Audio S2T **98.7%**（MGRD） |
| **Qwen3-Omni-30B-A3B-Thinking** | 开源 MoE（3B 激活） | 77.6（`v05.15.25`） | 62.9（Instruct） | **66.4** | N/A | **89.5** | Apache-2.0 全模态开源标杆 |
| **Audio Flamingo Next（AF-Next）** | 开源（NC 权重） | 75.76（Captioner） | 58.7（Think） | 63.0 | 63.3 | N/A | `2604.10905`（承自 AF3 `2507.08128`，`L12` NC） |
| **MiDashengLM-7B / Qwen2.5-Omni-7B** | 开源 7B | 66.3 / 65.6（`v05` 71.0+） | N/A / 52.2 | N/A / 56.7 | N/A | N/A / 74.12 | `2508.03983` Apache-2.0（MuChoMusic 71.35%） |

除主表五项核心榜单外，2025～2026 年声学理解与口语交互的精细评测体系还须显式纳入以下**十项经核验基准**（完整 88 项基准谱系见 [`HB-06 §1B`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：

- **多跳推理与三模态幻觉**：**`SAKURA`**（`arXiv:2505.13237`，Interspeech 2025，台大）设性别、语种、情感与动物四赛道，专门剥离**单跳声学感知**与**多跳世界知识推理**，揭露许多 LALM 听出了属性却无法跨跳传导；**`HalluAudio`**（`arXiv:2604.19300`）构建 **5,720 条人工校验问答**（2,200 语音 / 1,958 声学事件 / 1,562 音乐），系统检测对象虚构、虚假前提与时序幻觉。
- **副语言与语言学深度**：**`MMSU`**（`arXiv:2506.04779`，5,000 题 / 47 任务）立足语音学、韵律、修辞与句法检验深层口语理解；**`SD-Eval`**（`arXiv:2406.13340`，NeurIPS 2024，7,303 句）评估字面之外的情感、口音、年龄与背景声条件应答；**`WildSpeech-Bench`**（`arXiv:2506.21875`，1,100 条真实含噪中英查询）重点暴露近音词、停顿重音与口吃导致的级联崩溃。
- **综合口语与端到端 S2S**：**`URO-Bench`**（`arXiv:2502.17810`，ACL 2025）分 `Basic` 与 `Pro` 双轨涵盖 40 个子集评测理解、推理与多轮口语；**`OpenAudioBench`**（`baichuan-inc/OpenAudioBench`，2,701 条）覆盖 Reasoning、TriviaQA 与 AlpacaEval，须防 TTS 重配文本污染；**`VoxEval`**（`arXiv:2501.04962`，ACL 2025，13,938 条音频入/出 MMLU 与口述数学题）直测端到端“语音税”；**`S2S-Arena`**（`arXiv:2503.05085`，1,243 条中英对）以原生音频盲判衡量副语言指令遵循。
- **格式指令遵循与抗遗忘**：**`IFEval-Audio`**（`arXiv:2505.16774`，280 组规则校验）与 **`Speech-IFEval`**（`arXiv:2505.19037`）定量评测音频对齐后的严格格式遵循及灾难性文本遗忘差值。

<a name="sec-13-4-5"></a>

### 13.4.5 矩阵 5：全双工对话、Voice Agent 工具调用与可信评测

- **八要素口径**：覆盖 **Full-Duplex-Bench 四代谱系**——**v1**（`arXiv:2503.04721`，静态单轮停顿/回馈/打断，详见[第 9 章 §9.5.1](09_full-duplex-dialogue.md#sec-9-5-1)）、**v1.5**（`arXiv:2507.23159`，回馈词恢复率与止语延迟）、**v2**（`arXiv:2510.07838`，ACL 2026，引入快慢双节奏流式 AI 考官与四大交互任务）与 **v3**（`arXiv:2604.04847`，真实人类口误与中途打断下的多步工具调用）；以及 **VoiceAgentBench**（`arXiv:2510.07978`，逾 6,000 条英语 + 6 种印度语口语工具题）和 **$\tau$-Voice / $\tau^3$-Voice**（`arXiv:2603.13686` 及 2026 年底 `taubench.com` 榜单）。
- **文献辨析提醒**：ACL 2025 论文 ***Mind the Gap!***（`arXiv:2502.15919`）论证静态语音问答与交互竞技场（Talk Arena）排名的脱节；斯坦福 SALT-NLP 团队的六支柱工程套件 **CAVA**（`SALT-NLP/CAVA`）为独立非 arXiv 项目，引用时须区分。

先看 **Full-Duplex-Bench v3**（`arXiv:2604.04847`）的六套系统全项同口径对比：

| 模型 / 管线 | Pass@1 $\uparrow$ | 工具选择 $\uparrow$ | 参数准确 $\uparrow$ | 回复质量 $\uparrow$ | 任务延迟（s）$\downarrow$ | 误打断率（%）$\downarrow$ | 轮次接管率（%）$\uparrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **GPT-Realtime** | **0.600** | **0.876** | **0.680** | **0.792** | 6.89 | **13.5** | 96.0 |
| **Gemini Live 3.1** | 0.540 | 0.817 | 0.588 | 0.718 | **4.25** | 19.2 | 78.0 |
| **Gemini Live 2.5** | 0.490 | 0.786 | 0.593 | 0.554 | 7.26 | 14.1 | 92.0 |
| **级联基线（Whisper + GPT-4o + TTS）** | 0.450 | 0.803 | 0.562 | 0.600 | 10.12 | 33.0 | **100.0** |
| **Grok** | 0.430 | 0.797 | 0.542 | 0.617 | 6.65 | 25.5 | 94.0 |
| **Ultravox v0.7** | 0.410 | 0.794 | 0.513 | 0.510 | 8.40 | 47.9 | N/A |

再看 **VoiceAgentBench**（`arXiv:2510.07978` 表 2）揭示的结构化输出塌陷：`Whisper-v3-Large + Qwen3-8B` 级联（全局 PF **82.52%**）与原生 `Kimi-Audio 7B`（**79.81%**）稳健领先 `Audio Flamingo 3`（32.36%），而 **`Qwen2.5-Omni 7B`** 尽管单工具选择（TS）高达 **99.75%**，其合法结构率（TCS）骤降至 **1.25%**、全局参数填充（PF）崩至 **0.51%**（保留率仅 **`0.00511`**，`E13-08` 量化），印证仅靠意图演示无法发现生产级 JSON 塌陷。

企业多轮策略与工具遵从赛道 **$\tau^3$-Voice**（2026 年底快照，与 [`2026-12.json`](../reports/snapshots/2026-12.json) 逐格对齐）：

| 语音智能体系统 | 综合 Pass@1（%）$\uparrow$ | 零售 Retail（%） | 航空 Airline（%） | 电信 Telecom（%） | 架构与双口径备注 |
|---|---:|---:|---:|---:|---|
| **Ava Zero（DeepSeek-V4.1-Flash）** | **91.0**（EN） | 83.3 | **94.0** | 95.6 | 模块化 `Qwen-ASR+DeepSeek+Fish`；**6 语集 86.0%** |
| **phonic-1.1** | 89.9 | **84.2** | 88.0 | **97.4** | 电信复杂策略领先 |
| **gpt-live-1（GPT-6 Astra med）** | 81.7 | 79.0 | 82.0 | 84.2 | 解耦全双工前端 + 插件推理后端 |
| **`gemini-4-live`（官方 Tau Voice v2）** | 79.6 | N/A | N/A | N/A | 2026-12-02 发布，TTFA 0.39 s |
| **grok-voice-think-fast-1.0** | 67.3 | 62.3 | 66.0 | 73.7 | OpenAI Realtime 兼容 WS + ZDR |
| **Qwen3.5-Omni-Plus-Realtime** | 53.7 | 46.5 | 54.0 | 60.5 | 全模态实时 API（早期级联基线 **31.2%**） |

除上述三表外，2026 年语音智能体与可信评测已拓展至三大关键前线。其一，**`Real-Time Audio Tool Bench`**（Mao 等人，UC Berkeley，ICLR 2026，1,040 条跨 7 域 44 工具的确定性实时任务）实测最强前沿实时 API 综合通过率仅 **`38.7%`**；把音频输入换成文本可令响应式通过率暴涨 `+30～65 pp`，直指实时感知瓶颈。

其二，**`Audio2Tool`**（`arXiv:2604.22821`，约 30,000 条 CC-BY-4.0 智能汽车/家居/可穿戴端侧噪声工具题）填补物联网边缘评测空白；其三，**`AudioTrust`**（`arXiv:2505.16211`，NeurIPS 2025，逾 4,420 样本 / 26 子任务）从公平性、幻觉、安全、隐私、鲁棒性与鉴伪六大支柱系统审计音频大模型可信度。

<a name="sec-13-4-6"></a>

### 13.4.6 矩阵 6：三模态全模态、长音频理解与多轮口语记忆

- **八要素口径**：涵盖 **OmniBench**（`arXiv:2409.15272`，1,142 题三模态耦合）、**WorldSense**（`arXiv:2502.04326`，3,172 题音画同步）、**Daily-Omni**（`arXiv:2505.17862`，1,197 题日常音画对齐，随机 25.0%）、**Video-MME**（`arXiv:2405.21075`，必须标明 `w/ audio`、`w/o sub` 或 `w/ sub`）与 **OVO-Bench**（`arXiv:2501.05510`，因果在线流式视频）；另配 **AV-Odyssey Bench**（`arXiv:2412.02611`，4,555 题 / 26 任务，强迫融合音高、响度、音色与视频以阻断纯视觉捷径）与 **OmniVideoBench**（`arXiv:2510.10689`，628 段最长 30 分钟视频 / 1,000 条含思维链问答）。

| 模型名称 | 开源与规模 | OmniBench（%）$\uparrow$ | WorldSense（%）$\uparrow$ | Daily-Omni（%）$\uparrow$ | Video-MME（%）$\uparrow$（显式标明模式） | OVO-Bench（%）$\uparrow$ |
|---|---|---:|---:|---:|---|---:|
| **AGIBOT WITA-Omni 1.0** | 闭源参考 | N/A | N/A | **86.22** | N/A | N/A |
| **Qwen3.8-Omni-Flash（Think）** | 闭源 API（`2609.25611`） | N/A | N/A | 85.10 | N/A | N/A |
| **Qwen3.5-Omni-Plus** | 闭源 API | N/A | 62.8 | 84.68 | **83.7**（`w/ audio`） | N/A |
| **Gemini 3.1 Pro / Gemini 3 Pro** | 闭源 API | N/A | **65.5** | 82.79 | **88.6**（3 Pro `w/o sub` 原生音画） | N/A |
| **MiniCPM-o 4.5** | 开源 9B | N/A | 55.7 | **80.2** | 83.22（Video-MME-Short `w/ audio`） | N/A |
| **Qwen3-Omni-30B-A3B** | 开源 30B/3B | N/A | 54.1 | 73.60（Think） | 70.5（Instruct `w/o sub`） | N/A |
| **LongCat-Flash-Omni** | 开源 560B/27B | **61.38** | **60.89** | N/A | 78.2（`w/ audio`） | N/A |
| **Gemini 1.5 Pro / GPT-4o（基线）** | 闭源基线 | 42.91 / 57.62 | N/A | N/A | GPT-4o：71.9（`w/o sub`）/ 77.2（`w/ sub`） | **65.3** / 60.1 |

**长音频理解 vs. 多轮口语记忆的严格职责切分**：针对小时级未剪辑音频理解，领域已确立三驾马车——**`BLAB`**（`arXiv:2505.03054`，小时级定位与计数）、**`AudioMarathon`**（`arXiv:2510.07293`，长上下文事件检索）与 **`VoiceGiraffe`**（`arXiv:2605.27976`，极限长上下文音语理解）。`VoiceGiraffe` 涵盖 123 段未剪辑真实录音、总计 113.1 小时、单段均长 **55.2 分钟**，配中英双语 1,500 条单跳与多跳问答——它测试的是超长单段音频检索，**并非多轮口语对话基准**。

而真正检验**多轮口语对话记忆、指令保持、自我一致与语音编辑**的权威基准是 Scale AI 的 **`Audio MultiChallenge`**（`arXiv:2512.14865`，452 场对话 / 47 说话人 / 1,712 准则）。在该榜单上，前沿 `Step-Audio-R1.5` 仅得 41.15%，`StepAudio 3` 达 49.3%，与 `Full-Duplex-Bench v2`（`2510.07838`）互补。

安全对抗评测则联合 `AudioTrust`（`2505.16211`）、`AudioSafetyBench / AudioGuard`（`2604.08867`）、`SACRED-Bench`（`2511.10222`）与 `JALMBench`（`2505.17568`），完整威胁模型与缓解协议详见第 16 章。

<a name="sec-13-4-7"></a>

### 13.4.7 矩阵 7：音效/V2A 拟音、全曲音乐、指令分离与垂直前沿基准

- **八要素口径**：与 [`2026-12.json`](../reports/snapshots/2026-12.json) `matrix_7_audiogen_v2a_music_sep` 严格对齐，覆盖三大生成/分离赛道（所有子赛道均在同一原始论文脚本内对比，拒绝跨表混比），外加 2026 年三大垂直挑战赛锚点（`URGENT 2026`、`ASVspoof 5` 与 `BEANS-Next`）。

| 赛道与同口径测试集 | 代表帕累托模型与出处 | 核心客观与主观指标 | 关键工程与许可边界 |
|---|---|---|---|
| **V2A 视频拟音**（VGGSound / Kling-Audio-Eval） | **MMAudio-L**（`2412.15322`）；**ThinkSound +CoT**（`2506.21448`）；**HunyuanVideo-Foley**（`2508.16930`）；**Kling-Foley**（`2506.19774`）；**AudioX**（`2503.10522`） | MMAudio-L：$\mathrm{FD}_{\mathrm{PaSST}}$ **60.6** / DeSync `0.442 s`；ThinkSound：FD **34.56** / MOS-Q `4.02`（`1.07 s`）；Hunyuan Kling $\mathrm{FD}_{\mathrm{PANNs}}$ **6.07** / PQ `6.12` | Hunyuan 含 `L18` 欧英韩地域禁令；MMAudio/ThinkSound 具 `L06`/`L19` NC 约束 |
| **全曲音乐生成**（WildSongBench / SongEval / AudioBox） | **YuE2 (Bo8)**（`2609.33757`）；**ACE-Step 1.5**（`2602.00744`）；**DiffRhythm 2**（`2510.22950`）；闭源参照 **Suno v5** | YuE2：SongBench **6.96** / PQ `8.27` / PER `0.098`（比肩 Suno v5 6.87）；ACE-Step 1.5：PQ **8.35** / Coh `4.72`（A100 `<2 s/首`，`<4 GB` 显存）；DiffRhythm 2 RTF `0.213` | `ACE-Step 1.5` 为纯 MIT 高性价比开源前沿；`SongBloom` 已改 `MIT-NC`（`L20`） |
| **指令分离与通用增强**（SAM Audio-Bench / WSJ0-2mix / URGENT 2026） | **Meta SAM Audio**（`2512.18099`）；**MossFormer2**（`2312.11825`）；**AnyEnhance**（`2501.15417`）；**UniPASE**（`2604.14606`） | SAM Audio 主观 SAJ `3.12–4.49`；MossFormer2 WSJ0-2mix **24.1 dB** / Libri2Mix **21.7 dB** SI-SDRi；AnyEnhance NISQA `4.308`；UniPASE 居 **URGENT 2026** 客观第一 | 生成式分离改写相位，原始 SI-SDR 失效（须用 SAJ/盲听）；SAM Audio 适用 `L13` |

在三大垂直前沿挑战赛中，通用语音增强已由 **`URGENT 2026`**（`arXiv:2601.13531`，8–48 kHz 可变采样率与 7+ 复合失真）配 12 项客观/感知综合指标取代单调的 VoiceBank+DEMAND；深度伪造反欺骗已升级至 **`ASVspoof 5`**（`arXiv:2408.08739` / `arXiv:2601.03944`），基于众包 MLS 与多种编解码信道设置 **32 种攻击算法**、53 支参赛队并引入对抗攻击与 SASV 联合评测。

生物声学则跃迁至 Earth Species Project 发布的 **`BEANS-Next`**（`arXiv:2610.10663`，45 项任务 / 37,718 条跨物种样本），从传统封闭分类升级为声学感知、生物分类、场景理解与上下文学习四层音语推理。

![图67 2026-12 跨任务 SOTA 帕累托前沿全景图](../figures/fig67_ch13_sota_pareto_2026_12.png)

读图 67 时，请对照四个量化平面读取跨任务帕累托结构。子图 (a) 绘制 Open ASR 8 集均 WER 对加速比 RTFx，`Canary-Qwen-2.5B`（5.63%、418$\times$）与 `Parakeet-TDT-0.6B v2`（6.05%、3,386$\times$）构成经典速度-精度前沿，虚线标出精度冠军 `Qwen3-ASR-1.7B`（5.59%），2026 年修订 9 集前沿已由 `Cohere Transcribe 2` 与 `Granite 5.0 TurboCTC` 进一步外推。

子图 (b) 在 `MMAU` 与 `VoiceBench` 平面上对照开源与闭源模型，`Qwen3-Omni-30B-A3B-Thinking` 逼近闭源梯队，`Qwen3.5-Omni-Plus` 与 `Gemini 3.1 Pro` 位于右上方前沿。子图 (c) 在 `Seed-TTS-Eval` 双语平面标出 `Qwen3-TTS-12Hz-1.7B` 与 `CosyVoice 3` 领跑前沿。子图 (d) 对比因果流式编解码器与离线编解码器；`MOSS-Audio-Tokenizer` 2.0 kbps 进一步抬高因果前沿，免相位超低码率 `FocalCodec`/`ZipCodec` 见矩阵 3。

> **七项饱和/历史基线警示盒**（`[Historical / Sanity Baseline Only]`；全 88 项见 [`HB-06 §1B/1C`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）
>
> 下列 7 项经典基线在 2026 年已高度饱和或存在结构性缺口，不宜作为核心 SOTA 声明的唯一依据，仅保留作健全性检查与历史参照：
>
> - **1. `LibriSpeech test-clean`（ASR）**：洁净朗读 WER 已饱和至 `<1.5%`（仅保留作编解码/TTS 重建与 `LibriSpeech-PC` 标点评测）→ 改用 **Open ASR（`URGENT24`）**、**CHiME-7/8**、**FLEURS**、**GigaSpeech 2**。
> - **2. `LJSpeech`**：单女声 24 h 过小，仅适合玩具声码器调试 → 改用 **LibriTTS-R**、**Emilia-YODAS**（CC-BY-4.0）、**CV3-Eval**。
> - **3. `ESC-50`**：仅 2,000 片段（有监督 >97%，零样本 >90%）→ 改用 **FSD50K**、**MMAU-Pro**、**MMAR**、**AudioSet**。
> - **4. `VoiceBank+DEMAND`**：测试集仅 2 位说话人（824 句），极易过拟合 → 改用 **URGENT 2024–2026**（`2601.13531`）、**DNS Challenge**。
> - **5. `ASVspoof 2019 (LA)`**：棚录 VCTK 静音偏置严重，野外泛化崩溃 → 改用 **ASVspoof 5**（`2601.03944`，32 攻击）、**SpoofCeleb**、**In-The-Wild**、**CodecFake+**、**MLAAD**。
> - **6. `Million Song Dataset (MSD)`**：因版权不含原始音频波形 → 改用 **MTG-Jamendo**、**FMA**、**SongDescriber**、**MuChoMusic**、**Slakh2100**。
> - **7. `SUPERB v1` 与 `Seed-TTS-Eval` 洁净 EN/ZH**：冻结 SSL 探针与洁净朗读 WER（已低于人类真值）双双饱和 → 改用 **Dynamic-SUPERB Phase-2**（`2411.05361`）、**MMAU-Pro**、**MMSU**；**CV3-Eval**、**EmergentTTS-Eval**、**TTSDS2**、**InstructTTSEval**。

---

<a name="sec-13-5"></a>

## 13.5 开源四层许可证合规审计与生产雷区

<a name="sec-13-5-1"></a>

### 13.5.1 代码 × 权重 × 训练数据遗传 × 内嵌第三方依赖的四层模型

在纯文本软件工程中，开发者往往看一眼代码仓库根目录的 `LICENSE` 徽章（例如 MIT 或 Apache-2.0）就放行商用。但在语音、音频与全模态人工智能栈里，**只看代码根许可几乎必然导致合规失守**。同一款模型背后往往叠压着四道彼此独立的法律边界：

1. **第一层：代码许可**：覆盖推理脚本、训练框架与服务引擎，多为 MIT / Apache-2.0 / BSD-2，但部分工具的图形界面与命令行模块单独适用 AGPL-3.0。
2. **第二层：模型权重许可**：Hugging Face 或 ModelScope 上的预训练权重，常在同一仓库内按参数量级、任务或代际发生许可拆分。
3. **第三层：训练数据遗传许可**（预训练或微调语料附带的非商用条款会直接传染至公开发布的权重，除非从零在洁净语料上重训）。
4. **第四层：内嵌第三方依赖与框架锁定许可**（推理管线里默认绑定的外部检测器、声码器、音素前端或特定框架排他条款）。

设一套生产系统由 $M$ 个组件构成，每个组件 $m$ 在四个层面上的合规风险等级记为 $r_{m,\ell} \in \{0:\text{PASS},\; 1:\text{WARN},\; 2:\text{BLOCK}\}$。根据法律合取原则，整套系统的最终发布判定服从**最严一票否决传播律**：

$$
R_{\mathrm{sys}} = \max_{m \in \{1,\dots,M\}} \; \max_{\ell \in \{\mathrm{code},\,\mathrm{weight},\,\mathrm{data},\,\mathrm{dep}\}} r_{m,\ell}
\tag{13-9}
$$

只要任意一个组件的任意一层触碰 `BLOCK`（$R_{\mathrm{sys}} = 2$），即使其余全部组件都是宽松的 Apache-2.0，整条流水线在更换该组件前也无法合法上线商用。

本教程已在 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json) 中为 **247 个已钉选提交的开源上游仓库**（横跨 **9 大技术类别 `Cat 1–Cat 9`**）逐一登记分层许可，并按 **5 级合规策略**分类：`permissive`、`weak_copyleft`、**`strong_copyleft`**、`non_commercial_research` 与 `closed_api_metadata_only`。其中将强传染开源协议 **`strong_copyleft`**（如 GPL-3.0 的 `L23 Seed-VC`）与非商用协议独立隔离，是因闭源商业软件一旦静态或动态链接 GPL 组件即触发全栈开源义务。完整 247 仓审计记录详见 [`HB-06 §3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。

<a name="sec-13-5-2"></a>

### 13.5.2 二十五类高危四层许可陷阱（`L01`～`L25`）与三项“误判非商用”纠偏

> **三项重大“误判非商用”纠偏（一手模型卡核验：商用洁净确认）**
>
> 多轮上游模型卡核验纠正了社区长期流传的三项误判，以下三组资产在满足对应前提时**均可合法用于商业生产**（完整条文见 [`HB-06 §3.2`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)）：
>
> - **1. `NVIDIA Streaming Sortformer v2 / v2.1` 与 `Canary-Qwen-2.5B`**：`Streaming Sortformer v2`（`arXiv:2507.18446`）与 `Canary-Qwen-2.5B` 权重为 **`CC-BY-4.0`**，**`v2.1`** 为 **`NVIDIA Open Model License`**；仅早期离线 `Sortformer v1` 与 `Canary v1` 为 `CC-BY-NC-4.0`。
> - **2. `pyannote/speaker-diarization-3.1` 与 `community-1`**：`3.1` 权重为 **`MIT`**，`community-1` 为 **`CC-BY-4.0`**；HF 门控与 `HF_TOKEN` 鉴权用于合规追踪，**不等同于非商用限制**。
> - **3. `Emilia-YODAS`（`arXiv:2501.15907`，114k+ h）**：该清洗子集采用 **`CC-BY-4.0`**；只要在训练管线中彻底隔离原版非商用 `Emilia`（`arXiv:2407.05361`）分片，即可作商业洁净 TTS 预训练底座。

下表与 [`2026-12.json`](../reports/snapshots/2026-12.json) 的 `four_layer_license_gotchas` 及 [`HB-06 §3.3`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) 严格对齐，汇集音频与全模态栈中最易触发生产阻断的二十五类四层许可陷阱：

| 编号 | 项目 / 仓库 | 表面代码许可 | 隐藏的权重 / 数据 / 依赖 / 地域陷阱 | 商用安全替代或整改方案 |
|---:|---|---|---|---|
| **L01** | `QwenLM/Qwen2.5-Omni` | Apache-2.0 | **按参数量拆分**：`7B` 为 Apache-2.0，而 **`3B` 为 Qwen Research 非商用许可** | 商用选 `Qwen2.5-Omni-7B` 或全系 Apache-2.0 的 `Qwen3-Omni-30B-A3B` |
| **L02** | `google-deepmind/gemma` | Apache-2.0 | **代际与模态双边界**：`Gemma 3n` 受自定义 AUP 约束；**`Gemma 4` 转 Apache-2.0**，但**仅 `E2B`/`E4B`/`12B Unified` 支持原生音频**（`26B-A4B`/`31B` 仅图文） | 追求纯 OSI 洁净许可优先选 `Gemma 4` 音频子集，避免误配纯图文档位 |
| **L03** | `mistralai/mistral-common`（Voxtral） | Apache-2.0 | **替代旧 `mistral-inference` 且模态分裂**：识别/实时流式为 Apache-2.0，但 **`Voxtral-4B-TTS` 因 EARS/IndicVoices-R 溯源落入 CC-BY-NC-4.0** | 商用识别迁至 `mistral-common` + `vLLM`；商用合成选 `Qwen3-TTS`/`CosyVoice 3` |
| **L04** | `NVIDIA/NeMo`（**已纠偏**） | Apache-2.0 | **代际精细分裂**：`Parakeet-TDT v2/v3`、`Canary-1B v2`、**`Canary-Qwen-2.5B`** 与 **`Streaming Sortformer v2`** 均为 **CC-BY-4.0**，**`v2.1`** 为 **NVIDIA Open Model License**；仅早期离线 `Sortformer v1` 与 `Canary v1` 为 CC-BY-NC-4.0 | 商用转写与流式日志均可选用 v2/v2.1 洁净 checkpoint，勿误用 v1 旧版 |
| **L05** | `F5-TTS` / `Spark-TTS` / `X-Codec 2.0` / `LLaSE-G1` | MIT / Apache-2.0 | **数据与组件传递 NC 传染**：预训练权重继承原版 `Emilia` **CC-BY-NC-4.0 / NC-SA**；`LLaSE-G1` 虽为 Apache-2.0 代码，但底层依赖 `X-Codec 2.0` NC 权重 | 改选 `Qwen3-TTS`、`CosyVoice 3`、`VoxCPM2` 或基于隔离 `Emilia-YODAS` 的 `NeuCodec` |
| **L06** | `EnCodec` / `AudioCraft` / `MMAudio` / `FlowDec` | MIT / CC-BY-NC | **经典代码权重分离**：代码 MIT，但预训练权重为 **CC-BY-NC-4.0** | 水印商用选全 MIT 的 **`AudioSeal`/`WavMark`/`SilentCipher`**；编解码选 `DAC`/`Mimi` |
| **L07** | `livekit/turn-detector` | Apache-2.0（插件） | **框架排他锁定**：LiveKit Model License 规定权重仅允许在 LiveKit Agents 内使用，接入 Pipecat 违规 | 在 Pipecat 或自研 WebRTC 栈中改用纯 **BSD-2-Clause** 的 `pipecat-ai/smart-turn` |
| **L08** | `TEN-framework` / `TEN-VAD` | Apache-2.0 + 限制 | **非 OSI 附加条款**：禁止端侧终端设备部署，并含针对 Agora 的反竞业条款 | 端侧或无约束商用 VAD 首选纯 **MIT** 的 `snakers4/silero-vad` |
| **L09** | `unslothai/unsloth` | Apache-2.0 / AGPL-3.0 | **核心与界面分裂**：训练核心库 `unsloth/*` 为 Apache-2.0，但 **Studio UI/CLI 为 AGPL-3.0** | 私有 SaaS 仅依赖核心 Python 包并彻底隔离 AGPL Studio 界面 |
| **L10** | `LTX-2` / `Fish Speech` / `IndexTTS` / `Baichuan-Omni-1.5` | Apache-2.0 / 自定义 | **营收与 DAU 门槛**：`LTX-2` 限 `<$10M ARR`；`Fish S2-Pro` 限 `<$500k`；`IndexTTS` 含 Bilibili 竞业条款；**`Baichuan-Omni-1.5` 限 `<1M DAU` 且须书面申请** | 跟踪营收与 DAU 红线；跨过门槛前提前签商业授权或切换纯 Apache-2.0 模型 |
| **L11** | `LivePortrait` / `Ditto` | MIT / Apache-2.0 | **内嵌第三方检测器陷阱**：默认依赖的 **`InsightFace`** 人脸与关键点权重仅限非商用研究 | 商用上线前替换为 MediaPipe 等商用洁净检测器 |
| **L12** | `Audio Flamingo` / `Freeze-Omni` / `LLaMA-Omni2` / `SongGeneration` / `NemotronLabs VoiceChat` | MIT / Apache-2.0 / 自定义 | **研究权重与 OpenMDW 区分**：AF（NVIDIA OneWay NC）、Freeze-Omni/LLaMA-Omni2 与 `SongGeneration`（2026-12 实测 404）均限非商用；**`NemotronLabs VoiceChat 11B`** 为 **`OpenMDW v1.1`**，区别于 `PersonaPlex` 的 NVIDIA Open Model License | 研究权重仅作对照；商用全双工须逐条审阅 NVIDIA Open Model License 与 OpenMDW v1.1 |
| **L13** | `pyannote-audio` / `sam-audio` / `pocket-tts`（**已纠偏**） | MIT / SAM License | **区分门控可商用与自定义 AUP**：`pyannote 3.1`（MIT）、`community-1`（CC-BY-4.0）与 `Kyutai Pocket-TTS`（CC-BY-4.0）门控鉴权但**可商用**；`sam-audio` 受 Meta 自定义 **SAM License** 约束 | CI/CD 托管 `HF_TOKEN` 即可商用 `pyannote` 与 `Pocket-TTS`；`sam-audio` 须法务审签 |
| **L14** | `asvspoof5` / `dynamic-superb` / `SAKURA` / `HalluAudio` / `OmniVideoBench` | **无根目录 LICENSE** | **缺失根许可与混合 NC 语料**：无根 LICENSE 默认保留全部版权，底层子集混杂 CC0、GPL 与非商用条款 | 严格限于内部学术评测，不可打包进入商业发行物或商用训练集 |
| **L15** | `Liquid4All/liquid-audio`（LFM2/2.5/3-Audio） | LFM Open License v1.0 | **营收上限协议**：仅当机构年营收 **`≤$10M USD`** 时免费商用，超线须签付费商业许可 | 初创团队留存年度营收档案，超线企业提前采购商业授权 |
| **L16** | `boson-ai/higgs-audio`（Higgs v2 & TTS 3） | Apache-2.0 / 自定义 | **社区用户数与非商用权重**：v2 社区许可限 `≤100k` 年活用户并叠压 Llama 3 条款；TTS 3 为研究非商用（创作者免费授权须署名，API/生产须付费） | 商用合成与 API 服务须采购 Boson AI 授权或换 Apache-2.0 替代 |
| **L17** | `Stability-AI/stable-codec` & `stable-audio-tools` | MIT / Community | **Stability 社区营收红线**：代码 MIT，但预训练权重受 **Stability AI Community License** 约束（免费商用限 **`<$1M ARR`**） | 年营收低于百万美元须先登记社区许可，超线须采购企业授权 |
| **L18** | `Tencent-Hunyuan/HunyuanVideo-Foley` | 混元社区协议 | **明确地域禁令与 MAU 上限**：混元社区协议**明确排除欧盟（EU）、英国（UK）与韩国（KR）**，并设 100M MAU 上限 | 面向欧英韩用户的全球化音视频产品不可直接使用其权重 |
| **L19** | `ThinkSound` / `TangoFlux` / `AudioX` | 研究 / CC-BY-NC-SA | **上游 VAE 与语料复合传染**：除自带非商用限制外，内嵌 **Stable Audio VAE** 并训练于含 BBC SFX NC 分片的 **WavCaps** | 仅作 V2A/T2A 学术对照，商用须换洁净 VAE 与商业音效语料重训 |
| **L20** | `SongBloom` | **MIT-NC（中途改签）** | **事后收紧许可**：发布后曾由 Apache-2.0 切换为 **`MIT-NC`**，且上游 GitHub 仓于 2026-12-08 实测返回 404 | 锁表固定提交哈希并定期复核上游 `LICENSE`，勿轻信历史宣传稿 |
| **L21** | `nyrahealth/CrisperWhisper`（v1 & v2.0） | MIT / 自定义 | **临床研究与商用权重隔离**：推理代码 MIT，标准权重受 **Nyra Health Non-Commercial Research License** 约束 | 仅限逐字时间戳学术研究，商业临床部署须采购 Pro 授权 |
| **L22** | `Supertonic-3` / `KittenTTS v2` / `NeuTTS` / `Pocket-TTS` | MIT / Apache-2.0 | **端侧轻量化 TTS 权重分化**：`Supertonic` 为 **Open RAIL-M**；`KittenTTS v2` 为 **Stellon Community License**；`NeuTTS` 分裂为 `Air`（Apache-2.0）与 `Nano/2E`（`<$5M` 营收限）；`Pocket-TTS` 为门控 **CC-BY-4.0** | 端侧商用零风险优先选 `NeuTTS Air`、`Kokoro-82M` 或合规门控 `Pocket-TTS` |
| **L23** | `Plachtaa/seed-vc`（`arXiv:2411.09943`） | **`GPL-3.0`** | **强传染 Copyleft（`strong_copyleft`）**：链接或打包进闭源商业 SaaS/客户端将触发强制开源共享义务；锁表独立归入 `strong_copyleft` 层级 | 闭源商业软件不可直接内嵌；需通过独立进程边界评估或换 Apache-2.0 变声模型 |
| **L24** | `XTTS-v2` / `VoiceCraft` / `AudioSkills-XL` / 分片混用 | CPML / OneWay NC | **非商用公模与数据集分片传染**：`XTTS-v2` 与 `VoiceCraft` 权重属 **CPML 非商用**；`AudioSkills-XL` 属 **NVIDIA OneWay NC**；未拆分的 `Emilia`、含 SA 的 `People's Speech` 与带噪 `LibriMix`（WHAM! NC）均致分片传染 | 数据管线编译许可准入清单，入库前自动拦截 CPML、OneWay NC、SA 与带噪 WHAM! 分片 |
| **L25** | `Google HeAR` / `BirdNET 3.0+` / `NatureLM-audio` / `Audio2Face-3D-SDK` | 临床 / 保护 / 自定义 | **垂直领域专用合规条款**：`HeAR` 门控 **HAI-DEF** 临床协议；`BirdNET 3.0+` 为 **Apache-2.0 + AUP**（旧版 `≤2.4` 为 CC-BY-NC-SA-4.0）；`NatureLM-audio` 为 NC-SA + Llama-3.1；`Audio2Face-3D-SDK` 含情绪识别合规限制 | 医疗模型须走监管审批；生物声学升级 BirdNET 3.0+；数字人遵守情绪识别地域法规 |

![图68 开源音频栈四层许可合规风险矩阵与阻断路径](../figures/fig68_ch13_license_4layer_risk.png)

读图 68 时，可对照实验 `E13-10` 与 `E13-11` 的自动化闸门审计输出。在商用 Pipecat 栈测试中（`E13-10`），8 组常见开源搭配有 **5 组被四层闸门精确拦截（`BLOCK`）**：`Qwen2.5-Omni-3B`、`F5-TTS`、Pipecat 中错用的 `livekit-turn-detector`、`LivePortrait` 与 `Parakeet + Sortformer`。

需注意，`E13-10` 中被拦截的 `Sortformer` 对应早期离线 v1 非商用 checkpoint，若升级为 `L04` 纠偏后的 `Streaming Sortformer v2/v2.1` 则可商用放行；同期测试中，`Qwen2.5-Omni-7B`、`Qwen3-TTS-12Hz + AudioSeal` 与 `smart-turn-v3 + silero-vad` 3 组顺利通过。

而在策略边界扫描（`E13-11`）中，同一款 `LTX-2` 在年营收 300 万美元时为 `WARN`，跨过 1,000 万美元后立即转为 `BLOCK`；同一款 `livekit-turn-detector` 切回 LiveKit 框架则从 `BLOCK` 放宽为框架绑定 `WARN`。把这类规则写进 CI 准入脚本，远比上线前夕临时翻法务邮件可靠。

---

<a name="sec-13-6"></a>

## 13.6 硬约束帕累托选型树与四大真实工程场景验收

<a name="sec-13-6-1"></a>

### 13.6.1 两步选型法：硬约束闸门 → 多目标帕累托前沿

工程评审中常见的失误，是用一张“精度 40% + 延迟 30% + 成本 30%”的主观加权打分表给所有模型排总分。主观加权的隐患在于它允许**不可接受的致命短板被其他高分掩盖**：例如一款内存高达 6.5 GiB 的模型，哪怕音质拿满分，在仅剩 3 GiB 可用内存的智能手机上照样会直接闪退；一款非商用权重的模型，哪怕字错率再低，也无法合法签发给商业客户。

因此，规范的系统选型应当拆成严格先后两步。记候选集合为 $\mathcal{C}$，所有不可妥协的硬约束（商用四层许可通过、首包延迟上限、显存/内存红线、单分钟成本预算、离线驻留要求等）构成指示集 $\mathcal{G}(x) = \{g_r(x) \le 0\}_{r=1}^R$，拟联合优化的 $K$ 项业务目标（统一化为极小化向量 $\mathbf{f}(x) \in \mathbb{R}^K$，越大越好项取负号）为 $\mathbf{f}$。第一步先构造可行集 $\mathcal{F}$，第二步在 $\mathcal{F}$ 上提取**帕累托非支配前沿** $\mathcal{P}^*$：

$$
\begin{aligned}
\mathcal{F} &= \left\{x \in \mathcal{C} \;\middle|\; \forall r \in \{1,\dots,R\},\; g_r(x) \le 0\right\}, \\
\mathcal{P}^* &= \left\{x \in \mathcal{F} \;\middle|\; \nexists\, y \in \mathcal{F}\ \text{s.t.}\ \mathbf{f}(y) \le \mathbf{f}(x)\ \land\ \mathbf{f}(y) \neq \mathbf{f}(x)\right\}
\end{aligned}
\tag{13-10}
$$

任何被可行集内其他方案在全部目标上同时压制（严格支配）的候选者，都应直接淘汰；唯有留在前沿 $\mathcal{P}^*$ 上的少数方案，才值得由产品、算法与财务团队结合具体业务偏好做最终拍板。

![图129 硬约束过滤与多目标帕累托系统选型决策树](../figures/fig129_concept_selection_decision_tree.png)

<a name="sec-13-6-2"></a>

### 13.6.2 四大真实工程场景的帕累托选型与 2026-12 成本验收

在进入具体场景前，先摘取 2026 年 12 月生产级语音架构在 5 分钟 10 轮标准通话下的四档帕累托成本锚点（完整逐项价目表、多轮 $O(K^2)$ 复利推导与延迟预算详归[第 10 章 §10.4](10_voice-agent-engineering.md#sec-10-4)及 [`2026-12.json`](../reports/snapshots/2026-12.json)）：

| 成本梯队（2026-12 同口径锚点） | 代表方案与单分钟成本（美元/分） | 选型关键边界 |
|---|---|---|
| **级联语音栈** | 廉价 WebRTC `0.016～0.020`；标准 SIP/PSTN `0.035～0.046` | 串行延迟高；打断预合成浪费再增 15%～35% |
| **按 token/按量原生 S2S** | `gemini-4-live` `~0.023`；`gemini-3.8-live` `0.0423`；`Nova 2 / 2.5 Sonic` `0.025～0.042`（2.5 扩至 256K） | Live API 无前缀缓存，长通话须开滑窗压缩 |
| **高阶实时商用 API** | `gpt-live-1.1` 活跃 `0.050`/待机 `0.020`；`Grok Voice 3.0` / `Voxtral 3` `≤0.080`；`gpt-realtime-2.1` 缓存 `0.0431～0.110` / 失缓 `0.152～0.470+` | 改动系统前缀即触发 $O(K^2)$ 全价重计费暴涨 3.5$\times$～8$\times$ |
| **自建 GPU 集群（H100，35% 利用率）** | `vLLM-Omni` FP8 算力 `0.0033～0.0048`（含传输约 `0.006`）；`PersonaPlex-7B` FP16 `0.0333～0.0417` | 计入 1.5 万美元/月 MLOps 人力后，需 **27.8 万～107.1 万分/月** 达盈亏平衡 |

另需记录一项生命周期变更：Hume AI EVI 与 Octave TTS API 已于 2026-11-13 永久停服，不再纳入现行工程选型。

结合上述实测边界与实验 `E13-12`、`E13-13` 的硬约束求解器，我们逐一剖析四大典型工程场景：

**场景 A：Sub-300 ms / 低延迟商业客服实时语音智能体**（对应 `E13-12` 的 `S1`）。硬约束设为：四层商用许可通过、TTFA $\le 400\ \mathrm{ms}$、单分钟成本 $\le 0.08$ 美元、任务完成度 $\ge 70\%$；联合目标为最小化延迟、最小化单分钟成本、最大化任务精度。硬约束闸门直接淘汰了未启用缓存的 `gpt-realtime-2.1`（成本 `0.152` 美元/分钟超限）、传统标准 PSTN 级联（串行延迟 580 ms 超限）以及非商用权重的 `Freeze-Omni`。

帕累托前沿的三个胜出方案形成清晰三极：**`gemini-4-live`**（0.023 美元/分、Tau Voice v2 79.6%、390 ms）、**`gpt-live-1.1`**（0.050 美元/分、81.7%、320 ms）与高呼量专属的 **自建 FP8 `vLLM-Omni`**（234 ms、0.006 美元/分算力，仅建议月呼量超 30 万～50 万分钟时选用）。验收必跑 FDB v3、$\tau^3$-Voice、JSON 校验与双声道独立裁判。

**场景 B：完全离线手机端侧多模态助手**（对应 `E13-12` 的 `S2`）。硬约束设为：四层商用许可通过、零网络完全离线、运行内存 $\le 3.0\ \mathrm{GiB}$、单块推理耗时 $\le 100\ \mathrm{ms}$；联合目标为最小化内存、最小化单块延迟、最大化能力分。硬约束迅速淘汰了云端方案（违背离线）、6.5 GiB 的 `MiniCPM-o 4.5 Q4`（适合桌面/旗舰工作站或 `llama.cpp-omni` 笔记本，超出 3 GiB 手机预算）以及非商用的 `Qwen2.5-Omni-3B`。

留下的三条帕累托前沿各擅胜场：**`Sherpa-ONNX (Parakeet + Kokoro-82M + Silero VAD + Smart-Turn)`**（内存仅 0.9 GiB、单块 28 ms，适合中低端手机与极致续航）、**`Gemma 3n E2B LiteRT`**（2.0 GiB、49 ms，但需接受 Gemma 自定义 AUP）与 **`Gemma 4 Edge INT4`**（2.6 GiB、55 ms、纯 Apache-2.0 且能力分最高）。端侧编解码若需自配流式还原，优先选用 **T-Mimi** 混合精度方案（末两层加线性头留 FP32，Galaxy S22 单 80 ms 块仅 4.4 ms）。

**场景 C：演播室级多语零样本商用配音 TTS**（对应 `E13-13` 的 `S3`）。硬约束设为：四层商用许可洁净（排除一切 Emilia NC 遗传权重）、Seed-TTS-Eval 英语 WER $\le 2.20\%$、中文 CER $\le 1.30\%$；联合目标为最小化英语 WER、最小化中文 CER 与最小化首包延迟。闸门立刻淘汰了因 Emilia 数据遗传或 NC 权重而不可商用的 `F5-TTS` 与 `Voxtral-4B-TTS`，以及字错率偏高的早期 `CosyVoice 2`。

在三维基础目标下，**`Qwen3-TTS-12Hz-1.7B`**（EN 1.24%、ZH 0.77%、97 ms TTFA，Apache-2.0）与 **`CosyVoice 3`**（ZH 0.71%、`test-hard` 5.83%，Apache-2.0）构成双帕累托前沿；而 **`VoxCPM2`（48 kHz）** 在此三维上虽被前两者支配，一旦追加“原生 48 kHz 广电带宽”或“中文 `SIM-o` 0.795”第四维度，它便立即跃入前沿。

面向欧盟与国内商业分发时，还须在管线末端接入全 MIT 许可的 **`AudioSeal`** 隐式神经水印，以满足 EU AI Act 第 50 条与 GB 45438-2025 合规标识要求（详归第 16 章）。

**场景 D：隐私敏感企业级会议室转写与说话人日志**（对应 `E13-13` 的 `S4`）。硬约束设为：私有化本地部署零上云、四层商用许可洁净、Open ASR 英语平均 WER $\le 7.50\%$；联合目标为最小化 WER、最大化吞吐 RTFx。闸门自动拦截了云端 `GPT-4o-Transcribe` 以及搭配旧版非商用离线 `Sortformer v1` 的混合方案；在可行集内，`Whisper-large-v3`（7.44% WER、145.51$\times$ RTFx）被新一代模型严格支配淘汰。

最终的帕累托前沿由三条开源私有化路线组成：**`Qwen3-ASR-1.7B`**（精度最高 5.59%，中英多方言全能）、**`Canary-Qwen-2.5B`**（5.63% / 418.28$\times$，`CC-BY-4.0`）与 **`Parakeet-TDT-0.6B v2`**（6.05% / 3,386.02$\times$，适合低成本海量录音批处理）。

说话人日志模块可选用商用洁净的 **`Streaming Sortformer v2 / v2.1`**（`CC-BY-4.0` / `NVIDIA Open Model License`，见 `L04` 纠偏）或经授权接入的 **`pyannote-audio`**（`3.1` MIT / `community-1` CC-BY-4.0），CI 须托管 `HF_TOKEN` 且声纹处理须遵守 BIPA / GDPR 第 9 条同意规则；验收统一采用 **MeetEval `cpWER`** 与中英混读 `MER`。

<a name="sec-13-6-3"></a>

### 13.6.3 实践者六类系统上线前最小必测清单

最后将上述基准、客观指标与盲听协议浓缩为一张六类系统的最小必测清单，便于团队直接贴入研发评审模板：

| 待交付系统类型 | 最小必跑基准栈（2026 收敛标准） | 核心客观与自动指标 | 不可省略的人类与合规验收 |
|---|---|---|---|
| **ASR 语音识别** | Open ASR（修订 9 集含 `URGENT24`）+ FLEURS + AMI/CHiME-8 + 中文 4 集 | 原始与归一化双套 **WER/CER/MER**、**cpWER**、**RTFx** | 金融/医疗 ITN 专有名词抽检 + 静音循环幻觉核查 |
| **零样本 / 表现力 TTS** | Seed-TTS-Eval + **CV3-Eval** + EmergentTTS-Eval + **InstructTTSEval** + TTSDS2 | WER/CER、**WavLM `SIM-o`**、TTSDS2、Audiobox Aesthetics（CE/PQ） | 同面板盲听 **CMOS / SMOS** + `L01–L25` 许可 + 水印核验 |
| **音频理解与推理 LALM** | MMAU-Pro + MMAR + **MMSU** + SAKURA + HalluAudio + **WildSpeech-Bench** + **IFEval-Audio** + DEAF | 分层/多跳准确率、幻觉 F1、DEAF 声学忠实度、格式抗遗忘差值 | 纯文本 vs 含音频消融差值 + 量化情感退化探针 |
| **实时全双工 Voice Agent** | Full-Duplex-Bench v2/v3 + $\tau^3$-Voice + VoiceAgentBench + **Real-Time Audio Tool Bench** + **Audio2Tool** + **Audio MultiChallenge** + **AudioTrust** + CAVA | **TOR**、止语/响应 p50 & p95 延迟、TS/PF、**$\mathrm{pass}^k$** | 双声道边缘录音独立裁判 + 实时交互盲测（Talk Arena） |
| **全模态音视频与长音频 LM** | OmniBench + WorldSense + Daily-Omni + **AV-Odyssey** + **OmniVideoBench** + Video-MME（标明模式）+ OVO-Bench + BLAB / AudioMarathon / **VoiceGiraffe**（长音频） | 模态消融准确率、因果流式主动触发 F1、超长单段多跳检索 | 避免混比 `w/ sub` 与 `w/ audio` + 跨模态幻觉抽检 |
| **音乐 / 音效 / 增强 / 防伪 / 生物声学** | AudioCaps + MusicCaps + SongDescriber + **URGENT 2026** + **ASVspoof 5** + **BEANS-Next** | **`fadtk` $\mathrm{FAD}_\infty$**（CLAP/EnCodec）、KLD（PaSST）、Audiobox Aesthetics、**Synchformer DeSync**、EER / minDCF | **MUSHRA**（含隐藏参考与 3.5/7 kHz 低通锚点）+ `L17–L25` 许可审查 |

> **工程路线（Track B）收官与实战贯通 → Layer-2 毕业工坊 [`HB-07`](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)**
>
> 完成第 13 章标志着本教程核心工程实践路线（Track B）的知识闭环。欲将第 9～13 章的全双工编排、数据清洗、`vLLM-Omni` / `llama.cpp` 量化服务、`L01–L25` 许可闸门与端到端 SFT/RLAIF 微调串联为可运行工程，请直接进入三工坊实战手册 [`HB-07`](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)——涵盖 Workshop 1（300 ms 全双工 Voice Agent）、Workshop 2（量化推理与四层许可门禁）与 Workshop 3（Omni SFT + LoRA + RLAIF 闭环）。

---

<a name="sec-13-7"></a>

## 13.7 [★★ 进阶选读] Bradley-Terry 极大似然置信区间、代理校准与非半正定 FAD

> 本节面向算法研究员与评测平台构建者，深入补全在线竞技场（TTS-Arena-V2、Speech Arena、Talk Arena）、代理指标校准以及高维分布指标 $\mathrm{FAD}_\infty$ 的底层数学推导与数值避坑细节。工程读者首遍可跳过，待自建内部盲听排行榜或生成评测管线时按需回查。

<a name="sec-13-7-1"></a>

### 13.7.1 五步法推导：Bradley-Terry 极大似然估计与自助法 95% 置信区间

**第一步：统计直觉**。国际象棋式的在线动态 Elo 排名存在一个致命弱点：同一批胜负记录如果打乱先后顺序输入，算出的分数就会不同。现代语音盲听竞技场（如 Talk Arena 与 Speech Arena）改用 **Bradley-Terry 成对比较模型**，将全部历史盲听投票一次性投入极大似然估计（MLE），求出顺序无关的全局最优隐含实力值，再通过自助法（Bootstrap）重采样给出 95% 置信区间，明确标出哪两个模型真正拉开了统计差距、哪两个模型仍处于统计并列区。

**第二步：极小手算玩具例**。考虑最简单的双模型盲听对决（$M = 2$）：模型 0 胜模型 1 计 $W_{01} = 30$ 场，模型 1 胜模型 0 计 $W_{10} = 10$ 场，总场次 $N_{01} = 40$。

设零和约束 $\beta_0 + \beta_1 = 0$，令预测胜率等于经验胜率 $\sigma(\beta_0 - \beta_1) = 30/40 = 0.75$，解得 $\beta_0 - \beta_1 = \ln 3 \approx 1.098612$，故 $\hat{\beta}_0 = +0.549306$、$\hat{\beta}_1 = -0.549306$。代入 400 分制 Elo 映射得 $\hat{R}_0 - \hat{R}_1 = \frac{400}{\ln 10}\ln 3 \approx \mathbf{190.85}$ 分（基准 1000 下为 `1095.4` 与 `904.6`）。

**第三步：零跳步推导与严格凹性证明**。设共有 $M$ 个待评模型，隐含实力向量为 $\boldsymbol{\beta} = (\beta_1, \dots, \beta_M)^\top \in \mathbb{R}^M$。模型 $i$ 在盲听中击败模型 $j$ 的概率由逻辑斯蒂函数定义，并与传统 400 分制 Elo $R_i$ 建立精确的一一线性映射：

$$
P(i \succ j) = \sigma(\beta_i - \beta_j) = \frac{1}{1 + \exp\!\big(-(\beta_i - \beta_j)\big)} = \frac{1}{1 + 10^{(R_j - R_i)/400}}
\tag{13-11}
$$

对比两式分母的指数项，直接由 $10^{(R_j - R_i)/400} = \exp\!\big(\frac{\ln 10}{400}(R_j - R_i)\big)$ 解出标准 Arena Elo 换算式（其中 $R_0 = 1000$ 为锚定均值）：

$$
R_i = R_0 + \frac{400}{\ln 10}\left(\beta_i - \frac{1}{M}\sum_{k=1}^{M}\beta_k\right)
\tag{13-12}
$$

记 $W_{ij}$ 为模型 $i$ 击败模型 $j$ 的次数，$N_{ij} = W_{ij} + W_{ji}$ 为二者总交手次数，$w_i = \sum_{j \neq i} W_{ij}$ 为模型 $i$ 的观测总胜场。加入可选的微小岭正则 $\lambda \ge 0$（防止全胜或全败导致参数发散至 $\pm\infty$），总对数似然函数为：

$$
\ell(\boldsymbol{\beta}) = \sum_{i=1}^{M}\sum_{j \neq i} W_{ij}\,\ln \sigma(\beta_i - \beta_j) - \frac{\lambda}{2}\|\boldsymbol{\beta}\|_2^2
\tag{13-13}
$$

利用 $\frac{\mathrm{d}}{\mathrm{d}z}\ln\sigma(z) = 1 - \sigma(z)$ 与 $\sigma(-z) = 1 - \sigma(z)$，对任意 $\beta_i$ 求一阶偏导与二阶海森矩阵 $\mathbf{H}$：

$$
\begin{aligned}
\frac{\partial \ell}{\partial \beta_i} &= \sum_{j \neq i}\Big[W_{ij}\big(1 - p_{ij}\big) - W_{ji}\,p_{ij}\Big] - \lambda \beta_i = w_i - \sum_{j \neq i} N_{ij}\,p_{ij} - \lambda \beta_i, \\
H_{ii} &= -\sum_{j \neq i} N_{ij}\,p_{ij}(1 - p_{ij}) - \lambda, \qquad
H_{ij} = N_{ij}\,p_{ij}(1 - p_{ij})\quad (i \neq j)
\end{aligned}
\tag{13-14}
$$

其中 $p_{ij} = \sigma(\beta_i - \beta_j)$。注意 $-\mathbf{H}$ 是一个边权非负的加权图拉普拉斯矩阵加上 $\lambda \mathbf{I}$：对任意非零向量 $\mathbf{v} \in \mathbb{R}^M$，有 $\mathbf{v}^\top(-\mathbf{H})\mathbf{v} = \frac{1}{2}\sum_{i \neq j} N_{ij} p_{ij}(1-p_{ij})(v_i - v_j)^2 + \lambda\|\mathbf{v}\|_2^2 \ge 0$。

因此 $\ell(\boldsymbol{\beta})$ 是**严格凹函数**（在零和约束与比较图强连通条件下存在唯一全局极大值）。令 $\lambda = 0$ 时一阶最优性条件 $\nabla \ell(\hat{\boldsymbol{\beta}}) = \mathbf{0}$ 给出优美的守恒解释：在 MLE 最优点，每个模型的预测总胜场 $\sum_{j \neq i} N_{ij}\hat{p}_{ij}$ 精确等于其历史观测总胜场 $w_i$。

**第四步：规范固定牛顿求解与自助法 95% 置信区间**。由于 $-\mathbf{H}$ 在 $\lambda = 0$ 时以全 1 向量 $\mathbf{1}$ 为一维零空间，工程求解只需给 $-\mathbf{H}$ 加上秩一规范固定项 $\frac{1}{M}\mathbf{1}\mathbf{1}^\top$ 即可执行阻尼牛顿迭代，5～8 步便可收敛至机器精度。

进一步对原始 $N_{\mathrm{match}}$ 条胜负记录做 $B$ 次非参数自助法重采样，每次重解 MLE 得 $\{\hat{R}_i^{(b)}\}_{b=1}^B$，取其 $\alpha/2$ 与 $1-\alpha/2$ 分位数作为模型 $i$ 的 $(1-\alpha)$ 置信区间：

$$
\mathrm{CI}_{1-\alpha}(R_i) = \left[Q_{\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right),\;\; Q_{1-\alpha/2}\!\left(\{\hat{R}_i^{(b)}\}_{b=1}^{B}\right)\right]
\tag{13-15}
$$

**第五步：数值自检与连通性失效边界**。在实验 `E13-14` 的 6 模型 600 场模拟竞技场中，阻尼牛顿法将梯度无穷范数压至 **`1.18e-14`**；6 模型 Elo 分别为 `[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]`，200 次自助法 95% 置信区间宽度约 `84.8～92.8` 分。借此一眼即可判断：榜首（`1177.3`）与第二名（`1068.0`）置信区间完全分离（统计显著领先），而刻意接近的二、三名（`1068.0` vs `1051.6`）置信区间大幅重叠（不可据此声称统计胜出）；若比较图不连通或存在全胜/全败孤立模型，无正则 MLE 会发散至无穷，必须开启岭正则 $\lambda > 0$。

<a name="sec-13-7-2"></a>

### 13.7.2 代理指标的校准曲线与天花板失效诊断

即便离线研发阶段必须使用 UTMOS、SCOREQ 或 Audiobox Aesthetics 做快速迭代，也应当在每次大版本评审前，用一小批（100～200 条）真实盲听结果检验代理分数 $\hat{y}$ 与人类真值 $y$ 的**秩相关性**——包括斯皮尔曼等级相关系数 $\rho_S$ 与肯德尔和谐系数 $\tau_a$——并绘制分段校准曲线。

在实验 `E13-15` 的 8 系统全区间测试中，UTMOS 看似拥有不错的全局相关性（$\rho_S = \mathbf{0.7619}$，线性校准 RMSE 为 `0.2324`）。但把镜头拉近到最关键的前 4 名近真人高保真系统（MOS `4.06～4.65`）时，过度平滑的单调合成系统在 UTMOS 上反倒拿到最高分 `4.38`，而真实人类参考仅得 `4.18`。

结果前 4 名区间内 UTMOS 的 $\rho_S$ 与 $\tau_a$ 双双坍缩为 **`-1.0000`**（完全逆序），线性校准误差恶化至 **`0.3051`**。同期分布距离指标 TTSDS2 在全局达 $\rho_S = \mathbf{0.9762}$，在前 4 名高保真区间仍保持 **$\rho_S = +1.0000$**。这一实证再次印证了红线二：对接近真人水准的系统做微调，只追 UTMOS 往往越调越“发闷发平”。

<a name="sec-13-7-3"></a>

### 13.7.3 无偏 $\mathrm{FAD}_\infty$ 外推与非半正定矩阵平方根陷阱

Fréchet 音频距离（FAD，`arXiv:1812.08466`）将参考集与生成集的音频嵌入分布近似为两个 $d$ 维多元高斯分布 $\mathcal{N}(\boldsymbol{\mu}_r, \boldsymbol{\Sigma}_r)$ 与 $\mathcal{N}(\boldsymbol{\mu}_g, \boldsymbol{\Sigma}_g)$，度量二者之间的平方 2-Wasserstein 距离：

$$
\mathrm{FAD} = \|\boldsymbol{\mu}_r - \boldsymbol{\mu}_g\|_2^2 + \operatorname{Tr}\!\left(\boldsymbol{\Sigma}_r + \boldsymbol{\Sigma}_g - 2\!\left(\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g\right)^{1/2}\right)
\tag{13-16}
$$

实际计算式 `(13-16)` 时存在两项陷阱。第一项是**非半正定矩阵平方根复数污染**：虽然 $\boldsymbol{\Sigma}_r \boldsymbol{\Sigma}_g$ 与对称阵 $\mathbf{M} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$ 共享非负实特征值，但当 $n \le d$ 或出现舍入误差时，直接求非对称积平方根会因 $-10^{-16}$ 级负特征值产生虚假复数虚部。

稳健做法是先做对称特征分解求 $\boldsymbol{\Sigma}_r^{1/2}$，记 $\mathbf{A} = \boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$，再构造严格对称化矩阵 $\mathbf{M} = \frac{1}{2}(\mathbf{A} + \mathbf{A}^\top)$ 并对其特征值截断 $\lambda_k^+ = \max(\lambda_k, 0)$。

随后以 $\sum_{k=1}^d \sqrt{\lambda_k^+}$ 取代朴素矩阵平方根迹，即可保证结果严格实值非负（微扰分析与 Bures-Wasserstein 证明详见附录 C §21.3）。

第二个是 **`fadtk`（`arXiv:2311.01616`）揭示的小样本 $O(d/n)$ 正偏陷阱**：样本协方差矩阵的有限样本估计误差会系统性拉高 FAD 读数，样本越少偏置越大。Gui 等人提出在递增子样本规模 $n_1 < n_2 < \dots < n_K$（建议进入 $n \ge 5d$ 渐近线性区）上重复计算样本 FAD，再对 $1/n$ 执行线性回归并外推至 $1/n \to 0$ 得到渐近无偏估计 $\mathrm{FAD}_\infty$：

$$
\widehat{\mathrm{FAD}}(n) \approx \mathrm{FAD}_\infty + \frac{c}{n}
\tag{13-17}
$$

在实验 `E13-16`（12 维高斯真值 $\mathrm{FAD} = \mathbf{1.2500}$）中，仅用 40 条小样本计算的朴素 FAD 高达 **`3.9252`**（正偏 **`+2.6752`**，误差超 200%）；样本扩至 800 条时回落至 `1.4647`。

沿 $n \in \{100, 160, 250, 400, 800\}$ 执行式 `(13-17)` 线性外推（拟合优度 $R^2 = \mathbf{0.9975}$），得到的 $\mathrm{FAD}_\infty = \mathbf{1.3058}$ 将绝对误差压缩至 **`0.0558`**（降幅达 98%）。同时在极端秩亏测试（$n = 8 < d = 12$）中，对称半正定截断成功吸收了 `-8.08e-16` 级浮点微负特征值，稳定输出有限实数 `12.1162`。

> **本节失效边界**：若在比较图不连通（存在从未直接或间接交手的孤立模型子群）时直接求解无正则 Bradley-Terry MLE，解会发散至无穷大；若在 $n < 5d$ 的强非线性小样本区强行套用 $1/n$ 直线外推 $\mathrm{FAD}_\infty$，高阶曲率会使截距系统性低估真值。

---

<a name="sec-13-8"></a>

## 13.8 本章失效边界总账与 16 道零 GPU 动手练习（E13-01 ～ E13-16）

<a name="sec-13-8-1"></a>

### 13.8.1 本章核心机制的一句话可证伪失效边界总账

把任何数据集、评测榜单、打分脚本或选型结论写入上线评审报告前，请逐条核对以下八条可证伪判据：

1. **单边或不安全文本归一化污染 WER**：若参考与假设未按同一归一化规则处理、或把英文空格正则直接套用于中英混读语料，语义完全一致的转写也会产生超 40 个百分点的虚假 WER（须双边同步归一化并加报 MER）。
2. **说话人标签漂移毁坏多说话人 WER**：在多说话人会议转写中直接按输出通道编号比对而不做最小置换搜索，仅标签互换即可令 4% 真实误差膨大至 70% 以上（须用 MeetEval `cpWER`）。
3. **跨听测面板直接拼贴绝对 MOS**：将同一待测语音放入不同质量分布的听测面板，范围均衡化偏置会凭空制造逾 0.5～0.8 分的绝对 MOS 漂移（跨系统比较须限于同面板盲听 CMOS / MUSHRA 或竞技场置信区间）。
4. **`SIM-r` 编解码染色引发排位反转**：用编解码器重合成提示音代替原始提示音计算说话人余弦相似度时，共享染色分量 $\beta_{\mathrm{col}}^2$ 会人为抬高高失真编解码器的分数，导致其反超更保真的系统（跨模型对比只用 `SIM-o`）。
5. **高保真区 UTMOS 失真与 Audio-LLM 裁判声学盲区**：当语音质量跨过 MOS 4.1 逼近真人时，UTMOS 与真实人类偏好的秩相关可转为负值；而文本主导的 Audio-LLM 裁判在声学-文本冲突题上文本劫持率超 80%，且单向成对比较易受首位顺序偏置扭曲。
6. **按窗长而非帧移归一化 RTF 制造虚假实时**：流式滑窗模型若误用窗长 $D_{\mathrm{win}}$ 替代新增帧移 $D_{\mathrm{hop}}$ 作分母计算 RTF，会将真实算力负载低估 $D_{\mathrm{win}} / D_{\mathrm{hop}}$ 倍，使高并发下已然卡顿（$\mathrm{RTF}_{\mathrm{hop}} > 1$）的系统呈现虚假达标。
7. **仅审代码根许可遗漏四层阻断**：在开源语音栈中跳过权重层、训练数据遗传层（如 Emilia NC）或内嵌依赖层（如 InsightFace NC、LiveKit 框架锁定、TEN 竞业条款）的任一层检查，均会直接触发商业上线合规阻断。
8. **小样本 FAD 正偏与主观加权掩盖硬约束**：在样本数不足 $5d$ 时直接报告未外推的原始 FAD 会引入超 100% 正偏；而在选型阶段跳过硬约束闸门直接做线性加权打分，会让超内存、超延迟或不合规方案混入候选榜首。

<a name="sec-13-8-2"></a>

### 13.8.2 本章 16 道零 GPU 动手练习（`E13-01` ～ `E13-16`）

在仓库根目录执行以下命令，可在普通笔记本 CPU 上约 0.15 秒内一次性复现全部 16 道确定性实验（固定随机种子 `seed=2026`），核心算法位于 `codes/chapters/ch13/core/wer_normalizer_traps.py`：

```bash
.venv/bin/python -m codes.chapters.ch13.chapter13_experiments
```

| 练习层级 | 题号范围 | 核心训练主题 |
|---|---|---|
| **基础与核心练习** | [E13-01](#e13-01)～[E13-13](#e13-13) | 最小编辑距离与文本归一化陷阱、混读 `MER` 与多说话人 `cpWER`、跨面板 MOS/CMOS、`SIM-o`/`SIM-r` 染色、裁判偏置、$\mathrm{pass}^k$、流式 RTF、四层许可闸门与硬约束帕累托选型 |
| **★ 进阶与前沿延伸练习** | [E13-14](#e13-14)～[E13-16](#e13-16) | Bradley-Terry 极大似然与自助法 95% 置信区间、代理指标校准与近真人天花板秩反转、无偏 $\mathrm{FAD}_\infty$ 外推与秩亏半正定截断 |

<a id="e13-01"></a>

#### E13-01：最小编辑距离 WER / CER 与静音循环幻觉上界

**题目**：在式 `(13-2)`～`(13-4)` 下，比较参考句 `"we test clean speech models on real data"` 与假设句 `"we build clean speech on real audio data"`，求最优对齐下的 $N_{\mathrm{ref}}, N_C, N_S, N_D, N_I$ 及 WER。若 2 词参考 `"hello world"` 之后被模型循环插入 4 遍 `"thank you"`，其 WER 是多少？再对 7 字中文参考 `"今天天气非常好"` 与假设 `"今天气非常的好"` 求 CER。

**参考答案**：8 词对照的唯一最小编辑路径包含 6 处精确匹配、1 处替换（`"test"` $\to$ `"build"`）、1 处删除（`"models"`）与 1 处插入（`"audio"`），满足 $N_C + N_S + N_D = 6 + 1 + 1 = 8 = N_{\mathrm{ref}}$，故 $\mathrm{WER} = (1 + 1 + 1)/8 = 0.375$（37.5%）。

静音循环样本仅有 $N_{\mathrm{ref}} = 2$，却产生 $N_I = 8$ 次额外插入，给出 $\mathrm{WER} = 8/2 = 4.0$（400%）；中文 7 字样本删 `"天"`、插 `"的"`，得 $\mathrm{CER} = 2/7 \approx 0.2857$（28.57%）。工程上 WER 无上界，单条静音幻觉即可拉爆整库微平均指标，评测时应结合截断率与单句异常分布联合审计。

<a id="e13-02"></a>

#### E13-02：Whisper 文本归一化器五大陷阱与单边错配偏差

**题目**：在含 5 条英语样例的评测集上（含货币年份、缩略连字符、英美拼写、百分比及 1 处错词 `"Boston"` $\to$ `"Austin"`），对比原始未归一化、基础小写去标点、Whisper 风格双向归一化与“仅归一化假设句”四种口径的微平均 WER，并计算口径差异。

**参考答案**：5 条样例中真正存在语义错误的仅 1 词，但不同归一化策略给出的微平均 WER 截然不同：原始文本为 62.50%，基础去标点降至 44.12%，双向 Whisper 风格归一化收敛至精确的 3.03%（$1/33$）。若仅对假设句做归一化而保留原始参考句，单边错配反而使微平均 WER 飙升至 71.88%。

原始口径与 Whisper 口径相差 59.47 个百分点，单边错配与规范双向口径更相差 68.84 个百分点。工程启示在于：跨模型对比 ASR 榜单前，必须对参考与假设施用完全相同的归一化器并公开规则版本，否则格式差异会彻底掩盖模型真实识别差距。

<a id="e13-03"></a>

#### E13-03：中英混读 MER 对比不安全英文正则与纯字符 CER

**题目**：先评测语义完全一致的中英混读句 `"我们今天用 Python 跑一个 Transformer 模型，效果很好。"` 与 `"我们今天用 python 跑一个 Transformer 模型, 效果很好"`，对比仅处理 ASCII 标点的英文正则 WER、保留标点的原始 CER 与中英混读 MER。再评测仅错一个英文词的 `"请打开 Whisper 模型"` $\to$ `"请打开 WavLM 模型"`，比较 CER 与 MER。

**参考答案**：对语义等价句，英文正则无法切分无空格汉字且漏滤全角标点，错误报告 40.0% 的 WER；保留标点的原始 CER 因中英文逗号与句号差异给出 9.09%；按“汉字逐字、拉丁逐词”切分且统一大小写与标点的 MER 精确给出 0.0%。

当仅错一个英文词 `"Whisper"` $\to$ `"WavLM"` 时，去空格共 12 字符的 CER 因逐字母计错（6 处编辑）被放大至 50.0%，而含 5 汉字与 1 英文词（共 6 单元）的 MER 如实记为 $1/6 \approx 16.67\%$。面向中英双语场景，应固定采用 MER 避免英文长词被字符口径过度惩罚。

<a id="e13-04"></a>

#### E13-04：多说话人会议 cpWER 的最小置换搜索

**题目**：按式 `(13-5)` 评测一段 3 人、共 25 词的会议转写。假设文本内容仅有一处错词（`"faster"` $\to$ `"lower"`），但说话人标签 `spk_A` 与 `spk_B` 在模型输出中整体互换。比较未做说话人置换的朴素 WER 与最小置换 `cpWER`，并写出最优置换下的替换、删除、插入计数。

**参考答案**：直接按原始标签顺序对齐时，`spk_A` 与 `spk_B` 的全部话语错位碰撞，导致未置换 WER 虚高至 72.0%，完全失去对转写精度的诊断价值。

遍历全部 $3! = 6$ 种说话人映射后，最优置换将参考 `spk_A`、`spk_B`、`spk_C` 分别对齐至假设 `spk_1`、`spk_0`、`spk_2`，总编辑距离坍缩为 1 处替换（$N_S = 1, N_D = 0, N_I = 0$），对应 $\mathrm{cpWER} = 1/25 = 4.0\%$。多说话人会议评测必须采用 `cpWER` 或其时间对齐变体，方可将聚类标签任意性与真实识别错误剥离。

<a id="e13-05"></a>

#### E13-05：红线一 —— 跨听测面板 MOS 锚点漂移对比同面板配对 CMOS

**题目**：设有 5 个语音系统，真实质量依次为 $[1.8, 2.5, 3.6, 4.3, 4.7]$，其中 2 号系统（真值 3.6）同时出现在弱锚点面板 $\{0, 1, 2\}$ 与强锚点面板 $\{2, 3, 4\}$ 中，每面板 30 名评委。计算 2 号系统在两面板下的绝对 MOS 均值与跨面板虚幻漂移，并与强锚点面板内配对比较（4 号减 2 号）的 CMOS 均值及 95% 置信半宽对比。

**参考答案**：受区间均衡偏置影响，评委倾向将当前面板内最优与最差样本向 $[1, 5]$ 两端拉伸。2 号系统在弱锚点面板高居榜首，录得 MOS 均值 3.818；移入强锚点面板垫底后，同一段音频的 MOS 骤降至 2.989，凭空产生 0.830 分的跨面板虚幻漂移。

反观同面板内 4 号与 2 号系统的成对比较，配对 CMOS 均值稳定为 $+1.345$，95% 置信区间半宽仅 $\pm 0.091$，显著确认两系统优劣。这证实不同论文或不同批次独立测得的绝对 MOS 不可直接横向相减，关键迭代应采用同面板配对 CMOS、MUSHRA 或盲听竞技场。

<a id="e13-06"></a>

#### E13-06：红线二 A —— `SIM-o` 与 `SIM-r` 染色膨胀及跨编解码器排位反转

**题目**：在 64 维单位超球面上模拟 120 句语音验证式 `(13-6)`～`(13-7)`。设高保真编解码器 A 参数为 $\alpha = 0.95, \gamma = 0.78, \eta = 0.60, \beta_{\mathrm{col}} = 0.10$，强染色编解码器 B 参数为 $\alpha = 0.72, \gamma = 0.66, \eta = 0.55, \beta_{\mathrm{col}} = 0.68$（噪声标准差均取 $0.06$）。求两者 `SIM-o` 与 `SIM-r` 均值及 B 的解析理论偏置，判断是否发生排位反转。

**参考答案**：以原始提示音为参考时，高保真编解码器 A 的 $\mathrm{SIM\text{-}o} = 0.7867$，明显领先强染色编解码器 B 的 $\mathrm{SIM\text{-}o} = 0.6019$。但改用各自编解码器重合成的提示音计算 `SIM-r` 后，A 仅微升至 $0.7911$，而 B 却因共享染色方向 $\beta_{\mathrm{col}} \mathbf{c}$ 在分子引入 $+\beta_{\mathrm{col}}^2$ 正项，暴涨至 $0.8609$。

代入式 `(13-6)`～`(13-7)` 得 B 的解析理论正偏为 $+0.2617$，与实验增量高度吻合，导致 `SIM-r` 排名彻底反转（B 反超 A）。工程落地中，跨模型与跨编解码器的音色相似度横向评测应一律以原始提示音口径 `SIM-o` 为准。

<a id="e13-07"></a>

#### E13-07：红线二 B —— DEAF 声学盲区与 AudioJudge 顺序翻转偏置

**题目**：在 200 对评测样本上构建两项裁判审计：一是在 DEAF 声学-文本冲突题中设文本主导权重 $w_{\mathrm{text}} = 0.68$，求声学忠实率与文本劫持率；二是在成对质量比较中设首位先验偏置为 $0.42$，求单向评测的首位选中率与准确率，以及执行 $(A, B)$ 与 $(B, A)$ 互换后的翻转率和一致子集准确率。

**参考答案**：当裁判过度依赖转写文本（$w_{\mathrm{text}} = 0.68 > 0.5$）时，在声学线索与文字冲突的 200 题中，裁判仅在 16.0%（0.16）的样例上忠实听取音频，高达 84.0%（0.84）被错误文本劫持，暴露出严重的声学盲区。

在成对质量盲判中，单向提交 $(A, B)$ 时首位选项选中率高达 74.0%（0.74），原始准确率仅 71.0%（0.71）。强制互换顺序复评后，52.0%（0.52）的样本出现胜负翻转；将翻转样例记为平局并仅保留双序一致子集后，有效判决准确率跃升至 100.0%（1.0）。部署 Audio-LLM 裁判必须标配顺序互换消偏与冲突探针校验。

<a id="e13-08"></a>

#### E13-08：企业多轮可靠性 $\mathrm{pass}^k$ 指数衰减与 JSON 格式塌陷

**题目**：依据式 `(13-8)` 的 $\mathrm{pass}^k = p^k$，分别计算单轮成功率 $p = 0.85$（文本主干）、$p = 0.796$（前沿实时语音模型）与 $p = 0.38$（中档全双工语音模型）在连续 $k = 4$ 轮的可靠率，并计算前沿语音模型在 $k = 8$ 轮时的 $\mathrm{pass}^8$。另据 VoiceAgentBench 实测，`Qwen2.5-Omni 7B` 工具选择率 99.75% 但合法 JSON 参数填充率仅 0.51%，求其端到端保留率。

**参考答案**：代入幂律关系得连续 4 轮全部成功的概率：文本基线为 $0.85^4 = 0.5220$（52.20%），前沿语音模型降至 $0.796^4 = 0.4015$（40.15%），中档全双工模型更坍塌至 $0.38^4 = 0.0209$（2.09%）。任务拉长至 8 轮后，即便前沿语音模型也仅余 $0.796^8 = 0.1612$（16.12%）。

在工具调用链路上，`Qwen2.5-Omni 7B` 从工具选择到合法参数填充的保留率仅为 $0.51 / 99.75 = 0.00511$（0.511%）。工程设计中，多轮语音智能体需依赖受限解码（JSON Schema 约束）与显式状态机重试，不可将单轮准确率线性外推至企业生产 SLA。

<a id="e13-09"></a>

#### E13-09：红线三 —— 流式前瞻因果性与帧移归一化 RTF 审计

**题目**：某滑窗模型帧移 $D_{\mathrm{hop}} = 80\,\mathrm{ms}$、窗长 $D_{\mathrm{win}} = 320\,\mathrm{ms}$（4 倍重叠），单路耗时 $65\,\mathrm{ms}$ 且含 2 帧前瞻，争用斜率 $0.08$。按式 `(13-1)` 求单路与 6 路并发的真实 $\mathrm{RTF}_{\mathrm{hop}}$、算法延迟、因果性及 6 路虚假 $\mathrm{RTF}_{\mathrm{win}}$，并与单帧 $4.4\,\mathrm{ms}$、零前瞻、$D_{\mathrm{hop}} = D_{\mathrm{win}} = 80\,\mathrm{ms}$ 的严格因果 T-Mimi 对比。

**参考答案**：单路并发下，该模型真实 $\mathrm{RTF}_{\mathrm{hop}} = 65 / 80 = 0.8125 < 1$，但因含 2 帧未来前瞻，算法延迟高达 $80 \times (1 + 2) = 240.0\,\mathrm{ms}$，属于准流式而非严格因果。

增至 6 路并发时，争用使等效单帧耗时升至 $65 \times (1 + 0.08 \times 5) = 91.0\,\mathrm{ms}$，真实 $\mathrm{RTF}_{\mathrm{hop}} = 91 / 80 = 1.1375 > 1$，系统已持续积压卡顿；若误除以窗长 $D_{\mathrm{win}} = 320\,\mathrm{ms}$，账面却仅得 $0.2844$，形成虚假实时放行。相比之下，严格因果的 T-Mimi 零前瞻且 $\mathrm{RTF}_{\mathrm{hop}} = 4.4 / 80 = 0.055$。流式压测须统一按新增帧移 $D_{\mathrm{hop}}$ 归一化并在目标并发下验收。

<a id="e13-10"></a>

#### E13-10：四层开源许可商用闸门实测

**题目**：设目标部署策略为“商业上线 + 云端 Pipecat 框架 + 年营收 200 万美元”。依据式 `(13-9)` 的四层（代码 × 权重 × 训练数据遗传 × 内嵌第三方依赖）最严传播法则，逐一审计以下 8 组开源栈的放行或阻断结论：`Qwen2.5-Omni-7B`、`Qwen2.5-Omni-3B`、`F5-TTS`、`Qwen3-TTS-12Hz + AudioSeal`、`livekit-turn-detector + silero-vad`、`pipecat-smart-turn-v3 + silero-vad`、`LivePortrait` 与 `NeMo-Parakeet-TDT-0.6B-v2 + NeMo-Sortformer`。

**参考答案**：逐层审计结果共触发 5 项阻断与 3 项可商用放行。被阻断的 5 组分别是：`Qwen2.5-Omni-3B`（权重层研究非商用）、`F5-TTS`（权重及 Emilia 数据遗传层均带 CC-BY-NC-4.0）、Pipecat 中的 `livekit-turn-detector`（依赖层绑定 LiveKit Agents 框架）、`LivePortrait`（内嵌 InsightFace 非商用依赖），以及搭配 `NeMo-Sortformer` 的会议管线（Sortformer 权重非商用）。

通过全部四层审查的 3 组可上线方案为：`Qwen2.5-Omni-7B`（全 Apache-2.0）、`Qwen3-TTS-12Hz + AudioSeal`（Apache-2.0 与 MIT 组合）及 `pipecat-smart-turn-v3 + silero-vad`（BSD-2-Clause 与 MIT 组合）。选型阶段只要任一层命中非商用或框架排他条款，整个栈即不可商用交付。

<a id="e13-11"></a>

#### E13-11：许可策略边界扫参 —— 端侧、营收阈值与严格 OSI

**题目**：检验四组策略边界切换对组件合规结论的影响：（1）商业端侧离线部署下对比 `TEN-VAD` 与 `silero-vad`；（2）对比年营收 300 万美元初创公司与 2,500 万美元企业使用 `LTX-2`（社区协议 1,000 万美元年营收上限）；（3）严格要求纯 OSI 许可且拒签自定义可接受使用政策（AUP）的企业对比 `Gemma 3n` 与 `Gemma 4`；（4）将 `livekit-turn-detector` 移回 LiveKit 框架运行时的判定变化。

**参考答案**：四组边界均触发明确的合规等级跃迁：（1）端侧部署下 `TEN-VAD` 因反竞业与禁端侧条款被判 `BLOCK`，而 MIT 许可的 `silero-vad` 直接 `PASS`；（2）`LTX-2` 在 300 万美元营收下为需持续跟踪营收的 `WARN`，一旦企业跨过 1,000 万美元达到 2,500 万美元即翻转为 `BLOCK`。

（3）在严守纯 OSI 的企业策略下，附带自定义 AUP 的 `Gemma 3n` 被判 `BLOCK`，而采用纯 Apache-2.0 的 `Gemma 4` 顺利 `PASS`；（4）`livekit-turn-detector` 切回 LiveKit 运行时后由 `BLOCK` 放宽为带框架锁定提示的 `WARN`。开源合规并非静态标签，而是随营收规模、运行载体与法务红线动态演变的约束函数。

<a id="e13-12"></a>

#### E13-12：硬约束帕累托选型 —— 实时客服（S1）与离线手机端侧（S2）

**题目**：依据式 `(13-10)` 对两大场景各 6 个候选方案执行硬约束过滤与非支配排序，列出淘汰数与帕累托前沿。场景 S1 要求商业合规、$\mathrm{TTFA} \le 400\,\mathrm{ms}$、成本 $\le 0.08\,\mathrm{USD/min}$ 且任务分 $\ge 70.0$，优化延迟、成本最小与任务分最大；场景 S2 要求商业合规、纯离线、内存 $\le 3.0\,\mathrm{GiB}$ 且分块 $\le 100\,\mathrm{ms}$，优化内存、分块最小与质量最大。

**参考答案**：在场景 S1 中，硬约束闸门直接淘汰 3 项：`gpt-realtime-2.1-uncached`（单分钟成本 0.152 美元超限）、`Cascaded-PSTN-Standard`（首包延迟 580 ms 超限）与 `Freeze-Omni-Local`（不可商用且任务分 68.0 不达标）。剩余 3 项互不支配，全部进入帕累托前沿：`gemini-4-live`、`gpt-live-1.1` 与 `SelfHost-vLLM-Omni-FP8`。

在场景 S2 中，硬约束同样淘汰 3 项：`MiniCPM-o-4.5-Q4`（6.5 GiB 超内存上限）、`Qwen2.5-Omni-3B-Mobile`（不可商用）与 `Cloud-Gemini-Live`（依赖云端且超延迟）。最终 3 个端侧方案共同构成帕累托前沿：`Gemma-3n-E2B-LiteRT`、`Gemma-4-Edge-INT4` 与 `Sherpa-Parakeet+Kokoro82M`。先闸门后前沿的机制能杜绝超限方案靠单项高分混入终选。

<a id="e13-13"></a>

#### E13-13：硬约束帕累托选型 —— 商用多语配音（S3）与私有会议转写（S4）

**题目**：按式 `(13-10)` 审计以下两大场景各 6 个候选系统，区分硬约束淘汰项、被支配项与帕累托前沿。场景 S3 要求商用合规、英文 WER $\le 2.20\%$ 与中文 CER $\le 1.30\%$，并最小化英文 WER、中文 CER 与 TTFA；场景 S4 要求商用合规、本地私有化与 Open ASR WER $\le 7.50\%$，最小化 WER 并最大化 $\mathrm{RTFx}$。

**参考答案**：场景 S3 的硬约束淘汰 3 项：`F5-TTS-Emilia` 与 `Voxtral-4B-TTS` 因非商用出局，`CosyVoice-2` 因英中错率双双超限出局。其余 3 项可行方案中，`Qwen3-TTS-12Hz-1.7B` 与 `CosyVoice-3-RL` 构成三维帕累托前沿；`VoxCPM2-48kHz` 在三指标上均劣于前两者而被严格支配，仅当产品显式增设 48 kHz 带宽维度时才可入列。

场景 S4 淘汰 2 项：`Parakeet-v2+Sortformer-NC`（不可商用）与 `GPT-4o-Transcribe-Cloud`（违背私有化）。剩余 4 项中，`Qwen3-ASR-1.7B`、`Canary-Qwen-2.5B` 与 `Parakeet-TDT-0.6B-v2`（均配 MIT 版 Pyannote）构成精度-吞吐帕累托前沿，`Whisper-large-v3` 组合则因精度与吞吐双弱而被支配。

<a id="e13-14"></a>

#### E13-14：★ Bradley-Terry 极大似然与 200 次自助法 95% 置信区间

**题目**：在 6 模型、共 600 场（每对 40 场）的盲听竞技场数据上，设真实实力 $\boldsymbol{\beta} = [1.10, 0.42, 0.35, -0.15, -0.62, -1.10]$，其中模型 1 与模型 2 刻意接近。按式 `(13-11)`～`(13-15)` 以阻尼牛顿法求无正则 MLE 及其梯度无穷范数，再执行 200 次非参数自助法重采样，给出各模型 Elo 评分与 95% CI 宽度，并判定第 1/2 名与第 2/3 名是否统计显著分离。

**参考答案**：阻尼牛顿法迅速收敛至零和约束下的精确极值，中心化梯度无穷范数达 $1.18 \times 10^{-14}$，验证满足 KKT 一阶最优条件。6 个模型按原索引对应的 Elo 估值依次为 $[1177.3, 1051.6, 1068.0, 980.9, 891.8, 830.4]$（有限样本抽样下模型 2 略高于模型 1），200 次自助法给出的 95% 置信区间宽度分布在 $[84.8, 92.8]$（依次为 $91.0, 84.8, 84.8, 92.8, 88.9, 89.2$）。

置信区间检验表明：第 1 名（1177.3）与第 2 名（1068.0）区间完全不重叠，统计显著领先；而第 2 名（1068.0）与第 3 名（1051.6）仅差 16.4 分，区间大幅重叠，不可断言显著胜出。榜单发布应同时附带置信区间，避免将抽样涨落误读为架构突破。

<a id="e13-15"></a>

#### E13-15：★ 代理指标校准曲线与近真人高保真天花板秩反转

**题目**：在横跨低质声码器至真人参考（人类盲听 MOS 从 2.45 至 4.65）的 8 系统队列上，比较单轴神经预测器 UTMOS 与多轴分布指标 TTSDS2 与人类 MOS 的 Spearman 秩相关 $\rho_S$ 及 UTMOS 线性校准 RMSE；随后将视野聚焦至 MOS 超过 4.0 的前 4 名高保真子集，重新计算两者秩相关与 Kendall $\tau_a$，并解释反转机理。

**参考答案**：纵观全部 8 个系统，UTMOS 呈现出看似不错的全局相关性（$\rho_S = 0.7619$，线性校准 RMSE 为 0.2324），而多轴指标 TTSDS2 更达 $\rho_S = 0.9762$。

然而进入前 4 名近真人高保真区间（4.06～4.65）后，过度平滑且单调的合成系统凭低方差特征在 UTMOS 刷出 4.38 高分（人类仅评 4.06），富有表现力的真人参考在 UTMOS 反而跌至 4.18（人类评 4.65）。此区间内 UTMOS 彻底发生秩反转（$\rho_S = -1.0$、$\tau_a = -1.0$，线性校准 RMSE 恶化至 0.3051），TTSDS2 则保持 $\rho_S = 1.0$。将单轴 UTMOS 直接用作高保真阶段 RL 奖励，会诱发系统性“刷分退化”。

<a id="e13-16"></a>

#### E13-16：★ 无偏 $\mathrm{FAD}_\infty$ 外推与秩亏协方差半正定截断

**题目**：在 $d = 12$ 维高斯嵌入空间中，参考分布为 $\mathcal{N}(\mathbf{0}, \mathbf{I}_{12})$，生成分布在前 4 维施加均值偏移 $0.5$ 与标准差 $1.25$（其余 8 维与参考一致）。先按式 `(13-16)` 手算理论真值 FAD，再比较 $n = 40$ 与 $n = 800$ 下的原始小样本 FAD，利用 $n \in \{100, 160, 250, 400, 800\}$ 执行式 `(13-17)` 的 $1/n \to 0$ 外推，并验证 $n = 8 < d$ 秩亏情形的数值稳定性。

**参考答案**：由高斯解析式得理论真值 $\mathrm{FAD}_{\mathrm{true}} = 4 \times 0.5^2 + 4 \times (1 - 1.25)^2 = 1.00 + 0.25 = 1.2500$。但有限样本协方差存在显著正偏：$n = 40$ 时原始均值虚高至 $3.9252$（正偏达 $+2.6752$，超真值两倍）；增至 $n = 800$ 仍残留 $1.4647$。沿 $1/n$ 作线性外推至无穷样本，得 $\mathrm{FAD}_\infty = 1.3058$，绝对误差缩至 $0.0558$，拟合优度 $R^2 = 0.9975$。

当子集样本数退化至 $n = 8 < d = 12$ 时，样本协方差必然秩亏，对称乘积 $\boldsymbol{\Sigma}_r^{1/2}\boldsymbol{\Sigma}_g\boldsymbol{\Sigma}_r^{1/2}$ 出现浮点微负特征值 $-8.08 \times 10^{-16}$。经特征值非负截断后稳定输出实数 $12.1162$，彻底规避非对称特征值分解产生虚部或报错崩溃的数值陷阱。

---

## 原始资料与延伸阅读

1. **评测语料污染审计、数据溯源与合规语料**：Panayotov, V. et al. (2015), *LibriSpeech*, IEEE ICASSP; Ardila, R. et al. (2020), *Common Voice* ([arXiv:1912.06670](https://arxiv.org/abs/1912.06670)); Galvez, D. et al. (2021), *The People's Speech* ([arXiv:2111.09344](https://arxiv.org/abs/2111.09344)); Mei, X. et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); He, H. et al. (2024/2025), *Emilia & Emilia-YODAS* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907)); Koluguri, N. R. et al. (2025), *Granary* ([arXiv:2505.13404](https://arxiv.org/abs/2505.13404)); Agrawal, V. et al. (2025), *Seamless Interaction* ([arXiv:2506.22554](https://arxiv.org/abs/2506.22554)); Bai, B. et al. (2025), *SynParaSpeech* ([arXiv:2509.14946](https://arxiv.org/abs/2509.14946)); Nakata, W. et al. (2026), *DuplexChat* ([arXiv:2607.04941](https://arxiv.org/abs/2607.04941)); Chen, W. et al. (2026), *YODAS v3* ([arXiv:2609.29448](https://arxiv.org/abs/2609.29448)); Ni, Q. et al. (2026), *Emilia2* ([arXiv:2611.13614](https://arxiv.org/abs/2611.13614)); Medennikov, I. et al. (2025), *Streaming Sortformer* ([arXiv:2507.18446](https://arxiv.org/abs/2507.18446)); Liu, S. et al. (2024), *Zero-shot Voice Conversion with Diffusion Transformers (Seed-VC)* ([arXiv:2411.09943](https://arxiv.org/abs/2411.09943))。
2. **ASR、TTS 与神经音频编解码器评测榜单**：Srivastav, V. et al. (2025), *Open ASR Leaderboard* ([arXiv:2510.06961](https://arxiv.org/abs/2510.06961)); Xu, K.-T. et al. (2025/2026), *FireRedASR & FireRedASR2S* ([arXiv:2501.14350](https://arxiv.org/abs/2501.14350), [arXiv:2603.10420](https://arxiv.org/abs/2603.10420)); Shi, X. et al. (2026), *Qwen3-ASR* ([arXiv:2601.21337](https://arxiv.org/abs/2601.21337)); Kingsbury, B. et al. (2026), *Design of the IBM Granite 5.0 TurboCTC ASR Model* ([arXiv:2609.20104](https://arxiv.org/abs/2609.20104)); Anastassiou, P. et al. (2024), *Seed-TTS* ([arXiv:2406.02430](https://arxiv.org/abs/2406.02430)); Minixhofer, C. et al. (2024/2025), *TTSDS & TTSDS2* ([arXiv:2407.12707](https://arxiv.org/abs/2407.12707), [arXiv:2506.19441](https://arxiv.org/abs/2506.19441)); Du, Z. et al. (2025), *CosyVoice 3 (CV3-Eval)* ([arXiv:2505.17589](https://arxiv.org/abs/2505.17589)); Manku, R. R. et al. (2025), *EmergentTTS-Eval* ([arXiv:2505.23009](https://arxiv.org/abs/2505.23009)); Huang, K. et al. (2025), *InstructTTSEval* ([arXiv:2506.16381](https://arxiv.org/abs/2506.16381)); Hu, H. et al. (2026), *Qwen3-TTS* ([arXiv:2601.15621](https://arxiv.org/abs/2601.15621)); Liao, S. et al. (2026), *Fish Audio S2* ([arXiv:2603.08823](https://arxiv.org/abs/2603.08823)); Mistral AI (2026), *Voxtral TTS* ([arXiv:2603.25551](https://arxiv.org/abs/2603.25551)); Seo, D. et al. (2026), *Chatterbox-Flash* ([arXiv:2605.30748](https://arxiv.org/abs/2605.30748)); Zhou, Y. et al. (2026), *VoxCPM2* ([arXiv:2606.06928](https://arxiv.org/abs/2606.06928)); Xin, D. et al. (2024), *BigCodec* ([arXiv:2409.05377](https://arxiv.org/abs/2409.05377)); Défossez, A. et al. (2024), *Moshi & Mimi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Ye, Z. et al. (2025), *Llasa* ([arXiv:2502.04128](https://arxiv.org/abs/2502.04128)); Della Libera, L. et al. (2025/2026), *FocalCodec, FocalCodec-Stream & ZipCodec* ([arXiv:2502.04465](https://arxiv.org/abs/2502.04465), [arXiv:2509.16195](https://arxiv.org/abs/2509.16195), [arXiv:2609.11642](https://arxiv.org/abs/2609.11642)); Wang, Y. et al. (2025), *TaDiCodec* ([arXiv:2508.16790](https://arxiv.org/abs/2508.16790)); Julian, H. et al. (2025), *Finite Scalar Quantization (NeuCodec)* ([arXiv:2509.09550](https://arxiv.org/abs/2509.09550)); Wu, H. et al. (2026), *T-Mimi* ([arXiv:2601.20094](https://arxiv.org/abs/2601.20094)); Gong, Y. et al. (2026), *MOSS-Audio-Tokenizer* ([arXiv:2602.10934](https://arxiv.org/abs/2602.10934))。
3. **音频理解、副语言、幻觉、指令遵循与推理基准**：Ao, J. et al. (2024), *SD-Eval* ([arXiv:2406.13340](https://arxiv.org/abs/2406.13340)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)); Sakshi, S. et al. (2024), *MMAU* ([arXiv:2410.19168](https://arxiv.org/abs/2410.19168)); Huang, C.-y. et al. (2024), *Dynamic-SUPERB Phase-2* ([arXiv:2411.05361](https://arxiv.org/abs/2411.05361)); Cui, W. et al. (2025), *VoxEval* ([arXiv:2501.04962](https://arxiv.org/abs/2501.04962)); Yan, R. et al. (2025), *URO-Bench* ([arXiv:2502.17810](https://arxiv.org/abs/2502.17810)); Microsoft (2025), *Phi-4-Mini* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Jiang, F. et al. (2025), *S2S-Arena* ([arXiv:2503.05085](https://arxiv.org/abs/2503.05085)); Ma, Z. et al. (2025), *MMAR* ([arXiv:2505.13032](https://arxiv.org/abs/2505.13032)); Yang, C.-K. et al. (2025), *SAKURA* ([arXiv:2505.13237](https://arxiv.org/abs/2505.13237)); Gao, Y. et al. (2025), *IFEval-Audio* ([arXiv:2505.16774](https://arxiv.org/abs/2505.16774)); Lu, K.-H. et al. (2025), *Speech-IFEval* ([arXiv:2505.19037](https://arxiv.org/abs/2505.19037)); Wang, D. et al. (2025), *MMSU* ([arXiv:2506.04779](https://arxiv.org/abs/2506.04779)); Zhang, L. et al. (2025), *WildSpeech-Bench* ([arXiv:2506.21875](https://arxiv.org/abs/2506.21875)); Goel, A. et al. (2025), *Audio Flamingo 3* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); Dinkel, H. et al. (2025), *MiDashengLM* ([arXiv:2508.03983](https://arxiv.org/abs/2508.03983)); Kumar, S. et al. (2025), *MMAU-Pro* ([arXiv:2508.13992](https://arxiv.org/abs/2508.13992)); Xu, J. et al. (2025), *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); Tian, F. et al. (2025), *Step-Audio-R1* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Tongyi Fun Team (2025), *Fun-Audio-Chat* ([arXiv:2512.20156](https://arxiv.org/abs/2512.20156)); Ghosh, S. et al. (2026), *Audio Flamingo Next* ([arXiv:2604.10905](https://arxiv.org/abs/2604.10905)); Qwen Team (2026), *Qwen3.5-Omni & Qwen3.8-Omni* ([arXiv:2604.15804](https://arxiv.org/abs/2604.15804), [arXiv:2609.25611](https://arxiv.org/abs/2609.25611)); Zhao, F. et al. (2026), *HalluAudio* ([arXiv:2604.19300](https://arxiv.org/abs/2604.19300)); Zhang, Y. et al. (2026), *Step-Audio-R1.5* ([arXiv:2604.25719](https://arxiv.org/abs/2604.25719))。
4. **全双工对话、Voice Agent 工具调用与安全可信基准**：Li, M. et al. (2025), *Mind the Gap!* ([arXiv:2502.15919](https://arxiv.org/abs/2502.15919)) & SALT-NLP *CAVA* (`github.com/SALT-NLP/CAVA`); Lin, G.-T. et al. (2025/2026), *Full-Duplex-Bench v1/v1.5/v2/v3* ([arXiv:2503.04721](https://arxiv.org/abs/2503.04721), [arXiv:2507.23159](https://arxiv.org/abs/2507.23159), [arXiv:2510.07838](https://arxiv.org/abs/2510.07838), [arXiv:2604.04847](https://arxiv.org/abs/2604.04847)); Li, K. et al. (2025), *AudioTrust* ([arXiv:2505.16211](https://arxiv.org/abs/2505.16211)); Peng, Z. et al. (2025), *JALMBench* ([arXiv:2505.17568](https://arxiv.org/abs/2505.17568)); Jain, D. et al. (2025), *VoiceAgentBench* ([arXiv:2510.07978](https://arxiv.org/abs/2510.07978)); Yang, Y. et al. (2025), *SALMONN-Guard & SACRED-Bench* ([arXiv:2511.10222](https://arxiv.org/abs/2511.10222)); Gosai, A. et al. (2025), *Audio MultiChallenge* ([arXiv:2512.14865](https://arxiv.org/abs/2512.14865)); Ray, S. et al. (2026), *$\tau$-Voice* ([arXiv:2603.13686](https://arxiv.org/abs/2603.13686)); Kang, M. et al. (2026), *AudioGuard & AudioSafetyBench* ([arXiv:2604.08867](https://arxiv.org/abs/2604.08867)); Pahwa, R. et al. (2026), *Audio2Tool* ([arXiv:2604.22821](https://arxiv.org/abs/2604.22821))。
5. **全模态音视频、超长音频、音画音乐生成、增强、防伪与生物声学**：Fu, C. et al. (2024), *Video-MME* ([arXiv:2405.21075](https://arxiv.org/abs/2405.21075)); Li, Y. et al. (2024), *OmniBench* ([arXiv:2409.15272](https://arxiv.org/abs/2409.15272)); Gong, K. et al. (2024), *AV-Odyssey Bench* ([arXiv:2412.02611](https://arxiv.org/abs/2412.02611)); Li, Y. et al. (2025), *OVO-Bench* ([arXiv:2501.05510](https://arxiv.org/abs/2501.05510)); Hong, J. et al. (2025), *WorldSense* ([arXiv:2502.04326](https://arxiv.org/abs/2502.04326)); Ahia, O. et al. (2025), *BLAB* ([arXiv:2505.03054](https://arxiv.org/abs/2505.03054)); Zhou, Z. et al. (2025), *Daily-Omni* ([arXiv:2505.17862](https://arxiv.org/abs/2505.17862)); He, P. et al. (2025), *AudioMarathon* ([arXiv:2510.07293](https://arxiv.org/abs/2510.07293)); Li, C. et al. (2025), *OmniVideoBench* ([arXiv:2510.10689](https://arxiv.org/abs/2510.10689)); Ye, J. et al. (2026), *VoiceGiraffe: Extreme Long-Context Audio-Language Understanding* ([arXiv:2605.27976](https://arxiv.org/abs/2605.27976)); Cheng, H. K. et al. (2024), *MMAudio* ([arXiv:2412.15322](https://arxiv.org/abs/2412.15322)); Tian, Z. et al. (2025), *AudioX* ([arXiv:2503.10522](https://arxiv.org/abs/2503.10522)); Wang, J. et al. (2025), *Kling-Foley* ([arXiv:2506.19774](https://arxiv.org/abs/2506.19774)); Liu, H. et al. (2025), *ThinkSound* ([arXiv:2506.21448](https://arxiv.org/abs/2506.21448)); Shan, S. et al. (2025), *HunyuanVideo-Foley* ([arXiv:2508.16930](https://arxiv.org/abs/2508.16930)); Jiang, Y. et al. (2025), *DiffRhythm 2* ([arXiv:2510.22950](https://arxiv.org/abs/2510.22950)); Gong, J. et al. (2026), *ACE-Step 1.5* ([arXiv:2602.00744](https://arxiv.org/abs/2602.00744)); Yuan, R. et al. (2026), *YuE2* ([arXiv:2609.33757](https://arxiv.org/abs/2609.33757)); Zhao, S. et al. (2023), *MossFormer2* ([arXiv:2312.11825](https://arxiv.org/abs/2312.11825)); Zhang, J. et al. (2025), *AnyEnhance* ([arXiv:2501.15417](https://arxiv.org/abs/2501.15417)); Shi, B. et al. (2025), *SAM Audio* ([arXiv:2512.18099](https://arxiv.org/abs/2512.18099)); Li, C. et al. (2026), *ICASSP 2026 URGENT Speech Enhancement Challenge* ([arXiv:2601.13531](https://arxiv.org/abs/2601.13531)); Rong, X. et al. (2026), *UniPASE* ([arXiv:2604.14606](https://arxiv.org/abs/2604.14606)); Wang, X. et al. (2024/2026), *ASVspoof 5* ([arXiv:2408.08739](https://arxiv.org/abs/2408.08739), [arXiv:2601.03944](https://arxiv.org/abs/2601.03944)); Plachouras, C. et al. (2026), *BEANS-Next and ROOTS* ([arXiv:2610.10663](https://arxiv.org/abs/2610.10663))。
6. **评测红线审计、代理指标、统计方法与量化探针**：Kilgour, K. et al. (2019), *Fréchet Audio Distance* ([arXiv:1812.08466](https://arxiv.org/abs/1812.08466)); Mittag, G. et al. (2021), *NISQA* ([arXiv:2104.09494](https://arxiv.org/abs/2104.09494)); Reddy, C. K. A. et al. (2021), *DNSMOS P.835* ([arXiv:2110.01763](https://arxiv.org/abs/2110.01763)); Gui, A. et al. (2024), *Adapting Fréchet Audio Distance for Generative Music Evaluation (`fadtk`)* ([arXiv:2311.01616](https://arxiv.org/abs/2311.01616)); Iashin, V. et al. (2024), *Synchformer* ([arXiv:2401.16423](https://arxiv.org/abs/2401.16423)); Baba, K. et al. (2024), *UTMOSv2 (VoiceMOS 2024 T05)* ([arXiv:2409.09305](https://arxiv.org/abs/2409.09305)); Ragano, A. et al. (2024), *SCOREQ* ([arXiv:2410.06675](https://arxiv.org/abs/2410.06675)); Tjandra, A. et al. (2025), *Meta Audiobox Aesthetics* ([arXiv:2502.05139](https://arxiv.org/abs/2502.05139)); Manakul, P. et al. (2025), *AudioJudge* ([arXiv:2507.12705](https://arxiv.org/abs/2507.12705)); Ivry, A. et al. (2026), *LALM-as-a-Judge* ([arXiv:2602.04796](https://arxiv.org/abs/2602.04796)); Xiong, J. et al. (2026), *DEAF* ([arXiv:2603.18048](https://arxiv.org/abs/2603.18048)); Osakuade, O. & King, S. (2026), *Lexical Tone is Hard to Quantize* ([arXiv:2604.07467](https://arxiv.org/abs/2604.07467)); Jeon, J., Jwa, S., & Lee, J. (2026), *ParaPairAudioBench: Paralinguistic Pairwise Audio Benchmark for LALM-as-a-Judge* ([arXiv:2606.24648](https://arxiv.org/abs/2606.24648)); Geng, M. et al. (2026), *Text Scores Do Not Establish Performance on Lexically Non-Diagnostic Speech Tasks: A Qwen2-Audio Quantization Case Study* ([arXiv:2609.26823](https://arxiv.org/abs/2609.26823))。
