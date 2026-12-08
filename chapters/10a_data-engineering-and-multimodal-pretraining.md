# 第 10a 章 · 音频数据工程、数据集治理与多模态预训练

🌐 **简体中文** ｜ [English](../chapters_en/10a_data-engineering-and-multimodal-pretraining.md)

> **前置门槛与阅读指引**：本章属于 **关卡 2b（Gate 2b）**，默认读者已掌握第 0 章的对数似然、KL 散度与交叉熵基础，以及第 2～4 章的声学前端、离散编解码器与全模态主干拓扑。本章是全书**语音/全模态缩放律、开源语料与四层数据许可治理、野生音频清洗去重、音画同步与四模态联合预训练**的唯一主讲章节；多模态微调（SFT）、偏好优化与强化学习承接于 [第 11 章](11_sft-preference-and-audio-rl.md)，88 项语料全表归口 Layer-2 手册 [HB-06（数据集与许可全谱）](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)，可运行清洗与 LoRA 脚本归口 [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) 与 [HB-07 工作坊 2](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

| 阅读轨道 | 建议覆盖范围 | 配套实验与实战入口 |
|---|---|---|
| **工程必修主干（Track A/B）** | §10a.1 缩放律 → §10a.2 语料与四层许可 → §10a.3 清洗漏斗 → §10a.4 去重防污与合成退化 → §10a.5 四模态预训练 | 配合第 11 章 `E11-01`～`E11-07` 与 `HB-07` 工作坊 2 |
| **数据基础设施深读（Track C）** | 全章含 §10a.4 声学 LSH/音画同步数学与 §10a.6 三道手算例题 | 配合 `HB-03 §4`（`Emilia-Pipe`/`Lhotse` CLI）与 `HB-06 §1A` |

前十章系统拆解了从声波前端、离散 Tokenization 到全双工语音智能体的架构机理。但工业实践一再表明，决定全模态大模型能力上限与商用合法性的首要分水岭，往往不在注意力变体的微调，而在**数据工程与多模态预训练治理**。

把百万乃至上亿小时野生音频与视频送入文本大语言模型时，团队会迎面撞上四重结构性瓶颈：其一是纯音频自回归的**算力缩放税**；其二是开源语料中隐蔽的**非商用与强传染许可陷阱**；其三是野生音轨的噪声、重复、评测集泄露与递归合成导致的**韵律塌缩**；其四是四模态联合训练中的**视频梯度霸权与文本遗忘**。

本章沿真实工业数据管线展开。§10a.1 推导语音缩放律与文本初始化定律；§10a.2 构建旗舰语料架构图谱与四层许可防线；§10a.3 拆解六阶段野生清洗漏斗与无填充流式打包；§10a.4 补齐声学去重、基准防污染、音画同步与防合成塌缩机制；§10a.5 展开四模态联合预训练课程与防遗忘调度；§10a.6 给出三道手算工作例题、失效边界总账与实战衔接。

---

<a name="sec-10a-1"></a>

## 10a.1 语音与全模态预训练的缩放律与数据瓶颈

在文本大语言模型领域，增加参数量与 token 数能够按幂律稳定换取语言推理涌现。然而当研究者试图跳过文本、仅凭离散声学 token 从零训练纯语音语言模型（Textless Speech LM）时，算力效率出现了令人震惊的断崖式滑坡。

<a name="sec-10a-1-1"></a>

### 10a.1.1 为何无文本语音语言模型缩放慢二至三个数量级

Cuervo & Marxer（`arXiv:2404.00685`）对无文本语音语言模型开展了系统的算力最优缩放实验，揭示了一条根本性的定量定律：在相同语义困惑度与语法判别能力下，纯语音自回归模型所需的计算量比纯文本大模型高出 **100 至 1,000 倍**。

造成这二至三个数量级鸿沟的物理根源并非网络深度不够，而是**有效语义信息密度严重稀释**。一段 1 秒的英语口语平均仅包含约 3.5 个文本子词（信息熵约 25～35 比特），但经过 25～50 Hz 神经声学 Tokenization 后，每秒展开为 25 至 400 个离散码本 token。

其中绝大部分比特消耗在说话人音色、房间混响、微停顿与基频起伏上，真正承载句法与逻辑结构的语义信号被拉长了近一个数量级。由此可将语音预训练的幂律损失与有效语义比特效率写作：

$$
L_{\mathrm{speech}}(N, D) = E + A N^{-\alpha} + B D^{-\beta}, \qquad
\eta_{\mathrm{sem}} = \frac{H_{\mathrm{text}}}{f_r \cdot Q_{\mathrm{eff}} \cdot \log_2 V}
\tag{10a-1}
$$

式 `(10a-1)` 中，$N$ 为非嵌入参数量，$D$ 为有效声学 token 数，$E$ 为不可约声学熵下界，$H_{\mathrm{text}}$ 为单位时间语音的文本语义熵率（bit/s），$f_r$ 为编解码帧率（Hz），$Q_{\mathrm{eff}}$ 为参与自回归预测的等效码本层数，$V$ 为单层词表大小。

当 $f_r \cdot Q_{\mathrm{eff}}$ 过高而未经语义压缩时，语义比特占比 $\eta_{\mathrm{sem}}$ 常低于 `0.03`。模型必须消耗绝大部分梯度预算拟合局部声学连续性，才能艰难触及长程句法依赖，因此纯语音冷启动的语义缩放曲线极度扁平。

<a name="sec-10a-1-2"></a>

### 10a.1.2 文本主干初始化、词级交错与高样本效率对齐

破解式 `(10a-1)` 算力困局的工业共识，是彻底放弃纯音频从零训练，转而以**预训练文本大模型作几何先验**，并结合低帧率语义压缩与音文交错对齐。2023～2026 年的五项里程碑工作逐步收窄了语音数据门槛：

- **TWIST（Hassid et al., `arXiv:2305.13009`）**：首次系统证明，直接用预训练文本 LLM 权重初始化语音语言模型（Textually Pretrained SpeechLM），可在同等数据与算力下全面超越冷启动语音模型，且随着基座规模增大收益持续放大。
- **AudioPaLM（Rubenstein et al., `arXiv:2306.12925`）**：将文本词表与离散音频 token 融进统一自回归模型，证明多语文本先验能直接迁移至零样本语音翻译与跨语种声音保留。
- **Spirit LM（Nguyen et al., `arXiv:2402.05755`）**：利用强制词级对齐构造“文本词—语音片段”交替流，在单一词表上打通跨模态语义空间，使模型在听觉与阅读之间共享推理回路。
- **SpeLangy（Udandarao et al., `arXiv:2510.20860`）**：对网络音频筛选、合成数据增强与音文交错比例做了系统的数据中心消融，仅凭 3.8B 参数即在口语问答基准上以 **+10.2 个百分点**绝对优势击败参数量达其 3 倍的基线模型。
- **SALAD（Cuervo et al., `arXiv:2510.13632`）**：融合主动样本筛选（Active Selection）与跨模态教师蒸馏，在严防纯文本灾难性遗忘的前提下，将达到同等语音理解精度所需的语音训练数据量压缩了 **10 倍以上**。

为形式化这一样本效率跃迁，设 $\mathcal{B}_{\mathrm{active}}$ 为按文本教师不确定度筛选出的高信息量音文对批次，$p_{\mathrm{LLM}}(\cdot \mid x_t)$ 为冻结基座对对应转写 $x_t$ 的输出分布，$p_\theta(\cdot \mid x_a)$ 为音频条件学生分布，SALAD 类跨模态对齐目标写作：

$$
\mathcal{L}_{\mathrm{SALAD}}(\theta)
= \mathbb{E}_{(x_a, x_t, y) \sim \mathcal{B}_{\mathrm{active}}}\!\left[
D_{\mathrm{KL}}\!\left(p_{\mathrm{LLM}}(\cdot \mid x_t)\,\Big\|\,p_\theta(\cdot \mid x_a)\right)
+ \lambda_{\mathrm{ce}}\,\mathcal{L}_{\mathrm{CE}}(\theta; x_a, y)
\right]
\tag{10a-2}
$$

式 `(10a-2)` 的物理直觉很清晰：当学生仅在普通监督交叉熵 $\mathcal{L}_{\mathrm{CE}}$ 上训练时，每个样本只提供稀疏的独热标签信号；叠加前向 KL 蒸馏后，音频投影器直接继承了文本基座在数十万亿文本 token 上淬炼出的完整词表概率几何，从而把有效数据需求削减一个数量级。

同时，式 `(10a-1)` 与 `(10a-2)` 共同确立了现代语音预训练的双引擎原则：**前端把音频帧率压至 6.25～12.5 Hz 以逼近文本密度，后端借文本初始化与音文交错避免从零重学世界知识**。

---

<a name="sec-10a-2"></a>

## 10a.2 旗舰开源语料架构与四层数据许可治理

在算法趋同的 2026 年，真正拉开产品差距的首先是语料谱系的广度与干净度，其次是商用落地的法律确定性。本节按工程角色提炼核心旗舰语料架构；全书 88 项语料完整明细统一托管于 Layer-2 手册 [HB-06 §1A](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)，此处避免重复罗列。

<a name="sec-10a-2-1"></a>

### 10a.2.1 语音预训练、多语翻译与双工对话旗舰语料

从百万小时弱监督预训练到双通道自然对话，工业界已形成梯度分明的开源语料栈。下表按**商用合规性**与**声学形态**对比十三套核心语音及对话旗舰语料（全部编号与许可均经一手核验）：

| 语料名称与核验出处 | 规模、语种与采样率 | 声学形态与核心工程角色 | 精确许可与商用合规边界 |
|---|---|---|---|
| **YODAS v3**（`2609.29448`） | **110 万+ h**；147 语种；**48 kHz 立体声** | 知识共享网络多语音频，全频带 SSL/编解码主力 | **CC-BY-3.0**（署名可商用，须复核下架） |
| **Granary**（`2505.13404`） | **~100 万 h**（65 万+ h 精修）；25 欧洲语种；16 kHz | 伪标多语 ASR 与 AST，支撑 Canary-v2/Parakeet-v3 | **CC-BY-4.0**（继承 YODAS/MOSEL 条款，可商用） |
| **The People's Speech**（`2111.09344`） | **3 万+ h**；英语多域；16 kHz | 公共听证会、播客与公域音频对齐 ASR 底座 | **CC-BY-4.0 与 CC-BY-SA-4.0**（非 CC0，商用须剥离 SA） |
| **LibriHeavy**（`2309.08105`） | **5 万 h**；英语有声书；16 kHz | 完整保留**大小写、标点与前文上下文**的长窗语料 | **CC-BY-4.0**（商用洁净，偏朗读语体） |
| **Mozilla Common Voice**（`1912.06670`） | **4.18 万总 h**（v25.0）；**290→300+ 语种**；48 kHz | 全球众包多语朗读、口音公平性与语种识别 | **CC0-1.0 公共领域**（商用完全开放） |
| **CoVoST 2**（`2007.10310`） | **~2,880 h**；22 语种（21→EN / EN→15）；48 kHz | 基于 Common Voice 的大规模语音到文本翻译 | 译文 **CC-BY-4.0** + 音源 **CC0**（可商用） |
| **Emilia（原版 101k）**（`2407.05361`） | **10.17 万 h**；6 语种；24 kHz | `Emilia-Pipe` 清洗的自发播客语料，零样本 TTS | **CC-BY-NC-4.0**（高频非商用传染源） |
| **Emilia-YODAS**（`2501.15907`） | **11.4 万+ h**（Emilia-Large 子分片）；6 语种；24 kHz | 经 `Emilia-Pipe` 精洗的 YODAS2 CC 协议口语 | **CC-BY-4.0**（**仅在严格隔离原版 Emilia 时可商用**） |
| **Emilia2**（`2611.13614`） | **22.9 万 h**；多语长音频（过半 **>5 分钟**）；24 kHz | 长时播客与多人对话，配 477 万控制指令与非言语标 | 代码 **Apache-2.0**；**数据集 CC-BY-NC-4.0** |
| **WenetSpeech / 4TTS**（`2110.03370` / `2406.05763`） | 2.24 万 h（ASR）/ 1.28 万 h（TTS 分档）；中文 | 普通话 10 域网络/会议转写与质量分档 TTS | **CC-BY-NC-4.0**（严格非商用） |
| **DuplexChat**（`2607.04941`） | **41.5 万 h**（28.2 万 EN + 13.2 万 JA） | 野生播客说话人分离构建的双轨全双工对话语料 | **CC-BY-4.0**（署名可商用，规模为 Fisher 200 倍） |
| **Seamless Interaction**（`2506.22554`） | **4,000+ h**（4,000+ 参与者）；英语 | 棚录面对面高清音视频双人对话含视线与轮次标注 | **Meta 研究许可**（非商用、门控申请） |
| **UltraVoice / VoiceAssistant-400K**（`2510.22588` / `2408.16725`） | 830+ h 风格对话（中英）/ 40 万条合成指令（英） | 风格可控口语对话 SFT 与语音助手指令对齐 | **MIT**（UltraVoice）/ **Apache-2.0**（VoiceAssistant） |

上表有两项极易踩错的实务边界需要特别标注。第一，**`Emilia-YODAS` 与原版 `Emilia` 共享同一个 Hugging Face 仓库**（`amphion/Emilia-Dataset`）：商业项目必须像 `HB-03 §4.1` 那样用路径过滤严格限定 `Emilia-YODAS/` 子目录，若整包加载将静默触发非商用传染。

第二，**`The People's Speech` 并非 CC0 公域数据**，其底层混合了 `CC-BY-4.0` 与 `CC-BY-SA-4.0`（相同方式共享）两个子集；商业闭源模型在拉取清单时必须剥离 ShareAlike 分片，以免引发衍生权重开源义务争议。

<a name="sec-10a-2-2"></a>

### 10a.2.2 通用音频、副语言非言语、临床与生物声学语料

全模态模型不仅要听懂人类朗读与对话，还必须覆盖环境事件、副语言情绪、病理语音与自然界声景。这四类语料在标注形态与合规风险上与语音库截然不同：

| 领域与语料名称 | 核验出处与规模 | 核心任务与工程特色 | 许可与数据退化陷阱 |
|---|---|---|---|
| **AudioSet**（Gemmeke et al., 2017） | ICASSP 2017；约 208 万条 10 s 片段（632 类） | 通用环境声事件弱标注与声学 SSL 底座 | 元数据 CC-BY-4.0；**YouTube 链接衰减已超 15%～25%** |
| **WavCaps**（`2303.17395`） | 约 40.3 万条音文对（~7,568 h） | 大模型将噪声网页标签改写为自然语言音频字幕 | **含 BBC SFX 非商用传染**，商用前须剥离 BBC/NC 子集 |
| **AudioSetCaps**（`2411.18953`） | 190 万条 AudioSet 对（含 VGGSound/YT-8M 共 **600 万**） | 经 CLAP 过滤幻觉的细粒度大规模音频字幕 | 区分 1.9M 单库与 6M 全集口径；受 YouTube 可达性约束 |
| **AudioSkills-XL**（`2507.08128`） | 约 1,000 万条声学推理问答（Audio Flamingo 3） | 覆盖时序、计数、归因与乐理的技能定向问答 | **NVIDIA OneWay 非商用许可**（仅文本 QA，音源另抓） |
| **NonSpeech7k**（DOI `10.1049/sil2.12233`） | Rashid et al. 2023；7,014 条（~6.7 h，32 kHz） | 7 类真实非言语人声（呼吸、咳嗽、哭、笑、尖叫等） | **CC-BY-4.0**（Zenodo 自托管；无 arXiv 编号） |
| **SynParaSpeech**（`2509.14946`） | ICASSP 2026；118.75 h（中英，毫秒级时间戳） | 自动化合成叹息、笑声、咳嗽、停顿等副语言对话 | 开放研究条款；须与 `NonSpeech7k` 严格区分建账 |
| **SAP**（`2507.22047`） | UIUC 2025；415 h、524 名参与者、**5 类病因** | 帕金森、渐冻症、脑瘫、中风与唐氏病理构音障碍 ASR | **严格伦理数据使用协议（DUA）**，禁止再分发与声纹滥用 |
| **BirdSet**（`2403.10380`） | 6,800+ h 训练 + 400+ h 声景评测（~10,000 鸟类） | 聚焦“近场焦点录音 → 野外声景”协变量偏移评测 | 数据 **CC-BY-NC-4.0**（已过滤 CC-ND）；代码 BSD-3 |

上表特别厘清了社区高频混淆的 **`NonSpeech7k` 与 `SynParaSpeech`**：前者是 2023 年发表于 *IET Signal Processing*（DOI `10.1049/sil2.12233`）的真实非言语人声分类库，后者则是 2025/2026 年的毫秒级时间戳副语言合成对话库（`arXiv:2509.14946`），二者在数据管线中必须分轨登记。

<a name="sec-10a-2-3"></a>

### 10a.2.3 四层许可治理与声音知情同意溯源门禁

开源语音模型最隐蔽的法律风险，在于**代码仓库写着 Apache-2.0 或 MIT，但上游预训练语料或内置组件却带有非商用或强传染条款**。正如第 13 章 §13.5 与 `HB-06 §3` 建立的**四层许可审计框架**，任何数据在进入 Tokenizer 之前，都必须在数据清单中把四层溯源字段编译为硬 CI 门禁：

1. **第一层（清洗与训练代码许可）**：如 `Emilia-Pipe`（MIT）、`ms-swift`（Apache-2.0）、`Lhotse`（Apache-2.0）。工具链宽松不代表产出语料可商用。
2. **第二层（教师伪标与预处理模型权重许可）**：若在数据清洗管线中使用了非商用的语音分离、ASR 或打分模型生成伪标签，须核查该模型卡是否对“合成输出用于商业训练”施加限制。例如 `Streaming Sortformer v2`（`arXiv:2507.18446`）为 **CC-BY-4.0**（`v2.1` 为 NVIDIA Open Model License），`pyannote/speaker-diarization-3.1` 为 **MIT**（`community-1` 为 CC-BY-4.0），均满足商业合规；而早期离线 `Sortformer v1` 则为非商用。
3. **第三层（上游原始音频与标注分片许可）**：这是最频繁的污染源。原版 `Emilia`（CC-BY-NC-4.0）传染了 `F5-TTS` 与 `X-Codec 2.0` 的预训练权重（`L05`）；Meta `EARS`（`arXiv:2406.06185`，CC-BY-NC-4.0）直接导致 `Voxtral-4B-TTS-2603` 落入非商用协议；`WavCaps` 混入的 BBC Sound Effects 与 `LibriMix` 混入的 WHAM! 噪声均携带 NC 传染风险（`L17`）。
4. **第四层（说话人声音肖像权、知情同意与地区法规）**：声音属于生物识别与人格权敏感资产。商用零样本克隆或全双工数字人语料必须在元数据中记录**可审计的授权来源**（公域 CC0、可商用 CC-BY 署名清单、或签署明确 AI 合成授权的商业棚录合同），并为删除权（如 GDPR / 声音撤回请求）保留说话人哈希索引，杜绝未经授权抓取特定个人播客用于声纹克隆。

> **商用数据入库硬门禁**：任何未填清 `code`、`teacher_weights`、`raw_audio_split`、`consent_proof` 四层字段的语料分片，或命中 `NC` / `ND` / `GPL-3.0` / `AGPL-3.0` / `LDC-Academic` 的记录，都应在构建 `.tar` 分片前由自动化脚本硬拦截（可运行门禁源码见 [HB-07 工作坊 2 §3.1](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)）。

---

<a name="sec-10a-3"></a>

## 10a.3 工业级野生音频清洗漏斗与流式打包基础设施

干净的棚录朗读数据集早已无法支撑野外播客、嘈杂车载与多人打断对话的泛化需求。2024～2026 年的语音基础模型竞争，很大程度上是**自动化野生音频清洗漏斗**与**零浪费流式数据加载层**的工程竞赛。

<a name="sec-10a-3-1"></a>

### 10a.3.1 六阶段野生音频清洗架构

从互联网播客、访谈与视频中采集的原始音轨充斥着背景音乐、多人重叠抢话、低信噪比环境噪声、损坏封装与转写幻觉死循环。开源于 Amphion 的 **Emilia-Pipe**（`arXiv:2407.05361`）及其长音频演进版 **Emilia2**（`arXiv:2611.13614`）确立了工业级六阶段清洗漏斗：

1. **格式与响度标准化（`S1`）**：将异构封装与有损编解码统一解码为 **24 kHz 单声道 WAV**（立体声空间预训练则保留 **48 kHz 双声道**，如 `YODAS v3`），执行综合响度归一化（`-23 LUFS`）并剔除损坏、截断或严重削波（clipping $\ge 0.1\%$）文件。
2. **音乐与人声源分离（`S2`）**：调用高性能人声分离模型——如 **BS-RoFormer**（Lu et al., `arXiv:2309.02612`）或 UVR 人声分离族——剥离背景配乐（BGM）与片头音效。此步能以极低的时长损耗，挽救大批原本因背景音乐拉低信噪比的高价值自发口语。
3. **说话人日志与去串音（`S3`）**：采用商业洁净的 **`Streaming Sortformer v2`**（Medennikov et al., `arXiv:2507.18446`，CC-BY-4.0）或 **`pyannote.audio`**（Bredin et al., `arXiv:1911.01255`，3.1 版为 MIT）切分单说话人纯净段，淘汰多人重度重叠片段；全双工双轨语料（如 `DuplexChat`）则在此阶段分离双声道并校验串音残留。
4. **细粒度语音活动检测切片（`S4`）**：沿自然语流停顿将长录音切分为 **3～30 秒**的短训练窗（或面向长程播客的 1～5 分钟长窗），剥离首尾过长静音与无语义语气碎片，稳定下游批处理长度分布。
5. **无参考声学质量硬门槛（`S5`）**：使用无参考语音质量评估器 **DNSMOS**（Reddy et al., `arXiv:2010.15258` / P.835 `arXiv:2110.01763`）与 **UTMOS**（Saeki et al., `arXiv:2204.02152`）联合信噪比门槛淘汰劣质片段，工业预训练常规卡线为 **$\mathrm{DNSMOS\ OVRL} \ge 3.0$** 与 **$\mathrm{SNR} \ge 10\text{–}15\ \mathrm{dB}$**。
6. **多 ASR 交叉验证与幻觉过滤（`S6`）**：利用 **WhisperX**（Bain et al., `arXiv:2303.00747`）结合词级强制对齐执行批量多语转写；对高价值商业集可并行运行双引擎（如 Whisper 与 CTC/TDT 模型）比对分歧率，拦截 Whisper 在静音段常见的复读幻觉与异常字符语速离群点。

为定量核算百万小时语料清洗后的有效规模与纯度，记原始抓取总时长为 $H_0$，第 $k \in \{1,\dots,6\}$ 阶段留存集合为 $\mathcal{S}_k \subseteq \mathcal{S}_{k-1}$，阶段条件通过时长比为 $r_k$，真实干净可用指示量为 $c_i \in \{0, 1\}$，则最终有效时长 $H_{\mathrm{clean}}$ 与残余噪声污染率 $\mathrm{Contam}_6$ 写为：

$$
H_{\mathrm{clean}} = H_0 \prod_{k=1}^{6} r_k, \qquad
\mathrm{Contam}_6 = 1 - \frac{1}{|\mathcal{S}_6|}\sum_{i \in \mathcal{S}_6} c_i
\tag{10a-3}
$$

式 `(10a-3)` 说明级联漏斗的产出呈乘性衰减：即使每一级保留 85%，六级串联后也会落到 $0.85^6 \approx 37.7\%$。正因如此，生产管线按图 55 与图 122 所示先执行廉价声学门槛（`S5` DNSMOS）再运行重算力多引擎转写（`S6` ASR/WER）；而在配套数值核 [`data_curriculum_mixer.py`](../codes/chapters/ch11/core/data_curriculum_mixer.py) 与 `E11-05` 阈值扫描中，为隔离 DNSMOS 帕累托曲线则按 ASR→DNSMOS 顺序求值——因乘积 $\prod_{k=1}^{6} r_k$ 满足交换律，两者的最终联合留存时长与纯度完全等价。

<a name="sec-10a-3-2"></a>

### 10a.3.2 含噪感知代理的产出率-纯度拐点

遵循全书评测红线二：**DNSMOS 与 UTMOS 均是真实人类听感质量的含噪代理预测器**。设片段 $i$ 的真实听感质量为 $q_i$，代理预测观测值为 $\hat{q}_i = q_i + \epsilon_i$，其中代理噪声满足 $\epsilon_i \sim \mathcal{N}(0, \sigma_q^2)$，典型值 $\sigma_q \approx 0.18$。

在门槛 $\tau$ 下，任意片段通过闸门的概率由标准正态累积分布 $\Phi(\cdot)$ 给出；设进入 `S5` 声学质量门槛前的真实干净先验占比为 $\pi_c$，则留存精确度 $\mathrm{Prec}(\tau)$ 遵循贝叶斯后验关系：

$$
\begin{aligned}
P(\hat{q}_i \ge \tau \mid q_i) &= \Phi\!\left(\frac{q_i - \tau}{\sigma_q}\right), \quad
\mu_y(\tau) \triangleq \mathbb{E}\!\left[\Phi\!\left((q - \tau)/\sigma_q\right) \mid c = y\right],\ y \in \{0, 1\}, \\
\mathrm{Prec}(\tau) &= \frac{\pi_c\,\mu_1(\tau)}{\pi_c\,\mu_1(\tau) + (1 - \pi_c)\,\mu_0(\tau)}
\end{aligned}
\tag{10a-4}
$$

式 `(10a-4)` 解释了为何不能盲目把 DNSMOS 阈值抬到 `3.8` 以上：当 $\tau$ 逼近分布右尾时，虽然分子与分母的比值 $\mathrm{Prec}(\tau)$ 接近 100%，但分子自身的绝对留存率呈高斯尾指数暴跌，而且会系统性误杀富含戏剧化停顿、气声、笑声或低沉嗓音的高表现力说话人。

下图整合了第 11 章零 GPU 实验 `E11-04` 与 `E11-05` 在 4,000 条异构野生音频（原始 15.22 h，代理噪声 $\sigma_q = 0.18$）上的完整漏斗轨迹与 DNSMOS 阈值扫描曲线：

![图55 Emilia-Pipe 六阶段野生音频清洗漏斗存活率、纯度跃升与 DNSMOS 阈值权衡曲线](../figures/fig55_ch11_emilia_data_funnel.png)

读图 55 时，请重点观察两个工程拐点。其一，左图 `S2` 源分离几乎未损耗有效时长（存活率仍保持 `92.47%`），却把均值 SNR 从 `13.10 dB` 瞬间推高至 `16.26 dB`，六级串联后残余污染率从 `49.20%` 压低至 `1.43%`（留存 `36.24%` 时长，详表见第 11 章 `E11-04`）。

其二，右图扫描 DNSMOS 门槛显示：从 `2.5` 升至 `3.0` 仅损失 `3.52` 个百分点时长，就把干净纯度从 `93.89%` 拉高至 `98.57%`；若继续苛求至 `3.5` 或 `4.0`，时长留存骤跌至 `21.65%` 乃至 `4.15%`。因此工业界普遍将 **`DNSMOS >= 3.0`** 锁定为预训练拐点，仅在最终精品 TTS 微调时再上调至 `3.5+`。

<a name="sec-10a-3-3"></a>

### 10a.3.3 顺序分片流式加载、动态分桶与无填充序列打包

清洗完的百万小时音频对应数十至数百 TB 存储体积。若继续使用随机 POSIX 散文件读取与固定 batch size 补零，集群会立即遭遇文件索引耗尽（inode exhaustion）与重尾时长引发的二次方注意力算力浪费。

工业音频基础设施以三层协同消除上述瓶颈，配套源码见 `HB-03 §4.2`，定量推导与实验见第 11 章 §11.2.3 式 `(11-8)` 与 `E11-07`：

- **顺序分片流式存储（`WebDataset` / `Lhotse` Shar）**：**Lhotse**（Żelasko et al., `arXiv:2110.12561`）将数千条音频切片与 JSONL 元数据打进连续 `.tar` 顺序分片，经对象存储或本地 NVMe 线性流式预取，彻底消除百万散文件随机寻道延迟。
- **时长感知动态分桶（`DynamicCutSampler`）**：按音频时长分位数分桶，并在同桶内动态累加至固定总时长上限 `max_duration`（如 180～300 s/卡），同时维护可断点续训的采样器状态以应对抢占式节点。在 `E11-07` 实测中，8 桶动态采样即可把填充浪费从 `68.49%` 压至 `20.21%`（注意力加速 `3.87×`）。
- **块对角无泄漏序列打包（FlashAttention `varlen`）**：将多条音频与文本对话首尾拼接成满载长窗（8k～32k token），经 `cu_seqlens` 传递分段边界并同步重置旋转位置编码，将填充浪费压至 `0.90%`、释放 `6.53×` 自注意力算力，且跨样本注意力泄漏保持精确为零。

---

<a name="sec-10a-4"></a>

## 10a.4 声学去重、基准防污染、音画同步与合成退化防线

在文本大模型预训练中，MinHash 去重与评测集去污已是默认标配；然而音频领域长期忽视了四类更具破坏力的数据病理：**跨平台搬运音频的声学近重复**、**同一说话人横跨训练与测试集的隐性泄露**、**音画错位视频污染多模态对齐**，以及**多代合成 TTS 语料诱发的韵律塌缩**。本节建立完整的定量防线。

<a name="sec-10a-4-1"></a>

### 10a.4.1 大规模声学 MinHash LSH 去重与说话人互斥防污染

互联网播客切片、有声书镜像与短视频配音在跨平台传播中常被重新编码（MP3/AAC/Opus）、微调语速或截头去尾，导致原始波形 MD5 或文本转写精确匹配几乎全部漏检。工业音频去重必须落到**抗压缩编码的声学表示层**。

现代音频管线并行运行两条声学指纹通道：其一面向精确/近似录音搬运，提取低维频谱峰值指纹（如 Chromaprint / 时频局部极大值散列）；其二面向跨语速、跨通道与语义级近重复，将离散 SSL 或神经编解码器首层语义 token（12.5～25 Hz）切分为长度为 $n$ 的重叠 token 切片（$n$-gram shingles，常用 $n = 4$），再施加 **MinHash 局部敏感哈希（LSH）** 分带索引。

设两段音频切片集合的 Jaccard 相似度为 $s \in [0, 1]$，MinHash 签名总长度为 $K = b \cdot r$（划分为 $b$ 个频带，每带含 $r$ 行哈希）。两段音频至少在一个频带内完全碰撞、从而被召回判重或标记为疑似污染的精确概率，以及 S 形跃迁拐点阈值 $s^*$ 为：

$$
P_{\mathrm{hit}}(s; b, r) = 1 - \left(1 - s^r\right)^b, \qquad
s^* \approx \left(\frac{1}{b}\right)^{1/r}
\tag{10a-5}
$$

式 `(10a-5)` 让工程师能够精确雕刻去重与防污染的召回曲线。例如在 [HB-07 工作坊 2 §3.1](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) 的生产配方中，取 128 维哈希签名为 $b = 16$ 带、每带 $r = 8$ 行：拐点落在 $s^* \approx 16^{-1/8} = 2^{-1/2} \approx 0.7071$。

代入式 `(10a-5)` 可验证陡峭的带通特性：对高度相似的搬运片段（$s = 0.85$），碰撞召回率高达 **`99.38%`**；而对普通无关口语（$s = 0.30$），误碰撞概率仅约 **`0.105%`**（千分之一量级），既堵死近重复冗余记忆，又避免大规模误杀正常语音。

与库内去重同样关键的是**基准防污染（Benchmark Contamination Defense）**，必须在两层同时布防：

1. **片段级评测指纹库拦截**：预先将 `LibriSpeech`、`VoxPopuli`、`GigaSpeech test`、`Seed-TTS-Eval`、`MMAU`、`VoiceBench` 与 `AudioSet` 评测集全部写入只读 LSH 频带表（`eval_bands`），凡命中碰撞的野生音频片段一律剥离。
2. **说话人互斥切分（Speaker-Disjoint Splitting）**：对于零样本 TTS、说话人验证与临床语音评估，即便转写文本完全不同，只要同一说话人同时出现在训练集与测试集，模型就会凭音色记忆虚高指标。因此必须在入库阶段计算说话人嵌入余弦相似度（如 WavLM/ECAPA-TDNN），按说话人聚类图执行严格连通分量切分。

<a name="sec-10a-4-2"></a>

### 10a.4.2 音画时空同步过滤与通用音频再标注

迈向四模态（图文音视）联合预训练时，直接抓取的网页视频往往存在三类严重失配：配音与口型错位超过半秒、画外音（解说员/背景音乐）与当前镜头毫无关联，以及长视频跨镜头剪辑破坏因果连贯性。

工业音视频清洗流水线在切分原始视频时，首先用镜头边界检测（如 PySceneDetect）将连续视频切为单一语义镜头，避免跨越硬切镜头的音画片段污染时空位置编码。随后利用专用音画同步打分模型——如经典口型对齐 **SyncNet** 与面向稀疏通用音视频线索的 **Synchformer**（Iashin et al., `arXiv:2401.16423`）——在候选时延窗口 $[-\tau_{\max}, \tau_{\max}]$ 内检索峰值对齐偏移量 $\Delta\hat{\tau}$ 与同步显著度边距：

$$
\begin{aligned}
S(\Delta\tau) &= \frac{1}{T}\sum_{t=1}^{T} \frac{\langle \mathbf{v}_t, \mathbf{a}_{t+\Delta\tau}\rangle}{\|\mathbf{v}_t\|_2\,\|\mathbf{a}_{t+\Delta\tau}\|_2}, \\
\Delta\hat{\tau} &= \arg\max_{\Delta\tau \in [-\tau_{\max}, \tau_{\max}]} S(\Delta\tau), \qquad
\mathrm{SyncMargin} = S(\Delta\hat{\tau}) - \operatorname{median}_{\tau} S(\tau)
\end{aligned}
\tag{10a-6}
$$

式 `(10a-6)` 同时完成两项过滤：第一，依据全书统一的 **ITU-R BT.1359** 广播同步窗——定义 $\Delta t = t_{\mathrm{audio}} - t_{\mathrm{video}} \in [-45, +125]\ \mathrm{ms}$，详见第 4 章 §4.3.2 与第 8 章 §8.3.1——仅保留偏移量落入该窗口或经平移校正的视频片段。

第二，若整条曲线平坦（$\mathrm{SyncMargin}$ 低于设定阈值），则表明音轨极可能属于脱离画面的旁白或纯配乐，应将其路由至纯音频理解分片，而非送入强同步音视频生成训练集。

在通用环境声与音效分片上，还须直面 **`AudioSet` 链接衰减与弱标签噪声**。原始 `AudioSet` 的 YouTube 音源在 2026 年已有逾 15%～25% 失效，且粗粒度本体标签缺少声学事件顺序与空间细节。现代方案采用**强多模态字幕模型再标注 + CLAP 跨模态一致性核验**，代表路线包括 `AudioSetCaps`（`arXiv:2411.18953`）与 `Qwen3-Omni-Captioner`，并同步过滤视觉诱导幻觉，避免仅凭画面物体臆造音轨中不存在的声响。

<a name="sec-10a-4-3"></a>

### 10a.4.3 递归合成数据模型塌缩与韵律同质化防线

由于真实世界缺乏大规模“语音助手多轮问答”与“自然打断恢复”录音，2024～2026 年的 SFT 与持续预训练广泛引入 TTS 合成语音，如 `VoiceAssistant-400K`、Moshi 2 万小时合成对话与 `GLM-4-Voice` 语音 token 合成流。但 Shumailov 等人（*Nature* 2024, DOI `10.1038/s41586-024-07566-y`）关于**递归合成数据模型塌缩（Model Collapse）**的理论与实证，在音频领域表现得尤为尖锐。

语音是一种高维连续风格分布：基频（$f_0$）动态范围、语速微波动、气口停顿与非言语笑叹位于分布的长尾。每次用温度偏低（或带 Top-$p$ / 分类器无关引导截断）的 TTS 采样生成下一代训练语料，都会施加一个小于 1 的解码方差收缩因子 $\gamma_{\mathrm{dec}} \in (0, 1)$ 以及有限样本抽样缩减 $(1 - 1/n_{\mathrm{eff}})$。

设原始真人语音的韵律方差为 $\sigma_0^2$，每代训练语料中混入比例为 $\rho_{\mathrm{real}} \in [0, 1]$ 的**真实人类锚定语音**与比例 $1 - \rho_{\mathrm{real}}$ 的上代合成语音，则第 $g$ 代模型的期望韵律方差演化与渐近不动点闭式解为：

$$
\begin{aligned}
\mathbb{E}\!\left[\sigma_g^2\right] &= \rho_{\mathrm{real}}\,\sigma_0^2 + (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - \frac{1}{n_{\mathrm{eff}}}\right)\mathbb{E}\!\left[\sigma_{g-1}^2\right], \\
\sigma_\infty^2 &= \frac{\rho_{\mathrm{real}}}{1 - (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - 1/n_{\mathrm{eff}}\right)}\,\sigma_0^2
\end{aligned}
\tag{10a-7}
$$

式 `(10a-7)` 给出两条极具警示意义的极限推论：

- **纯合成闭环必致韵律归零（$\rho_{\mathrm{real}} = 0$）**：记有效衰减率 $\alpha = \gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}}) < 1$，则 $\mathbb{E}[\sigma_g^2] = \alpha^g \sigma_0^2 \to 0$。即便单代仅收缩 `15%`（$\alpha = 0.85$），迭代 10 代后韵律方差便只剩原始真人的 `19.7%`，模型语音退化为千篇一律的“播音腔机器人”。
- **真实人声锚定守住方差底线（$\rho_{\mathrm{real}} > 0$）**：只要每代强制混入固定比例的真人自发口语锚定集（工程推荐 **$\rho_{\mathrm{real}} \ge 0.25\text{–}0.35$**），并设置合成采样温度与多说话人音色多样性下限（避免单一默认声音垄断），系统便收敛至严格大于零的稳态方差 $\sigma_\infty^2$，既享受合成数据在指令覆盖上的规模红利，又锁住自然人类韵律长尾。

---

<a name="sec-10a-5"></a>

## 10a.5 四模态（图文音视）全模态联合预训练与防遗忘调度

完成数据清洗、去重防污与许可门禁后，下一个决定性问题是**训练课程与多模态梯度编排**：如何在同一主干中同时接入文本、图像、音频与视频四类速率相差两个数量级的流，使模型既涌现跨模态理解与发声，又守住原生文本数学与代码能力。

<a name="sec-10a-5-1"></a>

### 10a.5.1 五阶段渐进预训练课程与旗舰全模态蓝图

2024～2026 年的工业实践早已告别“冻结编码器 + 简单投影微调”的单阶段硬拼接，收敛为**逐级解冻、先理解后发声、先似然后对齐**的五阶段标准课程。下图浓缩了五个阶段的参数冻结边界、损失掩码切换与反遗忘防线：

![图122 五阶段多模态训练课程与反遗忘防线全局架构概念图](../figures/fig122_concept_five_stage_training.png)

读图 122 时，请沿着自左向右的五个阶段追踪预训练到后训练的分工边界（本章主讲阶段 1～3 的预训练课程，阶段 4～5 的 SFT、偏好优化与强化学习承接于 [第 11 章](11_sft-preference-and-audio-rl.md)）：

1. **阶段 1（编码器—投影器对齐 warmup）**：完全冻结预训练文本 LLM 主干，仅训练音频编码器、视觉编码器与跨模态投影适配器。数据以大规模 ASR、音频字幕与图文对为主，损失仅在文本 token 上计算，消除随机投影器在初期以剧烈梯度震碎语言主干的风险。
2. **阶段 2（四模态交错持续预训练）**：解冻语言主干（或经稀疏 MoE / MoLoRA 路由参数），混入无监督音频、音视频同步流、交错音文流与 **45%～55% 纯文本回放**，并逐步将上下文窗从 8k 扩展至 32k、256k 乃至百万 token 级（如 Gemini 1.5/2.5 与 Qwen3.5-Omni）。
3. **阶段 3（Talker 与声学编解码器语言模型预训练）**：面向原生语音输出模型，在冻结或解耦 Thinker 的前提下独立训练 Talker 或深度 Transformer，学习从语义隐状态或内部独白自回归生成离散声学码本。
4. **阶段 4～5（多模态/全双工 SFT 与偏好/强化对齐）**：进入第 11 章范畴——先以指令微调建立交互规范与轮次切分，再通过离线偏好优化、可验证强化学习与 Rubric 生成式奖励音频 RLHF 校准推理深度与自然韵律。

下表对照十一家代表性开源与闭源旗舰全模态系统的经核验预训练配方（完整系统架构归口第 4 章，此处聚焦预训练数据规模、模态编排与防遗忘机制）：

| 代表系统与核验出处 | 预训练规模与阶段 1～3 课程设计 | 多模态交错与防遗忘核心机制 |
|---|---|---|
| **Moshi**（`2410.00037`） | 阶段 1：700 万 h 无监督音频 + **50% 纯文本回放**；阶段 2：日志多流模拟 | 内部独白时间对齐文本前缀 + 高比例纯文本回放 |
| **GLM-4-Voice**（`2412.02612`） | GLM-4-9B 持续预训练至 **1T token**，融合无监督语音与合成音文交错流 | 轻量文本到 token 合成器直接生成离散语音流，免去声码器开销 |
| **Gemini 1.5 / 2.5**（`2403.05530` / `2507.06261`） | 原生四模态稀疏 MoE 联合预训练，支持 **1M～2M 长上下文**（~11–19 h 音频） | 端到端原生音频 token 入出，单窗音频大海捞针检索 >99% |
| **VITA-1.5 / Ola**（`2501.01957` / `2502.04328`） | 渐进式跨模态接入（文本+图像 → 补齐视频 → 融入语音） | 分阶段渐进对齐抑制多模态早期梯度打架 |
| **Phi-4-Multimodal**（`2503.01743`） | 严格冻结 3.8B 文本主干；阶段 1 用约 **200 万 h** 8 语种 ASR 训编码器与 $\mathrm{LoRA}_A$ | **MoLoRA** 模态专属路由，数学上保证纯文本退化为零 |
| **Qwen2.5-Omni**（`2503.20215`） | 逾 **1.2T 多模态 token**（约 300B 音频、100B 音视频）；对齐 → 全参交错 → 32k 长窗 | Thinker–Talker 双系统隔离高帧率声学残差梯度 |
| **Kimi-Audio**（`2504.18425`） | 逾 **1,300 万 h** 语音、音乐与环境声；单模态 → 音文映射 → 音文交错三子阶段 | 12.5 Hz 离散语义 token 叠加连续 Whisper 声学特征混合预训练 |
| **Qwen3-Omni**（`2509.17765`） | 文本优先加四模态混合预训练（保单模态零掉分）；16 码本流式 Talker 与 MTP | 30B-A3B 稀疏 MoE 路由分离文本与声学容量（具体 token 数论文未公开） |
| **Qwen3.5-Omni**（`2604.15804`） | 3:1 Gated DeltaNet 混合注意力 MoE；支持 **256K** 长视听上下文 | **ARIA 自适应速率交错对齐**，抑制异速率文本/语音吞字与停顿 |
| **Fun-Audio-Chat / MiMo-Audio**（`2512.20156` / `2512.23808`） | MiMo-Audio 跨 **1 亿 h**（阶段 2 约 **5T token**，2.6T 文本 : 2.4T 音频）；Fun-Audio-Chat 5 Hz 双分辨率 | 跨越亿小时与 5～6.25 Hz 低帧率阈值后涌现音频少样本 ICL |
| **MiniCPM-o 4.5**（`2604.27393`） | 9B 端侧全双工视听联合训练（SigLIP2 + Whisper-medium + Qwen3-8B + CosyVoice2） | 1 Hz 视听时分复用分片（TDM）统一实时看听双工时钟 |

<a name="sec-10a-5-2"></a>

### 10a.5.2 四模态 token 预算、损失重加权与 ARIA 自适应速率交错

在四模态（文本、图像、音频、视频）联合批次里，一个极易被忽视的数值陷阱是**密集视频流引发的梯度霸权**。设一段 10 秒对话视频：文本转写仅约 35 token；12.5 Hz 音频占 125 token；若按 2 fps 采样视频且每帧占 256 视觉 token，视觉流瞬间吞掉 `5,120` token——占整条序列的 **97%**。

若直接对所有 token 按等权平均计算自回归交叉熵，单步反向传播梯度几乎全部被静态视频背景 patch 占据，文本逻辑与稀疏声学事件在优化中被彻底淹没。

现代全模态预训练因此引入**模态均衡损失重加权**：设各模态 $m \in \{\mathrm{txt}, \mathrm{img}, \mathrm{aud}, \mathrm{vid}\}$ 的当前批有效 token 集合为 $\mathcal{I}_m$（token 数 $N_m = |\mathcal{I}_m|$），仅对批内活跃模态 $\mathcal{M}_{\mathrm{act}}$（满足 $N_m > 0$，避免缺失模态引发 $0^{-\gamma}$ 奇异）求和，目标优先级权重为 $\omega_m$，长度衰减指数为 $\gamma \in [0, 1]$：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{omni}}(\theta) &= \sum_{m \in \mathcal{M}_{\mathrm{act}}} \frac{\omega_m}{Z_{\mathrm{omni}}\, N_m^{\gamma}} \sum_{t \in \mathcal{I}_m}\bigl(-\ln \pi_\theta(x_t \mid x_{<t})\bigr), \\
\mathcal{M}_{\mathrm{act}} &= \{m \in \{\mathrm{txt}, \mathrm{img}, \mathrm{aud}, \mathrm{vid}\} : N_m > 0\}, \quad
Z_{\mathrm{omni}} = \sum_{m \in \mathcal{M}_{\mathrm{act}}} \omega_m\, N_m^{1 - \gamma}
\end{aligned}
\tag{10a-8}
$$

检验式 `(10a-8)` 的两个极限：当 $\gamma = 0$ 时退化为全局 token 等权平均，长视频主导梯度；当 $\gamma = 1$ 时每类活跃模态先按自身 token 数独立归一化再按 $\omega_m$ 加权，确保 35 个文本 token 与 5,120 个视频 token 享有可控的梯度配额。工业实践通常取 $\gamma \in [0.5, 1.0]$ 并配合空间池化将视频压至 64～128 token/帧。

在语音与文本的流式交错对齐上，**Qwen3.5-Omni**（`arXiv:2604.15804`）针对固定比例交错（例如死板按“1 个文本 token 配 4 个音频 token”）在快慢语速切换时诱发吞字与卡顿的缺陷，提出**自适应速率交错对齐（Adaptive Rate Interleaving Alignment，ARIA）**。

设音频编解码帧率为 $f_r$（Hz，同式 `(10a-1)`），第 $k$ 个局部语义块包含的文本子词数为 $n_{\mathrm{txt}}(k) \triangleq \Delta w_k \ge 1$，瞬时语速为 $r_{\mathrm{spk}}(k)$（token/秒），则 ARIA 先将瞬时交错比裁剪至安全区间 $[\rho_{\min}, \rho_{\max}]$，再动态分配声学块长度 $n_{\mathrm{aud}}(k)$：

$$
\begin{aligned}
\rho_{\mathrm{interleave}}(k) &= \operatorname{clip}\!\left(\frac{f_r}{r_{\mathrm{spk}}(k)},\, \rho_{\min},\, \rho_{\max}\right), \\
n_{\mathrm{aud}}(k) &= \left\lceil \rho_{\mathrm{interleave}}(k)\, n_{\mathrm{txt}}(k) \right\rceil, \qquad n_{\mathrm{txt}}(k) \triangleq \Delta w_k
\end{aligned}
\tag{10a-9}
$$

式 `(10a-9)` 让交错边界随说话人真实停顿、急促连读与中英混读语速自适应伸缩，同时用上下界 $[\rho_{\min}, \rho_{\max}]$ 封堵极长静音导致的流式解码超时，从预训练源头稳定了流式 Talker 的发声节律。

<a name="sec-10a-5-3"></a>

### 10a.5.3 文本回放帕累托膝点、温度配比与防遗忘上界

进入阶段 2 全参数持续预训练后，团队每天都要决策两项核心数据调度超参：**多域混合温度 $T_{\mathrm{mix}}$** 与 **纯文本回放占比 $\rho_{\mathrm{txt}}$**。

当音频批次占比 $1 - \rho_{\mathrm{txt}}$ 持续驱动参数沿跨模态干扰梯度 $\bar{g}_{a\to t}$ 偏移，而纯文本回放占比 $\rho_{\mathrm{txt}}$（恢复刚度 $\kappa_{\mathrm{rep}}$）与参数隔离正则项 $\mu_{\mathrm{iso}}$（如 MoLoRA 冻结占比或稀疏专家路由隔离度）将其拉回原始语言流形时，纯文本损失漂移满足上界约束：

$$
\Delta \mathcal{L}_{\mathrm{txt}}
\le \frac{1 - \rho_{\mathrm{txt}}}{\rho_{\mathrm{txt}}\,\kappa_{\mathrm{rep}} + \mu_{\mathrm{iso}}}\,\bar{g}_{a\to t}^{2}
+ \beta_{\mathrm{anchor}}\, D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid \mathbf{X}_t)\,\|\,\pi_0(\cdot \mid \mathbf{X}_t)\right)
\tag{10a-10}
$$

式 `(10a-10)` 中，$\pi_\theta$ 与 $\pi_0$ 分别为当前持续预训练策略与初始冻结文本基座，$\mathbf{X}_t$ 为纯文本锚定回放批次，$\beta_{\mathrm{anchor}} \ge 0$ 为 KL 锚定权重系数。

该式揭示了五大反遗忘防线的代数统一性：若开启完全参数隔离（MoLoRA，$\mu_{\mathrm{iso}} \to \infty$），纯文本漂移严格归零；若进行全参数解冻（$\mu_{\mathrm{iso}} = 0$），则必须维持足够高的纯文本回放 $\rho_{\mathrm{txt}}$，或通过 **DiVA**（`arXiv:2410.02678`）与 **DeSTA2.5-Audio**（`arXiv:2507.02768`）等自生成上下文蒸馏直接压低 KL 漂移项。

下图左栏展示五域预训练语料的温度缩放混合曲线（算法核同第 11 章 `E11-01`），右栏直接绘制 `E11-02` 的文本回放闭式动力学，直观标定出预训练数据配比的两大工程膝点：

![图54 温度缩放多域语料混合比例、低资源过采样倍增与文本回放防语音税动力学曲线](../figures/fig54_ch11_multistage_curriculum_mix.png)

读图 54 时，左图以五域语料原始占比 `[50%, 25%, 15%, 8%, 2%]` 演示温度缩放采样 $p_d \propto N_d^{1/T_{\mathrm{mix}}}$：仅占 `2.0%` 的稀缺方言在 $T_{\mathrm{mix}} = 2$ 时平滑抬升 **`3.5×`** 至 **`7.0%`**，在 $T_{\mathrm{mix}} = 3$ 时进一步抬升 **`5.1×`** 至 **`10.2%`**（同时避免 $T_{\mathrm{mix}} \ge 5$ 诱发小语料多轮重复死记）。

第 11 章配套课堂实验 `E11-01` 则采用四域算例，将 `1.031%` 稀缺方言在 $T_{\mathrm{mix}} = 2$ 时抬升 `5.69×` 至 `5.869%`。

右图把文本准确率、音频准确率与双模态调和均值叠绘在同一横轴 $\rho_{\mathrm{txt}}$ 上：零回放（$\rho_{\mathrm{txt}} = 0$）使文本准确率暴跌 `43.65` 个百分点；在 **`0.45～0.55`** 区间（峰值 $\rho^* = 0.55$）取得双模态帕累托最优，与 Moshi（50%）和 MiMo-Audio（52%）的万亿 token 实测高度吻合。具体常微分闭式推导与 SFT 阶段微调配比，详见 [第 11 章 §11.1](11_sft-preference-and-audio-rl.md)。

---

<a name="sec-10a-6"></a>

## 10a.6 零 GPU 手算工作例题、失效边界总账与实战衔接

<a name="sec-10a-6-1"></a>

### 10a.6.1 三道零 GPU 手算工作例题

下列三道手算例题覆盖声学去重、清洗漏斗与四模态/合成退化预算，读者仅凭科学计算器或笔算即可复验：

**工作例题 1（声学 MinHash LSH 参数整定，式 `(10a-5)`）**：团队计划用 $K = 128$ 维 MinHash 对 4-gram 语义 token 执行去重与 `MMAU`/`VoiceBench` 评测集防污染，对比配置 A（$b = 16, r = 8$）与配置 B（$b = 32, r = 4$）在近重复样本（$s = 0.80$）与无关口语（$s = 0.30$）上的碰撞概率。

- **解**：代入式 `(10a-5)` $P_{\mathrm{hit}}(s; b, r) = 1 - (1 - s^r)^b$。
- 配置 A（$s^* \approx 16^{-1/8} = 0.7071$）：当 $s = 0.80$ 时，$0.80^8 = 0.16777$，$P_{\mathrm{hit}} = 1 - (1 - 0.16777)^{16} = \mathbf{94.70\%}$；当 $s = 0.30$ 时，$0.30^8 = 6.561 \times 10^{-5}$，$P_{\mathrm{hit}} = \mathbf{0.105\%}$。
- 配置 B（$s^* \approx 32^{-1/4} = 0.4204$）：当 $s = 0.80$ 时，$P_{\mathrm{hit}} > 99.99\%$；但当 $s = 0.30$ 时，$0.30^4 = 0.0081$，$P_{\mathrm{hit}} = 1 - (0.9919)^{32} = \mathbf{22.91\%}$，会误删超两成无辜语料。工程上常规库内去重首选配置 A，仅对极小评测防污表再辅以精确精排校验。

**工作例题 2（百万小时级野生漏斗预算与 DNSMOS 代理误差，式 `(10a-3)`–`(10a-4)`）**：某项目从公域合规渠道采集原始音频 $H_0 = 500{,}000\ \mathrm{h}$，各阶段条件通过比依次为 $r_1 = 0.95$、$r_2 = 0.97$、$r_3 = 0.76$、$r_4 = 0.75$、$r_5 = 0.78$、$r_6 = 0.88$。核算最终清洗产出时长，并计算真实质量 $q = 3.20$ 的优质带情绪样本在 $\sigma_q = 0.18$、门槛 $\tau = 3.0$ 与 $\tau = 3.5$ 下的误删概率。

- **解**：按式 `(10a-3)` 连乘六级存活比：$0.95 \times 0.97 \times 0.76 \times 0.75 \times 0.78 \times 0.88 = 0.360535$，故 $H_{\mathrm{clean}} \approx \mathbf{180{,}268\ \mathrm{h}}$。
- 按式 `(10a-4)`：在 $\tau = 3.0$ 时，标准化 $z = (3.20 - 3.0)/0.18 = +1.111$，通过率 $\Phi(1.111) = 86.67\%$（误删率仅 `13.33%`）；若盲目抬高至 $\tau = 3.5$，则 $z = (3.20 - 3.5)/0.18 = -1.667$，通过率骤降至 $\Phi(-1.667) = \mathbf{4.78\%}$（**`95.22%` 优质情绪样本遭误杀**）。

**工作例题 3（四模态梯度重平衡与合成韵律方差底线，式 `(10a-7)`–`(10a-8)`）**：

- **题面**：(a) 10 s 视听样本含文本 $40$、音频 $125$、视频 $2{,}560$ token（$\omega_m = 1$），对比 $\gamma = 0$ 与 $\gamma = 0.5$ 下文本与音频合计梯度权重。(b) 递归合成语音取 $\gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}}) = 0.82$，对比 $\rho_{\mathrm{real}} = 0$（第 8 代）与 $\rho_{\mathrm{real}} = 0.30$（渐近稳态）保留的韵律方差占比。

- **解**：(a) $\gamma = 0$ 时，总 token $2{,}725$，文本+音频梯度占比仅 $(40 + 125)/2725 = \mathbf{6.06\%}$，视频独占 `93.94%`。切换至 $\gamma = 0.5$ 时，按式 `(10a-8)` 各模态有效权重正比于 $N_m^{1-\gamma} = \sqrt{N_m}$，即 $\sqrt{40} = 6.325$、$\sqrt{125} = 11.180$、$\sqrt{2560} = 50.596$（合计 `68.101`），文本+音频梯度权重跃升至 $(6.325 + 11.180)/68.101 = \mathbf{25.70\%}$（提升逾 `4.2×`）。
- (b) 按式 `(10a-7)`：$\rho_{\mathrm{real}} = 0$ 时，8 代后仅余 $0.82^8 = \mathbf{20.44\%}$ 韵律方差；引入 $\rho_{\mathrm{real}} = 0.30$ 真实人声锚定后，稳态不动点 $\sigma_\infty^2 / \sigma_0^2 = 0.30 / (1 - 0.70 \times 0.82) = 0.30 / 0.426 = \mathbf{70.42\%}$，成功守住自然韵律分布。

<a name="sec-10a-6-2"></a>

### 10a.6.2 本章数据工程与预训练失效边界总账

| 失效模式 | 触发条件（可证伪边界） | 典型工程后果 | 标准化防御动作 |
|---|---|---|---|
| **纯语音冷启动算力崩塌** | 跳过文本初始化且帧率 $> 25\ \mathrm{Hz}$ 直接预训练语义任务 | 算力开销放大 $10^2\text{–}10^3\times$，长程推理难收敛 | 文本 LLM 初始化 + 压帧至 6.25～12.5 Hz + 音文交错 |
| **混合仓库 NC / SA 静默传染** | 整包加载 `Emilia-Dataset`、`People's Speech` 或 `WavCaps` 未按子分片过滤 | 商用模型权重遭 CC-BY-NC / SA / BBC SFX 污染 | 编入四层许可硬 CI 门禁；严格隔离 `Emilia-YODAS` 与 CC-BY 子集 |
| **DNSMOS 过度严苛误杀多样性** | 预训练阶段把门限拉至 $\mathrm{DNSMOS} \ge 3.5\text{–}4.0$ | 时长存活率跌破 `5%～22%`，高情绪与低沉音色遭清空 | 预训练守 `3.0` 拐点；仅后期精品 SFT 局部提档 |
| **声学近重复与说话人泄露** | 仅靠文件名/转写去重而缺声学 LSH 与说话人连通分量切分 | 评测集指标虚高、零样本克隆在真实陌生人上掉分 | 部署 $b=16, r=8$ 语义 token MinHash + 说话人聚类互斥切分 |
| **音画错位与离屏旁白污染** | 未按镜头切分与 ITU-R BT.1359 $[-45, +125]\ \mathrm{ms}$ 过滤 | 全模态模型学会忽略声画对应或生成嘴型漂移视频 | `PySceneDetect` + `Synchformer` 同步边距门控分流 |
| **递归合成语音韵律塌缩** | 连续多代用 $\rho_{\mathrm{real}} < 0.10$ 的低温 TTS 数据自举训练 | 韵律方差指数归零，对话退化为单调播音腔 | 锁定 $\rho_{\mathrm{real}} \ge 0.25\text{–}0.35$ 真人锚定集与说话人多样性下限 |
| **视频梯度霸权与零回放遗忘** | 四模态采用 $\gamma = 0$ 等权损失或阶段 2 纯文本回放 $\rho_{\mathrm{txt}} < 0.10$ | 文本数学/代码暴跌 $> 15\ \mathrm{pp}$，音频事件欠拟合 | 启用模态均衡 $\gamma \in [0.5, 1.0]$、ARIA 交错与 ~50% 纯文本回放 |

<a name="sec-10a-6-3"></a>

### 10a.6.3 动手实验衔接与下一章导航

本章的全部数据工程与多模态预训练公式，均已在零 GPU 实验套与 Layer-2 实战手册中提供了确定性代码复现路径：

- **零 GPU 数值实验（CPU 0.19 秒一键复算）**：本章图 54 与图 55 对应的纯 NumPy 核心实验保留于 [第 11 章 §11.6.3](11_sft-preference-and-audio-rl.md) 的 **`E11-01`**（四域温度混合）、**`E11-02`**（文本回放动力学）、**`E11-03`**（五大反遗忘防线）、**`E11-04`～`E11-05`**（Emilia 六阶段漏斗与 DNSMOS 扫描）、**`E11-06`**（多流码本掩码）与 **`E11-07`**（`Lhotse` 动态分桶与 FlashAttention `varlen` 打包）。
- **端到端双语清洗、MinHash 防污与 LoRA 实战**：请直接衔接 Layer-2 手册 **[HB-07 工作坊 2（500 条双语清洗、声学 MinHash、四层许可门禁与 `ms-swift` LoRA 部署）](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)**；完整 88 项语料单行台账见 **[HB-06 §1A](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)**；`Emilia-Pipe` 与 `Lhotse` 多卡脚本见 **[HB-03 §4](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)**。
- **下一章预告**：完成高质量语料治理与阶段 1～3 多模态预训练后，[第 11 章（多模态微调、偏好优化与音频强化学习）](11_sft-preference-and-audio-rl.md) 将接力拆解 SFT 指令遵循与防遗忘、DPO/SimPO/KTO、GRPO/DAPO/Dr. GRPO/GSPO/Flow-GRPO/DiffRO，以及 2026 年从“可验证奖励陷阱”迈向 Rubric 生成式奖励音频 RLHF 的后训练范式跃迁。

---

## 原始资料与延伸阅读

1. **语音与全模态缩放律及样本高效对齐**：Cuervo, S. & Marxer, R. (2024), *Scaling Properties of Speech Language Models* ([arXiv:2404.00685](https://arxiv.org/abs/2404.00685)); Hassid, M. et al. (2023), *Textually Pretrained Speech Language Models (TWIST)* ([arXiv:2305.13009](https://arxiv.org/abs/2305.13009)); Rubenstein, P. K. et al. (2023), *AudioPaLM* ([arXiv:2306.12925](https://arxiv.org/abs/2306.12925)); Nguyen, T. A. et al. (2024), *Spirit LM* ([arXiv:2402.05755](https://arxiv.org/abs/2402.05755)); Udandarao, V. et al. (2025), *SpeLangy: Data-Centric Lessons To Improve Speech-Language Pretraining* ([arXiv:2510.20860](https://arxiv.org/abs/2510.20860)); Cuervo, S. et al. (2025), *SALAD: Closing the Gap Between Text and Speech Understanding in LLMs* ([arXiv:2510.13632](https://arxiv.org/abs/2510.13632))。
2. **旗舰开源语音、对话、通用音频与特种语料**：Gemmeke, J. F. et al. (2017), *Audio Set* (ICASSP 2017); Ardila, R. et al. (2019), *Common Voice* ([arXiv:1912.06670](https://arxiv.org/abs/1912.06670)); Wang, C., Wu, A. & Pino, J. (2020), *CoVoST 2* ([arXiv:2007.10310](https://arxiv.org/abs/2007.10310)); Zhang, B. et al. (2021), *WenetSpeech* ([arXiv:2110.03370](https://arxiv.org/abs/2110.03370)); Galvez, D. et al. (2021), *The People's Speech* ([arXiv:2111.09344](https://arxiv.org/abs/2111.09344)); Mei, X. et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Kang, W. et al. (2023), *Libriheavy* ([arXiv:2309.08105](https://arxiv.org/abs/2309.08105)); Rashid, M. M., Li, G. & Du, C. (2023), *NonSpeech7k*, *IET Signal Processing* 17(6):e12233 ([DOI:10.1049/sil2.12233](https://doi.org/10.1049/sil2.12233)); Rauch, L. et al. (2024), *BirdSet* ([arXiv:2403.10380](https://arxiv.org/abs/2403.10380)); Ma, L. et al. (2024), *WenetSpeech4TTS* ([arXiv:2406.05763](https://arxiv.org/abs/2406.05763)); Richter, J. et al. (2024), *EARS* ([arXiv:2406.06185](https://arxiv.org/abs/2406.06185)); He, H. et al. (2024/2025), *Emilia & Emilia-YODAS* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907)); Xie, Z. & Wu, C. (2024), *Mini-Omni & VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Bai, J. et al. (2024), *AudioSetCaps* ([arXiv:2411.18953](https://arxiv.org/abs/2411.18953)); Koluguri, N. R. et al. (2025), *Granary* ([arXiv:2505.13404](https://arxiv.org/abs/2505.13404)); Agrawal, V. et al. (2025), *Seamless Interaction* ([arXiv:2506.22554](https://arxiv.org/abs/2506.22554)); Zheng, X. et al. (2025), *Speech Accessibility Project (SAP)* ([arXiv:2507.22047](https://arxiv.org/abs/2507.22047)); Bai, B. et al. (2025), *SynParaSpeech* ([arXiv:2509.14946](https://arxiv.org/abs/2509.14946)); Tu, W. et al. (2025), *UltraVoice* ([arXiv:2510.22588](https://arxiv.org/abs/2510.22588)); Nakata, W. et al. (2026), *DuplexChat* ([arXiv:2607.04941](https://arxiv.org/abs/2607.04941)); Chen, W. et al. (2026), *YODAS v3* ([arXiv:2609.29448](https://arxiv.org/abs/2609.29448)); Ni, Q. et al. (2026), *Emilia2* ([arXiv:2611.13614](https://arxiv.org/abs/2611.13614))。
3. **清洗漏斗、流式加载、音画同步与模型塌缩**：Chung, J. S. & Zisserman, A. (2016), *Out of Time: Automated Lip Sync in the Wild (SyncNet)* (ACCV 2016); Bredin, H. et al. (2019), *pyannote.audio* ([arXiv:1911.01255](https://arxiv.org/abs/1911.01255)); Reddy, C. K. A. et al. (2020/2021), *DNSMOS & DNSMOS P.835* ([arXiv:2010.15258](https://arxiv.org/abs/2010.15258), [arXiv:2110.01763](https://arxiv.org/abs/2110.01763)); Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Saeki, T. et al. (2022), *UTMOS* ([arXiv:2204.02152](https://arxiv.org/abs/2204.02152)); Bain, M. et al. (2023), *WhisperX* ([arXiv:2303.00747](https://arxiv.org/abs/2303.00747)); Lu, W.-T. et al. (2023), *BS-RoFormer* ([arXiv:2309.02612](https://arxiv.org/abs/2309.02612)); Iashin, V. et al. (2024), *Synchformer* ([arXiv:2401.16423](https://arxiv.org/abs/2401.16423)); Shumailov, I. et al. (2024), *AI models collapse when trained on recursively generated data*, *Nature* 631:755–759 ([DOI:10.1038/s41586-024-07566-y](https://doi.org/10.1038/s41586-024-07566-y)); Medennikov, I. et al. (2025), *Streaming Sortformer* ([arXiv:2507.18446](https://arxiv.org/abs/2507.18446))。
4. **四模态联合预训练课程与防遗忘旗舰系统**：Gemini Team (2024), *Gemini 1.5* ([arXiv:2403.05530](https://arxiv.org/abs/2403.05530)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Zeng, A. et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Fu, C. et al. (2025), *VITA-1.5* ([arXiv:2501.01957](https://arxiv.org/abs/2501.01957)); Liu, Z. et al. (2025), *Ola* ([arXiv:2502.04328](https://arxiv.org/abs/2502.04328)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025), *Qwen2.5-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)) & *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); KimiTeam (2025), *Kimi-Audio* ([arXiv:2504.18425](https://arxiv.org/abs/2504.18425)); Lu, K.-H. et al. (2025), *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Comanici, G. et al. (2025), *Gemini 2.5* ([arXiv:2507.06261](https://arxiv.org/abs/2507.06261)); Goel, A. et al. (2025), *Audio Flamingo 3 & AudioSkills-XL* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); Tongyi Fun Team (2025), *Fun-Audio-Chat* ([arXiv:2512.20156](https://arxiv.org/abs/2512.20156)); Xiaomi MiMo-Audio Core Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Qwen Team (2026), *Qwen3.5-Omni* ([arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393))。
