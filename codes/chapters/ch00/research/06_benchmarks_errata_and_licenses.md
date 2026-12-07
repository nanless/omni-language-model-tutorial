# 手册 06 · 权威语料全表、定量榜单快照、141 仓许可与勘误总账（HB-06）

🌐 **简体中文** ｜ [English](../research_en/06_benchmarks_errata_and_licenses.md)

> **手册定位**：本手册对应正文第 13 章与第 16 章，集中托管全书四项高密度查阅资产——55+ 个权威语音/音频/全模态数据集分类全表、绑定 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 的日期戳定量榜单与商业定价快照、绑定 [`SOURCES.lock.json`](../SOURCES.lock.json) 的 **141 仓库四层开源许可审计**，以及全书权威引用与技术规格勘误总账。
> **证据徽章**：本页按 [`README.md`](README.md) 约定标注 **`[A-一手源码核验]`** 与 **`[B-官方文档与论文]`**；所有数字均回溯至原始论文表格、官方模型卡或日期戳快照，跨文献未覆盖交叉格统一留 `—`，不做插值补数。

---

## 1. 权威语音、音频与全模态数据集分类全表（`[B-官方文档与论文]`）

为方便研究选型与合规审计，本节将全书涉及的 **58 组权威训练与基准语料**按任务域归入七大类别，并单列**许可与商业使用边界**。

### 1.1 ASR 与大规模语音预训练语料（15 项）

| 数据集 | 规模与语种 | 声学域与标注特点 | 许可与商业边界 | 原始出处 |
| :--- | :--- | :--- | :--- | :--- |
| **LibriSpeech** | ~1,000 h；英文 | 16 kHz 有声书朗读（`clean`/`other`） | CC-BY-4.0（可商用） | Panayotov et al., ICASSP 2015 |
| **Libri-Light** | ~60,000 h；英文 | 无标注有声书，用于 SSL 与半监督 | CC-BY-4.0 | `arXiv:1912.07875` |
| **LibriHeavy** | ~50,000 h；英文 | 保留大小写、标点与前序语境的有声书 | CC-BY-4.0（可商用） | `arXiv:2309.08105` |
| **GigaSpeech** | 10,000 h 标注；英文 | 播客、有声书与视频多域（`XS`～`XL`） | 研究友好脚本；音源条款另核 | `arXiv:2106.06909` |
| **GigaSpeech 2** | ~30,000 h；泰/印尼/越 | 低资源自动爬梳与伪标签精炼 | 开放研究条款 | `arXiv:2406.11546` |
| **WenetSpeech** | 10,000+ h 强标；中文 | 10 领域网络视频与播客（含会议子集） | **CC-BY-NC-4.0（非商用）** | `arXiv:2110.03370` |
| **MLS** | ~50,500 h；8 欧洲语种 | 44.5k h 英文 + 6k h 德/荷/法/西/意/葡/波 | CC-BY-4.0 | `arXiv:2012.03411` |
| **Common Voice** | 数万小时；100+ 语种 | 众包朗读含人口统计属性 | **CC0 1.0（公共领域）** | `arXiv:1912.06670` |
| **VoxPopuli** | ~400k h 原音 / 1.8k h 标注；15～23 语种 | 欧洲议会演讲与同声传译语料 | CC0 / CC-BY-4.0 | `arXiv:2101.00390` |
| **The People's Speech** | ~30,000+ h；英文为主 | 公共领域听证会与播客，商业洁净 | CC-BY / CC0 变体 | `arXiv:2111.09348` |
| **YODAS v1 / v3** | v3 达 **1.1M+ h**；**147 语种** | CC 协议网络视频音频，v3 新增高带宽立体声 | CC-BY / 研究条款 | v1 `arXiv:2406.00899`；v3 `arXiv:2609.29448` |
| **FLEURS** | ~2,000+ h；**102 语种** | 平行朗读语料（ASR / 翻译 / 语种识别） | CC-BY-4.0 | `arXiv:2205.12446` |
| **CoVoST 2** | ~2,800 h；21→EN / EN→15 | 基于 Common Voice 的语音翻译集 | CC-BY-4.0 | `arXiv:2010.05171` |
| **AISHELL-1 / 2 / 4** | 178 h / 1,000 h / 120 h；中文 | 1 室内洁净、2 工业多端、4 为 8 麦会议阵列 | 1 为 Apache-2.0；2/4 为非商用学术 | `1709.05522` / `1808.10583` / `2104.03603` |
| **AMI / AliMeeting / CHiME-7/8** | 100 h / 120 h / 多库聚合；英/中 | 远场多麦会议与高重叠多说话人转写/日志 | 学术 / 竞赛协议（AMI CC-BY） | MLMI 2005；`2110.07393`；`2306.13734` / `2407.16447` |

### 1.2 TTS、零样本克隆与副语言情感语料（9 项）

| 数据集 | 规模与语种 | 声学域与标注特点 | 许可与商业边界 | 原始出处 |
| :--- | :--- | :--- | :--- | :--- |
| **Emilia / Emilia-Large / Emilia2** | 初始 101k+ h；6 语种 | 野外自然口语经 `Emilia-Pipe` 清洗，供零样本 TTS | **CC-BY-NC-4.0（高频 NC 传染源）** | `2407.05361` / `2501.15907` / `2611.13614` |
| **WenetSpeech4TTS** | 12,800 h；中文 | 按音质分档的普通话 TTS 精修集 | **CC-BY-NC-4.0** | `arXiv:2406.05763` |
| **AISHELL-3** | ~85 h（88,035 句）；中文 | 44.1 kHz 218 位说话人多说话人合成 | Apache-2.0 / CC-BY-4.0 | `arXiv:2010.11567` |
| **Expresso** | ~40 h；英文（4 演员） | 48 kHz 棚录 26 种表达风格（耳语、大笑等） | **CC-BY-NC-4.0** | `arXiv:2308.05725` |
| **ESD** | >29 h（35,000 句）；英/中 | 5 种平行情绪语音，适配情感克隆 | 学术与教学申请制 | Zhou et al., ICASSP 2021 |
| **IEMOCAP** | ~12 h（10,039 句 / 5,531 四类）；英文 | 音视频+动捕双人表演情感与连续效价 | **门控学术专属（USC SAIL）** | Busso et al., *LRE* 2008 |
| **MSP-Podcast** | v2.0 约 409 h（6,000+ 人）；英文 | 自然播客情感分类与唤醒度/效价标注 | **门控学术专属（DTA）** | Busso et al., *IEEE TAC* |
| **MELD / RAVDESS** | 13k 句 / 7,356 文件；英文 | 多人情景剧多模态情感 / 24 演员 8 情绪 | MELD **GPL-3.0**；RAVDESS 商用需授权 | `arXiv:1810.02508`；*PLoS ONE* 2018 |
| **EmoBox / VocalSound / NonSpeech7k** | 32 情感库 / 21k 声 / 7,014 句 | 14 语种统一 SER 基准与非言语人声（笑/叹/咳） | EmoBox **MIT**；VocalSound/NonSpeech7k 开放研究 | `2406.07162` / `2205.03433` / `2509.14946` |

### 1.3 口语对话、语音助手与全双工语料（9 项）

| 数据集 | 规模与语种 | 交互模态与声学特点 | 许可与商业边界 | 原始出处 |
| :--- | :--- | :--- | :--- | :--- |
| **Fisher English** | ~1,960 h（双声道 8 kHz）；英文 | 真实双轨电话对话，Moshi 等全双工核心预训练集 | **LDC 付费成员许可** | LREC 2004（LDC2004S13） |
| **Switchboard-1** | ~260 h（~2,400 通）；英文 | 双声道电话自发对话及不流畅话语标注 | **LDC 付费成员许可** | ICASSP 1992（LDC97S62） |
| **CANDOR Corpus** | >850 h（1,656 场视频）；英文 | 无剧本双人视听对话与心理量表 | **研究申请制（BetterUp）** | *Science Advances* 2023 |
| **Seamless Interaction** | **>4,000 h**（4,000+ 人）；英文 | 面对面高清音视频+肢体/面部行为标注 | Meta 研究许可 | `arXiv:2506.22554` |
| **DuplexChat** | **415,357 h**（282k EN + 132k JA） | 经分离与修复构造的大规模双轨全双工播客 | 开源流水线与数据集发布 | `arXiv:2607.04941` |
| **SpokenWOZ / DailyTalk** | 249 h（5,700 对话） / 20 h；英文 | 口语任务型对话槽位填充 / 棚录对话 TTS | SpokenWOZ **CC-BY-NC-4.0**；DailyTalk **CC-BY-SA-4.0** | `2305.13040` / `2207.01063` |
| **VoiceAssistant-400K / InstructS2S-200K** | 400k / 200k 指令对；英文 | 面向口语风格改写与 TTS 渲染的 S2S 助手微调集 | 开放研究（HF） | `2408.16725` / `2409.06666` |
| **StyleTalk / PodcastFillers** | 风格对照对话 / ~145 h；英文 | 同文本异风格响应对照 / 85k 填充词与呼吸标注 | 开放研究 / CC | `2402.12786` / `2203.15135` |
| **Magic Data Full-Duplex / HumDial-FDBench** | ~15 h 双轨隔离 / 竞赛双轨；中/英 | 真实重叠、笑声、回馈词与打断交互 | 开放研究 / 竞赛发布 | `2509.04093` / `2604.21406` |

### 1.4 通用音频事件、描述、QA 与声学推理语料（8 项）

| 数据集 | 规模 | 标注类型与任务用途 | 许可与来源风险 | 原始出处 |
| :--- | :--- | :--- | :--- | :--- |
| **AudioSet** | ~2.08M 条 10 s 片段 | 632 类本体弱标注（语音/音乐/音效） | 元数据 CC-BY-4.0；YouTube 音源链接衰减 | Gemmeke et al., ICASSP 2017 |
| **FSD50K** | >50,000 条 Freesound 片段 | 200 类人工强标注声音事件 | 逐条 CC0 / CC-BY / CC-BY-NC 混合 | `arXiv:2010.00475` |
| **AudioCaps / Clotho v2.1** | ~50k 句 / 6,972 条（5,929 公开） | 人工音频字幕与文本到音效基准 | 开放研究 / Zenodo 非商用 | NAACL 2019；`arXiv:1910.09387` |
| **WavCaps** | ~400,000 音文对 | 大模型重写 Freesound/BBC SFX/AudioSet 字幕 | 混合来源（**含非商用 BBC SFX**） | `arXiv:2303.17395` |
| **Auto-ACD / AudioSetCaps** | >1.9M / 1.9M+ 音文对 | 视听融合与 CLAP 幻觉过滤大规模音频字幕 | 开放研究元数据 | `2309.11500` / `2411.18953` |
| **OpenAQA-5M / DeSTA-AQA5M** | 5M 问答对 / 5M 自生成（7k h） | 开放式音频指令微调与防遗忘自生成对齐 | 开放研究 | `2305.10790` / `2507.02768` |
| **CoTA (Audio-Reasoner)** | **1.2M** 结构化 CoT 样本 | 规划→感知→推理→总结多步声学思维链 | 开放研究 | `arXiv:2503.02318` |
| **TACOS / CompA** | ~12k 片段 / 组合对比对 | 时间戳对齐细粒度字幕 / 事件先后顺序与属性绑定 | 开放研究 | `2505.07609` / `2310.08753` |

### 1.5 音乐与音视频联合（Omni）语料（7 项）

| 数据集 | 规模 | 核心用途与模态耦合 | 许可与商业边界 | 原始出处 |
| :--- | :--- | :--- | :--- | :--- |
| **MusicCaps / LP-MusicCaps** | 5.5k 专家描述 / 2.2M 伪描述 | 文本到音乐评估与大规模音乐字幕对齐 | CC-BY-SA-4.0 / CC-BY-4.0（YouTube 音源另核） | `2301.11325` / `2307.16372` |
| **MusicBench** | >52,000 音乐片段 | 含和弦、节拍、调性与速度的乐理可控描述 | 开放研究（HF） | `arXiv:2311.08355` |
| **MTG-Jamendo / FMA** | >55k 曲 / 106k 曲 | 流派、乐器与情绪自动标注及 MIR 分析 | 逐曲 Creative Commons（含 NC 子集） | `1906.06735` / `1612.01840` |
| **SongDescriber (SDD)** | 706 曲 / ~1.1k 人工描述 | 版权洁净的音乐字幕与检索评估集 | CC-BY-SA-4.0 + CC 音源 | `arXiv:2311.10057` |
| **VGGSound** | ~200,000 条 10 s 视频 | >300 类视觉可见发声体音画对应 | CC-BY-4.0 元数据；YouTube 来源 | `arXiv:2004.14368` |
| **MUSIC-AVQA / VALOR** | 45.8k QA / 32k+1M 视频 | 乐器时空定位 QA 与视听文本三模态预训练 | MUSIC-AVQA **CC-BY-NC-4.0**；VALOR MIT 脚本 | `2203.14072` / `2304.08345` |
| **Ego4D** | **3,670 h** 第一视角视听 | 佩戴式第一视角说话人日志、活跃说话人与记忆 | **门控非商用协议（需签署）** | `arXiv:2110.07058` |

### 1.6 空间音频、语音增强与具身/工业声学语料（5 项）

| 数据集 / 挑战赛语料 | 规模与形态 | 核心用途 | 许可与边界 | 原始出处 |
| :--- | :--- | :--- | :--- | :--- |
| **URGENT 2024–2026 Challenge** | 多采样率多退化通用增强基准 | 覆盖降噪、去混响、带宽扩展、去削波与丢包修复 | 开放挑战赛学术条款 | `2506.01611` / `2505.23212` / `2601.13531` |
| **OmniTalk (SING)** | 合成与真实可穿戴方位口语 | 单麦物理微结构空间定位与方向性转写 | 开放研究 | `arXiv:2504.08907` |
| **LIBERO-Audio** | 8 项接触声学机器人操作任务 | 验证波形级因果听觉历史与机械臂轨迹绑定 | 开放研究 | `arXiv:2610.16313` |
| **DCASE 2025 / 2026 Task 2** | 多型号工业机械运转声场 | 少样本/噪声感知无监督异常声音检测（ASD） | CC-BY / 竞赛条款 | `2506.10097` / `2606.01578` |
| **Audio-Alpaca** | ~15,000 偏好三元组 | 文本到音频/语音生成 DPO 偏好对齐 | 开放研究（HF） | `arXiv:2404.09956` |

### 1.7 安全伪造、多语声调、临床病理与生物声学语料（5 项）

| 数据集 / 基准语料 | 规模与任务 | 核心评估维度 | 许可与边界 | 原始出处 |
| :--- | :--- | :--- | :--- | :--- |
| **ASVspoof 5 / CodecFake+** | 众包深伪语料 / 31 类神经编解码伪造 | 整句防伪、a-DCF 与跨编解码泛化检测 | **ASVspoof 5 非商用研究条款** | `asvspoof5` 官方发布 |
| **AudioSafetyBench / SACRED-Bench / JALMBench** | 多类越狱与安全评估集 | 声学越狱、对抗扰动与安全拒答评估 | 开放研究 | `2604.08867` / `2511.10222` / `2505.17568` |
| **SwitchLingua / CS-Dialogue / AfriSpeech** | 大规模多语语码转换 / 104 h 中英 / 非洲医疗英语 | 语码切换、低资源口音与区域多域 ASR 鲁棒性 | 开放研究 | `2506.00087` / `2502.18913` / `2502.03945` / `2511.14255` |
| **Speech Accessibility Project / Bridge2AI-Voice v2.0** | 构音障碍语音 / NIH 神经与呼吸病理声学 | 无障碍识别、帕金森/抑郁与呼吸病理筛查 | 严格伦理审批与数据使用协议 | `2507.22047`；MARVEL 评测见 `2508.20717` |
| **Perch 2.0 / NatureLM-audio 生物声学集** | 跨物种鸟类、陆生与海洋水下声学库 | 跨物种零样本生物声学分类、检索与问答 | 开放科研与公益保护 | `2508.04665` / `2512.03219` / `2411.07186` |

---

## 2. `2026-12` SOTA 榜单与商业定价日期戳快照（`[B-官方文档与论文]`）

商业模型版本、API 价格与公开榜单随时间快速漂移。为贯彻全书“恒久原理与易变快照分离”原则，全部时间敏感数据均锁定在 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json)（核验基准日 **`2026-12-07`**），且每组矩阵均遵守第 13 章八要素披露标准与四条音频评测红线。

### 2.1 截至 `2026-12-07` 商业 API 生命周期实况公告

- **Hume AI（EVI 与 Octave TTS API）**：已于 **`2026-11-13` 永久停服**，仅作情绪语音交互技术史参考，不可纳入新生产架构选型。
- **OpenAI `gpt-live-1.1`**：于 **`2026-11-19`** 推出，采用按会话分钟计费的独立全双工路线（活跃 **`$0.05/min`**、待机 **`$0.02/min`**），与按词元计费的 `gpt-realtime-2.1`（音频输入 `$32/1M`、缓存音频输入 `$0.40/1M`、音频输出 `$64/1M`）并行运营。
- **Google DeepMind `gemini-4-live`**：于 **`2026-12-02`** 正式发布，实测首包音频延迟 **`0.39 s`**，原生支持 Proactive Video 与统一 `thinking_level`，官方 Tau Voice v2 达 **`79.6%`**，综合通话成本约 **`$0.023/min`**。
- **Meta Llama 4 Scout / Maverick**：截至核验日，开源权重不含原生音频输入编码器，语音应用须外接音频编码塔或级联 ASR。

### 2.2 六大核心同口径 SOTA 榜单精华矩阵（`reports/snapshots/2026-12.json`）

#### 矩阵 A：ASR 开源榜单（HF Open ASR 8 英文集均值 + 中英多集同框架）

| 模型 | 参数量 | 架构 | Open ASR 均 WER (%) $\downarrow$ | RTFx $\uparrow$ | Qwen3-ASR 同框 LS-other / AISHELL-2 / SpeechIO |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Qwen3-ASR-1.7B** | 1.7B | AuT / Qwen3 LLM | **5.59** | —（0.6B C=128 达 2,000×） | **3.38%** / **2.71%** / **2.88%** |
| **NVIDIA Canary-Qwen-2.5B** | 2.5B | FastConformer / Qwen | 5.63 | 418.28 | — |
| **IBM Granite-Speech-3.3-8B** | 8B | Conformer / Granite | 5.85 | 31.0 | — |
| **NVIDIA Parakeet-TDT-0.6B v2** | 0.6B | FastConformer / TDT | 6.05 | **3,386.02** | —（CC-BY-4.0 权重，英文速度帕累托最优） |
| **Microsoft Phi-4-Multimodal** | 5.6B | Conformer / MoLoRA | 6.14 | — | —（MIT） |
| **OpenAI Whisper-large-v3** | 1.55B | Transformer Enc-Dec | 7.44 | 145.51 | 3.97% / 5.06% / 7.56% |
| **OpenAI Whisper-large-v3-turbo** | 809M | 32-Enc / 4-Dec | 7.83 | 200.0 | — |

中文四集同框架（AISHELL-1/2 与 WenetSpeech 两子集均值 CER，源 `arXiv:2501.14350`）：**`FireRedASR2-LLM` 2.89%**、`FireRedASR-LLM (8.3B)` **3.05%**、`FireRedASR-AED (1.1B)` **3.18%**、`Seed-ASR` **3.33%**、`SenseVoice-L` **4.47%**、`Paraformer-Large` **4.56%**、`Whisper-large-v3` **9.86%**。

#### 矩阵 B：零样本 TTS（`Seed-TTS-Eval`）与神经编解码器重建（`LibriSpeech test-clean`）

| 零样本 TTS 模型 | 开源 | 参数量 | `test-en` WER (%) $\downarrow$ | `test-en` SIM-o $\uparrow$ | `test-zh` CER (%) $\downarrow$ | `test-zh` SIM-o $\uparrow$ | `test-hard` CER (%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Human (Ground Truth)** | — | — | 2.14 | 0.734 | 1.26 | 0.755 | — |
| **Qwen3-TTS-12Hz-1.7B-Base** | 是 | 1.7B | **1.24** | —（10 语 Tab. 6） | 0.77 | — | — |
| **CosyVoice 3 (RL / Tab. 5)** | 是 | 0.5B–1.5B | 1.45 | 0.720 | **0.71** | 0.781 | **5.83** |
| **VoxCPM2 (48 kHz 无码本)** | 是 | 2.0B | 1.84 | **0.753** | 0.97 | **0.795** | 8.13 |
| **F5-TTS**（权重 NC） | 是 | 0.3B | 1.83 | 0.647 | 1.56 | 0.741 | 8.67 |
| **IndexTTS 2** | 是 | 1.5B | 2.23 | 0.706 | 1.03 | 0.765 | 7.12 |
| **VibeVoice-1.5B**（90 min） | 是 | 1.5B | 3.04 | 0.689 | 1.16 | 0.744 | — |

| 神经编解码器（`LibriSpeech test-clean`） | 因果 | 帧率 / 码率 | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ | dWER / Recon WER (%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen-TTS-Tokenizer-12Hz (16-cb)** | 是 | 12.5 Hz / 2.20 kbps | **3.21** | **0.96** | **4.16** | **0.95** | — |
| **Mimi (16-cb / 8-cb / 6-cb 三口径)** | 是 | 12.5 Hz / 2.20 / 1.10 / 0.83 kbps | 2.88 / 2.26 / 1.99 | 0.94 / 0.90 / 0.89 | 3.87 / 3.50 / 3.43 | 0.87 / 0.70 / — | — / 6.91 / — |
| **X-Codec 2.0 (FSQ 65536)** | 否 | 50.0 Hz / 0.80 kbps | 2.44 | 0.92 | 4.13 | 0.82 | 2.47（HuBERT-L） |
| **FocalCodec-S@50-65k**（80 ms） | 是 | 50.0 Hz / 0.80 kbps | —（作者省略） | — | 3.85 | 0.970 | 3.68（Whisper-s） |
| **ZipCodec**（160 ms） | 是 | **6.25 Hz** / 0.80 kbps | —（作者省略） | — | **3.89** | — | **2.83**（Whisper-s） |

#### 矩阵 C：音频理解推理、全双工 Voice Agent 与全模态基准快照

| 模型 | 开源 | MMAU (%) | MMAR (%) | VoiceBench | Big-Bench Audio (S2T) | WorldSense (%) | Daily-Omni (%) | Video-MME (%)（严格标定模式） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-Omni-Plus** | 否 | **82.2** | 80.0 | **93.1** | — | 62.8 | 84.68 | 83.7（w/ audio） |
| **Gemini 3.1 Pro (Preview)** | 否 | 81.1 | **83.7** | 88.9 | — | **65.5** | 82.79 | —（Gemini 3 Pro: **88.6** w/o sub） |
| **Step-Audio-R1** | 是 | 77.7 | — | — | **98.7** | — | — | — |
| **Qwen3-Omni-30B-A3B-Thinking** | 是 | 77.6（v05.15.25） | 66.4 | 89.5 | — | 54.1 | 73.60 | —（Instruct: 70.5 w/o sub） |
| **MiniCPM-o 4.5 (9B)** | 是 | — | — | — | — | 55.7 | **80.2** | 83.22（Short w/ audio） |
| **LongCat-Flash-Omni (560B/27B)** | 是 | — | — | — | — | 60.89 | — | 78.2（w/ audio；OmniBench **61.38**） |
| **Audio Flamingo 3 (7B +Think)** | 是 | 74.26 | 60.1 | — | — | — | — | —（MMAU-Pro 51.7） |
| **MiMo-Audio-7B-Instruct** | 是 | 81.68（v05.15.25） | — | — | 72.9 | — | — | —（原划分 59.2，凸显划分漂移） |
| **Qwen2.5-Omni-7B** | 是 | 65.60（v05.15.25: 71.0+） | 56.7 | 74.12 | 54.2 | 45.4 | 62.07 | 64.3（w/o sub）/ 72.4（w/ sub） |

全双工与 Voice Agent 关键快照：

- **Full-Duplex-Bench v1**：`NVIDIA PersonaPlex` 平滑轮次延迟低至 **0.070 s**（Smooth TOR `0.992`，打断 TOR `1.000`）；`NVIDIA NemotronLabs VoiceChat (11B)` 将停顿误抢话压至 **0.153**（合成）/ **0.255**（CANDOR），并在 v1.5 达 **93.0%** 回馈词恢复率。
- **Full-Duplex-Bench v3**（真实人类不流畅口语 + 多步工具链）：`GPT-Realtime` Pass@1 **0.600**、工具选择 **0.876**；`Gemini Live 3.1` Pass@1 **0.540**、任务延迟 **4.25 s**；级联基线（Whisper+GPT-4o+TTS）Pass@1 **0.450**、延迟 **10.12 s**、打断率 **33.0%**。
- **VoiceAgentBench**（`2510.07978`）：揭露 **`Qwen2.5-Omni 7B`** 虽工具选择准确率高达 **99.75%**，但结构化 JSON 参数填充崩塌至 **0.51%**；同期级联 `Whisper-v3 + Qwen3-8B` 为 **82.52%**，`Kimi-Audio 7B` 为 **79.81%**。
- **$\tau^3$-Voice（2026 年底）**：头部专精语音智能体 `Ava Zero` **91.0%**、`phonic-1.1` **89.9%**、`gpt-live-1` **81.7%**、`gemini-4-live` 官方 Tau Voice v2 **79.6%**、`Qwen3.5-Omni-Plus-Realtime` **53.7%**，显著拉开早期级联基线（**31.2%**）。
- **长音频三基准**：统一采用 **`BLAB`**（`arXiv:2505.03054`）、**`AudioMarathon`**（`arXiv:2510.07293`）与 **`VoiceGiraffe`**（`arXiv:2605.27976`）。

### 2.3 商业 Voice API 与自建 GPU 单位成本经济学快照（`2026-12`）

下表采用标准化 **5.0 分钟、10 轮通话负载**进行同口径换算：用户与智能体各发言 40%、静音占 20%，含 20% 打断引起的 TTS 预合成丢弃，总计合成 2,040 字符并附带 1,000 词元系统提示词：

| 架构与代表栈 | 传输层 | 综合每分钟成本（USD/min） | 主导成本因子与工程警示 |
| :--- | :--- | :---: | :--- |
| **经济级 WebRTC 级联**（AssemblyAI + GPT-4o-mini + Aura-2） | WebRTC | **`$0.016–$0.020`** | TTS 占约 65%；文本 LLM 占比常 < 5% |
| **标准 PSTN 级联**（Deepgram Flux + GPT-5-mini + Cartesia/ElevenLabs Flash + SIP） | PSTN/SIP | **`$0.035–$0.046`** | TTS（~40%）+ 电话中继（~25%）；高打断场景 TTS 浪费可增 15%～35% |
| **Google `gemini-4-live`**（2026-12-02） | WebRTC/WS | **`~$0.023`** | 0.39 s TTFA；Live API **不支持上下文缓存**，长对话须配 `contextWindowCompression` |
| **Google `gemini-3.8-live` / AWS Nova 2 Sonic** | WebRTC/SIP | **`$0.025–$0.042`** | 双方音频单价收敛至 `$3 入 / $12 出` 每百万词元（25 tok/s） |
| **OpenAI `gpt-live-1.1`**（2026-11-19） | WebRTC/SIP | **`$0.050` 活跃 / `$0.020` 待机** | 按会话分钟平滑计费，消除多轮复利波动 |
| **OpenAI `gpt-realtime-2.1`（前缀缓存命中）** | WebRTC | **`$0.043–$0.110`** | 缓存音频入参享 98.75% 折扣（`$0.40/1M`） |
| **OpenAI `gpt-realtime-2.1`（缓存击穿反模式）** | WebRTC | **`$0.152–$0.470+`** | **中途改动 `instructions` 前缀触发 $O(K^2)$ 全价重计费，瞬时暴涨 3.5×～8×** |
| **自建 PersonaPlex-7B FP16**（1×H100，35% 昼夜利用率） | WebRTC | **`$0.033–$0.042`** | HBM 带宽锁死单卡仅 4～5 路并发；不量化则无成本优势 |
| **自建 `vLLM-Omni` FP8 解耦**（1×H100，35% 利用率，不含人力） | WebRTC | **`$0.0033–$0.0048`** | 单卡可扛 35～50 路并发；计入 `$15,000/月` MLOps 人力后，月通话量须跨过 **27.8 万分钟**（对标 `$0.06` API）、**51.7 万分钟**（对标 `$0.035`）或 **107.1 万分钟**（对标 `$0.020`）才达到盈亏平衡 |

---

## 3. 141 仓库四层开源许可审计总账（`[A-一手源码核验]` / `[B-官方文档与论文]`）

在语音与全模态开源生态中，仅凭 GitHub 根目录的 `LICENSE` 徽章判断商用合规性极易导致法务风险。本仓库 [`codes/chapters/ch00/SOURCES.lock.json`](../SOURCES.lock.json) 共锁定核验了 **141 个权威开源项目**（`verified_date: 2026-12-07`），对每条记录统一执行**四层边界审计**：**① 代码许可 × ② 权重许可 × ③ 上游训练数据遗传条款 × ④ 内嵌第三方依赖许可**。

### 3.1 `SOURCES.lock.json` 八大分类统计概览（总计 141 仓）

| 分类编号 | 领域分类 | 锁定仓库数 | 代表高关注许可模式 |
| :-: | :--- | :-: | :--- |
| **Cat 1** | 音频编码器、神经编解码器与 Tokenizer | **15** | Mimi（MIT/Apache 代码 + CC-BY-4.0 权重）、EnCodec/X-Codec2（MIT 代码 + CC-BY-NC 权重）、NeuCodec（全 Apache-2.0 洁净） |
| **Cat 2** | 开源全模态与端到端 S2S 模型 | **25** | Qwen2.5-Omni 尺寸分裂、Gemma 代际切换、Voxtral 模态分裂、Audio Flamingo/Freeze-Omni 纯研究非商用 |
| **Cat 3** | ASR、TTS、音乐、音效与音视频生成模型 | **29** | Emilia NC 传染、NeMo 任务分裂、LTX-2/Fish/IndexTTS 营收与竞业门槛、SAM Audio 门控协议 |
| **Cat 4** | 训练、微调与强化学习框架 | **16** | `ms-swift`/`verl-omni`/`Lhotse` 均 Apache-2.0；`Unsloth` 核心与 Studio UI 分裂（AGPL-3.0） |
| **Cat 5** | 推理 Serving 与端侧部署运行时 | **15** | 运行时主体多为 Apache-2.0/MIT/BSD-3，但须独立复核所加载权重（如 `sherpa-onnx` 导出模型与 TRT 容器协议） |
| **Cat 6** | Voice Agent、全双工、VAD 与轮次检测 | **13** | `livekit/turn-detector` 框架锁死、`TEN` 非 OSI 竞业限制、`pyannote` HF 门控 token |
| **Cat 7** | 评测框架、基准与指标工具 | **17** | 含 15 核心基准 + `MMAR` + `EmoBox`；`Full-Duplex-Bench` 为 CC-BY-NC、`dynamic-superb` 混合多源许可 |
| **Cat 8** | 安全、水印、溯源与驱动数字人 | **11** | `AudioSeal` 转全 MIT；`LivePortrait`/`Ditto` 捆绑非商用 InsightFace 检测器；`asvspoof5` 缺根 LICENSE |

### 3.2 十四类高风险开源许可陷阱清单（`L01`～`L14`）

下表与 `reports/snapshots/2026-12.json` 中的 `four_layer_license_gotchas` 逐条对应，建议作为项目立项前的强制合规自查表：

| 编号 | 涉及项目 / 仓库 | 代码许可 | 隐藏的权重 / 数据 / 依赖陷阱 | 商用生产合规建议 |
| :-: | :--- | :--- | :--- | :--- |
| **L01** | `QwenLM/Qwen2.5-Omni` | Apache-2.0 | **同仓尺寸分裂**：`7B` 为 Apache-2.0，但 **`3B` 为 Qwen Research License（非商用）** | 商用选 `7B` 或全系 Apache-2.0 的 `Qwen3-Omni-30B-A3B` |
| **L02** | `google-deepmind/gemma` | Apache-2.0 | **代际条款差异**：`Gemma 3n` 受自定义 Gemma Terms（AUP）约束；**`Gemma 4` 权重转为 Apache-2.0** | 商业端侧优先迁移至 Gemma 4，消除自定义 AUP 审核成本 |
| **L03** | `mistralai/mistral-inference` (Voxtral) | Apache-2.0 | **同系模态分裂**：Voxtral Speech/Realtime 为 Apache-2.0，但 **`Voxtral-4B-TTS` 为 CC-BY-NC-4.0** | 商用识别/理解可用；商用合成须另签授权或换 Qwen3-TTS/CosyVoice 3 |
| **L04** | `NVIDIA/NeMo` | Apache-2.0 | **同仓任务分裂**：`Parakeet-TDT v2/v3` 与 `Canary v2` 为 CC-BY-4.0，但 **`Sortformer` 与 `Canary v1` 为 CC-BY-NC-4.0** | 商用 ASR 合规；说话人日志若商用须用企业授权或替代方案 |
| **L05** | `F5-TTS` / `Spark-TTS` / `X-Codec 2.0` | MIT / Apache-2.0 | **训练语料 NC 遗传**：预训练权重继承 `Emilia` 数据集的 **CC-BY-NC-4.0 / NC-SA** | 不可直接商用预训练权重；须洁净数据重训，或改用 `CosyVoice 3`/`Qwen3-TTS`/`VoxCPM2`/`NeuCodec` |
| **L06** | `EnCodec` / `AudioCraft` / `MMAudio` / `Seamless` | MIT | **经典代码与权重分裂**：代码 MIT，预训练权重 **CC-BY-NC-4.0**（SeamlessExpressive 另设门控 NC） | 仅作学术基线；对比 **`AudioSeal` 已将代码与权重统一重许可为 MIT** |
| **L07** | `livekit/turn-detector` | Apache-2.0 | **框架绑定权重协议**：LiveKit Model License 禁止脱离 LiveKit Agents 单独或在第三方框架中调用 | 在 Pipecat 或自研 WebRTC 中，直接换用纯 **BSD-2-Clause** 的 **`pipecat-ai/smart-turn`（v3）** |
| **L08** | `TEN-framework` / `TEN-VAD` | Apache-2.0 + 限制 | **非 OSI 附加条款**：禁止部署至终端设备，并限制与声网竞争或赋能竞品 | 商业项目须经法务评估；通用 VAD 首选纯 **MIT** 的 **`snakers4/silero-vad`** |
| **L09** | `unslothai/unsloth` | Apache-2.0 / AGPL-3.0 | **核心与界面分裂**：训练核心库 `unsloth/*` 为 Apache-2.0，但 **Studio UI/CLI 为 AGPL-3.0** | 私有 SaaS 仅依赖核心 Python 包，隔离 Studio UI 避免传染条款 |
| **L10** | `LTX-2` / `Fish Speech` / `IndexTTS` | Apache-2.0 / 自定义 | **营收与竞业门槛**：`LTX-2` 免费限 `<$10M ARR`；`Fish S2-Pro` 限 `<$500k`；`IndexTTS` 含 Bilibili 规模与防竞品训练条款 | 初创团队核对营收上限；中大型企业需提前采购商业授权 |
| **L11** | `LivePortrait` / `Ditto` | MIT / Apache-2.0 | **内嵌第三方非商用依赖**：默认集成的 **InsightFace** 人脸/关键点权重仅限非商用研究 | 商用上线前须替换为商业洁净检测器（如 MediaPipe 等 Apache-2.0/MIT 组件） |
| **L12** | `Audio Flamingo` / `Freeze-Omni` / `LLaMA-Omni` / `SongGeneration` | MIT / Apache-2.0 / 自定义 | **纯研究非商用权重**：分别为 NVIDIA OneWay NC、VITA Research-Only、ICTNLP 与腾讯学术专属条款 | 仅限评测与论文对照；商用全双工可选采用 NVIDIA Open Model License 的 **`PersonaPlex`** |
| **L13** | `pyannote-audio` / `sam-audio` | MIT / SAM License | **HF 门控鉴权与自定义条款**：`pyannote` 须登录同意条件配 `HF_TOKEN`；`sam-audio` 受 Meta 自定义 SAM License 约束 | 自动化 CI/CD 须托管门控密钥，并由法务签署 SAM AUP 与贸易合规审查 |
| **L14** | `asvspoof5` / `dynamic-superb` | **无根目录 LICENSE** | 缺失根目录开源许可默认保留全部版权；且底层数据集混合 CC0、GPL 与非商用条款 | 严格限定于内部学术评测，不直接打包进入商业发行物 |

### 3.3 已核验的 15 组上游规范仓库迁移路径

撰文与自动化拉取脚本应统一采用下表右侧的规范权威地址，避免沿用旧组织名或论文简称导致 404 或指向非官方镜像：

| 常见旧简称 / 迁移前路径 | 核验规范权威地址（写入 `SOURCES.lock.json`） | 迁移与核验说明 |
| :--- | :--- | :--- |
| `Tencent/Freeze-Omni` | `https://github.com/VITA-MLLM/Freeze-Omni` | 官方托管于 `VITA-MLLM` 组织 |
| `NVIDIA/AudioFlamingo` | `https://github.com/NVIDIA/audio-flamingo` | 规范仓库名为全小写连字符 |
| `ntu-spml/Full-Duplex-Bench` | `https://github.com/DanielLin94144/Full-Duplex-Bench` | 代码在一作仓库，HF 数据集在 `ntu-spml` |
| `VoiceBench` | `https://github.com/MatthewCYM/VoiceBench` | 官方评测代码仓 |
| `VoxServe` | `https://github.com/vox-serve/vox-serve` | 官方组织与仓库名均为 `vox-serve` |
| `volcengine/verl` | `https://github.com/verl-project/verl` 与 `verl-project/verl-omni` | 已迁至 `verl-project`，音频/全模态 RL 在 `verl-omni` |
| `THUDM/GLM-4-Voice` | `https://github.com/zai-org/GLM-4-Voice` | 智谱组织已整体迁移至 `zai-org` |
| `livekit/turn-detector` | `https://huggingface.co/livekit/turn-detector` | 权重托管于 HF，代码插件内置于 `livekit/agents` |
| `OpenBMB/MiniCPM-o` | `https://github.com/OpenBMB/MiniCPM-V`（配套 `OpenBMB/MiniCPM-o`） | 统一文档与主线合流于 `MiniCPM-V`，权重 `openbmb/MiniCPM-o-4_5` |
| `HKUSTAudio/xcodec2` | `https://github.com/zhenye234/X-Codec-2.0`（HF `HKUSTAudio/xcodec2`） | 训练源码与 HF 组织 Hub 分立 |
| `OpenBMB/llama.cpp-omni` | `https://github.com/OpenBMB/llama.cpp-omni`（上游 `tc-mb/llama.cpp-omni`） | 官方组织镜像同步核心维护者开发仓 |
| `Aria-K-Y/BigCodec` | `https://github.com/Aria-K-Alethia/BigCodec` | 核验作者规范 GitHub 账号名 |
| `microsoft/Phi-4-multimodal` | `https://huggingface.co/microsoft/Phi-4-multimodal-instruct` | 原生发布于 HF Hub 与 `transformers`，无独立 GitHub 仓 |
| `MMAR` | `https://github.com/ddlBoJack/MMAR`（HF `datasets/BoJack/MMAR`） | 经实时一手核验锁定（Apache-2.0） |
| `EmoBox` | `https://github.com/emo-box/EmoBox` | 经实时一手核验锁定（MIT 许可） |

---

## 4. 权威引用与技术规格勘误总账（`[B-官方文档与论文]`）

全书在编撰前通过多轮实时一手检索，建立了零容忍 CI 引用门禁。以下两表仅列出**经一手源逐条核验的唯一权威正解**，凡后续修订、英文版翻译或二次引用均须严格对齐本账。

### 4.1 高易错论文编号与规范基准名权威正解表

| 研究对象 | 权威核验编号 / 规范名称 | 常见混淆陷阱与防错要点 |
| :--- | :--- | :--- |
| **SyncLLM** | **`arXiv:2409.15594`**（Veluri et al., EMNLP 2024） | 末三位为 `594`，注意勿与同月无关组合数学预印本混淆 |
| **Hibiki / Hibiki-Zero** | **`arXiv:2502.03382`**（续作 **`arXiv:2602.11072`**） | Kyutai 实时语音同传模型，注意勿与同月数论预印本混淆 |
| **Step-Audio 系列** | v1 **`arXiv:2502.11946`**；v2 `2507.16632`；R1 `2511.15848` | 注意 v1 编号末五位为 `11946`，勿与同月隐私 RLHF 论文混淆 |
| **SELM** | **`arXiv:2312.09747`**（ICASSP 2024） | 离散语音增强语言模型，发表月份为 `2312`，非同年早期医学分割预印本 |
| **YODAS v1 / v3** | v1 **`arXiv:2406.00899`**（ASRU 2023）；v3 **`arXiv:2609.29448`** | 大规模多语语料，v1 arXiv 归档于 `2406`，勿与低照度视觉扩散预印本混淆 |
| **UniPASE** | **`arXiv:2604.14606`**（URGENT 2026 客观第一） | 年份月份为 `2604`，检索与抄录时注意避免将前四位数字倒置 |
| **音频安全规范基准族** | **`AudioSafetyBench / AudioGuard`** (`2604.08867`)、**`SACRED-Bench`** (`2511.10222`)、**`JALMBench`** (`2505.17568`)、**`AJailBench`** (`2505.15406`)、**`Omni-SafetyBench`** (`2508.07173`) | 全书统一使用经一手核验的正式安全基准全称与 arXiv 编号，弃用社区口语拼接简称 |
| **长音频评测规范基准族** | **`BLAB`** (`2505.03054`)、**`AudioMarathon`** (`2510.07293`)、**`VoiceGiraffe`** (`2605.27976`) | 统一区分小时级长音频检索与长程多轮语音记忆三套正式基准 |

### 4.2 十项关键技术规格与同名文献消歧真值表

| 序号 | 模型 / 文献 | 权威核验真值（全书唯一口径） |
| :-: | :--- | :--- |
| 1 | **`Qwen3.5-Omni`** vs. **`Qwen3-Omni`** | `Qwen3.5-Omni`（`2604.15804`）为百亿至数千亿参数级 **3:1 混合注意力（Gated DeltaNet）MoE** 闭源 API 系列（Plus/Flash/Light，256k 上下文 + ARIA 对齐）；**`30B-A3B` 开源 Apache-2.0 检查点是 `Qwen3-Omni`（`2509.17765`）**，二者不可混为一谈 |
| 2 | **`MiMo-Audio`**（`2512.23808`） | `MiMo-Audio-Tokenizer` 内部训练采用 **20 层 RVQ**（词表 `[1024, 1024, 128×18]`，25 Hz）；而 **`MiMo-Audio-7B`** 建模其**前 8 层 RVQ**（200 tok/s），再经 $4\times$ Patch Encoder 压缩至 **6.25 Hz** |
| 3 | **`SING`**（`2504.08907`） | 可穿戴空间语音 LLM，采用**单支单声道麦克风 + 物理微结构**实现方向感知（并非多麦阵列波束形成），在 OmniTalk 上达 `25.72°` 平均 DoA 误差与 `5.3` WER |
| 4 | **两篇同名 `Avatar Forcing`** | **`arXiv:2601.00664`** 为 KAIST/NTU/CVPR 2026 的 *Avatar Forcing*（交互式因果扩散强迫 + 无标签 DPO，~500 ms 延迟）；**`arXiv:2603.14331`** 为浙大/快手可灵团队的 *AvatarForcing*（局部未来滑窗单步流式去噪），引用时须标明编号与机构 |
| 5 | **`Mind the Gap!`** vs. **`CAVA`** | `arXiv:2502.15919` 是 ACL 2025 论文 *Mind the Gap!*（基于 Talk Arena 交互分析）；**CAVA**（`github.com/SALT-NLP/CAVA`）是同团队独立发布的非 arXiv 六维语音助手综合评测套件 |
| 6 | **`SALMONN-omni`** | 规范引用 NeurIPS 2025 正式归档版 **`arXiv:2505.17060`**；早期预印本 `2411.18138` 仅作历史演进括注 |
| 7 | **`SimPOTrans`**（`2610.35042`） | 面向**同声传译（Simultaneous Speech Translation）**的两阶段强化学习策略优化框架，与偏好优化算法 SimPO 同形异义 |
| 8 | **`Mimi` 三档码率口径** | 文献在 `LibriSpeech` 上分别测试过 6 码本（`0.83 kbps`）、8 码本（`1.10 kbps`，Moshi 默认）与 16 码本（`2.20 kbps`，Qwen3-TTS 对比），横向制表须锁定相同码本数与码率 |
| 9 | **非 arXiv 权威期刊与题名规范** | `DiagLLM` 见 *Science China Information Sciences* 68(6):160103（2025，DOI `10.1007/s11432-024-4333-7`）；`2602.07211` 完整题名含 *Multi-Talker*；`2609.26823` 引用 v2 正式题名；`2508.20717` 为评测于 NIH Bridge2AI-Voice v2.0 之 MARVEL 模型论文 |
| 10 | **客观外部未公开边界透明声明** | 闭源模型未公开超参（如 `Qwen3.5-Omni` 精确总参、`PersonaPlex` 与 `SAM Audio` 部分内部超参）、双盲在审文献作者（`TEROS`）与 YouTube 实时存量（`AudioCaps`/`MusicCaps`）均明确标注未公开或非平稳边界，不作主观猜测 |

---

## 延伸与关联导航

- 评测数学原理、四条音频红线与选型决策树：详见正文第 13 章（`13_evaluation-benchmarks-selection.md`）。
- 安全攻防、局部篡改定位、潜空间水印与 2026 年底法规实况：详见正文第 16 章（`16_safety-watermarking-privacy.md`）。
- 机器可读原始快照与锁表：[`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json)、[`codes/chapters/ch00/SOURCES.lock.json`](../SOURCES.lock.json) 与 [`codes/chapters/ch00/THIRD_PARTY.md`](../THIRD_PARTY.md)。
