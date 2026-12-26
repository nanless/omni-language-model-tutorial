# 手册 06 · 权威数据集与基准全谱、闭源技术报告、四层许可陷阱与勘误总账（HB-06）

🌐 **简体中文** ｜ [English](../research_en/06_benchmarks_errata_and_licenses.md)

> **初学者四问导读卡**
>
> - **什么时候看这篇**：读到正文第 15 章评测选型，或准备写论文实验对比表、商用项目立项审核开源许可、核查某篇论文 arXiv 勘误时把这篇当参考字典查。
> - **看完能解决什么**：60 秒锁定六大赛道防饱和基准与商用洁净开源标杆，并按四层许可红绿灯避开非商用数据传染与指标口径漂移。
> - **10 分钟最小跑通路径**：直接读完 `## 0. 初学者速查` 的三张速查卡与按角色路线即可完成选型与立项初筛，无需通读 176 行全表。
> - **什么情况可以先跳过**：如果你还在入门阶段刚接触波形、编解码或语音推理代码，可先跳过本篇长表，专心跑完 `HB-01`、`HB-02` 或 `HB-05` 再回来查阅。

> **手册范围与信息截止日期 2026-12-25**。§0 给出选型入口，§1A 和 §1B 分别列出 88 项语料和 88 组（89 行）基准。§2 汇集模型报告与定量快照。§3 对照 [268 个上游仓库](../SOURCES.lock.json)区分代码、权重、数据与依赖的许可，§4 记录勘误。
>
> **证据说明**。按[索引](README.md)区分源码、报告与官方文档。编号用于定位文献。复核具体结论时，还要检查对应表格、版本和评测条件。未报告的结果标为 `—`。

---

## 0. 初学者速查：任务、基准与许可边界（`2026-12-25`）

从正文第 15 章跳转而来的读者，不必先从头翻阅 176 组（177 行）长表。先按当前角色走最短查阅路线，再用下面三张速查卡在 60 秒内锁定**六大赛道首选基准、商用洁净开源标杆、Top-10 必识资产与许可红绿灯**，最后按编号直达后文完整明细：

- **做论文评测（3 步）**：先看 §0.1 锁定本赛道防饱和基准 → 再到 §1B 查对应 `BXX` 编号的官方划分、指标与漂移警示 → 最后到 §2 核对同口径基线成绩。
- **做商用立项（3 步）**：先扫 §0.3 三十秒红绿灯排除 NC/GPL 禁入项 → 再按 `L01`–`L29` 编号直达 §3.3 核验代码、权重、上游数据与内嵌依赖四层许可 → 需要自备语料时从 §0.2 与 §1A 挑选商用洁净数据集。
- **查单条引用或勘误（1 步）**：直接在页内搜索论文编号或模型名，直达 §4 勘误总账核对已修正的 arXiv 编号与口径差异。

### 0.1 六大赛道 60 秒选型速查卡（同步 `2026-12.json`）

| 赛道 | 首选必跑防饱和基准 | 商用安全开源标杆（Apache-2.0 / MIT / CC-BY） | 闭源参考上限 | 第一避坑提示 |
| :--- | :--- | :--- | :--- | :--- |
| **ASR 转写** | Open ASR（2026 9 集含 `URGENT24`）+ 中文 4 集 | `Cohere Transcribe 2`、`Granite 5.0 TurboCTC`、`Qwen3-ASR-1.7B`、`Parakeet-TDT v2/v3` | `Voxtral 3.1`（Transcribe 3.1） / `Scribe v3` | 经典八集、6 月七集与 12 月九集分开比较 |
| **零样本 TTS** | `Seed-TTS-Eval` + `CV3-Eval` + `TTSDS2` | `Qwen3-TTS-12Hz-1.7B`、`CosyVoice 3`、`Kokoro-82M` | `MiniMax Speech 2.6` / `Eleven v4` | 避开原版 Emilia NC 权重（`L05`）；只认 `SIM-o` |
| **神经编解码** | `LibriSpeech test-clean` + `MUSHRA` | `MOSS-Audio-Tokenizer`、`Qwen-TTS-12Hz`、`Mimi`、`NeuCodec` | — | 锁定同码率与严格因果延迟（如 80 ms） |
| **音频理解推理** | `MMAU-Pro` + `MMAR` + `HalluAudio` | `Qwen3-Omni-30B-A3B`、`Fun-Audio-Chat-30B-A3B`、`MiniCPM-o 4.5` | `Qwen3.5-Omni-Plus` / `Gemini 3.1 Pro` | 标清 `MMAU v05.15.25` 版本并加纯文本消融 |
| **全双工 / Agent** | `Full-Duplex-Bench v3` + $\tau^3$-Voice | `MiniCPM-o 4.5` + `Pipecat` + `Silero VAD v5` + `Smart-Turn v3` | `gpt-live-1.2` / `gemini-live-1 & duplex-1` / `Meta Muse` / `Ava Zero` | 按任务分别报告参数填写得分 |
| **音视频 / 增强** | `WorldSense` + `Daily-Omni` + `URGENT 2026` | `Qwen3-Omni`、`UniPASE`（SE）、`AudioSeal`/`WavMark`（MIT 水印） | `Gemini 3.1 Pro` / `SeedRealtime` | `Video-MME` 严分 `w/ audio`、`w/o sub` 与 `w/ sub` |

### 0.2 初学者必识 Top-10 商用洁净语料与 Top-10 防饱和基准速记表

| 编号与类别 | Top-10 商用洁净语料（见 §1A） | 编号与类别 | Top-10 防饱和必跑基准（见 §1B） |
| :--- | :--- | :--- | :--- |
| `D01` / `D03` | **YODAS v3**（1.1M h 48 kHz CC-BY-3.0）与 **Granary**（ASR ~643k h / AST ~351k h，不可相加，25 欧语 CC-BY-3.0/4.0） | `B50` / `B67` | **Open ASR 9 集（含 `URGENT24`）** 与 **URGENT 2026 SE 挑战赛**（取代 VoiceBank） |
| `D07` / `D11` | **LibriHeavy**（50k h 含标点 CC-BY-4.0）与 **Common Voice v28.0**（296 语种、42,540 h，CC0） | `B02` / `B03` | **MMAU-Pro**（49 技能）与 **MMAR**（四层深度声学推理，抗饱和） |
| `D15` / `D24` | **AISHELL-1**（Apache-2.0 普通话）与 **LibriTTS-R/P**（24 kHz CC-BY-4.0 洁净 TTS） | `B06` / `B07` | **HalluAudio**（三模态幻觉）与 **VoiceGiraffe**（113 h 小时级长音频理解） |
| `D21` / `D40` | **Emilia-YODAS**（114k h CC-BY-4.0，须隔离原版）与 **DuplexChat**（415k h 清单 MIT，不分发音频） | `B10` / `B38` | **Audio MultiChallenge**（多轮口语记忆）与 **Full-Duplex-Bench v3**（打断+工具调用） |
| `D51` / `D57` | **UltraVoice**（830 h MIT 风格对话）与 **FSD50K**（自托管事件库，须按条滤除 NC） | `B44` / `B61` | **$\tau^3$-Voice**（企业合规语音智能体）与 **TTSDS2**（五轴分布距 $\rho=0.67$，辅以 `B71` ASVspoof 5） |

**新手预算时长提醒**：数据集标称的“总小时数”不一定等于可直接用于训练的有效音频时长。例如 `D11`（Common Voice v28.0，2026-12-14）总量 42,540 小时，覆盖 296 语种、逾 3,200 万条；参照 v25.0 公开的细分统计（总量 41,792 小时中已核验 28,377 小时），若只用已核验片段大约占总量的 67.9%。再比如 `D40`（DuplexChat）标注的 415,357 小时仅代表时间戳清单覆盖的播客时长，单独下载仓库清单本身并不包含实际音频文件（音频时长为零小时），须另按源链接核权获取。

### 0.3 30 秒商用合规红绿灯自查（四层核验：代码 × 权重 × 上游数据 × 内嵌依赖）

> **立项前 30 秒速判原则**：开源仓库根目录的 `MIT` 或 `Apache-2.0` 仅覆盖代码层，商用必须同时查清四层许可（完整 `L01`–`L29` 详表见 §3.3）。
>
> - **绿灯直用（Apache-2.0 / MIT / BSD / CC-BY-4.0 / CC0）**：`Qwen3-ASR-1.7B`、`Parakeet-TDT v2/v3`、`Canary-Qwen-2.5B`、`Cohere Transcribe 2`、`Granite 5.0 TurboCTC`、`Qwen3-TTS-12Hz`、`CosyVoice 3`、`NeuCodec`、`Mimi`、`Qwen3-Omni-30B-A3B`、`Streaming Sortformer v2`、`pyannote 3.1` 与 `Kyutai Pocket TTS`（HF 门控可商用，`L13`）、`Silero VAD v5`、`Smart-Turn v3`、`AudioSeal`/`WavMark`/`SilentCipher`、`Emilia-YODAS`（隔离原版）、`DuplexChat`（MIT 清单、不分发音频，须另核源播客）、`UltraVoice`。
> - **黄灯核门槛（营收 / DAU / 框架 / 地域 / 子集限制）**：`Gemma 4`（仅 `E2B`/`E4B`/`12B Unified` 支持音频，见 `L02`）、`LFM2/3`（`≤$10M` 营收，`L15`）、`MiniMax-Music3`（`<$20M` 营收，`L26`）、`LTX-2/2.5`（`<$10M ARR`，`L10`）、`Fish Audio Drama 3`（FACL v1.0/1.1 `<$500k` 且禁托管服务，`L10`）、`Stable Codec/Audio`（`<$1M ARR`，`L17`）、`Baichuan-Omni-1.5`（`<1M DAU` + 书面申请，`L10`）、`livekit/turn-detector`（绑定 LiveKit 框架，`L07`）、`HunyuanVideo-Foley`（排除 EU/UK/KR，`L18`）、`sam-audio`（SAM License，`L13`）。
> - **红灯商用禁入（NC 传染 / GPL 强传染 / 缺 LICENSE）**：`Fish Audio S2-Pro`（Research License 零免费商用额度，`L10`）、原版 `Emilia` 101k 传染权重（`F5-TTS`/`Spark-TTS`/`X-Codec 2.0`/`ZipVoice`/`LLaSE-G1`，`L05`）、`FlowDec`（全 `CC-BY-NC-4.0`，`L06`）、`DiffRhythm 2` 默认 `MuQ-MuLan-large` NC 依赖（`L27`）、`DiariZen` 2026 权重（`CC-BY-NC-4.0`，`L28`）、`Voxtral-4B-TTS`（EARS NC，`L03`）、`Qwen2.5-Omni-3B`（`L01`）、`WenetSpeech`/`Expresso`/`EARS`/`AudioSkills-XL`（`L24`）、`Seed-VC`（`GPL-3.0` 强传染，`L23`）、`Unsloth Studio UI`（`AGPL-3.0`，`L09`）、`LivePortrait` 默认 `InsightFace`（`L11`）、`asvspoof5`/`dynamic-superb`（无根 LICENSE，`L14`）。

---

## 1A. 权威语音、音频与全模态数据集全谱（严格单行单实体，`[B-官方文档与论文]`）

为杜绝多语料捆绑引发的非商用许可传染与编号错配，本节实行**严格“一行一实体”建账规则**，完整拆包并核验全书涉及的 **88 项权威语料**（完整覆盖 54 项核心旗舰库及各细分场景语料）。

### 1A.1 ASR、语音翻译与大规模语音预训练语料（19 项）

| 编号 | 数据集名称 | 权威出处（arXiv / DOI / URL） | 规模与语种 / 采样率 | 声学域与核心标注 | 精确许可与商用边界 | 已知陷阱、污染与漂移警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **D01** | **YODAS v3** | `arXiv:2609.29448`；HF `espnet/yodas3` | **1,100,000+ h**；**147 语种**；**48 kHz** 立体声/多声道 | CC 协议网络视频多语 ASR、SSL、全频带 TTS 与编解码预训练 | **CC-BY-3.0**（署名可商用，须复核视频下架状态） | 较 v1 16 kHz 单声道大幅跃升；长尾语种自动字幕含噪 |
| **D02** | **YODAS v1 / v2** | `arXiv:2406.00899`（ASRU 2023）；HF [espnet/yodas](https://huggingface.co/datasets/espnet/yodas) | **>500,000 h**（论文全量） / HF 用户上传与自动字幕子集 **369,510 h**，149 语种，16 kHz | CC 协议网络视频语音与字幕，亦为 `Emilia-YODAS` 上游源 | **CC-BY-3.0**（署名可商用） | 数据卡中的 manual 表示用户上传，不能据此推断为人工转写 |
| **D03** | **Granary**（NVIDIA） | `arXiv:2505.13404`；HF [nvidia/Granary](https://huggingface.co/datasets/nvidia/Granary) | 数据卡按任务统计，ASR 约 **643k h**（25 语种），译至英语约 **351k h**（24 源语种） | 大规模多语 ASR 与语音翻译（支撑 `Canary-1B-v2` 与 `Parakeet-v3`） | YODAS-Granary 为 **CC-BY-3.0**，MOSEL 为 **CC-BY-4.0**，原音频另核 | 同段音频可承载多项任务，任务时数相加不能用于音频去重计数 |
| **D04** | **VoxPopuli** | `arXiv:2101.00390`；GH [facebookresearch/voxpopuli](https://github.com/facebookresearch/voxpopuli#license) | **~400k h** 无标 / **1.8k h** ASR / **17.3k h** S2ST；23/16/15 语种；16 kHz | 欧洲议会演讲、口音 ASR、SSL 与同声传译语料 | 数据 **CC0**，代码和预训练模型 **CC-BY-NC-4.0**，原音视频另核议会条款 | 正式议会语体，使用 Open ASR 时需排查训练集与测试集重合 |
| **D05** | **Libri-Light** | `arXiv:1912.07875`；GH `facebookresearch/libri-light` | **~60,000 h** 无标注（`small`/`medium`/`large`）；EN；16 kHz | 无监督语音自监督预训练（`wav2vec 2.0`/`HuBERT`/`WavLM`） | **CC-BY-4.0**（LibriVox 公域音源，可商用） | 仅含洁净朗读有声书，缺乏自发不流畅与多人重叠 |
| **D06** | **MLS** | `arXiv:2012.03411`；OpenSLR `SLR94` | **~50,500 h**（44.5k EN + 6k 七欧语）；8 欧洲语种；16 kHz | 多语 ASR、TTS 预训练及 ASVspoof 5 真实语音底座 | **CC-BY-4.0**（可商用） | 英文占比达 88%；朗读风格与自发对话存在域偏移 |
| **D07** | **LibriHeavy** | `arXiv:2309.08105`；GH `k2-fsa/libriheavy` | **~50,000 h**（500h / 5k h / 50k h 三档）；EN；16 kHz | 保留**大小写、标点与前序语境**的长上下文 ASR 与 TTS 语料 | **CC-BY-4.0**（可商用） | 取代旧版 LibriSpeech 成为现代长上下文预训练主力 |
| **D08** | **LibriSpeech** | Panayotov et al., ICASSP 2015；`SLR12` | **~960–1,000 h**（`clean` / `other`）；EN；16 kHz | 经典 ASR 与编解码重建评估（`test-clean`） | **CC-BY-4.0**（可商用） | **`test-clean` ASR 已饱和（<1.5% WER）**，仅留作编解码与健全性基线 |
| **D09** | **LibriSpeech-PC** | `arXiv:2310.02943`；OpenSLR `SLR145` | 标点与大小写恢复后，训练划分合计 873.84 h；EN；16 kHz | 在 LibriSpeech 上恢复大小写与标点的高质量转录变体 | **CC-BY-4.0**（可商用） | 专用于测试端到端 ASR 标点与大小写恢复能力 |
| **D10** | **The People's Speech** | `arXiv:2111.09344`（NeurIPS 2021 D&B）；MLCommons | **~30,000+ h** 对齐语音；EN（多域）；16 kHz | 听证会、播客和 archive.org 等来源的多域英语 ASR | **CC-BY-4.0 与 CC-BY-SA-4.0**（**并非 CC0**） | 按子集保留许可与署名记录，发布改编材料前核查相同方式共享条款 |
| **D11** | **Mozilla Common Voice** | `arXiv:1912.06670`；Mozilla Data Collective（`v28.0`，`2026-12-14`） | **`v28.0`（`2026-12-14`）共 42,540 h、296 语种**（逾 3,200 万条）；[朗读版 v25.0](https://github.com/common-voice/cv-dataset/blob/main/datasets/scripted-speech/CHANGELOG.md) 完整已核验有效时长细分参考：总量 41,792 h、已核验 28,377 h、290 语种 | 众包朗读 ASR、语种识别、口音公平性及 `Seed-TTS-Eval` EN 源 | **CC0-1.0（公共领域，可商用）** | 按版本区分总时长与核验时长，众包录音设备差异大 |
| **D12** | **GigaSpeech (v1)** | `arXiv:2106.06909`；GH `SpeechColab/GigaSpeech` | 共 **40,000 h**，其中 **10,000 h** 为高质量标注（XS～XL），EN，16 kHz | 播客、有声书与视频多域 ASR 语料 | 脚本 **Apache-2.0**；**底层音源为非商用/学术研究条款** | `test` 集位列 HF Open ASR 榜单，商用须排除且复核音源版权 |
| **D13** | **GigaSpeech 2** | `arXiv:2406.11546`；HF [speechcolab/gigaspeech2](https://huggingface.co/datasets/speechcolab/gigaspeech2) | 原始转写 28,338.7 h，其中精修伪标 **22,015 h**；**泰/印尼/越**；16 kHz | 东南亚低资源多语自动爬取与多阶段伪标签精炼 ASR | 数据卡限定非商业研究和教学，音源版权另核 | 有效补足 Whisper/MLS 东南亚短板；原始分片含伪标噪声 |
| **D14** | **WenetSpeech** | `arXiv:2110.03370`；GH `wenet-e2e/WenetSpeech` | **10,000+ h** 强标 + 2,400 h 弱标 + 10k h 无标；ZH；16 kHz | 普通话 10 域网络视频、播客与会议 ASR（`Test_Net`/`Test_Meeting`） | [项目许可页](https://wenet-e2e.github.io/WenetSpeech/)链接 **CC-BY-4.0**，另列非商业下载条件 | 音频版权归原权利人，须另核授权范围 |
| **D15** | **AISHELL-1** | `arXiv:1709.05522`；OpenSLR `SLR33` | **178 h**（400 人）；ZH；16 kHz | 室内安静环境普通话朗读 ASR | **Apache-2.0（可商用）** | 单独拆行区别于 AISHELL-2/4；当前 CER <1% 逼近饱和 |
| **D16** | **AISHELL-2** | `arXiv:1808.10583`；AISHELL 官方申请 | **1,000 h** 普通话干净朗读，论文发布的 iOS 子集 | 普通话朗读 ASR 与工业识别流程研究 | **仅限非商用学术研究** | 不可与 AISHELL-1 混淆商用许可 |
| **D17** | **AISHELL-4** | `arXiv:2104.03603`；OpenSLR `SLR111` | **120 h**（8 通道麦克风阵列）；ZH；16 kHz | 远场多说话人重叠会议转写与说话人日志 | [OpenSLR 111](https://www.openslr.org/111/) **CC-BY-SA-4.0** | 会议分离和日志评测须保留通道与会议划分，发布改编材料时核查相同方式共享条款 |
| **D18** | **CoVoST 2** | `arXiv:2007.10310`；GH `facebookresearch/covost` | **~2,880 h**（21→EN 与 EN→15）；22 语种；48 kHz（Common Voice） | 大规模多语语音到文本翻译（AST）基准与训练集 | 译文 **CC-BY-4.0** + 音源 **CC0**（可商用） | 权威编号为 `2007.10310`（非 fairseq S2T）；偏朗读语体 |
| **D19** | **CVSS (-C & -T)** | `arXiv:2201.03713`；GH `google-research-datasets/cvss` | 两版各约 **1,900 h**，21 语种译至英语，含共享源语音 | 直接语音到语音翻译（`-C` 规范音色 / `-T` 跨语音色迁移） | [CVSS](https://github.com/google-research-datasets/cvss) 为 **CC-BY-4.0**，另核 Common Voice 源语音 | 英文目标语音由合成生成，缺乏自然口语韵律波动 |

### 1A.2 TTS、零样本克隆、表达风格与副语言情感语料（20 项）

| 编号 | 数据集名称 | 权威出处（arXiv / DOI / URL） | 规模与语种 / 采样率 | 声学域与核心标注 | 精确许可与商用边界 | 已知陷阱、污染与漂移警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **D20** | **Emilia（原版 101k）** | `arXiv:2407.05361`；HF [amphion/Emilia-Dataset](https://huggingface.co/datasets/amphion/Emilia-Dataset)（`Emilia` 分片） | **101,654 h**；6 语种（EN/ZH/DE/FR/JA/KO）；**24 kHz** | 经 6 阶段 `Emilia-Pipe` 清洗的野外自发语音，供零样本 TTS | **CC-BY-NC-4.0**（原版 Emilia 分片） | 记录训练所用分片，另核下游权重条款（见 L05） |
| **D21** | **Emilia-YODAS** | `arXiv:2501.15907`；HF [amphion/Emilia-Dataset](https://huggingface.co/datasets/amphion/Emilia-Dataset)（`Emilia-YODAS`） | 约 **113.9k h**（Emilia-Large 共 215.6k h），6 语种，**24 kHz** | 经 `Emilia-Pipe` 精洗的 YODAS2 CC 协议网络口语 | **CC-BY-4.0**（仅 Emilia-YODAS 分片） | 整包含原版 Emilia，使用前按分片核查许可与音频权属 |
| **D22** | **Emilia2** | `arXiv:2611.13614` | **229,000 h**；多语种。筛除低于 24 kHz 的音源，解码为 44.1 kHz 单声道 | 可控**长程语音与多人对话**语料及 `Emilia2-Pipe` 流水线 | 流水线代码 **Apache-2.0**；**数据集 CC-BY-NC-4.0** | 突破 Emilia v1 短句（<30 s）局限，但数据集仍受 NC 约束 |
| **D23** | **WenetSpeech4TTS** | `arXiv:2406.05763`；HF `Wenetspeech4TTS` | **12,800 h**（Premium 945h / Standard 4k / Basic 7.2k）；ZH；16–24 kHz | 源自 WenetSpeech 的按音质分档普通话 TTS 精修库 | **CC-BY-NC-4.0（非商用）** | 继承 WenetSpeech 非商用限制；适作 DNSMOS 分档滤波教学基线 |
| **D24** | **LibriTTS / -R / -P** | `1904.02882` / `2305.18802`（-R）/ `2406.07969`（-P）；`SLR60`/`SLR141` | **~585 h**（2,456 人）；EN；**24 kHz** | 分句洁净 TTS；`-R` 经 Miipher 修复；`-P` 含自然语言风格提示 | **CC-BY-4.0（可商用）** | 商业洁净 TTS/编解码黄金底座；缺乏自发情绪与填充词 |
| **D25** | **AISHELL-3** | `arXiv:2010.11567`；OpenSLR `SLR93` | **~85 h**（88,035 句，218 人）；ZH；**44.1 kHz** | 棚录高保真多说话人普通话 TTS 含拼音与韵律标注 | [OpenSLR 93](https://www.openslr.org/93/) **Apache-2.0** | 棚录朗读风格；说话人数远小于十万小时零样本语料 |
| **D26** | **LJSpeech** | Keith Ito (2017)；`keithito.com/LJ-Speech-Dataset` | **~24 h**（13,100 句，单女声）；EN；22.05 kHz | 单说话人公域非虚构有声书 | **Public Domain（可商用）** | **【历史/健全性基线】**规模过小，仅适合玩具声码器与流匹配调试 |
| **D27** | **CSTR VCTK (v0.92)** | Yamagishi et al., Univ. Edinburgh (2019) | **~44 h**（~110 人，每人 ~400 句）；EN 多口音；**48 kHz** | 多口音棚录语音，用于变声、声纹及 ASVspoof 2019/2021 真音 | **CC-BY-4.0**（部分镜像标 ODC-BY-1.0） | 过度洁净棚录静音偏置曾导致 ASVspoof 2019 检测器在野外失效 |
| **D28** | **Expresso**（Meta） | `arXiv:2308.05725`；HF `ylacombe/expresso` | **~47 h**（~40 h 朗读与即兴，4 演员）；EN；**48 kHz** | 26 种高表现力风格（耳语、大笑、悲伤、歌唱等）与双人即兴 | **CC-BY-NC-4.0（非商用）** | 仅 4 位说话人；仅作学术高表现力韵律微调 |
| **D29** | **EARS**（Meta） | `arXiv:2406.06185`；GH `facebookresearch/ears_dataset` | **100 h** 消声室语音（107 人）；EN；**48 kHz** | 消声室自由表达、22 类情绪、耳语、喊叫与非言语发声 | **CC-BY-NC-4.0（非商用）** | **直接 NC 传染源**（导致 `Voxtral-4B-TTS-2603` 落入非商用协议） |
| **D30** | **ParaSpeechCaps** | `arXiv:2503.04713`（EMNLP 2025）；HF | 论文第 2 版正文列 PSC-Base 人工标注 **282 h**，PSC-Scaled 自动标注 **2,427 h**，EN | **59 类风格标签**与自然语言描述，面向指令可控 TTS | 代码 **MIT**；**数据集与模型 CC-BY-NC-SA-4.0** | 非商用+相同方式共享双重约束；Parler-TTS 谱系代表集 |
| **D31** | **SynParaSpeech** | `arXiv:2509.14946`（ICASSP 2026） | **118.75 h** 带时间戳的中文对话语音 | 自动构建含叹息、清嗓、笑声、停顿、倒吸气和咂舌的副语言对话库 | 开放研究（核验各发布卡片条款） | **独立建账**：曾被误映射至 `NonSpeech7k`，二者完全独立 |
| **D32** | **NonSpeech7k** | Rashid, Li, & Du (2023), *IET Signal Processing* 17(6):e12233；DOI `10.1049/sil2.12233` | **7,014** 条，6,289 条训练和 725 条测试，32 kHz 单声道 | 7 类非言语人声：呼吸、咳嗽、哭泣、笑声、尖叫、喷嚏、哈欠 | [Zenodo 说明](https://zenodo.org/records/6967442)列 **CC-BY-NC-SA-4.0**，限定非商业学术研究，另核音源 | 无 arXiv 编号；与 `SynParaSpeech`（`2509.14946`）严格拆离 |
| **D33** | **VocalSound** | `arXiv:2205.03433`（ICASSP 2022） | **21,024** 条众包片段（3,365 受试者）；非言语人声；44.1 kHz | 6 类人声发声（笑、叹、咳、清嗓、喷嚏、吸鼻）含年龄/母语元数据 | [VocalSound](https://github.com/YuanGongND/vocalsound) **CC-BY-SA-4.0** | 与 NonSpeech7k 的类别和许可均有差异，合并前核对标签和来源 |
| **D34** | **IEMOCAP** | Busso et al., *LRE* 2008（USC SAIL） | **~12 h**（10,039 句 / 5,531 四类核心）；EN | 表演式双人音视频+动捕情感分类与连续效价/唤醒度 | **门控学术专属 DTA（非商用）** | 样本量偏小且为表演情感，不可作唯一 SER 商业验收集 |
| **D35** | **MSP-Podcast** | Busso et al., *IEEE TAC*（UTD） | **v2.0 ~409 h**（6,000+ 说话人）；EN | 自然播客情感分类与连续唤醒度/效价/支配度标注 | **门控学术专属 DTA（非商用）** | 规模最大的自然语音情感库，须单独申请商业授权 |
| **D36** | **MELD** | `arXiv:1810.02508`（ACL 2019） | **~13,700 句**（1,433 场情景剧对话）；EN | 多人情景剧音视频文本多模态情感识别 | **GPL-3.0（强传染开源协议）** | **单独拆行防协议混淆**：影视片段含版权且代码/脚本受 GPL-3.0 约束 |
| **D37** | **RAVDESS** | Livingstone & Russo, *PLoS ONE* 2018 | **7,356** 个音频/视频文件（24 演员）；EN；48 kHz | 8 类情绪语音与歌声强弱两档棚录对照 | **CC-BY-NC-SA-4.0（非商用）** | 固定语句表演语音，缺乏自然语境，且为非商用协议 |
| **D38** | **ESD** | Zhou et al., ICASSP 2021 | **>29 h**（35,000 句，20 人）；EN、ZH | 5 种平行情绪中英语音，适配情感语音转换与合成 | **学术与教学申请制（非商用）** | 中英平行情感对齐度高，但不具商业分发许可 |
| **D39** | **EmoBox** | `arXiv:2406.07162`；GH `emo-box/EmoBox` | 汇总 **32 套情感语料**；**14 语种** | 多语种统一语音情感识别（SER）评测框架与划分 | 框架代码 **MIT**；**底层 32 套数据各自保持原协议** | 评测工具可自由集成，商用训练须逐库剥离 NC/DTA 子集 |

### 1A.3 口语对话、全双工与语音助手对齐语料（16 项）

| 编号 | 数据集名称 | 权威出处（arXiv / DOI / URL） | 规模与语种 / 采样率 | 交互模态与核心标注 | 精确许可与商用边界 | 已知陷阱、污染与漂移警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **D40** | **DuplexChat** | `arXiv:2607.04941`（东京大学 / AIST） | **415,357 h**（EN 282,634 h + JA 132,723 h） | 野生播客说话人分离构造的超大规模双轨全双工时间戳清单 | **时间戳清单 MIT（不分发音频；底层播客须逐源核验商用权）** | 规模达 Fisher 200 倍；仅分发元数据指针且分离偶有串音 |
| **D41** | **Seamless Interaction** | `arXiv:2506.22554`（Meta AI） | **>4,000 h**（4,000+ 参与者）；EN | 面对面高清音视频双人对话，含头部/视线/表情/手势与轮次标注 | **Meta 研究许可（非商用 / 门控）** | 多模态社交交互与数字人驱动标杆（见正文第 9、19 章） |
| **D42** | **WildTurn** | `arXiv:2608.28630` | **~2,981 h** 真实立体声对话；EN | 面对面与电话多轮对话，标注主动/被动轮次与回馈词风格 | 开放研究（核验代码/HF 发布页协议） | 弥合棚录 Fisher/CANDOR 与野外主动轮次交互鸿沟 |
| **D43** | **Fisher English** | Cieri et al., LREC 2004 ([LDC2004S13](https://catalog.ldc.upenn.edu/LDC2004S13) + [LDC2005S13](https://catalog.ldc.upenn.edu/LDC2005S13)) | **~1,960 h**（~11,699 通双轨电话）；EN；**8 kHz** | 自发双轨电话对话；`Moshi` 与 `dGSLM` 奠基预训练语料 | **LDC 付费成员许可（受限）** | 8 kHz 窄带电话音质；衍生权重商用再分发须核查 LDC 条款 |
| **D44** | **Switchboard-1** | Godfrey et al., ICASSP 1992（`LDC97S62`） | **~260 h**（~2,400 通双轨电话）；EN；**8 kHz** | 自发电话对话，含详尽不流畅、回馈词与轮次边界精标 | **LDC 付费成员许可（受限）** | 经典轮次预测（VAP）基准；1990 年代窄带电话声道 |
| **D45** | **CANDOR Corpus** | Reece et al., *Science Advances* 2023（BetterUp） | 约 **850 h**（1,656 场视频聊天），EN | 无剧本双人网络摄像头音视频对话及心理情感量表 | **研究申请制（BetterUp，非商用）** | 用作 `Full-Duplex-Bench v1` 停顿误抢话真实测试集（`pause_tor_candor`） |
| **D46** | **MultiDialog** | `arXiv:2406.07867`；HF `IVLLab/MultiDialog` | **~340 h**（表 2 合计 8,733 场视听对话）；EN | 棚录面对面多轮口语视听对话，含轮次级情绪标注 | **CC-BY-NC-4.0（非商用）** | 高价值学术视听对话微调集，与 Seamless Interaction 互补 |
| **D47** | **SpokenWOZ** | `arXiv:2305.13040`（NeurIPS 2023） | **249 h**（5,700 场人人对话）；EN | 覆盖 8 类企业场景的口语任务型对话状态跟踪（DST） | **CC-BY-NC-4.0（非商用）** | 与 `DailyTalk` 严格拆行；企业级口语槽位填充基准 |
| **D48** | **DailyTalk** | `arXiv:2207.01063` | **~20 h**（2,541 场双人棚录对话）；EN；44.1 kHz | 棚录高保真对话式 TTS 语料 | **CC-BY-SA-4.0（相同方式共享）** | 独立拆行避免与 SpokenWOZ 混淆；商业衍生须守 SA 条款 |
| **D49** | **VoiceAssistant-400K** | `arXiv:2408.16725`（*Mini-Omni*）；HF [gpt-omni/VoiceAssistant-400K](https://huggingface.co/datasets/gpt-omni/VoiceAssistant-400K) | HF 训练集约 **470k 行**，EN，按记录计数，未按指令去重 | 口语化改写文本经 TTS 渲染的语音助手 SFT 语料 | **Apache-2.0（可商用）** | 纯合成 TTS 音频，须混入真实人声以防合成韵律塌缩 |
| **D50** | **InstructS2S-200K** | `arXiv:2409.06666`（*LLaMA-Omni*） | **200,000** 条指令对；EN | 面向端到端语音助手的口语化改写指令与响应音频 | 开放研究（核验 HF 与底层音频生成条款） | 合成问答分布单一，仅适合早期 S2S 冷启动对齐 |
| **D51** | **UltraVoice** | `arXiv:2510.22588`；GH `bigai-nlco/UltraVoice` | **>830 h**（100,770 组口语对话）；EN、ZH 多语 | 覆盖情绪、语速、音量、口音与语种的风格可控 S2S 微调集 | **MIT（可商用）** | 稀缺的大规模 MIT 商业洁净风格可控口语对话微调库 |
| **D52** | **StyleTalk** | `arXiv:2402.12786` | 风格对照口语对话集；EN | 相同文本、不同说话风格应答对照，测试副语言感知 | 开放研究（核验发布页条款） | 规模较小，适合作为副语言风格响应评估辅助集 |
| **D53** | **PodcastFillers** | `arXiv:2203.15135` | 约 **35,000** 个填充词和 **50,000** 个其他声音标注，EN | 真实播客口语填充词（uh/um）、笑声与呼吸时间戳标注 | 开放研究 / CC（核验播客源音频条款） | 适合训练真实口语填充词与自然停顿检测器 |
| **D54** | **Magic Data Full-Duplex** | `arXiv:2509.04093` | **~15 h** 双轨声学隔离对话；ZH、EN | 真实人类重叠、笑声、回馈词与自然打断双轨录音 | 开放研究（核验魔搭/Magic Data 发布条款） | 体量偏小但声学完全隔离，适合全双工精调与校验 |
| **D55** | **Audio-Alpaca** | `arXiv:2404.09956`（*Tango 2*）；HF | **~15,000** 组偏好三元组（优/劣）；EN 通用音频 | 文本到音频扩散/流匹配模型 DPO 偏好对齐语料 | 开放研究（复核上游 AudioCaps/WavCaps 条款） | 首个代表性音频 DPO 偏好集，负样本含合成扰动 |

### 1A.4 通用音频事件、音频字幕、音乐与音视频联合语料（24 项）

| 编号 | 数据集名称 | 权威出处（arXiv / DOI / URL） | 规模与模态 | 核心任务与标注特征 | 精确许可与商用边界 | 已知陷阱、污染与漂移警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **D56** | **AudioSet** | Gemmeke et al., ICASSP 2017 | **~2.08M** 条 10 s 片段（~5,800 h）；632 类本体 | 弱标注通用音频事件分类与 SSL 预训练（`Audio-MAE`/`BEATs`） | 元数据 **CC-BY-4.0**；**YouTube 音源链接衰减与 ToS 受限** | **严重链接衰减**：至 2026 年逾 15%–25% 片段失效且类别极不均衡 |
| **D57** | **FSD50K** | `arXiv:2010.00475`（IEEE TASLP 2021）；Zenodo | **51,197** 条（~108.3 h）；200 类；44.1 kHz | 通用声音事件的片段级人工弱标签，未标事件起止时间，含 Freesound 波形 | **逐条混合**：CC0 / CC-BY / **CC-BY-NC**（商用须按条剔除 NC） | 使用时区分片段分类与事件定位，并逐条核对音频许可 |
| **D58** | **AudioCaps** | Kim et al., [NAACL 2019](https://aclanthology.org/N19-1011/) | 原论文约 **46k** 段音频，EN 字幕 | 人工撰写通用音频字幕与文本到音效核心评测集 | 元数据 **MIT / CC-BY**；**依赖 YouTube 音源** | 独立于 Clotho 拆行；受 YouTube 下架影响各研究复现分母不一 |
| **D59** | **Clotho v2.1** | `arXiv:1910.09387`；Zenodo | 公开描述表共 **5,929** 段（开发 3,839、验证 1,045、评测 1,045），每段 5 句，EN | 人工音频字幕与文本到音频评估（Freesound 自托管） | [Zenodo v2.1](https://zenodo.org/records/4783391) 的描述文本限非商业使用并要求署名，音频逐条核查 Freesound 许可 | 报告采用的划分，未公开参考描述的测试集单列 |
| **D60** | **WavCaps** | `arXiv:2303.17395`（IEEE TASLP 2024） | **~403,050** 音文对（~7,568 h）；EN | 大模型重写 Freesound/BBC SFX/AudioSet 音频字幕 | **混合含非商用传染**：**BBC Sound Effects 严格非商用** | 商用 T2A 与 Audio-LLM 训练前必须剥离 BBC SFX 与 NC Freesound 分片 |
| **D61** | **Auto-ACD** | `arXiv:2309.11500`（ACM MM 2024） | 论文 **>1.5M** 音文对，[数据卡](https://huggingface.co/datasets/Loie/Auto-ACD) **>1.9M**，EN | 结合视觉与音频元数据生成的视听融合音频字幕 | 开放研究元数据（受 YouTube 音源与衰减约束） | 独立于 `AudioSetCaps` 拆行；屏幕外发声体易诱发视觉向音频幻觉 |
| **D62** | **AudioSetCaps** | `arXiv:2411.18953` | **1.9M** AudioSet 对（含 VGGSound/YT-8M 共 **~6.0M**）；EN | 经 CLAP 幻觉过滤的细粒度大规模音频字幕库 | 开放研究元数据（CC-BY / YouTube 音源条款） | 明确区分 `1.9M` 单库与 `6.0M` 全集口径；受 YouTube 可达性影响 |
| **D63** | **AudioSkills & AudioSkills-XL** | AF2 `2503.03983` / AF3 `2507.08128` / HF [nvidia/AudioSkills](https://huggingface.co/datasets/nvidia/AudioSkills) | **~10,000,000** QA 对（`-XL` 新增 4.5M）；EN 音/语/乐 | 面向时间、计数、归因与乐理的技能定向声学推理问答 | **NVIDIA OneWay Noncommercial**（含合成 ToS 与上游音源条款） | **高危 NC 陷阱**：仅发布文本 QA（音频另抓），严格非商用 |
| **D64** | **OpenAQA-5M** | `arXiv:2305.10790`（*LTU*） | **1.9M** 封闭式与 **3.7M** 开放式音频问答三元组，EN | 通用音频理解与指令微调基座语料 | 开放研究（底层聚合多套公有/NC 音频集） | 与 `OpenAudioBench` 及 `OpenAudio-S1` 严格区分，勿统称“OpenAudio” |
| **D65** | **DeSTA-AQA5M** | `arXiv:2507.02768`（*DeSTA2.5-Audio*） | **5,000,000** 自生成问答对（~7,000 h 音频）；EN | 借助文本 LLM 自生成对齐数据，防止音频微调诱发文本遗忘 | 开放研究（核验底层各音频子集许可） | 防灾难性遗忘对齐路线代表语料 |
| **D66** | **CoTA (Audio-Reasoner)** | `arXiv:2503.02318` | **1,200,000** 结构化声学思维链样本；EN | 规划→感知→推理→总结四阶段声学 CoT 训练数据 | 开放研究（核验底层开源音频来源） | 面向声学 CoT 冷启动；单纯模仿冗长文本 CoT 易触发倒置缩放 |
| **D67** | **TACOS** | `arXiv:2505.07609` | **~12,000** 条带时间戳片段；EN | 时间戳对齐细粒度音频事件起止定位与字幕 | 开放研究 | 补足粗粒度整段字幕缺失时序边界的短板 |
| **D68** | **CompA** | `arXiv:2310.08753`（ICLR 2024） | 组合对比音文对（顺序与属性绑定）；EN | 评估与训练事件先后顺序（A 先于 B）及声学属性绑定 | 开放研究 | 揭露早期 CLAP 类模型呈“词袋效应”无视事件时序 |
| **D69** | **VGGSound** | `arXiv:2004.14368`（ICASSP 2020） | 原论文 **>210,000** 段视频，310 类 | 视觉可见发声体音画对应与视频配音（V2A Foley）核心基准 | 元数据 **CC-BY-4.0**；**YouTube 音视频版权与链接衰减** | 复现时记录下载日期、有效视频 ID 与类别数 |
| **D70** | **Slakh2100** | `arXiv:1909.08494`（WASPAA 2019）；`slakh.com` | **2,100** 首多轨器乐曲（~145 h）+ MIDI；44.1 kHz | 多轨音乐源分离与符号 MIDI 到音频合成 | **CC-BY-4.0（可商用）** | 虚拟采样器渲染缺乏真实声学串音与人声演唱 |
| **D71** | **MTG-Jamendo** | Bogdanov et al., ICML 2019 ML4MD Workshop；Zenodo（**无 arXiv**） | **55,701** 首完整音乐曲目（195 标签）；44.1 kHz MP3 | 流派、乐器与情绪自动标注及版权可追溯音乐预训练 | **逐曲 Creative Commons**（含大量 **CC-BY-NC / ND** 曲目） | 独立于 FMA 拆行且**无 arXiv 编号**；商用须逐曲过滤 NC/ND |
| **D72** | **FMA** | `arXiv:1612.01840`（ISMIR 2017）；GH `mdeff/fma` | **106,574** 首，音频共 **343 天**，存储量 **917 GiB**，161 流派 | 大规模开源原始波形音乐信息检索（MIR）与理解 | **逐曲 Creative Commons**（含大量 **CC-BY-NC / ND**） | 直接托管波形优于无音频的 MSD；商用须严格过滤曲目级协议 |
| **D73** | **MusicCaps** | `arXiv:2301.11325`（*MusicLM*） | **5,521** 条音乐专家撰写描述（10 s 片段）；EN | 文本到音乐（T2M）经典评测集 | 描述 **CC-BY-SA-4.0**；**依赖 YouTube AudioSet 音源** | 链接衰减叠加 SA 协议，新评测宜配 `SongDescriber` 与 `MuChoMusic` |
| **D74** | **LP-MusicCaps** | `arXiv:2307.16372`（ISMIR 2023） | **~2.2M** 伪音乐描述（500k 曲）；EN | 大模型将标签扩写为自然语言音乐字幕用于对齐预训练 | 元数据 **CC-BY-4.0**；**依赖原始音乐库授权** | 伪描述存在乐理细节幻觉，适合预训练而非黄金评测 |
| **D75** | **MusicBench** | `arXiv:2311.08355`（*Mustango*）；HF | **>52,000** 音乐片段；EN 乐理描述 | 含和弦、节拍、调性与速度等显式乐理控制标注 | 开放研究（核验 HF 衍生音频条款） | 弥补通用音乐描述缺少精确和弦/BPM 控制的缺陷 |
| **D76** | **SongDescriber (SDD)** | `arXiv:2311.10057`（NeurIPS 2023 Workshop） | **706** 曲 / **~1,100** 人工描述；44.1 kHz | 版权洁净的音乐字幕与跨模态检索评估集 | 描述 **CC-BY-SA-4.0** + CC 音乐源 | 避免 YouTube 链接衰减，适合稳定复现音乐理解评测 |
| **D77** | **MUSIC-AVQA** | `arXiv:2203.14072`（CVPR 2022） | **45,867** 音视频问答对（9,288 视频）；EN | 乐器时空定位、计数与音画联合推理问答 | **CC-BY-NC-4.0（非商用）** | 独立于 VALOR 拆行；高占比视觉先验需防单模态捷径 |
| **D78** | **VALOR** | `arXiv:2304.08345` | VALOR-1M 预训练 **1.18M** 条，VALOR-32K 评测 **32k** 条，均为人工视听描述，EN | 视-听-文三模态联合字幕与检索预训练 | 脚本 **MIT**；**YouTube 音视频源另核** | 与 `MUSIC-AVQA` 协议不同，须分账管理 |
| **D79** | **Ego4D** | `arXiv:2110.07058`（CVPR 2022） | **3,670 h** 第一视角视频，其中部分带音频 | 第一视角说话人日志、活跃说话人检测与视听长程记忆 | **门控非商用协议（须签署授权）** | 极佳具身与智能眼镜场景基准，严格不可直接商用 |

### 1A.5 临床病理、生物声学、多语语码转换与具身边缘语料（9 项）

| 编号 | 数据集名称 | 权威出处（arXiv / DOI / URL） | 规模与语种 / 领域 | 声学域与核心标注 | 精确许可与商用边界 | 已知陷阱、污染与漂移警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **D80** | **Speech Accessibility Project (SAP)** | `arXiv:2507.22047`（SAP-240430，UIUC；一作 X. Zheng） | **~415 h**，**524** 位受试者；EN 构音障碍语音 | **5 类病因**：帕金森（~73.4%）、唐氏综合征、渐冻症、脑瘫、脑卒中 | **严格 UIUC / 行业伦理 DUA**（不可再分发与声纹滥用） | 无障碍临床 ASR 黄金语料；须守临床伦理合规 |
| **D81** | **Bridge2AI-Voice v2.0** | NIH Bridge2AI-Voice；评测见 MARVEL `2508.20717` | [v2.0.0](https://physionet.org/content/b2ai-voice/2.0.0/) 含 442 名参与者、19,271 段录音的衍生特征 | 覆盖神经退行（帕金森）、抑郁、喉部与呼吸病理筛查 | **严格 NIH / PhysioNet 临床伦理 DUA** | 涉及医疗器械法规边界（见正文第 17、19 章），不可越权诊断 |
| **D82** | **BirdSet** | `arXiv:2403.10380`；HF `DBD-research-group/BirdSet` | **>6,800 h** 训练（>520k 聚焦录音）+ **>400 h** 声景评估；**~10,000** 鸟类物种 | 大规模生物声学分类，显式评测聚焦录音→野外声景协变量偏移 | 数据 **CC-BY-NC-4.0**（已滤除 `CC-ND`）；代码 **BSD-3-Clause** | 与 `BEANS-Next` 构成第 20 章生物声学域偏移双柱 |
| **D83** | **SwitchLingua** | `arXiv:2506.00087` | 大规模多语语码转换语音库；多语种 | 跨语种句内/句间自然语码转换 ASR 与理解 | 开放研究（核验发布页许可） | 评估多语模型避免强语言吞并弱语言的必测语料 |
| **D84** | **CS-Dialogue** | `arXiv:2502.18913` | **104 h** 中英自发语码转换对话；ZH-EN | 真实中英混说对话转写与声调/语码切换分析 | 开放研究（核验发布页许可） | 聚焦中英混合口语，避免纯朗读式人工拼接失真 |
| **D85** | **AfriSpeech-Dialog** | `arXiv:2502.03945` | **50 场**非洲口音英语模拟对话 | 医疗与非医疗场景下的口音 ASR、说话人日志与摘要 | 开放研究（核验 CC/研究条款） | 评测时区分模拟场景与自然采集的临床会话 |
| **D86** | **AfriSpeech-MultiBench** | `arXiv:2511.14255` | **100 多种非洲英语口音**，覆盖 10 多个国家和 7 个应用领域 | 涵盖临床、金融、泛域的多国口音 ASR 综合鲁棒评测 | 开放研究（核验发布页条款） | 弥补欧美主导榜单在非洲口音上的系统性盲区 |
| **D87** | **OmniTalk (SING)** | `arXiv:2504.08907` | 以 LibriSpeech 为基础合成的方位语音，EN | 单麦物理微结构方位角估计（DoA）与方向性语音转写 | 开放研究 | 物理单麦微结构路线，非多麦阵列波束形成 |
| **D88** | **LIBERO-Audio** | `arXiv:2610.16313` | **8 项**接触声学机器人操作任务；视听具身 | 波形级因果听觉历史（碰撞/滑动/抓取声）与机械臂轨迹绑定 | 开放研究 | 验证具身 Audio-VLA 听觉闭环不可或缺性的核心任务集 |

---

## 1B. 权威评测基准与挑战赛全谱（严格单行单实体，`[B-官方文档与论文]`）

本节将全书跨任务评测体系严格按单行单实体拆包为 **88 项核验基准**（完整覆盖 62 组核心前沿基准族并拆离全部复合条目），覆盖全模态推理、长上下文、全双工、智能体工具调用、语音识别与日志、语音合成、音频增强与安全防伪。

### 1B.1 全模态 / 语音理解、声学推理、幻觉与长上下文基准（27 项）

**B01 评分诊断。** 除测试划分外，一并记录 [MMAU 评分器提交](https://github.com/Sakshi113/MMAU/blob/110127f54c0dfba3faa5ec9feee4a7e4148679c5/evaluation.py#L8)。保留原协议分数，另报总题数、受评题数、答对数。缺预测键会跳过该题，空字符串仍计入分母。

| 两道合成题 | 覆盖率 | 已评正确率 |
|---|---|---|
| 首题正确，次题缺键 | 1/2 | 1/1 |
| 首题正确，次题空串 | 2/2 | 1/2 |

正确答案为 `rain`、干扰项为 `wind` 时，词集规则可能接受 `not rain`。颠倒 `rain thunder` 的顺序也会保留相同词集。应另查否定和时序，不能用这些构造题推断公开成绩偏差。

将原评分器的单题判定作为 `correct` 传入。此函数仅补记覆盖率，保留每道题原来的判定。

```python
def coverage_diagnostic(item_ids, predictions, correct):
    evaluated = [k for k in item_ids if k in predictions]
    hits = sum(bool(correct(k, predictions[k])) for k in evaluated)
    return {"total": len(item_ids), "evaluated": len(evaluated), "correct": hits,
            "coverage": len(evaluated) / len(item_ids) if item_ids else None,
            "accuracy_scored": hits / len(evaluated) if evaluated else None}
```

| 编号 | 基准名称 | 权威出处（arXiv / URL） | 规模与语种 | 核心评测维度与指标 | 许可协议 | 漂移、污染与误用警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B01** | **MMAU** | `arXiv:2410.19168`（ICLR 2025）；GH `Sakshi113/MMAU` | **10,000** 条 / 27 技能（`test-mini` **1,000**）；EN 语/音/乐 | 专家级多步声学感知与推理；多选准确率（%） | 代码 **Apache-2.0**；混合音频 | **高危划分漂移**：`v05.15.25` 修订 ~25% 题目，同权重跳变 **+5–6 pp**，制表须标版本 |
| **B02** | **MMAU-Pro** | `arXiv:2508.13992` | **5,305** 问答对 / **49** 技能；多语/空间/长音频 | 空间、长时、多音频、开放式与多语推理；准确率 / LLM 裁判 | 开放研究 | 按题型分报选择题和开放题成绩，单列空间推理子集 |
| **B03** | **MMAR** | `arXiv:2505.13032`；GH `ddlBoJack/MMAR` | **1,000** 精选真实声学问答；EN / 多语声景 | 信号→感知→语义→文化四层深度声学推理；准确率（%） | **Apache-2.0** | 抗饱和度高（Gemini 3.1 Pro 83.7%、Qwen3.5-Omni-Plus 80.0%、开源 66.4%） |
| **B04** | **MMSU** | `arXiv:2506.04779`；GH `dingdongwang/MMSU` | **5,000** 三元组 / **47** 任务；EN 自然语音 | 语言学理论驱动：语音学、韵律、修辞、句法、语义与副语言；准确率 | 开放研究 | 专测通用声音基准覆盖不到的语言学与副语言深度 |
| **B05** | **SAKURA** | `arXiv:2505.13237`（Interspeech 2025，台大）；GH `ckyang1124/SAKURA` | 4 赛道多跳声学属性问答（性别/语种/情绪/动物）；多语 | 显式剥离**单跳声学感知**与**多跳世界知识推理**；单/多跳准确率 | 开放研究（核验 GH 许可） | 实证 LALM 常在单跳正确感知属性却在多跳推理中丢失传播链 |
| **B06** | **HalluAudio** | `arXiv:2604.19300`；GH `Feiyuzhao25/halluaudio` | **5,720** 人工核验 QA（2,200 语音 / 1,958 音效 / 1,562 音乐）；EN | 按语音、环境声、音乐分列准确率、肯定回答占比和误拒率 | 开放研究 | 区分答案错误、缺少声学证据和过度拒答 |
| **B07** | **VoiceGiraffe** | `arXiv:2605.27976`（Alibaba 等，2026-05） | **1,500** QA / **123** 未剪辑长录音（**113.1 h**，均长 **55.2 min**，34% >1 h）；**EN & ZH** | **超长上下文音频-语言理解**（播客/体育/剧集/新闻单多跳检索）；准确率 | 开放研究 | **核心勘误定性**：是小时级未剪辑音频理解，**非多轮口语对话记忆** |
| **B08** | **BLAB** | `arXiv:2505.03054` | 长对话超过 15 min，最长 2 h；EN | 定位、时长估计、情绪与计数，按任务分别评分 | 开放研究 | 区分完整长对话和短片段嵌入噪声的对照实验 |
| **B09** | **AudioMarathon** | `arXiv:2510.07293` | 90～300 s 的语音、环境声和音乐 | 内容提取、音频分类和说话人信息建模，以 F1 和 ASR 词准确率评分 | 开放研究 | 另报时延与显存峰值。小时级样本见 `BLAB` 和 `VoiceGiraffe` |
| **B10** | **Audio MultiChallenge** | `arXiv:2512.14865`（Scale AI）；GH `ScaleAI/audiomc` | **452** 自然多轮口语对话（47 位真人），**1,712** 细粒度准则；EN | **多轮口语对话记忆**四轴：推理记忆、指令保持、自洽性、语音编辑；通过率 | 开源发布（Scale AI GH） | 多轮口语记忆唯一权威基准，难度极高（`Step-Audio-R1.5` 41.15%，`StepAudio 3` 49.3%） |
| **B11** | **ParaPairAudioBench** | `arXiv:2606.24648`（Jeon 等，NAVER Cloud） | **5,175** 组音频对；EN | 面向 **LALM-as-a-Judge** 的成对副语言诊断（风格/语速/重音/年龄/性别）；成对准确率 | 开放研究 | 揭露音频裁判位置偏置与校准失真；须核对编号末五位为 `24648` |
| **B12** | **LALM-as-a-Judge** | `arXiv:2602.04796` | **24,000** 组多轮口语对话；EN | 社交安全、毒性与策略合规自动裁判一致性与偏置诊断 | 开放研究 | 独立拆行自 AudioJudge，支撑第 15 章红线 2 裁判失校准论证 |
| **B13** | **AudioJudge** | `arXiv:2507.12705` | 多维语音裁判基准套件；EN | 发音、语速、说话人身份与综合质量成对裁判一致性及冗长偏置 | 开放研究 | 与 `ParaPairAudioBench` 联用验证音频裁判双盲位置交换 |
| **B14** | **AIR-Bench** | `arXiv:2402.07729`（ACL 2024）；GH `OFA-Sys/AIR-Bench` | Foundation 19 任务（~19k 题）+ Chat 2k 开放题；EN 语/音/乐 | 早期统一音频 LLM 理解与开放对话；准确率 + GPT-4 打分 | 代码 **Apache-2.0**；数据 **CC-BY-NC-SA-4.0** | GPT-4 纯文本裁判忽略输出声学质量，仅作历史横向参照 |
| **B15** | **AudioBench** | `arXiv:2406.16020`；GH `AudioLLMs/AudioBench` | **8** 类任务覆盖 **26** 套公开集（含指令遵循）；EN / 多语 | 统一测试语音理解、声学场景、副语言与指令遵循；WER / Acc / 裁判 | 框架 **Apache-2.0**；混合上游数据 | 标准化评测支架，商用部署前须逐子集复核数据许可 |
| **B16** | **VoiceBench** | `arXiv:2410.17196`；GH `MatthewCYM/VoiceBench` | 按[仓库清单](https://github.com/MatthewCYM/VoiceBench)选取子集。`mmsu` 含 3,074 条合成问题；EN | 口语助手指令遵循、知识问答、噪声鲁棒与拒答；0–100 综合分 | 代码 **Apache-2.0** | 该子集改编自 MMLU-Pro。另见 B04 的 5,000 条自然语音，二者需分列 |
| **B17** | **OpenAudioBench** | HF `baichuan-inc/OpenAudioBench` | **2,701** 样本（5 子集：Reasoning/LlamaQ/WebQ/TriviaQA/AlpacaEval）；EN | 语音问答、逻辑推理与开放指令；准确率 / GPT-4 裁判 | **Apache-2.0** | 高度源自 TTS 重录文本基准，须防文本预训练污染 |
| **B18** | **Big-Bench Audio** | Artificial Analysis (2025)；HF `ArtificialAnalysis/big_bench_audio` | **1,000** 条 TTS 合成逻辑题（4 类 BBH）；EN | S2T 与 S2S 多步逻辑推理，量化相对纯文本 BBH 的“语音税” | 开放评测集（HF） | 源自 BBH 文本易受污染，S2T 迅速趋近饱和（`Step-Audio-R1` 98.7%） |
| **B19** | **SD-Eval** | `arXiv:2406.13340`（NeurIPS 2024）；GH `amphionspace/SD-Eval` | **7,303** 句 / **8.76 h**（8 上游集）；EN | “言外之意”口语对话响应：情绪、口音、年龄、背景声；文本指标、LLM 裁判与人工评分 | 封装 **Apache-2.0**；混合上游音频 | 单轮评估；建议在最小声学对比对上测验以防文本捷径 |
| **B20** | **URO-Bench** | `arXiv:2502.17810`（EMNLP 2025 Findings）；GH `Ruiqi-Yan/URO-Bench` | `Basic`/`Pro` 双轨 × 20 = **40 套集**（mini 1k）；EN、ZH 多语 | 理解（U）、推理（R）、多轮口语交互（O）全栈评测；多指标 | 框架 **MIT**；混合 40 集协议 | 须分轨报告 Basic 与 Pro 成绩，避免宏平均掩盖短板 |
| **B21** | **WildSpeech-Bench** | `arXiv:2506.21875`（Tencent） | **1,100** 条英语查询，含合成语音和真人录音，另做噪声增强 | 5 类意图含**副语言主导型**（停顿/重音/语气/口吃/近音词）；准则裁判 | **CC-BY-4.0** | 按查询核对评分准则，单列 100 条副语言查询 |
| **B22** | **VoxEval** | `arXiv:2501.04962`（ACL 2025） | **13,938** 组语音问答（MMLU + 口语数学公式）；EN 多音色/口音 | 纯音频进/出 S2S 知识、声学鲁棒与口语数学推理；S2S 准确率 | **CC-BY-4.0** | 测验口语数学公式“语音税”；须对照纯文本 MMLU 记忆基线 |
| **B23** | **S2S-Arena** | `arXiv:2503.05085` | **1,243** 条口语查询，4 级交互 | 比较两段匿名语音回应对语义和副语言指令的遵循，按胜负更新 Elo | 学术研究 | 区分人工偏好与自动裁判评分，另报一致性 |
| **B24** | **IFEval-Audio** | `arXiv:2505.16774` | **280** 组结构化约束三元组；EN | 音频配文字指令，自动核对输出格式和其他约束；规则通过率（%） | **Apache-2.0** | 与 `Speech-IFEval` 共同替代不存在的社区拼接基准名 |
| **B25** | **Speech-IFEval** | `arXiv:2505.19037` | 语音任务附加文字输出约束；EN | 对照语音模型与原文本模型的级联系统，以指令遵循率的相对差计算**遗忘率** | 开放研究 | 第 12 章防灾难性遗忘对齐实验的标准标尺 |
| **B26** | **Dynamic-SUPERB v1** | `arXiv:2309.09510`（ICASSP 2024） | 33 项任务和 22 套数据集组成 55 个评测实例；多语 | 早期开放式语音指令微调动态协同基准；分任务准确率 | **无根目录 LICENSE（见 `L14`）** | 权威编号为 `2309.09510`；迭代主力已迁移至 Phase-2 |
| **B27** | **Dynamic-SUPERB Phase-2** | `arXiv:2411.05361`（ICLR 2025）；GH `dynamic-superb/dynamic-superb` | **180 项**语音、音乐与环境声任务，含分类、回归及序列生成；多语种 | 面向通用音频大模型的广泛开放任务泛化评估；分任务指标 | **无根目录 LICENSE（混合多源，`L14`）** | 仅限内部学术评估，不可直接打包进商业发行物 |

### 1B.2 三模态音视频全模态基准（7 项）

| 编号 | 基准名称 | 权威出处（arXiv / URL） | 规模与语种 | 核心评测维度与指标 | 许可协议 | 漂移、污染与误用警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B28** | **OmniBench** | `arXiv:2409.15272` | **1,142** 组三模态问答；EN | 强制联合图-音-文三模态推理；多选准确率（%） | 开放研究 | GPT-4o 的 57.62% 使用图像与音频转写文本（[表 4](https://arxiv.org/html/2409.15272v6)）。原始音频输入见表 3。 |
| **B29** | **WorldSense** | `arXiv:2502.04326` | **3,172** QA / **1,662** 视频；EN 视听 | 8 大真实领域 / 26 任务全模态音视频理解；多选准确率 | 开放研究（YouTube 视频源） | 仍有较大提升空间（`Gemini 3.1 Pro` 65.5%，`Qwen3.5-Omni-Plus` 62.8%）；受链接衰减影响 |
| **B30** | **Daily-Omni** | `arXiv:2505.17862` | **1,197** 组日常音视频 QA；EN 视听 | 音画时间对齐与日常事件因果推理（随机基线 25%）；准确率 | 开放研究（YouTube 源） | 2026 进展极快：`WITA-Omni 1.0` 86.22%、`Qwen3.8-Omni-Flash` 85.10%、`MiniCPM-o 4.5` 80.2% |
| **B31** | **AV-Odyssey Bench** | `arXiv:2412.02611` | **4,555** 条人工标注多选题；EN 视听 | **26 任务 / 10 域**，强绑定音高/响度/音色/旋律/时长与画面；准确率 | 开放研究 | 专程阻断仅靠画面猜答案的视觉单模态捷径 |
| **B32** | **OmniVideoBench** | `arXiv:2510.10689`；GH `NJU-LINK/OmniVideoBench` | **1,000** QA / **628** 视频（最长 **30 min**）含 CoT 轨迹；EN 视听 | **13 类题型**侧重长视频音画互补与逻辑一致性；准确率 + 轨迹评 | 开放研究 | 最长 30 min 时长直接暴露抽帧降采样与音频分块失步 |
| **B33** | **Video-MME** | `arXiv:2405.21075` | **2,700** 题（Short / Medium / Long）；EN 视听 | 综合多时长视频与音画理解；准确率（%） | 开放研究（YouTube 源） | **口径红线**：不可混比 **`w/ sub`**（提供可用字幕）、**`w/ audio`** 与 **`w/o sub`** |
| **B34** | **OVO-Bench** | `arXiv:2501.05510` | 644 段视频，2,814 对问答 | 在线理解视频，区分回溯、当前时刻感知和等待信息后主动响应 | 开放研究（YouTube 源） | 按查询时间点限制可用画面。单列模型是否读取音频 |

### 1B.3 全双工对话、轮次预测与 Voice Agent 工具调用基准（15 项）

| 编号 | 基准名称 | 权威出处（arXiv / URL） | 规模与语种 | 核心评测维度与指标 | 许可协议 | 漂移、污染与误用警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B35** | **Full-Duplex-Bench v1** | `arXiv:2503.04721`；GH `DanielLin94144/Full-Duplex-Bench` | 4 核心轮次赛道（合成 + CANDOR）；EN | 停顿保持、回馈词、平滑接话与用户打断；四类 **TOR**、延迟、质量 | **CC-BY-NC-4.0** | 静态单轮输入；`PersonaPlex` 平滑 0.070 s，`VoiceChat` 停顿误抢 0.153 |
| **B36** | **Full-Duplex-Bench v1.5** | `arXiv:2507.23159`；GH `DanielLin94144/Full-Duplex-Bench` | 扩展多维全双工套件；EN | 细粒度回馈词续说恢复率、打断停顿延迟与重叠处理 | **CC-BY-NC-4.0** | v1 标准搭档（`VoiceChat` 93.0% 恢复率；`Self-Listening` 与 `AdaptDuplex` 核心测集） |
| **B37** | **Full-Duplex-Bench v2** | `arXiv:2510.07838`（ACL 2026） | 流式多轮自动考官框架；EN | 日常、纠错、实体追踪与安全 **4 类交互任务**，含快慢语速压力测试 | **CC-BY-NC-4.0** | 以自动流式多轮考官补齐 v1 静态单轮局限 |
| **B38** | **Full-Duplex-Bench v3** | `arXiv:2604.04847`；GH `DanielLin94144/Full-Duplex-Bench` | 真人不流畅口语多步工具任务；EN | 真实不流畅语音及中途打断下的多步工具调用；**Pass@1**、工具/参数准确率、延迟 | **CC-BY-NC-4.0** | 揭露级联瓶颈：`GPT-Realtime` 0.600 @ 6.89 s 对比级联 0.450 @ 10.12 s 与 33% 打断率 |
| **B39** | **HumDial-FDBench** | `arXiv:2604.21406` | 真人录制双语全双工挑战集；**ZH & EN** | 真实人类声学重叠、笑声、回馈词与打断（零 TTS 拼接）；综合分 / TOR | 开放竞赛条款 | `AdaptDuplex` 达 `69.6–72.9` 分；消除 FDB v1 合成音频域差 |
| **B40** | **DuplexSLA-Bench** | `arXiv:2605.20755` | **2,100** 案例（1,200 轮次 + 900 对话中工具调用）；EN / ZH | 边说边调单/多工具及回馈词触发动作；工具准确率、BC 准确率、延迟 | 开放研究 | 测试非阻塞实时工具触发（`DuplexSLA` 85.56% @ 0.64 s vs 级联 91.33% @ 2.77 s） |
| **B41** | **AnchorSpeech** | `arXiv:2609.05592` | 有序序列中途打断评估集；EN | 异步播放被打断后精确记住“用户实际听到边界”的锚定准确率（%） | 开放研究 | 揭露幻影上下文盲区（`Self-Listening` 将准确率由 **7.8% 跃升至 73.0%**） |
| **B42** | **TickTock-Bench** | `arXiv:2611.06982` | **8 项**分块交错全双工任务；EN | 静音预起草与分块级端到端加速比、解码延迟（ms）与最大实时滞后 | 开放研究 | 四模型的发言块平均加速 2.6～2.8 倍，工具调用块最高 23.4 倍，响应开始前的解码延迟平均降低 73% |
| **B43** | **VoiceAgentBench** | `arXiv:2510.07978`（Krutrim AI Labs） | **>6,000** 条口语查询；**EN + 6 印度语种** | 企业单/多轮工具选择（TS）、结构（TCS）、**参数填充（PF %）**与拒答 | 开放研究 | Qwen2.5-Omni 7B 单工具 TS 为 99.75%，PF 为 1.25%。跨三类任务的 PF 均值为 0.51%。 |
| **B44** | **$\tau$-Voice / $\tau^3$-Voice** | `arXiv:2603.13686`（Sierra AI / Princeton；谱系 `2406.12045`/`2506.07982`）；`taubench.com` | 原论文 278 项任务，覆盖零售、航空和电信 | 按 `pass@1` 统计单次任务成功率，另报语音交互质量 | 代码 **MIT** | 区分论文中的 $\tau$-Voice 和榜单 $\tau^3$-Voice，跨版本需重新核对任务和语种 |
| **B45** | **Audio2Tool** | `arXiv:2604.22821`（Interspeech）；HF `RVtech/Audio2Tool` | **~30,000** 条口语工具查询（8 级复杂度）；EN 端侧场景 | 智能座舱、智能家居与穿戴设备噪声/重叠下的音频原生函数调用；槽位/端到端 | **CC-BY-4.0** | 填补端侧 IoT 工具调用空白，但含合成克隆语音 |
| **B46** | **Real-Time Audio Tool Bench** | Mao 等，[OpenReview 撤回稿](https://openreview.net/forum?id=Ik1wWn6iIr) | **1,040** 实时流式任务（**7 域 / 44 工具**）；EN | 按规则检查显式请求、隐式意图和中途改变主意时的工具、参数和时机 | 按来源核验 | 撤回稿仅供了解评测设计，不据此给接口排名 |
| **B47** | **Talking Turns** | `arXiv:2503.01174` | 轮次转换韵律动态基准；EN | 流畅接话、重叠、尴尬静默与回馈词时机；有监督流畅度裁判 | 开放研究 | 补充第 9 章韵律节奏精细化诊断 |
| **B48** | **Talk Arena（*Mind the Gap!*）** | `arXiv:2502.15919`（ACL 2025，一作 M. Li） | 6 套语音输入、文字输出系统 | 484 位参与者，7,500 次交互，按文字回答做配对偏好判断 | 开放学术 | 另见 `CAVA`。这项试验未评合成语音听感。 |
| **B49** | **CAVA** | [官方仓库](https://github.com/SALT-NLP/CAVA) | 六维语音助手综合评测套件；EN | 轮次转换、指令遵循、函数调用、语气感知、安全与延迟 | 开放学术（GH） | 同团队独立发布的评测套件，勿与 `2502.15919` 混为一篇 |

### 1B.4 ASR、说话人日志与同声传译基准（9 项）

| 编号 | 基准名称 | 权威出处（arXiv / URL） | 规模与语种 | 核心评测维度与指标 | 许可协议 | 漂移、污染与误用警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B50** | **HF Open ASR Leaderboard** | `arXiv:2510.06961`；GH `huggingface/open_asr_leaderboard` | **经典 8 英集** + **2026 `URGENT24` 洁净/含噪配对赛道**；EN + 多语 | 短音频 WER（Whisper 规范化）与吞吐 **RTFx** | 框架 **Apache-2.0**；混合 9 集 | 新增 `URGENT24` 遏制刷榜（含噪降 7–25 pp）；2026 前沿为 **Cohere Transcribe 2** 与 **Granite 5.0 TurboCTC**（`2609.20104`） |
| **B51** | **CHiME-6 / 7 / 8 DASR** | `2004.09249`（6）/ `2306.13734`（7）/ `2407.16447`（8 官方总览） | 40 h 聚餐及 CHiME-6+DiPCo+Mixer6+NOTSOFAR-1 多阵聚合；EN | 未分段远场多麦高重叠转写与说话人日志；**tcpWER** / **cpWER** / DER | CHiME 非商用竞赛协议 | 远场鸡尾酒会黄金基准（配 `MeetEval`）；CHiME-8 总览为 Cornell 等 `2407.16447` |
| **B52** | **AMI Meeting Corpus** | Carletta et al., MLMI 2005 | **100 h**（IHM 近讲 / SDM 单远麦 / MDM 阵列）；EN | 多人会议转写、说话人日志与重叠检测；WER / cpWER / DER | **CC-BY-4.0（可商用）** | 与 AliMeeting 拆行区分许可；AMI SDM 位列 Open ASR 榜单 |
| **B53** | **AliMeeting** | `arXiv:2110.07393`（ICASSP 2022） | **120 h**（8 通道麦克风阵列）；ZH | 中文远场多说话人高重叠会议 ASR 与说话人日志；语音识别用 CER，日志用 DER | **非商用学术研究** | 独立拆行避免与 AMI 商用许可混淆 |
| **B54** | **VoxConverse** | `arXiv:2007.01216`（Chung 等，Interspeech 2020）；GH `joonson/voxconverse` | 原论文表 2 共 448 段视频，开发集 216 段、1,218 min，测试集 232 段、2,612 min | 野外音视频说话人日志（含掌声、笑声与串讲）；DER / JER | 标注 **CC-BY-4.0**；YouTube 链接衰减 | `pyannote` 与 `Sortformer` 核心标尺；权威编号为 `2007.01216`（非 UCSD 论文） |
| **B55** | **DIHARD III** | `arXiv:2012.01477`（`LDC2022S14`） | **~67 h** 覆盖 **11 类高难域**（临床/法庭/儿童/餐厅等）；EN + 中文 | **0.0 s 零宽容边距**多域高难说话人日志；DER（0.0 s）/ JER | **LDC 付费成员许可** | 横向比较 DER 前，须对齐容错边界、重叠计分和语音活动检测条件 |
| **B56** | **FLEURS** | `arXiv:2205.12446`（SLT 2022） | 论文表 2 约 1,400 h 平行朗读语音，**102 语种** | 大规模多语 ASR、语种识别（LID）与 N 向语音翻译；WER / CER / BLEU | **CC-BY-4.0** | 原始录音跨语种麦克风音质波动较大，不宜直接测高保真 TTS |
| **B57** | **FLEURS-R** | `arXiv:2408.06227` | 基于 FLEURS 经 Miipher 声学修复的 102 语平行集；**102 语种** | 多语高保真 TTS 与神经编解码器重建评估；UTMOS / PESQ / WER | **CC-BY-4.0** | 独立拆行，消除原 FLEURS 录制底噪并替代不存在的缩略名 |
| **B58** | **RealSI** | `arXiv:2507.17527`（*Seed-LiveInterpret 2.0*） | 长程多人真实口语中英互译；**ZH ↔ EN** | 真实不流畅语流下的同声语音传译与音色保持；**FLAL**、BLEURT、人工准确度 | 闭源/研究评测集（ByteDance Seed） | 弥补切分洁净 CVSS 与真实长程同传延迟/质量评估的差距 |

### 1B.5 TTS、美学与语音质量评估基准（7 组 / 8 项）

| 编号 | 基准名称 | 权威出处（arXiv / URL） | 规模与语种 | 核心评测维度与指标 | 许可协议 | 漂移、污染与误用警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B59** | **SEED-TTS-Eval** | `arXiv:2406.02430`；GH `BytedanceSpeech/seed-tts-eval` | 原论文客观评测含英文 1,000 条、中文 2,000 条，另设 400 句难例 | 零样本克隆清晰度与相似度；WER（Whisper-v3）/ CER（Paraformer）/ **SIM-o** | 脚本 **MIT**；核验上游音频 | 下载版须另核划分与条数。难例重在重复词与绕口令 |
| **B60** | **EmergentTTS-Eval** | `arXiv:2505.23009` | **1,645** 条高难提示（6 大类）；EN | 情绪、副语言、疑问语调、复杂句法、外语词与难读发音；成对胜率（%） | 开放研究（HF） | 暴露洁净 WER 掩盖的韵律短板（`GPT-4o-audio` 65.17% vs `ElevenLabs v2` 35.53%） |
| **B61** | **TTSDS & TTSDS2** | v1 `2407.12707`；v2 `2506.19441`；GH `ttsds/ttsds` | **200 名评委 / >11,000 人工评分**验证；多语种 | 五维分布距离评估（通用 SSL/清晰度/韵律/说话人/环境）；综合分（$\rho=0.67$） | **MIT** | 解决 MOS 饱和与单一指标刷分，度量真假声学分布距离 |
| **B62** | **CV3-Eval** | `arXiv:2505.17589`（*CosyVoice 3*）；GH `FunAudioLLM/CosyVoice` | 野外客观与主观分片；**9+ 语种 + 中文多方言与口音** | 野外零样本克隆、跨语种、情绪/口音克隆与表达续写；WER/SIM-o/MOS | 脚本 **Apache-2.0**；混合上游音频 | 有效补足 `SEED-TTS-Eval` 仅限洁净英/普通话的盲区 |
| **B63** | **InstructTTSEval** | `arXiv:2506.16381`；HF | **6,000** 测例（3 档 × 1k EN + 1k ZH）；EN、ZH | 三层自然语言控制 TTS：声学参数、风格指令、角色扮演；音频裁判 + 人工 | 开放研究（HF） | 提示可控 TTS 旗舰基准，使用时须持续校准音频裁判偏置 |
| **B64** | **Meta Audiobox-Aesthetics** | `arXiv:2502.05139`；GH `facebookresearch/audiobox-aesthetics` | 覆盖语音、音乐与音效的统一无参考美学模型；通用音频 | 四轴无参考评分（1–10）：**CE** 愉悦度、**CU** 可用性、**PC** 复杂度、**PQ** 制作质量 | **CC-BY-4.0（署名可商用）** | 跨语/乐/效统一美学标尺；辅以 `UTMOSv2`（`2409.09305`）、`SCOREQ`（`2410.06675`）与 `NISQA`（`2104.09494`） |
| **B65** | **TTS-Arena-V2** | GH `TTS-AGI/TTS-Arena-V2` | 持续众包盲测 A/B 偏好投票；多语种 | 开源与商业 TTS 两匿名模型盲听成对偏好排名；Bradley-Terry / Elo 分 | 平台 **Apache-2.0** | 强主观代理指标，但易受短句偏好与提示词抽样分布倾斜影响；与 Artificial Analysis 独立计分不可合并 |
| **B65b** | **Artificial Analysis Speech Arena** | [Artificial Analysis Speech Arena](https://artificialanalysis.ai/text-to-speech/arena) | 持续众包盲测 A/B 偏好投票（含 Provider Voice Arena）；多语种 | 商业与开源语音合成及语音智能体独立面板盲听偏好排名；Bradley-Terry / Elo 分 | 公开评测榜单（独立商业评测平台） | 每个面板独立拟合 Bradley-Terry 并换算 Elo，抽样池与 `TTS-Arena-V2` 不同，不可跨榜直接拼接 Elo 分 |

### 1B.6 音乐推理与语音增强 / 分离基准（5 项）

| 编号 | 基准名称 | 权威出处（arXiv / URL） | 规模与语种 | 核心评测维度与指标 | 许可协议 | 漂移、污染与误用警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B66** | **MuChoMusic** | `arXiv:2408.01337`（ISMIR 2024）；GH `mulab-mir/muchomusic` | **1,187** 人工核验多选题 / **644** 曲；EN 音乐 | 细粒度音乐推理（和声、配器、情绪、文化历史）；多选准确率 | 代码 **MIT**；标注 **CC-BY-SA-4.0** | 与早期合成题集分别评测，用纯文本对照检查语言依赖。早期题集见 `MusicQA`（`2308.11276`） |
| **B67** | **URGENT 2024–2026 Challenge** | `2506.01611`（24）/ `2505.23212`（25）/ `2601.13531`（**26**） | 多库聚合，**8–48 kHz** 变采样率，**7+ 类退化**；多语 | 2026 赛道 1 对七类失真先做多指标筛选，再用真人 MOS 和 CMOS 排名 | 开放竞赛（MIT / CC-BY-4.0 资产） | 现代 SE 主要评测基准，取代 `VoiceBank+DEMAND`；2026 客观第一 **`UniPASE`**（`2604.14606`） |
| **B68** | **DNS Challenge (2020–2023)** | `2001.08662` / `2101.01902`；GH `microsoft/DNS-Challenge` | 数百小时洁净语音 + 约 150 类噪声 + RIR（16/48 kHz）；多语 | 实时深度降噪、耳机/免提与个性化降噪；**DNSMOS P.835**（`2110.01763`）/ WER | 代码及脚本 **MIT**，文档等内容 **CC-BY-4.0**，数据逐源核查 | `URGENT` 前驱标尺，侧重加性降噪而较少覆盖复合编解码退化 |
| **B69** | **WHAM! / WHAMR!** | `1907.01160`（WHAM!）/ `1910.10279`（WHAMR!） | 训练、验证、测试分别含 20,000、5,000、3,000 条混合音频，区分长短两种裁剪规则；EN | 带噪与混响双人语音分离与增强；SI-SDRi（dB）/ PESQ / STOI | **噪声 CC-BY-NC-4.0 + 付费 LDC WSJ0** | 独立拆行自 LibriMix；兼具付费 LDC 与非商用噪声双重门槛 |
| **B70** | **LibriMix** | `arXiv:2005.11262`；GH `JorisCos/LibriMix` | 训练集时长合计为 Libri2Mix **270 h**、Libri3Mix **186 h**；EN | 开源 2/3 说话人语音分离与带噪分离；SI-SDRi / PESQ / WER | 脚本 **MIT**；洁净集 CC-BY；**带噪版继承 WHAM! NC** | **许可陷阱**：使用带噪 WHAM! 混合变体将直接继承 **CC-BY-NC-4.0** |

### 1B.7 安全越狱、深伪反欺骗与语音隐私基准（14 项）

| 编号 | 基准名称 | 权威出处（arXiv / URL） | 规模与语种 | 核心评测维度与指标 | 许可协议 | 漂移、污染与误用警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B71** | **ASVspoof 5** | 总览 `2408.08739`；赛后分析 `2601.03944` | 众包 MLS（~2,000 人 + 30k 辅集），**32 种攻击算法**，**53 支参赛队**；EN | 赛道 1 独立反欺骗；赛道 2 **SASV**（首纳对抗攻击与编解码）；minDCF / **a-DCF** / EER | **非商用研究条款（缺根 LICENSE，`L14`）** | 精确口径为 **32 类攻击 / 53 队**，全面取代棚录偏置严重的 `ASVspoof 2019` |
| **B72** | **PartialSpoof** | `2104.02518` / `2204.05177`；GH `nii-yamagishilab/PartialSpoof` | 整句与细粒度局部拼接篡改集；EN | 词级与亚秒级**局部伪造定位**；段级 EER（%）/ F1 / 点定位 | **CC-BY-4.0** | 第 16 章局部篡改定位必测基准，此前长期缺位 |
| **B73** | **SpoofCeleb** | `arXiv:2409.17285` | **>2.5M 句**，1,251 说话人，23 种 TTS 攻击；EN | 野外非受控真实录音与大规模克隆声反欺骗；EER / minDCF | **CC-BY-4.0（门控）** | 独立拆行，破解早期棚录静音捷径问题 |
| **B74** | **In-The-Wild** | `arXiv:2203.16263` | 论文报告 58 位公众人物的约 37.9 h 真实与伪造录音 | 跨分布真实野外音频深伪泛化检测；EER（%） | **CC-BY-NC-4.0** | 极严苛的域外泛化试金石，众多 ASVspoof 高分模型在此失效 |
| **B75** | **CodecFake+** | `arXiv:2501.08238` | 覆盖 **31 类神经音频编解码器**重建与伪造；EN | 跨神经编解码器伪造检测与溯源（CoRS）；EER / 溯源准确率 | 学术研究 | 独立拆行；区别于 CASIA `2405.04880`/`2406.08112` 与 Wu 等 `2406.07237` |
| **B76** | **DFADD** | `arXiv:2409.08731` | 面向扩散与流匹配 TTS 的深伪语音集；EN | 专测连续潜空间扩散与 OT-CFM 合成器的检测盲区；EER | 学术研究 | 补足传统自回归/GAN 声码器反欺骗集对流匹配合成的漏检 |
| **B77** | **MLAAD** | `arXiv:2401.09512` | 论文第 12 版报告 82 种语言、242 个 TTS 模型、1,565.7 h 合成语音 | 多语种跨架构音频深伪泛化与来源归因；EER / 多语均值 | **CC-BY-NC-4.0** | 弥补纯英文反欺骗评测的跨语种盲区 |
| **B78** | **AudioTrust** | `arXiv:2505.16211`（NeurIPS 2025）；GH `JusperLee/AudioTrust` | **>4,420** 样本，**26 子任务** / 18 配置；EN（含口音/噪声） | **六大可信支柱**：公平、幻觉、安全、隐私、鲁棒、鉴伪；分柱指标 | 代码 **Apache-2.0**；混合含 Freesound NC | 覆盖最全的音频大模型非语义声学可信评测套件 |
| **B79** | **AudioSafetyBench / AudioGuard** | `arXiv:2604.08867` | 多类有害音频与声学越狱提示集；EN / 多语 | 声学安全拒答率、过度拒答与防越狱护栏评估 | 开放研究 | 权威音频安全基准族核心成员，取代非正式缩略名 |
| **B80** | **SACRED-Bench** | `arXiv:2511.10222` | 跨模态声学安全与红队攻击评测套件；EN | 考查语音与音效组合及多人对话中的安全性，报告攻击成功率 | 开放研究 | 独立拆行，聚焦系统级语音对话越狱攻防 |
| **B81** | **JALMBench** | `arXiv:2505.17568` | 面向大音频语言模型的越狱攻击基准；EN | 跨声学变换（语速/音高/噪声/口音）越狱脆弱性；ASR / 拒答率 | 开放研究 | 验证文本安全对齐在声学变换下易被绕过 |
| **B82** | **AJailBench** | `arXiv:2505.15406` | 基础集 1,495 条音频提示，覆盖 10 类风险 | 分列基础集和扰动扩展集的越狱成功率 | 开放研究 | 与 `JALMBench` 互补，聚焦波形级对抗攻击 |
| **B83** | **Omni-SafetyBench** | `arXiv:2508.07173` | 972 个种子样本，24 种模态配置，共 23,328 例 | 评估条件安全分数与跨模态安全一致性 | 开放研究 | 揭露单模态护栏在跨模态拆分攻击下的防御漏洞 |
| **B84** | **VoicePrivacy Challenge** | 奠基 `2005.01387`，第 3 届（2024）报告 `2601.11846` | 多攻击者声纹匿名化基准（LibriSpeech/VCTK/IEMOCAP）；EN | 说话人隐私 **EER ↑**、语言内容保持 **WER ↓**、情绪保持 **UAR ↑** | 开放挑战赛（含门控 IEMOCAP） | 第 16 章 §16.5 语音隐私-效用帕累托边界标准基准 |

### 1B.8 临床、生物声学与工业边缘基准（4 项）

| 编号 | 基准名称 | 权威出处（arXiv / URL） | 规模与领域 | 核心评测维度与指标 | 许可协议 | 漂移、污染与误用警示 |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| **B85** | **BEANS** | `arXiv:2210.12300`（Earth Species Project） | **12 套**跨物种音频分类与检测集；鸟/兽/海洋/两栖 | 经典固定类别生物声学表征评测；准确率 / mAP | 开源脚本 + 混合 CC 数据 | 独立拆行自 `BEANS-Next`，用于与传统 SSL/Perch 对照 |
| **B86** | **BEANS-Next** | `arXiv:2610.10663`（Earth Species Project，2026-10） | **45 项任务**，**37,718** 样本；鸟/哺乳/两栖/海洋/昆虫 | 四层生物声学-语言推理：声学感知、物种识别、场景理解、上下文学习 | 开源数据与代码（按子库 CC-BY / NC-SA） | 2026 重大跃迁：从封闭分类升级为开放式生物声学语言推理（配套 `Perch 2.0` `2508.04665` 与 `NatureLM-audio` `2411.07186`） |
| **B87** | **DCASE 2026 Challenge Task 2** | `arXiv:2606.01578`（一作 **T. Nishida** 等，2026-06）；Zenodo | **双声道**（近麦+远麦）真实与模型工业机械声场（ToyCar/Fan/Valve 等） | 域偏移下的噪声感知无监督异常声音检测（UASD）；AUC 与 pAUC 调和均值 | 开放挑战赛 / Zenodo CC-BY | **勘误锁定**：2024/2025/2026 三届 Task 2 一作均为 **T. Nishida**（见 `2406.07250`/`2506.10097`/`2606.01578`） |
| **B88** | **MARVEL (Bridge2AI-Voice v2.0)** | `arXiv:2508.20717`（NIH Bridge2AI-Voice v2.0） | 基于 Bridge2AI-Voice v2.0 子集的 9 项二分类任务 | 以 AUROC 分别评估呼吸、嗓音与神经系统任务 | 按数据访问协议核验 | MARVEL 是多任务研究模型，结果仅限该研究样本 |

### 1C. 七项饱和/历史基线警示表（`[Historical / Sanity Baseline Only]`）

下列 7 项经典数据集或基准在 2026 年已高度饱和或存在结构性缺陷，**不得再作为核心 SOTA 主张的唯一依据**，仅保留作健全性检验或历史对照：

| 序号 | 饱和 / 历史基线 | 饱和或过时原因 | 2025–2026 现代替代基准 |
| :-: | :--- | :--- | :--- |
| **1** | **LibriSpeech `test-clean`（ASR）** | 洁净朗读 WER 已饱和至 `<1.5%`；仅保留作编解码/TTS 重建与 `LibriSpeech-PC` 标点测试 | **HF Open ASR（`URGENT24` 含噪）**、**CHiME-7/8**、**FLEURS**、**GigaSpeech 2** |
| **2** | **LJSpeech** | 单女声 24 h 过小，仅适合玩具声码器与流匹配代码调试 | **LibriTTS-R**、**Emilia-YODAS**（CC-BY-4.0）、**CV3-Eval** |
| **3** | **ESC-50** | 仅 2,000 条片段（有监督 >97%，零样本 CLAP >90%） | **FSD50K**、**MMAU-Pro**、**MMAR**、**AudioSet** |
| **4** | **VoiceBank+DEMAND** | 测试集仅 **2 位说话人**（824 句），极易过拟合且退化单一 | **URGENT 2024–2026**（`2601.13531`）、**DNS Challenge** |
| **5** | **ASVspoof 2019（LA）** | 棚录 VCTK 静音偏置严重，高分检测器在野外普遍失效 | **ASVspoof 5**（`2601.03944`，32 攻击）、**SpoofCeleb**、**In-The-Wild**、**CodecFake+**、**MLAAD** |
| **6** | **Million Song Dataset (MSD)** | 因版权原因**不含原始音频波形**，仅留元数据与旧特征 | **MTG-Jamendo**、**FMA**、**SongDescriber**、**MuChoMusic**、**Slakh2100** |
| **7** | **SUPERB v1**（及 `SEED-TTS-Eval` 洁净 EN/ZH） | 冻结 SSL 线性探针与洁净 EN/ZH TTS WER（已低于人类 2.14%/1.26%）双双饱和 | **Dynamic-SUPERB Phase-2**、**MMAU-Pro**、**MMSU**；**CV3-Eval**、**EmergentTTS-Eval**、**TTSDS2**、**InstructTTSEval** |

---

## 2. 闭源技术报告、系统卡、2026 前沿实证与定量榜单快照（`[B-官方文档与论文]`）

本节的[快照](../../../../reports/snapshots/2026-12.json)截止 **2026-12-25**。下表沿用 10 个家族、17 套系统的选读范围，保留已停服家族以说明迁移风险。接口生命周期、按负载估算的费用和历史评测各有依据。系统名称相近也可能使用不同的模型版本。

### 2.1 十大闭源语音与全模态技术报告及系统卡总账（10 家族 / 17 系统）

| 家族 | 代表系统 / 报告编号 | 核心架构、流式协议与安全护栏 | 核验定价、关键实测与生命周期边界 |
| :--- | :--- | :--- | :--- |
| **1. OpenAI** | GPT-4o System Card（`arXiv:2410.21276`）、[GPT-Realtime-2.1](https://developers.openai.com/api/docs/models/gpt-realtime-2.1)、[GPT-Live-1.1](https://developers.openai.com/api/docs/models/gpt-live-1.1)、**`gpt-live-1.2`**（`2026-12-18`） | [ChatGPT Voice](https://help.openai.com/en/articles/20001274-chatgpt-voice) 自 12 月 11 日起默认使用 GPT-Live，旧语音选项退出。开发者另选 API：Realtime 依 token 计费；**`gpt-live-1.2`**（`2026-12-18`）在 `1.1` 基础上新增原生全双工实时视频与屏幕共享，按秒计费加独立后端 LLM（`Quip` 仅限消费端免费版，无开发者 API）。 | **`gpt-live-1.2`** 纯音 `$0.05/min`、音视 `$0.07/min`、待机 `$0.02/min` + 后端 LLM token；[官方 API 停用表](https://developers.openai.com/api/docs/deprecations)公布的 2027 Q1 四波退市明细与迁移替代（含 `gpt-realtime-2.1-mini` 等）见下方停服退市总账，迁移前先复查语音、延迟与计费。 |
| **2. Google DeepMind** | Gemini 1.5（`2403.05530`）、2.5（`2507.06261`）、3.8 Live、[4 Live 与 4 Live Translate](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/)、**`gemini-live-1` & `gemini-live-duplex-1`**（`2026-12-16`） | **`gemini-live-1`**（`2026-12-16` GA，Live Interactions `v1beta` WebRTC/WS，70+ 语种、2,000+ 音色）引入 **95% 隐式上下文缓存**；同日发布的 **`gemini-live-duplex-1`** 为真全双工音视频同辈模型。12 月 2 日公布的 `gemini-4-live` 与 `gemini-4-live-translate` 分别服务对话与同传。 | `gemini-live-1` 凭 95% 隐式缓存化解旧版无缓存重算（1 FPS 视频 `$0.015/min`）；`gemini-live-duplex-1` 按秒计费纯音 **`$0.09/min`**、音视 **`$0.105/min`**、待机 `$0.02/min` + 后台思考 token。[12 月 10 日转写模型卡](https://deepmind.google/models/model-cards/gemini-transcribe-1/)另列 `gemini-transcribe-live-1` 与 `gemini-transcribe-1`（最多 8 人限定在不足 15 分钟录音）。[单价按型号查](https://ai.google.dev/gemini-api/docs/pricing)。 |
| **3. Amazon** | **Nova Sonic v1** → **Nova 2 Sonic** → **Nova 2.5 Sonic**（2026-10-05） | AWS Bedrock 统一语音编码器 + 多模态 LLM + 渲染器，经单条双向 RPC `InvokeModelWithBidirectionalStream` 支持原生打断、韵律自适应、可调停顿灵敏度（`low`/`medium`/`high`）及 Strands Bidi 异步非阻塞工具调用；**2.5 Sonic** 扩展至 **256K 上下文** / 64K 输出并覆盖 7 语种多语音色 | 音频 `$3/1M` 入 / `$12/1M` 出，文本 `$0.33/$2.75`（标准 10 轮约 **`$0.025–$0.042/min`**，2 与 2.5 同价）；在 MLS 与含噪 AMI 表现稳健 |
| **4. Apple** | **AFM 2025**（`arXiv:2507.13575`）+ **SpeLangy**（`2510.20860`）/ **SALAD**（`2510.13632`）/ **DDSD** | **真值边界声明**：`arXiv:2507.13575` 仅涵盖**文本 + 视觉**架构，端侧 ~3B 采用跨层 KV 共享、2-bit QAT 与动态 LoRA，Private Cloud Compute 服务端采用并行轨稀疏混合专家 PT-MoE，**未公开原生端到端语音编解码器**。Apple 公开语音语言模型研究独立发布于 **`SpeLangy`**（3.8B 靠数据清洗在 Spoken QA 超越大 3× 模型 +10.2%）、**`SALAD`**（主动采样蒸馏，数据省 >10× 缓解遗忘）与 **`DDSD`**（设备定向语音检测） | 端侧 Swift Foundation Models 零 API 费；写作与架构引用须严格区分 `2507.13575` 视觉文本边界与 `SpeLangy`/`SALAD` 语音研究 |
| **5. xAI** | 现役 **Grok Voice 3.0**；另列已弃用 `grok-voice-think-fast-1.0` | 现役 `Grok Voice 3.0` 为原生双向全双工 S2S，暴露 OpenAI Realtime 兼容 WebSocket（`wss://api.x.ai/v1/realtime`），支持服务端 VAD、打断、电话 DTMF 按键识别、实时 Web/X 搜索与 Remote MCP，覆盖 20–25+ 语种与 5 组表现力音色，支持企业零数据留存（ZDR） | 现役 `Grok Voice 3.0` 直连 API **`$0.08/min`** + 文本注入 **`$0.004/条`**（特定美国区加收 10%），尚无同口径公开 $\tau^3$-Voice 榜单；历史 $\tau^3$-Voice **`67.3%`**（Retail 62.3 / Airline 66.0 / Telecom 73.7）与 FDB v3 Pass@1 **`0.430`** 仅属已于 `2026-10-14` 弃用的旧版 `grok-voice-think-fast-1.0`，绝不移花接木给现役 3.0 |
| **6. Mistral** | **`Voxtral 3.1` 商业栈**（`2026-12-21`，替代 10 月 `Voxtral 3`） | 欧盟托管企业混合栈含四模型与 SDK：**① Transcribe 3.1** 含 Mini 3.1、Small 3.1 与 Realtime 3.1 因果编码器（`<500 ms` + 内置语义 VAD/EOT）；**② Mini TTS 3.1**（39 语种 / 43 音色 / **~90 ms TTFA** / AA Voice Arena #4）；**③ Voice Agent SDK**（LiveKit WebRTC/SIP 与工具调用） | 欧盟云定价：`Mini Transcribe 3.1` **`$0.0035/min`**、`Small 3.1` **`$0.004/min`**、`Realtime 3.1` **`$0.008/min`**、`Mini TTS 3.1` **`$13/1M` 字符**、完整 Agent 栈最高约 `$0.08/min`。开源兄弟仓须注意 `Voxtral-Mini-4B-Realtime-2602`（`2602.11298`）为 Apache-2.0，而 `Voxtral-4B-TTS-2603` 为 **CC-BY-NC-4.0** |
| **7. ByteDance Seed** | **Seed-LiveInterpret 2.0**（`arXiv:2507.17527`）；**Seeduplex / SeedRealtime**（2026-08-05，官方博客） | **LiveInterpret 2.0** 以端到端全双工 MLLM + 两阶段 RL（细粒度延迟过程奖励 + 全局译文结果奖励）实现中英实时零样本音色克隆同传。**Seeduplex / SeedRealtime** 持续并行吞吐原始音频与 **~2 FPS 视频帧**，以视听语义联合推理取代独立外部 VAD，支持主动视觉插话 | [RealSI 表 1](https://arxiv.org/html/2507.17527v3) 中译英的语音到文本 FLAL 是 2.37 s。语音到语音中译英和英译中分别为 2.71 和 2.34 s。 |
| **8. MiniMax** | **Speech 2.5 / Speech 2.6**（承袭 `Speech-02` `2505.07916`） | 面向语音智能体的流式 TTS 体系，扩至 **40+ 语种**，端到端流式目标 **<250 ms**；引入 **Fluent LoRA** ~10 s 抗不流畅即时音色克隆及内置原生文本正则化（直接解析 URL/电话/IP/日期/货币，无需脆弱前置正则） | **`$60 / 1M` 字符（Turbo）** 至 **`$100 / 1M` 字符（HD）**，支持长文本异步批处理与句级时间戳 |
| **9. ElevenLabs** | **Eleven v4 / v4 Turbo**；**Scribe v3 / Live Medical**；**ElevenAgents** | **v4 系列**覆盖 **90+ 语种**、10,000 字符长窗、多人对话、行内情绪标签、IPA 音素与授权可控克隆（IVC/PVC）。**Scribe v3** 提供 90+ 语种实时/批处理转写、词级时间戳、说话人日志、非语音事件标记及临床专用 **`Live Medical`** 档位 | `v4 Turbo` 中位 TTFA **~100 ms**（`Flash v2.5` ~75 ms），`v4` 居 Voice Arena **>1,300 Elo**；TTS `$0.08/1k`（v4）/ `$0.04/1k`（Turbo）；`Scribe v3` **`$0.20–$0.38 / 音频小时`** |
| **10. Meta 实时主力与负证据护栏** | **`Meta Muse Realtime Voice`**（`2026-12-17`）；**Meta Llama 4 Scout / Maverick**（负证据边界） | **Meta `Muse Realtime Voice`**（`muse-realtime-voice-1.0`，`wss://api.meta.ai/v1/voice/realtime`）承接 Meta 实时语音主力线，支持前台原生 S2S 对话与异步后台任务委派（截至 `2026-12-25` 无 Llama 5 原生音频）；开源 **Llama 4** 权重**不含原生音频输入编码器**。已永久停服的历史家族（如 Hume AI）不再列于现役总表，统一归档于下方折叠总账。 | `Meta Muse Realtime Voice` 按分钟计费 **`$0.02/min`**；Llama 4 仅引 Meta 官方博客与模型卡（2025-04），不引用被管理员撤回的预印本。 |

<details data-pdf-mode="open-compact">
<summary>2026–2027 Q1 停服退市、涨价与负证据总账（同步自 <code>reports/snapshots/2026-12.json</code>）</summary>

下表集中归档 `reports/snapshots/2026-12.json` 中截至 `2026-12-25` 核验的全部停服、计划退市、涨价、归档与负证据条目，新生产架构须避开退市与停服接口：

| 厂商 | 涉及模型 / API | 状态与关键日期 | 建议替代与边界说明 |
| :--- | :--- | :--- | :--- |
| **OpenAI** | `tts-1`、`tts-1-hd`、`gpt-4o-mini-tts` | 计划退市：`2027-01-06`（通知日 `2026-10-01`） | 迁往 `gpt-realtime-2.1-mini`（2027 Q1 退市第 1 波） |
| **OpenAI** | `gpt-4o`、`gpt-4.1` | 计划退市：`2027-01-14` | 迁往 GPT-5 / GPT-6 系列（2027 Q1 退市第 2 波） |
| **OpenAI** | 旧版 `gpt-realtime`、`gpt-audio` | 计划退市：`2027-01-20` | 迁往 `gpt-realtime-2.1` / `gpt-live-1.2`（2027 Q1 退市第 3 波） |
| **OpenAI** | `whisper-1`、`gpt-4o-transcribe`、`gpt-4o-mini-transcribe` | 计划退市：`2027-02-26` | 迁往 `gpt-transcribe` / `gpt-live-transcribe`（2027 Q1 退市第 4 波） |
| **OpenAI** | `Sora 2`、`Sora 2 Pro` | 永久停服：`2026-09-24` | 无直接 API 替代，已移出活跃旗舰表 |
| **OpenAI** | `ChatGPT Voice` / `gpt-live-1.2 Quip` | 消费端变更：`2026-12-11` / 负证据 | ChatGPT 默认切至 GPT-Live 且旧语音退出；`Quip` 仅限免费消费端，无开发者 API |
| **Google DeepMind** | `lyria-realtime-exp` | 永久停服：`2026-12-15` | 迁往同日发布的 `lyria-4`（48 kHz 立体声，`$0.10/曲`） |
| **Google DeepMind** | `gemini-3.1-flash-tts-preview` | 计划退市：`2027-01-30` | 停服日已延至 `2027-01-30`（勿误判为 `2026-12-18` 下线）；建议迁往 `gemini-3.8-flash-tts` |
| **Google DeepMind** | `gemini-3.8-flash-tts`、`gemini-3.8-flash-lite-tts` | 涨价生效：`2027-01-01`（促销 `2026-12-31` 止） | 音频输出单价翻倍（`2×`）：Flash `$9→$18`、Flash-Lite `$6→$12` / 1M 音频输出 token |
| **Google DeepMind** | `gemini-2.5-flash` / `gemini-2.5-flash-preview-native-audio-dialog` | 自动路由：`2026-12-01` / 停服：`2025-10-20` | `gemini-2.5-flash` 已自动路由至 `gemini-3.5-flash-lite`；旧预览音频对话接口已停服 |
| **xAI** | `grok-voice-think-fast-1.0` | 弃用：`2026-10-14` | 迁往 `Grok Voice 3.0`；历史 `67.3%` $\tau^3$-Voice 仅属旧模型，不可张冠李戴 |
| **Hume AI** | `EVI`、`Octave TTS` | 永久停服：`2026-11-13`（美东 00:01） | 已永久停止服务，不纳入新生产栈，仅作供应商锁定风险历史案例 |
| **Resemble AI** | `Chatterbox`（开源归档） | 归档停维：`2026-08-01` | MIT 研究归档，架构前驱承接至 `Chatterbox-Flash`（`arXiv:2605.30748`） |
| **Meta** | `Llama 4 Scout / Maverick`（及 Llama 5 负证据） | 负证据边界（截至 `2026-12-25`） | 开源 Llama 4 无原生音频输入编码器；截至 `2026-12-25` 无 Llama 5 原生音频，仅引官方博客与模型卡 |

</details>

### 2.2 2026 前沿七项定量实证档案（一手论文实时核验）

1. **`Step-Audio-R1.5`（`arXiv:2604.25719`）**：32B 参数、**纯文本输出（`AQTA`）且权重闭源**（仅评测与代码 Apache-2.0）。针对纯 RLVR 强迫语音理解坍缩为僵硬单选答案而丧失语境共情的陷阱，转向细粒度 Rubric 生成式奖励模型 **Audio RLHF** 优化多轮共情文本回复（端到端语音合成韵律 RLHF 归属 `StepAudio 2.5` `2605.23463`）；在 8 项基准均值达 **`77.97`**，其中 `Big Bench Audio`（S2T）**`98.30`**、`MMSU` **`79.03`**、`MMAU` **`77.90`**、`Audio MultiChallenge` **`41.15`**，须与 `Step-Audio-R1.1` 双脑流式架构区分。
2. **`Qwen3.5-Omni`（`arXiv:2604.15804`）**：闭源 API 系列（Plus/Flash/Light，总参未公开），Thinker 与 Talker 均采用混合注意力 MoE，Talker 通过 ARIA 自适应地交错文本与语音。Table 5 实测 Plus 达 `MMAU` **`82.2%`**、`MMAR` **`80.0%`**、`MMSU` **`82.8%`**、`VoiceBench` **`93.1`**。Daily-Omni 的计分分母另见下表。
3. **`DuplexSLA`（`arXiv:2605.20755`）**：基于约 7B 主干运行 **160 ms 共享时钟三通道架构**（连续用户音频 + 离散助手音频 + 每块 $\le 10$ token 文本动作通道，无外部 VAD）；在 2,100 例 `DuplexSLA-Bench` 中，对话中工具调用准确率 **`85.56%`** 且延迟仅 **`0.64 s`**（较级联 `2.77 s` 快 **4.3×**），回馈词准确率达 **`98.33%`**。
4. **`AdaptDuplex`（`arXiv:2609.29217`）**：为开源 `Qwen3-Omni` 显式引入双工协议 token，通过**免重训的运行时 logit 偏置**动态调节打断与延迟工作点；在 FDB v1 打断达 **`0.985` TOR @ `0.131 s`**，在双语真人 `HumDial-FDBench` 取得 **`69.6–72.9`** 综合分。
5. **`Self-Listening`（`arXiv:2609.05592`）**：仿人类骨传导听觉反馈，将**实际播放出口波形**按播放因果时间轴回注音频输入通路，从模型侧弥合异步播放“锚定鸿沟”；在 `AnchorSpeech` 打断续说准确率由 **`7.8%` 跃升至 `73.0%`**（+65.2 pp），超出 `GPT-Realtime-2.1` 逾 29 个百分点。
6. **`Speculative Listening`（`arXiv:2611.06982`）**。在四个模型合并统计的分块中，用静音代替输入音频时有 **`95.3%`** 的块逐个 token 输出相同。发生分歧时，**`88%`** 从首个 token 开始。系统利用空闲时段按静音假设预先生成候选块，收到音频再校验。[表 5](https://arxiv.org/html/2611.06982v1) 显示，响应开始前的解码延迟平均缩短 73%，降至 74～241 ms。分块加速另见 B42。
7. **`Ava Zero`（$\tau^3$-Voice 双口径调和与模块化实证）**：由 Avartha 打造的专精模块化编排栈，组合 **`Qwen-ASR` + `DeepSeek-V4.1-Flash` + `Fish Audio` TTS**，证明精密编排的模块化语音智能体在强政策合规任务上可胜过单体闭源 S2S；官方分片口径区分清晰——**英文三域标准集 `91.0%`**（Retail 83.3 / Airline 94.0 / Telecom 95.6），**6 语多语集 `86.0%`**。

### 2.3 核心同口径 SOTA 榜单精华矩阵（`reports/snapshots/2026-12.json`）

#### 矩阵 A：ASR 开源榜单（HF Open ASR 经典 8 集 vs. 2026 9 集与中英同框）

经典八集（[表 3](https://arxiv.org/html/2510.06961v1)）包括 AMI、Earnings22、GigaSpeech、LibriSpeech 的 clean 与 other、SPGISpeech、TED-LIUM v3 和 VoxPopuli。新版替换了部分集合，引入 URGENT24 与 Voice Arena Monsoon。

[移除 TED-LIUM v3](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard/blob/main/init.py)后，[Qwen3-ASR-1.7B-hf 模型卡](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf)在 2026 年 6 月 26 日列出七项 WER。按 AMI、Earnings22、GigaSpeech、LibriSpeech clean 与 other、SPGISpeech、VoxPopuli 的顺序，`(9.26 + 9.88 + 7.25 + 1.24 + 2.92 + 2.58 + 5.99) / 7 ≈ 5.59%`。这个均值不参加两版排名。新版测速用的七个公开集也不同。

[Open ASR v1.18.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) 的 WER 均值覆盖九个集合，其中两个不公开。单卡 H200 的 RTFx 只合并七个公开集计速。[IBM 表 6](https://arxiv.org/html/2609.20104v1) 另用单卡 H100、批量 128、贪心解码和第一阶段检查点。两条 Granite 速度记录的差异不能单独归因于硬件。

| 模型（参数量） | 架构 | 经典 8 集 WER (%) $\downarrow$ | 2026 9 集 / `URGENT24` (%) $\downarrow$ | RTFx $\uparrow$ | 许可与中英同框备注 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Cohere Transcribe 2**（2.0B / Nano） | Enc-Dec | — | **4.97** / **6.77**，Nano 5.77 / 9.82 | H200 8,718 / **20,472** | Apache-2.0；2026 9 集与抗噪前沿领跑 |
| **IBM Granite Speech 5.0 TurboCTC**（470M） | Conformer / TurboCTC | — | 7.41 / 11.79（EN-v1 上榜版） | H100 13,715 / H200 21,435 | `arXiv:2609.20104`，Apache-2.0；[七语版](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)10 月九公开集均值 5.51%，论文表 3 稳健微调 5.72% |
| **Qwen3-ASR-1.7B**（1.7B） | AuT / Qwen3 LLM | — | 6.15 / 9.93 | H200 836 | Apache-2.0；LS-other **3.38%** / AISHELL-2 **2.71%** / SpeechIO **2.88%**（`2601.21337`） |
| **NVIDIA Canary-Qwen-2.5B**（2.5B） | FastConformer / Qwen | 5.63 | — | A100 418.28 | **CC-BY-4.0**（商用洁净 8 集 LLM 混合 ASR 标杆） |
| **IBM Granite-Speech-3.3-8B**（8B） | Conformer / Granite | 5.74 | — | A100 145.42 | 经典八集记录 |
| **NVIDIA Parakeet-TDT-0.6B**（v2 / v3） | FastConformer / TDT | 6.05 / 6.32 | — / 6.95（`URGENT24` 11.50） | A100 v2 3,386.02、v3 3,332.74 / H200 v3 14,320 | **CC-BY-4.0**；v3 扩至 25 欧语（H200 实测 `14,320×`） |
| **Microsoft Phi 4 Multimodal Instruct**（5.6B） | Conformer / MoLoRA | 6.02 | — | A100 151.1 | **MIT** |
| **OpenAI Whisper-large-v3**（1.55B） | Transformer Enc-Dec | 7.44 | 8.24 / 13.73 | A100 145.51 / H200 471 | **MIT**；v3 同框 LS-other 3.97% / AISHELL-2 5.06% / SpeechIO 7.56% |

中文四集同框架按 AISHELL-1/2 与 WenetSpeech 两子集均值 CER 计（源 `2501.14350` 与 `2603.10420`）：**`FireRedASR2-LLM` 2.89%**、`FireRedASR-LLM (8.3B)` **3.05%**、`FireRedASR-AED (1.1B)` **3.18%**、`Seed-ASR` **3.33%**、`SenseVoice-L` **4.47%**、`Paraformer-Large` **4.56%**、`Whisper-large-v3` **9.86%**。

#### 矩阵 B：零样本 TTS（`Seed-TTS-Eval`）与神经编解码器重建（`LibriSpeech test-clean`）

下两表采用 5～6 列紧凑视图，完整保留核验指标并适配离线网页与 PDF 排版：

| 零样本 TTS 模型（规模 / 开源） | `test-en` WER $\downarrow$ / SIM-o $\uparrow$ | `test-zh` CER $\downarrow$ / SIM-o $\uparrow$ | `test-hard` CER $\downarrow$ | 许可与口径备注 |
| :--- | :---: | :---: | :---: | :--- |
| **Human (Ground Truth)**（—） | 2.14 / 0.734 | 1.26 / 0.755 | — | 人类朗读真值参考基线 |
| **Qwen3-TTS-12Hz-1.7B-Base**（1.7B / 是） | **1.24** / — | 0.77 / — | — | Apache-2.0（`2601.15621`）；10 语 SIM 见原论文 Tab. 6 |
| **CosyVoice 3-1.5B RL (Tab. 4)**（1.5B / 是） | 1.45 / 0.695 | **0.71** / 0.775 | **5.66** | Apache-2.0（`2505.17589`）；`test-hard` SIM-o 0.750（WavLM 口径，ERes2Net 0.810） |
| **VoxCPM2 (48 kHz 无码本)**（2.0B / 是） | 1.84 / **0.753** | 0.97 / **0.795** | 8.13 | Apache-2.0（`2606.06928`）；仅录已核验 Seed-TTS-Eval 实测 |
| **F5-TTS**（0.3B / 是，权重 NC） | 1.83 / 0.647 | 1.56 / 0.741 | 8.67 | 代码 MIT，权重受原版 Emilia NC 传染（见 `L05`） |
| **IndexTTS 2**（1.5B / 是） | 2.23 / 0.706 | 1.03 / 0.765 | 7.12 | 含 Bilibili 规模与竞品条款（见 `L10`） |
| **VibeVoice-1.5B**（1.5B / 是，90 min） | 3.04 / 0.689 | 1.16 / 0.744 | — | 面向长程多说话人连续潜空间合成（`2508.19205`） |

| 神经编解码器（因果性） | 帧率 / 码率 | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS / SIM $\uparrow$ | dWER / Recon WER (%) $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MOSS-Audio-Tokenizer (16-cb)**（因果 80 ms） | 12.5 Hz / 2.00 kbps | **3.41** | **0.96** | — / **0.95** | —（Apache-2.0，`2602.10934`） |
| **Qwen-TTS-Tokenizer-12Hz (16-cb)**（因果） | 12.5 Hz / 2.20 kbps | 自报 3.21，[MOSS 表 2 重测 3.19](https://arxiv.org/pdf/2602.10934#page=8) | **0.96** | **4.16** / **0.95** | —（Apache-2.0） |
| **Mimi（16 / 8 / 6 层）**（因果） | 12.5 Hz / 2.20 · 1.10 · 0.83 kbps | 2.88 / 2.25 / 1.99 | 0.94 / 0.91 / 0.89 | 3.87·3.56·3.43 / 0.87·0.73·— | 8 层按 [Llasa 表 1](https://arxiv.org/html/2502.04128v1) 复测，WER 2.96%（HuBERT-Large）。[SAC 表 1](https://aclanthology.org/2026.acl-long.138.pdf#page=6) 另测 PESQ-WB 2.26、WER 3.24%。旧快照 WER 6.91% 见 [FlowTokenizer 表 8](https://aclanthology.org/2026.findings-acl.1622.pdf#page=13)，其 LibriSpeech 结果另见表 2。CC-BY-4.0 |
| **X-Codec 2.0 (FSQ 65536)**（非因果） | 50.0 Hz / 0.80 kbps | 2.43 | 0.92 | 4.13 / 0.82 | WER 2.47（HuBERT-L；权重 NC `L05`） |
| **XY-Tokenizer (8-RVQ)**（非因果） | 12.5 Hz / 1.00 kbps | 2.41 | 0.91 | 3.98 / 0.83 | 原论文子集 `2.49`；Seed-EN/ZH `2.14/2.24`（见 [docs/source-authority.md](../../../../docs/source-authority.md)） |
| **FocalCodec-S@50-65k**（因果 80 ms） | 50.0 Hz / 0.80 kbps | —（作者省略） | — | 3.85 / **0.970** | 3.68（Whisper-s） |
| **ZipCodec**（因果 160 ms） | **6.25 Hz** / 0.80 kbps | —（作者省略） | — | **3.89** / 0.98（原表 Sim） | **2.83**（Whisper-s） |

#### 矩阵 C：音频理解推理、全双工 Voice Agent 与全模态基准快照

下表采用 6 列紧凑视图，完整保留全部核验数值与版本口径标注：

| 模型（开源状态） | MMAU / MMAR (%) | VoiceBench / BB-Audio (S2T) | WorldSense (%) | Daily-Omni (%) | Video-MME（标定模式）与补充锚点 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Qwen3.5-Omni-Plus**（闭源） | **82.2** / 80.0 | **93.1** / — | 62.8 | 84.68（[1,197 题中 1,175 个有效回答](https://lliar-liar.github.io/Daily-Omni/)，请求大小限制排除 13 题，过滤排除 9 题） | 83.7（w/ audio）；MMSU 82.8 |
| **Gemini 3.1 Pro (Preview)**（闭源） | 81.1 / **83.7** | 88.9 / — | **65.5** | 82.79 | —（Gemini 3 Pro: **88.6** w/o sub） |
| **Step-Audio-R1.5 (32B)**（闭源） | 77.9 / — | — / **98.30** | — | — | 8 集均 77.97；Audio MC 41.15；MMSU **79.03** |
| **Step-Audio-R1**（开源） | 77.7 / — | — / **98.7** | — | — | 开源音频推理早期标杆 |
| **Qwen3-Omni-30B-A3B-Thinking**（开源） | 75.4（Inst 77.5）/ 66.4 | 88.8（Inst 85.5）/ — | Think —, Inst 54.0 | 73.60 | Inst: MMAU-Pro 62.9, Video-MME 70.5（w/o sub）；闭源 Flash 报 77.6 / 89.5；Apache-2.0 |
| **MiniCPM-o 4.5 (9B)**（开源） | — / — | — / — | 55.7 | **80.2** | [84.7](https://arxiv.org/html/2604.27393v1)（Short w/ audio）；端侧全双工主力 |
| **LongCat-Flash-Omni (560B/27B)**（开源） | — / — | — / — | 60.89 | — | 78.2（w/ audio）；OmniBench **61.38** |
| **Audio Flamingo Next (AF-Next)**（开源） | 75.76 / 63.0 | — / — | — | — | `2604.10905`；MMAU-Pro **58.7** |
| **Audio Flamingo 3 (7B +Think)**（开源） | 74.26 / 60.1 | — / — | — | — | MMAU-Pro 51.7；NVIDIA OneWay NC（`L12`） |
| **MiMo-Audio (7B)** | 74.70（v05.15.25 test-mini）/ — | — / — | — | — | [榜单](https://sakshi113.github.io/mmau_homepage/)的声音子集为 81.68，未指明 Instruct 版本。论文版本另见第 7 章。 |
| **Qwen2.5-Omni-7B**（开源） | 65.60（v05: 71.0+）/ 56.7 | 74.12 / 54.2 | 45.4 | 62.07 | 64.3（w/o sub）/ 72.4（w/ sub）；Apache-2.0 |

全双工、Voice Agent 与长音频核心锚点：

- **Full-Duplex-Bench v1 / v1.5 / v2 / v3**：v1 中 `NVIDIA PersonaPlex` 平滑轮次延迟低至 **0.070 s**（Smooth TOR `0.992`），`NemotronLabs VoiceChat (11B)` 停顿误抢压至 **0.153**（合成）/ **0.255**（CANDOR）并在 v1.5 达 **93.0%** 恢复率；v2 引入流式多轮自动考官；v3 实测 `GPT-Realtime` Pass@1 **0.600** / 工具选择 **0.876**，对比级联基线 **0.450** / 10.12 s / 33.0% 打断率。
- [VoiceAgentBench Table 3](https://arxiv.org/html/2510.07978v1) · Qwen2.5-Omni 7B 单工具 TS 为 99.75%，PF 为 1.25%。跨三类任务的 PF 均值为 0.51%。
- **$\tau^3$-Voice**。先按用户模拟器版本拆分[提交记录](https://github.com/sierra-research/tau2-bench/tree/d92229001ad574251e4696545abcae1e74c3edaf/web/leaderboard/public/submissions)。v1.1 下，Ava Zero 英语与 phonic-1.1 分别为 91.0% 和 89.9%。v1.0 下，gpt-live-1 与 LiveKit 级联分别为 81.7% 和 31.2%。后者使用 Nova-3、GPT-4.1 与 Aura，不能套用 FDB-v3 的级联配置。
- **按时长和任务选基准。** [AudioMarathon](https://arxiv.org/abs/2510.07293) 的输入为 90～300 s。要考查小时级录音的理解能力，可查阅 BLAB（`2505.03054`）和 VoiceGiraffe（`2605.27976`，平均时长 55.2 min）。要检查系统经过多轮口语对话能否记住指令，可用 Audio MultiChallenge（`2512.14865`）。全双工对话另见 Full-Duplex-Bench v2（`2510.07838`）。

### 2.4 商业 Voice API 与自建 GPU 单位成本经济学快照（`2026-12`）

下表采用标准化 **5.0 分钟、10 轮通话负载**进行同口径换算：用户与智能体各发言 40%、静音占 20%，含 20% 打断引起的 TTS 预合成丢弃，总计合成 2,040 字符并附带 1,000 token 系统提示词：

| 架构与代表栈 | 传输层 | 综合每分钟成本（USD/min） | 主导成本因子与工程警示 |
| :--- | :--- | :---: | :--- |
| **经济级 WebRTC 级联**（AssemblyAI + 轻量 LLM，如 GPT-5-mini + Aura-2） | WebRTC | **`$0.016–$0.020`** | TTS 占约 65%；文本 LLM 占比常 < 5% |
| **标准 PSTN 级联**（Flux/Scribe v3 + GPT-5-mini + v4 Turbo + SIP） | PSTN/SIP | **`$0.035–$0.046`** | TTS（~40%）+ 电话中继（~25%）；高打断场景 TTS 浪费可增 15%–35% |
| **Mistral `Voxtral 3.1` 欧盟级联 / Agent 栈**（`2026-12-21`） | WebRTC/SIP | **`$0.015–$0.080`** | `Mini 3.1` `$0.0035/min`、`Small 3.1` `$0.004/min`、`Realtime 3.1` `$0.008/min`、`Mini TTS 3.1` `$13/1M` 字符，全托管 Agent 最高约 `$0.08/min` |
| **Google `gemini-live-1`**（`2026-12-16` GA） | WebRTC/WS | **`~$0.0141–$0.020`**（10～40 轮，95% 隐式缓存） | Live Interactions `v1beta` 默认模型，**95% 隐式上下文缓存**化解二次方重算；1 FPS 视频 `$0.015/min` |
| **Google `gemini-live-duplex-1`**（`2026-12-16`） | WebRTC/WS | **纯音 `$0.090` / 音视 `$0.105`**（待机 `$0.020`） | 真全双工音视频同辈模型，按秒线性计费 + 后台思考 token，长会话免 $O(K^2)$ 复利 |
| **Google `gemini-4-live`**（2026-12-02） | WebRTC/WS | **`$0.029–$0.0423`**（单轮底价 `~$0.023`） | 0.39 s TTFA；与 `3.8-live` 同为 `$3/$12` 每百万音频 token，无缓存须配 `contextWindowCompression` |
| **Google `gemini-3.8-live` / AWS `Nova 2.5 Sonic`** | WebRTC/SIP | **`$0.025–$0.0423`** | 音频单价收敛至 `$3 入 / $12 出` 每百万 token；Nova 2.5 扩至 256K 仍维持同价 |
| **OpenAI `gpt-live-1.2` / `1.1`**（`2026-12-18` / `11-19`） | WebRTC/SIP | **纯音 `$0.050`（含后端 `~$0.058`）/ 音视 `$0.070`（`~$0.078`）** | `1.2` 新增全双工实时视频与屏享（待机 `$0.020/min`）；后端委派 LLM 另按 token 计费，`Quip` 无 API |
| **Meta `Muse Realtime Voice`**（`2026-12-17`） | WS | **`$0.020`** | `muse-realtime-voice-1.0`；按分钟线性计费，支持前台原生 S2S 与异步后台任务委派 |
| **xAI `Grok Voice 3.0`** | WS（Realtime 兼容） | **`$0.080` + 文本注入 `$0.004/条`** | 含 ZDR、Web/X 搜索与 Remote MCP（特定美国区加收 10%）；区别于 `2026-10-14` 弃用的 `grok-voice-think-fast-1.0` |
| **OpenAI `gpt-realtime-2.1`（前缀缓存命中）** | WebRTC | **`$0.043136`** | `E10-13` 的 5 分钟 10 轮算例，假定历史音频和重复系统提示全部命中。实际用量另计。 |
| **OpenAI `gpt-realtime-2.1`（缓存全部失效）** | WebRTC | **`$0.1520`** | 同一算例按全价计入 16,200 个历史音频 token。总费用为命中情形的 `3.52×`，随轮数和用量改变。 |
| **自建 PersonaPlex-7B FP16**（1×H100，35% 利用率） | WebRTC | **`$0.033–$0.042`** | HBM 带宽锁死单卡仅 4–5 路并发；不量化则无成本优势 |
| **自建 `vLLM-Omni` FP8 解耦**（1×H100，35% 利用率，不含人力） | WebRTC | **`$0.0033–$0.0048`** | 单卡可扛 35–50 路并发；盈亏平衡主口径 **`dual_h100_ha_floor`**（含双卡 HA 保底 `$5,110/月` + `$15,000/月` 人力，对齐 Ch10 §10.4.3）为 **34.7 万 / 61.0 万 / 111.9 万分钟/月**；无冗余下界 **`h_ha_0`**（仅计 `$15,000/月` 人力）为 **27.8 万 / 51.7 万 / 107.1 万分钟/月** |

---

## 3. 开源仓库四层许可审计与二十九类高危陷阱（`L01`–`L29`，`[A-一手源码核验]` / `[B-官方文档与论文]`）

在语音与全模态开源生态中，仅凭 GitHub 根目录的 `LICENSE` 徽章判断商用合规性极易导致法务风险。本仓库 [`codes/chapters/ch00/SOURCES.lock.json`](../SOURCES.lock.json) 配套离线核验与按需稀疏拉取工具 [`upstream/fetch_upstreams.py`](../upstream/fetch_upstreams.py)，对全书登记的上游仓库统一执行**四层边界审计**：**① 代码许可 × ② 权重许可 × ③ 上游训练数据遗传条款 × ④ 内嵌第三方依赖许可**。

### 3.1 `SOURCES.lock.json` 分类架构（268 仓库）与五级许可拉取策略

上游锁表 [`SOURCES.lock.json`](../SOURCES.lock.json)（`schema_version: 2.1`，`verified_date: 2026-12-25`）跨九大分类（Cat 1–Cat 9）登记并锁定 **268 个上游仓库**（259 个 GitHub + 9 个 Hugging Face，100% 锁定实测 40 位 Git 提交 SHA，0 仓 `unverified_upstream`），详细条目以锁表及 [`THIRD_PARTY.md`](../THIRD_PARTY.md) 为准。

拉取脚本同步实施**五级许可门禁**：默认允许稀疏检出 **201 仓**（`permissive` 197 仓 + `weak_copyleft` 4 仓），显式授权隔离 **67 仓**。后者包含 **`strong_copyleft` 2 仓**（默认拒绝 `Plachtaa/seed-vc` GPL-3.0 与 `unslothai/unsloth` AGPL-3.0 Studio/CLI，须传 `--allow-copyleft`）与 **`non_commercial_research` 65 仓**（须传 `--allow-non-commercial`），另有 `closed_api_metadata_only` 档位用于闭源元数据登记。默认稀疏检出仅拉取源码并屏蔽 42 类权重与数据后缀。

须严格区分“源码只读检出许可”与“商业生产部署许可”：`open-mmlab/Amphion` 与 `KwaiVGI/LivePortrait` 的源码树本身均为 MIT，因此在只读源码检出层归属 `permissive`；但若商用其配套 `Emilia` 权重（见 `L05`）或内嵌 `InsightFace` 检测器（见 `L11`），仍将触发非商用传染陷阱。

| 分类编号 | 领域分类（锁定仓数） | 代表高关注四层许可模式 |
| :-: | :--- | :--- |
| **Cat 1** | 音频编码器、神经编解码器与 Tokenizer（31 仓） | Mimi（MIT/Apache + CC-BY-4.0）、EnCodec/X-Codec 2.0（MIT + CC-BY-NC）、NeuCodec（全 Apache-2.0）、Stable Codec（`<$1M ARR`） |
| **Cat 2** | 开源全模态与端到端 S2S 模型（48 仓） | Qwen2.5-Omni 尺寸分裂、Gemma 4 代际切换与音频子集边界、LFM2/3 `≤$10M` 门槛、Baichuan `<1M DAU`、AF/Freeze-Omni 非商用 |
| **Cat 3** | ASR、TTS、音乐、音效与音视频生成模型（68 仓） | Emilia NC 传染、NeMo 纠偏商用、Higgs/Kitten/Supertonic 权重门槛、HunyuanVideo-Foley 地域禁令、SongBloom 中途改协议 |
| **Cat 4** | 训练、微调与强化学习框架（16 仓） | `ms-swift`/`verl-omni`/`Lhotse`/`TRL` 均 Apache-2.0；`Unsloth` 核心与 AGPL-3.0 Studio UI 分裂 |
| **Cat 5** | 推理 Serving 与端侧部署运行时（18 仓） | `vLLM`/`SGLang`/`llama.cpp`/`whisper.cpp` 多为 Apache-2.0/MIT，须独立核验所加载权重与容器 EULA |
| **Cat 6** | Voice Agent、全双工、VAD 与轮次检测（23 仓） | `livekit/turn-detector` 框架锁死、`TEN` 非 OSI 竞业、`pyannote` 门控可商用、`NemotronLabs VoiceChat` OpenMDW v1.1 |
| **Cat 7** | 评测框架、基准与指标工具（31 仓） | `MMAR`（Apache-2.0）、`EmoBox`（MIT）、`Full-Duplex-Bench`（CC-BY-NC）、`dynamic-superb` 缺根 LICENSE |
| **Cat 8** | 安全、水印、溯源与驱动数字人（16 仓） | `AudioSeal`/`WavMark`/`SilentCipher` 均 MIT；`LivePortrait`/`Ditto` 绑 InsightFace；`Audio2Face-3D-SDK` 含情绪条款 |
| **Cat 9** | 语音增强、编辑变声、临床与生物声学（17 仓） | **`Seed-VC` GPL-3.0 强传染**、`LLaSE-G1` 传递 NC、`XTTS-v2`/`VoiceCraft` CPML、`HeAR` HAI-DEF、`BirdNET 3.0+` Apache-2.0+AUP |

### 3.2 三项重大“误判非商用”纠偏（商用洁净确认）

多轮一手模型卡核验推翻了社区长期流传的三项“误标非商用”结论，以下三组资产在满足对应条件时**均可合法用于商业生产**：

1. **`NVIDIA Streaming Sortformer v2 / v2.1` 与 `Canary-Qwen-2.5B`**：`Streaming Sortformer v2`（`2507.18446`）权重为 **`CC-BY-4.0`**，**`v2.1`** 权重为 **`NVIDIA Open Model License`**，`Canary-Qwen-2.5B` 权重为 **`CC-BY-4.0`**——仅早期离线 `Sortformer v1` 与 `Canary v1` 为 `CC-BY-NC-4.0`。
2. **`pyannote/speaker-diarization-3.1` 与 `community-1`**：`3.1` 权重为 **`MIT`**，`community-1` 权重为 **`CC-BY-4.0`**。Hugging Face 门控登录与 `HF_TOKEN` 鉴权属于合规追踪手段，**并不等同于非商用限制**。
3. **`Emilia-YODAS`（`2501.15907`，114k+ h）**：该子集基于 CC 协议 YODAS2 清洗，采用 **`CC-BY-4.0`** 许可；**只要在训练管线中彻底隔离原版非商用 `Emilia`（`2407.05361`）分片**，即可作大规模商业洁净 TTS 预训练底座。

### 3.3 二十九类高危四层开源许可陷阱总账（`L01`–`L29`）

下表涵盖语音、全模态、音乐音效、端侧运行时与临床生物声学全栈，作为项目立项前的强制合规自查清单：

| 编号 | 涉及项目 / 仓库 | 代码许可 | 隐藏的权重 / 数据 / 依赖 / 地域陷阱 | 商用生产合规建议 |
| :-: | :--- | :--- | :--- | :--- |
| **L01** | `QwenLM/Qwen2.5-Omni` | Apache-2.0 | **同仓尺寸分裂**：`7B` 为 Apache-2.0，但 **`3B` 为 Qwen Research License（非商用）** | 商用选 `7B` 或全系 Apache-2.0 的 `Qwen3-Omni-30B-A3B` |
| **L02** | `google-deepmind/gemma` | Apache-2.0 | **代际与模态双边界**：`Gemma 3n` 受自定义 AUP 约束；**`Gemma 4` 转 Apache-2.0**，但**仅 `E2B`/`E4B`/`12B Unified` 支持原生音频**（`26B-A4B`/`31B` 仅图文） | 端侧商用优先升级 Gemma 4 音频支持子集，避免误配纯图文档位 |
| **L03** | `Mistral Voxtral`（`mistral-common`） | Apache-2.0 | **同系模态分裂**：`Voxtral-Mini-4B-Realtime` 等识别/理解模型为 Apache-2.0，但 **`Voxtral-4B-TTS` 因 EARS/CML-TTS 等溯源落入 CC-BY-NC-4.0** | 商用识别部署用 `mistral-common` + `vLLM`；商用合成另签授权或换 `Qwen3-TTS`/`CosyVoice 3` |
| **L04** | `NVIDIA/NeMo`（商用洁净确认） | Apache-2.0 | **代际精细分裂**：`Parakeet-TDT v2/v3`、`Canary-1B v2`、**`Canary-Qwen-2.5B`** 与 **`Streaming Sortformer v2`** 均为 **CC-BY-4.0**，**`Sortformer v2.1`** 为 **NVIDIA Open Model License**；仅早期离线 `Sortformer v1` 与 `Canary v1` 为 CC-BY-NC-4.0 | 商用 ASR 与流式说话人日志均可直接选用 v2/v2.1 洁净 checkpoint，勿误用 v1 旧版 |
| **L05** | `F5-TTS` / `Spark-TTS` / `X-Codec 2.0` / `ZipVoice` / `LLaSE-G1` | MIT / Apache-2.0 | **训练语料与组件传递 NC 传染**：预训练权重继承原版 `Emilia` **CC-BY-NC-4.0 / NC-SA**；`ASLP-lab/LLaSE-G1` 虽为 Apache-2.0 代码，但底层依赖 `X-Codec 2.0` 非商用权重 | 不可商用受传染权重；改用全 Apache-2.0 洁净 **`NeuCodec`**、**`CosyVoice 3`**、**`Qwen3-TTS`** 或 **`VoxCPM2`** |
| **L06** | `EnCodec` / `AudioCraft` / `MMAudio` / `FlowDec` / `Seamless` | MIT / CC-BY-NC-4.0 | **代码与权重分裂及全仓非商用**：`EnCodec`/`AudioCraft`/`MMAudio` 为 MIT 代码配 **CC-BY-NC-4.0** 权重（`SeamlessExpressive` 另设门控 NC）；**`FlowDec` 仓库代码与权重整体为 CC-BY-NC-4.0**（非 MIT 代码） | 仅作学术基线；对比 **`AudioSeal`、`WavMark`、`SilentCipher` 均已全 MIT 开源** |
| **L07** | `livekit/turn-detector` | Apache-2.0 | **框架绑定权重协议**：LiveKit Model License 禁止脱离 LiveKit Agents 在第三方框架中独立调用 | 在 Pipecat 或自研 WebRTC 中，直接换用纯 **BSD-2-Clause** 的 **`pipecat-ai/smart-turn`（v3）** |
| **L08** | `TEN-framework` / `TEN-VAD` | Apache-2.0 + 限制 | **非 OSI 附加条款**：禁止部署至终端设备，并限制与声网竞争或向竞品提供服务 | 须经法务专项评估；通用 VAD 首选纯 **MIT** 的 **`snakers4/silero-vad`** |
| **L09** | `unslothai/unsloth` | Apache-2.0 / AGPL-3.0 | **核心与界面分裂**：训练核心包 `unsloth/*` 为 Apache-2.0，但 **Studio UI/CLI 为 AGPL-3.0** | 私有 SaaS 仅依赖核心 Python 包，彻底隔离 Studio UI 避免网络传染 |
| **L10** | `LTX-2 / LTX-2.5` / `Fish Speech（S2-Pro vs Drama 3）` / `IndexTTS` / `Baichuan-Omni-1.5` | Apache-2.0 / 自定义 | **严格许可分层与营收/日活门槛**：**`Fish Audio S2-Pro` 采用 Fish Audio Research License，零免费商用额度（不要误标 `<$500k`）**；`Fish Audio Drama 3`、`fish-speech` 代码与 `realtime1-mini` 采用 **FACL v1.0/1.1**（合并年营收 `<$500k` 免费商用，禁止 Hosted Services）；`LTX-2 / LTX-2.5`（22B，LTX-2.x Community License rev. 2026-11-11）限合并主体及关联方 `<$10M ARR`（代码 Apache-2.0）；`IndexTTS` 含 Bilibili 规模与竞品条款；**`Baichuan-Omni-1.5` 限 `<1M DAU` 且须正式书面申请**（并非纯 Apache-2.0） | `S2-Pro` 不可直接商用；使用 `Drama 3`、`LTX-2/2.5` 或 `Baichuan-Omni-1.5` 时持续核对合并营收/DAU 与托管服务禁令，跨过门槛前提前采购商业授权 |
| **L11** | `LivePortrait` / `Ditto` | MIT / Apache-2.0 | **内嵌第三方非商用依赖**：默认集成的 **InsightFace** 人脸与关键点权重仅限非商用研究 | 商用上线前须替换为商业洁净检测器（如 Apache-2.0/MIT MediaPipe） |
| **L12** | `Audio Flamingo` / `Freeze-Omni` / `LLaMA-Omni` / `SongGeneration` / `NemotronLabs VoiceChat` | MIT / Apache-2.0 / 自定义 | **研究权重与 OpenMDW 区分**：AF（NVIDIA OneWay NC）、Freeze-Omni（VITA Research）、LLaMA-Omni（ICTNLP）与 `SongGeneration`（原 GitHub 仓 404，现锁定至官方 HF Space `tencent/SongGeneration`，`C3-26`）均限非商用；**`NemotronLabs VoiceChat 11B`** 采用 **`OpenMDW License Agreement v1.1`**，区别于 `PersonaPlex` 的 NVIDIA Open Model License | 研究权重仅作学术对照；商用部署须逐条审阅 NVIDIA Open Model License 与 OpenMDW v1.1 条款差异 |
| **L13** | `pyannote-audio` / `sam-audio` / `pocket-tts`（商用洁净确认） | MIT / SAM License | **区分门控可商用与自定义 AUP**：HF 门控不等同于非商用——`pyannote 3.1`（**MIT**）、`community-1`（**CC-BY-4.0**）与 **`Kyutai Pocket TTS`（门控 CC-BY-4.0）**均需 `HF_TOKEN` 同意条目但**允许商用**；`sam-audio` 则受 Meta 自定义 **SAM License** 约束 | CI/CD 托管门控密钥即可商用 `pyannote` 与 `Pocket TTS`；`sam-audio` 须法务审签 SAM AUP 与贸易合规 |
| **L14** | `asvspoof5` / `dynamic-superb` | **无根目录 LICENSE** | 缺失根目录开源许可默认保留全部版权；底层语料混杂 CC0、GPL 与非商用条款 | 严格限定于内部学术评测，不可打包进入商业发行物 |
| **L15** | `Liquid AI LFM2 / 2.5 / 3-Audio` | 自定义 | **`LFM Open License v1.0` 营收上限**：仅当机构年营收 **`≤$10M USD`** 时可免费商用 | 中大型企业超营收线须签商业许可，初创团队留存年度营收合规档案 |
| **L16** | `Boson AI Higgs Audio v2 / v3` & Tokenizer | 自定义 / Llama 3 | **创作者与社区权重限制**：权重受自定义 Non-Commercial / Community 条款及 Meta Llama 3 协议双重约束 | 不可按标准 MIT/Apache 商用；商业调用或私有部署须另获 Boson AI 授权 |
| **L17** | `Stability AI Stable Codec` / `Stable Audio Open & Small` | MIT / Community | **Stability 社区营收红线**：代码 MIT，但预训练权重受 **Stability AI Community License** 约束（免费商用上限 **`<$1M ARR`**） | 营收低于百万美元须先登记社区许可，超线须采购企业商业授权 |
| **L18** | `Tencent HunyuanVideo-Foley` | 混元社区协议 | **明确地域禁令与 MAU 上限**：Tencent Hunyuan Community License **明确排除欧盟（EU）、英国（UK）与韩国（KR）**，并设 100M MAU 上限 | 面向欧英韩用户的全球化音视频产品不可直接使用其权重 |
| **L19** | `ThinkSound` / `TangoFlux` / `AudioX` | Apache-2.0 / 研究 | **上游组件与数据复合传染**：除自带研究非商用限制外，内嵌 **Stable Audio VAE** 并训练于含 BBC SFX 非商用分片的 **WavCaps** | 仅作 V2A/T2A 学术对照，商用须更换洁净 VAE 与商业洁净音效语料重训 |
| **L20** | `SongBloom` | **协议中途切换** | **事后收紧许可**：项目发布后曾由 Apache-2.0 切换为 **`MIT-NC`**（非商用限制） | 务必在锁表固定提交哈希并持续复核当前上游 `LICENSE`，不可依赖过时新闻稿 |
| **L21** | `nyrahealth/CrisperWhisper`（v1 与 v2.0） | MIT / 自定义 | **医学与商业权重隔离**：推理代码 MIT，但 v1 与 **v2.0** 标准权重均受 **Nyra Health Non-Commercial Research License** 约束（Pro 模型为商业版） | 仅限逐字精确时间戳学术研究，商用须另签 Nyra Health 授权 |
| **L22** | `Supertonic-3` / `KittenTTS v2` / `NeuTTS` / `Pocket-TTS` | MIT / Apache-2.0 | **端侧轻量化 TTS 权重分化**：`Supertonic` 权重为 **BigScience Open RAIL-M**（附用例禁令）；`KittenTTS v2` 为 **Stellon Labs Community License**；`NeuTTS` 分裂为 `Air`（Apache-2.0）与 `Nano/2E`（营收受限）；`Kyutai Pocket-TTS` 为门控 **CC-BY-4.0** | 端侧轻量化选型逐一核验权重卡：商用零风险可选 `NeuTTS Air`、`Kokoro-82M` 或合规门控 `Pocket-TTS` |
| **L23** | `Plachtaa/seed-vc`（`2411.09943`） | **`GPL-3.0`** | **强传染 Copyleft（`strong_copyleft`）**：静态/动态链接或打包分发将强制要求整个衍生产品按 GPL-3.0 开源 | 商业闭源软件不可直接内嵌；锁表归入独立 `strong_copyleft` 拒绝层级，与非商用区隔 |
| **L24** | `XTTS-v2` / `VoiceCraft` / `AudioSkills-XL` / 分片传染 | CPML / OneWay NC | **非商用公模与分片混用**：`XTTS-v2` 与 `VoiceCraft` 权重采用 **Coqui Public Model License（CPML，非商用）**；`AudioSkills-XL` 为 **NVIDIA OneWay NC**；未拆分的 `Emilia`、含 `CC-BY-SA` 的 `People's Speech` 与带噪 `LibriMix`（WHAM! NC）均引发分片传染 | 在数据管线编译强制许可清单，入库前自动拦截 CPML、OneWay NC、SA 与带噪 WHAM! 分片 |
| **L25** | `Google HeAR` / `BirdNET 3.0+` / `NatureLM-audio` / `Audio2Face-3D-SDK` | 临床 / 保护 / 自定义 | **垂直领域专用合规条款**：`HeAR` 受门控 **HAI-DEF** 临床条款约束；`BirdNET 3.0+` 为 **Apache-2.0 + AUP**（旧版 2.4 为 CC-BY-NC-SA-4.0）；`NatureLM-audio` 为 **CC-BY-NC-SA-4.0 + Llama-3.1**；`Audio2Face-3D-SDK` 属 NVIDIA Open Model License 且含情绪识别合规限制；法规备注：加州 **SB 1000**（2026-09-30 签署）废除了 SB 942 对 AI 溯源/水印披露的 100 万 MAU 豁免门槛（详见 `L29`） | 医疗筛查须走监管审批；生物声学商用优先升级 BirdNET 3.0+；数字人与语音生成遵守情绪识别及溯源地域法规 |
| **L26** | `MiniMax-Music3` | MiniMax Community License | **开源音乐模型营收门槛**：2026-08-13 开源权重（~11B 混合架构），MiniMax Community License 将免费商用限定在年营收 **`<$20M`** 以下 | 年营收达到或超过 2,000 万美元的商业产品须另签 MiniMax 商业授权 |
| **L27** | `DiffRhythm 2` | Apache-2.0 + NC 依赖 | **默认风格编码器 NC 传递传染**：主代码与主干权重为 Apache-2.0，但默认风格条件分支依赖非商用 **`MuQ-MuLan-large`** 权重 | 商业部署前必须替换或剥离 `MuQ-MuLan-large` 风格编码器 |
| **L28** | `DiariZen`（2026 权重） | MIT / Apache-2.0 / CC-BY-NC-4.0 | **2026 预训练权重非商用**：代码仓采用宽松许可，但 2026 年发布的说话人日志预训练权重因上游训练数据/主干条款采用 **`CC-BY-NC-4.0`** | 商业说话人日志优先选用 `Streaming Sortformer v2/v2.1` 或 `pyannote 3.1 / community-1` |
| **L29** | `美欧音频 AI 溯源与生物特征法规（CA SB 1000 / IL BIPA SB 2979 / EU Art. 50）` | 法定合规 | **跨法域强制披露与生物特征责任**：加州 **SB 1000**（2026-09-30）废除 SB 942 的 100 万 MAU 合成音频披露/水印门槛；伊利诺伊 **BIPA SB 2979** 将生物特征违规赔偿修订为按人单次计罚；**EU AI Act 第 50 条**实施指引于 2026-07-20 发布，配合 **C2PA 2.5**（2026-10）与 **FCC TCPA** 10 个工作日撤回规则（2025-04-11 生效） | 面向美欧用户的合成音频与声纹服务须同步落地机器可读水印/C2PA 溯源、生物特征同意留痕与 10 工作日退订闭环 |

### 3.4 已核验的 18 组上游规范仓库迁移路径

撰文与自动化拉取脚本应统一采用下表右侧的规范权威地址，避免沿用旧组织名、废弃客户端包或论文简称导致 404：

| 常见旧简称 / 迁移前路径 | 核验规范权威地址（写入 `SOURCES.lock.json`） | 迁移与核验说明 |
| :--- | :--- | :--- |
| `mistralai/mistral-inference` | `https://github.com/mistralai/mistral-common`（配 `vLLM`） | 旧推理仓已弃用，Voxtral 实时部署全面迁至 `mistral-common` + `vLLM` |
| `facebookresearch/fairseq` | `https://github.com/facebookresearch/fairseq2` | 旧版归档，现代音频/无缝翻译基建迁至 `fairseq2` |
| `Tencent/Freeze-Omni` | `https://github.com/VITA-MLLM/Freeze-Omni` | 官方托管于 `VITA-MLLM` 组织 |
| `NVIDIA/AudioFlamingo` | `https://github.com/NVIDIA/audio-flamingo` | 规范仓库名为全小写连字符 |
| `ntu-spml/Full-Duplex-Bench` | `https://github.com/DanielLin94144/Full-Duplex-Bench` | 代码在一作仓库，HF 数据集在 `ntu-spml` |
| `VoiceBench` | `https://github.com/MatthewCYM/VoiceBench` | 官方评测代码仓 |
| `VoxServe` | `https://github.com/vox-serve/vox-serve` | 官方组织与仓库名均为 `vox-serve` |
| `volcengine/verl` | `https://github.com/verl-project/verl` 与 `verl-project/verl-omni` | 已迁至 `verl-project`，音频/全模态 RL 在 `verl-omni` |
| `THUDM/GLM-4-Voice` | `https://github.com/zai-org/GLM-4-Voice` | 智谱组织已整体迁移至 `zai-org` |
| `livekit/turn-detector` | `https://huggingface.co/livekit/turn-detector` | 权重托管于 HF，代码插件内置于 `livekit/agents` |
| `OpenBMB/MiniCPM-o` | `https://github.com/OpenBMB/MiniCPM-V`（`C2-03`）、`https://github.com/OpenBMB/MiniCPM-o`（`C2-49`）与 `OpenBMB/MiniCPM-o-Demo`（`C6-19`） | 三仓并列锁定：`MiniCPM-V`（`C2-03`）、独立仓 `OpenBMB/MiniCPM-o`（`C2-49`）与 `OpenBMB/MiniCPM-o-Demo`（`C6-19`），权重 `openbmb/MiniCPM-o-4_5` |
| `HKUSTAudio/xcodec2` | `https://github.com/zhenye234/X-Codec-2.0`（HF `HKUSTAudio/xcodec2`） | 训练源码与 HF 组织 Hub 分立 |
| `OpenBMB/llama.cpp-omni` | `https://github.com/OpenBMB/llama.cpp-omni`（上游 `tc-mb/llama.cpp-omni`） | 官方组织镜像同步核心维护者开发仓 |
| `Aria-K-Y/BigCodec` | `https://github.com/Aria-K-Alethia/BigCodec` | 核验作者规范 GitHub 账号名 |
| `microsoft/Phi-4-multimodal` | `https://huggingface.co/microsoft/Phi-4-multimodal-instruct` | 原生发布于 HF Hub 与 `transformers`，无独立 GitHub 仓 |
| `MMAR` / `EmoBox` | `https://github.com/ddlBoJack/MMAR` / `https://github.com/emo-box/EmoBox` | 一手核验锁定（Apache-2.0 / MIT） |
| `MiniXC/TTSDS` | `https://github.com/ttsds/ttsds` | 官方规范仓已迁至 `ttsds` 组织 |
| `chenju2k/wavmark` | `https://github.com/wavmark/wavmark` | 官方规范仓已迁至 `wavmark` 组织 |

---

## 4. 全书取证级引用勘误与永久 CI 禁用门禁总账（`[B-官方文档与论文]`）

本版的活跃题录包含 831 个 arXiv 编号。另有 21 个禁用编号与 6 项退役简称，保存在[清单](../../../../scripts/book_manifest.json)并在 §4.3 说明。查证时先对齐论文版本，再检查原文是否支持要引用的具体结论。

### 4.1 高易错论文编号、误映射真实论文与规范基准名权威正解表

| 研究对象 | 权威核验编号 / 规范名称 | 常见混淆、误映射与防错要点 |
| :--- | :--- | :--- |
| **The People's Speech** | **`arXiv:2111.09344`**（Galvez 等，NeurIPS 2021 D&B） | 末两位为 `44`（勿与同日图像压缩预印本混淆）；许可为 `CC-BY-4.0 / CC-BY-SA-4.0` 而非 CC0 |
| **ParaPairAudioBench** | **`arXiv:2606.24648`**（Jeon 等，NAVER Cloud） | 末五位为 `24648`，勿与同月超分子化学基准混淆 |
| **CoVoST 2** | **`arXiv:2007.10310`**（Wang, Wu, & Pino） | 真实编号为 `2007.10310`；同作者 `2010.05171` 实为 *fairseq S2T* 工具箱论文 |
| **Dynamic-SUPERB v1 / P2** | v1 **`arXiv:2309.09510`**；Phase-2 **`arXiv:2411.05361`** | v1 末五位为 `09510`，勿与同日 Beyond-5G 通信预印本混淆 |
| **VoxConverse** | **`arXiv:2007.01216`**（Chung 等，Oxford） | 真实编号为 `2007.01216`；真实日志论文 `2005.08072` 实属 UCSD 团队，不可交叉误标 |
| **MTG-Jamendo** | **Bogdanov 等，ICML 2019 ML4MD Workshop / Zenodo** | **无 arXiv 编号**；勿误引同月物理波导数学论文 |
| **NonSpeech7k vs SynParaSpeech** | `NonSpeech7k`：DOI **`10.1049/sil2.12233`**（2023）；`SynParaSpeech`：**`arXiv:2509.14946`** | 二者完全独立：`2509.14946` 是 2025 年真实副语言合成语音论文，勿移花接木至 `NonSpeech7k` |
| **NVIDIA Granary** | **`arXiv:2505.13404`**（Koluguri 等，25 欧语） | 末五位为 `13404`，勿与同月深度学习表征假说预印本混淆 |
| **DiariZen** | **`arXiv:2409.09408`**（Han, Landini 等，BUT） | 原始论文为 `2409.09408`；`2604.21507` 仅为第三方作者撰写的教程综述 |
| **EEND / SA-EEND** | **`arXiv:1909.05952`**（SA-EEND **`1909.06247`**，Fujita 等） | 勿与同月知识库关系分类预印本混淆 |
| **pyannote.audio** | **`arXiv:1911.01255`**（Bredin 等） | 末五位为 `01255`，勿与同日超导量子电路论文混淆 |
| **FlowDec** | **`arXiv:2503.01485`**（Welker, Le, Chen 等，Meta） | 末五位为 `01485`，勿与同日量子钓鱼检测论文混淆 |
| **SafeSpeech** | **`arXiv:2504.09839`**（Zhang 等，USENIX Security 2025） | 年份为 **`2504`**，勿错抄前两位为粒子物理对撞机论文 |
| **Vevo** | **`arXiv:2502.07243`**（Zhang 等，ICLR 2025） | `2501.15442` 实为 *Amphion v0.2* 工具箱总览，Vevo 正文为 `2502.07243` |
| **BLASER 2.0** | **ACL Anthology `2024.findings-emnlp.943`**（Dale & Costa-jussà） | **无 arXiv 编号**；勿误引同团队多模态翻译红队论文 |
| **Audible World Models** | **`arXiv:2609.38444`**（Chen 等，GT & Dolby） | 末五位为 `38444`，勿与同月纯数学 Borel 图划分论文混淆 |
| **X2Streaming-ASR** | **`arXiv:2609.08672`**（Lin 等） | 归档于 `2609`，勿与次月乒乓球智能球拍分析论文混淆 |
| **XLS-R + SLS（深伪检测）** | **Zhang, Wen, & Hu，ACM MM 2024 / OpenReview `acJMIXJg2u`** | **无 arXiv 编号**；勿误引同月多模态指令数据论文 |
| **Meta Llama 4 Herd** | **Meta 官方博客与模型卡（2025-04，无有效 arXiv）** | 社区曾流传的 arXiv 编号已被管理员因作者信息失实撤除，杜绝引用 |
| **SyncLLM / Hibiki / Step-Audio / SELM / YODAS / UniPASE** | `2409.15594` / `2502.03382`（续 `2602.11072`）/ `2502.11946` / `2312.09747` / `2406.00899`（v3 `2609.29448`）/ `2604.14606` | 六组首批 CI 门禁高混淆编号；抄录须核对年月与末三位，远离同月数学/物理/视觉预印本 |
| **音频安全、长音频与工具基准族** | 安全：`AudioSafetyBench`（`2604.08867`）、`SACRED-Bench`（`2511.10222`）、`JALMBench`（`2505.17568`）、`AJailBench`（`2505.15406`）、`Omni-SafetyBench`（`2508.07173`）、`AudioTrust`（`2505.16211`）；长音频：`BLAB`（`2505.03054`）、`AudioMarathon`（`2510.07293`）、`VoiceGiraffe`（`2605.27976`）；指令/工具：`IFEval-Audio`（`2505.16774`）、`Speech-IFEval`（`2505.19037`）、`VoiceAgentBench`（`2510.07978`）、`FDB v3`（`2604.04847`）、`τ-Voice`（`2603.13686`）、`Audio2Tool`（`2604.22821`） | 统一使用一手核验正式基准名与编号，全面禁用 6 项退役或不存在的虚构缩略名；同时将歧义词 `OpenAudio` 显式区分为 `OpenAudio-S1`（TTS 模型）、`OpenAudioBench`（2,701 例评测集）与 `OpenAQA-5M`（`2305.10790` 训练集） |

### 4.2 关键技术规格、作者归属与同名文献消歧真值表

| 序号 | 模型 / 文献 | 权威核验真值（全书唯一口径） |
| :-: | :--- | :--- |
| 1 | **`NeuCodec`（`2509.09550`）** | Julian 等正式题名为 *Finite Scalar Quantization Enables Redundant and Transmission-Robust Neural Audio Compression at Low Bit-rates*；官方 `neuphonic/neucodec` FSQ 网格为 **8 维 `[4,4,4,4,4,4,4,4]`**（$4^8 = 65{,}536$，50 Hz / 800 bps），非 6 维网格 |
| 2 | **`Mimi` 帧率与三档码率** | `encoder_transformer` 运行于 **25 Hz**，250 帧滑窗对应 **`10.0 s`**（非 20 s）；评估时须锁定 6 码本（0.83 kbps）、8 码本（1.10 kbps，Moshi 默认）或 16 码本（2.20 kbps）同一档位 |
| 3 | **`EnCodec` 步幅与因果性** | 编码器下采样步幅顺序为 **`(2, 4, 5, 8)`**（非逆序）；24 kHz 单声道为因果流式，而 **48 kHz 立体声版本为非因果** |
| 4 | **`Gemma 4` 原生音频边界（`2607.02770`）** | 仅 **`E2B`、`E4B` 与 `12B Unified`** 支持原生音频输入；**`26B-A4B` 与 `31B` 仅为视觉+文本模型**，不含原生音频编码器 |
| 5 | **`VoiceGiraffe` vs `Audio MultiChallenge`** | `VoiceGiraffe`（`2605.27976`）是**小时级未剪辑音频语言理解**（113.1 h / 123 录音 / 均长 55.2 min / 1,500 QA）；多轮口语对话记忆归口 **`Audio MultiChallenge`**（`2512.14865`） |
| 6 | **`Step-Audio-R1.1` vs `R1.5`（`2604.25719`）** | `R1.1` 引入双脑流式架构；**`R1.5`** 为 32B 闭源权重，核心贡献是诊断可验证奖励陷阱并转向 **Audio RLHF**（8 集均 77.97） |
| 7 | **`Qwen3.5-Omni` vs `Qwen3-Omni`** | `Qwen3.5-Omni`（`2604.15804`）为 混合注意力 MoE，Talker 使用 ARIA，3:1 仅作预算示例；开源 Apache-2.0 `30B-A3B` 权重是 **`Qwen3-Omni`**（`2509.17765`，全包约 35.3B） |
| 8 | **`Apple AFM`（`2507.13575`）边界** | `2507.13575` 仅披露文本+视觉端侧 3B（KV 共享 + 2-bit QAT）与服务端 PT-MoE；Apple 语音语言模型研究见独立论文 `SpeLangy`（`2510.20860`）与 `SALAD`（`2510.13632`） |
| 9 | **`ASVspoof 5` 精确统计** | 见 `2408.08739` 与 `2601.03944`：包含 **`32` 种攻击算法**与 **`53` 支参赛队伍**（取代模糊的“>20 类”估算） |
| 10 | **高危同名与谱系消歧** | **CodecFake 三篇分立**：CASIA `2405.04880`（Xie 等）与 `2406.08112`（Lu 等）独立于 Wu, Tseng, Lee 的 **`2406.07237`**；**VRPO 源头**为 `LLaDA 1.5`（`2505.19223`），`DIFFA-2`（`2601.23161`）系沿用；**Flow Map Matching** 早期论文为 `2406.07507`，`2505.18825` 正式题名为 *How to build a consistency model*；**DiffusionGemma** 见 `2608.00146`，独立于 `2607.13013`；**X-Codec 2.0** 社区扩展 `2601.20185` 为 H. Zolkepli 独立完成；**声音幻觉**须补音频论文 `2611.25789`（区别于纯视觉 `LatentLens` `2602.00462`）；**CHiME-8 DASR** 总览为 `2407.16447`（非单队报告 `2409.02041`）；**Avatar Forcing** 分 `2601.00664`（KAIST/NTU）与 `2603.14331`（浙大/可灵）；**SALMONN-omni** 引 NeurIPS 正式版 `2505.17060` |
| 11 | **核心一作与题名核验清单** | `2409.10358` 一作为 **H. Wu & S. Braun**（非 Schröter）；`2406.07250`/`2506.10097`/`2606.01578`（DCASE Task 2）一作均为 **T. Nishida**；`2610.34609` 一作为 **J. Jeong**；`2403.16865` 一作为 **G. Shen**；`2502.03930`（DiTAR）一作为 **D. Jia**；`2409.11369`（ELSA）一作为 **B. Devnani**；`2601.20094`（T-Mimi）一作为 **H. Wu**；`2507.22047`（SAP）一作为 **X. Zheng**；`2608.18114` 一作为 **M. Zhang & J. Lévy**；`2609.26823`（Geng 等）与 `2207.09514`（ESPnet-SE++）均须用正式 arXiv 题名；`DiagLLM` 见 *SCIS* DOI `10.1007/s11432-024-4333-7` |
| 12 | **`MiMo-Audio` / `SING` / `SimPOTrans` / 未公开声明** | `MiMo-Audio`（`2512.23808`）Tokenizer 训 20 层 RVQ 而 7B 模型建模前 8 层并 $4\times$ 压缩至 6.25 Hz；`SING`（`2504.08907`）为单麦物理微结构；`SimPOTrans`（`2610.35042`）为同传 RL 框架而非偏好算法 SimPO；所有未公开商业总参、双盲作者与非平稳 YouTube 存量均透明标示，不做猜测 |

### 4.3 永久 CI 禁用门禁清单（21 个禁用 arXiv 编号与 6 个退役/虚构缩写）

`scripts/quality_check.py`、`scripts/quality_check_en.py` 与 `scripts/style_lint.py` 对正文与 Markdown 表格中的禁用编号及退役缩写实施全局零容忍阻断，仅忽略围栏代码块（`mask_fenced_code`）。以下围栏 JSON 完整记录全部 **21 项永久禁用 arXiv 编号**（含实际论文与权威替换）及 **6 项退役/虚构基准缩写**，供 CI 门禁审计与同步校验，不得用于任何正文引用：

```json
{
  "policy": "PERMANENT_CI_DENYLIST_NEVER_CITE",
  "verified_date": "2026-12-25",
  "denylisted_arxiv_ids_21": [
    {"id": "1906.06735", "actual": "math.AP random waveguides (Garnier)", "use_instead": "MTG-Jamendo: Bogdanov et al., ICML 2019 ML4MD / Zenodo (no arXiv)"},
    {"id": "1909.06249", "actual": "cs.CL KB relations (Parekh et al.)", "use_instead": "EEND: arXiv:1909.05952 / SA-EEND: arXiv:1909.06247"},
    {"id": "1911.01262", "actual": "quant-ph superconducting circuits", "use_instead": "pyannote.audio: arXiv:1911.01255"},
    {"id": "2111.09348", "actual": "eess.IV learned image compression", "use_instead": "The People's Speech: arXiv:2111.09344"},
    {"id": "2309.06824", "actual": "cs.CV ultrasound SAM segmentation", "use_instead": "SELM: arXiv:2312.09747"},
    {"id": "2309.10185", "actual": "cs.NI Beyond-5G QoS orchestration", "use_instead": "Dynamic-SUPERB v1: arXiv:2309.09510"},
    {"id": "2310.17577", "actual": "cs.CV low-light image diffusion", "use_instead": "YODAS v1: arXiv:2406.00899"},
    {"id": "2401.16247", "actual": "cs.CL MT red teaming (Ropers et al.)", "use_instead": "BLASER 2.0: ACL Anthology 2024.findings-emnlp.943 (no arXiv)"},
    {"id": "2404.09839", "actual": "hep-ph LHC open-charm hadrons", "use_instead": "SafeSpeech: arXiv:2504.09839"},
    {"id": "2406.14606", "actual": "hep-th tropical geometry (Salvatori)", "use_instead": "UniPASE: arXiv:2604.14606"},
    {"id": "2409.15258", "actual": "math.CO rainbow saturation numbers", "use_instead": "SyncLLM: arXiv:2409.15594"},
    {"id": "2410.18558", "actual": "cs.CL Infinity-MM VLM data", "use_instead": "XLS-R + SLS: Zhang, Wen, & Hu, ACM MM 2024 / OpenReview acJMIXJg2u"},
    {"id": "2502.03613", "actual": "math.NT supersingular isogeny graph", "use_instead": "Hibiki: arXiv:2502.03382 / Hibiki-Zero: arXiv:2602.11072"},
    {"id": "2502.17515", "actual": "cs.LG user-level private RLHF", "use_instead": "Step-Audio v1: arXiv:2502.11946"},
    {"id": "2503.01799", "actual": "cs.CR PhishVQC phishing URLs", "use_instead": "FlowDec: arXiv:2503.01485"},
    {"id": "2505.11581", "actual": "cs.CV Fractured Entangled Representation", "use_instead": "NVIDIA Granary: arXiv:2505.13404"},
    {"id": "2509.04499", "actual": "cs.CL DeepTRACE citation audit", "use_instead": "Delete fabricated ASR calibration ID"},
    {"id": "2601.11659", "actual": "ADMIN-REMOVED Llama 4 Herd (incorrect authorship)", "use_instead": "Meta official blog & model card (2025-04, no arXiv)"},
    {"id": "2606.13477", "actual": "cs.LG SupraBench supramolecular chemistry", "use_instead": "ParaPairAudioBench: arXiv:2606.24648"},
    {"id": "2609.11919", "actual": "math.LO Borel graph partitions", "use_instead": "Audible World Models: arXiv:2609.38444"},
    {"id": "2610.07823", "actual": "cs.LG TTNet table tennis smart racket", "use_instead": "X2Streaming-ASR: arXiv:2609.08672"}
  ],
  "retired_or_phantom_acronyms_6": [
    {"name": "AudioSafe", "use_instead": "AudioSafetyBench/AudioGuard (2604.08867), SACRED-Bench (2511.10222), JALMBench (2505.17568), AudioTrust (2505.16211)"},
    {"name": "SafetyBench-Audio", "use_instead": "AudioSafetyBench/AudioGuard (2604.08867), AJailBench (2505.15406), Omni-SafetyBench (2508.07173)"},
    {"name": "LongAudioBench", "use_instead": "BLAB (2505.03054), AudioMarathon (2510.07293), VoiceGiraffe (2605.27976)"},
    {"name": "ComplexBench-Audio", "use_instead": "IFEval-Audio (2505.16774), Speech-IFEval (2505.19037)"},
    {"name": "AudioToolBench", "use_instead": "VoiceAgentBench (2510.07978), Full-Duplex-Bench v3 (2604.04847), tau-Voice (2603.13686), Audio2Tool (2604.22821), Real-Time Audio Tool Bench"},
    {"name": "FLEURS-ST", "use_instead": "CoVoST 2 (2007.10310), CVSS (2201.03713), FLEURS (2205.12446) / FLEURS-R (2408.06227)"}
  ]
}
```

---

## 延伸与关联导航

- 评测数学原理、四条音频红线、Pareto 选型锚点与决策树：详见正文第 15 章 [`15_evaluation-benchmarks-selection.md`](../../../../chapters/15_evaluation-benchmarks-selection.md)，BT/Elo 置信区间与 FAD 偏差见 [`fig160`](../../../../figures/fig160_ch14_bt_elo_ci_fad_inf.png)，四条红线与选型树见 [`fig128`](../../../../figures/fig128_concept_four_eval_redlines.png) 与 [`fig129`](../../../../figures/fig129_concept_selection_decision_tree.png)。
- 安全攻防、局部篡改定位、潜空间水印与 2026 年底法规实况：详见正文第 16 章 [`16_safety-watermarking-privacy.md`](../../../../chapters/16_safety-watermarking-privacy.md)，McAdams 零极点匿名隐私 Pareto 见 [`fig163`](../../../../figures/fig163_ch17_mcadams_zplane_privacy_pareto.png)。
- 机器可读原始快照与锁表：[`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json)、[`codes/chapters/ch00/SOURCES.lock.json`](../SOURCES.lock.json) 与 [`codes/chapters/ch00/THIRD_PARTY.md`](../THIRD_PARTY.md)。
- 配套基准口径、权威真值与证据审校指引：[`docs/benchmark-sources.md`](../../../../docs/benchmark-sources.md)、[`docs/source-authority.md`](../../../../docs/source-authority.md) 与 [`docs/evidence-review.md`](../../../../docs/evidence-review.md)。
