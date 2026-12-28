# Layer-4 2026 Q4 全赛道选型与四层商用合规季更指南

🌐 **简体中文** ｜ [English](quarterly-selection_EN.md)

> **Layer-4 生态文档声明**：数据快照截止 `2026-12-25` · 仅在线与仓库发布，不编入印刷 PDF · 基准与合规口径单源锚定 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) 与 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)（共锁定 `278` 个开源仓库）。

## 2026 Q4 选型总纲与优先判断

面向语音与全模态生产系统做季度选型时，建议先回答三个工程问题，再进入具体模型对比。第一，业务对**工具调用事务准确率**和**自然打断流畅度**的权重如何分配：截至 `2026-12-25`，在严格多步工具事务评测（`tau2-voice` 英文三域）中，模块化级联栈 `Ava Zero` 达到 `91.0%` Pass@1，领先多数早期原生语音模型；而需要高情感共振、实时画面理解或超低首音的交互场景，则应优先选择 `gemini-live-1`、`gpt-live-1.2` 或 `MiniCPM-o 4.5` 等原生路线 `[2026-12-25 快照]`。

第二，先明确部署硬件与数据出境边界：商业 API 适合月通话量低于 `35 万` 分钟的敏捷验证期，而私有化部署必须同步核对显存架构与开源四层许可。第三，不要用单一总分决定采购，每条赛道都应把**开源商用洁净方案**、**商业 API 主力**与**高分但受限的研究对照**分栏列出，防止研发期误把非商用权重或带传染条款的依赖带入上线分支。

## 七大赛道 2026 Q4 实用选型决策表

下表按七条核心工程赛道给出截至 `2026-12-25` 的主力推荐。所有定量指标均保留原始测试集与口径边界，不同套件间的分数不可直接横向相减 `[2026-12-25 快照]`。

| 赛道 | 开源商用主力（许可洁净） | 商业 API 主力 | 关键核验指标与协议边界 | 适用场景与选型建议 |
| --- | --- | --- | --- | --- |
| **1. 流式 ASR 与多语转写** | `cohere-transcribe-2.0`（2.0B，Apache-2.0）；`cohere-transcribe-2.0-nano`（450M，Apache-2.0）；`Qwen3-ASR-1.7B`（Apache-2.0）；`Parakeet-TDT-0.6B v3`（CC-BY-4.0）；`Granite-Speech-5.0-470M-TurboCTC`（Apache-2.0）；中文主力 `FireRedASR2-LLM` | `Voxtral Realtime Transcribe 3.1`（`$0.008/min`）；`OpenAI gpt-transcribe`（`$0.0045/min`）；`Deepgram Nova-3 / Flux`；`ElevenLabs Scribe v3` | 9-set 含 `URGENT24` 噪声 WER：`cohere-2.0` `4.97%`（`8,718×` H200）、`cohere-nano` `5.77%`（`20,472×`）、`Qwen3-ASR-1.7B` `6.15%`（`836×`）、`Parakeet-v3` `6.95%`（`14,320×`）；中文 4 集均 CER：`FireRedASR2-LLM` `2.89%`（19 方言 `11.55%`） | 英文通用与带噪场景首选 `cohere-transcribe-2.0`；极速高吞吐选 `cohere-nano`、`Parakeet-v3` 或 `Granite-5.0`；中文及方言混合场景首选 `Qwen3-ASR-1.7B` 或 `FireRedASR2-LLM` |
| **2. 原生全双工与实时 Voice Agent** | 编排与轮次：`LiveKit Agents`（Apache-2.0）、`Pipecat` + `smart-turn`（BSD-2-Clause）、`Silero VAD`（MIT）、`FireRedVAD`（Apache-2.0）；模型：`MiniCPM-o 4.5`（9B）、`NemotronLabs VoiceChat`（11B，OpenMDW-1.1）、`PersonaPlex`（NVIDIA Open Model License） | `Google gemini-live-1`（`95%` 隐式缓存）；`Google gemini-live-duplex-1`；`OpenAI gpt-live-1.2`；`Meta muse-realtime-voice-1.0`（`$0.02/min`）；`xAI Grok Voice 3.0`（支持 ZDR/DTMF） | `tau2-voice` EN 3-域：`Ava Zero` 模块化级联 `91.0%`、`phonic-1.1` `89.9%`、`gpt-live-1` `81.7%`；Google 官方 `Tau Voice v2`：`gemini-4-live` `79.6%`（TTFA `0.39 s`）；`PersonaPlex` 公开权重平滑接话约 `170 ms` | 强业务事务与工单闭环优先 `LiveKit/Pipecat` 模块化级联；低延迟音视频互动选 `gemini-live-1` 或 `gpt-live-1.2`；独立部署轮次检测用 `smart-turn` 替代受限的 `livekit/turn-detector` |
| **3. Thinker 多模态理解与声学推理** | `Qwen3-Omni-30B-A3B-Instruct/Thinking`（Apache-2.0）；`Fun-Audio-Chat-30B-A3B / 8B`（Apache-2.0）；`MiniCPM-o 4.5`（9B）；`MiDashengLM-7B`（Apache-2.0） | `Qwen3.5-Omni-Plus / Flash`；`Qwen3.8-Omni-Flash`；`Gemini 3.1 Pro` | `Qwen3.5-Omni-Plus` MMAU `82.2%` / VoiceBench `93.1`；`Qwen3.8-Omni-Flash` Daily-Omni `85.1%`；`Gemini 3.1 Pro` MMAR `83.7%` / MMAU-Pro `72.2%`；开源 `Qwen3-Omni-30B-A3B` Instruct MMAU `77.5%` / Thinking VoiceBench `88.8` | 开源商用综合首选 `Qwen3-Omni-30B-A3B`（MoE 仅 `3B` 激活参数，适合单卡 `A800`）；轻显存任务选 `Fun-Audio-Chat-8B` 或 `MiDashengLM-7B`；注意 `Audio Flamingo Next` 权重为非商用 |
| **4. 语音合成（TTS）与神经 Codec** | TTS：`Qwen3-TTS-12Hz-1.7B/0.6B`（Apache-2.0）、`Fun-CosyVoice3-0.5B-2512`（Apache-2.0）、`VoxCPM2`（Apache-2.0，`48 kHz`）、`LongCat-AudioDiT2`（MIT）；Codec：`MOSS-Audio-Tokenizer`（1.6B/Nano，Apache-2.0）、`Qwen3-TTS-Tokenizer-12Hz`（Apache-2.0）、`NeuCodec`（Apache-2.0）、`Mimi` | `Voxtral Mini TTS 3.1`（`$13/1M` 字符，TTFA `~90 ms`）；`ElevenLabs v4 / v4 Turbo`；`Inworld Realtime TTS-2`；`Cartesia Sonic-3.6` | `Qwen3-TTS-12Hz-1.7B` Seed-TTS ZH `0.77%` / EN `1.24%`、首包 `101 ms`；`LongCat-AudioDiT2` ZH-Hard `5.01%` / ZH SIM-o `0.822` / `33.6×` RTFx；`MOSS-Audio-Tokenizer` 16-cb `2.0 kbps` PESQ-WB `3.41` | 商用零样本克隆避开 `Emilia` 非商污染链，优先选 `Qwen3-TTS`、`Fun-CosyVoice3-0.5B`、`VoxCPM2` 或 `LongCat-AudioDiT2`；低码率流式编码首选 `MOSS-Audio-Tokenizer` 或 `NeuCodec` |
| **5. 推理服务与端侧部署** | 云端：`vLLM-Omni`（Apache-2.0）、`SGLang / SGLang-Omni`（Apache-2.0）、`TensorRT-LLM`、`Vox-Serve`；端侧：`sherpa-onnx`（Apache-2.0）、`llama.cpp-omni`（MIT）、`whisper.cpp`（MIT）、`mlx-audio`（MIT）、`Kyutai Pocket TTS`（MIT/CC-BY-4.0）、`LiteRT-LM`、`ExecuTorch` | 托管边缘与推理：`LiveKit Inference`、`Amazon Bedrock`、`Google Vertex AI` | `vLLM-Omni` H100 FP8 首包 `64 ms`（`Qwen3-TTS`）、单卡 `42～50` 路解耦并发；`Pocket TTS` 100M/18.2M 纯 CPU `6×` 实时、首包约 `200 ms`；`Supertonic` RTX 4090 RTF `0.02` | 云端多并发首选 `vLLM-Omni` 或 `SGLang-Omni`（`A800 sm_80` 走 `BF16` 或 `W4A16/W8A16 Marlin`）；移动端与纯 CPU 离线合成首选 `sherpa-onnx` 与 `Pocket TTS` |
| **6. 安全护栏、水印与深伪鉴伪** | 水印：`AudioSeal`（MIT）、`WavMark`（MIT）、`SilentCipher`（MIT）；鉴伪框架：`AASIST`（MIT 代码）、`RawNet2`（MIT 代码）；安全引导：`SARSteer`（MIT） | 商业内容审核与 C2PA 签名服务；合规须对标 `CA SB 1000`、`EU AI Act Art. 50` 与 `C2PA 2.5` | `AudioSeal` 已由早期非商协议改为全栈 MIT，支持帧级局部篡改定位；`CA SB 1000` 于 `2026-09-30` 取消 `100 万` 月活豁免门槛 | 对外发布合成语音服务时，建议默认叠加 `AudioSeal` 神经水印与元数据声明；训练自研鉴伪器须注意 `ASVspoof 5` 原始语料为非商用研究条款 |
| **7. 统一评测框架与回归工具链** | `UltraEval-Audio`（Apache-2.0）；`HF Open ASR Leaderboard`（Apache-2.0）；`VERSA`（MIT，60+ 指标）；`meeteval`（MIT，cpWER）；`ttsds`（MIT）；`audiobox-aesthetics`（CC-BY-4.0）；`tau2-bench`（MIT）；`CAVA`（Apache-2.0）；`Kimi-Audio-Evalkit`（MIT） | `Artificial Analysis Voice Arena`（独立盲听 ELO 外部参考） | `TTSDS2` 经 `200` 名评审员、超 `11,000` 次人工评分验证平均秩相关 `0.67`；自动化代理分数仍不可替代真人盲听 | 搭建 CI 回归推荐 `meeteval` + `VERSA` + `UltraEval-Audio` 组合，端到端智能体加跑 `tau2-bench` 与双声道真实录音抽检 |

## 四层许可红绿灯（基于 278 个锁定开源仓库）

开源音频项目的合规风险往往不在 GitHub 根目录的 `LICENSE` 文件，而藏在**代码、预训练权重、上游训练数据、内嵌第三方依赖**四层叠加之中。核查本仓 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json) 截至 `2026-12-25` 锁定的全部 **`278` 个开源仓库**，许可分级分布清晰如下 `[2026-12-25 快照]`：

- **绿灯（默认商用放行，`permissive`：`206` 仓，占比 `74.1%`）**：采用 MIT、Apache-2.0、BSD 或 CC-BY-4.0 等宽松协议，代码与核验通过的主权重可直接用于商业系统集成与再分发，仍须保留版权与署名声明。
- **浅绿/黄灯（弱传染或署名受限，`weak_copyleft`：`4` 仓，占比 `1.4%`）**：包括 `Zonos`、`SLAM-LLM`、`SimulEval`（CC-BY-SA-4.0）与 `MuChoMusic`（标注为 CC-BY-SA-4.0）。默认脚本允许拉取（与绿灯合计 `210` 仓默认启用），但在商业产品中修改或再分发受限部分时须核对同协议共享边界。
- **黄灯/橙灯（非商用、营收门槛、地域排除或无根许可，`non_commercial_research`：`66` 仓，占比 `23.7%`）**：默认拉取处于隔离状态，涵盖明确非商权重、年营收或月活封顶协议、特定国家/地区禁区以及缺失根目录 `LICENSE` 的仓库。
- **红灯（强传染协议，`strong_copyleft`：`2` 仓，占比 `0.7%`）**：`unslothai/unsloth` 的 Studio UI 与 CLI 目录为 `AGPL-3.0`（核心库为 Apache-2.0），`Plachtaa/seed-vc` 全栈为 `GPL-3.0`。在专有商业服务中直接链接或打包会触发源码开源义务，须严格隔离。

下表提炼自 `reports/snapshots/2026-12.json` 中 `L01–L29` 审计总账的高频工程陷阱，供法务与架构师在立项评审时逐项核对 `[2026-12-25 快照]`：

| 审计编号 | 涉及项目 | 红绿灯判定 | 核心四层风险与商用替代建议 |
| --- | --- | --- | --- |
| `L01 / L03` | `Qwen2.5-Omni-3B`、`Voxtral-4B-TTS` | 黄灯（同家族分化） | 同系列代码均为 Apache-2.0，但 `Qwen2.5-Omni-3B` 为非商研究许可（`7B` 为 Apache-2.0）；`Voxtral-4B-TTS` 权重为 CC-BY-NC-4.0（同系 Speech/Realtime 为 Apache-2.0） |
| `L04 / L13` | `Parakeet-TDT v2/v3`、`Canary-Qwen-2.5B`、`pyannote 3.1`、`Pocket TTS` | 绿灯（重大纠偏） | 常见误判为非商的项目实为商用洁净：`Parakeet v2/v3` 与 `Canary-Qwen-2.5B` 为 CC-BY-4.0；Hugging Face token 门控不等于非商用，`pyannote 3.1`（MIT）与 `Pocket TTS`（CC-BY-4.0）均允许商用 |
| `L05 / L27` | `F5-TTS`、`Spark-TTS`、`X-Codec 2.0`、`ZipVoice`、`DiffRhythm 2` | 黄灯（数据/依赖传染） | 代码为 MIT/Apache-2.0，但前四者因原版 `Emilia 101k` 数据集继承 CC-BY-NC-4.0；`DiffRhythm 2` 默认风格条件依赖非商 `MuQ-MuLan-large`。商用建议改用基于洁净 `Emilia-YODAS` 训练的 `NeuCodec` 或 `Qwen3-TTS` |
| `L07 / L08` | `livekit/turn-detector`、`TEN-VAD` | 黄灯（附加限制条款） | `livekit/turn-detector` 禁止在 LiveKit Agents 之外使用；`TEN-VAD` 含非 OSI 附加条款限制端侧设备部署及竞品使用。商用独立部署改用 `pipecat-ai/smart-turn`（BSD-2-Clause）、`silero-vad`（MIT）或 `FireRedVAD`（Apache-2.0） |
| `L10 / L15 / L16 / L26` | `Fish S2-Pro`、`LTX-2.5`、`LFM2/3-Audio`、`Higgs Audio`、`MiniMax-Music3` | 黄灯（营收或用户封顶） | `Fish S2-Pro` 使用研究许可且**无免费商用额度**（切分于 `Drama 3` 的 `< $500k` 营收上限）；`LTX-2.5` 与 `LFM` 上限为年营收 `<= $10M`；`Higgs Audio v2` 限 `<= 100k` 年活；`MiniMax-Music3` 限 `< $20M` 年营收 |
| `L11 / L28` | `LivePortrait`、`Ditto`、`DiariZen`（2026 权重） | 黄灯（组件/权重分叉） | `LivePortrait` 与 `Ditto` 默认捆绑非商用 `InsightFace` 检测器，商用上线前须替换检测头；`DiariZen` 代码宽松但 `2026` 预训练日志权重为 CC-BY-NC-4.0 |
| `L18 / L20` | `HunyuanVideo-Foley`、`SongBloom` | 黄灯（地域禁区/中途改协议） | `HunyuanVideo-Foley` 明确排除欧盟、英国与韩国使用；`SongBloom` 中途由 Apache-2.0 改为 `MIT-NC` 且上游仓已 404，上线前须锁定快照证明 |
| `L09 / L23` | `unsloth`（Studio/CLI）、`seed-vc` | 红灯（强传染） | 涉及 `AGPL-3.0` 与 `GPL-3.0`，专有商用后端不要直接耦合调用；若仅使用 `unsloth` 训练内核，须确保不打包 `studio/` 与 `unsloth_cli/` 目录 |

> **合规使用边界说明**：若团队已针对特定模型或语料单独签署商业授权协议，或仅在内部封闭环境开展受豁免的研究实验，可按自有授权范围执行；面向外部客户交付的商业产品，则须逐层核验上述四层清单并留存带日期的许可证快照。

## 工程团队常见的六大选型误区

1. **把不同版本的评测基准混在同一张对比表里**：`HF Open ASR Leaderboard` 存在 `Legacy 8-set`、`2026-06 7-set`（去 TED-LIUM）与含 `URGENT24` 噪声的 `2026-12 9-set` 三套口径，`Qwen3-ASR-1.7B` 在后两套上的 WER 分别为 `5.59%` 与 `6.15%`；同样，`MMAU` 原版与 `v05.15.25` 在同一权重上可相差 `5～6` 个百分点，`MiniCPM-o 4.5` 的 `84.7%` 也仅对应 `Video-MME-Short` 子集。采购评测前必须先锁定同一套件版本。
2. **把闭源论文指标直接归属到开源小权重**：例如 `CosyVoice 3` 论文表 4 的 `0.71%` 中文 CER 属于未开源的 `1.5B RL` 权重，开源 Apache-2.0 版本实际为 `Fun-CosyVoice3-0.5B-2512`（在 `CV3-Eval` 上中文 `2.89%` / 英文 `3.68%`）；`PersonaPlex` 论文实验的 `70 ms` 平滑接话延迟也不同于公开权重实测的约 `170 ms`。选型表应严格区分论文实验权重与公开可下载权重。
3. **默认“原生端到端模型在所有指标上都优于级联”**：在需要严谨调用多步业务接口、核对参数字段的 `tau2-voice` 场景，模块化级联 `Ava Zero` 达到 `91.0%` Pass@1，显著高于同期多款端到端实时模型；原生端到端的真正优势在于副语言情绪捕捉、低延迟插话与极简视听协同，架构决策应按业务主指标二选一或做分层混合。
4. **只查代码仓库许可证，忽略上游数据与内嵌依赖**：许多团队看到 `F5-TTS` 或 `LivePortrait` 的 MIT 徽章就直接立项，临近发版才发现权重继承了 `Emilia` 非商条款或默认调用了非商人脸检测模型。引入任何开源语音项目前，应把 `SOURCES.lock.json` 四层字段纳入 PR 审批必查项。
5. **把 `H100 FP8` 的并发测算直接套用到 `A800 sm_80` 机房**：Ampere 架构不支持原生 FP8 Tensor Core，单卡带宽与算力模型与 Hopper 不同。使用 `1×A800（80 GiB HBM）` 规划容量时，应基于实测 `BF16` 或 `W4A16/W8A16 Marlin` 的真实延迟曲线与 `32%～35%` 潮汐利用率核算，避免上线后高峰期排队雪崩。
6. **只看单一客观代理分就放行上线**：生成式语音分离（如 `SAM Audio`）会改变波形相位，直接计算 `SI-SDR` 会产生误导；TTS 在干净 `Seed-TTS-Eval` 上已逼近甚至低于人类基线，纯看 `UTMOS` 容易漏掉方言声调跑偏与高频擦音金属伪影。任何语音生成或降噪模型发版前，都应叠加难句集（`test-hard`、`CV3-Eval`）、伪影探针和同组真人盲听抽检。

## 关联导航

- 商业 API 实时价格明细与自建 TCO 盈亏平衡核算：[`pricing-and-tco.md`](pricing-and-tco.md)
- API 退市时间线、价格上调窗口与安全迁移路线：[`sunset-calendar.md`](sunset-calendar.md)
- 完整 60 题多角度开源评测配方清单：[`assets/eval_recipes/benchmarks_cli.json`](../assets/eval_recipes/benchmarks_cli.json)
- 四层许可完整勘误与 29 类陷阱原账：[`codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md`](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)
- 返回 Layer-4 生态总览：[`README.md`](README.md)
