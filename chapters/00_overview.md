# 导读：全书地图、三条分流路线与实证准则

🌐 **简体中文** ｜ [English](../chapters_en/00_overview.md)

> **阅读节奏**：精读 15 分钟 · 试听 3 分钟 · 选路 2 分钟（信息截止日期：2026-12-25）
>
> **式号说明**：全书公式编号作为稳定锚点长期保留，个别章节允许跳号以维持跨章引用稳定。
>
> **已有文本大模型经验者的快速通道**：如果你已熟悉大语言模型的注意力机制与缓存开销，可以先扫完第 1 节的三道底层矛盾与三档延迟账，再结合[本卷第 4 篇](00c_roadmap-and-tracks.md)核对速率差与架构路线，随后直接进入[卷一第 1 章](01_problem-definition.md)与[第 2 章](02_audio-io-physics-classical-features.md)补齐声学增量；零基础或首次接触音频信号的读者，按顺序读完导引卷 4 篇轻章即可在 4 小时内建立完整直觉。

对着手机轻声说一句“帮我改签明早的航班”，语音助手不仅要听清字面，还要听出焦急语气、忽略登机广播，并在你突然插话时迅速停嘴。本书是一套面向零基础学习者、算法研究者与语音系统工程师的开源教材，从最日常的一维声压采样出发，沿着“听得清 → 听得懂 → 说得顺 → 跑得稳”的因果顺序，讲清语音与全模态大语言模型的原理、训练与部署。

初学者翻开音频教材常被两堵墙拦住：还没听过声音失真长什么样就先面对整页符号，或误以为必须先配昂贵显卡才能动手。导引卷（Vol.0）专门拆掉这两堵墙。全书正文、零 GPU 脚本、可听微玩具与离线浏览器工具均可在普通 CPU 笔记本运行，无需提前下载大模型权重；阅读时可随时查阅[互动白话词典（glossary.html）](../site/glossary.html)、[生态与选型工作台（ecosystem.html）](../site/ecosystem.html#tab-wizard)或运行 `.venv/bin/python scripts/omni_lab.py list`。

![全书知识接力全景图：从 16 kHz 声波到实时全双工 Voice Agent](../figures/svg/svg_overview_roadmap.svg)

上方全景图按信号流向从左到右展开：麦克风先将连续气压波采成离散数字，前端与编码模块把冗长波形压成大语言模型能承受的低帧率序列，主干模型据此完成听觉理解、推理与发声，最后由流式推理引擎与安全门禁护航落地。

---

<a name="sec-1"></a>

## 1. 这门课要解开哪三道硬题

传统语音助手习惯把“语音识别 → 文本大语言模型 → 语音合成”三段首尾串联，互动节拍像手持对讲机：用户说完话后，系统先等一段静音确认停顿，再把声音转成纯文字交给语言模型思考，最后把文字念出声。这种串联流水线有两个天然短板：一是笑声、叹气、重音和反讽在转成纯文字的瞬间就会丢失；二是各环节排队等待层层累加，让对话动辄冷场超过一秒。

现代语音与全模态大语言模型要同时正面化解图 0 呈现的三组底层矛盾：

![图0 模态速率鸿沟、多层压缩失真与全双工延迟对比](../figures/fig00_omni_overview.png)

- **速率鸿沟（图 0 左栏）**：日常说话每秒约 `4` 个汉字（`4 tok/s`），但 `24 kHz` 录音每秒采 `24,000` 个声压点，比等长文本长 `6,000` 倍；经 `100 Hz` 梅尔频谱、`50 Hz` 声学编码与 `12.5 Hz` 低帧率编码逐级压缩，序列才缩回大模型可承受的长度。
- **码率与保真权衡（图 0 中栏）**：多层离散压缩呈现边际递减。在 `25 Hz` 合成元音实验里，每多一层码本多占 `50 bps`：第 1 层到第 2 层信噪比跃升 `+2.97 dB`（`3.35 → 6.32 dB`），第 3 层到第 4 层仅再涨 `+1.45 dB`（`7.98 → 9.43 dB`），音质与码率必须折中。
- **实时交互延迟（图 0 右栏）**：真人聊天自然接话停顿约 `200 ms`。传统级联把静音判停（`300 ms`）、转写（`200 ms`）、语言模型首词（`350 ms`）、合成首包（`220 ms`）与网络（`80 ms`）累加至 `1,150 ms`；原生全双工边听边说，把含网络首响压至 `320 ms`（快 `3.59×`）。

> 图 0 中栏曲线来自受控合成元音，仅用于隔离码率与失真趋势；真实模型同口径榜单见卷五第 31 章与[生态与选型工作台](../site/ecosystem.html#tab-sota)。

全书谈论端到端语音往返延迟（V2V）统一采用下表三档口径（尾延迟拆解见[卷三第 19 章](37_full-duplex-parallel-dualstream-moshi.md)与[附录 B](65_appendix-triage-playbook.md#sec-65-3)）：

| 延迟档位 | 代表总延迟 | 直观体感与系统形态 | 主要展开章节 |
|---|---|---|---|
| **传统未优化级联** | `1,150 ms`（单段中位数直加 `785 ms`） | 对讲机式轮流发言，句间冷场明显 | 图 0、`00a`、`00c`、卷一第 1 章、卷三第 19 章 |
| **优化投机级联** | `370～410 ms` | 配合语义判停、语言模型抢跑与流式发声显著提速 | `00c`、卷一第 1 章、卷三第 19 章 |
| **原生全双工端到端** | 机内 `240 ms`，含网络 `320 ms` | 打电话式边听边说，贴近人类约 `200 ms` 接话节拍 | 图 0、`00a`、`00c`、卷一第 1 章、卷三第 18～19 章 |

> **3.20 秒咖啡馆订单母源预览**（播放前调低音量）：试听贯穿全书的共享母源——中文版 [hero_zh_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)（*“请帮我取消四十二号订单，嘶——算了，还是送到三楼咖啡馆吧。”*）与英文平行版 [hero_en_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav)（`16 kHz` 单声道 `3.20 s`），同时覆盖声调变化、齿擦音“嘶”、数字与句中反悔，将贯穿全书后续实验。

---

<a name="sec-2"></a>

## 2. 适用人群、前置知识与全书九卷加活体生态地图

开始阅读前，先核对自己的起点。阅读导引卷（Vol.0）只需要两项最基础的准备：**高中数学常识**（能看懂对数、幂次和简单分数运算）以及**基础 Python 语法**（会运行脚本、读懂列表和数组索引）。不需要提前学过数字信号处理、复变函数或深度学习框架，也不需要本地配有独立显卡。遇到需要进阶数学的章节时，书内会明确标出可跳过范围，并在对应位置补齐按需工具。

为了让不同背景的读者都能只读自己需要的部分，全书按知识半衰期分为长期稳定的**九大出版卷（Vol.0–Vol.8）**以及独立更新的 **Layer-4 活体生态与网站延伸专题**。基础原理沉淀在印刷主卷，源码手册归于卷八，商业报价、API 生命周期与季度榜单则隔离在 Layer-4 在线看板，避免基础教材因云端价格或接口变更而迅速过时。

| 全书分卷与层级 | 核心定位与涵盖主题 | 对应现行仓库入口 | 是否可按需跳过 |
|---|---|---|---|
| **Vol.0 · 导引卷** | 零基础 4 小时通关：课程导读、硬件显存与环境配置、声音读写与语谱图排障、音频入模型接口与 20 问索引 | [导读](00_overview.md) · [`00a`](00b_first-listening-lab.md) · [`00b`](00a_acoustics-intuition.md) · [`00c`](00c_roadmap-and-tracks.md) | 零基础必读；资深音频工程师可跳过 `00b` |
| **Vol.1 · 感知与识别卷（Ch01–Ch09）** | 问题定义、数字音频封装与时钟漂移、降噪/回声消除/唤醒/VAD、连续编码器、自监督表征、流式与旗舰 ASR、强制对齐与同传、说话人分离与唇读 | [第 1 章](01_problem-definition.md) · [第 2 章](02_audio-io-physics-classical-features.md) · [第 3 章](03_front-end-enhancement-aec.md) · [第 4 章](05_neural-bridge-continuous-encoders.md) · [第 5 章](08_ssl-jepa-sylber-unified-encoders.md) · [第 6 章](10_streaming-asr-core-algorithms.md) · [第 7 章](11_flagship-asr-architectures.md) · [第 8 章](12_forced-alignment-hotwords-post-asr.md) · [第 9 章](14_speaker-verification-diarization-mtasr.md) | 仅做架构选型者可跳推导，只读第 1 章与各章结论表 |
| **Vol.2 · 理解、副语言与主干卷（Ch10–Ch16）** | 通用音频理解、情绪反讽副语言、全模态多流主干架构、声学推理与机理可解释性 | [第 10 章](09_general-audio-sed-clap.md) · [第 11 章](17_paralinguistics-emotion-sarcasm-asg.md) · [第 12 章](18_omni-backbone-multicodebook-tmrope.md) · [第 13 章](22_omni-thinker-flagships-continuous-zero-forget.md) · [第 14 章](25_omni-thinker-flagships-edge-selection.md) · [第 15 章](26_acoustic-reasoning-tools-long-memory.md) · [第 16 章](31_mechanistic-interp-audiosae-sarsteer.md) | 纯传统识别或合成研发可先略过可解释性小节 |
| **Vol.3 · 语音输出、双工与服务卷（Ch17–Ch22）** | 流式语音输出与编解码、全双工实时打断、语音智能体工程与低延迟流式部署量化 | [第 17 章](06_discrete-quantization-neural-codecs-part1.md) · [第 18 章](35_full-duplex-16step-asrc-aec3.md) · [第 19 章](37_full-duplex-parallel-dualstream-moshi.md) · [第 20 章](39_full-duplex-bypass-dualres-ssm.md) · [第 21 章](43_voice-agents-pda-speechrag-tco.md) · [第 22 章](41_streaming-serving-epd-cache-specdecode.md) | 离线音频分析读者可按需跳过双工与在线服务 |
| **Vol.4 · 预训练、微调与安全卷（Ch23–Ch28）** | 大规模音频数据治理、多模态预训练、监督微调、偏好与在线强化学习对齐、水印安全合规 | [第 23 章](20_data-pipelines-scaling-omni-pretraining.md) · [第 24 章](21_multimodal-sft-antiforget-offline-pref.md) · [第 25 章](27_audio-online-rl-optimizers-engines.md) · [第 26 章](28_audio-online-rl-grounding-mgrd-selfsup.md) · [第 27 章](32_audio-llm-safety-attacks-guardrails.md) · [第 28 章](33_deepfake-tfl-anonymization-watermarks.md) | 仅调接口做应用的工程师可跳过训练章节 |
| **Vol.5 · 语料、基准与评测卷（Ch29–Ch34）** | 音频语料体系、四条评测红线、定量基准剖析与跨模型难例签收流程 | [第 29 章](44_corpora-multilingual-asr-translation.md) · [第 30 章](47_corpora-tts-paralinguistics-fullduplex.md) · [第 31 章](49_eval-first-principles-metrics-derivations.md) · [第 32 章](51_benchmarks-tracks-1-2-asr-meeting-speaker.md) · [第 33 章](53_benchmarks-tracks-5-6-reasoning-long-omni.md) · [第 34 章](55_benchmarks-tracks-9-12-gen-safety-hardcases.md) | 建议所有读者通读四条评测红线，榜单按需查阅 |
| **Vol.6 · 选修扩展卷（Ch35–Ch37）** | 连续与扩散声学生成模型、音乐音效与指令分离、空间声场阵列与具身音视频交互 | [第 35 章](56_elective-ar-hybrid-codec-tts.md) · [第 36 章](59_elective-broadband-sfx-longform-music.md) · [第 37 章](61_elective-spatial-arrays-gense-hrtf-foa.md) | 全卷均为专题选修，首遍阅读可直接跳过 |
| **Vol.7 · 习题册与参考附录卷** | 38 册分章独立习题全解、16 道系统设计大题、全局符号轴序表（附录 A）、排障树（附录 B）与高阶证明（附录 C） | [附录 A](64_appendix-symbols-math.md) · [附录 B](65_appendix-triage-playbook.md) · [附录 C](66_appendix-proofs-derivation.md) · [38 册题解](../exercises/README.md) · [16 道 CAP](../exercises/capstones.md#cap-01) | 作为工具书随查随练，不需要从头通读 |
| **Vol.8 · 源码手册与实战营卷** | 8 册源码手册（`HB-00`–`HB-07`）、多卡训练配置、复现指南与 5 营零 GPU 实战营 | [HB-00](../codes/chapters/ch00/research/README.md) · [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-1) · [HB-02](../codes/chapters/ch00/research/02_asr_tts_and_omni_models.md#sec-1) · [HB-03](../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md#sec-1) · [HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-1) · [HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md#sec-1) · [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-0) · [HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#sec-1) · [5 营实战](../workshops/README.md) | 准备落地代码或复现项目时按模块精读 |
| **Layer-4 · 活体生态与网站延伸** | 季度商业定价与自建成本曲线、API 退市日历、季度选型红绿灯及跨学科延伸专题 | [`ecosystem/`](../ecosystem/README.md) · [`docs/extensions/`](../docs/extensions/README.md) | 仅在线与仓库维护，不编入印刷分卷，决策前现查 |

---

<a name="sec-3"></a>

## 3. 三条学习路径与明确可跳过范围

不要试图按页码从头啃完九卷再动手。按你的真实目标，从下面三条路径中选定一条直达终点，路径之外的卷宗首遍全部放心跳过；标有 `[★★]` 的进阶节与折叠证明随时可跳。

![图143 全书学习轨道与按需阶梯地图](../figures/fig143_concept_quickstart_tracks_map.png)

### 路径一（Track 1）：零基础与实时语音助手构建路径（目标：4 周做出可听实时助手）

前 4 小时顺读 **Vol.0 全部 4 篇轻章**（`00_overview` → `00a` → `00b` → `00c`）打通听觉直觉与排障；接着按主线读 **Vol.1**（[第 1～3 章](01_problem-definition.md)前端门控与[第 6～8 章](10_streaming-asr-core-algorithms.md)流式听写）、**Vol.2**（[第 10～14 章](09_general-audio-sed-clap.md)多流理解与主干骨架）、**Vol.3**（[第 17～22 章](06_discrete-quantization-neural-codecs-part1.md)流式发声、全双工打断、语音智能体与低延迟部署）及 **Vol.5**（[第 31 章](49_eval-first-principles-metrics-derivations.md)四条评测红线），最后在 **Vol.8** 跑通语音智能体轻量实战营。**可跳过**：**Vol.4**（预训练与强化学习对齐）、**Vol.6**（前沿选修）、正文 `[★★]` 进阶节与 **Vol.7** [附录 C](66_appendix-proofs-derivation.md)。

### 路径二（Track 2）：微调、数据、评测与选型路径（目标：1～2 周定方案并落地数据与微调）

精读 **Vol.0** 的[导读](00_overview.md)、[`00a` 显存账](00b_first-listening-lab.md)与 [`00c` 接口、路线和度量尺](00c_roadmap-and-tracks.md)；随后聚焦 **Vol.1** 关键增量（[第 1 章](01_problem-definition.md)、[第 4 章](05_neural-bridge-continuous-encoders.md)编码器对齐与[第 8～9 章](12_forced-alignment-hotwords-post-asr.md)工程排障与分离）、**Vol.4**（[第 23～28 章](20_data-pipelines-scaling-omni-pretraining.md)音频数据治理、轻量参数微调、在线对齐与安全合规）和 **Vol.5**（[第 29～34 章](44_corpora-multilingual-asr-translation.md)四条评测红线与基准剖析），再对照 **Layer-4** [`pricing-and-tco.md`](../ecosystem/pricing-and-tco.md)、[`quarterly-selection.md`](../ecosystem/quarterly-selection.md) 与 [`sunset-calendar.md`](../ecosystem/sunset-calendar.md) 核算成本与接口退市时间。**可跳过**：`00b` 基础读写入门、**Vol.6** 选修专题与[附录 C](66_appendix-proofs-derivation.md)。

### 路径三（Track 3）：全栈算法研究与复现路径（目标：2～4 周补齐音频与全模态全栈）

用 1 小时速览 **Vol.0** [`00a`](00b_first-listening-lab.md) 显存估算式、[`00b`](00a_acoustics-intuition.md) 故障速查表与 [`00c`](00c_roadmap-and-tracks.md) 序列悬崖；随后系统攻读 **Vol.1** 全九章（[第 1～9 章](01_problem-definition.md)，涵盖前端门控、连续编码器、八类自监督表征、流式解码与多说话人分离）、**Vol.2**（音频理解、多流主干、推理与可解释性）、**Vol.3**（流式发声、全双工与部署）、**Vol.4**（多模态预训练与音频强化学习）与 **Vol.5**，并按需选读 **Vol.6** 与 **Vol.8** `HB-00`–`HB-07` 源码手册复现。**可跳过**：`00a` 基础环境安装指南与暂不涉及方向的 **Vol.6** 单章。

<a id="omni-mini-14d"></a>

> **两周紧凑贯通指针（Omni-Mini 动手路线）**：如果只有 14 天冲刺时间，可只沿全书 9 个核心动手站逐站推进，衔接 6 站独立脚本 `codes/omni_mini/`——依次串联 **Vol.0**（`00a` 原型与 `toy 01 / 02`）、**Vol.1**（[第 1 章](01_problem-definition.md)速率显存账、[第 2 章](02_audio-io-physics-classical-features.md)时频特征、[第 3 章](03_front-end-enhancement-aec.md)前端门控、[第 4 章](05_neural-bridge-continuous-encoders.md)连续编码器、[第 6 章](10_streaming-asr-core-algorithms.md)流式解码）、**Vol.2**（多流主干与反讽推理）、**Vol.3**（流式发声、全双工打断与部署）、**Vol.4**（微调回放与对齐）以及 **Vol.5**（帧移 RTF 与四层许可签收），直接衔接 **Vol.8** `HB-07` 综合实战。

---

<a name="sec-4"></a>
<a name="sec-5"></a>

## 4. 双入口动手说明、试听规范与导引卷通关清单

为了让每一位读者都能在 5 分钟内见到反馈，本书同时提供**零安装浏览器入口**与**本地纯 NumPy 命令行入口**。两条入口互为镜像，可以随时切换。

### 入口 A：零安装离线浏览器工作台（适合先听先看）

如果暂时不想配置 Python 环境，在仓库根目录运行一行本地预览服务，或者直接打开静态站页面，即可使用全部离线交互工具与同增益试听条。预览服务支持 HTTP 206 分段传输，保证所有长音频都可以自由拖动进度条：

```bash
.venv/bin/python scripts/serve_site.py
# 启动后浏览器访问 http://127.0.0.1:8877/site/index.html
```

打开站点后，最适合新手先点开四处：首页 [4 组精选失效对照](../site/index.html#course-play)用于听辨常见声音故障，[Lab 1 编解码模拟器](../assets/readme/lab/lab01_mel_rvq_codec.html)用于直观拖动压缩层数听音质变化，[Sim-01 采样与窗长模拟器](../assets/readme/lab/sim01_math_sampling_stft_rope.html)用于观察高频混叠折返，以及 [Lab 4 全双工打断模拟器](../assets/readme/lab/lab04_duplex_latency_bargein.html)用于体验 `1,150 ms` 级联与 `320 ms` 全双工的接话节奏差。

### 入口 B：本地纯 NumPy 统一命令行（适合动手改参）

按[下一篇快速上手](00b_first-listening-lab.md)配好轻量 `.venv` 后，所有环境体检、可听微玩具、章节练习与实战营测试都由统一调度脚本 [`scripts/omni_lab.py`](../scripts/omni_lab.py) 管理（Windows PowerShell 将 `.venv/bin/python` 替换为 `.\.venv\Scripts\python.exe`）：

```bash
.venv/bin/python scripts/omni_lab.py doctor           # 10 秒核验环境、母源与微玩具
.venv/bin/python scripts/omni_lab.py toy 01 --break   # 听混叠怪音与时频窗长糊化
.venv/bin/python scripts/omni_lab.py toy 13 --break   # 听同句反讽如何突破纯文本盲区
.venv/bin/python scripts/omni_lab.py list             # 查看全书章节与实验入口映射
.venv/bin/python scripts/omni_lab.py check --progress # 查看动手练习通关进度
```

<a id="audio-assets"></a>

> **试听资产与听力保护提示**：全书随仓配备 **Audio Pack v2**（含 3.20 秒咖啡馆订单母源、同句反讽对照、双声道全双工与高频齿擦音场景）以及真实公开音频基准套件（`assets/audio/real_bench/`），完整试听说明见 [`HB-05`](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md#sec-3) 与命令 `.venv/bin/python scripts/omni_lab.py audio all`。点击任何音频播放前请先调低音量：纯音、硬削波、高频混叠与粗量化噪点的主观响度明显高于普通人声；双声道全双工样本建议佩戴耳机分辨左右声道。

### 导引卷 4 小时通关起手清单

- [ ] **第 1 小时**：读完本篇选定路径，点听 3.20 秒咖啡馆订单母源建立听觉锚点。
- [ ] **第 2 小时**：读[`00a` 快速上手](00b_first-listening-lab.md)，3 分钟配好 `.venv`，跑通 `doctor`、`toy 01 / 02` 与首套原型，用显存式核对硬件档位。
- [ ] **第 3 小时**：读[`00b` 声音读写与语谱图排障](00a_acoustics-intuition.md)，盲听 12 段母源，记住 4 枚语谱图指纹并收藏 30 秒异常速查表。
- [ ] **第 4 小时**：读[`00c` 音频入模型接口与度量尺](00c_roadmap-and-tracks.md)，跑通 15 行 KV Cache 代码，掌握三把度量尺与 `Q1–Q20` 痛点索引。

现在翻到[下一篇快速上手](00b_first-listening-lab.md)，先亲手把本地环境跑通并听见声音怎样崩塌。

---

> 下一篇：[快速上手：零 GPU 环境、首个音频原型与五档硬件显存账](00b_first-listening-lab.md) ｜ [声音读写与语谱图排障](00a_acoustics-intuition.md) ｜ [音频入模型接口、度量尺与 20 问索引](00c_roadmap-and-tracks.md)
