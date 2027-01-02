# 导读：全书地图、三条分流路线与实证准则

🌐 **简体中文** ｜ [English](../chapters_en/00_overview.md)

> **阅读节奏**：精读 15 分钟 · 看懂地图 3 分钟 · 选定路径 2 分钟（信息截止日期：2026-12-25）
>
> **式号说明**：全书各章采用严格互斥的公式编号前缀（本篇为 `0-k`，后续导引三篇依次为 `0a-k`、`0b-k`、`0c-k`），作为长期稳定引用锚点。
>
> **已有文本大模型经验者的快速通道**：如果你已熟悉大语言模型的注意力机制与显存开销，可以先核对第 1 节的三道底层矛盾与首屏延迟口径，再跳转[本卷第 4 篇](00c_roadmap-and-tracks.md)核对速率差与三条架构路线，随后直接进入[卷一第 1 章](01_problem-definition.md)与[第 2 章](02_audio-io-physics-classical-features.md)补齐声学底座；零基础或首次接触音频信号的读者，按 `00 → 00a → 00b → 00c` 顺序读完导引卷 4 篇轻章，即可在 4 小时内建立完整直觉。

对着手机轻声说一句“帮我改签明早的航班”，现代语音助手不仅要听清字面，还要听出焦急语气、忽略背景登机广播，并在你突然插话时迅速停嘴。本书是一套面向零基础学习者、算法研究者与实时语音系统工程师的开源教材，从最日常的一维声压采样出发，沿着“听得清 → 听得懂 → 说得顺 → 跑得稳”的因果递进顺序，讲清语音与全模态大语言模型的数学原理、训练机制与工程落地。

初学者翻开音频教材常被两堵墙拦住：第一堵墙是还没听过声音失真长什么样就先面对满页高阶术语，第二堵墙是误以为必须先租昂贵显卡才能动手。导引卷（Vol.0）专门拆掉这两堵墙，彻底理顺先听声音、再跑原型、最后跨入大语言模型的递进节奏。全书零 GPU 脚本、可听微玩具与离线浏览器工具均可在普通 CPU 笔记本运行，无需提前下载大模型权重；阅读时可随时查阅[互动白话词典（glossary.html）](../site/glossary.html)、[生态与选型工作台（ecosystem.html）](../site/ecosystem.html#tab-wizard)或运行 `.venv/bin/python scripts/omni_lab.py list`。

![全书知识接力全景图：从 16 kHz 声波到实时全双工 Voice Agent](../figures/svg/svg_overview_roadmap.svg)

上方全景图按信号流向从左到右展开：麦克风先把连续气压波采成离散数字，前端门控与声学编码模块把冗长波形压成大语言模型能承受的低帧率序列，主干模型据此完成听觉理解、逻辑推理与流式发声，最后由高并发推理引擎与纵深安全护栏护航上线。

---

<a name="sec-1"></a>

## 1. 这门课要解开哪三道硬题

传统语音助手习惯把“语音识别 → 文本大语言模型 → 语音合成”三段首尾串联，互动节拍像手持对讲机：用户说完话后，系统先等一段静音确认停顿，再把声音转成纯文字交给语言模型思考，最后把文字念出声。这种串联流水线有两个天然短板：一是笑声、叹气、重音和反讽在转成纯文字的瞬间就会不可逆地丢失；二是各环节排队等待层层累加，让对话动辄冷场超过一秒。

现代语音与全模态大语言模型要同时正面化解图 0 呈现的三组底层矛盾：

![图0 模态速率鸿沟、多层压缩失真与全双工延迟对比](../figures/fig00_omni_overview.png)

- **速率鸿沟（图 0 左栏）**：日常说话每秒约 `4` 个汉字（`4 tok/s`），但 `24 kHz` 录音每秒采 `24,000` 个声压点，比等长文本长 `6,000` 倍；经 `100 Hz` 对数梅尔频谱图、`50 Hz` 声学编码与 `12.5 Hz` 低帧率编码逐级压缩，序列才缩回大模型可承受的长度。
- **码率与保真权衡（图 0 中栏）**：多层离散压缩呈现边际递减。在 `25 Hz` 合成元音受控实验中，每多一层码本多占 `50 bps`：第 1 层到第 2 层信噪比跃升 `+2.97 dB`（`3.35 → 6.32 dB`），第 3 层到第 4 层仅再涨 `+1.45 dB`（`7.98 → 9.43 dB`），音质与码率必须折中。
- **实时交互延迟（图 0 右栏）**：真人聊天自然接话停顿约 `200 ms`。传统未优化级联把五段环节串行累加，单段中位数直加（P50）为 `785 ms`，高分位尾延迟（P95）则高达 `1,150 ms`（静音判停 `300 ms` + 转写 `200 ms` + 语言模型首词 `350 ms` + 合成首包 `220 ms` + 网络 `80 ms`）；原生全双工边听边说，把含网络首响压至 `320 ms`（机内 `240 ms`）。

用统一比值衡量端到端语音往返延迟（V2V）的提速幅度，可写出不同统计分位下的加速比：

$$
\eta_{\mathrm{P50}} = \frac{L_{\mathrm{casc,P50}}}{L_{\mathrm{duplex}}} = \frac{785}{320} \approx 2.45\times, \qquad
\eta_{\mathrm{P95}} = \frac{L_{\mathrm{casc,P95}}}{L_{\mathrm{duplex}}} = \frac{1{,}150}{320} \approx 3.59\times. \tag{0-1}
$$

其中 $L_{\mathrm{casc,P50}} = 785\ \mathrm{ms}$ 为传统未优化级联各段中位数直加口径（P50），$L_{\mathrm{casc,P95}} = 1{,}150\ \mathrm{ms}$ 为同链路五段尾延迟累加口径（P95），$L_{\mathrm{duplex}} = 320\ \mathrm{ms}$ 为原生全双工含网络端到端首响，$\eta_{\mathrm{P50}}$ 与 $\eta_{\mathrm{P95}}$ 分别为对应分位下的实测提速倍数。全书不混用 P50 与 P95 两个口径，凡讨论 V2V 延迟均统一锚定下表四档基准（毫秒级拆解见[卷五第 35 章](35_full-duplex-16step-asrc-aec3.md)与[卷十附录 B](65_appendix-triage-playbook.md#sec-65-3)）：

| 延迟口径与系统形态 | 代表端到端耗时 | 直观体感与统计边界 | 主要展开章节 |
|---|---:|---|---|
| **传统未优化级联（P50 口径）** | `785 ms` | 五段中位数直加；安静环境下仍能感到明显句间停顿 | 本篇、[第 1 章](01_problem-definition.md)、[第 35 章](35_full-duplex-16step-asrc-aec3.md) |
| **传统未优化级联（P95 口径）** | `1,150 ms` | 图 0 右栏五段尾延迟累加；句间冷场超过 1 秒，对讲机感强烈 | 图 0、`00b`、`00c`、[第 1 章](01_problem-definition.md)、[第 37 章](37_full-duplex-parallel-dualstream-moshi.md) |
| **优化投机级联** | `370～410 ms` | 结合语义端点抢跑与流式发声显著压缩等待，兼顾可审计性 | `00c`、[第 1 章](01_problem-definition.md)、[第 40 章](40_full-duplex-action-selflisten-synthesis.md) |
| **原生全双工端到端** | 机内 `240 ms` / 含网络 `320 ms` | 打电话式边听边说，逼近人类约 `200 ms` 自然接话节拍 | 图 0、`00b`、`00c`、[第 35～40 章](35_full-duplex-16step-asrc-aec3.md) |

> 图 0 中栏曲线来自受控合成元音，仅用于隔离码率与失真趋势；真实模型同口径榜单见[卷七第 49～55 章](49_eval-first-principles-metrics-derivations.md)与[生态与选型工作台](../site/ecosystem.html#tab-sota)。真实人类录音的首次试听安排在[下一篇 `00a`](00a_acoustics-intuition.md)，先建立采样与频谱直觉再配音频逐段盲听。

---

<a name="sec-2"></a>

## 2. 全书 `12 卷 / 70 篇主文` 地图与四层半衰期隔离

开始阅读前，先核对自己的起点。阅读导引卷（Vol.0）只需要两项基础准备：**高中数学常识**（看懂对数、幂次和简单矩阵乘法）以及**基础 Python 语法**（会运行脚本、读懂列表和数组索引）。不需要提前学过数字信号处理、复变函数或深度学习框架，也不需要本地配有独立显卡。

为了彻底消除“先用后定义”的认知跳跃，v4.0 全书采用严格无环的 **`12 卷 / 70 篇主文`** 递进架构（包括 `Vol.0` 导引卷 4 篇、`Vol.1`–`Vol.8` 共 63 篇编号主章、`Vol.10` 共 3 篇技术附录，以及 `Vol.9`–`Vol.10` 独立纯题解与系统设计大题、`Vol.11` 跨模型源码手册与实战营）。下方依赖图展示了各卷之间的知识接力关系：

```mermaid
flowchart TD
    V0["Vol.0 导引卷 (00-00c): 声音物理、零GPU原型与LLM接口直觉"]
    V1["Vol.1 感知底座 (Ch01-Ch09): 前端门控、神经桥梁、四代Codec与SSL/CLAP"]
    V2["Vol.2 核心感知 (Ch10-Ch17): 流式与旗舰ASR、同传、多说话人、音乐与副语言"]
    V3["Vol.3 主干与旗舰 (Ch18-Ch26): 多码本主干、预训练/微调底座、21旗舰与长推理"]
    V4["Vol.4 对齐与安全 (Ch27-Ch33): 在线音频强化学习四章、可解释性与安全水印"]
    V5["Vol.5 实时交互工程 (Ch34-Ch43): 流式Talker、全双工六章、流式Serving与Voice Agent"]
    V6["Vol.6 语料百科 (Ch44-Ch48): 全量语料库清洗漏斗与工业标注原件"]
    V7["Vol.7 评测宪法 (Ch49-Ch55): 评测四红线、反捷径审计与12赛道全量Benchmark"]
    V8["Vol.8 选修专论 (Ch56-Ch63): 声学生成、音乐分离、空间具身与科学声学"]
    V9["Vol.9-10 题解与附录: 独立纯题解上下册、系统设计大题与附录A/B/C"]
    V11["Vol.11 机房手册与实战营: HB-00至HB-07源码精读、配置标本与实战营"]

    V0 --> V1
    V1 --> V2
    V1 --> V3
    V2 --> V3
    V3 --> V4
    V1 --> V5
    V3 --> V5
    V4 --> V5
    V5 --> V6
    V6 --> V7
    V4 --> V8
    V5 --> V8
    V7 --> V9
    V5 --> V11
```

每篇核心概念都遵循“先定义底座、再讲上层模型”的顺序：把神经网络基石、离散量化与四代编解码前置到卷一，把数据清洗、预训练与监督微调前置到卷三旗舰剖析之前，把流式推理服务与异构量化前置到卷五语音智能体之前，确保读者沿主线推进时不会撞上未定义黑盒。下表列出全书 12 卷与 Layer-4 活体生态的精准入口：

| 全书分卷 | 覆盖范围与核心定位 | 现行仓库直达入口 | 首遍是否可跳 |
|---|---|---|---|
| **Vol.0 · 导引卷** | 4 篇导引（`00`～`00c`）：全书地图、声音物理与读写排坑、零 GPU 帧率原型与显存账、LLM 注意力台阶与 20 问 | [导读](00_overview.md) · [`00a`](00a_acoustics-intuition.md) · [`00b`](00b_first-listening-lab.md) · [`00c`](00c_roadmap-and-tracks.md) | 零基础必读；有音频基础可速过 `00a` |
| **Vol.1 · 声学前端、神经 Codec 与通用表征** | `Ch01`～`Ch09`（9 章）：问题定义、封装与时钟同步、前端降噪与回声消除、唤醒与端点检测、神经网络桥与连续编码器、四代神经编解码与连续声学自编码、自监督表征与通用声景 | [Ch01](01_problem-definition.md) · [Ch02](02_audio-io-physics-classical-features.md) · [Ch03](03_front-end-enhancement-aec.md) · [Ch04](04_front-end-kws-vad-eou.md) · [Ch05](05_neural-bridge-continuous-encoders.md) · [Ch06](06_discrete-quantization-neural-codecs-part1.md) · [Ch07](07_four-gen-codecs-and-audio-vae.md) · [Ch08](08_ssl-jepa-sylber-unified-encoders.md) · [Ch09](09_general-audio-sed-clap.md) | 必读主干；有文本大模型基础可走 Ch05 快道 |
| **Vol.2 · 流式 ASR、同传、多说话人与副语言** | `Ch10`～`Ch17`（8 章）：流式与旗舰识别、强制对齐与热词、同声传译与配音、声纹日志、鸡尾酒会分离与唇读、音乐理解、副语言情感与反讽 | [Ch10](10_streaming-asr-core-algorithms.md) · [Ch11](11_flagship-asr-architectures.md) · [Ch12](12_forced-alignment-hotwords-post-asr.md) · [Ch13](13_simultaneous-st-s2st-dubbing.md) · [Ch14](14_speaker-verification-diarization-mtasr.md) · [Ch15](15_cocktail-party-bss-pse-avtse-avsr.md) · [Ch16](16_music-mir-and-music-understanding-lms.md) · [Ch17](17_paralinguistics-emotion-sarcasm-asg.md) | 音乐与同传可按业务方向选读 |
| **Vol.3 · 全模态主干机制、预训练/微调与 21 旗舰** | `Ch18`～`Ch26`（9 章）：多码本与三维位置编码、稀疏专家与线性混合主干、百万小时预训练、监督微调与防语音税、四章 21 旗舰演化链、声学推理与长记忆 | [Ch18](18_omni-backbone-multicodebook-tmrope.md) · [Ch19](19_omni-backbone-moe-linear-deltanet.md) · [Ch20](20_data-pipelines-scaling-omni-pretraining.md) · [Ch21](21_multimodal-sft-antiforget-offline-pref.md) · [Ch22](22_omni-thinker-flagships-continuous-zero-forget.md) · [Ch23](23_omni-thinker-flagships-vq-patch-dualpath.md) · [Ch24](24_omni-thinker-flagships-dualbrain-moe-gdn.md) · [Ch25](25_omni-thinker-flagships-edge-selection.md) · [Ch26](26_acoustic-reasoning-tools-long-memory.md) | 必读主干；纯应用接入可先看 Ch22–Ch25 选型 |
| **Vol.4 · 在线音频强化学习、可解释性与安全水印** | `Ch27`～`Ch33`（7 章）：在线音频强化学习四章全栈、机械可解释性与安全转向、音频攻防纵深护栏、深伪鉴伪、局部篡改定位与三代深度水印 | [Ch27](27_audio-online-rl-optimizers-engines.md) · [Ch28](28_audio-online-rl-grounding-mgrd-selfsup.md) · [Ch29](29_audio-online-rl-agents-duplex-rubrics.md) · [Ch30](30_audio-online-rl-generation-diffro-flow.md) · [Ch31](31_mechanistic-interp-audiosae-sarsteer.md) · [Ch32](32_audio-llm-safety-attacks-guardrails.md) · [Ch33](33_deepfake-tfl-anonymization-watermarks.md) | 仅调接口可跳训练章，建议通读 Ch32–Ch33 安全底线 |
| **Vol.5 · 流式发声、全双工、Serving 与 Voice Agent** | `Ch34`～`Ch43`（10 章）：可插拔流式发声与因果声码器、全双工工程地基两章、原生全双工四大架构四章、高并发流式推理、异构量化与端侧部署、端到端语音智能体（详见第 43 章） | [Ch34](34_pluggable-talker-text-frontend-vocoders.md) · [Ch35](35_full-duplex-16step-asrc-aec3.md) · [Ch36](36_full-duplex-webrtc-neteq-vap-control.md) · [Ch37](37_full-duplex-parallel-dualstream-moshi.md) · [Ch38](38_full-duplex-tdm-flatten-continuous.md) · [Ch39](39_full-duplex-bypass-dualres-ssm.md) · [Ch40](40_full-duplex-action-selflisten-synthesis.md) · [Ch41](41_streaming-serving-epd-cache-specdecode.md) · [Ch42](42_hetero-quantization-distill-edge-chains.md) · [Ch43](43_voice-agents-pda-speechrag-tco.md) | 离线音频分析读者可按需略过全双工专章 |
| **Vol.6 · 全量语料库与工业标注原件百科** | `Ch44`～`Ch48`（5 章）：双轨清洗漏斗、多语与方言、远场会议与声纹、发声与全双工指令、通用声景音乐与安全异常语料百科 | [Ch44](44_corpora-multilingual-asr-translation.md) · [Ch45](45_corpora-chinese-dialects-codeswitch-clinical.md) · [Ch46](46_corpora-frontend-meeting-speaker-avsr.md) · [Ch47](47_corpora-tts-paralinguistics-fullduplex.md) · [Ch48](48_corpora-soundscape-music-spatial-safety.md) | 数据选型百科，按任务检索查阅 |
| **Vol.7 · 评测宪法与全量 Benchmark 百科** | `Ch49`～`Ch55`（7 章）：评测四红线与八要素推导、反捷径防污染红队协议、12 赛道全量基准百科与“一音多维”难例解剖 | [Ch49](49_eval-first-principles-metrics-derivations.md) · [Ch50](50_eval-anti-shortcuts-contamination-judges.md) · [Ch51](51_benchmarks-tracks-1-2-asr-meeting-speaker.md) · [Ch52](52_benchmarks-tracks-3-4-sed-music-paraling.md) · [Ch53](53_benchmarks-tracks-5-6-reasoning-long-omni.md) · [Ch54](54_benchmarks-tracks-7-8-dialogue-agent-duplex.md) · [Ch55](55_benchmarks-tracks-9-12-gen-safety-hardcases.md) | 建议全员精读 Ch49–Ch50，榜单按赛道查阅 |
| **Vol.8 · 选修专论：生成、分离、空间与科学声学** | `Ch56`～`Ch63`（8 章）：流式与流匹配语音合成、连续潜空间与扩散语言模型、音乐拟音与提示分离、空间阵列与助听器、数字人与具身急停、临床与科学声学 | [Ch56](56_elective-ar-hybrid-codec-tts.md) · [Ch57](57_elective-otcfm-flow-distill-editing.md) · [Ch58](58_elective-continuous-ar-discrete-diffusion-lm.md) · [Ch59](59_elective-broadband-sfx-longform-music.md) · [Ch60](60_elective-mss-v2a-foley-javg-samaudio.md) · [Ch61](61_elective-spatial-arrays-gense-hrtf-foa.md) · [Ch62](62_elective-avatars-gui-embodied-audiovla.md) · [Ch63](63_clinical-neuro-scientific-acoustics.md) | 全卷为选修专论，首遍可直接跳过 |
| **Vol.9 · 独立纯题解（上）** | 覆盖导引卷及卷一至卷四（`Ch01`～`Ch33`）全部零 GPU 纸笔推导与数值校验独立题解 | [题解总目](../exercises/README.md) | 配合主章随练随查，不必通读 |
| **Vol.10 · 独立纯题解（下）、大题与三篇附录** | 覆盖卷五至卷八题解、系统设计大题与附录 A（全局符号与张量轴序）、附录 B（全栈排障树）、附录 C（高阶定理证明） | [附录 A](64_appendix-symbols-math.md) · [附录 B](65_appendix-triage-playbook.md) · [附录 C](66_appendix-proofs-derivation.md) · [系统设计大题](../exercises/capstones.md#cap-01) | 案头参考工具卷，随时检索 |
| **Vol.11 · 跨模型源码手册、配置标本与实战营** | 8 篇源码精读手册（`HB-00`–`HB-07`）、HF Config 配置标本解析、单卡/多卡复现命令与零 GPU 实战营 | [HB-00](../codes/chapters/ch00/research/README.md) · [HB-01](../codes/chapters/ch00/research/01_codecs_and_tokenizers.md#sec-1) · [HB-04](../codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md#sec-1) · [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-0) · [实战营](../workshops/README.md) | 工程复现与落地时按模块精读 |

### 四层半衰期架构隔离

技术教材最怕“半衰期十年的数学原理”与“半衰期三个月的云端接口价目”混写在一起。本书把全部资产按知识半衰期严格隔离为四层，避免主干正文因外部 API 调价或仓库改名而过时：

| 架构层级 | 知识半衰期 | 承载内容与仓库路径 | 更新与阅读原则 |
|---|---|---|---|
| **Layer-1 · 原理主干与题解附录** | 5～10 年 | `Vol.0`–`Vol.10`（`chapters/`、`exercises/`）——物理直觉、无跳步数学推导、纯 NumPy 算例与评测红线 | 印刷分卷核心，避免混入云端价目或易变命令行样板 |
| **Layer-2 · 源码手册与实战营** | 1～3 年 | `Vol.11`（`codes/chapters/ch00/research/` `HB-00`–`HB-07`、`workshops/`、`codes/recipes/`）——源码逐行走读、多卡配方与端到端实战营 | 面向工程复现与机房落地的离线工具手册 |
| **Layer-3 · 锁表、标本与守卫底座** | 按版本锁定 | `SOURCES.lock.json`、`schema/*.json`、`assets/configs/specimens/`、`assets/annotations/specimens/`、`scripts/audit_*.py` | 保证引用、计数、真实音频血统与算术闭合可自动核验 |
| **Layer-4 · 活体生态看板** | 季度滚动 | [`ecosystem/`](../ecosystem/README.md)（`pricing-and-tco.md`、`quarterly-selection.md`、`sunset-calendar.md`） | 仅在线与仓库维护，不编入印刷分卷，立项选型前现查 |

---

<a name="sec-3"></a>

## 3. 三条分流学习路线与明确可跳过范围

不要试图按页码顺序从头啃完十二卷再动手。按你的真实目标，从下方三条路径中选定一条直达终点，路径之外的卷宗首遍放心跳过；正文标有进阶标记的小节与[附录 C](66_appendix-proofs-derivation.md)均可按需延后。

![图143 全书学习轨道与按需阶梯地图](../figures/fig143_concept_quickstart_tracks_map.png)

### 路线一（Track 1）：零基础与跨行入门路线（目标：4 周贯通全栈直觉并做出可听原型）

前 4 小时严格按顺序读完 **Vol.0 全部 4 篇**（`00_overview` → [`00a`](00a_acoustics-intuition.md) 声音物理与排坑 → [`00b`](00b_first-listening-lab.md) 零 GPU 原型与显存账 → [`00c`](00c_roadmap-and-tracks.md) 注意力台阶与 20 问）。随后主攻 **Vol.1**（[第 1～7 章](01_problem-definition.md)声学前端、神经网络桥与编解码底座）、**Vol.2**（[第 10～11 章](10_streaming-asr-core-algorithms.md)识别与[第 17 章](17_paralinguistics-emotion-sarcasm-asg.md)副语言）、**Vol.3**（[第 18～22 章](18_omni-backbone-multicodebook-tmrope.md)主干、微调与连续路线）、**Vol.5**（[第 34～37 章](34_pluggable-talker-text-frontend-vocoders.md)流式发声与双工、[第 43 章](43_voice-agents-pda-speechrag-tco.md)语音智能体）及 **Vol.7**（[第 49 章](49_eval-first-principles-metrics-derivations.md)四条评测红线），并在 **Vol.11** 跑通零 GPU 实战营。**可跳过**：**Vol.4** 在线强化学习深水区、**Vol.6** 语料百科明细、**Vol.8** 选修专论与[附录 C](66_appendix-proofs-derivation.md)。

### 路线二（Track 2）：算法研究与模型训推路线（目标：2～4 周补齐语音与全模态科研全栈）

用 1 小时速览 **Vol.0** [`00b`](00b_first-listening-lab.md) 显存估算式与 [`00c`](00c_roadmap-and-tracks.md) 序列长度悬崖；接着借助各章快速通道略过通用文本基础，系统精读 **Vol.1** 全九章（[第 1～9 章](01_problem-definition.md)前端门控、四代神经编解码、自监督表征与通用声景）、**Vol.2**（[第 10～17 章](10_streaming-asr-core-algorithms.md)）、**Vol.3** 全九章（[第 18～26 章](18_omni-backbone-multicodebook-tmrope.md)主干机制、双轨数据、预训练/微调与 21 旗舰演化链）、**Vol.4** 全七章（[第 27～33 章](27_audio-online-rl-optimizers-engines.md)在线音频强化学习、机械可解释性与安全水印）及 **Vol.6–Vol.7** 语料与基准百科，再按研究方向深潜 **Vol.8** 选修专论与 **Vol.11** 源码精读手册。**可跳过**：`00a` 基础读取代码、`00b` 环境安装步骤与暂不涉及方向的单章选修。

### 路线三（Track 3）：实时语音系统与 Voice Agent 工程路线（目标：2～3 周定型低延迟线上架构）

速览 **Vol.0** 本篇与 [`00b`](00b_first-listening-lab.md) 显存边界、[`00c`](00c_roadmap-and-tracks.md) 三把核心度量尺；随后聚焦 **Vol.1** 前端与编解码（[第 1～4 章](01_problem-definition.md)与[第 6～7 章](06_discrete-quantization-neural-codecs-part1.md)）、**Vol.2** 生产级识别与分离（[第 10～12 章](10_streaming-asr-core-algorithms.md)与[第 14～15 章](14_speaker-verification-diarization-mtasr.md)）、**Vol.3** 旗舰选型（[第 24～25 章](24_omni-thinker-flagships-dualbrain-moe-gdn.md)）、**全卷精读 Vol.5**（[第 34～43 章](34_pluggable-talker-text-frontend-vocoders.md)流式发声、全双工地基与架构、高并发流式推理、异构量化与端到端语音智能体）以及 **Vol.4** 安全合规底线（[第 32～33 章](32_audio-llm-safety-attacks-guardrails.md)），上线前对照 **Vol.7** [第 49～50 章](49_eval-first-principles-metrics-derivations.md)与 **Layer-4** [`pricing-and-tco.md`](../ecosystem/pricing-and-tco.md)、[`sunset-calendar.md`](../ecosystem/sunset-calendar.md)核算成本与生命周期。**可跳过**：**Vol.4** 强化学习推导、**Vol.8** 选修专论与[附录 C](66_appendix-proofs-derivation.md)。

<a id="omni-mini-14d"></a>

> **两周紧凑贯通指针（Omni-Mini 动手路线）**：如果只有 14 天冲刺时间，可沿全书核心动手站串联 6 站独立脚本 `codes/omni_mini/`——依次贯通 **Vol.0**（`00a` 音频体检、`00b` 帧率原型与 `toy 01`）、**Vol.1**（[第 1～3 章](01_problem-definition.md)前端、[第 5～6 章](05_neural-bridge-continuous-encoders.md)编码与量化）、**Vol.2**（[第 10 章](10_streaming-asr-core-algorithms.md)流式解码与[第 17 章](17_paralinguistics-emotion-sarcasm-asg.md)反讽）、**Vol.3**（[第 18 章](18_omni-backbone-multicodebook-tmrope.md)主干与[第 21 章](21_multimodal-sft-antiforget-offline-pref.md)微调）、**Vol.5**（[第 34～35 章](34_pluggable-talker-text-frontend-vocoders.md)发声与双工、[第 41 章](41_streaming-serving-epd-cache-specdecode.md)流式推理）以及 **Vol.7**（[第 49 章](49_eval-first-principles-metrics-derivations.md)评测签收），直通 **Vol.11** 实战营。

---

<a name="sec-4"></a>
<a name="sec-5"></a>

## 4. 双入口动手说明、实证准则与导引卷通关清单

为了让每一位读者都能在 5 分钟内见到反馈，本书同时提供**零安装离线浏览器入口**与**本地纯 NumPy 命令行入口**，二者互为镜像，可以随时切换。

### 入口 A：零安装离线浏览器工作台（适合先听先看）

如果暂时不想配置 Python 环境，在仓库根目录启动本地 HTTP 206 预览服务，即可流畅拖动所有长音频进度条并运行全部离线交互工具：

```bash
.venv/bin/python scripts/serve_site.py
# 启动后浏览器访问 http://127.0.0.1:8877/site/index.html
```

新手最适合先点开四处：首页 [4 组精选失效对照](../site/index.html#course-play)用于听辨常见声音故障，[Sim-01 采样与窗长模拟器](../assets/readme/lab/sim01_math_sampling_stft_rope.html)用于观察高频混叠折返，[Lab 1 编解码模拟器](../assets/readme/lab/lab01_mel_rvq_codec.html)用于拖动压缩层数听音质变化，以及 [Lab 4 全双工打断模拟器](../assets/readme/lab/lab04_duplex_latency_bargein.html)用于对比 `1,150 ms`（P95 级联）与 `320 ms`（原生全双工）的接话节奏差。

### 入口 B：本地纯 NumPy 统一命令行（适合动手改参）

按[`00b` 环境上手](00b_first-listening-lab.md)配好轻量 `.venv` 后，所有环境体检、可听微玩具、章节练习与实战营测试均由统一入口 [`scripts/omni_lab.py`](../scripts/omni_lab.py) 调度（Windows PowerShell 将 `.venv/bin/python` 替换为 `.\.venv\Scripts\python.exe`）：

```bash
.venv/bin/python scripts/omni_lab.py doctor           # 10 秒核验环境、真声母源与微玩具
.venv/bin/python scripts/omni_lab.py toy 01 --break   # 听混叠怪音与时频窗长糊化
.venv/bin/python scripts/omni_lab.py toy 13 --break   # 听反讽语调如何突破纯文本盲区
.venv/bin/python scripts/omni_lab.py workshop smoke   # 运行全套零 GPU 实战营冒烟测试
.venv/bin/python scripts/omni_lab.py list             # 查看全书章节与实验入口映射
```

<a id="audio-assets"></a>

> **实证与听力保护准则**：全书随仓试听资产严格使用真实公开人声、实采环境声与可验证信号对照，所有同组对比均采用共享导出增益（拒绝逐段单独拉满峰值制造假象），详细清单见 [`HB-05`](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md#sec-3)。点击任何音频播放前请先调低音量：硬削波、高频混叠与粗量化噪点的主观响度明显高于普通人声；双声道全双工样本建议佩戴耳机分辨左右声道。

### 导引卷 4 小时通关起手清单

- [ ] **第 1 小时**：读完本篇选定分流路线，明确级联 P50（`785 ms`）与 P95（`1,150 ms`）口径区别。
- [ ] **第 2 小时**：读[`00a` 声音物理与排坑](00a_acoustics-intuition.md)，试听 6 段真实声学对照，掌握唯一 `wave.open()` 体检代码、语谱图四枚指纹与 6 类新手排坑表。
- [ ] **第 3 小时**：读[`00b` 零 GPU 环境与显存直觉账](00b_first-listening-lab.md)，3 分钟配好 `.venv`，跑通 `doctor`、`toy 01`、`workshop smoke` 与 40 行帧率压缩原型，算清 `Qwen2.5-7B` 与 `Llama-3-8B` 显存账。
- [ ] **第 4 小时**：读[`00c` 注意力最小台阶与 20 问](00c_roadmap-and-tracks.md)，听辨中文反讽真声，手算 `2×3` 因果注意力三步例，掌握核心度量尺与 `Q1–Q20` v4.0 总索引。

现在翻到[下一篇 `00a`（声音物理、音频读写规范、语谱图判读与六类入门排坑）](00a_acoustics-intuition.md)，先让耳朵和眼睛建立扎实的声音直觉。

---

> 下一篇：[声音物理、音频读写规范、语谱图判读与六类入门排坑](00a_acoustics-intuition.md) ｜ [零 GPU 实验环境、首个声学原型与硬件显存直觉账](00b_first-listening-lab.md) ｜ [音频进入大语言模型的直觉、注意力最小台阶与核心度量 20 问](00c_roadmap-and-tracks.md)
