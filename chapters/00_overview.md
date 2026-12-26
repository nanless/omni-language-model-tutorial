# 全模态与语音语言模型教程 · 导读与导航

🌐 **简体中文** ｜ [English](../chapters_en/00_overview.md)

对着手机轻声说一句“帮我查一下明天的航班”，屏幕尚未亮起，语音助手已经听出你的犹豫停顿，在不到半秒内开口回应。在更复杂的场景里，它还要同时看见摄像头画面、分辨厨房里的水壶鸣叫、听出焦急或反讽语气，并在你临时插话改口时立刻收声。本书从最基础的一维声波采样出发，按零先用后定义的物理因果顺序，讲清语音、通用音频与全模态语言模型的数学原理、训练与强化学习方法，以及实时语音智能体的系统工程。

> **前置与阅读指引**（信息截止日期：2026-12-25）：
>
> - **零 GPU 也能学透全书**：全书正文、36 套纯 NumPy 代码核、338 道练习与 14 枚交互工具全部只需普通 CPU 笔记本即可运行，不强求显卡，也不必提前下载大模型权重。
> - **先听反例、拉滑块，再看文字**：每个关键机制都配有“好坏同增益对比音频”与免安装浏览器滑块——先体验[实验室 1（压缩码率与失真）](../assets/readme/lab/lab01_mel_rvq_codec.html)与[实验室 4（全双工打断与延迟）](../assets/readme/lab/lab04_duplex_latency_bargein.html)（全部 14 枚见[交互工具总索引](../assets/readme/lab/README.md)），再花 15 分钟跑通[入门前哨](00a_quickstart.md)的第一个纯 NumPy 实验。
> - **公式按“直觉 → 符号 → 手算”展开**：全书每一条编号公式都先讲生活或物理直觉，再逐一解释每个符号和单位，随后给出极小数字手算例并标明失效边界；卡壳时先看配图与手算，再回头读式子。
> - **三大常用工具入口**：随查随用的[互动白话词典（glossary.html）](../site/glossary.html)（含源码版[151 词双语术语表](../docs/glossary.md)）；[全景生态与三轨成本看板（ecosystem.html）](../site/ecosystem.html)（模型许可体检、前沿基准与计费）；以及统一实验命令 `python3 scripts/omni_lab.py list`。
>
> <details>
> <summary>展开查看：全仓资产与规格清单（26 篇主文档、8 篇手册、488 处编号公式与 139 段随仓 WAV）</summary>
>
> 本书截至 2026-12-25 完整包含：**26 篇主文档**、**8 篇源码手册**、**268 个锁定上游开源仓**、**36 套纯 NumPy 内核**、**338 道练习**、**485 组标准编号公式**（另含第 15 章 3 组并列式号块，共 488 处真实 `\tag` 显示式）、**39 对章节教学 SVG + 169 张双语插图**、**18 段真实音频母源 + 9 段独立 LibriVox 切片 + 112 段确定性对照 WAV**，以及 **14 枚离线交互工具**（6 个综合实验室 + 8 枚章节微模拟器），全部支持普通 CPU 笔记本零 GPU 运行。生态看板涵盖 268 仓许可体检、7 组同口径前沿基准（SOTA，当前公开最优水平）矩阵与停服/三轨计费；模型接口状态、实验版本与实测日期分列标注，引用榜单或核算成本前请核对数据划分与输入条件。
>
> </details>

![全书知识接力全景图：从 16 kHz 声波到实时全双工 Voice Agent](../figures/svg/svg_overview_roadmap.svg)

读上方知识接力全景图时，按三个问题快速建立坐标：

- **看哪条线**：从左到右按实线箭头看直接前置依赖，虚线箭头表示按需联动；底部的青色提示条概括了 Track A（周末速览与工程选型）、Track B（零基础核心主线）、Track C（DSP / LLM 精准直通）与 Track D（前沿深研与全栈复现）四条典型路径，完整章节范围以[第 3 节](#sec-3)选轨表为准。
- **分层是什么**：顶栏五色图例区分五类主题（信号与表征、编解码与主干、理解与前沿、实时与部署、对齐与安全门禁），四列按物理因果依次推进；12 张章节卡片右下角的徽章分别标明数学关卡（`关卡 1A / 1B`、`关卡 2a`、`关卡 2b`、`关卡 3 扩展`）或章节主题定位（如 `入口导航`、`50 → 12.5 Hz`、`核心骨架`、`理解 + 生成`、`实时工程`、`对齐优化`、`低延迟上线`、`上线门禁`）。
- **帮你解决什么选课问题**：确认自己关心哪一列即可按轨切入——走 **Track A** 做语音智能体落地与选型时，按 `00a` → 第 0 章关卡 1A 直觉 → 第 1、9～10、`11.2`、`14.2～14.3`、15 章推进；做编解码或主干研发时沿 **Track B**（第 0～16 章）或 **Track C**（`2～4 周` 精准直通）推进，无需一开始硬啃前沿专题。

---

<a name="sec-1"></a>

## 1. 这是一份什么样的教程：三大底层矛盾与延迟口径

传统语音助手把“语音识别（ASR）→ 文本大模型（LLM）→ 语音合成（TTS）”三段串联，交互节奏像拿对讲机对话：你说完停住，系统听写、思考再念出来，既把语气、笑声、停顿和环境声压成纯文字，也叠加出超过一秒的串行等待。现代语音、音频与全模态语言模型的核心任务，是打通连续声波与离散语义推理之间的三道鸿沟。下方图 0 由仓库零 GPU 入门脚本按固定种子算得，把这三组底层矛盾画在同一画布上：

![图0 模态速率鸿沟、RVQ 比特率失真与全双工延迟对比](../figures/fig00_omni_overview.png)

从左到右读图 0，先抓三栏各自的生活画面，再核对刻度与拐点：

- **（a）声音比文字“长” 6,000 倍**：说话 1 秒钟，汉字大概只有 4 个（约 4 tok/s），但麦克风 1 秒钟要记下 24,000 个声压数字（24 kHz 原始波形 `PCM`）——好比一句话写下来只要 4 个字，原始录音却是一本 24,000 页的厚账簿。图中横轴每大格代表 10 倍差距，自上而下依次压薄这本账簿：按人耳听觉压成时频图（`Log-Mel`）降到 100 帧/秒（100 Hz）；经过预训练语音编码器（`SSL`）降到 50 帧/秒；再用神经编解码器（`Codec`）压成离散编号后降到 12.5 帧/秒（12.5 Hz），依然约是文字速度的三倍。把声音压短、压清，就是第 2～3 章的核心任务。
- **（b）压缩层数越叠越不划算**：给声音分层压缩，就像画速写——第 1 笔勾出大轮廓最值钱，第 2 笔补阴影提升明显，越往后细抠毛孔越费功夫、肉眼差别却越来越小。图中用四层残差量化（`RVQ`）压一段 2.56 秒的合成语音，帧率 25 Hz、每层 4 个候选编号（`K=4`，每个编号占 `log2(4) = 2` 比特），每多 1 层增加 `25 Hz × 1 × 2 = 50 bps` 码率；纵轴信噪比（`SNR`，单位 `dB`）越高越接近原音。只用 1 层（`Q=1`，50 bps）仅 3.35 dB；升到 2 层（`Q=2`，100 bps）猛涨 +2.97 dB 达到 6.32 dB；3 层（`Q=3`，150 bps）到 7.98 dB；4 层（`Q=4`，200 bps）只多涨 +1.45 dB（达 9.43 dB），收益明显收窄。
- **（c）从“对讲机冷场”到“打电话接话”**：真人面对面聊天，说完到接话的自然停顿只有约 `200 ms`（图中虚线）。传统串行助手像拿对讲机，五件事只能排着队干：等安静确认说完（`VAD/EOT`，300 ms）→ 转成文字（`ASR`，200 ms）→ 大模型吐出第一个字（`TTFT`，350 ms）→ 念出第一口声音（`TTS`，220 ms）→ 网络传输缓冲（80 ms），总计 `1,150 ms`（自然停顿的 5.75 倍）。原生端到端全双工语音对话（`S2S`）去掉文字中转，边听边算、直接出声，把总延迟压到 `320 ms`（快 3.59 倍），已经贴近真人接话节奏。

> **失效边界**：图 0 曲线基于受控合成元音，仅用于隔离码率与误差关系；真实模型榜单与实测条件见[第 15 章](15_evaluation-benchmarks-selection.md)、[HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)和[全景生态看板](../site/ecosystem.html)，不宜直接替代真实选型。

全书端到端语音往返延迟（V2V）统一采用下表三档口径，P95（95% 的请求都能落在此耗时以内）长尾分析见[第 10 章](10_voice-agent-engineering.md#sec-10-1)与[附录 B](22_appendix-guide.md#sec-22-3)。图 0(c) 的 `1,150 ms` 比第 10 章串行分段中位数之和 `785 ms` 高 `365 ms`，因前者计入保守静音等待及网络/排队长尾预算，后者为单段中位数直接相加：

| 延迟档位 | 代表总延迟 | 直观体感与系统特征 | 主要引用章节 |
|---|---|---|---|
| **传统未优化级联** | `1,150 ms`（含网络/排队长尾预算；串行分段中位数之和 `785 ms`，相差 `365 ms`） | 类似对讲机：保守静音等待叠加串行转写与合成，停顿感明显 | 图 0、`00a`、第 1、10 章 |
| **优化投机级联** | `370～410 ms` | 借助语义端点预测、大模型抢跑生成与子句流式合成明显提速 | 第 1 章、第 10 章 |
| **原生全双工 S2S（端到端语音到语音）** | 机内 `240 ms`，含 `80 ms` 网络缓冲后 `320 ms` | 类似打电话：音频直进直出、因果双流边听边说，逼近人类约 `200 ms` 节拍 | 图 0、`00a`、第 1、9～10 章 |

---

<a name="sec-2"></a>

## 2. 全书 26 篇主文档、8 篇实战手册与工具体系

全书分两层：**26 篇主文档**聚焦原理、零跳步推导、手算例与失效边界，章号即零基础顺读顺序；**8 篇实战手册（`HB-00`–`HB-07`）**承载多卡 GPU 训练配方与工程落地，配套 36 套纯 NumPy 内核（58 个源码文件）与 18 段真实音频母源 + 9 段独立 LibriVox 切片 + 112 段确定性对照 WAV。

| 阶段与篇号 | 文档与前置要求 | 配图（169 编号图 + 39 SVG） | 读完能解决什么问题 |
|---|---|---|---|
| 阶段 0 · 导读 | [`00_overview.md`](00_overview.md)（无前置） | 2 张编号图 + 1 张教学 SVG | 看懂语音大模型最难的三道坎、选好学习路线并找到词典与实验入口 |
| 阶段 0 · 前哨 | [`00a_quickstart.md`](00a_quickstart.md)（无前置） | 1 张编号图 + 1 张教学 SVG | 15 分钟配好零 GPU 环境，亲耳听出声音怎么变糊变卡，跑通第一个实验 |
| 阶段 0 · 第 0 章 | [`00_math-foundations.md`](00_math-foundations.md)（线性通关） | 8 张编号图 + 3 张教学 SVG | 零基础补齐声音采样、分贝、概率、频谱、卷积与注意力的入门数学尺子 |
| 阶段 0 · 第 1 章 | [`01_problem-definition.md`](01_problem-definition.md)（关卡 1A） | 5 张编号图 + 1 张教学 SVG | 分清五类语音系统，算清 6,000 倍长度差、六种主流架构与“一开口就变笨”的原因 |
| 阶段 1 · 第 2 章 | [`02_acoustic-frontends-ssl.md`](02_acoustic-frontends-ssl.md)（关卡 1B） | 8 张编号图 + 1 张教学 SVG | 看懂麦克风波形怎样压缩成特征向量送进大模型，以及语音/音乐编码器怎么选 |
| 阶段 1 · 第 3 章 | [`03_neural-codecs-tokenizers.md`](03_neural-codecs-tokenizers.md)（关卡 2a） | 11 张编号图 + 2 张教学 SVG | 把声音压成整数编号再无咔哒声还原，解决码本用不满、四声变平与分块爆音 |
| 阶段 2 · 第 4 章 | [`04_asr-translation-speaker.md`](04_asr-translation-speaker.md)（关卡 2b） | 10 张编号图 + 2 张教学 SVG | 让模型把话说准成字：搞懂语音听写、中文数字标点规整、同声传译与多人分声 |
| 阶段 2 · 第 5 章 | [`05_tts-speech-generation.md`](05_tts-speech-generation.md)（关卡 2b） | 10 张编号图 + 2 张教学 SVG | 让模型自然开口说话：搞懂声音平滑生成、清晰度调节与给几秒录音克隆音色 |
| 阶段 2 · 第 6 章 | [`06_multistream-omni-architectures.md`](06_multistream-omni-architectures.md)（关卡 2b） | 10 张编号图 + 2 张教学 SVG | 让同一个大脑同时看画面、听声音、开口答，并用 40 ms / 80 ms 时钟把音画对齐 |
| 阶段 2 · 第 7 章 | [`07_audio-understanding-reasoning.md`](07_audio-understanding-reasoning.md)（关卡 2b） | 9 张编号图 + 1 张教学 SVG | 听出反讽、停顿和言外之意，避免模型“脑补没听过的声音”与长链推理变差 |
| 阶段 2 · 第 8 章 | [`08_music-sfx-av-generation.md`](08_music-sfx-av-generation.md)（关卡 2b） | 8 张编号图 + 2 张教学 SVG | 生成节拍不跑偏的整首音乐、画声同步的视频配音，以及按一句话提取目标声源 |
| 阶段 3 · 第 9 章 | [`09_full-duplex-dialogue.md`](09_full-duplex-dialogue.md)（关卡 2b） | 10 张编号图 + 2 张教学 SVG | 造出像打电话一样边听边说的对话机，分清轻声附和“嗯”与真正插话改口 |
| 阶段 3 · 第 10 章 | [`10_voice-agent-engineering.md`](10_voice-agent-engineering.md)（关卡 1A+2b） | 8 张编号图 + 1 张教学 SVG | 上线实时通话语音智能体：打断后精确回滚记忆、排查蓝牙变闷并核算单分钟成本 |
| 阶段 4 · 第 11 章 | [`11_data-engineering-and-multimodal-pretraining.md`](11_data-engineering-and-multimodal-pretraining.md)（关卡 2b） | 6 张编号图 + 1 张教学 SVG | 把网上杂乱录音洗成干净训练集、核查数据许可，并用文本回放保住大模型智力 |
| 阶段 4 · 第 12 章 | [`12_multimodal-sft-and-preference.md`](12_multimodal-sft-and-preference.md)（关卡 2b） | 2 张编号图 + 1 张教学 SVG | 微调多模态模型而不忘掉原有推理能力，消除人类偏好训练里“越啰嗦分越高”的偏差 |
| 阶段 4 · 第 13 章 | [`13_audio-reinforcement-learning.md`](13_audio-reinforcement-learning.md)（关卡 2b+3） | 7 张编号图 + 2 张教学 SVG | 用强化学习打磨说话节奏、准确率与打断时机，防止模型为了刷高分变机械腔 |
| 阶段 5 · 第 14 章 | [`14_streaming-serving-edge.md`](14_streaming-serving-edge.md)（关卡 1B+2b+3） | 9 张编号图 + 1 张教学 SVG | 排查线上卡顿与显存瓶颈，学会加速生成与分层压缩参数，保护最怕粗糙量化的声码器 |
| 阶段 5 · 第 15 章 | [`15_evaluation-benchmarks-selection.md`](15_evaluation-benchmarks-selection.md)（关卡 1A+2b） | 7 张编号图 + 1 张教学 SVG | 识破有水分的评测榜单，结合同口径对比与四层开源许可审查做出靠谱商用选型 |
| 阶段 5 · 第 16 章 | [`16_safety-watermarking-privacy.md`](16_safety-watermarking-privacy.md)（关卡 2b+3） | 7 张编号图 + 2 张教学 SVG | 识破换声伪造与藏在声音里的恶意指令，用抗压缩水印与合规护栏守住上线底线 |
| 阶段 6 · 第 17 章 | [`17_continuous-and-diffusion-audio-lm.md`](17_continuous-and-diffusion-audio-lm.md)（关卡 3） | 6 张编号图 + 2 张教学 SVG | 前沿专题 Ⅰ：跳过离散编号、直接在连续声学空间或并行去噪里生成语音的新架构 |
| 阶段 6 · 第 18 章 | [`18_spatial-array-enhancement-bridge.md`](18_spatial-array-enhancement-bridge.md)（关卡 3） | 7 张编号图 + 1 张教学 SVG | 前沿专题 Ⅱ：辨别声音从哪个方向来、对接多麦克风阵列与开放式助听器 5 ms 延迟红线 |
| 阶段 6 · 第 19 章 | [`19_embodied-av-avatars-gui-agents.md`](19_embodied-av-avatars-gui-agents.md)（关卡 2b+3） | 5 张编号图 + 1 张教学 SVG | 前沿专题 Ⅲ：对准数字人口型、用语音操控手机电脑界面与机器人 50 ms 本地急停预算 |
| 阶段 6 · 第 20 章 | [`20_clinical-neuro-and-scientific-acoustics.md`](20_clinical-neuro-and-scientific-acoustics.md)（关卡 2b+3） | 5 张编号图 + 3 张教学 SVG | 前沿专题 Ⅳ（选修）：听懂口吃与病理语音、脑电解码说话以及动物叫声与工业异响 |
| 附录 A | [`21_appendix-symbols-math.md`](21_appendix-symbols-math.md)（查阅型） | 2 张编号图 | 随查随用的全书符号字典、不同代码仓的数据维度对照与 15 张防错核对卡 |
| 附录 B | [`22_appendix-guide.md`](22_appendix-guide.md)（查阅型） | 2 张编号图 | 线上遇到卡顿、爆音、听错时的六级排障树、12 张值班诊断卡与毕业实战验收清单 |
| 附录 C | [`23_appendix-advanced-math.md`](23_appendix-advanced-math.md)（关卡 3 证明型） | 4 张编号图 + 3 张教学 SVG | 留给深研读者的高阶数学证明箱：6 组零跳步推导与离线程序自检（`E23-01..06`） |

8 篇源码与实战手册汇总在 [HB-00 总索引](../codes/chapters/ch00/research/README.md)：编解码源码（`HB-01`）、主流模型推理（`HB-02`）、多卡训练与 RL 配方（`HB-03`）、流式 Serving 与 Voice Agent（`HB-04`）、338 题与 139 段随仓 WAV 总表（`HB-05`）、榜单快照与许可审计（`HB-06`），以及 [HB-07 端到端全双工 Voice Agent 与全模态微调毕业实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)；全部 268 个上游开源仓入口见[上游仓库索引](../codes/chapters/ch00/upstream/README.md)。

<details>
<summary>扩展阅读：贯穿全书的十条核心概念主线</summary>

1. **三阶速率压缩主线**：原始波形（16～48 kHz）→ 梅尔谱（100 Hz）→ 编码器/编解码器（50～12.5 Hz）→ 自然文本语义（约 4 tok/s），贯穿第 1、2、3、14 章。
2. **因果约束与流式延迟主线**：凡需“边说边播”就不能偷看未来帧，从第 0 章因果卷积、第 3 章 Hann OLA 与因果声码器，一路穿到第 4 章流式字幕、第 9 章全双工与第 18 章 5 ms 助听器延迟红线。
3. **模态鸿沟与“语音税”防遗忘主线**：直接把语音接入纯文本模型会拉低推理能力；第 1 章定义语音税，第 6 章用 Thinker–Talker 解耦隔离，第 11～13 章用文本回放与关键窗掩码守住文本智力。
4. **量化误差与失真权衡主线**：从第 0 章 PCM 位深，到第 3 章 RVQ/FSQ 码本深度与声调基频坍塌，再到第 14 章三子系统异构量化保护声码器，核清省下的比特牺牲了哪类听感。
5. **多模态时空对齐主线**：第 6 章对比展平、并行、Delay Pattern、RQ-Transformer 与 3D TMRoPE，第 8、19 章进一步延伸至音画同步与多时钟锁相。
6. **生成范式演化主线**：语音与音频生成沿“离散自回归 → OT-CFM 直线流匹配 → 少步蒸馏 → 无 Tokenizer 连续与离散扩散”演进，贯穿第 5、8、14、17 章。
7. **全双工时序与状态回滚主线**：前端 AEC 压回声 → 语义端点判说完 → DUAL 态放行附和词 → 真实插话 150 ms 收声并按已播毫秒裁剪历史，四环紧扣（第 9～10 章）。
8. **数据治理与奖励对齐主线**：第 11 章用清洗去重定下模型上限，第 12～13 章治理离线时长偏置、GRPO 零方差坍塌、DiffRO 低温梯度方差放大与单一字错率（WER）投机刷分。
9. **评测红线与工程经济主线**：任何指标先过四条评测红线与四层许可审查（第 15 章），再代入每分钟通话成本、显存带宽与盈亏平衡点检验能否落地（第 10、14 章）。
10. **物理世界与长尾人群边界主线**：第 16、18、19、20 章把模型拉回混响房间、对抗伪造、物理机器人、口吃病理与自然界声景，补全真实落地的边界条件。

</details>

---

<a name="sec-3"></a>

## 3. 选轨导航：零基础起步 3 步、四条路线与 14 天最小主线

> **零基础起步 3 步（不知道从哪开始，就按这三步走）**：
>
> 1. **先听 4 组失效反例（3 分钟，免装任何软件）**：调低音量打开首页 [4 组精选 A/B 失效对照](../site/index.html#course-cases) 与 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)，亲耳听出硬切爆音、普通话四声拉平、粗糙量化蜂鸣与级联冷场。
> 2. **跑通 15 分钟入门前哨**：按[入门前哨（`00a`）](00a_quickstart.md)装好轻量 `.venv`，在普通 CPU 笔记本上跑出第一段可播放的合成语音并亲手改 4 个参数。
> 3. **进第 0 章关卡 1A（零复数、零求导）**：先只读[第 0 章 §0.1](00_math-foundations.md#sec-0-1)的四节实数直觉，读完直接进入[第 1 章](01_problem-definition.md)；准备学第 2 章时再回头补关卡 1B。

如果你已有明确目标或技术背景，可从下方四条标准轨道与 14 天最小主线里对号入座。本节是全书唯一权威阅读路线基准，[附录 B §22.1](22_appendix-guide.md#sec-22-1) 与[入门前哨](00a_quickstart.md)直接回链本节。

下表把不同读者目标与四条标准轨道（**Track A–D**）统一在一张导航表里；正文中标有 `[★★]` 的小节表示进阶选读，首遍可直接跳过：

| 轨道与学习定位 | 适合人群 | 预计投入 | 核心必读范围 | 完成后能做什么 |
|---|---|---|---|---|
| **Track A · 周末速览与工程选型** | 产品架构师、技术负责人、工程选型者 | `6～8 小时` | `00a` → 第 0 章关卡 1A 直觉 → 第 1、9～10、`11.2`、`14.2～14.3`、15 章 | 区分六大范式，核算三档 V2V 延迟与每分钟成本，避开评测与许可陷阱 |
| **Track B · 零基础核心主线** | 零基础初学者、算法与语音系统工程师 | `约 6 周`（精简见下方 `14 天` 主线） | `00a` → 第 0～16 章（首遍跳过 `[★★]`、折叠证明、第 17～20 章与附录 C）→ `HB-07` | 零 GPU 贯通端到端原理并上线 WebRTC Voice Agent 与全模态微调 |
| **Track C · DSP / LLM 精准直通** | 有数字信号处理（DSP）或纯文本大模型（LLM）背景的工程师 | `2～4 周`（精准直通路线） | 跳过已熟入门，直攻第 3、5～6、9～14 章（DSP 补第 18 章，LLM 补第 1～2 章；第 4 章按需选读）→ `HB-07` | 快速填补声调坍塌、显存带宽墙、声码器量化或序列建模跨界盲区 |
| **Track D · 前沿深研与全栈复现** | 算法研究员、全栈技术主力 | `10～14 周` | Track B 全量 + `[★★]` 进阶节 + 高阶数学与四大专题（附录 C + 第 17～20 章）+ `HB-00`–`07` | 掌握高阶推导、四大前沿专题与多卡训练复现 |

<details>
<summary>展开查看：本书按需解锁的四关卡线性数学阶梯</summary>

- **关卡 1A（[第 0 章 §0.1](00_math-foundations.md#sec-0-1)）→ 解锁第 1 章**：仅用实数采样、分贝、点积与香农熵，零复数、零反向传播。
- **关卡 1B（[第 0 章 §0.2](00_math-foundations.md#sec-0-2)）→ 解锁第 2 章**：补齐复相量、STFT/梅尔谱、1D 卷积感受野、注意力与一维 RoPE。
- **关卡 2a / 2b（第 3～6 章主讲节就地推导，索引见[第 0 章 §0.3.1](00_math-foundations.md#sec-0-3-1)）→ 解锁第 3～16 章**：用时即推 VQ/RVQ/FSQ、CTC、一维 OT-CFM/CFG 与多流延迟模式，避免抢跑负担。
- **关卡 3（[附录 C](23_appendix-advanced-math.md)）→ 按需查阅**：强化学习方差证明、离散扩散 ELBO、FOA 球谐与海森量化独立归档，首遍直接跳过。

</details>

![图143 全书四条阅读轨道与四关卡线性数学阶梯地铁图](../figures/fig143_concept_quickstart_tracks_map.png)

按三步读懂图 143 地铁图并敲定起步点：

1. **先看纵列五块背景色区**：左起四块依次对应关卡 1A、1B、2a/2b 与关卡 3（高阶数学与四大专题），每一色块支撑其框内的章节站点；最右一块橙黄色为无需关卡 3 的工程实战出口 `HB-07`。
2. **再看四条彩色线路与虚线拱桥**：实心彩圈表示必停精读，虚线拱桥表示首遍可跳过。Track A（红橙线）读完 `00a` 与第 1 章后跳至主停站第 9～10、`11.2`、`14.2～14.3` 与 15 章；Track B（深绿线）贯通第 0～16 章后首遍跳过第 17～20 章与附录 C，直达 `HB-07` 实战；Track C（蓝线）主线直通第 3、5～6、9～14 章直达 `HB-07`（DSP 补第 18 章，纯文本 LLM 补第 1～2 章，第 4 章按需选读）；Track D（紫线）全站精读。
3. **按时间预算选定一条轨道**：只需顺着沿线色块通关对应数学关卡，随时可用[全景生态看板](../site/ecosystem.html)对照模型与成本。

<a id="omni-mini-14d"></a>

> **直觉锚点**：零基础 14 天零 GPU 最小主线（9 站 `Omni-Mini` 造物路线）——适合希望两周内仅用普通 CPU/NumPy 亲手串起完整语音智能体主干的读者，首遍跳过折叠推导与 `[★★]` 选读节：
>
> - **Day 1–2（信号尺子与问题版图）**：导读 → [前哨](00a_quickstart.md) → [第 0 章 · 站 1a](00_math-foundations.md#omni-mini-1a)（PCM 量化、因果注意力与 `Sim-01`）→ [第 1 章](01_problem-definition.md)（速率鸿沟与反讽坍塌）。
> - **Day 3–4（听觉前端与离散码本）**：[第 2 章 · 站 1b](02_acoustic-frontends-ssl.md#omni-mini-1b)（梅尔谱、卷积感受野与 `Sim-02`）→ [第 3 章 · 站 2](03_neural-codecs-tokenizers.md#omni-mini-2)（RVQ 码本与 `Lab 01`）。
> - **Day 5–7（先单流听说，后多流合脑）**：[第 4 章 · 站 3](04_asr-translation-speaker.md#omni-mini-3)（单流 CTC 听写与 `Sim-04`）→ [第 5 章 · 站 4](05_tts-speech-generation.md#omni-mini-4)（1D OT-CFM 发声与 `Lab 03`）→ [第 6 章 · 站 5](06_multistream-omni-architectures.md#omni-mini-5)（Delay Pattern / 3D TMRoPE 与 `Lab 02`）。
> - **Day 8–10（声学推理、全双工与 Agent 落地）**：第 7～8 章核心节 → [第 9 章 · 站 6](09_full-duplex-dialogue.md#omni-mini-6)（五态全双工与 `Lab 04`）→ [第 10 章 · 站 7](10_voice-agent-engineering.md#omni-mini-7)（`played_ms` 回滚直通 `HB-07 Stage A`）。
> - **Day 11–12（清洗、防遗忘与音频 RL）**：第 11 章清洗漏斗 → [第 12 章 · 站 8a](12_multimodal-sft-and-preference.md#omni-mini-8a)（文本回放膝点、DPO 与 `Sim-09`）→ [第 13 章 · 站 8b](13_audio-reinforcement-learning.md#omni-mini-8b)（GRPO 直觉与 `Lab 05`）。
> - **Day 13–14（流式量化部署与上线合规签收）**：[第 14 章 · 站 9a](14_streaming-serving-edge.md#omni-mini-9a)（按帧移归一化的实时率 RTF、异构量化与 `Lab 06`；RTF 小于 1 才能实时）→ [第 15 章 · 站 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b)（四条评测红线、四层许可签收与 `Sim-12`）+ 第 16 章护栏（配 `Sim-13`）与[附录 B](22_appendix-guide.md)排障树。

<details>
<summary>扩展阅读：Track A–D 分周详表与四组动手预测自检题</summary>

### 各轨执行要点

- **Track A · 周末速览与工程选型（6～8 小时）**：第 1 小时跑通[入门前哨](00a_quickstart.md)与 Lab 1/Lab 4；接下来 3 小时按[第 0 章 §0.1](00_math-foundations.md#sec-0-1)约 45 分钟直觉主线读完[第 1 章](01_problem-definition.md)；最后 3 小时精读[第 9 章 §9.1–§9.2](09_full-duplex-dialogue.md#sec-9-1)、[第 10 章 §10.1 与 §10.4](10_voice-agent-engineering.md#sec-10-1)、[第 11 章 §11.2](11_data-engineering-and-multimodal-pretraining.md#sec-11-2)、[第 14 章 §14.2–§14.3](14_streaming-serving-edge.md#sec-14-2)与[第 15 章](15_evaluation-benchmarks-selection.md)。
- **Track B · 零基础核心主线（约 6 周）**：第 1 周打底（前哨 → 关卡 1A → 第 1 章 → 关卡 1B → 第 2 章）；第 2～3 周攻克第 3～8 章核心节；第 4～5 周顺读第 9～16 章（首遍跳过 `[★★]`、折叠证明、第 17～20 章与附录 C），并联动研读[第 3 章 §3.3.4（中文声调）](03_neural-codecs-tokenizers.md#sec-3-3-4)、[第 4 章 §4.2.5（语码转换）](04_asr-translation-speaker.md#sec-4-2-5)与[§4.3（同声传译）](04_asr-translation-speaker.md#sec-4-3)；第 6 周配合[附录 A/B](21_appendix-symbols-math.md)完成 [HB-07 毕业实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。
- **Track C · DSP / LLM 精准直通（2～4 周）**：面向已有数字信号处理（DSP）或纯文本大模型（LLM）背景的精准直通路线，核心主线均为第 3、5～6、9～14 章并衔接 HB-07。DSP/阵列背景可扫读第 0 章 §0.1.1–0.1.2 与 §0.2.1–0.2.2，精读卷积、注意力与 RoPE（§0.2.3～0.2.5），在主线外补读[第 18 章](18_spatial-array-enhancement-bridge.md)；纯文本 LLM 背景可扫读概率与标准注意力（§0.1.3–0.1.4、§0.2.4），精读采样混叠、STFT/Mel 与 RoPE，在主线外补读第 1～2 章（第 4 章按需选读）。
- **Track D · 前沿深研与全栈复现（10～14 周）**：在 Track B 基础上展开全部折叠证明与 `[★★]` 进阶节，通读[附录 C](23_appendix-advanced-math.md)与[第 17～20 章](17_continuous-and-diffusion-audio-lm.md)，结合全部 8 篇源码手册完成多卡复现。

### 四组动手预测自检题（配合 `learning_path.py --quiz`）

想检验自己更适合哪条起步线，先按题干给定参数心算预测，再展开下方答案核对，或运行 `.venv/bin/python scripts/learning_path.py --quiz` 交互验证（详解见[四站练习指南](../docs/learning-path.md)）：

1. **帧池化与首包跨度**（[前哨](00a_quickstart.md) + [§1.4](01_problem-definition.md#sec-1-4)）：分析窗长 `25 ms`，每隔 `10 ms` 开一新窗，不补零。每 `2` 帧合并为一组时，相邻 token 步进 `20 ms`，第一组需要 `35 ms` 音频。**请预测**：改为每 `8` 帧一组后，token 步进与第一组所需音频时长各是多少？离线拟合能否代替线上首包实测？
2. **打断与过期回调代际**（Lab 4 + [第 9 章](09_full-duplex-dialogue.md) + [§10.1](10_voice-agent-engineering.md#sec-10-1)）：两块合成语音分别在 `300 ms` 和 `500 ms` 结束，仅播完的整块返回回执；播放在 `350 ms` 处被打断，用户将主任务订单从 `42` 号改为 `99` 号，且 `99` 号查询先返回。**请预测**：按回执保留几块已听音频？迟到但查单成功的 `42` 号旧结果，主任务还能接收吗？
3. **反讽语音的纯文本上限**（关卡 1A + [§1.4.3](01_problem-definition.md#sec-1-4-3) + [第 7 章](07_audio-understanding-reasoning.md)）：字面正负各占 `50%`，反讽语调以概率 `p` 独立翻转真实意图，语音转写零差错且无其他线索。**请预测**：当 `p = 25%` 与 `p = 50%` 时，仅看文字的最优判断准确率与文字携带的互信息各是多少？
4. **欠采样混叠与录音混杂**（[采样](00_math-foundations.md#sec-0-1-1) + [§20.3](20_clinical-neuro-and-scientific-acoustics.md#sec-20-3)）：对 `6412 Hz` 单音不加抗混叠滤波，分别以 `8 kHz` 与 `16 kHz` 直接采样。**请预测**：两次频谱峰值依次落在多少 Hz？若野外实验换高采样率后识别率上升，能否直接归因于带宽？

<details>
<summary>展开核对四组预测题答案与原理解析</summary>

1. **帧池化与首包跨度**：`8` 帧一组时，token 步进为 `8 × 10 = 80 ms`，第一组跨度为 `25 + 7 × 10 = 95 ms`（不会在 `80 ms` 到达，且离线拟合不含网络与计算排队，无法替代线上首包实测；另若终端只见到 `63` 帧，需核对码本大小区分 `quickstart_demo` 与 4 帧池化的 `first_omni_lab`）。
2. **打断与过期回调代际**：按整块回执仅保留 `1` 块（`300 ms` 那块）；改为 `99` 号使主任务代际从 `1` 升至 `2`，迟到的 `42` 号旧结果即便查询成功也必须按代际号拦截丢弃。
3. **反讽语音的纯文本上限**：`p = 25%` 时仅看文字的最优准确率为 `75%`（照字面猜，互信息约 `0.1887 bit`）；`p = 50%` 时准确率跌至 `50%`，文字与真实意图的互信息归零（`0 bit`）。
4. **欠采样混叠与录音混杂**：`8 kHz` 采样折叠到 `|6412 - 8000| = 1588 Hz`，`16 kHz` 采样落在通带内保持 `6412 Hz`；野外比较不同带宽识别率前必须固定同一录音设备、地点与滤波条件，防止混杂因素干扰。

</details>

</details>

---

<a name="sec-4"></a>
<a name="sec-5"></a>

## 4. 动手复现、工具资产与第一周起手清单

按[入门前哨](00a_quickstart.md)配好 `.venv` 虚拟环境后，推荐使用统一语义入口 [`scripts/omni_lab.py`](../scripts/omni_lab.py) 按章号、题号（如 `E04-01`、`E22-09`）或排障卡（`C01`–`C08`）运行实验与试听导览，无需手记底层代码目录名，直接用统一入口命令即可；Windows PowerShell 将 `.venv/bin/python` 换成 `.\.venv\Scripts\python.exe`：

```bash
python3 scripts/omni_lab.py list
.venv/bin/python scripts/omni_lab.py run ch04 --list
.venv/bin/python scripts/omni_lab.py audio ch14
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v
```

全部 338 道零 GPU 练习入口另见[代码目录说明](../codes/chapters/README.md)与 [HB-05 练习与音频手册](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md)。

> **听觉对照**：试听任意 `.wav` 文件前请先调低音量——纯音、爆音、高引导强度（CFG）削波、INT4 电流蜂鸣与工业异响的体感响度明显高于普通人声；双声道全双工（第 9 章）与双耳 3D 空间声场（第 18 章）建议佩戴耳机听辨。零门槛入门可直接打开课程首页的 [4 组精选 A/B 失效对照](../site/index.html#course-cases)，或在终端运行 `.venv/bin/python scripts/omni_lab.py audio all` 查看全部 18 套音频套件。

<details>
<summary>扩展阅读：全书 169 张编号插图与 39 对教学 SVG 视觉导航总表与三句读图心法</summary>

全书配有 39 对中英双语章节教学 SVG（含首屏矢量全局接力图）与 169 张中英双语编号图（99 张纯 NumPy 定量图 + 70 张架构与机理概念图）。三句读图心法：① 看架构图先找输入和输出，顺箭头看张量尺寸如何缩小；② 看定量图先扫横纵轴单位、是否对数刻度以及红线阈值；③ 看对比图先找拐点、交叉点与失效边界，再回正文看推导。

| 篇段范围 | 配图总数（编号图 + SVG） | 各章图号与教学 SVG 分布要点 |
|---|---:|---|
| **导读、前哨与第 0～1 章**（4 篇） | 16 + 6 SVG | 导读（图 0、143 + 1 SVG）、前哨（图 165 + 1 SVG）、第 0 章（图 1～4、88～90、145 + 3 SVG）、第 1 章（图 6～8、93～94 + 1 SVG）：速率对数轴、四轨地铁图、采样/STFT/GQA/RoPE 与六大范式拓扑 |
| **第 2～3 章：前端与编解码**（2 篇） | 19 + 3 SVG | 第 2 章（图 9～13、95～97，8 编号 + 1 SVG）、第 3 章（图 14～19、80、91、98～100，11 编号 + 2 SVG）：HTK/Slaney 梅尔、SSL 感受野、STE/RVQ/FSQ、普通话四声基频与因果声码延迟 |
| **第 4～8 章：听说、多流与生成**（5 篇） | 47 + 9 SVG | 第 4 章 ASR（10 编号 + 2 SVG）、第 5 章 TTS（10 编号 + 2 SVG）、第 6 章多流主干（10 编号 + 2 SVG）、第 7 章推理（9 编号 + 1 SVG）、第 8 章音乐音画（8 编号 + 2 SVG），涵盖图 20～44、80b、92、101～115、144、146、147、152、161 |
| **第 9～16 章：全双工、后训练、部署评测与安全**（8 篇） | 56 + 11 SVG | 第 9 章（10 + 2 SVG）、第 10 章（8 + 1 SVG）、第 11 章（6 + 1 SVG）、第 12 章（2 + 1 SVG）、第 13 章（7 + 2 SVG）、第 14 章（9 + 1 SVG）、第 15 章（7 + 1 SVG）、第 16 章（7 + 2 SVG） |
| **第 17～20 章与附录 A/B/C**（7 篇） | 31 + 10 SVG | 第 17 章（6 + 2 SVG）、第 18 章（7 + 1 SVG）、第 19 章（5 + 1 SVG）、第 20 章（5 + 3 SVG）、附录 A/B（图 83～84、140～141，各 2 编号）、附录 C（图 85～87、142，4 编号 + 3 SVG） |

</details>

<a id="audio-assets"></a>

<details>
<summary>扩展阅读：全书 18 章 139 段随仓试听音频总表（18 段母源 + 9 段 LibriVox + 112 段对照 WAV）</summary>

下表按可听见的失效现象汇总全书 18 个章节的音频资产：18 段真实音频母源 + 9 段独立 LibriVox 切片 + 112 段确定性对照 WAV。命令行直接用 `scripts/omni_lab.py audio <chXX>` 按章号访问全部音频套件，无需手记底层代码目录名：

| 章节 | 段数 | 你能听见的典型现象 | 对应正文与清单 |
|---|---:|---|---|
| 第 0 章 | 4 | 高频扫频折叠变低频（混叠）与 4-bit 沙哑量化颗粒声 | [第 0 章](00_math-foundations.md) · [`ch00 清单`](../codes/chapters/ch00/audio/MANIFEST.json) |
| 第 2 章 | 6 | 8 带粗梅尔发闷、12.5 Hz 过粗降采样抹糊爆破音 | [第 2 章](02_acoustic-frontends-ssl.md) · [`ch02 清单`](../codes/chapters/ch02/audio/MANIFEST.json) |
| 第 3 章 | 8 | RVQ/FSQ 深度对比；160 ms 硬切“咔哒”爆音 vs. Hann OLA 平滑 | [第 3 章](03_neural-codecs-tokenizers.md) · [`ch03 清单`](../codes/chapters/ch03/audio/MANIFEST.json) |
| 第 4 章 | 6 | 5 dB 噪声、双人重叠抢话与诱发幻觉的长段静音 | [第 4 章](04_asr-translation-speaker.md) · [`ch05 清单`](../codes/chapters/ch05/audio/MANIFEST.json) |
| 第 5 章 | 6 | CFG 过高金属削波破音（注意降音量）与喜怒平静三类韵律 | [第 5 章](05_tts-speech-generation.md) · [`ch06 清单`](../codes/chapters/ch06/audio/MANIFEST.json) |
| 第 6 章 | 2 | 多码本对齐发声 vs. 缺 1 帧（80 ms）错位导致的重影发糊 | [第 6 章](06_multistream-omni-architectures.md) · [`ch04 清单`](../codes/chapters/ch04/audio/MANIFEST.json) |
| 第 7 章 | 6 | 警报/雨声混合场景、前后时序翻转与犹豫/兴奋情绪线索 | [第 7 章](07_audio-understanding-reasoning.md) · [`ch07 清单`](../codes/chapters/ch07/audio/MANIFEST.json) |
| 第 8 章 | 6 | 和弦与打击乐混合音轨盲分离，以及音画同步对比 | [第 8 章](08_music-sfx-av-generation.md) · [`ch08 清单`](../codes/chapters/ch08/audio/MANIFEST.json) |
| 第 9 章 | 10 | 立体声全双工：1.2 s 冷场、犹豫误切、回馈词保流/误停与回声自打断 | [第 9 章](09_full-duplex-dialogue.md) · [`ch11 清单`](../codes/chapters/ch11/audio/MANIFEST.json) |
| 第 10 章 | 6 | 蓝牙 HFP / 电话窄带擦音消失、5% 丢包爆音修复与回声泄漏 | [第 10 章](10_voice-agent-engineering.md) · [`ch12 清单`](../codes/chapters/ch12/audio/MANIFEST.json) |
| 第 11 章 | 4 | 野生杂音削波 vs. Emilia 清洗对比；8 代合成数据递归塌缩成单调平声 | [第 11 章](11_data-engineering-and-multimodal-pretraining.md) · [`ch09 清单`](../codes/chapters/ch09/audio/MANIFEST.json) |
| 第 13 章 | 4 | 单 WER 投机刷分机械腔 vs. 韵律守卫；GRPO 路由抖动 vs. GSPO 平稳 | [第 13 章](13_audio-reinforcement-learning.md) · [`ch10 清单`](../codes/chapters/ch10/audio/MANIFEST.json) |
| 第 14 章 | 8 | 声码器 INT4 金属电流蜂鸣、W4A4 擦音发糊与 2 步扩散坍缩 | [第 14 章](14_streaming-serving-edge.md) · [`ch13 清单`](../codes/chapters/ch13/audio/MANIFEST.json) |
| 第 16 章 | 8 | 局部拼接伪造、高频对抗扰动、环境提示注入与不可察觉水印 | [第 16 章](16_safety-watermarking-privacy.md) · [`ch17 清单`](../codes/chapters/ch17/audio/MANIFEST.json) |
| 第 17 章 | 6 | 连续自回归无稳态后半段撕裂漂移 vs. 稳态，以及离散扩散少步伪影 | [第 17 章](17_continuous-and-diffusion-audio-lm.md) · [`ch16 清单`](../codes/chapters/ch16/audio/MANIFEST.json) |
| 第 18 章 | 8 | 过度降噪“水下冒泡”音乐噪声、双耳左右声像与单声道坍缩、助听器空罐梳状回声 | [第 18 章](18_spatial-array-enhancement-bridge.md) · [`ch15 清单`](../codes/chapters/ch15/audio/MANIFEST.json) |
| 第 19 章 | 4 | 视觉节拍驱动的唇形滞后 120 ms、机械臂接触滑移与车间语音急停 | [第 19 章](19_embodied-av-avatars-gui-agents.md) · [`ch18 清单`](../codes/chapters/ch18/audio/MANIFEST.json) |
| 第 20 章 | 10 | 普通话四声拉平坍塌、口吃阻塞、呼吸音、高频鸟鸣混叠与轴承故障异响 | [第 20 章](20_clinical-neuro-and-scientific-acoustics.md) · [`ch19 清单`](../codes/chapters/ch19/audio/MANIFEST.json) |

仓库另收录 9 段独立真人朗读切片（见[真人语音清单](../assets/audio/real_voice/MANIFEST.json)），完整信号核验与离线配对盲听协议见[试听资产核对指南](../docs/audio-listening.md)。

</details>

<details>
<summary>扩展阅读：初学者高频常见问题（FAQ）</summary>

- **只有普通 CPU 笔记本能否学完整本书？** 可以。26 篇主文档、14 枚离线交互工具（6 个综合实验室 + 8 枚章节微模拟器）、139 段随仓 WAV、36 套纯 NumPy 内核与 338 道练习全部在普通 CPU 上秒级运行；仅需微调几十亿参数大模型或高并发部署时，再按 [HB-01～HB-07](../codes/chapters/ch00/research/README.md) 租用云端 GPU。
- **数学或信号处理基础薄弱怎么起步？** 先听 4 组反例、跑通[入门前哨](00a_quickstart.md)，再只读[第 0 章关卡 1A（§0.1）](00_math-foundations.md#sec-0-1)直觉主线直接进[第 1 章](01_problem-definition.md)；准备学第 2 章再读关卡 1B，第 3～6 章就地学关卡 2a/2b，首遍直接跳过折叠证明与[附录 C](23_appendix-advanced-math.md)。正文 485 组标准编号公式（另含第 15 章 3 组并列式号块，共 488 处真实 `\tag`）都配齐物理直觉、逐符号释义与极小手算例，结合 39 对教学 SVG 与 14 套浏览器工具按需展开即可。
- **只关心工程选型与 Voice Agent 落地看哪些章？** 直接走 **Track A（周末速览与工程选型）**：`00a` → 第 0 章关卡 1A 直觉 → 第 1、9～10、`11.2`、`14.2～14.3`、15 章，随时配合[全景生态看板](../site/ecosystem.html)与[附录 B §22.3](22_appendix-guide.md#sec-22-3)排障树。
- **中英文版与术语词典怎样配合？** 每篇顶部均有中英一键切换，26 篇主文档、8 篇手册、169 张图与 14 枚交互工具编号严格同步；查缩写与符号消歧优先用[互动白话词典](../site/glossary.html)、[术语表原文](../docs/glossary.md)或[附录 A](21_appendix-symbols-math.md)。
- **不同论文的字错率（WER）、主观平均意见分（MOS）与自动音质代理分（UTMOS）能直接比高低吗？** 不能直接排高低。文本归一化规则不同会让同一模型字错率差出数个百分点，听众面板差异也会造成 MOS 漂移；横向对比前须按[第 15 章四条评测红线](15_evaluation-benchmarks-selection.md)对齐测试集与同口径预算。
- **本地阅读看不到图片、公式或音频无法拖动怎么办？** 请保持完整仓库目录结构，不要把单个 Markdown 文件单独拷出。本地浏览课程站推荐在仓库根目录运行 `.venv/bin/python scripts/serve_site.py` 启动本地 HTTP 206 预览服务，避免 `file://` 下音频进度条无法拖动及内嵌微模拟器受 iframe 限制，再打开 `http://127.0.0.1:8877/site/index.html`（英文版为 `/site_en/index.html`）。离线阅读也可打开本地静态入口 [`site/index.html`](../site/index.html) 或千页级双语合订本 PDF——中文版 [`dist/omni-lm-tutorial.pdf`](../dist/omni-lm-tutorial.pdf) 与英文版 [`dist/omni-lm-tutorial-en.pdf`](../dist/omni-lm-tutorial-en.pdf)（内置完整多级目录书签与离线矢量公式；当版精确页数、体积与校验信息见 [`README.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/README.md) 与 [`docs/pdf-reading-check.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/docs/pdf-reading-check.md)），无需联网即可完整显示。

</details>

### 第一周动手起手清单

- [ ] **第 1 天**：调低音量听完首页 4 组 A/B 反例，在 Lab 1 与 Lab 4 中亲手触发“普通话四声坍塌”与“咖啡馆误打断”。
- [ ] **第 2 天**：按[入门前哨（`00a`）](00a_quickstart.md)配好 `.venv`，运行 `first_omni_lab --save-wav` 试听自己合成的四元音波形。
- [ ] **第 3 天**：跑通 `python3 scripts/omni_lab.py list` 与前哨 4 个改参实验，并在[第 3 节](#sec-3)敲定 **Track A / B / C / D** 或 14 天最小主线。
- [ ] **第 4 天**：读完[第 0 章关卡 1A（§0.1）](00_math-foundations.md#sec-0-1)，运行 `chapter00_exercises` 核对数值输出。
- [ ] **第 5 天**：通读[第 1 章](01_problem-definition.md)，用自己的话讲清 6,000 倍速率鸿沟、六大范式边界与语音税。
- [ ] **第 6 天**：Track A 读者推进第 9～10、`11.2`、`14.2～14.3` 与第 15 章；Track B 读者推进[第 0 章关卡 1B（§0.2）](00_math-foundations.md#sec-0-2)与[第 2 章](02_acoustic-frontends-ssl.md)（首遍跳过第 17～20 章与附录 C）；Track C 读者按 DSP 或 LLM 背景直入第 3 或第 1～2 章盲区。
- [ ] **第 7 天**：收藏[互动白话词典](../site/glossary.html)、[全景生态看板](../site/ecosystem.html)与[附录 B 排障树](22_appendix-guide.md)，正式开启第二周。

---

> 本篇信息：配图 2 张编号图（图 0、图 143），另附 1 张全局知识接力矢量图 ｜ 下一篇：[入门前哨：15 分钟零 GPU 上手](00a_quickstart.md) ｜ [第 0 章：声音信号、信息论与序列注意力按需基石](00_math-foundations.md) ｜ [附录 C：高阶数学工具箱](23_appendix-advanced-math.md)
