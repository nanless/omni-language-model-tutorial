# 全模态与语音语言模型教程 · 导读与导航

🌐 **简体中文** ｜ [English](../chapters_en/00_overview.md)

你对着手机轻声说一句“帮我查一下明天的航班”，屏幕还没亮起，语音助手已经听懂你的犹豫停顿，在不到半秒内开口回应。在更复杂的场景里，它还要同时看见摄像头画面、分辨厨房里的水壶鸣叫、听出你的焦急语气，并在你临时插话改口时立刻收声。本书从最基础的一维声波采样出发，一步步讲清语音、通用音频与全模态语言模型的底层数学原理、训练与强化学习方法，以及实时语音智能体的系统工程。

- **第一次接触**：先打开免安装的[浏览器实验室 1（压缩码率与失真）](../assets/readme/lab/lab01_mel_rvq_codec.html)和[浏览器实验室 4（全双工打断与延迟）](../assets/readme/lab/lab04_duplex_latency_bargein.html)，亲耳听见低码率如何压平普通话四声、亲身感受超过一秒的对话等待；全部 6 个实验室见[实验室总索引](../assets/readme/lab/README.md)。接着花 15 分钟跟着[入门前哨](00a_quickstart.md)在普通笔记本上跑通第一个纯 NumPy 实验。
- **按背景切入**。第 0 章补齐关卡 1A 与 1B 所需的信号、线性代数和概率知识。关卡 2a、2b 随第 3～6 章的编解码与生成任务展开。已有信号处理或文本模型基础的读者可按第 3 节 **Track C** 跳读。
- **工程与复现**：准备在多卡 GPU 上微调模型或上线实时通话系统的读者，可配合全书配套的 **[8 篇源码与实战手册](../codes/chapters/ch00/research/README.md)**（含 [HB-07 端到端毕业实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)）与[上游开源仓库索引](../codes/chapters/ch00/upstream/README.md)动手落地。

> **信息截止日期：2026-12-15**。本版新增 22 篇 12 月论文与技术报告，补入一篇二元梯度估计的理论依据。语音模型的接口状态、实验版本和实际测量日期分开标注。引用榜单或估算成本前，请核对对应的数据划分与输入条件。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 六大核心环节与全书架构全景（[§1](#sec-1)） | —（导读零公式） | 图 0 | `Lab 1`、`Lab 4` |
| 25 篇主文档与 8 篇实战手册导航（[§2](#sec-2)） | — | — | `HB-00` ～ `HB-07` |
| 四条读者轨道与四关卡数学阶梯（[§3](#sec-3)） | — | 图 143 | `first_omni_lab.py` |
| 169 张插图与 112 段试听音频起手清单（[§5–§9](#sec-5)） | — | 图 0、图 143 | `chapter00_exercises.py` |

---

## 1. 这是一份什么样的教程

传统语音助手依赖“语音识别（ASR）→ 文本大模型（LLM）→ 语音合成（TTS）”三段串联，就像拿对讲机对话：你说完停住，系统听写、思考再念出来，不仅把语气、笑声、停顿和环境声全部压成冰冷文字，还会叠加出超过一秒的串行等待。现代语音、音频与全模态语言模型试图打通声学波形与语义推理的壁垒，下表把全书内容归纳为六个紧密衔接的环节：

| 核心环节 | 解决什么实际问题 | 关键机制 | 对应章节 |
|---|---|---|---|
| **听觉前端与编解码** | 把高采样率波形压成大模型吃得下的低帧率序列 | STFT/Mel、自监督编码、RVQ/FSQ、因果声码 | 第 2～3 章 |
| **多流全模态主干** | 让帧率各异的文字、语音与视频在同一模型对齐 | Delay Pattern、Thinker–Talker、3D TMRoPE | 第 4 章 |
| **听觉与发声任务** | 统一覆盖转写、同传、克隆、推理与音视频生成 | LLM-ASR/RNN-T、流匹配 TTS、声学思维链 | 第 5～8 章 |
| **全双工与智能体** | 边听边说分辨附和与插话，控制延迟与成本 | 五态对话机、语义端点、WebRTC 与历史回滚 | 第 11～12 章 |
| **数据、RL 与部署** | 清洗语料防遗忘、用强化学习提质并塞进边缘端 | 多模态预训练、音频 RL、解耦 Serving 与量化 | 第 9～10、13 章 |
| **评测与前沿专题** | 避开刷榜与许可陷阱，延伸至空间、安全与临床 | 四条评测红线、阵列衔接、扩散 LM、水印声调 | 第 14～19 章 |

翻开公式之前，先看下方图 0。它由本仓库零 GPU 入门脚本用固定种子直接算出来，把全书反复面对的三组底层矛盾画在同一张画布上：

![图0 模态速率鸿沟、RVQ 比特率失真与全双工延迟对比](../figures/fig00_omni_overview.png)

读图 0 时，建议按从左到右的顺序重点核对三处细节：

- **（a）横轴是对数刻度**：每一大格代表 10 倍差距，而非线性等距。24 kHz 原始波形每秒 24,000 点，对数梅尔谱压到 100 帧/秒，自监督编码器为 50 帧/秒，现代神经编解码器降到 12.5 帧/秒，但依然约是人类口语（约 4 token/秒）的三倍。跨越这 6,000 倍速率落差，正是第 2～3 章的主题。
- **（b）残差量化的边际收益递减**：在同一段 2.56 秒四元音合成语音上，单级量化（$Q=1$，50 bps）只能留住粗轮廓，重建信噪比仅 3.35 dB；升到 $Q=2$ 立刻暴涨 `+2.97 dB` 到 6.32 dB，再升到 $Q=3 \to 4$（200 bps）时单级增幅收窄为 `+1.45 dB`（达 9.43 dB）。越往后每多一层码本越费算力、收益越缓。
- **（c）盯住 200 ms 人类自然节拍虚线**：传统级联管线依次等待静音端点、转写、首词输出、首包合成与网络缓冲，总耗时 1,150 ms（约人类 200 ms 停顿的 5.75 倍）；原生全双工按因果帧并行推进，将延迟压至 320 ms，已贴近面对面交谈节奏。

> **适用范围与试听入口**：图 0 的量化曲线基于受控合成元音，用于排除背景噪声干扰、直观隔离码率与误差关系；真实模型榜单汇总于第 14 章与 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。想先用耳朵建立直觉，可直接打开课程首页的 **[4 组精选 A/B 失效对照](https://nanless.github.io/omni-language-model-tutorial/site/#course-cases)**（覆盖分块爆音、回馈词与插话、INT4 声码器电流声与普通话四声坍塌），或跳转[第 7 节音频地图](#audio-assets)。

为了方便后续跨章核对数字，下表用一句话口径统一全书三档端到端语音延迟（Voice-to-Voice，V2V）基准，完整的分段耗时与 P95 长尾分析将在[第 12 章](12_voice-agent-engineering.md#sec-12-1)与[附录 B](21_appendix-guide.md#sec-21-3)展开：

| 延迟档位 | 代表总延迟 | 直观体感与系统特征 | 主要引用章节 |
|---|---|---|---|
| **传统未优化级联** | `1,150 ms`（另一串行模拟的分段中位数之和为 `785 ms`） | 类似对讲机：保守静音等待叠加串行转写与合成，停顿感明显 | 图 0、`00a`、第 1、12 章 |
| **优化投机级联** | `370～410 ms` | 借助语义端点预测、大模型抢跑生成与子句流式合成明显提速 | 第 1 章、第 12 章 |
| **原生全双工 S2S** | `240 ms`，含 80 ms 网络缓冲后为 `320 ms` | 类似打电话：因果双流边听边说，逼近人类约 `200 ms` 自然节拍 | 图 0、`00a`、第 1、11～12 章 |

---

## 2. 全书 25 篇主文档与 8 篇实战手册一览

全书采用清晰的分层组织：**25 篇主文档**专注恒久原理、零跳步推导、极小手算例与失效边界；**8 篇源码与实战手册（`HB-00`–`HB-07`）**承载多卡 GPU 训练配方、上游开源代码剖析与端到端工程部署；配套 **36 套零 GPU 纯 NumPy 算法内核（58 个源码文件）、338 道可运行练习、169 张双语原理图、112 段确定性试听 WAV 与 6 个离线浏览器实验室**。

为方便按阶段推进，下表将全部 25 篇主文档分为五个阶段列出：

### 阶段 0：导读与数学热身（4 篇 · 配图 16 张）

| 篇号 | 文档与前置要求 | 配图 | 一句话核心内容 |
|---|---|---|---|
| 导读 | [`00_overview.md`](00_overview.md)（无前置） | 2 张 | 场景入口、图 0 核心矛盾、图 143 轨道地铁图与全书地图 |
| 前哨 | [`00a_quickstart.md`](00a_quickstart.md)（无前置） | 1 张 | 免安装试听、5 分钟配环境与纯 NumPy 起手实验 |
| 第 0 章 | [`00_math-foundations.md`](00_math-foundations.md)（线性通关） | 8 张 | 关卡 1A～1B 数学、信号与深度学习预备 + 8 题 |
| 第 1 章 | [`01_problem-definition.md`](01_problem-definition.md)（关卡 1A） | 5 张 | 五类模型边界、速率鸿沟、六大范式与语音税 |

### 阶段 1：听觉前端、编解码与多流主干（3 篇 · 配图 29 张）

| 篇号 | 文档与前置要求 | 配图 | 一句话核心内容 |
|---|---|---|---|
| 第 2 章 | [`02_acoustic-frontends-ssl.md`](02_acoustic-frontends-ssl.md)（关卡 1B） | 8 张 | STFT/Mel、因果卷积感受野、语音/音频 SSL 与适配器 |
| 第 3 章 | [`03_neural-codecs-tokenizers.md`](03_neural-codecs-tokenizers.md)（关卡 2a） | 11 张 | VQ/RVQ/FSQ、语义蒸馏、低帧率 Codec 与因果声码器 |
| 第 4 章 | [`04_multistream-omni-architectures.md`](04_multistream-omni-architectures.md)（关卡 2b） | 10 张 | 延迟模式、RQ-Transformer、Thinker–Talker 与 TMRoPE |

### 阶段 2：核心听觉与发声任务（4 篇 · 配图 37 张）

| 篇号 | 文档与前置要求 | 配图 | 一句话核心内容 |
|---|---|---|---|
| 第 5 章 | [`05_asr-translation-speaker.md`](05_asr-translation-speaker.md)（关卡 2b） | 10 张 | LLM-ASR、流式换能器、后处理稳态、同传与说话人日志 |
| 第 6 章 | [`06_tts-speech-generation.md`](06_tts-speech-generation.md)（关卡 2b） | 10 张 | 四象限 TTS、OT-CFM 流匹配、零样本克隆与对话合成 |
| 第 7 章 | [`07_audio-understanding-reasoning.md`](07_audio-understanding-reasoning.md)（关卡 2b） | 9 张 | CLAP、音频问答、情感副语言、声学思维链与可解释性 |
| 第 8 章 | [`08_music-sfx-av-generation.md`](08_music-sfx-av-generation.md)（关卡 2b） | 8 张 | 音乐与音效生成、原生音视频同步扩散与指令分离 |

### 阶段 3：训练对齐、全双工对话与生产工程（6 篇 · 配图 49 张）

> **推荐因果阅读顺序**：下表保持物理章节号不变，初学者建议按 **`Ch09 → Ch11 → Ch10 → Ch12 → Ch13–Ch14`** 阅读——先掌握 `Ch11` 全双工五态机与打断物理量（零 RL 依赖），再读 `Ch10 §10.5.1 DuplexPO` 会更顺畅；按数字顺序 `Ch09 → Ch10 → Ch11` 阅读的读者亦可通过章内微桥接自洽衔接。

| 篇号 | 文档与前置要求 | 配图 | 一句话核心内容 |
|---|---|---|---|
| 第 9 章 | [`09_data-engineering-and-multimodal-pretraining.md`](09_data-engineering-and-multimodal-pretraining.md)（关卡 2b） | 6 张 | 音频缩放律、野生语料清洗去重与四模态预训练课程 |
| 第 10 章 | [`10_sft-preference-and-audio-rl.md`](10_sft-preference-and-audio-rl.md)（关卡 2b+3） | 9 张 | 多模态防遗忘 SFT、DPO/GRPO/GSPO/DiffRO 与 DuplexPO |
| 第 11 章 | [`11_full-duplex-dialogue.md`](11_full-duplex-dialogue.md)（关卡 2b） | 10 张 | L0～L3 全双工、五态机、语义端点预测与回馈词分辨 |
| 第 12 章 | [`12_voice-agent-engineering.md`](12_voice-agent-engineering.md)（关卡 1A+2b） | 8 张 | WebRTC/SIP、打断历史回滚、蓝牙窄带与每分钟成本 |
| 第 13 章 | [`13_streaming-serving-edge.md`](13_streaming-serving-edge.md)（关卡 1B+2b+3） | 9 张 | 阶段解耦 Serving、少步蒸馏、三子系统异构量化与端侧 |
| 第 14 章 | [`14_evaluation-benchmarks-selection.md`](14_evaluation-benchmarks-selection.md)（关卡 1A+2b） | 7 张 | 四条评测红线、同口径 SOTA 矩阵、许可风险与选型树 |

### 阶段 4：五大前沿扩展专题与三大附录（8 篇 · 配图 38 张）

| 篇号 | 文档与前置要求 | 配图 | 一句话核心内容 |
|---|---|---|---|
| 第 15 章 | [`15_spatial-array-enhancement-bridge.md`](15_spatial-array-enhancement-bridge.md)（关卡 3） | 7 张 | 空间音频 FOA、麦克风阵列前端衔接与生成式语音增强 |
| 第 16 章 | [`16_continuous-and-diffusion-audio-lm.md`](16_continuous-and-diffusion-audio-lm.md)（关卡 3） | 6 张 | 无 Tokenizer 连续潜空间自回归与离散扩散音频 LM |
| 第 17 章 | [`17_safety-watermarking-privacy.md`](17_safety-watermarking-privacy.md)（关卡 2b+3） | 7 张 | 语音越狱、局部伪造定位、潜空间水印与隐私合规 |
| 第 18 章 | [`18_embodied-av-avatars-gui-agents.md`](18_embodied-av-avatars-gui-agents.md)（关卡 2b+3） | 5 张 | 音视频锁相、实时驱动数字人、Voice-to-GUI 与 Audio-VLA |
| 第 19 章 | [`19_clinical-neuro-and-scientific-acoustics.md`](19_clinical-neuro-and-scientific-acoustics.md)（关卡 2b+3） | 5 张 | 临床、神经与生物声学 |
| 附录 A | [`20_appendix-symbols-math.md`](20_appendix-symbols-math.md)（查阅型） | 2 张 | 全局符号表、跨仓轴序桥接、双语词典与 15 张约定核对卡 |
| 附录 B | [`21_appendix-guide.md`](21_appendix-guide.md)（查阅型） | 2 张 | 领域地图、六级故障排障树、12 张值班诊断卡与实战规格 |
| 附录 C | [`22_appendix-advanced-math.md`](22_appendix-advanced-math.md)（关卡 3 证明型） | 4 张 | 高阶证明工具箱：6 组零跳步推导、边界自测 `E22-01..06` 与机器核验 |

配套 **8 篇源码与实战手册**全部收录在 [HB-00 总索引](../codes/chapters/ch00/research/README.md)中：编解码源码（`HB-01`）、主流模型推理（`HB-02`）、多卡训练与 RL 配方（`HB-03`）、流式 Serving 与 Voice Agent（`HB-04`）、338 题与 112 段音频总表（`HB-05`）、榜单快照与许可审计（`HB-06`），以及 [HB-07 端到端全双工 Voice Agent 与全模态微调毕业实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

---

## 3. 四条阅读轨道与四关卡数学阶梯（Track A–D）

本节是全书**唯一权威阅读路线基准**，[附录 B §21.1](21_appendix-guide.md#sec-21-1) 直接回链本节。开始挑轨道前，先认识全书的**四关卡线性数学阶梯**——它能避免你一口气被太多跨学科公式卡住：

1. **关卡 1A（[第 0 章 §0.1](00_math-foundations.md#sec-0-1)）→ 解锁第 1 章**：仅用实数采样、分贝、点积与香农熵，零复数、零反向传播。
2. **关卡 1B（[第 0 章 §0.2](00_math-foundations.md#sec-0-2)）→ 解锁第 2 章**：补齐复相量、STFT/梅尔谱、1D 卷积感受野、注意力与一维 RoPE。
3. **关卡 2a / 2b（第 3～6 章主讲节就地推导，索引见[第 0 章 §0.3.1](00_math-foundations.md#sec-0-3-1)）→ 解锁第 3～14 章**：在第 3 章学 VQ/RVQ/FSQ，在第 4～6 章学延迟模式、3D TMRoPE、CTC 与 OT-CFM，用时即推、零抢跑负担。
4. **关卡 3（[附录 C](22_appendix-advanced-math.md)）→ 按需查阅**：强化学习方差证明、离散扩散 ELBO、FOA 球谐与海森量化独立收在附录 C，首遍直接跳过即可。

先用下方四行速查表一眼锁定最适合你的轨道，再阅读对应卡片的具体步骤：

**带着四个小问题选路线。** 下文时间只供安排进度。先遮住最后一列，改一个条件，再用自己的预测核对答案。

| 案例与先修 | 预期观察 | 对不上时查什么 | 改一个条件，再核对 |
|---|---|---|---|
| 装好 NumPy，先在[前哨](00a_quickstart.md)合成元音，再读[§1.4](01_problem-definition.md#sec-1-4) | 两帧一组，步进 20 ms，第一组需 35 ms 音频。 | 只见 63 帧？将 `quickstart_demo` 换成 `first_omni_lab`。 | 八帧一组，首包在 80 ms 到吗？第一组需 95 ms，离线拟合无法测出首包到达时刻。 |
| 做完 Lab 4，沿[第 11 章](11_full-duplex-dialogue.md)和[§12.1](12_voice-agent-engineering.md#sec-12-1)复盘查单通话 | 用户打断并把订单 A 改成 B，停播并更新主任务代际。 | 还在播 A？同时查播放队列和回调携带的代际。 | A 比 B 晚返回，能念吗？即使 A 查单成功，也应丢弃过期结果。 |
| 学完关卡 1A，用[§1.4.3](01_problem-definition.md#sec-1-4-3)的反讽语音检验[音频推理](07_audio-understanding-reasoning.md) | 独立异或例中，反讽概率为 25%，只看文字的最优准确率为 75%。 | 超过上限？查说话人泄漏和独立性假设。 | 若反讽概率升到 50% 呢？只看文字准确率降至 50%，与意图的互信息为零。 |
| 学完[采样](00_math-foundations.md#sec-0-1-1)，检查[§19.3](19_clinical-neuro-and-scientific-acoustics.md#sec-19-3)的鸟鸣 | 将单音改为 6412 Hz，以 8 kHz 直接采样，未滤波的信号折回 1588 Hz。 | 找不到峰？先查抗混叠滤波器。 | 改为 16 kHz 呢？原频率落在通带内。比较识别率前还要固定地点和录音设备，排除混杂。 |

配套四站互动自测与详解见[四站练习指南](../docs/learning-path.md)，命令行可运行 `.venv/bin/python scripts/learning_path.py --quiz`。

| 轨道编号 | 适合人群 | 预计投入 | 核心收获 |
|---|---|---|---|
| **Track A** | 产品架构师、技术负责人、跨界初探者 | `6～8 小时` | 吃透六大范式、延迟成本账本与选型红线 |
| **Track B** | 零基础初学者、算法与语音系统工程师 | `约 6 周` | 零 GPU 贯通核心原理并上线 Voice Agent |
| **Track C** | 传统语音 DSP 或纯文本 LLM 工程师 | `2～4 周` | 跳过已熟基础，直攻跨界高发盲区 |
| **Track D** | 算法研究员、全栈技术主力 | `10～14 周` | 掌握前沿专题、高阶推导与多卡复现 |

对照下方图 143 的地铁线路图，可以一眼看清四条轨道如何跨过或停留在线性数学关卡之上：

![图143 全书四条阅读轨道与四关卡线性数学阶梯地铁图](../figures/fig143_concept_quickstart_tracks_map.png)

读图 143 时，按三步即可快速为自己选定路线：

1. **先看纵列四块背景色区**：从左到右依次对应关卡 1A（采样·分贝·熵）、关卡 1B（STFT·Conv1D·注意力）、关卡 2a/2b（RVQ·CTC·多流·OT-CFM）与关卡 3（附录 C 高阶数学与前沿专题），每一色块向上支撑它所框住的章节站点。
2. **再看横向四条彩色地铁线与虚线拱桥**：实心彩圈代表必停精读站点，虚线拱桥代表首遍可安全跳过。Track A（红橙线）读完第 1 章便越过底层编解码直奔第 11/12/14 章选型账本；Track B（深绿线）贯通主干后首遍跳过第 15～19 章直达 HB-07 实战（该站中的附录 C 核验仅面向 Track D）；Track C（蓝线）跳过已熟入门直攻跨界盲区；Track D（紫线）全程零跳读。
3. **最后落点起步**：在左侧四张卡片里选定与你时间预算匹配的一条轨道，只需按沿线色块顺序通关对应数学关卡，不必一上来硬啃全书。

### Track A · 周末全景速览（6～8 小时）

- **第一步（1 小时）**：跑通[入门前哨](00a_quickstart.md)，亲手体验 Lab 1 与 Lab 4，感受码率压缩与一秒延迟墙。
- **第二步（3 小时）**：读完[关卡 1A](00_math-foundations.md#sec-0-1) 与[第 1 章](01_problem-definition.md)，建立五类模型、速率鸿沟与六大范式的清晰心智模型。
- **第三步（3 小时）**：重点精读[第 11 章 §11.1–§11.2](11_full-duplex-dialogue.md#sec-11-1)、[第 12 章 §12.1 与 §12.4](12_voice-agent-engineering.md#sec-12-1)、[第 9 章 §9.2](09_data-engineering-and-multimodal-pretraining.md#sec-9-2) 与[第 14 章](14_evaluation-benchmarks-selection.md)。
- **完成后交付**：能独立区分六大架构范式，核算三档 V2V 延迟与每分钟通话成本，识别四条评测红线与开源许可雷区。

### Track B · 核心算法与 Voice Agent 主线（约 6 周）

- **第 1 周（打底）**：完成[入门前哨](00a_quickstart.md) → 关卡 1A → [第 1 章](01_problem-definition.md) → 关卡 1B → [第 2 章](02_acoustic-frontends-ssl.md)。
- **第 2～3 周（编解码与任务）**：随[第 3 章](03_neural-codecs-tokenizers.md)就地通关关卡 2a（VQ/RVQ/FSQ），再随[第 4～6 章](04_multistream-omni-architectures.md)就地通关关卡 2b（Delay Pattern/TMRoPE/CTC/OT-CFM）并读完第 7～8 章（首遍跳过 `[★★]` 小节）。
- **第 4～5 周（训练、对话、部署与评测）**：依次精读[第 9 章](09_data-engineering-and-multimodal-pretraining.md) → [第 11 章（先掌握五态全双工与端点/打断物理量）](11_full-duplex-dialogue.md) → [第 10 章（后训练、音频 RL 与 DuplexPO）](10_sft-preference-and-audio-rl.md) → [第 12 章](12_voice-agent-engineering.md) → [第 13～14 章](13_streaming-serving-edge.md)，并联动研读[第 3 章 §3.3.4（中文声调）](03_neural-codecs-tokenizers.md#sec-3-3-4)、[第 5 章 §5.2.5（语码转换）](05_asr-translation-speaker.md#sec-5-2-5)与[§5.3（同声传译）](05_asr-translation-speaker.md#sec-5-3)。
- **第 6 周（实战闭环）**：配合[附录 A/B](20_appendix-symbols-math.md) 巩固排障，按 [HB-07 毕业实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)上线实时 WebRTC Voice Agent 与全模态 LoRA（首遍跳过附录 C）。

### Track C · DSP / LLM 双背景直通（2～4 周）

- **如果你来自语音 DSP / 麦克风阵列背景**：扫读第 0 章采样与 STFT/Mel（§0.1.1–0.1.2、§0.2.1–0.2.2），精读卷积、注意力与 RoPE（§0.2.3～0.2.5）；主干直攻第 3～4、6、9～14 章（第三篇推荐按 `Ch09 → Ch11 → Ch10 → Ch12`），再读[第 15 章](15_spatial-array-enhancement-bridge.md)无缝衔接《麦克风阵列信号处理》，最后用 [HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)落地。
- **如果你来自纯文本 LLM 背景**：扫读第 0 章概率、交叉熵与标准注意力（§0.1.3–0.1.4、§0.2.4），精读采样混叠、STFT/Mel、一维 RoPE（§0.1.1–0.1.2、§0.2.1–0.2.2、§0.2.5）；主干直攻第 1～5、9～14 章（第三篇推荐按 `Ch09 → Ch11 → Ch10 → Ch12`）与 [HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)，重点填补音频带宽截断、KV 带宽墙、声码器 INT4 蜂鸣与声调坍塌等跨界盲区。

### Track D · 前沿深研与毕业实战（10～14 周）

- **主干夯实**：完整走完 Track B 全量内容与零 GPU 核复算，补齐各章标注 `[★★]` 的进阶推导小节。
- **高阶数学与五大专题**：逐节研读[附录 C 关卡 3](22_appendix-advanced-math.md) 全部六大工具箱，依次深潜[第 15～19 章](15_spatial-array-enhancement-bridge.md)五大前沿扩展专题。
- **工程复现**：结合全部 [8 篇源码与实战手册](../codes/chapters/ch00/research/README.md)与上游仓库快照，完成多卡训练、流式引擎剖析与全栈生产级故障排查。

---

## 4. 25 篇各章学习目标：读完这章你能解决什么问题

不确定某一章是否值得花时间？下面用最平实的语言列出全部 25 篇主文档各自解决的真实问题与读完后的直接收获。

### 导读、前哨与奠基篇（`00_overview` ～ 第 1 章）

- **[导读 · `00_overview.md`](00_overview.md)**（本页）：用一张图和四条路线建立全局坐标系，帮你决定先听什么、先跑什么、哪些章节可以放心跳过。
- **[入门前哨 · `00a_quickstart.md`](00a_quickstart.md)**：15 分钟内配好零 GPU Python 环境，亲手跑通波形 → 梅尔谱 → 残差量化 → 延迟预算完整代码，还能导出音频亲耳听见自己合成的元音。
- **[第 0 章 · 数学、信号与深度学习预备](00_math-foundations.md)**。动手算采样率、熵、短时频谱、卷积感受野与旋转位置内积，再用章末索引定位量化、CTC 与流匹配的主讲节。
- **[第 1 章 · 问题定义与六大架构范式](01_problem-definition.md)**：回答“为什么要从传统级联走向原生全模态”。读完后，你能精准界定五类语音模型边界，算清 6,000 倍速率鸿沟带来的上下文爆炸，并解释为什么给大模型加语音会诱发“语音税”掉智。

### 表征、编解码与多流主干篇（第 2 ～ 4 章）

- **[第 2 章 · 听觉前端、自监督编码器与跨模态投影](02_acoustic-frontends-ssl.md)**：讲清声音怎样被翻译成大模型读得懂的连续特征。读完后，你能手算 STFT 帧率与卷积感受野，辨别语音与通用音频自监督编码器分工，并为长音频挑选不爆显存的投影适配器。
- **[第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器](03_neural-codecs-tokenizers.md)**：解决“怎么把声音压到每秒 12.5 帧离散 token，还能不卡顿、不爆音地还原出来”。读完后，你能排查码本坍塌、理解语义-声学解耦，并用 Hann OLA 消除流式分块“咔哒”声。
- **[第 4 章 · 多流自回归与全模态主干架构](04_multistream-omni-architectures.md)**：解决文字、语音、视频帧率不同步的建模难题。读完后，你能对比展平、并行、Delay Pattern 与 RQ-Transformer 的步数代价，理解 Thinker–Talker 解耦，并对比 3D TMRoPE 的 40 ms（Qwen2.5-Omni）与 80 ms（Qwen3-Omni）时钟。

### 核心听觉与发声任务篇（第 5 ～ 8 章）

- **[第 5 章 · 语音识别、后处理文本层、同声传译与说话人智能](05_asr-translation-speaker.md)**：打通从离线高精度转写到实时字幕与多人会议记录的全链路。读完后，你能设计低抖动流式字幕、治理中文叠字与正则化、权衡同传延迟，并分清多人重叠语音的分离与日志策略。
- **[第 6 章 · 语音合成、零样本克隆与对话式发声](06_tts-speech-generation.md)**：拆解现代语音合成如何仅凭 3 秒参考音克隆音色，并自然插入停顿与笑声。读完后，你能对比自回归与 OT-CFM 流匹配路线，调试 CFG 权重避免破音，并搭建口语化前处理管线。
- **[第 7 章 · 通用音频理解、情感副语言、声学推理与机理可解释性](07_audio-understanding-reasoning.md)**：解决“模型听见了却没听懂潜台词”的难题。读完后，你能理解跨模态对齐、反讽语气识别，明白音频思维链为何会越想越错（倒置扩展），并用探针与稀疏自编码器定位幻觉。
- **[第 8 章 · 音乐、音效、原生音视频生成与指令分离](08_music-sfx-av-generation.md)**：把视角从人声扩展到完整听觉世界。读完后，你能读懂音频 DiT 调制机理、长曲节拍防漂移、原生音视频同步生成，以及按文字或画面提示分离任意音轨的思路。

### 训练、全双工与生产工程篇（第 9 ～ 14 章）

> 推荐阅读顺序：第 9 章 → 第 11 章 → 第 10 章 → 第 12～14 章（物理文件编号不变）。

- **[第 9 章 · 音频数据工程、数据集治理与多模态预训练](09_data-engineering-and-multimodal-pretraining.md)**：回答“高质量音频语料从哪来、怎么混配才不遗忘文本能力”。读完后，你能搭建多阶段音频清洗去重漏斗，设计文本回放比例与多模态预训练课程。
- **[第 10 章 · 多模态微调、偏好优化与音频强化学习](10_sft-preference-and-audio-rl.md)**：讲透音频后训练的独特陷阱。读完后，你能处理无填充打包防串音、化解 GRPO 组内全同导致的零方差坍塌、平衡 DiffRO 温度，并用韵律护栏堵住单盯字错率的 reward hacking。
- **[第 11 章 · 全双工对话、轮次预测与自然打断](11_full-duplex-dialogue.md)**：揭秘语音助手如何做到“边听边说、礼貌不抢话、一喊就停”。读完后，你能设计五态全双工对话机，用语义端点替代呆板静音计时，并区分附和词与真实插话。
- **[第 12 章 · 端到端 Voice Agent 系统工程与成本经济学](12_voice-agent-engineering.md)**：把模型真正搬上电话网和浏览器。读完后，你能对比 WebRTC 与 WebSocket 抗丢包表现、实现按已播毫秒回滚历史、排查蓝牙窄带音质暴跌，并算清每分钟 API 与自建显卡盈亏线。
- **[第 13 章 · 流式推理引擎、少步蒸馏、异构量化与端侧部署](13_streaming-serving-edge.md)**：把几十亿参数塞进有限显存并跑出高并发。读完后，你能画清 Prefill 与 Decode 阶段的 Roofline 瓶颈，应用阶段解耦与 2 步流匹配蒸馏，并按三子系统异构量化守住声码器音质。
- **[第 14 章 · 数据集、定量榜单、评测红线与系统选型验收](14_evaluation-benchmarks-selection.md)**：帮你练就识别水分榜单与法律雷区的火眼金睛。读完后，你能执行四条评测红线，在同口径前沿矩阵上做多目标权衡，并按四层许可审计做出稳妥的商业选型。

### 五大前沿专题与附录工具箱（第 15 ～ 19 章、附录 A/B/C）

- **[第 15 章 · 空间音频、麦克风阵列前端衔接与生成式语音增强](15_spatial-array-enhancement-bridge.md)**：回答“前端降噪为何反而让识别率变差”。读完后，你能评估观测回混对听感与识别的影响，理解一阶全景声（FOA）三维方位与单声道坍缩，并用梳状滤波模型解释开放式助听器示例中小于 5 ms 的处理预算。
- **[第 16 章 · 无 Tokenizer 连续潜空间与离散扩散音频语言模型](16_continuous-and-diffusion-audio-lm.md)**：探索离散量化之外的下一代路线。读完后，你能明白为何连续自回归需要噪声注入稳态，以及离散掩码扩散与块扩散如何兼顾并行编辑与流式输出。
- **[第 17 章 · 安全越狱、局部伪造定位、神经水印与合规治理](17_safety-watermarking-privacy.md)**：守护语音 AI 的安全底线。读完后，你能辨识声学越狱与局部拼接伪造，理解波形水印为何会被编解码洗白而潜空间水印能存活，并对照全球音频合规要点。
- **[第 18 章 · 实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA](18_embodied-av-avatars-gui-agents.md)**：把声音接入画面、屏幕操控与物理机器人。读完后，你能掌握唇形同步容差窗口、长时音画时钟漂移校准，以及机械臂接触听觉与语音急停。在第 18 章的算例中，小于 50 ms 的预算只用于本地检测，实际停止还需计入采帧、控制总线与减速时间。
- **[第 19 章 · 临床、神经与科学声学](19_clinical-neuro-and-scientific-acoustics.md)**。检查静音端点会不会误切口吃停顿，讨论脑机无声语音、鸟鸣混叠与工业轴承异响诊断的证据边界。
- **[附录 A · 全局符号、张量轴序、双语词典与数值陷阱](20_appendix-symbols-math.md)**：常备案头词典。遇到陌生记号、跨开源仓张量维度转置或归一化公式打架时，直接翻表对照。
- **[附录 B · 领域地图、六级排障树与综合实战规格](21_appendix-guide.md)**：线上值班救火手册。出现首响飙升、回声自打断、金属电流声或识别掉点时，按六级排障树逐层定位根因。
- **[附录 C · 关卡 3 高阶数学工具箱](22_appendix-advanced-math.md)**：独立存放音频强化学习、离散扩散、对比学习与空间声学等高阶证明，读到对应前沿章节时再按需直查。

---

## 5. 全书 169 张插图视觉导航地图

全书共配有 **169 张中英双语编号图**，其中 `图 0`～`图 4`、`图 6`～`图 87`（含 `80b / 82b`）加 `图 155`～`图 164` 共 99 张纯 NumPy 定量仿真与实测曲线图，`图 88`～`图 154` 与 `图 165`～`图 167` 共 70 张架构与机理概念图。

**初学者三句读图心法**：① 读**架构与机理图**时，先找输入和输出，顺着箭头看数据尺寸怎样一步步缩小；② 读**定量曲线图**时，先扫横纵轴单位、是否采用对数刻度以及红色红线/阈值位置；③ 读**对比图**时，先找拐点、交叉点和失效边界，再回正文看公式推导。

### 导读、前哨、第 0 章与第 1 章（16 张）

| 所在文档 | 图号范围（数量） | 视觉主题与读图抓手 |
|---|---|---|
| 导读 `00_overview.md` | 图 0、图 143（2 张） | 速率鸿沟（对数轴）、RVQ 码率曲线、全双工延迟对比与四轨地铁图 |
| 前哨 `00a_quickstart.md` | 图 165（1 张） | 15 分钟入门实验信号流：元音波形、Log-Mel、降采样、RVQ 与全双工首响对比 |
| 第 0 章 `00_math-foundations.md` | 图 1～4、图 88～90、图 145（8 张） | 关卡路线、混叠与 PCM、STFT、COLA/梅尔、因果左填充、感受野、GQA 与 RoPE |
| 第 1 章 `01_problem-definition.md` | 图 6～8、图 93～94（5 张） | 五类模型边界、速率阶梯与双曲线延迟、上下文与二次算力爆炸、六大范式真实拓扑与两类语音税 |

### 第 2～4 章：前端、编解码与多流主干（29 张）

| 所在文档 | 图号范围（数量） | 视觉主题与读图抓手 |
|---|---|---|
| 第 2 章 `02_acoustic-frontends-ssl.md` | 图 9～13、图 95～97（8 张） | 波形到 LLM 压缩链、HTK/Slaney 梅尔、SSL 感受野与层纯度、五类投影适配器压缩对比 |
| 第 3 章 `03_neural-codecs-tokenizers.md` | 图 14～19、图 80、图 91、图 98～100（11 张） | STE、RVQ/FSQ、Split-RVQ、码率前沿、四声基频与声码延迟 |
| 第 4 章 `04_multistream-omni-architectures.md` | 图 20～24、图 101～103、图 146、图 152（10 张） | 多流排布步数、单流交错序列、Thinker–Talker、3D TMRoPE、双流 KV 与混合 DeltaNet 显存预算 |

### 第 5～8 章：核心听觉与发声任务（37 张）

| 所在文档 | 图号范围（数量） | 视觉主题与读图抓手 |
|---|---|---|
| 第 5 章 `05_asr-translation-speaker.md` | 图 25～29、图 80b、图 104～106、图 144（10 张） | CTC 折叠、LLM-ASR、流式转写、语码转换、同传与说话人日志 |
| 第 6 章 `06_tts-speech-generation.md` | 图 30～34、图 92、图 107～109、图 147（10 张） | AR 熵坍缩、OT-CFM、Sway 采样、CFG、Seed-TTS、前处理与对话韵律 |
| 第 7 章 `07_audio-understanding-reasoning.md` | 图 35～39、图 110～112、图 161（9 张） | CLAP 矩阵、脉冲计数与复调盲区、情感混淆矩阵、思维链倒置扩展、探针与 AudioSAE |
| 第 8 章 `08_music-sfx-av-generation.md` | 图 40～44、图 113～115（8 张） | AdaLN-Zero DiT、直线流 vs 弯曲扩散、双 CFG 前沿、长曲漂移、音画同步与双轨提示分离 |

### 第 9～14 章：数据、RL、全双工与生产工程（49 张）

| 所在文档 | 图号范围（数量） | 视觉主题与读图抓手 |
|---|---|---|
| 第 9 章 `09_data-engineering-and-multimodal-pretraining.md` | 图 54～55、图 122、图 148、图 155～156（6 张） | 音频缩放税、清洗漏斗、LSH 去重与合成塌缩、五阶段矩阵、无填充打包与文本回放 |
| 第 10 章 `10_sft-preference-and-audio-rl.md` | 图 56～58、图 123～124、图 151、图 157～158、图 166（9 张） | 多流 SFT 掩码与反遗忘、DPO/SimPO/KTO、GRPO/GSPO/DAPO/SAPO、DiffRO 与双轴门控 |
| 第 11 章 `11_full-duplex-dialogue.md` | 图 45～49、图 116～118、图 150、图 159（10 张） | 人类 200 ms 间隔、VAD 施密特空可行域、五态机、回声消除环与 VAP 热力图、回馈词与 TDM |
| 第 12 章 `12_voice-agent-engineering.md` | 图 50～53、图 119～121、图 149（8 张） | 双脑代际围栏、V2V 延迟瀑布、WebRTC UDP vs TCP 队头阻塞、丢包 PLC、回滚与成本曲线 |
| 第 13 章 `13_streaming-serving-edge.md` | 图 59～64、图 125～127（9 张） | Roofline 瓶颈、解耦 Serving 与 SM 切分、三子系统异构量化、少步蒸馏、剪枝与端侧滑动 KV |
| 第 14 章 `14_evaluation-benchmarks-selection.md` | 图 65～68、图 128～129、图 160（7 张） | 四条评测红线、归一化偏差、代理反转、跨任务前沿、BT-Elo 置信区间与 FAD_∞ 外推 |

### 第 15～19 章与附录 A/B/C（38 张）

| 所在文档 | 图号范围（数量） | 视觉主题与读图抓手 |
|---|---|---|
| 第 15 章 `15_spatial-array-enhancement-bridge.md` | 图 69～71、图 130～131、图 153、图 162（7 张） | 阵列衔接、生成式 SE 幻觉悬崖与 URGENT 剖面、双耳混淆锥、FOA 坍缩与 5 ms 助听器墙 |
| 第 16 章 `16_continuous-and-diffusion-audio-lm.md` | 图 72～74、图 132～133、图 167（6 张） | 连续潜空间架构、噪声注入稳态窗、块扩散 KV 掩码、掩码扩散步数曲线与 VRPO |
| 第 17 章 `17_safety-watermarking-privacy.md` | 图 75～77、图 134～135、图 154、图 163（7 张） | 四类声学攻防栈、心理声学掩蔽、局部伪造定位、潜空间水印存活率与 McAdams 匿名化前沿 |
| 第 18 章 `18_embodied-av-avatars-gui-agents.md` | 图 78～79、图 136～137、图 164（5 张） | 多时钟音画锁相、口型容差窗、数字人双锚点防漂移、Voice-to-GUI 与具身接触急停环 |
| 第 19 章 `19_clinical-neuro-and-scientific-acoustics.md` | 图 81～82、图 82b、图 138～139（5 张） | 口吃与呼吸音、神经语音、鸟鸣与工业轴承域偏移 |
| 附录 A / B / C（3 篇） | 图 83～87、图 140～142（8 张） | 张量轴序桥接与 15 陷阱（A）、六级排障拓扑与延迟预算（B）、RL/排队论/海森与关卡 3 总图（C） |

---

## 6. 贯穿全书的十条核心概念主线

25 篇文档看似庞大，其实围绕十条反复出现的核心主线展开。阅读任何一章时，都可以顺手把它挂回这十条主线之一：

1. **三阶速率压缩主线**：原始波形（16～48 kHz）→ 梅尔谱（100 Hz）→ 编码器/编解码器（50～12.5 Hz）→ 自然文本语义（~4 tok/s）。第 1 章量化鸿沟，第 2～3 章动手压缩，第 13 章用动态剪枝再削长音频计算量。
2. **因果约束与流式延迟主线**：只要想“边说边播”，就不能偷看未来帧。这条线从第 0 章因果卷积、第 3 章 Hann OLA 与因果声码器，一路穿到第 5 章流式字幕、第 11 章全双工与第 15 章 5 ms 助听器延迟红线。
3. **模态鸿沟与“语音税”防遗忘主线**：直接把语音灌进纯文本大模型，推理智力往往大幅下滑。第 1 章定义语音税，第 4 章用 Thinker–Talker 双系统隔离，第 9～10 章用文本回放与关键窗口掩码守住语言智力。
4. **量化误差与失真权衡主线**：从第 0 章 PCM 位深，到第 3 章 RVQ/FSQ 码本深度与声调基频坍塌，再到第 13 章三子系统异构量化保护声码器尾段，核心都在回答“省下的比特到底牺牲了哪部分听感”。
5. **多模态时空对齐主线**：不同模态帧率各异时怎么放进同一条序列？第 4 章对比展平、并行、Delay Pattern、RQ-Transformer 与 3D TMRoPE，第 8 章与第 18 章进一步延伸至音画同步与多时钟锁相。
6. **生成范式演化主线**：语音与音频生成沿着“离散自回归 → OT-CFM 直线流匹配 → 少步蒸馏 → 无 Tokenizer 连续与离散扩散”持续演进，贯穿第 6、8、13、16 章。
7. **全双工时序与状态回滚主线**：让 AI 像人一样聊天，需要“前端 AEC 压回声 → 语义端点判断说完没有 → DUAL 态放行附和词 → 真实插话 150 ms 收声并按已播毫秒裁剪历史”四环紧扣（第 11～12 章）。
8. **数据治理与奖励对齐主线**：模型上限先由数据纯度决定（第 9 章清洗去重），再靠后训练对齐补齐表达力与克制感（第 10 章讨论 GRPO 零方差坍塌、DiffRO 在低温下的梯度方差增大与单 WER reward hacking）。
9. **评测红线与工程经济主线**：任何漂亮分数都要先过四条评测红线与四层许可审查（第 14 章），再代入每分钟通话成本、GPU 显存带宽与盈亏平衡公式检验能否真正上线（第 12、13 章）。
10. **物理世界与长尾人群边界主线**：真实语音不在安静录音棚里。第 15、17、18、19 章把模型拉回混响房间、对抗伪造、物理机器人、口吃病理与自然界声景，补全真实落地的最后一公里。

---

## 7. 动手复现与全书 18 章 112 段试听音频地图

先按[入门前哨](00a_quickstart.md)配好 `.venv` 虚拟环境，在仓库根目录执行下面三条命令即可核验本地纯 NumPy 实验台；Windows PowerShell 中将 `.venv/bin/python` 换为 `.\.venv\Scripts\python.exe` 即可：

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v
```

全部 338 道零 GPU 练习的入口与运行命令见[代码目录说明](../codes/chapters/README.md)与 [HB-05 练习与音频手册](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md)。

<a id="audio-assets"></a>

### 全书 18 章 112 段试听音频地图（按可听见的失效现象分类）

> **试听安全提示**：打开任意 `.wav` 文件前请先调低设备音量——纯音、爆音、高 CFG 削波、INT4 蜂鸣与工业异响的体感响度明显高于普通人声；双声道全双工（第 11 章）与双耳 3D 空间声场（第 15 章）建议佩戴耳机听辨。

课程首页 [反例展区](https://nanless.github.io/omni-language-model-tutorial/site/#course-cases) 精选了 **4 组 A/B 试听（8 段 WAV）** 供零门槛快速入门；下表把全书 **18 个章节共 112 段确定性对照音频** 按“你能听见什么声音问题”完整归类，点击清单即可查看每段时长与听音要点：

#### 1. 采样、压缩、编解码与多流错位（4 章 · 20 段）

| 章节 | 段数 | 你能听见的典型现象 | 对应正文与清单 |
|---|---:|---|---|
| 第 0 章 | 4 | 高频扫频折叠变低频（混叠）与 4-bit 沙哑量化颗粒声 | [第 0 章](00_math-foundations.md) · [`ch00 清单`](../codes/chapters/ch00/audio/MANIFEST.json) |
| 第 2 章 | 6 | 8 带粗梅尔发闷、12.5 Hz 过粗降采样抹糊爆破音 | [第 2 章](02_acoustic-frontends-ssl.md) · [`ch02 清单`](../codes/chapters/ch02/audio/MANIFEST.json) |
| 第 3 章 | 8 | RVQ/FSQ 深度对比；160 ms 硬切“咔哒”爆音 vs. Hann OLA 平滑 | [第 3 章](03_neural-codecs-tokenizers.md) · [`ch03 清单`](../codes/chapters/ch03/audio/MANIFEST.json) |
| 第 4 章 | 2 | 多码本对齐发声 vs. 缺 1 帧（80 ms）错位导致的重影发糊 | [第 4 章](04_multistream-omni-architectures.md) · [`ch04 清单`](../codes/chapters/ch04/audio/MANIFEST.json) |

#### 2. 识别、生成、推理与音视频同步（4 章 · 24 段）

| 章节 | 段数 | 你能听见的典型现象 | 对应正文与清单 |
|---|---:|---|---|
| 第 5 章 | 6 | 5 dB 噪声、双人重叠抢话与诱发幻觉的长段静音 | [第 5 章](05_asr-translation-speaker.md) · [`ch05 清单`](../codes/chapters/ch05/audio/MANIFEST.json) |
| 第 6 章 | 6 | CFG 过高金属削波破音（注意降音量）与喜怒平静三类韵律 | [第 6 章](06_tts-speech-generation.md) · [`ch06 清单`](../codes/chapters/ch06/audio/MANIFEST.json) |
| 第 7 章 | 6 | 警报/雨声混合场景、前后时序翻转与犹豫/兴奋情绪线索 | [第 7 章](07_audio-understanding-reasoning.md) · [`ch07 清单`](../codes/chapters/ch07/audio/MANIFEST.json) |
| 第 8 章 | 6 | 和弦与打击乐混合音轨盲分离，以及音画同步对比 | [第 8 章](08_music-sfx-av-generation.md) · [`ch08 清单`](../codes/chapters/ch08/audio/MANIFEST.json) |

#### 3. 数据清洗、RL、全双工对话、弱网通话与端侧量化（5 章 · 32 段）

| 章节 | 段数 | 你能听见的典型现象 | 对应正文与清单 |
|---|---:|---|---|
| 第 9 章 | 4 | 野生杂音削波 vs. Emilia 清洗对比；8 代合成数据递归塌缩成单调平声 | [第 9 章](09_data-engineering-and-multimodal-pretraining.md) · [`ch09 清单`](../codes/chapters/ch09/audio/MANIFEST.json) |
| 第 10 章 | 4 | 单 WER reward hacking 机械腔 vs. 韵律守卫；GRPO 路由抖动 vs. GSPO 平稳 | [第 10 章](10_sft-preference-and-audio-rl.md) · [`ch10 清单`](../codes/chapters/ch10/audio/MANIFEST.json) |
| 第 11 章 | 10 | 立体声全双工：1.2 s 冷场、犹豫误切、回馈词保流/误停与回声自打断 | [第 11 章](11_full-duplex-dialogue.md) · [`ch11 清单`](../codes/chapters/ch11/audio/MANIFEST.json) |
| 第 12 章 | 6 | 蓝牙 HFP / 电话窄带擦音消失、5% 丢包爆音修复与回声泄漏 | [第 12 章](12_voice-agent-engineering.md) · [`ch12 清单`](../codes/chapters/ch12/audio/MANIFEST.json) |
| 第 13 章 | 8 | 声码器 INT4 金属电流蜂鸣、W4A4 擦音发糊与 2 步扩散坍缩 | [第 13 章](13_streaming-serving-edge.md) · [`ch13 清单`](../codes/chapters/ch13/audio/MANIFEST.json) |

#### 4. 前沿专题：空间声场、扩散、安全、具身与垂直声学（5 章 · 36 段）

| 章节 | 段数 | 你能听见的典型现象 | 对应正文与清单 |
|---|---:|---|---|
| 第 15 章 | 8 | 过度降噪“水下冒泡”音乐噪声、双耳左右声像与单声道坍缩、助听器空罐梳状回声 | [第 15 章](15_spatial-array-enhancement-bridge.md) · [`ch15 清单`](../codes/chapters/ch15/audio/MANIFEST.json) |
| 第 16 章 | 6 | 连续自回归无稳态后半段撕裂漂移 vs. 稳态，以及离散扩散少步伪影 | [第 16 章](16_continuous-and-diffusion-audio-lm.md) · [`ch16 清单`](../codes/chapters/ch16/audio/MANIFEST.json) |
| 第 17 章 | 8 | 局部拼接伪造、高频对抗扰动、环境提示注入与不可察觉水印 | [第 17 章](17_safety-watermarking-privacy.md) · [`ch17 清单`](../codes/chapters/ch17/audio/MANIFEST.json) |
| 第 18 章 | 4 | 视觉节拍驱动的唇形滞后 120 ms、机械臂接触滑移与车间语音急停 | [第 18 章](18_embodied-av-avatars-gui-agents.md) · [`ch18 清单`](../codes/chapters/ch18/audio/MANIFEST.json) |
| 第 19 章 | 10 | 普通话四声拉平坍塌、口吃阻塞、呼吸音、高频鸟鸣混叠与轴承故障异响 | [第 19 章](19_clinical-neuro-and-scientific-acoustics.md) · [`ch19 清单`](../codes/chapters/ch19/audio/MANIFEST.json) |

除上述 112 段合成对照外，仓库另收录 9 段独立真人朗读切片（见[真人语音清单](../assets/audio/real_voice/MANIFEST.json)），完整信号核验脚本与离线配对盲听协议见[试听资产核对指南](../docs/audio-listening.md)。

---

## 8. 初学者高频常见问题（FAQ）

**零 GPU、只有普通笔记本电脑能不能学完整本书？**

完全可以。全部 25 篇主文档、6 个免安装浏览器实验室、112 段试听音频、36 套纯 NumPy 算法内核（58 个源码文件）与 338 道可运行练习都可以在普通 CPU 笔记本上秒级跑通。只有想亲手微调几十亿参数大模型或部署高并发服务时，才需要参照 [HB-01～HB-07 源码手册](../codes/chapters/ch00/research/README.md) 租用云端 GPU。

**数学或信号处理基础薄弱，从哪一节开始最稳妥？**

不要一上来硬啃第 0 章全篇。先用浏览器听首页 4 组反例、跑通[入门前哨](00a_quickstart.md)，再只读[第 0 章关卡 1A（§0.1）](00_math-foundations.md#sec-0-1)就直接进入[第 1 章](01_problem-definition.md)；准备学第 2 章时再读关卡 1B（§0.2），进入第 3～6 章时则直接在主讲节就地学习关卡 2a/2b（索引见[第 0 章 §0.3.1](00_math-foundations.md#sec-0-3-1)）。每一关都配了小数字手算例，首遍直接跳过[附录 C](22_appendix-advanced-math.md)即可。

**我只关注工程选型或 Voice Agent 落地，只看哪几章最划算？**

直接走 **Track A（周末全景速览）**：先看[入门前哨](00a_quickstart.md)与[第 1 章](01_problem-definition.md)，再精读[第 11～12 章](11_full-duplex-dialogue.md)（全双工交互、WebRTC 传输与成本）、[第 13 章 §13.2–§13.3](13_streaming-serving-edge.md#sec-13-2)（解耦部署与量化红线）和[第 14 章](14_evaluation-benchmarks-selection.md)（评测与选型树），线上排错随时翻[附录 B §21.3](21_appendix-guide.md#sec-21-3)。

**中文版和英文版怎么配合使用最高效？**

每篇文档顶部都有一键中英切换栏，全书 25 篇主文档、8 篇手册、169 张图与 6 个实验室保持逐节、逐公式、逐题编号同步。日常精读概念和推导建议看中文版，遇到需要写论文、读上游英文源码或查专业缩写时，切到英文版，或查阅[附录 A 双语词典](20_appendix-symbols-math.md)与[151 词双语术语表](../docs/glossary.md)即可精准对应。

**不同论文里的 WER、MOS、UTMOS 分数能直接比高低吗？**

不能直接排高低。文本归一化规则不同（如是否保留标点或拆数字）就能让同一模型的字错率差出数个百分点；打分听众面板不同也会造成 MOS 整体漂移；客观代理分数更存在天花板压缩。横向对比前，务必按[第 14 章四条评测红线](14_evaluation-benchmarks-selection.md)对齐测试集、归一化器与同口径预算。

**图片看不到或公式没有正常渲染怎么办？**

请保持仓库原有目录结构在本地打开，避免把单个 Markdown 文件单独复制到其他路径导致相对图片路径失效。离线阅读推荐直接用浏览器打开本地静态课程站 [`site/index.html`](../site/index.html) 或阅读合订本 PDF [`dist/omni-lm-tutorial.pdf`](../dist/omni-lm-tutorial.pdf)，两者均内置离线矢量公式（SVG）排版，无需联网即可清晰显示所有公式与图表。

---

## 9. 第一周动手起手清单

- [ ] **第 1 天**：调低音量，在课程首页听完 4 组 A/B 失效对照，并打开 Lab 1 与 Lab 4 亲手触发“普通话四声坍塌”和“咖啡馆误打断”。
- [ ] **第 2 天**：跟着[入门前哨（`00a`）](00a_quickstart.md) 5 分钟配好 `.venv`，运行 `.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav`，亲耳听见自己用 NumPy 合成的 `first_vowel.wav` 四元音波形。
- [ ] **第 3 天**：动手完成入门前哨的 4 个“改一行代码验证规律”小实验，并在第 3 节中为自己选定 **Track A / B / C / D** 之一。
- [ ] **第 4 天**：按顺序读完[第 0 章关卡 1A（§0.1）](00_math-foundations.md#sec-0-1)，跑通 `.venv/bin/python -m codes.chapters.ch00.chapter00_exercises` 核对输出。
- [ ] **第 5 天**：通读[第 1 章](01_problem-definition.md)，用自己的话讲清楚“6,000 倍速率鸿沟”、“六大范式区别”以及“什么是语音税”。
- [ ] **第 6 天**：若走 Track A，直接跳读第 11～12 章与第 14 章；若走 Track B/C，推进到[第 0 章关卡 1B（§0.2）](00_math-foundations.md#sec-0-2)与[第 2 章](02_acoustic-frontends-ssl.md)。
- [ ] **第 7 天**：把[附录 A（符号表）](20_appendix-symbols-math.md)与[附录 B（排障树）](21_appendix-guide.md)加入浏览器书签，随时边读边查，开启系统学习。

---

> 📄 本篇信息：配图 2 张（图 0、图 143） ｜ 下一篇：[入门前哨：15 分钟零 GPU 上手](00a_quickstart.md) ｜ [第 0 章：数学、信号与深度学习预备](00_math-foundations.md) ｜ [附录 C：高阶数学工具箱](22_appendix-advanced-math.md)
