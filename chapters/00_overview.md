# 全模态与语音语言模型教程 · 导读与导航

🌐 **简体中文** ｜ [English](../chapters_en/00_overview.md)

你对着手机轻声说一句“帮我查一下明天的航班”，屏幕还没亮起，语音助手已经听懂你的犹豫停顿，在不到半秒内开口回应。在更复杂的场景里，它还要同时看见摄像头画面、分辨厨房里的水壶鸣叫、听出你的焦急语气，并在你临时插话改口时立刻收声。本书从最基础的一维声波采样出发，一步步讲清语音、通用音频与全模态语言模型的底层数学原理、训练与强化学习方法，以及实时语音智能体的系统工程。

- **第一次接触**：先打开免安装的[浏览器实验室 1（压缩码率与失真）](../assets/readme/lab/lab01_mel_rvq_codec.html)和[浏览器实验室 4（全双工打断与延迟）](../assets/readme/lab/lab04_duplex_latency_bargein.html)，亲耳听见低码率如何压平普通话四声、亲身感受超过一秒的对话等待；全部 6 个实验室见[实验室总索引](../assets/readme/lab/README.md)。接着花 15 分钟跟着[入门前哨](00a_quickstart.md)在普通笔记本上跑通第一个纯 NumPy 实验。
- **按零基础因果梯度切入**：读完[入门前哨](00a_quickstart.md)后，[第 0 章](00_math-foundations.md)按需补齐关卡 1A 与 1B 所需的最小信号、概率与注意力底座（四大重推导均支持折叠缓读，Track A 读者约 45 分钟即可抓牢核心直觉），随后按“问题定义（第 1 章）→ 听觉编码与编解码（第 2～3 章）→ 单流听懂（第 4 章 ASR）→ 单流说出（第 5 章 TTS）→ 多流全模态合脑（第 6 章）”层层递进。已有信号处理或文本模型基础的读者可按第 3 节 **Track C** 跳读。
- **工程与复现**：准备在多卡 GPU 上微调模型或上线实时通话系统的读者，可配合全书配套的 **[8 篇源码与实战手册](../codes/chapters/ch00/research/README.md)**（含 [HB-07 端到端毕业实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)）与[上游开源仓库索引](../codes/chapters/ch00/upstream/README.md)动手落地。

> **信息截止日期：2026-12-15**。本版新增 22 篇 12 月论文与技术报告，补入一篇二元梯度估计的理论依据。语音模型的接口状态、实验版本和实际测量日期分开标注。引用榜单或估算成本前，请核对对应的数据划分与输入条件。

> **本页四步导航（零公式导读 · 配图 0 与图 143）**
>
> - **先看三大底层矛盾（[§1](#sec-1)）**：对照图 0、`Lab 1` 与 `Lab 4`，看清速率鸿沟、量化边际递减与三档端到端延迟。
> - **再览全书 26 篇主文档与 8 篇手册（[§2](#sec-2)）**：在一张总表里查清每篇前置关卡、配图张数与配套 `HB-00`～`HB-07` 落点。
> - **选定个人阅读轨道（[§3](#sec-3)）**：对照图 143 地铁图与四组动手预测小问题，从 **Track A / B / C / D** 中挑出最省力路线并运行 `first_omni_lab.py`。
> - **按图与声音反查正文（[§5–§9](#sec-5)）**：用 5 篇段插图总表（169 张）与 18 章试听总表（112 段 WAV + `chapter00_exercises.py`）开启第一周学习。

---

<a name="sec-1"></a>

## 1. 这是一份什么样的教程

传统语音助手依赖“语音识别（ASR）→ 文本大模型（LLM）→ 语音合成（TTS）”三段串联，就像拿对讲机对话：你说完停住，系统听写、思考再念出来，不仅把语气、笑声、停顿和环境声全部压成冰冷文字，还会叠加出超过一秒的串行等待。现代语音、音频与全模态语言模型试图打通声学波形与语义推理的壁垒，下表把全书内容归纳为六个由浅入深、紧密衔接的环节：

| 核心环节 | 解决什么实际问题 | 关键机制 | 对应章节 |
|---|---|---|---|
| **听觉前端与编解码** | 把高采样率波形压成大模型吃得下的低帧率序列 | STFT/Mel、自监督编码、RVQ/FSQ、因果声码 | 第 2～3 章 |
| **单流听觉与发声任务** | 先打通单流“听懂文字”与“自然开口”，再延伸至推理与音画 | LLM-ASR/RNN-T、OT-CFM 流匹配 TTS、声学思维链 | 第 4～5、7～8 章 |
| **多流全模态主干** | 让帧率各异的文字、语音与视频在同一模型对齐合脑 | Delay Pattern、RQ-Transformer、Thinker–Talker、3D TMRoPE | 第 6 章 |
| **全双工与智能体** | 边听边说分辨附和与插话，控制延迟与成本 | 五态对话机、语义端点、WebRTC 与历史回滚 | 第 9～10 章 |
| **数据、RL 与部署** | 清洗语料防遗忘、用强化学习提质并塞进边缘端 | 多模态预训练、防遗忘 SFT、音频 RL、解耦 Serving 与量化 | 第 11～14 章 |
| **评测与前沿专题** | 避开刷榜与许可陷阱，延伸至安全、空间与临床 | 四条评测红线、潜空间水印、扩散 LM、阵列与临床声学 | 第 15～20 章 |

翻开公式之前，先看下方图 0。它由本仓库零 GPU 入门脚本用固定种子直接算出来，把全书反复面对的三组底层矛盾画在同一张画布上：

![图0 模态速率鸿沟、RVQ 比特率失真与全双工延迟对比](../figures/fig00_omni_overview.png)

读图 0 时，建议按从左到右的顺序重点核对三处细节：

- **（a）横轴是对数刻度**：每一大格代表 10 倍差距，而非线性等距。24 kHz 原始波形每秒 24,000 点，对数梅尔谱压到 100 帧/秒，自监督编码器为 50 帧/秒，现代神经编解码器降到 12.5 帧/秒，但依然约是人类口语（约 4 token/秒）的三倍。跨越这 6,000 倍速率落差，正是第 2～3 章的主题。
- **（b）残差量化的边际收益递减**：在同一段 2.56 秒四元音合成语音上，单级量化（$Q=1$，50 bps）只能留住粗轮廓，重建信噪比仅 3.35 dB；升到 $Q=2$ 立刻暴涨 `+2.97 dB` 到 6.32 dB，再升到 $Q=3 \to 4$（200 bps）时单级增幅收窄为 `+1.45 dB`（达 9.43 dB）。越往后每多一层码本越费算力、收益越缓。
- **（c）盯住 200 ms 人类自然节拍虚线**：传统级联管线依次等待静音端点、转写、首词输出、首包合成与网络缓冲，总耗时 1,150 ms（约人类 200 ms 停顿的 5.75 倍）；原生全双工按因果帧并行推进，将延迟压至 320 ms，已贴近面对面交谈节奏。

> **适用范围与试听入口**：图 0 的量化曲线基于受控合成元音，用于排除背景噪声干扰、直观隔离码率与误差关系；真实模型榜单汇总于第 15 章与 [HB-06](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)。想先用耳朵建立直觉，可直接打开课程首页的 **[4 组精选 A/B 失效对照](https://nanless.github.io/omni-language-model-tutorial/site/#course-cases)**（覆盖分块爆音、回馈词与插话、INT4 声码器电流声与普通话四声坍塌），或跳转[第 7 节音频地图](#audio-assets)。

为了方便后续跨章核对数字，下表用一句话口径统一全书三档端到端语音延迟（Voice-to-Voice，V2V）基准，完整的分段耗时与 P95 长尾分析将在[第 10 章](10_voice-agent-engineering.md#sec-10-1)与[附录 B](22_appendix-guide.md#sec-22-3)展开：

| 延迟档位 | 代表总延迟 | 直观体感与系统特征 | 主要引用章节 |
|---|---|---|---|
| **传统未优化级联** | `1,150 ms`（另一串行模拟的分段中位数之和为 `785 ms`） | 类似对讲机：保守静音等待叠加串行转写与合成，停顿感明显 | 图 0、`00a`、第 1、10 章 |
| **优化投机级联** | `370～410 ms` | 借助语义端点预测、大模型抢跑生成与子句流式合成明显提速 | 第 1 章、第 10 章 |
| **原生全双工 S2S** | `240 ms`，含 80 ms 网络缓冲后为 `320 ms` | 类似打电话：因果双流边听边说，逼近人类约 `200 ms` 自然节拍 | 图 0、`00a`、第 1、9～10 章 |

---

<a name="sec-2"></a>

## 2. 全书 26 篇主文档与 8 篇实战手册一览

全书采用清晰的分层组织：**26 篇主文档**专注恒久原理、零跳步推导、极小手算例与失效边界；**8 篇源码与实战手册（`HB-00`–`HB-07`）**承载多卡 GPU 训练配方、上游开源代码剖析与端到端工程部署；配套 **36 套零 GPU 纯 NumPy 算法内核（58 个源码文件）、338 道可运行练习、169 张双语原理图、112 段确定性试听 WAV 与 6 个离线浏览器实验室**。

> **零跳读物理因果顺序**：全书 26 篇物理章节严格按零基础最佳认知梯度排列——先打通声学表征与神经编解码（第 2～3 章），再依次攻克单流“听懂”（第 4 章 ASR）、单流“说出”（第 5 章 TTS/OT-CFM）与多流全模态合脑（第 6～8 章），在零强化学习负担下先建立全双工五态机与 Voice Agent 工程直觉（第 9～10 章），随后水到渠成进入数据预训练、多模态防遗忘 SFT 与离线偏好、在线音频 RL 与 DuplexPO（第 11～13 章），最后完成推理量化部署、评测红线与安全合规门禁（第 14～16 章）及四大前沿专题（第 17～20 章）。物理章号即最佳顺读顺序，全程零前向跳读。

下表将全部 26 篇主文档（共 169 张配图）按五个教学阶段合并为一张总览路线图：

| 阶段与篇号 | 文档与前置要求 | 配图 | 一句话核心内容 |
|---|---|---|---|
| 阶段 0 · 导读 | [`00_overview.md`](00_overview.md)（无前置） | 2 张 | 场景入口、图 0 核心矛盾、图 143 轨道地铁图与全书地图 |
| 阶段 0 · 前哨 | [`00a_quickstart.md`](00a_quickstart.md)（无前置） | 1 张 | 免安装试听、速率/反讽量化钩子与 15 分钟纯 NumPy 起手实验 |
| 阶段 0 · 第 0 章 | [`00_math-foundations.md`](00_math-foundations.md)（线性通关） | 8 张 | 关卡 1A～1B 信号、信息论与注意力底座（含折叠推导与 8 题） |
| 阶段 0 · 第 1 章 | [`01_problem-definition.md`](01_problem-definition.md)（关卡 1A） | 5 张 | 五类模型边界、速率鸿沟、六大范式与语音税 |
| 阶段 1 · 第 2 章 | [`02_acoustic-frontends-ssl.md`](02_acoustic-frontends-ssl.md)（关卡 1B） | 8 张 | STFT/Mel、因果卷积感受野、语音/音频 SSL 与适配器 |
| 阶段 1 · 第 3 章 | [`03_neural-codecs-tokenizers.md`](03_neural-codecs-tokenizers.md)（关卡 2a） | 11 张 | VQ/RVQ/FSQ、语义蒸馏、低帧率 Codec 与因果声码器 |
| 阶段 2 · 第 4 章 | [`04_asr-translation-speaker.md`](04_asr-translation-speaker.md)（关卡 2b） | 10 张 | 单流听懂：CTC/RNN-T、LLM-ASR、后处理稳态、同传与说话人日志 |
| 阶段 2 · 第 5 章 | [`05_tts-speech-generation.md`](05_tts-speech-generation.md)（关卡 2b） | 10 张 | 单流说出：四象限 TTS、一维 OT-CFM/CFG、零样本克隆与对话韵律 |
| 阶段 2 · 第 6 章 | [`06_multistream-omni-architectures.md`](06_multistream-omni-architectures.md)（关卡 2b） | 10 张 | 多流合脑：Delay Pattern、RQ-Transformer、Thinker–Talker 与 TMRoPE |
| 阶段 2 · 第 7 章 | [`07_audio-understanding-reasoning.md`](07_audio-understanding-reasoning.md)（关卡 2b） | 9 张 | CLAP、音频问答、情感副语言、声学思维链与可解释性 |
| 阶段 2 · 第 8 章 | [`08_music-sfx-av-generation.md`](08_music-sfx-av-generation.md)（关卡 2b） | 8 张 | 音乐与音效生成、原生音视频同步扩散与指令分离 |
| 阶段 3 · 第 9 章 | [`09_full-duplex-dialogue.md`](09_full-duplex-dialogue.md)（关卡 2b） | 10 张 | L0～L3 全双工、五态机、语义端点预测与回馈词分辨 |
| 阶段 3 · 第 10 章 | [`10_voice-agent-engineering.md`](10_voice-agent-engineering.md)（关卡 1A+2b） | 8 张 | WebRTC/SIP、打断历史回滚、蓝牙窄带与每分钟成本 |
| 阶段 4 · 第 11 章 | [`11_data-engineering-and-multimodal-pretraining.md`](11_data-engineering-and-multimodal-pretraining.md)（关卡 2b） | 6 张 | 音频缩放律、野生语料清洗去重与四模态预训练 |
| 阶段 4 · 第 12 章 | [`12_multimodal-sft-and-preference.md`](12_multimodal-sft-and-preference.md)（关卡 2b） | 3 张 | 多模态指令微调、五大反遗忘防线、`varlen` 打包与离线 DPO/SimPO/KTO |
| 阶段 4 · 第 13 章 | [`13_audio-reinforcement-learning.md`](13_audio-reinforcement-learning.md)（关卡 2b+3） | 6 张 | 极简 MDP、在线 GRPO/GSPO、Flow-GRPO、DiffRO 与全双工 DuplexPO |
| 阶段 5 · 第 14 章 | [`14_streaming-serving-edge.md`](14_streaming-serving-edge.md)（关卡 1B+2b+3） | 9 张 | 阶段解耦 Serving、少步蒸馏、三子系统异构量化与端侧 |
| 阶段 5 · 第 15 章 | [`15_evaluation-benchmarks-selection.md`](15_evaluation-benchmarks-selection.md)（关卡 1A+2b） | 7 张 | 四条评测红线、同口径 SOTA 矩阵、许可风险与选型树 |
| 阶段 5 · 第 16 章 | [`16_safety-watermarking-privacy.md`](16_safety-watermarking-privacy.md)（关卡 2b+3） | 7 张 | 语音越狱、局部伪造定位、潜空间水印与隐私合规门禁 |
| 阶段 6 · 第 17 章 | [`17_continuous-and-diffusion-audio-lm.md`](17_continuous-and-diffusion-audio-lm.md)（关卡 3） | 6 张 | 扩展专题 Ⅰ：无 Tokenizer 连续潜空间与离散扩散音频 LM |
| 阶段 6 · 第 18 章 | [`18_spatial-array-enhancement-bridge.md`](18_spatial-array-enhancement-bridge.md)（关卡 3） | 7 张 | 扩展专题 Ⅱ：空间音频 FOA、麦克风阵列衔接与生成式语音增强 |
| 阶段 6 · 第 19 章 | [`19_embodied-av-avatars-gui-agents.md`](19_embodied-av-avatars-gui-agents.md)（关卡 2b+3） | 5 张 | 扩展专题 Ⅲ：音视频锁相、实时数字人、Voice-to-GUI 与 Audio-VLA |
| 阶段 6 · 第 20 章 | [`20_clinical-neuro-and-scientific-acoustics.md`](20_clinical-neuro-and-scientific-acoustics.md)（关卡 2b+3） | 5 张 | 扩展专题 Ⅳ（选修）：临床病理、神经脑机语音与科学声学 |
| 附录 A | [`21_appendix-symbols-math.md`](21_appendix-symbols-math.md)（查阅型） | 2 张 | 全局符号表、跨仓轴序桥接、双语词典与 15 张约定核对卡 |
| 附录 B | [`22_appendix-guide.md`](22_appendix-guide.md)（查阅型） | 2 张 | 领域地图、六级故障排障树、12 张值班诊断卡与实战规格 |
| 附录 C | [`23_appendix-advanced-math.md`](23_appendix-advanced-math.md)（关卡 3 证明型） | 4 张 | 高阶证明工具箱：6 组零跳步推导、边界自测 `E23-01..06` 与机器核验 |

配套 **8 篇源码与实战手册**全部收录在 [HB-00 总索引](../codes/chapters/ch00/research/README.md)中：编解码源码（`HB-01`）、主流模型推理（`HB-02`）、多卡训练与 RL 配方（`HB-03`）、流式 Serving 与 Voice Agent（`HB-04`）、338 题与 112 段音频总表（`HB-05`）、榜单快照与许可审计（`HB-06`），以及 [HB-07 端到端全双工 Voice Agent 与全模态微调毕业实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

---

<a name="sec-3"></a>

## 3. 四条阅读轨道与四关卡数学阶梯（Track A–D）

本节是全书**唯一权威阅读路线基准**，[附录 B §22.1](22_appendix-guide.md#sec-22-1) 直接回链本节。开始挑轨道前，先认识全书的**四关卡线性数学阶梯**——它能避免你一口气被太多跨学科公式卡住：

1. **关卡 1A（[第 0 章 §0.1](00_math-foundations.md#sec-0-1)）→ 解锁第 1 章**：仅用实数采样、分贝、点积与香农熵，零复数、零反向传播。
2. **关卡 1B（[第 0 章 §0.2](00_math-foundations.md#sec-0-2)）→ 解锁第 2 章**：补齐复相量、STFT/梅尔谱、1D 卷积感受野、注意力与一维 RoPE。
3. **关卡 2a / 2b（第 3～6 章主讲节就地推导，索引见[第 0 章 §0.3.1](00_math-foundations.md#sec-0-3-1)）→ 解锁第 3～16 章**：在第 3 章学 VQ/RVQ/FSQ，在第 4 章学 CTC、第 5 章学一维 OT-CFM 与 CFG、第 6 章学多码本延迟模式与 3D TMRoPE，用时即推、零抢跑负担。
4. **关卡 3（[附录 C](23_appendix-advanced-math.md)）→ 按需查阅**：强化学习方差证明、离散扩散 ELBO、FOA 球谐与海森量化独立收在附录 C，首遍直接跳过即可。

**带着四个小问题选路线**（下文时间仅作进度参考；不妨先对每个问题心算预测，再改一个条件核对答案）：

1. **帧池化与首包跨度**（装好 NumPy，先在[前哨](00a_quickstart.md)合成元音，再读[§1.4](01_problem-definition.md#sec-1-4)）：两帧一组时 token 步进为 `20 ms`，第一组需要 `35 ms` 音频（若只见 `63` 帧，请把 `quickstart_demo` 换成 `first_omni_lab`）。*改一个条件*：改成八帧一组，首包会在 `80 ms` 到达吗？不会——第一组需要 `95 ms` 音频，且离线拟合无法直接测出线上首包到达时刻。
2. **打断与过期回调代际**（做完 Lab 4，沿[第 9 章](09_full-duplex-dialogue.md)和[§10.1](10_voice-agent-engineering.md#sec-10-1)复盘查单通话）：用户中途打断并把订单 A 改成 B 时，应立即停播并更新主任务代际（若还在播 A，同时排查播放队列与回调携带的代际号）。*改一个条件*：如果旧请求 A 比新请求 B 更晚返回且查单成功，还能播报吗？不能，必须按代际号丢弃过期结果。
3. **反讽语音的纯文本上限**（学完关卡 1A，用[§1.4.3](01_problem-definition.md#sec-1-4-3)的反讽语音检验[音频推理](07_audio-understanding-reasoning.md)）：独立异或例中，当反讽概率为 `25%` 时，只看零差错转写文字的理论最优准确率为 `75%`（若实测超过上限，先排查说话人泄漏与独立性假设）。*改一个条件*：若反讽概率升到 `50%`，只看文字准确率会跌至 `50%`，文字与真实意图的互信息精确归零（`0 bit`）。
4. **欠采样混叠与录音混杂**（学完[采样](00_math-foundations.md#sec-0-1-1)，检查[§20.3](20_clinical-neuro-and-scientific-acoustics.md#sec-20-3)的鸟鸣）：将单音改为 `6412 Hz` 并以 `8 kHz` 未滤波直接采样，信号会折回 `1588 Hz`（找不到峰时先查抗混叠滤波器）。*改一个条件*：把采样率改为 `16 kHz` 后原频率落在通带内，但比较不同频带识别率前仍须固定录音地点与设备以排除混杂。

配套四站互动自测与详解见[四站练习指南](../docs/learning-path.md)，命令行可运行 `.venv/bin/python scripts/learning_path.py --quiz`。先用下方四行速查表锁定最适合你的轨道，再看图 143 与各轨具体步骤：

| 轨道编号 | 适合人群 | 预计投入 | 核心收获 |
|---|---|---|---|
| **Track A** | 产品架构师、技术负责人、跨界初探者 | `6～8 小时` | 吃透六大范式、延迟成本账本与选型红线 |
| **Track B** | 零基础初学者、算法与语音系统工程师 | `约 6 周` | 零 GPU 贯通核心原理并上线 Voice Agent |
| **Track C** | 传统语音 DSP 或纯文本 LLM 工程师 | `2～4 周` | 跳过已熟基础，直攻跨界高发盲区 |
| **Track D** | 算法研究员、全栈技术主力 | `10～14 周` | 掌握前沿专题、高阶推导与多卡复现 |

对照下方图 143 的地铁线路图，可以一眼看清四条轨道如何跨过或停留在线性数学关卡之上：

![图143 全书四条阅读轨道与四关卡线性数学阶梯地铁图](../figures/fig143_concept_quickstart_tracks_map.png)

读图 143 时，按三步即可快速为自己选定路线：

1. **先看纵列四块背景色区**：从左到右依次对应关卡 1A（采样·分贝·熵）、关卡 1B（STFT·Conv1D·注意力）、关卡 2a/2b（RVQ·CTC·OT-CFM·多流）与关卡 3（附录 C 高阶数学与前沿专题），每一色块向上支撑它所框住的章节站点。
2. **再看横向四条彩色地铁线与虚线拱桥**：实心彩圈代表必停精读站点，虚线拱桥代表首遍可安全跳过。Track A（红橙线）读完第 1 章便越过底层编解码直奔第 9/10/15 章选型账本；Track B（深绿线）贯通主干后首遍跳过第 17～20 章直达 HB-07 实战（该站中的附录 C 核验仅面向 Track D）；Track C（蓝线）跳过已熟入门直攻跨界盲区；Track D（紫线）全程零跳读。
3. **最后落点起步**：在左侧四张卡片里选定与你时间预算匹配的一条轨道，只需按沿线色块顺序通关对应数学关卡，不必一上来硬啃全书。

### Track A · 周末全景速览（6～8 小时）

- **第一步（1 小时）**：跑通[入门前哨](00a_quickstart.md)，亲手体验 Lab 1 与 Lab 4，感受码率压缩与一秒延迟墙。
- **第二步（3 小时）**：按[第 0 章 Track A 约 45 分钟直觉指引](00_math-foundations.md#sec-0-1)抓牢关卡 1A 核心结论（首遍跳过折叠证明），读完[第 1 章](01_problem-definition.md)，建立五类模型、速率鸿沟与六大范式的清晰心智模型。
- **第三步（3 小时）**：重点精读[第 9 章 §9.1–§9.2](09_full-duplex-dialogue.md#sec-9-1)、[第 10 章 §10.1 与 §10.4](10_voice-agent-engineering.md#sec-10-1)、[第 11 章 §11.2](11_data-engineering-and-multimodal-pretraining.md#sec-11-2) 与[第 15 章](15_evaluation-benchmarks-selection.md)。
- **完成后交付**：能独立区分六大架构范式，核算三档 V2V 延迟与每分钟通话成本，识别四条评测红线与开源许可雷区。

### Track B · 核心算法与 Voice Agent 主线（约 6 周）

- **第 1 周（打底）**：完成[入门前哨](00a_quickstart.md) → 关卡 1A → [第 1 章](01_problem-definition.md) → 关卡 1B → [第 2 章](02_acoustic-frontends-ssl.md)。
- **第 2～3 周（编解码、单流听说与多流合脑）**：随[第 3 章](03_neural-codecs-tokenizers.md)就地通关关卡 2a（VQ/RVQ/FSQ），再按认知梯度依次读通[第 4 章（单流 ASR 与 CTC）](04_asr-translation-speaker.md) → [第 5 章（单流 TTS 与一维 OT-CFM）](05_tts-speech-generation.md) → [第 6 章（多流全模态 Delay Pattern 与 TMRoPE）](06_multistream-omni-architectures.md)并读完第 7～8 章（首遍跳过 `[★★]` 进阶小节）。
- **第 4～5 周（全双工、后训练、部署与评测安全）**：按物理顺读依次精读[第 9 章（五态全双工与端点/打断物理量）](09_full-duplex-dialogue.md) → [第 10 章（Voice Agent 系统工程）](10_voice-agent-engineering.md) → [第 11 章（数据治理与多模态预训练）](11_data-engineering-and-multimodal-pretraining.md) → [第 12 章（多模态防遗忘 SFT 与离线偏好）](12_multimodal-sft-and-preference.md) → [第 13 章（在线音频 RL 与 DuplexPO）](13_audio-reinforcement-learning.md) → [第 14～16 章（流式部署、评测红线与安全门禁）](14_streaming-serving-edge.md)，并联动研读[第 3 章 §3.3.4（中文声调）](03_neural-codecs-tokenizers.md#sec-3-3-4)、[第 4 章 §4.2.5（语码转换）](04_asr-translation-speaker.md#sec-4-2-5)与[§4.3（同声传译）](04_asr-translation-speaker.md#sec-4-3)。
- **第 6 周（实战闭环）**：配合[附录 A/B](21_appendix-symbols-math.md) 巩固排障，按 [HB-07 毕业实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)上线实时 WebRTC Voice Agent 与全模态 LoRA（首遍跳过附录 C）。

<a id="omni-mini-14d"></a>

> **🚀 零基础 14 天零 GPU 快速通关课表与 9 站 `Omni-Mini` 造物贯通线**（适合希望两周内用纯 CPU/NumPy 亲手串起完整语音智能体主干的初学者，首遍自动跳过折叠推导与 `[★★]` 选读节）：
>
> - **Day 1–2（信号尺子与问题版图）**：`Overview` → `Quickstart` → [第 0 章 · 站 1a](00_math-foundations.md#omni-mini-1a)（PCM 量化与因果注意力）→ [第 1 章](01_problem-definition.md)（速率墙与反讽坍塌）。
> - **Day 3–4（听觉前端与离散码本）**：[第 2 章 · 站 1b](02_acoustic-frontends-ssl.md#omni-mini-1b)（卷积感受野与降采样）→ [第 3 章 · 站 2](03_neural-codecs-tokenizers.md#omni-mini-2)（RVQ 码本与 `Lab 01`）。
> - **Day 5–7（先单流听说，后双脑合流）**：[第 4 章 · 站 3](04_asr-translation-speaker.md#omni-mini-3)（单流 CTC 听写）→ [第 5 章 · 站 4](05_tts-speech-generation.md#omni-mini-4)（1D OT-CFM 发声与 `Lab 03`）→ [第 6 章 · 站 5](06_multistream-omni-architectures.md#omni-mini-5)（Delay Pattern / 3D TMRoPE 与 `Lab 02`）。
> - **Day 8–10（声学推理、全双工与端到端 Agent 里程碑）**：第 7–8 章核心节（`TSR` 与 `ITU-R BT.1359`）→ [第 9 章 · 站 6](09_full-duplex-dialogue.md#omni-mini-6)（五态全双工与 `Lab 04`）→ [第 10 章 · 站 7](10_voice-agent-engineering.md#omni-mini-7)（`played_ms` 幻影回滚 + **直通 `HB-07 Stage A` 6 脚本闭环**）。
> - **Day 11–12（数据清洗、防遗忘微调与音频 RL）**：第 11 章清洗漏斗 → [第 12 章 · 站 8a](12_multimodal-sft-and-preference.md#omni-mini-8a)（语音税回放膝点与 DPO）→ [第 13 章 · 站 8b](13_audio-reinforcement-learning.md#omni-mini-8b)（`§13.1–13.2.1` GRPO 直觉与 `Lab 05`）。
> - **Day 13–14（流式量化部署与上线合规签收）**：[第 14 章 · 站 9a](14_streaming-serving-edge.md#omni-mini-9a)（帧移 RTF、异构量化与 `Lab 06`）→ [第 15 章 · 站 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b)（四条评测红线与四层商用许可签收）+ 第 16 章安全护栏与[附录 B](22_appendix-guide.md)排障树。

### Track C · DSP / LLM 双背景直通（2～4 周）

- **如果你来自语音 DSP / 麦克风阵列背景**：扫读第 0 章采样与 STFT/Mel（§0.1.1–0.1.2、§0.2.1–0.2.2），精读卷积、注意力与 RoPE（§0.2.3～0.2.5）；主干直攻第 3、5、6、9～14 章，再读[第 18 章](18_spatial-array-enhancement-bridge.md)无缝衔接《麦克风阵列信号处理》，最后用 [HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)落地。
- **如果你来自纯文本 LLM 背景**：扫读第 0 章概率、交叉熵与标准注意力（§0.1.3–0.1.4、§0.2.4），精读采样混叠、STFT/Mel、一维 RoPE（§0.1.1–0.1.2、§0.2.1–0.2.2、§0.2.5）；主干直攻第 1～6、9～14 章与 [HB-07](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)，重点填补音频带宽截断、KV 带宽墙、声码器 INT4 蜂鸣与声调坍塌等跨界盲区。

### Track D · 前沿深研与毕业实战（10～14 周）

- **主干夯实**：完整走完 Track B 全量内容与零 GPU 核复算，展开第 0 章全部推导抽屉并补齐各章标注 `[★★]` 的进阶推导小节。
- **高阶数学与四大专题**：逐节研读[附录 C 关卡 3](23_appendix-advanced-math.md) 全部六大工具箱，依次深潜[第 17～20 章](17_continuous-and-diffusion-audio-lm.md)四大前沿扩展专题。
- **工程复现**：结合全部 [8 篇源码与实战手册](../codes/chapters/ch00/research/README.md)与上游仓库快照，完成多卡训练、流式引擎剖析与全栈生产级故障排查。

---

<a name="sec-4"></a>

## 4. 26 篇各章学习目标：读完这章你能解决什么问题

不确定某一章是否值得花时间？下面用最平实的语言列出全部 26 篇主文档各自解决的真实问题与读完后的直接收获。

### 导读、前哨与奠基篇（`00_overview` ～ 第 1 章）

- **[导读 · `00_overview.md`](00_overview.md)**（本页）：用一张图和四条路线建立全局坐标系，帮你决定先听什么、先跑什么、哪些章节可以放心跳过。
- **[入门前哨 · `00a_quickstart.md`](00a_quickstart.md)**：15 分钟内配好零 GPU Python 环境，亲眼验证 6,000 倍速率落差与反讽级联坍塌，亲手跑通波形 → 梅尔谱 → 残差量化 → 延迟预算完整代码并导出元音试听。
- **[第 0 章 · 声音信号、信息论与序列注意力按需基石](00_math-foundations.md)**：动手算采样率、熵、短时频谱、卷积感受野与旋转位置内积，支持 45 分钟直觉首通与四大重证明折叠精读，再用章末索引定位量化、CTC、流匹配与多流延迟的主讲节。
- **[第 1 章 · 问题定义与六大架构范式](01_problem-definition.md)**：回答“为什么要从传统级联走向原生全模态”。读完后，你能精准界定五类语音模型边界，算清 6,000 倍速率鸿沟带来的上下文爆炸，并解释为什么给大模型加语音会诱发“语音税”掉智。

### 听觉前端与神经编解码篇（第 2 ～ 3 章）

- **[第 2 章 · 听觉前端、自监督编码器与跨模态投影](02_acoustic-frontends-ssl.md)**：讲清声音怎样被翻译成大模型读得懂的连续特征。读完后，你能手算 STFT 帧率与卷积感受野，辨别语音与通用音频自监督编码器分工，并为长音频挑选不爆显存的投影适配器。
- **[第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器](03_neural-codecs-tokenizers.md)**：解决“怎么把声音压到每秒 12.5 帧离散 token，还能不卡顿、不爆音地还原出来”。读完后，你能排查码本坍塌、理解语义-声学解耦，并用 Hann OLA 消除流式分块“咔哒”声。

### 单流听说、多流全模态与生成任务篇（第 4 ～ 8 章）

- **[第 4 章 · 语音识别、后处理文本层、同声传译与说话人智能](04_asr-translation-speaker.md)**：先把单流“声音转文字”打透，打通从离线高精度转写到实时字幕与多人会议记录的全链路（其中 §4.3 同传与 §4.4 说话人智能标为 `[★★]` 进阶选读）。读完后，你能对比 CTC/RNN-T/LLM-ASR，设计低抖动流式字幕并治理中文叠字与反文本正则化（ITN）。
- **[第 5 章 · 语音合成、零样本克隆与对话式发声](05_tts-speech-generation.md)**：再把单流“文字变声音”讲透，承接上一章 ITN 的镜像前处理（G2P），拆解现代 TTS 如何仅凭 3 秒参考音克隆音色并自然插入呼吸与笑声。读完后，你能从零推导一维最优传输条件流匹配（OT-CFM）与无分类器引导（CFG），避免高 CFG 破音。
- **[第 6 章 · 多流自回归与全模态主干架构](06_multistream-omni-architectures.md)**：在单流听、说都了然于胸后，解决文字、多层语音码本与视频帧率不同步的“合脑”难题。读完后，你能对比展平、并行、Delay Pattern 与 RQ-Transformer 的步数代价，理解 Thinker–Talker 解耦，并对比 3D TMRoPE 的 40 ms（Qwen2.5-Omni）与 80 ms（Qwen3-Omni）时钟。
- **[第 7 章 · 通用音频理解、情感副语言、声学推理与机理可解释性](07_audio-understanding-reasoning.md)**：解决“模型听见了却没听懂潜台词”的难题。读完后，你能理解跨模态对齐、反讽语气识别，明白音频思维链为何会越想越错（倒置扩展），并用探针与稀疏自编码器定位幻觉。
- **[第 8 章 · 音乐、音效、原生音视频生成与指令分离](08_music-sfx-av-generation.md)**：把第 5 章的一维流匹配扩展到完整听觉与音画世界。读完后，你能读懂音频 DiT 调制机理、长曲节拍防漂移、原生音视频同步生成，以及按文字或画面提示分离任意音轨的思路。

### 全双工对话、后训练对齐与生产安全篇（第 9 ～ 16 章）

- **[第 9 章 · 全双工对话、轮次预测与自然打断](09_full-duplex-dialogue.md)**：揭秘语音助手如何做到“边听边说、礼貌不抢话、一喊就停”。读完后，你能设计五态全双工对话机，用语义端点替代呆板静音计时，并区分附和词与真实插话。
- **[第 10 章 · 端到端 Voice Agent 系统工程与成本经济学](10_voice-agent-engineering.md)**：把模型真正搬上电话网和浏览器。读完后，你能对比 WebRTC 与 WebSocket 抗丢包表现、实现按已播毫秒回滚历史、排查蓝牙窄带音质暴跌，并算清每分钟 API 与自建显卡盈亏线。
- **[第 11 章 · 音频数据工程、数据集治理与多模态预训练](11_data-engineering-and-multimodal-pretraining.md)**：回答“高质量音频语料从哪来、怎么混配才不遗忘文本能力”。读完后，你能搭建多阶段音频清洗去重漏斗，执行四层许可门禁，并设计文本回放比例与四模态预训练课程。
- **[第 12 章 · 多模态指令微调、反遗忘防线与离线偏好优化](12_multimodal-sft-and-preference.md)**：解决后训练第一道难关——如何教会模型遵循语音指令而不丢失文本推理智商。读完后，你能部署五大反遗忘防线、实现 `varlen` 零泄漏序列打包，并化解离线 DPO 时长抢读陷阱（SimPO / KTO）。
- **[第 13 章 · 在线音频强化学习、流匹配策略优化与全双工对齐](13_audio-reinforcement-learning.md)**：从三页极简 MDP 起步攻克在线强化学习。读完后，你能化解 GRPO 零方差坍塌、用 GSPO 稳住稀疏 MoE 路由抖动、平衡 DiffRO 与 Flow-GRPO，并用 DuplexPO 关键窗优化全双工插话退让。
- **[第 14 章 · 流式推理引擎、少步蒸馏、异构量化与端侧部署](14_streaming-serving-edge.md)**：把几十亿参数塞进有限显存并跑出高并发。读完后，你能画清 Prefill 与 Decode 阶段的 Roofline 瓶颈，应用阶段解耦与 2 步流匹配蒸馏，并按三子系统异构量化守住声码器音质。
- **[第 15 章 · 数据集、定量榜单、评测红线与系统选型验收](15_evaluation-benchmarks-selection.md)**：帮你练就识别水分榜单与法律雷区的火眼金睛。读完后，你能执行四条评测红线，在同口径前沿矩阵上做多目标权衡，并按四层许可审计做出稳妥的商业选型。
- **[第 16 章 · 音频安全越狱、局部伪造定位、神经水印与合规治理](16_safety-watermarking-privacy.md)**：守住生产上线前的最后一道安全门禁。读完后，你能辨识声学越狱与局部拼接伪造，理解波形水印为何会被编解码洗白而潜空间水印能存活，并对照全球音频合规要点。

### 四大前沿专题与附录工具箱（第 17 ～ 20 章、附录 A/B/C）

- **[第 17 章 · 扩展专题 Ⅰ：无 Tokenizer 连续潜空间与离散扩散音频语言模型](17_continuous-and-diffusion-audio-lm.md)**：探索离散量化之外的下一代路线。读完后，你能明白为何连续自回归需要噪声注入稳态，以及离散掩码扩散与块扩散如何兼顾并行编辑与流式输出。
- **[第 18 章 · 扩展专题 Ⅱ：空间音频、麦克风阵列前端衔接与生成式语音增强](18_spatial-array-enhancement-bridge.md)**：回答“前端降噪为何反而让识别率变差”。读完后，你能评估观测回混对听感与识别的影响，理解一阶全景声（FOA）三维方位与单声道坍缩，并用梳状滤波模型解释开放式助听器示例中小于 5 ms 的处理预算。
- **[第 19 章 · 扩展专题 Ⅲ：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA](19_embodied-av-avatars-gui-agents.md)**：把声音接入画面、屏幕操控与物理机器人。读完后，你能掌握唇形同步容差窗口、长时音画时钟漂移校准，以及机械臂接触听觉与语音急停。在第 19 章的算例中，小于 50 ms 的预算只用于本地检测，实际停止还需计入采帧、控制总线与减速时间。
- **[第 20 章 · 扩展专题 Ⅳ（跨学科选修）：无障碍临床病理、神经脑机语音与生物工业声学](20_clinical-neuro-and-scientific-acoustics.md)**：检查静音端点会不会误切口吃停顿，讨论脑机无声语音、鸟鸣混叠与工业轴承异响诊断的证据边界。
- **[附录 A · 全局符号、张量轴序、双语词典与数值陷阱](21_appendix-symbols-math.md)**：常备案头词典。遇到陌生记号、跨开源仓张量维度转置或归一化公式打架时，直接翻表对照。
- **[附录 B · 领域地图、六级排障树与综合实战规格](22_appendix-guide.md)**：线上值班救火手册。出现首响飙升、回声自打断、金属电流声或识别掉点时，按六级排障树逐层定位根因。
- **[附录 C · 关卡 3 高阶数学工具箱](23_appendix-advanced-math.md)**：独立存放音频强化学习、离散扩散、对比学习与空间声学等高阶证明，读到对应前沿章节时再按需直查。
---

<a name="sec-5"></a>

## 5. 全书 169 张插图视觉导航地图

全书共配有 **169 张中英双语编号图**，其中 `图 0`～`图 4`、`图 6`～`图 87`（含 `80b / 82b`）加 `图 155`～`图 164` 共 99 张纯 NumPy 定量仿真与实测曲线图，`图 88`～`图 154` 与 `图 165`～`图 167` 共 70 张架构与机理概念图。

**初学者三句读图心法**：① 读**架构与机理图**时，先找输入和输出，顺着箭头看数据尺寸怎样一步步缩小；② 读**定量曲线图**时，先扫横纵轴单位、是否采用对数刻度以及红色红线/阈值位置；③ 读**对比图**时，先找拐点、交叉点和失效边界，再回正文看公式推导。下表按五个阶段汇总全部 169 张插图的分布与读图抓手：

| 篇段范围 | 配图总数 | 各章图号分布与核心视觉抓手 |
|---|---:|---|
| **导读、前哨与第 0～1 章**（4 篇） | 16 张 | 导读（图 0、143，2 张）、前哨（图 165，1 张）、第 0 章（图 1～4、88～90、145，8 张）、第 1 章（图 6～8、93～94，5 张）：速率对数轴、四轨地铁图、采样/STFT/GQA/RoPE 与六大范式拓扑 |
| **第 2～3 章：前端与编解码**（2 篇） | 19 张 | 第 2 章（图 9～13、95～97，8 张）、第 3 章（图 14～19、80、91、98～100，11 张）：HTK/Slaney 梅尔、SSL 感受野、STE/RVQ/FSQ、普通话四声基频与因果声码延迟 |
| **第 4～8 章：听说、多流与生成**（5 篇） | 47 张 | 第 4 章 ASR（图 25～29、80b、104～106、144，10 张）、第 5 章 TTS（图 30～34、92、107～109、147，10 张）、第 6 章多流主干（图 20～24、101～103、146、152，10 张）、第 7 章推理（图 35～39、110～112、161，9 张）、第 8 章音乐音画（图 40～44、113～115，8 张） |
| **第 9～16 章：全双工、后训练、部署评测与安全**（8 篇） | 56 张 | 第 9 章全双工（10 张）、第 10 章 Voice Agent（8 张）、第 11 章数据预训练（6 张）、第 12 章 SFT/离线偏好（3 张）、第 13 章在线 RL/DuplexPO（6 张）、第 14 章解耦量化（9 张）、第 15 章评测红线（7 张）、第 16 章安全水印（7 张） |
| **第 17～20 章与附录 A/B/C**（7 篇） | 31 张 | 第 17 章连续/扩散（6 张）、第 18 章空间阵列（7 张）、第 19 章数字人具身（5 张）、第 20 章临床与科学声学（5 张）、附录 A/B/C（图 83～87、140～142，8 张） |

---

<a name="sec-6"></a>

## 6. 贯穿全书的十条核心概念主线

26 篇文档看似庞大，其实围绕十条反复出现的核心主线展开。阅读任何一章时，都可以顺手把它挂回这十条主线之一：

1. **三阶速率压缩主线**：原始波形（16～48 kHz）→ 梅尔谱（100 Hz）→ 编码器/编解码器（50～12.5 Hz）→ 自然文本语义（~4 tok/s）。第 1 章量化鸿沟，第 2～3 章动手压缩，第 14 章用动态剪枝再削长音频计算量。
2. **因果约束与流式延迟主线**：只要想“边说边播”，就不能偷看未来帧。这条线从第 0 章因果卷积、第 3 章 Hann OLA 与因果声码器，一路穿到第 4 章流式字幕、第 9 章全双工与第 18 章 5 ms 助听器延迟红线。
3. **模态鸿沟与“语音税”防遗忘主线**：直接把语音灌进纯文本大模型，推理智力往往大幅下滑。第 1 章定义语音税，第 6 章用 Thinker–Talker 双系统隔离，第 11～13 章用文本回放与关键窗口掩码守住语言智力。
4. **量化误差与失真权衡主线**：从第 0 章 PCM 位深，到第 3 章 RVQ/FSQ 码本深度与声调基频坍塌，再到第 14 章三子系统异构量化保护声码器尾段，核心都在回答“省下的比特到底牺牲了哪部分听感”。
5. **多模态时空对齐主线**：不同模态帧率各异时怎么放进同一条序列？第 6 章对比展平、并行、Delay Pattern、RQ-Transformer 与 3D TMRoPE，第 8 章与第 19 章进一步延伸至音画同步与多时钟锁相。
6. **生成范式演化主线**：语音与音频生成沿着“离散自回归 → OT-CFM 直线流匹配 → 少步蒸馏 → 无 Tokenizer 连续与离散扩散”持续演进，贯穿第 5、8、14、17 章。
7. **全双工时序与状态回滚主线**：让 AI 像人一样聊天，需要“前端 AEC 压回声 → 语义端点判断说完没有 → DUAL 态放行附和词 → 真实插话 150 ms 收声并按已播毫秒裁剪历史”四环紧扣（第 9～10 章）。
8. **数据治理与奖励对齐主线**：模型上限先由数据纯度决定（第 11 章清洗去重），再靠后训练对齐补齐表达力与克制感（第 13 章讨论 GRPO 零方差坍塌、DiffRO 在低温下的梯度方差增大与单 WER reward hacking）。
9. **评测红线与工程经济主线**：任何漂亮分数都要先过四条评测红线与四层许可审查（第 15 章），再代入每分钟通话成本、GPU 显存带宽与盈亏平衡公式检验能否真正上线（第 10、14 章）。
10. **物理世界与长尾人群边界主线**：真实语音不在安静录音棚里。第 16、18、19、20 章把模型拉回混响房间、对抗伪造、物理机器人、口吃病理与自然界声景，补全真实落地的最后一公里。

---

<a name="sec-7"></a>

## 7. 动手复现与全书 18 章 112 段试听音频地图

先按[入门前哨](00a_quickstart.md)配好 `.venv` 虚拟环境，在仓库根目录执行下面三条命令即可核验本地纯 NumPy 实验台；Windows PowerShell 中将 `.venv/bin/python` 换为 `.\.venv\Scripts\python.exe` 即可：

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v
```

全部 338 道零 GPU 练习的入口与运行命令见[代码目录说明](../codes/chapters/README.md)与 [HB-05 练习与音频手册](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md)。

<a id="audio-assets"></a>

### 全书 18 章 112 段试听音频总表（按可听见的失效现象检索）

> **试听安全提示**：打开任意 `.wav` 文件前请先调低设备音量——纯音、爆音、高 CFG 削波、INT4 蜂鸣与工业异响的体感响度明显高于普通人声；双声道全双工（第 9 章）与双耳 3D 空间声场（第 18 章）建议佩戴耳机听辨。

课程首页 [反例展区](https://nanless.github.io/omni-language-model-tutorial/site/#course-cases) 精选了 **4 组 A/B 试听（8 段 WAV）** 供零门槛快速入门；下表把全书 **18 个章节共 112 段确定性对照音频** 合并为一张速查总表（注：第 4/5/6 章对应的代码与音频资产包保持冻结目录名 `ch05` / `ch06` / `ch04`，以确保跨版本脚本与哈希长期兼容）：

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
| 第 13 章 | 4 | 单 WER reward hacking 机械腔 vs. 韵律守卫；GRPO 路由抖动 vs. GSPO 平稳 | [第 13 章](13_audio-reinforcement-learning.md) · [`ch10 清单`](../codes/chapters/ch10/audio/MANIFEST.json) |
| 第 14 章 | 8 | 声码器 INT4 金属电流蜂鸣、W4A4 擦音发糊与 2 步扩散坍缩 | [第 14 章](14_streaming-serving-edge.md) · [`ch13 清单`](../codes/chapters/ch13/audio/MANIFEST.json) |
| 第 16 章 | 8 | 局部拼接伪造、高频对抗扰动、环境提示注入与不可察觉水印 | [第 16 章](16_safety-watermarking-privacy.md) · [`ch17 清单`](../codes/chapters/ch17/audio/MANIFEST.json) |
| 第 17 章 | 6 | 连续自回归无稳态后半段撕裂漂移 vs. 稳态，以及离散扩散少步伪影 | [第 17 章](17_continuous-and-diffusion-audio-lm.md) · [`ch16 清单`](../codes/chapters/ch16/audio/MANIFEST.json) |
| 第 18 章 | 8 | 过度降噪“水下冒泡”音乐噪声、双耳左右声像与单声道坍缩、助听器空罐梳状回声 | [第 18 章](18_spatial-array-enhancement-bridge.md) · [`ch15 清单`](../codes/chapters/ch15/audio/MANIFEST.json) |
| 第 19 章 | 4 | 视觉节拍驱动的唇形滞后 120 ms、机械臂接触滑移与车间语音急停 | [第 19 章](19_embodied-av-avatars-gui-agents.md) · [`ch18 清单`](../codes/chapters/ch18/audio/MANIFEST.json) |
| 第 20 章 | 10 | 普通话四声拉平坍塌、口吃阻塞、呼吸音、高频鸟鸣混叠与轴承故障异响 | [第 20 章](20_clinical-neuro-and-scientific-acoustics.md) · [`ch19 清单`](../codes/chapters/ch19/audio/MANIFEST.json) |

除上述 112 段合成对照外，仓库另收录 9 段独立真人朗读切片（见[真人语音清单](../assets/audio/real_voice/MANIFEST.json)），完整信号核验脚本与离线配对盲听协议见[试听资产核对指南](../docs/audio-listening.md)。

---

<a name="sec-8"></a>

## 8. 初学者高频常见问题（FAQ）

**零 GPU、只有普通笔记本电脑能不能学完整本书？**

完全可以。全部 26 篇主文档、6 个免安装浏览器实验室、112 段试听音频、36 套纯 NumPy 算法内核（58 个源码文件）与 338 道可运行练习都可以在普通 CPU 笔记本上秒级跑通。只有想亲手微调几十亿参数大模型或部署高并发服务时，才需要参照 [HB-01～HB-07 源码手册](../codes/chapters/ch00/research/README.md) 租用云端 GPU。

**数学或信号处理基础薄弱，从哪一节开始最稳妥？**

不要一上来硬啃第 0 章全篇。先用浏览器听首页 4 组反例、跑通[入门前哨](00a_quickstart.md)，再按[第 0 章关卡 1A（§0.1）](00_math-foundations.md#sec-0-1)的直觉主线直接进入[第 1 章](01_problem-definition.md)（4 段重证明折叠抽屉首遍可先跳过）；准备学第 2 章时再读关卡 1B（§0.2），进入第 3～6 章时则直接在主讲节就地学习关卡 2a/2b（索引见[第 0 章 §0.3.1](00_math-foundations.md#sec-0-3-1)）。每一关都配了小数字手算例，首遍直接跳过[附录 C](23_appendix-advanced-math.md)即可。

**我只关注工程选型或 Voice Agent 落地，只看哪几章最划算？**

直接走 **Track A（周末全景速览）**：先看[入门前哨](00a_quickstart.md)与[第 1 章](01_problem-definition.md)，再精读[第 9～10 章](09_full-duplex-dialogue.md)（全双工交互、WebRTC 传输与成本）、[第 14 章 §14.2–§14.3](14_streaming-serving-edge.md#sec-14-2)（解耦部署与量化红线）和[第 15 章](15_evaluation-benchmarks-selection.md)（评测与选型树），线上排错随时翻[附录 B §22.3](22_appendix-guide.md#sec-22-3)。

**中文版和英文版怎么配合使用最高效？**

每篇文档顶部都有一键中英切换栏，全书 26 篇主文档、8 篇手册、169 张图与 6 个实验室保持逐节、逐公式、逐题编号同步。日常精读概念和推导建议看中文版，遇到需要写论文、读上游英文源码或查专业缩写时，切到英文版，或查阅[附录 A 双语词典](21_appendix-symbols-math.md)与[151 词双语术语表](../docs/glossary.md)即可精准对应。

**不同论文里的 WER、MOS、UTMOS 分数能直接比高低吗？**

不能直接排高低。文本归一化规则不同（如是否保留标点或拆数字）就能让同一模型的字错率差出数个百分点；打分听众面板不同也会造成 MOS 整体漂移；客观代理分数更存在天花板压缩。横向对比前，务必按[第 15 章四条评测红线](15_evaluation-benchmarks-selection.md)对齐测试集、归一化器与同口径预算。

**图片看不到或公式没有正常渲染怎么办？**

请保持仓库原有目录结构在本地打开，避免把单个 Markdown 文件单独复制到其他路径导致相对图片路径失效。离线阅读推荐直接用浏览器打开本地静态课程站 [`site/index.html`](../site/index.html) 或阅读合订本 PDF [`dist/omni-lm-tutorial.pdf`](../dist/omni-lm-tutorial.pdf)，两者均内置离线矢量公式（SVG）排版，无需联网即可清晰显示所有公式与图表。

---

<a name="sec-9"></a>

## 9. 第一周动手起手清单

- [ ] **第 1 天**：调低音量，在课程首页听完 4 组 A/B 失效对照，并打开 Lab 1 与 Lab 4 亲手触发“普通话四声坍塌”和“咖啡馆误打断”。
- [ ] **第 2 天**：跟着[入门前哨（`00a`）](00a_quickstart.md) 5 分钟配好 `.venv`，运行 `.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav`，亲耳听见自己用 NumPy 合成的 `first_vowel.wav` 四元音波形。
- [ ] **第 3 天**：动手完成入门前哨的 4 个“改一行代码验证规律”小实验，并在第 3 节中为自己选定 **Track A / B / C / D** 之一。
- [ ] **第 4 天**：按顺序读完[第 0 章关卡 1A（§0.1）](00_math-foundations.md#sec-0-1)，跑通 `.venv/bin/python -m codes.chapters.ch00.chapter00_exercises` 核对输出。
- [ ] **第 5 天**：通读[第 1 章](01_problem-definition.md)，用自己的话讲清楚“6,000 倍速率鸿沟”、“六大范式区别”以及“什么是语音税”。
- [ ] **第 6 天**：若走 Track A，直接跳读第 9～10 章与第 15 章；若走 Track B/C，推进到[第 0 章关卡 1B（§0.2）](00_math-foundations.md#sec-0-2)与[第 2 章](02_acoustic-frontends-ssl.md)。
- [ ] **第 7 天**：把[附录 A（符号表）](21_appendix-symbols-math.md)与[附录 B（排障树）](22_appendix-guide.md)加入浏览器书签，随时边读边查，开启系统学习。

---

> 📄 本篇信息：配图 2 张（图 0、图 143） ｜ 下一篇：[入门前哨：15 分钟零 GPU 上手](00a_quickstart.md) ｜ [第 0 章：声音信号、信息论与序列注意力按需基石](00_math-foundations.md) ｜ [附录 C：高阶数学工具箱](23_appendix-advanced-math.md)
