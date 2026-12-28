# 全模态与语音语言模型教程 · 导读与课程大纲

🌐 **简体中文** ｜ [English](../chapters_en/00_overview.md)

> **阅读节奏**：精读 15 分钟 · 试听 3 分钟 · 选轨 2 分钟（信息截止日期：2026-12-25）
>
> **式号说明**：式号是稳定锚点，不要求连续（个别章节有跳号，是为了保持跨章引用不变）。
>
> **LLM 工程师快速差分通道（Skip-to-Audio-Delta）**：如果你已熟悉 Transformer、GQA 与 KV Cache，可先扫完第 1 节的 `6,000×` 速率鸿沟与三档延迟账，再直接切入[第 1 章](01_problem-definition.md)与[第 2～3 章](02_acoustic-frontends-ssl.md)补齐声学前端、编解码与全双工增量；零基础或首次接触音频的读者，请按下方 4 周路线从前哨起步。

对着手机轻声说一句“帮我改签明早的航班”，语音助手不仅要听清字面，还要分辨你的焦急语气、背景里的登机广播，并在你突然插话改口时立刻停嘴。本书是一套面向零基础学习者、算法研究者与语音系统工程师的开源课程（对标 Stanford CS224S 课程节奏），从最基础的一维声波采样出发，按物理因果顺序讲清语音、通用音频与全模态语言模型的原理、训练与实时工程。

全书正文、零 GPU 实验脚本、14 套可听崩塌微玩具与 17 枚交互式浏览器工具（6 个综合实验室 + 11 枚分章微仿真器）均可在普通 CPU 笔记本上运行，不需要提前配显卡或下载大模型权重。学习中可随时配合[互动白话词典（glossary.html）](../site/glossary.html)、[全景生态与成本看板（ecosystem.html）](../site/ecosystem.html#tab-wizard)及统一命令行入口 `.venv/bin/python scripts/omni_lab.py list` 查阅术语、模型许可与代码。

![全书知识接力全景图：从 16 kHz 声波到实时全双工 Voice Agent](../figures/svg/svg_overview_roadmap.svg)

上方全景图按物理因果从左到右展开：先将 `16–24 kHz` 连续声波压成离散表征，再接入多流大模型主干实现听、说、看协同，最后落到实时全双工交互、后训练对齐与上线门禁。

---

<a name="sec-1"></a>

## 1. 这门课解决哪三道硬题

传统语音助手把“语音识别（ASR）→ 文本大模型（LLM）→ 语音合成（TTS）”三段串联，互动节奏像拿对讲机说话：你说完、等系统确认停顿、听写成字、思考再念出声。这种接力模式既会把笑声、反讽与停顿压成苍白的纯文字，又会叠加出超过一秒的冷场等待。

现代语音与全模态语言模型的核心任务，是同时解开下面图 0 呈现的三组底层矛盾：

![图0 模态速率鸿沟、RVQ 比特率失真与全双工延迟对比](../figures/fig00_omni_overview.png)

- **速率鸿沟（图 0 左栏）**：人类说话每秒大约吐出 `4` 个汉字（`4 tok/s`），但麦克风每秒要采下 `24,000` 个声压数字（`24 kHz` 原始波形）——声音序列比等长文字长出 `6,000` 倍。经过对数梅尔谱（`100 Hz`）、自监督语音编码器（`50 Hz`）与神经编解码器（`12.5 Hz`）逐级压缩，序列才缩回到大模型能承受的长度范围。
- **码率失真权衡（图 0 中栏）**：把连续声波压成离散编号时，多层残差量化（RVQ）呈现明显的边际收益递减。在 `25 Hz` 合成语音实验里，每多叠 1 层码本增加 `50 bps` 码率：第 1 层到第 2 层信噪比跃升 `+2.97 dB`（`3.35 → 6.32 dB`），而第 3 层到第 4 层仅多涨 `+1.45 dB`（`7.98 → 9.43 dB`），音质与码率必须折中。
- **实时交互延迟（图 0 右栏）**：真人面对面聊天的自然接话停顿大约是 `200 ms`。传统串行级联管线把静音判停（`300 ms`）、转写（`200 ms`）、大模型首词（`350 ms`）、合成首包（`220 ms`）与网络缓冲（`80 ms`）首尾相加，总延迟达 `1,150 ms`；原生端到端全双工去掉文本中转、边听边说，把首响压到 `320 ms`（快 `3.59×`）。

> 图 0 的信噪比曲线来自受控合成元音，仅用于隔离码率与误差趋势；真实模型榜单与同口径选型标准见[第 15 章](15_evaluation-benchmarks-selection.md)与[全景生态看板](../site/ecosystem.html#tab-sota)。

全书谈论端到端语音往返延迟（V2V）时，统一使用下表三档口径（生产级 P95 尾延迟拆分见[第 10 章](10_voice-agent-engineering.md#sec-10-1)与[附录 B](22_appendix-guide.md#sec-22-3)）：

| 延迟档位 | 代表总延迟 | 直观体感与系统特征 | 主要引用章节 |
|---|---|---|---|
| **传统未优化级联** | `1,150 ms`（含保守静音与网络/排队预算；单段中位数直加为 `785 ms`） | 对讲机式轮流发言，冷场停顿明显 | 图 0、`00a`、第 1、10 章 |
| **优化投机级联** | `370～410 ms` | 结合语义端点预测、大模型抢跑与子句流式合成明显提速 | 第 1 章、第 10 章 |
| **原生全双工 S2S** | 机内 `240 ms`，含 `80 ms` 网络后 `320 ms` | 打电话式边听边说，逼近人类约 `200 ms` 接话节拍 | 图 0、`00a`、第 1、9～10 章 |

> **3 秒咖啡馆订单语音穿全书 8 模块预览**（播放前请调低音量）：试听 [hero_zh_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav)（*“请帮我取消四十二号订单，嘶——算了，还是送到三楼咖啡馆吧。”*，`16 kHz` 单声道 `3.20 s`）。这一句贯穿全书 8 个模块：
>
> - **模块 0～2（前端、编解码与核心任务）**：听辨 `4×` 混叠与速率差，经 `100 Hz` 梅尔谱与 `12.5 Hz` 神经编解码压成离散码本，再用流式识别听写数字与词并由流匹配与多流主干生成回复。
> - **模块 3～4（推理与全双工交互）**：听懂句中停顿与反悔语气，在 `320 ms` 内全双工接话，并在真实插话时按 `150 ms` 工程红线收声（样音含淡出缓冲实测 `170 ms` 让权）。
> - **模块 5～8（对齐、部署与前沿实战）**：滤除咖啡馆人声底噪并用文本回放与音频 RL 对齐，用混合精度保护高频“嘶”擦音并过四红线门禁，最后衔接阵列增强、连续扩散与 `HB-07` 四营实战。

---

<a name="sec-2"></a>

## 2. 课程大纲：三卷结构与 26 篇主文档

全书按“零基础读懂原理 → 亲手跑通实验 → 按需查手册落地”组织为三套配套材料：**主干正文（26 篇）**负责物理直觉、零跳步推导与工程权衡；**独立习题册（`exercises/`）与 14 套微玩具**负责动手验证；**8 篇实战手册（`HB-00`–`HB-07`）**承载多卡训练配方与系统上线指引。

| 课程模块 | 章节入口 | 学完能解决的核心问题 |
|---|---|---|
| **模块 0 · 起步与听觉入口** | [导读](00_overview.md) · [入门前哨 `00a`](00a_quickstart.md) · [第 0 章 数学基石](00_math-foundations.md) · [第 1 章 问题定义与六大范式](01_problem-definition.md) | 10 分钟首听声音崩塌 + 15 分钟首个零 GPU 实验，补齐采样/STFT/卷积/注意力/RoPE 底座，算清速率差、KV 显存与语音税 |
| **模块 1 · 听觉前端与编解码** | [第 2 章 声学前端与 SSL](02_acoustic-frontends-ssl.md) · [第 3 章 神经编解码与 Tokenizer](03_neural-codecs-tokenizers.md) | 把连续波形压成 `50 → 12.5 Hz` 表征与离散码本，解决码本塌缩、四声拉平与分块咔哒爆音 |
| **模块 2 · 单流听说与全模态主干** | [第 4 章 识别与同传](04_asr-translation-speaker.md) · [第 5 章 语音生成与克隆](05_tts-speech-generation.md) · [第 6 章 多流全模态架构](06_multistream-omni-architectures.md) | 贯通 CTC 听写、OT-CFM 流匹配发声、Delay Pattern、3D TMRoPE 与 Thinker–Talker 双脑解耦 |
| **模块 3 · 听觉推理与音画生成** | [第 7 章 音频理解与推理](07_audio-understanding-reasoning.md) · [第 8 章 音乐音效与音画生成](08_music-sfx-av-generation.md) | 听出反讽、停顿与环境线索，避免声学幻觉，生成节拍稳定且画声同步的音乐与音效 |
| **模块 4 · 全双工与 Voice Agent** | [第 9 章 全双工对话](09_full-duplex-dialogue.md) · [第 10 章 Voice Agent 工程](10_voice-agent-engineering.md) | 区分轻声附和与真插话，实现 `150 ms` 停嘴红线（样音实测 `170 ms` 让权）、`played_ms` 精确记忆回滚与通话成本核算 |
| **模块 5 · 数据、微调与强化学习** | [第 11 章 数据与预训练](11_data-engineering-and-multimodal-pretraining.md) · [第 12 章 SFT 与离线偏好](12_multimodal-sft-and-preference.md) · [第 13 章 音频强化学习](13_audio-reinforcement-learning.md) | 清洗野生录音并靠文本回放防遗忘，化解 DPO 长度偏置与 GRPO 刷分机械腔 |
| **模块 6 · 流式部署、评测与安全** | [第 14 章 流式推理与量化](14_streaming-serving-edge.md) · [第 15 章 评测红线与选型](15_evaluation-benchmarks-selection.md) · [第 16 章 安全、水印与隐私](16_safety-watermarking-privacy.md) | 排查显存带宽墙并保护敏感声码器，用四条评测红线与四层许可门禁完成商用签收 |
| **模块 7 · 前沿专题（选修）** | [第 17 章 连续与扩散音频 LM](17_continuous-and-diffusion-audio-lm.md) · [第 18 章 空间声场与阵列](18_spatial-array-enhancement-bridge.md) · [第 19 章 具身音画与 GUI Agent](19_embodied-av-avatars-gui-agents.md) · [第 20 章 临床神经与科学声学](20_clinical-neuro-and-scientific-acoustics.md) | 探索无 Tokenizer 连续/扩散生成、5 ms 助听器延迟红线、机器人急停、病理语音与工业异响 |
| **模块 8 · 查阅附录与实战手册** | [附录 A 符号与轴序](21_appendix-symbols-math.md) · [附录 B 排障与路线](22_appendix-guide.md) · [附录 C 高阶证明](23_appendix-advanced-math.md) · [`HB-00`–`HB-07` 手册](../codes/chapters/ch00/research/README.md) | 随查符号消歧、线上六级排障树、高阶定理证明，以及端到端 Voice Agent 毕业实战（`HB-07`） |

---

<a name="sec-3"></a>

## 3. 4 周 4 作品里程碑与按需选轨

学语音大模型最怕一口气读几百页却听不出声。建议直接沿用下面这套 **4 周 4 作品里程碑路线**，每周用零 GPU 脚本做出一件看得见、听得着的小成品：

| 学习周次 | 主读章节 | 本周可交付微作品 | 核心检验动作 |
|---|---|---|---|
| **第 1 周 · 听觉诊断器** | `00a` → 第 0 章（关卡 1A→1B）→ 第 1 章 | 跑通 3.20 秒咖啡馆 Hero Clip 崩塌对比与四元音合成器 | 运行 `omni_lab.py doctor`、`toy 01 / 02` 与 `first_omni_lab`，讲清 6,000× 速率差与语音税 |
| **第 2 周 · 编解码与单流听说** | 第 2～5 章（首遍跳过 `[★★]` 选读） | 声学前端 + RVQ 码本 + CTC 听写 + OT-CFM 发声四段连跑 | 跑通 `toy 03–05` 与 Lab 1/3，听辨四声拉平、硬切咔哒与 CFG 过冲削波 |
| **第 3 周 · 多流合脑与双工对话机** | 第 6～10 章 | 同步双流延迟排布 + 五态全双工打断与 `played_ms` 回滚器 | 跑通 `toy 06–07` 与 Lab 2/4，验证附和词保流、150 ms 停嘴与回声防自打断 |
| **第 4 周 · 对齐、量化与上线签收** | 第 11～16 章 → `HB-07` | 防遗忘文本回放 + 异构量化护声码器 + 商用许可门禁单 | 跑通 `toy 08–14` 与 Lab 5/6，按 `HB-07 Stage A` 验收亚 400 ms Voice Agent 原型 |

如果你的时间窗口或背景与标准 4 周不同，可对照图 143 与下方精简选轨表切入（正文中带 `[★★]` 标记的小节与折叠证明首遍均可跳过，高阶数学按需查[附录 C](23_appendix-advanced-math.md)）：

![图143 全书四条阅读轨道与四关卡线性数学阶梯地铁图](../figures/fig143_concept_quickstart_tracks_map.png)

| 轨道 | 适用人群与投入 | 必读范围与直通重点 |
|---|---|---|
| **Track A · 速览与选型** | 架构师、技术负责人（`6 小时`） | `00a` → 第 0 章关卡 1A → 第 1、9～10、§11.2、§14.2～14.3、第 15 章 |
| **Track B · 零基础主线** | 初学者与系统工程师（`4～6 周`） | 按上方 4 周里程碑顺读第 0～16 章（含 §3.3.4 声调、§4.2.5 语码转换与 §4.3 同传）→ `HB-07` |
| **Track C · DSP / LLM 直通** | 已有信号处理或文本 LLM 经验（`2～4 周`） | 跳过已熟入门，直攻第 3、5～6、9～14 章（LLM 补第 1～2 章，DSP 补第 18 章）→ `HB-07` |
| **Track D · 前沿深研** | 算法研究员与全栈复现（`10～14 周`） | Track B 全量 + `[★★]` 进阶节 + 第 17～20 章 + 附录 C + `HB-00`–`HB-07` |

<a id="omni-mini-14d"></a>

> **两周紧凑速通指针（Omni-Mini 9 大主题站 · 12 处实操锚点）**：如果只有 14 天，可只做全书 9 大主题站共 12 处标有“Omni-Mini 贯通站”的纯 NumPy 填空与核心实验（其中站 1、站 8、站 9 各拆为 a/b 两处衔接节点）——依次串联[第 0 章 站 1a](00_math-foundations.md#omni-mini-1a)、[第 2 章 站 1b](02_acoustic-frontends-ssl.md#omni-mini-1b)、[第 3 章 站 2](03_neural-codecs-tokenizers.md#omni-mini-2)、[第 4 章 站 3](04_asr-translation-speaker.md#omni-mini-3)、[第 5 章 站 4](05_tts-speech-generation.md#omni-mini-4)、[第 6 章 站 5](06_multistream-omni-architectures.md#omni-mini-5)、[第 9 章 站 6](09_full-duplex-dialogue.md#omni-mini-6)、[第 10 章 站 7](10_voice-agent-engineering.md#omni-mini-7)、[第 12 章 站 8a](12_multimodal-sft-and-preference.md#omni-mini-8a)、[第 13 章 站 8b](13_audio-reinforcement-learning.md#omni-mini-8b)、[第 14 章 站 9a](14_streaming-serving-edge.md#omni-mini-9a)与[第 15 章 站 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b)，直接衔接 `HB-07`。

---

<a name="sec-4"></a>
<a name="sec-5"></a>

## 4. 统一实验入口、试听资产与第一周起手

按[入门前哨](00a_quickstart.md)建好轻量 `.venv` 后，所有章节实验、学生填空校验、微玩具与试听导览都由统一入口 [`scripts/omni_lab.py`](../scripts/omni_lab.py) 调度（Windows PowerShell 将 `.venv/bin/python` 换为 `.\.venv\Scripts\python.exe`）：

```bash
.venv/bin/python scripts/omni_lab.py doctor           # 10 秒全套环境与资产体检
.venv/bin/python scripts/omni_lab.py toy 01           # 听混叠怪音与 STFT 窗口拖尾
.venv/bin/python scripts/omni_lab.py toy 02           # 听 RVQ Q=1 金属电音与硬切咔哒
.venv/bin/python scripts/omni_lab.py list             # 查看 26 章与题号前缀映射
.venv/bin/python scripts/omni_lab.py check --progress # 查看动手填空通关进度
.venv/bin/python scripts/serve_site.py                # 启动本地 HTTP 206 预览站（支持音频拖动）
```

<a id="audio-assets"></a>

> **试听资产与安全提示**：全书随仓配备 **Audio Pack v2**（含 3.20 秒咖啡馆 Hero Clip、同句反讽/四情绪、立体声全双工与高频齿擦音场景）以及 18 章同增益对照 WAV，完整清单与离线盲听协议见 [`HB-05`](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md#sec-3) 与命令行 `.venv/bin/python scripts/omni_lab.py audio all`。点击任何音频播放前请先调低音量——纯音、爆音、高引导削波与 INT4 电流蜂鸣的体感响度明显高于普通人声；第 9 章双声道全双工与第 18 章双耳声场建议佩戴耳机。

### 学习前最常问的 4 个问题

- **只有普通 CPU 笔记本能学完吗？** 可以。26 篇正文、独立习题册、14 套可听微玩具与 17 枚浏览器交互工具（6 个综合实验室 + 11 枚分章微仿真器）全部在普通 CPU 上秒级运行；只有准备微调几十亿参数模型或压测高并发时，才需要按 [`HB-01`–`HB-07`](../codes/chapters/ch00/research/README.md) 租用云端 GPU。
- **数学或信号处理基础薄弱怎么起步？** 先听 4 组失效对照、跑通[入门前哨](00a_quickstart.md)的 `toy 01 / 02`，再只读[第 0 章关卡 1A](00_math-foundations.md#sec-0-1)的 4 节实数直觉直接进[第 1 章](01_problem-definition.md)；准备学第 2 章再补关卡 1B，高阶证明直接留到需要时查阅[附录 C](23_appendix-advanced-math.md)。
- **不同论文的 WER、MOS 与 UTMOS 为什么不能直接排高低？** 文本归一化口径差异能让同一识别器的字错率差出数个百分点，听测面板不同也会导致 MOS 整体漂移；跨论文对比前须先核对[第 15 章](15_evaluation-benchmarks-selection.md)的四条音频评测红线。
- **本地阅读看不到音频拖动条或交互模拟器怎么办？** 请保持完整仓库目录结构，不要把单个 Markdown 文件拷出浏览；在仓库根目录运行 `.venv/bin/python scripts/serve_site.py` 启动本地 HTTP 206 预览站（访问 `http://127.0.0.1:8877/site/index.html`），即可流畅拖动所有音频并展开内嵌微模拟器，离线合订本 PDF 亦内置完整矢量公式与多级书签。

### 第一周起手 5 步清单

- [ ] **第 1 步**：调低音量打开首页 [4 组精选 A/B 失效对照](../site/index.html#course-play)与 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)，先用耳朵建立失真与延迟体感。
- [ ] **第 2 步**：进入[入门前哨（`00a`）](00a_quickstart.md)配好 `.venv`，跑通 `omni_lab.py doctor` 与 `toy 01 / 02`。
- [ ] **第 3 步**：运行 `first_omni_lab --save-wav` 并亲手改 4 个参数，观察码率、帧率与首响延迟联动变化。
- [ ] **第 4 步**：通读[第 0 章关卡 1A](00_math-foundations.md#sec-0-1)的 4 节实数直觉，再直入[第 1 章](01_problem-definition.md)建立全书版图。
- [ ] **第 5 步**：收藏[互动白话词典](../site/glossary.html)、[全景生态看板](../site/ecosystem.html#tab-wizard)与[附录 B 排障树](22_appendix-guide.md)，正式推进第 2 周。

先不必急着背诵任何术语或公式。在接下来的[入门前哨](00a_quickstart.md)里，只需 10 分钟首听与环境体检、再花 15 分钟跑通你的第一段纯 NumPy 语音实验，就能亲耳听出一段 3.20 秒咖啡馆语音如何在错误采样与单层码本下彻底崩塌。准备好了，就翻到下一篇动手。

---

> 下一篇：[入门前哨：10 分钟听出声音崩塌与首个零 GPU 实验](00a_quickstart.md) ｜ [第 0 章：声音信号、信息论与序列注意力按需基石](00_math-foundations.md) ｜ [附录 C：高阶数学工具箱](23_appendix-advanced-math.md)
