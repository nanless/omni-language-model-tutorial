# 全模态与语音语言模型教程：从底层原理到 Voice Agent 工程实践

🌐 **简体中文** ｜ [English](README_EN.md)

[![Cutoff: 2026-12-08](https://img.shields.io/badge/Cutoff-2026--12--08-1F5A92)](reports/snapshots/2026-12.json) [![Code: MIT](https://img.shields.io/badge/Code-MIT-237263)](LICENSE) [![Docs: CC BY-NC-SA 4.0](https://img.shields.io/badge/Docs-CC%20BY--NC--SA%204.0-5A554D)](LICENSE-DOCS)

一套面向初学者、算法研究者与实时语音系统工程师的双语开源系统教材、零 GPU 实验台与交互式课程站，承袭《麦克风阵列信号处理》体例编写。初学音频与全模态大模型时，可先在浏览器里亲耳听低码率量化如何抹平普通话四声、感受级联与原生全双工超过一秒的延迟鸿沟，再用 **15 分钟入门前哨**跑通纯 NumPy 实验。第 0 章按关卡 1A、1B、2a、2b 补齐数学，附录 C 按需查阅；正文贯穿**编解码、多流主干、听觉与发声、全双工 Voice Agent、数据预训练与音频 RL、流式端侧部署**，并延伸至五大前沿专题。

**[🚀 15 分钟零 GPU 上手](chapters/00a_quickstart.md)** · **[在线交互式课程站 →](https://nanless.github.io/omni-language-model-tutorial/site/)** · **[🔊 在线试听与失效对照](https://nanless.github.io/omni-language-model-tutorial/site/#course-cases)** · **[▶ 零安装 Mel/RVQ 实验室](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html)** · **[中文合订本 PDF](dist/omni-lm-tutorial.pdf)** · [全书 25 篇导读目录](chapters/00_overview.md) · **[HB-07 端到端实战](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)** · **[English Edition](README_EN.md)**

**2 × 25 篇主文档 · 2 × 8 篇 Layer-2 源码手册 · 35 个零 GPU 纯 NumPy 内核 · 331 道可运行练习 · 2 × 143 张双语编号图 · 88 份分图数值核验报告 · 102 段确定性试听 WAV · 6 个免安装双语浏览器实验室 · 247 个全量锁定上游仓库**（另附 [15 分钟入门前哨](chapters/00a_quickstart.md)、按需进阶 [附录 C：高阶数学工具箱](chapters/21_appendix-advanced-math.md) 及 16 段 CC0/CC-BY 真实锚点规范）

代码采用 [MIT 许可证](LICENSE)，原创正文、研究手册与教学插图采用 [CC BY-NC-SA 4.0 许可证](LICENSE-DOCS)。克隆或下载仓库后，本地双语静态课程站 [`site/index.html`](site/index.html) / [`site_en/index.html`](site_en/index.html)（每站 33 页：25 篇正文 + 8 篇手册）与标签化 A4 合订本 PDF [`dist/omni-lm-tutorial.pdf`](dist/omni-lm-tutorial.pdf) / [`dist/omni-lm-tutorial-en.pdf`](dist/omni-lm-tutorial-en.pdf) 均内置离线 MathJax SVG 排版且零 CDN 依赖，直接用浏览器或阅读器打开即可完全离线阅读正文、公式并试听确定性音频。

> **信息截止日期：2026-12-08**。本书仅采用 2026-12-08 及之前公开发布的论文、模型、基准、代码快照与商业价格信息；该日期之后的模型发布、接口变更或价格调整不在覆盖范围内。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/course-cover-still.svg">
  <img alt="全模态与语音语言模型三步核心机制：左上方展示 24 kHz 连续波形经 100 Hz 梅尔谱与 Split-RVQ 压缩为 12.5 Hz 离散 token；左下方展示 Thinker–Talker 解耦架构、3D TMRoPE 时钟与因果 Code2Wav 声码；右侧对比 1150 ms 级联管线与 320 ms 原生全双工（快 3.59 倍）及回馈词与打断回滚。" src="assets/readme/course-cover.svg">
</picture>

---

## 先听为快：无需安装环境的在线交互实验与失效对照

不装 Python 也不下权重，直接在浏览器里先听见关键机制与真实失效边界：

- **[🔊 在线交互试听与关键失效对照展区](https://nanless.github.io/omni-language-model-tutorial/site/#course-cases)**：把全书 102 段共享固定增益的确定性试听 WAV 按场景组织为可切换 A/B 案例，覆盖极低码率量化失真与声调坍塌、OT-CFM 过高 CFG 金属削波、全双工回馈词误打断、声码器 INT4 电流声与立体声单声道混缩坍塌。
- **半双工级联（1150 ms）vs 原生全双工（320 ms，快 3.59×）时序机制一览**（对应 [Lab 4](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html) 与[第 9～10 章](chapters/09_full-duplex-dialogue.md)）：

![半双工级联管线（1150 ms 串行静默墙与重叠截断）与原生全双工双流（用户音频、内心独白与系统音频三轨同步，320 ms 首响、快 3.59 倍，支持回馈词保持与真实打断 KV 回滚）时序对比](assets/readme/duplex-compare.svg)

全部 **6 个免安装单文件双语浏览器实验室**均内置一键中英切换与“关键反例”开关，严格禁用自动播放（总览说明见 [`assets/readme/lab/README.md`](assets/readme/lab/README.md)）：

| 实验室 | 在线运行（GitHub Pages） | 离线本地打开 | 亲手验证的核心机制与一键失效反例 |
|---|---|---|---|
| **Lab 1** | [▶ Mel 谱与 RVQ 码率失真](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html) | [`lab01_mel_rvq_codec.html`](assets/readme/lab/lab01_mel_rvq_codec.html) | 调节 $Q=1\sim 8$ 听辨码率–失真；**反例**：$Q=1$ 极低码率抹平普通话四声 $f_0$ 轮廓 |
| **Lab 2** | [▶ 多流延迟模式与 3D TMRoPE](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab02_delay_pattern_tmrope.html) | [`lab02_delay_pattern_tmrope.html`](assets/readme/lab/lab02_delay_pattern_tmrope.html) | 对比 Flatten / Parallel / Delay / RQ-Depth / 3D TMRoPE；**反例**：10 分钟 75 Hz × 8 码本展平致 KV Cache 爆炸 |
| **Lab 3** | [▶ OT-CFM 流匹配与少步蒸馏](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab03_flow_matching_ode.html) | [`lab03_flow_matching_ode.html`](assets/readme/lab/lab03_flow_matching_ode.html) | 对比直线流、弯曲 VP-SDE 与 2 步 MeanFlow 共振峰合成；**反例**：$w_{\mathrm{cfg}}=8.0$ 过冲削波 / 2 步弯曲扩散坍缩 |
| **Lab 4** | [▶ 全双工打断与 V2V 延迟瀑布](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html) | [`lab04_duplex_latency_bargein.html`](assets/readme/lab/lab04_duplex_latency_bargein.html) | 1150 ms 级联 vs 320 ms 全双工五态机与打断回滚；**反例**：咖啡馆噪声叠加“嗯/对”回馈词误打断 |
| **Lab 5** | [▶ GRPO/GSPO、DiffRO 与对齐](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab05_grpo_diffro_alignment.html) | [`lab05_grpo_diffro_alignment.html`](assets/readme/lab/lab05_grpo_diffro_alignment.html) | 零方差坍塌律 $p^G+(1-p)^G$、$T_g$ 权衡与 DuplexPO；**反例**：全同奖励梯度归零 / 单 WER reward hacking 机器人平调 |
| **Lab 6** | [▶ 异构量化显存与 FOA 空间声场](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab06_quantization_vram_spatial.html) | [`lab06_quantization_vram_spatial.html`](assets/readme/lab/lab06_quantization_vram_spatial.html) | H100 `GiB` 显存并发计算器与双耳 FOA 罗盘；**反例**：声码器 INT4 金属蜂鸣 / 单声道混缩致声像坍缩正中 |

---

## 3 行命令本地跑通（无需 GPU）

在包含 `requirements.txt` 的仓库根目录打开终端。下面三行适用于 macOS 和 Linux；先运行 `python3 --version`，如低于 3.12，第一行改用已安装的新版解释器（例如 `python3.13`）。Windows PowerShell 命令与常见环境排查见[15 分钟入门前哨](chapters/00a_quickstart.md)。

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m unittest discover -s tests -v
```

第二行会用固定种子合成 16 kHz 元音共振峰信号、计算 100 Hz 对数梅尔谱、演示 25 Hz 多级残差向量量化（$Q=1\sim 4$，码率 50～200 bps，梅尔重建 SNR 从 3.35 dB 升至 9.43 dB），并对比级联（1150 ms）与原生全双工（320 ms，快 3.59×）的端到端语音延迟。第三行测试全部以 `OK` 结束时，说明零 GPU 实验台与跨章自检全部通过。

想继续运行第 0 章 16 道基础数学练习或一键执行全仓跨平台回归门禁，可再运行：

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python scripts/run_portable_ci.py
```

---

## 从一维波形到实时全双工智能体：六大核心问题一览

原始麦克风波形每秒包含 16,000～48,000 个采样点，而人类口语语义速率仅约 3～5 个文本 token 每秒。现代音频、语音与全模态语言模型的核心任务，就是在跨越三个数量级的速率鸿沟的同时，保住词义、音色、情感副语言、多模态时空同步与亚秒级交互节拍。

| 核心环节 | 解决什么实际问题 | 关键原理与代表路线 | 交付输出与直达章节 |
|---|---|---|---|
| **声学表征与神经编解码** | 怎样把高采样率连续波形压缩为 LLM 可建模且可还原的低帧率序列？ | STFT/Mel、HuBERT/WavLM/AuT 自监督编码、VQ/RVQ/Split-RVQ/FSQ、Mimi/Qwen-TTS-12Hz 与因果声码器 | 连续声学特征与低帧率离散 token · [第 2 章](chapters/02_acoustic-frontends-ssl.md) · [第 3 章](chapters/03_neural-codecs-tokenizers.md) |
| **多流与全模态主干架构** | 文本、语音、通用音频与视频帧率各异，如何在一个模型中时空对齐并同步输出？ | Delay Pattern、RQ-Transformer、Thinker–Talker 解耦、3D TMRoPE、Qwen3/3.5-Omni 与 MiMo-Audio | 跨模态时空对齐主干与并行流解码 · [第 4 章](chapters/04_multistream-omni-architectures.md) |
| **核心听觉与发声任务** | 如何统一覆盖识别、合成、翻译、情感、声学推理、音乐/音效与通用提示分离？ | LLM-ASR/RNN-T/Hibiki、AR+OT-CFM TTS、Audio CoT 与倒置扩展、音频机理可解释性、LTX-2 与 SAM Audio | 听觉理解、可控发声与音视频生成 · [05](chapters/05_asr-translation-speaker.md) · [06](chapters/06_tts-speech-generation.md) · [07](chapters/07_audio-understanding-reasoning.md) · [08](chapters/08_music-sfx-av-generation.md) |
| **全双工对话与 Voice Agent** | 如何在“边听边说”中分辨回馈词与真实打断，并把端到端延迟压到 300 ms 左右？ | L0–L3 全双工、Moshi/PersonaPlex/MiniCPM-o 4.5、Smart-Turn EOT、WebRTC/Gander、打断回滚与 `$/min` 经济学 | 亚秒级实时语音智能体与成本模型 · [第 9 章](chapters/09_full-duplex-dialogue.md) · [第 10 章](chapters/10_voice-agent-engineering.md) |
| **数据预训练、RL 与流式端侧部署** | 怎样清洗去重防污染、抑制“语音税”遗忘、用强化学习突破声学瓶颈并塞进边缘设备？ | Emilia/YODAS v3 数据治理与四模态预训练、多模态 SFT 与 DPO/GRPO/GSPO/DiffRO/DuplexPO、vLLM-Omni/SGLang-Omni/VoxServe、少步蒸馏与三子系统异构量化 | 数据治理、后训练 RL 与低显存流式部署 · [第 10a 章](chapters/10a_data-engineering-and-multimodal-pretraining.md) · [第 11 章](chapters/11_sft-preference-and-audio-rl.md) · [第 12 章](chapters/12_streaming-serving-edge.md) |
| **客观评测、安全与跨学科前沿** | 怎样避免评测陷阱与裁判偏差，并衔接阵列前端、连续/扩散模型、水印与垂直声学？ | 四条评测红线、七大同口径 SOTA 矩阵（88 语料 + 88 基准 + 17 闭源系统）、`L01–L25` 许可审计、麦克风阵列衔接、CALM/DIFFA-2、AudioSeal 与声调/临床/生物声学 | 选型决策树与五大前沿扩展专题 · [13](chapters/13_evaluation-benchmarks-selection.md) · [14](chapters/14_spatial-array-enhancement-bridge.md) · [15](chapters/15_continuous-and-diffusion-audio-lm.md) · [16](chapters/16_safety-watermarking-privacy.md) · [17](chapters/17_embodied-av-avatars-gui-agents.md) · [18](chapters/18_multilingual-clinical-bioacoustics.md) |

---

## 本书的四个教学设计亮点

- **15 分钟零 GPU 上手 + 四关卡线性数学阶梯**：先用[入门前哨](chapters/00a_quickstart.md)与免安装浏览器实验室建立听觉直觉，再按[第 0 章](chapters/00_math-foundations.md)的**关卡 1A（采样与概率）→ 关卡 1B（时频、卷积与注意力/TMRoPE）→ 关卡 2a/2b（VQ/RVQ/FSQ、CTC、延迟模式与 OT-CFM）**循序解锁主线章节，把 RL 证明、离散扩散 ELBO、FOA 空间声学与海森量化等**关卡 3**工具独立归档于[附录 C](chapters/21_appendix-advanced-math.md)按需查阅。
- **不跳步五步推导 + 35 个纯 NumPy 内核 + 88 份分图数值核验报告**：所有核心公式均按“物理/信息论直觉 → 极小手算例 → 零跳步展开 → 图表核对 → 失效边界”拆解，全书 **2 × 143 张双语编号图**与 **331 道可运行练习**全部由确定性脚本生成并附 **88 份 JSON 数值核验报告**；重型多卡 GPU 配方、真实仓库源码行号、247 个全量锁定上游仓库五级四层许可锁表与端到端综合实战清晰解耦至 **[8 篇 Layer-2 源码手册（`HB-00`–`HB-07`）](codes/chapters/ch00/research/README.md)**。
- **专讲“什么时候会失效”的 6 个互动实验室与 102 段确定性音频**：用统一固定增益的受控机制音频和一键反例开关直观复现普通话低码率声调坍塌、10 分钟展平 KV 爆炸、咖啡馆回馈词误打断、GRPO 零方差坍塌、声码器 INT4 高频金属蜂鸣与立体声下混空间坍缩。
- **四条评测红线与端到端可复现工程门禁**：统一七大同口径 SOTA 矩阵（含新增 `matrix_7_audiogen_v2a_music_sep`）、88 项数据集 + 88 项基准、17 个闭源系统技术报告、`L01–L25` 四层许可陷阱与日期戳定价快照（[`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)），配套 33 页/站中英静态课程站、82 份双语语言栏同步、离线 MathJax 3.2.2 SVG 标签化 PDF、便携式跨平台 CI（[`scripts/run_portable_ci.py`](scripts/run_portable_ci.py)）以及 21 项错误 arXiv ID 与 6 项退役简称零容忍门禁。

---

## 全书 25 章结构、8 篇 Layer-2 手册与精简选读路线

| 阶段 | 章节范围 | 核心内容 | 快速入口 |
|---|---|---|---|
| **热身与渐进底座** | 导读、入门前哨、第 0～1 章 | 15 分钟零 GPU 端到端起手、主线数学关卡 1A/1B/2a/2b、五类模型边界、模态速率鸿沟与六大范式 | [导读](chapters/00_overview.md) · [入门前哨](chapters/00a_quickstart.md) · [第 0 章数学](chapters/00_math-foundations.md) · [01 问题定义](chapters/01_problem-definition.md) |
| **表征、编解码与多流主干** | 第 2～4 章 | STFT/Mel 与语音/音频 SSL、VQ/RVQ/Split-RVQ/FSQ 与因果声码器、Delay Pattern / RQ-Transformer / Thinker–Talker / 3D TMRoPE | [02 前端与 SSL](chapters/02_acoustic-frontends-ssl.md) · [03 神经编解码](chapters/03_neural-codecs-tokenizers.md) · [04 全模态主干](chapters/04_multistream-omni-architectures.md) |
| **核心听觉与发声任务** | 第 5～8 章 | LLM-ASR 与同声传译（含 `§5.3`）、AR+OT-CFM 语音合成与零样本克隆、Audio CoT 与机理可解释性、音乐/音效/原生 AV 生成与 SAM Audio | [05 识别与同传](chapters/05_asr-translation-speaker.md) · [06 语音合成](chapters/06_tts-speech-generation.md) · [07 理解与推理](chapters/07_audio-understanding-reasoning.md) · [08 音乐与 AV](chapters/08_music-sfx-av-generation.md) |
| **全双工、数据预训练、RL 与生产工程** | 第 9～13 章（含 `10a`） | L0–L3 全双工与语义端点、WebRTC/SIP 与 `$/min` 经济学、**`10a` 音频数据工程与多模态预训练**、**`11` 多模态微调与音频 RL**、解耦 Serving 与异构量化、七大 SOTA 矩阵与 `L01–L25` 选型树 | [09 全双工](chapters/09_full-duplex-dialogue.md) · [10 Voice Agent](chapters/10_voice-agent-engineering.md) · [10a 数据与预训练](chapters/10a_data-engineering-and-multimodal-pretraining.md) · [11 微调与 RL](chapters/11_sft-preference-and-audio-rl.md) · [12 流式与端侧](chapters/12_streaming-serving-edge.md) · [13 评测与选型](chapters/13_evaluation-benchmarks-selection.md) |
| **五大前沿扩展与附录工具箱** | 第 14～18 章、附录 A/B/C | 麦克风阵列前端衔接、无 Tokenizer 连续与扩散 LM、音频安全与水印、数字人/GUI/Audio-VLA、多语声调（`§18.1`）/临床/生物声学；符号/排障/高阶数学 | [14 空间与阵列](chapters/14_spatial-array-enhancement-bridge.md) · [15 连续与扩散](chapters/15_continuous-and-diffusion-audio-lm.md) · [16 安全水印](chapters/16_safety-watermarking-privacy.md) · [17 具身 AV](chapters/17_embodied-av-avatars-gui-agents.md) · [18 垂直声学](chapters/18_multilingual-clinical-bioacoustics.md) · [附录 A](chapters/19_appendix-symbols-math.md) · [附录 B](chapters/20_appendix-guide.md) · [附录 C](chapters/21_appendix-advanced-math.md) |
| **Layer-2 源码与实战手册（8 篇）** | `HB-00`–`HB-07` | 编解码器与模型源码剖析、训练/RL 配方、流式 Serving 与智能体部署、331 题与 102 段音频总账、88 语料/88 基准/`L01–L25` 审计，以及 **NEW `HB-07` 端到端全双工 Voice Agent 与全模态微调实战** | [HB-00 索引](codes/chapters/ch00/research/README.md) · [HB-01](codes/chapters/ch00/research/01_codecs_and_tokenizers.md) · [HB-02](codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) · [HB-03](codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) · [HB-04](codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md) · [HB-05](codes/chapters/ch00/research/05_exercises_audio_and_labs.md) · [HB-06](codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) · [HB-07 综合实战](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) |

精简按背景选读路线（完整分周路径与自检表见[全书 25 篇导读](chapters/00_overview.md)与[附录 B](chapters/20_appendix-guide.md#sec-20-1)）：

- **Track A · 架构速览与入门起手**：先跑[15 分钟入门前哨](chapters/00a_quickstart.md)与 [Lab 1](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html) / [Lab 4](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html)，再读[关卡 1A](chapters/00_math-foundations.md#sec-0-1) → [第 1 章](chapters/01_problem-definition.md) → [第 9～10 章](chapters/09_full-duplex-dialogue.md) → [第 13 章](chapters/13_evaluation-benchmarks-selection.md)。
- **Track B · 核心算法与 Voice Agent 主线**：按关卡 1A→2b 线性通关第 0～13 章（含新增 **`10a` 数据工程与多模态预训练**与重聚焦 **`11` 微调与音频 RL**），并将 **[第 18 章 §18.1（声调 $f_0$ 与语码转换）](chapters/18_multilingual-clinical-bioacoustics.md#sec-18-1)** 作为 Track B 核心扩展与 **[第 5 章 §5.3](chapters/05_asr-translation-speaker.md#sec-5-3)** 联动研读；首遍跳过附录 C。
- **Track C · 前沿深研与工程实战**：在 Track B 基础上通读第 14～18 章、[附录 C 关卡 3](chapters/21_appendix-advanced-math.md) 及 [8 篇 Layer-2 源码手册](codes/chapters/ch00/research/README.md)，最后以 **[HB-07 端到端全双工 Voice Agent 与全模态微调实战](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)** 完成云边部署闭环。

---

## 仓库资源地图与许可

- **全书 25 篇导读（含 `10a`）与 15 分钟入门前哨**：[`chapters/00_overview.md`](chapters/00_overview.md) · [`chapters/00a_quickstart.md`](chapters/00a_quickstart.md) · [`chapters/10a_data-engineering-and-multimodal-pretraining.md`](chapters/10a_data-engineering-and-multimodal-pretraining.md)
- **6 个免安装双语浏览器实验室总索引**：[`assets/readme/lab/README.md`](assets/readme/lab/README.md)
- **Layer-2 源码剖析与 GPU 复现手册（8 篇：`HB-00`–`HB-07`）**：[`codes/chapters/ch00/research/README.md`](codes/chapters/ch00/research/README.md) · [`codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md`](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)
- **22 套零 GPU 纯 NumPy 代码、331 道练习、102 段 WAV 与 88 份报告总索引**：[`codes/chapters/README.md`](codes/chapters/README.md) · [`codes/chapters/ch00/research/05_exercises_audio_and_labs.md`](codes/chapters/ch00/research/05_exercises_audio_and_labs.md)
- **构建、制图、站点（33 页/站）、PDF/UA 与 CI 脚本总索引及全书总清单**：[`scripts/README.md`](scripts/README.md) · [`scripts/book_manifest.json`](scripts/book_manifest.json) · [`scripts/run_portable_ci.py`](scripts/run_portable_ci.py)
- **247 仓 100% 锁定上游五级四层许可锁表（9 大领域、185 默认可拉取 + 62 显式授权、`L01–L25`）与快照**：[`codes/chapters/ch00/upstream/README.md`](codes/chapters/ch00/upstream/README.md) · [`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json) · [`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)
- **算法覆盖矩阵与第三方开源许可声明**：[`codes/chapters/ch00/COVERAGE.md`](codes/chapters/ch00/COVERAGE.md) · [`codes/chapters/ch00/THIRD_PARTY.md`](codes/chapters/ch00/THIRD_PARTY.md)
- **协作者规范、离线课程站与完整英文版**：[`AGENTS.md`](AGENTS.md) · [`site/index.html`](site/index.html) · [`README_EN.md`](README_EN.md) · [`chapters_en/`](chapters_en/00_overview.md) · [`dist/omni-lm-tutorial-en.pdf`](dist/omni-lm-tutorial-en.pdf)

本仓库原创软件代码与脚本采用 [MIT 许可证](LICENSE)，原创教材正文、研究手册与教学插图采用 [CC BY-NC-SA 4.0 许可证](LICENSE-DOCS)；引用的第三方开源实现、公开音频数据集与商业 API 定价基准均严格保留各自原始许可与日期戳条款。
