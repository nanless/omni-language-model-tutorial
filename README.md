# 全模态与语音语言模型教程：从底层原理到 Voice Agent 工程实践

🌐 **简体中文** ｜ [English](README_EN.md)

[![Release: v2.0.0](https://img.shields.io/badge/Release-v2.0.0-0F6D7A)](https://github.com/nanless/omni-language-model-tutorial/releases/tag/v2.0.0) [![Cutoff: 2026-12-25](https://img.shields.io/badge/Cutoff-2026--12--25-1F5A92)](reports/snapshots/2026-12.json) [![Code: MIT](https://img.shields.io/badge/Code-MIT-237263)](LICENSE) [![Docs: CC BY-NC-SA 4.0](https://img.shields.io/badge/Docs-CC%20BY--NC--SA%204.0-5A554D)](LICENSE-DOCS)

一部面向零基础学习者、语音与全模态算法研究者及实时系统工程师的开源中英双语教材。从麦克风采集的 16 kHz 一维声波出发，全书按物理因果顺序讲清神经编解码、多流全模态主干、原生全双工对话、音频强化学习与流式部署，并坚持**先用耳朵听出声音怎样崩塌，再动手用纯 NumPy 验证与推导公式**。

**[▶ 在线互动课程站](https://nanless.github.io/omni-language-model-tutorial/site/)** ｜ **[🚀 10 分钟首听 + 15 分钟首个实验](chapters/00a_quickstart.md)** ｜ **[⬇ 下载 v2.0.0 三卷离线 PDF](https://github.com/nanless/omni-language-model-tutorial/releases/tag/v2.0.0)**

> **信息截止日期：2026-12-25** · 全书正文、14 套可听崩塌微玩具、4 营工程实战代码与 17 枚交互浏览器工具均可在普通 CPU 笔记本运行，零 GPU 门槛。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/course-cover-still.svg">
  <img alt="全模态与语音语言模型三步核心机制：左上方展示 24 kHz 连续波形经 100 Hz 梅尔谱与神经编解码压缩为 12.5 Hz 离散 token；左下方展示 Thinker–Talker 解耦架构、3D TMRoPE 时钟与因果声码器；右侧对比 1150 ms 级联管线与 320 ms 原生全双工（快 3.59 倍）及回馈词与打断回滚。" src="assets/readme/course-cover.svg">
</picture>

---

<a id="tracks-a-d"></a>

## 30 秒选路线：三条起点直达目标

| 学习路线 | 适合读者与投入 | 核心路径与交付结果 |
| :--- | :--- | :--- |
| **⚡ 周末速览（6 小时 · `Track A`）** | 架构师、技术负责人、想先摸清全局的新手 | 先在线试听 4 组音频失效反例与 Lab 1/4 → [`00a` 入门前哨](chapters/00a_quickstart.md) → [第 1 章问题定义](chapters/01_problem-definition.md) → [第 9～10 章全双工与 Voice Agent](chapters/09_full-duplex-dialogue.md) → [第 15 章评测红线与许可选型](chapters/15_evaluation-benchmarks-selection.md) |
| **🛠️ 零基础实战做 Voice Agent（2～6 周 · `Track B` / `Track C`）** | 零基础初学者、高校学生与系统工程师（**无需 GPU**） | [`00a`](chapters/00a_quickstart.md) → [第 0 章数学底座](chapters/00_math-foundations.md)（关卡 1A–1B）→ [第 1～6 章前端、编解码与多流主干](chapters/01_problem-definition.md) → [第 9～10 章全双工与 Agent](chapters/09_full-duplex-dialogue.md) → [第 11～16 章数据、对齐、部署与安全](chapters/11_data-engineering-and-multimodal-pretraining.md) → [`workshops/` 四营实战](workshops/README.md)与 [HB-07 毕业项目](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) |
| **🔬 算法深研与多卡复现（10 周 · `Track D`）** | 算法研究者、后训练与推理专家、复现开源权重的团队 | 在实战主线上扩展 [第 7～8 章推理与音画生成](chapters/07_audio-understanding-reasoning.md)、四大前沿专题 [第 17～20 章](chapters/17_continuous-and-diffusion-audio-lm.md)、[附录 C 高阶证明](chapters/23_appendix-advanced-math.md)与 [`HB-00`–`HB-07` 源码与多卡训练手册](codes/chapters/ch00/research/README.md) |

> **纯文本 LLM 工程师提示**：熟悉 Transformer、GQA 与 KV Cache 的读者不必重读文本基础，可直接沿每章开头的 **「Audio-Delta 快速通道（Skip-to-Audio-Delta）」**（`Track C`）在 2～4 周内直攻声学前端、编解码、延迟模式与全双工增量；选好路线后也可先试做 [四站零 GPU 交互练习](docs/learning-path.md)。

---

## 3 行命令，10 秒零痛苦开跑（零 GPU）

核心学习运行时仅依赖纯 `numpy>=1.26`（Python 3.10+ 即可，推荐 3.12+，不装 PyTorch 也不用下载大模型权重）。在仓库根目录执行：

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -e .
.venv/bin/python scripts/omni_lab.py doctor && .venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/serve_site.py --port 8877
```

- **轻依赖安装**：第一行在数秒内完成纯 NumPy 依赖安装并注册 `omni-lab` 命令行；仅在本地重绘插图或重建出版站点时按需安装 `pip install -e ".[publish]"`。
- **一键体检与亲耳听崩塌**：第二行先用 `< 1 s` 完成环境、18 段真实音频母源与 14 套微玩具自检，随后直接拿 3.20 秒咖啡馆订单真声跑通 `toy 01`，导出混叠怪音与 STFT 窗长拖尾的共享增益对比 WAV（换 `toy 02` 可立刻听见单层 RVQ 金属电音与 160 ms 硬切咔哒声）。
- **本地离线课程站**：第三行启动支持 HTTP 206 音频拖动的本地预览站，浏览器打开 `http://127.0.0.1:8877/site/index.html`（英文版为 `/site_en/index.html`）。离线静态站内置离线 MathJax 与随仓 WAV，零 CDN 依赖。

---

## 2.0 三卷结构与 6 步知识地图

2.0 版按“先读主干、再攻前沿、独立刷题”将全书拆分为三卷，避免把高阶证明、多卡配方和三百多道习题堆在同一册里压垮初学者：

| 卷次 | 收纳范围 | 定位与获取方式 |
| :--- | :--- | :--- |
| **卷一 · 核心主干** | 导读、`00a`、第 0～16 章 | 零基础主干教材：第 0 章补齐关卡 1A–1B 数学底座，关卡 2a–2b（量化、CTC、流匹配与延迟模式）在第 3～6 章主讲节就地推导，一路贯通编解码、多流主干、全双工 Voice Agent、数据与音频 RL 及端侧上线 |
| **卷二 · 前沿与研究手册** | 第 17～20 章 + `HB-00`–`HB-07` | 无 Tokenizer 连续/扩散音频 LM、麦克风阵列衔接、具身音画与临床/科学声学，以及 8 篇源码剖析、多卡训练与生产部署实战手册 |
| **卷三 · 习题解析与参考附录** | [`exercises/`](exercises/README.md) 23 册习题（配英文 [`exercises_en/`](exercises_en/README.md)）+ 附录 A/B/C | 338 道零 GPU CLI 习题（332 道分章题 + 6 道附录 C 高阶证明验算题）与 12 道独立 `CAP-XX` 系统设计大题（`CAP-03/04/05/06/07/09/10/11/13/14/15/19`，分开计数）及分步解析独立成册，搭配全局符号轴序表、线上六级排障树与按需查阅的关卡 3 高阶证明 |

三卷离线 PDF 入口对应 `dist/omni-lm-tutorial-vol{1,2,3}.pdf`（英文 `dist/omni-lm-tutorial-en-vol{1,2,3}.pdf`），兼容主册可直接查看仓内 [`dist/omni-lm-tutorial.pdf`](dist/omni-lm-tutorial.pdf)（中文）与 [`dist/omni-lm-tutorial-en.pdf`](dist/omni-lm-tutorial-en.pdf)（英文），或从 [GitHub Releases (`v2.0.0`)](https://github.com/nanless/omni-language-model-tutorial/releases/tag/v2.0.0) 下载对应离线发布包。

### 从一维声波到实时全双工：6 步知识地图

麦克风每秒采集 `16,000～48,000` 个声压点，而人类口语语义速率只有约 `4 tok/s`。全书围绕这组 `6,000×` 速率鸿沟与 `320 ms` 实时节拍展开六个核心环节：

| 步骤 | 核心问题 | 关键原理与方法 | 对应章节 |
| :--- | :--- | :--- | :--- |
| **1. 声波前端与神经编解码** | 怎样把高采样率波形压成大模型吃得下的低帧率序列并保住四声与齿擦音？ | STFT/Mel、自监督编码（HuBERT/WavLM）、RVQ/FSQ 量化与因果 Hann OLA 声码器 | [第 0～3 章](chapters/00_math-foundations.md) |
| **2. 单流听说与通用生成** | 如何做好流式转写、同传、零样本克隆、情感推理与音乐/音画生成？ | CTC/RNN-T 与 LLM-ASR、OT-CFM 流匹配合成、声学思维链与音画联合扩散 | [04](chapters/04_asr-translation-speaker.md) · [05](chapters/05_tts-speech-generation.md) · [07](chapters/07_audio-understanding-reasoning.md) · [08](chapters/08_music-sfx-av-generation.md) |
| **3. 多流全模态主干** | 文字、语音与视频帧率相差悬殊，怎样在一个模型里对齐时空？ | Delay Pattern 阶梯延迟、Thinker–Talker 双脑解耦与 3D 时钟编码（TMRoPE） | [第 6 章](chapters/06_multistream-omni-architectures.md) |
| **4. 全双工与 Voice Agent** | 如何在边听边说时区分附和“嗯”与真插话，并把首响压到约 `320 ms`？ | 五态全双工控制、语义端点、WebRTC 传输、`played_ms` 记忆回滚与通话成本账 | [09](chapters/09_full-duplex-dialogue.md) · [10](chapters/10_voice-agent-engineering.md) |
| **5. 数据、对齐与端侧部署** | 如何清洗野生音频防“语音税”遗忘、用 RL 提质并塞进单卡与端侧？ | 多模态预训练、文本回放防遗忘 SFT、GRPO/DiffRO 音频 RL、阶段解耦与异构量化 | [11](chapters/11_data-engineering-and-multimodal-pretraining.md) · [12](chapters/12_multimodal-sft-and-preference.md) · [13](chapters/13_audio-reinforcement-learning.md) · [14](chapters/14_streaming-serving-edge.md) |
| **6. 评测红线、安全与前沿** | 如何避开刷榜与许可陷阱，并衔接空间阵列、水印、扩散 LM 与垂直声学？ | 四条评测红线、四层许可门禁、潜空间水印、连续/扩散音频 LM、阵列与具身/科学声学 | [15](chapters/15_evaluation-benchmarks-selection.md) · [16](chapters/16_safety-watermarking-privacy.md) · [17～20](chapters/17_continuous-and-diffusion-audio-lm.md) |

![半双工级联管线（1150 ms 串行静默墙与重叠截断）与原生全双工双流（用户音频、内心独白与系统音频三轨同步，320 ms 首响、快 3.59 倍，支持回馈词保持与真实打断 KV 回滚）时序对比](assets/readme/duplex-compare.svg)

### 动手实战三件套：微玩具 · 实战营 · 活体工具台

- **14 套 `< 120` 行可听崩塌微玩具（[`codes/toys/`](codes/toys/README.md)）**：单文件纯 NumPy，直接加载真实母源输出 `-18 dBFS` 同增益对照 WAV。运行 `omni_lab.py toy list` 查看全部 14 题（覆盖混叠、RVQ 金属电音、普通话四声拉平、CTC 塌缩、CFG 过冲削波、Delay 错位重影、双工回声自打断、递归数据塌缩、GRPO 念经、INT4 声码器蜂鸣、双麦梳状滤波、水印洗白、音频反讽盲区与评测陷阱）。
- **4 营可导入工程实战营（[`workshops/`](workshops/README.md)）**：面向 `HB-07` 毕业落地的 4 套独立可测代码仓（20 项冒烟测试：`6+3+5+6`），全部支持 `--mode cpu-offline` 零 GPU 复跑——营 1 全双工打断与异步 MCP、营 2 编解码听诊与四红线 CI、营 3 数据清洗与防遗忘 SFT 回拼、营 4 流式 RTF 压测与安全急停；执行 `.venv/bin/python scripts/omni_lab.py workshop smoke` 即可一键验通。
- **活体交互工具台**：在线课程站同步提供四大随学随查工作台——交互实验台 `labs.html`（[在线汇总](https://nanless.github.io/omni-language-model-tutorial/site/labs.html) · [17 枚离线工具本地索引](assets/readme/lab/README.md)，其中 9 枚内置音频/Audio Pack v2 听诊条，全部支持 `?embed=1&tab=<name>`）、系统架构图鉴 `architectures.html`（[在线](https://nanless.github.io/omni-language-model-tutorial/site/architectures.html) · [本地](site/architectures.html)，单源 `schema/architectures_ssot.json` 收录 59 件展品与 12 大赛道）、6-Tab 全景生态与成本看板 `ecosystem.html`（[在线](https://nanless.github.io/omni-language-model-tutorial/site/ecosystem.html) · [本地](site/ecosystem.html)，含 268 锁定仓、88 个 D2 扩展模型、7 项全球音频 AI 法规、28 条 API 生命周期通告与 29 条许可陷阱）与白话术语词典 `glossary.html`（[在线](https://nanless.github.io/omni-language-model-tutorial/site/glossary.html) · [本地](site/glossary.html)）。

---

<a id="curriculum-map"></a>

## 完整索引、实战营详情与维护者档案（按需展开）

<details>
<summary><strong>展开全书目录索引：26 篇主文档 · 8 篇研究手册（HB-00–HB-07） · 4 营实战营 · 17 枚交互工具</strong></summary>

### 1. 26 篇主文档与 8 篇研究手册

| 阶段 | 章节范围 | 快速入口 |
| :--- | :--- | :--- |
| **热身与数学底座** | 导读、`00a`、第 0～1 章 | [导读](chapters/00_overview.md) · [入门前哨 `00a`](chapters/00a_quickstart.md) · [00 数学基石](chapters/00_math-foundations.md) · [01 问题定义](chapters/01_problem-definition.md) |
| **声学前端与编解码** | 第 2～3 章 | [02 前端与 SSL](chapters/02_acoustic-frontends-ssl.md) · [03 神经编解码](chapters/03_neural-codecs-tokenizers.md) |
| **单流听说、多流主干与生成** | 第 4～8 章 | [04 识别与同传](chapters/04_asr-translation-speaker.md) · [05 语音合成](chapters/05_tts-speech-generation.md) · [06 全模态主干](chapters/06_multistream-omni-architectures.md) · [07 理解与推理](chapters/07_audio-understanding-reasoning.md) · [08 音乐与音画](chapters/08_music-sfx-av-generation.md) |
| **全双工、训练对齐与上线** | 第 9～16 章 | [09 全双工](chapters/09_full-duplex-dialogue.md) · [10 Voice Agent](chapters/10_voice-agent-engineering.md) · [11 数据预训练](chapters/11_data-engineering-and-multimodal-pretraining.md) · [12 SFT 与偏好](chapters/12_multimodal-sft-and-preference.md) · [13 在线音频 RL](chapters/13_audio-reinforcement-learning.md) · [14 流式与端侧](chapters/14_streaming-serving-edge.md) · [15 评测选型](chapters/15_evaluation-benchmarks-selection.md) · [16 安全水印](chapters/16_safety-watermarking-privacy.md) |
| **四大前沿与三篇附录** | 第 17～20 章、附录 A/B/C | [17 连续与扩散](chapters/17_continuous-and-diffusion-audio-lm.md) · [18 空间阵列](chapters/18_spatial-array-enhancement-bridge.md) · [19 具身 AV](chapters/19_embodied-av-avatars-gui-agents.md) · [20 垂直声学](chapters/20_clinical-neuro-and-scientific-acoustics.md) · [附录 A](chapters/21_appendix-symbols-math.md) · [附录 B](chapters/22_appendix-guide.md) · [附录 C](chapters/23_appendix-advanced-math.md) |
| **独立习题册（卷三）** | 第 0～20 章 + 附录 A/B | [`exercises/README.md`](exercises/README.md)（332 道分章 CLI 习题解析，另 6 道高阶证明验算题位于附录 C，合计 338 道 CLI 习题；另配 12 道独立 `CAP-XX` 系统设计大题，分开计数） |
| **源码与 GPU 实战手册** | `HB-00`–`HB-07`（8 篇） | [HB-00 总索引](codes/chapters/ch00/research/README.md) · [HB-01 编解码](codes/chapters/ch00/research/01_codecs_and_tokenizers.md) · [HB-02 模型推理](codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) · [HB-03 训练与 RL](codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) · [HB-04 部署与 Agent](codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md) · [HB-05 练习与音频](codes/chapters/ch00/research/05_exercises_audio_and_labs.md) · [HB-06 榜单与许可](codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) · [HB-07 毕业实战](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) |

- **Track B 主线重点联动**：[§3.3.4 声调](chapters/03_neural-codecs-tokenizers.md#sec-3-3-4) · [§4.2.5 语码转换](chapters/04_asr-translation-speaker.md#sec-4-2-5) · [§4.3 同传](chapters/04_asr-translation-speaker.md#sec-4-3) · [HB-07 毕业实战](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)（首遍跳过附录 C）。

### 2. 四营 `workshops/` 实战营清单

| 实战营 | 目录入口 | 核心工程模块 | 关联章节与手册 |
| :--- | :--- | :--- | :--- |
| **营 1 · 全双工 Voice Agent + 异步 MCP** | [`workshops/01_voice_agent_duplex/`](workshops/01_voice_agent_duplex/) | 词级时间戳回滚、回环 MCP 查单、双处理器打断围栏与单时钟取证 | 第 9～10 章、`HB-04`、`HB-07` |
| **营 2 · 编解码听诊、双语 MER 与四红线 CI** | [`workshops/02_codec_eval_and_redlines/`](workshops/02_codec_eval_and_redlines/) | 双边锁定文本归一化、四声 $f_0$ 与擦音探针、四红线及合规 CI 门禁 | 第 3～4、15 章、`HB-01`、`HB-06` |
| **营 3 · 双语清洗、防遗忘 SFT 与 Talker 回拼** | [`workshops/03_omni_sft_data_and_lora/`](workshops/03_omni_sft_data_and_lora/) | PCM16/SNR/LSH 清洗管线、纯 NumPy 文本回放对比与权重分片回拼 | 第 11～13 章、`HB-03` |
| **营 4 · 流式压测、端侧回退、水印与安全急停** | [`workshops/04_streaming_edge_and_safety/`](workshops/04_streaming_edge_and_safety/) | 帧移 RTF/TTFA 与 KV 显存账本、RVQ 水印压测、伪造定位与语音急停 | 第 14、16、19 章、`HB-04` |

```bash
.venv/bin/python scripts/omni_lab.py workshop list
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s workshops -v
```

### 3. 17 枚离线交互浏览器工具（6 综合实验室 + 11 微仿真器）

完整运行与对照指引见 [`assets/readme/lab/README.md`](assets/readme/lab/README.md)，首页 4 组精选失效对照试听见 [课程站失效反例区](https://nanless.github.io/omni-language-model-tutorial/site/#course-play)（点击播放前请先调低音量）。

> 以下链接指向仓内离线 HTML 源码；在线交互请打开上方 [`labs.html`](https://nanless.github.io/omni-language-model-tutorial/site/labs.html)，本地交互请先运行 `serve_site.py`。

- **6 个综合实验室**：[Lab 1 压缩码率与失真](assets/readme/lab/lab01_mel_rvq_codec.html) · [Lab 2 多流排布与时空对齐](assets/readme/lab/lab02_delay_pattern_tmrope.html) · [Lab 3 流匹配与引导强度](assets/readme/lab/lab03_flow_matching_ode.html) · [Lab 4 对讲机延迟与全双工抢话](assets/readme/lab/lab04_duplex_latency_bargein.html) · [Lab 5 音频强化学习与防念经](assets/readme/lab/lab05_grpo_diffro_alignment.html) · [Lab 6 异构量化显存与 3D 声场](assets/readme/lab/lab06_quantization_vram_spatial.html)
- **11 枚章节微仿真器**：[Sim-01 采样/STFT/RoPE](assets/readme/lab/sim01_math_sampling_stft_rope.html) · [Sim-02 梅尔与扩张卷积](assets/readme/lab/sim02_frontend_mel_rf.html) · [Sim-04 CTC 与 RNN-T 格点](assets/readme/lab/sim04_ctc_rnnt_lattice.html) · [Sim-09 数据混合与 DPO](assets/readme/lab/sim09_data_mix_replay.html) · [Sim-12 WER/CER/MER Diff](assets/readme/lab/sim12_wer_cer_mer_diff.html) · [Sim-13 音频水印与隐私](assets/readme/lab/sim13_watermark_privacy.html) · [Sim-14 掩码扩散音频 LM](assets/readme/lab/sim14_masked_diffusion_lm.html) · [Sim-16 音画同步与急停](assets/readme/lab/sim16_av_lipsync_estop.html) · [Sim-17 音频反讽与推理](assets/readme/lab/sim17_audio_reasoning_sarcasm.html) · [Sim-18 全双工五架构时间轴](assets/readme/lab/sim18_duplex_timeline_microscope.html) · [Sim-19 200 ms 推理预算与 GRPO 沙盒](assets/readme/lab/sim19_serving_rl_step_sandbox.html)

</details>

<details>
<summary><strong>展开维护者审计台账、全仓资产清单与文档导航（面向审稿与贡献者）</strong></summary>

### 全仓量化台账（截至 2026-12-25）

- **教材与手册**：26+26 篇双语主文档 + 8+8 篇源码与实战手册（`HB-00`–`HB-07`）+ **23+23 册独立习题册**（`exercises/` 与 `exercises_en/`，332 道分章题 + 6 道附录 C 题 = 338 道 CLI 习题；另配 **12 道独立 `CAP-XX` 系统设计大题** `CAP-03/04/05/06/07/09/10/11/13/14/15/19`，分开计数），全仓同步 **140 份（70 对）**双语语言栏文档。
- **代码、工具链与单测**：36 套零 GPU 纯 NumPy 算法内核（58 个源码文件）、**14 套 `< 120` 行可听崩塌微玩具**（`codes/toys/toy01..14`，含 `toy13` 音频反讽与 `toy14` 评测陷阱）、4 营零 GPU 实战营（`workshops/01..04/`，20 项冒烟测试：`6+3+5+6`）、`scripts/omni_lab.py` 8 个子命令（`list / labs / run / audio / doctor / toy / check / workshop`）、`scripts/` 69 个顶层 Python 脚本（不含 `__init__.py`）、**441 处单编号 `\tag{c-k}` 公式（另含第 15 章 3 处聚合分组 `\tag`，共 444 处正文公式 `\tag`；`book_manifest.json` 门禁下限 `min_equations: 420`）**，以及 `tests/` **86 套 / 896 项**单元测试。
- **插图、音频与交互工具**：**92 对**章节与架构双语 SVG（**45 对**教学示意图 + **47 对**原生双语架构图 `svg_arch_*.svg`；`scripts/svg_kit/` 共 **14** 个渲染脚本〔6 个教学脚本 + 8 个 `render_arch_01..08_*.py`〕配 `layouts.py` / `arch_primitives.py` / `build_all.py` / `chrome_audit.py`，`svg_en_translations.json` 含 `1,994` 条 `exact`、`6` 张 `svg_overrides` 与 `7` 张 `style_overrides`）+ 169 对双语编号 PNG（`figure_en_translations.json` 含 `3,820` 条 `exact`，配 99 份分图 JSON 数值核验报告）、**162 段随仓 WAV**——包含 18 段真实音频母源 `2.22 MiB`、9 段 LibriVox 切片 `0.66 MiB`、18 套 112 段共享增益对照 WAV 与 23 段 Audio Pack v2 专有教学 WAV，`assets/audio/v2/MANIFEST_V2.json` 共索引 37 段含 14 段复用真实母源，`assets/audio/audio_peaks.json` 体积 `89.8 KiB`——以及 **17 枚离线双语交互浏览器工具**（6 综合实验室 + 11 微仿真器 `sim01..19`，其中 **9 枚**含音频/Audio Pack v2 听诊条：Lab 1/3/4/5/6 与 Sim-01/02/13/16，全部支持 `?embed=1&tab=<name>`）。
- **上游锁表与证据核验**：268 个 SHA 锁定开源仓库、**88 个 D2 扩展模型（`extended_catalog`）**、**7 项全球音频 AI 法规（`regulations`）**、28 条 API 生命周期通告、831 篇活跃论文、88 项语料 + 88 项基准（1,211 项基准字段）、1,070 项证据锁、17 个闭源系统技术报告与 `L01–L29`（29 条）四层许可审计。
- **离线出版物规格**：本地[中文站](site/index.html)与[英文站](site_en/index.html)各含 **62 活页 + 28 重定向 = 90 HTML**（含 `00_overview.html`、四大工作台 `labs.html` / `architectures.html`〔单源 `schema/architectures_ssot.json`，59 件展品 / 12 大赛道〕/ 6-Tab `ecosystem.html` / `glossary.html`、`ex00..ex22*.html`、96 问自然语言搜索与 **315 个 `<audio>` 播放器**〔首页 12 + 正文与附录 269 + 手册 6 + 习题册 5 + 实验室大厅 23〕），内置离线 MathJax 与随仓 WAV，零 CDN 依赖。`dist/` 入库 8 份 PDF/UA-1 出版物（6 册三卷 + 2 份默认兼容主册）：中文三卷合计 `1,012 页 / 47.39 MiB / 764 书签 / 8,952 公式`，其中卷一 `dist/omni-lm-tutorial-vol1.pdf` 并同步默认兼容主册 [`dist/omni-lm-tutorial.pdf`](dist/omni-lm-tutorial.pdf) 为 `450 页 / 26.82 MiB / 430 书签`，卷二 `dist/omni-lm-tutorial-vol2.pdf` 为 `253 页 / 11.21 MiB / 239 书签`，卷三 `dist/omni-lm-tutorial-vol3.pdf` 为 `309 页 / 9.36 MiB / 95 书签`；英文三卷合计 `1,067 页 / 40.90 MiB / 764 书签 / 8,897 公式`，其中卷一 `dist/omni-lm-tutorial-en-vol1.pdf` 并同步默认兼容主册 [`dist/omni-lm-tutorial-en.pdf`](dist/omni-lm-tutorial-en.pdf) 为 `481 页 / 23.46 MiB / 430 书签`，卷二 `dist/omni-lm-tutorial-en-vol2.pdf` 为 `267 页 / 9.08 MiB / 239 书签`，卷三 `dist/omni-lm-tutorial-en-vol3.pdf` 为 `319 页 / 8.35 MiB / 95 书签`。PDF 内外链音频与在线实验室需联网。

### 仓库工程文档与核心索引

- **读者与评审指南**：[`docs/README.md`](docs/README.md) · [`docs/glossary.md`](docs/glossary.md) · [`docs/evidence-review.md`](docs/evidence-review.md) · [`docs/audio-listening.md`](docs/audio-listening.md) · [`docs/replay-duplex.md`](docs/replay-duplex.md)
- **源码核、上游锁表与快照**：[`codes/chapters/README.md`](codes/chapters/README.md) · [`codes/chapters/ch00/upstream/README.md`](codes/chapters/ch00/upstream/README.md) · [`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json) · [`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)
- **构建、门禁与协作者规范**：[`scripts/README.md`](scripts/README.md) · [`scripts/book_manifest.json`](scripts/book_manifest.json) · [`AGENTS.md`](AGENTS.md)

</details>

<details>
<summary><strong>展开许可协议、参与贡献与引用信息</strong></summary>

- **双重许可**：本仓库原创代码、脚本、微玩具与实战营测试采用 [MIT 许可证](LICENSE)；原创教材正文、研究手册与教学插图采用 [CC BY-NC-SA 4.0 许可证](LICENSE-DOCS)。第三方组件（含本地离线 MathJax）、公开语音切片与上游代码严格保留各自原始许可，详见 [`THIRD_PARTY.md`](THIRD_PARTY.md)、[`codes/chapters/ch00/THIRD_PARTY.md`](codes/chapters/ch00/THIRD_PARTY.md) 与 [`codes/chapters/ch00/COVERAGE.md`](codes/chapters/ch00/COVERAGE.md)。
- **协作与引用**：[参与贡献（`CONTRIBUTING.md`）](CONTRIBUTING.md) · [学术引用（`CITATION.cff`）](CITATION.cff) · [安全策略（`SECURITY.md`）](SECURITY.md) · [行为准则（`CODE_OF_CONDUCT.md`）](CODE_OF_CONDUCT.md)

</details>
