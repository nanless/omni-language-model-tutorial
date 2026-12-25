# 全模态与语音语言模型教程：从底层原理到 Voice Agent 工程实践

🌐 **简体中文** ｜ [English](README_EN.md)

[![Cutoff: 2026-12-25](https://img.shields.io/badge/Cutoff-2026--12--25-1F5A92)](reports/snapshots/2026-12.json) [![Code: MIT](https://img.shields.io/badge/Code-MIT-237263)](LICENSE) [![Docs: CC BY-NC-SA 4.0](https://img.shields.io/badge/Docs-CC%20BY--NC--SA%204.0-5A554D)](LICENSE-DOCS)

一套面向初学者、算法研究者与实时语音系统工程师的双语开源系统教材、零 GPU 实验台与交互式课程站，承袭《麦克风阵列信号处理》由浅入深、公式零跳步的写作体例。初学语音与全模态大模型时，你可以先在浏览器里亲耳听一听低码率压缩怎样抹平普通话四声、比较实验室 4 中级联与全双工的模拟首响时间（1,150 ms 和 320 ms，相差 830 ms），再用 **15 分钟入门前哨**在普通笔记本上跑通第一个纯 NumPy 实验。

全书按四级数学阶梯循序展开：第 0 章线性补齐关卡 1A–1B 底座（声学采样、时频分析、1D 卷积与 Transformer 注意力/RoPE），关卡 2a–2b（量化、CTC、流匹配与延迟模式）在第 3～6 章主讲节就地推导（索引见第 0 章 §0.3.1），附录 C（关卡 3）按需查阅；正文贯通**听觉前端与神经编解码、单流识别与合成、多流全模态主干与音视频生成、全双工 Voice Agent、数据预训练与音频强化学习、流式端侧部署、评测与安全治理**，并延伸至四大跨学科前沿专题（第 17～20 章）。

- **快速上手**：**[🚀 15 分钟零 GPU 上手](chapters/00a_quickstart.md)** · [全书 26 篇导读目录](chapters/00_overview.md) · **[HB-07 端到端实战](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)** · **[English Edition](README_EN.md)**
- **在线交互**：**[在线交互式课程站 →](https://nanless.github.io/omni-language-model-tutorial/site/)** · **[交互式术语表](https://nanless.github.io/omni-language-model-tutorial/site/glossary.html)** · **[生态与模型看板](https://nanless.github.io/omni-language-model-tutorial/site/ecosystem.html)** · **[🔊 4 组失效反例试听](https://nanless.github.io/omni-language-model-tutorial/site/#course-cases)** · **[▶ 零安装 Mel/RVQ 实验室](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html)**
- **合订本 PDF**：**[中文合订本 PDF（1,029 页 / 43.8 MiB / 575 级书签）](https://nanless.github.io/omni-language-model-tutorial/dist/omni-lm-tutorial.pdf)**（仓内文件：[`dist/omni-lm-tutorial.pdf`](dist/omni-lm-tutorial.pdf)） · **[English PDF（1,101 pages / 40.3 MiB / 575 bookmarks）](https://nanless.github.io/omni-language-model-tutorial/dist/omni-lm-tutorial-en.pdf)**（仓内文件：[`dist/omni-lm-tutorial-en.pdf`](dist/omni-lm-tutorial-en.pdf)）

**26 篇中英双语主文档 · 8 篇源码与实战手册 · 36 套零 GPU 纯 NumPy 算法内核（58 个源码文件） · 338 道可运行练习 · 487 组编号公式（`\tag`） · 39 对章节教学 SVG + 169 对双语 PNG · 18 段真实音频母源 + 9 段独立 LibriVox 切片 + 112 段对照 WAV（站点 165 个 `<audio>` 播放器） · 14 枚离线双语交互浏览器工具（6 个综合实验室 + 8 枚章节微模拟器） · 268 个 SHA 锁定开源仓库 · 831 篇活跃论文 · 1,211 项基准字段 · 1,070 项证据锁**

代码采用 [MIT 许可证](LICENSE)，原创正文、实战手册与教学插图采用 [CC BY-NC-SA 4.0 许可证](LICENSE-DOCS)。本地[中文站](site/index.html)（含[交互式术语表](site/glossary.html)与[生态看板](site/ecosystem.html)）和[英文站](site_en/index.html)使用离线 MathJax 和随仓 WAV，零 CDN 依赖。[中文 PDF](https://nanless.github.io/omni-language-model-tutorial/dist/omni-lm-tutorial.pdf)（仓内 [`dist/omni-lm-tutorial.pdf`](dist/omni-lm-tutorial.pdf)）和[英文 PDF](https://nanless.github.io/omni-language-model-tutorial/dist/omni-lm-tutorial-en.pdf)（仓内 [`dist/omni-lm-tutorial-en.pdf`](dist/omni-lm-tutorial-en.pdf)）支持离线阅读，外链音频与在线实验室需联网。

[按章节查看前沿文献与证据核验](docs/evidence-review.md#dec-2026-25) · [模型与 API 变更](codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md)

> **信息截止日期：2026-12-25**。全仓上游仓库锁表（268 仓）、模型与商业 API 生命周期基准及前沿文献均按 2026-12-25 口径核定。语音模型的接口状态、实验版本和实际测量日期分开标注；引用榜单或估算成本前，请核对对应的数据划分与输入条件。课程站配套提供交互式白话词典与生态看板，由 [`docs/glossary.md`](docs/glossary.md)、[`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json) 与 [`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json) 单源驱动，练习侧提供 `omni-lab` 统一语义入口，按现行章号运行。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/course-cover-still.svg">
  <img alt="全模态与语音语言模型三步核心机制：左上方展示 24 kHz 连续波形经 100 Hz 梅尔谱与神经编解码压缩为 12.5 Hz 离散 token；左下方展示 Thinker–Talker 解耦架构、3D TMRoPE 时钟与因果声码器；右侧对比 1150 ms 级联管线与 320 ms 原生全双工（快 3.59 倍）及回馈词与打断回滚。" src="assets/readme/course-cover.svg">
</picture>

---

## 按目标三选一起步：三轨学习入口

读者背景与目标各异，全书将下方的 **Track A–D 四条阅读轨道**归纳为以下**三个顶层入口**，方便在 30 秒内锁定起点：

| 入口轨道 | 适合谁与预计投入 | 对应轨道 | 建议起点与核心路线 |
| :--- | :--- | :--- | :--- |
| **轨道一 · 一页速览与架构选型** | 产品与系统架构师、工程负责人、想先看全局再看推导的新手（**2～3 小时**） | `Track A` 起步 | 免安装试听 [Lab 1](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html) 与 [Lab 4](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html) → [`00a` 首跑](chapters/00a_quickstart.md) → [Ch01](chapters/01_problem-definition.md) 与 [`§1.4.5` 指标许可速查卡](chapters/01_problem-definition.md#sec-1-4-5) → [Ch06](chapters/06_multistream-omni-architectures.md) → [Ch09](chapters/09_full-duplex-dialogue.md)–[Ch10](chapters/10_voice-agent-engineering.md) → [Ch15](chapters/15_evaluation-benchmarks-selection.md)（四条评测红线与 `L01–L29` 29 条许可审计） |
| **轨道二 · 零基础系统学习主干** | 零基础初学者、高校学生、语音或纯文本 LLM 工程师（循序通关主教材，**无需 GPU**） | `Track B` + `Track C` 跳读 | [`00a`](chapters/00a_quickstart.md) → [Ch00](chapters/00_math-foundations.md)（**关卡 1A → 1B**；背景跳读查双背景表）→ [第 1～3 章](chapters/01_problem-definition.md)（问题定义、前端与 RVQ/FSQ 编解码）→ [第 4～6 章](chapters/04_asr-translation-speaker.md)（识别、合成与多流主干，就地推导关卡 2a–2b）→ **[Ch09](chapters/09_full-duplex-dialogue.md)–[Ch10](chapters/10_voice-agent-engineering.md)（全双工与 Voice Agent）→ [Ch11](chapters/11_data-engineering-and-multimodal-pretraining.md)–[Ch13](chapters/13_audio-reinforcement-learning.md)（数据预训练、SFT 偏好与在线音频 RL）→ [Ch14](chapters/14_streaming-serving-edge.md)–[Ch16](chapters/16_safety-watermarking-privacy.md)（流式量化、评测与安全）** |
| **轨道三 · 前沿研究与生产实战** | 学术研究者、后训练与推理专家、需复现开源权重或上线子 400 ms 语音智能体的团队 | `Track D` + `HB-00`–`HB-07` | [Ch07](chapters/07_audio-understanding-reasoning.md)–[Ch08](chapters/08_music-sfx-av-generation.md) 与四大前沿专题 [Ch17](chapters/17_continuous-and-diffusion-audio-lm.md)–[Ch20](chapters/20_clinical-neuro-and-scientific-acoustics.md) + [附录 C](chapters/23_appendix-advanced-math.md)（关卡 3 证明）→ **[8 篇源码与复现手册](codes/chapters/ch00/research/README.md)**（`268` 个 SHA 锁定仓库）→ **[HB-07 毕业实战](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)**（子 400 ms WebRTC Voice Agent 与 Omni LoRA SFT/量化部署） |

> 完整章节总表与 `Track A–D` 细化路线（含 DSP / 纯文本 LLM 双背景跳读对照）见下方[全书 26 篇结构与四条统一阅读轨道](#tracks-a-d)。

---

## 先听为快：免安装试听对照与 14 枚交互浏览器工具

不装 Python 也不下载模型权重，直接在浏览器里先用耳朵听懂语音与全模态大模型最常遇到的物理瓶颈：

- **[🔊 首页 4 组精选 A/B 失效对照（8 段共享增益 WAV）](https://nanless.github.io/omni-language-model-tutorial/site/#course-cases)**。请先调低音量。依次比较[分块接缝（第 3 章）](chapters/03_neural-codecs-tokenizers.md#sec-3-5)、[附和与打断的预设响应（第 9 章）](chapters/09_full-duplex-dialogue.md#sec-9-2)、[声码器内部与尾段位宽从 4/4 变为 8/32 位（第 14 章）](chapters/14_streaming-serving-edge.md#sec-14-3)、[普通话四声与 193 Hz 固定基频（第 3 章）](chapters/03_neural-codecs-tokenizers.md#sec-3-3-4)。
- **18 段真实音频母源 + 9 段独立 LibriVox 切片 + 112 段对照 WAV（站点 165 个 `<audio>` 播放器）**：全仓随仓附带 18 段真实音频母源（[`assets/audio/real_voice/downloaded/`](assets/audio/real_voice/downloaded/speech_sources.json)，10 段中英文人声 + 8 段环境/音乐/鸟鸣/轴承场景，`2.22 MiB`）、9 段独立 LibriVox 公有领域真人朗读切片（[`assets/audio/real_voice/`](assets/audio/real_voice/MANIFEST.json)，`0.66 MiB`），以及 18 套共 112 段基于真实母源确定性加工的共享增益对照 WAV（总计 139 段随仓 WAV；离线静态站共渲染 165 个 `<audio>` 播放器：8 处首页精选 + 152 处正文内嵌 + 5 处研究手册内嵌），覆盖多流错位、数据清洗与塌缩、WER reward hacking、过高引导权重金属削波、咖啡馆回馈词误打断、蓝牙窄带擦音消失、立体声混缩空间坍缩与病理/生物声学。按失效现象分类的总索引见[导读音频地图](chapters/00_overview.md#audio-assets)、[试听核对指南](docs/audio-listening.md)与 [HB-05 音频与练习手册](codes/chapters/ch00/research/05_exercises_audio_and_labs.md)。
- **半双工级联（1150 ms）vs. 原生全双工（320 ms，快 3.59×）时序机制一览**（配套 [Lab 4](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html) 与[第 9～10 章](chapters/09_full-duplex-dialogue.md)）：

![半双工级联管线（1150 ms 串行静默墙与重叠截断）与原生全双工双流（用户音频、内心独白与系统音频三轨同步，320 ms 首响、快 3.59 倍，支持回馈词保持与真实打断 KV 回滚）时序对比](assets/readme/duplex-compare.svg)

全书配套 **14 枚离线双语交互浏览器工具（6 个综合实验室 + 8 枚章节微模拟器）**，均支持单文件本地离线运行、一键中英切换与默认关闭自动播放（详细指引见 [`assets/readme/lab/README.md`](assets/readme/lab/README.md)）：

### 6 个综合浏览器实验室（`Lab 1`–`Lab 6`）

| 实验室 | 在线打开 | 本地离线文件 | 你能亲手听见或验证的现象（含一键失效反例） |
|---|---|---|---|
| **Lab 1** | [▶ 压缩码率与失真](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html) | [`lab01_mel_rvq_codec.html`](assets/readme/lab/lab01_mel_rvq_codec.html) | 拖动码本层数 $Q=1\sim 8$，听清语音压缩越狠为什么越发糊；**反例**：极低码率抹平普通话四声 |
| **Lab 2** | [▶ 多流排布与时空对齐](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab02_delay_pattern_tmrope.html) | [`lab02_delay_pattern_tmrope.html`](assets/readme/lab/lab02_delay_pattern_tmrope.html) | 步进对比展平、并行、斜梯延迟（Delay Pattern）与 3D 时钟排布；**反例**：10 分钟多码本展平撑爆显存 |
| **Lab 3** | [▶ 噪声雕琢人声与流匹配](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab03_flow_matching_ode.html) | [`lab03_flow_matching_ode.html`](assets/readme/lab/lab03_flow_matching_ode.html) | 固定步数，比较直线流与弯曲轨迹的误差。再增大引导强度，听辨过冲。 |
| **Lab 4** | [▶ 对讲机等待与电话抢话](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html) | [`lab04_duplex_latency_bargein.html`](assets/readme/lab/lab04_duplex_latency_bargein.html) | 比较模拟首响 1,150 ms 与 320 ms。测试咖啡馆噪声中的附和、打断与回滚。 |
| **Lab 5** | [▶ 音频强化学习防“机器人腔”](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab05_grpo_diffro_alignment.html) | [`lab05_grpo_diffro_alignment.html`](assets/readme/lab/lab05_grpo_diffro_alignment.html) | 看组内同分如何让相对优势归零，再比较模拟词错率与韵律的变化。 |
| **Lab 6** | [▶ 单卡省显存与 3D 声场罗盘](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab06_quantization_vram_spatial.html) | [`lab06_quantization_vram_spatial.html`](assets/readme/lab/lab06_quantization_vram_spatial.html) | 比较同为 50k 步的量化结果，估算并发容量。用耳机比较空间声与单声道。 |

### 8 枚章节微模拟器（`Sim-01`–`Sim-16`）

| 编号 | 关联章节 | 在线 / 离线入口 | 聚焦实验机制 |
|---|---|---|---|
| **Sim-01** | 第 0 章 | [在线](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim01_math_sampling_stft_rope.html) · [离线](assets/readme/lab/sim01_math_sampling_stft_rope.html) | 采样混叠真 FFT、STFT 窗长权衡与 RoPE 复平面旋转 |
| **Sim-02** | 第 2 章 | [在线](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim02_frontend_mel_rf.html) · [离线](assets/readme/lab/sim02_frontend_mel_rf.html) | HTK vs. Slaney 梅尔滤波器组与因果扩张卷积感受野 |
| **Sim-04** | 第 4 章 | [在线](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim04_ctc_rnnt_lattice.html) · [离线](assets/readme/lab/sim04_ctc_rnnt_lattice.html) | CTC 路径折叠与 RNN-T / TDT 二维格点动态规划 |
| **Sim-09** | 第 11～12 章 | [在线](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim09_data_mix_replay.html) · [离线](assets/readme/lab/sim09_data_mix_replay.html) | 多域温度混合、文本回放防遗忘 ODE 与 DPO / SimPO 长度偏置 |
| **Sim-12** | 第 15 章 | [在线](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim12_wer_cer_mer_diff.html) · [离线](assets/readme/lab/sim12_wer_cer_mer_diff.html) | 中英混说 WER / CER / MER 归一化陷阱与真实编辑距离 Diff |
| **Sim-13** | 第 16 章 | [在线](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim13_watermark_privacy.html) · [离线](assets/readme/lab/sim13_watermark_privacy.html) | 三代音频水印抗编解码攻击 BER、McAdams 匿名化与合规检查 |
| **Sim-14** | 第 17 章 | [在线](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim14_masked_diffusion_lm.html) · [离线](assets/readme/lab/sim14_masked_diffusion_lm.html) | 吸收态掩码并行解蔽、`1/τ` 权重拉平与 `σ-VAE` 双级带核验 |
| **Sim-16** | 第 19 章 | [在线](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim16_av_lipsync_estop.html) · [离线](assets/readme/lab/sim16_av_lipsync_estop.html) | ITU-R BT.1359 音画同步感知器与具身机器人语音急停阻尼净空 |

---

## 3 行命令本地跑通（无需 GPU）

先确认 Python 版本不低于 3.12。在仓库根目录打开终端，macOS 与 Linux 可运行以下命令。Windows PowerShell 用户请参阅[15 分钟入门前哨](chapters/00a_quickstart.md)。

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python -m unittest discover -s tests -v
```

第二行生成 `first_vowel.wav`，每两帧梅尔谱合成一帧，共 127 帧。默认帧率 50 Hz，每级 8 个码字，每级增加 150 bps。由 1 级增至 8 级时，标称码率达到 1.20 kbps，梅尔谱重建信噪比从 6.86 dB 升至 15.19 dB。

程序列出的 1150 ms 和 320 ms 是两种管线的示例预算。另一个 25 Hz、每级 4 个码字的 50～200 bps 实验可用 `.venv/bin/python -m codes.chapters.ch00.quickstart_demo` 运行。第三行执行测试。

如果想继续跑通第 0 章全部 8 道零 GPU 基础数学练习，或使用统一语义入口按现行章号运行练习、查看章节试听清单与启动支持 HTTP 206 拖动定位的本地课程站，可接着执行：

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python scripts/omni_lab.py list
.venv/bin/python scripts/omni_lab.py run ch04
.venv/bin/python scripts/omni_lab.py audio ch03 --list-only
.venv/bin/python scripts/serve_site.py --port 8877
```

执行 `.venv/bin/python -m pip install -e . --no-deps` 后，也可直接运行 `omni-lab list`、`omni-lab run ch04` 与 `omni-lab audio ch03 --list-only`。`scripts/serve_site.py` 启动后，在浏览器打开 `http://127.0.0.1:8877/site/index.html`（英文版为 `http://127.0.0.1:8877/site_en/index.html`）即可本地预览全套课程站、交互工具与离线音频。

---

## 从一维声波到实时全双工智能体：六大核心问题

原始麦克风每秒送来 16,000～48,000 个采样点，而人类开口说话的语义速率只有约 3～5 个文本 token 每秒。现代语音与全模态大模型的核心挑战，就是在跨越三个数量级的速率鸿沟时，依然守住词义、音色、情绪语气、音画同步与不到半秒的对话节拍。

| 核心环节 | 解决什么实际问题 | 代表原理与关键概念 | 对应章节 |
|---|---|---|---|
| **听觉前端与神经编解码** | 怎样把高采样率波形压成大模型吃得下的低帧率序列，同时还能清晰还原人声？ | STFT/Mel、自监督编码（HuBERT/WavLM）、残差量化（RVQ/FSQ）与因果声码器 | [第 2 章](chapters/02_acoustic-frontends-ssl.md) · [第 3 章](chapters/03_neural-codecs-tokenizers.md) |
| **单流听觉、发声与生成任务** | 如何做好流式转写、同声传译、零样本克隆、情感声学推理与音乐/音视频生成？ | LLM-ASR 与流式换能器、流匹配语音合成（OT-CFM）、声学思维链与音视频联合扩散 | [04](chapters/04_asr-translation-speaker.md) · [05](chapters/05_tts-speech-generation.md) · [07](chapters/07_audio-understanding-reasoning.md) · [08](chapters/08_music-sfx-av-generation.md) |
| **多流与统一全模态主干** | 文字、语音和视频帧率相差悬殊，怎样在一个模型里对齐时间并实现听说合脑？ | 延迟模式（Delay Pattern）、Thinker–Talker 双系统解耦与 3D 时钟位置编码（TMRoPE） | [第 6 章](chapters/06_multistream-omni-architectures.md) |
| **全双工对话与 Voice Agent** | 如何在边听边说时区分附和“嗯”与真实插话，并把响应压到约 300 ms？ | 五态全双工控制、语义端点预测、WebRTC 传输、打断历史回滚与每分钟成本核算 | [第 9 章](chapters/09_full-duplex-dialogue.md) · [第 10 章](chapters/10_voice-agent-engineering.md) |
| **数据预训练、微调偏好、音频 RL 与端侧部署** | 怎么清洗语料防“语音税”遗忘、用强化学习提质，并塞进单卡或手机？ | 多模态预训练、防遗忘微调与离线偏好、在线音频 RL（GRPO/DiffRO/DuplexPO）、阶段解耦推理与异构量化 | [第 11 章](chapters/11_data-engineering-and-multimodal-pretraining.md) · [第 12 章](chapters/12_multimodal-sft-and-preference.md) · [第 13 章](chapters/13_audio-reinforcement-learning.md) · [第 14 章](chapters/14_streaming-serving-edge.md) |
| **客观评测、安全合规与跨学科前沿** | 如何避开刷榜陷阱与许可雷区，并延伸到潜空间水印、连续扩散、麦克风阵列与垂直声学？ | 四条评测红线与选型树、潜空间水印与隐私合规、无 Tokenizer 扩散、空间阵列衔接、具身 AV 及临床科学声学 | [15](chapters/15_evaluation-benchmarks-selection.md) · [16](chapters/16_safety-watermarking-privacy.md) · [17](chapters/17_continuous-and-diffusion-audio-lm.md) · [18](chapters/18_spatial-array-enhancement-bridge.md) · [19](chapters/19_embodied-av-avatars-gui-agents.md) · [20](chapters/20_clinical-neuro-and-scientific-acoustics.md) |

---

## 本书的四个教学设计亮点

- **15 分钟零 GPU 上手 + 四关卡线性数学阶梯**：先靠免安装实验室和[入门前哨](chapters/00a_quickstart.md)建立听觉与代码直觉，再顺着[第 0 章](chapters/00_math-foundations.md)补齐**关卡 1A（采样与概率）→ 关卡 1B（时频、卷积与注意力/RoPE）**；**关卡 2a/2b（量化、CTC、流匹配与延迟模式）**在第 3～6 章主讲节就地推导（索引见[第 0 章 §0.3.1](chapters/00_math-foundations.md#sec-0-3-1)），强化学习推导、离散扩散与空间球谐等**关卡 3**高阶工具独立放在[附录 C](chapters/23_appendix-advanced-math.md)按需翻查。
- **不跳步五步推导 + 纯 NumPy 可复算底座**：每个核心公式都按“物理直觉 → 极小手算例 → 零跳步展开 → 图表核对 → 失效边界”讲透，338 道练习与 39 对章节教学 SVG + 169 对双语 PNG 均可无 GPU 复算；重型多卡 GPU 训练与部署配方独立沉淀在 **[8 篇实战与源码手册（`HB-00`–`HB-07`）](codes/chapters/ch00/research/README.md)** 中，不打断正文主线。
- **专讲“什么时候会失效”的声音对照体系**：全书 18 段真实音频母源 + 9 段独立 LibriVox 切片 + 112 段共享增益对照 WAV（站点 165 个 `<audio>` 播放器）与 14 枚离线双语交互浏览器工具（6 个综合实验室 + 8 枚章节微模拟器）专门把常见线上坑变成可听可测的对照，从普通话四声坍塌、咖啡馆误打断到声码器 INT4 蜂鸣，一听即懂。
- **同口径评测红线与离线可读体验**：第 15 章系统拆解文本归一化陷阱、代理指标天花板、`L01–L29`（29 条）四层开源许可边界与成本盈亏计算；全套中英静态课程站与标签化 A4 PDF 均可完全离线浏览与检索。

---

<a id="tracks-a-d"></a>

## 全书 26 篇结构与四条统一阅读轨道（Track A–D）

| 阶段 | 章节范围 | 核心主题 | 快速入口 |
|---|---|---|---|
| **热身与渐进底座** | 导读、入门前哨、第 0～1 章 | 15 分钟零 GPU 动手起手、关卡 1A–1B 数学底座、模态速率鸿沟与六大架构范式 | [导读](chapters/00_overview.md) · [入门前哨](chapters/00a_quickstart.md) · [第 0 章数学](chapters/00_math-foundations.md) · [01 问题定义](chapters/01_problem-definition.md) |
| **听觉前端与神经编解码** | 第 2～3 章 | 时频前端与自监督编码、离散神经编解码（RVQ/FSQ）与流式因果声码器 | [02 前端与 SSL](chapters/02_acoustic-frontends-ssl.md) · [03 神经编解码](chapters/03_neural-codecs-tokenizers.md) |
| **单流听说、多流主干与音频生成** | 第 4～8 章 | 流式 ASR 与同声传译、零样本语音合成与 OT-CFM 流匹配、多流全模态主干、音频推理与音视频生成 | [04 识别与同传](chapters/04_asr-translation-speaker.md) · [05 语音合成](chapters/05_tts-speech-generation.md) · [06 全模态主干](chapters/06_multistream-omni-architectures.md) · [07 理解与推理](chapters/07_audio-understanding-reasoning.md) · [08 音乐与 AV](chapters/08_music-sfx-av-generation.md) |
| **全双工、数据、后训练与生产验收** | 第 9～16 章 | 全双工对话、Voice Agent、数据预训练、SFT 与离线偏好、在线音频 RL、流式部署、评测与安全治理 | [09 全双工](chapters/09_full-duplex-dialogue.md) · [10 Voice Agent](chapters/10_voice-agent-engineering.md) · [11 数据预训练](chapters/11_data-engineering-and-multimodal-pretraining.md) · [12 SFT与偏好](chapters/12_multimodal-sft-and-preference.md) · [13 在线音频RL](chapters/13_audio-reinforcement-learning.md) · [14 流式与端侧](chapters/14_streaming-serving-edge.md) · [15 评测选型](chapters/15_evaluation-benchmarks-selection.md) · [16 安全水印](chapters/16_safety-watermarking-privacy.md) |
| **四大前沿专题与三篇附录** | 第 17～20 章、附录 A/B/C | 连续与扩散音频 LM、空间阵列衔接、数字人与具身 AV、临床神经与工业声学；符号/排障/高阶数学 | [17 连续与扩散](chapters/17_continuous-and-diffusion-audio-lm.md) · [18 空间阵列](chapters/18_spatial-array-enhancement-bridge.md) · [19 具身 AV](chapters/19_embodied-av-avatars-gui-agents.md) · [20 垂直声学](chapters/20_clinical-neuro-and-scientific-acoustics.md) · [附录 A](chapters/21_appendix-symbols-math.md) · [附录 B](chapters/22_appendix-guide.md) · [附录 C](chapters/23_appendix-advanced-math.md) |
| **源码与工程实战手册** | `HB-00`–`HB-07`（8 篇） | 编解码与模型源码剖析、GPU 训练与 RL 配方、流式 Serving 与端侧部署、练习音频总表、榜单许可与端到端毕业实战 | [HB-00 总索引](codes/chapters/ch00/research/README.md) · [HB-01](codes/chapters/ch00/research/01_codecs_and_tokenizers.md) · [HB-02](codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) · [HB-03](codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) · [HB-04](codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md) · [HB-05](codes/chapters/ch00/research/05_exercises_audio_and_labs.md) · [HB-06](codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) · [HB-07 毕业实战](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) |

> **与上方三轨入口的映射**：**轨道一（一页速览）** 对应下方 **Track A** 起步；**轨道二（系统学习主干）** 对应 **Track B** 主干及 **Track C** 双背景跳读，按 **`Ch00 → Ch01–Ch08 → Ch09–Ch10 → Ch11–Ch13 → Ch14–Ch16`** 自然章号线性直通；**轨道三（研究与实战）** 对应 **Track D** 并衔接 `HB-00`–`HB-07` 八篇手册。

全站统一采用四条阅读轨道（详细分周步骤与双背景自检表见[全书导读第 3 节](chapters/00_overview.md)与[附录 B §22.1](chapters/22_appendix-guide.md#sec-22-1)）：

- **Track A · 周末全景速览**（`6～8 小时`）：面向架构师、技术负责人与想先看全局的读者。跑通[入门前哨](chapters/00a_quickstart.md)与 Lab 1 / Lab 4，读[关卡 1A](chapters/00_math-foundations.md#sec-0-1) → [第 1 章](chapters/01_problem-definition.md) → [第 9～10 章](chapters/09_full-duplex-dialogue.md) → [第 11 章 §11.2](chapters/11_data-engineering-and-multimodal-pretraining.md#sec-11-2) → [第 15 章](chapters/15_evaluation-benchmarks-selection.md)，快速建立范式、延迟、成本与评测红线判断力。
- **Track B · 核心算法与 Voice Agent 主线**（约 6 周）：面向零基础与工程读者。按自然线性顺序通关关卡 1A→1B→2a→2b 与第 0～16 章（**[Ch09–10](chapters/09_full-duplex-dialogue.md) 全双工与智能体 → [Ch11](chapters/11_data-engineering-and-multimodal-pretraining.md) 数据预训练 → [Ch12](chapters/12_multimodal-sft-and-preference.md) SFT/偏好 → [Ch13](chapters/13_audio-reinforcement-learning.md) 在线 RL → [Ch14–16](chapters/14_streaming-serving-edge.md) 部署评测与安全**），联动[§3.3.4 声调](chapters/03_neural-codecs-tokenizers.md#sec-3-3-4)、[§4.2.5 语码转换](chapters/04_asr-translation-speaker.md#sec-4-2-5)与[§4.3 同传](chapters/04_asr-translation-speaker.md#sec-4-3)，最后完成 [HB-07 实战](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)（首遍跳过附录 C）。
- **Track C · DSP / LLM 双背景直通**（`2～4 周`）：面向已有传统语音 DSP 背景或纯文本 LLM 背景的工程师。按[导读第 3 节](chapters/00_overview.md)对照表跳过已熟基础，直攻跨界盲区（DSP 背景补多流主干、RL 与量化；LLM 背景补采样、STFT/Mel、3D TMRoPE、编解码与传输延迟；主干章节按因果顺序线性排布，无需跳章）。
- **Track D · 前沿深研与毕业实战**（`10～14 周`）：面向科研人员与全栈负责人。在 Track B 基础上通读[附录 C 关卡 3](chapters/23_appendix-advanced-math.md)与[第 17～20 章](chapters/17_continuous-and-diffusion-audio-lm.md)四大前沿专题，结合全套 [8 篇源码手册](codes/chapters/ch00/research/README.md)开展多卡复现与生产级排障。

完成选轨后，可先试做[四站练习](docs/learning-path.md)。从第一组音频帧到迟到的查单结果、反讽请求和鸟鸣，每次只改一个条件，再核对预测。

---

## 仓库资源地图与许可

- **导读与入门前哨**：[`chapters/00_overview.md`](chapters/00_overview.md) · [`chapters/00a_quickstart.md`](chapters/00a_quickstart.md)
- **14 枚离线双语交互浏览器工具（6 综合实验室 + 8 微模拟器）总索引**：[`assets/readme/lab/README.md`](assets/readme/lab/README.md)
- **在线 / 离线课程站工作台**：[`site/index.html`](site/index.html) · [`site/glossary.html`](site/glossary.html) · [`site/ecosystem.html`](site/ecosystem.html)
- **源码剖析与 GPU 实战手册（`HB-00`–`HB-07`）**：[`codes/chapters/ch00/research/README.md`](codes/chapters/ch00/research/README.md) · [`codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md`](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)
- **纯 NumPy 实验代码、338 道练习与 139 段随仓 WAV（18 母源 + 9 切片 + 112 对照）索引**：[`codes/chapters/README.md`](codes/chapters/README.md) · [`codes/chapters/ch00/research/05_exercises_audio_and_labs.md`](codes/chapters/ch00/research/05_exercises_audio_and_labs.md)
- **上游开源仓库索引、算法覆盖与日期戳快照**：[`codes/chapters/ch00/upstream/README.md`](codes/chapters/ch00/upstream/README.md) · [`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json) · [`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)
- **构建、制图、离线站点与 PDF 脚本**：[`scripts/README.md`](scripts/README.md) · [`scripts/book_manifest.json`](scripts/book_manifest.json)
- **工程文档、术语表与评审回放指南**：[`docs/README.md`](docs/README.md) · [`docs/glossary.md`](docs/glossary.md) · [`docs/evidence-review.md`](docs/evidence-review.md) · [`docs/audio-listening.md`](docs/audio-listening.md) · [`docs/replay-duplex.md`](docs/replay-duplex.md)
- **协作者规范、第三方声明与完整英文版**：[`AGENTS.md`](AGENTS.md) · [`THIRD_PARTY.md`](THIRD_PARTY.md) · [`codes/chapters/ch00/COVERAGE.md`](codes/chapters/ch00/COVERAGE.md) · [`codes/chapters/ch00/THIRD_PARTY.md`](codes/chapters/ch00/THIRD_PARTY.md) · [`README_EN.md`](README_EN.md) · [`site_en/index.html`](site_en/index.html)

本仓库原创软件代码与脚本采用 [MIT 许可证](LICENSE)，原创教材正文、研究手册与教学插图采用 [CC BY-NC-SA 4.0 许可证](LICENSE-DOCS)；引用的第三方开源实现、公开音频数据集与商业 API 定价基准均严格保留各自原始许可与日期戳条款。
