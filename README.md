# 全模态与语音语言模型教程：从底层原理到 Voice Agent 工程实践

🌐 **简体中文** ｜ [English](README_EN.md)

[![Edition: v3.0](https://img.shields.io/badge/Edition-v3.0-0F6D7A)](https://github.com/nanless/omni-language-model-tutorial/releases/latest) [![Cutoff: 2026-12-25](https://img.shields.io/badge/Cutoff-2026--12--25-1F5A92)](reports/snapshots/2026-12.json) [![Code: MIT](https://img.shields.io/badge/Code-MIT-237263)](LICENSE) [![Docs: CC BY-NC-SA 4.0](https://img.shields.io/badge/Docs-CC%20BY--NC--SA%204.0-5A554D)](LICENSE-DOCS)

一部面向零基础学习者、语音与全模态算法研究者及实时系统工程师的开源中英双语教材。全书采用 **Thinker-first 体系**，按 **`1 + 8` 九册精装**（`Vol.0`–`Vol.8`）组织：必读主干 `Vol.1`–`Vol.5`（34 章）按纯 Talker 主章 `Ch17` 与显式专栏 `§24.6`/`§26.5` 计，非 Talker : Talker 实测约 **`25.3 : 1`**（ZH，Talker 仅占 `3.8%`；EN **`23.6 : 1`** / `4.1%`；并入 `Vol.6` 选修生成章 `Ch35–36` 后为 `10.4 : 1` ZH / `9.2 : 1` EN）；强化学习双章 `Ch25–26` 中 Thinker 占 **`97.0%`**（ZH；EN `97.1%`，`§26.5` Talker 专栏占 `3.0%` / `2.9%`），3 章选修卷 `Vol.6` 归口声学生成、音乐分离与空间具身。全书从麦克风采集的 16 kHz 一维声波出发，坚持**先用耳朵听出声音怎样崩塌，再用纯 NumPy 零 GPU 验证与推导公式**。

**[▶ 在线互动课程站](https://nanless.github.io/omni-language-model-tutorial/site/)** ｜ **[🚀 零 GPU 快速上手](chapters/00a_quickstart.md)** ｜ **[⬇ 获取九卷离线 PDF](https://github.com/nanless/omni-language-model-tutorial/releases/latest)**

> **信息截止日期：2026-12-25** · 全书 44 篇双语主文、40 套独立纯 NumPy v3 核、18 套可听崩塌微玩具、5 座工程实战营与 14 枚活跃离线交互浏览器工具均可在普通 CPU 笔记本运行，零 GPU 门槛。

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/readme/course-cover-still.svg">
  <img alt="全模态与语音语言模型核心机制：24 kHz 连续波形经梅尔谱与音频编码压缩进入 Thinker–Talker 主干与 3D TMRoPE 时钟，并与 1150 ms 级联管线对比 320 ms 原生全双工及打断回滚。" src="assets/readme/course-cover.svg">
</picture>

---

<a id="tracks-a-d"></a>

## 30 秒选路线：三条起点直达目标

| 学习路线 | 适合读者与投入 | 核心路径与交付结果 |
| :--- | :--- | :--- |
| **⚡ Track 1 · 零基础与实时语音助手（4 周）** | 零基础初学者、高校学生与实时语音工程师（无需 GPU） | [Vol.0 导引卷 4 篇](chapters/00_overview.md) → [Vol.1 前端与流式 ASR](chapters/01_problem-definition.md) → [Vol.2 理解与全模态主干](chapters/10_general-audio-sed-music-lalm.md) → [Vol.3 发声、全双工、Agent 与 Serving](chapters/17_pluggable-speech-output-codecs.md) → [Vol.5 四条评测红线](chapters/31_eval-principles-anti-shortcuts.md) → [`workshops/` 五座实战营](workshops/README.md) |
| **🛠️ Track 2 · 微调、数据、评测与选型（1～2 周）** | 技术负责人、产品架构师、后训练与评测工程师 | [导读](chapters/00_overview.md) · [`00a` 显存账](chapters/00a_quickstart.md) · [`00c` 接口与度量尺](chapters/00c_audio-llm-interfaces-metrics.md) → [Ch01](chapters/01_problem-definition.md) · [Ch04 编码器](chapters/04_continuous-audio-encoders-alignment.md) · [Ch08–09 排障与分离](chapters/08_asr-engineering-alignment-and-st.md) → [Vol.4 预训练/SFT/RL/安全](chapters/23_data-pipelines-omni-pretraining.md) → [Vol.5 语料与基准](chapters/29_corpora-asr-dialects-speaker.md) → [Layer-4 活体生态看板](ecosystem/README.md) |
| **🔬 Track 3 · 全栈算法研究与复现（2～4 周）** | 算法研究者、硕博研究生、复现开源权重的团队 | 速览 [Vol.0](chapters/00a_quickstart.md) → 系统通读 [Vol.1–Vol.5 必读主干 34 章](chapters/01_problem-definition.md) → 按需选读 [Vol.6 选修 3 章](chapters/35_elective-modern-acoustic-generation.md)、[Vol.7 附录 C 高阶证明](chapters/40_appendix-advanced-math.md)与 [Vol.8 `HB-00`–`HB-07` 源码手册](codes/chapters/ch00/research/README.md) |

> **纯文本 LLM 工程师快速通道**：熟悉注意力与 KV Cache 的读者可直接扫完 [`00c` 接口与序列悬崖](chapters/00c_audio-llm-interfaces-metrics.md)，跳入 [Vol.1 第 1～2 章](chapters/01_problem-definition.md)与 [Vol.2 第 12 章主干底层机制](chapters/12_omni-backbone-tmrope-deltanet.md)补齐声学增量；选路前也可先试做 [四站零 GPU 交互练习](docs/learning-path.md)。

---

## 3 行命令，10 秒零痛苦开跑（零 GPU）

核心学习运行时仅依赖纯 `numpy>=1.26`（Python 3.10+ 即可，推荐 3.12+），不安装 PyTorch，也无需提前下载大模型权重。在仓库根目录执行：

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -e .
.venv/bin/python scripts/omni_lab.py doctor && .venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/serve_site.py --port 8877
```

- **轻依赖安装**：第一行在数秒内完成纯 NumPy 安装并注册 `omni-lab` 命令行；仅在本地重绘图表或构建出版产物时按需安装 `pip install -e ".[publish]"`。
- **一键体检与亲耳听崩塌**：第二行先核验 Python、NumPy、真实母源与 18 套微玩具状态，再拿 3.20 秒咖啡馆订单真声跑通 `toy 01`，导出混叠折返与 STFT 窗长拖尾的共享增益对比 WAV；换 `toy 13` 或 `toy 17` 可直接体验反讽盲区与正交安全转向。
- **本地离线课程站**：第三行启动支持 HTTP 206 分段拖动的本地预览站，浏览器访问 `http://127.0.0.1:8877/site/index.html`（英文版为 `/site_en/index.html`），离线内置 MathJax 与随仓真声，零 CDN 依赖；全站与便携首页同步支持 9 档页面内容整体缩放（`70%～150%`、快捷键 `Alt+-/=/0`、`localStorage.omni_content_zoom` 跨页记忆，打印自动复位为 `100%`）。

---

## `1 + 8` 九册精装体系与离线 PDF 获取

全书按知识半衰期将稳定原理、独立题解、源码手册与易变生态彻底解耦为 **`1 + 8` 九册精装（`Vol.0`–`Vol.8`）** 与 **Layer-4 在线生态层**：

| 分卷 / 层级 | 涵盖范围 | 核心定位与仓库入口 |
| :--- | :--- | :--- |
| **Vol.0 · 导引卷** | 4 篇（`00_overview`、`00a`、`00b`、`00c`） | 零基础 4 小时起步：阅读路线、显存账、声音读写与语谱图排障、音频入 LLM 接口与 20 问索引 → [`chapters/00_overview.md`](chapters/00_overview.md) |
| **Vol.1 · 感知与识别卷** | 9 篇（`Ch01`–`Ch09`） | 速率鸿沟、时钟漂移与经典特征、AEC 双路分叉与门控、连续编码器、八类 SSL、流式与旗舰 ASR、强制对齐与同传、说话人分离与唇读 → [`chapters/01_problem-definition.md`](chapters/01_problem-definition.md) |
| **Vol.2 · 理解与全模态主干卷** | 7 篇（`Ch10`–`Ch16`） | 通用声景与音乐理解、副语言与反讽、TMRoPE 与混合注意力、Thinker 主干深度剖析上下篇、声学推理与长记忆、AudioSAE 与 SARSteer 可解释性 → [`chapters/10_general-audio-sed-music-lalm.md`](chapters/10_general-audio-sed-music-lalm.md) |
| **Vol.3 · 输出、全双工与服务卷** | 6 篇（`Ch17`–`Ch22`） | 可插拔流式语音输出与 Codec、全双工 16 步主链与 WebRTC/AEC3、四大全双工架构上下篇、Voice Agent 工程边界、流式 Serving 异构量化与毫秒回滚 → [`chapters/17_pluggable-speech-output-codecs.md`](chapters/17_pluggable-speech-output-codecs.md) |
| **Vol.4 · 预训练、RL 与安全卷** | 6 篇（`Ch23`–`Ch28`） | 双轨音频数据清洗与预训练、SFT 反遗忘与离线偏好、六大 RLVR 优化器与 Thinker 四大战场（Thinker 占 `97.0%` ZH / `97.1%` EN，`§26.5` Talker 专栏占 `3.0%` / `2.9%`）、纵深安全护栏、局部伪造定位与 7 法规 → [`chapters/23_data-pipelines-omni-pretraining.md`](chapters/23_data-pipelines-omni-pretraining.md) |
| **Vol.5 · 语料、基准与难例卷** | 6 篇（`Ch29`–`Ch34`） | 144 语料与 21 类工业标注标本、四条评测红线与反刷分工程、赛道 1–7 共 125 项有效基准剖析与 60 道真题加 5 条极端难例 → [`chapters/29_corpora-asr-dialects-speaker.md`](chapters/29_corpora-asr-dialects-speaker.md) |
| **Vol.6 · 选修扩展卷** | 3 篇（`Ch35`–`Ch37`） | 现代声学生成与流匹配/扩散音频 LM、宽带音乐音效与开放指令分离、空间阵列前端衔接与实时数字人/具身急停 → [`chapters/35_elective-modern-acoustic-generation.md`](chapters/35_elective-modern-acoustic-generation.md) |
| **Vol.7 · 习题全解与技术附录** | 38 册题解 + 16 道 CAP + 3 篇附录 | 420 道零 GPU CLI 题解（`exercises/ex01..ex38`）、16 道系统设计大题（[`capstones.md`](exercises/capstones.md)）与附录 A（90 命名空间与 11 旗舰轴序）/ B（排障树）/ C（六大定理证明） → [`exercises/README.md`](exercises/README.md) |
| **Vol.8 · 源码手册与实战营** | 8 篇手册（`HB-00`–`HB-07`）+ 5 营实战 | 278 仓源码解析、20 组（25 文件）HF Config 标本、10 套单卡/云端配方与 5 座零 GPU 实战营 → [`codes/chapters/ch00/research/README.md`](codes/chapters/ch00/research/README.md) |
| **Layer-4 · 活体生态与延伸** | 4 篇生态看板 + 1 篇网站延伸页 | 季度报价与 TCO、API 退市日历、季度红绿灯选型与跨学科临床/神经/科学声学延伸 → [`ecosystem/README.md`](ecosystem/README.md) · [`docs/extensions/clinical-neuro-scientific-acoustics.md`](docs/extensions/clinical-neuro-scientific-acoustics.md) |

### 18 册正式 PDF/UA-1 按需校验下载

全书提供 **18 册标签化 A4 PDF/UA-1**，`v3.0.0` 实测总量 **`3,829 页 / 178.03 MiB`**（中文 `Vol.0`–`Vol.8` 共 9 册 `1,839 页 / 96.72 MiB`，英文 9 册 `1,990 页 / 81.31 MiB`），统一经 [GitHub Releases](https://github.com/nanless/omni-language-model-tutorial/releases/latest) 分发，逐卷页数、字节体积与 SHA-256 校验和以仓内 [`dist/PDF_MANIFEST.json`](dist/PDF_MANIFEST.json) 为唯一权威源。运行纯标准库脚本 `scripts/download_pdfs.py` 即可按卷或全套下载并自动验签：

```bash
# 下载中文导引卷（支持 --vol vol0,vol1,vol2 或 --all，英文将 --lang 换为 en）
python3 scripts/download_pdfs.py --vol vol0 --lang zh
python3 scripts/download_pdfs.py --all --lang zh

# 校验本地清单并对 GitHub Releases 远端链接做 HEAD + Content-Length 核验
python3 scripts/download_pdfs.py --check-manifest
python3 scripts/download_pdfs.py --verify-remote --lang both
```

![半双工级联管线（1150 ms 串行静默墙与重叠截断）与原生全双工双流（用户音频、内心独白与系统音频三轨同步，320 ms 首响、快 3.59 倍，支持回馈词保持与真实打断 KV 回滚）时序对比](assets/readme/duplex-compare.svg)

---

## 动手实战五件套：内核 · 微玩具 · 实战营 · 配方 · 交互台

- **40 套独立纯 NumPy v3 核 + 6 站 `omni_mini` + 既有 23 包兼容**：[`codes/kernels/`](codes/kernels/README.md) 提供 `G01`–`G40` 共 40 套模块化零 GPU 算法核与 6 个扩展习题包；[`codes/omni_mini/`](codes/omni_mini/) 串联 6 站有状态端到端流水线（`s01`–`s06`）；[`codes/chapters/`](codes/chapters/README.md) 原样保留 23 个物理章包 58 个 `core/*.py` 模块，零修改兼容。
- **18 套 `< 120` 行可听崩塌微玩具（[`codes/toys/`](codes/toys/README.md)）**：单文件纯 NumPy，直接加载随仓真声输出 `-18 dBFS` 共享增益对比 WAV。运行 `.venv/bin/python scripts/omni_lab.py toy list` 查看 `toy01`–`toy18`，完整覆盖混叠、RVQ 金属音、四声拉平、CTC 塌缩、CFG 过冲、Delay 错位、双工回声、数据塌缩、GRPO 念经、INT4 蜂鸣、空间梳状滤波、水印洗白、音频反讽、评测陷阱、Audio-Zoom/MGRD、TMRoPE、AudioSAE/SARSteer 与 DeltaNet 回滚。
- **5 座零 GPU 工程实战营（[`workshops/`](workshops/README.md)）**：面向 `HB-07` 的 5 套可导入代码仓，共 **28 项冒烟测试**（`6+5+5+6+6`），全部支持 `--mode cpu-offline` 离线验通；运行 `.venv/bin/python scripts/omni_lab.py workshop smoke` 一键验收。
- **10 套云端与单卡工程配方（[`codes/recipes/`](codes/recipes/README.md)）**：独立隔离 8 套单卡 A800 配方（`r01`–`r08`，含 Whisper LoRA、Qwen-Omni Thinker SFT、GRPO/MGRD、Parakeet-TDT 导出、DiariZen+ReDimNet、vLLM-Omni、SARSteer 护栏与异构量化）以及 `eval_bench.py` 与 `live_mic_100loc.py`，不污染核心纯 NumPy 依赖。
- **四大活体工作台与 14 枚活跃离线交互工具**：课程站提供交互实验室大厅 [`labs.html`](https://nanless.github.io/omni-language-model-tutorial/site/labs.html)（[本地工具索引](assets/readme/lab/README.md)，14 枚活跃工具 + 4 枚融合重定向壳 = 18 枚 HTML）、系统架构图鉴 [`architectures.html`](https://nanless.github.io/omni-language-model-tutorial/site/architectures.html)（59 件展品 / 12 大赛道）、全景生态看板 [`ecosystem.html`](https://nanless.github.io/omni-language-model-tutorial/site/ecosystem.html)（278 锁定仓、269 有效语料基准、7 项法规、27 条生命周期公告与 29 条许可陷阱）与互动白话词典 [`glossary.html`](https://nanless.github.io/omni-language-model-tutorial/site/glossary.html)。

---

<a id="curriculum-map"></a>

## 完整目录索引、实战营与维护者台账（按需展开）

<details>
<summary><strong>展开全书九卷目录：44 篇主文 · 38 册独立题解 · 16 道系统设计大题 · 8 篇源码手册</strong></summary>

### 1. Vol.0 – Vol.7 全部 44 篇双语主文与 38 册独立纯题解

| 卷次 | 主文链接（`chapters/`） | 对应独立题解（`exercises/`） |
| :--- | :--- | :--- |
| **Vol.0 · 导引卷（4 篇）** | [00 导读与路线](chapters/00_overview.md) · [00a 快速上手与显存账](chapters/00a_quickstart.md) · [00b 声音读写与语谱图](chapters/00b_sound-io-and-spectrograms.md) · [00c 接口、路线与 20 问](chapters/00c_audio-llm-interfaces-metrics.md) | 导引卷不设独立题册，配套 `omni_lab.py doctor` 与微玩具 |
| **Vol.1 · 感知与识别卷（9 篇）** | [01 问题定义与六类范式](chapters/01_problem-definition.md) · [02 数字音频与时钟漂移](chapters/02_audio-io-physics-classical-features.md) · [03 前端门控与双路 AEC](chapters/03_front-end-enhancement-aec-kws-vad.md) · [04 连续编码器与模长校准](chapters/04_continuous-audio-encoders-alignment.md) · [05 八类自监督音频表征](chapters/05_self-supervised-speech-audio-ssl.md) · [06 流式 ASR 核心算法](chapters/06_streaming-asr-core-algorithms.md) · [07 主流旗舰 ASR 架构](chapters/07_flagship-asr-architectures.md) · [08 强制对齐、排障与同传](chapters/08_asr-engineering-alignment-and-st.md) · [09 说话人分离与视听唇读](chapters/09_speaker-diarization-tse-avsr.md) | [ex01](exercises/ex01_problem-definition.md) · [ex02](exercises/ex02_audio-io-physics-classical-features.md) · [ex03](exercises/ex03_front-end-enhancement-aec-kws-vad.md) · [ex04](exercises/ex04_continuous-audio-encoders-alignment.md) · [ex05](exercises/ex05_self-supervised-speech-audio-ssl.md) · [ex06](exercises/ex06_streaming-asr-core-algorithms.md) · [ex07](exercises/ex07_flagship-asr-architectures.md) · [ex08](exercises/ex08_asr-engineering-alignment-and-st.md) · [ex09](exercises/ex09_speaker-diarization-tse-avsr.md) |
| **Vol.2 · 理解与全模态主干卷（7 篇）** | [10 通用声景与 LALM](chapters/10_general-audio-sed-music-lalm.md) · [11 副语言、情感与反讽](chapters/11_paralinguistics-emotion-asa.md) · [12 全模态主干底层机制](chapters/12_omni-backbone-tmrope-deltanet.md) · [13 Thinker 剖析（上）](chapters/13_omni-thinker-architectures-part1.md) · [14 Thinker 剖析（下）](chapters/14_omni-thinker-architectures-part2.md) · [15 声学推理与长记忆](chapters/15_acoustic-reasoning-long-memory.md) · [16 AudioSAE 与 SARSteer](chapters/16_mechanistic-interp-audiosae-steer.md) | [ex10](exercises/ex10_general-audio-sed-music-lalm.md) · [ex11](exercises/ex11_paralinguistics-emotion-asa.md) · [ex12](exercises/ex12_omni-backbone-tmrope-deltanet.md) · [ex13](exercises/ex13_omni-thinker-architectures-part1.md) · [ex14](exercises/ex14_omni-thinker-architectures-part2.md) · [ex15](exercises/ex15_acoustic-reasoning-long-memory.md) · [ex16](exercises/ex16_mechanistic-interp-audiosae-steer.md) |
| **Vol.3 · 输出、全双工与服务卷（6 篇）** | [17 可插拔语音输出与 Codec](chapters/17_pluggable-speech-output-codecs.md) · [18 全双工 16 步与 WebRTC](chapters/18_full-duplex-16step-webrtc-svad.md) · [19 全双工架构（上）](chapters/19_full-duplex-parallel-tdm-continuous.md) · [20 全双工架构（下）](chapters/20_full-duplex-bypass-ssm-frontiers.md) · [21 实时 Voice Agent 工程](chapters/21_voice-agents-frameworks-edge-cases.md) · [22 流式 Serving 与回滚](chapters/22_streaming-serving-quant-rollback.md) | [ex17](exercises/ex17_pluggable-speech-output-codecs.md) · [ex18](exercises/ex18_full-duplex-16step-webrtc-svad.md) · [ex19](exercises/ex19_full-duplex-parallel-tdm-continuous.md) · [ex20](exercises/ex20_full-duplex-bypass-ssm-architectures.md) · [ex21](exercises/ex21_voice-agents-frameworks-edge-cases.md) · [ex22](exercises/ex22_streaming-serving-quant-rollback.md) |
| **Vol.4 · 预训练、RL 与安全卷（6 篇）** | [23 数据清洗与全模态预训练](chapters/23_data-pipelines-omni-pretraining.md) · [24 SFT、反遗忘与偏好](chapters/24_multimodal-sft-offline-preference.md) · [25 在线 RL（上）六优化器](chapters/25_audio-online-rl-optimizers.md) · [26 在线 RL（下）四大战场](chapters/26_audio-online-rl-domains.md) · [27 音频安全与纵深护栏](chapters/27_audio-llm-safety-guardrails.md) · [28 伪造定位、水印与合规](chapters/28_forgery-localization-watermarks.md) | [ex23](exercises/ex23_data-pipelines-omni-pretraining.md) · [ex24](exercises/ex24_multimodal-sft-offline-preference.md) · [ex25](exercises/ex25_audio-online-rl-optimizers.md) · [ex26](exercises/ex26_audio-online-rl-domains.md) · [ex27](exercises/ex27_audio-llm-safety-guardrails.md) · [ex28](exercises/ex28_forgery-localization-watermarks.md) |
| **Vol.5 · 语料、基准与难例卷（6 篇）** | [29 ASR/方言/多说话人语料](chapters/29_corpora-asr-dialects-speaker.md) · [30 通用理解与 12 类核心标注（随仓 21 类完整标本 `SPEC-01`–`SPEC-21`）](chapters/30_corpora-understanding-annotations.md) · [31 评测原则与四红线](chapters/31_eval-principles-anti-shortcuts.md) · [32 基准全景（上）赛道 1–2](chapters/32_benchmarks-tracks-1-2-cases.md) · [33 基准全景（中）赛道 3–5](chapters/33_benchmarks-tracks-3-5-cases.md) · [34 基准全景（下）赛道 6–7](chapters/34_benchmarks-tracks-6-7-hardcases.md) | [ex29](exercises/ex29_corpora-asr-dialects-speaker.md) · [ex30](exercises/ex30_corpora-understanding-annotations.md) · [ex31](exercises/ex31_eval-principles-anti-shortcuts.md) · [ex32](exercises/ex32_benchmarks-tracks-1-2-cases.md) · [ex33](exercises/ex33_benchmarks-tracks-3-5-cases.md) · [ex34](exercises/ex34_benchmarks-tracks-6-7-hardcases.md) |
| **Vol.6 · 选修扩展卷（3 篇）** | [35 现代声学生成与扩散 LM](chapters/35_elective-modern-acoustic-generation.md) · [36 音乐、音效与指令分离](chapters/36_elective-music-sfx-av-separation.md) · [37 空间阵列与具身交互](chapters/37_elective-spatial-arrays-avatars-embodied.md) | [ex35](exercises/ex35_elective-modern-acoustic-generation.md) · [ex36](exercises/ex36_elective-music-sfx-av-separation.md) · [ex37](exercises/ex37_elective-spatial-arrays-avatars-embodied.md) |
| **Vol.7 · 技术附录与系统大题（3 篇）** | [附录 A 符号基准与 90 命名空间](chapters/38_appendix-symbols-math.md) · [附录 B 排障总览与 30 问评审](chapters/39_appendix-triage-and-review.md) · [附录 C 高阶推导与六大定理](chapters/40_appendix-advanced-math.md) | [ex38 附录 C 六定理验算](exercises/ex38_appendix-advanced-math.md) · [CAP-01～CAP-16 系统设计大题全集](exercises/capstones.md) |

### 2. Vol.8 源码研究手册（`HB-00`–`HB-07`）、Layer-4 生态看板与网站延伸页

- **8 篇 Layer-2 源码与实战手册**：[HB-00 总索引](codes/chapters/ch00/research/README.md) · [HB-01 编解码](codes/chapters/ch00/research/01_codecs_and_tokenizers.md) · [HB-02 模型与推理](codes/chapters/ch00/research/02_asr_tts_and_omni_models.md) · [HB-03 训练与 RL](codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md) · [HB-04 部署与 Agent](codes/chapters/ch00/research/04_serving_edge_and_voice_agents.md) · [HB-05 练习与音频](codes/chapters/ch00/research/05_exercises_audio_and_labs.md) · [HB-06 榜单与许可](codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md) · [HB-07 毕业实战](codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)
- **4 篇 Layer-4 生态看板**：[生态总览](ecosystem/README.md) · [商业报价与 TCO](ecosystem/pricing-and-tco.md) · [季度红绿灯选型](ecosystem/quarterly-selection.md) · [API 退市日历](ecosystem/sunset-calendar.md)
- **1 篇网站跨学科延伸页**：[临床病理、神经脑机语音与科学工业声学](docs/extensions/clinical-neuro-scientific-acoustics.md)（索引见 [`docs/extensions/README.md`](docs/extensions/README.md)）

### 3. 五座零 GPU 工程实战营（`workshops/`，28 项冒烟测试）

| 实战营 | 目录入口 | 核心工程模块 | 关联章节与手册 |
| :--- | :--- | :--- | :--- |
| **营 1 · 全双工 Voice Agent + 异步 MCP** | [`workshops/01_voice_agent_duplex/`](workshops/01_voice_agent_duplex/) | 词级 `played_ms` 回滚、回环 MCP 查单、双处理器打断围栏与单时钟取证（6 项冒烟） | `Ch18`–`Ch21`、`HB-04`、`HB-07` |
| **营 2 · 编解码听诊、双语 MER 与四红线 CI** | [`workshops/02_codec_eval_and_redlines/`](workshops/02_codec_eval_and_redlines/) | 双边锁定文本归一化、四声基频与擦音探针、四红线与合规门禁（5 项冒烟） | `Ch08`、`Ch17`、`Ch31`、`HB-01`、`HB-06` |
| **营 3 · 双语清洗、防遗忘 SFT 与 Talker 回拼** | [`workshops/03_omni_sft_data_and_lora/`](workshops/03_omni_sft_data_and_lora/) | PCM16/SNR/LSH 清洗、纯 NumPy 文本回放对比与权重分片校验回拼（5 项冒烟） | `Ch23`–`Ch24`、`HB-03` |
| **营 4 · 流式压测、端侧回退、水印与急停** | [`workshops/04_streaming_edge_and_safety/`](workshops/04_streaming_edge_and_safety/) | 帧移 RTF/TTFA 与 KV 显存账本、RVQ 水印抗洗白、伪造定位与语音急停（6 项冒烟） | `Ch22`、`Ch28`、`Ch37`、`HB-04` |
| **营 5 · Thinker 打包隔离、六大 RLVR 与 SARSteer 红队** | [`workshops/05_thinker_rl_and_safety/`](workshops/05_thinker_rl_and_safety/) | `cu_seqlens` 块对角打包、六大 RLVR 优化器与 KL $k_3$、MGRD/DuplexPO、SARSteer 零空间转向与 `AR-01`–`AR-08` 门禁（6 项冒烟） | `Ch16`、`Ch24`–`Ch27`、`HB-03` |

```bash
.venv/bin/python scripts/omni_lab.py workshop list
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s workshops -v
```

### 4. 18 枚离线浏览器工具 HTML（14 枚活跃工具 + 4 枚融合重定向壳）

在线交互请访问 [`labs.html`](https://nanless.github.io/omni-language-model-tutorial/site/labs.html)，本地交互请先启动 `serve_site.py`，完整说明见 [`assets/readme/lab/README.md`](assets/readme/lab/README.md)。点击音频前请先调低音量。

- **6 个活跃综合实验室**：[Lab 1 压缩码率与失真](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html) · [Lab 2 多流排布与 3D TMRoPE](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab02_delay_pattern_tmrope.html) · [Lab 3 流匹配、扩散与 CFG](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab03_flow_matching_ode.html) · [Lab 4 全双工延迟、五架构显微镜与抢话](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html) · [Lab 5 音频 RLVR、MGRD 与 DuplexPO](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab05_grpo_diffro_alignment.html) · [Lab 6 异构量化、200 ms 预算与 3D 声场](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab06_quantization_vram_spatial.html)
- **8 枚活跃微仿真器**：[Sim-01 采样/STFT/梅尔/RoPE](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim01_math_sampling_stft_rope.html) · [Sim-04 CTC 与 RNN-T/TDT 格点](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim04_ctc_rnnt_lattice.html) · [Sim-09 数据混合与 DPO](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim09_data_mix_replay.html) · [Sim-12 WER/CER/MER Diff](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim12_wer_cer_mer_diff.html) · [Sim-13 音频水印与隐私](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim13_watermark_privacy.html) · [Sim-16 音画同步与急停](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim16_av_lipsync_estop.html) · [Sim-17 反讽推理与 AudioSAE](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim17_audio_reasoning_sarcasm.html) · [Sim-21 变长打包与 Mask 格式](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim21_token_packing_mask_formats.html)
- **4 枚融合重定向壳**：`sim02_frontend_mel_rf.html` → `sim01?tab=mel_rf`、`sim14_masked_diffusion_lm.html` → `lab03?tab=mdlm`、`sim18_duplex_timeline_microscope.html` → `lab04?tab=microscope`、`sim19_serving_rl_step_sandbox.html` → `lab06?tab=serving` / `lab05?tab=grpo`，保留全部查询参数，兼顾历史书签。

</details>

<details>
<summary><strong>展开目录树、全仓量化台账与维护者文档导航</strong></summary>

### 仓库目录树

```text
omni-language-model-tutorial/
├── chapters/ & chapters_en/          # 44 + 44 篇双语主文（Vol.0–Vol.7）
├── exercises/ & exercises_en/        # 38 + 38 册独立纯题解（420 CLI 题）+ capstones.md（16 CAP）
├── codes/
│   ├── kernels/                      # 40 套独立纯 NumPy v3 核（G01–G40）与 6 套扩展习题包
│   ├── omni_mini/                    # 6 站有状态端到端纯 NumPy 流水线（s01–s06）
│   ├── recipes/                      # 10 套单卡 A800 / 实机脚本（r01–r08 + eval_bench + live_mic）
│   ├── toys/                         # 18 套 < 120 行可听崩塌微玩具（toy01–toy18）
│   └── chapters/                     # 23 包 58 个既有 core/*.py、SOURCES.lock.json 与 HB-00–HB-07
├── workshops/                        # 5 座零 GPU 工程实战营（28 项冒烟：6+5+5+6+6）
├── ecosystem/                        # 4 + 4 篇 Layer-4 生态看板（报价/选型/退市日历）
├── docs/                             # 读者指南、维护者黑名单总账与 1 + 1 篇网站延伸页
├── figures/ & figures_en/            # 145 对双语 SVG + 169 对自绘 PNG + 87 张一手论文原图
├── assets/                           # 162 WAV + 120 Opus + 18 枚浏览器工具 + 20 组 Config + 21 标注标本
├── schema/                           # counts_ssot / datasets_benchmarks_ssot / exercise_registry_v3 等 SSOT
├── reports/                          # 严格 21 文件锁（13 份核心证据台账 + 8 份守恒基线 JSON）
├── dist/                             # PDF_MANIFEST.json（18 册正式 PDF/UA-1 经 Releases 按需验签下载）
└── scripts/                          # 构建、门禁、六大零幻觉守卫、download_pdfs.py 与 omni_lab.py
```

### 全仓实测资产台账（截至 2026-12-25，同源 `schema/counts_ssot.json`）

- **双语文档全集**：44 + 44 篇主文（`Vol.0` 4 篇 + `Vol.1`–`Vol.5` 34 篇必读主干 + `Vol.6` 3 篇选修 + `Vol.7` 3 篇附录）、38 + 38 册独立纯题解（420 道 CLI 题，另有 82 项归档兼容 CLI 规格）、16 + 16 道系统设计大题（`CAP-01`–`CAP-16`，分开计数）、8 + 8 篇 Layer-2 源码研究手册（`HB-00`–`HB-07`）、1 + 1 篇网站延伸页与 4 + 4 篇 Layer-4 生态看板。
- **视觉与音频**：145 对（290 张）双语 SVG（98 对教学示意图 + 47 对原生双语架构图 `svg_arch_*.svg`；架构图鉴收录 59 件展品 / 12 大赛道）、169 对双语自绘编号 PNG（配 99 份定量 JSON 报告）、87 张一手论文原图（54 张 Tier-1 + 33 张 Tier-2）、162 段随仓 WAV（18 段母源 + 9 段 LibriVox + 112 段章节对照 + 23 段 Audio Pack v2，配 `assets/audio/audio_peaks.json`）与 120 段真实基准 Opus 真声库（`assets/audio/real_bench/`，20 共享增益组，配 `MANIFEST_REAL.json` 与 `audio_peaks_opus.json`）。
- **代码、验证与标本**：40 套独立纯 NumPy v3 核（`G01`–`G40`）+ 23 包 58 个既有 `core/*.py` 零修改兼容、6 站 `codes/omni_mini/`、10 套 `codes/recipes/`、18 套 `< 120` 行微玩具（`toy01`–`toy18`）、5 座零 GPU 实战营（28 项冒烟测试：`6+5+5+6+6`）、926 项非循环数值校验 + 40 核 155 项迁移探针 + 1,082 项单元测试、18 枚离线浏览器 HTML（14 枚活跃工具 + 4 枚重定向壳）、`scripts/omni_lab.py` 8 顶层子命令（`list / labs / run / audio / doctor / toy / check / workshop`）、20 组（25 文件）HF Config 标本（[`assets/configs/specimens/CONFIGS_MANIFEST.json`](assets/configs/specimens/CONFIGS_MANIFEST.json)）与 21 类标注标本 `SPEC-01`–`SPEC-21`（[`assets/annotations/specimens/SPECIMENS_MANIFEST.json`](assets/annotations/specimens/SPECIMENS_MANIFEST.json)）。
- **上游锁表与治理红线**：278 个 SHA 锁定开源仓库（210 默认启用 / 68 隔离）、269 项有效语料与基准（144 语料 + 125 有效基准 + `B46` 撤稿墓碑）、898 条核验 arXiv 白名单、7 项全球音频 AI 法规、27 条 API 生命周期公告、29 条四层许可审计（`L01`–`L29`）、`reports/` 严格 21 文件锁、六大零幻觉守卫（`N-01`–`N-06`）与 3 档 CI Profile（`zh-dev` / `ci-headless` / `full-release`）。
- **九卷精装 PDF/UA-1 分发**：18 册正式 PDF/UA-1（`v3.0.0` 实测总量 `3,829 页 / 178.03 MiB`：9 卷中 `1,839 页 / 96.72 MiB` + 9 卷英 `1,990 页 / 81.31 MiB`）经 GitHub Releases 分发，逐卷页数、体积与 SHA-256 统一见 [`dist/PDF_MANIFEST.json`](dist/PDF_MANIFEST.json)，配合 `scripts/download_pdfs.py` 按需校验下载。

### 工程文档与核心索引

- **读者与评审指南**：[`docs/README.md`](docs/README.md) · [`docs/learning-path.md`](docs/learning-path.md) · [`docs/glossary.md`](docs/glossary.md) · [`docs/evidence-review.md`](docs/evidence-review.md) · [`docs/audio-listening.md`](docs/audio-listening.md) · [`docs/replay-duplex.md`](docs/replay-duplex.md) · [`docs/maintainers/denylist-and-governance.md`](docs/maintainers/denylist-and-governance.md)
- **源码核、SSOT 与快照**：[`codes/chapters/README.md`](codes/chapters/README.md) · [`codes/kernels/README.md`](codes/kernels/README.md) · [`codes/recipes/README.md`](codes/recipes/README.md) · [`codes/chapters/ch00/SOURCES.lock.json`](codes/chapters/ch00/SOURCES.lock.json) · [`schema/counts_ssot.json`](schema/counts_ssot.json) · [`reports/snapshots/2026-12.json`](reports/snapshots/2026-12.json)
- **构建、门禁与协作者规范**：[`scripts/README.md`](scripts/README.md) · [`scripts/book_manifest.json`](scripts/book_manifest.json) · [`AGENTS.md`](AGENTS.md)

</details>

<details>
<summary><strong>展开许可协议、参与贡献与引用信息</strong></summary>

- **双重许可**：本仓库原创代码、脚本、微玩具与实战营测试采用 [MIT 许可证](LICENSE)；原创教材正文、研究手册与教学插图采用 [CC BY-NC-SA 4.0 许可证](LICENSE-DOCS)。第三方组件（含本地离线 MathJax）、随仓真声母源与上游代码严格保留各自原始许可，详见 [`THIRD_PARTY.md`](THIRD_PARTY.md)、[`codes/chapters/ch00/THIRD_PARTY.md`](codes/chapters/ch00/THIRD_PARTY.md) 与 [`codes/chapters/ch00/COVERAGE.md`](codes/chapters/ch00/COVERAGE.md)。
- **协作与引用**：[参与贡献（`CONTRIBUTING.md`）](CONTRIBUTING.md) · [学术引用（`CITATION.cff`）](CITATION.cff) · [安全策略（`SECURITY.md`）](SECURITY.md) · [行为准则（`CODE_OF_CONDUCT.md`）](CODE_OF_CONDUCT.md)

</details>
