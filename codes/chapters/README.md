# 教学代码、339 道练习与 112 段音频实验总索引（按章检索）

🌐 **简体中文** ｜ [English](README_EN.md)

**[← 返回项目主页](../../README.md)** · **[全书 25 篇导读目录](../../chapters/00_overview.md)** · **[算法覆盖表 COVERAGE.md](ch00/COVERAGE.md)** · **[第三方许可 THIRD_PARTY.md](ch00/THIRD_PARTY.md)** · **[8 篇 Layer-2 源码手册](ch00/research/README.md)** · **[247 仓上游参考索引](ch00/upstream/README.md)**

本目录汇总全书 Layer-1 零 GPU 实验台的唯一真实实现，配套 **25 篇双语主文档**（含独立代码与音频套件的 [第 10a 章](../../chapters/10a_data-engineering-and-multimodal-pretraining.md)），覆盖 **23 套实验套件**——由 `1` 个 `ch00` 练习脚本、`19` 个章级实验脚本（含 `ch10a`）与 `3` 个附录验证器构成——另附入门前哨、**36 个纯 NumPy 算法内核**（各章 `core/*.py`）、**339 道稳定编号可运行练习**（`E00-01`～`E20-12` 含 `E10a-01`～`E10a-08`，另附附录 C 6 组关卡 3 定理核验）、**18 套音频生成器共 112 段确定性 WAV** 与 **91 份分图数值核验 JSON 报告**（配套 **158 张双语插图**）。

同一算法核仅在首次讲授的章节实现一次，后续章节直接导入复用；共享目录 [`ch00/`](ch00/) 同时维护 [`cli_runner.py`](ch00/cli_runner.py) 统一 CLI 框架、[`io_contracts.py`](ch00/io_contracts.py) 文件契约、[`quickstart_demo.py`](ch00/quickstart_demo.py) 入门前哨程序、**247 仓 100% 锁定上游锁表**（9 大领域、5 级许可含 `strong_copyleft`）与 **8 篇 Layer-2 源码与实战手册**（`HB-00`–`HB-07`）。重型多卡 GPU 配方均清晰隔离至 [`ch00/research/`](ch00/research/README.md)，本目录下全部脚本均可在主 `.venv` 中离线零 GPU 运行。

## 全书 23 套实验套件按章总索引

下表按章节顺序列出全部 **23 套实验套件**（`ch00`–`ch18` 含 `ch10a` 与 `appendix_a`–`appendix_c`）的章节正文、纯 NumPy 内核（其中 `ch13`–`ch18` 6 个门面模块拆分为 20 个 `<= 550` 行聚焦子模块）、练习范围、音频套组、分图 JSON 报告及在仓库根目录执行的完整 `-m` 命令：

| 实验套件与正文 | 纯 NumPy 算法核（`core/*.py`，共 36 个） | 练习范围与题数（共 339 题） | 音频套组（18 套 / 112 WAV） | 分图 JSON 报告（共 91 份） | 精确运行命令（仓库根目录执行） |
|---|---|---|---|---|---|
| [`ch00`](ch00/) · [第 0 章](../../chapters/00_math-foundations.md) | `math_foundations.py`（1） | `E00-01`～`E00-16`（16） | [4 WAV](ch00/audio/MANIFEST.json) | 6 份（`figure00`～`05`） | `.venv/bin/python -m codes.chapters.ch00.chapter00_exercises` |
| [`ch01`](ch01/) · [第 1 章](../../chapters/01_problem-definition.md) | `rate_mismatch.py`（1） | `E01-01`～`E01-12`（12） | — | 3 份（`figure06`～`08`） | `.venv/bin/python -m codes.chapters.ch01.chapter01_experiments` |
| [`ch02`](ch02/) · [第 2 章](../../chapters/02_acoustic-frontends-ssl.md) | `stft_mel.py`、`receptive_field.py`、`ssl_kmeans_projector.py`（3） | `E02-01`～`E02-16`（16） | [6 WAV](ch02/audio/MANIFEST.json) | 5 份（`figure09`～`13`） | `.venv/bin/python -m codes.chapters.ch02.chapter02_experiments` |
| [`ch03`](ch03/) · [第 3 章](../../chapters/03_neural-codecs-tokenizers.md) | `vq_rvq_fsq.py`、`vocoder_gan_flow.py`（2） | `E03-01`～`E03-18`（18） | [8 WAV](ch03/audio/MANIFEST.json) | 6 份（`figure14`～`19`） | `.venv/bin/python -m codes.chapters.ch03.chapter03_experiments` |
| [`ch04`](ch04/) · [第 4 章](../../chapters/04_multistream-omni-architectures.md) | `delay_pattern.py`、`rope_tmrope.py`、`attention_kv_cache.py`（3） | `E04-01`～`E04-18`（18） | [2 WAV](ch04/audio/MANIFEST.json) | 5 份（`figure20`～`24`） | `.venv/bin/python -m codes.chapters.ch04.chapter04_experiments` |
| [`ch05`](ch05/) · [第 5 章](../../chapters/05_asr-translation-speaker.md) | `ctc_rnnt_beam.py`、`s2st_waitk_diarize.py`（2） | `E05-01`～`E05-18`（18） | [6 WAV](ch05/audio/MANIFEST.json) | 5 份（`figure25`～`29`） | `.venv/bin/python -m codes.chapters.ch05.chapter05_experiments` |
| [`ch06`](ch06/) · [第 6 章](../../chapters/06_tts-speech-generation.md) | `tts_align_prosody.py`、`tts_flow_g2p.py`（2） | `E06-01`～`E06-18`（18） | [6 WAV](ch06/audio/MANIFEST.json) | 5 份（`figure30`～`34`） | `.venv/bin/python -m codes.chapters.ch06.chapter06_experiments` |
| [`ch07`](ch07/) · [第 7 章](../../chapters/07_audio-understanding-reasoning.md) | `clap_infonce_ser.py`、`interp_probing_patching.py`（2） | `E07-01`～`E07-16`（16） | [6 WAV](ch07/audio/MANIFEST.json) | 5 份（`figure35`～`39`） | `.venv/bin/python -m codes.chapters.ch07.chapter07_experiments` |
| [`ch08`](ch08/) · [第 8 章](../../chapters/08_music-sfx-av-generation.md) | `flow_matching_dit.py`、`av_sync_sam_audio.py`（2） | `E08-01`～`E08-16`（16） | [6 WAV](ch08/audio/MANIFEST.json) | 5 份（`figure40`～`44`） | `.venv/bin/python -m codes.chapters.ch08.chapter08_experiments` |
| [`ch09`](ch09/) · [第 9 章](../../chapters/09_full-duplex-dialogue.md) | `duplex_state_machine.py`、`vad_eot_hangover.py`（2） | `E09-01`～`E09-18`（18） | [10 WAV](ch09/audio/MANIFEST.json) | 5 份（`figure45`～`49`） | `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments` |
| [`ch10`](ch10/) · [第 10 章](../../chapters/10_voice-agent-engineering.md) | `latency_simulator.py`、`turn_rollback_memory.py`（2） | `E10-01`～`E10-18`（18） | [6 WAV](ch10/audio/MANIFEST.json) | 4 份（`figure50`～`53`） | `.venv/bin/python -m codes.chapters.ch10.chapter10_experiments` |
| [`ch10a`](ch10a/) · [第 10a 章](../../chapters/10a_data-engineering-and-multimodal-pretraining.md) | `data_pretraining.py`（1） | `E10a-01`～`E10a-08`（8） | [4 WAV](ch10a/audio/MANIFEST.json) | 2 份（`figure54`～`55`，归档于 `ch11/reports/`） | `.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments` |
| [`ch11`](ch11/) · [第 11 章](../../chapters/11_sft-preference-and-audio-rl.md) | `data_curriculum_mixer.py`、`grpo_dpo_diffro_toy.py`（2） | `E11-01`～`E11-18`（18） | [4 WAV](ch11/audio/MANIFEST.json) | 4 份（`figure56`、`57`、`57b`、`58`） | `.venv/bin/python -m codes.chapters.ch11.chapter11_experiments` |
| [`ch12`](ch12/) · [第 12 章](../../chapters/12_streaming-serving-edge.md) | `kv_cache_vram.py`、`hetero_quantization.py`、`consistency_pruning_toy.py`（3） | `E12-01`～`E12-18`（18） | [8 WAV](ch12/audio/MANIFEST.json) | 6 份（`figure59`～`64`） | `.venv/bin/python -m codes.chapters.ch12.chapter12_experiments` |
| [`ch13`](ch13/) · [第 13 章](../../chapters/13_evaluation-benchmarks-selection.md) | `wer_normalizer_traps.py`（1） | `E13-01`～`E13-16`（16） | — | 4 份（`figure65`～`68`） | `.venv/bin/python -m codes.chapters.ch13.chapter13_experiments` |
| [`ch14`](ch14/) · [第 14 章](../../chapters/14_spatial-array-enhancement-bridge.md) | `spatial_foa_bridge.py`（1） | `E14-01`～`E14-14`（14） | [8 WAV](ch14/audio/MANIFEST.json) | 3 份（`figure69`～`71`） | `.venv/bin/python -m codes.chapters.ch14.chapter14_experiments` |
| [`ch15`](ch15/) · [第 15 章](../../chapters/15_continuous-and-diffusion-audio-lm.md) | `discrete_diffusion_toy.py`（1） | `E15-01`～`E15-14`（14） | [6 WAV](ch15/audio/MANIFEST.json) | 3 份（`figure72`～`74`） | `.venv/bin/python -m codes.chapters.ch15.chapter15_experiments` |
| [`ch16`](ch16/) · [第 16 章](../../chapters/16_safety-watermarking-privacy.md) | `watermark_forgery_toy.py`（1） | `E16-01`～`E16-14`（14） | [8 WAV](ch16/audio/MANIFEST.json) | 3 份（`figure75`～`77`） | `.venv/bin/python -m codes.chapters.ch16.chapter16_experiments` |
| [`ch17`](ch17/) · [第 17 章](../../chapters/17_embodied-av-avatars-gui-agents.md) | `multiclock_avatar_vla.py`（1） | `E17-01`～`E17-12`（12） | [4 WAV](ch17/audio/MANIFEST.json) | 2 份（`figure78`～`79`） | `.venv/bin/python -m codes.chapters.ch17.chapter17_experiments` |
| [`ch18`](ch18/) · [第 18 章](../../chapters/18_multilingual-clinical-bioacoustics.md) | `tonal_clinical_bio_toy.py`（1） | `E18-01`～`E18-14`（14） | [10 WAV](ch18/audio/MANIFEST.json) | 5 份（`figure80`、`80b`、`81`、`82`、`82b`） | `.venv/bin/python -m codes.chapters.ch18.chapter18_experiments` |
| [`appendix_a`](appendix_a/) · [附录 A](../../chapters/19_appendix-symbols-math.md) | `numerical_traps.py`（1） | `E19-01`～`E19-15`（15） | — | 1 份（`figure83`） | `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a` |
| [`appendix_b`](appendix_b/) · [附录 B](../../chapters/20_appendix-guide.md) | `cascade_triage.py`（1） | `E20-01`～`E20-12`（12） | — | 1 份（`figure84`） | `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b` |
| [`appendix_c`](appendix_c/) · [附录 C](../../chapters/21_appendix-advanced-math.md) | 自包含高精度验证器（0） | 6 组关卡 3 定理核验 | — | 3 份（`figure85`～`87`） | `.venv/bin/python -m codes.chapters.appendix_c.verify_gate3` |
| **全书合计（23 套）** | **36 个 `core/*.py`** | **339 题 + 6 组定理** | **18 套 / 112 WAV** | **91 份 JSON** | **1 基础 + 19 章级 + 3 附录入口** |

此外，[15 分钟入门前哨](../../chapters/00a_quickstart.md) 对应独立入口 `.venv/bin/python -m codes.chapters.ch00.quickstart_demo`，用 4 步串联 16 kHz 元音共振峰合成、100 Hz 对数梅尔谱、25 Hz RVQ 与 1150 ms 级联对比 320 ms 原生全双工延迟；91 份分图 JSON 报告分别由 [`scripts/make_quant_part1.py`](../../scripts/make_quant_part1.py)（`figure00`～`figure44`）与 [`scripts/make_quant_part2.py`](../../scripts/make_quant_part2.py)（`figure45`～`figure87` 含 `57b`/`80b`/`82b`）同步写出。

> **关键规格备注（`NeuCodec [4]*8` 与 Track B 扩展）**：`ch03` 的 `E03-09` 严格按一手核验规格以 **8D FSQ `[4]*8`**（$4^8 = 65{,}536$，$50\ \mathrm{Hz} = 800\ \mathrm{bps}$）建模 `NeuCodec`，作为 Apache-2.0 洁净商用替代方案；`ch18` 的声调基频实验与 [第 18 章 §18.1](../../chapters/18_multilingual-clinical-bioacoustics.md#sec-18-1) 并列为 Track B 核心扩展（联动 [第 5 章 §5.3](../../chapters/05_asr-translation-speaker.md#sec-5-3)）。

## 统一 CLI 快速上手与全量零 GPU 核验

在仓库根目录安装 [`requirements.txt`](../../requirements.txt) 后，除全量运行整章实验外，可使用共享运行器 [`ch00/cli_runner.py`](ch00/cli_runner.py) 的统一参数按题号或难度分级精确定位并打印中间步骤（`--tier 1|2|3|4` 依次对应 `T1 热身`、`T2 推导`、`T3 实验`、`T4 系统`），以及使用音频生成器的 `--guide` 盲听导览模式：

```bash
# 1. 入门演示、单章整跑与附录 C 定理核验
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m codes.chapters.appendix_c.verify_gate3

# 2. 统一 CLI 单题 / 分级 / 步进追踪 / JSON / 双语输出（以 ch10a 为例）
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --list
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --exercise E10a-01 --trace
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --tier 1 --trace
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --exercise E10a-03 --json
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --list --lang en

# 3. 音频盲听导览模式（--guide）与全仓单元测试 / 便携 CI 门禁
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --guide
.venv/bin/python -m codes.chapters.ch10a.examples.generate_ch10a_audio --guide
.venv/bin/python -m codes.chapters.ch11.examples.generate_ch11_audio --guide
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/run_portable_ci.py
```

上述命令全部在 CPU 上离线运行，不会改写磁盘上的音频、插图或报告文件。Windows PowerShell 用户先设置 `$env:PYTHONUTF8 = "1"`，再将 `.venv/bin/python` 替换为 `.\.venv\Scripts\python.exe`。

<a id="audio-inventory"></a>

## 18 套确定性音频资产（112 段 WAV）、`--guide` 盲听与 `--check` 只读契约

全书发布级合成音频共 **18 套、112 段 WAV**（新增 `ch04` 2 段、`ch10a` 4 段、`ch11` 4 段），分别由各章 `examples/generate_chXX_audio.py` 生成。所有生成器均遵循五项声学与文件安全约定：同对比组共享显式导出增益（不做逐文件峰值归一化）、双精度 `float64` 向偶舍入至 PCM16 保证跨平台逐字节一致、网页端禁止自动播放并附音量提示、通过 [`ch00/io_contracts.py`](ch00/io_contracts.py) 强制校验目录成员与严格 JSON，以及全部 **18/18** 套生成器均同时支持零写入 `--check` 只读重放校验与 `--guide` 三步盲听导览卡片输出。

| 音频目录与清单 | WAV 数 | 只读 `--check` 与盲听 `--guide` 命令（前缀 `.venv/bin/python -m`） | 核心听觉对照与失效边界 |
|---|---:|---|---|
| [`ch00/audio`](ch00/audio/MANIFEST.json) | 4 | `codes.chapters.ch00.examples.generate_ch00_audio --check` / `--guide` | 16 kHz 扫频 vs 4 kHz 混叠折返；16-bit vs 4-bit 均匀 PCM 量化底噪 |
| [`ch02/audio`](ch02/audio/MANIFEST.json) | 6 | `codes.chapters.ch02.examples.generate_ch02_audio --check` / `--guide` | 干净元音、STFT COLA 重建、40-bin vs 8-bin Mel 逆重建与 50/12.5 Hz 压缩 |
| [`ch03/audio`](ch03/audio/MANIFEST.json) | 8 | `codes.chapters.ch03.examples.generate_ch03_audio --check` / `--guide` | RVQ `Q=1/2/4` 码率渐进、FSQ 3 级 vs 8 级网格、硬切块爆音 vs OLA 平滑 |
| [`ch04/audio`](ch04/audio/MANIFEST.json) | 2 | `codes.chapters.ch04.examples.generate_ch04_audio --check` / `--guide` | 四音节 `q=1` 与 `q=2..8` 0 ms 对齐 vs +80 ms（1 帧）错位幽灵双回声涂抹 |
| [`ch05/audio`](ch05/audio/MANIFEST.json) | 6 | `codes.chapters.ch05.examples.generate_ch05_audio --check` / `--guide` | 干净语音、5 dB 低信噪比、静音幻觉诱发段、双说话人参考与双讲重叠 |
| [`ch06/audio`](ch06/audio/MANIFEST.json) | 6 | `codes.chapters.ch06.examples.generate_ch06_audio --check` / `--guide` | 中性/兴奋/低沉韵律对照；CFG `w=1/3/8` 欠引导、均衡与共振峰过冲削波 |
| [`ch07/audio`](ch07/audio/MANIFEST.json) | 6 | `codes.chapters.ch07.examples.generate_ch07_audio --check` / `--guide` | 兴奋/平静/迟疑副语言情绪、复合声学场景与 `A→B` / `B→A` 时序反转 |
| [`ch08/audio`](ch08/audio/MANIFEST.json) | 6 | `codes.chapters.ch08.examples.generate_ch08_audio --check` / `--guide` | 和弦目标轨、打击乐残差轨、混合与 SAM Audio 分离；音画同步 vs 120 ms 失步 |
| [`ch09/audio`](ch09/audio/MANIFEST.json) | 10 | `codes.chapters.ch09.examples.generate_ch09_audio --check` / `--guide` | 200 ms vs 1200 ms 接话、回馈词续说 vs 误打断、真打断退让、回声自打断与 440 Hz Prefill |
| [`ch10/audio`](ch10/audio/MANIFEST.json) | 6 | `codes.chapters.ch10.examples.generate_ch10_audio --check` / `--guide` | 16 kHz 原声、5% 丢包零填充 vs 线性 PLC、蓝牙 HFP 8 kHz、PSTN 3.4 kHz 与回声泄漏 |
| [`ch10a/audio`](ch10a/audio/MANIFEST.json) | 4 | `codes.chapters.ch10a.examples.generate_ch10a_audio --check` / `--guide` | 野外 2.88 dB 带噪削波 vs Emilia 46.9 dB 清洗；Gen-0 自然语调 vs Gen-8 递归平调塌缩 |
| [`ch11/audio`](ch11/audio/MANIFEST.json) | 4 | `codes.chapters.ch11.examples.generate_ch11_audio --check` / `--guide` | WER reward hacking 机械慢速平调 vs KL 韵律护栏；GRPO 高温抖动毛刺 vs GSPO 平滑对齐 |
| [`ch12/audio`](ch12/audio/MANIFEST.json) | 8 | `codes.chapters.ch12.examples.generate_ch12_audio --check` / `--guide` | FP32 参考、混合精度 vs 全 INT4 声码器蜂鸣、W4A8/W4A4 擦音与 2 步 MeanFlow |
| [`ch14/audio`](ch14/audio/MANIFEST.json) | 8 | `codes.chapters.ch14.examples.generate_ch14_audio --check` / `--guide` | 带噪混响、激进降噪音乐噪声、观测叠加、FOA 双耳 $\pm 45^\circ$ vs 单声道坍缩与 2/12 ms 梳状滤波 |
| [`ch15/audio`](ch15/audio/MANIFEST.json) | 6 | `codes.chapters.ch15.examples.generate_ch15_audio --check` / `--guide` | 参考短语、低码率离散蜂鸣、无/有 $\sigma$-VAE 连续漂移对比与 2/8 步离散扩散 |
| [`ch16/audio`](ch16/audio/MANIFEST.json) | 8 | `codes.chapters.ch16.examples.generate_ch16_audio --check` / `--guide` | 真实参考、局部拼接篡改、高频对抗与提示注入、波形 vs 潜空间水印与声纹匿名 |
| [`ch17/audio`](ch17/audio/MANIFEST.json) | 4 | `codes.chapters.ch17.examples.generate_ch17_audio --check` / `--guide` | 数字人口型同步 vs 120 ms 滞后、机械臂接触撞击声与车间噪声下 VoiceGuard 急停 |
| [`ch18/audio`](ch18/audio/MANIFEST.json) | 10 | `codes.chapters.ch18.examples.generate_ch18_audio --check` / `--guide` | 普通话四声低码率坍塌、口吃与构音障碍、干咳/哮鸣、鸟鸣混叠与轴承 BPFO 故障 |

除上述 112 段确定性合成音频外，[`ch00/THIRD_PARTY.md`](ch00/THIRD_PARTY.md) 与 [手册 05](ch00/research/05_exercises_audio_and_labs.md) 还定义了 16 段 CC0 / CC-BY-4.0 真实短语音锚点的六字段溯源准入规范（规范已锁定，待后续按流程入库）；另配 6 个免安装双语浏览器互动实验室，详见 [`assets/readme/lab/README.md`](../../assets/readme/lab/README.md)（其中 Lab 5 分为 4 个聚焦标签页，Lab 6 分为 `6A / 6B` 2 个聚焦标签页），可在浏览器端直接试听并触发关键失效反例。

> **试听安全提示**：试听前请先调低设备音量并关闭系统自动响度均衡；多声道或双耳样本（如 `ch09`、`ch14`）建议佩戴耳机核对左右声像，避免播放器自动混缩为单声道。

## Layer-2 研究手册、247 仓上游索引与双重许可

- **8 篇 Layer-2 源码与实战手册（`HB-00`–`HB-07`）**：[`ch00/research/README.md`](ch00/research/README.md)——含 [HB-05 339 道练习与 112 段音频指南](ch00/research/05_exercises_audio_and_labs.md)、[HB-06 88 语料 / 88 基准 / 17 闭源系统 / 定量矩阵与 `L01–L25` 许可审计](ch00/research/06_benchmarks_errata_and_licenses.md)，以及 [HB-07 端到端全双工 Voice Agent 与全模态微调实战](ch00/research/07_capstone_voice_agent_and_omni_sft.md)。
- **算法覆盖矩阵与第三方许可边界**：[`ch00/COVERAGE.md`](ch00/COVERAGE.md) · [`ch00/THIRD_PARTY.md`](ch00/THIRD_PARTY.md)。
- **247 仓上游锁表（9 大领域、5 级许可）与本地隔离说明**：[`ch00/SOURCES.lock.json`](ch00/SOURCES.lock.json) · [`ch00/upstream/README.md`](ch00/upstream/README.md)——247 仓 100% 锁定实测 40 位提交摘要（覆盖 Cat 1–Cat 9）；默认可拉取 **185 仓**（`permissive` 181 + `weak_copyleft` 4），**62 仓**须显式授权，含 **`strong_copyleft`** 层（2 仓 GPL/AGPL-3.0：`seed-vc`、`unsloth`，传 `--allow-copyleft`）与 `non_commercial_research` 层（60 仓，传 `--allow-non-commercial`）。
- **插图（158 张）、站点（33 页/站）与 PDF 构建工具链**：[`scripts/README.md`](../../scripts/README.md) · [`reports/snapshots/2026-12.json`](../../reports/snapshots/2026-12.json)。

**双重许可**：本目录原创数值核、实验脚本与测试采用 **MIT 许可证**（[`LICENSE`](../../LICENSE)）；教材正文、研究手册与教学插图采用 **CC BY-NC-SA 4.0 许可证**（[`LICENSE-DOCS`](../../LICENSE-DOCS)）。所有第三方上游仓库、权重与公开语料均保留其原始许可，不经由本仓库重新许可。
