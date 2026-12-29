# 教学代码、23 套向后兼容物理包与 112 段音频实验总索引

🌐 **简体中文** ｜ [English](README_EN.md)

**[← 返回项目主页](../../README.md)** · **[全书 44 篇导读目录](../../chapters/00_overview.md)** · **[38 册独立题解](../../exercises/README.md)** · **[16 道系统大题](../../exercises/capstones.md)** · **[40 套 v3 独立核](../kernels/README.md)** · **[6 站 Omni-Mini](../omni_mini/README.md)** · **[10 套单卡配方](../recipes/README.md)** · **[18 套微玩具](../toys/README.md)** · **[5 营实战营](../../workshops/README.md)** · **[算法覆盖表](ch00/COVERAGE.md)** · **[8 篇源码手册](ch00/research/README.md)** · **[278 仓上游索引](ch00/upstream/README.md)**

本目录保留全书 **23 个零修改向后兼容物理包（58 个 `core/*.py` 模块）**，统一通过 [`ch00/cli_runner.py`](ch00/cli_runner.py) 提供 338 个经典注册键（涵盖 256 道现役 v3 映射题与 82 项归档兼容 CLI 规格；[`review_exercises.py`](../../scripts/review_exercises.py) 同步核验全书 420 道现役 CLI 题与 82 项归档扩展，总计 502 项注册规格及 506 条独立数值用例）。v3.0 新增的细粒度算法核、端到端串联流水线与硬件配方均做物理隔离，分别维护于：

- **[`codes/kernels/`](../kernels/README.md)**：40 套模块化纯 NumPy v3 教学内核（`g01`–`g40`）与 6 套极速扩展题包（`vol1..6_v3_exercises.py`，共 164 道新题），与本目录 23 套既有物理包零耦合；
- **[`codes/omni_mini/`](../omni_mini/README.md)**：6 站有状态纯 NumPy 端到端全模态语音流水线（`s01`–`s06`），串联 `omni_lab.py workshop journey`；
- **[`codes/recipes/`](../recipes/README.md)**：10 套面向单卡 A800（`sm_80`）与实机麦克风的工程配方（`r01`–`r08` + `eval_bench.py` + `live_mic_100loc.py`），全部原生支持纯 CPU `--mode dry-run`。

此外，[`ch00/handbook_inputs.py`](ch00/handbook_inputs.py) 提供面向 `HB-01` 的可选 Torch 音频适配器，[`ch00/real_audio_loader.py`](ch00/real_audio_loader.py) 提供 18 段真实母源 WAV（`assets/audio/real_voice/downloaded/`）的确定性重采样、RMS 归一化与 SHA-256 溯源加载器，顶层 [`audio_inputs.py`](audio_inputs.py) 提供音频输入溯源扫描与保增益 20 ms 边缘淡入淡出助手。

## 23 套兼容物理包与 v3.0 章节映射表

下表按物理包目录索引全部 **58 个 `core/*.py` 模块**、v3.0 对应正文章节、底层 CLI 主键范围、配套 WAV 与分图 JSON 报告数。推荐使用 [`scripts/omni_lab.py`](../../scripts/omni_lab.py) 直接按 v3.0 现行章号与题号（`E01-01`～`E38-06`）路由，无需手动记忆底层包名。

| 兼容物理包 | v3.0 对应章节 | 核心源文件（58 个 `core/*.py`） | 底层 CLI 键（v3 现役/归档） | WAV | 分图报告 | 运行命令 |
|---|---|---|---|---:|---:|---|
| [ch00](ch00/) | [第 2 章 · 数字音频与经典特征](../../chapters/02_audio-io-physics-classical-features.md)（另含 [00b 声音物理](../../chapters/00b_sound-io-and-spectrograms.md)、Ch05/Ch08） | [math_foundations](ch00/core/math_foundations.py) | `E00-01`–`E00-08`（7 现役 / 1 归档） | [4](ch00/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch00.chapter00_exercises` |
| [ch01](ch01/) | [第 1 章 · 问题定义与六类范式](../../chapters/01_problem-definition.md)（另含 [第 11 章](../../chapters/11_paralinguistics-emotion-asa.md)） | [rate_mismatch](ch01/core/rate_mismatch.py) | `E01-01`–`E01-12`（12 现役） | — | 3 | `.venv/bin/python -m codes.chapters.ch01.chapter01_experiments` |
| [ch02](ch02/) | [第 3 章 · 前端门控](../../chapters/03_front-end-enhancement-aec-kws-vad.md)、[第 4 章 · 连续编码器](../../chapters/04_continuous-audio-encoders-alignment.md)、[第 5 章 · 八类 SSL](../../chapters/05_self-supervised-speech-audio-ssl.md)（另含 Ch02） | [receptive_field](ch02/core/receptive_field.py), [ssl_kmeans_projector](ch02/core/ssl_kmeans_projector.py), [stft_mel](ch02/core/stft_mel.py) | `E02-01`–`E02-16`（16 现役） | [6](ch02/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch02.chapter02_experiments` |
| [ch03](ch03/) | [第 17 章 · 可插拔流式语音输出与神经编解码](../../chapters/17_pluggable-speech-output-codecs.md) | [tonal_pitch_collapse](ch03/core/tonal_pitch_collapse.py), [vocoder_gan_flow](ch03/core/vocoder_gan_flow.py), [vq_rvq_fsq](ch03/core/vq_rvq_fsq.py) | `E03-01`–`E03-20`（10 现役 / 10 归档） | [8](ch03/audio/MANIFEST.json) | 7 | `.venv/bin/python -m codes.chapters.ch03.chapter03_experiments` |
| [ch04](ch04/) | [第 12 章 · 全模态底层与 TMRoPE/DeltaNet](../../chapters/12_omni-backbone-tmrope-deltanet.md)、[第 13 章](../../chapters/13_omni-thinker-architectures-part1.md)、[第 14 章](../../chapters/14_omni-thinker-architectures-part2.md) | [attention_kv_cache](ch04/core/attention_kv_cache.py), [delay_pattern](ch04/core/delay_pattern.py), [rope_tmrope](ch04/core/rope_tmrope.py) | `E06-01`–`E06-18`（兼容 `E04-*`，18 现役） | [2](ch04/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch04.chapter04_experiments` |
| [ch05](ch05/) | [第 6 章 · 流式 ASR](../../chapters/06_streaming-asr-core-algorithms.md)、[第 7 章 · 旗舰 ASR](../../chapters/07_flagship-asr-architectures.md)、[第 8 章 · 对齐与同传](../../chapters/08_asr-engineering-alignment-and-st.md)、[第 9 章 · 说话人与分离](../../chapters/09_speaker-diarization-tse-avsr.md) | [codeswitch_lal](ch05/core/codeswitch_lal.py), [ctc_rnnt_beam](ch05/core/ctc_rnnt_beam.py), [s2st_waitk_diarize](ch05/core/s2st_waitk_diarize.py) | `E04-01`–`E04-20`（兼容 `E05-*`，20 现役） | [6](ch05/audio/MANIFEST.json) | 6 | `.venv/bin/python -m codes.chapters.ch05.chapter05_experiments` |
| [ch06](ch06/) | [第 35 章 · 选修专论：现代声学生成与流匹配](../../chapters/35_elective-modern-acoustic-generation.md) | [tts_align_prosody](ch06/core/tts_align_prosody.py), [tts_flow_g2p](ch06/core/tts_flow_g2p.py) | `E05-01`–`E05-18`（兼容 `E06-*`，6 现役 / 12 归档） | [6](ch06/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch06.chapter06_experiments` |
| [ch07](ch07/) | [第 10 章 · 通用声景与音乐](../../chapters/10_general-audio-sed-music-lalm.md)、[第 11 章 · 副语言与情感](../../chapters/11_paralinguistics-emotion-asa.md)、[第 15 章 · 声学推理](../../chapters/15_acoustic-reasoning-long-memory.md)、[第 16 章 · 可解释性](../../chapters/16_mechanistic-interp-audiosae-steer.md) | [clap_infonce_ser](ch07/core/clap_infonce_ser.py), [interp_probing_patching](ch07/core/interp_probing_patching.py) | `E07-01`–`E07-16`（16 现役） | [6](ch07/audio/MANIFEST.json) | 6 | `.venv/bin/python -m codes.chapters.ch07.chapter07_experiments` |
| [ch08](ch08/) | [第 36 章 · 选修扩展 Ⅱ：音效、音乐、音画与分离](../../chapters/36_elective-music-sfx-av-separation.md) | [av_sync_sam_audio](ch08/core/av_sync_sam_audio.py), [flow_matching_dit](ch08/core/flow_matching_dit.py) | `E08-01`–`E08-16`（11 现役 / 5 归档） | [6](ch08/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch08.chapter08_experiments` |
| [ch09](ch09/) | [第 23 章 · 双轨音频数据清洗与全模态预训练](../../chapters/23_data-pipelines-omni-pretraining.md) | [data_pretraining](ch09/core/data_pretraining.py) | `E11-01`–`E11-12`（兼容 `E09-*`，8 现役 / 4 归档） | [4](ch09/audio/MANIFEST.json) | 4 | `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments` |
| [ch10](ch10/) | [第 24 章 · 多模态 SFT 与偏好](../../chapters/24_multimodal-sft-offline-preference.md)、[第 25 章 · 在线 RL 优化器](../../chapters/25_audio-online-rl-optimizers.md)、[第 26 章 · 在线 RL 四大战场](../../chapters/26_audio-online-rl-domains.md) | [data_curriculum_mixer](ch10/core/data_curriculum_mixer.py), [grpo_dpo_diffro_toy](ch10/core/grpo_dpo_diffro_toy.py) | `E12-01`–`E12-10` + `E13-01`–`E13-08`（兼容 `E10-*`，18 现役） | [4](ch10/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch10.chapter10_experiments` |
| [ch11](ch11/) | [第 18 章 · 全双工 16 步与 AEC3/VAP](../../chapters/18_full-duplex-16step-webrtc-svad.md)、[第 19 章 · 全双工架构（上）](../../chapters/19_full-duplex-parallel-tdm-continuous.md)、[第 20 章 · 全双工架构（下）](../../chapters/20_full-duplex-bypass-ssm-frontiers.md) | [duplex_state_machine](ch11/core/duplex_state_machine.py), [vad_eot_hangover](ch11/core/vad_eot_hangover.py) | `E09-01`–`E09-18`（兼容 `E11-*`，18 现役） | [10](ch11/audio/MANIFEST.json) | 6 | `.venv/bin/python -m codes.chapters.ch11.chapter11_experiments` |
| [ch12](ch12/) | [第 20 章 · 全双工前沿](../../chapters/20_full-duplex-bypass-ssm-frontiers.md)、[第 21 章 · 实时语音智能体架构与选型](../../chapters/21_voice-agents-frameworks-edge-cases.md) | [latency_simulator](ch12/core/latency_simulator.py), [turn_rollback_memory](ch12/core/turn_rollback_memory.py) | `E10-01`–`E10-18`（兼容 `E12-*`，17 现役 / 1 归档） | [6](ch12/audio/MANIFEST.json) | 4 | `.venv/bin/python -m codes.chapters.ch12.chapter12_experiments` |
| [ch13](ch13/) | [第 22 章 · 全模态流式推理、异构量化与毫秒回滚](../../chapters/22_streaming-serving-quant-rollback.md) | [consistency_pruning_toy](ch13/core/consistency_pruning_toy.py), [hetero_quantization](ch13/core/hetero_quantization.py), [kv_cache_vram](ch13/core/kv_cache_vram.py) | `E14-01`–`E14-18`（兼容 `E13-*`，10 现役 / 8 归档） | [8](ch13/audio/MANIFEST.json) | 6 | `.venv/bin/python -m codes.chapters.ch13.chapter13_experiments` |
| [ch14](ch14/) | [第 31 章 · 评测红线](../../chapters/31_eval-principles-anti-shortcuts.md)、[第 32 章](../../chapters/32_benchmarks-tracks-1-2-cases.md)、[第 33 章](../../chapters/33_benchmarks-tracks-3-5-cases.md)、[第 34 章 · 基准与难例](../../chapters/34_benchmarks-tracks-6-7-hardcases.md) | [license_and_selection](ch14/core/license_and_selection.py), [proxy_mos_metrics](ch14/core/proxy_mos_metrics.py), [streaming_arena_fad](ch14/core/streaming_arena_fad.py), [text_normalization](ch14/core/text_normalization.py), [wer_normalizer_traps](ch14/core/wer_normalizer_traps.py) | `E15-01`–`E15-16`（兼容 `E14-*`，16 现役） | — | 5 | `.venv/bin/python -m codes.chapters.ch14.chapter14_experiments` |
| [ch15](ch15/) | [第 37 章 · 选修专题：空间阵列、数字人与具身安全](../../chapters/37_elective-spatial-arrays-avatars-embodied.md) | [beamforming_oa](ch15/core/beamforming_oa.py), [foa_ambix_so3](ch15/core/foa_ambix_so3.py), [hearing_aid_comb](ch15/core/hearing_aid_comb.py), [spatial_foa_bridge](ch15/core/spatial_foa_bridge.py) | `E18-01`–`E18-14`（兼容 `E15-*`，5 现役 / 9 归档） | [8](ch15/audio/MANIFEST.json) | 4 | `.venv/bin/python -m codes.chapters.ch15.chapter15_experiments` |
| [ch16](ch16/) | [第 35 章 · 选修专论：连续潜空间与离散扩散音频 LM](../../chapters/35_elective-modern-acoustic-generation.md) | [absorbing_mdlm_block](ch16/core/absorbing_mdlm_block.py), [continuous_ar_vae](ch16/core/continuous_ar_vae.py), [discrete_diffusion_toy](ch16/core/discrete_diffusion_toy.py), [vrpo_antithetic](ch16/core/vrpo_antithetic.py) | `E17-01`–`E17-14`（兼容 `E16-*`，4 现役 / 10 归档） | [6](ch16/audio/MANIFEST.json) | 3 | `.venv/bin/python -m codes.chapters.ch16.chapter16_experiments` |
| [ch17](ch17/) | [第 27 章 · 音频安全护栏](../../chapters/27_audio-llm-safety-guardrails.md)、[第 28 章 · 伪造定位、水印与合规](../../chapters/28_forgery-localization-watermarks.md) | [adversarial_pgd](ch17/core/adversarial_pgd.py), [latent_watermarks](ch17/core/latent_watermarks.py), [privacy_fingerprint](ch17/core/privacy_fingerprint.py), [spoof_tdcf_hysteresis](ch17/core/spoof_tdcf_hysteresis.py), [watermark_forgery_toy](ch17/core/watermark_forgery_toy.py) | `E16-01`–`E16-14`（兼容 `E17-*`，14 现役） | [8](ch17/audio/MANIFEST.json) | 4 | `.venv/bin/python -m codes.chapters.ch17.chapter17_experiments` |
| [ch18](ch18/) | [第 37 章 · 选修专题：空间阵列、数字人与具身安全](../../chapters/37_elective-spatial-arrays-avatars-embodied.md) | [avatar_rendering](ch18/core/avatar_rendering.py), [gui_and_audiovla](ch18/core/gui_and_audiovla.py), [multiclock_avatar_vla](ch18/core/multiclock_avatar_vla.py), [multiclock_sync](ch18/core/multiclock_sync.py) | `E19-01`–`E19-12`（兼容 `E18-*`，4 现役 / 8 归档） | [4](ch18/audio/MANIFEST.json) | 3 | `.venv/bin/python -m codes.chapters.ch18.chapter18_experiments` |
| [ch19](ch19/) | [第 29 章 · 语音、方言与多说话人语料](../../chapters/29_corpora-asr-dialects-speaker.md) 与 [网站延伸：临床、神经与生物工业声学](../../docs/extensions/clinical-neuro-scientific-acoustics.md)（另含 Ch03/Ch09/Ch11） | [clinical_stutter_respiratory](ch19/core/clinical_stutter_respiratory.py), [neuro_bio_industrial](ch19/core/neuro_bio_industrial.py), [tonal_clinical_bio_toy](ch19/core/tonal_clinical_bio_toy.py), [tonal_codeswitch](ch19/core/tonal_codeswitch.py) | `E20-01`–`E20-11`（兼容 `E19-*`，7 现役 / 4 归档） | [10](ch19/audio/MANIFEST.json) | 3 | `.venv/bin/python -m codes.chapters.ch19.chapter19_experiments` |
| [appendix_a](appendix_a/) | [附录 A · 全局符号基准与 11 旗舰张量轴序](../../chapters/38_appendix-symbols-math.md)（覆盖 Ch04/08/09/15/16/30 数值陷阱） | [numerical_traps](appendix_a/core/numerical_traps.py) | `E21-01`–`E21-15`（兼容 `E20-*`，8 现役 / 7 归档） | — | 1 | `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a` |
| [appendix_b](appendix_b/) | [附录 B · 全栈排障总览与 30 问评审清单](../../chapters/39_appendix-triage-and-review.md)（覆盖 Ch03/18/26 排障卡） | [cascade_triage](appendix_b/core/cascade_triage.py) | `E22-01`–`E22-08`（兼容 `E21-*`，5 现役 / 3 归档） | — | 1 | `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b` |
| [appendix_c](appendix_c/) | [附录 C · 全书高阶数学推导与六大新定理证明](../../chapters/40_appendix-advanced-math.md) | — | `23.1`–`23.6`（兼容 `22.*`，6 现役） | — | 3 | `.venv/bin/python -m codes.chapters.appendix_c.verify_gate3` |

此外，[快速上手：零 GPU 环境与首个音频原型](../../chapters/00a_quickstart.md) 对应独立入口 `.venv/bin/python -m codes.chapters.ch00.quickstart_demo`（注：`quickstart_demo` 仅输出中文标签）与 `.venv/bin/python -m codes.chapters.ch00.first_omni_lab`，用于 10 分钟内体验 16 kHz 元音共振峰合成、100 Hz 对数梅尔谱、25 Hz RVQ 与全双工延迟对比。

全部 99 份分图 JSON 报告（支撑 **169 对双语自绘 PNG**）由 [`scripts/make_quant_part1.py`](../../scripts/make_quant_part1.py)（44 份：`fig00`～`fig44`，不含已退役 `fig05`）与 [`scripts/make_quant_part2.py`](../../scripts/make_quant_part2.py)（55 份：`fig45`～`fig87` 含 `80b`/`82b` 与 `fig155`～`fig164`，不含已退役 `fig57b`）同步写出。

## 统一 CLI 快速上手与全量零 GPU 核验

在仓库根目录执行 `pip install -e .` 安装纯 NumPy 核心依赖（`pyproject.toml` 仅要求 `numpy>=1.26`、Python `>=3.10`；完整出版依赖见 `.[publish]` / [`requirements.txt`](../../requirements.txt)）后，推荐使用统一语义路由 [`scripts/omni_lab.py`](../../scripts/omni_lab.py) 的 **8 个子命令**（`list / labs / run / audio / doctor / toy / check / workshop`），按现行 44 篇正文与 38 册独立题解（420 道 CLI 题 + 82 项归档兼容规格 + 16 道独立 `CAP-01`–`CAP-16` 大题）自动路由底层兼容包或 `codes/kernels/exercises/`：

```bash
# 0. 推荐：统一语义 CLI（覆盖 420 道现役题、18 套微玩具、5 营 28 项冒烟与 6 站 Omni-Mini）
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py list
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py run E12-02 --trace
.venv/bin/python scripts/omni_lab.py audio ch18 --lang zh
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python scripts/omni_lab.py workshop journey --run

# 1. 入门演示、首个音频实验、v3 扩展题与附录 C 定理核验
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.first_omni_lab
.venv/bin/python -m codes.kernels.exercises.vol1_v3_exercises --list
.venv/bin/python -m codes.chapters.appendix_c.verify_gate3

# 2. 兼容包统一 CLI 参数（--list / --exercise / --tier 1..4 / --trace / --json / --lang en）
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --list
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-01 --trace
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --mode student --check-student
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --mode ref --exercise E00-01 --param cf_db=15.0

# 3. 音频双语盲听导览（--guide）、非循环校验与便携 CI
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --guide --lang zh
.venv/bin/python scripts/exercise_numeric_checks_v3.py --check
.venv/bin/python scripts/exercise_transfer_checks_v3.py --check
.venv/bin/python scripts/review_exercises.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/run_portable_ci.py
```

上述命令在 CPU 上完全离线运行。`--mode {ref,student}` 默认 `ref`，切换至 `student` 并加 `--check-student` 可校验 `codes/chapters/ch00..ch19/student/` 下 48 道填空任务且不泄露参考真值。`--param KEY=VAL` 支持覆盖可调参数（越界退出码为 `2`）。`first_omni_lab` 默认在内存中合成元音；末尾加 `--save-wav` 会在当前目录写出并覆盖同名 `first_vowel.wav`。Windows PowerShell 请先设 `$env:PYTHONUTF8 = "1"` 并将 `.venv/bin/python` 替换为 `.\.venv\Scripts\python.exe`。

<a id="audio-inventory"></a>

## 18 套确定性音频资产（112 段 WAV）、`--guide` 盲听与 `--check` 只读契约

本目录维护 **18 套、112 段确定性对照 WAV**，由各包 `examples/generate_chXX_audio.py` 生成：其中 108 段基于 `assets/audio/real_voice/downloaded/` 下 18 段真实音频母源经 [`ch00/real_audio_loader.py`](ch00/real_audio_loader.py) 或标准库 `wave` 做确定性 DSP 加工而成，另含 4 段纯物理机制演示 WAV（`ch00` 2 段 400–3600 Hz Nyquist 扫频与 `ch19` 2 段干咳/哮鸣呼吸音）。全部 **18/18** 套生成器遵守同组共享增益（禁逐文件峰值归一化）、`float64` 向偶舍入 PCM16、禁止 HTML 自动播放、[`ch00/io_contracts.py`](ch00/io_contracts.py) 严格清单校验，以及零写入 `--check` 与双语 `--guide --lang {zh,en}` 盲听导览契约。

| 音频目录与清单 | WAV 数 | 只读 `--check` 与盲听 `--guide` 模块（前缀 `.venv/bin/python -m`） | 核心听觉对照与失效边界 |
|---|---:|---|---|
| [`ch00/audio`](ch00/audio/MANIFEST.json) | 4 | `codes.chapters.ch00.examples.generate_ch00_audio --check` / `--guide` | 16 kHz 物理扫频 vs 4 kHz 混叠折返；真实中文女声（`zh_female_clean.wav`）16-bit vs 4-bit 均匀 PCM 量化底噪 |
| [`ch02/audio`](ch02/audio/MANIFEST.json) | 6 | `codes.chapters.ch02.examples.generate_ch02_audio --check` / `--guide` | 真实中文女声干声基准、STFT COLA 重建、40-bin vs 8-bin Mel 逆重建与 50/12.5 Hz 压缩 |
| [`ch03/audio`](ch03/audio/MANIFEST.json) | 8 | `codes.chapters.ch03.examples.generate_ch03_audio --check` / `--guide` | 真实英文女声参考（`en_female_clean.wav`）RVQ `Q=1/2/4` 码率渐进、FSQ 3 级 vs 8 级网格、硬切块爆音 vs OLA 平滑 |
| [`ch04/audio`](ch04/audio/MANIFEST.json) | 2 | `codes.chapters.ch04.examples.generate_ch04_audio --check` / `--guide` | 真实双语者语音 `q=1` 与 `q=2..8` 0 ms 对齐 vs +80 ms 错位双回声涂抹 |
| [`ch05/audio`](ch05/audio/MANIFEST.json) | 6 | `codes.chapters.ch05.examples.generate_ch05_audio --check` / `--guide` | 真实男声、叠加真实餐厅底噪 5 dB 低信噪比、静音幻觉诱发段、双说话人参考与双讲重叠 |
| [`ch06/audio`](ch06/audio/MANIFEST.json) | 6 | `codes.chapters.ch06.examples.generate_ch06_audio --check` / `--guide` | 真实英文中性/高表现力快语速/低沉慢速韵律对照；CFG `w=1/3/8` 欠引导、均衡与共振峰过冲削波 |
| [`ch07/audio`](ch07/audio/MANIFEST.json) | 6 | `codes.chapters.ch07.examples.generate_ch07_audio --check` / `--guide` | 真实英语激动/平静/迟疑副语言情绪、警笛+人声与雨声+钢琴复合声景及 `A→B` / `B→A` 时序反转 |
| [`ch08/audio`](ch08/audio/MANIFEST.json) | 6 | `codes.chapters.ch08.examples.generate_ch08_audio --check` / `--guide` | 真实巴赫钢琴目标轨、非洲鼓残差轨、混合与 SAM Audio 分离；音画同步 vs 120 ms 失步 |
| [`ch09/audio`](ch09/audio/MANIFEST.json) | 4 | `codes.chapters.ch09.examples.generate_ch09_audio --check` / `--guide` | 真实母源野外 -2.2 dB 带噪削波 vs Emilia 44.48 dB 清洗；Gen-0 自然语调 vs Gen-8 递归平调塌缩 |
| [`ch10/audio`](ch10/audio/MANIFEST.json) | 4 | `codes.chapters.ch10.examples.generate_ch10_audio --check` / `--guide` | 真实人声 DSP 扰动对照：WER reward hacking 机械慢速平调 vs KL 韵律护栏；GRPO 高温抖动 vs GSPO 平滑对齐 |
| [`ch11/audio`](ch11/audio/MANIFEST.json) | 10 | `codes.chapters.ch11.examples.generate_ch11_audio --check` / `--guide` | 真实双语多说话人对话：200 ms vs 1200 ms 接话、回馈词续说 vs 误打断、真打断退让、回声自打断与 440 Hz Prefill |
| [`ch12/audio`](ch12/audio/MANIFEST.json) | 6 | `codes.chapters.ch12.examples.generate_ch12_audio --check` / `--guide` | 真实 16 kHz 原声、5% 丢包零填充 vs 线性 PLC、蓝牙 HFP 8 kHz、PSTN 3.4 kHz 与回声泄漏 |
| [`ch13/audio`](ch13/audio/MANIFEST.json) | 8 | `codes.chapters.ch13.examples.generate_ch13_audio --check` / `--guide` | FP32 真实人声参考、混合精度 vs 全 INT4 声码器蜂鸣、W4A8/W4A4 擦音与 2 步 MeanFlow |
| [`ch15/audio`](ch15/audio/MANIFEST.json) | 8 | `codes.chapters.ch15.examples.generate_ch15_audio --check` / `--guide` | 带噪混响真实人声、激进降噪音乐噪声、观测叠加、FOA 双耳 $\pm 45^\circ$ vs 单声道坍缩与 2/12 ms 梳状滤波 |
| [`ch16/audio`](ch16/audio/MANIFEST.json) | 6 | `codes.chapters.ch16.examples.generate_ch16_audio --check` / `--guide` | 真实男声参考短语、低码率离散蜂鸣、无/有 $\sigma$-VAE 连续漂移对比与 2/8 步离散扩散 |
| [`ch17/audio`](ch17/audio/MANIFEST.json) | 8 | `codes.chapters.ch17.examples.generate_ch17_audio --check` / `--guide` | 真实人声参考、局部拼接篡改、高频对抗与提示注入、波形 vs 潜空间水印与声纹匿名 |
| [`ch18/audio`](ch18/audio/MANIFEST.json) | 4 | `codes.chapters.ch18.examples.generate_ch18_audio --check` / `--guide` | 数字人口型同步 vs 120 ms 滞后、机械臂接触撞击声与车间噪声下 VoiceGuard 急停 |
| [`ch19/audio`](ch19/audio/MANIFEST.json) | 10 | `codes.chapters.ch19.examples.generate_ch19_audio --check` / `--guide` | 普通话四声低码率坍塌、口吃与构音障碍、干咳/哮鸣、鸟鸣混叠与轴承 BPFO 故障 |

全仓随仓音频体系由两部分组成：一是 **162 段随仓 WAV**（18 段真实母源 + 9 段 [`assets/audio/real_voice/`](../../assets/audio/real_voice/MANIFEST.json) LibriVox 真人语音切片 + 112 段章节对照 WAV + 23 段 [`assets/audio/v2/`](../../assets/audio/v2/README.md) Audio Pack v2 专有教学 WAV），由 [`scripts/audit_audio_inventory.py`](../../scripts/audit_audio_inventory.py) 与 [`scripts/audit_audio_v2.py`](../../scripts/audit_audio_v2.py) 离线审计；二是 **120 段真实基准 Opus 真声库**（[`assets/audio/real_bench/MANIFEST_REAL.json`](../../assets/audio/real_bench/MANIFEST_REAL.json)，按 20 组共享增益分组），由 [`scripts/audit_audio_real_bench.py`](../../scripts/audit_audio_real_bench.py) 离线守卫。

离线浏览器交互方面，[`assets/readme/lab/README.md`](../../assets/readme/lab/README.md) 共维护 **18 枚 HTML 文件**：**14 枚活跃双语交互工具**（6 座综合浏览器实验室 + 8 枚微仿真器，其中 8 枚含音频控件、7 枚挂接 Audio Pack v2，支持 `?embed=1&tab=<name>`）加 **4 枚融合重定向壳**（`sim02` / `sim14` / `sim18` / `sim19`）。

> **试听安全提示**：试听前请先调低设备音量并关闭系统自动响度均衡；多声道或双耳样本（如 `ch11`、`ch15`）建议佩戴耳机核对左右声像，避免播放器自动混缩为单声道。

## Layer-2 研究手册、278 仓上游索引与双重许可

- **8 篇 Layer-2 源码与实战手册（`HB-00`–`HB-07`）**：[`ch00/research/README.md`](ch00/research/README.md)——含 [HB-05 练习、音频与交互工具指南](ch00/research/05_exercises_audio_and_labs.md)、[HB-06 269 项有效语料与基准（144 语料 + 125 基准 + `B46` 墓碑）及 `L01–L29` 许可审计](ch00/research/06_benchmarks_errata_and_licenses.md) 与 [HB-07 端到端全双工 Voice Agent 与全模态微调实战](ch00/research/07_capstone_voice_agent_and_omni_sft.md)。
- **算法覆盖矩阵与第三方许可边界**：[`ch00/COVERAGE.md`](ch00/COVERAGE.md) · [`ch00/THIRD_PARTY.md`](ch00/THIRD_PARTY.md)。
- **278 仓上游锁表（9 大领域、5 级许可，2026-12-25）与本地隔离说明**：[`ch00/SOURCES.lock.json`](ch00/SOURCES.lock.json) · [`ch00/upstream/README.md`](ch00/upstream/README.md)——278 仓（267 GitHub + 11 Hugging Face）100% 锁定实测 40 位提交摘要；默认可拉取 **210 仓**（`permissive` 206 + `weak_copyleft` 4），**68 仓**须显式授权（`strong_copyleft` 2 仓传 `--allow-copyleft` + `non_commercial_research` 66 仓传 `--allow-non-commercial`）。
- **视觉资产、双语站点与出版工具链**：[`scripts/README.md`](../../scripts/README.md) · [`reports/snapshots/2026-12.json`](../../reports/snapshots/2026-12.json)——涵盖 169 对自绘 PNG、145 对双语 SVG（98 教学 + 47 架构）、87 张一手论文原图（54 Tier-1 + 33 Tier-2）、双语静态站（每站 101 活页 + 73 重定向 = 174 HTML）与 18 册 GitHub Releases PDF/UA-1。

**双重许可**：本目录原创数值核、实验脚本与测试采用 **MIT 许可证**（[`LICENSE`](../../LICENSE)）；教材正文、研究手册与教学插图采用 **CC BY-NC-SA 4.0 许可证**（[`LICENSE-DOCS`](../../LICENSE-DOCS)）。所有第三方上游仓库、权重与公开语料均保留其原始许可，不经由本仓库重新许可。
