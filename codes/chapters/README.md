# 教学代码、338 道练习与 112 段音频实验总索引（按章检索）

🌐 **简体中文** ｜ [English](README_EN.md)

**[← 返回项目主页](../../README.md)** · **[全书 26 篇导读目录](../../chapters/00_overview.md)** · **[23 册独立习题册](../../exercises/README.md)** · **[12 套微玩具](../toys/README.md)** · **[4 营实战营](../../workshops/README.md)** · **[算法覆盖表 COVERAGE.md](ch00/COVERAGE.md)** · **[第三方许可 THIRD_PARTY.md](ch00/THIRD_PARTY.md)** · **[8 篇 Layer-2 源码手册](ch00/research/README.md)** · **[268 仓上游参考索引](ch00/upstream/README.md)**

23 套入口共有 338 个注册键，[`review_exercises.py`](../../scripts/review_exercises.py) 共核验 342 条目录记录（含 338 道正文稳定编号练习与 4 道仅 CLI 扩展题 `E11-09`～`E11-12`）。用 `--list --json` 查看每项的别名、章节、算法核和正文题号。附录 B 默认列表展示 8 张排障卡（`C01`–`C08`），同时全部 12 道正文题均支持 `--exercise E22-01`–`E22-12` 独立运行；附录 C 的 `E23-01` 对应主键 `23.1`（兼容旧别名 `22.1` / `21.1`）。

下表共索引 **58 个 `core/*.py` 模块**，对应全书 36 套纯 NumPy 教学逻辑核，涵盖普通话声调模块 `ch03/core/tonal_pitch_collapse.py`、语码转换模块 `ch05/core/codeswitch_lal.py` 以及 `ch14`～`ch19` 下的 20 个细分模块；另在 [`ch00/handbook_inputs.py`](ch00/handbook_inputs.py) 提供面向 HB-01 的可选 Torch 音频适配器（由 `tests/test_revision_handbooks.py` 覆盖测试），在 [`ch00/real_audio_loader.py`](ch00/real_audio_loader.py) 提供 18 段真实母源 WAV（`assets/audio/real_voice/downloaded/`）的确定性重采样、RMS 归一化与 SHA-256 溯源加载器，并在顶层 [`audio_inputs.py`](audio_inputs.py) 提供音频输入溯源扫描与保增益 20 ms 边缘淡入淡出助手。

## 按章运行

| 章节 | 核心源文件 | 程序主键 | WAV | 分图报告 | 运行命令 |
|---|---|---|---:|---:|---|
| [ch00](ch00/) · [第 0 章 · 声音信号、信息论与序列注意力按需基石](../../chapters/00_math-foundations.md) | [math_foundations](ch00/core/math_foundations.py) | E00-01–E00-08 (8) | [4](ch00/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch00.chapter00_exercises` |
| [ch01](ch01/) · [第 1 章 · 从波形到全模态智能：速率失配、级联瓶颈与六大范式](../../chapters/01_problem-definition.md) | [rate_mismatch](ch01/core/rate_mismatch.py) | E01-01–E01-12 (12) | — | 3 | `.venv/bin/python -m codes.chapters.ch01.chapter01_experiments` |
| [ch02](ch02/) · [第 2 章 · 听觉前端、自监督编码器与跨模态投影](../../chapters/02_acoustic-frontends-ssl.md) | [receptive_field](ch02/core/receptive_field.py), [ssl_kmeans_projector](ch02/core/ssl_kmeans_projector.py), [stft_mel](ch02/core/stft_mel.py) | E02-01–E02-16 (16) | [6](ch02/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch02.chapter02_experiments` |
| [ch03](ch03/) · [第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器](../../chapters/03_neural-codecs-tokenizers.md) | [tonal_pitch_collapse](ch03/core/tonal_pitch_collapse.py), [vocoder_gan_flow](ch03/core/vocoder_gan_flow.py), [vq_rvq_fsq](ch03/core/vq_rvq_fsq.py) | E03-01–E03-20 (20) | [8](ch03/audio/MANIFEST.json) | 7 | `.venv/bin/python -m codes.chapters.ch03.chapter03_experiments` |
| [ch04](ch04/) · [第 6 章 · 多流自回归与统一全模态主干架构](../../chapters/06_multistream-omni-architectures.md) | [attention_kv_cache](ch04/core/attention_kv_cache.py), [delay_pattern](ch04/core/delay_pattern.py), [rope_tmrope](ch04/core/rope_tmrope.py) | E06-01–E06-18（兼容 E04-*，18） | [2](ch04/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch04.chapter04_experiments` |
| [ch05](ch05/) · [第 4 章 · 语音识别、后处理文本层、同声传译与说话人智能](../../chapters/04_asr-translation-speaker.md) | [codeswitch_lal](ch05/core/codeswitch_lal.py), [ctc_rnnt_beam](ch05/core/ctc_rnnt_beam.py), [s2st_waitk_diarize](ch05/core/s2st_waitk_diarize.py) | E04-01–E04-20（兼容 E05-*，20） | [6](ch05/audio/MANIFEST.json) | 6 | `.venv/bin/python -m codes.chapters.ch05.chapter05_experiments` |
| [ch06](ch06/) · [第 5 章 · 语音合成、零样本克隆、流匹配与对话式发声](../../chapters/05_tts-speech-generation.md) | [tts_align_prosody](ch06/core/tts_align_prosody.py), [tts_flow_g2p](ch06/core/tts_flow_g2p.py) | E05-01–E05-18（兼容 E06-*，18） | [6](ch06/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch06.chapter06_experiments` |
| [ch07](ch07/) · [第 7 章 · 通用音频理解、情感副语言、声学推理与机理可解释性](../../chapters/07_audio-understanding-reasoning.md) | [clap_infonce_ser](ch07/core/clap_infonce_ser.py), [interp_probing_patching](ch07/core/interp_probing_patching.py) | E07-01–E07-16 (16) | [6](ch07/audio/MANIFEST.json) | 6 | `.venv/bin/python -m codes.chapters.ch07.chapter07_experiments` |
| [ch08](ch08/) · [第 8 章 · 音乐、音效、原生音视频生成与指令分离](../../chapters/08_music-sfx-av-generation.md) | [av_sync_sam_audio](ch08/core/av_sync_sam_audio.py), [flow_matching_dit](ch08/core/flow_matching_dit.py) | E08-01–E08-16 (16) | [6](ch08/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch08.chapter08_experiments` |
| [ch09](ch09/) · [第 11 章 · 音频数据工程、数据集治理与多模态预训练](../../chapters/11_data-engineering-and-multimodal-pretraining.md) | [data_pretraining](ch09/core/data_pretraining.py) | E11-01–E11-12（兼容 E09-*，12） | [4](ch09/audio/MANIFEST.json) | 4 | `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments` |
| [ch10](ch10/) · [第 12 章 · 多模态指令微调、反遗忘防线与离线偏好优化](../../chapters/12_multimodal-sft-and-preference.md) & [第 13 章 · 在线音频强化学习、流匹配策略优化与全双工对齐](../../chapters/13_audio-reinforcement-learning.md) | [data_curriculum_mixer](ch10/core/data_curriculum_mixer.py), [grpo_dpo_diffro_toy](ch10/core/grpo_dpo_diffro_toy.py) | E12-01–E12-10 + E13-01–E13-08（兼容 E10-01..18，18） | [4](ch10/audio/MANIFEST.json) | 5 | `.venv/bin/python -m codes.chapters.ch10.chapter10_experiments` |
| [ch11](ch11/) · [第 9 章 · 全双工对话、轮次预测与自然打断](../../chapters/09_full-duplex-dialogue.md) | [duplex_state_machine](ch11/core/duplex_state_machine.py), [vad_eot_hangover](ch11/core/vad_eot_hangover.py) | E09-01–E09-18（兼容 E11-*，18） | [10](ch11/audio/MANIFEST.json) | 6 | `.venv/bin/python -m codes.chapters.ch11.chapter11_experiments` |
| [ch12](ch12/) · [第 10 章 · 端到端 Voice Agent 系统工程与成本经济学](../../chapters/10_voice-agent-engineering.md) | [latency_simulator](ch12/core/latency_simulator.py), [turn_rollback_memory](ch12/core/turn_rollback_memory.py) | E10-01–E10-18（兼容 E12-*，18） | [6](ch12/audio/MANIFEST.json) | 4 | `.venv/bin/python -m codes.chapters.ch12.chapter12_experiments` |
| [ch13](ch13/) · [第 14 章 · 流式推理引擎、少步蒸馏、异构量化与端侧部署](../../chapters/14_streaming-serving-edge.md) | [consistency_pruning_toy](ch13/core/consistency_pruning_toy.py), [hetero_quantization](ch13/core/hetero_quantization.py), [kv_cache_vram](ch13/core/kv_cache_vram.py) | E14-01–E14-18（兼容 E13-*，18） | [8](ch13/audio/MANIFEST.json) | 6 | `.venv/bin/python -m codes.chapters.ch13.chapter13_experiments` |
| [ch14](ch14/) · [第 15 章 · 数据集、定量榜单、评测红线与系统选型验收](../../chapters/15_evaluation-benchmarks-selection.md) | [license_and_selection](ch14/core/license_and_selection.py), [proxy_mos_metrics](ch14/core/proxy_mos_metrics.py), [streaming_arena_fad](ch14/core/streaming_arena_fad.py), [text_normalization](ch14/core/text_normalization.py), [wer_normalizer_traps](ch14/core/wer_normalizer_traps.py) | E15-01–E15-16（兼容 E14-*，16） | — | 5 | `.venv/bin/python -m codes.chapters.ch14.chapter14_experiments` |
| [ch15](ch15/) · [第 18 章 · 扩展专题 Ⅱ：空间音频、麦克风阵列前端衔接与生成式语音增强](../../chapters/18_spatial-array-enhancement-bridge.md) | [beamforming_oa](ch15/core/beamforming_oa.py), [foa_ambix_so3](ch15/core/foa_ambix_so3.py), [hearing_aid_comb](ch15/core/hearing_aid_comb.py), [spatial_foa_bridge](ch15/core/spatial_foa_bridge.py) | E18-01–E18-14（兼容 E15-*，14） | [8](ch15/audio/MANIFEST.json) | 4 | `.venv/bin/python -m codes.chapters.ch15.chapter15_experiments` |
| [ch16](ch16/) · [第 17 章 · 扩展专题 Ⅰ：无 Tokenizer 连续潜空间与离散扩散音频语言模型](../../chapters/17_continuous-and-diffusion-audio-lm.md) | [absorbing_mdlm_block](ch16/core/absorbing_mdlm_block.py), [continuous_ar_vae](ch16/core/continuous_ar_vae.py), [discrete_diffusion_toy](ch16/core/discrete_diffusion_toy.py), [vrpo_antithetic](ch16/core/vrpo_antithetic.py) | E17-01–E17-14（兼容 E16-*，14） | [6](ch16/audio/MANIFEST.json) | 3 | `.venv/bin/python -m codes.chapters.ch16.chapter16_experiments` |
| [ch17](ch17/) · [第 16 章 · 音频安全越狱、局部伪造定位、神经水印与合规治理](../../chapters/16_safety-watermarking-privacy.md) | [adversarial_pgd](ch17/core/adversarial_pgd.py), [latent_watermarks](ch17/core/latent_watermarks.py), [privacy_fingerprint](ch17/core/privacy_fingerprint.py), [spoof_tdcf_hysteresis](ch17/core/spoof_tdcf_hysteresis.py), [watermark_forgery_toy](ch17/core/watermark_forgery_toy.py) | E16-01–E16-14（兼容 E17-*，14） | [8](ch17/audio/MANIFEST.json) | 4 | `.venv/bin/python -m codes.chapters.ch17.chapter17_experiments` |
| [ch18](ch18/) · [第 19 章 · 扩展专题 Ⅲ：实时音视频交互、驱动数字人、Voice-to-GUI 与具身 Audio-VLA](../../chapters/19_embodied-av-avatars-gui-agents.md) | [avatar_rendering](ch18/core/avatar_rendering.py), [gui_and_audiovla](ch18/core/gui_and_audiovla.py), [multiclock_avatar_vla](ch18/core/multiclock_avatar_vla.py), [multiclock_sync](ch18/core/multiclock_sync.py) | E19-01–E19-12（兼容 E18-*，12） | [4](ch18/audio/MANIFEST.json) | 3 | `.venv/bin/python -m codes.chapters.ch18.chapter18_experiments` |
| [ch19](ch19/) · [第 20 章 · 扩展专题 Ⅳ（跨学科选修）：无障碍临床病理、神经脑机语音与生物工业声学](../../chapters/20_clinical-neuro-and-scientific-acoustics.md) | [clinical_stutter_respiratory](ch19/core/clinical_stutter_respiratory.py), [neuro_bio_industrial](ch19/core/neuro_bio_industrial.py), [tonal_clinical_bio_toy](ch19/core/tonal_clinical_bio_toy.py), [tonal_codeswitch](ch19/core/tonal_codeswitch.py) | E20-01–E20-11（兼容 E19-*，11） | [10](ch19/audio/MANIFEST.json) | 3 | `.venv/bin/python -m codes.chapters.ch19.chapter19_experiments` |
| [appendix_a](appendix_a/) · [附录 A · 全局符号基准、张量轴序桥接与核心公式口袋书](../../chapters/21_appendix-symbols-math.md) | [numerical_traps](appendix_a/core/numerical_traps.py) | E21-01–E21-15（兼容 E20-*，15） | — | 1 | `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a` |
| [appendix_b](appendix_b/) · [附录 B · 选路卡与六级全链路排障树](../../chapters/22_appendix-guide.md) | [cascade_triage](appendix_b/core/cascade_triage.py) | E22-01–E22-08（兼容 E21-*，8） | — | 1 | `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b` |
| [appendix_c](appendix_c/) · [附录 C · 关卡 3 进阶数学工具箱（按需查阅）](../../chapters/23_appendix-advanced-math.md) | — | 23.1–23.6（兼容 22.*，6） | — | 3 | `.venv/bin/python -m codes.chapters.appendix_c.verify_gate3` |

此外，[入门前哨：10 分钟听出声音崩塌与首个零 GPU 实验](../../chapters/00a_quickstart.md) 对应独立入口 `.venv/bin/python -m codes.chapters.ch00.quickstart_demo`（注：`quickstart_demo` 仅输出中文标签），用 4 步串联 16 kHz 元音共振峰合成、100 Hz 对数梅尔谱、25 Hz RVQ 与 1150 ms 级联对比 320 ms 原生全双工延迟；零基础首个音频实验可运行 `.venv/bin/python -m codes.chapters.ch00.first_omni_lab`。

全部 99 份分图 JSON 报告（支撑 **169 张双语插图**）由两个定量脚本同步写出：[`scripts/make_quant_part1.py`](../../scripts/make_quant_part1.py) 产出 44 份，涵盖 `figure00`～`figure44` 且不含已退役 `figure05`；[`scripts/make_quant_part2.py`](../../scripts/make_quant_part2.py) 产出 55 份，涵盖 `figure45`～`figure87`（含 `80b`/`82b`）与 `figure155`～`figure164`，原 `figure57b` 已退役。


## 统一 CLI 快速上手与全量零 GPU 核验

在仓库根目录通过 `pip install -e .` 安装纯 NumPy 核心依赖（`pyproject.toml` 仅要求 `numpy>=1.26`、Python `>=3.10`；完整出版与构建 5 包见 `.[publish]` / [`requirements.txt`](../../requirements.txt)）后，推荐直接使用统一语义路由脚本 [`scripts/omni_lab.py`](../../scripts/omni_lab.py) 的 **8 个子命令**（`list / labs / run / audio / doctor / toy / check / workshop`），按现行 26 章编号自动映射底层兼容包 `code_pkg`，或使用共享运行器 [`ch00/cli_runner.py`](ch00/cli_runner.py) 的统一参数按题号或难度分级精确定位并打印中间步骤（`--tier 1|2|3|4` 依次对应 `T1 热身`、`T2 推导`、`T3 实验`、`T4 系统`），以及使用音频生成器的 `--guide` 盲听导览模式：

```bash
# 0. 推荐：统一语义 CLI scripts/omni_lab.py（8 子命令统一覆盖全书练习、12 套微玩具与 4 营实战营）
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py list
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py run E06-01 --trace
.venv/bin/python scripts/omni_lab.py run ch06 --exercise E06-01 --json
.venv/bin/python scripts/omni_lab.py audio ch09 --lang zh
.venv/bin/python scripts/omni_lab.py workshop smoke

# 1. 入门演示（仅输出中文标签）、首个音频实验、单章整跑与附录 C 定理核验
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.first_omni_lab
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m codes.chapters.appendix_c.verify_gate3

# 2. 统一 CLI 单题 / 分级 / 步进追踪 / JSON / 双语输出（以 ch09 为例）
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --list
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-01 --trace
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --tier 1 --trace
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-03 --json
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --list --lang en
# 学生填空工作台（codes/chapters/ch00..ch19/student/，零 oracle 泄露）与参数覆盖
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --mode student --check-student
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --mode ref --exercise E00-01 --param cf_db=15.0

# 3. 音频双语盲听导览（--guide --lang {zh,en}）、参数化改参试听（--custom-*）、338 题目录复核与 CI 门禁
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --guide --lang zh
.venv/bin/python -m codes.chapters.ch09.examples.generate_ch09_audio --guide --lang en
.venv/bin/python -m codes.chapters.ch10.examples.generate_ch10_audio --guide --lang zh
.venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --custom-sr 4000 --custom-bits 4 --custom-out /tmp/omni_custom_audio/ch00
.venv/bin/python scripts/check_exercise_catalog.py --run
.venv/bin/python scripts/review_exercises.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/run_portable_ci.py
```

上述命令在 CPU 上离线运行，只读随书音频、插图和报告。`--mode {ref,student}` 默认 `ref`，切换至 `student` 并配合 `--check-student` 可校验 `codes/chapters/ch00..ch19/student/` 下的填空练习且不泄露参考真值。`--param KEY=VAL` 支持在 `ref` 和 `student` 模式下覆盖可调参数（越界返回码 `2`）。首个音频实验默认在内存中合成元音。若在 `first_omni_lab` 命令末尾加上 `--save-wav`，程序会在当前工作目录写入 `first_vowel.wav`，**覆盖已有的同名文件**。需要保留旧录音时，请先将它另存。

Windows PowerShell 用户先设置 `$env:PYTHONUTF8 = "1"`，再将 `.venv/bin/python` 替换为 `.\.venv\Scripts\python.exe`。

<a id="audio-inventory"></a>

## 18 套确定性音频资产（112 段 WAV）、`--guide` 盲听与 `--check` 只读契约

全书发布级确定性对照音频共 **18 套、112 段 WAV**，由各章 `examples/generate_chXX_audio.py` 生成：其中 108 段基于 `assets/audio/real_voice/downloaded/` 下 18 段真实音频母源经 [`ch00/real_audio_loader.py`](ch00/real_audio_loader.py) 或标准库 `wave` 做确定性 DSP 加工而成，另含 4 段纯物理机制演示 WAV（第 0 章 2 段 400–3600 Hz Nyquist 扫频与第 20 章 2 段干咳/哮鸣呼吸音）。所有生成器均遵循五项声学与文件安全约定：同对比组共享显式导出增益（不做逐文件峰值归一化）、双精度 `float64` 向偶舍入至 PCM16 保证跨平台逐字节一致、网页端禁止自动播放并附音量提示、通过 [`ch00/io_contracts.py`](ch00/io_contracts.py) 强制校验目录成员与严格 JSON，以及全部 **18/18** 套生成器均同时支持零写入 `--check` 只读重放校验与 `--guide` 三步盲听导览卡片输出。

| 音频目录与清单 | WAV 数 | 只读 `--check` 与盲听 `--guide` 命令（前缀 `.venv/bin/python -m`） | 核心听觉对照与失效边界 |
|---|---:|---|---|
| [`ch00/audio`](ch00/audio/MANIFEST.json) | 4 | `codes.chapters.ch00.examples.generate_ch00_audio --check` / `--guide` | 16 kHz 物理扫频 vs 4 kHz 混叠折返；真实中文女声（`zh_female_clean.wav`）16-bit vs 4-bit 均匀 PCM 量化底噪 |
| [`ch02/audio`](ch02/audio/MANIFEST.json) | 6 | `codes.chapters.ch02.examples.generate_ch02_audio --check` / `--guide` | 真实中文女声干声基准（`zh_female_clean.wav`）、STFT COLA 重建、40-bin vs 8-bin Mel 逆重建与 50/12.5 Hz 压缩 |
| [`ch03/audio`](ch03/audio/MANIFEST.json) | 8 | `codes.chapters.ch03.examples.generate_ch03_audio --check` / `--guide` | 真实英文女声参考（`en_female_clean.wav`）RVQ `Q=1/2/4` 码率渐进、FSQ 3 级 vs 8 级网格、硬切块爆音 vs OLA 平滑 |
| [`ch04/audio`](ch04/audio/MANIFEST.json) | 2 | `codes.chapters.ch04.examples.generate_ch04_audio --check` / `--guide` | 真实双语者语音（`zh_female_clean.wav` + `zh_male_clean.wav`）`q=1` 与 `q=2..8` 0 ms 对齐 vs +80 ms（1 帧）错位双回声涂抹 |
| [`ch05/audio`](ch05/audio/MANIFEST.json) | 6 | `codes.chapters.ch05.examples.generate_ch05_audio --check` / `--guide` | 真实男声、叠加真实餐厅底噪 5 dB 低信噪比、静音幻觉诱发段、双说话人参考与双讲重叠 |
| [`ch06/audio`](ch06/audio/MANIFEST.json) | 6 | `codes.chapters.ch06.examples.generate_ch06_audio --check` / `--guide` | 真实英文中性/快语速高表现力/低沉慢速韵律对照；CFG `w=1/3/8` 欠引导、均衡与共振峰过冲削波 |
| [`ch07/audio`](ch07/audio/MANIFEST.json) | 6 | `codes.chapters.ch07.examples.generate_ch07_audio --check` / `--guide` | 真实英语激动/平静/迟疑副语言情绪、警笛+人声与雨声+钢琴复合声学场景及 `A→B` / `B→A` 时序反转 |
| [`ch08/audio`](ch08/audio/MANIFEST.json) | 6 | `codes.chapters.ch08.examples.generate_ch08_audio --check` / `--guide` | 真实巴赫钢琴目标轨、非洲鼓残差轨、混合与 SAM Audio 分离；音画同步 vs 120 ms 失步 |
| [`ch09/audio`](ch09/audio/MANIFEST.json) | 4 | `codes.chapters.ch09.examples.generate_ch09_audio --check` / `--guide` | 真实母源野外 -2.2 dB 带噪削波 vs Emilia 44.48 dB 清洗；Gen-0 自然语调 vs Gen-8 递归平调塌缩 |
| [`ch10/audio`](ch10/audio/MANIFEST.json) | 4 | `codes.chapters.ch10.examples.generate_ch10_audio --check` / `--guide` | 真实人声 DSP 扰动对照：WER reward hacking 机械慢速平调 vs KL 韵律护栏；GRPO 高温抖动毛刺 vs GSPO 平滑对齐 |
| [`ch11/audio`](ch11/audio/MANIFEST.json) | 10 | `codes.chapters.ch11.examples.generate_ch11_audio --check` / `--guide` | 真实双语多说话人对话：200 ms vs 1200 ms 接话、回馈词续说 vs 误打断、真打断退让、回声自打断与 440 Hz Prefill |
| [`ch12/audio`](ch12/audio/MANIFEST.json) | 6 | `codes.chapters.ch12.examples.generate_ch12_audio --check` / `--guide` | 真实 16 kHz 原声、5% 丢包零填充 vs 线性 PLC、蓝牙 HFP 8 kHz、PSTN 3.4 kHz 与回声泄漏 |
| [`ch13/audio`](ch13/audio/MANIFEST.json) | 8 | `codes.chapters.ch13.examples.generate_ch13_audio --check` / `--guide` | FP32 真实人声参考、混合精度 vs 全 INT4 声码器蜂鸣、W4A8/W4A4 擦音与 2 步 MeanFlow |
| [`ch15/audio`](ch15/audio/MANIFEST.json) | 8 | `codes.chapters.ch15.examples.generate_ch15_audio --check` / `--guide` | 带噪混响真实人声、激进降噪音乐噪声、观测叠加、FOA 双耳 $\pm 45^\circ$ vs 单声道坍缩与 2/12 ms 梳状滤波 |
| [`ch16/audio`](ch16/audio/MANIFEST.json) | 6 | `codes.chapters.ch16.examples.generate_ch16_audio --check` / `--guide` | 真实男声参考短语、低码率离散蜂鸣、无/有 $\sigma$-VAE 连续漂移对比与 2/8 步离散扩散 |
| [`ch17/audio`](ch17/audio/MANIFEST.json) | 8 | `codes.chapters.ch17.examples.generate_ch17_audio --check` / `--guide` | 真实人声参考（`en_female_clean.wav`）、局部拼接篡改、高频对抗与提示注入、波形 vs 潜空间水印与声纹匿名 |
| [`ch18/audio`](ch18/audio/MANIFEST.json) | 4 | `codes.chapters.ch18.examples.generate_ch18_audio --check` / `--guide` | 数字人口型同步 vs 120 ms 滞后、机械臂接触撞击声与车间噪声下 VoiceGuard 急停 |
| [`ch19/audio`](ch19/audio/MANIFEST.json) | 10 | `codes.chapters.ch19.examples.generate_ch19_audio --check` / `--guide` | 普通话四声低码率坍塌、口吃与构音障碍、干咳/哮鸣、鸟鸣混叠与轴承 BPFO 故障 |

注：全部 18 套生成器均原生支持 `--guide --lang zh` 与 `--lang en` 双语导听。

除上述基于 18 段真实音频母源衍生的 112 段确定性对照音频外，仓库还在 [`assets/audio/real_voice/`](../../assets/audio/real_voice/MANIFEST.json) 随仓打包 9 段 LibriVox 真实真人语音切片（合计 `0.66 MiB`，Public Domain Mark 1.0），并在 [`assets/audio/v2/`](../../assets/audio/v2/README.md) 随仓提供 23 段 Audio Pack v2 专有教学 WAV（[`MANIFEST_V2.json`](../../assets/audio/v2/MANIFEST_V2.json) 索引 37 段含 14 复用真实母源），全仓随仓 WAV 合计 **162 段**（18 段真实母源 + 9 段 LibriVox 切片 + 112 段章节对照 + 23 段 Audio Pack v2 专有教学 WAV），分别由 [`scripts/audit_audio_inventory.py`](../../scripts/audit_audio_inventory.py) 与 [`scripts/audit_audio_v2.py`](../../scripts/audit_audio_v2.py) 离线审计。在此基础上，[`ch00/THIRD_PARTY.md`](ch00/THIRD_PARTY.md) 与 [手册 05](ch00/research/05_exercises_audio_and_labs.md) 还定义了 16 段计划入库的 CC0 / CC-BY-4.0 真实短语音锚点六字段溯源准入规范。

本仓库另配 14 枚免安装双语离线交互工具（6 个综合浏览器实验室 + 8 枚章节微模拟器），其中 **9 枚含音频/Audio Pack v2 听诊条**（Lab 1/3/4/5/6 与 Sim-01/02/13/16），全部支持 `?embed=1&tab=<name>`，详见 [`assets/readme/lab/README.md`](../../assets/readme/lab/README.md)。Lab 5 分为 4 个聚焦标签页，Lab 6 分为 `6A / 6B` 2 个聚焦标签页，可在浏览器端直接试听并触发关键失效反例。

> **试听安全提示**：试听前请先调低设备音量并关闭系统自动响度均衡；多声道或双耳样本（如 `ch11`、`ch15`）建议佩戴耳机核对左右声像，避免播放器自动混缩为单声道。

## Layer-2 研究手册、268 仓上游索引与双重许可

- **8 篇 Layer-2 源码与实战手册（`HB-00`–`HB-07`）**：[`ch00/research/README.md`](ch00/research/README.md)——含 [HB-05 338 道练习、18 段真实母源 / 112 段 WAV 与 14 枚离线交互工具指南](ch00/research/05_exercises_audio_and_labs.md)、[HB-06 88 语料 / 88 基准 / 17 闭源系统 / 定量矩阵与 `L01–L29` 许可审计](ch00/research/06_benchmarks_errata_and_licenses.md)，以及 [HB-07 端到端全双工 Voice Agent 与全模态微调实战](ch00/research/07_capstone_voice_agent_and_omni_sft.md)。
- **算法覆盖矩阵与第三方许可边界**：[`ch00/COVERAGE.md`](ch00/COVERAGE.md) · [`ch00/THIRD_PARTY.md`](ch00/THIRD_PARTY.md)。
- **268 仓上游锁表（9 大领域、5 级许可，2026-12-25）与本地隔离说明**：[`ch00/SOURCES.lock.json`](ch00/SOURCES.lock.json) · [`ch00/upstream/README.md`](ch00/upstream/README.md)——268 仓（259 GitHub + 9 Hugging Face）100% 锁定实测 40 位提交摘要（覆盖 Cat 1–Cat 9）；默认可拉取 **201 仓**（`permissive` 197 + `weak_copyleft` 4），**67 仓**须显式授权，含 **`strong_copyleft`** 层（2 仓 GPL/AGPL-3.0：`seed-vc`、`unsloth`，传 `--allow-copyleft`）与 `non_commercial_research` 层（65 仓，传 `--allow-non-commercial`）。
- **插图（169 对 PNG + 45 对教学 SVG）、站点（61 活页/站 + 28 份旧章号重定向 = 89 HTML）与 PDF 构建工具链**：[`scripts/README.md`](../../scripts/README.md) · [`reports/snapshots/2026-12.json`](../../reports/snapshots/2026-12.json)。

**双重许可**：本目录原创数值核、实验脚本与测试采用 **MIT 许可证**（[`LICENSE`](../../LICENSE)）；教材正文、研究手册与教学插图采用 **CC BY-NC-SA 4.0 许可证**（[`LICENSE-DOCS`](../../LICENSE-DOCS)）。所有第三方上游仓库、权重与公开语料均保留其原始许可，不经由本仓库重新许可。
