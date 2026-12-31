# 开源旗舰模型真实配置文件标本库（`assets/configs/specimens/`）

🌐 **简体中文** ｜ [English](README_EN.md)

本目录收录 **20 组（共 25 个文件、总计 `91,720 B`）** 匿名可复现的上游 Hugging Face 与 GitHub 真实模型配置文件，全部登记于 [`CONFIGS_MANIFEST.json`](CONFIGS_MANIFEST.json)（核验日期 `2026-12-28`，严格控制在 `122,880 B` 预算上限以内）。每组标本均锁定上游 `repo_id`、`commit_sha`、精确字节数、`sha256`、音频帧率、四层许可口径与典型部署真坑，直接驱动静态课程站架构图鉴工作台（`architectures.html`）的 **HF Config Diff 抽屉** 与 [手册 00（HB-00）](../../../codes/chapters/ch00/research/README.md) §3.3 的架构对比分析。

## 20 组（25 文件）配置标本清单

| 编号 | 模型名称 | 上游仓库与锁定 SHA | 入仓文件 | 音频帧率 | 许可与隔离标注 | 关联章节 |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| `#01` | Qwen3-Omni-30B-A3B-Instruct | `Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822` | [`01_qwen3_omni_config.json`](01_qwen3_omni_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 12 / 13` |
| `#02` | Qwen2.5-Omni-7B | `Qwen/Qwen2.5-Omni-7B@ae9e1690543f` | [`02_qwen2_5_omni_config.json`](02_qwen2_5_omni_config.json) | `25.0 Hz` | `Apache-2.0` | `Ch 12 / 35` |
| `#03` | Whisper-large-v3-turbo | `openai/whisper-large-v3-turbo@41f01f3fe87f` | [`03_whisper_large_v3_turbo_config.json`](03_whisper_large_v3_turbo_config.json) | `50.0 Hz` | `MIT` | `Ch 07` |
| `#04` | Parakeet-TDT-0.6B-v3 | `nvidia/parakeet-tdt-0.6b-v3@541d1f99c6b0` | [`04_parakeet_tdt_0_6b_v3_config.json`](04_parakeet_tdt_0_6b_v3_config.json) | `12.5 Hz` | `CC-BY-4.0` | `Ch 06 / 07` |
| `#05` | MiniCPM-o 4.5 | `openbmb/MiniCPM-o-4_5@fb09628e98b1` | [`05_minicpm_o_4_5_config.json`](05_minicpm_o_4_5_config.json) | `10.0 Hz` | `Apache-2.0` | `Ch 14 / 19` |
| `#06` | Phi-4-multimodal-instruct | `microsoft/Phi-4-multimodal-instruct@93f923e1a772` | [`06_phi4_multimodal_config.json`](06_phi4_multimodal_config.json) | `12.5 Hz` | `MIT` | `Ch 14 / 23` |
| `#07` | Voxtral-Mini-3B-2507 | `mistralai/Voxtral-Mini-3B-2507@3060fe34b35b` | [`07_voxtral_mini_3b_2507_config.json`](07_voxtral_mini_3b_2507_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 07 / 14` |
| `#08` | Kyutai Mimi 12.5 Hz Codec | `kyutai/mimi@89091b3e466e` | [`08_kyutai_mimi_config.json`](08_kyutai_mimi_config.json) | `12.5 Hz` | `CC-BY-4.0` | `Ch 17 / 19` |
| `#09` | SenseVoiceSmall（FunASR 双文件） | `FunAudioLLM/SenseVoiceSmall@af041d3fdb11` | [`09_sensevoice_small_config.yaml`](09_sensevoice_small_config.yaml)、[`09_sensevoice_small_configuration.json`](09_sensevoice_small_configuration.json) | `16.67 Hz` | `MIT`（代码）/ `FunASR-Model-License-v1.1`（权重） | `Ch 07` |
| `#10` | Audio Flamingo 3（HF） | `nvidia/audio-flamingo-3-hf@7d4bae64ee29` | [`10_audio_flamingo_3_config.json`](10_audio_flamingo_3_config.json) | `25.0 Hz` | `NVIDIA-OneWay-Noncommercial`（`nc_isolated: true`） | `Ch 13 / 15` |
| `#11` | Qwen2-Audio-7B-Instruct | `Qwen/Qwen2-Audio-7B-Instruct@0a095220c30b` | [`11_qwen2_audio_7b_config.json`](11_qwen2_audio_7b_config.json) | `25.0 Hz` | `Apache-2.0` | `Ch 10 / 24` |
| `#12` | Microsoft VibeVoice-1.5B | `microsoft/VibeVoice-1.5B@c00898d257e6` | [`12_vibevoice_1_5b_config.json`](12_vibevoice_1_5b_config.json) | `7.5 Hz` | `MIT` | `Ch 17 / 35` |
| `#13` | Step-Audio-2-mini | `stepfun-ai/Step-Audio-2-mini@e36fdd5d71e0` | [`13_step_audio_2_mini_config.json`](13_step_audio_2_mini_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 13` |
| `#14` | Kimi-Audio-7B-Instruct | `moonshotai/Kimi-Audio-7B-Instruct@9a82a84c37ad` | [`14_kimi_audio_7b_config.json`](14_kimi_audio_7b_config.json) | `12.5 Hz` | `MIT` | `Ch 13` |
| `#15` | MiMo-Audio-7B-Instruct（双文件） | `XiaomiMiMo/MiMo-Audio-7B-Instruct@8a2c84e1762c` | [`15_mimo_audio_7b_config.json`](15_mimo_audio_7b_config.json)、[`15_mimo_audio_7b_tokenizer_config.json`](15_mimo_audio_7b_tokenizer_config.json) | `6.25 Hz` | `MIT` | `Ch 13` |
| `#16` | Qwen3-ASR-1.7B（双文件） | `Qwen/Qwen3-ASR-1.7B@7278e1e70fe2` | [`16_qwen3_asr_1_7b_config.json`](16_qwen3_asr_1_7b_config.json)、[`16_qwen3_asr_chat_template.json`](16_qwen3_asr_chat_template.json) | `12.5 Hz` | `Apache-2.0` | `Ch 07 / 08` |
| `#17` | Fun-Audio-Chat-8B（双文件） | `FunAudioLLM/Fun-Audio-Chat-8B@7bf72dc7c705` | [`17_fun_audio_chat_8b_config.json`](17_fun_audio_chat_8b_config.json)、[`17_fun_audio_chat_template.jinja`](17_fun_audio_chat_template.jinja) | `5.0 Hz` | `Apache-2.0` | `Ch 20 / 21` |
| `#18` | Voxtral-Mini-4B-Realtime-2602 | `mistralai/Voxtral-Mini-4B-Realtime-2602@8160ae27f747` | [`18_voxtral_mini_4b_realtime_2602_config.json`](18_voxtral_mini_4b_realtime_2602_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 07 / 18` |
| `#19` | Qwen3-TTS-12Hz-1.7B-Base（双文件） | `Qwen/Qwen3-TTS-12Hz-1.7B-Base@fd4b25438912` | [`19_qwen3_tts_12hz_1_7b_config.json`](19_qwen3_tts_12hz_1_7b_config.json)、[`19_qwen3_tts_12hz_tokenizer_config.json`](19_qwen3_tts_12hz_tokenizer_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 17 / 35` |
| `#20` | Whisper-Flamingo AVSR（GitHub YAML） | `roudimit/whisper-flamingo@a0e7e47f9ab6` | [`20_whisper_flamingo_av_en_xlarge.yaml`](20_whisper_flamingo_av_en_xlarge.yaml) | `50.0 Hz` | `BSD-3-Clause`（代码/配置）/ `CC-BY-NC-4.0`（上游 AV-HuBERT 权重） | `Ch 09` |

## 2 项门控仓库排除清单（`gated_exclusions`）

凡匿名拉取 `config.json` 返回 `HTTP 401` 的门控模型一律不入仓，仅在清单中留存审计记录，并在 [HB-00](../../../codes/chapters/ch00/research/README.md) §3.3 提供读者自行登录后的核验命令：

| 上游仓库 | 锁定 SHA | 门控类型 | 许可 | 匿名访问状态与处理策略 |
| :--- | :--- | :--- | :--- | :--- |
| `google/gemma-3n-E4B-it` | `c1221e9c62e3` | 人工门控（`manual`） | `gemma` | 匿名拉取 `config.json` 返回 `HTTP 401`，不入仓 |
| `nvidia/personaplex-7b-v1` | `fdaf4090a61c` | 自动门控（`auto`） | `nvidia-open-model-license` | 匿名拉取 `config.json` 返回 `HTTP 401`，不入仓 |

## 与 HF Config Diff 抽屉联动

- 静态课程站构建脚本（[`scripts/build_site.py`](../../../scripts/build_site.py) / [`scripts/build_site_en.py`](../../../scripts/build_site_en.py)）直接消费 [`CONFIGS_MANIFEST.json`](CONFIGS_MANIFEST.json)，在架构图鉴工作台（`architectures.html`）中提供交互式 **HF Config Diff 抽屉**，支持任意两款模型并排对照音频帧率、编码器层数、位置编码、特殊 Token 模板与 `trust_remote_code` 风险。
- 高频工程真坑标本示例：
  - `#01` vs `#02`：Qwen3-Omni（`12.5 Hz`、`position_id_per_seconds=13`、交错 TMRoPE `[24,20,20]`）与 Qwen2.5-Omni（`25.0 Hz`、非交错 `[16,24,24]`）的跨代不兼容差异；
  - `#09` SenseVoiceSmall：HF 仓无 `config.json`，仅含 FunASR `config.yaml` + ModelScope `configuration.json`，且代码与权重许可分离；
  - `#10` Audio Flamingo 3：标注 `nc_isolated: true` 的非商业权重许可警示；
  - `#14` Kimi-Audio-7B：`model_type: null` 导致的原生 `AutoConfig` 解析失败陷阱。

## 关联入口

- 配置标本清单：[`CONFIGS_MANIFEST.json`](CONFIGS_MANIFEST.json)
- 源码剖析与配置标本总索引：[HB-00 §3.3](../../../codes/chapters/ch00/research/README.md)
- 上游 278 仓四层许可锁表：[`SOURCES.lock.json`](../../../codes/chapters/ch00/SOURCES.lock.json)
