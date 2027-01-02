# 开源旗舰模型真实配置文件标本库（`assets/configs/specimens/`）

🌐 **简体中文** ｜ [English](README_EN.md)

本目录收录 **44 组（共 49 个文件、总计 `197,728 B`）** 匿名可复现的上游 Hugging Face 与 GitHub 真实模型配置文件，全部登记于 [`CONFIGS_MANIFEST.json`](CONFIGS_MANIFEST.json)（核验日期 `2026-12-25`，严格控制在 `262,144 B` 预算上限以内）。每组标本均锁定上游 `repo_id`、`commit_sha`、精确字节数、`sha256`、音频帧率、四层许可口径与典型部署真坑，直接驱动静态课程站架构图鉴工作台（`architectures.html`）的 **HF Config Diff 抽屉** 与 [手册 00（HB-00）](../../../codes/chapters/ch00/research/README.md) §3.3 的架构对比分析。

## 44 组（49 文件）配置标本清单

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
| `#09` | SenseVoiceSmall (FunASR YAML + Configuration) | `FunAudioLLM/SenseVoiceSmall@af041d3fdb11` | [`09_sensevoice_small_config.yaml`](09_sensevoice_small_config.yaml)、[`09_sensevoice_small_configuration.json`](09_sensevoice_small_configuration.json) | `16.67 Hz` | `MIT (code) / FunASR-Model-License-v1.1 (weights)` | `Ch 07` |
| `#10` | Audio Flamingo 3 (HF · 🔒NC) | `nvidia/audio-flamingo-3-hf@7d4bae64ee29` | [`10_audio_flamingo_3_config.json`](10_audio_flamingo_3_config.json) | `25.0 Hz` | `NVIDIA-OneWay-Noncommercial (NC)`（`nc_isolated: true`） | `Ch 13 / 15` |
| `#11` | Qwen2-Audio-7B-Instruct | `Qwen/Qwen2-Audio-7B-Instruct@0a095220c30b` | [`11_qwen2_audio_7b_config.json`](11_qwen2_audio_7b_config.json) | `25.0 Hz` | `Apache-2.0` | `Ch 10 / 24` |
| `#12` | Microsoft VibeVoice-1.5B | `microsoft/VibeVoice-1.5B@c00898d257e6` | [`12_vibevoice_1_5b_config.json`](12_vibevoice_1_5b_config.json) | `7.5 Hz` | `MIT` | `Ch 17 / 35` |
| `#13` | Step-Audio-2-mini | `stepfun-ai/Step-Audio-2-mini@e36fdd5d71e0` | [`13_step_audio_2_mini_config.json`](13_step_audio_2_mini_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 13` |
| `#14` | Kimi-Audio-7B-Instruct (model_type: null 真坑) | `moonshotai/Kimi-Audio-7B-Instruct@9a82a84c37ad` | [`14_kimi_audio_7b_config.json`](14_kimi_audio_7b_config.json) | `12.5 Hz` | `MIT` | `Ch 13` |
| `#15` | MiMo-Audio-7B-Instruct (Patch-LLM) | `XiaomiMiMo/MiMo-Audio-7B-Instruct@8a2c84e1762c` | [`15_mimo_audio_7b_config.json`](15_mimo_audio_7b_config.json)、[`15_mimo_audio_7b_tokenizer_config.json`](15_mimo_audio_7b_tokenizer_config.json) | `6.25 Hz` | `MIT` | `Ch 13` |
| `#16` | Qwen3-ASR-1.7B (+ chat_template.json) | `Qwen/Qwen3-ASR-1.7B@7278e1e70fe2` | [`16_qwen3_asr_1_7b_config.json`](16_qwen3_asr_1_7b_config.json)、[`16_qwen3_asr_chat_template.json`](16_qwen3_asr_chat_template.json) | `12.5 Hz` | `Apache-2.0` | `Ch 07 / 08` |
| `#17` | Fun-Audio-Chat-8B (+ chat_template.jinja) | `FunAudioLLM/Fun-Audio-Chat-8B@7bf72dc7c705` | [`17_fun_audio_chat_8b_config.json`](17_fun_audio_chat_8b_config.json)、[`17_fun_audio_chat_template.jinja`](17_fun_audio_chat_template.jinja) | `5.0 Hz` | `Apache-2.0` | `Ch 20 / 21` |
| `#18` | Voxtral-Mini-4B-Realtime-2602 | `mistralai/Voxtral-Mini-4B-Realtime-2602@8160ae27f747` | [`18_voxtral_mini_4b_realtime_2602_config.json`](18_voxtral_mini_4b_realtime_2602_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 07 / 18` |
| `#19` | Qwen3-TTS-12Hz-1.7B-Base (+ tokenizer_config.json) | `Qwen/Qwen3-TTS-12Hz-1.7B-Base@fd4b25438912` | [`19_qwen3_tts_12hz_1_7b_config.json`](19_qwen3_tts_12hz_1_7b_config.json)、[`19_qwen3_tts_12hz_tokenizer_config.json`](19_qwen3_tts_12hz_tokenizer_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 17 / 35` |
| `#20` | Whisper-Flamingo AVSR (GitHub YAML) | `roudimit/whisper-flamingo@a0e7e47f9ab6` | [`20_whisper_flamingo_av_en_xlarge.yaml`](20_whisper_flamingo_av_en_xlarge.yaml) | `50.0 Hz` | `BSD-3-Clause (code/config) / CC-BY-NC-4.0 (upstream AV-HuBERT weights)` | `Ch 09` |
| `#21` | Gemma-4-12B-it | `google/gemma-4-12B-it@43c9d014b231` | [`21_gemma4_12b_it_config.json`](21_gemma4_12b_it_config.json) | `25.0 Hz` | `Apache-2.0` | `Ch 04 / 13` |
| `#22` | Gemma-4-E2B-it | `google/gemma-4-E2B-it@4adf15748de9` | [`22_gemma4_e2b_it_config.json`](22_gemma4_e2b_it_config.json) | `25.0 Hz` | `Apache-2.0` | `Ch 04 / 14 / 22` |
| `#23` | Gemma-4-E4B-it | `google/gemma-4-E4B-it@4ecc2ba63bca` | [`23_gemma4_e4b_it_config.json`](23_gemma4_e4b_it_config.json) | `25.0 Hz` | `Apache-2.0` | `Ch 14 / 22` |
| `#24` | Gemma-4-26B-A4B-it (Vision-Text MoE Control) | `google/gemma-4-26B-A4B-it@4d7ae4984b7d` | [`24_gemma4_26b_a4b_it_config.json`](24_gemma4_26b_a4b_it_config.json) | `无 / 可变` | `Apache-2.0` | `Ch 13` |
| `#25` | ZONOS3-Small | `Zyphra/ZONOS3-Small@39209811e793` | [`25_zonos3_small_config.json`](25_zonos3_small_config.json) | `15.0 Hz` | `Apache-2.0` | `Ch 12 / 17 / 35` |
| `#26` | ZONOS3-Mini | `Zyphra/ZONOS3-Mini@8843977b1f33` | [`26_zonos3_mini_config.json`](26_zonos3_mini_config.json) | `15.0 Hz` | `Apache-2.0` | `Ch 17 / 35` |
| `#27` | LFM3-Omni-2B | `LiquidAI/LFM3-Omni-2B@481be81f08f3` | [`27_lfm3_omni_2b_config.json`](27_lfm3_omni_2b_config.json) | `12.5 Hz` | `LFM-Open-License-v1.0` | `Ch 12 / 14 / 19` |
| `#28` | LFM3-Audio-2B | `LiquidAI/LFM3-Audio-2B@58b8831d765f` | [`28_lfm3_audio_2b_config.json`](28_lfm3_audio_2b_config.json) | `12.5 Hz` | `LFM-Open-License-v1.0` | `Ch 12 / 19` |
| `#29` | Ming-flash-omni-2.0 | `inclusionAI/Ming-flash-omni-2.0@c1ed5565e64e` | [`29_ming_flash_omni_2_0_config.json`](29_ming_flash_omni_2_0_config.json) | `25.0 Hz` | `MIT` | `Ch 13 / 22` |
| `#30` | LongCat-Flash-Omni | `meituan-longcat/LongCat-Flash-Omni@f65b9038a559` | [`30_longcat_flash_omni_config.json`](30_longcat_flash_omni_config.json) | `无 / 可变` | `MIT` | `Ch 13 / 22` |
| `#31` | Audio Flamingo Next (HF) | `nvidia/audio-flamingo-next-hf@5634886e2615` | [`31_audio_flamingo_next_config.json`](31_audio_flamingo_next_config.json) | `25.0 Hz` | `NVIDIA-OneWay-Noncommercial`（`nc_isolated: true`） | `Ch 10 / 15` |
| `#32` | NVIDIA-NemotronLabs-VoiceChat-11B | `nvidia/NVIDIA-NemotronLabs-VoiceChat-11B@443794ea956e` | [`32_nemotron_voicechat_11b_config.json`](32_nemotron_voicechat_11b_config.json) | `12.5 Hz` | `OpenMDW-1.1` | `Ch 18 / 19 / 21` |
| `#33` | Canary-Qwen-2.5B | `nvidia/canary-qwen-2.5b@b1469e1bba1c` | [`33_canary_qwen_2_5b_config.json`](33_canary_qwen_2_5b_config.json) | `12.5 Hz` | `CC-BY-4.0` | `Ch 07 / 10` |
| `#34` | Voxtral-Small-24B-2507 | `mistralai/Voxtral-Small-24B-2507@da5b42409f27` | [`34_voxtral_small_24b_2507_config.json`](34_voxtral_small_24b_2507_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 07 / 14` |
| `#35` | VITA-Audio-Plus-Vanilla | `VITA-MLLM/VITA-Audio-Plus-Vanilla@0d719165a4d1` | [`35_vita_audio_plus_vanilla_config.json`](35_vita_audio_plus_vanilla_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 17 / 19` |
| `#36` | Uni-MoE-2.0-Omni | `HIT-TMG/Uni-MoE-2.0-Omni@e4bdc0346ccd` | [`36_uni_moe_2_0_omni_config.json`](36_uni_moe_2_0_omni_config.json) | `10.0 Hz` | `Apache-2.0` | `Ch 12 / 13` |
| `#37` | Baichuan-Omni-1.5 | `baichuan-inc/Baichuan-Omni-1d5@0b86202f48ec` | [`37_baichuan_omni_1d5_config.json`](37_baichuan_omni_1d5_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 13 / 17` |
| `#38` | GLM-4-Voice-9B | `zai-org/glm-4-voice-9b@352e5a640634` | [`38_glm_4_voice_9b_config.json`](38_glm_4_voice_9b_config.json) | `12.5 Hz` | `GLM-4-Voice-License` | `Ch 17 / 19` |
| `#39` | LLaMA-Omni2-7B | `ictnlp/LLaMA-Omni2-7B@50291b445539` | [`39_llama_omni2_7b_config.json`](39_llama_omni2_7b_config.json) | `10.0 Hz` | `Apache-2.0 (code) / Non-Commercial Academic (weights)`（`nc_isolated: true`） | `Ch 17 / 19` |
| `#40` | Ola-7B | `THUdyh/Ola-7b@d2fcaa533792` | [`40_ola_7b_config.json`](40_ola_7b_config.json) | `5.0 Hz` | `Apache-2.0` | `Ch 05 / 10 / 14` |
| `#41` | DeSTA2.5-Audio-Llama-3.1-8B | `DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B@d8bd0f5e867e` | [`41_desta2_5_audio_llama3_1_8b_config.json`](41_desta2_5_audio_llama3_1_8b_config.json) | `无 / 可变` | `Llama-3.1-Community-License` | `Ch 10 / 11 / 24` |
| `#42` | Ultravox-v0.6-Llama-3.3-70B | `fixie-ai/ultravox-v0_6-llama-3_3-70b@f64faf852adc` | [`42_ultravox_v0_6_llama3_3_70b_config.json`](42_ultravox_v0_6_llama3_3_70b_config.json) | `6.25 Hz` | `MIT (adapter) / Llama-3.3-Community-License (base LLM)` | `Ch 14 / 21` |
| `#43` | Step-Audio-EditX | `stepfun-ai/Step-Audio-EditX@5fe2f8a05c23` | [`43_step_audio_editx_config.json`](43_step_audio_editx_config.json) | `41.67 Hz` | `Apache-2.0` | `Ch 17 / 35` |
| `#44` | Step-Audio-Chat (130B) | `stepfun-ai/Step-Audio-Chat@e0335e2510b2` | [`44_step_audio_chat_config.json`](44_step_audio_chat_config.json) | `41.67 Hz` | `Apache-2.0` | `Ch 13 / 22` |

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
  - `#10` Audio Flamingo 3 / `#31` Audio Flamingo Next / `#39` LLaMA-Omni2-7B：标注 `nc_isolated: true` 的非商业权重许可警示；
  - `#14` Kimi-Audio-7B / `#30` LongCat-Flash-Omni：`model_type: null` 导致的原生 `AutoConfig` 解析失败陷阱；
  - `#21`–`#24` Gemma-4 家族：同属 `gemma4` 家族但 `#21` 走无编码器 640 采样点波形切块、`#22/#23` 走 12 层严格因果 Conformer（`right=0`）、`#24` 原厂 `audio_config: null`（纯视觉-文本 MoE 对照标本）。

## 关联入口

- 配置标本清单：[`CONFIGS_MANIFEST.json`](CONFIGS_MANIFEST.json)
- 源码剖析与配置标本总索引：[HB-00 §3.3](../../../codes/chapters/ch00/research/README.md)
- 上游 278 仓四层许可锁表：[`SOURCES.lock.json`](../../../codes/chapters/ch00/SOURCES.lock.json)
