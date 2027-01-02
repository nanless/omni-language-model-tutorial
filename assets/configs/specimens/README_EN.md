# Open-Source Flagship Model Configuration Specimens (`assets/configs/specimens/`)

🌐 [简体中文](README.md) ｜ **English**

This directory preserves **44 groups (49 files, `197,728 B` total)** of anonymously reproducible upstream Hugging Face and GitHub model configuration files, all registered in [`CONFIGS_MANIFEST.json`](CONFIGS_MANIFEST.json) (verified `2026-12-25`, strictly within the `262,144 B` repository budget). Each specimen pins its upstream `repo_id`, `commit_sha`, exact byte size, `sha256`, audio frame rate, four-layer license policy, and real deployment pitfalls, directly feeding the **HF Config Diff drawer** in the interactive Architecture Atlas ([`site_en/architectures.html`](../../../site_en/architectures.html)), the master specimen table in [HB-00 §3.3](../../../codes/chapters/ch00/research_en/README.md), and the flagship Thinker configuration comparisons in [HB-02](../../../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md).

## 44 Specimen Groups (49 Files)

| No. | Model Name | Upstream Repo & Pinned SHA | Local Specimen File(s) | Audio Rate | License & Isolation | Chapters |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| `#01` | Qwen3-Omni-30B-A3B-Instruct | `Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822` | [`01_qwen3_omni_config.json`](01_qwen3_omni_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 12 / 13` |
| `#02` | Qwen2.5-Omni-7B | `Qwen/Qwen2.5-Omni-7B@ae9e1690543f` | [`02_qwen2_5_omni_config.json`](02_qwen2_5_omni_config.json) | `25.0 Hz` | `Apache-2.0` | `Ch 12 / 35` |
| `#03` | Whisper-large-v3-turbo | `openai/whisper-large-v3-turbo@41f01f3fe87f` | [`03_whisper_large_v3_turbo_config.json`](03_whisper_large_v3_turbo_config.json) | `50.0 Hz` | `MIT` | `Ch 07` |
| `#04` | Parakeet-TDT-0.6B-v3 | `nvidia/parakeet-tdt-0.6b-v3@541d1f99c6b0` | [`04_parakeet_tdt_0_6b_v3_config.json`](04_parakeet_tdt_0_6b_v3_config.json) | `12.5 Hz` | `CC-BY-4.0` | `Ch 06 / 07` |
| `#05` | MiniCPM-o 4.5 | `openbmb/MiniCPM-o-4_5@fb09628e98b1` | [`05_minicpm_o_4_5_config.json`](05_minicpm_o_4_5_config.json) | `10.0 Hz` | `Apache-2.0` | `Ch 14 / 19` |
| `#06` | Phi-4-multimodal-instruct | `microsoft/Phi-4-multimodal-instruct@93f923e1a772` | [`06_phi4_multimodal_config.json`](06_phi4_multimodal_config.json) | `12.5 Hz` | `MIT` | `Ch 14 / 23` |
| `#07` | Voxtral-Mini-3B-2507 | `mistralai/Voxtral-Mini-3B-2507@3060fe34b35b` | [`07_voxtral_mini_3b_2507_config.json`](07_voxtral_mini_3b_2507_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 07 / 14` |
| `#08` | Kyutai Mimi 12.5 Hz Codec | `kyutai/mimi@89091b3e466e` | [`08_kyutai_mimi_config.json`](08_kyutai_mimi_config.json) | `12.5 Hz` | `CC-BY-4.0` | `Ch 17 / 19` |
| `#09` | SenseVoiceSmall (FunASR YAML + Configuration) | `FunAudioLLM/SenseVoiceSmall@af041d3fdb11` | [`09_sensevoice_small_config.yaml`](09_sensevoice_small_config.yaml), [`09_sensevoice_small_configuration.json`](09_sensevoice_small_configuration.json) | `16.67 Hz` | `MIT (code) / FunASR-Model-License-v1.1 (weights)` | `Ch 07` |
| `#10` | Audio Flamingo 3 (HF · NC) | `nvidia/audio-flamingo-3-hf@7d4bae64ee29` | [`10_audio_flamingo_3_config.json`](10_audio_flamingo_3_config.json) | `25.0 Hz` | `NVIDIA-OneWay-Noncommercial (NC)` (`nc_isolated: true`) | `Ch 13 / 15` |
| `#11` | Qwen2-Audio-7B-Instruct | `Qwen/Qwen2-Audio-7B-Instruct@0a095220c30b` | [`11_qwen2_audio_7b_config.json`](11_qwen2_audio_7b_config.json) | `25.0 Hz` | `Apache-2.0` | `Ch 10 / 24` |
| `#12` | Microsoft VibeVoice-1.5B | `microsoft/VibeVoice-1.5B@c00898d257e6` | [`12_vibevoice_1_5b_config.json`](12_vibevoice_1_5b_config.json) | `7.5 Hz` | `MIT` | `Ch 17 / 35` |
| `#13` | Step-Audio-2-mini | `stepfun-ai/Step-Audio-2-mini@e36fdd5d71e0` | [`13_step_audio_2_mini_config.json`](13_step_audio_2_mini_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 13` |
| `#14` | Kimi-Audio-7B-Instruct (model_type: null Pitfall) | `moonshotai/Kimi-Audio-7B-Instruct@9a82a84c37ad` | [`14_kimi_audio_7b_config.json`](14_kimi_audio_7b_config.json) | `12.5 Hz` | `MIT` | `Ch 13` |
| `#15` | MiMo-Audio-7B-Instruct (Patch-LLM) | `XiaomiMiMo/MiMo-Audio-7B-Instruct@8a2c84e1762c` | [`15_mimo_audio_7b_config.json`](15_mimo_audio_7b_config.json), [`15_mimo_audio_7b_tokenizer_config.json`](15_mimo_audio_7b_tokenizer_config.json) | `6.25 Hz` | `MIT` | `Ch 13` |
| `#16` | Qwen3-ASR-1.7B (+ chat_template.json) | `Qwen/Qwen3-ASR-1.7B@7278e1e70fe2` | [`16_qwen3_asr_1_7b_config.json`](16_qwen3_asr_1_7b_config.json), [`16_qwen3_asr_chat_template.json`](16_qwen3_asr_chat_template.json) | `12.5 Hz` | `Apache-2.0` | `Ch 07 / 08` |
| `#17` | Fun-Audio-Chat-8B (+ chat_template.jinja) | `FunAudioLLM/Fun-Audio-Chat-8B@7bf72dc7c705` | [`17_fun_audio_chat_8b_config.json`](17_fun_audio_chat_8b_config.json), [`17_fun_audio_chat_template.jinja`](17_fun_audio_chat_template.jinja) | `5.0 Hz` | `Apache-2.0` | `Ch 20 / 21` |
| `#18` | Voxtral-Mini-4B-Realtime-2602 | `mistralai/Voxtral-Mini-4B-Realtime-2602@8160ae27f747` | [`18_voxtral_mini_4b_realtime_2602_config.json`](18_voxtral_mini_4b_realtime_2602_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 07 / 18` |
| `#19` | Qwen3-TTS-12Hz-1.7B-Base (+ tokenizer_config.json) | `Qwen/Qwen3-TTS-12Hz-1.7B-Base@fd4b25438912` | [`19_qwen3_tts_12hz_1_7b_config.json`](19_qwen3_tts_12hz_1_7b_config.json), [`19_qwen3_tts_12hz_tokenizer_config.json`](19_qwen3_tts_12hz_tokenizer_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 17 / 35` |
| `#20` | Whisper-Flamingo AVSR (GitHub YAML) | `roudimit/whisper-flamingo@a0e7e47f9ab6` | [`20_whisper_flamingo_av_en_xlarge.yaml`](20_whisper_flamingo_av_en_xlarge.yaml) | `50.0 Hz` | `BSD-3-Clause (code/config) / CC-BY-NC-4.0 (upstream AV-HuBERT weights)` | `Ch 09` |
| `#21` | Gemma-4-12B-it | `google/gemma-4-12B-it@43c9d014b231` | [`21_gemma4_12b_it_config.json`](21_gemma4_12b_it_config.json) | `25.0 Hz` | `Apache-2.0` | `Ch 04 / 13` |
| `#22` | Gemma-4-E2B-it | `google/gemma-4-E2B-it@4adf15748de9` | [`22_gemma4_e2b_it_config.json`](22_gemma4_e2b_it_config.json) | `25.0 Hz` | `Apache-2.0` | `Ch 04 / 14 / 22` |
| `#23` | Gemma-4-E4B-it | `google/gemma-4-E4B-it@4ecc2ba63bca` | [`23_gemma4_e4b_it_config.json`](23_gemma4_e4b_it_config.json) | `25.0 Hz` | `Apache-2.0` | `Ch 14 / 22` |
| `#24` | Gemma-4-26B-A4B-it (Vision-Text MoE Control) | `google/gemma-4-26B-A4B-it@4d7ae4984b7d` | [`24_gemma4_26b_a4b_it_config.json`](24_gemma4_26b_a4b_it_config.json) | `n/a / var` | `Apache-2.0` | `Ch 13` |
| `#25` | ZONOS3-Small | `Zyphra/ZONOS3-Small@39209811e793` | [`25_zonos3_small_config.json`](25_zonos3_small_config.json) | `15.0 Hz` | `Apache-2.0` | `Ch 12 / 17 / 35` |
| `#26` | ZONOS3-Mini | `Zyphra/ZONOS3-Mini@8843977b1f33` | [`26_zonos3_mini_config.json`](26_zonos3_mini_config.json) | `15.0 Hz` | `Apache-2.0` | `Ch 17 / 35` |
| `#27` | LFM3-Omni-2B | `LiquidAI/LFM3-Omni-2B@481be81f08f3` | [`27_lfm3_omni_2b_config.json`](27_lfm3_omni_2b_config.json) | `12.5 Hz` | `LFM-Open-License-v1.0` | `Ch 12 / 14 / 19` |
| `#28` | LFM3-Audio-2B | `LiquidAI/LFM3-Audio-2B@58b8831d765f` | [`28_lfm3_audio_2b_config.json`](28_lfm3_audio_2b_config.json) | `12.5 Hz` | `LFM-Open-License-v1.0` | `Ch 12 / 19` |
| `#29` | Ming-flash-omni-2.0 | `inclusionAI/Ming-flash-omni-2.0@c1ed5565e64e` | [`29_ming_flash_omni_2_0_config.json`](29_ming_flash_omni_2_0_config.json) | `25.0 Hz` | `MIT` | `Ch 13 / 22` |
| `#30` | LongCat-Flash-Omni | `meituan-longcat/LongCat-Flash-Omni@f65b9038a559` | [`30_longcat_flash_omni_config.json`](30_longcat_flash_omni_config.json) | `n/a / var` | `MIT` | `Ch 13 / 22` |
| `#31` | Audio Flamingo Next (HF) | `nvidia/audio-flamingo-next-hf@5634886e2615` | [`31_audio_flamingo_next_config.json`](31_audio_flamingo_next_config.json) | `25.0 Hz` | `NVIDIA-OneWay-Noncommercial` (`nc_isolated: true`) | `Ch 10 / 15` |
| `#32` | NVIDIA-NemotronLabs-VoiceChat-11B | `nvidia/NVIDIA-NemotronLabs-VoiceChat-11B@443794ea956e` | [`32_nemotron_voicechat_11b_config.json`](32_nemotron_voicechat_11b_config.json) | `12.5 Hz` | `OpenMDW-1.1` | `Ch 18 / 19 / 21` |
| `#33` | Canary-Qwen-2.5B | `nvidia/canary-qwen-2.5b@b1469e1bba1c` | [`33_canary_qwen_2_5b_config.json`](33_canary_qwen_2_5b_config.json) | `12.5 Hz` | `CC-BY-4.0` | `Ch 07 / 10` |
| `#34` | Voxtral-Small-24B-2507 | `mistralai/Voxtral-Small-24B-2507@da5b42409f27` | [`34_voxtral_small_24b_2507_config.json`](34_voxtral_small_24b_2507_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 07 / 14` |
| `#35` | VITA-Audio-Plus-Vanilla | `VITA-MLLM/VITA-Audio-Plus-Vanilla@0d719165a4d1` | [`35_vita_audio_plus_vanilla_config.json`](35_vita_audio_plus_vanilla_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 17 / 19` |
| `#36` | Uni-MoE-2.0-Omni | `HIT-TMG/Uni-MoE-2.0-Omni@e4bdc0346ccd` | [`36_uni_moe_2_0_omni_config.json`](36_uni_moe_2_0_omni_config.json) | `10.0 Hz` | `Apache-2.0` | `Ch 12 / 13` |
| `#37` | Baichuan-Omni-1.5 | `baichuan-inc/Baichuan-Omni-1d5@0b86202f48ec` | [`37_baichuan_omni_1d5_config.json`](37_baichuan_omni_1d5_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 13 / 17` |
| `#38` | GLM-4-Voice-9B | `zai-org/glm-4-voice-9b@352e5a640634` | [`38_glm_4_voice_9b_config.json`](38_glm_4_voice_9b_config.json) | `12.5 Hz` | `GLM-4-Voice-License` | `Ch 17 / 19` |
| `#39` | LLaMA-Omni2-7B | `ictnlp/LLaMA-Omni2-7B@50291b445539` | [`39_llama_omni2_7b_config.json`](39_llama_omni2_7b_config.json) | `10.0 Hz` | `Apache-2.0 (code) / Non-Commercial Academic (weights)` (`nc_isolated: true`) | `Ch 17 / 19` |
| `#40` | Ola-7B | `THUdyh/Ola-7b@d2fcaa533792` | [`40_ola_7b_config.json`](40_ola_7b_config.json) | `5.0 Hz` | `Apache-2.0` | `Ch 05 / 10 / 14` |
| `#41` | DeSTA2.5-Audio-Llama-3.1-8B | `DeSTA-ntu/DeSTA2.5-Audio-Llama-3.1-8B@d8bd0f5e867e` | [`41_desta2_5_audio_llama3_1_8b_config.json`](41_desta2_5_audio_llama3_1_8b_config.json) | `n/a / var` | `Llama-3.1-Community-License` | `Ch 10 / 11 / 24` |
| `#42` | Ultravox-v0.6-Llama-3.3-70B | `fixie-ai/ultravox-v0_6-llama-3_3-70b@f64faf852adc` | [`42_ultravox_v0_6_llama3_3_70b_config.json`](42_ultravox_v0_6_llama3_3_70b_config.json) | `6.25 Hz` | `MIT (adapter) / Llama-3.3-Community-License (base LLM)` | `Ch 14 / 21` |
| `#43` | Step-Audio-EditX | `stepfun-ai/Step-Audio-EditX@5fe2f8a05c23` | [`43_step_audio_editx_config.json`](43_step_audio_editx_config.json) | `41.67 Hz` | `Apache-2.0` | `Ch 17 / 35` |
| `#44` | Step-Audio-Chat (130B) | `stepfun-ai/Step-Audio-Chat@e0335e2510b2` | [`44_step_audio_chat_config.json`](44_step_audio_chat_config.json) | `41.67 Hz` | `Apache-2.0` | `Ch 13 / 22` |

## Two Gated Repository Exclusions (`gated_exclusions`)

Gated repositories whose `config.json` returns `HTTP 401` on anonymous fetch are strictly excluded from this directory. Only their audit metadata is recorded in `CONFIGS_MANIFEST.json` and referenced in [HB-00 §3.3](../../../codes/chapters/ch00/research_en/README.md); readers who have obtained upstream access may inspect them directly after signing in with their own Hugging Face credentials:

| Upstream Repo | Pinned SHA | Gate Type | License | Anonymous Fetch Status & Policy |
| :--- | :--- | :--- | :--- | :--- |
| `google/gemma-3n-E4B-it` | `c1221e9c62e3` | Manual (`manual`) | `gemma` | Anonymous `config.json` fetch returns `HTTP 401`; excluded from repo |
| `nvidia/personaplex-7b-v1` | `fdaf4090a61c` | Auto (`auto`) | `nvidia-open-model-license` | Anonymous `config.json` fetch returns `HTTP 401`; excluded from repo |

## Integration with the `architectures.html` HF Config Diff Drawer

- During static site generation ([`scripts/build_site.py`](../../../scripts/build_site.py) / [`scripts/build_site_en.py`](../../../scripts/build_site_en.py)), [`scripts/site_data_bundle.py`](../../../scripts/site_data_bundle.py) compiles [`CONFIGS_MANIFEST.json`](CONFIGS_MANIFEST.json) into `architectures_data.js`, powering the interactive **HF Config Diff drawer** inside the Architecture Atlas (`site/architectures.html` and `site_en/architectures.html`, rendered by [`scripts/site_assets/architectures_app.js`](../../../scripts/site_assets/architectures_app.js)). Readers can compare any two specimens side by side across audio frame rates, encoder depth, positional encodings, special-token templates, `trust_remote_code` flags, and engineering pitfalls, or expand the raw JSON/YAML specimen view.
- Representative high-frequency engineering pitfalls captured in the specimens:
  - `#01` vs. `#02`: cross-generation incompatibility between Qwen3-Omni (`12.5 Hz`, `position_id_per_seconds=13`, interleaved TMRoPE `[24,20,20]`) and Qwen2.5-Omni (`25.0 Hz`, `position_id_per_seconds=25`, non-interleaved `[16,24,24]`);
  - `#09` SenseVoiceSmall: no `config.json` on Hugging Face (`AutoConfig` hits HTTP 404); ships FunASR `config.yaml` + ModelScope `configuration.json` with split code/weight licenses;
  - `#10` Audio Flamingo 3 / `#31` Audio Flamingo Next / `#39` LLaMA-Omni2-7B: flag `nc_isolated: true` for non-commercial weight licenses;
  - `#14` Kimi-Audio-7B / `#30` LongCat-Flash-Omni: omit top-level `model_type` (`null`), causing native `AutoConfig` parsing to fail unless `trust_remote_code` is enabled;
  - `#21`–`#24` Gemma-4 family: spans encoder-free 640-sample waveform patching (`#21`), 12L strictly causal Conformer with `right=0` (`#22/#23`), and a vision-text MoE negative control with `audio_config: null` (`#24`).

## Related Links

- Config specimen manifest: [`CONFIGS_MANIFEST.json`](CONFIGS_MANIFEST.json)
- Master index of 278 locked repos and HF config specimens: [HB-00 §3.3](../../../codes/chapters/ch00/research_en/README.md)
- Flagship Thinker config contract comparisons: [HB-02 · ASR, TTS and Omni-Modal Open-Source Inference Analysis](../../../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)
- Four-layer license lockfile (278 repos): [`SOURCES.lock.json`](../../../codes/chapters/ch00/SOURCES.lock.json)
