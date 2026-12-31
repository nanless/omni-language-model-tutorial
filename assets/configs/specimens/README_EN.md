# Open-Source Flagship Model Configuration Specimens (`assets/configs/specimens/`)

🌐 [简体中文](README.md) ｜ **English**

This directory preserves **20 groups (25 files, `91,720 B` total)** of anonymously reproducible upstream Hugging Face and GitHub model configuration files, all registered in [`CONFIGS_MANIFEST.json`](CONFIGS_MANIFEST.json) (verified `2026-12-28`, strictly within the `122,880 B` repository budget). Each specimen pins its upstream `repo_id`, `commit_sha`, exact byte size, `sha256`, audio frame rate, four-layer license policy, and real deployment pitfalls, directly feeding the **HF Config Diff drawer** in the interactive Architecture Atlas ([`site_en/architectures.html`](../../../site_en/architectures.html)), the master specimen table in [HB-00 §3.3](../../../codes/chapters/ch00/research_en/README.md), and the flagship Thinker configuration comparisons in [HB-02](../../../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md).

## 20 Specimen Groups (25 Files)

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
| `#09` | SenseVoiceSmall (FunASR dual files) | `FunAudioLLM/SenseVoiceSmall@af041d3fdb11` | [`09_sensevoice_small_config.yaml`](09_sensevoice_small_config.yaml), [`09_sensevoice_small_configuration.json`](09_sensevoice_small_configuration.json) | `16.67 Hz` | `MIT` (code) / `FunASR-Model-License-v1.1` (weights) | `Ch 07` |
| `#10` | Audio Flamingo 3 (HF) | `nvidia/audio-flamingo-3-hf@7d4bae64ee29` | [`10_audio_flamingo_3_config.json`](10_audio_flamingo_3_config.json) | `25.0 Hz` | `NVIDIA-OneWay-Noncommercial` (`nc_isolated: true`) | `Ch 13 / 15` |
| `#11` | Qwen2-Audio-7B-Instruct | `Qwen/Qwen2-Audio-7B-Instruct@0a095220c30b` | [`11_qwen2_audio_7b_config.json`](11_qwen2_audio_7b_config.json) | `25.0 Hz` | `Apache-2.0` | `Ch 10 / 24` |
| `#12` | Microsoft VibeVoice-1.5B | `microsoft/VibeVoice-1.5B@c00898d257e6` | [`12_vibevoice_1_5b_config.json`](12_vibevoice_1_5b_config.json) | `7.5 Hz` | `MIT` | `Ch 17 / 35` |
| `#13` | Step-Audio-2-mini | `stepfun-ai/Step-Audio-2-mini@e36fdd5d71e0` | [`13_step_audio_2_mini_config.json`](13_step_audio_2_mini_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 13` |
| `#14` | Kimi-Audio-7B-Instruct | `moonshotai/Kimi-Audio-7B-Instruct@9a82a84c37ad` | [`14_kimi_audio_7b_config.json`](14_kimi_audio_7b_config.json) | `12.5 Hz` | `MIT` | `Ch 13` |
| `#15` | MiMo-Audio-7B-Instruct (dual files) | `XiaomiMiMo/MiMo-Audio-7B-Instruct@8a2c84e1762c` | [`15_mimo_audio_7b_config.json`](15_mimo_audio_7b_config.json), [`15_mimo_audio_7b_tokenizer_config.json`](15_mimo_audio_7b_tokenizer_config.json) | `6.25 Hz` | `MIT` | `Ch 13` |
| `#16` | Qwen3-ASR-1.7B (dual files) | `Qwen/Qwen3-ASR-1.7B@7278e1e70fe2` | [`16_qwen3_asr_1_7b_config.json`](16_qwen3_asr_1_7b_config.json), [`16_qwen3_asr_chat_template.json`](16_qwen3_asr_chat_template.json) | `12.5 Hz` | `Apache-2.0` | `Ch 07 / 08` |
| `#17` | Fun-Audio-Chat-8B (dual files) | `FunAudioLLM/Fun-Audio-Chat-8B@7bf72dc7c705` | [`17_fun_audio_chat_8b_config.json`](17_fun_audio_chat_8b_config.json), [`17_fun_audio_chat_template.jinja`](17_fun_audio_chat_template.jinja) | `5.0 Hz` | `Apache-2.0` | `Ch 20 / 21` |
| `#18` | Voxtral-Mini-4B-Realtime-2602 | `mistralai/Voxtral-Mini-4B-Realtime-2602@8160ae27f747` | [`18_voxtral_mini_4b_realtime_2602_config.json`](18_voxtral_mini_4b_realtime_2602_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 07 / 18` |
| `#19` | Qwen3-TTS-12Hz-1.7B-Base (dual files) | `Qwen/Qwen3-TTS-12Hz-1.7B-Base@fd4b25438912` | [`19_qwen3_tts_12hz_1_7b_config.json`](19_qwen3_tts_12hz_1_7b_config.json), [`19_qwen3_tts_12hz_tokenizer_config.json`](19_qwen3_tts_12hz_tokenizer_config.json) | `12.5 Hz` | `Apache-2.0` | `Ch 17 / 35` |
| `#20` | Whisper-Flamingo AVSR (GitHub YAML) | `roudimit/whisper-flamingo@a0e7e47f9ab6` | [`20_whisper_flamingo_av_en_xlarge.yaml`](20_whisper_flamingo_av_en_xlarge.yaml) | `50.0 Hz` | `BSD-3-Clause` (code/config) / `CC-BY-NC-4.0` (upstream AV-HuBERT weights) | `Ch 09` |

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
  - `#10` Audio Flamingo 3: defaults to `use_cache=false` and `float32`, with `nc_isolated: true` flagging non-commercial weights;
  - `#14` Kimi-Audio-7B: omits top-level `model_type` (`null`), causing native `AutoConfig` parsing to fail unless `trust_remote_code` is enabled;
  - `#17` Fun-Audio-Chat-8B: dual-resolution DRSR `5.0 Hz` backbone (`25 Hz` encoder compressed via `group_size=5`), requiring strict alignment on `audio_token_index=151669` and XML `<tool_call>` blocks.

## Related Links

- Config specimen manifest: [`CONFIGS_MANIFEST.json`](CONFIGS_MANIFEST.json)
- Master index of 278 locked repos and 20 HF config specimens: [HB-00 §3.3](../../../codes/chapters/ch00/research_en/README.md)
- Flagship Thinker config contract comparisons: [HB-02 · ASR, TTS and Omni-Modal Open-Source Inference Analysis](../../../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)
- Four-layer license lockfile (278 repos): [`SOURCES.lock.json`](../../../codes/chapters/ch00/SOURCES.lock.json)
