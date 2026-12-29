# Source Analysis and GPU Practical Handbooks Index (HB-00)

🌐 [简体中文](../research/README.md) ｜ **English**

> **Beginner Four-Question Orientation Card**
>
> - **When to read**: Start here after Vol. 0 when moving from textbook equations to micro-toys, 278 locked upstream repos, 20 verified HF config specimens, workshops, GPU jobs, or edge runtimes.
> - **What you gain**: Pick the right entry handbook for your hardware in three minutes, and map the v3.0 `1 + 8` nine hardcover volumes (`Vol.0`–`Vol.8`, `Ch01–37`, Appendices A–C, `ex01–38`, `CAP-01..16`), non-print Layer-4 `ecosystem/`, `HB-00..07`, and legacy package IDs.
> - **10-minute minimal path**: Run `.venv/bin/python scripts/omni_lab.py doctor`, then try `omni_lab.py toy 02` and `omni_lab.py workshop smoke`. On GPU nodes, create an isolated `uv` venv per §4.
> - **What to skip first**: If you already know which topic you need (such as codecs or SFT troubleshooting), jump straight to its link in §3.

This directory houses all **8 Vol. 8 source-code and GPU practical handbooks (`HB-00`–`HB-07`)**. They pair with the v3.0 **`1 + 8` nine hardcover volumes** (`Vol.0` beginner ramp, `Vol.1`–`Vol.6` core chapters `Ch01–37`, `Vol.7` exercises `ex01–38` + `CAP-01..16` + Appendices A–C, and `Vol.8` handbooks and workshops), alongside the non-print **Layer-4 living ecosystem directory [`ecosystem/`](../../../../ecosystem/README_EN.md)** and cross-disciplinary extensions [`docs/extensions/`](../../../../docs/extensions/README_EN.md).

Underlying evidence assets cover **278 locked upstream repositories ([`SOURCES.lock.json`](../SOURCES.lock.json))** and **20 verified Hugging Face config specimen groups ([`assets/configs/specimens/`](../../../../assets/configs/specimens/CONFIGS_MANIFEST.json), 25 files, 91,720 bytes)**. Teaching companions add 169 bilingual figures with 99 JSON reports, 45 chapter SVG pairs, 47 architecture SVG pairs, and 36 pure-NumPy kernels. Hands-on assets cover 18 audible-failure micro-toys ([`codes/toys/`](../../../toys/README_EN.md), `toy01..18`), 5 zero-GPU workshops ([`workshops/01..05/`](../../../../workshops/README_EN.md), 28 smoke tests: `6+5+5+6+6`), 420 active CLI exercises (502 registered specs), Audio Pack v2 ([`assets/audio/v2/`](../../../../assets/audio/v2/README_EN.md)) plus 120 shared-gain Opus real-speech clips, and 18 offline browser tools (6 labs + 12 simulators). Full model lineages, SOTA matrices, and three-track cost comparisons live in the interactive **[Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-sota)** (rendered from [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) and [`SOURCES.lock.json`](../SOURCES.lock.json)).

> **Information cutoff: 2026-12-25**. This catalog tracks full-duplex APIs and open weights released through `2026-12-25`, including `gemini-live-1/duplex-1`, `gpt-live-1.2`, `Meta Muse Realtime Voice`, `Voxtral 3.1`, `ZONOS3-Small`, `LongCat-AudioDiT2`, `Hy-SimulMT`, and `Ming-3.0`. API maturity, experimental tags, and measurement dates are recorded separately.

> **Unified Semantic CLI (`scripts/omni_lab.py` / `omni-lab`) & Legacy Package Map**: Physical directories preserve their original numbers for import stability. Use `.venv/bin/python scripts/omni_lab.py <doctor|toy|check|workshop|list|labs|run|audio>` in daily study so you never have to memorize offsets:
>
> | Current Chapter & Topic | Compatibility Package (`code_pkg`) | Current Chapter & Topic | Compatibility Package (`code_pkg`) |
> | :--- | :---: | :--- | :---: |
> | `00a`, `Ch 00–03` (Math / Def / Front-End / Codec) | `ch00`–`ch03` (exact) | `Ch 12` (SFT & Offline Pref) / `Ch 13` (Online Audio RL) | **`ch10`** (shared) |
> | `Ch 04` (ASR / S2ST / Speaker) | **`ch05`** | `Ch 14` (Streaming Serving & Edge) | **`ch13`** |
> | `Ch 05` (TTS & Speech Generation) | **`ch06`** | `Ch 15` (Evaluation & Selection) | **`ch14`** |
> | `Ch 06` (Multi-Stream Omni Backbones) | **`ch04`** | `Ch 16` (Safety, Watermarking & Privacy) | **`ch17`** |
> | `Ch 07–08` (Audio Understanding / Music & AV) | `ch07`–`ch08` (exact) | `Ch 17` (Continuous & Diffusion LM) | **`ch16`** |
> | `Ch 09` (Full-Duplex Dialogue) | **`ch11`** | `Ch 18` (Spatial Audio & Array Bridge) | **`ch15`** |
> | `Ch 10` (Voice Agent Engineering) | **`ch12`** | `Ch 19` (Embodied Avatars & GUI) | **`ch18`** |
> | `Ch 11` (Data Engineering & Pretraining) | **`ch09`** | `Ch 20` (Clinical, Neuro & Scientific) / `App A–C` | **`ch19`** / `appendix_a..c` |

> **Beginner Reading Convention**: [`HB-01`](01_codecs_and_tokenizers.md#sec-1)–[`HB-04`](04_serving_edge_and_voice_agents.md#sec-1) focus on **20-line runnable Hello-World → core upstream source anatomy → critical flag red-line tables → isolated reproduction recipes**. Redundant reference tables are consolidated into the [Ecosystem Dashboard (`ecosystem.html`)](../../../../site_en/ecosystem.html#tab-sota) and [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-0).

---

## 1. Hardware-Routed Quickstart (Beginner Gateway)

| Hardware Tier | Typical Device | Recommended Entry Path | Milestones Unlocked |
| :--- | :--- | :--- | :--- |
| **Tier 0 · Zero-GPU Laptop** | Any macOS / Linux / Windows laptop (CPU or Apple Silicon) | `omni-lab doctor` → `omni-lab toy 01..18` → [`HB-05`](05_exercises_audio_and_labs.md#sec-1) → [`workshops/01..05/`](../../../../workshops/README_EN.md) (`--mode cpu-offline`) → [`HB-01`](01_codecs_and_tokenizers.md#sec-1) CPU check | Run 18 audible failure toys, 420 active CLI exercises (502 registered specs), 5 workshops (28 smoke tests: `6+5+5+6+6`), 18 offline browser tools, Audio Pack v2 plus 120 shared-gain Opus clips, and CPU Mimi or Pocket TTS |
| **Tier 1 · Single 16–24 GiB GPU** | Single RTX 4090 / A10G / L4 / T4 workstation or cloud instance | [`HB-02`](02_asr_tts_and_omni_models.md#sec-1) flagship inference → [`HB-03`](03_training_sft_and_rl_recipes.md#sec-1) single-GPU LoRA → [`HB-04`](04_serving_edge_and_voice_agents.md#sec-1) serving & quantization | Run `Granite 5.0` / `CosyVoice 3` / `F5-TTS` / `MiDashengLM-7B`; finish 3-clip overfit check, single-GPU LoRA, and `vLLM` serving |
| **Tier 2 · Multi-GPU 4×/8× A100/H100** | Multi-GPU training node or high-VRAM serving cluster (48–80 GiB/GPU) | [`HB-03`](03_training_sft_and_rl_recipes.md#sec-2-5) GRPO/GSPO/DiffRO → [`HB-04`](04_serving_edge_and_voice_agents.md#sec-5) disaggregated `vLLM-Omni` | Reproduce `Qwen3-Omni-30B-A3B` ZeRO-3 / Megatron MoE, `verl-omni` RL, and Thinker/Talker disaggregated `vLLM-Omni` & `Gander` |
| **Tier 3 · Release Audit & Production** | Engineering teams preparing commercial rollout | [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-0) licenses & eval discipline → [Ecosystem Dashboard](../../../../site_en/ecosystem.html#tab-license) → [`HB-07`](07_capstone_voice_agent_and_omni_sft.md#sec-1) 5-workshop sign-off | Complete four-layer license review, block NC taint and metric drift, and ship sub-400 ms WebRTC + MCP voice agents |

---

## 2. Bridge Between Pure-NumPy Kernels, Micro-Toys and Upstream Handbooks

| v3.0 Core Topic and Chapters | Pure-NumPy Kernels / Toys | Upstream Repos and Workshops | Entry Handbook |
| :--- | :--- | :--- | :--- |
| Acoustic front-ends, codec interfaces, and acoustic generation (Ch02, Ch04–05, Ch17, Ch35) | `ch02/ch03` kernels; `toy01`–`toy03` | `kyutai-labs/moshi`, `neuphonic/neucodec`, `MOSS-Audio-Tokenizer`, `Qwen3-TTS`; `workshops/02_codec_eval_and_redlines/` | [`HB-01`](01_codecs_and_tokenizers.md#sec-1) |
| Streaming and flagship ASR, Thinker backbones, TTS, and separation (Ch06–15, Ch35–36) | `ch05/ch06/ch08` kernels; `toy04`–`toy06`, `toy13` | `CosyVoice`, `F5-TTS`, `pocket-tts`, `Qwen3-Omni`, `Granite 5.0`, `Cohere Transcribe 2.0` | [`HB-02`](02_asr_tts_and_omni_models.md#sec-1) |
| Dual-track data curation, anti-forgetting SFT, and online RL (Ch23–26) | `ch09/ch10` kernels; `toy08`–`toy09` | `ms-swift`, `verl-omni`, `Amphion`, `trl`; `workshops/03_omni_sft_data_and_lora/`, `workshops/05_thinker_rl_and_safety/` | [`HB-03`](03_training_sft_and_rl_recipes.md#sec-1) |
| Full-duplex FSM, voice agents, serving, and safety (Ch18–22, Ch27–28) | `ch11/ch12/ch13/ch17` kernels; `toy07`, `toy10`–`toy12`, `toy14` | `MiniCPM-V`, `llama.cpp-omni`, `vllm-omni`, `pipecat`; `workshops/01_voice_agent_duplex/`, `workshops/04_streaming_edge_and_safety/`, `workshops/05_thinker_rl_and_safety/` | [`HB-04`](04_serving_edge_and_voice_agents.md#sec-1) |

---

## 3. v3.0 `1 + 8` Hardcover Volumes, `HB-00..07` Routing and 278-Repo Specimen Index

### 3.1 v3.0 `1 + 8` Hardcover Volumes and Non-Print Layer-4 Architecture

| Volume / Layer | Scope and Core Topics | Canonical Repository Path | Publishing Cadence |
| :--- | :--- | :--- | :--- |
| **Vol. 0 · Beginner Ramp** | Zero-prerequisite 4-hour onboarding: overview, VRAM ledger, audio I/O debugging, and LLM interface metrics | [`00_overview`](../../../../chapters_en/00_overview.md), `00a`–`00c` | Standalone ramp hardcover |
| **Vol. 1 · Perception and ASR** | `Ch01–09`: audio I/O physics, AEC/KWS/VAD gates, continuous and SSL encoders, streaming/flagship ASR, alignment/ST, and diarization/AVSR | [`chapters_en/01..09`](../../../../chapters_en/01_problem-definition.md) | Core print volume (Layer-1) |
| **Vol. 2 · Understanding and Thinker** | `Ch10–16`: general audio/SED/music, paralinguistics, TMRoPE/DeltaNet, flagship Thinkers, acoustic reasoning, and AudioSAE | [`chapters_en/10..16`](../../../../chapters_en/10_general-audio-sed-music-lalm.md) | Core print volume (Layer-1) |
| **Vol. 3 · Duplex, Agents and Serving** | `Ch17–22`: pluggable output codecs, 16-step WebRTC/AEC3 duplex, parallel/TDM/bypass architectures, voice agents, and serving/quantization | [`chapters_en/17..22`](../../../../chapters_en/17_pluggable-speech-output-codecs.md) | Core print volume (Layer-1) |
| **Vol. 4 · Training, RL and Safety** | `Ch23–28`: dual-track data and pretraining, SFT and offline preference, online RL optimizers and domains, guardrails, and watermarks | [`chapters_en/23..28`](../../../../chapters_en/23_data-pipelines-omni-pretraining.md) | Core print volume (Layer-1) |
| **Vol. 5 · Corpora and Benchmarks** | `Ch29–34`: ASR/dialect and understanding corpora, four red lines and anti-shortcut evaluation, tracks 1–7 benchmarks, and hard cases | [`chapters_en/29..34`](../../../../chapters_en/29_corpora-asr-dialects-speaker.md) | Core print volume (Layer-1) |
| **Vol. 6 · Electives** | `Ch35–37`: modern acoustic generation mathematical SSOT, music/SFX/V2A/SAM separation, and spatial arrays/avatars/embodied audio | [`chapters_en/35..37`](../../../../chapters_en/35_elective-modern-acoustic-generation.md) | Elective hardcover (Layer-1) |
| **Vol. 7 · Workbook and Appendices** | `ex01–38` chapter exercise solutions, `CAP-01..16` system design capstones, Appendix A (symbols/axes), B (triage), and C (proofs) | [`exercises_en/`](../../../../exercises_en/README.md), [`capstones.md`](../../../../exercises_en/capstones.md), [`38..40`](../../../../chapters_en/38_appendix-symbols-math.md) | Standalone workbook volume |
| **Vol. 8 · Handbooks and Workshops** | `HB-00`–`HB-07` source walkthroughs, 278 locked repos, 20 HF config specimens, and 5 zero-GPU workshops (28 smoke tests: `6+5+5+6+6`) | This directory `HB-00..07`, [`workshops/`](../../../../workshops/README_EN.md) | Engineering handbook volume (Layer-2) |
| **Layer-4 · Living Ecosystem** | Quarterly commercial pricing and TCO, API sunset calendar, quarterly selection traffic lights, and clinical/neuro extensions | [`ecosystem/`](../../../../ecosystem/README_EN.md), [`docs/extensions/`](../../../../docs/extensions/README_EN.md) | **Excluded from print PDFs**; web/repo live |

### 3.2 Overview of All 8 Handbooks (`HB-00`–`HB-07`)

| ID | File | v3.0 Chapters and Volumes | Scope and Key Upstream Targets | Status |
| :--- | :--- | :--- | :--- | :---: |
| **HB-00** | [`README.md`](README.md) (this page) | `Vol.0`–`Vol.8` and `ecosystem/` | Hardware-routed quickstart, `1 + 8` volume map, 278-repo map, 20 HF config specimens, and 47-diagram index | Published |
| **HB-01** | [`01_codecs_and_tokenizers.md`](01_codecs_and_tokenizers.md#sec-1) | `Ch02`, `Ch04–05`, `Ch17`, `Ch35` | `Mimi`, `S3 Tokenizer`, `X-Codec 2.0`, `Qwen3-TTS-12Hz`, `FocalCodec`, `MOSS-Audio-Tokenizer v1/v2/Nano`, `NeuCodec`, and vocoders | Published |
| **HB-02** | [`02_asr_tts_and_omni_models.md`](02_asr_tts_and_omni_models.md#sec-1) | `Ch04–09`, `Ch12–14`, `Ch17`, `Ch35–36` | Streaming and flagship ASR (`Granite 5.0`, `Cohere 2.0`, `Nemotron-3.5`, `Omnilingual`), Thinker cards (`Qwen3.5/3.8-Omni`, `Step-Audio 2`, `MiMo`, `Kimi`, `LongCat`, `AF3`), `Pocket TTS`, `CosyVoice 3`, and `SAM Audio` | Published |
| **HB-03** | [`03_training_sft_and_rl_recipes.md`](03_training_sft_and_rl_recipes.md#sec-1) | `Ch23–26` (Vol. 4) | 3-clip overfit check, `ms-swift` (LoRA / ZeRO-3 / Megatron MoE / GRPO / GSPO), `verl-omni`, `Emilia-Pipe`/`Lhotse` | Published |
| **HB-04** | [`04_serving_edge_and_voice_agents.md`](04_serving_edge_and_voice_agents.md#sec-1) | `Ch18–22` (Vol. 3) | `MiniCPM-o 4.5`, `llama.cpp-omni`, `Gander`, `vLLM-Omni`, `SGLang-Omni`, `VoxServe`, mixed quant, and `LiveKit`/`Pipecat`/MCP | Published |
| **HB-05** | [`05_exercises_audio_and_labs.md`](05_exercises_audio_and_labs.md#sec-1) | `Vol.0`–`Vol.7` (`ex01–38`, `CAP-01..16`) | `omni-lab doctor/toy/check/workshop`, 18 micro-toys (`toy01..18`), 420 active CLI exercises (502 registered specs), Audio Pack v2 (37 clips) + 112 WAVs + 120 shared-gain Opus clips, 18 offline browser tools (6 labs + 12 simulators), and 5 workshops (28 smoke tests) | Published |
| **HB-06** | [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md#sec-0) | `Ch27–34` (Vol. 4–5) and `ecosystem/` | Six-track selector, traffic-light checklist, anti-drift eval methodology, safety guardrails, `L01`–`L29` ledger, links to `ecosystem.html` | Published |
| **HB-07** | [`07_capstone_voice_agent_and_omni_sft.md`](07_capstone_voice_agent_and_omni_sft.md#sec-1) | `Ch18–34` and App. B | Master guide to [`workshops/01..05/`](../../../../workshops/README_EN.md) (5 workshops, 28 smoke tests: `6+5+5+6+6`): duplex MCP, red-lines CI, bilingual SFT stitching, safety gates, and Thinker RL red-teaming | Published |

### 3.3 Master Index of 278 Locked Repos and 20 Verified HF Config Specimens (`assets/configs/specimens/`)

![Source code analysis map across 278 locked repositories and 20 verified Hugging Face config specimens](../../../../figures_en/svg/svg_v3_v8_02_source_code_map_278repos.svg)

The diagram maps the Vol. 8 landscape across three horizontal panels. The left panel (Panel A) organizes all **278 locked upstream repositories** by five-tier, four-layer license policy (210 enabled by default, 68 isolated) and nine core categories (`C1–C9`). The center panel (Panel B) anchors the **20 verified Hugging Face configuration specimen groups (25 files)** alongside two HTTP 401 gated exclusions. The right panel (Panel C) provides the bidirectional `Vol.0–7 ↔ HB-00–07` index and Layer-4 ecosystem linkage so textbook theory, raw configs, and reproducible recipes stay synchronized.

[`SOURCES.lock.json`](../SOURCES.lock.json) locks **278 open-source repositories**, covering `Cohere Transcribe 2.0`, `IBM Granite-Speech-5.0-470M-TurboCTC`, `NVIDIA Nemotron-3.5-Transcribe-30B-A4B`, `Meta Omnilingual ASR`, and `MOSS-Audio-Tokenizer` families. To catch missing keys and license splits before deployment, [`assets/configs/specimens/CONFIGS_MANIFEST.json`](../../../../assets/configs/specimens/CONFIGS_MANIFEST.json) preserves **20 verified specimen groups (25 files, 91,720 bytes)** under SHA-256 locks:

| No. | Repository ID (HF / GitHub) | Local Specimen File(s) | Rate | Chapters | Verified Contract and Pitfall |
| :-: | :--- | :--- | :-: | :--- | :--- |
| `#01` | `Qwen/Qwen3-Omni-30B-A3B-Instruct` | `01_qwen3_omni_config.json` | `12.5 Hz` | `Ch12/13` | `position_id_per_seconds=13`, `mrope_interleaved=true`; no standalone `LICENSE` file |
| `#02` | `Qwen/Qwen2.5-Omni-7B` | `02_qwen2_5_omni_config.json` | `25.0 Hz` | `Ch12/35` | Non-interleaved `mrope_section=[16,24,24]`, `position_id_per_seconds=25` |
| `#03` | `openai/whisper-large-v3-turbo` | `03_whisper_large_v3_turbo_config.json` | `50.0 Hz` | `Ch07` | 32L encoder + 4L decoder, fixed non-causal 30 s `128-mel` window (`1500` frames) |
| `#04` | `nvidia/parakeet-tdt-0.6b-v3` | `04_parakeet_tdt_0_6b_v3_config.json` | `12.5 Hz` | `Ch06/07` | 24L FastConformer + TDT `[0..4]`; `CC-BY-4.0` requires attribution |
| `#05` | `openbmb/MiniCPM-o-4_5` | `05_minicpm_o_4_5_config.json` | `10.0 Hz` | `Ch14/19` | `auto_map` requires `trust_remote_code=True`; toggle `init_audio/vision/tts` explicitly |
| `#06` | `microsoft/Phi-4-multimodal-instruct` | `06_phi4_multimodal_config.json` | `12.5 Hz` | `Ch14/23` | `MoLoRA` routes `speech_lora` (`r=320`) separately from `vision_lora` (`r=256`) |
| `#07` | `mistralai/Voxtral-Mini-3B-2507` | `07_voxtral_mini_3b_2507_config.json` | `12.5 Hz` | `Ch07/14` | Non-causal 30 s offline Whisper encoder; do not confuse with streaming `#18` |
| `#08` | `kyutai/mimi` | `08_kyutai_mimi_config.json` | `12.5 Hz` | `Ch17/19` | `sampling_rate=24000` (16 kHz input causes `1.5×` pitch shift); `CC-BY-4.0` |
| **`#09`** | **`FunAudioLLM/SenseVoiceSmall`** | **`09_sensevoice_small_config.yaml` + `09_sensevoice_small_configuration.json`** | `16.67 Hz` | `Ch07` | **No `config.json`** (`AutoConfig` hits HTTP 404); real configs are FunASR `config.yaml` + ModelScope `configuration.json`; MIT code / FunASR License v1.1 weights |
| `#10` | `nvidia/audio-flamingo-3-hf` | `10_audio_flamingo_3_config.json` | `25.0 Hz` | `Ch13/15` | Defaults to `use_cache=false` and `float32`; weights carry **NVIDIA OneWay NC** |
| `#11` | `Qwen/Qwen2-Audio-7B-Instruct` | `11_qwen2_audio_7b_config.json` | `25.0 Hz` | `Ch10/24` | Whisper-v3 2× pooled baseline, `audio_token_index=151646` |
| `#12` | `microsoft/VibeVoice-1.5B` | `12_vibevoice_1_5b_config.json` | `7.5 Hz` | `Ch17/35` | Dual continuous VAE (`3200×` downsampling, no codebook) + 4L `v_prediction` DDPM |
| `#13` | `stepfun-ai/Step-Audio-2-mini` | `13_step_audio_2_mini_config.json` | `12.5 Hz` | `Ch13` | `vocab=158,720`, `adapter_stride=2`; upstream `tokenizer_config.json` is `1,175 KiB` |
| `#14` | `moonshotai/Kimi-Audio-7B-Instruct` | `14_kimi_audio_7b_config.json` | `12.5 Hz` | `Ch13` | **Omits top-level `model_type`** (`null`); `AutoConfig` fails without `trust_remote_code` |
| `#15` | `XiaomiMiMo/MiMo-Audio-7B-Instruct` | `15_mimo_audio_7b_config.json` + `tokenizer_config.json` | `6.25 Hz` | `Ch13` | `group_size=4` (32:1 fold); `model_type="qwen2"` lacks `auto_map`, must use `MiMoAudioModel` |
| `#16` | `Qwen/Qwen3-ASR-1.7B` | `16_qwen3_asr_1_7b_config.json` + `chat_template.json` | `12.5 Hz` | `Ch07/08` | 24L AuT + 28L Qwen3; 30 languages must follow `chat_template.json` tags strictly |
| **`#17`** | **`FunAudioLLM/Fun-Audio-Chat-8B`** | **`17_fun_audio_chat_8b_config.json` + `17_fun_audio_chat_template.jinja`** | **`5.0 Hz`** | `Ch20/21` | **Dual-resolution DRSR `5 Hz` backbone** (25 Hz encoder compressed via `group_size=5`); align `audio_token_index=151669` and XML `<tool_call>` blocks |
| `#18` | `mistralai/Voxtral-Mini-4B-Realtime-2602` | `18_voxtral_mini_4b_realtime_2602_config.json` | `12.5 Hz` | `Ch07/18` | Causal streaming encoder with `default_num_delay_tokens=6` (`480 ms` default delay) |
| `#19` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | `19_qwen3_tts_12hz_1_7b_config.json` + `tokenizer_config.json` | `12.5 Hz` | `Ch17/35` | 28L Talker + `24 kHz` speaker encoder, `tts_bos/eos/pad=151672/151673/151671` |
| `#20` | `roudimit/whisper-flamingo` | `20_whisper_flamingo_av_en_xlarge.yaml` | `50.0 Hz` | `Ch09` | Frozen AV-HuBERT with `freeze_video_batch_norm_stats=False`; BSD-3 code / NC weights |

---

## 4. Environment Isolation and Common Setup Troubleshooting

The root `.venv` targets `Python >= 3.10` (`3.12+` recommended) and pins only lightweight zero-GPU dependencies so all 18 micro-toys (`toy01..18`), 420 active CLI exercises (502 registered specs), 5 workshops (28 smoke tests: `6+5+5+6+6`, `--mode cpu-offline`), and offline builds stay deterministic. Create separate external `uv` environments for PyTorch/CUDA, `vLLM-Omni`, `ms-swift`, `llama.cpp-omni`, or `LiveKit`/`Pipecat`:

```bash
# Create an isolated GPU reproduction venv outside the repo (independent of root .venv)
uv venv ~/venvs/omni-layer2 --python 3.11
source ~/venvs/omni-layer2/bin/activate
```

| Common Setup Failure | Root Cause | Quick Diagnosis & Fix |
| :--- | :--- | :--- |
| **PyTorch vs. CUDA driver mismatch** | Default PyPI wheel targets a newer CUDA runtime than host driver | Run `nvidia-smi` to check max CUDA, then pass `--index-url https://download.pytorch.org/whl/cu124` |
| **Hugging Face weight timeout** | Cross-region throttling or missing local cache | Set `export HF_HOME=~/cache/hf` and mirror `export HF_ENDPOINT=https://hf-mirror.com` |
| **Apple Silicon `MPS` op error** | Certain resamplers, complex FFTs, or 1D convs lack Metal kernels | Set `export PYTORCH_ENABLE_MPS_FALLBACK=1`, or switch to `mlx-audio` / `llama.cpp-omni` |
| **`transformers` version clash** | `Qwen2-Audio` pins `4.48.*`, while `Qwen3-ASR`/`Qwen3-Omni` need `>=4.50` | Split into separate `uv venv` envs by model family (see [`HB-03`](03_training_sft_and_rl_recipes.md#sec-1-2) §1.2) |

---

## 5. Four-Level Evidence Badges, Citation Verification and Maintainer Governance

- **`[A-Source Verified]`**: Architecture, class names, and tensor shapes checked line by line against pinned commits or upstream source.
- **`[B-Official Docs & Paper]`**: Verified directly against primary arXiv preprints, technical reports, or official API documentation.
- **`[C-Isolated GPU Recipe]`**: Minimal runnable CLI, YAML, or Python recipe requiring an isolated GPU or client environment.
- **`[D-Indexed Only]`**: Registered in [`SOURCES.lock.json`](../SOURCES.lock.json) without local compilation or weight download yet.

> **Citation Verification & Maintainer Governance**: All 831 active arXiv citations are indexed in [`reports/reference_titles.json`](../../../../reports/reference_titles.json), [`claim_readings.json`](../../../../reports/claim_readings.json), and [`paper_readings.tsv`](../../../../reports/paper_readings.tsv) (review protocol in [`docs/evidence-review.md`](../../../../docs/evidence-review.md#english)). Maintainer-only CI denylist rules—the 21 permanently banned arXiv IDs, 6 retired acronyms, 18 repo migrations, and citation errata—live exclusively in **[`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md#english)**.

### 5.1 Master Index of All 47 System Architecture Diagrams (`ARCH-01`–`ARCH-47`)

The tutorial ships **47 native bilingual system architecture SVGs** (31 in `Vol.1–Vol.6` core chapters `ARCH-01..30` and `ARCH-47`, plus 16 in `Vol.8` handbooks `ARCH-31..46`). All diagrams follow a unified five-color role palette and three-line connector grammar for fast lookup across PDF, offline site, and GitHub:

| ID | Covered Systems | Exact Chapter / Handbook Link | Core Architectural Focus |
| :-: | :--- | :--- | :--- |
| **ARCH-01** | `WavLM` / `BEST-RQ` / `BEATs` / `EAT` & `MERT` | [Ch. 5 §5.2](../../../../chapters_en/05_self-supervised-speech-audio-ssl.md#sec-5-2) | Four SSL encoders contrasting masked prediction, random-projection quantization, and music spectrogram pretraining |
| **ARCH-02** | `AuT` / `SALMONN` / `Voxtral` + five adapters | [Ch. 4 §4.5](../../../../chapters_en/04_continuous-audio-encoders-alignment.md#sec-4-5) | Audio front-ends compressing frame rates into LLMs via linear stacking, convs, Q-Former, and cross-attention |
| **ARCH-03** | `EnCodec` / `DAC` / `S3` / `X-Codec 2.0` / `Voxtral Codec` | [Ch. 17 §17.2](../../../../chapters_en/17_pluggable-speech-output-codecs.md#sec-17-2) | Three codec generations from multi-stage RVQ to single-stream 8D FSQ and hybrid semantic-acoustic quantization |
| **ARCH-04** | `Mimi` / `MOSS-Audio-Tokenizer` / `FocalCodec` | [Ch. 17 §17.3](../../../../chapters_en/17_pluggable-speech-output-codecs.md#sec-17-3) | Mimi 12.5 Hz parallel Split-RVQ anatomy contrasted with CNN-free causal CAT and single-stream BSQ |
| **ARCH-05** | `Whisper` / `Parakeet-TDT` / `Granite TurboCTC` / `Qwen3-ASR` | [Ch. 7 §7.1](../../../../chapters_en/07_flagship-asr-architectures.md#sec-7-1) | Four ASR eras spanning AED, duration-skipping Transducers, high-throughput CTC, and multilingual LLM-ASR |
| **ARCH-06** | `ReDimNet` / `Sortformer` / `PSE` / `AV-TSE` | [Ch. 9 §9.2](../../../../chapters_en/09_speaker-diarization-tse-avsr.md#sec-9-2) | Speaker enrollment embeddings, arrival-order streaming diarization, and audio-visual target speaker extraction |
| **ARCH-07** | `CosyVoice 2/3` / `Qwen3-TTS-12Hz` / `VALL-E` | [Ch. 35 §35.1](../../../../chapters_en/35_elective-modern-acoustic-generation.md#sec-35-1) | Flagship AR and hybrid streaming TTS: 25 Hz FSQ flow matching vs. 12.5 Hz strictly causal direct decoding |
| **ARCH-08** | `F5-TTS` / `MaskGCT` / `ZipVoice` / `Kokoro-82M` | [Ch. 35 §35.2](../../../../chapters_en/35_elective-modern-acoustic-generation.md#sec-35-2) | Non-AR OT-CFM, two-stage masked parallel synthesis, and lightweight fast edge TTS architectures |
| **ARCH-09** | `LLaMA-Omni 1/2` / `Mini-Omni 1/2` | [Ch. 14 §14.6](../../../../chapters_en/14_omni-thinker-architectures-part2.md#sec-14-6) | Early parallel decoupled streaming speech dialogue: leading text driving parallel acoustic codebooks |
| **ARCH-10** | `GLM-4-Voice` / `Step-Audio 2` / `Kimi-Audio` / `MiMo-Audio` | [Ch. 13 §13.4](../../../../chapters_en/13_omni-thinker-architectures-part1.md#sec-13-4) | Four unified backbones trading off interleaved text-speech, dual continuous/discrete inputs, and dual heads |
| **ARCH-11** | `Qwen2.5-Omni` → `Qwen3-Omni` → `Qwen3.5-Omni` | [Ch. 13 §13.2](../../../../chapters_en/13_omni-thinker-architectures-part1.md#sec-13-2) | Three Thinker-Talker generations: MoE sparsity, 3D TMRoPE clocks, and hybrid Gated DeltaNet layers |
| **ARCH-12** | `CLAP` / `SALMONN` / `Qwen2-Audio` / `AF3` / `Emotion2Vec` | [Ch. 10 §10.5](../../../../chapters_en/10_general-audio-sed-music-lalm.md#sec-10-5) | Four perception topologies across contrastive retrieval, long-audio QA, and paralinguistic emotion sensing |
| **ARCH-13** | `Step-Audio-R1 / R1.5` / `AudioSAE` | [Ch. 15 §15.3](../../../../chapters_en/15_acoustic-reasoning-long-memory.md#sec-15-3) | Acoustically grounded MGRD CoT, Rubric RLHF, and sparse autoencoder inference-time steering |
| **ARCH-14** | `MusicGen` / `Stable Audio` / `DiffRhythm` / `ACE-Step 1.5` | [Ch. 36 §36.2](../../../../chapters_en/36_elective-music-sfx-av-separation.md#sec-36-2) | Full-song music and wideband SFX: delayed AR, latent diffusion, non-AR flows, and hybrid planning DiT |
| **ARCH-15** | `dGSLM` / `OmniFlatten` / `LSLM` | [Ch. 19 §19.2](../../../../chapters_en/19_full-duplex-parallel-tdm-continuous.md#sec-19-2) | Three foundational full-duplex roots: dual-tower cross-attention, flattened single stream, and dual-channel fusion |
| **ARCH-16** | `Moshi` / `PersonaPlex-7B` | [Ch. 19 §19.1](../../../../chapters_en/19_full-duplex-parallel-tdm-continuous.md#sec-19-1) | 12.5 Hz lockstep dual-stream backbone + depth decoder and PersonaPlex three-cut persona control |
| **ARCH-17** | `MiniCPM-o 4.5 (9B)` 1 Hz TDM | [Ch. 19 §19.3](../../../../chapters_en/19_full-duplex-parallel-tdm-continuous.md#sec-19-3) | 1-second proactive audiovisual time-division units, control-first tokens, and async TTS synthesis |
| **ARCH-18** | `Freeze-Omni` / `VITA-1.5` / `FlexDuo` | [Ch. 20 §20.1](../../../../chapters_en/20_full-duplex-bypass-ssm-frontiers.md#sec-20-1) | Frozen backbone with state sidecar, dual-instance hot-swap listening, and external Idle filtering |
| **ARCH-19** | `SyncLLM` / `SALMONN-omni` / `VoiceChat` / `DuplexSLA` | [Ch. 19 §19.4](../../../../chapters_en/19_full-duplex-parallel-tdm-continuous.md#sec-19-4) | Wall-clock chunks, codec-free continuous streams, dual-rate encoders, and three-channel parallel tool duplex |
| **ARCH-20** | `AEC` → `VAD` → `EOT/VAP` → five-state FSM | [Ch. 18 §18.4](../../../../chapters_en/18_full-duplex-16step-webrtc-svad.md#sec-18-4) | Front-end duplex perception and control loop: echo reference, Schmitt hysteresis, and backchannel gating |
| **ARCH-21** | `LiveKit` / `Pipecat` / `TEN` Voice Agent stacks | [Ch. 21 §21.1](../../../../chapters_en/21_voice-agents-frameworks-edge-cases.md#sec-21-1) | WebRTC transport, semantic endpointing, persistent memory, and word-timestamp three-way rollback |
| **ARCH-22** | `WebDataset` / `Lhotse` / `varlen` + 5-stage pretraining | [Ch. 23 §23.3](../../../../chapters_en/23_data-pipelines-omni-pretraining.md#sec-23-3) | Dynamic duration bucketing and block-diagonal padding-free packing feeding progressive 4-modal pretraining |
| **ARCH-23** | Multi-stream SFT mask / `MoLoRA` / `DPO` vs `SimPO` vs `KTO` | [Ch. 24 §24.2](../../../../chapters_en/24_multimodal-sft-offline-preference.md#sec-24-2) | Text replay and modular LoRA anti-forgetting stack plus offline preference duration-bias correction |
| **ARCH-24** | `verl-omni` / `GRPO-GSPO` / `DiffRO` / `DuplexPO` | [Ch. 25 §25.3](../../../../chapters_en/25_audio-online-rl-optimizers.md#sec-25-3) | Async rollout online RL, differentiable acoustic rewards, flow-matching SDEs, and duplex critical windows |
| **ARCH-25** | `vLLM-Omni` / `SGLang-Omni` / `VoxServe` | [Ch. 22 §22.2](../../../../chapters_en/22_streaming-serving-quant-rollback.md#sec-22-2) | Cloud omni serving dual paradigms: cross-GPU stage pools vs. single-GPU spatial SM partitioning |
| **ARCH-26** | Deepfake detection / `TFL` localization / 3-gen watermarks | [Ch. 28 §28.1](../../../../chapters_en/28_forgery-localization-watermarks.md#sec-28-1) | Millisecond partial-spoof localization and waveform, latent, and token-graph codec-robust watermarks |
| **ARCH-27** | `MELLE` / $\sigma$-VAE / `DIFFA-2` / block-diffusion LM | [Ch. 35 §35.3](../../../../chapters_en/35_elective-modern-acoustic-generation.md#sec-35-3) | Paradigm F dual tracks: codec-free continuous latent AR and absorbing-mask parallel discrete diffusion |
| **ARCH-28** | Physical arrays / `Spatial AuT` / open-fit hearing aids | [Ch. 37 §37.1](../../../../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#sec-37-1) | Phase-preserving FOA bridge into omni LLMs and the `<= 5 ms` hearing-aid comb-filter latency wall |
| **ARCH-29** | `TaoAvatar` / `UITron-Speech` / `Audio-VLA` | [Ch. 37 §37.3](../../../../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#sec-37-3) | 24 kHz audio master clock syncing 30 fps avatars, screen-aware GUI gates, and embodied E-stop loops |
| **ARCH-30** | Clinical acoustics / `SPARC` / 10 ms BCI / bearing faults | [Web Extension Module](../../../../docs/extensions/clinical-neuro-scientific-acoustics_EN.md) | Atypical speech deconfounding, articulatory kinematics, instant BCI decoding, and bio/industrial acoustics |
| **ARCH-31** | `Mimi` / `NeuCodec` / `S3Tokenizer` axis contracts | [HB-01 §2.3](01_codecs_and_tokenizers.md#sec-2-3) | Cross-repo `(B,Q,T) <-> (B,T,Q)` canonicalizer blocking square ambiguity and padded-tail leaks |
| **ARCH-32** | `BigVGAN v2` / `Vocos` / `HiFTNet` / `Code2Wav` | [HB-01 §3.1](01_codecs_and_tokenizers.md#sec-3-1) | Four neural vocoders: anti-aliased periodic activations, iSTFT spectral synthesis, and 97 ms causal streaming |
| **ARCH-33** | `qwen3-asr` / `funasr` / `Qwen3-Omni` / `CosyVoice 3` | [HB-02 §2.3](02_asr_tts_and_omni_models.md#sec-2-3) | Function-level flow across four flagship repos: VAD-LCP stabilizer, three projectors, and 3-way audio flags |
| **ARCH-34** | `SeamlessStreaming` / `Hibiki` | [HB-02 §3.1](02_asr_tts_and_omni_models.md#sec-3-1) | End-to-end S2ST flagships: EMMA monotonic voice-preserving policy vs. dual-stream inner-monologue translation |
| **ARCH-35** | `Sesame CSM` / `Dia` / `IndexTTS 2` / `MegaTTS 3` / `Fish S2-Pro` | [HB-02 §4.3](02_asr_tts_and_omni_models.md#sec-4-3) | Four conversational TTS families: two-speaker dialogue, non-verbal tags, duration decoupling, and sparse flows |
| **ARCH-36** | `Gemma 3n/4` / `Phi-4-Multimodal` / `Voxtral` | [HB-02 §4.7](02_asr_tts_and_omni_models.md#sec-4-7) | MatFormer elastic sub-networks, frozen-base modality LoRAs, and low-latency edge-to-cloud backbones |
| **ARCH-37** | `MMAudio` / `ThinkSound` / `Meta SAM Audio` | [HB-02 §4.5](02_asr_tts_and_omni_models.md#sec-4-5) | 25 Hz frame-synced V2A, script-CoT DiT, and 464D dual-track energy-conserving prompted separation |
| **ARCH-38** | `ms-swift` / `verl-omni` / DeepSpeed ZeRO-2 vs ZeRO-3 | [HB-03 §2.4](03_training_sft_and_rl_recipes.md#sec-2-4) | Omni freezing and three-tower stitching, HybridFlow async RL, and `ENABLE_AUDIO_OUTPUT=0` deadlock root cause |
| **ARCH-39** | `gpt-realtime / gpt-live-1.2` / `gemini-live-1 & duplex-1` | [HB-04 §1.4](04_serving_edge_and_voice_agents.md#sec-1-4) | Closed real-time omni API black-box event contracts vs. white-box self-hosted open stacks |
| **ARCH-40** | `MiniCPM-o 4.5` Gateway / Worker / Backend | [HB-04 §2.3](04_serving_edge_and_voice_agents.md#sec-2-3) | Stateless ingress routing, LRU session affinity, 1 Hz TDM hot-switching, and Python/C++ dual backends |
| **ARCH-41** | `llama.cpp-omni` 5-GGUF + ANE + three-thread queues | [HB-04 §3.2](04_serving_edge_and_voice_agents.md#sec-3-2) | Python-free 16 GiB edge deployment, lock-free ring queues, and 4000/3500 hysteresis RoPE left-shifting |
| **ARCH-42** | `Gander` dual-brain + `TaskLedger` + Stdio MCP | [HB-04 §4.2](04_serving_edge_and_voice_agents.md#sec-4-2) | 1 Hz spoken cerebellum with background cerebrum, `event_gen == active.gen_id` fence, and pull-based MCP |
| **ARCH-43** | 8-element eval pipeline + 278-repo 4-layer license gate | [HB-06 §1.1](06_benchmarks_errata_and_licenses.md#sec-1-1) | Pinned normalization, five-axis confidence checks, and fail-closed `L01–L29` four-layer license enforcement |
| **ARCH-44** | `Workshop 1–4` zero-GPU engineering pipeline (base topology; Workshop 5 in HB-07 & HB-03) | [HB-07 §1.1](07_capstone_voice_agent_and_omni_sft.md#sec-1-1) | Shared real-WAV bus driving the first four workshops and extending across all 5 workshops (`workshops/01..05/`, 28 smoke tests: `6+5+5+6+6`) |
| **ARCH-45** | `QuaRot`/`KIVI`/`SPAR-K`/`IntMeanFlow` + three edge stacks | [HB-04 §5.2](04_serving_edge_and_voice_agents.md#sec-5-2) | Heterogeneous quantization and few-step distillation bridged to `ExecuTorch`/`mlx-audio`/`LiteRT` with OLA |
| **ARCH-46** | `CADV`/`AudioGuard`/`SARSteer` + `McAdams`/`VoicePrivacy` | [HB-06 §3.4](06_benchmarks_errata_and_licenses.md#sec-3-4) | Four-stage real-time audio safety guardrails and LPC pole warping vs. three-way neural voice anonymization |
| **ARCH-47** | Four neural speech enhancement and separation routes | [Ch. 3 §3.2](../../../../chapters_en/03_front-end-enhancement-aec-kws-vad.md#sec-3-2) | Discriminative masking, generative flow matching, target speaker extraction, and observation-addition artifact control |
