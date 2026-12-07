# Layer-2 Source Analysis & GPU Reproduction Handbooks Index (HB-00)

🌐 [简体中文](../research/README.md) ｜ **English**

This directory hosts all **7 Layer-2 source-code and engineering reproduction handbooks**. They cleanly decouple heavy multi-GPU training and serving scripts, exact repository paths and line numbers, cross-repo tensor axis layouts, four-layer open-source license audits, and date-stamped quantitative snapshots from the Layer-1 textbook prose (durable principles and zero-GPU pure-NumPy kernels).

> **Environment Boundary Notice**: The root `.venv` locks only six lightweight zero-GPU packages. When reproducing PyTorch/CUDA, vLLM-Omni, ms-swift, llama.cpp-omni, or LiveKit/Pipecat recipes from this directory, run them inside isolated Python or C++ environments without modifying the root `.venv`.

## Four-Level Evidence & Reproduction Badges

- **`[A-Source Verified]`**: Architecture, control flow, and tensor shapes verified line by line against locked commits or local authoritative source files.
- **`[B-Official Docs & Paper]`**: Verified directly from primary arXiv papers, official technical reports, or official API documentation.
- **`[C-Isolated GPU Recipe]`**: Provides runnable minimal CLI, YAML, or Python recipes intended for an isolated GPU or client runtime environment.
- **`[D-Indexed Only]`**: Registered in [`SOURCES.lock.json`](../SOURCES.lock.json) without local compilation or weight download.

## Overview of All 7 Handbooks (All Published)

| ID | File | Topic & Core Source Targets | Status |
|---|---|---|---|
| **HB-00** | [`README.md`](README.md) (this page) | Master index, environment isolation rules, and four-level evidence badges | Published |
| **HB-01** | [`01_codecs_and_tokenizers.md`](01_codecs_and_tokenizers.md) | Source code and tensor axis bridge for `Mimi`, `S3Tokenizer`/`CosyVoice 3`, `X-Codec 2.0`, `Qwen3-TTS-12Hz`, and `FocalCodec`/`ZipCodec` | Published |
| **HB-02** | [`02_asr_tts_and_omni_models.md`](02_asr_tts_and_omni_models.md) | `qwen3-asr-streaming`, `FunASR`, `X-ASR`, `sherpa-asr-mic`, `Qwen3-Omni`, `Audio Flamingo 3`, `F5-TTS`, and `SAM Audio` | Published |
| **HB-03** | [`03_training_sft_and_rl_recipes.md`](03_training_sft_and_rl_recipes.md) | `ms-swift` (LoRA / ZeRO-2 / Megatron MoE / GRPO), `verl-omni`, and `Lhotse`/`Emilia` | Published |
| **HB-04** | [`04_serving_edge_and_voice_agents.md`](04_serving_edge_and_voice_agents.md) | `MiniCPM-o 4.5` 1 Hz TDM, `llama.cpp-omni` 5-GGUF + ANE, `Gander` Cerebellum–Cerebrum runtime, `vLLM-Omni`, `VoxServe`, and `LiveKit`/`Pipecat` | Published |
| **HB-05** | [`05_exercises_audio_and_labs.md`](05_exercises_audio_and_labs.md) | Unique map of 331 zero-GPU exercises, 102 deterministic audio clips + 16 real anchor specs, and verification guide for 6 browser labs | Published |
| **HB-06** | [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md) | Complete 58-corpus catalog, `2026-12` benchmark/pricing snapshot, 141-repo four-layer license audit, and authoritative errata ledger | Published |
