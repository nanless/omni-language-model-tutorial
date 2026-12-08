# Layer-2 Source Analysis & GPU Reproduction Handbooks Index (HB-00)

🌐 [简体中文](../research/README.md) ｜ **English**

This directory hosts all **8 Layer-2 source-code and engineering reproduction handbooks**, matching the expanded **25-chapter + 8-handbook** bilingual architecture. They separate GPU recipes, repo layouts, tensor axis contracts, four-layer license audits, and date-stamped snapshots from the Layer-1 textbook prose.

> **Information Cutoff: 2026-12-08**. This tutorial incorporates only papers, models, benchmarks, pinned repository snapshots, and pricing published on or before 2026-12-08; releases, API changes, or price updates after this date are not included.

> **Environment Boundary Notice**: The root `.venv` locks only six lightweight zero-GPU packages. When reproducing PyTorch/CUDA, vLLM-Omni, ms-swift, llama.cpp-omni, or LiveKit/Pipecat recipes from this directory, run them inside isolated Python or C++ environments without modifying the root `.venv`.

## 1. Four-Level Evidence & Reproduction Badges

- **`[A-Source Verified]`**: Architecture, control flow, and tensor shapes verified line by line against locked commits or local authoritative source files.
- **`[B-Official Docs & Paper]`**: Verified directly from primary arXiv papers, official technical reports, or official API documentation.
- **`[C-Isolated GPU Recipe]`**: Provides runnable minimal CLI, YAML, or Python recipes intended for an isolated GPU or client runtime environment.
- **`[D-Indexed Only]`**: Registered in [`SOURCES.lock.json`](../SOURCES.lock.json) without local compilation or weight download.

## 2. Verification Methodology & Anti-Hallucination Guards

All 25 chapters and 8 handbooks follow strict primary-source provenance and automated CI gates so architectural specs, licenses, and metrics remain consistent:

- **Live arXiv Verification Audit (867 Active / 888 In-Repo; 901 Union Audit)**: Across the repository and research-audit candidate union, all **901 / 901 (100%)** unique arXiv identifiers were live-verified against official `arxiv.org` abstract records—covering all **888** in-repo unique IDs (**867** live-verified active citations plus **21** denylisted guard entries)—removing cross-domain collisions, mis-mapped IDs, and admin-withdrawn submissions while normalizing author lists, titles, and model versions.
- **21-ID `denylisted_arxiv_ids` & 6 `retired_acronyms` Guards**: [`scripts/book_manifest.json`](../../../../scripts/book_manifest.json) and [`SOURCES.lock.json`](../SOURCES.lock.json) enforce a **21-ID `denylisted_arxiv_ids` guard** and **6 `retired_acronyms`** blocked across prose, handbooks, and reference lists by `scripts/style_lint.py --strict` and the quality-check suite.
- **Canonical Source Layering**: Machine-readable benchmark matrices and pricing anchors live in [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json), while exhaustive corpora, benchmark, and four-layer license catalogs live in [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md) (`HB-06`). Peer handbooks focus on source contracts and runnable recipes without duplicating drifting tables.
- **Expanded Architecture Index**: Part III introduces dedicated core **Chapter `10a`** (`10a_data-engineering-and-multimodal-pretraining.md` covering data curation, deduplication, and four-modality omni pretraining), cleanly separating pretraining from Chapter 11 post-training RL. Layer-2 adds **`HB-07`** for end-to-end production capstones.

## 3. Overview of All 8 Handbooks (25-Chapter + 8-Handbook Architecture)

| ID | File | Companion Chapters | Topic & Core Source Targets | Status |
|---|---|---|---|---|
| **HB-00** | [`README.md`](README.md) (this page) | Full book | Master index, environment isolation rules, four-level badges, and 867 active / 888 in-repo (901 union) verification guards | Published |
| **HB-01** | [`01_codecs_and_tokenizers.md`](01_codecs_and_tokenizers.md) | Ch. 2–3 | `Mimi`, `S3Tokenizer`, `X-Codec 2.0`, `Qwen3-TTS-12Hz`, `FocalCodec`, `MOSS-Audio-Tokenizer`, `NeuCodec`, and SSL taxonomy | Published |
| **HB-02** | [`02_asr_tts_and_omni_models.md`](02_asr_tts_and_omni_models.md) | Ch. 5–8 | Streaming ASR analysis, `Granite 5.0 TurboCTC`, `Qwen3/3.5/3.8-Omni`, `AF-Next`, `MiDashengLM`, `Pocket TTS`, `MMAudio`, `ACE-Step 1.5`, `SAM Audio` | Published |
| **HB-03** | [`03_training_sft_and_rl_recipes.md`](03_training_sft_and_rl_recipes.md) | Ch. 10a, 11 | `Emilia-Pipe`, `ms-swift` (LoRA / ZeRO-2 / Megatron MoE / GRPO / DAPO), `verl-omni`, `TRL`, and `OpenRLHF` | Published |
| **HB-04** | [`04_serving_edge_and_voice_agents.md`](04_serving_edge_and_voice_agents.md) | Ch. 9, 10, 12 | `MiniCPM-o 4.5`, `llama.cpp-omni`, `vLLM-Omni`, `SGLang-Omni`, `VoxServe`, `Gander`, MCP voice tools, `Kyutai Unmute`, `LiveKit`/`Pipecat` | Published |
| **HB-05** | [`05_exercises_audio_and_labs.md`](05_exercises_audio_and_labs.md) | Ch. 0–21 | Unique map of 331 zero-GPU exercises, 102 deterministic audio clips + 16 real anchor specs, and verification guide for 6 browser labs | Published |
| **HB-06** | [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md) | Ch. 13 & full book | Single-entity corpora and benchmark catalogs, `2026-12` 7-matrix snapshot, full locked-repo four-layer license audit, and errata ledger | Published |
| **HB-07** | [`07_capstone_voice_agent_and_omni_sft.md`](07_capstone_voice_agent_and_omni_sft.md) | Ch. 10, 10a, 11, 12, 20 | End-to-End WebRTC Voice Agent (Pipecat/LiveKit + MCP + rollback) & Omni LoRA SFT-to-serving capstone workshops | Published |
