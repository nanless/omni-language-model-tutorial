# Workshop 3: Bilingual Audio Curation, Anti-Forgetting SFT, and Talker Stitching

🌐 [简体中文](README.md) ｜ **English**

This directory covers the end-to-end engineering loop around omni-modal speech fine-tuning: from real WAV directory curation, acoustic deduplication, evaluation-leak blocking, and four-layer license verification, to a CPU-only tiny gradient experiment reproducing text forgetting versus replay retention, through two-stage `ms-swift` training configs and Talker/Token2Wav shard stitching under `ENABLE_AUDIO_OUTPUT=0`.

## Workshop Objectives

- Run PCM16 clipping checks, frame-energy SNR filtering, 16x8 BLAKE2b-64 MinHash LSH acoustic deduplication, evaluation-set leakage blocking, and four-layer license ledger auditing on a bundled real WAV directory.
- Execute real backpropagation (~0.1 s) on a pure-NumPy shared backbone and audio projector to quantitatively compare catastrophic text forgetting at 0% text replay against text retention at 50% text replay (`rho_txt = 0.50`).
- Resolve `ms-swift` output checkpoints automatically (`v0-*/checkpoint-N` to `checkpoint-best`), merge the Thinker LoRA, and stitch base `talker.*` and `token2wav.*` shards with SHA-256 verification to prevent missing-tower deployments.

## Module Data Flow

```text
  Bundled Real WAV Dir + License Ledger ──▶ [curate_audio_pipeline.py] ──▶ curated_bilingual.jsonl (QC / LSH Dedup / Anti-Leak)
                                                                                   │
  ┌───────────────────────── CPU-Only Offline Reproduction ────────────────────────┤
  ▼                                                                                ▼ (Two-Stage GPU Recipe)
  [tiny_projector_replay.py]                                      [configs/stage1_aligner.yaml] -> [stage2_bilingual_lora.yaml]
  (rho_txt=0.0 Forgetting vs. rho_txt=0.50 Retention)                              │ (ENABLE_AUDIO_OUTPUT=0)
                                                                                   ▼
                                                                  [resolve_and_stitch.py] (Resolve Checkpoint + Stitch Talker/Token2Wav)
```

## File Manifest and Responsibilities

| File | Responsibility |
| :--- | :--- |
| [`__init__.py`](__init__.py) | Package entry point for Workshop 3 |
| [`configs/stage1_aligner.yaml`](configs/stage1_aligner.yaml) | `ms-swift` Stage 1 audio-projector warmup config (freezes LLM and vision tower) |
| [`configs/stage2_bilingual_lora.yaml`](configs/stage2_bilingual_lora.yaml) | `ms-swift` Stage 2 joint bilingual LoRA config (chains from Stage 1 `checkpoint-best` with 50% text replay) |
| [`src/__init__.py`](src/__init__.py) | Source subpackage initialization |
| [`src/curate_audio_pipeline.py`](src/curate_audio_pipeline.py) | Real-WAV clipping/SNR QC, 16x8 MinHash LSH acoustic dedup, eval-leak blocking, and four-layer license check |
| [`src/tiny_projector_replay.py`](src/tiny_projector_replay.py) | Pure-NumPy CPU gradient experiment contrasting `rho_txt = 0.0` vs. `rho_txt = 0.50` for text retention and audio adaptation |
| [`src/resolve_and_stitch.py`](src/resolve_and_stitch.py) | Automatic `v0-*/checkpoint-N` resolution, base `talker.*` / `token2wav.*` shard stitching, and SHA-256 verification |
| [`src/run_sft_workflow.py`](src/run_sft_workflow.py) | CLI entry point supporting `--mode cpu-offline` end-to-end self-checks and `gpu-ms-swift` training command generation |
| [`tests/__init__.py`](tests/__init__.py) | Test subpackage initialization |
| [`tests/test_ws03_smoke.py`](tests/test_ws03_smoke.py) | 5 smoke tests covering four-class curation rejection, forgetting vs. replay, checkpoint resolution/stitching, Windows pointer fallback, and CLI |

## Quick Run and Unit Test Verification

Run from the repository root (requires only the repository `.venv`; runtime ~1 s):

```bash
# 1. Zero-GPU offline check of curation, anti-forgetting gradient contrast, and Talker shard stitching (exit code 0)
.venv/bin/python workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py --mode cpu-offline

# 2. Run all 5 unit tests for this workshop
.venv/bin/python -m unittest discover -s workshops/03_omni_sft_data_and_lora/tests -v
```

The offline self-check verifies all four curation rejection categories, compares text-only retention between `rho_txt = 0.0` and `rho_txt = 0.50`, and validates both fail-closed blocking on unstitched directories and full three-tower Talker/Token2Wav stitching.

On a single 24 GiB GPU or multi-GPU node, run `--mode gpu-ms-swift` to inspect dependencies and print the full two-stage training and stitching commands:

```bash
.venv/bin/python workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py --mode gpu-ms-swift
```

## Companion Reading and Related Links

- Workshops overview: [`workshops/README_EN.md`](../README_EN.md)
- Handbook 07 Workshop 3 walkthrough: [HB-07 · Workshop 3: Bilingual Curation, Anti-Forgetting Tiny SFT and Talker Stitching](../../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-03)
- Related engineering handbook: [HB-03 · Pre-Training, Multimodal SFT, and Audio RL Recipes](../../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)
- Linked textbook chapters: [Chapter 23 · Dual-Track Audio Data Curation and Omni-Modal Pretraining](../../chapters_en/23_data-pipelines-omni-pretraining.md), [Chapter 24 · Multimodal Supervised Fine-Tuning (SFT), Anti-Forgetting, and Offline Preference Optimization](../../chapters_en/24_multimodal-sft-offline-preference.md), [Chapter 25 · Audio Online Reinforcement Learning (Part I): Policy Gradient Intuition, KL Estimators, and Six RLVR Optimizers](../../chapters_en/25_audio-online-rl-optimizers.md), [Chapter 26 · Audio Online Reinforcement Learning (Part II): Four Thinker Battlefields, Counterfactual Anti-Cheating, and Differentiable Reward Boundaries](../../chapters_en/26_audio-online-rl-domains.md)
