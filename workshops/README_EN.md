# Omni-Modal and Speech LM Engineering Workshops (`workshops/`)

🌐 [简体中文](README.md) ｜ **English**

This directory holds the **four runnable, importable, unit-tested engineering workshops** paired with [Handbook 07 (HB-07)](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md). Every `cpu-offline` path runs on the repository virtual environment using only the Python standard library and NumPy, reading bundled real WAV audio directly with no GPU or paid API keys required.

## Directory Layout and Workshop Scope

| Workshop | Directory | Core Modules | Textbook & Handbooks |
| :--- | :--- | :--- | :--- |
| **WS 01 · Full-Duplex Voice Agent & Async MCP** | [`01_voice_agent_duplex/`](01_voice_agent_duplex/) | `rollback.py` (word-level timestamps & event-ID dedup), `mcp_server_fixture.py` (loopback order-lookup fixture), `duplex_pipeline.py` (upstream `BargeInFenceProcessor` + downstream `AssistantTurnAssembler` topology), `stereo_forensics.py` (single-clock real-WAV audit, 300-400 ms grey-zone capture & `ERLE < 20 dB` gate) | `Ch 9-10`, `HB-04`, `HB-07` |
| **WS 02 · Codec Probes, Bilingual MER & Four-Red-Lines CI** | [`02_codec_eval_and_redlines/`](02_codec_eval_and_redlines/) | `mer_normalizer.py` (pinned dual-side normalizer & ZH/EN MER/CER/WER word diff), `acoustic_probes.py` (real-WAV Mandarin four-tone $f_0$ cents, 4-8 kHz fricative retention & SI-SDR), `redlines_ci.py` (four red lines plus fifth compliance gate driven by measured JSON) | `Ch 3-4`, `Ch 15`, `HB-01`, `HB-06` |
| **WS 03 · Bilingual Curation, Anti-Forgetting SFT & Talker Stitch** | [`03_omni_sft_data_and_lora/`](03_omni_sft_data_and_lora/) | `configs/stage1_aligner.yaml` & `stage2_bilingual_lora.yaml`, `curate_audio_pipeline.py` (PCM16 clipping, SNR, 16x8 MinHash LSH & four-layer license gate), `tiny_projector_replay.py` (CPU reproduction of 0% forgetting vs. 50% replay retention), `resolve_and_stitch.py` (`v0-*/checkpoint-N` resolution with Windows fallback & Talker/Token2Wav shard stitching) | `Ch 11-13`, `HB-03` |
| **WS 04 · Streaming Benchmarks, Edge Fallback, Watermarks & E-Stop** | [`04_streaming_edge_and_safety/`](04_streaming_edge_and_safety/) | `streaming_rtf_bench.py` (hop-normalized `RTF_hop` / TTFA & KV/FP8 VRAM ledger), `watermark_stress.py` (spread-spectrum vs. latent watermark under 4-stage RVQ laundering), `spoof_and_privacy.py` (PartialSpoof splice localization & McAdams anonymization), `av_estop_guard.py` (ITU-R BT.1359 lip-sync & factory voice E-stop braking clearance) | `Ch 14`, `Ch 16`, `Ch 19`, `HB-04` |

## Real Audio Asset Resolution

The shared helper [`conftest.py`](conftest.py) recursively resolves bundled Audio Pack v2 WAV assets under [`assets/audio/v2/`](../assets/audio/v2/README_EN.md) (`hero/` and `scenes/`) first and transparently falls back to the 18 bundled real WAV masters in [`assets/audio/real_voice/downloaded/`](../assets/audio/real_voice/downloaded/). Across all four workshops, **20 smoke tests** run identically under both `pytest` and standard-library `unittest`.

## One-Command Verification and Per-Workshop Runs

Run from the repository root (total runtime `< 5 s`):

```bash
# Run all 4 workshop smoke test suites via the unified CLI (or unittest / pytest workshops/)
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s workshops -v

# Execute each workshop's end-to-end --mode cpu-offline self-check
.venv/bin/python workshops/01_voice_agent_duplex/src/run_agent.py --mode cpu-offline
.venv/bin/python workshops/02_codec_eval_and_redlines/src/run_eval_suite.py --mode cpu-offline
.venv/bin/python workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py --mode cpu-offline
.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline
```
