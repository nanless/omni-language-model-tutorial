# Omni-Modal and Speech LM Engineering Workshops (`workshops/`)

🌐 [简体中文](README.md) ｜ **English**

This directory holds the **five zero-GPU, runnable, importable, unit-tested engineering workshops** paired with [Handbook 07 (HB-07)](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md). Every `cpu-offline` path runs in the repository virtual environment using only the Python standard library and NumPy, reading bundled real WAV audio directly with no GPU or paid API keys required, and connects directly to the six-station stateful [`codes/omni_mini/`](../codes/omni_mini/) pipeline.

## Directory Layout and Workshop Scope

| Workshop | Directory | Core Modules | Textbook & Handbooks |
| :--- | :--- | :--- | :--- |
| **WS 01 · Full-Duplex Voice Agent & Async MCP** | [`01_voice_agent_duplex/`](01_voice_agent_duplex/README_EN.md) | `rollback.py` (word-level timestamps & event-ID dedup), `mcp_server_fixture.py` (loopback order-lookup fixture), `duplex_pipeline.py` (upstream `BargeInFenceProcessor` + downstream `AssistantTurnAssembler` topology), `stereo_forensics.py` (single-clock real-WAV audit, 300-400 ms grey-zone capture & `ERLE < 20 dB` gate) | `Ch 18-21`, `HB-04`, `HB-07` |
| **WS 02 · Codec Probes, Bilingual MER & Four-Red-Lines CI** | [`02_codec_eval_and_redlines/`](02_codec_eval_and_redlines/README_EN.md) | `mer_normalizer.py` (pinned dual-side normalizer & ZH/EN MER/CER/WER word diff), `acoustic_probes.py` (real-WAV Mandarin four-tone $f_0$ cents, 4-8 kHz fricative retention & SI-SDR), `diarization_and_ar01.py` (`AR-01` audio-blind counterfactual gate, Hungarian `cpWER` & exact `DER` decomposition), `redlines_ci.py` (four red lines plus fifth compliance gate driven by measured JSON) | `Ch 06-08 / Ch 17 / Ch 31`, `HB-01`, `HB-06` |
| **WS 03 · Bilingual Curation, Anti-Forgetting SFT & Talker Stitch** | [`03_omni_sft_data_and_lora/`](03_omni_sft_data_and_lora/README_EN.md) | `configs/stage1_aligner.yaml` & `stage2_bilingual_lora.yaml`, `curate_audio_pipeline.py` (PCM16 clipping, SNR, 16x8 MinHash LSH & four-layer license gate), `tiny_projector_replay.py` (CPU reproduction of 0% forgetting vs. 50% replay retention), `resolve_and_stitch.py` (`v0-*/checkpoint-N` resolution with Windows fallback & Talker/Token2Wav shard stitching) | `Ch 23-26`, `HB-03`, `HB-07` |
| **WS 04 · Streaming Benchmarks, Edge Fallback, Watermarks & E-Stop** | [`04_streaming_edge_and_safety/`](04_streaming_edge_and_safety/README_EN.md) | `streaming_rtf_bench.py` (hop-normalized `RTF_hop` / TTFA & KV/FP8 VRAM ledger), `watermark_stress.py` (spread-spectrum vs. latent watermark under 4-stage RVQ laundering), `spoof_and_privacy.py` (PartialSpoof splice localization & McAdams anonymization), `av_estop_guard.py` (ITU-R BT.1359 lip-sync & factory voice E-stop braking clearance) | `Ch 22 / Ch 27-28 / Ch 37`, `HB-04`, `HB-07` |
| **WS 05 · Thinker Packing, Six RLVR Optimizers & Safety Red-Team** | [`05_thinker_rl_and_safety/`](05_thinker_rl_and_safety/README_EN.md) | `packing_and_masking.py` (`cu_seqlens` block-diagonal causal packing & `labels = -100` gradient/attention split), `rlvr_and_duplexpo.py` (GRPO / Dr.GRPO / DAPO / GSPO / CISPO / SAPO, KL $k_3$ finite-difference check, MGRD counterfactual anti-deafness & DuplexPO critical windows), `sarsteer_and_redteam.py` (SARSteer SVD null-space safety steering & `AR-01`-`AR-08` fail-closed gate), `run_thinker_rl_safety.py` (real sarcasm WAVs & `omni_mini` S04-S06 ledger) | `Ch 16 / Ch 23-27`, `HB-03`, `HB-07`, [`codes/omni_mini/`](../codes/omni_mini/README_EN.md) |

## Real Audio Asset Resolution

The shared helper [`conftest.py`](conftest.py) recursively resolves bundled Audio Pack v2 WAV assets under [`assets/audio/v2/`](../assets/audio/v2/README_EN.md) (`hero/` and `scenes/`) first and transparently falls back to the 18 bundled real WAV masters in [`assets/audio/real_voice/downloaded/`](../assets/audio/real_voice/downloaded/). Across all five workshops, **28 smoke tests (`6+5+5+6+6`)** run identically under both `pytest` and standard-library `unittest`.

## One-Command Verification and Per-Workshop Runs

Run from the repository root (total runtime `< 5 s`):

```bash
# Run all 5 workshop smoke test suites (28 tests: 6+5+5+6+6) via the unified CLI
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s workshops -v

# Inspect the combined workshop + codes/omni_mini/ 6-station journey, or execute it end-to-end
.venv/bin/python scripts/omni_lab.py workshop journey
.venv/bin/python scripts/omni_lab.py workshop journey --run

# Execute each workshop's end-to-end --mode cpu-offline self-check
.venv/bin/python workshops/01_voice_agent_duplex/src/run_agent.py --mode cpu-offline
.venv/bin/python workshops/02_codec_eval_and_redlines/src/run_eval_suite.py --mode cpu-offline
.venv/bin/python workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py --mode cpu-offline
.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline
.venv/bin/python workshops/05_thinker_rl_and_safety/src/run_thinker_rl_safety.py --mode cpu-offline
```
