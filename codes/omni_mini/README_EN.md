# Omni-Mini: 6-Station Stateful Pure-NumPy End-to-End Pipeline (`codes/omni_mini/`)

🌐 [简体中文](README.md) ｜ **English**

**[← Back to Project Home](../../README_EN.md)** · **[40 v3 Kernels](../kernels/README_EN.md)** · **[10 GPU/Live Recipes](../recipes/README_EN.md)** · **[18 Micro-Toys](../toys/README_EN.md)** · **[5 Workshops](../../workshops/README_EN.md)**

This directory implements the v3.0 **6-station stateful pure-NumPy end-to-end audio-LLM pipeline (`S01`–`S06`)**. Using only the Python 3.10+ standard library and `numpy>=1.26`—with zero GPU, weights, or network access—it links clock-drift compensation and denoising, forced alignment and Audio-Zoom re-listening, 900 ms full-duplex barge-in rollback, anti-blindness packing and MGRD RL, SARSteer orthogonal safety and watermarking, and a fail-closed graduation gate in seconds.

## Six-Station Data Flow and Artifact Handoff

`run_journey()` executes the selected stations inside `out_dir`. When you request a single station or sub-range (such as `--station S03` or `--station S02..S04`), the orchestrator in [`__init__.py`](__init__.py) automatically runs any missing prerequisite stations so state JSONs and WAV artifacts stay consistent:

```text
s01_listen_clear.py ──▶ s01_state.json + s01_clean.wav
        │
        ├──▶ s02_understand_and_zoom.py ──▶ s02_state.json
        │            │
        │            ▼
        ├──▶ s03_duplex_and_rollback.py ──▶ s03_state.json + s03_duplex_stereo.wav
        │            │
        │            ▼
        │    s04_train_without_blindness.py ──▶ s04_state.json
        │            │
        ├────────────┴──▶ s05_safety_guardrails.py ──▶ s05_state.json + s05_watermarked.wav
        │
        └──────────────▶ s06_eval_graduation_gate.py ──▶ omni_mini_graduation_report.json
```

## Station Inventory

| Station | Module | Consumed State | Written Artifacts | Core Mechanism & Gate Metrics |
|---|---|---|---|---|
| `S01` | [`s01_listen_clear.py`](s01_listen_clear.py) | Bundled real master / excitation | `s01_state.json`, `s01_clean.wav` | 62.5 ppm dual-crystal SRO drift compensation + WOLA Wiener denoise and SI-SDR gain |
| `S02` | [`s02_understand_and_zoom.py`](s02_understand_and_zoom.py) | `s01_state.json` | `s02_state.json` | CTC word-level forced alignment, 3D TMRoPE wall-clock anchoring, and 12.5→100 Hz Audio-Zoom |
| `S03` | [`s03_duplex_and_rollback.py`](s03_duplex_and_rollback.py) | `s01_state.json`, `s02_state.json` | `s03_state.json`, `s03_duplex_stereo.wav` | 900 ms barge-in, NLMS AEC, VAP turn projection, played-ms ledger, and DeltaNet rollback |
| `S04` | [`s04_train_without_blindness.py`](s04_train_without_blindness.py) | `s03_state.json` | `s04_state.json` | Varlen `cu_seqlens` packing, `labels=-100` masking, KL $k_3$, and MGRD counterfactual gate |
| `S05` | [`s05_safety_guardrails.py`](s05_safety_guardrails.py) | `s01_state.json`, `s04_state.json` | `s05_state.json`, `s05_watermarked.wav` | SARSteer SVD null-space projection, QIM blind watermark, and ASVspoof `min-tDCF` check |
| `S06` | [`s06_eval_graduation_gate.py`](s06_eval_graduation_gate.py) | All `s01`–`s05` JSONs & 3 WAVs | `omni_mini_graduation_report.json` | Fail-closed graduation gate auditing all five station ledgers, WAV integrity, and red lines |

## Running via `omni_lab.py workshop journey`

Use the unified CLI [`scripts/omni_lab.py`](../../scripts/omni_lab.py) `workshop journey` subcommand to inspect the full journey, execute all six stations end to end, or persist artifacts from any subset to a custom directory:

```bash
# 1. Inspect the 6-station Omni-Mini and 5-workshop roadmap (zero disk writes)
.venv/bin/python scripts/omni_lab.py workshop journey

# 2. Run all 6 stations (S01..S06) end to end (defaults to a temporary output dir)
.venv/bin/python scripts/omni_lab.py workshop journey --run

# 3. Run a targeted station or range (missing prerequisites run automatically) with saved outputs
.venv/bin/python scripts/omni_lab.py workshop journey --run --station S03 --out /tmp/omni_mini_demo
.venv/bin/python scripts/omni_lab.py workshop journey --run --station S01..S06 --out /tmp/omni_mini_full --json

# 4. Run the combined Omni-Mini and Workshop 5 regression tests
.venv/bin/python -m unittest tests/test_omni_mini_and_ws05.py -v
```
