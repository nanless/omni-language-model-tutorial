# Workshop 4: Streaming Capacity, Edge Fallback, Watermarks, and E-Stop Safety Gates

🌐 [简体中文](README.md) ｜ **English**

This directory targets pre-launch production capacity budgeting, edge deployment preflight, and audiovisual physical safety gates. By default, it runs six classes of load and safety audits purely on CPU using bundled real speech and industrial-noise WAVs, and also provides an edge ONNX fallback stack check (`onnx-edge`) and a cloud `vLLM` Prometheus probe mode (`vllm-probe`).

## Workshop Objectives

- Measure hop-normalized real-time factor $\mathrm{RTF}_{\mathrm{hop}}$ and `TTFA` quantiles for streaming chunked computation on real speech, and compute binary-GiB concurrency capacity on a single 24 GiB GPU comparing BF16 against Thinker-FP8 + KV-FP8 (keeping the vocoder tail at FP16).
- Compare bit error rate (BER) survival after 4-stage RVQ re-encoding laundering between a 4–7 kHz high-band spread-spectrum watermark and a 400–2800 Hz latent subband QIM watermark.
- Verify PartialSpoof high-frequency noise-floor splice localization on real dual-speaker spliced audio, and sweep McAdams coefficient $\alpha$ anonymization versus intelligibility using pure-NumPy Levinson-Durbin LPC.
- Enforce ITU-R BT.1359 / EBU R37 lip-sync windows, Qwen2.5/3-Omni audiovisual clock grids, and factory voice E-stop SNR, braking clearance margin, and ISO 13850 hardware interlock rules.

## Module Data Flow

```text
  Bundled Real Speech & Industrial Noise WAVs (resolved automatically via workshops/conftest.py)
         │
         ├──▶ [streaming_rtf_bench.py] ──▶ RTF_hop / TTFA Quantiles & 24 GiB BF16/FP8 Concurrency Ledger
         ├──▶ [watermark_stress.py]    ──▶ High-Band Spread vs. Latent QIM Watermark BER Under 4-Stage RVQ Wash
         ├──▶ [spoof_and_privacy.py]   ──▶ PartialSpoof Splice Localization & McAdams Anonymization Trade-Off
         └──▶ [av_estop_guard.py]      ──▶ ITU-R BT.1359 Lip-Sync Gate & Factory Voice E-Stop Braking Clearance
                                                      │
                                                      ▼
                                              [run_edge_gate.py] ──▶ Combined Gate Report (overall_passed)
                                              (optional onnx-edge / vllm-probe production checks)
```

## File Manifest and Responsibilities

| File | Responsibility |
| :--- | :--- |
| [`__init__.py`](__init__.py) | Package entry point for Workshop 4 |
| [`src/__init__.py`](src/__init__.py) | Source subpackage initialization |
| [`src/streaming_rtf_bench.py`](src/streaming_rtf_bench.py) | Real-WAV streaming hop $\mathrm{RTF}_{\mathrm{hop}}$ and `TTFA` quantile benchmark plus binary-GiB BF16/FP8 VRAM ledger |
| [`src/watermark_stress.py`](src/watermark_stress.py) | Anti-laundering stress test comparing high-band spread-spectrum vs. latent subband QIM watermarks under 4-stage RVQ re-encoding |
| [`src/spoof_and_privacy.py`](src/spoof_and_privacy.py) | Dual-speaker PartialSpoof splice-interval localization and Levinson-Durbin LPC McAdams anonymization trade-off sweep |
| [`src/av_estop_guard.py`](src/av_estop_guard.py) | ITU-R BT.1359 / EBU R37 lip-sync gate, model clock grids, and factory voice E-stop braking clearance / ISO 13850 check |
| [`src/run_edge_gate.py`](src/run_edge_gate.py) | CLI entry point supporting `--mode cpu-offline`, `onnx-edge`, and `vllm-probe` |
| [`tests/__init__.py`](tests/__init__.py) | Test subpackage initialization |
| [`tests/test_ws04_smoke.py`](tests/test_ws04_smoke.py) | 6 smoke tests covering Audio Pack v2 resolution, streaming benchmarks, watermark laundering, spoof localization/anonymization, lip-sync/E-stop safety, and CLI |

## Quick Run and Unit Test Verification

Run from the repository root (requires only the repository `.venv`; runtime ~1–2 s):

```bash
# 1. Zero-GPU offline check of all streaming capacity, watermark, privacy, and physical safety gates (exit code 0)
.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline

# 2. Run all 6 unit tests for this workshop
.venv/bin/python -m unittest discover -s workshops/04_streaming_edge_and_safety/tests -v
```

During deployment, switch `--mode` to `onnx-edge` to verify edge `onnxruntime` / `sherpa-onnx` availability, or switch to `vllm-probe` (with `--metrics-url`) to inspect cloud service TTFA and KV-cache occupancy.

## Companion Reading and Related Links

- Workshops overview: [`workshops/README_EN.md`](../README_EN.md)
- Handbook 07 Workshop 4 walkthrough: [HB-07 · Workshop 4: Streaming Capacity, Edge Fallback, Watermarks and E-Stop Safety](../../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-04)
- Related engineering handbook: [HB-04 · Streaming Serving, Edge Engines, and Voice Agent Source Analysis](../../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md)
- Linked textbook chapters: [Chapter 22 · Omni-Modal Streaming Serving, Heterogeneous Quantization Gates, and Millisecond Rollback](../../chapters_en/22_streaming-serving-quant-rollback.md), [Chapter 27 · Omni-Modal Audio Safety Attack Surfaces, Defense-in-Depth Guardrails, and Safety Evaluation](../../chapters_en/27_audio-llm-safety-guardrails.md), [Chapter 28 · Partial Deepfake Localization, Active Audio Watermarks, Voiceprint Anonymization, and Global Compliance](../../chapters_en/28_forgery-localization-watermarks.md), [Chapter 37 · Elective Topic: Spatial Array Front-End Interfaces, Real-Time Avatars, and Embodied Safety E-Stop](../../chapters_en/37_elective-spatial-arrays-avatars-embodied.md)
