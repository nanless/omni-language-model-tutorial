# Workshop 2: Codec Probes, Bilingual MER, and Four-Red-Lines CI

🌐 [简体中文](README.md) ｜ **English**

This directory implements the textbook's Four Audio Evaluation Red Lines and Fifth Compliance Gate as a CPU-only, reproducible, file-driven CI pipeline. Every acoustic and text metric is computed live from bundled real WAV probes and a version-pinned normalizer, written to JSON on disk, and then audited by an independent gatekeeper that can verify either this workshop's run or any external measured JSON artifact.

## Workshop Objectives

- Compute code-switched Chinese-English MER, CER, WER, and word-level DP diffs using a version-pinned bilateral normalizer (`omni-bilingual-norm-v1.0` + SHA-256 fingerprint) to eliminate normalization drift across evaluation rounds.
- Measure three codec and quantization artifact probes directly on bundled real WAV audio: Mandarin four-tone $f_0$ RMSE (in cents), 4–8 kHz fricative energy retention (`fricative_keep`), and zero-mean SI-SDR (dB).
- Enforce the Four Red Lines from measured JSON (same-panel blind CMOS, bilingual MER / text retention / `SIM-o` / judge flip rate, hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ and TTFA, and quantized SER / SI-SDR / fricative retention / vocoder tail dtype) together with the Fifth Compliance Gate (four-layer SBOM licensing and watermark survival).
- Verify the `AR-01` counterfactual audio-masking auditory-blindness gate (distinguishing real acoustic grounding from text-only shortcuts), SI-SDR scale invariance, and Hungarian optimal-assignment multi-speaker `cpWER` and exact `DER` (`MS / FA / SC`) decomposition.
- Verify fail-closed blocking: an FP8 Thinker + FP16 vocoder candidate is approved, while an INT4 vocoder candidate with license taint is blocked automatically.

## Module Data Flow

```text
  Code-Switched Ref/Hyp Text ──▶ [mer_normalizer.py] (Pinned Bilateral Norm + MER/CER/WER/DP Diff) ──┐
                                                                                                      ▼
  Bundled Real WAV (Tones/Voice) ─▶ [acoustic_probes.py] (f0 cents / 4-8 kHz Fricative / SI-SDR) ─▶ [run_eval_suite.py]
                                                                                                      │
                                                                                             Write Measured JSON
                                                                                                      ▼
                                                            [redlines_ci.py] ──▶ Four Red Lines + Gate 5 Verdict (approved / blocked)

  Masked Audio / Multi-Speaker Align ──▶ [diarization_and_ar01.py] (AR-01 Blindness Gate + Hungarian cpWER / DER Split) ──▶ [test_ws02_smoke.py]
```

## File Manifest and Responsibilities

| File | Responsibility |
| :--- | :--- |
| [`__init__.py`](__init__.py) | Package entry point for Workshop 2 |
| [`src/__init__.py`](src/__init__.py) | Source subpackage initialization |
| [`src/mer_normalizer.py`](src/mer_normalizer.py) | `PinnedBilingualNormalizer` bilateral text normalization and bilingual MER/CER/WER word-level DP diff |
| [`src/acoustic_probes.py`](src/acoustic_probes.py) | Pure-NumPy real-WAV probes: Mandarin four-tone $f_0$ RMSE (cents), `4–8 kHz` fricative retention, and SI-SDR |
| [`src/diarization_and_ar01.py`](src/diarization_and_ar01.py) | `AR-01` counterfactual audio-masking auditory-blindness gate, Hungarian optimal-assignment `cpWER`, and exact `DER` (`MS/FA/SC`) decomposition |
| [`src/redlines_ci.py`](src/redlines_ci.py) | File-driven Four-Red-Lines + Fifth Compliance Gate CI auditor (checking both the 2.0 pp workshop line and the stricter 1.5 pp Appendix B line) |
| [`src/run_eval_suite.py`](src/run_eval_suite.py) | CLI entry point supporting `--mode cpu-offline` measured-JSON generation and `--metrics-json <path>` external JSON auditing |
| [`tests/__init__.py`](tests/__init__.py) | Test subpackage initialization |
| [`tests/test_ws02_smoke.py`](tests/test_ws02_smoke.py) | 5 smoke tests covering pinned bilingual normalization and DP diff, real-WAV probes, measured-JSON Four-Red-Lines CI, `AR-01` blindness gate, and Hungarian `cpWER`/`DER` decomposition |

## Quick Run and Unit Test Verification

Run from the repository root (requires only the repository `.venv`; runtime ~1 s):

```bash
# 1. Zero-GPU offline check of real-WAV probes, bilingual MER, and Four-Red-Lines CI (exit code 0)
.venv/bin/python workshops/02_codec_eval_and_redlines/src/run_eval_suite.py --mode cpu-offline

# 2. Run all 5 unit tests for this workshop
.venv/bin/python -m unittest discover -s workshops/02_codec_eval_and_redlines/tests -v
```

The offline run writes bilingual MER, four-tone $f_0$ (cents), 4–8 kHz fricative retention, and SI-SDR to `measured_redlines_metrics.json`, then audits the Four Red Lines and Fifth Compliance Gate exclusively from that file. By default, the FP8 Thinker + FP16 vocoder candidate is approved while the INT4 vocoder candidate with `CC-BY-NC-4.0` taint is blocked.

To audit an existing evaluation artifact independently, pass the measured JSON path directly:

```bash
.venv/bin/python workshops/02_codec_eval_and_redlines/src/run_eval_suite.py --metrics-json <path/to/metrics.json>
```

## Companion Reading and Related Links

- Workshops overview: [`workshops/README_EN.md`](../README_EN.md)
- Handbook 07 Workshop 2 walkthrough: [HB-07 · Workshop 2: Codec Probes, Bilingual MER and Four-Red-Lines CI](../../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-02)
- Related engineering handbooks: [HB-01 · Neural Audio Codecs and Speech Tokenizer Reproduction](../../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md), [HB-06 · Evaluation Methodology, Single-Source Leaderboards and Four-Layer License Ledger](../../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)
- Linked textbook chapters: [Chapter 6 · Streaming ASR Core Algorithms and Decoding Engines](../../chapters_en/06_streaming-asr-core-algorithms.md), [Chapter 8 · ASR Engineering, Word-Level Forced Alignment, Failure Diagnostics, and Simultaneous Speech Translation](../../chapters_en/08_asr-engineering-alignment-and-st.md), [Chapter 17 · Pluggable Streaming Speech Output Interfaces and Neural Audio Codec Foundations](../../chapters_en/17_pluggable-speech-output-codecs.md), [Chapter 31 · Audio Evaluation Principles, Four Red Lines, Eight Elements, and Anti-Shortcut Engineering](../../chapters_en/31_eval-principles-anti-shortcuts.md)
