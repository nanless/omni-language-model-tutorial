# Real-World Audio Benchmark Corpus (`assets/audio/real_bench/`)

🌐 [简体中文](README.md) ｜ **English**

This directory stores the v3.0 textbook's **120 real-world benchmark Ogg/Opus clips** (`2,327,089 B` ≈ `2.22 MiB` total), organized across `part1/` (60 clips) and `part2/` (60 clips), and indexed centrally in [`MANIFEST_REAL.json`](MANIFEST_REAL.json) and [`audio_peaks_opus.json`](audio_peaks_opus.json). It is kept strictly physically isolated from the second-generation WAV asset pack [`assets/audio/v2/`](../v2/README_EN.md).

## Technical Specifications and Engineering Contracts

- **Container and Codec**: All 120 clips are `48 kHz Ogg/Opus` (verified by `OggS` + `OpusHead` magic bytes), comprising **105 mono clips** (`24 / 32 kbps`) and **15 stereo clips** (`48 / 64 kbps`, including `rb_t6` full-duplex left-user / right-assistant dual tracks and `rb_t5` / `rb_add_06` spatial pairs).
- **Shared Export Gain Red Line**: All 120 clips are partitioned into **20 shared-gain comparison groups** targeting `-18.0 dBFS` with peak ceiling `<= 0.85`. Every member in the same `group_id` shares one exact `export_gain` (intra-group spread `<= 1e-6`); per-file peak normalization or independent `loudnorm` is strictly prohibited so genuine loudness and distortion differences remain audible.
- **License Allowlist and Breakdown**: All 120 clips derive from public-domain or permissive real-recording masters and deterministic DSP comparisons, with the automated guard blocking `SPDX=NONE`, `CC BY-NC-ND`, and `LDC`:
  - Public Domain / Public Domain Mark 1.0 (`Public-Domain-Mark-1.0`: 45 + `CC-PDM-1.0`: 40 + `Public-Domain`: 1): **86 clips**;
  - `CC0-1.0`: **16 clips**;
  - `CC-BY-3.0` (8 clips) and `CC-BY-4.0` (2 clips): **10 clips**;
  - CWRU public academic bearing dataset (`CWRU-Public-Academic`): **1 clip**;
  - Multi-source mixes combining the permissive licenses above (e.g., `CC-PDM-1.0 AND CC0-1.0`): **7 clips**.
- **Waveform Peak Index**: [`audio_peaks_opus.json`](audio_peaks_opus.json) indexes all **120** Opus clips, binding each entry to its exact `sha256` and `num_bins = 160` integer peaks in `[0..100]` so the offline static course site and browser players render waveform progress bars without decoding audio up front.

## 20 Shared-Gain Comparison Groups

| Group ID | Clips | Shared `export_gain` | Teaching and Benchmark Comparison Topic |
| :--- | ---: | ---: | :--- |
| `golden_bundle` | 2 | `0.961442` | Book-wide core anchors (bilingual Mandarin read speech + English meeting dialogue) |
| `rb_add_01` | 2 | `1.011648` | Mandarin four-tone contrast vs. authentic Cantonese nine-tone/six-contour dialect clips |
| `rb_add_02` | 2 | `0.839468` | Flow-matching / neural vocoder smoothing and high-frequency comb artifacts vs. human original |
| `rb_add_03` | 2 | `0.866462` | Cross-lingual (ZH->EN) spectral-envelope timbre preservation and prosody transfer |
| `rb_add_04` | 2 | `0.962913` | Local 120 ms windowed spread-spectrum watermark vs. `16 kbps Opus` re-encoding survival |
| `rb_add_05` | 2 | `0.676305` | 120 BPM real clay-drum audiovisual sync (`0 ms` vs. `+250 ms` half-beat DeSync) |
| `rb_add_06` | 2 | `0.968135` | Binaural stereo-to-mono collapse and `+3`-semitone music transposition / speed-up |
| `rb_m1` | 7 | `0.633105` | Codec bitrate (wideband / `12k` / `6k`), frame rate (`50 Hz` vs. `12.5 Hz`), and phase collapse |
| `rb_m2` | 6 | `0.539225` | Ultra-low-bitrate RVQ codebook depth $Q=1/2/4/8$ progressive reconstruction and four-tone collapse |
| `rb_t0` | 12 | `0.955112` | `Vol. 0` acoustic physics and front-end discretization comparisons |
| `rb_t1` | 12 | `0.836235` | ASR hard-case stress tests (code-switching `rb_t1_02`, strong reverberation `rb_t1_07`, etc.) |
| `rb_t2` | 6 | `0.869503` | Speaker diarization, multi-speaker overlap barge-in, and voiceprint channel shift |
| `rb_t3` | 8 | `1.089788` | General soundscapes, instrument acoustics, bioacoustics, and industrial bearing vibration |
| `rb_t4` | 7 | `0.830320` | Paralinguistics, tonal sarcasm, stress shifts, and non-verbal vocal events |
| `rb_t5` | 10 | `0.829398` | Multi-hop reasoning, binaural localization (4x stereo `48 kbps`), and omni scene understanding |
| `rb_t6` | 10 | `0.952420` | Full-duplex stereo `64 kbps` (`Ch0=User / Ch1=Assistant`): backchannels, barge-in, pauses, and echo |
| `rb_t7` | 5 | `0.684519` | RL anti-blindness counterfactual masking / tone ablation and benign emergency anti-false-refusal |
| `rb_t8` | 9 | `0.794476` | Speech enhancement, RIR reverb, AEC residual echo, `62.5 ppm` clock drift, and VAD/KWS |
| `rb_t9` | 7 | `0.591107` | Target Speaker Extraction (TSE) enrollment/mix/clean triplets and long-window boundary switches |
| `rb_t10` | 7 | `0.820353` | Forgery vocoder boundaries, spread-spectrum watermark robustness, and dual-source music vocal separation |

## Automated Guard (Guard `N-05`)

Run [`scripts/audit_audio_real_bench.py`](../../../scripts/audit_audio_real_bench.py) using only the Python standard library to enforce six hard gates at once: physical isolation from `MANIFEST_V2.json`, existence and exact SHA-256/byte-length of all 120 files, Ogg/Opus header magic bytes, license allowlist, shared-gain invariants across all 20 groups, 160-bin validation of `audio_peaks_opus.json`, and **120/120 zero-orphan citation coverage across chapters and interactive tools**:

```bash
.venv/bin/python scripts/audit_audio_real_bench.py
.venv/bin/python scripts/audit_audio_real_bench.py --json
```

## Related Links

- Manifest and waveform peaks: [`MANIFEST_REAL.json`](MANIFEST_REAL.json), [`audio_peaks_opus.json`](audio_peaks_opus.json)
- Parallel WAV asset pack: [`assets/audio/v2/README_EN.md`](../v2/README_EN.md)
- Third-party attribution ledger: [`THIRD_PARTY.md`](../../../THIRD_PARTY.md)
