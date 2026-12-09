# Master Index of Pedagogical Code, 339 Exercises, and 112 Audio Experiments (By Chapter)

🌐 [简体中文](README.md) ｜ **English**

**[← Back to Project Home](../../README_EN.md)** · **[Full 25-Doc Overview](../../chapters_en/00_overview.md)** · **[Algorithm Coverage (`COVERAGE_EN.md`)](ch00/COVERAGE_EN.md)** · **[Third-Party Notice (`THIRD_PARTY_EN.md`)](ch00/THIRD_PARTY_EN.md)** · **[8 Layer-2 Research Handbooks](ch00/research_en/README.md)** · **[247-Repo Upstream Guide](ch00/upstream/README_EN.md)**

This directory is the SSOT for the textbook's Layer-1 zero-GPU workbench supporting all **25 bilingual chapters** (including [Ch. 10a](../../chapters_en/10a_data-engineering-and-multimodal-pretraining.md) with its standalone code and audio suite): **23 experiment suites**—composed of `1` `ch00` exercise script, `19` chapter runners (including `ch10a`), and `3` appendix verifiers—plus the Quickstart demo, **36 pure-NumPy core modules** (`core/*.py`), **339 stably numbered exercises** (`E00-01`–`E20-12` including `E10a-01`–`E10a-08`, plus 6 Appendix C Gate-3 theorem checks), **18 audio suites (112 deterministic WAVs)**, and **91 per-figure JSON verification reports** (backing **158 bilingual figures**).

Each shared numerical kernel lives once in its primary chapter under `core/` and is imported directly elsewhere. The shared [`ch00/`](ch00/) package also hosts [`cli_runner.py`](ch00/cli_runner.py) (unified CLI framework), [`io_contracts.py`](ch00/io_contracts.py), [`quickstart_demo.py`](ch00/quickstart_demo.py), the **247-repo 100%-pinned upstream lockfile** (9 categories, 5 tiers incl. `strong_copyleft`), and all **8 Layer-2 handbooks** (`HB-00`–`HB-07`). Heavy multi-GPU recipes stay isolated under [`ch00/research_en/`](ch00/research_en/README.md); every script here runs 100% offline on CPU inside `.venv`.

## Complete 23-Suite Chapter-by-Chapter Index

The table below maps all **23 experiment suites** (`ch00`–`ch18` including `ch10a`, plus `appendix_a`–`appendix_c`) to their chapters, pure-NumPy core modules (noting that the 6 facade modules in `ch13`–`ch18` split into 20 focused `<= 550`-line sub-modules), exercise ranges, deterministic WAV suites, per-figure JSON reports, and exact `-m` run commands from the repository root:

| Suite & Chapter Link | Pure-NumPy Core Modules (`core/*.py`, 36 logical) | Exercises (339 total) | Audio Suite (18 suites / 112 WAVs) | JSON Reports (91 total) | Exact Run Command (from repo root) |
|---|---|---|---|---|---|
| [`ch00`](ch00/) · [Ch. 0](../../chapters_en/00_math-foundations.md) | `math_foundations.py` (1) | `E00-01`–`E00-16` (16) | [4 WAVs](ch00/audio/MANIFEST.json) | 6 (`figure00`–`05`) | `.venv/bin/python -m codes.chapters.ch00.chapter00_exercises` |
| [`ch01`](ch01/) · [Ch. 1](../../chapters_en/01_problem-definition.md) | `rate_mismatch.py` (1) | `E01-01`–`E01-12` (12) | — | 3 (`figure06`–`08`) | `.venv/bin/python -m codes.chapters.ch01.chapter01_experiments` |
| [`ch02`](ch02/) · [Ch. 2](../../chapters_en/02_acoustic-frontends-ssl.md) | `stft_mel.py`, `receptive_field.py`, `ssl_kmeans_projector.py` (3) | `E02-01`–`E02-16` (16) | [6 WAVs](ch02/audio/MANIFEST.json) | 5 (`figure09`–`13`) | `.venv/bin/python -m codes.chapters.ch02.chapter02_experiments` |
| [`ch03`](ch03/) · [Ch. 3](../../chapters_en/03_neural-codecs-tokenizers.md) | `vq_rvq_fsq.py`, `vocoder_gan_flow.py` (2) | `E03-01`–`E03-18` (18) | [8 WAVs](ch03/audio/MANIFEST.json) | 6 (`figure14`–`19`) | `.venv/bin/python -m codes.chapters.ch03.chapter03_experiments` |
| [`ch04`](ch04/) · [Ch. 4](../../chapters_en/04_multistream-omni-architectures.md) | `delay_pattern.py`, `rope_tmrope.py`, `attention_kv_cache.py` (3) | `E04-01`–`E04-18` (18) | [2 WAVs](ch04/audio/MANIFEST.json) | 5 (`figure20`–`24`) | `.venv/bin/python -m codes.chapters.ch04.chapter04_experiments` |
| [`ch05`](ch05/) · [Ch. 5](../../chapters_en/05_asr-translation-speaker.md) | `ctc_rnnt_beam.py`, `s2st_waitk_diarize.py` (2) | `E05-01`–`E05-18` (18) | [6 WAVs](ch05/audio/MANIFEST.json) | 5 (`figure25`–`29`) | `.venv/bin/python -m codes.chapters.ch05.chapter05_experiments` |
| [`ch06`](ch06/) · [Ch. 6](../../chapters_en/06_tts-speech-generation.md) | `tts_align_prosody.py`, `tts_flow_g2p.py` (2) | `E06-01`–`E06-18` (18) | [6 WAVs](ch06/audio/MANIFEST.json) | 5 (`figure30`–`34`) | `.venv/bin/python -m codes.chapters.ch06.chapter06_experiments` |
| [`ch07`](ch07/) · [Ch. 7](../../chapters_en/07_audio-understanding-reasoning.md) | `clap_infonce_ser.py`, `interp_probing_patching.py` (2) | `E07-01`–`E07-16` (16) | [6 WAVs](ch07/audio/MANIFEST.json) | 5 (`figure35`–`39`) | `.venv/bin/python -m codes.chapters.ch07.chapter07_experiments` |
| [`ch08`](ch08/) · [Ch. 8](../../chapters_en/08_music-sfx-av-generation.md) | `flow_matching_dit.py`, `av_sync_sam_audio.py` (2) | `E08-01`–`E08-16` (16) | [6 WAVs](ch08/audio/MANIFEST.json) | 5 (`figure40`–`44`) | `.venv/bin/python -m codes.chapters.ch08.chapter08_experiments` |
| [`ch09`](ch09/) · [Ch. 9](../../chapters_en/09_full-duplex-dialogue.md) | `duplex_state_machine.py`, `vad_eot_hangover.py` (2) | `E09-01`–`E09-18` (18) | [10 WAVs](ch09/audio/MANIFEST.json) | 5 (`figure45`–`49`) | `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments` |
| [`ch10`](ch10/) · [Ch. 10](../../chapters_en/10_voice-agent-engineering.md) | `latency_simulator.py`, `turn_rollback_memory.py` (2) | `E10-01`–`E10-18` (18) | [6 WAVs](ch10/audio/MANIFEST.json) | 4 (`figure50`–`53`) | `.venv/bin/python -m codes.chapters.ch10.chapter10_experiments` |
| [`ch10a`](ch10a/) · [Ch. 10a](../../chapters_en/10a_data-engineering-and-multimodal-pretraining.md) | `data_pretraining.py` (1) | `E10a-01`–`E10a-08` (8) | [4 WAVs](ch10a/audio/MANIFEST.json) | 2 (`figure54`–`55`, archived in `ch11/reports/`) | `.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments` |
| [`ch11`](ch11/) · [Ch. 11](../../chapters_en/11_sft-preference-and-audio-rl.md) | `data_curriculum_mixer.py`, `grpo_dpo_diffro_toy.py` (2) | `E11-01`–`E11-18` (18) | [4 WAVs](ch11/audio/MANIFEST.json) | 4 (`figure56`, `57`, `57b`, `58`) | `.venv/bin/python -m codes.chapters.ch11.chapter11_experiments` |
| [`ch12`](ch12/) · [Ch. 12](../../chapters_en/12_streaming-serving-edge.md) | `kv_cache_vram.py`, `hetero_quantization.py`, `consistency_pruning_toy.py` (3) | `E12-01`–`E12-18` (18) | [8 WAVs](ch12/audio/MANIFEST.json) | 6 (`figure59`–`64`) | `.venv/bin/python -m codes.chapters.ch12.chapter12_experiments` |
| [`ch13`](ch13/) · [Ch. 13](../../chapters_en/13_evaluation-benchmarks-selection.md) | `wer_normalizer_traps.py` (1) | `E13-01`–`E13-16` (16) | — | 4 (`figure65`–`68`) | `.venv/bin/python -m codes.chapters.ch13.chapter13_experiments` |
| [`ch14`](ch14/) · [Ch. 14](../../chapters_en/14_spatial-array-enhancement-bridge.md) | `spatial_foa_bridge.py` (1) | `E14-01`–`E14-14` (14) | [8 WAVs](ch14/audio/MANIFEST.json) | 3 (`figure69`–`71`) | `.venv/bin/python -m codes.chapters.ch14.chapter14_experiments` |
| [`ch15`](ch15/) · [Ch. 15](../../chapters_en/15_continuous-and-diffusion-audio-lm.md) | `discrete_diffusion_toy.py` (1) | `E15-01`–`E15-14` (14) | [6 WAVs](ch15/audio/MANIFEST.json) | 3 (`figure72`–`74`) | `.venv/bin/python -m codes.chapters.ch15.chapter15_experiments` |
| [`ch16`](ch16/) · [Ch. 16](../../chapters_en/16_safety-watermarking-privacy.md) | `watermark_forgery_toy.py` (1) | `E16-01`–`E16-14` (14) | [8 WAVs](ch16/audio/MANIFEST.json) | 3 (`figure75`–`77`) | `.venv/bin/python -m codes.chapters.ch16.chapter16_experiments` |
| [`ch17`](ch17/) · [Ch. 17](../../chapters_en/17_embodied-av-avatars-gui-agents.md) | `multiclock_avatar_vla.py` (1) | `E17-01`–`E17-12` (12) | [4 WAVs](ch17/audio/MANIFEST.json) | 2 (`figure78`–`79`) | `.venv/bin/python -m codes.chapters.ch17.chapter17_experiments` |
| [`ch18`](ch18/) · [Ch. 18](../../chapters_en/18_multilingual-clinical-bioacoustics.md) | `tonal_clinical_bio_toy.py` (1) | `E18-01`–`E18-14` (14) | [10 WAVs](ch18/audio/MANIFEST.json) | 5 (`figure80`, `80b`, `81`, `82`, `82b`) | `.venv/bin/python -m codes.chapters.ch18.chapter18_experiments` |
| [`appendix_a`](appendix_a/) · [App. A](../../chapters_en/19_appendix-symbols-math.md) | `numerical_traps.py` (1) | `E19-01`–`E19-15` (15) | — | 1 (`figure83`) | `.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a` |
| [`appendix_b`](appendix_b/) · [App. B](../../chapters_en/20_appendix-guide.md) | `cascade_triage.py` (1) | `E20-01`–`E20-12` (12) | — | 1 (`figure84`) | `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b` |
| [`appendix_c`](appendix_c/) · [App. C](../../chapters_en/21_appendix-advanced-math.md) | Self-contained verifier (0) | 6 Gate-3 theorem checks | — | 3 (`figure85`–`87`) | `.venv/bin/python -m codes.chapters.appendix_c.verify_gate3` |
| **Total (23 Suites)** | **36 logical `core/*.py`** | **339 exercises + 6 checks** | **18 suites / 112 WAVs** | **91 JSON reports** | **1 base + 19 chapter + 3 appendix runners** |

The [15-Minute Quickstart](../../chapters_en/00a_quickstart.md) pairs with `.venv/bin/python -m codes.chapters.ch00.quickstart_demo`, chaining 16 kHz formant synthesis, 100 Hz Log-Mel, 25 Hz RVQ, and 1150 ms cascaded vs. 320 ms full-duplex latency.

All 91 per-figure JSON reports (backing **158 bilingual figures**) are emitted by [`scripts/make_quant_part1.py`](../../scripts/make_quant_part1.py) (`figure00`–`figure44`) and [`scripts/make_quant_part2.py`](../../scripts/make_quant_part2.py) (`figure45`–`figure87` including `57b`/`80b`/`82b`).

> **Specification Notes (`NeuCodec [4]*8` & Track B Extension)**: `ch03` (`E03-09`) models **NeuCodec** (`neuphonic/neucodec`, Apache-2.0 clean commercial replacement for X-Codec 2.0) with its verified **8D FSQ `[4]*8`** specification ($4^8 = 65{,}536$, $50\ \mathrm{Hz} = 800\ \mathrm{bps}$). `ch18` tonal $f_0$ experiments pair with [Ch. 18 §18.1](../../chapters_en/18_multilingual-clinical-bioacoustics.md#sec-18-1) as a Track B Core Extension alongside [Ch. 5 §5.3](../../chapters_en/05_asr-translation-speaker.md#sec-5-3).

## Unified CLI Quickstart and Full Zero-GPU Verification

After installing [`requirements.txt`](../../requirements.txt) in `.venv` from the repository root, run full chapters or use [`ch00/cli_runner.py`](ch00/cli_runner.py) flags across all **23/23** runners to filter by ID or difficulty tier (`--tier 1|2|3|4` for `T1 Warmup`, `T2 Derivation`, `T3 Code Lab`, `T4 System`), print step-by-step traces, or launch `--guide` audio audition cards:

```bash
# 1. Starter demo, full chapter suite, and Appendix C theorem checks
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m codes.chapters.appendix_c.verify_gate3

# 2. Unified CLI single-exercise, tier filter, step trace, JSON, and English output (ch10a example)
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --list --lang en
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --exercise E10a-01 --trace --lang en
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --tier 1 --trace --lang en
.venv/bin/python -m codes.chapters.ch10a.chapter10a_experiments --exercise E10a-03 --json --lang en

# 3. Blind audio audition guide (--guide), full unit tests, and portable CI gate
.venv/bin/python -m codes.chapters.ch04.examples.generate_ch04_audio --guide
.venv/bin/python -m codes.chapters.ch10a.examples.generate_ch10a_audio --guide
.venv/bin/python -m codes.chapters.ch11.examples.generate_ch11_audio --guide
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/run_portable_ci.py
```

All commands execute offline on CPU without modifying committed audio, figures, or JSON reports. On Windows PowerShell, set `$env:PYTHONUTF8 = "1"` first and replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`.

<a id="audio-inventory"></a>

## 18 Deterministic Audio Suites (112 WAVs), `--guide` Audition & `--check` Contract

The repository ships **18 standalone deterministic audio suites (112 WAV clips)**—including newly added `ch04` (2 clips), `ch10a` (4 clips), and `ch11` (4 clips)—generated by `examples/generate_chXX_audio.py`.

Every generator enforces five contracts: shared per-group export gain (no per-file peak normalization), `float64` round-to-even PCM16 parity, disabled HTML autoplay with a volume notice, [`ch00/io_contracts.py`](ch00/io_contracts.py) strict checks, and dual **`--check`** (zero-write read-only replay) plus **`--guide`** (3-step blind-audition card) support across all **18/18** suites.

| Audio Suite & Manifest | WAVs | Read-Only `--check` & `--guide` Module (prefix `.venv/bin/python -m`) | Core Acoustic Contrast & Failure Mode |
|---|---:|---|---|
| [`ch00/audio`](ch00/audio/MANIFEST.json) | 4 | `codes.chapters.ch00.examples.generate_ch00_audio --check` / `--guide` | 16 kHz clean sweep vs. 4 kHz aliasing foldback; 16-bit vs. 4-bit PCM quantization floor |
| [`ch02/audio`](ch02/audio/MANIFEST.json) | 6 | `codes.chapters.ch02.examples.generate_ch02_audio --check` / `--guide` | Clean vowel, STFT COLA round-trip, 40-bin vs. 8-bin Mel inversion, 50 vs. 12.5 Hz stride |
| [`ch03/audio`](ch03/audio/MANIFEST.json) | 8 | `codes.chapters.ch03.examples.generate_ch03_audio --check` / `--guide` | RVQ `Q=1/2/4` progressive fidelity, 3-level vs. 8-level FSQ grid, hard-chunk clicks vs. OLA |
| [`ch04/audio`](ch04/audio/MANIFEST.json) | 2 | `codes.chapters.ch04.examples.generate_ch04_audio --check` / `--guide` | Four-syllable `q=1` & `q=2..8` 0 ms alignment vs. +80 ms (1-frame) ghost double-echo smearing |
| [`ch05/audio`](ch05/audio/MANIFEST.json) | 6 | `codes.chapters.ch05.examples.generate_ch05_audio --check` / `--guide` | Clean speech, 5 dB SNR noise, silence-hallucination trigger, two speakers, and overlap mix |
| [`ch06/audio`](ch06/audio/MANIFEST.json) | 6 | `codes.chapters.ch06.examples.generate_ch06_audio --check` / `--guide` | Neutral/happy/low-slow prosody; CFG `w=1/3/8` under-guidance, balance, and formant overshoot |
| [`ch07/audio`](ch07/audio/MANIFEST.json) | 6 | `codes.chapters.ch07.examples.generate_ch07_audio --check` / `--guide` | Excited/calm/hesitant affect, composite soundscapes, and `A->B` vs. `B->A` event order |
| [`ch08/audio`](ch08/audio/MANIFEST.json) | 6 | `codes.chapters.ch08.examples.generate_ch08_audio --check` / `--guide` | Harmonic target + percussion residual mix + SAM Audio separation; sync vs. 120 ms AV drift |
| [`ch09/audio`](ch09/audio/MANIFEST.json) | 10 | `codes.chapters.ch09.examples.generate_ch09_audio --check` / `--guide` | 200 vs. 1200 ms turns, backchannel hold vs. false barge-in, true barge-in, echo loop, 440 Hz prefill |
| [`ch10/audio`](ch10/audio/MANIFEST.json) | 6 | `codes.chapters.ch10.examples.generate_ch10_audio --check` / `--guide` | 16 kHz wideband, 5% packet-loss zero-fill vs. linear PLC, Bluetooth HFP 8 kHz, PSTN 3.4 kHz, AEC leak |
| [`ch10a/audio`](ch10a/audio/MANIFEST.json) | 4 | `codes.chapters.ch10a.examples.generate_ch10a_audio --check` / `--guide` | Wild 2.88 dB noisy/clipped vs. Emilia 46.9 dB cleaned; Gen-0 natural prosody vs. Gen-8 monotone collapse |
| [`ch11/audio`](ch11/audio/MANIFEST.json) | 4 | `codes.chapters.ch11.examples.generate_ch11_audio --check` / `--guide` | WER reward-hacking robotic monotone vs. KL prosody guard; GRPO high-temp jitter vs. GSPO smooth alignment |
| [`ch12/audio`](ch12/audio/MANIFEST.json) | 8 | `codes.chapters.ch12.examples.generate_ch12_audio --check` / `--guide` | FP32 reference, mixed precision vs. INT4 vocoder buzz, W4A8/W4A4 fricatives, 2-step MeanFlow |
| [`ch14/audio`](ch14/audio/MANIFEST.json) | 8 | `codes.chapters.ch14.examples.generate_ch14_audio --check` / `--guide` | Noisy reverb, musical noise, observation adding, FOA binaural $\pm 45^\circ$ vs. mono collapse, 2/12 ms comb |
| [`ch15/audio`](ch15/audio/MANIFEST.json) | 6 | `codes.chapters.ch15.examples.generate_ch15_audio --check` / `--guide` | Reference phrase, low-rate buzz, unregularized vs. $\sigma$-VAE drift, 2-step vs. 8-step diffusion |
| [`ch16/audio`](ch16/audio/MANIFEST.json) | 8 | `codes.chapters.ch16.examples.generate_ch16_audio --check` / `--guide` | Authentic clip, partial splice, HF adversarial & prompt injection, waveform vs. latent watermark, McAdams |
| [`ch17/audio`](ch17/audio/MANIFEST.json) | 4 | `codes.chapters.ch17.examples.generate_ch17_audio --check` / `--guide` | Lip-sync anchor vs. 120 ms lag, robotic contact slip/impact, and VoiceGuard emergency stop in noise |
| [`ch18/audio`](ch18/audio/MANIFEST.json) | 10 | `codes.chapters.ch18.examples.generate_ch18_audio --check` / `--guide` | Mandarin four-tone collapse, stutter & dysarthria, cough/wheeze, bird chirp aliasing, bearing BPFO |

Alongside these 112 synthetic WAV clips, [`ch00/THIRD_PARTY_EN.md`](ch00/THIRD_PARTY_EN.md) and [HB-05](ch00/research_en/05_exercises_audio_and_labs.md) define the six-field provenance contract for 16 planned CC0 / CC-BY-4.0 real speech short anchors (governance locked, awaiting staged ingestion). Six zero-install bilingual browser labs ([`assets/readme/lab/README_EN.md`](../../assets/readme/lab/README_EN.md))—with Lab 5 organized into 4 focused tabs and Lab 6 split into `6A / 6B` tabs—also provide client-side WebAudio failure demonstrations.

> **Listening Safety Note**: Lower device volume and disable OS loudness normalization before auditioning clips. Use headphones for stereo and binaural suites (`ch09`, `ch14`) so players do not collapse channels to mono.

## Layer-2 Research Handbooks, 247-Repo Upstream Index, and Dual License

- **8 Layer-2 Source & Capstone Handbooks (`HB-00`–`HB-07`)**: [`ch00/research_en/README.md`](ch00/research_en/README.md)—includes [HB-05 339 Exercises & 112 WAVs Guide](ch00/research_en/05_exercises_audio_and_labs.md), [HB-06 88 Datasets / 88 Benchmarks / 17 Closed-Source Systems / Quantitative Matrices & `L01–L25` Licenses](ch00/research_en/06_benchmarks_errata_and_licenses.md), and [HB-07 End-to-End Full-Duplex Voice Agent & Omni SFT Capstone](ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).
- **Algorithm Coverage & Third-Party License Notice**: [`ch00/COVERAGE_EN.md`](ch00/COVERAGE_EN.md) · [`ch00/THIRD_PARTY_EN.md`](ch00/THIRD_PARTY_EN.md).
- **247-Repo Upstream Lockfile (9 Categories, 5 Tiers) & Isolation Guide**: [`ch00/SOURCES.lock.json`](ch00/SOURCES.lock.json) · [`ch00/upstream/README_EN.md`](ch00/upstream/README_EN.md)—all 247 entries pinned to live 40-char Git SHAs across Categories 1–9; **185** default fetchable (`permissive` 181 + `weak_copyleft` 4) and **62** opt-in, including **`strong_copyleft`** (2 GPL-3.0/AGPL-3.0 repos: `seed-vc`, `unsloth`; requires `--allow-copyleft`) and `non_commercial_research` (60 repos, requires `--allow-non-commercial`).
- **Figure (158 Figures), Site (33 pages/site) & PDF Build Toolchain**: [`scripts/README_EN.md`](../../scripts/README_EN.md) · [`reports/snapshots/2026-12.json`](../../reports/snapshots/2026-12.json).

**Dual License**: Original numerical kernels, scripts, and tests here use the **MIT License** ([`LICENSE`](../../LICENSE)); original textbook prose, handbooks, and figures use **CC BY-NC-SA 4.0** ([`LICENSE-DOCS`](../../LICENSE-DOCS)). All third-party upstream repositories, weights, and public corpora strictly retain their original licenses and are never relicensed.
