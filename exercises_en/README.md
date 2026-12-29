# Vol. 7 Standalone Solutions Index (38 Chapter Workbooks and 16 System-Design Capstones)

🌐 [简体中文](../exercises/README.md) ｜ **English**

This directory serves as the master index for Volume VII of the *Omni-Modal and Speech Language Models Tutorial*. It brings together all **38 standalone chapter and appendix solution workbooks (`ex01`–`ex38`, 420 zero-GPU CLI exercises)** and **1 unified system-design capstone book ([`capstones.md`](capstones.md), 16 capstones `CAP-01`–`CAP-16`)**. All 420 chapter exercises are registered in `schema/exercise_registry_v3.json`, and every numbered equation uses the dedicated solution namespace `\tag{S<c>-<k>}` so it never collides with main-text equation tags.

> **Two Separate Exercise Pools (Counted Independently)**:
> - **420 chapter and appendix CLI exercises (`ex01`–`ex38`)**: Spanning all 37 chapters across Volumes I–VI plus Appendix C in Volume VII, every exercise supports deterministic offline pure-NumPy replay via `omni_lab.py run`, and 48 exercises provide automated student stub checks via `omni_lab.py check`.
> - **16 architecture-level system-design capstones ([`capstones.md`](capstones.md) · `CAP-01`–`CAP-16`)**: Covering front-end clock skew, streaming ASR, omni backbones, pluggable codecs, full-duplex gateways, agent rollback, streaming serving, pretraining and online RL, defense-in-depth safety, evaluation platforms, acoustic generation, and embodied emergency stop, each paired with a 100-point rubric and tracked separately from the 420 CLI exercises.

## Common CLI Commands (`scripts/omni_lab.py`)

From the repository root with `.venv` active, use the unified CLI router to inspect mappings, trace deterministic solutions, verify student stubs, or smoke-test all zero-GPU workshops:

```bash
.venv/bin/python scripts/omni_lab.py list --lang en     # Show chapter, package, and ID map
.venv/bin/python scripts/omni_lab.py run ch01 --list    # List executable exercises for a chapter
.venv/bin/python scripts/omni_lab.py run E01-08 --trace # Print step-by-step numerical trace
.venv/bin/python scripts/omni_lab.py check ch01         # Verify student TODO stubs for a chapter
.venv/bin/python scripts/omni_lab.py check --progress   # Track completion across 48 student tasks
.venv/bin/python scripts/omni_lab.py workshop smoke     # Run all zero-GPU workshop smoke tests
```

## Volume Summary (Vol.1–Vol.7)

| Volume | Scope | Workbooks | Exercise Range | CLI Count | Linked Capstones |
|---|---|---:|---|---:|---|
| **Vol.1 · Perception and ASR** | Chapters 1–9 | 9 | `E01-01–E09-12` | 104 | [`CAP-01`](capstones.md#cap-01)–[`CAP-03`](capstones.md#cap-03) |
| **Vol.2 · Understanding and Omni Backbones** | Chapters 10–16 | 7 | `E10-01–E16-11` | 78 | [`CAP-04`](capstones.md#cap-04)–[`CAP-05`](capstones.md#cap-05) |
| **Vol.3 · Speech Output, Duplex, and Serving** | Chapters 17–22 | 6 | `E17-01–E22-12` | 70 | [`CAP-06`](capstones.md#cap-06)–[`CAP-10`](capstones.md#cap-10) |
| **Vol.4 · Pretraining, Fine-Tuning, RL, and Safety** | Chapters 23–28 | 6 | `E23-01–E28-11` | 67 | [`CAP-11`](capstones.md#cap-11)–[`CAP-13`](capstones.md#cap-13) |
| **Vol.5 · Corpora, Benchmarks, and Case Studies** | Chapters 29–34 | 6 | `E29-01–E34-10` | 61 | [`CAP-14`](capstones.md#cap-14) |
| **Vol.6 · Frontier Electives** | Chapters 35–37 | 3 | `E35-01–E37-11` | 34 | [`CAP-15`](capstones.md#cap-15)–[`CAP-16`](capstones.md#cap-16) |
| **Vol.7 · Appendix C Advanced Derivations** | Appendix C | 1 | `E38-01–E38-06` | 6 | — |
| **Total (Chapter and Appendix CLI Pool)** | **Ch. 1–37 + App. C** | **38** | **`E01-01–E38-06`** | **420** | **Plus [`16 CAPs`](capstones.md) (counted separately)** |

---

## Vol.1 · Acoustic Foundations, Front-Ends, SSL, ASR, and Multi-Speaker Processing (9 Workbooks · 104 Exercises)

| # | Standalone Solution Workbook | Range | Count |
|---:|---|---|---:|
| 1 | [Chapter 1 · Problem Definition, Rate Mismatch, Cascade Bottlenecks, and Six Omni-Modal Paradigms](ex01_problem-definition.md) | `E01-01–E01-10` | 10 |
| 2 | [Chapter 2 · Digital Audio Containers, Hardware Clock Drift, and Classical Acoustic Features](ex02_audio-io-physics-classical-features.md) | `E02-01–E02-12` | 12 |
| 3 | [Chapter 3 · Speech Front-End Gating: Denoising, Post-AEC Dual-Path Bifurcation, Wake-Word Detection, and Multi-Tier Endpointing](ex03_front-end-enhancement-aec-kws-vad.md) | `E03-01–E03-12` | 12 |
| 4 | [Chapter 4 · Modern Continuous Audio Encoder Backbones and Cross-Modal Norm Calibration](ex04_continuous-audio-encoders-alignment.md) | `E04-01–E04-11` | 11 |
| 5 | [Chapter 5 · Eight Families of Self-Supervised Speech and General Audio Representation Learning](ex05_self-supervised-speech-audio-ssl.md) | `E05-01–E05-11` | 11 |
| 6 | [Chapter 6 · Streaming ASR Core Algorithms and Decoding Engines](ex06_streaming-asr-core-algorithms.md) | `E06-01–E06-12` | 12 |
| 7 | [Chapter 7 · Flagship ASR Architectures and Frontier Evolution](ex07_flagship-asr-architectures.md) | `E07-01–E07-12` | 12 |
| 8 | [Chapter 8 · ASR Engineering, Word-Level Forced Alignment, Failure Diagnostics, and Simultaneous Speech Translation](ex08_asr-engineering-alignment-and-st.md) | `E08-01–E08-12` | 12 |
| 9 | [Chapter 9 · Speaker Intelligence, Cocktail-Party Speech Separation, and Audio-Visual Lip-Reading](ex09_speaker-diarization-tse-avsr.md) | `E09-01–E09-12` | 12 |

## Vol.2 · General Audio Understanding, Paralinguistics, Omni Backbones, Reasoning, and Interpretability (7 Workbooks · 78 Exercises)

| # | Standalone Solution Workbook | Range | Count |
|---:|---|---|---:|
| 10 | [Chapter 10 · General Soundscapes, Sound Event Detection, Music Understanding, and LALM Evolution](ex10_general-audio-sed-music-lalm.md) | `E10-01–E10-11` | 11 |
| 11 | [Chapter 11 · Paralinguistics, Emotion and Sarcasm Recognition, Speaker Debiasing, and Auditory Scene Analysis](ex11_paralinguistics-emotion-asa.md) | `E11-01–E11-10` | 10 |
| 12 | [Chapter 12 · Omni-Modal Backbone Internals: TMRoPE and DeltaNet](ex12_omni-backbone-tmrope-deltanet.md) | `E12-01–E12-12` | 12 |
| 13 | [Chapter 13 · Dissecting Omni-Modal Understanding Backbones (Part 1): Dual-Brain Sparse MoE and Frontier Flagships](ex13_omni-thinker-architectures-part1.md) | `E13-01–E13-11` | 11 |
| 14 | [Chapter 14 · Dissecting Omni-Modal Understanding Backbones (Part 2): Edge-Lightweight, Anti-Forgetting Isolation, and Single-Stream Evolution](ex14_omni-thinker-architectures-part2.md) | `E14-01–E14-11` | 11 |
| 15 | [Chapter 15 · Acoustic Multi-Hop Reasoning, Long-Context Memory, and Audio Tool-Calling](ex15_acoustic-reasoning-long-memory.md) | `E15-01–E15-12` | 12 |
| 16 | [Chapter 16 · Mechanistic Interpretability for Audio LLMs: AudioSAE and SARSteer Orthogonal Safety Steering](ex16_mechanistic-interp-audiosae-steer.md) | `E16-01–E16-11` | 11 |

## Vol.3 · Streaming Speech Output, Full-Duplex Interaction, Voice Agents, and Serving (6 Workbooks · 70 Exercises)

| # | Standalone Solution Workbook | Range | Count |
|---:|---|---|---:|
| 17 | [Chapter 17 · Pluggable Streaming Speech Output Interfaces and Neural Audio Codec Foundations](ex17_pluggable-speech-output-codecs.md) | `E17-01–E17-12` | 12 |
| 18 | [Chapter 18 · Full-Duplex Real-Time Interaction Foundations: The 16-Step Mic-to-Ear Chain, WebRTC/AEC3, and Turn Projection](ex18_full-duplex-16step-webrtc-svad.md) | `E18-01–E18-12` | 12 |
| 19 | [Chapter 19 · Full-Duplex Dialogue Architectures (Part I): Parallel Dual-Stream, Time-Division Multiplexing, and Codec-Free Continuous Streams](ex19_full-duplex-parallel-tdm-continuous.md) | `E19-01–E19-11` | 11 |
| 20 | [Chapter 20 · Full-Duplex Dialogue Architectures (Part II): Frozen Bypasses, State-Space Models, and Native Frontiers](ex20_full-duplex-bypass-ssm-architectures.md) | `E20-01–E20-11` | 11 |
| 21 | [Chapter 21 · Real-Time Voice Agent Architecture, Production Edge Cases, and System Selection](ex21_voice-agents-frameworks-edge-cases.md) | `E21-01–E21-12` | 12 |
| 22 | [Chapter 22 · Omni-Modal Streaming Serving, Heterogeneous Quantization Gates, and Millisecond Rollback](ex22_streaming-serving-quant-rollback.md) | `E22-01–E22-12` | 12 |

## Vol.4 · Multimodal Pretraining, Fine-Tuning, Online RL, and Audio Safety (6 Workbooks · 67 Exercises)

| # | Standalone Solution Workbook | Range | Count |
|---:|---|---|---:|
| 23 | [Chapter 23 · Dual-Track Audio Data Curation and Omni-Modal Pretraining](ex23_data-pipelines-omni-pretraining.md) | `E23-01–E23-11` | 11 |
| 24 | [Chapter 24 · Multimodal Supervised Fine-Tuning (SFT), Anti-Forgetting, and Offline Preference Optimization](ex24_multimodal-sft-offline-preference.md) | `E24-01–E24-11` | 11 |
| 25 | [Chapter 25 · Audio Online Reinforcement Learning (Part I): Policy Gradient Intuition, KL Estimators, and Six RLVR Optimizers](ex25_audio-online-rl-optimizers.md) | `E25-01–E25-12` | 12 |
| 26 | [Chapter 26 · Audio Online Reinforcement Learning (Part II): Four Thinker Battlefields and Differentiable Reward Boundaries](ex26_audio-online-rl-domains.md) | `E26-01–E26-11` | 11 |
| 27 | [Chapter 27 · Omni-Modal Audio Safety Attack Surfaces, Defense-in-Depth Guardrails, and Safety Evaluation](ex27_audio-llm-safety-guardrails.md) | `E27-01–E27-11` | 11 |
| 28 | [Chapter 28 · Partial Deepfake Localization, Active Audio Watermarks, Voiceprint Anonymization, and Global Compliance](ex28_forgery-localization-watermarks.md) | `E28-01–E28-11` | 11 |

## Vol.5 · Audio Corpora, Evaluation Benchmarks, and Multi-Model Case Studies (6 Workbooks · 61 Exercises)

| # | Standalone Solution Workbook | Range | Count |
|---:|---|---|---:|
| 29 | [Chapter 29 · Speech Recognition, Chinese Dialects, Multi-Speaker, and Audiovisual Corpora with 9 Industrial Annotation Formats](ex29_corpora-asr-dialects-speaker.md) | `E29-01–E29-10` | 10 |
| 30 | [Chapter 30 · Soundscapes, Music, Full-Duplex, and 12 Industrial Annotation Formats](ex30_corpora-understanding-annotations.md) | `E30-01–E30-10` | 10 |
| 31 | [Chapter 31 · Evaluation Principles, Four Red Lines, and Anti-Shortcut Methods](ex31_eval-principles-anti-shortcuts.md) | `E31-01–E31-11` | 11 |
| 32 | [Chapter 32 · Tracks 1–2 Benchmarks and 20 Diagnostic Cases](ex32_benchmarks-tracks-1-2-cases.md) | `E32-01–E32-10` | 10 |
| 33 | [Chapter 33 · Tracks 3–5 Benchmarks and 24 Diagnostic Cases](ex33_benchmarks-tracks-3-5-cases.md) | `E33-01–E33-10` | 10 |
| 34 | [Chapter 34 · Tracks 6–7, Zero-Fabrication Hard Cases, and Selection](ex34_benchmarks-tracks-6-7-hardcases.md) | `E34-01–E34-10` | 10 |

## Vol.6 · Electives on Acoustic Generation, Music Separation, and Spatial Embodied Audio (3 Workbooks · 34 Exercises)

| # | Standalone Solution Workbook | Range | Count |
|---:|---|---|---:|
| 35 | [Chapter 35 · Modern Acoustic Generation](ex35_elective-modern-acoustic-generation.md) | `E35-01–E35-12` | 12 |
| 36 | [Chapter 36 · Music Generation, Foley SFX, and Multimodal Source Separation](ex36_elective-music-sfx-av-separation.md) | `E36-01–E36-11` | 11 |
| 37 | [Chapter 37 · Spatial Arrays, Real-Time Avatars, and Embodied Safety](ex37_elective-spatial-arrays-avatars-embodied.md) | `E37-01–E37-11` | 11 |

## Vol.7 · Appendix C Derivations and Unified System-Design Capstones

### Appendix C Standalone Solutions (1 Workbook · 6 Exercises)

| # | Standalone Solution Workbook | Range | Count |
|---:|---|---|---:|
| 38 | [Appendix C · Gate-3 Advanced Mathematical Derivations](ex38_appendix-advanced-math.md) | `E38-01–E38-06` | 6 |

### Unified System-Design Capstones (1 Book · 16 Capstones `CAP-01`–`CAP-16`)

All 16 five-part architecture problems and their 100-point rubrics live in [Vol. 7 Unified System-Design Capstones (`capstones.md`)](capstones.md):

- **Vol.1 Perception and ASR**: [`CAP-01`](capstones.md#cap-01) (multi-hardware clock drift and dual-branch AEC), [`CAP-02`](capstones.md#cap-02) (multi-dialect code-switching streaming ASR with hotwords), and [`CAP-03`](capstones.md#cap-03) (multilingual meeting ASR, ST, diarization, and AVSR).
- **Vol.2 Understanding and Backbones**: [`CAP-04`](capstones.md#cap-04) (multi-stream interleaving and Thinker–Talker VRAM budgets) and [`CAP-05`](capstones.md#cap-05) (sarcasm QA anti-Audio-Blind reasoning with AudioSAE/SARSteer).
- **Vol.3 Speech Output, Full-Duplex, and Serving**: [`CAP-06`](capstones.md#cap-06) (pluggable low-bitrate codec), [`CAP-07`](capstones.md#cap-07) (WebRTC/AEC3 + sVAD 16-step gateway), [`CAP-08`](capstones.md#cap-08) (200 ms full-duplex speakerphone selection), [`CAP-09`](capstones.md#cap-09) (cafe full-duplex rollback and idempotent MCP/SAGA), and [`CAP-10`](capstones.md#cap-10) (A800/H100 and edge three-pool serving).
- **Vol.4 Pretraining, RL, and Safety**: [`CAP-11`](capstones.md#cap-11) (million-hour dual-track curation and anti-forgetting SFT), [`CAP-12`](capstones.md#cap-12) (async rollout and six-optimizer online RL), and [`CAP-13`](capstones.md#cap-13) (Thinker guardrails and seven global regulations).
- **Vol.5 Evaluation and Selection**: [`CAP-14`](capstones.md#cap-14) (anti-contamination, debiasing, and four-layer license evaluation platform).
- **Vol.6 Generation and Spatial Embodied Audio**: [`CAP-15`](capstones.md#cap-15) (high-concurrency low-TTFA streaming TTS and separation) and [`CAP-16`](capstones.md#cap-16) (far-field array bridge, audio-driven avatar, and embodied emergency stop).
