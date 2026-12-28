# Overview: Audience, Prerequisites, and Reading Paths

🌐 [简体中文](../chapters/00_overview.md) ｜ **English**

> **Reading Pace**: 15 min close reading · 3 min listening · 2 min track selection (Information cutoff: 2026-12-25)
>
> **Equation numbering**: Equation numbers serve as stable cross-chapter anchors rather than strictly consecutive counters, so skipping a number keeps older references valid.
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: Already comfortable with language-model attention and KV caching? Skim Section 1 for the three core audio tensions and latency tiers, check [00c Audio-LLM Interfaces](00c_audio-llm-interfaces-metrics.md) for sequence cliffs and routes, and jump straight into [Vol.1 Ch. 1](01_problem-definition.md) and `Vol.1 Ch02` to fill in the acoustic delta. Complete beginners can read all four Vol.0 chapters in order to build solid intuition in four hours.

Speak *"rebook my morning flight"* to a voice assistant in a noisy terminal, and the system must capture your words over gate announcements, hear the urgency in your tone, and yield the floor the instant you cut in. Built as an open-source textbook for beginners, algorithm researchers, and voice-system engineers, this tutorial walks in physical causal order from raw one-dimensional air-pressure samples through listening, understanding, speaking, and low-latency serving.

Beginners often bounce off audio textbooks for two reasons: facing dense equations before ever hearing what audio distortion sounds like, or assuming they must buy an expensive GPU first. Vol.0 removes both barriers. Every core chapter, zero-GPU Python script, audible micro-toy, and offline browser tool runs on an ordinary CPU laptop without multi-gigabyte downloads. Keep three companions nearby: the [Interactive Plain-Language Glossary (`glossary.html`)](../site_en/glossary.html), the [Live Ecosystem Workbench (`ecosystem.html`)](../site_en/ecosystem.html#tab-wizard), and `.venv/bin/python scripts/omni_lab.py list --lang en`.

![Global Knowledge Relay Map: From 16 kHz Sound Waves to Real-Time Full-Duplex Voice Agents](../figures_en/svg/svg_overview_roadmap.svg)

Read the roadmap above from left to right in physical causal order. Microphones first turn continuous air pressure into discrete numbers, front-ends and audio encoders compress long waveforms into compact low-frame-rate sequences, multimodal backbones handle listening, reasoning, and speech generation, and streaming serving plus safety gates carry the system into production.

---

<a name="sec-1"></a>

## 1. Three Hard Tensions This Course Solves

Classic voice assistants chain speech recognition, a text language model, and text-to-speech in series like a walkie-talkie. After you finish speaking, the system waits through a silence pause, converts sound into plain text, thinks in text, and finally reads words aloud. That serial chain creates two built-in flaws: laughter, sighs, stress, and sarcasm vanish the instant speech becomes plain text, and stage-by-stage waiting routinely stacks over a full second of dead air.

Modern speech and omni-modal language models tackle three coupled tensions shown in Figure 0:

![Figure 0: Modality rate gap, multi-layer compression distortion, and full-duplex latency comparison](../figures_en/fig00_omni_overview.png)

- **The rate gap (Figure 0, left)**: Everyday speech conveys roughly `4` text tokens per second (`4 tok/s`), yet a `24 kHz` microphone captures `24,000` pressure samples per second—a `6,000x` cliff compressed step by step through `100 Hz` Mel spectrograms, `50 Hz` acoustic encoders, and `12.5 Hz` low-frame-rate codecs.
- **Bitrate vs. distortion (Figure 0, center)**: Multi-layer discrete compression shows steep diminishing returns. In our `25 Hz` synthetic vowel test (`50 bps` per layer), adding Layer 2 jumps signal-to-noise ratio by `+2.97 dB` (`3.35 -> 6.32 dB`), whereas adding Layer 4 yields only `+1.45 dB` (`7.98 -> 9.43 dB`), forcing a clear quality-vs-rate trade-off.
- **Real-time latency (Figure 0, right)**: Natural human turn pauses average `~200 ms`. A classic cascade stacks silence waiting (`300 ms`), transcription (`200 ms`), first language-model token (`350 ms`), first speech packet (`220 ms`), and network (`80 ms`) into `1,150 ms`; native full-duplex models listen while speaking and cut first-audio delay including network to `320 ms` (`3.59x` faster).

> The middle panel of Figure 0 uses controlled synthetic vowels solely to isolate rate-distortion trends; real-model matched leaderboards live in `Vol.5 Ch31` and the [Live Ecosystem Workbench](../site_en/ecosystem.html#tab-sota).

Across the tutorial, end-to-end Voice-to-Voice (`V2V`) latency follows three consistent tiers (tail-latency breakdowns live in `Vol.3 Ch19` and [Appendix B](22_appendix-guide.md#sec-22-3)):

| Latency Tier | Representative Delay | Conversational Feel | Primary Chapters |
|---|---|---|---|
| **Classic Unoptimized Cascade** | `1,150 ms` (stage medians sum to `785 ms`) | Walkie-talkie pauses with noticeable dead air | Fig. 0, `00a`, `00c`, `Vol.1 Ch01`, `Vol.3 Ch19` |
| **Optimized Speculative Cascade** | `370–410 ms` | Snappy half-duplex via semantic endpointing and streaming speech output | `00c`, `Vol.1 Ch01`, `Vol.3 Ch19` |
| **Native Full-Duplex S2S** | `240 ms` server; `320 ms` with `80 ms` network | Phone-call cadence—listening while speaking | Fig. 0, `00a`, `00c`, `Vol.1 Ch01`, `Vol.3 Ch18–Ch19` |

> **3.20-Second Cafe Order Hero Clip Preview** (lower volume before pressing play): Audition our shared course benchmark—[hero_zh_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) (Mandarin) and [hero_en_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) (*"Please cancel order forty-two... wait, actually send it to the third-floor cafe."*, `16 kHz` mono `3.20 s`). Both clips pack tonal movement, crisp high-frequency sibilants, spoken numerals, and a mid-sentence self-correction pause into one three-second file used across later experiments.

---

<a name="sec-2"></a>

## 2. Audience, Prerequisites, and the Nine-Volume Plus Live Ecosystem Map

Before diving in, check your starting point honestly. Reading Vol.0 requires only two light prerequisites: **high-school math basics** (logarithms, powers, and simple averages) and **basic Python syntax** (running scripts and indexing arrays). You need zero contour integrals, zero digital signal processing courses, zero deep-learning frameworks, and zero discrete GPU hardware. Whenever deeper math appears later, the text clearly flags what you can skip on pass one.

To keep core theory durable while cloud pricing and model leaderboards move every quarter, the book splits material by half-life into **nine modular volumes (`Vol.0–Vol.8`)** plus an online **Layer-4 Live Ecosystem and Extensions** board. Foundational principles stay inside the printed volumes, multi-GPU source guides live in Vol.8, and volatile pricing, API retirement calendars, and quarterly model picks stay isolated in Layer-4.

| Volume / Layer | Core Focus and Problems Solved | Repository Entry Points | Safe to Skip on Pass One? |
|---|---|---|---|
| **Vol.0 · Beginner Ramp** | Four-hour zero-GPU on-ramp: course guide, setup and VRAM budgets, audio I/O and spectrogram troubleshooting, audio-LLM interfaces, and `Q1–Q20` index | [00 Overview](00_overview.md) · [00a Quickstart](00a_quickstart.md) · [00b Sound and Spectrograms](00b_sound-io-and-spectrograms.md) · [00c Audio-LLM Interfaces](00c_audio-llm-interfaces-metrics.md) | Essential for beginners; audio veterans may skip `00b` |
| **Vol.1 · Perception and ASR (`Ch01–Ch09`)** | Problem definition, audio containers and clock drift, front-end noise/echo/wake/VAD gating, continuous encoders, self-supervised representations, streaming and flagship ASR, forced alignment, speech translation, and multi-speaker separation | [Ch. 1](01_problem-definition.md) · `Vol.1 Ch02–Ch09` (front-end physics, gating, encoders, self-supervised learning, streaming/flagship ASR, alignment, multi-speaker) | Architecture selectors may skip proofs and read Ch. 1 plus summary tables |
| **Vol.2 · Understanding, Paralinguistics, and Omni Backbones (`Ch10–Ch16`)** | General audio understanding, emotion and sarcasm cues, discrete codecs and specialized multi-stream audio-text backbones, acoustic reasoning, and interpretability | `Vol.2 Ch10–Ch16` (audio understanding, multi-stream backbones, reasoning) | Traditional ASR/TTS builders may skip interpretability sections initially |
| **Vol.3 · Speech Output, Full-Duplex, and Serving (`Ch17–Ch22`)** | Streaming speech synthesis, real-time full-duplex turn-taking and barge-in, Voice Agent engineering, quantization, and low-latency edge/cloud serving | `Vol.3 Ch17–Ch22` (streaming speech output, full-duplex, Voice Agents, serving) | Offline audio analysis readers may skip duplex and live serving |
| **Vol.4 · Pretraining, Fine-Tuning, Alignment, and Safety (`Ch23–Ch28`)** | Large-scale audio data engineering, multimodal pretraining, supervised fine-tuning, preference and reinforcement learning alignment, watermarking, and safety | `Vol.4 Ch23–Ch28` (data pipelines, fine-tuning, alignment, safety) | API-only application engineers may skip training chapters |
| **Vol.5 · Corpora, Benchmarks, and Case Studies (`Ch29–Ch34`)** | Audio dataset design, the four audio evaluation red lines, benchmark analysis, and multi-model error auditing | `Vol.5 Ch29–Ch34` (corpora, four evaluation red lines, leaderboards) | Everyone should read the four red lines; consult leaderboards on demand |
| **Vol.6 · Frontier Electives (`Ch35–Ch37`)** | Continuous and diffusion acoustic generators, music/SFX and prompted separation, microphone arrays, and spatial embodied audio-visual agents | `Vol.6 Ch35–Ch37` (frontier special topics) | Entire volume is optional on a first pass |
| **Vol.7 · Workbooks and Technical Appendices** | Standalone per-chapter zero-GPU exercise solutions (`exercises_en/`), system design capstones, notation and axis tables (App. A), fault tree (App. B), and advanced proofs (App. C) | [App. A](21_appendix-symbols-math.md) · [App. B](22_appendix-guide.md) · [App. C](23_appendix-advanced-math.md) | Reference shelf—consult as needed rather than cover to cover |
| **Vol.8 · Source Handbooks and Workshops** | `HB-00`–`HB-07` multi-GPU source walkthroughs, model configs, reproducibility lockfiles, and zero-GPU workshops | [`HB-00`–`HB-07` Index](../codes/chapters/ch00/research_en/README.md) · [`workshops/`](../workshops/README.md) | Read module by module when building or reproducing code |
| **Layer-4 · Live Ecosystem and Extensions** | Quarterly pricing and self-hosting cost curves, API retirement calendar, quarterly selection matrix, and cross-disciplinary web extensions | [`ecosystem/README_EN.md`](../ecosystem/README_EN.md) · [`docs/extensions/`](../docs/extensions/README.md) | Maintained online outside printed volumes; check live before decisions |

---

<a name="sec-3"></a>

## 3. Three Tailored Learning Tracks and Skippable Volumes

Reading a nine-volume handbook from page one to the final appendix rarely fits real schedules. Pick the track below that matches your immediate goal and deliberately skip everything outside it on pass one. Sections marked `[★★]` and collapsible derivations are always safe to skip initially.

![Figure 143: Reading tracks and progressive math ladder](../figures_en/fig143_concept_quickstart_tracks_map.png)

### Track 1: Zero-Background and Real-Time Voice Assistant Builder (`4 weeks`)

Spend your first four hours reading **all four Vol.0 chapters** (`00_overview` -> `00a` -> `00b` -> `00c`) to calibrate your ears and troubleshooting habits. Next, walk through **Vol.1** ([Ch. 1](01_problem-definition.md), `Vol.1 Ch02–Ch03` front-ends and gating, and `Vol.1 Ch06–Ch08` streaming speech recognition) plus **Vol.2** for core multi-stream understanding. Then focus on **Vol.3** (streaming speech output, full-duplex turn-taking, Voice Agents, and low-latency serving) and **Vol.5** (the four evaluation red lines), finishing with a zero-GPU Voice Agent workshop in **Vol.8**. **Skip on pass one**: **Vol.4** (pretraining and reinforcement learning alignment), **Vol.6** (frontier electives), `[★★]` sections, and [Appendix C](23_appendix-advanced-math.md).

### Track 2: Fine-Tuning, Data, Evaluation, and Selection (`1–2 weeks`)

Read **Vol.0** ([00 Overview](00_overview.md), [00a VRAM budgets](00a_quickstart.md), and [00c interfaces, routes, and metrics](00c_audio-llm-interfaces-metrics.md)). Then focus on the **Vol.1** deltas ([Ch. 1](01_problem-definition.md), `Vol.1 Ch04` continuous encoders, and `Vol.1 Ch08–Ch09` engineering diagnostics and speaker separation), **Vol.4** (audio data governance, lightweight parameter-efficient fine-tuning, alignment, and safety), and **Vol.5** (four evaluation red lines and benchmark audits). Finish in **Layer-4** (`ecosystem/pricing-and-tco.md`, `ecosystem/quarterly-selection.md`, and `ecosystem/sunset-calendar.md`) to lock down cost and API lifecycles. **Skip on pass one**: introductory I/O basics in `00b`, **Vol.6** electives, and [Appendix C](23_appendix-advanced-math.md).

### Track 3: Full-Stack Algorithm Research and Reproduction (`2–4 weeks`)

Take one hour to scan **Vol.0** ([00a](00a_quickstart.md) VRAM formulas, [00b](00b_sound-io-and-spectrograms.md) six-point failure table, and [00c](00c_audio-llm-interfaces-metrics.md) sequence cliff). Then work through all nine chapters of **Vol.1** ([Ch. 1](01_problem-definition.md) plus `Vol.1 Ch02–Ch09`) and **Vol.2** (understanding, multi-stream backbones, reasoning, and interpretability). Continue with **Vol.3** (speech output, full-duplex, and serving), **Vol.4** (multimodal pretraining and alignment), and **Vol.5**, pairing theory with **Vol.6** electives and **Vol.8** (`HB-00`–`HB-07`) source reproductions. **Skip on pass one**: basic virtual-environment setup in `00a` and unrelated **Vol.6** chapters.

<a id="omni-mini-14d"></a>

> **14-Day Compact Route (`Omni-Mini` 9-Station Hands-On Thread)**: Short on time? Follow nine pure-NumPy coding stations across the book. Start with **Vol.0** (`00a` prototype and `toy 01 / 02`) and **Vol.1** ([Ch. 1](01_problem-definition.md) rate/memory ledger, `Vol.1 Ch02` time-frequency features, `Vol.1 Ch03` front-end gating, `Vol.1 Ch04` continuous encoders, `Vol.1 Ch06` streaming decoding). Then complete **Vol.2** (multi-stream backbones and sarcasm), **Vol.3** (speech output, full-duplex, and serving), **Vol.4** (fine-tuning replay), and **Vol.5** (hop-normalized RTF and license sign-off), landing directly in **Vol.8** `HB-07`.

---

<a name="sec-4"></a>
<a name="sec-5"></a>

## 4. Two Hands-On Doors, Listening Safety, and Vol.0 Launch Checklist

You never have to wait until later volumes to touch real sound. Pick whichever hands-on door matches your setup right now—both work completely offline with zero GPU hardware and mirror each other closely.

### Door A: Zero-Install Offline Browser Workbench (Listen and See First)

If you prefer exploring before installing Python packages, launch the local preview server from the repository root (or open the static pages directly) to access every offline interactive tool and gain-matched listening strip. The server supports HTTP `206` byte ranges so every audio clip scrubs smoothly:

```bash
.venv/bin/python scripts/serve_site.py
# Then open http://127.0.0.1:8877/site_en/index.html
```

Always append `?lang=en` to open standalone simulators in English. Four starter stops work best for beginners: the homepage [four curated failure A/B strips](../site_en/index.html#course-play), [Lab 1 (Multi-Layer Speech Codec Simulator)](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) to drag compression depth and hear tone flattening, [Sim-01 (Sampling Aliasing and Window Trade-Off)](../assets/readme/lab/sim01_math_sampling_stft_rope.html?lang=en) to watch high frequencies fold downward, and [Lab 4 (Full-Duplex Latency and Barge-In)](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) to feel `1,150 ms` cascade pauses against `320 ms` full-duplex flow.

### Door B: Local Pure-NumPy Unified CLI (Tweak Parameters Directly)

Once you create the lightweight `.venv` (`numpy>=1.26` only) in [00a Quickstart](00a_quickstart.md), [`scripts/omni_lab.py`](../scripts/omni_lab.py) dispatches environment checks, audible micro-toys, chapter exercises, and workshops through one command (on Windows PowerShell, replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`):

```bash
.venv/bin/python scripts/omni_lab.py doctor           # 10-second environment and asset check
.venv/bin/python scripts/omni_lab.py toy 01 --break   # Hear aliasing foldback and window smear
.venv/bin/python scripts/omni_lab.py toy 13 --break   # Hear same-text sarcasm break text-only models
.venv/bin/python scripts/omni_lab.py list --lang en   # List chapter packages and exercise IDs
.venv/bin/python scripts/omni_lab.py check --progress # Track hands-on exercise completion
```

<a id="audio-assets"></a>

> **Audio Assets and Listening Safety**: The repository bundles **Audio Pack v2** (3.20-second cafe Hero Clips, same-sentence sarcasm contrasts, stereo full-duplex clips, and sibilant tests) plus real-source benchmark clips under `assets/audio/real_bench/`; full listening guides live in [`HB-05`](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md#sec-3) and `.venv/bin/python scripts/omni_lab.py audio all --lang en`. Always lower playback volume before pressing play—aliasing chirps, hard clipping, and coarse quantization noise sound noticeably louder than normal speech. Wear headphones for stereo full-duplex clips.

### Four-Hour Vol.0 Launch Checklist

- [ ] **Hour 1**: Finish this overview, pick Track 1, 2, or 3, and listen to the 3.20-second cafe Hero Clip to set your acoustic anchor.
- [ ] **Hour 2**: Complete [00a Quickstart](00a_quickstart.md)—set up `.venv` in three minutes, run `doctor`, `toy 01 / 02`, and `first_omni_lab`, and size your hardware with the four VRAM formulas.
- [ ] **Hour 3**: Complete [00b Sound and Spectrograms](00b_sound-io-and-spectrograms.md)—blind-audition all 12 real-source clips, learn the four visual spectrogram fingerprints, and bookmark the six-point failure table.
- [ ] **Hour 4**: Complete [00c Audio-LLM Interfaces](00c_audio-llm-interfaces-metrics.md)—run the 15-line KV-cache demo, master the three starter metrics, and scan the `Q1–Q20` index.

Turn the page to [00a Quickstart](00a_quickstart.md) to verify your zero-GPU workbench and hear how sound breaks under bad settings.

---

> Next: [00a Quickstart: Zero-GPU Setup, First Prototype, and Five Hardware VRAM Tiers](00a_quickstart.md) | [00b Sound Physics, Audio I/O Conventions, and Spectrogram Reading](00b_sound-io-and-spectrograms.md) | [00c Interfacing Audio with LLMs, Metrics, and 20-Question Index](00c_audio-llm-interfaces-metrics.md)
