# Omni & Speech Language Model Tutorial: Overview & Course Syllabus

🌐 [简体中文](../chapters/00_overview.md) ｜ **English**

> **Reading Pace**: 15 min close reading · 3 min listening · 2 min track selection (Information cutoff: 2026-12-25)
>
> **Equation numbering**: Equation numbers are stable anchors and are not required to be consecutive; a few chapters skip numbers so that cross-chapter references stay valid.
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: Already comfortable with Transformers, GQA, and KV caching? Skim Section 1 for the `6,000×` rate gap and three latency tiers, then jump straight into [Chapter 1](01_problem-definition.md) and [Chapters 2–3](02_acoustic-frontends-ssl.md) to pick up acoustic front-ends, neural codecs, and full-duplex timing. If audio signal processing is new to you, start with the four-week roadmap below via the Quickstart.

Whisper *"rebook my morning flight"* to your phone, and a modern voice assistant has to do far more than transcribe words. It needs to hear the urgency in your voice, separate you from a boarding announcement in the background, and stop speaking the instant you cut in to change your mind. Built as an open-source course paced like Stanford CS224S, this tutorial starts from raw one-dimensional air-pressure samples and moves in physical causal order through speech, general audio, and omni-modal language models—from mathematical foundations to real-time systems engineering.

Every chapter, zero-GPU Python script, 14 audible failure micro-toys, and 17 interactive browser tools runs on an ordinary CPU laptop. You do not need a GPU or gigabytes of model checkpoints to start. As you read, keep three companions open: the [Interactive Plain-Language Glossary (`glossary.html`)](../site_en/glossary.html), the [Ecosystem & Cost Dashboard (`ecosystem.html`)](../site_en/ecosystem.html#tab-wizard), and the unified command-line launcher `.venv/bin/python scripts/omni_lab.py list --lang en`.

![Global Knowledge Relay Map: From 16 kHz Sound Waves to Real-Time Full-Duplex Voice Agents](../figures_en/svg/svg_overview_roadmap.svg)

Read the roadmap above from left to right in physical causal order. First, front-ends and codecs compress continuous `16–24 kHz` waveforms into compact discrete tokens. Next, multi-stream backbones unify listening, speaking, and vision. Finally, real-time duplex control, post-training alignment, and evaluation gates turn research prototypes into shippable voice systems.

---

<a name="sec-1"></a>

## 1. The Three Hard Problems This Course Solves

Classic voice assistants wire three separate systems in series: automatic speech recognition (`ASR`), a text large language model (`LLM`), and text-to-speech (`TTS`). Talking to such a pipeline feels like using a walkie-talkie. You finish a sentence, wait for silence detection, wait for transcription, wait for text generation, and wait again for speech synthesis. Along the way, laughter, sarcasm, hesitation, and background acoustics collapse into flat text while serial waits pile past a full second.

Modern speech and omni-modal language models exist to solve the three coupled tensions summarized in Figure 0:

![Figure 0: Modality rate gap, RVQ bitrate-distortion curve, and full-duplex latency comparison](../figures_en/fig00_omni_overview.png)

- **The rate gap (Figure 0, left)**: Everyday speech conveys roughly `4` text tokens per second (`4 tok/s`), yet a `24 kHz` microphone captures `24,000` pressure samples every second. Raw audio is `6,000×` longer than the matching transcript. Successive stages—`100 Hz` log-Mel spectrograms, `50 Hz` self-supervised speech encoders, and `12.5 Hz` neural codecs—compress that stream down to lengths a Transformer backbone can afford.
- **The bitrate–distortion trade-off (Figure 0, center)**: Quantizing continuous acoustics into discrete IDs via Residual Vector Quantization (`RVQ`) obeys diminishing marginal returns. In a controlled `25 Hz` synthetic-vowel experiment where each codebook stage adds `50 bps`, stepping from Stage 1 to Stage 2 lifts signal-to-noise ratio by `+2.97 dB` (`3.35 → 6.32 dB`). Stepping from Stage 3 to Stage 4 yields only `+1.45 dB` (`7.98 → 9.43 dB`), forcing a tight balance between fidelity and token budget.
- **Real-time conversational latency (Figure 0, right)**: Human face-to-face turn-taking pauses average around `200 ms`. A classic unoptimized cascade stacks silence endpointing (`300 ms`), transcription (`200 ms`), LLM time to first token (`350 ms`), TTS first packet (`220 ms`), and network buffering (`80 ms`) into `1,150 ms` of dead air. Native full-duplex speech-to-speech (`S2S`) drops the text handoff and processes input and output concurrently, cutting first-audio latency to `320 ms` (`3.59×` faster).

> Figure 0's SNR curve uses controlled synthetic vowels strictly to isolate rate–distortion mechanics. For real-model leaderboards and matched selection criteria, see [Chapter 15](15_evaluation-benchmarks-selection.md) and the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-sota).

Throughout the book, end-to-end Voice-to-Voice (`V2V`) latency follows three canonical tiers (production P95 tail breakdowns live in [Chapter 10](10_voice-agent-engineering.md#sec-10-1) and [Appendix B](22_appendix-guide.md#sec-22-3)):

| Latency Tier | Representative Total Latency | Conversational Feel & System Profile | Primary Chapters |
|---|---|---|---|
| **Classic Unoptimized Cascade** | `1,150 ms` (with conservative silence and network/queue budgets; serial stage medians sum to `785 ms`) | Walkie-talkie turn-taking with noticeable dead air | Fig. 0, `00a`, Ch. 1, 10 |
| **Optimized Speculative Cascade** | `370–410 ms` | Much snappier via semantic endpointing, speculative LLM pre-generation, and clause-level streaming TTS | Ch. 1, Ch. 10 |
| **Native Full-Duplex S2S** | `240 ms` on-server; `320 ms` with an `80 ms` network buffer | Phone-call cadence—listening while speaking, approaching the ~`200 ms` human gap | Fig. 0, `00a`, Ch. 1, 9–10 |

> **Preview Card — One 3.20-Second Cafe Order Across All 8 Modules** (lower volume first): listen to [hero_en_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) (*"Please cancel order forty-two... wait, actually send it to the third-floor cafe."*, `16 kHz` mono). This single clip threads through the whole book:
>
> - **Modules 0–2 (Front-End, Codecs & Core Tasks)**: hear `4×` aliasing and the rate gap, compress the wave via `100 Hz` Mel frames and `12.5 Hz` neural codecs, then transcribe digits and drive flow-matching plus multi-stream backbones.
> - **Modules 3–4 (Reasoning & Full-Duplex)**: read hesitation and mid-sentence intent shifts, answer in `320 ms`, and yield on real barge-in (`150 ms` engineering target; `170 ms` measured in the stereo clip with fade-out).
> - **Modules 5–8 (Alignment, Serving & Frontiers)**: filter cafe babble with text-replay SFT and audio RL, guard crisp `/s/` sibilants with mixed precision and four evaluation checks, and bridge into spatial arrays, diffusion LMs, and the four `HB-07` workshops.

---

<a name="sec-2"></a>

## 2. Course Syllabus: Three Volumes & 26 Core Chapters

The tutorial separates core principles, frontier recipes, and drills into three companion volumes:

- **Volume I (Overview, `00a`, and Chapters 0–16)**: builds the beginner-first core spine covering physical intuition, step-by-step derivations, and engineering trade-offs.
- **Volume II (Chapters 17–20 plus handbooks `HB-00`–`HB-07`)**: pairs frontier audio modalities with multi-GPU training recipes, source walkthroughs, and production deployment checklists.
- **Volume III (`exercises_en/` plus Appendices A/B/C)**: holds all 338 zero-GPU exercises and 14 micro-toys alongside global notation tables, the six-layer fault triage tree, and on-demand proofs.

| Course Module | Chapters | Core Problems You Will Solve |
|---|---|---|
| **Module 0 · Entry & Auditory Intuition** | [Overview](00_overview.md) · [Quickstart `00a`](00a_quickstart.md) · [Ch. 0 Math Foundations](00_math-foundations.md) · [Ch. 1 Problem Definition & Six Paradigms](01_problem-definition.md) | 10-min first listen to acoustic failure modes + 15-min first zero-GPU lab; master sampling, STFT, causal convolutions, attention, and RoPE; budget the rate gap, KV VRAM, and the voice tax |
| **Module 1 · Front-Ends & Neural Codecs** | [Ch. 2 Acoustic Front-Ends & SSL](02_acoustic-frontends-ssl.md) · [Ch. 3 Neural Codecs & Tokenizers](03_neural-codecs-tokenizers.md) | Compress waveforms down to `50 → 12.5 Hz` representations and discrete codebooks while fixing codebook collapse, flattened lexical tones, and chunk clicks |
| **Module 2 · Hearing, Speaking & Omni Backbones** | [Ch. 4 ASR, Translation & Speakers](04_asr-translation-speaker.md) · [Ch. 5 Speech Generation & Cloning](05_tts-speech-generation.md) · [Ch. 6 Multi-Stream Omni Architectures](06_multistream-omni-architectures.md) | Connect CTC transcription, OT-CFM flow-matching synthesis, Delay Patterns, 3D TMRoPE, and Thinker–Talker dual-brain decoupling |
| **Module 3 · Audio Reasoning & AV Generation** | [Ch. 7 Audio Understanding & Reasoning](07_audio-understanding-reasoning.md) · [Ch. 8 Music, SFX & AV Generation](08_music-sfx-av-generation.md) | Catch sarcasm, pauses, and ambient cues without acoustic hallucination; generate beat-stable music and synchronized audio-video scenes |
| **Module 4 · Full-Duplex & Voice Agents** | [Ch. 9 Full-Duplex Dialogue](09_full-duplex-dialogue.md) · [Ch. 10 Voice Agent Engineering](10_voice-agent-engineering.md) | Separate polite backchannels from true interruptions, hit the `150 ms` yield target (`170 ms` measured clip stop), roll back history by `played_ms`, and budget per-minute call costs |
| **Module 5 · Data, SFT & Audio RL** | [Ch. 11 Data & Pretraining](11_data-engineering-and-multimodal-pretraining.md) · [Ch. 12 SFT & Preference Alignment](12_multimodal-sft-and-preference.md) · [Ch. 13 Audio Reinforcement Learning](13_audio-reinforcement-learning.md) | Clean wild recordings, prevent catastrophic forgetting with text replay, cure DPO duration bias, and stop GRPO robotic reward hacking |
| **Module 6 · Streaming Serving, Eval & Safety** | [Ch. 14 Streaming Serving & Quantization](14_streaming-serving-edge.md) · [Ch. 15 Evaluation & Selection](15_evaluation-benchmarks-selection.md) · [Ch. 16 Safety, Watermarking & Privacy](16_safety-watermarking-privacy.md) | Diagnose VRAM bandwidth walls, protect fragile vocoders under mixed quantization, and apply four evaluation red lines plus four-layer license gates |
| **Module 7 · Frontier Topics (Elective)** | [Ch. 17 Continuous & Diffusion Audio LM](17_continuous-and-diffusion-audio-lm.md) · [Ch. 18 Spatial Sound & Arrays](18_spatial-array-enhancement-bridge.md) · [Ch. 19 Embodied AV & GUI Agents](19_embodied-av-avatars-gui-agents.md) · [Ch. 20 Clinical, Neuro & Scientific Acoustics](20_clinical-neuro-and-scientific-acoustics.md) | Explore tokenizer-free continuous/diffusion audio, the `5 ms` hearing-aid latency floor, robot emergency stops, clinical speech, and industrial fault acoustics |
| **Module 8 · Reference Appendices & Handbooks** | [App. A Symbols & Axes](21_appendix-symbols-math.md) · [App. B Triage & Guide](22_appendix-guide.md) · [App. C Advanced Proofs](23_appendix-advanced-math.md) · [`HB-00`–`HB-07` Handbooks](../codes/chapters/ch00/research_en/README.md) | Look up global notation, run the six-layer production triage tree, verify advanced proofs, and ship the `HB-07` Voice Agent capstone |

---

<a name="sec-3"></a>

## 3. Four-Week Project Roadmap & Study Tracks

The quickest way to stall in speech modeling is to read hundreds of pages without hearing a single waveform. Follow the **four-week, four-artifact roadmap** below so every week ends with a concrete, audible zero-GPU build:

| Week | Primary Reading | Concrete Deliverable | Verification Check |
|---|---|---|---|
| **Week 1 · Auditory Diagnostics** | `00a` → Ch. 0 (Gates 1A→1B) → Ch. 1 | Audition the 3.20 s cafe Hero Clip collapse contrasts and build the four-vowel synthesizer | Run `omni_lab.py doctor`, `toy 01 / 02`, and `first_omni_lab`; explain the `6,000×` rate gap and voice tax |
| **Week 2 · Codecs & Single-Stream Speech** | Ch. 2–5 (skip `[★★]` electives on pass one) | Wire an end-to-end chain: acoustic front-end + RVQ codec + CTC decoding + OT-CFM synthesis | Run `toy 03–05` and Labs 1 & 3; hear flattened tones, hard-cut clicks, and high-CFG clipping |
| **Week 3 · Multi-Stream & Full-Duplex** | Ch. 6–10 | Implement dual-stream delay scheduling, a five-state barge-in controller, and `played_ms` rollback | Run `toy 06–07` and Labs 2 & 4; verify backchannel hold, `150 ms` yield, and echo rejection |
| **Week 4 · Alignment, Quantization & Ship Gate** | Ch. 11–16 → `HB-07` | Combine anti-forgetting text replay, mixed-precision vocoder protection, and a four-layer license audit | Run `toy 08–12` and Labs 5 & 6; sign off on the `HB-07 Stage A` sub-400 ms Voice Agent prototype |

If your schedule or background differs from the four-week spine, match your path against Figure 143 and the four tracks below. Sections marked `[★★]` and collapsible proofs can always be skipped on a first pass, and deep theorems sit on demand in [Appendix C](23_appendix-advanced-math.md).

![Figure 143: Subway map of the four reading tracks and four-gate linear math ladder](../figures_en/fig143_concept_quickstart_tracks_map.png)

| Track | Best For & Time Budget | Required Scope & Focus |
|---|---|---|
| **Track A · Sprint & Selection** | Architects, tech leads (`6 hours`) | `00a` → Ch. 0 Gate 1A → Ch. 1, 9–10, §11.2, §14.2–14.3, Ch. 15 |
| **Track B · Zero-Background Spine** | Beginners & systems engineers (`4–6 weeks`) | Follow the 4-week roadmap through Ch. 0–16 (including §3.3.4 lexical tones, §4.2.5 code-switching, §4.3 simultaneous translation) → `HB-07` |
| **Track C · DSP / LLM Fast-Track** | Readers with DSP or text-LLM experience (`2–4 weeks`) | Skip familiar basics; target Ch. 3, 5–6, 9–14 (LLM engineers add Ch. 1–2; DSP engineers add Ch. 18) → `HB-07` |
| **Track D · Frontier Research** | Researchers & full-stack reproducers (`10–14 weeks`) | Full Track B + `[★★]` sections + Ch. 17–20 + Appendix C + `HB-00`–`HB-07` |

<a id="omni-mini-14d"></a>

> **14-Day Compact Route (`Omni-Mini`: 9 Thematic Stations, 12 Hands-On Checkpoints)**: Short on time? Complete only the 12 pure-NumPy coding checkpoints organized into 9 thematic stations across the book (Stations 1, 8, and 9 each split into an `a`/`b` pair), then step straight into `HB-07`. Walk sequentially through [Ch. 0 · Station 1a](00_math-foundations.md#omni-mini-1a), [Ch. 2 · Station 1b](02_acoustic-frontends-ssl.md#omni-mini-1b), [Ch. 3 · Station 2](03_neural-codecs-tokenizers.md#omni-mini-2), [Ch. 4 · Station 3](04_asr-translation-speaker.md#omni-mini-3), [Ch. 5 · Station 4](05_tts-speech-generation.md#omni-mini-4), and [Ch. 6 · Station 5](06_multistream-omni-architectures.md#omni-mini-5). Finish with [Ch. 9 · Station 6](09_full-duplex-dialogue.md#omni-mini-6), [Ch. 10 · Station 7](10_voice-agent-engineering.md#omni-mini-7), [Ch. 12 · Station 8a](12_multimodal-sft-and-preference.md#omni-mini-8a), [Ch. 13 · Station 8b](13_audio-reinforcement-learning.md#omni-mini-8b), [Ch. 14 · Station 9a](14_streaming-serving-edge.md#omni-mini-9a), and [Ch. 15 · Station 9b](15_evaluation-benchmarks-selection.md#omni-mini-9b).

---

<a name="sec-4"></a>
<a name="sec-5"></a>

## 4. Unified CLI, Audio Assets & Week-1 Launchpad

Once you create the lightweight `.venv` in the [Quickstart](00a_quickstart.md), [`scripts/omni_lab.py`](../scripts/omni_lab.py) dispatches every experiment, student stub check, micro-toy, and listening guide from one place. On Windows PowerShell, substitute `.\.venv\Scripts\python.exe` for `.venv/bin/python`:

```bash
.venv/bin/python scripts/omni_lab.py doctor           # 10-second environment & asset check
.venv/bin/python scripts/omni_lab.py toy 01           # Hear aliasing foldback & STFT smearing
.venv/bin/python scripts/omni_lab.py toy 02           # Hear RVQ Q=1 metallic grit & chunk clicks
.venv/bin/python scripts/omni_lab.py list --lang en   # Browse all 26 chapters & exercise IDs
.venv/bin/python scripts/omni_lab.py check --progress # Track your coding stub progress
.venv/bin/python scripts/serve_site.py                # Start local HTTP 206 preview server
```

<a id="audio-assets"></a>

> **Audio Assets & Listening Safety**: The repository ships with **Audio Pack v2** (the 3.20 s cafe Hero Clip suite, same-sentence sarcasm and four-emotion clips, stereo full-duplex dialogues, and sibilant stress tests) alongside 18 chapter-matched contrast suites. Browse the full catalog and blind-listening protocol in [`HB-05`](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md#sec-3) or run `.venv/bin/python scripts/omni_lab.py audio all --lang en`. Always lower your playback volume before pressing play—pure tones, splice clicks, high-CFG clipping, and INT4 electrical buzz sound markedly louder than normal speech. Use headphones for stereo full-duplex clips (Ch. 9) and binaural spatial scenes (Ch. 18).

### Four Common Questions Before You Begin

- **Can I finish the course on an ordinary CPU laptop?** Yes. All 26 chapters, standalone workbooks, 14 audible micro-toys, and 17 interactive tools run in seconds on CPU. You only need a cloud GPU when fine-tuning multi-billion-parameter checkpoints or stress-testing concurrent serving via [`HB-01`–`HB-07`](../codes/chapters/ch00/research_en/README.md).
- **What if my math or signal-processing background is rusty?** Listen to the four failure contrasts, run `toy 01 / 02` in the [Quickstart](00a_quickstart.md), and read only the four real-valued sections of [Chapter 0 Gate 1A](00_math-foundations.md#sec-0-1) before moving into [Chapter 1](01_problem-definition.md). Come back for Gate 1B before Chapter 2, and treat [Appendix C](23_appendix-advanced-math.md) strictly as an on-demand reference.
- **Why can't I rank papers by raw WER, MOS, or UTMOS?** Text normalization choices alone can shift the same ASR model's word error rate by several percentage points, and different human panels shift absolute MOS scores. Always align test conditions using the four evaluation red lines in [Chapter 15](15_evaluation-benchmarks-selection.md).
- **Why won't audio scrub bars or embedded simulators work when I open a single Markdown file?** Keep the repository folder structure intact and run `.venv/bin/python scripts/serve_site.py` from the repository root. Opening `http://127.0.0.1:8877/site_en/index.html` enables HTTP `206` range seeking for every WAV file and loads all embedded micro-simulators cleanly; the compiled offline PDF also includes full vector equations and multi-level bookmarks.

### Five-Step Week-1 Launch Checklist

- [ ] **Step 1**: Turn your volume down, open the [4 Featured A/B Failure Contrasts](../site_en/index.html#course-play) and [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), and anchor your ears on distortion and latency first.
- [ ] **Step 2**: Follow the [Quickstart (`00a`)](00a_quickstart.md) to set up `.venv` and run `omni_lab.py doctor` plus `toy 01 / 02`.
- [ ] **Step 3**: Run `first_omni_lab --save-wav` and vary all four knobs to see bitrate, frame rate, and first-audio latency move together.
- [ ] **Step 4**: Read the four real-valued sections of [Chapter 0 Gate 1A](00_math-foundations.md#sec-0-1), then step straight into [Chapter 1](01_problem-definition.md) for the field map.
- [ ] **Step 5**: Bookmark the [Interactive Glossary](../site_en/glossary.html), [Ecosystem Dashboard](../site_en/ecosystem.html#tab-wizard), and [Appendix B Triage Tree](22_appendix-guide.md) before entering Week 2.

There is no need to memorize jargon or formulas up front. In the [Quickstart](00a_quickstart.md) right ahead, 10 minutes for your first listen and environment check plus 15 minutes for your first pure-NumPy lab is all it takes to hear a 3.20-second cafe order fall apart under bad sampling and single-stage quantization. Whenever you are ready, turn the page and dive in.

---

> Next: [Quickstart: Hear Sound Collapse & Run Your First Zero-GPU Lab in 10 Minutes](00a_quickstart.md) | [Chapter 0: Just-in-Time Signal, Information & Sequence Attention Foundations](00_math-foundations.md) | [Appendix C: Gate 3 Advanced Math Toolbox](23_appendix-advanced-math.md)
