# Omni & Speech Language Model Tutorial: Overview & Navigation

🌐 [简体中文](../chapters/00_overview.md) ｜ **English**

You whisper to your phone, "Check tomorrow's flights for me." Before the screen lights up, the assistant picks up the hesitation in your pause and begins replying in under half a second. In richer settings, it also watches a live camera feed, notices a whistling kettle in the kitchen, senses urgency in your tone, and yields the floor the instant you cut in.

Starting from basic one-dimensional audio sampling, this tutorial guides you step by step through the math, training and reinforcement learning methods, and real-time systems engineering of speech, general-audio, and omni-modal language models.

- **First-time readers**: Open the zero-install [Browser Lab 1 (Compression & Distortion)](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) and [Browser Lab 4 (Full-Duplex Barge-In & Latency)](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) first to hear ultra-low bitrates flatten Mandarin tones and feel the one-second conversational pause. Browse all six labs in the [Browser Labs Index](../assets/readme/lab/README_EN.md), then spend 15 minutes running the pure-NumPy [Quickstart](00a_quickstart.md) on your laptop.
- **Choose an entry point.** Chapter 0 covers the signal, linear algebra and probability foundations for Gates 1A and 1B. Chapters 3–6 introduce Gates 2a and 2b alongside coding and generation. Readers with DSP or text model experience can use **Track C** in Section 3.
- **Engineering and reproduction**: When ready for multi-GPU fine-tuning or live production deployment, pair the main chapters with the **[8 Source & Capstone Handbooks](../codes/chapters/ch00/research_en/README.md)**—including the [HB-07 End-to-End Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)—and the [Upstream Repository Guide](../codes/chapters/ch00/upstream/README_EN.md).

> **Information cutoff: 2026-12-15**. This edition adds 22 papers and technical reports from December 2026 plus an earlier analysis of binary gradient estimators. Check the model version, split and measurement conditions before reusing a benchmark or cost estimate.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Six-Stage Pipeline & Monograph Map ([§1](#sec-1)) | — (Formula-free guide) | Fig. 0 | `Lab 1`, `Lab 4` |
| 25 Chapters & 8 Research Handbooks ([§2](#sec-2)) | — | — | `HB-00`–`HB-07` |
| Four Reader Tracks & Four Math Gates ([§3](#sec-3)) | — | Fig. 143 | `first_omni_lab.py` |
| 169-Figure & 112-Audio First-Week Checklist ([§5–§9](#sec-5)) | — | Fig. 0, Fig. 143 | `chapter00_exercises.py` |

---

## 1. What Kind of Tutorial Is This?

Traditional voice assistants chain three modules in series—speech recognition (ASR), a text LLM, and text-to-speech (TTS)—much like talking over a walkie-talkie. You stop talking, wait over a second while the system transcribes, thinks, and speaks back, and lose tone, laughter, hesitation, and room sounds at the text choke point.

Modern speech and omni language models bridge acoustic waveforms and semantic reasoning directly. The table below maps the six core stages of this book:

| Core Stage | Real-World Problem Solved | Key Mechanisms | Chapters |
|---|---|---|---|
| **Front-Ends & Codecs** | Compress fast waveforms into compact tokens that still sound clear | STFT/Mel, SSL encoders, RVQ/FSQ, causal vocoders | Ch. 2–3 |
| **Omni Backbones** | Align text, speech, and video running at different frame rates | Delay Pattern, Thinker–Talker, 3D TMRoPE | Ch. 4 |
| **Core Audio Tasks** | Cover streaming ASR, translation, zero-shot TTS, reasoning & AV | LLM-ASR/RNN-T, flow-matching TTS, Audio CoT | Ch. 5–8 |
| **Full-Duplex Agents** | Separate "uh-huh" backchannels from barge-in while controlling cost | 5-state FSM, semantic EOT, WebRTC, KV rollback | Ch. 11–12 |
| **Data, RL & Serving** | Curate audio corpora, align with RL, and deploy on tight VRAM | Pretraining, audio RL, disaggregated serving, quant | Ch. 9–10, 13 |
| **Eval & Frontiers** | Catch benchmark/license traps and extend to arrays, safety & health | Four red lines, mic arrays, diffusion LM, watermarks & tones | Ch. 14–19 |

Before turning to formal equations, examine Figure 0 below. Generated directly on CPU by the repository's quickstart script with a fixed seed, it places the three central tensions of this field side by side:

![Figure 0: Modality rate mismatch, RVQ bitrate-distortion trade-off, and full-duplex latency comparison](../figures_en/fig00_omni_overview.png)

Read Figure 0 from left to right and notice three critical visual cues:

- **(a) Logarithmic horizontal axis**: Each major tick marks a 10× jump, not a linear step. A 24 kHz waveform streams 24,000 samples/s, Log-Mel drops to 100 frames/s, self-supervised encoders to 50 frames/s, and modern codecs to 12.5 frames/s—still roughly 3× faster than spoken text (~4 tokens/s). Bridging this 6,000× gap is the theme of Chapters 2–3.
- **(b) Diminishing returns in residual quantization**: On the same 2.56 s four-vowel clip, stage 1 ($Q=1$, 50 bps) keeps only a rough envelope at 3.35 dB Mel SNR. Adding stage 2 jumps by `+2.97 dB` to 6.32 dB, while moving from $Q=3 \to 4$ (200 bps) adds just `+1.45 dB` (reaching 9.43 dB). Later codebooks cost more tokens for smaller fidelity gains.
- **(c) Watch the 200 ms human turn-taking line**: A classic cascade stacks endpointing, transcription, LLM first token, TTS first packet, and network buffering into 1,150 ms (5.75× human turn pauses). Native full-duplex steps causal streams in parallel to reach 320 ms, close to natural face-to-face rhythm.

> **Scope & Listen-First Tip**: Figure 0 uses a controlled synthetic vowel clip to isolate bitrate vs. distortion cleanly without background noise; real-model leaderboards live in Chapter 14 and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md). To build auditory intuition first, audition the **[4 Featured A/B Contrasts on the Course Homepage](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-cases)** or browse the [Section 7 Audio Map](#audio-assets).

To keep numbers consistent across chapters, the table below summarizes the three canonical Voice-to-Voice (V2V) latency tiers; detailed hop-by-hop breakdowns and P95 tail curves appear in [Chapter 12](12_voice-agent-engineering.md#sec-12-1) and [Appendix B](21_appendix-guide.md#sec-21-3):

| V2V Latency Tier | Typical Total Latency | Conversational Feel & Architecture | Main References |
|---|---|---|---|
| **Classic Unoptimized Cascade** | `1,150 ms` (sum of stage medians in a separate simulation: `785 ms`) | Walkie-talkie feel: conservative silence wait plus serial ASR/LLM/TTS | Fig. 0, `00a`, Ch. 1, 12 |
| **Optimized Speculative Cascade** | `370–410 ms` | Faster via semantic EOT, preemptive LLM generation, and clause TTS | Ch. 1, Ch. 12 |
| **Native Full-Duplex S2S** | `240 ms` before network buffering, `320 ms` with an 80 ms buffer | Live phone-call feel: causal dual streams near ~`200 ms` human gap | Fig. 0, `00a`, Ch. 1, 11–12 |

---

## 2. Overview of All 25 Chapters and 8 Handbooks

This tutorial uses clean separation of concerns: **25 core chapters** focus on durable principles, step-by-step derivations, hand-worked anchors, and failure boundaries, while **8 source and capstone handbooks (`HB-00`–`HB-07`)** cover multi-GPU training recipes, upstream code walkthroughs, and production deployment. The repository ships **36 pure-NumPy zero-GPU kernel modules (58 source files), 338 runnable exercises, 169 bilingual figures, 112 deterministic audition WAVs, and 6 offline browser labs**.

For easy scanning, all 25 chapters are grouped into five progressive stages below:

### Stage 0: Onboarding & Foundations (4 Docs · 16 Figures)

| Doc | File & Prerequisite | Figs | One-Line Core Focus |
|---|---|---|---|
| Overview | [`00_overview.md`](00_overview.md) (None) | 2 | Motivation, Fig. 0 tensions, Fig. 143 track map & roadmap |
| Quickstart | [`00a_quickstart.md`](00a_quickstart.md) (None) | 1 | Zero-install labs, 5-min setup & pure-NumPy starter lab |
| Ch. 0 | [`00_math-foundations.md`](00_math-foundations.md) (Linear Gates) | 8 | Gates 1A–1B math, signals & deep learning + 8 exercises |
| Ch. 1 | [`01_problem-definition.md`](01_problem-definition.md) (Gate 1A) | 5 | Five model boundaries, rate gap, six paradigms & voice tax |

### Stage 1: Front-Ends, Codecs & Multi-Stream Backbones (3 Docs · 29 Figures)

| Doc | File & Prerequisite | Figs | One-Line Core Focus |
|---|---|---|---|
| Ch. 2 | [`02_acoustic-frontends-ssl.md`](02_acoustic-frontends-ssl.md) (Gate 1B) | 8 | STFT/Mel, causal conv receptive fields, SSL encoders & adapters |
| Ch. 3 | [`03_neural-codecs-tokenizers.md`](03_neural-codecs-tokenizers.md) (Gate 2a) | 11 | VQ/RVQ/FSQ, semantic distillation, low-rate codecs & vocoders |
| Ch. 4 | [`04_multistream-omni-architectures.md`](04_multistream-omni-architectures.md) (Gate 2b) | 10 | Delay patterns, RQ-Transformer, Thinker–Talker & 3D TMRoPE |

### Stage 2: Core Auditory & Speech Tasks (4 Docs · 37 Figures)

| Doc | File & Prerequisite | Figs | One-Line Core Focus |
|---|---|---|---|
| Ch. 5 | [`05_asr-translation-speaker.md`](05_asr-translation-speaker.md) (Gate 2b) | 10 | LLM-ASR, streaming RNN-T, text stabilizers, S2ST & diarization |
| Ch. 6 | [`06_tts-speech-generation.md`](06_tts-speech-generation.md) (Gate 2b) | 10 | 4-quadrant TTS, OT-CFM flow matching, cloning & dialogue prosody |
| Ch. 7 | [`07_audio-understanding-reasoning.md`](07_audio-understanding-reasoning.md) (Gate 2b) | 9 | CLAP, Audio QA, emotion/SER, Audio CoT & interpretability |
| Ch. 8 | [`08_music-sfx-av-generation.md`](08_music-sfx-av-generation.md) (Gate 2b) | 8 | Music & SFX, native joint audio-video diffusion & separation |

### Stage 3: Data, RL, Full-Duplex & Production Systems (6 Docs · 49 Figures)

> **Recommended causal reading order**: File numbering stays fixed below, but first-time readers should follow **`Ch09 → Ch11 → Ch10 → Ch12 → Ch13–Ch14`**. Mastering `Ch11`'s zero-RL five-state full-duplex machine first makes `Ch10 §10.5.1 DuplexPO` click immediately, while sequential `Ch09 → Ch10 → Ch11` readers remain supported via in-chapter micro-bridges.

| Doc | File & Prerequisite | Figs | One-Line Core Focus |
|---|---|---|---|
| Ch. 9 | [`09_data-engineering-and-multimodal-pretraining.md`](09_data-engineering-and-multimodal-pretraining.md) (Gate 2b) | 6 | Audio scaling laws, corpus curation, dedup & 4-modality pretraining |
| Ch. 10 | [`10_sft-preference-and-audio-rl.md`](10_sft-preference-and-audio-rl.md) (Gate 2b+3) | 9 | Anti-forgetting SFT, DPO/GRPO/GSPO/DiffRO & DuplexPO |
| Ch. 11 | [`11_full-duplex-dialogue.md`](11_full-duplex-dialogue.md) (Gate 2b) | 10 | L0–L3 full-duplex, 5-state FSM, semantic EOT & backchannels |
| Ch. 12 | [`12_voice-agent-engineering.md`](12_voice-agent-engineering.md) (Gate 1A+2b) | 8 | WebRTC/SIP, barge-in rollback, Bluetooth traps & unit economics |
| Ch. 13 | [`13_streaming-serving-edge.md`](13_streaming-serving-edge.md) (Gate 1B+2b+3) | 9 | Disaggregated serving, few-step distillation, mixed quant & edge |
| Ch. 14 | [`14_evaluation-benchmarks-selection.md`](14_evaluation-benchmarks-selection.md) (Gate 1A+2b) | 7 | Four evaluation red lines, SOTA matrices, licenses & selection |

### Stage 4: Five Frontier Extensions & Three Appendices (8 Docs · 38 Figures)

| Doc | File & Prerequisite | Figs | One-Line Core Focus |
|---|---|---|---|
| Ch. 15 | [`15_spatial-array-enhancement-bridge.md`](15_spatial-array-enhancement-bridge.md) (Gate 3) | 7 | FOA spatial audio, mic-array front-end bridge & generative SE |
| Ch. 16 | [`16_continuous-and-diffusion-audio-lm.md`](16_continuous-and-diffusion-audio-lm.md) (Gate 3) | 6 | Tokenizer-free continuous latent AR & discrete diffusion audio LMs |
| Ch. 17 | [`17_safety-watermarking-privacy.md`](17_safety-watermarking-privacy.md) (Gate 2b+3) | 7 | Audio jailbreaks, partial spoof localization, watermarks & privacy |
| Ch. 18 | [`18_embodied-av-avatars-gui-agents.md`](18_embodied-av-avatars-gui-agents.md) (Gate 2b+3) | 5 | AV clock sync, live talking avatars, Voice-to-GUI & Audio-VLA |
| Ch. 19 | [`19_clinical-neuro-and-scientific-acoustics.md`](19_clinical-neuro-and-scientific-acoustics.md) (Gate 2b+3) | 5 | Clinical, neural & bioacoustics |
| App. A | [`20_appendix-symbols-math.md`](20_appendix-symbols-math.md) (Reference Lookup) | 2 | Global notation, tensor axis bridge, glossary & 15 convention trap cards |
| App. B | [`21_appendix-guide.md`](21_appendix-guide.md) (Reference Triage) | 2 | Field map, 6-layer fault triage tree, 12 on-call cards & capstones |
| App. C | [`22_appendix-advanced-math.md`](22_appendix-advanced-math.md) (Gate 3 Proofs) | 4 | Proof toolbox: 6 derivations, boundary checks `E22-01..06` & verifiers |

All **8 source and capstone handbooks** live in [HB-00](../codes/chapters/ch00/research_en/README.md), covering codecs (`HB-01`), inference (`HB-02`), GPU training & RL (`HB-03`), serving & Voice Agents (`HB-04`), all 338 exercises & 112 WAVs (`HB-05`), benchmark & license ledgers (`HB-06`), and the [HB-07 End-to-End Full-Duplex Voice Agent & Omni LoRA Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

---

## 3. Four Reading Tracks & Four-Gate Math Ladder (Tracks A–D)

This section is the book's **single canonical reading-route reference**, linked directly from [Appendix B §21.1](21_appendix-guide.md#sec-21-1). Before choosing a track, note how the **four-gate linear math ladder** keeps prerequisites manageable:

1. **Gate 1A ([Ch. 0 §0.1](00_math-foundations.md#sec-0-1)) → Unlocks Ch. 1**: Real sampling, decibels, dot products, and entropy—no complex numbers and no backpropagation.
2. **Gate 1B ([Ch. 0 §0.2](00_math-foundations.md#sec-0-2)) → Unlocks Ch. 2**: Complex phasors, STFT/Mel, 1D convolution receptive fields, attention and 1D RoPE.
3. **Gates 2a & 2b (derived just in time across Ch. 3–6; indexed in [Ch. 0 §0.3.1](00_math-foundations.md#sec-0-3-1)) → Unlocks Ch. 3–14**: VQ/RVQ/FSQ in Chapter 3, followed by delay patterns, 3D TMRoPE, CTC, and OT-CFM in Chapters 4–6 with zero front-loaded bloat.
4. **Gate 3 ([Appendix C](22_appendix-advanced-math.md)) → On Demand**: Graduate derivations (RL variance, discrete diffusion ELBO, FOA harmonics, Hessian quantization) live separately—skip on your first pass.

Use the compact table below to pick your track, then follow the matching steps underneath:

**Try four cases as you read.** The time estimates below are planning aids. Cover the last column and predict the outcome before looking at the answer.

| Case and prerequisite | Expected result | If it fails | Change one condition and check |
|---|---|---|---|
| [Synthesize a vowel](00a_quickstart.md) with NumPy, then read [§1.4](01_problem-definition.md#sec-1-4) | Pool two frames. The token hop is 20 ms and the first group needs 35 ms of audio. | Seeing 63 frames? Switch from `quickstart_demo` to `first_omni_lab`. | Pool eight. Does the first packet arrive at 80 ms? The first group needs 95 ms, and this offline fit cannot time delivery. |
| [Interrupt an order lookup](11_full-duplex-dialogue.md) after Lab 4, then read [§12.1](12_voice-agent-engineering.md#sec-12-1) | Replace order A with B. Stop playback and advance the main task generation. | If A still plays, check both the playback queue and the generation on the callback. | A returns after B. Should the agent read it? Discard A even if the lookup succeeded. |
| [Test sarcasm](01_problem-definition.md#sec-1-4-3) after Gate 1A, then revisit [audio reasoning](07_audio-understanding-reasoning.md) | In the independent XOR example, a 25% chance of sarcasm gives 75% best text-only accuracy. | Above 75%? Check speaker leakage and the assumed independence. | Raise sarcasm to 50%. Text alone now gives 50% accuracy and zero bits about intent. |
| [Check birdsong](19_clinical-neuro-and-scientific-acoustics.md#sec-19-3) after [sampling](00_math-foundations.md#sec-0-1-1) | Change the tone to 6412 Hz and sample it at 8 kHz without filtering. It folds to 1588 Hz. | If the peak vanishes, inspect the anti-alias filter. | Switch to 16 kHz. The tone is in band. Hold site and recorder fixed before attributing an accuracy change to bandwidth. |

See the companion [Four-Station Learning Path](../docs/learning-path-en.md) for walkthroughs, or run `.venv/bin/python scripts/learning_path.py --quiz` from the repository root.

| Track | Best For | Budget | Core Outcome |
|---|---|---|---|
| **Track A** | Product architects, tech leads, big-picture readers | `6–8 hours` | Master six paradigms, latency/cost math & red lines |
| **Track B** | Beginners, speech/ML & voice engineers | `~6 weeks` | Build full core mastery & ship a live Voice Agent |
| **Track C** | Experienced speech DSP or text-LLM engineers | `2–4 weeks` | Skip familiar basics; close cross-domain blind spots |
| **Track D** | Researchers & full-stack technical leads | `10–14 weeks` | Derive Gate 3 proofs, frontier extensions & GPU runs |

Inspect the subway map in Figure 143 below to see at a glance how the four tracks stop at—or arch over—the linear math gates:

![Figure 143: Four reading tracks and four-gate linear math ladder subway map](../figures_en/fig143_concept_quickstart_tracks_map.png)

Read Figure 143 in three quick steps to lock in your route:

1. **Start with the four vertical shaded gate columns**: Moving left to right, they mark Gate 1A (Sampling · dB · Entropy), Gate 1B (STFT · Conv1D · Attention), Gates 2a/2b (RVQ · CTC · Multi-Stream · OT-CFM), and Gate 3 (Appendix C advanced math and frontier extensions). Each column supports the chapter stations framed inside it.
2. **Trace the four horizontal colored lines and dashed arches**: Solid rings mark required core stops; dashed arches mark sections you can safely skip on pass one. Track A (red-orange) jumps past codecs after Chapter 1 straight to the Ch. 11/12/14 guides; Track B (dark green) finishes the core spine, skips Chapters 15–19 on pass one, and lands on the HB-07 capstone (the Appendix C audit at that stop is only for Track D); Track C (blue) skips familiar basics to tackle cross-domain blind spots; Track D (purple) makes zero skips.
3. **Pick your starting card**: Choose the card on the left that matches your time budget and clear only the shaded math gates along your line instead of trying to swallow the whole book upfront.

### Track A · Weekend Architecture Sprint (6–8 hours)

- **Step 1 (1 hour)**: Finish the [Quickstart](00a_quickstart.md) plus Browser Labs 1 and 4 to feel rate distortion and the one-second latency wall.
- **Step 2 (3 hours)**: Read [Gate 1A](00_math-foundations.md#sec-0-1) and [Chapter 1](01_problem-definition.md) to internalize the five model boundaries, rate gap, and six architectural paradigms.
- **Step 3 (3 hours)**: Focus on [Ch. 11 §11.1–§11.2](11_full-duplex-dialogue.md#sec-11-1), [Ch. 12 §12.1 & §12.4](12_voice-agent-engineering.md#sec-12-1), [Ch. 9 §9.2](09_data-engineering-and-multimodal-pretraining.md#sec-9-2), and [Chapter 14](14_evaluation-benchmarks-selection.md).
- **Exit capability**: Classify all six paradigms, budget V2V latency and per-minute costs, catch evaluation and license traps, and defend architecture choices.

### Track B · Core Algorithms & Voice Agent Spine (~6 weeks)

- **Week 1 (Foundations)**: Complete [Quickstart](00a_quickstart.md) → Gate 1A → [Ch. 1](01_problem-definition.md) → Gate 1B → [Ch. 2](02_acoustic-frontends-ssl.md).
- **Weeks 2–3 (Codecs & Core Tasks)**: Learn Gate 2a just in time inside [Ch. 3](03_neural-codecs-tokenizers.md) (VQ/RVQ/FSQ), then learn Gate 2b inside [Chapters 4–6](04_multistream-omni-architectures.md) (Delay Pattern/TMRoPE/CTC/OT-CFM) and finish Chapters 7–8 (skip `[★★]` subsections on pass one).
- **Weeks 4–5 (Training, Duplex, Serving & Evaluation)**: Study [Ch. 9](09_data-engineering-and-multimodal-pretraining.md) → [Ch. 11 (five-state full-duplex & turn-taking physics first)](11_full-duplex-dialogue.md) → [Ch. 10 (post-training, audio RL & DuplexPO)](10_sft-preference-and-audio-rl.md) → [Ch. 12](12_voice-agent-engineering.md) → [Ch. 13–14](13_streaming-serving-edge.md), pairing [Ch. 3 §3.3.4 (Mandarin tones)](03_neural-codecs-tokenizers.md#sec-3-3-4), [Ch. 5 §5.2.5 (Code-switching)](05_asr-translation-speaker.md#sec-5-2-5), and [§5.3 (Simultaneous translation)](05_asr-translation-speaker.md#sec-5-3).
- **Week 6 (Capstone)**: Practice troubleshooting with [Appendices A & B](20_appendix-symbols-math.md) and build the live WebRTC Voice Agent and Omni LoRA in [HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) (skip Appendix C on pass one).

### Track C · DSP & LLM Background Fast-Track (2–4 weeks)

- **Speech DSP / Mic-Array background**: Skim sampling and STFT/Mel in Ch. 0 (§0.1.1–0.1.2, §0.2.1–0.2.2) and focus on convolutions, attention, and RoPE (§0.2.3–0.2.5). Advance through Ch. 3–4, 6, 9–14 (recommended Part III order: `Ch09 → Ch11 → Ch10 → Ch12`), [Ch. 15](15_spatial-array-enhancement-bridge.md) (bridging from *Microphone Array Signal Processing*), and [HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).
- **Text-only LLM background**: Skim probability and standard attention in Ch. 0 (§0.1.3–0.1.4, §0.2.4) and study sampling aliasing, STFT/Mel, and 1D RoPE (§0.1.1–0.1.2, §0.2.1–0.2.2, §0.2.5). Advance through Ch. 1–5, 9–14 (recommended Part III order: `Ch09 → Ch11 → Ch10 → Ch12`), and [HB-07](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) to close acoustic blind spots including bandwidth cutoffs, KV memory walls, INT4 vocoder buzz, and tone collapse.

### Track D · Frontier Research & Capstone Deployment (10–14 weeks)

- **Core mastery**: Complete Track B in full, including pure-NumPy kernel checks and all `[★★]` advanced subsections.
- **Advanced math & extensions**: Work through all six toolboxes in [Appendix C Gate 3](22_appendix-advanced-math.md) alongside all five Frontier Extensions ([Chapters 15–19](15_spatial-array-enhancement-bridge.md)).
- **Reproduction**: Pair all [8 Layer-2 Handbooks](../codes/chapters/ch00/research_en/README.md) with pinned upstream repositories for multi-GPU reproduction and full-stack triage.

---

## 4. Chapter-by-Chapter Learning Objectives: What You Will Be Able to Solve

Not sure whether a chapter matches your goal? Below is a plain-language summary of what real-world problem every one of the 25 documents solves.

### Onboarding & Foundations (`00_overview` – Ch. 1)

- **[Overview (`00_overview.md`)](00_overview.md)** (this page): Gives you the global map—what to hear first, what to run first, and which sections you can safely skip.
- **[Quickstart (`00a_quickstart.md`)](00a_quickstart.md)**: Sets up a zero-GPU Python workbench in 5 minutes, walks through a clean standalone waveform → Mel → RVQ → latency-budget script, and exports a playable vowel WAV.
- **[Ch. 0 · Math, Signal & Deep Learning Foundations](00_math-foundations.md)**. Compute sampling rates, entropy, STFT frames, convolutional spans and RoPE dot products. The index points ahead to quantization, CTC and flow matching.
- **[Ch. 1 · Problem Definition & Six Paradigms](01_problem-definition.md)**: Explains why native omni models replace cascades. You will classify five model types, calculate 6,000× rate-gap context growth, and explain the "voice tax" drop in reasoning.

### Front-Ends, Codecs & Omni Backbones (Ch. 2–4)

- **[Ch. 2 · Acoustic Front-Ends, SSL Encoders & Projectors](02_acoustic-frontends-ssl.md)**: Shows how raw sound turns into LLM-ready features. You will hand-compute STFT frame rates and receptive fields, compare speech vs. general-audio SSL encoders, and choose memory-safe adapters.
- **[Ch. 3 · Neural Audio Codecs, Tokenizers & Vocoders](03_neural-codecs-tokenizers.md)**: Solves how to compress waveforms to ~12.5 Hz discrete tokens and decode them without clicks. You will fix codebook collapse, separate semantic and acoustic streams, and eliminate chunk-seam pops with Hann OLA.
- **[Ch. 4 · Multi-Stream & Omni-Modal Backbones](04_multistream-omni-architectures.md)**: Solves mismatched text, speech, and video rates inside one model. You will compare Flatten, Parallel, Delay Pattern, and RQ-Transformer costs, explain Thinker–Talker decoupling, and compare 3D TMRoPE clocks of 40 ms (Qwen2.5-Omni) and 80 ms (Qwen3-Omni).

### Core Auditory & Speech Tasks (Ch. 5–8)

- **[Ch. 5 · ASR, Post-ASR Text, Simultaneous Translation & Speaker Intelligence](05_asr-translation-speaker.md)**: Covers everything from batch transcription to low-jitter live captions and multi-speaker meetings. You will stabilize partial captions, tune Wait-k translation lag, and separate overlapping speakers.
- **[Ch. 6 · TTS, Zero-Shot Cloning & Conversational Generation](06_tts-speech-generation.md)**: Shows how modern TTS clones a voice from 3 seconds of audio with natural laughter and pacing. You will compare AR vs. OT-CFM flows, tune CFG without clipping, and clean raw text before synthesis.
- **[Ch. 7 · General Audio Understanding, SER, Reasoning & Interpretability](07_audio-understanding-reasoning.md)**: Tackles why models hear words yet miss sarcasm or audio events. You will align audio and text, diagnose inverted scaling in long audio chain-of-thought, and inspect hallucinations with probes and AudioSAE.
- **[Ch. 8 · Music, SFX, Native AV Generation & Prompted Separation](08_music-sfx-av-generation.md)**: Expands beyond speech to the full acoustic scene. You will understand DiT conditioning, long-form music stability, joint audio-video sync, and text/visual-prompted stem separation.

### Data, RL, Full-Duplex & Production Engineering (Ch. 9–14)

> Recommended reading order: Ch. 9 → Ch. 11 → Ch. 10 → Ch. 12–14 (physical file numbers remain fixed).

- **[Ch. 9 · Audio Data Engineering & Multimodal Pretraining](09_data-engineering-and-multimodal-pretraining.md)**: Answers where clean speech corpora come from and how to add audio without erasing text skills via multi-stage filtering, deduplication, and text-replay schedules.
- **[Ch. 10 · Multimodal SFT, Preference Optimization & Audio RL](10_sft-preference-and-audio-rl.md)**: Addresses audio-specific post-training pitfalls: leak-free packing, GRPO zero-variance collapse, DiffRO temperature trade-offs, and prosody guardrails against WER reward hacking.
- **[Ch. 11 · Full-Duplex Dialogue, Turn-Taking & Interruption](11_full-duplex-dialogue.md)**: Unpacks how an assistant listens while speaking, keeps talking through "uh-huh", and halts within 150 ms on real barge-in using a five-state FSM and semantic endpointing.
- **[Ch. 12 · End-to-End Voice Agent Engineering & Economics](12_voice-agent-engineering.md)**: Brings models onto real phones and browsers. You will compare WebRTC vs. WebSocket packet loss, roll back unplayed history cleanly, avoid Bluetooth 3.4 kHz muffling, and budget API vs. GPU break-even.
- **[Ch. 13 · Streaming Serving, Distillation, Quantization & Edge](13_streaming-serving-edge.md)**: Fits large omni models onto tight VRAM at high concurrency using Roofline profiling, stage-disaggregated serving, 2-step flow distillation, and mixed-precision vocoder tails.
- **[Ch. 14 · Datasets, Benchmarks, Red Lines & System Selection](14_evaluation-benchmarks-selection.md)**: Equips you to spot flawed leaderboards and hidden license traps using four evaluation red lines, like-for-like SOTA matrices, and four-layer open-weight license checks.

### Frontier Extensions & Appendices (Ch. 15–19, App. A/B/C)

- **[Ch. 15 · Spatial Audio, Mic-Array Bridge & Generative SE](15_spatial-array-enhancement-bridge.md)**: Explores how denoising can affect ASR and how to evaluate observation adding. It also covers 3D FOA sound fields and the directional information lost in mono, and uses comb filtering to explain the processing budget of under 5 ms in an open-fit hearing aid example.
- **[Ch. 16 · Tokenizer-Free Continuous & Discrete Diffusion Audio LMs](16_continuous-and-diffusion-audio-lm.md)**: Explores next-generation alternatives beyond RVQ: noise-stabilized continuous latent AR plus parallel masked and block-causal discrete diffusion.
- **[Ch. 17 · Safety, Forgery Localization, Watermarking & Privacy](17_safety-watermarking-privacy.md)**: Protects voice systems against audio jailbreaks and partial splices, contrasts washed-out waveform watermarks with surviving latent watermarks, and maps global compliance rules.
- **[Ch. 18 · Talking Avatars, Voice-to-GUI & Embodied Audio-VLA](18_embodied-av-avatars-gui-agents.md)**: Connects speech to live faces, screens, and physical robots via ITU lip-sync tolerances, long-session clock drift control, tactile audio sensing and spoken stop commands. The example budgets under 50 ms for local detection alone. Stopping also takes time for audio framing, control-bus communication and deceleration.
- **[Ch. 19 · Clinical, Neural & Scientific Acoustics](19_clinical-neuro-and-scientific-acoustics.md)**. Examine how endpoints can cut off a stutter, and how bandwidth and recording conditions affect silent speech, birdsong and bearing diagnostics.
- **[Appendix A · Global Symbols, Tensor Axes, Glossary & Traps](20_appendix-symbols-math.md)**: Quick desktop lookup for unifying notation, fixing cross-repo tensor axis transposes, and avoiding 15 common numerical bugs.
- **[Appendix B · Study Paths, Field Map, Fault Triage & Projects](21_appendix-guide.md)**: On-call playbook for tracing live latency spikes, echo loops, clicks, or quantization drops top-down through six system layers.
- **[Appendix C · Gate 3 Advanced Math Toolbox](22_appendix-advanced-math.md)**: Self-contained graduate proofs for audio RL, discrete diffusion, contrastive bounds, FOA harmonics, and Hessian quantization—open only when needed.

---

## 5. Visual Navigation Map: All 169 Bilingual Figures

The textbook includes **169 numbered bilingual figures**: 99 deterministic pure-NumPy quantitative plots (`Fig. 0`–`Fig. 4`, `Fig. 6`–`Fig. 87`, including `80b / 82b`, plus `Fig. 155`–`Fig. 164`) and 70 conceptual architecture and mechanism diagrams (`Fig. 88`–`Fig. 154` and `Fig. 165`–`Fig. 167`).

**Three tips for reading figures**: (1) On **architecture diagrams**, locate input and output first, then follow arrows to watch tensor rates shrink; (2) on **quantitative plots**, check axis units, log scales, and red threshold lines before comparing curves; (3) on **comparison charts**, look for knees, crossovers, and failure boundaries first, then read the algebra.

### Onboarding, Quickstart, Ch. 0 & Ch. 1 (16 Figures)

| Document | Figure IDs (Count) | Visual Focus & What to Look For |
|---|---|---|
| Overview `00_overview.md` | Figs. 0, 143 (2) | Rate gap (log scale), RVQ SNR curve, full-duplex latency & 4-track subway map |
| Quickstart `00a_quickstart.md` | Fig. 165 (1) | 15-minute lab signal flow: vowel waveform, Log-Mel, pooling, RVQ & TTFA comparison |
| Ch. 0 `00_math-foundations.md` | Figs. 1–4, 88–90, 145 (8) | Gate map, aliasing/PCM, STFT, COLA/Mel, causal padding, receptive fields, GQA & RoPE |
| Ch. 1 `01_problem-definition.md` | Figs. 6–8, 93–94 (5) | Five model scopes, rate ladder & hyperbolic lag, KV explosion, six distinct paradigm topologies & two voice taxes |

### Ch. 2–4: Front-Ends, Codecs & Backbones (29 Figures)

| Document | Figure IDs (Count) | Visual Focus & What to Look For |
|---|---|---|
| Ch. 2 `02_acoustic-frontends-ssl.md` | Figs. 9–13, 95–97 (8) | Waveform-to-LLM chain, HTK/Slaney Mel, SSL RF & purity, 5 adapter curves |
| Ch. 3 `03_neural-codecs-tokenizers.md` | Figs. 14–19, 80, 91, 98–100 (11) | STE, RVQ/FSQ, Split-RVQ, Pareto frontier, tone contours & vocoder latency |
| Ch. 4 `04_multistream-omni-architectures.md` | Figs. 20–24, 101–103, 146, 152 (10) | Four AR schedules, single-stream interleaved strip, Thinker–Talker, 3D TMRoPE, dual KV & hybrid DeltaNet budget |

### Ch. 5–8: Core Speech & Audio Tasks (37 Figures)

| Document | Figure IDs (Count) | Visual Focus & What to Look For |
|---|---|---|
| Ch. 5 `05_asr-translation-speaker.md` | Figs. 25–29, 80b, 104–106, 144 (10) | CTC collapse, LLM-ASR, streaming ASR, code-switching, S2ST & diarization |
| Ch. 6 `06_tts-speech-generation.md` | Figs. 30–34, 92, 107–109, 147 (10) | AR entropy loops, OT-CFM, Sway sampling, CFG, Seed-TTS & dialogue prosody |
| Ch. 7 `07_audio-understanding-reasoning.md` | Figs. 35–39, 110–112, 161 (9) | CLAP matrix, pulse-counting & polyphonic blind spot, SER confusion, CoT scaling & AudioSAE |
| Ch. 8 `08_music-sfx-av-generation.md` | Figs. 40–44, 113–115 (8) | AdaLN-Zero DiT, straight/curved flows, Dual-CFG, music drift, AV & stems |

### Ch. 9–14: Data, RL, Full-Duplex & Production (49 Figures)

| Document | Figure IDs (Count) | Visual Focus & What to Look For |
|---|---|---|
| Ch. 9 `09_data-engineering-and-multimodal-pretraining.md` | Figs. 54–55, 122, 148, 155–156 (6) | Scaling tax, curation funnel, LSH & synthetic collapse, 5-stage matrix, packing & replay |
| Ch. 10 `10_sft-preference-and-audio-rl.md` | Figs. 56–58, 123–124, 151, 157–158, 166 (9) | Multi-stream SFT mask & anti-forgetting, DPO/SimPO/KTO, GRPO/GSPO/DAPO/SAPO, DiffRO & dual gating |
| Ch. 11 `11_full-duplex-dialogue.md` | Figs. 45–49, 116–118, 150, 159 (10) | 200 ms gap, VAD Schmitt empty feasible region, 5-state FSM, AEC & VAP heatmap, backchannels & TDM |
| Ch. 12 `12_voice-agent-engineering.md` | Figs. 50–53, 119–121, 149 (8) | Dual-brain fence, V2V waterfall, WebRTC UDP vs. TCP HoL blocking, PLC, rollback & cost curves |
| Ch. 13 `13_streaming-serving-edge.md` | Figs. 59–64, 125–127 (9) | Roofline, disaggregated SM split, mixed quant, distillation & edge KV |
| Ch. 14 `14_evaluation-benchmarks-selection.md` | Figs. 65–68, 128–129, 160 (7) | Four red lines, normalizer bias, proxy flips, SOTA, BT-Elo CIs & FAD_inf extrapolation |

### Ch. 15–19 & Appendices A/B/C (38 Figures)

| Document | Figure IDs (Count) | Visual Focus & What to Look For |
|---|---|---|
| Ch. 15 `15_spatial-array-enhancement-bridge.md` | Figs. 69–71, 130–131, 153, 162 (7) | Array bridge, generative SE hallucination cliff & URGENT profile, binaural cone, FOA & 5 ms wall |
| Ch. 16 `16_continuous-and-diffusion-audio-lm.md` | Figs. 72–74, 132–133, 167 (6) | Continuous LMs, sigma-VAE stability, Block Diffusion KV masks, masked diffusion & VRPO |
| Ch. 17 `17_safety-watermarking-privacy.md` | Figs. 75–77, 134–135, 154, 163 (7) | Four-layer defense stack, psychoacoustic masking, partial spoof, watermarks & McAdams Pareto |
| Ch. 18 `18_embodied-av-avatars-gui-agents.md` | Figs. 78–79, 136–137, 164 (5) | Shared-PTS AV lock, lip-sync window, dual-anchor drift control, Voice-to-GUI & contact stop |
| Ch. 19 `19_clinical-neuro-and-scientific-acoustics.md` | Figs. 81–82, 82b, 138–139 (5) | Stuttering, breath sounds, neural speech & birdsong/bearing shift |
| App. A / B / C (3 Docs) | Figs. 83–87, 140–142 (8) | Tensor axes & traps (A), 6-layer triage (B), RL/queue/Hessian & Gate 3 (C) |

---

## 6. Ten Conceptual Threads Connecting All 25 Chapters

When studying any single chapter, anchor it back to one of these ten threads running across the entire book:

1. **Three-Stage Rate Compression**: Raw waveforms (16–48 kHz) → Mel spectrograms (100 Hz) → encoders/codecs (50–12.5 Hz) → spoken semantics (~4 tokens/s). Quantified in Ch. 1, built in Ch. 2–3, and trimmed further via dynamic pruning in Ch. 13.
2. **Causality & Streaming Latency**: Speaking while listening forbids peeking at future frames—linking causal convolutions (Ch. 0), Hann OLA and causal vocoders (Ch. 3), streaming ASR (Ch. 5), full-duplex turns (Ch. 11), and the 5 ms hearing-aid wall (Ch. 15).
3. **Modality Gap & "Voice Tax"**: Naively feeding speech into a text LLM erodes reasoning. Ch. 1 measures the drop, Ch. 4 decouples Thinker–Talker brains, and Ch. 9–10 protect text skills via replay and surgical masks.
4. **Quantization & Distortion Trade-Offs**: From PCM bit depth (Ch. 0) and RVQ/FSQ depth (Ch. 3) to Mandarin pitch collapse (Ch. 3) and mixed-precision vocoder tails (Ch. 13), every bit saved trades off a specific audible cue.
5. **Multi-Modal Spatiotemporal Alignment**: How do mismatched rates share one backbone? Ch. 4 contrasts Flatten, Parallel, Delay Pattern, RQ-Transformer, and 3D TMRoPE; Ch. 8 and Ch. 18 extend sync to live video and avatars.
6. **Evolution of Generative Modeling**: Audio generation progresses from discrete autoregressive tokens to straight-line OT-CFM flow matching, few-step distillation, and tokenizer-free continuous and discrete diffusion (Ch. 6, 8, 13, 16).
7. **Full-Duplex Timing & Rollback**: Natural conversation demands four tight links: echo cancellation (AEC), semantic endpointing, `DUAL` hold for backchannels, and 150 ms barge-in with millisecond-exact history rollback (Ch. 11–12).
8. **Data Curation & Reward Alignment**: Model ceilings start with clean deduplicated corpora (Ch. 9) and finish with audio-aware post-training addressing GRPO zero-variance collapse, spikes in DiffRO gradient variance at low temperatures, and WER reward hacking (Ch. 10).
9. **Evaluation Red Lines & Unit Economics**: Every leaderboard claim must pass four evaluation red lines and four-layer license checks (Ch. 14), then survive Roofline VRAM and per-minute cost math (Ch. 13, 12).
10. **Real-World Physical & Clinical Boundaries**: Real audio lives outside quiet studios. Ch. 15 and 17–19 extend models to reverberant rooms, adversarial spoofing, embodied robots, stuttering, and bioacoustics.

---

## 7. Local Reproduction & Complete 18-Chapter, 112-WAV Audio Map

After setting up `.venv` via the [Quickstart](00a_quickstart.md), run these three commands from the repository root to verify your zero-GPU workbench (substitute `.\.venv\Scripts\python.exe` on Windows PowerShell):

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en
.venv/bin/python -m unittest discover -s tests -v
```

Entry points for all 338 exercises live in the [Code Directory Guide](../codes/chapters/README_EN.md) and [HB-05 Exercises & Audio Manual](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md).

<a id="audio-assets"></a>

### Complete 18-Chapter, 112-WAV Audition Map (Grouped by Audible Failure Mode)

> **Listening Safety Notice**: Lower your playback volume before opening any `.wav` clip—pure tones, clicks, high-CFG clipping, INT4 buzzing, and fault alarms sound markedly louder than speech. Headphones are recommended for stereo full-duplex (Ch. 11) and binaural 3D spatial clips (Ch. 15).

The [Course Homepage Contrast Showcase](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-cases) features **4 quick-start A/B pairs (8 WAVs)**; the four tables below index all **112 deterministic WAV clips across 18 chapters** by what your ears can actually hear:

#### 1. Sampling, Compression, Codecs & Multi-Stream Timing (4 Chapters · 20 WAVs)

| Chapter | WAVs | What You Can Hear | Chapter & Manifest |
|---|---:|---|---|
| Ch. 0 | 4 | High-frequency chirp folding down (aliasing) & gritty 4-bit PCM quantization | [Ch. 0](00_math-foundations.md) · [`ch00 Manifest`](../codes/chapters/ch00/audio/MANIFEST.json) |
| Ch. 2 | 6 | Muffled 8-band Mel inversion & smeared plosives under 12.5 Hz pooling | [Ch. 2](02_acoustic-frontends-ssl.md) · [`ch02 Manifest`](../codes/chapters/ch02/audio/MANIFEST.json) |
| Ch. 3 | 8 | RVQ/FSQ depth sweeps; 160 ms hard-cut chunk clicks vs. smooth Hann OLA | [Ch. 3](03_neural-codecs-tokenizers.md) · [`ch03 Manifest`](../codes/chapters/ch03/audio/MANIFEST.json) |
| Ch. 4 | 2 | Aligned multi-codebook speech vs. missing 1-frame (80 ms) delay smear | [Ch. 4](04_multistream-omni-architectures.md) · [`ch04 Manifest`](../codes/chapters/ch04/audio/MANIFEST.json) |

#### 2. Recognition, Synthesis, Reasoning & AV Sync (4 Chapters · 24 WAVs)

| Chapter | WAVs | What You Can Hear | Chapter & Manifest |
|---|---:|---|---|
| Ch. 5 | 6 | 5 dB noise, two overlapping speakers & long silence that triggers hallucinations | [Ch. 5](05_asr-translation-speaker.md) · [`ch05 Manifest`](../codes/chapters/ch05/audio/MANIFEST.json) |
| Ch. 6 | 6 | High-CFG metallic clipping (lower volume!) & neutral/happy/sad prosody | [Ch. 6](06_tts-speech-generation.md) · [`ch06 Manifest`](../codes/chapters/ch06/audio/MANIFEST.json) |
| Ch. 7 | 6 | Alarm/rain mixtures, reversed A-B temporal order & hesitant/excited cues | [Ch. 7](07_audio-understanding-reasoning.md) · [`ch07 Manifest`](../codes/chapters/ch07/audio/MANIFEST.json) |
| Ch. 8 | 6 | Blind chord vs. percussion stem separation & audiovisual timing examples | [Ch. 8](08_music-sfx-av-generation.md) · [`ch08 Manifest`](../codes/chapters/ch08/audio/MANIFEST.json) |

#### 3. Data, RL, Full-Duplex Dialogue, Telephony & Quantization (5 Chapters · 32 WAVs)

| Chapter | WAVs | What You Can Hear | Chapter & Manifest |
|---|---:|---|---|
| Ch. 9 | 4 | Wild noisy BGM clipping vs. Emilia cleaning; Gen 0 natural vs. Gen 8 monotone collapse | [Ch. 9](09_data-engineering-and-multimodal-pretraining.md) · [`ch09 Manifest`](../codes/chapters/ch09/audio/MANIFEST.json) |
| Ch. 10 | 4 | Robotic WER reward hacking vs. prosody guard; GRPO jitter vs. smooth GSPO | [Ch. 10](10_sft-preference-and-audio-rl.md) · [`ch10 Manifest`](../codes/chapters/ch10/audio/MANIFEST.json) |
| Ch. 11 | 10 | Stereo full-duplex: 1.2 s pause, hesitation cutoffs, backchannel hold/halt & echo loop | [Ch. 11](11_full-duplex-dialogue.md) · [`ch11 Manifest`](../codes/chapters/ch11/audio/MANIFEST.json) |
| Ch. 12 | 6 | Bluetooth HFP / PSTN muffled fricatives, 5% packet loss PLC & echo bleed | [Ch. 12](12_voice-agent-engineering.md) · [`ch12 Manifest`](../codes/chapters/ch12/audio/MANIFEST.json) |
| Ch. 13 | 8 | Full-INT4 vocoder metallic buzz, W4A4 fricative crunch & 2-step ODE collapse | [Ch. 13](13_streaming-serving-edge.md) · [`ch13 Manifest`](../codes/chapters/ch13/audio/MANIFEST.json) |

#### 4. Frontiers: Spatial, Diffusion, Safety, Embodied & Vertical (5 Chapters · 36 WAVs)

| Chapter | WAVs | What You Can Hear | Chapter & Manifest |
|---|---:|---|---|
| Ch. 15 | 8 | Musical-noise bubbles, binaural left/right FOA vs. mono collapse & comb echo | [Ch. 15](15_spatial-array-enhancement-bridge.md) · [`ch15 Manifest`](../codes/chapters/ch15/audio/MANIFEST.json) |
| Ch. 16 | 6 | Unstabilized continuous AR late-half drift vs. sigma-VAE & few-step diffusion | [Ch. 16](16_continuous-and-diffusion-audio-lm.md) · [`ch16 Manifest`](../codes/chapters/ch16/audio/MANIFEST.json) |
| Ch. 17 | 8 | Spliced partial spoofs, HF perturbations, ambient injection & stealth watermarks | [Ch. 17](17_safety-watermarking-privacy.md) · [`ch17 Manifest`](../codes/chapters/ch17/audio/MANIFEST.json) |
| Ch. 18 | 4 | Visual-click 120 ms lip-sync lag, robot contact slip & workshop e-stop | [Ch. 18](18_embodied-av-avatars-gui-agents.md) · [`ch18 Manifest`](../codes/chapters/ch18/audio/MANIFEST.json) |
| Ch. 19 | 10 | Flattened Mandarin tones, stutter blocks, cough/wheeze, birdsong & bearing fault | [Ch. 19](19_clinical-neuro-and-scientific-acoustics.md) · [`ch19 Manifest`](../codes/chapters/ch19/audio/MANIFEST.json) |

Beyond the 112 synthetic WAVs above, the repository includes 9 standalone real-voice excerpts ([Real-Voice Manifest](../assets/audio/real_voice/MANIFEST.json)); see the [Audio Listening & Verification Guide](../docs/audio-listening.md#english) for signal checks and blind-comparison protocols.

---

## 8. Frequently Asked Questions (FAQ)

**Can I learn the entire book on a regular laptop with zero GPU?**

Yes. All 25 chapters, 6 zero-install browser labs, 112 audition WAVs, 36 pure-NumPy kernel modules (58 source files), and 338 exercises run in seconds on a laptop CPU. You only need a GPU when you follow the multi-GPU fine-tuning or production serving recipes in [HB-01 through HB-07](../codes/chapters/ch00/research_en/README.md).

**Where should I start if my math or signal-processing background is rusty?**

Do not read all of Chapter 0 upfront. Audition the four homepage contrasts, run the [Quickstart](00a_quickstart.md), then read only [Gate 1A (§0.1)](00_math-foundations.md#sec-0-1) before jumping straight into [Chapter 1](01_problem-definition.md). Return to Gate 1B (§0.2) right before Chapter 2, and learn Gates 2a/2b just in time inside Chapters 3–6 (indexed in [Ch. 0 §0.3.1](00_math-foundations.md#sec-0-3-1)), skipping [Appendix C](22_appendix-advanced-math.md) on your first pass.

**Which chapters matter most if I only want architecture selection or a Voice Agent?**

Follow **Track A (Weekend Architecture Sprint)**: start with the [Quickstart](00a_quickstart.md) and [Chapter 1](01_problem-definition.md), then focus on [Chapters 11–12](11_full-duplex-dialogue.md) (full-duplex, WebRTC & costs), [Ch. 13 §13.2–§13.3](13_streaming-serving-edge.md#sec-13-2) (disaggregated serving & quantization), and [Chapter 14](14_evaluation-benchmarks-selection.md) (red lines & selection). Keep [Appendix B §21.3](21_appendix-guide.md#sec-21-3) bookmarked for live triage.

**How should bilingual readers pair the Chinese and English editions?**

Every one of the 25 chapters, 8 handbooks, 169 figures, and 6 browser labs shares identical section, equation, and exercise numbering with a one-click language switch at the top. Read concepts in whichever language feels smoother, and flip editions—or consult the [Appendix A Bilingual Glossary](20_appendix-symbols-math.md) and the [151-Term Bilingual Glossary](../docs/glossary.md#english)—whenever matching paper terminology or upstream code.

**Can I compare WER, MOS, or UTMOS numbers directly across different papers?**

No. Different text normalizers alone can shift WER by several percentage points on the same audio, human MOS drifts across listening panels, and neural proxy scores compress at the top end. Always enforce the [Chapter 14 Evaluation Red Lines](14_evaluation-benchmarks-selection.md) before ranking models.

**What if images fail to load or equations do not render?**

Keep the repository directory layout intact when opening Markdown files locally so relative figure paths stay valid. For completely offline reading with crisp vector math, open [`site_en/index.html`](../site_en/index.html) in any browser or read [`dist/omni-lm-tutorial-en.pdf`](../dist/omni-lm-tutorial-en.pdf)—both bundle offline vector SVG equation rendering with zero CDN dependency.

---

## 9. Week-1 Hands-On Starter Checklist

- [ ] **Day 1**: Lower your volume, listen to all 4 A/B homepage contrasts, and trigger "Mandarin tone collapse" in Lab 1 and "cafe false barge-in" in Lab 4.
- [ ] **Day 2**: Follow the [Quickstart (`00a`)](00a_quickstart.md) to set up `.venv` in 5 minutes and run `.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav` to export and hear your own NumPy-synthesized `first_vowel.wav`.
- [ ] **Day 3**: Run all four "Change One Line" experiments in the Quickstart and pick your canonical study track (**Track A, B, C, or D**) from Section 3 above.
- [ ] **Day 4**: Complete [Chapter 0 Gate 1A (§0.1)](00_math-foundations.md#sec-0-1) and run `.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en` to verify your setup.
- [ ] **Day 5**: Read [Chapter 1](01_problem-definition.md) and explain the 6,000× rate gap, the six paradigms, and the "voice tax" in your own words.
- [ ] **Day 6**: On Track A, jump directly to Chapters 11–12 and 14; on Tracks B or C, advance to [Gate 1B (§0.2)](00_math-foundations.md#sec-0-2) and [Chapter 2](02_acoustic-frontends-ssl.md).
- [ ] **Day 7**: Bookmark [Appendix A (Symbols)](20_appendix-symbols-math.md) and [Appendix B (Fault Triage)](21_appendix-guide.md) as permanent desk references as you progress.

---

> 📄 Page Info: 2 figures (Figs. 0, 143) | Next: [Quickstart: 15-Minute Zero-GPU Lab](00a_quickstart.md) | [Chapter 0: Math, Signal & Deep Learning Foundations](00_math-foundations.md) | [Appendix C: Gate 3 Advanced Math Toolbox](22_appendix-advanced-math.md)
